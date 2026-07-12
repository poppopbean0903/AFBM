# coding=utf-8
"""Calibrate activation_centroid / parameter_flow expert subspaces on a corpus.

Runs a baseline forward over WikiText-2 with pre-hooks on every MoE gate input and
accumulates, per MoE layer and per expert:
  - soft-weighted token centroid    (weight = router softmax prob assigned to e)
  - mean intermediate activation     (silu(gate_proj(h)) over tokens routed to e)

Builds row matrices [E, D]:
  activation_centroid : row_e = (sum_t w_te h_t) / (sum_t w_te)
  parameter_flow      : row_e = normalize( mean_act_e @ W_gate_e )
                        where mean_act_e = mean(silu(W_gate h))  # nonlinear
  expert_pca          : first right singular vector of W_gate_e (no calib stats)

Result cached to results/subspaces/<hash>.pt and reused by both experiments.
"""
from __future__ import annotations

import hashlib
import os
import sys
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)


def _iter_moe_layers(model):
    layers = model.model.layers if hasattr(model, "model") else model.layers
    out = []
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        if hasattr(mlp, "experts") and hasattr(mlp, "gate"):
            out.append((i, mlp))
    return out


class _Accum:
    def __init__(self, n_experts: int, hidden: int, inter: int, device, dtype=torch.float32):
        self.centroid_sum = torch.zeros(n_experts, hidden, device=device, dtype=dtype)
        self.centroid_w = torch.zeros(n_experts, device=device, dtype=dtype)
        self.act_sum = torch.zeros(n_experts, inter, device=device, dtype=dtype)
        self.act_cnt = torch.zeros(n_experts, device=device, dtype=dtype)


def _make_hook(moe, accum: _Accum, top_k: int):
    gate_w = moe.gate.weight  # [E, D]

    def pre_hook(module, args):
        h = args[0]
        h = h.reshape(-1, h.shape[-1]).float()
        logits = F.linear(h, gate_w.float(), None)
        scores = logits.softmax(dim=-1)
        topk_w, topk_idx = torch.topk(scores, k=min(top_k, scores.shape[-1]), dim=-1)
        for c in range(topk_idx.shape[1]):
            eids = topk_idx[:, c]
            w = topk_w[:, c]
            accum.centroid_sum.index_add_(0, eids, w.unsqueeze(1) * h)
            accum.centroid_w.index_add_(0, eids, w)
        flat_idx = topk_idx.reshape(-1)
        rep = h.repeat_interleave(topk_idx.shape[1], dim=0)
        for eid in flat_idx.unique().tolist():
            mask = flat_idx == eid
            hh = rep[mask]
            if hh.numel() == 0:
                continue
            a = F.silu(moe.experts[eid].gate_proj(hh.to(gate_w.dtype)).float())
            accum.act_sum[eid] += a.sum(dim=0)
            accum.act_cnt[eid] += hh.shape[0]

    return pre_hook


def _build_rows(accum: _Accum, moe, eps: float = 1e-8) -> Dict[str, torch.Tensor]:
    from Investigation.subspace import expert_pca_rows

    centroid = accum.centroid_sum / accum.centroid_w.clamp(min=eps).unsqueeze(1)
    mean_act = accum.act_sum / accum.act_cnt.clamp(min=eps).unsqueeze(1)  # [E, I]
    rows_pf = []
    for e in range(len(moe.experts)):
        Wg = moe.experts[e].gate_proj.weight.detach().float()  # [I, D]
        # mean_act already includes SiLU; this is NOT a linear pullback of h.
        row = mean_act[e] @ Wg  # [D]
        row = row / row.norm().clamp(min=eps)
        rows_pf.append(row)
    return {
        "activation_centroid": centroid.cpu(),
        "parameter_flow": torch.stack(rows_pf, dim=0).cpu(),
        "expert_pca": expert_pca_rows(moe).cpu(),
    }


def calib_cache_path(output_dir: str, model_path: str, max_samples: int, max_length: int) -> str:
    key = f"{os.path.abspath(model_path)}|{max_samples}|{max_length}"
    h = hashlib.md5(key.encode()).hexdigest()[:12]
    return os.path.join(output_dir, "subspaces", f"calib_{h}.pt")


def run_calibration(
    model,
    tokenizer,
    device: str,
    max_samples: int = 500,
    max_length: int = 512,
    rank: int = 0,
    world_size: int = 1,
) -> Dict[int, Dict[str, torch.Tensor]]:
    from datasets import load_dataset

    from Investigation.eval.dist_utils import get_accelerator, reduce_tensors

    moe_layers = _iter_moe_layers(model)
    accums: Dict[int, _Accum] = {}
    handles = []
    for layer_idx, moe in moe_layers:
        n_e = len(moe.experts)
        D = moe.gate.weight.shape[1]
        I = moe.experts[0].gate_proj.weight.shape[0]
        accums[layer_idx] = _Accum(n_e, D, I, device)
        handles.append(moe.register_forward_pre_hook(_make_hook(moe, accums[layer_idx], moe.num_experts_per_tok)))

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    ds = ds.filter(lambda x: len(x["text"].strip()) > 0)
    n_total = len(ds)
    if world_size > 1:
        ds = ds.select(list(range(rank, n_total, world_size)))

    model.eval()
    with torch.no_grad():
        for ex in ds:
            enc = tokenizer(ex["text"], truncation=True, max_length=max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] == 0:
                continue
            model(input_ids=input_ids, use_cache=False)

    for hd in handles:
        hd.remove()

    if world_size > 1:
        acc = get_accelerator()
        for accum in accums.values():
            reduce_tensors(acc, accum.centroid_sum, accum.centroid_w, accum.act_sum, accum.act_cnt)

    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for layer_idx, moe in moe_layers:
        out[layer_idx] = _build_rows(accums[layer_idx], moe)
    return out


def build_or_load_calibration(
    model,
    tokenizer,
    device: str,
    output_dir: str,
    model_path: str,
    max_samples: int = 500,
    max_length: int = 512,
    force: bool = False,
) -> Dict[int, Dict[str, torch.Tensor]]:
    path = calib_cache_path(output_dir, model_path, max_samples, max_length)
    if not force and os.path.exists(path):
        print(f"[calib] load cached subspaces: {path}")
        return torch.load(path, map_location="cpu")
    print(f"[calib] running calibration (max_samples={max_samples}) ...")
    calib = run_calibration(model, tokenizer, device, max_samples, max_length)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(calib, path)
    print(f"[calib] saved -> {path}")
    return calib


def needs_calibration(cfg) -> bool:
    """Only the subspace_align signal with a non-router definition needs calibration."""
    return getattr(cfg, "signal", None) == "subspace_align" and \
        getattr(cfg, "subspace_def", "router_visible") != "router_visible"


def build_subspaces_for_cfg(model, tokenizer, device, cfg):
    """Build a SubspaceCache for an intervention config, loading/creating calibration
    only when the config actually needs it. Reads INVESTIGATION_CALIB_* env vars."""
    from Investigation.subspace import SubspaceCache

    calib = None
    if needs_calibration(cfg):
        calib_dir = os.environ.get("INVESTIGATION_CALIB_DIR", "Investigation/results/sweep")
        model_path = os.environ.get("INVESTIGATION_MODEL_PATH", "")
        cs = int(os.environ.get("INVESTIGATION_CALIB_SAMPLES", "500"))
        ml = int(os.environ.get("INVESTIGATION_MAX_LENGTH", "512"))
        calib = build_or_load_calibration(model, tokenizer, str(device), calib_dir, model_path, cs, ml)
    return SubspaceCache().build_from_model(model, calib=calib).to(device)


def _main():
    import argparse

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from Investigation.eval.dist_utils import (
        detect_num_devices,
        dist_info,
        get_accelerator,
        is_distributed_launched,
        relaunch_with_accelerate,
    )

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", default="Investigation/results/sweep")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--force", action="store_true")
    p.add_argument("--num_devices", type=int, default=0, help="0=auto-detect visible devices")
    p.add_argument("--main_port", type=int, default=29701)
    args = p.parse_args()

    nd = detect_num_devices(args.num_devices if args.num_devices > 0 else None)
    path = calib_cache_path(args.output_dir, args.model_path, args.max_samples, args.max_length)
    if not args.force and os.path.exists(path):
        print(f"[calib] load cached subspaces: {path}")
        return

    if nd > 1 and not is_distributed_launched():
        worker_args = sys.argv[1:]
        if "--num_devices" not in worker_args:
            worker_args = [*worker_args, "--num_devices", "1"]
        rc = relaunch_with_accelerate(os.path.abspath(__file__), nd, worker_args, args.main_port)
        sys.exit(0 if rc == 0 else rc)

    acc = get_accelerator()
    rank, world_size, is_main = dist_info(acc)
    device = str(acc.device)
    if is_main:
        print(f"[calib] devices={world_size} rank={rank} device={device}")

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(device)
    model.eval()
    for pm in model.parameters():
        pm.requires_grad = False

    if is_main:
        print(f"[calib] running calibration (max_samples={args.max_samples}) ...")
    calib = run_calibration(
        model, tok, device, args.max_samples, args.max_length, rank=rank, world_size=world_size,
    )
    if is_main:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(calib, path)
        print(f"[calib] saved -> {path}")


if __name__ == "__main__":
    _main()
