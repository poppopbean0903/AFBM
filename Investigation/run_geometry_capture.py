#!/usr/bin/env python3
# coding=utf-8
"""Geometry capture: per-token RV/PF/AC subspace scores + shared Haar null."""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.subspace import SubspaceCache
from Investigation.calibration import build_or_load_calibration
from Investigation.run_correlation import ShardWriter

from Investigation.subspace import DEF_TAG, SUBSPACE_DEFS

DEFS = SUBSPACE_DEFS
RANK_TOL = 1e-5


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", default="Investigation/results/exp_geom")
    p.add_argument("--calib_dir", default="Investigation/results/sweep")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--calib_samples", type=int, default=500)
    p.add_argument("--top_k", type=int, default=6)
    p.add_argument("--base_seed", type=int, default=1234,
                   help="shared Haar: base_seed+L; per-def: +500 rv, +1000 ac")
    p.add_argument("--defs", default=",".join(DEFS),
                   help="comma-separated subset of router_visible,activation_centroid,parameter_flow,expert_pca")
    p.add_argument("--shard_size", type=int, default=200000)
    p.add_argument("--force_calib", action="store_true")
    p.add_argument("--num_devices", type=int, default=0)
    p.add_argument("--worker_rank", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    p.add_argument("--output_path", default="")
    return p.parse_args()


def _parse_defs(spec: str) -> tuple[str, ...]:
    out = []
    for d in spec.split(","):
        d = d.strip()
        if d and d in DEF_TAG:
            out.append(d)
    if not out:
        raise ValueError(f"no valid defs in {spec!r}")
    return tuple(out)


def _device(args=None):
    from Investigation.eval.dist_utils import get_accelerator, local_device, device_type

    if args is not None and args.num_workers > 1:
        return local_device(0)
    if device_type() == "npu":
        return local_device(0)
    return str(get_accelerator().device)


def _worker_argv(extra_args: list[str]) -> list[str]:
    skip = {"--num_devices", "--main_port", "--worker_rank", "--num_workers", "--output_path"}
    out, i = [], 0
    while i < len(extra_args):
        if extra_args[i] in skip:
            i += 2 if i + 1 < len(extra_args) else 1
            continue
        out.append(extra_args[i])
        i += 1
    return out


def _make_random_basis(D: int, rank: int, seed: int, device) -> torch.Tensor:
    rank = max(int(rank), 1)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    M = torch.randn(D, rank, generator=g, dtype=torch.float32)
    Q, _ = torch.linalg.qr(M)
    return Q[:, :rank].contiguous().to(device)


def _selected_scores(h: torch.Tensor, rows: torch.Tensor, topk_idx: torch.Tensor):
    sel = rows[topk_idx]
    _, S, Vh = torch.linalg.svd(sel, full_matrices=False)
    proj = torch.einsum("td,tkd->tk", h, Vh)
    smax = S.amax(dim=1, keepdim=True).clamp(min=1e-12)
    mask = (S > RANK_TOL * smax).float()
    num = (mask * proj * proj).sum(dim=1)
    den = (h * h).sum(dim=1).clamp(min=1e-8)
    return num / den, mask.sum(dim=1)


def run_capture(args, rank: int = 0, world_size: int = 1) -> None:
    defs = _parse_defs(args.defs)
    dev = _device(args)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(dev)
    model.eval()
    for pm in model.parameters():
        pm.requires_grad = False

    calib = build_or_load_calibration(
        model, tok, dev, args.calib_dir, args.model_path,
        max_samples=args.calib_samples, max_length=args.max_length, force=args.force_calib,
    )
    subspaces = SubspaceCache().build_from_model(model, calib=calib).to(dev)
    moe_idxs = subspaces.moe_layer_indices
    D = subspaces.get(moe_idxs[0]).A["router_visible"].shape[1]

    layer_ranks = {}
    shared_basis = {}
    perdef_basis = {}
    for L in moe_idxs:
        ls = subspaces.get(L)
        layer_ranks[L] = {}
        ranks = []
        for d in defs:
            tg = DEF_TAG[d]
            r = int(ls.Q[d].shape[1])
            layer_ranks[L][tg] = r
            ranks.append(r)
            seed_off = {"parameter_flow": 0, "router_visible": 500, "activation_centroid": 1000, "expert_pca": 1500}
            seed_def = args.base_seed + seed_off.get(d, 2000) + L
            perdef_basis[(L, d)] = _make_random_basis(D, r, seed_def, dev)
        K = max(ranks)
        shared_basis[L] = _make_random_basis(D, K, args.base_seed + L, dev)

    captured = {}
    handles = []
    layers = model.model.layers

    def make_hook(idx):
        def pre_hook(module, inp):
            captured[idx] = inp[0].detach()
        return pre_hook

    for idx in moe_idxs:
        handles.append(layers[idx].mlp.register_forward_pre_hook(make_hook(idx)))

    columns = ["seq_id", "pos", "token_id", "loss", "correct"]
    for L in moe_idxs:
        columns.append(f"random_shared_L{L}")
        for d in defs:
            tg = DEF_TAG[d]
            columns += [f"global_{tg}_L{L}", f"selected_{tg}_L{L}",
                        f"random_{tg}_L{L}", f"sel_rank_{tg}_L{L}"]
    writer = ShardWriter(args.output_dir, args.shard_size, columns, rank=rank)

    from Investigation.subspace import subspace_score
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    ds = ds.filter(lambda x: len(x["text"].strip()) > 0)
    n_total = len(ds)
    seq_ids = list(range(rank, n_total, world_size))
    if world_size > 1:
        ds = ds.select(seq_ids)

    n_tokens_local = 0
    with torch.no_grad():
        for seq_id, ex in zip(seq_ids, ds):
            enc = tok(ex["text"], truncation=True, max_length=args.max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(dev)
            S = input_ids.shape[1]
            if S < 2:
                continue
            captured.clear()
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0].float()
            shift_logits = logits[:-1]
            shift_labels = input_ids[0, 1:]
            nll = F.cross_entropy(shift_logits, shift_labels, reduction="none")
            pred = shift_logits.argmax(dim=-1)
            correct = (pred == shift_labels)

            per_layer = {}
            for L in moe_idxs:
                h = captured[L][0][:-1].float()
                ls = subspaces.get(L)
                gate_w = ls.A["router_visible"]
                scores = torch.softmax(h @ gate_w.T, dim=-1)
                topk_idx = torch.topk(scores, k=min(args.top_k, scores.shape[-1]),
                                      dim=-1, sorted=False).indices
                r_shared = subspace_score(h, shared_basis[L])
                per_layer[(L, "random_shared")] = r_shared.cpu()
                for d in defs:
                    tg = DEF_TAG[d]
                    g_sc = subspace_score(h, ls.Q[d])
                    r_sc = subspace_score(h, perdef_basis[(L, d)])
                    s_sc, s_rk = _selected_scores(h, ls.A[d], topk_idx)
                    per_layer[(L, f"global_{tg}")] = g_sc.cpu()
                    per_layer[(L, f"selected_{tg}")] = s_sc.cpu()
                    per_layer[(L, f"random_{tg}")] = r_sc.cpu()
                    per_layer[(L, f"sel_rank_{tg}")] = s_rk.cpu()

            for t in range(S - 1):
                row = {
                    "seq_id": seq_id,
                    "pos": t,
                    "token_id": int(shift_labels[t].item()),
                    "loss": float(nll[t].item()),
                    "correct": int(correct[t].item()),
                }
                for L in moe_idxs:
                    row[f"random_shared_L{L}"] = float(per_layer[(L, "random_shared")][t].item())
                    for d in defs:
                        tg = DEF_TAG[d]
                        row[f"global_{tg}_L{L}"] = float(per_layer[(L, f"global_{tg}")][t].item())
                        row[f"selected_{tg}_L{L}"] = float(per_layer[(L, f"selected_{tg}")][t].item())
                        row[f"random_{tg}_L{L}"] = float(per_layer[(L, f"random_{tg}")][t].item())
                        row[f"sel_rank_{tg}_L{L}"] = int(per_layer[(L, f"sel_rank_{tg}")][t].item())
                writer.add(row)
                n_tokens_local += 1

    writer.flush()
    for hd in handles:
        hd.remove()

    if rank == 0:
        shared_ranks = {str(L): max(layer_ranks[L].values()) for L in moe_idxs}
        meta = {
            "base_seed": args.base_seed,
            "seed_rule": "shared: base_seed+L; pf: base_seed+L; rv: base_seed+500+L; ac: base_seed+1000+L",
            "haar_mode": "shared+per_def",
            "shared_rank": shared_ranks,
            "hidden_dim": int(D),
            "top_k": args.top_k,
            "rank_tol": RANK_TOL,
            "moe_layers": moe_idxs,
            "layer_effective_rank": layer_ranks,
            "n_sequences_total": n_total,
            "n_tokens_rank0": n_tokens_local,
            "world_size": world_size,
            "model_path": os.path.abspath(args.model_path),
            "dataset": "wikitext-2-raw-v1/test",
            "max_samples": args.max_samples,
            "max_length": args.max_length,
            "calib_samples": args.calib_samples,
            "definitions": list(defs),
            "score_type": "subspace",
        }
        with open(os.path.join(args.output_dir, "geom_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        print(f"[geom] wrote {args.output_dir}/geom_meta.json")
    print(f"[geom] rank{rank} done. shards in {args.output_dir} (local tokens={n_tokens_local})")


def main():
    args = parse_args()
    from Investigation.eval.dist_utils import detect_num_devices, launch_independent_workers

    if args.num_workers > 1:
        print(f"[geom] worker rank={args.worker_rank}/{args.num_workers} device={_device(args)}")
        run_capture(args, rank=args.worker_rank, world_size=args.num_workers)
        return

    nd = detect_num_devices(args.num_devices if args.num_devices > 0 else None)
    if nd > 1:
        os.makedirs(args.output_dir, exist_ok=True)
        worker_args = _worker_argv(sys.argv[1:])
        print(f"[geom] launching {nd} independent workers (staggered model load, no accelerate)")
        rc = launch_independent_workers(
            os.path.abspath(__file__), nd, worker_args, args.output_dir,
        )
        sys.exit(0 if rc == 0 else rc)

    print(f"[geom] single-device capture on {_device(args)}")
    run_capture(args, rank=0, world_size=1)


if __name__ == "__main__":
    main()
