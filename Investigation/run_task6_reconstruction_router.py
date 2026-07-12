#!/usr/bin/env python3
# coding=utf-8
"""Task 6: reconstruction-router intervention.

Compares router top-k, PF/RV row alignment top-k, and PF/RV span-reconstruction
top-k as counterfactual routers. Extends Task 5 with a set-level (greedy OMP /
exact constrained) selector and reconstruction-derived gate weight policies.

Reuses the Task 5 model/data/patch/metric infrastructure. Batch size is 1
(sequence by sequence), matching the other analysis scripts.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import shutil
import sys
import time
import types
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)
INVESTIGATION_DIR = Path(__file__).resolve().parent

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.calibration import build_or_load_calibration
from Investigation.run_correlation import ShardWriter
from Investigation.subspace import SubspaceCache, subspace_score
from Investigation.task5_alignment import (
    row_alignment_scores,
    rowwise_topk_overlap,
    selected_subspace_scores,
)
from Investigation.run_task5_alignment_overlap import (
    _capture_moe_inputs,
    _load_dataset,
    _load_model_and_tokenizer,
    _next_token_distribution_metrics,
    _quantile_value,
    _router_batch,
    _router_uncertainty,
    _token_loss_and_correct,
)
from Investigation.task6_reconstruction import (
    add_recon_topn,
    candidate_mask_from_ids,
    compute_gate_weights_for_selected,
    correlations,
    exact_recon_topk_candidate,
    gram_matrix,
    greedy_recon_topk,
    keep_topn_plus_recon_tail,
    normalize_rows,
    ridge_alpha_for_idx,
    row_alignment_topk,
    solve_gate_weights_nnls_or_simplex,
    swap_low_with_recon,
)

EPS = 1e-8

PLAN_TEXT = """# Task 6 Plan: PF/RV span-reconstruction router intervention

见 Docs/pf_coverage_reconstruction_vs_alignment。核心增量：把只作为离线 selector 的
greedy coverage objective 推进到真实 counterfactual forward routing，并同时比较
PF reconstruction 与 RV reconstruction、all64 与 router top-m 候选范围。

- selector: baseline_router / {pf,rv}_row_alignment / {pf,rv}_greedy_recon(all64|router_topm) / {pf,rv}_exact_router12
- gate policy: router_logits_restricted_softmax, ridge_alpha_pos_norm (minimal);
  matched_native_mass, marginal_gain_softmax, nnls_norm, simplex_ls (optional)
- intervention: replace_selected_experts, keep_router_top3_plus_recon_tail, swap1, swap2, add_recon_top3_native_mass
- metrics: mean/median delta NLL, frac(<0), accuracy, delta true-logit/margin/entropy, KL,
  coverage/missing/coverage_gain/missing_reduction, overlap, gate/alpha stats
- subgroups: all / loss quartile / high pf missing / low overlap / high risk
"""

_PROTO_NAME = {
    "pf": "parameter_flow",
    "rv": "router_visible",
    "ac": "activation_centroid",
    "pc": "expert_pca",
}

_SELECTOR_SPECS = {
    # name -> (prototype, method, candidate_range)
    "pf_row_alignment": ("pf", "row", "all64"),
    "rv_row_alignment": ("rv", "row", "all64"),
    "ac_row_alignment": ("ac", "row", "all64"),
    "pc_row_alignment": ("pc", "row", "all64"),
    "pf_greedy_all64": ("pf", "greedy", "all64"),
    "rv_greedy_all64": ("rv", "greedy", "all64"),
    "ac_greedy_all64": ("ac", "greedy", "all64"),
    "pc_greedy_all64": ("pc", "greedy", "all64"),
    "pf_greedy_router12": ("pf", "greedy", "router12"),
    "pf_greedy_router16": ("pf", "greedy", "router16"),
    "pf_greedy_router24": ("pf", "greedy", "router24"),
    "rv_greedy_router12": ("rv", "greedy", "router12"),
    "rv_greedy_router16": ("rv", "greedy", "router16"),
    "rv_greedy_router24": ("rv", "greedy", "router24"),
    "ac_greedy_router16": ("ac", "greedy", "router16"),
    "pc_greedy_router16": ("pc", "greedy", "router16"),
    "pf_exact_router12": ("pf", "exact", "router12"),
    "rv_exact_router12": ("rv", "exact", "router12"),
    "ac_exact_router12": ("ac", "exact", "router12"),
    "pc_exact_router12": ("pc", "exact", "router12"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite")
    p.add_argument("--output_dir", default=str(INVESTIGATION_DIR / "results/exp_geom/task6"))
    p.add_argument("--plots_dir", default=str(INVESTIGATION_DIR / "results/exp_geom/plots"))
    p.add_argument("--calib_dir", default=str(INVESTIGATION_DIR / "results/sweep"))
    p.add_argument("--calib_file", default="")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--calib_samples", type=int, default=500)
    p.add_argument("--top_k", type=int, default=6)
    p.add_argument("--layers", default="19,23")
    p.add_argument("--ridge", type=float, default=1e-4)
    p.add_argument("--gate_temperature", type=float, default=1.0)
    p.add_argument(
        "--selectors",
        default=(
            "pf_row_alignment,rv_row_alignment,ac_row_alignment,pc_row_alignment,"
            "pf_greedy_all64,rv_greedy_all64,ac_greedy_all64,pc_greedy_all64,"
            "pf_greedy_router16,rv_greedy_router16,ac_greedy_router16,pc_greedy_router16"
        ),
    )
    p.add_argument(
        "--interventions",
        default="replace_selected_experts,keep_router_top3_plus_recon_tail",
    )
    p.add_argument("--weight_policies", default="router_logits_restricted_softmax,ridge_alpha_pos_norm")
    p.add_argument("--exact_max_tokens", type=int, default=4000, help="cap tokens for exact selector offline")
    p.add_argument("--skip_distribution_metrics", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard_size", type=int, default=100000)
    p.add_argument("--skip_offline", action="store_true")
    p.add_argument("--skip_counterfactual", action="store_true")
    p.add_argument("--skip_analysis", action="store_true")
    p.add_argument("--force_calib", action="store_true")
    p.add_argument("--device", default="")
    return p.parse_args()


def _device(args) -> str:
    if args.device:
        return args.device
    # Prefer the NPU with the most free memory (avoids busy/OOM devices and the
    # silent CPU fallback that happens when an invalid device index is visible).
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available() and torch.npu.device_count() > 0:
            best, best_free = 0, -1
            for i in range(torch.npu.device_count()):
                free, _ = torch.npu.mem_get_info(i)
                if free > best_free:
                    best, best_free = i, free
            return f"npu:{best}"
    except Exception:
        pass
    from Investigation.eval.dist_utils import get_accelerator

    return str(get_accelerator().device)


def _parse_int_list(spec: str, valid: Sequence[int] | None = None) -> List[int]:
    if spec == "auto":
        return list(valid or [])
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if valid is not None:
        valid_set = set(valid)
        out = [x for x in out if x in valid_set]
    return sorted(dict.fromkeys(out))


def _split_csv(spec: str) -> List[str]:
    return [x.strip() for x in spec.split(",") if x.strip()]


def _clear_shards(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    for pattern in ("shard_*.parquet", "shard_*.csv"):
        for file in path.glob(pattern):
            file.unlink()


def _candidate_range_m(candidate_range: str) -> int | None:
    if candidate_range == "all64":
        return None
    if candidate_range.startswith("router"):
        return int(candidate_range[len("router"):])
    raise ValueError(f"unknown candidate_range: {candidate_range}")


def _router_candidates(router_logits: torch.Tensor, m: int) -> torch.Tensor:
    mm = min(int(m), router_logits.shape[1])
    return torch.topk(router_logits.float(), k=mm, dim=-1, sorted=True).indices.long()


def _select_ids(
    method: str,
    candidate_range: str,
    x: torch.Tensor,
    P_norm: torch.Tensor,
    G: torch.Tensor,
    c: torch.Tensor,
    router_logits: torch.Tensor,
    k: int,
    ridge: float,
):
    """Return dict with selected_ids [T,k], and optional alpha_ridge/marginal_gains."""
    m = _candidate_range_m(candidate_range)
    cand_mask = None
    cand_ids = None
    if m is not None:
        cand_ids = _router_candidates(router_logits, m)
        cand_mask = candidate_mask_from_ids(cand_ids, P_norm.shape[0])
    if method == "row":
        sel = row_alignment_topk(c, k, cand_mask=cand_mask)
        alpha, _ = ridge_alpha_for_idx(c, G, sel, ridge=ridge)
        return {"selected_ids": sel, "alpha_ridge": alpha, "marginal_gains": None}
    if method == "greedy":
        return greedy_recon_topk(x, P_norm, G, k, cand_mask=cand_mask, ridge=ridge)
    if method == "exact":
        if cand_ids is None:
            raise ValueError("exact selector requires a router top-m candidate range")
        out = exact_recon_topk_candidate(c, G, cand_ids, k=k, ridge=ridge)
        out["marginal_gains"] = None
        return out
    raise ValueError(f"unknown selector method: {method}")


# ----------------------------- offline geometry ----------------------------- #


def _make_offline_columns() -> List[str]:
    cols = [
        "seq_id", "pos", "token_id", "loss", "correct", "layer", "selector",
        "prototype", "candidate_range",
        "global_energy", "selected_energy", "coverage", "missing",
        "router_selected_energy", "router_coverage", "router_missing",
        "coverage_gain_vs_router", "missing_reduction_vs_router",
        "overlap_with_router_topk", "overlap_with_align_topk", "jaccard_router", "jaccard_align",
        "recon_score", "cond_G",
        "router_top1", "align_top1", "recon_top1",
        "top1_align_vs_recon", "top1_router_vs_recon", "top1_align_vs_router",
        "spearman_alpha_logit", "spearman_abs_alpha_logit",
    ]
    for i in range(6):
        cols += [f"sel_id_{i}", f"alpha_{i}", f"logit_{i}", f"align_score_{i}"]
    return cols


def _spearman_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    """Spearman rank corr for 1D tensors; nan if degenerate."""
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    if af.numel() < 2:
        return float("nan")
    ra = af.argsort().argsort().float()
    rb = bf.argsort().argsort().float()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = (ra.norm() * rb.norm()).clamp(min=1e-12)
    return float((ra * rb).sum().item() / den.item())


def _cond_gss(G: torch.Tensor, idx: torch.Tensor, ridge: float) -> torch.Tensor:
    """Per-token cond(G_SS + ridge I). idx [T,k] -> [T]."""
    idx = idx.long()
    T, k = idx.shape
    rows_idx = idx.unsqueeze(2).expand(T, k, k)
    cols_idx = idx.unsqueeze(1).expand(T, k, k)
    G_SS = G.float()[rows_idx, cols_idx].clone()
    G_SS = G_SS + ridge * torch.eye(k, device=G.device).unsqueeze(0)
    eigs = torch.linalg.eigvalsh(G_SS).clamp(min=1e-12)
    return (eigs[:, -1] / eigs[:, 0]).float()


def run_offline(args, model, tok, subspaces, layers: List[int], selectors: List[str], device: str):
    offline_dir = Path(args.output_dir) / "offline"
    _clear_shards(offline_dir)
    writer = ShardWriter(str(offline_dir), args.shard_size, _make_offline_columns())
    ds = _load_dataset(args.max_samples)
    decoder_layers = model.model.layers if hasattr(model, "model") else model.layers
    k = args.top_k
    n_tokens = 0
    t_start = time.perf_counter()
    exact_budget = {s: args.exact_max_tokens for s in selectors}

    with torch.no_grad():
        for seq_id, ex in enumerate(ds):
            enc = tok(ex["text"], truncation=True, max_length=args.max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            captured, handles = _capture_moe_inputs(model, layers)
            out = model(input_ids=input_ids, use_cache=False)
            for hd in handles:
                hd.remove()
            loss, correct, shift_labels = _token_loss_and_correct(out.logits, input_ids)
            T = int(input_ids.shape[1] - 1)
            n_tokens += T

            for layer in layers:
                ls = subspaces.get(layer)
                h = captured[layer][0, :-1].float()
                moe = decoder_layers[layer].mlp
                router_topk, _rw, router_logits, _rs = _router_batch(moe, h)
                kk = min(k, ls.A["router_visible"].shape[0])
                protos = {}
                for pname, aname in _PROTO_NAME.items():
                    if aname not in ls.A:
                        continue
                    P = ls.A[aname].to(h.device)
                    Pn = normalize_rows(P)
                    c = correlations(h, Pn)
                    align_topk = row_alignment_topk(c, kk)
                    protos[pname] = {
                        "P_norm": Pn,
                        "G": gram_matrix(Pn),
                        "c": c,
                        "Q": ls.Q[aname].to(h.device),
                        "rows": P,
                        "align_topk": align_topk,
                        "align_scores": c * c,
                    }

                router_top1 = router_topk[:, 0]

                for selector in selectors:
                    if selector not in _SELECTOR_SPECS:
                        raise KeyError(f"unknown selector: {selector}")
                    prototype, method, crange = _SELECTOR_SPECS[selector]
                    if prototype not in protos:
                        continue
                    pr = protos[prototype]
                    if method == "exact":
                        if exact_budget[selector] <= 0:
                            continue
                        take = min(T, exact_budget[selector])
                        exact_budget[selector] -= take
                    else:
                        take = T
                    sub = _select_ids(
                        method, crange, h[:take], pr["P_norm"], pr["G"], pr["c"][:take],
                        router_logits[:take], kk, args.ridge,
                    )
                    sel_ids = sub["selected_ids"]
                    alpha = sub.get("alpha_ridge")
                    if alpha is None:
                        alpha, _ = ridge_alpha_for_idx(pr["c"][:take], pr["G"], sel_ids, ridge=args.ridge)
                    global_e = subspace_score(h[:take], pr["Q"])
                    sel_e, _ = selected_subspace_scores(h[:take], pr["rows"], sel_ids)
                    router_e, _ = selected_subspace_scores(h[:take], pr["rows"], router_topk[:take, :kk])
                    coverage = sel_e / (global_e + EPS)
                    router_cov = router_e / (global_e + EPS)
                    missing = global_e - sel_e
                    router_missing = global_e - router_e
                    align_topk = pr["align_topk"][:take]
                    overlap_router, jacc_router = rowwise_topk_overlap(router_topk[:take, :kk], sel_ids)
                    overlap_align, jacc_align = rowwise_topk_overlap(align_topk, sel_ids)
                    recon = sub.get("coverage_score")
                    cond_g = _cond_gss(pr["G"], sel_ids, args.ridge)
                    recon_top1 = sel_ids[:, 0]
                    align_top1 = align_topk[:, 0]
                    logits_sel = router_logits[:take].gather(1, sel_ids)
                    align_sel = pr["align_scores"][:take].gather(1, sel_ids)
                    for t in range(take):
                        sp_al = _spearman_1d(alpha[t], logits_sel[t])
                        sp_aal = _spearman_1d(alpha[t].abs(), logits_sel[t])
                        row = {
                            "seq_id": int(seq_id), "pos": int(t),
                            "token_id": int(shift_labels[t].item()),
                            "loss": float(loss[t].item()), "correct": int(correct[t].item()),
                            "layer": int(layer), "selector": selector,
                            "prototype": prototype, "candidate_range": crange,
                            "global_energy": float(global_e[t].item()),
                            "selected_energy": float(sel_e[t].item()),
                            "coverage": float(coverage[t].item()),
                            "missing": float(missing[t].item()),
                            "router_selected_energy": float(router_e[t].item()),
                            "router_coverage": float(router_cov[t].item()),
                            "router_missing": float(router_missing[t].item()),
                            "coverage_gain_vs_router": float((coverage[t] - router_cov[t]).item()),
                            "missing_reduction_vs_router": float((router_missing[t] - missing[t]).item()),
                            "overlap_with_router_topk": int(overlap_router[t].item()),
                            "overlap_with_align_topk": int(overlap_align[t].item()),
                            "jaccard_router": float(jacc_router[t].item()),
                            "jaccard_align": float(jacc_align[t].item()),
                            "recon_score": float(recon[t].item()) if recon is not None else float("nan"),
                            "cond_G": float(cond_g[t].item()),
                            "router_top1": int(router_top1[t].item()),
                            "align_top1": int(align_top1[t].item()),
                            "recon_top1": int(recon_top1[t].item()),
                            "top1_align_vs_recon": int(align_top1[t].item() == recon_top1[t].item()),
                            "top1_router_vs_recon": int(router_top1[t].item() == recon_top1[t].item()),
                            "top1_align_vs_router": int(align_top1[t].item() == router_top1[t].item()),
                            "spearman_alpha_logit": sp_al,
                            "spearman_abs_alpha_logit": sp_aal,
                        }
                        for i in range(kk):
                            row[f"sel_id_{i}"] = int(sel_ids[t, i].item())
                            row[f"alpha_{i}"] = float(alpha[t, i].item())
                            row[f"logit_{i}"] = float(logits_sel[t, i].item())
                            row[f"align_score_{i}"] = float(align_sel[t, i].item())
                        for i in range(kk, 6):
                            row[f"sel_id_{i}"] = -1
                            row[f"alpha_{i}"] = float("nan")
                            row[f"logit_{i}"] = float("nan")
                            row[f"align_score_{i}"] = float("nan")
                        writer.add(row)
            if (seq_id + 1) % 25 == 0:
                print(f"[task6/offline] seq={seq_id + 1} tokens={n_tokens} elapsed={time.perf_counter() - t_start:.1f}s")
    writer.flush()
    return offline_dir


# ----------------------------- counterfactual ----------------------------- #


def _build_final_idx(
    intervention: str,
    sel_ids: torch.Tensor,
    router_topk: torch.Tensor,
    router_weight: torch.Tensor,
    k: int,
):
    base = router_topk[:, :k].long()
    if intervention == "replace_selected_experts":
        return sel_ids.long()
    if intervention == "keep_router_top3_plus_recon_tail":
        return keep_topn_plus_recon_tail(base, sel_ids, k=k, keep_n=3)
    if intervention == "swap1":
        return swap_low_with_recon(base, router_weight[:, :k], sel_ids, k=k, n_swap=1)
    if intervention == "swap2":
        return swap_low_with_recon(base, router_weight[:, :k], sel_ids, k=k, n_swap=2)
    if intervention == "add_recon_top3_native_mass":
        return add_recon_topn(base, sel_ids, n=3)
    raise ValueError(f"unknown intervention: {intervention}")


def _gate_weights(
    policy: str,
    idx: torch.Tensor,
    c: torch.Tensor,
    G: torch.Tensor,
    P_norm: torch.Tensor,
    x: torch.Tensor,
    router_logits: torch.Tensor,
    base_topk_weights: torch.Tensor,
    marginal_gains: torch.Tensor | None,
    ridge: float,
    temperature: float,
):
    if policy in ("router_logits_restricted_softmax", "matched_native_mass"):
        return compute_gate_weights_for_selected(
            idx, router_logits, base_topk_weights, policy, temperature=temperature,
        )
    if policy in ("ridge_alpha_pos_norm", "abs_alpha_softmax"):
        alpha, _ = ridge_alpha_for_idx(c, G, idx, ridge=ridge)
        return compute_gate_weights_for_selected(
            idx, router_logits, base_topk_weights, policy, alpha=alpha, temperature=temperature,
        )
    if policy == "marginal_gain_softmax":
        if marginal_gains is None or marginal_gains.shape[1] != idx.shape[1]:
            raise ValueError("marginal_gain_softmax only valid for replace_selected_experts on greedy selectors")
        return compute_gate_weights_for_selected(
            idx, router_logits, base_topk_weights, policy, marginal_gains=marginal_gains,
            temperature=temperature,
        )
    if policy in ("nnls_norm", "simplex_ls"):
        P_S = P_norm[idx.long()]  # [T, K, D]
        return solve_gate_weights_nnls_or_simplex(P_S, x, policy)
    raise ValueError(f"unknown weight policy: {policy}")


@contextlib.contextmanager
def patch_reconstruction_routing(
    model,
    layer_idx: int,
    P_norm: torch.Tensor,
    G: torch.Tensor,
    method: str,
    candidate_range: str,
    intervention: str,
    weight_policy: str,
    top_k: int,
    ridge: float,
    temperature: float,
    stats_sink: dict | None = None,
):
    layers = model.model.layers if hasattr(model, "model") else model.layers
    layer = layers[layer_idx]
    original_forward = layer.forward

    def patched_forward(
        self_layer,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        **kwargs,
    ):
        residual = hidden_states
        hs = self_layer.input_layernorm(hidden_states)
        attn_out, self_attn_weights, present_key_value = self_layer.self_attn(
            hidden_states=hs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_after_attn = residual + attn_out
        residual = hidden_after_attn
        moe_input = self_layer.post_attention_layernorm(hidden_after_attn)
        B, S, D = moe_input.shape
        if B != 1:
            raise ValueError("Task6 counterfactual expects batch_size=1")
        h_flat = moe_input.reshape(-1, D).float()
        moe = self_layer.mlp
        router_topk, router_weight, logits, _scores = _router_batch(moe, h_flat)
        k = min(top_k, router_topk.shape[1])
        Pn = P_norm.to(h_flat.device)
        Gd = G.to(h_flat.device)
        c = correlations(h_flat, Pn)
        sub = _select_ids(method, candidate_range, h_flat, Pn, Gd, c, logits, k, ridge)
        sel_ids = sub["selected_ids"]
        idx = _build_final_idx(intervention, sel_ids, router_topk, router_weight, k)
        weights = _gate_weights(
            weight_policy, idx, c, Gd, Pn, h_flat, logits, router_weight[:, :k],
            sub.get("marginal_gains"), ridge, temperature,
        ).to(dtype=h_flat.dtype)

        if stats_sink is not None:
            gw = weights.float().clamp(min=EPS)
            stats_sink["gate_entropy"] = (-(gw / gw.sum(-1, keepdim=True) *
                                            (gw / gw.sum(-1, keepdim=True)).log()).sum(-1)).detach().cpu()
            stats_sink["gate_max"] = weights.float().max(dim=-1).values.detach().cpu()
            if "alpha_ridge" in sub and sub.get("marginal_gains") is not None:
                pass
            alpha_full, _ = ridge_alpha_for_idx(c, Gd, idx, ridge=ridge)
            stats_sink["num_negative_alpha"] = (alpha_full < 0).sum(-1).float().detach().cpu()
            stats_sink["alpha_l2_norm"] = alpha_full.norm(dim=-1).detach().cpu()

        y = moe.moe_infer(h_flat.to(moe_input.dtype), idx, weights).view(B, S, D)
        if getattr(moe.config, "n_shared_experts", None) is not None:
            y = y + moe.shared_experts(moe_input)
        hidden_states_out = residual + y
        outputs = (hidden_states_out,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        return outputs

    layer.forward = types.MethodType(patched_forward, layer)
    try:
        yield
    finally:
        layer.forward = original_forward


def _make_cf_columns() -> List[str]:
    return [
        "seq_id", "pos", "token_id", "layer", "selector", "prototype", "candidate_range",
        "intervention", "weight_policy",
        "loss_base", "loss_cf", "delta_loss", "correct_base", "correct_cf",
        "true_logit_base", "true_logit_cf", "delta_true_logit",
        "margin_base", "margin_cf", "delta_margin",
        "entropy_base", "entropy_cf", "delta_entropy", "kl_base_cf",
        "gate_entropy", "gate_max", "num_negative_alpha", "alpha_l2_norm",
    ]


def _compatible(policy: str, intervention: str) -> bool:
    if policy == "marginal_gain_softmax" and intervention != "replace_selected_experts":
        return False
    return True


def run_counterfactual(args, model, tok, subspaces, layers: List[int], selectors: List[str], device: str):
    cf_dir = Path(args.output_dir) / "counterfactual"
    _clear_shards(cf_dir)
    writer = ShardWriter(str(cf_dir), args.shard_size, _make_cf_columns())
    ds = _load_dataset(args.max_samples)
    interventions = _split_csv(args.interventions)
    policies = _split_csv(args.weight_policies)
    include_distribution = not args.skip_distribution_metrics
    t_start = time.perf_counter()

    proto_cache: dict = {}

    with torch.no_grad():
        for seq_id, ex in enumerate(ds):
            enc = tok(ex["text"], truncation=True, max_length=args.max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            base_out = model(input_ids=input_ids, use_cache=False)
            base_loss, base_correct, shift_labels = _token_loss_and_correct(base_out.logits, input_ids)
            base_metrics = _next_token_distribution_metrics(base_out.logits, shift_labels, include_distribution)
            for layer in layers:
                ls = subspaces.get(layer)
                if layer not in proto_cache:
                    proto_cache[layer] = {}
                    for pname, aname in _PROTO_NAME.items():
                        if aname not in ls.A:
                            continue
                        Pn = normalize_rows(ls.A[aname].to(device))
                        proto_cache[layer][pname] = {"P_norm": Pn, "G": gram_matrix(Pn)}
                for selector in selectors:
                    if selector not in _SELECTOR_SPECS:
                        raise KeyError(f"unknown selector: {selector}")
                    prototype, method, crange = _SELECTOR_SPECS[selector]
                    if prototype not in proto_cache[layer]:
                        continue
                    pr = proto_cache[layer][prototype]
                    for intervention in interventions:
                        for policy in policies:
                            if not _compatible(policy, intervention):
                                continue
                            stats = {}
                            with patch_reconstruction_routing(
                                model, layer, pr["P_norm"], pr["G"], method, crange,
                                intervention, policy, args.top_k, args.ridge, args.gate_temperature,
                                stats_sink=stats,
                            ):
                                cf_out = model(input_ids=input_ids, use_cache=False)
                            cf_loss, cf_correct, _ = _token_loss_and_correct(cf_out.logits, input_ids)
                            cf_metrics = _next_token_distribution_metrics(cf_out.logits, shift_labels, include_distribution)
                            if include_distribution:
                                kl = (base_metrics["probs"] * (base_metrics["log_probs"] - cf_metrics["log_probs"])).sum(dim=-1)
                            else:
                                kl = torch.full_like(base_loss, float("nan"))
                            ge = stats.get("gate_entropy")
                            gm = stats.get("gate_max")
                            nna = stats.get("num_negative_alpha")
                            al2 = stats.get("alpha_l2_norm")
                            for t in range(input_ids.shape[1] - 1):
                                writer.add({
                                    "seq_id": int(seq_id), "pos": int(t),
                                    "token_id": int(shift_labels[t].item()),
                                    "layer": int(layer), "selector": selector,
                                    "prototype": prototype, "candidate_range": crange,
                                    "intervention": intervention, "weight_policy": policy,
                                    "loss_base": float(base_loss[t].item()),
                                    "loss_cf": float(cf_loss[t].item()),
                                    "delta_loss": float((cf_loss[t] - base_loss[t]).item()),
                                    "correct_base": int(base_correct[t].item()),
                                    "correct_cf": int(cf_correct[t].item()),
                                    "true_logit_base": float(base_metrics["true_logit"][t].item()),
                                    "true_logit_cf": float(cf_metrics["true_logit"][t].item()),
                                    "delta_true_logit": float((cf_metrics["true_logit"][t] - base_metrics["true_logit"][t]).item()),
                                    "margin_base": float(base_metrics["margin"][t].item()),
                                    "margin_cf": float(cf_metrics["margin"][t].item()),
                                    "delta_margin": float((cf_metrics["margin"][t] - base_metrics["margin"][t]).item()),
                                    "entropy_base": float(base_metrics["entropy"][t].item()),
                                    "entropy_cf": float(cf_metrics["entropy"][t].item()),
                                    "delta_entropy": float((cf_metrics["entropy"][t] - base_metrics["entropy"][t]).item()),
                                    "kl_base_cf": float(kl[t].item()),
                                    "gate_entropy": float(ge[t].item()) if ge is not None and t < len(ge) else float("nan"),
                                    "gate_max": float(gm[t].item()) if gm is not None and t < len(gm) else float("nan"),
                                    "num_negative_alpha": float(nna[t].item()) if nna is not None and t < len(nna) else float("nan"),
                                    "alpha_l2_norm": float(al2[t].item()) if al2 is not None and t < len(al2) else float("nan"),
                                })
            if (seq_id + 1) % 25 == 0:
                print(f"[task6/cf] seq={seq_id + 1} elapsed={time.perf_counter() - t_start:.1f}s")
    writer.flush()
    return cf_dir


# ----------------------------- analysis ----------------------------- #


def _load_shards(path: str | Path) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(str(path), "shard_*.parquet"))) + sorted(
        glob.glob(os.path.join(str(path), "shard_*.csv"))
    )
    if not files:
        raise FileNotFoundError(f"no shards found under {path}")
    dfs = [pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def _loss_quartile(loss: pd.Series) -> pd.Series:
    labels = ["Q1_low", "Q2", "Q3", "Q4_high"]
    return pd.qcut(loss, q=4, labels=labels, duplicates="drop")


def _token_level_loss_quartile_by_layer(cf: pd.DataFrame) -> pd.DataFrame:
    base = cf[["seq_id", "pos", "layer", "loss_base"]].drop_duplicates(
        subset=["seq_id", "pos", "layer"], keep="first"
    )
    base["loss_quartile_layer"] = (
        base.groupby("layer")["loss_base"].transform(lambda s: _loss_quartile(s)).astype(str)
    )
    return base[["seq_id", "pos", "layer", "loss_quartile_layer"]]


def _high_risk_mask(offline: pd.DataFrame) -> pd.DataFrame:
    """Per (layer) high-risk token flag using pf greedy/row offline rows.

    high PF global + high PF missing + low PF coverage on the PF prototype rows.
    """
    ref = offline[(offline.prototype == "pf")].copy()
    if ref.empty:
        return pd.DataFrame(columns=["seq_id", "pos", "layer", "high_risk"])
    # use one selector per (seq,pos,layer) to define token-level risk
    ref = ref.sort_values("selector").groupby(["seq_id", "pos", "layer"], as_index=False).first()
    out = []
    for layer, g in ref.groupby("layer"):
        g = g.copy()
        gq = g["global_energy"].quantile(0.75)
        mq = g["router_missing"].quantile(0.75)
        cq = g["router_coverage"].quantile(0.5)
        g["high_risk"] = (g["global_energy"] >= gq) & (g["router_missing"] >= mq) & (g["router_coverage"] <= cq)
        out.append(g[["seq_id", "pos", "layer", "high_risk"]])
    return pd.concat(out, ignore_index=True)


def analyze_task6(args, offline_dir: Path, cf_dir: Path | None, focus_layers: Sequence[int]):
    plots_root = Path(args.plots_dir)
    task6_dir = plots_root / "task6"
    task6_dir.mkdir(parents=True, exist_ok=True)
    (plots_root / "task6_plan.md").write_text(PLAN_TEXT, encoding="utf-8")

    offline = _load_shards(offline_dir)
    offline_summary = (
        offline.groupby(["selector", "prototype", "candidate_range", "layer"])
        .agg(
            count=("loss", "size"),
            mean_coverage=("coverage", "mean"),
            mean_missing=("missing", "mean"),
            mean_coverage_gain=("coverage_gain_vs_router", "mean"),
            mean_missing_reduction=("missing_reduction_vs_router", "mean"),
            mean_overlap_router=("overlap_with_router_topk", "mean"),
            mean_overlap_align=("overlap_with_align_topk", "mean"),
            mean_jaccard_router=("jaccard_router", "mean"),
            mean_jaccard_align=("jaccard_align", "mean"),
            mean_recon_score=("recon_score", "mean"),
            mean_cond_G=("cond_G", "mean"),
            frac_top1_align_vs_recon=("top1_align_vs_recon", "mean"),
            frac_top1_router_vs_recon=("top1_router_vs_recon", "mean"),
            frac_top1_align_vs_router=("top1_align_vs_router", "mean"),
            mean_spearman_alpha_logit=("spearman_alpha_logit", "mean"),
            mean_spearman_abs_alpha_logit=("spearman_abs_alpha_logit", "mean"),
        )
        .reset_index()
        .sort_values(["layer", "selector"])
    )
    offline_summary.to_csv(task6_dir / "task6_offline_summary.csv", index=False)

    high_risk = _high_risk_mask(offline)

    cf_summary = None
    if cf_dir is not None and Path(cf_dir).exists():
        cf = _load_shards(cf_dir)
        cf["loss_quartile_config"] = cf.groupby(["layer", "selector", "intervention", "weight_policy"])[
            "loss_base"
        ].transform(lambda s: _loss_quartile(s))
        token_loss_quartile = _token_level_loss_quartile_by_layer(cf)
        cf = cf.merge(token_loss_quartile, on=["seq_id", "pos", "layer"], how="left")
        cf = cf.merge(high_risk, on=["seq_id", "pos", "layer"], how="left")
        cf["high_risk"] = cf["high_risk"].fillna(False)
        cf["delta_correct"] = cf["correct_cf"] - cf["correct_base"]

        sample_cols = [
            "seq_id", "pos", "token_id", "layer", "selector", "prototype", "candidate_range",
            "intervention", "weight_policy",
            "loss_base", "loss_cf", "delta_loss", "loss_quartile_layer", "loss_quartile_config",
            "correct_base", "correct_cf", "delta_correct",
            "delta_true_logit", "delta_margin", "delta_entropy", "kl_base_cf",
            "gate_entropy", "gate_max", "num_negative_alpha", "alpha_l2_norm",
            "high_risk",
        ]
        cf[sample_cols].to_csv(task6_dir / "task6_counterfactual_samplewise.csv", index=False)

        def _agg(df: pd.DataFrame) -> pd.DataFrame:
            return (
                df.groupby(["layer", "selector", "prototype", "candidate_range", "intervention", "weight_policy"])
                .agg(
                    count=("delta_loss", "size"),
                    mean_delta_loss=("delta_loss", "mean"),
                    median_delta_loss=("delta_loss", "median"),
                    frac_delta_negative=("delta_loss", lambda x: float(np.mean(np.asarray(x) < 0))),
                    mean_delta_true_logit=("delta_true_logit", "mean"),
                    mean_delta_margin=("delta_margin", "mean"),
                    mean_delta_entropy=("delta_entropy", "mean"),
                    mean_kl=("kl_base_cf", "mean"),
                    base_acc=("correct_base", "mean"),
                    cf_acc=("correct_cf", "mean"),
                    mean_gate_entropy=("gate_entropy", "mean"),
                    mean_num_neg_alpha=("num_negative_alpha", "mean"),
                )
                .reset_index()
            )

        cf_summary = _agg(cf)
        cf_summary.to_csv(task6_dir / "task6_counterfactual_summary.csv", index=False)

        cf_hr = _agg(cf[cf.high_risk])
        cf_hr.insert(0, "subgroup", "high_risk")
        parts = [cf_hr]
        for q in ["Q1_low", "Q2", "Q3", "Q4_high"]:
            sub = cf[cf.loss_quartile_config.astype(str) == q]
            if sub.empty:
                continue
            a = _agg(sub)
            a.insert(0, "subgroup", f"loss_{q}")
            parts.append(a)
        cf_group = pd.concat(parts, ignore_index=True) if parts else None
        if cf_group is not None:
            cf_group.to_csv(task6_dir / "task6_counterfactual_by_subgroup.csv", index=False)

        layer_quartile = (
            cf.groupby(
                [
                    "layer", "selector", "prototype", "candidate_range",
                    "intervention", "weight_policy", "loss_quartile_layer",
                ]
            )
            .agg(
                count=("delta_loss", "size"),
                mean_delta_loss=("delta_loss", "mean"),
                median_delta_loss=("delta_loss", "median"),
                frac_delta_negative=("delta_loss", lambda x: float(np.mean(np.asarray(x) < 0))),
                mean_delta_correct=("delta_correct", "mean"),
            )
            .reset_index()
            .sort_values(
                ["layer", "selector", "intervention", "weight_policy", "loss_quartile_layer"]
            )
        )
        layer_quartile.to_csv(task6_dir / "task6_counterfactual_by_loss_quartile_layer.csv", index=False)

        _plot_cf(cf_summary, task6_dir, focus_layers)

    _write_report(task6_dir, offline_summary, cf_summary, focus_layers)
    summary_json = {
        "offline_selectors": sorted(offline["selector"].unique().tolist()),
        "layers": [int(x) for x in focus_layers],
        "n_offline_rows": int(len(offline)),
    }
    (task6_dir / "task6_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"[task6/analyze] wrote {task6_dir}")


def _plot_cf(cf_summary: pd.DataFrame, out_dir: Path, focus_layers: Sequence[int]):
    for layer in focus_layers:
        sub = cf_summary[cf_summary.layer == layer]
        if sub.empty:
            continue
        sub = sub.copy()
        sub["label"] = sub["selector"] + "/" + sub["intervention"] + "/" + sub["weight_policy"]
        sub = sub.sort_values("mean_delta_loss")
        fig, ax = plt.subplots(figsize=(9, max(3.0, 0.32 * len(sub))))
        ax.barh(sub["label"], sub["mean_delta_loss"], color="#1f77b4")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("mean delta NLL")
        ax.set_title(f"Task6 L{layer}: counterfactual mean delta NLL")
        fig.tight_layout()
        fig.savefig(out_dir / f"task6_delta_nll_L{layer}.png", dpi=120)
        plt.close(fig)


def _fmt(x, digits: int = 4) -> str:
    if pd.isna(x):
        return "nan"
    return f"{float(x):.{digits}f}"


def _write_report(out_dir: Path, offline_summary: pd.DataFrame, cf_summary: pd.DataFrame | None, focus_layers: Sequence[int]):
    lines = [
        "# Task 6: PF/RV Span-Reconstruction Router Intervention",
        "",
        "## 目的",
        "",
        "验证用 PF/RV expert prototype 的 span reconstruction (greedy OMP / exact) 选择 top-k 专家，"
        "作为 counterfactual router 是否比 router top-k / row alignment top-k 更少破坏 loss、更高 coverage。",
        "",
        "## 离线几何 (coverage / overlap)",
        "",
    ]
    for layer in focus_layers:
        sub = offline_summary[offline_summary.layer == layer].sort_values("mean_coverage", ascending=False)
        for _, r in sub.iterrows():
            lines.append(
                f"- L{int(r.layer)} `{r.selector}`: coverage `{_fmt(r.mean_coverage,3)}`, "
                f"coverage_gain_vs_router `{_fmt(r.mean_coverage_gain,3)}`, "
                f"missing_reduction `{_fmt(r.mean_missing_reduction,3)}`, "
                f"overlap(router) `{_fmt(r.mean_overlap_router,2)}/6`, "
                f"overlap(align) `{_fmt(getattr(r, 'mean_overlap_align', getattr(r, 'mean_overlap_pfrow', float('nan'))),2)}/6`."
            )
    if cf_summary is not None:
        lines += ["", "## Counterfactual forward (delta NLL)", ""]
        for layer in focus_layers:
            sub = cf_summary[cf_summary.layer == layer].sort_values("mean_delta_loss")
            for _, r in sub.iterrows():
                lines.append(
                    f"- L{int(r.layer)} `{r.selector}/{r.intervention}/{r.weight_policy}`: "
                    f"mean ΔNLL `{_fmt(r.mean_delta_loss)}`, median `{_fmt(r.median_delta_loss)}`, "
                    f"frac(Δ<0) `{_fmt(r.frac_delta_negative,3)}`, Δtrue-logit `{_fmt(r.mean_delta_true_logit)}`, "
                    f"KL `{_fmt(r.mean_kl)}`, acc `{_fmt(r.base_acc,3)}->{_fmt(r.cf_acc,3)}`, "
                    f"neg-alpha `{_fmt(r.mean_num_neg_alpha,2)}`."
                )
    lines += [
        "",
        "## 判断逻辑",
        "",
        "- reconstruction vs row alignment：更少增 loss / 更高 coverage 说明 row alignment 弱在忽略冗余。",
        "- all64 vs router_topm：若 all64 差而 router_topm 好，说明需保留 router 可执行候选约束。",
        "- coverage 提升但 loss 不改善：PF missing 更像 diagnostic marker，而非可通过 expert-id 替换修复的瓶颈。",
        "",
        "## 输出文件",
        "",
        "- `task6_offline_summary.csv`",
        "- `task6_counterfactual_summary.csv` / `task6_counterfactual_by_subgroup.csv`（若运行 counterfactual）",
        "- `task6_delta_nll_L*.png`",
    ]
    (out_dir / "task6_analysis_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_meta(args, layers: List[int], selectors: List[str]):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_path": os.path.abspath(args.model_path),
        "dataset": "wikitext-2-raw-v1/test",
        "max_samples": args.max_samples,
        "max_length": args.max_length,
        "top_k": args.top_k,
        "ridge": args.ridge,
        "layers": layers,
        "selectors": selectors,
        "interventions": _split_csv(args.interventions),
        "weight_policies": _split_csv(args.weight_policies),
        "gate_temperature": args.gate_temperature,
        "seed": args.seed,
    }
    (out_dir / "task6_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _copy_plan_to_results():
    doc = Path(AFBM_ROOT) / "Docs" / "pf_coverage_reconstruction_vs_alignment (1).md"
    dst_dir = INVESTIGATION_DIR / "results"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "task6_plan.md"
    if doc.exists():
        shutil.copyfile(doc, dst)
    else:
        dst.write_text(PLAN_TEXT, encoding="utf-8")


def main():
    args = parse_args()
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    device = _device(args)
    model, tok = _load_model_and_tokenizer(args.model_path, device)
    if args.calib_file:
        print(f"[calib] load explicit calibration file: {args.calib_file}")
        calib = torch.load(args.calib_file, map_location="cpu")
    else:
        calib = build_or_load_calibration(
            model, tok, device, args.calib_dir, args.model_path,
            max_samples=args.calib_samples, max_length=args.max_length, force=args.force_calib,
        )
    subspaces = SubspaceCache().build_from_model(model, calib=calib).to(device)
    layers = _parse_int_list(args.layers, subspaces.moe_layer_indices)
    selectors = _split_csv(args.selectors)
    _write_meta(args, layers, selectors)
    _copy_plan_to_results()
    plots_root = Path(args.plots_dir)
    plots_root.mkdir(parents=True, exist_ok=True)
    (plots_root / "task6_plan.md").write_text(PLAN_TEXT, encoding="utf-8")

    offline_dir = Path(args.output_dir) / "offline"
    cf_dir = Path(args.output_dir) / "counterfactual"
    if not args.skip_offline:
        offline_dir = run_offline(args, model, tok, subspaces, layers, selectors, device)
    if not args.skip_counterfactual:
        cf_dir = run_counterfactual(args, model, tok, subspaces, layers, selectors, device)
    if not args.skip_analysis:
        analyze_task6(args, offline_dir, cf_dir if not args.skip_counterfactual else None, layers)
    print(json.dumps({"elapsed_sec": time.perf_counter() - t0, "output_dir": args.output_dir}, indent=2))


if __name__ == "__main__":
    main()
