#!/usr/bin/env python3
# coding=utf-8
"""Pairwise overlap among RV / AC / PF / PC expert subspaces.

Primary metric: projection energy overlap from principal angles of Q bases.
Secondary: same-id row |cos|, optional linear CKA on centered A rows.
See Docs/2026-07-09-moe-subspace-experiment-cleanup-plan.md §2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.calibration import build_or_load_calibration
from Investigation.subspace import DEF_TAG, SUBSPACE_DEFS, SubspaceCache


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--calib_dir", default="Investigation/results/sweep")
    p.add_argument("--output_dir", required=True, help="e.g. results/<model>/exp_geom/plots/subspace_overlap")
    p.add_argument("--calib_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--force_calib", action="store_true")
    p.add_argument("--with_cka", action="store_true")
    p.add_argument("--device", default="")
    return p.parse_args()


def _device(arg: str) -> str:
    if arg:
        return arg
    from Investigation.eval.dist_utils import get_accelerator
    return str(get_accelerator().device)


def principal_angle_metrics(Q1: torch.Tensor, Q2: torch.Tensor) -> Dict[str, float]:
    """Q: [D, r] orthonormal columns -> overlap_proj, mean_cos2, d_chordal."""
    if Q1.numel() == 0 or Q2.numel() == 0:
        return {"overlap_proj": float("nan"), "mean_cos2_sigma": float("nan"), "d_chordal": float("nan"), "r1": 0, "r2": 0}
    # Metrics are tiny; force CPU to avoid npu/cpu mixed-device matmul.
    Q1 = Q1.detach().float().cpu()
    Q2 = Q2.detach().float().cpu()
    M = Q1.T @ Q2
    sig = torch.linalg.svdvals(M).clamp(0.0, 1.0)
    rmin = min(Q1.shape[1], Q2.shape[1])
    fro2 = float((sig * sig).sum().item())
    overlap = fro2 / max(rmin, 1)
    return {
        "overlap_proj": overlap,
        "mean_cos2_sigma": float((sig * sig).mean().item()) if sig.numel() else float("nan"),
        "d_chordal": float(rmin - fro2),
        "r1": int(Q1.shape[1]),
        "r2": int(Q2.shape[1]),
    }


def mean_abs_cos_rows(A1: torch.Tensor, A2: torch.Tensor, eps: float = 1e-8) -> Dict[str, float]:
    """Same expert-id row |cos| stats."""
    a = A1.detach().float().cpu()
    b = A2.detach().float().cpu()
    a = a / a.norm(dim=-1, keepdim=True).clamp(min=eps)
    b = b / b.norm(dim=-1, keepdim=True).clamp(min=eps)
    cos = (a * b).sum(dim=-1).abs()
    qs = torch.quantile(cos, torch.tensor([0.25, 0.5, 0.75]))
    return {
        "mean_abs_cos_row": float(cos.mean().item()),
        "p25_abs_cos_row": float(qs[0].item()),
        "p50_abs_cos_row": float(qs[1].item()),
        "p75_abs_cos_row": float(qs[2].item()),
    }


def linear_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> float:
    """Linear CKA on centered rows (experts as samples)."""
    X = X.detach().float().cpu()
    Y = Y.detach().float().cpu()
    Xc = X - X.mean(dim=0, keepdim=True)
    Yc = Y - Y.mean(dim=0, keepdim=True)
    xtx = (Xc.T @ Xc).pow(2).sum().sqrt().clamp(min=eps)
    yty = (Yc.T @ Yc).pow(2).sum().sqrt().clamp(min=eps)
    xty = (Yc.T @ Xc).pow(2).sum()
    return float((xty / (xtx * yty)).item())


def load_model(model_path: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, torch_dtype=torch.bfloat16,
    ).to(device).eval()
    return model, tok


def main():
    args = parse_args()
    device = _device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_model(args.model_path, device)
    calib = build_or_load_calibration(
        model, tok, device, args.calib_dir, args.model_path,
        max_samples=args.calib_samples, max_length=args.max_length,
        force=args.force_calib,
    )
    cache = SubspaceCache().build_from_model(model, calib=calib)

    rows = []
    pf_pc_rows = []
    for layer in cache.moe_layer_indices:
        ls = cache.get(layer)
        defs = [d for d in SUBSPACE_DEFS if d in ls.A]
        for d1, d2 in combinations(defs, 2):
            ang = principal_angle_metrics(ls.Q[d1], ls.Q[d2])
            cos = mean_abs_cos_rows(ls.A[d1], ls.A[d2])
            rec = {
                "layer": layer,
                "def_a": d1,
                "def_b": d2,
                "tag_a": DEF_TAG[d1],
                "tag_b": DEF_TAG[d2],
                **ang,
                **cos,
            }
            if args.with_cka:
                rec["cka_linear"] = linear_cka(ls.A[d1], ls.A[d2])
            rows.append(rec)
            if {d1, d2} == {"parameter_flow", "expert_pca"}:
                pf_pc_rows.append({"layer": layer, **cos, **ang})

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "pairwise_by_layer.csv", index=False)
    if pf_pc_rows:
        pd.DataFrame(pf_pc_rows).to_csv(out_dir / "pf_pc_by_layer.csv", index=False)

    # deep-layer summary
    if len(df):
        deep = df[df.layer >= df.layer.quantile(0.7)]
        summary = (
            deep.groupby(["tag_a", "tag_b"])
            .agg(
                mean_overlap_proj=("overlap_proj", "mean"),
                mean_abs_cos_row=("mean_abs_cos_row", "mean"),
                mean_d_chordal=("d_chordal", "mean"),
                n_layers=("layer", "nunique"),
            )
            .reset_index()
        )
        summary.to_csv(out_dir / "deep_layers_summary.csv", index=False)

    meta = {
        "model_path": args.model_path,
        "defs": list(SUBSPACE_DEFS),
        "n_layers": len(cache.moe_layer_indices),
        "with_cka": args.with_cka,
        "primary_metric": "overlap_proj = ||Q1^T Q2||_F^2 / min(r1,r2)",
    }
    (out_dir / "overlap_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[subspace_overlap] wrote {out_dir} ({len(rows)} pairs)")


if __name__ == "__main__":
    main()
