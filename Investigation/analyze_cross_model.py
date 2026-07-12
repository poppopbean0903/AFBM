#!/usr/bin/env python3
# coding=utf-8
"""Aggregate alignment/missing_energy vs loss correlations across MoE models.

Reads task1_correlation_summary.csv (and optionally exp1) under results/<model>/
and writes results/cross_model/alignment_loss_correlation_table.{csv,md}.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Optional

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_root", default="Investigation/results")
    p.add_argument(
        "--models",
        default="DeepSeek-V2-Lite,DeepSeek-MoE-16B,Moonlight-16B-A3B,DeepSeek-v2-Lite",
        help="comma-separated model dir names (legacy DeepSeek-v2-Lite also scanned)",
    )
    p.add_argument("--geom_subdir", default="exp_geom")
    p.add_argument("--deep_frac", type=float, default=0.7, help="layers >= quantile as deep")
    return p.parse_args()


def _find_task1_csv(model_dir: Path, geom_subdir: str) -> Optional[Path]:
    candidates = [
        model_dir / geom_subdir / "plots" / "task1" / "task1_correlation_summary.csv",
        model_dir / geom_subdir / "plots" / "task1_correlation_summary.csv",
        model_dir / "exp_geom_ac" / "plots" / "task1_correlation_summary.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def _layer_band(layer: int, q_deep: float, layers: List[int]) -> str:
    import numpy as np
    thr = float(np.quantile(layers, q_deep))
    if layer >= thr:
        return "deep"
    mid = float(np.quantile(layers, 0.35))
    if layer >= mid:
        return "mid"
    return "early"


def main():
    args = parse_args()
    root = Path(args.results_root)
    out_dir = root / "cross_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    frames = []
    for name in models:
        mdir = root / name
        if not mdir.is_dir():
            continue
        csv_path = _find_task1_csv(mdir, args.geom_subdir)
        if csv_path is None:
            print(f"[skip] no task1 csv for {name}")
            continue
        df = pd.read_csv(csv_path)
        # normalize columns
        if "definition" not in df.columns and "subspace_def" in df.columns:
            df = df.rename(columns={"subspace_def": "definition"})
        if "score_type" not in df.columns:
            df["score_type"] = "subspace"
        df = df[df["score_type"] == "subspace"].copy()
        layers = sorted(df["layer"].unique().tolist())
        df["layer_band"] = df["layer"].map(lambda L: _layer_band(int(L), args.deep_frac, layers))
        df["model"] = name
        df["source_csv"] = str(csv_path)
        frames.append(df)
        print(f"[load] {name} <- {csv_path} ({len(df)} rows)")

    if not frames:
        print("[cross_model] no data")
        return

    all_df = pd.concat(frames, ignore_index=True)
    # canonical model name: merge v2-Lite variants
    all_df["model_canon"] = all_df["model"].replace({"DeepSeek-v2-Lite": "DeepSeek-V2-Lite"})

    keep_metrics = ["global", "selected", "coverage", "missing_energy"]
    sub = all_df[all_df["metric"].isin(keep_metrics)].copy()

    table = (
        sub.groupby(["model_canon", "layer_band", "definition", "metric"])
        .agg(
            mean_spearman_loss=("spearman_loss", "mean"),
            median_spearman_loss=("spearman_loss", "median"),
            n_layers=("layer", "nunique"),
        )
        .reset_index()
        .sort_values(["metric", "definition", "layer_band", "model_canon"])
    )
    table.to_csv(out_dir / "alignment_loss_correlation_table.csv", index=False)

    # highlight missing_energy deep
    focus = table[
        (table["metric"] == "missing_energy") & (table["layer_band"] == "deep")
    ].sort_values("mean_spearman_loss", ascending=False)

    lines = [
        "# Cross-model: alignment / missing_energy vs token loss",
        "",
        "Aggregated from `task1_correlation_summary.csv` (subspace score_type).",
        "",
        "## Deep layers — missing_energy Spearman(loss)",
        "",
    ]
    if len(focus):
        lines.append(focus.to_markdown(index=False))
    lines += ["", "## Full table", "", "See `alignment_loss_correlation_table.csv`.", ""]
    (out_dir / "alignment_loss_correlation_table.md").write_text("\n".join(lines), encoding="utf-8")

    # also copy any subspace_overlap deep summaries if present
    ov_frames = []
    for name in models:
        p = root / name / args.geom_subdir / "plots" / "subspace_overlap" / "deep_layers_summary.csv"
        if not p.exists():
            p = root / name / "exp_geom_ac" / "plots" / "subspace_overlap" / "deep_layers_summary.csv"
        if p.exists():
            o = pd.read_csv(p)
            o["model"] = name.replace("DeepSeek-v2-Lite", "DeepSeek-V2-Lite")
            ov_frames.append(o)
    if ov_frames:
        pd.concat(ov_frames, ignore_index=True).to_csv(
            out_dir / "subspace_overlap_summary.csv", index=False
        )

    print(f"[cross_model] wrote {out_dir}")


if __name__ == "__main__":
    main()
