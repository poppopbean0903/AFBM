#!/usr/bin/env python3
# coding=utf-8
"""Task6b: aggregate recon vs router/alignment diagnostics from Task6 offline shards.

Inputs: task6 offline shards (with sel_id/alpha/logit/top1/cond_G columns).
Outputs under plots/task6b/:
  - task6b_set_overlap_summary.csv
  - task6b_alpha_logit_rankcorr.csv
  - task6b_top1_agreement.csv
  - task6b_gram_conditioning.csv
  - task6b_analysis_report_zh.md

See Investigation/reconstruction_math.md.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.geom_stats import spearman


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--offline_dir", required=True, help="task6 offline shard dir")
    p.add_argument("--plots_dir", required=True, help="e.g. .../exp_geom/plots")
    return p.parse_args()


def _load_shards(path: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(path, "shard_*.parquet"))) + sorted(
        glob.glob(os.path.join(path, "shard_*.csv"))
    )
    if not files:
        raise FileNotFoundError(f"no shards in {path}")
    frames = []
    for f in files:
        if f.endswith(".parquet"):
            frames.append(pd.read_parquet(f))
        else:
            frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True)


def _safe_spearman(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    return float(spearman(a[m], b[m]))


def analyze(offline: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["selector", "prototype", "candidate_range", "layer"]

    # --- set overlap ---
    overlap_rows = []
    for gkeys, g in offline.groupby(keys):
        row = dict(zip(keys, gkeys))
        row["count"] = len(g)
        row["mean_overlap_router"] = float(g["overlap_with_router_topk"].mean())
        row["mean_jaccard_router"] = float(g["jaccard_router"].mean()) if "jaccard_router" in g else float("nan")
        row["mean_overlap_align"] = float(g["overlap_with_align_topk"].mean()) if "overlap_with_align_topk" in g else float("nan")
        row["mean_jaccard_align"] = float(g["jaccard_align"].mean()) if "jaccard_align" in g else float("nan")
        row["spearman_overlap_router_loss"] = _safe_spearman(g["overlap_with_router_topk"], g["loss"])
        if "jaccard_router" in g:
            row["spearman_jaccard_router_loss"] = _safe_spearman(g["jaccard_router"], g["loss"])
        overlap_rows.append(row)
    overlap_df = pd.DataFrame(overlap_rows).sort_values(["layer", "selector"])
    overlap_df.to_csv(out_dir / "task6b_set_overlap_summary.csv", index=False)

    # --- alpha vs logit (token-level already has spearman; aggregate) ---
    alpha_rows = []
    for gkeys, g in offline.groupby(keys):
        row = dict(zip(keys, gkeys))
        row["count"] = len(g)
        if "spearman_alpha_logit" in g:
            row["mean_spearman_alpha_logit"] = float(g["spearman_alpha_logit"].mean())
            row["mean_spearman_abs_alpha_logit"] = float(g["spearman_abs_alpha_logit"].mean())
            row["spearman_of_token_spearman_vs_loss"] = _safe_spearman(g["spearman_abs_alpha_logit"], g["loss"])
        alpha_rows.append(row)
    alpha_df = pd.DataFrame(alpha_rows).sort_values(["layer", "selector"])
    alpha_df.to_csv(out_dir / "task6b_alpha_logit_rankcorr.csv", index=False)

    # --- top1 agreement ---
    top1_rows = []
    for gkeys, g in offline.groupby(keys):
        row = dict(zip(keys, gkeys))
        row["count"] = len(g)
        for col in ("top1_align_vs_recon", "top1_router_vs_recon", "top1_align_vs_router"):
            if col in g:
                row[f"frac_{col}"] = float(g[col].mean())
                row[f"spearman_{col}_loss"] = _safe_spearman(g[col], g["loss"])
        top1_rows.append(row)
    top1_df = pd.DataFrame(top1_rows).sort_values(["layer", "selector"])
    top1_df.to_csv(out_dir / "task6b_top1_agreement.csv", index=False)

    # --- gram conditioning ---
    cond_rows = []
    for gkeys, g in offline.groupby(keys):
        row = dict(zip(keys, gkeys))
        row["count"] = len(g)
        if "cond_G" in g:
            c = g["cond_G"].astype(float)
            row["mean_cond_G"] = float(c.mean())
            row["median_cond_G"] = float(c.median())
            row["p90_cond_G"] = float(c.quantile(0.9))
            row["spearman_cond_loss"] = _safe_spearman(c, g["loss"])
        cond_rows.append(row)
    cond_df = pd.DataFrame(cond_rows).sort_values(["layer", "selector"])
    cond_df.to_csv(out_dir / "task6b_gram_conditioning.csv", index=False)

    # --- short report ---
    lines = [
        "# Task6b: 重建 vs 路由 / Alignment",
        "",
        "数学说明见 `Investigation/reconstruction_math.md`。",
        "",
        "## Top-1 一致率（按层×selector 均值）",
        "",
    ]
    if "frac_top1_align_vs_recon" in top1_df.columns:
        show = top1_df[
            ["layer", "selector", "prototype", "frac_top1_align_vs_recon",
             "frac_top1_router_vs_recon", "frac_top1_align_vs_router"]
        ].head(40)
        lines.append(show.to_markdown(index=False))
    lines += ["", "## α ↔ router logit（集合内 Spearman 均值）", ""]
    if "mean_spearman_abs_alpha_logit" in alpha_df.columns:
        show = alpha_df[
            ["layer", "selector", "mean_spearman_alpha_logit", "mean_spearman_abs_alpha_logit"]
        ].head(40)
        lines.append(show.to_markdown(index=False))
    lines += ["", "## Set overlap vs loss", ""]
    if len(overlap_df):
        show = overlap_df[
            ["layer", "selector", "mean_overlap_router", "mean_jaccard_router",
             "spearman_overlap_router_loss"]
        ].head(40)
        lines.append(show.to_markdown(index=False))
    lines += [
        "",
        "## 解读提示",
        "",
        "- greedy 第一步 = alignment top-1（同字典同候选）→ `frac_top1_align_vs_recon` 在 row/greedy 上应接近 1（all64）。",
        "- `frac_top1_router_vs_recon` 低 → router 与原型字典 gap。",
        "- `|α|`–logit Spearman 低 → 重建重要性排序 ≠ 路由 logit 排序。",
        "- `cond_G` 很大时 α 数值不稳定，解释相关时需谨慎。",
        "",
    ]
    (out_dir / "task6b_analysis_report_zh.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[task6b] wrote {out_dir}")


def main():
    args = parse_args()
    offline = _load_shards(args.offline_dir)
    analyze(offline, Path(args.plots_dir) / "task6b")


if __name__ == "__main__":
    main()
