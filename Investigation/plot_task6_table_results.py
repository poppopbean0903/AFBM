#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = [
    ("mean_delta_loss", "mean ΔNLL", False),
    ("frac_delta_negative_pct", "frac(ΔNLL<0) %", True),
    ("acc_delta_pp", "cf_acc - base_acc (pp)", True),
    ("mean_delta_true_logit", "mean Δtrue logit", True),
    ("mean_kl", "mean KL", False),
]


def _shorten(s: str) -> str:
    return (
        s.replace("keep_router_top3_plus_recon_tail", "keep_top3+recon")
        .replace("replace_selected_experts", "replace")
        .replace("router_logits_restricted_softmax", "router_softmax")
        .replace("ridge_alpha_pos_norm", "ridge_pos")
    )


def _config_label(df: pd.DataFrame) -> pd.Series:
    cols = ["selector"]
    if "intervention" in df.columns:
        cols += ["intervention", "weight_policy"]
    return df[cols].astype(str).apply(lambda r: "\n".join(_shorten(x) for x in r), axis=1)


def _save_barh(df: pd.DataFrame, metric: str, xlabel: str, path: Path, higher_is_better: bool) -> None:
    data = df.copy()
    data["label"] = _config_label(data)
    data = data.sort_values(metric, ascending=not higher_is_better)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.34 * len(data))))
    colors = np.where(data[metric].to_numpy() >= 0, "#1f77b4", "#d62728")
    ax.barh(data["label"], data[metric], color=colors)
    if data[metric].min() < 0 < data[metric].max():
        ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_offline(offline: pd.DataFrame, out_dir: Path) -> None:
    metrics = [
        ("mean_coverage", "mean coverage", True),
        ("mean_missing", "mean missing", False),
        ("mean_coverage_gain", "coverage gain vs router", True),
        ("mean_missing_reduction", "missing reduction vs router", True),
        ("mean_overlap_router", "overlap with router top-k", True),
        ("mean_overlap_align", "overlap with align top-k", True),
        ("mean_recon_score", "mean recon score", True),
    ]
    for layer, sub in offline.groupby("layer"):
        for metric, xlabel, higher in metrics:
            if metric not in sub or sub[metric].notna().sum() == 0:
                continue
            _save_barh(
                sub.dropna(subset=[metric]),
                metric,
                xlabel,
                out_dir / f"offline_L{int(layer)}_{metric}.png",
                higher,
            )


def _plot_counterfactual(summary: pd.DataFrame, out_dir: Path) -> None:
    summary = summary.copy()
    summary["frac_delta_negative_pct"] = 100.0 * summary["frac_delta_negative"]
    summary["acc_delta_pp"] = 100.0 * (summary["cf_acc"] - summary["base_acc"])
    for layer, sub in summary.groupby("layer"):
        for metric, xlabel, higher in METRICS:
            _save_barh(
                sub,
                metric,
                xlabel,
                out_dir / f"counterfactual_L{int(layer)}_{metric}.png",
                higher,
            )


def _plot_subgroup_heatmaps(groups: pd.DataFrame, out_dir: Path) -> None:
    groups = groups.copy()
    groups["frac_delta_negative_pct"] = 100.0 * groups["frac_delta_negative"]
    groups["acc_delta_pp"] = 100.0 * (groups["cf_acc"] - groups["base_acc"])
    groups["config"] = _config_label(groups)
    for layer, layer_df in groups.groupby("layer"):
        for metric, title, higher in METRICS:
            mat = layer_df.pivot_table(index="config", columns="subgroup", values=metric, aggfunc="mean")
            order = mat.mean(axis=1).sort_values(ascending=not higher).index
            mat = mat.loc[order]
            fig, ax = plt.subplots(figsize=(8, max(5, 0.32 * len(mat))))
            im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="viridis" if higher else "magma_r")
            ax.set_title(f"L{int(layer)} subgroup: {title}")
            ax.set_xticks(np.arange(len(mat.columns)), mat.columns, rotation=35, ha="right")
            ax.set_yticks(np.arange(len(mat.index)), mat.index)
            cbar = fig.colorbar(im, ax=ax)
            cbar.set_label(title)
            fig.tight_layout()
            fig.savefig(out_dir / f"subgroup_L{int(layer)}_{metric}_heatmap.png", dpi=160)
            plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--task6-dir",
        type=Path,
        default=Path("results/DeepSeek-v2-Lite/exp_geom/plots/task6"),
    )
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    task6_dir = args.task6_dir
    out_dir = args.out_dir or task6_dir / "figures_from_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    offline = pd.read_csv(task6_dir / "task6_offline_summary.csv")
    summary = pd.read_csv(task6_dir / "task6_counterfactual_summary.csv")
    groups = pd.read_csv(task6_dir / "task6_counterfactual_by_subgroup.csv")

    _plot_offline(offline, out_dir)
    _plot_counterfactual(summary, out_dir)
    _plot_subgroup_heatmaps(groups, out_dir)
    print(f"wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
