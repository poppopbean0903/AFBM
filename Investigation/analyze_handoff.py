#!/usr/bin/env python3
# coding=utf-8
"""Analyze causal hand-off intervention outputs."""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path
from typing import Callable, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Investigation.geom_stats import spearman, seq_bootstrap_ci


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", required=True)
    p.add_argument("--out_dir", default="")
    p.add_argument("--n_boot", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_results(input_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(input_dir, "interventions", "*", "*", "shard_*.parquet")))
    files += sorted(glob.glob(os.path.join(input_dir, "interventions", "*", "*", "shard_*.csv")))
    if not files:
        raise FileNotFoundError(f"no intervention shards found under {input_dir}")
    dfs = []
    for path in files:
        if path.endswith(".parquet"):
            dfs.append(pd.read_parquet(path))
        else:
            dfs.append(pd.read_csv(path))
    return pd.concat(dfs, ignore_index=True)


def _sem(x) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan")
    return float(x.std(ddof=1) / math.sqrt(len(x)))


def _bootstrap_mean(values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int):
    return seq_bootstrap_ci(lambda x: float(np.nanmean(x)), (values,), groups, n_boot=n_boot, seed=seed)


def _family(name: str) -> str:
    if name == "baseline_topk":
        return "baseline"
    if "bottom" in name:
        return "bottom"
    if "random" in name:
        return "random"
    if "replace" in name:
        return "replacement"
    if "remove" in name:
        return "removal"
    if "expand" in name or "add" in name:
        return "addition"
    if name == "skip_current_moe":
        return "skip"
    return "other"


def _ols_with_layer_fe(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "control_relative_distance",
        "one_minus_handoff_alignment",
        "abs_norm_ratio_minus_one",
        "router_logit_distance",
    ]
    sub = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["delta_token_loss", *cols, "layer"])
    if len(sub) < len(cols) + 3:
        return pd.DataFrame()
    X = sub[cols].to_numpy(float)
    layers = pd.get_dummies(sub["layer"].astype(str), prefix="L", drop_first=True).to_numpy(float)
    X = np.column_stack([np.ones(len(sub)), X, layers])
    y = sub["delta_token_loss"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    resid = y - yhat
    dof = max(1, len(y) - X.shape[1])
    sigma2 = float((resid @ resid) / dof)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0, np.inf))
    names = ["intercept", *cols, *[f"layer_fe_{c}" for c in pd.get_dummies(sub["layer"].astype(str), prefix="L", drop_first=True).columns]]
    return pd.DataFrame({"term": names, "coef": beta, "se": se})


def _save_heatmap(corr: pd.DataFrame, value_col: str, out_path: Path, title: str):
    pivot = corr.pivot_table(index="layer", columns="metric", values=value_col, aggfunc="mean").sort_index()
    if pivot.empty:
        return
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(pivot.columns)), max(4, 0.35 * len(pivot))))
    im = ax.imshow(pivot.to_numpy(float), aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    ax.set_ylabel("MoE layer")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _save_effect_curve(df: pd.DataFrame, out_path: Path):
    sub = df.groupby(["layer", "intervention"], dropna=False)["delta_token_loss"].mean().reset_index()
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for intervention, g in sub.groupby("intervention"):
        if intervention == "skip_current_moe":
            continue
        g = g.sort_values("layer")
        ax.plot(g["layer"], g["delta_token_loss"], marker="o", label=intervention)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("MoE layer")
    ax.set_ylabel("mean delta token loss")
    ax.set_title("Intervention effect curves")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _save_binned(df: pd.DataFrame, metric: str, out_path: Path):
    sub = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[metric, "delta_token_loss"])
    if len(sub) < 20:
        return
    qs = np.unique(np.quantile(sub[metric].to_numpy(float), np.linspace(0, 1, 11)))
    if len(qs) < 3:
        return
    bins = np.digitize(sub[metric], qs[1:-1])
    rows = []
    for b in sorted(np.unique(bins)):
        g = sub[bins == b]
        rows.append((g[metric].mean(), g["delta_token_loss"].mean(), _sem(g["delta_token_loss"])))
    x, y, e = map(np.asarray, zip(*rows))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.errorbar(x, y, yerr=e, marker="o", capsize=2)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel(metric)
    ax.set_ylabel("mean delta token loss")
    ax.set_title(f"Binned {metric} vs delta loss")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _paired_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    key_cols = ["sample_id", "pos", "layer", "weight_policy"]
    base = df[df["intervention"] == "baseline_topk"][key_cols + ["delta_token_loss"]].rename(
        columns={"delta_token_loss": "baseline_delta"}
    )
    rows = []
    for family in ("bottom", "random", "replacement", "removal", "addition"):
        sub = df[df["intervention_family"] == family]
        if sub.empty:
            continue
        merged = sub.merge(base, on=key_cols, how="inner")
        if merged.empty:
            continue
        diff = merged["delta_token_loss"] - merged["baseline_delta"]
        rows.append({
            "family": family,
            "n": int(len(diff)),
            "mean_pair_delta_vs_baseline": float(diff.mean()),
            "sem": _sem(diff),
        })
    return pd.DataFrame(rows)


def run_analysis(input_dir: str, out_dir: str | None = None, n_boot: int = 300, seed: int = 0) -> Path:
    input_path = Path(input_dir)
    out_path = Path(out_dir) if out_dir else input_path / "analysis"
    tables = out_path / "tables"
    figs = out_path / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    df = load_results(str(input_path))
    df["intervention_family"] = df["intervention"].map(_family)
    df["one_minus_handoff_alignment"] = 1.0 - df["handoff_alignment"].astype(float)
    df["abs_norm_ratio_minus_one"] = (df["control_norm_ratio"].astype(float) - 1.0).abs()
    df.to_csv(tables / "all_results_index.csv", index=False)
    try:
        df.to_parquet(input_path / "all_results.parquet", index=False)
    except Exception:
        df.to_csv(input_path / "all_results.csv", index=False)

    group_cols = ["layer", "intervention", "weight_policy"]
    rows = []
    groups = df["sample_id"].to_numpy()
    for keys, g in df.groupby(group_cols, dropna=False):
        vals = g["delta_token_loss"].to_numpy(float)
        point, lo, hi = _bootstrap_mean(vals, g["sample_id"].to_numpy(), n_boot=n_boot, seed=seed)
        rows.append({
            "layer": keys[0], "intervention": keys[1], "weight_policy": keys[2],
            "n": int(len(g)), "mean_delta_token_loss": float(np.nanmean(vals)),
            "sem_delta_token_loss": _sem(vals), "boot_mean": point,
            "boot_ci95_lo": lo, "boot_ci95_hi": hi,
        })
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(tables / "layer_intervention_summary.csv", index=False)

    metrics = {
        "control_relative_distance": "control_relative_distance",
        "1-handoff_alignment": "one_minus_handoff_alignment",
        "abs(control_norm_ratio-1)": "abs_norm_ratio_minus_one",
    }
    corr_rows = []
    for layer, g in df.groupby("layer"):
        for label, col in metrics.items():
            corr_rows.append({
                "layer": layer,
                "metric": label,
                "spearman_delta_loss": spearman(g[col].to_numpy(float), g["delta_token_loss"].to_numpy(float)),
            })
    for label, col in metrics.items():
        corr_rows.append({
            "layer": "all",
            "metric": label,
            "spearman_delta_loss": spearman(df[col].to_numpy(float), df["delta_token_loss"].to_numpy(float)),
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(tables / "spearman_summary.csv", index=False)

    paired = _paired_comparisons(df)
    paired.to_csv(tables / "paired_comparisons.csv", index=False)

    reg = _ols_with_layer_fe(df[df["intervention"] != "baseline_topk"])
    reg.to_csv(tables / "ols_delta_loss.csv", index=False)

    _save_heatmap(corr_df[corr_df["layer"] != "all"], "spearman_delta_loss", figs / "correlation_heatmap.png",
                  "Spearman(control metric, delta token loss)")
    _save_effect_curve(df, figs / "intervention_effect_curves.png")
    _save_binned(df, "control_relative_distance", figs / "binned_distance_vs_delta_loss.png")
    _save_binned(df, "one_minus_handoff_alignment", figs / "binned_handoff_misalignment_vs_delta_loss.png")
    _save_binned(df, "abs_norm_ratio_minus_one", figs / "binned_norm_shift_vs_delta_loss.png")

    best_effect = summary_df.sort_values("mean_delta_token_loss", ascending=False).head(5)
    best_corr = corr_df[corr_df["layer"] == "all"].sort_values("spearman_delta_loss", key=lambda s: s.abs(), ascending=False)
    lines: List[str] = [
        "# Causal Validation of Control Signal: Analysis Summary",
        "",
        f"- Rows analyzed: {len(df)}",
        f"- Layers: {sorted(df['layer'].unique().tolist())}",
        f"- Interventions: {sorted(df['intervention'].unique().tolist())}",
        "",
        "## Strongest Mean Delta-Loss Effects",
        "",
        best_effect.to_string(index=False),
        "",
        "## Cross-Layer Spearman Correlations",
        "",
        best_corr.to_string(index=False),
        "",
        "## Paired Comparisons vs baseline_topk",
        "",
        paired.to_string(index=False) if not paired.empty else "No paired comparison rows.",
        "",
        "## Figures",
        "",
        "- `figures/correlation_heatmap.png`",
        "- `figures/intervention_effect_curves.png`",
        "- `figures/binned_distance_vs_delta_loss.png`",
        "- `figures/binned_handoff_misalignment_vs_delta_loss.png`",
        "- `figures/binned_norm_shift_vs_delta_loss.png`",
        "",
        "Control norm is a strength indicator and is not equivalent to control quality.",
    ]
    (out_path / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[handoff-analysis] wrote {out_path}")
    return out_path


def main():
    args = parse_args()
    run_analysis(args.input_dir, args.out_dir or None, n_boot=args.n_boot, seed=args.seed)


if __name__ == "__main__":
    main()
