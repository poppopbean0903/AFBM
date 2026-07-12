#!/usr/bin/env python3
# coding=utf-8
"""Analysis for the MoE geometry capture (Tasks 1-4).

Reads results/exp_geom/shard_*.parquet (per-token global/selected/random subspace
scores for router_visible[rv] & parameter_flow[pf] over MoE layers L=1..26) plus
geom_meta.json, and produces CSVs + figures + analysis_summary.md.

Key per-token definitions (subspace = orthogonal projection ratio ||Q^T h||^2/||h||^2):
  coverage      = selected / (global + eps)          # share of global energy captured by selected top-k span
  missing_energy = global - selected                 # global expert-subspace component NOT covered by selected experts
  d   = real_score - random_score                    # excess alignment over a same-rank Haar baseline
  z_l = (d_l - mean_tokens(d_l)) / std_tokens(d_l)   # per-layer cross-token relative excess alignment (NOT cross-layer transfer)
All uncertainty uses seq_id cluster bootstrap; CV groups by seq_id (tokens not independent).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Investigation.geom_stats import (
    spearman, seq_bootstrap_ci, mean_stat,
    ols_cv_r2_mae, logistic_cv_auroc, auroc,
)

EPS = 1e-8
from Investigation.subspace import DEF_TAG, TAG_DEF
METRICS = ("global", "selected", "coverage", "missing_energy")
METRICS_PLOT = METRICS + ("random", "excess_shared")
METRIC_PLOT_STYLE = {
    "global": {"color": "#1f77b4", "marker": "o"},
    "selected": {"color": "#ff7f0e", "marker": "s"},
    "coverage": {"color": "#2ca02c", "marker": "^"},
    "missing_energy": {"color": "#d62728", "marker": "D"},
    "random": {"color": "#7f7f7f", "marker": "x", "linestyle": "--"},
    "excess_shared": {"color": "#9467bd", "marker": "d", "linestyle": "-."},
}
FOCUS_LAYERS_T1 = (19, 23)
FOCUS_LAYERS_T2 = (7, 14, 19, 23)
TASK2_QUADRANT_ORDER = ("loRV_loPF", "hiRV_loPF", "loRV_hiPF", "hiRV_hiPF")
TASK2_QUADRANT_LABELS = {
    "loRV_loPF": "low RV\nlow PF",
    "hiRV_loPF": "high RV\nlow PF",
    "loRV_hiPF": "low RV\nhigh PF",
    "hiRV_hiPF": "high RV\nhigh PF",
}
TASK2_MODEL_LABELS = {
    "loss ~ rv": "RV",
    "loss ~ pf": "PF",
    "loss ~ rv+pf": "RV+PF",
    "loss ~ rv+pf+interaction": "RV+PF+interaction",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default="Investigation/results/exp_geom")
    p.add_argument("--out_dir", default="Investigation/results/exp_geom/plots")
    p.add_argument("--exp1_dir", default="Investigation/results/exp1",
                   help="optional: cross-check global scores against Experiment 1")
    p.add_argument("--n_boot", type=int, default=300)
    p.add_argument("--max_scatter", type=int, default=20000, help="display-only scatter downsample")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def load_shards(input_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(input_dir, "shard_*.parquet"))) + \
        sorted(glob.glob(os.path.join(input_dir, "shard_*.csv")))
    if not files:
        raise FileNotFoundError(f"no shards in {input_dir}")
    dfs = [pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def load_meta(input_dir: str) -> dict:
    p = os.path.join(input_dir, "geom_meta.json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _task_out_dir(out_dir: str, task_name: str) -> str:
    """Return a task-specific output dir without double nesting."""
    if os.path.basename(os.path.normpath(out_dir)) == task_name:
        task_dir = out_dir
    else:
        task_dir = os.path.join(out_dir, task_name)
    os.makedirs(task_dir, exist_ok=True)
    return task_dir


# --------------------------------------------------------------------------- #
# metric extraction
# --------------------------------------------------------------------------- #
def tags_from_meta(meta: dict) -> list[str]:
    defs = meta.get("definitions") or ["router_visible", "parameter_flow"]
    return [DEF_TAG[d] for d in defs if d in DEF_TAG]


def uses_shared_haar(meta: dict, df: pd.DataFrame, L: int) -> bool:
    if meta.get("haar_mode") == "shared+per_def":
        return f"random_shared_L{L}" in df.columns
    return False


def metric_array(df: pd.DataFrame, metric: str, tag: str, L: int, meta: dict | None = None) -> np.ndarray:
    g = df[f"global_{tag}_L{L}"].to_numpy()
    s = df[f"selected_{tag}_L{L}"].to_numpy()
    if metric == "global":
        return g
    if metric == "selected":
        return s
    if metric == "coverage":
        return s / (g + EPS)
    if metric == "missing_energy":
        return g - s
    if metric == "random":
        return df[f"random_{tag}_L{L}"].to_numpy()
    if metric == "excess_shared":
        null = df[f"random_shared_L{L}"].to_numpy() if meta and uses_shared_haar(meta, df, L) else df[f"random_{tag}_L{L}"].to_numpy()
        return g - null
    raise ValueError(metric)


def _plot_task1_metric_loss_correlation(corr: pd.DataFrame, tag: str, out_dir: str):
    """Styled Task1 curve figure (used in experiment report)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    labels = {"random": "Haar random (per-def)", "excess_shared": "excess vs shared Haar"}
    for metric in METRICS_PLOT:
        sub = corr[(corr.definition == TAG_DEF[tag]) & (corr.metric == metric)].sort_values("layer")
        st = METRIC_PLOT_STYLE[metric]
        ax.plot(sub.layer, sub.spearman_loss, label=labels.get(metric, metric), **st)
    ax.axvspan(19, 23, alpha=0.12, color="gray", label="L19-L23 focus")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("MoE layer")
    ax.set_ylabel("Spearman correlation with token NLL")
    ax.set_title(f"{TAG_DEF[tag]}: correlation of geometry metrics with token loss")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"task1_metric_loss_correlation_{tag}.png"), dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Task 1: global vs selected coverage
# --------------------------------------------------------------------------- #
def task1(df, meta, out_dir, n_boot, seed):
    layers = meta["moe_layers"]
    tags = tags_from_meta(meta)
    seq = df["seq_id"].to_numpy()
    loss = df["loss"].to_numpy()
    correct = df["correct"].to_numpy().astype(float)

    sanity_rows = []
    for tag in tags:
        for L in layers:
            g = df[f"global_{tag}_L{L}"].to_numpy()
            s = df[f"selected_{tag}_L{L}"].to_numpy()
            gap = g - s
            tol = 1e-6
            viol = gap < -tol
            srk = df[f"sel_rank_{tag}_L{L}"].to_numpy()
            sanity_rows.append({
                "layer": L, "definition": TAG_DEF[tag], "score_type": "subspace",
                "frac_selected_le_global": float(np.mean(gap >= -tol)),
                "n_violations": int(viol.sum()),
                "max_violation": float((-gap[viol]).max()) if viol.any() else 0.0,
                "mean_gap": float(gap.mean()),
                "global_effective_rank": meta["layer_effective_rank"][str(L)][tag],
                "sel_rank_mean": float(srk.mean()),
                "sel_rank_min": int(srk.min()),
                "sel_rank_max": int(srk.max()),
            })
    pd.DataFrame(sanity_rows).to_csv(os.path.join(out_dir, "task1_sanity_ranks.csv"), index=False)

    rows = []
    for tag in tags:
        for L in layers:
            for metric in METRICS_PLOT:
                v = metric_array(df, metric, tag, L, meta)
                _, sl_lo, sl_hi = seq_bootstrap_ci(
                    lambda a, b: spearman(a, b), (v, loss), seq, n_boot=n_boot, seed=seed)
                rows.append({
                    "layer": L, "definition": TAG_DEF[tag], "score_type": "subspace",
                    "metric": metric,
                    "spearman_loss": spearman(v, loss),
                    "spearman_loss_lo": sl_lo, "spearman_loss_hi": sl_hi,
                    "spearman_correct": spearman(v, correct),
                    "mean_correct": float(v[correct == 1].mean()),
                    "median_correct": float(np.median(v[correct == 1])),
                    "mean_incorrect": float(v[correct == 0].mean()),
                    "median_incorrect": float(np.median(v[correct == 0])),
                })
    corr = pd.DataFrame(rows)
    corr.to_csv(os.path.join(out_dir, "task1_correlation_summary.csv"), index=False)

    plot_labels = {"random": "Haar random (per-def)", "excess_shared": "excess vs shared Haar"}
    for tag in tags:
        fig, ax = plt.subplots(figsize=(9, 4))
        for metric in METRICS_PLOT:
            sub = corr[(corr.definition == TAG_DEF[tag]) & (corr.metric == metric)].sort_values("layer")
            st = METRIC_PLOT_STYLE[metric]
            label = plot_labels.get(metric, metric)
            ax.plot(sub.layer, sub.spearman_loss, label=label, **st)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("MoE layer")
        ax.set_ylabel("Spearman(metric, loss)")
        ax.set_title(f"Task1 per-layer Spearman vs loss [{TAG_DEF[tag]}]")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"task1_spearman_loss_{tag}.png"), dpi=120)
        plt.close(fig)
        _plot_task1_metric_loss_correlation(corr, tag, out_dir)

    for L in FOCUS_LAYERS_T1:
        for tag in tags:
            fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.4))
            for ax, metric in zip(axes, METRICS):
                v = metric_array(df, metric, tag, L, meta)
                qs = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
                if len(qs) > 2:
                    b = np.digitize(v, qs[1:-1])
                    cx, cy = [], []
                    for k in range(len(qs) - 1):
                        m = b == k
                        if m.any():
                            cx.append(v[m].mean()); cy.append(loss[m].mean())
                    ax.plot(cx, cy, marker="o")
                ax.set_title(f"{metric}")
                ax.set_xlabel("score"); ax.set_ylabel("mean NLL")
            fig.suptitle(f"Task1 binned score vs loss  L{L} [{TAG_DEF[tag]}]")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"task1_binned_L{L}_{tag}.png"), dpi=120)
            plt.close(fig)

            fig, axes = plt.subplots(1, len(METRICS), figsize=(4 * len(METRICS), 3.4))
            for ax, metric in zip(axes, METRICS):
                v = metric_array(df, metric, tag, L)
                ax.hist(v[correct == 1], bins=40, alpha=0.6, density=True, label="correct")
                ax.hist(v[correct == 0], bins=40, alpha=0.6, density=True, label="incorrect")
                ax.set_title(metric); ax.set_xlabel("score"); ax.set_ylabel("density")
            axes[0].legend()
            fig.suptitle(f"Task1 distribution by correctness  L{L} [{TAG_DEF[tag]}]")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"task1_dist_L{L}_{tag}.png"), dpi=120)
            plt.close(fig)

    print("[task1] done")
    return corr


def _plot_task2_quadrant_summary(quad_df: pd.DataFrame, out_dir: str):
    """Visualize the median-split RV x PF quadrants written by Task2."""
    if quad_df.empty:
        return
    metrics = [
        ("mean_loss", "Mean token NLL", "viridis", None),
        ("accuracy", "Accuracy", "magma_r", (0.0, 1.0)),
        ("mean_missing_energy_pf", "Mean PF missing energy", "plasma", None),
    ]
    layers = sorted(quad_df["layer"].unique())
    fig, axes = plt.subplots(len(metrics), len(layers), figsize=(3.2 * len(layers), 8.2))
    if len(metrics) == 1:
        axes = np.expand_dims(axes, 0)
    if len(layers) == 1:
        axes = np.expand_dims(axes, 1)

    for row_idx, (metric, title, cmap, fixed_range) in enumerate(metrics):
        vals = quad_df[metric].to_numpy(float)
        if fixed_range is None:
            vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        else:
            vmin, vmax = fixed_range
        for col_idx, L in enumerate(layers):
            ax = axes[row_idx, col_idx]
            sub = quad_df[quad_df.layer == L].set_index("quadrant")
            H = np.full((2, 2), np.nan)
            # Rows are PF low/high, columns are RV low/high.
            H[0, 0] = sub.loc["loRV_loPF", metric] if "loRV_loPF" in sub.index else np.nan
            H[0, 1] = sub.loc["hiRV_loPF", metric] if "hiRV_loPF" in sub.index else np.nan
            H[1, 0] = sub.loc["loRV_hiPF", metric] if "loRV_hiPF" in sub.index else np.nan
            H[1, 1] = sub.loc["hiRV_hiPF", metric] if "hiRV_hiPF" in sub.index else np.nan
            im = ax.imshow(H, cmap=cmap, vmin=vmin, vmax=vmax)
            for yi in range(2):
                for xi in range(2):
                    if np.isfinite(H[yi, xi]):
                        ax.text(xi, yi, f"{H[yi, xi]:.3f}", ha="center", va="center",
                                color="white" if H[yi, xi] > (vmin + vmax) / 2 else "black",
                                fontsize=8)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["low RV", "high RV"], fontsize=8)
            ax.set_yticks([0, 1]); ax.set_yticklabels(["low PF", "high PF"], fontsize=8)
            if row_idx == 0:
                ax.set_title(f"L{L}", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(title, fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Task2 RV x PF median-split quadrants", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "task2_quadrant_summary.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (metric, title, _, _) in zip(axes, metrics):
        for quadrant in TASK2_QUADRANT_ORDER:
            sub = quad_df[quad_df.quadrant == quadrant].sort_values("layer")
            ax.plot(sub.layer, sub[metric], marker="o",
                    label=TASK2_QUADRANT_LABELS.get(quadrant, quadrant).replace("\n", " / "))
        ax.set_xlabel("MoE layer")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("value")
    axes[-1].legend(fontsize=8, loc="best")
    fig.suptitle("Task2 quadrant trends across focus layers", y=1.03, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "task2_quadrant_trends.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def _plot_task2_cv_summary(cv_df: pd.DataFrame, out_dir: str):
    """Plot Task2 cross-validated loss and correctness predictiveness."""
    if cv_df.empty:
        return
    metrics = [
        ("cv_r2_loss", "CV R2 for token NLL"),
        ("cv_mae_loss", "CV MAE for token NLL"),
        ("cv_auroc_correct", "CV AUROC for correctness"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharex=True)
    for ax, (metric, title) in zip(axes, metrics):
        for model in cv_df["model"].drop_duplicates():
            sub = cv_df[cv_df.model == model].sort_values("layer")
            ax.plot(sub.layer, sub[metric], marker="o",
                    label=TASK2_MODEL_LABELS.get(model, model.replace("loss ~ ", "")))
        if metric == "cv_r2_loss":
            ax.axhline(0, color="k", lw=0.7, alpha=0.7)
        if metric == "cv_auroc_correct":
            ax.axhline(0.5, color="k", lw=0.7, alpha=0.7, linestyle="--")
        ax.set_xlabel("MoE layer")
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("score")
    axes[-1].legend(fontsize=8, loc="best")
    fig.suptitle("Task2 predictive value of RV/PF joint geometry", y=1.03, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "task2_cv_summary.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Task 2: joint geometry pairs
# --------------------------------------------------------------------------- #
TASK2_PAIRS = (
    ("rv", "pf", "router_visible", "parameter_flow"),
    ("rv", "ac", "router_visible", "activation_centroid"),
    ("ac", "pf", "activation_centroid", "parameter_flow"),
    ("pf", "pc", "parameter_flow", "expert_pca"),
    ("rv", "pc", "router_visible", "expert_pca"),
    ("ac", "pc", "activation_centroid", "expert_pca"),
)


def _task2_joint_one(df, meta, out_dir, L, x_tag, y_tag, x_name, y_name, seq, loss, correct, rng, max_scatter, seed):
    x = df[f"global_{x_tag}_L{L}"].to_numpy()
    y = df[f"global_{y_tag}_L{L}"].to_numpy()
    cov_y = metric_array(df, "coverage", y_tag, L, meta)
    miss_y = metric_array(df, "missing_energy", y_tag, L, meta)
    pair = f"{x_tag}_{y_tag}"
    lo, hi = np.quantile(loss, [0.01, 0.99])
    cl = np.clip(loss, lo, hi)

    idx = np.arange(len(x))
    if len(idx) > max_scatter:
        idx = rng.choice(idx, max_scatter, replace=False)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sc = ax.scatter(x[idx], y[idx], c=cl[idx], s=6, alpha=0.25, cmap="viridis")
    ax.set_xlabel(x_name); ax.set_ylabel(y_name)
    ax.set_title(f"Task2 joint scatter L{L} ({pair})")
    fig.colorbar(sc, ax=ax, label="token NLL")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"task2_scatter_L{L}_{pair}.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    hb = ax.hexbin(x, y, C=cl, reduce_C_function=np.median, gridsize=40, mincnt=10, cmap="viridis")
    ax.set_xlabel(x_name); ax.set_ylabel(y_name)
    ax.set_title(f"Task2 hexbin L{L} ({pair})")
    fig.colorbar(hb, ax=ax, label="median NLL")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"task2_hexbin_L{L}_{pair}.png"), dpi=120)
    plt.close(fig)

    mx, my = np.median(x), np.median(y)
    if x_tag == "rv" and y_tag == "pf":
        qnames = (
            ("loRV_loPF", (x <= mx) & (y <= my)),
            ("hiRV_loPF", (x > mx) & (y <= my)),
            ("loRV_hiPF", (x <= mx) & (y > my)),
            ("hiRV_hiPF", (x > mx) & (y > my)),
        )
    else:
        qnames = (
            (f"lo{x_tag}_lo{y_tag}", (x <= mx) & (y <= my)),
            (f"hi{x_tag}_lo{y_tag}", (x > mx) & (y <= my)),
            (f"lo{x_tag}_hi{y_tag}", (x <= mx) & (y > my)),
            (f"hi{x_tag}_hi{y_tag}", (x > mx) & (y > my)),
        )
    quad_rows = []
    for qname, qm in qnames:
        if qm.sum() == 0:
            continue
        row = {
            "layer": L, "pair": pair, "quadrant": qname, "score_type": "subspace",
            "med_x": float(mx), "med_y": float(my),
            "count": int(qm.sum()),
            "mean_loss": float(loss[qm].mean()), "median_loss": float(np.median(loss[qm])),
            "accuracy": float(correct[qm].mean()),
            f"mean_coverage_{y_tag}": float(cov_y[qm].mean()),
            f"mean_missing_energy_{y_tag}": float(miss_y[qm].mean()),
        }
        if x_tag == "rv" and y_tag == "pf":
            row["med_rv"] = float(mx)
            row["med_pf"] = float(my)
            row["mean_coverage_pf"] = row[f"mean_coverage_{y_tag}"]
            row["mean_missing_energy_pf"] = row[f"mean_missing_energy_{y_tag}"]
        quad_rows.append(row)

    inter = x * y
    feats = {
        x_tag: np.column_stack([x]),
        y_tag: np.column_stack([y]),
        f"{x_tag}+{y_tag}": np.column_stack([x, y]),
        f"{x_tag}+{y_tag}+interaction": np.column_stack([x, y, inter]),
    }
    cv_rows = []
    for name, X in feats.items():
        r = ols_cv_r2_mae(X, loss, seq, k=5, seed=seed)
        au = logistic_cv_auroc(X, correct, seq, k=5, seed=seed)
        cv_rows.append({
            "layer": L, "pair": pair, "model": f"loss ~ {name}", "score_type": "subspace",
            "cv_r2_loss": r["cv_r2"], "cv_mae_loss": r["cv_mae"],
            "cv_auroc_correct": au,
        })
    return quad_rows, cv_rows


def task2(df, meta, out_dir, n_boot, seed, max_scatter):
    out_dir = _task_out_dir(out_dir, "task2")
    seq = df["seq_id"].to_numpy()
    loss = df["loss"].to_numpy()
    correct = df["correct"].to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    tags = set(tags_from_meta(meta))

    quad_rows = []
    cv_rows = []
    for L in FOCUS_LAYERS_T2:
        for x_tag, y_tag, x_name, y_name in TASK2_PAIRS:
            if x_tag not in tags or y_tag not in tags:
                continue
            q, c = _task2_joint_one(
                df, meta, out_dir, L, x_tag, y_tag, x_name, y_name,
                seq, loss, correct, rng, max_scatter, seed,
            )
            quad_rows.extend(q)
            cv_rows.extend(c)

    quad_df = pd.DataFrame(quad_rows)
    cv_df = pd.DataFrame(cv_rows)
    quad_df.to_csv(os.path.join(out_dir, "task2_quadrants.csv"), index=False)
    cv_df.to_csv(os.path.join(out_dir, "task2_cv.csv"), index=False)
    rv_pf = quad_df[quad_df.get("pair", "rv_pf") == "rv_pf"] if "pair" in quad_df.columns else quad_df
    if not rv_pf.empty and "quadrant" in rv_pf.columns and rv_pf["quadrant"].str.contains("RV", na=False).any():
        _plot_task2_quadrant_summary(rv_pf, out_dir)
    rv_pf_cv = cv_df[cv_df.get("pair", "rv_pf") == "rv_pf"] if "pair" in cv_df.columns else cv_df
    if not rv_pf_cv.empty:
        _plot_task2_cv_summary(rv_pf_cv, out_dir)
    print("[task2] done")


# --------------------------------------------------------------------------- #
# Task 3: single Haar baseline (parameter_flow)
# --------------------------------------------------------------------------- #
def task3(df, meta, out_dir, n_boot, seed):
    layers = meta["moe_layers"]
    loss = df["loss"].to_numpy()
    correct = df["correct"].to_numpy().astype(float)
    tags = tags_from_meta(meta)
    rows = []
    for tag in tags:
        defn = TAG_DEF[tag]
        for L in layers:
            real = df[f"global_{tag}_L{L}"].to_numpy()
            rand = df[f"random_{tag}_L{L}"].to_numpy()
            diff = real - rand
            rows.append({
                "layer": L, "definition": defn, "score_type": "subspace", "baseline": "per_def",
                "haar_rank": meta["layer_effective_rank"][str(L)][tag],
                "real_mean": float(real.mean()), "real_std": float(real.std()),
                "random_mean": float(rand.mean()), "random_std": float(rand.std()),
                "real_minus_random_mean": float(diff.mean()),
                "real_spearman_loss": spearman(real, loss),
                "random_spearman_loss": spearman(rand, loss),
                "real_spearman_correct": spearman(real, correct),
                "random_spearman_correct": spearman(rand, correct),
            })
            if uses_shared_haar(meta, df, L):
                rshared = df[f"random_shared_L{L}"].to_numpy()
                diff_s = real - rshared
                rows.append({
                    "layer": L, "definition": defn, "score_type": "subspace", "baseline": "shared",
                    "haar_rank": meta.get("shared_rank", {}).get(str(L), meta["layer_effective_rank"][str(L)][tag]),
                    "real_mean": float(real.mean()), "real_std": float(real.std()),
                    "random_mean": float(rshared.mean()), "random_std": float(rshared.std()),
                    "real_minus_random_mean": float(diff_s.mean()),
                    "real_spearman_loss": spearman(real, loss),
                    "random_spearman_loss": spearman(rshared, loss),
                    "real_spearman_correct": spearman(real, correct),
                    "random_spearman_correct": spearman(rshared, correct),
                })
    t3 = pd.DataFrame(rows)
    t3.to_csv(os.path.join(out_dir, "task3_random_baseline.csv"), index=False)

    per_def = t3[t3.baseline == "per_def"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for tag in tags:
        sub = per_def[per_def.definition == TAG_DEF[tag]].sort_values("layer")
        axes[0].plot(sub.layer, sub.real_mean, marker="o", label=f"real {tag}")
        axes[1].plot(sub.layer, sub.real_spearman_loss, marker="o", label=f"real {tag}")
    if uses_shared_haar(meta, df, layers[0]):
        shared = t3[t3.baseline == "shared"]
        axes[0].plot(shared.layer.unique(), [shared[shared.layer == L].random_mean.mean() for L in sorted(shared.layer.unique())],
                     marker="s", color="gray", label="shared Haar mean")
    axes[0].set_xlabel("MoE layer"); axes[0].set_ylabel("mean subspace score")
    axes[0].set_title("Task3 real vs Haar baseline (mean)"); axes[0].legend(fontsize=7)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_xlabel("MoE layer"); axes[1].set_ylabel("Spearman(score, loss)")
    axes[1].set_title("Task3 Spearman vs loss"); axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "task3_real_vs_random.png"), dpi=120)
    plt.close(fig)
    print("[task3] done")


# --------------------------------------------------------------------------- #
# Task 4: depth-wise alignment trajectory
# --------------------------------------------------------------------------- #
def _groups(df):
    correct = df["correct"].to_numpy().astype(int)
    loss = df["loss"].to_numpy()
    q = np.quantile(loss, [0.25, 0.5, 0.75])
    qbin = np.digitize(loss, q)  # 0..3
    g = {"correct": correct == 1, "incorrect": correct == 0}
    for i, name in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        g[name] = qbin == i
    return g


def _zmatrix(df, meta, tag):
    """Return Z [N, nL] of per-layer z-scored excess alignment d = global - null."""
    layers = meta["moe_layers"]
    Z = np.empty((len(df), len(layers)), dtype=float)
    for j, L in enumerate(layers):
        g = df[f"global_{tag}_L{L}"].to_numpy()
        if uses_shared_haar(meta, df, L):
            null = df[f"random_shared_L{L}"].to_numpy()
        else:
            null = df[f"random_{tag}_L{L}"].to_numpy()
        d = g - null
        mu, sd = d.mean(), d.std()
        Z[:, j] = (d - mu) / (sd if sd > 0 else 1.0)
    return Z, layers


def _plot_task4_summary(summary_df: pd.DataFrame, out_dir: str):
    """Plot Task4 early/mid/late predictive summaries in one compact figure."""
    if summary_df.empty:
        return
    plot_df = summary_df[summary_df["summary"].isin(
        ["early_z", "mid_z", "late_z", "late_minus_early"]
    )].copy()
    if plot_df.empty:
        return

    summary_order = ["early_z", "mid_z", "late_z", "late_minus_early"]
    x = np.arange(len(summary_order))
    metrics = [
        ("spearman_loss", "Spearman(summary, token NLL)", 0.0, "Spearman"),
        ("auroc_correct", "AUROC(correctness)", 0.5, "AUROC"),
        ("cv_auroc_correct", "Group-CV AUROC(correctness)", 0.5, "CV AUROC"),
    ]
    definitions = [TAG_DEF[t] for t in tags_from_meta(meta)]
    colors = {
        "router_visible": "#1f77b4",
        "parameter_flow": "#d62728",
        "activation_centroid": "#2ca02c",
        "expert_pca": "#9467bd",
    }
    width = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
    for ax, (metric, title, baseline, ylabel) in zip(axes, metrics):
        for i, definition in enumerate(definitions):
            vals = []
            for summary in summary_order:
                row = plot_df[(plot_df.definition == definition) & (plot_df.summary == summary)]
                vals.append(float(row[metric].iloc[0]) if not row.empty else np.nan)
            offset = (i - 0.5) * width
            ax.bar(x + offset, vals, width=width, label=definition,
                   color=colors.get(definition), alpha=0.85)
            ax.plot(x + offset, vals, color=colors.get(definition), marker="o", lw=1)
        ax.axhline(baseline, color="k", lw=0.8, linestyle="--", alpha=0.7)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(["early", "mid", "late", "late-early"], rotation=20, ha="right")
    axes[-1].legend(fontsize=8, loc="best")
    fig.suptitle("Task4 depth-summary association with loss and correctness", y=1.03, fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "task4_summary_metrics.png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def task4(df, meta, out_dir, n_boot, seed):
    out_dir = _task_out_dir(out_dir, "task4")
    seq = df["seq_id"].to_numpy()
    loss = df["loss"].to_numpy()
    correct = df["correct"].to_numpy().astype(float)
    groups = _groups(df)
    correctness_group_names = ["correct", "incorrect"]
    quartile_group_names = ["Q1", "Q2", "Q3", "Q4"]
    group_names = correctness_group_names + quartile_group_names

    summary_rows = []
    for tag in tags_from_meta(meta):
        Z, layers = _zmatrix(df, meta, tag)
        L_arr = np.array(layers)

        # ---- group mean z vs layer with seq cluster bootstrap CI ----
        def plot_trajectory(plot_groups, filename, group_label, legend_ncol):
            fig, ax = plt.subplots(figsize=(10, 4.5))
            for gname in plot_groups:
                gm = groups[gname]
                means, los, his = [], [], []
                for j in range(len(layers)):
                    pt, lo, hi = seq_bootstrap_ci(
                        lambda a: mean_stat(a), (Z[gm, j],), seq[gm], n_boot=n_boot, seed=seed)
                    means.append(pt); los.append(lo); his.append(hi)
                means = np.array(means)
                ax.plot(L_arr, means, marker="o", ms=3, label=gname)
                ax.fill_between(L_arr, los, his, alpha=0.15)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xlabel("MoE layer"); ax.set_ylabel("mean z (excess alignment)")
            ax.set_title(
                f"Task4 depth trajectory [{TAG_DEF[tag]}] - {group_label} "
                "(95% seq-bootstrap CI)")
            ax.legend(ncol=legend_ncol, fontsize=8)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, filename), dpi=120)
            plt.close(fig)

        plot_trajectory(quartile_group_names, f"task4_trajectory_{tag}.png",
                        "loss quartiles", 4)
        plot_trajectory(correctness_group_names, f"task4_trajectory_correctness_{tag}.png",
                        "correctness", 2)

        # ---- delta_z heatmap: group x transition layer ----
        dZ = np.diff(Z, axis=1)  # [N, nL-1], delta at transition L_{j} -> L_{j+1}
        H = np.zeros((len(group_names), dZ.shape[1]))
        for gi, gname in enumerate(group_names):
            H[gi] = dZ[groups[gname]].mean(axis=0)
        fig, ax = plt.subplots(figsize=(11, 4))
        im = ax.imshow(H, aspect="auto", cmap="coolwarm",
                       vmin=-np.abs(H).max(), vmax=np.abs(H).max())
        ax.set_yticks(range(len(group_names))); ax.set_yticklabels(group_names)
        ax.set_xticks(range(dZ.shape[1]))
        ax.set_xticklabels([f"{L_arr[j]}->{L_arr[j+1]}" for j in range(dZ.shape[1])],
                           rotation=90, fontsize=7)
        ax.set_title(f"Task4 mean delta_z by group x transition [{TAG_DEF[tag]}]")
        fig.colorbar(im, ax=ax, label="mean delta_z")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"task4_delta_z_heatmap_{tag}.png"), dpi=120)
        plt.close(fig)

        # ---- early/mid/late summary per token + predictive power ----
        def band(lo, hi):
            cols = [k for k, L in enumerate(layers) if lo <= L <= hi]
            return Z[:, cols].mean(axis=1)
        early = band(1, 8); mid = band(9, 17); late = band(18, 26)
        late_minus_early = late - early
        for sname, sval in (("early_z", early), ("mid_z", mid), ("late_z", late),
                            ("late_minus_early", late_minus_early)):
            summary_rows.append({
                "definition": TAG_DEF[tag], "summary": sname,
                "spearman_loss": spearman(sval, loss),
                "auroc_correct": auroc(correct, sval),
                "cv_auroc_correct": logistic_cv_auroc(sval.reshape(-1, 1), correct, seq, seed=seed),
            })

        # ---- L19 peak stability ----
        if 19 in layers:
            j19 = layers.index(19)
            z19 = Z[:, j19]
            pt, lo, hi = seq_bootstrap_ci(lambda a: mean_stat(a), (z19,), seq, n_boot=n_boot, seed=seed)
            # per-sequence contribution to the (positive) mean: share from top-10% sequences
            per_seq = pd.Series(z19).groupby(seq).mean()
            contrib = per_seq.sort_values(ascending=False)
            top10 = max(1, int(0.1 * len(contrib)))
            share_top10 = float(contrib.iloc[:top10].sum() / contrib.sum()) if contrib.sum() != 0 else float("nan")
            summary_rows.append({
                "definition": TAG_DEF[tag], "summary": "L19_mean_z",
                "spearman_loss": float("nan"), "auroc_correct": float("nan"),
                "cv_auroc_correct": float("nan"),
                "L19_mean_z": pt, "L19_ci_lo": lo, "L19_ci_hi": hi,
                "L19_n_sequences": int(len(contrib)),
                "L19_top10pct_seq_share": share_top10,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "task4_summary.csv"), index=False)
    _plot_task4_summary(summary_df, out_dir)
    print("[task4] done")


# --------------------------------------------------------------------------- #
def crosscheck_exp1(df, exp1_dir):
    """Cross-check our recomputed global pf score against Experiment 1 parquet."""
    files = sorted(glob.glob(os.path.join(exp1_dir, "shard_*.parquet")))
    if not files:
        return None
    e1 = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    col = "s_L19_parameter_flow_subspace"
    if col not in e1.columns or "global_pf_L19" not in df.columns:
        return None
    m = pd.merge(df[["seq_id", "pos", "global_pf_L19"]], e1[["seq_id", "pos", col]],
                 on=["seq_id", "pos"], how="inner")
    if len(m) == 0:
        return None
    d = np.abs(m["global_pf_L19"].to_numpy() - m[col].to_numpy())
    return {"n_matched": int(len(m)), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}


def write_summary(out_dir, meta, df, cc):
    n_tok = len(df)
    n_seq = df["seq_id"].nunique()
    lines = [
        "# MoE Subspace Geometry Analysis (Tasks 1-4)",
        "",
        f"- Model: `{meta.get('model_path')}`  Dataset: `{meta.get('dataset')}`",
        f"- Tokens: {n_tok}  Sequences: {n_seq}  (sampling unit for all CIs/CV = seq_id)",
        f"- Haar base_seed: {meta.get('base_seed')}  ({meta.get('seed_rule')})",
        f"- Hidden dim D={meta.get('hidden_dim')}, top_k={meta.get('top_k')}, score_type=subspace",
        "",
        "## Definitions",
        "- subspace score = ||Q^T h||^2 / ||h||^2 (orthogonal projection energy ratio).",
        "- global: span of all 64 expert prototypes; selected: span of the token's actual top-6 expert prototypes.",
        "- coverage = selected/(global+eps); missing_energy = global - selected.",
        "  missing_energy is ONLY the global expert-subspace component not covered by the selected experts; NOT misrouting.",
        "- random: one fixed same-rank Haar orthonormal subspace per layer (sanity-check baseline; no null p-value, not a null distribution).",
        "- d = real - random; z_l = per-layer cross-token standardized d (relative excess alignment, NOT physical cross-layer energy transfer).",
        "",
    ]
    if cc:
        lines += [f"## Cross-check vs Experiment 1 (global pf, L19)",
                  f"- matched rows: {cc['n_matched']}, max|diff|={cc['max_abs_diff']:.3e}, mean|diff|={cc['mean_abs_diff']:.3e}", ""]
    lines += [
        "## Figures and the question each answers",
        "### Task 1 - global vs selected coverage",
        "- `task1_spearman_loss_{rv,pf}.png`, `task1_metric_loss_correlation_{rv,pf}.png`: per-layer Spearman of {global,selected,coverage,missing_energy,random Haar baseline} with loss.",
        "- `task1_binned_L{19,23}_{rv,pf}.png`: monotonic relation of each metric with mean token NLL.",
        "- `task1_dist_L{19,23}_{rv,pf}.png`: metric distributions split by next-token correctness.",
        "- `task1_correlation_summary.csv`: Spearman(loss) with 95% CI, Spearman(correct), correct/incorrect mean & median.",
        "- `task1_sanity_ranks.csv`: selected<=global fraction/violations, selected & global rank distributions.",
        "  Q: does selected-vs-global coverage relate to token loss/correctness?",
        "### Task 2 - router_visible x parameter_flow joint",
        "- `task2/task2_scatter_L{7,14,19,23}.png` (loss color, 1-99% clipped) and `task2/task2_hexbin_L*.png` (median loss).",
        "- `task2/task2_quadrants.csv`: per median-split quadrant count/loss/accuracy/coverage/missing_energy.",
        "- `task2/task2_quadrant_summary.png`, `task2/task2_quadrant_trends.png`: heatmap and layer-trend views of quadrant loss/accuracy/PF missing energy.",
        "- `task2/task2_cv.csv`: 5-fold group CV (group=seq_id) R2/MAE for loss and AUROC for correct across",
        "- `task2/task2_cv_summary.png`: visual comparison of rv, pf, rv+pf, and interaction predictors across focus layers.",
        "  {rv}, {pf}, {rv+pf}, {rv+pf+interaction}. Q: does the joint carry extra token-difficulty info beyond either alone?",
        "### Task 3 - single Haar baseline",
        "- `task3_real_vs_random.png`, `task3_random_baseline.csv`: real pf vs same-rank Haar (mean/std, Spearman, real_minus_random).",
        "  Q: is real expert geometry more loss/correctness-correlated than a same-rank random subspace? (sanity-check only)",
        "### Task 4 - depth-wise alignment trajectory",
        "- `task4/task4_trajectory_{rv,pf}.png`: loss quartile (Q1-Q4) mean z vs layer with seq-bootstrap 95% CI.",
        "- `task4/task4_trajectory_correctness_{rv,pf}.png`: correct vs incorrect mean z vs layer with seq-bootstrap 95% CI.",
        "- `task4/task4_delta_z_heatmap_{rv,pf}.png`: mean adjacent-layer change delta_z per group.",
        "- `task4/task4_summary.csv`: early/mid/late z and late_minus_early; Spearman(loss), AUROC & group-CV AUROC for correct;",
        "- `task4/task4_summary_metrics.png`: three-panel summary of spearman_loss, auroc_correct, and cv_auroc_correct.",
        "  plus L19 mean z with CI and top-10% sequence contribution share (peak stability).",
        "",
        "## Caveats (no causal claims)",
        "- All relations are correlational; token rows are non-independent (clustered by seq_id).",
        "- missing_energy != misrouting; it is uncovered global subspace energy only.",
        "- The Haar baseline is a single subspace sanity check, not a null distribution; no p-values are computed.",
        "- z is a within-layer cross-token relative quantity; it does not represent energy moving across layers.",
    ]
    with open(os.path.join(out_dir, "analysis_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[summary] wrote {out_dir}/analysis_summary.md")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = load_shards(args.input_dir)
    meta = load_meta(args.input_dir)
    print(f"[geom-analyze] tokens={len(df)} sequences={df['seq_id'].nunique()}")

    cc = crosscheck_exp1(df, args.exp1_dir)
    if cc:
        print(f"[crosscheck] exp1 global pf L19: n={cc['n_matched']} max|diff|={cc['max_abs_diff']:.3e}")

    task1(df, meta, args.out_dir, args.n_boot, args.seed)
    task2(df, meta, args.out_dir, args.n_boot, args.seed, args.max_scatter)
    task3(df, meta, args.out_dir, args.n_boot, args.seed)
    task4(df, meta, args.out_dir, args.n_boot, args.seed)
    write_summary(args.out_dir, meta, df, cc)
    print("[geom-analyze] all tasks done ->", args.out_dir)


if __name__ == "__main__":
    main()
