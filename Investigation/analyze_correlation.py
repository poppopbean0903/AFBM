#!/usr/bin/env python3
# coding=utf-8
"""Experiment 1 analysis: correlate per-token subspace-alignment with loss/correctness
and render figures (correlation heatmaps, per-layer bars, binned score-vs-loss,
correct/incorrect distributions)."""
from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir", default="Investigation/results/exp1")
    p.add_argument("--out_dir", default="Investigation/results/exp1/plots")
    p.add_argument("--max_rows", type=int, default=0, help="0 = all")
    return p.parse_args()


def load_shards(input_dir: str, max_rows: int = 0) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(input_dir, "shard_*.parquet"))) + \
        sorted(glob.glob(os.path.join(input_dir, "shard_*.csv")))
    if not files:
        raise FileNotFoundError(f"no shards in {input_dir}")
    dfs = []
    for f in files:
        d = pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=0).reset_index(drop=True)
    return df


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ar = pd.Series(a).rank().to_numpy()
    br = pd.Series(b).rank().to_numpy()
    if ar.std() == 0 or br.std() == 0:
        return float("nan")
    return float(np.corrcoef(ar, br)[0, 1])


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def parse_col(col: str):
    m = re.match(r"s_L(\d+)_(.+)_(raw|subspace)$", col)
    if not m:
        return None
    return int(m.group(1)), m.group(2), m.group(3)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    df = load_shards(args.input_dir, args.max_rows)
    score_cols = [c for c in df.columns if parse_col(c)]
    layers = sorted({parse_col(c)[0] for c in score_cols})
    defs = sorted({parse_col(c)[1] for c in score_cols})
    stypes = sorted({parse_col(c)[2] for c in score_cols})

    loss = df["loss"].to_numpy()
    correct = df["correct"].to_numpy().astype(float)

    rows = []
    for c in score_cols:
        L, d, st = parse_col(c)
        v = df[c].to_numpy()
        rows.append({
            "layer": L, "subspace_def": d, "score_type": st,
            "pearson_loss": _pearson(v, loss),
            "spearman_loss": _spearman(v, loss),
            "pearson_correct": _pearson(v, correct),
            "spearman_correct": _spearman(v, correct),
            "mean_correct": float(v[correct == 1].mean()) if (correct == 1).any() else float("nan"),
            "mean_incorrect": float(v[correct == 0].mean()) if (correct == 0).any() else float("nan"),
        })
    corr_df = pd.DataFrame(rows).sort_values(["subspace_def", "score_type", "layer"])
    csv_path = os.path.join(args.out_dir, "correlation_summary.csv")
    corr_df.to_csv(csv_path, index=False)
    print(f"[analyze] wrote {csv_path}  (n_tokens={len(df)})")

    # heatmaps: layer x (def,score_type) for spearman vs loss and vs correctness
    feat_labels = [f"{d}/{st}" for d in defs for st in stypes]
    for target, key in (("loss", "spearman_loss"), ("correct", "spearman_correct")):
        M = np.full((len(layers), len(feat_labels)), np.nan)
        for i, L in enumerate(layers):
            for j, (d, st) in enumerate([(d, st) for d in defs for st in stypes]):
                sub = corr_df[(corr_df.layer == L) & (corr_df.subspace_def == d) & (corr_df.score_type == st)]
                if len(sub):
                    M[i, j] = sub[key].values[0]
        fig, ax = plt.subplots(figsize=(max(6, len(feat_labels) * 1.2), max(4, len(layers) * 0.3)))
        im = ax.imshow(M, aspect="auto", cmap="coolwarm", vmin=-0.5, vmax=0.5)
        ax.set_xticks(range(len(feat_labels)))
        ax.set_xticklabels(feat_labels, rotation=45, ha="right")
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers)
        ax.set_ylabel("MoE layer")
        ax.set_title(f"Spearman(subspace score, {target})")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fp = os.path.join(args.out_dir, f"heatmap_spearman_{target}.png")
        fig.savefig(fp, dpi=120)
        plt.close(fig)
        print(f"[analyze] wrote {fp}")

    # per-layer bar of spearman-vs-loss for each def (subspace score_type)
    fig, ax = plt.subplots(figsize=(max(6, len(layers) * 0.4), 4))
    width = 0.8 / max(len(defs), 1)
    for k, d in enumerate(defs):
        ys = [corr_df[(corr_df.layer == L) & (corr_df.subspace_def == d) & (corr_df.score_type == "subspace")]["spearman_loss"].values
              for L in layers]
        ys = [y[0] if len(y) else np.nan for y in ys]
        ax.bar(np.arange(len(layers)) + k * width, ys, width, label=d)
    ax.set_xticks(np.arange(len(layers)) + 0.4)
    ax.set_xticklabels(layers)
    ax.set_xlabel("MoE layer")
    ax.set_ylabel("Spearman(score, loss)")
    ax.set_title("Per-layer correlation (orthogonal subspace score)")
    ax.legend()
    ax.axhline(0, color="k", lw=0.5)
    fig.tight_layout()
    fp = os.path.join(args.out_dir, "bar_spearman_loss_subspace.png")
    fig.savefig(fp, dpi=120)
    plt.close(fig)
    print(f"[analyze] wrote {fp}")

    # pick strongest feature (by |spearman_loss|) for detailed plots
    best = corr_df.iloc[corr_df["spearman_loss"].abs().fillna(0).values.argmax()]
    bcol = f"s_L{int(best.layer)}_{best.subspace_def}_{best.score_type}"
    v = df[bcol].to_numpy()
    # binned score vs mean loss
    qs = np.quantile(v, np.linspace(0, 1, 11))
    qs = np.unique(qs)
    if len(qs) > 2:
        bins = np.digitize(v, qs[1:-1])
        centers, mean_loss = [], []
        for b in range(len(qs) - 1):
            m = bins == b
            if m.any():
                centers.append(v[m].mean())
                mean_loss.append(loss[m].mean())
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(centers, mean_loss, marker="o")
        ax.set_xlabel(f"{bcol}")
        ax.set_ylabel("mean token NLL")
        ax.set_title("Binned subspace score vs loss")
        fig.tight_layout()
        fp = os.path.join(args.out_dir, "binned_score_vs_loss.png")
        fig.savefig(fp, dpi=120)
        plt.close(fig)
        print(f"[analyze] wrote {fp}")

    # correct vs incorrect distribution for best feature
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(v[correct == 1], bins=40, alpha=0.6, density=True, label="correct")
    ax.hist(v[correct == 0], bins=40, alpha=0.6, density=True, label="incorrect")
    ax.set_xlabel(bcol)
    ax.set_ylabel("density")
    ax.set_title("Subspace score by correctness")
    ax.legend()
    fig.tight_layout()
    fp = os.path.join(args.out_dir, "dist_correct_vs_incorrect.png")
    fig.savefig(fp, dpi=120)
    plt.close(fig)
    print(f"[analyze] wrote {fp}")


if __name__ == "__main__":
    main()
