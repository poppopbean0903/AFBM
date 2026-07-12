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


def _short(s: str) -> str:
    return (
        s.replace("keep_router_top3_plus_recon_tail", "keep")
        .replace("replace_selected_experts", "replace")
        .replace("router_logits_restricted_softmax", "router_softmax")
        .replace("ridge_alpha_pos_norm", "ridge")
    )


def _cfg(df: pd.DataFrame) -> pd.Series:
    return (
        df["selector"].astype(str)
        + "\n"
        + df["intervention"].map(_short).astype(str)
        + "/"
        + df["weight_policy"].map(_short).astype(str)
    )


def _plot_tradeoff(offline: pd.DataFrame, cf: pd.DataFrame, out: Path) -> None:
    off = offline[["layer", "selector", "mean_coverage"]]
    best = (
        cf.sort_values("mean_delta_loss")
        .groupby(["layer", "selector"], as_index=False)
        .first()[["layer", "selector", "mean_delta_loss", "candidate_range", "prototype"]]
    )
    m = best.merge(off, on=["layer", "selector"], how="left")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    layers = sorted(m["layer"].unique().tolist())
    colors = {"all64": "#d62728", "router16": "#1f77b4"}
    markers = {"pf": "o", "rv": "s"}
    for ax, layer in zip(axes, layers):
        sub = m[m.layer == layer]
        for _, r in sub.iterrows():
            ax.scatter(
                r["mean_coverage"],
                r["mean_delta_loss"],
                s=64,
                color=colors.get(str(r["candidate_range"]), "#7f7f7f"),
                marker=markers.get(str(r["prototype"]), "o"),
                alpha=0.9,
            )
            ax.text(r["mean_coverage"] + 0.004, r["mean_delta_loss"] + 0.0015, r["selector"], fontsize=8)
        ax.set_title(f"L{int(layer)}")
        ax.set_xlabel("offline mean coverage")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("best mean ΔNLL by selector")
    fig.suptitle("Task6: offline coverage vs online perturbation")
    fig.tight_layout()
    fig.savefig(out / "keyfig1_tradeoff_offline_vs_online.png", dpi=170)
    plt.close(fig)


def _plot_keep_vs_replace(cf: pd.DataFrame, out: Path) -> None:
    g = cf.groupby(["layer", "intervention"], as_index=False)["mean_delta_loss"].mean()
    layers = sorted(g.layer.unique())
    interventions = ["keep_router_top3_plus_recon_tail", "replace_selected_experts"]
    x = np.arange(len(layers))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    for i, itv in enumerate(interventions):
        vals = [g[(g.layer == l) & (g.intervention == itv)]["mean_delta_loss"].iloc[0] for l in layers]
        ax.bar(x + (i - 0.5) * w, vals, width=w, label=_short(itv))
    ax.set_xticks(x, [f"L{int(l)}" for l in layers])
    ax.set_ylabel("mean ΔNLL (avg over selectors/policies)")
    ax.set_title("Task6: intervention choice")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "keyfig2_keep_vs_replace.png", dpi=170)
    plt.close(fig)


def _plot_range_effect(cf: pd.DataFrame, out: Path) -> None:
    g = cf.groupby(["layer", "candidate_range"], as_index=False)["mean_delta_loss"].mean()
    layers = sorted(g.layer.unique())
    ranges = ["router16", "all64"]
    x = np.arange(len(layers))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    for i, rg in enumerate(ranges):
        vals = [g[(g.layer == l) & (g.candidate_range == rg)]["mean_delta_loss"].iloc[0] for l in layers]
        ax.bar(x + (i - 0.5) * w, vals, width=w, label=rg)
    ax.set_xticks(x, [f"L{int(l)}" for l in layers])
    ax.set_ylabel("mean ΔNLL (avg over selectors/interventions/policies)")
    ax.set_title("Task6: constrained candidates are safer")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "keyfig3_candidate_range_effect.png", dpi=170)
    plt.close(fig)


def _plot_best_configs(cf: pd.DataFrame, out: Path) -> None:
    data = cf.copy()
    data["label"] = _cfg(data)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharex=False)
    for ax, layer in zip(axes, sorted(data.layer.unique())):
        sub = data[data.layer == layer].sort_values("mean_delta_loss").head(8)
        colors = ["#1f77b4" if "router16" in x else "#d62728" for x in sub["candidate_range"]]
        ax.barh(sub["label"], sub["mean_delta_loss"], color=colors)
        ax.invert_yaxis()
        ax.set_title(f"L{int(layer)}: top-8 safest configs")
        ax.set_xlabel("mean ΔNLL")
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "keyfig4_top8_configs_each_layer.png", dpi=170)
    plt.close(fig)


def _plot_subgroup_gradient(sub: pd.DataFrame, out: Path) -> None:
    base = sub[sub["subgroup"] == "high_risk"][["layer", "selector", "intervention", "weight_policy", "mean_delta_loss"]]
    base = base.rename(columns={"mean_delta_loss": "high_risk_delta"})
    q = sub[sub["subgroup"].isin(["loss_Q1_low", "loss_Q4_high"])][
        ["subgroup", "layer", "selector", "intervention", "weight_policy", "mean_delta_loss"]
    ]
    q1 = q[q.subgroup == "loss_Q1_low"].rename(columns={"mean_delta_loss": "q1_delta"})
    q4 = q[q.subgroup == "loss_Q4_high"].rename(columns={"mean_delta_loss": "q4_delta"})
    m = (
        base.merge(q1.drop(columns=["subgroup"]), on=["layer", "selector", "intervention", "weight_policy"], how="inner")
        .merge(q4.drop(columns=["subgroup"]), on=["layer", "selector", "intervention", "weight_policy"], how="inner")
    )
    m["amplification_q4_vs_q1"] = m["q4_delta"] - m["q1_delta"]
    m["label"] = (
        m["selector"].astype(str)
        + "/"
        + m["intervention"].map(_short).astype(str)
        + "/"
        + m["weight_policy"].map(_short).astype(str)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=False)
    for ax, layer in zip(axes, sorted(m.layer.unique())):
        s = m[m.layer == layer].sort_values("amplification_q4_vs_q1", ascending=False).head(10)
        ax.barh(s["label"], s["amplification_q4_vs_q1"], color="#9467bd")
        ax.invert_yaxis()
        ax.set_title(f"L{int(layer)}: Q4-Q1 ΔNLL amplification")
        ax.set_xlabel("loss_Q4_high - loss_Q1_low")
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "keyfig5_subgroup_amplification_q4_minus_q1.png", dpi=170)
    plt.close(fig)


def _plot_samplewise_delta_hist(task6_dir: Path, cf: pd.DataFrame, out: Path) -> None:
    sample_path = task6_dir / "task6_counterfactual_samplewise.csv"
    if not sample_path.exists():
        return
    sample = pd.read_csv(sample_path)
    required = {
        "layer", "selector", "intervention", "weight_policy",
        "delta_loss", "loss_quartile_layer",
    }
    if not required.issubset(set(sample.columns)):
        return

    best = (
        cf.sort_values("mean_delta_loss")
        .groupby(["layer"], as_index=False)
        .first()[["layer", "selector", "intervention", "weight_policy"]]
    )
    q_order = ["Q1_low", "Q2", "Q3", "Q4_high"]
    q_color = {"Q1_low": "#1f77b4", "Q2": "#2ca02c", "Q3": "#ff7f0e", "Q4_high": "#d62728"}
    for _, row in best.iterrows():
        layer = int(row["layer"])
        mask = (
            (sample["layer"] == layer)
            & (sample["selector"] == row["selector"])
            & (sample["intervention"] == row["intervention"])
            & (sample["weight_policy"] == row["weight_policy"])
        )
        sub = sample[mask].copy()
        if sub.empty:
            continue
        sub["loss_quartile_layer"] = sub["loss_quartile_layer"].astype(str)

        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2))
        for q in q_order:
            d = sub.loc[sub["loss_quartile_layer"] == q, "delta_loss"].to_numpy()
            if d.size == 0:
                continue
            axes[0].hist(
                d,
                bins=80,
                alpha=0.35,
                color=q_color[q],
                label=f"{q} (n={d.size})",
            )
        axes[0].axvline(0.0, color="black", lw=0.9)
        axes[0].set_title(
            f"L{layer} {row['selector']} / {_short(row['intervention'])} / {_short(row['weight_policy'])}"
        )
        axes[0].set_xlabel("delta loss (cf - base)")
        axes[0].set_ylabel("count")
        axes[0].grid(alpha=0.25)
        axes[0].legend(fontsize=8)

        stats = (
            sub.groupby("loss_quartile_layer", as_index=False)
            .agg(mean_delta_loss=("delta_loss", "mean"), median_delta_loss=("delta_loss", "median"))
        )
        stats["loss_quartile_layer"] = pd.Categorical(stats["loss_quartile_layer"], categories=q_order, ordered=True)
        stats = stats.sort_values("loss_quartile_layer")
        axes[1].bar(
            stats["loss_quartile_layer"].astype(str),
            stats["mean_delta_loss"],
            color=[q_color.get(x, "#7f7f7f") for x in stats["loss_quartile_layer"].astype(str)],
            alpha=0.9,
            label="mean",
        )
        axes[1].plot(
            stats["loss_quartile_layer"].astype(str),
            stats["median_delta_loss"],
            color="black",
            marker="o",
            lw=1.2,
            label="median",
        )
        axes[1].axhline(0.0, color="black", lw=0.8)
        axes[1].set_xlabel("base loss quartile (layer-wise)")
        axes[1].set_ylabel("delta loss")
        axes[1].set_title("quartile effect size")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].legend(fontsize=8)

        fig.tight_layout()
        fig.savefig(out / f"keyfig6_samplewise_delta_loss_hist_q1q4_L{layer}.png", dpi=170)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task6-dir", type=Path, default=Path("results/DeepSeek-v2-Lite/exp_geom/plots/task6"))
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    task6_dir = args.task6_dir
    out_dir = args.out_dir or task6_dir / "figures_key_findings"
    out_dir.mkdir(parents=True, exist_ok=True)

    offline = pd.read_csv(task6_dir / "task6_offline_summary.csv")
    cf = pd.read_csv(task6_dir / "task6_counterfactual_summary.csv")
    sub = pd.read_csv(task6_dir / "task6_counterfactual_by_subgroup.csv")

    _plot_tradeoff(offline, cf, out_dir)
    _plot_keep_vs_replace(cf, out_dir)
    _plot_range_effect(cf, out_dir)
    _plot_best_configs(cf, out_dir)
    _plot_subgroup_gradient(sub, out_dir)
    _plot_samplewise_delta_hist(task6_dir, cf, out_dir)
    print(f"wrote key figures to {out_dir}")


if __name__ == "__main__":
    main()
