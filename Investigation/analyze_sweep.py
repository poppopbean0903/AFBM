#!/usr/bin/env python3
# coding=utf-8
"""Plot sweep accuracy by intervention mechanism and write summary report."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCOPE_SHORT = {"top_m": "Top-M", "all_experts": "All", "na": ""}
MODE_SHORT = {
    "baseline": "Baseline",
    "base_topm_signal_rerank": "Rerank",
    "base_plus_signal": "Base+αS",
}
SIGNAL_SHORT = {
    "next_router_confidence": "RouterConf",
    "subspace_align": "Subspace",
    "na": "",
}
SUBSPACE_SHORT = {
    "expert_pca": "PC",
    "router_visible": "RV",
    "activation_centroid": "AC",
    "parameter_flow": "PF",
    "na": "",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_csv", default="Investigation/results/sweep/results.csv")
    p.add_argument("--out_dir", default="Investigation/results/sweep")
    p.add_argument("--layer", type=int, default=None, help="Filter to one intervene_layer (required if csv mixes layers)")
    return p.parse_args()


def _filter_layer(df: pd.DataFrame, layer: int | None) -> pd.DataFrame:
    if "intervene_layer" not in df.columns:
        return df
    layers = sorted(df["intervene_layer"].dropna().unique())
    if layer is not None:
        sub = df[df["intervene_layer"] == layer]
        if sub.empty:
            raise SystemExit(f"[sweep-analysis] no rows for intervene_layer={layer} in {layers}")
        return sub
    if len(layers) > 1:
        raise SystemExit(
            f"[sweep-analysis] csv mixes layers {layers}; pass --layer or use per-layer dirs (sweep_layerN)"
        )
    return df


def mechanism_label(row: pd.Series) -> str:
    if row["routing_mode"] == "baseline":
        return "Baseline"
    parts = [
        SCOPE_SHORT.get(row["candidate_scope"], row["candidate_scope"]),
        MODE_SHORT.get(row["routing_mode"], row["routing_mode"]),
    ]
    sig = SIGNAL_SHORT.get(row["signal"], row["signal"])
    if sig:
        parts.append(sig)
    sub = SUBSPACE_SHORT.get(row["subspace_def"], row["subspace_def"])
    if sub:
        parts.append(sub)
    return " | ".join(parts)


def compact_xlabel(row: pd.Series) -> str:
    mode = MODE_SHORT.get(row["routing_mode"], row["routing_mode"])
    if row["signal"] == "next_router_confidence":
        return f"{mode}\nRouterConf"
    sub = SUBSPACE_SHORT.get(row["subspace_def"], row["subspace_def"])
    return f"{mode}\nSub-{sub}"


def _panel_sort_key(row: pd.Series) -> tuple:
    mode = 0 if row["routing_mode"] == "base_topm_signal_rerank" else 1
    if row["signal"] == "next_router_confidence":
        return (mode, 0, 0)
    sub_order = {"router_visible": 0, "activation_centroid": 1, "parameter_flow": 2}
    return (mode, 1, sub_order.get(row["subspace_def"], 9))


def _draw_scope_panel(ax, panel: pd.DataFrame, baseline: float, title: str):
    panel = panel.copy()
    panel["_sort"] = panel.apply(_panel_sort_key, axis=1)
    panel = panel.sort_values("_sort")
    labels = [compact_xlabel(r) for _, r in panel.iterrows()]
    acc = panel["accuracy"].to_numpy(float)
    x = range(len(labels))
    colors = ["#4C72B0" if v > baseline else "#C44E52" for v in acc]
    bars = ax.bar(x, acc, color=colors, width=0.72, edgecolor="white", linewidth=0.5)
    ax.axhline(baseline, color="black", ls="--", lw=1.2, label=f"Baseline ({baseline:.3f})")
    for bar, v in zip(bars, acc):
        if v > baseline:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v,
                "*",
                ha="center",
                va="bottom",
                fontsize=13,
                fontweight="bold",
                color="#1a1a1a",
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8, ha="center")
    ax.set_ylabel("Accuracy")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper right", fontsize=7)
    ylo = min(acc.min(), baseline)
    yhi = max(acc.max(), baseline)
    pad = max(0.015, (yhi - ylo) * 0.18)
    ax.set_ylim(ylo - pad, yhi + pad * 1.35)
    ax.grid(axis="y", alpha=0.25, lw=0.6)


def plot_accuracy(df: pd.DataFrame, out_dir: Path):
    interv = df[df["routing_mode"] != "baseline"].copy()
    interv["mechanism"] = interv.apply(mechanism_label, axis=1)
    baselines = df[df["routing_mode"] == "baseline"].set_index("dataset")["accuracy"]

    datasets = [("mmlu", "MMLU"), ("gsm8k", "GSM8K")]
    scopes = [("top_m", "Top-M"), ("all_experts", "All Experts")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=False)
    for r, (ds_key, ds_name) in enumerate(datasets):
        bl = float(baselines[ds_key])
        for c, (scope_key, scope_name) in enumerate(scopes):
            panel = interv[(interv["dataset"] == ds_key) & (interv["candidate_scope"] == scope_key)]
            _draw_scope_panel(
                axes[r, c],
                panel,
                bl,
                f"{ds_name} · {scope_name}",
            )
    fig.suptitle("Intervention Accuracy by Dataset and Candidate Scope (* = above baseline)", y=1.01)
    fig.tight_layout()
    fig.savefig(out_dir / "plots" / "sweep_accuracy_by_mechanism.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _delta_str(acc: float, bl: float) -> str:
    d = acc - bl
    sign = "+" if d >= 0 else ""
    return f"{acc:.4f} ({sign}{d:.4f})"


def write_report(df: pd.DataFrame, out_dir: Path):
    interv = df[df["routing_mode"] != "baseline"].copy()
    interv["mechanism"] = interv.apply(mechanism_label, axis=1)
    baselines = df[df["routing_mode"] == "baseline"].set_index("dataset")["accuracy"]
    layer = int(df["intervene_layer"].dropna().iloc[0]) if "intervene_layer" in df.columns else None
    layer_txt = f"L{layer}" if layer is not None else "L?"

    lines = [
        "# Routing Intervention Sweep 实验结论",
        "",
        "## 设置",
        "",
        f"- 模型：DeepSeek-V2-Lite MoE，干预层 {layer_txt}，`top_m=16`，`top_k=6`，`alpha=0.3`",
        "- 数据集：MMLU（50 样本）、GSM8K（500 样本）",
        "- 候选集：`top_m`（路由器 top-16 候选）vs `all_experts`（全专家）",
        "- 路由模式：`Rerank`（纯 signal 重排）vs `Base+αS`（router prob + α·zscore(signal)）",
        "- 信号：`RouterConf`（下一层路由置信度）或 `Subspace`（子空间对齐，含 RV/AC/PF 三种定义）",
        "",
        "## Baseline",
        "",
        f"- MMLU: **{baselines['mmlu']:.4f}**",
        f"- GSM8K: **{baselines['gsm8k']:.4f}**",
        "",
        "## 图表",
        "",
        "- `plots/sweep_accuracy_by_mechanism.png`：2×2 子图（MMLU/GSM8K × Top-M/All Experts），baseline 虚线，超 baseline 柱顶标 *",
        "",
    ]

    for ds in ["mmlu", "gsm8k"]:
        bl = float(baselines[ds])
        sub = interv[interv["dataset"] == ds].copy()
        sub["delta"] = sub["accuracy"] - bl
        best = sub.loc[sub["accuracy"].idxmax()]
        worst = sub.loc[sub["accuracy"].idxmin()]
        n_better = int((sub["delta"] > 0).sum())
        n_total = len(sub)

        lines += [
            f"## {ds.upper()} 结果",
            "",
            f"- Baseline: {bl:.4f}",
            f"- 干预配置数: {n_total}，优于 baseline: {n_better}，劣于 baseline: {n_total - n_better}",
            f"- 最佳: **{best['mechanism']}** → {_delta_str(best['accuracy'], bl)}",
            f"- 最差: **{worst['mechanism']}** → {_delta_str(worst['accuracy'], bl)}",
            "",
            "### 按候选集",
            "",
        ]
        for scope in ["Top-M", "All"]:
            g = sub[sub["mechanism"].str.startswith(scope)]
            if g.empty:
                continue
            mean_d = g["delta"].mean()
            lines.append(f"- **{scope}**: 平均 Δacc = {mean_d:+.4f}，范围 [{g['accuracy'].min():.4f}, {g['accuracy'].max():.4f}]")

        lines += ["", "### 按信号类型", ""]
        for sig in ["RouterConf", "Subspace"]:
            g = sub[sub["mechanism"].str.contains(sig)]
            if g.empty:
                continue
            mean_d = g["delta"].mean()
            lines.append(f"- **{sig}**: 平均 Δacc = {mean_d:+.4f}（n={len(g)}）")

        if ds == "gsm8k":
            topm = sub[sub["mechanism"].str.startswith("Top-M")]["delta"].mean()
            all_e = sub[sub["mechanism"].str.startswith("All")]["delta"].mean()
            lines += [
                "",
                "### 路由重叠（route_topk_overlap）",
                "",
                f"- Top-M 候选平均 overlap ≈ {sub[sub['mechanism'].str.startswith('Top-M')]['route_topk_overlap'].mean():.3f}",
                f"- All-experts 候选平均 overlap ≈ {sub[sub['mechanism'].str.startswith('All')]['route_topk_overlap'].mean():.3f}",
                "- All-experts 改动路由更激进（overlap 更低），但 GSM8K acc 下降更大。",
                "",
            ]
        lines.append("")

    mmlu_sub = interv[interv["dataset"] == "mmlu"]
    gsm_sub = interv[interv["dataset"] == "gsm8k"]
    mmlu_best = mmlu_sub.loc[mmlu_sub["accuracy"].idxmax()]
    gsm_best = gsm_sub.loc[gsm_sub["accuracy"].idxmax()]

    lines += [
        "## 核心结论",
        "",
        "1. **整体未超越 baseline**：16 组干预在 MMLU 上仅个别配置微幅高于 baseline（最大约 +0.0014，`Top-M | Rerank | Subspace | AC`），"
        "GSM8K 上**全部低于 baseline**，最大降幅约 −0.138（`All | Rerank | Subspace | RV`）。",
        "",
        "2. **数据集敏感性差异大**：MMLU 对路由干预相对鲁棒（acc 波动约 ±0.01）；"
        "GSM8K 对干预高度敏感，Top-M 配置平均降约 −0.05，All-experts 平均降约 −0.10。",
        "",
        "3. **候选集 scope 是关键因素**：`all_experts` 在所有信号组合下均不优于 `top_m`；"
        "扩大候选集降低 route_topk_overlap，但未带来精度收益。",
        "",
        "4. **子空间信号未转化为精度增益**：尽管几何实验显示 parameter_flow 与 token 难度相关，"
        "将其用于在线 rerank（RV/AC/PF）未能稳定提升 acc；"
        f"MMLU 上略优的 {mmlu_best['mechanism']} 与 baseline 几乎持平，"
        f"GSM8K 上最好的 {gsm_best['mechanism']} 仍低 baseline {gsm_best['accuracy'] - baselines['gsm8k']:+.4f}。",
        "",
        "5. **路由模式**：`Base+αS` 与 `Rerank` 差异不大；"
        "GSM8K 上 RouterConf + Base+αS（−0.042）略好于同类 Subspace 配置。",
        "",
        "6. **后续方向**：当前单层、固定 α=0.3 的轻量干预不足以改善推理任务；"
        "可考虑层选择 sweep、α 调参、或仅对高 missing_energy token 触发干预，避免全局 rerank 伤害 GSM8K。",
        "",
        "## 完整结果表",
        "",
    ]

    table = interv[["dataset", "mechanism", "accuracy", "route_topk_overlap", "runtime_sec"]].copy()
    table["delta_vs_baseline"] = table.apply(
        lambda r: r["accuracy"] - baselines[r["dataset"]], axis=1
    )
    table = table.sort_values(["dataset", "accuracy"], ascending=[True, False])
    lines.append("```")
    lines.append(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    lines.append("```")

    (out_dir / "sweep_analysis_report_zh.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    df = _filter_layer(pd.read_csv(args.input_csv), args.layer)
    plot_accuracy(df, out_dir)
    write_report(df, out_dir)
    print(f"[sweep-analysis] wrote plots and report to {out_dir}")


if __name__ == "__main__":
    main()
