# coding=utf-8
"""Generate compact, paper-oriented figures from existing result CSVs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Investigation.paper_viz.common import (
    finite_symmetric_limits,
    save_figure,
    setup_paper_style,
    short_config,
    short_definition,
    short_metric,
)


def _model_from_path(path: Path, root: Path) -> str:
    parts = path.relative_to(root).parts
    if not parts:
        return "global"
    if parts[0] == "cross_model":
        return "cross_model"
    if parts[0].startswith("sweep"):
        return "global"
    if parts[0] == "DeepSeek-v2-Lite":
        return "DeepSeek-V2-Lite"
    return parts[0]


def _find_csvs(root: Path, name: str) -> list[Path]:
    return [
        p
        for p in sorted(root.rglob(name))
        if p.is_file() and "curated" not in p.relative_to(root).parts
    ]


def _find_sweep_results(root: Path) -> list[Path]:
    paths = []
    for path in _find_csvs(root, "results.csv"):
        parts = path.relative_to(root).parts
        if any(part.startswith("sweep") for part in parts):
            paths.append(path)
    return paths


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _with_source(df: pd.DataFrame, path: Path, root: Path) -> pd.DataFrame:
    out = df.copy()
    out["result_model"] = _model_from_path(path, root)
    out["source_csv"] = str(path)
    return out


def _load_csvs(root: Path, name: str, required: set[str]) -> pd.DataFrame:
    frames = []
    for path in _find_csvs(root, name):
        df = _safe_read_csv(path)
        if df is None or not required.issubset(df.columns):
            continue
        frames.append(_with_source(df, path, root))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _prototype_from_path(path_text: str, fallback: str = "") -> str:
    text = path_text.lower()
    if "activation_centroid" in text or "task5_ac" in text:
        return "activation_centroid"
    if "expert_pca" in text or "task5_pc" in text:
        return "expert_pca"
    if "parameter_flow" in text or "task5_pf" in text:
        return "parameter_flow"
    if "router_visible" in text or "task5_rv" in text:
        return "router_visible"
    return fallback


def _short_feature(value: str) -> str:
    s = str(value).replace("loss ~ ", "")
    s = s.replace("router_visible", "RV").replace("parameter_flow", "PF")
    s = s.replace("activation_centroid", "AC").replace("expert_pca", "PC")
    s = s.replace("rv", "RV").replace("pf", "PF").replace("ac", "AC").replace("pc", "PC")
    s = s.replace("+interaction", "+int")
    return s


def _short_signal(value: str) -> str:
    value = str(value)
    short = short_definition(value)
    return short if short != value else short_config(value)


def _heatmap(
    ax,
    mat: pd.DataFrame,
    *,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
    title: str,
    cbar_label: str | None = None,
    fmt: str | None = None,
):
    arr = mat.to_numpy(float)
    im = ax.imshow(arr, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, loc="left")
    ax.set_xticks(np.arange(len(mat.columns)), [str(c) for c in mat.columns], rotation=0)
    ax.set_yticks(np.arange(len(mat.index)), mat.index)
    if fmt:
        for yi in range(arr.shape[0]):
            for xi in range(arr.shape[1]):
                val = arr[yi, xi]
                if np.isfinite(val):
                    ax.text(xi, yi, format(val, fmt), ha="center", va="center", fontsize=7)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    if cbar_label:
        cbar.set_label(cbar_label)
    return im


def _write_index(index: list[dict], out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(index)
    df.to_csv(out_dir / "figure_index.csv", index=False)
    lines = ["# Paper Figure Index", ""]
    if df.empty:
        lines.append("_No figures were generated._")
    else:
        for _, row in df.iterrows():
            lines.append(f"- **{row['figure_id']}**: {row['title']} (`{row['primary_path']}`)")
    (out_dir / "figure_index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return df


def _load_task1(root: Path) -> pd.DataFrame:
    frames = []
    for path in _find_csvs(root, "task1_correlation_summary.csv"):
        df = pd.read_csv(path)
        if "definition" not in df.columns and "subspace_def" in df.columns:
            df = df.rename(columns={"subspace_def": "definition"})
        required = {"layer", "definition", "metric", "spearman_loss"}
        if not required.issubset(df.columns):
            continue
        if "score_type" in df.columns:
            df = df[df["score_type"].fillna("subspace") == "subspace"]
        df = df.copy()
        df["model"] = _model_from_path(path, root)
        df["source_csv"] = str(path)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _plot_task1_loss_correlation(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    df = _load_task1(root)
    if df.empty:
        return None
    df = df[df["metric"].isin(["global", "coverage", "missing_energy"])].copy()
    if df.empty:
        return None

    # Prefer canonical/current model names but keep legacy-only data when that is all we have.
    model_order = sorted(df["model"].unique().tolist())
    n = len(model_order)
    vmin, vmax = finite_symmetric_limits(df["spearman_loss"], min_abs=0.12)
    row_counts = []
    for model in model_order:
        sub = df[df["model"] == model].copy()
        sub["row"] = sub["definition"].map(short_definition) + " · " + sub["metric"].map(short_metric)
        row_counts.append(max(1, sub["row"].nunique()))
    height_ratios = [max(1.3, 0.16 * r + 0.8) for r in row_counts]
    fig_h = sum(height_ratios) + 1.2
    fig, axes = plt.subplots(
        n,
        1,
        figsize=(9.4, fig_h),
        squeeze=False,
        gridspec_kw={"height_ratios": height_ratios},
    )

    for ax, model in zip(axes[:, 0], model_order):
        sub = df[df["model"] == model].copy()
        sub["row"] = sub["definition"].map(short_definition) + " · " + sub["metric"].map(short_metric)
        layers = sorted(sub["layer"].dropna().astype(int).unique().tolist())
        rows = sorted(sub["row"].unique().tolist())
        mat = sub.pivot_table(index="row", columns="layer", values="spearman_loss", aggfunc="mean")
        mat = mat.reindex(index=rows, columns=layers)
        im = ax.imshow(mat.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(model, loc="left", pad=6)
        ax.set_yticks(np.arange(len(rows)), rows, fontsize=7)
        ax.set_xticks(np.arange(len(layers)), [str(x) for x in layers])
        ax.set_ylabel("prototype · metric", labelpad=8)
        if layers:
            for focus in (19, 23):
                if focus in layers:
                    ax.axvline(layers.index(focus), color="black", lw=0.7, alpha=0.4)
    axes[-1, 0].set_xlabel("MoE layer")
    fig.subplots_adjust(hspace=0.55, right=0.86, top=0.93)
    cbar_ax = fig.add_axes([0.88, 0.18, 0.018, 0.66])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Spearman(metric, token NLL)")
    fig.suptitle("Geometry-loss association across layers", y=0.99)
    written = save_figure(fig, out_dir / "fig_task1_loss_correlation", formats)
    return {
        "figure_id": "task1_loss_correlation",
        "title": "Layer-wise Spearman correlation between geometry metrics and token NLL",
        "primary_path": str(written[0]),
        "source": ";".join(sorted(df["source_csv"].unique().tolist())),
    }


def _find_task6_summary(root: Path) -> Path | None:
    candidates = _find_csvs(root, "task6_counterfactual_summary.csv")
    if not candidates:
        return None
    preferred = [
        p for p in candidates if "DeepSeek-v2-Lite" in p.parts or "DeepSeek-V2-Lite" in p.parts
    ]
    return (preferred or candidates)[0]


def _plot_task6_counterfactual_effects(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    path = _find_task6_summary(root)
    if path is None:
        return None
    df = pd.read_csv(path)
    required = {"layer", "prototype", "candidate_range", "intervention", "weight_policy", "mean_delta_loss"}
    if not required.issubset(df.columns):
        return None
    grouped = (
        df.groupby(["layer", "prototype", "candidate_range", "intervention", "weight_policy"], as_index=False)
        .agg(mean_delta_loss=("mean_delta_loss", "mean"), count=("count", "sum") if "count" in df.columns else ("mean_delta_loss", "size"))
    )
    grouped["config"] = (
        grouped["prototype"].str.upper()
        + " | "
        + grouped["candidate_range"].astype(str)
        + " | "
        + grouped["intervention"].map(short_config)
        + " | "
        + grouped["weight_policy"].map(short_config)
    )
    order = (
        grouped.groupby("config")["mean_delta_loss"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    layers = sorted(grouped["layer"].astype(int).unique().tolist())
    mat = grouped.pivot_table(index="config", columns="layer", values="mean_delta_loss", aggfunc="mean")
    mat = mat.reindex(index=order, columns=layers)
    vmin, vmax = finite_symmetric_limits(mat.to_numpy(float), min_abs=0.05)

    fig, ax = plt.subplots(figsize=(7.8, max(3.6, 0.28 * len(mat) + 1.5)))
    im = ax.imshow(mat.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax.axvline(-0.5, color="none")
    ax.set_xticks(np.arange(len(layers)), [f"L{x}" for x in layers])
    ax.set_yticks(np.arange(len(mat.index)), mat.index)
    ax.set_xlabel("intervention layer")
    ax.set_ylabel("prototype | candidates | intervention | weights")
    ax.set_title("Task6 counterfactual routing effects")
    for yi in range(mat.shape[0]):
        for xi in range(mat.shape[1]):
            val = mat.to_numpy(float)[yi, xi]
            if np.isfinite(val):
                ax.text(xi, yi, f"{val:.2f}", ha="center", va="center", fontsize=7, color="black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("mean ΔNLL (counterfactual - baseline)")
    written = save_figure(fig, out_dir / "fig_task6_counterfactual_effects", formats)
    return {
        "figure_id": "task6_counterfactual_effects",
        "title": "Task6 mean counterfactual ΔNLL grouped by mechanism family",
        "primary_path": str(written[0]),
        "source": str(path),
    }


def _plot_cross_model_deep_missing_energy(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    path = root / "cross_model" / "alignment_loss_correlation_table.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    required = {"model_canon", "layer_band", "definition", "metric", "mean_spearman_loss"}
    if not required.issubset(df.columns):
        return None
    focus = df[(df["layer_band"] == "deep") & (df["metric"] == "missing_energy")].copy()
    if focus.empty:
        return None
    focus["definition_label"] = focus["definition"].map(short_definition)
    mat = focus.pivot_table(
        index="definition_label",
        columns="model_canon",
        values="mean_spearman_loss",
        aggfunc="mean",
    )
    vmin, vmax = finite_symmetric_limits(mat.to_numpy(float), min_abs=0.12)
    fig, ax = plt.subplots(figsize=(max(5.2, 1.3 * len(mat.columns)), max(2.4, 0.42 * len(mat.index) + 1.6)))
    im = ax.imshow(mat.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(mat.columns)), mat.columns, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(mat.index)), mat.index)
    ax.set_xlabel("model")
    ax.set_ylabel("prototype")
    ax.set_title("Deep-layer missing-energy association with token NLL")
    for yi in range(mat.shape[0]):
        for xi in range(mat.shape[1]):
            val = mat.to_numpy(float)[yi, xi]
            if np.isfinite(val):
                ax.text(xi, yi, f"{val:.2f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("mean Spearman(loss)")
    written = save_figure(fig, out_dir / "fig_cross_model_deep_missing_energy", formats)
    return {
        "figure_id": "cross_model_deep_missing_energy",
        "title": "Cross-model deep-layer missing-energy correlation with token NLL",
        "primary_path": str(written[0]),
        "source": str(path),
    }


def _plot_task2_predictive_power(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    df = _load_csvs(root, "task2_cv.csv", {"layer", "model", "cv_r2_loss", "cv_auroc_correct"})
    if df.empty:
        return None
    if "score_type" in df.columns:
        df = df[df["score_type"].fillna("subspace") == "subspace"].copy()
    if df.empty:
        return None

    df = df.rename(columns={"model": "feature_set"})
    df["row"] = df["result_model"] + " | " + df["feature_set"].map(_short_feature)
    layers = sorted(df["layer"].dropna().astype(int).unique().tolist())
    rows = sorted(df["row"].unique().tolist())
    r2 = df.pivot_table(index="row", columns="layer", values="cv_r2_loss", aggfunc="mean").reindex(rows, columns=layers)
    auroc = (
        df.pivot_table(index="row", columns="layer", values="cv_auroc_correct", aggfunc="mean")
        .reindex(rows, columns=layers)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.0, max(3.0, 0.26 * len(rows) + 1.4)), sharey=True)
    r2_vmin = min(0.0, float(np.nanmin(r2.to_numpy(float)))) if np.isfinite(r2.to_numpy(float)).any() else 0.0
    r2_vmax = max(0.08, float(np.nanmax(r2.to_numpy(float)))) if np.isfinite(r2.to_numpy(float)).any() else 0.08
    _heatmap(
        axes[0],
        r2,
        cmap="YlGnBu",
        vmin=r2_vmin,
        vmax=r2_vmax,
        title="A. Loss prediction",
        cbar_label="CV R2",
        fmt=".2f",
    )
    _heatmap(
        axes[1],
        auroc,
        cmap="YlOrRd",
        vmin=0.5,
        vmax=max(0.75, float(np.nanmax(auroc.to_numpy(float)))) if np.isfinite(auroc.to_numpy(float)).any() else 0.75,
        title="B. Correctness prediction",
        cbar_label="CV AUROC",
        fmt=".2f",
    )
    axes[0].set_ylabel("model | geometry feature set")
    for ax in axes:
        ax.set_xlabel("MoE layer")
    fig.suptitle("Task2: complementary geometry predicts token difficulty", y=1.02)
    written = save_figure(fig, out_dir / "fig_task2_predictive_power", formats)
    return {
        "figure_id": "task2_predictive_power",
        "title": "Task2 cross-validated predictive power of joint geometry features",
        "primary_path": str(written[0]),
        "source": ";".join(sorted(df["source_csv"].unique().tolist())),
    }


def _plot_task3_real_vs_random(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    required = {"layer", "definition", "real_mean", "random_mean", "real_spearman_loss", "random_spearman_loss"}
    df = _load_csvs(root, "task3_random_baseline.csv", required)
    if df.empty:
        return None
    if "score_type" in df.columns:
        df = df[df["score_type"].fillna("subspace") == "subspace"].copy()
    if "baseline" in df.columns:
        preferred = df[df["baseline"].astype(str) == "per_def"].copy()
        if not preferred.empty:
            df = preferred
    if df.empty:
        return None

    df["definition_label"] = df["definition"].map(short_definition)
    df["row"] = df["result_model"] + " | " + df["definition_label"]
    df["mean_excess"] = df["real_mean"] - df["random_mean"]
    df["rho_excess"] = df["real_spearman_loss"] - df["random_spearman_loss"]
    rows = sorted(df["row"].unique().tolist())
    layers = sorted(df["layer"].dropna().astype(int).unique().tolist())
    mean_mat = df.pivot_table(index="row", columns="layer", values="mean_excess", aggfunc="mean").reindex(rows, columns=layers)
    rho_mat = df.pivot_table(index="row", columns="layer", values="rho_excess", aggfunc="mean").reindex(rows, columns=layers)
    rho_vmin, rho_vmax = finite_symmetric_limits(rho_mat.to_numpy(float), min_abs=0.08)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, max(3.0, 0.24 * len(rows) + 1.5)), sharey=True)
    _heatmap(
        axes[0],
        mean_mat,
        cmap="viridis",
        vmin=0.0,
        vmax=max(0.05, float(np.nanpercentile(mean_mat.to_numpy(float), 98)))
        if np.isfinite(mean_mat.to_numpy(float)).any()
        else 0.05,
        title="A. Projection excess",
        cbar_label="real mean - Haar mean",
        fmt=".2f",
    )
    _heatmap(
        axes[1],
        rho_mat,
        cmap="RdBu_r",
        vmin=rho_vmin,
        vmax=rho_vmax,
        title="B. Loss-correlation excess",
        cbar_label="rho(real, loss) - rho(Haar, loss)",
        fmt=".2f",
    )
    axes[0].set_ylabel("model | prototype")
    for ax in axes:
        ax.set_xlabel("MoE layer")
    fig.suptitle("Task3: learned expert geometry exceeds matched random subspaces", y=1.02)
    written = save_figure(fig, out_dir / "fig_task3_real_vs_random", formats)
    return {
        "figure_id": "task3_real_vs_random",
        "title": "Task3 real expert subspace signal relative to Haar random baselines",
        "primary_path": str(written[0]),
        "source": ";".join(sorted(df["source_csv"].unique().tolist())),
    }


def _plot_task4_depth_trajectory_summary(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    required = {"definition", "summary", "spearman_loss"}
    df = _load_csvs(root, "task4_summary.csv", required)
    if df.empty:
        return None
    keep = ["early_z", "mid_z", "late_z", "late_minus_early"]
    df = df[df["summary"].isin(keep)].copy()
    if df.empty:
        return None
    df["definition_label"] = df["definition"].map(short_definition)
    df["row"] = df["result_model"] + " | " + df["definition_label"]
    rows = sorted(df["row"].unique().tolist())
    rho = df.pivot_table(index="row", columns="summary", values="spearman_loss", aggfunc="mean").reindex(rows, columns=keep)
    vmin, vmax = finite_symmetric_limits(rho.to_numpy(float), min_abs=0.12)

    has_auroc = "cv_auroc_correct" in df.columns or "auroc_correct" in df.columns
    if has_auroc:
        metric = "cv_auroc_correct" if "cv_auroc_correct" in df.columns else "auroc_correct"
        auroc = df.pivot_table(index="row", columns="summary", values=metric, aggfunc="mean").reindex(rows, columns=keep)
        fig, axes = plt.subplots(1, 2, figsize=(12.0, max(3.0, 0.28 * len(rows) + 1.4)), sharey=True)
        _heatmap(axes[0], rho, cmap="RdBu_r", vmin=vmin, vmax=vmax, title="A. Association with NLL", cbar_label="Spearman", fmt=".2f")
        _heatmap(axes[1], auroc, cmap="YlOrRd", vmin=0.5, vmax=0.75, title="B. Correctness separability", cbar_label=metric, fmt=".2f")
        axes[0].set_ylabel("model | prototype")
        axes[0].set_xlabel("depth summary")
        axes[1].set_xlabel("depth summary")
    else:
        fig, ax = plt.subplots(figsize=(7.0, max(3.0, 0.28 * len(rows) + 1.4)))
        _heatmap(ax, rho, cmap="RdBu_r", vmin=vmin, vmax=vmax, title="Depth-stage association with NLL", cbar_label="Spearman", fmt=".2f")
        ax.set_ylabel("model | prototype")
        ax.set_xlabel("depth summary")
    fig.suptitle("Task4: difficulty signal changes across depth", y=1.02)
    written = save_figure(fig, out_dir / "fig_task4_depth_trajectory_summary", formats)
    return {
        "figure_id": "task4_depth_trajectory_summary",
        "title": "Task4 early/mid/late geometry trajectory summary",
        "primary_path": str(written[0]),
        "source": ";".join(sorted(df["source_csv"].unique().tolist())),
    }


def _plot_task5_overlap_diagnostics(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    required = {"selector", "layer", "mean_overlap", "mean_coverage_gain", "spearman_overlap_loss"}
    df = _load_csvs(root, "task5_overlap_summary_by_layer.csv", required)
    if df.empty:
        return None
    df["prototype"] = [
        _prototype_from_path(src, fallback=str(proto) if "prototype" in df.columns else "")
        for src, proto in zip(df["source_csv"], df["prototype"] if "prototype" in df.columns else [""] * len(df))
    ]
    df["prototype_label"] = df["prototype"].map(short_definition).replace("", "PF")
    df["row"] = df["result_model"] + " | " + df["prototype_label"] + " | " + df["selector"].astype(str)
    rows = sorted(df["row"].unique().tolist())
    layers = sorted(df["layer"].dropna().astype(int).unique().tolist())
    overlap = df.pivot_table(index="row", columns="layer", values="mean_overlap", aggfunc="mean").reindex(rows, columns=layers)
    gain = df.pivot_table(index="row", columns="layer", values="mean_coverage_gain", aggfunc="mean").reindex(rows, columns=layers)
    rho = df.pivot_table(index="row", columns="layer", values="spearman_overlap_loss", aggfunc="mean").reindex(rows, columns=layers)
    rho_vmin, rho_vmax = finite_symmetric_limits(rho.to_numpy(float), min_abs=0.12)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, max(3.2, 0.24 * len(rows) + 1.6)), sharey=True)
    _heatmap(axes[0], overlap, cmap="YlGnBu", vmin=0.0, vmax=max(1.0, np.nanmax(overlap.to_numpy(float))), title="A. Top-k overlap", cbar_label="mean overlap", fmt=".1f")
    _heatmap(axes[1], gain, cmap="viridis", vmin=0.0, vmax=max(0.05, np.nanmax(gain.to_numpy(float))), title="B. Coverage gain", cbar_label="alignment - router", fmt=".2f")
    _heatmap(axes[2], rho, cmap="RdBu_r", vmin=rho_vmin, vmax=rho_vmax, title="C. Overlap vs NLL", cbar_label="Spearman", fmt=".2f")
    axes[0].set_ylabel("model | prototype | selector")
    for ax in axes:
        ax.set_xlabel("MoE layer")
    fig.suptitle("Task5: router selections diverge from alignment-optimal experts", y=1.02)
    written = save_figure(fig, out_dir / "fig_task5_overlap_diagnostics", formats)
    return {
        "figure_id": "task5_overlap_diagnostics",
        "title": "Task5 overlap, coverage gain, and loss association diagnostics",
        "primary_path": str(written[0]),
        "source": ";".join(sorted(df["source_csv"].unique().tolist())),
    }


def _plot_task6b_reconstruction_agreement(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    required = {
        "selector",
        "prototype",
        "candidate_range",
        "layer",
        "frac_top1_align_vs_recon",
        "frac_top1_router_vs_recon",
        "frac_top1_align_vs_router",
    }
    df = _load_csvs(root, "task6b_top1_agreement.csv", required)
    if df.empty:
        return None
    df["prototype_label"] = df["prototype"].map(lambda x: short_definition(str(x).replace("pf", "parameter_flow").replace("rv", "router_visible").replace("ac", "activation_centroid").replace("pc", "expert_pca")))
    df["row"] = df["result_model"] + " | " + df["prototype_label"] + " | " + df["candidate_range"].astype(str)
    rows = sorted(df["row"].unique().tolist())
    layers = sorted(df["layer"].dropna().astype(int).unique().tolist())
    metrics = [
        ("frac_top1_align_vs_recon", "A. Align vs recon"),
        ("frac_top1_router_vs_recon", "B. Router vs recon"),
        ("frac_top1_align_vs_router", "C. Align vs router"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, max(3.2, 0.24 * len(rows) + 1.6)), sharey=True)
    for ax, (metric, title) in zip(axes, metrics):
        mat = df.pivot_table(index="row", columns="layer", values=metric, aggfunc="mean").reindex(rows, columns=layers)
        _heatmap(ax, mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, title=title, cbar_label="top-1 agreement", fmt=".2f")
        ax.set_xlabel("MoE layer")
    axes[0].set_ylabel("model | prototype | candidates")
    fig.suptitle("Task6b: reconstruction-selected experts agree unevenly with router choices", y=1.02)
    written = save_figure(fig, out_dir / "fig_task6b_reconstruction_agreement", formats)
    return {
        "figure_id": "task6b_reconstruction_agreement",
        "title": "Task6b top-1 agreement between reconstruction, alignment, and router choices",
        "primary_path": str(written[0]),
        "source": ";".join(sorted(df["source_csv"].unique().tolist())),
    }


def _plot_sweep_accuracy_delta(root: Path, out_dir: Path, formats: tuple[str, ...]) -> dict | None:
    frames = []
    required = {"dataset", "routing_mode", "accuracy"}
    for path in _find_sweep_results(root):
        df = _safe_read_csv(path)
        if df is None or not required.issubset(df.columns):
            continue
        frames.append(_with_source(df, path, root))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["intervene_layer"] = pd.to_numeric(df.get("intervene_layer", np.nan), errors="coerce")
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    df = df.dropna(subset=["dataset", "routing_mode", "accuracy"]).copy()
    baseline_mask = df["routing_mode"].astype(str).eq("baseline") | df.get("candidate_scope", "").astype(str).eq("na")
    baseline = (
        df[baseline_mask]
        .groupby(["result_model", "dataset"], as_index=False)
        .agg(baseline_accuracy=("accuracy", "mean"))
    )
    interventions = df[~baseline_mask].copy()
    if interventions.empty or baseline.empty:
        return None
    interventions = interventions.merge(baseline, on=["result_model", "dataset"], how="left")
    interventions = interventions.dropna(subset=["baseline_accuracy"]).copy()
    if interventions.empty:
        return None
    interventions["accuracy_delta"] = interventions["accuracy"] - interventions["baseline_accuracy"]
    interventions["signal_label"] = interventions.get("subspace_def", "").fillna("").astype(str)
    interventions.loc[interventions["signal_label"].isin(["", "na"]), "signal_label"] = interventions.get("signal", "").fillna("").astype(str)
    interventions["candidate_label"] = interventions.get("candidate_scope", "").fillna("").astype(str).map(short_config)
    interventions["routing_label"] = interventions["routing_mode"].astype(str).map(short_config)
    interventions["signal_label_short"] = interventions["signal_label"].map(_short_signal)
    interventions["config"] = (
        interventions["result_model"].astype(str)
        + " | "
        + interventions["dataset"].astype(str)
        + " | L"
        + interventions["intervene_layer"].fillna(-1).astype(int).astype(str)
        + " | "
        + interventions["candidate_label"]
        + " | "
        + interventions["routing_label"]
        + " | "
        + interventions["signal_label_short"]
    )
    grouped = (
        interventions.groupby("config", as_index=False)
        .agg(accuracy_delta=("accuracy_delta", "mean"), n=("accuracy_delta", "size"))
        .sort_values("accuracy_delta")
    )
    if len(grouped) > 30:
        grouped = pd.concat([grouped.head(10), grouped.tail(20)], ignore_index=True)
    colors = np.where(grouped["accuracy_delta"].to_numpy(float) >= 0, "#2b8cbe", "#d7301f")

    fig, ax = plt.subplots(figsize=(9.4, max(3.4, 0.27 * len(grouped) + 1.4)))
    ax.barh(grouped["config"], grouped["accuracy_delta"], color=colors)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_xlabel("accuracy - baseline accuracy")
    ax.set_ylabel("configuration")
    ax.set_title("Sweep: routing intervention accuracy deltas")
    ax.grid(axis="x", alpha=0.22)
    written = save_figure(fig, out_dir / "fig_sweep_accuracy_delta", formats)
    return {
        "figure_id": "sweep_accuracy_delta",
        "title": "Sweep accuracy deltas relative to per-dataset baseline",
        "primary_path": str(written[0]),
        "source": ";".join(sorted(interventions["source_csv"].unique().tolist())),
    }


def make_all_paper_figures(
    results_root: str | Path,
    out_dir: str | Path | None = None,
    formats: tuple[str, ...] = ("png",),
) -> pd.DataFrame:
    """Generate all available paper figures and return a figure index."""
    setup_paper_style()
    root = Path(results_root)
    out = Path(out_dir) if out_dir is not None else root / "curated" / "paper_figures"
    out.mkdir(parents=True, exist_ok=True)

    index = []
    for fn in (
        _plot_task1_loss_correlation,
        _plot_task2_predictive_power,
        _plot_task3_real_vs_random,
        _plot_task4_depth_trajectory_summary,
        _plot_task5_overlap_diagnostics,
        _plot_task6_counterfactual_effects,
        _plot_task6b_reconstruction_agreement,
        _plot_sweep_accuracy_delta,
        _plot_cross_model_deep_missing_energy,
    ):
        row = fn(root, out, formats)
        if row is not None:
            index.append(row)
    return _write_index(index, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--formats", default="png", help="comma-separated formats")
    args = parser.parse_args()
    formats = tuple(x.strip().lstrip(".") for x in args.formats.split(",") if x.strip())
    index = make_all_paper_figures(args.results_root, args.out_dir, formats=formats)
    print(f"wrote {len(index)} paper figures to {args.out_dir or args.results_root / 'curated' / 'paper_figures'}")


if __name__ == "__main__":
    main()
