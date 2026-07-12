# coding=utf-8
"""Curate Investigation result artifacts without moving raw experiment outputs."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd


STATUS_COLUMNS = [
    "calibration",
    "exp1",
    "sweep",
    "task1",
    "task2",
    "task3",
    "task4",
    "task5",
    "task6",
    "task6b",
    "subspace_overlap",
    "cross_model",
]

_EXPERIMENT_KEYS = (
    "exp_geom_pc",
    "exp_geom_ac",
    "exp_geom",
    "exp1",
    "cross_model",
)
_MODEL_PREFIXES = ("DeepSeek", "Moonlight")
_MODEL_ALIASES = {
    "DeepSeek-v2-Lite": "DeepSeek-V2-Lite",
}
_TASK_RE = re.compile(r"(task6b|task\d+|subspace_overlap)")


def _iter_result_files(root: Path) -> Iterable[Path]:
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if rel_parts and rel_parts[0] == "curated":
            continue
        yield path


def _detect_model(parts: tuple[str, ...]) -> str:
    if not parts:
        return "global"
    if parts[0] == "cross_model":
        return "cross_model"
    if parts[0].startswith(_MODEL_PREFIXES):
        return parts[0]
    return "global"


def _canonical_model(model: str) -> str:
    return _MODEL_ALIASES.get(model, model)


def _detect_experiment(parts: tuple[str, ...]) -> str:
    if not parts:
        return "unknown"
    if parts[0] == "cross_model":
        return "cross_model"
    for part in parts:
        if part.startswith("sweep"):
            return "sweep"
        if part in _EXPERIMENT_KEYS:
            return part
    return "unknown"


def _detect_task(relative_path: str, experiment: str) -> str:
    match = _TASK_RE.search(relative_path)
    if match:
        return match.group(1)
    if experiment in {"exp1", "sweep", "cross_model"}:
        return experiment
    return "general"


def _artifact_type(path: Path, parts: tuple[str, ...]) -> str:
    if any(part.startswith("_tmp") or part.startswith("_rank") for part in parts):
        return "temp"
    ext = path.suffix.lower()
    if ext in {".png", ".pdf", ".svg"}:
        return "figure"
    if ext in {".csv", ".tsv", ".jsonl"}:
        return "table"
    if ext == ".md":
        return "report"
    if ext in {".parquet", ".pt", ".npy", ".npz"}:
        return "data"
    if ext == ".json":
        return "metadata" if "meta" in path.stem else "table"
    if ext == ".log":
        return "log"
    return "other"


def _artifact_role(artifact_type: str) -> str:
    roles = {
        "temp": "intermediate",
        "figure": "source_figure",
        "table": "source_table",
        "report": "report",
        "data": "raw_data",
        "metadata": "metadata",
        "log": "log",
    }
    return roles.get(artifact_type, "other")


def _source_stage(parts: tuple[str, ...], experiment: str, artifact_type: str) -> str:
    if artifact_type == "temp" or any(part.startswith("_tmp") or part.startswith("_rank") for part in parts):
        return "temp"
    if "subspaces" in parts or any(part.startswith("calib_") for part in parts):
        return "calibration"
    if "plots" in parts or experiment == "cross_model":
        return "analysis"
    if experiment == "sweep" and parts and parts[-1] in {"results.csv", "results.jsonl"}:
        return "evaluation"
    if artifact_type in {"data", "metadata"}:
        return "raw_capture"
    return "other"


def _is_legacy(parts: tuple[str, ...]) -> bool:
    if not parts:
        return False
    return parts[0] == "DeepSeek-v2-Lite" or "exp_geom_ac" in parts


def _is_paper_candidate(path: Path, artifact_type: str, parts: tuple[str, ...]) -> bool:
    if artifact_type not in {"figure", "table", "report"}:
        return False
    if any(part.startswith("_tmp") or part.startswith("_rank") for part in parts):
        return False
    name = path.name.lower()
    if "plan" in name or "smoke" in name:
        return False
    return True


def scan_results(results_root: str | Path) -> pd.DataFrame:
    """Return a normalized manifest for files under ``results_root``.

    The scanner is intentionally non-invasive: it does not read large parquet/pt
    payloads and never moves raw experiment artifacts.
    """
    root = Path(results_root)
    rows: list[dict] = []
    for path in _iter_result_files(root):
        rel = path.relative_to(root)
        parts = rel.parts
        rel_s = rel.as_posix()
        experiment = _detect_experiment(parts)
        kind = _artifact_type(path, parts)
        model = _detect_model(parts)
        rows.append(
            {
                "relative_path": rel_s,
                "path": str(path),
                "model": model,
                "model_canon": _canonical_model(model),
                "experiment": experiment,
                "task": _detect_task(rel_s, experiment),
                "artifact_type": kind,
                "artifact_role": _artifact_role(kind),
                "source_stage": _source_stage(parts, experiment, kind),
                "extension": path.suffix.lower().lstrip("."),
                "stem": path.stem,
                "bytes": path.stat().st_size,
                "legacy": _is_legacy(parts),
                "paper_candidate": _is_paper_candidate(path, kind, parts),
            }
        )
    return pd.DataFrame(rows)


def _has_evidence(df: pd.DataFrame, model: str, column: str) -> str:
    model_col = "model_canon" if "model_canon" in df.columns else "model"
    model_df = df[df[model_col] == model]
    if model_df.empty:
        return "missing"

    if column == "calibration":
        hit = model_df[
            (model_df["relative_path"].str.contains("/subspaces/", regex=False))
            | (model_df["stem"].str.startswith("calib_"))
        ]
    elif column == "cross_model":
        hit = model_df[(model_df["model"] == "cross_model") | (model_df["experiment"] == "cross_model")]
    elif column in {"exp1", "sweep"}:
        hit = model_df[model_df["experiment"] == column]
    elif column == "subspace_overlap":
        hit = model_df[
            (model_df["task"] == "subspace_overlap")
            | (model_df["relative_path"].str.contains("subspace_overlap", regex=False))
        ]
    else:
        hit = model_df[model_df["task"] == column]

    if hit.empty:
        return "missing"
    if bool(hit["paper_candidate"].any()):
        return "complete"
    return "partial"


def build_status_matrix(manifest: pd.DataFrame) -> pd.DataFrame:
    """Build a model-by-experiment completion matrix from a manifest."""
    if manifest.empty:
        return pd.DataFrame(columns=["model", *STATUS_COLUMNS])
    model_col = "model_canon" if "model_canon" in manifest.columns else "model"
    models = sorted(manifest[model_col].dropna().unique().tolist())
    rows = []
    for model in models:
        row = {"model": model}
        for col in STATUS_COLUMNS:
            row[col] = _has_evidence(manifest, model, col)
        rows.append(row)
    return pd.DataFrame(rows, columns=["model", *STATUS_COLUMNS])


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    try:
        return df.to_markdown(index=False)
    except Exception:
        header = "| " + " | ".join(df.columns) + " |"
        sep = "| " + " | ".join(["---"] * len(df.columns)) + " |"
        rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.to_numpy()]
        return "\n".join([header, sep, *rows])


def _write_gallery(manifest: pd.DataFrame, out_dir: Path) -> None:
    figures = manifest[(manifest["artifact_type"] == "figure") & (manifest["paper_candidate"])].copy()
    model_col = "model_canon" if "model_canon" in figures.columns else "model"
    figures = figures.sort_values([model_col, "task", "relative_path"])
    lines = [
        "# Result Figure Gallery",
        "",
        "This gallery indexes existing result figures that are plausible paper candidates.",
        "",
    ]
    if figures.empty:
        lines.append("_No figure candidates found._")
    else:
        for _, row in figures.iterrows():
            lines.append(
                f"- **{row[model_col]} / {row['task']}**: "
                f"`{row['relative_path']}`"
            )
    (out_dir / "gallery.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_tables(manifest: pd.DataFrame, status: pd.DataFrame, out_dir: Path) -> None:
    tables = out_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    if manifest.empty:
        pd.DataFrame().to_csv(tables / "artifact_summary_by_task.csv", index=False)
        pd.DataFrame().to_csv(tables / "paper_source_tables.csv", index=False)
        status.to_csv(tables / "status_matrix_long.csv", index=False)
        return

    model_col = "model_canon" if "model_canon" in manifest.columns else "model"
    summary = (
        manifest.groupby(
            [model_col, "experiment", "task", "artifact_type", "artifact_role", "source_stage", "legacy"],
            dropna=False,
            as_index=False,
        )
        .agg(artifact_count=("relative_path", "size"), total_bytes=("bytes", "sum"))
        .rename(columns={model_col: "model"})
        .sort_values(["model", "experiment", "task", "artifact_type", "artifact_role"])
    )
    summary.to_csv(tables / "artifact_summary_by_task.csv", index=False)

    source_tables = manifest[
        (manifest["paper_candidate"])
        & (manifest["artifact_role"].isin(["source_table", "report", "source_figure"]))
    ].copy()
    source_tables = source_tables.rename(columns={model_col: "model_canon_for_table"})
    source_tables = source_tables[
        [
            "model_canon_for_table",
            "model",
            "experiment",
            "task",
            "artifact_role",
            "source_stage",
            "legacy",
            "relative_path",
            "bytes",
        ]
    ].rename(columns={"model_canon_for_table": "model_canon"})
    source_tables = source_tables.sort_values(["model_canon", "task", "artifact_role", "relative_path"])
    source_tables.to_csv(tables / "paper_source_tables.csv", index=False)

    status_long = status.melt(id_vars=["model"], var_name="experiment_task", value_name="status")
    status_long.to_csv(tables / "status_matrix_long.csv", index=False)


def _write_readme(status: pd.DataFrame, out_dir: Path) -> None:
    lines = [
        "# Curated Investigation Results",
        "",
        "This directory is a derived, paper-oriented index over `results/`.",
        "Raw experiment outputs remain in their original locations.",
        "",
        "## Files",
        "",
        "- `manifest.csv`: one row per result artifact with model/task/type metadata.",
        "- `status_matrix.csv` and `status_matrix.md`: model-by-task completion view.",
        "- `tables/`: normalized paper-source tables and artifact summaries.",
        "- `gallery.md`: existing figure candidates grouped by model and task.",
        "- `paper_figures/`: regenerated paper-style figures when `make_paper_figures.py` is run.",
        "",
        "## Regeneration",
        "",
        "```bash",
        "python Investigation/scripts/curate_results.py --results-root Investigation/results",
        "python Investigation/scripts/make_paper_figures.py --results-root Investigation/results --formats png",
        "```",
        "",
        "## Status Matrix",
        "",
        _markdown_table(status),
        "",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def write_curated_outputs(results_root: str | Path, out_dir: str | Path | None = None) -> dict:
    """Write manifest, status matrix, README, and gallery into a curated dir."""
    root = Path(results_root)
    out = Path(out_dir) if out_dir is not None else root / "curated"
    out.mkdir(parents=True, exist_ok=True)

    manifest = scan_results(root)
    status = build_status_matrix(manifest)

    manifest.to_csv(out / "manifest.csv", index=False)
    status.to_csv(out / "status_matrix.csv", index=False)
    (out / "status_matrix.md").write_text(_markdown_table(status) + "\n", encoding="utf-8")
    _write_tables(manifest, status, out)
    _write_gallery(manifest, out)
    _write_readme(status, out)

    return {
        "manifest_rows": int(len(manifest)),
        "status_rows": int(len(status)),
        "out_dir": str(out),
    }
