# coding=utf-8
"""Shared plotting utilities for paper-oriented Investigation figures."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFINITION_LABELS = {
    "router_visible": "RV",
    "activation_centroid": "AC",
    "parameter_flow": "PF",
    "expert_pca": "PC",
}

METRIC_LABELS = {
    "global": "global",
    "selected": "selected",
    "coverage": "coverage",
    "missing_energy": "missing",
}


def setup_paper_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 300,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def short_definition(value: str) -> str:
    return DEFINITION_LABELS.get(str(value), str(value))


def short_metric(value: str) -> str:
    return METRIC_LABELS.get(str(value), str(value))


def short_config(value: str) -> str:
    s = str(value)
    replacements = {
        "base_topm_signal_rerank": "rerank",
        "base_plus_signal": "base+S",
        "next_router_confidence": "RouterConf",
        "subspace_align": "Subspace",
        "all_experts": "all",
        "top_m": "top-m",
        "keep_router_top3_plus_recon_tail": "keep top3+recon",
        "replace_selected_experts": "replace selected",
        "router_logits_restricted_softmax": "router softmax",
        "ridge_alpha_pos_norm": "ridge +pos",
        "pf_greedy": "PF greedy",
        "rv_greedy": "RV greedy",
        "pf_row_alignment": "PF row align",
        "rv_row_alignment": "RV row align",
        "_router16": " / router16",
        "_all64": " / all64",
        "_": " ",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)
    return s


def save_figure(fig, base_path: str | Path, formats: Iterable[str]) -> list[Path]:
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        out = base.with_suffix("." + fmt.lstrip("."))
        fig.savefig(out, bbox_inches="tight")
        written.append(out)
    plt.close(fig)
    return written


def finite_symmetric_limits(values, min_abs: float = 0.01) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return -min_abs, min_abs
    vmax = max(float(np.nanpercentile(np.abs(arr), 98)), min_abs)
    return -vmax, vmax
