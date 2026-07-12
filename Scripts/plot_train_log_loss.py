#!/usr/bin/env python3
"""Plot training loss curves from /cache/train_log runs on shared figures."""

from __future__ import annotations

import argparse
import ast
import re
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colormaps

LOSS_PAT = re.compile(r"\{'loss':[^}]+\}")
STEP_PAT = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")
PARAM_PAT = re.compile(
    r"_(lr[^_]+|g?bs\d+|ga\d+|ep\d+|len\d+|r\d+|a\d+|rt\d+)(?=_|$)"
)
LEGEND_KEYS = ("lr", "gbs", "bs")
GROUP_KEYS = ("ep", "ga", "len", "r", "a", "rt")


def parse_log(path: Path) -> list[tuple[int, float]]:
    text = path.read_text(errors="replace")
    records: list[tuple[int, float]] = []
    for m in LOSS_PAT.finditer(text):
        chunk = text[max(0, m.start() - 800) : m.start()]
        steps = STEP_PAT.findall(chunk)
        if not steps:
            continue
        step, _ = map(int, steps[-1])
        loss = float(ast.literal_eval(m.group())["loss"])
        records.append((step, loss))
    return records


def parse_run_params(dirname: str) -> dict[str, str]:
    params: dict[str, str] = {}
    for token in PARAM_PAT.findall(dirname):
        if token.startswith("lr"):
            params["lr"] = token[2:]
        elif token.startswith("gbs"):
            params["gbs"] = token[3:]
        elif token.startswith("bs"):
            params["bs"] = token[2:]
        elif token.startswith("ga"):
            params["ga"] = token[2:]
        elif token.startswith("ep"):
            params["ep"] = token[2:]
        elif token.startswith("len"):
            params["len"] = token[3:]
        elif token.startswith("rt"):
            params["rt"] = token[2:]
        elif token.startswith("r"):
            params["r"] = token[1:]
        elif token.startswith("a"):
            params["a"] = token[1:]
    return params


def run_prefix(dirname: str) -> str:
    m = re.match(r"(Train_Model-[^_]+_Alg-[^_]+-Data_[^_]+)_", dirname)
    return m.group(1) if m else dirname


def group_key(prefix: str, params: dict[str, str]) -> tuple:
    return (prefix, tuple((k, params[k]) for k in GROUP_KEYS if k in params))


def legend_label(params: dict[str, str]) -> str:
    parts = []
    for key in LEGEND_KEYS:
        if key in params:
            parts.append(f"{key}={params[key]}")
    return ", ".join(parts) if parts else "run"


def fixed_suffix(params: dict[str, str]) -> str:
    fixed = {k: v for k, v in sorted(params.items()) if k not in LEGEND_KEYS}
    if not fixed:
        return "sweep"
    return "_".join(f"{k}{v}" for k, v in fixed.items())


def plot_group(
    runs: list[tuple[str, dict[str, str], list[tuple[int, float]]]],
    prefix: str,
    out_dir: Path,
) -> Path | None:
    if not runs:
        return None

    fig, ax = plt.subplots(figsize=(11, 6))
    colors = colormaps["tab20"].colors
    plotted = 0
    for i, (dirname, params, records) in enumerate(
        sorted(
            runs,
            key=lambda x: (x[1].get("lr", ""), x[1].get("gbs", x[1].get("bs", ""))),
        )
    ):
        if not records:
            print(f"skip {dirname}: no loss entries")
            continue
        steps, losses = zip(*records)
        ax.plot(
            steps,
            losses,
            label=legend_label(params),
            color=colors[i % len(colors)],
            linewidth=1.5,
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(prefix.replace("_", " "))
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    suffix = fixed_suffix(runs[0][1])
    out = out_dir / f"loss_{prefix}_{suffix}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out} ({plotted} curves)")
    return out


def collect_runs(log_root: Path) -> list[tuple[str, dict[str, str], Path]]:
    runs = []
    for run_dir in sorted(log_root.iterdir()):
        if not run_dir.is_dir():
            continue
        log_path = run_dir / "train.log"
        if not log_path.is_file():
            continue
        runs.append((run_dir.name, parse_run_params(run_dir.name), log_path))
    return runs


def main() -> None:
    p = argparse.ArgumentParser(description="Plot loss curves from /cache/train_log.")
    p.add_argument("--log-root", type=Path, default=Path("/cache/train_log"))
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    log_root = args.log_root
    out_dir = args.out_dir or log_root
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_runs = collect_runs(log_root)
    if not raw_runs:
        raise SystemExit(f"No train.log found under {log_root}")

    grouped: dict[tuple, list[tuple[str, dict[str, str], list[tuple[int, float]]]]] = defaultdict(list)
    for dirname, params, log_path in raw_runs:
        grouped[group_key(run_prefix(dirname), params)].append(
            (dirname, params, parse_log(log_path))
        )

    saved = 0
    for (prefix, _), runs in grouped.items():
        if plot_group(runs, prefix, out_dir):
            saved += 1

    if saved == 0:
        raise SystemExit("No figures generated.")


if __name__ == "__main__":
    main()
