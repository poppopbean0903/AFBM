#!/usr/bin/env python3
"""Extract per-step training loss from ModelArts logs and plot."""

from __future__ import annotations

import argparse
import ast
import re
from pathlib import Path

import matplotlib.pyplot as plt

DEFAULT_LOG_DIR = Path(__file__).resolve().parent / "logs"
DEFAULT_OUT = Path(__file__).resolve().parent / "figures" / "training_loss.png"

LOSS_PAT = re.compile(r"\{'loss':[^}]+\}")
STEP_PAT = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")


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


def plot_logs(log_dir: Path, out: Path, logs: list[Path] | None = None) -> None:
    paths = sorted(logs or log_dir.glob("*.log"))
    if not paths:
        raise SystemExit(f"No log files under {log_dir}")

    fig, ax = plt.subplots(figsize=(10, 6))
    for path in paths:
        records = parse_log(path)
        if not records:
            print(f"skip {path.name}: no loss entries")
            continue
        steps, losses = zip(*records)
        final_loss = losses[-1]
        ax.plot(
            steps,
            losses,
            label=f"{path.stem} (final={final_loss:.4f})",
            linewidth=1.5,
        )

    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"Saved -> {out}")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot training loss curves from logs.")
    p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--logs", nargs="*", type=Path, help="Specific log files (default: all *.log)")
    args = p.parse_args()
    plot_logs(args.log_dir, args.out, args.logs)


if __name__ == "__main__":
    main()
