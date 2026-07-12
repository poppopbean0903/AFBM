#!/usr/bin/env python3
"""Re-run Task6 offline analysis/report from existing shards (no model load)."""
from __future__ import annotations

import argparse
from pathlib import Path

from Investigation.run_task6_reconstruction_router import analyze_task6


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    p.add_argument("--plots_dir", required=True)
    p.add_argument("--layers", default="19,23")
    args = p.parse_args()
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    offline = Path(args.output_dir) / "offline"
    ns = argparse.Namespace(plots_dir=args.plots_dir, output_dir=args.output_dir)
    analyze_task6(ns, offline, None, layers)
    print(f"[ok] task6 analyze -> {args.plots_dir}/task6")


if __name__ == "__main__":
    main()
