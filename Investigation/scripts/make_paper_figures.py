#!/usr/bin/env python3
# coding=utf-8
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from Investigation.paper_viz.make_paper_figures import make_all_paper_figures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--formats", default="png", help="comma-separated formats")
    args = parser.parse_args()
    formats = tuple(x.strip().lstrip(".") for x in args.formats.split(",") if x.strip())
    index = make_all_paper_figures(args.results_root, args.out_dir, formats=formats)
    out_dir = args.out_dir or args.results_root / "curated" / "paper_figures"
    print(f"wrote {len(index)} paper figures to {out_dir}")


if __name__ == "__main__":
    main()
