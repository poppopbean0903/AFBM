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

from Investigation.results_curator import write_curated_outputs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    outputs = write_curated_outputs(args.results_root, args.out_dir)
    print(f"wrote curated index to {outputs['out_dir']} ({outputs['manifest_rows']} artifacts)")


if __name__ == "__main__":
    main()
