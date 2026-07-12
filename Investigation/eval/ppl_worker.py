#!/usr/bin/env python3
# coding=utf-8
"""Distributed PPL worker entry (accelerate launch)."""
from __future__ import annotations

import argparse
import json
import os
import sys

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.eval.ppl_eval import run_ppl_eval
from Investigation.eval.dist_utils import dist_info, get_accelerator
from Investigation.intervention import RoutingInterventionConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--output_path", required=True)
    args = p.parse_args()

    cfg = RoutingInterventionConfig(**json.loads(os.environ.get("INVESTIGATION_CONFIG", "{}")))
    result = run_ppl_eval(
        args.model_path, cfg,
        max_samples=args.max_samples,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )
    acc = get_accelerator()
    _, world_size, is_main = dist_info(acc)
    result["num_devices"] = world_size

    if is_main:
        os.makedirs(args.output_path, exist_ok=True)
        out = os.path.join(args.output_path, "ppl_result.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[ppl_worker] -> {out}")


if __name__ == "__main__":
    main()
