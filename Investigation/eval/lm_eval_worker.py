#!/usr/bin/env python3
# coding=utf-8
"""Distributed lm_eval worker: one full model per device, sample DP via independent processes."""
from __future__ import annotations

import argparse
import json
import os
import sys

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.eval.lm_eval_wrapper import register_lm_eval_model, set_intervention_config, task_eval_limit
from Investigation.eval.dist_utils import local_device
from Investigation.results_io import _extract_accuracy
from Investigation.stats import RoutingStatsCollector
from Investigation.intervention import RoutingInterventionConfig

_GROUP_TASKS = frozenset({"mmlu"})


def _shard_indices(limit: int, rank: int, world_size: int) -> list[int]:
    return list(range(rank, limit, world_size))


def main():
    register_lm_eval_model()

    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--num_fewshot", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--output_path", required=True)
    p.add_argument("--worker_rank", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=1)
    args = p.parse_args()

    from lm_eval import evaluator

    rank = args.worker_rank
    world_size = args.num_workers
    device = local_device(0)
    tasks = args.tasks.split(",")

    cfg_json = os.environ.get("INVESTIGATION_CONFIG", "{}")
    cfg = RoutingInterventionConfig(**json.loads(cfg_json))
    stats = RoutingStatsCollector()
    set_intervention_config(cfg, stats)

    results = None
    local_acc = {"accuracy": None, "acc_norm": None, "sample_count": 0}
    task0 = tasks[0]
    task_limit = task_eval_limit(task0, args.limit)
    sample_indices: list[int] = []
    if task_limit and world_size > 1:
        sample_indices = _shard_indices(task_limit, rank, world_size)

    run_eval = world_size <= 1 or not task_limit or sample_indices
    if run_eval:
        model_args = (
            f"pretrained={args.model_path},trust_remote_code=True,"
            f"attn_implementation=eager,dtype=bfloat16"
        )
        eval_kwargs: dict = {"limit": task_limit}
        if sample_indices and task0 not in _GROUP_TASKS:
            eval_kwargs = {"samples": {task0: sample_indices}, "limit": None}
        elif sample_indices and task0 in _GROUP_TASKS:
            eval_kwargs = {"limit": len(sample_indices)}

        results = evaluator.simple_evaluate(
            model="ds_v2_intervention",
            model_args=model_args,
            tasks=tasks,
            num_fewshot=args.num_fewshot,
            batch_size=args.batch_size,
            device=device,
            confirm_run_unsafe_code=True,
            **eval_kwargs,
        )
        extracted = _extract_accuracy(results or {}, task0)
        local_acc = {
            **extracted,
            "sample_count": len(sample_indices) if sample_indices else (task_limit or 0),
        }

    os.makedirs(args.output_path, exist_ok=True)
    with open(os.path.join(args.output_path, "local_acc.json"), "w", encoding="utf-8") as f:
        json.dump(local_acc, f, indent=2)
    local_stats = stats.summarize()
    with open(os.path.join(args.output_path, "routing_stats.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in local_stats.items() if not str(k).startswith("_")}, f, indent=2)
    print(f"[worker rank={rank}] saved -> {args.output_path} samples={local_acc['sample_count']}")


if __name__ == "__main__":
    main()
