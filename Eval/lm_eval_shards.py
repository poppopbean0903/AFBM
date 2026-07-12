#!/usr/bin/env python3
"""Plan disjoint lm-eval sample shards for isolated data-parallel eval.

Uses lm_eval --samples JSON to split leaf tasks across N independent workers
(no HCCL / accelerate). Stable global ordering: sorted task names, then doc idx.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any


def _parse_limit(raw: str | None) -> int | None:
    if raw is None or raw == "":
        return None
    val = float(raw)
    if val <= 0:
        return None
    if val < 1:
        return None  # fractional limits handled after counts known
    return int(val)


def _leaf_task_counts(task: str) -> dict[str, int]:
    from lm_eval.tasks import TaskManager

    tm = TaskManager()
    loaded = tm.load([task])
    tasks = loaded.get("tasks") or {}
    counts: dict[str, int] = {}
    for name in sorted(tasks):
        obj = tasks[name]
        if hasattr(obj, "eval_docs"):
            counts[name] = len(list(obj.eval_docs))
    if not counts:
        raise ValueError(f"no leaf tasks found for {task!r}")
    return counts


def plan_sample_shards(
    task: str,
    shards: int,
    *,
    limit: int | float | None = None,
) -> list[dict[str, list[int]]]:
    if shards <= 0:
        raise ValueError("shards must be positive")
    counts = _leaf_task_counts(task)
    pairs: list[tuple[str, int]] = []
    for name in sorted(counts):
        for idx in range(counts[name]):
            pairs.append((name, idx))
    if limit is not None:
        if isinstance(limit, float) and limit < 1:
            pairs = pairs[: max(1, math.ceil(len(pairs) * limit))]
        else:
            pairs = pairs[: int(limit)]
    if not pairs:
        return [{} for _ in range(shards)]
    out: list[dict[str, list[int]]] = [{} for _ in range(shards)]
    for i, (name, idx) in enumerate(pairs):
        shard = i % shards
        out[shard].setdefault(name, []).append(idx)
    for d in out:
        for name in list(d):
            d[name] = sorted(d[name])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit lm_eval --samples shards as JSON lines.")
    ap.add_argument("--task", required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--limit", default="")
    ap.add_argument("--json", action="store_true", help="print one JSON array instead of JSONL")
    args = ap.parse_args()
    lim = _parse_limit(args.limit)
    if args.limit and lim is None and args.limit.strip():
        try:
            lim = float(args.limit)
        except ValueError:
            print(f"invalid --limit {args.limit!r}", file=sys.stderr)
            raise SystemExit(2)
    shards = plan_sample_shards(args.task, args.shards, limit=lim)
    if args.json:
        print(json.dumps(shards, ensure_ascii=False))
    else:
        for s in shards:
            print(json.dumps(s, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
