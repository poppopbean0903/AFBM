#!/usr/bin/env python3
"""Shard EvalPlus by actual task ids.

HumanEval+ has dense task ids, but MBPP+ is sparse (for example Mbpp/2..Mbpp/809
with many gaps). Splitting MBPP+ as 0..378 misses most official tasks. This
helper reads the official EvalPlus task ids and emits inclusive-low/exclusive-high
numeric id ranges that cover those ids.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Iterable


def _parse_task_number(task_id: str) -> int:
    match = re.search(r"/(\d+)$", task_id)
    if not match:
        raise ValueError(f"cannot parse EvalPlus numeric task id from {task_id!r}")
    return int(match.group(1))


def _contiguous_runs(numbers: list[int]) -> list[tuple[int, int, int]]:
    if not numbers:
        return []
    runs: list[tuple[int, int, int]] = []
    start = prev = numbers[0]
    count = 1
    for num in numbers[1:]:
        if num == prev + 1:
            prev = num
            count += 1
            continue
        runs.append((start, prev + 1, count))
        start = prev = num
        count = 1
    runs.append((start, prev + 1, count))
    return runs


def ranges_from_task_numbers(numbers: Iterable[int], shards: int) -> list[tuple[int, int]]:
    nums = sorted(set(int(n) for n in numbers))
    if shards <= 0:
        raise ValueError("shards must be positive")
    if not nums:
        return []
    runs = _contiguous_runs(nums)
    target = max(1, math.ceil(len(nums) / shards))
    # Dense datasets (e.g. HumanEval task ids 0..163) form a single contiguous
    # run; splitting only at run boundaries would emit one shard and waste the
    # remaining NPUs. Pre-split any run longer than target into target-sized
    # sub-runs so dense ids can spread across shards too.
    split_runs: list[tuple[int, int, int]] = []
    for start, end, count in runs:
        if count <= target:
            split_runs.append((start, end, count))
            continue
        sub = start
        while sub < end:
            sub_end = min(sub + target, end)
            split_runs.append((sub, sub_end, sub_end - sub))
            sub = sub_end
    runs = split_runs
    out: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end: int | None = None
    cur_count = 0

    for idx, (start, end, count) in enumerate(runs):
        remaining_slots = shards - len(out)
        if cur_start is not None and remaining_slots > 1:
            if cur_count >= target or (cur_count > 0 and cur_count + count > target):
                out.append((cur_start, cur_end if cur_end is not None else end))
                cur_start = None
                cur_end = None
                cur_count = 0
        if cur_start is None:
            cur_start = start
        cur_end = end
        cur_count += count

    if cur_start is not None and cur_end is not None:
        out.append((cur_start, cur_end))
    return out


def load_task_numbers(dataset: str) -> list[int]:
    name = dataset.lower()
    if name in {"humaneval", "human_eval", "humanevalplus", "humaneval+"}:
        from evalplus.data import get_human_eval_plus

        task_ids = get_human_eval_plus().keys()
    elif name in {"mbpp", "mbppplus", "mbpp+"}:
        from evalplus.data import get_mbpp_plus

        task_ids = get_mbpp_plus().keys()
    else:
        raise ValueError(f"unsupported EvalPlus dataset: {dataset}")
    return [_parse_task_number(tid) for tid in task_ids]


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit EvalPlus id ranges as 'low high' lines.")
    ap.add_argument("--dataset", required=True, choices=["humaneval", "mbpp"])
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    ranges = ranges_from_task_numbers(load_task_numbers(args.dataset), args.shards)
    if args.json:
        print(json.dumps(ranges))
    else:
        for low, high in ranges:
            print(low, high)


if __name__ == "__main__":
    main()
