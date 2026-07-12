# coding=utf-8
"""Merge routing stats from multiple DP ranks."""
from __future__ import annotations

import math
from typing import Any, Dict, List


def merge_routing_stats(stats_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    stats_list = [s for s in stats_list if s]
    if not stats_list:
        return {}
    if len(stats_list) == 1:
        return _public_stats(stats_list[0])

    total_tokens = sum(int(s.get("n_routing_tokens", 0)) for s in stats_list)
    overlap_sum = sum(
        float(s.get("_overlap_sum", s.get("route_topk_overlap", 0.0) * s.get("n_routing_tokens", 0)))
        for s in stats_list
    )
    overlap = overlap_sum / max(total_tokens, 1)

    all_signals: List[float] = []
    expert_counts: Dict[int, int] = {}
    max_runtime = 0.0
    for s in stats_list:
        all_signals.extend(s.get("_signal_values", []))
        max_runtime = max(max_runtime, float(s.get("runtime_sec", 0.0)))
        for k, v in (s.get("_expert_counts") or {}).items():
            expert_counts[int(k)] = expert_counts.get(int(k), 0) + int(v)

    sig_mean = sum(all_signals) / len(all_signals) if all_signals else 0.0
    sig_var = (
        sum((x - sig_mean) ** 2 for x in all_signals) / len(all_signals) if len(all_signals) > 1 else 0.0
    )
    total_assign = sum(expert_counts.values()) or 1
    probs = [c / total_assign for c in expert_counts.values()]
    entropy = -sum(p * math.log(p + 1e-12) for p in probs)

    out = {
        "route_topk_overlap": overlap,
        "expert_load_entropy": entropy,
        "active_expert_count": len(expert_counts),
        "signal_mean": sig_mean,
        "signal_var": sig_var,
        "runtime_sec": max_runtime,
        "n_routing_tokens": total_tokens,
        "num_devices": len(stats_list),
    }
    return out


def _public_stats(s: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in s.items() if not k.startswith("_")}
