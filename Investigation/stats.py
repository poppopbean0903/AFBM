# coding=utf-8
"""Collect routing intervention statistics during eval."""
from __future__ import annotations

import time
from collections import Counter
from typing import Any, Dict, List, Optional

import torch


class RoutingStatsCollector:
    def __init__(self):
        self._overlap_sum = 0.0
        self._n_tokens = 0
        self._signal_values: List[float] = []
        self._expert_counts: Counter = Counter()
        self._t0 = time.perf_counter()

    def record_batch(
        self,
        baseline_idx: torch.Tensor,
        final_idx: torch.Tensor,
        signal_scores: Optional[torch.Tensor] = None,
    ):
        """baseline_idx, final_idx: [T, k]"""
        b = baseline_idx.detach().cpu()
        f = final_idx.detach().cpu()
        T = b.shape[0]
        for t in range(T):
            bs = set(b[t].tolist())
            fs = set(f[t].tolist())
            inter = len(bs & fs)
            union = len(bs | fs) or 1
            self._overlap_sum += inter / union
            self._n_tokens += 1
            for e in f[t].tolist():
                self._expert_counts[int(e)] += 1
        if signal_scores is not None:
            self._signal_values.extend(signal_scores.detach().float().reshape(-1).tolist())

    def summarize(self) -> Dict[str, Any]:
        import math

        n = max(self._n_tokens, 1)
        sig_mean = sum(self._signal_values) / len(self._signal_values) if self._signal_values else 0.0
        sig_var = (
            sum((x - sig_mean) ** 2 for x in self._signal_values) / len(self._signal_values)
            if len(self._signal_values) > 1
            else 0.0
        )
        total = sum(self._expert_counts.values()) or 1
        probs = [c / total for c in self._expert_counts.values()]
        entropy = -sum(p * math.log(p + 1e-12) for p in probs)
        return {
            "route_topk_overlap": self._overlap_sum / n,
            "expert_load_entropy": entropy,
            "active_expert_count": len(self._expert_counts),
            "signal_mean": sig_mean,
            "signal_var": sig_var,
            "runtime_sec": time.perf_counter() - self._t0,
            "n_routing_tokens": self._n_tokens,
            "_overlap_sum": self._overlap_sum,
            "_signal_values": self._signal_values,
            "_expert_counts": dict(self._expert_counts),
        }
