# coding=utf-8
"""Routing variants: re-select top-k experts within a candidate set using a signal.

Selection changes which experts fire; the combination weights stay the model's own
router softmax probabilities for the selected experts (so a no-op selection exactly
reproduces baseline)."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F

from Investigation.signals.base import zscore


def _gather_cand_scores(full_scores: torch.Tensor, cand_idx: torch.Tensor) -> torch.Tensor:
    return full_scores.gather(1, cand_idx)


def apply_routing_mode(
    routing_mode: str,
    scores: torch.Tensor,
    cand_idx: torch.Tensor,
    signal_scores: torch.Tensor,
    top_k: int,
    alpha: float = 0.3,
    norm_topk_prob: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    scores: [T, E] softmax router scores
    cand_idx: [T, C] candidate expert ids
    signal_scores: [T, C]
    returns topk_idx [T, k], topk_weight [T, k] (router probs of selected experts)
    """
    T, C = cand_idx.shape
    base = _gather_cand_scores(scores, cand_idx)  # [T, C] router prob per candidate

    if routing_mode == "base_topm_signal_rerank":
        rank = zscore(signal_scores.float(), dim=-1)
    elif routing_mode == "base_plus_signal":
        rank = base.float() + alpha * zscore(signal_scores.float(), dim=-1)
    else:
        raise ValueError(f"unknown routing_mode: {routing_mode}")

    k = min(top_k, C)
    _, local_idx = torch.topk(rank, k=k, dim=-1, sorted=False)
    topk_idx = cand_idx.gather(1, local_idx)
    topk_weight = base.gather(1, local_idx)

    if k > 1 and norm_topk_prob:
        topk_weight = topk_weight / topk_weight.sum(dim=-1, keepdim=True).clamp(min=1e-20)

    return topk_idx, topk_weight.to(scores.dtype)
