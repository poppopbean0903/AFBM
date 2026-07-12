# coding=utf-8
"""Signal registry + context. Signals score candidate experts using the TRUE
next-layer router input h_{l+1}^router (computed by Investigation.nextlayer)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import torch

from Investigation.subspace import LayerSubspace

SIGNAL_REGISTRY: Dict[str, Callable] = {}


def register_signal(name: str):
    def deco(fn):
        SIGNAL_REGISTRY[name] = fn
        return fn
    return deco


def list_signals():
    return sorted(SIGNAL_REGISTRY.keys())


@dataclass
class SignalContext:
    h_next: torch.Tensor                 # [T, C, D] true next-layer router input per candidate
    cand_idx: torch.Tensor               # [T, C] candidate expert ids
    subspace_next: Optional[LayerSubspace]
    gate_next_weight: Optional[torch.Tensor]  # [E, D] next-layer gate rows
    subspace_def: str = "router_visible"
    score_type: str = "subspace"

    def zeros(self) -> torch.Tensor:
        return torch.zeros(
            self.h_next.shape[0], self.h_next.shape[1],
            device=self.h_next.device, dtype=torch.float32,
        )


def zscore(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    mu = x.mean(dim=dim, keepdim=True)
    std = x.std(dim=dim, keepdim=True).clamp(min=eps)
    return (x - mu) / std
