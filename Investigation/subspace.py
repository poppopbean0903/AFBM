# coding=utf-8
"""Modular expert-subspace definitions + alignment scores for DeepSeek-V2 MoE.

Four row-matrix definitions A_l per MoE layer (default = router_visible):
  - router_visible     : gate.weight rows (geometric limit of what the router reads)
  - activation_centroid: soft-weighted token centroid per expert
  - parameter_flow     : nonlinear activation-weighted W_gate input direction
                         (mean(silu(W_gate h)) @ W_gate, see calibration.py)
  - expert_pca         : per-expert first right singular vector of W_gate (PC)

Each A is orthonormalized (row space -> Q, orthonormal columns). Two scores of a
vector v against a layer subspace:
  raw affinity      s_raw(v) = ||A v||^2 / (||v||^2 + eps)
  orthogonal score  s_sub(v) = ||Q^T v||^2 / (||v||^2 + eps)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

SUBSPACE_DEFS = ("router_visible", "activation_centroid", "parameter_flow", "expert_pca")
DEFAULT_SUBSPACE_DEF = "router_visible"
SCORE_TYPES = ("raw", "subspace")
DEF_TAG = {
    "router_visible": "rv",
    "activation_centroid": "ac",
    "parameter_flow": "pf",
    "expert_pca": "pc",
}
TAG_DEF = {v: k for k, v in DEF_TAG.items()}


def expert_pca_rows(moe, eps: float = 1e-8) -> torch.Tensor:
    """Per-expert first right singular vector of gate_proj.weight -> [E, D]."""
    rows = []
    for e in range(len(moe.experts)):
        Wg = moe.experts[e].gate_proj.weight.detach().float()  # [I, D]
        # W = U Σ V^T  =>  first right singular vector is Vh[0]
        _, _, vh = torch.linalg.svd(Wg, full_matrices=False)
        row = vh[0]
        rows.append(row / row.norm().clamp(min=eps))
    return torch.stack(rows, dim=0)


def orthonormal_basis(R: torch.Tensor, rank_tol: float = 1e-5) -> torch.Tensor:
    """Orthonormal columns spanning the row space of R [k, D] -> Q [D, r]."""
    Rf = R.float()
    if Rf.numel() == 0 or Rf.shape[0] == 0:
        D = Rf.shape[1] if Rf.dim() == 2 else 0
        return torch.zeros(D, 0, device=Rf.device, dtype=torch.float32)
    _, s, vh = torch.linalg.svd(Rf, full_matrices=False)
    rank = int((s > rank_tol * s.max().clamp(min=1e-12)).sum().item()) if s.numel() else 0
    rank = max(rank, 1)
    return vh[:rank].T.contiguous()  # [D, rank]


def raw_affinity_score(v: torch.Tensor, A: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """v [..., D], A [k, D] -> [...]  ||A v||^2 / (||v||^2 + eps)."""
    vf = v.float()
    av = torch.matmul(vf, A.float().T)
    num = (av * av).sum(dim=-1)
    den = (vf * vf).sum(dim=-1).clamp(min=eps)
    return num / den


def subspace_score(v: torch.Tensor, Q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """v [..., D], Q [D, r] orthonormal -> [...]  ||Q^T v||^2 / (||v||^2 + eps)."""
    vf = v.float()
    if Q.numel() == 0:
        return torch.zeros(vf.shape[:-1], device=vf.device, dtype=torch.float32)
    qv = torch.matmul(vf, Q.float())
    num = (qv * qv).sum(dim=-1)
    den = (vf * vf).sum(dim=-1).clamp(min=eps)
    return num / den


@dataclass
class LayerSubspace:
    layer_idx: int
    A: Dict[str, torch.Tensor] = field(default_factory=dict)  # def -> [k, D]
    Q: Dict[str, torch.Tensor] = field(default_factory=dict)  # def -> [D, r]
    has_next: bool = True

    def score(self, v: torch.Tensor, subspace_def: str, score_type: str) -> torch.Tensor:
        if score_type == "raw":
            return raw_affinity_score(v, self.A[subspace_def])
        return subspace_score(v, self.Q[subspace_def])

    def to(self, device) -> "LayerSubspace":
        self.A = {k: t.to(device) for k, t in self.A.items()}
        self.Q = {k: t.to(device) for k, t in self.Q.items()}
        return self


def _build_layer(layer_idx: int, rows_by_def: Dict[str, torch.Tensor]) -> LayerSubspace:
    A, Q = {}, {}
    for name, R in rows_by_def.items():
        A[name] = R.float()
        Q[name] = orthonormal_basis(R)
    return LayerSubspace(layer_idx=layer_idx, A=A, Q=Q)


class SubspaceCache:
    """Per-layer subspaces for all MoE layers.

    router_visible / expert_pca are built from weights; activation_centroid /
    parameter_flow require a calibration dict (expert_pca may be cached there too).
    """

    def __init__(self, device: Optional[torch.device] = None):
        self.device = device
        self._layers: Dict[int, LayerSubspace] = {}

    def build_from_model(self, model, calib: Optional[dict] = None) -> "SubspaceCache":
        for layer_idx, moe in _iter_moe_layers(model):
            rows = {"router_visible": moe.gate.weight.detach().float()}
            if calib is not None and layer_idx in calib and "expert_pca" in calib[layer_idx]:
                rows["expert_pca"] = calib[layer_idx]["expert_pca"].float()
            else:
                rows["expert_pca"] = expert_pca_rows(moe)
            if calib is not None and layer_idx in calib:
                c = calib[layer_idx]
                if "activation_centroid" in c:
                    rows["activation_centroid"] = c["activation_centroid"].float()
                if "parameter_flow" in c:
                    rows["parameter_flow"] = c["parameter_flow"].float()
            self._layers[layer_idx] = _build_layer(layer_idx, rows)
        # mark last MoE layer (no next)
        idxs = sorted(self._layers.keys())
        for i in idxs:
            self._layers[i].has_next = (i + 1) in self._layers
        if self.device is not None:
            self.to(self.device)
        return self

    def to(self, device) -> "SubspaceCache":
        self.device = device
        for k in self._layers:
            self._layers[k] = self._layers[k].to(device)
        return self

    def get(self, layer_idx: int) -> LayerSubspace:
        return self._layers[layer_idx]

    def get_next(self, layer_idx: int) -> Optional[LayerSubspace]:
        return self._layers.get(layer_idx + 1)

    def available_defs(self, layer_idx: int) -> List[str]:
        return list(self._layers[layer_idx].A.keys())

    @property
    def moe_layer_indices(self) -> List[int]:
        return sorted(self._layers.keys())


def _iter_moe_layers(model):
    layers = model.model.layers if hasattr(model, "model") else model.layers
    out = []
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        if hasattr(mlp, "experts") and hasattr(mlp, "gate"):
            out.append((i, mlp))
    return out
