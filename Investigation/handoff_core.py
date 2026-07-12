# coding=utf-8
"""Core utilities for causal validation of next-layer router control signals."""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
import torch.nn.functional as F

from Investigation.subspace import orthonormal_basis


INTERVENTIONS = (
    "baseline_topk",
    "remove_top1",
    "remove_topk",
    "expand_top3k",
    "expand_top5k",
    "add_bottom1",
    "add_bottomk",
    "replace_top1_bottom1",
    "replace_topk_bottomk",
    "replace_random",
)
SKIP_INTERVENTION = "skip_current_moe"
WEIGHT_POLICIES = ("native_mass", "renormalized")
EPS = 1e-8


@dataclass(frozen=True)
class InterventionInputs:
    original_experts: List[int]
    ranked_experts: List[int]
    bottom_experts: List[int]
    router_scores: torch.Tensor
    original_weights: torch.Tensor
    top_k: int
    seed: int
    router_logits: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class InterventionSpec:
    name: str
    experts: List[int]


def _unique_keep_order(items: Iterable[int]) -> List[int]:
    out: List[int] = []
    seen = set()
    for item in items:
        item = int(item)
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _top_original(inputs: InterventionInputs) -> List[int]:
    original = set(inputs.original_experts)
    return [e for e in inputs.ranked_experts if e in original]


def _bottom_not_in(inputs: InterventionInputs, excluded: Iterable[int], n: int) -> List[int]:
    ex = set(int(e) for e in excluded)
    return [e for e in inputs.bottom_experts if e not in ex][: max(0, int(n))]


def build_intervention(name: str, inputs: InterventionInputs) -> InterventionSpec:
    """Return the intervened expert id set for one token at one layer."""
    if name not in INTERVENTIONS:
        raise ValueError(f"unknown intervention: {name}")
    original = list(inputs.original_experts)
    top_original = _top_original(inputs)
    top1 = top_original[:1]
    k = int(inputs.top_k)

    if name == "baseline_topk":
        experts = original
    elif name == "remove_top1":
        experts = [e for e in original if e not in set(top1)]
    elif name == "remove_topk":
        experts = []
    elif name == "expand_top3k":
        experts = inputs.ranked_experts[: min(len(inputs.ranked_experts), 3 * k)]
    elif name == "expand_top5k":
        experts = inputs.ranked_experts[: min(len(inputs.ranked_experts), 5 * k)]
    elif name == "add_bottom1":
        experts = original + _bottom_not_in(inputs, original, 1)
    elif name == "add_bottomk":
        experts = original + _bottom_not_in(inputs, original, k)
    elif name == "replace_top1_bottom1":
        bottom = _bottom_not_in(inputs, original, 1)
        experts = [e for e in original if e not in set(top1)] + bottom
    elif name == "replace_topk_bottomk":
        experts = _bottom_not_in(inputs, [], k)
    else:
        available = [e for e in inputs.ranked_experts if e not in set(original)]
        if len(available) < k:
            available = list(inputs.ranked_experts)
        g = torch.Generator(device="cpu").manual_seed(int(inputs.seed))
        perm = torch.randperm(len(available), generator=g).tolist()
        experts = [available[i] for i in perm[:k]]
    return InterventionSpec(name=name, experts=_unique_keep_order(experts))


def prepare_weights(
    experts: List[int],
    inputs: InterventionInputs,
    weight_policy: str,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """Build expert aggregation weights for an intervened expert set.

    native_mass preserves each expert's own routed contribution. Original top-k
    experts keep the exact baseline gate weights; newly introduced experts use
    their full-router softmax score times the model routed scaling factor.
    """
    if weight_policy not in WEIGHT_POLICIES:
        raise ValueError(f"unknown weight_policy: {weight_policy}")
    if not experts:
        return inputs.original_weights.new_zeros((0,))

    device = inputs.original_weights.device
    experts_t = torch.tensor(experts, device=device, dtype=torch.long)
    scores = inputs.router_scores.to(device=device, dtype=torch.float32)
    scale = float(routed_scaling_factor)

    if weight_policy == "renormalized":
        logits = inputs.router_logits
        if logits is None:
            logits = torch.log(scores.clamp(min=EPS))
        logits = logits.to(device=device, dtype=torch.float32)
        return (torch.softmax(logits[experts_t], dim=0) * scale).to(inputs.original_weights.dtype)

    orig_map = {
        int(e): inputs.original_weights[i].detach()
        for i, e in enumerate(inputs.original_experts)
    }
    weights = []
    for e in experts:
        if int(e) in orig_map:
            weights.append(orig_map[int(e)].to(device))
        else:
            weights.append((scores[int(e)] * scale).to(device=device, dtype=inputs.original_weights.dtype))
    return torch.stack(weights).to(inputs.original_weights.dtype)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    den = af.norm() * bf.norm()
    if den <= EPS:
        return float("nan")
    return float(torch.dot(af, bf).item() / den.item())


def _jaccard_topk(a: torch.Tensor, b: torch.Tensor, k: int) -> float:
    kk = max(1, min(int(k), a.numel(), b.numel()))
    sa = set(torch.topk(a.float(), k=kk).indices.detach().cpu().tolist())
    sb = set(torch.topk(b.float(), k=kk).indices.detach().cpu().tolist())
    union = len(sa | sb)
    return float(len(sa & sb) / union) if union else 1.0


def compute_control_metrics(
    x_i: torch.Tensor,
    x_star: torch.Tensor,
    x_zero: torch.Tensor,
    router_weight: torch.Tensor,
    top_k: int,
    eps: float = EPS,
) -> Dict[str, Any]:
    """Project router inputs into router-visible row space and compute metrics."""
    W = router_weight.detach().float()
    Q = orthonormal_basis(W).to(x_i.device)
    xi = x_i.detach().float().reshape(-1)
    xs = x_star.detach().float().reshape(-1)
    xz = x_zero.detach().float().reshape(-1)

    def project(x: torch.Tensor) -> torch.Tensor:
        if Q.numel() == 0:
            return torch.zeros_like(x)
        return Q @ (Q.T @ x)

    ci = project(xi)
    cs = project(xs)
    cz = project(xz)
    zi = W.to(x_i.device) @ xi
    zs = W.to(x_i.device) @ xs
    pi = torch.softmax(zi, dim=-1)
    ps = torch.softmax(zs, dim=-1)
    cs_norm = cs.norm().item()

    if zi.numel() >= 2:
        top2 = torch.topk(zi, k=2).values
        margin = float((top2[0] - top2[1]).item())
    else:
        margin = float("nan")

    out: Dict[str, Any] = {
        "c_i": ci.detach().cpu(),
        "c_star": cs.detach().cpu(),
        "c_zero": cz.detach().cpu(),
        "z_i": zi.detach().cpu(),
        "z_star": zs.detach().cpu(),
        "control_norm_ratio": float(ci.norm().item() / (cs_norm + eps)),
        "control_relative_distance": float((ci - cs).norm().item() / (cs_norm + eps)),
        "state_alignment": _cosine(ci, cs),
        "handoff_alignment": _cosine(ci - cz, cs - cz),
        "router_logit_distance": float((zi - zs).norm().item()),
        "router_probability_KL": float((ps * (ps.clamp(min=eps).log() - pi.clamp(min=eps).log())).sum().item()),
        "next_layer_topk_overlap": _jaccard_topk(zi, zs, top_k),
        "next_layer_router_entropy": float(-(pi * pi.clamp(min=eps).log()).sum().item()),
        "next_layer_logit_margin": margin,
    }
    return out


RESULT_COLUMNS = [
    "model", "sample_id", "pos", "token_id", "layer", "next_moe_layer",
    "intervention", "weight_policy", "original_experts", "new_experts",
    "original_weights", "new_weights", "control_norm_ratio",
    "control_relative_distance", "state_alignment", "handoff_alignment",
    "router_logit_distance", "router_probability_KL", "next_layer_topk_overlap",
    "next_layer_router_entropy", "next_layer_logit_margin", "L_star", "L_i",
    "delta_token_loss", "runtime_sec",
]


def json_dumps_list(values: Iterable[Any]) -> str:
    out = []
    for value in values:
        if torch.is_tensor(value):
            value = value.item()
        if isinstance(value, (int, float, str, bool)) or value is None:
            out.append(value)
        else:
            out.append(float(value))
    return json.dumps(out)


class ShardedInterventionWriter:
    """Write rows into intervention/weight_policy subdirectories."""

    def __init__(self, run_dir: str | os.PathLike[str], shard_size: int = 20000):
        self.run_dir = Path(run_dir)
        self.shard_size = int(shard_size)
        self._buffers: Dict[tuple[str, str], List[dict]] = {}
        self._shard_ids: Dict[tuple[str, str], int] = {}
        self._format = "parquet"
        self.run_dir.mkdir(parents=True, exist_ok=True)

    def add(self, row: dict) -> None:
        key = (str(row["intervention"]), str(row["weight_policy"]))
        buf = self._buffers.setdefault(key, [])
        buf.append(row)
        if len(buf) >= self.shard_size:
            self.flush(key)

    def _dir_for(self, key: tuple[str, str]) -> Path:
        return self.run_dir / "interventions" / key[0] / key[1]

    def flush(self, key: tuple[str, str]) -> Optional[Path]:
        buf = self._buffers.get(key) or []
        if not buf:
            return None
        import pandas as pd

        out_dir = self._dir_for(key)
        out_dir.mkdir(parents=True, exist_ok=True)
        shard_id = self._shard_ids.get(key, 0)
        df = pd.DataFrame(buf)
        parquet_path = out_dir / f"shard_{shard_id:04d}.parquet"
        path: Path
        try:
            df.to_parquet(parquet_path, index=False)
            path = parquet_path
        except Exception:
            path = out_dir / f"shard_{shard_id:04d}.csv"
            df.to_csv(path, index=False)
            self._format = "csv"
        self._shard_ids[key] = shard_id + 1
        self._buffers[key] = []
        return path

    def flush_all(self) -> None:
        for key in list(self._buffers.keys()):
            self.flush(key)


def write_csv(path: str | os.PathLike[str], rows: List[dict], columns: Optional[List[str]] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean_sem(values: Iterable[float]) -> tuple[float, float, int]:
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return xs[0], float("nan"), 1
    t = torch.tensor(xs, dtype=torch.float64)
    return float(t.mean().item()), float(t.std(unbiased=True).item() / math.sqrt(n)), n
