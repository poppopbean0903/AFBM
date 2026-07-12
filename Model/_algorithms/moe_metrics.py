# coding=utf-8
"""MoE load-balance / routing metrics + TensorBoard logger.

Formulas (paper / LPR-aligned):
  MaxVio_global = (max_i Load_i - mean(Load)) / mean(Load)
  RoutingVariance = mean_j (mean_i g_j(x_i) - 1/N_E)^2
  Silhouette / ExpertOverlap: see MetricsCalculator
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from sklearn.metrics import silhouette_score

    _SKLEARN = True
except Exception:
    _SKLEARN = False

try:
    from scipy.spatial.distance import cdist

    _SCIPY = True
except Exception:
    _SCIPY = False

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:
    SummaryWriter = None  # type: ignore


def unwrap_model(model):
    m = model
    if hasattr(m, "module"):
        m = m.module
    if hasattr(m, "base_model") and hasattr(m.base_model, "model"):
        m = m.base_model.model
    elif hasattr(m, "model") and hasattr(m.model, "model"):
        # PeftModel -> ... -> ForCausalLM
        inner = m.model
        if hasattr(inner, "model"):
            m = inner
    return m


def iter_moe_layers(model) -> List[Tuple[int, Any]]:
    core = unwrap_model(model)
    layers = None
    if hasattr(core, "model") and hasattr(core.model, "layers"):
        layers = core.model.layers
    elif hasattr(core, "layers"):
        layers = core.layers
    if layers is None:
        return []
    out = []
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        if mlp is None:
            continue
        if hasattr(mlp, "experts") and hasattr(mlp, "gate"):
            out.append((i, mlp))
    return out


def compute_maxvio_global(load_vector) -> float:
    """MaxVio_global = (max Load_i - mean) / mean."""
    if isinstance(load_vector, torch.Tensor):
        load_vector = load_vector.detach().float().cpu().numpy()
    load_vector = np.asarray(load_vector, dtype=np.float64).reshape(-1)
    mean = float(load_vector.mean()) if load_vector.size else 0.0
    if mean <= 0:
        return 0.0
    return float((load_vector.max() - mean) / mean)


def compute_routing_variance(routing_probs) -> float:
    """RoutingVariance = mean_j (mean_i g_j(x_i) - 1/N_E)^2."""
    if isinstance(routing_probs, torch.Tensor):
        routing_probs = routing_probs.detach().float().cpu().numpy()
    routing_probs = np.asarray(routing_probs, dtype=np.float64)
    if routing_probs.ndim != 2 or routing_probs.size == 0:
        return 0.0
    n_e = routing_probs.shape[1]
    mean_probs = routing_probs.mean(axis=0)
    ideal = 1.0 / n_e
    return float(np.mean((mean_probs - ideal) ** 2))


def compute_imbalance_from_load(load_vector) -> Dict[str, float]:
    if isinstance(load_vector, torch.Tensor):
        load = load_vector.detach().float().cpu()
    else:
        load = torch.tensor(load_vector, dtype=torch.float32)
    n = load.numel()
    if n < 2 or float(load.sum()) <= 0:
        return {"cv": 0.0, "min_max_ratio": 0.0, "gini": 0.0}
    mean = load.mean()
    std = load.std()
    cv = float(std / mean.clamp(min=1e-8))
    min_max = float(load.min() / load.max().clamp(min=1e-8))
    sorted_load = torch.sort(load).values
    index = torch.arange(1, n + 1, dtype=torch.float32)
    gini = float(torch.sum((2 * index - n - 1) * sorted_load) / (n * sorted_load.sum().clamp(min=1e-8)))
    return {"cv": cv, "min_max_ratio": min_max, "gini": gini}


def compute_routing_entropy(routing_probs) -> float:
    if isinstance(routing_probs, torch.Tensor):
        p = routing_probs.detach().float()
    else:
        p = torch.tensor(routing_probs, dtype=torch.float32)
    if p.ndim != 2 or p.numel() == 0:
        return 0.0
    ent = -(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum(dim=-1)
    return float(ent.mean().item())


class LoadBalancer:
    """Accumulate hard/soft expert loads across steps (LPR-style)."""

    def __init__(self, num_experts: int, top_k: int = 6, device: str = "cpu"):
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.device = device
        self.hard_load = torch.zeros(self.num_experts, device=device)
        self.soft_load = torch.zeros(self.num_experts, device=device)
        self.count = 0

    def reset(self):
        self.hard_load.zero_()
        self.soft_load.zero_()
        self.count = 0

    @torch.no_grad()
    def update(self, scores: torch.Tensor, topk_idx: torch.Tensor):
        """scores: [T, E] soft probs; topk_idx: [T, K]."""
        scores = scores.detach().float()
        topk_idx = topk_idx.detach().long().view(-1)
        hard = torch.bincount(topk_idx, minlength=self.num_experts).float().to(self.hard_load.device)
        soft = scores.sum(dim=0).float().to(self.soft_load.device)
        if soft.numel() != self.num_experts:
            return
        self.hard_load += hard
        self.soft_load += soft
        self.count += 1

    def light_metrics(self) -> Dict[str, float]:
        hard = self.hard_load
        soft = self.soft_load
        hard_n = hard / hard.sum().clamp(min=1e-6)
        soft_n = soft / soft.sum().clamp(min=1e-6)
        hard_imb = compute_imbalance_from_load(hard_n)
        soft_imb = compute_imbalance_from_load(soft_n)
        util = float((hard > 0).float().mean().item())
        dead = int((hard == 0).sum().item())
        return {
            "maxvio_global": compute_maxvio_global(hard),
            "hard_gini": hard_imb["gini"],
            "hard_cv": hard_imb["cv"],
            "hard_min_max_ratio": hard_imb["min_max_ratio"],
            "soft_gini": soft_imb["gini"],
            "soft_cv": soft_imb["cv"],
            "utilization": util,
            "dead_experts": float(dead),
            "routing_variance": compute_routing_variance(soft_n.unsqueeze(0)),
        }


class MetricsCalculator:
    def __init__(self, k_param: int = 10):
        self.k_param = int(k_param)

    def compute_silhouette(self, embeddings, expert_labels) -> float:
        if not _SKLEARN:
            return float("nan")
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.detach().float().cpu().numpy()
        if isinstance(expert_labels, torch.Tensor):
            expert_labels = expert_labels.detach().cpu().numpy()
        embeddings = np.asarray(embeddings)
        expert_labels = np.asarray(expert_labels).reshape(-1)
        mask = expert_labels >= 0
        if mask.sum() < 2:
            return 0.0
        embeddings = embeddings[mask]
        expert_labels = expert_labels[mask]
        if len(np.unique(expert_labels)) < 2:
            return 0.0
        if len(embeddings) > 10000:
            idx = np.random.choice(len(embeddings), 10000, replace=False)
            embeddings = embeddings[idx]
            expert_labels = expert_labels[idx]
        try:
            return float(silhouette_score(embeddings, expert_labels, metric="euclidean"))
        except Exception:
            return float("nan")

    def compute_expert_overlap(self, embeddings, expert_labels) -> float:
        """S_overlap: fraction of kNN with different expert label (lower = better separation)."""
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.detach().float().cpu().numpy()
        if isinstance(expert_labels, torch.Tensor):
            expert_labels = expert_labels.detach().cpu().numpy()
        embeddings = np.asarray(embeddings, dtype=np.float64)
        expert_labels = np.asarray(expert_labels).reshape(-1)
        n = len(embeddings)
        if n < 2:
            return 0.0
        k_prime = min(self.k_param, n - 1)
        if k_prime <= 0:
            return 0.0
        # subsample for memory
        if n > 4000:
            idx = np.random.choice(n, 4000, replace=False)
            embeddings = embeddings[idx]
            expert_labels = expert_labels[idx]
            n = len(embeddings)
            k_prime = min(self.k_param, n - 1)

        if _SCIPY:
            distances = cdist(embeddings, embeddings, metric="euclidean")
        else:
            # chunked numpy
            distances = np.zeros((n, n), dtype=np.float64)
            bs = 512
            for i in range(0, n, bs):
                a = embeddings[i : i + bs]
                distances[i : i + bs] = np.linalg.norm(a[:, None, :] - embeddings[None, :, :], axis=-1)

        overlap_scores = []
        for i in range(n):
            dists = distances[i].copy()
            dists[i] = np.inf
            nearest = np.argpartition(dists, k_prime)[:k_prime]
            o_i = float(np.mean(expert_labels[nearest] != expert_labels[i]))
            overlap_scores.append(o_i)
        return float(np.mean(overlap_scores))


def _scores_from_gate(gate, hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
    """Recompute soft routing probs from gate weights when possible."""
    weight = getattr(gate, "weight", None)
    if weight is None and hasattr(gate, "router_proj"):
        weight = gate.router_proj.weight
    if weight is None:
        return None
    h = hidden_states
    if h.dim() == 3:
        h = h.reshape(-1, h.size(-1))
    logits = F.linear(h.float(), weight.float(), None)
    return torch.softmax(logits, dim=-1)


def install_router_stats_hooks(model) -> List[Any]:
    """Wrap each MoE gate.forward to cache scores/topk/hidden on the mlp module."""
    handles = []

    for layer_idx, moe in iter_moe_layers(model):
        gate = moe.gate
        if getattr(gate, "_afbm_stats_wrapped", False):
            continue
        orig_forward = gate.forward

        def _make_wrapped(orig, moe_ref, lidx):
            def wrapped(hidden_states, *args, **kwargs):
                out = orig(hidden_states, *args, **kwargs)
                try:
                    topk_idx = out[0] if isinstance(out, (tuple, list)) else None
                    scores = _scores_from_gate(moe_ref.gate, hidden_states)
                    if topk_idx is not None and scores is not None:
                        with torch.no_grad():
                            moe_ref._last_router_stats = {
                                "layer_idx": lidx,
                                "scores": scores.detach(),
                                "topk_idx": topk_idx.detach(),
                                "hidden": hidden_states.detach(),
                            }
                except Exception:
                    pass
                return out

            return wrapped

        gate.forward = _make_wrapped(orig_forward, moe, layer_idx)
        gate._afbm_stats_wrapped = True
        gate._afbm_orig_forward = orig_forward
        handles.append(gate)
    return handles


def collect_router_stats(model) -> Dict[int, Dict[str, torch.Tensor]]:
    stats = {}
    for layer_idx, moe in iter_moe_layers(model):
        s = getattr(moe, "_last_router_stats", None)
        if s is not None:
            stats[layer_idx] = s
    return stats


def mean_dict(dicts: Sequence[Dict[str, float]], keys: Sequence[str]) -> Dict[str, float]:
    out = {}
    for k in keys:
        vals = [d[k] for d in dicts if k in d and d[k] is not None and not (isinstance(d[k], float) and math.isnan(d[k]))]
        out[k] = float(np.mean(vals)) if vals else float("nan")
    return out


LIGHT_KEYS = [
    "maxvio_global",
    "routing_variance",
    "hard_gini",
    "hard_cv",
    "hard_min_max_ratio",
    "soft_gini",
    "soft_cv",
    "utilization",
    "dead_experts",
    "routing_entropy",
]


class MoEMetricsLogger:
    def __init__(
        self,
        logging_dir: str,
        num_experts: int,
        top_k: int,
        moe_metrics_steps: int = 50,
        k_param: int = 10,
        enabled: bool = True,
    ):
        self.logging_dir = logging_dir
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.moe_metrics_steps = max(1, int(moe_metrics_steps))
        self.enabled = enabled and (int(os.environ.get("RANK", "0")) == 0)
        self.calc = MetricsCalculator(k_param=k_param)
        self.balancers: Dict[int, LoadBalancer] = {}
        self.writer = None
        if self.enabled and SummaryWriter is not None:
            os.makedirs(logging_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=logging_dir)

    def _balancer(self, layer_idx: int) -> LoadBalancer:
        if layer_idx not in self.balancers:
            self.balancers[layer_idx] = LoadBalancer(self.num_experts, self.top_k)
        return self.balancers[layer_idx]

    def close(self):
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()

    @torch.no_grad()
    def update_from_model(self, model):
        if not self.enabled:
            return
        for layer_idx, st in collect_router_stats(model).items():
            scores = st["scores"]
            topk_idx = st["topk_idx"]
            self._balancer(layer_idx).update(scores, topk_idx)

    def log_losses(self, step: int, losses: Dict[str, float]):
        if not self.enabled or self.writer is None:
            return
        for k, v in losses.items():
            if v is None:
                continue
            self.writer.add_scalar(f"train/{k}", float(v), step)

    @torch.no_grad()
    def maybe_log_light(self, step: int, model=None):
        if not self.enabled:
            return
        if step % self.moe_metrics_steps != 0:
            return
        if model is not None:
            self.update_from_model(model)
        for layer_idx, bal in self.balancers.items():
            m = bal.light_metrics()
            # per-step entropy from last batch if available
            if model is not None:
                st = collect_router_stats(model).get(layer_idx)
                if st is not None:
                    m["routing_entropy"] = compute_routing_entropy(st["scores"])
            if self.writer is not None:
                for k, v in m.items():
                    self.writer.add_scalar(f"moe/L{layer_idx}/{k}", float(v), step)
            # reset window so light metrics reflect recent window
            bal.reset()

    @torch.no_grad()
    def compute_full(
        self,
        model,
        dataloader,
        max_samples: int = 1024,
        device=None,
    ) -> Dict[str, Any]:
        """Full light+heavy metrics over a dataloader (end-of-train / offline)."""
        model_was_training = model.training
        model.eval()
        install_router_stats_hooks(model)

        balancers: Dict[int, LoadBalancer] = {}
        emb_by_layer: Dict[int, List[torch.Tensor]] = defaultdict(list)
        lab_by_layer: Dict[int, List[torch.Tensor]] = defaultdict(list)
        prob_by_layer: Dict[int, List[torch.Tensor]] = defaultdict(list)
        n_seen = 0

        for batch in dataloader:
            if n_seen >= max_samples:
                break
            if device is not None:
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            # drop labels size mismatch issues
            inputs = {k: v for k, v in batch.items() if k in ("input_ids", "attention_mask")}
            bs = inputs["input_ids"].size(0)
            with torch.no_grad():
                _ = model(**inputs)
            for layer_idx, st in collect_router_stats(model).items():
                if layer_idx not in balancers:
                    balancers[layer_idx] = LoadBalancer(self.num_experts, self.top_k)
                scores = st["scores"]
                topk_idx = st["topk_idx"]
                balancers[layer_idx].update(scores, topk_idx)
                # top-1 label + embedding (token-level)
                top1 = topk_idx[:, 0] if topk_idx.dim() == 2 else topk_idx.view(-1)
                hidden = st["hidden"]
                if hidden.dim() == 3:
                    hidden = hidden.reshape(-1, hidden.size(-1))
                # subsample tokens per batch for heavy metrics
                t = hidden.size(0)
                take = min(t, max(64, max_samples // max(1, bs)))
                idx = torch.randperm(t, device=hidden.device)[:take]
                emb_by_layer[layer_idx].append(hidden[idx].float().cpu())
                lab_by_layer[layer_idx].append(top1[idx].cpu())
                prob_by_layer[layer_idx].append(scores[idx].float().cpu())
            n_seen += bs

        per_layer = {}
        for layer_idx, bal in balancers.items():
            m = bal.light_metrics()
            if layer_idx in prob_by_layer and prob_by_layer[layer_idx]:
                probs = torch.cat(prob_by_layer[layer_idx], dim=0)
                m["routing_variance"] = compute_routing_variance(probs.numpy())
                m["routing_entropy"] = compute_routing_entropy(probs)
            if layer_idx in emb_by_layer and emb_by_layer[layer_idx]:
                emb = torch.cat(emb_by_layer[layer_idx], dim=0).numpy()
                lab = torch.cat(lab_by_layer[layer_idx], dim=0).numpy()
                m["silhouette"] = self.calc.compute_silhouette(emb, lab)
                m["expert_overlap"] = self.calc.compute_expert_overlap(emb, lab)
            else:
                m["silhouette"] = float("nan")
                m["expert_overlap"] = float("nan")
            per_layer[str(layer_idx)] = m

        agg_keys = LIGHT_KEYS + ["silhouette", "expert_overlap"]
        layer_dicts = list(per_layer.values())
        aggregate = mean_dict(layer_dicts, agg_keys) if layer_dicts else {k: float("nan") for k in agg_keys}
        aggregate["n_samples"] = float(n_seen)

        if model_was_training:
            model.train()

        return {"aggregate": aggregate, "per_layer": per_layer, "n_samples": n_seen}

    def write_full_to_tb(self, result: Dict[str, Any], step: int):
        if not self.enabled or self.writer is None:
            return
        agg = result.get("aggregate", {})
        for k, v in agg.items():
            if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                self.writer.add_scalar(f"moe_final/{k}", float(v), step)
        self.writer.flush()


def save_metrics_json(path: str, payload: Dict[str, Any]):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def unit_check_maxvio():
    """Sanity: load [10, 0, 0] -> maxvio = (10-10/3)/(10/3) = 2."""
    v = compute_maxvio_global([10.0, 0.0, 0.0])
    expected = (10.0 - 10.0 / 3.0) / (10.0 / 3.0)
    assert abs(v - expected) < 1e-5, (v, expected)


def unit_check_routing_var():
    # uniform -> 0
    p = np.ones((4, 3), dtype=np.float64) / 3.0
    assert compute_routing_variance(p) < 1e-10
    # one-hot collapse
    p2 = np.zeros((4, 3), dtype=np.float64)
    p2[:, 0] = 1.0
    v = compute_routing_variance(p2)
    # mean probs = [1,0,0], ideal=1/3, var = mean((1-1/3)^2 + 2*(0-1/3)^2) = (4/9+1/9+1/9)/1? mean of 3 terms
    expected = np.mean([(1 - 1 / 3) ** 2, (0 - 1 / 3) ** 2, (0 - 1 / 3) ** 2])
    assert abs(v - expected) < 1e-8, (v, expected)


if __name__ == "__main__":
    unit_check_maxvio()
    unit_check_routing_var()
    print("moe_metrics unit checks ok")
