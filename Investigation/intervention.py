# coding=utf-8
"""Decoder-layer forward patch for inference-time routing intervention.

Patches layer l's DeepseekV2DecoderLayer.forward so candidate experts are scored by
the TRUE next-layer router input h_{l+1}^router (Investigation.nextlayer), then the
top-k experts are re-selected per routing_mode. The last MoE layer (no next MoE)
falls back to baseline routing.
"""
from __future__ import annotations

import types
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn.functional as F

from Investigation.routing_modes import apply_routing_mode
from Investigation.signals.base import SIGNAL_REGISTRY, SignalContext
from Investigation.subspace import SubspaceCache
from Investigation.stats import RoutingStatsCollector
from Investigation.nextlayer import NextLayerScorer, get_layer_cache_kv


ROUTING_MODES = (
    "baseline",
    "base_topm_signal_rerank",
    "base_plus_signal",
)
CANDIDATE_SCOPES = ("top_m", "all_experts")


@dataclass
class RoutingInterventionConfig:
    routing_mode: str = "baseline"
    candidate_scope: str = "top_m"
    signal: str = "subspace_align"
    intervene_layer: int = 8
    top_m: int = 16
    top_k: int = 6
    alpha: float = 0.3
    subspace_def: str = "router_visible"
    score_type: str = "subspace"
    norm_topk_prob: bool = False


@dataclass
class InterventionContext:
    config: RoutingInterventionConfig
    subspaces: SubspaceCache
    stats: Optional[RoutingStatsCollector] = None
    patched_layers: List[int] = field(default_factory=list)
    _next_layer: object = None


def _iter_decoder_layers(model):
    return list(enumerate((model.model.layers if hasattr(model, "model") else model.layers)))


def _is_moe(layer) -> bool:
    mlp = layer.mlp
    return hasattr(mlp, "experts") and hasattr(mlp, "gate")


def batched_expert_forward(h: torch.Tensor, experts, cand_idx: torch.Tensor) -> torch.Tensor:
    """h [T,D], cand_idx [T,C] -> U [T,C,D] (per-candidate expert output)."""
    T, D = h.shape
    C = cand_idx.shape[1]
    U = torch.zeros(T, C, D, device=h.device, dtype=h.dtype)
    for c in range(C):
        eids = cand_idx[:, c]
        for eid in eids.unique().tolist():
            mask = eids == eid
            idx = mask.nonzero(as_tuple=True)[0]
            if idx.numel():
                U[idx, c] = experts[eid](h[idx])
    return U


def weighted_expert_sum(h: torch.Tensor, experts, topk_idx: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
    """Model-independent MoE routed sum for top-k expert choices."""
    U = batched_expert_forward(h, experts, topk_idx)
    return (U * topk_weight.to(device=U.device, dtype=U.dtype).unsqueeze(-1)).sum(dim=1)


def _moe_intervene(layer, ctx, x_attn_out, attention_mask, position_ids, past_key_value, use_cache):
    """Return full MoE module output (routed + shared) [T, D] with intervened routing."""
    cfg = ctx.config
    moe = layer.mlp
    B, S, D = x_attn_out.shape
    h = layer.post_attention_layernorm(x_attn_out)
    h_flat = h.view(-1, D)
    x_attn_flat = x_attn_out.view(-1, D)
    n_exp = len(moe.experts)

    R = moe.gate.weight
    scores = F.linear(h_flat, R, None).softmax(dim=-1)
    norm_tk = bool(getattr(moe.config, "norm_topk_prob", False))

    baseline_idx = torch.topk(scores, k=min(cfg.top_k, n_exp), dim=-1, sorted=False).indices
    baseline_w = scores.gather(1, baseline_idx)
    if norm_tk and baseline_w.shape[1] > 1:
        baseline_w = baseline_w / baseline_w.sum(dim=-1, keepdim=True).clamp(min=1e-20)

    if cfg.candidate_scope == "top_m":
        m = min(cfg.top_m, n_exp)
        cand_idx = torch.topk(scores, k=m, dim=-1, sorted=False).indices
    else:
        cand_idx = torch.arange(n_exp, device=h_flat.device).unsqueeze(0).expand(h_flat.shape[0], -1)

    U = batched_expert_forward(h_flat, moe.experts, cand_idx)  # [T,C,D]
    has_shared = getattr(moe.config, "n_shared_experts", None) is not None
    shared = moe.shared_experts(h_flat) if has_shared else torch.zeros_like(h_flat)

    # baseline residual stream for context K/V at next layer
    y_base = weighted_expert_sum(h_flat, moe.experts, baseline_idx, baseline_w)
    x_out_base = (x_attn_flat + shared + y_base).view(B, S, D)

    next_layer = ctx._next_layer
    scorer = NextLayerScorer(next_layer, attention_mask, position_ids)
    next_idx = layer.self_attn.layer_idx + 1
    cache_kv = get_layer_cache_kv(past_key_value, next_idx) if use_cache else None
    decode = S == 1 and cache_kv is not None
    if not decode:
        scorer.set_baseline_context(x_out_base)

    T, C = cand_idx.shape
    h_next = torch.zeros(T, C, D, device=h_flat.device, dtype=h_flat.dtype)
    for c in range(C):
        xc = (x_attn_flat + shared + U[:, c, :]).view(B, S, D)
        if decode:
            hc = scorer.next_router_input_decode(xc, cache_kv[0], cache_kv[1])
        else:
            hc = scorer.next_router_input_prefill(xc)
        h_next[:, c, :] = hc.view(-1, D)

    sub_next = ctx.subspaces.get_next(layer.self_attn.layer_idx)
    gate_next = next_layer.mlp.gate.weight if _is_moe(next_layer) else None
    sctx = SignalContext(
        h_next=h_next, cand_idx=cand_idx, subspace_next=sub_next, gate_next_weight=gate_next,
        subspace_def=cfg.subspace_def, score_type=cfg.score_type,
    )
    sig_fn = SIGNAL_REGISTRY.get(cfg.signal)
    if sig_fn is None:
        raise KeyError(f"unknown signal: {cfg.signal}")
    signal_scores = sig_fn(sctx)

    topk_idx, topk_weight = apply_routing_mode(
        cfg.routing_mode, scores, cand_idx, signal_scores,
        top_k=cfg.top_k, alpha=cfg.alpha, norm_topk_prob=norm_tk,
    )
    if ctx.stats is not None:
        ctx.stats.record_batch(baseline_idx, topk_idx, signal_scores)

    y = weighted_expert_sum(h_flat, moe.experts, topk_idx, topk_weight)
    return y + shared


def _make_decoder_forward(ctx: InterventionContext):
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        **kwargs,
    ):
        residual = hidden_states
        hs = self.input_layernorm(hidden_states)
        attn_out, self_attn_weights, present = self.self_attn(
            hidden_states=hs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        x_attn_out = residual + attn_out

        B, S, D = x_attn_out.shape
        if position_ids is None:
            position_ids = torch.arange(S, device=x_attn_out.device).unsqueeze(0)
        moe_out = _moe_intervene(
            self, ctx, x_attn_out, attention_mask, position_ids, past_key_value, use_cache
        )
        hidden_states = x_attn_out + moe_out.view(B, S, D)

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present,)
        return outputs

    return forward


def apply_routing_intervention(
    model,
    config: RoutingInterventionConfig,
    stats: Optional[RoutingStatsCollector] = None,
    subspaces: Optional[SubspaceCache] = None,
) -> InterventionContext:
    if subspaces is None:
        subspaces = SubspaceCache().build_from_model(model)
        subspaces.to(next(model.parameters()).device)
    ctx = InterventionContext(config=config, subspaces=subspaces, stats=stats)

    if config.routing_mode == "baseline":
        return ctx

    layers = _iter_decoder_layers(model)
    l = config.intervene_layer
    if l >= len(layers) or not _is_moe(layers[l][1]):
        print(f"[intervention] layer {l} is not a MoE layer; falling back to baseline.")
        return ctx
    if l + 1 >= len(layers) or not _is_moe(layers[l + 1][1]) or subspaces.get_next(l) is None:
        print(f"[intervention] layer {l} has no next MoE layer; falling back to baseline.")
        return ctx

    layer = layers[l][1]
    ctx._next_layer = layers[l + 1][1]
    if not hasattr(layer, "_original_forward"):
        layer._original_forward = layer.forward
    layer.forward = types.MethodType(_make_decoder_forward(ctx), layer)
    ctx.patched_layers.append(l)
    return ctx


def remove_routing_intervention(model):
    for _, layer in _iter_decoder_layers(model):
        if hasattr(layer, "_original_forward"):
            layer.forward = layer._original_forward
            del layer._original_forward
