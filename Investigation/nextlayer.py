# coding=utf-8
"""Exact next-layer router input via single-query MLA counterfactual.

For a candidate residual stream x_out_l^(e) at layer l, compute the TRUE input that
layer (l+1)'s MoE gate would read:

    h_{l+1}^router = post_attn_ln_{l+1}( x_out + Attn_{l+1}( input_ln_{l+1}(x_out) ) )

Causality makes this exact per token with a single-query recompute: token t only
attends to positions <= t, and only its own key/value change under the intervention,
so context K/V are reused from the baseline (unintervened) routing.
"""
from __future__ import annotations

import math
import sys
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _rotary_fns(attn):
    mod = sys.modules[type(attn).__module__]
    return mod.apply_rotary_pos_emb, attn.rotary_emb


def _mla_qkv(attn, hidden_states: torch.Tensor, position_ids: torch.Tensor):
    """Replicate DeepseekV2Attention q/k/v construction (eager).

    Returns query_states, key_states [B,H,S,q_head_dim], value_states [B,H,S,v_head_dim].
    """
    apply_rotary, rotary_emb = _rotary_fns(attn)
    bsz, q_len, _ = hidden_states.size()
    nope, rope, vdim = attn.qk_nope_head_dim, attn.qk_rope_head_dim, attn.v_head_dim

    if attn.q_lora_rank is None:
        q = attn.q_proj(hidden_states)
    else:
        q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(hidden_states)))
    q = q.view(bsz, q_len, attn.num_heads, attn.q_head_dim).transpose(1, 2)
    q_nope, q_pe = torch.split(q, [nope, rope], dim=-1)

    compressed_kv = attn.kv_a_proj_with_mqa(hidden_states)
    compressed_kv, k_pe = torch.split(compressed_kv, [attn.kv_lora_rank, rope], dim=-1)
    k_pe = k_pe.view(bsz, q_len, 1, rope).transpose(1, 2)
    kv = (
        attn.kv_b_proj(attn.kv_a_layernorm(compressed_kv))
        .view(bsz, q_len, attn.num_heads, nope + vdim)
        .transpose(1, 2)
    )
    k_nope, value_states = torch.split(kv, [nope, vdim], dim=-1)

    kv_seq_len = int(position_ids.max().item()) + 1
    cos, sin = rotary_emb(value_states, seq_len=kv_seq_len)
    q_pe, k_pe = apply_rotary(q_pe, k_pe, cos, sin, position_ids)

    query_states = k_pe.new_empty(bsz, attn.num_heads, q_len, attn.q_head_dim)
    query_states[:, :, :, :nope] = q_nope
    query_states[:, :, :, nope:] = q_pe
    key_states = k_pe.new_empty(bsz, attn.num_heads, q_len, attn.q_head_dim)
    key_states[:, :, :, :nope] = k_nope
    key_states[:, :, :, nope:] = k_pe
    return query_states, key_states, value_states


def _standard_qkv(attn, hidden_states: torch.Tensor, position_ids: torch.Tensor):
    """Replicate LLaMA-style q/k/v construction used by DeepSeek-MoE-16B."""
    apply_rotary, rotary_emb = _rotary_fns(attn)
    bsz, q_len, _ = hidden_states.size()
    head_dim = attn.head_dim

    q = attn.q_proj(hidden_states)
    k = attn.k_proj(hidden_states)
    v = attn.v_proj(hidden_states)
    q = q.view(bsz, q_len, attn.num_heads, head_dim).transpose(1, 2)
    k = k.view(bsz, q_len, attn.num_key_value_heads, head_dim).transpose(1, 2)
    v = v.view(bsz, q_len, attn.num_key_value_heads, head_dim).transpose(1, 2)

    kv_seq_len = int(position_ids.max().item()) + 1
    cos, sin = rotary_emb(v, seq_len=kv_seq_len)
    q, k = apply_rotary(q, k, cos, sin, position_ids)

    mod = sys.modules[type(attn).__module__]
    repeat_kv = getattr(mod, "repeat_kv", None)
    if repeat_kv is None:
        groups = int(getattr(attn, "num_key_value_groups", attn.num_heads // attn.num_key_value_heads))
        if groups > 1:
            k = k[:, :, None, :, :].expand(bsz, attn.num_key_value_heads, groups, q_len, head_dim)
            k = k.reshape(bsz, attn.num_heads, q_len, head_dim)
            v = v[:, :, None, :, :].expand(bsz, attn.num_key_value_heads, groups, q_len, head_dim)
            v = v.reshape(bsz, attn.num_heads, q_len, head_dim)
    else:
        k = repeat_kv(k, attn.num_key_value_groups)
        v = repeat_kv(v, attn.num_key_value_groups)
    return q, k, v


def _qkv(attn, hidden_states: torch.Tensor, position_ids: torch.Tensor):
    if hasattr(attn, "kv_a_proj_with_mqa") and hasattr(attn, "qk_nope_head_dim"):
        return _mla_qkv(attn, hidden_states, position_ids)
    return _standard_qkv(attn, hidden_states, position_ids)


def _softmax_scale(attn) -> float:
    scale = getattr(attn, "softmax_scale", None)
    if scale is not None:
        return float(scale)
    dim = getattr(attn, "q_head_dim", None) or getattr(attn, "head_dim", None)
    if dim is None:
        raise AttributeError("attention module has neither softmax_scale nor q/head dim")
    return float(dim ** -0.5)


class NextLayerScorer:
    """Holds references to layer (l+1) modules and baseline context to score
    candidate residual streams. Build a fresh instance per decoder-layer forward."""

    def __init__(self, next_layer, attention_mask, position_ids):
        self.next_layer = next_layer
        self.attn = next_layer.self_attn
        self.input_ln = next_layer.input_layernorm
        self.post_ln = next_layer.post_attention_layernorm
        self.softmax_scale = _softmax_scale(self.attn)
        self.attention_mask = attention_mask
        self.position_ids = position_ids
        self._ctx_k = None  # [B,H,S,qhd] baseline context keys
        self._ctx_v = None  # [B,H,S,vd]

    def set_baseline_context(self, x_out_base: torch.Tensor):
        """x_out_base [B,S,D] -> cache baseline context K/V (prefill)."""
        hs = self.input_ln(x_out_base)
        _, k, v = _qkv(self.attn, hs, self.position_ids)
        self._ctx_k, self._ctx_v = k.clone(), v.clone()

    @torch.no_grad()
    def next_router_input_prefill(self, x_out_cand: torch.Tensor) -> torch.Tensor:
        """x_out_cand [B,S,D] candidate residual stream -> h_{l+1}^router [B,S,D].

        Exact: context keys/values are baseline except the diagonal (self) position,
        which uses the candidate's own k/v.
        """
        B, S, D = x_out_cand.shape
        hs = self.input_ln(x_out_cand)
        q_c, k_c, v_c = _qkv(self.attn, hs, self.position_ids)
        k_base, v_base = self._ctx_k, self._ctx_v
        H = q_c.shape[1]

        scores = torch.matmul(q_c, k_base.transpose(-1, -2)) * self.softmax_scale  # [B,H,S,S]
        diag = (q_c * k_c).sum(dim=-1) * self.softmax_scale  # [B,H,S]
        ar = torch.arange(S, device=scores.device)
        scores[:, :, ar, ar] = diag
        if self.attention_mask is not None:
            mask = self.attention_mask.to(scores.dtype)
            # decode steps pass a [B,1,1,K] mask (K >> S); do not broadcast onto prefill scores
            if mask.shape[-2:] == scores.shape[-2:]:
                scores = scores + mask
        w = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_c.dtype)  # [B,H,S,S]
        out = torch.matmul(w, v_base)  # [B,H,S,vd]
        diag_w = w[:, :, ar, ar].unsqueeze(-1)  # [B,H,S,1]
        out = out + diag_w * (v_c - v_base)
        out = out.transpose(1, 2).reshape(B, S, H * v_c.shape[-1])
        attn_out = self.attn.o_proj(out)
        x_attn_out = x_out_cand + attn_out
        return self.post_ln(x_attn_out)

    @torch.no_grad()
    def next_router_input_decode(self, x_out_cand: torch.Tensor, ctx_k, ctx_v) -> torch.Tensor:
        """Single-token decode (S==1). ctx_k/ctx_v are cached past K/V [B,H,Lpast,*]."""
        B, S, D = x_out_cand.shape  # S == 1
        hs = self.input_ln(x_out_cand)
        q_c, k_c, v_c = _qkv(self.attn, hs, self.position_ids)
        H = q_c.shape[1]
        s_ctx = torch.matmul(q_c, ctx_k.transpose(-1, -2)) * self.softmax_scale  # [B,H,1,Lpast]
        s_self = (q_c * k_c).sum(dim=-1, keepdim=True) * self.softmax_scale  # [B,H,1,1]
        scores = torch.cat([s_ctx, s_self], dim=-1)  # [B,H,1,Lpast+1]
        w = F.softmax(scores, dim=-1, dtype=torch.float32).to(q_c.dtype)
        w_ctx, w_self = w[..., :-1], w[..., -1:]
        out = torch.matmul(w_ctx, ctx_v) + w_self * v_c  # [B,H,1,vd]
        out = out.transpose(1, 2).reshape(B, S, H * v_c.shape[-1])
        attn_out = self.attn.o_proj(out)
        x_attn_out = x_out_cand + attn_out
        return self.post_ln(x_attn_out)


def get_layer_cache_kv(past_key_value, layer_idx: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Read cached K/V for a given layer from a transformers Cache, if populated."""
    if past_key_value is None:
        return None
    kc = getattr(past_key_value, "key_cache", None)
    vc = getattr(past_key_value, "value_cache", None)
    if kc is not None and vc is not None and layer_idx < len(kc):
        k, v = kc[layer_idx], vc[layer_idx]
        if k is not None and torch.is_tensor(k) and k.numel() > 0:
            return k, v
    if isinstance(past_key_value, (list, tuple)) and layer_idx < len(past_key_value):
        entry = past_key_value[layer_idx]
        if entry is not None and len(entry) >= 2:
            k, v = entry[0], entry[1]
            if k is not None and torch.is_tensor(k) and k.numel() > 0:
                return k, v
    return None
