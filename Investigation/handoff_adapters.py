# coding=utf-8
"""Model adapters for token-local MoE hand-off interventions."""
from __future__ import annotations

import contextlib
import types
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional

import torch
import torch.nn.functional as F


def _model_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise TypeError("could not locate decoder layers at model.model.layers or model.layers")


def is_moe_layer(layer) -> bool:
    mlp = getattr(layer, "mlp", None)
    return mlp is not None and hasattr(mlp, "experts") and hasattr(mlp, "gate")


@dataclass
class RouterState:
    logits: torch.Tensor
    scores: torch.Tensor
    topk_idx: torch.Tensor
    topk_weight: torch.Tensor
    ranked_experts: List[int]
    bottom_experts: List[int]


class MoEHandoffAdapter:
    """Adapter for DeepSeek/LLaMA-like decoder layers with `layer.mlp.gate`.

    The adapter intentionally checks structure at runtime instead of importing a
    concrete model class. The forward patch currently supports decoder layers
    with `input_layernorm`, `self_attn`, `post_attention_layernorm`, and `mlp`.
    """

    def __init__(self, model):
        self.model = model
        self.layers = list(_model_layers(model))
        self.moe_layers = [i for i, layer in enumerate(self.layers) if is_moe_layer(layer)]
        if not self.moe_layers:
            raise ValueError("no MoE layers found: expected layer.mlp.experts and layer.mlp.gate")

    def next_moe_layer(self, layer_idx: int) -> Optional[int]:
        for idx in self.moe_layers:
            if idx > layer_idx:
                return idx
        return None

    def moe(self, layer_idx: int):
        return self.layers[layer_idx].mlp

    def router_weight(self, layer_idx: int) -> torch.Tensor:
        return self.moe(layer_idx).gate.weight

    def routed_scaling_factor(self, layer_idx: int) -> float:
        gate = self.moe(layer_idx).gate
        return float(getattr(gate, "routed_scaling_factor", 1.0))

    def router_logits(self, layer_idx: int, h_flat: torch.Tensor) -> torch.Tensor:
        W = self.router_weight(layer_idx).to(h_flat.device)
        return F.linear(h_flat.float(), W.float(), None)

    def router_state(self, layer_idx: int, h: torch.Tensor) -> RouterState:
        """Return router state for h shaped [D] or [1,D]."""
        moe = self.moe(layer_idx)
        gate = moe.gate
        h2 = h.reshape(1, 1, -1)
        gate_out = gate(h2)
        topk_idx, topk_weight = gate_out[0], gate_out[1]
        logits = self.router_logits(layer_idx, h.reshape(1, -1))[0]
        scores = torch.softmax(logits, dim=-1)
        ranked = torch.argsort(scores, descending=True).detach().cpu().tolist()
        bottom = torch.argsort(scores, descending=False).detach().cpu().tolist()
        return RouterState(
            logits=logits.detach(),
            scores=scores.detach(),
            topk_idx=topk_idx.reshape(-1).detach(),
            topk_weight=topk_weight.reshape(-1).detach(),
            ranked_experts=[int(x) for x in ranked],
            bottom_experts=[int(x) for x in bottom],
        )

    @torch.no_grad()
    def routed_aggregate(self, layer_idx: int, h: torch.Tensor, experts: List[int], weights: torch.Tensor) -> torch.Tensor:
        moe = self.moe(layer_idx)
        h2 = h.reshape(1, -1)
        if not experts:
            return torch.zeros_like(h2)
        w = weights.to(device=h2.device, dtype=h2.dtype).view(1, -1)
        out = torch.zeros_like(h2)
        for eid, weight in zip(experts, w[0]):
            out = out + moe.experts[int(eid)](h2) * weight
        return out

    @torch.no_grad()
    def moe_output_for_token(
        self,
        layer_idx: int,
        h: torch.Tensor,
        experts: List[int],
        weights: torch.Tensor,
        skip_routed: bool = False,
    ) -> torch.Tensor:
        moe = self.moe(layer_idx)
        h2 = h.reshape(1, -1)
        routed = torch.zeros_like(h2) if skip_routed else self.routed_aggregate(layer_idx, h2, experts, weights)
        if hasattr(moe, "shared_experts"):
            routed = routed + moe.shared_experts(h2.reshape(1, 1, -1)).reshape(1, -1)
        return routed.reshape(-1)

    @contextlib.contextmanager
    def capture_moe_inputs(self, layer_indices: Optional[Iterable[int]] = None, cpu: bool = True) -> Iterator[Dict[int, torch.Tensor]]:
        captured: Dict[int, torch.Tensor] = {}
        handles = []
        layer_set = set(self.moe_layers if layer_indices is None else layer_indices)

        def make_hook(idx):
            def hook(_module, args):
                h = args[0].detach()
                captured[idx] = h.cpu() if cpu else h
            return hook

        for idx in layer_set:
            handles.append(self.layers[idx].mlp.register_forward_pre_hook(make_hook(idx)))
        try:
            yield captured
        finally:
            for handle in handles:
                handle.remove()

    @contextlib.contextmanager
    def patch_token_routed_output(
        self,
        layer_idx: int,
        token_pos: int,
        experts: List[int],
        weights: torch.Tensor,
        skip_routed: bool = False,
    ):
        layer = self.layers[layer_idx]
        required = ("input_layernorm", "self_attn", "post_attention_layernorm", "mlp")
        missing = [name for name in required if not hasattr(layer, name)]
        if missing:
            raise TypeError(f"layer {layer_idx} is not supported for forward patch; missing {missing}")
        original_forward = layer.forward
        adapter = self

        def patched_forward(
            self_layer,
            hidden_states,
            attention_mask=None,
            position_ids=None,
            past_key_value=None,
            output_attentions=False,
            use_cache=False,
            **kwargs,
        ):
            residual = hidden_states
            hs = self_layer.input_layernorm(hidden_states)
            attn_out, self_attn_weights, present_key_value = self_layer.self_attn(
                hidden_states=hs,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                **kwargs,
            )
            hidden_after_attn = residual + attn_out
            residual = hidden_after_attn
            moe_input = self_layer.post_attention_layernorm(hidden_after_attn)
            mlp_out = self_layer.mlp(moe_input)

            if moe_input.shape[0] != 1:
                raise ValueError("handoff intervention currently expects batch_size=1")
            if token_pos < 0 or token_pos >= moe_input.shape[1]:
                raise IndexError(f"token_pos={token_pos} outside sequence length {moe_input.shape[1]}")
            new_tok = adapter.moe_output_for_token(
                layer_idx,
                moe_input[0, token_pos],
                experts,
                weights,
                skip_routed=skip_routed,
            ).to(device=mlp_out.device, dtype=mlp_out.dtype)
            mlp_out = mlp_out.clone()
            mlp_out[0, token_pos, :] = new_tok
            hidden_states_out = residual + mlp_out

            outputs = (hidden_states_out,)
            if output_attentions:
                outputs += (self_attn_weights,)
            if use_cache:
                outputs += (present_key_value,)
            return outputs

        layer.forward = types.MethodType(patched_forward, layer)
        try:
            yield
        finally:
            layer.forward = original_forward
