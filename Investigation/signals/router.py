# coding=utf-8
"""Next-layer router confidence on the true next-layer router input."""
import torch
import torch.nn.functional as F

from Investigation.signals.base import SignalContext, register_signal


@register_signal("next_router_confidence")
def next_router_confidence(ctx: SignalContext) -> torch.Tensor:
    if ctx.gate_next_weight is None:
        return ctx.zeros()
    logits = torch.einsum("tcd,ed->tce", ctx.h_next.float(), ctx.gate_next_weight.float())
    probs = F.softmax(logits, dim=-1)
    return probs.max(dim=-1).values
