# coding=utf-8
"""Subspace alignment of the true next-layer router input with the (l+1) expert
subspace (3 modular definitions x {raw, subspace}), selected via config."""
import torch

from Investigation.signals.base import SignalContext, register_signal


@register_signal("subspace_align")
def subspace_align(ctx: SignalContext) -> torch.Tensor:
    if ctx.subspace_next is None:
        return ctx.zeros()
    return ctx.subspace_next.score(ctx.h_next, ctx.subspace_def, ctx.score_type)
