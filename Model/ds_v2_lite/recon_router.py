# coding=utf-8
"""Reconstruction router (training-time, pluggable).

Selects a top-k expert *set* by maximizing span-reconstruction energy
    S* = argmax_{|S|=k}  c_S^T (G_SS + ridge I)^{-1} c_S,   c = P x, G = P P^T
via greedy OMP (hard, non-differentiable selection, run under no_grad), and uses
the ridge coefficients alpha = (G_SS + ridge I)^{-1} c_S (ReLU-normalized) as the
*differentiable* gate weights. This replaces the dot-product `softmax(R x)` gate
while keeping the MoE sparse. Two prototype variants:

- rv_trained: P = L2-normalized router matrix `gate.weight` (trained via alpha grad).
- batch_pf:   P = per-expert EMA buffer over active tokens (no grad to P).

`route_reconstruction(moe, h_flat)` returns (topk_idx, topk_weight, scores,
router_logits) matching the tuple the loss forwards already consume, so any load
balancing loss composes with either router.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-8


def _normalize_rows(P: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    Pf = P.float()
    return Pf / Pf.norm(dim=-1, keepdim=True).clamp(min=eps)


def _solve(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve A x = b for batched [T,k,k] @ [T,k]. NPU-safe CPU fallback."""
    try:
        return torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
    except Exception:
        dev = A.device
        x = torch.linalg.solve(A.detach().cpu(), b.detach().cpu().unsqueeze(-1)).squeeze(-1)
        return x.to(dev)


@torch.no_grad()
def _greedy_select(
    x: torch.Tensor,
    P: torch.Tensor,
    k: int,
    cand_mask: torch.Tensor | None,
    eps: float = EPS,
) -> torch.Tensor:
    """Vectorized greedy OMP: pick k experts maximizing selected-span projection.

    x: [T, D], P: [E, D] (normalized). cand_mask: [T, E] bool or None.
    Returns selected ids [T, k]. Runs under no_grad (selection is non-diff).
    """
    xf = x.float()
    Pf = P.float()
    T, D = xf.shape
    E = Pf.shape[0]
    kk = min(int(k), E)

    c = xf @ Pf.T  # [T, E]
    row_norm2 = (Pf * Pf).sum(dim=-1).clamp(min=eps)  # ~1 after normalization

    selected = torch.empty(T, kk, dtype=torch.long, device=x.device)
    used = torch.zeros(T, E, dtype=torch.bool, device=x.device)
    if cand_mask is not None:
        used = used | (~cand_mask)
    q_basis = torch.empty(T, kk, D, dtype=torch.float32, device=x.device)
    x_dot_q = torch.empty(T, kk, dtype=torch.float32, device=x.device)

    for step in range(kk):
        if step == 0:
            gain = (c * c) / row_norm2.unsqueeze(0)
        else:
            q = q_basis[:, :step, :]  # [T, step, D]
            row_dot_q = torch.einsum("ed,tsd->tes", Pf, q)  # [T, E, step]
            xq = x_dot_q[:, :step]  # [T, step]
            residual_dot = c - (row_dot_q * xq.unsqueeze(1)).sum(dim=-1)  # [T, E]
            residual_norm2 = row_norm2.unsqueeze(0) - (row_dot_q * row_dot_q).sum(dim=-1)
            gain = (residual_dot * residual_dot) / residual_norm2.clamp(min=eps)
            gain = torch.where(residual_norm2 > eps, gain, torch.zeros_like(gain))
        gain = gain.masked_fill(used, -1.0)
        choice = torch.argmax(gain, dim=-1)  # [T]
        selected[:, step] = choice
        used.scatter_(1, choice.unsqueeze(1), True)

        row = Pf[choice]  # [T, D]
        if step > 0:
            prev_q = q_basis[:, :step, :]
            coeff = torch.einsum("td,tsd->ts", row, prev_q)
            row = row - torch.einsum("ts,tsd->td", coeff, prev_q)
        row = row / row.norm(dim=-1, keepdim=True).clamp(min=eps)
        q_basis[:, step, :] = row
        x_dot_q[:, step] = (xf * row).sum(dim=-1)

    return selected


def _ridge_alpha(c: torch.Tensor, G: torch.Tensor, idx: torch.Tensor, ridge: float) -> torch.Tensor:
    """Differentiable alpha = (G_SS + ridge I)^{-1} c_S. c:[T,E] G:[E,E] idx:[T,k]."""
    idx = idx.long()
    T, k = idx.shape
    c_S = c.gather(1, idx)  # [T, k]
    rows = idx.unsqueeze(2).expand(T, k, k)
    cols = idx.unsqueeze(1).expand(T, k, k)
    G_SS = G[rows, cols] + ridge * torch.eye(k, device=c.device)
    return _solve(G_SS, c_S)


@torch.no_grad()
def _update_pf(moe, x: torch.Tensor, selected: torch.Tensor) -> None:
    E = moe._lb_n_experts
    ema = float(getattr(moe, "_recon_ema", 0.99))
    xf = x.float()
    T, k = selected.shape
    D = xf.shape[-1]
    flat = selected.reshape(-1)
    xr = xf.unsqueeze(1).expand(T, k, D).reshape(-1, D)
    sums = torch.zeros(E, D, device=x.device, dtype=torch.float32)
    counts = torch.zeros(E, device=x.device, dtype=torch.float32)
    sums.index_add_(0, flat, xr)
    counts.index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
    mask = counts > 0
    if mask.any():
        mean = sums[mask] / counts[mask].unsqueeze(-1)
        pf = moe._pf
        pf[mask] = ema * pf[mask] + (1.0 - ema) * mean


def route_reconstruction(moe, h_flat: torch.Tensor):
    """Reconstruction routing. Returns (topk_idx, topk_weight, scores, router_logits)."""
    top_k = moe._lb_top_k
    E = moe._lb_n_experts
    R = moe.gate.weight  # [E, D]

    router_logits = F.linear(h_flat, R, None)
    scores = router_logits.softmax(dim=-1)

    prototype = getattr(moe, "_recon_prototype", "rv_trained")
    if prototype == "batch_pf":
        if not bool(moe._pf_inited):
            with torch.no_grad():
                moe._pf.copy_(_normalize_rows(R.detach()))
                moe._pf_inited.fill_(True)
        P = _normalize_rows(moe._pf)  # buffer, no grad
    else:
        P = _normalize_rows(R)  # trained prototypes

    cand_mask = None
    if getattr(moe, "_recon_candidate", "all") == "router_topm":
        m = min(int(getattr(moe, "_recon_topm", 16)), E)
        sel_logits = router_logits.float()
        bias = getattr(moe, "_lfb_bias", None)
        if bias is not None:
            sel_logits = sel_logits + bias.to(sel_logits.dtype).unsqueeze(0)
        topm_idx = torch.topk(sel_logits, k=m, dim=-1).indices
        cand_mask = torch.zeros(h_flat.shape[0], E, dtype=torch.bool, device=h_flat.device)
        cand_mask.scatter_(1, topm_idx, True)

    ridge = float(getattr(moe, "_recon_ridge", 1e-4))
    selected = _greedy_select(h_flat, P, top_k, cand_mask)

    c = h_flat.float() @ P.T  # [T, E], differentiable via h_flat (and P if rv_trained)
    G = P @ P.T  # [E, E]
    alpha = _ridge_alpha(c, G, selected, ridge)
    w = torch.relu(alpha)
    s = w.sum(dim=-1, keepdim=True)
    uniform = torch.full_like(w, 1.0 / w.shape[-1])
    topk_weight = torch.where(s > EPS, w / s.clamp(min=EPS), uniform)

    if prototype == "batch_pf" and moe.training:
        _update_pf(moe, h_flat.detach(), selected)

    return selected, topk_weight, scores, router_logits
