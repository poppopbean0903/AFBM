# coding=utf-8
"""Task 6: span reconstruction selector for MoE routing counterfactuals.

Selects a top-k expert *set* whose (L2-normalized) prototype span maximizes the
projection/reconstruction energy of a token hidden state, i.e.

    S* = argmax_{|S|=k}  c_S^T (G_SS + ridge I)^{-1} c_S,   c = P x, G = P P^T.

This contrasts with per-expert row alignment top-k (Task 5) which maximizes
sum_{i in S} c_i^2 and ignores expert redundancy. See
Docs/pf_coverage_reconstruction_vs_alignment.
"""
from __future__ import annotations

import itertools
from typing import Dict, Optional

import torch

EPS = 1e-8


def normalize_rows(P: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """L2-normalize prototype rows. P: [E, D] -> [E, D]."""
    Pf = P.float()
    return Pf / Pf.norm(dim=-1, keepdim=True).clamp(min=eps)


def gram_matrix(P: torch.Tensor) -> torch.Tensor:
    """Gram matrix G = P P^T for row-prototypes P: [E, D] -> [E, E]."""
    Pf = P.float()
    return Pf @ Pf.T


def correlations(x: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """c = x P^T. x: [T, D], P: [E, D] -> [T, E]."""
    return x.float() @ P.float().T


def candidate_mask_from_ids(candidate_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Boolean [T, E] mask that is True on the per-token candidate expert ids."""
    T = candidate_ids.shape[0]
    mask = torch.zeros(T, num_experts, dtype=torch.bool, device=candidate_ids.device)
    mask.scatter_(1, candidate_ids.long(), True)
    return mask


def row_alignment_topk(c: torch.Tensor, k: int, cand_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-expert squared-correlation top-k. c: [T, E] -> [T, k] ids."""
    scores = c.float() * c.float()
    if cand_mask is not None:
        scores = scores.masked_fill(~cand_mask, -1.0)
    kk = min(int(k), c.shape[1])
    return torch.topk(scores, k=kk, dim=-1, sorted=True).indices.long()


def ridge_alpha_for_idx(
    c: torch.Tensor,
    G: torch.Tensor,
    idx: torch.Tensor,
    ridge: float = 1e-4,
):
    """Solve alpha = (G_SS + ridge I)^{-1} c_S for a per-token expert set idx.

    c: [T, E], G: [E, E], idx: [T, k].
    Returns alpha [T, k] and reconstruction score c_S^T alpha [T].
    """
    idx = idx.long()
    T, k = idx.shape
    c_S = c.float().gather(1, idx)  # [T, k]
    rows_idx = idx.unsqueeze(2).expand(T, k, k)
    cols_idx = idx.unsqueeze(1).expand(T, k, k)
    G_SS = G.float()[rows_idx, cols_idx].clone()  # [T, k, k]
    G_SS = G_SS + ridge * torch.eye(k, device=c.device).unsqueeze(0)
    alpha = torch.linalg.solve(G_SS, c_S.unsqueeze(-1)).squeeze(-1)  # [T, k]
    score = (c_S * alpha).sum(dim=-1)
    return alpha, score


def greedy_recon_topk(
    x: torch.Tensor,
    P: torch.Tensor,
    G: torch.Tensor,
    k: int,
    cand_mask: Optional[torch.Tensor] = None,
    ridge: float = 1e-4,
    eps: float = EPS,
) -> Dict[str, torch.Tensor]:
    """Vectorized greedy (OMP) maximization of selected-span projection energy.

    Each step adds the expert whose orthogonal residual relative to the already
    selected span captures the largest remaining component of x. Equivalent to
    greedily maximizing c_S^T (G_SS)^{-1} c_S.

    x: [T, D] token router inputs. P: [E, D] L2-normalized prototypes.
    G: [E, E] Gram matrix (used for the final ridge alpha).
    cand_mask: optional [T, E] bool restricting the candidate pool per token.
    Returns dict with selected_ids [T, k], marginal_gains [T, k] (incremental
    projection energy), alpha_ridge [T, k], coverage_score [T].
    """
    xf = x.float()
    Pf = P.float()
    T, D = xf.shape
    E = Pf.shape[0]
    kk = min(int(k), E)

    c = xf @ Pf.T  # [T, E]
    row_norm2 = (Pf * Pf).sum(dim=-1).clamp(min=eps)  # ~1 after normalization

    selected = torch.empty(T, kk, dtype=torch.long, device=x.device)
    gains = torch.empty(T, kk, dtype=torch.float32, device=x.device)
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
        gains[:, step] = gain.gather(1, choice.unsqueeze(1)).squeeze(1).clamp(min=0.0)
        used.scatter_(1, choice.unsqueeze(1), True)

        row = Pf[choice]  # [T, D]
        if step > 0:
            prev_q = q_basis[:, :step, :]
            coeff = torch.einsum("td,tsd->ts", row, prev_q)
            row = row - torch.einsum("ts,tsd->td", coeff, prev_q)
        row = row / row.norm(dim=-1, keepdim=True).clamp(min=eps)
        q_basis[:, step, :] = row
        x_dot_q[:, step] = (xf * row).sum(dim=-1)

    alpha, score = ridge_alpha_for_idx(c, G, selected, ridge=ridge)
    return {
        "selected_ids": selected,
        "marginal_gains": gains,
        "alpha_ridge": alpha,
        "coverage_score": score,
    }


def exact_recon_topk_candidate(
    c: torch.Tensor,
    G: torch.Tensor,
    candidate_ids: torch.Tensor,
    k: int = 6,
    ridge: float = 1e-4,
) -> Dict[str, torch.Tensor]:
    """Exhaustive best-subset search within a per-token candidate pool.

    c: [T, E], G: [E, E], candidate_ids: [T, M] (M >= k). Enumerates all C(M, k)
    subsets and returns the max reconstruction-score set. Memory ~ T*C(M,k)*k^2;
    the caller should chunk tokens for large T.
    """
    idx = candidate_ids.long()
    T, M = idx.shape
    kk = min(int(k), M)
    combos = torch.tensor(list(itertools.combinations(range(M), kk)), device=c.device, dtype=torch.long)
    C = combos.shape[0]
    sel = idx[:, combos]  # [T, C, k]
    cf = c.float()
    c_S = torch.gather(cf.unsqueeze(1).expand(T, C, cf.shape[1]), 2, sel)  # [T, C, k]
    rows_idx = sel.unsqueeze(3).expand(T, C, kk, kk)
    cols_idx = sel.unsqueeze(2).expand(T, C, kk, kk)
    G_SS = G.float()[rows_idx, cols_idx] + ridge * torch.eye(kk, device=c.device)
    alpha = torch.linalg.solve(G_SS, c_S.unsqueeze(-1)).squeeze(-1)  # [T, C, k]
    score = (c_S * alpha).sum(dim=-1)  # [T, C]
    best = score.argmax(dim=1)  # [T]
    ar = torch.arange(T, device=c.device)
    return {
        "selected_ids": sel[ar, best],
        "alpha_ridge": alpha[ar, best],
        "coverage_score": score[ar, best],
    }


def _first_not_in(ordered: torch.Tensor, exclude: torch.Tensor, n: int) -> torch.Tensor:
    """Per row, pick the first n ids from `ordered` [T, C] not present in `exclude`.

    Vectorized over rows; n is expected to be small (<= k).
    """
    ordered = ordered.long()
    exclude = exclude.long()
    T, C = ordered.shape
    banned = (ordered.unsqueeze(-1) == exclude.unsqueeze(1)).any(dim=-1)  # [T, C]
    valid = ~banned
    rank = valid.cumsum(dim=1)  # 1-based count of valid so far
    out = ordered[:, -1:].expand(T, n).clone()  # fallback = last candidate
    for j in range(1, n + 1):
        hit = valid & (rank == j)  # at most one True per row
        has = hit.any(dim=1)
        col = torch.argmax(hit.float(), dim=1)
        picked = ordered.gather(1, col.unsqueeze(1)).squeeze(1)
        out[:, j - 1] = torch.where(has, picked, out[:, j - 1])
    return out


def keep_topn_plus_recon_tail(
    base_topk: torch.Tensor,
    recon_selected: torch.Tensor,
    k: int,
    keep_n: int = 3,
) -> torch.Tensor:
    """Keep router head experts, fill the tail from the reconstruction selection."""
    kk = min(int(k), base_topk.shape[1])
    keep = base_topk[:, : min(int(keep_n), kk)].long()
    n_tail = kk - keep.shape[1]
    if n_tail <= 0:
        return keep
    tail = _first_not_in(recon_selected, keep, n_tail)
    return torch.cat([keep, tail], dim=1)


def swap_low_with_recon(
    base_topk: torch.Tensor,
    base_weights: torch.Tensor,
    recon_selected: torch.Tensor,
    k: int,
    n_swap: int = 1,
) -> torch.Tensor:
    """Replace the lowest gate-mass router experts with reconstruction picks."""
    kk = min(int(k), base_topk.shape[1])
    n = min(max(int(n_swap), 0), kk)
    order = torch.argsort(base_weights.float(), dim=-1, descending=True)
    bt = base_topk.long().gather(1, order[:, :kk])
    keep = bt[:, : kk - n]
    if n <= 0:
        return bt
    tail = _first_not_in(recon_selected, keep, n)
    return torch.cat([keep, tail], dim=1)


def add_recon_topn(base_topk: torch.Tensor, recon_selected: torch.Tensor, n: int = 3) -> torch.Tensor:
    """Keep the router top-k and append the top-n unselected reconstruction experts."""
    extra = _first_not_in(recon_selected, base_topk, n)
    return torch.cat([base_topk.long(), extra], dim=1)


def compute_gate_weights_for_selected(
    idx: torch.Tensor,
    router_logits: torch.Tensor,
    base_topk_weights: torch.Tensor,
    policy: str,
    alpha: Optional[torch.Tensor] = None,
    marginal_gains: Optional[torch.Tensor] = None,
    temperature: float = 1.0,
    eps: float = EPS,
) -> torch.Tensor:
    """Map a selected expert set to MoE gate weights under a weight policy.

    idx: [T, K] final expert ids. router_logits: [T, E]. base_topk_weights: [T, k]
    original router top-k gate masses. alpha/marginal_gains: [T, K] optional.
    Returns weights [T, K].
    """
    idx = idx.long()
    T, K = idx.shape
    if policy == "router_logits_restricted_softmax":
        return torch.softmax(router_logits.float().gather(1, idx), dim=-1)
    if policy == "matched_native_mass":
        bw, _ = torch.sort(base_topk_weights.float(), dim=-1, descending=True)
        if bw.shape[1] < K:
            pad = bw[:, -1:].expand(T, K - bw.shape[1])
            bw = torch.cat([bw, pad], dim=1)
        w = bw[:, :K]
        return w / w.sum(dim=-1, keepdim=True).clamp(min=eps)
    if policy == "ridge_alpha_pos_norm":
        if alpha is None:
            raise ValueError("ridge_alpha_pos_norm requires alpha")
        a = torch.relu(alpha.float())
        s = a.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(a, 1.0 / K)
        return torch.where(s > eps, a / s.clamp(min=eps), uniform)
    if policy == "abs_alpha_softmax":
        if alpha is None:
            raise ValueError("abs_alpha_softmax requires alpha")
        return torch.softmax(temperature * alpha.float().abs(), dim=-1)
    if policy == "marginal_gain_softmax":
        if marginal_gains is None:
            raise ValueError("marginal_gain_softmax requires marginal_gains")
        return torch.softmax(temperature * marginal_gains.float(), dim=-1)
    raise ValueError(f"unknown weight policy: {policy}")


def _project_simplex(v: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Euclidean projection of each row of v onto the probability simplex."""
    vf = v.float()
    n = vf.shape[-1]
    u, _ = torch.sort(vf, dim=-1, descending=True)
    css = u.cumsum(dim=-1) - 1.0
    ar = torch.arange(1, n + 1, device=v.device, dtype=torch.float32)
    cond = u - css / ar > 0
    rho = cond.float().cumsum(dim=-1).argmax(dim=-1)
    theta = css.gather(1, rho.unsqueeze(1)).squeeze(1) / (rho.float() + 1.0)
    return torch.clamp(vf - theta.unsqueeze(1), min=0.0)


def _nnls_pg(P_S: torch.Tensor, x: torch.Tensor, iters: int = 100, eps: float = EPS) -> torch.Tensor:
    """Non-negative least squares via projected gradient. P_S: [T, k, D], x: [T, D]."""
    Pf = P_S.float()
    xf = x.float()
    T, k, _ = Pf.shape
    G = Pf @ Pf.transpose(1, 2)  # [T, k, k]
    b = torch.einsum("tkd,td->tk", Pf, xf)  # [T, k]
    lip = torch.linalg.matrix_norm(G, ord=2).clamp(min=eps)  # [T]
    step = (1.0 / lip).unsqueeze(1)
    a = torch.zeros(T, k, device=x.device)
    for _ in range(iters):
        grad = torch.einsum("tij,tj->ti", G, a) - b
        a = torch.clamp(a - step * grad, min=0.0)
    return a


def solve_gate_weights_nnls_or_simplex(
    P_S: torch.Tensor,
    x: torch.Tensor,
    policy: str,
    eps: float = EPS,
) -> torch.Tensor:
    """Optional gate policies that need the selected prototypes and hidden state.

    P_S: [T, k, D] selected prototypes (normalized). x: [T, D].
    policy: 'nnls_norm' | 'simplex_ls'.
    """
    if policy == "nnls_norm":
        a = _nnls_pg(P_S, x)
        s = a.sum(dim=-1, keepdim=True)
        uniform = torch.full_like(a, 1.0 / a.shape[-1])
        return torch.where(s > eps, a / s.clamp(min=eps), uniform)
    if policy == "simplex_ls":
        a = _nnls_pg(P_S, x, iters=150)
        return _project_simplex(a)
    raise ValueError(f"unknown solved policy: {policy}")
