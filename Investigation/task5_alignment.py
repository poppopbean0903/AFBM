# coding=utf-8
"""Task 5 helpers for router top-k vs expert-alignment top-k analysis."""
from __future__ import annotations

from typing import Tuple

import torch


RANK_TOL = 1e-5
EPS = 1e-8


def row_alignment_scores(h: torch.Tensor, rows: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Per-expert squared cosine alignment.

    h: [T, D] token router inputs.
    rows: [E, D] expert prototype rows.
    returns: [T, E] with (h dot row_e)^2 / (||h||^2 ||row_e||^2).
    """
    hf = h.float()
    rf = rows.float()
    dots = hf @ rf.T
    h_norm2 = (hf * hf).sum(dim=-1, keepdim=True).clamp(min=eps)
    r_norm2 = (rf * rf).sum(dim=-1).clamp(min=eps).unsqueeze(0)
    return (dots * dots) / (h_norm2 * r_norm2)


def rowwise_topk_overlap(router_topk: torch.Tensor, align_topk: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return overlap count and Jaccard for two [T, k] expert-id tensors."""
    if router_topk.shape != align_topk.shape:
        raise ValueError(f"shape mismatch: {tuple(router_topk.shape)} vs {tuple(align_topk.shape)}")
    a = router_topk.long()
    b = align_topk.long()
    overlap = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(dim=-1).sum(dim=-1)
    k_a = a.shape[1]
    k_b = b.shape[1]
    union = k_a + k_b - overlap
    jaccard = overlap.float() / union.clamp(min=1).float()
    return overlap, jaccard


def _row_ranks(x: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(x.float(), dim=-1)
    ranks = torch.empty_like(order, dtype=torch.float32)
    base = torch.arange(x.shape[-1], device=x.device, dtype=torch.float32)
    ranks.scatter_(-1, order, base.expand_as(ranks))
    return ranks


def rowwise_spearman(a: torch.Tensor, b: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Spearman rank correlation per row, assuming ties are not semantically important."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
    ra = _row_ranks(a)
    rb = _row_ranks(b)
    ra = ra - ra.mean(dim=-1, keepdim=True)
    rb = rb - rb.mean(dim=-1, keepdim=True)
    den = ra.norm(dim=-1) * rb.norm(dim=-1)
    return (ra * rb).sum(dim=-1) / den.clamp(min=eps)


def _topk_from_candidates(
    candidates: torch.Tensor,
    scores: torch.Tensor,
    k: int,
    exclude: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select top-k candidate ids by per-expert scores."""
    cand = candidates.long()
    cand_scores = scores.gather(1, cand)
    if exclude is not None and exclude.numel() > 0:
        banned = (cand.unsqueeze(-1) == exclude.long().unsqueeze(1)).any(dim=-1)
        cand_scores = cand_scores.masked_fill(banned, -torch.inf)
    kk = min(int(k), cand.shape[1])
    order = torch.topk(cand_scores, k=kk, dim=-1, sorted=True).indices
    return cand.gather(1, order)


def keep_topn_plus_pf_tail(
    router_topk: torch.Tensor,
    router_candidates: torch.Tensor,
    align_scores: torch.Tensor,
    k: int,
    keep_n: int = 3,
) -> torch.Tensor:
    """Keep router head experts and fill the tail from router candidates by PF score."""
    kk = min(int(k), router_topk.shape[1])
    keep = router_topk[:, : min(int(keep_n), kk)].long()
    n_tail = kk - keep.shape[1]
    if n_tail <= 0:
        return keep
    tail = _topk_from_candidates(router_candidates, align_scores, n_tail, exclude=keep)
    return torch.cat([keep, tail], dim=1)


def swap_low_router_with_pf(
    router_topk: torch.Tensor,
    router_candidates: torch.Tensor,
    align_scores: torch.Tensor,
    k: int,
    n_swap: int = 1,
) -> torch.Tensor:
    """Replace the lowest-priority router tail slots with PF-ranked candidates."""
    kk = min(int(k), router_topk.shape[1])
    n = min(max(int(n_swap), 0), kk)
    keep = router_topk[:, : kk - n].long()
    if n <= 0:
        return router_topk[:, :kk].long()
    tail = _topk_from_candidates(router_candidates, align_scores, n, exclude=keep)
    return torch.cat([keep, tail], dim=1)


def _row_zscore(x: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    xf = x.float()
    return (xf - xf.mean(dim=-1, keepdim=True)) / xf.std(dim=-1, keepdim=True, unbiased=False).clamp(min=eps)


def alpha_blend_topk(
    router_candidates: torch.Tensor,
    router_logits: torch.Tensor,
    align_scores: torch.Tensor,
    k: int,
    alpha: float,
) -> torch.Tensor:
    """Choose top-k from router candidates by a row-normalized router/PF blend."""
    cand = router_candidates.long()
    r = router_logits.gather(1, cand)
    a = align_scores.gather(1, cand)
    blend = (1.0 - float(alpha)) * _row_zscore(r) + float(alpha) * _row_zscore(a)
    kk = min(int(k), cand.shape[1])
    order = torch.topk(blend, k=kk, dim=-1, sorted=True).indices
    return cand.gather(1, order)


def conditional_trigger_mask(
    overlap_count: torch.Tensor,
    router_missing: torch.Tensor,
    router_entropy: torch.Tensor,
    router_margin: torch.Tensor,
    overlap_threshold: float | None = None,
    missing_threshold: float | None = None,
    entropy_threshold: float | None = None,
    margin_threshold: float | None = None,
) -> torch.Tensor:
    """Select low-overlap, high-missing, uncertain-router tokens."""
    overlap_thr = torch.median(overlap_count.float()) if overlap_threshold is None else torch.tensor(float(overlap_threshold), device=overlap_count.device)
    missing_thr = torch.median(router_missing.float()) if missing_threshold is None else torch.tensor(float(missing_threshold), device=router_missing.device)
    entropy_thr = torch.median(router_entropy.float()) if entropy_threshold is None else torch.tensor(float(entropy_threshold), device=router_entropy.device)
    margin_thr = torch.median(router_margin.float()) if margin_threshold is None else torch.tensor(float(margin_threshold), device=router_margin.device)
    mismatch = (overlap_count.float() <= overlap_thr) & (router_missing.float() >= missing_thr)
    uncertain = (router_entropy.float() >= entropy_thr) | (router_margin.float() <= margin_thr)
    return mismatch & uncertain


def selected_subspace_scores(
    h: torch.Tensor,
    rows: torch.Tensor,
    topk_idx: torch.Tensor,
    rank_tol: float = RANK_TOL,
    eps: float = EPS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Projection ratio onto each token's selected expert prototype span."""
    hf = h.float()
    sel = rows.float()[topk_idx.long()]
    _, s, vh = torch.linalg.svd(sel, full_matrices=False)
    proj = torch.einsum("td,tkd->tk", hf, vh)
    smax = s.amax(dim=1, keepdim=True).clamp(min=eps)
    mask = (s > rank_tol * smax).float()
    num = (mask * proj * proj).sum(dim=1)
    den = (hf * hf).sum(dim=1).clamp(min=eps)
    return num / den, mask.sum(dim=1)


def greedy_span_topk(h: torch.Tensor, rows: torch.Tensor, k: int, eps: float = EPS) -> torch.Tensor:
    """Greedily select experts that maximize incremental projection coverage.

    This chooses the row whose orthogonal component relative to the already selected
    span captures the largest remaining component of h. It is an oracle diagnostic,
    not a differentiable routing rule.
    """
    hf = h.float()
    rf = rows.float()
    T, D = hf.shape
    E = rf.shape[0]
    kk = min(int(k), E)
    if kk <= 0:
        return torch.empty(T, 0, device=h.device, dtype=torch.long)

    h_norm2 = (hf * hf).sum(dim=-1).clamp(min=eps)
    h_dot_rows = hf @ rf.T
    row_norm2 = (rf * rf).sum(dim=-1).clamp(min=eps)
    selected = torch.empty(T, kk, device=h.device, dtype=torch.long)
    used = torch.zeros(T, E, device=h.device, dtype=torch.bool)
    q_basis = torch.empty(T, kk, D, device=h.device, dtype=torch.float32)
    h_dot_q = torch.empty(T, kk, device=h.device, dtype=torch.float32)

    for step in range(kk):
        if step == 0:
            gain = (h_dot_rows * h_dot_rows) / (row_norm2.unsqueeze(0) * h_norm2.unsqueeze(1))
        else:
            q = q_basis[:, :step, :]
            row_dot_q = torch.einsum("ed,trd->ter", rf, q)
            hq = h_dot_q[:, :step]
            residual_dot = h_dot_rows - (row_dot_q * hq.unsqueeze(1)).sum(dim=-1)
            residual_norm2 = row_norm2.unsqueeze(0) - (row_dot_q * row_dot_q).sum(dim=-1)
            gain = (residual_dot * residual_dot) / (
                residual_norm2.clamp(min=eps) * h_norm2.unsqueeze(1)
            )
            gain = torch.where(residual_norm2 > eps, gain, torch.zeros_like(gain))
        gain = gain.masked_fill(used, -1.0)
        choice = torch.argmax(gain, dim=-1)
        selected[:, step] = choice
        used.scatter_(1, choice.unsqueeze(1), True)

        row = rf[choice]
        if step > 0:
            prev_q = q_basis[:, :step, :]
            coeff = torch.einsum("td,trd->tr", row, prev_q)
            row = row - torch.einsum("tr,trd->td", coeff, prev_q)
        row = row / row.norm(dim=-1, keepdim=True).clamp(min=eps)
        q_basis[:, step, :] = row
        h_dot_q[:, step] = (hf * row).sum(dim=-1)

    return selected
