import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.task5_alignment import (
    alpha_blend_topk,
    conditional_trigger_mask,
    greedy_span_topk,
    keep_topn_plus_pf_tail,
    row_alignment_scores,
    rowwise_topk_overlap,
    rowwise_spearman,
    selected_subspace_scores,
    swap_low_router_with_pf,
)


def test_rowwise_topk_overlap_reports_count_and_jaccard():
    router = torch.tensor([[1, 2, 3], [0, 1, 2]])
    align = torch.tensor([[3, 4, 1], [5, 6, 7]])

    overlap, jaccard = rowwise_topk_overlap(router, align)

    assert overlap.tolist() == [2, 0]
    assert torch.allclose(jaccard, torch.tensor([2 / 4, 0.0]))


def test_rowwise_spearman_matches_rank_correlation_without_ties():
    a = torch.tensor([[0.1, 0.4, 0.2, 0.3], [4.0, 3.0, 2.0, 1.0]])
    b = torch.tensor([[1.0, 4.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0]])

    rho = rowwise_spearman(a, b)

    assert torch.allclose(rho, torch.tensor([1.0, -1.0]), atol=1e-6)


def test_greedy_span_topk_prefers_new_span_direction_over_duplicate_row():
    h = torch.tensor([[2.0, 1.0, 0.0]])
    rows = torch.tensor([
        [1.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ])

    row_scores = row_alignment_scores(h, rows)
    row_topk = torch.topk(row_scores, k=2, dim=-1).indices
    greedy_topk = greedy_span_topk(h, rows, k=2)

    row_score, _ = selected_subspace_scores(h, rows, row_topk)
    greedy_score, _ = selected_subspace_scores(h, rows, greedy_topk)

    assert set(row_topk.tolist()[0]) == {0, 1}
    assert set(greedy_topk.tolist()[0]) == {0, 2}
    assert greedy_score.item() > row_score.item()
    assert torch.isclose(greedy_score, torch.tensor([1.0]), atol=1e-6).all()


def test_keep_topn_plus_pf_tail_uses_only_router_candidates():
    router_topk = torch.tensor([[0, 1, 2, 3, 4, 5]])
    router_candidates = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
    align_scores = torch.tensor([[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 10.0, 9.0, 99.0]])

    out = keep_topn_plus_pf_tail(router_topk, router_candidates, align_scores, k=6, keep_n=3)

    assert out.tolist() == [[0, 1, 2, 6, 7, 5]]


def test_swap_low_router_with_pf_replaces_only_tail_positions():
    router_topk = torch.tensor([[0, 1, 2, 3, 4, 5]])
    router_candidates = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]])
    align_scores = torch.tensor([[0.0, 0.1, 0.2, 0.3, 0.4, 20.0, 30.0, 40.0]])

    out = swap_low_router_with_pf(router_topk, router_candidates, align_scores, k=6, n_swap=2)

    assert out.tolist() == [[0, 1, 2, 3, 7, 6]]


def test_alpha_blend_topk_alpha_zero_matches_router_order():
    router_candidates = torch.tensor([[4, 3, 2, 1, 0]])
    router_logits = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])
    align_scores = torch.tensor([[10.0, 9.0, 8.0, 7.0, 0.0]])

    out = alpha_blend_topk(router_candidates, router_logits, align_scores, k=3, alpha=0.0)

    assert out.tolist() == [[4, 3, 2]]


def test_conditional_trigger_mask_requires_mismatch_and_uncertain_router():
    overlap = torch.tensor([0, 0, 3, 0])
    missing = torch.tensor([0.9, 0.1, 0.9, 0.9])
    entropy = torch.tensor([0.9, 0.9, 0.9, 0.1])
    margin = torch.tensor([0.1, 0.1, 0.1, 0.9])

    mask = conditional_trigger_mask(
        overlap,
        missing,
        entropy,
        margin,
        overlap_threshold=1,
        missing_threshold=0.5,
        entropy_threshold=0.5,
        margin_threshold=0.2,
    )

    assert mask.tolist() == [True, False, False, False]
