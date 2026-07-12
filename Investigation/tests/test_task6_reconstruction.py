import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.task6_reconstruction import (
    add_recon_topn,
    candidate_mask_from_ids,
    compute_gate_weights_for_selected,
    correlations,
    exact_recon_topk_candidate,
    gram_matrix,
    greedy_recon_topk,
    keep_topn_plus_recon_tail,
    normalize_rows,
    ridge_alpha_for_idx,
    row_alignment_topk,
    solve_gate_weights_nnls_or_simplex,
    swap_low_with_recon,
)


def _setup(rows, x):
    P = normalize_rows(torch.tensor(rows))
    G = gram_matrix(P)
    c = correlations(torch.tensor(x), P)
    return P, G, c


def test_greedy_prefers_orthogonal_over_redundant_row():
    rows = [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    x = [[2.0, 1.0, 0.0]]
    P, G, c = _setup(rows, x)
    out = greedy_recon_topk(torch.tensor(x), P, G, k=2)
    sel = set(out["selected_ids"][0].tolist())
    assert sel == {0, 2} or sel == {1, 2}
    # reconstruction score >= row alignment score on same k
    row_sel = row_alignment_topk(c, k=2)
    _, row_score = ridge_alpha_for_idx(c, G, row_sel, ridge=1e-6)
    assert out["coverage_score"].item() >= row_score.item() - 1e-5


def test_greedy_matches_exact_on_small_candidate_set():
    torch.manual_seed(0)
    D, E, T = 8, 10, 5
    rows = torch.randn(E, D)
    x = torch.randn(T, D)
    P = normalize_rows(rows)
    G = gram_matrix(P)
    c = correlations(x, P)
    cand = torch.arange(E).unsqueeze(0).expand(T, E).contiguous()
    greedy = greedy_recon_topk(x, P, G, k=3, ridge=1e-6)
    exact = exact_recon_topk_candidate(c, G, cand, k=3, ridge=1e-6)
    # greedy score should be close to (<=) exact optimum
    assert torch.all(greedy["coverage_score"] <= exact["coverage_score"] + 1e-4)
    assert torch.mean((greedy["coverage_score"] / exact["coverage_score"].clamp(min=1e-6))) > 0.9


def test_candidate_mask_restricts_selection_to_router_topm():
    torch.manual_seed(1)
    D, E, T = 6, 12, 4
    P = normalize_rows(torch.randn(E, D))
    G = gram_matrix(P)
    x = torch.randn(T, D)
    cand_ids = torch.tensor([[0, 1, 2, 3]]).expand(T, 4).contiguous()
    mask = candidate_mask_from_ids(cand_ids, E)
    out = greedy_recon_topk(x, P, G, k=3, cand_mask=mask)
    assert set(out["selected_ids"].flatten().tolist()).issubset({0, 1, 2, 3})


def test_ridge_alpha_pos_norm_is_nonneg_and_sums_to_one():
    torch.manual_seed(2)
    idx = torch.tensor([[0, 1, 2], [3, 4, 5]])
    router_logits = torch.randn(2, 8)
    base_w = torch.rand(2, 3)
    alpha = torch.tensor([[0.5, -0.2, 0.7], [-1.0, -0.5, -0.3]])
    w = compute_gate_weights_for_selected(idx, router_logits, base_w, "ridge_alpha_pos_norm", alpha=alpha)
    assert torch.all(w >= 0)
    assert torch.allclose(w.sum(-1), torch.ones(2), atol=1e-5)


def test_marginal_gain_softmax_normalized():
    idx = torch.tensor([[0, 1, 2]])
    gains = torch.tensor([[3.0, 1.0, 0.5]])
    w = compute_gate_weights_for_selected(
        idx, torch.zeros(1, 8), torch.zeros(1, 3), "marginal_gain_softmax", marginal_gains=gains
    )
    assert torch.allclose(w.sum(-1), torch.ones(1), atol=1e-5)
    assert w[0, 0] > w[0, 1] > w[0, 2]


def test_matched_native_mass_uses_base_masses_by_rank():
    idx = torch.tensor([[7, 8, 9]])
    base_w = torch.tensor([[0.1, 0.6, 0.3]])
    w = compute_gate_weights_for_selected(idx, torch.zeros(1, 16), base_w, "matched_native_mass")
    # sorted desc masses 0.6,0.3,0.1 normalized
    expected = torch.tensor([[0.6, 0.3, 0.1]])
    expected = expected / expected.sum()
    assert torch.allclose(w, expected, atol=1e-6)


def test_keep_topn_plus_recon_tail_only_adds_new_experts():
    base = torch.tensor([[0, 1, 2, 3, 4, 5]])
    recon = torch.tensor([[2, 6, 7, 8, 9, 10]])
    out = keep_topn_plus_recon_tail(base, recon, k=6, keep_n=3)
    assert out[0, :3].tolist() == [0, 1, 2]
    tail = out[0, 3:].tolist()
    assert 6 in tail and 7 in tail and 8 in tail
    assert len(set(out[0].tolist())) == 6


def test_swap_low_with_recon_replaces_lowest_mass():
    base = torch.tensor([[0, 1, 2, 3, 4, 5]])
    base_w = torch.tensor([[0.4, 0.3, 0.1, 0.05, 0.1, 0.05]])
    recon = torch.tensor([[9, 8, 7, 6, 0, 1]])
    out = swap_low_with_recon(base, base_w, recon, k=6, n_swap=2)
    ids = out[0].tolist()
    assert 3 not in ids and 5 not in ids  # two lowest-mass dropped
    assert 9 in ids and 8 in ids


def test_add_recon_topn_grows_expert_set():
    base = torch.tensor([[0, 1, 2, 3, 4, 5]])
    recon = torch.tensor([[5, 6, 7, 8, 9, 10]])
    out = add_recon_topn(base, recon, n=3)
    assert out.shape[1] == 9
    assert out[0, 6:].tolist() == [6, 7, 8]


def test_nnls_and_simplex_are_valid_distributions():
    torch.manual_seed(3)
    P_S = normalize_rows(torch.randn(2, 4, 5)).reshape(2, 4, 5)
    x = torch.randn(2, 5)
    w_nnls = solve_gate_weights_nnls_or_simplex(P_S, x, "nnls_norm")
    w_simplex = solve_gate_weights_nnls_or_simplex(P_S, x, "simplex_ls")
    for w in (w_nnls, w_simplex):
        assert torch.all(w >= -1e-6)
        assert torch.allclose(w.sum(-1), torch.ones(2), atol=1e-4)
