# coding=utf-8
"""Unit tests for expert_pca rows and Grassmann overlap metrics."""
from __future__ import annotations

import torch

from Investigation.analyze_subspace_overlap import linear_cka, mean_abs_cos_rows, principal_angle_metrics
from Investigation.subspace import DEF_TAG, SUBSPACE_DEFS, expert_pca_rows, orthonormal_basis


class _FakeExpert:
    def __init__(self, W):
        self.gate_proj = type("GP", (), {"weight": W})()


class _FakeMoE:
    def __init__(self, weights):
        self.experts = [_FakeExpert(W) for W in weights]


def test_subspace_defs_include_pc():
    assert "expert_pca" in SUBSPACE_DEFS
    assert DEF_TAG["expert_pca"] == "pc"


def test_expert_pca_rows_is_first_right_singular_vector():
    torch.manual_seed(0)
    W0 = torch.randn(8, 16)
    W1 = torch.randn(8, 16)
    moe = _FakeMoE([W0, W1])
    rows = expert_pca_rows(moe)
    assert rows.shape == (2, 16)
    for i, W in enumerate((W0, W1)):
        _, _, vh = torch.linalg.svd(W.float(), full_matrices=False)
        expected = vh[0] / vh[0].norm()
        # sign ambiguity
        assert torch.allclose(rows[i].abs(), expected.abs(), atol=1e-5)


def test_overlap_proj_identical_is_one():
    torch.manual_seed(1)
    A = torch.randn(10, 32)
    Q = orthonormal_basis(A)
    m = principal_angle_metrics(Q, Q)
    assert abs(m["overlap_proj"] - 1.0) < 1e-5
    assert m["d_chordal"] < 1e-5


def test_overlap_proj_orthogonal_is_near_zero():
    D, r = 64, 4
    Q1 = torch.eye(D)[:, :r]
    Q2 = torch.eye(D)[:, r : 2 * r]
    m = principal_angle_metrics(Q1, Q2)
    assert m["overlap_proj"] < 1e-6


def test_mean_abs_cos_and_cka_smoke():
    torch.manual_seed(2)
    A = torch.randn(5, 16)
    B = A + 0.01 * torch.randn_like(A)
    cos = mean_abs_cos_rows(A, B)
    assert cos["mean_abs_cos_row"] > 0.9
    assert linear_cka(A, A) > 0.99
