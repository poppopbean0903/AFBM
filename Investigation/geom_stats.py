# coding=utf-8
"""Statistics helpers for the MoE geometry analyses.

Token-level rows are NOT independent: many tokens share a sequence (seq_id). Every
uncertainty / cross-validation routine here therefore uses seq_id as the sampling /
grouping unit (cluster bootstrap, grouped K-fold). numpy-first; sklearn is optional
and only used as a convenience when available.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# correlations
# --------------------------------------------------------------------------- #
def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties shared) — matches Spearman's tie handling."""
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1)
    # average ties
    sa = a[order]
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    ar, br = _rankdata(a[m]), _rankdata(b[m])
    if ar.std() == 0 or br.std() == 0:
        return float("nan")
    return float(np.corrcoef(ar, br)[0, 1])


# --------------------------------------------------------------------------- #
# seq_id cluster bootstrap
# --------------------------------------------------------------------------- #
def _group_index(groups: np.ndarray) -> Dict[int, np.ndarray]:
    idx: Dict[int, List[int]] = {}
    for i, g in enumerate(groups):
        idx.setdefault(int(g), []).append(i)
    return {g: np.asarray(v) for g, v in idx.items()}


def seq_bootstrap_ci(
    stat_fn: Callable[[np.ndarray], float],
    arrays: Tuple[np.ndarray, ...],
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Cluster bootstrap CI resampling whole seq_id clusters with replacement.

    stat_fn takes the resampled arrays (in the same order as `arrays`) and returns a
    scalar. Returns (point_estimate, lo, hi) at the (1-alpha) level.
    """
    arrays = tuple(np.asarray(a) for a in arrays)
    groups = np.asarray(groups)
    gidx = _group_index(groups)
    gkeys = np.array(list(gidx.keys()))
    point = stat_fn(*arrays)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        chosen = rng.choice(gkeys, size=len(gkeys), replace=True)
        sel = np.concatenate([gidx[int(g)] for g in chosen])
        stats[b] = stat_fn(*(a[sel] for a in arrays))
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return float(point), float("nan"), float("nan")
    lo = float(np.quantile(stats, alpha / 2))
    hi = float(np.quantile(stats, 1 - alpha / 2))
    return float(point), lo, hi


def mean_stat(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if x.size else float("nan")


# --------------------------------------------------------------------------- #
# grouped K-fold CV (group = seq_id)
# --------------------------------------------------------------------------- #
def group_kfold_indices(groups: np.ndarray, k: int = 5, seed: int = 0):
    """Yield (train_idx, test_idx) with whole seq_id clusters held out per fold."""
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, k)
    for f in folds:
        test_groups = set(int(x) for x in f)
        test_mask = np.array([int(g) in test_groups for g in groups])
        yield np.where(~test_mask)[0], np.where(test_mask)[0]


def _ols_fit_predict(Xtr, ytr, Xte):
    """Closed-form OLS with intercept (ridge-regularized for stability)."""
    Xtr = np.column_stack([np.ones(len(Xtr)), Xtr])
    Xte = np.column_stack([np.ones(len(Xte)), Xte])
    lam = 1e-6
    A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
    beta = np.linalg.solve(A, Xtr.T @ ytr)
    return Xte @ beta


def ols_cv_r2_mae(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                  k: int = 5, seed: int = 0) -> Dict[str, float]:
    """Group K-fold CV R^2 / MAE for a linear model. X [N,P], standardized per fold."""
    X = np.asarray(X, float).reshape(len(y), -1)
    y = np.asarray(y, float)
    preds = np.full(len(y), np.nan)
    for tr, te in group_kfold_indices(groups, k, seed):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd = np.where(sd > 0, sd, 1.0)
        preds[te] = _ols_fit_predict((X[tr] - mu) / sd, y[tr], (X[te] - mu) / sd)
    m = np.isfinite(preds)
    resid = y[m] - preds[m]
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y[m] - y[m].mean()) ** 2)) or 1.0
    return {"cv_r2": 1.0 - ss_res / ss_tot, "cv_mae": float(np.mean(np.abs(resid)))}


# --------------------------------------------------------------------------- #
# AUROC + logistic (group K-fold)
# --------------------------------------------------------------------------- #
def auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U). y_true in {0,1}."""
    y_true = np.asarray(y_true).astype(int)
    score = np.asarray(score, float)
    m = np.isfinite(score)
    y_true, score = y_true[m], score[m]
    pos = score[y_true == 1]
    neg = score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = _rankdata(score)
    r_pos = r[y_true == 1].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _logistic_fit(X, y, iters: int = 200, lr: float = 0.1, lam: float = 1e-3):
    """Tiny L2 logistic regression (gradient descent) — sklearn-free fallback."""
    Xb = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xb @ w, -30, 30)))
        grad = Xb.T @ (p - y) / len(y) + lam * w
        w -= lr * grad
    return w


def logistic_cv_auroc(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                      k: int = 5, seed: int = 0) -> float:
    """Group K-fold out-of-fold AUROC for predicting binary y from X."""
    X = np.asarray(X, float).reshape(len(y), -1)
    y = np.asarray(y, float)
    scores = np.full(len(y), np.nan)
    for tr, te in group_kfold_indices(groups, k, seed):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd = np.where(sd > 0, sd, 1.0)
        w = _logistic_fit((X[tr] - mu) / sd, y[tr])
        Xte = np.column_stack([np.ones(len(te)), (X[te] - mu) / sd])
        scores[te] = Xte @ w
    return auroc(y, scores)
