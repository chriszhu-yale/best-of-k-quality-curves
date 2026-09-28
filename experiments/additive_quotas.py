from pathlib import Path
import argparse
import json
import csv
import numpy as np
from scipy.optimize import minimize
from corpus_utils import cases, seed_for, metrics
from importance_designs import rank_weights
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/additive_quotas'
def quotas(weights, budget, caps):
    """Positive integer capped proportional quotas, with stable rounding.

    Allocate one per stratum, then distribute the residual in proportion to
    weights, saturating caps. Accepts a batch of weights for adaptive pilots.
    """
    w = np.atleast_2d(np.asarray(weights, float))
    cap = np.broadcast_to(np.asarray(caps, int), w.shape)
    assert np.all(w > 0) and w.shape[1] <= budget <= cap[0].sum()
    x = np.ones_like(w)
    for _ in range(w.shape[1] + 1):
        gap = budget - x.sum(1)
        active = x < cap - 1e-10
        ww = w * active
        den = ww.sum(1)
        add = np.divide(gap[:, None] * ww, den[:, None],
                        out=np.zeros_like(w), where=den[:, None] > 0)
        x += np.minimum(add, cap - x)
        if np.max(budget - x.sum(1)) < 1e-8:
            break
    n = np.floor(x + 1e-10).astype(int)
    remain = budget - n.sum(1)
    frac = np.where(n < cap, x - n, -np.inf)
    order = np.argsort(-frac, axis=1, kind='stable')
    for j in range(w.shape[1]):
        rows = np.flatnonzero(remain > j)
        n[rows, order[rows, j]] += 1
    assert np.all(n.sum(1) == budget) and np.all((1 <= n) & (n <= cap))
    return n[0] if np.ndim(weights) == 1 else n
def finite_minimax(A, M, budget):
    """Numerical continuous min-max finite-population variance design.

    Objective omits only a common variance bound. Rounding preserves budget and
    caps. The solver is a numerical comparator, not an optimality certificate.
    """
    L = A.shape[1]
    if budget == M * L:
        return np.full(L, M), {'success': True, 'objective': 0.0}
    C = A ** 2
    offset = budget / M * C.sum(1)
    n0 = quotas(A.max(0), budget, M).astype(float)
    def values(n):
        return budget * (C @ (1 / n)) - offset
    def constraints(x):
        return x[-1] - values(x[:-1])
    def jac(x):
        return np.column_stack((budget * C / x[:-1] ** 2, np.ones(L)))
    res = minimize(lambda x: x[-1], np.r_[n0, values(n0).max()],
        jac=lambda x: np.r_[np.zeros(L), 1.0], method='SLSQP',
        bounds=[(1, M)] * L + [(0, None)],
        constraints=[{'type': 'eq', 'fun': lambda x: x[:-1].sum() / budget - 1,
                      'jac': lambda x: np.r_[np.ones(L) / budget, 0.]},
                     {'type': 'ineq', 'fun': constraints, 'jac': jac}],
        options={'maxiter': 1500, 'ftol': 1e-10})
    assert res.success, res.message
    x = np.clip(res.x[:-1], 1, M)
    n = np.floor(x + 1e-8).astype(int)
    order = np.argsort(-(x - n), kind='stable')
    for r in order:
        if n.sum() == budget:
            break
        if n[r] < M:
            n[r] += 1
    assert n.sum() == budget and np.all((n >= 1) & (n <= M))
    return n, {'success': bool(res.success), 'objective': float(res.fun),
               'max_constraint_violation': float(max(0, -constraints(res.x).min()))}
