"""Design-only simultaneous radii for fixed, independent rank quotas.

The finite-population MGF uses Serfling's bound on both the sampled and
unsampled portions. The scalar search returns its feasible upper bracket.
No labels, fitted moments, or estimated errors enter these radii.
"""
import math
import numpy as np
from scipy.special import logsumexp


def rank_factors(quotas, population):
    ns = np.asarray(quotas, dtype=float)
    if (ns.ndim != 1 or not len(ns) or not np.isfinite(ns).all()
            or not np.all(ns == np.floor(ns)) or not np.isscalar(population)
            or not np.isfinite(population) or population != int(population)
            or population < 1 or np.any(ns < 1) or np.any(ns > population)):
        raise ValueError('Require integer population >= 1 and integer quotas in [1, population].')
    M = float(population)
    return np.minimum((M - ns + 1) / (M * ns),
                      (M - ns) * (ns + 1) / (M * ns**2))


def log_tail_sum(radius, variance_proxies):
    v = np.asarray(variance_proxies, dtype=float)
    v = v[v > 0]
    if not len(v):
        return -math.inf
    return float(logsumexp(math.log(2) - 2 * radius**2 / v))


def tail_radius(variance_proxies, delta):
    v = np.asarray(variance_proxies, dtype=float)
    if not 0 < delta < 1 or np.any(v < 0) or not np.isfinite(v).all():
        raise ValueError('Require 0 < delta < 1 and finite nonnegative proxies.')
    v = v[v > 0]
    if not len(v):
        return 0.0
    log_delta = math.log(delta)
    hi = math.sqrt(float(v.max()) / 2 * math.log(2 * len(v) / delta))
    hi = np.nextafter(hi, math.inf)
    while log_tail_sum(hi, v) > log_delta:
        hi = np.nextafter(hi * (1 + 1e-12), math.inf)
    lo = 0.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if mid == lo or mid == hi:
            break
        if log_tail_sum(mid, v) <= log_delta:
            hi = mid
        else:
            lo = mid
    # Small outward margin, including tolerance for floating-point coefficients.
    return float(np.nextafter(hi * (1 + 1e-12), math.inf))


def quota_radius(A, quotas, population, delta=.05):
    """A must be the square best-of-k rank selection matrix for k=1,...,L."""
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or not np.isfinite(A).all() or np.any(A < 0):
        raise ValueError('Require nonnegative finite selection coefficients.')
    if not np.allclose(A.sum(axis=1), 1, atol=1e-12, rtol=0):
        raise ValueError('Each selection row must sum to one.')
    L = A.shape[0]
    if A.shape[1] != L or not np.allclose(A[:, -1], np.arange(1, L+1)/L, atol=1e-12, rtol=0):
        raise ValueError('Require the best-of-k selection matrix for all k <= L.')
    for r in range(L, 1, -1):
        expected = A[:, r-1] * np.maximum(0, (r-np.arange(1, L+1))/(r-1))
        if not np.allclose(A[:, r-2], expected, atol=1e-12, rtol=0):
            raise ValueError('Coefficients do not match the best-of-k selection law.')
    h = rank_factors(quotas, population)
    if len(h) != A.shape[1]:
        raise ValueError('Quotas and coefficient columns must agree.')
    b = A.max(axis=0)
    B = float(b.sum())
    kappa = float(np.max(b * h))
    V = (A * A) @ h
    direct = tail_radius(V, delta)
    geometric = math.sqrt(2 * kappa * math.log(384 * B / delta))
    geometric = float(np.nextafter(geometric * (1 + 1e-12), math.inf)) if kappa else 0.0
    return dict(radius=min(1.0, direct, geometric), direct=direct,
                geometric=geometric, B=B, kappa=kappa, h=h, V=V)
