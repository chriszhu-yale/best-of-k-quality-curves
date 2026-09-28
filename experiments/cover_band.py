"""Deterministic finite-cover confidence radius for fixed-quota curve errors.

Uses exact sub-Gaussian increment proxies, without labels or fitted variances.
The chosen cover is fixed before sampling. The explicit multiscale radius is
included as a rate-preserving alternative. No claim of global cover optimality.
"""
import numpy as np


def serfling_proxy(quotas, M):
    n=np.asarray(quotas,float)
    return np.minimum((M-n+1)/(M*n),(M-n)*(n+1)/(M*n*n))


def tail_radius(variances, alpha):
    v = np.asarray(variances, float)
    v = v[v > 0]
    if not len(v):
        return 0.
    lo = 0.
    hi = float(np.sqrt(.5 * v.max() * np.log(2 * len(v) / alpha))) * (1+1e-12)
    for _ in range(64):
        mid = (lo+hi)/2
        if np.sum(2*np.exp(-2*mid**2/v)) <= alpha:
            hi = mid
        else:
            lo = mid
    return np.nextafter(hi, np.inf)


def _cover_risk(radius, root_v, edge_v, owner, alpha, return_thresholds=False):
    """Minimize the union bound over anchor thresholds at a fixed radius.

On the necessary per-term-alpha domain every exponential is convex, and
the one-dimensional objective for each anchor has increasing derivative.
All-zero deterministic edges contribute no tail probability.
"""
    a = len(root_v)
    pos = root_v > 0
    emask = edge_v > 0
    ev, ow = edge_v[emask], owner[emask]
    vmax = np.zeros(a)
    np.maximum.at(vmax, ow, ev)
    lower = np.sqrt(.5*root_v*np.log(2/alpha))
    upper = radius - np.sqrt(.5*vmax*np.log(2/alpha))
    lower[~pos] = 0.
    upper[~pos] = 0.
    if np.any(upper[pos] < lower[pos]):
        return (np.inf, None) if return_thresholds else np.inf
    if np.any((~pos) & (radius < np.sqrt(.5*vmax*np.log(2/alpha)))):
        return (np.inf, None) if return_thresholds else np.inf
    for _ in range(48):
        x = (lower+upper)/2
        grad = np.zeros(a)
        grad[pos] = -8*x[pos]/root_v[pos]*np.exp(-2*x[pos]**2/root_v[pos])
        y = radius-x[ow]
        grad += np.bincount(ow, weights=8*y/ev*np.exp(-2*y*y/ev), minlength=a)
        lower = np.where((grad < 0) & pos, x, lower)
        upper = np.where((grad >= 0) & pos, x, upper)
    x = (lower+upper)/2
    risk = float(np.sum(2*np.exp(-2*x[pos]**2/root_v[pos]))
                 + np.sum(2*np.exp(-2*(radius-x[ow])**2/ev)))
    return (risk, x) if return_thresholds else risk


def cover_radius(A, quotas, M, alpha=.05, max_anchors=256):
    ns = np.asarray(quotas, float)
    assert np.all(ns >= 1) and np.all(ns <= M) and 0 < alpha < 1
    h0 = np.minimum(1/ns, (M-ns)/ns**2)
    h = serfling_proxy(ns,M)
    b = A.max(0)
    B = float(b.sum())
    kappa = float(np.max(b*h0))
    if kappa == 0:
        return dict(radius=0., method='census', anchors=0, alpha=alpha)
    F = A*np.sqrt(h)
    v = np.sum(F*F, axis=1)
    # Real-arithmetic definitions are in the proof. A small outward margin
    # protects the floating-point squared-distance computations below.
    margin = 64*np.finfo(float).eps*max(float(v.max()), np.finfo(float).tiny)
    v = np.where(v > 0, v+margin, 0.)
    old = float(np.sqrt(2*kappa*np.log(384*B/alpha)))
    star = tail_radius(v, alpha)
    result = dict(radius=min(old, star), method='multiscale' if old < star else 'direct',
                  anchors=0, alpha=alpha, multiscale_radius=old, direct_radius=star,
                  hoeffding_max_radius=float(np.sqrt(.5*v.max()*np.log(2*len(v)/alpha))))
    # Index 0 is a free deterministic anchor X_0=0.
    centers = [-1]
    root_v = [0.]
    nearest = v.copy()
    owner = np.zeros(len(v), int)
    candidates = set([1, 2, 4, 8, 16, 32, 64, 128, 256, len(v)])
    for size in range(1, min(max_anchors, len(v))+1):
        c = int(np.argmax(nearest))
        if nearest[c] == 0:
            break
        centers.append(c)
        root_v.append(v[c])
        dv = np.sum((F-F[c])**2, axis=1)
        dv = np.where(dv > 0, dv+margin, 0.)
        improve = dv < nearest
        nearest[improve] = dv[improve]
        owner[improve] = size
        if size not in candidates:
            continue
        rv = np.asarray(root_v)
        upper = result['radius']
        if _cover_risk(upper, rv, nearest, owner, alpha) > alpha:
            continue
        lower = 0.
        for _ in range(48):
            mid = (lower+upper)/2
            if _cover_risk(mid, rv, nearest, owner, alpha) <= alpha:
                upper = mid
            else:
                lower = mid
        upper = np.nextafter(upper*(1+1e-12), np.inf)
        risk, thresholds = _cover_risk(upper, rv, nearest, owner, alpha, True)
        assert risk <= alpha*(1+1e-10)
        if upper >= result['radius']*(1-1e-10):
            continue
        result.update(radius=float(upper), method='cover', anchors=size,
                      risk=float(risk), center_indices=centers,
                      thresholds=thresholds.tolist())
    return result
