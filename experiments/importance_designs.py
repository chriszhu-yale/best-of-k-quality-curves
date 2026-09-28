from pathlib import Path
import json
import math
import re
from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 20260914
def rank_weights(L, ks):
    return np.array([[math.comb(r - 1, k - 1) / math.comb(L, k)
                      if r >= k else 0. for r in range(1, L + 1)] for k in ks])
def minimax_second_moment(A, moments, offsets=None):
    """Convex shared-IS design; moments=1 requires no human labels."""
    C = A ** 2 * moments[None, :]
    offsets=np.zeros(A.shape[0]) if offsets is None else np.asarray(offsets)
    L = A.shape[1]
    q0 = A.max(axis=0); q0 /= q0.sum()
    x0 = np.r_[q0, ((C / q0).sum(axis=1)-offsets).max() + 1]
    res = minimize(lambda x: x[-1], x0, method='SLSQP',
        bounds=[(1e-8, 1.)] * L + [(0., None)],
        constraints=[{'type':'eq', 'fun':lambda x:x[:-1].sum()-1},
                     {'type':'ineq', 'fun':lambda x:x[-1]-(C/x[:-1]).sum(axis=1)+offsets}],
        options={'maxiter':1500,'ftol':1e-10})
    if not res.success:
        raise RuntimeError(res.message)
    q = res.x[:-1]; q /= q.sum()
    return q
