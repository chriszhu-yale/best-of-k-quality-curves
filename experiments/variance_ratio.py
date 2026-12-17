"""Variance-dependent value V*(s2) of each corpus relative to its largest value (Table 26).

For rank variances s2_r, an allocation q with n*q_r labels at rank r gives the
fixed-quota estimator variance V_k(q; s2)/n at budget k, where
    V_k(q; s2) = sum_r a_kr^2 s2_r / q_r        (finite-population factor ignored).
V*(s2) = min_q max_k V_k(q; s2) is the best worst-budget value (Appendix J).

For each corpus this script takes the rank variances from the complete labels and reports
    scale = V*(s2) / V*(1/4),
the value of the corpus relative to its largest value over [0,1]-valued outcomes
(variance 1/4 at every rank).  Complete labels are used only to compute the variances;
no audit is simulated.
"""
from pathlib import Path
import json
import numpy as np
from datasets import datasets
from selection_weights import fast_weights
from numerical_designs import minimax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/instance_bound'


def settings():
    # PPE and SummEval, then WMT22, then SAL at the two large pool sizes.
    for name, Y in datasets('existing'):
        if name.startswith(('PPE_', 'SummEval_')):
            yield name, Y
    yield from datasets('wmt')
    for L in (1024, 2048):
        yield from datasets(str(L))


def main():
    cache = {}
    rows = []
    for name, Y in settings():
        M, L = Y.shape
        if L not in cache:
            A = fast_weights(L)
            q1, _ = minimax(A, tolerance=1e-7, maxiter=400)
            cache[L] = (A, float(((A * A) / q1).sum(1).max()))
        A, V1 = cache[L]
        s2 = Y.var(0)                      # population variance of the outcomes at each rank
        s2f = np.maximum(s2, 1e-12)
        qopt, info = minimax(A * np.sqrt(s2f), tolerance=1e-7, maxiter=400)
        Vopt = float(((A * A * s2f) / qopt).sum(1).max())
        row = dict(case=name, M=M, L=L, mean_rank_variance=float(s2.mean()), min_rank_variance=float(s2.min()),
                   max_rank_variance=float(s2.max()), Vstar=Vopt, scale=float(Vopt / (V1 / 4)),
                   relative_gap=float(info['relative_gap']))
        rows.append(row)
        print(f"{name:42s} L={L:5d} mean s2={row['mean_rank_variance']:.3f}  V*={Vopt:.3f}  V*/V*(1/4)={row['scale']:.4f}", flush=True)
    groups = {}
    for g in ['PPE', 'SummEval', 'WMT22', 'SAL_1024', 'SAL_2048']:
        rr = [r for r in rows if r['case'] == g or r['case'].startswith(g + '_')]
        if rr:
            groups[g] = dict(settings=len(rr), scale_min=min(r['scale'] for r in rr), scale_max=max(r['scale'] for r in rr))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'variance_ratio.json').write_text(json.dumps(dict(groups=groups, rows=rows), indent=2) + '\n')
    for g, v in groups.items():
        print(g, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})


if __name__ == '__main__':
    main()
