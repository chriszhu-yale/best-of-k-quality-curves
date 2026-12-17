"""Numbers for the worked example of Section 4.1 and Table 30.

Example: M = 1,000 pools of L = 256 responses (256,000 responses).
All radii are the fixed-quota certificate R_n(delta) at delta = 0.05, computed with
quota_radius.py.  They hold for every outcome array and use no data.

Also reports, from the SAL arrays, the share of MATH500 pools (Llama 1B, L = 2048) that
contain a correct response, next to the accuracy of the PRM-selected response.
"""
from pathlib import Path
import json
import math
import numpy as np
from datasets import datasets
from selection_weights import fast_weights
from proportional_quotas import proportional_quotas
from quota_radius import quota_radius

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/label_cost'


def radius(A, quotas, M, delta=0.05):
    return float(quota_radius(A, np.asarray(quotas), M, delta)['radius'])


def main():
    out = {}
    M, L, delta = 1000, 256, 0.05
    A = fast_weights(L); b = A.max(0); B = float(b.sum()); qenv = b / B
    print(f'B_L = {B:.4f} at L = {L}')
    rows = []
    for n in (2048, 4096, 8192, 16384):
        quo = proportional_quotas(qenv, n, M)
        re = radius(A, quo, M)
        ru = radius(A, proportional_quotas(np.full(L, 1 / L), n, M), M)
        rows.append(dict(n=n, share=n / (M * L), envelope=re, uniform=ru, top_quota=int(quo[-1]),
                         top8_share=float(quo[-8:].sum() / n), bottom_half_share=float(quo[:L // 2].sum() / n),
                         quotas_from_top=[int(x) for x in quo[::-1][:6]]))
        print(f"n={n:6d} ({100*n/(M*L):.2f}% of responses)  Envelope R_n(.05)={re:.4f}   Uniform quotas R_n(.05)={ru:.4f}   "
              f"quotas from the top rank: {[int(x) for x in quo[::-1][:6]]}  top-8 share {quo[-8:].sum()/n:.3f}  bottom-half share {quo[:L//2].sum()/n:.3f}")
    out['example_M1000_L256'] = rows
    # separate audits, one per budget on the geometric grid, sharing n labels equally; Hoeffding, simultaneous over the grid
    grid = sorted(set([2 ** j for j in range(L.bit_length())] + [L]))
    for n in (4096, 8192):
        m = n // len(grid)
        simultaneous = math.sqrt(math.log(2 * len(grid) / delta) / (2 * m))
        single = math.sqrt(math.log(2 / delta) / (2 * m))
        print(f"separate audits at {len(grid)} budgets {grid}, n={n}: {m} labels each; Hoeffding radius {single:.4f} per budget, {simultaneous:.4f} simultaneous over the {len(grid)} budgets")
        out[f'separate_audits_n{n}'] = dict(grid=grid, labels_each=m, radius_single=single, radius_simultaneous=simultaneous)
    # one budget alone at the same Hoeffding level
    out['one_budget_alone'] = []
    for eps in (0.027, 0.043):
        labels = math.ceil(math.log(2 / delta) / (2 * eps ** 2))
        print(f"one budget alone, Hoeffding at 95%: error {eps} needs {labels} labels")
        out['one_budget_alone'].append(dict(error=eps, labels=labels))

    (_, Y), = datasets('2048')      # outcomes, 500 pools x 2048 ranks, last column = highest judge score
    res = dict(pools=int(Y.shape[0]), random_response=float(Y.mean()), selected_by_judge=float(Y[:, -1].mean()),
               pool_contains_correct=float((Y.max(1) > 0).mean()))
    out['sal_llama1b_math500_L2048'] = res
    print('MATH500, Llama 1B, L=2048:', {a: (round(100 * v, 2) if isinstance(v, float) else v) for a, v in res.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'worked_example.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
