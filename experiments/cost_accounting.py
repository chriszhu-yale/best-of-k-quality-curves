"""Label cost relative to generation and scoring (Table 31): deterministic arithmetic.

For Envelope quotas (Algorithm 2) this script reports, for each audit design used in
the paper, the share of the corpus responses that receive a label and the expected
number of inputs that receive at least one label,
    E[U] = M * (1 - prod_r (1 - n_r / M)),
the occupancy formula for independent uniform subsets within ranks.  It then
evaluates the total-cost ratio
    (c_g + 1) / (c_g + n / (M L))
between labelling every response and auditing with n labels, when generating and
scoring one response costs c_g labels and the whole corpus is generated in both cases.
No outcome labels are used.
"""
from pathlib import Path
import json
import numpy as np
from selection_weights import fast_weights
from proportional_quotas import proportional_quotas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/label_cost'
DESIGNS = [  # (label, M, L, n)
    ('PPE, n=512', 512, 32, 512),
    ('SummEval, n=512', 100, 16, 512),
    ('WMT22 en-de, n=512', 1315, 14, 512),
    ('WMT22 zh-en, n=512', 1875, 14, 512),
    ('MATH500 audit split, L=1024, n=2L', 250, 1024, 2048),
    ('MATH500 audit split, L=1024, n=8L', 250, 1024, 8192),
    ('MATH500 audit split, L=2048, n=2L', 250, 2048, 4096),
    ('MATH500 audit split, L=2048, n=8L', 250, 2048, 16384),
    ('GSM8K audit split, L=1024, n=2L', 659, 1024, 2048),
    ('GSM8K audit split, L=1024, n=8L', 659, 1024, 8192),
]
CG = [0.001, 0.01, 0.1, 1.0]


def main():
    rows = []
    env = {}
    for label, M, L, n in DESIGNS:
        if L not in env:
            A = fast_weights(L)
            b = A.max(0)
            env[L] = b / b.sum()
        q = proportional_quotas(env[L], n, M)
        share = n / (M * L)
        opened = M * (1 - np.prod(1 - q / M))
        row = dict(design=label, M=M, L=L, n=n, share_labelled=share, top_rank_quota=int(q[-1]),
                   smallest_quota=int(q.min()), expected_inputs_opened=float(opened),
                   fraction_inputs_opened=float(opened / M),
                   cost_ratio={str(c): (c + 1) / (c + share) for c in CG})
        rows.append(row)
        print(f"{label:36s} share={100*share:6.2f}%  top quota={q[-1]:4d}/{M:<4d}  inputs opened={opened:7.1f}/{M}  "
              + '  '.join(f"c_g={c}: {(c+1)/(c+share):6.1f}x" for c in CG))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'cost_accounting.json').write_text(json.dumps(dict(c_g=CG, rows=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
