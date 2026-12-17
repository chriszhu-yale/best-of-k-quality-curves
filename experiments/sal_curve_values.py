"""Reference curve of SAL Llama 1B on MATH500 (L = 2048): values quoted in Section 5.2.

Section 5.2 compares quality at k = 138, the mean candidate budget selected by Envelope
audits at n = 8L, with the peak of the reference curve, and reports the share of pools
that contain a correct response.  The reference curve uses the complete correctness
labels of all 500 problems: theta_k = sum_r a_kr * mu_r, with a_kr the selection
probabilities of the best-of-k rule.
"""
from pathlib import Path
import json
import numpy as np
from datasets import datasets
from selection_weights import fast_weights

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/sal_curve'


def main():
    (_, Y), = datasets('2048')
    M, L = Y.shape
    theta = fast_weights(L) @ Y.mean(0)
    peak_k = int(theta.argmax()) + 1
    out = {
        'M': M, 'L': L,
        'theta_1': float(theta[0]),
        'theta_138': float(theta[137]),
        'theta_L': float(theta[-1]),
        'peak_k': peak_k,
        'peak': float(theta.max()),
        'peak_minus_theta_138_points': float(100 * (theta.max() - theta[137])),
        'pools_with_a_correct_response': float((Y.max(1) > 0).mean()),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'sal_curve_values.json').write_text(json.dumps(out, indent=2) + '\n')
    for key, val in out.items():
        print(f'{key}: {val}')


if __name__ == '__main__':
    main()
