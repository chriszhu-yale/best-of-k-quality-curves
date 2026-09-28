"""Retained checks for the original base-16 lower-bound construction.

These checks retain the original finite selection-law identity, independent
threshold decoder, endpoints, and scalar constants.
No empirical paper result is used or changed. The current base-8 sequential
decoder is checked separately by sequential_lower_bound.py.
"""
from fractions import Fraction
from itertools import product
from math import comb, exp, log
from pathlib import Path
import json

import numpy as np
from scipy.stats import binom


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/theory"


def int_log(n, base):
    count = 0
    while n >= base:
        n //= base
        count += 1
    return count


def selection_matrix(L):
    """Independent exact-combination definition, no production routine."""
    return np.array([
        [comb(r - 1, k - 1) / comb(L, k) if r >= k else 0.
         for r in range(1, L + 1)]
        for k in range(1, L + 1)
    ])


def check_targets():
    rows = []
    # Small powers and neighboring values detect interval/end-point errors.
    for L in [2, 3, 15, 16, 17, 31, 32, 33, 255, 256, 257, 512]:
        A = selection_matrix(L)
        D = np.arange(L - 1, -1, -1)
        m = int_log(L, 16)
        bins = [D == 0]
        mixed = [A[-1]]
        max_mix_difference = 0.
        c = 15 / 16 * 16 ** (-1 / 15)
        for j in range(m):
            d = 16 ** j
            mask = (d <= D) & (D < 16 * d)
            assert mask.any() and 16 * d <= L
            bins.append(mask)
            x = exp(-log(16) / (15 * d))
            p = -np.expm1(-log(16) / (15 * d))
            w = binom.pmf(np.arange(1, L + 1), L, p)
            coeff = w @ A
            analytic_coeff = p * x ** D
            discrepancy = float(np.max(abs(coeff - analytic_coeff)))
            max_mix_difference = max(max_mix_difference, discrepancy)
            assert discrepancy < 2e-13
            assert abs(w.sum() + x ** L - 1) < 2e-13
            assert abs(analytic_coeff[mask].sum() - c) < 2e-13
            mixed.append(analytic_coeff)
        assert np.max(np.sum(bins, axis=0)) == 1
        # Exhaust all sign assignments: the decoder is uniform over the cube.
        margin = float('inf')
        epsilon = 1 / 8
        Delta = 9 / 5 * epsilon
        for signs in product([-1, 1], repeat=m + 1):
            residual = sum(Delta * sign * mask
                           for sign, mask in zip(signs, bins))
            for sign, coeff in zip(signs, mixed):
                current = float(sign * (coeff @ residual) / epsilon)
                assert current > 1
                margin = min(margin, current)
        rows.append(dict(L=L, signs=m + 1,
                         max_mixture_identity_error=max_mix_difference,
                         min_decoding_margin_in_epsilon=margin))
    return rows


def check_constants():
    # Exact rational witness for c16 > 7/9, using log(2)<7/10 and the
    # alternating cubic lower bound for exp(-x), x=14/75.
    x = Fraction(14, 75)
    c_rational = Fraction(15, 16) * (1 - x + x*x/2 - x*x*x/6)
    assert c_rational - Fraction(7, 9) == Fraction(53, 1350000)
    # Equivalent integer-power certificate, independent of floating point.
    assert 135 ** 15 > 16 * 112 ** 15
    c = 15 / 16 * 16 ** (-1 / 15)
    assert c > 7 / 9
    eps = np.geomspace(1e-10, 1 / 8, 1001)
    Delta = 9 / 5 * eps
    kl = 2 * Delta * (np.log1p(2 * Delta) - np.log1p(-2 * Delta))
    assert np.all(kl / eps**2 < 30)
    delta = np.geomspace(1e-12, 1 / 8, 1001)
    binary_kl = (1 - 2*delta) * (np.log1p(-delta) - np.log(delta))
    assert np.all(binary_kl >= (2 / 3) * np.log(1 / delta))
    # Check every integer J through 10^4 and a log-spaced large-J grid.
    j_values = np.unique(np.concatenate((np.arange(1, 10001),
                                        np.geomspace(1e4, 1e100, 1001))))
    min_bound_ratio = float('inf')
    for confidence in delta[::10]:
        h = log(1 / confidence)
        z = np.log(j_values) + h
        first = (z - log(8) - 2) / 60
        second = np.full(z.shape, h / 45)
        ratio = np.maximum(first, second) / (z / 160)
        assert ratio.min() >= 1
        min_bound_ratio = min(min_bound_ratio, float(ratio.min()))
    return dict(c16=c, decoding_margin=(9 / 5) * (2*c - 1),
                rational_mass_lower=str(c_rational),
                rational_excess_over_7_9="53/1350000",
                exact_integer_mass_certificate=True,
                max_observed_KL_over_epsilon_squared=float((kl / eps**2).max()),
                analytic_KL_coefficient=30,
                min_scalar_combination_ratio=min_bound_ratio)


def comparisons():
    delta = .05
    rows = []
    for L in [2, 14, 16, 32, 256, 1024, 2048, 4096, 15625, 65536]:
        old_j = max(1, int_log(L, 25))
        new_j = 1 + int_log(L, 16)
        old = old_j * log(old_j / delta) / 256
        new = new_j * log(new_j / delta) / 160
        rows.append(dict(L=L, old_J=old_j, new_J=new_j,
                         old_bound_times_epsilon_squared=old,
                         new_bound_times_epsilon_squared=new,
                         ratio=new / old))
    # A grid check supplements the simple analytic domination argument.
    for L in range(2, 100000):
        assert 1 + int_log(L, 16) >= max(1, int_log(L, 25))
    # At least 1.6-fold improvement follows for every delta and every L.
    return rows


def parameter_family():
    rows = []
    # Exploratory only: amplitudes near the strict decoding threshold may
    # worsen the KL constant even when the separation base is smaller.
    for base in [5, 6, 7, 8, 10, 12, 14, 16, 20, 25]:
        mass = (1 - 1/base) * base ** (-1/(base - 1))
        alpha_min = 1 / (2 * mass - 1) if mass > .5 else None
        rows.append(dict(base=base, maximal_mixed_interval_mass=mass,
                         required_amplitude_over_epsilon_strictly_above=alpha_min,
                         feasible_for_all_epsilon_le_1_8=(alpha_min is not None and alpha_min < 4)))
    return rows


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(theorem="J=1+floor(log_16 L), denominator=160",
                  assumptions="L>=2, 0<epsilon,delta<=1/8",
                  analytic_proof_required=True,
                  target_checks=check_targets(),
                  constants=check_constants(),
                  comparison_delta=.05,
                  comparisons=comparisons(),
                  parameter_family=parameter_family(),
                  all_checks_passed=True)
    (OUT / 'lower_bound_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
