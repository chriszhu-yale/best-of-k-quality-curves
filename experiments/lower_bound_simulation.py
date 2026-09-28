"""Retained balanced-sign diagnostic for the original base-16 construction.

Targets are theta_L and the known binomial-budget mixtures psi_j. This
simulation checks recovery of the construction's coordinates. It does not
estimate a minimax rate or assess all L curve coordinates. Its independent
threshold decoder differs from the current base-8 sequential decoder checked
by sequential_lower_bound.py; the original simulation records are preserved.
"""
from pathlib import Path
from math import log
import hashlib
import json

import numpy as np
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/theory'
TABLE = ROOT / 'artifacts/tables/lower_bound_simulation.tex'


def seed_for(key):
    return json.loads((ROOT/'configs/lower_simulation_seeds.json').read_text())[key]


def int_log(n, base):
    count = 0
    while n >= base:
        n //= base
        count += 1
    return count


def envelope(L):
    r = np.arange(1, L + 1)
    k = np.minimum(L, (L + 1) // (L - r + 1))
    log_b = (gammaln(r) - gammaln(k) - gammaln(r-k+1)
             - gammaln(L+1) + gammaln(k+1) + gammaln(L-k+1))
    b = np.exp(log_b)
    assert np.all(b > 0) and abs(b[-1] - 1) < 1e-10
    return b / b.sum(), float(b.sum())


def construction(L):
    m = int_log(L, 16)
    J = 1 + m
    D = np.arange(L-1, -1, -1)
    masks = [D == 0]
    weights = [np.array(masks[0], dtype=float)]
    for j in range(m):
        d = 16 ** j
        mask = (d <= D) & (D < 16*d)
        masks.append(mask)
        log_x = -log(16) / (15*d)
        weights.append(-np.expm1(log_x) * np.exp(log_x * D))
    masks, weights = np.asarray(masks), np.asarray(weights)
    mass = weights @ masks.T
    assert np.array_equal(masks.sum(0), np.ones(L))  # chosen L are powers of 16
    assert abs(mass[0, 0] - 1) < 1e-13
    assert np.max(abs(np.diag(mass)[1:] - 15/16 * 16**(-1/15))) < 1e-12
    return J, masks, weights, mass


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    reps = 2000
    amplitude, epsilon = .1, .05
    records, raw, designs = [], {}, {}
    for L in [256, 4096]:
        J, masks, W, mass = construction(L)
        q_env, B = envelope(L)
        # All patterns have exactly equal representation, independent of errors.
        signs = 2*((np.arange(reps)[:, None] // (2**np.arange(J))) % 2)-1
        assert len(np.unique(signs, axis=0)) == 2**J
        assert np.all(np.unique(signs, axis=0, return_counts=True)[1] == reps//2**J)
        true = .5 + amplitude * signs @ mass.T
        assert np.min(signs * (true-.5)) > epsilon
        raw[f'L{L}_signs'] = signs
        raw[f'L{L}_truth'] = true
        designs[str(L)] = dict(J=J, B=B, masks=masks.tolist(),
                              target_weights=W.tolist(), q_envelope=q_env.tolist(),
                              interval_masses=mass.tolist())
        for T in [512, 2048, 8192]:
            for method, q in [('uniform', np.full(L, 1/L)), ('envelope', q_env)]:
                seed = seed_for(f'lower_{L}_{T}_{method}')
                rng = np.random.default_rng(seed)
                estimate = np.empty((reps, J))
                # At a fixed sign pattern, aggregate the iid (rank, outcome)
                # sequence with a multinomial draw; exactly the same experiment.
                for pattern in range(2**J):
                    ix = np.arange(pattern, reps, 2**J)
                    s = signs[pattern]
                    mu = .5 + amplitude * (s @ masks)
                    probs = np.concatenate((q*(1-mu), q*mu))
                    assert abs(probs.sum() - 1) < 1e-13
                    counts = rng.multinomial(T, probs, size=len(ix))
                    centered_rank_sums = (counts[:, L:] - counts[:, :L]) / 2
                    estimate[ix] = .5 + (centered_rank_sums @ (W/q).T) / T
                errors = np.max(abs(estimate-true), axis=1)
                success = np.all((estimate > .5) == (signs > 0), axis=1)
                accuracy = errors <= epsilon
                assert np.all(success[accuracy])
                row = dict(L=L, J=J, B=B, T=T, method=method,
                           replications=reps, seed=seed,
                           mean_mixed_max_error=float(errors.mean()),
                           mean_error_mc_se=float(errors.std(ddof=1)/np.sqrt(reps)),
                           all_sign_recovery=float(success.mean()),
                           simultaneous_mixed_accuracy=float(accuracy.mean()),
                           epsilon=epsilon, amplitude=amplitude,
                           patterns=2**J, replications_per_pattern=reps//2**J)
                records.append(row)
                raw[f'L{L}_T{T}_{method}_estimates'] = estimate
                raw[f'L{L}_T{T}_{method}_errors'] = errors
                print(f'L={L}, T={T}, {method}: mean error={errors.mean():.4f}', flush=True)
    np.savez_compressed(OUT/'lower_simulation_raw.npz', **raw)
    raw_hash = hashlib.sha256((OUT/'lower_simulation_raw.npz').read_bytes()).hexdigest()
    result = dict(protocol='independent oracle queries; multinomial rank/outcome draws',
                  estimand='theta_L and J-1 binomial-budget-mixture targets psi_j',
                  sign_assignment='every pattern exactly equally frequent',
                  amplitude=amplitude, epsilon=epsilon, replications=reps,
                  raw_sha256=raw_hash, designs=designs, rows=records,
                  limitation='This diagnostic does not evaluate all curve coordinates or verify a worst-case lower bound.')
    (OUT/'lower_simulation.json').write_text(json.dumps(result, indent=2)+'\n')
    lines = [r'\begin{tabular}{rrlrrr}\toprule',
             r'$L$ & Queries $T$ & Allocation & Error & All signs (\%) & $\varepsilon$-accuracy (\%)\\\midrule']
    for row in records:
        lines.append(f"{row['L']:,} & {row['T']:,} & {row['method'].title()} & "
                     f"{row['mean_mixed_max_error']:.4f} & {100*row['all_sign_recovery']:.2f} & "
                     f"{100*row['simultaneous_mixed_accuracy']:.2f}" + r'\\')
    lines.append(r'\bottomrule\end{tabular}')
    TABLE.write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(rows=len(records), output=str(OUT.relative_to(ROOT)),
                          table=str(TABLE.relative_to(ROOT))), indent=2))


if __name__ == '__main__':
    run()
