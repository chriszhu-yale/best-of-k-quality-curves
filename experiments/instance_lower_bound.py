"""Numerical checks for the variance-dependent lower bound of Appendix J.

Statement checked.  Rank oracle with arbitrary distributions P_r on [0,1], means mu_r,
variances s2_r (not all zero).  V*(s2) = inf_q max_k sum_r a_kr^2 s2_r / q_r.
For an (eps, delta)-accurate audit, delta <= 1/8 and 0 < eps < V*/(8 B_L),
        E_P[tau] >= V*(s2) * log(1/delta) / (12 eps^2).

The proof is a chain of inequalities that holds for EVERY vector of expected query
counts nbar_r = nbar * q_r.  This script checks each link on many random instances
(Bernoulli laws and discrete laws with several atoms in [0,1]) and random q
(including q with zero entries and point masses):

  (1) lambda_r <= 1/2, so the tilted density 1 + lambda_r (y - mu_r) lies in [1/2, 3/2];
  (2) the tilted law P'_r is a probability distribution with mean mu_r + lambda_r s2_r;
  (3) the curve moves by exactly 2 eps' at the chosen budget k;
  (4) KL(P_r || P'_r) <= lambda_r^2 s2_r, computed exactly for the discrete laws;
  (5) sum_r q_r KL(P_r || P'_r) <= 4 eps'^2 / Phi_k <= 8 eps'^2 / V*;
  (6) max_k Phi_k >= V*/2.

It also checks c0^2 J <= V*(1) <= B_L, used to compare the bound with the minimax
rate, prints V*(1)/B_L for the pool sizes of the paper, and reports the largest eps
allowed by the condition when every law is Bernoulli(1/2).
"""
from pathlib import Path
import json
import numpy as np
from selection_weights import fast_weights
from numerical_designs import minimax

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/instance_bound'
SEED = 20261110


def vstar(A, s2, tol=1e-9):
    """Upper value of V* (primal objective of the returned allocation) and its duality gap."""
    q, info = minimax(A * np.sqrt(np.maximum(s2, 1e-300)), tolerance=tol, maxiter=400)
    val = float(((A * A * s2) / q).sum(1).max())
    return val, info['relative_gap']


def random_laws(L, rng):
    """Return a list of (atoms, probabilities) describing a law on [0,1] at each rank."""
    kind = rng.choice(['bernoulli', 'bernoulli_extreme', 'discrete', 'mixed'])
    laws = []
    for _ in range(L):
        k = kind if kind != 'mixed' else rng.choice(['bernoulli', 'discrete', 'point'])
        if k == 'bernoulli':
            p = rng.uniform(0.02, 0.98)
            laws.append((np.array([0.0, 1.0]), np.array([1 - p, p])))
        elif k == 'bernoulli_extreme':
            p = rng.choice([rng.uniform(1e-4, 1e-2), rng.uniform(0.99, 0.9999), rng.uniform(0.3, 0.7)])
            laws.append((np.array([0.0, 1.0]), np.array([1 - p, p])))
        elif k == 'discrete':
            m = int(rng.integers(2, 6))
            atoms = np.sort(rng.uniform(0, 1, size=m))
            laws.append((atoms, rng.dirichlet(np.ones(m))))
        else:  # a rank whose outcome never varies
            laws.append((np.array([rng.uniform(0, 1)]), np.array([1.0])))
    return laws


def random_q(L, rng):
    kind = rng.choice(['dirichlet', 'sparse', 'point', 'top'])
    if kind == 'dirichlet':
        return rng.dirichlet(np.full(L, rng.choice([0.05, 0.3, 1.0, 5.0])))
    if kind == 'sparse':
        q = rng.dirichlet(np.ones(L))
        q[rng.random(L) < 0.6] = 0.0
        if q.sum() == 0:
            q[rng.integers(L)] = 1.0
        return q / q.sum()
    q = np.zeros(L)
    q[-1 if kind == 'top' else rng.integers(L)] = 1.0
    return q


def check_chain(L, trials, rng):
    A = fast_weights(L)
    b = A.max(0)
    B = b.sum()
    qenv = b / B
    w = dict(lam_max=0.0, mean_err=0.0, mass_err=0.0, shift_err=0.0, kl_ratio=0.0, chain_ratio=0.0,
             phi_ratio=np.inf, density_min=np.inf, density_max=0.0)
    done = 0
    while done < trials:
        laws = random_laws(L, rng)
        mu = np.array([float(a @ p) for a, p in laws])
        s2 = np.array([float(((a - m) ** 2) @ p) for (a, p), m in zip(laws, mu)])
        if s2.max() <= 0:
            continue
        V, gap = vstar(A, s2)
        if gap > 1e-6:
            continue
        done += 1
        q = random_q(L, rng)
        phi_all = ((A * A * s2) / (q + qenv)).sum(1)
        k = int(phi_all.argmax())
        phi = phi_all[k]
        w['phi_ratio'] = min(w['phi_ratio'], phi / (V / 2))                        # link (6): >= 1 (V is an upper value of V*)
        for frac in (1.0, 0.5, 0.01):
            eps_p = frac * V / (8 * B)
            lam = 2 * eps_p * A[k] / ((q + qenv) * phi)
            w['lam_max'] = max(w['lam_max'], float(lam.max()))                     # link (1): <= 1/2
            shift = 0.0
            total = 0.0
            for r, (atoms, probs) in enumerate(laws):
                dens = 1 + lam[r] * (atoms - mu[r])
                w['density_min'] = min(w['density_min'], float(dens.min()))
                w['density_max'] = max(w['density_max'], float(dens.max()))
                p2 = probs * dens
                w['mass_err'] = max(w['mass_err'], abs(float(p2.sum()) - 1))       # link (2)
                w['mean_err'] = max(w['mean_err'], abs(float(atoms @ p2) - (mu[r] + lam[r] * s2[r])))
                klr = float(-(probs * np.log1p(lam[r] * (atoms - mu[r]))).sum())   # KL(P_r || P'_r), exact
                bound = lam[r] ** 2 * s2[r]
                if bound > 1e-14:
                    w['kl_ratio'] = max(w['kl_ratio'], klr / bound)                # link (4): <= 1
                shift += A[k, r] * lam[r] * s2[r]
                total += q[r] * max(klr, 0.0)
            w['shift_err'] = max(w['shift_err'], abs(shift - 2 * eps_p) / (2 * eps_p))   # link (3)
            w['chain_ratio'] = max(w['chain_ratio'], total / (4 * eps_p ** 2 / phi))     # link (5): <= 1
    return w


def envelope_constants(L):
    A = fast_weights(L)
    b = A.max(0)
    B = float(b.sum())
    V1, gap = vstar(A, np.ones(L), tol=1e-8)
    J = 1 + int(np.floor(np.log(L) / np.log(8) + 1e-12))
    c0 = 2 / 3 - (2 / 3) ** 8
    return dict(L=L, B_L=B, Vstar_unit=V1, ratio_V_over_B=V1 / B, J=J, c0sq_J=c0 ** 2 * J,
                eps_limit_bernoulli_half=V1 / 4 / (8 * B),
                lower_ok=bool(V1 >= c0 ** 2 * J - 1e-9), upper_ok=bool(V1 <= B + 1e-9), mmv_gap=gap)


def main():
    rng = np.random.default_rng(SEED)
    out = dict(chain=[], constants=[])
    for L, trials in [(2, 500), (3, 500), (5, 400), (8, 400), (16, 300), (32, 200), (64, 80)]:
        w = check_chain(L, trials, rng)
        w.update(L=L, trials=trials)
        out['chain'].append(w)
        print(f"L={L:3d} trials={trials:4d}  max lambda={w['lam_max']:.3f}  density in [{w['density_min']:.3f},{w['density_max']:.3f}]  "
              f"|mass-1|<={w['mass_err']:.1e}  |mean err|<={w['mean_err']:.1e}  shift err<={w['shift_err']:.1e}  "
              f"max KL/(lam^2 s2)={w['kl_ratio']:.3f}  max chain={w['chain_ratio']:.3f}  min Phi/(V/2)={w['phi_ratio']:.3f}", flush=True)
        assert w['lam_max'] <= 0.5 + 1e-9 and w['density_min'] >= 0.5 - 1e-9 and w['density_max'] <= 1.5 + 1e-9
        assert w['mass_err'] < 1e-12 and w['mean_err'] < 1e-12 and w['shift_err'] < 1e-9
        assert w['kl_ratio'] <= 1 + 1e-9 and w['chain_ratio'] <= 1 + 1e-9 and w['phi_ratio'] >= 1 - 1e-6
    for L in [2, 8, 14, 16, 32, 64, 256, 1024, 2048]:
        c = envelope_constants(L)
        out['constants'].append(c)
        print(f"L={L:5d}  B_L={c['B_L']:.3f}  V*(1)={c['Vstar_unit']:.3f}  V*(1)/B_L={c['ratio_V_over_B']:.3f}  "
              f"c0^2 J={c['c0sq_J']:.3f}  largest eps allowed at Bernoulli(1/2)={c['eps_limit_bernoulli_half']:.4f}  "
              f"bounds ok={c['lower_ok'] and c['upper_ok']}", flush=True)
        assert c['lower_ok'] and c['upper_ok']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'instance_lower_bound.json').write_text(json.dumps(out, indent=2) + '\n')
    print('all checks passed')


if __name__ == '__main__':
    main()
