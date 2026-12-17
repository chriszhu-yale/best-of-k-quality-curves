"""Distinct-label audits of the small pools at label budgets 2L, 4L and 8L (Table 32).

Table 2 uses n = 512 for the small pools (PPE, SummEval, WMT22) and n = 2L for the
large ones.  This script reruns the fixed-quota comparison of Table 2 on the small
pools at budgets that are multiples of the pool size, so that every collection can
be read on the same relative scale.

Protocol.  Identical to audit_benchmarks.py (fixed-quota branch),
allocation_comparison.py (finite Grid-mixture) and pool_comparison.py (Whole-pool):
  * proportional Envelope-style quotas (Algorithm 2) for every explicit allocation
    and for GW; finite-population MMV re-optimised for each (n, M) and rounded;
  * independent uniform permutations within ranks, shared by all rank allocations
    (paired audits), batches of 20, 1,000 replications;
  * estimator sum_r a_kr * (mean of the first n_r outcomes at rank r);
  * metric: max_k |estimate_k - truth_k|.

Seeds.  Where configs/random_seeds.json already has a stream for (setting, n) that
stream is used, so those cells replay stored results exactly.  The remaining
(setting, n) pairs use the streams fixed in configs/small_pool_seeds.json under the
key `small_pool_quota_{setting}_{n}`; Whole-pool uses `whole_pool_{setting}_{n}`.

Validation.  Before the budgets 2L, 4L and 8L are run, every setting is replayed at
n = 512 and compared with the stored results behind Table 2 (tolerance 1e-12).
Cells of Table 32 that coincide with stored budgets (n = 128 or 256) are
compared in the same way.
"""
from pathlib import Path
import json
import numpy as np
from datasets import datasets
from selection_weights import fast_weights
from proportional_quotas import proportional_quotas
from numerical_designs import minimax, round_quotas
from fixed_seeds import seed_for, _SEEDS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/small_pool_budgets'
POOL_SEEDS = json.loads((ROOT / 'configs/small_pool_seeds.json').read_text())
REPS = 1000
RANK_METHODS = ['uniform', 'target_mixture', 'geometric_grid', 'harmonic',
                'generic_minimax', 'gaussian_width', 'envelope']
ORDER = ['whole_pool', 'uniform', 'target_mixture', 'geometric_grid', 'harmonic',
         'generic_minimax', 'gaussian_width', 'envelope']
LABEL = dict(whole_pool='Whole-pool', uniform='Uniform', target_mixture='Target-mixture',
             geometric_grid='Grid-mixture', harmonic='Harmonic', generic_minimax='MMV',
             gaussian_width='GW', envelope='Envelope')


def load_settings():
    out = [(name, Y) for name, Y in datasets('existing') if name.startswith(('PPE_', 'SummEval_'))]
    out.extend(datasets('wmt'))
    return out


def designs(L):
    A = fast_weights(L)
    raw = json.loads((ROOT / f'results/audits/designs_{L}.json').read_text())
    qs = {m: np.array(q) for m, q in raw['q'].items()}
    grid = sorted(set([2 ** j for j in range(L.bit_length())] + [L]))
    qs['geometric_grid'] = A[np.array(grid) - 1].mean(0)
    for m in RANK_METHODS:
        if m != 'generic_minimax':
            assert (qs[m] > 0).all() and abs(qs[m].sum() - 1) < 1e-12
    return A, qs


def quota_seed(name, n):
    key = f'audit_quota_{name}_{n}'
    if key in _SEEDS:
        return _SEEDS[key], key, 'registered'
    key = f'small_pool_quota_{name}_{n}'
    return POOL_SEEDS[key], key, 'small_pool_seeds'


def rank_audits(name, Y, A, qs, n):
    """Paired fixed-quota audits for all rank allocations at label budget n."""
    M, L = Y.shape
    truth = A @ Y.mean(0)
    plan = {m: proportional_quotas(qs[m], n, M) for m in RANK_METHODS if m != 'generic_minimax'}
    x, info = minimax(A, n, M, tolerance=1e-6)
    assert info['converged'], (name, n, info)
    plan['generic_minimax'] = round_quotas(x, n, M)
    for q in plan.values():
        assert q.sum() == n and q.min() >= 1 and q.max() <= M
    seed, key, kind = quota_seed(name, n)
    rng = np.random.default_rng(seed)
    err = {m: np.empty(REPS) for m in plan}
    for start in range(0, REPS, 20):
        batch = min(20, REPS - start)
        perm = np.argsort(rng.random((L, batch, M)), axis=2)
        sample = np.take_along_axis(np.broadcast_to(Y.T[:, None, :], perm.shape), perm, 2).cumsum(2)
        for m, q in plan.items():
            est = (sample[np.arange(L), :, q - 1].T / q) @ A.T
            err[m][start:start + batch] = np.abs(est - truth).max(1)
    return err, plan, dict(seed=int(seed), seed_key=key, seed_kind=kind,
                           mmv_relative_gap=float(info['relative_gap']))


def whole_pool_audits(name, Y, A, n):
    M, L = Y.shape
    truth = A @ Y.mean(0)
    h, e = divmod(n, L)
    rng = np.random.default_rng(seed_for(f'whole_pool_{name}_{n}'))
    pool_curves = Y @ A.T
    est = np.empty((REPS, L))
    for j in range(REPS):
        ids = rng.choice(M, h + bool(e), replace=False)
        if e:
            ranks = rng.choice(L, e, replace=False)
            means = Y[ids[:h]].mean(0)
            means[ranks] = (h * means[ranks] + Y[ids[-1], ranks]) / (h + 1)
            est[j] = A @ means
        else:
            est[j] = pool_curves[ids].mean(0)
    return np.abs(est - truth).max(1)


def summary(x):
    return dict(mean=float(np.mean(x)), se=float(np.std(x, ddof=1) / np.sqrt(len(x))))


def stored_rank_means(name, n):
    """Stored fixed-quota means for (setting, n), or {} if the budget was not run."""
    path = ROOT / f'results/audits/estimation_{name}.json'
    old = json.loads(path.read_text())
    out = {r['method']: r['mean_sup_error'] for r in old['rows']
           if r['protocol'] == 'distinct' and r['m'] == n}
    grid = ROOT / f'results/allocation/finite_result_{name}.json'
    if grid.exists():
        g = json.loads(grid.read_text())
        if g['n'] == n:
            out['geometric_grid'] = g['geometric_grid']['mean']
    return out


def stored_whole_pool(name, n):
    rows = json.loads((ROOT / 'results/pool_comparison/whole_pool.json').read_text())['rows']
    for r in rows:
        if r['case'] == name and r['n'] == n:
            return r['mean_sup_error']
    return None


def collection_of(name):
    return 'PPE' if name.startswith('PPE_') else 'SummEval' if name.startswith('SummEval_') else 'WMT22'


def main():
    settings = load_settings()
    assert len(settings) == 23
    design_cache = {}
    validation = []
    rows = []
    for name, Y in settings:
        M, L = Y.shape
        if L not in design_cache:
            design_cache[L] = designs(L)
        A, qs = design_cache[L]

        # ---- replay of the stored n = 512 results behind Table 2
        err, _, _ = rank_audits(name, Y, A, qs, 512)
        stored = stored_rank_means(name, 512)
        worst = 0.0
        for m in RANK_METHODS:
            assert m in stored, (name, m)
            worst = max(worst, abs(err[m].mean() - stored[m]))
        wp = whole_pool_audits(name, Y, A, 512)
        wp_stored = stored_whole_pool(name, 512)
        assert wp_stored is not None
        worst = max(worst, abs(wp.mean() - wp_stored))
        assert worst < 1e-12, (name, worst)
        validation.append(dict(case=name, n=512, methods_checked=len(RANK_METHODS) + 1, max_abs_difference=worst))

        # ---- budgets 2L, 4L and 8L
        for mult in (2, 4, 8):
            n = mult * L
            err, plan, meta = rank_audits(name, Y, A, qs, n)
            err['whole_pool'] = whole_pool_audits(name, Y, A, n)
            stored = stored_rank_means(name, n)
            checked = 0
            worst = 0.0
            for m, v in stored.items():
                if m in err:
                    worst = max(worst, abs(err[m].mean() - v))
                    checked += 1
            if checked:
                assert meta['seed_kind'] == 'registered'
                assert worst < 1e-12, (name, n, worst)
                validation.append(dict(case=name, n=n, methods_checked=checked, max_abs_difference=worst))
            base = err['envelope']
            row = dict(case=name, collection=collection_of(name), M=M, L=L, multiple=mult, n=n,
                       replications=REPS, **meta,
                       quotas={m: q.tolist() for m, q in plan.items()},
                       methods={m: summary(err[m]) for m in ORDER},
                       paired_difference_from_envelope={m: summary(err[m] - base) for m in RANK_METHODS if m != 'envelope'},
                       stored_cells_replayed=checked)
            rows.append(row)
            print(f"{name:42s} n={n:4d}  envelope {row['methods']['envelope']['mean']:.4f}  "
                  f"uniform {row['methods']['uniform']['mean']:.4f}  seed={meta['seed_kind']}", flush=True)

    # ---- collection summaries: mean of setting means, mean of within-setting SEs (as in Table 2)
    groups = {}
    for coll in ['PPE', 'SummEval', 'WMT22']:
        for mult in (2, 4, 8):
            rr = [r for r in rows if r['collection'] == coll and r['multiple'] == mult]
            groups[f'{coll}_{mult}L'] = dict(
                settings=len(rr), n=sorted({r['n'] for r in rr}),
                methods={m: dict(mean=float(np.mean([r['methods'][m]['mean'] for r in rr])),
                                 mean_within_setting_se=float(np.mean([r['methods'][m]['se'] for r in rr])))
                         for m in ORDER})
    out = dict(description='Fixed-quota audits of the small pools at n = 2L, 4L, 8L; protocol of Table 2',
               replications=REPS, validation=validation, groups=groups, rows=rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'small_pool_budgets.json').write_text(json.dumps(out, indent=2) + '\n')

    # ---- LaTeX table
    cols = [f'{c}_{m}L' for c in ['PPE', 'SummEval', 'WMT22'] for m in (2, 4, 8)]
    lines = [r'\begin{tabular}{l' + 'r' * 9 + '}', r'\toprule',
             r' & \multicolumn{3}{c}{PPE ($L=32$)} & \multicolumn{3}{c}{SummEval ($L=16$)} & \multicolumn{3}{c}{WMT ($L=14$)} \\',
             r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}',
             r'Method & $2L$ & $4L$ & $8L$ & $2L$ & $4L$ & $8L$ & $2L$ & $4L$ & $8L$ \\', r'\midrule']
    for m in ORDER:
        cells = [f"{1e3 * groups[c]['methods'][m]['mean']:.1f} ({1e3 * groups[c]['methods'][m]['mean_within_setting_se']:.1f})" for c in cols]
        lines.append(LABEL[m] + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (OUT / 'small_pool_budgets_table.tex').write_text('\n'.join(lines) + '\n')
    print('validation cells:', len(validation), 'max difference', max(v['max_abs_difference'] for v in validation))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
