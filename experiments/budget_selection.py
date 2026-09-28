"""Question-held-out budget selection, with all label queries on calibration pools.

The plan is saved before any held-out decision results are computed. This is a
new experiment on previously studied public data, not a prospective deployment
trial. Existing paper files and numbered releases are never written here.
"""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import time
import zipfile

import numpy as np
from corpus_utils import cases, seed_for, weighted_sums, DOMAINS, RMS
from proportional_quotas import proportional_quotas
from numerical_designs import minimax, round_quotas
from selection_weights import fast_weights

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/budget_selection'
PLAN = dict(
    version=1, seed_namespace='budget',
    question_split='uniform random half for calibration, remaining half for evaluation',
    splits=100, audits_per_split=20, prices=[0., .025, .05, .1, .2], primary_price=.1,
    cost='rho * (k-1)/(L-1), in quality units; candidate-count proxy, not measured tokens or dollars',
    methods=['uniform', 'target_mixture', 'generic_minimax', 'gaussian_width', 'envelope'],
    distinct_extra_method='whole_pool',
    primary='SAL at L=256, 1024, 2048; one generator and one PRM; same 500 questions',
    secondary='All 60 PPE task x generator x judge settings, analyzed separately before averaging',
    distinct_budgets='PPE: 128 and 512; SAL: 2L and 8L',
    iid_sensitivity='SAL only, T=2L and 8L; every address query is charged',
    calibration_reference='Choose k using every calibration label; not an equal-cost competitor',
    evaluation_reference='Best utility over all k on the held-out question set, using complete labels',
    baselines_without_audit=['k=1', 'k=L'],
    selection='Smallest maximizer of estimated quality minus prespecified cost, tolerance 1e-12',
    primary_metric='Held-out utility regret, with quality and chosen candidate count reported separately',
    evaluation='Exact mean over random k-subsets via the full selection matrix; all k are evaluated',
    uncertainty='SE across 100 split-level means after averaging 20 audits; conditional resampling precision only',
    alignment='Same question split across judges in each task/generator and across SAL candidate counts',
    leakage='Split by source question; no held-out score, label, or curve enters allocation or k selection',
    prior_exposure='These public arrays were studied in earlier experiments; this is not an untouched external test set',
    inference_scope='Held-out questions within each released collection; PPE is correctness-filtered',
    reporting='Retain every planned price, budget, method, and setting; do not select favorable splits',
)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def first_max(values):
    return np.argmax(values >= values.max(axis=-1, keepdims=True) - 1e-12, axis=-1)


def select_budgets(estimates, prices):
    L = estimates.shape[-1]
    cost = np.asarray(prices)[:, None] * np.arange(L)[None, :] / (L - 1)
    return first_max(estimates[..., None, :] - cost) + 1


def quota_file(L, M, n):
    return OUT / f'design_L{L}_M{M}_n{n}.json'


def build_quota_design(L, M, n):
    path = quota_file(L, M, n)
    if path.exists():
        return json.loads(path.read_text())
    A = fast_weights(L)
    old = json.loads((ROOT / f'results/audits/designs_{L}.json').read_text())
    qs = {k: np.asarray(old['q'][k]) for k in PLAN['methods']}
    assert np.max(abs(qs['envelope'] - A.max(0)/A.max(0).sum())) < 1e-12
    ns = {k: proportional_quotas(q, n, M) for k, q in qs.items() if k != 'generic_minimax'}
    x, info = minimax(A, n, M, tolerance=1e-6)
    assert info['converged'], (L, M, n, info)
    ns['generic_minimax'] = round_quotas(x, n, M)
    result = dict(L=L, M=M, n=n, methods=PLAN['methods'],
                  quotas={k: ns[k].tolist() for k in PLAN['methods']}, finite_mmv=info,
                  source_proposals_sha256=sha(ROOT / f'results/audits/designs_{L}.json'))
    save(path, result)
    return result


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / 'experiment_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == PLAN
    else:
        save(plan_path, PLAN)
    manifest = []
    sal_ids = None

    def record(name, Y, ids, family, group, source, extra):
        idx = np.argsort(ids)
        ids = np.asarray(ids, str)[idx]
        Y = np.asarray(Y, float)[idx]
        assert len(set(ids)) == len(ids)
        assert np.isfinite(Y).all() and np.all((Y >= 0) & (Y <= 1))
        M, L = Y.shape
        budgets = [2*L, 8*L] if family == 'SAL' else [128, 512]
        assert min(budgets) >= L and max(budgets) <= (M//2)*L
        j = len(manifest)
        np.savez_compressed(OUT/f'input_{j:02}.npz', Y=Y, question_ids=ids)
        manifest.append(dict(index=j, name=name, family=family, split_group=group,
                             M=M, L=L, calibration_M=M//2, test_M=M-M//2,
                             budgets=budgets, source=source, **extra,
                             input_sha256=sha(OUT/f'input_{j:02}.npz')))
    for L in [256, 1024, 2048]:
        path = ROOT / ('results/sal_labels/sal_arrays.npz' if L == 256 else f'results/prepared/sal_{L}_arrays.npz')
        z = np.load(path)
        ids = z['unique_id'].astype(str)
        if sal_ids is None:
            sal_ids = set(ids)
        assert set(ids) == sal_ids
        record(f'SAL_{L}', z['Y'], ids, 'SAL', 'SAL_questions', str(path.relative_to(ROOT)),
               dict(generator='Llama-3.2-1B-Instruct', judge='Llama3.1-8B-PRM-Deepseek-Data',
                    domain='MATH-500', source_sha256=sha(path)))
    with zipfile.ZipFile(ROOT/'sources/ppe/data.zip') as archive:
        raw = {}
        for domain in DOMAINS:
            rows = json.loads(archive.read(f'data/{domain}_best_of_k/{RMS[0]}.json'))
            raw[domain] = {(r['question_id'], r['model_name']): r for r in rows}
        for name, _, Y, meta in cases():
            if not name.startswith('PPE_'):
                continue
            domain, judge = name[4:].split('__')
            ids = meta['prompt_ids']
            for generator in sorted({x[1] for x in ids}):
                ix = [j for j, (_, g) in enumerate(ids) if g == generator]
                question_ids = []
                for j in ix:
                    row = raw[domain][tuple(ids[j])]
                    field = dict(math='problem', mmlu_pro='question', gpqa='Record ID',
                                 ifeval='key', mbpp_plus='task_id')[domain]
                    text = json.dumps(row[field], sort_keys=True, ensure_ascii=False)
                    question_ids.append(hashlib.sha256(text.encode()).hexdigest())
                record(f'{name}__{generator}', Y[ix], question_ids, 'PPE',
                       f'PPE_{domain}__{generator}', meta['source'],
                       dict(generator=generator, judge=judge, domain=domain))
    assert len(manifest) == 63
    for d in manifest:
        for n in d['budgets']:
            build_quota_design(d['L'], d['calibration_M'], n)
    save(OUT/'manifest.json', manifest)
    save(OUT/'source_hashes.json', {str(p.relative_to(ROOT)): sha(p) for p in [
        Path(__file__), ROOT/'experiments/proportional_quotas.py', ROOT/'experiments/numerical_designs.py',
        ROOT/'experiments/selection_weights.py', ROOT/'experiments/corpus_utils.py']})
    print(json.dumps(dict(settings=len(manifest), plan_sha256=sha(plan_path),
                          design_count=len(list(OUT.glob('design_*.json'))))), flush=True)


def distinct_estimates(Y, A, plans, rng, reps, trace=False):
    """Private label simulator; each proposal receives only its prefix sums.

    Common random permutations couple competitors. No estimator sees another
    proposal's observations. Plans are computed from L, M and budget only.
    """
    M, L = Y.shape
    counts = np.asarray(plans)
    mu = np.empty((len(counts), reps, L))
    addresses = []
    for r in range(L):
        perm = np.argsort(rng.random((reps, M)), axis=1)
        upto = int(counts[:, r].max())
        prefix = Y[perm[:, :upto], r].cumsum(1)
        mu[:, :, r] = prefix[:, counts[:, r]-1].T / counts[:, r, None]
        if trace:
            # Trace every queried address for Envelope at the first budget.
            j = PLAN['methods'].index('envelope')
            addresses.extend((int(i), r) for i in perm[0, :counts[j, r]])
    return mu @ A.T, addresses


def whole_pool_estimates(Y, A, budgets, rng, reps):
    M, L = Y.shape
    assert all(n % L == 0 for n in budgets)
    perm = np.argsort(rng.random((reps, M)), axis=1)
    return np.stack([Y[perm[:, :n//L]].mean(1) @ A.T for n in budgets])


def iid_estimates(Y, A, qs, budgets, rng, reps):
    M, L = Y.shape
    ii = rng.integers(M, size=(reps, max(budgets)))
    u = rng.random((reps, max(budgets)))
    out = []
    for n in budgets:
        values = []
        for method in PLAN['methods']:
            q = qs[method]
            rr = np.minimum(np.searchsorted(q.cumsum(), u[:, :n]), L-1)
            mu = weighted_sums(rr, Y[ii[:, :n], rr]-.5, L) / q / n
            values.append(.5 + mu @ A.T)
        out.append(values)
    return np.asarray(out)


def run_case(index):
    started = time.perf_counter()
    d = json.loads((OUT/'manifest.json').read_text())[index]
    path = OUT/f'result_{index:02}.npz'
    summary = OUT/f'result_{index:02}.json'
    if path.exists() and summary.exists():
        print('CACHED', index, d['name'], flush=True)
        return
    z = np.load(OUT/f'input_{index:02}.npz')
    assert sha(OUT/f'input_{index:02}.npz') == d['input_sha256']
    Y, ids = z['Y'], z['question_ids']
    M, L = Y.shape
    S, R, P = PLAN['splits'], PLAN['audits_per_split'], len(PLAN['prices'])
    A = fast_weights(L)
    budgets = d['budgets']
    methods = PLAN['methods'] + ['whole_pool']
    qs = {k: np.asarray(v) for k, v in json.loads((ROOT/f'results/audits/designs_{L}.json').read_text())['q'].items()}
    ns = np.asarray([[json.loads(quota_file(L, M//2, n).read_text())['quotas'][k]
                      for k in PLAN['methods']] for n in budgets])
    assert np.all(ns.sum(-1) == np.asarray(budgets)[:, None])
    saved = dict(
        split_permutations=np.empty((S, M), np.int32),
        calibration_curve=np.empty((S, L)), test_curve=np.empty((S, L)),
        full_calibration_k=np.empty((S, P), np.int16),
        test_oracle_k=np.empty((S, P), np.int16),
        distinct_selected_k=np.empty((2, len(methods), S, R, P), np.int16),
        distinct_calibration_error=np.empty((2, len(methods), S, R)),
    )
    if d['family'] == 'SAL':
        saved.update(iid_selected_k=np.empty((2, 5, S, R, P), np.int16),
                     iid_calibration_error=np.empty((2, 5, S, R)))
    audit_trace = None
    for s in range(S):
        perm = np.random.default_rng(seed_for(f"budget_split_{d['split_group']}_{s}")).permutation(M)
        train, test = perm[:M//2], perm[M//2:]
        assert not set(ids[train]) & set(ids[test])
        Ycal = Y[train].copy()
        rng = np.random.default_rng(seed_for(f"budget_distinct_{d['name']}_{s}"))
        raw, addresses = distinct_estimates(Ycal, A, ns.reshape(-1, L), rng, R, trace=(s == 0))
        estimates = raw.reshape(2, 5, R, L)
        whole = whole_pool_estimates(Ycal, A, budgets, rng, R)
        estimates = np.concatenate([estimates, whole[:, None]], axis=1)
        chosen = select_budgets(estimates, PLAN['prices'])
        saved['distinct_selected_k'][:, :, s] = chosen
        if d['family'] == 'SAL':
            rng_iid = np.random.default_rng(seed_for(f"budget_iid_{d['name']}_{s}"))
            iid = iid_estimates(Ycal, A, qs, budgets, rng_iid, R)
            saved['iid_selected_k'][:, :, s] = select_budgets(iid, PLAN['prices'])
        # All audit decisions have now been made. Only evaluation reads test Y.
        truth_cal, truth_test = A @ Ycal.mean(0), A @ Y[test].mean(0)
        saved['calibration_curve'][s], saved['test_curve'][s] = truth_cal, truth_test
        saved['full_calibration_k'][s] = select_budgets(truth_cal, PLAN['prices'])
        saved['test_oracle_k'][s] = select_budgets(truth_test, PLAN['prices'])
        saved['distinct_calibration_error'][:, :, s] = abs(estimates-truth_cal).max(-1)
        if d['family'] == 'SAL':
            saved['iid_calibration_error'][:, :, s] = abs(iid-truth_cal).max(-1)
        saved['split_permutations'][s] = perm
        if s == 0:
            assert len(addresses) == len(set(addresses)) == budgets[0]
            mu = np.zeros(L)
            nr = ns[0, PLAN['methods'].index('envelope')]
            for i, r in addresses:
                mu[r] += Ycal[i, r] / nr[r]
            assert np.max(abs(mu @ A.T-estimates[0, 4, 0])) < 1e-12
            audit_trace = dict(calibration_question_ids=ids[train].tolist(),
                               heldout_question_ids=ids[test].tolist(),
                               envelope_first_audit_addresses=addresses,
                               distinct_labels=len(addresses),
                               selected_k_by_price=chosen[0, 4, 0].tolist())
        if (s+1) % 25 == 0:
            print('PROGRESS', index, d['name'], s+1, 'splits', round(time.perf_counter()-started, 1), 's', flush=True)
    np.savez_compressed(path, **saved)
    save(summary, dict(**d, distinct_methods=methods, iid_methods=PLAN['methods'] if d['family'] == 'SAL' else [],
                       seconds=time.perf_counter()-started, splits=S, audits_per_split=R,
                       plan_sha256=sha(OUT/'experiment_plan.json'), result_sha256=sha(path),
                       code_sha256=sha(Path(__file__)), trace=audit_trace))
    print('COMPLETE', index, d['name'], round(time.perf_counter()-started, 1), 's', flush=True)


def checks():
    # Exact subset enumeration establishes the meaning of the held-out curve.
    weight_errors = []
    for L in range(2, 8):
        A = fast_weights(L)
        y = np.arange(L, dtype=float)/(L-1)
        direct = [np.mean([y[max(c)] for c in itertools.combinations(range(L), k)]) for k in range(1, L+1)]
        weight_errors.append(float(np.max(abs(A@y-direct))))
    assert max(weight_errors) < 1e-12
    # Exact enumeration of rank-stratified sampling, including covariance.
    Y = np.array([[0., 1., 0.], [1., 0., 1.], [0., 0., 1.]])
    A = fast_weights(3)
    ns = np.array([1, 2, 1])
    estimates = []
    for choices in itertools.product(*[list(itertools.combinations(range(3), n)) for n in ns]):
        estimates.append(A @ np.array([Y[list(v), r].mean() for r, v in enumerate(choices)]))
    e = np.asarray(estimates)
    assert np.max(abs(e.mean(0)-A@Y.mean(0))) < 1e-12
    covariance = (A*(Y.var(0, ddof=1)*(1/ns-1/3))) @ A.T
    assert np.max(abs(np.cov(e.T, ddof=0)-covariance)) < 1e-12
    # Stress the selection guarantee independently of the sampling code.
    rng = np.random.default_rng(80913)
    for _ in range(1000):
        empirical, future, estimate = rng.random((3, 9))
        rho = rng.random()
        k = int(select_budgets(estimate, [rho])[0]-1)
        cost = rho*np.arange(9)/8
        regret = (future-cost).max()-(future-cost)[k]
        bound = 2*(abs(estimate-empirical).max()+abs(empirical-future).max())
        assert regret <= bound + 1e-12
    assert int(select_budgets(np.ones(9), [0])[0]) == 1
    # The audit function has no test-set argument; changing held-out outcomes
    # cannot change it. Replaying its retained address trace is checked per case.
    save(OUT/'mathematical_checks.json', dict(subset_enumeration_L=list(range(2, 8)),
         max_subset_error=max(weight_errors), exact_quota_configurations=len(e),
         covariance_error=float(np.max(abs(np.cov(e.T, ddof=0)-covariance))),
         selection_inequality_trials=1000, tie_rule='smallest k'))
    print('CHECKS PASSED', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['prepare', 'check', 'run'])
    ap.add_argument('--indices', type=int, nargs='*')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'check':
        checks()
    else:
        manifest = json.loads((OUT/'manifest.json').read_text())
        indices = list(range(len(manifest))) if args.indices is None else args.indices
        if args.workers == 1:
            for index in indices:
                run_case(index)
        else:
            with mp.get_context('spawn').Pool(args.workers) as pool:
                pool.map(run_case, indices, chunksize=1)
