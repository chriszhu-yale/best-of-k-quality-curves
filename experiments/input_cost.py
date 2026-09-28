"""Prespecified input-opening cost sensitivity on every human-rated setting.

Cost is number of distinct labels + alpha * number of distinct inputs opened.
Both methods receive the same expected total cost, not a hard realized budget.
Adjacent label budgets are randomized independently of outcomes to remove
discrete-budget slack. Full labels are accessed only after the plans are fixed.
"""
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from proportional_quotas import proportional_quotas
from selection_weights import fast_weights

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/input_cost'
ALPHAS = [0.0, 0.5, 1.0, 5.0]
METHODS = ['envelope', 'whole_pool']
REPS = 1000
BUDGET = 512.0
SEED = 2200924


def save(name, value):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_for(name):
    return SEED + int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')


def sources():
    return [ROOT / 'results/prepared/existing_arrays.npz',
            ROOT / 'results/prepared/wmt_arrays.npz']


def cases():
    # Every SummEval dimension and every WMT22 ranking is included.
    with np.load(sources()[0]) as z:
        for name in sorted(z.files):
            if name.startswith('SummEval_'):
                yield name, z[name]
    with np.load(sources()[1]) as z:
        for name in sorted(z.files):
            if name.endswith('_Y'):
                yield name[:-2], z[name]


def mean_se(x):
    return dict(mean=float(np.mean(x)),
                se=float(np.std(x, ddof=1) / math.sqrt(len(x))))


def get_plans(M, L, q):
    ns = np.arange(L, min(M * L, math.ceil(BUDGET)) + 2)
    ns = ns[ns <= M * L]
    quotas = {int(n): proportional_quotas(q, int(n), M) for n in ns}
    # Independence of the uniform rank subsets yields this exact occupancy law.
    input_expectations = {
        'envelope': np.array([M * (1.0 - np.prod(1.0 - quotas[int(n)] / M)) for n in ns]),
        'whole_pool': np.ceil(ns / L),
    }
    plans = []
    for alpha in ALPHAS:
        for method in METHODS:
            cost = ns + alpha * input_expectations[method]
            lo = np.where(cost <= BUDGET + 1e-12)[0][-1]
            if abs(cost[lo] - BUDGET) < 1e-12:
                hi = lo
                prob = 0.0
            else:
                hi = lo + 1
                assert cost[hi] > BUDGET
                prob = float((BUDGET - cost[lo]) / (cost[hi] - cost[lo]))
            plan = dict(method=method, alpha=alpha,
                        n_lower=int(ns[lo]), n_upper=int(ns[hi]),
                        probability_upper=prob,
                        expected_labels=float((1 - prob) * ns[lo] + prob * ns[hi]),
                        expected_inputs=float((1 - prob) * input_expectations[method][lo]
                                              + prob * input_expectations[method][hi]),
                        expected_total_cost=float((1 - prob) * cost[lo] + prob * cost[hi]))
            assert abs(plan['expected_total_cost'] - BUDGET) < 1e-10
            if method == 'envelope':
                plan['quotas_lower'] = quotas[plan['n_lower']].tolist()
                plan['quotas_upper'] = quotas[plan['n_upper']].tolist()
            plans.append(plan)
    return plans, quotas


def make_plan():
    OUT.mkdir(exist_ok=True, parents=True)
    records = []
    for name, Y in cases():
        M, L = Y.shape
        A = fast_weights(L)
        b = A.max(0)
        plans, _ = get_plans(M, L, b / b.sum())
        records.append(dict(case=name, M=M, L=L, plans=plans,
                            seed=seed_for(name)))
    plan = dict(cost='n_distinct_labels + alpha*n_distinct_inputs',
                inputs='SummEval documents; WMT22 source segments',
                input_reuse='one opening charged per input; labels can be scheduled together by input',
                target_expected_cost=BUDGET, hard_cost_cap=False,
                alphas=ALPHAS, replications=REPS,
                outcome_independent_plans=True,
                fixed_inclusion='all four SummEval dimensions and all four WMT22 ranking settings',
                metric='mean max absolute error over every integer candidate budget k<=L',
                matching='randomized adjacent label budgets; mixing independent of addresses and labels',
                source_sha256={p.name: digest(p) for p in sources()},
                code_sha256=digest(Path(__file__)), cases=records)
    save('experiment_plan.json', plan)
    return plan


def simulate(plan):
    rows = []
    for name, Y in cases():
        case_plan = next(x for x in plan['cases'] if x['case'] == name)
        M, L = Y.shape
        A = fast_weights(L)
        truth = A @ Y.mean(0)
        b = A.max(0)
        plans, quotas = get_plans(M, L, b / b.sum())
        assert plans == case_plan['plans']
        raw = {'truth': truth}
        buffers = []
        # This mixing draw is independent of every subsequent address draw.
        mixing_rng = np.random.default_rng(seed_for(name + '_budget_mixing'))
        mixed_u = mixing_rng.random(REPS)
        for j, p in enumerate(plans):
            ns = np.where(mixed_u < p['probability_upper'], p['n_upper'], p['n_lower'])
            buffers.append(dict(n=ns, inputs=np.empty(REPS, int),
                                estimates=np.empty((REPS, L)),
                                addresses=np.full((REPS, int(ns.max())), -1, np.int32)))
        rng = np.random.default_rng(case_plan['seed'])
        for start in range(0, REPS, 25):
            size = min(25, REPS - start)
            # The same permutations are reused across alpha choices within each
            # method. Across ranks these permutations are independent.
            rank_orders = np.argsort(rng.random((size, L, M)), axis=2)
            pool_orders = np.argsort(rng.random((size, M)), axis=1)
            remainder_orders = np.argsort(rng.random((size, L)), axis=1)
            for j, p in enumerate(plans):
                buf = buffers[j]
                for local in range(size):
                    rep = start + local
                    n = int(buf['n'][rep])
                    if p['method'] == 'envelope':
                        counts = quotas[n]
                        pieces = [rank_orders[local, r, :counts[r]] * L + r for r in range(L)]
                        addresses = np.concatenate(pieces)
                    else:
                        h, extra = divmod(n, L)
                        ids = pool_orders[local]
                        addresses = (ids[:h, None] * L + np.arange(L)).reshape(-1)
                        if extra:
                            addresses = np.r_[addresses, ids[h] * L + remainder_orders[local, :extra]]
                        counts = np.bincount(addresses % L, minlength=L)
                    assert len(addresses) == n and len(np.unique(addresses)) == n
                    ii, rr = np.divmod(addresses, L)
                    mu = np.bincount(rr, weights=Y[ii, rr], minlength=L) / counts
                    buf['estimates'][rep] = A @ mu
                    buf['inputs'][rep] = len(np.unique(ii))
                    buf['addresses'][rep, :n] = addresses
        for j, p in enumerate(plans):
            buf = buffers[j]
            key = f"{p['method']}_alpha_{p['alpha']:g}"
            err = np.max(np.abs(buf['estimates'] - truth), axis=1)
            realized_cost = buf['n'] + p['alpha'] * buf['inputs']
            for item, values in buf.items():
                raw[key + '_' + item] = values
            raw[key + '_errors'] = err
            raw[key + '_cost'] = realized_cost
            row = dict(case=name, M=M, L=L, **p, replications=REPS,
                       sup_error=mean_se(err), labels=mean_se(buf['n']),
                       distinct_inputs=mean_se(buf['inputs']), cost=mean_se(realized_cost),
                       cost_range=[float(realized_cost.min()), float(realized_cost.max())],
                       probability_cost_exceeds_expectation=float(np.mean(realized_cost > BUDGET)),
                       cost_q05_q95=np.quantile(realized_cost, [.05, .95]).tolist(),
                       maximum_coordinate_bias=float(np.max(abs(buf['estimates'].mean(0) - truth))),
                       raw_key=key)
            rows.append(row)
        np.savez_compressed(OUT / f'{name}.npz', **raw)
        save(f'{name}.json', dict(case=name, M=M, L=L, truth=truth.tolist(),
                                plan_sha256=digest(OUT / 'experiment_plan.json'),
                                rows=[x for x in rows if x['case'] == name],
                                raw_sha256=digest(OUT / f'{name}.npz')))
        print(name, 'complete', flush=True)
    save('results.json', dict(plan_sha256=digest(OUT / 'experiment_plan.json'), rows=rows))


def verify_and_summarize():
    result = json.loads((OUT / 'results.json').read_text())
    audited_estimates = 0
    for name, Y in cases():
        M, L = Y.shape
        A = fast_weights(L)
        # Independent coefficient calculation checks the recurrence used above.
        exact = np.array([[math.comb(r, k - 1) / math.comb(L, k) if r >= k - 1 else 0
                           for r in range(L)] for k in range(1, L + 1)])
        assert np.max(abs(A - exact)) < 1e-12
        with np.load(OUT / f'{name}.npz') as z:
            assert np.max(abs(z['truth'] - exact @ Y.mean(0))) < 1e-12
            for p in [r for r in result['rows'] if r['case'] == name]:
                key = p['raw_key']
                saved_n = z[key + '_n']
                saved_addresses = z[key + '_addresses']
                saved_inputs = z[key + '_inputs']
                saved_estimates = z[key + '_estimates']
                saved_cost = z[key + '_cost']
                for rep, n in enumerate(saved_n):
                    addresses = saved_addresses[rep, :n]
                    assert len(np.unique(addresses)) == n
                    ii, rr = np.divmod(addresses, L)
                    assert len(np.unique(ii)) == saved_inputs[rep]
                    means = np.array([Y[ii[rr == r], r].mean() for r in range(L)])
                    assert np.max(abs(exact @ means - saved_estimates[rep])) < 1e-12
                    cost = n + p['alpha'] * len(np.unique(ii))
                    assert cost == saved_cost[rep]
                    audited_estimates += 1
    summaries = []
    for family in ['SummEval', 'WMT22']:
        family_cases = sorted({r['case'] for r in result['rows'] if r['case'].startswith(family)})
        for alpha in ALPHAS:
            by_method = {}
            for method in METHODS:
                chosen = [r for r in result['rows'] if r['case'] in family_cases
                          and r['alpha'] == alpha and r['method'] == method]
                by_method[method] = dict(
                    mean_error=float(np.mean([r['sup_error']['mean'] for r in chosen])),
                    se_mean_error=float(np.sqrt(sum(r['sup_error']['se'] ** 2 for r in chosen)) / len(chosen)),
                    expected_labels=float(np.mean([r['expected_labels'] for r in chosen])),
                    expected_inputs=float(np.mean([r['expected_inputs'] for r in chosen])),
                    observed_cost=float(np.mean([r['cost']['mean'] for r in chosen])))
            ratios = [next(r['sup_error']['mean'] for r in result['rows'] if
                           r['case'] == name and r['alpha'] == alpha and r['method'] == 'envelope') /
                      next(r['sup_error']['mean'] for r in result['rows'] if
                           r['case'] == name and r['alpha'] == alpha and r['method'] == 'whole_pool')
                      for name in family_cases]
            summaries.append(dict(family=family, alpha=alpha, methods=by_method,
                                  ratio_of_mean_errors=by_method['envelope']['mean_error'] / by_method['whole_pool']['mean_error'],
                                  casewise_envelope_to_whole_pool_ratio_range=[min(ratios), max(ratios)]))
    save('summary.json', dict(rows=summaries))
    save('verification.json', dict(status='pass', audited_estimates=audited_estimates,
                                   raw_addresses_reconstruct_all_estimates=True,
                                   exact_combinatorial_coefficients=True,
                                   expected_cost_matching_tolerance=1e-10,
                                   plan_sha256=digest(OUT / 'experiment_plan.json')))
    for x in summaries:
        print(x['family'], x['alpha'], {m: round(v['mean_error'] * 1000, 3) for m, v in x['methods'].items()}, flush=True)


if __name__ == '__main__':
    plan = make_plan()
    simulate(plan)
    verify_and_summarize()
