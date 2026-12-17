"""Evaluating a judge on a task from an audit.  (Table 33, Appendix M)

PPE has five tasks, each with the same responses and outcomes ranked by three judges, which
gives 15 settings.  PPE summarizes a best-of-k curve by its maximum over k and by its value
at k = L.  Every setting is audited with Envelope quotas (Algorithm 2) under the protocol of
Table 2 (proportional quotas, uniform subsets within ranks, estimator sum_r a_kr * mean of
the labeled outcomes at rank r), 1,000 audits per setting and label budget.

For each setting the script reports
  - how often an audit gives theta_L - theta_1 the sign that it has under complete labels
    (is the response that the judge ranks highest better, on average, than a response
    drawn at random?), and
  - the mean absolute error of the audited maximum of the curve and of the audited value
    at k = L.

Seeds are fixed in configs/small_pool_seeds.json under `judge_audit_{setting}_{n}`.
"""
from pathlib import Path
import json
import numpy as np
from datasets import datasets
from selection_weights import fast_weights
from proportional_quotas import proportional_quotas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/judge_evaluation'
SEEDS = json.loads((ROOT / 'configs/small_pool_seeds.json').read_text())
REPS = 1000
BUDGETS = (512, 1024, 2048)
L = 32
TASK = {'gpqa': 'GPQA', 'ifeval': 'IFEval', 'math': 'MATH', 'mbpp_plus': 'MBPP+', 'mmlu_pro': 'MMLU-Pro'}
JUDGE = {'ArmoRM-Llama3-8B-v0.1': 'ArmoRM', 'Skywork-Reward-Llama-3.1-8B': 'Skywork', 'internlm2-1_8b-reward': 'InternLM'}


def audits(name, Y, A, qenv, n):
    M = Y.shape[0]
    quotas = np.asarray(proportional_quotas(qenv, n, M))
    rng = np.random.default_rng(SEEDS[f'judge_audit_{name}_{n}'])
    est = np.empty((REPS, L))
    for start in range(0, REPS, 20):
        perm = np.argsort(rng.random((L, 20, M)), axis=2)
        cs = np.take_along_axis(np.broadcast_to(Y.T[:, None, :], perm.shape), perm, 2).cumsum(2)
        est[start:start + 20] = (cs[np.arange(L), :, quotas - 1].T / quotas) @ A.T
    return est, quotas


def ppe_settings():
    """PPE outcome arrays and their grouping by task: {task: [(judge, setting), ...]}."""
    z = {name: Y for name, Y in datasets('existing') if name.startswith('PPE_')}
    groups = {}
    for name in sorted(z):
        task, judge = name[len('PPE_'):].split('__')
        groups.setdefault(task, []).append((judge, name))
    assert len(groups) == 5 and all(len(v) == 3 for v in groups.values())
    return z, groups


def main():
    z, groups = ppe_settings()
    A = fast_weights(L)
    b = A.max(0)
    qenv = b / b.sum()
    rows = []
    for task, members in groups.items():
        for judge, name in members:
            Y = z[name]
            ref = A @ Y.mean(0)
            change = float(ref[-1] - ref[0])
            row = dict(task=TASK[task], judge=JUDGE[judge], setting=name, M=int(Y.shape[0]),
                       theta_1=float(ref[0]), theta_L=float(ref[-1]), change=change, max=float(ref.max()),
                       sign_correct={}, mae_max_points={}, mae_end_points={}, top_rank_quota={})
            for n in BUDGETS:
                e, quotas = audits(name, Y, A, qenv, n)
                row['sign_correct'][n] = float(np.mean(np.sign(e[:, -1] - e[:, 0]) == np.sign(change)))
                row['mae_max_points'][n] = float(100 * np.abs(e.max(1) - ref.max()).mean())
                row['mae_end_points'][n] = float(100 * np.abs(e[:, -1] - ref[-1]).mean())
                row['top_rank_quota'][n] = int(quotas[-1])
            rows.append(row)
    rows.sort(key=lambda r: -r['change'])
    lines = [r'\begin{tabular}{llrrrrrr}', r'\toprule',
             r' & & & & & \multicolumn{3}{c}{Audits with the correct sign (\%)} \\', r'\cmidrule(lr){6-8}',
             r'Task & Judge & $\theta_1$ (\%) & $\theta_L$ (\%) & $\theta_L-\theta_1$ & $n=512$ & $n=1{,}024$ & $n=2{,}048$ \\', r'\midrule']
    for r in rows:
        lines.append(f"{r['task']} & {r['judge']} & {100 * r['theta_1']:.1f} & {100 * r['theta_L']:.1f} & ${100 * r['change']:+.1f}$ & "
                     + ' & '.join(f"{100 * r['sign_correct'][n]:.1f}" for n in BUDGETS) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'judge_single_table.tex').write_text('\n'.join(lines) + '\n')
    out = dict(replications=REPS, budgets=list(BUDGETS), judges=rows)
    (OUT / 'judge_evaluation.json').write_text(json.dumps(out, indent=2) + '\n')
    for n in BUDGETS:
        mx = [r['mae_max_points'][n] for r in rows]
        en = [r['mae_end_points'][n] for r in rows]
        print(f'n={n}: mean absolute error of the audited maximum {min(mx):.2f} to {max(mx):.2f} points; '
              f'of the audited value at k=L {min(en):.2f} to {max(en):.2f} points')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
