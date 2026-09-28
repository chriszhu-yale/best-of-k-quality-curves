"""Rebuild held-out comparison summaries, tables and figure inputs.

All prices and all eight allocation methods are retained. Standard errors use
100 split means, with the 20 audit repetitions averaged within each split.
The raw records and original six-method results are the numerical inputs.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT
OUT = ROOT / 'results/budget_explicit_allocations'
MANIFEST = ROOT / 'results/large_pool/manifest.json'
METHODS = ['envelope', 'harmonic', 'geometric_grid']
PRICES = [0., .025, .05, .1, .2]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def stats(split_values):
    assert split_values.shape==(100,)
    return dict(mean=float(split_values.mean()),mc_se=float(split_values.std(ddof=1)/10))


def summarize():
    rows=[]
    for d in json.loads(MANIFEST.read_text()):
        name=d['name'];L=d['L']
        with np.load(OUT/f'{name}.npz') as z:
            new = {key: z[key] for key in z.files}
        with np.load(PUBLIC/f'results/large_pool/heldout/{name}.npz') as z:
            old = {key: z[key] for key in z.files}
        old_methods=json.loads((PUBLIC/f'results/large_pool/heldout/{name}.json').read_text())['distinct_methods']
        old_choices=old['distinct_selected_k'];new_choices=new['selected_k']
        assert np.array_equal(old_choices[:,old_methods.index('envelope')],new_choices[:,0])
        truth=old['test_curve']
        for b,multiple in enumerate([2,8]):
            for p,rho in enumerate(PRICES):
                utility=truth-rho*np.arange(L)/(L-1)
                best=utility.max(1)
                def split_regret(choices):
                    return (best[:,None]-np.take_along_axis(utility,choices-1,axis=1)).mean(1)
                env=split_regret(old_choices[b,old_methods.index('envelope'),:,:,p])
                full=best-utility[np.arange(100),old['full_calibration_k'][:,p]-1]
                choices_by_method={m:old_choices[b,j,:,:,p] for j,m in enumerate(old_methods)}
                choices_by_method.update({m:new_choices[b,j,:,:,p] for j,m in enumerate(METHODS) if m!='envelope'})
                for method,choices in choices_by_method.items():
                    regret=split_regret(choices);delta=regret-env
                    rows.append(dict(case=name,id=d['index']+1,L=L,n=multiple*L,n_over_L=multiple,price=rho,
                        method=method,regret=stats(regret),paired_difference_from_envelope=stats(delta),
                        regret_ratio_to_envelope=float(regret.mean()/env.mean()) if env.mean()>0 else None,
                        full_label_regret=stats(full),extra_regret_from_full_label=stats(regret-full),
                        mean_selected_k=float(choices.mean()),split_mean_regret=regret.tolist(),
                        split_mean_paired_difference=delta.tolist()))
    assert len(rows)==9*2*5*8
    result=dict(primary_price=.1,rows=rows,uncertainty='Across 100 split means after averaging 20 audits per split')
    save(OUT/'summary.json',result)
    flat=[]
    for row in rows:
        flat.append({k:row[k] for k in ['case','id','L','n','n_over_L','price','method','regret_ratio_to_envelope','mean_selected_k']}|
            {'regret':row['regret']['mean'],'mc_se':row['regret']['mc_se'],
             'paired_difference_from_envelope':row['paired_difference_from_envelope']['mean'],
             'paired_mc_se':row['paired_difference_from_envelope']['mc_se']})
    with (OUT/'all_comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    return result


def export_tables(result):
    rows = [row for row in result['rows'] if row['price'] == .1]
    lookup = {(r['id'], r['n_over_L'], r['method']): r for r in rows}
    panels = [
        (['uniform', 'target_mixture', 'whole_pool', 'envelope'],
         ['Uniform', 'Target-mixture', 'Whole-pool', 'Envelope']),
        (['harmonic', 'geometric_grid', 'generic_minimax', 'gaussian_width', 'envelope'],
         ['Harmonic', 'Grid-mixture', 'MMV', 'GW', 'Envelope']),
    ]
    comparison = []
    for methods, names in panels:
        if comparison:
            comparison.append(r'\par\medskip')
        comparison.extend([r'\begin{tabular}{' + 'r'*(2+len(methods)) + '}', r'\toprule',
                           'ID & $n/L$ & ' + ' & '.join(names) + r' \\', r'\midrule'])
        for budget in [2, 8]:
            if budget == 8:
                comparison.append(r'\midrule')
            for identifier in range(1, 10):
                values = []
                for method in methods:
                    value = lookup[identifier, budget, method]['regret']
                    values.append(f"{100*value['mean']:.3f} ({100*value['mc_se']:.3f})")
                comparison.append(' & '.join([str(identifier), str(budget), *values]) + r' \\')
        comparison.extend([r'\bottomrule', r'\end{tabular}'])
    paired = [r'\begin{tabular}{rrrrrr}', r'\toprule',
              r'ID & $n/L$ & Harmonic & Grid-mixture & MMV & GW \\', r'\midrule']
    for budget in [2, 8]:
        if budget == 8:
            paired.append(r'\midrule')
        for identifier in range(1, 10):
            differences = []
            for method in ['harmonic', 'geometric_grid', 'generic_minimax', 'gaussian_width']:
                value = lookup[identifier, budget, method]['paired_difference_from_envelope']
                mean, half_width = 100*value['mean'], 196*value['mc_se']
                text = f'{mean:+.3f}' if abs(mean) >= .0005 else '0.000'
                differences.append(f'${text} \\pm {half_width:.3f}$')
            paired.append(' & '.join([str(identifier), str(budget), *differences]) + r' \\')
    tables = ROOT / 'tables'
    tables.mkdir(exist_ok=True)
    paired.extend([r'\bottomrule', r'\end{tabular}'])
    for name, lines in [('budget_comparisons', comparison), ('budget_paired', paired)]:
        (tables / f'{name}.tex').write_text('\n'.join(lines) + '\n')
    save(ROOT / 'results/figure_inputs/budget_selection_explicit.json', {
        'primary_price': .1,
        'uncertainty': result['uncertainty'],
        'rows': [{key: value for key, value in row.items()
                  if not key.startswith('split_mean_')} for row in rows]})


def check_records():
    decisions = 0
    for case in json.loads(MANIFEST.read_text()):
        name = case['name']
        path = OUT / f'{name}.npz'
        meta = json.loads(path.with_suffix('.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == meta['raw_sha256']
        old_path = ROOT / f'results/large_pool/heldout/{name}.npz'
        assert hashlib.sha256(old_path.read_bytes()).hexdigest() == meta['previous_results_sha256']
        assert meta['splits'] == 100 and meta['audits_per_split'] == 20
        with np.load(path) as new, np.load(old_path) as old:
            old_methods = json.loads(old_path.with_suffix('.json').read_text())['distinct_methods']
            choice = new['selected_k'][:, 0]
            assert np.array_equal(choice, old['distinct_selected_k'][:, old_methods.index('envelope')])
            assert np.array_equal(new['split_permutations'], old['split_permutations'])
            assert np.max(abs(new['test_curve'] - old['test_curve'])) < 1e-12
            assert np.max(abs(new['calibration_curve'] - old['calibration_curve'])) < 1e-12
            decisions += choice.size
    assert decisions == 180000
    return decisions


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.results.resolve()
    decisions = check_records()
    result = summarize()
    export_tables(result)
    print(f'Rebuilt {len(result["rows"])} comparison rows; {decisions} Envelope choices match.')
    print('Wrote tables/budget_comparisons.tex and tables/budget_paired.tex.')


if __name__ == '__main__':
    main()
