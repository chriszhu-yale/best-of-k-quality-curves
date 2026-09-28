"""Reproduce paired held-out audits for Harmonic and Grid-mixture.

Envelope is replayed as a control against every stored decision. The original
input splits, within-rank permutations, label costs and five prices are shared.
Use --output to write a fresh run without replacing distributed results.
"""
from pathlib import Path
import argparse
import json
import hashlib
import time

import numpy as np
from threadpoolctl import threadpool_limits, threadpool_info
import budget_selection as hb
from selection_weights import fast_weights
from proportional_quotas import proportional_quotas
from corpus_utils import seed_for

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT
OUT = ROOT / 'results/budget_explicit_allocations'
ARRAY_ROOT = ROOT
MANIFEST = ROOT / 'results/large_pool/manifest.json'
METHODS = ['envelope', 'harmonic', 'geometric_grid']
PRICES = [0., .025, .05, .1, .2]


def array_path(case):
    return ARRAY_ROOT / case['array']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def run_case(index):
    with threadpool_limits(limits=2):
        started=time.perf_counter()
        d=json.loads(MANIFEST.read_text())[index];name=d['name']
        dest=OUT/name
        if dest.with_suffix('.npz').exists() and dest.with_suffix('.json').exists():
            print('Cached result:', name)
            return dict(case=name, cached=True)
        assert not dest.with_suffix('.npz').exists(), 'Incomplete prior output; choose a fresh --output directory'
        path=array_path(d);assert sha(path)==d['array_sha256']
        with np.load(path) as z:
            ids=z['unique_id'].astype(str);order=np.argsort(ids);ids=ids[order];Y=z['Y'][order]
        M,L=Y.shape;Mcal=M//2;R=20;NS=100;budgets=[2*L,8*L];A=fast_weights(L)
        design=json.loads((PUBLIC/f'results/audits/designs_{L}.json').read_text())
        grid=np.array(sorted(set([2**j for j in range(L.bit_length())]+[L])))
        qs={m:np.asarray(design['q'][m]) for m in METHODS[:2]}
        qs['geometric_grid']=A[grid-1].mean(0)
        assert all(q.min()>0 and abs(q.sum()-1)<1e-12 for q in qs.values())
        quotas=np.asarray([[proportional_quotas(qs[m],n,Mcal) for m in METHODS] for n in budgets])
        assert quotas.min()>=1 and quotas.max()<=Mcal
        assert np.array_equal(quotas.sum(-1),np.repeat(np.array(budgets)[:,None],len(METHODS),axis=1))
        for b,n in enumerate(budgets):
            original_design=json.loads((PUBLIC/f'results/large_pool/designs/L{L}_M{Mcal}_n{n}.json').read_text())
            for j,method in enumerate(METHODS[:2]):assert np.array_equal(quotas[b,j],original_design['quotas'][method])
        old_path=PUBLIC/f'results/large_pool/heldout/{name}.npz'
        old_methods=json.loads(old_path.with_suffix('.json').read_text())['distinct_methods']
        envelope_index=old_methods.index('envelope')
        with np.load(old_path) as old:
            baseline={key:old[key] for key in ['split_permutations','calibration_curve','test_curve','full_calibration_k','test_oracle_k','distinct_selected_k','distinct_calibration_error']}
        saved=dict(selected_k=np.empty((2,3,NS,R,len(PRICES)),np.int16),
            calibration_error=np.empty((2,3,NS,R)),
            split_permutations=np.empty((NS,M),np.int32),
            calibration_curve=np.empty((NS,L)),test_curve=np.empty((NS,L)),
            quotas=quotas,grid_budgets=grid,
            full_label_selected_k=baseline['full_calibration_k'],test_oracle_k=baseline['test_oracle_k'])
        max_error_difference=0.;max_curve_difference=0.;split_seconds=[]
        initialized=time.perf_counter()
        for s in range(NS):
            tick=time.perf_counter()
            perm=np.random.default_rng(seed_for(f"budget_split_{d['split_group']}_{s}")).permutation(M)
            assert np.array_equal(perm,baseline['split_permutations'][s])
            train,test=perm[:Mcal],perm[M//2:]
            assert not set(ids[train])&set(ids[test])
            Ycal=Y[train].copy()
            rng=np.random.default_rng(seed_for(f'budget_distinct_{name}_{s}'))
            e,_=hb.distinct_estimates(Ycal,A,quotas.reshape(-1,L),rng,R)
            estimates=e.reshape(2,len(METHODS),R,L)
            chosen=hb.select_budgets(estimates,PRICES)
            assert np.array_equal(chosen[:,0],baseline['distinct_selected_k'][:,envelope_index,s]),('Envelope decisions',name,s)
            # Complete test outcomes are used only after every chosen k is fixed.
            cal,held=A@Ycal.mean(0),A@Y[test].mean(0)
            errors=abs(estimates-cal).max(-1)
            ediff=float(np.max(abs(errors[:,0]-baseline['distinct_calibration_error'][:,envelope_index,s])))
            cdiff=max(float(np.max(abs(cal-baseline['calibration_curve'][s]))),
                      float(np.max(abs(held-baseline['test_curve'][s]))))
            assert max(ediff,cdiff)<=1e-12,(name,s,ediff,cdiff)
            max_error_difference=max(max_error_difference,ediff)
            max_curve_difference=max(max_curve_difference,cdiff)
            saved['selected_k'][:,:,s]=chosen;saved['calibration_error'][:,:,s]=errors
            saved['split_permutations'][s]=perm
            saved['calibration_curve'][s]=cal;saved['test_curve'][s]=held
            split_seconds.append(time.perf_counter()-tick)
            if (s+1)%25==0:print(f'{name}: {s+1}/100 splits',flush=True)
        np.savez_compressed(dest.with_suffix('.npz'),**saved)
        record=dict(case=name,id=index+1,M=M,L=L,audit_inputs=Mcal,test_inputs=M-Mcal,
            methods=METHODS,budgets=budgets,prices=PRICES,splits=NS,audits_per_split=R,
            envelope_choices_exact=True,max_envelope_error_difference=max_error_difference,
            max_reference_curve_difference=max_curve_difference,
            input_sha256=d['array_sha256'],previous_results_sha256=sha(old_path),
            raw_sha256=sha(dest.with_suffix('.npz')),initialization_seconds=initialized-started,
            split_seconds=split_seconds,total_seconds=time.perf_counter()-started,
            numpy=np.__version__,threadpools=[{key:(Path(value).name if key=='filepath' else value) for key,value in row.items()} for row in threadpool_info()])
        save(dest.with_suffix('.json'),record)
        return dict(case=name,total_seconds=record['total_seconds'],envelope_choices_exact=True)


def main():
    global OUT, ARRAY_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, required=True, choices=range(9))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--array-root', type=Path, default=ROOT,
                        help='Root containing prepared arrays at manifest-relative paths')
    args = parser.parse_args()
    OUT = args.output.resolve()
    ARRAY_ROOT = args.array_root.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    plan = ROOT / 'results/budget_explicit_allocations/plan.json'
    if not (OUT / 'plan.json').exists():
        save(OUT / 'plan.json', json.loads(plan.read_text()))
    result = run_case(args.index)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
