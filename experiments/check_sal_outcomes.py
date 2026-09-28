"""Derive candidate-level MATH-checker outcomes from a pinned SAL release.

Selection fixed before audit results: 1B model, seed 0, all 500 problems,
all 256 candidates, released last-step PRM aggregate, original-index ties.
The pinned upstream Qwen parser/grader is used without modifying its sources.
Checker calls have the upstream evaluation's three-second time limit.
"""
from pathlib import Path
import sys, json, re, hashlib, warnings, ast
from concurrent.futures import TimeoutError
import numpy as np
import pyarrow.parquet as pq
from pebble import ProcessPool

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).parent/'vendor_qwen_math'))
from parser import extract_answer, strip_string, parse_ground_truth
from grader import math_equal
warnings.filterwarnings('ignore',category=UserWarning)
OUT=ROOT/'results/sal_labels'

def check(pair):
    pred,ref=pair
    # Keep algebra parsers away from code-shaped expressions. Record exclusions.
    unsafe=re.compile(r"__|[;'\"]|\b(?:import|lambda|eval|exec|open|compile|getattr|subprocess)\b|\b(?:os|sys)\.")
    def guarded(text):
        if not unsafe.search(text):return False
        # A complete quoted string (e.g. "even") is safe for the upstream
        # parser. Concatenations, calls, or statements fail literal_eval.
        try:return not isinstance(ast.literal_eval(text),str)
        except (SyntaxError,ValueError):return True
    if guarded(pred) or guarded(ref):return False,'guard'
    return bool(math_equal(pred,ref)), 'ok'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records=pq.read_table(ROOT/'data/sal/seed0.parquet').to_pylist()
    assert len(records)==500 and len({r['unique_id'] for r in records})==500
    pairs={};answers=[];aggregate_pairs=[]
    ns=[1,2,4,8,16,32,64,128,256]
    for row in records:
        assert len(row['completions'])==len(row['agg_scores'])==256
        ref=parse_ground_truth(row,'math')[1];pp=[extract_answer(t,'math') for t in row['completions']]
        answers.append([(p,ref) for p in pp])
        aa=[(extract_answer(row[f'pred_naive@{n}'],'math'),ref) for n in ns]
        aggregate_pairs.append(aa)
        for pair in answers[-1]+aa:pairs[pair]=None
    cached=OUT/'sal_checker_cache.json'
    if cached.exists():
        for r in json.loads(cached.read_text()):
            key=tuple(r['pair'])
            if key in pairs:pairs[key]=(r['label'],r['status'])
    todo=[p for p,v in pairs.items() if v is None]
    print('Unique answer-reference pairs',len(pairs),'remaining',len(todo),flush=True)
    def save():
        cached.write_text(json.dumps([dict(pair=p,label=v[0],status=v[1]) for p,v in pairs.items() if v is not None])+'\n')
    with ProcessPool(max_workers=4) as pool:
        future=pool.map(check,todo,timeout=3,chunksize=1);iterator=future.result()
        for j,pair in enumerate(todo):
            try:pairs[pair]=next(iterator)
            except TimeoutError:pairs[pair]=(False,'timeout')
            except Exception as exc:pairs[pair]=(False,'error:'+type(exc).__name__)
            if (j+1)%1000==0:save();print(j+1,'checked',flush=True)
    save()
    original_Y=np.array([[pairs[p][0] for p in row] for row in answers],float)
    original_S=np.array([r['agg_scores'] for r in records],float)
    assert np.isfinite(original_S).all()
    # Rank L is the highest score, breaking ties in favor of the first candidate.
    order=np.argsort(-original_S,axis=1,kind='stable')[:,::-1]
    Y=np.take_along_axis(original_Y,order,axis=1)
    S=np.take_along_axis(original_S,order,axis=1)
    np.savez_compressed(OUT/'sal_arrays.npz',Y=Y,S=S,order=order,
                        unique_id=np.array([r['unique_id'] for r in records]))
    reproduced=np.array([[pairs[p][0] for p in row] for row in aggregate_pairs]).mean(0)
    released={int(x['n']):x['acc_naive']/100 for x in pq.read_table(ROOT/'data/sal/seed0_evals.parquet').to_pylist()}
    matches=[]
    for j,n in enumerate(ns):
        idx=np.argmax(original_S[:,:n],axis=1)
        ours=original_Y[np.arange(500),idx].mean()
        matches.append(dict(n=n,published=released[n],regraded_selected=float(reproduced[j]),
                            candidate_labels_selected=float(ours),difference=float(ours-released[n])))
    from collections import Counter
    statuses=dict(Counter(v[1] for v in pairs.values()))
    report=dict(M=500,L=256,seed=0,records=128000,unique_pairs=len(pairs),checker_statuses=statuses,
                aggregate_validation=matches,score_outcome_pearson=float(np.corrcoef(S.ravel(),Y.ravel())[0,1]),
                rank_variance_min=float(Y.var(0,ddof=1).min()),rank_variance_max=float(Y.var(0,ddof=1).max()),
                tie_pairs=int(np.sum(np.diff(np.sort(S,axis=1),axis=1)==0)),
                arrays_sha256=hashlib.sha256((OUT/'sal_arrays.npz').read_bytes()).hexdigest())
    (OUT/'sal_data_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main()
