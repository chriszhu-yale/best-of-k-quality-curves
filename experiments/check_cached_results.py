"""Replay published paired audit draws against the retained numerical records.

Requires prepared arrays from the official acquisition pipeline. Every method
uses the same pools and uniforms. This check does not fit any design to labels.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
from allocation_comparison import design, METHODS
from corpus_utils import seed_for, weighted_sums
from proportional_quotas import proportional_quotas
ROOT=Path(__file__).resolve().parents[1]

def check(name,Y,finite=False):
    M,L=Y.shape;T=512 if L<=256 else 2*L;reps=1000
    A,qs,_=design(L);truth=A@Y.mean(0)
    rng=np.random.default_rng(seed_for(f'audit_iid_{name}_{T}'))
    pools=rng.integers(M,size=(reps,T));u=rng.random((reps,T))
    record=np.load(ROOT/f'results/allocation/errors_{name}.npz')
    discrepancies={}
    for method in METHODS:
        q=qs[method];rr=np.minimum(np.searchsorted(q.cumsum(),u),L-1)
        est=.5+(weighted_sums(rr,Y[pools,rr]-.5,L)/q)@A.T/T
        error=abs(est-truth).max(1)
        discrepancies[method]=float(abs(error-record[method]).max())
        np.testing.assert_allclose(error,record[method],atol=2e-12,rtol=0)
    finite_discrepancies={}
    if finite:
        methods=['envelope','geometric_grid','harmonic']
        plans={m:proportional_quotas(qs[m],T,M) for m in methods}
        rng=np.random.default_rng(seed_for(f'audit_quota_{name}_{T}'))
        errors={m:np.empty(reps) for m in methods}
        for start in range(0,reps,20):
            perm=np.argsort(rng.random((L,20,M)),axis=2)
            total=np.take_along_axis(np.broadcast_to(Y.T[:,None,:],perm.shape),perm,2).cumsum(2)
            for m,n in plans.items():
                est=(total[np.arange(L),:,n-1].T/n)@A.T
                errors[m][start:start+20]=abs(est-truth).max(1)
        original=np.load(ROOT/f'results/allocation/finite_errors_{name}.npz')
        for m in methods:
            finite_discrepancies[m]=float(abs(errors[m]-original[m]).max())
            np.testing.assert_allclose(errors[m],original[m],atol=2e-12,rtol=0)
    return dict(case=name,M=M,L=L,T=T,replications=reps,iid_max_absolute_difference=discrepancies,finite_max_absolute_difference=finite_discrepancies)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--case',default='');p.add_argument('--finite',action='store_true');args=p.parse_args()
    from datasets import datasets
    rows=[]
    kinds=['existing','wmt','1024','2048']
    if args.case:
        c=args.case.lower()
        if 'wmt' in c:kinds=['wmt']
        elif '1024' in c:kinds=['1024']
        elif '2048' in c:kinds=['2048']
        else:kinds=['existing']
    for kind in kinds:
        for name,Y in datasets(kind):
            if args.case and args.case not in name:continue
            rows.append(check(name,Y,args.finite));print(name,'passed',flush=True)
    if not rows:raise ValueError('No settings matched --case '+args.case)
    path=ROOT/'artifacts/cached_replay.json';path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(status='pass',rows=rows),indent=2)+'\n')
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
