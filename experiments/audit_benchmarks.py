"""Paired allocation-shape experiments for the quality-curve study."""
from pathlib import Path
import argparse
import json
import numpy as np
import datasets as old
from corpus_utils import seed_for, weighted_sums
from selection_weights import fast_weights
from numerical_designs import minimax, width, round_quotas
from additive_quotas import quotas
from proportional_quotas import proportional_quotas

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/audits'


def save(name,data):
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/name;temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def designs(L):
    A=fast_weights(L);b=A.max(0);env=b/b.sum();path=OUT/f'designs_{L}.json'
    if path.exists():
        d=json.loads(path.read_text());return A,{k:np.array(q) for k,q in d['q'].items()},d
    previous=ROOT/f'results/prepared/designs_{L}.json'
    if previous.exists():
        d=json.loads(previous.read_text());qs={k:np.array(q) for k,q in d['q'].items()}
    else:
        mm,mi=minimax(A,tolerance=1e-6)
        gw,gi=width(A,{'envelope':env,'generic_minimax':mm})
        qs=dict(uniform=np.ones(L)/L,target_mixture=A.mean(0),envelope=env,generic_minimax=mm,gaussian_width=gw)
        d=dict(L=L,B=float(b.sum()),mmv=mi,gw=gi)
    s=np.arange(L,0,-1,dtype=float)
    for alpha,name in [(.5,'power_half'),(1.,'harmonic'),(1.5,'power_three_halves')]:
        q=s**(-alpha);qs[name]=q/q.sum()
    blocks=np.floor(np.log2(s)).astype(int);sizes=np.bincount(blocks)
    qs['dyadic']=1/(len(sizes)*sizes[blocks])
    assert all(np.min(q)>0 and abs(q.sum()-1)<1e-12 for q in qs.values())
    d.update(q={k:q.tolist() for k,q in qs.items()},
             gamma={k:float(np.min(q/env)) for k,q in qs.items()},
             exact_worst_second_moment={k:float(np.max((A*A/q).sum(1))) for k,q in qs.items()})
    save(path.name,d);return A,qs,d


def evaluate(kind,reps=1000):
    for name,Y in old.datasets(kind):
        M,L=Y.shape;A,qs,design=designs(L);truth=A@Y.mean(0)
        budgets=[128,256,512,1024] if L<=32 else [512,1024,2048,8192] if L==256 else [2*L,4*L,8*L]
        rows=[];meta=[]
        for n in budgets:
            plan={k:proportional_quotas(q,n,M) for k,q in qs.items() if k!='generic_minimax'}
            x,di=minimax(A,n,M,tolerance=1e-6);assert di['converged'],(name,n,di)
            plan['generic_minimax']=round_quotas(x,n,M)
            plan['envelope_additive']=quotas(qs['envelope'],n,M)
            meta.append(dict(n=n,finite_mmv=di,quotas={k:q.tolist() for k,q in plan.items()}))
            est={k:np.empty((reps,L)) for k in plan};rng=np.random.default_rng(seed_for(f'audit_quota_{name}_{n}'))
            for start in range(0,reps,20):
                batch=min(20,reps-start);perm=np.argsort(rng.random((L,batch,M)),axis=2)
                sample=np.take_along_axis(np.broadcast_to(Y.T[:,None,:],perm.shape),perm,2).cumsum(2)
                for k,q in plan.items():est[k][start:start+batch]=(sample[np.arange(L),:,q-1].T/q)@A.T
            base=np.max(abs(est['envelope']-truth),1)
            for method,v in est.items():
                row=old.metrics(v,truth,name,method,n,reps,np.full(reps,n))
                row.update(protocol='distinct',paired_difference=old.summarize(abs(v-truth).max(1)-base))
                rows.append(row)
            rng=np.random.default_rng(seed_for(f'audit_iid_{name}_{n}'))
            ii=rng.integers(M,size=(reps,n));u=rng.random((reps,n));est={};cost={}
            for method,q in qs.items():
                rr=np.minimum(np.searchsorted(q.cumsum(),u),L-1)
                est[method]=.5+(weighted_sums(rr,Y[ii,rr]-.5,L)/q)@A.T/n
                cost[method]=[len(np.unique(i*L+r)) for i,r in zip(ii,rr)]
            base=np.max(abs(est['envelope']-truth),1)
            for method,v in est.items():
                row=old.metrics(v,truth,name,method,n,reps,cost[method])
                row.update(protocol='iid',paired_difference=old.summarize(abs(v-truth).max(1)-base))
                rows.append(row)
            save(f'estimation_{name}.json',dict(case=name,M=M,L=L,replications=reps,budgets=budgets,
                 truth=truth.tolist(),curve_range=float(np.ptp(truth)),rows=rows,designs=meta))
            print(name,n,'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',default='existing');p.add_argument('--reps',type=int,default=1000)
    p.add_argument('--design',type=int);a=p.parse_args()
    if a.design:designs(a.design)
    else:evaluate(a.kind,a.reps)
