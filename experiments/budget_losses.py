"""Replay iid audits to measure grid resolution and budget-selection loss."""
from pathlib import Path
from fractions import Fraction as F
from math import comb
import json
import numpy as np
from corpus_utils import seed_for, weighted_sums
from datasets import datasets
from selection_weights import fast_weights

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/pilot_prediction'

def stats(x):
    return dict(mean=float(np.mean(x)),se=float(np.std(x,ddof=1)/np.sqrt(len(x))))

def main():
    rows=[];saved={};differences=[]
    methods=['uniform','target_mixture','envelope','generic_minimax','gaussian_width','harmonic']
    for kind in ['existing','wmt','1024','2048']:
        for name,Y in datasets(kind):
            M,L=Y.shape;T=512 if L<=256 else 2*L
            A=fast_weights(L);truth=A@Y.mean(0)
            old=json.loads((ROOT/f'results/audits/estimation_{name}.json').read_text())
            design=json.loads((ROOT/f'results/audits/designs_{L}.json').read_text())
            grid=np.unique(np.r_[2**np.arange(int(np.floor(np.log2(L)))+1),L]).astype(int)-1
            rng=np.random.default_rng(seed_for(f'audit_iid_{name}_{T}'))
            ii=rng.integers(M,size=(1000,T));u=rng.random((1000,T))
            for method in methods:
                q=np.array(design['q'][method]);r=np.minimum(np.searchsorted(q.cumsum(),u),L-1)
                est=.5+(weighted_sums(r,Y[ii,r]-.5,L)/q)@A.T/T
                err=abs(est-truth).max(1);griderr=abs(est[:,grid]-truth[grid]).max(1)
                row=dict(case=name,L=L,T=T,method=method,full_error=stats(err),grid_error=stats(griderr),
                         error_difference=stats(err-griderr),regrets={})
                metrics={'full_error':err,'grid_error':griderr}
                for rho in [0.,.1]:
                    cost=rho*np.arange(L)/(L-1);utility=truth-cost;value=est-cost
                    ix=np.argmax(value>=value.max(1,keepdims=True)-1e-12,axis=1)
                    vg=value[:,grid];ixg=grid[np.argmax(vg>=vg.max(1,keepdims=True)-1e-12,axis=1)]
                    regret=utility.max()-utility[ix];gr=utility.max()-utility[ixg]
                    row['regrets'][str(rho)]=dict(full=stats(regret),grid=stats(gr),
                        grid_minus_full=stats(gr-regret),exact_grid_loss=float(utility.max()-utility[grid].max()))
                    metrics[f'regret_{rho}']=regret;metrics[f'grid_regret_{rho}']=gr
                ref=next(x for x in old['rows'] if x['protocol']=='iid' and x['m']==T and x['method']==method)
                differences.extend([abs(err.mean()-ref['mean_sup_error']),
                                    abs(row['regrets']['0.0']['full']['mean']-ref['selection_regret'])])
                rows.append(row)
                for key,val in metrics.items():saved[f'{name}__{method}__{key}']=val
            print(name,flush=True)
    assert len(rows)==26*6 and max(differences)<1e-12
    A4=[[F(comb(r-1,k-1),comb(4,k)) if r>=k else F(0) for r in range(1,5)] for k in range(1,5)]
    mus=[[F(25,100),F(30,100),F(65,100),F(80,100)],
         [F(15,100),F(50,100),F(55,100),F(80,100)]]
    curves=[[sum(a*m for a,m in zip(row,mu)) for row in A4] for mu in mus]
    assert all(curves[0][i]==curves[1][i] for i in [0,1,3])
    utility=[[x-F(k,20) for k,x in enumerate(c)] for c in curves]
    assert [max(range(4),key=lambda i:u[i])+1 for u in utility]==[3,4]
    example=dict(rank_means=[[str(x) for x in mu] for mu in mus],curves=[[str(x) for x in c] for c in curves],
                 cost='(k-1)/20',optimal_budgets=[3,4])
    np.savez_compressed(OUT/'decision_replications.npz',**saved)
    (OUT/'decisions.json').write_text(json.dumps(dict(rows=rows,max_replay_difference=max(differences),
                                                   exact_grid_counterexample=example),indent=2)+'\n')
    print(json.dumps(dict(rows=len(rows),max_replay_difference=max(differences),example=example),indent=2))

if __name__=='__main__':main()
