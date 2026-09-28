"""Whole-pool baseline and fixed tie-order sensitivity experiments."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
from corpus_utils import seed_for, weighted_sums
from selection_weights import fast_weights
from datasets import datasets, summarize

R = Path(__file__).resolve().parents[1]
OUT = R / 'results/pool_comparison'
METHODS = ['envelope', 'harmonic', 'generic_minimax', 'gaussian_width']


def save(name, value):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pool():
    rows=[]
    for kind in ['existing', 'wmt', '1024', '2048']:
        for case,Y in datasets(kind):
            M,L=Y.shape; n=512 if L<=256 else 2*L
            A=fast_weights(L); truth=A@Y.mean(0); h,e=divmod(n,L)
            rng=np.random.default_rng(seed_for(f'whole_pool_{case}_{n}'))
            est=np.empty((1000,L)); pool_curves=Y@A.T; first={}
            for j in range(1000):
                ids=rng.choice(M, h+bool(e), replace=False)
                if e:
                    ranks=rng.choice(L, e, replace=False)
                    means=Y[ids[:h]].mean(0)
                    means[ranks]=(h*means[ranks]+Y[ids[-1],ranks])/(h+1)
                    est[j]=A@means
                else:
                    ranks=np.array([],int); est[j]=pool_curves[ids].mean(0)
                if j==0:
                    first=dict(pool_indices=ids.tolist(), remainder_ranks=ranks.tolist(), estimate=est[j].tolist())
                    address=[(int(i),r) for i in ids[:h] for r in range(L)]
                    if e:address += [(int(ids[-1]),int(r)) for r in ranks]
                    assert len(address)==len(set(address))==n
                    direct=np.array([np.mean([Y[i,r] for i,rr in address if rr==r]) for r in range(L)])
                    assert np.max(abs(A@direct-est[j]))<1e-12
            err=abs(est-truth).max(1)
            np.savez_compressed(OUT/f'pool_errors_{case}.npz',error=err)
            row=dict(case=case,M=M,L=L,n=n,replications=1000,mean_sup_error=float(err.mean()),
                     se_sup_error=float(err.std(ddof=1)/np.sqrt(1000)),q95_sup_error=float(np.quantile(err,.95)),
                     first_audit=first,truth=truth.tolist(),labels_verified=n)
            rows.append(row); print(case,row['mean_sup_error'],flush=True)
    save('whole_pool.json',dict(rows=rows))


def ties(task):
    L=[256,1024,2048][task//3]; tie_seed=task%3
    source=R/('results/sal_labels/sal_arrays.npz' if L==256 else f'results/prepared/sal_{L}_arrays.npz')
    z=np.load(source); Y=z['Y']; S=z['S']; M=Y.shape[0]; assert Y.shape==S.shape
    # Arrays are score-sorted. Stable lexicographic order keeps unequal scores fixed.
    assert np.all(np.diff(S,axis=1)>=0)
    rng=np.random.default_rng(seed_for(f'tie_order_{L}_{tie_seed}'))
    perm=np.lexsort((rng.random(S.shape),S),axis=1)
    assert np.array_equal(np.take_along_axis(S,perm,1),S)
    Y=np.take_along_axis(Y,perm,1); n=2*L
    A=fast_weights(L); truth=A@Y.mean(0)
    design=json.loads((R/f'results/audits/designs_{L}.json').read_text())
    qs={k:np.array(design['q'][k]) for k in METHODS}
    old=json.loads((R/f'results/audits/estimation_SAL_{L}.json').read_text())
    plan=next(x for x in old['designs'] if x['n']==n)
    quotas={k:np.array(plan['quotas'][k]) for k in METHODS}
    estimates={k:np.empty((1000,L)) for k in METHODS}; rows=[]; raw={}
    rng=np.random.default_rng(seed_for(f'tie_quota_{L}_{tie_seed}'))
    for start in range(0,1000,20):
        pp=np.argsort(rng.random((L,20,M)),axis=2)
        cum=np.take_along_axis(np.broadcast_to(Y.T[:,None,:],pp.shape),pp,axis=2).cumsum(2)
        for k,ns in quotas.items():
            assert ns.sum()==n and ns.min()>=1 and ns.max()<=M
            estimates[k][start:start+20]=(cum[np.arange(L),:,ns-1].T/ns)@A.T
    for protocol in ['distinct','iid']:
        if protocol=='iid':
            rng=np.random.default_rng(seed_for(f'tie_iid_{L}_{tie_seed}'))
            ii=rng.integers(M,size=(1000,n));u=rng.random((1000,n))
            for k,q in qs.items():
                rr=np.minimum(np.searchsorted(q.cumsum(),u),L-1)
                estimates[k]=.5+(weighted_sums(rr,Y[ii,rr]-.5,L)/q)@A.T/n
        base=abs(estimates['envelope']-truth).max(1)
        for k,v in estimates.items():
            err=abs(v-truth).max(1); raw[protocol+'_'+k]=err
            rows.append(dict(protocol=protocol,method=k,mean_sup_error=float(err.mean()),
                             se_sup_error=float(err.std(ddof=1)/np.sqrt(1000)),q95_sup_error=float(np.quantile(err,.95)),
                             paired_difference=summarize(err-base),first_estimate=v[0].tolist()))
    np.savez_compressed(OUT/f'tie_errors_{L}_{tie_seed}.npz',**raw)
    save(f'ties_{L}_{tie_seed}.json',dict(L=L,M=M,n=n,tie_seed=tie_seed,replications=1000,
          source_sha256=digest(source),
          reference_max_change=float(abs(truth-np.array(old['truth'])).max()),truth=truth.tolist(),rows=rows))
    print(L,tie_seed,'complete',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pool',action='store_true');p.add_argument('--tie-task',type=int)
    a=p.parse_args()
    if a.pool:pool()
    else:ties(a.tie_task)
