"""Paid score prediction and residual-aware allocation under independent queries.

The protocol is fixed in results/pilot_prediction/experiment_plan.json. Both pilot
fractions are reported. All queries, including pilot and repeated records,
count toward T. The post-pilot estimator is conditionally unbiased.
"""
from pathlib import Path
import argparse, hashlib, json, multiprocessing as mp, time
import numpy as np
from corpus_utils import cases, seed_for
from numerical_designs import minimax
from selection_weights import fast_weights

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/pilot_prediction'
DATA={}

def atomic_json(path, value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)

def prepare():
    values={}; descriptions=[]
    fixed=np.load(ROOT/'results/prepared/existing_arrays.npz')
    source=list(cases())
    for L in [256,1024,2048]:
        path=ROOT/'results/sal_labels/sal_arrays.npz' if L==256 else ROOT/f'results/prepared/sal_{L}_arrays.npz'
        z=np.load(path)
        source.append((f'SAL_{L}',z['S'],z['Y'],{}))
    for name,S,Y,_ in source:
        if name in fixed.files:assert np.array_equal(Y,fixed[name])
        edges=np.unique(np.quantile(S,[1/6,2/6,3/6,4/6,5/6]))
        bins=np.searchsorted(edges,S,side='right').astype(np.int8)
        values[name+'__Y']=Y;values[name+'__bins']=bins
        descriptions.append(dict(case=name,M=len(Y),L=Y.shape[1],score_edges=edges.tolist(),bins=len(edges)+1))
    np.savez_compressed(OUT/'learning_arrays.npz',**values)
    tasks=[]
    for d in descriptions:
        budgets=[512] if d['L']<=32 else [2*d['L'],8*d['L']]
        for n in budgets:
            for fraction in [.125,.25]:tasks.append(dict(case=d['case'],budget=n,pilot_fraction=fraction))
    atomic_json(OUT/'learning_tasks.json',dict(arrays=descriptions,tasks=tasks,
        array_sha256=hashlib.sha256((OUT/'learning_arrays.npz').read_bytes()).hexdigest()))
    print(json.dumps(dict(settings=len(descriptions),tasks=len(tasks)),indent=2))

def initialize(name,budget,fraction):
    z=np.load(OUT/'learning_arrays.npz');Y=z[name+'__Y'];bins=z[name+'__bins']
    M,L=Y.shape;A=fast_weights(L);b=A.max(0);q=b/b.sum();nb=int(bins.max())+1
    H=np.stack([(bins==j).mean(0) for j in range(nb)],axis=1)
    DATA.update(name=name,N=budget,pilot=int(budget*fraction),Y=Y,bins=bins,M=M,L=L,A=A,
                q=q,qcdf=q.cumsum(),nb=nb,W=A@H,groups=np.floor(np.log2(np.arange(L,0,-1))).astype(int))

def draw_ranks(u,q):
    return np.minimum(np.searchsorted(np.cumsum(q),u),len(q)-1)

def replication(j):
    d=DATA;N=d['N'];p=d['pilot'];n=N-p;L=d['L'];Y=d['Y'];bins=d['bins'];A=d['A'];q=d['q']
    rng=np.random.default_rng(seed_for(f"pilot_iid_{d['name']}_{N}_{j}"))
    ii=rng.integers(d['M'],size=N);u=rng.random(N);rr=draw_ranks(u,q)
    base=.5+A@np.bincount(rr,weights=(Y[ii,rr]-.5)/q[rr],minlength=L)/N
    rp=rr[:p];bp=bins[ii[:p],rp];yp=Y[ii[:p],rp]
    counts=np.bincount(bp,minlength=d['nb']);sums=np.bincount(bp,weights=yp,minlength=d['nb'])
    g=(sums+2)/(counts+4);G=d['W']@g
    def estimate(r,qnew):
        residual=Y[ii[p:],r]-g[bins[ii[p:],r]]
        return G+A@np.bincount(r,weights=residual/qnew[r],minlength=L)/n
    score_env=estimate(rr[p:],q)
    residual2=(yp-g[bp])**2
    nr=np.bincount(rp,minlength=L);rss=np.bincount(rp,weights=residual2,minlength=L)
    gn=np.bincount(d['groups'],weights=nr);gs=np.bincount(d['groups'],weights=rss)
    global_moment=float(residual2.mean())
    group_moment=np.divide(gs,gn,out=np.full_like(gs,global_moment),where=gn>0)
    v=np.maximum((rss+4*group_moment[d['groups']])/(nr+4),1e-4)
    learned,info=minimax(A*np.sqrt(v),tolerance=1e-4,maxiter=60)
    assert info['converged'],(d['name'],j,info)
    rl=draw_ranks(u[p:],learned);score_mmv=estimate(rl,learned)
    est=np.stack([base,score_env,score_mmv])
    first=None
    if j==0:
        residual_mean=np.array([(Y[:,r]-g[bins[:,r]]).mean() for r in range(L)])
        assert np.max(abs(G+A@residual_mean-A@Y.mean(0)))<1e-12
        first=dict(pilot_pools=ii[:p].tolist(),pilot_ranks=rp.tolist(),post_pools=ii[p:].tolist(),
                   base_ranks=rr.tolist(),post_learned_ranks=rl.tolist(),score_bin_predictions=g.tolist(),
                   residual_moments=v.tolist(),learned_proposal=learned.tolist(),estimates=est.tolist())
    distinct=[len(np.unique(ii*L+rr)),len(np.unique(ii*L+rr)),
              len(np.unique(np.r_[ii[:p]*L+rp,ii[p:]*L+rl]))]
    return j,est,distinct,info['relative_gap'],float(abs(learned-q).sum()/2),first

def summarize(x):
    x=np.asarray(x);return dict(mean=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(len(x))))

def run(task,reps,workers):
    tasks=json.loads((OUT/'learning_tasks.json').read_text())['tasks'];spec=tasks[task]
    name=spec['case'];N=spec['budget'];fraction=spec['pilot_fraction'];start=time.perf_counter()
    initialize(name,N,fraction);d=DATA;L=d['L'];truth=d['A']@d['Y'].mean(0)
    est=np.empty((reps,3,L));unique=np.empty((reps,3));gaps=[];shifts=[];first=None
    if workers==1:
        iterator=map(replication,range(reps));pool=None
    else:
        pool=mp.get_context('spawn').Pool(workers,initializer=initialize,initargs=(name,N,fraction))
        iterator=pool.imap_unordered(replication,range(reps),chunksize=2)
    for completed,(j,e,c,gap,tv,record) in enumerate(iterator,1):
        est[j]=e;unique[j]=c;gaps.append(gap);shifts.append(tv)
        if record is not None:first=record
        if completed%100==0:print(f'task {task}: {completed}/{reps}',flush=True)
    if pool is not None:pool.close();pool.join()
    grid=np.unique(np.r_[2**np.arange(int(np.floor(np.log2(L)))+1),L]).astype(int)-1
    error=np.max(abs(est-truth),axis=2);grid_error=np.max(abs(est[:,:,grid]-truth[grid]),axis=2)
    rows=[];losses={}
    for rho in [0.,.1]:
        cost=rho*np.arange(L)/(L-1);utility=truth-cost
        value=est-cost
        chosen=np.argmax(value>=value.max(2,keepdims=True)-1e-12,axis=2)
        vg=value[:,:,grid];kg=grid[np.argmax(vg>=vg.max(2,keepdims=True)-1e-12,axis=2)]
        losses[f'regret_{rho}']=utility.max()-utility[chosen]
        losses[f'grid_regret_{rho}']=utility.max()-utility[kg]
    for j,method in enumerate(['envelope','score_envelope','pilot_mmv']):
        err=est[:,j]-truth;bias=err.mean(0);se=err.std(0,ddof=1)/np.sqrt(reps)
        rows.append(dict(method=method,mean_sup_error=summarize(error[:,j]),grid_sup_error=summarize(grid_error[:,j]),
            paired_vs_envelope=summarize(error[:,j]-error[:,0]),q95_sup_error=float(np.quantile(error[:,j],.95)),
            mean_distinct_labels=float(unique[:,j].mean()),max_mc_bias=float(abs(bias).max()),
            max_abs_bias_z=float(np.max(abs(bias)/np.maximum(se,1e-15))),
            regrets={k:summarize(v[:,j]) for k,v in losses.items()}))
    stem=f'learning_{task:02d}'
    np.savez_compressed(OUT/(stem+'_replications.npz'),error=error,grid_error=grid_error,**losses)
    atomic_json(OUT/(stem+'.json'),dict(task=task,**spec,M=d['M'],L=L,replications=reps,pilot=int(N*fraction),
        rows=rows,max_solver_gap=max(gaps),mean_proposal_tv=float(np.mean(shifts)),first_replication=first,
        seconds=time.perf_counter()-start))
    print(json.dumps(dict(task=task,seconds=time.perf_counter()-start,errors={r['method']:r['mean_sup_error'] for r in rows})),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--task',type=int)
    parser.add_argument('--reps',type=int,default=1000);parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.prepare:prepare()
    else:run(args.task,args.reps,args.workers)
