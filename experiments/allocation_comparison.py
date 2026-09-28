"""Geometric-grid allocation audit using the fixed paired protocol.

All 26 settings and Table 3 budgets are retained. Every proposal uses the same
draw uniforms, pool indices, g=1/2, and 1,000 replications. Full error vectors and
all design probabilities are retained for paired comparisons and reproduction.
"""
from pathlib import Path
import json
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
from threadpoolctl import threadpool_limits
from corpus_utils import seed_for, weighted_sums
from datasets import datasets
from selection_weights import fast_weights
from proportional_quotas import proportional_quotas
from additive_quotas import quotas

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/allocation'
METHODS = ['uniform', 'target_mixture', 'geometric_grid', 'harmonic', 'dyadic',
           'generic_minimax', 'gaussian_width', 'envelope']
LABELS = dict(uniform='Uniform', target_mixture='Target-mixture',
              geometric_grid='Grid-mixture', harmonic='Harmonic', dyadic='Dyadic',
              generic_minimax='MMV', gaussian_width='GW', envelope='Envelope')


def summary(x):
    return dict(mean=float(np.mean(x)), se=float(np.std(x, ddof=1)/np.sqrt(len(x))))


def design(L):
    A = fast_weights(L)
    raw = json.loads((ROOT / f'results/audits/designs_{L}.json').read_text())
    qs = {m: np.array(q) for m, q in raw['q'].items()}
    grid = sorted(set([2**j for j in range(L.bit_length())] + [L]))
    qs['geometric_grid'] = A[np.array(grid)-1].mean(0)
    b = A.max(0)
    rows = {}
    for m in METHODS:
        q = qs[m]
        assert (q > 0).all() and abs(q.sum()-1) < 1e-12
        ratios = b/q
        rows[m] = dict(q=q.tolist(), D=float(ratios.max()),
                       D_worst_rank=int(ratios.argmax()+1),
                       V=float(((A*A)/q).sum(1).max()),
                       top_mass=float(q[-1]), lowest_mass=float(q[0]))
    assert rows['geometric_grid']['D'] <= 2*len(grid)+1e-12
    assert abs(rows['geometric_grid']['D']-len(grid)) < 1e-10
    d = dict(L=L, K=grid, B=float(b.sum()),
             H=float(np.sum(1/np.arange(1,L+1))), methods=rows)
    return A, qs, d


def theory_checks():
    checked=[]
    for L in [*range(2,257), 511,512,513,1023,1024,1025,2048]:
        A=fast_weights(L)
        K=sorted(set([2**j for j in range(L.bit_length())]+[L]))
        q=A[np.array(K)-1].mean(0)
        D=float((A.max(0)/q).max())
        s=np.arange(L,0,-1,dtype=float)
        mix=(L+1)/(L*s*(s+1))
        assert np.max(abs(A.mean(0)-mix))<1e-12
        assert abs(D-len(K))<1e-10
        # Exact nonincreasing a_{kr}/k establishes the grid proof.
        assert np.max(np.diff(A/np.arange(1,L+1)[:,None],axis=0))<=1e-14
        checked.append(dict(L=L,grid_size=len(K),D=D))
    (OUT/'theory_checks.json').write_text(json.dumps(dict(
        cases=checked, exact_grid_identity='D(q_grid)=|K|',
        exact_target_mixture='q_r=(L+1)/(L*s*(s+1)), s=L-r+1'),indent=2)+'\n')
    qchecks=[]
    for L in [2,3,14,16,32,256]:
        A=fast_weights(L);b=A.max(0)
        s=np.arange(L,0,-1,dtype=float)
        block=np.floor(np.log2(s)).astype(int);sizes=np.bincount(block)
        grid=sorted(set([2**j for j in range(L.bit_length())]+[L]))
        candidates={'envelope':b/b.sum(),'harmonic':(1/s)/sum(1/s),
                    'dyadic':1/(len(sizes)*sizes[block]),
                    'grid':A[np.array(grid)-1].mean(0)}
        for M in [2,5,100]:
            for n in sorted(set([L+1,min(2*L,M*L),M*L-1,M*L])):
                for method,q in candidates.items():
                    D=max(b/q)
                    for rule,factor,fn in [('P',2,proportional_quotas),('A',1,quotas)]:
                        nr=fn(q,n,M)
                        h=np.minimum((M-nr+1)/(M*nr),(M-nr)*(nr+1)/(M*nr**2))
                        kappa=float(max(b*h));bound=factor*D/(n-L)
                        assert kappa<=bound+1e-12
                        qchecks.append(dict(L=L,M=M,n=n,method=method,rule=rule,
                                            kappa=kappa,bound=float(bound)))
    (OUT/'quota_generalization_checks.json').write_text(json.dumps(dict(
        checks=qchecks,cases=len(qchecks)),indent=2)+'\n')


def finite():
    OUT.mkdir(parents=True,exist_ok=True)
    records=[]; reps=1000
    for kind in ['existing','wmt','1024','2048']:
        for name,Y in datasets(kind):
            M,L=Y.shape;A,qs,_=design(L);n=512 if L<=256 else 2*L
            truth=A@Y.mean(0)
            plan={m:proportional_quotas(qs[m],n,M) for m in ['envelope','geometric_grid','harmonic']}
            errors={m:np.empty(reps) for m in plan}
            rng=np.random.default_rng(seed_for(f'audit_quota_{name}_{n}'))
            for start in range(0,reps,20):
                batch=min(20,reps-start)
                perm=np.argsort(rng.random((L,batch,M)),axis=2)
                sample=np.take_along_axis(np.broadcast_to(Y.T[:,None,:],perm.shape),perm,2).cumsum(2)
                for m,quota in plan.items():
                    est=(sample[np.arange(L),:,quota-1].T/quota)@A.T
                    errors[m][start:start+batch]=abs(est-truth).max(1)
            old=json.loads((ROOT/f'results/audits/estimation_{name}.json').read_text())
            oldrow=next(r for r in old['rows'] if r['protocol']=='distinct' and r['m']==n and r['method']=='envelope')
            discrepancy=abs(errors['envelope'].mean()-oldrow['mean_sup_error'])
            assert discrepancy<1e-12,(name,discrepancy)
            old_harmonic=next(r for r in old['rows'] if r['protocol']=='distinct' and r['m']==n and r['method']=='harmonic')
            assert abs(errors['harmonic'].mean()-old_harmonic['mean_sup_error'])<1e-12
            row=dict(case=name,M=M,L=L,n=n,reps=reps,
                     envelope=summary(errors['envelope']),geometric_grid=summary(errors['geometric_grid']),harmonic=summary(errors['harmonic']),
                     paired_difference_from_envelope=summary(errors['geometric_grid']-errors['envelope']),
                     quotas={m:q.tolist() for m,q in plan.items()},
                     envelope_reproduction_error=discrepancy)
            np.savez_compressed(OUT/f'finite_errors_{name}.npz',**errors)
            (OUT/f'finite_result_{name}.json').write_text(json.dumps(row,indent=2)+'\n')
            records.append(row); print('finite',name,'complete',flush=True)
    groups=['PPE','SummEval','WMT22','SAL_256','SAL_1024','SAL_2048'];out={}
    for g in groups:
        rr=[r for r in records if r['case']==g or r['case'].startswith(g+'_')]
        out[g]={m:dict(mean=float(np.mean([r[m]['mean'] for r in rr])),
                      mean_within_setting_se=float(np.mean([r[m]['se'] for r in rr])))
                for m in ['envelope','geometric_grid','harmonic','paired_difference_from_envelope']}
    (OUT/'finite_summary.json').write_text(json.dumps(dict(protocol='distinct primary budgets; proportional quota',
        cases=len(records),groups=out),indent=2)+'\n')
    table=(ROOT/'artifacts/tables/quota_reference.tex').read_text()
    additions=[]
    for method,label in [('geometric_grid','Grid-mixture'),('harmonic','Harmonic')]:
        cells=[f"{out[g][method]['mean']*1000:.1f} ({out[g][method]['mean_within_setting_se']*1000:.1f})" for g in groups]
        additions.append(label+' & '+' & '.join(cells)+r' \\')
    table=table.replace('MMV &','\n'.join(additions)+'\nMMV &')
    (ROOT/'artifacts/tables/allocation_main.tex').write_text(table)


def write_tables():
    groups=['PPE','SummEval','WMT22','SAL_256','SAL_1024','SAL_2048']
    if (OUT/'finite_summary.json').exists():
        data=json.loads((OUT/'finite_summary.json').read_text())['groups']
        table=(ROOT/'artifacts/tables/quota_reference.tex').read_text()
        additions=[]
        for method,label in [('geometric_grid','Grid-mixture'),('harmonic','Harmonic')]:
            cells=[f"{data[g][method]['mean']*1000:.1f} ({data[g][method]['mean_within_setting_se']*1000:.1f})" for g in groups]
            additions.append(label+' & '+' & '.join(cells)+r' \\')
        table=table.replace('MMV &','\n'.join(additions)+'\nMMV &')
        (ROOT/'artifacts/tables/allocation_main.tex').write_text(table)
    if (OUT/'summary.json').exists():
        data=json.loads((OUT/'summary.json').read_text())['groups']
        table=(ROOT/'artifacts/tables/shape_reference.tex').read_text()
        cells=[f"{data[g]['geometric_grid']['mean']*1000:.1f} ({data[g]['geometric_grid']['mean_within_setting_se']*1000:.1f})" for g in groups]
        row='Grid-mixture & '+' & '.join(cells)+r' \\'
        table=table.replace('Harmonic &',row+'\nHarmonic &')
        (ROOT/'artifacts/tables/allocation_shape.tex').write_text(table)
        lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule',
               r'Method & PPE & SummEval & WMT & SAL 256 & SAL 1024 & SAL 2048 \\',r'\midrule']
        for method in ['geometric_grid','harmonic','dyadic','generic_minimax','gaussian_width','envelope']:
            cells=[f"{data[g][method]['mean']*1000:.1f} ({data[g][method]['mean_within_setting_se']*1000:.1f})" for g in groups]
            lines.append(LABELS[method]+' & '+' & '.join(cells)+r' \\')
        lines += [r'\bottomrule',r'\end{tabular}']
        (ROOT/'artifacts/tables/allocation_comparison.tex').write_text('\n'.join(lines)+'\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reps = 1000
    cache = {}
    records = []
    for kind in ['existing', 'wmt', '1024', '2048']:
        for name, Y in datasets(kind):
            M,L = Y.shape
            if L not in cache:
                cache[L] = design(L)
                (OUT/f'design_L{L}.json').write_text(json.dumps(cache[L][2], indent=2)+'\n')
            A, qs, d = cache[L]
            T = 512 if L <= 256 else 2*L
            truth = A @ Y.mean(0)
            rng = np.random.default_rng(seed_for(f'audit_iid_{name}_{T}'))
            pools = rng.integers(M, size=(reps,T))
            uniforms = rng.random((reps,T))
            errors = {}
            rmses = {}
            for m in METHODS:
                q = qs[m]
                ranks = np.minimum(np.searchsorted(q.cumsum(), uniforms), L-1)
                estimates = .5 + (weighted_sums(ranks,Y[pools,ranks]-.5,L)/q) @ A.T/T
                errors[m] = np.max(abs(estimates-truth), axis=1)
                rmses[m] = np.sqrt(np.mean((estimates-truth)**2, axis=0))
            old = json.loads((ROOT/f'results/audits/estimation_{name}.json').read_text())
            old_rows = {r['method']:r for r in old['rows'] if r['protocol']=='iid' and r['m']==T}
            checks = {m:abs(errors[m].mean()-old_rows[m]['mean_sup_error'])
                      for m in METHODS if m!='geometric_grid'}
            assert max(checks.values()) < 1e-12, (name, checks)
            methods = {m:dict(error=summary(errors[m]),
                              paired_difference_from_envelope=summary(errors[m]-errors['envelope']),
                              q95=float(np.quantile(errors[m],.95)),
                              worst_rmse=float(rmses[m].max())) for m in METHODS}
            record = dict(case=name,M=M,L=L,T=T,reps=reps, methods=methods,
                          existing_means_max_reproduction_error=max(checks.values()))
            np.savez_compressed(OUT/f'errors_{name}.npz', **errors)
            (OUT/f'result_{name}.json').write_text(json.dumps(record,indent=2)+'\n')
            records.append(record)
            print(name, 'complete', flush=True)
    assert len(records)==26, len(records)
    groups = ['PPE','SummEval','WMT22','SAL_256','SAL_1024','SAL_2048']
    expected = [15,4,4,1,1,1]
    aggregates = {}
    for g,n in zip(groups,expected):
        selected=[r for r in records if r['case']==g or r['case'].startswith(g+'_')]
        assert len(selected)==n,(g,len(selected))
        aggregates[g] = {m:dict(
            mean=float(np.mean([r['methods'][m]['error']['mean'] for r in selected])),
            mean_within_setting_se=float(np.mean([r['methods'][m]['error']['se'] for r in selected])),
            paired_mean=float(np.mean([r['methods'][m]['paired_difference_from_envelope']['mean'] for r in selected])),
            mean_within_setting_paired_se=float(np.mean([r['methods'][m]['paired_difference_from_envelope']['se'] for r in selected])))
            for m in METHODS}
    payload = dict(protocol='iid primary budgets; fixed paired seeds and complete setting set',
                   reps=reps,methods=METHODS,groups=aggregates,
                   reproduction_max_error=max(r['existing_means_max_reproduction_error'] for r in records))
    (OUT/'summary.json').write_text(json.dumps(payload,indent=2)+'\n')
    lines=[r'\begin{tabular}{lrrrrrr}',r'\toprule',
           r'Method & PPE & SummEval & WMT & SAL 256 & SAL 1024 & SAL 2048 \\',r'\midrule']
    for m in ['geometric_grid','harmonic','dyadic','generic_minimax','gaussian_width','envelope']:
        vals=[f"{aggregates[g][m]['mean']*1000:.1f} ({aggregates[g][m]['mean_within_setting_se']*1000:.1f})" for g in groups]
        lines.append(LABELS[m]+' & '+' & '.join(vals)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (ROOT/'artifacts/tables/allocation_comparison.tex').write_text('\n'.join(lines)+'\n')
    write_tables()
    print(json.dumps(payload,indent=2),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--finite',action='store_true');p.add_argument('--theory',action='store_true');p.add_argument('--tables',action='store_true')
    args=p.parse_args()
    with threadpool_limits(limits=4):
        if args.tables:write_tables()
        elif args.finite:finite()
        elif args.theory:theory_checks()
        else:main()
