"""Fixed-query-budget audits on nested, label-blind SAL candidate subsets."""
from pathlib import Path
import json
import numpy as np
from threadpoolctl import threadpool_limits
from selection_weights import fast_weights
from corpus_utils import seed_for, weighted_sums
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/pool_scaling'
def main():
    OUT.mkdir(exist_ok=True,parents=True)
    plan={'pool_sizes':[32,128,512,2048],'query_budgets':[256,512,1024],'replications':1000,
          'sources':{'SAL_1B':'results/prepared/sal_2048_arrays.npz',
                     'SAL_3B':'results/large_pool/SAL_3B_2048_arrays.npz'},
          'methods':['uniform','target_mixture','geometric_grid','harmonic','envelope'],
          'selection':'one uniform candidate permutation per pool, independently of scores/outcomes; nested prefixes, ranked by original fixed order',
          'estimand':'fixed curve of each reduced candidate pool; no change in generator/decoding across L',
          'se':'conditional on fixed reduced corpora; paired within each comparison'}
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');rows=[]
    for name,path in plan['sources'].items():
        z=np.load(ROOT/path);Y0=z['Y'];M=Y0.shape[0]
        perm=np.argsort(np.random.default_rng(seed_for('subset_'+name)).random(Y0.shape),axis=1)
        arrays={}
        for L in plan['pool_sizes']:
            ids=np.sort(perm[:,:L],axis=1);Y=np.take_along_axis(Y0,ids,axis=1)
            A=fast_weights(L);b=A.max(0);grid=np.unique(np.r_[2**np.arange(int(np.log2(L))+1),L]).astype(int)-1
            h=1/np.arange(L,0,-1);q={'uniform':np.full(L,1/L),'target_mixture':A.mean(0),
                'geometric_grid':A[grid].mean(0),'harmonic':h/h.sum(),'envelope':b/b.sum()}
            truth=A@Y.mean(0);arrays[f'indices_{L}']=ids;arrays[f'Y_{L}']=Y
            for T in plan['query_budgets']:
                rng=np.random.default_rng(seed_for(f'pool_scaling_{name}_{L}_{T}'))
                ii=rng.integers(M,size=(1000,T));u=rng.random((1000,T));errors=[]
                for method in plan['methods']:
                    prop=q[method];rr=np.minimum(np.searchsorted(prop.cumsum(),u),L-1)
                    est=.5+(weighted_sums(rr,Y[ii,rr]-.5,L)/prop)@A.T/T
                    errors.append(abs(est-truth).max(1))
                errors=np.stack(errors,axis=1);arrays[f'errors_{L}_{T}']=errors
                for j,method in enumerate(plan['methods']):
                    d=errors[:,j]-errors[:,-1]
                    rows.append({'case':name,'M':M,'L':L,'T':T,'method':method,
                                 'mean':float(errors[:,j].mean()),'se':float(errors[:,j].std(ddof=1)/np.sqrt(1000)),
                                 'paired_mean':float(d.mean()),'paired_se':float(d.std(ddof=1)/np.sqrt(1000))})
            print(name,L,'done',flush=True)
        np.savez_compressed(OUT/(name+'_replications.npz'),**arrays)
    (OUT/'summary.json').write_text(json.dumps({'rows':rows},indent=2)+'\n')
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
