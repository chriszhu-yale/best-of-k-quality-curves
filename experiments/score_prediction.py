"""Prespecified score-prediction comparisons at a common total query budget.

The allocation and prediction axes are separated. No full outcomes select
models, score maps, budgets, or tuning. Isotonic plug-in uses all T labels;
corrected isotonic uses a T/8 uniform-record pilot and T-p Envelope queries.
"""
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits
from corpus_utils import cases, seed_for, weighted_sums
from selection_weights import fast_weights

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/prediction'

def save(path,obj):
    path.write_text(json.dumps(obj,indent=2)+'\n')

def source_cases():
    yield from ((n,s,y) for n,s,y,_ in cases())
    z=np.load(ROOT/'results/prepared/wmt_arrays.npz')
    for key in z.files:
        if key.endswith('_Y'):yield key[:-2],z[key[:-2]+'_S'],z[key]
    for L in [256,1024,2048]:
        path=ROOT/'results/sal_labels/sal_arrays.npz' if L==256 else ROOT/f'results/prepared/sal_{L}_arrays.npz'
        z=np.load(path);yield f'SAL_{L}',z['S'],z['Y']
    folder=ROOT/'results/large_pool'
    for p in sorted(folder.glob('*_arrays.npz')):
        if '_rechecked_' in p.name or '_last_' in p.name:continue
        z=np.load(p);yield p.name.removesuffix('_arrays.npz'),z['S'],z['Y']

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    plan={'replications':1000,'pilot_fraction':.125,'budgets':'512 for L<=32; 2L otherwise',
          'isotonic':'increasing least squares, clipped endpoint extrapolation, uniform-record training draws',
          'score_maps':{'SummEval':'released 1--5 ratings map to [0,1]; fluency judge 1--3 maps to [0,1]',
                        'WMT22':'GEMBA direct-assessment score divided by 100',
                        'SAL/RLHFlow':'released bounded reward score, without calibration'},
          'methods':['envelope_half','uniform_score','envelope_score','isotonic_plugin','envelope_isotonic'],
          'no_probability_map_for_PPE':True,'selection':'all 34 primary settings; all outcomes retained',
          'interpretation':'record-specific prediction plus importance correction; no claimed reproduction of tuned StratPPI',
          'cases':[]}
    for name,S,Y in source_cases():
        assert S.shape==Y.shape and np.isfinite(S).all()
        raw=None
        if name.startswith('SummEval'):raw=S*(2 if '_fluency_' in name else 1)
        elif name.startswith('WMT22'):raw=S/100
        elif name.startswith(('SAL','RLH')):raw=S
        if raw is not None:assert np.all((raw>=0)&(raw<=1)),(name,raw.min(),raw.max())
        arrays={'S':S,'Y':Y}
        if raw is not None:arrays['raw_prediction']=raw
        path=OUT/(name+'_inputs.npz');np.savez_compressed(path,**arrays)
        plan['cases'].append({'name':name,'M':len(Y),'L':Y.shape[1],'T':512 if Y.shape[1]<=32 else 2*Y.shape[1],
                              'score_prediction':raw is not None,'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    assert len(plan['cases'])==34,len(plan['cases'])
    save(OUT/'plan.json',plan)
    print('Prepared',len(plan['cases']),'settings',flush=True)

class RankScoreMean:
    """Exact rank means of a piecewise-linear isotonic prediction.

    Prefix sums evaluate each linear segment without predicting every corpus
    entry in every replication. No outcome labels enter these precomputations.
    """
    def __init__(self,S):
        self.M,self.L=S.shape
        self.s=np.sort(S.T,axis=1)
        self.prefix=np.c_[np.zeros(self.L),self.s.cumsum(1)]
        self.shift=np.arange(self.L)*(np.ptp(S)+1)
        self.flat=(self.s+self.shift[:,None]).ravel()
    def __call__(self,model):
        x=model.X_thresholds_;y=model.y_thresholds_
        if len(x)==1:return np.full(self.L,y[0])
        slopes=np.diff(y)/np.diff(x)
        changes=np.diff(np.r_[0.,slopes,0.])
        mean=np.full(self.L,y[0])
        for point,change in zip(x,changes):
            if change==0:continue
            n=np.searchsorted(self.flat,point+self.shift,side='right')-np.arange(self.L)*self.M
            n=np.clip(n,0,self.M)
            pos=(self.prefix[:,-1]-self.prefix[np.arange(self.L),n]-point*(self.M-n))/self.M
            mean+=change*pos
        assert np.all((-1e-7<=mean)&(mean<=1+1e-7)),(mean.min(),mean.max())
        return mean

def stats(a):return {'mean':float(np.mean(a)),'se':float(np.std(a,ddof=1)/np.sqrt(len(a)))}

def run(spec,reps):
    name=spec['name'];start=time.perf_counter();z=np.load(OUT/(name+'_inputs.npz'))
    S,Y=z['S'],z['Y'];M,L=Y.shape;T=spec['T'];p=T//8
    A=fast_weights(L);b=A.max(0);q=b/b.sum();truth=A@Y.mean(0);scorer=RankScoreMean(S)
    methods=['envelope_half','isotonic_plugin','envelope_isotonic']
    if spec['score_prediction']:methods+=['uniform_score','envelope_score']
    estimates={m:np.zeros((reps,L)) for m in methods}
    # Shared draw variables pair allocations; independent queries charge repeats.
    rng=np.random.default_rng(seed_for('score_prediction_'+name))
    ii=rng.integers(M,size=(reps,T));u=rng.random((reps,T));rr=np.searchsorted(q.cumsum(),u);rr=np.minimum(rr,L-1)
    ru=np.minimum((u*L).astype(int),L-1)
    estimates['envelope_half']=.5+(weighted_sums(rr,Y[ii,rr]-.5,L)/q)@A.T/T
    if spec['score_prediction']:
        g=z['raw_prediction'];G=A@g.mean(0)
        for method,rank,proposal in [('uniform_score',ru,np.full(L,1/L)),('envelope_score',rr,q)]:
            estimates[method]=G+(weighted_sums(rank,Y[ii,rank]-g[ii,rank],L)/proposal)@A.T/T
    first={}
    for j in range(reps):
        model=IsotonicRegression(increasing=True,out_of_bounds='clip',y_min=0,y_max=1)
        model.fit(S[ii[j],ru[j]],Y[ii[j],ru[j]])
        predmean=scorer(model);estimates['isotonic_plugin'][j]=A@predmean
        if j<3:assert np.max(abs(predmean-model.predict(S.ravel()).reshape(M,L).mean(0)))<1e-8
        model.fit(S[ii[j,:p],ru[j,:p]],Y[ii[j,:p],ru[j,:p]])
        predmean=scorer(model);G=A@predmean
        ranks=rr[j,p:];pools=ii[j,p:]
        residual=Y[pools,ranks]-model.predict(S[pools,ranks])
        estimates['envelope_isotonic'][j]=G+A@np.bincount(ranks,weights=residual/q[ranks],minlength=L)/(T-p)
        if j<3:
            fullg=model.predict(S.ravel()).reshape(M,L)
            assert np.max(abs(predmean-fullg.mean(0)))<1e-8
            assert np.max(abs(G+A@(Y-fullg).mean(0)-truth))<1e-8
        if j==0:first={'pools':ii[j].tolist(),'uniform_ranks':ru[j].tolist(),'envelope_ranks':rr[j].tolist(),
                        'pilot':p,'predictor_x':model.X_thresholds_.tolist(),'predictor_y':model.y_thresholds_.tolist(),
                        'estimates':{k:v[0].tolist() for k,v in estimates.items()}}
    errors=np.stack([np.max(abs(estimates[m]-truth),axis=1) for m in methods],axis=1)
    rows=[]
    for j,m in enumerate(methods):
        bias=(estimates[m]-truth).mean(0)
        rows.append({'method':m,'error':stats(errors[:,j]),'paired_vs_envelope':stats(errors[:,j]-errors[:,0]),
                     'q95_error':float(np.quantile(errors[:,j],.95)),'max_mc_bias':float(abs(bias).max())})
    np.savez_compressed(OUT/(name+'_replications.npz'),error=errors,methods=np.array(methods))
    save(OUT/(name+'.json'),{'case':name,'M':M,'L':L,'T':T,'reps':reps,'rows':rows,'first':first,
                           'seconds':time.perf_counter()-start})
    print(name, {r['method']:round(r['error']['mean'],5) for r in rows},flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare',action='store_true');ap.add_argument('--reps',type=int,default=1000)
    ap.add_argument('--case',default='');args=ap.parse_args()
    with threadpool_limits(limits=1):
        if args.prepare:prepare()
        else:
            for spec in json.loads((OUT/'plan.json').read_text())['cases']:
                if args.case and args.case not in spec['name']:continue
                run(spec,args.reps)
