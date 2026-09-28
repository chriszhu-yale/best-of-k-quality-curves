from pathlib import Path
import argparse
import json
import time
import numpy as np
from corpus_utils import cases, seed_for, weighted_sums, metrics as base_metrics
from selection_weights import fast_weights
from numerical_designs import minimax, width, round_quotas
from additive_quotas import quotas
from proportional_quotas import proportional_quotas
from cover_band import cover_radius, serfling_proxy
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'results/prepared'
def metrics(est, truth, *args):
    """Use the first budget among numerical ties in the selected maximum."""
    row=base_metrics(est,truth,*args)
    selected=np.argmax(est >= est.max(axis=1,keepdims=True)-1e-12,axis=1)
    row['selection_regret']=float(np.mean(truth.max()-truth[selected]))
    row['selection_tie_tolerance']=1e-12
    return row
def save(name,data):
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/name).write_text(json.dumps(data,indent=2)+'\n')
def datasets(kind):
    if kind=='wmt':
        with np.load(OUT/'wmt_arrays.npz') as z:
            for key in sorted(z.files):
                if key.endswith('_Y'): yield key[:-2],z[key]
    elif kind=='existing':
        with np.load(OUT/'existing_arrays.npz') as z:
            for name in sorted(z.files): yield name,z[name]
    else:
        L=int(kind)
        yield f'SAL_{L}',np.load(OUT/f'sal_{L}_arrays.npz')['Y']
def designs(L):
    path=OUT/f'designs_{L}.json'
    A=fast_weights(L);b=A.max(0);q=b/b.sum()
    if path.exists():
        d=json.loads(path.read_text()); return A,{k:np.array(v) for k,v in d['q'].items()},d
    mm,mi=minimax(A,tolerance=1e-6)
    gw,gi=width(A,{'envelope':q,'generic_minimax':mm})
    qs=dict(uniform=np.ones(L)/L,target_mixture=A.mean(0),envelope=q,generic_minimax=mm,gaussian_width=gw)
    d=dict(L=L,B=float(b.sum()),q={k:v.tolist() for k,v in qs.items()},mmv=mi,gw=gi,
           gamma={k:float(np.min(v/q)) for k,v in qs.items()},
           exact_worst_second_moment={k:float(np.max((A*A/v).sum(1))) for k,v in qs.items()})
    save(path.name,d); print('design',L,mi,flush=True)
    return A,qs,d
def summarize(x):
    x=np.asarray(x)
    return dict(mean=float(x.mean()),se=float(x.std(ddof=1)/np.sqrt(len(x))))
