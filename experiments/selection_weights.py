"""Selection coefficients and the fresh-Bernoulli full-curve experiment."""
from pathlib import Path
import csv
import itertools
import json
import math
import numpy as np
from corpus_utils import seed_for
from importance_designs import rank_weights

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/reference_checks'

def fast_weights(L):
    # P(max rank=r)=(k/r)*prod_{u=r+1}^L (1-k/u).
    # Row k starts at r=L, then recurses toward the smaller ranks.
    A=np.zeros((L,L));k=np.arange(1,L+1,dtype=float)
    A[:,-1]=k/L
    for r in range(L,1,-1):
        A[:,r-2]=A[:,r-1]*np.maximum(0,(r-k)/(r-1))
    assert np.max(abs(A.sum(1)-1))<2e-12
    return A

def main():
    for L in [2,3,5,16,32,64]:
        assert np.max(abs(fast_weights(L)-rank_weights(L,range(1,L+1))))<1e-13
    rows=[];reps=2000
    for L in [16,32,64,128,256,512,1024,2048,4096]:
        A=fast_weights(L);b=A.max(0);B=b.sum();q=b/B
        for schedule in ['log_only','log_log']:
            m=math.ceil(200*B*(1 if schedule=='log_only' else np.log(math.e*B)))
            rng=np.random.default_rng(seed_for(f'scale_{L}_{schedule}'))
            # This multinomial draw is exactly equivalent to m iid audits with
            # Y|r~Bernoulli(1/2), not a Gaussian approximation.
            counts=rng.multinomial(m,np.r_[q/2,q/2],size=reps)
            err=((counts[:,:L]-counts[:,L:])/(2*m*q))@A.T
            sup=abs(err).max(1)
            rows.append({'L':L,'B':float(B),'schedule':schedule,'m':m,'reps':reps,
                'mean_sup_error':float(sup.mean()),'se_mean_sup_error':float(sup.std(ddof=1)/np.sqrt(reps)),
                'q95_sup_error':float(np.quantile(sup,.95)),
                'prob_error_gt_005':float(np.mean(sup>.05)),
                'normalized_m_mse_log':float(m*np.mean(sup**2)/B),
                'normalized_m_mse_loglog':float(m*np.mean(sup**2)/(B*np.log(math.e*B)))})
        print('COMPLETE L',L,'B',B,flush=True)
    (OUT/'scaling.json').write_text(json.dumps(rows,indent=2))
    with (OUT/'scaling.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

if __name__=='__main__':main()
