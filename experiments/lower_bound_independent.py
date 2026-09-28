"""Cross-check of the original base-16 independent-threshold reduction.

This check uses integer binomial coefficients, not the experiment matrix
recurrence. It retains the original diagnostic; the current base-8 sequential
decoder is checked by sequential_lower_bound.py. Neither check is a proof.
"""
from pathlib import Path
from itertools import product
import json
import math
import numpy as np
from scipy.stats import binom

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/allocation'


def main():
    c0=(15/16)*16**(-1/15)
    assert 135**15>16*112**15
    assert c0>7/9
    rows=[]
    for L in [2,3,15,16,17,31,32,33,63,64,65,255,256,257,1024,2048]:
        m=0
        while 16**(m+1)<=L:m+=1
        bins=[np.array([L])]+[np.arange(L-16**j+1,L-16**(j-1)+1) for j in range(1,m+1)]
        assert len(set(np.concatenate(bins)))==sum(map(len,bins))
        rset={1,L}
        for b in bins:rset.update([int(b[0]),int(b[-1])])
        # Exact combinatorial coefficients for the selected boundary ranks.
        a={r:np.array([math.comb(r-1,k-1)/math.comb(L,k) if k<=r else 0.
                       for k in range(1,L+1)]) for r in sorted(rset)}
        largest_identity_error=0.
        for j in range(1,m+1):
            d=16**(j-1);x=16**(-1/(15*d));p=1-x
            prob=binom.pmf(np.arange(1,L+1),L,p)
            assert abs(prob.sum()-(1-x**L))<2e-12
            for r,ar in a.items():
                w=p*x**(L-r)
                err=abs(prob@ar-w)
                largest_identity_error=max(err,largest_identity_error)
                assert err<2e-12,(L,j,r,err)
                assert w<=max(ar)+2e-12
            mass=x**d-x**(16*d)
            assert abs(mass-c0)<2e-12
            w=p*x**(L-np.arange(1,L+1))
            assert abs(w[bins[j]-1].sum()-c0)<2e-12
            # Enumerate every sign configuration for this finite J.
            for signs in product([-1,1],repeat=m+1):
                shift=sum(sign*float(w[b-1].sum()) for sign,b in zip(signs,bins))
                assert signs[j]*shift*1.8>1+1e-12
        rows.append(dict(L=L,J=m+1,coefficient_error=largest_identity_error))
    eps=np.geomspace(1e-8,1/8,2000)
    delta=1.8*eps
    kl=2*delta*np.log1p(4*delta/(1-2*delta))
    assert np.max(kl/eps**2)<30
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'independent_lower_checks.json').write_text(json.dumps(dict(
        checked_pool_sizes=rows,c0=c0,minimum_sign_margin_multiple=1.8*(2*c0-1),
        maximum_kl_over_epsilon_squared=float(max(kl/eps**2)),
        integer_mass_inequality=True,
        method='direct integer binomial coefficients; analytic proof audited separately'),indent=2)+'\n')
    print('Original base-16 lower-bound checks passed:',len(rows),'pool sizes',flush=True)


if __name__=='__main__':main()
