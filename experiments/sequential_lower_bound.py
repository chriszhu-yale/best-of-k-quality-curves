"""Checks for the current base-8 sequential-decoding lower bound.

The analytic proof is in Appendix A.3. These numerical and exact-arithmetic
checks supplement that proof; they do not establish its full parameter domain.
"""
from itertools import product
from fractions import Fraction
from math import comb, log
from pathlib import Path
import json

import numpy as np
from scipy.stats import binom

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/theory/sequential'


def ilog(L, base):
    m = 0
    while L >= base:
        L //= base
        m += 1
    return m


def matrix(L):
    return np.array([[comb(r-1, k-1)/comb(L,k) if r>=k else 0
                     for r in range(1,L+1)] for k in range(1,L+1)])


def main():
    t=Fraction(2,3)
    c_exact=t-t**8;beta_exact=t-2*t**8
    assert c_exact==Fraction(4118,6561)
    assert beta_exact==Fraction(3862,6561)
    assert beta_exact-Fraction(5,9)==Fraction(217,6561)
    c0=float(c_exact);beta=float(beta_exact)
    assert beta>5/9
    cases=[]
    for L in [2,3,7,8,9,15,16,31,32,63,64,65,255,256,511,512,513,
              1023,1024,2047,2048,4095,4096,4097,32768]:
        m=ilog(L,8);J=m+1;D=np.arange(L-1,-1,-1)
        masks=[D==0];W=[(D==0).astype(float)];maxerr=0.
        A=matrix(L) if L<=512 else None
        for j in range(m):
            d=8**j
            assert 8*d<=L
            masks.append((d<=D)&(D<8*d))
            lx=log(2/3)/d;x=np.exp(lx);p=-np.expm1(lx)
            w=p*np.exp(lx*D);W.append(w)
            assert abs(w[masks[-1]].sum()-c0)<1e-12
            if A is not None:
                mixing=binom.pmf(np.arange(1,L+1),L,p)
                err=float(np.max(abs(mixing@A-w)))
                maxerr=max(maxerr,err)
                assert err<2e-13
                assert abs(mixing.sum()+np.exp(lx*L)-1)<2e-13
        masks=np.array(masks);W=np.array(W);mass=W@masks.T
        assert np.max(masks.sum(0))==1
        for j in range(1,J):
            d=8**(j-1);lx=log(2/3)/d
            assert mass[j,j]-mass[j,j+1:].sum()>=beta-1e-13
            assert mass[j,j+1:].sum()<=np.exp(lx*8*d)+1e-13
        smallest=float('inf')
        for s in product([-1,1],repeat=J):
            s=np.array(s);truth=.5+.09*(mass@s)
            # Exact +/-epsilon errors at the mixed-target level are allowed;
            # testing them is stronger than errors jointly realizable from theta.
            for errsign in [-1,1]:
                estimate=truth+errsign*.05;decoded=[]
                for j in range(J):
                    residual=estimate[j]-.5-.09*(mass[j,:j]@np.array(decoded))
                    sign=1 if residual>0 else -1
                    assert sign==s[j]
                    decoded.append(sign)
            for j in range(J):
                residual=(mass@s)[j]-mass[j,:j]@s[:j]
                margin=1.8*s[j]*residual
                smallest=min(smallest,float(margin))
                assert margin>1
        cases.append(dict(L=L,J=J,patterns=2**J,
                          min_sequential_margin_over_epsilon=smallest,
                          max_binomial_identity_error=maxerr,
                          identity_checked=A is not None))
    # Check the signed-information and confidence constants used in the proof.
    eps=np.geomspace(1e-10,1/8,1001);Delta=1.8*eps
    kl=2*Delta*(np.log1p(2*Delta)-np.log1p(-2*Delta))
    assert np.max(kl/eps**2)<30
    deltas=np.geomspace(1e-12,1/8,1001)
    h=np.log(1/deltas)
    conf=(1-2*deltas)*(np.log1p(-deltas)-np.log(deltas))
    assert np.all(conf >= 2*h/3)
    # Check the two stopped-information inequalities giving denominator 160.
    log_J_values=np.r_[np.log(np.arange(1,10001)),np.linspace(10,1000,1001)]
    for delta in deltas[::10]:
        h0=log(1/delta);z=log_J_values+h0
        assert np.all(np.maximum((z-log(8)-2)/60,h0/45) >= z/160)
    previous=0
    for L in range(2,100001):
        J8=1+ilog(L,8)
        assert J8>=previous and J8>=1+ilog(L,16)
        previous=J8
    newrows=[]
    for L in [32,256,1024,2048,4096]:
        J16=1+ilog(L,16);J8=1+ilog(L,8)
        old=J16*log(J16/.05)/(160*.05**2)
        new=J8*log(J8/.05)/(160*.05**2)
        newrows.append(dict(L=L,J16=J16,J8=J8,old_bound=old,new_bound=new,ratio=new/old))
    OUT.mkdir(parents=True,exist_ok=True)
    data=dict(all_checks_passed=True,
              theorem='J=1+floor(log_8 L), denominator=160',
              domain='L>=2, 0<epsilon,delta<=1/8',c0=c0,beta=beta,
              interval_mass_fraction=str(c_exact),
              sequential_margin_fraction=str(beta_exact),
              excess_over_5_9=str(beta_exact-Fraction(5,9)),
              margin_over_epsilon=1.8*beta,
              dimension_monotonicity_checked_through_L=100000,
              max_KL_over_epsilon_squared=float(np.max(kl/eps**2)),
              cases=cases,finite_L_comparison=newrows,
              interpretation='Numerical checks supplement the analytic proof in Appendix A.3.')
    (OUT/'lower_check.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':main()
