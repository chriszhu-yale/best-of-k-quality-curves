"""Numerical and exhaustive checks supporting the written proofs."""
from pathlib import Path
import itertools
import json
import math
import numpy as np
from scipy.special import gammaln
from importance_designs import rank_weights

ROOT=Path(__file__).resolve().parents[1]

def avoid_top(L,k,a):
    if L-a<k:return 0.
    return float(np.exp(gammaln(L-a+1)-gammaln(L-a-k+1)
                        -gammaln(L+1)+gammaln(L-k+1)))

def geometric_bins():
    c=.8-math.exp(-4)
    out=[]
    for L in [25,26,32,49,64,128,256,624,625,1000,4096,15625,390625]:
        a=1;masses=[]
        while 25*a<=L:
            k=L//(5*a)
            mass=avoid_top(L,k,a)-avoid_top(L,k,25*a)
            assert mass>=c-1e-7,(L,a,k,mass)
            assert k>=5
            masses.append(mass);a*=25
        out.append({'L':L,'bins':len(masses),'min_diagonal_mass':min(masses),
                    'proved_lower_bound':c})
    return out

def entropy_checks():
    rng=np.random.default_rng(20260915)
    out=[]
    for L in [2,3,6,16,32,64,128,256]:
        A=rank_weights(L,range(1,L+1));b=A.max(0);B=b.sum();q=b/B
        # Direct shape check: differences have at most one + to - transition.
        for r in range(L):
            d=np.diff(A[:,r]);sgn=np.sign(d[np.abs(d)>1e-12])
            assert not np.any((sgn[:-1]<0)&(sgn[1:]>0))
        rr=rng.integers(L,size=43);e=rng.uniform(-1,1,43)
        F=A[:,rr]*e[None,:]/b[rr][None,:]
        Q=rng.dirichlet(np.ones(43));tv=np.abs(np.diff(F,axis=0))
        assert np.all(tv.sum(0)<=2+1e-12)
        clock=np.r_[0,np.cumsum(tv@Q)]
        for eps in [.15,.3,.6]:
            cells=np.floor(clock/eps**2).astype(int)
            reps={c:np.where(cells==c)[0][0] for c in np.unique(cells)}
            for k,c in enumerate(cells):
                assert np.sum(Q*(F[k]-F[reps[c]])**2)<=eps**2+1e-12
            assert len(reps)<=1+math.floor(2/eps**2)
        mode=np.ceil(np.arange(1,L+1)/np.arange(L,0,-1)).astype(int)
        assert np.allclose(A[mode-1,np.arange(L)],b)
        out.append({'L':L,'envelope_B':B,'max_normalized_variation':float(tv.sum(0).max())})
    return out

def adaptive_posterior():
    """Enumerate every length-8 outcome sequence under an adaptive two-bin rule."""
    J=2;m=8;Delta=.2
    signs=np.array(list(itertools.product([-1,1],repeat=J)))
    d=2*Delta*math.log((.5+Delta)/(.5-Delta))
    E_trueLL=0.;E_absLL=0.;prob_total=0.;max_factorization_error=0.
    for ys in itertools.product([0,1],repeat=m):
        ll=np.zeros(J);counts=np.zeros(J,int);likelihood=np.ones(len(signs))
        for y in ys:
            # Query the currently least-resolved bit; tie-break deterministically.
            j=int(np.lexsort((np.arange(J),counts,np.abs(ll)))[0])
            p=.5+Delta*signs[:,j]
            likelihood*=p if y else 1-p
            ll[j]+=(2*y-1)*math.log((.5+Delta)/(.5-Delta));counts[j]+=1
        mixture=likelihood.mean();posterior=likelihood/likelihood.sum()
        marg=np.array([posterior[signs[:,j]==1].sum() for j in range(J)])
        product=np.prod(np.where(signs==1,marg,1-marg),axis=1)
        max_factorization_error=max(max_factorization_error,float(np.max(abs(product-posterior))))
        E_trueLL+=mixture*float(posterior@(signs@ll));E_absLL+=mixture*abs(ll).sum()
        prob_total+=mixture
    assert abs(prob_total-1)<1e-12
    assert max_factorization_error<1e-12
    assert abs(E_trueLL-d*m)<1e-12
    assert E_trueLL>=E_absLL-J-1e-12
    return {'bins':J,'m':m,'histories':2**m,'total_probability':prob_total,
            'posterior_factorization_max_error':max_factorization_error,
            'expected_true_signed_loglikelihood':E_trueLL,'theoretical_d_times_m':d*m}

def lower_constant():
    worst=1.
    for delta in np.geomspace(1e-12,1/8,120):
        a=math.log(1/(2*delta))
        for J in [1,2,3,4,8,16,100,1000,10**6]:
            b=math.log(J)
            ratio=max(a,a+b-math.log(4)-2)/(a+b+math.log(2))
            worst=min(worst,ratio)
            assert ratio>=1/8
    return {'minimum_checked_ratio':worst,'required_ratio':1/8,
            'resulting_lower_constant':1/1024}

def stopped_posterior():
    signs=np.array(list(itertools.product([-1,1],repeat=2)))
    Delta=.2;unit=math.log((.5+Delta)/(.5-Delta));d=2*Delta*unit
    leaves=[]
    def visit(ll,counts,likelihood,t):
        if t==10 or np.all(abs(ll)>=2*unit-1e-12):
            probability=likelihood.mean();post=likelihood/likelihood.sum()
            marg=np.array([post[signs[:,j]==1].sum() for j in range(2)])
            product=np.prod(np.where(signs==1,marg,1-marg),axis=1)
            leaves.append((probability,t,float(post@(signs@ll)),float(abs(post-product).max())))
            return
        j=int(np.lexsort((np.arange(2),counts,abs(ll)))[0])
        for y in [0,1]:
            newll=ll.copy();newll[j]+=(2*y-1)*unit
            newcounts=counts.copy();newcounts[j]+=1
            p=.5+Delta*signs[:,j]
            visit(newll,newcounts,likelihood*(p if y else 1-p),t+1)
    visit(np.zeros(2),np.zeros(2,int),np.ones(4),0)
    mass=sum(x[0] for x in leaves);Et=sum(p*t for p,t,_,_ in leaves)
    ELL=sum(p*ll for p,_,ll,_ in leaves);err=max(x[3] for x in leaves)
    assert abs(mass-1)<1e-12 and abs(ELL-d*Et)<1e-12 and err<1e-12
    return {'terminal_histories':len(leaves),'stopping_times':sorted(set(x[1] for x in leaves)),
        'expected_stopping_time':Et,'total_probability':mass,'factorization_error':err,
        'expected_signed_information':ELL,'d_times_expected_stopping_time':d*Et}

def continuous_quantiles():
    out=[];rng=np.random.default_rng(20260916)
    for K in [2,3,16,25,32,64,128,625,4096]:
        k=np.arange(1,K+1,dtype=float)
        low=(k-1)/k;high=np.r_[k[:-1]/(k[:-1]+1),1.]
        masses=high**k-low**k;B=masses.sum()
        u=rng.uniform(size=301)
        H=k[:,None]*u[None,:]**(k[:,None]-1)
        modes=np.minimum(K,np.floor(u/(1-u)).astype(int)+1)
        assert np.max(abs(H[modes-1,np.arange(len(u))]-H.max(0)))<1e-11
        assert B<=1+np.log(K)+1e-12
        binmasses=[];a=1
        while 25*a<=K:
            kk=K//(5*a);dj=a/K
            mass=(1-dj)**kk-(1-25*dj)**kk
            assert mass>=.8-np.exp(-4)-1e-12
            binmasses.append(mass);a*=25
        out.append({'K':K,'B_continuous':float(B),'bins':len(binmasses),
            'minimum_bin_mass':min(binmasses) if binmasses else None})
    return out

if __name__=='__main__':
    r={'geometric_bins':geometric_bins(),'entropy':entropy_checks(),
       'adaptive_posterior':adaptive_posterior(),'lower_constant':lower_constant(),
       'stopped_posterior':stopped_posterior(),'continuous_quantiles':continuous_quantiles()}
    (ROOT/'results/sharp_theory_checks.json').write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
