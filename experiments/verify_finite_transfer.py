"""Algebra and finite-state checks for the finite-corpus transfer proof."""
from pathlib import Path
import itertools,json,math
import numpy as np
from scipy.stats import binom
from importance_designs import rank_weights


def main():
    rng=np.random.default_rng(20260915);decomposition=[]
    for L in [1,2,3,16,25,32,128]:
        A=rank_weights(L,range(1,L+1));s=np.arange(1,L+1)
        C=np.diff(np.column_stack([np.zeros(L),A]),axis=1)[:,::-1]*s
        x=rng.normal(size=(300,L));suffix=x[:,::-1].cumsum(1)/s
        error=float(abs(x@A.T-suffix@C.T).max())
        assert C.min()>-1e-12 and abs(C.sum(1)-1).max()<1e-12 and error<1e-12
        assert np.all(abs(x@A.T).max(1)<=abs(suffix).max(1)+1e-12)
        decomposition.append(dict(L=L,max_reconstruction_error=error))
    concentration=[]
    for M in [1,2,3,5]:
        for L in [1,2,3,4,5]:
            mu=np.linspace(.15,.85,L) if L>1 else np.array([.5])
            counts=np.array(list(itertools.product(range(M+1),repeat=L)))
            probs=binom.pmf(counts,M,mu).prod(1);assert abs(probs.sum()-1)<1e-12
            A=rank_weights(L,range(1,L+1))
            error=abs((counts/M-mu)@A.T).max(1)
            worst=0.
            for eta in np.linspace(.01,1,100):
                failure=probs[error>eta+1e-12].sum();bound=2*math.exp(-2*M*eta*eta)
                assert failure<=bound+1e-12
                worst=max(worst,float(failure/bound))
            concentration.append(dict(M=M,L=L,arrays=len(counts),max_failure_to_bound=worst))
    # Adaptive rank choices, without repeat entries: product-corpus and fresh
    # oracle transcript distributions agree even when a rank reaches capacity.
    M=L=2;mu=np.array([.2,.7]);from_array={}
    for flat in itertools.product([0,1],repeat=M*L):
        Y=np.array(flat).reshape(M,L)
        p=float(np.prod(np.where(Y,mu,1-mu)))
        n=np.zeros(L,int);hist=[]
        for t in range(4):
            r=0 if not hist else hist[-1][1]
            if n[r]==M:r=1-r
            y=int(Y[n[r],r]);n[r]+=1;hist.append((r,y))
        key=tuple(hist);from_array[key]=from_array.get(key,0)+p
    oracle={}
    for ys in itertools.product([0,1],repeat=4):
        n=np.zeros(L,int);hist=[];p=1.
        for y in ys:
            r=0 if not hist else hist[-1][1]
            if n[r]==M:r=1-r
            n[r]+=1;hist.append((r,y));p*=mu[r] if y else 1-mu[r]
        oracle[tuple(hist)]=p
    trans_error=max(abs(from_array[k]-oracle[k]) for k in oracle)
    assert trans_error<1e-12
    occupancy=[]
    for M,L in [(1,3),(2,3)]:
        A=rank_weights(L,range(1,L+1));q=A.max(0);q/=q.sum();p=np.tile(q/M,M)
        for t in range(1,5):
            exact=sum(np.prod(p[list(x)])*len(set(x)) for x in itertools.product(range(M*L),repeat=t))
            formula=float(M*np.sum(1-(1-q/M)**t))
            assert abs(exact-formula)<1e-11
            occupancy.append(dict(M=M,L=L,t=t,exact=float(exact),formula=formula))
    # Diagnostic for the bounded-L extension of the oracle lower bound.
    # The proof uses analytic inequalities; this grid checks their constants.
    deltas=np.geomspace(1e-12,1/8,300)
    epsilons=np.geomspace(1e-6,1/8,300)
    kl_ratio=4*epsilons*np.log((1+4*epsilons)/(1-4*epsilons))/epsilons**2
    assert kl_ratio.max()<=64
    assert np.all(np.log(1/(2*deltas))>=(2/3)*np.log(1/deltas)-1e-12)
    scale_constant=math.log(25)*(1+math.log(math.log(25))/math.log(8))
    max_scale_ratio=max(float(np.max(math.log(L)*(math.log(math.log(L))+np.log(1/deltas))/np.log(1/deltas))) for L in range(2,25))
    assert max_scale_ratio<=scale_constant
    small_pool=dict(L_range=[2,24],delta_grid_points=len(deltas),epsilon_grid_points=len(epsilons),
                    max_bernoulli_kl_over_epsilon_squared=float(kl_ratio.max()),
                    max_rate_over_confidence_term=max_scale_ratio,universal_comparison_constant=scale_constant)
    out=dict(decomposition=decomposition,concentration=concentration,small_pool=small_pool,
             adaptive_transcripts=len(oracle),transcript_probability_error=trans_error,occupancy=occupancy)
    dest=Path(__file__).resolve().parents[1]/'results/sal_labels/finite_transfer_checks.json'
    dest.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(decomposition_cases=len(decomposition),concentration_cases=len(concentration),
                         transcript_error=trans_error,occupancy_cases=len(occupancy))))


if __name__=='__main__':main()
