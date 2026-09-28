"""Exact finite-population enumeration and independent numerical checks.

These checks supplement the analytic proof. They do not establish its
uniformity over arbitrary bounded arrays or all problem sizes.
"""
from pathlib import Path
from fractions import Fraction
from itertools import combinations, product
from collections import Counter
import json
import math
import numpy as np
from scipy.special import logsumexp
from scipy.stats import hypergeom
import mpmath as mp
from selection_weights import fast_weights
from proportional_quotas import proportional_quotas
from quota_radius import rank_factors, quota_radius, log_tail_sum

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/finite_bound'


def exact_weights(L):
    return [[Fraction(math.comb(r-1, k-1), math.comb(L, k)) if r >= k else Fraction(0)
             for r in range(1, L+1)] for k in range(1, L+1)]


def check_mgf():
    # Every unordered population over {0, 1/2, 1}, M=1,...,8, every quota.
    # Enumerate all subsets with their exact integer multiplicities.
    lambdas = np.array([-100, -30, -10, -3, -1, -.1, -.001, 0, .001, .1, 1, 3, 10, 30, 100.])
    count = 0
    worst = -math.inf
    for M in range(1, 9):
        for ones in range(M+1):
            for halves in range(M-ones+1):
                values = [2]*ones + [1]*halves + [0]*(M-ones-halves)
                for n in range(1, M+1):
                    sums = Counter(sum(values[i] for i in ids) for ids in combinations(range(M), n))
                    errors = np.array([float(Fraction(s, 2*n)-Fraction(sum(values), 2*M)) for s in sums])
                    logp = np.log(np.array(list(sums.values()), float)/math.comb(M, n))
                    h = rank_factors([n], M)[0]
                    slack = logsumexp(lambdas[:, None]*errors + logp, axis=1) - lambdas**2*h/8
                    assert np.max(slack) < 2e-12, (M,n,ones,halves,slack)
                    worst = max(worst, float(np.max(slack)))
                    old_h = min(1/n, (M-n)/n**2)
                    assert 0 <= h <= old_h + 1e-15
                    count += len(lambdas)
    return dict(moment_inequalities_checked=count, population_sizes='1 through 8',
                population_values=[0,.5,1], lambdas=lambdas.tolist(),
                max_numerical_log_mgf_excess=worst)


def joint_tail(M, counts, ns, A, radii):
    supports=[]; probabilities=[]
    for K,n in zip(counts,ns):
        s=np.arange(max(0,n+K-M),min(n,K)+1)
        supports.append(s/n-K/M)
        probabilities.append(hypergeom.pmf(s,M,K,n))
    ids=np.array(list(product(*[range(len(v)) for v in supports])))
    errors=np.column_stack([v[ids[:,r]] for r,v in enumerate(supports)])@A.T
    p=np.prod(np.column_stack([v[ids[:,r]] for r,v in enumerate(probabilities)]),axis=1)
    assert abs(p.sum()-1)<2e-12
    maxima=np.max(abs(errors),axis=1)
    return [float(p[maxima > radius+1e-13].sum()) for radius in radii]


def check_joint():
    A=np.array(exact_weights(3),float);deltas=[.01,.05,.2];count=0;worst=0
    for M in range(1,5):
        for ns in product(range(1,M+1),repeat=3):
            radii=[quota_radius(A,ns,M,d)['radius'] for d in deltas]
            for counts in product(range(M+1),repeat=3):
                tails=joint_tail(M,counts,ns,A,radii)
                assert np.all(np.array(tails)<=np.array(deltas)+1e-12),(M,ns,counts,tails)
                worst=max(worst,max(t/d for t,d in zip(tails,deltas)))
                count+=len(deltas)
    # Nontrivial radii on larger exact hypergeometric product laws.
    for M in [16,64]:
        counts_grid=[0,M//4,M//2,3*M//4,M]
        for ns in [[M//4]*3,[M//2]*3,[1,M//2,M],[M-1]*3]:
            radii=[quota_radius(A,ns,M,d)['radius'] for d in deltas]
            for counts in product(counts_grid,repeat=3):
                tails=joint_tail(M,counts,ns,A,radii)
                assert np.all(np.array(tails)<=np.array(deltas)+1e-12),(M,ns,counts,tails)
                worst=max(worst,max(t/d for t,d in zip(tails,deltas)))
                count+=len(deltas)
    return dict(exact_joint_tail_checks=count,delta_values=deltas,
                small_arrays='All binary rank-count vectors and all quotas, L=3, M=1,...,4',
                additional_arrays='L=3, M=16 or 64, five rank-mean levels, four quota vectors',
                max_failure_probability_over_delta=worst)


def check_numerics():
    for L in range(1,33):
        assert np.allclose(fast_weights(L),np.array(exact_weights(L),float),rtol=1e-12,atol=1e-14)
    cases=[]
    for L,M in [(1,1),(2,3),(3,5),(14,1315),(16,100),(32,512),(256,500),(1024,500),(2048,500)]:
        A=fast_weights(L);b=A.max(0);q=b/b.sum()
        budgets=sorted(set([L,min(M*L,max(512,2*L)),max(L,M*L-1),M*L]))
        for n in budgets:
            ns=proportional_quotas(q,n,M)
            for delta in [.000001,.01,.05,.2,.9]:
                z=quota_radius(A,ns,M,delta)
                if n==M*L:
                    assert z['radius']==0 and np.all(z['h']==0)
                else:
                    assert log_tail_sum(z['direct'],z['V']) <= math.log(delta)+1e-13
                assert z['radius']<=z['geometric'] and z['radius']<=z['direct']
                if n>L:
                    assert z['kappa']<=2*z['B']/(n-L)+1e-14
                cases.append(dict(L=L,M=M,n=n,delta=delta,radius=z['radius']))
    # Independent high-precision calculation with rational a_kr and h_r.
    mp.mp.dps=70;A=exact_weights(32);b=[max(row[r] for row in A) for r in range(32)]
    q=np.array([float(v/sum(b)) for v in b]);high=[]
    def mpf(v):return mp.mpf(v.numerator)/v.denominator
    for n in [512,1024,2048]:
        ns=proportional_quotas(q,n,512).tolist()
        h=[min(Fraction(513-t,512*t),Fraction((512-t)*(t+1),512*t*t)) for t in ns]
        V=[sum(w*w*hr for w,hr in zip(row,h)) for row in A];V=[mpf(v) for v in V if v]
        tail=lambda x:sum(2*mp.exp(-2*x*x/v) for v in V)
        lo=mp.mpf(0);hi=mp.mpf(1)
        for _ in range(240):
            mid=(lo+hi)/2
            if tail(mid)<=mp.mpf('.05'):hi=mid
            else:lo=mid
        z=quota_radius(np.array(A,float),ns,512,.05)
        assert mp.mpf(z['direct']) >= hi
        assert float(abs(mp.mpf(z['direct'])-hi))<1e-10
        high.append(dict(n=n,exact_coefficient_root=str(hi),computed_safe_radius=z['direct']))
    return dict(design_cases=len(cases),high_precision_checks=high)


def main():
    OUT.mkdir(exist_ok=True)
    result={}
    for name,fn in [('mgf',check_mgf),('joint',check_joint),('numerics',check_numerics)]:
        result[name]=fn();print(name,'passed',flush=True)
    result['interpretation']='Numerical consistency checks supplement, and do not replace, the general analytic proof.'
    (OUT/'mathematical_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
