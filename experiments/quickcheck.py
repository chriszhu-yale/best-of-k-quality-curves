"""Small exact checks of selection weights, allocations, and shared estimators."""
import itertools
import json
from math import comb
from pathlib import Path
import numpy as np
from selection_weights import fast_weights
from envelope_linear import envelope
from proportional_quotas import proportional_quotas
from additive_quotas import quotas
from corpus_utils import weighted_sums
from budget_selection import select_budgets

def main():
    count = 0
    for L in range(2,65):
        A = fast_weights(L)
        exact = np.array([[comb(r-1,k-1)/comb(L,k) if r>=k else 0 for r in range(1,L+1)] for k in range(1,L+1)])
        np.testing.assert_allclose(A, exact, atol=1e-13, rtol=1e-12)
        q,b = envelope(L)
        np.testing.assert_allclose(b, A.max(0), atol=1e-12, rtol=1e-10)
        K = sorted(set([2**j for j in range(L.bit_length())]+[L]))
        grid = A[np.array(K)-1].mean(0)
        np.testing.assert_allclose(max(A.max(0)/grid),len(K),atol=1e-11)
        for M in [3,17]:
            for n in [L+1,2*L,M*L]:
                for f in [proportional_quotas,quotas]:
                    nr=f(q,n,M)
                    assert nr.sum()==n and nr.min()>=1 and nr.max()<=M
        count += 1
    L=3; M=3; Y=np.array([[0,.2,.8],[1,.5,0],[.3,.7,1]])
    A=fast_weights(L); q,_=envelope(L)
    expectation=sum((.5+A[:,r]*(Y[i,r]-.5)/q[r])*q[r]/M for i in range(M) for r in range(L))
    np.testing.assert_allclose(expectation,A@Y.mean(0),atol=1e-14)
    ns=np.array([1,2,2]);est=[]
    for indices in itertools.product(*[list(itertools.combinations(range(M),n)) for n in ns]):
        est.append(A@np.array([Y[list(v),r].mean() for r,v in enumerate(indices)]))
    np.testing.assert_allclose(np.mean(est,0),A@Y.mean(0),atol=1e-14)
    assert int(select_budgets(np.ones(9),[0])[0])==1
    result={'status':'pass','selection_pool_sizes':count,'exact_fixed_quota_configurations':len(est),'checks':['combinatorial selection weights','linear-time envelope maxima','grid D=|K|','quota cost and caps','independent-query unbiasedness','fixed-quota unbiasedness','budget tie rule']}
    path=Path(__file__).resolve().parents[1]/'artifacts/quickcheck.json';path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
