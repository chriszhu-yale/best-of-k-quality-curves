"""Linear-memory envelope construction, without materializing the matrix."""
import numpy as np
from scipy.special import gammaln


def envelope(L):
    r=np.arange(1,L+1,dtype=float)
    # Adjacent coefficient ratios locate a column maximum exactly in integers.
    k=np.minimum(L,(L+1)//np.arange(L,0,-1)).astype(float)
    logb=np.log(k)+gammaln(r)-gammaln(r-k+1)+gammaln(L-k+1)-gammaln(L+1)
    b=np.exp(logb)
    b[-1]=1.  # Exact endpoint, avoiding subtraction of large log-gamma terms.
    return b/b.sum(),b
