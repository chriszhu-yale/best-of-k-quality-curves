"""Proportional total quotas with lower/upper bounds, then largest remainders.

This solves the continuous KL projection of the target proposal onto the
bounded quota simplex. No outcomes or simulation results enter the rule.
"""
import numpy as np

def proportional_quotas(weights,budget,caps):
    w=np.asarray(weights,float);cap=np.broadcast_to(caps,w.shape).astype(int)
    assert w.ndim==1 and np.all(w>0) and np.all(cap>=1)
    assert len(w)<=budget<=cap.sum()
    if budget==len(w):return np.ones(len(w),int)
    if budget==cap.sum():return cap.copy()
    lo=0.;hi=float(np.max(cap/w))
    for _ in range(100):
        mid=(lo+hi)/2
        if np.clip(mid*w,1,cap).sum()<budget:lo=mid
        else:hi=mid
    x=np.clip((lo+hi)/2*w,1,cap)
    n=np.floor(x+1e-10).astype(int)
    order=np.argsort(-np.where(n<cap,x-n,-np.inf),kind='stable')
    remain=int(budget-n.sum());assert 0<=remain<len(w)
    n[order[:remain]]+=1
    assert n.sum()==budget and np.all((1<=n)&(n<=cap))
    return n
