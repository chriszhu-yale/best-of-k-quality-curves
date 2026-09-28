"""Numerical comparators with primal/dual diagnostics at larger L.

MMV uses the exact convex dual and reports the primal-dual gap. GW optimizes
the same smoothed Gaussian objective as the small-L suite, with analytic
gradients in softmax coordinates. Sparse coefficient truncation is checked
against the full matrix on independent Gaussian validation draws.
"""
import time
import numpy as np
from scipy.optimize import minimize_scalar, minimize
from scipy.special import logsumexp, softmax
from scipy.sparse import csr_matrix
from corpus_utils import seed_for


def minimax(A, budget=None, M=None, tolerance=1e-6, maxiter=200):
    started=time.perf_counter(); L=A.shape[0]; C=A*A
    finite=budget is not None
    if finite:
        assert L <= budget <= M*L
        offset=C.sum(1)/M
    else:
        offset=np.zeros(L)
    p=np.zeros(L); p[0]=.5; p[-1]+=.5; u=p@C
    def primal(u):
        w=np.sqrt(np.maximum(u,1e-300))
        if not finite: return w/w.sum()
        if budget==L: return np.ones(L)
        if budget==M*L: return np.full(L,M,dtype=float)
        lo=0.; hi=budget/w.sum()
        while np.clip(hi*w,1,M).sum()<budget: hi*=2
        for _ in range(48):
            mid=(lo+hi)/2
            if np.clip(mid*w,1,M).sum()<budget: lo=mid
            else: hi=mid
        n=np.clip(hi*w,1,M)
        return n
    for it in range(maxiter):
        x=primal(u); vals=C@(1/x)-offset
        dual=float(p@vals); top=int(vals.argmax()); obj=float(vals[top])
        gap=obj-dual
        if gap<=tolerance*max(obj,1e-12): break
        active=np.flatnonzero(p>0); away=int(active[np.argmin(vals[active])])
        limit=float(p[away]); du=C[top]-C[away]; do=offset[top]-offset[away]
        # Concave dual along a Frank-Wolfe segment. The line-search uses no
        # matrix-vector products and remains cheap for large coefficient sets.
        def loss(t):
            uu=u+t*du; xx=primal(uu)
            return -float(uu@(1/xx) - (p@offset+t*do))
        fit=minimize_scalar(loss,bounds=(0,limit),method='bounded',options={'xatol':1e-12})
        t=min([0.,float(fit.x),limit],key=loss)
        if t==0.: break
        p[away]-=t; p[top]+=t; u=p@C
    x=primal(u); vals=C@(1/x)-offset; dual=float(p@vals);obj=float(vals.max())
    corrections=0
    # Fully correct the active dual mixture if pairwise line searches stall.
    # The restricted problem is convex; adding its most violated coordinate
    # is certified by the full primal-dual gap, not solver success alone.
    scale=float(budget) if finite else 1.
    while obj-dual>tolerance*max(obj,1e-12) and corrections<min(L,300):
        active=np.union1d(np.flatnonzero(p>1e-12),[int(vals.argmax())])
        pp=p[active];pp/=pp.sum();cc=C[active];oo=offset[active]
        def restricted(pp):
            uu=pp@cc;xx=primal(uu);vv=cc@(1/xx)-oo
            return -scale*float(pp@vv),-scale*vv
        fit=minimize(restricted,pp,jac=True,method='SLSQP',bounds=[(0.,1.)]*len(active),
                     constraints=[dict(type='eq',fun=lambda pp:pp.sum()-1,
                                       jac=lambda pp:np.ones(len(pp)))],
                     options={'ftol':1e-13,'maxiter':1000})
        pp=np.maximum(fit.x,0);pp/=pp.sum();p=np.zeros(L);p[active]=pp
        u=p@C;x=primal(u);vals=C@(1/x)-offset;dual=float(p@vals);obj=float(vals.max())
        corrections+=1
    info=dict(seconds=time.perf_counter()-started,iterations=it+1,primal=obj,dual=dual,
              relative_gap=max(0.,obj-dual)/max(obj,1e-12), tolerance=tolerance,
              converged=(obj-dual <= tolerance*max(obj,1e-12)),correction_rounds=corrections)
    return x,info


def width(A, starts, draws=4096, maxiter=500, validation=32768):
    L=A.shape[0]; G=np.random.default_rng(seed_for(f'width_train_{L}')).normal(size=(draws,L))
    sparse=csr_matrix(np.where(A>=1e-16,A,0.))
    temperature=30.; records=[]; fits=[]; started=time.perf_counter()
    def fun(z):
        q=softmax(z); q=np.maximum(q,1e-300)
        X=(sparse@(G/np.sqrt(q)).T).T
        Z=np.concatenate([X,-X],axis=1); norms=logsumexp(temperature*Z,axis=1)
        weights=np.exp(temperature*Z-norms[:,None])
        back=(sparse.T@(weights[:,:L]-weights[:,L:]).T).T
        grad=np.mean(back*G,axis=0)*(-.5*q**-1.5)
        gz=q*(grad-np.dot(grad,q))
        return float(np.mean(norms)/temperature),gz
    for name,q in starts.items():
        start=time.perf_counter()
        fit=minimize(fun,np.log(q),jac=True,method='L-BFGS-B',
                     options={'maxiter':maxiter,'ftol':1e-12,'gtol':1e-7,'maxls':40})
        fits.append(fit)
        records.append(dict(start=name,iterations=fit.nit,success=bool(fit.success),message=str(fit.message),
                            objective=float(fit.fun),gradient_inf=float(abs(fit.jac).max()),seconds=time.perf_counter()-start))
    best=min(fits,key=lambda f:f.fun);q=softmax(best.x)
    # Use the complete coefficient matrix for validation, in bounded batches.
    rng=np.random.default_rng(seed_for(f'width_test_{L}')); values={k:[] for k in [*starts,'gaussian_width']}
    for start in range(0,validation,256):
        g=rng.normal(size=(min(256,validation-start),L))
        for name,qq in {**starts,'gaussian_width':q}.items():
            values[name].extend(np.max(abs((g/np.sqrt(qq))@A.T),axis=1).tolist())
    val={name:dict(gaussian_width=float(np.mean(v)),mc_se=float(np.std(v,ddof=1)/np.sqrt(len(v))),
                  worst_second_moment=float((A*A/qq).sum(1).max()))
         for (name,qq),v in zip({**starts,'gaussian_width':q}.items(),values.values())}
    return q,dict(seconds=time.perf_counter()-started,training_draws=draws,validation_draws=validation,
                  temperature=temperature,optimizers=records,validation=val,
                  sparse_max_discarded_row_mass=float((A-sparse.toarray()).sum(1).max()))


def round_quotas(x,budget,M):
    n=np.floor(np.clip(x,1,M)+1e-9).astype(int)
    residual=budget-int(n.sum())
    assert 0<=residual<=len(n),(residual,x.sum(),budget)
    order=np.argsort(-np.where(n<M,x-n,-np.inf),kind='stable')
    n[order[:residual]]+=1
    assert n.sum()==budget and np.all((1<=n)&(n<=M))
    return n
