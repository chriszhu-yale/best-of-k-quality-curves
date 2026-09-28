"""Frozen-pool audits and question-held-out decisions for released model outputs."""
from pathlib import Path
import argparse
import json
import shutil
import time

import numpy as np

from prepare_large_pools import ROOT, OUT, save, sha
from corpus_utils import seed_for, weighted_sums
from proportional_quotas import proportional_quotas
from numerical_designs import minimax, round_quotas
from selection_weights import fast_weights
import budget_selection as hb

POINT_METHODS = ['uniform','target_mixture','generic_minimax','gaussian_width','envelope',
                 'harmonic','dyadic','power_half','power_three_halves']
HELD_METHODS = list(hb.PLAN['methods'])
PLAN = dict(version=1, seed_namespace='large_pool',
            source_design='configs/large_pool_design.json',
            primary_settings=9, new_settings=8, point_reps=1000,
            point_budgets=[2,4,8], heldout_budget_multipliers=[2,8],
            point_methods=POINT_METHODS, heldout_methods=HELD_METHODS,
            splits=100,audits_per_split=20,prices=hb.PLAN['prices'],primary_price=.1,
            intervals='Conditional Monte Carlo SEs; overlapping splits are not independent new questions',
            cost=hb.PLAN['cost'],decision=hb.PLAN['selection'],
            changed_pipeline='Six prespecified matched edges, both directions, same L and price',
            calibration_size='All three GSM8K configurations: 250 versus 659 calibration questions; identical 660 test questions',
            secondary_rule='Mistral/MATH500 PRM last-step aggregation, not an additional checkpoint')


def proposals(L):
    d=json.loads((ROOT/f'results/audits/designs_{L}.json').read_text())
    return {k:np.asarray(d['q'][k]) for k in POINT_METHODS}


def quota_design(L,M,n):
    path=OUT/'designs'/f'L{L}_M{M}_n{n}.json'
    if path.exists():return json.loads(path.read_text())
    qs=proposals(L)
    ns={k:proportional_quotas(q,n,M) for k,q in qs.items() if k!='generic_minimax'}
    old=ROOT/f'results/budget_selection/design_L{L}_M{M}_n{n}.json'
    if old.exists():
        d=json.loads(old.read_text());ns['generic_minimax']=np.asarray(d['quotas']['generic_minimax'])
        info=d['finite_mmv'];origin=str(old.relative_to(ROOT))
    elif M==500:
        d=json.loads((ROOT/f'results/audits/estimation_SAL_{L}.json').read_text())
        found=next((x for x in d['designs'] if x['n']==n),None)
        if found:
            ns['generic_minimax']=np.asarray(found['quotas']['generic_minimax'])
            info=found['finite_mmv'];origin='cached finite MMV quota'
        else:
            x,info=minimax(fast_weights(L),n,M,tolerance=1e-6)
            ns['generic_minimax']=round_quotas(x,n,M);origin='new solve'
    else:
        x,info=minimax(fast_weights(L),n,M,tolerance=1e-6)
        ns['generic_minimax']=round_quotas(x,n,M);origin='new solve'
    assert info['converged'],info
    assert all(q.sum()==n and q.min()>=1 and q.max()<=M for q in ns.values())
    d=dict(L=L,M=M,n=n,quotas={k:ns[k].tolist() for k in POINT_METHODS},finite_mmv=info,origin=origin)
    save(path,d);print('DESIGN',L,M,n,origin,flush=True)
    return d


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    plan_path=OUT/'experiment_plan.json'
    p=dict(**PLAN,source_design_sha256=sha(ROOT/PLAN['source_design']))
    save(plan_path,p)
    for L,M in [(2048,500),(1024,500),(1024,1319)]:
        for mult in [2,4,8]:quota_design(L,M,mult*L)
    for L,M in [(2048,250),(1024,250),(1024,659)]:
        for mult in [2,8]:quota_design(L,M,mult*L)


def load_case(index,secondary=False,rechecked=False):
    d=json.loads((OUT/'manifest.json').read_text())[index].copy()
    if secondary:
        assert d['name']=='RLH_MATH500_Mistral_PRM-Mistral'
        d['name']+='_last';d['array']=f"results/large_pool/{d['name']}_arrays.npz"
        d['array_sha256']=sha(ROOT/d['array']);d['secondary_rule']='PRM last';d['aggregation']='last'
    if rechecked:
        assert d['domain']=='GSM8K' and not secondary
        d['name']+='_rechecked';d['array']=f"results/large_pool/{d['name']}_arrays.npz"
        d['array_sha256']=sha(ROOT/d['array']);d['label_protocol']='alternative pinned Qwen recheck'
    path=ROOT/d['array'];assert sha(path)==d['array_sha256']
    z=np.load(path);ids=z['unique_id'].astype(str);order=np.argsort(ids)
    return d,z['Y'][order],z['S'][order],ids[order]


def stats(x):
    return dict(mean=float(np.mean(x)),se=float(np.std(x,ddof=1)/np.sqrt(len(x))))


def point(index,secondary=False,rechecked=False):
    d,Y,S,ids=load_case(index,secondary,rechecked);started=time.perf_counter()
    dest=OUT/'point';dest.mkdir(exist_ok=True)
    file=dest/(d['name']+'.json')
    if file.exists():print('CACHED POINT',d['name'],flush=True);return
    M,L=Y.shape;A=fast_weights(L);truth=A@Y.mean(0);qs=proposals(L)
    reps=PLAN['point_reps'];records=[];saved={};budgets=[m*L for m in ([2,8] if rechecked else PLAN['point_budgets'])]
    # Question-only joint randomization pairs methods and matched configurations.
    for n in budgets:
        design=quota_design(L,M,n)
        ns=np.asarray([design['quotas'][k] for k in POINT_METHODS])
        estimates=np.empty((len(POINT_METHODS)+1,reps,L))
        rng=np.random.default_rng(seed_for(f"large_pool_point_distinct_{d['domain']}_{L}_{M}_{n}"))
        for start in range(0,reps,20):
            count=min(20,reps-start)
            e,_=hb.distinct_estimates(Y,A,ns,rng,count)
            estimates[:-1,start:start+count]=e
            estimates[-1,start:start+count]=hb.whole_pool_estimates(Y,A,[n],rng,count)[0]
        def record(protocol,est,methods):
            error=np.max(abs(est-truth),axis=-1)
            saved[f'{protocol}_error_n{n}']=error
            for rho in [0.,.1]:
                k=hb.select_budgets(est,[rho])[...,0]
                utility=truth-rho*np.arange(L)/(L-1)
                saved[f'{protocol}_regret_n{n}_rho{rho}']=utility.max()-utility[k-1]
            env=error[methods.index('envelope')]
            for j,method in enumerate(methods):
                records.append(dict(protocol=protocol,n=n,method=method,
                      mean_sup_error=stats(error[j]),q95_sup_error=float(np.quantile(error[j],.95)),
                      paired_vs_envelope=stats(error[j]-env)))
        record('distinct',estimates,POINT_METHODS+['whole_pool'])
        rng=np.random.default_rng(seed_for(f"large_pool_point_iid_{d['domain']}_{L}_{M}_{n}"))
        # Batch matrix products keep memory bounded for the 2048-candidate case.
        estimates=np.empty((len(POINT_METHODS),reps,L))
        for start in range(0,reps,100):
            count=min(100,reps-start);ii=rng.integers(M,size=(count,n));u=rng.random((count,n))
            for j,method in enumerate(POINT_METHODS):
                q=qs[method];r=np.minimum(np.searchsorted(q.cumsum(),u),L-1)
                estimates[j,start:start+count]=.5+(weighted_sums(r,Y[ii,r]-.5,L)/q)@A.T/n
        record('iid',estimates,POINT_METHODS)
        print('POINT',d['name'],n,'complete',round(time.perf_counter()-started,1),'s',flush=True)
    raw=dest/(d['name']+'.npz');np.savez_compressed(raw,truth=truth,**saved)
    save(file,dict(**d,rows=records,budgets=budgets,reps=reps,seconds=time.perf_counter()-started,
                   plan_sha256=sha(OUT/'experiment_plan.json'),raw_sha256=sha(raw)))


def heldout(index,calibration_size=None,secondary=False,rechecked=False):
    d,Y,S,ids=load_case(index,secondary,rechecked);started=time.perf_counter()
    M,L=Y.shape;Mcal=M//2 if calibration_size is None else calibration_size
    assert Mcal<=M//2
    name=d['name']+(f'__cal{Mcal}' if Mcal!=M//2 else '')
    rng_name=name.replace('_rechecked','')
    dest=OUT/'heldout';dest.mkdir(exist_ok=True)
    result=dest/(name+'.npz');meta=dest/(name+'.json')
    if result.exists() and meta.exists():print('CACHED HELDOUT',name,flush=True);return
    A=fast_weights(L);R=PLAN['audits_per_split'];NS=PLAN['splits'];prices=PLAN['prices'];P=len(prices)
    budgets=[2*L,8*L];qs=proposals(L)
    ns=np.asarray([[quota_design(L,Mcal,n)['quotas'][k] for k in HELD_METHODS] for n in budgets])
    saved=dict(split_permutations=np.empty((NS,M),np.int32),calibration_curve=np.empty((NS,L)),
               test_curve=np.empty((NS,L)),full_calibration_k=np.empty((NS,P),np.int16),
               test_oracle_k=np.empty((NS,P),np.int16),
               distinct_selected_k=np.empty((2,6,NS,R,P),np.int16),
               distinct_calibration_error=np.empty((2,6,NS,R)),
               iid_selected_k=np.empty((2,5,NS,R,P),np.int16),
               iid_calibration_error=np.empty((2,5,NS,R)))
    trace=None
    legacy=None
    stop=1 if legacy else NS
    for s in range(stop):
        perm=np.random.default_rng(seed_for(f"budget_split_{d['split_group']}_{s}")).permutation(M)
        train,test=perm[:Mcal],perm[M//2:]
        assert not set(ids[train]) & set(ids[test])
        Ycal=Y[train].copy()
        rng=np.random.default_rng(seed_for(f'budget_distinct_{rng_name}_{s}'))
        e,addresses=hb.distinct_estimates(Ycal,A,ns.reshape(-1,L),rng,R,trace=(s==0))
        estimates=e.reshape(2,5,R,L)
        whole=hb.whole_pool_estimates(Ycal,A,budgets,rng,R)
        estimates=np.concatenate([estimates,whole[:,None]],axis=1)
        chosen=hb.select_budgets(estimates,prices)
        rng_iid=np.random.default_rng(seed_for(f'budget_iid_{rng_name}_{s}'))
        iid=hb.iid_estimates(Ycal,A,qs,budgets,rng_iid,R)
        saved['distinct_selected_k'][:,:,s]=chosen
        saved['iid_selected_k'][:,:,s]=hb.select_budgets(iid,prices)
        # No held-out outcomes are read until all decisions above are frozen.
        cal,held=A@Ycal.mean(0),A@Y[test].mean(0)
        saved['calibration_curve'][s],saved['test_curve'][s]=cal,held
        saved['full_calibration_k'][s]=hb.select_budgets(cal,prices)
        saved['test_oracle_k'][s]=hb.select_budgets(held,prices)
        saved['distinct_calibration_error'][:,:,s]=abs(estimates-cal).max(-1)
        saved['iid_calibration_error'][:,:,s]=abs(iid-cal).max(-1)
        saved['split_permutations'][s]=perm
        if s==0:
            assert len(addresses)==len(set(addresses))==budgets[0]
            nr=ns[0,HELD_METHODS.index('envelope')];mu=np.zeros(L)
            for i,r in addresses:mu[r]+=Ycal[i,r]/nr[r]
            assert np.max(abs(mu@A.T-estimates[0,4,0]))<1e-12
            trace=dict(calibration_question_ids=ids[train].tolist(),heldout_question_ids=ids[test].tolist(),
                       envelope_first_audit_addresses=addresses,distinct_labels=len(addresses))
        if (s+1)%25==0:print('HELDOUT',name,s+1,'splits',round(time.perf_counter()-started,1),'s',flush=True)
    reused=None
    if legacy:
        old=np.load(legacy)
        for key in saved:
            ours=saved[key][0] if not key.startswith(('distinct_','iid_')) else saved[key][:,:,0]
            original=old[key][0] if not key.startswith(('distinct_','iid_')) else old[key][:,:,0]
            assert np.allclose(ours,original,atol=1e-12,rtol=0),(key,np.max(abs(ours-original)))
        shutil.copyfile(legacy,result)
        reused=dict(path=str(legacy.relative_to(ROOT)),sha256=sha(legacy),full_first_split_reproduced=True)
    else:np.savez_compressed(result,**saved)
    save(meta,dict(**d,analysis_name=name,calibration_M=Mcal,test_M=M-M//2,budgets=budgets,
                   distinct_methods=HELD_METHODS+['whole_pool'],iid_methods=HELD_METHODS,
                   splits=NS,audits_per_split=R,trace=trace,reused=reused,
                   seconds=time.perf_counter()-started,plan_sha256=sha(OUT/'experiment_plan.json'),
                   result_sha256=sha(result)))
    print('COMPLETE HELDOUT',name,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','point','heldout'])
    ap.add_argument('--index',type=int);ap.add_argument('--calibration-size',type=int)
    ap.add_argument('--secondary',action='store_true');ap.add_argument('--rechecked',action='store_true');a=ap.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='point':point(a.index,a.secondary,a.rechecked)
    else:heldout(a.index,a.calibration_size,a.secondary,a.rechecked)
