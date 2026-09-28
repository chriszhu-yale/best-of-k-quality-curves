from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import re
import zipfile
from collections import defaultdict, Counter
import numpy as np
from importance_designs import rank_weights, minimax_second_moment
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/reference_checks';OUT.mkdir(exist_ok=True)
OUT=ROOT/'results/reference_checks';OUT.mkdir(exist_ok=True)
SEED=20260915
DOMAINS=['math','mmlu_pro','gpqa','ifeval','mbpp_plus']
RMS=['Skywork-Reward-Llama-3.1-8B','ArmoRM-Llama3-8B-v0.1','internlm2-1_8b-reward']
def seed_for(name):
    from fixed_seeds import seed_for as fixed_seed
    return fixed_seed(name)
def sort_pool(S,Y,name):
    assert S.shape==Y.shape and np.isfinite(S).all() and np.isfinite(Y).all()
    assert np.all((Y>=0)&(Y<=1))
    rng=np.random.default_rng(seed_for(name+'_ties'))
    order=np.lexsort((rng.uniform(size=S.shape),S),axis=1)
    return np.take_along_axis(S,order,1),np.take_along_axis(Y,order,1)
def cases():
    with zipfile.ZipFile(ROOT/'sources/ppe/data.zip') as z:
        for domain in DOMAINS:
            reference=None
            for rm in RMS:
                path=f'data/{domain}_best_of_k/{rm}.json'
                data=json.loads(z.read(path))
                data=sorted(data,key=lambda d:(d['question_id'],d['model_name']))
                ids=[(d['question_id'],d['model_name']) for d in data]
                assert len(ids)==len(set(ids))
                Y=np.array([d['scores'] for d in data],float)
                assert Y.shape[1]==32
                if reference is None:reference=(ids,Y.copy())
                else:
                    assert reference[0]==ids
                    assert np.array_equal(reference[1],Y)
                S=np.array([[d[f'score_{r}'] for r in range(1,33)] for d in data],float)
                name=f'PPE_{domain}__{rm}'
                ties=int(sum(32-len(np.unique(s)) for s in S))
                S,Y=sort_pool(S,Y,name)
                yield name,S,Y,{'source':path,'outcome_type':'released program-verification label',
                    'prompts':len(Y),'pool_size':32,'generators':dict(Counter(d['model_name'] for d in data)),
                    'tie_count':ties,'prompt_ids':ids}
    base=json.loads((ROOT/'sources/geval/summeval.json').read_text())
    for dim,short in [('coherence','coh'),('consistency','con'),('fluency','flu'),('relevance','rel')]:
        data=json.loads((ROOT/f'sources/geval/gpt4_{short}_detailed.json').read_text())
        gold={(d['doc_id'],d['system_id']):d['scores'][dim] for d in base}
        group=defaultdict(list);invalid=0
        for d in data:
            ratings=[]
            for response in d['all_responses']:
                m=re.match(r'^\s*([1-5])(?:\D|$)',response)
                if m:ratings.append(int(m.group(1)))
                else:invalid+=1
            assert ratings
            assert d['scores'][dim]==gold[(d['doc_id'],d['system_id'])]
            group[d['doc_id']].append((d['system_id'],(np.mean(ratings)-1)/4,(d['scores'][dim]-1)/4))
        arrays=[sorted(rows) for _,rows in sorted(group.items())]
        assert all(len(rows)==16 for rows in arrays)
        S=np.array([[x[1] for x in rows] for rows in arrays]);Y=np.array([[x[2] for x in rows] for rows in arrays])
        name=f'SummEval_{dim}__GPT4';S,Y=sort_pool(S,Y,name)
        yield name,S,Y,{'source':f'geval/gpt4_{short}_detailed.json','outcome_type':'released aggregate human rating',
            'prompts':len(Y),'pool_size':16,'invalid_judge_strings':invalid}
def designs(L):
    A=rank_weights(L,range(1,L+1));b=A.max(0);B=b.sum()
    return A,{'uniform':np.full(L,1/L),'target_mixture':A.mean(0),
              'envelope':b/B,'generic_minimax':minimax_second_moment(A,np.ones(L))},B
def weighted_sums(rr,values,L):
    nrep=rr.shape[0];out=np.zeros((nrep,L))
    np.add.at(out,(np.arange(nrep)[:,None],rr),values)
    return out
def metrics(est,truth,name,method,m,reps,distinct):
    err=est-truth;rmse=np.sqrt(np.mean(err**2,axis=0))
    sel=est.argmax(1)
    return {'case':name,'method':method,'m':m,'replications':reps,
        'curve_rmse':float(np.sqrt(np.mean(err**2))), 'worst_k_rmse':float(rmse.max()),
        'mean_sup_error':float(abs(err).max(1).mean()),
        'mean_sup_error_se':float(abs(err).max(1).std(ddof=1)/np.sqrt(reps)),
        'q95_sup_error':float(np.quantile(abs(err).max(1),.95)),
        'selection_regret':float(np.mean(truth.max()-truth[sel])),
        'max_mc_bias':float(abs(err.mean(0)).max()),
        'mean_distinct_labels':float(np.mean(distinct)),'rmse_by_k':rmse.tolist()}
