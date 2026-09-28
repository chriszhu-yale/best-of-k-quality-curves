"""Acquire and freeze the prespecified SAL 3B and RLHFlow candidate arrays."""
from pathlib import Path
import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import urllib.request

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/large_pool'
DATA = ROOT / 'data/large_pool'
SOURCES = ROOT / 'configs/upstream'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def specs():
    return json.loads((ROOT/'configs/large_pool_design.json').read_text())['sources']


def acquire():
    from acquire_data import fetch_group
    fetch_group('large')


def write_array(name, raw_y, raw_s, ids, hashes, meta):
    ids = np.asarray(ids, str)
    raw_y, raw_s = np.asarray(raw_y, float), np.asarray(raw_s, float)
    assert raw_y.shape == raw_s.shape == (meta['M'], meta['L'])
    assert len(set(ids)) == len(ids) and np.isfinite(raw_s).all()
    assert set(np.unique(raw_y)) <= {0., 1.}
    rows = np.argsort(ids)
    raw_y, raw_s, ids = raw_y[rows], raw_s[rows], ids[rows]
    hashes = np.asarray(hashes, dtype='S64')[rows]
    order = np.argsort(-raw_s, axis=1, kind='stable')[:, ::-1]
    Y, S = np.take_along_axis(raw_y, order, 1), np.take_along_axis(raw_s, order, 1)
    path = OUT/f'{name}_arrays.npz'
    np.savez_compressed(path, Y=Y, S=S, order=order, unique_id=ids, completion_sha256=hashes)
    save(OUT/f'{name}_data_checks.json', dict(**meta, array_sha256=sha(path),
         records=int(Y.size), original_index_ties=True,
         adjacent_tie_fraction=float(np.mean(np.diff(S, axis=1)==0))))
    print('ARRAY', name, Y.shape, flush=True)


def build_rlh():
    original = pq.read_table(ROOT/'data/sal/seed0.parquet', columns=['problem', 'unique_id']).to_pylist()
    id_by_problem = {r['problem']: r['unique_id'] for r in original}
    for d in specs():
        if d['family'] != 'RLHFlow':
            continue
        yy, ss, ids, hashes, last = [], [], [], [], []
        for path in sorted((DATA/d['name']).glob('*.parquet')):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4):
                for row in batch.to_pylist():
                    assert len(row['answers']) == len(row['label']) == len(row['step_scores']) == d['L']
                    yy.append(row['label'])
                    if d['aggregation'] == 'mean':
                        ss.append([float(np.mean(v)) for v in row['step_scores']])
                        last.append([v[-1] for v in row['step_scores']])
                    else:
                        ss.append(row['step_scores'])
                    ids.append(id_by_problem[row['prompt']] if d['domain']=='MATH500' else digest(row['prompt']))
                    hashes.append([digest(text) for text in row['answers']])
        write_array(d['name'], yy, ss, ids, hashes, dict(**d, label_source='publisher outcome labels'))
        if last:
            secondary = d['name'] + '_last'
            write_array(secondary, yy, last, ids, hashes, dict(d, aggregation='last', source_aggregation='mean',
                        label_source='publisher outcome labels'))


def sal_labels(workers):
    from check_sal_outcomes import check, extract_answer, parse_ground_truth
    from pebble import ProcessPool
    d = specs()[0]
    pairs, answers, scores, ids, hashes = {}, [], [], [], []
    for path in sorted((DATA/d['name']).glob('*.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4,
                     columns=['problem','solution','answer','unique_id','completions','scores']):
            for row in batch.to_pylist():
                assert len(row['completions']) == len(row['scores']) == d['L']
                ref = parse_ground_truth(row, 'math')[1]
                pp = [(extract_answer(text, 'math'), ref) for text in row['completions']]
                answers.append(pp)
                pairs.update({p:None for p in pp})
                scores.append([v[-1] for v in row['scores']])
                ids.append(row['unique_id'])
                hashes.append([digest(text) for text in row['completions']])
        print('PARSED',path.name,len(ids),flush=True)
    assert len(ids) == 500
    cache = OUT/'SAL_3B_checker_cache.json'
    inherited = [ROOT/'results/sal_labels/sal_checker_cache.json',
                 ROOT/'results/prepared/sal_1024_checker_cache.json',
                 ROOT/'results/prepared/sal_2048_checker_cache.json']
    for path in inherited + [cache]:
        if path.exists():
            for record in json.loads(path.read_text()):
                key = tuple(record['pair'])
                if key in pairs:
                    pairs[key] = (record['label'], record['status'])
    todo = [p for p, v in pairs.items() if v is None]
    reused = len(pairs) - len(todo)
    print('CHECKER',len(pairs),'pairs;',reused,'cached;',len(todo),'new',flush=True)

    def checkpoint():
        save(cache, [dict(pair=p,label=v[0],status=v[1]) for p,v in pairs.items() if v is not None])
    with ProcessPool(max_workers=workers) as pool:
        iterator = pool.map(check, todo, timeout=3, chunksize=1).result()
        for j, pair in enumerate(todo):
            try:
                pairs[pair] = next(iterator)
            except cf.TimeoutError:
                pairs[pair] = (False, 'timeout')
            except Exception as error:
                pairs[pair] = (False, 'error:' + type(error).__name__)
            if (j+1) % 2000 == 0:
                checkpoint()
                print('CHECKED',j+1,'/',len(todo),flush=True)
    checkpoint()
    raw_y = [[pairs[p][0] for p in row] for row in answers]
    meta = dict(**d, label_source='pinned Qwen checker, unchanged guard and 3 second timeout',
                unique_pairs=len(pairs), reused_pairs=reused,
                checker_statuses=dict(collections.Counter(v[1] for v in pairs.values())),
                source_cache_hashes={str(p.relative_to(ROOT)):sha(p) for p in inherited if p.exists()},
                checker_code_sha256=sha(ROOT/'experiments/check_sal_outcomes.py'))
    write_array(d['name'], raw_y, scores, ids, hashes, meta)


def manifest():
    d0 = dict(name='SAL_2048', domain='MATH500', generator='Llama-3.2-1B-Instruct',
              judge='Llama3.1-8B-PRM-Deepseek-Data', family='SAL', L=2048, M=500,
              aggregation='last', array='results/prepared/sal_2048_arrays.npz')
    ds = [d0] + [dict(**d, array=f"results/large_pool/{d['name']}_arrays.npz") for d in specs()]
    for i,d in enumerate(ds):
        d['index'] = i
        d['ready'] = (ROOT/d['array']).exists()
        d['array_sha256'] = sha(ROOT/d['array']) if d['ready'] else None
        d['split_group'] = 'SAL_questions' if d['domain']=='MATH500' else 'GSM8K_questions'
    save(OUT/'manifest.json', ds)
    print('MANIFEST',len(ds),'primary settings',flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['fetch','rlh','sal','manifest'])
    ap.add_argument('--workers',type=int,default=4)
    args = ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.mode=='fetch': acquire()
    elif args.mode=='rlh': build_rlh()
    elif args.mode=='sal': sal_labels(args.workers)
    else: manifest()
