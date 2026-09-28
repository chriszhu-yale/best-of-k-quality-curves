"""Validate released large SAL pools using the unchanged pinned Qwen checker."""
import argparse
import collections
import hashlib
import json
from concurrent.futures import TimeoutError
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from pebble import ProcessPool

from check_sal_outcomes import check, extract_answer, parse_ground_truth

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, choices=[1024, 2048], required=True)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    out = ROOT / 'results/prepared'
    out.mkdir(parents=True, exist_ok=True)
    pairs, answers, scores, ids, hashes, selected = {}, [], [], [], [], []
    aggregate_checks = 0
    for file in sorted((ROOT / 'data/sal_large').glob(f'{args.L}_*.parquet')):
        pf = pq.ParquetFile(file)
        columns = ['problem', 'solution', 'answer', 'unique_id', 'completions', 'scores']
        has_aggregate = 'agg_scores' in pf.schema_arrow.names
        if has_aggregate:
            columns += ['agg_scores', 'pred']
        for batch in pf.iter_batches(batch_size=8, columns=columns):
            for row in batch.to_pylist():
                assert len(row['completions']) == len(row['scores']) == args.L
                assert all(len(s) > 0 for s in row['scores'])
                ss = np.array([s[-1] for s in row['scores']], float)
                if has_aggregate:
                    assert np.array_equal(ss, np.array(row['agg_scores']))
                    aggregate_checks += 1
                ref = parse_ground_truth(row, 'math')[1]
                pp = [(extract_answer(t, 'math'), ref) for t in row['completions']]
                answers.append(pp)
                pairs.update({p: None for p in pp})
                if has_aggregate:
                    pair = (extract_answer(row['pred'], 'math'), ref)
                    selected.append(pair)
                    pairs[pair] = None
                scores.append(ss)
                ids.append(row['unique_id'])
                hashes.append([hashlib.sha256(t.encode()).hexdigest() for t in row['completions']])
        print('Parsed', file.name, 'rows', len(ids), flush=True)
    assert len(ids) == len(set(ids)) == 500
    cache = out / f'sal_{args.L}_checker_cache.json'
    for p in [ROOT/'results/sal_labels/sal_checker_cache.json', cache]:
        if p.exists():
            for item in json.loads(p.read_text()):
                key = tuple(item['pair'])
                if key in pairs:
                    pairs[key] = (item['label'], item['status'])
    todo = [p for p, v in pairs.items() if v is None]
    print('Unique pairs', len(pairs), 'new', len(todo), flush=True)

    def save():
        temp = cache.with_suffix('.tmp')
        temp.write_text(json.dumps([dict(pair=p, label=v[0], status=v[1])
                                   for p, v in pairs.items() if v is not None]) + '\n')
        temp.replace(cache)

    with ProcessPool(max_workers=args.workers) as pool:
        it = pool.map(check, todo, timeout=3, chunksize=1).result()
        for j, pair in enumerate(todo):
            try:
                pairs[pair] = next(it)
            except TimeoutError:
                pairs[pair] = (False, 'timeout')
            except Exception as exc:
                pairs[pair] = (False, 'error:' + type(exc).__name__)
            if (j+1) % 2000 == 0:
                save()
                print(j+1, 'checked', flush=True)
    save()
    raw_y = np.array([[pairs[p][0] for p in row] for row in answers], float)
    raw_s = np.array(scores)
    assert np.isfinite(raw_s).all()
    order = np.argsort(-raw_s, axis=1, kind='stable')[:, ::-1]
    Y = np.take_along_axis(raw_y, order, 1)
    S = np.take_along_axis(raw_s, order, 1)
    array_file = out / f'sal_{args.L}_arrays.npz'
    np.savez_compressed(array_file, Y=Y, S=S, order=order, unique_id=np.array(ids),
                        completion_sha256=np.asarray(hashes, dtype='S64'))
    report = dict(L=args.L, M=500, records=int(Y.size), unique_pairs=len(pairs),
                  checker_statuses=dict(collections.Counter(v[1] for v in pairs.values())),
                  last_score_aggregate_rows_verified=aggregate_checks,
                  top_accuracy=float(Y[:, -1].mean()), overall_accuracy=float(Y.mean()),
                  adjacent_tie_fraction=float(np.mean(np.diff(S, axis=1)==0)),
                  array_sha256=hashlib.sha256(array_file.read_bytes()).hexdigest())
    if selected:
        selected_labels = np.array([pairs[p][0] for p in selected])
        report['selected_pred_accuracy'] = float(selected_labels.mean())
        report['selected_pred_candidate_disagreements'] = int(np.sum(selected_labels != Y[:, -1]))
    (out / f'sal_{args.L}_checks.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
