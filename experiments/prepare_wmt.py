"""Build WMT22 fixed pools from pinned public MQM and GEMBA data.

Include every non-reference system with a human score and both GPT-4 scores;
then retain all segments with complete records across these systems. No
performance-based filtering is used. Quality is clip(1 + MQM / 25, 0, 1).
The 25-point scale is fixed by the WMT MQM rubric, not fitted to this dataset.
"""
from pathlib import Path
from collections import defaultdict
import json
import hashlib
import numpy as np
from corpus_utils import sort_pool

ROOT = Path(__file__).resolve().parents[1]


def build():
    folder = ROOT / 'data/wmt22'
    out = ROOT / 'results/prepared'
    out.mkdir(exist_ok=True, parents=True)
    arrays = {}; reports = []
    for lang in ['en-de', 'zh-en']:
        human = defaultdict(dict)
        excluded_refs = 0
        with (folder / f'{lang}.mqm.tsv').open() as f:
            assert f.readline().rstrip('\n').split('\t') == ['sys','hyp','domain','doc','source','ref','score','seg_id']
            for line in f:
                fields = line.rstrip('\n').split('\t')
                system = fields[0]
                # A reference translation contains an embedded tab. References
                # are excluded before parsing candidate records.
                if system.startswith('ref'):
                    excluded_refs += 1
                    continue
                assert len(fields) == 8, fields
                sid = int(fields[-1]); raw = fields[-2]
                assert sid not in human[system]
                human[system][sid] = None if raw == 'None' else float(raw)
        score = {}
        for kind in ['src', 'refA']:
            by = defaultdict(list)
            for line in (folder / f'{lang}.gpt4-{kind}.score').open():
                system, value = line.strip().split('\t')
                by[system].append(float(value))
            score[kind] = by
        systems = sorted(s for s, ys in human.items() if any(v is not None for v in ys.values())
                         and all(s in score[k] for k in score))
        missing_systems = sorted(set(human)-set(systems))
        valid = set.intersection(*[{i for i, y in human[s].items() if y is not None} for s in systems])
        ids = sorted(valid)
        assert ids and systems
        raw = np.array([[human[s][i] for s in systems] for i in ids])
        Y0 = np.clip(1+raw/25, 0, 1)
        assert np.isfinite(Y0).all() and np.all(raw <= 0)
        for kind in ['src', 'refA']:
            assert all(len(score[kind][s]) == len(human[s]) for s in systems)
            S0 = np.array([[score[kind][s][i-1] for s in systems] for i in ids])
            name = f'WMT22_{lang}_{kind}'
            S,Y = sort_pool(S0,Y0,name)
            arrays[name+'_S'] = S; arrays[name+'_Y'] = Y
            arrays[name+'_ids'] = np.array(ids)
            reports.append(dict(case=name, M=len(ids), L=len(systems), systems=systems,
                excluded_unannotated_systems=missing_systems, excluded_reference_records=excluded_refs,
                all_segment_count=len(human[systems[0]]), raw_min=float(raw.min()), raw_max=float(raw.max()),
                clipped_fraction=float(np.mean(raw < -25)), mean_quality=float(Y.mean()),
                tied_pairs_fraction=float(np.mean(np.diff(np.sort(S0,axis=1),axis=1)==0)),
                transformation='clip(1 + MQM / 25, 0, 1)',
                tie_rule='fixed seeded random order, independent of human outcomes'))
    path=out/'wmt_arrays.npz'; np.savez_compressed(path, **arrays)
    (out/'wmt_data_checks.json').write_text(json.dumps(dict(settings=reports,
        arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),indent=2))
    print(json.dumps(reports,indent=2))


if __name__ == '__main__':
    build()
