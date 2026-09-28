"""Download fixed upstream files and verify their recorded byte hashes."""
from pathlib import Path
import argparse
import hashlib
import json
import urllib.request
ROOT = Path(__file__).resolve().parents[1]

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def fetch_group(group, verify_only=False):
    manifest = json.loads((ROOT/'configs/data_sources.json').read_text())
    for item in manifest[group]:
        path = ROOT/item['path']
        if path.exists() and path.stat().st_size == item['bytes'] and digest(path) == item['sha256']:
            print('Verified', item['path'], flush=True)
            continue
        if verify_only:
            raise RuntimeError('Missing or mismatched input: '+item['path'])
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix+'.download')
        print('Downloading', item['path'], flush=True)
        with urllib.request.urlopen(item['url'], timeout=120) as source, temporary.open('wb') as target:
            for block in iter(lambda: source.read(1 << 20), b''):
                target.write(block)
        if temporary.stat().st_size != item['bytes'] or digest(temporary) != item['sha256']:
            raise RuntimeError('Upstream byte hash mismatch: '+item['path'])
        temporary.replace(path)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', choices=['small', 'wmt', 'sal256', 'sal-large', 'large', 'all'])
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    for group in (['small','wmt','sal256','sal-large','large'] if args.group == 'all' else [args.group]):
        fetch_group(group, args.verify_only)
