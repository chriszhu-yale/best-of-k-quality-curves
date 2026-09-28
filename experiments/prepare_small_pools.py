"""Build the small-pool cache, adding SAL after its outcome checks finish."""
from pathlib import Path
import numpy as np
from corpus_utils import cases
from datasets import ROOT, OUT

def update_cache(arrays, path):
    if path.exists():
        with np.load(path) as previous:
            assert set(previous.files).issubset(arrays), 'Existing cache has unrecognized settings'
            for name in previous.files:
                np.testing.assert_array_equal(previous[name], arrays[name])
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f,**arrays)
    temporary.replace(path)

if __name__=='__main__':
    arrays={name:Y for name,_,Y,_ in cases()}
    with np.load(ROOT/'results/sal_labels/sal_arrays.npz') as data:
        arrays['SAL_256']=data['Y']
    assert len(arrays)==20
    OUT.mkdir(parents=True,exist_ok=True)
    update_cache(arrays,OUT/'existing_arrays.npz')
    print('Verified existing settings and wrote the complete 20-setting cache.')
