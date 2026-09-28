"""Fixed random streams for the released experimental settings."""
from pathlib import Path
import hashlib
import json
_SEEDS = json.loads((Path(__file__).resolve().parents[1]/'configs/random_seeds.json').read_text())
def seed_for(name):
    if name in _SEEDS:
        return _SEEDS[name]
    # Unregistered settings use a deterministic stream; published renamed keys
    # must be present so a typo cannot silently change a replication.
    if name.startswith(('audit_', 'pilot_iid_', 'score_prediction_', 'subset_', 'pool_scaling_', 'budget_', 'large_pool_point_')):
        raise KeyError('Missing fixed seed: '+name)
    return 20260915+int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
