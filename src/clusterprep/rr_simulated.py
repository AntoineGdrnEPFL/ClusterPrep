"""Shared, versioned configuration and leakage guards for the simulated RR study."""
import hashlib
import json
from pathlib import Path

VERSION = 1
LABEL_ASSUMPTION = 'All unannotated simulated projections are weak RR positives; 3D relic presence does not establish projected visibility.'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def seed_for(seed, *parts):
    return int(digest([seed, *parts])[:16], 16)


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value, *, immutable=False):
    path = Path(path)
    if immutable and path.exists():
        if read_json(path) != value:
            raise ValueError(f'Existing artifact differs; choose a new output directory: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def load_config(path):
    config = read_json(path)
    base = Path(path).resolve().parent
    for key in ('data_dir', 'split_dir', 'output_dir'):
        config[key] = str((base / config[key]).resolve())
    if config.get('relic_masks'):
        config['relic_masks'] = {k: str((base / v).resolve()) for k,v in config['relic_masks'].items()}
    for snapshot in config['snapshots']:
        snapshot['path'] = str((base / snapshot['path']).resolve())
        z = snapshot.get('redshift')
        if not isinstance(z, (int, float)) or not 0 < z < 100:
            raise ValueError('Each snapshot needs an explicit, verified positive redshift (no filename inference)')
    ids = [s['id'] for s in config['snapshots']]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Unique snapshot IDs required')
    for name in ids:
        if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in name):
            raise ValueError('Snapshot IDs must be filename-safe')
    config.setdefault('seed', 42)
    config.setdefault('n_folds', 5)
    return config


def audit_fold(outer, fold):
    train, val, test = (set(fold[k]) for k in ('train', 'validation', 'test'))
    if not train or not val or train & val or (train | val) & test:
        raise ValueError('Real cluster leakage or empty partition')
    if train | val != set(outer['train']) or test != set(outer['test']):
        raise ValueError('Fold disagrees with outer split')
    if set(fold['reference_pool']) != train:
        raise ValueError('Instrumental references must be exactly the real training pool')
    a, b = (set(fold[k]) for k in ('halo_train', 'halo_validation'))
    if not a or not b or a & b or a | b != {h['group_id'] for h in outer['halos']}:
        raise ValueError('Halo leakage or incomplete halo partition')
    clusters = [{outer['real_samples'][k]['cluster_id'] for k in keys} for keys in (train, val, test)]
    if any(clusters[i] & clusters[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Real aliases cross partitions')
    for key in train | val:
        if outer['real_samples'][key]['rr_target'] != 0:
            raise ValueError('Real RR in development pool')
