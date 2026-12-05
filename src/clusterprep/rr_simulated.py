"""Shared, versioned configuration and leakage guards for the simulated RR study."""
import os
import tempfile
from contextvars import ContextVar
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

VERSION = 1
LABEL_ASSUMPTION = 'All unannotated simulated projections are weak RR positives; 3D relic presence does not establish projected visibility.'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


_CHECKSUMS = ContextVar('rr_verified_inputs', default=None)


def file_stamp(path):
    from .paths import resolve_path
    stat = resolve_path(path).stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@contextmanager
def checksum_scope(records=None):
    """Run-local memoization, never a persistent trust database."""
    records = {} if records is None else records
    token = _CHECKSUMS.set(records)
    try:
        yield records
    finally:
        _CHECKSUMS.reset(token)


def verify_checksums(records):
    # Re-read every immutable input before committing the authoritative manifest.
    with checksum_scope():
        for path, (stamp, expected) in records.items():
            if file_stamp(path) != stamp or checksum(path) != expected:
                raise ValueError(f'Input changed during generation: {path}')


def checksum(path):
    h = hashlib.sha256()
    from .paths import resolve_path
    path = resolve_path(path)
    stamp = file_stamp(path)
    cache = _CHECKSUMS.get()
    key = str(path)
    if cache is not None and key in cache:
        if cache[key][0] != stamp:
            raise ValueError(f'Input changed during generation: {path}')
        return cache[key][1]
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    if file_stamp(path) != stamp:
        raise ValueError(f'File changed while hashing: {path}')
    result = h.hexdigest()
    if cache is not None:
        cache[key] = (stamp, result)
    return result


def seed_for(seed, *parts):
    return int(digest([seed, *parts])[:16], 16)


def read_json(path):
    from .paths import resolve_path
    return json.loads(resolve_path(path).read_text())


def write_json(path, value, *, immutable=False):
    from .paths import resolve_path
    path = resolve_path(path)
    if immutable and path.exists():
        if read_json(path) != value:
            raise ValueError(f'Existing artifact differs; choose a new output directory: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)



def load_config(path):
    from .paths import resolve_path
    path = resolve_path(path)
    config = read_json(path)
    for snapshot in config['snapshots']:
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
    from .paths import resolve_config
    return resolve_config(config, config_path=path, relative="config")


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
