"""Explicit filesystem context without changing frozen scientific JSON.

CLUSTERPREP_PATHS selects a JSON profile. CLUSTERPREP_PROJECT_ROOT overrides its
project_root. Legacy source checkouts are discovered as a convenience only;
installed wheels work with an explicit root/profile, independently of cwd.
"""
from copy import deepcopy
from functools import lru_cache
import json
import os
from pathlib import Path

PATH_FIELDS = {
    'data_dir', 'processed_dir', 'scattering_dir', 'matched_cache_dir', 'cache_dir',
    'cache_root', 'output_dir', 'log_dir', 'checkpoint', 'checkpoint_path',
    'source_experiment', 'config_path', 'source_path', 'raw_root', 'split_dir', 'real_split_dir',
    'real_registry', 'visible_registry', 'base_config', 'raw_path', 'chandra_path',
    'legacy_path', 'hdf5_path', 'path', 'annotations_dir', 'annotations',
}
ROOT_FIELDS = {'data_dir': 'datasets', 'processed_dir': 'processed',
               'scattering_dir': 'scattering', 'matched_cache_dir': 'caches',
               'cache_dir': 'caches', 'cache_root': 'caches',
               'checkpoint': 'checkpoints', 'checkpoint_path': 'checkpoints',
               'source_experiment': 'checkpoints', 'output_dir': 'outputs', 'log_dir': 'logs'}


@lru_cache(maxsize=8)
def _read_profile(filename, stamp):
    data = json.loads(Path(filename).read_text())
    if data.get('version', 1) != 1:
        raise ValueError('Unsupported path profile version')
    for key, value in data.get('roots', {}).items():
        if not Path(value).is_absolute():
            raise ValueError(f'Profile root {key} must be absolute')
    for entry in data.get('relocations', []):
        if not all(Path(entry[k]).is_absolute() for k in ('source', 'target')):
            raise ValueError('Relocation prefixes must be absolute')
    return data


def profile():
    filename = os.environ.get('CLUSTERPREP_PATHS')
    if not filename:
        return {}
    p = Path(filename).expanduser().resolve()
    return deepcopy(_read_profile(str(p), p.stat().st_mtime_ns))


def project_root(config=None):
    value = os.environ.get('CLUSTERPREP_PROJECT_ROOT') or profile().get('project_root')
    if value:
        p = Path(value).expanduser()
        if not p.is_absolute():
            raise ValueError('CLUSTERPREP_PROJECT_ROOT/project_root must be absolute')
        return p.resolve()
    starts = [Path(config).absolute().parent] if config is not None else []
    starts.append(Path(__file__).resolve().parent)
    for start in starts:
        for p in (start, *start.parents):
            if (p / 'clusterprep/pyproject.toml').is_file():
                return p
            if (p / 'pyproject.toml').is_file() and (p / 'src/clusterprep').is_dir():
                return p.parent
    if config is not None:
        return Path(config).absolute().parent
    raise ValueError('Set CLUSTERPREP_PROJECT_ROOT or CLUSTERPREP_PATHS for an installed package')


def relocate(value):
    """Longest matching prefix, at a path-component boundary; no file mutation."""
    p = Path(value).expanduser()
    if not p.is_absolute():
        return p
    entries = sorted(profile().get('relocations', []), key=lambda e: len(Path(e['source']).parts), reverse=True)
    for entry in entries:
        try:
            return Path(entry['target']) / p.relative_to(entry['source'])
        except ValueError:
            continue
    return p


def resolve_path(value, *, base=None, role=None):
    if value is None:
        return None
    text = os.fspath(value)
    # Explicit role URI avoids ambiguous automatic replacement of filenames.
    if '://' in text:
        kind, suffix = text.split('://', 1)
        roots = profile().get('roots', {})
        if kind not in roots:
            raise ValueError(f'No configured root for {kind}://')
        if Path(suffix).is_absolute() or '..' in Path(suffix).parts:
            raise ValueError('Root URI must not escape its configured root')
        return (Path(roots[kind]) / suffix).resolve()
    p = relocate(text)
    if not p.is_absolute():
        p = (Path(base) if base is not None else project_root()) / p
    p = relocate(p.resolve())
    # Writable roles can be isolated from the immutable input mirror. Retain the
    # complete project-relative suffix, so independent run/cache names do not collide.
    root = profile().get('roots', {}).get(role) if role in {'processed', 'scattering', 'caches', 'outputs', 'logs'} else None
    if root:
        target = Path(root)
        if p.is_relative_to(target):
            return p
        try:
            suffix = p.relative_to(project_root())
        except ValueError:
            suffix = Path('external') / str(p).lstrip('/')
        return target / suffix
    return p


def relocate_tree(value):
    """Map approved absolute prefixes in a *copy*, retaining IDs and all keys."""
    if isinstance(value, dict):
        return {k: relocate_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [relocate_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(relocate_tree(v) for v in value)
    if isinstance(value, (str, Path)) and Path(value).is_absolute():
        return str(relocate(value))
    return deepcopy(value)


def resolve_config(value, *, config_path, relative='project'):
    """Resolve authored config paths; never use this to rewrite a frozen registry.

    Historical suites use project-relative paths; RR settings use config-relative
    paths. matched_cohort.source is always relative to its containing config.
    """
    base = Path(config_path).resolve().parent if relative == 'config' else project_root(config_path)
    def walk(node, parent=''):
        if isinstance(node, list):
            return [walk(v, parent) for v in node]
        if not isinstance(node, dict):
            return deepcopy(node)
        result = {}
        for key, v in node.items():
            if isinstance(v, str) and (key in PATH_FIELDS or parent == 'relic_masks' or (key == 'source' and parent == 'matched_cohort')):
                use_base = Path(config_path).resolve().parent if parent == 'matched_cohort' else base
                result[key] = str(resolve_path(v, base=use_base, role=ROOT_FIELDS.get(key)))
            else:
                result[key] = walk(v, key)
        return result
    return walk(value)


def load_config_file(path, *, relative='project'):
    p = resolve_path(path)
    return resolve_config(json.loads(p.read_text()), config_path=p, relative=relative)
