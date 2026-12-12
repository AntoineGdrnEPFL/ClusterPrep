#!/usr/bin/env python3
"""Freeze the historical paired cohort and prepare a controlled CSCS campaign."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

PARTS = ('train', 'validation', 'test')
MODELS = {'cnn': 'SimpleCNN', 'image_cnn': 'ImageCNN', 'fusion': 'FusionCNN',
          'dual_encoder_cnn': 'DualEncoderCNN', 'dual_ssn': 'DualSSN',
          'dual_encoder_ssn': 'DualEncoderSSN'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def membership(splits):
    return tuple(frozenset(splits[p]) for p in PARTS)


def validate(splits, samples, expected):
    """Validate observation keys AND parent cluster IDs, including variant aliases."""
    seen = set()
    for part in PARTS:
        keys = splits[part]
        require(keys and len(keys) == len(set(keys)), f'Empty/duplicate {part}')
        require(set(keys) <= samples.keys(), 'Unknown observation')
        ids = [samples[k]['cluster_id'] for k in keys]
        require(len(ids) == len(set(ids)), 'Repeated parent cluster/augmentation')
        require(not seen.intersection(ids), 'Parent cluster leakage')
        seen.update(ids)
        require({samples[k]['label'] for k in keys} == {'DE', 'NDE'}, 'Missing class')
    require(set().union(*membership(splits)) == set(expected), 'Wrong cohort coverage')


def extend(paired, samples, seed):
    from sklearn.model_selection import train_test_split
    extra = sorted(k for k, s in samples.items() if not s['has_chandra'])
    fraction = len(paired['validation']) / (len(paired['train']) + len(paired['validation']))
    train, val = train_test_split(extra, test_size=fraction, random_state=seed,
                                 stratify=[samples[k]['label'] for k in extra])
    result = {p: list(paired[p]) for p in PARTS}
    result['train'] += sorted(train)
    result['validation'] += sorted(val)
    return result


def scientific(config):
    # Only operational settings may differ between historical and target runs.
    return {k: v for k, v in config.items() if k not in {
        'name', 'mode', 'device', 'processed_dir', 'verbose', 'cache', 'num_workers',
        'use_compile', 'compile_backend', 'compile_mode', 'compile_dynamic', 'non_blocking'}}


def prepare(project, output, seed):
    import clusterprep.training as training
    import sklearn
    from clusterprep.io import get_data_info_dict
    from clusterprep.labels import labels_for
    require(not output.exists(), 'Output already exists; use a new directory')
    original = project / 'results/clusterprep'
    runs = {}
    for model in MODELS:
        for mode in ('pair', 'multimodal'):
            entries = [p.parent for p in sorted((original / model).glob('*/config.json'))
                       if read(p)['config']['mode'] == mode]
            require(len(entries) == 5, f'Expected five original {model}/{mode} runs')
            runs[model, mode] = entries
    # Date order defines historical fold numbering for SimpleCNN. All other runs
    # are matched by membership, never by directory order or metric performance.
    anchors = [read(p / 'splits.json') for p in runs['cnn', 'pair']]
    saved_samples = anchors[0]['samples']
    samples = {k: {'cluster_id': v['cluster_id'], 'label': v['class'],
                   'has_chandra': bool(v['chandra_path'])} for k, v in saved_samples.items()}
    paired_keys = {k for k, v in samples.items() if v['has_chandra']}
    require(len(samples) == 207 and len(paired_keys) == 85, 'Expected 85 paired + 122 radio-only')
    require(len({v['cluster_id'] for v in samples.values()}) == 207, 'Nonunique cluster IDs')
    live = get_data_info_dict(project / 'scratch/data/PSZ2/classified', ['DE', 'NDE'])
    require(set(live) == set(samples), 'Live cohort differs from saved 207 clusters')
    inputs = []
    for k, s in samples.items():
        require(live[k]['cluster_id'] == s['cluster_id'] and labels_for(live[k]) == {s['label']}
                and bool(live[k]['chandra_path']) == s['has_chandra'], f'Changed sample {k}')
        for field in ('raw_path', 'chandra_path'):
            if live[k][field]:
                path = Path(live[k][field])
                old = anchors[0]['source_signatures'][k][field]
                require(path.stat().st_size == old['bytes'], f'Changed input size: {path}')
                inputs.append({'path': str(path.relative_to(project)), 'sha256': digest(path)})
    source_dir = Path(training.__file__).parent
    source_hash = training._fingerprint({p.name: p.read_text() for p in sorted(source_dir.glob('*.py'))})
    folds, test_ids = [], []
    for fold, anchor in enumerate(anchors):
        pair = {p: anchor[p] for p in PARTS}
        validate(pair, samples, paired_keys)
        multi = extend(pair, samples, seed + fold)
        validate(multi, samples, samples)
        for part in PARTS:
            require(set(multi[part]) & paired_keys == set(pair[part]), 'Paired assignment changed')
        require(multi['test'] == pair['test'], 'Test changed')
        test_ids.extend(pair['test'])
        folds.append({'fold': fold, 'seed': seed + fold, 'pair': pair, 'multimodal': multi,
                      'counts': {mode: {p: dict(Counter(samples[k]['label'] for k in sp[p]))
                                        for p in PARTS} for mode, sp in [('pair', pair), ('multimodal', multi)]}})
    require(len(test_ids) == len(set(test_ids)) == 85 and set(test_ids) == paired_keys,
            'Paired test folds must partition all 85 clusters exactly once')
    audit, jobs, index = [], [], []
    for model in MODELS:
        for fold, anchor in enumerate(anchors):
            matches = [p for p in runs[model, 'pair'] if membership(read(p/'splits.json')) == membership(anchor)]
            require(len(matches) == 1, f'Nonidentical historical paired splits: {model}/{fold}')
            pair_run = matches[0]
            multi_matches = [p for p in runs[model, 'multimodal']
                             if set(read(p/'splits.json')['test']) & paired_keys == set(anchor['test'])]
            require(len(multi_matches) == 1, 'Ambiguous historical multimodal fold')
            historical = {'pair': pair_run, 'multimodal': multi_matches[0]}
            cfg = read(pair_run/'config.json')
            baseline = asdict(training.ExperimentConfig(**cfg['config']))
            require(baseline['radio_source'] == 'RAW' and baseline['task'] == 'de_nde', 'Wrong task/source')
            require(baseline['modalities'] in (None, ['radio', 'xray']), 'Unexpected modalities')
            # No source equivalence is assumed across historical pipeline versions.
            reasons = []
            if cfg.get('library_source_sha256') != source_hash:
                reasons.append('Historical library fingerprint differs; scientific code equivalence not established')
            for filename in ('best.pt', 'test_predictions.csv', 'status.json'):
                if not (pair_run/filename).is_file(): reasons.append(f'Missing {filename}')
            if (pair_run/'status.json').exists() and read(pair_run/'status.json')['status'] != 'completed':
                reasons.append('Incomplete historical run')
            reuse = not reasons
            record = {'model': model, 'fold': fold, 'paired_reusable': reuse,
                      'rerun_reasons': reasons, 'originals': {}}
            for mode, path in historical.items():
                old_config = read(path/'config.json')
                normalized = asdict(training.ExperimentConfig(**old_config['config']))
                record['originals'][mode] = {'run': str(path.relative_to(project)),
                    'files': {f: {'path': str((path/f).relative_to(project)), 'sha256': digest(path/f)}
                              for f in ('config.json', 'splits.json', 'best.pt', 'test_predictions.csv')},
                    'library_source_sha256': old_config.get('library_source_sha256'),
                    'scientific_differences_from_paired': {k: [scientific(baseline).get(k), scientific(normalized).get(k)]
                        for k in scientific(baseline).keys() | scientific(normalized).keys()
                        if scientific(baseline).get(k) != scientific(normalized).get(k)}}
            # Use the paired architecture's original parameters for BOTH strategies.
            for mode in ('pair', 'multimodal'):
                job_id = f'{model}_{mode}_fold_{fold}'
                config = {**baseline, 'name': f'controlled_{job_id}', 'mode': mode,
                          'device': 'cuda', 'use_compile': False, 'processed_dir': 'processed'}
                require(scientific(config) == scientific(baseline), 'Hyperparameters changed')
                suite = {'data_dir': 'scratch/data/PSZ2/classified', 'class_names': ['DE', 'NDE'],
                         'output_dir': 'results/controlled_de_nde', 'comparison_cohort': 'paired',
                         'split': {'splits': [folds[fold][mode][p] for p in PARTS]},
                         'experiments': [config]}
                relative = f'configs/{job_id}.json'
                write(output/relative, suite)
                index.append({'model': model, 'fold': fold, 'mode': mode, 'job_id': job_id,
                              'config': relative, 'reused_run': str(pair_run.relative_to(project))
                              if reuse and mode == 'pair' else None})
                if not (reuse and mode == 'pair'):
                    jobs.append({'id': job_id, 'config': relative, 'kind': 'train', 'seconds': 7200,
                                 'options': {'threads': 1}})
            audit.append(record)
    write(output/'protocol.json', {'version': 1, 'samples': samples, 'folds': folds,
          'current_library_source_sha256': source_hash, 'radio_source': 'RAW', 'xray_source': 'CHANDRA',
          'extra_validation_fraction': 'paired_validation / (paired_training + paired_validation)',
          'split_algorithm': 'sklearn.model_selection.train_test_split, stratify=DE/NDE, sorted keys',
          'seed': seed, 'split_library_version': sklearn.__version__, 'runs': index})
    write(output/'audit.json', {'all_six_paired_splits_identical': True, 'runs': audit})
    write(output/'inputs.json', inputs)
    write(output/'campaign.json', {'jobs': jobs})
    # Small per-architecture campaigns fit into the conservative 12-hour budget.
    for model in MODELS:
        write(output/f'campaign_{model}.json', {'jobs': [j for j in jobs if j['id'].startswith(model+'_')]})
    write(output/'checksums.json', {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*.json'))})
    print(json.dumps({'output': str(output), 'jobs': len(jobs), 'identical_paired_splits': True,
                      'fold_counts': [{m: [len(f[m][p]) for p in PARTS] for m in ('pair','multimodal')} for f in folds]}, indent=2))


def verify_artifacts(output):
    for name, expected in read(output/'checksums.json').items():
        require(digest(output/name) == expected, f'Changed generated artifact {name}')


def verify(project, output):
    from clusterprep.paths import resolve_path
    import clusterprep.training as training
    verify_artifacts(output)
    source_dir = Path(training.__file__).parent
    source_hash = training._fingerprint({p.name: p.read_text() for p in sorted(source_dir.glob('*.py'))})
    require(source_hash == read(output/'protocol.json')['current_library_source_sha256'],
            'Training source changed since preparation; audit and regenerate the campaign')
    for entry in read(output/'inputs.json'):
        path = resolve_path(project/entry['path'])
        require(digest(path) == entry['sha256'], f'Changed scientific input {path}')
    protocol = read(output/'protocol.json')
    for fold in protocol['folds']:
        for mode in ('pair', 'multimodal'):
            expected = {k for k, s in protocol['samples'].items() if mode == 'multimodal' or s['has_chandra']}
            validate(fold[mode], protocol['samples'], expected)
    print('Generated artifacts, frozen cohorts and RAW/CHANDRA input hashes verified.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'verify'])
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42000)
    args = p.parse_args()
    if args.action == 'prepare': prepare(args.project.resolve(), args.output.resolve(), args.seed)
    else: verify(args.project.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
