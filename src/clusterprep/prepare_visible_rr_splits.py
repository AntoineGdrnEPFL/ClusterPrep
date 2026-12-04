"""Freeze grouped train/validation/test manifests of manually visible simulated RR."""
from .paths import project_root

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re

import h5py
import numpy as np
from .rr_simulated import checksum, digest, read_json, write_json

LABELS = {'Visible RR', 'Marginal RR', 'Not visible', 'Uncertain / review later'}


def timestamp(value):
    if not value:
        return datetime.min.replace(tzinfo=timezone.utc)
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Annotation timestamp must include timezone')
    return parsed.astimezone(timezone.utc)


def collect(directory):
    """Resolve decisions across all exports before filtering positives."""
    decisions, metadata, sources = {}, {}, {}
    occurrences = 0
    for path in sorted(Path(directory).glob('*.csv')):
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'sample_id', 'annotation'} <= set(reader.fieldnames or []):
                continue
            sources[str(path.resolve())] = checksum(path)
            for row in reader:
                sid, decision = row['sample_id'], row['annotation']
                if not decision:
                    continue
                match = re.fullmatch(r'(S\d+)_(Halo\d+)_([xyz])', sid)
                if not match or decision not in LABELS:
                    raise ValueError(f'Invalid sample or annotation: {path}: {sid}: {decision}')
                occurrences += 1
                moment = timestamp(row.get('updated_at', ''))
                old = decisions.get(sid)
                if old and moment == old[0] and decision != old[1]['annotation']:
                    raise ValueError(f'Conflicting annotations with identical timestamps: {sid}')
                if old is None or moment > old[0]:
                    decisions[sid] = (moment, row)
                # Metadata are independent of decision-only CSVs; reject differing identities.
                if row.get('path'):
                    identity = (row.get('snapshot'), row.get('halo_id'), row.get('projection'), row['path'], row.get('source_sha256'))
                    if sid in metadata and identity != metadata[sid][0]:
                        raise ValueError(f'Conflicting source metadata: {sid}')
                    metadata[sid] = (identity, row)
    selected = []
    for sid, (_, decision) in sorted(decisions.items()):
        if decision['annotation'] != 'Visible RR':
            continue
        if sid not in metadata:
            raise ValueError(f'Visible projection lacks HDF5 metadata: {sid}')
        row = metadata[sid][1]
        snap, halo, axis = sid.split('_')
        if (row['snapshot'], row['halo_id'], row['projection']) != (snap, halo, axis):
            raise ValueError(f'Sample ID disagrees with metadata: {sid}')
        selected.append(dict(sample_id=sid, snapshot=snap, halo_id=halo, projection=axis,
            group_id=halo, hdf5_path=str(Path(row['path']).resolve()), source_sha256=row['source_sha256'],
            redshift=float(row['redshift']), label=1, rr_target=1, labels=['RR'],
            annotation='Visible RR', updated_at=decision.get('updated_at', ''),
            comment=decision.get('comment', '')))
    if not selected:
        raise ValueError('No manually Visible RR projections found')
    return selected, dict(files=sources, annotated_occurrences=occurrences,
        unique_annotated_projections=len(decisions), visible_projections=len(selected))


def validate_sources(rows):
    by_path = {}
    for row in rows:
        by_path.setdefault(row['hdf5_path'], []).append(row)
    for path, samples in by_path.items():
        actual = checksum(path)
        if any(row['source_sha256'] != actual for row in samples):
            raise ValueError(f'HDF5 checksum mismatch: {path}')
        with h5py.File(path, 'r') as handle:
            for row in samples:
                maps = handle[row['halo_id']]['maps']
                if maps.ndim != 3 or maps.shape[0] != 3:
                    raise ValueError(f'Expected three projections: {row["sample_id"]}')


def make_folds(rows, seed=42, n_folds=5, test_fraction=.2):
    if not 0 < test_fraction < 1 or n_folds < 2:
        raise ValueError('Require 0 < test_fraction < 1 and n_folds >= 2')
    groups = sorted({r['group_id'] for r in rows})
    ordered = np.random.default_rng(seed).permutation(groups).tolist()
    n_test = max(1, int(round(len(groups)*test_fraction)))
    test = set(ordered[:n_test]); development = ordered[n_test:]
    if len(development) < n_folds:
        raise ValueError('Too few development groups for requested folds')
    validation_groups = [set(chunk.tolist()) for chunk in np.array_split(development, n_folds)]
    folds = []
    for index, validation in enumerate(validation_groups):
        train = set(development)-validation
        partitions = dict(train=train, validation=validation, test=test)
        fold = dict(fold=index, groups={k:sorted(v) for k,v in partitions.items()})
        for name, members in partitions.items():
            fold[name] = sorted(r['sample_id'] for r in rows if r['group_id'] in members)
        assert not (train & validation or train & test or validation & test)
        assert set.union(train, validation, test) == set(groups)
        folds.append(fold)
    return folds


def write_table(path, rows):
    fields = ['sample_id','snapshot','halo_id','projection','group_id','hdf5_path','source_sha256','redshift','label','rr_target','labels','annotation','updated_at','comment']
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, 'labels':'RR'})
    temporary.replace(path)


def prepare(directory, output, seed=42, n_folds=5, test_fraction=.2):
    rows, provenance = collect(directory)
    validate_sources(rows)
    folds = make_folds(rows, seed, n_folds, test_fraction)
    registry = dict(version=1, seed=seed, n_folds=n_folds, test_fraction=test_fraction,
        group_policy='shared_halo_id_conservative',
        identity_caveat='Numerical halo IDs grouped across snapshots; physical correspondence unverified.',
        label_policy='Only latest manually Visible RR decisions; all targets RR=1.',
        scope='Positive simulated HDF5 projection manifests; not a generated FITS training manifest.',
        sources=provenance, samples=rows, folds=folds, script_sha256=checksum(__file__))
    registry['fingerprint'] = digest(registry)
    output = Path(output)
    # Check the frozen registry before overwriting any derived artifact.
    write_json(output/'registry.json', registry, immutable=True)
    write_table(output/'selected_visible_rr.csv', rows)
    by_id = {r['sample_id']:r for r in rows}
    for fold in folds:
        write_json(output/f"fold_{fold['fold']}.json", fold, immutable=True)
        for partition in ['train','validation','test']:
            write_table(output/f"fold_{fold['fold']}_{partition}.csv", [by_id[s] for s in fold[partition]])
    summary = dict(visible_projections=len(rows), snapshot_halos=len({(r['snapshot'],r['halo_id']) for r in rows}),
        conservative_groups=len({r['group_id'] for r in rows}),
        folds=[dict(fold=f['fold'], **{k:dict(projections=len(f[k]),groups=len(f['groups'][k])) for k in ['train','validation','test']}) for f in folds])
    write_json(output/'summary.json', summary)
    return summary


def main():
    project = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, default=project/'candidate_RR_simulated')
    parser.add_argument('--output', type=Path, default=project/'clusterprep/data/simulated_rr/visible_splits')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--test-fraction', type=float, default=.2)
    args = parser.parse_args()
    import json
    print(json.dumps(prepare(args.annotations,args.output,args.seed,args.n_folds,args.test_fraction),indent=2))


if __name__ == '__main__':
    main()
