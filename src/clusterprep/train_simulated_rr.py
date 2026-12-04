"""Manifest adapter into the existing ClusterDataset/run_experiment pipeline."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from .rr_simulated import (load_config, read_json, write_json, audit_fold, checksum,
                           LABEL_ASSUMPTION)


def load_manifest_dataset(config, fold_index, experiment):
    outer = read_json(Path(config['split_dir']) / 'outer_split.json')
    fold = read_json(Path(config['split_dir']) / f'fold_{fold_index}.json')
    audit_fold(outer, fold)
    root = Path(config['output_dir']) / experiment / f'fold_{fold_index}'
    manifest = read_json(root / 'manifest.json')
    generation = read_json(root / 'generation.json')
    if generation.get('grid_version') != 2:
        raise ValueError('Regenerate this study with the halo-field grid (version 2)')
    if generation['outer'] != outer or generation['fold'] != fold or manifest['fingerprint'] != generation['fingerprint']:
        raise ValueError('Manifest provenance disagrees with splits')
    info = {k: {**v, 'chandra_path': None, 'radio_full_field': True} for k, v in outer['real_samples'].items()}
    splits = [list(fold[k]) for k in ('train', 'validation', 'test')]
    for key in splits[0] + splits[1]:
        if checksum(info[key]['raw_path']) != info[key]['hash']:
            raise ValueError('Development observation changed since split preparation')
    halo_groups = {(h['snapshot'], h['halo_id']): h['group_id'] for h in outer['halos']}
    seen = set()
    for row in manifest['samples']:
        key = row['sample_id']
        partition = row['split']
        if partition not in {'train', 'validation'} or key in info or key in seen:
            raise ValueError('Duplicate or invalid manifest sample')
        if row['fold'] != fold_index or row['label'] != 1 or row['fingerprint'] != manifest['fingerprint']:
            raise ValueError('Invalid manifest label/provenance')
        permitted = fold['halo_train' if partition == 'train' else 'halo_validation']
        if halo_groups.get((row['snapshot'], row['halo_id'])) != row['group_id']:
            raise ValueError('Manifest halo identity disagrees with split registry')
        if row['group_id'] not in permitted or row['reference_lotss_id'] not in fold['reference_pool']:
            raise ValueError('Halo or instrumental reference leakage')
        reference = outer['real_samples'][row['reference_lotss_id']]
        if row['reference_lotss_path'] != reference['raw_path']:
            raise ValueError('Reference path disagrees with reference ID')
        if checksum(row['output_fits_path']) != row['output_sha256']:
            raise ValueError('Generated FITS changed')
        policy = config.get('cnn_preprocessing', {}).get('fov', {})
        if policy.get('mode') == 'matched_fov':
            audit = row.get('study_fov_audit', {})
            if audit.get('policy') != policy or audit.get('signal_retained', 0) < config.get('minimum_signal_retained', .99):
                raise ValueError('Matched-FOV training requires regenerated, audited signal retention')
        if row.get('signal_snr_calibration', {}).get('status', 'accepted') != 'accepted':
            raise ValueError('Flagged signal-amplification sample must be resolved before training')
        seen.add(key)
        # Existing trainer requires unique observation IDs. Group identity remains
        # separate, audited before expansion and used for aggregate evaluation.
        info[key] = dict(cluster_id=key, raw_path=row['output_fits_path'], labels=['RR'],
                         chandra_path=None, simulation_group_id=row['group_id'], radio_full_field=True)
        splits[0 if partition == 'train' else 1].append(key)
    for keys in splits[:2]:
        if not any(k in seen for k in keys):
            raise ValueError('Each development partition needs simulated RR')
    if config.get('cnn_preprocessing'):
        for item in info.values():
            item['rr_study'] = config['cnn_preprocessing']
    return info, splits, manifest


def aggregate_predictions(predictions, info):
    groups = {}
    for p in predictions:
        key = p['key']
        group = ('sim:' + info[key]['simulation_group_id'] if 'simulation_group_id' in info[key]
                 else 'real:' + info[key]['cluster_id'])
        groups.setdefault(group, []).append(p)
    return [dict(cluster_id=key, label=values[0]['label'],
                 probability=float(np.mean([v['probabilities'][1] for v in values])),
                 loss=float(np.mean([v['loss'] for v in values])), observations=len(values))
            for key, values in sorted(groups.items())]


def metrics(rows, threshold):
    y = np.array([r['label'] for r in rows])
    scores = np.array([r['probability'] for r in rows])
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return dict(n=len(rows), counts=dict(nRR=int(sum(y == 0)), RR=int(sum(y == 1))),
                loss=float(np.mean([r['loss'] for r in rows])), threshold=float(threshold),
                accuracy=float(accuracy_score(y, predicted)), precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)), f1=float(f1_score(y, predicted, zero_division=0)),
                roc_auc=float(roc_auc_score(y, scores)) if len(set(y)) == 2 else None,
                pr_auc=float(average_precision_score(y, scores)) if len(set(y)) == 2 else None,
                false_positive_rate=float(fp/(tn+fp)) if tn+fp else None,
                confusion_matrix=[[int(tn), int(fp)], [int(fn), int(tp)]])


def train(config, fold_index, experiment):
    from .training import ExperimentConfig, run_experiment
    info, splits, manifest = load_manifest_dataset(config, fold_index, experiment)
    options = dict(config.get('training', {}))
    # Strict opt-in study contract; no second noise, test selection or modality.
    forbidden = {'task', 'mode', 'evaluate_test', 'radio_source', 'radio_preprocessing', 'candidate_policy',
                 'cross_validation', 'transfer', 'normalization_bounds', 'matched_resolution', 'modalities'}
    if forbidden & options.keys():
        raise ValueError(f'Study fixes these options: {sorted(forbidden & options.keys())}')
    if options.get('augmentation', {}).get('radio_noise', {}).get('enabled', False):
        raise ValueError('Synthetic FITS already contain noise; second augmentation forbidden')
    if options.get('normalization'):
        raise ValueError('This adapter uses historical per-image normalization only')
    experiment_config = ExperimentConfig(**{**options, 'name': f'simulated_rr_{experiment}_fold_{fold_index}',
        'seed': options.get('seed', config['seed']), 'task': 'rr_binary',
        'candidate_policy': 'ignore', 'mode': 'raw', 'evaluate_test': False})
    root = Path(config['output_dir']) / experiment / f'fold_{fold_index}'
    run = run_experiment(info, experiment_config, root / 'training', splits=splits,
                         split_metadata=dict(manifest=str(root / 'manifest.json'),
                                             label_assumption=LABEL_ASSUMPTION))
    predictions = read_json(run / 'validation_predictions.json')
    rows = aggregate_predictions(predictions, info)
    # Cluster/halo-weighted threshold selection, before any final FITS is read.
    grid = config.get('decision_threshold_grid', [i/100 for i in range(5, 100, 5)])
    if not grid or not all(np.isfinite(t) and 0 <= t <= 1 for t in grid):
        raise ValueError('Invalid decision threshold grid')
    threshold = max(sorted(grid), key=lambda t: metrics(rows, t)['f1'])
    report = dict(label_assumption=LABEL_ASSUMPTION, domain='mixed synthetic RR / real nRR',
                  interpretation='Not evidence of generalization to real relics',
                  aggregation='mean probability per halo across projections/realizations/snapshots',
                  threshold_selection='maximum validation group-level F1; lowest threshold breaks ties',
                  metrics=metrics(rows, threshold), predictions=rows,
                  cnn_preprocessing=config.get('cnn_preprocessing'),
                  manifest_fingerprint=manifest['fingerprint'], fold=fold_index, experiment=experiment,
                  checkpoint_sha256=checksum(run / 'best.pt'))
    write_json(run / 'simulated_rr_validation.json', report, immutable=True)
    return run


def evaluate_final(config, run, *, device="cpu", output=None):
    """Evaluate one frozen, preselected checkpoint; never fit on the final data."""
    import torch
    from torch.utils.data import DataLoader
    from .training import ExperimentConfig, Trainer
    from .models import build_model
    from .dataset import ClusterDataset
    from .paths import resolve_path
    run = resolve_path(run)
    selection = read_json(run / 'simulated_rr_validation.json')
    if selection.get('cnn_preprocessing') != config.get('cnn_preprocessing'):
        raise ValueError('CNN preprocessing changed since training')
    if checksum(run / 'best.pt') != selection['checkpoint_sha256']:
        raise ValueError('Checkpoint changed since validation threshold selection')
    info, splits, manifest = load_manifest_dataset(config, selection['fold'], selection['experiment'])
    if manifest['fingerprint'] != selection['manifest_fingerprint']:
        raise ValueError('Final evaluation manifest differs from training')
    checkpoint = torch.load(run / 'best.pt', map_location='cpu', weights_only=True)
    from .devices import resolve_device
    device = str(resolve_device(device))
    options = {**checkpoint['config'], 'use_compile': False, 'use_scheduler': False, 'device': device}
    cfg = ExperimentConfig(**options)
    model = build_model(cfg, 2, input_shape=(1, cfg.size, cfg.size))
    model.load_state_dict(checkpoint['model_state_dict'])
    names = ('non_RR', 'RR')
    counts = [sum('RR' not in info[k]['labels'] for k in splits[0]), sum('RR' in info[k]['labels'] for k in splits[0])]
    trainer = Trainer(model, cfg, names, counts, device=device, steps_per_epoch=1, n_train=len(splits[0]))
    # Refuse changed test files, using hashes recorded before any training.
    for key in splits[2]:
        if checksum(info[key]['raw_path']) != info[key]['hash']:
            raise ValueError('Final real observation changed since split preparation')
    dataset = ClusterDataset(info, splits[2], names, size=cfg.size, task='rr_binary', candidate_policy='ignore',
                             processed_dir=cfg.processed_dir, augment=False)
    _, predictions = trainer.evaluate(DataLoader(dataset, batch_size=cfg.batch_size))
    rows = aggregate_predictions(predictions, info)
    report = dict(domain='held-out real LoTSS only', label_assumption=LABEL_ASSUMPTION,
                  threshold_source='frozen synthetic/real validation', checkpoint_sha256=selection['checkpoint_sha256'],
                  metrics=metrics(rows, selection['metrics']['threshold']), predictions=rows)
    write_json(output if output is not None else run / 'simulated_rr_final.json', report, immutable=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--fold', type=int)
    parser.add_argument('--experiment', choices=['A', 'B', 'C'], default='A')
    parser.add_argument('--evaluate-final', metavar='SELECTED_RUN')
    parser.add_argument("--device")
    parser.add_argument("--evaluation-output")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config.setdefault("training", {})["device"] = args.device
    if args.evaluate_final:
        print(evaluate_final(config, args.evaluate_final, device=args.device or "cpu", output=args.evaluation_output))
    elif args.fold is not None:
        print(train(config, args.fold, args.experiment))
    else:
        parser.error('--fold or --evaluate-final required')


if __name__ == '__main__':
    main()
