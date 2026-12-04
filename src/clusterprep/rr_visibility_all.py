"""Review every snapshot-local halo/projection, preserving existing manual labels.

The observation recipe intentionally matches rr_visibility.run. Kept separate so
historical pilot fingerprints remain valid; this module has its own fingerprint.
"""
from .paths import project_root

import argparse
import fcntl
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from astropy.wcs import WCS
from .rr_visibility import (VERSION, LABELS, STUDY, read_csv, write_csv, code_identity,
    compatible_code, export, mixed_order, score)
from .rr_simulated import checksum, digest, seed_for, read_json, write_json, load_config, audit_fold
from .simulated_rr_physics import load_projection, observe
from .empirical_radio_noise import training_calibration
from .rr_experimental import reduce_study, normalize_study
from .io import load_celestial_fits

ANNOTATION_FIELDS = ['sample_id', 'annotation', 'comment', 'updated_at']


def merge_annotations(paths):
    result = {}
    def timestamp(row):
        value = row.get('updated_at', '')
        return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(timezone.utc) if value else datetime.min.replace(tzinfo=timezone.utc)
    for path in paths:
        for row in read_csv(path):
            if not row.get('annotation'):
                continue
            if row['annotation'] not in LABELS or not re.fullmatch(r'S\d+_Halo[^_]+_[xyz]', row['sample_id']):
                raise ValueError(f'Invalid annotation in {path}: {row}')
            row = {key: row.get(key, '') for key in ANNOTATION_FIELDS}
            old = result.get(row['sample_id'])
            if old and timestamp(old) == timestamp(row) and any(old[k] != row[k] for k in ['annotation', 'comment']):
                raise ValueError(f'Conflicting annotations at same timestamp: {row["sample_id"]}')
            if old is None or timestamp(row) > timestamp(old):
                result[row['sample_id']] = row
    return result


def import_review(directory, root):
    directory, root = Path(directory), Path(root)
    if not directory.is_dir():
        raise ValueError(f'Annotation directory missing: {directory}')
    paths = sorted(directory.glob('annotations*.csv'))
    if not paths:
        raise ValueError(f'No annotations*.csv in {directory}')
    if (root/'annotations.csv').exists():
        paths.append(root/'annotations.csv')
    decisions = merge_annotations(paths)
    imported = {}
    for path in sorted(directory.glob('annotated_candidates*.csv')):
        for exported in read_csv(path):
            sid = exported['sample_id']
            if sid not in decisions or not exported.get('calibration_path'):
                continue
            generation_root = Path(exported['calibration_path']).parent.parent
            record = generation_root/'records'/f'{sid}.json'
            if not record.exists():
                continue
            row = read_json(record)
            for kind in ['original', 'pre_cnn']:
                preview = generation_root/row[f'{kind}_preview']
                if not preview.exists() or checksum(preview) != row[f'{kind}_sha256']:
                    break
                row[f'{kind}_preview'] = str(preview.resolve())
            else:
                row['generation_root'] = str(generation_root.resolve())
                imported[sid] = row
    return decisions, imported


def discover(source, config):
    selected, discovered = [], []
    configured = {s['id']: s for s in config['snapshots']}
    paths = sorted(set(Path(source).rglob('*.hdf5')) | set(Path(source).rglob('*.h5')))
    if not paths:
        raise ValueError(f'No HDF5 files in {source}')
    for path in paths:
        match = re.search(r'S\d+', path.stem)
        if not match or match.group() not in configured:
            raise ValueError(f'Configure an observation redshift for {path}')
        snap = match.group()
        if any(d['snapshot'] == snap for d in discovered):
            raise ValueError(f'Duplicate snapshot: {snap}')
        with h5py.File(path, 'r') as handle:
            names = sorted(k for k in handle if k.startswith('Halo') and isinstance(handle[k], h5py.Group))
        info = dict(snapshot=snap, path=str(path.resolve()), source_sha256=checksum(path),
            redshift=configured[snap]['redshift'], simulation_redshift=config.get('simulation_redshifts', {}).get(snap, configured[snap]['redshift']), available_halos=len(names))
        discovered.append(info)
        for halo in names:
            known = config.get('halo_groups', {}).get(f'{snap}/{halo}')
            selected.append(dict(**info, halo_id=halo, group_id=known or f'{snap}/{halo}',
                cross_snapshot_identity='known' if known else 'unknown', conservative_split_group=known or halo))
    return selected, discovered, []


def run(config_path, source, output, annotations, seed=42, fold_index=0, limit=None):
    config = load_config(config_path)
    root = Path(output).resolve(); root.mkdir(parents=True, exist_ok=True)
    decisions, imported = import_review(annotations, root)
    current_selected, current_discovered, current_exclusions = discover(source, config)
    count = len(current_selected)
    pilot = config.get('visibility_pilot', {})
    options = {**config.get('generation', {}), 'noise_model': 'empirical_psd'}
    options.pop('signal_snr', None)
    tau, eta = pilot.get('tau', .3), pilot.get('eta', 1.)
    if config.get('cnn_preprocessing', STUDY) != STUDY:
        raise ValueError('Pilot requires shared full-field 128 noise-referenced study preprocessing')
    outer = read_json(Path(config['split_dir'])/'outer_split.json')
    fold = read_json(Path(config['split_dir'])/f'fold_{fold_index}.json')
    audit_fold(outer, fold)
    identity = dict(version=VERSION, config=config, source=str(Path(source).resolve()), count=count, seed=seed,
                    fold=fold_index, options=options, tau=tau, eta=eta, preprocessing=STUDY,
                    code=code_identity(), orchestrator_sha256=checksum(__file__), outer_sha256=digest(outer), fold_sha256=digest(fold))
    if (root/'config.json').exists():
        previous = read_json(root/'config.json')
        if compatible_code(root, previous['code'], identity['code']):
            identity['code'] = previous['code']
    fingerprint = digest(identity)
    write_json(root/'config.json', dict(fingerprint=fingerprint, **identity), immutable=True)
    if (root/'inventory.json').exists():
        saved = read_json(root/'inventory.json')
        selected, discovered, exclusions = (saved[k] for k in ['selected', 'discovered', 'exclusions'])
        if discovered != current_discovered or selected != current_selected:
            raise ValueError('HDF5 inventory or content changed; use a new output directory')
    else:
        selected, discovered, exclusions = current_selected, current_discovered, current_exclusions
        write_json(root/'inventory.json', dict(selected=selected, discovered=discovered, exclusions=exclusions))
    write_csv(root/'inventory.csv', selected)
    write_csv(root/'exclusions.csv', exclusions, ['snapshot', 'halo_id', 'path', 'reason'])
    references = {k: outer['real_samples'][k] for k in fold['reference_pool']}
    # Deterministic single authorized ~6 arcsec reference keeps pilot comparisons controlled.
    ref_errors = []; ref = None
    for refid in sorted(references):
        info = references[refid]
        try:
            if checksum(info['raw_path']) != info['hash']:
                raise ValueError('Reference checksum mismatch')
            reference, header, wcs = load_celestial_fits(info['raw_path'])
            beam = float(np.sqrt(header['BMAJ']*header['BMIN'])*3600)
            if not 4 <= beam <= 8:
                raise ValueError('Reference beam is outside 4–8 arcsec')
            cal = training_calibration(reference, wcs, refid, references, seed, options.get('empirical_patch_side', 64))
            ref = (refid, info, reference, header, wcs, beam, cal)
            break
        except (ValueError, OSError, KeyError) as exc:
            ref_errors.append(dict(reference=refid, reason=str(exc)))
    write_json(root/'reference_audit.json', dict(rejected=ref_errors, allowed_ids=sorted(references)))
    if ref is None:
        raise ValueError('No usable authorized empirical LoTSS reference; see reference_audit.json')
    refid, info, reference, header, wcs, beam, cal = ref
    # Small PSD calibration is a reusable calibration, not a simulated image.
    caldir = root/'calibrations'; caldir.mkdir(exist_ok=True)
    calpath = caldir/(cal['provenance']['fingerprint']+'.npz')
    if calpath.exists():
        with np.load(calpath) as saved:
            if not np.array_equal(saved['power'], cal['power']):
                raise ValueError('Calibration data changed')
    else:
        np.savez_compressed(calpath, power=cal['power'])
    # JSON converts tile coordinate tuples to lists; compare canonical values.
    write_json(calpath.with_suffix('.json'), json.loads(json.dumps(cal['provenance'])), immutable=True)
    calhash = checksum(calpath)
    for directory in ['previews', 'records']:
        (root/directory).mkdir(exist_ok=True)
    if not (root/'annotations.csv').exists():
        write_csv(root/'annotations.csv', [], ['sample_id', 'annotation', 'comment', 'updated_at'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows, failures = [], []
    write_csv(root/'annotations.csv', list(decisions.values()), ANNOTATION_FIELDS)
    processed = 0
    for halo in selected:
        for axis in 'xyz':
            sid = f"{halo['snapshot']}_{halo['halo_id']}_{axis}"
            record = root/'records'/f'{sid}.json'
            if sid in decisions:
                row = imported.get(sid)
                if row is None and record.exists():
                    row = read_json(record)
                if row is not None:
                    if row['source_sha256'] != halo['source_sha256']:
                        raise ValueError(f'Annotated HDF5 source changed: {sid}')
                    rows.append(row)
                else:
                    failures.append(dict(sample_id=sid, status='annotated_without_preview', reason='Annotation preserved; no reusable record found; never recomputed'))
                continue
            if record.exists():
                row = read_json(record)
                if row['fingerprint'] != fingerprint or row['calibration_sha256'] != calhash:
                    raise ValueError(f'Regeneration fingerprint differs: {sid}')
                if all((root/row[f'{k}_preview']).exists() and checksum(root/row[f'{k}_preview']) == row[f'{k}_sha256'] for k in ['original', 'pre_cnn']):
                    rows.append(row); continue
            if halo['redshift'] is None or halo['redshift'] <= 0:
                failures.append(dict(sample_id=sid, status='blocked', reason='Missing explicit positive snapshot redshift / observation distance'))
                continue
            if limit is not None and processed >= limit:
                failures.append(dict(sample_id=sid, status='deferred', reason='Smoke-test limit'))
                continue
            try:
                logmap, physical = load_projection(halo['path'], halo['halo_id'], axis)
                noise_seed = seed_for(seed, sid, 'observation_noise')
                image, metrics, stages = observe(logmap, physical, halo['redshift'], reference, header, wcs,
                    options, tau, eta, np.random.default_rng(noise_seed), calibration=cal)
                output_wcs = WCS(metrics['synthetic_wcs_header'])
                if not np.isfinite(image).all() or np.max(np.abs(image)) > np.finfo(np.float32).max:
                    raise ValueError('Observation cannot be represented as finite float32')
                # Match FITS float32 boundary used by ClusterDataset without writing FITS.
                small, _, reduction = reduce_study(image.astype('float32'), output_wcs, 128, STUDY['fov'])
                tensor = normalize_study(small, STUDY['normalization'])
                if tensor.shape != (128, 128) or not np.isfinite(tensor).all():
                    raise ValueError('CNN tensor must be finite 128 x 128')
                metrics['beam_arcsec'] = beam
                scores = score(stages['signal'], stages['noise'], tensor, output_wcs, cal, metrics,
                               seed_for(seed, sid, 'scoring'), pilot)
                original = f'previews/{sid}_original.png'; cnn = f'previews/{sid}_pre_cnn.png'
                # Shared absolute log-intensity convention; never normalize each original independently.
                plt.imsave(root/original, logmap, origin='lower', cmap='inferno', vmin=pilot.get('original_vmin', 20), vmax=pilot.get('original_vmax', 32))
                plt.imsave(root/cnn, tensor, origin='lower', cmap='inferno', vmin=0, vmax=1)
                row = dict(**halo, sample_id=sid, projection=axis, realization_id=0, tau=tau, eta=eta,
                    spectral_index=options.get('spectral_index', 1.2), reference_lotss_id=refid,
                    reference_lotss_path=info['raw_path'], reference_sha256=info['hash'],
                    calibration_path=str(calpath), calibration_sha256=calhash,
                    noise_seed=noise_seed, fingerprint=fingerprint, physical_metadata=physical,
                    beam_major=header['BMAJ'], beam_minor=header['BMIN'], beam_pa=header.get('BPA', 0),
                    preprocessing=STUDY, reduction=reduction, tensor_sha256=__import__('hashlib').sha256(tensor.tobytes()).hexdigest(),
                    original_preview=original, pre_cnn_preview=cnn, original_sha256=checksum(root/original), pre_cnn_sha256=checksum(root/cnn),
                    **metrics, **scores)
                write_json(record, row)
                rows.append(row); processed += 1
                if processed % 25 == 0:
                    write_csv(root/'scores.csv', rows)
                print(f'{sid}: score={scores["visibility_score"]:.4f} extended SNR={scores["extended_snr"]:.3g}', flush=True)
            except (ValueError, KeyError, OSError, FloatingPointError) as exc:
                failures.append(dict(sample_id=sid, status='failed', reason=str(exc)))
    write_csv(root/'scores.csv', rows, None if rows else ['sample_id', 'visibility_score'])
    write_csv(root/'failures.csv', failures, ['sample_id', 'status', 'reason'])
    if rows:
        export(root)
        write_csv(root/'review_queue.csv', [{'sample_id': r['sample_id']} for r in mixed_order(rows, seed)])
    summary = dict(snapshots=discovered, sampled_halos=len(selected),
                   halos_per_snapshot={s['snapshot']: sum(h['snapshot'] == s['snapshot'] for h in selected) for s in discovered},
                   processed=len(rows), failed_or_blocked=len(failures), excluded_halos=len(exclusions),
                   missing_redshifts=[s['snapshot'] for s in discovered if s['redshift'] is None],
                   complete=len(rows) == 3*count, imported_annotations=len(decisions), generated_this_run=processed, manual_metrics='Run --evaluate for current annotations',
                   score_quantiles=dict(zip(['min', 'q25', 'median', 'q75', 'max'], np.quantile([r['visibility_score'] for r in rows], [0,.25,.5,.75,1]).tolist())) if rows else {})
    write_json(root/'summary.json', summary)
    return summary


def main():
    project = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=project/'clusterprep/configs/simulated_rr/visibility.json')
    parser.add_argument('--source', type=Path, default=project/'simulated_RR')
    parser.add_argument('--annotations', type=Path, default=project/'candidate_RR_simulated')
    parser.add_argument('--output', type=Path, default=project/'results/rr_visibility_all')
    parser.add_argument('--port', type=int, default=8505)
    parser.add_argument('--limit', type=int, help='Maximum new successful projections for a smoke test')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--serve-only', action='store_true')
    parser.add_argument('--no-serve', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 0:
        parser.error('--limit must be nonnegative')
    if args.dry_run:
        selected, _, _ = discover(args.source, load_config(args.config))
        decisions, imported = import_review(args.annotations, args.output)
        ids = {f"{h['snapshot']}_{h['halo_id']}_{a}" for h in selected for a in 'xyz'}
        print(json.dumps(dict(halos=len(selected), projections=len(ids), annotated=len(ids & decisions.keys()),
            annotated_with_previews=len(ids & imported.keys()), unannotated=len(ids-decisions.keys())), indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    # Lock also covers serving: two independent reviewers must not overwrite CSVs.
    with (args.output/'.review.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'Another review process is using {args.output}')
        if not args.serve_only:
            print(json.dumps(run(args.config, args.source, args.output, args.annotations, limit=args.limit), indent=2), flush=True)
        if not args.no_serve:
            if not (args.output/'scores.csv').exists():
                parser.error('No scores.csv; run generation first')
            print(f'Annotation interface: http://localhost:{args.port}', flush=True)
            subprocess.run([sys.executable, '-m', 'streamlit', 'run', str(Path(__file__).with_name('rr_visibility_app.py')),
                '--server.headless=true', '--server.address=127.0.0.1', f'--server.port={args.port}',
                '--', '--output', str(args.output.resolve())], check=True)


if __name__ == '__main__':
    main()
