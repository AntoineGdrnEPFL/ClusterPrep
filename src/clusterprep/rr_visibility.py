"""Resumable in-memory radio-relic visibility pilot (no synthetic FITS writer)."""
import argparse
import csv
import json
import platform
import re
from pathlib import Path

import h5py
import numpy as np
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, label

from .rr_simulated import checksum, digest, seed_for, read_json, write_json, load_config, audit_fold
from .simulated_rr_physics import load_projection, observe
from .empirical_radio_noise import training_calibration, generate_noise
from .rr_experimental import reduce_study, normalize_study
from .field_grid import resize_field
from .rr_signal_snr import relic_region, settings
from .io import load_celestial_fits

VERSION = 1
LABELS = ['Visible RR', 'Marginal RR', 'Not visible', 'Uncertain / review later']
COMPONENTS = ['extended_snr_score', 'extent_score', 'morphology_score', 'cnn_visibility_score']
STUDY = dict(fov={'mode': 'full_field'}, normalization={'mode': 'noise_referenced', 'lower_sigma': -1, 'upper_sigma': 10})


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or sorted(set().union(*(r.keys() for r in rows)))
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    temp.replace(path)


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def code_identity():
    names = ['rr_visibility.py', 'simulated_rr_physics.py', 'empirical_radio_noise.py',
             'rr_experimental.py', 'field_grid.py', 'radio_noise.py', 'rr_signal_snr.py', 'rr_simulated.py', 'io.py', 'preprocessing.py']
    import importlib.metadata
    return dict(files={name: checksum(Path(__file__).with_name(name)) for name in names},
                python=platform.python_version(), packages={name: importlib.metadata.version(name)
                for name in ['numpy', 'scipy', 'astropy', 'h5py', 'matplotlib', 'reproject']})



def compatible_code(root, saved, current):
    """Accept only an explicitly recorded, exact code-to-code maintenance migration.

    Generation fingerprints remain unchanged. Any later source/dependency change
    requires another explicit audit; this is not a general version bypass.
    """
    if saved == current:
        return True
    path = Path(root)/'provenance'/'maintenance_migration.json'
    if not path.exists():
        return False
    migration = read_json(path)
    return migration.get('generation_code') == saved and migration.get('maintenance_code') == current


def inventory(source, config, count, seed):
    """Round-robin across randomized snapshot records; invalid records replaced."""
    configured = {s['id']: s for s in config['snapshots']}
    paths = sorted(set(Path(source).rglob('*.hdf5')) | set(Path(source).rglob('*.h5')))
    pools, discovered, exclusions = {}, [], []
    for path in paths:
        match = re.search(r'S\d+', path.stem)
        if not match:
            exclusions.append(dict(path=str(path), reason='No snapshot identifier in filename'))
            continue
        snap = match.group()
        if snap in pools:
            raise ValueError(f'Duplicate snapshot {snap}: disambiguate source files')
        source_hash = checksum(path)
        with h5py.File(path, 'r') as f:
            names = sorted(k for k in f if k.startswith('Halo'))
        order = np.random.default_rng(seed_for(seed, snap, 'inventory')).permutation(names)
        pools[snap] = iter(order)
        discovered.append(dict(snapshot=snap, path=str(path.resolve()), source_sha256=source_hash,
                               redshift=configured.get(snap, {}).get('redshift'), simulation_redshift=config.get('simulation_redshifts', {}).get(snap, configured.get(snap, {}).get('redshift')), available_halos=len(names)))
    selected = []
    while len(selected) < count and pools:
        for snap in list(pools):
            source_info = next(d for d in discovered if d['snapshot'] == snap)
            for halo in pools[snap]:
                try:
                    for axis in 'xyz':
                        load_projection(source_info['path'], str(halo), axis)
                except (ValueError, KeyError, OSError) as exc:
                    exclusions.append(dict(snapshot=snap, halo_id=str(halo), reason=str(exc)))
                    continue
                # No assertion that equal numerical IDs represent the same physical halo.
                known = config.get('halo_groups', {}).get(f'{snap}/{halo}')
                selected.append(dict(**source_info, halo_id=str(halo), group_id=known or f'{snap}/{halo}',
                    cross_snapshot_identity='known' if known else 'unknown',
                    conservative_split_group=known or str(halo)))
                break
            else:
                del pools[snap]
            if len(selected) == count:
                break
    return selected, discovered, exclusions


def score(signal, noise, tensor, wcs, calibration, metrics, seed, options):
    """Fixed physical-scale region; independent empirical covariance; fixed saturation maps."""
    scales = options.get('scales_arcsec', [30., 60., 120.])
    draws = options.get('noise_realizations', 4)
    if draws < 4:
        raise ValueError('At least four independent noise draws required')
    pixel = metrics['pixel_scale']
    ppb = metrics['pixels_per_beam']
    beam = metrics['beam_arcsec']
    try:
        region, kind = relic_region(signal, ppb, beam, pixel, settings({}))
    except ValueError as exc:
        return dict(**{k: 0. for k in COMPONENTS}, visibility_score=0., extended_snr=0.,
                    region_beams=0., elongation=1., uncertain=True, uncertainty_reason=str(exc), regions=[])
    sigmas = np.asarray(scales) / (np.sqrt(8*np.log(2))*pixel)
    weights = [gaussian_filter(np.ones(signal.shape), s, mode='constant', truncate=3) for s in sigmas]
    filtered = [gaussian_filter(signal, s, mode='constant', truncate=3)/w for s, w in zip(sigmas, weights)]
    components, n = label(region)
    regions = [components == i for i in range(1, n+1)]
    powers = np.zeros((draws, len(scales), n))
    small_powers = []
    seeds = [seed_for(seed, 'score_noise', i) for i in range(draws)]
    for j, draw_seed in enumerate(seeds):
        independent = generate_noise(signal.shape, wcs, calibration, np.random.default_rng(draw_seed))
        for k, (sigma, weight) in enumerate(zip(sigmas, weights)):
            f = gaussian_filter(independent, sigma, mode='constant', truncate=3)/weight
            powers[j, k] = [np.mean(f[r]**2) for r in regions]
        small = resize_field(independent, (128, 128))
        small_powers.append(np.mean(small**2))
    rms = np.sqrt(powers.mean(axis=0))
    rows = []
    for i, mask in enumerate(regions):
        yy, xx = np.where(mask)
        eigen = np.linalg.eigvalsh(np.cov(np.stack([xx, yy])))
        elongation = float(np.sqrt(eigen[-1]/max(eigen[0], 1/12)))
        snrs = [float(np.median(f[mask])/rms[k, i]) for k, f in enumerate(filtered)]
        rows.append(dict(area_beams=float(mask.sum()/ppb), elongation=elongation,
                         extended_snr=min(snrs), scale_snr=snrs, filtered_noise_rms=rms[:, i].tolist()))
    best = int(np.argmax([r['extended_snr']*(1-np.exp(-r['area_beams']/20)) for r in rows]))
    chosen = rows[best]
    small_region = resize_field(regions[best].astype(float), (128, 128)) >= .25
    small_signal = resize_field(signal, (128, 128))
    small_noise = resize_field(noise, (128, 128)).astype('float32')
    baseline = normalize_study(small_noise, STUDY['normalization'])
    cnn_snr = float(np.median(small_signal[small_region])/np.sqrt(np.mean(small_powers))) if small_region.any() else 0.
    contrast = float(np.median(np.maximum(tensor-baseline, 0)[small_region])) if small_region.any() else 0.
    snr = max(0., chosen['extended_snr'])
    values = [1-np.exp(-snr/5), 1-np.exp(-chosen['area_beams']/20),
              np.clip((chosen['elongation']-1)/3, 0, 1),
              (1-np.exp(-max(0., cnn_snr)/3)) * (1-np.exp(-contrast/.15)) * min(1., small_region.sum()/8)]
    weights = np.asarray(options.get('weights', [.4, .2, .1, .3]), dtype=float)
    if weights.shape != (4,) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError('Four finite nonnegative scoring weights with positive sum required')
    # Detection/extent gate prevents shape alone from elevating faint compact objects.
    combined = float(np.dot(values, weights/weights.sum())*np.sqrt(values[0]*values[1]))
    uncertain = snr < 3 or chosen['area_beams'] < 8 or small_region.sum() < 8
    return dict(zip(COMPONENTS, map(float, values)), visibility_score=combined, extended_snr=snr,
                region_beams=chosen['area_beams'], elongation=chosen['elongation'], regions=rows,
                region_kind=kind, best_region=best, cnn_region_pixels=int(small_region.sum()),
                cnn_snr=cnn_snr, cnn_contrast=contrast, scoring_noise_seeds=seeds,
                uncertain=bool(uncertain), uncertainty_reason='Weak or insufficiently resolved morphology' if uncertain else
                'Automatic morphology remains provisional; human review required')


def mixed_order(rows, seed=42):
    ordered = sorted(rows, key=lambda r: (-float(r['visibility_score']), r['sample_id']))
    chunks = [list(x) for x in np.array_split(np.arange(len(ordered)), 4)]
    rng = np.random.default_rng(seed)
    for chunk in chunks:
        rng.shuffle(chunk)
    return [ordered[chunks[q][i]] for i in range(max(map(len, chunks), default=0))
            for q in range(4) if i < len(chunks[q])]


def export(root, include_marginal=False):
    root = Path(root)
    scores = read_csv(root/'scores.csv')
    annotations = {r['sample_id']: r for r in read_csv(root/'annotations.csv')}
    rows = [{**r, **annotations.get(r['sample_id'], {})} for r in scores]
    accepted = {'Visible RR', 'Marginal RR'} if include_marginal else {'Visible RR'}
    fields = sorted(set().union(*(r.keys() for r in rows), {'annotation', 'comment'}))
    write_csv(root/('selected_with_marginal.csv' if include_marginal else 'selected_projections.csv'),
              [r for r in rows if r.get('annotation') in accepted], fields)
    write_csv(root/'annotated_candidates.csv', [r for r in rows if r.get('annotation')], fields)
    write_csv(root/'unannotated_candidates.csv', [r for r in rows if not r.get('annotation')], fields)
    return rows


def annotate(root, sample_id, decision, comment=''):
    if decision not in LABELS:
        raise ValueError('Unknown annotation')
    root = Path(root)
    if sample_id not in {r['sample_id'] for r in read_csv(root/'scores.csv')}:
        raise ValueError('Unknown candidate')
    import datetime
    rows = {r['sample_id']: r for r in read_csv(root/'annotations.csv')}
    rows[sample_id] = dict(sample_id=sample_id, annotation=decision, comment=comment,
                           updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    write_csv(root/'annotations.csv', list(rows.values()))
    export(root)


def diagnostics(root, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root); out = root/'diagnostics'; out.mkdir(exist_ok=True)
    fig, ax = plt.subplots()
    ax.hist([r['visibility_score'] for r in rows], bins=20)
    ax.set(xlabel='Heuristic visibility score (not probability)', ylabel='Projections')
    fig.savefig(out/'score_distributions.png'); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, key in zip(axes.flat, COMPONENTS):
        ax.scatter([r[key] for r in rows], [r['visibility_score'] for r in rows], s=10)
        ax.set(xlabel=key, ylabel='visibility_score')
    fig.tight_layout(); fig.savefig(out/'score_components.png'); plt.close(fig)
    ordered = sorted(rows, key=lambda r: r['visibility_score'])
    chosen = [ordered[i] for i in np.unique(np.linspace(0, len(rows)-1, min(6, len(rows))).astype(int))]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(8, 4*len(chosen)), squeeze=False)
    for pair, row in zip(axes, chosen):
        for ax, kind in zip(pair, ['original', 'pre_cnn']):
            ax.imshow(plt.imread(root/row[f'{kind}_preview']))
            ax.set_title(f"{row['sample_id']} | {kind} | {row['visibility_score']:.3f}"); ax.axis('off')
    fig.tight_layout(); fig.savefig(out/'visibility_gallery.png', dpi=100); plt.close(fig)


def run(config_path, source, output, count=100, seed=42, fold_index=0, limit=None):
    config = load_config(config_path)
    root = Path(output).resolve(); root.mkdir(parents=True, exist_ok=True)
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
                    code=code_identity(), outer_sha256=digest(outer), fold_sha256=digest(fold))
    if (root/'config.json').exists():
        previous = read_json(root/'config.json')
        if compatible_code(root, previous['code'], identity['code']):
            identity['code'] = previous['code']
    fingerprint = digest(identity)
    write_json(root/'config.json', dict(fingerprint=fingerprint, **identity), immutable=True)
    if (root/'inventory.json').exists():
        saved = read_json(root/'inventory.json')
        selected, discovered, exclusions = (saved[k] for k in ['selected', 'discovered', 'exclusions'])
        current = sorted(str(p.resolve()) for p in set(Path(source).rglob('*.hdf5')) | set(Path(source).rglob('*.h5')))
        if current != sorted(d['path'] for d in discovered):
            raise ValueError('Discovered HDF5 files changed')
        for d in discovered:
            if checksum(d['path']) != d['source_sha256']:
                raise ValueError('HDF5 fingerprint changed')
    else:
        selected, discovered, exclusions = inventory(source, config, count, seed)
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
    processed = 0
    for halo in selected:
        for axis in 'xyz':
            sid = f"{halo['snapshot']}_{halo['halo_id']}_{axis}"
            record = root/'records'/f'{sid}.json'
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
                write_csv(root/'scores.csv', rows)
                print(f'{sid}: score={scores["visibility_score"]:.4f} extended SNR={scores["extended_snr"]:.3g}', flush=True)
            except (ValueError, KeyError, OSError, FloatingPointError) as exc:
                failures.append(dict(sample_id=sid, status='failed', reason=str(exc)))
    write_csv(root/'scores.csv', rows, None if rows else ['sample_id', 'visibility_score'])
    write_csv(root/'failures.csv', failures, ['sample_id', 'status', 'reason'])
    if rows:
        export(root); diagnostics(root, rows)
        write_csv(root/'review_queue.csv', [{'sample_id': r['sample_id']} for r in mixed_order(rows, seed)])
    summary = dict(snapshots=discovered, sampled_halos=len(selected),
                   halos_per_snapshot={s['snapshot']: sum(h['snapshot'] == s['snapshot'] for h in selected) for s in discovered},
                   processed=len(rows), failed_or_blocked=len(failures), excluded_halos=len(exclusions),
                   missing_redshifts=[s['snapshot'] for s in discovered if s['redshift'] is None],
                   complete=len(rows) == 3*count, manual_metrics='Run --evaluate for current annotations',
                   score_quantiles=dict(zip(['min', 'q25', 'median', 'q75', 'max'], np.quantile([r['visibility_score'] for r in rows], [0,.25,.5,.75,1]).tolist())) if rows else {})
    write_json(root/'summary.json', summary)
    return summary


def evaluate(root):
    """Conditional-on-reviewed ranking diagnostics; never treat unreviewed as negatives."""
    root = Path(root); rows = export(root)
    reviewed = [r for r in rows if r.get('annotation') in LABELS]
    if not reviewed:
        raise ValueError('Manual annotations required before evaluation')
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    frame = pd.DataFrame(reviewed)
    for k in COMPONENTS+['visibility_score']:
        frame[k] = frame[k].astype(float)
    frame['visible'] = frame.annotation.eq('Visible RR').astype(int)
    ranked = frame.sort_values('visibility_score', ascending=False)
    visible_count = int(frame.visible.sum())
    report = dict(reviewed=len(frame), available=len(rows), caveat='Conditional on reviewed subset; review selection can bias precision and recall. Uncertain/marginal are not astrophysical negatives.',
        distributions=frame.groupby('annotation').visibility_score.describe().to_dict(),
        precision_at_k={str(k): float(ranked.head(k).visible.mean()) for k in [10,25,50,100] if k <= len(frame)},
        recall_at_threshold={str(t): float(frame.loc[frame.visibility_score >= t, 'visible'].sum()/visible_count) if visible_count else None for t in np.linspace(0,1,11)},
        correlations={k: (None if frame[k].nunique()<2 or frame.visible.nunique()<2 else float(frame[k].corr(frame.visible, method='spearman'))) for k in COMPONENTS},
        snapshot_scores=frame.groupby('snapshot').visibility_score.mean().to_dict(),
        projection_scores=frame.groupby('projection').visibility_score.mean().to_dict(),
        low_score_visible=frame[frame.visible.eq(1)].sort_values('visibility_score').sample_id.head(10).tolist(),
        high_score_not_visible=ranked[ranked.annotation.eq('Not visible')].sample_id.head(10).tolist())
    # Sample standard deviation is undefined for singleton annotation categories.
    def finite_json(value):
        if isinstance(value, dict):
            return {k: finite_json(v) for k, v in value.items()}
        if isinstance(value, list):
            return [finite_json(v) for v in value]
        return None if isinstance(value, float) and not np.isfinite(value) else value
    report = finite_json(report)
    write_json(root/'evaluation.json', report)
    fig, ax = plt.subplots()
    for name, group in frame.groupby('annotation'):
        ax.hist(group.visibility_score, bins=np.linspace(0,1,21), alpha=.5, label=name)
    ax.legend(); ax.set(xlabel='Visibility score', ylabel='Reviewed projections')
    fig.savefig(root/'diagnostics'/'manual_score_distributions.png'); plt.close(fig)
    examples = report['low_score_visible'] + report['high_score_not_visible']
    lines = ['# Manual visibility evaluation', report['caveat'], f'Reviewed: {len(frame)} / {len(rows)}',
             'Full statistics: [evaluation.json](evaluation.json)', '## Representative ranking disagreements']
    for sid in examples:
        lines += [f'### {sid}', f'![CNN input](previews/{sid}_pre_cnn.png)']
    (root/'evaluation.md').write_text('\n\n'.join(lines)+'\n')
    return report


def regenerate(root, sample_id):
    """Return the original and exact float32 CNN tensor after checking all dependencies."""
    root = Path(root)
    saved = read_json(root/'config.json')
    if digest({k: v for k, v in saved.items() if k != 'fingerprint'}) != saved['fingerprint']:
        raise ValueError('Saved configuration fingerprint changed')
    if not compatible_code(root, saved['code'], code_identity()):
        raise ValueError('Code or dependency fingerprint changed')
    row = read_json(root/'records'/f'{sample_id}.json')
    if row['fingerprint'] != saved['fingerprint']:
        raise ValueError('Candidate configuration fingerprint mismatch')
    for path, expected in [(row['path'], row['source_sha256']),
                            (row['reference_lotss_path'], row['reference_sha256']),
                            (row['calibration_path'], row['calibration_sha256'])]:
        if checksum(path) != expected:
            raise ValueError(f'External source/calibration fingerprint changed: {path}')
    provenance = read_json(Path(row['calibration_path']).with_suffix('.json'))
    if provenance != row['noise_calibration']:
        raise ValueError('Calibration provenance changed')
    with np.load(row['calibration_path']) as archive:
        calibration = dict(power=archive['power'], provenance=provenance)
    original, physical = load_projection(row['path'], row['halo_id'], row['projection'])
    reference, header, wcs = load_celestial_fits(row['reference_lotss_path'])
    observation, metrics, _ = observe(original, physical, row['redshift'], reference, header, wcs,
        saved['options'], row['tau'], row['eta'], np.random.default_rng(row['noise_seed']), calibration=calibration)
    reduced, _, _ = reduce_study(observation.astype('float32'), WCS(metrics['synthetic_wcs_header']),
                                 128, saved['preprocessing']['fov'])
    tensor = normalize_study(reduced, saved['preprocessing']['normalization'])
    if __import__('hashlib').sha256(tensor.tobytes()).hexdigest() != row['tensor_sha256']:
        raise ValueError('Regenerated tensor differs')
    return original, tensor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config'); p.add_argument('--source'); p.add_argument('--output', required=True)
    p.add_argument('--count', type=int, default=100); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fold', type=int, default=0); p.add_argument('--limit', type=int)
    p.add_argument('--evaluate', action='store_true'); p.add_argument('--include-marginal', action='store_true')
    args = p.parse_args()
    if args.evaluate:
        print(json.dumps(evaluate(args.output), indent=2)); return
    if args.include_marginal:
        export(args.output, True); return
    if not args.config or not args.source:
        p.error('--config and --source required for generation')
    print(json.dumps(run(args.config, args.source, args.output, args.count, args.seed, args.fold, args.limit), indent=2))


if __name__ == '__main__':
    main()
