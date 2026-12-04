"""Generate immutable, fold-local Jy/beam FITS and an authoritative manifest."""
import argparse
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from .io import load_celestial_fits
from .rr_simulated import (VERSION, LABEL_ASSUMPTION, load_config, read_json, write_json,
                           digest, checksum, seed_for, audit_fold)
from .simulated_rr_physics import GRID_VERSION, load_projection, observe

EXPERIMENTS = {'A': {'threshold': [0.1, 0.5], 'amplitude': [1., 1.]},
               'B': {'threshold': [0.1, 0.5], 'amplitude': [1., 4.]},
               'C': {'threshold': None, 'amplitude': [1., 4.]}}


def draw(value, rng, *, threshold=False):
    if value is None and threshold:
        return None
    bounds = [value, value] if isinstance(value, (float, int)) else value
    if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] > bounds[1]:
        raise ValueError('Expected finite ordered sampling bounds')
    if threshold and not 0 <= bounds[0] <= bounds[1] <= 1:
        raise ValueError('Threshold outside [0,1]')
    if not threshold and bounds[0] <= 0:
        raise ValueError('Amplitude must be positive')
    return float(rng.uniform(*bounds))


def compatible_references(references):
    """Audit only the training pool using the same image HDU as observe()."""
    eligible, excluded = [], {}
    for key in sorted(references):
        _, header, _ = load_celestial_fits(references[key]['raw_path'])
        try:
            major, minor = float(header['BMAJ']), float(header['BMIN'])
            equivalent = float(np.sqrt(major * minor) * 3600) if major > 0 and minor > 0 else float('nan')
        except (KeyError, TypeError, ValueError):
            equivalent = float('nan')
        if np.isfinite(equivalent) and 4 <= equivalent <= 8:
            eligible.append(key)
        else:
            excluded[key] = {'equivalent_beam_arcsec': equivalent if np.isfinite(equivalent) else None}
    if not eligible:
        raise ValueError('No training reference has an equivalent beam within 4–8 arcsec')
    return eligible, excluded


def select_reference(references, eligible, seed):
    """Preserve historical valid draws; replace only previously impossible draws."""
    rng = np.random.default_rng(seed_for(seed, 'reference'))
    initial = sorted(references)[int(rng.integers(len(references)))]
    return initial if initial in eligible else eligible[int(rng.integers(len(eligible)))]


def generate(config, fold_index, experiment='A', *, split_bundle=None):
    if split_bundle is None:
        outer = read_json(Path(config['split_dir']) / 'outer_split.json')
        fold = read_json(Path(config['split_dir']) / f'fold_{fold_index}.json')
        audit_fold(outer, fold)
    else:
        from .train_visible_rr import audit_mixed
        outer, fold = split_bundle
        audit_mixed(outer, fold)
    from .paths import relocate_tree
    if relocate_tree(config['snapshots']) != relocate_tree(outer['snapshots']) or config['seed'] != outer['seed']:
        raise ValueError('Snapshot configuration/seed differs from saved splits')
    options = {**EXPERIMENTS[experiment], **config.get('generation', {}),
               **config.get('experiments', {}).get(experiment, {})}
    count = options.get('realizations', 5)
    if not isinstance(count, int) or count < 1:
        raise ValueError('Positive integer realization count required')
    visibility = config.get('projection_visibility', {})
    if set(visibility.values()) - {'visible', 'uncertain', 'absent'}:
        raise ValueError('Projection visibility must be visible, uncertain or absent')
    root = Path(config['output_dir']) / experiment / f'fold_{fold_index}'
    references = {key: outer['real_samples'][key] for key in fold['reference_pool']}
    # Verify only permitted reference pixels; no validation/test FITS are opened.
    for key, item in references.items():
        if checksum(item['raw_path']) != item['hash']:
            raise ValueError(f'Real reference changed after split: {key}')
    eligible, excluded = compatible_references(references)
    snapshots = {s['id']: s for s in config['snapshots']}
    for snapshot in snapshots.values():
        expected = {h['source_sha256'] for h in outer['halos'] if h['snapshot'] == snapshot['id']}
        if expected != {checksum(snapshot['path'])}:
            raise ValueError('HDF5 changed after split preparation')
    identity = dict(version=VERSION, options=options, outer=outer, fold=fold, visibility=visibility,
                    visible_only=config.get('visible_only', False), grid_version=GRID_VERSION,
                    preprocessing=dict(policy='full_field_area_average', size=config.get('training', {}).get('size', 128)))
    if config.get('cnn_preprocessing'):
        identity['cnn_preprocessing'] = config['cnn_preprocessing']
    if config.get('relic_masks'):
        identity['relic_masks'] = {k: dict(path=str(v), sha256=checksum(v)) for k,v in config['relic_masks'].items()}
    fingerprint = digest(identity)
    write_json(root / 'generation.json', dict(fingerprint=fingerprint, **identity), immutable=True)
    # Separate audit permits resuming historical partial generations: every
    # previously successful draw is unchanged, and invalid beams never produced FITS.
    write_json(root / 'reference_selection.json', dict(
        generation_fingerprint=fingerprint, policy='preserve_valid_draw_else_uniform_v1',
        equivalent_beam_arcsec=[4, 8], eligible=eligible, excluded=excluded), immutable=True)
    if excluded:
        print(f'Fold {fold_index}: {len(eligible)} compatible training references; '
              f'{len(excluded)} excluded from beam selection (outside 4–8 arcsec).', flush=True)
    rows = []
    calibrations = {}
    for halo in outer['halos']:
        snapshot = snapshots[halo['snapshot']]
        partition = ('test' if halo['group_id'] in fold.get('halo_test', []) else
                     'train' if halo['group_id'] in fold['halo_train'] else 'validation')
        for projection in 'xyz':
            annotation = visibility.get(f"{snapshot['id']}/{halo['halo_id']}/{projection}")
            if annotation in {'uncertain', 'absent'} or (config.get('visible_only', False) and annotation != 'visible'):
                continue
            for realization in range(count):
                sample_id = f"{snapshot['id']}_{halo['halo_id']}_{projection}_aug{realization:03d}"
                path = root / 'fits' / f'{sample_id}.fits'
                sidecar = path.with_suffix('.json')
                if path.exists() and sidecar.exists():
                    row = read_json(sidecar)
                    if row['fingerprint'] != fingerprint or row['output_sha256'] != checksum(path):
                        raise ValueError(f'Existing sample differs: {path}')
                    rows.append(row)
                    continue
                # Separate streams keep reference and noise identical across ablations.
                seed = seed_for(config['seed'], fold_index, sample_id)
                reference_id = select_reference(references, eligible, seed)
                reference_path = references[reference_id]['raw_path']
                reference, header, wcs = load_celestial_fits(reference_path)
                calibration = None
                if options.get('noise_model', 'historical') == 'empirical_psd':
                    from .empirical_radio_noise import training_calibration
                    if reference_id not in calibrations:
                        cal = training_calibration(reference, wcs, reference_id, references,
                            config['seed'], options.get('empirical_patch_side', 64))
                        caldir = root / 'noise_calibrations'
                        caldir.mkdir(parents=True, exist_ok=True)
                        token = cal['provenance']['fingerprint']
                        np.savez_compressed(caldir / (token+'.npz'), power=cal['power'])
                        write_json(caldir / (token+'.json'), __import__('json').loads(__import__('json').dumps(cal['provenance'])), immutable=True)
                        calibrations[reference_id] = cal
                    calibration = calibrations[reference_id]
                tau = draw(options['threshold'], np.random.default_rng(seed_for(seed, 'tau')), threshold=True)
                eta = draw(options['amplitude'], np.random.default_rng(seed_for(seed, 'eta')))
                noise_seed = seed_for(seed, 'noise')
                log_map, physical = load_projection(snapshot['path'], halo['halo_id'], projection,
                                                    options.get('expected_shape', [3, 500, 500]))
                relic_mask = None
                mask_path = config.get('relic_masks', {}).get(sample_id)
                if mask_path:
                    from .simulated_rr_physics import synthetic_grid
                    from .rr_signal_snr import load_mask
                    expected_wcs, expected_shape, _ = synthetic_grid(log_map.shape, physical['pxArea'],
                        snapshot['redshift'], wcs, reference.shape, options)
                    relic_mask = load_mask(mask_path, expected_wcs, expected_shape)
                image, metrics, stages = observe(log_map, physical, snapshot['redshift'], reference,
                                                 header, wcs, options, tau, eta, np.random.default_rng(noise_seed), calibration=calibration,
                                                 snr_seed=seed_for(seed, 'signal_snr'), relic_mask=relic_mask)
                from .simulated_rr_diagnostics import crop_audit
                metrics['preprocessing_audit'] = crop_audit(stages['signal'], config.get('training', {}).get('size', 128))
                if config.get('cnn_preprocessing'):
                    from .rr_experimental import reduce_study
                    policy = config['cnn_preprocessing'].get('fov', {'mode':'full_field'})
                    _, _, audit = reduce_study(stages['signal'], WCS(metrics['synthetic_wcs_header']),
                                              config.get('training', {}).get('size', 128), policy)
                    window = tuple(slice(*v) for v in audit['window'])
                    total = stages['signal'].sum()
                    audit['signal_retained'] = float(stages['signal'][window].sum()/total) if total > 0 else 1.
                    audit['policy'] = policy
                    metrics['study_fov_audit'] = audit
                    if audit['signal_retained'] < config.get('minimum_signal_retained', .99):
                        raise ValueError('CNN angular crop loses simulated signal beyond minimum_signal_retained')
                if not np.isfinite(image).all() or np.max(np.abs(image)) > np.finfo(np.float32).max:
                    raise ValueError('Synthetic image cannot be represented as finite FITS float32')
                out_header = fits.Header(metrics['synthetic_wcs_header'])
                out_header['SIMGRID'] = GRID_VERSION
                for key in ('BMAJ', 'BMIN', 'BPA'):
                    out_header[key] = header[key]
                out_header['BUNIT'] = 'Jy/beam'
                if 'signal_snr_calibration' in metrics:
                    snr = metrics['signal_snr_calibration']
                    for k, v in dict(SNRINIT=snr['initial_snr'], SNRTARG=snr['target_snr'],
                                     SNREXT=snr['achieved_snr'], SIGMULT=snr['amplification_factor'], SNRSTAT=snr['status']).items():
                        out_header[k] = v
                if calibration is not None:
                    out_header['NOISMOD'] = 'empirical_psd'
                    out_header['CALHASH'] = calibration['provenance']['fingerprint']
                    out_header['NOISEED'] = noise_seed
                for key, value in dict(SIMHALO=halo['halo_id'], SNAPSHOT=snapshot['id'], SIMAXIS=projection,
                                       SIMZ=snapshot['redshift'], ETA=eta, ALPHA=options.get('spectral_index', 1.2),
                                       NOISRMS=metrics['noise_rms'], CFGHASH=fingerprint).items():
                    out_header[key] = value
                out_header['NUREFM'] = options.get('reference_frequency_mhz', 1400.)
                out_header['NUOBSM'] = options.get('observed_frequency_mhz', 144.)
                if tau is not None:
                    out_header['SIMTHR'] = tau
                out_header.add_history('Assumed log10 erg/s/Hz/kpc2 at rest reference frequency; image-domain beam/noise.')
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix('.tmp')
                hdu = fits.PrimaryHDU(image.astype(np.float32), out_header)
                # Avoid wall-clock timestamps in checksum comments: byte-identical
                # regeneration must also hold across different seconds/days.
                hdu.add_checksum(when='clusterprep deterministic grid v2')
                hdu.writeto(temporary, overwrite=True)
                temporary.replace(path)
                row = dict(sample_id=sample_id, snapshot=snapshot['id'], halo_id=halo['halo_id'],
                           group_id=halo['group_id'], projection=projection, realization_id=realization,
                           split=partition, fold=fold_index, label=1, visibility=('weak_positive' if outer.get('simulation_selection') == 'random_weak_positive' else annotation or 'weak_positive'),
                           redshift=snapshot['redshift'], tau=tau, eta=eta,
                           spectral_index=options.get('spectral_index', 1.2),
                           reference_lotss_id=reference_id, reference_lotss_path=reference_path,
                           beam_major=header['BMAJ'], beam_minor=header['BMIN'], beam_pa=header['BPA'],
                           noise_seed=noise_seed, output_fits_path=str(path.resolve()),
                           fingerprint=fingerprint, output_sha256=checksum(path), source_sha256=halo['source_sha256'],
                           physical_metadata=physical, **metrics)
                write_json(sidecar, row)
                rows.append(row)
                if options.get('galleries', True) and realization == 0 and projection == 'x':
                    from .simulated_rr_diagnostics import gallery
                    if 'signal_snr_calibration' in metrics:
                        from .rr_signal_snr import gallery as snr_gallery
                        snr_gallery(stages['baseline_signal'], stages['signal'], stages['noise'],
                                    WCS(metrics['synthetic_wcs_header']), stages['measured_relic_region'],
                                    metrics['signal_snr_calibration'], root / 'galleries' / f'{sample_id}_snr.png',
                                    config.get('cnn_preprocessing', {}), config.get('training', {}).get('size',128))
                    gallery(stages, image, path, reference_path, root / 'galleries' / f'{sample_id}.png',
                            size=config.get('training', {}).get('size', 128), study=config.get('cnn_preprocessing'))
    expected_partitions = {'train', 'validation', 'test'} if fold.get('halo_test') else {'train', 'validation'}
    if not rows or {r['split'] for r in rows} != expected_partitions:
        raise ValueError('Visibility filtering left an empty simulated partition')
    manifest = dict(version=VERSION, fingerprint=fingerprint, label_assumption=config.get('label_assumption', 'Manually selected visible simulated projections are RR positives' if split_bundle is not None else LABEL_ASSUMPTION),
                    experiment=experiment, fold=fold_index, samples=rows)
    write_json(root / 'manifest.json', manifest, immutable=True)
    return root / 'manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--experiment', choices=EXPERIMENTS, default='A')
    args = parser.parse_args()
    print(generate(load_config(args.config), args.fold, args.experiment))


if __name__ == '__main__':
    main()
