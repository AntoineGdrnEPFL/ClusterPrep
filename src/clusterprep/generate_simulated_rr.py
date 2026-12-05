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


# Execution controls never enter scientific identity or FITS metadata.
EXECUTION_KEYS = {'num_workers', 'worker_cache_mb', 'progress_every'}
_CONTEXT = None
_CACHE = None
_HANDLES = None
_LIMITER = None


class _ByteCache:
    """Worker-local LRU with entries stored as key -> (value, accounted bytes)."""
    def __init__(self, limit):
        from collections import OrderedDict
        self.items = OrderedDict()
        self.limit, self.bytes, self.hits, self.misses = limit, 0, 0, 0
        self.evictions = 0

    def get(self, key):
        if key not in self.items:
            self.misses += 1
            return None
        self.hits += 1
        value, size = self.items.pop(key)
        self.items[key] = value, size
        return value

    def put(self, key, value):
        def size(v):
            if isinstance(v, np.ndarray): return v.nbytes
            if isinstance(v, dict): return sum(size(x) for x in v.values())
            if isinstance(v, (list, tuple)): return sum(size(x) for x in v)
            return 1024  # Conservative allowance for headers/WCS/scalar metadata.
        n = size(value)
        # Skip oversized replacements without discarding the retained value.
        # Zero capacity disables retention, including zero-byte arrays.
        if self.limit == 0 or n > self.limit:
            return
        if key in self.items:
            _, previous_size = self.items.pop(key)
            self.bytes -= previous_size
        while self.items and self.bytes + n > self.limit:
            _, (_, evicted_size) = self.items.popitem(last=False)
            self.bytes -= evicted_size
            self.evictions += 1
        self.items[key] = value, n
        self.bytes += n


def _close_worker():
    global _HANDLES, _CACHE, _CONTEXT
    from . import empirical_radio_noise
    empirical_radio_noise._TRANSFORMS = None
    if _HANDLES is not None:
        for handle in _HANDLES.values(): handle.close()
        _HANDLES.clear()
    _CACHE = _CONTEXT = None


def _initialize(context, execution, verified, limit_threads=True):
    global _CONTEXT, _CACHE, _HANDLES, _LIMITER
    import atexit
    from collections import OrderedDict
    from .rr_simulated import _CHECKSUMS
    _CONTEXT = context
    _CACHE = _ByteCache(int(execution.get('worker_cache_mb', 128) * 1024**2))
    _HANDLES = OrderedDict()
    from . import empirical_radio_noise
    empirical_radio_noise._TRANSFORMS = _CACHE
    _CHECKSUMS.set(verified)
    if limit_threads:
        from threadpoolctl import threadpool_limits
        _LIMITER = threadpool_limits(limits=1)
    atexit.register(_close_worker)


def _reference(path):
    checksum(path)  # Stat guard on the parent's preverified immutable input.
    value = _CACHE.get(('reference', str(path)))
    if value is None:
        value = load_celestial_fits(path)
        value[0].setflags(write=False)
        _CACHE.put(('reference', str(path)), value)
    return value


def _handle(path):
    import h5py
    from .paths import resolve_path
    checksum(path)
    key = str(resolve_path(path))
    if key not in _HANDLES:
        if len(_HANDLES) >= 2:
            _HANDLES.popitem(last=False)[1].close()
        _HANDLES[key] = h5py.File(key, 'r', rdcc_nbytes=8 * 1024**2)
    handle = _HANDLES.pop(key)
    _HANDLES[key] = handle
    return handle


def _output_checksum(path):
    from .rr_simulated import checksum_scope
    with checksum_scope():
        return checksum(path)


def _save_calibration(path, power):
    import os, tempfile
    fd, name = tempfile.mkstemp(prefix='.calibration-', suffix='.npz', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.savez_compressed(stream, power=power)
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)


def _diagnostic(started, reused):
    import os, resource, sys, time
    return dict(pid=os.getpid(), seconds=time.perf_counter()-started, reused=reused,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                cache_bytes=_CACHE.bytes, cache_hits=_CACHE.hits, cache_misses=_CACHE.misses,
                cache_evictions=_CACHE.evictions)


def _execute(tasks, context, execution, verified):
    import os, time, multiprocessing
    from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
    root = context[2]
    workers = execution.get('num_workers', 1)
    cache_mb = execution.get('worker_cache_mb', 128)
    every = execution.get('progress_every', 10)
    if isinstance(cache_mb, bool) or not isinstance(cache_mb, (int, float)) or not np.isfinite(cache_mb) or cache_mb < 0:
        raise ValueError('generation.worker_cache_mb must be finite and nonnegative')
    if type(every) is not int or every < 0:
        raise ValueError('generation.progress_every must be a nonnegative integer')
    started = time.perf_counter()
    rows, diagnostics = [None] * len(tasks), []
    def accept(index, result):
        row, stats = result
        rows[index] = row
        diagnostics.append(dict(sample_id=row['sample_id'], **stats))
        elapsed = time.perf_counter()-started
        report = dict(num_workers=workers, completed=len(diagnostics), total=len(tasks),
                      elapsed_seconds=elapsed, samples_per_second=len(diagnostics)/max(elapsed, 1e-9),
                      worker_cache_mb=cache_mb, samples=diagnostics)
        if len(diagnostics) % max(every, 10) == 0 or len(diagnostics) == len(tasks):
            write_json(root / 'generation_performance.json', report)
        if every and (len(diagnostics) % every == 0 or len(diagnostics) == len(tasks)):
            print(f'Generation {len(diagnostics)}/{len(tasks)}; {elapsed:.2f}s; '
                  f'{report["samples_per_second"]:.2f} samples/s; workers={workers}', flush=True)
    if workers == 1:
        # Same native thread settings as parallel workers; restored on return.
        from threadpoolctl import threadpool_limits
        from .rr_simulated import checksum_scope
        with checksum_scope(dict(verified)), threadpool_limits(limits=1):
            _initialize(context, execution, dict(verified), limit_threads=False)
            try:
                for index, task in enumerate(tasks): accept(index, _sample(task))
            finally:
                _close_worker()
    else:
        variables = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
        previous = {key: os.environ.get(key) for key in variables}
        for key in variables: os.environ[key] = '1'
        try:
            # spawn: no inherited HDF5 handles, CUDA state or parent file descriptors.
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                                     initializer=_initialize, initargs=(context, execution, verified)) as pool:
                pending, next_index = {}, 0
                try:
                    while next_index < len(tasks) or pending:
                        while next_index < len(tasks) and len(pending) < 2 * workers:
                            future = pool.submit(_sample, tasks[next_index])
                            pending[future] = next_index
                            next_index += 1
                        done, _ = wait(pending, return_when=FIRST_COMPLETED)
                        for future in done:
                            index = pending.pop(future)
                            accept(index, future.result())
                except BaseException:
                    for future in pending: future.cancel()
                    # Running atomic samples finish before lock release; no new tasks admitted.
                    raise
        finally:
            for key, value in previous.items():
                if value is None: os.environ.pop(key, None)
                else: os.environ[key] = value
    return rows


def generate(config, fold_index, experiment='A', *, split_bundle=None):
    """Serialize writers per fold; publish manifest only after complete verification."""
    import fcntl, time
    from .rr_simulated import checksum_scope
    root = Path(config['output_dir']) / experiment / f'fold_{fold_index}'
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.generation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Generation already active in {root}') from exc
        started = time.perf_counter()
        try:
            write_json(root / 'generation_status.json', dict(status='running'))
            with checksum_scope():
                result = _generate(config, fold_index, experiment, split_bundle=split_bundle)
            write_json(root / 'generation_status.json', dict(status='complete', total_seconds=time.perf_counter()-started))
            return result
        except BaseException as exc:
            write_json(root / 'generation_status.json', dict(status='failed', error=str(exc), total_seconds=time.perf_counter()-started))
            raise


def _generate(config, fold_index, experiment='A', *, split_bundle=None):
    import time
    phase_started = time.perf_counter()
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
    execution = {key: options.pop(key) for key in tuple(options) if key in EXECUTION_KEYS}
    workers = execution.get('num_workers', 1)
    if type(workers) is not int or workers < 1:
        raise ValueError('generation.num_workers must be a positive integer')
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
    tasks = []
    for halo in outer['halos']:
        snapshot = snapshots[halo['snapshot']]
        partition = ('test' if halo['group_id'] in fold.get('halo_test', []) else
                     'train' if halo['group_id'] in fold['halo_train'] else 'validation')
        for projection in 'xyz':
            annotation = visibility.get(f"{snapshot['id']}/{halo['halo_id']}/{projection}")
            if annotation in {'uncertain', 'absent'} or (config.get('visible_only', False) and annotation != 'visible'):
                continue
            for realization in range(count):
                tasks.append((halo, snapshot, partition, projection, realization, annotation))
    identifiers = [(t[1]['id'], t[0]['halo_id'], t[3], t[4]) for t in tasks]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Duplicate simulated sample identifiers')
    context = (config, options, root, references, eligible, fingerprint, fold_index, outer)
    from .rr_simulated import _CHECKSUMS, verify_checksums
    preflight_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    rows = _execute(tasks, context, execution, dict(_CHECKSUMS.get()))
    worker_wall_seconds = time.perf_counter() - phase_started
    phase_started = time.perf_counter()
    verify_checksums(_CHECKSUMS.get())
    performance_path = root / 'generation_performance.json'
    if performance_path.exists():
        performance = read_json(performance_path)
        performance.update(preflight_seconds=preflight_seconds, worker_wall_seconds=worker_wall_seconds,
                           final_input_verification_seconds=time.perf_counter() - phase_started)
        write_json(performance_path, performance)
    expected_partitions = {'train', 'validation', 'test'} if fold.get('halo_test') else {'train', 'validation'}
    if not rows or {r['split'] for r in rows} != expected_partitions:
        raise ValueError('Visibility filtering left an empty simulated partition')
    manifest = dict(version=VERSION, fingerprint=fingerprint, label_assumption=config.get('label_assumption', 'Manually selected visible simulated projections are RR positives' if split_bundle is not None else LABEL_ASSUMPTION),
                    experiment=experiment, fold=fold_index, samples=rows)
    write_json(root / 'manifest.json', manifest, immutable=True)
    return root / 'manifest.json'


def _sample(task):
    import time
    started = time.perf_counter()
    halo, snapshot, partition, projection, realization, annotation = task
    config, options, root, references, eligible, fingerprint, fold_index, outer = _CONTEXT
    sample_id = f"{snapshot['id']}_{halo['halo_id']}_{projection}_aug{realization:03d}"
    path = root / 'fits' / f'{sample_id}.fits'
    sidecar = path.with_suffix('.json')
    if path.exists() and sidecar.exists():
        row = read_json(sidecar)
        if row['fingerprint'] != fingerprint or row['output_sha256'] != _output_checksum(path):
            raise ValueError(f'Existing sample differs: {path}')
        return row, _diagnostic(started, reused=True)
    # Separate streams keep reference and noise identical across ablations.
    seed = seed_for(config['seed'], fold_index, sample_id)
    reference_id = select_reference(references, eligible, seed)
    reference_path = references[reference_id]['raw_path']
    reference, header, wcs = _reference(reference_path)
    calibration = None
    if options.get('noise_model', 'historical') == 'empirical_psd':
        from .empirical_radio_noise import training_calibration
        calibration = _CACHE.get(('calibration', reference_id))
        if calibration is None:
            cal = training_calibration(reference, wcs, reference_id, references,
                config['seed'], options.get('empirical_patch_side', 64))
            caldir = root / 'noise_calibrations'
            caldir.mkdir(parents=True, exist_ok=True)
            token = cal['provenance']['fingerprint']
            _save_calibration(caldir / (token+'.npz'), cal['power'])
            write_json(caldir / (token+'.json'), __import__('json').loads(__import__('json').dumps(cal['provenance'])), immutable=True)
            _CACHE.put(('calibration', reference_id), cal)
            calibration = cal
    tau = draw(options['threshold'], np.random.default_rng(seed_for(seed, 'tau')), threshold=True)
    eta = draw(options['amplitude'], np.random.default_rng(seed_for(seed, 'eta')))
    noise_seed = seed_for(seed, 'noise')
    log_map, physical = load_projection(snapshot['path'], halo['halo_id'], projection,
                                        options.get('expected_shape', [3, 500, 500]), handle=_handle(snapshot['path']))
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
    try:
        hdu.writeto(temporary, overwrite=True)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    row = dict(sample_id=sample_id, snapshot=snapshot['id'], halo_id=halo['halo_id'],
               group_id=halo['group_id'], projection=projection, realization_id=realization,
               split=partition, fold=fold_index, label=1, visibility=('weak_positive' if outer.get('simulation_selection') == 'random_weak_positive' else annotation or 'weak_positive'),
               redshift=snapshot['redshift'], tau=tau, eta=eta,
               spectral_index=options.get('spectral_index', 1.2),
               reference_lotss_id=reference_id, reference_lotss_path=reference_path,
               beam_major=header['BMAJ'], beam_minor=header['BMIN'], beam_pa=header['BPA'],
               noise_seed=noise_seed, output_fits_path=str(path.resolve()),
               fingerprint=fingerprint, output_sha256=_output_checksum(path), source_sha256=halo['source_sha256'],
               physical_metadata=physical, **metrics)
    # Calibration tile coordinates are tuples in memory and lists in JSON.
    # Canonicalize fresh rows exactly like resumed rows before immutable comparison.
    import json
    row = json.loads(json.dumps(row, allow_nan=False))
    write_json(sidecar, row)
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
    return row, _diagnostic(started, reused=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--fold', type=int, required=True)
    parser.add_argument('--experiment', choices=EXPERIMENTS, default='A')
    args = parser.parse_args()
    print(generate(load_config(args.config), args.fold, args.experiment))


if __name__ == '__main__':
    main()
