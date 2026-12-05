"""Exact scientific output and transaction checks on artificial inputs."""
import shutil
import numpy as np
import pytest
from test_simulated_rr import study, reference
from clusterprep.prepare_rr_splits import prepare
from clusterprep.rr_simulated import checksum, checksum_scope, verify_checksums, read_json
from clusterprep import generate_simulated_rr as generator


@pytest.mark.parametrize('empirical', [False, True])
def test_serial_parallel_exact(study, empirical):
    if empirical:
        from astropy.io import fits
        from pathlib import Path
        for i, path in enumerate(sorted(Path(study['data_dir']).rglob('*.fits'))):
            image, header, _ = reference((512, 512), sum(path.name.encode()))
            fits.writeto(path, image, header, overwrite=True)
        study['generation'].update(noise_model='empirical_psd', empirical_patch_side=32)
    prepare(study)
    manifest = generator.generate(study, 0)
    root = manifest.parent
    expected = {p.name:p.read_bytes() for p in (root/'fits').iterdir()}
    manifest_bytes = manifest.read_bytes()
    shutil.rmtree(root/'fits')
    study['generation']['num_workers'] = 2
    assert generator.generate(study, 0).read_bytes() == manifest_bytes
    assert {p.name:p.read_bytes() for p in (root/'fits').iterdir()} == expected
    assert read_json(root/'generation_status.json')['status'] == 'complete'
    generator.generate(study, 0)
    assert all(s['reused'] for s in read_json(root/'generation_performance.json')['samples'])


def test_failure_resume(study, monkeypatch):
    prepare(study)
    original = generator._sample
    calls = 0
    def fail(task):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('injected failure')
        return original(task)
    monkeypatch.setattr(generator, '_sample', fail)
    with pytest.raises(RuntimeError, match='injected'):
        generator.generate(study, 0)
    from pathlib import Path
    root = Path(study['output_dir'])/'A/fold_0'
    assert not (root/'manifest.json').exists()
    assert read_json(root/'generation_status.json')['status'] == 'failed'
    monkeypatch.setattr(generator, '_sample', original)
    generator.generate(study, 0)
    assert sum(s['reused'] for s in read_json(root/'generation_performance.json')['samples']) == 1


def test_parallel_failure(study):
    prepare(study)
    study['generation'].update(num_workers=2, expected_shape=[3, 9, 9])
    with pytest.raises(ValueError, match='shape'):
        generator.generate(study, 0)
    from pathlib import Path
    root = Path(study['output_dir'])/'A/fold_0'
    assert not (root/'manifest.json').exists()
    assert read_json(root/'generation_status.json')['status'] == 'failed'


def test_checksum_guard(tmp_path):
    path = tmp_path/'input'; path.write_bytes(b'original')
    with checksum_scope() as records:
        first = checksum(path)
        assert checksum(path) == first
        verify_checksums(records)
        path.write_bytes(b'changed!')
        with pytest.raises(ValueError, match='changed'):
            checksum(path)
        with pytest.raises(ValueError, match='changed'):
            verify_checksums(records)


def test_bounded_psd_cache(monkeypatch):
    from clusterprep import empirical_radio_noise as noise
    _, _, wcs = reference()
    from clusterprep.radio_noise import local_jacobian
    cal = dict(power=np.ones((32,32)), provenance=dict(rms=1., reference_jacobian=local_jacobian(wcs,(32,32)).tolist()))
    expected = noise.generate_noise((32,32), wcs, cal, np.random.default_rng(4))
    cache = generator._ByteCache(20000)
    monkeypatch.setattr(noise, '_TRANSFORMS', cache)
    for _ in range(2):
        assert np.array_equal(noise.generate_noise((32,32), wcs, cal, np.random.default_rng(4)), expected)
    assert cache.hits == 1 and cache.bytes <= cache.limit
    cache.put('oversized', np.zeros(30000))
    assert cache.bytes <= cache.limit


def test_empirical_skips_historical_rms(monkeypatch):
    from clusterprep import simulated_rr_physics as physics
    from test_rr_signal_snr import test_observe_preserves_noise_beam_and_morphology
    def forbidden(*args, **kwargs):
        raise AssertionError('Historical RMS must not run for empirical noise')
    monkeypatch.setattr(physics, 'estimate_rms', forbidden)
    test_observe_preserves_noise_beam_and_morphology()


def test_fold_lock(study):
    import fcntl
    from pathlib import Path
    root = Path(study['output_dir'])/'A/fold_0'
    root.mkdir(parents=True)
    with (root/'.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='already active'):
            generator.generate(study, 0)


@pytest.mark.parametrize('workers', [0, -1, True, 1.5, '4'])
def test_invalid_workers(study, workers):
    prepare(study)
    study['generation']['num_workers'] = workers
    with pytest.raises(ValueError, match='positive integer'):
        generator.generate(study, 0)


def test_sampler_manifest_order_and_cleanup(study):
    from pathlib import Path
    from clusterprep.samplers import BalancedRRSampler
    prepare(study)
    manifest_path = generator.generate(study, 0)
    before = read_json(manifest_path)
    labels = [0, 0, 0] + [r['label'] for r in before['samples'] if r['split']=='train']
    indices = list(BalancedRRSampler(labels, n_variants=24, seed=42))
    positives = [i//24 for i in indices if labels[i//24]==1]
    assert sorted(positives) == [i for i, label in enumerate(labels) if label==1]
    # Exactly the deletion performed by cleanup_simulated_fits: retain sidecars.
    for row in before['samples']:
        Path(row['output_fits_path']).unlink()
    study['generation']['num_workers'] = 2
    generator.generate(study, 0)
    assert read_json(manifest_path) == before
    assert list(BalancedRRSampler(labels, n_variants=24, seed=42)) == indices


def test_reference_and_hdf5_handles_reused(study, monkeypatch):
    from pathlib import Path
    path = next(Path(study['data_dir']).rglob('*.fits'))
    calls = 0
    original = generator.load_celestial_fits
    def counted(filename):
        nonlocal calls
        calls += 1
        return original(filename)
    monkeypatch.setattr(generator, 'load_celestial_fits', counted)
    with checksum_scope():
        generator._initialize(None, {'worker_cache_mb':1}, {}, limit_threads=False)
        try:
            first = generator._reference(path)
            assert generator._reference(path) is first
            assert calls == 1 and not first[0].flags.writeable
            handle = generator._handle(study['snapshots'][0]['path'])
            assert generator._handle(study['snapshots'][0]['path']) is handle
            assert handle.mode == 'r'
        finally:
            generator._close_worker()
        assert not handle.id.valid


def test_input_mutation_prevents_manifest(study, monkeypatch):
    from pathlib import Path
    prepare(study)
    original = generator._sample
    def changed(task):
        result = original(task)
        # Append to the disposable fixture only, after a fully written sample.
        with Path(study['snapshots'][0]['path']).open('ab') as stream:
            stream.write(b'mutation')
        return result
    monkeypatch.setattr(generator, '_sample', changed)
    with pytest.raises(ValueError, match='changed'):
        generator.generate(study, 0)
    assert not (Path(study['output_dir'])/'A/fold_0/manifest.json').exists()


def assert_cache_accounting(cache):
    assert cache.bytes == sum(size for _, size in cache.items.values())
    assert 0 <= cache.bytes <= cache.limit


def test_cache_evictions_hits_and_replacements():
    cache = generator._ByteCache(10)
    a, b, c = [np.zeros(3, dtype=np.uint8) for _ in range(3)]
    for key, value in zip('abc', (a, b, c)):
        cache.put(key, value)
        assert_cache_accounting(cache)
    assert cache.get('a') is a
    assert list(cache.items) == ['b', 'c', 'a']
    assert cache.bytes == 9
    # One insertion requires two successive evictions, in LRU order.
    d = np.zeros(7, dtype=np.uint8)
    cache.put('d', d)
    assert list(cache.items) == ['a', 'd']
    assert cache.evictions == 2
    assert cache.get('b') is None
    assert cache.get('c') is None
    assert cache.get('d') is d
    assert_cache_accounting(cache)
    # Replace with a smaller value, then a larger value requiring eviction.
    cache.put('d', np.zeros(2, dtype=np.uint8))
    assert cache.bytes == 5
    assert_cache_accounting(cache)
    cache.put('d', np.zeros(9, dtype=np.uint8))
    assert cache.bytes == 9 and list(cache.items) == ['d']
    assert cache.evictions == 3
    assert_cache_accounting(cache)
    cache.put('d', np.ones(9, dtype=np.uint8))
    assert cache.bytes == 9 and cache.evictions == 3
    assert_cache_accounting(cache)
    assert cache.hits == 2 and cache.misses == 2


def test_cache_oversized_and_zero_capacity():
    cache = generator._ByteCache(4)
    retained = np.zeros(4, dtype=np.uint8)
    cache.put('kept', retained)
    for key in ('new', 'kept'):
        cache.put(key, np.zeros(5, dtype=np.uint8))
        assert list(cache.items) == ['kept']
        assert cache.get('kept') is retained
        assert cache.evictions == 0
        assert_cache_accounting(cache)
    disabled = generator._ByteCache(0)
    for value in (np.zeros(1), np.zeros(0), {}, []):
        disabled.put('key', value)
        assert not disabled.items
        assert disabled.get('key') is None
        assert_cache_accounting(disabled)


@pytest.mark.parametrize('empirical', [False, True])
def test_generation_forced_eviction_matches_uncached(study, empirical):
    from pathlib import Path
    from astropy.io import fits
    if empirical:
        for path in sorted(Path(study['data_dir']).rglob('*.fits')):
            image, header, _ = reference((512, 512), sum(path.name.encode()))
            fits.writeto(path, image, header, overwrite=True)
        study['generation'].update(noise_model='empirical_psd', empirical_patch_side=32)
    prepare(study)
    study['generation'].update(num_workers=1, worker_cache_mb=0)
    manifest = generator.generate(study, 0)
    root = manifest.parent
    expected_manifest = manifest.read_bytes()
    expected_files = {p.name:p.read_bytes() for p in (root/'fits').iterdir()}
    # Historical: one reference fits. Empirical: one mapped PSD factor fits,
    # while the reference and calibration are oversized and not retained.
    budget = 8192 if empirical else 10240
    for workers, capacity in ((1, budget), (2, budget), (2, 0)):
        shutil.rmtree(root/'fits')  # Force real generation, not resume hits.
        study['generation'].update(num_workers=workers, worker_cache_mb=capacity / 1024**2)
        assert generator.generate(study, 0).read_bytes() == expected_manifest
        assert {p.name:p.read_bytes() for p in (root/'fits').iterdir()} == expected_files
        stats = read_json(root/'generation_performance.json')['samples']
        assert all(not s['reused'] and 0 <= s['cache_bytes'] <= capacity for s in stats)
        if capacity:
            assert max(s['cache_evictions'] for s in stats) > 0
        else:
            assert all(s['cache_evictions'] == 0 for s in stats)
