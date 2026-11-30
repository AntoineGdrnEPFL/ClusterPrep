"""Numerical, leakage and end-to-end tests using entirely artificial fixtures."""
import copy
from pathlib import Path
import h5py
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS
from astropy.cosmology import Planck18
from astropy import units as u
from clusterprep.rr_simulated import read_json, write_json, audit_fold, load_config
from clusterprep.prepare_rr_splits import prepare
from clusterprep.generate_simulated_rr import generate
from clusterprep.simulated_rr_physics import (load_projection, threshold_luminosity, luminosity_to_flux,
    resample_flux, correlated_noise, observe)
from clusterprep.radio_noise import _kernel, beam_covariance
from clusterprep.train_simulated_rr import load_manifest_dataset, train, evaluate_final


def reference(shape=(32, 32), seed=8):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [180, 40]
    wcs.wcs.crpix = [(shape[1]+1)/2, (shape[0]+1)/2]
    wcs.wcs.cdelt = [-1.5/3600, 1.5/3600]
    header = wcs.to_header()
    header.update(BUNIT='Jy/beam', BMAJ=6/3600, BMIN=5/3600, BPA=32)
    return np.random.default_rng(seed).normal(0, 1e-4, shape), header, wcs


@pytest.fixture
def study(tmp_path):
    root = tmp_path / 'real'
    for label, count in [('NDE', 10), ('RH', 5), ('RR', 2), ('cRR', 1), ('cRH', 1), ('DE', 1)]:
        directory = root / 'RAW' / label
        directory.mkdir(parents=True)
        for i in range(count):
            image, header, _ = reference(seed=i+1)
            fits.writeto(directory / f'{label}_{i}.fits', image, header)
    # A mixed RH+RR annotation must never become a negative.
    import shutil
    shutil.copy(root / 'RAW/RR/RR_0.fits', root / 'RAW/RH/RR_0.fits')
    snapshot = tmp_path / 'maps.hdf5'
    with h5py.File(snapshot, 'w') as f:
        for i in range(5):
            g = f.create_group(f'Halo{i:03d}')
            g['maps'] = np.random.default_rng(i).uniform(20, 24, (3, 8, 8))
            g.attrs.update(pxArea=(6*Planck18.kpc_proper_per_arcmin(.2).value/60)**2, extent=[-4, 4, -4, 4], M_Crit200=1e14, R_Crit200=900.)
    config = dict(data_dir=str(root), split_dir=str(tmp_path / 'splits'), output_dir=str(tmp_path / 'outputs'),
                  snapshots=[dict(id='fixture', path=str(snapshot), redshift=.2)], seed=42, n_folds=5,
                  generation=dict(realizations=1, expected_shape=[3, 8, 8], galleries=False),
                  training=dict(epochs=1, batch_size=8, size=16, width=2, device='cpu', augment=False,
                                processed_dir=None, use_compile=False, use_scheduler=False,
                                use_mixup=False, drop_last_train=False, verbose=False))
    return config


def test_shape_and_metadata(study):
    image, metadata = load_projection(study['snapshots'][0]['path'], 'Halo000', 'y', (3, 8, 8))
    assert image.shape == (8, 8) and metadata['pxArea'] > 0
    with pytest.raises(ValueError, match='shape'):
        load_projection(study['snapshots'][0]['path'], 'Halo000', 'x')


def test_threshold_spectral_flux():
    log = np.arange(100).reshape(10, 10)/10
    linear, cutoff = threshold_luminosity(log, .3)
    expected = np.percentile(log, 1) + .3*(np.percentile(log, 99)-np.percentile(log, 1))
    assert cutoff == pytest.approx(expected)
    assert np.all(linear[log < cutoff] == 0)
    assert np.allclose(linear[log >= cutoff], 10**log[log >= cutoff])
    assert np.array_equal(threshold_luminosity(log, None)[0], 10**log)
    flux, factor = luminosity_to_flux(np.ones((2, 2))*1e24, 4., .2, {})
    assert factor == pytest.approx((1.2*144/1400)**-1.2)
    expected = 1.2*1e24*4*factor*1e23/(4*np.pi*Planck18.luminosity_distance(.2).to_value(u.cm)**2)
    assert flux[0, 0] == pytest.approx(expected)
    with pytest.raises(ValueError):
        threshold_luminosity(np.array([[np.nan]]), .3)
    with pytest.raises(ValueError):
        luminosity_to_flux(linear, 1, 0, {})


def test_flux_resampling_and_beam():
    _, header, wcs = reference((64, 64))
    flux = np.zeros((8, 8)); flux[3:5, 3:5] = 1
    grid, result = resample_flux(flux, 1., .2, wcs, (64, 64), {})
    assert grid.sum() == pytest.approx(flux.sum(), rel=.002)
    assert abs(result['resampling_flux_loss_jy']) < .008
    covariance = beam_covariance(header, wcs, grid.shape)
    kernel = _kernel(tuple(covariance.ravel()))
    assert kernel.sum() == pytest.approx(1.)
    factor = 2*np.pi*np.sqrt(np.linalg.det(covariance))
    expected = np.pi*6*5/(4*np.log(2)*1.5**2)
    assert factor == pytest.approx(expected, rel=1e-6)
    _, loss = resample_flux(np.ones((100, 100)), 100., .2, wcs, (8, 8), {})
    assert loss['resampling_flux_loss_jy'] > 0


@pytest.mark.parametrize('shape', [(64, 64), (63, 65)])
def test_fourier_noise(shape):
    covariance = np.array([[2., .7], [.7, 1.]])
    noise, spectrum = correlated_noise(shape, covariance, .003, 1.5, np.random.default_rng(12))
    reverse = np.ix_((-np.arange(shape[0])) % shape[0], (-np.arange(shape[1])) % shape[1])
    assert np.allclose(spectrum[reverse], spectrum.conj(), atol=1e-12)
    assert np.abs(np.fft.ifft2(spectrum).imag).max() < 1e-12
    assert noise.std() == pytest.approx(.003)
    assert abs(noise.mean()) < 1e-12
    assert np.corrcoef(noise[:, :-1].ravel(), noise[:, 1:].ravel())[0, 1] > .8


def test_amplitude_does_not_multiply_noise():
    ref, header, wcs = reference()
    args = (np.full((8, 8), 23.), dict(pxArea=1), .2, ref, header, wcs, {}, None)
    a, ma, sa = observe(*args, 1., np.random.default_rng(9))
    b, mb, sb = observe(*args, 4., np.random.default_rng(9))
    assert np.array_equal(sa['noise'], sb['noise'])
    assert np.allclose(b - a, 3*sa['signal'], atol=1e-12)
    assert ma['noise_rms'] == mb['noise_rms']


def test_elliptical_reference_beam_uses_equal_area_resolution():
    ref, header, wcs = reference()
    # Actual failing reference: PSZ2G098.44+56.59, ~6.15 arcsec equal-area beam.
    header['BMAJ'] = 8.39110193956487 / 3600
    header['BMIN'] = 4.502716346379312 / 3600
    original = header.copy()
    image, metadata, _ = observe(np.full((8, 8), 23.), dict(pxArea=1), .4,
                                 ref, header, wcs, {}, .3, 1., np.random.default_rng(9))
    assert np.isfinite(image).all()
    expected_area = np.pi * 8.39110193956487 * 4.502716346379312 / (4*np.log(2)*metadata['pixel_scale']**2)
    assert metadata['pixels_per_beam'] == pytest.approx(expected_area, rel=1e-6)
    assert all(header[k] == original[k] for k in ('BMAJ', 'BMIN', 'BPA'))
    header['BMAJ'] = header['BMIN'] = 20 / 3600
    with pytest.raises(ValueError, match=r'BMAJ=20.000.*BMIN=20.000'):
        observe(np.full((8, 8), 23.), dict(pxArea=1), .4,
                ref, header, wcs, {}, .3, 1., np.random.default_rng(9))


def test_splits_leakage_and_immutability(study):
    outer, folds = prepare(study)
    assert set(outer['confirmed_rr']) == {'RR_0.fits', 'RR_1.fits'}
    assert set(outer['excluded']) == {'cRR_0.fits', 'cRH_0.fits', 'DE_0.fits'}
    assert len(outer['train']) == 12 and len(outer['nrr_test']) == 3
    assert prepare(study) == (outer, folds)
    assert sorted(k for f in folds for k in f['validation']) == outer['train']
    assert sorted(k for f in folds for k in f['halo_validation']) == sorted(h['group_id'] for h in outer['halos'])
    bad = copy.deepcopy(folds[0]); bad['reference_pool'].append(outer['test'][0])
    with pytest.raises(ValueError, match='references'):
        audit_fold(outer, bad)
    bad = copy.deepcopy(folds[0]); bad['halo_train'] += bad['halo_validation']
    with pytest.raises(ValueError, match='Halo'):
        audit_fold(outer, bad)
    altered = {**study, 'seed': 24}
    with pytest.raises(ValueError, match='differs'):
        prepare(altered)


def test_snapshot_groups(study):
    study['snapshots'].append({**study['snapshots'][0], 'id': 'second'})
    study['halo_identity'] = 'shared_halo_id'
    outer, folds = prepare(study)
    assert len(outer['halos']) == 10
    for fold in folds:
        assert len(fold['halo_train']) == 4 and len(fold['halo_validation']) == 1


def test_requires_redshift(study, tmp_path):
    config_path = tmp_path / 'config.json'
    study['snapshots'][0]['redshift'] = None
    write_json(config_path, study)
    with pytest.raises(ValueError, match='redshift'):
        load_config(config_path)


def test_generation_adapter_resume_and_leakage(study, monkeypatch):
    outer, folds = prepare(study)
    import clusterprep.generate_simulated_rr as generator
    original_loader = generator.load_celestial_fits
    allowed = {outer['real_samples'][k]['raw_path'] for k in folds[0]['train']}
    def guarded(path):
        assert path in allowed
        return original_loader(path)
    monkeypatch.setattr(generator, 'load_celestial_fits', guarded)
    path = generate(study, 0)
    manifest = read_json(path)
    assert len(manifest['samples']) == 15
    first = Path(manifest['samples'][0]['output_fits_path'])
    timestamp = first.stat().st_mtime_ns
    assert generate(study, 0) == path
    assert first.stat().st_mtime_ns == timestamp
    image, header, _ = original_loader(first)
    assert image.shape == (32, 32) and header['BUNIT'] == 'Jy/beam'
    info, splits, _ = load_manifest_dataset(study, 0, 'A')
    from clusterprep.dataset import ClusterDataset
    dataset = ClusterDataset(info, splits[1], ['non_RR', 'RR'], task='rr_binary', size=16, processed_dir=None)
    assert dataset[len(dataset)-1]['raw'].shape == (1, 16, 16)
    assert int(dataset[len(dataset)-1]['label']) == 1
    manifest['samples'][0]['reference_lotss_id'] = outer['test'][0]
    write_json(path, manifest)
    with pytest.raises(ValueError, match='leakage'):
        load_manifest_dataset(study, 0, 'A')


def test_visibility_and_ablations(study):
    study['projection_visibility'] = {'fixture/Halo000/y': 'uncertain'}
    prepare(study)
    a = read_json(generate(study, 0, 'A'))
    b = read_json(generate(study, 0, 'B'))
    c = read_json(generate(study, 0, 'C'))
    assert len(a['samples']) == 14
    assert all(r['eta'] == 1 for r in a['samples'])
    assert all(1 <= r['eta'] <= 4 for r in b['samples'])
    assert all(r['tau'] is None for r in c['samples'])
    assert [r['noise_seed'] for r in a['samples']] == [r['noise_seed'] for r in b['samples']]
    assert [r['reference_lotss_id'] for r in a['samples']] == [r['reference_lotss_id'] for r in c['samples']]


def test_deterministic_regeneration_and_double_noise_guard(study):
    prepare(study)
    manifest = read_json(generate(study, 0))
    # Remove nonconsecutive realizations and regenerate out of resume order.
    for row in manifest['samples'][::4]:
        Path(row['output_fits_path']).unlink()
        Path(row['output_fits_path']).with_suffix('.json').unlink()
    assert read_json(generate(study, 0)) == manifest
    study['training']['augmentation'] = {'radio_noise': {'enabled': True}}
    with pytest.raises(ValueError, match='second augmentation'):
        train(study, 0, 'A')


def test_end_to_end_training_evaluation_and_diagnostics(study):
    study['generation']['galleries'] = True
    prepare(study)
    generate(study, 0)
    run = train(study, 0, 'A')
    assert read_json(run / 'metrics.json')['test_evaluated'] is False
    report = evaluate_final(study, run)
    assert report['metrics']['counts'] == {'nRR': 3, 'RR': 2}
    assert report['metrics']['n'] == 5
    selection = read_json(run / 'simulated_rr_validation.json')
    assert report['metrics']['threshold'] == selection['metrics']['threshold']
    from clusterprep.simulated_rr_diagnostics import domain_report
    domain_report(study, 0, 'A')
    root = Path(study['output_dir']) / 'A/fold_0'
    assert (root / 'domain_development.png').exists()
    assert len(list((root / 'galleries').glob('*.png'))) == 5


def test_native_halo_grid_and_reference_independence():
    from clusterprep.simulated_rr_physics import synthetic_grid
    ref, header, wcs = reference((1920, 1920))
    grid, shape, meta = synthetic_grid((500, 500), 70.37950145118597, .4, wcs, ref.shape, {})
    assert shape == (500, 500)
    assert meta['native_sampling_preserved']
    assert meta['field_of_view_arcsec'][0] == pytest.approx(756.9920817222097)
    center = grid.pixel_to_world(249.5, 249.5)
    assert center.ra.deg == pytest.approx(0, abs=1e-10)
    assert center.dec.deg == pytest.approx(0, abs=1e-10)
    _, _, alternate = reference((32, 32))
    alternate.wcs.crval = [40., -30.]
    grid2, shape2, _ = synthetic_grid((500, 500), 70.37950145118597, .4, alternate, (32, 32), {})
    assert shape2 == shape
    assert np.allclose(grid.wcs.cdelt, grid2.wcs.cdelt)
    # Native mode does not reproject or attenuate edge pixels.
    log = np.full((500, 500), 20.)
    log[0, :] = log[-1, :] = 25.
    _, metrics, stages = observe(log, dict(pxArea=70.37950145118597), .4, ref,
                                header, wcs, {}, None, 1., np.random.default_rng(4))
    expected, _ = luminosity_to_flux(10**log, 70.37950145118597, .4, {})
    assert np.array_equal(stages['jy_pixel'], expected)
    assert metrics['resampling_flux_loss_jy'] == 0


def test_resampled_halo_field_conserves_flux_and_edges():
    from clusterprep.simulated_rr_physics import synthetic_grid
    from clusterprep.field_grid import resize_field
    _, _, wcs = reference()
    area = (3.*Planck18.kpc_proper_per_arcmin(.4).value/60)**2
    grid, shape, meta = synthetic_grid((100, 80), area, .4, wcs, (32, 32), {})
    assert shape == (200, 160)
    assert not meta['native_sampling_preserved']
    assert np.allclose(np.array(shape[::-1])*grid.wcs.cdelt*3600, [240, 300])
    flux = np.zeros((100, 80)); flux[0, 0] = 7; flux[-1, -1] = 9
    result = resize_field(flux, shape, flux=True)
    assert result.sum() == pytest.approx(16)
    assert result[:2, :2].sum() == pytest.approx(7)
    assert result[-2:, -2:].sum() == pytest.approx(9)
    assert resize_field(flux, (37, 43), flux=True).sum() == pytest.approx(16)


def test_full_field_preprocessing_retains_peripheral_relics_and_cache(tmp_path):
    from clusterprep.preprocessing import preprocess
    from clusterprep.processed import load_processed, processed_path
    from clusterprep.simulated_rr_diagnostics import crop_audit
    image, header, wcs = reference((500, 500))
    image[:] = 0
    image[10:30, 10:30] = 1
    image[-30:-10, -30:-10] = 2
    path = tmp_path / 'peripheral.fits'
    fits.writeto(path, image, header)
    info = dict(cluster_id='edge', raw_path=str(path))
    historical = preprocess(info, 'raw', 128)
    full_info = {**info, 'radio_full_field': True}
    full = preprocess(full_info, 'raw', 128)
    assert historical['raw'].sum() == 0
    assert full['raw'].sum()*(500/128)**2 == pytest.approx(image.sum(), rel=1e-6)
    assert full['raw'][:8, :8].sum() > 0 and full['raw'][-8:, -8:].sum() > 0
    for x, y in [(-.5, -.5), (127.5, 127.5), (63.5, 63.5)]:
        actual = full['wcs'].pixel_to_world(x, y)
        expected = wcs.pixel_to_world((x+.5)*500/128-.5, (y+.5)*500/128-.5)
        assert actual.separation(expected).arcsec < 1e-7
    assert processed_path(info) != processed_path(full_info)
    cached = load_processed(full_info, 'raw', 128, tmp_path / 'cache')
    assert np.array_equal(cached['raw'], full['raw'])
    audit = crop_audit(image, 128)
    assert audit['historical_signal_retained_fraction'] == 0
    assert audit['full_field_retained_fraction'] == 1


def test_reference_beam_filter_and_legacy_draws(tmp_path):
    from clusterprep.generate_simulated_rr import compatible_references, select_reference
    from clusterprep.rr_simulated import seed_for
    refs = {}
    for key, major, minor in [('valid', 10., 6.), ('wide', 10.547, 6.890),
                              ('narrow', 3., 3.), ('missing', None, 6.)]:
        image, header, _ = reference()
        header['BMIN'] = minor / 3600
        if major is None:
            del header['BMAJ']
        else:
            header['BMAJ'] = major / 3600
        path = tmp_path / f'{key}.fits'
        fits.writeto(path, image, header)
        refs[key] = {'raw_path': str(path)}
    eligible, excluded = compatible_references(refs)
    assert eligible == ['valid']  # Equal-area beam, not major axis.
    assert set(excluded) == {'wide', 'narrow', 'missing'}
    assert excluded['wide']['equivalent_beam_arcsec'] == pytest.approx(8.5246, abs=.001)
    with pytest.raises(ValueError, match='No training reference'):
        compatible_references({k: v for k, v in refs.items() if k != 'valid'})
    eligible = ['valid', 'another_valid']
    refs['another_valid'] = refs['valid']
    for seed in range(100):
        rng = np.random.default_rng(seed_for(seed, 'reference'))
        original = sorted(refs)[int(rng.integers(len(refs)))]
        chosen = select_reference(refs, eligible, seed)
        assert chosen in eligible
        if original in eligible:
            assert chosen == original
        assert select_reference(refs, eligible, seed) == chosen


def test_generation_skips_incompatible_beams_and_resumes(study):
    for path in sorted(Path(study['data_dir']).glob('RAW/NDE/*.fits'))[:5]:
        with fits.open(path, mode='update') as hdul:
            hdul[0].header['BMAJ'] = 10.547 / 3600
            hdul[0].header['BMIN'] = 6.890 / 3600
    prepare(study)
    manifest_path = generate(study, 0)
    manifest = read_json(manifest_path)
    audit = read_json(manifest_path.parent / 'reference_selection.json')
    assert audit['excluded']
    assert all(row['reference_lotss_id'] in audit['eligible'] for row in manifest['samples'])
    original_times = {row['output_fits_path']: Path(row['output_fits_path']).stat().st_mtime_ns
                      for row in manifest['samples']}
    # Simulate an old partial run without a reference audit; keep successful FITS.
    (manifest_path.parent / 'reference_selection.json').unlink()
    manifest_path.unlink()
    removed = manifest['samples'][::3]
    for row in removed:
        Path(row['output_fits_path']).unlink()
        Path(row['output_fits_path']).with_suffix('.json').unlink()
    assert read_json(generate(study, 0)) == manifest
    for row in manifest['samples']:
        if row not in removed:
            assert Path(row['output_fits_path']).stat().st_mtime_ns == original_times[row['output_fits_path']]
