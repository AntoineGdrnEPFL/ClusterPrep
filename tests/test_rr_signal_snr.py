import numpy as np
import pytest
from astropy.io import fits
from test_simulated_rr import reference
from clusterprep.rr_signal_snr import settings, relic_region, measure, amplify, load_mask
from clusterprep.radio_noise import local_jacobian
from clusterprep.simulated_rr_physics import observe


def fixture_arrays():
    _,header,wcs=reference((256,256))
    y,x=np.indices((256,256));signal=2e-4*np.exp(-((y-128)/14)**2-((x-128)/60)**2)
    cal=dict(power=np.ones((64,64)),provenance=dict(reference_jacobian=local_jacobian(wcs,signal.shape).tolist(),
             rms=1e-4,fingerprint='fixture'))
    return signal,header,wcs,cal


def test_signal_only_calibration_and_independent_draws():
    signal,h,w,cal=fixture_arrays()
    opts=dict(scales_arcsec=[12.,24.],noise_realizations=4,max_multiplier=100.)
    m,region,used=measure(signal,w,cal,20.,6.,opts,123)
    repeated,_,_=measure(signal,w,cal,20.,6.,opts,123)
    assert m==repeated
    assert len(set(m['noise_seeds']))==4
    assert used.sum()<=region.sum()
    scaled,report=amplify(signal,m,target=m['initial_snr']*3)
    np.testing.assert_allclose(scaled,signal*3)
    assert report['achieved_snr']==pytest.approx(3*m['initial_snr'])
    assert report['amplification_factor']==pytest.approx(3)
    same,r=amplify(signal,m,target=m['initial_snr']/2)
    np.testing.assert_array_equal(same,signal)
    assert r['amplification_factor']==1
    with pytest.raises(ValueError,match='above limit'):
        amplify(signal,m,target=m['initial_snr']*101)
    m['options']['limit_policy']='flag'
    _,r=amplify(signal,m,target=m['initial_snr']*101)
    assert r['amplification_factor']==100 and r['status']=='limit_exceeded' and not r['target_met']


def test_point_source_rejected_and_supplied_mask_validated(tmp_path):
    y,x=np.indices((256,256));point=np.exp(-((y-128)**2+(x-128)**2)/(2*2**2))
    with pytest.raises(ValueError,match='No extended region'):
        relic_region(point,2*np.pi*4,7.,1.5,settings({}))
    signal,h,w,_=fixture_arrays();mask=signal>signal.max()/2
    p=tmp_path/'mask.fits';fits.writeto(p,mask.astype('uint8'),h)
    np.testing.assert_array_equal(load_mask(p,w,mask.shape),mask)
    wrong=w.deepcopy();wrong.wcs.crval[0]+=.1
    with pytest.raises(ValueError,match='WCS'):load_mask(p,wrong,mask.shape)
    with pytest.raises(ValueError):settings(dict(max_multiplier=.5))
    with pytest.raises(ValueError):settings(dict(noise_realizations=2))


def test_observe_preserves_noise_beam_and_morphology():
    from astropy.cosmology import Planck18
    signal,h,w,cal=fixture_arrays()
    # Physical pixels chosen to match the instrumental 1.5 arcsec sampling.
    area=(1.5*Planck18.kpc_proper_per_arcmin(.4).value/60)**2
    physical=dict(pxArea=area)
    logs=22+2*(signal/signal.max())
    ref=np.random.default_rng(1).normal(0,1e-4,signal.shape)
    options=dict(noise_model='empirical_psd')
    baseline,bm,bs=observe(logs,physical,.4,ref,h,w,options,None,1.,np.random.default_rng(99),calibration=cal)
    requested=dict(target_snr=100.,scales_arcsec=[12.,24.],noise_realizations=4,max_multiplier=1e12)
    mask=np.zeros(signal.shape,bool);mask[90:160,70:190]=True
    image,metrics,stages=observe(logs,physical,.4,ref,h,w,{**options,'signal_snr':requested},None,1.,
        np.random.default_rng(99),calibration=cal,snr_seed=123,relic_mask=mask)
    np.testing.assert_array_equal(stages['noise'],bs['noise'])
    np.testing.assert_array_equal(stages['baseline_signal'],bs['signal'])
    factor=metrics['signal_snr_calibration']['amplification_factor']
    np.testing.assert_array_equal(stages['signal'],bs['signal']*factor)
    np.testing.assert_array_equal(image,stages['signal']+bs['noise'])
    for key in ('noise_rms','noise_calibration','pixel_scale','synthetic_wcs_header','pixels_per_beam'):
        assert metrics[key]==bm[key]
    assert metrics['signal_snr_calibration']['achieved_snr']>=100*(1-1e-12)


def test_peripheral_mask_retained_and_global_peak_ignored():
    signal,h,w,cal=fixture_arrays()
    mask=np.zeros(signal.shape,bool);mask[2:20,60:180]=True
    signal=signal+1e-5*mask
    opts=dict(scales_arcsec=[12.,24.],noise_realizations=4)
    m,region,used=measure(signal,w,cal,20.,6.,opts,5,mask)
    np.testing.assert_array_equal(used,mask)
    assert m['filter_edge_region_fraction']>0
    # A compact source well outside the fixed relic/filter support cannot choose eta.
    with_peak=signal.copy();with_peak[-2,-2]=1e9
    other,_,_=measure(with_peak,w,cal,20.,6.,opts,5,mask)
    assert m['initial_snr']==other['initial_snr']


from test_simulated_rr import study


def test_generator_optin_records_calibration_and_blocks_flagged_training(study):
    from pathlib import Path
    from test_rr_experimental import test_optin_generator_manifest_dataset_and_resume
    from clusterprep.rr_simulated import read_json
    from clusterprep.generate_simulated_rr import generate
    from clusterprep.train_simulated_rr import load_manifest_dataset
    test_optin_generator_manifest_dataset_and_resume(study)
    prior=read_json(Path(study['output_dir'])/'A/fold_0/manifest.json')
    first=prior['samples'][0]
    with fits.open(first['output_fits_path']) as hdul:
        mask=np.ones(hdul[0].data.shape,dtype='uint8');header=hdul[0].header.copy()
    path=Path(study['output_dir'])/'relic_mask.fits';fits.writeto(path,mask,header)
    study['relic_masks']={r['sample_id']:str(path) for r in prior['samples']}
    study['output_dir'] += '_snr'
    study['generation']['signal_snr']=dict(target_snr=1e12,scales_arcsec=[3,6],noise_realizations=4,
                                          max_multiplier=1.,limit_policy='flag')
    manifest=read_json(generate(study,0))
    report=manifest['samples'][0]['signal_snr_calibration']
    assert report['region_kind']=='provided_output_grid_mask'
    assert report['status']=='limit_exceeded' and report['amplification_factor']==1
    assert report['noise_calibration_fingerprint']
    with pytest.raises(ValueError,match='Flagged'):
        load_manifest_dataset(study,0,'A')
    for old,new in zip(prior['samples'],manifest['samples']):
        # With eta capped at 1 the actual FITS pixel arrays must be identical.
        np.testing.assert_array_equal(fits.getdata(old['output_fits_path']),fits.getdata(new['output_fits_path']))
