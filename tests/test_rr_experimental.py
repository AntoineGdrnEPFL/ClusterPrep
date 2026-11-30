import numpy as np
import pytest
from astropy.io import fits
from scipy.ndimage import gaussian_filter
from test_simulated_rr import reference
from clusterprep.rr_simulated import checksum
from clusterprep.empirical_radio_noise import calibrate, generate_noise, periodograms, mad
from clusterprep.rr_experimental import normalize_study, reduce_study
from clusterprep.preprocessing import normalize, preprocess
from clusterprep.processed import processed_paths
from clusterprep.validate_rr_experimental import distance


def test_empirical_training_only_reproducible_anisotropic(tmp_path):
    _, h, w = reference((768,768))
    image=gaussian_filter(np.random.default_rng(6).normal(size=(768,768)), (1.,2.))*1e-4
    image[100:110,100:110] += .1
    path=tmp_path/'ref.fits';fits.writeto(path,image,h)
    info=dict(raw_path=str(path),hash=checksum(path))
    with pytest.raises(ValueError,match='training'):
        calibrate(image,w,'test',info,['train'])
    cal=calibrate(image,w,'train',info,['train'],seed=17)
    p=cal['provenance']; train=set(map(tuple,p['calibration_tiles'])); held=set(map(tuple,p['heldout_tiles']))
    assert not train & held and len(train)>=8 and len(held)>=8
    assert all(not(y<=105<y+64 and x<=105<x+64) for y,x in train|held)
    n=generate_noise(image.shape,w,cal,np.random.default_rng(12))
    assert np.array_equal(n,generate_noise(image.shape,w,cal,np.random.default_rng(12)))
    assert mad(n)==pytest.approx(p['rms'],rel=1e-12)
    assert abs(n.mean())<1e-15
    target=np.mean(periodograms(image,p['heldout_tiles'],64),axis=0)
    actual=np.mean(periodograms(n,list(train|held),64),axis=0)
    d=distance(actual,target)
    assert d['acf_2d_rmse']<.04  # finite-patch estimator, independent held-out field
    assert d['acf_x_lag1']>d['acf_y_lag1']+.1
    # WCS handedness reversal must mirror the full covariance, not lose it.
    w2=w.deepcopy();w2.wcs.cdelt[0]*=-1
    n2=generate_noise(image.shape,w2,cal,np.random.default_rng(12))
    assert np.isfinite(n2).all()
    info['hash']='wrong'
    with pytest.raises(ValueError,match='changed'):
        calibrate(image,w,'train',info,['train'])


def test_sigma_rule_unit_invariance_and_baseline():
    a=np.random.default_rng(9).normal(size=(128,128))
    np.testing.assert_array_equal(normalize_study(a),normalize(a))
    options=dict(mode='noise_referenced',lower_sigma=-1,upper_sigma=10)
    np.testing.assert_allclose(normalize_study(a,options),normalize_study(a*1e-5+7,options),atol=1e-7)
    with pytest.raises(ValueError): normalize_study(a,dict(mode='noise_referenced',lower_sigma=10,upper_sigma=-1))


def test_fov_guard_retention_and_cache(tmp_path):
    a,h,w=reference((256,256)); a[:]=0; a[2:5,2:5]=1
    full,_,meta=reduce_study(a,w)
    assert full.sum()>0 and meta['area_retained']==1
    policy=dict(mode='matched_fov',fov_arcsec=192)
    with pytest.raises(ValueError,match='allow_crop'): reduce_study(a,w,policy=policy)
    policy['allow_crop']=True
    crop,_,meta=reduce_study(a,w,policy=policy)
    assert crop.sum()==0 and meta['area_retained']==.25
    with pytest.raises(ValueError,match='padding'):
        reduce_study(a,w,policy=dict(mode='matched_fov',fov_arcsec=999,allow_crop=True))
    path=tmp_path/'a.fits'; fits.writeto(path,a,h)
    info=dict(cluster_id='a',raw_path=str(path),radio_full_field=True)
    study={**info,'rr_study':dict(fov=policy,normalization=dict(mode='noise_referenced'))}
    assert processed_paths(info)!=processed_paths(study)
    np.testing.assert_array_equal(preprocess(study,'raw')['raw'],crop)


def test_dataset_uses_identical_sigma_rule_for_both_domains(tmp_path):
    from clusterprep.dataset import ClusterDataset
    a,h,w=reference((256,256))
    path=tmp_path/'ref.fits';fits.writeto(path,a,h)
    settings=dict(fov=dict(mode='full_field'),normalization=dict(mode='noise_referenced'))
    info={k:dict(cluster_id=k,raw_path=str(path),labels=label,rr_study=settings)
          for k,label in [('real',['NDE']),('synthetic',['RR'])]}
    ds=ClusterDataset(info,list(info),mode='raw',size=128,task='rr_binary',class_names=['nRR','RR'],include_targets=False,processed_dir=tmp_path/'cache')
    expected=normalize_study(preprocess(info['real'],'raw')['raw'],settings['normalization'])
    for i in range(2):
        value=ds[i]
        tensor=value['raw']
        np.testing.assert_array_equal(tensor.numpy()[0],expected)
    info['real']={**info['real'],'rr_study':dict(normalization=dict(mode='historical'))}
    with pytest.raises(ValueError,match='identical'):
        ClusterDataset(info,list(info),mode='raw',size=128,task='rr_binary',class_names=['nRR','RR'],include_targets=False,processed_dir=tmp_path/'cache')


from test_simulated_rr import study


def test_optin_generator_manifest_dataset_and_resume(study):
    from pathlib import Path
    from clusterprep.prepare_rr_splits import prepare
    from clusterprep.generate_simulated_rr import generate
    from clusterprep.rr_simulated import read_json
    from clusterprep.train_simulated_rr import load_manifest_dataset
    for i,path in enumerate(Path(study['data_dir']).glob('RAW/*/*.fits')):
        image,header,_=reference((512,512),seed=i+100)
        fits.writeto(path,image,header,overwrite=True)
    import shutil
    root=Path(study['data_dir'])
    shutil.copyfile(root/'RAW/RR/RR_0.fits',root/'RAW/RH/RR_0.fits')
    study['generation'].update(noise_model='empirical_psd')
    study['cnn_preprocessing']=dict(fov=dict(mode='full_field'),normalization=dict(mode='noise_referenced'))
    prepare(study)
    manifest_path=generate(study,0)
    manifest=read_json(manifest_path)
    info,_,_=load_manifest_dataset(study,0,'A')
    assert all(v['rr_study']==study['cnn_preprocessing'] for v in info.values())
    for row in manifest['samples']:
        assert row['noise_model']=='empirical_psd'
        assert row['noise_smoothing_sigma_output']==0
        assert row['study_fov_audit']['signal_retained']==pytest.approx(1)
        assert row['noise_calibration']['reference_id']==row['reference_lotss_id']
        with fits.open(row['output_fits_path']) as h:
            assert h[0].header['BUNIT']=='Jy/beam'
            assert h[0].header['CALHASH']==row['noise_calibration']['fingerprint']
    assert read_json(generate(study,0))==manifest
