import csv
import json
from pathlib import Path
import numpy as np
import pytest
from clusterprep.rr_visibility import (inventory, mixed_order, annotate, export, write_csv,
                                       evaluate, score, STUDY)


def test_balanced_inventory_replaces_invalid_and_keeps_snapshot_identity(tmp_path):
    import h5py
    for snap in ['S050','S067']:
        with h5py.File(tmp_path/f'RadioMaps_{snap}.h5','w') as f:
            for i in range(4):
                g=f.create_group(f'Halo{i:03d}')
                g.create_dataset('maps',data=np.ones((3,500,500)) if i else np.zeros((2,2)))
                for k,v in {'pxArea':1.,'M_Crit200':1.,'R_Crit200':1.,'extent':[-1,1,-1,1]}.items():
                    g.attrs[k]=v
    config={'snapshots':[{'id':'S050','redshift':1.}]}
    a,discovered,excluded=inventory(tmp_path,config,6,42)
    b,_,_=inventory(tmp_path,config,6,42)
    assert a==b and len(a)==6 and len(excluded)==2
    assert len({r['group_id'] for r in a})==6
    assert sum(r['snapshot']=='S050' for r in a)==3
    assert next(d for d in discovered if d['snapshot']=='S067')['redshift'] is None


def test_quantile_queue_contains_every_candidate():
    rows=[dict(sample_id=str(i),visibility_score=i/100) for i in range(101)]
    result=mixed_order(rows)
    assert len(result)==101 and len({r['sample_id'] for r in result})==101
    assert result==mixed_order(rows)
    assert min(r['visibility_score'] for r in result[:4])<.26
    assert max(r['visibility_score'] for r in result[:4])>.74


def test_annotation_revision_and_strict_export(tmp_path):
    write_csv(tmp_path/'scores.csv',[dict(sample_id=str(i),visibility_score=i/10,group_id='S/H') for i in range(3)])
    write_csv(tmp_path/'annotations.csv',[],['sample_id','annotation','comment','updated_at'])
    with pytest.raises(ValueError, match='annotations required'):
        evaluate(tmp_path)
    annotate(tmp_path,'0','Visible RR','looks extended')
    annotate(tmp_path,'1','Marginal RR')
    read=lambda name:list(csv.DictReader((tmp_path/name).open()))
    assert [r['sample_id'] for r in read('selected_projections.csv')]==['0']
    export(tmp_path,True)
    assert len(read('selected_with_marginal.csv'))==2
    annotate(tmp_path,'0','Not visible','revised')
    assert not read('selected_projections.csv')
    assert len(read('annotations.csv'))==2
    assert len(read('unannotated_candidates.csv'))==1


def test_compact_source_is_uncertain():
    from astropy.wcs import WCS
    signal=np.zeros((128,128));signal[64,64]=1e8
    result=score(signal,np.zeros_like(signal),np.zeros_like(signal),WCS(naxis=2),{},
                 dict(pixel_scale=1.5,pixels_per_beam=18,beam_arcsec=6),42,{})
    assert result['uncertain'] and result['visibility_score']==0


def test_evaluation_handles_singleton_category(tmp_path):
    row=dict(sample_id='one',snapshot='S050',projection='x',visibility_score=.7,
             extended_snr_score=.7,extent_score=.5,morphology_score=.4,cnn_visibility_score=.6)
    write_csv(tmp_path/'scores.csv',[row])
    write_csv(tmp_path/'annotations.csv',[],['sample_id','annotation','comment','updated_at'])
    (tmp_path/'diagnostics').mkdir()
    annotate(tmp_path,'one','Visible RR')
    result=evaluate(tmp_path)
    assert result['reviewed']==1
    assert result['recall_at_threshold']['0.0']==1
    assert result['distributions']['std']['Visible RR'] is None


def test_extended_emission_and_deterministic_score(monkeypatch):
    from astropy.wcs import WCS
    from clusterprep.rr_visibility import normalize_study
    yy,xx=np.mgrid[:128,:128]
    signal=10*np.exp(-((xx-64)**2/35**2+(yy-64)**2/10**2)/2)
    rng=np.random.default_rng(5)
    noise=rng.normal(size=signal.shape)
    tensor=normalize_study(signal+noise,STUDY['normalization'])
    monkeypatch.setattr('clusterprep.rr_visibility.generate_noise',lambda shape,wcs,cal,rng:rng.normal(size=shape))
    args=(signal,noise,tensor,WCS(naxis=2),{},dict(pixel_scale=3.,pixels_per_beam=4.5,beam_arcsec=6.),42,{})
    result=score(*args)
    assert result==score(*args)
    assert result['visibility_score']>.5
    assert result['region_beams']>8
    assert result['cnn_region_pixels']>8


def test_maintenance_migration_is_exact_and_opt_in(tmp_path):
    from clusterprep.rr_visibility import compatible_code
    from clusterprep.rr_simulated import write_json
    old={'files':{'rr_visibility.py':'before'},'packages':{'numpy':'1'}}
    new={'files':{'rr_visibility.py':'after'},'packages':{'numpy':'1'}}
    assert compatible_code(tmp_path,old,old)
    assert not compatible_code(tmp_path,old,new)
    write_json(tmp_path/'provenance'/'maintenance_migration.json',
               dict(generation_code=old,maintenance_code=new))
    assert compatible_code(tmp_path,old,new)
    assert not compatible_code(tmp_path,old,{**new,'packages':{'numpy':'2'}})
    assert not compatible_code(tmp_path,old,{**new,'files':{'rr_visibility.py':'later'}})


def test_calibration_tuple_json_resume(tmp_path):
    from clusterprep.rr_simulated import write_json
    provenance={'calibration_tiles':[(0,64),(64,128)],'rms':.0001}
    canonical=json.loads(json.dumps(provenance))
    p=tmp_path/'calibration.json'
    write_json(p,canonical,immutable=True)
    write_json(p,canonical,immutable=True)
    with pytest.raises(ValueError,match='differs'):
        write_json(p,{**canonical,'rms':.2},immutable=True)
