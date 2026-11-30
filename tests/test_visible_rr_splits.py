import csv
import pytest
from clusterprep.prepare_visible_rr_splits import collect, make_folds


def save(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader(); writer.writerows(rows)


def sample(**changes):
    return dict(dict(sample_id='S099_Halo001_x', snapshot='S099', halo_id='Halo001', projection='x',
        path='/data/example.hdf5', source_sha256='abc', redshift='0.1',
        annotation='Visible RR', updated_at='2026-01-01T00:00:00+00:00'), **changes)


def test_deduplicates_all_exports(tmp_path):
    save(tmp_path/'selected_projections.csv',[sample()])
    save(tmp_path/'selected_projections_Full.csv',[sample()])
    rows, provenance=collect(tmp_path)
    assert len(rows)==1 and rows[0]['label']==1 and rows[0]['labels']==['RR']
    assert provenance['annotated_occurrences']==2


def test_latest_negative_overrides_old_selected_export(tmp_path):
    save(tmp_path/'selected.csv',[sample(), sample(sample_id='S099_Halo001_y',projection='y')])
    save(tmp_path/'annotations.csv',[dict(sample_id='S099_Halo001_x',annotation='Not visible',updated_at='2026-02-01T00:00:00+00:00')])
    rows,_=collect(tmp_path)
    assert [r['sample_id'] for r in rows]==['S099_Halo001_y']


def test_conflict_rejected(tmp_path):
    save(tmp_path/'a.csv',[sample()]); save(tmp_path/'b.csv',[sample(annotation='Marginal RR')])
    with pytest.raises(ValueError,match='Conflicting annotations'):
        collect(tmp_path)


def test_grouped_folds_fixed_test_complete_and_reproducible():
    rows=[dict(sample_id=f'{snap}_Halo{i:03d}_{axis}',group_id=f'Halo{i:03d}')
          for i in range(20) for snap in ['S050','S099'] for axis in 'xyz']
    folds=make_folds(rows)
    assert folds==make_folds(list(reversed(rows)))
    assert all(f['test']==folds[0]['test'] for f in folds)
    seen_validation=[]
    for f in folds:
        a,b,c=(set(f[k]) for k in ['train','validation','test'])
        ga,gb,gc=(set(f['groups'][k]) for k in ['train','validation','test'])
        assert not (a&b or a&c or b&c or ga&gb or ga&gc or gb&gc)
        assert a|b|c=={r['sample_id'] for r in rows}
        seen_validation.extend(b)
    assert len(seen_validation)==len(set(seen_validation))==len(rows)-len(folds[0]['test'])


def test_too_few_groups():
    with pytest.raises(ValueError,match='Too few'):
        make_folds([dict(sample_id='x',group_id='halo')])


def test_prepare_checks_sources_and_freezes_registry(tmp_path):
    import h5py
    from clusterprep.prepare_visible_rr_splits import prepare
    from clusterprep.rr_simulated import checksum
    source=tmp_path/'RadioMaps_S099.hdf5'
    with h5py.File(source,'w') as handle:
        for i in range(10):
            handle.create_group(f'Halo{i:03d}').create_dataset('maps',shape=(3,2,2))
    annotations=tmp_path/'annotations'; annotations.mkdir()
    rows=[sample(sample_id=f'S099_Halo{i:03d}_x',halo_id=f'Halo{i:03d}',path=str(source),source_sha256=checksum(source)) for i in range(10)]
    save(annotations/'selected.csv',rows)
    output=tmp_path/'splits'
    first=prepare(annotations,output)
    assert first==prepare(annotations,output)
    before=(output/'fold_0_train.csv').read_bytes()
    with pytest.raises(ValueError,match='Existing artifact differs'):
        prepare(annotations,output,seed=43)
    assert (output/'fold_0_train.csv').read_bytes()==before
    with h5py.File(source,'a') as handle:
        handle['Halo000/maps'][0,0,0]=1
    with pytest.raises(ValueError,match='checksum mismatch'):
        prepare(annotations,tmp_path/'other')
