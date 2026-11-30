from collections import Counter
from clusterprep.rr_visibility_round import select_new


def test_new_records_balanced_disjoint_deterministic():
    rows=[dict(snapshot=s,halo_id=f'Halo{i:03d}') for i in range(10) for s in ['S050','S067','S072']]
    excluded={('S050','Halo000'),('S067','Halo001'),('S072','Halo002')}
    selected=select_new(rows,excluded,8)
    assert len(selected)==8
    assert not {(r['snapshot'],r['halo_id']) for r in selected} & excluded
    assert Counter(r['snapshot'] for r in selected)=={'S050':3,'S067':3,'S072':2}
    assert selected==select_new(rows,excluded,8)


def test_snapshot_identity_and_exhaustion():
    rows=[dict(snapshot='S050',halo_id='Halo000'),dict(snapshot='S067',halo_id='Halo000')]
    assert select_new(rows,{('S050','Halo000')},100)==[rows[1]]
    assert select_new(rows+rows,set(),100)==rows


def test_prepared_round_resumes_and_rejects_changed_exclusions(tmp_path,monkeypatch):
    import copy,json,pytest
    from clusterprep.rr_visibility_round import prepare
    from clusterprep.rr_visibility import write_csv
    base=tmp_path/'base.json';base.write_text('{}')
    prior=tmp_path/'prior.csv'
    write_csv(prior,[dict(snapshot='S050',halo_id='Halo000')])
    config={'snapshots':[{'id':'S050','path':'unused.h5','redshift':1.}]}
    monkeypatch.setattr('clusterprep.rr_visibility_round.load_config',lambda p:copy.deepcopy(config))
    rows=[dict(snapshot='S050',halo_id=f'Halo{i:03d}') for i in range(4)]
    monkeypatch.setattr('clusterprep.rr_visibility_round.inventory',lambda *a:(rows,[],[]))
    root=tmp_path/'round2'
    first=prepare(base,tmp_path,root,[prior],2,42)
    assert first==prepare(base,tmp_path,root,[prior],2,42)
    chosen=json.loads((root/'inventory.json').read_text())['selected']
    assert [r['halo_id'] for r in chosen]==['Halo001','Halo002']
    write_csv(prior,[dict(snapshot='S050',halo_id='Halo003')])
    with pytest.raises(ValueError,match='inputs or saved inventory changed'):
        prepare(base,tmp_path,root,[prior],2,42)
