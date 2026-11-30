import pytest
from test_visible_rr_integration import mixed
from clusterprep.train_visible_rr import prepare, load_dataset, run
from clusterprep.generate_simulated_rr import generate
from clusterprep.rr_simulated import read_json


def test_random_selection_real_only_test(mixed):
    mixed.pop('visible_registry')
    mixed['random_selection']=dict(seed=42,halo_count=5,projections_per_halo=2,n_folds=5)
    config,outer,fold=prepare(mixed)
    registry=read_json(mixed['visible_registry'])
    assert len(registry['samples'])==10
    assert all(r['label']==1 and r['annotation']=='Assumed RR positive' for r in registry['samples'])
    assert all(not f['test'] and not f['groups']['test'] for f in registry['folds'])
    assert not fold['halo_test']
    prepare(mixed)
    assert read_json(mixed['visible_registry'])==registry
    assert len({s for f in registry['folds'] for s in f['validation']})==10
    for f in registry['folds']:
        assert not set(f['groups']['train']) & set(f['groups']['validation'])
    generate(config,0,split_bundle=(outer,fold))
    info,splits,manifest=load_dataset(config,outer,fold)
    assert len(manifest['samples'])==10
    assert all(r['visibility']=='weak_positive' for r in manifest['samples'])
    assert {r['split'] for r in manifest['samples']}=={'train','validation'}
    assert all('simulation_group_id' not in info[k] for k in splits[2])
    assert {info[k]['rr_target'] for k in splits[2]}=={0,1}
    mixed['random_selection']['seed']=43
    with pytest.raises(ValueError,match='Existing artifact differs'):
        prepare(mixed)

from test_simulated_rr import study
