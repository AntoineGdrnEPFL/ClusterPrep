import copy
from pathlib import Path
import pytest
import torch
from test_simulated_rr import study
from test_visible_rr_integration import mixed
from test_real_rr_training import real_settings
from clusterprep.train_real_rr import prepare as prepare_real
from clusterprep.train_visible_rr import prepare, run, evaluate_real, audit_mixed
from clusterprep.rr_simulated import read_json
from clusterprep import analysis as a


def test_hybrid_end_to_end(mixed,real_settings):
    torch.set_num_threads(1)
    real=prepare_real(real_settings)
    mixed.pop('visible_registry');mixed.pop('real_split_dir')
    mixed['real_registry']=str(Path(real_settings['split_dir'])/'registry.json')
    mixed['random_selection']=dict(seed=42,halo_count=5,projections_per_halo=1,n_folds=5)
    config,outer,fold=prepare(mixed)
    for partition in ('train','validation','test'):
        assert fold[partition]==real['folds'][0][partition]
        assert {outer['real_samples'][k]['rr_target'] for k in fold[partition]}=={0,1}
    assert not fold['halo_test']
    assert fold['halo_train'] and fold['halo_validation']
    assert all(outer['real_samples'][k]['rr_target']==0 for k in fold['reference_pool'])
    assert set(fold['reference_pool']) < set(fold['train'])
    bad=copy.deepcopy(fold)
    bad['reference_pool'].append(next(k for k in fold['train'] if outer['real_samples'][k]['rr_target']==1))
    with pytest.raises(ValueError,match='references'):
        audit_mixed(outer,bad)
    bad=copy.deepcopy(fold);bad['test'][0]=bad['train'][0]
    with pytest.raises(ValueError,match='leakage'):
        audit_mixed(outer,bad)
    result=run(mixed)
    saved=read_json(result/'splits.json')
    for partition in ('train','validation'):
        samples=[saved['samples'][k] for k in saved[partition]]
        assert any('simulation_group_id' in r for r in samples)
        assert {r['rr_target'] for r in samples if 'simulation_group_id' not in r}=={0,1}
    report=read_json(evaluate_real(result))
    assert {p['key'] for p in report['predictions']}==set(real['folds'][0]['test'])
    assert all(not p['key'].startswith('fixture_') for p in report['predictions'])
    parsed=a.load_run(result)
    assert parsed.fold==0 and len(parsed.predictions['test'])==len(fold['test'])
