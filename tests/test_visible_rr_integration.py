import copy
import numpy as np
import pytest
import torch
from test_simulated_rr import study
from clusterprep.rr_simulated import write_json, digest, checksum
from clusterprep.prepare_rr_splits import prepare as prepare_real
from clusterprep.train_visible_rr import prepare, load_dataset, audit_mixed, run
from clusterprep.generate_simulated_rr import generate
from clusterprep.dataset import ClusterDataset
from clusterprep.training import ExperimentConfig
from clusterprep.models import build_model


@pytest.fixture
def mixed(study, tmp_path):
    prepare_real(study)
    rows=[]
    for i in range(5):
        rows.append(dict(sample_id=f'fixture_Halo{i:03d}_x',snapshot='fixture',halo_id=f'Halo{i:03d}',projection='x',
            group_id=f'Halo{i:03d}',label=1,annotation='Visible RR',hdf5_path=study['snapshots'][0]['path'],
            source_sha256=checksum(study['snapshots'][0]['path']),redshift=.2))
    parts={'train':rows[:3],'validation':rows[3:4],'test':rows[4:]}
    fold=dict(fold=0,groups={p:[r['group_id'] for r in rs] for p,rs in parts.items()},
              **{p:[r['sample_id'] for r in rs] for p,rs in parts.items()})
    registry=dict(samples=rows,folds=[fold]);registry['fingerprint']=digest(registry)
    write_json(tmp_path/'registry.json',registry)
    study['cnn_preprocessing']=dict(fov={'mode':'full_field'},normalization={'mode':'noise_referenced','lower_sigma':-1,'upper_sigma':10})
    write_json(tmp_path/'base.json',study)
    options={**study['training'], 'name':'smoke','model':'dual_encoder_cnn','mode':'raw','modalities':['radio'],
             'missing_modality_policy':'required','include_masks':False,'size':32}
    return dict(base_config=str(tmp_path/'base.json'),visible_registry=str(tmp_path/'registry.json'),
                real_split_dir=study['split_dir'],output_dir=str(tmp_path/'mixed'),fold=0,training=options)


def test_mixed_loading_exact_selection_and_single_encoder(mixed):
    config,outer,fold=prepare(mixed)
    generate(config,0,split_bundle=(outer,fold))
    # Reuse cached generated FITS on second invocation.
    generate(config,0,split_bundle=(outer,fold))
    info,splits,manifest=load_dataset(config,outer,fold)
    assert len(manifest['samples'])==5
    assert {r['split'] for r in manifest['samples']}=={'train','validation','test'}
    sim=next(k for k in splits[0] if k.startswith('fixture_'))
    real=next(k for k in splits[0] if not k.startswith('fixture_'))
    kwargs=dict(size=32,mode='raw',augment=False,processed_dir=None,task='rr_binary',candidate_policy='ignore')
    explicit=ClusterDataset(info,[real,sim],['non_RR','RR'],modalities=['radio'],missing_modality_policy='required',include_masks=False,**kwargs)
    historical=ClusterDataset(info,[real,sim],['non_RR','RR'],**kwargs)
    for i in range(2):
        torch.testing.assert_close(explicit[i]['raw'],historical[i]['raw'])
        assert explicit[i]['raw'].shape==(1,32,32)
    cfg=ExperimentConfig(**mixed['training'],task='rr_binary',candidate_policy='ignore')
    model=build_model(cfg,2)
    assert set(model.transfer_modules())=={'radio','head'}
    batch=torch.stack([explicit[i]['raw'] for i in range(2)])
    logits=model(batch);assert logits.shape==(2,2)
    logits.sum().backward()
    from clusterprep.rr_simulated import read_json
    manifest_path = __import__('pathlib').Path(config['output_dir'])/'A/fold_0/manifest.json'
    damaged=copy.deepcopy(manifest)
    damaged['samples'][0]['reference_lotss_id']=fold['test'][0]
    write_json(manifest_path,damaged)
    with pytest.raises(ValueError,match='leakage'):
        load_dataset(config,outer,fold)
    damaged=copy.deepcopy(manifest);damaged['samples'].pop()
    write_json(manifest_path,damaged)
    with pytest.raises(ValueError,match='Missing'):
        load_dataset(config,outer,fold)
    bad=copy.deepcopy(fold);bad['halo_test']=bad['halo_train']
    with pytest.raises(ValueError,match='leakage'):
        audit_mixed(outer,bad)


@pytest.mark.parametrize("evaluate_test", [False, True])
def test_full_training_smoke(mixed, evaluate_test):
    torch.set_num_threads(1)
    result=run(mixed,evaluate_test=evaluate_test)
    assert (result/'best.pt').exists()
    assert (result/'validation_predictions.json').exists()
    assert (result/'test_predictions.json').exists() == evaluate_test
    assert (result/'validation_domain_metrics.json').exists()
    assert (result/'test_domain_metrics.json').exists() == evaluate_test


def test_real_only_evaluation_after_training(mixed):
    from clusterprep.train_visible_rr import evaluate_real
    from clusterprep.rr_simulated import read_json
    torch.set_num_threads(1)
    result=run(mixed)
    checkpoint_hash=checksum(result/'best.pt')
    report=read_json(evaluate_real(result))
    assert report['domain']=='held-out real observations only'
    assert report['predictions']
    assert all(not p['key'].startswith('fixture_') for p in report['predictions'])
    assert report['metrics']['counts']['RR'] > 0
    assert report['metrics']['counts']['nRR'] > 0
    assert checksum(result/'best.pt')==checkpoint_hash


def test_historical_device_override_preserves_saved_files(mixed, tmp_path):
    """Emulate a saved Mac checkpoint and evaluate on CPU into a new directory."""
    from clusterprep.train_visible_rr import evaluate_real
    from clusterprep.rr_simulated import read_json
    torch.set_num_threads(1)
    result=run(mixed)
    metadata=read_json(result/'config.json')
    metadata['config']['device']='mps'
    write_json(result/'config.json',metadata)
    payload=torch.load(result/'best.pt',map_location='cpu',weights_only=True)
    payload['config']['device']='mps'
    torch.save(payload,result/'best.pt')
    before={name:checksum(result/name) for name in ('best.pt','config.json','splits.json')}
    output=tmp_path/'separate-evaluation.json'
    assert evaluate_real(result,device='cpu',output=output)==output
    assert read_json(output)['predictions']
    assert before=={name:checksum(result/name) for name in before}
