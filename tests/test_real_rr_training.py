import copy
from pathlib import Path
import pytest
import torch
from astropy.io import fits
from test_simulated_rr import study, reference
from clusterprep.train_real_rr import prepare, run
from clusterprep.train_visible_rr import evaluate_real
from clusterprep.rr_simulated import read_json
from clusterprep import analysis as a


@pytest.fixture
def real_settings(study,tmp_path):
    # Enough confirmed positives for a held-out test plus five stratified folds.
    for i in range(2,12):
        image,header,_=reference(seed=100+i)
        fits.writeto(Path(study['data_dir'])/'RAW/RR'/f'RR_{i}.fits',image,header)
    return dict(data_dir=study['data_dir'],split_dir=str(tmp_path/'real_splits'),output_dir=str(tmp_path/'real_runs'),
        seed=42,n_folds=5,test_fraction=.2,fold=0,
        cnn_preprocessing=dict(fov={'mode':'full_field'},normalization={'mode':'noise_referenced','lower_sigma':-1,'upper_sigma':10}),
        training={**study['training'],'name':'real_smoke','model':'dual_encoder_cnn','mode':'raw','size':32,
            'modalities':['radio'],'missing_modality_policy':'required','include_masks':False})


def test_real_only_split_integrity(real_settings):
    registry=prepare(real_settings)
    assert registry==prepare(real_settings)
    test=set(registry['folds'][0]['test']); validation=[]
    for fold in registry['folds']:
        assert set(fold['test'])==test
        parts=[set(fold[p]) for p in ('train','validation','test')]
        assert not any(parts[i]&parts[j] for i,j in ((0,1),(0,2),(1,2)))
        for ids in parts:
            assert {registry['samples'][k]['rr_target'] for k in ids}=={0,1}
        validation+=fold['validation']
    assert len(validation)==len(set(validation))
    assert set(validation)==set(registry['samples'])-test
    assert all('simulation_group_id' not in row for row in registry['samples'].values())
    assert all('cRR' not in row['labels'] for row in registry['samples'].values())
    changed=copy.deepcopy(real_settings);changed['seed']=43
    with pytest.raises(ValueError,match='Existing artifact differs'):
        prepare(changed)


def test_real_training_evaluation_and_analysis(real_settings):
    torch.set_num_threads(1)
    result=run(real_settings)
    assert (result/'best.pt').exists()
    assert not (result/'test_predictions.json').exists()
    report=read_json(evaluate_real(result))
    assert report['metrics']['counts']['RR']>0 and report['metrics']['counts']['nRR']>0
    parsed=a.load_run(result)
    assert parsed.fold==0
    assert len(parsed.predictions['test'])==len(report['predictions'])
    assert 'validation' in parsed.predictions
    scores=a.metrics_table([parsed],'test','all')
    assert len(scores)==1 and scores.accuracy.notna().all()
