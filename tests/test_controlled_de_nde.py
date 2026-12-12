"""Protocol regression tests, including failure cases and full synthetic analysis."""
from pathlib import Path
import copy
import importlib.util
import sys
import json
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from controlled_de_nde import read, write, validate, extend, membership, PARTS, MODELS
from analyse_controlled_de_nde import collect, export

BUNDLE = SCRIPTS.parent / 'configs/controlled_de_nde'


def test_frozen_splits_and_architecture_identity():
    protocol = read(BUNDLE/'protocol.json')
    samples = protocol['samples']
    test = []
    for f in protocol['folds']:
        assert extend(f['pair'], samples, f['seed']) == f['multimodal']
        for mode in ('pair', 'multimodal'):
            expected = {k for k, v in samples.items() if mode == 'multimodal' or v['has_chandra']}
            validate(f[mode], samples, expected)
            for model in MODELS:
                config = read(BUNDLE/f'configs/{model}_{mode}_fold_{f["fold"]}.json')
                assert config['split']['splits'] == [f[mode][p] for p in PARTS]
        for p in PARTS:
            assert {k for k in f['multimodal'][p] if samples[k]['has_chandra']} == set(f['pair'][p])
        test += f['pair']['test']
    assert len(test) == len(set(test)) == 85


def test_augmented_test_parent_rejected():
    protocol = read(BUNDLE/'protocol.json')
    samples = copy.deepcopy(protocol['samples'])
    split = copy.deepcopy(protocol['folds'][0]['multimodal'])
    parent = split['test'][0]
    samples['augmented_alias.fits'] = samples[parent]
    split['train'].append('augmented_alias.fits')
    with pytest.raises(ValueError, match='Parent cluster leakage'):
        validate(split, samples, samples)


def test_cli_passes_explicit_splits(monkeypatch, tmp_path):
    import clusterprep.__main__ as cli
    import clusterprep.training as training
    spec = read(BUNDLE/'configs/cnn_multimodal_fold_0.json')
    spec['output_dir'] = str(tmp_path/'output')
    write(tmp_path/'suite.json', spec)
    monkeypatch.setattr(cli, 'get_data_info_dict', lambda *a, **k: {})
    monkeypatch.setattr(cli, 'radio_coverage', lambda *a: {})
    seen = {}
    def capture(*args, **kwargs):
        seen.update(kwargs)
        return [tmp_path/'fake-run']
    monkeypatch.setattr(training, 'run_experiments', capture)
    cli.main([str(tmp_path/'suite.json')])
    assert seen['splits'] == spec['split']['splits']


@pytest.fixture
def synthetic(tmp_path):
    import pandas as pd
    protocol = read(BUNDLE/'protocol.json')
    root = tmp_path/'synthetic'
    for entry in protocol['runs']:
        folder = root/entry['job_id']
        config = read(BUNDLE/entry['config'])['experiments'][0]
        from clusterprep.models import _list_models_with_scattering
        if config['model'] in _list_models_with_scattering():
            config['use_mixup'] = False
        split = protocol['folds'][entry['fold']][entry['mode']]
        write(folder/'config.json', {'config': config, 'class_names': ['DE', 'NDE'],
                                    'library_source_sha256': protocol['current_library_source_sha256']})
        write(folder/'splits.json', split)
        write(folder/'status.json', {'status': 'completed'})
        rows = []
        for i, key in enumerate(split['test']):
            sample = protocol['samples'][key]
            label = ['DE','NDE'].index(sample['label'])
            pred = label if i % 4 else 1-label
            rows.append(dict(key=key, cluster_id=sample['cluster_id'], label=label, prediction=pred,
                             has_chandra=True, probability_DE=.8 if pred==0 else .2,
                             probability_NDE=.2 if pred==0 else .8))
        pd.DataFrame(rows).to_csv(folder/'test_predictions.csv', index=False)
    return root


def test_full_analysis_exports(synthetic, tmp_path):
    metrics, oof = collect(BUNDLE, [synthetic], tmp_path)
    assert len(metrics) == 60 and len(oof) == 1020
    export(metrics, oof, tmp_path/'analysis')
    assert (tmp_path/'analysis/figure5.pdf').stat().st_size > 1000
    assert 'SimpleCNN' in (tmp_path/'analysis/table4.tex').read_text()
    assert 'p_value' not in (tmp_path/'analysis/summary.csv').read_text()


def test_analysis_rejects_changed_training_partition(synthetic, tmp_path):
    file = synthetic/'cnn_multimodal_fold_0/splits.json'
    splits = read(file)
    splits['train'][0], splits['validation'][0] = splits['validation'][0], splits['train'][0]
    write(file, splits)
    with pytest.raises(ValueError, match='Unexpected training/validation/test membership'):
        collect(BUNDLE, [synthetic], tmp_path)


def test_analysis_rejects_missing_predictions(synthetic, tmp_path):
    import pandas as pd
    file = synthetic/'cnn_pair_fold_0/test_predictions.csv'
    pd.read_csv(file).iloc[:-1].to_csv(file, index=False)
    with pytest.raises(ValueError, match='Test predictions missing'):
        collect(BUNDLE, [synthetic], tmp_path)


def test_analysis_rejects_ambiguous_retry(synthetic, tmp_path):
    import shutil
    shutil.copytree(synthetic/'cnn_pair_fold_0', synthetic/'retry')
    with pytest.raises(ValueError, match='Need exactly one run'):
        collect(BUNDLE, [synthetic], tmp_path)


def test_analysis_rejects_label_change(synthetic, tmp_path):
    import pandas as pd
    file = synthetic/'cnn_pair_fold_0/test_predictions.csv'
    frame = pd.read_csv(file)
    frame.loc[0, 'label'] = 1-frame.loc[0, 'label']
    frame.to_csv(file, index=False)
    with pytest.raises(ValueError, match='Changed test label'):
        collect(BUNDLE, [synthetic], tmp_path)
