"""X-ray-only models, online scattering, and full training/checkpoint lifecycle."""
import csv
import json

import numpy as np
import pytest
import torch
from astropy.io import fits
from astropy.wcs import WCS

from clusterprep.dataset import ClusterDataset
from clusterprep.models import build_model
from clusterprep.training import ExperimentConfig, _inputs, run_experiment


@pytest.fixture(autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def config_for(name, masks=True, **kwargs):
    if 'ssn' in name:
        pytest.importorskip('kymatio')
    return ExperimentConfig(
        name='xray_' + name, model=name, task='de_nde', mode='pair',
        modalities=['xray'], include_masks=masks, missing_modality_policy='required',
        size=16, model_params={'L': 2} if 'ssn' in name else {}, **kwargs,
    )


@pytest.mark.parametrize('name', ['dual_ssn', 'dual_encoder_ssn', 'dual_encoder_cnn'])
@pytest.mark.parametrize('masks', [True, False])
def test_xray_forward_backward_reload(name, masks):
    config = config_for(name, masks)
    model = build_model(config, 2)
    assert set(model.transfer_modules()) == {'xray', 'head'}
    assert getattr(model, 'radio_encoder', None) is None
    assert not getattr(model, 'uses_precomputed_scattering', False)
    x = torch.rand(2, 1 + masks, 16, 16)
    if masks:
        x[:, 1] = 1
    inputs = _inputs({'image': x}, 'pair', model)
    logits = model(inputs)
    assert logits.shape == (2, 2)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in model.transfer_modules()['xray'].parameters())
    restored = build_model(config, 2).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x), restored(x))
        if 'ssn' in name:
            encoder = model.transfer_modules()['xray']
            torch.testing.assert_close(model(x), model(x, encoder.scattering(x)))


@pytest.mark.parametrize('name', ['dual_encoder_cnn', 'dual_encoder_ssn'])
@pytest.mark.parametrize('use_mask,use_coverage', [(True, True), (False, True), (True, False), (False, False)])
def test_xray_missing_coverage(name, use_mask, use_coverage):
    from dataclasses import replace
    config = config_for(name)
    config = replace(config, model_params={**config.model_params, 'use_mask': use_mask,
                                          'use_coverage': use_coverage})
    model = build_model(config, 2).eval()
    x = torch.rand(2, 2, 16, 16)
    x[:, 1] = 0
    changed = x.clone()
    changed[:, 0] += 10
    with torch.no_grad():
        torch.testing.assert_close(model(x), model(changed))


@pytest.mark.parametrize('name', ['dual_ssn', 'dual_encoder_ssn', 'dual_encoder_cnn'])
def test_xray_training_predictions_and_radio_independence(name, tmp_path):
    config = config_for(name, epochs=1, batch_size=2, device='cpu', augment=True,
                        processed_dir=str(tmp_path / 'processed'), verbose=False,
                        normalization={'xray': {'method': 'standard', 'scope': 'train'}})
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [180, 45]
    wcs.wcs.crpix = [8, 8]
    wcs.wcs.cdelt = [-.01, .01]
    info = {}
    rng = np.random.default_rng(42)
    for i in range(7):
        raw, xray = tmp_path / f'radio{i}.fits', tmp_path / f'xray{i}.fits'
        for path in (raw, xray):
            fits.PrimaryHDU(rng.random((16, 16)).astype('float32'), wcs.to_header()).writeto(path)
        info[str(i)] = dict(cluster_id=str(i), raw_path=str(raw),
                            chandra_path=str(xray) if i < 6 else None,
                            **{'class': 'DE' if i % 2 == 0 else 'NDE'})
    splits = (['0', '1', '6'], ['2', '3'], ['4', '5'])
    run = run_experiment(info, config, tmp_path / 'runs', splits=splits)
    saved_config = ExperimentConfig(**json.loads((run / 'config.json').read_text())['config'])
    restored = build_model(saved_config, 2).eval()
    restored.load_state_dict(torch.load(run / 'best.pt', weights_only=True)['model_state_dict'], strict=True)
    dataset = ClusterDataset(info, ['4', '5', '6'], ['DE', 'NDE'], mode='pair',
                             modalities=['xray'], missing_modality_policy='required', size=16,
                             processed_dir=None, normalization=saved_config.normalization,
                             normalization_bounds=saved_config.normalization_bounds)
    assert len(dataset) == 2
    with (run / 'test_predictions.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    sample = dataset[0]
    assert 'raw' not in sample
    with torch.no_grad():
        proba = restored(sample['image'][None]).softmax(1)[0]
    np.testing.assert_allclose(proba.numpy(), [float(rows[0]['probability_DE']),
                                              float(rows[0]['probability_NDE'])], atol=1e-6)
    # Radio supplies the grid only; changing its intensities must not change the input.
    with fits.open(info['4']['raw_path'], mode='update') as hdus:
        hdus[0].data[:] = 999
    torch.testing.assert_close(sample['image'], dataset[0]['image'])
    assert not (run / 'scattering.json').exists()
