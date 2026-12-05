import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
import torch
from astropy.io import fits
from astropy.wcs import WCS

from clusterprep.benchmark import derive, run
from clusterprep.hpc_campaign import execute, remaining_budget, run_queue, step_command, validate_plan
from clusterprep.profiling import Session, current, timed
from clusterprep.training import ExperimentConfig
from clusterprep.training_core import loader_options, move_batch_to_device


@pytest.fixture
def suite(tmp_path):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crval = [180, 45]
    wcs.wcs.crpix = [4, 4]
    wcs.wcs.cdelt = [-.01, .01]
    rng = np.random.default_rng(4)
    for label in ('DE', 'NDE'):
        folder = tmp_path / 'data/RAW' / label
        folder.mkdir(parents=True)
        for i in range(10):
            fits.PrimaryHDU(rng.normal(size=(32, 32)).astype(np.float32), wcs.to_header()).writeto(folder / f'{label}{i}.fits')
    spec = dict(data_dir=str(tmp_path / 'data'), output_dir=str(tmp_path / 'historical'),
                split=dict(test_size=.2, val_size=.2, split_seed=42),
                experiments=[dict(name='tiny', mode='raw', model='cnn', size=16, width=2,
                                  epochs=10, batch_size=2, augment=True, cache=True,
                                  use_compile=False, device='cpu', processed_dir=str(tmp_path / 'processed'))])
    config = tmp_path / 'suite.json'
    config.write_text(json.dumps(spec))
    return config


def test_disabled_profile_and_reset(tmp_path):
    @timed('example')
    def function():
        return current()
    assert function() is None
    with Session(tmp_path / 'profile') as session:
        assert function() is session
    assert function() is None
    assert (tmp_path / 'profile/timings.csv').is_file()


def test_exception_profile_flush(tmp_path):
    with pytest.raises(RuntimeError):
        with Session(tmp_path / 'profile', level='timings') as session:
            with session.span('fault'):
                raise RuntimeError('test')
    data = json.loads((tmp_path / 'profile/profile.json').read_text())
    assert data['error'] == 'test'
    assert any(row['name'] == 'fault' for row in data['events'])
    assert current() is None


def test_loader_defaults_and_overrides():
    config = ExperimentConfig(name="test", use_compile=False)
    assert loader_options(config, 'cpu') == dict(num_workers=0, persistent_workers=False, pin_memory=False)
    assert loader_options(config, 'cuda')['pin_memory']
    config = ExperimentConfig(name="test", num_workers=2, prefetch_factor=3, persistent_workers=False, pin_memory=False)
    assert loader_options(config, 'cuda')['prefetch_factor'] == 3
    with pytest.raises(ValueError, match='require'):
        loader_options(ExperimentConfig(name="test", prefetch_factor=2), 'cpu')
    batch = {'raw': torch.ones(2, 1), 'resolution_metadata': {'x': torch.ones(1, dtype=torch.float64)}}
    assert torch.equal(move_batch_to_device(batch, 'cpu', non_blocking=False)['raw'], batch['raw'])
    assert move_batch_to_device(batch, 'cpu')['resolution_metadata'] is batch['resolution_metadata']


def test_derivation_preserves_science(suite, tmp_path):
    original = suite.read_bytes()
    spec = derive(suite, tmp_path / 'out', {'num_workers': 2}, 'cpu')
    assert spec['split'] == json.loads(original)['split']
    assert spec['experiments'][0]['epochs'] == 10
    assert spec['experiments'][0]['augment'] is True
    assert suite.read_bytes() == original
    with pytest.raises(ValueError, match='Unsupported'):
        derive(suite, tmp_path, {'learning_rate': 1}, 'cpu')
    original_spec = json.loads(original)
    original_spec['experiments'][0]['cross_validation'] = {'enabled': True}
    suite.write_text(json.dumps(original_spec))
    with pytest.raises(ValueError, match='internal'):
        derive(suite, tmp_path, {}, 'cpu')


def test_real_pipeline_benchmark(suite, tmp_path, monkeypatch):
    original = suite.read_bytes()
    monkeypatch.chdir('/tmp')
    output = run(suite, tmp_path / 'bench', epochs=2, max_batches=2, warmup=1, repeats=1, level='timings')
    assert suite.read_bytes() == original
    assert not (tmp_path / 'historical').exists()
    assert not (tmp_path / 'processed').exists()
    profile = json.loads((output / 'repeat-00/profile/profile.json').read_text())
    names = {row['name'] for row in profile['events']}
    assert {'datasets', 'augmentation', 'forward', 'loss', 'backward', 'optimizer', 'batch_metrics', 'checkpoint', 'metrics'} <= names
    train_batches = [r for r in profile['events'] if r['name'] == 'batch_wall' and r['phase'] == 'train']
    assert len(train_batches) == 4
    assert train_batches[0]['bucket'] == 'first_batch'
    assert train_batches[-1]['bucket'] == 'steady'
    splits = list(output.rglob('splits.json'))
    assert len(splits) == 1
    assert len(json.loads(splits[0].read_text())['test']) > 0
    assert not list(output.rglob('metrics.json'))  # No scientific test evaluation.
    with pytest.raises(FileExistsError):
        run(suite, output)


def test_synthetic_same_architecture(suite, tmp_path):
    output = run(suite, tmp_path / 'synthetic', epochs=1, max_batches=2, warmup=1, repeats=1, synthetic=True)
    assert json.loads((output / 'request.json').read_text())['options']['synthetic']
    assert list(output.rglob('benchmark-checkpoint.pt'))


def plan_for(suite):
    return dict(slots=2, cpus_per_run=4, memory_per_run='4G', python=sys.executable, budget_seconds=600,
                jobs=[dict(id=f'fold-{i}', config=str(suite), kind='benchmark', seconds=20) for i in range(3)])


def test_step_gpu_and_dry_run(suite, tmp_path):
    plan = plan_for(suite)
    preview = run_queue(plan, tmp_path / 'absent', dry_run=True)
    assert len(preview['jobs']) == 3
    assert not (tmp_path / 'absent').exists()
    command = preview['jobs'][0]['command']
    assert '--gpus-per-task=1' in command and '--exclusive' in command and '--ntasks=1' in command
    assert '--cpus-per-task=4' in command
    plan['jobs'][0]['id'] = '../escape'
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_queue_failure_retry_deadline(suite, tmp_path, monkeypatch):
    from clusterprep import hpc_campaign
    plan = plan_for(suite)
    monkeypatch.setenv('SLURM_JOB_ID', 'mock')
    monkeypatch.setenv('SLURM_JOB_END_TIME', str(time.time() + 600))
    def fake(command, timeout, log, env):
        assert env['OMP_NUM_THREADS'] == '1'
        return dict(status='failed' if 'fold-1.log' in str(log) else 'completed', returncode=1, seconds=.01)
    monkeypatch.setattr(hpc_campaign, 'execute', fake)
    result = run_queue(plan, tmp_path / 'queue')
    assert len(result['jobs']) == 3
    retry = run_queue(plan, tmp_path / 'retry', retry_failed=tmp_path / 'queue/summary.json', dry_run=True)
    assert [r['id'] for r in retry['jobs']] == ['fold-1']
    monkeypatch.setenv('SLURM_JOB_END_TIME', str(time.time() + 35))
    result = run_queue(plan, tmp_path / 'short')
    assert all(r['status'] == 'not_started' for r in result['jobs'])


def test_timeout_and_error(tmp_path):
    result = execute([sys.executable, '-c', 'import time; time.sleep(10)'], .05, tmp_path / 'timeout.log')
    assert result['status'] == 'timeout'
    result = execute([sys.executable, '-c', 'raise SystemExit(7)'], 5, tmp_path / 'error.log')
    assert result['status'] == 'failed' and result['returncode'] == 7


def test_gpu_worker_fails_closed(tmp_path, monkeypatch):
    from clusterprep.hpc_campaign import worker
    monkeypatch.setenv('SLURM_JOB_ID', 'mock')
    monkeypatch.setenv('SLURM_STEP_ID', 'mock')
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 4)
    with pytest.raises(RuntimeError, match='exactly one'):
        worker(tmp_path / 'none', tmp_path / 'output')
    assert not (tmp_path / 'output').exists()


def test_wall_mode_no_per_batch_sync(tmp_path, monkeypatch):
    with Session(tmp_path / 'wall', level='wall', benchmark=dict(max_batches=2, warmup=1)) as session:
        calls = []
        monkeypatch.setattr(session, 'sync', lambda: calls.append(True))
        batches = list(session.batches([{'label': torch.zeros(2)}] * 2, True))
        assert len(batches) == 2 and calls == []
    rows = json.loads((tmp_path / 'wall/profile.json').read_text())['events']
    assert sum(r['name'] == 'batch_host' for r in rows) == 2


def test_precision_guard_and_config_drift(suite, tmp_path):
    with pytest.raises(ValueError, match='CUDA'):
        run(suite, tmp_path / 'precision', precision='bf16')
    assert not (tmp_path / 'precision').exists()
    plan = validate_plan(plan_for(suite))
    suite.write_text(suite.read_text() + ' ')
    with pytest.raises(ValueError, match='changed'):
        validate_plan(plan)


def test_launch_preview_and_prepare(suite, tmp_path, capsys):
    from clusterprep.hpc_campaign import main
    args = ['launch', 'benchmark', str(suite), '--output', str(tmp_path / 'launch'),
            '--script', str(tmp_path / 'script.sbatch'), '--view', 'VERIFIED_VIEW',
            '--cpus-per-run', '4', '--memory-per-run', '4G']
    main(args)
    result = json.loads(capsys.readouterr().out)
    assert result['prepared'] is False and not (tmp_path / 'launch').exists()
    assert '--partition=debug' in result['command']
    assert '--uenv=pytorch/v2.14.1:v1' in result['command']
    main(args + ['--prepare'])
    assert (tmp_path / 'launch/plan.json').exists()
    assert (tmp_path / 'launch/sbatch.txt').exists()
    with pytest.raises(ValueError, match='debug'):
        main([arg if arg != 'benchmark' else 'single' for arg in args])


def test_profile_preserves_exact_cpu_updates(tmp_path):
    from clusterprep.training import Trainer
    from torch.utils.data import DataLoader
    config = ExperimentConfig(name='exact', mode='raw', task='de_nde', epochs=10,
                              use_compile=False, use_mixup=False, verbose=False)
    batch = [{'raw': torch.full((1, 4, 4), float(i)), 'label': i % 2} for i in range(4)]
    def train(output=None):
        torch.manual_seed(10)
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16, 2))
        trainer = Trainer(model, config, ('DE', 'NDE'), [2, 2], device='cpu', steps_per_epoch=2)
        if output:
            with Session(output, level='timings'):
                metrics = trainer.train_one_epoch(DataLoader(batch, batch_size=2))[0]
        else:
            metrics = trainer.train_one_epoch(DataLoader(batch, batch_size=2))[0]
        return model.state_dict(), metrics
    state, metrics = train()
    profiled, profiled_metrics = train(tmp_path / 'exact')
    assert metrics == profiled_metrics
    for key in state:
        assert torch.equal(state[key], profiled[key])


def test_failed_session_entry_restores_context(tmp_path):
    output = tmp_path / 'occupied'
    output.mkdir()
    (output / 'events.jsonl').write_text('preserve')
    with pytest.raises(FileExistsError):
        with Session(output):
            pass
    assert current() is None
    assert (output / 'events.jsonl').read_text() == 'preserve'


def test_scheduler_accounting(monkeypatch):
    from clusterprep.hpc_campaign import scheduler_accounting
    monkeypatch.setenv('SLURM_JOB_ID', 'mock')
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **k: '2026-12-05T10:00:00|2026-12-05T10:05:00|2026-12-05T11:00:00\n')
    result = scheduler_accounting()
    assert result['queue_wait_seconds'] == 3600
    assert result['eligible_wait_seconds'] == 3300


def test_multimodal_two_worker_benchmark(suite, tmp_path, monkeypatch):
    # macOS Unix-domain socket limits: the agent's long TMPDIR breaks torch_shm_manager.
    # This is test-process setup, not a change to Dataset or production behavior.
    if sys.platform == 'darwin':
        monkeypatch.setenv('TMPDIR', '/tmp')
    spec = json.loads(suite.read_text())
    spec['experiments'][0].update(mode='multimodal', model='dual_encoder_cnn', modalities=['radio'],
                                  model_params={'fusion_hidden_dim': 4})
    suite.write_text(json.dumps(spec))
    output = run(suite, tmp_path / 'workers', epochs=1, max_batches=2, warmup=1, repeats=1,
                 overrides={'num_workers': 2, 'persistent_workers': False}, level='wall')
    rows = json.loads((output / 'repeat-00/profile/profile.json').read_text())['events']
    assert sum(r['name'] == 'batch_host' and r['phase'] == 'train' for r in rows) == 2
    assert not (tmp_path / 'processed').exists()
    assert not list(output.rglob('.building-*'))


def test_cpu_profiler_trace(tmp_path):
    with Session(tmp_path / 'trace', level='trace') as session:
        for batch in session.batches([{'label': torch.zeros(2)}] * 5, True):
            with session.span('test_forward'):
                torch.ones(4, 4) @ torch.ones(4, 4)
    assert list((tmp_path / 'trace/traces').glob('*.pt.trace.json'))
