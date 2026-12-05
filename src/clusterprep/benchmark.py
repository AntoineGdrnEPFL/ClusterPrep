"""Short computational experiments using the original suite discovery and Trainer."""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import time

from .paths import profile, resolve_config
from .profiling import Session

OVERRIDES = {'num_workers', 'batch_size', 'use_compile', 'compile_mode',
             'persistent_workers', 'prefetch_factor', 'pin_memory', 'non_blocking'}


def derive(config, output, overrides, device):
    """Only execution/batch overrides accepted; authored inputs remain byte-identical."""
    from .hpc import schema
    original = json.loads(Path(config).read_text())
    if schema(original) != 'suite':
        raise ValueError('Short benchmarks currently require a suite configuration (including matched/transfer suites)')
    if len(original['experiments']) != 1:
        raise ValueError('Benchmark one experiment per config; use a campaign for multiple configs')
    unknown = set(overrides) - OVERRIDES
    if unknown:
        raise ValueError(f'Unsupported benchmark overrides: {sorted(unknown)}')
    spec = resolve_config(original, config_path=config)
    for item in spec['experiments']:
        if item.get('cross_validation', {}).get('enabled', True) if item.get('cross_validation') else False:
            raise ValueError('Select an independent fold, not internal cross-validation')
        if item.get('training_phases') or isinstance(item.get('transfer'), dict) and item['transfer'].get('phases'):
            raise ValueError('Phased transfer benchmarks require a selected phase; production Trainer remains supported')
        item.update(overrides)
        item.update(device=device, verbose=False)
    spec['output_dir'] = str(Path(output).resolve() / 'runs')
    return spec


@contextmanager
def isolated_paths(output, cache=None):
    """Retain input relocation, isolate ALL writable roles from scientific outputs."""
    output = Path(output).resolve()
    source = profile()
    source.setdefault('roots', {})
    for role in ('processed', 'scattering', 'caches'):
        source['roots'][role] = str((Path(cache) if cache else output / 'cache') / role)
    source['roots']['outputs'] = str(output / 'runs')
    source['roots']['logs'] = str(output / 'logs')
    path = output / 'paths.json'
    path.write_text(json.dumps(source, indent=2))
    previous = os.environ.get('CLUSTERPREP_PATHS')
    os.environ['CLUSTERPREP_PATHS'] = str(path)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop('CLUSTERPREP_PATHS', None)
        else:
            os.environ['CLUSTERPREP_PATHS'] = previous


def measure_trainer(trainer, loaders, run_dir, session):
    """Bounded training prefix. Never tune thresholds or evaluate the held-out test."""
    import torch
    if trainer.optimizer is None:
        raise ValueError('Phased transfer requires a phase-specific benchmark; no optimizer selected')
    options = session.benchmark
    if options['epochs'] > trainer.config.epochs:
        raise ValueError('Benchmark epochs cannot exceed the original scheduler horizon')
    session.record('initialization', time.perf_counter() - session.started)
    trainer.select_last = True  # Benchmark checkpoint only; no model selection claim.
    history = []
    for epoch in range(options['epochs']):
        session.epoch = epoch
        session.sync()
        start = time.perf_counter()
        with session.span('epoch'):
            train_started = time.perf_counter()
            train = trainer.train_one_epoch(loaders[0])
            session.sync()
            train_seconds = time.perf_counter() - train_started
            batches = [r for r in session.rows if r['epoch'] == epoch and r['phase'] == 'train' and r['name'] in ('batch_wall', 'batch_host')]
            session.record('train_wall', train_seconds, samples=sum(r['samples'] for r in batches),
                           batches=len(batches), samples_per_second=sum(r['samples'] for r in batches) / train_seconds,
                           batches_per_second=len(batches) / train_seconds)
            validation_started = time.perf_counter()
            validation = trainer.evaluate(loaders[1])[0] if len(loaders[1]) else None
            session.sync()
            session.record('validation_wall', time.perf_counter() - validation_started)
            with session.span('checkpoint'):
                checkpoint = trainer._checkpoint(epoch + 1, None)
                checkpoint.update(selection='benchmark_prefix', scientific_result=False)
                torch.save(checkpoint, run_dir / 'benchmark-checkpoint.pt')
        session.sync()
        record = dict(epoch=epoch, seconds=time.perf_counter() - start,
                      train=train[0] if isinstance(train, tuple) else train, validation=validation)
        history.append(record)
        # Incremental durable records survive timeouts; never named production history.
        with (run_dir / 'benchmark-history.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
    (run_dir / 'status.json').write_text(json.dumps({'status': 'benchmark_complete', 'scientific_result': False}))


def summary(profiles):
    values = []
    for path in profiles:
        rows = json.loads(Path(path).read_text())['events']
        wall = [r for r in rows if r['name'] == 'train_wall' and r['epoch'] > 0]
        if wall:
            values.append(sum(r['seconds'] for r in wall) / sum(r['batches'] for r in wall))
            continue
        steady = [r for r in rows if r['name'] == 'batch_wall' and r['phase'] == 'train' and r['bucket'] == 'steady']
        if steady:
            values.append(sum(r['seconds'] for r in steady) / len(steady))
    return dict(repetitions_with_steady_batches=len(values), mean_batch_seconds=statistics.mean(values) if values else None,
                median_batch_seconds=statistics.median(values) if values else None,
                stdev_batch_seconds=statistics.stdev(values) if len(values) > 1 else None,
                repetition_batch_seconds=values)


def run(config, output, *, device='cpu', epochs=2, max_batches=10, warmup=2,
        repeats=3, overrides=None, level='basic', synthetic=False, threads=1, cache_state='cold', precision='baseline'):
    from .devices import resolve_device
    from .__main__ import main as train_main
    import torch
    for name, value in dict(epochs=epochs, max_batches=max_batches, repeats=repeats, threads=threads).items():
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if type(warmup) is not int or not 0 <= warmup < max_batches:
        raise ValueError('warmup must be nonnegative and less than max_batches')
    if cache_state not in ('cold', 'warm'):
        raise ValueError('cache_state must be cold or warm')
    device = str(resolve_device(device))
    if precision not in ('baseline', 'fp32', 'tf32', 'bf16', 'fp16'):
        raise ValueError('Unknown precision')
    if precision != 'baseline' and not device.startswith('cuda'):
        raise ValueError('Precision experiments require CUDA; baseline preserves CPU/MPS settings')
    if precision == 'bf16' and not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 unsupported by the selected GPU')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = Path(config).resolve()
    options = dict(epochs=epochs, max_batches=max_batches, warmup=warmup, synthetic=synthetic, precision=precision)
    provenance = dict(source=str(config), source_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                      original=json.loads(config.read_text()), overrides=overrides or {}, options=options,
                      device=device, threads=threads, cache_state=cache_state, repeats=repeats,
                      scientific_result=False, precision=precision)
    (output / 'request.json').write_text(json.dumps(provenance, indent=2))
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    profiles = []
    previous_numeric = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    if precision != 'baseline':
        torch.backends.cuda.matmul.allow_tf32 = precision == 'tf32'
        torch.backends.cudnn.allow_tf32 = precision == 'tf32'
    try:
        for repeat in range(repeats):
            destination = output / f'repeat-{repeat:02d}'
            destination.mkdir()
            # Warm means a private disk cache reused across repetitions, never OS page-cache flushing.
            cache = output / 'warm-cache' if cache_state == 'warm' else destination / 'cache'
            with isolated_paths(destination, cache), Session(destination / 'profile', device, level, benchmark=options) as session:
                spec = derive(config, destination, overrides or {}, device)
                derived = destination / 'config.json'
                derived.write_text(json.dumps(spec, indent=2))
                train_main([str(derived)])
            profiles.append(destination / 'profile/profile.json')
            (output / 'summary.json').write_text(json.dumps(summary(profiles), indent=2))
    finally:
        torch.set_num_threads(previous_threads)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = previous_numeric
    return output


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cpu')
    for name, default in (('epochs', 2), ('max-batches', 10), ('warmup', 2), ('repeats', 3), ('threads', 1)):
        p.add_argument('--' + name, type=int, default=default)
    p.add_argument('--overrides', default='{}', help='JSON execution overrides; no silent changes')
    p.add_argument('--profile', choices=('wall', 'basic', 'timings', 'trace'), default='basic')
    p.add_argument('--precision', choices=('baseline', 'fp32', 'tf32', 'bf16', 'fp16'), default='baseline')
    p.add_argument('--synthetic', action='store_true')
    p.add_argument('--cache-state', choices=('cold', 'warm'), default='cold')
    args = p.parse_args(argv)
    print(run(args.config, args.output, device=args.device, epochs=args.epochs, max_batches=args.max_batches,
              warmup=args.warmup, repeats=args.repeats, overrides=json.loads(args.overrides),
              level=args.profile, synthetic=args.synthetic, threads=args.threads, cache_state=args.cache_state, precision=args.precision))


if __name__ == '__main__':
    main()
