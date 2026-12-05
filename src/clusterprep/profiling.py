"""Opt-in measurements. No CUDA synchronization, sampling or files when disabled.

Stage timing deliberately serializes CUDA; use wall mode for throughput and trace
mode for overlap analysis. Nested durations must never be summed as wall time.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import csv
from functools import wraps
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

_ACTIVE = ContextVar('clusterprep_profile', default=None)


def current():
    session = _ACTIVE.get()
    # A forked DataLoader must never synchronize the parent's CUDA context.
    return session if session is not None and session.pid == os.getpid() else None


def scope(name):
    session = current()
    return session.span(name) if session is not None else nullcontext()


def timed(name):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            session = current()
            if session is None:
                return function(*args, **kwargs)
            with session.span(name):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def metadata(device='auto'):
    import torch
    from .hpc import environment
    result = environment(device)
    try:
        from .paths import project_root
        checkout = Path(__file__).resolve().parents[2]
        if not (checkout / '.git').exists():
            checkout = project_root()
        result['git_commit'] = subprocess.check_output(
            ['git', '-C', str(checkout), 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
        result['git_dirty'] = bool(subprocess.check_output(
            ['git', '-C', str(checkout), 'status', '--porcelain'], text=True))
    except (OSError, subprocess.CalledProcessError):
        result['git_commit'] = os.environ.get('CLUSTERPREP_GIT_COMMIT')
    result.update(cpu=platform.processor(), cpu_count=os.cpu_count(),
                  torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                  slurm={k: v for k, v in os.environ.items() if k.startswith('SLURM_')},
                  execution_environment={k: os.environ.get(k) for k in (
                      'CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                      'MKL_NUM_THREADS', 'UENV_VIEW', 'CLUSTERPREP_PATHS')},
                  numerical=dict(dtype=str(torch.get_default_dtype()),
                                 matmul_precision=torch.get_float32_matmul_precision(),
                                 matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                                 cudnn_tf32=torch.backends.cudnn.allow_tf32,
                                 cudnn_benchmark=torch.backends.cudnn.benchmark,
                                 deterministic=torch.are_deterministic_algorithms_enabled()))
    return result


class Session:
    def __init__(self, output, device='cpu', level='basic', *, benchmark=None):
        import torch
        if level not in ('wall', 'basic', 'timings', 'trace'):
            raise ValueError('profile level: wall, basic, timings or trace')
        self.output = Path(output)
        self.device = torch.device(device)
        self.level, self.benchmark = level, benchmark
        self.pid = os.getpid()
        self.rows = []
        self.trace = None
        self.epoch = -1
        self.batch = -1
        self.phase = 'initialization'
        self.scaler = torch.amp.GradScaler('cuda') if (benchmark or {}).get('precision') == 'fp16' else None

    def sync(self):
        import torch
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        elif self.device.type == 'mps':
            torch.mps.synchronize()

    def __enter__(self):
        try:
            return self._enter()
        except BaseException:
            if hasattr(self, 'stream'):
                self.stream.close()
            if hasattr(self, 'token'):
                _ACTIVE.reset(self.token)
            raise

    def _enter(self):
        import torch
        self.output.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter()
        self.cpu_started = time.process_time()
        self.token = _ACTIVE.set(self)
        self.stream = (self.output / 'events.jsonl').open('x', buffering=1)
        if self.device.type == 'cuda':
            was_initialized = torch.cuda.is_initialized()
            started = time.perf_counter()
            torch.cuda.init()
            self.sync()
            self.record('cuda_initialization', time.perf_counter() - started, already_initialized=was_initialized)
            torch.cuda.reset_peak_memory_stats(self.device)
        self.info = metadata(str(self.device))
        (self.output / 'environment.json').write_text(json.dumps(self.info, indent=2))
        if self.level == 'trace':
            activities = [torch.profiler.ProfilerActivity.CPU]
            if self.device.type == 'cuda':
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.trace = torch.profiler.profile(activities=activities,
                schedule=torch.profiler.schedule(wait=0, warmup=1, active=3, repeat=1),
                on_trace_ready=torch.profiler.tensorboard_trace_handler(str(self.output / 'traces')),
                record_shapes=True, profile_memory=True)
            self.trace.__enter__()
        return self

    def record(self, name, seconds, **extra):
        row = dict(name=name, seconds=seconds, epoch=self.epoch, batch=self.batch,
                   phase=self.phase, **extra)
        self.rows.append(row)
        self.stream.write(json.dumps(row) + '\n')

    @contextmanager
    def span(self, name):
        if self.level in ('wall', 'basic') and name not in ('epoch', 'initialization', 'datasets', 'checkpoint', 'cuda_initialization'):
            yield
            return
        import torch
        # This is synchronized host wall time, not kernel-only CUDA event time.
        if self.level == 'timings':
            self.sync()
        started = time.perf_counter()
        with torch.profiler.record_function(name) if self.trace is not None else nullcontext():
            try:
                yield
            finally:
                if self.level == 'timings':
                    self.sync()
                self.record(name, time.perf_counter() - started)

    def batches(self, loader, training):
        """Time iterator waits and end-to-end batches; preserve sampler and RNG order."""
        self.phase = 'train' if training else 'validation'
        with self.span('loader_startup'):
            iterator = iter(loader)
        options = self.benchmark or {}
        limit = options.get('max_batches', len(loader))
        warmup = options.get('warmup', 0) if self.epoch == 0 else 0
        retained = None
        for index in range(min(len(loader), limit)):
            self.batch = index
            if self.level != 'wall':
                self.sync()
            started = time.perf_counter()
            with self.span('batch_load'):
                try:
                    batch = next(iterator) if retained is None else retained
                except StopIteration:
                    break
            if options.get('synthetic') and retained is None:
                # Shape-correct random inputs, generated outside the measured model region.
                from .training_core import _map_tensors, move_batch_to_device
                batch = {key: (_map_tensors(value, lambda t: torch_random(t))
                               if key not in ('label', 'label_mask', 'key', 'cluster_id', 'resolution_metadata') else value)
                         for key, value in batch.items()}
                retained = move_batch_to_device(batch, self.device)
                batch = retained
                self.sync()
                started = time.perf_counter()
            yield batch
            if self.level != 'wall':
                self.sync()
            seconds = time.perf_counter() - started
            bucket = 'first_batch' if self.epoch == 0 and index == 0 else ('warmup' if index < warmup else 'steady')
            self.record('batch_host' if self.level == 'wall' else 'batch_wall', seconds, bucket=bucket, samples=len(batch['label']),
                        samples_per_second=len(batch['label']) / seconds,
                        batches_per_second=1 / seconds, **self.resources())
            if self.trace is not None:
                self.trace.step()
        self.batch = -1

    def autocast(self):
        import torch
        precision = (self.benchmark or {}).get('precision')
        if precision in ('bf16', 'fp16'):
            return torch.autocast('cuda', dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)
        return nullcontext()

    def resources(self):
        import torch
        usage = resource.getrusage(resource.RUSAGE_SELF)
        result = {'peak_rss_bytes': usage.ru_maxrss * (1 if sys.platform == 'darwin' else 1024),
                  'process_cpu_seconds': time.process_time() - self.cpu_started,
                  'process_cpu_percent': 100 * (time.process_time() - self.cpu_started) / max(time.perf_counter() - self.started, 1e-9),
                  'gpu_allocated_bytes': None, 'gpu_reserved_bytes': None,
                  'gpu_utilization_percent': None}
        if self.device.type == 'cuda':
            result.update(gpu_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                          gpu_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
        return result

    def __exit__(self, typ, value, traceback):
        try:
            if self.trace is not None:
                self.trace.__exit__(typ, value, traceback)
            self.record('total_wall', time.perf_counter() - self.started, **self.resources())
            self.stream.close()
            keys = sorted({key for row in self.rows for key in row})
            with (self.output / 'timings.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=keys)
                writer.writeheader()
                writer.writerows(self.rows)
            (self.output / 'profile.json').write_text(json.dumps(dict(
                level=self.level, error=str(value) if value else None, events=self.rows,
                timing_semantics='Nested scopes; timings serializes accelerators; trace scopes are CPU launch time. Batch wall synchronizes every batch.',
                worker_timing='Sample/augmentation scopes cover num_workers=0 only; worker waits included in batch_load.',
                gpu_utilization='See external nvidia-smi sampler; null means unavailable.'), indent=2))
        finally:
            _ACTIVE.reset(self.token)


def torch_random(tensor):
    import torch
    return torch.randn_like(tensor) if tensor.is_floating_point() else tensor.clone()
