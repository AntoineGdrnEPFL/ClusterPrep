"""One-node independent jobs. Dry-run plans first; never split internal CV.

Slurm exclusively assigns one GPU/CPU slice per child step. The controller never
initializes CUDA. Results are append-only and each retry uses a fresh attempt.
"""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid


def validate_plan(plan):
    ids = [entry['id'] for entry in plan['jobs']]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('Unique, nonempty job IDs required')
    if not 1 <= plan['slots'] <= 4:
        raise ValueError('slots must be 1..4')
    if type(plan['cpus_per_run']) is not int or plan['cpus_per_run'] < 1:
        raise ValueError('Positive cpus_per_run required')
    if not plan['memory_per_run']:
        raise ValueError('Explicit measured per-run RAM limit required')
    for job in plan['jobs']:
        if job['kind'] not in ('train', 'benchmark') or job['seconds'] <= 0:
            raise ValueError('Each job needs kind and positive time budget')
        if not job['id'].replace('-', '').replace('_', '').isalnum():
            raise ValueError('Job IDs must be safe names')
        source = Path(job['config']).read_bytes()
        digest = hashlib.sha256(source).hexdigest()
        if job.get('source_sha256', digest) != digest:
            raise ValueError('Configuration changed since campaign preparation')
        job['source_sha256'] = digest
        spec = json.loads(source)
        from .hpc import schema
        if schema(spec) != 'suite':
            raise ValueError('Queue requires suite configurations; RR entry points remain available through hpc run')
        if len(spec['experiments']) != 1:
            raise ValueError('One experiment per queue item required')
        if any(o.get('cross_validation') and o['cross_validation'].get('enabled', True) for o in spec['experiments']):
            raise ValueError('Internal CV cannot be distributed as independent jobs')
    return plan


def step_command(plan, job_path, output):
    return ['srun', '--exclusive', '--exact', '--nodes=1', '--ntasks=1', '--gpus-per-task=1',
            '--cpus-per-task=' + str(plan['cpus_per_run']), '--mem=' + str(plan['memory_per_run']),
            '--cpu-bind=cores', plan['python'], '-u', '-m', 'clusterprep.hpc', 'worker',
            str(job_path), '--output', str(output)]


def execute(command, timeout, log, env=None):
    """Kill the entire local srun group on timeout; Slurm tears down its job step."""
    start = time.monotonic()
    with Path(log).open('x') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
            status = 'completed' if code == 0 else 'failed'
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code, status = process.returncode, 'timeout'
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=10)
            raise
    return dict(status=status, returncode=code, seconds=time.monotonic() - start)


def remaining_budget(requested):
    """Never trust a fresh 30-min timer inside an older interactive allocation."""
    end = os.environ.get('SLURM_JOB_END_TIME')
    if end is None and os.environ.get('SLURM_JOB_ID'):
        response = subprocess.check_output(['squeue', '-h', '-j', os.environ['SLURM_JOB_ID'], '-o', '%e'], text=True).strip()
        from datetime import datetime
        try:
            end = str(datetime.fromisoformat(response).timestamp())
        except ValueError as exc:
            raise RuntimeError('Cannot determine allocation end; set verified SLURM_JOB_END_TIME') from exc
    return min(requested, float(end) - time.time()) if end is not None else requested


def scheduler_accounting():
    """Best-effort read-only accounting; unavailable data remains explicit null."""
    result = dict(queue_wait_seconds=None, eligible_wait_seconds=None)
    try:
        raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', os.environ['SLURM_JOB_ID'],
                                       '--format=Submit,Eligible,Start'], text=True, timeout=3).strip().splitlines()[0]
        from datetime import datetime
        submitted, eligible, started = [datetime.fromisoformat(v) for v in raw.split('|')[:3]]
        result.update(queue_wait_seconds=(started-submitted).total_seconds(),
                      eligible_wait_seconds=(started-eligible).total_seconds(),
                      scheduler_submit=submitted.isoformat(), scheduler_start=started.isoformat())
    except (OSError, subprocess.SubprocessError, ValueError, IndexError, KeyError):
        result['accounting_note'] = 'sacct not available yet; collect after allocation completion'
    return result


def run_queue(plan, output, *, retry_failed=None, dry_run=False):
    validate_plan(plan)
    output = Path(output).resolve()
    jobs = plan['jobs']
    if retry_failed:
        previous = json.loads(Path(retry_failed).read_text())
        failed = {r['id'] for r in previous['jobs'] if r['status'] in ('failed', 'timeout', 'not_started')}
        jobs = [job for job in jobs if job['id'] in failed]
    if dry_run:
        return {'jobs': [{'id': j['id'], 'command': step_command(plan, output / (j['id'] + '.json'), output / j['id'])} for j in jobs]}
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Queue execution requires an allocated compute node; use --dry-run on login/Mac')
    output.mkdir(parents=True, exist_ok=False)
    accounting = scheduler_accounting()
    started = time.monotonic()
    deadline = started + remaining_budget(plan['budget_seconds']) - 30
    results = {job['id']: dict(id=job['id'], status='not_started') for job in jobs}
    (output / 'plan.json').write_text(json.dumps(plan, indent=2))
    (output / 'summary.json').write_text(json.dumps({'jobs': list(results.values())}, indent=2))
    def work(job):
        # This check runs when a free GPU/CPU slot becomes available, not at submission.
        if time.monotonic() + job['seconds'] + 15 > deadline:
            return dict(id=job['id'], status='not_started', reason='insufficient allocation time')
        path = output / (job['id'] + '.json')
        path.write_text(json.dumps(job, indent=2))
        destination = output / job['id']
        command = step_command(plan, path, destination)
        env = dict(os.environ)
        threads = int(job.get('options', {}).get('threads', 1))
        authored = json.loads(Path(job['config']).read_text())['experiments'][0]
        workers = int(job.get('options', {}).get('overrides', {}).get('num_workers', authored.get('num_workers', 0)))
        if threads + workers > plan['cpus_per_run']:
            return dict(id=job['id'], status='failed', reason='threads + workers exceeds CPU slice')
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[name] = str(threads)
        try:
            result = execute(command, job['seconds'], output / (job['id'] + '.log'), env)
        except Exception as exc:
            result = dict(status='failed', error=str(exc), seconds=0)
        return dict(id=job['id'], command=command, output=str(destination), **result)
    with ThreadPoolExecutor(max_workers=plan['slots']) as pool:
        futures = [pool.submit(work, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            results[result['id']] = result
            with (output / 'progress.jsonl').open('a') as stream:
                stream.write(json.dumps(result) + '\n')
            elapsed = time.monotonic() - started
            sample_count = 0
            for finished in results.values():
                if finished['status'] != 'completed':
                    continue
                for metrics in (output / finished['id']).glob('benchmark/repeat-*/profile/profile.json'):
                    sample_count += sum(r.get('samples', 0) for r in json.loads(metrics.read_text())['events'] if r['name'] == 'train_wall')
            summary = dict(jobs=list(results.values()), wall_seconds=elapsed,
                           completed_training_samples=sample_count,
                           training_samples_per_node_second=sample_count / elapsed,
                           completed_runs_per_hour=3600 * sum(r['status'] == 'completed' for r in results.values()) / elapsed,
                           **accounting, queue_wait_source='sacct Submit/Start; execution wall includes srun step startup')
            temp = output / 'summary.tmp'
            temp.write_text(json.dumps(summary, indent=2))
            temp.replace(output / 'summary.json')
            with (output / 'summary.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=['id', 'status', 'returncode', 'seconds', 'output', 'reason', 'error'], extrasaction='ignore')
                writer.writeheader()
                writer.writerows(results.values())
    return summary if results else {'jobs': []}


def worker(job_path, output):
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURM_STEP_ID'):
        raise RuntimeError('Worker must execute inside an srun compute step')
    import torch
    visible = torch.cuda.device_count()
    if visible != 1:
        raise RuntimeError(f'Expected exactly one visible GPU, found {visible}; aborting before training')
    torch.cuda.set_device(0)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from .profiling import metadata
    info = metadata()
    info['gpu_uuid'] = str(getattr(torch.cuda.get_device_properties(0), 'uuid', 'unavailable'))
    (output / 'assignment.json').write_text(json.dumps(info, indent=2))
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(output / 'compiler-cache')
    os.environ['TRITON_CACHE_DIR'] = str(output / 'triton-cache')
    # Independent monitoring; nvidia-smi may be absent, unavailable metrics stay null.
    sampler = None
    monitor = (output / 'gpu.csv').open('x')
    try:
        try:
            sampler = subprocess.Popen(['nvidia-smi', '--query-gpu=timestamp,uuid,utilization.gpu,memory.used',
                                        '--format=csv', '--loop=1'], stdout=monitor, stderr=subprocess.DEVNULL)
        except OSError:
            pass
        job = json.loads(Path(job_path).read_text())
        source = Path(job['config']).read_bytes()
        if hashlib.sha256(source).hexdigest() != job['source_sha256']:
            raise ValueError('Configuration changed after plan preparation')
        (output / 'request.json').write_text(json.dumps(job, indent=2))
        if job['kind'] == 'benchmark':
            from .benchmark import run
            run(job['config'], output / 'benchmark', device='cuda', **job.get('options', {}))
        else:
            from .benchmark import isolated_paths
            from .paths import resolve_config
            from .__main__ import main
            # Private caches prevent races across workers, even on a cold first launch.
            with isolated_paths(output):
                spec = resolve_config(json.loads(Path(job['config']).read_text()), config_path=job['config'])
                spec['output_dir'] = str(output / 'runs')
                overrides = job.get('options', {}).get('overrides', {})
                from .benchmark import OVERRIDES
                if set(overrides) - OVERRIDES:
                    raise ValueError('Unknown execution overrides')
                for item in spec['experiments']:
                    item.update(overrides)
                    item['device'] = 'cuda'
                torch.set_num_threads(int(job.get('options', {}).get('threads', 1)))
                derived = output / 'config.json'
                derived.write_text(json.dumps(spec, indent=2))
                main([str(derived)])
    finally:
        if sampler is not None:
            sampler.terminate()
            sampler.wait(timeout=10)
        monitor.close()


def launch(args):
    """Build a reviewable sbatch command; submit only with the explicit flag."""
    if args.mode == 'campaign':
        campaign = json.loads(Path(args.configs[0]).read_text())
        jobs = campaign['jobs']
        for entry in jobs:
            entry['config'] = str((Path(args.configs[0]).resolve().parent / entry['config']).resolve())
    else:
        configs = [str(p.resolve()) for p in args.configs]
        if args.mode == 'folds':
            configs = [str(p.resolve()) for p in sorted(args.configs[0].glob('fold_*.json'))]
        jobs = [dict(id=f'run-{i:03d}', config=config, kind='benchmark' if args.mode == 'benchmark' else 'train',
                     seconds=args.seconds_per_run, options=json.loads(args.options)) for i, config in enumerate(configs)]
    benchmark = all(job['kind'] == 'benchmark' for job in jobs)
    if args.partition == 'debug' and not benchmark:
        raise ValueError('debug is reserved for benchmarks/tests, not scientific training')
    if args.partition == 'debug' and args.budget_seconds > 1800:
        raise ValueError('Daint debug limit is 1800 seconds')
    output = args.output.resolve()
    plan = validate_plan(dict(jobs=jobs, slots=args.slots, cpus_per_run=args.cpus_per_run,
                             memory_per_run=args.memory_per_run, python=args.python,
                             budget_seconds=args.budget_seconds))
    plan_path = output / 'plan.json'
    command = ['sbatch', '--account=' + args.account, '--partition=' + args.partition,
               '--nodes=1', '--exclusive', '--mem=0', '--ntasks=' + str(args.slots), '--gpus-per-task=1',
               '--cpus-per-task=' + str(args.cpus_per_run), '--time=' + str((args.budget_seconds + 59) // 60),
               '--uenv=' + args.uenv, '--view=' + args.view, '--uenv-passthrough=ignore',
               '--output=' + str(output / 'slurm-%j.log'), str(args.script.resolve()),
               args.python, str(plan_path), str(output / ('attempt-' + uuid.uuid4().hex[:8]))]
    if args.prepare or args.submit:
        output.mkdir(parents=True, exist_ok=False)
        plan_path.write_text(json.dumps(plan, indent=2))
        (output / 'sbatch.txt').write_text(shlex.join(command) + '\n')
    result = dict(plan=plan, command=command, shell=shlex.join(command), prepared=args.prepare or args.submit)
    if args.submit:
        result['submission'] = subprocess.check_output(command, text=True).strip()
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    q = sub.add_parser('worker'); q.add_argument('job', type=Path); q.add_argument('--output', type=Path, required=True)
    q = sub.add_parser('campaign'); q.add_argument('plan', type=Path); q.add_argument('--output', type=Path, required=True)
    q.add_argument('--retry-failed', type=Path); q.add_argument('--dry-run', action='store_true')
    q = sub.add_parser('launch')
    q.add_argument('mode', choices=('single', 'benchmark', 'campaign', 'folds', 'parallel'))
    q.add_argument('configs', type=Path, nargs='+')
    q.add_argument('--output', type=Path, required=True)
    q.add_argument('--script', type=Path, required=True)
    q.add_argument('--python', default=sys.executable)
    q.add_argument('--account', default='c39'); q.add_argument('--partition', default='debug')
    q.add_argument('--uenv', default='pytorch/v2.14.1:v1'); q.add_argument('--view', required=True)
    q.add_argument('--slots', type=int, default=1); q.add_argument('--cpus-per-run', type=int, required=True)
    q.add_argument('--memory-per-run', required=True)
    q.add_argument('--budget-seconds', type=int, default=1800)
    q.add_argument('--seconds-per-run', type=int, default=240)
    q.add_argument('--options', default='{}', help='JSON options for benchmark or production execution')
    q.add_argument('--prepare', action='store_true'); q.add_argument('--submit', action='store_true')
    q.add_argument('--dry-run', action='store_true', help='Default: print plan and sbatch command only')
    args = p.parse_args(argv)
    if args.action == 'worker':
        worker(args.job, args.output); return
    if args.action == 'campaign':
        result = run_queue(json.loads(args.plan.read_text()), args.output, retry_failed=args.retry_failed, dry_run=args.dry_run)
    else:
        if args.dry_run and (args.prepare or args.submit):
            p.error('--dry-run cannot be combined with --prepare/--submit')
        result = launch(args)
    print(json.dumps(result, indent=2))
    if args.action == 'campaign' and any(r.get('status') in ('failed', 'timeout') for r in result['jobs']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
