"""Benchmark a fixed prepared study; fresh output directories, no training.

Run from a checkout with clusterprep installed. Input config and frozen splits
are read-only. Use a dedicated output directory: existing runs are refused.
"""
import argparse
import copy
import json
import time
from pathlib import Path
from clusterprep.generate_simulated_rr import generate
from clusterprep.rr_simulated import load_config, read_json, write_json


def benchmark(config, output, workers, fold=0, experiment='A'):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    results, baseline = [], None
    for count in workers:
        target = output / f'workers_{count}'
        if target.exists():
            raise FileExistsError(f'Refusing a warm/resumed benchmark: {target}')
        selected = copy.deepcopy(config)
        selected['output_dir'] = str(target)
        selected.setdefault('generation', {}).update(num_workers=count, progress_every=10)
        started = time.perf_counter()
        path = generate(selected, fold, experiment)
        elapsed = time.perf_counter()-started
        manifest = read_json(path)
        for row in manifest['samples']:
            # Output location is the only expected difference between runs.
            row['output_fits_path'] = Path(row['output_fits_path']).name
        if baseline is None:
            baseline = manifest
        if manifest != baseline:
            raise AssertionError(f'Scientific output differs for {count} workers')
        performance = read_json(path.parent/'generation_performance.json')
        peaks = {}
        for sample in performance['samples']:
            peaks[sample['pid']] = max(peaks.get(sample['pid'], 0), sample['peak_rss_bytes'])
        results.append(dict(workers=count, active_workers=len(peaks), samples=len(manifest['samples']),
            wall_seconds=elapsed, samples_per_second=len(manifest['samples'])/elapsed,
            max_worker_peak_rss_bytes=max(peaks.values()),
            sum_worker_peaks_bytes=sum(peaks.values()), identical=True))
        write_json(output/'benchmark.json', results)
        print(json.dumps(results[-1]), flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--config')
    source.add_argument('--synthetic', action='store_true', help='Create the fixed 75-sample test fixture')
    parser.add_argument('--noise-model', choices=['historical', 'empirical_psd'], default='historical',
                        help='Synthetic fixture only; real configs retain their noise model')
    parser.add_argument('--output', required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--experiment', default='A', choices=['A','B','C'])
    parser.add_argument('--workers', type=int, nargs='+', default=[1,4,8,12,24,32])
    args = parser.parse_args()
    if args.synthetic:
        import sys
        from astropy.io import fits
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tests'))
        from test_simulated_rr import study, reference
        from clusterprep.prepare_rr_splits import prepare
        fixture = Path(args.output).resolve() / 'fixture'
        fixture.mkdir(parents=True, exist_ok=False)
        config = study.__wrapped__(fixture)
        config['generation']['realizations'] = 5
        if args.noise_model == 'empirical_psd':
            for path in sorted(Path(config['data_dir']).rglob('*.fits')):
                image, header, _ = reference((512, 512), sum(path.name.encode()))
                fits.writeto(path, image, header, overwrite=True)
            config['generation'].update(noise_model='empirical_psd', empirical_patch_side=32)
        prepare(config)
        write_json(fixture/'config.json', config)
    else:
        config = load_config(args.config)
    benchmark(config, args.output, args.workers, args.fold, args.experiment)
