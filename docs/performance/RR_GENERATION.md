# Simulated RR generation: audit, implementation and Daint validation

This change optimizes generation only. Simulation equations, threshold/amplitude
sampling, spectral conversion, beam, historical noise, empirical PSD estimator,
SNR calibration, preprocessing, leakage audits and training hyperparameters remain
unchanged. No remote job, transfer or training campaign was launched.

## Configuration and execution

In the observation configuration (or the visible/random/hybrid wrapper's top-level
`generation` object), set:

```json
{"generation": {"num_workers": 1, "worker_cache_mb": 128, "progress_every": 10}}
```

Merge these keys into the existing object; retain all existing scientific options.
One worker is the default. Positive integer worker counts are required. Zero cache
budget disables array/calibration/PSD retention; progress zero suppresses console
progress, while diagnostics still update every ten completions. These three
execution controls do not enter the scientific fingerprint. Wrapper overrides
forward only these execution controls, preserving the wrapper's original physical
options. Existing command-line entry points remain unchanged.

Parallel runs use `ProcessPoolExecutor` with **spawn**, one native numerical thread
per process and at most twice the worker count in submitted futures. Serial runs
also use one native thread during generation, restoring thread limits afterwards.
Environment thread controls are restored after parallel generation. Invoke the CLI
or protect Python callers with `if __name__ == '__main__':`; this is necessary for
spawn. This generator is intended for one main-thread invocation per process,
not concurrent threads changing environment variables/global worker context.

The parent defines task order before submission. Seeds still derive from the same
configuration seed, fold and sample ID; all reference/tau/eta/noise streams are
unchanged. Completion order never changes manifest order or sample identities.
Train-only reference pools and empirical calibration checks remain enforced.

## Changes and cache/provenance boundaries

- [generate_simulated_rr.py](../../src/clusterprep/generate_simulated_rr.py): ordered
  process execution, bounded submissions, per-fold writer lock, incremental
  diagnostics, atomic calibration writes, resumable per-sample output and duplicate
  sample-ID rejection. Fresh rows are JSON-canonicalized before immutable manifest
  comparison: this fixes tuple/list calibration-coordinate mismatches on empirical
  regeneration without changing saved values.
- The worker LRU shares a default 128 MiB accounting budget between reference FITS,
  calibrations and mapped PSD square-root factors. Oversized entries are used once
  without retention. Array bytes are exact; small metadata sizes are estimates.
  This is **not** a process RSS cap. Transient simulation arrays, Python imports,
  FFT workspaces and HDF5 caches consume additional memory.
- [empirical_radio_noise.py](../../src/clusterprep/empirical_radio_noise.py): reuse
  deterministic frequency-grid mapping factors, keyed by output shape/Jacobian,
  reference Jacobian, calibration fingerprint and actual power-array digest.
  Noise RNG draws, Hermitian symmetry, DC removal and MAD scaling are unchanged.
  Standalone calls retain uncached behavior; eviction changes performance only.
- [simulated_rr_physics.py](../../src/clusterprep/simulated_rr_physics.py): empirical
  noise no longer computes the unused historical `estimate_rms(reference)`;
  historical noise still does. `load_projection` accepts an optional read-only
  handle while retaining the original call signature and validation behavior.
- Each worker owns at most two read-only HDF5 handles, with an 8 MiB raw chunk-cache
  setting. No handles cross process boundaries. Handles and retained arrays
  are released after serial execution or at worker shutdown. No HDF5 dataset-wide
  cache or scientific data rewrite was introduced.
- [rr_simulated.py](../../src/clusterprep/rr_simulated.py): run-scoped SHA-256 memoization
  keyed by resolved path and device/inode/size/mtime/ctime. Parent preflight hashes
  immutable inputs; workers inherit verified digest records, stat-check each reuse,
  and the parent performs a fresh full digest pass before manifest publication.
  No persistent stat-only trust cache. Output FITS are freshly hashed on write or
  resume. Input mutation is rejected. Separate training/preparation checks remain;
  they are separate trust boundaries, not silently eliminated. JSON writes now use
  unique same-directory temporary files.
- [train_visible_rr.py](../../src/clusterprep/train_visible_rr.py): forwards execution
  controls into the existing generation path. Sampling and training are unchanged.
- [pyproject.toml](../../pyproject.toml): declares the directly used `threadpoolctl`
  dependency (previously available transitively through scikit-learn).
- [test_rr_generation_parallel.py](../../tests/test_rr_generation_parallel.py):
  serial/parallel byte equality, both noise modes, cache equivalence/bounds, checksum
  mutation, skipped historical RMS, invalid controls, lock exclusion, failure and
  resume, cleanup regeneration and BalancedRRSampler index compatibility.
- [benchmark_rr_generation.py](../../hpc/scripts/benchmark_rr_generation.py): fixed
  input/fold worker sweep, refuses existing output directories, compares entire
  manifests including output digests after normalizing only output directory paths.

## Failure, partial generation and lifecycle

An advisory `flock` excludes simultaneous generators in the same fold directory.
Use a filesystem supporting reliable advisory locks and same-filesystem atomic
rename; verify this on the chosen CSCS mount. The final manifest is published only
when all samples, partition coverage and final input hashes pass. Completed samples
have atomic FITS and sidecar files and are reusable after interruption. A FITS with
no sidecar is regenerated; mismatching existing pairs fail closed. Normal exceptions
remove their FITS temporary file; SIGKILL may leave a `.tmp`, overwritten on retry.
JSON/NPZ unique temporary files from a hard kill can be removed after ensuring no
writer is active. Never remove final scientific inputs to recover a generation.

On worker failure, pending futures are cancelled, running samples finish before
pool shutdown and lock release, and status is marked failed. A hard process crash
raises `BrokenProcessPool`. There is no timeout/forced termination of hung filesystem
I/O; scheduler cancellation remains necessary for a hung run. Killing the parent
abruptly can leave children briefly alive: wait for the Slurm step to terminate
before resuming. SIGKILL cannot update status. An earlier valid manifest is retained
on a failed retry; consult status and rerun validation rather than assuming success.

`generation_status.json` records running/complete/failed plus total elapsed time.
`generation_performance.json` records preflight, worker wall time (including startup
and shutdown), final input verification, completion throughput and per-sample worker
PID/time/cache counts/peak RSS. Completion throughput excludes shutdown and final
hashing; benchmark throughput includes both. RSS is each process's lifetime high
water mark, not simultaneous job memory. Summing participating workers' peaks is
only a diagnostic and omits idle workers, parent and shared-page accounting. Consult
Slurm job accounting for production memory measurements.

## Sharing between augmentation campaigns

Augmentation happens in training; changing only training augmentation does not
change generation identity. Sequential campaigns can reuse the **same output_dir
and fold** with `cleanup_simulated_fits: false`. Keep fold registries, selected halo
projections/visibility, train-reference pool, source hashes/paths, seed, realization
count, physical/noise/SNR options, masks and preprocessing/size identical. The
existing immutable generation fingerprint is the compatibility gate; do not bypass
it, copy manifests between roots or edit fingerprints. Training run directories are
managed by the existing experiment runner; retain distinct training configurations.

The cleanup option still deletes generated FITS and preserves sidecars; the next
campaign regenerates and verifies identical samples. Disable it for shared reuse.
The generation lock does not protect a training reader from another campaign's
cleanup: do not run cleanup concurrently with any reader. No shared global cache,
symlink/hardlink ownership or automatic cross-fold sharing was added. Different
folds generally have different reference pools and seeds and must remain separate,
even if the same halo appears. BalancedRRSampler sees the same labels/order and
augmentation-index mapping. Internal CV is not distributed by this change.

## Benchmarks and interpretation

Results below are local synthetic checks, not CSCS throughput predictions. The
fixture has five halos × three projections × five realizations = 75 samples, seed
42, fold 0, 8×8 source maps, approximately 32×32 output FITS and no galleries.
Historical references are 32×32; empirical references are 512×512 with 32-pixel
calibration tiles. Source data are artificial and disposable. Each worker count
uses a fresh output root; OS page caches are not flushed. Trials are single runs,
not statistical estimates. The scientific outputs must match the one-worker run.

Measured on an Apple Silicon Mac, 14 logical CPUs, 24 GiB RAM, Python 3.12.14.
The 24/32-worker runs oversubscribe this host. All twelve runs passed full manifest
comparison (including FITS checksums) against their serial baseline.

| Workers | Historical seconds | FITS/s | Empirical seconds | FITS/s | Active workers historical / empirical |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.959 | 78.23 | 1.665 | 45.05 | 1 / 1 |
| 4 | 3.983 | 18.83 | 4.222 | 17.77 | 4 / 4 |
| 8 | 4.197 | 17.87 | 4.715 | 15.91 | 8 / 8 |
| 12 | 4.670 | 16.06 | 5.724 | 13.10 | 12 / 12 |
| 24 | 17.831 | 4.21 | 23.382 | 3.21 | 10 / 24 |
| 32 | 49.792 | 1.51 | 56.225 | 1.33 | 12 / 20 |

“Active workers” counts PIDs that completed samples. Some spawned workers had no
samples left after startup, especially at 24/32 workers. This is a startup-dominated
sweep of configured pool sizes, not a saturation benchmark. One worker wins on
this fixture; production speedup is unvalidated. Per-process peak RSS among active
workers is recorded in the [machine-readable results](rr_generation_benchmark.json),
along with package versions, source hashes and all unrounded timings. Do not
extrapolate these tiny-image rates or RSS figures to full-size Daint simulations.

## Validation results

- 97 selected regression/integration tests passed in 49.76 s; seven existing warnings
  concerned rare-class stratification and an HDF5 fixture dtype deprecation.
- Two additional targeted tests passed in 3.82 s: actual reference/handle reuse and
  source mutation preventing manifest publication. Total: **99 passing tests**.
- Separate comparisons with the original generator and original `observe` from
  commit `7fa75d00a7305f1d5b5c23f968b3693b820cd53a` passed for both noise models:
  15 samples each, byte-identical FITS, sidecars and manifest.
- Serial versus two-worker regressions compare complete FITS bytes and JSON bytes
  for both noise models, including regeneration and resume. The benchmark also
  checks scientific manifest equality at all six requested worker counts per model.
- `git diff --check` passed. No scientific configuration or original dataset was
  modified. Existing unrelated notebook/configuration/archive changes were retained.

The 97-test selection comprised the parallel-generation tests then present and
`test_simulated_rr`, `test_rr_signal_snr`, `test_visible_rr_integration`,
`test_hybrid_rr_training`, `test_random_rr_selection`, `test_visible_rr_splits`,
`test_radio_noise`, `test_radio_noise_diagnostics`, and `test_rr_experimental`.
The two last-added tests are in the same parallel-generation test module.

```sh
# Local Mac or allocated Daint compute node, inside the target environment:
MPLBACKEND=Agg python -m pytest -q tests/test_rr_generation_parallel.py
```

Exact equality was validated on one Mac runtime. It is not a claim of byte equality
across different CPU architectures, FFT libraries or dependency versions. Repeat
these regressions on the target Linux environment before using parallel generation
for scientific campaigns. CUDA execution is outside this CPU-only generation change
and was not validated here.

## Daint: 40 allocated CPUs

No Daint hardware or representative production FITS were available for measurement.
Use an existing allocation with **one task and 40 CPUs** and the verified target
Python environment. Account, partition, mounts and scheduler allocation options
remain site-specific. Run from the checkout, replacing both absolute placeholders:

```sh
# On the allocated Daint compute node, inside the target environment:
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
srun --ntasks=1 --cpus-per-task=40 python hpc/scripts/benchmark_rr_generation.py \
  --config /VERIFIED/PREPARED_SMALL_OBSERVATION_CONFIG.json \
  --output /VERIFIED/SCRATCH/UNUSED_RR_BENCHMARK_DIRECTORY \
  --fold 0 --experiment A --workers 1 4 8 12 24 32
```

This command performs generation only, no training. Supply an already-prepared,
small standard observation study with frozen splits and representative image sizes,
noise/SNR policy and storage placement. The tool does not silently subset or alter
fold membership. It accepts the base observation configuration, not a visible/hybrid
wrapper; those wrappers retain their normal generation-only CLI and can be measured
with separate target output directories and the same registry. Reserve enough disk
for all six output copies. 32 workers leave eight of the allocated CPUs for overhead;
this is a test point, not a recommended optimum. Set cache budgets based on measured
RSS and node limits. No GPU is needed for generation.

For a reproducible artificial sweep from a local checkout (test dependencies needed):

```sh
# Local Mac or allocated Daint node, inside the installed environment:
python hpc/scripts/benchmark_rr_generation.py --synthetic \
  --noise-model historical --output /ABSOLUTE/NEW/HISTORICAL_BENCHMARK
python hpc/scripts/benchmark_rr_generation.py --synthetic \
  --noise-model empirical_psd --output /ABSOLUTE/NEW/EMPIRICAL_BENCHMARK
```

Remaining bottlenecks: eager package/training imports in spawned processes; repeated
calibration of the same reference in different workers; parent preflight reference
header/image loading; two intentional full input hash passes; large full-field FFTs,
resampling and SNR Monte Carlo; per-sample FITS/JSON metadata traffic on a shared
filesystem. Worker-affinity scheduling, persistent on-disk calibration caches and
lazy package imports are deferred because they introduce more policy, provenance or
structural complexity. Measure representative workloads before pursuing them.

## Follow-up: eviction failure reported on Daint

The initial small-fixture benchmark did not force the default 128 MiB cache to
evict entries. Daint exposed a tuple-unpacking bug: `OrderedDict.popitem()` returns
`(key, (value, size))`, whereas `pop(key)` returns `(value, size)`. Eviction now
explicitly unpacks and subtracts the stored size. Replacement subtracts the previous
size once; hits change recency without changing bytes. Oversized insertions are
skipped, preserving any existing entry with that key. Zero capacity now retains
nothing, including empty arrays/containers. The separate HDF5-handle LRU stores
handles directly and its eviction operation was already correct.

Diagnostics now include cumulative per-worker `cache_evictions`. Regression tests
use a 10-byte unit-test budget and generation budgets of 10,240 bytes (historical
reference cache) or 8,192 bytes (empirical mapped PSD cache), asserting actual
worker evictions and accounted bytes within budget. They cover successive
evictions, hit recency, smaller/equal/larger replacements, oversized replacements,
zero capacity, and fresh serial/two-process generation versus uncached generation.
FITS, sidecars and manifests are byte-identical for both noise models. All **20
cache/generation tests passed in 47.70 s locally**. Repeat the existing pytest
command above on Daint; this follow-up was not executed remotely. The budget bounds
accounted cache storage, not total process RSS. Physics and seeds are unchanged;
the earlier benchmark measurements remain historical records and were not replaced.
