# Phase 4 — sequential Daint validation and operation

Read the [audit](../docs/performance/PHASE4_AUDIT.md) and
[implementation/validation report](../docs/performance/PHASE4_REPORT.md) first.
This procedure extends the successful Phase 3 deployment. No commands below were
executed remotely during implementation. Shell blocks use Bash. `REPLACE_...`
values must be verified, not copied literally. Original configurations and inputs
stay unchanged. Debug is for short measurements only; training uses normal.

## 1. Review and install the update

**Mac, repository checkout:** inspect only this task's changes; preserve the
unrelated notebook and private archives. No automatic commit or push is performed.

```bash
git status --short
git diff -- src/clusterprep hpc/DEPLOYMENT.md
git diff --check
```

Review the [file inventory](../docs/performance/PHASE4_REPORT.md#changed-files).
Use your established code delivery procedure; do not repeat the scientific data
transfer. Reports/runtime paths can be private; review before publishing.

**Daint login, in the already validated software environment:** use the existing
venv, matching uenv and mounts; do not create an unrelated torch installation.
Verify actual checkout, interpreter and profile locations from your Phase 3 run.

```bash
export DEPLOY_ROOT="$HOME/clusterprep-deployment"
export WORK_ROOT="$SCRATCH/clusterprep"
export REPO='REPLACE_ABSOLUTE_UPDATED_GIT_CHECKOUT'
export PYTHON_BIN='REPLACE_ABSOLUTE_VALIDATED_VENV_PYTHON'
export CLUSTERPREP_PATHS='REPLACE_ABSOLUTE_VALIDATED_TARGET_PROFILE'
export CLUSTERPREP_PROJECT_ROOT='REPLACE_EXACT_PROJECT_ROOT_FROM_PROFILE'
export UENV_VIEW='REPLACE_VIEW_USED_BY_SUCCESSFUL_PILOT'
export CPUS_PER_RUN='REPLACE_VERIFIED_INTEGER_CPU_BUDGET'
export MEMORY_PER_RUN='REPLACE_MEASURED_PER_PROCESS_RAM_LIMIT_WITH_SLURM_UNIT'
export CLUSTERPREP_GIT_COMMIT="$(git -C "$REPO" rev-parse HEAD)"
uenv image inspect pytorch/v2.14.1:v1
"$PYTHON_BIN" -m pip install --no-deps "$REPO"
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" -m pip freeze > "$DEPLOY_ROOT/phase4-target-freeze.txt"
"$PYTHON_BIN" -m clusterprep.hpc benchmark --help
"$PYTHON_BIN" -m clusterprep.hpc launch --help
```

Installation may run only in the place allowed by your existing site procedure.
No benchmark on a login node. View and venv are intentionally not guessed. Use
`uenv start` only interactively; scripts use Slurm's `--uenv/--view`. Consult the
[current uenv integration](https://docs.cscs.ch/software/uenv/using/).
CPU budget must cover main torch threads plus workers (the workers=8 campaign
needs at least 9 allocated CPUs/run). Four simultaneous slices must fit the node;
RAM must cover datasets, worker replicas, prefetch, model, optimizer and parent.
Inspect `lscpu`, `scontrol show job`, measured RSS and filesystem quotas on-node.

## 2. First allocation and one-GPU gate

**Daint login, outside an active uenv shell (or use explicit passthrough as below):**

```bash
salloc --account=c39 --partition=debug --nodes=1 --exclusive --mem=0 \
  --ntasks=4 --gpus-per-task=1 --cpus-per-task="$CPUS_PER_RUN" \
  --time=00:30:00 --uenv=pytorch/v2.14.1:v1 --view="$UENV_VIEW" \
  --uenv-passthrough=ignore
```

**Inside that allocation, execute compute through `srun`:**

```bash
srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task="$CPUS_PER_RUN" \
  --cpu-bind=cores "$PYTHON_BIN" -c \
  'import os,torch; print(os.environ.get("CUDA_VISIBLE_DEVICES")); assert torch.cuda.device_count()==1; print(torch.cuda.get_device_properties(0))'
srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task="$CPUS_PER_RUN" \
  "$PYTHON_BIN" -m clusterprep.hpc validate-env --device cuda
srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task="$CPUS_PER_RUN" \
  "$PYTHON_BIN" -m clusterprep.hpc smoke --device cpu
srun --nodes=1 --ntasks=1 --gpus-per-task=1 --cpus-per-task="$CPUS_PER_RUN" \
  "$PYTHON_BIN" -m clusterprep.hpc smoke --device cuda
scontrol show job "$SLURM_JOB_ID"
```

The CUDA smoke includes backward, checkpoint saving and CPU reload. Do not proceed
if four devices remain visible in a one-task step. Do not hard-code physical GPU 0
or overwrite Slurm's `CUDA_VISIBLE_DEVICES`. CUDA logical device 0 means that step's
single assigned device. The worker repeats this gate before every experiment.
For a direct non-Slurm local CPU smoke, run `clusterprep.hpc smoke --device cpu`.
On macOS, a very long `TMPDIR` can break PyTorch's shared-memory manager with
multiple DataLoader workers; the local test needed `TMPDIR=/tmp`. Treat that as
an environment issue and keep any such override explicit.

## 3. Prepare one short benchmark; preview before submitting

**Daint login, validated Python environment; only prepares JSON and commands:**

```bash
export PLAN_ROOT="$WORK_ROOT/performance/pilot-$(date +%Y%m%dT%H%M%S)"
"$PYTHON_BIN" -m clusterprep.hpc launch benchmark \
  "$REPO/configs/rr_rh_radio_5folds/fold_0.json" \
  --output "$PLAN_ROOT" --script "$REPO/hpc/slurm/daint_campaign.sbatch" \
  --python "$PYTHON_BIN" --view "$UENV_VIEW" \
  --cpus-per-run "$CPUS_PER_RUN" --memory-per-run "$MEMORY_PER_RUN" \
  --seconds-per-run 240 --budget-seconds 1800 \
  --options '{"epochs":2,"max_batches":12,"warmup":3,"repeats":3,"threads":1,"level":"wall","overrides":{"use_compile":false}}' \
  --prepare
cat "$PLAN_ROOT/sbatch.txt"
"$PYTHON_BIN" -m clusterprep.hpc campaign "$PLAN_ROOT/plan.json" \
  --output "$PLAN_ROOT/interactive-attempt" --dry-run
```

`launch` without `--prepare` is a dry-run and creates nothing. `--prepare` writes
an exclusive new plan directory, never submits. It records source configuration
hashes; changed source configs fail closed before execution. Paths are resolved
inside the worker using the existing relocation mechanism. Each run gets private
writable cache/output roots, source inputs remain in the verified input mirror.

**Daint login, only after reviewing the printed command, submit manually:**

```bash
bash "$PLAN_ROOT/sbatch.txt"
```

Alternatively `launch ... --submit` explicitly prepares and submits a *new* plan;
that flag is never a default. Do not execute it if you only want a preview.

**Existing interactive allocation, inside the uenv batch/allocation shell:** use
the same plan without `sbatch`. The controller creates one exclusive `srun` step
per job and checks the actual remaining allocation time (`SLURM_JOB_END_TIME`,
or `squeue` EndTime). Do not wrap the controller in an all-resource blocking srun.

```bash
"$PYTHON_BIN" -m clusterprep.hpc campaign "$PLAN_ROOT/plan.json" \
  --output "$PLAN_ROOT/interactive-attempt"
```

Every job has an enforced process-group timeout. The queue leaves a 30-second
allocation reserve plus 15-second admission margin and will not start a job whose
full budget cannot fit. Timeouts/failures do not erase finished measurements.
`events.jsonl`, `benchmark-history.jsonl` and campaign progress are incremental;
completed profiles also have JSON and CSV. Abrupt Slurm termination can prevent
final JSON/CSV; use the incremental JSONL and mark that run censored, never fast.

## 4. One-factor campaign, split across allocations

**Daint login, prepare one campaign at a time:**

```bash
export CAMPAIGN="$REPO/hpc/benchmarks/01-loader.json"
export CAMPAIGN_ROOT="$WORK_ROOT/performance/loader-$(date +%Y%m%dT%H%M%S)"
"$PYTHON_BIN" -m clusterprep.hpc launch campaign "$CAMPAIGN" \
  --output "$CAMPAIGN_ROOT" --script "$REPO/hpc/slurm/daint_campaign.sbatch" \
  --python "$PYTHON_BIN" --view "$UENV_VIEW" --slots 1 \
  --cpus-per-run "$CPUS_PER_RUN" --memory-per-run "$MEMORY_PER_RUN" \
  --prepare
cat "$CAMPAIGN_ROOT/sbatch.txt"
# After review, submit exactly this serial campaign:
bash "$CAMPAIGN_ROOT/sbatch.txt"
```

Use fresh output roots for each [campaign](benchmarks/):

| Order | File | Purpose |
|---|---|---|
| 1 | [01-loader](benchmarks/01-loader.json) | eager baseline; workers 2, 4, 8 |
| 2 | [02-loader-controls](benchmarks/02-loader-controls.json) | workers 4 reference; persistence off; prefetch 1/4 |
| 3 | [03-transfer-threads](benchmarks/03-transfer-threads.json) | pinning off, blocking transfer, torch/OMP/BLAS threads 4/8 |
| 4 | [04-compile-default](benchmarks/04-compile-default.json) | eager versus default compile; compilation gets longer budget |
| 5 | [05-compile-modes](benchmarks/05-compile-modes.json) | reduce-overhead and max-autotune-no-cudagraphs |
| 6 | [06-batch](benchmarks/06-batch.json) | batch 16/32/64/128; computational only |
| 7 | [07-diagnosis](benchmarks/07-diagnosis.json) | wall, synchronized timings, bounded trace, synthetic, warm disk cache |
| Gate | [08-precision](benchmarks/08-precision-gated.json) | strict FP32, TF32, BF16, FP16; only after earlier measurements |
| Node | [09-node-throughput](benchmarks/09-node-throughput.json) | same four independent measurements; compare slots=1 and slots=4 |

Timeout budgets are caps, not predictions. Compilation can exceed them; report
that as a timeout and isolate a smaller case, not as an eager fallback. Campaign
files preserve original scientific fields and explicitly set eager for the
reference. All have three repeats except intrusive timing/trace diagnosis. Start
with 12 batches; if that never reaches a plateau, raise epochs/batches in a derived
campaign and reduce case count. Repeat the eventual winner in fresh allocations
and alternate case order to assess page-cache, clock and filesystem effects.

Use `train_wall` from epochs after epoch zero for mean/median/sample standard
deviation; individual first-batch/warm-up records are diagnostic. Only one usable
repeat produces `stdev=null`. `summary.json` reports per-repetition means, not a
claim of independent cold-start samples. Do not compare trace timings with wall
throughput as if overhead were equal. Memory cache may still be warming at epoch
one because a short shuffled prefix has not covered all augmented samples.

Synthetic mode generates shape-correct random floating inputs from the first real
batch and reuses device-resident tensors. It retains the architecture, loss,
backward, optimizer and metrics; it is **not** a pure isolated GEMM test and has
no scientific interpretation. Compare it with real loading to bound pipeline cost.
`compile_setup` measures wrapper construction; first forward includes lazy compile.
Use the trace for compiler/kernel attribution. Separate job processes have private
compiler caches; repeats within one job can reuse Dynamo/compiler state.

Precision `baseline` (default) preserves current backend flags and FP32 training;
`fp32` explicitly disables TF32, `tf32` enables it, `bf16`/`fp16` use CUDA autocast
only in the benchmark. FP16 uses GradScaler and skips scheduler steps on overflow.
No production precision option was added. Numerics and overflow behavior must be
validated scientifically before promoting a precision or batch-size change.

## 5. Four independent GPUs and five folds

CSCS documents non-shared Daint nodes and one GPU/rank with
[`--gpus-per-task=1`](https://docs.cscs.ch/running/slurm/). This implementation uses
exclusive single-task steps within one exclusive node allocation. Each free queue
slot starts the next configuration; Slurm allocates its GPU and CPU slice. Four
GPUs can run four folds, then the next free slice runs fold five. There is no DDP.

**Daint login, first compare the node-throughput benchmark at slots=1 and slots=4**
using the preceding `launch campaign` command with `09-node-throughput.json` and
new roots. Inspect each `assignment.json`: concurrent workers must have distinct
GPU UUIDs, one visible logical device, separate paths and sufficient CPU/RAM.
Compare `training_samples_per_node_second` and `completed_runs_per_hour` as well
as per-run times and peak memory. The sample throughput includes initialization,
validation/checkpoint and scheduling time in its denominator; it is end-to-end
node throughput. It is not kernel throughput. Check four-way RSS and I/O demand.

**Daint login, after scientific and resource validation, preview five folds:**

```bash
"$PYTHON_BIN" -m clusterprep.hpc launch folds "$REPO/configs/rr_rh_radio_5folds" \
  --output "$WORK_ROOT/campaigns/folds-$(date +%Y%m%dT%H%M%S)" \
  --script "$REPO/hpc/slurm/daint_campaign.sbatch" --python "$PYTHON_BIN" \
  --view "$UENV_VIEW" --partition normal --slots 4 \
  --cpus-per-run "$CPUS_PER_RUN" --memory-per-run "$MEMORY_PER_RUN" \
  --budget-seconds REPLACE_MEASURED_ALLOCATION_SECONDS \
  --seconds-per-run REPLACE_MEASURED_PER_FOLD_SECONDS \
  --options '{"threads":1,"overrides":{"use_compile":false}}' --dry-run
```

For heterogeneous configurations use `launch parallel config1.json config2.json ...`
with the same resource flags; for one experiment use `launch single config.json`
and `--slots 1`. Production uses the full original Trainer, early stopping and
held-out evaluation. No production batch or precision default changes. Compilation
can be explicitly enabled after its benchmark/scientific gate; legacy Phase 3
`hpc run` continues to enforce its eager-only migration baseline.

Arrays are still available in [independent_folds.sbatch](slurm/independent_folds.sbatch).
They simplify per-fold retries and scheduling but can each reserve a non-shared
node for one small model. A full-node queue is the initial choice for these small
independent runs; prove aggregate throughput before adopting it. Four workers
can amplify I/O and RAM enough to lose the expected benefit. Shared warm cache
provisioning would require serial prebuild + read-only validated products or locks;
current private per-job caches prefer isolation over maximum reuse.

Internal CV is rejected by the independent queue. Safe distribution would need
an immutable search/fold plan, independent per-candidate fold outputs, complete
metric collection, a single selection decision, and a single authorized refit and
held-out evaluation. Splitting the existing internal loop into jobs is not safe.

## 6. Results, failures, scientific checks and backup

**Daint login, after allocation completion:**

```bash
sacct -j REPLACE_JOB_ID --format=JobID,Submit,Eligible,Start,End,Elapsed,State,ExitCode,AllocTRES,MaxRSS \
  --parsable2 > "$DEPLOY_ROOT/phase4-job-accounting.txt"
cat REPLACE_ATTEMPT_DIRECTORY/summary.json
"$PYTHON_BIN" -m clusterprep.hpc campaign REPLACE_PLAN_JSON \
  --output REPLACE_NEW_RETRY_DIRECTORY --retry-failed REPLACE_SUMMARY_JSON --dry-run
```

The controller reads submission-to-start and eligible-to-start from `sacct` when available; they are intentionally
separate from compute/controller wall time. A null queue-wait field means not yet
joined to scheduler accounting. Do not label a one-hour queue delay GPU runtime.
Retry inside a new allocation by removing `--dry-run`. It selects failures,
timeouts and unfinished/not-started entries, leaving completed jobs untouched.
Each retry uses a new directory; no overwrites and no checkpoint auto-resume.

Before a full scientific rerun, compare the new run's ordered train/validation/test
lists, `base_splits`, exclusion reports, class mapping and normalization bounds
with the corresponding Daint eager baseline, using the Phase 3 comparison
procedure. Then compare full learning-rate history, loss curves, best epoch,
validation/test macro-F1 and per-label metrics across repeated seeds. A partial
benchmark supplies no final test scores. Preserve default batch, split, seeds,
resolution, augmentation and scheduler for initial throughput adoption. Any AMP,
TF32, changed batch or persistence/noise interaction requires separate assessment.

Return the plan, request/config, environment, source commit/hash, assignments,
profile JSON/CSV, incremental logs, trace if relevant, summary and `sacct` output.
Include failures/timeouts. The remote acceptance gates are: one GPU/process;
no duplicate UUID among overlapping jobs; all short cases have plausible complete
sample counts; compilation reaches steady execution; cold/warm labels understood;
no memory oversubscription; unchanged science invariants; measured repeatable gain.

**Daint login, inspect quotas and stage important results to verified durable storage:**

```bash
quota
export DURABLE_RESULTS='REPLACE_VERIFIED_DURABLE_PROJECT_RESULTS_DIRECTORY'
mkdir -p "$DURABLE_RESULTS"
rsync -a --dry-run --exclude='cache/' --exclude='warm-cache/' \
  --exclude='compiler-cache/' --exclude='triton-cache/' \
  REPLACE_COMPLETED_ATTEMPT_DIRECTORY/ "$DURABLE_RESULTS/REPLACE_UNIQUE_CAMPAIGN_NAME/"
# After reviewing volume/quota, repeat without --dry-run. Never add --delete.
```

Keep configs, splits, normalization, environment locks, manifests, metrics and
selected scientific checkpoints durably. Profiling traces and benchmark checkpoints
can be large: retain the selected diagnostic evidence according to project quota
and retention rules. Scratch is not a backup. Original inputs and historical
results must never be cleanup targets.
