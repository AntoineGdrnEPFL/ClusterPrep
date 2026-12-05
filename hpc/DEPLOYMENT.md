# Phase 3 — chronological Mac → CSCS deployment

> **Phase 4 update (2026-12-05):** the user reports that deployment, input
> verification, CPU/CUDA smoke and the first Daint training have succeeded.
> Continue with the [Daint performance and orchestration procedure](PERFORMANCE.md)
> for short debug benchmarks and independent four-GPU campaigns. The Phase 3
> commands below remain historical deployment instructions; their former unknown
> account/platform values and eager-only launcher restrictions are not the full
> Phase 4 interface. Phase 4 CUDA/Slurm performance is not locally validated.

Prepared 2026-12-04 from the Phase 2 [implementation report](../docs/migration/implementation_report.md),
[validation results](../docs/migration/validation_results.json) and existing HPC modules.
Only this guide was added in Phase 3. Commands below are instructions for you:
no staging, commit, push, transfer, installation at CSCS or job submission was executed.
Run blocks in order, stopping on errors. All shell blocks use **Bash**; open Bash
on the Mac as well (its default interactive shell may be zsh). Every block states
its execution location. Re-enter the environment-variable blocks in new shells.

## 0. Obtain verified platform values

Do not run placeholder commands until every `REPLACE_...` value is replaced.
No account, partition, storage prefix, image version or GPU directive is assumed.

| Obtain from CSCS/project administrator | Used for |
|---|---|
| Login SSH alias and transfer SSH endpoint, username/authentication/jump-host requirements; rsync supported on both ends | Login and data transfer; never put credentials in the repository |
| Durable project storage, scratch/cache storage, quotas/inodes/retention and backup policy | At least 29,040,578,707 input bytes plus code, caches, environment and new runs; duplicates retained |
| Account/allocation, partition, QoS if needed, time/CPU/memory limits, number of tasks, exact single-GPU allocation flags | Interactive validation and the first batch job |
| CPU architecture, GPU model/architecture, driver and supported CUDA/PyTorch builds | Compatible Python 3.12 environment and binary wheels |
| Approved software mechanism: EDF/container, uenv or native environment; immutable image digest/version and launch instructions | Same environment for install, smoke and training |
| Bind mounts and identical host/container paths for code, inputs, venv, profiles, caches, runs and logs | Inputs read-only where practical; writable venv/cache/run/log roots |
| Whether installation/network access is permitted on login nodes or requires an allocated build/compute node | Run installation only in the approved place |
| Environment export rules and tested thread count | Slurm receives the exact paths and interpreter; no worker/batch changes |

Use [platform.json](environments/platform.json) as a checklist, keeping the filled
copy outside Git. Official references: [Slurm](https://docs.cscs.ch/running/slurm/),
[environments](https://docs.cscs.ch/environments/),
[Container Engine](https://docs.cscs.ch/software/container-engine/).
For EDF, the existing template passes `--environment` to **srun**, not sbatch;
CSCS documents problems with nested/containerized batch scripts in its
[known issues](https://docs.cscs.ch/software/container-engine/known-issue/).
Do not apply EDF options to a uenv/native allocation. Obtain the appropriate
site-specific activation command for those alternatives before proceeding.

## 1. Review and prepare the Git branch — Mac

Inspection found branch `migration/cscs-portability`, HEAD
`3e9bffc578bb3299fa79559d24367fffa671e3d4`, and an empty staging area.
`origin` is `https://github.com/AntoineGdrnEPFL/ClusterPrep.git`; verify destination
and repository visibility before pushing. There are 48 modified tracked files:
47 migration changes and the unrelated `notebooks/analyse_trainings.ipynb` edit.
Do not discard or stage that notebook in this deployment commit.

The exact allowlist below includes those 47 tracked migration files, the five new
Python/test files, this guide and the generic HPC templates/scripts. Deliberately
leave the following untracked/local material unstaged:

| Paths | Decision |
|---|---|
| `data/real_rr/`, `data/simulated_rr/` (35 frozen metadata files) | Scientific input/provenance with embedded local paths: retain unchanged, transfer by manifest, not this code commit |
| `hpc/manifests/` (complete plus family inventories) | Private deployment metadata: retain exact bytes and copy separately; paths identify the local user/filesystem |
| `docs/audits/`, `docs/migration/` | Retain as private deployment evidence, including the parent-launcher record; these reports contain absolute local paths |
| `hpc/README.md`, `hpc/examples/local.paths.json` | Existing Phase 2 local-layout examples identify the local user; retain privately; this standalone guide and generic CSCS profile are the committed deployment instructions |
| `hpc/environments/local-validation-environment.json` | Keep with private local validation evidence; do not mistake it for a target dependency lock |
| `docs/audits.zip`, `docs/migration.zip`, `src/clusterprep 6.zip` | Archives, not migration source changes; retain unstaged |
| `notebooks/analyse_trainings.ipynb` | Unrelated edit (~3.95 MB, including notebook content/outputs); preserve separately |
| Ignored processed data, caches, build products, virtualenvs, credentials, target profiles and result directories | Never stage through `git add -f` or broad `git add .` |

No tracked/untracked nonignored file inspected exceeded 10 MB. Largest new file
was the 1,828,057-byte complete manifest. A limited text scan found no obvious
private-key/GitHub-token/AWS-key patterns, but **85 text files contain local
absolute paths**. This is not proof of absence of secrets. Review the staged diff.
Some pre-existing configs and source ZIPs are already tracked in history; this task
does not rewrite history or change scientific configurations to sanitize them.

**Mac / Bash — initialize and inspect:**

```bash
set -euo pipefail
export LOCAL_REPO='REPLACE_ABSOLUTE_LOCAL_CLUSTERPREP_GIT_ROOT'
cd "$LOCAL_REPO"
export LOCAL_PROJECT="$(cd .. && pwd)"
export LOCAL_PY="$LOCAL_PROJECT/.venv/bin/python"
export LOCAL_MANIFEST="$LOCAL_REPO/hpc/manifests/scientific-inputs"
export PRIVATE_BUNDLE='REPLACE_NEW_ABSOLUTE_PRIVATE_DEPLOYMENT_BUNDLE'
test "$(git branch --show-current)" = migration/cscs-portability
git status --short
git diff --cached --stat
git diff --check
# Stop if the index is no longer empty; resolve unrelated staging manually.
test -z "$(git diff --cached --name-only)"
```

**Mac / Bash — exact staging commands, execute only after review:**

```bash
git add -- \
  .gitignore \
  pyproject.toml \
  run_binary_rr_optical_5folds.sh \
  run_binary_subtypes_5folds.sh \
  run_clusterprep_experiments.sh \
  run_de_nde_planck_5folds.sh \
  run_de_nde_radio_optical_5folds.sh \
  run_de_nde_radio_optical_xray_5folds.sh \
  run_de_nde_radio_xray_5folds.sh \
  run_de_nde_raw_chandra_planck_splits_5folds.sh \
  run_de_nde_raw_planck_raw_splits_5folds.sh \
  run_de_nde_raw_t50kpcsub_chandra_5folds.sh \
  run_matched_5folds.py \
  run_planck_ac_5folds.sh \
  run_radio_noise_5folds.sh \
  run_radio_zoom_5folds.sh \
  run_rr_rh_radio_5folds.sh \
  run_rr_rh_radio_optical_5folds.sh \
  run_rr_rh_radio_optical_xray_5folds.sh \
  run_rr_rh_raw_planck_raw_splits_5folds.sh \
  run_zoom_multilabel_5folds.sh \
  src/clusterprep/__main__.py \
  src/clusterprep/common_wcs_validation.py \
  src/clusterprep/config_wizard.py \
  src/clusterprep/cross_validation.py \
  src/clusterprep/dataset.py \
  src/clusterprep/experiment_loader.py \
  src/clusterprep/generate_simulated_rr.py \
  src/clusterprep/io.py \
  src/clusterprep/matched_cohort.py \
  src/clusterprep/matched_evaluation.py \
  src/clusterprep/matched_runner.py \
  src/clusterprep/modular_transfer.py \
  src/clusterprep/planck.py \
  src/clusterprep/prepare_visible_rr_splits.py \
  src/clusterprep/radio_resolution_diagnostics.py \
  src/clusterprep/rr_simulated.py \
  src/clusterprep/rr_visibility_all.py \
  src/clusterprep/scattering.py \
  src/clusterprep/simulated_rr_physics.py \
  src/clusterprep/train_real_rr.py \
  src/clusterprep/train_simulated_rr.py \
  src/clusterprep/train_visible_rr.py \
  src/clusterprep/training.py \
  src/clusterprep/transfer.py \
  tests/test_matched_config_cli.py \
  tests/test_visible_rr_integration.py \
  src/clusterprep/devices.py \
  src/clusterprep/paths.py \
  src/clusterprep/hpc.py \
  src/clusterprep/transfer_inventory.py \
  tests/test_portability.py \
  hpc/DEPLOYMENT.md \
  hpc/environments/platform.json \
  hpc/environments/container.example.toml \
  hpc/examples/cscs.paths.json \
  hpc/scripts/smoke_cpu.sh \
  hpc/scripts/smoke_gpu.sh \
  hpc/scripts/validate_environment.sh \
  hpc/scripts/validate_inputs.sh \
  hpc/slurm/cpu_command.sbatch \
  hpc/slurm/independent_folds.sbatch \
  hpc/slurm/single_gpu.sbatch
git diff --cached --check
git diff --cached --stat
git diff --cached
# The following must print no paths:
git diff --cached --name-only -- notebooks data docs hpc/manifests hpc/examples/local.paths.json
```

**Mac / Bash — explicit commit and push, not executed by the agent:**

```bash
git commit -m "feat: prepare clusterprep for CSCS deployment"
export MIGRATION_COMMIT="$(git rev-parse HEAD)"
git show --stat --oneline "$MIGRATION_COMMIT"
git remote -v
git push --set-upstream origin migration/cscs-portability
printf '%s\n' "$MIGRATION_COMMIT"  # save this exact value for CSCS checkout
```

The four parent launchers (`train_visible_rr.sh`, `train_real_rr.sh`,
`prepare_visible_rr_splits.sh`, `review_all_rr.sh`) are **outside this Git repository**.
Git cannot stage them here. They now use `PYTHON_BIN`/activated Python, and their
complete content is recorded in the private Phase 2 [parent-launcher report](../docs/migration/parent_launchers.md).
Preserve copies and hashes in the private bundle below. Do not relocate originals
or put them into the package. CSCS uses installed package modules and HPC scripts;
it does not require these source-tree convenience wrappers.

## 2. Freeze and verify the exact transfer selection — Mac

Use the existing complete manifest: **2,688 paths; 29,040,578,707 bytes**.
No cache, unrelated result tree or deduplication step is added. Keep all duplicate
logical paths. The check below rereads all selected scientific input bytes (~29 GB).

**Mac / Bash — verify existing manifest and source checksums:**

```bash
unset CLUSTERPREP_PATHS
export CLUSTERPREP_PROJECT_ROOT="$LOCAL_PROJECT"
export PYTHONDONTWRITEBYTECODE=1
"$LOCAL_PY" - <<'PYCODE'
import json, os
from pathlib import Path
p=Path(os.environ['LOCAL_MANIFEST'])
m=json.loads((p/'transfer_manifest.json').read_text())
assert len(m['files']) == 2688 and m['bytes'] == 29040578707
assert m['complete'] and json.loads((p/'missing_dependencies.json').read_text()) == []
assert (p/'transfer_files.txt').read_text().splitlines() == [r['source'].lstrip('/') for r in m['files']]
assert (p/'transfer_checksums.sha256').read_text().splitlines() == [r['sha256']+'  '+r['source'].lstrip('/') for r in m['files']]
PYCODE
"$LOCAL_PY" -m clusterprep.hpc validate-inputs "$LOCAL_MANIFEST/transfer_manifest.json"
# Independent check using the Mac checksum utility; entries are relative to /.
(cd / && shasum -a 256 -c "$LOCAL_MANIFEST/transfer_checksums.sha256")
```

If sources changed, stop. Do not transfer a manifest whose checksums no longer
match. Optional regeneration is a **new directory**, not an overwrite or silent
replacement of the frozen Phase 2 inventory.

**Mac / Bash — optional regeneration and exact closure comparison:**

```bash
export REGENERATED='REPLACE_NEW_ABSOLUTE_REGENERATED_MANIFEST_DIRECTORY'
"$LOCAL_PY" -m clusterprep.transfer_inventory --project-root "$LOCAL_PROJECT" \
  --complete --output "$REGENERATED"
"$LOCAL_PY" - <<'PYCODE'
import json, os
from pathlib import Path
def identity(root):
    m=json.loads((Path(root)/'transfer_manifest.json').read_text())
    assert m['complete']
    return {r['source']:(r['bytes'],r['sha256']) for r in m['files']}
assert identity(os.environ['LOCAL_MANIFEST']) == identity(os.environ['REGENERATED']), 'Input selection changed: review before transfer'
PYCODE
```

Keep using `LOCAL_MANIFEST` if the identity matches. If it differs, reconcile the
changes and update/reapprove the size/path baseline before continuing; do not just
relax the assertions.

**Mac / Bash — assemble private metadata and the matching local comparison evidence:**

```bash
umask 077
mkdir "$PRIVATE_BUNDLE"  # must be a new directory, outside the repository
mkdir "$PRIVATE_BUNDLE/scientific-inputs" "$PRIVATE_BUNDLE/parent-launchers" "$PRIVATE_BUNDLE/baseline" "$PRIVATE_BUNDLE/reports"
cp -R "$LOCAL_MANIFEST/." "$PRIVATE_BUNDLE/scientific-inputs/"
cp -R "$LOCAL_REPO/docs/audits" "$LOCAL_REPO/docs/migration" "$PRIVATE_BUNDLE/reports/"
cp "$LOCAL_REPO/hpc/README.md" "$LOCAL_REPO/hpc/environments/local-validation-environment.json" "$PRIVATE_BUNDLE/reports/"
for name in train_visible_rr.sh train_real_rr.sh prepare_visible_rr_splits.sh review_all_rr.sh; do
  cp "$LOCAL_PROJECT/$name" "$PRIVATE_BUNDLE/parent-launchers/"
done
export LOCAL_BASELINE="$LOCAL_PROJECT/results/rr_rh_radio_5folds/fold_0/dual_encoder_radio_rr_rh_fold_0-20261116T132249-a08ed5cc"
for name in config.json splits.json normalization.json modality_exclusions.json metrics.json history.csv thresholds.json status.json; do
  cp "$LOCAL_BASELINE/$name" "$PRIVATE_BUNDLE/baseline/"
done
printf '%s\n' "$MIGRATION_COMMIT" > "$PRIVATE_BUNDLE/MIGRATION_COMMIT.txt"
(cd "$PRIVATE_BUNDLE" && find . -type f ! -name BUNDLE.sha256 -exec shasum -a 256 {} \; > BUNDLE.sha256)
```

This private evidence bundle is an explicitly selected small metadata transfer
**in addition** to the 29,040,578,707 scientific-input bytes. It contains no extra
model weights or generated FITS, and never copies a historical result tree wholesale.
Its baseline files are for comparison only and are not injected into training.

## 3. Establish target paths and code — CSCS login node

**Mac / Bash, in a second terminal — open the approved login connection:**

```bash
export LOGIN_HOST='REPLACE_APPROVED_CSCS_LOGIN_SSH_ALIAS'
ssh "$LOGIN_HOST"
```

Keep the original Mac shell for the transfer commands in section 4. The following
commands run in the remote login shell; start Bash there if it is not the default.

Use verified absolute paths without whitespace for the shell/rsync examples.
All compute/container mounts must expose these **same paths**, not alternative
container-only aliases. Preserve the input mirror rather than flattening filenames.

**CSCS login node / Bash — set verified target paths:**

```bash
set -euo pipefail
export DEPLOY_ROOT='REPLACE_ABSOLUTE_DURABLE_DEPLOYMENT_ROOT'
export CACHE_ROOT='REPLACE_ABSOLUTE_SCRATCH_CACHE_ROOT'
export SOURCE="$DEPLOY_ROOT/software/clusterprep"
export DEST="$DEPLOY_ROOT/inputs"
export METADATA_ROOT="$DEPLOY_ROOT/private-metadata"
export MANIFEST_DIR="$METADATA_ROOT/scientific-inputs"
export BASELINE="$METADATA_ROOT/baseline"
export RUN_ROOT="$DEPLOY_ROOT/runs"
export LOG_ROOT="$DEPLOY_ROOT/logs"
export RESOLVED_ROOT="$DEPLOY_ROOT/resolved"
export VENV="$DEPLOY_ROOT/software/venv-py312"
export CLUSTERPREP_PATHS="$DEPLOY_ROOT/cscs.paths.json"
export MIGRATION_COMMIT='REPLACE_EXACT_COMMIT_PRINTED_ON_MAC'
umask 077
mkdir -p "$DEPLOY_ROOT/software" "$DEST" "$METADATA_ROOT" "$RUN_ROOT" "$LOG_ROOT" "$RESOLVED_ROOT" "$CACHE_ROOT"
git clone --branch migration/cscs-portability https://github.com/AntoineGdrnEPFL/ClusterPrep.git "$SOURCE"
git -C "$SOURCE" checkout --detach "$MIGRATION_COMMIT"
test "$(git -C "$SOURCE" rev-parse HEAD)" = "$MIGRATION_COMMIT"
git -C "$SOURCE" status --short
```

For a private repository use your approved Git authentication/URL; never embed a
token. A fresh `SOURCE` directory is required. Clone may contain older already-tracked
source archives; no new scientific payload is added by the proposed commit.
The scratch cache root must be created on the filesystem where it actually exists.

## 4. Dry run, transfer, resume — Mac

The transfer endpoint must see `DEST` and `METADATA_ROOT` at the same paths created
on the login node. If it does not, obtain its corresponding paths and map them
explicitly before proceeding. A successful SSH login alone does not prove this.

**Mac / Bash — set matching remote variables and preview:**

```bash
export TRANSFER_HOST='REPLACE_APPROVED_SSH_TRANSFER_ALIAS'
export DEST='REPLACE_EXACT_REMOTE_DEPLOY_ROOT/inputs'
export METADATA_ROOT='REPLACE_EXACT_REMOTE_DEPLOY_ROOT/private-metadata'
bash "$LOCAL_MANIFEST/rsync_dry_run.sh"
rsync -an --itemize-changes "$PRIVATE_BUNDLE/" "$TRANSFER_HOST:$METADATA_ROOT/"
```

Review the itemized paths. Scientific files will appear under
`DEST/<absolute source path without its leading slash>`. The checksum file uses
the same layout. The manifest's shorter `relative_path` is a display identifier,
**not** the rsync destination suffix.

**Mac / Bash — actual transfer, execute manually only after the dry run is accepted:**

```bash
rsync -aL --relative --partial --partial-dir=.rsync-partial --progress \
  --files-from="$LOCAL_MANIFEST/transfer_files.txt" / "$TRANSFER_HOST:$DEST/"
rsync -a --partial --partial-dir=.rsync-partial --progress \
  "$PRIVATE_BUNDLE/" "$TRANSFER_HOST:$METADATA_ROOT/"
```

**Mac / Bash — resume an interrupted transfer:** rerun those **same two commands**.
Do not add `--delete`, `--inplace`, a broad results directory or a deduplication
step. `-L` materializes any file-symlink content while retaining each allowlisted
logical path. Existing completed files are reused by rsync; final SHA256 validation
is authoritative. If a completed destination file fails its checksum, rerun the
scientific command with `--checksum` added (same allowlist), then verify again.
Keep local source files stable throughout transfer.

**CSCS login node / Bash — verify destination bytes before using them:**

```bash
(cd "$METADATA_ROOT" && sha256sum -c BUNDLE.sha256)
test "$(cat "$METADATA_ROOT/MIGRATION_COMMIT.txt")" = "$MIGRATION_COMMIT"
(cd "$DEST" && sha256sum -c "$MANIFEST_DIR/transfer_checksums.sha256")
```

## 5. Enter the approved software environment and install

Do not install a Mac virtualenv on Linux. Do not copy the Mac dependency versions
as a target lock. Use the approved Python **3.12** CUDA environment for the actual
CPU architecture/GPU/driver. The site/image selection remains a required input.
No CPU-only PyTorch fallback is acceptable for the CUDA pilot.

**CSCS login node / Bash — define the site-approved allocation as a Bash array:**

```bash
# Replace the entire example array with verified allocation arguments.
# Include account/partition/time/CPU/memory/task/GPU and QoS settings as required.
# Request one task and exactly one GPU visible to that task; no array job.
ALLOC=( REPLACE_WITH_VERIFIED_SINGLE_GPU_ALLOCATION_ARGUMENTS )
export OMP_NUM_THREADS='REPLACE_VERIFIED_PER_PROCESS_THREAD_COUNT'
# EDF route only: validated absolute EDF path with immutable image and explicit mounts.
export CSCS_ENVIRONMENT='REPLACE_ABSOLUTE_APPROVED_EDF_FILE'
printf 'salloc'; printf ' %q' "${ALLOC[@]}"; printf '\n'
```

Use only allocation options accepted by both `salloc` and `sbatch`; keep interactive-only
flags out of `ALLOC`. Review the printed allocation. A plain shell with Python on a login node is not
necessarily the target CUDA environment. Installation can happen in an approved
build environment; the following allocated-node EDF route is explicit and avoids
assuming compute-heavy work is allowed on login nodes.

**CSCS login node / Bash — manually obtain an allocation:**

```bash
salloc "${ALLOC[@]}"
```

**Allocation shell / Bash, outside container — enter the EDF environment on the node:**

```bash
srun --environment="$CSCS_ENVIRONMENT" --pty bash
```

For uenv/native software, use the administrator's verified activation/`srun`
arguments instead of the EDF command and unset `CSCS_ENVIRONMENT`. The existing
batch template supports an already-active environment or EDF; it does not invent
uenv activation. Establish the same activation for batch jobs before proceeding.
Do not put `--environment` in `ALLOC`/sbatch when also using it on srun.

**Inside target software environment on allocated node / Bash — check mounts, install:**

```bash
set -euo pipefail
# Re-export the target variables from section 3 if not inherited.
python3.12 -c 'import sys,platform; assert sys.version_info[:2]==(3,12); print(sys.version,platform.machine())'
test -f "$SOURCE/pyproject.toml"
test -f "$MANIFEST_DIR/transfer_manifest.json"
test -d "$DEST"
test -w "$CACHE_ROOT"
test -w "$RUN_ROOT"
# Preserve the approved image's GPU-enabled torch/torchvision rather than replacing them.
python3.12 -c 'import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.version.cuda); assert torch.version.cuda is not None'
python3.12 -m venv --system-site-packages "$VENV"
. "$VENV/bin/activate"
export PYTHON_BIN="$VENV/bin/python"
"$PYTHON_BIN" - <<'PYCODE' > "$LOG_ROOT/image-torch.constraints.txt"
from importlib.metadata import version
for name in ('torch','torchvision'):
    print(f'{name}=={version(name)}')
PYCODE
"$PYTHON_BIN" -m pip install -c "$LOG_ROOT/image-torch.constraints.txt" "$SOURCE[simulated,scattering,test]"
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" -c 'import clusterprep,sys; assert sys.version_info[:2]==(3,12); print(clusterprep.__file__)'
```

If the approved environment lacks compatible torch/torchvision or Python 3.12,
stop and obtain the verified installation/image instructions. Do not guess a CUDA
wheel URL or let pip silently substitute an incompatible vendor build. This
installation is non-editable. A venv with system packages remains tied to that exact
image and mounts; archive its immutable image digest plus the package inventory.

## 6. Generate the path profile — inside target environment

**Inside target software environment / Bash — create profile once:**

```bash
"$PYTHON_BIN" - <<'PYCODE'
import json, os
from pathlib import Path
m=json.loads((Path(os.environ['MANIFEST_DIR'])/'path_relocation.json').read_text())
dest=Path(os.environ['DEST']); assert dest.is_absolute()
roots={k:os.environ[v] for k,v in [('processed','CACHE_ROOT'),('scattering','CACHE_ROOT'),('caches','CACHE_ROOT'),('outputs','RUN_ROOT'),('logs','LOG_ROOT')]}
assert all(Path(v).is_absolute() for v in roots.values())
profile={'version':1,'project_root':str(dest/m['source_root'].lstrip('/')),'roots':roots,
 'relocations':[{'source':r['source'],'target':str(dest/r['source'].lstrip('/'))} for r in m['relocations']]}
with open(os.environ['CLUSTERPREP_PATHS'],'x') as f:json.dump(profile,f,indent=2)
PYCODE
export CLUSTERPREP_PROJECT_ROOT="$("$PYTHON_BIN" -c 'import json,os; print(json.load(open(os.environ["CLUSTERPREP_PATHS"]))["project_root"])')"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
```

The profile maps input paths into the mirror and routes writable config fields to
separate roots. It does not rewrite frozen JSON. Do not relocate all old `results`
paths to the new run root: some are input checkpoints. Keep profiles private.
`open(...,'x')` refuses to overwrite a profile; reuse an existing verified one on
subsequent sessions instead of rerunning profile creation.

## 7. First GPU validation — allocated node, inside the target environment

Run all following commands there, with the same venv, mounts and profile intended
for training. They do not train on production observations. The existing CUDA smoke
uses FP32, saves the CUDA model state into an in-memory checkpoint and reloads it
on CPU, comparing model outputs. It therefore covers CUDA forward/backward,
checkpoint serialization and CPU reload without introducing another smoke script.

**Allocated GPU compute node / target environment / Bash:**

```bash
set -euo pipefail
"$PYTHON_BIN" -m clusterprep.hpc validate-env --device cpu | tee "$LOG_ROOT/environment-cpu.json"
"$PYTHON_BIN" -m clusterprep.hpc validate-env --device cuda | tee "$LOG_ROOT/environment-cuda.json"
"$PYTHON_BIN" - <<'PYCODE' | tee "$LOG_ROOT/gpu-and-numerics.txt"
import os,sys,torch
assert sys.version_info[:2]==(3,12)
assert torch.cuda.is_available()
assert torch.cuda.device_count()==1, 'Exactly one visible GPU required'
assert torch.get_default_dtype()==torch.float32
print('CUDA_VISIBLE_DEVICES',os.environ.get('CUDA_VISIBLE_DEVICES'))
print('device',torch.cuda.get_device_name(0),'capability',torch.cuda.get_device_capability(0))
print('matmul precision',torch.get_float32_matmul_precision())
print('TF32 matmul',torch.backends.cuda.matmul.allow_tf32,'cudnn',torch.backends.cudnn.allow_tf32)
print('cudnn benchmark',torch.backends.cudnn.benchmark,'deterministic',torch.backends.cudnn.deterministic)
PYCODE
"$PYTHON_BIN" -m clusterprep.hpc smoke --device cpu | tee "$LOG_ROOT/smoke-cpu.json"
"$PYTHON_BIN" -m clusterprep.hpc smoke --device cuda | tee "$LOG_ROOT/smoke-cuda.json"
"$PYTHON_BIN" -m clusterprep.hpc validate-inputs "$MANIFEST_DIR/transfer_manifest.json" --mirror-root "$DEST" | tee "$LOG_ROOT/input-validation.json"
"$PYTHON_BIN" -m pytest "$SOURCE/tests/test_portability.py" -q -p no:cacheprovider
"$PYTHON_BIN" -m pip check
"$PYTHON_BIN" -m pip freeze --all > "$LOG_ROOT/target-py312.freeze.txt"
"$PYTHON_BIN" -m pip list --format=json > "$LOG_ROOT/target-packages.json"
printf '%s\n' "$MIGRATION_COMMIT" > "$LOG_ROOT/source-commit.txt"
```

Use `set -o pipefail` in this shell so a failing validation piped through `tee`
still fails. Save the approved image digest/EDF or uenv version, mounts, driver and
allocation details beside these records. The package freeze is an environment
inventory, not a portable lock for a different architecture or vendor image.
FP32 tensors do not prove strict IEEE arithmetic: record the runtime TF32 defaults
above. Do not enable AMP, TF32, autocast or compilation, or silently change backend
numerical defaults to make a test pass. If site defaults imply a different arithmetic
policy, stop and establish the approved baseline before scientific training.

## 8. Resolve one unchanged RAW radio fold and prepare its cache

Selected original: [rr_rh_radio_5folds/fold_0.json](../configs/rr_rh_radio_5folds/fold_0.json).
This is a CNN with **one radio encoder** (`dual_encoder_cnn`, modalities `[radio]`),
not a radio/X-ray dual-input experiment. Preserve its authored `mode=multimodal`;
changing it to `raw` or changing the model to `cnn` would change the experiment.
It runs fold 0 of the existing five-fold split, once, with no internal CV or transfer.

Verified local reference: `dual_encoder_radio_rr_rh_fold_0-20261116T132249-a08ed5cc`.
Every authored experiment field matches that completed run. Train/validation/test
counts are **140/48/48**, seed 42, size 128, width 16, batch 16, 200 maximum epochs,
patience 50, learning rate 5e-5, weight decay 0.1. Keep all other original settings,
including augmentation, mixup, scheduler, labels and fixed thresholds. The only
Phase 2 execution differences are device `cuda`, resolved paths and
`use_compile=false`. Historical local reference used MPS with compilation enabled;
that is an explicit limitation of curve-level comparison, not an identical backend.

**Allocated compute node / target environment / Bash — resolve, inspect and preview:**

```bash
export ORIGINAL_CONFIG="$CLUSTERPREP_PROJECT_ROOT/clusterprep/configs/rr_rh_radio_5folds/fold_0.json"
export CONFIG="$RESOLVED_ROOT/raw-radio-fold-0.json"
"$PYTHON_BIN" -m clusterprep.hpc resolve-config "$ORIGINAL_CONFIG" --output "$CONFIG" --device cuda
"$PYTHON_BIN" -m clusterprep "$CONFIG" --dry-run
"$PYTHON_BIN" -m clusterprep.hpc command "$CONFIG" --device cuda --independent
```

Compare the new copy and its SHA256 provenance sidecar with the original. Do not
edit the original file. The following preflight uses the existing split/dataset
functions and **never calls a training function**. It verifies exact ordered split
membership against the private reference before any job can start.

**Allocated compute node / target environment / Bash — verify eligibility and normalization:**

```bash
"$PYTHON_BIN" - <<'PYCODE' | tee "$LOG_ROOT/scientific-preflight.json"
import json,os
from pathlib import Path
from clusterprep.paths import load_config_file
from clusterprep.training import ExperimentConfig,_unique_cluster_splits
from clusterprep.io import get_data_info_dict,select_radio_source
from clusterprep.labels import merge_cluster_labels
from clusterprep.splits import split_data_keys
from clusterprep.dataset import ClusterDataset
from clusterprep.modalities import fit_normalization
s=load_config_file(os.environ['CONFIG']); c=ExperimentConfig(**s['experiments'][0])
assert c.radio_source=='RAW' and c.modalities==['radio'] and c.transfer is None and c.cross_validation is None
info=get_data_info_dict(s['data_dir'],s.get('class_names'))
sp=dict(s['split']);sp['seed']=sp.pop('split_seed')
parts=_unique_cluster_splits(info,split_data_keys(info,mode='raw',task=c.task,candidate_policy=c.candidate_policy,**sp))
b=Path(os.environ['BASELINE']); saved=json.loads((b/'splits.json').read_text())
info=select_radio_source(merge_cluster_labels(info),c.radio_source,c.missing_radio_policy)
sets=[];train=None
for name,keys in zip(('train','validation','test'),parts):
    assert list(keys)==saved[name], f'{name}: split membership/order changed'
    ds=ClusterDataset(info,keys,['RR','RH'],mode=c.mode,task=c.task,candidate_policy=c.candidate_policy,
       size=c.size,augment=False,training=False,processed_dir=c.processed_dir,modalities=c.modalities,
       missing_modality_policy=c.missing_modality_policy,include_masks=c.include_masks,
       radio_source=c.radio_source,radio_preprocessing=c.radio_preprocessing,normalization=c.normalization)
    assert ds.keys==saved[name], f'{name}: modality filtering changed'
    sets.append({info[k]['cluster_id'] for k in ds.keys})
    if name=='train':train=ds
assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
norm=json.loads((b/'normalization.json').read_text())
assert set(norm['train_keys'])==set(parts[0])
assert fit_normalization(train)==norm['bounds']=={}
print(json.dumps({'counts':dict(zip(('train','validation','test'),map(len,parts))),
 'ordered_membership':'identical','eligible_keys':'identical','normalization_bounds':{},
 'normalization':'historical per-image; no cohort-fitted statistics'},indent=2))
PYCODE
```

For this historical radio configuration, empty bounds are correct: it uses the
existing per-image normalization (percentiles 30/99, asinh alpha 10), not a newly
fitted global normalization. Do not invent train-wide means/stds. Other experiments
with train-scope normalization need their own train-only comparison.

**Allocated compute node / target environment / Bash — precompute only the required RAW cache:**

```bash
export PROCESSED_DIR="$("$PYTHON_BIN" -c 'import json,os; print(json.load(open(os.environ["CONFIG"]))["experiments"][0]["processed_dir"])')"
"$PYTHON_BIN" -m clusterprep preprocess \
  "$CLUSTERPREP_PROJECT_ROOT/scratch/data/PSZ2/classified" \
  --processed-dir "$PROCESSED_DIR" --mode raw --size 128 --radio-source RAW \
  --class-names DE NDE cDE RR RH cRR cRH
```

`--mode raw` here selects which physical cache products to prepare; it does **not**
change the training mode or cohorts. No CHANDRA, optical, scattering, matched or
Planck cache is needed for this radio-only pilot. Precompute once at stable target
paths. Leave cache contents out of Git and the input transfer manifest.

## 9. Preview the first batch job; submit only when ready

Exit the interactive compute/container shell and release the validation allocation
when done. Return to the **CSCS login-node host shell**, restore section 3 variables,
the exact profile-derived project root, `CONFIG`, `PYTHON_BIN`, `OMP_NUM_THREADS`,
`CSCS_ENVIRONMENT` (EDF only) and the verified `ALLOC` array. No virtualenv activation
on the login node substitutes for the compute environment; the interpreter path
must exist inside the template's environment. Do not set `FOLD` for this suite.

**CSCS login node / Bash — command construction and preview only:**

```bash
export PYTHON_BIN="$VENV/bin/python"
export CONFIG="$RESOLVED_ROOT/raw-radio-fold-0.json"
# Reuse the exact CLUSTERPREP_PROJECT_ROOT printed/generated in section 6.
export CLUSTERPREP_PROJECT_ROOT='REPLACE_EXACT_PROFILE_PROJECT_ROOT'
unset FOLD
JOB=(sbatch "${ALLOC[@]}" --export=ALL \
  --output="$LOG_ROOT/raw-radio-fold-0-%j.out" \
  --error="$LOG_ROOT/raw-radio-fold-0-%j.err" \
  "$SOURCE/hpc/slurm/single_gpu.sbatch")
printf '%q ' "${JOB[@]}"; printf '\n'
```

Check account, partition, resources, time, one visible GPU, environment mounts,
config/output paths and exported variables in that preview. There is no Slurm
array and no internal-CV distribution. Check wall time against the historical
149 epochs actually run, but do not assume Mac runtime predicts CUDA runtime.
Exact training resume after preemption is not provided by Phase 2.

**CSCS login node / Bash — actual submission, execute manually only after every gate passes:**

```bash
"${JOB[@]}"
```

This is the only scientific training submission in the procedure. Record its job
ID. Do not rerun submission just because a job is pending. The package creates a
unique run directory; do not overwrite the local reference or a previous pilot.

## 10. Compare the pilot with the local baseline

The baseline metadata was copied byte-for-byte from the Mac and validated with the
private bundle checksum. Keep the local historical run read-only. Find the **one**
completed pilot under `RUN_ROOT/results/rr_rh_radio_5folds/fold_0/`; inspect its
`status.json` and log before selecting it. Set `PILOT` to that exact run, not a
wildcard or a guessed newest directory.

**Inside target environment after training (allocated node if required) / Bash:**

```bash
export PILOT='REPLACE_ABSOLUTE_COMPLETED_PILOT_RUN_DIRECTORY'
"$PYTHON_BIN" - <<'PYCODE' | tee "$LOG_ROOT/pilot-comparison.json"
import csv,json,os
from pathlib import Path
b=Path(os.environ['BASELINE']);p=Path(os.environ['PILOT'])
def read(root,name):return json.loads((root/name).read_text())
assert read(p,'status.json')['status']=='completed'
a,z=read(b,'splits.json'),read(p,'splits.json')
for part in ('train','validation','test'):
    assert a[part]==z[part], f'{part}: membership/order mismatch'
    for k in a[part]:
        for field in ('cluster_id','labels'):
            assert a['samples'][k][field]==z['samples'][k][field], (k,field)
assert read(b,'modality_exclusions.json')==read(p,'modality_exclusions.json')
an,zn=read(b,'normalization.json'),read(p,'normalization.json')
assert set(an['train_keys'])==set(zn['train_keys'])==set(z['train'])
for key in ('bounds','normalization','radio_source','legacy'):assert an[key]==zn[key]
assert read(b,'thresholds.json')==read(p,'thresholds.json')
ac,zc=read(b,'config.json'),read(p,'config.json')
allowed={'device','processed_dir','scattering_dir','matched_cache_dir','use_compile'}
diff={k:[ac['config'].get(k),zc['config'].get(k)] for k in ac['config'].keys()|zc['config'].keys()
      if ac['config'].get(k)!=zc['config'].get(k)}
assert set(diff)<=allowed,diff
assert ac['model_repr']==zc['model_repr'] and ac['parameters']==zc['parameters']
assert ac['normalization']==zc['normalization']  # unchanged historical percentile/asinh settings
am,zm=read(b,'metrics.json'),read(p,'metrics.json')
comparison={part:{k:{'local':am[part][k],'cuda':zm[part][k],'delta':zm[part][k]-am[part][k]}
    for k in ('loss','macro_f1','micro_f1','roc_auc_macro','balanced_accuracy')}
    for part in ('validation','test')}
print(json.dumps({'execution_differences':diff,'best_epochs':[am['best_epoch'],zm['best_epoch']],
 'epochs_ran':[am['epochs_ran'],zm['epochs_ran']],'metrics':comparison},indent=2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(10,4))
for root,label in ((b,'local MPS compiled'),(p,'CUDA eager')):
    with (root/'history.csv').open() as f: rows=list(csv.DictReader(f))
    for ax,key in zip(axes,('train_loss','val_loss')):
        ax.plot([int(r['epoch']) for r in rows],[float(r[key]) for r in rows],label=label)
        ax.set(xlabel='Epoch',ylabel=key);ax.legend()
fig.tight_layout();fig.savefig(Path(os.environ['LOG_ROOT'])/'pilot-training-curves.png')
PYCODE
```

Treat input hashes, eligible IDs, ordered split membership, labels, architecture,
normalization policy/bounds and thresholds as hard gates. Treat curves, selected
epochs and metrics as **comparisons**, not bitwise-equality tests. Record differences
and investigate nonfinite/diverging losses or major validation degradation before
expanding the campaign. Do not tune hyperparameters against the held-out test to
force agreement. No numerical acceptance tolerance is invented here.

Historical anchor: local best epoch 99, 149 epochs run, validation loss
0.6490668257077535, validation macro-F1 0.6666666666666666; test macro-F1
0.5611111111111111. The saved metadata is authoritative. Backend compilation and
package-version differences limit conclusions from one pair of runs. If an eager
MPS comparison is needed, resolve the same original config with `--device mps`
using the Phase 2 tool and run it into a new local output root as a separately
approved experiment; do not alter the historical baseline or reduce its epochs.

## Completion record

Archive the exact commit, input manifest/checksum files, private evidence bundle,
path profile, resolved config plus provenance sidecar, verified EDF/uenv identity,
mount list, target dependency freeze, CPU/CUDA smoke outputs, input verification,
preflight, job ID/logs and pilot comparison beside the new run. Only then plan
further folds. Data-transfer resume is supported by rerunning rsync; exact model
training resume and safe distributed internal CV remain separate Phase 2 follow-ups.

## Checks performed while preparing this guide

All 23 Bash blocks passed shell syntax checking and all seven embedded Python
snippets parsed. The scientific preflight was executed read-only against the local
inputs: exact ordered splits and eligible keys matched 140/48/48, and the saved
normalization bounds matched. The post-run comparison was self-tested using the
local baseline as both operands, with its diagnostic plot written only to a
temporary directory. This validates the comparison code, **not CUDA equivalence**.
No transfer/commit/push/allocation/submission blocks were executed. Phase 3 changed
only this document; prior Phase 2 work and the unrelated notebook edit remain intact.
