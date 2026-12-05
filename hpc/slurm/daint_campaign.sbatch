#!/usr/bin/env bash
# Used by `clusterprep.hpc launch`; resources/uenv/view are explicit CLI options.
# The controller stays in the batch shell; each independent worker gets an srun step.
set -euo pipefail
: "${SLURM_JOB_ID:?Must run within a Slurm allocation}"
: "${CLUSTERPREP_PATHS:?Use the validated target relocation profile}"
: "${CLUSTERPREP_PROJECT_ROOT:?Use the validated target project root}"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
python_bin=$1
plan=$2
output=$3
exec "$python_bin" -m clusterprep.hpc campaign "$plan" --output "$output"
