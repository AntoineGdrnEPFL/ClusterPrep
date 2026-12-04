#!/usr/bin/env bash
# Submit with --array=0-4%<verified concurrency> plus verified allocation flags.
set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?}" "${CONFIG_ROOT:?}" "${CLUSTERPREP_PROJECT_ROOT:?}"
: "${CLUSTERPREP_PATHS:?}" "${PYTHON_BIN:?}" "${OMP_NUM_THREADS:?}"
case "$SLURM_ARRAY_TASK_ID" in 0|1|2|3|4) ;; *) echo 'Invalid fold' >&2; exit 2 ;; esac
config="$CONFIG_ROOT/fold_${SLURM_ARRAY_TASK_ID}.json"
test -f "$config"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
launch=(srun)
if [[ -n "${CSCS_ENVIRONMENT:-}" ]]; then launch+=("--environment=$CSCS_ENVIRONMENT"); fi
exec "${launch[@]}" "$PYTHON_BIN" -m clusterprep.hpc run "$config" --device cuda --independent
