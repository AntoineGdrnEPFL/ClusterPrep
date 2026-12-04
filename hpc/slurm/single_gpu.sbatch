#!/usr/bin/env bash
# Supply account, partition, wall time, CPU/memory and GPU allocation on sbatch CLI.
# This template deliberately contains no unverified site-specific directives.
set -euo pipefail
: "${CONFIG:?Absolute target-resolved config required}" "${CLUSTERPREP_PROJECT_ROOT:?}"
: "${CLUSTERPREP_PATHS:?Absolute path profile required}"
: "${PYTHON_BIN:?Interpreter inside selected environment}"
: "${OMP_NUM_THREADS:?Set a measured per-process thread count}"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
launch=(srun)
if [[ -n "${CSCS_ENVIRONMENT:-}" ]]; then launch+=("--environment=$CSCS_ENVIRONMENT"); fi
# The validated allocation must expose exactly one GPU to this process.
"${launch[@]}" "$PYTHON_BIN" -m clusterprep.hpc validate-env --device cuda
args=(run "$CONFIG" --device cuda)
if [[ -n "${FOLD:-}" ]]; then args+=(--fold "$FOLD"); fi
exec "${launch[@]}" "$PYTHON_BIN" -m clusterprep.hpc "${args[@]}"
