#!/usr/bin/env bash
# CPU profile, supplied by the user. Use for preparation or evaluation commands.
set -euo pipefail
: "${PYTHON_BIN:?}" "${CLUSTERPREP_PROJECT_ROOT:?}" "${CLUSTERPREP_PATHS:?}" "${OMP_NUM_THREADS:?}"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
launch=(srun)
if [[ -n "${CSCS_ENVIRONMENT:-}" ]]; then launch+=("--environment=$CSCS_ENVIRONMENT"); fi
exec "${launch[@]}" "$PYTHON_BIN" "$@"
