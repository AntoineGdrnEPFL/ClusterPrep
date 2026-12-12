#!/usr/bin/env bash
# Uses the existing launcher. Preview by default; submission must be explicit.
set -euo pipefail
mode="${1:---dry-run}"
case "$mode" in --dry-run|--prepare|--submit) ;; *) echo 'Usage: launch_controlled_de_nde.sh [--dry-run|--prepare|--submit] [model]' >&2; exit 2;; esac
: "${CLUSTERPREP_PROJECT_ROOT:?Set the deployed PH_Project_I root}"
: "${CLUSTERPREP_PATHS:?Set the existing validated relocation profile}"
: "${PYTHON_BIN:?Set the absolute Python executable in the target environment}"
: "${UENV_VIEW:?Set a view provided by the validated Daint uenv}"
: "${CPUS_PER_RUN:?Set the CPU allocation per independent worker}"
: "${MEMORY_PER_RUN:?Set the measured per-worker memory limit, e.g. a Slurm G value}"
: "${CAMPAIGN_OUTPUT:?Set a fresh absolute output directory for this launch}"
source_root="$CLUSTERPREP_PROJECT_ROOT/clusterprep"
bundle="$source_root/configs/controlled_de_nde"
models=(cnn image_cnn fusion dual_encoder_cnn dual_ssn dual_encoder_ssn)
if [[ $# -gt 1 ]]; then
  case "$2" in cnn|image_cnn|fusion|dual_encoder_cnn|dual_ssn|dual_encoder_ssn) models=("$2");;
    *) echo "Unknown architecture: $2" >&2; exit 2;; esac
fi
for model in "${models[@]}"; do
  "$PYTHON_BIN" -m clusterprep.hpc launch campaign "$bundle/campaign_${model}.json" \
    --output "$CAMPAIGN_OUTPUT/$model" \
    --script "$source_root/hpc/slurm/daint_campaign.sbatch" \
    --python "$PYTHON_BIN" --account "${CSCS_ACCOUNT:-c39}" --partition normal \
    --uenv "${CSCS_UENV:-pytorch/v2.14.1:v1}" --view "$UENV_VIEW" \
    --slots 4 --cpus-per-run "$CPUS_PER_RUN" --memory-per-run "$MEMORY_PER_RUN" \
    --budget-seconds 43200 "$mode"
done
