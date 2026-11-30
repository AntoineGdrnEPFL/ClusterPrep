#!/usr/bin/env bash
set -euo pipefail
# Run from any directory after installing clusterprep[simulated,test].
config="${1:?Usage: run_simulated_rr_5folds.sh CONFIG [A|B|C]}"
experiment="${2:-A}"
python_bin="${PYTHON:-python3}"
"$python_bin" -m clusterprep.prepare_rr_splits --config "$config"
for fold in 0 1 2 3 4; do
  "$python_bin" -m clusterprep.generate_simulated_rr --config "$config" --fold "$fold" --experiment "$experiment"
  "$python_bin" -m clusterprep.train_simulated_rr --config "$config" --fold "$fold" --experiment "$experiment"
done
