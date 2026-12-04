#!/usr/bin/env bash
set -euo pipefail
exec "${PYTHON_BIN:-python3}" -m clusterprep.hpc smoke --device cuda "$@"
