#!/bin/bash
set -euo pipefail
src=$PWD
base=$(cat "$src/work-$1")
export VENV_DIR="$base/venv" HF_HOME="$base/hf_cache" OPENBLAS_NUM_THREADS=4
mkdir -p "$src/cost-results-$1"
cd "$src/cost-$1"
source slurm/env.sh
python scripts/replay_shortlists.py "$base/gradient_panel" "$src/cost-results-$1/replay.csv"
