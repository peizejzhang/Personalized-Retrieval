#!/bin/bash
set -euo pipefail
umask 077
src=$PWD
base=$(cat "$src/work-$1")
dest="$src/gradient-$1"
cd "$base/gradient_panel"
export VENV_DIR="$base/venv" HF_HOME="$base/hf_cache" USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
source slurm/env.sh
mkdir -p analysis/dpo_full
python scripts/check_dpo_scores.py
python scripts/analyze_dpo_panel.py --gradients --users {100..109}
test "$(wc -l < analysis/dpo_full/scores.csv)" -eq 81
cp analysis/dpo_full/*.csv "$dest/"
touch "$dest/verified"
echo "GRADIENT PANEL VERIFIED"
