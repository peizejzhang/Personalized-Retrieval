#!/bin/bash
#SBATCH --job-name=plr-cost
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH --time=01:15:00
#SBATCH --mem=24G
#SBATCH -c 4
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
umask 077
src=$SLURM_SUBMIT_DIR
base=$(cat "$src/work-$1")
work="$base/gradient_panel"
export VENV_DIR="$base/venv" HF_HOME="$base/hf_cache" USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd "$src/cost-$1"
source slurm/env.sh
mode=${2:-probe}
out="$work/cost_v1"
dest="$src/cost-results-$1"
mkdir -p "$out" "$dest"
test -s "$work/runs/contested/reps/warmup_adapter/adapter_model.safetensors"
export_report() {
  for file in "$out/coverage.csv" "$out/$mode.json"; do
    if [[ -f $file ]]; then cp "$file" "$dest/"; fi
  done
}
trap export_report EXIT
python scripts/gradient_cost.py --work "$work" --out "$out" --mode "$mode"
echo "COST CHECK COMPLETE $mode"
