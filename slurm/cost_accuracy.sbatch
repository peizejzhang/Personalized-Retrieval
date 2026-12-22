#!/bin/bash
#SBATCH --job-name=plr-cost-acc
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH --time=00:45:00
#SBATCH --mem=24G
#SBATCH -c 4
#SBATCH --output=logs/%x-%A_%a.out
# Run validated changed orders only. IDs 0-9 are Two-stage, 10-19 Gradient Sample.
set -euo pipefail
umask 077
src=$SLURM_SUBMIT_DIR
base=$(cat "$src/work-$1")
work="$base/gradient_panel"
dest="$src/cost-results-$1"
export VENV_DIR="$base/venv" HF_HOME="$base/hf_cache" USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
cd "$src/cost-$1"
source slurm/env.sh
idx=$SLURM_ARRAY_TASK_ID
(( idx >= 0 && idx < 20 )) || exit 2
method=two_stage
if (( idx >= 10 )); then method=grad_sample; fi
user=$((100 + idx % 10))
python scripts/dpo_panel.py --cost-work "$work" --users "$user" --methods "$method"
name=${user}_$method
if [[ -f "$work/runs/dpo_direction/$name.json" ]]; then
  cp "$work/runs/dpo_direction/$name."{json,npy} "$dest/"
fi
echo "DIAGNOSTIC COMPLETE $name"
