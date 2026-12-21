#!/bin/bash
#SBATCH --job-name=plr-dpo
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# One writer per run directory. Re-submit this job to resume incomplete evaluations.
set -euo pipefail
umask 077
src=$SLURM_SUBMIT_DIR
if [[ $# -gt 0 ]]; then
  cd "$(cat "$src/work-$1")"
  mkdir -p "$src/results-$SLURM_JOB_ID"
  copy_results() {
    cp -R analysis "$src/results-$SLURM_JOB_ID/"
    if [[ -d runs/dpo_full ]]; then cp runs/dpo_full/*.json "$src/results-$SLURM_JOB_ID/"; fi
  }
  trap copy_results EXIT
fi
source slurm/env.sh
export HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
python scripts/build_data.py --config configs/contested.json --skip-existing
python scripts/prepare.py --config configs/contested.json --steps embed
python scripts/compare_embeddings.py
python scripts/dpo_panel.py --users 100 101 102
python scripts/check_dpo_scores.py
python scripts/analyze_dpo_panel.py --users 100 101 102
echo "DPO PANEL COMPLETE"
