#!/bin/bash
#SBATCH --job-name=plr-panel
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-29%2
#SBATCH --output=logs/%x-%A_%a.out
# Submit only after all ten targets have been prepared.
set -euo pipefail
source slurm/env.sh
target=$((SLURM_ARRAY_TASK_ID / 3))
seed=$((SLURM_ARRAY_TASK_ID % 3))
for method in base own random emb_user emb_sample grad_user grad_sample two_stage oracle; do
  python scripts/train_eval.py --config configs/contested.json --method "$method" \
    "target_user_index=$target" "train_seed=$seed"
done
