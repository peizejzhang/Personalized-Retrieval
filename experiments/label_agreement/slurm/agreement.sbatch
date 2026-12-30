#!/bin/bash
#SBATCH --job-name=plr-agree
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%A_%a.out
# One array task = one target user x one label-agreement level (see scripts/agreement_train.py).
# Task index = 6 * target_user_index + level index. Submitted by slurm/run_agreement.sh.
set -euo pipefail
source slurm/env.sh
LEVELS=(100 90 80 70 60 50)
I=$SLURM_ARRAY_TASK_ID
nvidia-smi
python scripts/agreement_train.py --config configs/contested.json --agreement ${LEVELS[$((I % 6))]} target_user_index=$((I / 6))
echo "AGREE OK $I"
