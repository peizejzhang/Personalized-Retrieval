#!/bin/bash
#SBATCH --job-name=plr-agree-check
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
# Quick check before the label-agreement runs: builds the training set of all ten users, then
# trains and scores a tiny subset. The real runs start only if this job succeeds.
set -euo pipefail
source slurm/env.sh
nvidia-smi
for U in 0 1 2 3 4 5 6 7 8 9; do
  python scripts/agreement_train.py --config configs/contested.json --agreement 50 --dry-run target_user_index=$U
done
python scripts/agreement_train.py --config configs/contested.json --agreement 80 --check target_user_index=9
