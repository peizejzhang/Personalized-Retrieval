#!/bin/bash
#SBATCH --job-name=plr-fast2s
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Two-stage retrieval with gradients only for shortlisted candidates and no DPO scalar.
# Compares with the existing full-pool run; writes only to runs/contested/fast/.
set -euo pipefail
source slurm/env.sh
nvidia-smi
python scripts/two_stage_fast.py --config configs/contested.json "$@"
echo "FAST OK"
