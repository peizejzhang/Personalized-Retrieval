#!/bin/bash
#SBATCH --job-name=plr-diag
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Gradient consistency diagnostic (a few dozen records). Writes only runs/contested/fast/diag_grads.json.
set -euo pipefail
source slurm/env.sh
nvidia-smi
python scripts/diag_grads.py --config configs/contested.json "$@"
echo "DIAG OK"
