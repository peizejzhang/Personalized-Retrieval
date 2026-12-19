#!/bin/bash
#SBATCH --job-name=plr-smoke
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# Tiny end-to-end check with Qwen2.5-0.5B. Numbers are meaningless.
set -euo pipefail
source slurm/env.sh
nvidia-smi
bash run_local.sh configs/smoke.json
echo "SMOKE OK"
