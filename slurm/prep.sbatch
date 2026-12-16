#!/bin/bash
#SBATCH --job-name=plr-prep
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Data + offline representations (embeddings, warmup, gradients) + retrieval + test ref log-probs.
# Safe to resubmit: finished sub-steps are skipped.
set -euo pipefail
source slurm/env.sh
CFG=${CFG:-configs/prelim.json}
nvidia-smi
[ -f runs/prelim/data/stats.json ] || python scripts/build_data.py --config $CFG
python scripts/prepare.py --config $CFG "$@"
echo "PREP OK"
