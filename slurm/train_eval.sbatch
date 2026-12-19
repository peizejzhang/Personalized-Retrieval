#!/bin/bash
#SBATCH --job-name=plr-train
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/%x-%A_%a.out
# One array task per method: LoRA DPO on D_u* + selected pairs, then test accuracy.
# Usage: sbatch slurm/train_eval.sbatch [config.json] [key=value ...]
#        sbatch --array=8 slurm/train_eval.sbatch     (one method only; index into METHODS)
set -euo pipefail
source slurm/env.sh
CFG=configs/contested.json
if [[ "${1:-}" == *.json ]]; then CFG=$1; shift; fi
METHODS=(base own random emb_user emb_sample grad_user grad_sample two_stage oracle)
M=${METHODS[$SLURM_ARRAY_TASK_ID]}
echo "config: $CFG $* method=$M"
nvidia-smi
python scripts/train_eval.py --config $CFG --method $M "$@"
echo "TRAIN OK $M"
