#!/bin/bash
#SBATCH --job-name=plr-train
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH --output=logs/%x-%A_%a.out
# One array task per method: LoRA DPO on D_u* + selected records, then test accuracy.
set -euo pipefail
source slurm/env.sh
CFG=${CFG:-configs/prelim.json}
# optional first argument: a config file, e.g. sbatch slurm/prep.sbatch configs/contested.json
if [[ "${1:-}" == *.json ]]; then CFG=$1; shift; fi
echo "config: $CFG $*"
METHODS=(base own random emb_user emb_sample grad_user grad_sample two_stage oracle)
M=${METHODS[$SLURM_ARRAY_TASK_ID]}
echo "method=$M"; nvidia-smi
python scripts/train_eval.py --config $CFG --method $M "$@"
echo "TRAIN OK $M"
