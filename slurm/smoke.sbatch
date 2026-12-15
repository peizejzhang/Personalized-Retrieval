#!/bin/bash
#SBATCH --job-name=plr-smoke
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# Tiny end-to-end test on 0.5B (~10 min). Numbers are meaningless; it only checks the pipeline.
set -euo pipefail
source slurm/env.sh
nvidia-smi
CFG=configs/smoke.json
python scripts/build_data.py --config $CFG
python scripts/prepare.py --config $CFG
for m in base own random emb_user emb_sample grad_user grad_sample two_stage; do
  python scripts/train_eval.py --config $CFG --method $m
done
python scripts/summarize.py --config $CFG
echo "SMOKE OK"
