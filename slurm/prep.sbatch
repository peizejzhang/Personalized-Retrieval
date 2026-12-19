#!/bin/bash
#SBATCH --job-name=plr-prep
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Data, offline representations (embeddings, warmup, gradients), retrieval, test reference scores.
# Finished sub-steps are skipped, so the job can simply be resubmitted after a failure.
# Usage: sbatch slurm/prep.sbatch [config.json] [key=value ...]
set -euo pipefail
source slurm/env.sh
CFG=configs/contested.json
if [[ "${1:-}" == *.json ]]; then CFG=$1; shift; fi
echo "config: $CFG $*"
nvidia-smi
python scripts/build_data.py --config $CFG --skip-existing "$@"
python scripts/prepare.py --config $CFG "$@"
echo "PREP OK"
