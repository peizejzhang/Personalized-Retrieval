#!/bin/bash
#SBATCH --partition=gpunodes
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --output=logs/%x-%j.out
# One training-strength sweep job. Submitted by slurm/run_sweep.sh (which sets job name,
# GPU and time limit). Usage: sbatch slurm/sweep.sbatch <config.json> <method> [key=value ...]
set -euo pipefail
source slurm/env.sh
CFG=$1; M=$2; shift 2
echo "config: $CFG method=$M $*"
nvidia-smi
python scripts/train_eval.py --config $CFG --method $M "$@"
echo "SWEEP OK $M $*"
