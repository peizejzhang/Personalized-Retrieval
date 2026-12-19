#!/bin/bash
# Submit the full experiment: prep, then the 9 method jobs once prep succeeds.
# Extra arguments are config overrides, e.g.: bash slurm/submit_all.sh target_user_index=3
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
P=$(sbatch --parsable slurm/prep.sbatch configs/contested.json "$@")
echo "prep job: $P"
T=$(sbatch --parsable --dependency=afterok:$P slurm/train_eval.sbatch configs/contested.json "$@")
echo "train/eval array job: $T (starts after $P finishes OK)"
