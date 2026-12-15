#!/bin/bash
# Submit the full preliminary run: prep, then the 8 method jobs once prep succeeds.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
P=$(sbatch --parsable slurm/prep.sbatch)
echo "prep job: $P"
T=$(sbatch --parsable --dependency=afterok:$P slurm/train_eval.sbatch)
echo "train/eval array job: $T (starts after $P finishes OK)"
