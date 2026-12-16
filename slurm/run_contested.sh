#!/bin/bash
# Contested-pair experiment (configs/contested.json): new pool, new warmup + gradients,
# all 8 methods for target index 0 (user 100). Results go to runs/contested/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
P=$(sbatch --parsable --job-name=plr-prep-c slurm/prep.sbatch configs/contested.json)
echo "prep job (contested): $P"
T=$(sbatch --parsable --job-name=plr-train-c --dependency=afterok:$P slurm/train_eval.sbatch configs/contested.json)
echo "train/eval array (contested): $T (starts after $P finishes OK)"
