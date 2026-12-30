#!/bin/bash
# Run every method for additional target users (default: indices 1-9; index 0 = user 100 is done).
# Usage: bash slurm/run_targets.sh            -> targets 1..9
#        bash slurm/run_targets.sh 3 7 9      -> only those indices
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
IDX=("$@")
[ ${#IDX[@]} -eq 0 ] && IDX=(1 2 3 4 5 6 7 8 9)
for i in "${IDX[@]}"; do
  P=$(sbatch --parsable --job-name=plr-prep-t$i slurm/prep.sbatch target_user_index=$i)
  T=$(sbatch --parsable --job-name=plr-train-t$i --dependency=afterok:$P slurm/train_eval.sbatch target_user_index=$i)
  echo "target index $i: prep $P, train/eval array $T"
done
