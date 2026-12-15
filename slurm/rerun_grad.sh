#!/bin/bash
# Recompute the gradient branch (warmup -> gradients -> retrieval) and retrain
# grad_user, grad_sample, two_stage (array indices 5-7). Embeddings, test reference
# scores and the other 5 methods are kept.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
R=runs/prelim/reps
rm -rf "$R/warmup_adapter" "$R/warmup_info.json" "$R/grad_pool.npy" "$R"/grad_own_user*.npy
P=$(sbatch --parsable slurm/prep.sbatch)
echo "prep job (gradient branch): $P"
T=$(sbatch --parsable --array=5-7 --dependency=afterok:$P slurm/train_eval.sbatch)
echo "train/eval for grad_user, grad_sample, two_stage: $T (starts after $P finishes OK)"
