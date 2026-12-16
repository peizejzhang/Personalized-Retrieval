#!/bin/bash
# v2 retrieval rules (responses-only embeddings + mean-sim): re-embed, re-retrieve
# (into selections_v2) and retrain the 4 methods whose selections change:
# emb_user(3), emb_sample(4), grad_sample(6), two_stage(7). Warmup/gradients/ref are reused.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
P=$(sbatch --parsable slurm/prep.sbatch)
echo "prep job (v2 embeddings + retrieval): $P"
T=$(sbatch --parsable --array=3,4,6,7 --dependency=afterok:$P slurm/train_eval.sbatch)
echo "train/eval for emb_user, emb_sample, grad_sample, two_stage: $T (starts after $P finishes OK)"
