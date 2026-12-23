#!/bin/bash
#SBATCH --job-name=plr-verify
#SBATCH --partition=cpunodes
#SBATCH --time=00:10:00
#SBATCH --mem=6G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
umask 077
src=$SLURM_SUBMIT_DIR
base=$(cat "$src/work-$1")
cd "$src/shortlist-$1"
export VENV_DIR="$base/venv" HF_HOME="$base/hf_cache" OPENBLAS_NUM_THREADS=1
source slurm/env.sh
for n in 10 40 60 80; do
  for u in {100..109}; do
    test -s "runs/shortlist_$n/${u}_two_stage.json"
  done
  python scripts/check_dpo_scores.py --run-dir "runs/shortlist_$n"
done
echo "$SLURM_JOB_ID" > results/verified
