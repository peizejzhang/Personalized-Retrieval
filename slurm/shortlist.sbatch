#!/bin/bash
#SBATCH --job-name=plr-shortlist
#SBATCH --time=00:45:00
#SBATCH --mem=24G
#SBATCH -c 4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
umask 077
src=$SLURM_SUBMIT_DIR
base=$(cat "$src/work-$1")
work="$base/gradient_panel"
dest="$src/shortlist-$1"
cd "$dest"
export VENV_DIR="$base/venv" HF_HOME="$base/hf_cache" USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=4
source slurm/env.sh
if [[ $2 == replay ]]; then
  test -s "$work/runs/contested/reps/gradient_queries.npy"
  mkdir -p runs
  for name in contested dpo_full shortlist_{10,40,60,80}; do
    mkdir -p "$work/runs/$name"
    if [[ ! -L runs/$name ]]; then ln -s "$work/runs/$name" runs/; fi
  done
  cmp "$src/gradient-$1/reference.npy" runs/dpo_full/reference.npy
  python scripts/shortlist_ablation.py --baseline runs/dpo_full --output results
  cat results/summary.csv
else
  idx=$SLURM_ARRAY_TASK_ID
  budgets=(10 40 60 80)
  n=${budgets[idx % 4]}
  user=$((100 + idx / 4))
  python scripts/dpo_panel.py --users "$user" --methods two_stage --shortlist "$n"
  out="scores/$n"
  mkdir -p "$out"
  cp "runs/shortlist_$n/${user}_two_stage."{json,npy} "$out/"
  if ((user == 100)); then cp "runs/shortlist_$n/settings.json" "$out/"; fi
  echo "COMPLETE $user $n"
fi
