#!/bin/bash
#SBATCH --job-name=plr-features
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH --time=00:45:00
#SBATCH --mem=24G
#SBATCH -c 4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
umask 077
src=$SLURM_SUBMIT_DIR
base=$(cat "$src/work-$1")
dest="$src/gradient-$1"
work="$base/gradient_panel"
if [[ $2 == queries ]]; then
  test -f "$src/results-$1-ten/verified"
  mkdir -p "$work/runs/contested/reps" "$dest"
  cp -R "$src"/{plr,scripts,configs,slurm} "$work/"
  ln -sfn "$base/runs/contested/data" "$work/runs/contested/data"
  cp "$base"/runs/contested/reps/emb_y_{pool,panel}.npy "$work/runs/contested/reps/"
  mkdir -p "$work/runs/dpo_full"
  cp "$src/results-$1-ten/"*.{json,npy} "$work/runs/dpo_full/"
  cmp "$work/runs/dpo_full/reference.npy" "$base/runs/dpo_full/reference.npy"
  cp "$work/runs/dpo_full/"{settings.json,reference.npy} "$dest/"
fi
cd "$work"
export VENV_DIR="$base/venv" HF_HOME="$base/hf_cache" USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
source slurm/env.sh
python -c 'import torch; print(torch.cuda.get_device_name())'
if [[ $2 == queries ]]; then
  python scripts/prepare.py --config configs/contested.json --steps warmup micro_pairs=1
  cp runs/contested/reps/warmup_info.json "$dest/"
  part=queries
else
  part=$SLURM_ARRAY_TASK_ID
fi
python scripts/gradient_features.py "$part"
cp "runs/contested/reps/gradient_$part.json" "$dest/"
