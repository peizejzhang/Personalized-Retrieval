#!/bin/bash
#SBATCH --job-name=plr-gradient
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
cd "$base/gradient_panel"
export VENV_DIR="$base/venv" HF_HOME="$base/hf_cache" USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
source slurm/env.sh
idx=$SLURM_ARRAY_TASK_ID
(( idx < 30 )) || exit 2
methods=(grad_user grad_sample two_stage)
user=$((100 + idx / 3))
method=${methods[idx % 3]}
name=${user}_$method
echo "Job $SLURM_JOB_ID $name"
cmp "$dest/reference.npy" runs/dpo_full/reference.npy
if (( idx == 0 )); then
  cp "$src"/scripts/{dpo_panel,analyze_dpo_panel}.py scripts/
else
  test -s "$dest/100_grad_user.done"
fi
python scripts/dpo_panel.py --users "$user" --methods "$method"
cp "runs/dpo_full/$name.json" "runs/dpo_full/$name.npy" "$dest/"
echo "$SLURM_JOB_ID" > "$dest/$name.done"
echo "TASK COMPLETE $name"
if [[ $(find "$dest" -name '*.done' | wc -l) -eq 30 && ! -e "$dest/verified" ]] && mkdir "$dest/checking" 2>/dev/null; then
  trap 'rmdir "$dest/checking"' EXIT
  python scripts/check_dpo_scores.py
  python scripts/analyze_dpo_panel.py --gradients --users {100..109}
  cp analysis/dpo_full/*.csv "$dest/"
  touch "$dest/verified"
  echo "GRADIENT PANEL VERIFIED"
fi
