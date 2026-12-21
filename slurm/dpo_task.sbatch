#!/bin/bash
#SBATCH --job-name=plr-task
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH --time=00:45:00
#SBATCH --mem=24G
#SBATCH -c 4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
umask 077
src=$SLURM_SUBMIT_DIR
work=$(cat "$src/work-$1")
cd "$work"
source slurm/env.sh
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1
idx=$SLURM_ARRAY_TASK_ID
users=(100 101 102)
if [[ ${2:-} == ten ]]; then
  users=({100..109})
  (( idx >= 15 && idx < 50 )) || exit 2
fi
methods=(own random mean maxsim emb_user)
user=${users[idx / 5]}
method=${methods[idx % 5]}
name=${user}_$method
dest="$src/results-$1"
if [[ ${2:-} == ten ]]; then
  dest="$dest-ten"
  test -s "$dest/reference.npy"
  test -s runs/dpo_full/reference.npy
  cmp "$dest/reference.npy" runs/dpo_full/reference.npy
fi
mkdir -p "$dest"
echo "Job $SLURM_JOB_ID $name"
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
if (( idx == 0 )); then
  cp "$src/scripts/dpo_panel.py" scripts/dpo_panel.py
else
  test -s runs/dpo_full/100_own.json
fi
python scripts/dpo_panel.py --users "$user" --methods "$method"
cp "runs/dpo_full/$name.json" "runs/dpo_full/$name.npy" "$dest/"
if (( idx == 0 )); then
  cp runs/dpo_full/{reference.npy,settings.json} "$dest/"
fi
echo "TASK COMPLETE $name"
# The last successful writer validates all saved predictions and exports reports.
if (( idx > 0 )); then touch "$dest/100_own.done"; fi
touch "$dest/$name.done"
if [[ $(find "$dest" -name '*.done' | wc -l) -eq $((${#users[@]} * 5)) && ! -e "$dest/verified" ]] && mkdir "$dest/checking" 2>/dev/null; then
  trap 'rmdir "$dest/checking"' EXIT
  python scripts/check_dpo_scores.py
  python scripts/analyze_dpo_panel.py --users "${users[@]}"
  cp analysis/dpo_full/*.csv "$dest/"
  touch "$dest/verified"
  echo "DPO PANEL VERIFIED"
fi
