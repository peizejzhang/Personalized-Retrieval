#!/bin/bash
# Usage: bash slurm/panel_status.sh STAGE_ID
set -eu
cd "$(dirname "$0")/.."
dir="results-${1:?Missing staging job ID}"
date
squeue --me -o "%.18i %.10j %.10T %.10M %.10l %R"
count=0
for user in 100 101 102; do
  printf 'User %s | complete:' "$user"
  for method in own random mean maxsim emb_user; do
    if [[ -s "$dir/${user}_$method.json" && -s "$dir/${user}_$method.npy" ]]; then
      printf ' %s' "$method"
      count=$((count+1))
    fi
  done
  echo
done
echo "Completed: $count/15"
if [[ -e "$dir/verified" ]]; then
  echo "DPO PANEL VERIFIED"
else
  for log in logs/plr-task-*.out; do
    [[ -e $log ]] || continue
    if ! grep -q '^TASK COMPLETE' "$log"; then
      echo "$log"
      tail -c 220 "$log" | tail -2
    fi
  done
fi
