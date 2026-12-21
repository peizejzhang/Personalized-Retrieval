#!/bin/bash
# Usage: bash slurm/status.sh STAGE_JOB_ID GPU_JOB_ID
set -eu
cd "$(dirname "$0")/.."
stage=${1:?Missing staging job ID}
gpu=${2:?Missing GPU job ID}
date
queue=$(squeue --me -h -o '%i %T %M %S %R')
for job in "$stage" "$gpu"; do
  if [[ $job == "$stage" ]]; then
    file="logs/plr-stage-$job.out"
    marker='DATA READY'
  else
    file="logs/plr-dpo-$job.out"
    marker='DPO PANEL COMPLETE'
  fi
  echo "Job $job"
  line=$(awk -v id="$job" '$1==id' <<<"$queue")
  if [[ -n $line ]]; then
    echo "ID STATE ELAPSED START NODE/REASON"
    echo "$line"
  elif grep -Fxq "$marker" "$file" 2>/dev/null; then
    if [[ $job == "$gpu" ]] && [[ ! -s results-$gpu/analysis/dpo_full/scores.csv || ! -s results-$gpu/analysis/dpo_full/within_user.csv ]]; then
      echo "Check report export: output files missing"
    else
      echo "$marker"
    fi
  else
    echo "Not queued and no success marker. Check logs or job state."
    scontrol show job "$job" 2>/dev/null | grep JobState || true
  fi
  if [[ -f $file ]]; then tail -c 600 "$file" | tail -4; echo; fi
done
