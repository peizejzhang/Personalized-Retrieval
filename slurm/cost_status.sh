#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
dir="cost-results-${1:?Missing stage ID}"
date
queue=$(squeue --me -o "%.16i %.15j %.10T %.10M %R")
echo "$queue"
count=$(awk '/^DIAGNOSTIC COMPLETE /{a[$3]=1} END{print length(a)}' logs/plr-cost-acc-*.out)
echo "Completed evaluations: $count/20"
if [[ -s $dir/retry.ids ]]; then
  read -r pool batch < "$dir/retry.ids"
  latest=""
  if [[ -s $dir/latest.ids ]]; then
    read -r latest < "$dir/latest.ids"
    echo "Latest retry batch: $latest"
  fi
  for log in logs/plr-cost-"$pool".out logs/plr-cost-acc-"$batch"_*.out logs/plr-cost-acc-"$latest"_*.out; do
    [[ -f $log ]] || continue
    grep -qE '^(COST CHECK COMPLETE|DIAGNOSTIC COMPLETE)' "$log" && continue
    if [[ -n $latest && $log == logs/plr-cost-acc-"$batch"_* ]]; then
      task=${log##*_}
      if [[ -f logs/plr-cost-acc-${latest}_$task ]] || grep -Eq "^[[:space:]]*${latest}_" <<<"$queue"; then
        echo "Historical log: $log (see retry batch $latest)"
        continue
      fi
    fi
    echo "$log"
    tail -c 260 "$log" | tail -3
    echo
  done
  if grep -qs 'COST CHECK COMPLETE pool' "logs/plr-cost-$pool.out"; then
    echo "Pool validation complete"
    if (( count == 20 )); then echo "ALL 20 COMPLETE"; fi
  fi
  if (( count < 20 )) && ! grep -q plr-cost <<<"$queue"; then
    echo "INCOMPLETE: no active cost jobs. Check the logs."
  fi
fi
