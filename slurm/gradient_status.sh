#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
dest="gradient-${1:?Missing staging ID}"
date
squeue --me -o "%.20i %.16j %.10T %.10M %R"
echo "Pool shards: $(find "$dest" -name 'gradient_[0-3].json' | wc -l)/4"
echo "New evaluations: $(find "$dest" -name '*.done' | wc -l)/30"
for u in {100..109}; do
  printf 'User %d | complete:' "$u"
  for m in grad_user grad_sample two_stage; do
    if [[ -s "$dest/${u}_$m.done" ]]; then printf ' %s' "$m"; fi
  done
  echo
done
if [[ -f "$dest/verified" ]]; then
  echo "GRADIENT PANEL VERIFIED"
else
  for f in logs/plr-{features,gradient}-*.out; do
    [[ -e $f ]] || continue
    if ! grep -qE '^(TASK|FEATURES) COMPLETE' "$f" || grep -q 'Traceback' "$f"; then
      echo "$f"
      tail -c 180 "$f"
      echo
    fi
  done
fi
