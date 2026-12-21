#!/bin/bash
# Run from the same login directory as the verified ten-user panel.
set -euo pipefail
umask 077
stage=${1:?Missing staging ID}
dest="gradient-$stage"
test -f "results-$stage-ten/verified"
test -s "$dest/gradient_queries.json"
mkdir "$dest/submission"
submit() {
  local id
  id=$(sbatch --parsable --kill-on-invalid-dep=yes "$@")
  echo "${id%%;*}"
}
shards=$(submit --array=0-3%2 slurm/gradient_features.sbatch "$stage" pool)
echo "$shards" | tee "$dest/submission/shards"
first=$(submit --dependency="afterok:$shards" --array=0 slurm/gradient_train.sbatch "$stage")
echo "$first" | tee "$dest/submission/first"
rest=$(submit --dependency="afterok:$first" --array=1-29%2 slurm/gradient_train.sbatch "$stage")
echo "$rest" | tee "$dest/submission/rest"
