#!/bin/bash
# Prepare the shared pool once before preparing target-specific selections.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
first=$(sbatch --parsable slurm/prep.sbatch configs/contested.json target_user_index=0)
dependencies="afterok:${first%%;*}"
for target in {1..9}; do
  job=$(sbatch --parsable --dependency="afterok:${first%%;*}" slurm/prep.sbatch \
    configs/contested.json "target_user_index=$target")
  dependencies="$dependencies:${job%%;*}"
done
echo "Preparation dependencies: $dependencies"
sbatch --dependency="$dependencies" slurm/panel.sbatch
