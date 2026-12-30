#!/bin/bash
# Label-agreement experiment: 10 target users (100-109) x 6 levels = 60 runs.
#   bash slurm/run_agreement.sh
# A short check job runs first; the runs start only if it succeeds, otherwise they are cancelled.
# Finished runs are skipped, so the same command can be repeated after a failure.
# Other GPU type: GPU=rtx_a6000 bash slurm/run_agreement.sh
set -euo pipefail
cd "$(dirname "$0")/.."
D=runs/contested
for f in $D/data/{pool.jsonl,test.jsonl,stats.json,user_weights.npy,train_z_scores.npy,test_z_scores.npy} \
         $D/data/own_user{100..109}.jsonl $D/reps/test_ref_logprobs.npy; do
  [ -s "$f" ] || { echo "MISSING $f (nothing submitted)"; exit 1; }
done
LEVELS=(100 90 80 70 60 50)
TODO=()
for ((I = 0; I < 60; I++)); do
  F=$(printf "$D/results_agreement/u%d_a%03d.json" $((100 + I / 6)) ${LEVELS[$((I % 6))]})
  [ -s "$F" ] || TODO+=($I)
done
[ ${#TODO[@]} -gt 0 ] || { echo "all 60 runs are already finished"; exit 0; }
mkdir -p logs
GRES=gpu:${GPU:-rtx_a4500}:1
C=$(sbatch --parsable --gres=$GRES slurm/agreement_check.sbatch)
J=$(sbatch --parsable --gres=$GRES --dependency=afterok:$C --kill-on-invalid-dep=yes \
    --array=$(IFS=,; echo "${TODO[*]}") slurm/agreement.sbatch)
echo "SUBMITTED check job $C, then ${#TODO[@]} runs as job $J"
