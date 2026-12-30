#!/bin/bash
# Training-strength sweep on the contested setting, target index 0 (user 100):
# methods oracle + two_stage, epochs {3,6,10} x lr {5e-5,2e-4} = 12 jobs.
# Reuses data, representations and selections of the existing contested run.
# Time limits are set from the measured train/eval time of the existing oracle run, so
# short jobs can be backfilled. Override the GPU with: GPU=rtx_4090 bash slurm/run_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
CFG=configs/contested.json
GPU=${GPU:-rtx_a4500}
REF=runs/contested/results_v2/oracle.json
for f in runs/contested/selections_v2/two_stage.json runs/contested/reps/test_ref_logprobs.npy "$REF"; do
  [ -e "$f" ] || { echo "missing $f: run this from the repo dir that holds the contested run"; exit 1; }
done
for E in 3 6 10; do
  # minutes = 1.5 x (eval + train-pair eval + train * E/3) + 15, from the old oracle run
  MIN=$(python3 -c "import json; r=json.load(open('$REF')); print(int(1.5*(2*r['eval_s'] + r['train_s']*$E/3)/60) + 15)")
  for LR in 5e-5 2e-4; do
    for M in oracle two_stage; do
      J=$(sbatch --parsable --job-name=plr-sw-$M-e$E-lr$LR --gres=gpu:$GPU:1 --time=$MIN \
          slurm/sweep.sbatch $CFG $M epochs=$E lr=$LR result_tag=e${E}_lr$LR)
      echo "$M epochs=$E lr=$LR time=${MIN}min job=$J"
    done
  done
done
