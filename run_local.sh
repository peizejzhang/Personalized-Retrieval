#!/bin/bash
# Run the whole pipeline sequentially on one machine (any CUDA GPU with >= 20 GB).
# Usage: bash run_local.sh [config.json] [key=value ...]
#   bash run_local.sh                                  # full experiment, target user index 0
#   bash run_local.sh configs/smoke.json               # quick check with Qwen2.5-0.5B
#   bash run_local.sh configs/contested.json target_user_index=3
set -euo pipefail
cd "$(dirname "$0")"
CFG=configs/contested.json
if [[ "${1:-}" == *.json ]]; then CFG=$1; shift; fi
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
python scripts/build_data.py --config $CFG --skip-existing "$@"
python scripts/prepare.py --config $CFG "$@"
for m in base own random emb_user emb_sample grad_user grad_sample two_stage oracle; do
  python scripts/train_eval.py --config $CFG --method $m "$@"
done
python scripts/summarize.py --config $CFG "$@"
