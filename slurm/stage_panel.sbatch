#!/bin/bash
#SBATCH --job-name=plr-stage
#SBATCH --partition=cpunodes
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
umask 077
src=$SLURM_SUBMIT_DIR
work=$(mktemp -d "${1:?Pass a scratch parent}/plr-$USER.XXXXXXXX")
echo "$work" > "$src/work-$SLURM_JOB_ID"
cp -R "$src"/{slurm,scripts,configs,plr,requirements.txt} "$work/"
cd "$work"
mkdir analysis logs
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_DISABLE_PROGRESS_BARS=1 PIP_NO_CACHE_DIR=1
export PYTHONUNBUFFERED=1 PIP_PROGRESS_BAR=off
bash slurm/setup_env.sh
source slurm/env.sh
python scripts/build_data.py --config configs/contested.json
echo "DATA READY"
