#!/bin/bash
#SBATCH --job-name=plr-variants
#SBATCH --partition=gpunodes
#SBATCH --gres=gpu:rtx_a4500:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
# Retrieval-only diagnostics: response-only / prompt-only embeddings, MaxSim vs mean-sim.
set -euo pipefail
source slurm/env.sh
python scripts/retrieval_variants.py --config ${CFG:-configs/prelim.json}
echo "VARIANTS OK"
