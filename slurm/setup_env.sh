#!/bin/bash
# Run ONCE on the login node (comps0): bash slurm/setup_env.sh
# Creates the venv, installs packages, downloads data + models so GPU jobs need no internet.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_DIR/venv}"
export PIP_CACHE_DIR="$REPO_DIR/.pip_cache" XDG_CACHE_HOME="$REPO_DIR/.cache"
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "ERROR: need Python >= 3.10"; exit 1; }
echo "Using $PY ($($PY --version))"
[ -d "$VENV_DIR" ] || "$PY" -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
pip install --upgrade pip
pip install -r "$REPO_DIR/requirements.txt"
export HF_HOME="${HF_HOME:-$REPO_DIR/hf_cache}" HF_HUB_DISABLE_XET=1
cd "$REPO_DIR"
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct", "BAAI/bge-small-en-v1.5"]:
    print("downloading", m); snapshot_download(m)
from plr.data import load_split
for s in ["train", "test"]:
    print(s, load_split("data", s).shape)
PY
echo "SETUP OK"
