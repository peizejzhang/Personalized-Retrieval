# Sourced by every job script. Paths are relative to the repo root.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_DIR
export VENV_DIR="${VENV_DIR:-$REPO_DIR/venv}"
export PIP_CACHE_DIR="$REPO_DIR/.pip_cache"
export XDG_CACHE_HOME="$REPO_DIR/.cache"
export HF_HOME="${HF_HOME:-$REPO_DIR/hf_cache}"
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
source "$VENV_DIR/bin/activate"
cd "$REPO_DIR"
