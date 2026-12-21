# Sourced by every job script. Paths are relative to the repo root.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_DIR
export VENV_DIR="${VENV_DIR:-$REPO_DIR/venv}"
export PIP_CACHE_DIR="$REPO_DIR/.pip_cache"
export XDG_CACHE_HOME="$REPO_DIR/.cache"
# Home quota is full: point HOME and every tool cache (triton, torch inductor, matplotlib, ...) into the repo dir.
export HOME="$REPO_DIR/.home"
export TRITON_CACHE_DIR="$REPO_DIR/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$REPO_DIR/.cache/torchinductor"
export MPLCONFIGDIR="$REPO_DIR/.cache/matplotlib"
export CUDA_CACHE_PATH="$REPO_DIR/.cache/nv"
mkdir -p "$HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
export HF_HOME="${HF_HOME:-$REPO_DIR/hf_cache}"
export HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# Activate without bin/activate: that script hard-codes the path where the venv was created,
# so this keeps working after the whole directory is moved (e.g. to a new scratch dir).
export VIRTUAL_ENV="$VENV_DIR"
export PATH="$VENV_DIR/bin:$PATH"
unset PYTHONHOME
cd "$REPO_DIR"
