#!/bin/zsh
set -e
cd "$(dirname "$0")"
export UV_CACHE_DIR="$PWD/.cache/uv"
export PATH="/opt/homebrew/bin:$HOME/.local/bin:$PATH"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
uv run --python 3.13 --with-requirements requirements.txt python train.py "$@"
