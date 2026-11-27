#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=/home/Jiali_Wang/workspace/cells-laguerre
STORAGE_ROOT=/media/Jiali_Wang/Data/cells-laguerre
CONDA_SH=/home/Jiali_Wang/tools/miniconda3/etc/profile.d/conda.sh

if [[ ! -f "$CONDA_SH" ]]; then
  echo "Conda initialization script not found: $CONDA_SH" >&2
  exit 1
fi
if [[ ! -d "$PROJECT_ROOT" ]]; then
  echo "Project directory not found: $PROJECT_ROOT" >&2
  exit 1
fi
if [[ ! -w "$STORAGE_ROOT" ]]; then
  echo "Storage directory is not writable: $STORAGE_ROOT" >&2
  exit 1
fi

source "$CONDA_SH"
source "$PROJECT_ROOT/configs/paths.server.env"

mkdir -p \
  "$CELLS_LAGUERRE_DATA_ROOT/raw/monuseg" \
  "$CELLS_LAGUERRE_DATA_ROOT/raw/puma" \
  "$CELLS_LAGUERRE_DATA_ROOT/processed" \
  "$CELLS_LAGUERRE_DOWNLOAD_ROOT" \
  "$CELLS_LAGUERRE_CHECKPOINT_ROOT" \
  "$CELLS_LAGUERRE_RUN_ROOT" \
  "$TORCH_HOME" "$HF_HOME" "$PIP_CACHE_DIR"

if conda env list | awk '{print $1}' | grep -qx cells-laguerre; then
  echo "Conda environment cells-laguerre already exists; leaving it unchanged."
else
  conda create -n cells-laguerre python=3.10 pip -y
fi

conda run -n cells-laguerre python -m pip install --upgrade pip
conda run -n cells-laguerre python -m pip install \
  torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu118
conda run -n cells-laguerre python -m pip install \
  -r "$PROJECT_ROOT/environment/requirements-server.txt"

conda env config vars set -n cells-laguerre \
  CELLS_LAGUERRE_PROJECT_ROOT="$CELLS_LAGUERRE_PROJECT_ROOT" \
  CELLS_LAGUERRE_STORAGE_ROOT="$CELLS_LAGUERRE_STORAGE_ROOT" \
  CELLS_LAGUERRE_DATA_ROOT="$CELLS_LAGUERRE_DATA_ROOT" \
  CELLS_LAGUERRE_DOWNLOAD_ROOT="$CELLS_LAGUERRE_DOWNLOAD_ROOT" \
  CELLS_LAGUERRE_CHECKPOINT_ROOT="$CELLS_LAGUERRE_CHECKPOINT_ROOT" \
  CELLS_LAGUERRE_RUN_ROOT="$CELLS_LAGUERRE_RUN_ROOT" \
  TORCH_HOME="$TORCH_HOME" HF_HOME="$HF_HOME" PIP_CACHE_DIR="$PIP_CACHE_DIR"

echo "Independent environment created. Run: conda activate cells-laguerre"
