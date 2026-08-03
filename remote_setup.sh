#!/usr/bin/env bash
set -euo pipefail

echo "========================================================"
echo "Initializing Python 3.12 GPU Virtual Environment via uv"
echo "========================================================"

if ! command -v uv &> /dev/null; then
    echo "Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

VENV_DIR="$HOME/.venvs/stock-predictor-gpu"

echo "Creating isolated Python 3.12 environment at $VENV_DIR..."
uv venv --python 3.12 "$VENV_DIR"

source "$VENV_DIR/bin/activate"

echo "Installing PyTorch with CUDA 12.4 support..."
uv pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu124

echo "Installing TensorFlow and project dependencies..."
uv pip install numpy pandas fastapi "uvicorn[standard]" pydantic mysql-connector-python tensorflow pytest

echo "Checking GPU Framework status:"
python -c "
import torch
print('PyTorch Version:', torch.__version__)
print('CUDA Available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU Device:', torch.cuda.get_device_name(0))

import tensorflow as tf
print('TensorFlow Version:', tf.__version__)
print('GPU Devices:', tf.config.list_physical_devices('GPU'))
"

echo "========================================================"
echo "Remote GPU Environment Ready!"
echo "========================================================"
