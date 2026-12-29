#!/usr/bin/env bash
# One-time Kaggle/Colab setup: install vLLM + requirements, uninstall torchao.
# Run once at the start of a session, before any GPU stage.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "=== Installing vLLM ==="
pip install -q vllm

echo "=== Installing requirements ==="
pip install -q -r requirements.txt

echo "=== Uninstalling torchao (fixes peft LoRA import error) ==="
pip uninstall -y torchao 2>/dev/null || true

echo "=== Setup complete ==="
python -c "import torch; print('torch', torch.__version__)"
python -c "import transformers; print('transformers', transformers.__version__)"
python -c "import peft; print('peft', peft.__version__)"
python -c "import vllm; print('vllm', vllm.__version__)"
