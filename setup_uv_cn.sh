#!/usr/bin/env bash
set -euo pipefail

# China mirror settings for pip/uv index resolution.
export UV_DEFAULT_INDEX="https://pypi.tuna.tsinghua.edu.cn/simple"
export PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
export PIP_EXTRA_INDEX_URL="https://mirrors.aliyun.com/pypi/simple/"

uv venv .venv
source .venv/bin/activate

# Basic stack for activation collection + gguf decomposition.
uv pip install -U pip setuptools wheel
uv pip install numpy gguf safetensors sentencepiece "transformers>=5.6.0" torch

# Optional runtime for chat script.
uv pip install llama-cpp-python

echo "Environment ready."
echo "Activate with: source .venv/bin/activate"
