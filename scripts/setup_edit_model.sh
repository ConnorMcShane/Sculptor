#!/usr/bin/env bash
# Sets up AI edits: creates .llm-venv (Python 3.12), installs the pinned mlx-vlm and mesh
# libraries, and downloads Qwen3.5-9B (4-bit) into the Hugging Face cache once.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="mlx-community/Qwen3.5-9B-4bit"

if [[ ! -x "$ROOT/.llm-venv/bin/python" ]]; then
  uv venv "$ROOT/.llm-venv" --python 3.12
fi
uv pip install --python "$ROOT/.llm-venv/bin/python" -r "$ROOT/backend/requirements-llm.txt"

"$ROOT/.llm-venv/bin/python" - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1])
print(f"Edit model ready at {path}")
PY
