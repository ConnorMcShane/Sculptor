#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_ROOT="${PIXAL3D_ENGINE_ROOT:-$ROOT/engine/pixal3d-mlx}"
PYTHON="$ROOT/.inference-venv/bin/python"

if ! command -v uv >/dev/null 2>&1; then
  printf 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/\n' >&2
  exit 1
fi
if ! command -v git >/dev/null 2>&1; then
  printf 'Install Xcode Command Line Tools so git is available.\n' >&2
  exit 1
fi

if [[ ! -f "$ENGINE_ROOT/generate_pixal3d.py" ]]; then
  mkdir -p "$(dirname "$ENGINE_ROOT")"
  git clone --depth 1 https://github.com/lyonsno/pixal3d-mlx.git "$ENGINE_ROOT"
fi

if [[ ! -x "$PYTHON" ]]; then
  uv venv "$ROOT/.inference-venv" --python 3.12
fi

uv pip install --python "$PYTHON" -e "$ENGINE_ROOT" 'opencv-python<5'
printf '\nPixal3D-MLX runtime is installed in %s\n' "$ROOT/.inference-venv"