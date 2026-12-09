#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_ROOT="${PIXAL3D_ENGINE_ROOT:-$ROOT/engine/pixal3d-mlx}"
PYTHON="$ROOT/.inference-venv/bin/python"
ENGINE_COMMIT="$(cat "$ROOT/engine_patches/BASE_COMMIT")"
PATCH="$ROOT/engine_patches/pixal3d-mlx.patch"

if ! command -v uv >/dev/null 2>&1; then
  printf 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/\n' >&2
  exit 1
fi
if ! command -v git >/dev/null 2>&1; then
  printf 'Install Xcode Command Line Tools so git is available.\n' >&2
  exit 1
fi

# Pinned upstream engine, plus Sculptor's patch on top of it.
if [[ ! -f "$ENGINE_ROOT/generate_pixal3d.py" ]]; then
  mkdir -p "$(dirname "$ENGINE_ROOT")"
  git clone https://github.com/lyonsno/pixal3d-mlx.git "$ENGINE_ROOT"
fi
# A shallow or older clone may not hold the pinned commit yet.
if ! git -C "$ENGINE_ROOT" cat-file -e "$ENGINE_COMMIT^{commit}" 2>/dev/null; then
  git -C "$ENGINE_ROOT" fetch --quiet --depth 1 origin "$ENGINE_COMMIT"
fi
git -C "$ENGINE_ROOT" checkout --quiet "$ENGINE_COMMIT"

if git -C "$ENGINE_ROOT" apply --reverse --check "$PATCH" >/dev/null 2>&1; then
  printf 'Engine patch already applied: %s\n' "$PATCH"
elif git -C "$ENGINE_ROOT" apply --check "$PATCH" >/dev/null 2>&1; then
  git -C "$ENGINE_ROOT" apply "$PATCH"
  printf 'Applied engine patch: %s\n' "$PATCH"
else
  printf 'Engine patch %s does not apply to %s at %s.\n' "$PATCH" "$ENGINE_ROOT" "$ENGINE_COMMIT" >&2
  printf 'Edit the engine, then run scripts/refresh_engine_patch.sh, or reset the engine clone.\n' >&2
  exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
  uv venv "$ROOT/.inference-venv" --python 3.12
fi

uv pip install --python "$PYTHON" -e "$ENGINE_ROOT" 'opencv-python<5'
# MoGe-2 weights ship as PyTorch checkpoints; moge-mlx loads them with torch (CPU).
uv pip install --python "$PYTHON" torch
printf '\nPixal3D-MLX runtime is installed in %s\n' "$ROOT/.inference-venv"
