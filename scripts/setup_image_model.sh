#!/usr/bin/env bash
# Sets up the local image model (FLUX.2 klein 4B, 4-bit) for Sculptor's image jobs.
# Creates .image-venv, installs the pinned mflux, and saves the quantised model once.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STUDIO_HOME="${PIXAL3D_STUDIO_HOME:-$HOME/Library/Application Support/Pixal3D Studio}"
MODEL_DIR="$STUDIO_HOME/models/flux2-klein-4b-q4"

if [[ ! -x "$ROOT/.image-venv/bin/python" ]]; then
  uv venv "$ROOT/.image-venv" --python 3.12
fi
uv pip install --python "$ROOT/.image-venv/bin/python" -r "$ROOT/backend/requirements-image.txt"

if [[ -f "$MODEL_DIR/mflux_model.json" ]]; then
  printf 'Image model already saved at %s\n' "$MODEL_DIR"
else
  mkdir -p "$STUDIO_HOME/models"
  "$ROOT/.image-venv/bin/mflux-save" --model flux2-klein-4b -q 4 --path "$MODEL_DIR"
fi
printf 'Image model ready.\n'
