#!/usr/bin/env bash
# Regenerate engine_patches/pixal3d-mlx.patch from local edits to the engine clone.
# Run after any change to the upstream files in engine/pixal3d-mlx.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_ROOT="${PIXAL3D_ENGINE_ROOT:-$ROOT/engine/pixal3d-mlx}"
BASE="$(cat "$ROOT/engine_patches/BASE_COMMIT")"
PATCH="$ROOT/engine_patches/pixal3d-mlx.patch"

git -C "$ENGINE_ROOT" diff "$BASE" -- generate.py generate_pixal3d.py resume_pixal3d.py > "$PATCH"
printf 'Wrote %s (%s lines)\n' "$PATCH" "$(wc -l < "$PATCH" | tr -d ' ')"
