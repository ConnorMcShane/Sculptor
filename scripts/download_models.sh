#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINE_ROOT="${PIXAL3D_ENGINE_ROOT:-$ROOT/engine/pixal3d-mlx}"
HF="$ROOT/.inference-venv/bin/hf"
HUB="$HOME/.cache/huggingface/hub"
PIXAL="$HUB/models--TencentARC--Pixal3D/snapshots/0b31f9160aa400719af409098bff7936a932f726/ckpts"
LARGE="$HUB/models--microsoft--TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96/ckpts"
TRELLIS4B="$HUB/models--microsoft--TRELLIS.2-4B/snapshots/af44b45f2e35a493886929c6d786e563ec68364d/ckpts"

if [[ -n "${HFTOKEN:-}" && -z "${HF_TOKEN:-}" ]]; then
  export HF_TOKEN="$HFTOKEN"
fi
DINOV3_ALLOWED=false
if [[ -n "${HF_TOKEN:-}" ]]; then
  DINOV3_ALLOWED=true
elif "$HF" auth whoami >/dev/null 2>&1; then
  DINOV3_ALLOWED=true
  printf 'Using the saved Hugging Face CLI login for approved model downloads.\n'
else
  export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
  printf 'No explicit HF_TOKEN supplied; downloading public files without cached credentials.\n'
fi
if [[ ! -x "$HF" ]]; then
  printf 'Hugging Face CLI is missing. Install the Pixal3D runtime first.\n' >&2
  exit 1
fi

FREE_BYTES="$(df -Pk "$HOME" | awk 'NR == 2 { print $4 * 1024 }')"
if (( FREE_BYTES < 27000000000 )); then
  printf 'Model setup needs about 27 GB free; only %s bytes are available.\n' "$FREE_BYTES" >&2
  exit 1
fi

"$HF" download TencentARC/Pixal3D --revision 0b31f9160aa400719af409098bff7936a932f726
if [[ "$DINOV3_ALLOWED" == true ]]; then
  DINOV3_READY=true
  if ! "$HF" download facebook/dinov3-vitl16-pretrain-lvd1689m; then
    DINOV3_READY=false
    printf '\nDINOv3 is still gated or unavailable. Continuing with accessible local dependencies.\n'
  fi
else
  DINOV3_READY=false
  printf 'Skipping gated DINOv3 until access is approved and an explicit token is available.\n'
fi

if [[ ! -f "$PIXAL/ss_dec_conv3d_16l8_fp16.safetensors" && ! -f "$LARGE/ss_dec_conv3d_16l8_fp16.safetensors" ]]; then
  "$HF" download microsoft/TRELLIS-image-large --revision 25e0d31ffbebe4b5a97464dd851910efc3002d96 \
    --include ckpts/ss_dec_conv3d_16l8_fp16.safetensors
fi
if [[ ! -f "$PIXAL/tex_dec_next_dc_f16c32_fp16.safetensors" && ! -f "$TRELLIS4B/tex_dec_next_dc_f16c32_fp16.safetensors" ]]; then
  "$HF" download microsoft/TRELLIS.2-4B --revision af44b45f2e35a493886929c6d786e563ec68364d \
    --include ckpts/tex_dec_next_dc_f16c32_fp16.safetensors
fi

# MoGe-2 estimates the camera field of view (MIT licence, public, no token needed).
"$HF" download Ruicheng/moge-2-vitl

NAF_DIR="$ENGINE_ROOT/weights"
mkdir -p "$NAF_DIR"
if [[ ! -f "$NAF_DIR/naf_release.safetensors" ]]; then
  if [[ ! -f "$NAF_DIR/naf_release.pth" ]]; then
    curl --fail --location --progress-bar \
      https://github.com/valeoai/NAF/releases/download/model/naf_release.pth \
      --output "$NAF_DIR/naf_release.pth"
  fi
  uv run --no-project --with torch --with safetensors --with numpy --python 3.12 \
    "$ROOT/scripts/convert_naf.py" "$NAF_DIR/naf_release.pth" "$NAF_DIR/naf_release.safetensors"
fi

if [[ "$DINOV3_READY" == true ]]; then
  printf '\nModel downloads and NAF conversion are complete.\n'
else
  printf '\nPixal3D dependencies are prepared. Retry this action after DINOv3 access is approved.\n'
fi