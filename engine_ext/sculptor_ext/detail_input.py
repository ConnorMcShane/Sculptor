"""Crop the user's region from the original photo as a detail input image.

Usage (engine python):
  python -m sculptor_ext.detail_input --job-dir DIR --box X0 Y0 X1 Y1 --out DIR/detail

--box is in original.png pixels. The output directory receives detail_input.png
(1024 x 1024, premultiplied like the preprocessed image) and detail.json, which
records the window and camera that the alignment step needs.
"""

import argparse
import json
import os
import shutil

import numpy as np
from PIL import Image

from sculptor_ext.camera_geometry import (
    original_to_preprocessed,
    preprocess_geometry,
    preprocessed_to_original,
)

DETAIL_R = 1024
WINDOW_MARGIN = 1.3


def build_detail(job_dir, box, out_dir, log=print):
    """Write detail_input.png and detail.json for the box, and return the info dict."""
    original_path = os.path.join(job_dir, "original.png")
    camera_path = os.path.join(job_dir, "checkpoints", "camera.json")
    with open(camera_path) as fh:
        camera = json.load(fh)

    meta = preprocess_geometry(original_path)
    x0, y0, x1, y1 = [float(c) for c in box]
    corners_q = original_to_preprocessed([[x0, y0], [x1, y1]], meta)
    (bx0, by0), (bx1, by1) = corners_q
    box_q = [float(bx0), float(by0), float(bx1), float(by1)]
    cx = (bx0 + bx1) / 2
    cy = (by0 + by1) / 2
    window_side_q = WINDOW_MARGIN * max(bx1 - bx0, by1 - by0)

    # Window centre and side in original pixels.
    centre_o = preprocessed_to_original([[cx, cy]], meta)[0]
    side_o = window_side_q / meta["scale"]

    original = Image.open(original_path).convert("RGB")
    alpha_full = Image.fromarray(meta["alpha"]).resize(original.size, Image.BILINEAR)
    rgba = original.copy()
    rgba.putalpha(alpha_full)

    left = centre_o[0] - side_o / 2
    top = centre_o[1] - side_o / 2
    crop_box = (
        int(round(left)),
        int(round(top)),
        int(round(left + side_o)),
        int(round(top + side_o)),
    )
    crop = rgba.crop(crop_box)
    arr = np.asarray(crop).astype(np.float32) / 255.0
    rgb = (arr[:, :, :3] * arr[:, :, 3:4] * 255).astype(np.uint8)
    detail = Image.fromarray(rgb).resize((DETAIL_R, DETAIL_R), Image.LANCZOS)

    os.makedirs(out_dir, exist_ok=True)
    detail.save(os.path.join(out_dir, "detail_input.png"))
    info = {
        "box_original": [x0, y0, x1, y1],
        "box_preprocessed": box_q,
        "window_preprocessed": {"cx": float(cx), "cy": float(cy), "side": float(window_side_q)},
        "window_original": {"cx": float(centre_o[0]), "cy": float(centre_o[1]), "side": float(side_o)},
        "scale": meta["scale"],
        "crop_preprocessed": meta["crop"],
        "global_R": meta["size"],
        "camera": camera,
        "detail_R": DETAIL_R,
    }
    with open(os.path.join(out_dir, "detail.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    log(f"Detail input: box {box} window {side_o:.0f}px original -> {DETAIL_R}px")
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job-dir", required=True)
    parser.add_argument("--box", nargs=4, type=float, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build_detail(args.job_dir, args.box, args.out)


if __name__ == "__main__":
    main()
