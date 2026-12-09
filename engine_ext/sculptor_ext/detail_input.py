"""Render the user's region of the original photo as a detail input image.

Usage (engine python):
  python -m sculptor_ext.detail_input --job-dir DIR --box X0 Y0 X1 Y1 --out DIR/detail

--box is in original.png pixels. The output directory receives detail_input.png
(1024 x 1024, premultiplied like the preprocessed image) and detail.json.

The detail image is a rectified view, not a plain crop. A plain crop of an
off-centre region is an off-axis view, and the reconstruction treats it as if
seen head-on with the full field of view. On a face 16.6 degrees above the
optical axis that tilted the detail model by about 12 degrees and exaggerated
its perspective. Instead, a virtual camera at the same centre turns to look
at the window and uses a narrow field of view. The detail image is that
camera's pinhole view, resampled from the full-resolution original through a
homography. The detail model then relates to the full model by a rotation
(known), a scale and a translation.
"""

import argparse
import glob
import json
import math
import os

import numpy as np
from PIL import Image

from sculptor_ext.camera_geometry import original_to_preprocessed, preprocess_geometry

DETAIL_R = 1024
WINDOW_MARGIN = 1.3
# Render at up to this multiple of the output and downsample, when the window
# holds more original pixels than the output, to avoid aliasing.
MAX_SUPERSAMPLE = 3


def camera_distance(fov):
    """Pixal3D's camera distance for a field of view (compute_distance_from_fov)."""
    return 0.5 / math.tan(fov / 2.0)


def rotation_to_ray(direction):
    """Smallest rotation taking the camera axis (0, 0, -1) to direction."""
    a = np.array([0.0, 0.0, -1.0])
    b = np.asarray(direction, dtype=np.float64)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def detail_view(info_core):
    """Detail camera and rotation for a window in the global preprocessed image.

    Returns (fov_d, rotation), where rotation maps detail-camera axes to
    global-camera axes.
    """
    camera = info_core["camera"]
    R_g = info_core["global_R"]
    w = info_core["window_preprocessed"]
    fov_g = float(camera["camera_angle_x"])
    f_g = R_g / (2.0 * math.tan(fov_g / 2.0))
    ray = np.array([(w["cx"] - R_g / 2.0) / f_g, -(w["cy"] - R_g / 2.0) / f_g, -1.0])
    rotation = rotation_to_ray(ray)
    # Angular size of the window seen along the ray: a pixel at angle theta
    # off-axis subtends cos^2(theta) / f_g radians.
    cos_theta = 1.0 / np.linalg.norm(ray)
    tan_half = (w["side"] / 2.0) * cos_theta ** 2 / f_g
    return 2.0 * math.atan(tan_half), rotation


def detail_to_original_homography(info_core, meta, fov_d, rotation, size):
    """3 x 3 map from detail pixels (size x size image) to original pixels."""
    R_g = info_core["global_R"]
    f_g = R_g / (2.0 * math.tan(float(info_core["camera"]["camera_angle_x"]) / 2.0))
    f_d = size / (2.0 * math.tan(fov_d / 2.0))
    # detail pixel -> detail camera ray (x right, y up, looking along -z)
    A = np.array([
        [1.0 / f_d, 0.0, -size / (2.0 * f_d)],
        [0.0, -1.0 / f_d, size / (2.0 * f_d)],
        [0.0, 0.0, -1.0],
    ])
    # global camera ray -> global preprocessed pixel (homogeneous)
    B = np.array([
        [f_g, 0.0, -R_g / 2.0],
        [0.0, -f_g, -R_g / 2.0],
        [0.0, 0.0, -1.0],
    ])
    s0 = meta["scale"]
    x0, y0 = meta["crop"][0], meta["crop"][1]
    # preprocessed pixel -> original pixel
    C = np.array([[1.0 / s0, 0.0, x0 / s0], [0.0, 1.0 / s0, y0 / s0], [0.0, 0.0, 1.0]])
    return C @ B @ rotation @ A


def build_detail(job_dir, box, out_dir, log=print, network_fov=None):
    """Write detail_input.png and detail.json for the box, and return the info dict."""
    originals = sorted(glob.glob(os.path.join(job_dir, "original.*")))
    if not originals:
        raise FileNotFoundError(f"No original image in {job_dir}")
    original_path = originals[0]
    with open(os.path.join(job_dir, "checkpoints", "camera.json")) as fh:
        camera = json.load(fh)

    meta = preprocess_geometry(original_path)
    x0, y0, x1, y1 = [float(c) for c in box]
    (bx0, by0), (bx1, by1) = original_to_preprocessed([[x0, y0], [x1, y1]], meta)
    box_q = [float(bx0), float(by0), float(bx1), float(by1)]
    cx = (bx0 + bx1) / 2
    cy = (by0 + by1) / 2
    window_side_q = WINDOW_MARGIN * max(bx1 - bx0, by1 - by0)
    info = {
        "box_original": [x0, y0, x1, y1],
        "box_preprocessed": box_q,
        "window_preprocessed": {"cx": float(cx), "cy": float(cy), "side": float(window_side_q)},
        "scale": meta["scale"],
        "crop_preprocessed": meta["crop"],
        "global_R": meta["size"],
        "camera": camera,
        "detail_R": DETAIL_R,
    }
    fov_d, rotation = detail_view(info)
    # The image is rendered with fov_d. The network is told network_fov
    # (default: the full model's), because a view as narrow as fov_d gives it
    # almost no depth cue: at 8.8 degrees the face came back terraced and holey.
    # Alignment accounts for the difference exactly (see region_merge).
    if network_fov is None:
        network_fov = float(camera["camera_angle_x"])
    info["detail_render_fov"] = fov_d
    info["detail_camera"] = {
        "camera_angle_x": float(network_fov), "distance": camera_distance(network_fov), "mesh_scale": 1.0,
    }
    info["detail_rotation"] = rotation.tolist()

    original = Image.open(original_path).convert("RGB")
    alpha_full = Image.fromarray(meta["alpha"]).resize(original.size, Image.BILINEAR)
    rgba = original.copy()
    rgba.putalpha(alpha_full)

    window_original_px = window_side_q / meta["scale"]
    supersample = int(min(MAX_SUPERSAMPLE, max(1, math.ceil(window_original_px / DETAIL_R))))
    render = DETAIL_R * supersample
    H = detail_to_original_homography(info, meta, fov_d, rotation, render)
    H = H / H[2, 2]
    coeffs = tuple(H.ravel()[:8])
    # Premultiply first and warp plain RGB. Warping RGBA makes PIL divide by the
    # resampled alpha, which spreads colour about one source pixel past the
    # silhouette.
    arr = np.asarray(rgba).astype(np.float32) / 255.0
    premult = Image.fromarray((arr[:, :, :3] * arr[:, :, 3:4] * 255).astype(np.uint8), "RGB")
    detail = premult.transform((render, render), Image.PERSPECTIVE, coeffs, Image.BICUBIC, fillcolor=(0, 0, 0))
    if supersample > 1:
        detail = detail.resize((DETAIL_R, DETAIL_R), Image.LANCZOS)

    os.makedirs(out_dir, exist_ok=True)
    detail.save(os.path.join(out_dir, "detail_input.png"))
    with open(os.path.join(out_dir, "detail.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    log(
        f"Detail input: box {box}, window {window_original_px:.0f}px original, "
        f"render fov {math.degrees(fov_d):.1f} deg, network fov {math.degrees(network_fov):.1f} deg, view turned "
        f"{math.degrees(math.acos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))):.1f} deg"
    )
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job-dir", required=True)
    parser.add_argument("--box", nargs=4, type=float, required=True, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--network-fov-deg", type=float, default=None,
                        help="Field of view given to the network for the detail pass (default: the full model's)")
    args = parser.parse_args()
    fov = math.radians(args.network_fov_deg) if args.network_fov_deg else None
    build_detail(args.job_dir, args.box, args.out, network_fov=fov)


if __name__ == "__main__":
    main()
