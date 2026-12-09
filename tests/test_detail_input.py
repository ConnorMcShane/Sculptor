import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine_ext"))

from sculptor_ext.detail_input import build_detail, detail_to_original_homography  # noqa: E402


def test_red_square_is_centred_with_hand_computed_window(tmp_path):
    # 200 x 100 RGBA: a 40 px opaque square at x 80..120, y 30..70, transparent elsewhere.
    # No rembg is needed because the alpha is not all 255.
    rgba = np.zeros((100, 200, 4), dtype=np.uint8)
    rgba[30:70, 80:120] = [255, 0, 0, 255]
    job = tmp_path / "job"
    (job / "checkpoints").mkdir(parents=True)
    Image.fromarray(rgba, "RGBA").save(job / "original.png")
    (job / "checkpoints" / "camera.json").write_text(
        json.dumps({"camera_angle_x": 0.8575560450553894, "distance": 1.09375, "mesh_scale": 1.0})
    )

    out = tmp_path / "detail"
    info = build_detail(str(job), [80, 30, 120, 70], str(out), log=lambda *_: None)

    # Hand-computed: alpha bbox 80..119 x 30..69, centre (99.5, 49.5), side int(39 * 1.1) = 42,
    # crop (78.5, 28.5, 120.5, 70.5). Box in preprocessed px is (1.5, 1.5, 41.5, 41.5),
    # centre (21.5, 21.5), W = 1.3 * 40 = 52.
    win = info["window_preprocessed"]
    assert abs(win["cx"] - 21.5) < 1e-6
    assert abs(win["cy"] - 21.5) < 1e-6
    assert abs(win["side"] - 52.0) < 1e-6
    # The window is almost on the optical axis (21.5 vs 21), so the detail view barely turns.
    rotation = np.array(info["detail_rotation"])
    assert np.degrees(np.arccos((np.trace(rotation) - 1) / 2)) < 1.0

    img = np.asarray(Image.open(out / "detail_input.png").convert("RGB")).astype(int)
    assert img.shape == (1024, 1024, 3)
    # Half intensity: the resampled edge is soft, and a stricter threshold moves it inward by a few pixels.
    red = img[:, :, 0] > 127
    ys, xs = np.nonzero(red)
    assert abs(xs.mean() - 511.5) < 3
    assert abs(ys.mean() - 511.5) < 3
    # Expected square edges: map the square's left and right edges (x = 80 and
    # 120 at y = 50) into detail pixels through the inverse of the view's
    # homography. The view is a perspective map, so this is not a linear scale.
    meta = {"scale": info["scale"], "crop": info["crop_preprocessed"]}
    fov_d = info["detail_render_fov"]
    H = detail_to_original_homography(info, meta, fov_d, np.array(info["detail_rotation"]), 1024)
    edges = np.linalg.inv(H) @ np.array([[80.0, 120.0], [50.0, 50.0], [1.0, 1.0]])
    left, right = edges[0] / edges[2]
    # 4 px here is 0.2 of a source pixel: the resampler's pixel-centre convention.
    assert abs(xs.min() - left) <= 4 and abs(xs.max() - right) <= 4
