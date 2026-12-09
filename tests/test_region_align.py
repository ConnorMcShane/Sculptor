import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine_ext"))

import sculptor_ext.region_merge as region_merge  # noqa: E402
from sculptor_ext.region_merge import align_detail  # noqa: E402

CAMERA = {"camera_angle_x": 0.8575560450553894, "distance": 1.09375}
R_G = 512
R_D = 1024
# The window implies s = (W / R_g) * (depth / d) = 1/3 for this box, so the
# synthetic detail model is consistent with its window. T_TRUE puts the detail
# surface near z = 0 in its own frame, so perspective does not distort the front
# selection. The box is centred where the translated surface projects, as it is
# for a real detail model centred in its window; the translation is non-zero.
BOX = [194.0, 187.0, 374.0, 367.0]
S_TRUE = 1.0 / 3.0
T_TRUE = np.array([0.04, -0.03, 0.30])


def _window(box):
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    side = 1.3 * max(box[2] - box[0], box[3] - box[1])
    return {"cx": cx, "cy": cy, "side": side}


def _info():
    return {
        "camera": CAMERA,
        "global_R": R_G,
        "detail_R": R_D,
        "box_preprocessed": BOX,
        "window_preprocessed": _window(BOX),
    }


def _global_points():
    # Random positions, not a lattice: nearest-neighbour ICP is biased by about
    # 0.7% in scale on a regular grid, because the two samplings line up with
    # the grid. Real meshes are not lattices.
    rng = np.random.default_rng(7)
    xy = rng.uniform(-0.25, 0.25, size=(160_000, 2))
    x, y = xy[:, 0], xy[:, 1]
    z = 0.3 + 0.03 * np.sin(12 * x) * np.cos(9 * y)
    return np.column_stack([x, y, z])


def _detail_points(global_points, noise_seed=3):
    rng = np.random.default_rng(noise_seed)
    detail = (global_points - T_TRUE) / S_TRUE
    return detail + rng.normal(scale=0.0005, size=detail.shape)


def _check(result, tolerance_scale=0.005, tolerance_t=0.001):
    T = np.array(result["T"])
    assert abs(result["scale"] - S_TRUE) / S_TRUE < tolerance_scale
    assert np.linalg.norm(T[:3, 3] - T_TRUE) < tolerance_t
    assert result["median_err_voxels"] < 4


def test_recovers_known_similarity():
    result = align_detail(_global_points(), _detail_points(_global_points()), _info(), log=lambda *_: None)
    _check(result)


def test_converges_from_a_perturbed_start(monkeypatch):
    original = region_merge.start_transform

    def perturbed(info, z_global, z_detail):
        T = original(info, z_global, z_detail)
        T[0, 3] += 0.01
        return T

    monkeypatch.setattr(region_merge, "start_transform", perturbed)
    result = align_detail(_global_points(), _detail_points(_global_points()), _info(), log=lambda *_: None)
    _check(result)
