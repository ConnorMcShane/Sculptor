import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine_ext"))

import sculptor_ext.region_merge as region_merge  # noqa: E402
from sculptor_ext.detail_input import camera_distance, detail_view  # noqa: E402
from sculptor_ext.region_merge import align_detail  # noqa: E402

CAMERA = {"camera_angle_x": 0.8575560450553894, "distance": 1.09375}
R_G = 512
R_D = 1024
# Off-axis box, so the known view rotation is exercised (about 10 degrees).
BOX = [280.0, 150.0, 380.0, 250.0]
S_TRUE = 0.2


def _info():
    cx = (BOX[0] + BOX[2]) / 2
    cy = (BOX[1] + BOX[3]) / 2
    info = {
        "camera": CAMERA,
        "global_R": R_G,
        "detail_R": R_D,
        "box_preprocessed": BOX,
        "window_preprocessed": {"cx": cx, "cy": cy, "side": 1.3 * (BOX[2] - BOX[0])},
    }
    fov_d, rotation = detail_view(info)
    info["detail_camera"] = {"camera_angle_x": fov_d, "distance": camera_distance(fov_d)}
    info["detail_rotation"] = rotation.tolist()
    return info


def _true_transform(info):
    rotation = np.array(info["detail_rotation"])
    C_g = np.array([0.0, 0.0, CAMERA["distance"]])
    C_d = np.array([0.0, 0.0, info["detail_camera"]["distance"]])
    T = np.eye(4)
    T[:3, :3] = S_TRUE * rotation
    T[:3, 3] = C_g - S_TRUE * rotation @ C_d
    return T


def _global_points():
    # Random positions, not a lattice: nearest-neighbour ICP is biased by about
    # 0.7% in scale on a regular grid, because the two samplings line up with
    # the grid. Real meshes are not lattices.
    rng = np.random.default_rng(7)
    xy = rng.uniform(-0.25, 0.25, size=(160_000, 2))
    x, y = xy[:, 0], xy[:, 1]
    z = 0.3 + 0.03 * np.sin(12 * x) * np.cos(9 * y)
    return np.column_stack([x, y, z])


def _detail_points(info, global_points, noise_seed=3):
    # The same surface seen by the detail camera: p_d = C_d + Rot^T (p_g - C_g) / s.
    T = _true_transform(info)
    detail = (global_points - T[:3, 3]) @ np.linalg.inv(T[:3, :3]).T
    rng = np.random.default_rng(noise_seed)
    # Noise of 0.0005 in global units, expressed in the detail frame.
    return detail + rng.normal(scale=0.0005 / S_TRUE, size=detail.shape)


def _check(result, info):
    T = np.array(result["T"])
    T_true = _true_transform(info)
    assert abs(result["scale"] - S_TRUE) / S_TRUE < 0.005
    # Compare where the two transforms send the detail surface, in global units.
    probe = _detail_points(info, _global_points()[:2000], noise_seed=9)
    moved = probe @ T[:3, :3].T + T[:3, 3]
    expected = probe @ T_true[:3, :3].T + T_true[:3, 3]
    assert np.median(np.linalg.norm(moved - expected, axis=1)) < 0.001
    assert result["rotation_deg"] < 2.0
    assert result["median_err_voxels"] < 4


def test_view_rotation_is_off_axis():
    info = _info()
    rotation = np.array(info["detail_rotation"])
    angle = np.degrees(np.arccos((np.trace(rotation) - 1) / 2))
    assert 5 < angle < 20


def test_recovers_known_transform():
    info = _info()
    result = align_detail(_global_points(), _detail_points(info, _global_points()), info, log=lambda *_: None)
    _check(result, info)


def test_converges_from_a_perturbed_start(monkeypatch):
    original = region_merge.start_transform

    def perturbed(info, global_front, detail_front):
        T = original(info, global_front, detail_front)
        T[0, 3] += 0.01
        return T

    monkeypatch.setattr(region_merge, "start_transform", perturbed)
    info = _info()
    result = align_detail(_global_points(), _detail_points(info, _global_points()), info, log=lambda *_: None)
    _check(result, info)


def test_recovers_transform_when_network_fov_differs():
    # The network sees the rendered view at 30 degrees instead of the render's
    # narrow field of view. The detail it builds is the real surface scaled by
    # sigma = k * depth_g / depth_d about anchors on the two view axes.
    import math

    info = _info()
    render_fov = info["detail_camera"]["camera_angle_x"]
    network_fov = math.radians(30.0)
    info["detail_render_fov"] = render_fov
    info["detail_camera"] = {"camera_angle_x": network_fov, "distance": camera_distance(network_fov)}
    k = math.tan(render_fov / 2) / math.tan(network_fov / 2)

    rotation = np.array(info["detail_rotation"])
    C_g = np.array([0.0, 0.0, CAMERA["distance"]])
    ray = rotation @ np.array([0.0, 0.0, -1.0])
    points = _global_points()
    front = region_merge.front_points(points, CAMERA, R_G, region_merge._shrink(BOX))
    depth_g = float(np.median((front - C_g) @ ray))
    depth_d = info["detail_camera"]["distance"]  # detail object centred at its origin
    sigma = k * depth_g / depth_d
    A_g = C_g + depth_g * ray
    detail = (points - A_g) @ rotation / sigma  # rows: Rot^T (p - A_g) / sigma
    detail += np.random.default_rng(3).normal(scale=0.0005 / sigma, size=detail.shape)

    result = align_detail(points, detail, info, log=lambda *_: None)
    T = np.array(result["T"])
    assert abs(result["scale"] - sigma) / sigma < 0.01
    moved = detail[:2000] @ T[:3, :3].T + T[:3, 3]
    assert np.median(np.linalg.norm(moved - points[:2000], axis=1)) < 0.001
    assert result["rotation_deg"] < 2.0
