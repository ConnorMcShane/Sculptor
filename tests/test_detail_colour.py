import os
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine_ext"))

from sculptor_ext.region_merge import detail_colour_sampler, match_colour  # noqa: E402

CAMERA = {"camera_angle_x": 0.8575560450553894, "distance": 1.09375}
GRID = 64


def _nearest_sampler(positions, voxel_coords, voxel_attrs, grid_size):
    world = (np.asarray(voxel_coords, dtype=np.float64) + 0.5) / grid_size - 0.5
    _, idx = cKDTree(world).query(np.asarray(positions, dtype=np.float64))
    return np.asarray(voxel_attrs, dtype=np.float32)[idx]


def _shell_voxels(radius):
    idx = np.argwhere(np.ones((GRID, GRID, GRID), dtype=bool))
    world = (idx + 0.5) / GRID - 0.5
    r = np.linalg.norm(world, axis=1)
    return idx[np.abs(r - radius) < 1.5 / GRID]


def test_detail_colour_only_on_the_front_inside_the_box():
    # The merged surface is the detail's shell (radius 0.3). The full model's
    # texture voxels sit 3 voxels further out, so the detail is the nearer source.
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.3)
    detail_coords = _shell_voxels(0.3)
    coords = _shell_voxels(0.3 + 3.0 / GRID)
    red = np.tile([[1.0, 0.0, 0.0]], (len(coords), 1)).astype(np.float32)
    blue = np.tile([[0.0, 0.0, 1.0]], (len(detail_coords), 1)).astype(np.float32)
    info = {
        "camera": CAMERA,
        "global_R": 512,
        "box_preprocessed": [176.0, 176.0, 336.0, 336.0],
        "alignment": {"T": np.eye(4).tolist()},
    }
    sample = detail_colour_sampler(
        info, detail_coords, blue, GRID, sphere.vertices, sphere.faces, GRID, _nearest_sampler, match=False,
    )
    points = np.array([
        [0.0, 0.0, 0.3],    # front centre, inside the box
        [0.0, 0.0, -0.3],   # back, same pixel
        [0.3, 0.0, 0.0],    # side, outside the box
    ])
    out = sample(points, coords, red, GRID)
    assert out[0, 2] > 0.95 and out[0, 0] < 0.05
    assert out[1, 0] > 0.95 and out[1, 2] < 0.05
    assert out[2, 0] > 0.95 and out[2, 2] < 0.05


def test_match_colour_moves_detail_to_the_global_mean_and_keeps_its_detail():
    rng = np.random.default_rng(0)
    base = np.clip(0.6 + 0.05 * rng.standard_normal((500, 6)), 0, 1).astype(np.float32)
    detail = np.clip(0.4 + 0.05 * rng.standard_normal((500, 6)), 0, 1).astype(np.float32)
    out = match_colour(detail, base, np.ones(500))
    assert np.allclose(out[:, :3].mean(axis=0), base[:, :3].mean(axis=0), atol=0.01)
    assert np.allclose(out[:, 3:], detail[:, 3:])
    # The detail's own variation survives: it is shifted, not replaced.
    assert np.corrcoef(out[:, 0], detail[:, 0])[0, 1] > 0.99
