import math
import os
import sys

import numpy as np
import trimesh
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "engine_ext"))

from sculptor_ext.camera_geometry import project  # noqa: E402
from sculptor_ext.region_merge import merge_detail  # noqa: E402
from sculptor_ext.solid_mesh import solidify_mesh  # noqa: E402

GRID = 128
CAMERA = {"camera_angle_x": math.radians(49.1), "distance": 3.0}
R_G = 512
S = 1.0 / 3.0
BUMP_CENTRE = np.array([0.0, 0.0, 1.05])
BUMP_RADIUS = 0.15


def _global_mesh():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    return np.asarray(sphere.vertices), np.asarray(sphere.faces)


def _detail_mesh():
    # The detail frame is 3x the global frame, so global = S * detail with S = 1/3.
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0 / S)
    bump = trimesh.creation.icosphere(subdivisions=3, radius=BUMP_RADIUS / S)
    bump.apply_translation(BUMP_CENTRE / S)
    combined = trimesh.util.concatenate([sphere, bump])
    return np.asarray(combined.vertices), np.asarray(combined.faces)


def _info():
    centre_u, centre_v, _ = project(BUMP_CENTRE[None], CAMERA, R_G)
    half = 60.0
    box = [centre_u[0] - half, centre_v[0] - half, centre_u[0] + half, centre_v[0] + half]
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    side = 1.3 * (box[2] - box[0])
    T = np.eye(4)
    T[:3, :3] *= S
    # The detail frame is 3x the global frame, so a camera at 3x the distance
    # with the same field of view sees every point at the same pixel.
    return {
        "camera": CAMERA,
        "global_R": R_G,
        "detail_R": R_G,
        "detail_camera": {"camera_angle_x": CAMERA["camera_angle_x"], "distance": CAMERA["distance"] / S},
        "detail_rotation": np.eye(3).tolist(),
        "box_preprocessed": box,
        "window_preprocessed": {"cx": cx, "cy": cy, "side": side},
        "alignment": {"T": T.tolist()},
    }


def _bump_outside_volume():
    # Monte Carlo share of the bump lying outside the unit sphere.
    rng = np.random.default_rng(0)
    pts = rng.uniform(-BUMP_RADIUS, BUMP_RADIUS, size=(400_000, 3))
    inside_bump = np.linalg.norm(pts, axis=1) <= BUMP_RADIUS
    pts = pts[inside_bump] + BUMP_CENTRE
    outside = np.linalg.norm(pts, axis=1) > 1.0
    share = outside.mean()
    return share * (4.0 / 3.0) * math.pi * BUMP_RADIUS ** 3


def test_merge_adds_bump_and_keeps_the_rest():
    log = lambda *_: None  # noqa: E731
    gv, gf = _global_mesh()
    dv, df = _detail_mesh()
    info = _info()

    mv, mf = merge_detail(gv, gf, dv, df, info, GRID, 10, log)
    merged = trimesh.Trimesh(vertices=mv, faces=mf, process=True)

    assert merged.is_watertight
    assert len(merged.split(only_watertight=False)) == 1
    assert merged.euler_number == 2  # genus 0

    pitch = 2.0 / GRID
    assert abs(mv[:, 2].max() - 1.20) <= 2 * pitch

    gv_solid, gf_solid = solidify_mesh(gv, gf, GRID, taubin_iterations=10, log=log)
    back = mv[mv[:, 2] < 0]
    distances, _ = cKDTree(gv_solid).query(back)
    assert distances.max() <= 0.5 * pitch

    added = merged.volume - trimesh.Trimesh(vertices=gv_solid, faces=gf_solid).volume
    expected = _bump_outside_volume()
    assert 0.75 * expected <= added <= 1.25 * expected


def test_detail_outside_the_global_silhouette_does_not_extrude_backwards():
    # The detail sees a blob (like hair) just past the top of the global
    # silhouette, where the full model has no surface. It used to fill every
    # such pixel column from the blob's front to the back of the sub-grid.
    log = lambda *_: None  # noqa: E731
    gv, gf = _global_mesh()
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=1.0 / S)
    blob_centre = np.array([0.0, 1.1, 0.3])
    blob = trimesh.creation.icosphere(subdivisions=3, radius=0.12 / S)
    blob.apply_translation(blob_centre / S)
    detail = trimesh.util.concatenate([sphere, blob])
    info = _info()
    centre_u, centre_v, _ = project(blob_centre[None], CAMERA, R_G)
    half = 60.0
    info["box_preprocessed"] = [centre_u[0] - half, centre_v[0] - half, centre_u[0] + half, centre_v[0] + half]
    info["window_preprocessed"] = {"cx": float(centre_u[0]), "cy": float(centre_v[0]), "side": 2.6 * half}

    mv, mf = merge_detail(gv, gf, np.asarray(detail.vertices), np.asarray(detail.faces), info, GRID, 10, log)

    pitch = 2.0 / GRID
    radius = np.linalg.norm(mv, axis=1)
    behind_blob = (radius > 1.0 + 2 * pitch) & (mv[:, 2] < blob_centre[2] - 0.12 - 2 * pitch)
    assert not behind_blob.any(), f"{int(behind_blob.sum())} vertices extruded behind the blob"
    merged = trimesh.Trimesh(vertices=mv, faces=mf, process=True)
    assert merged.is_watertight
    gv_solid, gf_solid = solidify_mesh(gv, gf, GRID, taubin_iterations=10, log=log)
    added = merged.volume - trimesh.Trimesh(vertices=gv_solid, faces=gf_solid).volume
    assert added <= 1.25 * (4.0 / 3.0) * math.pi * 0.12 ** 3
