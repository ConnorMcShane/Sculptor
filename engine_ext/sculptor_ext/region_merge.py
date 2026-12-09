"""Align a detail reconstruction to the full model and merge the two surfaces.

Both vertex arrays are raw grid-frame vertices (see camera_geometry.py). The
detail model is reconstructed from a window of the original photo, and its
frame relates to the global frame by a uniform scale s and a translation t,
with no rotation. align_detail finds that similarity from the visible front of
the two surfaces.
"""

import math

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from sculptor_ext.camera_geometry import project, project_axes

# One voxel of the 1024 grid, in grid-frame units.
VOXEL = 1.0 / 1024
FRONT_BINS = 128
FRONT_DEPTH_TOLERANCE = 2 * VOXEL
MAX_DETAIL_SAMPLES = 100_000
MAX_GLOBAL_SAMPLES = 200_000
MAX_ROTATION_DEG = 10.0
ICP_ITERATIONS = 500


def _subsample(points, limit, seed):
    if len(points) <= limit:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), limit, replace=False)]


def front_points(points, camera, size, rect):
    """Return the front-facing points inside a pixel rectangle.

    rect is (x0, y0, x1, y1) in pixels of a size x size image. The rectangle is
    binned into FRONT_BINS cells. In each cell, a point is kept if it lies within
    FRONT_DEPTH_TOLERANCE of the cell's largest z.
    """
    points = np.asarray(points, dtype=np.float64)
    u, v, _ = project(points, camera, size)
    x0, y0, x1, y1 = rect
    inside = (u >= x0) & (u < x1) & (v >= y0) & (v < y1)
    points = points[inside]
    u = u[inside]
    v = v[inside]
    if len(points) == 0:
        return points

    ix = np.clip(((u - x0) / (x1 - x0) * FRONT_BINS).astype(int), 0, FRONT_BINS - 1)
    iy = np.clip(((v - y0) / (y1 - y0) * FRONT_BINS).astype(int), 0, FRONT_BINS - 1)
    cell = iy * FRONT_BINS + ix
    top = np.full(FRONT_BINS * FRONT_BINS, -np.inf)
    np.maximum.at(top, cell, points[:, 2])
    keep = points[:, 2] >= top[cell] - FRONT_DEPTH_TOLERANCE
    return points[keep]


def _rect_in_preprocessed(box_q, shrink=0.10):
    x0, y0, x1, y1 = box_q
    w = x1 - x0
    h = y1 - y0
    return (x0 + shrink * w, y0 + shrink * h, x1 - shrink * w, y1 - shrink * h)


def _detail_rect(box_q, window, detail_size):
    """Map the box from preprocessed pixels into detail pixels, shrunk by 10%."""
    cx, cy, side = window["cx"], window["cy"], window["side"]
    left = cx - side / 2
    top = cy - side / 2
    scale = detail_size / side
    x0, y0, x1, y1 = box_q
    mapped = ((x0 - left) * scale, (y0 - top) * scale, (x1 - left) * scale, (y1 - top) * scale)
    return _rect_in_preprocessed(mapped)


def start_transform(info, z_front_global, z_front_detail):
    """Similarity from detail frame to global frame, from the window geometry alone.

    Derived by matching the image-space slope and offset of the window mapping.
    Returns a 4 x 4 matrix.
    """
    camera = info["camera"]
    R_g = float(info["global_R"])
    d = float(camera["distance"])
    f_g = R_g / (2.0 * math.tan(float(camera["camera_angle_x"]) / 2.0))
    w = info["window_preprocessed"]
    cx, cy, W = w["cx"], w["cy"], w["side"]

    # The plan writes depth_d = d here. Using the detail's own median depth
    # removes a 1.7% scale error on the synthetic test, where the detail
    # surface sits at z = 0.02 rather than at z = 0.
    depth_c = d - z_front_global
    depth_d = d - z_front_detail
    s = (W / R_g) * (depth_c / depth_d)
    tx = (cx - R_g / 2) * depth_c / f_g
    ty = -(cy - R_g / 2) * depth_c / f_g
    tz = z_front_global - s * z_front_detail
    T = np.eye(4)
    T[:3, :3] = np.eye(3) * s
    T[:3, 3] = [tx, ty, tz]
    return T


def _apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def align_detail(global_v, detail_v, info, log=print):
    """Find the similarity that maps the detail mesh onto the global mesh.

    Returns {"T": 4x4 list, "scale", "median_err_voxels", "rotation_deg"}, and
    the caller stores it in detail.json.
    """
    camera = info["camera"]
    R_g = int(info["global_R"])
    R_d = int(info["detail_R"])
    box_q = info["box_preprocessed"]
    window = info["window_preprocessed"]

    global_front = front_points(global_v, camera, R_g, _rect_in_preprocessed(box_q))
    detail_front = front_points(detail_v, camera, R_d, _detail_rect(box_q, window, R_d))
    if len(global_front) < 10 or len(detail_front) < 10:
        raise RuntimeError("alignment failed: too few front points in the region")

    z_front_global = float(np.median(global_front[:, 2]))
    z_front_detail = float(np.median(detail_front[:, 2]))
    T0 = start_transform(info, z_front_global, z_front_detail)

    source = _subsample(_apply(T0, detail_front), MAX_DETAIL_SAMPLES, seed=0)
    target = _subsample(global_front, MAX_GLOBAL_SAMPLES, seed=1)
    # The plan's threshold of 1e-6 stops early on a slowly converging surface:
    # on the synthetic test it recovered 14% of a 1 cm offset. Zero threshold
    # runs the full iteration budget, and the synthetic test converges within it.
    M, _, _ = trimesh.registration.icp(
        source, target, initial=np.eye(4), threshold=0.0, max_iterations=ICP_ITERATIONS,
        reflection=False, translation=True, scale=True,
    )
    T = M @ T0

    linear = T[:3, :3]
    scale = float(np.cbrt(abs(np.linalg.det(linear))))
    rotation = linear / scale
    angle = math.degrees(math.acos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    if angle > MAX_ROTATION_DEG:
        raise RuntimeError(f"alignment rotated by {angle:.1f} degrees")

    transformed = _apply(T, detail_front)
    distances, _ = cKDTree(global_front).query(transformed)
    median_err = float(np.median(distances)) / VOXEL
    log(
        f"  Aligned detail: scale {scale:.4f}, rotation {angle:.2f} deg, "
        f"median error {median_err:.2f} voxels ({len(detail_front):,} detail, {len(global_front):,} global front points)"
    )
    return {
        "T": T.tolist(),
        "scale": scale,
        "median_err_voxels": median_err,
        "rotation_deg": angle,
    }


def _front_depth_map(vertices, faces, camera, size, samples_per_pixel=2):
    """Largest z of the surface in each pixel.

    Triangles are sampled densely enough to leave no pixel gaps: about
    samples_per_pixel samples per pixel of edge length. Pixels no surface reaches
    stay at -inf, which the depth weight reads as outside the model.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    tri = vertices[faces]
    u, v, _ = project(tri.reshape(-1, 3), camera, size)
    uv = np.column_stack([u, v]).reshape(-1, 3, 2)
    edge_px = np.linalg.norm(uv[:, [1, 2, 0]] - uv, axis=2).max(axis=1)
    steps = np.clip(np.ceil(edge_px * samples_per_pixel).astype(np.int64), 1, 256)

    front = np.full((size, size), -np.inf)
    for k in np.unique(steps):
        selected = tri[steps == k]
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        inside = (i + j) <= k
        w1 = i[inside] / k
        w2 = j[inside] / k
        w0 = 1.0 - w1 - w2
        per_triangle = int(inside.sum())
        chunk = max(1, 2_000_000 // per_triangle)
        for start in range(0, len(selected), chunk):
            part = selected[start:start + chunk]
            points = (
                part[:, 0, None, :] * w0[None, :, None]
                + part[:, 1, None, :] * w1[None, :, None]
                + part[:, 2, None, :] * w2[None, :, None]
            ).reshape(-1, 3)
            pu, pv, _ = project(points, camera, size)
            iu = np.clip(np.floor(pu).astype(np.int64), 0, size - 1)
            iv = np.clip(np.floor(pv).astype(np.int64), 0, size - 1)
            np.maximum.at(front, (iv, iu), points[:, 2])
    return front

MAX_SUBGRID_VOXELS = 150_000_000
# Voxels added around the transformed detail when cutting the sub-grid. The
# exterior flood starts at the sub-grid corner, so this margin must be clear of the detail.
SUBGRID_MARGIN = 8
# Feather width at the box edge, as a share of the box's shorter side.
BOX_FEATHER = 0.15
# Sigma, in voxels, of the blur that turns a solid into the field that marching cubes reads.
FIELD_SIGMA = 1.2
# Blend sigma, in voxels, for the weight field.
WEIGHT_SIGMA = 2


def merge_detail(global_v, global_f, detail_v, detail_f, info, grid_res, taubin_iterations, log=print):
    """Replace the full model's surface inside the box with the aligned detail surface.

    Both inputs are raw grid-frame meshes. info["alignment"]["T"] maps the detail
    frame to the global frame. The merge runs on the full model's voxel grid and
    returns one closed mesh (vertices, faces) in the grid frame.

    Blend weight: a box weight that feathers to zero at the box edge, times a
    surface-band weight. The band is full outside the global solid, so detail
    that protrudes is added. Inside, it reaches BAND voxels from the surface, so
    the global back side and interior are kept. The plan's symmetric band would
    never add a protrusion wider than BAND voxels.
    """
    from scipy import ndimage

    from sculptor_ext.solid_mesh import (
        _close_and_fill,
        _voxelize_surface,
        blur_solid,
        solidify_grid,
        surface_from_field,
    )

    camera = info["camera"]
    R_g = int(info["global_R"])
    box = info["box_preprocessed"]
    T = np.array(info["alignment"]["T"])

    G = solidify_grid(global_v, global_f, grid_res, log=log)
    Dg = solidify_grid(detail_v, detail_f, 512, log=log)
    Dm = surface_from_field(blur_solid(Dg.solid, FIELD_SIGMA), Dg.origin, Dg.pitch, 0)
    del Dg
    dverts = _apply(T, np.asarray(Dm.vertices, dtype=np.float64))
    dfaces = np.asarray(Dm.faces, dtype=np.int64)

    origin = G.origin
    pitch = G.pitch
    shape = np.array(G.solid.shape)
    lo = np.floor((dverts.min(axis=0) - origin) / pitch).astype(np.int64) - SUBGRID_MARGIN
    hi = np.ceil((dverts.max(axis=0) - origin) / pitch).astype(np.int64) + SUBGRID_MARGIN + 1
    lo = np.clip(lo, 0, shape - 1)
    hi = np.clip(hi, lo + 1, shape)
    sub_shape = hi - lo
    if int(np.prod(sub_shape.astype(np.int64))) > MAX_SUBGRID_VOXELS:
        raise RuntimeError("region too large")
    sub = tuple(slice(a, b) for a, b in zip(lo, hi))

    # The detail as a solid on the sub-grid. Its surface is voxelized, then the
    # exterior is flooded from the sub-grid corner, which lies outside the detail.
    sub_origin = origin + lo * pitch
    surface = np.zeros(tuple(sub_shape), dtype=bool)
    _voxelize_surface(dverts, dfaces, sub_origin, pitch, surface)
    solid_d = _close_and_fill(surface, 1, 0.0, log)
    del surface

    # Voxel centres in the grid frame, using the same index convention as the
    # marching cubes output (index i sits at origin + i * pitch).
    xs = (sub_origin[0] + np.arange(sub_shape[0]) * pitch).astype(np.float32)
    ys = (sub_origin[1] + np.arange(sub_shape[1]) * pitch).astype(np.float32)
    zs = (sub_origin[2] + np.arange(sub_shape[2]) * pitch).astype(np.float32)
    u, v = project_axes(xs[:, None, None], ys[None, :, None], zs[None, None, :], camera, R_g)
    x0, y0, x1, y1 = box
    edge = np.minimum(np.minimum(u - x0, x1 - u), np.minimum(v - y0, y1 - v))
    w_box = np.clip(edge / (BOX_FEATHER * min(x1 - x0, y1 - y0)), 0, 1).astype(np.float32)
    del edge

    # Keep the blend to the camera-facing surface. The box is a projection, so
    # without this it also covers the back of the object, which lies behind the
    # front within the same pixels. The front depth is the largest z of the
    # global surface in each pixel, and the blend fades out over the depth band
    # below it.
    depth_band = max(1, round(0.04 * grid_res)) * pitch
    front = _front_depth_map(global_v, global_f, camera, R_g)
    pix_u = np.clip(np.floor(u), 0, R_g - 1).astype(np.int64)
    pix_v = np.clip(np.floor(v), 0, R_g - 1).astype(np.int64)
    w_depth = np.clip(
        (zs[None, None, :] - front[pix_v, pix_u] + depth_band) / (0.5 * depth_band), 0, 1,
    ).astype(np.float32)
    del u, v, pix_u, pix_v, front
    w_box = w_box * w_depth
    del w_depth

    # Signed distance to the global surface on a padded region, so that the
    # distance transform does not see the region's own border.
    band_limit = max(1, round(0.04 * grid_res))
    pad = band_limit + 2
    rlo = np.clip(lo - pad, 0, shape)
    rhi = np.clip(hi + pad, rlo, shape)
    solid_g_region = G.solid[tuple(slice(a, b) for a, b in zip(rlo, rhi))]
    signed = ndimage.distance_transform_edt(solid_g_region) - ndimage.distance_transform_edt(~solid_g_region)
    offset = lo - rlo
    signed = signed[tuple(slice(o, o + n) for o, n in zip(offset, sub_shape))]
    inward = np.clip((band_limit - signed) / (0.5 * band_limit), 0, 1)
    w_band = np.where(signed <= 0, 1.0, inward).astype(np.float32)
    del signed, inward, solid_g_region

    w = ndimage.gaussian_filter(w_box * w_band, WEIGHT_SIGMA)
    del w_box, w_band

    # One field, one marching cubes pass, so the seam is closed by construction.
    F = blur_solid(G.solid, FIELD_SIGMA)
    before = int(G.solid.sum())
    F_sub = F[sub]
    detail_field = blur_solid(solid_d, FIELD_SIGMA)
    F[sub] = (1 - w) * F_sub + w * detail_field
    del F_sub, detail_field, solid_d

    after = int((F > 0.5).sum())
    weighted = int((w > 0.5).sum())
    log(
        f"  Detail merged: sub-grid {sub_shape[0]}x{sub_shape[1]}x{sub_shape[2]}, "
        f"weight>0.5 voxels {weighted:,}, volume change {100 * (after - before) / max(before, 1):+.2f}%"
    )
    merged = surface_from_field(F, origin, pitch, taubin_iterations)
    return np.asarray(merged.vertices, dtype=np.float64), np.asarray(merged.faces, dtype=np.int64)
