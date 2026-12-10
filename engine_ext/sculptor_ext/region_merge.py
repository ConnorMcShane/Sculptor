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


def _shrink(rect, share=0.10):
    x0, y0, x1, y1 = rect
    w = x1 - x0
    h = y1 - y0
    return (x0 + share * w, y0 + share * h, x1 - share * w, y1 - share * h)


def _focal(camera, size):
    return size / (2.0 * math.tan(float(camera["camera_angle_x"]) / 2.0))


def global_px_to_detail_px(points, info):
    """Map [N, 2] global preprocessed pixels to detail pixels through the shared camera centre."""
    points = np.asarray(points, dtype=np.float64)
    R_g = float(info["global_R"])
    R_d = float(info["detail_R"])
    f_g = _focal(info["camera"], R_g)
    # Pixels follow the camera the image was rendered with, not the network's.
    render_fov = float(info.get("detail_render_fov", info["detail_camera"]["camera_angle_x"]))
    f_d = R_d / (2.0 * math.tan(render_fov / 2.0))
    rays = np.column_stack([
        (points[:, 0] - R_g / 2) / f_g,
        -(points[:, 1] - R_g / 2) / f_g,
        -np.ones(len(points)),
    ])
    q = rays @ np.array(info["detail_rotation"])  # rotation^T applied to each row
    u = f_d * q[:, 0] / -q[:, 2] + R_d / 2
    v = -f_d * q[:, 1] / -q[:, 2] + R_d / 2
    return np.column_stack([u, v])


def _detail_rect(info, shrink=0.10):
    """The user box mapped into detail pixels, as a bounding rectangle shrunk by `shrink` per side."""
    x0, y0, x1, y1 = info["box_preprocessed"]
    corners = global_px_to_detail_px([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], info)
    lo = corners.min(axis=0)
    hi = corners.max(axis=0)
    return _shrink((lo[0], lo[1], hi[0], hi[1]), shrink)


def start_transform(info, global_front, detail_front):
    """Detail-frame to global-frame similarity from the two cameras.

    The detail image is a pinhole view rendered with detail_render_fov from the
    global camera centre, turned by detail_rotation toward the window. The
    network reconstructs it as seen by detail_camera, at another field of view
    and distance, as a correctly proportioned object. The real object is
    therefore the network's, scaled uniformly by
        sigma = k * depth_g / depth_d,  k = tan(render_fov / 2) / tan(network_fov / 2),
    and anchored so the median front depth along the view ray matches:
        p_g = A_g + sigma * Rot (p_d - A_d),
    with A_d and A_g the median front points' depths on the two view axes.
    With equal fields of view (k = 1) this is the shared-centre map
    C_g + sigma * Rot (p_d - C_d).
    """
    rotation = np.array(info["detail_rotation"])
    C_g = np.array([0.0, 0.0, float(info["camera"]["distance"])])
    C_d = np.array([0.0, 0.0, float(info["detail_camera"]["distance"])])
    network_fov = float(info["detail_camera"]["camera_angle_x"])
    render_fov = float(info.get("detail_render_fov", network_fov))
    k = math.tan(render_fov / 2.0) / math.tan(network_fov / 2.0)
    ray = rotation @ np.array([0.0, 0.0, -1.0])
    depth_g = float(np.median((global_front - C_g) @ ray))
    depth_d = float(np.median(C_d[2] - detail_front[:, 2]))
    sigma = k * depth_g / depth_d
    A_g = C_g + depth_g * ray
    A_d = C_d + depth_d * np.array([0.0, 0.0, -1.0])
    T = np.eye(4)
    T[:3, :3] = sigma * rotation
    T[:3, 3] = A_g - sigma * rotation @ A_d
    return T


def _apply(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def _rotation_angle(linear):
    scale = float(np.cbrt(abs(np.linalg.det(linear))))
    rotation = linear / scale
    return scale, math.degrees(math.acos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))


def align_detail(global_v, detail_v, info, log=print):
    """Find the transform that maps the detail mesh onto the global mesh.

    Returns {"T": 4x4 list, "scale", "median_err_voxels", "rotation_deg"}, and
    the caller stores it in detail.json. rotation_deg is the ICP correction on
    top of the known view rotation; MAX_ROTATION_DEG applies to it.
    """
    R_g = int(info["global_R"])
    R_d = int(info["detail_R"])

    global_front = front_points(global_v, info["camera"], R_g, _shrink(info["box_preprocessed"]))
    detail_front = front_points(detail_v, info["detail_camera"], R_d, _detail_rect(info))
    if len(global_front) < 10 or len(detail_front) < 10:
        raise RuntimeError("alignment failed: too few front points in the region")

    T0 = start_transform(info, global_front, detail_front)
    source = _subsample(_apply(T0, detail_front), MAX_DETAIL_SAMPLES, seed=0)
    target = _subsample(global_front, MAX_GLOBAL_SAMPLES, seed=1)
    tree = cKDTree(global_front)
    start_err = float(np.median(tree.query(_apply(T0, detail_front))[0])) / VOXEL
    # The plan's threshold of 1e-6 stops early on a slowly converging surface:
    # on the synthetic test it recovered 14% of a 1 cm offset. Zero threshold
    # runs the full iteration budget, and the synthetic test converges within it.
    # Rigid refinement. The scale comes from the cameras: the detail camera's
    # field of view fixes the region's size in the image, so the depth ratio
    # sets s. Letting ICP scale freely shrank a nearly flat synthetic patch by
    # 10% while it stayed on the surface.
    M, _, _ = trimesh.registration.icp(
        source, target, initial=np.eye(4), threshold=0.0, max_iterations=ICP_ITERATIONS,
        reflection=False, translation=True, scale=False,
    )
    _, correction = _rotation_angle(M[:3, :3])
    if correction > MAX_ROTATION_DEG:
        raise RuntimeError(f"alignment rotated by {correction:.1f} degrees")
    T = M @ T0
    scale, _ = _rotation_angle(T[:3, :3])

    distances, _ = tree.query(_apply(T, detail_front))
    median_err = float(np.median(distances)) / VOXEL
    log(
        f"  Aligned detail: scale {scale:.4f}, ICP rotation {correction:.2f} deg, "
        f"median error {start_err:.2f} -> {median_err:.2f} voxels "
        f"({len(detail_front):,} detail, {len(global_front):,} global front points)"
    )
    return {
        "T": T.tolist(),
        "scale": scale,
        "median_err_voxels": median_err,
        "start_err_voxels": start_err,
        "rotation_deg": correction,
    }


def _front_depth_map(vertices, faces, camera, size, samples_per_pixel=2):
    """Largest z of the surface in each pixel.

    Triangles are sampled densely enough to leave no pixel gaps: about
    samples_per_pixel samples per pixel of edge length. Pixels no surface reaches
    stay at -inf, which the depth weight reads as outside the model.
    """
    return _rasterize_front(vertices, faces, camera, size, samples_per_pixel)


def _rasterize_front(vertices, faces, camera, size, samples_per_pixel=2):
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

def detail_depth_field(detail_v, detail_f, info, size, close_px=3):
    """The detail's camera-facing surface as a depth map in its own camera.

    Returns (front, covered): front is the largest detail-frame z per detail
    pixel; covered marks pixels the surface reaches, with holes narrower than
    about 2 * close_px pixels closed and filled from their neighbours.
    """
    from scipy import ndimage

    front = _rasterize_front(detail_v, detail_f, info["detail_camera"], size)
    covered = np.isfinite(front)
    closed = ndimage.binary_closing(covered, iterations=close_px)
    fill = closed & ~covered
    for _ in range(4 * close_px):
        if not fill.any():
            break
        grown = ndimage.maximum_filter(np.where(np.isfinite(front), front, -np.inf), size=3)
        front[fill] = grown[fill]
        fill = closed & ~np.isfinite(front)
    covered = np.isfinite(front)
    return front, covered


MAX_SUBGRID_VOXELS = 150_000_000
# Voxels added around the detail's front surface when cutting the sub-grid.
SUBGRID_MARGIN = 8
# Feather width at the box edge, as a share of the box's shorter side.
BOX_FEATHER = 0.15
# Sigma, in voxels, of the blur that turns a solid into the field that marching cubes reads.
FIELD_SIGMA = 1.2
# Blend sigma, in voxels, for the weight field.
WEIGHT_SIGMA = 2
SILHOUETTE_SIGMA_PX = 2.0


def merge_detail(global_v, global_f, detail_v, detail_f, info, grid_res, taubin_iterations, log=print):
    """Replace the full model's surface inside the box with the aligned detail surface.

    Both inputs are raw grid-frame meshes. info["alignment"]["T"] maps the detail
    frame to the global frame. The merge runs on the full model's voxel grid and
    returns one closed mesh (vertices, faces) in the grid frame.

    The detail is used as a depth solid, not a rebuilt solid: everything behind
    its camera-facing surface, along the detail camera's rays, counts as inside.
    A detail reconstruction is an open bust, so the seal probe never finds a
    closed interior: on the test face its enclosed volume kept growing (52% to
    100%) and the rebuilt solid came back as a terraced skin. The front surface,
    which is what the detail improves, is reliable.

    Blend weight: a box weight that feathers to zero at the box edge, times a
    camera-facing depth band below the full model's front, times a surface band
    that is full outside the global solid (so protrusions are added) and reaches
    BAND voxels inward (so the global back side and interior are kept), times
    the detail's coverage (the full model is kept where the detail has no
    surface).
    """
    from scipy import ndimage

    from sculptor_ext.solid_mesh import blur_solid, solidify_grid, surface_from_field

    camera = info["camera"]
    R_g = int(info["global_R"])
    R_d = int(info["detail_R"])
    box = info["box_preprocessed"]
    T = np.array(info["alignment"]["T"])
    T_inv = np.linalg.inv(T)
    sigma = float(np.cbrt(abs(np.linalg.det(T[:3, :3]))))

    G = solidify_grid(global_v, global_f, grid_res, log=log)
    front_d, covered_d = detail_depth_field(detail_v, detail_f, info, R_d)
    log(f"  Detail depth map: {int(covered_d.sum()):,} of {R_d * R_d:,} pixels covered")

    origin = G.origin
    pitch = G.pitch
    shape = np.array(G.solid.shape)
    band_limit = max(1, round(0.04 * grid_res))
    depth_band = band_limit * pitch

    # Sub-grid: the detail's front surface inside the box, in the global frame,
    # padded by the band and a margin.
    detail_front = front_points(detail_v, info["detail_camera"], R_d, _detail_rect(info, shrink=0.0))
    if len(detail_front) == 0:
        raise RuntimeError("detail has no surface inside the box")
    placed = _apply(T, detail_front)
    pad_units = (band_limit + SUBGRID_MARGIN) * pitch
    lo = np.floor((placed.min(axis=0) - pad_units - origin) / pitch).astype(np.int64)
    hi = np.ceil((placed.max(axis=0) + pad_units - origin) / pitch).astype(np.int64) + 1
    lo = np.clip(lo, 0, shape - 1)
    hi = np.clip(hi, lo + 1, shape)
    sub_shape = hi - lo
    if int(np.prod(sub_shape.astype(np.int64))) > MAX_SUBGRID_VOXELS:
        raise RuntimeError("region too large")
    sub = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub_origin = origin + lo * pitch

    # Voxel positions (marching cubes convention: index i at origin + i * pitch).
    xs = (sub_origin[0] + np.arange(sub_shape[0]) * pitch).astype(np.float32)
    ys = (sub_origin[1] + np.arange(sub_shape[1]) * pitch).astype(np.float32)
    zs = (sub_origin[2] + np.arange(sub_shape[2]) * pitch).astype(np.float32)

    # Box and camera-facing depth weights, from the global camera.
    u, v = project_axes(xs[:, None, None], ys[None, :, None], zs[None, None, :], camera, R_g)
    x0, y0, x1, y1 = box
    edge = np.minimum(np.minimum(u - x0, x1 - u), np.minimum(v - y0, y1 - v))
    w = np.clip(edge / (BOX_FEATHER * min(x1 - x0, y1 - y0)), 0, 1).astype(np.float32)
    del edge
    front_g = _front_depth_map(global_v, global_f, camera, R_g)
    # Blend only where the full model has a surface at that pixel, fading to
    # zero at its silhouette. Where it has none, its front depth is -inf, which
    # used to make the depth band unbounded: the detail then filled each such
    # pixel column from its front to the back of the sub-grid, a slab of
    # extrusions behind the head.
    has_g = np.isfinite(front_g)
    global_cover = np.clip(2.0 * ndimage.gaussian_filter(has_g.astype(np.float32), SILHOUETTE_SIGMA_PX) - 1.0, 0, 1)
    front_g = np.where(has_g, front_g, 0.0)
    pix_u = np.clip(np.floor(u), 0, R_g - 1).astype(np.int64)
    pix_v = np.clip(np.floor(v), 0, R_g - 1).astype(np.int64)
    del u, v
    w *= global_cover[pix_v, pix_u].astype(np.float32)
    w *= np.clip(
        (zs[None, None, :] - front_g[pix_v, pix_u] + depth_band) / (0.5 * depth_band), 0, 1,
    ).astype(np.float32)
    del pix_u, pix_v, front_g, has_g, global_cover

    # The detail depth solid, evaluated per voxel in the detail camera.
    grid_points = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    in_detail = _apply(T_inv, grid_points.astype(np.float64))
    del grid_points
    du, dv, _ = project(in_detail, info["detail_camera"], R_d)
    inside_px = (du >= 0) & (du < R_d) & (dv >= 0) & (dv < R_d)
    iu = np.clip(np.floor(du).astype(np.int64), 0, R_d - 1)
    iv = np.clip(np.floor(dv).astype(np.int64), 0, R_d - 1)
    has = inside_px & covered_d[iv, iu]
    # Depth behind the detail surface, in global units; a ramp about 2 voxels
    # wide stands in for the blurred step of a voxel solid.
    behind = np.where(has, (front_d[iv, iu] - in_detail[:, 2]) * sigma, -np.inf)
    # Backstop: the detail is a shell of finite thickness behind its front,
    # not an unbounded column, so a stray patch cannot run far backwards. It
    # must stay deeper than real protrusions (a nose stands well proud of the
    # full model's surface) plus the band the blend reaches inward.
    thickness = 4.0 * depth_band
    detail_field = (
        np.clip(0.5 + behind / (4.0 * pitch), 0, 1) * np.clip(0.5 + (thickness - behind) / (4.0 * pitch), 0, 1)
    ).astype(np.float32).reshape(tuple(sub_shape))
    has = has.reshape(tuple(sub_shape))
    del in_detail, du, dv, iu, iv, behind, inside_px
    # Feather the coverage edge so the blend does not step at the detail's silhouette.
    coverage = ndimage.gaussian_filter(has.astype(np.float32), WEIGHT_SIGMA)
    w *= np.clip(2.0 * coverage - 0.5, 0, 1)
    del has, coverage

    # Surface band: full outside the global solid, BAND voxels inward. The
    # distance transform runs on a padded region so it does not see the border.
    pad = band_limit + 2
    rlo = np.clip(lo - pad, 0, shape)
    rhi = np.clip(hi + pad, rlo, shape)
    solid_g_region = G.solid[tuple(slice(a, b) for a, b in zip(rlo, rhi))]
    signed = ndimage.distance_transform_edt(solid_g_region) - ndimage.distance_transform_edt(~solid_g_region)
    offset = lo - rlo
    signed = signed[tuple(slice(o, o + n) for o, n in zip(offset, sub_shape))]
    inward = np.clip((band_limit - signed) / (0.5 * band_limit), 0, 1)
    w *= np.where(signed <= 0, 1.0, inward).astype(np.float32)
    del signed, inward, solid_g_region

    w = ndimage.gaussian_filter(w, WEIGHT_SIGMA)

    # One field, one marching cubes pass, so the seam is closed by construction.
    F = blur_solid(G.solid, FIELD_SIGMA)
    before = int(G.solid.sum())
    F[sub] = (1 - w) * F[sub] + w * detail_field
    del detail_field

    after = int((F > 0.5).sum())
    weighted = int((w > 0.5).sum())
    log(
        f"  Detail merged: sub-grid {sub_shape[0]}x{sub_shape[1]}x{sub_shape[2]}, "
        f"weight>0.5 voxels {weighted:,}, volume change {100 * (after - before) / max(before, 1):+.2f}%"
    )
    merged = surface_from_field(F, origin, pitch, taubin_iterations)
    return np.asarray(merged.vertices, dtype=np.float64), np.asarray(merged.faces, dtype=np.int64)


COLOUR_GAIN_RANGE = (0.7, 1.4)


def match_colour(detail, base, weights, channels=3):
    """Shift the detail's colour channels to the full model's mean and spread.

    The two runs see the same pixels but bake them a little differently (the
    detail tends darker and more saturated), which shows as a patch. Each colour
    channel is matched over the shared texels, weighted by the blend, with the
    gain kept to a modest range so an odd region cannot blow it out.
    """
    weights = np.asarray(weights, dtype=np.float64)
    if weights.sum() <= 0:
        return detail
    out = np.array(detail, dtype=np.float32, copy=True)
    wn = weights / weights.sum()
    for c in range(min(channels, out.shape[1])):
        d, b = out[:, c].astype(np.float64), np.asarray(base[:, c], dtype=np.float64)
        mu_d, mu_b = (wn * d).sum(), (wn * b).sum()
        sd_d = np.sqrt((wn * (d - mu_d) ** 2).sum())
        sd_b = np.sqrt((wn * (b - mu_b) ** 2).sum())
        gain = np.clip(sd_b / sd_d if sd_d > 1e-6 else 1.0, *COLOUR_GAIN_RANGE)
        out[:, c] = np.clip((d - mu_d) * gain + mu_b, 0.0, 1.0)
    return out


def detail_colour_sampler(
    info, detail_coords, detail_attrs, detail_grid, mesh_v, mesh_f, global_grid, base_sampler, match=True,
):
    """Wrap the bake's voxel sampler to take colour from the detail inside the region.

    The detail's texture voxels live in its own frame. Each bake position is
    mapped into that frame with the inverse alignment and sampled there. The
    colour blends from the full model's to the detail's with the same box
    feather and camera-facing depth band as the geometry merge, and toward
    whichever source's texture voxels lie nearer the merged surface.
    """
    T = np.array(info["alignment"]["T"])
    T_inv = np.linalg.inv(T)
    camera = info["camera"]
    R_g = int(info["global_R"])
    x0, y0, x1, y1 = info["box_preprocessed"]
    feather = BOX_FEATHER * min(x1 - x0, y1 - y0)
    voxel = 1.0 / global_grid
    depth_band = max(1, round(0.04 * global_grid)) * voxel
    front = _front_depth_map(mesh_v, mesh_f, camera, R_g)
    detail_world = (np.asarray(detail_coords, dtype=np.float64) + 0.5) / detail_grid - 0.5
    detail_tree = cKDTree(_apply(T, detail_world))
    global_trees = {}

    def sample(positions, voxel_coords, voxel_attrs, grid_size):
        base = base_sampler(positions, voxel_coords, voxel_attrs, grid_size)
        positions = np.asarray(positions, dtype=np.float64)
        u, v, _ = project(positions, camera, R_g)
        edge = np.minimum(np.minimum(u - x0, x1 - u), np.minimum(v - y0, y1 - v))
        w = np.clip(edge / feather, 0, 1)
        iu = np.clip(np.floor(u).astype(np.int64), 0, R_g - 1)
        iv = np.clip(np.floor(v).astype(np.int64), 0, R_g - 1)
        w *= np.clip((positions[:, 2] - front[iv, iu] + depth_band) / (0.5 * depth_band), 0, 1)
        active = w > 0
        if not active.any():
            return base
        # Take colour from whichever source lies nearer the merged surface. In
        # the region's core the surface is the detail's; at the blend's edges
        # it may sit nearer the full model's surface.
        key = id(voxel_coords)
        if key not in global_trees:
            global_trees[key] = cKDTree((np.asarray(voxel_coords, dtype=np.float64) + 0.5) / grid_size - 0.5)
        d_detail, _ = detail_tree.query(positions[active])
        d_global, _ = global_trees[key].query(positions[active])
        w[active] *= np.clip(0.5 + (d_global - d_detail) / (2.0 * voxel), 0, 1)
        active = w > 0
        if not active.any():
            return base
        detail = base_sampler(
            _apply(T_inv, positions[active]).astype(np.float32), detail_coords, detail_attrs, detail_grid,
        )
        if match:
            detail = match_colour(detail, base[active], w[active])
        out = base.copy()
        wa = w[active, None].astype(np.float32)
        out[active] = (1 - wa) * base[active] + wa * detail
        print(f"    Detail colour: {int((w > 0.5).sum()):,} of {len(w):,} texels from the detail", flush=True)
        return out

    return sample
