"""The mesh operations. Each takes a trimesh mesh plus keyword parameters and returns an OpResult.

Topology-changing operations go through rebake(), so callers never handle textures.
Operations that keep vertex order (scale, rotate, smooth) keep the UVs untouched.
Y is up everywhere.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import sparse
from scipy.spatial import cKDTree
from trimesh.visual.color import ColorVisuals
from trimesh.visual.texture import TextureVisuals

from . import regions
from .core import (
    MM,
    AXES,
    OpError,
    OpResult,
    axis_index,
    has_texture,
    parse_hex,
    require_choice,
    require_number,
)
from .texture import closest_on, rebake

UP = 1


# --- helpers ---------------------------------------------------------------

def _geometry(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Plain geometry with merged vertices and no UVs, for topology work."""
    g = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces, dtype=np.int64),
        process=True,
    )
    g.update_faces(g.nondegenerate_faces())
    g.remove_unreferenced_vertices()
    return g


def _finish(old: trimesh.Trimesh, new: trimesh.Trimesh, summary: str, fill=None) -> OpResult:
    if has_texture(old):
        baked, pct = rebake(old, new, fill=fill)
        return OpResult(mesh=baked, summary=summary, texture="baked", untextured_area_pct=pct)
    return OpResult(mesh=new, summary=summary, texture="none", untextured_area_pct=0.0)


def _kept(mesh: trimesh.Trimesh, out: trimesh.Trimesh, summary: str) -> OpResult:
    label = "kept" if has_texture(mesh) else "none"
    return OpResult(mesh=out, summary=summary, texture=label, untextured_area_pct=0.0)


def _about(centre: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    t_in = np.eye(4)
    t_in[:3, 3] = -centre
    t_out = np.eye(4)
    t_out[:3, 3] = centre
    return t_out @ matrix @ t_in


def _mm(value: float) -> float:
    return value / MM


def _fmt(value: float) -> str:
    return f"{value:.1f}"


def _symmetry(mesh: trimesh.Trimesh, ax: int) -> float:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    centre = float((mesh.bounds[0][ax] + mesh.bounds[1][ax]) / 2)
    mirrored = verts.copy()
    mirrored[:, ax] = 2 * centre - verts[:, ax]
    diag = float(np.linalg.norm(mesh.extents))
    dist, _ = cKDTree(verts).query(mirrored)
    return float(np.mean(dist <= 0.01 * diag))


def _neighbour_matrix(n: int, faces: np.ndarray) -> sparse.csr_matrix:
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    rows = np.concatenate([e[:, 0], e[:, 1]])
    cols = np.concatenate([e[:, 1], e[:, 0]])
    adj = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    deg = np.asarray(adj.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sparse.diags(1.0 / deg) @ adj


# --- read-only ---------------------------------------------------------------

def describe(mesh: trimesh.Trimesh) -> OpResult:
    size = mesh.extents * MM
    watertight = bool(mesh.is_watertight)
    volume_cm3 = float(mesh.volume) * 1e6 if watertight else None
    symmetry = {name: round(_symmetry(mesh, AXES[name]), 4) for name in ("x", "y", "z")}
    data = {
        "size_mm": {"x": round(float(size[0]), 2), "y": round(float(size[1]), 2),
                    "z": round(float(size[2]), 2)},
        "faces": int(len(mesh.faces)),
        "watertight": watertight,
        "volume_cm3": None if volume_cm3 is None else round(volume_cm3, 2),
        "lowest_y_mm": round(float(mesh.bounds[0][UP]) * MM, 2),
        "symmetry": symmetry,
        "textured": has_texture(mesh),
    }
    summary = (
        f"Size {size[0]:.1f} x {size[1]:.1f} x {size[2]:.1f} mm (y is up), "
        f"{len(mesh.faces)} faces, "
        f"{'watertight' if watertight else 'not watertight'}, "
        f"symmetry x {symmetry['x']:.2f} / y {symmetry['y']:.2f} / z {symmetry['z']:.2f}."
    )
    return OpResult(mesh=mesh, summary=summary, texture="kept" if has_texture(mesh) else "none",
                    changed=False, data=data)


# --- transforms that keep the UVs ------------------------------------------

def set_size_mm(mesh: trimesh.Trimesh, axis: str, size_mm: float, uniform: bool = True) -> OpResult:
    ax = axis_index("axis", axis, allow_longest=True)
    size = require_number("size_mm", size_mm, 1, 5000)
    if ax < 0:
        ax = int(np.argmax(mesh.extents))
    current = float(mesh.extents[ax])
    if current <= 0:
        raise OpError("the model has no size along that axis.")
    factor = (size / MM) / current
    scales = np.full(3, factor) if uniform else np.ones(3)
    if not uniform:
        scales[ax] = factor
    matrix = np.eye(4)
    matrix[:3, :3] = np.diag(scales)
    out = mesh.copy()
    out.apply_transform(_about(mesh.bounds.mean(axis=0), matrix))
    name = "xyz"[ax]
    return _kept(mesh, out, f"Set {name} to {size:.1f} mm"
                 + (" (uniform)." if uniform else " (other axes unchanged)."))


def rotate(mesh: trimesh.Trimesh, axis: str, degrees: float) -> OpResult:
    ax = axis_index("axis", axis)
    deg = require_number("degrees", degrees, -360, 360)
    direction = np.zeros(3)
    direction[ax] = 1.0
    matrix = trimesh.transformations.rotation_matrix(np.radians(deg), direction, mesh.bounds.mean(axis=0))
    out = mesh.copy()
    out.apply_transform(matrix)
    return _kept(mesh, out, f"Rotated {deg:g} degrees about {'xyz'[ax]}.")


def drop_to_floor(mesh: trimesh.Trimesh) -> OpResult:
    lo, hi = mesh.bounds
    shift = np.array([-(lo[0] + hi[0]) / 2, -lo[UP], -(lo[2] + hi[2]) / 2])
    out = mesh.copy()
    out.apply_translation(shift)
    return _kept(mesh, out, "Moved the lowest point to y = 0 and centred on x and z.")


def smooth_region(mesh: trimesh.Trimesh, region, strength: float = 0.5, iterations: int = 5) -> OpResult:
    w = regions.weights(mesh, region)
    s = require_number("strength", strength, 0, 1)
    n_iter = int(require_number("iterations", iterations, 1, 50))
    lam, mu = 0.5 * s, -0.53 * s
    faces = np.asarray(mesh.faces, dtype=np.int64)
    smooth = _neighbour_matrix(len(mesh.vertices), faces)
    v = np.asarray(mesh.vertices, dtype=np.float64).copy()
    wcol = w[:, None]
    for _ in range(n_iter):
        v = v + lam * wcol * (smooth @ v - v)
        v = v + mu * wcol * (smooth @ v - v)
    out = mesh.copy()
    out.vertices = v
    return _kept(mesh, out, f"Smoothed a region: strength {s:g}, {n_iter} iterations.")


def scale_region(mesh: trimesh.Trimesh, region, factor: float) -> OpResult:
    w = regions.weights(mesh, region)
    f = require_number("factor", factor, 0.5, 2.0)
    centre = (np.asarray(mesh.vertices) * w[:, None]).sum(axis=0) / w.sum()
    v = np.asarray(mesh.vertices, dtype=np.float64)
    v = centre + (v - centre) * (1.0 + (f - 1.0) * w[:, None])
    out = mesh.copy()
    out.vertices = v
    return _kept(mesh, out, f"Scaled a region by {f:g}.")


# --- topology changes (texture is rebaked) ----------------------------------

def flatten_base(mesh: trimesh.Trimesh, cut_mm: float) -> OpResult:
    height_mm = float(mesh.extents[UP]) * MM
    cut = require_number("cut_mm", cut_mm, 0.1, max(0.1, height_mm * 0.9))
    g = _geometry(mesh)
    origin = np.array([0.0, float(g.bounds[0][UP]) + _mm(cut), 0.0])
    normal = np.array([0.0, 1.0, 0.0])
    sliced = trimesh.intersections.slice_mesh_plane(g, plane_normal=normal, plane_origin=origin, cap=True)
    if len(sliced.faces) == 0:
        raise OpError("the cut removes the whole model; use a smaller cut_mm.")
    return _finish(mesh, sliced, f"Cut {cut:g} mm off the bottom and capped it, so the model stands.")


def add_base(mesh: trimesh.Trimesh, shape: str, height_mm: float, margin_mm: float = 2,
             colour: str | None = None) -> OpResult:
    shape = require_choice("shape", shape, ("round", "square"))
    height = require_number("height_mm", height_mm, 0.5, 500)
    margin = require_number("margin_mm", margin_mm, 0, 200)
    fill = parse_hex("colour", colour)
    overlap = _mm(1.0)  # 1 mm into the model so the union has real volume to join on
    lo, hi = mesh.bounds
    cx, cz = (lo[0] + hi[0]) / 2, (lo[2] + hi[2]) / 2
    ex, ez = float(mesh.extents[0]), float(mesh.extents[2])
    bottom = float(lo[UP]) - _mm(height)
    top = float(lo[UP]) + overlap
    base_h = top - bottom
    if shape == "round":
        radius = max(ex, ez) / 2 + _mm(margin)
        base = trimesh.creation.cylinder(radius=radius, height=base_h, sections=96)
        base.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    else:
        base = trimesh.creation.box(extents=(ex + 2 * _mm(margin), base_h, ez + 2 * _mm(margin)))
    base.apply_translation([cx, (bottom + top) / 2, cz])
    g = _geometry(mesh)
    united = trimesh.boolean.union([g, base], engine="manifold")
    if len(united.faces) == 0:
        raise OpError("the base could not be joined to the model.")
    united = trimesh.Trimesh(vertices=united.vertices, faces=united.faces, process=True)
    summary = f"Added a {shape} base {height:g} mm tall with a {margin:g} mm margin."
    if has_texture(mesh):
        return _finish(mesh, united, summary + (f" New surface is {colour}." if fill is not None else ""),
                       fill=fill)
    if fill is not None:
        centroids = united.triangles_center
        colours = np.tile(np.array([0.78, 0.74, 0.70, 1.0]), (len(united.faces), 1))
        below = centroids[:, UP] < float(lo[UP]) - 1e-9
        colours[below] = np.array([*fill, 255]) / 255.0
        united.visual = ColorVisuals(mesh=united, face_colors=(colours * 255).astype(np.uint8))
    return _finish(mesh, united, summary)


def mirror(mesh: trimesh.Trimesh, axis: str, keep: str) -> OpResult:
    ax = axis_index("axis", axis)
    keep = require_choice("keep", keep, ("positive", "negative"))
    sign = 1.0 if keep == "positive" else -1.0
    centre = float((mesh.bounds[0][ax] + mesh.bounds[1][ax]) / 2)
    g = _geometry(mesh)
    normal = np.zeros(3)
    normal[ax] = sign
    origin = np.zeros(3)
    origin[ax] = centre
    half = trimesh.intersections.slice_mesh_plane(g, plane_normal=normal, plane_origin=origin, cap=True)
    if len(half.faces) == 0:
        raise OpError("the mirror plane leaves nothing to keep.")

    def reflect(m: trimesh.Trimesh) -> trimesh.Trimesh:
        v = np.asarray(m.vertices, dtype=np.float64).copy()
        v[:, ax] = 2 * centre - v[:, ax]
        return trimesh.Trimesh(vertices=v, faces=np.asarray(m.faces)[:, [0, 2, 1]], process=False)

    reflected = reflect(half)
    joined = trimesh.Trimesh(
        vertices=np.vstack([half.vertices, reflected.vertices]),
        faces=np.vstack([half.faces, reflected.faces + len(half.vertices)]),
        process=True,
    )
    summary = f"Mirrored the {keep} side across the {'xyz'[ax]} centre plane."
    if not has_texture(mesh):
        return _finish(mesh, joined, summary)
    # The source is the kept side of the original plus its reflection, so each mirrored point
    # takes the colour of the kept point it copies. Only the kept side is used: a symmetric
    # model's other side coincides with the reflection, and the closest point would then be a
    # tie between two different colours.
    old_uv = np.asarray(mesh.visual.uv, dtype=np.float64)
    src_v = np.asarray(mesh.vertices, dtype=np.float64)
    src_f = np.asarray(mesh.faces, dtype=np.int64)
    tri_centres = src_v[src_f].mean(axis=1)
    kept_f = src_f[(tri_centres[:, ax] - centre) * sign >= 0]
    mirror_v = src_v.copy()
    mirror_v[:, ax] = 2 * centre - src_v[:, ax]
    source = trimesh.Trimesh(
        vertices=np.vstack([src_v, mirror_v]),
        faces=np.vstack([kept_f, kept_f[:, [0, 2, 1]] + len(src_v)]),
        process=False,
    )
    source.visual = TextureVisuals(
        uv=np.vstack([old_uv, old_uv]), material=mesh.visual.material
    )
    baked, pct = rebake(source, joined)
    return OpResult(mesh=baked, summary=summary, texture="baked", untextured_area_pct=pct)


def boolean_primitive(mesh: trimesh.Trimesh, op: str, shape: str, centre, size_mm) -> OpResult:
    op = require_choice("op", op, ("add", "subtract"))
    shape = require_choice("shape", shape, ("sphere", "box", "cylinder"))
    c = regions._vec3("centre", centre)
    if np.any(c < 0) or np.any(c > 1):
        raise OpError("centre must be normalised, between 0 and 1 on every axis.")
    if isinstance(size_mm, (int, float)):
        dims = np.array([float(size_mm)] * 3)
    else:
        dims = regions._vec3("size_mm", size_mm)
    if np.any(dims < 1) or np.any(dims > 5000):
        raise OpError("size_mm must be between 1 and 5000 mm on every axis.")
    d = dims / MM
    if shape == "sphere":
        prim = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
        prim.apply_scale(d / 2)
    elif shape == "box":
        prim = trimesh.creation.box(extents=d)
    else:
        prim = trimesh.creation.cylinder(radius=d[0] / 2, height=d[1], sections=96)
        prim.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    lo, hi = mesh.bounds
    point = lo + c * (hi - lo)
    prim.apply_translation(point)
    g = _geometry(mesh)
    if op == "subtract":
        result = trimesh.boolean.difference([g, prim], engine="manifold")
    else:
        result = trimesh.boolean.union([g, prim], engine="manifold")
    if len(result.faces) == 0:
        raise OpError("the boolean removed the whole model; use a smaller shape.")
    result = trimesh.Trimesh(vertices=result.vertices, faces=result.faces, process=True)
    return _finish(mesh, result, f"{'Subtracted' if op == 'subtract' else 'Added'} a {shape} "
                                 f"({dims[0]:g} x {dims[1]:g} x {dims[2]:g} mm).")


def simplify(mesh: trimesh.Trimesh, target_faces: int) -> OpResult:
    target = int(require_number("target_faces", target_faces, 100, 2_000_000))
    if target >= len(mesh.faces):
        return OpResult(mesh=mesh, summary=f"Already at or below {target} faces.",
                        texture="kept" if has_texture(mesh) else "none", changed=False)
    g = _geometry(mesh)
    reduced = g.simplify_quadric_decimation(face_count=target)
    # The decimator can stall or drift at extreme ratios. Refuse rather than return a damaged
    # model: the result must reach the target and stay within 2% of the diagonal of the surface.
    if len(reduced.faces) > target * 1.05:
        raise OpError(f"The model could not be reduced to {target} faces; the closest was "
                      f"{len(reduced.faces)}. Try a larger target.")
    diag = float(np.linalg.norm(g.extents))
    _, drift, _ = closest_on(g, np.asarray(reduced.vertices))
    if len(drift) and float(drift.max()) > 0.02 * diag:
        raise OpError(f"Reducing to {target} faces would move the surface too far. "
                      "Try a larger target.")
    return _finish(mesh, reduced, f"Reduced the mesh to {len(reduced.faces)} faces.")


def repair(mesh: trimesh.Trimesh) -> OpResult:
    g = _geometry(mesh)
    before_watertight = bool(g.is_watertight)
    before_winding = bool(g.is_winding_consistent)
    before_faces = len(g.faces)
    trimesh.repair.fix_winding(g)
    trimesh.repair.fix_normals(g)
    trimesh.repair.fill_holes(g)
    after_watertight = bool(g.is_watertight)
    after_winding = bool(g.is_winding_consistent)
    if before_watertight == after_watertight and before_winding == after_winding and \
            len(g.faces) == before_faces:
        return OpResult(mesh=mesh, summary="Nothing to repair.",
                        texture="kept" if has_texture(mesh) else "none", changed=False)
    summary = (f"Watertight {before_watertight} -> {after_watertight}; "
               f"winding consistent {before_winding} -> {after_winding}; "
               f"faces {before_faces} -> {len(g.faces)}.")
    return _finish(mesh, g, summary)


# --- dispatch ----------------------------------------------------------------

OPERATIONS = {
    "describe": describe,
    "set_size_mm": set_size_mm,
    "rotate": rotate,
    "drop_to_floor": drop_to_floor,
    "flatten_base": flatten_base,
    "add_base": add_base,
    "smooth_region": smooth_region,
    "scale_region": scale_region,
    "mirror": mirror,
    "boolean_primitive": boolean_primitive,
    "simplify": simplify,
    "repair": repair,
}


def apply(name: str, mesh: trimesh.Trimesh, **params) -> OpResult:
    if name not in OPERATIONS:
        raise OpError(f"unknown operation {name!r}.")
    try:
        return OPERATIONS[name](mesh, **params)
    except TypeError as exc:
        raise OpError(f"bad parameters for {name}: {exc}") from None
