"""The mesh operations. Each takes a trimesh mesh plus keyword parameters and returns an OpResult.

Topology-changing operations run on manifold3d solids that carry the UVs (solid.py), so the
texture is kept and new surfaces are patched with a plain colour. rebake() is the fallback for a
model that cannot be made a solid with its UVs.
Operations that keep vertex order (scale, rotate, smooth) keep the UVs untouched.
Y is up everywhere.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy import sparse
from scipy.spatial import cKDTree

from . import regions, solid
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
from .texture import rebake

UP = 1


# --- helpers ---------------------------------------------------------------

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
    report = solid.watertight_report(mesh)
    watertight = report["watertight"]
    volume_cm3 = float(abs(mesh.volume)) * 1e6 if watertight else None
    symmetry = {name: round(_symmetry(mesh, AXES[name]), 4) for name in ("x", "y", "z")}
    data = {
        "size_mm": {"x": round(float(size[0]), 2), "y": round(float(size[1]), 2),
                    "z": round(float(size[2]), 2)},
        "faces": int(len(mesh.faces)),
        "watertight": watertight,
        "open_edges": report["open_edges"],
        "touching_edges": report["touching_edges"],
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
    # Smooth the merged surface: a textured mesh splits its vertices along UV seams, and
    # smoothing the copies separately pulls the seams apart (the model stops being a solid).
    positions = np.asarray(mesh.vertices, dtype=np.float64)
    unique, inverse = trimesh.grouping.unique_rows(positions, digits=9)
    faces = inverse[np.asarray(mesh.faces, dtype=np.int64)]
    smooth = _neighbour_matrix(len(unique), faces)
    v = positions[unique].copy()
    wcol = w[unique][:, None]
    for _ in range(n_iter):
        v = v + lam * wcol * (smooth @ v - v)
        v = v + mu * wcol * (smooth @ v - v)
    out = mesh.copy()
    out.vertices = v[inverse]
    return _kept(mesh, out, f"Smoothed a region: strength {s:g}, {n_iter} iterations.")


def scale_region(mesh: trimesh.Trimesh, region, factor: float) -> OpResult:
    pieces = regions.parts(mesh, region)
    f = require_number("factor", factor, 0.5, 2.0)
    v = np.asarray(mesh.vertices, dtype=np.float64).copy()
    for w in pieces:  # each part (such as each wing) scales about its own centre
        centre = (v * w[:, None]).sum(axis=0) / w.sum()
        v = v + (v - centre) * ((f - 1.0) * w[:, None])  # weight 0 leaves a vertex exactly as it was
    out = mesh.copy()
    out.vertices = v
    label = f"{len(pieces)} parts" if len(pieces) > 1 else "a region"
    return _kept(mesh, out, f"Scaled {label} by {f:g}.")


# --- topology changes (solids; texture kept and patched) ----------------------------------
#
# Each op runs on the model as a manifold3d solid with its UVs carried along (see solid.py).
# Surviving faces keep their texture exactly; new faces are a plain fill colour. If the model
# cannot be made a solid with its UVs, the op runs on plain geometry and the texture is re-baked.


def _solid_op(mesh: trimesh.Trimesh, build, summary: str, fill=None) -> OpResult:
    try:
        sol = solid.to_solid(mesh)
    except OpError:
        sol = solid.geometry_solid(mesh)  # raises OpError if it cannot be closed
    result = build(sol.manifold)
    patched = solid.from_solid(mesh, sol, result, fill=fill)
    if patched.textured:
        return OpResult(mesh=patched.mesh, summary=summary, texture="patched",
                        untextured_area_pct=patched.untextured_area_pct)
    return _finish(mesh, patched.mesh, summary, fill=fill)


def _lowest(mesh: trimesh.Trimesh) -> float:
    return float(mesh.bounds[0][UP])


def flatten_base(mesh: trimesh.Trimesh, cut_mm: float) -> OpResult:
    height_mm = float(mesh.extents[UP]) * MM
    cut = require_number("cut_mm", cut_mm, 0.1, max(0.1, height_mm * 0.9))
    level = _lowest(mesh) + _mm(cut)
    return _solid_op(mesh, lambda m: m.trim_by_plane((0.0, 1.0, 0.0), level),
                     f"Cut {cut:g} mm off the bottom and capped it, so the model stands.")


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
    if shape == "round":
        width = max(ex, ez) + 2 * _mm(margin)
        base = solid.primitive_solid("cylinder", np.array([width, top - bottom, width]))
    else:
        base = solid.primitive_solid(
            "box", np.array([ex + 2 * _mm(margin), top - bottom, ez + 2 * _mm(margin)]))
    base = base.translate((cx, (bottom + top) / 2, cz))
    summary = f"Added a {shape} base {height:g} mm tall with a {margin:g} mm margin."
    if colour is not None:
        summary += f" New surface is {colour}."
    return _solid_op(mesh, lambda m: m + base, summary, fill=fill)


def mirror(mesh: trimesh.Trimesh, axis: str, keep: str) -> OpResult:
    ax = axis_index("axis", axis)
    keep = require_choice("keep", keep, ("positive", "negative"))
    sign = 1.0 if keep == "positive" else -1.0
    centre = float((mesh.bounds[0][ax] + mesh.bounds[1][ax]) / 2)
    normal = [0.0, 0.0, 0.0]
    normal[ax] = sign
    unit = [0.0, 0.0, 0.0]
    unit[ax] = 1.0
    shift = [0.0, 0.0, 0.0]
    shift[ax] = 2.0 * centre

    def build(m):
        half = m.trim_by_plane(tuple(normal), sign * centre)
        if half.is_empty():
            raise OpError("the mirror plane leaves nothing to keep.")
        # Reflect through the plane x[ax] = centre: mirror through 0, then move by 2 * centre.
        return half + half.mirror(tuple(unit)).translate(tuple(shift))

    return _solid_op(mesh, build, f"Mirrored the {keep} side across the {'xyz'[ax]} centre plane.")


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
    lo, hi = mesh.bounds
    point = lo + c * (hi - lo)
    prim = solid.primitive_solid(shape, dims / MM).translate(tuple(float(v) for v in point))

    def build(m):
        result = m - prim if op == "subtract" else m + prim
        if result.is_empty():
            raise OpError("the boolean removed the whole model; use a smaller shape.")
        return result

    return _solid_op(mesh, build, f"{'Subtracted' if op == 'subtract' else 'Added'} a {shape} "
                                  f"({dims[0]:g} x {dims[1]:g} x {dims[2]:g} mm).")


SIMPLIFY_MAX_TOLERANCE = 0.02  # fraction of the diagonal: the surface never moves further
SIMPLIFY_ACCEPT = 0.85  # a result between this fraction of the target and the target is good
SIMPLIFY_STEPS = 8


def _simplify_to(m, target: int, diag: float):
    """manifold3d simplify, searching its tolerance for a face count just under the target.

    Face count falls roughly as a power of the tolerance, so each step interpolates in log-log
    space between the closest results above and below the target.
    """
    lo_tol, lo_n = 1e-7 * diag, m.num_tri()  # tiny tolerance: about the input count
    hi_tol, hi_n = SIMPLIFY_MAX_TOLERANCE * diag, None
    best = None
    tol = 1e-3 * diag
    for _ in range(SIMPLIFY_STEPS):
        result = m.simplify(tol)
        n = result.num_tri()
        if n <= target:
            if best is None or n > best.num_tri():
                best = result
            if n >= SIMPLIFY_ACCEPT * target:
                break
            hi_tol, hi_n = tol, n
        else:
            lo_tol, lo_n = tol, n
        if hi_n is None:
            tol = min(tol * 4.0, hi_tol)
            if tol >= SIMPLIFY_MAX_TOLERANCE * diag and lo_tol >= tol:
                break
        else:
            goal = 0.95 * target
            span = np.log(hi_n) - np.log(lo_n)
            frac = (np.log(goal) - np.log(lo_n)) / span if span != 0 else 0.5
            frac = float(np.clip(frac, 0.1, 0.9))
            tol = float(np.exp(np.log(lo_tol) + frac * (np.log(hi_tol) - np.log(lo_tol))))
    if best is None:
        raise OpError(f"The model could not be reduced to {target} faces without moving the "
                      "surface too far. Try a larger target.")
    return best


def simplify(mesh: trimesh.Trimesh, target_faces: int) -> OpResult:
    target = int(require_number("target_faces", target_faces, 100, 2_000_000))
    if target >= len(mesh.faces):
        return OpResult(mesh=mesh, summary=f"Already at or below {target} faces.",
                        texture="kept" if has_texture(mesh) else "none", changed=False)
    diag = float(np.linalg.norm(mesh.extents))
    result = _solid_op(mesh, lambda m: _simplify_to(m, target, diag), "")
    result.summary = f"Reduced the mesh to {len(result.mesh.faces)} faces."
    return result


def repair(mesh: trimesh.Trimesh) -> OpResult:
    before = solid.watertight_report(mesh)
    if before["watertight"]:
        return OpResult(mesh=mesh, summary="Nothing to repair: the model is already a closed solid.",
                        texture="kept" if has_texture(mesh) else "none", changed=False)
    try:
        result = _solid_op(mesh, lambda m: m, "")
    except OpError:
        raise OpError(f"could not close the model: it has {before['open_edges']} open edges that "
                      "hole filling could not close. Undo the change that opened them instead.") from None
    after = solid.watertight_report(result.mesh)
    result.summary = (f"Made the model a closed solid: open edges {before['open_edges']} -> "
                      f"{after['open_edges']}, watertight {before['watertight']} -> "
                      f"{after['watertight']}.")
    return result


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
