"""Turn a region spec into per-vertex weights in [0, 1].

Region coordinates are normalised to the mesh's bounding box: 0 is the minimum corner and
1 is the maximum on each axis. A sphere's radius is a fraction of the largest extent.

Accepted specs:
  {"kind": "box", "min": [x, y, z], "max": [x, y, z]}
  {"kind": "boxes", "boxes": [{"min": ..., "max": ...}, ...]}  one box per part (a resolved
                                                                 locate result, e.g. two wings)

A "box" fades out over 10% of its size beyond its faces. A located part ("boxes") stays inside its
box: where other geometry lies just beyond a face (the body behind a wing, the neck under a head),
the weight fades to 0 inside the box; where nothing lies beyond a face (a wing tip at the model's
edge), the weight is full up to the face. So an edit to a located part never moves anything outside
the part's box (plan 04, eval rows 10 and 11).
  {"kind": "pick", "centre": [x, y, z], "radius": r}     point plus radius
  {"kind": "located", "centre": [x, y, z], "radius": r}  an older locate result, as a sphere
The agent resolves {"kind": "located", "id": N} to a "boxes" spec before it gets here.
"""
from __future__ import annotations

import numpy as np
import trimesh

from .core import OpError, require_number


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _vec3(name: str, value) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise OpError(f"{name} must be a list of three numbers.") from None
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise OpError(f"{name} must be a list of three numbers.")
    return arr


def _box_weight(points: np.ndarray, lo: np.ndarray, extents: np.ndarray, box,
                inside: bool = False) -> np.ndarray:
    if not isinstance(box, dict):
        raise OpError("each region box must be an object with min and max.")
    nmin = _vec3("region.min", box.get("min"))
    nmax = _vec3("region.max", box.get("max"))
    if np.any(nmin < 0) or np.any(nmax > 1) or np.any(nmin >= nmax):
        raise OpError("region box needs 0 <= min < max <= 1 on every axis.")
    box_lo = lo + nmin * extents
    box_hi = lo + nmax * extents
    falloff = np.maximum(0.1 * (box_hi - box_lo), 1e-9)
    if inside:
        # A located box is measured from rendered pixels and ends a hair inside the part's
        # silhouette; widen it by 2% so the part's outermost vertices (a wing tip) are inside.
        tolerance = 0.02 * (box_hi - box_lo)
        return _inner_weight(points, box_lo - tolerance, box_hi + tolerance, falloff)
    per_axis = []
    for a in range(3):
        outside = np.maximum(np.maximum(box_lo[a] - points[:, a], 0.0), points[:, a] - box_hi[a])
        per_axis.append(1.0 - _smoothstep(outside / falloff[a]))
    return np.minimum.reduce(per_axis)


def _inner_weight(points: np.ndarray, box_lo: np.ndarray, box_hi: np.ndarray,
                  falloff: np.ndarray) -> np.ndarray:
    """1 inside the box, 0 outside it, fading to 0 inside a face only when geometry lies beyond
    that face (within one falloff width, over the face's extent)."""
    inside = np.all((points >= box_lo) & (points <= box_hi), axis=1)
    weight = inside.astype(np.float64)
    near = np.all((points >= box_lo - falloff) & (points <= box_hi + falloff), axis=1)
    for a in range(3):
        for side in (-1, 1):
            edge = box_lo[a] if side < 0 else box_hi[a]
            beyond = near & ((points[:, a] < edge) if side < 0 else (points[:, a] > edge))
            if not np.any(beyond):
                continue  # the face is at the edge of the geometry: no need to fade
            depth = (points[:, a] - box_lo[a]) if side < 0 else (box_hi[a] - points[:, a])
            weight = np.minimum(weight, _smoothstep(depth / falloff[a]))
    return weight


def parts(mesh: trimesh.Trimesh, spec) -> list[np.ndarray]:
    """Per-vertex weights for each part of the region: one array per box of a "boxes" spec,
    otherwise a single array. Parts that touch no vertex are left out."""
    if not isinstance(spec, dict) or "kind" not in spec:
        raise OpError('region must be an object with a "kind" of box, pick or located.')
    kind = spec["kind"]
    lo, hi = mesh.bounds
    extents = hi - lo
    points = np.asarray(mesh.vertices, dtype=np.float64)

    if kind == "box":
        found = [_box_weight(points, lo, extents, spec)]
    elif kind == "boxes":
        boxes = spec.get("boxes")
        if not isinstance(boxes, list) or not boxes:
            raise OpError("a boxes region needs a non-empty list of boxes.")
        found = [_box_weight(points, lo, extents, box, inside=True) for box in boxes]
    elif kind in ("pick", "located"):
        if "id" in spec and "centre" not in spec:
            raise OpError("call locate first; that region id is not known.")
        centre = _vec3("region.centre", spec.get("centre"))
        if np.any(centre < 0) or np.any(centre > 1):
            raise OpError("region centre must be normalised, between 0 and 1 on every axis.")
        radius = require_number("region.radius", spec.get("radius"), 0.001, 1.0)
        world_c = lo + centre * extents
        world_r = radius * float(np.max(extents))
        d = np.linalg.norm(points - world_c, axis=1) / world_r
        found = [1.0 - _smoothstep((d - 0.6) / 0.4)]
    else:
        raise OpError('region kind must be "located", "pick" or "box".')

    found = [np.clip(w, 0.0, 1.0) for w in found if np.any(w > 0)]
    if not found:
        raise OpError("the region does not touch the model; choose a region inside the bounding box.")
    return found


def weights(mesh: trimesh.Trimesh, spec) -> np.ndarray:
    """Per-vertex weights in [0, 1] for the whole region (the largest over its parts)."""
    return np.maximum.reduce(parts(mesh, spec))
