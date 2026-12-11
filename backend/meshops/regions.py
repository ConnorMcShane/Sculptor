"""Turn a region spec into per-vertex weights in [0, 1].

Region coordinates are normalised to the mesh's bounding box: 0 is the minimum corner and
1 is the maximum on each axis. A sphere's radius is a fraction of the largest extent.

Accepted specs:
  {"kind": "box", "min": [x, y, z], "max": [x, y, z]}
  {"kind": "pick", "centre": [x, y, z], "radius": r}     point plus radius
  {"kind": "located", "centre": [x, y, z], "radius": r}  a resolved vision locate result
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


def weights(mesh: trimesh.Trimesh, spec) -> np.ndarray:
    if not isinstance(spec, dict) or "kind" not in spec:
        raise OpError('region must be an object with a "kind" of box, pick or located.')
    kind = spec["kind"]
    lo, hi = mesh.bounds
    extents = hi - lo
    points = np.asarray(mesh.vertices, dtype=np.float64)

    if kind == "box":
        nmin = _vec3("region.min", spec.get("min"))
        nmax = _vec3("region.max", spec.get("max"))
        if np.any(nmin < 0) or np.any(nmax > 1) or np.any(nmin >= nmax):
            raise OpError("region box needs 0 <= min < max <= 1 on every axis.")
        box_lo = lo + nmin * extents
        box_hi = lo + nmax * extents
        falloff = np.maximum(0.1 * (box_hi - box_lo), 1e-9)
        per_axis = []
        for a in range(3):
            outside = np.maximum(np.maximum(box_lo[a] - points[:, a], 0.0),
                                 points[:, a] - box_hi[a])
            per_axis.append(1.0 - _smoothstep(outside / falloff[a]))
        w = np.minimum.reduce(per_axis)
    elif kind in ("pick", "located"):
        centre = _vec3("region.centre", spec.get("centre"))
        if np.any(centre < 0) or np.any(centre > 1):
            raise OpError("region centre must be normalised, between 0 and 1 on every axis.")
        radius = require_number("region.radius", spec.get("radius"), 0.001, 1.0)
        world_c = lo + centre * extents
        world_r = radius * float(np.max(extents))
        d = np.linalg.norm(points - world_c, axis=1) / world_r
        w = 1.0 - _smoothstep((d - 0.6) / 0.4)
    else:
        raise OpError('region kind must be "box", "pick" or "located".')

    if not np.any(w > 0):
        raise OpError("the region does not touch the model; choose a region inside the bounding box.")
    return np.clip(w, 0.0, 1.0)
