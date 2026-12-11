"""Closed solids for topology changes, with textures kept and patched.

Every topology change (cut, base, mirror, boolean, simplify, repair) runs in manifold3d. The
mesh goes in with its UVs as vertex properties, so manifold3d carries them through:
- faces that survive keep their exact UVs;
- faces that an op splits get UVs interpolated along the cut;
- faces that are new (a cap, a base, a cavity wall) come out in a run whose original id is not
  the model's, and get UVs into a plain-colour strip added below the texture image.
No re-unwrap and no bake, so the texture stays pixel-identical away from the change.

UV convention: trimesh's. v = 0 is the bottom row of the image (see trimesh's uv_to_color).

"Watertight" means manifold3d accepts the mesh as a closed solid after merging coincident
vertices: every edge in its topology has exactly two faces. A few edges where the surface touches
itself (same positions, separate topology) are allowed and reported as touching_edges.
"""
from __future__ import annotations

from dataclasses import dataclass

import manifold3d as mf
import numpy as np
import trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .core import OpError, has_texture

LOW_FRACTION = 0.05  # the default fill is the median colour of this lowest slice
UV_SLACK = 1e-4  # UVs outside [0, 1] by more than this cannot be packed above the strip
PAD_ROWS = 2  # rows repeating the image's bottom edge, between the image and the strip


@dataclass
class Solid:
    manifold: mf.Manifold
    original_id: int
    textured: bool  # the manifold carries UVs as properties 3 and 4


def _ok(manifold: mf.Manifold) -> bool:
    return manifold.status() == mf.Error.NoError


def _uv_usable(mesh: trimesh.Trimesh) -> bool:
    if not has_texture(mesh):
        return False
    uv = np.asarray(mesh.visual.uv, dtype=np.float64)
    return len(uv) == len(mesh.vertices) and bool(
        np.all(uv >= -UV_SLACK) and np.all(uv <= 1 + UV_SLACK))


def to_solid(mesh: trimesh.Trimesh, keep_uv: bool = True) -> Solid:
    """The mesh as a manifold3d solid. Raises OpError if it is not a closed solid."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.uint32)
    textured = keep_uv and _uv_usable(mesh)
    if textured:
        uv = np.clip(np.asarray(mesh.visual.uv, dtype=np.float64), 0.0, 1.0)
        props = np.hstack([verts, uv]).astype(np.float32)
    else:
        props = verts.astype(np.float32)
    try:
        shape = mf.Mesh(vert_properties=props, tri_verts=faces).merge()
        manifold = mf.Manifold(shape)
    except Exception as exc:  # manifold3d raises ManifoldError for open or tangled input
        raise OpError(f"the model is not a closed solid ({exc}); try repair first.") from None
    if not _ok(manifold):
        raise OpError(f"the model is not a closed solid ({manifold.status()}); "
                      "try repair first.")
    manifold = manifold.as_original()
    return Solid(manifold=manifold, original_id=int(manifold.original_id()), textured=textured)


def geometry_solid(mesh: trimesh.Trimesh) -> Solid:
    """A solid without UVs, from merged geometry, filling holes if that is what it takes."""
    g = trimesh.Trimesh(np.asarray(mesh.vertices, dtype=np.float64),
                        np.asarray(mesh.faces, dtype=np.int64), process=True)
    g.update_faces(g.nondegenerate_faces())
    g.remove_unreferenced_vertices()
    try:
        return to_solid(g, keep_uv=False)
    except OpError:
        trimesh.repair.fix_winding(g)
        trimesh.repair.fill_holes(g)
        return to_solid(g, keep_uv=False)


def primitive_solid(kind: str, size: np.ndarray) -> mf.Manifold:
    """A primitive centred on the origin. size is the full extent in metres per axis."""
    if kind == "box":
        return mf.Manifold.cube(tuple(float(v) for v in size), True)
    if kind == "sphere":
        return mf.Manifold.sphere(1.0, 96).scale(tuple(float(v) / 2 for v in size))
    if kind == "cylinder":
        # manifold3d's cylinder runs along z; the model's up axis is y.
        cyl = mf.Manifold.cylinder(float(size[1]), float(size[0]) / 2, float(size[0]) / 2, 96, True)
        return cyl.rotate((-90.0, 0.0, 0.0)).scale((1.0, 1.0, float(size[2]) / float(size[0])))
    raise OpError(f"unknown primitive {kind!r}.")


# --- texture helpers (trimesh UV convention) ------------------------------------------------


def texture_rgba(mesh: trimesh.Trimesh) -> np.ndarray:
    return np.asarray(mesh.visual.material.baseColorTexture.convert("RGBA"))


def uv_rows(uv: np.ndarray, height: int) -> np.ndarray:
    """Image row for each v, in trimesh's convention (v = 0 is the bottom row)."""
    return np.clip(np.rint((1.0 - uv[:, 1]) * (height - 1)).astype(np.int64), 0, height - 1)


def uv_cols(uv: np.ndarray, width: int) -> np.ndarray:
    return np.clip(np.rint(uv[:, 0] * (width - 1)).astype(np.int64), 0, width - 1)


def default_fill(mesh: trimesh.Trimesh) -> np.ndarray:
    """Median colour of the lowest vertices (y is up), read from the texture."""
    image = texture_rgba(mesh)
    uv = np.asarray(mesh.visual.uv, dtype=np.float64)
    y = np.asarray(mesh.vertices)[:, 1]
    low = y <= np.percentile(y, LOW_FRACTION * 100)
    h, w = image.shape[:2]
    return np.median(image[uv_rows(uv[low], h), uv_cols(uv[low], w), :3], axis=0)


def _strip_height(height: int) -> int:
    return int(max(16, height // 32))


# --- back to a trimesh ----------------------------------------------------------------------


@dataclass
class Patched:
    mesh: trimesh.Trimesh
    untextured_area_pct: float
    textured: bool  # False: plain geometry, so the caller must re-bake if the source had a texture


def from_solid(old: trimesh.Trimesh, solid: Solid, result: mf.Manifold, fill=None) -> Patched:
    """Turn an op's result back into a trimesh, keeping the old texture and patching new faces."""
    if result.is_empty() or result.num_tri() == 0:
        raise OpError("the operation left nothing of the model.")
    out = result.to_mesh()
    props = np.asarray(out.vert_properties, dtype=np.float64)
    tris = np.asarray(out.tri_verts, dtype=np.int64).reshape(-1, 3)
    positions = props[:, :3]
    run_index = np.asarray(out.run_index, dtype=np.int64)
    run_ids = np.asarray(out.run_original_id, dtype=np.int64)
    run_of_tri = np.searchsorted(run_index, np.arange(len(tris)) * 3, side="right") - 1
    run_of_tri = np.clip(run_of_tri, 0, len(run_ids) - 1)
    new_face = run_ids[run_of_tri] != solid.original_id

    probe = trimesh.Trimesh(positions, tris, process=False)
    areas = probe.area_faces
    total = float(areas.sum())
    pct = 100.0 * float(areas[new_face].sum()) / total if total > 0 else 0.0

    if not solid.textured or props.shape[1] < 5:
        plain = trimesh.Trimesh(positions, tris, process=True)
        return Patched(mesh=plain, untextured_area_pct=pct, textured=False)

    image = texture_rgba(old)
    h, w = image.shape[:2]
    strip = _strip_height(h)
    colour = default_fill(old) if fill is None else np.asarray(fill, dtype=np.float64)
    strip_px = np.empty((strip, w, 4), dtype=np.uint8)
    strip_px[:, :, :3] = np.clip(np.rint(colour), 0, 255).astype(np.uint8)
    strip_px[:, :, 3] = 255
    # Padding rows repeat the image's bottom row, so sampling at old v = 0 (or filtering across
    # that edge) still gets the image's colour, as clamp-to-edge did before.
    pad_px = np.repeat(image[-1:], PAD_ROWS, axis=0)
    picture = Image.fromarray(np.vstack([image, pad_px, strip_px]), "RGBA")
    total_h = h + PAD_ROWS + strip

    # Old UVs move into the top h rows; v = 0 is the bottom, so the pad and strip sit below them.
    uv = props[:, 3:5].copy()
    uv[:, 1] = (strip + PAD_ROWS + uv[:, 1] * h) / total_h
    strip_uv = np.array([0.5, (strip / 2.0) / total_h])

    corner_vid = tris.ravel()
    corner_uv = uv[corner_vid]
    corner_uv[np.repeat(new_face, 3)] = strip_uv
    key = np.hstack([corner_vid[:, None].astype(np.float64), np.rint(corner_uv * 1e7)])
    unique, inverse = np.unique(key, axis=0, return_inverse=True)
    out_vid = unique[:, 0].astype(np.int64)
    out_uv = unique[:, 1:] / 1e7
    mesh = trimesh.Trimesh(positions[out_vid], inverse.reshape(-1, 3), process=False)
    material = old.visual.material
    new_material = PBRMaterial(
        baseColorTexture=picture,
        baseColorFactor=getattr(material, "baseColorFactor", None),
        metallicFactor=getattr(material, "metallicFactor", None),
        roughnessFactor=getattr(material, "roughnessFactor", None),
        doubleSided=getattr(material, "doubleSided", True),
    )
    mesh.visual = TextureVisuals(uv=out_uv, material=new_material)
    return Patched(mesh=mesh, untextured_area_pct=pct, textured=True)


# --- describe ---------------------------------------------------------------------------------


def watertight_report(mesh: trimesh.Trimesh) -> dict:
    """watertight (closed solid), open_edges and touching_edges, on merged geometry."""
    g = trimesh.Trimesh(np.asarray(mesh.vertices, dtype=np.float64),
                        np.asarray(mesh.faces, dtype=np.int64), process=True)
    _, counts = np.unique(g.edges_sorted, axis=0, return_counts=True)
    open_edges = int(np.sum(counts == 1))
    touching = int(np.sum(counts > 2))
    try:
        to_solid(g, keep_uv=False)
        closed = True
    except OpError:
        closed = False
    return {"watertight": closed and open_edges == 0, "open_edges": open_edges,
            "touching_edges": touching}
