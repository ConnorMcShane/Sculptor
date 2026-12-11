"""Texture transfer: re-unwrap a changed mesh and bake its colour from the original.

This is the method approved in docs/plans/03-local-image-and-llm-edit.md (Design decisions):
decimate or edit, xatlas re-unwrap, rasterise the atlas on the GPU so every covered texel
knows its 3D position, then take the colour from the closest point on the original surface.
Points that are not on the original surface (new plinths, caps) get a fill colour.

Since plan 04 this is only the fallback for models that cannot be made a closed solid with their
UVs; topology ops normally keep and patch the texture (solid.py). UVs follow trimesh's
convention: v = 0 is the bottom row of the image.
"""
from __future__ import annotations

import threading

import moderngl
import numpy as np
import trimesh
import xatlas
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from trimesh.proximity import closest_point
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

from .core import has_texture
from .solid import uv_cols, uv_rows

BAKE_SIZE = 1024
TOLERANCE = 0.005  # fraction of the original bounding-box diagonal
LOW_FRACTION = 0.05  # the fill colour is the median of this lowest slice

_lock = threading.Lock()
_ctx: moderngl.Context | None = None

_RASTER_VS = """#version 330
in vec3 in_pos; in vec2 in_uv; out vec3 v_pos;
void main(){ v_pos = in_pos; gl_Position = vec4(in_uv * 2.0 - 1.0, 0.0, 1.0); }"""
_RASTER_FS = """#version 330
in vec3 v_pos; out vec4 f; void main(){ f = vec4(v_pos, 1.0); }"""


def _gpu() -> moderngl.Context:
    global _ctx
    if _ctx is None:
        _ctx = moderngl.create_standalone_context()
    return _ctx


def image_array(mesh: trimesh.Trimesh) -> np.ndarray:
    return np.asarray(mesh.visual.material.baseColorTexture.convert("RGBA"))


def default_fill(source: trimesh.Trimesh, uv: np.ndarray, image: np.ndarray) -> np.ndarray:
    """Median colour of the lowest vertices (Y is up), sampled from the original texture."""
    y = source.vertices[:, 1]
    low = y <= np.percentile(y, LOW_FRACTION * 100)
    h, w = image.shape[:2]
    return np.median(image[uv_rows(uv[low], h), uv_cols(uv[low], w), :3], axis=0)


def _rasterise(pos: np.ndarray, uvs: np.ndarray, faces: np.ndarray, size: int):
    """Return (covered mask, 3D position per texel) for the atlas, row 0 = v of 0."""
    with _lock:
        ctx = _gpu()
        prog = ctx.program(vertex_shader=_RASTER_VS, fragment_shader=_RASTER_FS)
        tri_pos = pos[faces].reshape(-1, 3).astype("f4")
        tri_uv = uvs[faces].reshape(-1, 2).astype("f4")
        vbo = ctx.buffer(np.hstack([tri_pos, tri_uv]).astype("f4").tobytes())
        vao = ctx.vertex_array(prog, [(vbo, "3f 2f", "in_pos", "in_uv")])
        tex = ctx.texture((size, size), 4, dtype="f4")
        fbo = ctx.framebuffer(color_attachments=[tex])
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        ctx.disable(moderngl.DEPTH_TEST)
        vao.render()
        raw = np.frombuffer(fbo.read(components=4, dtype="f4"), dtype="f4").reshape(size, size, 4)
        raw = raw.astype(np.float64)
        for obj in (vao, vbo, fbo, tex, prog):
            obj.release()
    return raw[:, :, 3] > 0.5, raw[:, :, :3]


NEAR_VERTICES = 16  # candidates are the triangles around each point's nearest vertices
PAIR_CHUNK = 20000  # points per vectorised batch


def closest_on(source: trimesh.Trimesh, pts: np.ndarray, k: int = NEAR_VERTICES):
    """Closest point on `source` for each point: (closest points, distances, triangle ids).

    Candidates are the triangles that touch the k nearest vertices of each point. This is exact
    whenever the true closest triangle touches one of those vertices, which holds for any point
    on or near a finely tessellated surface. trimesh's own closest_point is not used here: its
    candidate search grows with the distance to the nearest vertex, which is large for points
    inside coarse triangles and exceeds its memory limit on a 500k-face mesh.
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    out_closest = np.zeros((n, 3))
    out_dist = np.full(n, np.inf)
    out_tri = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return out_closest, out_dist, out_tri
    verts = np.asarray(source.vertices, dtype=np.float64)
    faces = np.asarray(source.faces, dtype=np.int64)
    tree = cKDTree(verts)
    kk = min(k, len(verts))
    flat = faces.ravel()
    order = np.argsort(flat, kind="stable")
    faces_by_vertex = (np.arange(len(flat)) // 3)[order]
    counts = np.bincount(flat, minlength=len(verts))
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris = verts[faces]
    for start in range(0, n, PAIR_CHUNK):
        q = pts[start:start + PAIR_CHUNK]
        _, idx = tree.query(q, k=kk)
        idx = np.asarray(idx, dtype=np.int64).reshape(len(q), kk)
        v = idx.ravel()
        lens = counts[v]
        total = int(lens.sum())
        pair_of_vertex = np.repeat(np.arange(len(v)), lens)
        within = np.arange(total) - np.repeat(np.cumsum(lens) - lens, lens)
        face_ids = faces_by_vertex[np.repeat(offsets[v], lens) + within]
        point_ids = pair_of_vertex // kk
        cp = trimesh.triangles.closest_point(tris[face_ids], q[point_ids])
        d = np.linalg.norm(cp - q[point_ids], axis=1)
        order2 = np.lexsort((d, point_ids))
        sorted_points = point_ids[order2]
        first = order2[np.concatenate([[True], sorted_points[1:] != sorted_points[:-1]])]
        hit = point_ids[first]
        out_closest[start + hit] = cp[first]
        out_dist[start + hit] = d[first]
        out_tri[start + hit] = face_ids[first]
        missing = np.setdiff1d(np.arange(len(q)), hit)
        if len(missing):
            # Rare: no candidate touches the nearest vertices. Ask trimesh for these few.
            c2, d2, t2 = closest_point(source, q[missing])
            out_closest[start + missing] = c2
            out_dist[start + missing] = d2
            out_tri[start + missing] = t2
    return out_closest, out_dist, out_tri


def _sample(source, source_uv, image, pts, tol, floor_y):
    """Colour of each point taken from the closest point on the source surface."""
    if len(pts) == 0:
        return np.zeros((0, 3)), np.zeros(0, dtype=bool)
    _, dist, tri = closest_on(source, pts)
    # A point below the source's lowest vertex is never on it; this stops plinth
    # points near the contact line from picking up the original's checker.
    on = (dist <= tol) & (pts[:, 1] >= floor_y - tol)
    ctri = source.triangles[tri]
    cuv = source_uv[source.faces[tri]]
    v0, v1 = ctri[:, 1] - ctri[:, 0], ctri[:, 2] - ctri[:, 0]
    n = np.cross(v0, v1)
    nn = np.einsum("ij,ij->i", n, n) + 1e-30
    w = pts - ctri[:, 0]
    sb = np.einsum("ij,ij->i", np.cross(w, v1), n) / nn
    sc = np.einsum("ij,ij->i", np.cross(v0, w), n) / nn
    b = np.clip(np.stack([1 - sb - sc, sb, sc], 1), 0, None)
    b /= b.sum(1, keepdims=True) + 1e-30
    uv_src = np.einsum("fi,fij->fj", b, cuv)
    h, w_px = image.shape[:2]
    return image[uv_rows(uv_src, h), uv_cols(uv_src, w_px), :3].astype(np.float64), on


def _unwrap(new: trimesh.Trimesh):
    """Re-unwrap the mesh: (atlas positions, atlas faces, UV per atlas vertex).

    Each connected shell goes into one xatlas atlas as its own mesh. Giving xatlas a
    multi-shell mesh as a single mesh segfaults (seen with a boolean cavity), so the shells
    are split first. They are packed together, so they still share one texture.
    """
    shells = new.split(only_watertight=False) or [new]
    atlas = xatlas.Atlas()
    for shell in shells:
        atlas.add_mesh(np.asarray(shell.vertices, dtype=np.float32),
                       np.asarray(shell.faces, dtype=np.uint32))
    atlas.generate()
    positions, faces, uvs = [], [], []
    offset = 0
    for index, shell in enumerate(shells):
        vmap, idx, shell_uvs = atlas.get_mesh(index)
        vmap = np.asarray(vmap, dtype=np.int64)
        positions.append(np.asarray(shell.vertices, dtype=np.float64)[vmap])
        faces.append(np.asarray(idx, dtype=np.int64).reshape(-1, 3) + offset)
        uvs.append(np.asarray(shell_uvs, dtype=np.float64))
        offset += len(vmap)
    return np.vstack(positions), np.vstack(faces), np.vstack(uvs)


def rebake(
    old: trimesh.Trimesh,
    new: trimesh.Trimesh,
    fill=None,
    size: int = BAKE_SIZE,
) -> tuple[trimesh.Trimesh, float]:
    """Give `new` (plain geometry) a re-unwrapped texture baked from `old`.

    Returns (textured mesh, untextured_area_pct). The percentage is the share of the new
    surface area that is not on the original, so it is coloured with the fill instead.
    """
    if not has_texture(old):
        raise ValueError("rebake needs a textured source mesh")
    source_uv = np.asarray(old.visual.uv, dtype=np.float64)
    image = image_array(old)
    diag = float(np.linalg.norm(old.bounds[1] - old.bounds[0]))
    tol = TOLERANCE * diag
    floor_y = float(old.bounds[0][1])
    fill_rgb = default_fill(old, source_uv, image) if fill is None else np.asarray(fill, float)

    pos, atlas_faces, uvs = _unwrap(new)

    covered, texel_pos = _rasterise(pos, uvs, atlas_faces, size)
    colours, on = _sample(old, source_uv, image, texel_pos[covered], tol, floor_y)
    colours[~on] = fill_rgb

    bake = np.zeros((size, size, 3), dtype=np.float64)
    bake[covered] = colours
    if covered.any() and not covered.all():
        _, (ii, jj) = ndimage.distance_transform_edt(~covered, return_indices=True)
        bake = bake[ii, jj]
    rgba = np.dstack([np.clip(np.rint(bake), 0, 255), np.full((size, size), 255.0)])
    # The raster's row r holds v = r / size (GL rows start at the bottom). In the image, v = 0
    # is the bottom row (trimesh and glTF), so flip before saving.
    picture = Image.fromarray(np.flipud(rgba).astype(np.uint8), "RGBA")

    out = trimesh.Trimesh(vertices=pos, faces=atlas_faces, process=False)
    out.visual = TextureVisuals(
        uv=uvs, material=PBRMaterial(baseColorTexture=picture, doubleSided=True)
    )

    _, vertex_dist, _ = closest_on(old, pos)
    off_vertex = (vertex_dist > tol) | (pos[:, 1] < floor_y - tol)
    off_face = off_vertex[atlas_faces].all(axis=1)
    areas = out.area_faces
    total = float(areas.sum())
    pct = 100.0 * float(areas[off_face].sum()) / total if total > 0 else 0.0
    return out, pct
