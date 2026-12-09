"""Rebuild a closed, manifold surface from the raw dual-grid mesh.

The dual-grid extraction in mesh_extract.py emits quads whose corners meet only
at voxel corners, so the raw mesh is non-manifold in hundreds of thousands of
places and carries thin shards. Decimating that mesh keeps the damage, and hole
filling adds incoherent caps. solidify_mesh instead voxelizes the surface,
flood-fills the exterior, and re-extracts the enclosed volume with marching
cubes. The output is closed and manifold by construction, which slicers need.

Thin features thinner than one voxel are lost by design. At the default grid
that is 1/512 of the object's largest extent.

The raw surface is full of small gaps. Gaps narrower than about twice the seal
radius are closed before the flood; if any wider gap reaches the interior, the
flood fills it and the result is a thin, perforated skin instead of a solid,
even though that skin is still closed. The seal radius is therefore chosen by
probing the enclosed volume on a coarse grid, not by checking watertightness.
"""

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.csgraph as csgraph
import trimesh
from scipy import ndimage
from skimage import measure

_PAD_VOXELS = 4
# Peak memory of the rebuild is about 3 GB at 768 and grows with the cube of the grid.
MAX_SOLID_GRID = 768


def resolve_solid_grid(requested, resolution):
    """Map the --solid-grid option to a grid size, or None to disable the rebuild.

    None means automatic: match the decoder resolution, capped at MAX_SOLID_GRID.
    Zero disables the rebuild.
    """
    if requested is None:
        return min(int(resolution), MAX_SOLID_GRID)
    return int(requested) or None


_POINTS_PER_CHUNK = 2_000_000


# Seal radii considered, as multiples of the grid's default radius.
_SEAL_STEPS = (1.0, 1.5, 2.0, 2.5, 3.0)
# Grid used to probe the seal radii. Coarse is enough: it only has to tell a
# filled interior from a hollow skin, whose volumes differ several times over.
_PROBE_GRID = 256
# A radius is accepted when its solid reaches _ENCLOSED_SHARE of the widest
# radius's solid and the next radius adds less than _NEXT_GROWTH on top. A
# hollow skin is a small share (about 10% on a test head), and wider radii past
# the enclosing one only fill small concavities, a few percent per step on the
# test figures. The growth check also catches a partly hollow model.
_ENCLOSED_SHARE = 0.6
_NEXT_GROWTH = 0.10
# At the full grid, a solid under this share of the probed volume means the
# interior leaked at that resolution, so the next radius is tried.
_FULL_GRID_SHARE = 0.5


@dataclass
class SolidGrid:
    """A closed solid on a voxel grid: the boolean volume, its origin, voxel pitch and seal radius."""

    solid: np.ndarray
    origin: np.ndarray
    pitch: float
    seal: int


def solidify_grid(
    vertices,
    faces,
    grid_res=512,
    *,
    seal_voxels=None,
    min_component_fraction=0.001,
    log=print,
):
    """Voxelize the raw surface and return its enclosed solid (see solidify_mesh)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        raise ValueError("solidify_mesh needs at least one triangle")

    vertices, faces = _cap_open_boundaries(vertices, faces, log)
    if seal_voxels is None:
        candidates, probe_volume = _probe_seal(vertices, faces, grid_res, log)
    else:
        candidates, probe_volume = [int(seal_voxels)], None

    grid = _SurfaceGrid(vertices, faces, grid_res, max(candidates))
    for attempt, seal in enumerate(candidates):
        solid = _close_and_fill(grid.surface, seal, min_component_fraction, log)
        volume = float(solid.sum()) * grid.pitch ** 3
        last = attempt == len(candidates) - 1
        if probe_volume is None or volume >= _FULL_GRID_SHARE * probe_volume or last:
            break
        log(
            f"  Seal {seal} voxels left a hollow skin at {grid_res}^3 "
            f"({volume / probe_volume:.0%} of the probed volume); widening"
        )
        del solid
    del grid.surface
    return SolidGrid(solid=solid, origin=grid.origin, pitch=grid.pitch, seal=seal)


def blur_solid(solid, sigma):
    """The solid as a float32 field, Gaussian-blurred by sigma voxels when sigma > 0."""
    field = solid.astype(np.float32)
    if sigma > 0:
        field = ndimage.gaussian_filter(field, sigma)
    return field


def surface_from_field(field, origin, pitch, taubin_iterations):
    """Marching cubes at level 0.5, outward orientation, then Taubin smoothing."""
    mc_vertices, mc_faces, _, _ = measure.marching_cubes(
        field, level=0.5, spacing=(pitch, pitch, pitch), allow_degenerate=False,
    )
    mc_vertices = mc_vertices + origin

    mesh = trimesh.Trimesh(vertices=mc_vertices, faces=mc_faces, process=True)
    if mesh.volume < 0:
        mesh.invert()
    if taubin_iterations > 0:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=taubin_iterations)
    return mesh


def solidify_mesh(
    vertices,
    faces,
    grid_res=512,
    *,
    seal_voxels=None,
    min_component_fraction=0.001,
    smooth_sigma=1.2,
    taubin_iterations=10,
    log=print,
):
    """Return a watertight, manifold (vertices, faces) approximation of the input.

    Args:
        vertices: [V, 3] float array of the raw mesh.
        faces: [F, 3] int array of the raw mesh. Need not be manifold.
        grid_res: voxels across the object's largest extent.
        seal_voxels: gaps in the raw surface narrower than about twice this many
            voxels are closed before the interior is decided. None picks the
            smallest radius from _SEAL_STEPS that encloses the interior (see the
            module docstring). An int uses that radius only.
        min_component_fraction: solid bodies smaller than this share of the total
            volume are dropped as floating debris.
        smooth_sigma: Gaussian blur (voxels) applied before marching cubes to
            reduce staircasing. Zero disables it.
        taubin_iterations: Taubin smoothing passes on the extracted surface.
        log: callable for progress lines.
    """
    grid = solidify_grid(
        vertices, faces, grid_res,
        seal_voxels=seal_voxels, min_component_fraction=min_component_fraction, log=log,
    )
    mesh = surface_from_field(
        blur_solid(grid.solid, smooth_sigma), grid.origin, grid.pitch, taubin_iterations,
    )
    log(
        f"  Solidified at {grid_res}^3 with seal {grid.seal}: {len(mesh.vertices):,}V {len(mesh.faces):,}F "
        f"watertight={mesh.is_watertight} winding={mesh.is_winding_consistent}"
    )
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)


class _SurfaceGrid:
    """The raw surface voxelized on a padded grid of grid_res across its largest extent.

    fast_faces: optional boolean mask over faces. Those faces are marked by their
    vertices only, which is much faster and is valid when every edge is well under
    one voxel. The other faces are sampled as usual.
    """

    def __init__(self, vertices, faces, grid_res, max_seal, fast_faces=None):
        lo = vertices.min(axis=0)
        hi = vertices.max(axis=0)
        self.pitch = float((hi - lo).max()) / grid_res
        # The padding must exceed the widest seal radius, or the sealed barrier
        # reaches the grid edge and the flood seed lands inside it.
        pad = _PAD_VOXELS + max(int(max_seal), 0)
        self.origin = lo - pad * self.pitch
        dims = np.floor((hi - self.origin) / self.pitch).astype(np.int64) + pad + 2
        self.surface = np.zeros(dims, dtype=bool)
        if fast_faces is None:
            _voxelize_surface(vertices, faces, self.origin, self.pitch, self.surface)
            return
        fast_faces = np.asarray(fast_faces, dtype=bool)
        _voxelize_surface(vertices, faces[~fast_faces], self.origin, self.pitch, self.surface)
        fast_vertices = np.unique(faces[fast_faces].ravel())
        voxels = np.floor((vertices[fast_vertices] - self.origin) / self.pitch).astype(np.int64)
        voxels = np.clip(voxels, 0, np.array(dims) - 1)
        self.surface[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = True


def _probe_seal(vertices, faces, grid_res, log):
    """Return the seal radii to try at grid_res, best first, and the probed volume.

    Each radius in _SEAL_STEPS is applied on a coarse grid, and the first one
    that encloses the interior (see _ENCLOSED_SHARE) is chosen. The wider radii
    follow it as fallbacks for the full-grid check.
    """
    base = max(3, round(grid_res * 12 / 512))
    full = sorted({max(1, round(base * step)) for step in _SEAL_STEPS})
    probe_res = min(int(grid_res), _PROBE_GRID)
    scale = probe_res / grid_res
    started = time.perf_counter()
    # Faces whose longest edge is under half a probe voxel are marked by their
    # vertices. Capped boundary faces have long edges and keep full sampling.
    probe_pitch = float((vertices.max(axis=0) - vertices.min(axis=0)).max()) / probe_res
    tri = vertices[faces]
    fast = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2).max(axis=1) < 0.5 * probe_pitch
    probe = _SurfaceGrid(vertices, faces, probe_res, max(1, round(max(full) * scale)), fast_faces=fast)
    log(f"  Probe voxelized in {time.perf_counter() - started:.1f}s "
        f"({int(fast.sum()):,} of {len(faces):,} faces by vertex)")
    volumes = []
    for seal in full:
        solid = _close_and_fill(probe.surface, max(1, round(seal * scale)), 0.0, None)
        volumes.append(float(solid.sum()) * probe.pitch ** 3)
        del solid
    widest = max(volumes) or 1.0
    last = len(volumes) - 1
    chosen = next(
        i for i, v in enumerate(volumes)
        if v >= _ENCLOSED_SHARE * widest
        and (i == last or volumes[i + 1] < (1 + _NEXT_GROWTH) * v)
    )
    shares = ", ".join(f"{seal}: {v / widest:.0%}" for seal, v in zip(full, volumes))
    log(f"  Seal probe at {probe_res}^3 (radius at {grid_res}: share of enclosed volume) {shares}")
    log(f"  Using seal {full[chosen]} voxels")
    return full[chosen:], volumes[chosen]


def _close_and_fill(surface, seal, min_component_fraction, log):
    """Close gaps narrower than about 2*seal, flood the exterior, and return the solid."""
    # Morphological closing: dilate the shell so gaps narrower than the seal
    # become sealed, flood the exterior, then erode back to the true boundary.
    # 6-connected labelling pairs with the 26-connected shell from sampling.
    barrier = surface
    if seal > 0:
        barrier = ndimage.binary_dilation(surface, iterations=seal)
    background_labels, _ = ndimage.label(~barrier)
    del barrier
    exterior = background_labels == background_labels[0, 0, 0]
    del background_labels
    solid = ~exterior
    del exterior
    if seal > 0:
        solid = ndimage.binary_erosion(solid, iterations=seal, border_value=1)
    if min_component_fraction > 0:
        solid = _drop_small_bodies(solid, min_component_fraction, log)
    return solid


def _cap_open_boundaries(vertices, faces, log):
    """Close every open boundary loop with a fan from the loop's centroid.

    Caps are used only to decide inside from outside, so their exact shape does
    not matter. They stop the exterior flood from entering through openings that
    are far wider than the seal radius.
    """
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = unique[counts == 1]
    if len(boundary) == 0:
        return vertices, faces

    loop_vertices = np.unique(boundary)
    local = np.searchsorted(loop_vertices, boundary)
    graph = sparse.coo_matrix(
        (np.ones(len(local)), (local[:, 0], local[:, 1])),
        shape=(len(loop_vertices), len(loop_vertices)),
    )
    loop_count, loop_label = csgraph.connected_components(graph, directed=False)

    centroids = np.zeros((loop_count, 3))
    np.add.at(centroids, loop_label, vertices[loop_vertices])
    centroids /= np.bincount(loop_label, minlength=loop_count)[:, None]
    cap_index = len(vertices) + np.arange(loop_count)

    edge_loop = loop_label[local[:, 0]]
    cap_faces = np.column_stack([boundary[:, 0], boundary[:, 1], cap_index[edge_loop]])
    log(f"  Capped {loop_count} open boundary loops ({len(boundary):,} boundary edges)")
    return np.vstack([vertices, centroids]), np.vstack([faces, cap_faces])


def _voxelize_surface(vertices, faces, origin, pitch, surface):
    """Mark every voxel touched by a densely sampled point on the triangles.

    Each triangle is sampled on a barycentric grid whose spacing is at most half
    a voxel, so the marked voxels form a closed shell. Triangles are processed in
    chunks to bound memory, since a decimated mesh can have very large triangles.
    """
    tri = vertices[faces]
    edge_lengths = np.linalg.norm(tri[:, [1, 2, 0]] - tri, axis=2) / pitch
    samples = np.maximum(np.ceil(edge_lengths.max(axis=1) * 2).astype(np.int64), 1)
    upper = np.array(surface.shape) - 1

    for k in np.unique(samples):
        selected = tri[samples == k]
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        inside = (i + j) <= k
        w1 = i[inside] / k
        w2 = j[inside] / k
        w0 = 1.0 - w1 - w2
        per_triangle = int(inside.sum())
        step = max(1, _POINTS_PER_CHUNK // per_triangle)
        for start in range(0, len(selected), step):
            chunk = selected[start:start + step]
            points = (
                chunk[:, 0, None, :] * w0[None, :, None]
                + chunk[:, 1, None, :] * w1[None, :, None]
                + chunk[:, 2, None, :] * w2[None, :, None]
            ).reshape(-1, 3)
            voxels = np.clip(np.floor((points - origin) / pitch).astype(np.int64), 0, upper)
            surface[voxels[:, 0], voxels[:, 1], voxels[:, 2]] = True


def _drop_small_bodies(solid, min_fraction, log):
    labels, count = ndimage.label(solid)
    if count <= 1:
        return solid
    sizes = np.bincount(labels.ravel())[1:]
    total = sizes.sum()
    keep = np.zeros(count + 1, dtype=bool)
    keep[1:] = sizes >= min_fraction * total
    dropped = int(count - keep.sum())
    if dropped:
        log(f"  Dropped {dropped} floating bodies smaller than {min_fraction:.2%} of volume")
    return keep[labels]
