"""Tests for backend/meshops. Synthetic meshes only (box, icosphere, cylinder, a UV sphere
built here with a generated checker texture). See docs/plans/03-local-image-and-llm-edit.md, Step 4.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy import ndimage
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from meshops import OpError, apply, contact_sheet, render, unproject  # noqa: E402
from meshops.render import VIEW_NAMES  # noqa: E402

CELLS_AROUND, CELLS_DOWN = 8, 4
TEX_W, TEX_H = 512, 256


# --- fixtures ---------------------------------------------------------------

def checker_palette() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(40, 250, size=(CELLS_AROUND * CELLS_DOWN, 3)).astype(np.uint8)


def checker_image() -> Image.Image:
    palette = checker_palette()
    xs = np.arange(TEX_W)
    ys = np.arange(TEX_H)
    cu = np.minimum(xs * CELLS_AROUND // TEX_W, CELLS_AROUND - 1)
    cv = np.minimum(ys * CELLS_DOWN // TEX_H, CELLS_DOWN - 1)
    index = cv[:, None] * CELLS_AROUND + cu[None, :]
    rgb = palette[index]
    rgba = np.dstack([rgb, np.full((TEX_H, TEX_W), 255, np.uint8)])
    return Image.fromarray(rgba, "RGBA")


def textured_sphere(radius: float = 0.5, lon: int = 64, lat: int = 32) -> trimesh.Trimesh:
    """UV sphere (Y up) with a seam, a checker of 8 x 4 cells, and per-vertex UVs."""
    i = np.arange(lon + 1)
    j = np.arange(lat + 1)
    theta = 2 * np.pi * i / lon
    phi = np.pi * j / lat
    th, ph = np.meshgrid(theta, phi)  # shape (lat+1, lon+1)
    x = radius * np.sin(ph) * np.cos(th)
    y = radius * np.cos(ph)
    z = radius * np.sin(ph) * np.sin(th)
    verts = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    u = (np.arange(lon + 1) / lon)[None, :].repeat(lat + 1, axis=0)
    v = (np.arange(lat + 1) / lat)[:, None].repeat(lon + 1, axis=1)
    uv = np.stack([u, v], axis=-1).reshape(-1, 2)
    faces = []
    for a in range(lat):
        for b in range(lon):
            p00 = a * (lon + 1) + b
            p01 = p00 + 1
            p10 = p00 + (lon + 1)
            p11 = p10 + 1
            faces.append([p00, p10, p11])
            faces.append([p00, p11, p01])
    faces = np.asarray(faces, dtype=np.int64)
    # Make the winding point outward.
    tri = verts[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centre = tri.mean(axis=1)
    if np.sum(np.einsum("ij,ij->i", normal, centre)) < 0:
        faces = faces[:, [0, 2, 1]]
    material = PBRMaterial(baseColorTexture=checker_image(), doubleSided=True)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False,
                           visual=TextureVisuals(uv=uv, material=material))


def plain(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=True)


def blur_metric(before: np.ndarray, after: np.ndarray, sigma: float = 2.0,
                threshold: float = 30.0) -> float:
    """Share of model pixels that match after a Gaussian blur on both renders (the approved bar)."""
    mask = before.sum(axis=2) < 3 * 245
    b = np.stack([ndimage.gaussian_filter(before[..., c].astype(float), sigma) for c in range(3)], -1)
    a = np.stack([ndimage.gaussian_filter(after[..., c].astype(float), sigma) for c in range(3)], -1)
    dist = np.linalg.norm(b - a, axis=2)
    return float((dist[mask] < threshold).mean())


def unlit_front(mesh: trimesh.Trimesh, size: int = 384) -> np.ndarray:
    return render(mesh, ["front"], size=size, shading="unlit")[0].rgb


def sample_texture(mesh: trimesh.Trimesh, uv_points: np.ndarray) -> np.ndarray:
    """Nearest texel at each UV, in trimesh's convention (v = 0 is the bottom row)."""
    image = np.asarray(mesh.visual.material.baseColorTexture.convert("RGBA"))
    h, w = image.shape[:2]
    px = np.clip(np.floor(uv_points[:, 0] * w).astype(int), 0, w - 1)
    py = np.clip(np.floor((1.0 - uv_points[:, 1]) * h).astype(int), 0, h - 1)
    return image[py, px, :3]


# --- describe and transforms ------------------------------------------------

def test_describe_is_read_only_and_reports_size():
    box = trimesh.creation.box(extents=(0.1, 0.2, 0.3))
    before = box.vertices.copy()
    result = apply("describe", box)
    assert result.changed is False
    assert np.array_equal(box.vertices, before)
    assert result.data["size_mm"]["y"] == pytest.approx(200.0, abs=1e-6)
    assert result.data["watertight"] is True
    assert result.data["faces"] == 12


def test_set_size_mm_hits_size_keeps_ratios_and_uvs():
    sphere = textured_sphere(radius=0.3)
    uv_before = np.asarray(sphere.visual.uv).copy()
    ext_before = sphere.extents.copy()
    result = apply("set_size_mm", sphere, axis="z", size_mm=80)
    assert result.texture == "kept"
    assert result.mesh.extents[2] * 1000 == pytest.approx(80, abs=0.01)
    assert np.allclose(result.mesh.extents / result.mesh.extents[2],
                       ext_before / ext_before[2], atol=1e-6)
    assert np.array_equal(np.asarray(result.mesh.visual.uv), uv_before)


def test_set_size_longest_and_non_uniform():
    box = trimesh.creation.box(extents=(0.1, 0.2, 0.4))
    result = apply("set_size_mm", box, axis="longest", size_mm=100)
    assert result.mesh.extents[2] * 1000 == pytest.approx(100, abs=0.01)
    flat = apply("set_size_mm", box, axis="y", size_mm=50, uniform=False)
    assert flat.mesh.extents[1] * 1000 == pytest.approx(50, abs=0.01)
    assert flat.mesh.extents[0] * 1000 == pytest.approx(100, abs=0.01)


def test_rotate_swaps_extents_about_centre():
    box = trimesh.creation.box(extents=(0.1, 0.2, 0.3))
    centre = box.bounds.mean(axis=0)
    result = apply("rotate", box, axis="y", degrees=90)
    assert result.mesh.extents[0] == pytest.approx(0.3, abs=1e-9)
    assert result.mesh.extents[2] == pytest.approx(0.1, abs=1e-9)
    assert np.allclose(result.mesh.bounds.mean(axis=0), centre, atol=1e-9)


def test_drop_to_floor_puts_lowest_point_at_zero_and_centres():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    sphere.apply_translation([1.0, 2.0, -3.0])
    result = apply("drop_to_floor", sphere)
    assert result.mesh.bounds[0][1] == pytest.approx(0.0, abs=1e-9)
    assert result.mesh.bounds.mean(axis=0)[0] == pytest.approx(0.0, abs=1e-9)
    assert result.mesh.bounds.mean(axis=0)[2] == pytest.approx(0.0, abs=1e-9)


# --- base, flatten, mirror, booleans, simplify, repair ----------------------

def test_flatten_base_watertight_and_flat_bottom():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.02)  # 40 mm model
    result = apply("flatten_base", sphere, cut_mm=3)
    cut_y = sphere.bounds[0][1] + 0.003
    assert result.mesh.is_watertight
    assert result.mesh.bounds[0][1] == pytest.approx(cut_y, abs=1e-6)
    cross = sphere.section(plane_origin=[0, cut_y, 0], plane_normal=[0, 1, 0]).to_planar()[0].area
    slab = result.mesh.section(plane_origin=[0, result.mesh.bounds[0][1] + 0.0005, 0],
                               plane_normal=[0, 1, 0]).to_planar()[0].area
    assert slab >= 0.9 * cross


def test_add_base_round_grows_height_by_height_and_volume():
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    box.apply_translation([0, 0.05, 0])
    result = apply("add_base", box, shape="round", height_mm=4, margin_mm=2)
    grown = (result.mesh.extents[1] - box.extents[1]) * 1000
    assert grown == pytest.approx(4.0, abs=0.05)
    assert result.mesh.is_watertight
    assert result.mesh.volume > box.volume


def test_mirror_gives_symmetric_result():
    main = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    bump = trimesh.creation.icosphere(subdivisions=2, radius=0.03)
    bump.apply_translation([0.06, 0.0, 0.0])
    lumpy = trimesh.util.concatenate([main, bump])
    result = apply("mirror", lumpy, axis="x", keep="positive")
    assert result.mesh.extents[0] > 0.1
    assert apply("describe", result.mesh).data["symmetry"]["x"] >= 0.99


def test_smooth_region_reduces_noise_inside_and_leaves_outside_alone():
    rng = np.random.default_rng(3)
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.05)
    noisy = sphere.copy()
    noisy.vertices = noisy.vertices * (1 + rng.normal(0, 0.01, size=(len(noisy.vertices), 1)))
    # Box over the +x half. Its falloff is 5% of the extent, so vertices with x below 0.45 of
    # the extent get weight 0 (must not move), and x >= 0.5 is fully inside.
    region = {"kind": "box", "min": [0.5, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}
    result = apply("smooth_region", noisy, region=region, strength=1.0, iterations=20)
    lo, hi = noisy.bounds
    ext = hi[0] - lo[0]
    w = noisy.vertices[:, 0] >= lo[0] + 0.5 * ext
    outside_mask = noisy.vertices[:, 0] < lo[0] + 0.44 * ext
    # Noise inside: deviation of radius from the nominal 0.05.
    def noise(mesh, mask):
        return np.std(np.linalg.norm(mesh.vertices[mask], axis=1) - 0.05)
    before = noise(noisy, w)
    after = noise(result.mesh, w)
    assert after <= 0.5 * before
    moved = np.linalg.norm(result.mesh.vertices[outside_mask] - noisy.vertices[outside_mask], axis=1).max()
    assert moved <= 1e-6


def test_scale_region_only_moves_inside():
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    region = {"kind": "pick", "centre": [0.5, 1.0, 0.5], "radius": 0.2}
    result = apply("scale_region", sphere, region=region, factor=1.5)
    moved = np.linalg.norm(result.mesh.vertices - sphere.vertices, axis=1)
    assert moved.max() > 0
    assert result.texture == "none"


def test_boolean_subtract_sphere_volume_drops_by_sphere_volume():
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    box.apply_translation([0, 0.05, 0])
    result = apply("boolean_primitive", box, op="subtract", shape="sphere",
                   centre=[0.5, 0.5, 0.5], size_mm=40)
    expected = 4 / 3 * np.pi * 0.02 ** 3
    lost = box.volume - result.mesh.volume
    assert lost == pytest.approx(expected, rel=0.05)


def test_simplify_reaches_target():
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=0.05)
    result = apply("simplify", sphere, target_faces=1000)
    assert len(result.mesh.faces) <= 1000


def test_repair_fills_a_hole():
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    faces = np.asarray(box.faces)[2:]
    holed = trimesh.Trimesh(vertices=box.vertices, faces=faces, process=False)
    assert not holed.is_watertight
    result = apply("repair", holed)
    assert result.mesh.is_watertight


def test_cylinder_flatten_and_describe_work():
    cyl = trimesh.creation.cylinder(radius=0.02, height=0.05, sections=32)
    cyl.apply_translation([0, 0.025, 0])
    result = apply("flatten_base", cyl, cut_mm=2)
    assert result.mesh.is_watertight


# --- validation -------------------------------------------------------------

@pytest.mark.parametrize(
    "name, params, mentions",
    [
        ("set_size_mm", {"axis": "w", "size_mm": 80}, "axis"),
        ("set_size_mm", {"axis": "y", "size_mm": -5}, "size_mm"),
        ("rotate", {"axis": "y", "degrees": 720}, "degrees"),
        ("flatten_base", {"cut_mm": 0}, "cut_mm"),
        ("add_base", {"shape": "hexagon", "height_mm": 4}, "shape"),
        ("add_base", {"shape": "round", "height_mm": 4, "colour": "grey"}, "colour"),
        ("mirror", {"axis": "x", "keep": "middle"}, "keep"),
        ("simplify", {"target_faces": 10}, "target_faces"),
        ("smooth_region", {"region": {"kind": "box", "min": [0, 0, 0], "max": [2, 1, 1]}}, "region"),
    ],
)
def test_bad_parameters_raise_named_errors(name, params, mentions):
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    with pytest.raises(OpError) as info:
        apply(name, box, **params)
    assert mentions in str(info.value)


def test_unknown_operation_raises():
    with pytest.raises(OpError):
        apply("melt", trimesh.creation.box())


# --- texture tests ----------------------------------------------------------

def test_simplify_keeps_texture_and_passes_blur_bar():
    sphere = textured_sphere()
    before = unlit_front(sphere)
    result = apply("simplify", sphere, target_faces=2000)
    assert result.texture == "patched"
    assert len(result.mesh.faces) <= 2000
    assert result.untextured_area_pct < 1.0
    after = unlit_front(result.mesh)
    assert blur_metric(before, after) >= 0.95


def test_seam_corners_sample_the_cell_they_sit_on():
    """Each output corner's colour must come from within one checker cell of where that corner
    really is on the original surface (its closest point and UV there). Faces are large at 2000
    faces, so the corners of one face may legitimately sit several cells apart; what must hold
    is that every corner is right."""
    from meshops.texture import closest_on

    sphere = textured_sphere()
    result = apply("simplify", sphere, target_faces=2000)
    mesh = result.mesh
    palette = checker_palette()
    lookup = {tuple(c): i for i, c in enumerate(palette.tolist())}
    verts = np.asarray(mesh.vertices)
    uv = np.asarray(mesh.visual.uv)
    # Expected cell from the closest point on the original surface.
    src_uv = np.asarray(sphere.visual.uv)
    closest, _, tri = closest_on(sphere, verts)
    tri_pts = sphere.triangles[tri]
    v0, v1 = tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]
    n = np.cross(v0, v1)
    nn = np.einsum("ij,ij->i", n, n) + 1e-30
    w = closest - tri_pts[:, 0]
    sb = np.einsum("ij,ij->i", np.cross(w, v1), n) / nn
    sc = np.einsum("ij,ij->i", np.cross(v0, w), n) / nn
    b = np.clip(np.stack([1 - sb - sc, sb, sc], 1), 0, None)
    b /= b.sum(1, keepdims=True) + 1e-30
    expect_uv = np.einsum("fi,fij->fj", b, src_uv[sphere.faces[tri]])
    exp_u = np.minimum((expect_uv[:, 0] * CELLS_AROUND).astype(int), CELLS_AROUND - 1)
    # Checker rows count from the top of the image; v = 0 is the bottom row.
    exp_v = np.minimum(((1.0 - expect_uv[:, 1]) * CELLS_DOWN).astype(int), CELLS_DOWN - 1)
    # Colour actually stored at each output vertex's UV.
    colours = sample_texture(mesh, uv)
    got = np.array([lookup.get(tuple(c), -1) for c in colours.tolist()])
    assert np.all(got >= 0), "a vertex colour is not a checker colour"
    got_u, got_v = got % CELLS_AROUND, got // CELLS_AROUND
    du = np.abs(got_u - exp_u)
    du = np.minimum(du, CELLS_AROUND - du)
    dv = np.abs(got_v - exp_v)
    # The poles are excluded: every seam column meets there, so no single UV is correct.
    radius = 0.5
    off_pole = np.abs(verts[:, 1]) < 0.999 * radius
    # Counted by position: a pole is one point even when its UV copies are separate vertices.
    positions = np.unique(np.round(verts, 9), axis=0)
    assert (np.abs(positions[:, 1]) < 0.999 * radius).sum() > 0.99 * len(positions)
    assert int(max(du[off_pole].max(), dv[off_pole].max())) <= 1


def test_add_base_fill_colour_is_exact_on_new_surface():
    sphere = textured_sphere()
    result = apply("add_base", sphere, shape="round", height_mm=4, margin_mm=2, colour="#808080")
    assert result.texture == "patched"
    mesh = result.mesh
    floor = sphere.bounds[0][1]
    uv = np.asarray(mesh.visual.uv)
    centroid_uv = uv[mesh.faces].mean(axis=1)
    centroids = mesh.triangles_center
    below = centroids[:, 1] < floor - 0.0005
    assert below.sum() > 0
    colours = sample_texture(mesh, centroid_uv[below])
    assert np.all(np.abs(colours.astype(int) - 128) <= 2)


def test_mirror_left_shows_right_half_mirrored():
    sphere = textured_sphere()
    result = apply("mirror", sphere, axis="x", keep="positive")
    original = unlit_front(sphere, 384)
    mirrored = unlit_front(result.mesh, 384)
    w = original.shape[1]
    # Image right is -X. The generated half (x < 0) is the right half of the image, and it
    # should match the horizontally flipped left half of the original (x > 0).
    generated = mirrored[:, w // 2:]
    source = np.fliplr(original[:, : w // 2])
    assert blur_metric(np.ascontiguousarray(source), np.ascontiguousarray(generated)) >= 0.90


# --- render tests -----------------------------------------------------------

def test_render_cube_depth_inside_projected_square():
    cube = trimesh.creation.box(extents=(1, 1, 1))
    view = render(cube, ["front"], size=256)[0]
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)])
    px = view.project(corners)
    lo = px.min(axis=0)
    hi = px.max(axis=0)
    mask = np.isfinite(view.depth)
    ys, xs = np.nonzero(mask)
    assert xs.min() >= lo[0] - 2 and xs.max() <= hi[0] + 2
    assert ys.min() >= lo[1] - 2 and ys.max() <= hi[1] + 2
    assert mask.sum() > 0.5 * (hi[0] - lo[0]) * (hi[1] - lo[1])


def test_unproject_centre_lands_on_front_face():
    cube = trimesh.creation.box(extents=(1, 1, 1))
    view = render(cube, ["front"], size=256)[0]
    point = unproject(view, 128, 128)
    assert point is not None
    assert abs(point[2] - (-0.5)) <= 0.01  # front is the -Z face
    fid = int(view.face_id[128, 128])
    assert fid >= 0
    normal = cube.face_normals[fid]
    assert normal[2] == pytest.approx(-1.0, abs=1e-6)


def test_contact_sheet_is_1024_by_768_with_six_tiles():
    cube = trimesh.creation.box(extents=(1, 1, 1))
    views = render(cube, list(VIEW_NAMES), size=128)
    assert len(views) == 6
    sheet = contact_sheet(views)
    assert sheet.size == (1024, 768)
    arr = np.asarray(sheet)
    tile_w, tile_h = 1024 // 3, 768 // 2
    for i in range(6):
        col, row = i % 3, i // 3
        tile = arr[row * tile_h:(row + 1) * tile_h, col * tile_w:(col + 1) * tile_w]
        assert (tile.sum(axis=2) < 3 * 128).sum() > 50  # something is drawn in each tile


# --- timing (500k faces) ------------------------------------------------------

# --- plan 04: solids, keep-and-patch textures, UV convention ---------------------------------

from meshops import solid as solid_mod  # noqa: E402


def textured_quad(top=(255, 0, 0), bottom=(0, 0, 255)) -> trimesh.Trimesh:
    """A square facing the front camera (-z), uv v = 0 at the bottom edge, both sides drawn."""
    verts = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]])
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]])
    image = np.zeros((64, 64, 4), dtype=np.uint8)
    image[:32, :, :3] = top  # rows 0-31 are the top half of the image
    image[32:, :, :3] = bottom
    image[:, :, 3] = 255
    material = PBRMaterial(baseColorTexture=Image.fromarray(image, "RGBA"), doubleSided=True)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False,
                           visual=TextureVisuals(uv=uv, material=material))


def test_render_uses_trimesh_uv_convention():
    """v = 1 is the top row of the image in trimesh and glTF; the renderer must agree."""
    quad = textured_quad()
    view = render(quad, ["front"], size=128, shading="unlit")[0].rgb
    model = view.sum(axis=2) < 3 * 245
    rows = np.where(model.any(axis=1))[0]
    top_row = view[rows[0] + 3][model[rows[0] + 3]].mean(axis=0)
    bottom_row = view[rows[-1] - 3][model[rows[-1] - 3]].mean(axis=0)
    assert top_row[0] > 200 and top_row[2] < 50, top_row
    assert bottom_row[2] > 200 and bottom_row[0] < 50, bottom_row
    # And trimesh itself reads the same colours at those UVs.
    colours = trimesh.visual.color.uv_to_color(np.array([[0.5, 0.95], [0.5, 0.05]]),
                                               quad.visual.material.baseColorTexture)
    assert colours[0][0] == 255 and colours[1][2] == 255


def test_describe_counts_a_seam_split_textured_sphere_as_watertight():
    sphere = textured_sphere()
    assert not sphere.is_watertight  # the UV seam splits its vertices
    data = apply("describe", sphere).data
    assert data["watertight"] is True
    assert data["open_edges"] == 0


def test_smoothing_a_seam_split_textured_sphere_keeps_it_a_closed_solid():
    """Eval rows 6, 10, 12, 15: smoothing moved seam copies apart (thousands of open edges)."""
    sphere = textured_sphere()
    rng = np.random.default_rng(0)
    bumpy = sphere.copy()
    lo, hi = bumpy.bounds
    # Same noise for copies of one position, so the seams start closed.
    _, inverse = trimesh.grouping.unique_rows(bumpy.vertices, digits=9)
    noise = rng.normal(0, 0.01, (inverse.max() + 1, 3))[inverse]
    bumpy.vertices = bumpy.vertices + noise
    assert apply("describe", bumpy).data["watertight"] is True
    region = {"kind": "box", "min": [0, 0.5, 0], "max": [1, 1, 1]}  # crosses the UV seam
    smoothed = apply("smooth_region", bumpy, region=region, strength=1.0, iterations=10)
    data = apply("describe", smoothed.mesh).data
    assert data["watertight"] is True and data["open_edges"] == 0
    assert smoothed.texture == "kept"
    moved = np.abs(smoothed.mesh.vertices - bumpy.vertices).max()
    assert moved > 1e-4  # it did smooth


def test_repair_that_cannot_close_says_so_without_sending_the_model_back_to_repair():
    torn = trimesh.creation.icosphere(subdivisions=2)
    torn.update_faces(np.arange(len(torn.faces)) % 3 != 0)  # a third of the faces gone
    with pytest.raises(OpError) as caught:
        apply("repair", torn)
    assert "try repair" not in str(caught.value)
    assert "open edges" in str(caught.value)


def test_touching_edges_are_reported_and_ops_still_work():
    a = trimesh.creation.box(extents=(0.05, 0.05, 0.05))
    b = a.copy()
    b.apply_translation((0.05, 0.05, 0.0))  # shares one edge with a
    pair = trimesh.util.concatenate([a, b])
    data = apply("describe", pair).data
    assert data["touching_edges"] >= 1 and data["watertight"] is True
    result = apply("add_base", pair, shape="square", height_mm=3, margin_mm=1)
    report = solid_mod.watertight_report(result.mesh)
    assert report["watertight"] and report["open_edges"] == 0


def _identical_share(before: np.ndarray, after: np.ndarray, keep_rows: slice) -> float:
    """Share of model pixels in the given image rows whose colour moved by at most 3."""
    b, a = before[keep_rows].astype(int), after[keep_rows].astype(int)
    mask = (b.sum(axis=2) < 3 * 245) & (a.sum(axis=2) < 3 * 245)
    return float((np.abs(b - a).max(axis=2)[mask] <= 3).mean())


@pytest.mark.parametrize("name, params", [
    ("flatten_base", {"cut_mm": 60}),
    ("add_base", {"shape": "round", "height_mm": 40, "margin_mm": 5}),
])
def test_texture_is_pixel_identical_away_from_the_change(name, params):
    """Keep-and-patch: well above the cut or the base, the render does not change at all.
    Both renders use the same camera frame, so pixels line up."""
    sphere = textured_sphere()
    result = apply(name, sphere, **params)
    assert result.texture == "patched"
    frame = (np.minimum(sphere.bounds[0], result.mesh.bounds[0]),
             np.maximum(sphere.bounds[1], result.mesh.bounds[1]))
    for view_name in ("front", "right"):
        before = render(sphere, [view_name], size=384, shading="unlit", frame=frame)[0].rgb
        after = render(result.mesh, [view_name], size=384, shading="unlit", frame=frame)[0].rgb
        rows = np.where((before.sum(axis=2) < 3 * 245).any(axis=1))[0]
        upper = slice(int(rows[0]), int(rows[0] + 0.5 * (rows[-1] - rows[0])))  # top half
        assert _identical_share(before, after, upper) >= 0.99, (name, view_name)


def test_flatten_cap_is_fill_colour_and_counted_as_new_surface():
    sphere = textured_sphere()
    result = apply("flatten_base", sphere, cut_mm=100)
    mesh = result.mesh
    assert 0 < result.untextured_area_pct < 30
    floor = mesh.bounds[0][1]
    cap = np.abs(mesh.triangles_center[:, 1] - floor) < 1e-6
    assert cap.sum() > 0
    uv = np.asarray(mesh.visual.uv)[mesh.faces[cap]].mean(axis=1)
    colours = sample_texture(mesh, uv)
    fill = solid_mod.default_fill(sphere)
    assert np.all(np.abs(colours.astype(float) - fill).max(axis=1) <= 2)


def test_mirror_keeps_the_kept_half_exactly():
    sphere = textured_sphere()
    result = apply("mirror", sphere, axis="x", keep="positive")
    assert result.texture == "patched"
    assert result.untextured_area_pct < 0.5
    frame = (sphere.bounds[0], sphere.bounds[1])  # mirror keeps the bounds of a sphere
    before = render(sphere, ["front"], size=384, shading="unlit", frame=frame)[0].rgb
    after = render(result.mesh, ["front"], size=384, shading="unlit", frame=frame)[0].rgb
    # Front camera looks along +z, so +x is on the image's left or right; compare the side that
    # holds +x, found from where the sphere's +x pole projects.
    cols = np.where((before.sum(axis=2) < 3 * 245).any(axis=0))[0]
    mid = int((cols[0] + cols[-1]) / 2)
    view = render(sphere, ["front"], size=384, shading="unlit")[0]
    px = view.project(np.array([[0.45, 0.0, 0.0]]))[0][0]
    side = slice(mid + 3, None) if px > mid else slice(None, mid - 3)
    b, a = before[:, side].astype(int), after[:, side].astype(int)
    mask = (b.sum(axis=2) < 3 * 245) & (a.sum(axis=2) < 3 * 245)
    assert float((np.abs(b - a).max(axis=2)[mask] <= 3).mean()) >= 0.99
    assert solid_mod.watertight_report(result.mesh)["watertight"]


def test_boolean_subtract_keeps_texture_and_stays_closed():
    sphere = textured_sphere()
    result = apply("boolean_primitive", sphere, op="subtract", shape="sphere",
                   centre=[0.5, 0.5, 0.0], size_mm=200)
    assert result.texture == "patched"
    assert result.untextured_area_pct > 0
    assert solid_mod.watertight_report(result.mesh)["watertight"]


def test_simplify_result_is_a_closed_solid_and_under_target():
    sphere = textured_sphere(lon=200, lat=150)
    result = apply("simplify", sphere, target_faces=8000)
    assert len(result.mesh.faces) <= 8000
    assert len(result.mesh.faces) >= 0.5 * 8000
    report = solid_mod.watertight_report(result.mesh)
    assert report["watertight"] and report["open_edges"] == 0 and report["touching_edges"] == 0


def test_repair_closes_a_hole_and_says_so():
    box = trimesh.creation.box(extents=(0.05, 0.05, 0.05))
    holed = trimesh.Trimesh(box.vertices, box.faces[:-1], process=False)
    assert not apply("describe", holed).data["watertight"]
    result = apply("repair", holed)
    assert apply("describe", result.mesh).data["watertight"]
    assert "closed solid" in result.summary


def test_rebake_fallback_follows_trimesh_uv_convention():
    """The re-bake is the fallback path; its output must read correctly through trimesh."""
    from meshops.texture import rebake

    quad = textured_quad()
    box = trimesh.creation.box(extents=(1.0, 1.0, 0.02))  # a thin slab where the quad is
    sphere = textured_sphere()
    baked, _ = rebake(sphere, plain(sphere))
    before = render(sphere, ["front"], size=256, shading="unlit")[0].rgb
    after = render(baked, ["front"], size=256, shading="unlit")[0].rgb
    assert blur_metric(before, after) >= 0.95
    del quad, box


@pytest.mark.slow
def test_each_operation_under_ten_seconds_on_500k_faces(capsys):
    big = textured_sphere(lon=500, lat=500)
    assert len(big.faces) >= 490_000
    cases = [
        ("describe", {}),
        ("set_size_mm", {"axis": "y", "size_mm": 80}),
        ("rotate", {"axis": "y", "degrees": 30}),
        ("drop_to_floor", {}),
        ("flatten_base", {"cut_mm": 3}),
        ("add_base", {"shape": "round", "height_mm": 4, "margin_mm": 2, "colour": "#808080"}),
        ("smooth_region", {"region": {"kind": "pick", "centre": [1.0, 0.5, 0.5], "radius": 0.2},
                           "strength": 0.5, "iterations": 5}),
        ("scale_region", {"region": {"kind": "pick", "centre": [1.0, 0.5, 0.5], "radius": 0.2},
                          "factor": 1.2}),
        ("mirror", {"axis": "x", "keep": "positive"}),
        ("boolean_primitive", {"op": "subtract", "shape": "sphere", "centre": [0.5, 0.5, 0.0],
                               "size_mm": 200}),
        ("simplify", {"target_faces": 20000}),
        ("repair", {}),
    ]
    # Plan 04, D2: simplify may take up to 30 s; every other operation 10 s.
    bars = {name: 10.0 for name, _ in cases}
    bars["simplify"] = 30.0
    timings = {}
    for name, params in cases:
        started = time.perf_counter()
        apply(name, big, **params)
        timings[name] = time.perf_counter() - started
    print("TIMINGS_500K", {k: round(v, 2) for k, v in timings.items()})
    slow = {k: round(v, 2) for k, v in timings.items() if v > bars[k]}
    assert not slow, f"over the bar: {slow}"


def test_a_located_part_is_edited_inside_its_box_only_and_its_outer_tip_still_moves():
    """Plan 04, rows 10 and 11: a located wing's scale must not drag the body next to it."""
    bar = trimesh.creation.box(extents=(1.0, 0.2, 0.2))
    for _ in range(4):
        bar = bar.subdivide()
    lo, hi = bar.bounds
    n = (bar.vertices - lo) / (hi - lo)
    region = {"kind": "boxes", "boxes": [{"min": [0.6, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}]}
    out = apply("scale_region", bar, region=region, factor=0.8).mesh
    moved = np.linalg.norm(out.vertices - bar.vertices, axis=1)
    assert moved[n[:, 0] < 0.6 - 1e-9].max() == 0.0  # nothing outside the box moves
    tip = n[:, 0] > 1 - 1e-9
    from meshops import regions
    assert np.all(regions.weights(bar, region)[tip] == 1.0)  # nothing beyond the tip: full weight
    assert moved[tip].min() > 0.01
    smoothed = apply("smooth_region", bar, region=region, strength=1.0, iterations=5).mesh
    assert np.abs(smoothed.vertices - bar.vertices)[n[:, 0] < 0.6 - 1e-9].max() == 0.0
