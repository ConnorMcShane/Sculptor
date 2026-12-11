"""Headless rendering with moderngl: colour, linear depth, face ids, and a labelled contact sheet.

Y is up. Each named view puts the camera on one side of the model and looks at its centre:
  front = camera on -Z, back = +Z, left = -X, right = +X, top = +Y, three_quarter = (-X, +Y, -Z).
The model is framed automatically, so the same view works for any size.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import moderngl
import numpy as np
import trimesh
from PIL import Image, ImageDraw

from .core import OpError

VIEW_DIRECTIONS = {
    "front": (0.0, 0.0, -1.0),
    "back": (0.0, 0.0, 1.0),
    "left": (-1.0, 0.0, 0.0),
    "right": (1.0, 0.0, 0.0),
    "top": (0.0, 1.0, 0.0),
    "three_quarter": (-1.0, 0.6, -1.0),
}
VIEW_NAMES = tuple(VIEW_DIRECTIONS)
FOV_DEGREES = 30.0
SHEET_SIZE = (1024, 768)
SHEET_COLUMNS, SHEET_ROWS = 3, 2
LABEL_HEIGHT = 24

_lock = threading.Lock()
_ctx: moderngl.Context | None = None

_VS = """#version 330
uniform mat4 mvp; uniform mat3 nmat;
in vec3 in_pos; in vec3 in_nrm; in vec2 in_uv;
out vec3 v_nrm; out vec2 v_uv;
void main(){ v_nrm = nmat * in_nrm; v_uv = in_uv; gl_Position = mvp * vec4(in_pos, 1.0); }"""
_FS = """#version 330
uniform sampler2D tex; uniform int has_tex; uniform int unlit; uniform vec3 light;
in vec3 v_nrm; in vec2 v_uv;
layout(location = 0) out vec4 colour;
layout(location = 1) out vec4 ident;
void main(){
    vec3 base = (has_tex == 1) ? texture(tex, v_uv).rgb : vec3(0.78, 0.74, 0.70);
    float s = 1.0;
    if (unlit == 0) {
        vec3 n = normalize(v_nrm);
        if (!gl_FrontFacing) n = -n;
        s = 0.25 + 0.75 * max(dot(n, normalize(light)), 0.0);
    }
    colour = vec4(base * s, 1.0);
    ident = vec4(float(gl_PrimitiveID) + 1.0, 0.0, 0.0, 1.0);
}"""


def _context() -> moderngl.Context:
    global _ctx
    if _ctx is None:
        _ctx = moderngl.create_standalone_context()
    return _ctx


@dataclass
class View:
    name: str
    rgb: np.ndarray  # H x W x 3, uint8, row 0 at the top
    depth: np.ndarray  # H x W, linear eye distance in model units, NaN for background
    face_id: np.ndarray  # H x W, triangle index, -1 for background
    view: np.ndarray  # 4 x 4 world to eye
    proj: np.ndarray  # 4 x 4 eye to clip
    size: int
    picked: dict | None = None
    extra: dict = field(default_factory=dict)

    def project(self, points) -> np.ndarray:
        """World points to pixel coordinates (x right, y down)."""
        pts = np.hstack([np.asarray(points, dtype=np.float64), np.ones((len(points), 1))])
        clip = (self.proj @ self.view @ pts.T).T
        ndc = clip[:, :3] / clip[:, 3:4]
        x = (ndc[:, 0] + 1) / 2 * self.size
        y = (1 - ndc[:, 1]) / 2 * self.size
        return np.stack([x, y], axis=1)


def unproject(view: View, x: float, y: float) -> np.ndarray | None:
    """World point under pixel (x, y), or None on background."""
    px, py = int(np.clip(np.floor(x), 0, view.size - 1)), int(np.clip(np.floor(y), 0, view.size - 1))
    depth = view.depth[py, px]
    if not np.isfinite(depth):
        return None
    # Window-space depth is recovered from the linear value so it matches the GPU buffer.
    near, far = view.extra["near"], view.extra["far"]
    z_ndc = (far + near - 2 * near * far / depth) / (far - near)
    ndc = np.array([(px + 0.5) / view.size * 2 - 1, 1 - (py + 0.5) / view.size * 2, z_ndc, 1.0])
    world = np.linalg.inv(view.proj @ view.view) @ ndc
    return world[:3] / world[3]


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / np.linalg.norm(f)
    s = np.cross(f, up)
    s = s / np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def _perspective(fovy: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fovy) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def _camera(mesh: trimesh.Trimesh, name: str, frame=None):
    lo, hi = (np.asarray(frame[0], float), np.asarray(frame[1], float)) if frame is not None \
        else (mesh.bounds[0], mesh.bounds[1])
    centre = (lo + hi) / 2
    radius = float(np.linalg.norm(hi - lo)) / 2
    radius = max(radius, 1e-9)
    direction = np.asarray(VIEW_DIRECTIONS[name], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    distance = radius / np.sin(np.radians(FOV_DEGREES) / 2) * 1.05
    eye = centre + direction * distance
    up = np.array([0.0, 1.0, 0.0])
    if abs(direction @ up) > 0.999:
        up = np.array([0.0, 0.0, 1.0])
    near = max(distance - radius * 1.5, distance * 0.01)
    far = distance + radius * 1.5
    return _look_at(eye, centre, up), _perspective(FOV_DEGREES, near, far), near, far


def render(
    mesh: trimesh.Trimesh,
    views=VIEW_NAMES,
    size: int = 512,
    pick=None,
    shading: str = "lit",
    frame=None,
) -> list[View]:
    """Render the mesh from each named view.

    `frame=(lo, hi)` fits the camera to those bounds instead of the mesh's own, so renders of a
    model before and after an edit line up pixel for pixel.

    `shading="unlit"` draws the texture (or grey) at full brightness, which the texture
    tests use. `pick=(x, y)` in normalised image coordinates (0-1) also records the world
    point and triangle under that pixel in the first view, as `View.picked`.
    """
    names = list(views)
    for name in names:
        if name not in VIEW_DIRECTIONS:
            raise OpError(f"view must be one of: {', '.join(VIEW_NAMES)}.")
    if shading not in ("lit", "unlit"):
        raise OpError('shading must be "lit" or "unlit".')
    size = int(size)
    if not 64 <= size <= 2048:
        raise OpError("size must be between 64 and 2048 pixels.")

    with _lock:
        ctx = _context()
        prog = ctx.program(vertex_shader=_VS, fragment_shader=_FS)
        verts = np.asarray(mesh.vertices, dtype="f4")
        normals = np.asarray(mesh.vertex_normals, dtype="f4")
        faces = np.asarray(mesh.faces, dtype="i4")
        uv = getattr(mesh.visual, "uv", None)
        has_uv = uv is not None and len(uv) == len(verts)
        uv_arr = np.asarray(uv, dtype="f4") if has_uv else np.zeros((len(verts), 2), "f4")
        vbo = ctx.buffer(np.hstack([verts, normals, uv_arr]).astype("f4").tobytes())
        ibo = ctx.buffer(faces.tobytes())
        vao = ctx.vertex_array(prog, [(vbo, "3f 3f 2f", "in_pos", "in_nrm", "in_uv")], ibo)

        material = getattr(mesh.visual, "material", None)
        picture = getattr(material, "baseColorTexture", None) if has_uv else None
        if picture is not None:
            # trimesh's UVs put v = 0 at the bottom row of the image (as glTF viewers show it).
            # GL texture data starts at t = 0, so upload the image bottom row first.
            arr = np.ascontiguousarray(np.flipud(np.asarray(picture.convert("RGBA"), dtype=np.uint8)))
            tex = ctx.texture((arr.shape[1], arr.shape[0]), 4, arr.tobytes())
            has_tex = 1
        else:
            tex = ctx.texture((1, 1), 4, bytes([200, 200, 200, 255]))
            has_tex = 0
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.use(0)
        prog["tex"].value = 0
        prog["has_tex"].value = has_tex
        prog["unlit"].value = 1 if shading == "unlit" else 0

        results: list[View] = []
        for index, name in enumerate(names):
            view_m, proj_m, near, far = _camera(mesh, name, frame)
            prog["mvp"].write((proj_m @ view_m).T.astype("f4").tobytes())
            prog["nmat"].write(np.linalg.inv(view_m[:3, :3]).T.astype("f4").tobytes())
            light = np.array([0.3, 0.4, 1.0])
            prog["light"].value = tuple(light / np.linalg.norm(light))

            colour_tex = ctx.texture((size, size), 4)
            ident_tex = ctx.texture((size, size), 4, dtype="f4")
            depth_tex = ctx.depth_texture((size, size))
            fbo = ctx.framebuffer(color_attachments=[colour_tex, ident_tex], depth_attachment=depth_tex)
            fbo.use()
            ctx.enable(moderngl.DEPTH_TEST)
            fbo.clear(1.0, 1.0, 1.0, 1.0, depth=1.0)
            vao.render()

            rgb = np.frombuffer(fbo.read(components=3, attachment=0), dtype=np.uint8).reshape(size, size, 3)
            ident = np.frombuffer(fbo.read(components=4, attachment=1, dtype="f4"),
                                  dtype="f4").reshape(size, size, 4)
            depth_raw = np.frombuffer(depth_tex.read(), dtype="f4").reshape(size, size)
            # GL rows start at the bottom; flip so row 0 is the top of the image.
            rgb = np.flipud(rgb).copy()
            ident = np.flipud(ident)
            depth_raw = np.flipud(depth_raw)
            face_id = (np.rint(ident[:, :, 0]).astype(np.int64) - 1)
            background = depth_raw >= 1.0
            z_ndc = 2 * depth_raw.astype(np.float64) - 1
            linear = 2 * near * far / (far + near - z_ndc * (far - near))
            linear[background] = np.nan
            face_id[background] = -1

            view = View(
                name=name,
                rgb=rgb,
                depth=linear,
                face_id=face_id,
                view=view_m,
                proj=proj_m,
                size=size,
                extra={"near": near, "far": far},
            )
            if pick is not None and index == 0:
                px = float(pick[0]) * size
                py = float(pick[1]) * size
                world = unproject(view, px, py)
                fid = int(face_id[int(py), int(px)]) if 0 <= px < size and 0 <= py < size else -1
                view.picked = {"point": None if world is None else world.tolist(), "face": fid}
            results.append(view)

            for obj in (colour_tex, ident_tex, depth_tex, fbo):
                obj.release()

        for obj in (tex, vao, vbo, ibo, prog):
            obj.release()
    return results


def contact_sheet(views: list[View]) -> Image.Image:
    """Six labelled tiles in a 3 x 2 grid, 1024 x 768 pixels."""
    if len(views) != SHEET_COLUMNS * SHEET_ROWS:
        raise OpError(f"a contact sheet needs {SHEET_COLUMNS * SHEET_ROWS} views.")
    width, height = SHEET_SIZE
    tile_w, tile_h = width // SHEET_COLUMNS, height // SHEET_ROWS
    sheet = Image.new("RGB", SHEET_SIZE, (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, view in enumerate(views):
        col, row = i % SHEET_COLUMNS, i // SHEET_COLUMNS
        x0, y0 = col * tile_w, row * tile_h
        picture = Image.fromarray(view.rgb)
        avail_w, avail_h = tile_w - 8, tile_h - LABEL_HEIGHT - 8
        picture.thumbnail((avail_w, avail_h))
        px = x0 + (tile_w - picture.width) // 2
        py = y0 + LABEL_HEIGHT + (avail_h - picture.height) // 2 + 4
        sheet.paste(picture, (px, py))
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=(200, 200, 200))
        draw.text((x0 + 8, y0 + 6), f"{i + 1}. {view.name}", fill=(0, 0, 0))
    return sheet
