"""Edit a model from a plain-language instruction. Runs in .llm-venv as a subprocess.

    .llm-venv/bin/python -m agent.run_edit --job-dir DIR --source model.glb \
        --instruction-file instr.txt --pick '{"centre":[0.5,0.7,0.5],"radius":0.1}' | none \
        --out out.glb --log log.json [--vision on|off] [--sheets DIR]

Exit status 0 on success (changed or no_change). The log is always written, with every raw
reply, the time each generate call took, and the time spent rendering.
"""
from __future__ import annotations

import argparse
import json
import re
import resource
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from meshops import OpError, apply, contact_sheet, load_glb, save_glb  # noqa: E402
from meshops.render import VIEW_NAMES, render  # noqa: E402
from meshops.tools import TOOLS  # noqa: E402

MAX_TOOL_CALLS = 8  # counted calls; a describe answered from cache does not count
MAX_IDLE = 2  # consecutive calls that change nothing (repeats, cached describes) end the loop
MAX_SELF_CHECK_ROUNDS = 2  # the first check, then one correction, then a second check
GROUND_SIZE = 512  # contact sheet tiles
LOCATE_SIZE = 1024  # views for locate: rendered large, then cropped to the model
CROP_MARGIN = 0.04  # of the view size, around the model's silhouette
REGION_TOOLS = ("smooth_region", "scale_region")
BAND_SLACK = 0.02  # a box region counts as a whole-model height band within this of 0 and 1
MAX_BOX_POINTS = 20000  # surface points kept per grounding box (every model pixel, subsampled)
SAMPLE_INSET = 0.02  # ignore this fraction of the box at its edges (stray background or neighbours)
# No extra pad on located boxes: a box region already fades out over 10% of its size beyond its
# edges (meshops.regions). Padding as well doubled that margin and smoothed the angel's neck
# along with its head (plan 04, eval row 10).

NUDGE = "If the request is now satisfied, reply with a one-sentence note for the user and no tool call."

LOCATE_TOOL = {
    "name": "locate",
    "description": ("Find a named part of the model, such as \"the head\", \"the wings\" or \"the hem "
                    "of the robe\", in rendered views. Finds every instance (both wings). Returns "
                    "a region id: then call smooth_region or scale_region with region "
                    "{\"kind\": \"located\", \"id\": <id>}. Call this before any region tool "
                    "when the user names a part and did not pick a point. Pass the part with all "
                    "the user's words, for example \"the hem of the robe\", not \"the robe\"."),
    "input_schema": {
        "type": "object",
        "properties": {"description": {"type": "string"}},
        "required": ["description"],
    },
}

UNSUPPORTED = ("changing colour, paint or texture; deleting the model or a part of it; adding "
               "objects other than a base; text or engraving; changing the pose")


def _system_prompt(desc: dict, pick: dict | None, vision: bool) -> str:
    lines = [
        "You edit a 3D model for 3D printing by calling tools. You can change its shape, size, "
        "orientation and base. You cannot change its colours.",
        "Units are millimetres. Axes: x is left-right (width), y is up (height), z is front-back "
        "(depth). So \"symmetric left to right\" is a mirror on the x axis, and turning the model "
        "to face another way is a rotation about y (rotating about x or z tips it over).",
        "Region coordinates are normalised to the bounding box: 0 is the minimum and 1 the "
        "maximum on each axis.",
        f"The model now (from describe): {json.dumps(desc)}",
    ]
    if vision:
        lines.append("The image shows the model as it is now, from six labelled views.")
    if pick is not None:
        lines.append(
            f"The user picked a point on the model at normalised {pick['centre']} (radius "
            f"{pick['radius']}), shown as a red ring. When the request is about the area they "
            "picked, use region {\"kind\": \"pick\", \"centre\": " + json.dumps(pick["centre"])
            + ", \"radius\": " + json.dumps(pick["radius"]) + "}."
        )
    lines += [
        "Rules:",
        "1. Do only what the request asks. Do not call drop_to_floor, flatten_base or repair "
        "unless the request needs them. add_base may follow drop_to_floor, and \"for printing\" "
        "allows repair.",
        "2. \"N mm tall\" and \"without changing proportions\" mean set_size_mm with axis y, "
        "size_mm N and uniform true, and nothing else.",
        "3. When the request asks for a size and a base, set the size first, then add the base.",
    ]
    if vision and pick is None:
        lines.append("4. When the request names a part of the model, call locate with that part "
                     "in the user's words first, then use the region it returns. Use a box region only for a height "
                     "band across the whole model, such as the bottom 10%.")
    else:
        lines.append("4. Use the region that matches the request.")
    lines += [
        f"5. Some requests cannot be done with the tools: {UNSUPPORTED}. For those, call no tool "
        "and reply with one sentence saying why. Example: for \"Paint it red\", reply \"I can't "
        "change colours, only the shape, size and base, so I left the model as it is.\"",
        "6. The numbers above are current; call describe only after a change, to check it.",
        "7. When the change is done, reply with one short sentence for the user and no tool call.",
    ]
    return "\n".join(lines)


# --- parsing the model's replies ------------------------------------------------------------

_CALL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNCTION = re.compile(r"<function=([^>\s]+)\s*>(.*?)(?:</function>|(?=<function=)|$)", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.S)


def _value(text: str):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _check(parsed) -> dict:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("name"), str):
        return {"error": "A tool call needs a JSON object with a \"name\" string."}
    arguments = parsed.get("arguments", parsed.get("parameters", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return {"error": "The \"arguments\" of a tool call must be an object."}
    if not isinstance(arguments, dict):
        return {"error": "The \"arguments\" of a tool call must be an object."}
    return {"name": parsed["name"], "arguments": arguments}


def _json_calls(body: str) -> list:
    """Every JSON object in a tool-call body, ignoring stray braces, commas and whitespace."""
    decoder = json.JSONDecoder()
    items, pos, text = [], 0, body.strip()
    while pos < len(text):
        while pos < len(text) and text[pos] in " \t\r\n,}]":
            pos += 1
        if pos >= len(text):
            break
        try:
            parsed, end = decoder.raw_decode(text, pos)
        except json.JSONDecodeError as exc:
            if not items:
                return [{"error": f"Malformed JSON in tool call: {exc.msg}."}]
            break  # trailing text after good calls is ignored
        items.append(_check(parsed))
        pos = end
    return items or [{"error": "An empty tool call."}]


def parse_tool_calls(reply: str) -> list:
    """Return a list of dicts {name, arguments} or {error: str}, in order.

    Accepts Qwen's native format (<function=NAME><parameter=P>value</parameter></function>) and
    JSON objects inside <tool_call> tags, including several per tag and a missing closing tag.
    """
    bodies = [m.group(1) for m in _CALL_BLOCK.finditer(reply)]
    if not bodies and "<function=" in reply:
        bodies = [reply]
    items = []
    for body in bodies:
        functions = list(_FUNCTION.finditer(body))
        if functions:
            for function in functions:
                arguments = {m.group(1): _value(m.group(2)) for m in _PARAMETER.finditer(function.group(2))}
                items.append({"name": function.group(1).strip(), "arguments": arguments})
        else:
            items.extend(_json_calls(body))
    return items


def _clean_reply(reply: str) -> str:
    text = re.sub(r"<tool_call>.*?(?:</tool_call>|$)", "", reply, flags=re.S)
    text = re.sub(r"<function=.*?(?:</function>|$)", "", text, flags=re.S)
    return text.strip()


def _grounding_boxes(reply: str) -> list[list[float]]:
    """Every [x1, y1, x2, y2] box in a reply, in 0-1000 coordinates, with x1 < x2 and y1 < y2."""
    boxes = []
    for m in re.finditer(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]",
                         reply):
        x1, y1, x2, y2 = (float(v) for v in m.groups())
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 - x1 > 1 and y2 - y1 > 1:
            boxes.append([max(0.0, x1), max(0.0, y1), min(1000.0, x2), min(1000.0, y2)])
    return boxes


def _verdict(reply: str) -> str:
    """YES or NO: the first word of the last non-empty line (the prompt asks for the verdict
    there), else the first word of the reply; anything else is UNCLEAR."""
    lines = [line for line in reply.strip().splitlines() if line.strip()]
    for line in (lines[-1:] + lines[:1]):
        word = re.sub(r"[^A-Za-z]", "", (line.split() or [""])[0]).upper()
        if word in ("YES", "NO"):
            return word
    return "UNCLEAR"


# --- the run ----------------------------------------------------------------------------------


@dataclass
class Run:
    generator: object
    source_desc: dict
    instruction: str
    pick: dict | None
    vision: bool
    sheets: Path | None
    original: object
    current: object = None
    version: int = 0  # bumped on every geometry change
    calls: int = 0
    idle: int = 0
    stop_reason: str = "no_tool_call"
    rounds: list = field(default_factory=list)
    self_check: list = field(default_factory=list)
    geometry_changed: bool = False
    texture: str = "none"
    untextured_area_pct: float = 0.0
    note: str = ""
    located: list = field(default_factory=list)
    regions: dict = field(default_factory=dict)
    generations: list = field(default_factory=list)
    render_seconds: float = 0.0
    describe_version: int = 0  # the system prompt already holds describe for version 0
    describe_summary: str = ""
    describe_data: dict | None = None
    last_success: tuple | None = None
    summaries: list = field(default_factory=list)
    _sheet: object = None
    _before: object = None
    _sheet_version: int = -1
    _views: dict | None = None
    _views_version: int = -1


def _generate(run: Run, messages: list, purpose: str, images=(), tools=None) -> tuple[str, float]:
    started = time.time()
    reply = run.generator.generate(messages, tools=tools, images=list(images))
    seconds = round(time.time() - started, 2)
    run.generations.append({"purpose": purpose, "seconds": seconds, "images": len(images)})
    return reply, seconds


def _draw_pick(view, mesh, pick):
    if pick is None:
        return view.rgb
    picture = Image.fromarray(view.rgb.copy())
    draw = ImageDraw.Draw(picture)
    lo, hi = mesh.bounds
    world = lo + np.asarray(pick["centre"]) * (hi - lo)
    x, y = view.project(world[None, :])[0]
    r = max(4, int(view.size * 0.02))
    draw.ellipse([x - r, y - r, x + r, y + r], outline=(255, 0, 0), width=3)
    return np.asarray(picture)


def _sheet_of(run: Run, mesh, label: str | None):
    started = time.time()
    views = render(mesh, list(VIEW_NAMES), size=GROUND_SIZE, shading="lit")
    for v in views:
        v.rgb = _draw_pick(v, mesh, run.pick)
    sheet = contact_sheet(views)
    run.render_seconds += time.time() - started
    if label and run.sheets is not None:
        run.sheets.mkdir(parents=True, exist_ok=True)
        sheet.save(run.sheets / f"{label}_sheet.png")
    return sheet


def _current_sheet(run: Run):
    """One contact sheet of the model as it is now, rendered once per geometry version."""
    if run._sheet_version != run.version:
        run._sheet = _sheet_of(run, run.current, "before" if run.version == 0 else None)
        run._sheet_version = run.version
    return run._sheet


def _views(run: Run, names=("front", "right", "three_quarter")):
    if run._views is None or run._views_version != run.version:
        run._views, run._views_version = {}, run.version
    missing = [n for n in names if n not in run._views]
    if missing:
        started = time.time()
        for v in render(run.current, missing, size=LOCATE_SIZE, shading="lit"):
            run._views[v.name] = v
        run.render_seconds += time.time() - started
    return run._views


# --- locate ------------------------------------------------------------------------------------


def _crop(view) -> tuple[int, int, int, int]:
    """The model's silhouette in the view, with a margin: (x0, y0, x1, y1) in pixels."""
    ys, xs = np.nonzero(np.isfinite(view.depth))
    if len(xs) == 0:
        return 0, 0, view.size, view.size
    margin = int(CROP_MARGIN * view.size)
    return (max(0, int(xs.min()) - margin), max(0, int(ys.min()) - margin),
            min(view.size, int(xs.max()) + 1 + margin), min(view.size, int(ys.max()) + 1 + margin))


def _ground(run: Run, view, description: str) -> list[list[float]]:
    """Boxes for the part in 0-1000 coordinates of the whole view. The model sees the view cropped
    to the model, so a small part gets more pixels (the angel fills ~40% of an uncropped view)."""
    x0, y0, x1, y1 = _crop(view)
    picture = Image.fromarray(view.rgb[y0:y1, x0:x1])
    prompt = (f"Find {description} in this picture of a 3D model. Give one bounding box for each "
              "separate instance (for example one per wing) as a JSON list of [x1, y1, x2, y2] "
              "boxes in 0-1000 coordinates, where (0, 0) is the top-left corner. Reply with only "
              "the list.")
    reply, _ = _generate(run, [{"role": "user", "content": prompt}], "locate", images=[picture])
    scale = 1000.0 / view.size
    return [[(x0 + bx1 / 1000 * (x1 - x0)) * scale, (y0 + by1 / 1000 * (y1 - y0)) * scale,
             (x0 + bx2 / 1000 * (x1 - x0)) * scale, (y0 + by2 / 1000 * (y1 - y0)) * scale]
            for bx1, by1, bx2, by2 in _grounding_boxes(reply)]


def _surface_points(view, box) -> np.ndarray:
    """The visible surface under every model pixel in the box (inset a little from its edges).

    Every pixel, not a coarse grid: a 7 x 7 grid under-measured a part by up to a grid step on
    each side, which then needed padding (plan 04, eval rows 10 and 11)."""
    x1, y1, x2, y2 = (v * view.size / 1000.0 for v in box)
    dx, dy = SAMPLE_INSET * (x2 - x1), SAMPLE_INSET * (y2 - y1)
    c0, c1 = int(np.clip(np.floor(x1 + dx), 0, view.size)), int(np.clip(np.ceil(x2 - dx), 0, view.size))
    r0, r1 = int(np.clip(np.floor(y1 + dy), 0, view.size)), int(np.clip(np.ceil(y2 - dy), 0, view.size))
    depth = view.depth[r0:r1, c0:c1]
    ys, xs = np.nonzero(np.isfinite(depth))
    if len(xs) == 0:
        return np.zeros((0, 3))
    if len(xs) > MAX_BOX_POINTS:
        keep = np.linspace(0, len(xs) - 1, MAX_BOX_POINTS).astype(int)
        xs, ys = xs[keep], ys[keep]
    px, py = xs + c0, ys + r0
    d = depth[ys, xs]
    near, far = view.extra["near"], view.extra["far"]
    z_ndc = (far + near - 2 * near * far / d) / (far - near)
    ndc = np.stack([(px + 0.5) / view.size * 2 - 1, 1 - (py + 0.5) / view.size * 2, z_ndc,
                    np.ones_like(z_ndc)], axis=1)
    world = ndc @ np.linalg.inv(view.proj @ view.view).T
    return world[:, :3] / world[:, 3:4]


def _span(values: np.ndarray) -> tuple[float, float]:
    return float(np.min(values)), float(np.max(values))


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float] | None:
    lo, hi = max(a[0], b[0]), min(a[1], b[1])
    return (lo, hi) if hi >= lo else None


def _locate(run: Run, description: str) -> dict:
    if not run.vision:
        return {"ok": False, "error": "locate needs vision, which is off for this edit."}
    lo, hi = run.current.bounds
    extents = hi - lo
    views = _views(run)
    found = {}
    for name in ("front", "right"):
        boxes = _ground(run, views[name], description)
        parts = [(box, _surface_points(views[name], box)) for box in boxes]
        parts = [(box, pts) for box, pts in parts if len(pts) >= 3]
        if not parts:
            return {"ok": False, "error": f"could not find {description!r} in the {name} view."}
        found[name] = parts

    # Each front-view part gives x and y; z comes from side-view parts at the same height.
    def depth_from(parts, y_span):
        spans = [_span(pts[:, 2]) for _, pts in parts if _overlap(_span(pts[:, 1]), y_span)]
        ys = [_span(pts[:, 1]) for _, pts in parts if _overlap(_span(pts[:, 1]), y_span)]
        if not spans:
            return None, None
        z = (min(s[0] for s in spans), max(s[1] for s in spans))
        y = (min(s[0] for s in ys), max(s[1] for s in ys))
        return z, _overlap(y_span, y) or y_span

    method = "front+right"
    world_boxes = []
    for _, pts in found["front"]:
        x_span, y_span = _span(pts[:, 0]), _span(pts[:, 1])
        z_span, y_both = depth_from(found["right"], y_span)
        if z_span is None:
            if "three_quarter" not in found:
                boxes = _ground(run, views["three_quarter"], description)
                found["three_quarter"] = [(b, p) for b, p in
                                          ((b, _surface_points(views["three_quarter"], b)) for b in boxes)
                                          if len(p) >= 3]
            z_span, y_both = depth_from(found["three_quarter"], y_span)
            method = "three_quarter" if z_span is not None else "front_only"
            if z_span is None:
                z_span, y_both = (float(lo[2]), float(hi[2])), y_span
        world_boxes.append((np.array([x_span[0], y_both[0], z_span[0]]),
                            np.array([x_span[1], y_both[1], z_span[1]])))

    normalised = []
    for box_lo, box_hi in world_boxes:
        n_lo = np.clip((box_lo - lo) / extents, 0.0, 1.0)
        n_hi = np.clip((box_hi - lo) / extents, 0.0, 1.0)
        n_hi = np.maximum(n_hi, n_lo + 1e-3)
        normalised.append({"min": [round(float(v), 4) for v in n_lo],
                           "max": [round(float(v), 4) for v in n_hi]})
    union_lo = np.min([b["min"] for b in normalised], axis=0)
    union_hi = np.max([b["max"] for b in normalised], axis=0)
    centre = (union_lo + union_hi) / 2

    region_id = len(run.regions) + 1
    run.regions[region_id] = {"kind": "boxes", "boxes": normalised}
    record = {
        "description": description,
        "id": region_id,
        "boxes_normalised": normalised,
        "centre_normalised": [round(float(v), 4) for v in centre],
        "method": method,
        "boxes_1000": {name: [box for box, _ in parts] for name, parts in found.items()},
    }
    run.located.append(record)
    if run.sheets is not None:
        run.sheets.mkdir(parents=True, exist_ok=True)
        (run.sheets / f"locate_{region_id}.json").write_text(json.dumps(record, indent=2))
    return {"ok": True, "region": {"kind": "located", "id": region_id}, "parts": len(normalised),
            "method": method,
            "next": f"Use region {{\"kind\": \"located\", \"id\": {region_id}}} for {description}."}


# --- executing calls ---------------------------------------------------------------------------


def _is_band(region: dict) -> bool:
    try:
        lo, hi = region["min"], region["max"]
        return (lo[0] <= BAND_SLACK and lo[2] <= BAND_SLACK
                and hi[0] >= 1 - BAND_SLACK and hi[2] >= 1 - BAND_SLACK)
    except (KeyError, TypeError, IndexError):
        return False


def _resolve_region(run: Run, name: str, arguments: dict) -> tuple[dict | None, str | None]:
    """Swap a located id for its boxes, and refuse a guessed region for a named part."""
    region = arguments.get("region")
    if not isinstance(region, dict):
        return arguments, None
    kind = region.get("kind")
    if kind == "located" and "id" in region:
        try:
            spec = run.regions[int(region["id"])]
        except (KeyError, TypeError, ValueError):
            return None, f"region id {region.get('id')!r} is not known; call locate first."
        return {**arguments, "region": spec}, None
    if run.vision and run.pick is None and name in REGION_TOOLS:
        if kind == "pick":
            return None, "the user did not pick a point; call locate to find the part."
        if kind == "box" and not _is_band(region):
            return None, ("call locate first to find the part, then use the region it returns. "
                          "A box region is only for a height band across the whole model "
                          "(min x and z 0, max x and z 1).")
    return arguments, None


def _execute(run: Run, name: str, arguments: dict) -> tuple[dict, bool]:
    """Run one call. Returns (payload for the model, whether it changed nothing new)."""
    if name == "locate":
        description = arguments.get("description")
        if not isinstance(description, str) or not description.strip():
            return {"ok": False, "error": "locate needs a \"description\" string."}, False
        return _locate(run, description.strip()), False
    if name == "describe" and run.describe_version == run.version:
        return {"ok": True, "summary": run.describe_summary or "Unchanged since the last describe.",
                "data": run.describe_data or run.source_desc,
                "next": "Nothing has changed since the last describe. " + NUDGE}, True
    key = (name, json.dumps(arguments, sort_keys=True))
    if run.last_success == key and name != "describe":
        return {"ok": False, "error": "That was already done and the model has not changed since. "
                + NUDGE}, True
    arguments, problem = _resolve_region(run, name, arguments)
    if problem:
        return {"ok": False, "error": problem}, False
    try:
        result = apply(name, run.current, **arguments)
    except OpError as exc:
        return {"ok": False, "error": str(exc)}, False
    except TypeError as exc:
        return {"ok": False, "error": f"bad arguments for {name}: {exc}"}, False
    payload = {"ok": True, "summary": result.summary}
    if name == "describe":
        payload["data"] = result.data
        run.describe_version, run.describe_summary = run.version, result.summary
        run.describe_data = result.data
        return payload, False
    if result.changed:
        run.current = result.mesh
        run.version += 1
        run.geometry_changed = True
        run.last_success = key
        run.summaries.append(result.summary)
        if result.texture in ("baked", "patched"):
            run.texture = result.texture if run.texture != "baked" else "baked"
        elif result.texture == "kept" and run.texture == "none":
            run.texture = "kept"
        run.untextured_area_pct = max(run.untextured_area_pct, result.untextured_area_pct)
        if result.texture == "patched":
            payload["texture"] = f"kept; {result.untextured_area_pct:.1f}% new plain-colour surface"
        elif result.texture == "baked":
            payload["texture"] = f"re-baked, {result.untextured_area_pct:.1f}% new plain colour"
        payload["next"] = NUDGE
        if run.vision:
            # The chat template attaches the image to the first user turn; it is always current.
            payload["image"] = "The image now shows the model after this change."
        return payload, False
    return payload, True


def _tool_loop(run: Run, messages: list) -> None:
    tools = list(TOOLS) + ([LOCATE_TOOL] if run.vision else [])
    while True:
        if run.calls >= MAX_TOOL_CALLS:
            run.stop_reason = "max_tool_calls"
            return
        images = [_current_sheet(run)] if run.vision else []
        reply, seconds = _generate(run, messages, "loop", images=images, tools=tools)
        messages.append({"role": "assistant", "content": reply})
        items = parse_tool_calls(reply)
        if not items:
            run.note = _clean_reply(reply)
            run.stop_reason = "no_tool_call"
            return
        record = {"reply": _clean_reply(reply), "raw_reply": reply, "generate_seconds": seconds,
                  "calls": []}
        for item in items:
            if run.calls >= MAX_TOOL_CALLS:
                run.stop_reason = "max_tool_calls"
                break
            if "error" in item:
                run.calls += 1
                payload, idle = {"ok": False, "error": item["error"]}, False
                record["calls"].append({"error": item["error"]})
            else:
                payload, idle = _execute(run, item["name"], item["arguments"])
                cached = item["name"] == "describe" and idle
                if not cached:
                    run.calls += 1
                record["calls"].append({"name": item["name"], "arguments": item["arguments"],
                                        "ok": payload["ok"], "summary": payload.get("summary"),
                                        "error": payload.get("error"), "counted": not cached})
            run.idle = run.idle + 1 if idle else 0
            messages.append({"role": "tool", "content": json.dumps(payload)})
        run.rounds.append(record)
        if run.stop_reason == "max_tool_calls":
            return
        if run.idle >= MAX_IDLE:
            run.stop_reason = "repeating"
            return


def _measured(desc: dict) -> dict:
    return {k: desc.get(k) for k in ("size_mm", "faces", "watertight", "lowest_y_mm")}


def _self_check(run: Run, round_no: int) -> str:
    if run._before is None:
        run._before = (run._sheet if run._sheet_version == 0 and run._sheet is not None
                       else _sheet_of(run, run.original, "before"))
    before = run._before
    after = _sheet_of(run, run.current, f"after_{round_no}")
    after_desc = apply("describe", run.current).data
    prompt = (
        f"The user asked: {run.instruction}\n"
        f"Measured before: {json.dumps(_measured(run.source_desc))}\n"
        f"Measured after: {json.dumps(_measured(after_desc))}\n"
        f"Changes made: {'; '.join(run.summaries) or 'none'}\n"
        "The first image shows the model before, the second after. The measured numbers above are "
        "exact: where they answer the request, trust them over the pictures. Reply NO only if the "
        "pictures clearly show a broken, missing or misplaced part, or a change the request did not "
        "ask for. Small shape details you cannot see clearly are not a reason for NO. First say in "
        "one sentence what you checked, then on the last line write YES or NO."
    )
    reply, _ = _generate(run, [{"role": "user", "content": prompt}], f"self_check_{round_no}",
                         images=[before, after])
    verdict = _verdict(reply)
    run.self_check.append({"round": round_no, "verdict": verdict, "reason": reply.strip()})
    return verdict


def _final_note(run: Run, messages: list) -> None:
    if run.note.strip():
        return
    ask = messages + [{"role": "user", "content": "In one sentence, tell the user what you changed, "
                                                  "or why nothing was changed. Do not call tools."}]
    reply, _ = _generate(run, ask, "note")
    run.note = _clean_reply(reply)
    if not run.note:
        run.note = " ".join(run.summaries) if run.summaries else "No change was made."


def run_edit(*, source: Path, instruction: str, pick: dict | None, out: Path | None,
             log: Path, generator, vision: bool = True, sheets: Path | None = None) -> dict:
    started = time.time()
    original = load_glb(source)
    desc = apply("describe", original).data
    run = Run(generator=generator, source_desc=desc, instruction=instruction, pick=pick,
              vision=vision, sheets=sheets, original=original, current=original)
    messages = [
        {"role": "system", "content": _system_prompt(desc, pick, vision)},
        {"role": "user", "content": instruction},
    ]
    _tool_loop(run, messages)
    if run.vision and run.geometry_changed:
        verdict = _self_check(run, 1)
        if verdict != "YES" and run.stop_reason == "no_tool_call" and MAX_SELF_CHECK_ROUNDS > 1:
            version_before = run.version
            messages.append({"role": "user",
                             "content": f"A check of the result says: {run.self_check[-1]['reason']} "
                                        "If that is right, correct it with the tools; if the "
                                        "model already satisfies the request, reply with a "
                                        "one-sentence note and no tool call."})
            run.note = ""
            _tool_loop(run, messages)
            if run.version != version_before:
                _self_check(run, 2)
    _final_note(run, messages)

    status = "changed" if run.geometry_changed else "no_change"
    size_after = apply("describe", run.current).data["size_mm"]
    if run.geometry_changed and out is not None:
        save_glb(run.current, out)
    result = {
        "status": status,
        "instruction": instruction,
        "note": run.note,
        "stop_reason": run.stop_reason,
        "tool_calls_used": run.calls,
        "rounds": run.rounds,
        "self_check": run.self_check,
        "located": run.located,
        "texture": run.texture if run.geometry_changed else "none",
        "untextured_area_pct": round(run.untextured_area_pct, 3),
        "size_mm_before": desc["size_mm"],
        "size_mm_after": size_after,
        "vision": vision,
        "generations": run.generations,
        "generate_seconds": round(sum(g["seconds"] for g in run.generations), 2),
        "render_seconds": round(run.render_seconds, 2),
        "seconds": round(time.time() - started, 2),
        "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 3, 2),
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(json.dumps(result, indent=2))
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-dir", type=Path, required=False)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--instruction-file", type=Path, required=True)
    parser.add_argument("--pick", default="none")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--vision", choices=("on", "off"), default="on")
    parser.add_argument("--sheets", type=Path, default=None)
    parser.add_argument("--model", default=None, help="model path or repo id")
    args = parser.parse_args(argv)

    instruction = args.instruction_file.read_text().strip()
    pick = None if args.pick in ("none", "", "null") else json.loads(args.pick)
    from agent.llm import DEFAULT_MODEL, MlxGenerator

    generator = MlxGenerator(args.model or DEFAULT_MODEL)
    result = run_edit(source=args.source, instruction=instruction, pick=pick, out=args.out,
                      log=args.log, generator=generator, vision=args.vision == "on",
                      sheets=args.sheets)
    print(json.dumps({"status": result["status"], "stop_reason": result["stop_reason"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
