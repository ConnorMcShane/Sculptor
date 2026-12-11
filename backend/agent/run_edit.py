"""Edit a model from a plain-language instruction. Runs in .llm-venv as a subprocess.

    .llm-venv/bin/python -m agent.run_edit --job-dir DIR --source model.glb \
        --instruction-file instr.txt --pick '{"centre":[0.5,0.7,0.5],"radius":0.1}' | none \
        --out out.glb --log log.json [--vision on|off] [--sheets DIR]

Exit status 0 on success (changed or no_change). The log is always written.
"""
from __future__ import annotations

import argparse
import json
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

from meshops import OpError, apply, contact_sheet, load_glb, save_glb, unproject  # noqa: E402
from meshops.core import MM  # noqa: E402
from meshops.render import VIEW_NAMES, render  # noqa: E402
from meshops.tools import TOOLS  # noqa: E402

MAX_TOOL_CALLS = 8
MAX_SELF_CHECK_ROUNDS = 2  # the first check, then one correction, then a second check
GROUND_SIZE = 512

LOCATE_TOOL = {
    "name": "locate",
    "description": ("Find a part of the model by name in the rendered views. Returns the "
                    "normalised centre and radius, to use as a region with kind \"located\"."),
    "input_schema": {
        "type": "object",
        "properties": {"description": {"type": "string"}},
        "required": ["description"],
    },
}


def _system_prompt(desc: dict, pick: dict | None, vision: bool) -> str:
    tools = list(TOOLS) + ([LOCATE_TOOL] if vision else [])
    lines = [
        "You edit a 3D model with tools.",
        "Units: millimetres. Up axis: y. The model's lowest point is at y = 0 after drop_to_floor.",
        "Regions use normalised bounding-box coordinates: 0 is the minimum and 1 is the maximum "
        "on each axis.",
        f"Current model: {json.dumps(desc)}",
    ]
    if pick is not None:
        lines.append(
            "The user picked a point on the model at normalised "
            f"{pick['centre']} (radius {pick['radius']}). When the request refers to the area "
            "they picked, use the region {\"kind\": \"pick\", \"centre\": ..., \"radius\": ...}."
        )
    lines += [
        "Rules:",
        "- Use only the tools. To call one, reply only with "
        "<tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>. "
        "You may put several calls in one reply.",
        "- If the request is impossible or unclear, call no tool and explain why in plain words.",
        "- Make the smallest change that satisfies the request.",
        "- When the change is done, reply with a short note for the user and no tool call.",
        "Tools:",
        json.dumps(tools),
    ]
    return "\n".join(lines)


_CALL_OPEN = "<tool_call>"
_CALL_CLOSE = "</tool_call>"


def parse_tool_calls(reply: str) -> list:
    """Return a list of dicts {name, arguments} or {error: str}, in order."""
    items = []
    pos = 0
    while True:
        start = reply.find(_CALL_OPEN, pos)
        if start < 0:
            break
        end = reply.find(_CALL_CLOSE, start)
        body = reply[start + len(_CALL_OPEN): end if end >= 0 else len(reply)]
        pos = (end + len(_CALL_CLOSE)) if end >= 0 else len(reply)
        try:
            parsed = json.loads(body.strip())
        except json.JSONDecodeError as exc:
            items.append({"error": f"Malformed JSON in tool call: {exc.msg}."})
            continue
        if not isinstance(parsed, dict) or not isinstance(parsed.get("name"), str):
            items.append({"error": "A tool call needs a JSON object with a \"name\" string."})
            continue
        arguments = parsed.get("arguments", {})
        if not isinstance(arguments, dict):
            items.append({"error": "The \"arguments\" of a tool call must be an object."})
            continue
        items.append({"name": parsed["name"], "arguments": arguments})
    return items


def _clean_reply(reply: str) -> str:
    text = reply
    while _CALL_OPEN in text:
        start = text.find(_CALL_OPEN)
        end = text.find(_CALL_CLOSE, start)
        text = text[:start] + (text[end + len(_CALL_CLOSE):] if end >= 0 else "")
    return text.strip()


def _grounding_box(reply: str):
    import re

    m = re.search(r"\[\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", reply)
    if not m:
        return None
    return [float(v) for v in m.groups()]


def _draw_pick(view, pick):
    if pick is None:
        return view.rgb
    picture = Image.fromarray(view.rgb.copy())
    draw = ImageDraw.Draw(picture)
    lo = np.asarray(view.extra["bounds_lo"])
    hi = np.asarray(view.extra["bounds_hi"])
    world = lo + np.asarray(pick["centre"]) * (hi - lo)
    x, y = view.project(world[None, :])[0]
    r = max(4, int(view.size * 0.02))
    draw.ellipse([x - r, y - r, x + r, y + r], outline=(255, 0, 0), width=3)
    return np.asarray(picture)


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
    calls: int = 0
    stop_reason: str = "no_tool_call"
    rounds: list = field(default_factory=list)
    self_check: list = field(default_factory=list)
    geometry_changed: bool = False
    texture: str = "none"
    untextured_area_pct: float = 0.0
    note: str = ""
    located: list = field(default_factory=list)
    _views: dict | None = None
    _views_for: int = -1


def _views(run: Run, names=("front", "right", "three_quarter")):
    if run._views is None or run._views_for != id(run.current):
        run._views = {}
        run._views_for = id(run.current)
    missing = [n for n in names if n not in run._views]
    if missing:
        for v in render(run.current, missing, size=GROUND_SIZE, shading="lit"):
            v.extra["bounds_lo"] = run.current.bounds[0].tolist()
            v.extra["bounds_hi"] = run.current.bounds[1].tolist()
            run._views[v.name] = v
    return run._views


def _sheet_images(run: Run, mesh, label: str):
    views = render(mesh, list(VIEW_NAMES), size=GROUND_SIZE, shading="lit")
    for v in views:
        v.extra["bounds_lo"] = mesh.bounds[0].tolist()
        v.extra["bounds_hi"] = mesh.bounds[1].tolist()
    tiles = []
    for v in views:
        view_rgb = _draw_pick(v, run.pick) if (run.pick is not None and label == "after") else v.rgb
        v.rgb = view_rgb
        tiles.append(v)
    sheet = contact_sheet(tiles)
    if run.sheets is not None:
        run.sheets.mkdir(parents=True, exist_ok=True)
        sheet.save(run.sheets / f"{label}_sheet.png")
    return sheet


def _locate(run: Run, description: str) -> dict:
    if not run.vision:
        return {"ok": False, "error": "locate needs vision, which is off for this edit."}
    lo, hi = run.current.bounds
    extents = hi - lo
    hits = {}
    boxes = {}

    def ground(view_name: str):
        view = _views(run)[view_name]
        prompt = (f"Give the bounding box of {description} in this image as [x1, y1, x2, y2] "
                  "using 0-1000 normalised coordinates, where (0,0) is the top-left corner. "
                  "Reply with only the four numbers in square brackets.")
        reply = run.generator.generate(
            [{"role": "user", "content": prompt}], images=[Image.fromarray(view.rgb)])
        box = _grounding_box(reply)
        if box is None:
            return None
        px = [box[0] * view.size / 1000, box[1] * view.size / 1000,
              box[2] * view.size / 1000, box[3] * view.size / 1000]
        cx, cy = (px[0] + px[2]) / 2, (px[1] + px[3]) / 2
        centre = unproject(view, cx, cy)
        left = unproject(view, px[0], cy)
        right = unproject(view, px[2], cy)
        boxes[view_name] = {"box_1000": box, "view": view_name}
        if centre is None:
            return None
        width = 0.5 * float(np.linalg.norm(right - left)) if left is not None and right is not None \
            else 0.25 * float(np.max(extents))
        return {"centre": centre, "radius": width}

    for name in ("front", "right"):
        hit = ground(name)
        if hit is None:
            return {"ok": False, "error": f"could not find {description!r} in the rendered views."}
        hits[name] = hit

    agree = abs(hits["front"]["centre"][1] - hits["right"]["centre"][1]) <= 0.1 * extents[1]
    method = "front+right"
    if not agree:
        hit = ground("three_quarter")
        if hit is None:
            return {"ok": False, "error": f"the views disagree about {description!r}."}
        hits["three_quarter"] = hit
        method = "three_quarter"
    centre = np.array([
        hits["front"]["centre"][0],
        float(np.median([h["centre"][1] for h in hits.values()])),
        hits["right"]["centre"][2],
    ])
    radius_world = float(np.median([h["radius"] for h in hits.values()]))
    norm_centre = (centre - lo) / extents
    norm_radius = min(1.0, radius_world / float(np.max(extents)))
    record = {
        "description": description,
        "centre_normalised": [round(float(v), 4) for v in norm_centre],
        "radius_normalised": round(norm_radius, 4),
        "method": method,
        "boxes_1000": boxes,
    }
    run.located.append(record)
    if run.sheets is not None:
        run.sheets.mkdir(parents=True, exist_ok=True)
        (run.sheets / f"locate_{len(run.located)}.json").write_text(json.dumps(record, indent=2))
    return {"ok": True, "centre": [round(float(v), 4) for v in norm_centre],
            "radius": round(norm_radius, 4), "method": method}


def _execute(run: Run, name: str, arguments: dict) -> dict:
    if name == "locate":
        description = arguments.get("description")
        if not isinstance(description, str) or not description.strip():
            return {"ok": False, "error": "locate needs a \"description\" string."}
        return _locate(run, description.strip())
    try:
        result = apply(name, run.current, **arguments)
    except OpError as exc:
        return {"ok": False, "error": str(exc)}
    except TypeError as exc:
        return {"ok": False, "error": f"bad arguments for {name}: {exc}"}
    if result.changed:
        run.current = result.mesh
        run.geometry_changed = True
        if result.texture == "baked":
            run.texture = "baked"
        elif result.texture == "kept" and run.texture == "none":
            run.texture = "kept"
        run.untextured_area_pct = max(run.untextured_area_pct, result.untextured_area_pct)
    payload = {"ok": True, "summary": result.summary}
    if name == "describe":
        payload["data"] = result.data
    if result.texture == "baked":
        payload["texture"] = f"re-baked, {result.untextured_area_pct:.1f}% new plain colour"
    return payload


def _tool_loop(run: Run, messages: list) -> None:
    while True:
        if run.calls >= MAX_TOOL_CALLS:
            run.stop_reason = "max_tool_calls"
            return
        images = _sheet_list(run) if run.vision else ()
        reply = run.generator.generate(messages, tools=None, images=images)
        messages.append({"role": "assistant", "content": reply})
        items = parse_tool_calls(reply)
        if not items:
            run.note = _clean_reply(reply)
            run.stop_reason = "no_tool_call"
            return
        record = {"reply": _clean_reply(reply), "calls": []}
        for item in items:
            if run.calls >= MAX_TOOL_CALLS:
                run.stop_reason = "max_tool_calls"
                break
            run.calls += 1
            if "error" in item:
                payload = {"ok": False, "error": item["error"]}
                record["calls"].append({"error": item["error"]})
            else:
                payload = _execute(run, item["name"], item["arguments"])
                record["calls"].append({"name": item["name"], "arguments": item["arguments"],
                                        "ok": payload["ok"], "summary": payload.get("summary"),
                                        "error": payload.get("error")})
            messages.append({"role": "tool", "content": json.dumps(payload)})
        run.rounds.append(record)
        if run.stop_reason == "max_tool_calls":
            return


def _sheet_list(run: Run):
    if getattr(run, "_before_sheet", None) is None:
        run._before_sheet = _sheet_images(run, run.original, "before")
    current = contact_sheet(_views_tiles(run.current))
    return [run._before_sheet, current]


def _views_tiles(mesh):
    views = render(mesh, list(VIEW_NAMES), size=GROUND_SIZE, shading="lit")
    return views


def _self_check(run: Run, messages: list, round_no: int) -> str:
    before = run._before_sheet if getattr(run, "_before_sheet", None) else _sheet_images(
        run, run.original, "before")
    after = _sheet_images(run, run.current, f"after_{round_no}")
    prompt = (f"Does the after image satisfy: {run.instruction}? "
              "Reply YES, or NO: <what is wrong>.")
    reply = run.generator.generate([{"role": "user", "content": prompt}], images=[before, after])
    verdict = "YES" if reply.strip().upper().startswith("YES") else "NO"
    run.self_check.append({"round": round_no, "verdict": verdict, "reason": reply.strip()})
    return verdict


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
        verdict = _self_check(run, messages, 1)
        if verdict == "NO" and run.stop_reason != "max_tool_calls" and MAX_SELF_CHECK_ROUNDS > 1:
            messages.append({"role": "user",
                             "content": "The self-check says the change is not right: "
                                        f"{run.self_check[-1]['reason']} Correct it with the tools."})
            run.stop_reason = "no_tool_call"
            _tool_loop(run, messages)
            if run.geometry_changed:
                _self_check(run, messages, 2)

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
