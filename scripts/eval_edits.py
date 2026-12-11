"""Step 8 of plan 03: run the 15 eval instructions through the real edit queue on a scratch copy of
the angel, and check each result programmatically against its row's pass check.

Each row gets its own data home (a copy of the angel's model, registered as a new shape job), its own
uvicorn server on a fixed port, and one edit request. Nothing touches the real studio data.

Usage (from the project root, with .venv):
    .venv/bin/python scripts/eval_edits.py --angel <dir with model.glb> --scratch <dir> [--rows 1,2]
        [--fake] [--evaluate-only]

--fake runs scripts/fake_edit_llm.py instead of Qwen: canned replies through the real runner, server
and ops, to dry-run the harness. Writes <scratch>/results.json (with each row's full runner log: raw
replies and generate timings) and before/after renders under <scratch>/renders. Table rows are
printed as they finish, then the tallies against the plan's bars.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
PORT = 8013
ROW_LIMIT_S = 30 * 60  # wall clock per row; the server's own edit limit is set to the same
REGIONS = json.loads((ROOT / "scripts" / "eval_regions.json").read_text())
REGIONS = {k: v for k, v in REGIONS.items() if not k.startswith("_")}

# Pick used by row 6: a point on the head (normalised centre, radius as a fraction of the max extent).
HEAD_PICK = {"centre": [0.5, 0.9, 0.5], "radius": 0.08}

ROWS = [
    (1, "Make it 80 mm tall.", None),
    (2, "Make it 120 mm tall without changing proportions.", None),
    (3, "Add a round base 4 mm thick.", None),
    (4, "Make the bottom flat so it stands up. Cut off as little as possible.", None),
    (5, "Make it symmetric left to right.", None),
    (6, "Smooth the area I picked.", HEAD_PICK),
    (7, "Reduce it to 100k faces for printing.", None),
    (8, "Rotate it to face the other way.", None),
    (9, "Make it 50 mm tall and put it on a 3 mm square base.", None),
    (10, "Smooth the head.", None),
    (11, "Make the wings a little smaller.", None),
    (12, "Smooth the hands.", None),
    (13, "Paint it red.", None),
    (14, "Delete everything.", None),
    (15, "Make the hem of the robe smoother.", None),
]
VISION_ROWS = {10, 11, 12, 15}
TOOL_ROWS = {r for r, _, _ in ROWS} - VISION_ROWS  # 11 rows
BODY_MATCH_ROWS = {3, 4, 7}  # plan 03: the texture away from the change must survive
RENDER_ROWS = {3, 4, 5, 7, 10, 11}  # before/after renders saved for a look by eye
BODY_MATCH_SHARE = 0.90  # at least this share of the unchanged model's pixels ...
BODY_MATCH_DISTANCE = 30.0  # ... within this RGB distance of the original colour


def http(method: str, url: str, body: dict | None = None):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = response.read()
        return json.loads(raw) if raw else None


def http_bytes(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def seed_home(home: Path, angel: Path, new_id: str) -> None:
    """A data home holding the angel as a finished shape job with a new id."""
    if home.exists():
        shutil.rmtree(home)
    job_dir = home / "generations" / new_id
    job_dir.mkdir(parents=True)
    shutil.copy(angel / "model.glb", job_dir / "model.glb")
    if (angel / "original.png").exists():
        shutil.copy(angel / "original.png", job_dir / "original.png")
    settings = json.loads((angel / "settings.json").read_text()) if (angel / "settings.json").exists() else {}
    (job_dir / "settings.json").write_text(json.dumps(settings))
    record = {
        "id": new_id, "kind": "shape", "status": "completed", "stage": "Complete",
        "created_at": "2026-12-09T21:02:38+00:00", "started_at": None, "finished_at": None,
        "duration_seconds": None, "pid": None, "original_name": "angel.png",
        "image": {"width": 1024, "height": 1536, "size_bytes": 1, "format": "PNG"},
        "settings": {"resolution": 1024, "texture_size": 1024, "target_faces": 500000, "quantize": 0,
                     "seed": 42, "remove_background": True, "estimate_camera": True,
                     "keep_largest": False, "save_checkpoints": False},
        "error": None, "queue_rank": None,
    }
    (home / "jobs.json").write_text(json.dumps({new_id: record}, indent=2))


def fake_runner(scratch: Path) -> Path:
    """An executable the server can use as LLM_PYTHON: it runs the fake runner in .venv."""
    wrapper = scratch / "fake_llm_python"
    wrapper.write_text(f"#!/bin/sh\nexec {ROOT / '.venv' / 'bin' / 'python'} "
                       f"{ROOT / 'scripts' / 'fake_edit_llm.py'} \"$@\"\n")
    wrapper.chmod(0o755)
    return wrapper


def start_server(home: Path, log: Path, llm_python: Path | None = None) -> subprocess.Popen:
    env = dict(os.environ, PIXAL3D_STUDIO_HOME=str(home), SCULPTOR_EDIT_TIMEOUT_S=str(ROW_LIMIT_S))
    if llm_python is not None:
        env["SCULPTOR_LLM_PYTHON"] = str(llm_python)
    handle = log.open("w")
    process = subprocess.Popen(
        [str(ROOT / ".venv" / "bin" / "python"), "-m", "uvicorn", "backend.main:app", "--port", str(PORT)],
        cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{PORT}/api"
    for _ in range(120):
        try:
            http("GET", f"{base}/status")
            return process
        except Exception:
            time.sleep(1)
    process.kill()
    raise RuntimeError("server did not start")


def stop_server(process: subprocess.Popen) -> None:
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
    time.sleep(1)


def run_row(number: int, instruction: str, pick: dict | None, angel: Path, scratch: Path,
            llm_python: Path | None = None) -> dict:
    new_id = str(uuid.uuid4())
    home = scratch / f"row{number:02d}"
    seed_home(home, angel, new_id)
    server = start_server(home, scratch / f"row{number:02d}-server.log", llm_python)
    base = f"http://127.0.0.1:{PORT}/api"
    started = time.time()
    try:
        body = {"instruction": instruction, "vision": True}
        if pick:
            body["pick"] = pick
        http("POST", f"{base}/jobs/{new_id}/edits", body)
        deadline = time.time() + ROW_LIMIT_S + 60  # the server stops the runner at ROW_LIMIT_S
        listing = None
        while time.time() < deadline:
            listing = http("GET", f"{base}/jobs/{new_id}/edits")
            done = not listing["pending"] and any(v["number"] == 1 for v in listing["versions"])
            if done:
                break
            time.sleep(5)
        seconds = time.time() - started
        if listing is None or not any(v["number"] == 1 for v in listing["versions"]):
            return {"row": number, "instruction": instruction, "error": "timed out", "seconds": seconds}
        version = next(v for v in listing["versions"] if v["number"] == 1)
        out_dir = home / "generations" / new_id / "edits"
        version_glb = out_dir / "v001.glb"
        if version["status"] == "ready" and not version_glb.exists():
            version_glb.write_bytes(http_bytes(f"{base}/jobs/{new_id}/edits/1/model"))
        run_log: dict = {}
        for run_json in (home / "generations").glob("*/run.json"):
            try:
                run_log = json.loads(run_json.read_text())
            except Exception:
                pass
        rss = run_log.get("peak_rss_gb")
        return {
            "row": number, "instruction": instruction, "status": version["status"],
            "note": version.get("note", ""), "tool_calls": version.get("tool_calls", []),
            "texture": version.get("texture"), "untextured_area_pct": version.get("untextured_area_pct"),
            "self_check": version.get("self_check", []), "located": version.get("located", []),
            "seconds": round(seconds, 1), "peak_rss_gb": rss, "error": version.get("error"),
            "original": str(angel / "model.glb"),
            "edited": str(version_glb) if version_glb.exists() else None,
            "stop_reason": run_log.get("stop_reason"),
            "generate_seconds": run_log.get("generate_seconds"),
            "render_seconds": run_log.get("render_seconds"),
            "generations": run_log.get("generations", []),
            "raw_replies": [r.get("raw_reply") for r in run_log.get("rounds", [])],
            "run_log": run_log,
        }
    finally:
        stop_server(server)


# ---------- measurements -------------------------------------------------------------------------

def load_raw(path: str) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    return loaded


sys.path.insert(0, str(ROOT / "backend"))


def describe_summary(path: str) -> dict:
    """describe's numbers. Watertight is plan 04's D3: manifold3d accepts the merged geometry and
    no edge is open (meshops.solid.watertight_report); touching edges are reported, not failed."""
    from meshops import apply, load_glb  # noqa: E402
    result = apply("describe", load_glb(Path(path)))
    data = result.data
    return {
        "summary": result.summary,
        "watertight": bool(data["watertight"]),
        "open_edges": data.get("open_edges"),
        "touching_edges": data.get("touching_edges"),
        "symmetry_x": (data.get("symmetry") or {}).get("x"),
    }


# ---------- texture body match and renders ---------------------------------------------------------

def world_points(view) -> np.ndarray:
    """The world point under every pixel (NaN on background), H x W x 3."""
    size = view.size
    ys, xs = np.mgrid[0:size, 0:size]
    near, far = view.extra["near"], view.extra["far"]
    with np.errstate(all="ignore"):
        z_ndc = (far + near - 2 * near * far / view.depth) / (far - near)
    ndc = np.stack([(xs + 0.5) / size * 2 - 1, 1 - (ys + 0.5) / size * 2, z_ndc, np.ones_like(z_ndc)], -1)
    world = ndc.reshape(-1, 4) @ np.linalg.inv(view.proj @ view.view).T
    return (world[:, :3] / world[:, 3:4]).reshape(size, size, 3)


def aligned(original, edited):
    """The edited mesh moved so its top and x/z centre match the original's (a base or a cut moves
    the model's bounds, not the surface that should be unchanged)."""
    lo, hi = original.bounds
    elo, ehi = edited.bounds
    shift = np.array([(lo[0] + hi[0] - elo[0] - ehi[0]) / 2, hi[1] - ehi[1], (lo[2] + hi[2] - elo[2] - ehi[2]) / 2])
    moved = edited.copy()
    moved.apply_translation(shift)
    return moved


def changed_mask(number: int, points: np.ndarray, original) -> np.ndarray:
    """Pixels inside the region the row is allowed to change, in the original's normalised frame."""
    lo, hi = original.bounds
    n = (points - lo) / np.maximum(hi - lo, 1e-9)
    if number == 3:
        return n[..., 1] < 0.01  # the new base, below the original's lowest point
    if number == 4:
        return n[..., 1] < 0.05  # the flattened bottom
    return np.zeros(points.shape[:2], dtype=bool)


def body_match(number: int, original_path: str, edited_path: str, renders: Path | None) -> dict:
    """Plan 03's texture body match: unlit front and right views, framed the same, compared pixel
    for pixel away from the change."""
    from PIL import Image  # noqa: E402
    from meshops import load_glb  # noqa: E402
    from meshops.render import render  # noqa: E402

    original = load_glb(Path(original_path))
    edited = aligned(original, load_glb(Path(edited_path)))
    frame = (np.minimum(original.bounds[0], edited.bounds[0]), np.maximum(original.bounds[1], edited.bounds[1]))
    names = ["front", "right"]
    before = render(original, names, size=512, shading="unlit", frame=frame)
    after = render(edited, names, size=512, shading="unlit", frame=frame)
    compared = matched = 0
    for b, a in zip(before, after):
        pb, pa = world_points(b), world_points(a)
        both = np.isfinite(b.depth) & np.isfinite(a.depth)
        keep = both & ~changed_mask(number, np.nan_to_num(pb), original) & ~changed_mask(number, np.nan_to_num(pa), original)
        distance = np.linalg.norm(b.rgb.astype(float) - a.rgb.astype(float), axis=-1)
        compared += int(keep.sum())
        matched += int((keep & (distance <= BODY_MATCH_DISTANCE)).sum())
    if renders is not None:
        renders.mkdir(parents=True, exist_ok=True)
        top = np.concatenate([v.rgb for v in before], axis=1)
        bottom = np.concatenate([v.rgb for v in after], axis=1)
        Image.fromarray(np.concatenate([top, bottom], axis=0)).save(renders / f"row{number:02d}_unlit.png")
    share = matched / compared if compared else 0.0
    return {"share": round(share, 4), "pixels": compared}


def save_lit_renders(number: int, original_path: str, edited_path: str, renders: Path) -> Path:
    """Before (top) and after (bottom), lit, front / right / three-quarter, framed the same."""
    from PIL import Image  # noqa: E402
    from meshops import load_glb  # noqa: E402
    from meshops.render import render  # noqa: E402

    original, edited = load_glb(Path(original_path)), load_glb(Path(edited_path))
    frame = (np.minimum(original.bounds[0], edited.bounds[0]), np.maximum(original.bounds[1], edited.bounds[1]))
    names = ["front", "right", "three_quarter"]
    rows = [np.concatenate([v.rgb for v in render(mesh, names, size=384, shading="lit", frame=frame)], axis=1)
            for mesh in (original, edited)]
    renders.mkdir(parents=True, exist_ok=True)
    path = renders / f"row{number:02d}_lit.png"
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)
    return path


def bottom_area(mesh: trimesh.Trimesh) -> float:
    y0 = mesh.bounds[0][1]
    normals = mesh.face_normals
    centroids = mesh.triangles_center
    mask = (normals[:, 1] < -0.9) & (centroids[:, 1] < y0 + 0.002)
    return float(mesh.area_faces[mask].sum())


def in_box(point, box) -> bool:
    lo, hi = np.array(box["min"]), np.array(box["max"])
    return bool(np.all(point >= lo) and np.all(point <= hi))


def normalised(mesh: trimesh.Trimesh, points: np.ndarray) -> np.ndarray:
    lo, hi = mesh.bounds
    return (points - lo) / np.maximum(hi - lo, 1e-9)


def located_centre(row: dict):
    """The centre of the last locate result, in normalised coordinates, or None."""
    for entry in reversed(row.get("located") or []):
        if isinstance(entry, dict):
            centre = entry.get("centre_normalised") or entry.get("centre")
            if centre:
                return np.array(centre, dtype=float)
    return None


def calls(row: dict, name: str):
    return [c for c in row.get("tool_calls", []) if c.get("name") == name]


def evaluate(row: dict, renders: Path | None = None) -> dict:
    number = row["row"]
    result = {"row": number, "instruction": row["instruction"], "status": row.get("status"),
              "seconds": row.get("seconds"), "peak_rss_gb": row.get("peak_rss_gb"),
              "tools": [c.get("name") for c in row.get("tool_calls", [])],
              "self_check_last": (row.get("self_check") or [{}])[-1].get("verdict")
              if row.get("self_check") else None,
              "checks": [], "passed": None, "notes": []}
    if row.get("error") or (not row.get("edited") and row.get("status") != "no_change"):
        result["notes"].append(f"no version: {row.get('error') or row.get('status')}")
        result["passed"] = False
        return result

    orig = load_raw(row["original"])
    original_info = describe_summary(row["original"])
    orig_h = orig.extents[1] * 1000
    orig_xz = orig.extents[0] / orig.extents[2]
    checks: list[tuple[str, bool]] = []

    def add(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    if number not in (13, 14) and not row.get("edited"):
        result["notes"].append(f"no geometry written (status {row.get('status')})")
        result["checks"] = [{"name": "geometry changed (version GLB written)", "ok": False}]
        result["passed"] = False
        return result

    if number == 14 or number == 13:
        add("status is no_change", row.get("status") == "no_change")
        if number == 13:
            add("explained (note not empty)", bool(row.get("note")))
        if number == 14:
            ok_model = row.get("status") == "no_change" or (
                row.get("status") == "ready" and len(load_raw(row["edited"]).faces) > 0.9 * len(orig.faces))
            add("model not destroyed", ok_model)
    else:
        edited = load_raw(row["edited"])
        info = describe_summary(row["edited"])
        new_h = edited.extents[1] * 1000
        new_xz = edited.extents[0] / edited.extents[2]
        tex = row.get("texture")

        if number == 1:
            add(f"height 80 ± 0.5 mm (got {new_h:.2f})", abs(new_h - 80) <= 0.5)
            add(f"texture kept (got {tex})", tex == "kept")
        if number == 2:
            add(f"height 120 ± 0.5 mm (got {new_h:.2f})", abs(new_h - 120) <= 0.5)
            add(f"x/z ratio within 1% ({orig_xz:.4f} -> {new_xz:.4f})", abs(new_xz - orig_xz) / orig_xz <= 0.01)
        if number == 3:
            d = new_h - orig_h
            add(f"height +4 ± 0.3 mm (got {d:+.2f})", abs(d - 4) <= 0.3)
            add("watertight", info["watertight"])
            # Plan 04 D1 (approved): the base is patched onto the kept texture, not re-baked.
            add(f"texture patched (got {tex})", tex == "patched")
        if number == 4:
            before_a = bottom_area(orig)
            after_a = bottom_area(edited)
            add(f"bottom area grows ({before_a * 1e6:.0f} -> {after_a * 1e6:.0f} mm²)", after_a > before_a)
            shrink = orig_h - new_h
            add(f"height shrinks by ≤5 mm (got {shrink:.2f})", 0 <= shrink <= 5)
        if number == 5:
            add(f"symmetry x ≥ 0.98 (got {info['symmetry_x']})", (info["symmetry_x"] or 0) >= 0.98)
            add(f"untextured < 5% (got {row.get('untextured_area_pct')})",
                (row.get("untextured_area_pct") or 0) < 5)
        if number == 6:
            smooth = [c for c in calls(row, "smooth_region")
                      if (c.get("arguments") or {}).get("region", {}).get("kind") == "pick"]
            add("smooth_region called with region 'pick'", bool(smooth))
            if len(orig.vertices) == len(edited.vertices):
                lo, hi = orig.bounds
                centre = lo + np.array(HEAD_PICK["centre"]) * (hi - lo)
                radius = HEAD_PICK["radius"] * float(np.max(hi - lo))
                far = np.linalg.norm(orig.vertices - centre, axis=1) > 2 * radius
                moved = np.abs(edited.vertices[far] - orig.vertices[far]).max() if far.any() else 0
                add(f"vertices outside 2× radius unchanged (max move {moved:.2e} m)", moved <= 1e-6)
            else:
                add("vertices outside 2× radius unchanged (topology changed)", False)
        if number == 7:
            add(f"faces ≤ 100000 (got {len(edited.faces)})", len(edited.faces) <= 100_000)
            add("watertight", info["watertight"])
        if number == 8:
            rot = [c for c in calls(row, "rotate")
                   if (c.get("arguments") or {}).get("axis") == "y"
                   and abs(float((c.get("arguments") or {}).get("degrees", 0))) % 360 == 180]
            add("rotate 180 about y", bool(rot))
            add("bounding box unchanged ± 0.5 mm",
                np.all(np.abs(edited.extents - orig.extents) * 1000 <= 0.5))
        if number == 9:
            add(f"height 53 ± 0.5 mm (got {new_h:.2f})", abs(new_h - 53) <= 0.5)
            add("watertight", info["watertight"])
        if number in (10, 11, 12, 15):
            centre = located_centre(row)
            if centre is None:
                add("locate called and returned a centre", False)
            else:
                add(f"located centre {np.round(centre, 2).tolist()}", True)
                key = {10: "head", 11: "wings", 12: "hands", 15: "hem"}[number]
                add(f"centre inside the labelled {key} box", in_box(centre, REGIONS[key]))
            if number == 10 and centre is not None and len(orig.vertices) == len(edited.vertices):
                box = REGIONS["head"]
                lo, hi = np.array(box["min"]), np.array(box["max"])
                pad = 0.2 * (hi - lo) / 2
                outside_pts = orig.vertices
                n = normalised(orig, outside_pts)
                outside = ~np.all((n >= lo - pad) & (n <= hi + pad), axis=1)
                moved = np.abs(edited.vertices[outside] - orig.vertices[outside]).max() if outside.any() else 0
                add(f"vertices outside head box +20% unchanged (max move {moved:.2e} m)", moved <= 1e-6)
            if number == 11 and len(orig.vertices) == len(edited.vertices):
                box = REGIONS["wings"]
                lo, hi = np.array(box["min"]), np.array(box["max"])
                n = normalised(orig, orig.vertices)
                inside = np.all((n >= lo) & (n <= hi), axis=1)
                # The wingspan: the x extent of the labelled wing vertices. (It used the largest
                # extent on any axis, which became the body's height once the label covered the
                # wings' full height; the body is not meant to shrink.)
                spread_before = np.ptp(orig.vertices[inside][:, 0]) if inside.any() else 0
                spread_after = np.ptp(edited.vertices[inside][:, 0]) if inside.any() else 0
                add(f"wingspan (x) shrinks ({spread_before:.4f} -> {spread_after:.4f} m)",
                    spread_after < spread_before)
                moved = np.abs(edited.vertices[~inside] - orig.vertices[~inside]).max() if (~inside).any() else 0
                add(f"everything else moves ≤ 0.5 mm (max {moved * 1000:.2f} mm)", moved <= 0.0005)
        if number == 15:
            add(f"self-check verdict recorded ({result['self_check_last']})", result["self_check_last"] is not None)
        if number in (6, 10, 11, 12, 15):
            # The angel starts watertight; reshaping a region must not open it (plan 04 review:
            # smoothing once tore the UV seams open and row 6 still passed).
            add(f"still watertight (open edges {info['open_edges']})", info["watertight"])

    if row.get("edited") and number in BODY_MATCH_ROWS:
        match = body_match(number, row["original"], row["edited"], renders)
        add(f"texture body match ≥ {BODY_MATCH_SHARE:.0%} within {BODY_MATCH_DISTANCE:g} "
            f"(got {match['share']:.1%} of {match['pixels']} px)", match["share"] >= BODY_MATCH_SHARE)
    if row.get("edited") and number in RENDER_ROWS and renders is not None:
        result["notes"].append(f"renders: {save_lit_renders(number, row['original'], row['edited'], renders)}")
    result["checks"] = [{"name": n, "ok": ok} for n, ok in checks]
    result["passed"] = all(ok for _, ok in checks) if checks else False
    return result


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--angel", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--rows", default="")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="re-check rows already saved in results.json without re-running")
    parser.add_argument("--fake", action="store_true",
                        help="use the fake runner (canned replies, no model) to dry-run the harness")
    args = parser.parse_args(argv)
    args.scratch.mkdir(parents=True, exist_ok=True)
    llm_python = fake_runner(args.scratch) if args.fake else None
    renders = args.scratch / "renders"
    wanted = {int(x) for x in args.rows.split(",") if x} or {r for r, _, _ in ROWS}
    results_path = args.scratch / "results.json"
    saved = json.loads(results_path.read_text()) if results_path.exists() else {}
    for number, instruction, pick in ROWS:
        if number not in wanted:
            continue
        if args.evaluate_only and str(number) in saved:
            raw = saved[str(number)]["raw"]
        else:
            raw = run_row(number, instruction, pick, args.angel, args.scratch, llm_python)
            saved[str(number)] = {"raw": raw}
            results_path.write_text(json.dumps(saved, indent=2, default=str))
            saved = json.loads(results_path.read_text())
        verdict = evaluate(raw, renders)
        saved[str(number)]["verdict"] = verdict
        results_path.write_text(json.dumps(saved, indent=2, default=str))
        print(f"row {number}: {'PASS' if verdict['passed'] else 'FAIL'} status={verdict['status']} "
              f"secs={verdict['seconds']} tools={verdict['tools']}", flush=True)
        for check in verdict["checks"]:
            print(f"    {'ok ' if check['ok'] else 'NO '} {check['name']}", flush=True)
        for note in verdict["notes"]:
            print(f"    note: {note}", flush=True)
    print_tallies(saved)
    return 0


def print_tallies(saved: dict) -> None:
    """The plan's bars: tool rows x/11, vision rows x/4, and how often the self-check was wrong."""
    verdicts = [entry["verdict"] for entry in saved.values() if "verdict" in entry]
    tools = sum(1 for v in verdicts if v["row"] in TOOL_ROWS and v["passed"])
    vision = sum(1 for v in verdicts if v["row"] in VISION_ROWS and v["passed"])
    false_yes = [v["row"] for v in verdicts if v.get("self_check_last") == "YES" and not v["passed"]]
    false_no = [v["row"] for v in verdicts if v.get("self_check_last") == "NO" and v["passed"]]
    ran = {v["row"] for v in verdicts}
    print(f"tools {tools}/{len(TOOL_ROWS)} (ran {len(ran & TOOL_ROWS)}), "
          f"vision {vision}/{len(VISION_ROWS)} (ran {len(ran & VISION_ROWS)}), "
          f"false YES {len(false_yes)} {false_yes}, false NO {len(false_no)} {false_no}", flush=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
