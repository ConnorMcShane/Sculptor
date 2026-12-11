"""Step 8 of plan 03: run the 15 eval instructions through the real edit queue on a scratch copy of
the angel, and check each result programmatically against its row's pass check.

Each row gets its own data home (a copy of the angel's model, registered as a new shape job), its own
uvicorn server on a fixed port, and one edit request. Nothing touches the real studio data.

Usage (from the project root, with .venv):
    .venv/bin/python scripts/eval_edits.py --angel <dir with model.glb> --scratch <dir> [--rows 1,2]

Writes <scratch>/results.json. Table rows are printed as they finish.
"""
from __future__ import annotations

import argparse
import json
import os
import re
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
BODY_MATCH_ROWS = {3, 4, 7}  # texture body match: not implemented in this harness, reported as not measured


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


def start_server(home: Path, log: Path) -> subprocess.Popen:
    env = dict(os.environ, PIXAL3D_STUDIO_HOME=str(home))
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


def run_row(number: int, instruction: str, pick: dict | None, angel: Path, scratch: Path) -> dict:
    new_id = str(uuid.uuid4())
    home = scratch / f"row{number:02d}"
    seed_home(home, angel, new_id)
    server = start_server(home, scratch / f"row{number:02d}-server.log")
    base = f"http://127.0.0.1:{PORT}/api"
    started = time.time()
    try:
        body = {"instruction": instruction, "vision": True}
        if pick:
            body["pick"] = pick
        http("POST", f"{base}/jobs/{new_id}/edits", body)
        deadline = time.time() + 45 * 60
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
            http_bytes(f"{base}/jobs/{new_id}/edits/1/model")  # ensure the endpoint serves it
            (out_dir / "v001.glb").write_bytes(http_bytes(f"{base}/jobs/{new_id}/edits/1/model"))
        rss = None
        for run_json in (home / "generations").glob("*/run.json"):
            try:
                rss = json.loads(run_json.read_text()).get("peak_rss_gb", rss)
            except Exception:
                pass
        return {
            "row": number, "instruction": instruction, "status": version["status"],
            "note": version.get("note", ""), "tool_calls": version.get("tool_calls", []),
            "texture": version.get("texture"), "untextured_area_pct": version.get("untextured_area_pct"),
            "self_check": version.get("self_check", []), "located": version.get("located", []),
            "seconds": round(seconds, 1), "peak_rss_gb": rss, "error": version.get("error"),
            "original": str(angel / "model.glb"),
            "edited": str(version_glb) if version_glb.exists() else None,
        }
    finally:
        stop_server(server)


# ---------- measurements -------------------------------------------------------------------------

def load_raw(path: str) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force="mesh", process=False)
    return loaded


def describe_summary(path: str) -> dict:
    sys.path.insert(0, str(ROOT / "backend"))
    from meshops import io as meshio  # noqa: E402
    from meshops import ops  # noqa: E402
    mesh = meshio.load_glb(Path(path))
    summary = ops.apply("describe", mesh).summary
    sym = re.search(r"symmetry x ([0-9.]+)", summary)
    return {
        "summary": summary,
        "watertight": "watertight" in summary and "not watertight" not in summary,
        "symmetry_x": float(sym.group(1)) if sym else None,
    }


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


def evaluate(row: dict) -> dict:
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
            add(f"texture baked (got {tex})", tex == "baked")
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
                spread_before = np.ptp(orig.vertices[inside], axis=0).max() if inside.any() else 0
                spread_after = np.ptp(edited.vertices[inside], axis=0).max() if inside.any() else 0
                add(f"wings spread shrinks ({spread_before:.4f} -> {spread_after:.4f} m)",
                    spread_after < spread_before)
                moved = np.abs(edited.vertices[~inside] - orig.vertices[~inside]).max() if (~inside).any() else 0
                add(f"everything else moves ≤ 0.5 mm (max {moved * 1000:.2f} mm)", moved <= 0.0005)
        if number == 15:
            add(f"self-check verdict recorded ({result['self_check_last']})", result["self_check_last"] is not None)

    result["checks"] = [{"name": n, "ok": ok} for n, ok in checks]
    if number in BODY_MATCH_ROWS:
        result["notes"].append("texture body match not measured by this harness")
    result["passed"] = all(ok for _, ok in checks) if checks else False
    return result


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--angel", required=True, type=Path)
    parser.add_argument("--scratch", required=True, type=Path)
    parser.add_argument("--rows", default="")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="re-check rows already saved in results.json without re-running")
    args = parser.parse_args(argv)
    args.scratch.mkdir(parents=True, exist_ok=True)
    wanted = {int(x) for x in args.rows.split(",") if x} or {r for r, _, _ in ROWS}
    results_path = args.scratch / "results.json"
    saved = json.loads(results_path.read_text()) if results_path.exists() else {}
    for number, instruction, pick in ROWS:
        if number not in wanted:
            continue
        if args.evaluate_only and str(number) in saved:
            raw = saved[str(number)]["raw"]
        else:
            raw = run_row(number, instruction, pick, args.angel, args.scratch)
            saved[str(number)] = {"raw": raw}
            results_path.write_text(json.dumps(saved, indent=2, default=str))
            saved = json.loads(results_path.read_text())
        verdict = evaluate(raw)
        saved[str(number)]["verdict"] = verdict
        results_path.write_text(json.dumps(saved, indent=2, default=str))
        print(f"row {number}: {'PASS' if verdict['passed'] else 'FAIL'} status={verdict['status']} "
              f"secs={verdict['seconds']} tools={verdict['tools']}", flush=True)
        for check in verdict["checks"]:
            print(f"    {'ok ' if check['ok'] else 'NO '} {check['name']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
