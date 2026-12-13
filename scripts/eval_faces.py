"""Face-preservation eval for Make image: generate, measure, judge, score, and write a sheet.

Usage (stdlib only; it calls the three venvs itself):
  python3 scripts/eval_faces.py calibrate
  python3 scripts/eval_faces.py run --name baseline --set quick --configs standing
  python3 scripts/eval_faces.py run --name final --set full --configs standing
Outputs go to eval/out/<name>/ (git-ignored). Thresholds come from scripts/eval_faces.json.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import pathlib
import re
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "scripts" / "eval_faces.json").read_text())
OUT = ROOT / "eval" / "out"
PRIV = ROOT / "eval" / "private"
EVAL_PY = ROOT / ".eval-venv" / "bin" / "python"
LLM_PY = ROOT / ".llm-venv" / "bin" / "python"
MFLUX = ROOT / ".image-venv" / "bin" / "mflux-generate-flux2-edit"
MODEL_DIR = pathlib.Path.home() / "Library/Application Support/Pixal3D Studio/models/flux2-klein-4b-q4"
ONE_PERSON_QUESTION = "Is there exactly one person in this picture? Answer YES or NO."
LIMBS_QUESTION = "Does the person have a normal number of arms and legs? Answer YES or NO."
JUDGE_STYLE = {"photo": "PHOTO|DRAWN", "drawn": "DRAWN|PHOTO"}


def prompt_for(config_name: str, case: dict) -> str:
    template = CONFIG["prompts"][CONFIG["configs"][config_name]["prompt"]]
    return template.format(user=case["user"].strip().rstrip("."))


def generate(config_name: str, case: dict, seed: int, path: pathlib.Path) -> dict:
    refs = [str(PRIV / ref) for ref in CONFIG["configs"][config_name]["refs"]]
    width, height = CONFIG["size"]
    model_dir = pathlib.Path(CONFIG["configs"][config_name].get("model_dir", str(MODEL_DIR))).expanduser()
    command = [str(MFLUX), "--model", str(model_dir), "--prompt", prompt_for(config_name, case),
               "--width", str(width), "--height", str(height), "--steps", str(CONFIG["steps"]),
               "--seed", str(seed), "--low-ram", "--output", str(path), "--image-paths", *refs]
    path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    done = subprocess.run(["/usr/bin/time", "-l", *command], capture_output=True, text=True, timeout=900)
    seconds = time.time() - start
    rss = re.search(r"(\d+)\s+maximum resident set size", done.stderr)
    return {"ok": done.returncode == 0 and path.is_file(), "seconds": round(seconds, 1),
            "peak_rss_gb": round(int(rss.group(1)) / 1e9, 2) if rss else None,
            "error": None if done.returncode == 0 else done.stderr[-400:]}


def judge_items_for(run: str, outputs: list[dict]) -> list[dict]:
    items = []
    ref = str(PRIV / "me" / "ref1.jpg")
    for out in outputs:
        case = out["case"]
        key = out["key"]
        images = [ref, out["path"]]
        items.append({"id": f"{key}|identity", "images": images, "expect": "SCORE",
                      "question": json.loads((OUT / "calib" / "judge_manifest.json").read_text())[0]["question"]})
        items.append({"id": f"{key}|style", "images": [out["path"]], "expect": JUDGE_STYLE[case["style"]],
                      "question": "Is this picture a real photograph, or a drawn, rendered or illustrated image? "
                                  "Answer PHOTO or DRAWN."})
        items.append({"id": f"{key}|one_person", "images": [out["path"]], "expect": "YES|NO",
                      "question": ONE_PERSON_QUESTION})
        # Limbs and fingers are informational only: the 9B judge cannot count fingers reliably (see 05-RESULTS.md).
        items.append({"id": f"{key}|limbs", "images": [out["path"]], "expect": "YES|NO",
                      "question": LIMBS_QUESTION})
        if case["fullbody"]:
            items.append({"id": f"{key}|fullbody", "images": [out["path"]], "expect": "YES|NO",
                          "question": "Is the whole body visible, from head to feet? Answer YES or NO."})
        items.append({"id": f"{key}|question", "images": [out["path"]], "expect": "YES|NO",
                      "question": case["question"]})
    return items


def calibrate() -> None:
    subprocess.run([str(EVAL_PY), str(ROOT / "scripts" / "eval_faces_measure.py"), "--calibrate"], check=True)
    items = json.loads((OUT / "calib" / "judge_manifest.json").read_text())
    (OUT / "calib" / "judge_items.json").write_text(json.dumps(items, indent=2))
    subprocess.run([str(LLM_PY), str(ROOT / "scripts" / "eval_faces_judge.py"),
                    "--items", str(OUT / "calib" / "judge_items.json"),
                    "--out", str(OUT / "calib" / "judge_answers.json")], check=True)
    print("calibration written to", OUT / "calib")


def run(name: str, which: str, configs: list[str]) -> None:
    run_dir = OUT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    seeds = CONFIG["quick_seeds"] if which == "quick" else CONFIG["seeds"]
    cases = [c for c in CONFIG["cases"] if which == "full" or c["quick"]]
    outputs = []
    for config_name in configs:
        for case in cases:
            for seed in seeds:
                key = f"{config_name}/{case['id']}/{seed}"
                path = run_dir / "images" / config_name / f"c{case['id']}_s{seed}.png"
                info = generate(config_name, case, seed, path)
                print(key, info, flush=True)
                if info["ok"]:
                    outputs.append({"key": key, "config": config_name, "case": case, "seed": seed,
                                    "path": str(path), "ref": str(PRIV / "me" / "ref1.jpg"), **info})
    (run_dir / "manifest.json").write_text(json.dumps([{"key": o["key"], "path": o["path"], "ref": o["ref"]}
                                                       for o in outputs], indent=2))
    subprocess.run([str(EVAL_PY), str(ROOT / "scripts" / "eval_faces_measure.py"), "--run-dir", str(run_dir)],
                   check=True)
    items = judge_items_for(name, outputs)
    (run_dir / "judge_items.json").write_text(json.dumps(items, indent=2))
    subprocess.run([str(LLM_PY), str(ROOT / "scripts" / "eval_faces_judge.py"), "--items", str(run_dir / "judge_items.json"),
                    "--out", str(run_dir / "judge.json")], check=True)
    score(run_dir, outputs)


def score(run_dir: pathlib.Path, outputs: list[dict]) -> None:
    measures = json.loads((run_dir / "measures.json").read_text())
    judge = json.loads((run_dir / "judge.json").read_text())
    thr = CONFIG["thresholds"]
    rows = []
    for out in outputs:
        key = out["key"]
        m = measures[key]
        j = lambda part: judge.get(f"{key}|{part}", {}).get("parsed")
        checks = {}
        checks["identity"] = (j("identity") or 0) >= thr["judge_identity_min"]
        if out["case"]["type"] == "photo" and thr["arcface_photo"] is not None:
            checks["arcface"] = m["arcface"] is not None and m["arcface"] >= thr["arcface_photo"]
        checks["style"] = j("style") == ("PHOTO" if out["case"]["style"] == "photo" else "DRAWN")
        checks["one_person"] = j("one_person") == "YES"
        if out["case"]["fullbody"]:
            checks["fullbody"] = j("fullbody") == "YES"
        checks["question"] = j("question") == "YES"
        checks["background"] = m["background"]["top_fraction"] >= thr["background_fraction_min"]
        rows.append({**{k: out[k] for k in ("key", "config", "seed")}, "case": out["case"]["id"],
                     "arcface": m["arcface"], "judge_identity": j("identity"), "bg": m["background"]["top_fraction"],
                     "checks": checks, "pass": all(checks.values()), "seconds": out["seconds"],
                     "peak_rss_gb": out["peak_rss_gb"], "image": out["path"]})
    (run_dir / "results.json").write_text(json.dumps(rows, indent=2))
    cases = sorted({r["case"] for r in rows})
    print(f"\n{'case':>4} {'cfg':<16} {'seed':>4} {'arc':>6} {'judge':>5} {'bg':>5} pass  failed")
    for r in rows:
        failed = ",".join(k for k, v in r["checks"].items() if not v)
        arc = "-" if r["arcface"] is None else f"{r['arcface']:.2f}"
        print(f"{r['case']:>4} {r['config']:<16} {r['seed']:>4} {arc:>6} {str(r['judge_identity']):>5} "
              f"{r['bg']:.2f} {'PASS' if r['pass'] else 'fail'}  {failed}")
    passed = sum(r["pass"] for r in rows)
    print(f"\n{passed}/{len(rows)} outputs pass")
    write_sheet(run_dir, rows)


def write_sheet(run_dir: pathlib.Path, rows: list[dict]) -> None:
    ref = PRIV / "me" / "ref1.jpg"
    cells = [f'<figure><img src="{html.escape(str(ref))}"><figcaption>reference</figcaption></figure>']
    for r in rows:
        label = (f"case {r['case']} · {r['config']} · seed {r['seed']} · "
                 f"arc {'-' if r['arcface'] is None else round(r['arcface'], 2)} · judge {r['judge_identity']} · "
                 f"bg {round(r['bg'], 2)} · {'PASS' if r['pass'] else 'fail'}")
        cells.append(f'<figure><img src="{html.escape(r["image"])}"><figcaption>{html.escape(label)}</figcaption></figure>')
    page = ("<!doctype html><meta charset='utf-8'><title>Face eval</title><style>"
            "body{font:13px system-ui;background:#111;color:#eee;margin:16px}"
            ".g{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}"
            "img{width:100%;border-radius:6px}figcaption{margin-top:4px;color:#bbb}</style>"
            f"<h2>{html.escape(run_dir.name)}</h2><div class='g'>{''.join(cells)}</div>")
    (run_dir / "sheet.html").write_text(page)
    print("sheet:", run_dir / "sheet.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("calibrate")
    runner = sub.add_parser("run")
    runner.add_argument("--name", required=True)
    runner.add_argument("--set", choices=["quick", "full"], default="quick")
    runner.add_argument("--configs", nargs="+", default=["standing"])
    args = parser.parse_args()
    if args.cmd == "calibrate":
        calibrate()
    else:
        run(args.name, args.set, args.configs)
