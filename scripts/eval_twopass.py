"""Two-pass face fix for stylised outputs: pass 2 edits the styled image with the face crop. Stdlib + eval scripts."""
import json, pathlib, subprocess, sys, time, re
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import eval_faces as E

NAME = sys.argv[1] if len(sys.argv) > 1 else "twopass-klein9b"
SRC_RUN = sys.argv[2] if len(sys.argv) > 2 else "klein9b-quick"
SRC_CONFIG = sys.argv[3] if len(sys.argv) > 3 else "klein9b_standing"
# Second-pass model: the 9B folder by default; pass "4b" as the fourth argument for the 4B model.
MODEL = E.MODEL_DIR if (len(sys.argv) > 4 and sys.argv[4] == "4b") else pathlib.Path(E.CONFIG["configs"]["klein9b_standing"]["model_dir"]).expanduser()
PROMPT = ("Replace the face of the person in image 1 with the face of the person in image 2. "
          "Keep the same face as image 2: the same eyes, nose, mouth, face shape, hair and skin. "
          "Keep everything else in image 1 exactly as it is: the art style, pose, clothing, and the plain white background.")

src_rows = json.loads((E.OUT / SRC_RUN / "results.json").read_text())
stylised = [r for r in src_rows if r["case"] in (2, 8, 12) and r["config"] == SRC_CONFIG]
run_dir = E.OUT / NAME
run_dir.mkdir(parents=True, exist_ok=True)
outputs = []
for row in stylised:
    case = next(c for c in E.CONFIG["cases"] if c["id"] == row["case"])
    path = run_dir / "images" / f"c{row['case']}_s{row['seed']}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    face = str(E.PRIV / "me" / "face1.jpg")
    command = [str(E.MFLUX), "--model", str(MODEL), "--prompt", PROMPT, "--width", "768", "--height", "1024",
               "--steps", "4", "--seed", str(row["seed"]), "--low-ram", "--output", str(path),
               "--image-paths", row["image"], face]
    start = time.time()
    done = subprocess.run(["/usr/bin/time", "-l", *command], capture_output=True, text=True, timeout=1200)
    rss = re.search(r"(\d+)\s+maximum resident set size", done.stderr)
    info = {"ok": done.returncode == 0 and path.is_file(), "seconds": round(time.time() - start, 1),
            "peak_rss_gb": round(int(rss.group(1)) / 1e9, 2) if rss else None}
    print(row["key"], info, flush=True)
    if info["ok"]:
        outputs.append({"key": f"twopass/{case['id']}/{row['seed']}", "config": "twopass", "case": case,
                        "seed": row["seed"], "path": str(path), "ref": str(E.PRIV / "me" / "ref1.jpg"), **info})
(run_dir / "manifest.json").write_text(json.dumps([{"key": o["key"], "path": o["path"], "ref": o["ref"]} for o in outputs], indent=2))
E.subprocess.run([str(E.EVAL_PY), str(E.ROOT / "scripts" / "eval_faces_measure.py"), "--run-dir", str(run_dir)], check=True)
(run_dir / "judge_items.json").write_text(json.dumps(E.judge_items_for(NAME, outputs), indent=2))
E.subprocess.run([str(E.LLM_PY), str(E.ROOT / "scripts" / "eval_faces_judge.py"), "--items", str(run_dir / "judge_items.json"),
                  "--out", str(run_dir / "judge.json")], check=True)
E.score(run_dir, outputs)
