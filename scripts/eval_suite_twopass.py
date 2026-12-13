"""Full two-pass run: klein 9B first pass, then face-restore second pass, on the given cases.

Usage: python3 scripts/eval_suite_twopass.py NAME CASE_IDS...   (e.g. 1 4 6 7 9 10 11)
"""
import json, pathlib, re, subprocess, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import eval_faces as E

PROMPT = ("Replace the face of the person in image 1 with the face of the person in image 2. "
          "Keep the same face as image 2: the same eyes, nose, mouth, face shape, hair and skin. "
          "Keep everything else in image 1 exactly as it is: the art style, pose, clothing, and the plain white background.")
name = sys.argv[1]
case_ids = [int(c) for c in sys.argv[2:]]
seed = 11
run_dir = E.OUT / name
first_dir = run_dir / "first_pass"
second_dir = run_dir / "images"
model = pathlib.Path(E.CONFIG["configs"]["klein9b_standing"]["model_dir"]).expanduser()
face = str(E.PRIV / "me" / "face1.jpg")
outputs = []
for cid in case_ids:
    case = next(c for c in E.CONFIG["cases"] if c["id"] == cid)
    first = first_dir / f"c{cid}_s{seed}.png"
    info1 = E.generate("klein9b_standing", case, seed, first)
    print("first", cid, info1, flush=True)
    if not info1["ok"]:
        continue
    second = second_dir / f"c{cid}_s{seed}.png"
    second.parent.mkdir(parents=True, exist_ok=True)
    command = [str(E.MFLUX), "--model", str(model), "--prompt", PROMPT, "--width", "768", "--height", "1024",
               "--steps", "4", "--seed", str(seed), "--low-ram", "--output", str(second),
               "--image-paths", str(first), face]
    start = time.time()
    done = subprocess.run(["/usr/bin/time", "-l", *command], capture_output=True, text=True, timeout=1500)
    rss = re.search(r"(\d+)\s+maximum resident set size", done.stderr)
    info2 = {"ok": done.returncode == 0 and second.is_file(), "seconds": round(time.time() - start + info1["seconds"], 1),
             "peak_rss_gb": round(int(rss.group(1)) / 1e9, 2) if rss else None}
    print("second", cid, info2, flush=True)
    if info2["ok"]:
        outputs.append({"key": f"twopass/{cid}/{seed}", "config": "twopass", "case": case, "seed": seed,
                        "path": str(second), "ref": str(E.PRIV / "me" / "ref1.jpg"), **info2})
run_dir.mkdir(parents=True, exist_ok=True)
(run_dir / "manifest.json").write_text(json.dumps([{"key": o["key"], "path": o["path"], "ref": o["ref"]} for o in outputs], indent=2))
subprocess.run([str(E.EVAL_PY), str(E.ROOT / "scripts" / "eval_faces_measure.py"), "--run-dir", str(run_dir)], check=True)
items = E.judge_items_for(name, outputs)
(run_dir / "judge_items.json").write_text(json.dumps(items, indent=2))
subprocess.run([str(E.LLM_PY), str(E.ROOT / "scripts" / "eval_faces_judge.py"), "--items", str(run_dir / "judge_items.json"),
                "--out", str(run_dir / "judge.json")], check=True)
E.score(run_dir, outputs)
