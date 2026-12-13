"""Re-measure saved outputs (ArcFace and background) and rescore each run. Uses saved judge answers; no regeneration."""
import json, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import eval_faces as E

for name in sys.argv[1:]:
    run_dir = E.OUT / name
    rows = json.loads((run_dir / "results.json").read_text())
    outputs = []
    for r in rows:
        case = next(c for c in E.CONFIG["cases"] if c["id"] == r["case"])
        outputs.append({"key": r["key"], "config": r["config"], "case": case, "seed": r["seed"], "path": r["image"],
                        "ref": str(E.PRIV / "me" / "ref1.jpg"), "seconds": r["seconds"], "peak_rss_gb": r["peak_rss_gb"]})
    (run_dir / "manifest.json").write_text(json.dumps([{"key": o["key"], "path": o["path"], "ref": o["ref"]} for o in outputs], indent=2))
    subprocess.run([str(E.EVAL_PY), str(E.ROOT / "scripts" / "eval_faces_measure.py"), "--run-dir", str(run_dir)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("==", name)
    E.score(run_dir, outputs)
