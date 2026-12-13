"""Re-judge saved outputs with the split one-person and limbs questions, then rescore. No regeneration."""
import json, pathlib, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import eval_faces as E

runs = sys.argv[1:]
for name in runs:
    run_dir = E.OUT / name
    rows = json.loads((run_dir / "results.json").read_text())
    outputs = []
    items = []
    for r in rows:
        case = next(c for c in E.CONFIG["cases"] if c["id"] == r["case"])
        outputs.append({"key": r["key"], "config": r["config"], "case": case, "seed": r["seed"], "path": r["image"],
                        "ref": str(E.PRIV / "me" / "ref1.jpg"), "seconds": r["seconds"], "peak_rss_gb": r["peak_rss_gb"]})
        items.append({"id": f"{r['key']}|one_person", "images": [r["image"]], "expect": "YES|NO", "question": E.ONE_PERSON_QUESTION})
        items.append({"id": f"{r['key']}|limbs", "images": [r["image"]], "expect": "YES|NO", "question": E.LIMBS_QUESTION})
    items_path = run_dir / "rejudge_items.json"
    items_path.write_text(json.dumps(items, indent=2))
    out_path = run_dir / "rejudge.json"
    subprocess.run([str(E.LLM_PY), str(E.ROOT / "scripts" / "eval_faces_judge.py"), "--items", str(items_path),
                    "--out", str(out_path)], check=True)
    judge = json.loads((run_dir / "judge.json").read_text())
    new = json.loads(out_path.read_text())
    for k, v in new.items():
        if k.endswith("|one_person"):
            judge[k + "_old"] = judge.get(k)
        judge[k] = v
    (run_dir / "judge.json").write_text(json.dumps(judge, indent=2))
    print("==", name)
    E.score(run_dir, outputs)
