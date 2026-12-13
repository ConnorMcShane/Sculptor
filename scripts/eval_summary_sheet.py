"""One summary sheet: the reference, examples of successes and failures, and a table per run. Local only."""
import html, json, os, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "out"
SHEET_DIR = OUT / "summary"
SHEET_DIR.mkdir(parents=True, exist_ok=True)
RUNS = {
    "standing": "baseline-quick",
    "identity-first": "identity-first-quick",
    "face crop (4B)": "face-crop-quick",
    "face crop (9B)": "klein9b-quick",
    "two-pass (9B, quick)": "twopass-klein9b",
    "two-pass (9B, 7 cases)": "twopass-suite",
    "two-pass (4B first)": "twopass-4bfirst",
}
PICKS_OK = [("two-pass (9B, quick)", 2), ("two-pass (9B, quick)", 8), ("two-pass (9B, quick)", 12),
            ("two-pass (9B, 7 cases)", 6), ("two-pass (9B, 7 cases)", 9), ("two-pass (9B, 7 cases)", 1),
            ("two-pass (9B, 7 cases)", 4), ("face crop (4B)", 3), ("face crop (4B)", 5)]
PICKS_FAIL = [("two-pass (9B, 7 cases)", 10), ("two-pass (9B, 7 cases)", 11), ("face crop (4B)", 2),
              ("face crop (4B)", 12), ("standing", 2), ("identity-first", 5)]

def rows_for(run):
    return json.loads((OUT / run / "results.json").read_text())

def card(method, row):
    rel = os.path.relpath(row["image"], SHEET_DIR)
    failed = [c for c, v in row["checks"].items() if not v]
    arc = "–" if row["arcface"] is None else f"{row['arcface']:.2f}"
    verdict = "PASS" if row["pass"] else "FAIL: " + ", ".join(failed)
    cls = "ok" if row["pass"] else "bad"
    return (f'<figure class="{cls}"><img src="{html.escape(rel)}">'
            f'<figcaption><b>case {row["case"]}</b> · {html.escape(method)}<br>'
            f'face {arc} · identity {row["judge_identity"]} · plain bg {row["bg"]:.2f}<br>'
            f'<span class="v">{html.escape(verdict)}</span></figcaption></figure>')

cards_ok, cards_bad = [], []
index = {}
for method, run in RUNS.items():
    for row in rows_for(run):
        index[(method, row["case"], run)] = row
for method, case in PICKS_OK:
    run = RUNS[method]
    row = next(r for r in rows_for(run) if r["case"] == case)
    cards_ok.append(card(method, row))
for method, case in PICKS_FAIL:
    run = RUNS[method]
    row = next(r for r in rows_for(run) if r["case"] == case)
    cards_bad.append(card(method, row))

table = ["<tr><th>method</th><th>passed</th><th>outputs</th></tr>"]
for method, run in RUNS.items():
    rows = rows_for(run)
    passed = sum(r["pass"] for r in rows)
    table.append(f"<tr><td>{html.escape(method)}</td><td>{passed}</td><td>{len(rows)}</td></tr>")
ref = os.path.relpath(ROOT / "eval" / "private" / "me" / "ref1.jpg", SHEET_DIR)
page = f"""<!doctype html><meta charset="utf-8"><title>Face eval summary</title><style>
body{{font:13px system-ui;background:#111;color:#eee;margin:18px;max-width:1400px}}
h1{{font-size:20px;margin:0 0 6px}} h2{{font-size:15px;margin:22px 0 8px;color:#ddd}}
table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid #333;padding:4px 10px;text-align:left}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px}}
figure{{margin:0;padding:6px;border-radius:8px;background:#1b1b1b;border:2px solid #333}}
figure.ok{{border-color:#2f7d4f}} figure.bad{{border-color:#8a3a3a}}
img{{width:100%;border-radius:6px;display:block}} figcaption{{margin-top:6px;color:#bbb;font-size:12px;line-height:1.4}}
.v{{font-weight:600}} figure.ok .v{{color:#7fd39c}} figure.bad .v{{color:#e59393}}
.ref{{width:200px}}
</style>
<h1>Face preservation: successes and failures</h1>
<p>Seed 11 throughout. Face = ArcFace similarity to the reference (threshold 0.45 for photos; not gated on stylised cases). Identity = vision judge, 1–5 (needs 4). Plain bg = share of the top strip and corners within tolerance (needs 0.92).</p>
<table>{''.join(table)}</table>
<h2>Reference</h2><figure class="ok ref"><img src="{html.escape(ref)}"><figcaption>reference photo</figcaption></figure>
<h2>Successes</h2><div class="g">{''.join(cards_ok)}</div>
<h2>Failures</h2><div class="g">{''.join(cards_bad)}</div>
"""
(SHEET_DIR / "sheet.html").write_text(page)
print("wrote", SHEET_DIR / "sheet.html")
