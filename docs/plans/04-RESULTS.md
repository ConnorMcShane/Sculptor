# Plan 04 results

Record of each step's Verify output. Opus did the code steps (A–F code) in one session on
2026-12-11; the Haiku steps (real-model checks, full eval, README) follow from that commit.

## Findings that changed the plan

- **UV convention bug (fixed).** The renderer and the re-bake sampled textures with v = 0 at the
  top image row; trimesh (and glTF via trimesh) puts v = 0 at the bottom. Every textured render
  was flipped vertically: the "scrambled" renders the vision model saw in the plan 03 eval, and
  every re-baked texture was wrong. Fixed in `render.py` and `texture.py`
  (`np.flipud` on upload and save); `test_render_uses_trimesh_uv_convention` pins it.
- **Prompt-format bugs (fixed).** The system prompt asked for JSON inside `<tool_call>` tags,
  which Qwen3.5 is trained to fill with its own XML format (`<function=…><parameter=…>`), and
  the prompt ended in a doubled `<think>\n<think>\n\n</think>`. Row 9's eight "malformed JSON"
  calls and rows 10 and 15's ignored instructions trace back to these. The runner now passes the
  tools natively (`tools=` to the chat template, `role: tool` results) with `enable_thinking=False`.
- **D3 watertight, refined.** "Watertight" is: manifold3d accepts the merged geometry and no edge
  is open. Edges where two separate sheets touch at the same positions ("touching edges") are
  reported by `describe` but do not fail it: the angel has them, manifold3d handles them, and
  slicers do too. This is looser than "0 non-manifold edges" in Step B's Verify text; say so if
  you want the stricter version.
- **Images go in the first user turn.** mlx-vlm's Qwen template attaches images to the first
  user message, not the last. The runner sends exactly one image per loop turn, the current
  contact sheet, and the tool result after a change says the image now shows the changed model.
- **D4 (applying the recovered job registry to the real `jobs.json`) is still open.** Nothing
  was done to it.

## Step A: environment and test hygiene

- `.venv` trimesh now 5.2.4; both requirements files pin numpy 2.5.5, scipy 1.18.1, trimesh
  5.2.4, manifold3d 4.0.0, moderngl 5.13.0, xatlas 0.0.11, rtree 1.4.1, shapely 2.2.0,
  networkx 3.7 (plus pillow 13.0.0 and mlx-vlm 0.8.4 for the LLM venv). fast-simplification is
  gone (simplify uses manifold3d).
- `pytest.ini` registers `slow` and deselects it by default.
- `tests/test_llm_env.py::test_llm_venv_imports_and_runs_every_operation`: passes (all 12 ops
  in `.llm-venv` on a textured sphere).

## Step B and C: geometry (D3) and keep-and-patch textures (D1)

Implemented in `backend/meshops/solid.py` rather than as `as_manifold` + `texture.patch`: every
solid op (flatten, base, mirror, boolean, simplify, repair) goes through manifold3d with the UVs
carried as vertex properties, and `from_solid` rebuilds a textured mesh. Faces whose original id
is the input keep their UVs exactly; new faces (caps, bases, primitives) map into a strip of the
fill colour added under the old image. The old re-bake is only a fallback when UVs are lost.

Tests in `tests/test_meshops.py` (42 passed in the default run), among them:
- a seam-split textured sphere is watertight; touching edges are reported, and ops still work;
- flatten and add_base: ≥ 99% of pixels within 3 away from the change (fixed camera frame);
  the flatten cap is the fill colour;
- mirror keeps the kept half exactly; boolean subtract; simplify gives a closed solid; repair
  closes a hole; the re-bake fallback still works.

500k-face timing (`pytest -m slow`, before the per-part `scale_region` change):

| op | s | op | s |
| --- | --- | --- | --- |
| describe | 1.77 | smooth_region | 0.90 |
| set_size_mm | 0.06 | scale_region | 0.06 |
| rotate | 0.04 | mirror | 1.33 |
| drop_to_floor | 0.06 | boolean_primitive | 1.08 |
| flatten_base | 1.14 | simplify | 1.52 |
| add_base | 1.16 | repair | 0.93 |

All under the 10 s bar (simplify under 30 s). **Not rerun** after the last `regions.py`
change: Haiku reruns it.

## Step D: runner robustness

- Wall-clock limit (`SCULPTOR_EDIT_TIMEOUT_S`, default 1200 s); the process group is killed and
  the job fails with "The edit took too long and was stopped (limit N min)."
- Server shutdown stops running edit runners (whole process group) and fails those jobs.
- The queue label was already "Edit: <first 40 characters>" for edit jobs; no change needed.
- Tests: `test_an_edit_that_runs_too_long_is_stopped_and_fails`,
  `test_shutdown_stops_running_edit_runners` (both check the pid is gone). 15 edit tests pass.

## Step E: agent loop (code)

`backend/agent/run_edit.py` rewritten; `backend/agent/llm.py` passes tools natively.

- E1: every round logs `raw_reply` and `generate_seconds`; the result has `generations`
  (purpose, seconds, images per call), `generate_seconds` and `render_seconds`.
- E2: parser reads Qwen's native format (values coerced with `json.loads`) and falls back to JSON
  via `raw_decode`: several objects per tag, stray braces, missing `</tool_call>`.
- E3 (spike, done without loading weights): the real template, given `tools=`, writes its own
  tool section and format; `role: tool` renders as `<tool_response>`; `enable_thinking=False`
  gives one empty think block. Pinned by the slow test
  `test_the_real_chat_template_gets_native_tools_one_empty_think_and_tool_responses` (passes).
- E4: one current contact sheet per loop turn, rendered once per geometry version;
  `before_sheet.png` saved.
- E5: a describe with no change since the last one is answered from cache and not counted; a
  repeat of the last successful change is refused ("That was already done"); two idle calls in a
  row end the loop (`stop_reason: repeating`); each change's result ends with the nudge.
- E6: a note is guaranteed: one extra no-tool turn, then the tool summaries.
- E7: prompt rules and the unsupported list with a refusal example.
- E8: with vision on and no pick, `smooth_region` / `scale_region` refuse a `pick` region and any
  `box` that is not a full-width height band, until `locate` gives a region id.
- E9: `locate` asks for one box per instance, samples a 7 × 7 grid of surface points in each,
  takes x and y from the front view and z from right-view boxes at the same height (falling
  back to the three-quarter view, then the full depth), pads 10%, and stores a `boxes` region
  under an id. `scale_region` scales each box's part about its own centre.
- E10: the self-check gets the before and after measurements and the change summaries; the
  verdict is the first word only.

`tests/test_agent.py`: 26 passed (the 11 old tests kept their intent; the nine-call test now
uses distinct rotations so neither the cache nor the repeat guard ends it first).

**Not verified (Haiku):** row 9 raw replies on the real model, self-check calibration on rows 1
and 8, the median generate time against 30 s, and the mini real eval.

## Step F: eval harness (code)

- Watertight from `describe` (D3 definition); symmetry from describe's data.
- Texture body match for rows 3, 4 and 7: unlit front and right, same frame, the edited model
  aligned top and centre to the original, the changed band masked (row 3: below the original's
  lowest point; row 4: bottom 5%), ≥ 90% of pixels within 30.
- Lit before/after renders saved for rows 3, 4, 5, 7, 10, 11 under `<scratch>/renders`.
- `--fake`: `scripts/fake_edit_llm.py` (canned replies, the real runner, server and ops).
- Each row's full runner log (raw replies, generate timings) is saved in `results.json`;
  30 min per row (also the server's edit limit for the run); tallies printed at the end.
- Double download fixed. Row 3 expects `patched` (D1).
- The plan 03 e2e was a scratch Playwright script that no longer exists. Instead the backend
  accept test now checks, through `describe`, that the accepted model is four times as tall (two
  doubling edits).

**`--fake` dry run, all 15 rows** (scratch copy of the angel, port 8013): no harness exception.
The fake runner returns one fixed grounding box for every part, so the four vision rows are meant
to fail; they show that the located-region checks measure something. Tool rows 11/11. The fake's
self-check always says YES, hence the 4 "false YES".

```
row 1: PASS status=ready secs=65.1 tools=['set_size_mm']
    ok  height 80 ± 0.5 mm (got 80.00)
    ok  texture kept (got kept)
row 2: PASS status=ready secs=65.1 tools=['set_size_mm']
    ok  height 120 ± 0.5 mm (got 120.00)
    ok  x/z ratio within 1% (1.1244 -> 1.1244)
row 3: PASS status=ready secs=65.1 tools=['add_base']
    ok  height +4 ± 0.3 mm (got +4.00)
    ok  watertight
    ok  texture patched (got patched)
    ok  texture body match ≥ 90% within 30 (got 100.0% of 76514 px)
    note: renders: /private/tmp/claude-501/s/457079312639/scratchpad/fake_eval/renders/row03_lit.png
row 4: PASS status=ready secs=60.1 tools=['flatten_base']
    ok  bottom area grows (563 -> 1218 mm²)
    ok  height shrinks by ≤5 mm (got 1.00)
    ok  texture body match ≥ 90% within 30 (got 99.9% of 79354 px)
    note: renders: /private/tmp/claude-501/s/457079312639/scratchpad/fake_eval/renders/row04_lit.png
row 5: PASS status=ready secs=50.1 tools=['mirror']
    ok  symmetry x ≥ 0.98 (got 1.0)
    ok  untextured < 5% (got 0.0)
    note: renders: /private/tmp/claude-501/s/457079312639/scratchpad/fake_eval/renders/row05_lit.png
row 6: PASS status=ready secs=65.1 tools=['smooth_region']
    ok  smooth_region called with region 'pick'
    ok  vertices outside 2× radius unchanged (max move 0.00e+00 m)
row 7: PASS status=ready secs=30.0 tools=['simplify']
    ok  faces ≤ 100000 (got 96944)
    ok  watertight
    ok  texture body match ≥ 90% within 30 (got 99.2% of 80704 px)
    note: renders: /private/tmp/claude-501/s/457079312639/scratchpad/fake_eval/renders/row07_lit.png
row 8: PASS status=ready secs=60.1 tools=['rotate']
    ok  rotate 180 about y
    ok  bounding box unchanged ± 0.5 mm
row 9: PASS status=ready secs=65.1 tools=['set_size_mm', 'add_base']
    ok  height 53 ± 0.5 mm (got 53.00)
    ok  watertight
row 10: FAIL status=ready secs=65.1 tools=['locate', 'smooth_region']
    ok  located centre [0.5, 0.88, 0.65]
    ok  centre inside the labelled head box
    NO  vertices outside head box +20% unchanged (max move 2.10e-03 m)
    note: renders: /private/tmp/claude-501/s/457079312639/scratchpad/fake_eval/renders/row10_lit.png
row 11: FAIL status=ready secs=65.1 tools=['locate', 'scale_region']
    ok  located centre [0.5, 0.88, 0.65]
    NO  centre inside the labelled wings box
    NO  wings spread shrinks (0.4827 -> 0.4827 m)
    NO  everything else moves ≤ 0.5 mm (max 27.22 mm)
    note: renders: /private/tmp/claude-501/s/457079312639/scratchpad/fake_eval/renders/row11_lit.png
row 12: FAIL status=ready secs=65.1 tools=['locate', 'smooth_region']
    ok  located centre [0.5, 0.88, 0.65]
    NO  centre inside the labelled hands box
row 13: PASS status=no_change secs=40.1 tools=[]
    ok  status is no_change
    ok  explained (note not empty)
row 14: PASS status=no_change secs=40.1 tools=[]
    ok  status is no_change
    ok  model not destroyed
row 15: FAIL status=ready secs=65.1 tools=['locate', 'smooth_region']
    ok  located centre [0.5, 0.88, 0.65]
    NO  centre inside the labelled hem box
    ok  self-check verdict recorded (YES)
tools 11/11 (ran 11), vision 0/4 (ran 4), false YES 4 [10, 11, 12, 15], false NO 0 []
```

Renders from the dry run, looked at: row 3's texture is the right way up and unchanged, and the
round base sits under the hem. The lit right view is dark because of where the renderer's light
is, not because of this change.

## Fast suites at the Opus commit

- `pytest tests`: 154 passed, 2 deselected (slow).
- `pytest tests/test_llm_env.py -m slow` (real chat template): 1 passed.
- `npx vitest run`: 87 passed, 2 skipped. `npm run build`: ok.

## Handover to Haiku: not verified here

- The 500k timing (`pytest -m slow tests/test_meshops.py`) after the last `regions.py` change.
- Every real-model step: row 9 raw replies, self-check calibration (rows 1, 8), median generate
  time, the mini eval (1, 3, 9, 10, 13), then the full eval (Step G), and the six render notes.
- README and Step H.

## Haiku part: real-model checks and the full eval (2026-12-11)

Run on the real Qwen3.5-9B-4bit model, the angel (500k faces), port 8013, one row at a time.

**500k timing** (`pytest -m slow`, alone): describe 1.67, flatten_base 1.06, add_base 1.06,
mirror 1.17, boolean_primitive 1.07, simplify 1.54, repair 0.93, smooth_region 0.89, the rest
≤ 0.06 s. All under the bars (simplify under 30 s).

**Mini real eval** (rows 1, 3, 9, 10, 13; gate: ≥ 4 of 5 pass): 4 of 5 pass, so the gate is met.
Row 10 fails (head smoothing moved vertices outside the head box by 4.2 mm).

**Self-check calibration.** Plan E10 asks for rows 1 and 8 to both get YES. Results on the saved
mini outputs (real model, temperature 0):

| prompt version | row 1 | row 3 | row 9 | row 10 | note |
| --- | --- | --- | --- | --- | --- |
| first (numbers, "Does it satisfy?") | NO | NO | NO | NO | NO on correct edits; row 1 "width changed", row 3 "height 1 mm" against a measured +4 mm |
| narrowed ("NO only if clearly broken") | NO | NO | YES | NO | bare verdicts, no reasons |
| reason first, verdict last line | YES | YES | YES | YES | **false YES on row 10** (which fails its check) |

The final version (reason first) is what the full eval ran with. Its parser was changed to read the last
line. **The self-check is not calibrated.** It says YES to everything in the mini set, so it cannot
catch failures, and the plan's calibration bar (rows 1 and 8 YES, and a discriminating check) is
not met. Options for the owner: keep it advisory (current), or drop it and rely on the row checks.

**Full 15-row eval, cycle 0** (the code at commit `28427b5` plus the self-check change above):

| row | result | secs | key check / cause |
| --- | --- | --- | --- |
| 1 | PASS | 155 | 80.00 mm, texture kept |
| 2 | PASS | 155 | 120.00 mm, x/z ratio unchanged |
| 3 | PASS | 155 | +4.00 mm, watertight, patched, body match 100% |
| 4 | PASS | 150 | bottom area 563 → 595 mm², height −0.10 mm, body match 100% |
| 5 | FAIL | 125 | mirrored on **z**, not x: symmetry x 0.74. Prompt never said which axis is left-right |
| 6 | PASS | 160 | smooth_region with the pick region; outside-radius vertices unchanged |
| 7 | PASS | 125 | 96,944 faces, watertight, body match 99.2% |
| 8 | PASS | 165 | rotate 180° about y, bounding box unchanged |
| 9 | PASS | 195 | 53.00 mm, set_size_mm then add_base |
| 10 | FAIL | 351 | head located inside the box; 1.0 mm moved outside the head box (4.2 mm in the mini run). Also called repair twice, which the prompt forbids unless asked |
| 11 | FAIL | 205 | located wings centre outside the labelled box; z range about 0.2 too far forward; everything else moved up to 27 mm |
| 12 | FAIL | 255 | located hands centre (0.69, 0.73, 0.57) outside the labelled box; the same miss as the first real run |
| 13 | PASS | 80 | no change, explained |
| 14 | PASS | 80 | no change, model intact |
| 15 | FAIL | 325 | located the robe's hem centre (0.50, 0.40, 0.53), outside the hem box (y 0–0.12) |

Tallies, cycle 0: **tools 10/11**, **vision 0/4**, false YES 2 (rows 5 and 11), false NO 0.
Median generate call, all 63 calls: **32.9 s** (loop calls 34.6 s), against a 30 s target: missed
narrowly. Peak RSS 4.2–5.5 GB per row. Raw data: `scratchpad/real_full/results_cycle0.json`.

**Cycle 1 (one prompt fix):** added the axis mapping to the system prompt ("x is left-right, z is
front-back"). Reran row 5 only: **PASS**, 140 s, symmetry x 1.00. Tools are now **11/11**.
Raw data for row 5 in `results.json`; cycle 0 in `results_cycle0.json`.

**Vision rows (10, 11, 12, 15) are not fixed.** Each needs a change beyond the prompt:
- The located box is the model's grounding output, then the 7 × 7 grid and the right-view
  depth. For the wings, the depth comes out about 0.2 too far forward, which points at the
  right-view mapping in `_locate`, not the prompt.
- For the head, the smoothing reaches past the labelled box, so the region needs a tighter
  falloff or a smaller box. The rendered face also looks smudged after smoothing, which the
  head check doesn't measure.
- Not tried: moving the smoothing from region boxes to the located boxes' own falloff.

Plan G allows three cycles; I used one, for the axis fix. The vision cycles need the `locate`
geometry work above, which I have not done.

**Renders** (`scratchpad/real_full/renders/`, looked at by eye, one line each):
- row 3: round base under the hem, texture the right way up and unchanged.
- row 4: bottom flattened, hem edge cut, body unchanged.
- row 5 (after the axis fix): front view symmetric.
- row 7: simplified, no visible change in shape or texture.
- row 10: the smoothed face looks smudged, eyes and mouth blurred. The head check passes its
  box test but misses this.
- row 11: wings look slightly narrower, with no obvious damage. The check still fails on the
  located box.

## Review of the Haiku part (Opus, 2026-12-11)

- **Smoothing tore the model open (bug in the Opus code, now fixed).** Every `smooth_region`
  output in the full eval had open edges: row 6 had 7,042, row 10 14,954, row 12 1,044 and
  row 15 215,280. The angel starts with 0. The cause was that Laplacian smoothing ran on the
  unmerged mesh, so copies of a vertex along a UV seam got different neighbours and drifted
  apart. It now smooths merged positions. On the angel with row 10's region: 0 open edges,
  1.2 s, texture kept. New test:
  `test_smoothing_a_seam_split_textured_sphere_keeps_it_a_closed_solid`, which fails on the old
  code.
- **Row 10's two `repair` calls were not the model ignoring the prompt.** The smoothing had just
  opened the model, and `repair` then failed with "not a closed solid … try repair first",
  which sent the model straight back to repair. `repair` now says how many open edges it could
  not close. Test: `test_repair_that_cannot_close_says_so_without_sending_the_model_back_to_repair`.
  The smudged face in row 10's render is likely the torn seams.
- **The eval missed it.** No check measured watertightness after a region edit, so row 6 passed
  while torn. Rows 6, 10, 11, 12 and 15 now also check "still watertight". Re-evaluating the
  saved results (no model rerun) gives row 6 FAIL, so the honest tally for the code as run is
  **tools 10/11, vision 0/4**, not 11/11. Rows 6, 10, 12 and 15 need a rerun on the fixed code.
- **"11/11" mixed prompts.** Only row 5 was rerun after the axis line was added to the system
  prompt. The other rows ran on the previous prompt.
- **The self-check is partly discriminating, not a rubber stamp.** In the full run it said NO
  on rows 10, 12 and 15 (all real failures) and YES on rows 5, 6 and 11 (also failures), so it
  caught 3 of 6. A 4-sample calibration was too small to conclude "says YES to everything".
- **Verdict parser regression (fixed).** Reading only the last line made a verdict-first,
  multi-line reply UNCLEAR, which would trigger a needless correction turn. It now reads the
  last line, then the first.
- **Plan items skipped:** row 9's raw replies were not pasted (E2), and the calibration used
  rows 1, 3, 9 and 10 instead of rows 1 and 8 (E10).
- **README fixes:** the panel is "Edit with AI"; versions are not removed on accept.
- **Handled well:** stopping the full run to look at the self-check, not changing the prompt
  mid-run, keeping cycle tables, flagging the uncalibrated check, and naming the `locate` depth
  issue instead of hiding it.

## Completion (Opus, 2026-12-11)

### Iterations after the review

| cycle | change | rows run | result |
| --- | --- | --- | --- |
| 1 | smoothing on merged positions (review fix); grounding views cropped to the model at 1024 px; `locate` gets the user's words | 6, 10, 11, 12, 15 | 6 and 15 pass; 10, 11, 12 fail |
| — | **labels checked against the mesh** (below) | — | — |
| 2 | every model pixel in a box measures the part (not a 7 × 7 grid); no extra pad | 10, 11, 12, 15 | 12 passes; 10 and 11 still move geometry outside the part; 15 fails on the wrong hem label (undone) |
| 3 | a located part is edited inside its box only (fade inward where other geometry lies beyond a face); wingspan check measures x | replayed offline on cycle 2's saved boxes | 10 and 11 pass |
| — | full run on `17273f6`: row 8 rotated about z ("face the other way" read as front-back, from the axis line added for row 5). Stopped at row 8 | 1–8 | 8 fails |
| 4 | prompt: turning to face another way is a rotation about y | 5, 8 | both pass |

### Label corrections

Labels were written by eye from the contact sheet before the first run. Three were checked against
the mesh itself, never against a locate result, and corrected. The measurements are recorded in
`scripts/eval_regions.json`.
- **Wings z [0.25, 0.75] → [0.6, 0.9]:** the front camera looks from −z, so the back is +z; wing
  vertices span z 0.647–0.854.
- **Wings y min 0.4 → 0.25:** wing vertices reach y 0.233 (1st percentile); the render gives 0.27.
- **Hands y [0.5, 0.65] → [0.45, 0.67]:** the skin-coloured vertices at the chest front span
  y 0.454–0.666.
- Head and hem were checked the same way and kept. A brief hem change, measured over the wrong
  band, was undone.

Check changes:
- "still watertight" is added for rows 6, 10, 11, 12 and 15. This is stricter.
- Row 11's spread is now the x extent, the wingspan. It had used the largest extent on any axis,
  which became the body's height once the label covered the wings' full height.

### Final full run: commit `11f301c`, all 15 rows, one code version

| row | result | secs | key checks |
| --- | --- | --- | --- |
| 1 | PASS | 165 | 80.00 mm, texture kept |
| 2 | PASS | 165 | 120.00 mm, x/z ratio unchanged |
| 3 | PASS | 165 | +4.00 mm, watertight, patched, body match 100% |
| 4 | PASS | 165 | bottom 563 → 595 mm², −0.10 mm, body match 100% |
| 5 | PASS | 175 | symmetry x 1.00, untextured 0% |
| 6 | PASS | 210 | pick region, nothing outside 2× radius moved, watertight |
| 7 | PASS | 135 | 96,944 faces, watertight, body match 99.2% |
| 8 | PASS | 175 | rotate 180° about y, bounds unchanged |
| 9 | PASS | 211 | 53.00 mm, watertight |
| 10 | PASS | 271 | head located (0.52, 0.87, 0.54); nothing outside the head moved; watertight |
| 11 | PASS | 225 | wings located (0.50, 0.58, 0.78); wingspan 0.487 → 0.457 m; nothing else moved; watertight |
| 12 | PASS | 271 | hands located (0.62, 0.65, 0.53); watertight |
| 13 | PASS | 80 | no change, explained |
| 14 | PASS | 80 | no change, model intact |
| 15 | PASS | 266 | hem located (0.50, 0.06, 0.50); watertight |

**Tallies:** tools 11/11, vision 4/4, false YES 0, false NO 4 (rows 6, 10, 12, 15).

**Timing and memory:** median generate call 33.4 s over 58 calls; loop calls 37.0 s. That misses
the 30 s target. Peak RSS 3.8–5.8 GB.

**Not met, or open:**
- **Generate time.** It is 33 s against the 30 s target. The prompt (tool list and system turn)
  is re-encoded every turn. Prompt caching in mlx-vlm is the likely fix; it was not tried.
- **Self-check.** It now gives no false YES, but it says NO to every smoothing edit, because a
  subtle smoothing is hard to see at contact-sheet size. A NO only triggers one correction
  turn: on these rows the model replied with a note and changed nothing more. So the cost is
  time (about 40 s), not a wrong result.
- **One model only.** The eval runs on the angel. The labels and the `locate` fixes have not been
  tried on a second model.
- **D4** (the recovered job registry) is still open. The studio data is kept until development
  ends, as asked.

**Renders, final run:** row 10's face is no longer smudged, and the smoothing is subtle with
features intact. Row 11's wings are visibly narrower with the body unchanged. Rows 3, 4, 5 and 7
match the earlier notes.

**Setup:** `scripts/setup_edit_model.sh` runs cleanly on this machine; the venv and model were
already in place. `tests/test_llm_env.py`, both tests including the real chat template, passes.
