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
