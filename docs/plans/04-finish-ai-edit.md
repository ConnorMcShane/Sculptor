# Plan 04: finish AI edit (revises plan 03, Steps 4–8)

Branch: `feature/ai-edit` (last commit `9cb8508`). Do not push. Do not commit to `main`.
Record every Verify output in `docs/plans/04-RESULTS.md`. Report failures as they are.
Never change a check, a threshold or `scripts/eval_regions.json` to make a row pass.

## Where things stand

Plan 03 Steps 0–7 are built and their unit tests pass (backend 125 passed; frontend 86 passed,
2 skipped; build passes). Three things are not done:

1. **The Step 8 bars are missed.** Tools: 5 of 11 rows pass (the bar is 10). Vision: 0 of 4 (the
   bar is 3).
2. **The 500k timing test fails.** flatten_base takes 47 s, add_base 44 s, mirror 150 s and
   simplify 80 s. The bar is 10 s each.
3. **The README is not updated.**

A review of the code and the eval logs found these causes. Each step below fixes one or more of
them.

| Symptom (eval row) | Cause found in review |
| --- | --- |
| Row 3: add_base fails with "Not all meshes are volumes!" | `trimesh.boolean.union` checks `is_volume` itself before calling manifold. The merged angel has 0 open edges but 6 edges shared by 4 faces, so trimesh refuses it. Called directly, manifold3d accepts the same mesh (status "No error"). |
| `describe` reports "not watertight" for every textured model | `describe` tests `mesh.is_watertight` on the raw mesh, whose vertices are split along UV seams. It must test merged geometry. The eval's watertight checks read the same wrong value. |
| Row 7: not watertight after simplify | This one is real. fast-simplification leaves 1,659 non-manifold edges, and nothing cleans them up afterwards. |
| Row 9: 8 tool calls of malformed JSON ("Extra data") | The parser uses `json.loads` on the whole tag body, so any trailing brace or second object fails. The raw replies are not logged, so the exact text is lost. |
| Rows 10 and 15: `locate` never called | Nothing in the prompt or the code requires `locate` for a named part. The model guessed box regions 8 times. |
| Row 11: everything moved up to 37 mm | `locate` turns its view boxes into one sphere around the body centre (radius 0.25 of the max extent). Scaling that sphere moves the whole upper body. |
| Rows 13 and 14: no refusal | The prompt has no list of unsupported requests. The model called `describe` 8 times (row 13), or ran simplify and mirror to "delete" (row 14). |
| Row 2: 115 mm instead of 120 | The model added `drop_to_floor` and `flatten_base` that were not asked for. |
| Empty notes; 8 of 8 calls used on most rows | Repeated `describe` calls count against the budget. Nothing tells the model to stop after a change. When the budget runs out, no note is written. |
| Self-check said NO on every row, including 5 passing ones | It sees only pictures and cannot read millimetres. It needs the `describe` numbers. |
| 6–20 minutes per row | Every turn attaches 2 contact sheets and re-renders the current one. No per-call timings are logged. |
| Row 4 hung for 45 minutes and left an orphan process | Edit runners start in their own session and have no time limit. Stopping the server leaves them running. |
| Rows 5 and 7 failed on `import networkx` | `.llm-venv` was missing a dependency. No test imports the ops inside `.llm-venv`. |
| Timing failures | Every topology op re-unwraps with xatlas and bakes about 1M texels with closest-point lookup. xatlas also segfaults on large boolean results. |

## Decisions

**Approved by the user on 2026-12-11:** D1 keep-and-patch, D2 simplify ≤ 30 s, D3 watertight on
merged geometry. **D4 is still open.** Do not touch the real registry until the user answers.

- **D1. Texture method for flatten_base, add_base, mirror and boolean_primitive.**
  - *Keep and patch (recommended):* faces that survive the op keep their UVs exactly. New faces
    (caps, the base, cavity walls) get UVs into a plain-colour strip appended to the texture
    image. Mirrored faces reuse the UVs of the faces they were mirrored from. No xatlas and no
    bake, so these ops should take 1–3 s on 500k faces and the xatlas crash goes away. The texture
    is then pixel-identical away from the change, which is better than blur-2.
    Re-unwrap and bake stays for `simplify` only.
  - *Keep re-unwrap and bake for all,* and accept the timings.
- **D2. Timing bar for `simplify` on 500k faces** (it must still re-bake).
  - ≤ 30 s (recommended), shown to the user as a stage message.
  - Keep ≤ 10 s, which needs a faster bake and may not be reachable.
- **D3. What "watertight" means**, for `describe`, `repair` and the eval checks: the
  vertex-merged geometry has every edge shared by exactly 2 faces (recommended; this is what a
  slicer needs). This is the correct definition, not a weaker check. Record it in
  04-RESULTS.md.
- **D4. Registry recovery** (open since plan 03): apply
  `registry-backup/recovered-jobs.json` to the real `jobs.json`, or leave it as it is.

## Who does what

**Opus, in one session, first.** This is design-heavy code where the right shape matters more
than the run time. Each item ships with fast unit tests (fake LLM, small meshes), and none needs a
long real-model run.

| Item | Step |
| --- | --- |
| Venv alignment, slow mark, `.llm-venv` import test | A |
| `as_manifold`; describe, boolean, repair and simplify fixes, with tests | B |
| Keep-and-patch texture for flatten, base, mirror and boolean, with unit tests on small meshes | C (code) |
| Runner timeout, edit cleanup on shutdown, queue label | D |
| Raw-reply and timing logs; robust parser; describe cache; repeat refusal; stop nudge; guaranteed note | E1, E2, E5, E6 |
| Prompt rules and refusal list; `locate`-first guard; `locate` as boxes with one box per instance; self-check with numbers | E7–E10 (code) |
| Native tool-format spike (one short model load) | E3 |
| One sheet per turn | E4 (code) |
| Harness: D3 watertight, texture body match, renders, `--fake`, raw logs, tallies, e2e height check | F (code) |

Opus ends by running the fast suites (backend default, frontend, build) and committing. It then
hands over with a note listing anything it could not verify.

**Haiku, afterwards.** This is long-running, looped verification work. It follows the Rules
below and starts from the Opus commit.

| Item | Step |
| --- | --- |
| Run the 500k timing test (`-m slow`); profile and tune until the bars are met, or report | C (verify) |
| Real-model check of row 9 with raw replies; self-check calibration on rows 1 and 8 | E2, E10 (verify) |
| Measure median generate time on the angel against the 30 s target | E4 (verify) |
| `--fake` dry run of all 15 rows; the Step 7 e2e | F (verify) |
| Mini real eval (rows 1, 3, 9, 10, 13); stop if fewer than 4 pass | E (verify) |
| Full 15-row eval; up to 3 prompt, tool or `locate` iteration cycles, each table recorded | G |
| Look at the six before and after renders and write one line each | G |
| README, final checks, 04-RESULTS.md, commit, report | H |

If Haiku finds a defect in Opus's code (not a prompt or tuning issue), it records it with
evidence and fixes it only if the fix is small and local. Otherwise it stops and reports.

## Rules for the implementer

These rules come from what went wrong last time.

- **One heavy process at a time:** the LLM, the 500k tests or the eval. Before you start one,
  run `ps -eo pid,etime,command | grep -E "pytest|run_edit|eval_edits|uvicorn"`, and kill only
  stale processes you started. Three copies of the slow test once ran at the same time and spoiled
  the timings.
- **Before any real-model eval, do a dry run on the fake runner,** then real runs of single rows,
  then the full table. Never start the full table first.
- **Log enough to diagnose without rerunning:** raw model replies, the duration of each generate
  call, and peak RSS.
- **Measure the bars in code.** If a check has to change because it measured the wrong thing,
  explain why in 04-RESULTS.md, and re-evaluate the saved raw results instead of rerunning the
  model.
- **Commits** go on `feature/ai-edit`. End each commit message with the Co-Authored-By line for
  the model that wrote the change.

## Step A: environment and test hygiene

1. Align the venvs:
   - pin `trimesh==5.2.4` in `.venv`;
   - add `moderngl`, `shapely`, `networkx` and `rtree` to `backend/requirements.txt`;
   - check that `backend/requirements-llm.txt` lists every import of `meshops` and `agent`,
     with exact pins.
2. Register the `slow` mark in `pytest.ini` and add `addopts = -m "not slow"`, so the default
   run excludes the 500k test. Run it on purpose with `-m slow`.
3. Add `tests/test_llm_env.py`. Skip it if `.llm-venv` does not exist. It runs a subprocess in
   `.llm-venv` that imports `meshops` and `agent.run_edit`, then applies **every** operation to
   a small textured sphere.

**Verify:** the new test passes. The default `pytest tests` run shows the slow test as
deselected. Paste both outputs.

## Step B: geometry correctness (D3)

1. Add `meshops.core.as_manifold(mesh) -> (geometry, report)`. It merges vertices, removes
   degenerate faces and round-trips through `manifold3d.Manifold`. The report gives open edges,
   non-manifold edges and whether the round trip worked.
2. `describe`: report `watertight` from the merged geometry by the D3 definition, and add
   `non_manifold_edges`.
3. `add_base` and `boolean_primitive`: call manifold3d directly, not `trimesh.boolean`, on
   `as_manifold` output.
4. `repair`: return `as_manifold` output (fix winding, then fill holes if the round trip fails).
   It must report non-manifold edges before and after.
5. `simplify`: after decimating, run `as_manifold`. If any non-manifold edges remain, try
   `manifold3d.Manifold.simplify`, or return an `OpError` saying why. Never return a non-manifold
   result.

**Verify** (new tests):
- A textured sphere with seam-split vertices: `describe` says watertight.
- A fixture with a few edges shared by 4 faces, like the angel: `add_base` succeeds and the result
  has 0 non-manifold edges.
- `simplify` of a 200k mesh to 50k: 0 non-manifold edges.
- On the real angel, in the scratchpad: `add_base` round 4 mm succeeds, and the result passes D3.

## Step C: texture keep-and-patch (only if D1 is approved)

1. Add `texture.patch(old, new, kept_face_map, fill)`.
   - Surviving faces copy their old UVs.
   - The texture image gets a strip of the fill colour, at least 8 px tall. Old UVs are rescaled
     into the old area.
   - New faces map into the strip.
   - Mirror maps each reflected face to the UVs of its source face.
2. To find surviving faces after a slice or boolean, match each new face to an old face by vertex
   positions, using a KD-tree on face centroids with a tolerance of 1e-7 of the diagonal.
   Unmatched faces are new.
3. `untextured_area_pct` is the area of new faces divided by the total area.

**Verify:**
- Away from the cut (rows of pixels more than 2 mm above it), front and right unlit renders are
  pixel-identical before and after, apart from edge anti-aliasing: at least 99% of pixels within
  a colour distance of 3. Cap faces are the fill colour.
- Mirror: the kept half is identical, and the mirrored half matches the kept half reflected.
- Rerun the 500k timing test. Paste the table. Bars: ≤ 10 s for every op except simplify
  (bar per D2). Also time `boolean_primitive` in a subprocess, so a crash cannot take the test
  down.

## Step D: runner robustness

1. Give the edit runner a wall-clock limit. Default 20 min, overridable with
   `SCULPTOR_EDIT_TIMEOUT_S`. When the limit is hit, kill the process group and fail the job
   with "The edit took too long and was stopped."
2. On server shutdown, kill the process groups of running **edit** jobs. Edits cannot be
   resumed; shape jobs keep their current behaviour.
3. Show a pending edit in the main queue list as "Edit: <first 40 characters>". Plan 03 asked for
   this; it is only in the edit panel now.

**Verify:**
- With a fake runner that sleeps and a 2 s timeout: the job fails with the message, and no
  process is left (`ps`).
- After a shutdown during an edit: no orphan process.
- A Vitest test for the queue label.

## Step E: agent loop

Do E1 first, then the rest. Every change gets a fake-LLM test in `tests/test_agent.py`.

1. **Log raw replies.** Each round records `raw_reply` and `generate_seconds`. The result records
   the total generate time and the time spent rendering images.
2. **Parser.** Use `json.JSONDecoder().raw_decode` on the tag body.
   - Accept the first object, then any further objects in the same tag.
   - Ignore trailing braces and whitespace.
   - Accept a missing `</tool_call>` at the end of the reply.
   - Tests: `{"name":"a","arguments":{}}}`, two objects in one tag, an object followed by text.
   - Then run eval row 9 once on the real model and paste its raw replies.
3. **Native tool format (spike, 30 min max).** `mlx_vlm.prompt_utils.apply_chat_template`
   accepts `**kwargs`. Check whether passing `tools=` makes the Qwen3.5 template render its
   native tool section (print the prompt), and whether native `role: tool` messages render.
   - If both do, use them, and keep the JSON system-prompt listing out.
   - If not, keep the current format and record why.
4. **Images.**
   - Attach the before contact sheet to the first user turn only.
   - After a turn that changed geometry, attach the new sheet **in place of** the old one, so
     there is never more than one current sheet.
   - Text-only turns carry no images.
   - Target: median generate call ≤ 30 s on the angel. Paste the timings.
5. **Budget and stopping.**
   - A `describe` call with no geometry change since the last one is answered from cache and does
     not count.
   - A repeat of the last successful call with the same arguments is refused with "That was
     already done."
   - After a successful geometry change, the tool result ends with: "If the request is now
     satisfied, reply with a one-sentence note for the user and no tool call."
6. **Always a note.** If the loop ends on the budget, or the note is empty, make one more
   generate with no tools: "In one sentence, tell the user what you changed, or why nothing was
   changed." If that is empty too, build the note from the tool summaries.
7. **Rules in the prompt:**
   - Do only what was asked. No `drop_to_floor`, `flatten_base` or `repair` unless the request
     needs them, with two exceptions: `add_base` may follow `drop_to_floor`, and "for printing"
     allows `repair`.
   - "Without changing proportions" means `set_size_mm` with `uniform: true`, and nothing else.
   - **Unsupported** (call no tool, explain in one sentence): colour or paint or texture changes;
     deleting the model or a part of it; adding objects other than a base; text or engraving;
     changing the pose.
   - Put one short example of a refusal in the prompt.
8. **`locate` is required for a named part.** With vision on and no pick, a region tool called
   before any successful `locate` in this run returns: "Call locate first to find '<part>', then
   use the region it returns." Exception: a `box` region that spans the full x and z range (a
   height band such as "the bottom 10%") is allowed.
9. **`locate` returns a box, not a sphere.**
   - Region kind `located` becomes a 3D box: x from the front-view box, z from the right-view
     box, y from the agreement of both. It has the same 5% falloff as `box`.
   - Ask the grounding prompt for **every** instance ("give one box per wing, as a list").
   - Return a union of boxes, with `scale_region` scaling each instance about its own centre.
   - Keep the sphere only as a fallback when a view fails.
10. **Self-check gets numbers.**
    - The prompt includes the before and after `describe` data, and the summaries of the calls
      made.
    - It says: "Sizes and face counts are measured; trust them. Judge only what the pictures can
      show."
    - Parse the verdict strictly: the first word is YES or NO.
    - Test with a fake generator. Then calibrate on the real model with the saved row-1 and row-8
      results: both should get YES. Paste the verdicts.

**Verify:**
- All fake-LLM tests pass.
- A **mini real eval**: rows 1, 3, 9, 10 and 13 only, through the harness (Step F). Paste the
  table, the raw replies for any failing row, and per-row time.
- Go on to Step G only if at least 4 of these 5 rows pass.

## Step F: eval harness

1. Measure watertight by the D3 definition on merged geometry. Keep every other threshold.
2. Implement the **texture body match** from plan 03:
   - render the front and right views before and after with `shading="unlit"`;
   - mask out the target region (from the labels, or the base band for row 3);
   - require ≥ 90% of the remaining model pixels within a colour distance of 30.
3. For rows 3, 4, 5, 7, 10 and 11, save before and after renders to the scratchpad. Look at each
   one and write one line in 04-RESULTS.md.
4. Add a `--fake` flag that uses a fake runner. Dry-run all 15 rows with it before any real run.
   It must run without a harness exception.
5. Record raw replies and generate timings per row. Give each row a 30 min wall-clock limit.
6. Print the bar tallies at the end: tools x/11, vision x/4, false YES count, false NO count.
7. Fix the double download in `run_row`. Make the Step 7 e2e assert that the accepted GLB's
   height doubled (via `describe`), not just that its byte size changed.

**Verify:** paste the `--fake` dry-run output, and the e2e pass list.

## Step G: full eval and iteration

1. Run all 15 rows, one at a time, on a fresh scratch copy of the angel each time. Paste:
   - the table: pass/fail, tool calls, duration, peak RSS, self-check verdict;
   - the bar tallies;
   - the six renders, with one line each.
2. If a bar is missed, change only the prompt, the tool descriptions or `locate`, and rerun the
   whole table. Record each cycle's table.
3. **Stop after 3 cycles.** If a bar is still missed, report the best cycle and the causes. Do not
   keep going.

## Step H: finish

1. README:
   - Features bullets, and sections on **Making images** and **Editing with AI**, as listed in
     plan 03 Step 8.
   - Limitations: a 9B model's eyesight is approximate, so click the part you mean when it
     matters; the self-check can be wrong; `describe` numbers are the source of truth for sizes;
     edits take a few minutes each.
2. Final checks, with outputs pasted:
   - `pytest tests` (default, excluding slow);
   - `pytest tests -m slow`;
   - `npm test`;
   - `npm run build`;
   - the Step 7 e2e.
3. Commit, without pushing. Then write a short report for the user:
   - the bar results;
   - what is still failing, and why;
   - any decision that is still open.

## Out of scope

The same as plan 03. Also out: a different LLM, keeping the model loaded between edits, and
changing the labels.
