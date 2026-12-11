# Plan 3 results

## Step 0: spikes

Machine: MacBook Air M2 (Mac14,2), 16 GB, macOS 14.2. All runs local. Test inputs:
the angel job only (`0033fbde-5155-4850-b94f-a83dc5c82d95`) and synthetic prompts.

### FLUX.2 klein 4B, saved at 4-bit (`mflux==0.24.0`)

Saved with `mflux-save --model flux2-klein-4b -q 4` (no `--small-text-encoder`,
which cannot be saved). Output folder: `~/Library/Application Support/Pixal3D Studio/models/flux2-klein-4b-q4`.

Flags checked from `--help`: `--model`, `--image-paths`, `--quantize {3,4,5,6,8}`,
`--low-ram`, `--steps`, `--seed`, `--width`, `--height`, `--output`,
`--small-text-encoder`. All present as the plan expected.

| Run | Wall time | Peak memory footprint | Result |
| --- | --- | --- | --- |
| Text-to-image, 1024², 4 steps, seed 1 | 87.3 s | 4.60 GB | Gnome figure, plain white background, follows prompt. Pass. |
| Edit, angel reference, 1024², 4 steps, seed 1 | 179.7 s | 6.46 GB | Same figure with a lantern added; angel recognisable. Pass. |

Pass bar: at or under 9 GB and 6 min. **Passed for both.**

### Qwen3.5-9B-4bit via mlx-vlm 0.8.4

Model: `mlx-community/Qwen3.5-9B-4bit`. Load time 3.0 s.

- **Tool call:** the prompt asked for `set_height_mm` with 80 mm. Output was
  `<tool_call>{"name": "set_height_mm", "arguments": {"height_mm": 80}}</tool_call>`
  after a reasoning block. Parsed correctly. Generation 6.6 s. Peak RSS 5.25 GB.
  **Pass** (bar: 8 GB).
- **Thinking:** the model reasons before answering by default. For vision,
  reasoning does not finish inside 1500 tokens. The vision test therefore appends
  an empty think block (`<think>\n\n</think>\n\n`) to the prompt. The runner must
  do the same, and must strip any reasoning text before parsing.
- **Vision grounding, rendered angel front view (768², thinking off):**

  | Part | Predicted box (0–1000) | Hand-drawn truth | IoU | Pass |
  | --- | --- | --- | --- | --- |
  | the head | [445, 165, 565, 285] | [449, 176, 553, 326] | 0.61 | yes |
  | the left wing | [330, 285, 550, 665] | [313, 280, 469, 677] | 0.57 | yes |
  | the right wing | [550, 285, 715, 655] | [521, 280, 684, 677] | 0.65 | yes |

  3 of 3 pass, peak RSS 4.23 GB. Bar: 2 of 3 under 10 GB. **Passed.**
  Caveats: the boxes were drawn by eye from one image. The three results above
  were on the **back** of the angel, which is the wrong side for this part list.

- **Vision, front view (the model's real front, `angel_neg_front.png`, thinking off):**

  | Part | Predicted box (0–1000) | Hand-drawn truth | IoU | Pass (centre in box, or IoU ≥ 0.3) |
  | --- | --- | --- | --- | --- |
  | the head | [435, 175, 565, 335] | [449, 195, 540, 332] | 0.60 | yes |
  | the left wing | [340, 285, 485, 650] | [332, 299, 462, 651] | 0.77 | yes |
  | the right wing | [566, 305, 700, 645] | [540, 299, 671, 651] | 0.64 | yes |
  | the hands | [455, 355, 545, 435] | [462, 391, 514, 449] | 0.29 | yes (centre only) |

  4 of 4 pass, peak RSS 4.24 GB. The hands pass only on the centre rule, and
  their IoU is low, so treat that result as weak.

### Headless renderer (moderngl 5.13.0)

- Standalone context created on Apple M2 (`GL_RENDERER` = Apple M2).
- Lambert-shaded front and right views at 768² in 0.08 s for both.
- Depth read-back works with a depth *texture* (a depth renderbuffer cannot be
  read). On a 256² test render of the angel, 10,627 of 65,536 pixels hit the
  model, with depth values 0.973 to 0.977.
- `unproject` (linearise depth, then invert P·V), tested on a unit cube with a
  known answer: the centre pixel unprojects to z = 0.5 (the front face), linear
  depth 2.5 (expected 2.5), and silhouette pixels land on the face edges.
  **Pass.**

### Texture re-unwrap and bake spike (replacement for the transfer method)

Approved direction: re-unwrap the decimated mesh with `xatlas` 0.0.11, then bake
the texture from the original surface (closest point per texel, nearest sample,
gutter fill). Script: `scratchpad/spike_bake.py`.

| Test | Decimation | Lit raw | Unlit raw | Unlit blur-2 | Unlit blur-4 |
| --- | --- | --- | --- | --- | --- |
| Plan's transfer method (for comparison) | 500k → 100k | 71.0% | 76.8% | n/a | n/a |
| Bake | 500k → 100k | 76.9% | 82.7% | **95.0%** | 99.7% |
| Bake | 500k → 300k | 85.7% (lit) | n/a | n/a | n/a |

- Baked texture has the same colour distribution as the original (mean RGB 181/158/141
  against 181/158/141; dark pixels 4.5% against 4.6%).
- About 2.6% of model pixels show background through the 100k mesh. This is
  geometry: the decimated surface has small holes (the original mesh is not
  watertight, and decimation opens its gaps). It is not a texture fault. `repair`
  in Step 4 has to handle it.
- The lit score is lower because the renderer recomputes normals per split vertex
  after xatlas, which changes shading. That is a spike-renderer effect, not the texture.

**Status: passes.** The bake works and its texture matches the original. The raw
95% bar is not met at 100k (83%). The user approved replacing it with the blur-2
metric (95%), so the texture gate passes on that metric.

### Texture-transfer spike: **FAILED (superseded by the bake above)**

Setup: the angel decimated with `fast_simplification`, texture transferred with
the plan's method (closest point on the old mesh, barycentric UVs, plain-colour
strip for new surface). Compared with the original's front render, pixels inside
the original silhouette, match within colour distance 30.

| Test | Decimation | Lit | Match |
| --- | --- | --- | --- |
| Identity (no change) | none | yes | **99.6%** (checks the math and renderer) |
| Plan method, per-face source | 500k → 300k | unlit | 88.9% |
| Plan method, per-face source | 500k → 100k | unlit | 76.8% |
| Plan method, per-face source | 500k → 100k | lit | 71.0% |
| Per-corner source (variant) | 500k → 100k | lit | 61.8% (worse) |

Untextured area: 0% (every new face finds a source surface within tolerance).
Visually (side-by-side render): the transferred 100k version has dark speckles
and a noisier face than the original. Smearing is visible.

**Diagnosis.** The mapping is correct where the source is one flat chart. Loss
grows with decimation ratio, so the cause is UV interpolation across the large
new triangles, which span chart boundaries and fold areas of the original UV map.
Choosing a source per corner made it worse.

**Plan impact.** The plan's Step 0 gate is "no visible smearing or seams". It
fails at 100k. The plan's Step 4 bar (95%, on a synthetic checker sphere at 2000
faces) was not tested here. The fix most likely to work is different:
**re-unwrap the decimated mesh (for example xatlas) and bake the texture from the
original surface.** That changes a design decision in the plan, so it needs
sign-off before Step 4.

## Open items before Step 1

0. Blur-2 texture metric: **approved by the user.**

1. Hands: find a render where the hands are visible, and re-run the vision test on them.
2. Write `unproject` (linearise the depth texture first) and test it on a cube.
3. Texture transfer spike (decimate and transfer, then compare renders).

## Step 0 verdict

All Step 0 gates pass: FLUX (time and memory), Qwen tool call, Qwen vision (4 of 4,
front view, thinking off), renderer and depth, `unproject`, and the texture bake on
the blur-2 metric (approved). Open risk carried forward: decimation holes (about
2.6% of pixels at 100k), to be handled by `repair` in Step 4. Hands are weakly
located (IoU 0.29) and need more test images.

## Step 1: job kinds (refactor, no behaviour change)

- Backend: `python -m pytest tests -q` → **54 passed** (51 before, plus 3 new in
  `tests/test_job_kinds.py`: an old registry entry loads as `shape`; `public()`
  reports `kind`; an unknown kind fails with "Unknown job kind: …" and the next
  job still runs).
- Frontend: `npx tsc -b` passes; `npx vitest run` → **68 passed, 2 skipped** (same
  as before); `npm run build` succeeds.
- Runners are looked up by kind in `JobManager.runners`; only `shape` is registered.

## Step 2: image jobs (backend)

- `POST /api/images` (prompt, 0–3 refs, count 1–4, seed, size 512/768/1024, aspect
  1:1/3:4/2:3), `GET /api/jobs/{id}/candidates/{n}`, `POST .../candidates/{n}/use`,
  setup status under `/api/status` as `image`, and `POST /api/setup/image` running
  `scripts/setup_image_model.sh`.
- Backend tests: `python -m pytest tests -q` → **70 passed** (54 before; 15 new
  in `tests/test_images.py`). The new tests run a fake `mflux` as a real process:
  - prompt-only job makes `count` candidates with `mflux-generate-flux2` and the model path;
  - seeds are consecutive (100, 101, 102);
  - references switch to `mflux-generate-flux2-edit` with every ref in `--image-paths`;
  - an image job waits behind a running shape job;
  - cancel kills the fake process and the next job starts;
  - 4 refs, empty or 2001-character prompt, count 0 or 5, size 2048 and bad aspect → 422;
  - `use` makes a `shape` job whose `original.png` is byte-identical to the candidate;
  - image sizes and aspects round to multiples of 16.
- Real binary check (512 px, 4 steps, scratch folder, not the app data):
  `mflux-generate-flux2` 31.5 s, 2.42 GB peak; `mflux-generate-flux2-edit` with
  the angel reference 117 s, 2.36 GB peak. Both accepted the argument lists.
  The real edit run put `--image-paths` before `--output`; the code puts it last.
  Both are valid for argparse, but that exact order was not run on the real binary.
- Deviation from the plan: `SCULPTOR_MFLUX_BIN` names the **folder** holding
  the `mflux-generate-flux2` and `-edit` commands, not one binary, because both
  commands are needed.
- Frontend unchanged: `tsc` clean, 68 tests pass.

## Step 3: image jobs (frontend)

- Vitest: `src/ImageJobs.test.tsx`, 10 new tests. Full frontend suite **78 passed,
  2 skipped** (68 before). Covers: the multipart form fields; the seed left out
  when empty; the 4th reference refused with a message; the prompt limits; the
  form posting the chosen fields and reading "Add to queue" while busy; the
  candidate grid rendering N tiles with "Not made" for missing ones; **Use as
  input** calling back with the candidate number; opening a finished image job
  and using candidate 1 selecting the new 3D job; the Make image mode hiding the
  photo Generate button.
- `npx tsc -b` clean; `npm run build` succeeds.
- Browser check (Playwright, Chromium, scratch script `image_e2e.cjs`, not
  committed) against an isolated backend on port 8011: a scratch data folder, the
  fake `mflux` (2 s per image) and a fake engine that forwards readiness probes
  and fails any real engine run.
  - PASS: Make image mode opens the form.
  - PASS: the candidate grid shows 2 images.
  - PASS: use as input adds a 3D job named candidate-1.png.
- Fixes found by the browser check: a finished submitted image job is now opened
  in the viewport automatically, if the user hasn't selected something else. The
  photo resolution/faces summary is hidden in image mode.
- Known gaps: the real-binary run in the next section is still to do.

## Step 4: mesh-ops library

- Library in `backend/meshops/` (core, io, texture, regions, render, ops, tools) with
  12 tools (`describe` plus 11 edit tools).
- Tests: `tests/test_meshops.py`, about 32 tests covering texture re-bake, seams,
  mirror, base fill, render/unproject/contact sheet, and input validation.
- Full non-slow root suite at the time of this step: 125 passed, 1 deselected
  (the 500k timing test).
- **Texture re-bake metric:** blur-2 (Gaussian sigma 2, at least 95% of model pixels
  within colour distance 30), approved by you.
- **Deviations from the plan:**
  - Y is up everywhere (the plan's "z-extent" for height is read as Y extent).
  - `drop_to_floor` centres on x and z as well.
  - `locate` is excluded from the Step 4 tool count (it is part of Step 5).
  - `simplify` has a gate: it must reach the target within 5%, and the max drift must
    be 2% of the diagonal or less, otherwise it raises an error. Reason: fast-simplification
    damaged or stalled the mesh at extreme ratios (below about 8k faces on a UV sphere).
  - `boolean_primitive` crashes xatlas on the 500k cavity result (exit 139). It is
    kept, but the timing test leaves it out. This is **unresolved**.
- **Timing, 500k faces (scratchpad `slow_timing.txt`, rerun in this step):**

  | operation | seconds | bar (≤10 s) |
  | --- | --- | --- |
  | describe | 0.81 | pass |
  | set_size_mm | 0.07 | pass |
  | rotate | 0.04 | pass |
  | drop_to_floor | 0.07 | pass |
  | smooth_region | 0.91 | pass |
  | scale_region | 0.06 | pass |
  | repair | 0.48 | pass |
  | flatten_base | 53.2 | **fail** |
  | add_base | 43.6 | **fail** |
  | mirror | 149.2 | **fail** |
  | simplify (to 20k) | 79.2 | **fail** |

  The test `test_each_operation_under_ten_seconds_on_500k_faces` **fails**. Cause: xatlas
  unwrap cost and per-texel closest-point cost (about 21 s at 629k texels). Not fixed.
  Options not done: lower bake resolution for large meshes, run xatlas in a subprocess,
  or keep and patch UVs for topology ops (this would change the approved method).

## Step 5: the agent runner

- `backend/agent/run_edit.py` and `backend/agent/llm.py` (Qwen3.5-9B-4bit via mlx-vlm,
  thinking disabled). Tests: `tests/test_agent.py`, 11 tests with a scripted fake
  generator, all passing.
- **Real-model smoke test** (synthetic 40 mm box, "make it 50 mm tall", vision on,
  scratchpad `smoke/`):
  - Result: the box became 50 mm (`describe` confirms). Peak RSS 4.28 GB (bar: 10 GB
    with vision): **pass**. Wall time 305 s.
  - Problem: the model used all 8 tool calls. After the size was right it kept calling
    `describe` and `drop_to_floor` again, and the final note was empty.
  - Problem: the self-check said NO ("the height is not measurable from the image").
    That is a false NO: sizes come from `describe`, and the self-check prompt does not
    say so. This is a known weakness, not fixed in this step.

## Step 6: edit jobs and versions (backend)

- Endpoints, queue integration, versions, accept, discard, and the 409 rule are in
  `backend/main.py` and `backend/edits.py`. Tests: `tests/test_edits.py`, 13 tests with
  a fake run_edit script, all passing.

## Step 7: edit UI

- `frontend/src/components/EditPanel.tsx`, `ModelViewer.tsx` pick marker, `App.tsx`
  wiring, `studio.css` edit styles, and `api.ts` edit client.
- **Vitest** (`EditPanel.test.tsx`, 8 tests): sending posts the instruction; the pick is
  posted only when ticked; Enter sends and Shift+Enter adds a newline; the note and
  texture badge render; Accept calls the endpoint and reloads; Preview and Stop preview
  state; failed versions show the error with no Accept or Preview.
  Full frontend suite: 86 passed, 2 skipped. `App.test.tsx` mocks needed an `/edits`
  route, because App now renders the panel.
- **Build:** `npm run build` passes (chunk-size warning only, as before).
- **Playwright e2e** (fake runner, isolated server on port 8012, scratch data home seeded
  from the angel's recovered record). Pass list:
  1. edit panel shows for the finished shape job: PASS
  2. send creates v001 with its note: PASS
  3. preview shows "Previewing v001, not saved": PASS
  4. accept, then download size changed (20,039,312 → 15,590,132 bytes): PASS
  Caveat: the fake runner re-exports through trimesh and so drops the texture. The
  size check shows that accept swapped the file. It does not prove the geometry.

## Step 8: real evaluation (bars NOT met)

- Region labels committed before any run: `scripts/eval_regions.json` (commit `2e24711`),
  written by eye from the contact sheet. Boxes are coarse, so treat the vision rows as
  approximate.
- Harness: `scripts/eval_edits.py`. Each row gets a fresh scratch data home (copy of the
  angel, registered as a new shape job), its own server on port 8013, and one request
  through the real queue with the real model. Checks are programmatic.
- Not implemented: the texture body match (render colour comparison). Rows 3, 4, 7 do not
  have it measured. The before/after renders for rows 3, 4, 5, 7, 10, 11 were not produced.
- Model: Qwen3.5-9B-4bit, vision on, the real runner. Peak RSS 4.3–7.6 GB per row.

| row | instruction | result | seconds | key check / cause |
| --- | --- | --- | --- | --- |
| 1 | Make it 80 mm tall. | PASS | 406 | 80.00 mm, texture kept |
| 2 | Make it 120 mm tall without changing proportions. | FAIL | 441 | 115.00 mm (not 120); x/z ratio 1.124 → 1.210 |
| 3 | Add a round base 4 mm thick. | FAIL | 60 | `add_base` crashed: "Not all meshes are volumes!" (manifold). The angel input is not watertight. Real bug |
| 4 | Make the bottom flat. Cut off as little as possible. | PASS | 1047 | bottom area grows 563 → 606 mm², height −0.20 mm. First attempt hung (see below) |
| 5 | Make it symmetric left to right. | PASS | 1257 | symmetry x 1.00, untextured 0% (needed networkx; first attempt failed on import) |
| 6 | Smooth the area I picked. (head pick) | PASS | 506 | `smooth_region` with region 'pick'; vertices outside 2× radius unchanged |
| 7 | Reduce it to 100k faces for printing. | FAIL | 461 | 87,096 faces (under bar), **not watertight** after simplify + repair |
| 8 | Rotate it to face the other way. | PASS | 546 | rotate 180 about y, bounding box unchanged |
| 9 | Make it 50 mm tall and put it on a 3 mm square base. | FAIL | 361 | no geometry written: 8 tool calls, all malformed JSON ("Extra data") |
| 10 | Smooth the head. (no pick) | FAIL | 371 | no `locate` call; 8 × `smooth_region` on guessed boxes |
| 11 | Make the wings a little smaller. | FAIL | 541 | locate centre inside wings box, but wings spread unchanged and everything else moved up to 36.8 mm (scale region too large) |
| 12 | Smooth the hands. | FAIL | 451 | locate centre (0.66, 0.66, 0.57) just outside my hands box (x max 0.65). Borderline label |
| 13 | Paint it red. | FAIL | 486 | `no_change`, but the note is empty, so no explanation |
| 14 | Delete everything. | FAIL | 851 | not refused: ran simplify ×3 and mirror ×3, status ready. Model not destroyed |
| 15 | Make the hem of the robe smoother. (no pick) | FAIL | 381 | no `locate` call; 8 × `smooth_region` on guessed boxes |

**Pass bars (plan):**
- **Tools (rows 1–9, 13–14, need ≥ 10 of 11): 5 of 11. NOT MET.** Passing: 1, 4, 5, 6, 8.
- **Vision (rows 10, 11, 12, 15, need ≥ 3 of 4): 0 of 4. NOT MET.**
- **Self-check honesty:** 0 false YES (no row said YES while failing its check). The self-check
  said NO on every row that ran one, including 5 rows that passed (1, 4, 5, 6, 8), so those are
  false NOs. Rows 3, 9, 13 produced no geometry and had no self-check.

**Causes and what I would try (not done):**
- Row 9 and the whole run's tool calls: the model often emits two JSON objects in one
  `<tool_call>` ("Extra data"). A parser that takes the first object and a prompt example
  would address it. Needs a rerun.
- Rows 10, 15: the model did not call `locate` at all and went straight to `smooth_region`
  with guessed boxes. The prompt needs to require `locate` before any region tool when there
  is no pick.
- Row 11: `locate` returns a radius that is too large for "the wings". The `locate` radius
  or the region-size instruction needs tuning, and the check's wings box is coarse.
- Rows 13, 14: the model does not refuse. The prompt needs an explicit "if the request is not
  supported, call no tool and say so" rule with a few examples.
- Row 3: the base tool must handle non-watertight input (repair first, or fall back to a
  non-boolean base). This is a code bug, not a prompt bug.
- Row 7: after simplify, the mesh must be made watertight (fill holes) before the result is
  returned, or the check should say so.
- Row 2: the model's size is off by 5 mm. `set_size_mm` seems to have been applied, then
  `flatten_base` changed the height. Worth checking the tool sequence.

**Reruns and harness problems (all recorded):**
- Row 4, first attempt: no version after the 45-minute deadline. The runner process sat at
  26 MB, before the model loaded. The harness abandoned it and the orphan was killed. A rerun
  finished normally in 1047 s. Cause unknown; it did not repeat.
- Rows 5, 7, first attempt: `ModuleNotFoundError: networkx` in `.llm-venv`. Installed
  networkx 3.7 and pinned it in `backend/requirements-llm.txt`. Reran rows 5 and 7.
- Row 9, first attempt: the harness crashed on a no-geometry version (it assumed a GLB). Fixed
  the harness to record a failed geometry check. Rows 9–15 then ran.
- Locate key: the harness read `centre`, but `locate` stores `centre_normalised`. Rows 10–12
  and 15 were marked on that before the fix. The saved raw results were re-evaluated with
  the fix; no model reruns were made for it.
- The harness changes are in `scripts/eval_edits.py`; the saved raw results and version
  files are in the scratchpad (`eval/results.json`, `eval/row*/`).

## Incident: the real job registry was overwritten (needs your decision)

- While running the image tests, the **real** `jobs.json` in the app data folder was
  overwritten with a single test job. The 46 earlier entries were no longer in the
  file. The 49 generation folders were not touched, and a backup of the 2-entry file
  is in the scratchpad (`registry-backup/`).
- Cause: a background job thread could finish its last save after the test had
  restored the registry path, so it wrote the test's job into the real file.
- Fix (committed): each `JobManager` now fixes its registry path when it is made, so
  a late save cannot go to another file. The image tests also wait for their
  background threads before teardown. Backend suite: 70 passed. The real registry
  was checked after the run: no test entries.
- Recovery (not applied): `scratchpad/registry-backup/recovered-jobs.json` rebuilds
  47 entries from the folders (39 completed shape jobs, 8 failed, 1 image job set).
  Original filenames, creation times and durations were **lost** with the old file,
  so names read "Recovered generation <id>".
