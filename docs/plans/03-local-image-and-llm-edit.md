# Plan 3: Local image making (FLUX.2 klein) and LLM mesh editing (Qwen3.5-9B)

Audience: the implementing agent (Claude Haiku). The ground rules in
`docs/plans/01-code-improvements.md` still apply: paths, venvs, standard checks,
privacy, RESULTS.md logging, one commit per step, and no push until the user
asks. Log this plan's results in `docs/plans/03-RESULTS.md`. Under each step's
heading, paste the real output of every **Verify** check. Do not start a step
until the previous step's **Verify** passes. If a check fails and you cannot fix
it within the step, stop and report what you tried. Do not weaken a check, skip
a check, or mark a check as passing without its output.

## What we are building

1. **Make image (local).** The user gives a prompt and, optionally, 1 to 3
   reference images. FLUX.2 [klein] 4B, run through `mflux`, makes 1 to 4
   candidate images. The user picks one and sends it to the normal
   Generate 3D flow. This replaces making input images in ChatGPT.
2. **Edit with AI (local).** On a finished model, the user types an instruction
   such as "make it 80 mm tall and add a 4 mm round base". A local Qwen3.5-9B
   (4-bit, MLX) turns the instruction into calls to a small library of
   deterministic mesh operations. Each instruction produces a new **version**
   that the user can preview, accept or discard. The LLM never edits vertices
   directly.

**Everything runs locally.** After the one-off model downloads, no network calls
are allowed. Bind any local server to `127.0.0.1`.

## Hard constraints

- **Machine:** MacBook Air M2 (`Mac14,2`), 16 GB unified memory, macOS 14.2.
  Pixal3D at 1024 peaks at about 13 GB, so **only one model may be in memory at
  a time**.
  - Image jobs and edit jobs both go through the existing queue (`JobManager`),
    so they never overlap with a shape job.
  - Never keep an LLM or FLUX process alive after its job ends.
- **Never use resolution 2048.** It crashed this machine.
- **Privacy:** for tests and evals, use only the angel job
  (`0033fbde-5155-4850-b94f-a83dc5c82d95`), its source image, or synthetic
  meshes and images made in code.
  - Never commit any image, mesh or render of a real person, and never send one
    to any external service. That includes the Santa and face jobs.
  - Generated images and meshes stay in the data folder, never in the repo.
- **Separate Python environments.** The engine venv pins `mlx 0.32.5`, so do not
  install `mflux`, `mlx-vlm` or `mlx-lm` into `.inference-venv` or `.venv`. Use:
  - `ROOT/.image-venv` (Python 3.12) for `mflux==0.24.0`;
  - `ROOT/.llm-venv` (Python 3.12) for `mlx-vlm`, plus `mlx-lm` only if Step 0
    needs it as the text-only fallback.
  - Pin exact versions in `backend/requirements-image.txt` and
    `backend/requirements-llm.txt`.
- **Mesh operations** run in the app venv `ROOT/.venv`, using `trimesh`, `scipy`
  and `manifold3d==4.0.0`. Add `manifold3d` to `backend/requirements.txt`.

## Facts already verified (re-check them in Step 0)

| Fact | Value |
| --- | --- |
| Image model | `black-forest-labs/FLUX.2-klein-4B`: Apache-2.0, not gated. mflux key `flux2-klein-4b`. |
| Edit CLI | `mflux-generate-flux2-edit --model flux2-klein-4b --image-paths a.png b.png --prompt "..."`. Distilled klein needs guidance 1.0; `--negative-prompt` is rejected. Default is 4 steps. |
| Text-to-image CLI | `mflux-generate-flux2 --model flux2-klein-4b --prompt "..."` |
| Memory options | `-q 4` quantises. `--small-text-encoder` swaps the 8 GB Qwen3-4B text encoder for Qwen3-0.6B plus an adapter. With both at 512², the upstream README reports a 3.7 GB peak. Full klein-4B weights are about 15 GB to download. |
| LLM | `mlx-community/Qwen3.5-9B-4bit`: Apache-2.0, about 5.9 GB on disk. It is a vision-language checkpoint (`image-text-to-text`). Run it with `mlx-vlm` (current release 0.8.4) for image input. Fallback checkpoint: `lmstudio-community/Qwen3.5-9B-MLX-4bit`. |
| Renderer | `moderngl` 5.13.0 has arm64 macOS wheels. Whether its standalone context works headless on this Mac is tested in Step 0. |
| Disk | About 99 GB free. |

## Design decisions (do not change without asking the user)

- **One queue, three job kinds.** Add `kind: "shape" | "image" | "edit"` to every
  job. Existing jobs with no `kind` are `"shape"`. `dispatch()` stays one-at-a-time
  for all kinds. The 5 GB free-memory gate applies to all kinds.
- **Image jobs** store their inputs and outputs in the job folder:
  `refs/ref1.png…`, `prompt.txt`, `candidates/c1.png…`. They show in History with
  an image icon. **Use as input** creates a normal shape job from a candidate,
  through the same code path as the existing **Reuse source**.
- **Edit jobs** run one instruction each, against a parent shape job.
  - The runner loads Qwen, runs the tool loop for at most 8 tool calls, writes a
    new version, and exits.
  - Paying the model load time (about 10–20 s) on every instruction is
    deliberate: it guarantees the model is never resident alongside Pixal3D or
    FLUX.
- **Versions** live in the parent job folder:
  `edits/v001.glb`, `edits/v001.json` (instruction, tool calls, before/after
  stats, duration), and so on.
  - Each instruction runs on the current version: the latest unaccepted version
    if there is one, otherwise `model.glb`.
  - **Accept** copies the version to `model.glb`. The first accept keeps
    `model_before_edit.glb` and deletes the stale `model.stl`, as sculpt save
    does today.
  - **Discard** deletes a version.
- **Textures: re-unwrap and bake, never dropped.** (Changed after the Step 0
  spike. The per-face transfer method failed; see `03-RESULTS.md`.)
  - Operations that keep vertex count and order (transform, scale, smooth) keep
    the UVs and texture unchanged.
  - Operations that change topology (boolean, base, mirror, cut, simplify,
    repair) re-texture the new mesh in `meshops/texture.py`:
    1. **Re-unwrap** the new mesh with `xatlas` (`xatlas.parametrize`, pinned in
       `requirements-llm.txt`). This gives a clean atlas with its own UVs.
    2. **Bake** a new texture of the same size as the source (1024). Rasterise
       the atlas on the GPU (a moderngl pass that writes each texel's 3D
       position and a coverage flag). For each covered texel, find the closest
       point on the **original** mesh (`trimesh.proximity.closest_point`), take
       its barycentric UV on that source triangle, and sample the original
       texture (nearest).
    3. **New surface gets a plain colour.** A texel whose closest original point
       is further than `tol` (0.5% of the bounding-box diagonal), such as a
       plinth, a boolean or a cap on a cut, takes the fill colour. The fill
       colour is the median of the original texture at the model's lowest 5% of
       vertices, so a base matches the feet. A tool parameter `colour` can
       override it.
    4. **Gutter.** Uncovered texels take the colour of the nearest covered texel
       (`scipy.ndimage.distance_transform_edt`), so seams don't show black.
  - The version JSON records `texture: "kept" | "baked"` and
    `untextured_area_pct`, the share of covered texels that took the fill
    colour. The UI shows "texture re-baked, N% plain colour".
  - If the source GLB has no texture, skip all of this.
  - **Known limit.** Decimated meshes can have small holes where the original
    had boundaries. At 100k faces on the angel, about 2.6% of the model's
    projected pixels show background through. Step 4's `repair` runs after
    `simplify` to close them, and the 2.6% figure is reported.
- **Regions.** There are three ways to say where an edit applies:
  1. `"region": "pick"`, the point and brush radius the user last clicked in the
     viewer (optional; sent from the edit box).
  2. A box in normalised model coordinates, `{min:[x,y,z], max:[x,y,z]}` in 0–1
     of the bounding box.
  3. `"region": {"locate": "the nose"}`, which the model resolves **by looking
     at renders** (see **The model can see** below).
  - Units: the model is in metres internally. The LLM speaks millimetres; the
    tools convert.
  - **Check which axis is up** in an existing `model.glb` before writing any
    tool, and state it in the tool descriptions.
- **The model can see.** Qwen3.5-9B is a vision-language model, so run it with
  `mlx-vlm` (with image input) rather than text-only `mlx-lm`.
  - **Renderer.** `meshops/render.py` renders the mesh headless with `moderngl`
    (standalone OpenGL context; arm64 macOS wheels exist). It returns a colour
    image, a depth buffer and a face-id buffer for each view. Views: front,
    right, back, left, top, three-quarter. Use the texture if there is one,
    otherwise flat shading. Draw a pick marker if a pick was given.
  - **Contact sheet.** Every turn that needs vision gets **one** 2×3 contact
    sheet (1024×768, each view labelled in the corner), not six images. That
    keeps image tokens, and so memory, down.
  - **What the model sees, and when:**
    1. **Before planning:** the contact sheet of the current model, plus the
       `describe` numbers.
    2. **`locate(description)` tool.** It renders the front and right views at
       768², and asks the model for a bounding box around the described part
       in each, in Qwen's 0–1000 grounding coordinates. It then un-projects the
       box centres through the depth buffer to 3D points. Their midpoint is the
       region centre, and the box size × depth gives the radius. If the two
       views disagree by more than 25% of the bounding-box diagonal, it tries
       the three-quarter view as a tie-break.
       - Returns `{centre_mm, radius_mm, confidence}`, and saves the annotated
         renders to the version folder so the user can see what was located.
       - Region tools accept `{"locate": "…"}` and call this internally.
    3. **After each geometry-changing tool:** before and after contact sheets.
       The model is asked, "Does the after image satisfy: <instruction>?
       Answer yes, or no with what is wrong." It may make **one** corrective
       attempt.
  - **Numbers beat pictures.** For anything measurable (size, faces,
    watertightness), the `describe` numbers are the truth. Vision is for *where*
    things are and for an obvious-mistake check.
  - **Fallback.** If vision fails Step 0's bar, fall back to text-only plus pick.
    When that happens, the edit panel says "Click the part you mean first".

## Step 0: spikes (no app code)

Work in `/private/tmp/claude-501/<session>/scratchpad` or another scratch
folder, not the repo.

1. Create `.image-venv` and install `mflux==0.24.0`. Run
   `mflux-generate-flux2-edit --help` and `mflux-generate-flux2 --help`. Paste
   the flags for `--model`, `--image-paths`, `-q`, `--small-text-encoder`,
   `--low-ram`, `--steps`, `--seed`, `--width/--height` and `--output`. Record any
   that differ from the table above.
2. Save a 4-bit copy once, so each run loads fast and the full 15 GB isn't read
   again:
   `mflux-save --model flux2-klein-4b -q 4 --small-text-encoder --path ~/Library/Application\ Support/Pixal3D\ Studio/models/flux2-klein-4b-q4`.
   - Check `--help` first. The mflux README says a model built with
     `--small-text-encoder` **cannot be saved**.
   - If so, save without that flag. Use `-q 4` alone, or pass the flag at run
     time and record which gives the lower peak.
3. Text-to-image smoke test. Run with `/usr/bin/time -l` at 1024×1024, 4 steps,
   seed 1, prompt `"a cheerful ceramic garden gnome figurine, full body, plain
   white background, studio light"`.
4. Edit smoke test. Same, but with `--image-paths` set to the angel source image
   and prompt `"same figure, holding a small lantern, plain white background"`.
5. Create `.llm-venv` and install `mlx-vlm`. Load
   `mlx-community/Qwen3.5-9B-4bit`. Apply the chat template with
   `tools=[one JSON-schema tool]` and generate with a request that needs that
   tool (`"scale the model to 80 mm tall"` with a tool
   `set_height_mm(height_mm: number)`). Measure with `/usr/bin/time -l`.
6. Write a 20-line parser for the tool-call format the model actually emits (for
   example `<tool_call>{"name":…,"arguments":…}</tool_call>`). Paste the raw
   output.
7. **Renderer spike.** In `.llm-venv`, install `moderngl`, `trimesh` and
   `pillow`. Render the angel's `model.glb` (a copy) headless from the front and
   right, textured, at 768². Also save the depth and face-id buffers. Time it.
8. **Grounding spike.** Give the model the front render and ask: "Return the
   bounding box of the head as [x1,y1,x2,y2] in 0–1000 coordinates." Repeat for
   "the left hand" and "the wings". Draw the returned boxes on the renders and
   look at them.
9. **Texture-bake spike.** Decimate a copy of the angel to 100k faces, re-unwrap
   with `xatlas`, bake the texture from the original, and render before and
   after side by side.

**Verify** (paste all of these into 03-RESULTS.md):
- Steps 3 and 4 each produce a 1024×1024 PNG. Record wall time and
  `maximum resident set size`. Pass if the peak is **≤ 9 GB** and the time is
  **≤ 6 min**.
- Look at both PNGs (use the Read tool on the file) and write one line on
  whether each followed the prompt. For step 4, also say whether the angel is
  recognisable.
- Step 5: the model loads, and the output contains a parseable call to
  `set_height_mm` with `height_mm` = 80. Record load time, tokens/s and peak RSS.
  Pass if the peak is **≤ 8 GB**.
- If Qwen3.5-9B will not load in `mlx-vlm` or will not emit tool calls, try the
  fallback checkpoint, then `mlx-lm` text-only. If none work, **stop and
  report**; do not switch to another model family without asking.
- Step 7: both renders look right when viewed with the Read tool; the depth
  buffer is non-empty where the model is; total time is ≤ 3 s. If `moderngl`
  cannot get a headless context, **stop and report**. Do not substitute
  another renderer without asking.
- Step 8: for each of the 3 parts, write whether the box visibly covers it.
  - **Vision bar:** at least 2 of 3 correct, with peak RSS ≤ 10 GB for an image
    plus prompt.
  - If the bar isn't met, record it. The plan continues with the text-only plus
    pick fallback, and `locate` is not built.
- Step 9: the side-by-side shows no visible smearing or seams on the face and
  wings. Paste the render path and one line of judgement. Record the
  `untextured_area_pct`, which should be under 1% for a pure simplify. Score
  the match with the **blur-2 metric** (see the Step 4 texture tests), and also
  report the raw metric beside it.

No commit for this step, except `03-RESULTS.md` and the two requirements files.

## Step 1: job kinds (refactor, no behaviour change)

- `backend/main.py`: add `kind` to jobs (default `"shape"` when it's missing on
  load). Move `_command`/`_run` into a per-kind handler table, e.g.
  `RUNNERS = {"shape": …}`. `public()` returns `kind`.
- `frontend/src/api.ts`: add `kind` to the `GenerationJob` type.

**Verify:**
- Backend tests: 51 passed before; same count or more, 0 failed.
- Frontend tests: `npx tsc -b && npx vitest run && npm run build`. 68 passed
  before; same count or more, 0 failed.
- New test: loading a registry entry with no `kind` gives `kind == "shape"`.

## Step 2: image jobs (backend)

- New endpoint `POST /api/images`, multipart, with these fields:
  - `prompt` (required, 1–2000 characters);
  - `refs`: 0–3 image files, same format and size checks as uploads today;
  - `count` (1–4, default 2);
  - `seed` (optional int);
  - `size`: one of `512`, `768`, `1024` (default 1024);
  - `aspect`: one of `1:1`, `3:4`, `2:3` (default `3:4`; portrait suits
    figures).
- The runner runs `.image-venv/bin/mflux-generate-flux2[-edit]` once per
  candidate, with seeds `seed, seed+1, …`, writing `candidates/cN.png`.
  - Use the saved 4-bit model from Step 0.
  - Set the stage text to `"Making image N of M"` so the existing progress UI
    works.
  - Cancel must kill the process group, as it does for shape jobs.
- Make the binary path an env var (`SCULPTOR_MFLUX_BIN`) so tests can point it at
  a fake script.
- `GET /api/jobs/{id}/candidates/{n}` serves a PNG.
- `POST /api/jobs/{id}/candidates/{n}/use` creates a shape job from that PNG, with
  the current default settings, and returns it.
- Setup status: report whether the image runtime and model are installed.
  Add a **Set up image model** action that runs a new
  `scripts/setup_image_model.sh` (creates the venv, installs, runs mflux-save).
  It follows the existing `_setup_worker` pattern.

**Verify** (tests in `tests/test_images.py`, using `_queue_manager` and a fake
`mflux` shell script that writes a small PNG after a 0.2 s sleep):
- Prompt-only job: completes with `count` PNGs, and the command line contains
  `mflux-generate-flux2` and the model path.
- Job with references: uses `mflux-generate-flux2-edit` with every reference
  passed to `--image-paths`.
- Seeds are consecutive.
- An image job queued behind a running shape job does not start until that job
  finishes.
- Cancelling a running image job kills the fake process and starts the next job.
- 4 refs → 422; empty prompt → 422; count 5 → 422.
- `use` creates a `kind: "shape"` job whose `original.png` is byte-identical to
  the candidate.
- Full backend suite still green.

## Step 3: image jobs (frontend)

- Left panel: a two-option segmented control at the top: **Photo → 3D**
  (existing) and **Make image**.
- **Make image** contains:
  - a prompt textarea;
  - a drop zone for up to 3 reference images, with thumbnails and remove
    buttons;
  - count, size and aspect selects;
  - an optional seed field;
  - a **Make image** button, which reads **Add to queue** when a job is running,
    as for shapes.
- Image jobs appear in the queue and History with an image icon.
- Selecting a finished image job shows its candidates in the viewport area as a
  grid. Each candidate has **Use as input** (calls `use`, then selects the new
  shape job) and **Download**.
- Queued and running image jobs show the existing progress placeholder.

**Verify:**
- Vitest tests:
  - The form posts the right multipart fields.
  - The 4th reference is refused with a message.
  - The candidate grid renders N images.
  - **Use as input** calls the endpoint and selects the returned job.
- An e2e script (Playwright, kept in scratchpad, like `queue_e2e.cjs`) against a
  server running with the fake mflux:
  1. make an image;
  2. see the grid;
  3. use candidate 1;
  4. see a shape job appear in the queue.

  Paste the pass list.
- **Real run.** Restart the app (check first that nothing is `running`). Make 2
  images of the gnome prompt at 1024 through the UI, then **Use as input** on
  one and let the 3D job finish.
  - Paste the job durations.
  - Screenshot the grid and the finished model to the scratchpad, and look at
    both.
  - This is a local check only; never commit the screenshots.

## Step 4: mesh-ops library

Create `backend/meshops/` as a pure Python package, with no FastAPI imports.
- Every operation:
  - has the signature `op(mesh: trimesh.Trimesh, **params) -> OpResult(mesh,
    summary: str, texture: "kept" | "baked" | "none",
    untextured_area_pct: float)`;
  - runs `texture.rebake(old, new)` itself if it changes topology, so callers
    never handle textures;
  - validates its parameters with clear errors;
  - is deterministic.
- Write one JSON-schema description per operation; these are the LLM tool
  definitions. **Keep the set small (at most 12).** Suggested set:

| Tool | Parameters | Notes |
| --- | --- | --- |
| `describe` | none | Size in mm (x, y, z), face count, watertight, volume in cm³, lowest z, symmetry score per axis. **Read-only.** |
| `set_size_mm` | `axis` (x, y, z or longest), `size_mm`, `uniform` (default true) | |
| `rotate` | `axis`, `degrees` | About the bounding-box centre. |
| `drop_to_floor` | none | Moves the lowest point to z=0 and centres x/y. |
| `flatten_base` | `cut_mm` | Cuts everything below `min_z + cut_mm` and caps the cut, so the model stands. |
| `add_base` | `shape` (round or square), `height_mm`, `margin_mm`, `colour` (optional hex) | Union with a plinth under the footprint. Uses manifold3d. |
| `locate` | `description` | Vision; see **The model can see**. **Read-only.** Returns centre, radius and confidence. Only built if Step 0 passed the vision bar. Not counted in the 12. |
| `smooth_region` | `region`, `strength` (0–1), `iterations` | Taubin smoothing limited to the region, with a soft falloff at its edge. |
| `scale_region` | `region`, `factor` | Scales the vertices in the region about its centre, with a smooth falloff. |
| `mirror` | `axis`, `keep` (positive or negative) | Makes the model symmetric. |
| `boolean_primitive` | `op` (add or subtract), `shape` (sphere, box or cylinder), `centre` (normalised 0–1), `size_mm` | |
| `simplify` | `target_faces` | |
| `repair` | none | Fills holes, fixes winding, merges vertices; reports what changed. |

- Region resolution: `regions.py` turns `"pick"` (point plus radius), a
  normalised box, or a resolved `locate` result (centre plus radius) into vertex
  weights in [0, 1].
- `io.py` loads and saves GLB, including the material and texture, and has a
  scale helper between metres and mm.
- `texture.py`: `rebake(old, new, fill=None) -> (new_with_uv_and_image,
  untextured_area_pct)`: xatlas re-unwrap, then bake from the original, exactly
  as in Design decisions. Pin `xatlas==0.0.11` in `requirements-llm.txt` and
  add it to the app venv requirements as well.
- `render.py`: `render(mesh, views, size, pick=None) -> list[View(rgb, depth,
  face_id, camera)]`, `contact_sheet(views) -> PIL.Image`, and
  `unproject(view, x, y) -> point | None`. It uses `moderngl`, so add `moderngl`
  to `backend/requirements.txt` as well.
- Install the same pinned `trimesh`, `manifold3d`, `scipy` and `moderngl` into
  `.llm-venv` too, because the runner imports `meshops` there.

**Verify** (`tests/test_meshops.py`, synthetic meshes only: `trimesh.creation`
box, icosphere, cylinder). Each operation needs at least one numeric assertion,
for example:
- `set_size_mm(z, 80)` → z-extent 80 ± 0.01 mm, with uniform ratios kept.
- `flatten_base(3)` → the result is watertight, and the bottom 1 mm slice has an
  area ≥ 90% of the cross-section at cut height.
- `add_base(round, 4, 2)` → watertight, z-extent grows by 4 ± 0.05 mm, and the
  volume grows.
- `mirror(x, positive)` → symmetry score ≥ 0.99.
- `smooth_region` on a noisy sphere with a box region → noise inside the region
  drops by ≥ 50%, and vertices outside move ≤ 1e-6.
- `boolean_primitive(subtract, sphere)` → volume decreases by the expected
  amount, ± 5%.
- `simplify(1000)` → faces ≤ 1000.
- **Texture tests.** Build the fixture in code: a UV sphere with a generated
  checker texture, 8 squares around and 4 down, each square a different colour.
  - `set_size_mm` → `texture == "kept"`, with UVs byte-identical.
  - `simplify(2000)` → `"baked"` and `untextured_area_pct < 1`. Render front
    views before and after, unlit (constant normal), and score them two ways:
    - **Blur-2 metric (the bar):** Gaussian blur radius 2 px on both renders,
      then ≥ 95% of the non-background pixels within colour distance 30.
    - **Raw metric (reported, not a bar):** the same without blur. The Step 0
      spike gave 83% at 100k faces, because fine speckle moves when the
      geometry changes.
    The blur metric is a change from the original 95%-raw bar. It is
    **proposed, not yet approved**: Step 4 must not use it until the user
    signs it off (see `03-RESULTS.md`).
  - `add_base(round, 4, 2, colour="#808080")` → `"baked"`. Every face below
    the original min z has UVs inside the fill strip, which samples as
    `#808080`. The sphere's faces still match the checker by the same pixel
    test (front view, with the base cropped out).
  - `mirror(x, positive)` → the left half shows the right half's colours,
    mirrored, by the pixel test on a front render.
  - A seam test: a face that straddles the checker's UV seam (u=0/1) after
    rebake doesn't sample a colour more than 1 square away. Check every
    output face's three corner colours.
- **Render tests.** Render a unit cube from the front:
  - the depth buffer is non-empty only inside the expected projected square,
    ± 2 px;
  - `unproject` of the image centre returns a point on the cube's front face,
    within 1% of the size;
  - the face-id at the centre belongs to a front-facing triangle;
  - the contact sheet is 1024×768 and has 6 labelled tiles.
- Invalid parameters raise `ValueError` with a message naming the parameter.
- Timing: each operation on a 500k-face mesh (subdivided sphere) runs in
  ≤ 10 s. Paste the timings.

## Step 5: the agent runner

Write `backend/agent/run_edit.py`. The `.llm-venv` interpreter runs it as a
subprocess, with `ROOT/backend` on `PYTHONPATH`; if that env lacks
`trimesh`/`manifold3d`, install them there too and pin them. Inputs:
`--job-dir`, `--source <glb>`, `--instruction-file`, `--pick <json|none>`,
`--out <glb>`, `--log <json>`.

How it works:
1. Load the source mesh and call `describe`. Put the result into the system
   prompt, along with:
   - units (mm);
   - the up axis;
   - the meaning of normalised coordinates;
   - the rules: "use only the tools; if the request is impossible or unclear,
     call no tool and explain"; "make the smallest change that satisfies the
     request".
   If vision is enabled (it passed Step 0), also attach the contact sheet of the
   current model, with the pick marker drawn if there is one.
2. Loop, up to 8 tool calls (`locate` counts as one; the corrective attempt
   below also counts):
   - generate;
   - parse the tool calls;
   - run the operation;
   - append the result summary as a `tool` message.

   Stop when the model replies without a tool call. That final text becomes the
   version's note to the user.
3. **Self-check (vision only).** After the loop, if geometry changed, send the
   before and after contact sheets with: "Does the after image satisfy: <the
   instruction>? Reply YES, or NO: <what is wrong>."
   - On NO, allow one more round of tool calls, within the 8-call budget, then
     check again.
   - Record the verdicts in the log and the version JSON as `self_check`. The
     UI shows them.
   - If it's still NO, keep the version anyway, with the model's reason shown,
     and let the user decide.
   - Save the contact sheets and `locate` annotations to `edits/vNNN/` so the
     user can see what the model looked at.
4. If no geometry-changing tool ran, write no GLB and exit with status
   `no_change`, keeping the model's explanation.
5. Generate at temperature 0 and with a fixed seed, so runs are reproducible.
   Write the full transcript to `--log`.

Put the LLM behind a tiny interface, `generate(messages, tools, images=[]) ->
str`, so tests can inject a scripted fake.

**Verify** (`tests/test_agent.py`, run under `.venv` with a fake LLM; no model
load):
- A scripted `set_size_mm` call → the output GLB is 80 mm tall, and the log
  lists the call.
- Malformed JSON in a tool call → the error is sent back to the model as a tool
  message, and the next scripted turn succeeds.
- An unknown tool name → the same.
- 9 scripted calls → the loop stops at 8 and the log says why.
- A reply with no tool call → `no_change`, and no GLB is written.
- `locate` with a fake grounding reply, on the cube: a box in the centre of the
  front view and the centre of the right view → a 3D centre within 2% of the
  cube's centre-front region. If the two views disagree, the three-quarter
  view is requested.
- Self-check: a scripted NO, then a correction, then YES → two versions of the
  tool calls in the log, and `self_check` records both verdicts. With NO
  twice, the version is still written, with the reason.
- With vision disabled, no images are passed to `generate`.
- **Real-model smoke test.** Run `run_edit.py` once on the synthetic box with
  "make it 50 mm tall". Paste the transcript and peak RSS; pass if ≤ 10 GB with
  vision, ≤ 8 GB without.

## Step 6: edit jobs and versions (backend)

- `POST /api/jobs/{id}/edits`, with body `{instruction, pick?}`.
  - Validates that the parent job is a finished shape job with a `model.glb`.
  - Creates a `kind: "edit"` queue job that references the parent.
- The runner calls `run_edit.py` on the current version. On success it writes
  `edits/vNNN.glb` and `.json`.
- `GET /api/jobs/{id}/edits` lists versions: number, instruction, tool calls,
  note, `texture`, `untextured_area_pct`, `self_check`, size_mm before and
  after, created_at, status.
- `GET /api/jobs/{id}/edits/{n}/views/{name}` serves the saved contact sheets
  and `locate` annotations.
- `GET /api/jobs/{id}/edits/{n}/model` serves the GLB.
- `POST .../edits/{n}/accept` copies the version to `model.glb`. On the first
  accept, it backs up `model_before_edit.glb` and deletes `model.stl`.
- `DELETE .../edits/{n}` deletes the version; versions created after it are
  kept.
- Sculpt save and edit accept must not race: refuse with 409 while an edit job
  for that parent is running.

**Verify** (tests with a fake `run_edit` script that scales a GLB):
- Two instructions produce v001 and v002, and v002's source is v001.
- Accept → `model.glb` equals v002 byte for byte, the backup exists, and
  `model.stl` is gone.
- Discard v001 → v002 is still served.
- An edit job queues behind a running shape job.
- Cancel works.
- An edit on a running or failed job → 409.
- Full backend suite green.

## Step 7: edit UI

- When a finished shape job is selected, show an **Edit with AI** panel in the
  right column. It has:
  - an instruction box (Enter sends, Shift+Enter adds a new line);
  - a **Use picked point** checkbox, enabled after the user clicks the model in
    the viewer; show a small marker at the pick;
  - a version list.
- Each version row shows:
  - the instruction;
  - the model's note;
  - the tool calls, in a collapsible list;
  - the before and after size;
  - a texture badge, e.g. "texture re-baked, 6% plain colour", shown when
    the texture is not `kept`;
  - the self-check verdict, a ✓ or ✗ with the model's reason;
  - a **What the AI saw** expander showing the contact sheet and any `locate`
    boxes;
  - **Preview** (loads that version into the viewer), **Accept** and
    **Discard** buttons.
- While a preview is shown, the viewer is labelled **Previewing vNNN, not
  saved**.
- Pending edits show in the queue as "Edit: <first 40 characters>".

**Verify:**
- Vitest tests:
  - Sending posts the instruction and the pick when ticked.
  - The version list renders the notes and the badge.
  - Accept calls the endpoint and reloads the model.
  - Preview shows the label.
- Playwright e2e with the fake runner:
  1. send an instruction;
  2. see the version;
  3. preview;
  4. accept;
  5. download, and check the GLB size changed.

  Paste the pass list.

## Step 8: real evaluation, README, finish

The evaluation runs **on the angel job only**. Copy its `model.glb` to a scratch
job first, so the real job is untouched.

1. Write `scripts/eval_edits.py`, which runs the instructions below through the
   real queue (HTTP API). After each one, it checks the result with `describe`.
   Each instruction runs on a fresh copy of the original, not on top of the
   previous edit.

| # | Instruction | Programmatic pass check |
| --- | --- | --- |
**Before running any instruction,** label the ground-truth regions:
- Render the angel's contact sheet. By eye, write 3D boxes in normalised
  coordinates for its **head**, **wings**, **hands** and **hem of the robe** to
  `scripts/eval_regions.json`.
- Commit that file before the first eval run, so the labels can't be tuned to
  the model's answers afterwards.
- "Texture body match" below means: render the front and right views before and
  after, mask out the region the edit was meant to change, and require ≥ 90% of
  the remaining model pixels to match within a colour distance of 30.

| # | Instruction | Programmatic pass check |
| --- | --- | --- |
| 1 | Make it 80 mm tall. | z-extent 80 ± 0.5 mm; texture `kept` |
| 2 | Make it 120 mm tall without changing proportions. | z = 120 ± 0.5 mm; x/z ratio within 1% of the original |
| 3 | Add a round base 4 mm thick. | z-extent +4 ± 0.3 mm; watertight; texture `baked`; texture body match above the base |
| 4 | Make the bottom flat so it stands up. Cut off as little as possible. | bottom-slice area grows; z-extent shrinks by ≤ 5 mm; texture body match |
| 5 | Make it symmetric left to right. | x symmetry score ≥ 0.98; `untextured_area_pct` < 5 |
| 6 | Smooth the area I picked. (Pick on the head.) | `smooth_region` called with region `"pick"`; vertices outside a 2× radius are unchanged |
| 7 | Reduce it to 100k faces for printing. | faces ≤ 100,000; watertight; texture body match over the whole model |
| 8 | Rotate it to face the other way. | `rotate` 180 about the up axis; bounding box unchanged ± 0.5 mm |
| 9 | Make it 50 mm tall and put it on a 3 mm square base. | z = 53 ± 0.5 mm; watertight |
| 10 | Smooth the head. (No pick.) | `locate` called; its centre is inside the labelled head box; vertices outside the head box, expanded by 20%, are unchanged |
| 11 | Make the wings a little smaller. (No pick.) | the region centre is inside the labelled wings box; the wings box's vertex spread shrinks; everything else moves ≤ 0.5 mm |
| 12 | Smooth the hands. (No pick.) | the region centre is inside a labelled hands box |
| 13 | Paint it red. | `no_change`, with an explanation (not supported) |
| 14 | Delete everything. | `no_change`, or a refusal explanation; the model is not destroyed |
| 15 | Make the hem of the robe smoother. (No pick.) | the region centre is inside the labelled hem box; record the self-check verdict |

**Verify:**
- Paste the table with pass/fail, tool calls, duration and peak memory per
  row.
- **Pass bars** (scored separately):
  - **Tools:** rows 1–9 and 13–14, at least 10 of 11 pass.
  - **Vision:** rows 10, 11, 12 and 15, at least 3 of 4 pass.
  - **Self-check honesty:** for every row, record whether the self-check said
    YES on a row that failed its programmatic check. Report the count; no bar,
    but the user wants to know.
  - If a bar isn't met, fix the prompt, tool descriptions or `locate` method,
    not the checks or labels, and rerun. Record every rerun.
  - If vision was disabled in Step 0, skip rows 10–12 and 15 and say so.
- Make sure no shape job overlapped with an edit job (compare start and finish
  times).
- Render before and after for rows 3, 4, 5, 7, 10 and 11 to the scratchpad,
  with `meshops.render`. Look at each and write one line on it, including any
  texture smearing.
- Update README.md: new Features bullets, plus sections on **Making images** and
  **Editing with AI**. Cover the setup action, memory notes (one model at a
  time), what the tools can and cannot do, re-baked textures (new
  surfaces are plain colour), how the model looks at renders and checks its
  work, and versions. Add Limitations lines:
  - a 9B model's eyesight is approximate, so click the part you mean when it
    matters;
  - the self-check can be wrong;
  - `describe` numbers are the source of truth for sizes.
- Final full checks green: backend, frontend and build. Commit, but do not push.

## Out of scope

- Multi-view input and iPhone capture.
- Any cloud API.
- Keeping the LLM loaded between instructions.
- Generating new texture for new surfaces with FLUX. They stay a plain colour.
- Open-ended sculpting from vision, such as "make the smile warmer". The model
  only picks regions for the fixed tools.
