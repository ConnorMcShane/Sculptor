# Plan 1: Code improvements

Audience: the implementing agent (Claude Haiku). Work through the steps in order.
Each step ends with **Verify**. Do not start the next step until every check in
**Verify** passes. Paste the actual command output for each check into
`docs/plans/RESULTS.md` under a heading for the step (create the file on first
use). If a check fails and you cannot fix it within the step, stop and report
what you tried; do not weaken the check.

## Ground rules

- Repo root: `/Users/connormcshane/Documents/projects/next-dimension` (called `ROOT`).
- Engine clone: `ROOT/engine/pixal3d-mlx` (git-ignored, upstream
  `https://github.com/lyonsno/pixal3d-mlx.git`, checked out at
  `abc9a2e9f18568887dab7cba9814ea101bd0a430` with local edits).
- Python for the app and its tests: `ROOT/.venv/bin/python`. Python for the engine:
  `ROOT/.inference-venv/bin/python`.
- Standard checks, used by many steps below:
  - Backend: from `ROOT`, `.venv/bin/python -m pytest tests -q` (11 pass today).
  - Frontend: from `ROOT/frontend`, `npx tsc -b && npx vitest run && npm run build`
    (7 tests pass today).
- Generated data lives in `~/Library/Application Support/Pixal3D Studio/generations/<job id>/`.
  Reference jobs used below:
  - `7453cae9-6655-40d7-9665-893237b06178`: the user's own face photo.
  - `0033fbde-5155-4850-b94f-a83dc5c82d95`: a stylised angel figure.
  - `0b928987-16a4-4c4f-890e-3a1f3054836d` and `1c780cdc-da36-4b7f-8c42-93ddca85c168`: the user as Santa.
- **Privacy:** never commit, push, upload or paste into any external service an
  image, mesh or render from these jobs. Use them for local checks only. Do not
  add any test fixture that contains a person's photo.
- Commit after each step: imperative subject, a body that says why, and the
  attribution trailer the session gives you. Do not push until the user asks.
- Before restarting the server (`./stop.sh && ./start.sh`), check that
  `curl -s localhost:8000/api/jobs` shows no job with status `running`.

## Step 1 (P0): make engine changes reproducible

**Problem.** All engine changes are in a git-ignored folder:
- the solid rebuild (`trellmlx/solid_mesh.py`, new);
- the seal probe that fixed the holey face;
- the solid-grid, smoothing, guidance and steps flags (`generate.py`,
  `generate_pixal3d.py` and `resume_pixal3d.py`, edited).

`scripts/setup_runtime.sh` clones upstream `--depth 1` at whatever is latest.
So a fresh clone gets none of these changes, and the backend then passes flags
(`--shape-steps`, `--solid-grid` and so on) that upstream rejects. Every new job
would fail with "unrecognized arguments".

**Design.** Keep our own modules in the repo as a normal package. Keep upstream
edits as one small patch, applied to a pinned commit.

1. Create `ROOT/engine_ext/sculptor_ext/__init__.py` (empty) and move
   `engine/pixal3d-mlx/trellmlx/solid_mesh.py` to `ROOT/engine_ext/sculptor_ext/solid_mesh.py`
   unchanged. Delete the copy in the engine.
2. In the engine, change the three imports `from trellmlx.solid_mesh import ...`
   (in `generate.py`, `generate_pixal3d.py` and `resume_pixal3d.py`; find them
   with `grep -rn "solid_mesh" engine/pixal3d-mlx --include=*.py`) to
   `from sculptor_ext.solid_mesh import ...`.
3. Backend: wherever it builds the engine environment (`env["PYTHONPATH"] = str(ENGINE_ROOT)`,
   twice in `backend/main.py`: `_run` and `_execute_resume`; check with grep), set
   `PYTHONPATH` to `f"{ENGINE_ROOT}{os.pathsep}{ROOT / 'engine_ext'}"`. Put that in one
   helper, `_engine_env()`, and use it in both places.
4. Create the patch of upstream edits, excluding generated egg-info:
   `git -C engine/pixal3d-mlx diff abc9a2e9f18568887dab7cba9814ea101bd0a430 -- generate.py generate_pixal3d.py resume_pixal3d.py > engine_patches/pixal3d-mlx.patch`
5. Add `scripts/refresh_engine_patch.sh`, which regenerates that patch with the
   same command, so later engine edits are captured the same way.
6. Rewrite the clone part of `scripts/setup_runtime.sh`:
   - `ENGINE_COMMIT=abc9a2e9f18568887dab7cba9814ea101bd0a430`.
   - If the engine folder is missing, run `git clone https://github.com/lyonsno/pixal3d-mlx.git`
     (no `--depth`, because a pinned commit must be reachable), then
     `git -C "$ENGINE_ROOT" checkout --quiet "$ENGINE_COMMIT"`.
   - Apply the patch idempotently. If `git -C "$ENGINE_ROOT" apply --reverse --check "$PATCH"`
     succeeds, it is already applied, so skip. Otherwise run `git apply --check`, then
     `git apply`. If `--check` fails, print a clear message naming the patch and exit 1.
   - Keep the existing `uv pip install` line.
7. README "Setup" section: one short paragraph saying the engine is pinned to
   that commit and patched from `engine_patches/`, and that engine edits must go
   through `scripts/refresh_engine_patch.sh`.

**Verify.**
- `bash -n scripts/setup_runtime.sh scripts/refresh_engine_patch.sh` prints nothing.
- Fresh-clone check, in a temp dir. This checks the patch only; it does not touch the venv:
  ```
  T=$(mktemp -d) && git clone -q https://github.com/lyonsno/pixal3d-mlx.git "$T/e" \
    && git -C "$T/e" checkout -q abc9a2e9f18568887dab7cba9814ea101bd0a430 \
    && git -C "$T/e" apply engine_patches/pixal3d-mlx.patch \
    && for f in generate.py generate_pixal3d.py resume_pixal3d.py; do cmp "$T/e/$f" "engine/pixal3d-mlx/$f" && echo "same $f"; done
  ```
  Expect `same generate.py`, `same generate_pixal3d.py` and `same resume_pixal3d.py`.
- Running `scripts/setup_runtime.sh` twice in a row on this machine succeeds both
  times; the second run reports the patch as already applied.
- `PYTHONPATH=engine/pixal3d-mlx:engine_ext .inference-venv/bin/python engine/pixal3d-mlx/generate_pixal3d.py --help`
  lists `--shape-steps`, `--texture-guidance` and `--solid-grid`.
- `PYTHONPATH=engine/pixal3d-mlx:engine_ext .inference-venv/bin/python -c "from sculptor_ext.solid_mesh import solidify_mesh; print('ok')"` prints `ok`.
- Standard backend and frontend checks pass.
- End-to-end: restart the server, then run one generation at resolution 512 from
  the app or API, with any non-person image you generate yourself (for example a
  simple coloured vase drawn with PIL). It completes, and its `generation.log`
  contains `Seal probe at`.

## Step 2 (P0): stop the floor grid from slicing through the model

**Problem.** In `frontend/src/ModelViewer.tsx`, `<Center>` puts the model's
centre at the origin, while `<gridHelper>` sits at y = -0.02. The grid plane cuts
through the middle of the model, so grid lines are drawn across the face. They
are visible in every front-view screenshot. Also, the `<Canvas>` default camera is
`[0, 0.4, 3.2]`, which is now the rear position, so the first frame flashes the
back before the view effect runs.

**Change.**
- Use `<Center top>` (drei: rests the model's bottom on y = 0) and set the grid
  `position={[0, -0.001, 0]}`.
- Because the model now sits above the origin, point the orbit target at the
  model's centre height. After `Center` (bounding box height `h`, already computed
  in `stats.dimensions[1]`), use `controls.current?.target.set(0, h / 2, 0)` and
  camera positions `[0, h/2 + 0.4, ±3.2]` and `[3.2, h/2 + 0.4, 0]`.
- Set the `<Canvas camera>` position to the front position `[0, 0.4, -3.2]`.

**Add a screenshot tool to the repo** (it currently lives only in a temp folder):
- `cd frontend && npm install --save-dev puppeteer-core`.
- Create `frontend/scripts/screenshot.cjs`. Arguments: `--job <id> --view front|side|rear --out <png> [--port 8000] [--theme light]`.
  It uses system Chrome at `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`,
  headless, with args `--use-gl=swiftshader --enable-unsafe-swiftshader --ignore-gpu-blocklist`
  and viewport 1440×900. Before load, it sets `localStorage['pixal3d-selected'] = id`
  and `localStorage['sculptor-theme'] = theme` with `page.evaluateOnNewDocument`.
  It waits 10 s for the GLB, clicks the button whose text is the view name, waits
  3 s, then saves the screenshot.

**Verify.**
- Standard frontend checks pass.
- After `npm run build` (the server serves `frontend/dist`, so no restart is
  needed), run
  `node frontend/scripts/screenshot.cjs --job 7453cae9-6655-40d7-9665-893237b06178 --view front --out /tmp/front.png`.
  Then open `/tmp/front.png` with your image-reading tool and confirm:
  - no grid lines cross the face;
  - the grid is visible below the model;
  - the face is shown, not the back of the head.

  Describe what you see in RESULTS.md. **Do not commit this image.**
- The same command with `--view rear` shows the back of the head.

## Step 3 (P1): fix number inputs that fight the user while typing

**Problem.** In `frontend/src/App.tsx` (Advanced options), these inputs clamp on
every keystroke:
- `shape-steps` and `texture-steps` (min 4): typing "20" first sends "2", which
  clamps to 4, so the field then reads "40" or "4".
- `smoothing-passes`, `shape-guidance` and `texture-guidance` have the same
  pattern. It's less visible there because 0 is allowed.

**Change.** Add a small component `NumberField` (new file `frontend/src/NumberField.tsx`)
with props `{ id, value, min, max, step, integer, onCommit }`:
- It keeps a local string state while the user types.
- On blur or Enter, it parses the string, clamps to [min, max] (rounding if
  `integer`), calls `onCommit`, and resets the text to the committed value.
- On Escape, it reverts.

Use it for all five inputs above, plus `seed` (0 to 2147483647, integer).

**Verify.**
- New tests in `frontend/src/NumberField.test.tsx` (vitest and Testing Library, `userEvent`):
  1. Type "20" into a field with min 4, max 40 and tab away: `onCommit(20)` is
     called once and the field shows "20".
  2. Type "99": commits 40.
  3. Type "1": commits 4.
  4. Type "abc" and blur: reverts to the previous value and does not call `onCommit`.
  5. A float field (step 0.5, min 0, max 20): type "7.25", blur, commits 7.25.
     Guidance fields allow any value in range; the step only drives the spinner.
- Standard frontend checks pass (7 old tests plus 5 new).

## Step 4 (P1): make the seal probe faster

**Context.** `solid_mesh._probe_seal` voxelizes the full raw mesh (6 to 10 million
triangles) on a 256 grid. That took 16 to 25 s on the four reference meshes,
almost all of it in `_voxelize_surface`. At the probe grid, every raw triangle is
smaller than a probe voxel, because raw edges are about 1/1024 of the extent.
So marking only the vertex voxels gives the same shell: adjacent vertices land
in 26-adjacent voxels.

**Change.**
- In `_SurfaceGrid.__init__`, add `vertices_only=False`. When it is True, mark
  the voxel of every vertex (`floor((v - origin) / pitch)`) instead of calling
  `_voxelize_surface`.
- In `_probe_seal`, pass `vertices_only=True` only when the 99th percentile of
  triangle edge length is under 0.5 × the probe pitch; otherwise keep the
  current path.
- Log the probe time.

**Tooling for this step and Plan 2.** Create
`ROOT/engine_ext/tools/decode_raw_mesh.py JOB_DIR OUT.npz`. It loads
`JOB_DIR/checkpoints/shape_latent` with `trellmlx.checkpoint.load_checkpoint`,
then decodes it with the same code as `engine/pixal3d-mlx/resume_pixal3d.py`
(the Stage 3 decode lines and `decoder_output_to_mesh`). It saves `vertices` and
`faces` arrays into OUT.npz and prints `raw mesh <V>V <F>F`. Run it with the
engine python and `PYTHONPATH=engine/pixal3d-mlx:engine_ext`. Decoding takes
about 2 minutes per job.

**Verify.**
- `decode_raw_mesh.py` on job 7453 prints exactly `raw mesh 3,879,325V 7,790,826F`
  (or the same numbers without separators). This matches that job's `generation.log`.
- Decode all four reference jobs to `/tmp/raw_<first 8 chars>.npz`, then run the
  probe through the public API:
  `solidify_mesh(v, f, grid_res=G, taubin_iterations=6)`, with G = 1024 for 7453,
  0b928987 and 1c780cdc, and G = 768 for 0033fbde. Expected chosen seals, measured
  before this change: 7453 → 36, 0033fbde → 18, 0b928987 → 24, 1c780cdc → 24.
  The log line `Using seal N voxels` must match all four.
- The probe takes under 5 s on each. Record the times.
- The 7453 result keeps `volume / convex hull volume` at or above 0.70 (measured
  0.756 before the change) and `genus = (2 - euler_number) // 2` at or below 2
  (measured 1).

## Step 5 (P1): tests for the solid rebuild

The rebuild is the most important geometry code and has no tests. Add
`tests/test_solid_mesh.py`. The backend venv needs `scikit-image`, so add
`scikit-image>=0.22` to `backend/requirements-dev.txt` and install it. Make the
import work with `sys.path.insert(0, str(ROOT / "engine_ext"))` at the top of the
test module. Keep each test under 20 s by using `grid_res=128`.

Tests:
1. **Closed sphere.** Use `trimesh.creation.icosphere(subdivisions=4, radius=1)`.
   The result is watertight, `abs(volume - 4/3·π) / (4/3·π) < 0.03`, genus 0, and
   the log contains `Using seal 3 voxels` (base seal at grid 128).
2. **Shredded sphere** (reproduces the real failure). Start from an icosphere
   (subdivisions=5) and delete every face whose centroid lies within `w/2` of any
   of the planes x = k·0.4, y = k·0.4 or z = k·0.4 (k integer). That splits the
   surface into separate patches with slits of width `w` between them. Capping
   each patch's boundary does not close the slits.

   Pick `w` so that the base seal leaks but a wider seal closes the gaps (start
   from 10 voxels at grid 128, so w ≈ 0.16; adjust and record the value used).
   Assert:
   - the chosen seal is greater than the base (3);
   - the result is watertight;
   - volume is at least 0.85 × the sphere volume;
   - genus is at most 1.

   Also assert that `seal_voxels=3` forced gives volume at most 0.3 × the sphere
   volume. This proves the test really reproduces the hollow-skin failure.
3. **Fixed seal.** With `seal_voxels=5` explicitly set, the log contains no
   `Seal probe` line.

**Verify.** `.venv/bin/python -m pytest tests -q` passes, with 3 new tests and
14 in total.

## Step 6 (P1): split App.tsx

`frontend/src/App.tsx` is 1,649 lines with about 15 components in one file. Move,
without changing behaviour:
- `UploadPanel` to `components/UploadPanel.tsx`
- `SettingsPanel` and `Toggle` to `components/SettingsPanel.tsx`
- `GenerationProgress` and `stageIsReached` to `components/GenerationProgress.tsx`
- `DiagnosticsPanel` to `components/DiagnosticsPanel.tsx`
- `HistoryPage` to `pages/HistoryPage.tsx`
- `StatusPage` and `StatusCard` to `pages/StatusPage.tsx`
- `SettingsPage` to `pages/SettingsPage.tsx`
- `SetupScreen` and `SetupCheck` to `pages/SetupScreen.tsx`
- `formatBytes`, `formatDuration`, `dateLabel` and `errorText` to `format.ts`

Keep `App` and `NavButton` in `App.tsx`.

**Verify.**
- Standard frontend checks pass, and `wc -l frontend/src/App.tsx` is under 700.
- Visual check with the screenshot tool: take `front` screenshots of job
  0033fbde before and after the move, then compare them with Python and PIL.
  The share of pixels whose RGB differs by more than 16 must be under 1%. The 3D
  canvas can differ slightly; if it fails only inside the viewport box, also
  compare with the canvas masked out. Report the numbers.

## Step 7 (P1): one subprocess runner in the backend

`JobManager._run` and `JobManager._execute_resume` repeat the same code: Popen
into the log, record the pid, wait, map the return code to a status, and handle
errors. Extract `_execute(job, command, *, success_stage="Complete")`, and make
both callers use it. Plan 2 adds a third caller.

**Verify.**
- Existing backend tests pass.
- Add a test that monkeypatches `subprocess.Popen` with a fake whose `wait()`
  returns 0 and then 1. Assert the job ends `completed` with stage `Complete` in
  the first case, and `failed` with the `error` field set in the second, for both
  the generate path and the resume path.

## Step 8 (P2): install the MoGe camera weights

Every generation log on this machine says:
`MoGe unavailable (MoGe weights not found in HF cache. Run: huggingface-cli download Ruicheng/moge-2-vitl), falling back to default FOV.`
So every model is reconstructed with a fixed 49.1° field of view. That can distort
proportions; whether it affects likeness is untested.

**Change.**
- Add the download of `Ruicheng/moge-2-vitl` to `scripts/download_models.sh`,
  following the existing download pattern in that script. Check the model's
  licence on its Hugging Face page and record it in RESULTS.md.
- The backend's `inspect_setup` reports whether the MoGe weights are present, and
  the Status page shows a row for it.

**Verify.**
- After running the download, a 512 generation of your own non-person test image
  logs a MoGe camera estimate line (not `falling back to default FOV`), and its
  `checkpoints/camera.json` `camera_angle_x` differs from `0.8575560450553894`.
- Backend test for the new status field passes.

## Step 9 (P2): continuous integration

Add `.github/workflows/ci.yml`. On push and pull request, run two jobs on `ubuntu-latest`:
- **backend:** Python 3.12; `pip install -r backend/requirements.txt -r backend/requirements-dev.txt`;
  `python -m pytest tests -q`.
- **frontend:** Node 22; `npm ci`, `npx tsc -b`, `npx vitest run` and `npm run build`
  in `frontend`.

No engine or GPU is needed. The solid-mesh tests from Step 5 run there too,
because they need only numpy, scipy, trimesh and scikit-image.

**Verify.** After the user allows a push: `gh run list --limit 1` shows the run
`completed` / `success`. Until then, check the YAML parses with
`.venv/bin/python -c "import yaml,sys; yaml.safe_load(open('.github/workflows/ci.yml'))"`
(install `pyyaml` into `.venv` if missing).

## Out of scope for this plan

- Memory: `solid_mesh._close_and_fill` labels a 1024³ grid as int32, which is
  about 5 GB. That works on this 17 GB machine but is the largest allocation in
  the rebuild. Only measure it (peak RSS from `/usr/bin/time -l` on the Step 4
  run) and record the number. Don't change it.
- Deleting the old GitHub repo and the local `backup/pre-squash` branch is the
  user's call.
