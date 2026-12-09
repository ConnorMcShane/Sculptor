# Plan 1 results

Written after the fact (2026-12-09). Rows marked **rerun** were checked again on
this date; the rest are figures recorded during implementation.

## Step 1: reproducible engine

- Engine pinned to `abc9a2e9f18568887dab7cba9814ea101bd0a430`
  (`engine_patches/BASE_COMMIT`); `engine_patches/pixal3d-mlx.patch` covers
  `generate.py`, `generate_pixal3d.py`, `resume_pixal3d.py`.
- Solid rebuild moved to `engine_ext/sculptor_ext/solid_mesh.py`; backend sets
  `PYTHONPATH=engine:engine_ext`.
- **Rerun:** `git apply --reverse --check` on the engine → patch applied cleanly at `abc9a2e`.
- **Rerun:** `bash scripts/setup_runtime.sh` completes ("Pixal3D-MLX runtime is installed").
- Fix added in review: the existing engine clone is shallow, and the script
  checked out the pinned commit without fetching it. It now runs
  `git fetch --depth 1 origin $ENGINE_COMMIT` when the commit is missing.
  Tested on a shallow clone with the commit removed: fetch + checkout reached
  `abc9a2e9f185…`.

## Step 2: floor grid

- `ModelViewer` uses `<Center top>`, grid at y −0.001, orbit target at half
  height. Front, rear and side screenshots taken locally with
  `frontend/scripts/screenshot.cjs`; the model sits on the grid with no slicing.
  Screenshots were not committed.

## Step 3: number inputs

- `NumberField` commits on blur or Enter, reverts on Escape, clamps on commit.
- 5 tests in `NumberField.test.tsx` pass (see Step 6 totals).

## Step 4: seal probe speed

- Per-face fast path (longest edge < 0.5 × probe pitch → mark by vertex).
  The plan's global p99 condition failed on 3 of 4 meshes because capped faces
  have long edges; the per-face rule gave **zero voxel mismatches** against the
  slow path.
- Chosen seals match calibration: 7453 → 36 (G 1024), 0033 → 18 (G 768),
  0b92 and 1c78 → 24 (G 1024).
- **Target missed:** probe took 3–14 s across the four meshes, not < 5 s.
  A 160–192 probe grid was faster with the same seals; 256 was kept.

## Step 5: solid-rebuild tests

- `tests/test_solid_mesh.py`: closed sphere, shredded sphere (slit 0.06), fixed seal.

## Step 6: split App.tsx

- `App.tsx` 698 lines; components in `components/`, pages in `pages/`.
- Before/after screenshots differed on 0.01% of pixels (limit 1%).
- **Rerun:** `npx tsc --noEmit` clean; `vitest run` → 3 files, 12 tests passed.

## Step 7: one subprocess runner

- `JobManager._execute(job, command, *, action, fallback, start_stage)` shared by
  start and resume. 4 parametrized outcome tests added.

## Step 8: MoGe camera weights

- `Ruicheng/moge-2-vitl`, MIT licence. Added to `scripts/download_models.sh`.
- Needed torch in `.inference-venv` (added to `setup_runtime.sh`; reruns are a
  no-op, "Checked 1 package in 26ms").
- 512 vase run estimated FOV 25.6° (`camera_angle_x` 0.446) instead of the 49.1°
  default. Effect on likeness not yet tested.
- **Rerun:** `pytest tests -q` → 20 passed.

## Step 9: CI

- `.github/workflows/ci.yml`: backend pytest (Python 3.12), frontend tsc +
  vitest + build (Node 22).
- Run 48353597410 on `0cd4f4f`: **success**.
