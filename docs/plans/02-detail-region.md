# Plan 2: Detailed region refinement

Audience: the implementing agent (Claude Haiku). The same ground rules as
`docs/plans/01-code-improvements.md` apply: paths, the two Python venvs, the
standard checks, the privacy rule, RESULTS.md logging, commit per step and no
push until asked. **Plan 1, Step 1 (engine_ext package and engine patch) must be
finished first**, because all new engine-side code goes in
`ROOT/engine_ext/sculptor_ext/`, and upstream edits go in the patch.

## What the feature does

On a finished generation, the user drags a box over part of the source image,
for example the face. Sculptor then:

1. Crops that region from the original photo and reconstructs it as its own
   model. The network now sees the region at full input size, so it puts far
   more of its capacity into it. The user's close-up head test showed this gives
   a much better likeness.
2. Aligns that detail model to the full model.
3. Replaces the full model's surface inside the box with the detail surface,
   blended smoothly at the box edge, and rebuilds one closed, printable mesh.
4. Re-bakes the texture and replaces the job's model. The previous model is kept
   as a backup.

**What it does not do (state this in the UI tooltip and README).** The merged
mesh uses the full model's voxel grid (1024 at most). The gain is likeness and
cleaner shapes in the region, not more voxels. A finer grid inside the region is
future work.

## Facts already verified (do not re-derive; do re-check in Step 1)

- **Mesh frame.** `trellmlx.mesh_extract.decoder_output_to_mesh` returns vertices
  in a frame inside [-0.5, 0.5]³ (call it the *grid frame*). The GLB export later
  maps (x, y, z) → (-x, y, -z) (`to_pixal3d_glb_frame`). All geometry work in
  this plan happens in the grid frame, on raw or solidified vertices, never on
  GLB vertices.
- **Camera.** The camera sits on the +z axis of the grid frame and looks toward
  -z. Image right is +x and image up is +y. For a preprocessed image of side `R`
  pixels, and `fov = camera_angle_x`, `d = distance` from
  `checkpoints/camera.json` (today always fov 0.8575560450553894 rad and
  d 1.0937500142266299):
  ```
  f     = R / (2 * tan(fov / 2))
  depth = d - z
  u     = f * x / depth + R / 2        # pixel column, left to right
  v     = -f * y / depth + R / 2       # pixel row, top to bottom
  ```
  The front-facing surface is the one with the largest z.

  This was checked by projecting raw mesh vertices and comparing the result with
  the foreground of `model_preprocessed.png` (pixels with grey value > 8):
  silhouette IoU was 0.973 on job 7453cae9 (R = 392) and 0.885 on job 0033fbde
  (R = 1104). The angel scores lower because of thin details.
- **Preprocessed image.** `model_preprocessed.png` comes from
  `trellmlx.preprocess.preprocess_image(original, crop_scale=1.1)`:
  1. Downscale the original by `s0 = min(1, 1024 / max(W, H))`.
  2. Run rembg, then find the alpha bounding box (alpha > 0.8·255).
  3. Crop a square: centre = bounding-box centre, `side = int(max(bw, bh) * 1.1)`,
     box `(cx - side//2, cy - side//2, cx + side//2, cy + side//2)`.
  4. Premultiply alpha, so the background is black.

  `R` can be above 1024 (1104 for the angel).
- **Shape checkpoints.** Every reference job has `checkpoints/shape_latent.npz`,
  `camera.json`, `mesh.npz` (the final simplified mesh, not the raw one) and
  `texture.npz`. `engine_ext/tools/decode_raw_mesh.py` (Plan 1, Step 4) rebuilds
  the raw mesh from `shape_latent`.
- **Timings on this machine** (from logs): at 512, sparse structure 224 s and
  shape LR 207 s. At 1024 the shape HR stage adds 1,496 s. Shape decode 117 s,
  solidify 92 to 124 s at 1024, UV unwrap 72 s. Texture sampling plus decode is
  roughly 15 to 20 min.

## Step 1: geometry helpers and preprocess metadata

Create `engine_ext/sculptor_ext/camera_geometry.py`:
- `project(points, camera, R) -> (u, v, depth)`: the formulas above. `camera` is
  the dict from `camera.json`; `points` is an [N, 3] array.
- `preprocess_geometry(original_path) -> dict`, which repeats the preprocessing
  steps above and returns:
  - `{"scale": s0, "crop": [x0, y0, x1, y1]}`, the crop box in downscaled pixels;
  - `"size": R`;
  - `"alpha"`: the downscaled-original alpha as a uint8 array.

  Reuse rembg exactly as `trellmlx/preprocess.py` does. Do not edit upstream
  `preprocess.py`; copy the bounding-box logic.
- `original_to_preprocessed(px, meta)` and `preprocessed_to_original(px, meta)`:
  for points, `q = p * s0 - [x0, y0]`, and its inverse.

**Verify** (local script only, not committed, because it uses real jobs):
- For jobs 7453cae9 and 0033fbde, rebuild the preprocessed image from
  `original.png` with your metadata (crop, then premultiply). Compare it with the
  saved `model_preprocessed.png`: same size, and mean absolute difference ≤ 2 grey
  levels. rembg is expected to be deterministic. If it is not, report the
  difference and stop.
- Reproduce the silhouette IoU: 7453cae9 ≥ 0.95 and 0033fbde ≥ 0.85, using raw
  meshes from `decode_raw_mesh.py`. Paint each projected vertex's pixel, then
  apply `scipy.ndimage.binary_closing(iterations=3)`.
- Committed unit test `tests/test_camera_geometry.py`, synthetic only:
  - `project` of the point (0, 0, 0) lands at (R/2, R/2).
  - A point with x > 0 lands right of centre, and y > 0 lands above centre
    (v < R/2).
  - `original_to_preprocessed` followed by `preprocessed_to_original` returns the
    same points (round-trip).

## Step 2: build the detail input image

Create `engine_ext/sculptor_ext/detail_input.py` with a CLI:
`python -m sculptor_ext.detail_input --job-dir DIR --box X0 Y0 X1 Y1 --out DIR/detail`.
`--box` is in `original.png` pixels.

1. `meta = preprocess_geometry(DIR/original.png)`. Map the box to preprocessed
   pixels (`box_q`).
2. Window, in preprocessed pixels: centre = box centre,
   `W = 1.3 * max(box width, box height)`. The 30% margin keeps the crop's own
   edge artefacts outside the area that is merged.
3. Map the window back to *original* pixels, to crop at full resolution:
   - Alpha: upsample `meta["alpha"]` to the original size (bilinear).
   - Crop the square window from the original RGB and the upsampled alpha,
     padding with black and alpha 0 where the window leaves the image.
   - Premultiply, then resize to 1024 × 1024 with LANCZOS.
   - Save `detail_input.png`.
4. Write `detail.json`, containing:
   - `box_original`;
   - `box_preprocessed`;
   - `window_preprocessed: {cx, cy, side}`;
   - `global_R`;
   - `camera` (copied from `checkpoints/camera.json`);
   - `detail_R: 1024`.

**Verify.**
- Run it on job 7453cae9 with a box around both eyes and the nose. Open
  `original.png` with your image tool, choose the box and record it.
- Open `detail_input.png` and confirm it shows that region, centred, with black
  outside the person. Describe this in RESULTS.md; do not commit the image.
- Round-trip check: projecting the window corners from detail pixels back to
  preprocessed pixels lands on the window corners in `detail.json`, within 1 px.
- Committed synthetic test: a 200 × 100 RGBA image with a red square at a known
  position, and a box around it. The output contains the red square centred,
  and `window_preprocessed` matches the hand-computed values.

## Step 3: run the detail reconstruction (shape only)

Patch upstream `generate_pixal3d.py` (then refresh the engine patch):
- Add `--raw-mesh-out PATH`. Right after
  `vertices, faces = decoder_output_to_mesh(...)` and its `Extracted:` log line,
  if the flag is set: save `np.savez(PATH, vertices=vertices, faces=faces)`, print
  `Raw mesh saved: PATH`, and exit with status 0. That skips cleanup and the
  texture stages.
- Check with `--help` which unit `--fov` uses. Pass the global camera's
  `camera_angle_x` in that unit, so both passes share one camera model and the
  alignment start point below is valid.

Command, run with `PYTHONPATH=ENGINE_ROOT:ROOT/engine_ext` from `ENGINE_ROOT`:
```
generate_pixal3d.py --image DIR/detail/detail_input.png --no-rembg --resolution 512 \
  --fov <global fov> --seed <job seed> --shape-steps <job> --shape-guidance <job> \
  --output DIR/detail/unused.glb --raw-mesh-out DIR/detail/raw_mesh.npz
```

**Verify.**
- It finishes, and the log ends with `Raw mesh saved:`. `raw_mesh.npz` holds more
  than 100,000 faces.
- Record the wall time. The estimate is 8 to 12 minutes at 512; this is not yet
  measured.
- Projecting the detail raw vertices with the *detail* camera (R = 1024) onto
  `detail_input.png` gives a silhouette IoU ≥ 0.85 with its foreground. This is
  the same check as Step 1, in the detail frame.

## Step 4: align the detail mesh to the full model

Create `engine_ext/sculptor_ext/region_merge.py` with
`align_detail(global_v, detail_v, info, log) -> dict`. `info` is the
`detail.json` content, and both vertex arrays are raw grid-frame vertices.

1. **Front points.** For a point set and camera, project into pixels and keep
   points inside a pixel rectangle. Bin them into a 128 × 128 grid over that
   rectangle. In each cell, keep the points within 2 voxels (2/1024) of the
   cell's largest z.
   - For the global set: the rectangle is the user box in preprocessed pixels,
     shrunk by 10% per side.
   - For the detail set: the same box, mapped into detail pixels, with the
     detail camera and R = 1024.
2. **Starting transform.** The detail frame maps to the global frame by uniform
   scale `s`, no rotation, and translation `t`. Let
   `z_front` = median z of global front points and `depth_c = d - z_front`. With
   window `(cx, cy, W)` and `R_g = global_R`:
   ```
   s  = (W / R_g) * (depth_c / d)
   tx = (cx - R_g / 2) * depth_c / f_g
   ty = -(cy - R_g / 2) * depth_c / f_g
   tz = z_front - s * median(z of detail front points)
   ```
   where `f_g = R_g / (2 tan(fov/2))`.
3. **Refine.** Apply the starting transform to the detail front points, subsampled
   to at most 100,000. Then run
   `trimesh.registration.icp(source, target, initial=np.eye(4), threshold=1e-6, max_iterations=50, reflection=False, translation=True, scale=True)`,
   with target = global front points, subsampled to at most 200,000. Compose the
   result with the start transform to get one 4 × 4 matrix `T` (detail → global).
   Check that its rotation part is close to identity: angle under 10°. Otherwise
   fail with the message "alignment rotated by N degrees".
4. **Quality.** `median_err` = median distance from transformed detail front
   points to their nearest global front point (scipy `cKDTree`), in voxels of
   1/1024. Return `{"T": T.tolist(), "scale": ..., "median_err_voxels": ..., "rotation_deg": ...}`
   and save it into `detail.json` under `"alignment"`.

**Verify.**
- Committed synthetic test `tests/test_region_align.py`:
  - Global: a height field `z = 0.3 + 0.03 * sin(12x) * cos(9y)` sampled on a
    400 × 400 grid over [-0.25, 0.25]², as points.
  - Detail: the points inside the box, mapped by a known inverse similarity
    (s = 1/3 and a non-zero translation), plus noise with σ = 0.0005.
  - Give `align_detail` a synthetic `info` with a matching camera and window.
    It must recover s within 0.5% and t within 0.001.
  - Separately, perturb the start translation by 0.01; it still converges within
    the same tolerance.
- Real run on 7453cae9 (Step 3 output): record `scale`, `rotation_deg` and
  `median_err_voxels`. Target: `median_err_voxels` ≤ 4 and rotation ≤ 5°. If the
  target is missed, do not tune thresholds to pass. Record the numbers and stop;
  the merge in Step 5 relies on this.
- Overlay check: project the transformed detail front points with the global
  camera. At least 95% must land on foreground pixels of `model_preprocessed.png`
  and inside the window.

## Step 5: merge into one solid

**Refactor `engine_ext/sculptor_ext/solid_mesh.py` without changing behaviour.**
- `solidify_grid(vertices, faces, grid_res, *, seal_voxels=None, min_component_fraction=0.001, log=print) -> SolidGrid`,
  a dataclass with `solid`, `origin`, `pitch` and `seal`. This covers capping, the
  probe, the full-grid loop and the small-body drop.
- `surface_from_field(field, origin, pitch, taubin_iterations) -> trimesh.Trimesh`,
  covering marching cubes, orientation and Taubin smoothing.
- `solidify_mesh(...)` becomes: `solidify_grid`, then Gaussian blur, then
  `surface_from_field`.

Regression check: with `taubin_iterations=6`, the raw mesh of 0033fbde at grid 768
still gives 1,184,493 vertices. The raw mesh of 7453cae9 at grid 1024 still picks
seal 36 and gives 4,183,965 vertices. Both values were measured before the
refactor.

**Add `merge_detail(global_v, global_f, detail_v, detail_f, info, grid_res, taubin_iterations, log) -> (V, F)`
in `region_merge.py`:**

1. `G = solidify_grid(global_v, global_f, grid_res)`.
2. **Detail as a closed mesh in the global frame.**
   `Dg = solidify_grid(detail_v, detail_f, 512)`, then
   `Dm = surface_from_field(gaussian(Dg.solid, 1.2), Dg.origin, Dg.pitch, 0)`.
   Transform `Dm.vertices` by `T` from the alignment.
3. **Sub-grid.** Take the axis-aligned box of the transformed `Dm` and intersect
   it with the global grid's index range. Expand it by 8 voxels and clip.
   - If it has more than 150 million voxels, fail with "region too large".
   - Voxelize `Dm`'s surface into a boolean sub-grid using the global origin and
     pitch, offset by the sub-grid's start index. Reuse `_voxelize_surface`.
   - Flood the exterior with `_close_and_fill(..., seal=1, min_component_fraction=0)`
     to get `solid_d`.
4. **Weights,** per sub-grid voxel centre `c` (grid frame), all in float32:
   - Box weight: `(u, v) = project(c, camera, global_R)`. With `e` = the smallest
     distance in pixels from (u, v) to the user box's edges (negative outside),
     `w_box = clip(e / (0.15 * min(box_w, box_h)), 0, 1)`.
   - Surface band: `sd = edt(solid_g_sub) - edt(~solid_g_sub)` in voxels
     (`scipy.ndimage.distance_transform_edt`), with `B = round(0.04 * grid_res)`.
     `w_band = clip((B - |sd|) / (0.5 * B), 0, 1)`.
     This makes the detail replace only the surface layer, so its back side and
     the full model's interior are never touched.
   - `w = gaussian_filter(w_box * w_band, 2)`.
5. **Field.** `F = gaussian(G.solid.astype(float32), 1.2)`; this is exactly what
   `solidify_mesh` does today. In the sub-grid,
   `F_sub = (1 - w) * F_sub + w * gaussian(solid_d.astype(float32), 1.2)`.
   Run one `surface_from_field(F, ...)` and return its vertices and faces.
   Because it is a single marching-cubes pass over one field, the seam is closed
   by construction.
6. Log `Detail merged: sub-grid AxBxC, weight>0.5 voxels N, volume change X%`.

**Verify.**
- Committed synthetic test `tests/test_region_merge.py`, at grid 128:
  - Global: an icosphere of radius 1.
  - Detail: the same sphere plus a bump sphere of radius 0.15 centred at
    (0, 0, 1.05), expressed in a detail frame by a known similarity (s = 1/3).
  - Feed `merge_detail` the exact `T` and a synthetic camera (d = 3, fov 49.1°,
    R = 512), with the box around the bump's projection.

  Assert:
  - the result is watertight, with one body and genus 0;
  - the largest z is 1.20 ± 2 voxels (it was 1.0 before the merge);
  - vertices with z < 0 are within 0.5 voxel of the global-only `solidify_mesh`
    result (cKDTree distance);
  - the volume increase is within ±25% of the bump volume that sticks out.
- Real run on 7453cae9 at grid 1024, with Step 4's alignment:
  - the result is watertight;
  - the body count equals the global-only result's;
  - the volume change is under 5%;
  - for merged vertices that project outside the box expanded by the feather
    width, 99% lie within 1 voxel of the global-only mesh.

  Record peak memory with `/usr/bin/time -l`; it must stay under 12 GB on this
  17 GB machine.

## Step 6: pipeline wiring

Patch upstream files, then refresh the engine patch.

1. **`generate.py` `_cleanup_and_simplify_mesh`:** add the parameter
   `solidify_fn=None`. When it is set, call `vertices, faces = solidify_fn(vertices, faces)`
   instead of `solidify_mesh(...)`, and keep everything after it (simplify and
   orientation) unchanged.
2. **`resume_pixal3d.py`:**
   - Add `--detail DIR`. When given, load `DIR/raw_mesh.npz` and
     `DIR/detail.json`. If `"alignment"` is missing, run `align_detail` and save
     it. Pass
     `solidify_fn=lambda v, f: merge_detail(v, f, dv, df, info, grid_res, smoothing_passes, log)`.
   - Add `--reuse-texture`. First inspect what `checkpoints/texture.npz` holds
     (`np.load(...).files`) and record it. It is saved right after the texture
     decode, so it should hold the decoded voxel attributes and coordinates. Load
     them in place of the texture sampling and decode (Stages 4 and 5), and go
     straight to the bake. The texture latent depends only on the global shape
     tokens, which the merge does not change, so this is valid.

     If the checkpoint does not hold what the bake needs, implement
     `--reuse-texture` for whatever it does hold, record what it skips, and say so.
3. **Backup.** Before writing `model.glb`, copy the existing file to
   `model_before_detail.glb`, but only if that backup does not exist yet, so
   repeated refinements always keep the original.

**Verify.**
- On job 7453cae9, run `resume_pixal3d.py` with the job's settings plus
  `--detail <dir> --reuse-texture`. Use an engine-python script, not the app.
  - It completes; the log contains `Detail merged:`; the wall time is recorded.
    Target: under 12 minutes with texture reuse, but report whatever it is.
  - The GLB loads in trimesh.
  - The final `checkpoints/mesh.npz` has 0 open edges after merging vertices by
    position.
- Screenshot both models with `frontend/scripts/screenshot.cjs --view front`.
  For the before image, temporarily copy `model_before_detail.glb` over
  `model.glb`, then restore it. Describe the face difference in RESULTS.md. Do
  not commit either image.
- Without `--detail`, the resume output still has the same vertex count as
  before this step: no regression.

## Step 7: backend endpoint

In `backend/main.py`:
- `POST /api/jobs/{job_id}/detail`, body
  `{"box": [x0, y0, x1, y1], "resolution": 512 | 1024}` (`DetailRequest`, a
  pydantic model; resolution defaults to 512).
  - **Validation:** the job exists and is `completed`; `checkpoints/shape_latent.npz`
    exists; no job is active (409 otherwise). The box is inside the original
    image, each side is at least 32 px, and its area is at most 80% of the image
    (422 otherwise, with a plain message).
  - **Flow:** set the job to `running` with stage `Preparing region` and save the
    request under `job["detail"]`. Run three commands one after another through
    `_execute` (Plan 1, Step 7), each with the engine environment:
    1. `python -m sculptor_ext.detail_input ...` (stage `Preparing region`)
    2. `generate_pixal3d.py ... --raw-mesh-out ...` (stage `Refining region`)
    3. `resume_pixal3d.py ... --detail ... --reuse-texture` (stage `Merging region`)

    Stop at the first failure and mark the job failed with that command's error.
    A failure must leave the job's existing `model.glb` in place (the backup
    logic in Step 6 runs only when the merge succeeds), so after a failure set
    the status back to `completed` with the `error` field set, not `failed`,
    because the model is still valid. On success the job is `completed` again.
  - Cancel must work in every phase: the existing `os.killpg` path, with the
    current pid recorded per command.
- Extend `_stage_from_logs` so the three stages show up in progress.

**Verify** (pytest, `subprocess.Popen` monkeypatched, no engine run):
- A valid request produces the three commands in order, with the expected flags
  (assert the argv lists). The job ends `completed`.
- A failing second command never runs the third, and leaves the job `completed`
  with `error` set and its `model.glb` untouched (assert the file bytes are unchanged).
- 409 when the job is running or another job is active; 422 for a box outside
  the image, a box smaller than 32 px, or one covering more than 80% of the image.
- A running detail job can be cancelled (the fake process receives SIGTERM).

## Step 8: frontend

- `ImageCropper.tsx`: add `mode?: 'crop' | 'select'` (default `'crop'`) and
  `onSelect?: (box: [number, number, number, number]) => void`. In select mode,
  the apply button reads "Refine this region" and returns the rectangle in
  natural image pixels instead of a cropped file. The aspect options stay.
- On the source image card, for a completed job, add a "Refine a region" button.
  Give it a tooltip: "Reconstructs the selected area on its own and blends it
  into the model. Improves likeness in that area; takes about 20 minutes." Use
  the real time measured in Step 6, not this guess. The button opens the cropper
  in select mode on `/api/jobs/{id}/original`. On select, call the new endpoint
  (`api.refineRegion(id, box, resolution)`), using the 512 default.
- **Model reload.** drei's `useGLTF` caches by URL, so a re-baked model does not
  reload under the same URL. The job API has no field that changes when the model
  file changes, so add one:
  - In `JobManager.public()` (backend), add
    `model_version = int((job_dir / "model.glb").stat().st_mtime_ns)` when the file
    exists, otherwise `null`. Add `model_version: number | null` to `GenerationJob`
    in `api.ts`.
  - Make the viewer URL `/api/jobs/${id}/download?v=${job.model_version}` (App.tsx,
    the `url=` prop near line 592). Download links can stay as they are.
  - Backend test: `model_version` changes after the file is rewritten (use `os.utime`
    to bump the time).
- While a job is running, progress shows the three new stages.

**Verify.**
- Vitest:
  1. In select mode, dragging a box and pressing the button calls `onSelect`
     with natural-pixel coordinates. Use an image with a mocked natural size of
     1000 × 500, rendered at half size, and check the coordinates are scaled.
  2. Pressing "Refine a region" and then selecting posts the right body.
  3. The viewer URL changes when `model_version` changes.
- Standard frontend checks pass.
- End-to-end in the real app: restart the server once no job is running, then
  refine the angel's face on job 0033fbde from the browser. It completes, and the
  viewer shows the new model without a manual reload. Record the total time.
  Capture front screenshots before and after for the user to compare. Do not
  commit them.

## Step 9: docs

README: a short "Refining a region" section covering what it does, the time it
takes (measured), that it improves likeness rather than grid resolution, and that
the previous model is kept as `model_before_detail.glb`. Use no screenshots of
real people; the angel is fine, since the user has approved it.

## Known risks to report rather than hide

- **Scale differences.** The detail reconstruction treats the crop as a whole
  object, so its depth can be exaggerated or flattened compared with the full
  model. Uniform-scale ICP cannot fix that. If Step 4's error is high on real data,
  report it with the numbers; the fix is a design decision for the user, such as
  separate depth scaling.
- **Texture.** It comes from the full model's texture voxels. Where the surface
  moved by more than a couple of voxels, colour may smear. The user prints white
  and paints, so this is low priority, but say so if you see it.
- **One region per job.** A new refinement re-merges from the global raw mesh,
  replacing the previous region rather than stacking.
