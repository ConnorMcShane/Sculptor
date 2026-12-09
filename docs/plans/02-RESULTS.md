# Plan 2 results (detail region), partial

Branch: feature/detail-region. Test subject: a local full-body photo, job 1c780cdc.
Images and meshes from it are local only and are not committed.

| Step | Status | Result |
|---|---|---|
| 1 geometry | done | Preprocess rebuild: mean abs diff 0.28 grey (limit 2). Silhouette IoU 0.979 (target 0.95). Tests pass. |
| 2 detail input | done | Face box (365,120,600,340) gives a 306 px window, upscaled to 1024. Crop shows the face. Synthetic test passes. |
| 3 detail run | done | 512 resolution, seed 42, 12 shape steps, guidance 7.5. Wall 835 s (13.9 min). 2,374,404 faces. Silhouette IoU 0.962. |
| 4 alignment | FAILED plan check | ICP: rotation 12.1 deg (limit 10), scale 0.222. Median error 1.25 vox after ICP, 4.01 at start. Rotation fixed to identity: scale 0.166, error 1.84 vox. Scale is not stable across fits. Needs a decision. |
| 5 merge | done (synthetic); real run experimental | Refactor: solid rebuild identical to before on the Santa mesh (1,854,708 V). Synthetic merge: watertight, genus 0, top z within 2 vox, back side within 0.5 vox, volume within 25%. Real run (rotation-fixed transform, experimental): sub-grid 178x190x168, volume change -0.80%. |
| 6 pipeline | done (experimental run) | resume --detail --reuse-texture: 362.6 s total. texture.npz holds tex_out and tex_coords, so texture reuse is valid. Backup model_before_detail.glb created. |
| 7 backend endpoint | not started | |
| 8 frontend | not started | |

## Deviations from the plan (all in code comments)

- Start scale uses the detail's own median depth instead of d.
- ICP stopping threshold 0 and 500 iterations. The plan's 1e-6 stopped after recovering 14% of a 1 cm offset.
- Merge band is full outside the global surface and narrow inside. The plan's symmetric band cannot add protrusions wider than the band.
- Added a camera-facing depth weight. Without it the box projection also replaces the back of the object.
- Depth map samples triangles, not vertices. Vertex-only sampling left gaps that filled with back-side values.

## Visual check (local only)

Face region, before and after the experimental merge. The detail's smile and nose show through.
Visible seam along the hairline and a rim at the box edge. Not yet fixed.

## Not done

- Detail parameter sweep (1024 detail resolution, shape steps and guidance different from the full model).
- Alignment decision, see step 4.
- Steps 7 and 8, and the end-to-end app run.
- Screenshots: the scratch server's viewer rendered blank, so the comparison is a local PIL render.
