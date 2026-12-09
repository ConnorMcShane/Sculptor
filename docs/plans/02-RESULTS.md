# Plan 2 results (detail region)

Branch: feature/detail-region. Test subject: a local full-body photo, job 1c780cdc, with a face box.
Images and meshes from it are local only and are not committed.

| Step | Status | Result |
|---|---|---|
| 1 geometry | done | Preprocess rebuild: mean abs diff 0.28 grey (limit 2). Silhouette IoU 0.979 (target 0.95). |
| 2 detail input | done, reworked | Rectified view (see below). Face box (365,120,600,340). Render fov 8.8 deg, 1024 px. |
| 3 detail run | done | 512 resolution, seed 42, 12 shape steps, guidance 7.5, network fov 49.1 deg. About 16 min with texture. Silhouette IoU 0.957. |
| 4 alignment | done, passes | Rotation 4.09 deg (limit 5). Median error 1.99 vox at start, 1.68 after ICP (limit 4). Scale 0.258, from the cameras. |
| 5 merge | done, reworked | Depth-solid merge (see below). Sub-grid 315x277x263, 1.5 M voxels weighted over 0.5, volume change +0.22%. |
| 6 pipeline | done | resume --detail --reuse-texture: 352 s, peak 15.3 GB. Detail colour on 11,369 texels, matched to the full model. |
| 7 backend endpoint | not started | |
| 8 frontend | not started | |

## What changed from the plan, and why

- **Rectified detail view.** A plain crop of an off-centre box is an off-axis view. The face sat 16.6 deg above the
  axis, so the detail came out rotated about 12 deg with exaggerated perspective. The detail image is now a
  homography warp to a virtual camera turned toward the box. Its fov is set by tan(fov/2) = (W/2) cos^2(theta) / f.
- **Network fov separate from render fov.** Telling the network the true 8.8 deg fov gives it no depth cue (IoU
  0.904, broken rebuild). Telling it the full image's 49.1 deg gives IoU 0.957 and a clean face. The start
  transform accounts for the difference: scale k = tan(render/2) / tan(network/2), with anchors at the median
  front depths.
- **Rigid ICP.** Free-scale ICP shrank the near-flat face patch by 10%. The scale comes from the cameras.
- **Depth solid instead of solidifying the detail.** The detail mesh is an open bust. Solidifying it gave a
  hollow, terraced skin and creases in the merge. The merge now rasterises the detail's front depth in its own
  camera and treats "behind the front" as inside. The blend weight is box feather x camera-facing depth band x
  detail coverage x surface band, blurred with sigma 2.
- **Detail colour.** The bake's voxel sampler is wrapped to blend in the detail's texture voxels, with the same box
  and depth weights, and toward whichever source lies nearer the merged surface. The detail bakes darker and
  redder, so its RGB is matched to the full model's mean and spread over the shared texels (gain 0.7 to 1.4).
- **Premultiplied warp.** PIL's RGBA transform spreads colour past the alpha edge, so the warp runs on
  premultiplied RGB.

## Settings that worked best

| Setting | Value |
|---|---|
| Detail render fov | from the box, rectified (8.8 deg here) |
| Detail network fov | the full image's fov (49.1 deg) |
| Window margin | 1.3 x the box |
| Detail resolution | 512, 12 shape steps, guidance 7.5, seed 42 |
| Box feather | 15% of the box's shorter side |
| Depth band | 4% of the grid |
| Colour matching | on |

## Visual check (local only)

The merged face has a clear smile, eyes and cheek shape; the full-image-only face is blurred and lopsided. There is no
visible geometric seam. With colour matching the face tone blends into the neck and forehead. A thin darker line
remains along the jaw.

## Not done

- Detail resolution 1024 and other shape steps or guidance (memory allows one heavy run at a time).
- Steps 7 and 8, and the end-to-end app run.
