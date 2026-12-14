# Sculptor

**Turn a single image into a print-ready 3D model, entirely on your Mac.**

Sculptor is a local studio for image-to-3D generation on Apple Silicon. Drop in a picture, optionally crop it, and the app produces a textured GLB and a closed, watertight mesh you can export as STL for 3D printing. Inference runs on-device with [Pixal3D-MLX](https://github.com/lyonsno/pixal3d-mlx) on MLX/Metal, so nothing is uploaded to a cloud service.

![Sculptor studio showing the front of a generated model and its source image](docs/screenshots/studio-light.png)

## Features

- **One image in, one model out.** Upload PNG, JPEG or WebP; background removal and camera estimation are on by default.
- **Crop before you generate.** A built-in crop tool with free and fixed aspect ratios (1:1, 3:4, 2:3, 4:5) and numeric fields.
- **Solid, printable meshes.** Each mesh is rebuilt as a closed surface before simplification, so thin shells and shredded hair/edges are filled rather than left open. See [How the solid rebuild works](#how-the-solid-rebuild-works).
- **Generation queue.** Add as many images as you like; they run one after another while you get on with something else. Drag to reorder, or remove any that have not started.
- **Tunable output.** Resolution (512 or 1024, plus experimental 1536 and 2048), target face count (10k to 1M), watertight grid (auto, 512, 768, or off) and smoothing passes (0 to 40) are all exposed in the Advanced panel.
- **Interactive 3D viewer** with camera views, lighting presets, a texture toggle, and zoom-to-cursor for close inspection.
- **Sculpting.** Touch up a model with Blender-style brushes, then save it back. See [Sculpting](#sculpting).
- **Region refinement.** Rebuild a small area, such as a face, at higher detail and blend it in. See [Refining a region](#refining-a-region).
- **AI edits, on-device.** Describe a change in plain words ("make it 80 mm tall", "add a round base", "make the wings smaller") and a local language model applies it as a new version you can compare, accept or discard. See [AI edits (local)](#ai-edits-local).
- **Image making, on-device.** Write a prompt, add up to three reference photos, and FLUX.2 klein makes an image you can use as the input for a 3D model. An optional *Keep facial features* pass tries to keep a reference face recognisable in stylised or full-body images. See [Making images](#making-images).
- **Iterate in the queue.** Open any past image, 3D or edit job and its inputs and settings load back into the form, so you can change them and queue it again.
- **History.** Every generation keeps its source image, settings, logs and checkpoints. Reopen any past run, reuse its source as a new input, or download it.
- **Exports.** GLB (textured), a full local archive, and STL with local `trimesh` diagnostics (manifold, watertight and volume checks).
- **Light and dark themes.** Follows your system setting by default and can be switched from the top bar.

![Advanced generation settings beside the source image and viewer](docs/screenshots/settings.png)

Another example, a 1024-resolution generation with the 768 watertight grid and 6 smoothing passes, viewed from the front with its source image:

![Sculptor showing the front of a generated Santa model and its source image](docs/screenshots/santa-front.png)

## Requirements

- Apple Silicon Mac running macOS 14 or newer
- Memory: 1024 resolution (the default) peaks at roughly 13 to 17 GB, so 16 GB works but 32 GB is more comfortable. 512 resolution is lighter and suits smaller machines.
- About 27 GB of free disk space for Pixal3D and DINOv3 model files, plus room for outputs, and about 6 GB more for the optional AI edit model
- For image making: about 14 GB more for the FLUX.2 klein 4B and 9B models (both 4-bit), and a few hundred MB, downloaded once, for the face-detection models used by *Keep facial features*
- `uv`, Node.js 20.19+ or 22.12+, npm, Git, `curl` and `lsof`
- A Hugging Face account with approved access to the gated DINOv3 model

## Quick start

```bash
git clone https://github.com/ConnorMcShane/Sculptor.git
cd Sculptor
./start.sh
```

Open the printed `http://localhost:8000` URL. `start.sh` creates the backend environment, installs backend dependencies, builds the frontend and binds the server to `127.0.0.1`. If port 8000 is busy, it picks the next free port up to 8010.

On first run the setup screen installs Pixal3D-MLX into a separate Python 3.12 environment. Then:

1. Request access to the DINOv3 model on Hugging Face; the setup screen links to the exact page.
2. Authenticate in a terminal with `hf auth login`. The UI never asks for a token; if `HFTOKEN` is exported in the shell that runs `./start.sh`, the server uses it without returning it to the browser.
3. Use the download action in the setup screen. It fetches the pinned Pixal3D revision, the DINOv3 weights and the small NAF checkpoint, then converts it. Files already in the Hugging Face cache are reused.

Stop the server with `./stop.sh`.

### Optional: image models

Making images needs its own environment and models. Run this once from the project folder, and accept the licences for `black-forest-labs/FLUX.2-klein-4B` and `black-forest-labs/FLUX.2-klein-9B` on Hugging Face first (the same account you use for `hf auth login`):

```bash
./scripts/setup_image_model.sh
```

It creates `.image-venv`, installs `mflux` and the face-detection packages, and saves two 4-bit models into `~/Library/Application Support/Pixal3D Studio/models/`: the 4B model for everyday images and the 9B model for *Keep facial features*. The setup screen can run the same script. Without it, the Make image tab says it needs setting up. Keep-face needs the 9B model.

## Using the studio

1. **Upload** an image, or crop it first with the crop tool.
2. **Adjust** settings under *Advanced options* if you need to. The defaults are tuned for printable output:

   | Setting | Default | What it does |
   | --- | --- | --- |
   | Resolution | 1024 | Shape resolution. 512 is faster and uses less memory. 1536 and 2048 are experimental: the model was trained up to 1024, they need far more memory and time, and they keep their extra detail only with the watertight grid set to Off or 1024. |
   | Target faces | 500,000 | Triangle count after simplification. Higher keeps more detail. |
   | Watertight grid | 768 | Voxel grid for the solid rebuild. Auto uses the shape resolution, capped at 768. Off keeps the raw mesh. |
   | Smoothing passes | 6 | Taubin smoothing iterations applied to the solid. More passes give smoother surfaces but soften fine detail. |
   | Texture size | 1024 | Resolution of the baked texture. |

3. **Generate**. Progress comes from the upstream stage logs; no percentage is invented. While a generation is running the button reads **Add to queue**: see [The queue](#the-queue).
4. **Inspect** the result in the viewer, then **download** the GLB, the archive, or convert to STL.

### The queue

Generations run one at a time. The **Queue** panel under the Generate button shows the running job and everything waiting behind it, in the order they will run.

- **Add** an image while another is generating and it joins the end of the queue. The upload box clears straight away, ready for the next image, and each job keeps the settings it was added with.
- **Reorder** by dragging a row by its handle, or hover a row and use its up and down arrows.
- **Remove** a waiting job with its × button. That deletes only the queued upload. The × on the running job cancels it, and the next job starts.
- **Click** a row to open that job in the viewer.

The next job starts as soon as the previous one finishes, fails or is cancelled. If less than 5 GB of memory is free it waits, shows *Waiting for 5 GB of free memory*, and starts once memory frees up. The queue is saved with your generations, so it carries on after the app restarts. Queue a few images, keep the laptop plugged in, and leave it working.

Generations are stored in:

```text
~/Library/Application Support/Pixal3D Studio/generations/
```

The folder keeps its original name so existing generations still load. Set `PIXAL3D_STUDIO_HOME` to use another location.

Hugging Face model files stay in the standard `~/.cache/huggingface/hub` cache.

## Making images

The **Make image** tab is the first input tab. It makes an image from text, optionally guided by reference photos. The image can then go to **Photo → 3D**.

1. **Write a prompt** of up to 2,000 characters. Sculptor adds a standing instruction to every prompt: if the image shows a person, keep that same face, features, skin tone and proportions, and use a plain, solid white background with no scene or shadows. You don't need to repeat it.
2. **Add references** (optional, up to three). Upload photos with the reference box, or drag a candidate from a finished image onto it. The first reference is the one the face is taken from when *Keep facial features* is on.
3. **Set the size and aspect** (512, 768 or 1024 pixels on the longest side; 3:4, 1:1 or 2:3). Under *Advanced options*, the seed is blank by default, which picks a random seed. A chosen seed is stored, so the same job can be reproduced.
4. **Press Make image.** Each job makes one image. While another job is running the button reads **Add to queue**.

A finished job shows its candidate image in the viewport. Then:

- **Use as input** loads the image into **Photo → 3D**, with its settings unchanged. Nothing starts. Change any settings you want and press **Generate model** yourself.
- **Drag** a candidate onto the reference box to use it as a reference for the next image.
- **Click** the job in the queue to see its prompt, settings and references again.

### Keeping facial features

Tick **Keep facial features** under the reference box. The box is enabled once at least one reference is added. When it's on, a job runs in two passes, both on the 9B model:

1. The image is styled from the first reference and a close crop of its face.
2. The result is edited against that crop, to bring the face back towards the reference.

A job with this option takes about 13 to 15 minutes at 1024 pixels on a 16 GB Apple Silicon Mac, several times longer than an ordinary image. If no face is found in the first reference, the image is made in one ordinary pass, and the queue shows a note saying so. If the second pass fails, the first-pass image is kept, with a note. Nothing is hidden: the notes appear under the completed job.

This option is experimental. In our tests on the stylised and full-body cases, the second pass lifted face similarity for some images and not for others. It is worth checking each result against the reference before you use it.

### Iterating on a generation

Any job in the queue, completed or not, can be reopened to reuse its inputs:

- **Image jobs** fill the form with the prompt, size, aspect, seed, keep-facial-features choice and references they were made with.
- **Photo → 3D jobs** load their source photo and every setting into the photo tab.
- **AI edit jobs** open their parent model at that version.

Change anything you like and queue the result as a new job. The original job is kept unchanged.

### Image limits

- Each image is made on this Mac, one at a time. The 4B model takes about one to three minutes at 1024 pixels. Keep-face takes about 13 to 15 minutes.
- Image jobs and 3D jobs take turns in the same queue, so they never run at once.
- There are no masks or inpainting yet: an image is made from the prompt and references as a whole.
- The FLUX.2 klein 9B model is under a non-commercial licence. Check that licence before you use Keep facial features for anything beyond personal use.

## How the solid rebuild works

The upstream dual-grid extractor produces a surface that often has open boundaries and non-manifold edges, which is why hair and thin features can look shredded when simplified. Sculptor rebuilds the mesh before simplifying it (`engine_ext/sculptor_ext/solid_mesh.py`):

1. Open boundary loops are capped.
2. The surface is voxelized on the watertight grid and sealed morphologically. The seal radius is chosen automatically: a coarse probe picks the smallest radius that fills the interior, so a thin hollow skin is not kept.
3. The exterior is flood-filled, and the enclosed volume is re-extracted with marching cubes.
4. Taubin smoothing removes voxel stair-steps without shrinking the shape.
5. Decimation to the target face count runs on the closed mesh.

The result is a closed solid suitable for slicing. Set the watertight grid to *Off* to skip this step.

## Sculpting

Press **Sculpt** in the viewer toolbar to touch up a model by painting on it. Drag on the model to sculpt; drag off it to orbit as usual.

| Brush | Key | What it does |
| --- | --- | --- |
| Expand | 1 | Pushes the surface out along the average direction the surface under the brush faces, like Blender's Draw brush. |
| Contract | 2 | Pushes the surface in, the opposite way, like Blender's Draw brush with Ctrl held. Use it to shrink a nose or flatten a bulge. |
| Thicken | 3 | Moves each point out along its own normal, like Blender's Inflate brush. |
| Thin | 4 | Moves each point in along its own normal (Inflate with Ctrl). |
| Smooth | 5 | Flattens bumps, ridges, steps and folds narrower than about half the brush, and keeps the broader curves. To blend in a seam, use a brush about three times as wide as the seam and run along it a few times. Hold **S** to smooth with any brush. |
| Normalize | 6 | Moves the surface towards the mean distance from the centre under the brush. |

- **Brush size:** `[` and `]`, or Shift + scroll. Plain scroll still zooms, towards the point under the pointer.
- **Strength:** `-` and `+`.
- **Falloff:** Smooth, Linear or Sharp.
- **Centre:** the point Normalize measures from: the centre of the model's bounding box, or the object origin.
- **Undo** (Ctrl/Cmd + Z) and **redo** (Ctrl/Cmd + Shift + Z) work one stroke at a time. **Reset** restores the mesh as it was when you started.
- **Save** writes the sculpted model back to the generation, so STL export uses it. The previous model is kept as `model_before_sculpt.glb`.

Sculpting moves vertices but never adds or removes them, and UV seams stay closed, so the texture is kept. The image button next to Sculpt hides the texture to show the bare shape.

## Refining a region

A face in a full-body photo covers only a small part of the image, so it gets few of the model's pixels and comes out soft. *Refine a region*, on the source image card of a completed generation, rebuilds a box you draw (usually the face) on its own and blends it into the model.

- **What it improves:** likeness and shape in that area, such as eyes, smile and cheeks. It does not raise the grid resolution of the whole model.
- **How long:** about 25 minutes on a 16 GB Apple Silicon Mac (about 16 minutes for the region, 6 minutes to merge and re-bake). Nothing else can run meanwhile.
- **How it works:** the box is re-rendered as if a camera were aimed straight at it, reconstructed, aligned to the full model, and merged into its solid. Its colour is blended in and matched to the rest of the model.
- **Your previous model** is kept as `model_before_detail.glb` in the generation folder. If a refinement fails or is cancelled, the current model is left unchanged.
- **One region at a time:** a new refinement replaces the previous one rather than adding to it.

Keep the box snug around the feature. Each side must be at least 32 px, and it may cover at most 80% of the image.

## Testing

```bash
uv pip install --python .venv/bin/python -r backend/requirements-dev.txt
.venv/bin/python -m pytest tests -q

npm --prefix frontend ci
npm --prefix frontend test
npm --prefix frontend run build
```

The image tests fake the mflux commands and don't need the models:

```bash
.venv/bin/python -m pytest tests/test_images.py -q
```

`pytest tests -q` skips the slow tests (mesh operation timings, and the real edit model's chat template, which needs `./scripts/setup_edit_model.sh` first). Run them with `-m slow`.

The inference environment is isolated in `.inference-venv`. The engine is the upstream Pixal3D-MLX project, pinned to the commit in `engine_patches/BASE_COMMIT` and cloned into the git-ignored `engine/` directory. Sculptor's engine changes are kept in `engine_patches/pixal3d-mlx.patch`, which `./scripts/setup_runtime.sh` applies on top of that commit. After editing the engine clone, run `./scripts/refresh_engine_patch.sh` to update the patch. Run `./scripts/setup_runtime.sh` (or use the setup screen) to install or update it.

## AI edits (local)

After a model is made, the **Edit with AI** panel changes it from a plain-language instruction, for example
"make it 80 mm tall", "add a round base 4 mm thick", "make it symmetric left to right", or "reduce it
to 100k faces". A local language model (Qwen3.5-9B, 4-bit, through mlx-vlm) chooses from a fixed set
of mesh operations; it cannot paint or delete the model.

- Each edit is a new version, starting from the previous one. Accepting a version copies it over the
  model (the first accept keeps the original as `model_before_edit.glb` and removes the old STL).
  Versions stay until you discard them.
- Edits run in `.llm-venv`, one at a time, and are stopped after 20 minutes (`SCULPTOR_EDIT_TIMEOUT_S`).
  A typical edit takes 1.5 to 4.5 minutes on a 16 GB M2 and peaks at about 6 GB of memory.
  An edit cannot be resumed; a failed one is shown with its error.
- Requests that name a part ("smooth the head", "make the wings smaller") first find it in rendered
  views, then change only what is inside the part's box. This works on the test model (all 15 eval
  requests pass, see `docs/plans/04-RESULTS.md`) but has been tested on one model only, so check the
  before and after views before you accept. Picking a point on the model is the more precise option.
- Shape edits keep the texture where it survives: a base or a cut adds plain colour on the new faces,
  and the version says what share of the surface that is.
- "Watertight" means the mesh is a closed solid: no open edges, and manifold3d accepts it. Places where
  separate surfaces touch are reported but allowed, so check a model in your slicer before printing.

Setup: run `./scripts/setup_edit_model.sh` once. It creates `.llm-venv` (Python 3.12), installs `backend/requirements-llm.txt` and downloads Qwen3.5-9B (4-bit, about 5.6 GB) into the Hugging Face cache.
The eval harness is `scripts/eval_edits.py`; `--fake` runs it without the model.

## Project layout

```text
backend/       FastAPI service: uploads, jobs, setup, STL conversion, edit versions
backend/agent/ The AI edit runner: local model, tool loop and self-check
backend/meshops/ Mesh operations the edit model can call, with regions, rendering and texture handling
frontend/      React + TypeScript + Vite interface (vitest tests)
engine/        Pixal3D-MLX checkout, pinned and patched (git-ignored)
engine_ext/    Sculptor modules the engine imports (solid rebuild)
engine_patches/ Pinned engine commit and the patch applied to it
scripts/       Runtime setup, model download and NAF conversion
backend/image_face.py Finds and crops the face for Keep facial features (runs in .image-venv)
tests/         Backend, mesh operation, edit agent and image tests
```

The face-preservation eval (`scripts/eval_faces*.py`, `scripts/eval_twopass.py`) reads private test photos from `eval/private/` and writes results to `eval/out/`. Both folders are git-ignored and are never committed.

## Limitations

- Generation needs approved DINOv3 access and locally downloaded weights. Without them the app reports the missing setup instead of failing mid-run.
- The model is single-image conditioned. Cluttered scenes and multi-view collages can produce fused or incomplete geometry, so use a single subject.
- One generation runs at a time; the rest wait in the queue. Region refinement and resume also need the engine, so they are refused while a generation is running.
- 1024 generation is memory-heavy, and 1536 and 2048 more so. Close other large applications first, and keep the laptop plugged in: long runs are slow on battery.
- The solid rebuild removes features thinner than about one voxel. It fills gaps, so the result is a solid rather than the thin shell the raw mesh describes.
- AI edits are tested on one model. Finding a named part ("the head", "the wings") depends on the model reading rendered views, so check the before and after views before accepting. The edit's own self-check is cautious and often reports a subtle smoothing as not visible; that costs time, not a wrong result.
- Image making is limited to the FLUX.2 klein models and to one image per job. Keep facial features has been tested on a small set of images only.
- STL output is not color-preserving, and the diagnostics are a check, not a guarantee of printability. Meshes generated before the solid rebuild are not watertight and should be regenerated.

## Credits and license

Built on [Pixal3D-MLX](https://github.com/lyonsno/pixal3d-mlx) by [@lyonsno](https://github.com/lyonsno), also MIT licensed. This project is released under the [MIT License](LICENSE). Model weights are governed by their own licenses on Hugging Face.
