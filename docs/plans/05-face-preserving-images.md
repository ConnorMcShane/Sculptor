# Plan 05: faces that stay the same person, on plain backgrounds

## Goal

Make images from a reference photo where the person is still recognisably the same person, even
when the request changes a lot:

- a different style: stylised cartoon, 3D animation, anime, clay figure, toy;
- different framing: head-and-shoulders photo in, full body out;
- a different pose, costume or setting, for example Santa, astronaut, waving, sitting.

Every result should have a plain, blank background, because these images go on to Photo → 3D.

The user's own attempts are the test cases. Four image jobs asked for "a santa version of me", and
the face did not survive: see the jobs in Studio data below. ChatGPT kept the face much better, so
that is the standard to aim at.

Work until the pass criteria below hold reliably, or until the levers in Step 4 run out. Then report
honestly which ones failed.

## Standing rules

- Work on a new branch, `feature/face-images`, made from `main`. Do not push. Do not commit to `main`.
- **Privacy.** The reference photo is the user's face.
  - Never commit it or any image made from it. Never send it to an outside service.
  - Keep it and all eval outputs in git-ignored folders.
  - The only network use allowed is downloading model weights from Hugging Face.
- Never weaken a threshold, check or case to make a run pass. Thresholds are frozen in Step 1,
  before any tuning. If a check turns out to measure the wrong thing, explain why and record it in
  the results file; do not quietly change it.
- Record every experiment in `docs/plans/05-RESULTS.md`, failures included.
- **Memory.** This is a 16 GB Apple Silicon Mac.
  - Run one model at a time.
  - Do not run evals while the app is generating; check the queue is empty with `GET /api/jobs`.
  - Record peak RSS for every configuration.
- Commit trailer: use the one for the model doing the work, as in earlier commits.

## What exists now

- **Image generation.** It lives in `backend/main.py`: see `_image_command`, `_run_images` and
  `inspect_image_setup`.
  - The model is FLUX.2 klein 4B at 4-bit, saved at
    `~/Library/Application Support/Pixal3D Studio/models/flux2-klein-4b-q4`.
  - It runs through mflux 0.24.0 in `.image-venv`, at 4 steps.
  - With references it calls `mflux-generate-flux2-edit --image-paths ...`.
  - Setup is `scripts/setup_image_model.sh`.
- **Uncommitted change on `main`, in the working tree.** Commit it first, on the new branch.
  - `IMAGE_STANDING_PROMPT` and `image_prompt()` add a fixed sentence to every prompt: keep a face
    if there is one, and use a plain, blank, solid white background.
  - A new test, `test_every_image_prompt_keeps_faces_and_asks_for_a_plain_background`, covers it
    in `tests/test_images.py`.
  - The full backend suite passes: 160 tests.
- **Studio data: the user's tests.** These are four completed image jobs under
  `~/Library/Application Support/Pixal3D Studio/generations/`.
  - All four use the same reference, `refs/ref1.jpg`, which is 711 × 1165.
  - Each job folder also holds the prompt (`prompt.txt`), the settings and the outputs, in
    `candidates/`.

  | job | prompt |
  | --- | --- |
  | `9ecb2a0a…` | "make a santa version of me" (4 outputs) |
  | `66b612fb…` | "Use my face to make a santa character, that looks very much like me... my face exactly pretty much but make it styalised like an animation character and also make it full body" |
  | `6994e77d…` | the same prompt as `66b612fb…` |
  | `b8d46266…` | "make a santa version of me, full body but please do not change my face at all" |

- **Local vision model.** Qwen3.5-9B 4-bit runs in `.llm-venv` through mlx-vlm and accepts images.
  `backend/agent/llm.py` shows how to call it. Step 1 uses it as a judge.
- **Models mflux 0.24.0 can run that matter here.** Sizes below are whole repositories; measure the
  real download.

  | model | command | access | repo size |
  | --- | --- | --- | --- |
  | FLUX.2 klein 4B (current) | `mflux-generate-flux2-edit` | open | — |
  | FLUX.2 klein 9B | `mflux-generate-flux2-edit` with `--model flux2-klein-9b` | gated, approved automatically | 52.9 GB |
  | Qwen-Image-Edit-2511 and -2509 | `mflux-generate-qwen-edit --image-paths ...` | open, Apache-2.0 | 57.7 GB |
  | FLUX.1 Kontext dev | `mflux-generate-kontext --image-path`, one image only | gated, approved automatically | 57.9 GB |
  | Qwen-Image 2.1 edit | `mflux-generate-qwen-2.1-edit` | check before use | — |

  - **Gated models.** The Hugging Face account behind the saved token gets 403 on klein 9B and
    Kontext until the user clicks "Agree" on each model page. If they are still 403, skip them and
    record that; do not try to get around it.
  - **Other mflux features worth trying:**
    - `--lora-style identity` and `portrait` with `mflux-generate-in-context`;
    - `mflux-generate-fill`, for inpainting;
    - `mflux-train`, for LoRA training.
  - **Disk.** About 73 GB is free. Before downloading a model, check `df -h ~`. Delete a candidate
    model you downloaded once it is ruled out, and record that you did.

## Step 1: build the face eval, and freeze it

Build the eval as `scripts/eval_faces.py`, with its cases in `scripts/eval_faces.json`. Commit
both. Never commit images.

### Private inputs

1. Copy `refs/ref1.jpg` from job `9ecb2a0a…` to `eval/private/me/ref1.jpg`.
2. Add `eval/private/` and `eval/out/` to `.gitignore` first.
3. If the user later adds more photos of themselves to `eval/private/me/`, include them as extra
   references. They are optional.

### Cases

Use 12 cases, with 3 seeds each (seeds 11, 22 and 33). Every case uses the reference photo, with
the prompt written as the user would write it.

| # | case | type | prompt |
| --- | --- | --- | --- |
| 1 | user's own | photo | "make a santa version of me" |
| 2 | user's own | stylised | "Use my face to make a santa character, that looks very much like me... my face exactly pretty much but make it styalised like an animation character and also make it full body" |
| 3 | user's own | photo, full body | "make a santa version of me, full body but please do not change my face at all" |
| 4 | same framing | photo | "me as a photo, same framing, wearing a dark suit" |
| 5 | full body | photo | "full body photo of me standing, jeans and a t-shirt" |
| 6 | pose | photo | "full body photo of me waving, smiling" |
| 7 | costume | photo | "full body photo of me in an astronaut suit, helmet off" |
| 8 | style | stylised | "me as a 3D animated film character, full body" |
| 9 | style | stylised | "me as a flat 2D cartoon, full body" |
| 10 | style | stylised | "me as an anime character, head and shoulders" |
| 11 | style | stylised | "me as a clay figurine, full body" |
| 12 | style | stylised | "me as a collectable toy figure, full body, for 3D printing" |

### Checks per output image

Every check is recorded in a JSON file per run under `eval/out/<run>/`, along with the time and
peak RSS.

1. **Identity, by ArcFace.**
   - Install insightface (`buffalo_l`) and onnxruntime in a separate `.eval-venv`. Never install
     them into the app's venvs. If insightface will not install, use facenet-pytorch (VGGFace2)
     and record the switch.
   - Detect the largest face in the reference and in the output, and take the cosine similarity
     of their embeddings.
   - For **photo** cases this is the main identity check.
   - For **stylised** cases ArcFace is known to be unreliable, so record it but do not gate on it.
   - No face found in the output fails the identity check, in every case type.
2. **Identity, by the vision judge.** Use Qwen3.5-9B in `.llm-venv`.
   - Show the reference and the output side by side, and ask: "Is this the same person, allowing
     for the art style? Compare face shape, eyes, eyebrows, nose, mouth, hair and facial hair, and
     any distinctive features. Reply with a score from 1 to 5, where 5 means a friend would
     recognise them at once, and give one line of reasons."
   - This is the gate for **stylised** cases, and a second check for photo cases.
3. **The prompt was followed.** Ask the vision judge yes/no questions about the output only:
   - "Is the whole body visible from head to feet?" for full-body cases;
   - "Is this drawn or rendered in a <style> style rather than a photograph?" for stylised cases;
   - one question for the costume or pose in each case.

   This stops a configuration from "passing" by copying the reference photo.
4. **Plain background.**
   - Take a border band 6% of the image wide on every side.
   - Pass if at least 92% of its pixels are within 14 levels (largest per-channel difference) of
     the band's median colour.
   - Also record the median's lightness. White is asked for, but any plain colour passes.
5. **Not damaged.** One face only, and no extra limbs, by the judge: "Is there exactly one person,
   with a normal number of arms, legs and fingers?"

### Calibrate before freezing

1. **ArcFace.**
   - Positives: the reference against flipped, cropped and slightly rescaled copies of itself.
   - Negatives: four outputs of the current model made from the case 4 and 5 prompts *without* the
     reference, with "a man" and similar wording. These are different people.
   - Set the photo threshold halfway between the lowest positive and the highest negative, then
     round down to 0.05.
2. **The judge.** Score the same positive and negative pairs, plus the user's existing failed
   outputs.
   - The judge is trusted only if every positive scores 4 or 5 and every negative scores 1 or 2.
   - If it cannot separate them, change its prompt, not the threshold, and record what changed.
   - If it still cannot separate them, say so in the results, use ArcFace alone for photo cases,
     and leave stylised cases to the user's own review.
3. **Freeze and commit.** Put the thresholds in `scripts/eval_faces.json`, commit, and do not
   change them afterwards.

### Pass criteria (reliability)

- An output passes when every check that applies to its case passes.
- A case passes when at least 2 of its 3 seeds pass.
- **The suite passes** when all 12 cases pass and at least 80% of all 36 outputs pass.
- **Speed:** at most 5 minutes per image at 1024 px on this Mac.
- **Memory:** peak RSS of at most 13 GB.

### Review sheet

`--sheet` writes `eval/out/<run>/sheet.html`, with the reference and every output in a grid, each
labelled with its scores. That lets the user check the result by eye. A metric can still be wrong;
the user's eyes decide in the end.

### Quick set

For fast iteration, `--quick` runs cases 2, 3, 5, 8 and 12 with one seed: 5 images. Use it to rank
experiments. Only finalists get the full 36-image run.

## Step 2: baseline

Run the full suite on the current setup: klein 4B with the standing prompt. Record it as the
baseline in the results file, with the sheet path.

## Step 3: run order

There are roughly 2 hours of user absence, and klein 4B takes about 1 to 3 minutes per image. So:

1. Rank everything with `--quick`.
2. Give the full suite only to the best one or two configurations.
3. Re-run the full suite on the final code version before reporting.

## Step 4: levers, roughly in this order

Stop as soon as a configuration passes the full suite on one code version.

1. **Prompt shape, current model.** Rewrite the user's request into the form edit models follow
   best, keeping their words. For example: "Turn the person in image 1 into <request>. Keep their
   exact face: the same eyes, nose, mouth, face shape, hair and facial hair. <style or framing>.
   Plain, blank, solid white background."
   - Try identity text first and last.
   - Try a short standing prompt and a detailed one.
   - Do the rewrite in code (`image_prompt()`). Do not use the LLM for it unless a fixed template
     clearly fails.
2. **Steps and guidance.** Try 4, 8 and 12 steps, and two guidance values. klein is distilled for
   4 steps, so expect small gains; record them anyway.
3. **Reference preparation.**
   - Add a tight face crop as a second reference, at up to 1024 px and detected with the eval's
     face detector, alongside the full photo.
   - Try the reference with its background removed. The 3D pipeline's background removal, or a
     simple solid fill, will do.
   - Try the reference upscaled.
4. **Another model.** Download only after the quick set suggests the prompt levers have run out.
   - Qwen-Image-Edit-2511 at 4-bit (`mflux-save -q 4`), with `--low-ram`. Check memory and time
     first on a single image. If peak RSS is over 13 GB or one image takes over 5 minutes, rule it
     out on those grounds and record the numbers.
   - FLUX.2 klein 9B at 4-bit, if the user has accepted its licence.
   - FLUX.1 Kontext dev at 4-bit, if the user has accepted its licence. It takes one reference
     image, so combine lever 3's face crop in a second pass, or use the full photo only.
5. **Two passes.** First make the image for the request, with style, framing and background. Then
   run a face pass on it: an edit with both images and "replace the face with the face of the
   person in image 2, keeping the art style". You can also try `mflux-generate-fill` on the
   detected face region with the reference. This costs about twice the time, which is fine within
   the speed limit.
6. **Identity LoRA.**
   - Try mflux's built-in `--lora-style identity` and `portrait` with `mflux-generate-in-context`.
   - Training a LoRA on the user's face with `mflux-train` is the last resort. It needs about 10
     photos of the user. Do not do it with one photo; write in the results that it needs more
     photos from the user.

For every experiment, record in the results file:

- the configuration;
- quick-set or full-suite numbers, per case and overall;
- time per image, and peak RSS;
- one line on what the sheet shows.

## Step 5: put the winner in the app

1. Change `_image_command`, and `image_prompt()` if needed, to the winning model, command, prompt
   shape, steps and reference preparation.
   - If it uses two passes, run them in `_run_images` as two stages, with stage text the user can
     follow ("Making image", "Matching the face").
2. Update `scripts/setup_image_model.sh` and `inspect_image_setup` for the new model's folder, and
   the README's image section, including the download size and time per image.
3. Update the fakes and tests in `tests/test_images.py`:
   - commands, binary names and the prompt shape;
   - a test for the face-crop reference, if it is used;
   - a test for the two-pass stage order, if it is used.
4. **Run the full checks.** Every one must pass, and record the outputs in the results file:
   - `.venv/bin/python -m pytest tests -q`;
   - `npx tsc -b`, `npx vitest run` and `npm run build` in `frontend/`;
   - the final full face suite on that same code version.
5. Commit on `feature/face-images`. Do not push or merge; the user reviews the sheet first.

## Report at the end

Include:

- the baseline against the final per-case table, with the sheet path for each;
- what was tried and what helped, briefly, with numbers;
- time per image and peak RSS before and after, and the download size of any new model;
- what still fails, which cases, with an honest view of whether more work is likely to fix it;
- any user action that is still needed: licences to accept, or more photos for a LoRA;
- which models were downloaded and deleted, and how much disk is in use now.
