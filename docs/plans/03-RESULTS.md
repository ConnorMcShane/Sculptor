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
  Caveats: the truth boxes were drawn by eye from one image; the hands are not
  visible in this view and are **not yet tested**. The source photo was not used
  for this gate.

### Headless renderer (moderngl 5.13.0)

- Standalone context created on Apple M2 (`GL_RENDERER` = Apple M2).
- Lambert-shaded front and right views at 768² in 0.08 s for both.
- Depth read-back works with a depth *texture* (a depth renderbuffer cannot be
  read). On a 256² test render of the angel, 10,627 of 65,536 pixels hit the
  model, with depth values 0.973 to 0.977. Values are non-linear and must be
  linearised before `unproject`. `unproject` itself is **not yet written**.

### Texture-transfer spike

**Not run yet.**

## Open items before Step 1

1. Hands: find a render where the hands are visible, and re-run the vision test on them.
2. Write `unproject` (linearise the depth texture first) and test it on a cube.
3. Texture transfer spike (decimate and transfer, then compare renders).
