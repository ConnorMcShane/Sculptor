"""Writes a tight, upscaled crop of the largest face in a reference photo. Runs in .eval-venv."""
import pathlib
import sys

import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis

src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))
img = Image.open(src).convert("RGB")
faces = app.get(np.array(img)[:, :, ::-1])
if not faces:
    raise SystemExit("no face found")
x1, y1, x2, y2 = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).bbox
size = max(x2 - x1, y2 - y1) * 1.6  # a margin for hair and chin
cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
crop = img.crop((int(cx - size / 2), int(cy - size / 2), int(cx + size / 2), int(cy + size / 2)))
crop = crop.resize((768, 768), Image.LANCZOS)
crop.save(dst, quality=95)
print("saved", dst, crop.size)
