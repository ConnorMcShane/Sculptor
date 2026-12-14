"""Finds the largest face in a reference photo and writes a tight, upscaled crop of it.

The crop is the face source for the "keep facial features" second pass. It is the same
crop the face-preservation eval used (1.6 times the face box, 768 by 768), so the app
matches what was tested. Needs insightface, which is installed in .image-venv.
"""
from pathlib import Path

PRESERVE_FACE_CROP_SIZE = 768
PRESERVE_FACE_MARGIN = 1.6  # room for hair and chin around the detected face box

_detector = None


def _face_app():
    global _detector
    if _detector is None:
        from insightface.app import FaceAnalysis

        _detector = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        _detector.prepare(ctx_id=-1, det_size=(640, 640))
    return _detector


def crop_largest_face(source: Path, destination: Path) -> bool:
    """Write the face crop to destination. Returns False if no face was found."""
    import numpy as np
    from PIL import Image

    image = Image.open(source).convert("RGB")
    faces = _face_app().get(np.array(image)[:, :, ::-1])
    if not faces:
        return False
    x1, y1, x2, y2 = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])).bbox
    size = max(x2 - x1, y2 - y1) * PRESERVE_FACE_MARGIN
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    crop = image.crop((int(cx - size / 2), int(cy - size / 2), int(cx + size / 2), int(cy + size / 2)))
    crop = crop.resize((PRESERVE_FACE_CROP_SIZE, PRESERVE_FACE_CROP_SIZE), Image.LANCZOS)
    crop.save(destination, quality=95)
    return True


if __name__ == "__main__":
    # Run by the backend inside .image-venv: exit 0 when a crop was written, 2 when no face was found.
    import sys

    source, destination = Path(sys.argv[1]), Path(sys.argv[2])
    raise SystemExit(0 if crop_largest_face(source, destination) else 2)
