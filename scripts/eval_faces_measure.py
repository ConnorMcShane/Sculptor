"""Face identity (ArcFace) and plain-background measures for the face eval. Runs in .eval-venv.

--calibrate    writes eval/out/calib/ copies and a judge manifest, and prints ArcFace positives/negatives.
--run-dir DIR  measures every output listed in DIR/manifest.json into DIR/measures.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from PIL import Image
from insightface.app import FaceAnalysis

ROOT = pathlib.Path(__file__).resolve().parents[1]
PRIV = ROOT / "eval" / "private"
THRESHOLDS = json.loads((ROOT / "scripts" / "eval_faces.json").read_text())["thresholds"]

_app: FaceAnalysis | None = None


def face_app() -> FaceAnalysis:
    global _app
    if _app is None:
        _app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        _app.prepare(ctx_id=-1, det_size=(640, 640))
    return _app


def embedding(path: pathlib.Path) -> np.ndarray | None:
    """Embedding of the largest face in the picture, or None when no face is found."""
    bgr = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]
    faces = face_app().get(bgr)
    if not faces:
        return None
    biggest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return biggest.normed_embedding


def similarity(a: pathlib.Path, b: pathlib.Path) -> float | None:
    ea, eb = embedding(a), embedding(b)
    if ea is None or eb is None:
        return None
    return float(np.dot(ea, eb))


def _within(pixels: np.ndarray, reference: np.ndarray) -> float:
    return float((np.max(np.abs(pixels - reference), axis=1) <= THRESHOLDS["background_within_levels"]).mean())


def background(path: pathlib.Path) -> dict:
    """Plain-background measures.

    fraction: the whole border (kept for comparison; a subject that reaches the frame edge lowers it).
    top_fraction: the top strip and the two top corners, which are background for full-body and
    head-and-shoulders framing. This is the one the pass uses, with the same 0.92 limit.
    """
    arr = np.array(Image.open(path).convert("RGB")).astype(np.int16)
    h, w, _ = arr.shape
    bh, bw = max(1, int(h * THRESHOLDS["background_band_fraction"])), max(1, int(w * THRESHOLDS["background_band_fraction"]))
    band = np.concatenate([
        arr[:bh].reshape(-1, 3), arr[-bh:].reshape(-1, 3),
        arr[:, :bw].reshape(-1, 3), arr[:, -bw:].reshape(-1, 3),
    ])
    median = np.median(band, axis=0)
    top = arr[:bh].reshape(-1, 3)
    corners = np.concatenate([arr[:h // 4, :w // 4].reshape(-1, 3), arr[:h // 4, -(w // 4):].reshape(-1, 3)])
    top_pixels = np.concatenate([top, corners])
    top_median = np.median(top_pixels, axis=0)
    return {"fraction": _within(band, median), "top_fraction": _within(top_pixels, top_median),
            "median": [int(v) for v in median], "top_median": [int(v) for v in top_median]}


def calibrate() -> None:
    out = ROOT / "eval" / "out" / "calib"
    out.mkdir(parents=True, exist_ok=True)
    ref = PRIV / "me" / "ref1.jpg"
    other = PRIV / "other" / "ref1.jpg"
    img = Image.open(ref).convert("RGB")
    w, h = img.size
    variants = {
        "flip": img.transpose(Image.FLIP_LEFT_RIGHT),
        "crop": img.crop((int(w * .08), int(h * .05), int(w * .92), int(h * .80))),
        "scale": img.resize((int(w * .8), int(h * .8))),
    }
    pairs = []
    for name, variant in variants.items():
        path = out / f"same_{name}.jpg"
        variant.save(path, quality=95)
        pairs.append({"id": f"pos_{name}", "kind": "positive", "a": str(ref), "b": str(path)})
    pairs.append({"id": "neg_other", "kind": "negative", "a": str(ref), "b": str(other)})
    pairs.append({"id": "neg_other_rev", "kind": "negative", "a": str(other), "b": str(ref)})
    result = {}
    for pair in pairs:
        pair["arcface"] = similarity(pathlib.Path(pair["a"]), pathlib.Path(pair["b"]))
        result[pair["id"]] = pair["arcface"]
        print(pair["id"], pair["arcface"])
    (out / "arcface_pairs.json").write_text(json.dumps(pairs, indent=2))
    # Judge manifest uses the same pairs, so the judge is calibrated on the same people.
    judge_items = [{"id": p["id"], "kind": p["kind"], "images": [p["a"], p["b"]],
                    "question": IDENTITY_QUESTION, "expect": "SCORE"} for p in pairs]
    (out / "judge_manifest.json").write_text(json.dumps(judge_items, indent=2))


IDENTITY_QUESTION = (
    "Image 1 is a reference photo of a person. Image 2 is an image made from it, which may be a "
    "different art style. Is the person in image 2 the same person as in image 1? Compare face shape, "
    "eyes, eyebrows, nose, mouth, hair and facial hair, and any distinctive features. Reply with a "
    "score from 1 to 5, where 5 means a friend would recognise them at once and 1 means a different "
    "person. Reply with the number only."
)


def measure_run(run_dir: pathlib.Path) -> None:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    results = {}
    for item in manifest:
        out_path = pathlib.Path(item["path"])
        ref = pathlib.Path(item["ref"])
        results[item["key"]] = {
            "arcface": similarity(ref, out_path),
            "faces": int(embedding(out_path) is not None),
            "background": background(out_path),
        }
        print(item["key"], results[item["key"]]["arcface"], results[item["key"]]["background"]["fraction"])
    (run_dir / "measures.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--run-dir", type=pathlib.Path)
    args = parser.parse_args()
    if args.calibrate:
        calibrate()
    elif args.run_dir:
        measure_run(args.run_dir)
