"""Edit versions on disk: edits/vNNN.glb, edits/vNNN.json and edits/vNNN_views/.

Pure file functions that take the job folder, so they can be tested without the server.
A version's JSON is the record the UI shows; the GLB exists only when the model changed.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

EDITS_DIR = "edits"
VERSION_RE = re.compile(r"^v(\d{3})\.json$")
VIEW_NAME_RE = re.compile(r"^[a-z0-9_]{1,40}$")


def edits_dir(job_dir: Path) -> Path:
    return job_dir / EDITS_DIR


def version_glb(job_dir: Path, number: int) -> Path:
    return edits_dir(job_dir) / f"v{number:03d}.glb"


def version_json(job_dir: Path, number: int) -> Path:
    return edits_dir(job_dir) / f"v{number:03d}.json"


def views_dir(job_dir: Path, number: int) -> Path:
    return edits_dir(job_dir) / f"v{number:03d}_views"


def version_numbers(job_dir: Path) -> list[int]:
    folder = edits_dir(job_dir)
    if not folder.is_dir():
        return []
    numbers = []
    for path in folder.iterdir():
        match = VERSION_RE.match(path.name)
        if match:
            numbers.append(int(match.group(1)))
    return sorted(numbers)


def read_version(job_dir: Path, number: int) -> dict[str, Any] | None:
    path = version_json(job_dir, number)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def list_versions(job_dir: Path) -> list[dict[str, Any]]:
    return [record for record in (read_version(job_dir, n) for n in version_numbers(job_dir))
            if record is not None]


def next_number(job_dir: Path, pending: list[int]) -> int:
    """The number for a new edit. Pending edits hold their numbers before they run."""
    taken = version_numbers(job_dir) + list(pending)
    return (max(taken) if taken else 0) + 1


def source_for(job_dir: Path, before: int, base_model: Path) -> Path:
    """The model an edit starts from: the latest usable version before it, else the base model."""
    for number in reversed(version_numbers(job_dir)):
        if number >= before:
            continue
        record = read_version(job_dir, number) or {}
        if record.get("status") == "failed":
            continue
        glb = version_glb(job_dir, number)
        if glb.is_file():
            return glb
    return base_model


def write_version(job_dir: Path, number: int, record: dict[str, Any], model_glb: Path | None) -> None:
    folder = edits_dir(job_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if model_glb is not None:
        shutil.copyfile(model_glb, version_glb(job_dir, number))
    version_json(job_dir, number).write_text(json.dumps(record, indent=2))


def delete_version(job_dir: Path, number: int) -> bool:
    removed = False
    for path in (version_glb(job_dir, number), version_json(job_dir, number)):
        if path.is_file():
            path.unlink()
            removed = True
    views = views_dir(job_dir, number)
    if views.is_dir():
        shutil.rmtree(views)
        removed = True
    return removed


def accept_version(job_dir: Path, number: int) -> None:
    """Copy a version over model.glb. The first accept keeps the old model as a backup and
    removes the STL, which was made from the old model."""
    source = version_glb(job_dir, number)
    model = job_dir / "model.glb"
    backup = job_dir / "model_before_edit.glb"
    if not backup.exists() and model.is_file():
        shutil.copyfile(model, backup)
    stl = job_dir / "model.stl"
    if stl.exists():
        stl.unlink()
    shutil.copyfile(source, model)


def view_file(job_dir: Path, number: int, name: str) -> Path | None:
    """A saved contact sheet or locate annotation for one version. The name is checked first."""
    if not VIEW_NAME_RE.match(name):
        return None
    folder = views_dir(job_dir, number)
    for suffix in (".png", ".json"):
        path = folder / f"{name}{suffix}"
        if path.is_file():
            return path
    return None
