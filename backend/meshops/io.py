"""Load and save GLB files. Meshes stay in metres inside the library."""
from __future__ import annotations

from pathlib import Path

import trimesh

from .core import MM, OpError


def load_glb(path: str | Path) -> trimesh.Trimesh:
    loaded = trimesh.load(str(path))
    if isinstance(loaded, trimesh.Scene):
        if not loaded.geometry:
            raise OpError("The file has no geometry.")
        loaded = loaded.to_geometry()
    if not isinstance(loaded, trimesh.Trimesh):
        raise OpError("The file does not contain a triangle mesh.")
    return loaded


def save_glb(mesh: trimesh.Trimesh, path: str | Path) -> None:
    mesh.export(str(path), file_type="glb")


def metres_to_mm(value: float) -> float:
    return float(value) * MM


def mm_to_metres(value: float) -> float:
    return float(value) / MM
