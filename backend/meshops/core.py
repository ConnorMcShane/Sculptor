"""Shared types and helpers for the mesh operations.

Units: meshes are in metres (glTF units). Operations take millimetres and convert.
Up axis: glTF is Y-up, and Pixal3D models stand on Y. Every "height" is along Y.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import trimesh

UP = 1  # index of the up axis (Y)
MM = 1000.0  # millimetres per metre
AXES = {"x": 0, "y": 1, "z": 2}


class OpError(ValueError):
    """A bad parameter or an impossible request. The message names what to change."""


@dataclass
class OpResult:
    mesh: trimesh.Trimesh
    summary: str
    texture: str = "none"  # "kept" | "patched" | "baked" | "none"
    untextured_area_pct: float = 0.0
    changed: bool = True
    data: dict[str, Any] = field(default_factory=dict)


def has_texture(mesh: trimesh.Trimesh) -> bool:
    visual = mesh.visual
    material = getattr(visual, "material", None)
    return (
        getattr(visual, "uv", None) is not None
        and getattr(material, "baseColorTexture", None) is not None
    )


def require_number(name: str, value: Any, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise OpError(f"{name} must be a number.") from None
    if not np.isfinite(number) or not (low <= number <= high):
        raise OpError(f"{name} must be between {low:g} and {high:g}.")
    return number


def require_choice(name: str, value: Any, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise OpError(f"{name} must be one of: {', '.join(choices)}.")
    return str(value)


def axis_index(name: str, value: Any, allow_longest: bool = False) -> int:
    choices = ("x", "y", "z", "longest") if allow_longest else ("x", "y", "z")
    choice = require_choice("axis", value, choices)
    return -1 if choice == "longest" else AXES[choice]


def parse_hex(name: str, value: str | None) -> tuple[int, int, int] | None:
    if value is None:
        return None
    text = str(value).strip().lstrip("#")
    if len(text) != 6 or any(c not in "0123456789abcdefABCDEF" for c in text):
        raise OpError(f"{name} must be a hex colour such as #808080.")
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def copy_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    return mesh.copy()
