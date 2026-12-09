"""Tests for the watertight solid rebuild (engine_ext/sculptor_ext/solid_mesh.py).

Synthetic meshes only; these run on any machine without the engine or models.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine_ext"))

from sculptor_ext.solid_mesh import solidify_mesh  # noqa: E402

GRID = 128
SPHERE_VOLUME = 4 / 3 * np.pi


def _solidify(mesh, **kwargs):
    lines: list[str] = []
    vertices, faces = solidify_mesh(
        mesh.vertices, mesh.faces, grid_res=GRID, taubin_iterations=0, log=lines.append, **kwargs,
    )
    return trimesh.Trimesh(vertices, faces, process=False), lines


def _shredded_sphere(slit_width: float, pitch: float = 0.4) -> trimesh.Trimesh:
    """An icosphere with thin slits cut along x, y and z planes.

    The slits are narrow enough that the base seal leaks and a wider seal
    closes them. The mesh is cut into a pattern of open patches, like the raw
    decoder surface the rebuild was written for.
    """
    mesh = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    centres = mesh.triangles_center
    keep = np.ones(len(centres), dtype=bool)
    for axis in range(3):
        frac = centres[:, axis] / pitch
        keep &= np.abs(frac - np.round(frac)) * pitch > slit_width / 2
    return trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=False)


def test_closed_sphere_is_watertight_with_base_seal() -> None:
    mesh, lines = _solidify(trimesh.creation.icosphere(subdivisions=4, radius=1.0))
    assert mesh.is_watertight
    assert mesh.is_winding_consistent
    assert mesh.euler_number == 2  # genus 0
    assert abs(mesh.volume - SPHERE_VOLUME) / SPHERE_VOLUME < 0.03
    assert any("Using seal 3 voxels" in line for line in lines)


def test_shredded_sphere_needs_a_wider_seal() -> None:
    shredded = _shredded_sphere(slit_width=0.06)

    # The automatic probe widens the seal past the base radius (3 at grid 128).
    mesh, lines = _solidify(shredded)
    chosen = [int(m.group(1)) for line in lines if (m := re.search(r"Using seal (\d+) voxels", line))]
    assert chosen and chosen[0] > 3
    assert mesh.is_watertight
    assert mesh.euler_number == 2  # one closed body, genus 0
    assert 0.85 < mesh.volume / SPHERE_VOLUME < 1.15

    # The base radius alone leaves a hollow skin: this is the real failure mode.
    forced, _ = _solidify(shredded, seal_voxels=3)
    assert abs(forced.volume) / SPHERE_VOLUME < 0.3


def test_fixed_seal_skips_the_probe() -> None:
    _, lines = _solidify(trimesh.creation.icosphere(subdivisions=4, radius=1.0), seal_voxels=5)
    assert not any("Seal probe" in line for line in lines)
    assert not any("Using seal" in line for line in lines)
