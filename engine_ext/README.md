# engine_ext

Sculptor's own modules that the Pixal3D engine imports. They live here, not in the
engine clone, so they are versioned with the app.

- `sculptor_ext/solid_mesh.py`: the watertight solid rebuild and seal probe.

Upstream engine edits (flags, resume support, imports) are kept as one patch:
`engine_patches/pixal3d-mlx.patch`, applied to the commit in `engine_patches/BASE_COMMIT`
by `scripts/setup_runtime.sh`. After editing files in the engine clone, run
`scripts/refresh_engine_patch.sh` to regenerate the patch.

The backend sets `PYTHONPATH` to the engine clone and this folder for every engine
subprocess (`_engine_env` in `backend/main.py`).
