"""Decode the raw (pre-cleanup) mesh from a job's shape_latent checkpoint.

Usage (engine python, from the repo root):
  PYTHONPATH=engine/pixal3d-mlx:engine_ext .inference-venv/bin/python \
      engine_ext/tools/decode_raw_mesh.py <job_dir> <out.npz>

Runs the same shape decode as resume_pixal3d.py (Stage 3) and the same
decoder_output_to_mesh call, and stores the raw vertices and faces. Used for
offline experiments on the solid rebuild; it does not change any job files.
"""

import gc
import os
import sys
import time

import numpy as np


def main(job_dir: str, out_path: str) -> None:
    import mlx.core as mx

    from trellmlx.checkpoint import load_checkpoint
    from trellmlx.mesh_extract import decoder_output_to_mesh
    from trellmlx.models.shape_slat_decoder import SLatDecoder
    from trellmlx.weight_loader import load_weights

    hf_ckpts = os.path.expanduser(
        "~/.cache/huggingface/hub/models--TencentARC--Pixal3D/"
        "snapshots/0b31f9160aa400719af409098bff7936a932f726/ckpts/"
    )
    ckpt = load_checkpoint(os.path.join(job_dir, "checkpoints"), "shape_latent")
    hr_resolution = int(ckpt["hr_resolution"])

    decoder = SLatDecoder(out_channels=7, pred_subdiv=True)
    load_weights(decoder, hf_ckpts + "shape_dec_next_dc_f16c32_fp16.safetensors", verbose=False)
    started = time.perf_counter()
    dec_out, dec_coords, _ = decoder(
        mx.array(ckpt["hr_slat"]), mx.array(ckpt["quant_coords"]), return_subs=True,
    )
    mx.eval(dec_out)
    print(f"Decoded: {time.perf_counter() - started:.1f}s ({dec_out.shape[0]:,} voxels)", flush=True)
    feats = np.array(dec_out)
    coords = np.array(dec_coords)
    del dec_out, dec_coords, decoder
    gc.collect()

    vertices, faces = decoder_output_to_mesh(feats, coords, resolution=hr_resolution)
    np.savez(out_path, vertices=vertices, faces=faces)
    print(f"raw mesh {len(vertices):,}V {len(faces):,}F", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
