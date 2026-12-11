"""The edit runner's venv (.llm-venv) can import the mesh ops and the agent, and run every
operation. Plan 04, Step A: a missing dependency there (networkx) once failed two eval rows."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LLM_PYTHON = ROOT / ".llm-venv" / "bin" / "python"

SCRIPT = r'''
import numpy as np, trimesh
from PIL import Image
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals
from meshops import OPERATIONS, apply
import agent.run_edit  # noqa: F401  (imports the runner and its helpers)

sphere = trimesh.creation.uv_sphere(radius=0.05, count=[24, 24])
v = sphere.vertices / 0.05
uv = np.stack([0.5 + np.arctan2(v[:, 2], v[:, 0]) / (2 * np.pi), 0.5 + np.arcsin(np.clip(v[:, 1], -1, 1)) / np.pi], 1)
image = Image.fromarray((np.random.default_rng(1).integers(0, 255, (64, 64, 3))).astype(np.uint8))
sphere.visual = TextureVisuals(uv=uv, material=PBRMaterial(baseColorTexture=image))
region = {"kind": "pick", "centre": [1.0, 0.5, 0.5], "radius": 0.3}
params = {
    "describe": {}, "set_size_mm": {"axis": "y", "size_mm": 80}, "rotate": {"axis": "y", "degrees": 90},
    "drop_to_floor": {}, "flatten_base": {"cut_mm": 5}, "add_base": {"shape": "round", "height_mm": 3},
    "smooth_region": {"region": region}, "scale_region": {"region": region, "factor": 1.1},
    "mirror": {"axis": "x", "keep": "positive"},
    "boolean_primitive": {"op": "subtract", "shape": "sphere", "centre": [0.5, 0.5, 0.0], "size_mm": 20},
    "simplify": {"target_faces": 300}, "repair": {},
}
missing = set(OPERATIONS) - set(params)
assert not missing, f"no test parameters for {missing}"
for name in OPERATIONS:
    apply(name, sphere, **params[name])
print("ALL_OPS_OK", len(OPERATIONS))
'''


@pytest.mark.skipif(not LLM_PYTHON.exists(), reason=".llm-venv is not installed")
def test_llm_venv_imports_and_runs_every_operation():
    result = subprocess.run(
        [str(LLM_PYTHON), "-c", SCRIPT], cwd=ROOT / "backend", capture_output=True, text=True,
        timeout=300, env={"PYTHONPATH": str(ROOT / "backend"), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stderr[-3000:]
    assert "ALL_OPS_OK" in result.stdout


TEMPLATE_SCRIPT = r'''
import json
from mlx_vlm import load
from agent.llm import DEFAULT_MODEL, MlxGenerator
from meshops.tools import TOOLS
g = MlxGenerator.__new__(MlxGenerator)
g.model, g.processor = load(DEFAULT_MODEL, lazy=True)  # no weights evaluated
g.config = g.model.config
messages = [
    {"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "make it 50 mm tall"},
    {"role": "assistant", "content": "<tool_call>\n<function=describe>\n</function>\n</tool_call>"},
    {"role": "tool", "content": json.dumps({"ok": True})},
]
print(json.dumps(g.prompt(messages, TOOLS, num_images=1)))
'''


@pytest.mark.slow
@pytest.mark.skipif(not LLM_PYTHON.exists(), reason=".llm-venv is not installed")
def test_the_real_chat_template_gets_native_tools_one_empty_think_and_tool_responses():
    """Plan 04, E3. Needs the model files in the Hugging Face cache (reads the processor only)."""
    import json
    import os

    env = {"PYTHONPATH": str(ROOT / "backend"), "PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"],
           "HF_HUB_OFFLINE": "1"}
    result = subprocess.run([str(LLM_PYTHON), "-c", TEMPLATE_SCRIPT], cwd=ROOT / "backend",
                            capture_output=True, text=True, timeout=600, env=env)
    assert result.returncode == 0, result.stderr[-3000:]
    prompt = json.loads(result.stdout.strip().splitlines()[-1])
    assert "<tools>" in prompt and '"name": "set_size_mm"' in prompt
    assert "<tool_response>" in prompt
    assert prompt.count("<think>") == prompt.count("</think>")
    assert "<think>\n<think>" not in prompt
    assert prompt.rstrip().endswith("<|im_start|>assistant\n<think>\n\n</think>")
