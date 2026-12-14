from __future__ import annotations

import os
import platform
import signal
import shutil
import subprocess
import threading
import time
import uuid
import zipfile
import json
import secrets
from io import BytesIO
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import psutil
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError
from PIL import Image, UnidentifiedImageError

from backend import edits as edit_store

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get(
    "PIXAL3D_STUDIO_HOME",
    Path.home() / "Library" / "Application Support" / "Pixal3D Studio",
)).expanduser()
ENGINE_ROOT = Path(os.environ.get(
    "PIXAL3D_ENGINE_ROOT", PROJECT_ROOT / "engine" / "pixal3d-mlx",
)).expanduser()
# Versioned Sculptor modules that the engine imports (see engine_ext/README.md).
ENGINE_EXT_ROOT = PROJECT_ROOT / "engine_ext"
INFERENCE_PYTHON = Path(os.environ.get(
    "PIXAL3D_PYTHON", PROJECT_ROOT / ".inference-venv" / "bin" / "python",
)).expanduser()
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_MODEL_BYTES = 512 * 1024 * 1024
MIN_GENERATION_DISK_BYTES = 2_000_000_000
MIN_AVAILABLE_MEMORY_BYTES = 5_000_000_000
ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}
PIXAL3D_REVISION = "0b31f9160aa400719af409098bff7936a932f726"
PIXAL3D_FILES = (
    "ss_flow_img_dit_1_3B_64_bf16.safetensors",
    "slat_flow_img2shape_dit_1_3B_512_bf16.safetensors",
    "shape_dec_next_dc_f16c32_fp16.safetensors",
    "slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors",
    "slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors",
)
SS_DECODER = "ss_dec_conv3d_16l8_fp16.safetensors"
TEX_DECODER = "tex_dec_next_dc_f16c32_fp16.safetensors"
TRELLIS_LARGE_REVISION = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
TRELLIS_4B_REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
DINOV3_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
JOBS_ROOT = DATA_ROOT / "generations"
REGISTRY_PATH = DATA_ROOT / "jobs.json"
SETUP_LOG = DATA_ROOT / "setup.log"
SETUP_STATE_PATH = DATA_ROOT / "setup-state.json"
SETUP_LOCK = threading.Lock()
SETUP_PROCESS: subprocess.Popen[bytes] | None = None

app = FastAPI(title="Sculptor", docs_url=None, redoc_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


class GenerationSettings(BaseModel):
    # 1536 and 2048 are experimental: same model, finer grid, about 2x and 4x the tokens of 1024.
    resolution: Literal[512, 1024, 1536, 2048] = 1024
    texture_size: Literal[1024, 2048, 4096] = 1024
    target_faces: int = Field(default=500_000, ge=10_000, le=1_000_000)
    quantize: Literal[0, 4, 8] = 0
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    remove_background: bool = True
    estimate_camera: bool = True
    keep_largest: bool = False
    save_checkpoints: bool = True
    # Taubin passes on the rebuilt surface. More is smoother but softens small detail.
    smoothing_passes: int = Field(default=6, ge=0, le=40)
    # Watertight rebuild grid: 0 = automatic (match resolution, max 768), -1 = off, else explicit.
    solid_grid: Literal[-1, 0, 512, 768, 1024] = 768
    # Shape stage: steps refine geometry, guidance pulls it toward the input image.
    shape_steps: int = Field(default=12, ge=4, le=40)
    shape_guidance: float = Field(default=7.5, ge=0.0, le=20.0)
    # Texture stage: steps refine colour, guidance adds image colour strength.
    texture_steps: int = Field(default=12, ge=4, le=40)
    texture_guidance: float = Field(default=1.0, ge=0.0, le=10.0)


class DetailRequest(BaseModel):
    box: tuple[float, float, float, float]
    resolution: Literal[512, 1024] = 512


DEFAULT_FOV_RAD = 0.8575560450553894  # Pixal3D's default front camera (49.1 deg)
MIN_DETAIL_SIDE = 32
MAX_DETAIL_AREA_SHARE = 0.8
DETAIL_PHASES = ("Preparing region", "Refining region", "Merging region")
PHASE_MARKER = "=== Region phase: "


QUEUE_POLL_SECONDS = 3.0
MEMORY_WAIT_STAGE = "Waiting for 5 GB of free memory"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Resumes overwrite model.glb and the source image under the same job id, so browsers must revalidate.
NO_CACHE = {"Cache-Control": "no-cache"}


def _mesh_flags(settings: dict[str, Any]) -> list[str]:
    # Jobs created before these options existed fall back to the engine defaults.
    flags = ["--smoothing-passes", str(settings.get("smoothing_passes", 10))]
    solid_grid = settings.get("solid_grid", 0)
    if solid_grid == -1:
        flags.extend(["--solid-grid", "0"])
    elif solid_grid:
        flags.extend(["--solid-grid", str(solid_grid)])
    return flags


def _engine_env() -> dict[str, str]:
    """Environment for engine subprocesses: engine and sculptor_ext on PYTHONPATH."""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(ENGINE_ROOT), str(ENGINE_EXT_ROOT)])
    if env.get("HFTOKEN") and not env.get("HF_TOKEN"):
        env["HF_TOKEN"] = env["HFTOKEN"]
    return env


def _sampler_flags(settings: dict[str, Any], *, texture_only: bool = False) -> list[str]:
    # Only pass a flag when the job recorded it, so older jobs use the engine defaults.
    flags: list[str] = []
    if not texture_only:
        if "shape_steps" in settings:
            flags.extend(["--shape-steps", str(settings["shape_steps"])])
        if "shape_guidance" in settings:
            flags.extend(["--shape-guidance", str(settings["shape_guidance"])])
    if "texture_steps" in settings:
        flags.extend(["--texture-steps", str(settings["texture_steps"])])
    if "texture_guidance" in settings:
        flags.extend(["--texture-guidance", str(settings["texture_guidance"])])
    return flags


def _job_dir(job_id: str) -> Path:
    try:
        normalized = str(uuid.UUID(job_id))
    except ValueError:
        raise HTTPException(404, "Generation not found.") from None
    path = JOBS_ROOT / normalized
    if not path.is_dir():
        raise HTTPException(404, "Generation not found.")
    return path


JOB_KINDS = ("shape", "image", "edit")
# The LLM runner (mlx-vlm and the renderer) lives in .llm-venv. SCULPTOR_LLM_PYTHON overrides it,
# which the tests use with a fake runner.
LLM_PYTHON = Path(os.environ.get("SCULPTOR_LLM_PYTHON", PROJECT_ROOT / ".llm-venv" / "bin" / "python"))
# An edit runner that has not finished in this many seconds is stopped and its job fails.
EDIT_TIMEOUT_S = float(os.environ.get("SCULPTOR_EDIT_TIMEOUT_S", "1200"))


class RunnerTimeout(Exception):
    """A runner went past its wall-clock limit and was stopped."""


def _stop_group(pid: int, grace: float = 5.0, process: subprocess.Popen | None = None) -> None:
    """SIGTERM the process group, then SIGKILL it if it is still there after `grace` seconds.

    With the Popen, waiting on it also reaps the leader. Without it (a pid from the registry),
    the group is polled; EPERM there means only an unreaped leader is left, so it is done.
    """
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    if process is not None:
        try:
            process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            pass
    else:
        deadline = time.time() + grace
        while time.time() < deadline:
            try:
                os.killpg(pid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    if process is not None:
        process.wait()
BACKEND_DIR = Path(__file__).resolve().parent
MAX_INSTRUCTION_CHARACTERS = 1000
DEFAULT_JOB_KIND = "shape"
# Local image making (FLUX.2 klein 4B, 4-bit). SCULPTOR_MFLUX_BIN names the folder
# that holds the mflux-generate-flux2 and -edit commands; tests point it at fakes.
IMAGE_VENV_BIN = PROJECT_ROOT / ".image-venv" / "bin"
IMAGE_STEPS = 4              # klein is distilled for 4 steps
IMAGE_SIZES = (512, 768, 1024)
IMAGE_ASPECTS = {"1:1": (1, 1), "3:4": (3, 4), "2:3": (2, 3)}
IMAGE_MAX_COUNT = 4
IMAGE_MAX_REFS = 3
PROMPT_MAX_CHARACTERS = 2000
# Added to every image prompt, so faces keep their identity and backgrounds stay plain.
IMAGE_STANDING_PROMPT = (
    "If the image shows a person's face, keep that same person: the same face, features, "
    "skin tone, hair and proportions, without idealising or changing them. "
    "Use a plain, blank, solid white background, with no scene, props, floor or shadows."
)


def image_prompt(user_prompt: str) -> str:
    return f"{user_prompt.strip()}. {IMAGE_STANDING_PROMPT}"


# "Keep facial features" runs both passes on the 9B model, which kept faces best in the eval.
IMAGE_FACE_MODEL_NAME = "flux2-klein-9b-q4"
PRESERVE_FACE_PROMPT = (
    "Replace the face of the person in image 1 with the face of the person in image 2. "
    "Keep the same face as image 2: the same eyes, nose, mouth, face shape, hair and skin. "
    "Keep everything else in image 1 exactly as it is: the art style, pose, clothing, and the plain white background."
)


def _mflux_bin_dir() -> Path:
    return Path(os.environ.get("SCULPTOR_MFLUX_BIN", IMAGE_VENV_BIN)).expanduser()


def _image_model_dir() -> Path:
    return DATA_ROOT / "models" / "flux2-klein-4b-q4"


def _image_face_model_dir() -> Path:
    return DATA_ROOT / "models" / IMAGE_FACE_MODEL_NAME


def crop_largest_face(source: Path, destination: Path) -> bool:
    """Crop the largest face in a reference photo. insightface lives in .image-venv, so this runs there.

    Returns False when no face was found. Raises if the crop could not run at all.
    """
    result = subprocess.run(
        [str(_mflux_bin_dir() / "python"), str(BACKEND_DIR / "image_face.py"), str(source), str(destination)],
        capture_output=True, text=True, timeout=180,
    )
    if result.returncode == 0:
        return True
    if result.returncode == 2:
        return False
    detail = (result.stderr.strip().splitlines() or ["the face crop did not run"])[-1]
    raise RuntimeError(detail)


def inspect_image_setup() -> dict[str, Any]:
    runtime = (_mflux_bin_dir() / "mflux-generate-flux2").is_file()
    model = (_image_model_dir() / "mflux_model.json").is_file()
    face_model = (_image_face_model_dir() / "mflux_model.json").is_file()
    return {"ready": runtime and model, "runtime_installed": runtime, "model_saved": model,
            "face_model_saved": face_model}


def image_dimensions(size: int, aspect: str) -> tuple[int, int]:
    """Width and height for a size (the longest side) and aspect, rounded to multiples of 16."""
    width_ratio, height_ratio = IMAGE_ASPECTS[aspect]
    longest = max(width_ratio, height_ratio)
    width = max(16, round(size * width_ratio / longest / 16) * 16)
    height = max(16, round(size * height_ratio / longest / 16) * 16)
    return width, height


def _outputs_ready(job: dict[str, Any]) -> bool:
    """Whether a job has everything it was asked to make on disk."""
    directory = JOBS_ROOT / job["id"]
    if job.get("kind", DEFAULT_JOB_KIND) == "image":
        count = int((job.get("settings") or {}).get("count", 0))
        return count > 0 and all((directory / "candidates" / f"c{n}.png").is_file() for n in range(1, count + 1))
    return (directory / "model.glb").is_file()


def _candidate_numbers(job: dict[str, Any]) -> list[int]:
    count = int((job.get("settings") or {}).get("count", 0))
    directory = JOBS_ROOT / job["id"] / "candidates"
    return [n for n in range(1, count + 1) if (directory / f"c{n}.png").is_file()]


def _read_registry(path: Path) -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    for job in data.values():
        if isinstance(job, dict):
            job.setdefault("kind", DEFAULT_JOB_KIND)
    return data


def _write_registry(jobs: dict[str, dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(jobs, indent=2))
    os.replace(temp_path, path)


def _process_matches(job: dict[str, Any]) -> bool:
    pid = job.get("pid")
    if not isinstance(pid, int) or not psutil.pid_exists(pid):
        return False
    try:
        command = " ".join(psutil.Process(pid).cmdline())
    except (psutil.Error, OSError):
        return False
    is_pixal_command = any(name in command for name in (
        "generate_pixal3d.py", "resume_pixal3d.py", "sculptor_ext.detail_input",
        "mflux-generate-flux2", "agent.run_edit",
    ))
    return is_pixal_command and job["id"] in command


def _log_path(job_id: str) -> Path:
    return JOBS_ROOT / job_id / "generation.log"


def _tail(path: Path, limit: int = 160) -> list[str]:
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - 96_000))
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    return text.splitlines()[-limit:]


def _stage_from_logs(lines: list[str]) -> str:
    stages = {
        "MoGe-2": "Estimating camera",
        "Loading DINOv3": "Loading image encoder",
        "Loading NAF": "Loading feature upsampler",
        "Stage 1": "Generating sparse structure",
        "Stage 2a": "Generating low-resolution shape",
        "Stage 2b": "Upsampling geometry",
        "Stage 2c": "Generating high-resolution shape",
        "Stage 3": "Decoding geometry",
        "Stage 4": "Generating texture",
        "Stage 5": "Decoding texture",
        "Stage 6": "Baking textures and exporting",
        "Saved:": "Finalizing model",
    }
    for line in reversed(lines):
        for marker, label in stages.items():
            if marker in line:
                return label
    return "Starting inference"


class JobManager:
    """Runs one engine job at a time. New generations wait in a queue."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.processes: dict[str, subprocess.Popen[bytes]] = {}
        # Jobs marked running whose process has not been registered yet.
        self.starting: set[str] = set()
        self.registry_path = REGISTRY_PATH
        self.jobs = _read_registry(self.registry_path)
        # Runner per job kind. Each takes (job_id, input_path) and runs the job to the end.
        self.runners: dict[str, Callable[[str, Path | None], None]] = {
            "shape": self._run, "image": self._run_images, "edit": self._run_edit,
        }
        self.recover()

    def save(self) -> None:
        # The path is fixed when the manager is made, so a background thread that
        # finishes late can never write into a different registry.
        _write_registry(self.jobs, self.registry_path)

    def recover(self) -> None:
        changed = False
        for job in self.jobs.values():
            if job.get("status") != "running":
                continue
            if job.get("pid") is None and not job.get("phase") and not _outputs_ready(job):
                # Dequeued but never launched before the server stopped: queue it again, first.
                job.update(status="queued", stage="Queued", started_at=None, queue_rank=-1)
            elif _process_matches(job):
                job["stage"] = "Recovered running process"
            elif _outputs_ready(job):
                job.update(status="completed", stage="Complete", finished_at=_now())
                if job.get("phase"):
                    job.update(phase=None, error="Region refinement was interrupted; the previous model is unchanged.")
            else:
                job.update(status="failed", stage="Interrupted", finished_at=_now())
                job["error"] = "The process ended before writing a model. Review the saved log."
            changed = True
        if changed:
            self.save()

    def active_job(self) -> dict[str, Any] | None:
        with self.lock:
            for job in self.jobs.values():
                if job.get("status") == "running":
                    # A job is active from the moment it is marked running until its
                    # process exits, including the gap before the process is launched.
                    if job["id"] in self.starting or job["id"] in self.processes or _process_matches(job):
                        return job
                    if job.get("phase") and (JOBS_ROOT / job["id"] / "model.glb").is_file():
                        job.update(status="completed", stage="Complete", phase=None, finished_at=_now(),
                                   error="Region refinement was interrupted; the previous model is unchanged.")
                    elif job.get("kind") == "image" and _outputs_ready(job):
                        job.update(status="completed", stage="Complete", finished_at=_now())
                    else:
                        job.update(status="failed", stage="Interrupted", finished_at=_now())
                        job["error"] = "The inference process is no longer running."
                    self.save()
            return None

    def create(self, content: bytes, metadata: dict[str, Any], settings: GenerationSettings) -> dict[str, Any]:
        """Add a generation to the queue; it starts as soon as nothing else is running."""
        setup = inspect_setup()
        if not setup["ready"]:
            raise HTTPException(409, {"message": "Complete local model setup before generating.", "setup": setup})
        if shutil.disk_usage(DATA_ROOT.parent).free < MIN_GENERATION_DISK_BYTES:
            raise HTTPException(507, "Free at least 2 GB of disk space before generating.")

        job_id = str(uuid.uuid4())
        job_dir = JOBS_ROOT / job_id
        job_dir.mkdir(parents=True)
        original_name = metadata["filename"]
        image_suffix = Path(original_name).suffix.lower()
        input_path = job_dir / f"original{image_suffix}"
        input_path.write_bytes(content)
        (job_dir / "settings.json").write_text(settings.model_dump_json(indent=2))
        job = {
            "id": job_id,
            "kind": DEFAULT_JOB_KIND,
            "status": "queued",
            "stage": "Queued",
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "duration_seconds": None,
            "pid": None,
            "original_name": original_name,
            "image": {key: metadata[key] for key in ("width", "height", "size_bytes", "format")},
            "settings": settings.model_dump(),
            "error": None,
        }
        with self.lock:
            ranks = [item.get("queue_rank", 0) for item in self.queued()]
            job["queue_rank"] = max(ranks) + 1 if ranks else 0
            self.jobs[job_id] = job
            self.save()
        self.dispatch()
        return self.public(job)

    def create_image(
        self,
        prompt: str,
        refs: list[tuple[bytes, str]],
        count: int,
        size: int,
        aspect: str,
        seed: int | None,
        keep_face: bool = False,
    ) -> dict[str, Any]:
        """Add an image job to the queue. It makes `count` candidates, one run each."""
        setup = inspect_image_setup()
        if not setup["ready"]:
            raise HTTPException(409, {"message": "Set up the image model before making images.", "image": setup})
        if keep_face and not setup["face_model_saved"]:
            raise HTTPException(409, {"message": "Keeping facial features needs the 9B image model. Set it up first.",
                                      "image": setup})
        if shutil.disk_usage(DATA_ROOT.parent).free < MIN_GENERATION_DISK_BYTES:
            raise HTTPException(507, "Free at least 2 GB of disk space before making images.")

        job_id = str(uuid.uuid4())
        job_dir = JOBS_ROOT / job_id
        job_dir.mkdir(parents=True)
        (job_dir / "candidates").mkdir()
        (job_dir / "prompt.txt").write_text(prompt)
        if refs:
            (job_dir / "refs").mkdir()
            for number, (content, suffix) in enumerate(refs, start=1):
                (job_dir / "refs" / f"ref{number}{suffix}").write_bytes(content)
        width, height = image_dimensions(size, aspect)
        settings = {
            "prompt": prompt, "count": count, "size": size, "aspect": aspect,
            "width": width, "height": height, "steps": IMAGE_STEPS, "refs": len(refs),
            "keep_face": keep_face,
            # A chosen seed is kept exactly; otherwise one is picked now and recorded.
            "seed": seed if seed is not None else secrets.randbelow(2**31),
        }
        (job_dir / "settings.json").write_text(json.dumps(settings, indent=2))
        job = {
            "id": job_id,
            "kind": "image",
            "status": "queued",
            "stage": "Queued",
            "created_at": _now(),
            "started_at": None,
            "finished_at": None,
            "duration_seconds": None,
            "pid": None,
            "original_name": prompt[:60],
            "image": None,
            "settings": settings,
            "error": None,
            "note": None,
        }
        with self.lock:
            ranks = [item.get("queue_rank", 0) for item in self.queued()]
            job["queue_rank"] = max(ranks) + 1 if ranks else 0
            self.jobs[job_id] = job
            self.save()
        self.dispatch()
        return self.public(job)

    def _image_command(
        self, job: dict[str, Any], index: int, *, output: Path | None = None,
        model_dir: Path | None = None, image_paths: list[str] | None = None, prompt: str | None = None,
    ) -> list[str]:
        settings = job["settings"]
        job_dir = JOBS_ROOT / job["id"]
        if image_paths is None:
            refs = sorted((job_dir / "refs").glob("ref*")) if (job_dir / "refs").is_dir() else []
            image_paths = [str(path) for path in refs]
        binary = "mflux-generate-flux2-edit" if image_paths else "mflux-generate-flux2"
        command = [
            str(_mflux_bin_dir() / binary),
            "--model", str(model_dir or _image_model_dir()),
            "--prompt", prompt if prompt is not None else image_prompt(settings["prompt"]),
            "--width", str(settings["width"]), "--height", str(settings["height"]),
            "--steps", str(settings["steps"]),
            # Candidate n uses seed + n - 1, so a job's candidates are reproducible one by one.
            "--seed", str(settings["seed"] + index - 1),
            "--low-ram",
            "--output", str(output or job_dir / "candidates" / f"c{index}.png"),
        ]
        if image_paths:
            command.extend(["--image-paths", *image_paths])
        return command

    def _prepare_face(self, job: dict[str, Any]) -> Path | None:
        """Crop the face from the first reference, or None (with a note) if there is none."""
        job_dir = JOBS_ROOT / job["id"]
        first_ref = sorted((job_dir / "refs").glob("ref*"))[0]
        face = job_dir / "face.png"
        try:
            found = crop_largest_face(first_ref, face)
        except Exception as failure:
            job["note"] = f"Could not read the face in the reference photo ({failure}), so the image was made in one pass."
            return None
        if not found:
            job["note"] = "No face was found in the reference photo, so the image was made in one pass."
            return None
        return face

    def _failure_detail(self, job_id: str) -> str:
        lines = _tail(_log_path(job_id))
        detail = next((line.strip() for line in reversed(lines) if line.strip()),
                      "No diagnostic output was captured.")
        return _actionable_error(detail, lines)

    def _run_images(self, job_id: str, _input_path: Path | None) -> None:
        """Make each candidate in turn. Cancel stops after the running candidate."""
        job = self.jobs[job_id]
        count = job["settings"]["count"]
        job_dir = JOBS_ROOT / job_id
        candidates = job_dir / "candidates"
        error: str | None = None
        try:
            env = os.environ.copy()
            face_path = self._prepare_face(job) if job["settings"].get("keep_face") else None
            for index in range(1, count + 1):
                if job.get("status") == "cancelled":
                    break
                final = candidates / f"c{index}.png"
                if face_path is None:
                    passes = [(self._image_command(job, index), f"Making image {index} of {count}")]
                else:
                    # Pass 1 styles the image from the reference and the face crop; pass 2 edits
                    # that result against the crop to bring the face back. Both use the 9B model.
                    styled = candidates / f"c{index}_styled.png"
                    first_ref = sorted((job_dir / "refs").glob("ref*"))[0]
                    passes = [
                        (self._image_command(job, index, output=styled, model_dir=_image_face_model_dir(),
                                             image_paths=[str(first_ref), str(face_path)]),
                         f"Making image {index} of {count}, pass 1 of 2"),
                        (self._image_command(job, index, output=final, model_dir=_image_face_model_dir(),
                                             image_paths=[str(styled), str(face_path)],
                                             prompt=PRESERVE_FACE_PROMPT),
                         f"Making image {index} of {count}, pass 2 of 2"),
                    ]
                return_code = 0
                for position, (command, stage) in enumerate(passes):
                    return_code = self._spawn(job, command, start_stage=stage, cwd=job_dir, env=env)
                    with self.lock:
                        self.processes.pop(job_id, None)
                    if job.get("status") == "cancelled":
                        break
                    if return_code != 0 or not Path(command[command.index("--output") + 1]).is_file():
                        if position == 1 and face_path is not None:
                            # The second pass failed, so keep the first pass as the candidate.
                            shutil.copyfile(styled, final)
                            job["note"] = (f"Pass 2 failed for image {index}, so the first pass was kept. "
                                           f"Keeping the face may not be exact for this image.")
                            return_code = 0
                            break
                        error = self._failure_detail(job_id)
                        break
                if job.get("status") == "cancelled":
                    break
                if error is not None:
                    break
                if return_code != 0 or not final.is_file():
                    error = self._failure_detail(job_id)
                    break
            with self.lock:
                self.processes.pop(job_id, None)
                self.starting.discard(job_id)
                job["finished_at"] = _now()
                job["duration_seconds"] = round(time.time() - job["started_at"], 1)
                if job.get("status") == "cancelled":
                    job["stage"] = "Cancelled"
                elif error is None and _outputs_ready(job):
                    job.update(status="completed", stage="Complete", error=None)
                else:
                    job.update(status="failed", stage="Failed", error=error or "Not every image was written.")
                self.save()
        except Exception as failure:
            with self.lock:
                self.processes.pop(job_id, None)
                self.starting.discard(job_id)
                job.update(status="failed", stage="Failed", finished_at=_now(),
                           error=f"Could not start the image model: {failure}")
                self.save()
        self.dispatch()

    def _pending_edit_numbers(self, parent_id: str) -> list[int]:
        with self.lock:
            return [
                job["settings"]["version"] for job in self.jobs.values()
                if job.get("kind") == "edit" and job.get("settings", {}).get("parent") == parent_id
                and job.get("status") in ("queued", "running")
            ]

    def edit_running(self, parent_id: str) -> bool:
        with self.lock:
            return any(
                job.get("kind") == "edit" and job.get("status") == "running"
                and job.get("settings", {}).get("parent") == parent_id
                for job in self.jobs.values()
            )

    def create_edit(self, parent_id: str, instruction: str, pick: dict[str, Any] | None,
                    vision: bool) -> dict[str, Any]:
        """Queue an edit of a finished model. Its version number is reserved now."""
        with self.lock:
            parent = self.jobs.get(parent_id)
            if not parent:
                raise HTTPException(404, "Generation not found.")
            if parent.get("kind", DEFAULT_JOB_KIND) != "shape":
                raise HTTPException(409, "Edits apply to 3D models, not to images.")
            if parent.get("status") != "completed" or not (JOBS_ROOT / parent_id / "model.glb").is_file():
                raise HTTPException(409, "Edits need a finished model. This one is not complete.")
            parent_dir = JOBS_ROOT / parent_id
            number = edit_store.next_number(parent_dir, self._pending_edit_numbers(parent_id))
            job_id = str(uuid.uuid4())
            job_dir = JOBS_ROOT / job_id
            job_dir.mkdir(parents=True)
            (job_dir / "instruction.txt").write_text(instruction)
            settings = {
                "instruction": instruction, "pick": pick, "vision": vision,
                "parent": parent_id, "version": number,
            }
            job = {
                "id": job_id, "kind": "edit", "status": "queued", "stage": "Queued",
                "created_at": _now(), "started_at": None, "finished_at": None,
                "duration_seconds": None, "pid": None,
                "original_name": f"Edit: {instruction[:40]}", "image": None,
                "settings": settings, "error": None,
            }
            ranks = [item.get("queue_rank", 0) for item in self.queued()]
            job["queue_rank"] = max(ranks) + 1 if ranks else 0
            self.jobs[job_id] = job
            self.save()
        self.dispatch()
        return self.public(job)

    def _edit_command(self, job: dict[str, Any], source: Path) -> list[str]:
        settings = job["settings"]
        job_dir = JOBS_ROOT / job["id"]
        parent_dir = JOBS_ROOT / settings["parent"]
        pick = json.dumps(settings["pick"]) if settings.get("pick") else "none"
        return [
            str(LLM_PYTHON), "-m", "agent.run_edit",
            "--source", str(source),
            "--instruction-file", str(job_dir / "instruction.txt"),
            "--pick", pick,
            "--out", str(job_dir / "out.glb"),
            "--log", str(job_dir / "run.json"),
            "--vision", "on" if settings.get("vision", True) else "off",
            "--sheets", str(edit_store.views_dir(parent_dir, settings["version"])),
        ]

    def _run_edit(self, job_id: str, _input_path: Path | None) -> None:
        job = self.jobs[job_id]
        settings = job["settings"]
        parent_dir = JOBS_ROOT / settings["parent"]
        number = settings["version"]
        job_dir = JOBS_ROOT / job_id
        error: str | None = None
        record: dict[str, Any] | None = None
        try:
            source = edit_store.source_for(parent_dir, number, parent_dir / "model.glb")
            env = os.environ.copy()
            env["PYTHONPATH"] = str(BACKEND_DIR) + os.pathsep + env.get("PYTHONPATH", "")
            env["PYTHONUNBUFFERED"] = "1"
            command = self._edit_command(job, source)
            return_code = self._spawn(job, command, start_stage="Reading the model",
                                      cwd=BACKEND_DIR, env=env, timeout=EDIT_TIMEOUT_S)
            with self.lock:
                self.processes.pop(job_id, None)
            run_path = job_dir / "run.json"
            if job.get("status") == "cancelled":
                pass  # Nothing is written: the number is free again.
            elif return_code != 0 or not run_path.is_file():
                lines = _tail(_log_path(job_id))
                detail = next((line.strip() for line in reversed(lines) if line.strip()),
                              "No diagnostic output was captured.")
                error = _actionable_error(detail, lines)
            else:
                run = json.loads(run_path.read_text())
                record = _version_record(number, settings, run)
                if run.get("status") == "changed" and (job_dir / "out.glb").is_file():
                    edit_store.write_version(parent_dir, number, record, job_dir / "out.glb")
                else:
                    edit_store.write_version(parent_dir, number, record, None)
        except RunnerTimeout:
            minutes = EDIT_TIMEOUT_S / 60
            error = f"The edit took too long and was stopped (limit {minutes:g} min)."
        except Exception as failure:
            error = f"Could not run the edit: {failure}"
        with self.lock:
            self.processes.pop(job_id, None)
            self.starting.discard(job_id)
            job["finished_at"] = _now()
            job["duration_seconds"] = round(time.time() - job["started_at"], 1)
            if job.get("status") == "cancelled":
                job["stage"] = "Cancelled"
            elif error is not None:
                edit_store.write_version(parent_dir, number, {
                    "number": number, "instruction": settings["instruction"], "pick": settings.get("pick"),
                    "status": "failed", "error": error, "tool_calls": [], "note": "",
                    "created_at": _now(), "self_check": [],
                }, None)
                job.update(status="failed", stage="Failed", error=error)
            else:
                job.update(status="completed", stage="Complete", error=None)
            self.save()
        self.dispatch()

    def queued(self) -> list[dict[str, Any]]:
        """Queued jobs in the order they will run."""
        with self.lock:
            waiting = [job for job in self.jobs.values() if job.get("status") == "queued"]
        return sorted(waiting, key=lambda job: (job.get("queue_rank", 0), job.get("created_at", "")))

    def reorder(self, order: list[str]) -> list[dict[str, Any]]:
        """Set the queue order. Unknown ids are ignored; queued jobs left out keep their order at the end."""
        with self.lock:
            current = [job["id"] for job in self.queued()]
            known = set(current)
            wanted = list(dict.fromkeys(job_id for job_id in order if job_id in known))
            final = wanted + [job_id for job_id in current if job_id not in set(wanted)]
            for rank, job_id in enumerate(final):
                self.jobs[job_id]["queue_rank"] = rank
            self.save()
            return [self.public(job) for job in self.queued()]

    def dispatch(self) -> None:
        """Start the first queued job if nothing is running and there is memory for it."""
        while True:
            with self.lock:
                if self.active_job():
                    return
                queue = self.queued()
                if not queue:
                    return
                job = queue[0]
                job_dir = JOBS_ROOT / job["id"]
                input_path = None
                if job.get("kind", DEFAULT_JOB_KIND) == "shape":
                    input_path = next(job_dir.glob("original.*"), None)
                    if input_path is None:
                        job.update(status="failed", stage="Failed", finished_at=_now(), queue_rank=None,
                                   error="The queued image is missing.")
                        self.save()
                        continue  # Try the next one.
                if psutil.virtual_memory().available < MIN_AVAILABLE_MEMORY_BYTES:
                    if job.get("stage") != MEMORY_WAIT_STAGE:
                        job["stage"] = MEMORY_WAIT_STAGE
                        self.save()
                    return  # The queue loop tries again shortly.
                runner = self.runners.get(job.get("kind", DEFAULT_JOB_KIND))
                if runner is None:
                    job.update(status="failed", stage="Failed", finished_at=_now(), queue_rank=None,
                               error=f"Unknown job kind: {job.get('kind')}.")
                    self.save()
                    continue  # Try the next one.
                job.update(status="running", stage="Queued", started_at=time.time(), queue_rank=None)
                self.starting.add(job["id"])
                self.save()
            thread = threading.Thread(target=runner, args=(job["id"], input_path), daemon=True)
            thread.start()
            return

    def queue_loop(self, interval: float = QUEUE_POLL_SECONDS) -> None:
        """Keep the queue moving: retries after low memory, and after a restart."""
        while True:
            try:
                self.dispatch()
            except Exception:  # Never let the loop die; the next pass retries.
                pass
            time.sleep(interval)

    def _command(self, job: dict[str, Any], input_path: Path) -> list[str]:
        settings = job["settings"]
        job_dir = JOBS_ROOT / job["id"]
        command = [
            str(INFERENCE_PYTHON), "generate_pixal3d.py",
            "--image", str(input_path), "--output", str(job_dir / "model.glb"),
            "--resolution", str(settings["resolution"]),
            "--texture-size", str(settings["texture_size"]),
            "--target-faces", str(settings["target_faces"]),
            "--seed", str(settings["seed"]),
        ]
        if settings["quantize"]:
            command.extend(["--quantize", str(settings["quantize"])])
        if not settings["remove_background"]:
            command.append("--no-rembg")
        if not settings["estimate_camera"]:
            command.append("--no-moge")
        if settings["keep_largest"]:
            command.append("--keep-largest")
        command.extend(_mesh_flags(settings))
        command.extend(_sampler_flags(settings))
        if settings["save_checkpoints"]:
            command.extend(["--save-checkpoints", str(job_dir / "checkpoints")])
        return command

    def _run(self, job_id: str, input_path: Path) -> None:
        job = self.jobs[job_id]
        command = self._command(job, input_path)
        self._execute(
            job, command, action="start", fallback="No diagnostic output was captured.",
            start_stage="Loading local model weights",
        )

    def stop_edits(self) -> None:
        """Stop every running edit runner. Called on shutdown: an edit cannot be resumed, so a
        runner left behind would only hold the model's memory with nothing to report to."""
        with self.lock:
            running = [(job, self.processes.get(job["id"])) for job in self.jobs.values()
                       if job.get("kind") == "edit" and job.get("status") == "running"]
        for job, process in running:
            pid = process.pid if process else job.get("pid")
            if isinstance(pid, int):
                _stop_group(pid, grace=2.0, process=process)
            with self.lock:
                job.update(status="failed", stage="Failed", finished_at=_now(),
                           error="The server stopped during the edit.")
        if running:
            with self.lock:
                self.save()

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise HTTPException(404, "Generation not found.")
            if job.get("status") == "queued":
                raise HTTPException(409, "This generation is queued; remove it from the queue instead.")
            if job.get("status") != "running":
                raise HTTPException(409, "This generation is not running.")
            process = self.processes.get(job_id)
            pid = process.pid if process else job.get("pid")
            if not isinstance(pid, int) or not _process_matches(job):
                raise HTTPException(409, "The recorded inference process is no longer available.")
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            job.update(status="cancelled", stage="Cancelling", finished_at=_now())
            self.save()
            return self.public(job)

    def resume(self, job_id: str) -> dict[str, Any]:
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise HTTPException(404, "Generation not found.")
            checkpoint = JOBS_ROOT / job_id / "checkpoints" / "shape_latent.npz"
            if job.get("status") not in {"failed", "cancelled"} or not checkpoint.is_file():
                raise HTTPException(409, "Resume is available only when the upstream shape_latent checkpoint exists.")
            if self.active_job():
                raise HTTPException(409, "A generation is already running.")
            job.update(status="running", stage="Resuming from shape latent", error=None,
                       started_at=time.time(), finished_at=None, duration_seconds=None, pid=None)
            self.starting.add(job_id)
            self.save()
        thread = threading.Thread(target=self._run_resume, args=(job_id,), daemon=True)
        thread.start()
        return self.public(job)

    def _run_resume(self, job_id: str) -> None:
        job = self.jobs[job_id]
        job_dir = JOBS_ROOT / job_id
        original = next(job_dir.glob("original.*"), None)
        if original is None:
            with self.lock:
                self.starting.discard(job_id)
                job.update(status="failed", stage="Failed", error="Original input image is missing.")
                self.save()
            self.dispatch()
            return
        settings = job["settings"]
        command = [
            str(INFERENCE_PYTHON), "resume_pixal3d.py", "--image", str(original),
            "--ckpt", str(job_dir / "checkpoints"), "--output", str(job_dir / "model.glb"),
            "--texture-size", str(settings["texture_size"]),
            "--target-faces", str(settings["target_faces"]), "--seed", str(settings["seed"]),
        ]
        if not settings["remove_background"]:
            command.append("--no-rembg")
        if settings["keep_largest"]:
            command.append("--keep-largest")
        command.extend(_mesh_flags(settings))
        command.extend(_sampler_flags(settings, texture_only=True))
        self._execute_resume(job, command)

    def _execute_resume(self, job: dict[str, Any], command: list[str]) -> None:
        self._execute(job, command, action="resume", fallback="Resume failed.")

    def refine(self, job_id: str, request: DetailRequest) -> dict[str, Any]:
        """Start a detail-region refinement: rebuild the box on its own and merge it in."""
        with self.lock:
            job = self.jobs.get(job_id)
            if not job:
                raise HTTPException(404, "Generation not found.")
            job_dir = JOBS_ROOT / job_id
            if job.get("status") != "completed" or not (job_dir / "model.glb").is_file():
                raise HTTPException(409, "Refine a region only on a completed generation.")
            if not (job_dir / "checkpoints" / "shape_latent.npz").is_file():
                raise HTTPException(409, "This generation has no saved checkpoints to refine from.")
            if self.active_job():
                raise HTTPException(409, "A generation is already running.")
            _validate_box(request.box, job.get("image") or {})
            if psutil.virtual_memory().available < MIN_AVAILABLE_MEMORY_BYTES:
                raise HTTPException(503, "Free at least 5 GB of memory before refining a region.")
            job.update(status="running", stage=DETAIL_PHASES[0], phase=DETAIL_PHASES[0], error=None,
                       started_at=time.time(), finished_at=None, duration_seconds=None, pid=None,
                       detail=request.model_dump())
            self.starting.add(job_id)
            self.save()
        thread = threading.Thread(target=self._run_detail, args=(job_id,), daemon=True)
        thread.start()
        return self.public(job)

    def _detail_commands(self, job: dict[str, Any]) -> list[tuple[str, list[str]]]:
        settings = job["settings"]
        job_dir = JOBS_ROOT / job["id"]
        detail_dir = job_dir / "detail"
        python = str(INFERENCE_PYTHON)
        box = [f"{value:g}" for value in job["detail"]["box"]]
        try:
            fov = float(json.loads((job_dir / "checkpoints" / "camera.json").read_text())["camera_angle_x"])
        except (OSError, ValueError, KeyError, TypeError):
            fov = DEFAULT_FOV_RAD
        prepare = [python, "-m", "sculptor_ext.detail_input",
                   "--job-dir", str(job_dir), "--box", *box, "--out", str(detail_dir)]
        # The detail image is already cut out, so no background removal. The
        # network is told the full image's fov (see detail_input.build_detail).
        refine = [python, "generate_pixal3d.py",
                  "--image", str(detail_dir / "detail_input.png"), "--no-rembg",
                  "--output", str(detail_dir / "unused.glb"),
                  "--resolution", str(job["detail"]["resolution"]),
                  "--fov", repr(fov), "--seed", str(settings["seed"]),
                  *_sampler_flags(settings),
                  "--raw-mesh-out", str(detail_dir / "raw_mesh.npz"),
                  "--save-checkpoints", str(detail_dir / "ckpt")]
        original = next(job_dir.glob("original.*"), job_dir / "original.png")
        merge = [python, "resume_pixal3d.py", "--image", str(original),
                 "--ckpt", str(job_dir / "checkpoints"), "--output", str(job_dir / "model.glb"),
                 "--texture-size", str(settings["texture_size"]),
                 "--target-faces", str(settings["target_faces"]), "--seed", str(settings["seed"])]
        if not settings["remove_background"]:
            merge.append("--no-rembg")
        if settings["keep_largest"]:
            merge.append("--keep-largest")
        # The merge works on the watertight rebuild, so it needs one even when
        # the job turned it off.
        solid_grid = settings.get("solid_grid") or 0
        merge.extend(_mesh_flags({**settings, "solid_grid": solid_grid if solid_grid > 0 else 768}))
        merge.extend(["--detail", str(detail_dir), "--reuse-texture"])
        return list(zip(DETAIL_PHASES, (prepare, refine, merge)))

    def _run_detail(self, job_id: str) -> None:
        job = self.jobs[job_id]
        detail_dir = JOBS_ROOT / job_id / "detail"
        log_path = _log_path(job_id)
        error = None
        try:
            # A new region replaces the last one: the merge always starts again
            # from the full model's checkpoints.
            shutil.rmtree(detail_dir, ignore_errors=True)
            for phase, command in self._detail_commands(job):
                with self.lock:
                    if job["status"] == "cancelled":
                        break
                    job.update(stage=phase, phase=phase)
                    self.save()
                with log_path.open("ab") as log:
                    log.write(f"\n{PHASE_MARKER}{phase} ({_now()}) ===\n".encode())
                if self._spawn(job, command) != 0 and job["status"] != "cancelled":
                    lines = _tail(log_path)
                    detail = next((line.strip() for line in reversed(lines) if line.strip()),
                                  f"{phase} failed.")
                    error = f"Region refinement failed; the previous model is unchanged. {_actionable_error(detail, lines)}"
                    break
        except Exception as exc:
            error = f"Could not refine the region: {exc}"
        with self.lock:
            self.processes.pop(job_id, None)
            self.starting.discard(job_id)
            if job["status"] == "cancelled":
                error = "Region refinement was cancelled; the previous model is unchanged."
            # The model on disk is still valid after a failure or cancel: the
            # merge writes it only when it succeeds.
            job.update(status="completed", stage="Complete", error=error, phase=None,
                       finished_at=_now(), duration_seconds=round(time.time() - job["started_at"], 1))
            self.save()
        self.dispatch()

    def _spawn(
        self,
        job: dict[str, Any],
        command: list[str],
        start_stage: str | None = None,
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> int:
        """Run one command for a job, recording its pid, and return its exit code.

        Engine jobs run in the engine folder; image jobs pass their own cwd and env. With a
        timeout, a run that goes past it is stopped (its whole process group) and RunnerTimeout
        is raised.
        """
        job_id = job["id"]
        with _log_path(job_id).open("ab") as log:
            process = subprocess.Popen(
                command, cwd=cwd or ENGINE_ROOT, env=env or _engine_env(), stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            with self.lock:
                self.processes[job_id] = process
                self.starting.discard(job_id)
                job["pid"] = process.pid
                if start_stage:
                    job["stage"] = start_stage
                self.save()
            try:
                return process.wait() if timeout is None else process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _stop_group(process.pid, process=process)
                raise RunnerTimeout(timeout) from None

    def _execute(
        self,
        job: dict[str, Any],
        command: list[str],
        *,
        action: str,
        fallback: str,
        start_stage: str | None = None,
    ) -> None:
        """Run one engine command for a job and record its outcome.

        action names the operation in errors ("start" or "resume"). fallback is the
        message used when the log has no lines to report.
        """
        job_id = job["id"]
        log_path = _log_path(job_id)
        try:
            return_code = self._spawn(job, command, start_stage)
            with self.lock:
                self.processes.pop(job_id, None)
                job["finished_at"] = _now()
                job["duration_seconds"] = round(time.time() - job["started_at"], 1)
                if job["status"] == "cancelled":
                    job["stage"] = "Cancelled"
                elif return_code == 0 and (JOBS_ROOT / job_id / "model.glb").is_file():
                    job.update(status="completed", stage="Complete", error=None)
                else:
                    lines = _tail(log_path)
                    detail = next((line.strip() for line in reversed(lines) if line.strip()), fallback)
                    job.update(status="failed", stage="Failed", error=_actionable_error(detail, lines))
                self.save()
        except Exception as error:
            with self.lock:
                self.processes.pop(job_id, None)
                self.starting.discard(job_id)
                job.update(status="failed", stage="Failed", finished_at=_now(),
                           error=f"Could not {action} Pixal3D: {error}")
                self.save()
        self.dispatch()

    def public(self, job: dict[str, Any]) -> dict[str, Any]:
        job_id = job["id"]
        directory = JOBS_ROOT / job_id
        lines = _tail(_log_path(job_id))
        elapsed = job.get("duration_seconds")
        if job.get("status") == "running" and isinstance(job.get("started_at"), (int, float)):
            elapsed = round(time.time() - job["started_at"], 1)
        process_memory = None
        pid = job.get("pid")
        if isinstance(pid, int) and psutil.pid_exists(pid):
            try:
                process_memory = psutil.Process(pid).memory_info().rss
            except psutil.Error:
                pass
        stage = job.get("stage")
        if job.get("status") == "running":
            stage = _stage_from_logs(lines)
            if job.get("phase"):
                # Read stages only from this phase's own output.
                start = max((i for i, line in enumerate(lines) if PHASE_MARKER in line), default=len(lines))
                stage = _stage_from_logs(lines[start + 1:])
                # A refinement runs three commands; name the phase, then the step within it.
                stage = job["phase"] if stage == "Starting inference" else f"{job['phase']}: {stage}"
        model_path = directory / "model.glb"
        queue_position = None
        if job.get("status") == "queued":
            queue_position = next((index + 1 for index, item in enumerate(self.queued()) if item["id"] == job_id), None)
        return {
            "id": job_id,
            "kind": job.get("kind", DEFAULT_JOB_KIND),
            "status": job.get("status"),
            "stage": stage,
            "created_at": job.get("created_at"),
            "duration_seconds": elapsed,
            "original_name": job.get("original_name"),
            "image": job.get("image"),
            "settings": job.get("settings"),
            "error": job.get("error"),
            "note": job.get("note"),
            "logs": lines,
            "memory_bytes": process_memory,
            "has_model": model_path.is_file(),
            # Changes whenever model.glb is rewritten, so the viewer can bust its cache.
            "model_version": model_path.stat().st_mtime_ns if model_path.is_file() else None,
            "has_previous_model": (directory / "model_before_detail.glb").is_file(),
            "detail": job.get("detail"),
            "queue_position": queue_position,
            "can_resume": job.get("status") in {"failed", "cancelled"} and
                          (directory / "checkpoints" / "shape_latent.npz").is_file(),
            "candidates": _candidate_numbers(job) if job.get("kind") == "image" else None,
        }

    def list(self) -> list[dict[str, Any]]:
        with self.lock:
            values = list(self.jobs.values())
        return [self.public(job) for job in sorted(values, key=lambda item: item.get("created_at", ""), reverse=True)]


def _version_record(number: int, settings: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    """The version JSON the UI shows, built from the runner's log."""
    changed = run.get("status") == "changed"
    return {
        "number": number,
        "instruction": settings["instruction"],
        "pick": settings.get("pick"),
        "status": "ready" if changed else "no_change",
        "note": run.get("note", ""),
        "tool_calls": [call for rnd in run.get("rounds", []) for call in rnd.get("calls", [])],
        "texture": run.get("texture", "none"),
        "untextured_area_pct": run.get("untextured_area_pct", 0.0),
        "self_check": run.get("self_check", []),
        "located": run.get("located", []),
        "stop_reason": run.get("stop_reason"),
        "size_mm_before": run.get("size_mm_before"),
        "size_mm_after": run.get("size_mm_after"),
        "vision": run.get("vision"),
        "seconds": run.get("seconds"),
        "generate_seconds": run.get("generate_seconds"),
        "render_seconds": run.get("render_seconds"),
        "peak_rss_gb": run.get("peak_rss_gb"),
        "created_at": _now(),
    }


def _validate_box(box: tuple[float, float, float, float], image: dict[str, Any]) -> None:
    x0, y0, x1, y1 = box
    width, height = image.get("width"), image.get("height")
    if not width or not height:
        raise HTTPException(422, "The original image size is unknown, so the region cannot be checked.")
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise HTTPException(422, "The region must lie inside the original image.")
    if x1 - x0 < MIN_DETAIL_SIDE or y1 - y0 < MIN_DETAIL_SIDE:
        raise HTTPException(422, f"Make the region at least {MIN_DETAIL_SIDE} pixels on each side.")
    if (x1 - x0) * (y1 - y0) > MAX_DETAIL_AREA_SHARE * width * height:
        raise HTTPException(422, "Choose a smaller region: at most 80% of the image.")


def _actionable_error(detail: str, lines: list[str]) -> str:
    text = "\n".join(lines).lower()
    if "out of memory" in text or "memoryerror" in text or "allocation" in text and "failed" in text:
        return "Pixal3D ran out of unified memory. Close other GPU-heavy apps and retry at 512 resolution, optionally with INT4."
    if "permission" in text or "gated" in text or "401" in text or "403" in text:
        return "Hugging Face denied access to a model file. Accept the model terms and authenticate with the local Hugging Face CLI."
    return detail


manager = JobManager()


@app.post("/api/jobs")
async def create_job(image: UploadFile = File(...), settings: str = Form("{}")) -> dict[str, Any]:
    content, metadata = await validate_upload(image)
    try:
        parsed_settings = GenerationSettings.model_validate_json(settings)
    except ValidationError as error:
        raise HTTPException(422, error.errors()) from None
    return manager.create(content, metadata, parsed_settings)


@app.post("/api/images")
async def create_image_job(
    prompt: str = Form(""),
    count: int = Form(2),
    size: int = Form(1024),
    aspect: str = Form("3:4"),
    seed: int | None = Form(None),
    keep_face: bool = Form(False),
    refs: list[UploadFile] = File(default=[]),
) -> dict[str, Any]:
    prompt = prompt.strip()
    if not 1 <= len(prompt) <= PROMPT_MAX_CHARACTERS:
        raise HTTPException(422, f"Write a prompt of 1 to {PROMPT_MAX_CHARACTERS} characters.")
    if not 1 <= count <= IMAGE_MAX_COUNT:
        raise HTTPException(422, f"Make between 1 and {IMAGE_MAX_COUNT} images.")
    if size not in IMAGE_SIZES:
        raise HTTPException(422, "Choose a size of 512, 768 or 1024.")
    if aspect not in IMAGE_ASPECTS:
        raise HTTPException(422, "Choose an aspect of 1:1, 3:4 or 2:3.")
    if len(refs) > IMAGE_MAX_REFS:
        raise HTTPException(422, f"Use at most {IMAGE_MAX_REFS} reference images.")
    if seed is not None and seed < 0:
        raise HTTPException(422, "The seed must be zero or more.")
    if keep_face and not refs:
        raise HTTPException(422, "Add a reference photo to keep facial features.")
    reference_files: list[tuple[bytes, str]] = []
    for upload in refs:
        content, metadata = await validate_upload(upload)
        reference_files.append((content, Path(metadata["filename"]).suffix.lower()))
    return manager.create_image(prompt, reference_files, count, size, aspect, seed, keep_face)


def _image_candidate_path(job_id: str, index: int) -> Path:
    job = manager.jobs.get(job_id)
    if not job or job.get("kind") != "image":
        raise HTTPException(404, "Image job not found.")
    if not 1 <= index <= int((job.get("settings") or {}).get("count", 0)):
        raise HTTPException(404, "No such candidate.")
    path = JOBS_ROOT / job_id / "candidates" / f"c{index}.png"
    if not path.is_file():
        raise HTTPException(404, "This candidate has not been made yet.")
    return path


@app.get("/api/jobs/{job_id}/candidates/{index}")
def get_candidate(job_id: str, index: int) -> FileResponse:
    return FileResponse(_image_candidate_path(job_id, index), media_type="image/png")


@app.post("/api/jobs/{job_id}/candidates/{index}/use")
def use_candidate(job_id: str, index: int) -> dict[str, Any]:
    """Start a normal Generate 3D job from one candidate, with the default settings."""
    path = _image_candidate_path(job_id, index)
    content = path.read_bytes()
    with Image.open(BytesIO(content)) as image:
        width, height, image_format = image.width, image.height, image.format
    metadata = {
        "filename": f"candidate-{index}.png", "width": width, "height": height,
        "size_bytes": len(content), "format": image_format,
    }
    return manager.create(content, metadata, GenerationSettings())


class EditPick(BaseModel):
    centre: list[float] = Field(min_length=3, max_length=3)
    radius: float = Field(gt=0, le=1)


class EditRequest(BaseModel):
    instruction: str = Field(min_length=1, max_length=MAX_INSTRUCTION_CHARACTERS)
    pick: EditPick | None = None
    vision: bool = True


@app.post("/api/jobs/{job_id}/edits")
def create_edit(job_id: str, request: EditRequest) -> dict[str, Any]:
    _job_dir(job_id)
    instruction = request.instruction.strip()
    if not instruction:
        raise HTTPException(422, "Write an instruction first.")
    pick = None
    if request.pick is not None:
        if any(not 0 <= value <= 1 for value in request.pick.centre):
            raise HTTPException(422, "The picked point must be normalised, between 0 and 1 on each axis.")
        pick = {"centre": request.pick.centre, "radius": request.pick.radius}
    return manager.create_edit(job_id, instruction, pick, request.vision)


@app.get("/api/jobs/{job_id}/edits")
def list_edits(job_id: str) -> dict[str, Any]:
    directory = _job_dir(job_id)
    with manager.lock:
        pending = [
            {"id": job["id"], "status": job["status"], "stage": job.get("stage"),
             "version": job["settings"]["version"], "instruction": job["settings"]["instruction"]}
            for job in manager.jobs.values()
            if job.get("kind") == "edit" and job["settings"].get("parent") == job_id
            and job.get("status") in ("queued", "running")
        ]
        accepted = manager.jobs.get(job_id, {}).get("accepted_version")
    return {"versions": edit_store.list_versions(directory), "pending": pending, "accepted": accepted}


@app.get("/api/jobs/{job_id}/edits/{number}/model")
def get_edit_model(job_id: str, number: int) -> FileResponse:
    path = edit_store.version_glb(_job_dir(job_id), number)
    if not path.is_file():
        raise HTTPException(404, "This version has no model.")
    return FileResponse(path, media_type="model/gltf-binary")


@app.get("/api/jobs/{job_id}/edits/{number}/views/{name}")
def get_edit_view(job_id: str, number: int, name: str) -> FileResponse:
    path = edit_store.view_file(_job_dir(job_id), number, name)
    if path is None:
        raise HTTPException(404, "That view was not saved for this version.")
    return FileResponse(path, media_type="image/png" if path.suffix == ".png" else "application/json")


@app.post("/api/jobs/{job_id}/edits/{number}/accept")
def accept_edit(job_id: str, number: int) -> dict[str, Any]:
    directory = _job_dir(job_id)
    job = manager.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Generation not found.")
    with manager.lock:
        if job.get("status") == "running" or manager.edit_running(job_id):
            raise HTTPException(409, "Wait for the running job to finish before accepting an edit.")
        if edit_store.read_version(directory, number) is None:
            raise HTTPException(404, "No such version.")
        if not edit_store.version_glb(directory, number).is_file():
            raise HTTPException(409, "This version has no model to accept.")
        edit_store.accept_version(directory, number)
        job["accepted_version"] = number
        manager.save()
        return manager.public(job)


@app.delete("/api/jobs/{job_id}/edits/{number}")
def discard_edit(job_id: str, number: int) -> dict[str, Any]:
    directory = _job_dir(job_id)
    with manager.lock:
        if any(job.get("kind") == "edit" and job["settings"].get("parent") == job_id
               and job["settings"].get("version") == number and job.get("status") == "running"
               for job in manager.jobs.values()):
            raise HTTPException(409, "This version is being made; discard it when the edit finishes.")
    if not edit_store.delete_version(directory, number):
        raise HTTPException(404, "No such version.")
    return {"deleted": number}


class QueueOrder(BaseModel):
    order: list[str]


@app.get("/api/queue")
def get_queue() -> list[dict[str, Any]]:
    return [manager.public(job) for job in manager.queued()]


@app.put("/api/queue")
def reorder_queue(request: QueueOrder) -> list[dict[str, Any]]:
    return manager.reorder(request.order)


@app.on_event("startup")
def start_queue() -> None:
    threading.Thread(target=manager.queue_loop, daemon=True).start()


@app.on_event("shutdown")
def stop_edit_runners() -> None:
    manager.stop_edits()


@app.get("/api/jobs")
def list_jobs() -> list[dict[str, Any]]:
    return manager.list()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    _job_dir(job_id)
    job = manager.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Generation not found.")
    return manager.public(job)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    _job_dir(job_id)
    return manager.cancel(job_id)


@app.post("/api/jobs/{job_id}/resume")
def resume_job(job_id: str) -> dict[str, Any]:
    _job_dir(job_id)
    return manager.resume(job_id)


@app.post("/api/jobs/{job_id}/detail")
def refine_region(job_id: str, request: DetailRequest) -> dict[str, Any]:
    _job_dir(job_id)
    return manager.refine(job_id, request)


@app.post("/api/jobs/{job_id}/model")
async def save_model(job_id: str, request: Request) -> dict[str, Any]:
    """Replace the job's model with an edited GLB (from sculpt mode).

    The first save keeps the previous model as model_before_sculpt.glb.
    """
    directory = _job_dir(job_id)
    job = manager.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Generation not found.")
    if job.get("status") == "running" or manager.edit_running(job_id):
        raise HTTPException(409, "Wait for the running job to finish before saving.")
    model_path = directory / "model.glb"
    if not model_path.is_file():
        raise HTTPException(409, "This generation has no model to replace.")
    length = int(request.headers.get("content-length") or 0)
    if length > MAX_MODEL_BYTES:
        raise HTTPException(413, "The model is larger than 512 MB.")
    content = await request.body()
    if len(content) > MAX_MODEL_BYTES:
        raise HTTPException(413, "The model is larger than 512 MB.")
    # A binary glTF starts with the magic "glTF", version 2 and the total length.
    if len(content) < 12 or content[:4] != b"glTF" or int.from_bytes(content[4:8], "little") != 2 \
            or int.from_bytes(content[8:12], "little") != len(content):
        raise HTTPException(422, "The upload is not a valid binary glTF (GLB) file.")
    backup = directory / "model_before_sculpt.glb"
    if not backup.exists():
        shutil.copy2(model_path, backup)
    temp = directory / "model.glb.tmp"
    temp.write_bytes(content)
    os.replace(temp, model_path)
    # An STL converted from the old model is now stale.
    (directory / "model.stl").unlink(missing_ok=True)
    return manager.public(job)


@app.get("/api/jobs/{job_id}/download")
def download_model(job_id: str) -> FileResponse:
    model_path = _job_dir(job_id) / "model.glb"
    if not model_path.is_file():
        raise HTTPException(404, "This generation has no completed GLB.")
    return FileResponse(model_path, filename=f"pixal3d-{job_id[:8]}.glb", media_type="model/gltf-binary", headers=NO_CACHE)


@app.get("/api/jobs/{job_id}/original")
def download_original(job_id: str) -> FileResponse:
    directory = _job_dir(job_id)
    original = next(directory.glob("original.*"), None)
    if original is None:
        raise HTTPException(404, "Original image not found.")
    return FileResponse(original, filename=manager.jobs[job_id]["original_name"], headers=NO_CACHE)


@app.get("/api/jobs/{job_id}/refs/{number}")
def download_reference(job_id: str, number: int) -> FileResponse:
    """A reference image an image job was made with, so the form can show and reuse it."""
    directory = _job_dir(job_id) / "refs"
    reference = next(directory.glob(f"ref{number}.*"), None) if directory.is_dir() else None
    if reference is None:
        raise HTTPException(404, "Reference image not found.")
    return FileResponse(reference, headers=NO_CACHE)


@app.get("/api/jobs/{job_id}/archive")
def download_archive(job_id: str) -> FileResponse:
    directory = _job_dir(job_id)
    archive_path = directory / "generation-files.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in directory.rglob("*"):
            if path.is_file() and path != archive_path:
                archive.write(path, path.relative_to(directory))
    return FileResponse(archive_path, filename=f"pixal3d-{job_id[:8]}-files.zip", headers=NO_CACHE)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict[str, bool]:
    directory = _job_dir(job_id)
    with manager.lock:
        # Checked under the lock so the queue cannot start this job meanwhile.
        job = manager.jobs.get(job_id)
        if job and job.get("status") == "running":
            raise HTTPException(409, "Cancel the running generation before deleting it.")
        manager.jobs.pop(job_id, None)
        manager.save()
    shutil.rmtree(directory, ignore_errors=True)
    return {"deleted": True}


@app.post("/api/jobs/{job_id}/stl")
def convert_to_stl(job_id: str) -> dict[str, Any]:
    directory = _job_dir(job_id)
    model_path = directory / "model.glb"
    if not model_path.is_file():
        raise HTTPException(404, "This generation has no completed GLB.")
    import trimesh

    loaded = trimesh.load(model_path, force="scene")
    meshes = [geometry for geometry in loaded.geometry.values() if isinstance(geometry, trimesh.Trimesh)]
    if not meshes:
        raise HTTPException(422, "The GLB contains no triangle mesh to convert.")
    merged = trimesh.util.concatenate(meshes)
    # STL carries no colour, so drop the texture visuals first: splitting a
    # textured mesh into components copies the texture for every component.
    # GLB also splits vertices at texture seams, so rebuild by position.
    mesh = trimesh.Trimesh(vertices=merged.vertices, faces=merged.faces, process=True)
    stl_path = directory / "model.stl"
    mesh.export(stl_path)
    # trimesh 5 no longer provides edges_unique_counts; count edge uses directly.
    _, edge_use = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    non_manifold = int((edge_use > 2).sum())
    components = len(mesh.split(only_watertight=False))
    return {
        "download_url": f"/api/jobs/{job_id}/stl/download",
        "diagnostics": {
            "watertight": bool(mesh.is_watertight),
            "non_manifold_edges": non_manifold,
            "components": components,
            "bounds_dimensions": [round(float(value), 5) for value in mesh.extents],
            "triangles": int(len(mesh.faces)),
            "printable": False,
            "warning": "STL removes colour and PBR materials. Export success does not confirm printability.",
        },
    }


@app.get("/api/jobs/{job_id}/stl/download")
def download_stl(job_id: str) -> FileResponse:
    stl_path = _job_dir(job_id) / "model.stl"
    if not stl_path.is_file():
        raise HTTPException(404, "Convert this GLB to STL first.")
    return FileResponse(stl_path, filename=f"pixal3d-{job_id[:8]}.stl", media_type="model/stl", headers=NO_CACHE)


def _hf_cli() -> Path | None:
    candidate = INFERENCE_PYTHON.parent / "hf"
    if candidate.is_file():
        return candidate
    found = shutil.which("hf")
    return Path(found) if found else None


def _hf_authenticated() -> bool:
    cli = _hf_cli()
    if not cli:
        return False
    env = os.environ.copy()
    if env.get("HFTOKEN") and not env.get("HF_TOKEN"):
        env["HF_TOKEN"] = env["HFTOKEN"]
    try:
        result = subprocess.run(
            [str(cli), "auth", "whoami"], capture_output=True, text=True,
            timeout=8, check=False, env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _pixal3d_checkpoint_dir(home: Path) -> Path:
    return (home / ".cache" / "huggingface" / "hub" /
            "models--TencentARC--Pixal3D" / "snapshots" /
            PIXAL3D_REVISION / "ckpts")


def inspect_setup(
    *, home: Path | None = None, engine_root: Path | None = None,
    inference_python: Path | None = None, disk_path: Path | None = None,
) -> dict[str, Any]:
    home = home or Path.home()
    engine_root = engine_root or ENGINE_ROOT
    inference_python = inference_python or INFERENCE_PYTHON
    disk_path = disk_path or DATA_ROOT.parent

    pixal_dir = _pixal3d_checkpoint_dir(home)
    pixal_missing = [name for name in PIXAL3D_FILES if not (pixal_dir / name).is_file()]
    large_dir = (home / ".cache" / "huggingface" / "hub" /
                 "models--microsoft--TRELLIS-image-large" / "snapshots" /
                 TRELLIS_LARGE_REVISION / "ckpts")
    trellis_4b_dir = (home / ".cache" / "huggingface" / "hub" /
                      "models--microsoft--TRELLIS.2-4B" / "snapshots" /
                      TRELLIS_4B_REVISION / "ckpts")
    ss_decoder_available = ((pixal_dir / SS_DECODER).is_file() or
                            (large_dir / SS_DECODER).is_file())
    tex_decoder_available = ((pixal_dir / TEX_DECODER).is_file() or
                             (trellis_4b_dir / TEX_DECODER).is_file())
    dino_root = (home / ".cache" / "huggingface" / "hub" /
                 "models--facebook--dinov3-vitl16-pretrain-lvd1689m" / "snapshots")
    dino_files = list(dino_root.glob("*/*.safetensors")) if dino_root.is_dir() else []
    naf_file = engine_root / "weights" / "naf_release.safetensors"
    moge_root = (home / ".cache" / "huggingface" / "hub" /
                 "models--Ruicheng--moge-2-vitl" / "snapshots")
    moge_available = moge_root.is_dir() and (
        any(moge_root.glob("*/model.pt")) or any(moge_root.glob("*/*.safetensors")))

    mlx_available = False
    mlx_device = None
    if inference_python.is_file():
        try:
            result = subprocess.run(
                [str(inference_python), "-c",
                 "import mlx.core as mx; print(mx.default_device())"],
                capture_output=True, text=True, timeout=15, check=False,
            )
            mlx_available = result.returncode == 0
            mlx_device = result.stdout.strip() if mlx_available else None
        except (OSError, subprocess.TimeoutExpired):
            pass

    try:
        disk_free = shutil.disk_usage(disk_path).free
    except OSError:
        disk_free = 0
    memory = psutil.virtual_memory()

    arch = platform.machine()
    apple_silicon = platform.system() == "Darwin" and arch in {"arm64", "aarch64"}
    python_available = inference_python.is_file()
    engine_available = (engine_root / "generate_pixal3d.py").is_file()
    authenticated = _hf_authenticated()
    ready = all((apple_silicon, python_available, engine_available, mlx_available,
                 not pixal_missing, ss_decoder_available, tex_decoder_available,
                 bool(dino_files), naf_file.is_file()))

    return {
        "ready": ready,
        "system": {
            "platform": platform.platform(), "architecture": arch,
            "macos": platform.mac_ver()[0] or None,
            "apple_silicon": apple_silicon,
            "memory_total_bytes": memory.total,
            "memory_available_bytes": memory.available,
        },
        "runtime": {
            "python": str(inference_python), "python_available": python_available,
            "engine_path": str(engine_root), "engine_available": engine_available,
            "mlx_available": mlx_available, "mlx_device": mlx_device,
        },
        "models": {
            "pixal3d_available": not pixal_missing, "pixal3d_missing": pixal_missing,
            "pixal3d_directory": str(pixal_dir),
            "dinov3_available": bool(dino_files), "dinov3_directory": str(dino_root),
            "naf_available": naf_file.is_file(), "naf_path": str(naf_file),
            "moge_available": moge_available, "moge_directory": str(moge_root),
            "sparse_decoder_available": ss_decoder_available,
            "texture_decoder_available": tex_decoder_available,
        },
        "hugging_face": {
            "cli_available": _hf_cli() is not None, "authenticated": authenticated,
            "dinov3_access_url": f"https://huggingface.co/{DINOV3_REPO}",
        },
        "storage": {"free_bytes": disk_free, "download_required_bytes": 27_000_000_000},
    }


async def validate_upload(upload: UploadFile) -> tuple[bytes, dict[str, Any]]:
    from io import BytesIO

    filename = Path(upload.filename or "image").name
    if Path(filename).suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise HTTPException(415, "Choose a PNG, JPEG, or WebP image.")
    content = await upload.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(400, "The uploaded image is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Images must be 20 MB or smaller.")

    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(415, "Choose a PNG, JPEG, or WebP image.")
            width, height, image_format = image.width, image.height, image.format
            image.verify()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "This file is not a readable image.") from None

    if width < 128 or height < 128:
        raise HTTPException(400, "Use an image at least 128 x 128 pixels.")
    if width > 12000 or height > 12000:
        raise HTTPException(400, "Image dimensions must be 12,000 pixels or smaller.")
    return content, {
        "filename": filename, "format": image_format, "width": width,
        "height": height, "size_bytes": len(content),
    }


@app.get("/api/status")
def status() -> dict[str, Any]:
    return {**inspect_setup(), "image": inspect_image_setup()}


@app.post("/api/validate-image")
async def validate_image(image: UploadFile = File(...)) -> dict[str, Any]:
    _, metadata = await validate_upload(image)
    return metadata


def _setup_state() -> dict[str, Any]:
    try:
        state = json.loads(SETUP_STATE_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        state = {"status": "idle", "kind": None, "message": None}
    state["logs"] = _tail(SETUP_LOG, limit=200)
    return state


def _save_setup_state(state: dict[str, Any]) -> None:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    temp = SETUP_STATE_PATH.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2))
    os.replace(temp, SETUP_STATE_PATH)


SETUP_SCRIPTS = {
    "runtime": "setup_runtime.sh",
    "download": "download_models.sh",
    "image": "setup_image_model.sh",
}


def _setup_worker(kind: Literal["runtime", "download", "image"]) -> None:
    global SETUP_PROCESS
    script = PROJECT_ROOT / "scripts" / SETUP_SCRIPTS[kind]
    env = os.environ.copy()
    if env.get("HFTOKEN") and not env.get("HF_TOKEN"):
        env["HF_TOKEN"] = env["HFTOKEN"]
    try:
        with SETUP_LOG.open("ab") as log:
            process = subprocess.Popen(
                ["/bin/bash", str(script)], cwd=PROJECT_ROOT, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            with SETUP_LOCK:
                SETUP_PROCESS = process
                state = _setup_state()
                state.update(pid=process.pid, message=f"{kind.title()} task is running.")
                _save_setup_state({key: value for key, value in state.items() if key != "logs"})
            return_code = process.wait()
        with SETUP_LOCK:
            SETUP_PROCESS = None
            state = _setup_state()
            if return_code == 0 and kind == "image":
                message = "Image model ready."
            elif return_code == 0 and kind == "runtime":
                message = "Pixal3D runtime installed."
            elif return_code == 0:
                message = "Download task finished. Check model status; DINOv3 may still require approval."
            else:
                message = "Setup failed. Review the log for the exact command and error."
            state.update(
                status="complete" if return_code == 0 else "failed",
                finished_at=_now(),
                message=message,
            )
            _save_setup_state({key: value for key, value in state.items() if key != "logs"})
    except Exception as error:
        with SETUP_LOCK:
            SETUP_PROCESS = None
            _save_setup_state({
                "status": "failed", "kind": kind, "finished_at": _now(),
                "message": f"Could not start setup: {error}",
            })


def _start_setup(kind: Literal["runtime", "download", "image"]) -> dict[str, Any]:
    with SETUP_LOCK:
        current = _setup_state()
        process = SETUP_PROCESS
        if current.get("status") == "running" and process and process.poll() is None:
            raise HTTPException(409, "A setup task is already running.")
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        SETUP_LOG.write_text(f"[{_now()}] Starting {kind} setup.\n")
        _save_setup_state({"status": "running", "kind": kind, "started_at": _now()})
    thread = threading.Thread(target=_setup_worker, args=(kind,), daemon=True)
    thread.start()
    return _setup_state()


@app.get("/api/setup/progress")
def setup_progress() -> dict[str, Any]:
    return _setup_state()


@app.post("/api/setup/runtime")
def install_runtime() -> dict[str, Any]:
    return _start_setup("runtime")


@app.post("/api/setup/image")
def install_image_model() -> dict[str, Any]:
    return _start_setup("image")


@app.post("/api/setup/download")
def download_models() -> dict[str, Any]:
    free = shutil.disk_usage(DATA_ROOT.parent).free
    if free < 27_000_000_000:
        raise HTTPException(507, "Model setup needs about 27 GB free for Pixal3D and DINOv3 weights.")
    return _start_setup("download")


WEB_ROOT = PROJECT_ROOT / "frontend" / "dist"
if WEB_ROOT.is_dir():
    app.mount("/", StaticFiles(directory=WEB_ROOT, html=True), name="studio")
