import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile
from PIL import Image

from backend import main


def test_setup_reports_missing_model_requirements(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(main, "_hf_authenticated", lambda: False)
    monkeypatch.setattr(main, "_hf_cli", lambda: None)

    setup = main.inspect_setup(
        home=tmp_path,
        engine_root=tmp_path / "engine",
        inference_python=tmp_path / "python",
        disk_path=tmp_path,
    )

    assert setup["ready"] is False
    assert setup["models"]["pixal3d_available"] is False
    assert setup["models"]["dinov3_available"] is False
    assert setup["models"]["naf_available"] is False
    assert setup["system"]["memory_total_bytes"] >= setup["system"]["memory_available_bytes"]


@pytest.mark.anyio
async def test_validate_upload_accepts_supported_image(tmp_path: Path) -> None:
    path = tmp_path / "valid.png"
    Image.new("RGB", (256, 192), "white").save(path)

    with path.open("rb") as stream:
        upload = UploadFile(filename="subject.png", file=stream)
        content, metadata = await main.validate_upload(upload)

    assert len(content) > 0
    assert metadata["format"] == "PNG"
    assert metadata["width"] == 256
    assert metadata["height"] == 192


@pytest.mark.anyio
async def test_validate_upload_rejects_mismatched_extension(tmp_path: Path) -> None:
    path = tmp_path / "valid.png"
    Image.new("RGB", (256, 192), "white").save(path)

    with path.open("rb") as stream:
        upload = UploadFile(filename="subject.gif", file=stream)
        with pytest.raises(HTTPException) as error:
            await main.validate_upload(upload)

    assert error.value.status_code == 415


@pytest.mark.anyio
async def test_validate_upload_rejects_too_small_image(tmp_path: Path) -> None:
    path = tmp_path / "small.png"
    Image.new("RGB", (32, 32), "white").save(path)

    with path.open("rb") as stream:
        upload = UploadFile(filename="small.png", file=stream)
        with pytest.raises(HTTPException) as error:
            await main.validate_upload(upload)

    assert error.value.status_code == 400


def test_generation_command_uses_supported_flags_and_separate_arguments(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(main, "JOBS_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(main, "INFERENCE_PYTHON", tmp_path / "inference python")
    manager = object.__new__(main.JobManager)
    job = {
        "id": "job-id",
        "settings": main.GenerationSettings(resolution=512, texture_size=2048, quantize=4).model_dump(),
    }

    command = manager._command(job, tmp_path / "image with spaces.png")

    assert command[0] == str(tmp_path / "inference python")
    assert command[command.index("--image") + 1] == str(tmp_path / "image with spaces.png")
    assert command[command.index("--resolution") + 1] == "512"
    assert command[command.index("--texture-size") + 1] == "2048"
    assert command[command.index("--quantize") + 1] == "4"
    assert "--save-checkpoints" in command
    assert "--resolution 512" not in command


IMAGE_META = {"filename": "subject.png", "width": 512, "height": 512, "size_bytes": 20, "format": "PNG"}


def _queue_manager(tmp_path: Path, monkeypatch, popen, available=10**11):
    monkeypatch.setattr(main, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(main, "JOBS_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(main, "REGISTRY_PATH", tmp_path / "jobs.json")
    monkeypatch.setattr(main, "INFERENCE_PYTHON", Path("/py"))
    monkeypatch.setattr(main, "inspect_setup", lambda: {"ready": True})
    monkeypatch.setattr(main.subprocess, "Popen", popen)
    memory = SimpleNamespace(available=available, total=16_000_000_000)
    monkeypatch.setattr(main.psutil, "virtual_memory", lambda: memory)
    return main.JobManager(), memory


def _wait_for(condition, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_low_memory_waits_in_the_queue_instead_of_failing(tmp_path: Path, monkeypatch) -> None:
    # On a 16 GB Mac with little free memory, 1024 waits rather than being refused.
    popen = _RecordingPopen([0])
    manager, memory = _queue_manager(tmp_path, monkeypatch, popen, available=1_000_000_000)

    job = manager.create(b"img", IMAGE_META, main.GenerationSettings(resolution=1024))

    assert job["status"] == "queued"
    assert job["stage"] == main.MEMORY_WAIT_STAGE
    assert popen.calls == []
    memory.available = 10**11
    manager.dispatch()
    assert _wait_for(lambda: len(popen.calls) == 1)


def test_generations_queue_behind_the_running_one_and_start_in_order(tmp_path: Path, monkeypatch) -> None:
    gate = threading.Event()
    popen = _RecordingPopen([0, 0, 0], gate=gate)
    manager, _ = _queue_manager(tmp_path, monkeypatch, popen)

    first = manager.create(b"img", IMAGE_META, main.GenerationSettings())
    second = manager.create(b"img", IMAGE_META, main.GenerationSettings())
    third = manager.create(b"img", IMAGE_META, main.GenerationSettings())

    assert _wait_for(lambda: len(popen.calls) == 1)
    assert manager.jobs[first["id"]]["status"] == "running"
    assert [job["id"] for job in manager.queued()] == [second["id"], third["id"]]
    assert manager.public(manager.jobs[third["id"]])["queue_position"] == 2

    # Move the third ahead of the second; it runs next.
    order = manager.reorder([third["id"], "unknown-id"])
    assert [job["id"] for job in order] == [third["id"], second["id"]]
    assert [job["queue_position"] for job in order] == [1, 2]

    gate.set()
    assert _wait_for(lambda: len(popen.calls) == 3)
    started = [call[call.index("--image") + 1] for call in popen.calls]
    assert [Path(path).parent.name for path in started] == [first["id"], third["id"], second["id"]]
    assert _wait_for(lambda: not manager.active_job())


def test_queued_job_can_be_removed_but_not_cancelled(tmp_path: Path, monkeypatch) -> None:
    gate = threading.Event()
    popen = _RecordingPopen([0, 0], gate=gate)
    manager, _ = _queue_manager(tmp_path, monkeypatch, popen)
    monkeypatch.setattr(main, "manager", manager)
    manager.create(b"img", IMAGE_META, main.GenerationSettings())
    queued = manager.create(b"img", IMAGE_META, main.GenerationSettings())

    with pytest.raises(HTTPException) as error:
        manager.cancel(queued["id"])
    assert error.value.status_code == 409

    assert main.delete_job(queued["id"]) == {"deleted": True}
    assert queued["id"] not in manager.jobs
    assert not (tmp_path / "jobs" / queued["id"]).exists()
    gate.set()
    assert _wait_for(lambda: not manager.active_job())
    assert len(popen.calls) == 1


def test_restart_requeues_a_job_that_never_launched(tmp_path: Path, monkeypatch) -> None:
    import json as _json

    registry = tmp_path / "jobs.json"
    (tmp_path / "jobs" / "lost").mkdir(parents=True)
    registry.write_text(_json.dumps({"lost": {
        "id": "lost", "status": "running", "stage": "Queued", "pid": None, "created_at": "x",
    }}))
    monkeypatch.setattr(main, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(main, "JOBS_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(main, "REGISTRY_PATH", registry)

    manager = main.JobManager()

    assert manager.jobs["lost"]["status"] == "queued"
    assert [job["id"] for job in manager.queued()] == ["lost"]


def test_experimental_resolutions_pass_through_and_others_are_rejected(tmp_path: Path) -> None:
    for resolution in (1536, 2048):
        settings = main.GenerationSettings(resolution=resolution).model_dump()
        assert settings["resolution"] == resolution
    with pytest.raises(ValueError):
        main.GenerationSettings(resolution=4096)


def test_stl_export_reports_watertight_diagnostics(tmp_path: Path, monkeypatch) -> None:
    import trimesh

    job_dir = tmp_path / "job"
    job_dir.mkdir()
    trimesh.creation.icosphere(subdivisions=2).export(job_dir / "model.glb")
    monkeypatch.setattr(main, "_job_dir", lambda job_id: job_dir)

    result = main.convert_to_stl("00000000-0000-0000-0000-000000000001")

    diagnostics = result["diagnostics"]
    assert diagnostics["watertight"] is True
    assert diagnostics["non_manifold_edges"] == 0
    assert (job_dir / "model.stl").is_file()


def test_mesh_flags_follow_settings_and_fall_back_for_old_jobs() -> None:
    assert main._mesh_flags({"smoothing_passes": 4, "solid_grid": 768}) == [
        "--smoothing-passes", "4", "--solid-grid", "768",
    ]
    assert main._mesh_flags({"smoothing_passes": 0, "solid_grid": -1}) == [
        "--smoothing-passes", "0", "--solid-grid", "0",
    ]
    assert main._mesh_flags({"smoothing_passes": 10, "solid_grid": 0}) == ["--smoothing-passes", "10"]
    assert main._mesh_flags({"smoothing_passes": 6, "solid_grid": 1024}) == [
        "--smoothing-passes", "6", "--solid-grid", "1024",
    ]
    assert main._mesh_flags({}) == ["--smoothing-passes", "10"]


def test_sampler_flags_follow_settings_and_skip_missing_keys() -> None:
    settings = {
        "shape_steps": 20, "shape_guidance": 5.5,
        "texture_steps": 16, "texture_guidance": 1.5,
    }
    assert main._sampler_flags(settings) == [
        "--shape-steps", "20", "--shape-guidance", "5.5",
        "--texture-steps", "16", "--texture-guidance", "1.5",
    ]
    assert main._sampler_flags(settings, texture_only=True) == [
        "--texture-steps", "16", "--texture-guidance", "1.5",
    ]
    assert main._sampler_flags({}) == []


def test_sampler_settings_are_validated() -> None:
    import pydantic

    with pytest.raises(pydantic.ValidationError):
        main.GenerationSettings(shape_steps=3)
    with pytest.raises(pydantic.ValidationError):
        main.GenerationSettings(texture_guidance=11)
    defaults = main.GenerationSettings()
    assert (defaults.shape_steps, defaults.shape_guidance) == (12, 7.5)
    assert (defaults.texture_steps, defaults.texture_guidance) == (12, 1.0)


def test_job_files_are_served_with_no_cache(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    job_id = "00000000-0000-0000-0000-000000000002"
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    (job_dir / "model.glb").write_bytes(b"glTF")
    (job_dir / "original.png").write_bytes(b"png")
    monkeypatch.setattr(main, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(main, "_job_dir", lambda job_id: job_dir)
    main.manager.jobs[job_id] = {"original_name": "subject.png"}

    client = TestClient(main.app)
    for path in (f"/api/jobs/{job_id}/download", f"/api/jobs/{job_id}/original"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["cache-control"] == "no-cache", path
    main.manager.jobs.pop(job_id, None)


def test_engine_env_puts_engine_and_sculptor_ext_on_pythonpath(monkeypatch) -> None:
    monkeypatch.setenv("HFTOKEN", "token-from-env")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    env = main._engine_env()
    entries = env["PYTHONPATH"].split(os.pathsep)
    assert entries == [str(main.ENGINE_ROOT), str(main.ENGINE_EXT_ROOT)]
    assert env["HF_TOKEN"] == "token-from-env"


class _FakeProcess:
    pid = 4242

    def __init__(self, return_code: int) -> None:
        self._return_code = return_code

    def wait(self) -> int:
        return self._return_code


@pytest.mark.parametrize("return_code", [0, 1])
@pytest.mark.parametrize("path", ["generate", "resume"])
def test_engine_runner_records_outcome_for_generate_and_resume(
    tmp_path: Path, monkeypatch, path: str, return_code: int,
) -> None:
    import time

    job_id = f"00000000-0000-0000-0000-0000000000{'1' if path == 'generate' else '2'}{return_code}"
    job_dir = tmp_path / job_id
    job_dir.mkdir()
    if return_code == 0:
        (job_dir / "model.glb").write_bytes(b"glTF")
    monkeypatch.setattr(main, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(main, "REGISTRY_PATH", tmp_path / "jobs.json")
    monkeypatch.setattr(main.subprocess, "Popen", lambda *args, **kwargs: _FakeProcess(return_code))

    manager = main.JobManager()
    job = {
        "id": job_id, "status": "running", "stage": "Starting", "started_at": time.time(),
        "settings": {}, "error": None,
    }
    manager.jobs[job_id] = job
    if path == "generate":
        manager._command = lambda job, input_path: ["fake-engine"]
        manager._run(job_id, tmp_path / "input.png")
    else:
        manager._execute_resume(job, ["fake-engine"])

    assert job["finished_at"] is not None
    if return_code == 0:
        assert job["status"] == "completed"
        assert job["stage"] == "Complete"
        assert job["error"] is None
    else:
        assert job["status"] == "failed"
        assert job["stage"] == "Failed"
        assert job["error"]
    assert job_id not in manager.processes
    manager.jobs.pop(job_id, None)


def test_inspect_setup_reports_moge_weights(tmp_path: Path) -> None:
    missing_python = tmp_path / "no-python"
    result = main.inspect_setup(home=tmp_path, engine_root=tmp_path, inference_python=missing_python,
                                disk_path=tmp_path)
    assert result["models"]["moge_available"] is False

    snapshot = tmp_path / ".cache" / "huggingface" / "hub" / "models--Ruicheng--moge-2-vitl" / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (snapshot / "model.pt").write_bytes(b"weights")
    result = main.inspect_setup(home=tmp_path, engine_root=tmp_path, inference_python=missing_python,
                                disk_path=tmp_path)
    assert result["models"]["moge_available"] is True


# --- Region refinement (Plan 2, Step 7) ---

DETAIL_JOB = "00000000-0000-0000-0000-0000000000d1"


class _RecordingPopen:
    """Fake engine process: records argv, returns codes in order, can block until released."""

    def __init__(self, codes, gate=None):
        self.calls: list[list[str]] = []
        self.codes = list(codes)
        self.gate = gate

    def __call__(self, command, **kwargs):
        self.calls.append(list(command))
        code = self.codes.pop(0) if self.codes else 0
        gate = self.gate
        return SimpleNamespace(pid=5000 + len(self.calls), wait=lambda: (gate.wait(5) if gate else None, code)[1])


class _InlineThread:
    def __init__(self, target, args=(), daemon=None):
        self.target, self.args = target, args

    def start(self):
        self.target(*self.args)


def _detail_manager(tmp_path: Path, monkeypatch, popen, *, status="completed", inline=True):
    import json as _json

    monkeypatch.setattr(main, "JOBS_ROOT", tmp_path)
    monkeypatch.setattr(main, "REGISTRY_PATH", tmp_path / "jobs.json")
    monkeypatch.setattr(main, "INFERENCE_PYTHON", Path("/py"))
    monkeypatch.setattr(main.subprocess, "Popen", popen)
    monkeypatch.setattr(main.psutil, "virtual_memory", lambda: SimpleNamespace(available=10**11, total=10**11))
    if inline:
        monkeypatch.setattr(main.threading, "Thread", _InlineThread)
    job_dir = tmp_path / DETAIL_JOB
    (job_dir / "checkpoints").mkdir(parents=True)
    (job_dir / "checkpoints" / "shape_latent.npz").write_bytes(b"latent")
    (job_dir / "checkpoints" / "camera.json").write_text(_json.dumps({"camera_angle_x": 0.5}))
    (job_dir / "original.jpg").write_bytes(b"jpg")
    (job_dir / "model.glb").write_bytes(b"glTF-original")
    manager = main.JobManager()
    manager.jobs[DETAIL_JOB] = {
        "id": DETAIL_JOB, "status": status, "stage": "Complete", "started_at": 0, "error": None,
        "image": {"width": 1000, "height": 800},
        "settings": main.GenerationSettings(solid_grid=768, shape_steps=14).model_dump(),
    }
    return manager, job_dir


def test_refine_runs_three_commands_in_order(tmp_path: Path, monkeypatch) -> None:
    popen = _RecordingPopen([0, 0, 0])
    manager, job_dir = _detail_manager(tmp_path, monkeypatch, popen)

    manager.refine(DETAIL_JOB, main.DetailRequest(box=(100, 120, 300, 340)))

    prepare, refine, merge = popen.calls
    detail_dir = str(job_dir / "detail")
    assert prepare == ["/py", "-m", "sculptor_ext.detail_input", "--job-dir", str(job_dir),
                       "--box", "100", "120", "300", "340", "--out", detail_dir]
    assert refine[1] == "generate_pixal3d.py"
    assert refine[refine.index("--image") + 1] == f"{detail_dir}/detail_input.png"
    assert "--no-rembg" in refine
    assert refine[refine.index("--resolution") + 1] == "512"
    assert refine[refine.index("--fov") + 1] == "0.5"
    assert refine[refine.index("--shape-steps") + 1] == "14"
    assert refine[refine.index("--raw-mesh-out") + 1] == f"{detail_dir}/raw_mesh.npz"
    assert refine[refine.index("--save-checkpoints") + 1] == f"{detail_dir}/ckpt"
    assert merge[1] == "resume_pixal3d.py"
    assert merge[merge.index("--image") + 1] == str(job_dir / "original.jpg")
    assert merge[merge.index("--detail") + 1] == detail_dir
    assert "--reuse-texture" in merge
    assert merge[merge.index("--solid-grid") + 1] == "768"
    job = manager.jobs[DETAIL_JOB]
    assert (job["status"], job["error"], job["phase"]) == ("completed", None, None)
    assert job["detail"] == {"box": (100, 120, 300, 340), "resolution": 512}


def test_refine_forces_a_solid_grid_when_the_job_turned_it_off(tmp_path: Path, monkeypatch) -> None:
    popen = _RecordingPopen([0, 0, 0])
    manager, _ = _detail_manager(tmp_path, monkeypatch, popen)
    manager.jobs[DETAIL_JOB]["settings"]["solid_grid"] = -1
    manager.refine(DETAIL_JOB, main.DetailRequest(box=(100, 120, 300, 340), resolution=1024))
    merge = popen.calls[2]
    assert merge[merge.index("--solid-grid") + 1] == "768"
    assert popen.calls[1][popen.calls[1].index("--resolution") + 1] == "1024"


def test_refine_failure_stops_and_keeps_the_model(tmp_path: Path, monkeypatch) -> None:
    popen = _RecordingPopen([0, 1, 0])
    manager, job_dir = _detail_manager(tmp_path, monkeypatch, popen)

    manager.refine(DETAIL_JOB, main.DetailRequest(box=(100, 120, 300, 340)))

    assert len(popen.calls) == 2
    job = manager.jobs[DETAIL_JOB]
    assert job["status"] == "completed"
    assert "previous model is unchanged" in job["error"]
    assert (job_dir / "model.glb").read_bytes() == b"glTF-original"


@pytest.mark.parametrize("box, code", [
    ((900, 700, 1100, 900), 422),   # outside the image
    ((100, 100, 120, 300), 422),    # narrower than 32 px
    ((0, 0, 1000, 700), 422),       # 87.5% of the image
])
def test_refine_rejects_bad_boxes(tmp_path: Path, monkeypatch, box, code) -> None:
    popen = _RecordingPopen([])
    manager, _ = _detail_manager(tmp_path, monkeypatch, popen)
    with pytest.raises(HTTPException) as error:
        manager.refine(DETAIL_JOB, main.DetailRequest(box=box))
    assert error.value.status_code == code
    assert popen.calls == []


def test_refine_rejects_running_job_and_busy_engine(tmp_path: Path, monkeypatch) -> None:
    popen = _RecordingPopen([])
    manager, _ = _detail_manager(tmp_path, monkeypatch, popen, status="running")
    with pytest.raises(HTTPException) as error:
        manager.refine(DETAIL_JOB, main.DetailRequest(box=(100, 120, 300, 340)))
    assert error.value.status_code == 409

    manager.jobs[DETAIL_JOB]["status"] = "completed"
    monkeypatch.setattr(manager, "active_job", lambda: {"id": "other"})
    with pytest.raises(HTTPException) as error:
        manager.refine(DETAIL_JOB, main.DetailRequest(box=(100, 120, 300, 340)))
    assert error.value.status_code == 409


def test_refine_can_be_cancelled(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time

    gate = threading.Event()
    popen = _RecordingPopen([0, 0, 0], gate=gate)
    manager, job_dir = _detail_manager(tmp_path, monkeypatch, popen, inline=False)
    killed = []
    monkeypatch.setattr(main.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    monkeypatch.setattr(main, "_process_matches", lambda job: True)

    manager.refine(DETAIL_JOB, main.DetailRequest(box=(100, 120, 300, 340)))
    for _ in range(100):
        if popen.calls:
            break
        time.sleep(0.01)
    manager.cancel(DETAIL_JOB)
    gate.set()
    for _ in range(200):
        if manager.jobs[DETAIL_JOB]["status"] != "cancelled":
            break
        time.sleep(0.01)

    assert killed == [(5001, main.signal.SIGTERM)]
    assert len(popen.calls) == 1
    job = manager.jobs[DETAIL_JOB]
    assert job["status"] == "completed"
    assert "cancelled" in job["error"]
    assert (job_dir / "model.glb").read_bytes() == b"glTF-original"


def test_model_version_changes_when_the_model_is_rewritten(tmp_path: Path, monkeypatch) -> None:
    manager, job_dir = _detail_manager(tmp_path, monkeypatch, _RecordingPopen([]))
    before = manager.public(manager.jobs[DETAIL_JOB])["model_version"]
    stat = (job_dir / "model.glb").stat()
    os.utime(job_dir / "model.glb", ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    after = manager.public(manager.jobs[DETAIL_JOB])["model_version"]
    assert before is not None and after != before


def test_stage_names_the_refinement_phase(tmp_path: Path, monkeypatch) -> None:
    manager, job_dir = _detail_manager(tmp_path, monkeypatch, _RecordingPopen([]))
    job = manager.jobs[DETAIL_JOB]
    job.update(status="running", phase="Refining region")
    (job_dir / "generation.log").write_text(
        "=== Stage 6: Texture Bake ===\nSaved: model.glb\n"
        f"{main.PHASE_MARKER}Refining region (now) ===\n=== Stage 2a: shape ===\n"
    )
    assert manager.public(job)["stage"] == "Refining region: Generating low-resolution shape"
    (job_dir / "generation.log").write_text(f"Saved: x\n{main.PHASE_MARKER}Refining region (now) ===\n")
    assert manager.public(job)["stage"] == "Refining region"
    (job_dir / "generation.log").write_text("Saved: x\n")
    assert manager.public(job)["stage"] == "Refining region"


def _glb(payload: bytes = b"") -> bytes:
    body = b"JSON" + payload
    total = 12 + len(body)
    return b"glTF" + (2).to_bytes(4, "little") + total.to_bytes(4, "little") + body


def test_save_model_replaces_glb_and_keeps_a_backup(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    manager, job_dir = _detail_manager(tmp_path, monkeypatch, _RecordingPopen([]))
    monkeypatch.setattr(main, "manager", manager)
    monkeypatch.setattr(main, "_job_dir", lambda job_id: job_dir)
    (job_dir / "model.stl").write_bytes(b"old stl")
    client = TestClient(main.app)

    first = _glb(b"first")
    response = client.post(f"/api/jobs/{DETAIL_JOB}/model", content=first,
                           headers={"Content-Type": "model/gltf-binary"})
    assert response.status_code == 200, response.text
    assert (job_dir / "model.glb").read_bytes() == first
    assert (job_dir / "model_before_sculpt.glb").read_bytes() == b"glTF-original"
    assert not (job_dir / "model.stl").exists()

    # A second save keeps the first backup (the pre-sculpt model).
    client.post(f"/api/jobs/{DETAIL_JOB}/model", content=_glb(b"second"))
    assert (job_dir / "model_before_sculpt.glb").read_bytes() == b"glTF-original"
    assert (job_dir / "model.glb").read_bytes() == _glb(b"second")


@pytest.mark.parametrize("body", [b"not a glb", b"glTF" + b"\x01\x00\x00\x00" + b"\x0c\x00\x00\x00",
                                  _glb(b"x")[:-1]])
def test_save_model_rejects_invalid_glb(tmp_path: Path, monkeypatch, body: bytes) -> None:
    from fastapi.testclient import TestClient

    manager, job_dir = _detail_manager(tmp_path, monkeypatch, _RecordingPopen([]))
    monkeypatch.setattr(main, "manager", manager)
    monkeypatch.setattr(main, "_job_dir", lambda job_id: job_dir)
    response = TestClient(main.app).post(f"/api/jobs/{DETAIL_JOB}/model", content=body)
    assert response.status_code == 422
    assert (job_dir / "model.glb").read_bytes() == b"glTF-original"


def test_save_model_refuses_while_running(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    manager, job_dir = _detail_manager(tmp_path, monkeypatch, _RecordingPopen([]), status="running")
    monkeypatch.setattr(main, "manager", manager)
    monkeypatch.setattr(main, "_job_dir", lambda job_id: job_dir)
    response = TestClient(main.app).post(f"/api/jobs/{DETAIL_JOB}/model", content=_glb())
    assert response.status_code == 409
