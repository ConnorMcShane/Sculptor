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


def test_1024_resolution_is_not_gated_by_total_memory(monkeypatch, tmp_path: Path) -> None:
    # On a 16 GB Mac 1024 must reach the free-memory check, not a total-memory block.
    manager = object.__new__(main.JobManager)
    monkeypatch.setattr(manager, "active_job", lambda: None)
    monkeypatch.setattr(main, "inspect_setup", lambda: {"ready": True})
    monkeypatch.setattr(main.psutil, "virtual_memory", lambda: SimpleNamespace(
        total=16_000_000_000, available=1_000_000_000,
    ))

    with pytest.raises(HTTPException) as error:
        manager.create(
            b"validated-image",
            {"filename": "subject.png", "width": 512, "height": 512, "size_bytes": 20, "format": "PNG"},
            main.GenerationSettings(resolution=1024),
        )

    assert error.value.status_code == 503
    assert "5 GB" in error.value.detail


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
