"""Step 1 of plan 03: jobs carry a kind; old registries load as 'shape'; unknown kinds fail cleanly."""
import json
from pathlib import Path

from backend import main

ORIGINAL_DISPATCH = main.JobManager.dispatch


def _manager(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(main, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(main, "JOBS_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(main, "REGISTRY_PATH", tmp_path / "jobs.json")
    main.JOBS_ROOT.mkdir(parents=True, exist_ok=True)
    # Nothing is started by these tests; the queue loop stays out of the way.
    monkeypatch.setattr(main.JobManager, "dispatch", lambda self: None)
    return main.JobManager()


def test_registry_entry_without_kind_loads_as_shape(tmp_path: Path, monkeypatch) -> None:
    registry = tmp_path / "jobs.json"
    registry.write_text(json.dumps({
        "old-job": {"id": "old-job", "status": "completed", "stage": "Complete", "settings": {}},
    }))
    monkeypatch.setattr(main, "REGISTRY_PATH", registry)
    monkeypatch.setattr(main, "JOBS_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(main.JobManager, "dispatch", lambda self: None)
    manager = main.JobManager()
    assert manager.jobs["old-job"]["kind"] == "shape"


def test_public_view_reports_the_kind(tmp_path: Path, monkeypatch) -> None:
    manager = _manager(tmp_path, monkeypatch)
    job_dir = main.JOBS_ROOT / "j1"
    job_dir.mkdir(parents=True)
    job = {"id": "j1", "status": "completed", "stage": "Complete", "settings": {}, "kind": "shape",
           "created_at": "2026-01-01T00:00:00Z", "image": {}}
    manager.jobs["j1"] = job
    assert manager.public(job)["kind"] == "shape"


def test_unknown_kind_fails_without_crashing_the_queue(tmp_path: Path, monkeypatch) -> None:
    manager = _manager(tmp_path, monkeypatch)
    job_dir = main.JOBS_ROOT / "weird"
    job_dir.mkdir(parents=True)
    (job_dir / "original.png").write_bytes(b"x")
    manager.jobs["weird"] = {"id": "weird", "kind": "teleport", "status": "queued", "stage": "Queued",
                             "queue_rank": 0, "created_at": "2026-01-01T00:00:00Z", "settings": {}}
    manager.jobs["next"] = {"id": "next", "kind": "shape", "status": "queued", "stage": "Queued",
                            "queue_rank": 1, "created_at": "2026-01-01T00:00:00Z", "settings": {}}
    started = []
    manager.runners["shape"] = lambda job_id, path: started.append(job_id)
    (main.JOBS_ROOT / "next").mkdir()
    (main.JOBS_ROOT / "next" / "original.png").write_bytes(b"x")
    monkeypatch.setattr(main.psutil, "virtual_memory", lambda: type("M", (), {"available": 10**11})())
    ORIGINAL_DISPATCH(manager)
    assert manager.jobs["weird"]["status"] == "failed"
    assert "Unknown job kind: teleport" in manager.jobs["weird"]["error"]
    import time
    deadline = time.time() + 5
    while not started and time.time() < deadline:
        time.sleep(0.01)
    assert started == ["next"]
