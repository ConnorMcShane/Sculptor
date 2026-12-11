"""Step 6 of plan 03: edit jobs and versions (backend). A fake run_edit script runs as a real
process: it scales the GLB, writes a log like the real runner, and records its source."""
import json
import os
import sys
import time
import uuid
from pathlib import Path

import pytest
import trimesh
from fastapi.testclient import TestClient

from backend import main
from backend import edits as edit_store

FAKE_RUN_EDIT = '''#!{python}
import json, os, sys, time
from pathlib import Path
import trimesh
argv = sys.argv[1:]

def arg(name):
    return argv[argv.index(name) + 1]

source, out, log = Path(arg("--source")), Path(arg("--out")), Path(arg("--log"))
instruction = Path(arg("--instruction-file")).read_text()
with Path(os.environ["FAKE_EDIT_CALLS"]).open("a") as handle:
    handle.write(json.dumps({{"source": str(source), "instruction": instruction}}) + "\\n")
time.sleep(float(os.environ.get("FAKE_EDIT_SLEEP", "0.2")))
sheets = Path(arg("--sheets"))
sheets.mkdir(parents=True, exist_ok=True)
(sheets / "before_sheet.png").write_bytes(b"\\x89PNG fake")
if "explain" in instruction:
    log.write_text(json.dumps({{"status": "no_change", "note": "That is not supported.", "rounds": [],
        "stop_reason": "no_tool_call", "self_check": [], "located": [], "texture": "none",
        "untextured_area_pct": 0.0, "size_mm_before": None, "size_mm_after": None, "vision": False,
        "seconds": 0.1, "peak_rss_gb": 0.1}}))
    raise SystemExit(0)
mesh = trimesh.load(str(source), force="mesh")
mesh.apply_scale(2.0)
mesh.export(str(out), file_type="glb")
log.write_text(json.dumps({{"status": "changed", "note": "Scaled it.", "rounds": [{{"reply": "", "calls": [
    {{"name": "scale_test", "arguments": {{"factor": 2}}, "ok": True, "summary": "x2"}}]}}],
    "stop_reason": "no_tool_call", "self_check": [], "located": [], "texture": "kept",
    "untextured_area_pct": 0.0, "size_mm_before": {{"x": 1}}, "size_mm_after": {{"x": 2}},
    "vision": False, "seconds": 0.1, "peak_rss_gb": 0.1}}))
'''


class Holder:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    runner = tmp_path / "fake_run_edit"
    runner.write_text(FAKE_RUN_EDIT.format(python=sys.executable))
    runner.chmod(0o755)
    calls = tmp_path / "edit_calls.jsonl"
    monkeypatch.setattr(main, "DATA_ROOT", data)
    monkeypatch.setattr(main, "JOBS_ROOT", jobs)
    monkeypatch.setattr(main, "REGISTRY_PATH", tmp_path / "jobs.json")
    monkeypatch.setattr(main, "LLM_PYTHON", runner)
    monkeypatch.setattr(main.psutil, "virtual_memory",
                        lambda: type("M", (), {"available": 10**11})())
    monkeypatch.setenv("FAKE_EDIT_CALLS", str(calls))
    monkeypatch.setenv("FAKE_EDIT_SLEEP", "0.2")
    manager = main.JobManager()
    monkeypatch.setattr(main, "manager", manager)
    yield Holder(manager=manager, calls=calls, client=TestClient(main.app))
    _wait_for(lambda: not manager.starting and not manager.processes
              and not any(job.get("status") == "running" for job in manager.jobs.values()), timeout=30)
    time.sleep(0.3)


def _wait_for(condition, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def _calls(env) -> list[dict]:
    if not env.calls.exists():
        return []
    return [json.loads(line) for line in env.calls.read_text().splitlines() if line.strip()]


def make_parent(env, kind="shape", status="completed", stl=False) -> str:
    job_id = str(uuid.uuid4())
    directory = main.JOBS_ROOT / job_id
    directory.mkdir(parents=True)
    box = trimesh.creation.box(extents=(0.02, 0.04, 0.03))
    box.export(str(directory / "model.glb"), file_type="glb")
    if stl:
        (directory / "model.stl").write_bytes(b"solid old")
    env.manager.jobs[job_id] = {
        "id": job_id, "kind": kind, "status": status, "stage": "Complete", "created_at": "2026-01-01T00:00:00Z",
        "started_at": None, "finished_at": None, "duration_seconds": None, "pid": None,
        "original_name": "angel", "image": None, "settings": {}, "error": None,
    }
    env.manager.save()
    return job_id


def make_edit(env, job_id, instruction="scale it") -> str:
    response = env.client.post(f"/api/jobs/{job_id}/edits", json={"instruction": instruction})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def wait_status(env, job_id, status, timeout=20.0):
    return _wait_for(lambda: env.manager.jobs[job_id]["status"] == status, timeout=timeout)


def test_two_instructions_make_v001_then_v002_and_v002_starts_from_v001(env):
    parent = make_parent(env)
    first = make_edit(env, parent, "scale it once")
    second = make_edit(env, parent, "scale it again")
    assert wait_status(env, second, "completed")
    assert env.manager.jobs[first]["status"] == "completed"
    listing = env.client.get(f"/api/jobs/{parent}/edits").json()
    assert [v["number"] for v in listing["versions"]] == [1, 2]
    assert listing["versions"][0]["tool_calls"][0]["name"] == "scale_test"
    calls = _calls(env)
    assert len(calls) == 2
    assert calls[1]["source"].endswith("v001.glb")
    assert calls[0]["source"].endswith("model.glb")


def test_each_version_serves_its_model_and_views(env):
    parent = make_parent(env)
    job = make_edit(env, parent)
    assert wait_status(env, job, "completed")
    model = env.client.get(f"/api/jobs/{parent}/edits/1/model")
    assert model.status_code == 200
    assert model.content[:4] == b"glTF"
    view = env.client.get(f"/api/jobs/{parent}/edits/1/views/before_sheet")
    assert view.status_code == 200 and view.headers["content-type"] == "image/png"
    assert env.client.get(f"/api/jobs/{parent}/edits/1/views/..%2Fsecret").status_code == 404


def test_accept_copies_v002_byte_for_byte_and_keeps_a_backup_and_drops_the_stl(env):
    parent = make_parent(env, stl=True)
    make_edit(env, parent, "scale a")
    job = make_edit(env, parent, "scale b")
    assert wait_status(env, job, "completed")
    directory = main.JOBS_ROOT / parent
    before = (directory / "model.glb").read_bytes()
    response = env.client.post(f"/api/jobs/{parent}/edits/2/accept")
    assert response.status_code == 200, response.text
    assert (directory / "model.glb").read_bytes() == (directory / "edits" / "v002.glb").read_bytes()
    assert (directory / "model_before_edit.glb").read_bytes() == before
    # The fake runner doubles the model per edit, and v002 starts from v001: four times as tall.
    sys.path.insert(0, str(Path(main.__file__).parent))
    from meshops import apply, load_glb
    height = lambda path: apply("describe", load_glb(path)).data["size_mm"]["y"]  # noqa: E731
    assert height(directory / "model.glb") == pytest.approx(4 * height(directory / "model_before_edit.glb"),
                                                            rel=1e-6)
    assert not (directory / "model.stl").exists()
    assert response.json()["has_model"] is True


def test_discarding_v001_keeps_v002_served(env):
    parent = make_parent(env)
    make_edit(env, parent, "scale a")
    job = make_edit(env, parent, "scale b")
    assert wait_status(env, job, "completed")
    assert env.client.delete(f"/api/jobs/{parent}/edits/1").status_code == 200
    assert env.client.get(f"/api/jobs/{parent}/edits/1/model").status_code == 404
    assert env.client.get(f"/api/jobs/{parent}/edits/2/model").status_code == 200
    assert [v["number"] for v in env.client.get(f"/api/jobs/{parent}/edits").json()["versions"]] == [2]


def test_an_edit_job_queues_behind_a_running_shape_job(env):
    parent = make_parent(env)
    running = "running-shape"
    env.manager.jobs[running] = {"id": running, "kind": "shape", "status": "running", "stage": "Loading",
                                 "created_at": "2026-01-01T00:00:00Z", "settings": {},
                                 "started_at": time.time()}
    env.manager.starting.add(running)
    job = make_edit(env, parent)
    time.sleep(0.5)
    assert env.manager.jobs[job]["status"] == "queued"
    assert _calls(env) == []
    env.manager.jobs[running]["status"] = "completed"
    env.manager.starting.discard(running)
    env.manager.dispatch()
    assert wait_status(env, job, "completed")


def test_cancel_stops_the_edit_and_writes_no_version(env, monkeypatch):
    monkeypatch.setenv("FAKE_EDIT_SLEEP", "5")
    parent = make_parent(env)
    job = make_edit(env, parent)
    assert _wait_for(lambda: env.manager.jobs[job]["status"] == "running")
    response = env.client.post(f"/api/jobs/{job}/cancel")
    assert response.status_code == 200, response.text
    assert wait_status(env, job, "cancelled")
    assert env.client.get(f"/api/jobs/{parent}/edits").json()["versions"] == []


def test_edit_on_a_running_or_failed_job_is_refused(env):
    running = make_parent(env, status="running")
    failed = make_parent(env, status="failed")
    assert env.client.post(f"/api/jobs/{running}/edits", json={"instruction": "x"}).status_code == 409
    assert env.client.post(f"/api/jobs/{failed}/edits", json={"instruction": "x"}).status_code == 409


def test_edit_on_an_image_job_is_refused(env):
    image = make_parent(env, kind="image")
    assert env.client.post(f"/api/jobs/{image}/edits", json={"instruction": "x"}).status_code == 409


def test_blank_instruction_and_bad_pick_are_refused(env):
    parent = make_parent(env)
    assert env.client.post(f"/api/jobs/{parent}/edits", json={"instruction": "   "}).status_code == 422
    assert env.client.post(f"/api/jobs/{parent}/edits", json={"instruction": "x" * 1001}).status_code == 422
    bad_pick = {"instruction": "x", "pick": {"centre": [0.5, 2.0, 0.5], "radius": 0.1}}
    assert env.client.post(f"/api/jobs/{parent}/edits", json=bad_pick).status_code == 422


def test_accept_and_sculpt_save_are_refused_while_an_edit_runs(env, monkeypatch):
    monkeypatch.setenv("FAKE_EDIT_SLEEP", "3")
    parent = make_parent(env)
    first = make_edit(env, parent, "scale a")
    assert wait_status(env, first, "completed")
    job = make_edit(env, parent, "scale b")
    assert _wait_for(lambda: env.manager.jobs[job]["status"] == "running")
    assert env.client.post(f"/api/jobs/{parent}/edits/1/accept").status_code == 409
    glb = (main.JOBS_ROOT / parent / "model.glb").read_bytes()
    saved = env.client.post(f"/api/jobs/{parent}/model", content=glb,
                            headers={"content-type": "model/gltf-binary"})
    assert saved.status_code == 409


def test_explained_refusal_is_recorded_as_a_no_change_version(env):
    parent = make_parent(env)
    job = make_edit(env, parent, "explain why you cannot paint it red")
    assert wait_status(env, job, "completed")
    version = env.client.get(f"/api/jobs/{parent}/edits").json()["versions"][0]
    assert version["status"] == "no_change"
    assert version["note"] == "That is not supported."
    assert env.client.get(f"/api/jobs/{parent}/edits/1/model").status_code == 404


def test_version_numbers_are_reserved_while_edits_are_pending(env, monkeypatch):
    monkeypatch.setenv("FAKE_EDIT_SLEEP", "2")
    parent = make_parent(env)
    a = make_edit(env, parent, "a")
    b = make_edit(env, parent, "b")
    numbers = sorted(job["settings"]["version"] for job in env.manager.jobs.values()
                     if job.get("kind") == "edit")
    assert numbers == [1, 2]
    assert wait_status(env, a, "completed") and wait_status(env, b, "completed")


def test_edit_store_source_skips_failed_versions(tmp_path):
    job_dir = tmp_path / "job"
    base = job_dir / "model.glb"
    base.parent.mkdir(parents=True)
    base.write_bytes(b"base")
    edit_store.write_version(job_dir, 1, {"number": 1, "status": "ready"}, None)
    (edit_store.version_glb(job_dir, 1)).write_bytes(b"v1")
    edit_store.write_version(job_dir, 2, {"number": 2, "status": "failed"}, None)
    assert edit_store.source_for(job_dir, 3, base) == edit_store.version_glb(job_dir, 1)
    assert edit_store.source_for(job_dir, 1, base) == base


# --- plan 04, Step D: runner time limit and shutdown cleanup ---------------------------------

def _pid_alive(pid) -> bool:
    if not isinstance(pid, int):
        return False
    try:
        os.killpg(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):  # EPERM: only an exited, unreaped leader
        return False


def test_an_edit_that_runs_too_long_is_stopped_and_fails(env, monkeypatch):
    monkeypatch.setattr(main, "EDIT_TIMEOUT_S", 1.0)
    monkeypatch.setenv("FAKE_EDIT_SLEEP", "30")
    parent = make_parent(env)
    job = make_edit(env, parent)
    assert _wait_for(lambda: isinstance(env.manager.jobs[job].get("pid"), int), timeout=10)
    pid = env.manager.jobs[job]["pid"]
    assert wait_status(env, job, "failed", timeout=15)
    assert "took too long" in env.manager.jobs[job]["error"]
    assert _wait_for(lambda: not _pid_alive(pid), timeout=10)
    versions = env.client.get(f"/api/jobs/{parent}/edits").json()["versions"]
    assert versions[0]["status"] == "failed" and "took too long" in versions[0]["error"]


def test_shutdown_stops_running_edit_runners(env, monkeypatch):
    monkeypatch.setenv("FAKE_EDIT_SLEEP", "30")
    parent = make_parent(env)
    job = make_edit(env, parent)
    assert _wait_for(lambda: isinstance(env.manager.jobs[job].get("pid"), int)
                     and env.manager.jobs[job]["status"] == "running", timeout=10)
    pid = env.manager.jobs[job]["pid"]
    assert _pid_alive(pid)
    env.manager.stop_edits()
    assert _wait_for(lambda: not _pid_alive(pid), timeout=10)
    assert env.manager.jobs[job]["status"] == "failed"
    assert "server stopped" in env.manager.jobs[job]["error"]
