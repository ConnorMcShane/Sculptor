"""Step 2 of plan 03: image jobs (backend). A fake mflux runs as a real process,
so cancel really signals a process group."""
import io
import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import main

FAKE_MFLUX = '''#!{python}
import json, os, sys, time
from pathlib import Path
from PIL import Image
argv = sys.argv[1:]
log = Path(os.environ["FAKE_MFLUX_CALLS"])
with log.open("a") as handle:
    handle.write(json.dumps({{"name": Path(sys.argv[0]).name, "argv": argv}}) + "\\n")
fail_when = os.environ.get("FAKE_MFLUX_FAIL_WHEN")
if fail_when and fail_when in " ".join(argv):
    sys.exit(3)
time.sleep(float(os.environ.get("FAKE_MFLUX_SLEEP", "0.2")))
output = Path(argv[argv.index("--output") + 1])
output.parent.mkdir(parents=True, exist_ok=True)
Image.new("RGB", (32, 32), (200, 60, 60)).save(output)
'''


def _png_bytes(colour=(10, 120, 200), size=(256, 256)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def env(tmp_path: Path, monkeypatch):
    data = tmp_path / "data"
    jobs = tmp_path / "jobs"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.jsonl"
    for name in ("mflux-generate-flux2", "mflux-generate-flux2-edit"):
        script = bin_dir / name
        script.write_text(FAKE_MFLUX.format(python=sys.executable))
        script.chmod(0o755)
    model = data / "models" / "flux2-klein-4b-q4"
    model.mkdir(parents=True)
    (model / "mflux_model.json").write_text("{}")
    monkeypatch.setattr(main, "DATA_ROOT", data)
    monkeypatch.setattr(main, "JOBS_ROOT", jobs)
    monkeypatch.setattr(main, "REGISTRY_PATH", tmp_path / "jobs.json")
    monkeypatch.setattr(main, "inspect_setup", lambda: {"ready": True})
    monkeypatch.setenv("SCULPTOR_MFLUX_BIN", str(bin_dir))
    monkeypatch.setenv("FAKE_MFLUX_CALLS", str(calls))
    monkeypatch.setenv("FAKE_MFLUX_SLEEP", "0.2")
    monkeypatch.setattr(main.psutil, "virtual_memory",
                        lambda: type("M", (), {"available": 10**11})())
    manager = main.JobManager()
    monkeypatch.setattr(main, "manager", manager)
    yield SimpleNamespaceLike(manager=manager, calls=calls, client=TestClient(main.app))
    # Let background job threads finish before the paths are restored, so nothing
    # they write can land in the real data folder.
    _wait_for(lambda: not manager.starting and not manager.processes
              and not any(job.get("status") == "running" for job in manager.jobs.values()), timeout=30)
    time.sleep(0.3)


class SimpleNamespaceLike:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def _calls(env) -> list[dict]:
    if not env.calls.exists():
        return []
    return [json.loads(line) for line in env.calls.read_text().splitlines() if line.strip()]


def _wait_for(condition, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def _fake_face_crop(found: bool = True):
    def crop(source, destination):
        if found:
            Image.new("RGB", (768, 768), (90, 70, 60)).save(destination)
        return found
    return crop


def _add_face_model(data_root: Path) -> None:
    model = data_root / "models" / "flux2-klein-9b-q4"
    model.mkdir(parents=True, exist_ok=True)
    (model / "mflux_model.json").write_text("{}")


def _post_image(client, **data):
    files = data.pop("files", [])
    return client.post("/api/images", data=data, files=files)


def test_prompt_only_job_makes_count_candidates_with_the_text_command(env) -> None:
    response = _post_image(env.client, prompt="a garden gnome", count=2, seed=40)
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    assert response.json()["kind"] == "image"
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    for number in (1, 2):
        assert (main.JOBS_ROOT / job_id / "candidates" / f"c{number}.png").is_file()
    calls = _calls(env)
    assert len(calls) == 2
    assert all(call["name"] == "mflux-generate-flux2" for call in calls)
    assert all(str(main._image_model_dir()) in call["argv"] for call in calls)
    assert all("--image-paths" not in call["argv"] for call in calls)


def test_every_image_prompt_keeps_faces_and_asks_for_a_plain_background(env) -> None:
    job_id = _post_image(env.client, prompt="a gnome in a garden", count=2, seed=5).json()["id"]
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    for call in _calls(env):
        prompt = call["argv"][call["argv"].index("--prompt") + 1]
        assert prompt.startswith("a gnome in a garden. ")
        assert main.IMAGE_STANDING_PROMPT in prompt
        assert "same face" in prompt and "plain, blank, solid white background" in prompt


def test_seeds_are_consecutive_from_the_chosen_seed(env) -> None:
    job_id = _post_image(env.client, prompt="seeds", count=3, seed=100).json()["id"]
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    seeds = [call["argv"][call["argv"].index("--seed") + 1] for call in _calls(env)]
    assert seeds == ["100", "101", "102"]


def test_job_with_references_uses_the_edit_command_with_every_reference(env) -> None:
    files = [("refs", ("a.png", _png_bytes((255, 0, 0)), "image/png")),
             ("refs", ("b.png", _png_bytes((0, 255, 0)), "image/png"))]
    response = _post_image(env.client, prompt="holding a lantern", count=1, seed=7, files=files)
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    call = _calls(env)[0]
    assert call["name"] == "mflux-generate-flux2-edit"
    paths = call["argv"][call["argv"].index("--image-paths") + 1:]
    paths = [p for p in paths if not p.startswith("--")]
    assert len(paths) == 2
    assert all(Path(p).is_file() for p in paths)


def test_image_job_waits_behind_a_running_shape_job(env) -> None:
    shape_id = "running-shape"
    env.manager.jobs[shape_id] = {"id": shape_id, "kind": "shape", "status": "running",
                                  "stage": "Loading", "created_at": "2026-01-01T00:00:00Z",
                                  "settings": {}, "started_at": time.time()}
    env.manager.starting.add(shape_id)
    job_id = _post_image(env.client, prompt="waits", count=1, seed=1).json()["id"]
    time.sleep(0.5)
    assert env.manager.jobs[job_id]["status"] == "queued"
    assert _calls(env) == []
    env.manager.starting.discard(shape_id)
    env.manager.jobs[shape_id]["status"] = "completed"
    env.manager.dispatch()
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")


def test_cancel_kills_the_fake_process_and_the_next_job_starts(env, monkeypatch) -> None:
    monkeypatch.setenv("FAKE_MFLUX_SLEEP", "30")
    first = _post_image(env.client, prompt="slow", count=1, seed=1).json()["id"]
    assert _wait_for(lambda: env.manager.jobs[first].get("pid") is not None)
    pid = env.manager.jobs[first]["pid"]
    monkeypatch.setenv("FAKE_MFLUX_SLEEP", "0.2")
    second = _post_image(env.client, prompt="next", count=1, seed=2).json()["id"]
    assert env.manager.jobs[second]["status"] == "queued"
    env.manager.cancel(first)
    assert _wait_for(lambda: env.manager.jobs[first]["status"] == "cancelled")
    assert _wait_for(lambda: env.manager.jobs[second]["status"] == "completed")
    import psutil
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


@pytest.mark.parametrize("data, expected", [
    ({"prompt": "   ", "count": 2}, 422),
    ({"prompt": "x" * 2001, "count": 2}, 422),
    ({"prompt": "ok", "count": 5}, 422),
    ({"prompt": "ok", "count": 0}, 422),
    ({"prompt": "ok", "size": 2048}, 422),
    ({"prompt": "ok", "aspect": "16:9"}, 422),
])
def test_invalid_fields_are_refused(env, data, expected) -> None:
    response = _post_image(env.client, **data)
    assert response.status_code == expected


def test_four_references_are_refused(env) -> None:
    files = [("refs", (f"r{i}.png", _png_bytes(), "image/png")) for i in range(4)]
    response = _post_image(env.client, prompt="too many", count=1, files=files)
    assert response.status_code == 422


def test_candidate_endpoint_serves_png_and_use_makes_a_shape_job(env, monkeypatch) -> None:
    job_id = _post_image(env.client, prompt="use me", count=1, seed=3).json()["id"]
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    served = env.client.get(f"/api/jobs/{job_id}/candidates/1")
    assert served.status_code == 200 and served.headers["content-type"] == "image/png"
    candidate_bytes = (main.JOBS_ROOT / job_id / "candidates" / "c1.png").read_bytes()
    assert served.content == candidate_bytes
    assert env.client.get(f"/api/jobs/{job_id}/candidates/2").status_code == 404
    # The Pixal3D queue is not under test here; stop it from starting a real engine job.
    monkeypatch.setattr(main.JobManager, "dispatch", lambda self: None)
    created = env.client.post(f"/api/jobs/{job_id}/candidates/1/use")
    assert created.status_code == 200, created.text
    new_job = created.json()
    assert new_job["kind"] == "shape"
    assert (main.JOBS_ROOT / new_job["id"] / "original.png").read_bytes() == candidate_bytes


def test_reference_endpoint_serves_the_references_an_image_job_used(env) -> None:
    files = [("refs", ("a.png", _png_bytes((255, 0, 0)), "image/png"))]
    job_id = _post_image(env.client, prompt="with a reference", count=1, seed=3, files=files).json()["id"]
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    served = env.client.get(f"/api/jobs/{job_id}/refs/1")
    assert served.status_code == 200
    assert served.content == (main.JOBS_ROOT / job_id / "refs" / "ref1.png").read_bytes()
    assert env.client.get(f"/api/jobs/{job_id}/refs/2").status_code == 404


def test_status_reports_the_image_setup(env) -> None:
    status = env.client.get("/api/status").json()
    assert status["image"]["ready"] is True
    assert status["image"]["runtime_installed"] is True
    assert status["image"]["model_saved"] is True


def test_image_sizes_and_aspects_round_to_multiples_of_16() -> None:
    assert main.image_dimensions(1024, "1:1") == (1024, 1024)
    assert main.image_dimensions(1024, "3:4") == (768, 1024)
    assert main.image_dimensions(512, "2:3") == (336, 512)  # 341 rounds to 21 x 16
    for size in main.IMAGE_SIZES:
        for aspect in main.IMAGE_ASPECTS:
            width, height = main.image_dimensions(size, aspect)
            assert width % 16 == 0 and height % 16 == 0


def test_image_setup_action_points_at_an_existing_script() -> None:
    script = main.PROJECT_ROOT / "scripts" / main.SETUP_SCRIPTS["image"]
    assert script.is_file()
    assert script.name == "setup_image_model.sh"


def _reference_files():
    return [("refs", ("a.png", _png_bytes((255, 0, 0)), "image/png"))]


def test_keep_face_needs_a_reference_photo(env) -> None:
    response = _post_image(env.client, prompt="keep my face", count=1, keep_face=True)
    assert response.status_code == 422


def test_keep_face_needs_the_9b_model_saved(env) -> None:
    response = _post_image(env.client, prompt="keep my face", count=1, keep_face=True,
                           files=_reference_files())
    assert response.status_code == 409
    assert "9B" in response.text


def test_keep_face_runs_two_9b_passes_and_keeps_the_second(env, monkeypatch) -> None:
    _add_face_model(main.DATA_ROOT)
    monkeypatch.setattr(main, "crop_largest_face", _fake_face_crop(found=True))
    response = _post_image(env.client, prompt="a painted portrait", count=1, seed=9, keep_face=True,
                           files=_reference_files())
    assert response.status_code == 200, response.text
    job_id = response.json()["id"]
    assert response.json()["settings"]["keep_face"] is True
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    calls = _calls(env)
    assert len(calls) == 2
    face_model = str(main._image_face_model_dir())
    assert all(face_model in call["argv"] for call in calls)
    first, second = calls
    assert first["argv"][first["argv"].index("--seed") + 1] == "9"
    assert second["argv"][second["argv"].index("--seed") + 1] == "9"
    first_paths = first["argv"][first["argv"].index("--image-paths") + 1:]
    assert len(first_paths) == 2 and first_paths[1].endswith("face.png")
    second_prompt = second["argv"][second["argv"].index("--prompt") + 1]
    assert second_prompt == main.PRESERVE_FACE_PROMPT
    assert (main.JOBS_ROOT / job_id / "candidates" / "c1_styled.png").is_file()
    assert (main.JOBS_ROOT / job_id / "candidates" / "c1.png").is_file()
    assert env.manager.jobs[job_id]["note"] is None


def test_keep_face_without_a_face_makes_one_pass_and_says_so(env, monkeypatch) -> None:
    _add_face_model(main.DATA_ROOT)
    monkeypatch.setattr(main, "crop_largest_face", _fake_face_crop(found=False))
    job_id = _post_image(env.client, prompt="no face here", count=1, seed=4, keep_face=True,
                         files=_reference_files()).json()["id"]
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    assert len(_calls(env)) == 1
    assert "No face was found" in env.manager.jobs[job_id]["note"]


def test_keep_face_keeps_the_first_pass_when_the_second_fails(env, monkeypatch) -> None:
    _add_face_model(main.DATA_ROOT)
    monkeypatch.setattr(main, "crop_largest_face", _fake_face_crop(found=True))
    monkeypatch.setenv("FAKE_MFLUX_FAIL_WHEN", "same face as image 2")
    job_id = _post_image(env.client, prompt="fallback", count=1, seed=6, keep_face=True,
                         files=_reference_files()).json()["id"]
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    candidate = main.JOBS_ROOT / job_id / "candidates" / "c1.png"
    styled = main.JOBS_ROOT / job_id / "candidates" / "c1_styled.png"
    assert candidate.read_bytes() == styled.read_bytes()
    assert "Pass 2 failed" in env.manager.jobs[job_id]["note"]


def test_keep_face_off_keeps_the_single_pass_command(env, monkeypatch) -> None:
    _add_face_model(main.DATA_ROOT)
    monkeypatch.setattr(main, "crop_largest_face", _fake_face_crop(found=True))
    job_id = _post_image(env.client, prompt="plain", count=1, seed=8,
                         files=_reference_files()).json()["id"]
    assert _wait_for(lambda: env.manager.jobs[job_id]["status"] == "completed")
    calls = _calls(env)
    assert len(calls) == 1
    assert str(main._image_model_dir()) in calls[0]["argv"]
