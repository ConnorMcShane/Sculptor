"""Tests for the edit runner with a scripted fake LLM (no model load).
See docs/plans/03-local-image-and-llm-edit.md, Step 5.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

BACKEND = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND))

from agent.run_edit import parse_tool_calls, run_edit  # noqa: E402
from meshops import load_glb, save_glb  # noqa: E402


class ScriptedGenerator:
    """Returns the scripted replies in order and records every call it receives."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def generate(self, messages, tools=None, images=()):
        self.calls.append({"messages": [dict(m) for m in messages], "images": list(images)})
        if not self.replies:
            raise AssertionError("the scripted replies ran out")
        return self.replies.pop(0)


def call(name, **arguments) -> str:
    return f'<tool_call>{json.dumps({"name": name, "arguments": arguments})}</tool_call>'


@pytest.fixture()
def box_glb(tmp_path):
    box = trimesh.creation.box(extents=(0.04, 0.06, 0.05))
    box.apply_translation([0, 0.03, 0])
    path = tmp_path / "box.glb"
    save_glb(box, path)
    return path


def edit(tmp_path, source, generator, instruction="make it 50 mm tall", vision=False, pick=None):
    out = tmp_path / "out.glb"
    log = tmp_path / "log.json"
    result = run_edit(source=source, instruction=instruction, pick=pick, out=out, log=log,
                      generator=generator, vision=vision, sheets=tmp_path / "sheets")
    return result, out, log


def test_scripted_set_size_writes_80mm_glb_and_logs_the_call(tmp_path, box_glb):
    gen = ScriptedGenerator([call("set_size_mm", axis="y", size_mm=80), "Made it 80 mm tall."])
    result, out, log = edit(tmp_path, box_glb, gen, instruction="make it 80 mm tall")
    assert result["status"] == "changed"
    assert out.exists()
    assert load_glb(out).extents[1] * 1000 == pytest.approx(80, abs=0.01)
    logged = json.loads(log.read_text())
    names = [c["name"] for r in logged["rounds"] for c in r["calls"]]
    assert names == ["set_size_mm"]
    assert logged["note"] == "Made it 80 mm tall."


def test_malformed_json_is_sent_back_and_the_next_turn_succeeds(tmp_path, box_glb):
    gen = ScriptedGenerator([
        '<tool_call>{"name": "set_size_mm", "arguments": {"axis": "y",}</tool_call>',
        call("set_size_mm", axis="y", size_mm=50),
        "Done.",
    ])
    result, out, log = edit(tmp_path, box_glb, gen)
    assert result["status"] == "changed"
    tool_messages = [m for m in gen.calls[1]["messages"] if m["role"] == "tool"]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0]["content"])
    assert payload["ok"] is False and "Malformed JSON" in payload["error"]
    assert load_glb(out).extents[1] * 1000 == pytest.approx(50, abs=0.01)


def test_unknown_tool_name_is_sent_back_and_the_next_turn_succeeds(tmp_path, box_glb):
    gen = ScriptedGenerator([call("melt", degrees=3), call("set_size_mm", axis="y", size_mm=50),
                             "Done."])
    result, out, _ = edit(tmp_path, box_glb, gen)
    tool_messages = [m for m in gen.calls[1]["messages"] if m["role"] == "tool"]
    payload = json.loads(tool_messages[0]["content"])
    assert payload["ok"] is False and "unknown operation" in payload["error"]
    assert result["status"] == "changed"


def test_nine_calls_stop_at_eight_and_the_log_says_why(tmp_path, box_glb):
    replies = [call("describe") for _ in range(9)] + ["never reached"]
    gen = ScriptedGenerator(replies)
    result, _, log = edit(tmp_path, box_glb, gen)
    assert result["stop_reason"] == "max_tool_calls"
    assert result["tool_calls_used"] == 8
    logged = json.loads(log.read_text())
    assert logged["stop_reason"] == "max_tool_calls"
    assert sum(len(r["calls"]) for r in logged["rounds"]) == 8


def test_reply_without_a_tool_call_is_no_change_and_writes_no_glb(tmp_path, box_glb):
    gen = ScriptedGenerator(["Paint is not something I can do; the model is unchanged."])
    result, out, log = edit(tmp_path, box_glb, gen, instruction="paint it red")
    assert result["status"] == "no_change"
    assert not out.exists()
    assert "not something I can do" in json.loads(log.read_text())["note"]


def test_parse_tool_calls_handles_several_calls_and_errors():
    reply = call("rotate", axis="y", degrees=90) + " " + '<tool_call>{"name": 4}</tool_call>'
    items = parse_tool_calls(reply)
    assert items[0] == {"name": "rotate", "arguments": {"axis": "y", "degrees": 90}}
    assert "error" in items[1]


def _cube_glb(tmp_path):
    cube = trimesh.creation.box(extents=(1, 1, 1))
    path = tmp_path / "cube.glb"
    save_glb(cube, path)
    return path


def test_locate_on_the_cube_centres_within_two_percent(tmp_path):
    source = _cube_glb(tmp_path)
    grounding = "[400, 400, 600, 600]"
    gen = ScriptedGenerator([
        call("locate", description="the cube"),
        grounding,  # front view
        grounding,  # right view
        "Located it.",
    ])
    result, _, _ = edit(tmp_path, source, gen, instruction="find the cube", vision=True)
    located = result["located"][0]
    assert located["method"] == "front+right"
    centre = np.array(located["centre_normalised"])
    assert np.all(np.abs(centre - 0.5) <= 0.02)


def test_locate_asks_for_the_three_quarter_view_when_views_disagree(tmp_path):
    source = _cube_glb(tmp_path)
    gen = ScriptedGenerator([
        call("locate", description="the cube"),
        "[400, 400, 600, 600]",   # front: centre
        "[400, 200, 600, 300]",    # right: on the upper part, so the views disagree on height
        "[400, 400, 600, 600]",   # three-quarter view
        "Done.",
    ])
    result, _, _ = edit(tmp_path, source, gen, instruction="find the cube", vision=True)
    assert result["located"][0]["method"] == "three_quarter"


def test_self_check_no_then_correction_then_yes_records_both(tmp_path, box_glb):
    gen = ScriptedGenerator([
        call("set_size_mm", axis="y", size_mm=60),  # first attempt
        "First attempt done.",
        "NO: the model is 60 mm, not 50.",          # self-check 1
        call("set_size_mm", axis="y", size_mm=50),  # correction
        "Corrected.",
        "YES",                                      # self-check 2
    ])
    result, out, log = edit(tmp_path, box_glb, gen, vision=True)
    logged = json.loads(log.read_text())
    assert len(logged["rounds"]) == 2
    assert [c["verdict"] for c in logged["self_check"]] == ["NO", "YES"]
    assert load_glb(out).extents[1] * 1000 == pytest.approx(50, abs=0.01)


def test_two_no_verdicts_still_write_the_version_with_the_reason(tmp_path, box_glb):
    gen = ScriptedGenerator([
        call("set_size_mm", axis="y", size_mm=60), "First.",
        "NO: still 60 mm.",
        call("set_size_mm", axis="y", size_mm=55), "Second.",
        "NO: now 55 mm.",
    ])
    result, out, log = edit(tmp_path, box_glb, gen, vision=True)
    logged = json.loads(log.read_text())
    assert out.exists()
    assert [c["verdict"] for c in logged["self_check"]] == ["NO", "NO"]
    assert "55 mm" in logged["self_check"][-1]["reason"]


def test_vision_off_passes_no_images(tmp_path, box_glb):
    gen = ScriptedGenerator([call("describe"), "Described."])
    edit(tmp_path, box_glb, gen, vision=False)
    assert all(c["images"] == [] for c in gen.calls)
