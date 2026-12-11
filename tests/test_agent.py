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
    # Distinct changes, so neither the repeat guard nor the describe cache ends the loop first.
    replies = [call("rotate", axis="y", degrees=10 * (i + 1)) for i in range(7)]
    replies.append(call("rotate", axis="y", degrees=80) + call("rotate", axis="y", degrees=90))
    replies.append("Rotated it.")
    gen = ScriptedGenerator(replies)
    result, _, log = edit(tmp_path, box_glb, gen)
    assert result["stop_reason"] == "max_tool_calls"
    assert result["tool_calls_used"] == 8
    logged = json.loads(log.read_text())
    assert logged["stop_reason"] == "max_tool_calls"
    assert sum(len(r["calls"]) for r in logged["rounds"]) == 8
    assert logged["note"] == "Rotated it."  # the extra no-tool turn gives the note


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
    cube = trimesh.creation.box(extents=(1, 1, 1)).subdivide().subdivide().subdivide()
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


def native(name, **arguments) -> str:
    params = "".join(f"<parameter={k}>\n{json.dumps(v) if not isinstance(v, str) else v}\n</parameter>\n"
                     for k, v in arguments.items())
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


def test_parse_native_qwen_format_coerces_values():
    reply = native("set_size_mm", axis="y", size_mm=50) + native(
        "smooth_region", region={"kind": "located", "id": 1}, strength=0.5)
    items = parse_tool_calls(reply)
    assert items[0] == {"name": "set_size_mm", "arguments": {"axis": "y", "size_mm": 50}}
    assert items[1]["arguments"]["region"] == {"kind": "located", "id": 1}
    assert items[1]["arguments"]["strength"] == 0.5


def test_parse_json_several_objects_in_one_tag_and_a_missing_close_tag():
    reply = ('<tool_call>{"name": "rotate", "arguments": {"axis": "y", "degrees": 90}}\n'
             '{"name": "drop_to_floor", "arguments": {}}')
    items = parse_tool_calls(reply)
    assert [i["name"] for i in items] == ["rotate", "drop_to_floor"]


def test_raw_replies_and_generate_times_are_logged(tmp_path, box_glb):
    gen = ScriptedGenerator([native("set_size_mm", axis="y", size_mm=50), "Done."])
    result, out, log = edit(tmp_path, box_glb, gen)
    logged = json.loads(log.read_text())
    assert "<function=set_size_mm>" in logged["rounds"][0]["raw_reply"]
    assert logged["rounds"][0]["generate_seconds"] >= 0
    assert [g["purpose"] for g in logged["generations"]] == ["loop", "loop"]
    assert load_glb(out).extents[1] * 1000 == pytest.approx(50, abs=0.01)


def test_tools_are_passed_natively_and_results_come_back_as_tool_messages(tmp_path, box_glb):
    seen = {}

    class Recording(ScriptedGenerator):
        def generate(self, messages, tools=None, images=()):
            seen.setdefault("tools", tools)
            return super().generate(messages, tools, images)

    gen = Recording([call("set_size_mm", axis="y", size_mm=50), "Done."])
    edit(tmp_path, box_glb, gen)
    assert "set_size_mm" in [t["name"] for t in seen["tools"]]
    assert gen.calls[1]["messages"][-1]["role"] == "tool"


def test_a_describe_answered_from_cache_is_not_counted(tmp_path, box_glb):
    gen = ScriptedGenerator([call("describe"), call("set_size_mm", axis="y", size_mm=50), "Done."])
    result, _, log = edit(tmp_path, box_glb, gen)
    assert result["tool_calls_used"] == 1
    assert json.loads(log.read_text())["rounds"][0]["calls"][0]["counted"] is False


def test_a_repeated_change_is_refused_and_two_idle_calls_stop_the_loop(tmp_path, box_glb):
    gen = ScriptedGenerator([
        call("set_size_mm", axis="y", size_mm=50),
        call("describe"),                           # real: the model changed
        call("describe"),                           # cached: idle 1
        call("set_size_mm", axis="y", size_mm=50),  # a repeat: idle 2, the loop stops
        "Made it 50 mm tall.",                      # the note turn
    ])
    result, out, _ = edit(tmp_path, box_glb, gen)
    refused = json.loads([m for m in gen.calls[4]["messages"] if m["role"] == "tool"][-1]["content"])
    assert refused["ok"] is False and "already done" in refused["error"]
    assert result["stop_reason"] == "repeating"
    assert result["note"] == "Made it 50 mm tall."
    assert load_glb(out).extents[1] * 1000 == pytest.approx(50, abs=0.01)


def test_an_empty_note_falls_back_to_the_tool_summaries(tmp_path, box_glb):
    gen = ScriptedGenerator([call("set_size_mm", axis="y", size_mm=50), "", ""])
    result, _, _ = edit(tmp_path, box_glb, gen)
    assert result["status"] == "changed"
    assert "50" in result["note"]


def test_a_guessed_box_for_a_named_part_is_refused_until_locate(tmp_path, box_glb):
    gen = ScriptedGenerator([
        call("smooth_region", region={"kind": "box", "min": [0.3, 0.7, 0.3], "max": [0.7, 1, 0.7]},
             strength=0.5),
        "I need to locate the head first.",
    ])
    result, _, log = edit(tmp_path, box_glb, gen, instruction="smooth the head", vision=True)
    payload = json.loads([m for m in gen.calls[1]["messages"] if m["role"] == "tool"][0]["content"])
    assert payload["ok"] is False and "locate" in payload["error"]
    assert result["status"] == "no_change"


def test_a_height_band_box_is_allowed_without_locate(tmp_path, box_glb):
    gen = ScriptedGenerator([
        call("scale_region", region={"kind": "box", "min": [0, 0, 0], "max": [1, 0.2, 1]},
             factor=1.2),
        "Widened the bottom.", "YES",
    ])
    result, _, _ = edit(tmp_path, box_glb, gen, instruction="widen the bottom 20%", vision=True)
    assert result["status"] == "changed"


def test_locate_returns_a_region_id_that_region_tools_accept(tmp_path):
    source = _cube_glb(tmp_path)
    gen = ScriptedGenerator([
        call("locate", description="the top"),
        # Boxes are in the cropped picture's coordinates (the view cropped to the cube). Full width,
        # from the top edge to just under the middle: x from the front view and z from the side
        # view then span the whole cube, so the box holds the upper part of its side faces.
        "[[0, 0, 1000, 450]]",  # front
        "[[0, 0, 1000, 450]]",  # right
        call("scale_region", region={"kind": "located", "id": 1}, factor=0.8),
        "Shrunk the top.", "YES",
    ])
    result, _, _ = edit(tmp_path, source, gen, instruction="make the top smaller", vision=True)
    payload = json.loads([m for m in gen.calls[3]["messages"] if m["role"] == "tool"][0]["content"])
    assert payload["region"] == {"kind": "located", "id": 1}
    assert result["status"] == "changed"
    box = result["located"][0]["boxes_normalised"][0]
    assert box["min"][1] > 0.4  # the top part only, not the whole cube


def test_locate_finds_two_instances_as_two_boxes(tmp_path):
    source = _cube_glb(tmp_path)
    gen = ScriptedGenerator([
        call("locate", description="the corners"),
        "[[250, 250, 400, 400], [600, 250, 750, 400]]",  # front: two parts side by side
        "[[300, 250, 700, 400]]",                         # right: one band at that height
        "Found both.",
    ])
    result, _, _ = edit(tmp_path, source, gen, instruction="find the corners", vision=True)
    boxes = result["located"][0]["boxes_normalised"]
    assert len(boxes) == 2
    left, right = sorted(boxes, key=lambda b: b["min"][0])
    assert left["max"][0] < right["min"][0]  # two separate parts, not one box over both


def test_an_unknown_region_id_is_sent_back(tmp_path, box_glb):
    gen = ScriptedGenerator([
        call("smooth_region", region={"kind": "located", "id": 7}, strength=0.5),
        "Sorry.",
    ])
    edit(tmp_path, box_glb, gen, vision=True)
    payload = json.loads([m for m in gen.calls[1]["messages"] if m["role"] == "tool"][0]["content"])
    assert payload["ok"] is False and "not known" in payload["error"]


def test_the_self_check_prompt_carries_measured_numbers(tmp_path, box_glb):
    gen = ScriptedGenerator([call("set_size_mm", axis="y", size_mm=50), "Done.", "YES"])
    edit(tmp_path, box_glb, gen, vision=True)
    prompt = gen.calls[-1]["messages"][-1]["content"]
    assert "Measured before" in prompt and "Measured after" in prompt and "50" in prompt
    assert len(gen.calls[-1]["images"]) == 2


def test_one_contact_sheet_per_loop_turn(tmp_path, box_glb):
    gen = ScriptedGenerator([call("set_size_mm", axis="y", size_mm=50), "Done.", "YES"])
    edit(tmp_path, box_glb, gen, vision=True)
    assert [len(c["images"]) for c in gen.calls[:2]] == [1, 1]
    assert (tmp_path / "sheets" / "before_sheet.png").exists()


def test_the_verdict_reads_only_the_first_word():
    from agent.run_edit import _verdict
    assert _verdict("YES, it is 50 mm.") == "YES"
    assert _verdict("No: too tall") == "NO"
    assert _verdict("It looks like YES") == "UNCLEAR"
    assert _verdict("I checked the head.\n\nYES") == "YES"  # reason first, verdict on the last line
    assert _verdict("Checked the base.\nNO: 1 mm, not 4") == "NO"
    assert _verdict("YES. The height is 80 mm.\nEverything else is unchanged.") == "YES"  # verdict first


def test_grounding_boxes_from_the_cropped_picture_map_back_to_the_whole_view(tmp_path):
    source = _cube_glb(tmp_path)
    gen = ScriptedGenerator([
        call("locate", description="the cube"),
        "[[0, 0, 1000, 1000]]",  # the whole cropped picture, front
        "[[0, 0, 1000, 1000]]",  # right
        "Found it.",
    ])
    result, _, _ = edit(tmp_path, source, gen, instruction="find the cube", vision=True)
    x1, y1, x2, y2 = result["located"][0]["boxes_1000"]["front"][0]
    # The crop is the cube's silhouette plus a margin, well inside the view: not 0..1000.
    assert 0 < x1 < 400 and 600 < x2 < 1000 and 0 < y1 < 400 and 600 < y2 < 1000
    centre = np.array(result["located"][0]["centre_normalised"])
    assert np.all(np.abs(centre - 0.5) <= 0.02)


def test_box_surface_points_match_the_renderers_unproject():
    from agent.run_edit import _surface_points
    from meshops import unproject
    from meshops.render import render

    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.05)
    view = render(sphere, ["front"], size=256)[0]
    points = _surface_points(view, [0, 0, 1000, 1000])
    assert len(points) == int(np.isfinite(view.depth).sum())  # every model pixel
    ys, xs = np.nonzero(np.isfinite(view.depth))
    for i in (0, len(xs) // 2, len(xs) - 1):
        expected = unproject(view, xs[i] + 0.5, ys[i] + 0.5)
        assert np.allclose(points[i], expected, atol=1e-9)
    assert np.allclose(np.linalg.norm(points, axis=1), 0.05, atol=0.002)  # on the surface
