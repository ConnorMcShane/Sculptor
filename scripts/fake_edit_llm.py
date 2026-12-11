"""A stand-in for the edit runner, for `eval_edits.py --fake`: the real run_edit() with canned
replies instead of Qwen, so a dry run exercises the server, the mesh ops, the logs and the harness
without loading a model. The server calls it as `<python> -m agent.run_edit ARGS`; the wrapper
written by eval_edits.py drops the `-m agent.run_edit`.

The replies are plausible, not clever: the point is that every row runs end to end.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from agent import run_edit as runner  # noqa: E402


def call(name: str, **arguments) -> str:
    return f'<tool_call>{json.dumps({"name": name, "arguments": arguments})}</tool_call>'


LOCATED = {"kind": "located", "id": 1}
PLANS = [  # (words in the instruction, the calls to make in order)
    ("80 mm", [call("set_size_mm", axis="y", size_mm=80)]),
    ("120 mm", [call("set_size_mm", axis="y", size_mm=120)]),
    ("round base", [call("add_base", shape="round", height_mm=4)]),
    ("bottom flat", [call("flatten_base", cut_mm=1)]),
    ("symmetric", [call("mirror", axis="x", keep="positive")]),
    ("area I picked", ["PICK"]),
    ("100k faces", [call("simplify", target_faces=100_000)]),
    ("other way", [call("rotate", axis="y", degrees=180)]),
    ("square base", [call("set_size_mm", axis="y", size_mm=50),
                     call("add_base", shape="square", height_mm=3)]),
    ("head", [call("locate", description="the head"),
              call("smooth_region", region=LOCATED, strength=0.5)]),
    ("wings", [call("locate", description="the wings"),
               call("scale_region", region=LOCATED, factor=0.85)]),
    ("hands", [call("locate", description="the hands"),
               call("smooth_region", region=LOCATED, strength=0.5)]),
    ("hem", [call("locate", description="the hem of the robe"),
             call("smooth_region", region=LOCATED, strength=0.5)]),
]


class FakeGenerator:
    def __init__(self, instruction: str, pick: dict | None):
        self.steps = next((steps for words, steps in PLANS if words in instruction), [])
        self.pick = pick

    def generate(self, messages, tools=None, images=()):
        last = messages[-1]["content"] if messages else ""
        if tools is None:
            if last.startswith("Find "):
                return "[[350, 80, 650, 300]]"
            if last.startswith("The user asked"):
                return "YES"
            return "Done (fake runner)."
        made = sum(1 for m in messages if m["role"] == "assistant")
        if not self.steps:
            return "I can't do that with the tools, so I left the model as it is."
        if made >= len(self.steps):
            return "Done (fake runner)."
        step = self.steps[made]
        if step == "PICK":
            region = {"kind": "pick", **(self.pick or {"centre": [0.5, 0.9, 0.5], "radius": 0.08})}
            return call("smooth_region", region=region, strength=0.5)
        return step


def main(argv: list[str]) -> int:
    if argv[:2] == ["-m", "agent.run_edit"]:
        argv = argv[2:]
    import agent.llm as llm  # run_edit.main imports MlxGenerator from here when it runs

    args = {argv[i]: argv[i + 1] for i in range(0, len(argv) - 1) if argv[i].startswith("--")}
    instruction = Path(args["--instruction-file"]).read_text().strip()
    pick = None if args.get("--pick", "none") == "none" else json.loads(args["--pick"])
    llm.MlxGenerator = lambda *_a, **_k: FakeGenerator(instruction, pick)  # type: ignore[assignment]
    return runner.main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
