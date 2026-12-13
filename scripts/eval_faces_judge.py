"""Vision-model judge for the face eval. Runs in .llm-venv with Qwen3.5-9B through mlx-vlm.

Reads a list of {id, images, question, expect} and writes {id: {raw, parsed}} to the output file.
expect is SCORE (answer 1-5), YESNO, or one of two words given as "A|B".
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse(raw: str, expect: str):
    text = raw.strip().upper()
    if expect == "SCORE":
        match = re.search(r"\b([1-5])\b", text)
        return int(match.group(1)) if match else None
    words = expect.split("|") if "|" in expect else ["YES", "NO"]
    for word in re.findall(r"[A-Z]+", text):
        if word in words:
            return word
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    from backend.agent.llm import MlxGenerator

    items = json.loads(args.items.read_text())
    generator = MlxGenerator()
    answers = {}
    for item in items:
        messages = [{"role": "user", "content": item["question"]}]
        raw = generator.generate(messages, images=item["images"])
        answers[item["id"]] = {"raw": raw, "parsed": parse(raw, item["expect"])}
        print(item["id"], answers[item["id"]]["parsed"], flush=True)
    args.out.write_text(json.dumps(answers, indent=2))


if __name__ == "__main__":
    main()
