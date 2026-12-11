"""The LLM behind the edit runner, behind a small interface so tests can inject a scripted fake.

Interface: generate(messages, tools=None, images=()) -> str
  messages: list of {"role": "system" | "user" | "assistant" | "tool", "content": str}
  images:   PIL images or file paths, attached to the conversation
Returns the reply text with any reasoning removed.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from typing import Protocol, Sequence

DEFAULT_MODEL = "mlx-community/Qwen3.5-9B-4bit"
NO_THINK = "<think>\n\n</think>\n\n"  # thinking off: the reply is the answer
MAX_TOKENS = 1200

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)


class Generator(Protocol):
    def generate(self, messages: list[dict], tools: Sequence[dict] | None = None,
                 images: Sequence = ()) -> str: ...


def strip_reasoning(text: str) -> str:
    text = _THINK_BLOCK.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


def _plain_messages(messages: list[dict]) -> list[dict]:
    """The chat template handles system, user and assistant turns. Tool results go in as user
    turns so the template never sees an unknown role."""
    out = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        if role == "tool":
            out.append({"role": "user", "content": f"Tool result: {content}"})
        else:
            out.append({"role": role, "content": content})
    return out


class MlxGenerator:
    """Qwen3.5-9B (4-bit) through mlx-vlm. Only usable inside .llm-venv."""

    def __init__(self, model_path: str = DEFAULT_MODEL, max_tokens: int = MAX_TOKENS):
        from mlx_vlm import load

        self.model, self.processor = load(model_path)
        self.config = self.model.config
        self.max_tokens = max_tokens

    def generate(self, messages, tools=None, images=()) -> str:
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        tmp = tempfile.mkdtemp(prefix="edit-images-")
        try:
            paths: list[str] = []
            for i, image in enumerate(images):
                if isinstance(image, (str, os.PathLike)):
                    paths.append(str(image))
                else:
                    path = os.path.join(tmp, f"image{i}.png")
                    image.save(path)
                    paths.append(path)
            prompt = apply_chat_template(
                self.processor, self.config, _plain_messages(messages), num_images=len(paths)
            )
            if not prompt.rstrip().endswith("</think>"):
                prompt = prompt + NO_THINK
            kwargs = {"image": paths} if paths else {}
            out = generate(
                self.model, self.processor, prompt, max_tokens=self.max_tokens,
                temperature=0.0, verbose=False, **kwargs,
            )
            text = out.text if hasattr(out, "text") else str(out)
            return strip_reasoning(text)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
