"""The LLM behind the edit runner, behind a small interface so tests can inject a scripted fake.

Interface: generate(messages, tools=None, images=()) -> str
  messages: list of {"role": "system" | "user" | "assistant" | "tool", "content": str}
  tools:    tool definitions ({"name", "description", "input_schema"}), or None
  images:   PIL images or file paths; mlx-vlm's template puts them in the first user message
Returns the reply text with any reasoning removed.

Qwen3.5's chat template has native tool support: given `tools`, it writes them into the system
turn and teaches its own call format (<tool_call><function=NAME><parameter=P>value</parameter>
...</function></tool_call>), and it renders "tool" turns as <tool_response> blocks. Use that
rather than describing a different format in the prompt: a model asked for JSON inside the tags
it was trained to fill with XML produces malformed calls (plan 04 review, eval row 9).
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from typing import Protocol, Sequence

DEFAULT_MODEL = "mlx-community/Qwen3.5-9B-4bit"
NO_THINK = "<think>\n\n</think>\n\n"  # only if the template ignored enable_thinking=False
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


def template_tools(tools: Sequence[dict] | None) -> list[dict] | None:
    """Our tool definitions in the function format chat templates expect."""
    if not tools:
        return None
    return [{"type": "function", "function": {
        "name": t["name"], "description": t.get("description", ""),
        "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
    }} for t in tools]


class MlxGenerator:
    """Qwen3.5-9B (4-bit) through mlx-vlm. Only usable inside .llm-venv."""

    def __init__(self, model_path: str = DEFAULT_MODEL, max_tokens: int = MAX_TOKENS):
        from mlx_vlm import load

        self.model, self.processor = load(model_path)
        self.config = self.model.config
        self.max_tokens = max_tokens

    def prompt(self, messages, tools=None, num_images: int = 0) -> str:
        """The exact prompt text the model sees (also used to check the template in tests)."""
        from mlx_vlm.prompt_utils import apply_chat_template

        kwargs = {"enable_thinking": False}
        spec = template_tools(tools)
        if spec:
            kwargs["tools"] = spec
        prompt = apply_chat_template(self.processor, self.config, list(messages),
                                     num_images=num_images, **kwargs)
        if not prompt.rstrip().endswith("</think>"):
            # enable_thinking was ignored: the template opened <think>, so close it empty.
            prompt = prompt + ("\n</think>\n\n" if prompt.rstrip().endswith("<think>") else NO_THINK)
        return prompt

    def generate(self, messages, tools=None, images=()) -> str:
        from mlx_vlm import generate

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
            prompt = self.prompt(messages, tools, num_images=len(paths))
            kwargs = {"image": paths} if paths else {}
            out = generate(
                self.model, self.processor, prompt, max_tokens=self.max_tokens,
                temperature=0.0, verbose=False, **kwargs,
            )
            text = out.text if hasattr(out, "text") else str(out)
            return strip_reasoning(text)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
