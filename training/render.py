"""Render a captured model request to the exact text the server feeds the model.

The server (vLLM with the Gemma 4 chat template) differs from a plain
``tokenizer.apply_chat_template`` call in two ways, both reproduced here:

* tool-call ``arguments`` arrive as JSON strings and are parsed to objects before templating;
* one space separates the system text from the first tool declaration;
* after a tool response the model continues the same turn, and the served prompt already
  opens its thought channel.

``python training/render.py CHECK.jsonl`` measures agreement with served prompts stored in
dmitriigluzdov/gemma-4-serving-and-lora-verification-kit (``lora_native_resolved.jsonl``).
"""

from __future__ import annotations

import copy
import json
import sys
from typing import Any


def normalise_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = copy.deepcopy(messages)
    for message in out:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            if isinstance(function.get("arguments"), str):
                try:
                    function["arguments"] = json.loads(function["arguments"])
                except ValueError:
                    pass
    return out


def render_prompt(tokenizer, messages, tools=None, enable_thinking: bool = True) -> str:
    """Text of the prompt for the next assistant turn (starts with ``<bos>``)."""
    text = tokenizer.apply_chat_template(
        normalise_messages(messages),
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    first_tool = text.find("<|tool>")
    if first_tool > 0 and not text[first_tool - 1].isspace():
        text = text[:first_tool] + " " + text[first_tool:]
    if enable_thinking and text.endswith("<tool_response|>"):
        text += "<|channel>thought\n"
    return text


def check(path: str, tokenizer, limit: int = 20) -> dict[str, Any]:
    total = text_ok = ids_ok = 0
    first = None
    with open(path, encoding="utf-8") as handle:
        for n, line in enumerate(handle):
            if n >= limit:
                break
            for example in json.loads(line)["sft_examples"]:
                request = example["request"]
                total += 1
                text = render_prompt(tokenizer, request["messages"], request.get("tools"))
                if text == example["prefix"]:
                    text_ok += 1
                    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                    ids_ok += ids == example["prompt_token_ids"]
                elif first is None:
                    served = example["prefix"]
                    i = next((k for k, (a, b) in enumerate(zip(text, served)) if a != b),
                             min(len(text), len(served)))  # fmt: skip
                    first = {"at": i, "ours": text[max(0, i - 160):i + 160],
                             "served": served[max(0, i - 160):i + 160]}  # fmt: skip
    return {
        "examples": total,
        "text_match": text_ok,
        "token_ids_match": ids_ok,
        "first_diff": first,
    }


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(sys.argv[2])
    print(
        json.dumps(check(sys.argv[1], tok, int(sys.argv[3]) if len(sys.argv) > 3 else 20), indent=1)
    )
