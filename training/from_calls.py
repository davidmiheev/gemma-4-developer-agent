"""Turn captured model calls of our own rollouts into training records with a weight.

The evaluation kernel stores each call as the request messages plus the parsed reply
(reasoning, text, tool calls), not the tokens the model produced. This module rebuilds the
reply text in the model's own syntax and tokenises it, giving records in the layout of the
public kit (``prompt_token_ids`` / ``completion_token_ids`` per step) that
``training/train_lora.py`` reads. A record's ``weight`` is the run's advantage.

    python training/from_calls.py check KIT.jsonl TOKENIZER_DIR [N]
        how often the rebuilt reply equals the served one, on kit records that have both
    python training/from_calls.py convert ADVANTAGES.jsonl TOKENIZER_DIR OUT.jsonl
        ADVANTAGES.jsonl comes from `gda locate-score --out`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render

QUOTE = '<|"|>'
THOUGHT_OPEN = "<|channel>thought\n"


def value_text(value: Any) -> str:
    if isinstance(value, str):
        return f"{QUOTE}{value}{QUOTE}"
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{value_text(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(value_text(v) for v in value) + "]"
    return json.dumps(value)


def completion_text(reply: dict[str, Any], prompt: str) -> str | None:
    """The reply as the model wrote it, or None if it cannot be rebuilt (malformed call)."""
    reasoning = reply.get("reasoning_content") or reply.get("reasoning") or ""
    text = "" if prompt.endswith(THOUGHT_OPEN) else THOUGHT_OPEN if reasoning else ""
    if reasoning or prompt.endswith(THOUGHT_OPEN):
        text += reasoning + "<channel|>"
    text += reply.get("content") or ""
    calls = reply.get("tool_calls") or []
    for call in calls:
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return None
        if not isinstance(arguments, dict) or not function.get("name"):
            return None
        text += f"<|tool_call>call:{function['name']}{value_text(arguments)}<tool_call|>"
    return text + ("<|tool_response>" if calls else "<turn|>")


def encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def check(kit_path: str, tokenizer, limit: int = 30) -> dict[str, Any]:
    total = same_text = same_ids = unbuildable = 0
    first = None
    with open(kit_path, encoding="utf-8") as handle:
        for n, line in enumerate(handle):
            if n >= limit:
                break
            for example in json.loads(line)["sft_examples"]:
                total += 1
                served = tokenizer.decode(example["completion_token_ids"])
                ours = completion_text(example["response_message"], example["prefix"])
                if ours is None:
                    unbuildable += 1
                elif ours == served:
                    same_text += 1
                    same_ids += encode(tokenizer, ours) == example["completion_token_ids"]
                elif first is None:
                    i = next((k for k, (a, b) in enumerate(zip(ours, served, strict=False)) if a != b),
                             min(len(ours), len(served)))  # fmt: skip
                    first = {"ours": ours[max(0, i - 100):i + 100], "served": served[max(0, i - 100):i + 100]}
    return {"steps": total, "same_text": same_text, "same_token_ids": same_ids,
            "unbuildable": unbuildable, "first_difference": first}  # fmt: skip


def convert(advantages_path: str, tokenizer, out_path: str) -> dict[str, Any]:
    written = steps = dropped_steps = 0
    with open(advantages_path, encoding="utf-8") as src, open(out_path, "w", encoding="utf-8") as out:
        for line in src:
            run = json.loads(line)
            trace = Path(run["trace"])
            calls_path = trace.parents[1] / "llm_calls" / f"{run['task']}.jsonl"
            if not calls_path.is_file():
                continue
            examples = []
            for raw in calls_path.read_text(encoding="utf-8").splitlines():
                call = json.loads(raw)
                prompt = render.render_prompt(tokenizer, call.get("messages") or [], call.get("tools"))
                reply = completion_text(call.get("response") or {}, prompt)
                if reply is None:
                    dropped_steps += 1
                    continue
                examples.append({"prompt_token_ids": encode(tokenizer, prompt),
                                 "completion_token_ids": encode(tokenizer, reply)})  # fmt: skip
            if not examples:
                continue
            steps += len(examples)
            written += 1
            out.write(json.dumps({
                "id": f"{run['source']}/{run['bundle']}/r{run['rep']}/{run['task']}",
                "task_id": run["task"], "repository": run["task"].rsplit("_", 1)[0],
                "weight": run["advantage"], "reward": run["reward"], "sft_examples": examples,
            }) + "\n")  # fmt: skip
    return {"trajectories": written, "steps": steps, "steps_dropped_malformed": dropped_steps}


if __name__ == "__main__":
    from transformers import AutoTokenizer

    mode, source, tokenizer_dir = sys.argv[1:4]
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    if mode == "check":
        print(json.dumps(check(source, tok, int(sys.argv[4]) if len(sys.argv) > 4 else 30), indent=1))
    else:
        print(json.dumps(convert(source, tok, sys.argv[4])))
