"""Turn agent runs into supervised training examples (one per model call).

Two sources, same output format:

* ``llm_calls.jsonl`` written by the evaluation kernel: the exact messages and tool
  declarations sent to the server for every call, and the reply. This is the faithful source;
  it includes whatever the harness put into the context after a compaction.
* ATIF traces: an approximation rebuilt from the recorded steps. A trace does not record what
  the context looked like after a compaction, so examples stop at the first one.

An example is ``{"messages": [...], "tools": [...], "target": {...}}`` in OpenAI chat format.
Rendering to token ids is left to the trainer, which applies the model's own chat template
(``tokenizer.apply_chat_template(messages + [target], tools=tools)``) and masks everything
before the target.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import traces as traces_mod


def _assistant(content: str | None, reasoning: str | None, tool_calls: list[dict]) -> dict:
    message: dict[str, Any] = {"role": "assistant", "content": content or ""}
    if reasoning:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _tool_call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


def examples_from_trace(trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Approximate examples from an ATIF trace, up to the first context compaction."""
    history: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    prev_prompt = None
    for step in trace.get("steps", []):
        source = step.get("source")
        if source == "system":
            history.append({"role": "system", "content": step.get("message") or ""})
            continue
        if source == "user":
            history.append({"role": "user", "content": step.get("message") or ""})
            continue
        if source != "agent":
            continue
        prompt = (step.get("metrics") or {}).get("prompt_tokens")
        if prev_prompt and prompt is not None and prompt < 0.6 * prev_prompt:
            break  # compacted: the real context is no longer what the trace shows
        prev_prompt = prompt or prev_prompt
        calls = step.get("tool_calls") or []
        tool_calls = [
            _tool_call(c.get("tool_call_id") or f"call_{len(history)}_{i}", c["function_name"],
                       c.get("arguments") or {})
            for i, c in enumerate(calls)
        ]  # fmt: skip
        text = step.get("message") or ""
        # With a tool call the recorded text is the model's reasoning; without, its reply.
        target = _assistant(None if tool_calls else text, text if tool_calls else None, tool_calls)
        examples.append({"messages": list(history), "tools": None, "target": target})
        history.append(target)
        observation = (step.get("observation") or {}).get("content")
        for call in tool_calls:
            history.append(
                {"role": "tool", "tool_call_id": call["id"], "content": str(observation or "")}
            )
    return examples


def task_key(messages: list[dict[str, Any]]) -> str:
    """Stable id of a conversation: hash of its system prompt and first user message."""
    head = [m.get("content") or "" for m in messages if m.get("role") in ("system", "user")][:2]
    return hashlib.sha256(json.dumps(head, ensure_ascii=False).encode()).hexdigest()[:16]


def examples_from_calls(calls: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group captured model calls into conversations, in call order.

    Returns ``{task_key: [example, ...]}``. Calls that carry no reply (errors) are dropped.
    """
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for call in sorted(calls, key=lambda c: c.get("ts", 0)):
        reply = call.get("response") or {}
        if not (reply.get("content") or reply.get("tool_calls") or reply.get("reasoning_content")):
            continue
        target = _assistant(
            reply.get("content"), reply.get("reasoning_content"), reply.get("tool_calls") or []
        )
        key = call.get("task_key") or task_key(call.get("messages") or [])
        grouped[key].append(
            {"messages": call.get("messages") or [], "tools": call.get("tools"), "target": target}
        )
    return dict(grouped)


def collect(
    result_dirs: list[str | Path],
    tasks_path: str | Path | None = None,
    resolved_only: bool = True,
    shortest_per_task: bool = True,
) -> list[dict[str, Any]]:
    """Training examples from fetched runs, each tagged with where it came from."""
    records = traces_mod.collect(result_dirs, tasks_path)
    if resolved_only:
        records = [r for r in records if r.get("resolved")]
    if shortest_per_task:
        best: dict[str, dict] = {}
        for rec in records:
            if not rec.get("has_trace"):
                continue
            seen = best.get(rec["instance_id"])
            if seen is None or rec["tool_calls"] < seen["tool_calls"]:
                best[rec["instance_id"]] = rec
        records = list(best.values())
    roots = {Path(d).name: Path(d) for d in result_dirs}
    out: list[dict[str, Any]] = []
    for rec in records:
        base = roots[rec["source"]] / "eval" / rec["bundle"] / f"r{rec.get('rep', 0)}"
        trace_path = base / "traces" / f"trace_{rec['instance_id']}.json"
        if not trace_path.is_file():
            continue
        calls_path = base / "llm_calls" / f"{rec['instance_id']}.jsonl"
        if calls_path.is_file():
            calls = [json.loads(line) for line in calls_path.read_text().splitlines() if line]
            examples = [e for group in examples_from_calls(calls).values() for e in group]
            exact = True
        else:
            examples = examples_from_trace(json.loads(trace_path.read_text(encoding="utf-8")))
            exact = False
        for index, example in enumerate(examples):
            out.append(
                {
                    "instance_id": rec["instance_id"],
                    "bundle": rec["bundle"],
                    "source": rec["source"],
                    "resolved": bool(rec.get("resolved")),
                    "step": index,
                    "exact_context": exact,
                    **example,
                }
            )
    return out
