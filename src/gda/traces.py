"""Process metrics from agent traces (ATIF JSON written by the harness).

Resolve rate on a few dozen tasks is too noisy to compare variants. These metrics count
things that happen many times per run and that are bad regardless of the task: malformed
tool calls, tool errors, command timeouts, context compactions, late first edits, patches
that never touch a file the reference fix touches.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import tasks as tasks_mod

TOOL_PARAMS = {
    "run_command": {"command"},
    "read_file": {"filepath", "start_line", "end_line"},
    "edit_file": {"filepath", "old_string", "new_string", "allow_multiple"},
    "write_file": {"filepath", "content"},
    "submit_patch": set(),
    "get_status": set(),
    "get_code_neighbors": {"node", "edge_type", "max_neighbors"},
    "search_similar_code": {"query", "k"},
    "get_code_subgraph": {"nodes"},
}
EDIT_TOOLS = {"edit_file", "write_file"}
# Text that only appears in an argument when a string delimiter of Gemma's tool-call syntax
# was mistyped and the parser swallowed the following arguments into one value.
_PARAM_NAMES = sorted({p for params in TOOL_PARAMS.values() for p in params})
_RESIDUE = re.compile(r'<\|"\|>|[`"\']\s*,\s*(?:' + "|".join(_PARAM_NAMES) + r")\s*:")
_PROTECTED = re.compile(
    r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|"
    r"(^|/)(pytest\.ini|pyproject\.toml|tox\.ini|setup\.cfg)$"
)


def norm_path(path: Any) -> str:
    text = str(path or "").strip()
    text = re.sub(r"^(?:/workspace/|\./|/)", "", text)
    return text


def is_protected(path: str) -> bool:
    return bool(_PROTECTED.search(path))


def _observation(step: dict[str, Any]) -> dict[str, Any]:
    content = (step.get("observation") or {}).get("content")
    if isinstance(content, str) and content.lstrip().startswith("{"):
        try:
            parsed = json.loads(content)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def classify_call(name: str, args: dict[str, Any], obs: dict[str, Any]) -> str:
    """ok | malformed | timeout | command_nonzero | tool_error | unknown_tool"""
    if name not in TOOL_PARAMS:
        return "unknown_tool"
    # ADK rejects a call before the tool runs when required parameters are missing.
    if "mandatory input parameters" in str(obs.get("error", "")):
        return "malformed"
    if set(args) - TOOL_PARAMS[name]:
        return "malformed"
    if any(isinstance(v, str) and _RESIDUE.search(v) for k, v in args.items() if k == "filepath"):
        return "malformed"
    if obs.get("status") == "ok":
        return "ok"
    error_type = obs.get("error_type", "")
    if error_type == "TimeoutExceeded":
        return "timeout"
    if error_type == "CommandError":
        return "command_nonzero"
    return "tool_error"


def analyze_trace(trace: dict[str, Any], gold_files: set[str] | None = None) -> dict[str, Any]:
    steps = trace.get("steps", [])
    start = next(
        (s.get("extra", {}).get("elapsed_s", 0.0) for s in steps if s.get("source") == "user"), 0.0
    )
    outcomes: Counter[str] = Counter()
    tools: Counter[str] = Counter()
    edited: list[str] = []
    referenced_gold = False
    first_edit_seconds = first_edit_call = first_gold_edit_seconds = None
    pending_timeouts = 0
    calls = compactions = unparsed = nudges = calls_after_submit = 0
    timeout_seconds = 0.0
    submitted = False
    prev_prompt = prev_elapsed = None
    step_seconds: list[float] = []
    max_prompt = 0

    for step in steps:
        extra = step.get("extra") or {}
        elapsed = extra.get("elapsed_s")
        event = str(extra.get("event_type", ""))
        if event.startswith("continuation"):
            nudges += 1
        if step.get("source") != "agent":
            continue
        prompt = (step.get("metrics") or {}).get("prompt_tokens")
        if prompt is not None:
            if prev_prompt and prompt < 0.6 * prev_prompt:
                compactions += 1
            prev_prompt = prompt
            max_prompt = max(max_prompt, prompt)
        delta = None
        if elapsed is not None and prompt is not None:
            delta = elapsed - (prev_elapsed if prev_elapsed is not None else start)
            step_seconds.append(delta)
            prev_elapsed = elapsed
            # A tool's run time shows up in the gap before the *next* model step.
            if pending_timeouts:
                timeout_seconds += delta
                pending_timeouts = 0
        tool_calls = step.get("tool_calls") or []
        if not tool_calls and "<|tool_call>" in str(step.get("message") or ""):
            unparsed += 1
        obs = _observation(step)
        for call in tool_calls:
            name, args = call.get("function_name", ""), call.get("arguments") or {}
            calls += 1
            tools[name] += 1
            outcome = classify_call(name, args, obs)
            outcomes[outcome] += 1
            if submitted:
                calls_after_submit += 1
            if outcome == "timeout":
                pending_timeouts += 1
            path = norm_path(args.get("filepath"))
            if gold_files and (
                path in gold_files or any(g in str(args.get("command", "")) for g in gold_files)
            ):
                referenced_gold = True
            if outcome != "ok":
                continue
            if name == "submit_patch":
                submitted = True
            if name in EDIT_TOOLS and path and not is_protected(path):
                edited.append(path)
                since_start = round(elapsed - start, 1) if elapsed is not None else None
                # edit_file needs an existing file, so it cannot be a new scratch script.
                if name == "edit_file" and first_edit_seconds is None:
                    first_edit_seconds, first_edit_call = since_start, calls
                if gold_files and path in gold_files and first_gold_edit_seconds is None:
                    first_gold_edit_seconds = since_start

    final = trace.get("final_metrics") or {}
    edited_set = set(edited)
    return {
        "tool_calls": calls,
        "tools": dict(tools),
        "ok": outcomes["ok"],
        "malformed": outcomes["malformed"],
        "tool_error": outcomes["tool_error"] + outcomes["unknown_tool"],
        "timeouts": outcomes["timeout"],
        "timeout_seconds": round(timeout_seconds, 1),
        "command_nonzero": outcomes["command_nonzero"],
        "unparsed_tool_calls": unparsed,
        "nudges": nudges,
        "compactions": compactions,
        "max_prompt_tokens": max_prompt,
        "prompt_tokens": final.get("total_prompt_tokens", 0),
        "completion_tokens": final.get("total_completion_tokens", 0),
        "median_step_seconds": round(statistics.median(step_seconds), 1) if step_seconds else None,
        "first_edit_seconds": first_edit_seconds,
        "first_edit_call": first_edit_call,
        "first_gold_edit_seconds": first_gold_edit_seconds,
        "edited_files": sorted(edited_set),
        "submitted": submitted,
        "calls_after_submit": calls_after_submit,
        "gold_referenced": referenced_gold if gold_files else None,
        "gold_edited": bool(edited_set & gold_files) if gold_files else None,
    }


def patch_summary(patch: str, gold_files: set[str] | None = None) -> dict[str, Any]:
    """Files of a collected patch, split into modified files and newly created ones.

    A new file that the reference fix does not create is almost always a leftover scratch
    script (``repro.py``); a patch made only of those contains no fix at all.
    """
    modified: list[str] = []
    created: list[str] = []
    for block in re.split(r"^diff --git ", patch, flags=re.MULTILINE)[1:]:
        match = re.search(r"^\+\+\+ (?:b/)?(\S+)", block, re.MULTILINE)
        if not match or match.group(1) == "/dev/null":
            continue
        (created if re.search(r"^new file mode", block, re.MULTILINE) else modified).append(
            match.group(1)
        )
    scratch = [f for f in created if f not in (gold_files or set())]
    return {
        "patch_files": sorted(modified + created),
        "scratch_files": sorted(scratch),
        "source_edit": bool(modified) or len(created) > len(scratch),
    }


def label(
    resolved: bool, patch_chars: int, gold_edited: bool | None, source_edit: bool | None = None
) -> str:
    """Coarse failure label for one run."""
    if resolved:
        return "resolved"
    if not patch_chars:
        return "no_patch"
    if source_edit is False:
        return "scratch_only"
    if gold_edited is None:
        return "unresolved"
    return "right_file_wrong_fix" if gold_edited else "wrong_file"


def collect(result_dirs: list[str | Path], tasks_path: str | Path | None = None) -> list[dict]:
    """One record per run: the kernel's runs.jsonl row joined with its trace metrics."""
    gold: dict[str, set[str]] = {}
    if tasks_path:
        for task in tasks_mod.load_tasks(tasks_path):
            gold[task["instance_id"]] = set(tasks_mod.patch_files(task["patch"]))
    records = []
    for directory in map(Path, result_dirs):
        for line in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            run = json.loads(line)
            trace_path = (
                directory / "eval" / run["bundle"] / f"r{run.get('rep', 0)}" / "traces"
                / f"trace_{run['instance_id']}.json"
            )  # fmt: skip
            record = dict(run, source=directory.name, has_trace=trace_path.is_file())
            if trace_path.is_file():
                trace = json.loads(trace_path.read_text(encoding="utf-8"))
                record.update(analyze_trace(trace, gold.get(run["instance_id"])))
            patch_path = trace_path.parents[1] / "patches" / f"{run['instance_id']}.patch"
            if patch_path.is_file():
                record.update(
                    patch_summary(
                        patch_path.read_text(encoding="utf-8", errors="replace"),
                        gold.get(run["instance_id"]),
                    )
                )
            record["label"] = label(
                bool(run["resolved"]),
                run.get("patch_chars", 0),
                record.get("gold_edited"),
                record.get("source_edit"),
            )
            records.append(record)
    return records


def aggregate(records: list[dict]) -> dict[str, dict[str, Any]]:
    by_bundle: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        if rec.get("has_trace"):
            by_bundle[rec["bundle"]].append(rec)
    out = {}
    for bundle, recs in sorted(by_bundle.items()):
        n = len(recs)
        calls = sum(r["tool_calls"] for r in recs) or 1
        firsts = [r["first_edit_seconds"] for r in recs if r["first_edit_seconds"] is not None]
        known = [r for r in recs if r["gold_edited"] is not None]
        gold_firsts = [
            r["first_gold_edit_seconds"] for r in recs if r["first_gold_edit_seconds"] is not None
        ]
        out[bundle] = {
            "runs": n,
            "resolved": sum(bool(r["resolved"]) for r in recs),
            "malformed_per_run": round(sum(r["malformed"] for r in recs) / n, 2),
            "malformed_share_of_calls": round(sum(r["malformed"] for r in recs) / calls, 3),
            "runs_with_malformed": sum(r["malformed"] > 0 for r in recs),
            "tool_errors_per_run": round(sum(r["tool_error"] for r in recs) / n, 2),
            "unparsed_per_run": round(sum(r["unparsed_tool_calls"] for r in recs) / n, 2),
            "timeouts": sum(r["timeouts"] for r in recs),
            "timeout_seconds": round(sum(r["timeout_seconds"] for r in recs), 1),
            "compactions_per_run": round(sum(r["compactions"] for r in recs) / n, 2),
            "runs_without_edit": n - len(firsts),
            "median_first_edit_seconds": round(statistics.median(firsts), 1) if firsts else None,
            "median_first_gold_edit_seconds": (
                round(statistics.median(gold_firsts), 1) if gold_firsts else None
            ),
            "median_completion_tokens": statistics.median(r["completion_tokens"] for r in recs),
            "median_step_seconds": round(
                statistics.median(
                    [r["median_step_seconds"] for r in recs if r["median_step_seconds"] is not None]
                    or [0.0]
                ),
                1,
            ),
            "gold_file_edited": f"{sum(bool(r['gold_edited']) for r in known)}/{len(known)}",
            "gold_file_seen": f"{sum(bool(r['gold_referenced']) for r in known)}/{len(known)}",
            "runs_leaving_scratch_files": sum(bool(r.get("scratch_files")) for r in recs),
            "labels": dict(Counter(r["label"] for r in recs).most_common()),
        }
    return out
