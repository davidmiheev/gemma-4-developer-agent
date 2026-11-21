"""Advantages for policy-gradient training from graded runs.

Each task is run several times with sampling; a run's advantage is its reward relative to the
other runs of the same task (the group baseline used by GRPO). Trained with the advantage as
the loss weight (``training/train_lora.py``), replies from better-than-average runs become
more likely and replies from worse runs less likely. Tasks where all runs score the same
carry no signal and are dropped.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def group_advantages(
    runs: Iterable[dict[str, Any]],
    *,
    normalise: bool = True,
    clip: float = 2.0,
    negative_scale: float = 1.0,
    min_group: int = 2,
) -> list[dict[str, Any]]:
    """Add ``advantage`` to runs that have ``task`` and ``reward``; drop runs without signal.

    ``normalise`` divides by the standard deviation within the task, so easy and hard tasks
    weigh the same. ``negative_scale`` below 1 damps the push away from bad runs (0 keeps only
    better-than-average runs, which is reward-weighted imitation).
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[run["task"]].append(run)
    out = []
    for group in groups.values():
        if len(group) < min_group:
            continue
        rewards = [float(r["reward"]) for r in group]
        mean, spread = statistics.fmean(rewards), statistics.pstdev(rewards)
        if spread < 1e-9:
            continue
        for run, reward in zip(group, rewards, strict=True):
            advantage = (reward - mean) / spread if normalise else reward - mean
            advantage = max(-clip, min(clip, advantage))
            if advantage < 0:
                advantage *= negative_scale
            if advantage:
                out.append({**run, "advantage": advantage})
    return out


# ---- reward for a locate-only episode (experiments/locate_*) -----------------------------
_FIELD = re.compile(r"^\s*\**\s*(FILE|FUNCTION|OTHER PLACES)\s*\**\s*:\s*(.*)$", re.IGNORECASE | re.MULTILINE)
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
R_FUNCTION, R_OTHER, R_FILE, R_FILE_OTHER, R_COVERAGE, CALL_COST = 1.0, 0.6, 0.3, 0.15, 0.2, 0.02


def parse_location_report(text: str) -> dict[str, str]:
    """The FILE / FUNCTION / OTHER PLACES fields of a locator's final message."""
    fields: dict[str, str] = {}
    for key, value in _FIELD.findall(text or ""):
        fields.setdefault(key.upper(), value.strip().strip("`"))
    return fields


def _names(text: str) -> set[str]:
    return {n for n in _NAME.findall(text.replace("::", ".")) if not n.endswith(".py")}


def _matches(names: set[str], qual: str) -> bool:
    """``Class.method`` matches itself, a dotted path ending in it, or the bare ``method``."""
    parts = qual.split(".")
    for name in names:
        given = name.split(".")
        if given[-1] != parts[-1]:
            continue
        if len(given) == 1 or len(parts) == 1 or given[-2] == parts[-2]:
            return True
    return False


def locate_reward(report: str, gold: dict[str, Any], calls: int = 0) -> dict[str, Any]:
    """Score a location report against the reference patch.

    ``gold`` is ``{"files": [paths], "functions": [{"file", "qual"}]}``: the source files the
    reference patch changes and the existing functions it changes inside them. Naming a
    changed function as FUNCTION scores 1; naming one only under OTHER PLACES 0.6; only the
    right FILE 0.3. Naming further changed functions adds up to 0.2, and each tool call
    costs 0.02, so that a short search beats a long one with the same answer.
    """
    fields = parse_location_report(report)
    if not fields:
        return {"reward": 0.0, "level": "no_report", "calls": calls}
    main = _names(fields.get("FUNCTION", ""))
    other = _names(fields.get("OTHER PLACES", ""))
    file_text = fields.get("FILE", "") + " " + fields.get("FUNCTION", "")
    functions = gold.get("functions") or []
    files = set(gold.get("files") or [])
    in_file = any(f in file_text or file_text.strip().endswith(f) for f in files)
    hit_main = [g for g in functions if _matches(main, g["qual"])]
    hit_other = [g for g in functions if _matches(other, g["qual"]) and g not in hit_main]
    if hit_main or (not functions and in_file):
        base, level = R_FUNCTION, "function"
    elif hit_other:
        base, level = R_OTHER, "function_in_other_places"
    elif in_file:
        base, level = R_FILE, "file"
    elif any(f in fields.get("OTHER PLACES", "") for f in files):
        base, level = R_FILE_OTHER, "file_in_other_places"
    else:
        base, level = 0.0, "miss"
    covered = len(hit_main) + len(hit_other)
    extra = R_COVERAGE * max(covered - 1, 0) / (len(functions) - 1) if len(functions) > 1 and base else 0.0
    reward = max(base + extra - CALL_COST * calls, 0.0) if base else 0.0
    return {"reward": round(reward, 3), "level": level, "calls": calls,
            "functions_named": covered, "functions_changed": len(functions)}  # fmt: skip


def final_report(trace: dict[str, Any]) -> tuple[str, int, list[str]]:
    """Last agent message without a tool call, number of tool calls, and the tools called."""
    report, tools = "", []
    for step in trace.get("steps", []):
        if step.get("source") != "agent":
            continue
        calls = step.get("tool_calls") or []
        tools += [c.get("function_name", "?") for c in calls]
        if not calls and (step.get("message") or "").strip():
            report = step["message"]
    return report, len(tools), tools


def overlaps_server_failure(run: dict[str, Any], failures: list[dict[str, Any]]) -> bool:
    """True if the episode was running while the model server was down (last reply before the
    failure until the restart). Runs without timestamps (older kernels) are kept."""
    start, end = run.get("started_at"), run.get("ended_at")
    if start is None or end is None:
        return False
    return any(start < f["restarted_at"] and end > f["last_reply_at"] for f in failures)


def score_locate_runs(result_dirs: Iterable[str | Path], gold_path: str | Path) -> list[dict[str, Any]]:
    """One record per locate episode in ``results/<slug>`` directories, with its reward."""
    gold = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    records = []
    for directory in map(Path, result_dirs):
        meta_path = directory / "run_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        failures = meta.get("server_failures") or []
        for line in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            run = json.loads(line)
            if overlaps_server_failure(run, failures):
                continue  # the model server was down for part of the episode: not the policy's doing
            task = run["instance_id"]
            trace_path = (directory / "eval" / run["bundle"] / f"r{run.get('rep', 0)}" / "traces"
                          / f"trace_{task}.json")  # fmt: skip
            if task not in gold or not trace_path.is_file():
                continue
            report, calls, tools = final_report(json.loads(trace_path.read_text(encoding="utf-8")))
            records.append({"task": task, "bundle": run["bundle"], "rep": run.get("rep", 0),
                            "source": directory.name, "trace": str(trace_path),
                            "agent_seconds": run.get("agent_seconds"),
                            "total_tokens": run.get("total_tokens"), "tools": tools,
                            **locate_reward(report, gold[task], calls)})  # fmt: skip
    return records


def summarise_locate(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for bundle in sorted({r["bundle"] for r in records}):
        rows = [r for r in records if r["bundle"] == bundle]
        levels: dict[str, int] = defaultdict(int)
        tools: dict[str, int] = defaultdict(int)
        for row in rows:
            levels[row["level"]] += 1
            for tool in row["tools"]:
                tools[tool] += 1
        with_signal = len({r["task"] for r in group_advantages(rows)})
        out[bundle] = {
            "episodes": len(rows), "tasks": len({r["task"] for r in rows}),
            "mean_reward": round(statistics.fmean(r["reward"] for r in rows), 3),
            "levels": dict(levels), "mean_calls": round(statistics.fmean(r["calls"] for r in rows), 1),
            "tool_calls": dict(tools),
            "mean_agent_seconds": round(statistics.fmean(r["agent_seconds"] or 0 for r in rows), 1),
            "tasks_with_reward_spread": with_signal,
        }  # fmt: skip
    return out
