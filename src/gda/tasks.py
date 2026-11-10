"""Load ``tasks.jsonl`` and describe the public development set."""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

_PATCH_FILE = re.compile(r"^\+\+\+ (?:b/)?(\S+)", flags=re.MULTILINE)


def load_tasks(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def patch_files(patch: str) -> list[str]:
    """Files touched by a unified diff (the dataset uses bare ``---``/``+++`` headers)."""
    return sorted(set(_PATCH_FILE.findall(patch)) - {"/dev/null"})


def changed_lines(patch: str) -> int:
    return sum(
        1
        for line in patch.splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
    )


def _quantile(values: list[int], q: float) -> int:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def stats(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    n_files = [len(patch_files(t["patch"])) for t in tasks]
    lines = [changed_lines(t["patch"]) for t in tasks]
    statement = [len(t["problem_statement"]) for t in tasks]
    return {
        "tasks": len(tasks),
        "repos": dict(Counter(t["repo"] for t in tasks).most_common()),
        "created_year": dict(sorted(Counter(t["created_at"][:4] for t in tasks).items())),
        "gold_patch_files": {
            "one": sum(n == 1 for n in n_files),
            "two": sum(n == 2 for n in n_files),
            "three_or_more": sum(n >= 3 for n in n_files),
            "max": max(n_files),
        },
        "gold_changed_lines": {
            "median": statistics.median(lines),
            "p75": _quantile(lines, 0.75),
            "p90": _quantile(lines, 0.90),
            "max": max(lines),
        },
        "problem_statement_chars": {
            "p10": _quantile(statement, 0.10),
            "median": statistics.median(statement),
            "p90": _quantile(statement, 0.90),
            "under_200": sum(c < 200 for c in statement),
        },
        "with_hints": sum(bool((t.get("hints_text") or "").strip()) for t in tasks),
    }
