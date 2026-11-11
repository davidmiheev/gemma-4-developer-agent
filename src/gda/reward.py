"""Graded reward for one agent run, for RL and for ranking failed runs.

A solved run always scores at least 1.0. A failed run scores at most ``MAX_PARTIAL``, built
from signals the agent cannot observe or cheaply fake: how many of the hidden tests that
fail without a patch now pass, whether a file of the reference fix was edited, and whether
the patch contains a real source change. Malformed tool calls cost a little.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

W_TESTS = 0.4
W_GOLD_FILE = 0.1
W_SOURCE_EDIT = 0.05
MAX_PARTIAL = W_TESTS + W_GOLD_FILE + W_SOURCE_EDIT
W_EFFICIENCY = 0.1
MALFORMED_COST = 0.02
MALFORMED_CAP = 0.1

_COUNT = re.compile(r"(\d+) (failed|passed|errors?)\b")


def parse_pytest_summary(text: str) -> dict[str, int] | None:
    """Counts from the last pytest summary line (``3 failed, 171 passed in 0.47s``)."""
    for line in reversed(text.splitlines()):
        if " in " in line and _COUNT.search(line):
            counts = {"failed": 0, "passed": 0, "error": 0}
            for number, kind in _COUNT.findall(line):
                counts[kind.rstrip("s") if kind.startswith("error") else kind] += int(number)
            return counts
    return None


def load_baseline(controls_jsonl: str | Path) -> dict[str, int]:
    """Failing-test count per task with no patch applied, from a controls run."""
    baseline: dict[str, int] = {}
    for line in Path(controls_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") != "empty":
            continue
        counts = parse_pytest_summary(row.get("test_output_tail") or "")
        if counts and counts["failed"] + counts["error"] > 0:
            baseline[row["instance_id"]] = counts["failed"] + counts["error"]
    return baseline


def test_progress(base_failed: int | None, now: dict[str, int] | None) -> float:
    """Share of the tests failing without a patch that no longer fail; 0 when unknown.

    A regression in a previously passing test counts against the run, because the number of
    failures is compared as a whole.
    """
    if not base_failed or now is None:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (now["failed"] + now["error"]) / base_failed))


def reward(record: dict[str, Any], progress: float = 0.0, max_tool_calls: int = 28) -> float:
    """Reward of one run record as produced by ``traces.collect``."""
    penalty = min(MALFORMED_CAP, MALFORMED_COST * record.get("malformed", 0))
    if record.get("resolved"):
        used = min(1.0, record.get("tool_calls", max_tool_calls) / max(max_tool_calls, 1))
        return round(1.0 + W_EFFICIENCY * (1.0 - used) - penalty, 4)
    source_edit = bool(record.get("source_edit"))
    value = (
        W_TESTS * progress * source_edit
        + W_GOLD_FILE * bool(record.get("gold_edited")) * source_edit
        + W_SOURCE_EDIT * source_edit
    )
    return round(max(0.0, value - penalty), 4)


def score_runs(
    records: list[dict[str, Any]], result_dirs: list[str | Path], baseline: dict[str, int]
) -> list[dict[str, Any]]:
    """Attach ``progress`` and ``reward`` to run records, reading each run's test output."""
    roots = {Path(d).name: Path(d) for d in result_dirs}
    for rec in records:
        out = (
            roots[rec["source"]] / "eval" / rec["bundle"] / f"r{rec.get('rep', 0)}"
            / "test_outputs" / f"{rec['instance_id']}.log"
        )  # fmt: skip
        now = parse_pytest_summary(out.read_text(errors="replace")) if out.is_file() else None
        rec["progress"] = round(test_progress(baseline.get(rec["instance_id"]), now), 3)
        rec["reward"] = reward(rec, rec["progress"])
    return records
