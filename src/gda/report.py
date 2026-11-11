"""Summarise and compare agent runs produced by the evaluation kernel.

Input is one or more result directories (``gda kernel fetch``), each with a ``runs.jsonl``
written by kaggle/eval_kernel.py: one row per (bundle, repeat, task). Rows from several
kernels are pooled, so a split can be run in chunks.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import limits


def load_runs(result_dirs: list[str | Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for directory in result_dirs:
        path = Path(directory) / "runs.jsonl"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; is this an agent-mode result directory?")
        caps = {}
        meta_path = Path(directory) / "run_meta.json"
        if meta_path.is_file():
            caps = json.loads(meta_path.read_text()).get("bundles", {})
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                row["source"] = Path(directory).name
                row["cap_minutes"] = caps.get(row["bundle"], {}).get("max_time_minutes")
                rows.append(row)
    return rows


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 1) if values else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-bundle aggregates. Every attempt counts, including errored ones."""
    by_bundle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_bundle[row["bundle"]].append(row)
    out: dict[str, dict[str, Any]] = {}
    for bundle, items in sorted(by_bundle.items()):
        n = len(items)
        agent = [r["agent_seconds"] for r in items]
        total = [r["total_seconds"] for r in items]
        cap = items[0].get("cap_minutes")
        # An attempt "hit the cap" when the agent loop used all but the last few seconds.
        capped = sum(1 for r in items if cap and r["agent_seconds"] >= cap * 60 - 5)
        mean_total = statistics.fmean(total)
        out[bundle] = {
            "attempts": n,
            "tasks": len({r["instance_id"] for r in items}),
            "resolved": sum(bool(r["resolved"]) for r in items),
            "resolved_rate": round(sum(bool(r["resolved"]) for r in items) / n, 3),
            "non_empty_patch": sum(r["patch_chars"] > 0 for r in items),
            "submitted": sum(bool(r["patch_submitted"]) for r in items),
            "errors": sum(r.get("error") is not None for r in items),
            "hit_time_cap": capped,
            "median_agent_seconds": _median(agent),
            "mean_agent_seconds": round(statistics.fmean(agent), 1),
            "mean_overhead_seconds": round(mean_total - statistics.fmean(agent), 1),
            "median_tool_calls": _median([r["tool_calls"] for r in items]),
            "median_llm_calls": _median([r["llm_calls"] for r in items]),
            "mean_tokens": round(statistics.fmean([r.get("total_tokens", 0) for r in items])),
            # Agent time plus per-task overhead as the scorer counts it, without startup.
            "projected_hours_per_120_tasks": round(
                mean_total * limits.EXPECTED_TEST_TASKS / 3600, 2
            ),
        }
    return out


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value for paired pass/fail outcomes."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(rows: list[dict[str, Any]], a: str, b: str) -> dict[str, Any]:
    """Paired comparison of two bundles on the (task, repeat) pairs both of them ran."""
    index: dict[str, dict[tuple[str, int], dict[str, Any]]] = {a: {}, b: {}}
    for row in rows:
        if row["bundle"] in index:
            index[row["bundle"]][(row["instance_id"], row.get("rep", 0))] = row
    shared = sorted(set(index[a]) & set(index[b]))
    cells = {"both": [], "only_a": [], "only_b": [], "neither": []}
    for key in shared:
        ra, rb = bool(index[a][key]["resolved"]), bool(index[b][key]["resolved"])
        name = "both" if ra and rb else "only_a" if ra else "only_b" if rb else "neither"
        cells[name].append(key[0])
    return {
        "a": a,
        "b": b,
        "pairs": len(shared),
        "both": len(cells["both"]),
        "only_a": len(cells["only_a"]),
        "only_b": len(cells["only_b"]),
        "neither": len(cells["neither"]),
        "mcnemar_p": round(mcnemar_exact(len(cells["only_a"]), len(cells["only_b"])), 3),
        "only_a_tasks": sorted(cells["only_a"]),
        "only_b_tasks": sorted(cells["only_b"]),
    }


def format_table(summary: dict[str, dict[str, Any]]) -> str:
    columns = [
        ("attempts", "runs"),
        ("resolved", "solved"),
        ("resolved_rate", "rate"),
        ("non_empty_patch", "patch>0"),
        ("submitted", "submit"),
        ("hit_time_cap", "capped"),
        ("errors", "errors"),
        ("median_agent_seconds", "med s"),
        ("mean_overhead_seconds", "ovh s"),
        ("median_tool_calls", "tools"),
        ("median_llm_calls", "llm"),
        ("mean_tokens", "tokens"),
        ("projected_hours_per_120_tasks", "h/120"),
    ]
    width = max([len("bundle"), *map(len, summary)])
    lines = ["  ".join(["bundle".ljust(width), *(label.rjust(7) for _, label in columns)])]
    for bundle, stats in summary.items():
        cells = [str(stats[key]).rjust(7) for key, _ in columns]
        lines.append("  ".join([bundle.ljust(width), *cells]))
    return "\n".join(lines)
