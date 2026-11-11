import json

import pytest

from gda import report


def row(bundle, task, resolved, agent=100.0, patch=10, rep=0):
    return {
        "bundle": bundle, "rep": rep, "instance_id": task, "repo": "r/r", "resolved": resolved,
        "exit_code": 0, "error": None, "patch_chars": patch, "total_seconds": agent + 30,
        "agent_seconds": agent, "tool_calls": 10, "llm_calls": 12, "patch_submitted": patch > 0,
        "total_tokens": 1000,
    }  # fmt: skip


def write(tmp_path, name, rows, caps):
    d = tmp_path / name
    d.mkdir()
    (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "run_meta.json").write_text(json.dumps({"bundles": caps}))
    return d


def test_summary_pools_directories_and_counts_caps(tmp_path):
    d1 = write(tmp_path, "k1", [row("A", "t1", True), row("A", "t2", False, agent=299, patch=0)],
               {"A": {"max_time_minutes": 5}})  # fmt: skip
    d2 = write(tmp_path, "k2", [row("A", "t3", True, agent=50)], {"A": {"max_time_minutes": 5}})
    stats = report.summarize(report.load_runs([d1, d2]))["A"]
    assert (stats["attempts"], stats["resolved"], stats["non_empty_patch"]) == (3, 2, 2)
    assert stats["hit_time_cap"] == 1 and stats["median_agent_seconds"] == 100.0
    assert stats["mean_overhead_seconds"] == 30.0
    mean_total = (130 + 329 + 80) / 3
    assert stats["projected_hours_per_120_tasks"] == round(mean_total * 120 / 3600, 2)
    assert "A" in report.format_table({"A": stats})


def test_compare_is_paired_on_shared_tasks_only(tmp_path):
    rows = [
        row("A", "t1", True), row("B", "t1", True),
        row("A", "t2", True), row("B", "t2", False),
        row("A", "t3", False), row("B", "t3", True),
        row("A", "t4", True), row("B", "t4", False),
        row("A", "t5", True),  # B never ran t5
    ]  # fmt: skip
    got = report.compare(rows, "A", "B")
    assert (got["pairs"], got["both"], got["only_a"], got["only_b"], got["neither"]) == (
        4,
        1,
        2,
        1,
        0,
    )
    assert got["only_a_tasks"] == ["t2", "t4"] and got["only_b_tasks"] == ["t3"]


def test_mcnemar_exact_values():
    assert report.mcnemar_exact(0, 0) == 1.0
    assert report.mcnemar_exact(5, 5) == 1.0
    assert report.mcnemar_exact(0, 6) == pytest.approx(2 / 64)
    assert report.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)


def test_missing_runs_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        report.load_runs([tmp_path])
