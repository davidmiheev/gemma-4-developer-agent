import json

from gda import traces


def step(i, t, name=None, args=None, obs=None, prompt=1000, message="", event="thinking"):
    s = {"step_id": i, "source": "agent", "message": message,
         "metrics": {"prompt_tokens": prompt, "completion_tokens": 50},
         "extra": {"elapsed_s": t, "event_type": event}}  # fmt: skip
    if name:
        s["tool_calls"] = [
            {"tool_call_id": f"c{i}", "function_name": name, "arguments": args or {}}
        ]
        s["observation"] = {"content": json.dumps(obs if obs is not None else {"status": "ok"})}
    return s


def make_trace(steps):
    head = [
        {"step_id": 1, "source": "system", "message": "sys", "extra": {"elapsed_s": 10.0}},
        {"step_id": 2, "source": "user", "message": "task", "extra": {"elapsed_s": 10.0}},
    ]
    return {
        "steps": head + steps,
        "final_metrics": {"total_prompt_tokens": 9, "total_completion_tokens": 7},
    }


ADK_ERROR = {
    "error": "Invoking `edit_file()` failed as the following mandatory input parameters are not present:\nold_string"
}


def test_classify_call():
    ok = {"status": "ok"}
    assert traces.classify_call("read_file", {"filepath": "a.py"}, ok) == "ok"
    assert (
        traces.classify_call("edit_file", {"filepath": "a.py", "new_string": "x"}, ADK_ERROR)
        == "malformed"
    )
    swallowed = {"filepath": "src/m.py`,start_line:184,end_line:250"}
    assert (
        traces.classify_call(
            "read_file", swallowed, {"status": "error", "error_type": "FileReadError"}
        )
        == "malformed"
    )
    assert traces.classify_call("edit_file", {"filepath": "a.py", "x\n if": "y"}, ok) == "malformed"
    assert (
        traces.classify_call(
            "run_command", {"command": "x"}, {"status": "error", "error_type": "TimeoutExceeded"}
        )
        == "timeout"
    )
    assert (
        traces.classify_call(
            "run_command", {"command": "x"}, {"status": "error", "error_type": "CommandError"}
        )
        == "command_nonzero"
    )
    assert (
        traces.classify_call(
            "write_file",
            {"filepath": "/tmp/x", "content": ""},
            {"status": "error", "error_type": "FileWriteError"},
        )
        == "tool_error"
    )
    assert traces.classify_call("web_search", {}, ok) == "unknown_tool"
    # A command that merely mentions parameter-like text is not malformed.
    assert traces.classify_call("run_command", {"command": 'grep -n "x", filepath: y'}, ok) == "ok"


def test_analyze_trace_counts_events():
    trace = make_trace([
        step(3, 12.0, "run_command", {"command": "grep -n foo pkg/core.py"}),
        step(4, 15.0, "edit_file", {"filepath": "pkg/core.py", "new_string": "x"}, ADK_ERROR),
        step(5, 105.0, "run_command", {"command": "pytest t.py"}, {"status": "error", "error_type": "TimeoutExceeded"}, prompt=15000),
        step(6, 130.0, "edit_file", {"filepath": "tests/test_core.py", "old_string": "a", "new_string": "b"}, prompt=3000),
        step(7, 140.0, "edit_file", {"filepath": "/workspace/pkg/core.py", "old_string": "a", "new_string": "b"}, prompt=3200),
        step(8, 141.0, prompt=3300, message='<|tool_call>call,edit_file{filepath:<|"|>x<|"|>}<tool_call|>', event="final"),
        {"step_id": 9, "source": "user", "message": "continue", "extra": {"elapsed_s": 141.0, "event_type": "continuation_nudge"}},
        step(10, 150.0, "submit_patch", prompt=3400),
        step(11, 152.0, "run_command", {"command": "rm x"}, prompt=3500),
    ])  # fmt: skip
    got = traces.analyze_trace(trace, {"pkg/core.py"})
    assert got["tool_calls"] == 7 and got["malformed"] == 1 and got["timeouts"] == 1
    assert got["timeout_seconds"] == 25.0  # the gap before the step after the timed-out call
    assert got["compactions"] == 1 and got["max_prompt_tokens"] == 15000
    assert got["unparsed_tool_calls"] == 1 and got["nudges"] == 1
    assert got["edited_files"] == ["pkg/core.py"]  # the test file edit does not count
    assert got["first_edit_seconds"] == 130.0 and got["first_edit_call"] == 5
    assert got["first_gold_edit_seconds"] == 130.0
    assert got["submitted"] and got["calls_after_submit"] == 1
    assert got["gold_referenced"] and got["gold_edited"]
    assert traces.analyze_trace(trace, {"pkg/other.py"})["gold_edited"] is False
    assert traces.analyze_trace(trace)["gold_edited"] is None


def test_labels():
    assert traces.label(True, 10, True) == "resolved"
    assert traces.label(False, 0, False) == "no_patch"
    assert traces.label(False, 10, False) == "wrong_file"
    assert traces.label(False, 10, True) == "right_file_wrong_fix"
    assert traces.label(False, 10, None) == "unresolved"
    assert traces.label(False, 10, False, source_edit=False) == "scratch_only"


def test_patch_summary_separates_scratch_files():
    patch = (
        "diff --git a/repro.py b/repro.py\nnew file mode 100644\n--- /dev/null\n+++ b/repro.py\n"
        "@@ -0,0 +1 @@\n+print(1)\n"
        "diff --git a/pkg/a.py b/pkg/a.py\n--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1 +1 @@\n-x\n+y\n"
    )
    both = traces.patch_summary(patch, {"pkg/a.py"})
    assert both["patch_files"] == ["pkg/a.py", "repro.py"]
    assert both["scratch_files"] == ["repro.py"] and both["source_edit"]
    only = traces.patch_summary(patch.split("diff --git a/pkg")[0], {"pkg/a.py"})
    assert only["scratch_files"] == ["repro.py"] and not only["source_edit"]
    new_gold = traces.patch_summary(patch.split("diff --git a/pkg")[0], {"repro.py"})
    assert new_gold["scratch_files"] == [] and new_gold["source_edit"]


def test_collect_and_aggregate(tmp_path):
    result = tmp_path / "k1"
    tdir = result / "eval" / "A" / "r0" / "traces"
    tdir.mkdir(parents=True)
    trace = make_trace(
        [
            step(
                3,
                20.0,
                "edit_file",
                {"filepath": "pkg/core.py", "old_string": "a", "new_string": "b"},
            )
        ]
    )
    (tdir / "trace_t1.json").write_text(json.dumps(trace))
    rows = [
        {"bundle": "A", "rep": 0, "instance_id": "t1", "resolved": False, "patch_chars": 5},
        {"bundle": "A", "rep": 0, "instance_id": "t2", "resolved": False, "patch_chars": 0},
    ]
    (result / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    tasks = tmp_path / "tasks.jsonl"
    tasks.write_text(
        json.dumps({"instance_id": "t1", "patch": "--- a/pkg/core.py\n+++ b/pkg/core.py\n+x\n"})
        + "\n"
    )
    records = traces.collect([result], tasks)
    assert [r["label"] for r in records] == ["right_file_wrong_fix", "no_patch"]
    agg = traces.aggregate(records)["A"]
    assert (
        agg["runs"] == 1
        and agg["gold_file_edited"] == "1/1"
        and agg["median_first_edit_seconds"] == 10.0
    )
