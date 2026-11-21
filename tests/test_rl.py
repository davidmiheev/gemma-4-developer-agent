from gda import rl
from gda.rl import group_advantages


def runs(*rewards, task="t"):
    return [{"task": task, "reward": r, "id": i} for i, r in enumerate(rewards)]


def test_advantage_is_relative_to_the_task_group():
    out = group_advantages(runs(1.0, 0.0, 0.0, 0.0), normalise=False)
    assert [round(r["advantage"], 2) for r in out] == [0.75, -0.25, -0.25, -0.25]


def test_groups_without_signal_are_dropped():
    assert group_advantages(runs(0.0, 0.0, 0.0) + runs(1.0, task="single")) == []


def test_normalised_clipped_and_one_sided():
    out = group_advantages(runs(1.0, *[0.0] * 9), clip=2.0, negative_scale=0.0)
    assert len(out) == 1 and out[0]["advantage"] == 2.0  # 3 standard deviations, clipped


GOLD = {"files": ["src/pkg/sessions.py"],
        "functions": [{"file": "src/pkg/sessions.py", "qual": "Session.send"},
                      {"file": "src/pkg/sessions.py", "qual": "Session.rebuild_auth"}]}  # fmt: skip


def report(function, other="none", file="src/pkg/sessions.py"):
    return f"FILE: {file}\nFUNCTION: {function}\nOTHER PLACES: {other}\nROOT CAUSE: x\nCHANGE: y"


def test_locate_reward_levels():
    from gda.rl import locate_reward

    assert locate_reward(report("Session.send (line 40)"), GOLD)["reward"] == 1.0
    assert locate_reward(report("`send`, line 40"), GOLD)["level"] == "function"
    assert locate_reward(report("Adapter.send"), GOLD)["level"] == "file"  # other class
    assert locate_reward(report("get", "sessions.py: Session.rebuild_auth"), GOLD)["reward"] == 0.6
    assert locate_reward(report("get", file="src/pkg/api.py"), GOLD)["reward"] == 0.0
    assert locate_reward("I could not find it.", GOLD)["level"] == "no_report"


def test_locate_reward_prefers_complete_and_short():
    from gda.rl import locate_reward

    both = locate_reward(report("Session.send", "src/pkg/sessions.py: rebuild_auth"), GOLD, calls=3)
    one = locate_reward(report("Session.send"), GOLD, calls=3)
    slow = locate_reward(report("Session.send"), GOLD, calls=8)
    assert both["reward"] > one["reward"] > slow["reward"] > 0.8


def test_final_report_and_tools_from_trace():
    from gda.rl import final_report

    trace = {"steps": [
        {"source": "user", "message": "issue"},
        {"source": "agent", "message": "thinking", "tool_calls": [{"function_name": "run_skill_script"}]},
        {"source": "agent", "message": "FILE: a.py\\nFUNCTION: f"},
    ]}  # fmt: skip
    assert final_report(trace) == ("FILE: a.py\\nFUNCTION: f", 1, ["run_skill_script"])


def test_skill_copy_of_cg_is_current():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    source = (root / "tools" / "cg.py").read_text()
    for copy in root.glob("experiments/*/skills/cg/scripts/cg.py"):
        assert copy.read_text() == source, f"{copy} differs from tools/cg.py: copy it again"


def test_cg_run_lists_executed_functions(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text(
        "def outer(x):\n    return inner(x)\n\n\ndef inner(x):\n    return 1 // x\n")
    script = Path(__file__).resolve().parents[1] / "tools" / "cg.py"
    done = subprocess.run([sys.executable, str(script), "run", "-c", "import pkg; pkg.outer(0)"],
                          capture_output=True, text=True, env={"CG_ROOT": str(tmp_path), "PATH": ""},
                          cwd=tmp_path, check=False)  # fmt: skip
    assert "ZeroDivisionError" in done.stdout
    assert "pkg/__init__.py:5  inner" in done.stdout
    assert done.stdout.index("outer") < done.stdout.rindex("inner")


def test_cg_check_reports_only_new_problems(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "tools" / "cg.py"
    (tmp_path / "m.py").write_text("import os\n\n\ndef f(x):\n    return x\n")
    git = ["git", "-c", "user.email=a@b", "-c", "user.name=a", "-c", "commit.gpgsign=false"]
    subprocess.run([*git, "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run([*git, "add", "."], cwd=tmp_path, check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], cwd=tmp_path, check=True)
    env = {**os.environ, "CG_ROOT": str(tmp_path), "CG_CALLS": "0"}

    def check():
        return subprocess.run([sys.executable, str(script), "check"], cwd=tmp_path, env=env,
                              capture_output=True, text=True, check=False).stdout  # fmt: skip

    assert "no edited Python files" in check()
    (tmp_path / "m.py").write_text("import os\n\n\ndef f(x):\n    return x + y\n")
    out = check()
    if (script.parent / "cg_vendor.txt").exists():  # bundle built: undefined name is caught
        assert "m.py:5  undefined name 'y'" in out and "os" not in out
    (tmp_path / "m.py").write_text("def f(x:\n    return x\n")
    assert "syntax error" in check()


def test_episodes_overlapping_a_server_failure_are_left_out():
    failure = [{"last_reply_at": 100.0, "restarted_at": 600.0}]
    assert rl.overlaps_server_failure({"started_at": 50.0, "ended_at": 410.0}, failure)
    assert rl.overlaps_server_failure({"started_at": 300.0, "ended_at": 700.0}, failure)
    assert not rl.overlaps_server_failure({"started_at": 10.0, "ended_at": 90.0}, failure)
    assert not rl.overlaps_server_failure({"started_at": 610.0, "ended_at": 900.0}, failure)
    assert not rl.overlaps_server_failure({"instance_id": "old kernel, no times"}, failure)
