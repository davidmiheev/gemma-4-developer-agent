from gda import reward


def test_parse_pytest_summary():
    text = "FAILED tests/a.py::t - x\n3 failed, 171 passed in 0.47s\n\nSTDERR:\n"
    assert reward.parse_pytest_summary(text) == {"failed": 3, "passed": 171, "error": 0}
    assert reward.parse_pytest_summary("2 errors in 1.2s")["error"] == 2
    assert reward.parse_pytest_summary("no summary here") is None


def test_progress_counts_regressions_against_the_run():
    assert reward.test_progress(4, {"failed": 1, "passed": 9, "error": 0}) == 0.75
    assert reward.test_progress(2, {"failed": 5, "passed": 0, "error": 0}) == 0.0
    assert reward.test_progress(None, {"failed": 0, "passed": 1, "error": 0}) == 0.0


def test_solved_always_beats_failed():
    best_failure = reward.reward(
        {"resolved": False, "source_edit": True, "gold_edited": True, "malformed": 0}, progress=1.0
    )
    worst_solve = reward.reward({"resolved": True, "tool_calls": 28, "malformed": 9})
    assert best_failure == reward.MAX_PARTIAL < worst_solve
    assert reward.reward({"resolved": True, "tool_calls": 7}) > reward.reward(
        {"resolved": True, "tool_calls": 28}
    )


def test_scratch_only_patch_earns_nothing():
    rec = {"resolved": False, "source_edit": False, "gold_edited": False}
    assert reward.reward(rec, progress=0.5) == 0.0
