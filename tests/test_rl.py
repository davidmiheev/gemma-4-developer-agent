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
