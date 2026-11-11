from collections import Counter

import pytest

from gda import splits


def fake_tasks():
    out = []
    for repo, count in (("a/a", 40), ("b/b", 25), ("c/c", 6)):
        for i in range(count):
            lines = "".join(f"+x{j}\n" for j in range(3 if i % 3 else 40))
            patch = f"--- a/f{i}.py\n+++ b/f{i}.py\n@@ -1 +1 @@\n{lines}"
            if i % 5 == 0:
                patch += f"--- a/g{i}.py\n+++ b/g{i}.py\n@@ -1 +1 @@\n+y\n"
            out.append({"instance_id": f"{repo[0]}_{i}", "repo": repo, "patch": patch})
    return out


def test_splits_partition_and_are_stratified():
    tasks = fake_tasks()
    made = splits.make_splits(tasks, dev=20, holdout=20)
    ids = [i for name in splits.SPLIT_NAMES for i in made[name]]
    assert sorted(ids) == sorted(t["instance_id"] for t in tasks)
    assert len(made["dev"]) == 20 and len(made["holdout"]) == 20
    repo_of = {t["instance_id"]: t["repo"] for t in tasks}
    for name in ("dev", "holdout"):
        counts = Counter(repo_of[i] for i in made[name])
        assert counts["a/a"] in (11, 12) and counts["b/b"] in (7, 8) and counts["c/c"] in (1, 2)


def test_splits_are_deterministic_and_seeded():
    tasks = fake_tasks()
    assert splits.make_splits(tasks, dev=10, holdout=10) == splits.make_splits(
        list(reversed(tasks)), dev=10, holdout=10
    )
    assert splits.make_splits(tasks, dev=10, holdout=10, seed="other") != splits.make_splits(
        tasks, dev=10, holdout=10
    )


def test_ungradable_tasks_are_left_out():
    tasks = fake_tasks()
    gradable = {t["instance_id"] for t in tasks} - {"a_0", "b_1"}
    made = splits.make_splits(tasks, gradable, dev=10, holdout=10)
    assert not {"a_0", "b_1"} & {i for ids in made.values() for i in ids}
    with pytest.raises(ValueError, match="exceeds"):
        splits.make_splits(tasks, gradable, dev=40, holdout=40)


def test_size_bucket():
    one = {"patch": "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n+a\n"}
    assert splits.size_bucket(one) == "small"
    assert splits.size_bucket({"patch": one["patch"] + "+b\n" * 20}) == "large"
    assert splits.size_bucket({"patch": one["patch"] + "--- a/y.py\n+++ b/y.py\n+c\n"}) == "multi"
