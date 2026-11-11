"""Deterministic task splits for local evaluation.

``dev`` is for comparing agent variants, ``holdout`` is never used for tuning prompts or
as training data, ``train`` is what trajectories for fine-tuning may come from. Splits
are stratified by repository and gold-patch size so each one has the same mix of easy
single-file fixes and multi-file changes.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from . import tasks as tasks_mod

SPLIT_NAMES = ("dev", "holdout", "train")


def size_bucket(task: dict[str, Any]) -> str:
    files = len(tasks_mod.patch_files(task["patch"]))
    if files > 1:
        return "multi"
    return "small" if tasks_mod.changed_lines(task["patch"]) <= 12 else "large"


def _order_key(seed: str, instance_id: str) -> str:
    return hashlib.sha256(f"{seed}:{instance_id}".encode()).hexdigest()


def make_splits(
    all_tasks: list[dict[str, Any]],
    gradable: set[str] | None = None,
    dev: int = 30,
    holdout: int = 30,
    seed: str = "gda-v1",
) -> dict[str, list[str]]:
    """Assign every gradable task to exactly one split.

    Tasks are grouped by (repo, size bucket), shuffled by a hash of the seed, and dealt out
    so that dev and holdout each receive their proportional share of every group.
    """
    pool = [t for t in all_tasks if gradable is None or t["instance_id"] in gradable]
    if dev + holdout > len(pool):
        raise ValueError(f"dev + holdout = {dev + holdout} exceeds the {len(pool)} usable tasks")
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for task in pool:
        strata[(task["repo"], size_bucket(task))].append(task["instance_id"])

    # Largest-remainder apportionment of each split's quota over the strata.
    def apportion(quota: int, sizes: dict[tuple[str, str], int]) -> dict[tuple[str, str], int]:
        total = sum(sizes.values())
        if quota <= 0 or total == 0:
            return dict.fromkeys(sizes, 0)
        exact = {k: quota * n / total for k, n in sizes.items()}
        got = {k: min(int(v), sizes[k]) for k, v in exact.items()}
        by_remainder = sorted(sizes, key=lambda k: (-(exact[k] - int(exact[k])), k))
        for key in by_remainder * 2:
            if sum(got.values()) >= quota:
                break
            if got[key] < sizes[key]:
                got[key] += 1
        return got

    sizes = {k: len(v) for k, v in strata.items()}
    dev_quota = apportion(dev, sizes)
    holdout_quota = apportion(holdout, {k: sizes[k] - dev_quota[k] for k in sizes})
    result: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    for key in sorted(strata):
        ordered = sorted(strata[key], key=lambda i: _order_key(seed, i))
        a, b = dev_quota[key], dev_quota[key] + holdout_quota[key]
        result["dev"] += ordered[:a]
        result["holdout"] += ordered[a:b]
        result["train"] += ordered[b:]
    return {name: sorted(ids) for name, ids in result.items()}


def write_splits(splits: dict[str, list[str]], out_dir: str | Path, header: str = "") -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        lines = [f"# {header}"] if header else []
        (out / f"{name}.txt").write_text("\n".join([*lines, *ids]) + "\n", encoding="utf-8")
