"""Advantages for policy-gradient training from graded runs.

Each task is run several times with sampling; a run's advantage is its reward relative to the
other runs of the same task (the group baseline used by GRPO). Trained with the advantage as
the loss weight (``training/train_lora.py``), replies from better-than-average runs become
more likely and replies from worse runs less likely. Tasks where all runs score the same
carry no signal and are dropped.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from collections.abc import Iterable
from typing import Any


def group_advantages(
    runs: Iterable[dict[str, Any]],
    *,
    normalise: bool = True,
    clip: float = 2.0,
    negative_scale: float = 1.0,
    min_group: int = 2,
) -> list[dict[str, Any]]:
    """Add ``advantage`` to runs that have ``task`` and ``reward``; drop runs without signal.

    ``normalise`` divides by the standard deviation within the task, so easy and hard tasks
    weigh the same. ``negative_scale`` below 1 damps the push away from bad runs (0 keeps only
    better-than-average runs, which is reward-weighted imitation).
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        groups[run["task"]].append(run)
    out = []
    for group in groups.values():
        if len(group) < min_group:
            continue
        rewards = [float(r["reward"]) for r in group]
        mean, spread = statistics.fmean(rewards), statistics.pstdev(rewards)
        if spread < 1e-9:
            continue
        for run, reward in zip(group, rewards, strict=True):
            advantage = (reward - mean) / spread if normalise else reward - mean
            advantage = max(-clip, min(clip, advantage))
            if advantage < 0:
                advantage *= negative_scale
            if advantage:
                out.append({**run, "advantage": advantage})
    return out
