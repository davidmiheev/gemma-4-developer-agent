"""Worst-case wall-clock estimate for a scored run.

A run that exceeds the 12 hour limit gets no score at all, so the per-task cap
has to be chosen against the worst case (every task runs into its cap).
"""

from __future__ import annotations

from dataclasses import dataclass

from . import limits


@dataclass(frozen=True)
class BudgetEstimate:
    n_tasks: int
    max_time_minutes: float
    overhead_minutes: float
    startup_minutes: float
    limit_hours: float

    @property
    def worst_case_hours(self) -> float:
        per_task = self.max_time_minutes + self.overhead_minutes
        return (self.startup_minutes + self.n_tasks * per_task) / 60.0

    @property
    def margin_hours(self) -> float:
        return self.limit_hours - self.worst_case_hours

    @property
    def max_safe_tasks(self) -> int:
        """Largest task count that still fits in the limit at this cap."""
        per_task = self.max_time_minutes + self.overhead_minutes
        return int((self.limit_hours * 60.0 - self.startup_minutes) // per_task)

    def describe(self) -> str:
        return (
            f"{self.n_tasks} tasks x ({self.max_time_minutes:g} + {self.overhead_minutes:g}) min "
            f"+ {self.startup_minutes:g} min startup = {self.worst_case_hours:.2f} h worst case "
            f"(limit {self.limit_hours:g} h, margin {self.margin_hours:+.2f} h, "
            f"fits up to {self.max_safe_tasks} tasks)"
        )


def estimate(
    max_time_minutes: float,
    n_tasks: int = limits.EXPECTED_TEST_TASKS,
    overhead_minutes: float = limits.PER_TASK_OVERHEAD_MINUTES,
    startup_minutes: float = limits.STARTUP_MINUTES,
    limit_hours: float = limits.RUN_LIMIT_HOURS,
) -> BudgetEstimate:
    return BudgetEstimate(n_tasks, max_time_minutes, overhead_minutes, startup_minutes, limit_hours)
