"""``gda`` command line: validate, pack, budget, tasks-stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import budget, limits, pack, tasks


def _print_report(report: pack.Report) -> None:
    for msg in report.errors:
        print(f"ERROR   {msg}")
    for msg in report.warnings:
        print(f"WARNING {msg}")
    print(json.dumps(report.summary(), indent=2))
    print("OK" if report.ok else f"FAILED ({len(report.errors)} error(s))")


def _cmd_validate(args: argparse.Namespace) -> int:
    report = pack.validate(args.submission_dir, n_tasks=args.tasks)
    _print_report(report)
    return 0 if report.ok else 1


def _cmd_pack(args: argparse.Namespace) -> int:
    out_dir = args.out or Path("dist") / Path(args.submission_dir).resolve().name
    report, zip_path = pack.pack(args.submission_dir, out_dir, n_tasks=args.tasks)
    _print_report(report)
    if zip_path is None:
        return 1
    print(f"wrote {zip_path} ({zip_path.stat().st_size / 1024**2:.2f} MiB) and manifest.json")
    return 0


def _cmd_budget(args: argparse.Namespace) -> int:
    est = budget.estimate(
        args.max_time_minutes,
        n_tasks=args.tasks,
        overhead_minutes=args.overhead_minutes,
        startup_minutes=args.startup_minutes,
    )
    print(est.describe())
    return 0 if est.margin_hours >= 0 else 1


def _cmd_tasks_stats(args: argparse.Namespace) -> int:
    print(json.dumps(tasks.stats(tasks.load_tasks(args.tasks_jsonl)), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gda", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_tasks_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--tasks",
            type=int,
            default=limits.EXPECTED_TEST_TASKS,
            help="hidden test task count to budget for (default: %(default)s)",
        )

    p = sub.add_parser("validate", help="check a submission directory offline")
    p.add_argument("submission_dir")
    add_tasks_arg(p)
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("pack", help="validate, then write submission.zip + manifest.json")
    p.add_argument("submission_dir")
    p.add_argument("-o", "--out", type=Path, help="output directory (default: dist/<name>)")
    add_tasks_arg(p)
    p.set_defaults(func=_cmd_pack)

    p = sub.add_parser("budget", help="worst-case run time for a per-task time cap")
    p.add_argument("max_time_minutes", type=float)
    add_tasks_arg(p)
    p.add_argument("--overhead-minutes", type=float, default=limits.PER_TASK_OVERHEAD_MINUTES)
    p.add_argument("--startup-minutes", type=float, default=limits.STARTUP_MINUTES)
    p.set_defaults(func=_cmd_budget)

    p = sub.add_parser("tasks-stats", help="describe a tasks.jsonl file")
    p.add_argument("tasks_jsonl")
    p.set_defaults(func=_cmd_tasks_stats)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
