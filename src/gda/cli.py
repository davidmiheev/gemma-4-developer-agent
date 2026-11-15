"""``gda`` command line: validate, pack, budget, tasks-stats, splits, kernel, report, trace-stats."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import budget, kernel, limits, pack, report, reward, splits, tasks, traces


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


def _cmd_splits(args: argparse.Namespace) -> int:
    gradable = None
    if args.gradable:
        gradable = set(json.loads(Path(args.gradable).read_text())["gradable"])
    made = splits.make_splits(
        tasks.load_tasks(args.tasks_jsonl), gradable, args.dev, args.holdout, args.seed
    )
    header = f"seed={args.seed}; instance ids only, stratified by repo and gold-patch size"
    splits.write_splits(made, args.out, header)
    print({name: len(ids) for name, ids in made.items()}, "->", args.out)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    rows = report.load_runs(args.result_dirs)
    summary = report.summarize(rows)
    print(report.format_table(summary))
    names = args.compare or (list(summary) if len(summary) == 2 else None)
    if names:
        print(json.dumps(report.compare(rows, names[0], names[1]), indent=2))
    return 0


def _cmd_trace_stats(args: argparse.Namespace) -> int:
    records = traces.collect(args.result_dirs, args.tasks)
    if args.per_run:
        keys = ("bundle", "instance_id", "label", "tool_calls", "malformed", "tool_error",
                "timeouts", "compactions", "first_edit_seconds", "completion_tokens")  # fmt: skip
        for rec in records:
            print("  ".join(f"{rec.get(k)!s:>10}" if i > 2 else f"{rec.get(k)!s:<22}"
                            for i, k in enumerate(keys)))  # fmt: skip
    print(json.dumps(traces.aggregate(records), indent=2))
    return 0


def _cmd_reward(args: argparse.Namespace) -> int:
    records = traces.collect(args.result_dirs, args.tasks)
    reward.score_runs(records, args.result_dirs, reward.load_baseline(args.controls))
    by_label: dict[str, list[float]] = {}
    for rec in sorted(records, key=lambda r: (r["instance_id"], -r["reward"])):
        by_label.setdefault(rec["label"], []).append(rec["reward"])
        if args.per_run:
            print(f"{rec['instance_id']:<18}{rec['bundle']:<20}{rec['label']:<22}"
                  f"progress={rec['progress']:<6} reward={rec['reward']}")  # fmt: skip
    for name, values in sorted(by_label.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
        print(f"{name:<22} n={len(values):<3} mean={sum(values) / len(values):.3f} "
              f"min={min(values):.2f} max={max(values):.2f}")  # fmt: skip
    return 0


def _cmd_locate_score(args: argparse.Namespace) -> int:
    from . import rl

    records = rl.score_locate_runs(args.result_dirs, args.gold)
    print(json.dumps(rl.summarise_locate(records), indent=2))
    if args.per_run:
        for r in sorted(records, key=lambda r: (r["bundle"], r["task"], r["rep"])):
            print(f"{r['bundle']:16s} {r['task']:18s} r{r['rep']} {r['reward']:5.2f} "
                  f"{r['level']:26s} {r['calls']} calls")  # fmt: skip
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(r) + "\n" for r in rl.group_advantages(records))
    return 0


def _cmd_kernel(args: argparse.Namespace) -> int:
    if args.kernel_command == "status":
        print(kernel.status(args.slug, owner=args.owner))
        return 0
    if args.kernel_command == "fetch":
        print(f"outputs in {kernel.fetch(args.slug, owner=args.owner)}")
        return 0
    if args.kernel_command == "compile":
        config = kernel.compile_config(args.submission_dirs)
        out = kernel.build(args.slug, config, "cpu", owner=args.owner)
        print(f"built {out} (mode=compile, accelerator=cpu)")
        print(kernel.push(out) if args.push else f"push with: kaggle kernels push -p {out}")
        return 0
    if args.kernel_command == "train":
        runs = None
        if not args.preflight and args.max_tokens:
            # Lengths and speeds are known from an earlier run: train directly, no measuring.
            direct = ["--rank", str(args.rank), "--lr", str(args.lr), "--epochs", str(args.epochs),
                      "--max-minutes", str(args.max_minutes), "--max-tokens", str(args.max_tokens),
                      "--grad-accum", str(args.grad_accum), "--save-every", "5"]  # fmt: skip
            mode = [] if args.full_precision else ["--load-4bit"]
            runs = [{"name": "bf16" if args.full_precision else "bnb4", "args": direct + mode}]
        elif not args.preflight:
            common = ["--rank", str(args.rank), "--lr", str(args.lr), "--epochs", str(args.epochs),
                      "--max-minutes", str(args.max_minutes),
                      "--bench-lengths", *map(str, args.bench_lengths), "--auto-max-tokens"]  # fmt: skip
            # Measure 4-bit loading first, then full precision. Full precision trains unless
            # 4-bit fits longer sequences or is faster; then the last run trains in 4-bit.
            rival = "/kaggle/working/bnb4_bench/bench.json"
            runs = [
                {"name": "bnb4_bench", "args": [*common, "--load-4bit", "--bench-only"]},
                {"name": "bf16", "args": [*common, "--rival-bench", rival]
                 + (["--bench-only"] if args.bench_only else [])},
            ]  # fmt: skip
            if not args.bench_only:
                runs.append({"name": "bnb4", "args": [*common, "--load-4bit"], "fallback": True})
        for run in runs or []:
            run["args"] += args.extra_args or []
        config = kernel.train_config(runs, args.data_files, args.model, args.extra_dataset)
        accelerator = "cpu" if args.preflight else args.accelerator
        out = kernel.build(args.slug, config, accelerator, owner=args.owner)
        print(f"built {out} (mode={config['mode']}, accelerator={accelerator})")
        print(kernel.push(out) if args.push else f"push with: kaggle kernels push -p {out}")
        return 0
    task_ids = kernel.read_task_ids(args.tasks_file)
    if args.kernel_command == "controls":
        config = kernel.controls_config(task_ids, args.concurrency)
        config["task_dataset"] = args.task_dataset
    else:
        overrides = {}
        for item in args.eval_override or []:
            key, _, value = item.partition("=")
            overrides[key] = float(value)
        config = kernel.agent_config(
            args.submission_dirs,
            task_ids,
            args.repeats,
            args.max_wall_minutes,
            concurrency=args.rollout_concurrency,
            eval_overrides=overrides,
            adapter_kernels=dict(item.split("=", 1) for item in args.adapter_from or []),
            task_dataset=args.task_dataset,
        )
    out = kernel.build(args.slug, config, args.accelerator, owner=args.owner)
    n_tasks = len(task_ids) if task_ids else "all"
    print(f"built {out} (mode={config['mode']}, tasks={n_tasks}, accelerator={args.accelerator})")
    if args.push:
        print(kernel.push(out))
    else:
        print(f"push with: kaggle kernels push -p {out}")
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

    p = sub.add_parser("splits", help="write dev / holdout / train task-id lists")
    p.add_argument("tasks_jsonl")
    p.add_argument("--gradable", help="controls_summary.json; only its gradable tasks are used")
    p.add_argument("--dev", type=int, default=30)
    p.add_argument("--holdout", type=int, default=30)
    p.add_argument("--seed", default="gda-v1")
    p.add_argument("--out", default="splits")
    p.set_defaults(func=_cmd_splits)

    p = sub.add_parser("report", help="summarise and compare fetched agent runs")
    p.add_argument("result_dirs", nargs="+", help="results/<slug> directories, pooled")
    p.add_argument("--compare", nargs=2, metavar=("A", "B"), help="bundles to compare pairwise")
    p.set_defaults(func=_cmd_report)

    p = sub.add_parser("trace-stats", help="process metrics from the traces of fetched runs")
    p.add_argument("result_dirs", nargs="+")
    p.add_argument("--tasks", help="tasks.jsonl, to check whether gold-patch files were edited")
    p.add_argument("--per-run", action="store_true", help="also print one line per run")
    p.set_defaults(func=_cmd_trace_stats)

    p = sub.add_parser("reward", help="graded reward per run (for RL and ranking failures)")
    p.add_argument("result_dirs", nargs="+")
    p.add_argument("--tasks", required=True, help="tasks.jsonl")
    p.add_argument("--controls", required=True, help="controls.jsonl of a controls run")
    p.add_argument("--per-run", action="store_true")
    p.set_defaults(func=_cmd_reward)

    p = sub.add_parser("locate-score", help="reward of locate-only episodes (RL on graph tools)")
    p.add_argument("result_dirs", nargs="+")
    p.add_argument("--gold", default="data/gold_locations.json")
    p.add_argument("--per-run", action="store_true")
    p.add_argument("--out", help="write runs with a non-zero advantage as JSON lines")
    p.set_defaults(func=_cmd_locate_score)

    p = sub.add_parser("kernel", help="build, push and fetch Kaggle evaluation kernels")
    ksub = p.add_subparsers(dest="kernel_command", required=True)

    def add_build_args(kp: argparse.ArgumentParser, default_acc: str) -> None:
        kp.add_argument("--slug", required=True, help="kernel slug: lowercase letters, digits, '-'")
        kp.add_argument("--tasks-file", help="file with one instance_id per line (default: all)")
        kp.add_argument("--accelerator", choices=sorted(kernel.ACCELERATORS), default=default_acc)
        kp.add_argument("--owner", help="Kaggle user name (default: $KAGGLE_USERNAME)")
        kp.add_argument("--push", action="store_true", help="push and run on Kaggle now")
        kp.add_argument("--task-dataset", metavar="OWNER/SLUG",
                        help="take tasks from this dataset in the competition layout")  # fmt: skip

    kp = ksub.add_parser("controls", help="grade gold and empty patches, no model")
    add_build_args(kp, "cpu")
    kp.add_argument("--concurrency", type=int, default=4)
    kp = ksub.add_parser("agent", help="run submission bundles on the same tasks")
    kp.add_argument("submission_dirs", nargs="+")
    add_build_args(kp, "l4x4")
    kp.add_argument("--repeats", type=int, default=1)
    kp.add_argument("--max-wall-minutes", type=float, help="stop starting new tasks after this")
    kp.add_argument(
        "--rollout-concurrency",
        type=int,
        default=1,
        help="tasks run at once against the server (1 = like the scorer; more = cheap rollouts)",
    )
    kp.add_argument(
        "--eval-override",
        action="append",
        metavar="KEY=VALUE",
        help="override an eval_config value for every bundle, e.g. max_time_minutes=30",
    )
    kp.add_argument(
        "--adapter-from",
        action="append",
        metavar="NAME=KERNEL[:RUN]",
        help="replace adapters/NAME with the adapter a training kernel produced",
    )
    kp = ksub.add_parser("train", help="LoRA training on the full-precision 31B checkpoint")
    kp.add_argument("--slug", required=True)
    kp.add_argument("--owner")
    kp.add_argument("--push", action="store_true")
    kp.add_argument("--preflight", action="store_true", help="CPU check of inputs, no quota")
    kp.add_argument("--accelerator", choices=["l4x4", "t4x2"], default="l4x4")
    kp.add_argument("--data-files", nargs="+", default=["lora_native_resolved.jsonl"])
    kp.add_argument("--rank", type=int, default=16)
    kp.add_argument("--lr", type=float, default=1e-4)
    kp.add_argument("--epochs", type=float, default=2.0)
    kp.add_argument("--max-minutes", type=float, default=120.0, help="training time limit")
    kp.add_argument("--bench-lengths", type=int, nargs="+", default=[2048, 4096, 8192, 12288, 16384])
    kp.add_argument("--bench-only", action="store_true", help="measure fit and speed, no training")
    kp.add_argument("--max-tokens", type=int, help="train at this length without measuring first")
    kp.add_argument("--full-precision", action="store_true", help="with --max-tokens: not 4-bit")
    kp.add_argument("--grad-accum", type=int, default=4)
    kp.add_argument("--model", default=kernel.TRAIN_MODEL, help="Transformers variation of google/gemma-4")
    kp.add_argument("--extra-dataset", action="append", metavar="OWNER/SLUG",
                    help="attach this dataset too (for --data-files that are not in the public kit)")  # fmt: skip
    kp.add_argument("--extra-args", nargs=argparse.REMAINDER,
                    help="everything after this is passed to training/train_lora.py")  # fmt: skip
    kp = ksub.add_parser("compile", help="compile bundles with the official compiler (CPU, free)")
    kp.add_argument("submission_dirs", nargs="+")
    kp.add_argument("--slug", required=True)
    kp.add_argument("--owner")
    kp.add_argument("--push", action="store_true")
    for name, text in (("status", "show a kernel's run status"), ("fetch", "download outputs")):
        kp = ksub.add_parser(name, help=text)
        kp.add_argument("slug")
        kp.add_argument("--owner")
    p.set_defaults(func=_cmd_kernel)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
