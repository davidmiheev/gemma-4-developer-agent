"""Offline measurement of tools/cg.py on task snapshots, with hindsight from the reference patch.

For every task with an unpacked snapshot under data/snapshots/<task>/ :
  locate     rank of the first function / file the reference patch changes, for the issue text
  expand     with one changed function known, do its graph neighbours contain another one?
  tests      does `tests` name a test file that the hidden test patch touches?
  callers    does the changed function have at least one resolved caller?

    python scripts/cg_probe.py [--split splits/train.txt] [--set name=5 smooth=0 ...]

``--set`` overrides ranking weights (cg.RANK) to compare variants; tune on the train split.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import cg

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)


def patch_ranges(patch: str) -> dict[str, list[tuple[int, int]]]:
    """file -> changed line ranges in the old file (context lines excluded)."""
    out: dict[str, list[tuple[int, int]]] = {}
    current = None
    old = 0
    for line in patch.splitlines():
        if line.startswith("--- "):
            continue
        if line.startswith("+++ "):
            current = line[4:].strip().removeprefix("b/")
            out.setdefault(current, [])
        elif line.startswith("@@"):
            old = int(HUNK.match(line).group(1))
        elif current is not None:
            if line.startswith("-"):
                out[current].append((old, old))
                old += 1
            elif line.startswith("+"):
                out[current].append((max(old - 1, 1), old))  # an insertion sits between two lines
            else:
                old += 1
    return out


def gold_symbols(index: cg.Index, ranges: dict[str, list[tuple[int, int]]]) -> set[str]:
    gold = set()
    for rel, spans in ranges.items():
        inside = [(sid, sym) for sid, sym in index.symbols.items()
                  if sym["file"] == rel and sym["kind"] == "function"]  # fmt: skip
        for lo, hi in spans:
            hits = [(sym["end"] - sym["line"], sid) for sid, sym in inside
                    if sym.get("start", sym["line"]) <= hi and lo <= sym["end"]]  # fmt: skip
            if hits:
                gold.add(min(hits)[1])  # innermost function
    return gold


def main(argv: list[str]) -> int:
    tasks_path = ROOT / "data/competition/tasks.jsonl"
    snaps = ROOT / "data/snapshots"
    only = None
    quiet = "--quiet" in argv
    if "--split" in argv:
        split = Path(argv[argv.index("--split") + 1]).read_text().split("\n")
        only = {x.strip() for x in split if x.strip() and not x.startswith("#")}
    if "--set" in argv:
        for item in argv[argv.index("--set") + 1:]:
            if "=" not in item:
                break
            key, value = item.split("=")
            cg.RANK[key] = float(value)
    tasks = {}
    with tasks_path.open(encoding="utf-8") as handle:
        for line in handle:
            task = json.loads(line)
            tasks[task["instance_id"]] = task
    rows = []
    for folder in sorted(p for p in snaps.iterdir() if (p / ".done").exists() and p.name in tasks
                         and (only is None or p.name in only)):  # fmt: skip
        task = tasks[folder.name]
        start = time.time()
        index = cg.Index().build(str(folder))
        build_s = time.time() - start
        ranges = {f: r for f, r in patch_ranges(task["patch"]).items() if f.endswith(".py")}
        source_files = {f for f in ranges if not cg.is_test_path(f)}
        gold = {g for g in gold_symbols(index, ranges) if not index.symbols[g]["test"]}
        ranked = [sid for _, sid in index.rank(task["problem_statement"], 50)]
        files = list(dict.fromkeys(index.symbols[s]["file"] for s in ranked))
        file_rank = next((i + 1 for i, f in enumerate(files) if f in source_files), None)
        func_rank = next((i + 1 for i, s in enumerate(ranked) if s in gold), None)
        test_files = {f for f in patch_ranges(task.get("test_patch", "")) if f.endswith(".py")}
        tests_hit = callers = expand = 0
        for g in gold:
            named = {index.symbols[t]["file"] for _, t in index.tests_for(g)}
            tests_hit |= bool(named & test_files)
            callers |= any(not index.symbols[s]["test"] for s in index.inc[g])
            expand |= bool((set(index.out[g]) | set(index.inc[g])) & (gold - {g}))
        rows.append({"task": folder.name, "symbols": len(index.symbols), "build_s": round(build_s, 1),
                     "source_files": len(source_files), "gold_functions": len(gold),
                     "file_rank": file_rank, "function_rank": func_rank,
                     "tests_hit": bool(tests_hit), "has_caller": bool(callers),
                     "expand_hit": bool(expand), "test_files_exist": any(
                         (folder / f).exists() for f in test_files)})  # fmt: skip
        if not quiet:
            print(json.dumps(rows[-1]), flush=True)
    n = len(rows)
    with_gold = [r for r in rows if r["gold_functions"]]
    multi = [r for r in rows if r["gold_functions"] > 1]

    def top(key, k, pool=rows):
        return sum(1 for r in pool if r[key] and r[key] <= k)

    print(json.dumps({
        "weights": cg.RANK, "tasks": n, "with_changed_function": len(with_gold), "with_several": len(multi),
        "file_top1": top("file_rank", 1), "file_top3": top("file_rank", 3), "file_top5": top("file_rank", 5),
        "file_top10": top("file_rank", 10),
        "function_top1": top("function_rank", 1, with_gold), "function_top5": top("function_rank", 5, with_gold),
        "function_top10": top("function_rank", 10, with_gold),
        "tests_name_a_hidden_test_file": f"{sum(r['tests_hit'] for r in with_gold)}/{len(with_gold)}",
        "hidden_test_file_exists": sum(r["test_files_exist"] for r in rows),
        "has_resolved_caller": f"{sum(r['has_caller'] for r in with_gold)}/{len(with_gold)}",
        "neighbour_is_another_changed_function": f"{sum(r['expand_hit'] for r in multi)}/{len(multi)}",
        "max_build_s": max(r["build_s"] for r in rows) if rows else None,
    }, indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
