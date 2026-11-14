"""Where the reference patch changes each task: files and existing functions.

Needs the unpacked snapshots (data/snapshots/<task>/, Python files only) and writes
data/gold_locations.json, which stays out of the repository like all competition data.
It is the answer key for the locate reward (gda.rl.locate_reward).

    python scripts/gold_locations.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))
import cg
from cg_probe import gold_symbols, patch_ranges


def main() -> int:
    out = {}
    with (ROOT / "data/competition/tasks.jsonl").open(encoding="utf-8") as handle:
        tasks = [json.loads(line) for line in handle]
    for task in tasks:
        folder = ROOT / "data/snapshots" / task["instance_id"]
        if not (folder / ".done").exists():
            continue
        index = cg.Index().build(str(folder))
        ranges = {f: r for f, r in patch_ranges(task["patch"]).items()
                  if f.endswith(".py") and not cg.is_test_path(f)}  # fmt: skip
        functions = [{"file": index.symbols[s]["file"], "qual": index.symbols[s]["qual"],
                      "line": index.symbols[s]["line"]}
                     for s in sorted(gold_symbols(index, ranges))]  # fmt: skip
        out[task["instance_id"]] = {"files": sorted(ranges), "functions": functions}
    path = ROOT / "data/gold_locations.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(out)} tasks -> {path}; without a changed function: "
          f"{sum(1 for g in out.values() if not g['functions'])}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
