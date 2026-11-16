"""Answer key and task list for locate rollouts on the Berth tasks.

Berth (`jayp2005/berth-swe-tasks`, data/public/berth/core.jsonl) ships a ``localization``
field per task: changed files and the dotted names of the functions or classes edited. This
writes them in the layout of data/gold_locations.json (``gda.rl.locate_reward``) and picks a
task list balanced over repositories.

    python scripts/berth_gold.py [--per-repo 12]
        -> data/gold_locations_berth.json, splits/berth_rl.txt
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_REPOS = {"jazzband/prettytable"}  # fails in our sandbox with and without the patch


def split_node(node: str, files: list[str]) -> dict | None:
    """``pkg.mod.Class.method`` -> {"file": "src/pkg/mod.py", "qual": "Class.method"}."""
    best = None
    for path in files:
        parts = path[:-3].split("/") if path.endswith(".py") else []
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        for skip in range(len(parts)):  # the module may sit under src/ or another folder
            module = ".".join(parts[skip:])
            if node.startswith(module + ".") and (best is None or len(module) > len(best[1])):
                best = (path, module)
    if best is None:
        return None
    return {"file": best[0], "qual": node[len(best[1]) + 1:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-repo", type=int, default=12)
    args = ap.parse_args()
    gold, by_repo, unmatched = {}, defaultdict(list), 0
    with (ROOT / "data/public/berth/core.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            task = json.loads(line)
            loc = task.get("localization") or {}
            files = [f for f in loc.get("files", []) if f.endswith(".py")]
            functions = []
            for node in loc.get("nodes_edited", []):
                hit = split_node(node, files)
                unmatched += hit is None
                if hit:
                    functions.append(hit)
            if (not files or not functions or not task.get("harness_compatible")
                    or task["repo"] in SKIP_REPOS or (task.get("quality") or {}).get("underspecified")):  # fmt: skip
                continue
            gold[task["instance_id"]] = {"files": sorted(files), "functions": functions}
            by_repo[task["repo"]].append((task["instance_id"], len(task["problem_statement"])))
    chosen = []
    for repo in sorted(by_repo):
        rows = sorted(by_repo[repo])[: args.per_repo]
        chosen += [f"{task}  # {repo}" for task, _ in rows]
    (ROOT / "data/gold_locations_berth.json").write_text(json.dumps(gold, indent=1) + "\n")
    head = ("# Berth core tasks for locate rollouts: an existing function is edited, the task\n"
            f"# runs in our sandbox, at most {args.per_repo} per repository (scripts/berth_gold.py)\n")  # fmt: skip
    (ROOT / "splits/berth_rl.txt").write_text(head + "\n".join(chosen) + "\n")
    print(f"{len(gold)} usable tasks in {len(by_repo)} repositories, {len(chosen)} chosen; "
          f"{unmatched} edited names could not be matched to a file")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
