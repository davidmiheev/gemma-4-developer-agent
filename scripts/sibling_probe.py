"""How often would a sibling lookup have helped? Offline, with hindsight.

For each task: find the function the reference patch changes, call ``search_similar_code`` on
it (k=3) and ``get_code_neighbors``, and check whether any returned code already contains an
identifier that the reference patch newly introduces into that function. That is the case
"the fix is to do what similar code already does". Also the positive set for building
tool-use training examples.

    python scripts/sibling_probe.py data/competition splits/dev_order.txt
"""

from __future__ import annotations

import importlib
import json
import keyword
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

_SRC = Path(__file__).resolve().parents[1] / "data" / "harness_src"
sys.path.insert(0, str(_SRC))
for _name in ("swegemma", "swegemma.tools"):
    _pkg = types.ModuleType(_name)
    _pkg.__path__ = [str(_SRC / _name.replace(".", "/"))]
    sys.modules[_name] = _pkg
gt = importlib.import_module("swegemma.tools.graph")

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{3,}")


def hunks(patch: str):
    """Yield (path, context_and_removed_lines, added_lines) per hunk of a unified diff."""
    path = None
    old: list[str] = []
    new: list[str] = []
    for line in patch.splitlines():
        if line.startswith("+++ "):
            path = re.sub(r"^(b/)", "", line[4:].strip())
        elif line.startswith(("@@", "---")):
            if path and (old or new):
                yield path, old, new
            old, new = [], []
        elif line.startswith("+"):
            new.append(line[1:])
        elif line.startswith(("-", " ")):
            old.append(line[1:])
    if path and (old or new):
        yield path, old, new


def changed_functions(patch: str, nodes: list[dict]) -> dict[str, set[str]]:
    """Map graph node id -> identifiers the patch newly introduces into that node."""
    out: dict[str, set[str]] = {}
    usage: dict[str, int] = {}
    for node in nodes:
        for name in set(IDENT.findall(node.get("text") or "")):
            usage[name] = usage.get(name, 0) + 1
    for path, old, new in hunks(patch):
        if not path.endswith(".py") or re.search(r"(^|/)(tests?|docs_src|docs)/", path):
            continue
        module = re.sub(r"^src\.", "", path[:-3].replace("/", "."))
        keys = [x.strip() for x in old if len(x.strip()) > 12]
        best, best_hits = None, 0
        for node in nodes:
            if not node["id"].startswith(module + "."):
                continue
            text = node.get("text") or ""
            hits = sum(1 for k in keys if k in text)
            # prefer the innermost (shortest) node among equally good matches
            if hits > best_hits or (hits == best_hits and hits and len(text) < len(best["text"])):
                best, best_hits = node, hits
        if not best:
            continue
        added = {i for line in new for i in IDENT.findall(line)}
        known = set(IDENT.findall(best.get("text") or "")) | {
            i for line in old for i in IDENT.findall(line)
        }
        # Keep names that are specific: used by at most 2% of the repository's functions.
        # Without this, words from comments ("that", "type", "dict") count as hits.
        fresh = {
            i
            for i in added - known
            if not keyword.iskeyword(i) and 0 < usage.get(i, 0) <= max(2, len(nodes) // 50)
        }
        out.setdefault(best["id"], set()).update(fresh)
    return out


def main(data_dir: str, ids_file: str) -> None:
    data = Path(data_dir)
    tasks = {json.loads(line)["instance_id"]: json.loads(line)
             for line in (data / "tasks.jsonl").read_text().splitlines() if line.strip()}  # fmt: skip
    ids = [x.strip() for x in Path(ids_file).read_text().splitlines()
           if x.strip() and not x.startswith("#")]  # fmt: skip
    rows = []
    for iid in ids:
        task = tasks[iid]
        repo = task["repo"].split("/")[1]
        graph_path = data / "graphs" / "graphs" / f"{repo}_{task['base_commit']}.json"
        if not graph_path.is_file():
            continue
        nodes = json.loads(graph_path.read_text())["nodes"]
        ctx = SimpleNamespace(
            task=task, repo=repo, graph_dir=data / "graphs" / "graphs",
            embeddings_dir=data / "embeddings" / "embeddings",
            harness=SimpleNamespace(max_stdout_chars=5000), graph_repo_key=None,
        )  # fmt: skip
        row = {
            "id": iid,
            "functions": 0,
            "with_new_names": 0,
            "similar_hit": [],
            "neighbor_hit": [],
        }
        text_of = {n["id"]: n.get("text") or "" for n in nodes}
        for node_id, fresh in changed_functions(task["patch"], nodes).items():
            row["functions"] += 1
            if not fresh:
                continue
            row["with_new_names"] += 1
            sim = json.loads(gt.search_similar_code.__wrapped__(ctx, node_id, 3))
            for result in sim.get("results", []):
                found = sorted(i for i in fresh if i in (result.get("code") or ""))
                if found and result["node_name"] != node_id:
                    row["similar_hit"].append((node_id, result["node_name"], found[:4]))
                    break
            nb = json.loads(gt.get_code_neighbors.__wrapped__(ctx, node_id, None, 20))
            for neighbor in nb.get("neighbors", []):
                name = str(neighbor).split(";")[-1]
                found = sorted(i for i in fresh if i in text_of.get(name, ""))
                if found and name != node_id:
                    row["neighbor_hit"].append((node_id, name, found[:4]))
                    break
        rows.append(row)
        print(f"{iid:16} changed_fns={row['functions']} with_new_names={row['with_new_names']} "
              f"similar={row['similar_hit'][:1]} neighbor={row['neighbor_hit'][:1]}")  # fmt: skip
    n = len(rows)
    print(json.dumps({
        "tasks": n,
        "tasks_with_located_function": sum(r["functions"] > 0 for r in rows),
        "tasks_where_fix_adds_new_names": sum(r["with_new_names"] > 0 for r in rows),
        "tasks_similar_code_shows_a_new_name": sum(bool(r["similar_hit"]) for r in rows),
        "tasks_neighbors_show_a_new_name": sum(bool(r["neighbor_hit"]) for r in rows),
        "tasks_either": sum(bool(r["similar_hit"] or r["neighbor_hit"]) for r in rows),
    }, indent=1))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
