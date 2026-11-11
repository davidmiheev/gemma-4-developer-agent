"""Offline probe of the harness graph tools on public tasks.

For each task, take identifiers from the issue text and replay the three graph tools
against the task's precomputed graph. Reports how often a query resolves and how often
the results point at a file the reference patch edits.

    python scripts/graph_probe.py data/competition splits/dev_order.txt
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

# Load only the graph modules: the package __init__ files pull in the whole agent stack.
_SRC = Path(__file__).resolve().parents[1] / "data" / "harness_src"
sys.path.insert(0, str(_SRC))
for _name in ("swegemma", "swegemma.tools"):
    _pkg = types.ModuleType(_name)
    _pkg.__path__ = [str(_SRC / _name.replace(".", "/"))]
    sys.modules[_name] = _pkg
gt = importlib.import_module("swegemma.tools.graph")

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
STOP = {"self", "None", "True", "False", "python", "print", "import", "return", "class", "def"}


def identifiers(text: str, limit: int = 12) -> list[str]:
    """Code-looking names from an issue: backticked, dotted, CamelCase or snake_case."""
    found: list[str] = []
    for chunk in re.findall(r"`([^`\n]{2,80})`", text) + [text]:
        for name in IDENT.findall(chunk):
            last = name.split(".")[-1]
            codey = "_" in last or "." in name or re.search(r"[a-z][A-Z]", last)
            if codey and len(last) > 3 and last not in STOP and name not in found:
                found.append(name)
    return found[:limit]


def module_of(path: str) -> str:
    return re.sub(r"^src\.", "", path[:-3].replace("/", ".")) if path.endswith(".py") else ""


def main(data_dir: str, ids_file: str) -> None:
    data = Path(data_dir)
    tasks = {
        json.loads(line)["instance_id"]: json.loads(line)
        for line in (data / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    }
    ids = [
        x.strip()
        for x in Path(ids_file).read_text().splitlines()
        if x.strip() and not x.startswith("#")
    ]
    rows = []
    for iid in ids:
        task = tasks[iid]
        gold_mods = [
            m
            for m in map(module_of, re.findall(r"^\+\+\+ b/(\S+)", task["patch"], re.MULTILINE))
            if m and not m.startswith("tests")
        ]
        ctx = SimpleNamespace(
            task=task,
            repo=task["repo"].split("/")[1],
            graph_dir=data / "graphs" / "graphs",
            embeddings_dir=data / "embeddings" / "embeddings",
            harness=SimpleNamespace(max_stdout_chars=5000),
            graph_repo_key=None,
        )
        graph = json.loads((ctx.graph_dir / f"{ctx.repo}_{task['base_commit']}.json").read_text())
        names = [n["id"] for n in graph["nodes"]]
        row = {
            "id": iid,
            "gold": gold_mods,
            "queries": 0,
            "resolved": 0,
            "sim_hit": 0,
            "nb_hit": 0,
            "name_hit": 0,
            "chars": 0,
            "errors": [],
        }
        gold_in_graph = any(n.startswith(m + ".") for n in names for m in gold_mods)
        row["gold_in_graph"] = gold_in_graph

        def hits(node_names, gold_mods=gold_mods):
            return any(
                str(n).split(";")[-1].startswith(m + ".") for n in node_names for m in gold_mods
            )

        for query in identifiers(task["problem_statement"]):
            row["queries"] += 1
            sim = json.loads(gt.search_similar_code.__wrapped__(ctx, query, 5))
            nb = json.loads(gt.get_code_neighbors.__wrapped__(ctx, query, None, 20))
            if sim.get("status") != "ok":
                row["errors"].append(sim.get("error", sim.get("error_message", ""))[:80])
                continue
            row["resolved"] += 1
            row["chars"] += len(json.dumps(sim))
            suffix = query.split(".")[-1]
            row["name_hit"] += hits(n for n in names if n.split(".")[-1] == suffix)
            row["sim_hit"] += hits(r["node_name"] for r in sim.get("results", []))
            row["nb_hit"] += hits(nb.get("neighbors", [])) if nb.get("status") == "ok" else 0
        rows.append(row)
        print(
            f"{iid:16} q={row['queries']:2} resolved={row['resolved']:2} "
            f"name_hit={row['name_hit']:2} sim_hit={row['sim_hit']:2} nb_hit={row['nb_hit']:2} "
            f"gold_in_graph={gold_in_graph} gold={gold_mods[:2]}"
        )
    n = len(rows)
    q = sum(r["queries"] for r in rows)
    res = sum(r["resolved"] for r in rows)
    print(
        json.dumps(
            {
                "tasks": n,
                "queries": q,
                "resolved_queries": res,
                "tasks_with_any_query": sum(r["queries"] > 0 for r in rows),
                "tasks_with_resolved_query": sum(r["resolved"] > 0 for r in rows),
                "tasks_gold_in_graph": sum(r["gold_in_graph"] for r in rows),
                "tasks_name_hit": sum(r["name_hit"] > 0 for r in rows),
                "tasks_similar_hit": sum(r["sim_hit"] > 0 for r in rows),
                "tasks_neighbor_hit": sum(r["nb_hit"] > 0 for r in rows),
                "tasks_any_tool_hit": sum((r["sim_hit"] + r["nb_hit"]) > 0 for r in rows),
                "mean_chars_per_similar_result": round(sum(r["chars"] for r in rows) / max(res, 1)),
                "sample_errors": [r["errors"][0] for r in rows if r["errors"]][:3],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
