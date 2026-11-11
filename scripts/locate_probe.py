"""Offline check of a text-based locator: BM25 of the issue text against code symbols.

Uses the node texts of each task's precomputed graph as the corpus (functions, methods,
classes), ranks files by their best-scoring symbols and reports where the files of the
reference patch land. A stdlib-only version of this is what a `locate` skill would run.

    python scripts/locate_probe.py data/competition splits/dev_order.txt
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

TOKEN = re.compile(r"[A-Za-z][a-z0-9]+|[A-Z]+(?![a-z])|[0-9]+")
STOP = {
    "the",
    "a",
    "an",
    "is",
    "are",
    "was",
    "be",
    "to",
    "of",
    "in",
    "on",
    "for",
    "and",
    "or",
    "not",
    "with",
    "this",
    "that",
    "it",
    "as",
    "at",
    "by",
    "from",
    "if",
    "when",
    "i",
    "we",
    "you",
    "should",
    "can",
    "will",
    "would",
    "has",
    "have",
    "but",
    "so",
    "do",
    "does",
    "self",
    "def",
    "return",
    "none",
    "true",
    "false",
    "import",
    "class",
}


def tokens(text: str) -> list[str]:
    """Lowercased words, with snake_case and CamelCase names also split into parts."""
    out = []
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text):
        parts = [p.lower() for p in TOKEN.findall(word.replace("_", " "))]
        out.extend(p for p in parts if p not in STOP and len(p) > 1)
        if len(parts) > 1:
            out.append(word.lower())
    return out


def rank_files(issue: str, nodes: list[dict], k1: float = 1.2, b: float = 0.75) -> list[str]:
    docs = [
        (n["id"], Counter(tokens(n["id"].replace(".", " ") + " " + (n.get("text") or ""))))
        for n in nodes
    ]
    df: Counter[str] = Counter()
    for _, tf in docs:
        df.update(tf.keys())
    avg = sum(sum(tf.values()) for _, tf in docs) / max(len(docs), 1)
    query = Counter(tokens(issue))
    by_file: dict[str, list[float]] = defaultdict(list)
    for name, tf in docs:
        length = sum(tf.values())
        score = 0.0
        for term in query:
            if term in tf:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf[term] * (k1 + 1) / (tf[term] + k1 * (1 - b + b * length / avg))
        by_file[module_of_node(name)].append(score)
    scored = {f: sum(sorted(s, reverse=True)[:3]) for f, s in by_file.items()}
    return sorted(scored, key=scored.get, reverse=True)


_NODE_IDS: set[str] = set()


def module_of_node(name: str) -> str:
    """Strip the symbol and any enclosing classes (which are nodes themselves)."""
    parts = name.split(".")[:-1]
    while len(parts) > 1 and ".".join(parts) in _NODE_IDS:
        parts.pop()
    return ".".join(parts)


def main(data_dir: str, ids_file: str, include_tests: bool = False) -> None:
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
    ranks = []
    for iid in ids:
        task = tasks[iid]
        gold = {
            re.sub(r"^src\.", "", p[:-3].replace("/", "."))
            for p in re.findall(r"^\+\+\+ b/(\S+\.py)", task["patch"], re.MULTILINE)
        }
        gold = {g for g in gold if not g.startswith(("tests", "docs_src"))}
        path = (
            data / "graphs" / "graphs" / f"{task['repo'].split('/')[1]}_{task['base_commit']}.json"
        )
        nodes = json.loads(path.read_text())["nodes"]
        if not include_tests:
            nodes = [
                n
                for n in nodes
                if not n["id"].startswith(("tests.", "docs_src.", "docs.", "benchmarks."))
            ]
        _NODE_IDS.clear()
        _NODE_IDS.update(n["id"] for n in nodes)
        files = rank_files(task["problem_statement"], nodes)
        best = min((files.index(g) + 1 for g in gold if g in files), default=None)
        ranks.append(best)
        print(
            f"{iid:16} best_gold_rank={best!s:>5} of {len(files):3}  gold={sorted(gold)[:2]} "
            f"top3={files[:3]}"
        )
    n = len(ranks)
    found = [r for r in ranks if r]
    print(
        json.dumps(
            {
                "tasks": n,
                "top1": sum(r <= 1 for r in found),
                "top3": sum(r <= 3 for r in found),
                "top5": sum(r <= 5 for r in found),
                "top10": sum(r <= 10 for r in found),
                "gold_not_in_corpus": n - len(found),
            }
        )
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
