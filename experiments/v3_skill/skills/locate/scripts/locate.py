"""Rank source files and symbols of a repository against keywords (BM25, stdlib only)."""

import ast
import math
import os
import re
import sys
from collections import Counter, defaultdict

SKIP_DIRS = {".git", "tests", "test", "testing", "docs", "docs_src", "examples", "benchmarks",
             "node_modules", "build", "dist", "venv", ".venv", "site-packages", "__pycache__"}
STOP = set("the a an is are was be to of in on for and or not with this that it as at by from if "
           "when should can will would has have but so do does self def return none true false "
           "import class".split())
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
PART = re.compile(r"[A-Za-z][a-z0-9]+|[A-Z]+(?![a-z])|[0-9]+")


def tokens(text):
    out = []
    for word in WORD.findall(text):
        parts = [p.lower() for p in PART.findall(word.replace("_", " "))]
        out.extend(p for p in parts if p not in STOP and len(p) > 1)
        if len(parts) > 1:
            out.append(word.lower())
    return out


def repo_root():
    candidates = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    candidates += ["/workspace", os.environ.get("PWD", ""), os.getcwd()]
    for path in candidates:
        if path and os.path.isdir(os.path.join(path, ".git")):
            return path
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    return "."


def symbols(root):
    """Yield (relative path, qualified name, line, text) for functions, classes and modules."""
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in files:
            if not name.endswith(".py") or name.startswith(("test_", ".")) or name == "conftest.py":
                continue
            path = os.path.join(folder, name)
            rel = os.path.relpath(path, root)
            try:
                with open(path, encoding="utf-8", errors="replace") as handle:
                    source = handle.read()
                tree = ast.parse(source)
            except (OSError, SyntaxError, ValueError):
                continue
            lines = source.splitlines()
            found = False

            def visit(node, prefix, rel=rel, lines=lines):
                nonlocal found
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        qual = prefix + child.name
                        end = getattr(child, "end_lineno", child.lineno) or child.lineno
                        if isinstance(child, ast.ClassDef):
                            first = [c.lineno for c in child.body
                                     if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
                            end = min(first) - 1 if first else end
                        found = True
                        yield rel, qual, child.lineno, "\n".join(lines[child.lineno - 1:end])
                        if isinstance(child, ast.ClassDef):
                            yield from visit(child, qual + ".")

            yield from visit(tree, "")
            if not found:
                yield rel, "(module)", 1, source[:4000]


def main(argv):
    query = Counter(tokens(" ".join(argv)))
    if not query:
        print("usage: locate.py KEYWORD [KEYWORD ...]")
        return 1
    docs = [(rel, qual, line, Counter(tokens(rel + " " + qual + " " + text)))
            for rel, qual, line, text in symbols(repo_root())]
    if not docs:
        print("no Python source files found")
        return 1
    df = Counter()
    for doc in docs:
        df.update(doc[3].keys())
    avg = sum(sum(d[3].values()) for d in docs) / len(docs)
    by_file = defaultdict(list)
    for rel, qual, line, tf in docs:
        length = sum(tf.values())
        score = 0.0
        for term in query:
            if term in tf:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * tf[term] * 2.2 / (tf[term] + 1.2 * (0.25 + 0.75 * length / avg))
        if score > 0:
            by_file[rel].append((score, qual, line))
    ranked = sorted(by_file.items(), key=lambda kv: -sum(s for s, _, _ in sorted(kv[1], reverse=True)[:3]))
    if not ranked:
        print("no match for these keywords; use grep")
        return 0
    for rel, hits in ranked[:6]:
        print(rel)
        for _score, qual, line in sorted(hits, reverse=True)[:4]:
            print("  line %d  %s" % (line, qual))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
