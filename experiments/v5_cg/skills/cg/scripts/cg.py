#!/usr/bin/env python3
"""cg: code-graph questions about the Python repository in the current directory.

    cg.py locate WORDS...      rank functions and classes for free text (issue words, names)
    cg.py show SYMBOL          source of a symbol with its callers, callees and tests
    cg.py callers SYMBOL       who uses it, two levels up (what a change can break)
    cg.py tests SYMBOL         tests that reach it, as pytest commands
    cg.py siblings SYMBOL      same-named methods in related classes, look-alike functions
    cg.py outline FILE         a file as signatures only
    cg.py trace TEXT           functions named in a pasted traceback, in call order
    cg.py refs SYMBOL          type-aware uses of a symbol (needs the bundled Jedi)
    cg.py whatis FILE:LINE NAME   what a name on that line is: type, definition, signature
    cg.py check [FILE...]      new problems in edited files: syntax, undefined names
    cg.py run TEST_OR_CODE     run one test (path::name), a script, or -c "code" and list
                               the source functions that really executed, plus the error

SYMBOL is a name, Class.method, or path.py:LINE. Standard library only. The index is built
from the sources with ``ast`` (calls, uses, inheritance, tests) and cached in the temp
directory; files changed since are re-read.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict

SKIP_DIRS = {"node_modules", "site-packages", "build", "dist", "venv", "env", "__pycache__",
             "docs_src", ".git", ".tox", ".venv"}  # fmt: skip
WORD = re.compile(r"[A-Za-z][a-z0-9]+|[A-Z]+(?![a-z])|[0-9]+")
IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}")
STOP = {"the", "a", "an", "is", "are", "was", "be", "to", "of", "in", "on", "for", "and", "or", "not", "with", "this", "that", "it", "as", "at", "by", "from", "if", "when", "should", "would", "could", "can", "will", "does", "do", "did", "has", "have", "but", "so", "we", "you", "they", "there", "which", "what", "how", "why", "use", "using", "used", "get", "set", "make", "new", "also", "than", "then", "into", "about", "after", "before", "self", "none", "true", "false", "return", "def", "class", "import", "python", "error", "issue", "bug", "fix"}  # fmt: skip
MAX_FILE_BYTES = 600_000
SHOW_LINES = 50  # source lines printed by `show`; contexts were 9.5k tokens with 80
AMBIGUOUS = 3  # a bare method name links to at most this many candidates
# Ranking weights for `locate`, tuned on the train split with scripts/cg_probe.py.
RANK = {"name": 5, "path": 4, "query_cap": 3, "named_mul": 1.5, "named_add": 0.0, "smooth": 0.25,
        "b": 0.75, "module": 1.0}  # fmt: skip


def is_test_path(rel: str) -> bool:
    name = os.path.basename(rel)
    parts = rel.replace("\\", "/").split("/")
    return name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py" or (
        "tests" in parts or "test" in parts)  # fmt: skip


def words(text: str) -> list[str]:
    out = []
    for ident in IDENT.findall(text):
        low = ident.lower()
        parts = [w.lower() for w in WORD.findall(ident)]
        if len(parts) > 1 and low not in STOP:
            out.append(low)  # the whole identifier is the strongest clue
        out.extend(p for p in parts if len(p) > 1 and p not in STOP)
    return out


def module_name(rel: str) -> str:
    parts = rel[:-3].replace("\\", "/").split("/")
    if parts[0] in ("src", "lib"):
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


class Index:
    """symbols: id -> dict(file, line, end, kind, qual, module, sig, doc, test, bases).
    out/inc: id -> {id: kind} with kind in calls, uses, maybe (unresolved receiver), inherits.
    """

    def __init__(self) -> None:
        self.symbols: dict[str, dict] = {}
        self.out: dict[str, dict[str, str]] = defaultdict(dict)
        self.inc: dict[str, dict[str, str]] = defaultdict(dict)
        self.text: dict[str, str] = {}

    # ---- building -------------------------------------------------------------------
    def build(self, root: str) -> Index:
        pending = []
        for folder, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for name in sorted(files):
                path = os.path.join(folder, name)
                if (not name.endswith(".py") or name.startswith(".")  # .adk_exec_*.py: harness wrapper
                        or os.path.getsize(path) > MAX_FILE_BYTES):  # fmt: skip
                    continue
                rel = os.path.relpath(path, root).replace("\\", "/")
                try:
                    with open(path, encoding="utf-8", errors="replace") as handle:
                        source = handle.read()
                    tree = ast.parse(source)
                except (OSError, SyntaxError, ValueError, RecursionError):
                    continue
                pending.append((rel, tree, self._collect(rel, source, tree)))
        self.by_name: dict[str, list[str]] = defaultdict(list)
        self.by_module: dict[str, dict[str, str]] = defaultdict(dict)
        for sid, sym in self.symbols.items():
            self.by_name[sym["qual"].split(".")[-1]].append(sid)
            self.by_module[sym["module"]][sym["qual"]] = sid
        self.exports = {module_name(rel): self._imports(rel, tree) for rel, tree, _ in pending}
        for rel, tree, owners in pending:
            self._link(rel, tree, owners)
        return self

    def _collect(self, rel: str, source: str, tree: ast.Module) -> dict[int, str]:
        """Register the symbols of one file; returns id(ast node) -> symbol id."""
        lines = source.splitlines()
        module = module_name(rel)
        test = is_test_path(rel)
        owners: dict[int, str] = {}
        mod_id = f"{rel}::(module)"
        loose = [n for n in tree.body
                 if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]  # fmt: skip
        self.symbols[mod_id] = {"file": rel, "line": 1, "end": len(lines), "kind": "module",
                                "qual": "(module)", "module": module, "sig": "", "doc": "",
                                "test": test, "bases": []}  # fmt: skip
        self.text[mod_id] = "\n".join(ast.get_source_segment(source, n) or "" for n in loose)[:4000]
        owners[id(tree)] = mod_id

        def visit(node: ast.AST, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                qual = prefix + child.name
                sid = f"{rel}::{qual}"
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                end = child.end_lineno or child.lineno
                is_class = isinstance(child, ast.ClassDef)
                body_end = end
                if is_class:
                    inner = [c.lineno - len(getattr(c, "decorator_list", [])) for c in child.body
                             if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]  # fmt: skip
                    body_end = max(min(inner) - 1, child.lineno) if inner else end
                if is_class:
                    header = lines[child.lineno - 1].strip() if child.lineno <= len(lines) else qual
                else:
                    try:
                        params = ast.unparse(child.args)
                    except Exception:  # noqa: BLE001
                        params = "..."
                    if len(params) > 110:
                        params = params[:107] + "..."
                    header = f"def {child.name}({params})"
                doc = (ast.get_docstring(child) or "").strip().split("\n")[0][:120]
                bases = []
                if is_class:
                    for base in child.bases:
                        try:
                            bases.append(ast.unparse(base))
                        except Exception:  # noqa: BLE001, S110
                            pass
                self.symbols[sid] = {"file": rel, "line": child.lineno, "start": start, "end": end,
                                     "kind": "class" if is_class else "function", "qual": qual,
                                     "module": module, "sig": header.rstrip(":"), "doc": doc,
                                     "test": test, "bases": bases}  # fmt: skip
                self.text[sid] = "\n".join(lines[start - 1 : body_end])
                owners[id(child)] = sid
                if is_class:
                    visit(child, qual + ".")

        visit(tree, "")
        return owners

    def _imports(self, rel: str, tree: ast.Module) -> dict[str, str]:
        module = module_name(rel)
        package = module if rel.endswith("__init__.py") else module.rpartition(".")[0]
        names: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    names[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else alias.name.split(".")[0])  # fmt: skip
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    up = package.split(".") if package else []
                    up = up[: len(up) - (node.level - 1)] if node.level > 1 else up
                    base = ".".join([*up, base] if base else up)
                for alias in node.names:
                    names[alias.asname or alias.name] = f"{base}.{alias.name}" if base else alias.name
        return names

    def _dotted(self, dotted: str, hops: int = 0) -> str | None:
        """Symbol id for ``package.module.Name`` or ``package.module.Class.method``.

        Follows re-exports (``from .api import get`` in a package's ``__init__``)."""
        parts = dotted.split(".")
        for cut in range(len(parts) - 1, 0, -1):
            module, rest = ".".join(parts[:cut]), parts[cut:]
            members = self.by_module.get(module)
            if members:
                sid = members.get(".".join(rest))
                if sid:
                    return sid
            moved = self.exports.get(module, {}).get(rest[0])
            if moved and hops < 4 and moved != dotted:
                found = self._dotted(".".join([moved, *rest[1:]]), hops + 1)
                if found:
                    return found
        return None

    def _method(self, class_id: str, name: str, depth: int = 0) -> str | None:
        sym = self.symbols[class_id]
        sid = self.by_module[sym["module"]].get(f"{sym['qual']}.{name}")
        if sid or depth > 6:
            return sid
        for base in sym.get("base_ids", []):
            found = self._method(base, name, depth + 1)
            if found:
                return found
        return None

    def _link(self, rel: str, tree: ast.Module, owners: dict[int, str]) -> None:
        imports = self._imports(rel, tree)
        local = self.by_module[module_name(rel)]

        def resolve_name(name: str) -> str | None:
            if name in local:
                return local[name]
            if name in imports:
                return self._dotted(imports[name])
            return None

        for sid in owners.values():  # inheritance first: method lookup needs it
            sym = self.symbols[sid]
            if sym["kind"] != "class":
                continue
            sym["base_ids"] = []
            for base in sym["bases"]:
                head = base.split("[")[0]
                target = resolve_name(head) or self._dotted(
                    imports.get(head.split(".")[0], head.split(".")[0]) + head[len(head.split(".")[0]):])  # fmt: skip
                if target and target != sid:
                    sym["base_ids"].append(target)
                    self._edge(sid, target, "inherits")

        def walk(node: ast.AST, owner: str, klass: str | None) -> None:
            for child in ast.iter_child_nodes(node):
                child_owner, child_class = owner, klass
                if id(child) in owners:
                    child_owner = owners[id(child)]
                    child_class = child_owner if isinstance(child, ast.ClassDef) else klass
                    if isinstance(child, ast.ClassDef):
                        child_owner = owner  # class-body statements belong to the enclosing scope
                        child_owner = owners[id(child)]
                elif isinstance(child, ast.Call):
                    self._call(child.func, owner, klass, resolve_name, imports)
                elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                    target = resolve_name(child.id)
                    if target and target != owner:
                        self.out[owner].setdefault(target, "uses")
                        self.inc[target].setdefault(owner, "uses")
                walk(child, child_owner, child_class)

        walk(tree, owners[id(tree)], None)

    def _edge(self, source: str, target: str, kind: str) -> None:
        if source == target:
            return
        if kind == "calls" or target not in self.out[source]:
            self.out[source][target] = kind
            self.inc[target][source] = kind

    def _call(self, func: ast.AST, owner: str, klass: str | None, resolve_name, imports) -> None:
        if isinstance(func, ast.Name):
            target = resolve_name(func.id)
            if target:
                self._edge(owner, target, "calls")
            return
        if not isinstance(func, ast.Attribute):
            return
        attr, value = func.attr, func.value
        if isinstance(value, ast.Name):
            if value.id in ("self", "cls") and klass:
                target = self._method(klass, attr)
                if target:
                    self._edge(owner, target, "calls")
                    return
            elif value.id in imports or resolve_name(value.id):
                head = resolve_name(value.id)
                if head and self.symbols[head]["kind"] == "class":
                    target = self._method(head, attr)
                else:
                    target = self._dotted(f"{imports.get(value.id, value.id)}.{attr}")
                if target:
                    self._edge(owner, target, "calls")
                return
        elif isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == "super":
            if klass:
                for base in self.symbols[klass].get("base_ids", []):
                    target = self._method(base, attr)
                    if target:
                        self._edge(owner, target, "calls")
                        return
            return
        candidates = [s for s in self.by_name.get(attr, []) if "." in self.symbols[s]["qual"]
                      and not self.symbols[s]["test"]]  # fmt: skip
        if 0 < len(candidates) <= AMBIGUOUS:
            for target in candidates:
                self._edge(owner, target, "maybe")

    # ---- lookups --------------------------------------------------------------------
    def find(self, query: str) -> list[str]:
        """Symbol ids for a name, a dotted name, ``Class.method`` or ``path.py:LINE``."""
        query = query.strip().strip("`'\"()")
        match = re.match(r"(.+\.py):(\d+)$", query)
        if match:
            rel, line = match.group(1).lstrip("./"), int(match.group(2))
            inside = [s for s, m in self.symbols.items() if m["file"].endswith(rel)
                      and m.get("start", m["line"]) <= line <= m["end"] and m["kind"] != "module"]  # fmt: skip
            return sorted(inside, key=lambda s: self.symbols[s]["end"] - self.symbols[s]["line"])[:1]
        query = query.replace("::", ".")
        tail = query.split(".")
        exact, loose = [], []
        for sid, sym in self.symbols.items():
            if sym["kind"] == "module":
                continue
            full = f"{sym['module']}.{sym['qual']}".split(".")
            if full[-len(tail):] == tail:
                exact.append(sid)
            elif full[-1].lower() == tail[-1].lower():
                loose.append(sid)
        found = exact or loose
        return sorted(found, key=lambda s: (self.symbols[s]["test"], len(s)))

    def label(self, sid: str) -> str:
        sym = self.symbols[sid]
        return f"{sym['file']}:{sym['line']}  {sym['qual']}"

    def tests_for(self, sid: str, depth: int = 3) -> list[tuple[int, str]]:
        """Test functions that reach ``sid`` through at most ``depth`` links, nearest first."""
        seen, frontier, found = {sid}, [sid], []
        for level in range(1, depth + 1):
            nxt = []
            for node in frontier:
                for source, kind in self.inc[node].items():
                    if source in seen or (kind == "maybe" and level > 1):
                        continue
                    seen.add(source)
                    sym = self.symbols[source]
                    if sym["test"]:
                        if sym["kind"] == "function" and sym["qual"].split(".")[-1].startswith("test"):
                            found.append((level, source))
                    else:
                        nxt.append(source)
            frontier = nxt
        if not found:  # nothing through calls: tests whose text names it (objects, fixtures)
            name = self.symbols[sid]["qual"].split(".")[-1]
            if len(name) > 4 and not name.startswith("__"):
                word = re.compile(rf"\b{re.escape(name)}\b")
                for other, sym in self.symbols.items():
                    if (sym["test"] and sym["kind"] == "function"
                            and sym["qual"].split(".")[-1].startswith("test")
                            and word.search(self.text.get(other, ""))):  # fmt: skip
                        found.append((9, other))
        return sorted(found)

    def rank(self, text: str, limit: int = 10, include_tests: bool = False) -> list[tuple[float, str]]:
        query = Counter(words(text))
        idents = {i.lower() for i in IDENT.findall(text)}
        docs = {}
        for sid, sym in self.symbols.items():
            if sym["test"] and not include_tests:
                continue
            name = sym["qual"].split(".")[-1]
            tf = Counter(words(self.text.get(sid, "")))
            for token in words(sym["qual"]) * RANK["name"] + words(sym["file"]) * RANK["path"]:
                tf[token] += 1
            docs[sid] = (tf, name.lower())
        if not docs or not query:
            return []
        df = Counter()
        for tf, _ in docs.values():
            df.update(tf.keys())
        avg = sum(sum(tf.values()) for tf, _ in docs.values()) / len(docs)
        scores = {}
        for sid, (tf, name) in docs.items():
            length = sum(tf.values())
            score = 0.0
            for term, weight in query.items():
                if term in tf:
                    idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                    score += min(weight, RANK["query_cap"]) * idf * tf[term] * 2.2 / (
                        tf[term] + 1.2 * (1 - RANK["b"] + RANK["b"] * length / avg))  # fmt: skip
            if name in idents and len(name) > 3:  # the issue names this symbol outright
                score = score * RANK["named_mul"] + RANK["named_add"]
            if sym["kind"] == "module":
                score *= RANK["module"]
            if score > 0:
                scores[sid] = score
        # A symbol next to other strong matches is more likely the place than an isolated one.
        smooth = {}
        for sid, score in scores.items():
            near = [scores.get(n, 0.0) for n in (*self.out[sid], *self.inc[sid])]
            smooth[sid] = score + RANK["smooth"] * sum(sorted(near, reverse=True)[:3])
        return sorted(((s, sid) for sid, s in smooth.items()), reverse=True)[:limit]


# ---- cache -----------------------------------------------------------------------------
def load(root: str) -> Index:
    stamp = hashlib.sha1()
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(files):
            if name.endswith(".py"):
                info = os.stat(os.path.join(folder, name))
                stamp.update(f"{folder}/{name}:{info.st_mtime_ns}:{info.st_size}".encode())
    cache = os.path.join(tempfile.gettempdir(), f"cg_{stamp.hexdigest()[:16]}.json")
    index = Index()
    try:
        with open(cache, encoding="utf-8") as handle:
            saved = json.load(handle)
        index.symbols, index.text = saved["symbols"], saved["text"]
        index.out.update(saved["out"])
        index.inc.update(saved["inc"])
        return index
    except (OSError, ValueError, KeyError):
        pass
    index.build(root)
    try:
        with open(cache, "w", encoding="utf-8") as handle:
            json.dump({"symbols": index.symbols, "text": index.text, "out": index.out,
                       "inc": index.inc}, handle)  # fmt: skip
    except OSError:
        pass
    return index


# ---- commands --------------------------------------------------------------------------
def pick(index: Index, query: str) -> str | None:
    found = index.find(query)
    if not found:
        close = index.rank(query, 5)
        print(f"no symbol named {query!r}." + (" Closest:" if close else " Try: cg.py locate WORDS"))
        for _, sid in close:
            print("  " + index.label(sid))
        return None
    if len(found) > 1:
        print(f"{len(found)} symbols match {query!r}; using the first. Others:")
        for sid in found[1:6]:
            print("  " + index.label(sid))
    return found[0]


def neighbours(index: Index, sid: str, table: dict, limit: int) -> list[str]:
    order = {"calls": 0, "inherits": 1, "uses": 2, "maybe": 3}
    items = sorted(table[sid].items(), key=lambda kv: (index.symbols[kv[0]]["test"], order[kv[1]]))
    rows = [f"  {index.label(other)}" + ("  (possibly)" if kind == "maybe" else "")
            + ("  (subclass)" if kind == "inherits" and table is index.inc else "")
            for other, kind in items[:limit] if index.symbols[other]["kind"] != "module"
            or table is index.inc]  # fmt: skip
    if len(items) > limit:
        rows.append(f"  ... {len(items) - limit} more")
    return rows


def cmd_locate(index: Index, args: list[str]) -> int:
    ranked = index.rank(" ".join(args), 8)
    if not ranked:
        print("no match; try other words from the issue")
        return 0
    for _, sid in ranked:
        sym = index.symbols[sid]
        callers = sum(1 for s in index.inc[sid] if not index.symbols[s]["test"])
        tests = len(index.tests_for(sid, 2))
        print(f"{sym['file']}:{sym['line']}  {sym['sig'] or sym['qual']}"
              f"   [{callers} callers, {tests} tests]")  # fmt: skip
        if sym["doc"]:
            print(f"      {sym['doc']}")
    print("next: cg.py show NAME  (source, callers, tests)")
    return 0


def cmd_show(index: Index, args: list[str]) -> int:
    sid = pick(index, args[0])
    if not sid:
        return 0
    sym = index.symbols[sid]
    lines = index.text[sid].splitlines()
    print(f"{sym['file']}:{sym.get('start', sym['line'])}-{sym['end']}  {sym['qual']}")
    for number, line in enumerate(lines[:SHOW_LINES], sym.get("start", sym["line"])):
        print(f"{number:5d}  {line}")
    if len(lines) > SHOW_LINES:
        first = sym.get("start", sym["line"]) + SHOW_LINES
        print(f"       ... {len(lines) - SHOW_LINES} more lines; read_file from line {first}")
    for title, table in (("called or used by", index.inc), ("calls or uses", index.out)):
        rows = neighbours(index, sid, table, 6)
        if rows:
            print(f"{title}:")
            print("\n".join(rows))
    tests = index.tests_for(sid)
    if tests:
        print("tests: " + "; ".join(index.label(t).split("  ")[1] + f" ({index.symbols[t]['file']})"
                                    for _, t in tests[:4]))  # fmt: skip
    return 0


def cmd_callers(index: Index, args: list[str]) -> int:
    sid = pick(index, args[0])
    if not sid:
        return 0
    first = [s for s in index.inc[sid] if not index.symbols[s]["test"]]
    if not first:
        print(f"no callers of {index.symbols[sid]['qual']} found in the source "
              "(it may be public API, or called through an object this index cannot follow)")  # fmt: skip
        return 0
    print(f"used by ({len(first)}):")
    for source in first[:12]:
        print(f"  {index.label(source)}" + ("  (possibly)" if index.inc[sid][source] == "maybe" else ""))
    if len(first) > 12:
        print(f"  ... {len(first) - 12} more")
    second = Counter()
    for source in first:
        for upper in index.inc[source]:
            if upper != sid and upper not in first and not index.symbols[upper]["test"]:
                second[upper] += 1
    if second:
        print("one level further up:")
        for upper, _ in second.most_common(8):
            print("  " + index.label(upper))
    return 0


def cmd_tests(index: Index, args: list[str]) -> int:
    sid = pick(index, args[0])
    if not sid:
        return 0
    tests = index.tests_for(sid)
    if not tests:
        name = index.symbols[sid]["qual"].split(".")[-1]
        print(f"no test reaches it through calls. Try: grep -rln {name} tests/")
        return 0
    files = Counter(index.symbols[t]["file"] for _, t in tests)
    print(f"{len(tests)} tests in {len(files)} files reach {index.symbols[sid]['qual']}. Nearest:")
    for level, test in tests[:8]:
        sym = index.symbols[test]
        print(f"  python -m pytest -q -x {sym['file']}::{sym['qual'].replace('.', '::')}"
              + ("" if level == 1 else "   (names it)" if level == 9 else f"   ({level} calls away)"))  # fmt: skip
    print("whole files: python -m pytest -q -x " + " ".join(f for f, _ in files.most_common(3)))
    return 0


def cmd_siblings(index: Index, args: list[str]) -> int:
    sid = pick(index, args[0])
    if not sid:
        return 0
    sym = index.symbols[sid]
    name = sym["qual"].split(".")[-1]
    same = [s for s in index.by_name_all(name) if s != sid and not index.symbols[s]["test"]]
    family = set()
    if "." in sym["qual"]:  # methods of classes related by inheritance come first
        owner = f"{sym['file']}::{sym['qual'].rpartition('.')[0]}"
        stack, family = [owner], {owner}
        while stack:
            node = stack.pop()
            for other, kind in (*index.out.get(node, {}).items(), *index.inc.get(node, {}).items()):
                if kind == "inherits" and other not in family:
                    family.add(other)
                    stack.append(other)
    def related(s):
        return f"{index.symbols[s]['file']}::{index.symbols[s]['qual'].rpartition('.')[0]}" in family
    same.sort(key=lambda s: (not related(s), index.symbols[s]["file"] != sym["file"]))
    shown = 0
    for other in same[:3]:
        print(f"--- {index.label(other)}" + ("  (related class)" if related(other) else ""))
        print("\n".join(index.text[other].splitlines()[:30]))
        shown += 1
    if not shown:  # no namesake: fall back to look-alikes by text
        ranked = [(s, o) for s, o in index.rank(sym["qual"] + " " + index.text[sid][:1500], 6)
                  if o != sid and index.symbols[o]["kind"] == sym["kind"]]  # fmt: skip
        if not ranked:
            print("no similar code found")
        for _, other in ranked[:3]:
            print(f"--- {index.label(other)}  (similar text)")
            print("\n".join(index.text[other].splitlines()[:25]))
    return 0


def cmd_outline(index: Index, args: list[str]) -> int:
    rel = args[0].lstrip("./")
    rows = sorted((m["line"], m) for m in index.symbols.values()
                  if m["file"].endswith(rel) and m["kind"] != "module")  # fmt: skip
    if not rows:
        print(f"no Python file {rel!r} in the index")
        return 0
    print(rows[0][1]["file"])
    for line, sym in rows[:150]:
        depth = sym["qual"].count(".")
        print(f"{line:5d}  {'    ' * depth}{sym['sig']}")
    return 0


def cmd_trace(index: Index, args: list[str]) -> int:
    text = " ".join(args) if args else sys.stdin.read()
    frames = re.findall(r'File "([^"]+\.py)", line (\d+)(?:, in (\w+))?', text)
    seen = []
    for path, line, name in frames:
        hits = [s for s in index.find(f"{path.split('site-packages/')[-1]}:{line}")] or [
            s for s in index.find(name or "") if index.symbols[s]["file"].endswith(os.path.basename(path))]  # fmt: skip
        for sid in hits[:1]:
            if sid not in seen:
                seen.append(sid)
    if not seen:
        names = [n for n in dict.fromkeys(IDENT.findall(text)) if index.find(n)][:8]
        if not names:
            print("no traceback frames or known names in the text; use: cg.py locate WORDS")
            return 0
        seen = [index.find(n)[0] for n in names]
    print("in call order, innermost last:")
    for sid in seen[-10:]:
        print("  " + index.label(sid))
    return 0


# ---- type-aware lookups (bundled Jedi and pyflakes) -------------------------------------
def vendor() -> bool:
    """Make the bundled packages importable; False if the bundle did not travel with us."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "cg_vendor.txt"), os.path.join(here, "..", "assets", "cg_vendor.txt")):
        if not os.path.isfile(path):
            continue
        info = os.stat(path)
        target = os.path.join(tempfile.gettempdir(), f"cg_vendor_{info.st_size}")
        if not os.path.isdir(os.path.join(target, "jedi")):
            import base64
            import io
            import zipfile

            try:
                with open(path, encoding="ascii") as handle:
                    blob = base64.b64decode(handle.read())
                scratch = f"{target}.{os.getpid()}"
                with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                    archive.extractall(scratch)
                os.replace(scratch, target)
            except (OSError, ValueError, zipfile.BadZipFile):
                if not os.path.isdir(os.path.join(target, "jedi")):
                    continue
        if target not in sys.path:
            sys.path.insert(0, target)
        return True
    return False


def name_column(line_text: str, name: str) -> int | None:
    match = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", line_text)
    return match.start() if match else None


def jedi_script(root: str, rel: str):
    import jedi

    path = os.path.join(root, rel)
    with open(path, encoding="utf-8", errors="replace") as handle:
        source = handle.read()
    return jedi.Script(source, path=path, project=jedi.Project(root)), source.splitlines()


def cmd_refs(index: Index, args: list[str], root: str = "") -> int:
    sid = pick(index, args[0])
    if not sid:
        return 0
    if not vendor():
        print("(type-aware lookup is unavailable here; name-based callers instead)")
        return cmd_callers(index, args)
    root = root or repo_root()
    sym = index.symbols[sid]
    name = sym["qual"].split(".")[-1]
    try:
        script, lines = jedi_script(root, sym["file"])
        column = name_column(lines[sym["line"] - 1], name)
        found = script.get_references(sym["line"], column or 0, scope="project") if column is not None else []
    except Exception as exc:  # noqa: BLE001 - never worse than the name-based answer
        print(f"(type-aware lookup failed: {type(exc).__name__}; name-based callers instead)")
        return cmd_callers(index, args)
    rows, tests = [], Counter()
    for ref in found:
        if ref.is_definition() or not ref.module_path:
            continue
        rel = os.path.relpath(str(ref.module_path), root).replace("\\", "/")
        if rel.startswith(".."):
            continue
        if is_test_path(rel):
            tests[rel] += 1
            continue
        inside = index.find(f"{rel}:{ref.line}")
        where = index.symbols[inside[0]]["qual"] if inside else "(module level)"
        rows.append((rel, ref.line, where, (ref.get_line_code() or "").strip()[:90]))
    print(f"{sym['qual']} ({sym['file']}:{sym['line']}) has {len(rows)} references in the source"
          + (f" and {sum(tests.values())} times in {len(tests)} test files" if tests else ""))  # fmt: skip
    grouped: dict[tuple[str, str], list] = {}
    for rel, line, where, text in rows:
        if text.startswith(("from ", "import ")):
            continue  # an import is not a use
        grouped.setdefault((rel, where), []).append((line, text))
    for (rel, where), hits in list(grouped.items())[:15]:
        more = f"  (+{len(hits) - 1} more in this function)" if len(hits) > 1 else ""
        print(f"  {rel}:{hits[0][0]}  in {where}:  {hits[0][1]}{more}")
    if len(grouped) > 15:
        print(f"  ... {len(grouped) - 15} more functions")
    if tests:
        print("  tests: " + ", ".join(f for f, _ in tests.most_common(3)))
    return 0


def cmd_whatis(index: Index, args: list[str], root: str = "") -> int:
    match = re.match(r"(.+\.py):(\d+)$", args[0].strip())
    if not match or len(args) < 2:
        print('usage: cg.py whatis path/to/file.py:LINE NAME   (NAME is a name on that line, e.g. "field" or "self.send")')
        return 0
    if not vendor():
        print("(type lookup is unavailable here; use: cg.py show NAME)")
        return 0
    root = root or repo_root()
    rel, line, name = match.group(1).lstrip("./"), int(match.group(2)), args[1].strip("`'\"()")
    try:
        script, lines = jedi_script(root, rel)
        if not 1 <= line <= len(lines):
            print(f"{rel} has {len(lines)} lines")
            return 0
        last = name.split(".")[-1]
        start = name_column(lines[line - 1], name) if "." not in name else lines[line - 1].find(name)
        if start is None or start < 0:
            print(f"{name!r} is not on line {line} of {rel}: {lines[line - 1].strip()[:100]}")
            return 0
        column = start + len(name) - len(last)
        kinds = script.infer(line, column)
        places = script.goto(line, column, follow_imports=True)
    except Exception as exc:  # noqa: BLE001
        print(f"(type lookup failed: {type(exc).__name__}: {str(exc)[:100]})")
        return 0
    if not kinds and not places:
        print(f"{name}: could not be resolved statically")
        return 0

    def place(item) -> str:
        if not item.module_path:
            return "built-in"
        path = os.path.relpath(str(item.module_path), root).replace("\\", "/")
        return (f"{path}:{item.line}" if not path.startswith("..")
                else f"{item.module_name} (installed package), line {item.line}")  # fmt: skip

    for item in places[:2]:
        text = f"{name} is defined at {place(item)} as {item.type} {item.full_name or item.name}"
        try:
            signatures = item.get_signatures()
        except Exception:  # noqa: BLE001
            signatures = []
        if signatures and item.type in ("function", "class"):
            text += f"\n  signature: {signatures[0].to_string()[:200]}"
        doc = (item.docstring(raw=True) or "").strip().split("\n")[0][:120]
        print(text + (f"\n  doc: {doc}" if doc else ""))
    types = [f"{k.full_name or k.name} ({place(k)})" for k in kinds[:3] if k.type in ("instance", "class")]
    if types:
        print("  type: " + "; ".join(types))
    return 0


def changed_files(root: str) -> list[str]:
    try:
        done = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                              text=True, timeout=10, check=False)  # fmt: skip
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line[3:].strip().split(" -> ")[-1] for line in done.stdout.splitlines()
            if line[3:].strip().endswith(".py")]  # fmt: skip


def flakes(source: str, name: str) -> list[tuple[int, str]]:
    """(line, message) for syntax errors and pyflakes findings that are real defects."""
    try:
        tree = ast.parse(source, name)
    except SyntaxError as exc:
        return [(exc.lineno or 0, f"syntax error: {exc.msg}")]
    from pyflakes import checker, messages

    serious = (messages.UndefinedName, messages.UndefinedLocal, messages.UndefinedExport,
               messages.DuplicateArgument, messages.ReturnOutsideFunction,
               messages.UnusedVariable, messages.RedefinedWhileUnused, messages.UnusedImport)  # fmt: skip
    return sorted((m.lineno, m.message % m.message_args) for m in checker.Checker(tree, name).messages
                  if isinstance(m, serious))  # fmt: skip


def cmd_check(index: Index, args: list[str], root: str = "") -> int:
    root = root or repo_root()
    files = [a.lstrip("./") for a in args] or changed_files(root)
    if not files:
        print("no edited Python files (git status is clean); name a file: cg.py check path/to/file.py")
        return 0
    have_flakes = vendor()
    total = 0
    for rel in files[:8]:
        path = os.path.join(root, rel)
        try:
            with open(path, encoding="utf-8", errors="replace") as handle:
                now = handle.read()
        except OSError:
            print(f"{rel}: not found")
            continue
        try:
            before = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=root, capture_output=True,
                                    text=True, timeout=10, check=False)  # fmt: skip
            old = before.stdout if before.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            old = ""
        if have_flakes:
            known = Counter(message for _, message in flakes(old, rel)) if old else Counter()
            fresh = []
            for line, message in flakes(now, rel):
                if known[message] > 0:
                    known[message] -= 1  # was already there before the edit
                else:
                    fresh.append((line, message))
        else:
            try:
                ast.parse(now, rel)
                fresh = []
            except SyntaxError as exc:
                fresh = [(exc.lineno or 0, f"syntax error: {exc.msg}")]
        total += len(fresh)
        for line, message in fresh[:6]:
            print(f"{rel}:{line}  {message}")
        if len(fresh) > 6:
            print(f"{rel}: ... {len(fresh) - 6} more")
    if not total:
        print(f"no new problems in {', '.join(files[:8])}"
              + ("" if have_flakes else " (syntax only: the checker bundle is missing)"))  # fmt: skip
    return 0


# ---- run: what really executes ------------------------------------------------------------
# The child process below runs the test or code under a profiler and writes what it saw as
# JSON. It is a string because it must run with the repository's interpreter and imports.
RUN_CHILD = r"""
import json, os, signal, sys, traceback
root, mode, target, out, limit = sys.argv[1:6]
root = os.path.realpath(root)
os.chdir(root)
for extra in (os.path.join(root, "src"), root):
    if os.path.isdir(extra) and extra not in sys.path:
        sys.path.insert(0, extra)
SKIP = ("site-packages", ".venv", ".tox", "node_modules")
known, calls, state = {}, {}, {"error": None, "stack": [], "tests": {}, "notes": []}

def classify(filename):
    kind = known.get(filename)
    if kind is None:
        real = os.path.realpath(filename)
        rel = real[len(root) + 1:] if real.startswith(root + os.sep) else None
        parts = rel.split(os.sep) if rel else []
        if not rel or any(p in SKIP for p in parts) or not rel.endswith(".py"):
            kind = ""
        elif (parts[-1].startswith("test_") or parts[-1].endswith("_test.py")
              or parts[-1] == "conftest.py" or "tests" in parts or "test" in parts):
            kind = ""
        else:
            kind = rel
        known[filename] = kind
    return kind

def profile(frame, event, arg):
    if event != "call":
        return
    code = frame.f_code
    rel = classify(code.co_filename)
    if not rel or code.co_name in ("<module>", "<genexpr>", "<listcomp>", "<lambda>"):
        return
    key = (rel, code.co_firstlineno, getattr(code, "co_qualname", code.co_name))
    record = calls.get(key)
    if record is not None:
        record[1] += 1
        return
    if len(calls) >= 3000:
        return
    depth, back = 0, frame.f_back
    while back is not None:
        name = back.f_code.co_filename
        if name.startswith("<frozen importlib"):
            return  # runs while a module is being imported: definitions, not behaviour
        if classify(name):
            depth += 1
        back = back.f_back
    calls[key] = [len(calls), 1, depth]

def frames_of(tb):
    rows = []
    for item in traceback.extract_tb(tb):
        real = os.path.realpath(item.filename)
        if real.startswith(root + os.sep) and "site-packages" not in real and os.path.isfile(real):
            rows.append([real[len(root) + 1:], item.lineno, item.name, (item.line or "").strip()[:120]])
    return rows[-8:]

def record_error(kind, value, tb):
    text = "".join(traceback.format_exception_only(kind, value)).strip()
    state["error"] = text[:600]
    state["stack"] = frames_of(tb)

def on_alarm(signum, frame):
    rows, back = [], frame
    while back is not None:
        rel = classify(back.f_code.co_filename)
        if rel:
            rows.append([rel, back.f_lineno, back.f_code.co_name, ""])
        back = back.f_back
    state["stack"] = rows[:8][::-1]
    state["error"] = "still running after %s s; stopped. It was executing the frames below" % limit
    finish(3)

def finish(code):
    sys.setprofile(None)
    printed = state.pop("printed", None)
    if printed is not None:
        state["output"] = printed.getvalue()[-1500:]
    state["calls"] = [[k[0], k[1], k[2], v[0], v[1], v[2]] for k, v in calls.items()]
    with open(out, "w") as handle:
        json.dump(state, handle)
    os._exit(code)

signal.signal(signal.SIGALRM, on_alarm)
signal.alarm(max(int(float(limit)), 1))
sink = open(os.devnull, "w")
real_out, real_err = sys.stdout, sys.stderr
try:
    if mode == "test":
        import pytest

        class Watch:
            @pytest.hookimpl(hookwrapper=True)
            def pytest_runtest_protocol(self, item, nextitem):
                sys.setprofile(profile)
                yield
                sys.setprofile(None)

            def pytest_runtest_logreport(self, report):
                if report.when == "call" or report.outcome != "passed":
                    state["tests"][report.outcome] = state["tests"].get(report.outcome, 0) + 1

            def pytest_exception_interact(self, node, call, report):
                if state["error"] is None and call.excinfo is not None:
                    record_error(call.excinfo.type, call.excinfo.value, call.excinfo.tb)

            def pytest_collectreport(self, report):
                if report.failed:
                    state["notes"].append(str(report.longrepr)[-500:])

        sys.stdout = sys.stderr = sink
        code = pytest.main(["-x", "-q", "-p", "no:cacheprovider", "-o", "addopts=", target],
                           plugins=[Watch()])
        state["exit"] = int(code)
    else:
        import io
        printed = io.StringIO()
        sys.stdout = sys.stderr = printed
        state["printed"] = printed
        sys.argv = [target]
        try:
            if mode == "code":
                program = compile(target, "<code>", "exec")
                sys.setprofile(profile)
                exec(program, {"__name__": "__main__"})
            else:
                import runpy
                sys.setprofile(profile)
                runpy.run_path(target, run_name="__main__")
        except SystemExit:
            pass
        except BaseException:
            sys.setprofile(None)
            record_error(*sys.exc_info())
except BaseException:
    sys.setprofile(None)
    state["notes"].append(traceback.format_exc()[-600:])
finish(0)
"""


def cmd_run(index: Index, args: list[str], root: str = "") -> int:
    root = root or repo_root()
    if args[0] == "-c":
        mode, target = "code", " ".join(args[1:])
    elif "::" in args[0] or is_test_path(args[0].split("::")[0]):
        mode, target = "test", args[0]
    elif args[0].endswith(".py") and os.path.isfile(os.path.join(root, args[0])):
        mode, target = "file", args[0]
    else:
        mode, target = "code", " ".join(args)
    limit = float(os.environ.get("CG_RUN_SECONDS", "20"))
    out = os.path.join(tempfile.gettempdir(), f"cg_run_{os.getpid()}.json")
    try:
        done = subprocess.run([sys.executable, "-c", RUN_CHILD, root, mode, target, out, str(limit)],
                              capture_output=True, text=True, timeout=limit + 8, check=False)  # fmt: skip
        tail = (done.stderr or "").strip()[-300:]
    except subprocess.TimeoutExpired:
        tail = "the process did not stop and was killed"
    try:
        with open(out, encoding="utf-8") as handle:
            state = json.load(handle)
        os.remove(out)
    except (OSError, ValueError):
        print(f"could not run {target!r}: {tail or 'no output'}")
        return 0
    tests = state.get("tests") or {}
    if mode == "test" and not tests and not state.get("error"):
        note = (state.get("notes") or [tail or "pytest collected nothing"])[-1].strip().splitlines()
        print(f"no test ran for {target!r}: " + " | ".join(note[-3:])[:400])
        print("give one test as path/to/test_file.py::test_name (see: cg.py tests NAME)")
        return 0
    if tests:
        print("result: " + ", ".join(f"{n} {k}" for k, n in sorted(tests.items())))
    if state.get("error"):
        print("error: " + " | ".join(state["error"].splitlines()[-3:]))
        if state.get("stack"):
            print("where (innermost last):")
            for rel, line, name, text in state["stack"]:
                print(f"  {rel}:{line}  {name}" + (f"    {text}" if text else ""))
    elif not tests:
        print("result: finished without an error")
    output = (state.get("output") or "").strip()
    if output:
        lines = output.splitlines()
        print("printed:" + ("" if len(lines) <= 12 else f" (last 12 of {len(lines)} lines)"))
        for line in lines[-12:]:
            print("  " + line[:200])
    calls = sorted(state.get("calls") or [], key=lambda c: c[3])
    if not calls:
        print("no function of the repository's source was executed")
        return 0
    floor = min(c[5] for c in calls)
    print(f"executed {len(calls)} source functions, in order of first call (indent = call depth):")
    for rel, line, name, _, count, depth in calls[:40]:
        print(f"  {'  ' * min(depth - floor, 6)}{rel}:{line}  {name}" + (f"  x{count}" if count > 1 else ""))
    if len(calls) > 40:
        files = Counter(c[0] for c in calls[40:])
        print(f"  ... {len(calls) - 40} more, mostly in " + ", ".join(f for f, _ in files.most_common(3)))
    return 0


def _by_name_all(self: Index, name: str) -> list[str]:
    return [s for s, m in self.symbols.items() if m["qual"].split(".")[-1] == name and m["kind"] != "module"]


Index.by_name_all = _by_name_all  # works on a cached index too

COMMANDS = {"locate": cmd_locate, "show": cmd_show, "callers": cmd_callers, "tests": cmd_tests,
            "siblings": cmd_siblings, "outline": cmd_outline, "trace": cmd_trace, "run": cmd_run,
            "refs": cmd_refs, "whatis": cmd_whatis, "check": cmd_check}  # fmt: skip


def repo_root() -> str:
    """The repository to index. A skill script does not start inside it, so look around."""
    here = os.path.dirname(os.path.abspath(__file__))
    seen, candidates = set(), []
    for path in [os.environ.get("CG_ROOT", ""), *os.environ.get("PYTHONPATH", "").split(os.pathsep),
                 "/workspace", os.environ.get("PWD", ""), os.getcwd()]:  # fmt: skip
        path = os.path.abspath(path) if path else ""
        if path and path not in seen and os.path.isdir(path) and not here.startswith(path + os.sep + "scripts"):
            seen.add(path)
            candidates.append(path)
    for path in candidates:
        if os.path.exists(os.path.join(path, ".git")):
            return path

    def python_files(path: str) -> int:
        count = 0
        for folder, dirs, files in os.walk(path):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
            count += sum(1 for f in files if f.endswith(".py") and os.path.join(folder, f) != here)
            if count > 200:
                break
        return count

    return max(candidates, key=python_files, default=os.getcwd())


def arguments(argv: list[str]) -> list[str]:
    """Forgiving argument handling: callers pass "locate foo bar" as one string, put the
    command after other items, or leave it out."""
    words = []
    argv = [a.strip().strip("\"'`") for a in argv if a.strip().strip("\"'`")]
    for item in argv:
        words.extend(item.split() if not words and " " in item and item.split()[0] in COMMANDS else [item])
    while words and words[0] not in COMMANDS and (words[0].startswith("-") or words[0].endswith("cg.py")):
        words.pop(0)
    if words and words[0] not in COMMANDS:
        words.insert(0, "locate")  # bare words: treat as a search
    return words


def fix_role() -> int:
    """In a bundle whose agent also edits, ``cg_role.txt`` beside this script holds ``fix N``:
    from the N-th call on, the note tells the agent to edit instead of to write a report."""
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cg_role.txt"), encoding="utf-8") as handle:
            role, _, count = handle.read().strip().partition(" ")
        return int(count) if role == "fix" else 0
    except (OSError, ValueError):
        return 0


def call_note(root: str) -> str:
    """Count the calls of this episode in a temp file and remind the caller of the budget.

    The model cannot count its own tool calls and the harness ends a run at its cap without a
    final turn, so the script says when it is time to stop (CG_CALLS, default 6).
    """
    budget = int(os.environ.get("CG_CALLS", "6"))
    fix_after = fix_role()
    if fix_after:
        budget = fix_after
    if budget <= 0:
        return ""
    path = os.path.join(tempfile.gettempdir(), "cg_calls_" + hashlib.sha1(root.encode()).hexdigest()[:10])
    try:
        if time.time() - os.path.getmtime(path) > 900:  # a leftover from an earlier episode
            os.remove(path)
        with open(path, encoding="utf-8") as handle:
            used = int(handle.read().strip() or 0)
    except (OSError, ValueError):
        used = 0
    used += 1
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(str(used))
    except OSError:
        return ""
    if fix_after:
        return f"[cg call {used}: enough searching. Edit the source file now with edit_file.]" if used >= budget else ""
    if used >= budget:
        return f"[cg call {used}: your tool calls are used up. Write the report now; do not call a tool again.]"
    if used >= budget - 2:
        return f"[cg call {used}: at most {budget - used} more tool call(s), then write the report.]"
    return ""


def main(argv: list[str]) -> int:
    root = repo_root()
    try:
        return dispatch(argv, root)
    finally:
        note = call_note(root)
        if note:
            print(note)


def dispatch(argv: list[str], root: str) -> int:
    argv = arguments(argv)
    if len(argv) < 1 or (len(argv) < 2 and argv[0] not in ("trace", "check")):
        print(__doc__.split("\n\n")[1])
        return 1
    if argv[0] == "run":  # needs no index
        return cmd_run(Index(), argv[1:], root)
    if argv[0] == "check":
        return cmd_check(Index(), argv[1:], root)
    index = load(root)
    if len(index.symbols) < 3:
        print(f"no Python sources found under {root}; use read_file")
        return 1
    if argv[0] in ("refs", "whatis"):
        return COMMANDS[argv[0]](index, argv[1:], root)
    return COMMANDS[argv[0]](index, argv[1:])


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except BrokenPipeError:
        sys.exit(0)
