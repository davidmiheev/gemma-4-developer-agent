"""Offline questions about the public trajectory kit (data/kit, not in the repository).

    python scripts/kit_probe.py tools      which tools the trajectories call (graph tools?)
    python scripts/kit_probe.py late       what an 8k cap drops, by kind of step
    python scripts/kit_probe.py trim       steps kept if every tool output is capped in length
    python scripts/kit_probe.py pairs      solved / unsolved pairs usable for preference training
"""

from __future__ import annotations

import collections
import glob
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import render

import data as data_mod

KIT = ROOT / "data" / "kit"
EXT = ROOT / "data" / "kit_ext"
GRAPH = {"get_code_neighbors", "search_similar_code", "get_code_subgraph"}
EDITS = {"edit_file", "write_file"}
TOKENIZER_GLOB = "/root/.cache/kagglehub/models/google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/*"


def records(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def step_calls(rec: dict) -> list[list[str]]:
    """Tool names called at each step of a trajectory (native and external layouts)."""
    if rec.get("messages"):  # external: one message list for the whole trajectory
        return [
            [c["function"]["name"] for c in m.get("tool_calls") or []]
            for m in rec["messages"]
            if m.get("role") == "assistant"
        ]
    return [
        [c["function"]["name"] for c in (e.get("response_message") or {}).get("tool_calls") or []]
        for e in rec.get("sft_examples", [])
    ]


def tools(files: list[Path]) -> None:
    for path in files:
        counts: collections.Counter = collections.Counter()
        total = with_graph = 0
        first_graph = []
        for rec in records(path):
            total += 1
            names = [n for step in step_calls(rec) for n in step]
            counts.update(names)
            hits = [i for i, n in enumerate(names) if n in GRAPH]
            if hits:
                with_graph += 1
                first_graph.append(hits[0] + 1)
        calls = sum(counts.values()) or 1
        print(f"\n{path.name}: {total} trajectories, {calls} calls")
        for name, n in counts.most_common():
            print(f"  {name:22s} {n:6d}  {100 * n / calls:4.1f}%")
        print(f"  trajectories with a graph call: {with_graph} of {total}"
              + (f"; median position of the first: {statistics.median(first_graph)}" if first_graph else ""))  # fmt: skip


def late(cap: int = 8192) -> None:
    kept: collections.Counter = collections.Counter()
    seen: collections.Counter = collections.Counter()
    for rec in records(KIT / "lora_native_resolved.jsonl"):
        for example in rec["sft_examples"]:
            names = {c["function"]["name"] for c in (example["response_message"].get("tool_calls") or [])}
            kind = ("edit" if names & EDITS else "submit" if "submit_patch" in names
                    else "graph" if names & GRAPH else "explore")  # fmt: skip
            seen[kind] += 1
            if example["prompt_tokens"] + example["completion_tokens"] <= cap:
                kept[kind] += 1
    print(f"steps that fit a {cap}-token cap, native solved trajectories")
    for kind in seen:
        print(f"  {kind:8s} {kept[kind]:5d} of {seen[kind]:5d}  ({100 * kept[kind] / seen[kind]:.0f}%)")


def trim(char_caps: list[int], token_cap: int = 8192) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(max(glob.glob(TOKENIZER_GLOB)))

    def shorten(text: str, cap: int) -> str:
        if cap <= 0 or len(text) <= cap:
            return text
        head = cap * 2 // 3
        return text[:head] + f"\n[... {len(text) - cap} characters omitted ...]\n" + text[-(cap - head):]

    recs = list(records(KIT / "lora_native_resolved.jsonl"))
    for cap in char_caps:
        steps = kept = sequences = tokens = supervised = edits_kept = edits = touched = outputs = 0
        for rec in recs:
            traj = []
            for example in rec["sft_examples"]:
                messages = json.loads(json.dumps(example["request"]["messages"]))
                for message in messages:
                    if message.get("role") == "tool" and isinstance(message.get("content"), str):
                        outputs += 1
                        touched += len(message["content"]) > cap > 0
                        message["content"] = shorten(message["content"], cap)
                text = render.render_prompt(tokenizer, messages, example["request"].get("tools"))
                ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                traj.append({"prompt_token_ids": ids,
                             "completion_token_ids": example["completion_token_ids"]})  # fmt: skip
                is_edit = any(c["function"]["name"] in EDITS
                              for c in (example["response_message"].get("tool_calls") or []))  # fmt: skip
                edits += is_edit
                edits_kept += is_edit and len(ids) + len(example["completion_token_ids"]) <= token_cap
            steps += len(traj)
            for seq in data_mod.pack_trajectory(traj, token_cap, 50):
                sequences += 1
                kept += seq["steps"]
                tokens += len(seq["input_ids"])
                supervised += sum(x != data_mod.IGNORE for x in seq["labels"])
        print(json.dumps({
            "tool_output_cap_chars": cap or None, "steps": steps, "steps_kept": kept,
            "edit_steps_kept": f"{edits_kept}/{edits}", "sequences": sequences, "tokens": tokens,
            "supervised_tokens": supervised,
            "tool_outputs_shortened": f"{touched}/{outputs}",
        }), flush=True)  # fmt: skip


def pairs() -> None:
    solved = collections.defaultdict(list)
    failed = collections.defaultdict(list)
    for rec in records(KIT / "lora_native_resolved.jsonl"):
        solved[rec["task_id"]].append(rec)
    for rec in records(KIT / "lora_native_unresolved.jsonl"):
        failed[rec["task_id"]].append(rec)
    both = sorted(set(solved) & set(failed))
    print(f"tasks: solved {len(solved)}, unsolved {len(failed)}, in both {len(both)}")
    usable = []
    for task in both:
        for good in solved[task]:
            for bad in failed[task]:
                a, b = good["sft_examples"], bad["sft_examples"]
                k = 0
                while (k < min(len(a), len(b))
                       and a[k]["prompt_token_ids"] == b[k]["prompt_token_ids"]
                       and a[k]["completion_token_ids"] == b[k]["completion_token_ids"]):  # fmt: skip
                    k += 1
                same_prompt = (k < min(len(a), len(b))
                               and a[k]["prompt_token_ids"] == b[k]["prompt_token_ids"])  # fmt: skip
                usable.append({"task": task, "step": k, "same_prompt": same_prompt,
                               "prompt_tokens": a[k]["prompt_tokens"] if k < len(a) else None,
                               "config": (good["configuration"], bad["configuration"])})  # fmt: skip
    ok = [u for u in usable if u["same_prompt"]]
    print(f"solved x unsolved combinations on the same task: {len(usable)}")
    print(f"  diverging from an identical prompt (usable as a preference pair): {len(ok)}"
          f" on {len({u['task'] for u in ok})} tasks")  # fmt: skip
    if ok:
        print("  step where they diverge:", dict(sorted(collections.Counter(u["step"] for u in ok).items())))
        print("  prompt tokens at that step: median", statistics.median(u["prompt_tokens"] for u in ok))
    print("  configurations of the rest:",
          collections.Counter(u["config"] for u in usable if not u["same_prompt"]).most_common(4))  # fmt: skip


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "tools"
    if what == "tools":
        files = [KIT / "lora_native_resolved.jsonl", KIT / "lora_native_unresolved.jsonl",
                 KIT / "lora_external_A.jsonl", *sorted(EXT.glob("lora_external_*.jsonl"))]  # fmt: skip
        tools([f for f in files if f.is_file()])
    elif what == "late":
        late()
    elif what == "trim":
        trim([int(x) for x in sys.argv[2:]] or [0, 4000, 2000, 1000])
    elif what == "pairs":
        pairs()
