"""Training sequences for supervised LoRA training, with loss on assistant turns only.

Input records are trajectories: an ordered list of steps, each with the token ids the server
was given (``prompt_token_ids``) and the ids of the model's reply (``completion_token_ids``).

Training one example per step re-reads the whole history at every step. Two ways to pack:

* exact: where the prompt of step k+1 starts with the prompt of step k followed by its reply
  token for token, both go into one sequence. On served Gemma 4 data this never happens: the
  server re-renders past replies (an extra newline before the tool call, arguments in sorted
  order), so the history is not the generated tokens.
* rendered (``stop_id`` given): where the prompt of step k+1 starts with the prompt of step k,
  the re-rendered reply inside it, up to and including the first ``stop_id`` token
  (``<|tool_response>``), is supervised instead of the generated reply. The last step of a
  stretch keeps its exact reply. One forward pass then covers a whole stretch between
  compactions, at the price of training earlier turns on the re-rendered surface form.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

IGNORE = -100


def _starts_with(seq: list[int], head: list[int]) -> bool:
    return len(seq) >= len(head) and seq[: len(head)] == head


def pack_trajectory(
    steps: list[dict[str, Any]], max_tokens: int = 16384, stop_id: int | None = None
) -> list[dict[str, Any]]:
    """Pack consecutive steps into sequences ``{"input_ids", "labels", "steps"}``.

    Without ``stop_id`` only exact continuations are merged. With it, see the module docstring.
    A step that does not fit ``max_tokens`` on its own is dropped.
    """
    sequences: list[dict[str, Any]] = []
    prompt_prev: list[int] = []  # prompt of the last step in the open sequence
    reply_prev: list[int] = []
    labels: list[int] = []  # labels for prompt_prev (the reply is appended at flush)
    count = 0
    head_prev = 0  # leading reply tokens of the open step that are not supervised
    skip_prev = False  # the open step is context only (``skip``): its reply is not supervised

    def flush() -> None:
        nonlocal prompt_prev, reply_prev, labels, count, head_prev, skip_prev
        if count:
            head = len(reply_prev) if skip_prev else head_prev
            full = labels + [IGNORE] * head + list(reply_prev[head:])
            if any(x != IGNORE for x in full):
                sequences.append(
                    {"input_ids": prompt_prev + reply_prev, "labels": full, "steps": count}
                )
        prompt_prev, reply_prev, labels, count, head_prev, skip_prev = [], [], [], 0, 0, False

    for step in steps:
        prompt, reply = list(step["prompt_token_ids"]), list(step["completion_token_ids"])
        if not reply or len(prompt) + len(reply) > max_tokens:
            flush()
            continue
        merged = False
        if count and not step.get("separate"):
            exact = prompt_prev + reply_prev
            if skip_prev and _starts_with(prompt, prompt_prev):
                labels = labels + [IGNORE] * (len(prompt) - len(prompt_prev))
                merged = True
            elif _starts_with(prompt, exact):
                labels = labels + list(reply_prev) + [IGNORE] * (len(prompt) - len(exact))
                merged = True
            elif stop_id is not None and _starts_with(prompt, prompt_prev):
                start = len(prompt_prev)
                try:
                    end = prompt.index(stop_id, start) + 1
                except ValueError:
                    end = None
                if end is not None:
                    labels = labels + prompt[start:end] + [IGNORE] * (len(prompt) - end)
                    merged = True
        if not merged:
            flush()
            labels = [IGNORE] * len(prompt)
        prompt_prev, reply_prev = prompt, reply
        head_prev = int(step.get("unsupervised_head", 0))
        skip_prev = bool(step.get("skip"))
        count += 1
        if step.get("separate"):
            flush()
    flush()
    return sequences


CHANNEL_CLOSE = 101  # <channel|>: ends the thought channel


def kit_trajectories(path: str | Path, encode=None) -> Iterator[dict[str, Any]]:
    """Trajectories from a ``lora_*.jsonl`` file of the public verification kit.

    Native records carry the served prompt as token ids. External records (other models' runs,
    converted) carry it as text: pass ``encode`` (text -> ids, no special tokens added) to use
    them; without it their steps are skipped. Their replies mostly start by closing an empty
    thought channel, because the source runs had no reasoning; that token is marked
    unsupervised so the adapter is not taught to skip thinking.

    A record's optional ``weight`` (default 1) scales its loss; RL data puts the run's
    advantage there (``gda.rl``), with ``reward`` and ``group`` (the runs it is compared
    with). A step marked ``shared`` is kept as context but not trained on.
    """
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            steps = []
            for e in rec.get("sft_examples", []):
                reply = e.get("completion_token_ids")
                prompt = e.get("prompt_token_ids")
                if not reply:
                    continue
                if not prompt and encode is not None and e.get("prefix"):
                    prompt = encode(e["prefix"])
                    step = {"prompt_token_ids": prompt, "completion_token_ids": reply,
                            "separate": True,
                            "unsupervised_head": int(reply[0] == CHANNEL_CLOSE)}  # fmt: skip
                elif prompt:
                    step = {"prompt_token_ids": prompt, "completion_token_ids": reply}
                    if e.get("shared"):  # every run of the task did the same up to here
                        step["skip"] = True
                else:
                    continue
                steps.append(step)
            yield {"id": rec.get("id"), "task": rec.get("task_id") or rec.get("instance"),
                   "repository": (rec.get("repository") or rec.get("repo") or "").lower(),
                   "weight": float(rec.get("weight", 1.0)), "reward": rec.get("reward"),
                   "group": rec.get("group"), "steps": steps}  # fmt: skip


def split_by_repository(
    trajectories: Iterable[dict[str, Any]], holdout_share: float = 0.1
) -> tuple[list[dict], list[dict]]:
    """Deterministic train / validation split that keeps a repository on one side."""
    import hashlib

    train, valid = [], []
    for traj in trajectories:
        # RL records are held out by task (all runs of a task on one side): there are too few
        # repositories in a round of rollouts to hold a whole one out.
        key = traj.get("group") or traj.get("repository")
        digest = hashlib.sha256(str(key).encode()).digest()
        (valid if digest[0] / 255.0 < holdout_share else train).append(traj)
    return train, valid


def stats(
    trajectories: Iterable[dict[str, Any]], max_tokens: int = 16384, stop_id: int | None = None
) -> dict[str, Any]:
    """Cost of step-wise training against packed training, in tokens read by the model."""
    steps = stepwise = packed = sequences = supervised = kept = 0
    for traj in trajectories:
        for step in traj["steps"]:
            steps += 1
            size = len(step["prompt_token_ids"]) + len(step["completion_token_ids"])
            if size <= max_tokens:
                stepwise += size
        for seq in pack_trajectory(traj["steps"], max_tokens, stop_id):
            sequences += 1
            kept += seq["steps"]
            packed += len(seq["input_ids"])
            supervised += sum(label != IGNORE for label in seq["labels"])
    return {
        "steps": steps, "steps_kept": kept, "sequences": sequences,
        "tokens_stepwise": stepwise, "tokens_packed": packed,
        "saving": round(stepwise / packed, 1) if packed else None,
        "supervised_tokens": supervised,
    }  # fmt: skip


if __name__ == "__main__":
    import sys

    cap = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
    stop = int(sys.argv[3]) if len(sys.argv) > 3 else None
    print(json.dumps(stats(kit_trajectories(sys.argv[1]), cap, stop), indent=1))
