import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import data


def steps_growing():
    # prompt k+1 = prompt k + reply k + tool output
    return [
        {"prompt_token_ids": [1, 2], "completion_token_ids": [10, 11]},
        {"prompt_token_ids": [1, 2, 10, 11, 3], "completion_token_ids": [12]},
        {"prompt_token_ids": [1, 2, 10, 11, 3, 12, 4, 5], "completion_token_ids": [13, 14]},
    ]


def test_growing_history_packs_into_one_sequence():
    (seq,) = data.pack_trajectory(steps_growing())
    assert seq["input_ids"] == [1, 2, 10, 11, 3, 12, 4, 5, 13, 14]
    assert seq["labels"] == [-100, -100, 10, 11, -100, 12, -100, -100, 13, 14]
    assert seq["steps"] == 3


def test_compaction_starts_a_new_sequence():
    steps = [*steps_growing(), {"prompt_token_ids": [1, 9], "completion_token_ids": [15]}]
    first, second = data.pack_trajectory(steps)
    assert first["steps"] == 3
    assert second == {"input_ids": [1, 9, 15], "labels": [-100, -100, 15], "steps": 1}


def test_length_cap_splits_and_drops():
    seqs = data.pack_trajectory(steps_growing(), max_tokens=6)
    assert [s["steps"] for s in seqs] == [2]  # the third step does not fit even alone
    assert all(len(s["input_ids"]) <= 6 for s in seqs)


def test_stats_reports_the_saving():
    out = data.stats([{"steps": steps_growing()}])
    assert out["sequences"] == 1 and out["steps_kept"] == 3
    assert out["tokens_stepwise"] == 4 + 6 + 10 and out["tokens_packed"] == 10
    assert out["supervised_tokens"] == 5


def test_rendered_history_is_supervised_when_a_stop_token_is_given():
    stop = 99
    steps = [
        {"prompt_token_ids": [1, 2], "completion_token_ids": [10, 99]},
        # the server re-rendered the reply as 10, 7, 99 (one extra token), then a tool result
        {"prompt_token_ids": [1, 2, 10, 7, 99, 3], "completion_token_ids": [12, 99]},
    ]
    assert len(data.pack_trajectory(steps)) == 2  # not an exact continuation
    (seq,) = data.pack_trajectory(steps, stop_id=stop)
    assert seq["input_ids"] == [1, 2, 10, 7, 99, 3, 12, 99]
    assert seq["labels"] == [-100, -100, 10, 7, 99, -100, 12, 99]
    assert seq["steps"] == 2


def test_external_steps_stay_separate_and_mask_the_empty_thought(tmp_path):
    import json

    rec = {"id": "x", "instance": "t", "repo": "Owner/Repo", "sft_examples": [
        {"prefix": "a b", "completion_token_ids": [data.CHANNEL_CLOSE, 48, 7]},
        {"prefix": "a b c d", "completion_token_ids": [5, 6]},
    ]}  # fmt: skip
    path = tmp_path / "ext.jsonl"
    path.write_text(json.dumps(rec) + "\n")
    assert next(iter(data.kit_trajectories(path)))["steps"] == []  # no encoder: skipped
    (traj,) = data.kit_trajectories(path, encode=lambda text: [len(w) for w in text.split()])
    assert traj["repository"] == "owner/repo"
    first, second = data.pack_trajectory(traj["steps"], stop_id=50)
    assert first["input_ids"] == [1, 1, data.CHANNEL_CLOSE, 48, 7]
    assert first["labels"] == [-100, -100, -100, 48, 7]
    assert second["labels"] == [-100, -100, -100, -100, 5, 6]


def test_reply_is_rebuilt_in_model_syntax():
    import from_calls

    reply = {"reasoning_content": "Look at it.\n", "content": None, "tool_calls": [{"function": {
        "name": "run_skill_script",
        "arguments": '{"skill_name": "cg", "args": ["locate", "proxy"], "start_line": 3}'}}]}  # fmt: skip
    assert from_calls.completion_text(reply, "...<tool_response|><|channel>thought\n") == (
        'Look at it.\n<channel|><|tool_call>call:run_skill_script{skill_name:<|"|>cg<|"|>,'
        'args:[<|"|>locate<|"|>,<|"|>proxy<|"|>],start_line:3}<tool_call|><|tool_response>')  # fmt: skip
    final = from_calls.completion_text({"reasoning_content": "Done.", "content": "FILE: a.py"},
                                       "<|turn>model\n")  # fmt: skip
    assert final == "<|channel>thought\nDone.<channel|>FILE: a.py<turn|>"
    broken = {"tool_calls": [{"function": {"name": "read_file", "arguments": '{"filepath": '}}]}
    assert from_calls.completion_text(broken, "") is None


def test_skipped_steps_are_context_only():
    first = {"prompt_token_ids": [1, 2], "completion_token_ids": [7, 50], "skip": True}
    second = {"prompt_token_ids": [1, 2, 7, 50, 3], "completion_token_ids": [8, 9]}
    (seq,) = data.pack_trajectory([first, second], 100, stop_id=50)
    assert seq["input_ids"] == [1, 2, 7, 50, 3, 8, 9]
    assert seq["labels"] == [data.IGNORE] * 5 + [8, 9]
    assert data.pack_trajectory([first], 100, stop_id=50) == []  # nothing left to train on


def test_steps_shared_by_all_runs_are_marked():
    import from_calls

    call = lambda name, **args: {"tool_calls": [{"function": {"name": name, "arguments": args}}]}
    # Same action whatever the thinking and the argument order; the runs part at step 2.
    a = [{"action": from_calls.action_key({**call("grep", q="x", path="."), "reasoning": "one"})},
         {"action": from_calls.action_key(call("read_file", path="a.py"))}]  # fmt: skip
    b = [{"action": from_calls.action_key({**call("grep", path=".", q="x"), "reasoning": "two"})},
         {"action": from_calls.action_key(call("read_file", path="b.py"))}]  # fmt: skip
    assert from_calls.mark_shared([a, b]) == 2
    assert [s.get("shared", False) for s in a] == [True, False]
    assert from_calls.mark_shared([a]) == 0
