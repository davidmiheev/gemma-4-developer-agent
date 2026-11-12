from gda import sft


def trace(prompts):
    steps = [
        {"source": "system", "message": "SYS"},
        {"source": "user", "message": "ISSUE"},
    ]
    for i, prompt in enumerate(prompts):
        steps.append(
            {
                "source": "agent",
                "message": f"think {i}",
                "tool_calls": [
                    {
                        "tool_call_id": f"c{i}",
                        "function_name": "run_command",
                        "arguments": {"command": f"ls {i}"},
                    }
                ],
                "observation": {"content": f"out {i}"},
                "metrics": {"prompt_tokens": prompt},
            }
        )
    steps.append({"source": "agent", "message": "done", "metrics": {"prompt_tokens": 100}})
    return {"steps": steps}


def test_trace_examples_grow_the_history():
    examples = sft.examples_from_trace(trace([1000, 2000, 3000]))
    assert len(examples) == 3
    assert [m["role"] for m in examples[0]["messages"]] == ["system", "user"]
    assert [m["role"] for m in examples[2]["messages"]] == [
        "system", "user", "assistant", "tool", "assistant", "tool"
    ]  # fmt: skip
    target = examples[1]["target"]
    assert target["reasoning_content"] == "think 1"
    assert target["tool_calls"][0]["function"]["arguments"] == '{"command": "ls 1"}'
    assert examples[2]["messages"][3] == {"role": "tool", "tool_call_id": "c0", "content": "out 0"}


def test_trace_examples_stop_at_compaction():
    assert len(sft.examples_from_trace(trace([8000, 14000, 3000, 4000]))) == 2


def test_calls_are_grouped_by_conversation_and_ordered():
    def call(ts, issue, text):
        return {
            "ts": ts,
            "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": issue}],
            "tools": [{"type": "function"}],
            "response": {"content": text},
        }

    calls = [call(3, "A", "a2"), call(1, "A", "a1"), call(2, "B", "b1"),
             {"ts": 4, "messages": [], "response": {}}]  # fmt: skip
    grouped = sft.examples_from_calls(calls)
    assert sorted(len(v) for v in grouped.values()) == [1, 2]
    two = next(v for v in grouped.values() if len(v) == 2)
    assert [e["target"]["content"] for e in two] == ["a1", "a2"]
