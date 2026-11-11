# Experiment log

One row per leaderboard submission and one per local evaluation run. Paste the `zip_sha256`
and `git_commit` from `dist/<name>/manifest.json` so every score can be traced to exact files.

GPU quota: 30 h/week, L4x4 billed at 2x, so 15 L4x4-hours per week. Resets Saturdays 00:00 UTC.

## Leaderboard submissions

| Date (UTC) | Submission dir | Git commit | Zip sha256 (first 12) | Model / adapter | Cap (min) / calls | Runtime (h) | Public score | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-10 23:46 | `baseline_31b` | `dc6b101` | `466baebd9f10` | 31B / none | 4.5 / 40 | under 12 (queue + run; exact runtime not exposed) | 0.15 | Kaggle ref 58217293. First submission; ran and scored without a pre-check. About 9 of ~58 public tasks |

## Local evaluations

| Date | Submission dir | Git commit | Task split | Resolved | Non-empty patch | Gold-file hit | Median min/task | Timeouts | L4x4-hours | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-11 | controls (no model) | `6824f4d` | all 129 | gold 127, empty 2 | | | | | 0 (CPU) | `gda-controls-all`. 125 gradable tasks |
| 2026-11-11 | `baseline_31b` | `6824f4d` | 2 dev tasks | 1/2 | 2/2 | 2/2 | 259 s agent | 0 | 0.45 total | `gda-dev-c1`, smoke run. 1 command timeout cost 102 s |
| 2026-11-11 | `refs/budget_fit` | `6824f4d` | 2 dev tasks | 1/2 | 2/2 | 2/2 | 150 s agent | 0 | (same kernel) | `gda-dev-c1` |

## Findings

2026-11-11, from the four traces of `gda-dev-c1` (too few runs for rates; these are mechanisms):

- **Malformed tool calls are common.** 11 of 112 tool calls were malformed. Gemma's tool-call
  syntax delimits strings with `<|"|>`; the model sometimes closes a string with a backtick or a
  plain quote instead, and the parser then swallows the following arguments
  (`filepath: "src/requests/models.py`,start_line:184"`, or an `edit_file` with no `old_string`
  when the text ends in `"""`). The model repeats the same broken call 2-4 times.
- **`write_file` cannot write outside `/workspace`.** Our baseline prompt told the agent to put
  scratch files in `/tmp`, which fails with `FileWriteError` every time.
- **One hanging command can take a third of the budget.** A repro of an infinite recursion ran
  into the 90 s command timeout inside a 270 s task.
- **Context compaction is expensive.** It triggers at about 14.3k prompt tokens (around the 25th
  tool call), takes 15-25 s, and the agent then forgets details such as the name of its own
  scratch file.
- **Time splits roughly evenly** between generating about 4-8k output tokens and re-reading a
  prompt that grows to 14k tokens; nothing is served from cache (`cached_tokens` is 0).
- Startup on Kaggle L4x4: 58 s harness install + 386 s vLLM load = 7.4 min before the first task.
  Per-task setup is 5-30 s; grading adds up to 100 s on `requests` but is not counted by the scorer.

## Decisions

Record what was adopted or dropped, with the paired comparison that justified it.
