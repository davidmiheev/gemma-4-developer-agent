# Experiment log

One row per leaderboard submission and one per local evaluation run. Paste the `zip_sha256`
and `git_commit` from `dist/<name>/manifest.json` so every score can be traced to exact files.

GPU quota: 30 h/week, L4x4 billed at 2x, so 15 L4x4-hours per week. Resets Saturdays 00:00 UTC.

## Leaderboard submissions

| Date (UTC) | Submission dir | Git commit | Zip sha256 (first 12) | Model / adapter | Cap (min) / calls | Runtime (h) | Public score | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-10 23:46 | `baseline_31b` | `dc6b101` | `466baebd9f10` | 31B / none | 4.5 / 40 | under 12 (queue + run; exact runtime not exposed) | 0.15 | Kaggle ref 58217293. First submission; ran and scored without a pre-check. About 9 of ~58 public tasks |
| 2026-11-12 00:19 | `v4_graph` | `d7435f6` | `12b4b2e10229` | 31B / none | 5.3 / 28 | under 12 | 0.10 | Kaggle ref 58254791. About 6 of ~58 public tasks, below the baseline (0.15). Edit-first prompt, no `write_file`, one `search_similar_code` call. Not run locally first (GPU quota spent) |
| 2026-11-13 00:04 | `budget_fit` (reference, `refs/budget_fit`) | `a91131d` | `b33d7836ecf3` | 31B / none | 8 / 28 | under 12 | 0.17 | Kaggle ref 58288491. Best so far (baseline 0.15, `v4_graph` 0.10). Public Budget-Fit bundle by verracodeguacas, unchanged (9 tools, temp 0.2). Reference point for the kit adapter, which was trained on this prompt |
| 2026-11-14 19:27 | `experiments/v3` | `396fb8c` | `27f2fd0a572b` | 31B / none | 8 / 28 | under 12 | 0.17 | Kaggle ref 58353446. Plain prompt with shell recipes and fix-quality rules. Locally 3/7 against Budget-Fit's 2/7; uses all 28 calls, so less time margin than Budget-Fit |
| 2026-11-23 16:53 | `experiments/budget_fit_rl` (packed with the trained weights of `gda-adapters:rl_r0`) | `20e7837` | `aec8093045a1` | 31B / `rl_r0` (rank 16) | 5.3 / 28 | under 12 (scored about 35 h after submission, queue included) | 0.17 | Kaggle ref 58787925. **The scorer serves our adapters**, and level with Budget-Fit without one (0.17) despite the shorter cap. First adapter on the scorer. Budget-Fit prompt and tools unchanged plus `rl_r0`, which was trained on locate episodes and showed no effect on dev (-0.011). Cap lowered from 8 to 5.3 min (worst case 11.8 h for 120 tasks): the one adapter measured in this agent ran 54% slower, which at 8 min projects to about 12.5 h and no score. So a result below 0.17 can come from the adapter, from serving speed or from the cap. No skills, so no `run_skill_script` exposure to the parser loop; `get_code_subgraph` as in Budget-Fit |
| 2026-11-25 20:12 | `experiments/v5` | `34dee9d` | `5aa5b90a81da` | 31B / none | 8 / 28 | under 12 | 0.15 | Kaggle ref 58908136. Budget-Fit prompt, pacing and budget plus v3's fix rules and inline checks instead of scratch files; no graph tools. Below 0.17 (Budget-Fit, v3) but within the noise band; the team leaderboard score stays 0.17 |
| 2026-11-27 08:49 | `experiments/v5_cg` | `991c3ef` | `1d9b7527c0b9` | 31B / none | 8 / 28 | under 12 | 0.12 | Kaggle ref 58991983. `v5` with the `cg` skill as the first locating step; first skill submission on the scorer. Parser exposure lowered: no cg command taking code or a traceback, square brackets forbidden in `args`, and no built-in tool with a list argument. Below `v5` 0.15 and the 0.17 references, but still inside the broad noise band; no evidence that skills improve the scorer result |
| 2026-11-28 21:08 | `experiments/budget_fit_rl1` | `9726169` | `4da87439387b` | 31B / `rl_r1` (rank 16) | 5.3 / 28 | under 12 | 0.12 | Kaggle ref 59069868. Budget-Fit prompt/tools plus `rl_r1`, trained on combined Berth locate rounds 1+2. Closest scorer comparison with the 0.17 `rl_r0` run; same 5.3-minute cap and 11.82 h theoretical worst case. The 0.05 drop is at the noise boundary and is confounded by the prompt/adapter mismatch, so it does not rule out `rl_r1` in an aligned cg agent |
| 2026-11-30 22:35 | `experiments/v5_cg_rl1` | `9726169` | `19ac1eb9ac34` | 31B / `rl_r1` (rank 16) | 5.3 / 28 | under 12 | 0.12 | Kaggle ref 59177849. `v5_cg` plus `rl_r1`; the more prompt/training-aligned adapter test because the cg skill matches the locating trajectories better than Budget-Fit. Parser exposure lowered as in `v5_cg`; same 5.3-minute cap as the adapter control. Exactly level with unadapted `v5_cg` (0.12), so no scorer evidence that `rl_r1` helps even in the aligned scaffold |

## Local evaluations

| Date | Submission dir | Git commit | Task split | Resolved | Non-empty patch | Gold-file hit | Median min/task | Timeouts | L4x4-hours | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-11 | controls (no model) | `6824f4d` | all 129 | gold 127, empty 2 | | | | | 0 (CPU) | `gda-controls-all`. 125 gradable tasks |
| 2026-11-11 | `baseline_31b` | `6824f4d` | 2 dev tasks | 1/2 | 2/2 | 2/2 | 259 s agent | 0 | 0.45 total | `gda-dev-c1`, smoke run. 1 command timeout cost 102 s |
| 2026-11-11 | `refs/budget_fit` | `6824f4d` | 2 dev tasks | 1/2 | 2/2 | 2/2 | 150 s agent | 0 | (same kernel) | `gda-dev-c1` |
| 2026-11-11 | `refs/budget_fit` | `225bcb2` | 18 dev tasks (`dev_order` 3-20) | 6/18 | 17/18 | 14/18 | 206 s agent | 0 (8 min cap) | 3.9 total | `gda-dev-c2`. 4 runs took longer than 270 s, 2 of them solved |
| 2026-11-11 | `experiments/budget_fit_plain` | `225bcb2` | same 18 | 5/18 | 17/18 | 15/18 | 239 s agent | 1 | (same kernel) | Backticks removed from the prompt. Paired vs budget_fit: 2 lost, 1 gained, p=1.0 |
| 2026-11-11 | `experiments/v2_plain` | `225bcb2` | same 18 | 4/18 | 15/18 | 10/18 | 270 s agent | 10 (4.5 min cap) | (same kernel) | Our rewritten prompt. Paired vs budget_fit: 3 lost, 1 gained, p=0.63 |
| 2026-11-11 | `experiments/v3` | `396fb8c` | 7 of the c2 tasks | 3/7 | 6/7 | 5/7 | 254 s agent | 0 (8 min cap) | 2.3 total | `gda-dev-c3`. Budget-Fit on the same 7 tasks in c2: 2/7. Uses all 28 calls in every run |
| 2026-11-11 | `experiments/v3_calls40` | `396fb8c` | same 7 | 3/7 | 7/7 | 5/7 | 428 s agent | 0 (10 min cap) | (same kernel) | Same 3 tasks solved as v3, 70% more time, twice the compactions |
| 2026-11-11 | `experiments/v3_skill` | `396fb8c` | same 7 | 0/7 | 7/7 | 4/7 | 379 s agent | 1 | (same kernel) | Skill script called in 3 of 7 runs and worked; 40 malformed calls in 2 runs |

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

2026-11-11, from the 54 runs of `gda-dev-c2` (18 tasks x 3 arms):

- **The 4.5 minute cap is what hurts our prompt.** `v2_plain` ran into it in 10 of 18 runs, never
  submitted in those, made no edit at all in 6 runs and touched a gold-patch file in only 10/18
  (Budget-Fit: 14/18). Budget-Fit, with an 8 minute cap and 28 tool calls, has a median of 206 s
  and went past 270 s in 4 runs, 2 of which it solved.
- **A tool-call cap controls run time better than a time cap.** With 28 calls Budget-Fit projects
  to about 8 h for 120 tasks including grading, well inside 12 h, even though its worst case on
  paper is 17 h.
- **Removing backticks from the prompt did not remove malformed tool calls.** Runs with at least
  one malformed call: 3, 1 and 3 of 18. They cluster on particular tasks (`fastapi_13713` in all
  three arms), so they are triggered by the code being edited, not by prompt style. Overall they
  are 0.4-3.5% of calls, far below what the 2-task smoke run suggested.
- **The largest failure class is "right file, wrong fix"**: 8-10 of 18 runs per arm edit a file
  the reference patch edits and still fail the hidden tests. Wrong file: 2-5. No patch: 1-3.
- Nearly every run is compacted once (0.7-1.1 compactions per run).
- None of the three arms differs significantly in solve count on 18 tasks; treat the ordering
  6 / 5 / 4 as noise-level and the process metrics above as the usable signal.
- Graph tools are declared by Budget-Fit and were never called in 38 runs.
- A 54-run kernel took 3.9 L4x4-hours, about 4.3 minutes per run including grading.

2026-11-11, offline analysis (no GPU):

- **The thinking budget is not binding.** Over 1,448 model steps of `gda-dev-c2` the median step
  generates 113 tokens, the 99th percentile 2,009, and 4 steps reach 3,500. Raising
  `thinking_budget` above 4,096 would change almost nothing; the agent thinks too little, not
  too much, so v3 asks for three explicit lines of reasoning before the first edit.
- **Scratch files hide failures.** 5-6 of 18 runs per arm leave a `repro.py` in the patch, and in
  7 of 54 runs the patch is nothing but scratch files (new label `scratch_only`; these were
  counted as wrong-file or right-file before). Most of them used all 28 calls without editing.
- **What "right file, wrong fix" looks like** (three cases read in full): a feature implemented
  halfway (`rich_3052`: parameter added, but the matched choice is not returned in its canonical
  form); a guess at a one-line issue whose linked discussion is unreachable offline
  (`rich_3471`: added a None check where a sibling function's helper call was missing;
  `rich_3469`: removed a space in an unrelated element). Agent patches are also much smaller than
  the reference in multi-file tasks (4 vs 29 lines, 3 vs 31, 6 vs 34).
- **Graph tools (`scripts/graph_probe.py`, 30 dev tasks).** Each graph has about 2,000 nodes
  (functions, methods, classes with source text) and only `calls` edges. All three tools take
  symbol names, not free text; an unknown name returns an empty result with status ok.
  10 of 30 issues contain no code-like identifier to query with. Using identifiers from the
  issue, `search_similar_code` returns a node from a reference-patch file in 13 of 30 tasks and
  `get_code_neighbors` in 8; a plain name match (what `grep "def NAME"` finds) does so in 8.
  One `search_similar_code` result costs about 3,000 characters of context.
- **Text locator (`scripts/locate_probe.py`, same 30 tasks).** BM25 of the issue text against
  function and class sources ranks a reference-patch file first in 16 of 30 tasks, in the top 5
  in 22 and in the top 10 in 26. The agent on its own edits a reference file in 14 of 18 runs,
  so the locator can save early calls but will not raise the ceiling much.
- **Graded reward (`gda reward`).** On the 54 existing runs it orders the labels as intended:
  resolved 1.03, right file wrong fix 0.14, wrong file 0.05, scratch only and no patch 0.
  70 of 124 tasks have exactly one failing hidden test, so the test-progress term is pass/fail
  for more than half of the tasks.

2026-11-11, from the 21 runs of `gda-dev-c3` (7 tasks x 3 arms; the wall limit stopped the run
before the other 6 tasks, including the 3 whose failures the v3 rules were written from):

- **v3 is at least level with Budget-Fit on these 7 tasks** (3 solved against 2; mean graded
  reward 0.49 against 0.33), at the same run time (254 s against 250 s). Seven tasks cannot show
  more than that.
- **More tool calls bought nothing.** With 40 calls the agent solved the same 3 tasks, took 428 s
  instead of 254 s and was compacted twice as often. It spends whatever cap it is given: every
  v3 run used all 28 calls, every 40-call run but one used all 40.
- **The agent ignores "edit early" and "no scratch files".** The first source edit comes at call
  24-25 in both v3 arms (Budget-Fit: call 15), and 3 of 7 runs still leave a `repro.py`. Traces
  show the same grep repeated with small variations in the first calls.
- **The skill mechanism works, the skill arm did not.** `run_skill_script` was called correctly
  in 3 of 7 runs, despite the prompt saying it must be the first call, and returned a correct
  ranking (plus one stray temporary file, now filtered). The arm solved 0 of 7 and two runs
  produced 40 malformed calls between them. Whether the skill text and extra tool declarations
  caused that or it is task noise needs a repeat; as measured, the skill is a net loss.

2026-11-12, smoke run `gda-smoke-lora` (2 tasks x `v4_graph` and `lora_check`, 4 at once,
15 minutes of L4x4; too small for rates, these are mechanics):

- **Adapter serving works on the quantised 31B with the scorer's server settings and 4 GPUs.**
  The zero-delta adapter loaded, was addressed as its own model name, and the `lora_check` arm
  solved one of its two tasks. Server start took 428 s with LoRA enabled (348-386 s without).
- **Request capture works.** 79 of 79 model calls were stored with exact messages, tool
  declarations, sampling parameters and replies, including the context after a compaction.
  `gda.sft` turns them into training examples with exact context.
- **Four tasks at once gave about 2.2 times the throughput** (0.24 tool calls per second across
  the four runs against 0.11 for one run alone). Each run is about twice as slow, so three of
  four hit the 6 minute cap; rollout collection needs call caps only. litellm logs
  "bound to a different event loop" errors from its logging worker with one loop per thread;
  results were unaffected, but a single shared loop would be cleaner.
- **`v4_graph` does not behave as designed.** In all four runs `search_similar_code` was never
  called, and the first source edit came at call 21 in the one run that got that far, not by
  call 10. Prompt instructions about call order are ignored. What did work: without
  `write_file` there were no scratch files; checks ran as inline Python.

2026-11-12, work without GPU:

- **Public trajectory kit** (dmitriigluzdov/gemma-4-serving-and-lora-verification-kit, data
  CC BY 4.0, utilities Apache-2.0). 103 solved Gemma 31B trajectories on 55 tasks from 52
  repositories (1,766 steps, median 15 tool calls, Budget-Fit prompt, all nine tools declared),
  56 failed ones, and 1,567 trajectories converted from Qwen3-Coder-480B (median 34-35
  actions, about half of their steps above 16k tokens). No repository overlaps the
  competition's three public ones. Records carry the request (messages, tools) and the token
  ids as served, the same shape as our own captures.
- **Prompt renderer verified** (`training/render.py`): reproduces all 1,766 served prompts of
  the native tier exactly, text and token ids. The server differs from the plain chat template
  in three small ways (parsed tool-call arguments, a space before the tool declarations, an
  opened thought channel after a tool response).
- **The served history is not the generated text.** Past replies are re-rendered (an extra
  newline before the tool call, arguments in sorted order), so a step's prompt never extends
  the previous prompt plus reply token for token. Packing a trajectory into one sequence per
  stretch between compactions therefore supervises the re-rendered form of earlier turns; it
  cuts the tokens read from 14.9M to 1.9M (8x) at a 16k cap (`training/data.py`).
- **Training script** (`training/train_lora.py`) runs end to end on CPU with a tiny model.
- **Sibling lookup, with hindsight** (`scripts/sibling_probe.py`, 30 dev tasks): calling the
  graph tools on the function the reference patch changes returns code that already contains
  a name the fix introduces in at most 17 tasks by the automatic count. Read by eye, about
  5 of those are real (`isclass`, `unwrap`, `lenient_issubclass`, `Text.append_text`,
  `SupportsRead`); the rest match on ordinary words. `get_code_neighbors` does this slightly
  more often than `search_similar_code`, and the case that motivated the idea (`rich_3471`)
  is not found by either.
- **Official compile check on CPU** (`gda kernel compile`, free): `two_stage` (SequentialAgent
  with a locator and a fixer), `v3_skill`, `lora_check`, `v4_graph` and Budget-Fit all compile.

## Decisions

Record what was adopted or dropped, with the paired comparison that justified it.

## 2026-11-14: first GPU training runs (31B LoRA on Kaggle L4x4)

Three kernels, about 100 minutes of machine time (3.3 h of quota). No adapter yet.

- `gda-train-v1` v1 and `gda-train-bench`: out of memory at 2,048 tokens in both loading modes.
  Cause: the model's own loss scores every position over the 262k vocabulary and keeps several
  copies, about 15 GiB at 2,048 tokens, on one GPU. Fixed with a chunked loss on supervised
  positions only (`SparseLoss`, checked against the reference in `tests/test_sparse_loss.py`).
- `gda-train-v1` v2: measurements worked, training crashed on its first step (Trainer requires
  the loss on the input device; fixed). The 40-sequence validation pass before training took
  22 minutes; it is now 8 sequences.

Fit and speed, one sequence per step, rank 16 on the attention projections, gradient
checkpointing on:

| Tokens | 4-bit: tokens/s | 4-bit: peak GiB per GPU | Full precision: tokens/s | Full precision: peak GiB per GPU |
| --- | --- | --- | --- | --- |
| 2,048 | 142 | 4.9 to 7.5 | 154 | 14.6 to 17.0 |
| 4,096 | 122 | 6.0 to 9.4 | 127 | 16.4 to 18.5 |
| 8,192 | 92 | 8.4 to 13.2 | 94 | 19.9 to 21.5 |
| 12,288 | 77 | 10.9 to 17.1 | does not fit | |
| 16,384 | 65 | 13.5 to 20.9 | does not fit | |

- 4-bit loading costs almost no speed and is the only mode that fits long sequences.
- First 4-bit load takes about 10 minutes (quantising), later loads in the same session 30 s.
- Cost of one pass over the kit's native tier (89 training trajectories) by length cap:
  4,096: 0.7 h but keeps 137 of 1,442 steps; 8,192: 2.9 h, 759 steps; 12,288: 4.8 h,
  1,224 steps; 16,384: 6.3 h, 1,438 steps. Quota is charged at twice these hours.
- At these speeds GRPO on Kaggle is out of reach: one rollout group costs more than a
  supervised pass over many trajectories. Supervised training and DPO remain feasible.

### First adapter: `gda-train-v1` v3 (2026-11-14)

Kit native tier, 89 trajectories, 8,192-token cap (147 sequences, 759 of 1,442 steps),
4-bit loading, rank 16, scale 1, learning rate 2e-4, one pass = 37 update steps.

| Measure | Value |
| --- | --- |
| Held-out loss before / after (8 sequences from 14 unseen-repository trajectories) | 0.196 / 0.168 |
| Training loss, first to last quarter | 0.164 to 0.140 |
| Training time | 160 min at 101 tokens/s; whole kernel 175 min (5.8 quota hours) |
| Adapter | 180 MB, kept in the kernel output, not in this repository |

The loss was already low before training because the data is the same model's own output; a
14% drop says the adapter learned something, not that it solves more tasks. Evaluation:
`gda-lora-eval-1`, `experiments/budget_fit_lora` on the 18 dev tasks of `gda-dev-c2`
(`splits/c2_tasks.txt`), to compare with Budget-Fit's 6/18 there.

### Second adapter: `gda-train-v2` (2026-11-14)

Same data and settings at a 12,288-token cap: 153 sequences, 1.33M tokens, 39 update steps,
256 min of training at 88 tokens/s, whole kernel 273 min (9.1 quota hours).
Held-out loss 0.176 to 0.147 (a 17% drop; the held-out sequences are longer than v1's, so the
absolute values are not comparable with v1's 0.196 to 0.168). Not evaluated on tasks: the
first adapter scored 4/18 against 6/18 and ran 54% slower, and from 2026-11-14 the remaining
quota goes to RL on graph-tool use (see Decisions).

## 2026-11-14: what the public kit can and cannot give (offline, `scripts/kit_probe.py`)

**Graph tools are never used.** 0 graph-tool calls in 103 solved and 56 unsolved native runs
(1,618 and 1,121 calls) and 0 in 743 converted Qwen runs (25,547 calls), although all three
tools are declared. Training on this data cannot teach graph-tool use; it reinforces ignoring them.

**An 8,192-token cap drops the part where the fix is written.** Of the native solved steps it
keeps 56% of exploration steps, 36% of edit steps and 32% of submit steps. The first adapter
therefore learned mostly exploration.

**Capping every tool output keeps more steps at the same cost** (8,192-token cap, all 103
solved runs, packed):

| Tool output cap | Steps kept (of 1,766) | Edit steps kept (of 343) | Tokens read |
| --- | --- | --- | --- |
| none | 887 | 124 | 1.20M |
| 4,000 characters | 924 | 132 | 1.21M |
| 2,000 characters | 1,068 | 171 | 1.22M |
| 1,000 characters | 1,216 | 210 | 1.22M |

The price is a mismatch: at serving time outputs are not shortened. A 12,288-token cap without
trimming keeps 85% of steps for 1.65 times the training time and has no mismatch.

**Preference pairs: 4.** Only 4 tasks have both a solved and an unsolved native run; each pair
diverges at the first step. DPO needs our own rollouts (several runs per task).

**Qwen tiers (`lora_external_*`) are a poor fit.** Loader support exists
(`data.kit_trajectories(path, encode)`), but:
- 91 to 97% of steps have no reasoning: the reply closes an empty thought channel and calls a
  tool (the loader leaves that token unsupervised);
- different system prompt, 40-call budget, tool outputs reconstructed, not replayed;
- cost: no tier-B trajectory fits 8,192 tokens; only 6,244 of 25,165 steps do, all early
  exploration. Prompts do not extend each other token for token, so steps cannot be packed:
  tier A alone (14 runs) costs 2.4 h for 17k supervised tokens, against 2.7 h for 190k on the
  native tier; tier B would cost about 80 h.

### Evaluation of the first adapter: `gda-lora-eval-1` (2026-11-14)

`experiments/budget_fit_lora` with the adapter of `gda-train-v1`, 18 dev tasks of `gda-dev-c2`.

| Arm | Solved | Mean agent time | Hit the 8 min cap | Patches submitted |
| --- | --- | --- | --- | --- |
| Budget-Fit (Nov 11) | 6/18 | 223 s | 0 | 18 |
| Budget-Fit + adapter | 4/18 | 344 s | 3 | 15 |

Gained `rich_3782`; lost `fastapi_14485`, `requests_7505`, `rich_4077`. Not better, and 54%
slower per task at the same number of calls: two tasks ran into the time cap. On the
leaderboard that slowdown would also threaten the 12 h limit. Not submitted. Open: how much of
the slowdown is the cost of serving any adapter (the identity adapter in `gda-smoke-lora` was
only timed at four tasks at once) and how much is longer replies.

**Server sampling defaults (settles the top-k question).** The server log says the model's
`generation_config.json` overrides the defaults: temperature 1.0, top_k 64, top_p 0.95. A request
that sends no `top_k` therefore gets 64.

### More public data found on Kaggle (2026-11-14)

| Dataset | What | Licence | Use for us |
| --- | --- | --- | --- |
| `omallo/gemma4-swe-agent-lora-distillation` | 767 solved Gemma 4 31B runs on 439 tasks from 239 repositories, harness trace format with thoughts, Budget-Fit style prompt, median 14 calls | CC BY 4.0 | Training data, 7 times the kit's native tier. 0 graph-tool calls |
| `mouadberqia/gemma4-swe-trajectories-patchpairs` | 2,168 graded attempts by 26 agent configurations on 71 competition training tasks, 483 pass/fail patch pairs | CC BY 4.0 | Preference pairs, per-task noise. Must exclude our dev and holdout tasks |
| `foysalemonshanto/g4-budget-faithful-trajectories` | 794 Qwen teacher runs made inside the competition harness with a 28-call budget and compaction, 317 tasks | Qwen model licence | Teacher data without the conversion problems of the kit's Qwen tiers |
| `jayp2005/berth-swe-tasks` | 653 verified tasks from 24 libraries in the harness's data layout, with code graphs, offline wheels | Apache-2.0 | Task pool for our own rollouts (the competition gives us 66) |
| `karthikragulan/walks-on-the-code-graph` | Analysis of agent runs as walks on the code graph, a sibling-lookup skill and its run | other | Evidence and code for graph-tool work |

## 2026-11-14: priorities changed to RL and graph tools

Priorities set by David: (1) as much experience with RL training as possible, (2) find out what
the agent can do with graph tools that are usable, (3) leaderboard score only as a consequence.
Compute stays on Kaggle.

**Plan.** RL on a locate-only episode: the agent gets the issue and graph tools, makes at most
8 calls and reports the function to change. The reward needs no test run (does the report name
a function the reference patch changes; `gda.rl.locate_reward`), so a round is rollouts of
about a minute each plus a short training run. Full-task RL costs about 24 quota hours a round.

**Built (no quota).**

- `tools/cg.py`, a standard-library code-graph script shipped as a skill: `locate` (free text),
  `show`, `callers`, `tests`, `siblings`, `outline`, `trace`. It builds its own graph from the
  sources (calls, uses, inheritance, re-exports, tests) in under 2 s per repository.
- `experiments/locate_graph` (cg skill, built-in graph tools, `read_file`; no shell) and
  `experiments/locate_shell` (grep and `read_file`), sampling at temperature 1.0. Both pass the
  official compile check.
- Policy-gradient training: a weight per trajectory in the loss, advantages relative to the
  other runs of the same task (`gda.rl.group_advantages`), and `training/from_calls.py`, which
  rebuilds replies from captured calls (equal to the served text in 1,726 of 1,766 kit steps).

**Hindsight measurement of `cg`** (`scripts/cg_probe.py`; weights tuned on train, dev untouched):

| Measure | Train (65 tasks) | Dev (30 tasks) |
| --- | --- | --- |
| `locate` on the issue text: a changed file ranked first / in top 5 / in top 10 | 31 / 46 / 50 | 13 / 20 / 26 |
| `locate`: a changed function ranked first / in top 5 / in top 10 | 17 / 25 / 31 of 57 | 8 / 15 / 17 of 30 |
| The changed function has a resolved caller | 52 of 57 | 24 of 30 |
| `tests` names a file the hidden test patch touches | 19 of 57 | 9 of 30 |
| Several functions change: a graph neighbour of one is another | 11 of 20 | 9 of 17 |

Text ranking alone is no better than the earlier BM25 probe (16 of 30 files first on dev) and
tuning moved it by 3 tasks on train, so it has plateaued: the right function is in the top 10
for about half the tasks, and picking it out of those is the judgement the RL rounds are meant
to train. The neighbour row is the case for graph links: in half of the multi-function fixes
one changed function leads to another in one hop.

**Limits.** Only 57 train tasks have a changed function, from 4 repositories (rich 18 and
fastapi 17 of the 40 pilot tasks), so a locator trained on them may learn the repositories.
`jayp2005/berth-swe-tasks` (653 tasks, 24 libraries) is the candidate for widening the pool.

**Running.** `gda-locate-pilot`: 40 train tasks (`splits/locate_pilot.txt`) x 3 runs x both
bundles, 8 at once. `gda-tpu-probe`: hardware, libraries and JAX Gemma support of a Kaggle TPU
session (TpuV5E8), on TPU quota.

### Locate pilot 1: `gda-locate-pilot` (2026-11-14) - invalid for the graph script, useful for the episode design

40 train tasks x 3 runs x 2 bundles at 8 at once: 185 episodes in 82 min (2.75 quota hours).

| Bundle | Episodes | Named a changed function | Right file only | No report | Mean reward |
| --- | --- | --- | --- | --- | --- |
| `locate_graph` | 93 | 14 | 11 | 65 | 0.144 |
| `locate_shell` | 92 | 16 | 9 | 66 | 0.161 |

- **70% of episodes ended without a report.** The median run hit the 3-minute cap (9 model
  calls at about 18 s each), and 22 + 20 runs hit the 8-call cap, where the harness stops the
  run without a final turn. Fix: 6 calls in the prompt, harness caps at 10 calls and 6 minutes,
  thinking budget 1,024.
- **`cg` never looked at the repository.** A skill script does not start in `/workspace`, and
  `/workspace/.git` is not a directory there, so the script indexed its own folder
  (`scripts/cg.py:402 def load`). Fix: look through `PYTHONPATH`, `/workspace` and the working
  directory and take the one with a `.git` entry or the most Python files.
- **`positional_args` does not reach the script.** 169 of 279 `run_skill_script` calls used it
  (the tool declares it) and got the usage text; calls with `args` passed the arguments.
  The model also spent 26 calls on `load_skill` / `list_skills`, which the harness's own skill
  text tells it to do. Fix: the full cg usage is in the system prompt, which says to pass
  `args` and not to load the skill; the script also accepts one string, a leading `--`, and
  bare words.
- With `cg` broken the graph arm fell back to the built-in tools (`search_similar_code` 70
  calls, `get_code_neighbors` 25) and `read_file` (372), and scored about the same as grep.
  So the built-in graph tools do get called when there is no shell.
- Reward spread (what RL needs): 14 of 40 tasks in the graph arm, 12 in the shell arm.

`gda-locate-pilot2`: the graph arm again with these fixes, same tasks, 3 runs.

### Locate pilot 2: `gda-locate-pilot2` (2026-11-15) - the graph script works and is used

`locate_graph` with the fixes, same 40 tasks, wall cap 50 min: 65 episodes, 1.84 quota hours.

| | Pilot 1 graph | Pilot 1 grep | Pilot 2 graph |
| --- | --- | --- | --- |
| Episodes | 93 | 92 | 65 |
| Named a changed function (main or other place) | 14 | 16 | 31 |
| Right file only | 11 | 9 | 14 |
| Wrong place | 3 | 1 | 7 |
| No report | 65 | 66 | 13 |
| Mean reward | 0.144 | 0.161 | 0.397 |

- `cg` indexed the repository in every call: 353 calls with a result, 32 "no such name"
  answers, 26 refused at the call cap. No `positional_args`, one `list_skills`.
- The model moved to `cg` almost entirely: 411 `cg` calls (about 230 `show`, 125 `locate`,
  22 `outline`, 11 `callers`), 216 `read_file`, 5 built-in graph calls (95 in pilot 1).
  `siblings` was never called.
- **Not comparable with the grep arm yet:** the two arms ran under different caps. A grep run
  under the new caps is needed before saying the graph script beats grep.
- **The model does not stop at 6 calls.** 30 runs ended at the 10-call cap and 29 at the
  6-minute cap; only 6 stopped by themselves. Episodes took 306 s on average, so only 65 of
  the planned 120 fit. Fix: the script now counts its own calls and ends its output with a
  reminder from the fourth call ("write the report now" at the sixth).
- The harness's wrapper file `.adk_exec_*.py` took the top two `locate` lines; dot-files are
  now skipped. Arguments wrapped in quotes are accepted.
- **Too little and too long for a training round.** 17 tasks had reward spread, giving 34
  trajectories with advantage +1 or -1 (406 steps). Contexts are longer than planned: median
  9.5k prompt tokens at the last step, 736k tokens at a 12k cap, about 4.8 quota hours to
  train once, against 3.3 left. No training this week.

### More tools in `cg` (2026-11-15)

- `run`: runs one test, a script or `-c` code under the profiler in the repository's own
  interpreter and prints the error with its repository frames and the source functions that
  executed, in call order (40 lines at most). A run that does not finish is stopped after 20 s
  and reports where it was.
- `refs`, `whatis`, `check`: type-aware references, "what is this name" and new problems in
  edited files, from Jedi 0.19.2, parso and pyflakes 4.1.0. Submissions may only hold
  .py/.txt/.md/.json/.yaml and the sandbox is offline, so the packages are zipped and
  base64-encoded into `cg_vendor.txt` (2.1 MiB, `scripts/build_vendor.py`, not in the
  repository) and unpacked into the temp directory on first use. On a fastapi snapshot a
  reference search takes about 2 s. The bundle passes the official validator.
  Kernel scripts cannot carry a file that size, so evaluation kernels take it from the
  private dataset `gda-cg-vendor`.
- The script now ends its output with a call-budget reminder from the fourth call.
- `experiments/locate_trace` = `locate_graph` + `run`, `tests`, `refs`, `whatis`.
  `gda-locate-pilot3` (same 40 tasks, 3 runs, wall cap 40 min) tests in the real sandbox
  whether tests and snippets can be run, whether the packed libraries arrive, and whether the
  reminder makes the model stop.

### Locate pilot 3: `gda-locate-pilot3` (2026-11-15) - the model server stopped answering

`locate_trace`, 48 episodes started, 1.5 quota hours. The last model reply came 216 s after
the first; from then on every episode waited out its 6-minute cap with no calls (38 of 48).
The kernel does not keep the server's log, so the cause is unknown. No tool call was in
flight that could explain it (the last ones were two `locate` calls and `read_file`), and
pilots 1 and 2 ran the same server set-up for 82 and 55 minutes without a stall.

What the 10 episodes that ran do show:

- **Code runs in the sandbox.** `cg run -c` with the issue's reproduction (FastAPI app, pydantic
  models) finished in 1 s and listed 69 executed functions: the task's dependencies import.
- **The packed libraries arrive.** `refs` gave type-resolved answers (3 calls, none fell back).
- **The call reminder looks effective but the sample is tiny:** of 5 episodes that were told
  "write the report now", 4 made no further call and 1 made one. `read_file` calls are not
  counted by the script, and 3 of the first 8 episodes still hit the 10-call cap.
- 3 of the 4 reports named a changed function.

Kernel changes: no reply for 8 minutes now stops the run (`GDA_STALL`), and the end of the
server log plus its error lines are saved as `vllm_tail.log`. `gda-locate-pilot4` repeats the
run (2 runs per task, wall cap 28 min) to see whether the stall comes back.

### Locate pilot 4: `gda-locate-pilot4` (2026-11-15) - no stall; the trace tool is used

`locate_trace`, 34 episodes on 34 tasks (one run each), 34 min wall, 1.1 quota hours. The
server answered throughout (400 replies), so the stall of pilot 3 did not repeat; its cause
stays unknown and the watchdog stays in.

| | Pilot 2 (`locate_graph`) | Pilot 4 (`locate_trace`) |
| --- | --- | --- |
| Episodes | 65 | 34 |
| Named a changed function (main or other place) | 31 (48%) | 25 (74%) |
| Right file only | 14 | 4 |
| Wrong place | 7 | 3 |
| No report | 13 (20%) | 2 (6%) |
| Stopped by itself | 6 (9%) | 9 (26%) |
| Mean reward | 0.397 | 0.599 |

The two runs differ in three things at once (new tools, the call reminder, and pilot 4 has
half the episodes on a slightly different set of tasks), so the gain cannot be assigned to one.

- `run` was called 37 times, always with `-c` code, never with a test id; one call failed on
  an import. The model prints values to check behaviour, and the script threw the printed
  text away; it now shows the last 12 printed lines.
- `refs` 6 calls, `whatis` and `tests` 0. `show` 103 (24 with a name that does not exist),
  `locate` 50, of which 8 were rejected by the harness for malformed arguments.
- The reminder helps but is not obeyed strictly: of 22 episodes told to write the report,
  6 made no further call, 10 made one, 6 made two or more. 17 of 34 still ran into the
  6-minute cap: an episode takes 326 s on average, about 40 s of GPU time at 8 at once.

Quota left this week: about 0.7 hours.

### Preparation for the first RL rounds (2026-11-15, no quota)

- **Shorter episodes.** `show` prints 50 source lines (was 80) and 6 neighbours per list,
  `locate` 8 results, thinking budget 512 (was 1,024) in all three locate bundles. In pilot 4
  the server produced about 160 tokens/s in total for 8 episodes with 25% of its cache in
  use, so 16 at once is the next thing to try for throughput.
- **Grep arm aligned.** `locate_shell` has the same caps (6 min, 10 calls, 6 in the prompt),
  sampling and report format as the graph bundles. It has no call reminder, because that
  comes from the cg script.
- **Berth as a task pool.** `jayp2005/berth-swe-tasks` has snapshots (one-commit git
  repositories), graphs, wheels and a `localization` field per task (files and functions the
  fix edits): 301 core tasks (281 pass the official grader) and 350 extended (297), from 23
  repositories. Kernels can take tasks from it with `--task-dataset`. Our sandbox set-up was
  written for the competition's four repositories, so `gda-berth-controls` (CPU, free) grades
  the reference and the empty patch on one task from each of 12 repositories first.
- The TPU probe sat in Kaggle's queue for 16 hours without starting and was pushed again.
- `v3` (ref 58353446) is still pending 17 hours after submission.

### 2026-11-15: v3 score, Berth check, thinking budget, RL smoke test

- **`v3` scored 0.17** on the public leaderboard (ref 58353446), level with Budget-Fit (0.17);
  baseline 0.15, `v4_graph` 0.10. It stayed pending for about 18 hours before the score appeared.
- **Berth works in our sandbox.** `gda-berth-controls` (CPU): on 11 of 12 repositories the
  reference patch resolves and the empty patch does not; `prettytable_468` fails both (pytest
  exit code 4, a usage error, not looked into). About 2 minutes per task for set-up and grading.
- **Thinking budget stays at 1,024.** I had cut it to 512 to shorten episodes without
  evidence. Measured on pilots 2 and 4: the budget is enforced (90th percentile 1,022
  tokens), the median call thinks for about 150 tokens, 26-28% of calls think for more than
  512, and those hold about a third of all thinking tokens. A 512 budget would truncate a
  quarter of the calls of the runs that scored 0.60, and the deployed agent runs with 4,096,
  so the cut is an experiment to run, not a default.
- **RL smoke test `gda-rl-smoke`** (2 x T4, E4B QAT checkpoint in 4-bit, the 34 pilot-2
  trajectories with advantage +1 / -1, 4,096-token cap): after four failed starts (the 12B QAT
  checkpoint on Kaggle does not load: "incomplete metadata"; memory reserve too large for a
  T4; two places in the script that assumed a model spread over several GPUs) the fifth ran
  end to end in 16.8 min: weighted loss, held-out loss, per-sign check, adapter saved.
  Only 2 update steps fit in the time limit, so it validates the plumbing, not the method.
  Loss on good runs 0.774 to 0.700, on bad runs 0.682 to 0.606: both fell. A policy-gradient
  step should push bad runs up; with 2 updates the direction depends on which sequences were
  drawn, but it also points at a design issue: runs of the same task share most of their text
  (prompt, early calls), so +1 / -1 on whole trajectories largely moves both together. The
  first real round should weight only the steps after two runs diverge, or use more updates,
  and must show bad-run loss rising before its adapter is evaluated.
- GPU quota for the week is used up (reset 2026-11-21 00:00 UTC).


### 2026-11-16: RL on Colab - a bug that made every RL run imitation, and the first real updates

- **Bug.** `Trainer` drops every per-example key that `forward()` does not accept before the
  batch is built. Ours was called `weight`, `SparseLoss.forward` takes `weights`, so every
  run was trained with weight 1. The RL smoke test of 2026-11-15 and the first L4 run today
  were therefore plain imitation, which is why the loss fell on good and bad runs alike.
  Fixed (the key is now `weights`) with a regression test.
- **Data changes.** Steps on which all runs of a task did the same are context only (8 of 406
  steps in pilot 2: runs part ways almost at once). Weights are the reward gap over the
  spread of all tasks (`--reweight global`), so 0.08 against 0.10 no longer counts like 0.0
  against 0.9; runs with |weight| < 0.1 are dropped (30 of 34 kept).
- **Small-model runs** (E4B, full precision, L4, 20 training and 10 held-out runs of pilot 2,
  10,240-token cap, 24 updates, lr 1e-4, 23 min each). Plain loss on the clearest runs:

  | Run | good, train | bad, train | good, held-out | bad, held-out |
  |---|---|---|---|---|
  | weights dropped (the bug) | 0.661 -> 0.560 | 0.618 -> 0.500 | 0.577 -> 0.462 | 0.736 -> 0.596 |
  | weights applied | 0.661 -> 0.675 | 0.618 -> 0.660 | 0.577 -> 0.604 | 0.736 -> 0.773 |
  | negative weights x 0.3 | 0.631 -> 0.569 | 0.571 -> 0.551 | 0.577 -> 0.528 | 0.736 -> 0.675 |

  (The third row picks the six clearest runs per sign, the first two the first six.)
  With full negative weights everything becomes less likely, bad runs more so (+0.042 against
  +0.015 on training tasks). At 0.3 everything becomes more likely, good runs more so (-0.062
  against -0.020). On held-out tasks neither run separates good from bad: 20 runs are too few
  to generalise. The setting where good falls and bad rises lies between 0.3 and 1.
- **Speeds.** E4B on the L4: 665 / 507 / 437 tokens/s at 4k / 8k / 12k tokens; 31B on the G4:
  486 / 314 tokens/s at 8k / 16k (docs/COLAB.md).
- **Lost runs.** Two L4 runs and one G4 start were lost to Colab reclaiming runtimes
  (docs/COLAB.md, rule 2); about 4 units in all.

### 2026-11-16/17: first RL update of the 31B model (`rl_r0`, Colab G4)

34 runs of pilot 2 (`locate_graph`), 20 for training and 10 held out by task, 16,384-token
cap, rank 16 on the attention projections, 26 updates (2 passes), lr 1e-4, negative weights
x 0.3, full precision with gradient checkpointing. 40 minutes of training at 416 tokens/s,
about 10 units including the model download and both measurements.

| Plain loss on the clearest runs | Before | After |
|---|---|---|
| Good runs, training tasks | 0.230 | 0.205 |
| Bad runs, training tasks | 0.263 | 0.271 |
| Good runs, held-out tasks | 0.233 | 0.231 |
| Bad runs, held-out tasks | 0.247 | 0.245 |

On the training tasks the update does what a policy-gradient step should: replies of good
runs became more likely, replies of bad runs less likely. On held-out tasks nothing moved
(held-out loss 0.240 -> 0.238), so there is no sign yet that it changes behaviour on new
tasks; 20 runs are far too few. The adapter is kept as `results/colab/rl_r0/` (not in the
repository) and in the private Kaggle dataset `gda-adapters`, folder `rl_r0`; evaluate with
`--adapter-from NAME=dataset/gda-adapters:rl_r0` after the quota reset.

### 2026-11-17: supervised kit adapter of the 31B model (`sft_v3`, Colab G4)

`lora_native_resolved.jsonl` from the public kit (89 training and 14 held-out trajectories,
153 packed sequences, 1.48 M tokens per pass), 16,384-token cap, rank 16, lr 2e-4 then 1.5e-4,
gradient accumulation 4. It took three runtimes:

1. 2026-11-16 22:45: lost about ten minutes in, when this session's container restarted.
2. 02:19: about 12 updates (lr 2e-4), adapter copied here at 02:46, then the runtime was lost.
3. 07:56: continued from that adapter for 27 updates (lr 1.5e-4), 43 minutes at 402
   tokens/s; this session's container restarted twice during the run (08:09, 08:24) and
   `scripts/colab.sh reattach` kept the runtime.

The second part started before `--order-seed` existed, so its order differed from the first:
about 1.2 passes in all, some sequences twice, some not at all.

| | Value |
|---|---|
| Held-out loss, start of part 3 (after part 2) | 0.1311 |
| Held-out loss, end | 0.1310 |
| Training loss, part 3 | 0.12 |

The held-out loss did not move in part 3, so whatever the kit teaches was learned in the first
dozen updates (v2, trained in 4-bit on Kaggle, went 0.176 -> 0.147 on its own held-out set;
the numbers are not comparable). The adapter is in `results/colab/sft_v3/` and in the private
dataset `gda-adapters`, folder `sft_v3`. Supervised adapters have not raised the resolve rate
so far, so it is a baseline for the RL adapters rather than a candidate.

Colab cost: about 21 units for both 31B jobs and the lost starts (76.95 -> 47.55 including
all L4 runs).

### 2026-11-18: Berth rollout tasks checked in our sandbox (`gda-berth-controls2`, CPU)

The reference and the empty patch graded on the 133 tasks of `splits/berth_rl.txt` that the
first check (12 tasks) had not covered. The empty patch resolved none. The reference patch
resolved 114:

| Repository | Tasks | Reference resolves |
|---|---|---|
| click, werkzeug, packaging, tomlkit | 12 each | all |
| more-itertools, pluggy, tenacity, cattrs, marshmallow | 11, 11, 9, 7, 5 | all |
| attrs, humanize | 4 each | 4, 0 |
| boltons, pyparsing, markdown-it-py | 3, 3, 2 | all |
| arrow, typer, structlog, cachetools | 1 each | all |
| pydantic-settings | 12 | 7 |
| platformdirs | 10 | 0 |

- **platformdirs** and **humanize**: the package cannot be imported, because its version
  module is generated at build time and the sandbox does not build it
  (`ModuleNotFoundError: No module named 'platformdirs.version'`). A locate episode would still
  run, but `cg run` and `cg tests` would fail on every call.
- **pydantic-settings**: 5 tasks have tests that fail with the reference patch as well.

All 19 are out of `splits/berth_rl.txt`: 123 tasks in 19 repositories, 4 runs each for the
first Berth RL round (`gda-berth-rl1`, docs/RL_PLAN.md).

### 2026-11-21: Saturday runs - `rl_r0` against `locate_graph` (B), and a server stall (A)

**A (`gda-locate-compare`, first try): lost.** The model server stopped answering about 90 s
after it began serving (16 concurrent episodes); its log ends with no error, as in pilot 3.
No sandbox code had run (only `locate`, `show`, `read_file`, `grep`). The kernel now has a
server guard (`monitor.jsonl` every 30 s with host memory and the server's state; on an exit
or an 8-minute silence it saves `server_failure_N.json` and the log tail, restarts the server
up to twice and lets the run go on; `gda locate-score` leaves out episodes that overlapped a
failure). A was pushed again with it.

**B (`gda-locate-rl-r0`): the RL adapter makes no measurable difference.** 30 dev tasks (none
trained on), 2 runs each, 16 concurrent episodes, one server with LoRA on for both bundles;
no stall, 49 minutes of serving.

| | `locate_graph` | `locate_graph` + `rl_r0` |
|---|---|---|
| Mean reward | 0.276 | 0.266 |
| Final report written | 28 of 60 | 32 of 60 |
| Mean reward when a report was written | 0.59 | 0.50 |
| Changed function named | 17 | 16 (+2 under OTHER PLACES) |
| Episodes cut by the 6-minute cap | 58 of 60 | 52 of 60 |

Paired by task: difference -0.011, 95% bootstrap interval -0.15 to +0.12; the adapter is
better on 15 tasks, worse on 10, level on 5. As its training check already suggested (no
movement on held-out runs), 20 training runs do not change behaviour on new tasks.

The run is also throughput-bound: with LoRA on and 16 concurrent episodes nearly every episode
hit the 6-minute cap (pilot 2, 8 concurrent without LoRA: 29 of 65), and `locate_graph`
scored 0.28 against 0.40 in pilot 2. The cap measures the server's load more than the policy,
so RL rollouts from now on run with `--eval-override max_time_minutes=12` (the 10-call cap
then binds, as intended).

### TPU probe (`gda-tpu-probe`, finished by 2026-11-17)

It left the queue after more than a day and ran in 3 minutes on TPU quota (5 minutes used of
20 hours a week). What a Kaggle TPU session offers:

| | |
|---|---|
| Hardware | TPU v5e-8: 8 chips x 16 GB = 128 GB of accelerator memory; 224 CPUs, 378 GB RAM |
| Measured | 176 TFLOPS on one large bf16 matrix product |
| Libraries | JAX 0.11, Flax 0.12.8, Optax, Orbax, Keras 3.15 / keras-hub 0.32, torch_xla 2.8 |
| Internet | yes |
| Gemma code | Google's `gemma` library (4.1.0, pip-installable there) has `Gemma4_31B` and `LoRA` |
| Weights | Kaggle model `google/gemma-4/flax/gemma-4-31b-it`, 107.8 GiB (standard, not QAT) |

So 31B LoRA training on the free TPU quota is possible in principle: weights in bf16 are about
62 GB, leaving room for activations across 8 chips. It needs a JAX training loop with our
packed, weighted data, and a converter from the `gemma` library's LoRA parameters to the PEFT
layout vLLM loads; and the adapter would be trained on the standard weights but served on the
QAT checkpoint. About a day of work with real risk; put off (user's decision, 2026-11-18)
while Colab units last (47.55 left).

### 2026-11-21: Kaggle tooling note

A queued kernel version cannot be cancelled from here: the Kaggle CLI has no cancel command,
and the API's `cancel-session` needs a session id that neither the CLI, the SDK's status call
nor the MCP tools return. Decide a kernel's settings before pushing it; a second push queues
a second run rather than replacing the first (not verified, but assume it).

### 2026-11-21: why the model server stops answering - a vLLM parser bug, found and patched

**A again (`gda-locate-compare` v2, with the guard): two more stalls**, at about 10 and 46
minutes of serving. The guard restarted the server both times (3 minutes each, the weights
were cached) and the run finished all 180 episodes in 82 minutes; 64 episodes overlapped a
stall and are left out of the score. What the guard recorded (`server_failure_N.json`,
`monitor.jsonl`):

- not memory: 160 of 189 GB free, nothing killed, no kernel messages;
- the server process alive, but its health check failing from the first minute of the stall;
  load about 1 (one core busy, the GPUs idle);
- free memory falling steadily during the stall (167 -> 160 GB in 8 minutes), flat otherwise.

One core spinning in the API server while its memory grows points at an endless loop in
Python code that runs for every reply. **Cause:** vLLM 0.19.1's Gemma 4 tool-call parser
(`vllm/tool_parsers/gemma4_tool_parser.py`, `_parse_gemma4_array`) never moves past a `]`
that ends an unquoted array element early, and appends an empty item forever. A tool call such
as `args:[locate, Dict[str, Any]]` or `args:[<|"|>run<|"|>, <|"|>-c<|"|>, print(a[0])]` is
enough; checked on the wheel's own code (both loop until killed; quoted elements parse fine).
The parser runs inside the API server, so one such call stops every request at once. Our
locate bundles pass `run_skill_script` an `args` list, and Python names with brackets are
common there; `locate_shell` passes one command string and cannot trigger it.

- **Rollouts:** the evaluation kernel now patches the installed parser to step over the stray
  character and write `GDA_PARSER_STRAY` to the server log (counted at the end), so a run no
  longer stalls and the calls that would have stalled it can be counted and penalised. The
  guard stays, with faster detection (health check failing for 2 minutes) and up to 6
  restarts. C (`gda-berth-rl1`) was pushed before the patch.
- **Scoring:** the official scorer runs the same wheel, unpatched. A submitted agent whose
  model writes such a call freezes the server for the rest of that run. Exposure: any tool
  with an array argument - `run_skill_script` (skills), `get_code_subgraph(nodes)`. Our
  submissions so far used string-only tools except `budget_fit` (`get_code_subgraph`). A
  submission with skills must make the model quote every list element, or take one string.

**A's result (116 scored episodes, 19 tasks with all three bundles, 6-minute cap):**

| | `locate_shell` (grep) | `locate_graph` | `locate_trace` |
|---|---|---|---|
| Mean reward | 0.207 | 0.316 | 0.287 |
| Final report written | 23 of 38 | 22 of 38 | 25 of 40 |
| Mean reward when reported | 0.34 | 0.55 | 0.46 |
| Changed function named | 8 | 13 | 13 |
| Episodes cut by the 6-minute cap | 18 | 33 | 33 |

Paired by task: graph - grep +0.11 (95% bootstrap interval +0.01 to +0.22); trace - grep +0.07
(-0.07 to +0.21); trace - graph -0.04 (-0.17 to +0.09). The graph tools find the right function
more often than grep under the same caps; the runtime tools add nothing measurable on top here.
Caveats: only 19 tasks, and the 6-minute cap cut most graph and trace episodes (grep's are
cheaper and finish), so the graph bundles are if anything understated.

### 2026-11-21: C (`gda-berth-rl1`, first run) lost to the same parser loop

Pushed at 02:40 UTC, before the parser patch. Serving began at 497 s; the server log ends 61 s
later with one request running, and the health check fails from the next sample to the end.
The run started 246 episodes (both finished runs of the 123 tasks; the wall limit stopped the
other two) and every one ended at the 12-minute cap with 0 model calls and 0 tool calls.
7.4 hours of wall time, about 14.8 quota hours, no training data.

- **Same signature as A's stalls:** server process alive, load about 1, free memory falling
  steadily from 167 to 12 GB (0.78 GB a minute; A: 0.88). The parser source of the v0.19.1 tag,
  run here on `locate, Dict[str, Any]]`, loops and grows by 0.89 GB a minute; with our patch
  it returns. The reply that triggered it is not in the outputs (the server never returned
  it). An episode's first call is `locate` with words from the issue, which often carry
  brackets, so the first minute of a run is the most exposed.
- **Why the guard did nothing:** that version restarted only on a server exit or on silence
  counted from the last reply, and there had been no reply. The health-check rule (2 minutes)
  came with the parser patch, after C was pushed.
- **Kernel changes:** silence now counts from the moment the server is ready, so a run with
  no first reply is restarted and, when the restarts run out, stopped; and an agent run exits
  at once if the parser could not be patched.
- **Again:** version 2 of `gda-berth-rl1`, pushed 22:09 UTC: same bundle and caps, 2 runs per
  task (246 episodes), `--max-wall-minutes 180`.

### 2026-11-22: C again (`gda-berth-rl1` version 2) - 246 Berth locate episodes, no stall

Patched kernel, `locate_trace`, 123 tasks x 2 runs, 16 concurrent, 12-minute and 10-call caps.
All 246 episodes ran with model calls; 0 server restarts; 3.1 hours of wall time (about 6.2
quota hours). The parser patch stepped over a stray character 199 times (`GDA_PARSER_STRAY`
lines in the server log), each of which would have frozen the unpatched server.

| | `locate_trace` on Berth |
|---|---|
| Mean reward | 0.589 |
| Changed function named | 165 of 246 (+4 under OTHER PLACES) |
| File only | 31 (+1 under OTHER PLACES) |
| Miss / no report | 24 / 21 |
| Mean tool calls | 8.9 |
| Ended by the 12-minute cap / the 10-call cap | 125 / 48 |
| Tasks whose two runs differ in reward | 93 of 123 |

`results/gda-berth-rl1/advantages.jsonl` holds the 186 runs with a non-zero advantage, the
input for `training/from_calls.py`. Not comparable with the dev numbers (0.28 to 0.40): Berth's
key gives function credit for naming the class (docs/RL_PLAN.md, caveats) and the caps differ.
Half the episodes still end at the time cap, so the server is the limit at 16 concurrent
even with 12 minutes. Two runs per task is the weak baseline the plan warns about.

### 2026-11-22: training records for `rl_r1` built; Colab granted no GPU

`training/from_calls.py convert` on the 186 scored runs (tokenizer of
`google/gemma-4-31B-it-qat-q4_0-unquantized`): 186 trajectories, 2,260 steps, none dropped as
malformed, 84 steps shared by both runs of a task (context only). `data/rl_round1.jsonl`,
122 MB, not committed.

With `--reweight global --min-weight 0.1 --holdout-share 0.2`: 106 training runs (312 packed
sequences, 3.25 M tokens, about 2.2 hours a pass on a G4 at 416 tokens/s, about 26 units with
the download) and 24 held-out runs (71 sequences). The reward differences are mostly small:
the median absolute weight is 0.17 on a scale clipped at 2; `--min-weight 0.5` would leave
36 training runs and 1.0 M tokens. Job script: `colab/rl_r1.sh` (one pass, 170-minute limit).

**Not trained.** From 12:00 to 20:30 UTC, 14 requests for a G4 and one for an L4 all ended
with "Bad Gateway" after a 4-minute wait on each attempt (98 and 7 attempts), while a CPU runtime
was granted in 3 seconds: sign-in and the tool work, GPU assignment did not (docs/COLAB.md,
rule 4). Balance 46.39 units on 2026-11-23.

The evaluation bundle is ready: `experiments/locate_trace_rl` (`locate_trace` with a
zero-effect placeholder adapter `rl_r1`, to be replaced with
`--adapter-from rl_r1=dataset/gda-adapters:rl_r1`).

### 2026-11-23: candidates to check on the leaderboard (no GPU quota spent)

Not run anywhere yet: Colab grants no GPU and the Kaggle hours are kept for `rl_r1`, so David
chose to check these by submission, one a day. The public score rests on about 58 tasks, so one
task is 0.017 and a difference under about 3 tasks (0.05) between two submissions is noise.

- **`experiments/v5`**: Budget-Fit's prompt, pacing and budget (8 min, 28 calls) plus v3's rules
  against "right file, wrong fix" and inline checks instead of scratch files. Budget-Fit is the
  base because it makes its first edit at call 15 and v3 at call 24-25 with the same "edit by
  call 12" wording. The three built-in graph tools are not declared. Compare with 0.17.
- **`experiments/v5_cg`**: `v5` with the `cg` script as the first locating step. Also the first
  skill on the scorer. `cg.py` reads `cg_role.txt` (`fix 4`) beside it and, from its fourth call
  on, tells the agent to edit instead of to write a report. Compare with `v5`.
- **A scratch file in the patch does not fail a task by itself** (hidden tests run on top of
  the diff; test files are stripped). What costs solves is the calls spent on it, so "no scratch
  files" is part of the pacing change, not a separate candidate.
- **One string instead of a list does not make a skill call safe on the scorer.** On the parser
  source of vLLM 0.19.1: `args:["locate Dict[str, Any]"]` (plain quotes) and
  `args:[show items[0]]` (no quotes) loop forever exactly like the list form; only Gemma's own
  quote token protects a bracket. All 211 `GDA_PARSER_STRAY` lines kept from `gda-berth-rl1`
  were `run -c` with Python code in plain quotes. So `v5_cg` names no cg command that takes code
  or a traceback (`run`, `trace`), forbids square brackets in `args`, and declares no built-in
  tool with a list argument. The risk is lowered, not removed: one bracket in a wrongly quoted
  argument still freezes the scorer's server for the rest of the run.
- **Submission 58787925 caveat:** Budget-Fit's prompt tells the model not to use the three
  graph tools, which is what `rl_r0` was trained on; that submission tests adapter serving more
  than the adapter's effect.

### 2026-11-27: round-1 training data restored; Kaggle training preflight passed

The fresh checkout had neither `data/` nor `results/`. Restored without GPU quota:

- fetched `gda-berth-rl1` (129 MB of raw calls) and rebuilt `data/gold_locations_berth.json`
  from `jayp2005/berth-swe-tasks`;
- `gda locate-score` reproduced round 1 exactly: 246 episodes, mean reward 0.589, 186 runs
  with a non-zero advantage;
- `training/from_calls.py convert` reproduced `data/rl_round1.jsonl`: 186 trajectories,
  2,260 steps, 0 malformed, 84 shared steps (117 MB);
- uploaded it as a new private `gda-rl-data` dataset version beside `rl_locate_round0.jsonl`;
- `gda-train-rl-preflight` (CPU, free) passed: the training kernel sees the 58.3 GiB bf16
  checkpoint, the updated dataset, working LoRA targets/imports, and reads the data
  (575 packed sequences, 5.91M tokens before filtering).

`training/from_calls.py` now groups records by bundle and task rather than kernel, bundle and
task, so round 1 and later rounds of the same locate bundle are pooled when `--reweight global`
computes reward baselines.

`gda-compile-finals` (CPU, free) passed the official validator and compiler for both
`experiments/v5_cg` (the skill appears as `SkillToolset`) and `experiments/two_stage`
(SequentialAgent with locator output key `location` and the fixer tool set).

### 2026-11-27: pre-reset Berth round 2 (`gda-berth-rl-prereset`) and combined RL data

`locate_trace` on `splits/berth_rl_prereset24.txt`: 24 tasks x 4 runs, 16 concurrent episodes,
12-minute episode cap. All 96 episodes ran; 0 server restarts; wall time 91 minutes, about 3.0
quota hours. The parser patch stepped over a stray character 34 times.

| | Round 2 |
|---|---|
| Mean reward | 0.598 |
| Changed function named | 67 of 96 |
| File only | 16 |
| Miss / no report | 8 / 5 |
| Mean tool calls | 9.3 |
| Tasks with reward spread | 22 of 24 |

Scoring round 1 and round 2 together gives 342 episodes on 123 tasks, mean reward 0.592; 287
runs have a non-zero advantage when overlapping tasks are baselined against all of their runs.
`training/from_calls.py convert` produced `data/rl_locate_rounds1_2.jsonl`: 287 trajectories,
3,508 steps, none malformed, 88 shared leading steps (183 MB). Uploaded to private dataset
`gda-rl-data` together with round 0 and round 1.

Projected cost of one 16k-token training pass on L4x4 at the measured 65 tokens/s, after the
0.2 task holdout:

| `--min-weight` | Training trajectories | Training tasks | Sequences | Tokens | Wall / quota hours |
| --- | --- | --- | --- | --- | --- |
| 0.3 | 79 | 30 | 234 | 2.48M | 10.6 / 21.2 |
| 0.4 | 73 | 27 | 216 | 2.28M | 9.8 / 19.5 |
| 0.5 | 61 | 22 | 180 | 1.92M | 8.2 / 16.4 |
| 0.7 | 51 | 20 | 146 | 1.56M | 6.7 / 13.3 |

Chosen for the first post-reset run: `--min-weight 0.5`, because it leaves room for model
loading and the before/after loss checks inside one kernel session with margin. The prepared
kernel is `gda-train-rl-rounds12`: one epoch, rank 16, lr 1e-4, gradient
accumulation 4, `--negative-scale 0.3`, `--eval-sequences 4`, `--sign-sequences 3`,
`--max-minutes 600`.

### 2026-11-28: post-reset training pushed manually

The scheduled 00:10 UTC launch did not leave a pushed kernel (the reminder is marked disabled
but no run existed). At 13:05 UTC the prepared kernel was verified and pushed manually as
`gda-train-rl-rounds12` version 1; initial status `QUEUED`. Because this is late relative to
the reset, monitor startup closely before relying on the projected 8.2-hour pass.

### 2026-11-28: `rl_r1` trained on combined rounds 1+2

`gda-train-rl-rounds12` completed cleanly (exit 0) in 425.9 minutes, about 7.1 wall-hours or
14.2 quota-hours at the L4x4 2x rate. Training covered 61 trajectories (180 packed sequences,
1,924,369 tokens, 371,908 supervised tokens), held out 20 trajectories, and ran 45 optimiser
steps at 80 tokens/s. The 180 MB rank-16 adapter and summary were uploaded as folder `rl_r1`
in the private dataset `gda-adapters`.

| Split | Good-run loss before -> after | Bad-run loss before -> after | Bad-good gap before -> after |
| --- | --- | --- | --- |
| Train clearest sequences | 0.2502 -> 0.2270 | 0.2829 -> 0.2843 | +0.0327 -> +0.0573 |
| Held-out clearest sequences | 0.2408 -> 0.2058 | 0.3024 -> 0.2872 | +0.0616 -> +0.0814 |

Overall held-out loss also fell, 0.2716 -> 0.2465. This is the first RL adapter with a
measurable training signal on held-out tasks: the good/bad separation increased both on train
and held-out sequences. It is not clean directional proof, because held-out bad-run loss fell
slightly rather than rising, and the sign check uses only two or three sequences per cell. No
behavioural evaluation kernel is planned under David's 2026-11-27 quota decision; any adapter
evidence now has to come from a leaderboard candidate or a later explicit evaluation.

Two `rl_r1` leaderboard candidates are validated and packed locally, but not submitted. Both
use the adapter trained above and a 5.3-minute cap (11.82 h theoretical worst case, the same
runtime margin as `budget_fit_rl`):

- `experiments/budget_fit_rl1`: Budget-Fit prompt/tools with `rl_r1`, zip sha256 first 12
  `4da87439387b`, commit `9726169`. This is the closest comparison with the 0.17 `rl_r0`
  scorer run, although the prompt tells the model not to use the graph tools the adapter saw
  in training.
- `experiments/v5_cg_rl1`: `v5_cg` plus `rl_r1`, zip sha256 first 12 `19ac1eb9ac34`, commit
  `9726169`. This better matches the cg-style locating behaviour the adapter was trained on,
  but the unadapted `v5_cg` scored only 0.12 and skill/parser risk remains.

`budget_fit_rl1` scored 0.12 (ref 59069868), against 0.17 for the same scaffold with `rl_r0`.
The difference is at the noise boundary and confounded by the training/prompt mismatch, so it
is weak evidence against the adapter rather than a clean negative result. It does mean the
safe control did not reproduce the 0.17 reference.

`v5_cg_rl1` then scored 0.12 (ref 59177849), exactly level with unadapted `v5_cg`. That is
the better aligned test and gives no scorer evidence that `rl_r1` improves the complete agent.
Given the deadline, the evidence-backed final pair is `budget_fit` + `v3`; the RL adapters
remain a research result (positive loss-separation signal) but not a justified final scorer
candidate.
