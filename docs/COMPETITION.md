# Competition brief

Condensed from the Kaggle competition pages, `HARNESS_README.md` (dataset), the official
Getting Started notebook and the discussion forum, as read on 2026-11-10. Items marked
**(community)** are other participants' measurements, not official statements.

Competition: <https://www.kaggle.com/competitions/gemma-4-developer-agent>

## Task and metric

- Build a Gemma 4 software-engineering agent. For each hidden task the agent gets a Python
  repository at `/workspace` plus an issue text, and must produce a source patch.
- Score = **resolution rate**: share of tasks whose hidden tests pass after the patch is applied
  (SWE-bench style, pass/fail per task).
- Hidden test set: **about 120 tasks from private repositories**, split evenly between public and
  private leaderboard (~60 each, so one task is ~1.7 points). Public dev set: 129 tasks from
  `fastapi` (67), `rich` (48), `requests` (13), `httpx` (1), with gold patches and test patches.
- The agent runs offline. Hidden tasks are from repositories the model has likely never seen.

## Dates and limits

| Item | Value |
| --- | --- |
| Paper track deadline (separate competition, optional) | 2026-11-12 23:59 UTC |
| Entry and team-merger deadline | 2026-11-25 23:59 UTC |
| Final submission deadline | 2026-12-02 23:59 UTC |
| Submissions | 1 per day, and none while the previous one is still scoring |
| Final selections | 2 |
| Team size | 5 |
| Prizes | $37k / $18k / $10k, plus $10k for the best E2B/E4B submission |

Scoring queue delays of 14-33 h were reported in October, so the real number of scored
submissions left is lower than the number of days left.

## What is submitted

A `submission.zip` with a declarative Google ADK agent config; no Python entry point.

```
agent.yaml            required root config (exactly one of agent.yaml|agent.yml|root_agent.yaml|.yml)
eval_config.yaml      optional per-task budgets
configs/ prompts/     optional, pulled in with !include
sub_agents/*.yaml     optional sub-agents / agent tools
adapters/<name>/      optional PEFT LoRA: adapter_config.json + adapter_model.safetensors
skills/<name>/        optional ADK skills: SKILL.md (+ scripts/, resources/)
```

Hard constraints:

- Models: `gemma-4-{31b,12b,e4b,e2b}-it-qat-w4a16-ct`. **One base model per submission**; each
  agent may use a different LoRA adapter.
- Unpacked size < 3 GiB including adapters. LoRA rank <= 128. `.safetensors` only.
- Allowed extensions: `.yaml .yml .md .txt .py .json .safetensors`. No symlinks, no includes
  resolving outside the archive.
- Context window 32,768 tokens (prompt + thinking + output).
- **Whole run <= 12 h** for all tasks including sandbox setup (patch validation excluded).
  Exceeding it means no score.
- Tools are limited to the nine built-ins and `agent_tool` sub-agents. Skill scripts run in the
  task sandbox and count against the time budget.

## Scoring environment

- 4x NVIDIA L4 (96 GB), vLLM with `tensor_parallel_size=4`, `max_model_len=32768`,
  `tool_call_parser=gemma4`, `reasoning_parser=gemma4`. Tasks run sequentially.
- Per task: Container A (agent) then Container B (verification). Sandbox is offline, 2 vCPU,
  4 GiB RAM, Python 3.13, dependencies pre-installed.
- Built-in tools: `run_command`, `read_file` (150 lines / 10k chars per call), `edit_file`
  (3-tier fuzzy match, must be unique), `write_file`, `get_status` (free), `submit_patch` (free),
  `get_code_neighbors`, `search_similar_code`, `get_code_subgraph`. Tool output is cut at 5,000
  characters.
- Defaults when `eval_config.yaml` omits them: 60 min, 100 tool calls, 500 turns per task, 300 s
  per command. The 12 h run limit makes the 60 min default unusable.
- History compaction starts at 14,336 tokens (interval 15 events, keeps the last 5).
- The session ends when `submit_patch` has been called and the turn finishes, or after 3
  consecutive turns without a tool call, or when a budget runs out.
- **If the agent never calls `submit_patch`, the working-tree diff is still collected.** New
  files in `/workspace` therefore end up in the patch, scratch files included.
- Changes to tests and runner config (`test_*.py`, `tests/`, `conftest.py`, `pytest.ini`,
  `pyproject.toml`, `setup.cfg`, `tox.ini`, ...) are stripped from the patch.
- Resolved = pytest exit code 0 and every required test passed (no skips) in the JUnit report.

## Compute available to us

Measured with `kaggle/probe.py` on 2026-11-10/11:

| Kaggle machine | Hardware | Python (default image) | Quota cost | Notes |
| --- | --- | --- | --- | --- |
| L4x4 (`NvidiaL4`) | 4x NVIDIA L4 23 GB, 48 vCPU, 189 GB RAM | 3.12.13 with the pinned image | 2x GPU quota | Only for kernels attached to this competition, internet off. Same shape as the scorer |
| T4x2 (`NvidiaTeslaT4`) | 2x Tesla T4 15 GB, 4 vCPU, 31 GB RAM | 3.13 (3.12 if the image is pinned) | 1x GPU quota | Default GPU. An unknown shape name silently falls back to it |
| CPU | 4 vCPU, 31 GB RAM | 3.13.18 | none | Enough for the model-free controls |
| P100 | retired, runs as T4x2 | | | |

All machines: no Docker, 20 GB in `/kaggle/working`, ~970 GB in `/tmp`.

- GPU quota is 30 h/week, so **15 L4x4-hours per week**. It resets Saturdays 00:00 UTC
  (next: 2026-11-14). On 2026-11-11, 15.8 h were used, leaving about 7 L4x4-hours this week.
- Through the deadline that is about 7 + 15 + 15 + 15 = **~52 L4x4-hours** in total. A full
  129-task local run at a 4.5 min cap costs about 10 of them.
- Kernels must be pushed with the Kaggle CLI (`gda kernel ... --push`): that is the route that
  attaches the competition data and gives the L4x4 machine. A kernel without the competition
  attached gets T4x2 even when L4 is requested.
- The harness wheels are built for Python 3.12; GPU kernels pin the Getting Started notebook's
  image for that reason.

## What others have measured (community)

| Finding | Source |
| --- | --- |
| 31B on the 129 public tasks resolves ~37-42% locally; identical runs differ by 5-7 tasks, and 15% of tasks flip between two identical passes | [746250](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/746250), [747168](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/747168) |
| Identical files scored 0.12-0.22 on the public leaderboard | [750974](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/750974) |
| Thinking off: 37% -> 18%. Thoughts stripped from history: -> 27%. Temperature, top-p and thinking budget (2k/4k/6k): within noise | 746250 |
| Kaggle 4x L4: ~34 tok/s decode on 31B, ~9-10 s per model call; a 4.5 min cap ran ~10 h, i.e. ~0.5 min overhead per task; ~13 min startup | 746250, 750974 |
| Halving tool calls 50 -> 25 lost 14 of 50 solved tasks | 746250 |
| Graph tools and an analyzer sub-agent: no measurable gain. `search_similar_code` matches symbol names, not free text | 746250 |
| Stronger open models in the same harness solve only 4-5 more tasks of 124; 48 tasks solved by nobody; they are faster (3.5-3.9 vs 5.2 min median) | 747168 |
| 12B solves less than half of what 31B does and is not faster per task (writes 2-3x more). E4B submits fast and solves ~0 untuned | 750974 |
| `edit_file` calls whose `old_string` contains `"""` can be mangled by the gemma4 tool-call parser, and the model retries the same call many times | 747168 |
| `ParallelAgent` is broken on the scorer's ADK 1.x | [748287](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/748287) |
| Gold patches pass on only 52/129 public tasks in a plain Kaggle notebook (subprocess sandbox); 127/129 with a rebuilt scorer-like environment | [751487](https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/751487) |
| 35 of 128 public issues contain no code identifier; grep+BM25 puts a gold file in the top 5 for 61% | 746250 (comments) |

Leaderboard on 2026-11-10: top 0.29, then a block of teams at 0.24, which is also the score of
the public notebooks. The gap between them is three public tasks.

Public dev set shape (`gda tasks-stats`): 91 of 129 gold patches touch one file, 19 touch two,
19 touch three or more; median 12 changed lines (p90 128); 38 issue texts are under 200
characters; no task has hints.

## Rules that affect how we work

- **No private code sharing outside the team.** Keep this GitHub repository private, or share
  through the Kaggle forum/notebooks if it is ever made public.
- **Do not redistribute competition data.** `data/` is gitignored; do not commit tasks,
  snapshots, graphs, embeddings, wheels or `HARNESS_README.md`.
- External data and models are allowed if publicly available at reasonable cost. Staff answer on
  distillation: allowed as long as the teacher's own licence terms are respected. Most
  proprietary API terms forbid training a competing model on their outputs, so the safe teachers
  are open-weight models with permissive licences and Gemma itself.
- Winners must deliver training code, inference code and a reproducible write-up under an
  OSI-approved licence that allows commercial use. Hence Apache-2.0 here, a manifest per packed
  submission, and seeds/configs for anything trained.
- One Kaggle account per person. No hand-labelling of test data.

## Not read in full

The three long staff threads (new models, "Kaggle Error" queue update, "Notebook Threw
Exception") were skimmed for staff and top-voted posts only. The General Competition Rules page
was searched for the sharing, external-data and licence clauses rather than read end to end.
