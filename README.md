# gemma-4-developer-agent

Work for the Kaggle competition
[Google - The Gemma 4 Developer Agent Competition](https://www.kaggle.com/competitions/gemma-4-developer-agent):
post-train and configure a Gemma 4 agent that fixes real issues in Python repositories, offline,
on 4x L4 GPUs, inside a 12 hour run.

- [docs/COMPETITION.md](docs/COMPETITION.md): rules, constraints and harness facts that matter
- [docs/PLAN.md](docs/PLAN.md): strategy, workstreams, timeline, risks, open decisions
- [docs/TODO.md](docs/TODO.md): the working checklist
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): submission and evaluation log

## Layout

```
submissions/<name>/   one directory per submission candidate (zipped as-is)
  agent.yaml            root ADK agent config
  eval_config.yaml      per-task time / tool-call / turn budgets
  configs/ prompts/     included from the YAML with !include
src/gda/              tooling: validate, pack, budget, task statistics
scripts/fetch_data.sh download competition data + harness wheelhouse into data/ (gitignored)
tests/                tests for the tooling; also validates every directory in submissions/
docs/                 brief, plan, TODO, experiment log
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
```

```bash
.venv/bin/pytest -q
```

## Making a submission

```bash
.venv/bin/gda validate submissions/baseline_31b
```

```bash
.venv/bin/gda pack submissions/baseline_31b
```

`pack` refuses to write an archive that fails validation, and writes
`dist/<name>/submission.zip` with a `manifest.json` (git commit, zip hash, model, budgets).
Upload the zip on the competition page and copy the manifest values into
`docs/EXPERIMENTS.md`.

Check a per-task time cap against the 12 hour run limit before changing `eval_config.yaml`:

```bash
.venv/bin/gda budget 5.0 --tasks 125
```

`gda validate` is an offline approximation of the scorer's validator. The official
`adk_submission.validate_directory` only exists in the Kaggle wheelhouse; run it there before
the first upload of a structurally new submission.

## Local evaluation on Kaggle

The evaluation runs as a private Kaggle kernel (`kaggle/eval_kernel.py`), pushed with the Kaggle
CLI (`KAGGLE_USERNAME` and `KAGGLE_API_TOKEN` in the environment).

```bash
.venv/bin/gda kernel controls --slug gda-controls-all --push
```

grades the gold patch and the empty patch of every public task with no model, on the free CPU
machine (about 25 minutes). `splits/controls_summary.json` is its output and `splits/*.txt` are
built from the tasks it found gradable.

```bash
.venv/bin/gda kernel agent refs/budget_fit experiments/v2_plain --slug my-run --tasks-file splits/dev_order.txt --push
```

serves the model on L4x4 like the scorer and runs each bundle on the same tasks, one after the
other. About 8 minutes of startup, then roughly 3-5 minutes per task and bundle; L4x4 costs
twice the GPU quota.

```bash
.venv/bin/gda kernel fetch my-run
```

```bash
.venv/bin/gda report results/my-run
```

```bash
.venv/bin/gda trace-stats results/my-run --tasks data/competition/tasks.jsonl --per-run
```

`report` gives solve counts, timing and a paired comparison; `trace-stats` counts malformed tool
calls, tool errors, timeouts, context compactions, time to first edit and whether the files of
the reference fix were touched. Several result directories can be given and are pooled.

Directories: `submissions/` holds real candidates, `experiments/` holds arms of a comparison,
`refs/` holds unchanged third-party bundles.

## Data

```bash
scripts/fetch_data.sh --light
```

fetches `tasks.jsonl` and the harness README; without `--light` it downloads everything
(snapshots, graphs, embeddings, wheels, harness wheelhouse). Needs the Kaggle CLI and accepted
competition rules.

## Rules to keep in mind

- Keep this repository private: the competition forbids sharing code outside the team unless it
  is published on Kaggle for everyone.
- Never commit competition data (`data/` is gitignored) or model weights.
- One leaderboard submission per day, two final selections, deadline 2026-12-02 23:59 UTC.

Licensed under Apache-2.0 (the competition requires an OSI licence that permits commercial use
for winning solutions).
