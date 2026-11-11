# TODO

Ordered by dependency. Context for each block is in [PLAN.md](PLAN.md). Check items off here
and record results in [EXPERIMENTS.md](EXPERIMENTS.md).

## Done (scaffold, 2026-11-10)

- [x] Read competition pages, rules, harness README, starter notebook, key forum threads;
      summarised in `docs/COMPETITION.md`
- [x] `gda validate` / `gda pack` / `gda budget` / `gda tasks-stats` with tests
- [x] `submissions/baseline_31b`: single-agent 31B config, own system prompt, 4.5 min cap
- [x] `scripts/fetch_data.sh` for competition data and the harness wheelhouse

## Decisions needed from David

- [ ] Is there GPU compute outside Kaggle (A100/H100 class)? Decides whether 31B LoRA is in scope
- [ ] Solo or team? Merger deadline is Nov 25
- [ ] Is the E2B/E4B bonus track in scope? It costs one of the two final selections
- [ ] Teacher policy for training data: Gemma self-distillation + permissive open-weight models only?

## 0. First submission

- [x] `gda pack submissions/baseline_31b`, uploaded and submitted 2026-11-10 23:46 UTC
      (Kaggle ref 58217293), logged in `EXPERIMENTS.md`
- [x] Scored 2026-11-11: public 0.15. Queue + run finished inside 12 h; Kaggle does not expose
      the runtime, so `PER_TASK_OVERHEAD_MINUTES` / `STARTUP_MINUTES` stay at community values
      until our own evaluation kernel measures them

## A. Evaluation loop

- [x] Read the installed `swegemma` sources: `install_test_dependencies` is a no-op for the
      subprocess sandbox, which is why a stock notebook fails most gold patches
- [x] `kaggle/eval_kernel.py` + `gda kernel`: controls and agent modes, pushed with the Kaggle CLI
- [x] Scorer-like sandbox reproduced: gold patches pass on 127/129 (`gda-controls-all`, CPU, 25 min)
- [x] Empty-patch control: 2 tasks pass with no patch (`fastapi_14077`, `fastapi_14851`) and are
      excluded; 125 gradable tasks
- [x] `splits/`: `dev` 30, `holdout` 30, `train` 65, plus `dev_order.txt` for chunked runs
- [x] `gda report` (paired comparison, exact McNemar) and `gda trace-stats` (process metrics)
- [x] Agent mode proven end to end on L4x4 (`gda-dev-c1`): startup about 8 min
- [x] First three-arm run on 18 dev tasks (`gda-dev-c2`): Budget-Fit 6, plain 5, v2_plain 4 of 18;
      findings in `EXPERIMENTS.md`
- [ ] Measure our own run-to-run spread: same bundle twice on the same tasks (`--repeats 2`)
- [ ] Find out whether the scorer's agent phase runs in Docker or the subprocess sandbox (ask on
      the forum if nobody has); it decides how much the agent can trust its own test runs
- [ ] LoRA bundles in the kernel: attach adapters as a private Kaggle dataset

## B. Agent engineering without training (target Nov 17)

- [ ] Next candidate: our plain-text prompt with Budget-Fit's budget shape (28-30 tool calls,
      6-8 minute time cap as a backstop) instead of the 4.5 minute cap
- [ ] Read the `right_file_wrong_fix` runs against the gold patches and test output: incomplete
      multi-file fixes, wrong exception or message text, or wrong logic?

- [ ] Label baseline failures on `dev30` from traces; rank failure types by count
- [ ] Time cap sweep on Kaggle hardware: 4.5 vs 5.0 min, tool calls 30 vs 40 vs 50
- [ ] `thinking_budget` 2048 vs 4096; `max_output_tokens` 4096 vs 8192 (watch truncated tool calls)
- [ ] Prompt fixes for the top two failure types; re-measure with paired comparison
- [ ] Test whether the `"""` in `old_string` parser failure reproduces on the current wheelhouse;
      if yes, measure how often it happens and whether the prompt rule removes it
- [ ] Localisation skill (`skills/locate/`): stdlib-only script ranking files and symbols for the
      issue text; measure gold-file top-5 offline on all 129 tasks before putting it in an agent
- [ ] Skills smoke test on Kaggle: confirm `run_skill_script` works in the subprocess sandbox and
      on the scorer (one submission)
- [ ] One run with graph tools driven by exact symbol ids
- [ ] Only if traces show context exhaustion: analyzer `agent_tool` variant
- [ ] Submit the best config; submit it a second time later to see leaderboard spread

## C. LoRA (serving check by Nov 18, go/no-go Nov 21)

- [ ] Inspect `dmitriigluzdov/gemma-4-serving-and-lora-verification-kit`: licence, trajectory
      format, how the adapter was verified on the QAT checkpoint
- [ ] Throwaway rank-4 adapter: train a few steps on the bf16 base, serve on
      `qat-w4a16-ct` with vLLM TP=4 in a Kaggle notebook, confirm outputs change and latency
      does not; then one scorer submission with it to prove loading there
- [ ] `training/render.py`: trace -> training text in the exact Gemma 4 chat template with tool
      declarations, tool calls, tool responses and thought channel, verified by round-tripping
      against what vLLM sends (log one real request)
- [ ] Trajectory set v1: resolved runs from our own evaluations on `train_rest` plus vetted
      external ones; shortest successful trajectory per task; drop rejected-call turns
- [ ] `training/train_lora.py` (PEFT, assistant-turn loss, rank 16-32, configs and seeds
      committed); E4B first because it fits on one L4
- [ ] E4B adapter v1: paired evaluation on `holdout30` against untuned E4B
- [ ] If outside compute exists: 31B adapter v1, same evaluation, plus runtime check
- [ ] More training tasks from other permissively licensed Python repositories using the
      organisers' mining recipe; needs snapshot + wheel builder for the sandbox
- [ ] Go/no-go: adapter in a final only with a paired win on the holdout and no runtime increase

## D. Small-model track (decide Nov 25)

- [ ] `submissions/baseline_e4b`: E4B prompt with explicit step procedure; check current standing
      on the small-model leaderboard notebook
- [ ] E4B baseline on `dev30`; failure labels (expect wrong-file edits and whole-file overwrites)
- [ ] E4B with localisation skill and LoRA v1
- [ ] Decide on the final slot

## E. Finals (Nov 26 - Dec 2)

- [ ] Freeze two candidates by Nov 29; no new ideas after that date
- [ ] Re-submit each final candidate at least once to confirm it runs inside 12 h
- [ ] Select the two finals in the Kaggle UI before the deadline
- [ ] Reproducibility package: environment description, data provenance, training and inference
      commands, one manifest per final, licence check of every external input

## Housekeeping

- [ ] CI: `ruff check` + `pytest` on push
- [ ] Weekly GPU-quota budget noted at the top of `EXPERIMENTS.md` (15 L4x4-hours per week)
