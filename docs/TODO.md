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

- [x] Compute: start on Kaggle; David will look for more when the quota runs out (2026-11-11)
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

Order agreed with David on 2026-11-11: graph tools, limits, skill content, recipes and skills.

- [x] Graph tools offline: usable only with symbol names, a third of issues have none;
      `search_similar_code` hits a reference file in 13/30 tasks (`scripts/graph_probe.py`)
- [x] Text locator offline: reference file in top 5 for 22/30 tasks (`scripts/locate_probe.py`)
- [x] Read `right_file_wrong_fix` runs; rules against the commonest causes are in the v3 prompt
- [x] `experiments/v3`: plain prompt + shell recipes + fix rules, 28 calls / 8 min
- [x] `experiments/v3_calls40`: same with 40 calls / 10 min
- [x] `experiments/v3_skill`: v3 + `skills/locate` (stdlib BM25 script)
- [x] `gda-dev-c3`: v3 3/7, v3_calls40 3/7, v3_skill 0/7 (Budget-Fit 2/7 on the same tasks)
- [ ] v4: make the agent edit earlier (first edit is at call 24 of 28) and stop writing scratch
      files; keep 28 calls
- [ ] If the skill arm shows the model calls skill scripts correctly: move the fix rules into a
      second skill and test whether loading on demand beats having them in the prompt
- [ ] Graph tools in an agent: one arm that calls `search_similar_code` on the symbol found by
      grep, to pull in sibling implementations before editing (the `rich_3471` pattern)
- [ ] Measure run-to-run spread before trusting any difference under 4 tasks in 18
- [ ] `max_output_tokens` 4096 vs 8192
- [ ] Thinking experiments (queued 2026-11-12; one kernel, same prompt and tasks, 4 arms).
      At 4,096 the budget binds in 4 of 1,448 steps, so raising it is expected to change
      nothing; the informative settings are below it:
      - `thinking_budget: 0` (thinking off): speed and solve rate without reasoning
      - `thinking_budget: 1024`: cuts the rare 2-4k token ruminations (p99 is 2,009)
      - `thinking_budget: 4096` (current) as the control
      - `thinking_budget: 8192`: confirms that more room is not used
      Then, on the best budget: `include_thoughts: false`, so thoughts are not kept in the
      history and compaction comes later. Measure seconds per step, compactions per run,
      first-edit call, malformed calls, solves
- [ ] Sampling check in the next GPU run: the kernel now logs which default sampling the
      server applies and every parameter the client sends (is `top_k` forwarded or dropped?)
- [ ] Skills on the scorer: one submission that uses a skill script, to confirm it runs there
      (`experiments/v5_cg`, prepared 2026-11-23)
- [x] Submit `experiments/v5_cg` (submitted 2026-11-27, ref 58991983)
- [x] When `v5_cg` scores, compare it with `v5` (0.15, ref 58908136) and the 0.17 references;
      differences under about 0.05 are noise (`v5_cg` scored 0.12 on 2026-11-28)
- [x] `experiments/two_stage`: locator (cannot edit) then fixer; compiles officially
- [ ] Run `two_stage` against Budget-Fit and v3 on unseen dev tasks
- [ ] Temperature 1.0 with top-k 64 (Google's default) against 0.2 on the same prompt
- [ ] Submit the best config; submit it a second time later to see leaderboard spread

## C. LoRA and RL on 31B (David's priority after B)

Preference order: GRPO first; expert iteration or DPO if GRPO is not feasible. Start on Kaggle,
spend quota carefully; David looks for more compute if Kaggle runs out.

- [x] Graded reward with partial credit (`gda reward`), checked on existing rollouts
- [x] Concurrent rollouts in the kernel (`--rollout-concurrency`): 2.2x throughput at 4;
      try 8 and a single shared event loop
- [x] Request capture and `gda.sft` examples with exact context
- [x] Serving check in our kernel: zero-delta adapter loads on the QAT 31B, 4x L4
- [ ] Serving check on the scorer: submit `submissions/lora_check` (needs David's go-ahead)
- [x] Audit the public trajectory kit; native tier (103 Gemma trajectories) is usable as is
- [x] `training/render.py` (exact), `training/data.py` (packing), `training/train_lora.py`
- [ ] Decide with David whether the Qwen3-Coder tiers may be used (teacher policy)
- [ ] Kernel mode for training on Kaggle: attach the kit and the bf16 31B checkpoint
- [ ] Find the trainable base: is there a full-precision 31B checkpoint the QAT weights match,
      and does a 4-bit load of it fit 4x L4 with gradients for a 14k-token trajectory?
- [ ] `training/render.py`: trace -> exact Gemma 4 chat-template text with tool declarations,
      calls, responses and thoughts; verified against one logged vLLM request
- [ ] Feasibility of GRPO on Kaggle: measure seconds per optimiser step and rollouts per hour,
      then decide GRPO vs expert iteration vs DPO from numbers
- [ ] Rollout collection on `train` (65 tasks), 4-8 samples per task at temperature 1.0
- [ ] First adapter (whichever method passed the feasibility check); paired evaluation on
      `holdout` against the untuned agent
- [x] One scorer submission with an adapter to prove loading there: `experiments/budget_fit_rl`
      with `rl_r0` (ref 58787925) scored 0.17, level with Budget-Fit without an adapter
- [ ] More training tasks from other permissively licensed repositories
- [ ] Go/no-go: adapter in a final only with a paired win on the holdout and no runtime increase
      (`budget_fit_rl1` scored 0.12 vs 0.17 for `rl_r0` in the same scaffold; aligned
      `v5_cg_rl1` scored 0.12, exactly level with unadapted `v5_cg`, so there is no scorer
      evidence for `rl_r1` and adapters are not recommended for the final pair)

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
      (drafted in `docs/REPRODUCIBILITY.md`; final selections/score still open)

## Housekeeping

- [ ] CI: `ruff check` + `pytest` on push
- [ ] Weekly GPU-quota budget noted at the top of `EXPERIMENTS.md` (15 L4x4-hours per week)
