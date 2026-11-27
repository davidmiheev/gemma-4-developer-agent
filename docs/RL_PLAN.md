# Training and rollouts: the plan

Goal, in the user's order of priority: get as much experience with reinforcement learning as
we can, find out what the agent can do with the graph tools, and raise the score if those two
allow it. Results go to docs/EXPERIMENTS.md; how to drive Colab is in docs/COLAB.md.

## Who does what

| Step | Where | Why |
|---|---|---|
| Rollouts (the agent runs tasks, we record every model call) | Kaggle, 4 x L4 | Free (30 GPU hours a week, L4 x 4 is billed double), the harness and the task data are already there, and no credentials leave Kaggle. |
| Scoring and data building | this machine, CPU | `gda locate-score`, `training/from_calls.py`. |
| Training | Colab G4 (96 GB) | The 31B model fits in full precision on one card, which is several times faster than 4-bit across four L4s (88-101 tokens/s there). |
| Evaluation of an adapter | Kaggle | Same harness as the leaderboard. |

Kaggle's GPU quota resets on Saturdays 00:00 UTC (next: 2026-11-21). Colab had 76.95 units on
2026-11-16; a G4 hour is about 10 units, an L4 hour 1.94.

## One round

1. **Rollouts.** `gda kernel agent` with a locate bundle, sampling temperature 1.0, several
   runs per task (at least 2; 4 gives a better baseline), caps 6 minutes / 10 tool calls.
   Tasks: `splits/berth_rl.txt` (142 Berth tasks, 21 repositories, `--task-dataset
   jayp2005/berth-swe-tasks`) for training rounds; the competition's own tasks are kept for
   evaluation so that we never train on what we measure with.
2. **Score.** `gda locate-score RESULTS --gold data/gold_locations_berth.json --out
   advantages.jsonl`. Reward: 1.0 for naming a changed function, 0.6 if it is only under OTHER
   PLACES, 0.3 for the file, plus 0.2 for covering all changed functions, minus 0.02 per call.
   No tests are run, so a round costs minutes, not hours.
3. **Build training records.** `python training/from_calls.py convert advantages.jsonl
   TOKENIZER rl.jsonl`. Steps on which every run of a task did exactly the same (same tool,
   same arguments) are marked and kept as context only.
4. **Train** on Colab: `training/train_lora.py --reweight global --min-weight 0.1`. A run's
   weight is its reward minus the mean of its task's runs, divided by the spread over all
   tasks, clipped to +-2. Replies of better runs are made more likely, replies of worse runs
   less likely.
5. **Check before spending rollouts on the adapter.** `loss_by_advantage_sign` in
   `training_summary.json` must show the loss on good runs going down and on bad runs going
   up, on held-out tasks too. If both go down the update only imitated; do not evaluate it.
6. **Next rollouts with the adapter** (bundle with `adapters/<name>/`), compare mean reward
   with the round before on the same tasks, and go to 2.

## What is planned now

Done before the reset: the RL update `rl_r0` and the kit adapter `sft_v3` of the 31B model
(docs/EXPERIMENTS.md, 2026-11-16/17), both in the private dataset `gda-adapters`.

### Saturday 2026-11-21 (Kaggle GPU quota resets at 00:00 UTC; 30 hours, L4 x 4 billed double)

All three kernels are built and checked (`gda kernel agent ...` without `--push`); add
`--push` to start them. Kaggle runs at most two GPU sessions at once, so start A and B
together (if Kaggle refuses a second GPU session, B waits for A) and C after them. Estimates assume about 5.5 minutes per episode
at 16 concurrent episodes (measured: 5.3 minutes at 8; 16 is untested, and A will show it).

| | Kernel | Bundles | Tasks | Episodes | Wall | Quota |
|---|---|---|---|---|---|---|
| A | `gda-locate-compare` | `locate_shell`, `locate_graph`, `locate_trace` | dev (30), 2 runs | 180 | ~1.3 h | ~2.6 h |
| B | `gda-locate-rl-r0` | `locate_graph`, `locate_graph_rl` + `rl_r0` | dev (30), 2 runs | 120 | ~1 h | ~2 h |
| C | `gda-berth-rl1` | `locate_trace` (or the winner of A) | `berth_rl` (123), 4 runs | 492 | ~5.5 h | ~11 h |

```bash
gda kernel agent experiments/locate_shell experiments/locate_graph experiments/locate_trace \
  --slug gda-locate-compare --tasks-file splits/dev.txt --accelerator l4x4 --repeats 2 \
  --rollout-concurrency 16 --max-wall-minutes 150
```

```bash
gda kernel agent experiments/locate_graph experiments/locate_graph_rl --slug gda-locate-rl-r0 \
  --tasks-file splits/dev.txt --accelerator l4x4 --repeats 2 --rollout-concurrency 16 \
  --max-wall-minutes 120 --adapter-from rl_r0=dataset/gda-adapters:rl_r0
```

```bash
gda kernel agent experiments/locate_trace --slug gda-berth-rl1 --tasks-file splits/berth_rl.txt \
  --task-dataset jayp2005/berth-swe-tasks --accelerator l4x4 --repeats 4 \
  --rollout-concurrency 16 --max-wall-minutes 400 --eval-override max_time_minutes=12
```

Then `gda kernel fetch SLUG` and score:

```bash
gda locate-score results/gda-locate-compare --per-run
```

```bash
gda locate-score results/gda-berth-rl1 --gold data/gold_locations_berth.json --out results/gda-berth-rl1/advantages.jsonl
```

**Status (01:55 UTC).** B finished: `rl_r0` made no measurable difference, and nearly every
episode hit the 6-minute cap (docs/EXPERIMENTS.md, 2026-11-21). A's first try was lost to a
server stall 90 s in; it was pushed again with the new server guard but still with the
6-minute cap (a queued kernel cannot be cancelled with the tools here), so its comparison
will be skewed by cut-off episodes. C was pushed without waiting for A, since A can no longer
fairly pick its bundle: `locate_trace`, the planned default, with a 12-minute episode cap.

**Status (03:58 UTC).** A finished after two server stalls, which led to the cause: a vLLM
tool-parser bug (docs/EXPERIMENTS.md, 2026-11-21). Kernels pushed from now on patch it. Graph
tools beat grep (+0.11 mean reward, paired). C runs unpatched with at most 2 restarts, so it
may stop early; if it does, push the remaining tasks again with the patched kernel.

**Status (22:10 UTC).** C produced nothing: the unpatched server hung on its first reply, the
guard of that version never restarted it, and all 246 episodes it started (2 of 4 runs) ended
at the 12-minute cap with no model call (docs/EXPERIMENTS.md, 2026-11-21). It ran 7.4 hours,
about 14.8 quota hours. C is pushed again as version 2 of `gda-berth-rl1` on the patched
kernel, with 2 runs per task and `--max-wall-minutes 180`, because 4 runs no longer fit this
week's quota (about 7 hours left by our own count; Kaggle's page has the real figure).

**Status (2026-11-22, 11:50 UTC).** C version 2 finished without a stall: 246 episodes, mean
reward 0.589, 186 runs with a non-zero advantage (docs/EXPERIMENTS.md, 2026-11-22). About one
quota hour is left until the reset on 2026-11-28, by our own count. Next: training records,
then `rl_r1` on Colab (ask first).

**Status (2026-11-23).** Training records are built (`data/rl_round1.jsonl`, 186 runs) and the
job (`colab/rl_r1.sh`) and the evaluation bundle (`experiments/locate_trace_rl`) are ready, but
`rl_r1` is not trained: Colab granted no GPU in 8.5 hours of requests on 2026-11-22
(docs/EXPERIMENTS.md). 3.5 Kaggle quota hours were left on 2026-11-22 (David's figure). Once
a G4 is granted: train, check `loss_by_advantage_sign`, upload to `gda-adapters`, then (120
episodes, at most about 3.4 quota hours)

```bash
gda kernel agent experiments/locate_trace experiments/locate_trace_rl --slug gda-locate-rl-r1 \
  --tasks-file splits/dev.txt --accelerator l4x4 --repeats 2 --rollout-concurrency 16 \
  --max-wall-minutes 95 --eval-override max_time_minutes=12 \
  --adapter-from rl_r1=dataset/gda-adapters:rl_r1
```

**Status (2026-11-27).** David chose to spend the post-reset Kaggle quota on training, not on
adapter evaluation. Before the reset, the remaining current-week quota goes to a smaller
four-run rollout round, `gda-berth-rl-prereset`: `locate_trace` on
`splits/berth_rl_prereset24.txt` (24 tasks spanning all 19 repositories), 4 runs per task,
16 concurrent episodes, 12-minute episode cap, 100-minute wall cap. Expected cost is about
2.7 quota hours at round 1's measured throughput, at most about 3.3 if the wall cap is
reached. Four runs per task give a stronger within-task baseline than round 1's two runs.

```bash
gda kernel agent experiments/locate_trace --slug gda-berth-rl-prereset \
  --tasks-file splits/berth_rl_prereset24.txt --task-dataset jayp2005/berth-swe-tasks \
  --accelerator l4x4 --owner davidmiheev --repeats 4 --rollout-concurrency 16 \
  --max-wall-minutes 100 --eval-override max_time_minutes=12
```

Post-reset training procedure (David's 2026-11-27 decision: Kaggle quota goes to training,
not adapter evaluation):

1. Fetch `gda-berth-rl-prereset`, score it together with round 1 so overlapping tasks use all
   runs as their baseline, convert the joint advantages with `training/from_calls.py`, and
   upload the combined JSONL as a new `gda-rl-data` version.
2. Choose the lowest `--min-weight` whose projected training pass fits about 8.5-9.5 wall
   hours at the measured 65 tokens/s for 16k sequences on L4x4. Round 1 alone costs
   10.9 quota-hours at `--min-weight 0.3` and 27.8 at 0.1, so the combined data will most
   likely need 0.3 or more; use the measured token count, not a fixed threshold.
3. Train one pass directly at 16,384 tokens in 4-bit (lengths and speeds are already measured;
   do not spend quota benchmarking again), rank 16, lr 1e-4, gradient accumulation 4,
   `--negative-scale 0.3`, `--holdout-share 0.2`. Use `--eval-sequences 4` and
   `--sign-sequences 3` so the before/after checks cost minutes, not an hour, but still show
   whether good-run loss falls and bad-run loss rises.
4. Judge the adapter first by `loss_by_advantage_sign`; no Kaggle evaluation kernel is planned.
   A leaderboard submission can still be used later if David wants scorer evidence.

Notes:

- **Which runs are training data.** Only C. A and B run on the 30 dev tasks, which are kept
  for evaluation so that an adapter is never measured on tasks it was trained on, and their
  episodes are mostly cut off by the 6-minute cap. C's 4 runs per task give each run a
  baseline of its own task's other runs.
- **Evaluation tasks.** The 30 dev tasks all change an existing function and none of them
  is among the 17 tasks `rl_r0` was trained on, so B measures transfer to new tasks.
- **A and B share no server.** B serves with LoRA switched on, which slowed v1 by about half;
  comparing `locate_graph_rl` with B's own `locate_graph` keeps that out of the comparison.
- **C's task list** is checked: `gda-berth-controls2` (CPU, 2026-11-18) graded the reference
  and the empty patch on every task; the 19 whose reference failed are out of
  `splits/berth_rl.txt` (123 tasks in 19 repositories left, docs/EXPERIMENTS.md).
- **After C:** build training records (`training/from_calls.py convert`, tokenizer from the
  Kaggle model cache), train `rl_r1` on Colab (docs/COLAB.md; ask first), evaluate on dev
  like B but with `--eval-override max_time_minutes=12`, and repeat A with the same cap.
- **Episode cap under load.** 6 minutes was set for 8 concurrent episodes without LoRA (half
  the episodes still hit it). At 16, or with LoRA on, give 12 minutes; the 10-call cap is the
  one meant to end an episode.
- **Not planned:** a resolve-rate evaluation of `sft_v3` (30-minute episodes, about 4 quota
  hours for 18 tasks x 2 bundles). Worth it only if the quota is left over.

## Efficiency: what already works

- **Packing.** A trajectory's steps share their history, so one sequence supervises all of
  them: 8 times fewer tokens than one example per step (kit: 14.9 M -> 1.87 M).
- **Loss on supervised positions only, in chunks** (`SparseLoss`): the 262k-token output layer
  is never applied to the whole sequence, which is what made long sequences fit at all.
- **Full precision on one big card instead of 4-bit on four small ones.** No de-quantising in
  every layer and no hops between cards.
- **`--bench-both`** times a step with and without gradient checkpointing after one model
  load and trains with the faster one that fits.
- **Cap of 16,384 tokens.** At 12,288 the final report of the longest locate runs is cut off
  (the step that carries most of the reward signal); above 16,384 nothing more is gained.
- **`--min-weight 0.1`** drops runs whose reward hardly differs from their task's mean: they
  cost a full forward and backward pass and contribute almost no gradient.
- **Locate-only episodes** give a reward without running tests, so one rollout is about five
  minutes instead of thirty.
- **`--save-every N`** keeps an adapter on disk during training; a lost runtime then loses
  minutes.

## Caveats

- **Two runs per task is a weak baseline.** Normalising inside such a pair gives +1 and -1
  whether the rewards were 0.08 and 0.10 or 0.0 and 0.9; that is why weights are now scaled
  over all tasks (`--reweight global`). Prefer 4 runs per task in new rollouts.
- **Rebuilt replies.** The harness stores parsed replies, not tokens; `from_calls.py` rebuilds
  the text. It matched the served text in 1,726 of 1,766 kit steps (98%).
- **The reward is a proxy.** Naming the right function is not fixing it. Any adapter that
  improves the locate reward still has to show it on resolved tasks.
- **Berth's answer key lists a class next to its edited method**, so naming only the class
  earns function credit there. Slightly more lenient than our own key.
- **Negative weights can push the loss up without bound.** Keep the learning rate at or below
  1e-4, weights clipped, and stop if the loss on good runs rises as well.
- **Adapters trained on Colab** are not kernel outputs, so the evaluation kernel cannot take
  them as a kernel's output. Upload them to a private Kaggle dataset, one folder per adapter
  (`gda-adapters/rl_r0/adapter_model.safetensors` and `adapter_config.json`), and pass
  `--adapter-from NAME=dataset/gda-adapters:rl_r0` (or `:sft_v3`). The dataset must hold
  at least two folders: with a single one, Kaggle put its files at the top level. Never
  commit weights.
- **Supervised adapters have not helped so far**: v1 solved 4 of 18 against 6 of 18 without
  it and was 54% slower; v2 was never evaluated. Treat the kit run as a baseline for the RL
  adapters, not as the main bet.
- **Thinking budget stays at 1,024**: 26-28% of calls need more than 512 tokens.
- **Colab runtimes vanish** when idle and bill when forgotten: see docs/COLAB.md.
