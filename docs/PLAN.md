# Plan

Written 2026-11-10, 22 days before the final submission deadline (2026-12-02 23:59 UTC).
Facts and sources are in [COMPETITION.md](COMPETITION.md); the actionable list is in
[TODO.md](TODO.md).

## Where things stand

- Leaderboard: one team at 0.29, a block at 0.24 (the public notebooks). The difference is three
  tasks on a ~60-task public split.
- The public score is close to a coin toss at this resolution: identical files have scored
  between 0.12 and 0.22, and two identical local passes disagree on 15% of tasks.
- Nobody has shown a large gain yet. Stronger teacher models gain 4-5 tasks of 124 in this
  harness; prompt variants, graph tools and sub-agents are inside the noise.
- The binding constraints are time and context, not raw model strength: about 4.5-5 minutes and
  roughly 25-30 model calls per task at 34 tok/s, with history compacted from 14k tokens.

## Strategy

Rank is decided on ~60 private tasks from unseen private repositories, so the plan optimises
expected solve rate and run-to-run stability, and does not chase the public leaderboard.

1. **Never lose a task to mechanics.** Empty patches, timeouts before the first edit, rejected
   tool calls, scratch files in the diff and a run that exceeds 12 h are all avoidable and
   independent of how hard the task is. This is the cheapest source of points.
2. **Make each minute count.** Tokens per step and steps to first edit determine how many
   attempts fit in the cap. Shorter reasoning, tighter tool output and earlier edits act like a
   larger time budget.
3. **Post-train for behaviour, not knowledge.** A LoRA is unlikely to teach the model to solve
   tasks it cannot solve; it can make the 31B do what it already does in fewer tokens and with
   fewer malformed tool calls, and it can make E4B edit the right file. Train on in-harness
   trajectories that ended in a resolved task.
4. **Measure with paired runs and process metrics.** On a 30-task subset the standard error of a
   resolve rate is about 9 points, so resolve rate alone cannot separate variants. Compare the
   same tasks across variants and track non-empty patch rate, gold-file hit rate, time to first
   edit, rejected tool calls, tokens per call and timeouts, which move reliably with far fewer
   runs.
5. **Pick the two finals from local evidence**, using the public score only as a sanity check
   that a submission ran.

## Workstreams

### A. Evaluation loop (blocks everything else)

A Kaggle L4x4 notebook that runs any `submissions/<name>` on a fixed task subset through the
official `swegemma` evaluator and writes traces, patches and a per-task table.

- Environment has to pass the gold patches first. The stock notebook passes 52 of 129; a rebuilt
  scorer-like environment passes 127 (thread 751487, Apache-2.0 notebook and datasets). Without
  this control a failed task says nothing about the agent.
- Fixed dev subset of about 30 tasks, stratified by repository and gold-patch size, plus a
  separate holdout that is never used for prompt tuning or as training data.
- One task per process: `run_command` is synchronous and one slow command stalls every task
  sharing the event loop.
- Trace analysis script: the process metrics listed above, and a failure label per task
  (no edit / wrong file / right file wrong fix / tool-call failure / timeout).
- Cost: 30 tasks at a 4.5 min cap is about 2.5 L4x4-hours, a sixth of a week's quota.

### B. Agent engineering without training

Start from `submissions/baseline_31b` (single agent, thinking on, thoughts kept, six tools,
4.5 min cap). Candidate changes, ordered by expected effect per unit of evaluation cost:

1. Time cap and tool-call budget: find the largest cap that is safe for the real task count.
   `gda budget` gives the worst case; the measured runtime of our own first submission
   calibrates the overhead and startup numbers.
2. Failure-driven prompt fixes from our own traces: early edit, no-edit endings, repeated
   rejected `edit_file` calls, full-suite test runs.
3. Output economy: `thinking_budget` 2048 vs 4096, `max_output_tokens`, shorter tool results
   (prompt the agent toward `grep -n` and line ranges).
4. A localisation skill script (`skills/`): one `run_skill_script` call that returns ranked
   candidate files and symbols for the issue text (identifier grep + BM25 was 61% top-5 on the
   public set). Runs in the sandbox, so it has to be fast and dependency-free.
5. Graph tools used the way they actually work (exact symbol ids from grep, then neighbours).
   Low prior; test once.
6. Structure changes (analyzer `agent_tool`, sequential locate-then-fix agents). Low prior from
   public ablations and each sub-agent costs latency; only if traces show context exhaustion.

### C. Post-training (LoRA)

Organisers and the paper track point here, and it is the only route with room above the 0.24
block. It is also the expensive one, so it gets a go/no-go gate.

- **Data.** Resolved trajectories in the exact harness format (Gemma 4 chat template, tool-call
  and thinking tokens, same tool schemas and system prompt):
  - our own 31B runs on the public tasks that are not in the holdout;
  - the public kit dataset with 103 resolved 31B runs and ~1,600 external trajectories
    (`dmitriigluzdov/gemma-4-serving-and-lora-verification-kit`), after checking its licence and
    format;
  - more tasks mined with the organisers' recipe (commits that change code and tests together)
    from permissively licensed Python repositories, run through the same sandbox. This is the
    part that generalises to unseen repositories and the part that costs engineering time.
  - Selection: keep resolved runs, prefer the shortest successful trajectory per task, drop
    turns with rejected tool calls. This is rejection-sampling self-distillation: no teacher
    licence questions, and it directly targets steps-per-solve.
- **Training.** PEFT LoRA on the unquantised base, served on the QAT checkpoint by vLLM. Start
  at rank 16-32 on attention + MLP projections. Loss on assistant turns only.
- **Serving check before any quality claim.** Adapter trained on the bf16 base must load on the
  `qat-w4a16-ct` checkpoint in vLLM with tensor parallel 4 and change outputs as expected. Do
  this with a tiny throwaway adapter first.
- **Compute.** 31B LoRA was estimated by another participant at ~9 A100-hours per epoch on 200
  trajectories. That does not fit next to evaluation in 15 L4x4-hours a week. E4B training fits
  on a single 24 GB L4. So: E4B LoRA is feasible on Kaggle quota alone; 31B LoRA needs compute
  outside Kaggle (see open decisions).
- **Gate (target 2026-11-21).** Ship a LoRA in a final only if it beats the same config without
  the adapter on the holdout in paired comparison and does not lengthen the run.

### D. Small-model bonus ($10k, E2B/E4B)

Untuned E4B submits a patch on nearly every task but edits the wrong file and overwrites whole
files; the best small-model score was 0.06 on 2026-10-20. The field is thin and the training
cost is low, so the expected value per GPU-hour is high. The cost is one of the two final
selections, which then cannot hold a second 31B variant.

Reuse workstream A unchanged, then: an E4B-specific prompt (it needs more explicit procedure),
the localisation skill from B4, and a LoRA trained on 31B resolved trajectories.

### E. Submission operations

- One submission per day and none while one is pending; with queue delays, plan on roughly
  12-16 scored submissions, not 22.
- Each upload is `gda pack` output with its `manifest.json` (git commit, zip hash, config)
  logged in [EXPERIMENTS.md](EXPERIMENTS.md).
- Use submissions for things local runs cannot tell us: real runtime against 12 h, whether an
  adapter loads on the scorer, and repeated runs of the leading candidate to see its spread.
- The last submission day cannot be retried. Finals are frozen by 2026-11-29.

## Timeline

| Date | Milestone |
| --- | --- |
| Nov 11 | First submission (`baseline_31b`) to get a score and a real runtime measurement |
| Nov 13 | Evaluation loop working: gold-patch control passes, dev subset and holdout fixed, trace metrics |
| Nov 14 | Quota resets; first full paired comparison of baseline variants |
| Nov 17 | Best no-training 31B config chosen (workstream B items 1-3) |
| Nov 18 | Throwaway LoRA served end to end on Kaggle (C serving check); trajectory set v1 |
| Nov 21 | LoRA go/no-go for 31B; E4B LoRA v1 evaluated |
| Nov 25 | Entry/merger deadline. Decide whether a final slot goes to E4B |
| Nov 29 | Freeze the two final candidates |
| Nov 30 - Dec 2 | Repeat submissions of the finals only; select finals; reproducibility notes |

The paper track closes on Nov 12 and is not planned for.

## Risks

| Risk | Mitigation |
| --- | --- |
| Run exceeds 12 h (unknown hidden task count, slow repositories) | Worst-case budgeting in `gda validate`; first submission at a cap known to finish in ~10 h; raise the cap only with measured headroom |
| Local environment does not match the scorer | Gold-patch control before every evaluation campaign; treat leaderboard runtime as ground truth for timing |
| Overfitting prompts or adapters to four public repositories | Holdout never used for tuning or training; add external repositories to training data; prefer repository-agnostic instructions |
| Evaluation noise drives decisions | Paired comparisons, process metrics, minimum effect size before adopting a change |
| GPU quota runs out | 30-task subset as the unit of evaluation; budget table per week in TODO; external compute if available |
| Adapter fails to load on the scorer | Serving check with a tiny adapter early, as its own submission |
| Code-sharing rule | Repository is private (checked 2026-11-10); making it public requires publishing on Kaggle too |
| Kaggle-side failures and queue delays | No dependence on the last two days; finals chosen from already scored submissions |

## Open decisions

1. **Compute outside Kaggle.** 31B LoRA training and full 129-task evaluations do not fit in 15
   L4x4-hours a week. Recommendation: if any A100/H100-class GPU time is available elsewhere,
   use it for 31B training and trajectory generation and keep Kaggle quota for scorer-faithful
   evaluation; if not, do 31B without training and put the LoRA effort into E4B.
2. **Final slot for E4B.** Recommendation: decide on Nov 25. Give E4B a slot if our 31B
   candidates are not clearly separated from each other, since a second near-identical 31B
   entry adds little.
3. **Teacher models for trajectories.** Recommendation: Gemma self-distillation plus open-weight
   teachers under permissive licences only; no proprietary API outputs in training data.
