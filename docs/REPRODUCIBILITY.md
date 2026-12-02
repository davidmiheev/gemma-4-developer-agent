# Reproducibility and final-candidate package

Status: updated 2026-12-02 after `v5_cg_rl1` scored 0.12. The evidence-backed final pair is
`refs/budget_fit` plus `experiments/v3`; Kaggle UI selection is still open and must be completed
before the 2026-12-02 23:59 UTC deadline.

This repository is private during the competition and is licensed Apache-2.0. Competition data,
model weights and Kaggle datasets are not committed; the exact external artifacts are identified
below by owner, dataset/model name, version-independent slug, hash where available, and licence.

## 1. Candidate inventory

Public leaderboard scores are noisy: the public set is about 58 tasks, so one task is about
0.017 and differences below roughly 0.05 are not reliable evidence on their own.

| Candidate | Public score | Kaggle ref | Zip sha256 (first 12) | Git commit | Role |
| --- | ---: | ---: | --- | --- | --- |
| `refs/budget_fit` | 0.17 | 58288491 | `b33d7836ecf3` | `a91131d` | Safe reference candidate; third-party Apache-2.0 prompt, unchanged |
| `experiments/v3` | 0.17 | 58353446 | `27f2fd0a572b` | `396fb8c` | Best fully in-repo no-training candidate |
| `experiments/budget_fit_rl` (`rl_r0`) | 0.17 | 58787925 | `aec8093045a1` | `20e7837` | Proves scorer adapter serving; adapter showed no local win |
| `experiments/v5` | 0.15 | 58908136 | `5aa5b90a81da` | `34dee9d` | Budget-Fit plus v3 fix rules; within noise of leaders |
| `experiments/v5_cg` | 0.12 | 58991983 | `1d9b7527c0b9` | `991c3ef` | First cg skill scorer test |
| `experiments/budget_fit_rl1` (`rl_r1`) | 0.12 | 59069868 | `4da87439387b` | `9726169` | Adapter control in mismatched Budget-Fit prompt |
| `experiments/v5_cg_rl1` (`rl_r1`) | 0.12 | 59177849 | `19ac1eb9ac34` | `9726169` | More training-aligned cg+adapter test; exactly level with unadapted `v5_cg` |

## 2. Final-selection decision matrix

Recommended final pair: **`refs/budget_fit` plus `experiments/v3`**. Rationale: both already
scored 0.17, they are independent prompt families, neither depends on adapter serving, and both
use the 8-minute/28-call budget shape. `v5_cg_rl1` scored only 0.12, exactly level with
unadapted `v5_cg`, so there is no scorer evidence that the aligned `rl_r1` adapter helps.

| `v5_cg_rl1` public result | Recommended action |
| --- | --- |
| at least 0.18 | Strongly consider `budget_fit` + `v5_cg_rl1`: one safe reference plus the aligned RL/cg bet |
| 0.15-0.17 | Still noise-level with current leaders; prefer `budget_fit` + `v3` unless David explicitly wants the RL diversity bet |
| at most 0.14 | Treat as negative scorer evidence; select `budget_fit` + `v3` |

`experiments/budget_fit_rl` (`rl_r0`) is the alternative second slot only if maximising
adapter diversity is more important than independent prompt evidence. It scored 0.17, but the
adapter itself had no measured local benefit and its cap is shorter.

Final selection checklist:

- [x] Wait for or consciously abandon `v5_cg_rl1` ref 59177849 (scored 0.12).
- [ ] Choose two candidates using the matrix above.
- [ ] Verify both rows and manifests in `docs/EXPERIMENTS.md`.
- [ ] Select the same two submissions in the Kaggle UI before 2026-12-02 23:59 UTC.
- [ ] Record the final selections in `docs/EXPERIMENTS.md` and `docs/TODO.md`.

## 3. Inference reproduction

Common requirements:

- private checkout of this repository at the manifest's `git_commit`;
- Python environment with the package installed (`pip install -e .` or the project venv);
- Kaggle API access for datasets/models/competition submission;
- competition rules accepted on Kaggle;
- adapter candidates additionally require the private Kaggle dataset
  `davidmiheev/gda-adapters`.

Pack a no-adapter candidate:

```bash
gda validate experiments/v3
gda pack experiments/v3 -o dist/v3
```

Pack an adapter candidate exactly as done for `v5_cg_rl1`:

```bash
mkdir -p data/gda-adapters-current
kaggle datasets download -d davidmiheev/gda-adapters \
  -p data/gda-adapters-current --unzip
cp data/gda-adapters-current/rl_r1/adapter_config.json \
   data/gda-adapters-current/rl_r1/adapter_model.safetensors \
   experiments/v5_cg_rl1/adapters/rl_r1/
gda validate experiments/v5_cg_rl1
gda pack experiments/v5_cg_rl1 -o dist/v5_cg_rl1
```

Expected `v5_cg_rl1` manifest values at commit `9726169`:

- zip sha256 first 12: `19ac1eb9ac34`
- zip bytes: 180,151,096
- model: `gemma-4-31b-it-qat-w4a16-ct`
- adapter: `rl_r1`
- evaluation: 28 tool calls, 5.3 minutes, 80 turns, 240-second command timeout
- sampling: temperature 0.2, top-p 0.95, max output tokens 8192, thinking budget 4096,
  thoughts included

The adapter weight sha256 for `rl_r1` is
`1181b7deebe56b0ec4d442a44b1495ad26264d75f70146a66b501117ab5e943d`.

## 4. `rl_r1` training reproduction

### Data collection

Round 1 locate rollouts:

```bash
gda kernel agent experiments/locate_trace --slug gda-berth-rl1 \
  --tasks-file splits/berth_rl.txt --task-dataset jayp2005/berth-swe-tasks \
  --accelerator l4x4 --repeats 2 --rollout-concurrency 16 \
  --eval-override max_time_minutes=12
```

Round 2 pre-reset locate rollouts:

```bash
gda kernel agent experiments/locate_trace --slug gda-berth-rl-prereset \
  --tasks-file splits/berth_rl_prereset24.txt --task-dataset jayp2005/berth-swe-tasks \
  --accelerator l4x4 --owner davidmiheev --repeats 4 --rollout-concurrency 16 \
  --max-wall-minutes 100 --eval-override max_time_minutes=12
```

Fetch and score both rounds together, then convert the non-zero-advantage calls to packed
training records. The exact local paths are examples; the important invariant is that both
rounds are scored jointly so overlapping tasks share a baseline:

```bash
gda kernel fetch gda-berth-rl1
gda kernel fetch gda-berth-rl-prereset
gda locate-score results/gda-berth-rl1 results/gda-berth-rl-prereset \
  --gold data/gold_locations_berth.json \
  --out results/joint_advantages.jsonl
python training/from_calls.py convert results/joint_advantages.jsonl \
  TOKENIZER_DIR data/rl_locate_rounds1_2.jsonl
```

The conversion groups by bundle/task, marks steps shared by every run of a task as context-only,
and produced 287 trajectories, 3,508 steps, 0 malformed steps and 88 shared leading steps.
The resulting JSONL is in private dataset `davidmiheev/gda-rl-data` as
`rl_locate_rounds1_2.jsonl`; it is not committed.

### Kaggle training kernel

Build/push command shape:

```bash
gda kernel train --slug gda-train-rl-rounds12 --accelerator l4x4 \
  --data-files rl_locate_rounds1_2.jsonl \
  --extra-dataset davidmiheev/gda-rl-data \
  --rank 16 --lr 0.0001 --epochs 1.0 --max-minutes 600 \
  --max-tokens 16384 --grad-accum 4 \
  --extra-args --reweight global --min-weight 0.5 --holdout-share 0.2 \
    --negative-scale 0.3 --eval-sequences 4 --sign-sequences 3
```

The builder adds `--save-every 5` and `--load-4bit`. Training used the Transformers checkpoint
`google/gemma-4/Transformers/gemma-4-31b-it-qat-q4_0-unquantized/2` on Kaggle L4x4.

Measured run facts from `results/gda-train-rl-rounds12/report.json`:

- exit code 0, 425.9 minutes wall;
- 61 train trajectories, 20 held-out trajectories;
- 180 train packed sequences, 50 held-out sequences;
- 1,924,369 input tokens, 371,908 supervised tokens;
- rank 16, alpha 16, targets `q_proj,k_proj,v_proj,o_proj`;
- 45 optimiser steps, 80 tokens/s;
- train loss 0.1346; held-out eval loss 0.2716 before, 0.2465 after;
- good/bad held-out loss separation 0.0616 before, 0.0814 after.

The resulting adapter was uploaded to private dataset `davidmiheev/gda-adapters` in folder
`rl_r1` with `adapter_config.json`, `adapter_model.safetensors` and `training_summary.json`.

## 5. Software environment

Training kernel image facts from the completed run:

- Python 3.12.13;
- torch 2.10.0+cu128;
- transformers upgraded to 5.13.1 from the competition wheelhouse;
- peft 0.19.1;
- accelerate 1.13.0;
- bitsandbytes 0.46.1;
- safetensors 0.8.0;
- tokenizers 0.22.2;
- 4 x NVIDIA L4, 23,034 MiB each; 189 GiB system memory.

Inference uses the competition harness/serving environment, not this repository's local venv:
Kaggle model `gemma-4-31b-it-qat-w4a16-ct`, the competition wheelhouse, `swegemma`, ADK,
vLLM and sandbox wheels. The exact scorer environment is Kaggle-controlled and may drift.

Known serving caveat: local rollout kernels patch a vLLM 0.19.1 Gemma 4 tool-parser infinite
loop involving square brackets in unquoted array elements. The official scorer is unpatched.
`v5_cg` and `v5_cg_rl1` therefore forbid square brackets in skill arguments, omit built-in
list-argument graph tools, and avoid cg commands that take raw code/tracebacks.

## 6. External inputs and licences

| Input | Use in final work | Licence / terms recorded |
| --- | --- | --- |
| This repository | training and inference code, prompts, skills, documentation | Apache-2.0 |
| `refs/budget_fit` | possible final candidate; unchanged third-party reference | Apache-2.0 according to `refs/README.md` |
| Google Gemma 4 checkpoints | base model for inference and LoRA training | Google/Gemma model terms supplied with the Kaggle/HF model; verify before publication |
| `jayp2005/berth-swe-tasks` | task pool for self-generated RL rollouts | Apache-2.0 |
| `dmitriigluzdov/gemma-4-serving-and-lora-verification-kit` | earlier audits/preflights; not the data used for `rl_r1` | data CC BY 4.0, utilities Apache-2.0 |
| Competition data/wheelhouse | inference harness and evaluation only | competition-provided; not redistributed here |
| `davidmiheev/gda-rl-data` | private derived training data generated by our agent on Berth tasks | derived artifact; upstream Berth tasks Apache-2.0 |
| `davidmiheev/gda-adapters` | private trained adapter artifacts | derived artifact; base model terms apply |

No proprietary teacher model output was used for `rl_r1`: the trajectories are self-generated
by the Gemma agent on Berth tasks. The Qwen teacher tiers were audited but not used.

## 7. Determinism and expected variance

Exact numerical reproduction is not guaranteed because vLLM serving, GPU kernels, Kaggle image
versions and scorer queues can change. The training sequence order is fixed by `--order-seed 0`,
but inference remains nondeterministic in practice even at temperature 0.2. Public leaderboard
score differences under about 0.05 should be treated as noise unless repeated or paired.

## 8. Publication blockers / final checks

- [x] Fill in `v5_cg_rl1` score and final recommendation.
- [ ] Confirm David agrees with `budget_fit` + `v3` and select them in the Kaggle UI.
- [ ] Record final Kaggle UI selections with timestamp.
- [ ] Verify Gemma model terms before any public release of adapter weights.
- [ ] If the repository is made public for winners, publish/share it in the manner required by
      the competition rules rather than only opening the private GitHub repo.
- [ ] Ensure `data/`, `results/`, `dist/`, model weights and Kaggle credentials remain outside
      git history.
