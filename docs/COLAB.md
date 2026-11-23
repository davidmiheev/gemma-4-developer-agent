# Running jobs on Colab from the command line

Colab is paid for in compute units, so every step here is about not wasting them. Everything
goes through `scripts/colab.sh`, a thin wrapper around the Colab command-line tool
(`/root/ds-agent/src/colab_mcp/.venv/bin/colab`). Use the wrapper or the tool directly, not
the `mcp__colab__*` connector: the connector gives up after 60 seconds and a GPU request
takes longer than that.

## The short version

```bash
scripts/colab.sh list                         # what is running, and the balance
scripts/colab.sh up gda-g4 G4                 # request a runtime (returns at once)
scripts/colab.sh list                         # repeat until gda-g4 is listed
tar czf /tmp/code.tgz training/train_lora.py training/data.py data/rl_round0b.jsonl \
    data/kit/lora_native_resolved.jsonl
scripts/colab.sh put gda-g4 /tmp/code.tgz /content/code.tgz
scripts/colab.sh start gda-g4 colab/train_31b.sh
scripts/colab.sh get gda-g4 /content/job.log        # progress; any remote file works
scripts/colab.sh fetch gda-g4 /content/adapters.tgz results/colab/adapters.tgz
scripts/colab.sh down gda-g4                  # always; then check the balance it prints
```

## What we have

| Runtime | Memory | Cost | Notes |
|---|---|---|---|
| L4 | 24 GB GPU, 52 GB RAM, 113 GB disk, 12 CPUs | 1.94 units/h (measured) | granted within a few minutes |
| G4 (RTX PRO 6000 Blackwell) | 96 GB GPU, 176 GB RAM, 113 GB disk | 10.05 units/h (measured) | can take many minutes and several requests |
| A100 | 40 GB GPU | | never granted on 2026-11-16 (four requests, 9 minutes) |

The balance was 76.95 units on 2026-11-16. The machines run Python 3.13 with torch 2.14,
transformers 5.22 and peft 0.21 preinstalled, and have open internet.

## Rules learned the hard way

1. **One request at a time, and never kill a pending request and retry.** A request that is
   cancelled locally can still be granted minutes later. That left a second L4 running
   unnoticed for about half an hour. `scripts/colab.sh up` refuses to send a second request
   while one is pending, and `down` stops every runtime the server knows about, including
   ones the local tool has no name for.
2. **A runtime lives only while something here stays connected to it and its kernel is
   busy.** Two runs were lost before this was clear:
   - a job started as a background process (`nohup ... &`, a thread) leaves the kernel idle,
     and the runtime was reclaimed about 15 minutes later;
   - when this session's worker restarted, the local `colab exec` processes died and both
     runtimes (an L4 and a G4, 9 minutes into its job) were released within minutes.
   `scripts/colab.sh start` runs the job as one long notebook cell and keeps the local
   command attached. Nothing protects against a worker restart, so plan for losing the
   runtime: `--save-every` in training, `scripts/colab.sh watch` to copy the saved adapter
   here every few minutes, and `--init-adapter` to continue on a new runtime. After a restart of
   this machine, run `scripts/colab.sh reattach NAME` at once (a G4 died within minutes of the
   connection dropping on 2026-11-17 02:46; after a restart at 08:09 the G4 was
   reattached within two minutes and kept training). The restarts seem to come from this session going idle
   between turns: both on 2026-11-17 came after a quiet stretch (a wake-up or a new message
   found a freshly started container). While a job's last minutes matter, keep a turn busy
   with a waiting loop (`until ...; do sleep 60; done`, under 10 minutes per command).
3. **While that cell runs, nothing else can be executed** (one kernel, one cell at a time).
   Read progress through files instead: `get` and `fetch` use the file interface, which
   works while the kernel is busy. So a job must write everything worth seeing to files.
4. **Requests for a runtime fail in several ways.** A G4 took under 2 minutes once, and
   another time failed twice (a read timeout after 2 minutes, "Bad Gateway" after 15) before
   the third request was granted in 7 minutes. On 2026-11-17 two requests ended with "Connection reset by
   peer": this session's network proxy closes connections held open for about 7 minutes
   (`curl "$HTTPS_PROXY/__agentproxy/status"` lists them as `server_draining`). `up` now sets
   a 5-minute read timeout so the tool retries on its own, after checking whether the first
   request was granted. `up` waits up to 25 minutes
   (`COLAB_CLI_REQUEST_TIMEOUT`); after a failure check `list` before sending another.
   On 2026-11-22 no GPU was granted at all: 14 G4 requests and one L4 request over 8.5 hours
   each got "Bad Gateway" after 4 minutes on every attempt, while a CPU runtime came in 3
   seconds. A CPU request is the quick test of whether sign-in and the tool still work.
   On a machine without the tool: `pip install google-colab-cli` into a virtual environment
   and set `COLAB=/path/to/venv/bin/colab` (0.7.5 was used that day; the first command prints a
   Google sign-in link and waits for the code).
5. **No credentials on the runtime.** Kaggle and Hugging Face tokens stay on this machine.
   Consequences:
   - Gemma 4 checkpoints are not gated: `hf download google/gemma-4-31B-it-qat-q4_0-unquantized`
     works without a token (8 GB in 30 seconds on the L4).
   - Kaggle datasets, even public ones, return 404 without a login. Whatever a job needs from
     Kaggle is downloaded here and uploaded with `put` (about 2 MB/s: 45 MB in 24 seconds).
   - Competition data therefore stays off Colab unless we decide to upload it; the snapshots
     alone are 20 GB. This is why rollouts stay on Kaggle (docs/RL_PLAN.md).
6. **Files above about 45 MB fail to upload in one request** ("400 Bad Request"; a 180 MB
   adapter did, a 45 MB archive did not). `scripts/colab.sh put` sends anything over 40 MB in
   32 MB chunks (`scripts/colab_put_big.py`, about 3 MB/s) and renames it into place at the
   end. Downloads of 180 MB adapters work in one piece.
7. **`pip uninstall -y torchao` before importing peft.** The preinstalled torchao 0.10 makes
   `get_peft_model` fail ("incompatible version of torchao").
8. **Save as you go.** Use `--save-every` in training and write logs to `/content/gda/`;
   fetch adapters before `down`. Nothing on the runtime survives it.
9. **Always finish with `down` and look at the printed usage rate.** It must be 0.00/hr.

## Signing in

The tool was signed in on 2026-11-16 (`mcp__colab__colab_auth`, the user pastes a one-time
code). If commands start failing with 401, sign in again the same way.

## Memory and speed on the L4 (small model, for reference)

`gemma-4-E4B-it-qat-q4_0-unquantized` in full precision takes 14.8 GB. One training step with
gradient checkpointing: 665 tokens/s at 4,096 tokens, 507 at 8,192, 437 at 12,288; 16,384
does not fit. Without checkpointing not even 4,096 tokens fit. Passing `--attn sdpa` fails
(the audio tower does not support it); the default is fine.

## Memory and speed on the G4 (31B, full precision)

`gemma-4-31B-it-qat-q4_0-unquantized` takes 58.3 GB. One training step with gradient
checkpointing: 486 tokens/s at 8,192 tokens (peak 69 GiB), 314 at 16,384 (peak 80 GiB).
Without checkpointing not even 8,192 tokens fit. The same training on Kaggle's four L4s in
4-bit ran at 88-101 tokens/s.
