"""Supervised LoRA training on served trajectories (loss on assistant turns only).

    python training/train_lora.py --model <bf16 checkpoint dir> \\
        --data data/kit/lora_native_resolved.jsonl --out out/adapter_v1

The adapter is trained on a full-precision copy of the model (optionally loaded in 4-bit to
fit small GPUs) and served on the quantised checkpoint. Defaults are conservative: scale
alpha / rank = 1, attention projections only.

``--smoke`` trains two steps on a tiny random model on CPU to exercise the whole path.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as data_mod


class Sequences(torch.utils.data.Dataset):
    def __init__(self, sequences: list[dict], vocab_size: int | None = None):
        self.items = sequences
        self.vocab_size = vocab_size  # smoke runs fold real ids into a tiny vocabulary

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        item = self.items[index]
        ids, labels = item["input_ids"], item["labels"]
        if self.vocab_size:
            ids = [i % self.vocab_size for i in ids]
            labels = [x if x == data_mod.IGNORE else x % self.vocab_size for x in labels]
        # Trainer drops every key that is not an argument of the model's forward() before
        # the batch is built: the key must be "weights", as in SparseLoss.forward.
        return {"input_ids": ids, "labels": labels, "weights": float(item.get("weight", 1.0))}


class SparseLoss(torch.nn.Module):
    """Next-token loss on the supervised positions only, in small chunks.

    The model's own loss builds scores for every position over the 262k-token vocabulary and
    keeps several copies for the backward pass: about 15 GiB for 2,048 tokens, which is what
    ran the first GPU runs out of memory. Here the output layer is applied to the supervised
    positions a chunk at a time, and each chunk's gradient is collected at the last hidden
    state, so the memory needed no longer grows with the sequence.

    ``weights`` (one number per sequence) scales each sequence's token losses. With a
    trajectory's advantage as its weight this is the policy-gradient loss: replies from runs
    that did better than the others on the same task are made more likely, replies from worse
    runs less likely. The divisor stays the number of supervised tokens.
    """

    def __init__(self, peft_model, chunk: int = 256):
        super().__init__()
        self.peft = peft_model
        base = peft_model.base_model.model
        self.body = getattr(base, base.base_model_prefix)
        self.head = base.get_output_embeddings()
        self.cap = getattr(base.config.get_text_config(), "final_logit_softcapping", None)
        self.chunk = chunk
        # Tells Trainer the model is already placed: it must neither move it nor wrap it in
        # DataParallel. A model that fits one GPU has no map of its own.
        placed = getattr(base, "hf_device_map", None)
        if placed is None and torch.cuda.is_available():  # read the placement off the weights
            placed = {str(i): d for i, d in enumerate(sorted(
                {p.device.index for p in base.parameters() if p.device.type == "cuda"}))}  # fmt: skip
        if placed:
            self.hf_device_map = placed

    def forward(self, input_ids, labels, attention_mask=None, weights=None):
        hidden = self.body(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        labels = labels.to(hidden.device)
        keep = labels[:, 1:] != data_mod.IGNORE  # position t predicts token t + 1
        states, targets = hidden[:, :-1][keep], labels[:, 1:][keep]
        count = max(targets.numel(), 1)
        device = self.head.weight.device
        train = self.training and torch.is_grad_enabled()
        leaf = states.detach().to(device).requires_grad_(train)
        targets = targets.to(device)
        scale = None
        if weights is not None:
            rows = weights.to(hidden.device, torch.float32)[:, None].expand(keep.shape)
            scale = rows[keep].to(device)
        total = torch.zeros((), device=device)
        with torch.enable_grad() if train else torch.no_grad():
            for start in range(0, targets.numel(), self.chunk):
                logits = self.head(leaf[start : start + self.chunk]).float()
                if self.cap is not None:
                    logits = torch.tanh(logits / self.cap) * self.cap
                part = torch.nn.functional.cross_entropy(
                    logits, targets[start : start + self.chunk], reduction="none"
                )
                if scale is not None:
                    part = part * scale[start : start + self.chunk]
                part = part.sum()
                if train:
                    part.backward()
                total += part.detach()
        home = input_ids.device  # Trainer insists the loss sits where the inputs were put
        value = (total / count).to(home)
        if not train:
            return {"loss": value}
        if leaf.grad is None:
            return {"loss": states.sum() * 0.0}
        grad = (leaf.grad / count).to(states.device, states.dtype)
        surrogate = (states * grad).sum().to(home)  # same gradient as the true loss
        return {"loss": surrogate + (value - surrogate.detach())}


def collate(batch: list[dict], pad_id: int = 0) -> dict[str, torch.Tensor]:
    width = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), width), data_mod.IGNORE, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for row, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[row, :n] = torch.tensor(b["input_ids"])
        labels[row, :n] = torch.tensor(b["labels"])
        mask[row, :n] = 1
    weights = torch.tensor([float(b.get("weights", 1.0)) for b in batch])
    return {"input_ids": ids, "labels": labels, "attention_mask": mask, "weights": weights}


def build_sequences(paths: list[str], max_tokens: int, pack: str, stop_id: int | None,
                    holdout_share: float, encode=None, extra_limit: int = 0,
                    reweight: str | None = None,
                    min_weight: float = 0.0,
                    negative_scale: float = 1.0) -> tuple[list[dict], list[dict], dict]:  # fmt: skip
    """``paths[0]`` is the main data; trajectories of the other files are capped at
    ``extra_limit`` each (0 = all), shortest first, to bound the cost of external data."""
    trajectories = list(data_mod.kit_trajectories(paths[0], encode))
    for extra in paths[1:]:
        more = [t for t in data_mod.kit_trajectories(extra, encode) if t["steps"]]
        more.sort(key=lambda t: max(len(s["prompt_token_ids"]) for s in t["steps"]))
        trajectories += more[:extra_limit] if extra_limit else more
    if reweight == "global":
        global_weights(trajectories)
    if min_weight:
        trajectories = [t for t in trajectories if abs(t.get("weight", 1.0)) >= min_weight]
    train, valid = data_mod.split_by_repository(trajectories, holdout_share)
    stop = stop_id if pack == "rendered" else None
    if pack == "step":  # one sequence per step: exact targets, most compute

        def to_seqs(group):
            return [{**s, "weight": t.get("weight", 1.0)} for t in group for step in t["steps"]
                    for s in data_mod.pack_trajectory([step], max_tokens)]  # fmt: skip
    else:

        def to_seqs(group):
            return [
                {**s, "weight": t.get("weight", 1.0)}
                for t in group for s in data_mod.pack_trajectory(t["steps"], max_tokens, stop)
            ]  # fmt: skip

    train_seqs, valid_seqs = to_seqs(train), to_seqs(valid)
    for seq in train_seqs:
        seq["advantage"] = seq["weight"]
        if seq["weight"] < 0:
            seq["weight"] *= negative_scale
    for seq in valid_seqs:  # held-out loss is the plain one; the advantage is kept for by_sign()
        seq["advantage"], seq["weight"] = seq["weight"], 1.0
    info = {
        "trajectories_train": len(train), "trajectories_valid": len(valid),
        "sequences_train": len(train_seqs), "sequences_valid": len(valid_seqs),
        "tokens_train": sum(len(s["input_ids"]) for s in train_seqs),
        "supervised_tokens_train": sum(x != data_mod.IGNORE for s in train_seqs for x in s["labels"]),
    }  # fmt: skip
    return train_seqs, valid_seqs, info


def global_weights(trajectories: list[dict], clip: float = 2.0) -> None:
    """Set each run's weight to its reward minus its group's mean, over the spread of all groups.

    Normalising inside a group of two always gives +1 and -1, whether the rewards were 0.08
    and 0.10 or 0.0 and 0.9. One common scale keeps the size of the difference.
    """
    groups: dict[str, list[dict]] = {}
    for t in trajectories:
        if t.get("reward") is not None:
            groups.setdefault(t.get("group") or t.get("task") or "", []).append(t)
    centred = []
    for runs in groups.values():
        mean = sum(r["reward"] for r in runs) / len(runs)
        centred += [(r, r["reward"] - mean) for r in runs]
    spread = (sum(c * c for _, c in centred) / max(len(centred), 1)) ** 0.5 or 1.0
    for run, c in centred:
        run["weight"] = max(-clip, min(clip, c / spread))


def by_sign(model, sequences: list[dict], vocab: int | None, per_sign: int = 6) -> dict | None:
    """Plain loss on sequences from better-than-average and worse-than-average runs.

    The check that a policy-gradient step did what it should: afterwards the model must find
    the replies of good runs more likely (loss down) and those of bad runs less likely (up).
    None when the data carries no advantages (ordinary imitation training).
    """
    ranked = sorted(sequences, key=lambda s: -abs(s.get("advantage", 1.0)))  # clearest cases first
    groups = {"good_runs": [s for s in ranked if s.get("advantage", 1.0) > 0][:per_sign],
              "bad_runs": [s for s in ranked if s.get("advantage", 1.0) < 0][:per_sign]}  # fmt: skip
    if not groups["bad_runs"]:
        return None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    was_training = model.training
    model.eval()
    out = {}
    with torch.no_grad():
        for name, group in groups.items():
            losses = []
            for seq in group:
                batch = collate([Sequences([seq], vocab)[0]])
                batch.pop("weights")
                losses.append(float(model(**{k: v.to(device) for k, v in batch.items()})["loss"]))
            out[name] = round(sum(losses) / len(losses), 4) if losses else None
            out[name + "_sequences"] = len(losses)
    model.train(was_training)
    return out


def bench(model, sequences: list[dict], lengths: list[int]) -> list[dict]:
    """Time one forward and backward pass per sequence length; stops at the first that fails.

    Tells how long a training sequence the machine can hold and what a token costs, which
    decides between packed supervised training and anything heavier.
    """
    longest = max(sequences, key=lambda s: len(s["input_ids"]))
    device = model.body.get_input_embeddings().weight.device
    repeat = lambda xs, n: (xs * (n // len(xs) + 1))[:n]
    rows = []
    for length in sorted(lengths):
        batch = torch.tensor([repeat(longest["input_ids"], length)], device=device)
        labels = torch.tensor([repeat(longest["labels"], length)], device=device)
        row: dict = {"length": length}
        try:
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
            seconds = []
            for _ in range(2):  # the first pass includes warm-up
                start = time.time()
                model(input_ids=batch, labels=labels)["loss"].backward()
                model.zero_grad(set_to_none=True)
                seconds.append(round(time.time() - start, 2))
            row.update(
                fits=True, seconds=seconds, tokens_per_second=round(length / seconds[-1]),
                peak_gib=[round(torch.cuda.max_memory_allocated(i) / 2**30, 1)
                          for i in range(torch.cuda.device_count())],
            )  # fmt: skip
        except RuntimeError as exc:  # torch.OutOfMemoryError is a RuntimeError
            if "out of memory" not in str(exc).lower():
                raise
            model.zero_grad(set_to_none=True)
            del batch, labels
            torch.cuda.empty_cache()
            row.update(fits=False, error=str(exc)[:1500])
        print(json.dumps({"bench": row}), flush=True)
        rows.append(row)
        if not row["fits"]:
            break
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="directory or hub id of the trainable (bf16) checkpoint")
    ap.add_argument("--data", nargs="+", required=True, help="kit-format lora_*.jsonl files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--pack", choices=["rendered", "step"], default="rendered")
    ap.add_argument("--stop-id", type=int, default=50, help="token id of <|tool_response>")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=None, help="default: equal to rank (scale 1)")
    ap.add_argument("--targets", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--holdout-share", type=float, default=0.1)
    ap.add_argument("--load-4bit", action="store_true", help="bitsandbytes 4-bit base (QLoRA)")
    ap.add_argument("--base-model-name", default="google/gemma-4-31b-it-qat-w4a16-ct",
                    help="written into adapter_config.json; must be the served model")  # fmt: skip
    ap.add_argument("--bench-lengths", type=int, nargs="+",
                    help="before training, time one step at each of these sequence lengths")  # fmt: skip
    ap.add_argument("--auto-max-tokens", action="store_true",
                    help="train at the longest --bench-lengths value that fits in memory")
    ap.add_argument("--bench-only", action="store_true")
    ap.add_argument("--rival-bench", help="bench.json of another loading mode; exit with code 4 "
                    "instead of training if that mode fits longer sequences or is faster")  # fmt: skip
    ap.add_argument("--max-minutes", type=float, help="stop training after this and save")
    ap.add_argument("--tokenizer", help="tokenizer.json (default: in --model); needed for "
                    "external kit tiers, whose prompts are stored as text")  # fmt: skip
    ap.add_argument("--extra-limit", type=int, default=0,
                    help="trajectories taken from each data file after the first (0 = all)")
    ap.add_argument("--eval-sequences", type=int, default=8,
                    help="held-out sequences scored before and after (each costs a forward pass)")  # fmt: skip
    ap.add_argument("--sign-sequences", type=int, default=6,
                    help="clearest sequences per advantage sign in the before/after check")
    ap.add_argument("--save-every", type=int, default=0,
                    help="also save the adapter every N optimizer steps, so a crash loses little")
    ap.add_argument("--gpu-headroom-gib", type=float, default=5.0,
                    help="memory per GPU kept free of weights, for activations")  # fmt: skip
    ap.add_argument("--no-grad-checkpointing", action="store_true",
                    help="keep all activations: faster when the GPU has the memory for it")
    ap.add_argument("--bench-both", action="store_true",
                    help="with --bench-lengths: also time steps without gradient checkpointing "
                    "and train that way if --max-tokens fits and it is faster")  # fmt: skip
    ap.add_argument("--attn", help="attention implementation passed to the loader (sdpa, eager)")
    ap.add_argument("--reweight", choices=["global"],
                    help="recompute weights from the records' rewards: (reward - mean of the "
                    "run's group) / spread over all groups, so near-ties count for little")  # fmt: skip
    ap.add_argument("--init-adapter", help="continue from this saved adapter folder (after a "
                    "lost runtime); rank and targets come from the adapter")  # fmt: skip
    ap.add_argument("--skip-sequences", type=int, default=0,
                    help="with --init-adapter: training sequences the saved adapter has already "
                    "seen (optimizer steps x --grad-accum); the order is fixed by --order-seed")  # fmt: skip
    ap.add_argument("--order-seed", type=int, default=0)
    ap.add_argument("--negative-scale", type=float, default=1.0,
                    help="multiply negative weights by this; below 1 the update leans towards "
                    "imitating good runs, which keeps the loss on good runs from rising too")  # fmt: skip
    ap.add_argument("--min-weight", type=float, default=0.0,
                    help="drop training trajectories whose |weight| is below this")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments

    if args.auto_max_tokens and not args.bench_lengths:
        ap.error("--auto-max-tokens needs --bench-lengths")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    encode = None
    tokenizer_file = Path(args.tokenizer or f"{args.model}/tokenizer.json")
    if len(args.data) > 1 and tokenizer_file.is_file():
        from tokenizers import Tokenizer

        _tok = Tokenizer.from_file(str(tokenizer_file))
        encode = lambda text: _tok.encode(text, add_special_tokens=False).ids
    train_seqs, valid_seqs, info = build_sequences(
        args.data, args.max_tokens, args.pack, args.stop_id, args.holdout_share, encode,
        args.extra_limit, args.reweight, args.min_weight, args.negative_scale,
    )
    vocab = None
    if args.smoke:
        model_id = args.model or "hf-internal-testing/tiny-random-gpt2"
        model = AutoModelForCausalLM.from_pretrained(model_id)
        vocab = model.config.vocab_size
        limit = getattr(model.config, "n_positions", 512)
        train_seqs = [{**s, "input_ids": s["input_ids"][-limit:], "labels": s["labels"][-limit:]}
                      for s in train_seqs[:8]]  # fmt: skip
        valid_seqs = train_seqs[:2]
        args.targets, args.max_steps, args.grad_accum = ["c_attn"], 2, 1
    else:
        # Without a cap the loader fills the first GPUs with weights to the last byte and
        # the first training step has nowhere to put its activations.
        kwargs: dict = {"dtype": torch.bfloat16, "device_map": "auto", "max_memory": {
            i: f"{int(torch.cuda.get_device_properties(i).total_memory / 2**30 - args.gpu_headroom_gib)}GiB"
            for i in range(torch.cuda.device_count())
        }}  # fmt: skip
        if args.load_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )  # fmt: skip
        if args.attn:
            kwargs["attn_implementation"] = args.attn
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
        import gc
        from collections import Counter

        gc.collect()
        torch.cuda.empty_cache()  # 4-bit loading leaves freed full-precision buffers cached
        print(json.dumps({"after_load": {
            "max_memory": kwargs["max_memory"],
            "modules_per_device": dict(Counter(str(d) for d in (getattr(model, "hf_device_map", None) or {"": 0}).values())),
            "allocated_gib": [round(torch.cuda.memory_allocated(i) / 2**30, 1)
                              for i in range(torch.cuda.device_count())],
            "reserved_gib": [round(torch.cuda.memory_reserved(i) / 2**30, 1)
                             for i in range(torch.cuda.device_count())],
        }}), flush=True)  # fmt: skip
        if not args.no_grad_checkpointing:
            model.gradient_checkpointing_enable()
    model.config.use_cache = False

    alpha = args.alpha if args.alpha is not None else args.rank
    # The vision and audio towers have layers with the same names that LoRA cannot wrap and
    # that the agent never uses: match the text model only.
    targets = args.targets if args.smoke else rf".*language_model\..*\.({'|'.join(args.targets)})"
    if args.init_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        model = get_peft_model(
            model,
            LoraConfig(r=args.rank, lora_alpha=alpha, lora_dropout=0.0, bias="none",
                       target_modules=targets, task_type="CAUSAL_LM"),
        )  # fmt: skip
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info.update(rank=args.rank, alpha=alpha, scale=alpha / args.rank, targets=args.targets,
                trainable_parameters=trainable, pack=args.pack, max_tokens=args.max_tokens)  # fmt: skip
    print(json.dumps(info), flush=True)
    peft_model, model = model, SparseLoss(model)

    if args.bench_lengths and not args.smoke:
        model.train()
        rows = bench(model, train_seqs, args.bench_lengths)
        (out / "bench.json").write_text(json.dumps(rows, indent=2) + "\n")
        if args.bench_both:
            inner = peft_model.base_model.model
            inner.gradient_checkpointing_disable()
            torch.cuda.empty_cache()
            plain = bench(model, train_seqs, args.bench_lengths)
            (out / "bench_no_checkpointing.json").write_text(json.dumps(plain, indent=2) + "\n")
            speed = lambda table: max((r["tokens_per_second"] for r in table if r.get("fits")
                                       and r["length"] >= min(args.max_tokens, max(args.bench_lengths))),
                                      default=0)  # fmt: skip
            keep_plain = speed(plain) > speed(rows)
            print(json.dumps({"checkpointing": not keep_plain, "tokens_per_second_with": speed(rows),
                              "tokens_per_second_without": speed(plain)}), flush=True)  # fmt: skip
            if keep_plain:
                rows = plain
            else:
                inner.gradient_checkpointing_enable()
            torch.cuda.empty_cache()
        fitting = [r["length"] for r in rows if r["fits"]]
        if args.bench_only:
            return 0
        if args.auto_max_tokens:
            if not fitting:
                print(json.dumps({"fatal": "no bench length fits in memory"}), flush=True)
                return 3
            if args.rival_bench and Path(args.rival_bench).is_file():
                def best(bench_rows):  # longest length that fits, then speed at that length
                    ok = [r for r in bench_rows if r.get("fits")]
                    return max(((r["length"], r["tokens_per_second"]) for r in ok), default=(0, 0))

                mine, rival = best(rows), best(json.loads(Path(args.rival_bench).read_text()))
                print(json.dumps({"bench_best": mine, "rival_best": rival}), flush=True)
                if rival > mine:
                    return 4
            args.max_tokens = max(fitting)
            train_seqs, valid_seqs, repacked = build_sequences(
                args.data, args.max_tokens, args.pack, args.stop_id, args.holdout_share,
                encode, args.extra_limit, args.reweight, args.min_weight, args.negative_scale,
            )
            info.update(repacked, max_tokens=args.max_tokens)
            print(json.dumps(info), flush=True)

    # Our own fixed order, not Trainer's shuffle: a run cut short can then continue with
    # exactly the sequences it has not seen.
    import random

    random.Random(args.order_seed).shuffle(train_seqs)
    train_seqs = train_seqs[args.skip_sequences:]
    print(json.dumps({"order_seed": args.order_seed, "skipped": args.skip_sequences,
                      "sequences_left": len(train_seqs)}), flush=True)  # fmt: skip

    valid_seqs = valid_seqs[:: max(1, len(valid_seqs) // max(args.eval_sequences, 1))][: args.eval_sequences]

    class Deadline(TrainerCallback):
        def __init__(self, minutes: float):
            self.end = time.time() + minutes * 60

        def on_step_end(self, args_, state, control, **kwargs):
            if time.time() > self.end:
                control.should_training_stop = True
            if args.save_every and state.global_step % args.save_every == 0:
                save_adapter()
                print(json.dumps({"saved_at_step": state.global_step}), flush=True)

    def save_adapter() -> None:
        peft_model.save_pretrained(str(out / "adapter"), safe_serialization=True)
        config_path = out / "adapter" / "adapter_config.json"
        config = json.loads(config_path.read_text())
        config["base_model_name_or_path"] = args.base_model_name
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    training_args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        lr_scheduler_type="cosine",
        logging_steps=1 if args.smoke else 10,
        save_strategy="no",
        prediction_loss_only=True,
        report_to=[],
        bf16=not args.smoke and torch.cuda.is_available(),
        use_cpu=args.smoke,
    )
    training_args._n_gpu = min(training_args.n_gpu, 1)  # one copy of the model, never DataParallel
    class InOrder(Trainer):
        def _get_train_sampler(self, *args_, **kwargs):
            return torch.utils.data.SequentialSampler(self.train_dataset)

    trainer = InOrder(
        model=model,
        args=training_args,
        train_dataset=Sequences(train_seqs, vocab),
        eval_dataset=Sequences(valid_seqs, vocab) if valid_seqs else None,
        data_collator=collate,
        callbacks=[Deadline(args.max_minutes or 1e9)],
    )
    before = trainer.evaluate()["eval_loss"] if valid_seqs else None
    signs = {"train_before": by_sign(model, train_seqs, vocab, args.sign_sequences),
             "heldout_before": by_sign(model, valid_seqs, vocab, args.sign_sequences)}  # fmt: skip
    print(json.dumps({"by_sign_before": signs}), flush=True)
    start = time.time()
    result = trainer.train()
    seconds = time.time() - start
    after = trainer.evaluate()["eval_loss"] if valid_seqs else None
    signs.update(train_after=by_sign(model, train_seqs, vocab, args.sign_sequences),
                 heldout_after=by_sign(model, valid_seqs, vocab, args.sign_sequences))  # fmt: skip
    save_adapter()
    summary = {
        **info, "train_loss": result.training_loss, "eval_loss_before": before,
        "eval_loss_after": after, "loss_by_advantage_sign": signs, "train_seconds": round(seconds, 1),
        "tokens_per_second": round(
            result.global_step * args.grad_accum * info["tokens_train"]
            / max(info["sequences_train"], 1) / max(seconds, 1e-9)
        ),
        "optimizer_steps": result.global_step,
    }  # fmt: skip
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
