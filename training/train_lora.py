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
        return {"input_ids": ids, "labels": labels}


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
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def build_sequences(paths: list[str], max_tokens: int, pack: str, stop_id: int | None,
                    holdout_share: float) -> tuple[list[dict], list[dict], dict]:  # fmt: skip
    trajectories = [t for p in paths for t in data_mod.kit_trajectories(p)]
    train, valid = data_mod.split_by_repository(trajectories, holdout_share)
    stop = stop_id if pack == "rendered" else None
    if pack == "step":  # one sequence per step: exact targets, most compute

        def to_seqs(group):
            return [s for t in group for step in t["steps"]
                    for s in data_mod.pack_trajectory([step], max_tokens)]  # fmt: skip
    else:

        def to_seqs(group):
            return [
                s for t in group for s in data_mod.pack_trajectory(t["steps"], max_tokens, stop)
            ]

    train_seqs, valid_seqs = to_seqs(train), to_seqs(valid)
    info = {
        "trajectories_train": len(train), "trajectories_valid": len(valid),
        "sequences_train": len(train_seqs), "sequences_valid": len(valid_seqs),
        "tokens_train": sum(len(s["input_ids"]) for s in train_seqs),
        "supervised_tokens_train": sum(x != data_mod.IGNORE for s in train_seqs for x in s["labels"]),
    }  # fmt: skip
    return train_seqs, valid_seqs, info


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
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments

    train_seqs, valid_seqs, info = build_sequences(
        args.data, args.max_tokens, args.pack, args.stop_id, args.holdout_share
    )
    vocab = None
    if args.smoke:
        model_id = args.model or "hf-internal-testing/tiny-random-gpt2"
        model = AutoModelForCausalLM.from_pretrained(model_id)
        vocab = model.config.vocab_size
        limit = getattr(model.config, "n_positions", 512)
        train_seqs = [{"input_ids": s["input_ids"][-limit:], "labels": s["labels"][-limit:]}
                      for s in train_seqs[:8]]  # fmt: skip
        valid_seqs = train_seqs[:2]
        args.targets, args.max_steps, args.grad_accum = ["c_attn"], 2, 1
    else:
        kwargs: dict = {"torch_dtype": torch.bfloat16, "device_map": "auto"}
        if args.load_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
            )  # fmt: skip
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
        model.gradient_checkpointing_enable()
    model.config.use_cache = False

    alpha = args.alpha if args.alpha is not None else args.rank
    model = get_peft_model(
        model,
        LoraConfig(r=args.rank, lora_alpha=alpha, lora_dropout=0.0, bias="none",
                   target_modules=args.targets, task_type="CAUSAL_LM"),
    )  # fmt: skip
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info.update(rank=args.rank, alpha=alpha, scale=alpha / args.rank, targets=args.targets,
                trainable_parameters=trainable, pack=args.pack, max_tokens=args.max_tokens)  # fmt: skip
    print(json.dumps(info), flush=True)

    out = Path(args.out)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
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
            report_to=[],
            bf16=not args.smoke and torch.cuda.is_available(),
            use_cpu=args.smoke,
        ),
        train_dataset=Sequences(train_seqs, vocab),
        eval_dataset=Sequences(valid_seqs, vocab) if valid_seqs else None,
        data_collator=collate,
    )
    before = trainer.evaluate()["eval_loss"] if valid_seqs else None
    start = time.time()
    result = trainer.train()
    seconds = time.time() - start
    after = trainer.evaluate()["eval_loss"] if valid_seqs else None
    model.save_pretrained(str(out / "adapter"), safe_serialization=True)
    config_path = out / "adapter" / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["base_model_name_or_path"] = args.base_model_name
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    summary = {
        **info, "train_loss": result.training_loss, "eval_loss_before": before,
        "eval_loss_after": after, "train_seconds": round(seconds, 1),
        "tokens_per_second": round(info["tokens_train"] * args.epochs / max(seconds, 1e-9))
        if args.max_steps < 0 else None,
        "optimizer_steps": result.global_step,
    }  # fmt: skip
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
