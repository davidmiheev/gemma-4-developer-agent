"""Build a LoRA adapter that provably changes nothing, for checking the serving path.

``lora_B`` is all zeros, so the served model is identical to the base model. A submission
that carries this adapter tests only the mechanics: the scorer finds ``adapters/<name>``,
vLLM loads it on the quantised checkpoint, and the run still finishes in time.

Only layer 0 ``q_proj`` and ``o_proj`` are covered. Their shapes on gemma-4-31b are taken
from the tensor audit in dmitriigluzdov/gemma-4-serving-and-lora-verification-kit; other
layers may differ in shape and are left out on purpose.

    python training/make_identity_adapter.py submissions/lora_check/adapters/identity
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

BASE_MODEL = "google/gemma-4-31b-it-qat-w4a16-ct"
RANK = 4
# module -> (out_features, in_features)
SHAPES = {
    "model.language_model.layers.0.self_attn.q_proj": (8192, 5376),
    "model.language_model.layers.0.self_attn.o_proj": (5376, 8192),
}


def build(out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator(device="cpu").manual_seed(0)
    tensors = {}
    for module, (out_features, in_features) in SHAPES.items():
        prefix = f"base_model.model.{module}"
        a = torch.randn(RANK, in_features, generator=generator) * 0.02
        tensors[f"{prefix}.lora_A.weight"] = a.to(torch.bfloat16)
        tensors[f"{prefix}.lora_B.weight"] = torch.zeros(out_features, RANK, dtype=torch.bfloat16)
    config = {
        "base_model_name_or_path": BASE_MODEL,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": RANK,
        "lora_alpha": RANK,
        "lora_dropout": 0.0,
        "bias": "none",
        "inference_mode": True,
        "target_modules": ["o_proj", "q_proj"],
        "layers_pattern": "layers",
        "fan_in_fan_out": False,
        "modules_to_save": None,
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    weights = out_dir / "adapter_model.safetensors"
    save_file(tensors, str(weights))
    return {
        "tensors": len(tensors),
        "bytes": weights.stat().st_size,
        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "all_lora_B_zero": all(not t.any() for n, t in tensors.items() if "lora_B" in n),
    }


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1]))))
