"""Kaggle training kernel: LoRA training on the full-precision 31B checkpoint.

Built and pushed by `gda kernel train` (src/gda/kernel.py), which replaces CONFIG_B64 below.
Modes:
  preflight  no GPU. Checks that everything the training run needs is present and readable:
             libraries, the checkpoint, the names of the layers LoRA targets, the training
             data. Costs no quota.
  train      runs training/train_lora.py once per entry of CONFIG["runs"]. A run marked
             "fallback" only starts if the run before it failed (for example: nothing fits in
             memory at full precision, so retry in 4-bit).

Outputs go to /kaggle/working/<run name>/ (adapter/, bench.json, training_summary.json) and
report.json. Another kernel can attach this kernel's output to serve the adapter.
"""

CONFIG_B64 = "__GDA_CONFIG__"

import base64
import glob
import importlib
import importlib.metadata
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

CONFIG = json.loads(base64.b64decode(CONFIG_B64))
MODE = CONFIG["mode"]
OUT = Path("/kaggle/working")
CODE = Path("/tmp/gda_training")
T0 = time.time()
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
LIBRARIES = ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "safetensors", "tokenizers")


def log(msg: str) -> None:
    print(f"[gda {time.time() - T0:6.0f}s] {msg}", flush=True)


def sh(cmd: str) -> str:
    done = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
    return (done.stdout + done.stderr).strip()


def find(pattern: str, what: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits:
        raise SystemExit(f"GDA_FATAL missing input: {what} ({pattern}); is it attached to the kernel?")
    return Path(hits[0])


def versions() -> dict:
    found = {}
    for name in LIBRARIES:
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


# The image's transformers (5.0.0) predates Gemma 4; the harness wheelhouse carries a newer one.
UPGRADE = ("transformers", "huggingface_hub", "tokenizers", "safetensors")


def install_missing() -> list[str]:
    """Install missing or outdated libraries from attached wheels (the machine is offline)."""
    installed = []
    have = versions()
    for name in (*LIBRARIES, "huggingface_hub"):
        wheels = sorted(glob.glob(f"/kaggle/input/**/{name}-*.whl", recursive=True))
        if wheels and (have.get(name) is None or name in UPGRADE):
            if Path(wheels[-1]).name.split("-")[1] == have.get(name):
                continue
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", wheels[-1]], check=True)
            installed.append(Path(wheels[-1]).name)
    # The image's torchao (0.10) is too old for its LoRA library, which then refuses to wrap
    # any layer. Nothing here needs torchao.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], check=False)
    importlib.invalidate_caches()
    return installed


def safetensors_header(path: Path) -> dict:
    with path.open("rb") as fh:
        (size,) = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(size))


def checkpoint_facts(model_dir: Path, targets: list[str]) -> dict:
    """Read tensor names, shapes and types from the weight files without loading them."""
    shards = sorted(model_dir.glob("*.safetensors"))
    dtypes: dict[str, int] = {}
    matched: dict[str, dict] = {}
    parameters = 0
    for shard in shards:
        for name, meta in safetensors_header(shard).items():
            if name == "__metadata__":
                continue
            count = 1
            for dim in meta["shape"]:
                count *= dim
            parameters += count
            dtypes[meta["dtype"]] = dtypes.get(meta["dtype"], 0) + count
            for target in targets:
                if name.endswith(f".{target}.weight"):
                    slot = matched.setdefault(target, {"count": 0, "example": name, "shapes": []})
                    slot["count"] += 1
                    if meta["shape"] not in slot["shapes"]:
                        slot["shapes"].append(meta["shape"])
    return {
        "shards": len(shards),
        "gib_on_disk": round(sum(s.stat().st_size for s in shards) / 2**30, 1),
        "parameters_billion": round(parameters / 1e9, 2),
        "dtypes": dtypes,
        "targets": matched,
    }


def tiny_model_check(model_dir: Path, targets: list[str]) -> dict:
    """Build a shrunken model of the same architecture, attach LoRA, run one training step.

    The real weights do not fit a CPU machine; this still proves that the model class, the
    LoRA library and the saved tensor names work together.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(model_dir)
    text = cfg.text_config
    before = {k: getattr(text, k, None) for k in ("hidden_size", "num_hidden_layers", "num_attention_heads",
                                                  "num_key_value_heads", "head_dim", "global_head_dim")}
    text.hidden_size, text.intermediate_size, text.num_hidden_layers = 64, 128, 6
    text.num_attention_heads, text.num_key_value_heads, text.head_dim = 4, 2, 16
    for key, value in (("global_head_dim", 32), ("num_global_key_value_heads", 1)):
        if hasattr(text, key):
            setattr(text, key, value)
    model = AutoModelForCausalLM.from_config(cfg)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=4, task_type="CAUSAL_LM",
                                         target_modules=rf".*language_model\..*\.({'|'.join(targets)})"))
    ids = torch.randint(10, 1000, (1, 32))
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    out = Path("/tmp/gda_tiny_adapter")
    model.save_pretrained(str(out), safe_serialization=True)
    with safe_open(str(out / "adapter_model.safetensors"), "pt") as fh:
        names = sorted(fh.keys())
    return {"real_text_config": before, "class": type(model.base_model.model).__name__,
            "loss": round(float(loss), 3), "lora_tensors": len(names), "first": names[:2], "last": names[-1]}


def write_code() -> None:
    CODE.mkdir(parents=True, exist_ok=True)
    for name, text in CONFIG["files"].items():
        (CODE / name).write_text(text, encoding="utf-8")


def main() -> int:
    report: dict = {"mode": MODE, "python": sys.version.split()[0]}
    report["gpus"] = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
    report["memory_gib"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30)
    report["disk_working"] = sh("df -h /kaggle/working | tail -1")
    report["versions_in_image"] = versions()
    report["installed_from_wheels"] = install_missing()
    report["versions"] = versions()
    report["wheels_attached"] = sorted(
        Path(w).name
        for w in glob.glob("/kaggle/input/**/*.whl", recursive=True)
        if Path(w).name.lower().startswith(LIBRARIES)
    )
    log(f"versions: {report['versions']}")

    model_dir = find(f"{CONFIG['model']}/**/config.json", f"model {CONFIG['model']}").parent
    data_files = [str(find(name, f"training data {name}")) for name in CONFIG["data_files"]]
    report["model_dir"] = str(model_dir)
    report["model_files"] = sorted(p.name for p in model_dir.iterdir())
    report["data_files"] = data_files
    write_code()

    if MODE == "preflight":
        checks: dict = {}
        report["checks"] = checks
        targets = CONFIG.get("targets") or ["q_proj", "k_proj", "v_proj", "o_proj"]
        checks["checkpoint"] = checkpoint_facts(model_dir, targets)
        try:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(model_dir)
            checks["config"] = {"class": type(cfg).__name__, "model_type": cfg.model_type}
        except Exception as exc:  # noqa: BLE001
            checks["config"] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
        try:
            checks["tiny_model"] = tiny_model_check(model_dir, targets)
        except Exception as exc:  # noqa: BLE001
            checks["tiny_model"] = {"error": f"{type(exc).__name__}: {exc}"[:800]}
        for name in ("peft", "bitsandbytes"):
            try:
                importlib.import_module(name)
                checks[f"import_{name}"] = True
            except Exception as exc:  # noqa: BLE001
                checks[f"import_{name}"] = f"{type(exc).__name__}: {exc}"[:300]
        stats = subprocess.run(
            [sys.executable, str(CODE / "data.py"), data_files[0], "16384", "50"],
            capture_output=True, text=True, check=False,
        )
        checks["data"] = json.loads(stats.stdout) if stats.returncode == 0 else stats.stderr[-500:]
        (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        log("preflight " + json.dumps(checks))
        return 0

    runs = []
    report["runs"] = runs
    previous_failed = False
    for run in CONFIG["runs"]:
        if run.get("fallback") and not previous_failed:
            runs.append({"name": run["name"], "skipped": "previous run succeeded"})
            continue
        out = OUT / run["name"]
        cmd = [
            sys.executable, str(CODE / "train_lora.py"),
            "--model", str(model_dir), "--data", *data_files, "--out", str(out), *run["args"],
        ]
        log(f"run {run['name']}: {' '.join(run['args'])}")
        start = time.time()
        code = subprocess.run(cmd, check=False).returncode
        previous_failed = code != 0
        row = {"name": run["name"], "args": run["args"], "exit_code": code,
               "minutes": round((time.time() - start) / 60, 1)}
        for name in ("bench.json", "training_summary.json"):
            if (out / name).is_file():
                row[name.split(".")[0]] = json.loads((out / name).read_text())
        runs.append(row)
        (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        log(f"run {run['name']} finished: exit {code} after {row['minutes']} min")
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if any(r.get("exit_code") == 0 for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
