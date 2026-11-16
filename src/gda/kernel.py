"""Build, push and fetch the Kaggle evaluation kernel (kaggle/eval_kernel.py).

Kaggle kernels take a single code file, so the run configuration (mode, task ids and
the submission bundles themselves) is embedded in the script as base64 JSON. Pushing
goes through the Kaggle CLI because it is the route that reliably attaches the
competition, datasets and model, and selects the L4x4 machine.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from . import pack

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = REPO_ROOT / "kaggle" / "eval_kernel.py"
PLACEHOLDER = 'CONFIG_B64 = "__GDA_CONFIG__"'

COMPETITION = "gemma-4-developer-agent"
# Image of the official Getting Started notebook (Python 3.12, matches the cp312 harness wheels).
DOCKER_IMAGE = (
    "gcr.io/kaggle-private-byod/python"
    "@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"
)
DATASETS = [
    "metric/gemma-4-developer-agent-wheelhouse",  # swegemma, adk-submission, adk-eval-core, vLLM
    "zbigniewkirchner/gemma-4-agent-local-eval-wheels",  # test dependencies missing from the data
    "zbigniewkirchner/gemma-4-agent-local-eval-pythons",  # CPython 3.13 for the task sandbox
]
MODEL_SOURCE = "google/gemma-4/Other/{model}/2"
# name -> (machine_shape, enable_gpu). L4x4 is billed at twice the GPU quota rate.
ACCELERATORS = {"l4x4": ("NvidiaL4", True), "t4x2": ("NvidiaTeslaT4", True), "cpu": (None, False)}
TRAIN_TEMPLATE = REPO_ROOT / "kaggle" / "train_kernel.py"
TRAINING_DIR = REPO_ROOT / "training"
# Public kit with served Gemma 31B trajectories (data CC BY 4.0); see docs/EXPERIMENTS.md.
KIT_DATASET = "dmitriigluzdov/gemma-4-serving-and-lora-verification-kit"
# Full-precision weights of the quantisation-aware-trained 31B model: the checkpoint the
# served 4-bit model was derived from, so adapters trained on it transfer best.
TRAIN_MODEL = "gemma-4-31b-it-qat-q4_0-unquantized"
TRAIN_MODEL_SOURCE = "google/gemma-4/Transformers/{model}/2"
TEXT_SUFFIXES = {".yaml", ".yml", ".md", ".txt", ".py", ".json"}
MAX_EMBEDDED_BINARY_BYTES = 4 * 1024 * 1024  # small test adapters only
MAX_EMBEDDED_TEXT_BYTES = 256 * 1024  # a kernel script may be about 1 MB in total
# Private dataset with large bundle files (cg_vendor.txt from scripts/build_vendor.py).
ATTACHED_DATASET = "{owner}/gda-cg-vendor"


def read_task_ids(path: str | Path | None) -> list[str] | None:
    if path is None:
        return None
    ids = [ln.split("#")[0].strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    return [i for i in ids if i]


def load_bundle(submission_dir: str | Path) -> tuple[dict[str, Any], pack.Report]:
    """Validate a submission directory and return its files as text."""
    report = pack.validate(submission_dir)
    if not report.ok:
        raise ValueError(f"{submission_dir}: " + "; ".join(report.errors))
    root = Path(submission_dir)
    files: dict[str, str] = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() not in TEXT_SUFFIXES:
            if path.stat().st_size > MAX_EMBEDDED_BINARY_BYTES:
                raise ValueError(
                    f"{path}: too large to embed in a kernel; attach real LoRA weights as a "
                    "Kaggle dataset (not implemented yet)"
                )
            files[rel] = {"b64": base64.b64encode(path.read_bytes()).decode("ascii")}
            continue
        if path.stat().st_size > MAX_EMBEDDED_TEXT_BYTES:
            # Too big for a kernel script (packed libraries): the kernel takes it from the
            # attached dataset ATTACHED_DATASET, which must hold a file of the same name.
            files[rel] = {"attached": path.name}
            continue
        files[rel] = path.read_text(encoding="utf-8")
    return files, report


def compile_config(submission_dirs: list[str | Path]) -> dict[str, Any]:
    """Config for compile mode: build each bundle with the official compiler, on CPU, no model."""
    config = agent_config(submission_dirs, None)
    config["mode"] = "compile"
    return config


def controls_config(task_ids: list[str] | None, concurrency: int) -> dict[str, Any]:
    return {"mode": "controls", "task_ids": task_ids, "concurrency": concurrency}


def agent_config(
    submission_dirs: list[str | Path],
    task_ids: list[str] | None,
    repeats: int = 1,
    max_wall_minutes: float | None = None,
    concurrency: int = 1,
    eval_overrides: dict[str, float] | None = None,
    adapter_kernels: dict[str, str] | None = None,
    task_dataset: str | None = None,
) -> dict[str, Any]:
    """Config for agent mode.

    ``task_dataset`` (``owner/slug``) takes the tasks from another dataset in the
    competition's layout instead of the competition data, e.g. ``jayp2005/berth-swe-tasks``.

    ``concurrency`` above 1 runs several tasks against the model server at once. That is for
    collecting rollouts cheaply; run times then say nothing about the scorer, so pair it with
    ``eval_overrides`` that lift the time cap (``{"max_time_minutes": 30}``).

    ``adapter_kernels`` maps an adapter name to ``"<training kernel slug>"`` or
    ``"<slug>:<run name>"``, or to ``"dataset/<dataset slug>:<folder>"`` for an adapter trained
    elsewhere (Colab) and uploaded to a private dataset. The source is attached and its adapter replaces
    the files under ``adapters/<name>/`` of every bundle that has that folder, so large
    weights never pass through this repository.
    """
    bundles: dict[str, dict[str, Any]] = {}
    models: set[str] = set()
    for sub in submission_dirs:
        name = Path(sub).resolve().name
        if name in bundles:
            raise ValueError(f"duplicate bundle name {name!r}")
        bundles[name], report = load_bundle(sub)
        models.add(report.model or "")
    if len(models) != 1:
        raise ValueError(f"bundles in one kernel must share a base model, found {sorted(models)}")
    return {
        "mode": "agent",
        "task_ids": task_ids,
        "bundles": bundles,
        "model": models.pop(),
        "repeats": repeats,
        "max_wall_minutes": max_wall_minutes,
        "concurrency": concurrency,
        "eval_overrides": eval_overrides or {},
        "adapter_kernels": adapter_kernels or {},
        "task_dataset": task_dataset,
    }


def train_config(
    runs: list[dict[str, Any]] | None,
    data_files: list[str],
    model: str = TRAIN_MODEL,
    extra_datasets: list[str] | None = None,
) -> dict[str, Any]:
    """Config for the training kernel. ``runs`` of None gives the free preflight check."""
    files = {
        name: (TRAINING_DIR / name).read_text(encoding="utf-8")
        for name in ("data.py", "train_lora.py")
    }
    return {
        "mode": "train" if runs else "preflight",
        "model": model,
        "data_files": data_files,
        "files": files,
        "runs": runs or [],
        "extra_datasets": list(extra_datasets or []),
    }


def build(
    slug: str,
    config: dict[str, Any],
    accelerator: str,
    owner: str | None = None,
    out_root: str | Path = "dist/kernels",
) -> Path:
    """Write ``<out_root>/<slug>/`` with the kernel script and its metadata."""
    owner = owner or os.environ.get("KAGGLE_USERNAME")
    if not owner:
        raise ValueError("Kaggle owner unknown: pass --owner or set KAGGLE_USERNAME")
    shape, gpu = ACCELERATORS[accelerator]
    if config["mode"] == "agent" and accelerator == "cpu":
        raise ValueError("agent mode serves the model and needs a GPU accelerator")

    training = config["mode"] in ("train", "preflight")
    if config["mode"] == "train" and accelerator == "cpu":
        raise ValueError("train mode needs a GPU accelerator")
    source = TRAIN_TEMPLATE if training else TEMPLATE
    template = source.read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        raise ValueError(f"{source} must contain the config placeholder exactly once")
    encoded = base64.b64encode(json.dumps(config).encode()).decode()
    out = Path(out_root) / slug
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    (out / source.name).write_text(
        template.replace(PLACEHOLDER, f'CONFIG_B64 = "{encoded}"'), encoding="utf-8"
    )
    metadata: dict[str, Any] = {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": source.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,  # competition rule: no code sharing outside the team
        "enable_gpu": gpu,
        "enable_internet": False,  # required for L4 sessions
        "competition_sources": [COMPETITION],
        "dataset_sources": DATASETS,
        "kernel_sources": [],
        "model_sources": [],
    }
    if gpu:
        metadata["machine_shape"] = shape
    if gpu or training:  # the preflight must see the same libraries as the GPU run
        metadata["docker_image"] = DOCKER_IMAGE
    if config["mode"] == "agent":
        metadata["model_sources"] = [MODEL_SOURCE.format(model=config["model"])]
        refs = sorted({ref.split(":")[0] for ref in config.get("adapter_kernels", {}).values()})
        metadata["kernel_sources"] = [f"{owner}/{r}" for r in refs if not r.startswith("dataset/")]
        metadata["dataset_sources"] = [
            *metadata["dataset_sources"],
            *(f"{owner}/{r.removeprefix('dataset/')}" for r in refs if r.startswith("dataset/")),
        ]
    if any(isinstance(text, dict) and "attached" in text
           for files in (config.get("bundles") or {}).values() for text in files.values()):  # fmt: skip
        metadata["dataset_sources"] = [*metadata["dataset_sources"], ATTACHED_DATASET.format(owner=owner)]
    if config.get("task_dataset"):
        metadata["dataset_sources"] = [*metadata["dataset_sources"], config["task_dataset"]]
    if training:
        metadata["dataset_sources"] = [DATASETS[0], KIT_DATASET, *config.get("extra_datasets", [])]
        metadata["model_sources"] = [TRAIN_MODEL_SOURCE.format(model=config["model"])]
    (out / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return out


def _kaggle() -> str:
    beside = Path(sys.executable).parent / "kaggle"
    exe = str(beside) if beside.exists() else shutil.which("kaggle")
    if not exe:
        raise RuntimeError('Kaggle CLI not found; install with: pip install -e ".[dev]"')
    return exe


def push(kernel_dir: str | Path) -> str:
    done = subprocess.run(
        [_kaggle(), "kernels", "push", "-p", str(kernel_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (done.stdout + done.stderr).strip()
    if done.returncode != 0 or "successfully pushed" not in output:
        raise RuntimeError(f"kaggle kernels push failed: {output}")
    return output


def status(slug: str, owner: str | None = None) -> str:
    owner = owner or os.environ.get("KAGGLE_USERNAME", "")
    done = subprocess.run(
        [_kaggle(), "kernels", "status", f"{owner}/{slug}"],
        capture_output=True,
        text=True,
        check=False,
    )
    return (done.stdout + done.stderr).strip()


def fetch(slug: str, owner: str | None = None, out_root: str | Path = "results") -> Path:
    """Download a finished kernel's outputs and log into ``<out_root>/<slug>/``."""
    owner = owner or os.environ.get("KAGGLE_USERNAME", "")
    out = Path(out_root) / slug
    out.mkdir(parents=True, exist_ok=True)
    done = subprocess.run(
        [_kaggle(), "kernels", "output", f"{owner}/{slug}", "-p", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(f"kaggle kernels output failed: {(done.stdout + done.stderr).strip()}")
    archive = out / "eval.zip"
    if archive.is_file():
        shutil.unpack_archive(archive, out / "eval")
        archive.unlink()
    return out
