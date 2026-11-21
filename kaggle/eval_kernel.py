"""Kaggle evaluation kernel for the Gemma 4 Developer Agent competition.

Built and pushed by `gda kernel` (src/gda/kernel.py), which replaces CONFIG_B64 below.
Modes:
  controls  no model. Grades the gold patch and the empty patch of every task, to prove the
            sandbox can tell a correct fix from no fix. Runs on CPU.
  agent     starts vLLM like the scorer does and runs one or more submission bundles on the
            same tasks, sequentially, grading each patch.

The per-task sandbox follows docker/Dockerfile.sandbox (Python 3.13, pytest 8.4.2, competition
wheels). Its construction is ported from "Gemma 4 Agent: Run Your Agent Locally" by Zbigniew
Kirchner (Apache-2.0, https://www.kaggle.com/code/zbigniewkirchner/gemma-4-agent-run-your-agent-locally),
changed to select the task through a ContextVar so that controls can run concurrently.
"""

CONFIG_B64 = "__GDA_CONFIG__"

import asyncio
import base64
import contextvars
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONFIG = json.loads(base64.b64decode(CONFIG_B64))
MODE = CONFIG["mode"]
OUT = Path("/kaggle/working")
SCRATCH = Path("/tmp/gda")
SCRATCH.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def log(msg: str) -> None:
    print(f"[gda {time.time() - T0:6.0f}s] {msg}", flush=True)


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


for key, value in {
    "TRANSFORMERS_NO_TF": "1",
    "TRANSFORMERS_NO_FLAX": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
    "NCCL_DEBUG": "WARN",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_TELEMETRY": "False",
    "LITELLM_LOG": "WARNING",
    "OPENAI_API_KEY": "EMPTY",
    "LOCAL_API_KEY": "EMPTY",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "OTEL_SDK_DISABLED": "true",
    "OTEL_PYTHON_DISABLED": "true",
}.items():
    os.environ.setdefault(key, value)


# --------------------------------------------------------------------------- inputs

def find_parent(pattern: str, what: str) -> Path:
    hits = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not hits:
        raise SystemExit(f"GDA_FATAL missing input: {what} ({pattern}); is it attached to the kernel?")
    return Path(sorted(hits)[0]).parent


def find_task_roots() -> tuple[Path, Path]:
    """(competition data, task data). They differ when CONFIG["task_dataset"] names another
    dataset in the competition's layout (tasks.jsonl, snapshots/, graphs/, embeddings/,
    wheels/), such as jayp2005/berth-swe-tasks; docker shims always come from the competition."""
    roots = sorted(Path(h).parent for h in glob.glob("/kaggle/input/**/tasks.jsonl", recursive=True))
    if not roots:
        raise SystemExit("GDA_FATAL missing input: competition data (tasks.jsonl)")
    comp = next((r for r in roots if (r / "docker").is_dir()), roots[0])
    wanted = (CONFIG.get("task_dataset") or "").split("/")[-1]
    if not wanted:
        return comp, comp
    other = [r for r in roots if wanted in str(r)]
    if not other:
        raise SystemExit(f"GDA_FATAL task dataset {wanted} is not attached (found {roots})")
    return comp, other[0]


COMP, TASK_DATA = find_task_roots()
WHEELHOUSE = find_parent("adk_submission-*.whl", "harness wheelhouse")
EXTRA = find_parent("inline_snapshot-*.whl", "local-eval wheels dataset")
PYDS = find_parent("cpython-3.13-linux.tgz.bin", "local-eval pythons dataset")
log(f"inputs: comp={COMP} tasks={TASK_DATA} wheelhouse={WHEELHOUSE} extra={EXTRA} pythons={PYDS}")
log(f"python {sys.version.split()[0]} cpus={os.cpu_count()} mode={MODE}")

# --------------------------------------------------------------------------- harness install

for pth in glob.glob("/usr/local/lib/python*/*-packages/*cutlass*.pth"):
    os.unlink(pth)
wheel_dir = Path("/tmp/wheelhouse")
wheel_dir.mkdir(exist_ok=True)
for wheel in WHEELHOUSE.glob("*.whl"):
    if "cutlass" in wheel.name.lower():
        continue
    # Kaggle dataset uploads strip the '+' of local version tags.
    name = wheel.name.replace("cu128", "+cu128") if ("cu128" in wheel.name and "+" not in wheel.name) else wheel.name
    if not (wheel_dir / name).exists():
        os.symlink(wheel, wheel_dir / name)
# The model-free modes do not need the 1 GB of serving wheels.
SERVING_ONLY = ("vllm-", "flashinfer", "xgrammar", "bitsandbytes", "apache_tvm", "nvidia_", "quack_kernels")
HOST_CP = f"cp{sys.version_info.major}{sys.version_info.minor}"


def host_can_install(name: str) -> bool:
    py, abi = name[:-4].split("-")[-3:-1]
    return abi in ("none", "abi3") or HOST_CP in py.split(".")


to_install = [
    str(w)
    for w in sorted(wheel_dir.glob("*.whl"))
    if MODE == "agent" or (not w.name.lower().startswith(SERVING_ONLY) and host_can_install(w.name))
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *to_install], check=True)
INSTALL_SECONDS = round(time.time() - T0, 1)
log(f"harness installed ({len(to_install)} wheels)")

# vLLM 0.19.1's Gemma 4 tool-call parser loops forever, growing its memory, on an array
# argument with an unquoted element that contains a bracket, e.g. args:[locate, Dict[str, Any]]
# or args:[<|"|>run<|"|>, print(a[0])]: the element stops at the inner "]", and the loop never
# moves past it. That blocks the API server for every request at once; it is what stopped
# the server in pilot 3 and in gda-locate-compare (2026-11-21). The official scorer runs the
# same wheel, so there such a call stalls the run. For our own rollouts the parser is patched
# to step over the stray character, and each occurrence is written to the server log
# (GDA_PARSER_STRAY) so that it can be counted and penalised.
PARSER_PATCH = {
    "old": """            while i < n and arr_str[i] not in (",", "]"):
                i += 1
            if partial and i >= n:
                break
            items.append(_parse_gemma4_value(arr_str[val_start:i]))""",
    "new": """            while i < n and arr_str[i] not in (",", "]"):
                i += 1
            if i == val_start:  # GDA patch: a stray "]" here made this loop endless
                import sys as _sys
                print("GDA_PARSER_STRAY " + repr(arr_str[:200]), file=_sys.stderr, flush=True)
                i += 1
                continue
            if partial and i >= n:
                break
            items.append(_parse_gemma4_value(arr_str[val_start:i]))""",
}


def patch_vllm_tool_parser() -> str:
    import importlib.util

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return "vllm not installed"
    path = Path(list(spec.submodule_search_locations)[0]) / "tool_parsers" / "gemma4_tool_parser.py"
    if not path.is_file():
        return f"not found: {path}"
    text = path.read_text()
    if "GDA patch" in text:
        return "already patched"
    if text.count(PARSER_PATCH["old"]) != 1:
        return "pattern not found (vLLM changed?): NOT patched"
    path.write_text(text.replace(PARSER_PATCH["old"], PARSER_PATCH["new"]))
    return f"patched {path}"


if MODE == "agent" and CONFIG.get("patch_tool_parser", True):
    PARSER_STATE = patch_vllm_tool_parser()
    log(f"gemma4 tool parser: {PARSER_STATE}")
    if not PARSER_STATE.startswith(("patched", "already patched")):
        raise SystemExit("tool parser not patched: the server would stall on the first bracketed array argument")

import importlib

importlib.invalidate_caches()
import logging

import yaml
from adk_eval_core.tracing import SessionTrace
from adk_submission import ModelRegistry, discover_adapters, validate_directory
from packaging.requirements import Requirement
from packaging.version import Version
from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS, EvalConfig, build_submission_limits
from swegemma.context import SwegemmaContext
from swegemma.deduplication import resolve_task_snapshot_paths
from swegemma.evaluate import Evaluator
from swegemma.models import load_tasks
from swegemma.results import append_task_result
from swegemma.sandbox.subprocess import SubprocessManager

import swegemma
import swegemma.harness.agent_runner as agent_runner
import swegemma.harness.verification as verification

logging.getLogger().setLevel(logging.ERROR)
log(f"swegemma {getattr(swegemma, '__version__', '?')}")

# --------------------------------------------------------------------------- sandbox


def wheel_fits(wheel: Path, tag: str) -> bool:
    """Can this wheel be installed on CPython <tag> (e.g. cp313) on Linux?"""
    py, abi, plat = wheel.name[:-4].split("-")[-3:]
    if plat != "any" and "linux" not in plat:
        return False
    if abi == "abi3":
        return int(py.split(".")[0][2:]) <= int(tag[2:])
    return any(t.startswith("py3") for t in py.split(".")) or tag in py.split(".")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


WHEELS: dict[str, list] = {}
for wheel in [*(TASK_DATA / "wheels").glob("*.whl"), *(COMP / "wheels").glob("*.whl"),
              *EXTRA.glob("*.whl"), *PYDS.glob("*.whl")]:
    pkg, ver = wheel.name.split("-")[:2]
    WHEELS.setdefault(norm(pkg), []).append((Version(ver), wheel))

OWN = {"fastapi/fastapi": "fastapi", "Textualize/rich": "rich", "psf/requests": "requests", "encode/httpx": "httpx"}
ONLY_FOR = {
    "pytest_httpbin": {"psf/requests"},
    "httpbin": {"psf/requests"},
    "flasgger": {"psf/requests"},
    "brotlicffi": {"psf/requests", "encode/httpx"},
    "brotli": {"encode/httpx"},
    "zstandard": {"encode/httpx"},
}
# Per-task fixes that only make old public tasks gradable; the agent never sees them.
CALIBRATION = {
    "rich_3064": {"pygments": "2.15.1"},
    "rich_3130": {"pygments": "2.15.1"},
    "rich_3296": {"pygments": "2.16.1"},
    "rich_3469": {"pygments": "2.18.0"},
    "rich_3782": {"pygments": "2.19.2"},
    "rich_4070": {"pygments": "2.19.2"},
    "rich_4079": {"pygments": "2.20.0"},
    "requests_6589": {"werkzeug": "2.3.8", "flask": "2.3.3"},
    "requests_6592": {"werkzeug": "2.3.8", "flask": "2.3.3"},
    "requests_6629": {"werkzeug": "2.3.8", "flask": "2.3.3"},
}
TASK_PYTHON = {"requests_6757": "cp312", "rich_3472": "cp312"}
ASYNC_TESTS = {"fastapi_15745", "fastapi_15763", "fastapi_15785"}
NO_CERT_TIME = {"requests_6757"}

SHIMS = SCRATCH / "shims"
(SHIMS / "swe_async_shim-0.1.dist-info").mkdir(parents=True, exist_ok=True)
(SHIMS / "swe_async_shim-0.1.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: swe-async-shim\nVersion: 0.1\n")
(SHIMS / "swe_async_shim-0.1.dist-info" / "entry_points.txt").write_text("[pytest11]\nswe_async_shim = swe_async_shim\n")
(SHIMS / "swe_async_shim.py").write_text(
    """import asyncio, inspect
import pytest


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        asyncio.run(pyfuncitem.obj(**{a: pyfuncitem.funcargs[a] for a in pyfuncitem._fixtureinfo.argnames}))
        return True
"""
)
(SHIMS / "swe_no_cert_time.py").write_text(
    """import ssl
_new = ssl.SSLContext.__new__


def _new_no_time(cls, *args, **kwargs):
    ctx = _new(cls, *args, **kwargs)
    ctx.verify_flags |= 0x200000
    return ctx


ssl.SSLContext.__new__ = staticmethod(_new_no_time)
"""
)

HOST_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"
PYTHONS = {HOST_TAG: Path(sys.executable)}
IMAGE_FOLDERS: dict = {}
BUILD_LOCK = threading.Lock()
CURRENT_TASK: contextvars.ContextVar = contextvars.ContextVar("gda_task", default=None)
SANDBOX_ERRORS: list[dict] = []


def python_exe(tag: str) -> Path:
    """CPython of version <tag>; non-host versions come from the pythons dataset."""
    with BUILD_LOCK:
        if tag not in PYTHONS:
            ver = f"{tag[2]}.{tag[3:]}"
            dest = SCRATCH / f"py{tag}"
            exe = dest / "python" / "bin" / f"python{ver}"
            if not exe.exists():
                with tarfile.open(PYDS / f"cpython-{ver}-linux.tgz.bin", "r:gz") as tar:
                    tar.extractall(dest)
            PYTHONS[tag] = exe
        return PYTHONS[tag]


def image_folder(repo: str, tag: str):
    """One shared folder per (repo, python) holding what the sandbox image has."""
    exe = python_exe(tag)
    with BUILD_LOCK:
        if (repo, tag) in IMAGE_FOLDERS:
            return IMAGE_FOLDERS[(repo, tag)]
        chosen = {}
        for name, options in WHEELS.items():
            options = [(v, w) for v, w in options if wheel_fits(w, tag)]
            if not options or name == OWN.get(repo) or (name in ONLY_FOR and repo not in ONLY_FOR[name]):
                continue
            from_competition = [(v, w) for v, w in options if w.parent == TASK_DATA / "wheels"]
            if name in ("pytest", "pytest_timeout"):
                chosen[name] = next(w for v, w in options if str(v) in ("8.4.2", "2.1.0"))
            elif from_competition:
                chosen[name] = max(from_competition)[1]
            elif name != "pygments":
                chosen[name] = max(options)[1]
        folder = SCRATCH / f"image_{OWN.get(repo, norm(repo.replace('/', '_')))}_{tag}"
        shutil.rmtree(folder, ignore_errors=True)
        subprocess.run(
            [str(exe), "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--ignore-requires-python",
             "--target", str(folder), *map(str, chosen.values())],
            check=False,
        )
        for shim in ("imp.py", "telnetlib.py"):
            shutil.copy(COMP / "docker" / shim, folder / shim)
        IMAGE_FOLDERS[(repo, tag)] = (folder, chosen)
        return IMAGE_FOLDERS[(repo, tag)]


def poetry_to_pep440(spec) -> str:
    spec = spec if isinstance(spec, str) else spec.get("version", "")
    match = re.fullmatch(r"\^(\d+)(\.\d+)?(\.\d+)?", spec.strip())
    return f">={spec.strip()[1:]},<{int(match.group(1)) + 1}" if match else ("" if spec.strip() == "*" else spec)


def snapshot_versions(workspace: str, repo: str, tag: str, chosen: dict) -> dict:
    """Newest wheel the snapshot's pyproject.toml allows, plus what that wheel requires."""
    try:
        data = tomllib.loads(Path(workspace, "pyproject.toml").read_text())
    except Exception:
        data = {}
    queue = list(data.get("project", {}).get("dependencies", []))
    queue += [n + poetry_to_pep440(s) for n, s in data.get("tool", {}).get("poetry", {}).get("dependencies", {}).items() if n != "python"]
    picks, seen = {}, set()
    while queue:
        try:
            req = Requirement(queue.pop(0))
        except Exception:
            continue
        key = norm(req.name)
        if key in seen or key == OWN.get(repo) or (req.marker and not req.marker.evaluate({"extra": ""})):
            continue
        seen.add(key)
        options = [
            (v, w)
            for v, w in WHEELS.get(key, [])
            if wheel_fits(w, tag) and req.specifier.contains(v, prereleases=True) and not (key in ONLY_FOR and repo not in ONLY_FOR[key])
        ]
        if options:
            best = max(options)[1]
            if best != chosen.get(key):
                picks[key] = best
            with zipfile.ZipFile(best) as zf:
                meta = next(n for n in zf.namelist() if n.endswith(".dist-info/METADATA"))
                queue += [line.split(":", 1)[1].strip() for line in zf.read(meta).decode().splitlines() if line.startswith("Requires-Dist:")]
    return picks


def setup_sandbox(docker, sandbox_id, repo="", **kwargs) -> None:
    """Replaces install_test_dependencies, which is a no-op for the subprocess sandbox."""
    task = CURRENT_TASK.get()
    try:
        tag = TASK_PYTHON.get(task, "cp313")
        site = Path(docker.exec(sandbox_id, 'python -c "import site; print(site.getsitepackages()[0])"').stdout.strip())
        venv = site.parents[2]
        if tag != HOST_TAG:  # rebuild the sandbox venv on the Python the task needs
            subprocess.run([str(python_exe(tag)), "-m", "venv", "--clear", "--without-pip", str(venv)], check=True)
            site = next(venv.glob("lib/python3*/site-packages"))
        # Without this a bare `pytest` typed by the agent would resolve to the host interpreter.
        wrapper = venv / "bin" / "pytest"
        wrapper.write_text(f'#!/bin/sh\nexec "{venv}/bin/python" -m pytest "$@"\n')
        wrapper.chmod(0o755)
        workspace = docker.exec(sandbox_id, "pwd").stdout.strip()
        folder, chosen = image_folder(repo, tag)
        (site / "00_src.pth").write_text(f"{workspace}/src\n")
        (site / "01_image.pth").write_text(f"{folder}\n")
        (site / "zz_workspace_paths.pth").write_text(
            "\n".join(str(p) for p in Path(workspace).iterdir() if p.is_dir() and not p.name.startswith(".")) + "\n"
        )
        if task in ASYNC_TESTS:
            (site / "02_async.pth").write_text(f"{SHIMS}\n")
        if task in NO_CERT_TIME:
            (site / "03_no_cert_time.pth").write_text(f"import sys; sys.path.insert(0, {str(SHIMS)!r}); import swe_no_cert_time\n")
        picks = snapshot_versions(workspace, repo, tag, chosen)
        for name, ver in CALIBRATION.get(task, {}).items():
            picks[name] = next(w for v, w in WHEELS[name] if str(v) == ver and wheel_fits(w, tag))
        if picks:
            subprocess.run(
                [str(python_exe(tag)), "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--upgrade",
                 "--ignore-requires-python", "--target", str(site), *map(str, picks.values())],
                check=False,
            )
    except Exception as exc:  # recorded, so a broken sandbox is visible in the results
        SANDBOX_ERRORS.append({"task": task, "repo": repo, "error": f"{type(exc).__name__}: {exc}"})
        log(f"SANDBOX SETUP FAILED for {task}: {exc}")


verification.install_test_dependencies = setup_sandbox  # grading sandbox
agent_runner.install_test_dependencies = setup_sandbox  # agent sandbox

# --------------------------------------------------------------------------- shared helpers

TASKS = {t.instance_id: t for t in load_tasks(TASK_DATA / "tasks.jsonl")}
TASK_IDS = CONFIG.get("task_ids") or sorted(TASKS)
unknown = [t for t in TASK_IDS if t not in TASKS]
if unknown:
    raise SystemExit(f"GDA_FATAL unknown task ids: {unknown}")
LIMITS, GEN_CONSTRAINTS = build_submission_limits()
POOL = ThreadPoolExecutor(max_workers=1)  # script kernels run inside a live event loop


def run_async(coro):
    return POOL.submit(asyncio.run, coro).result()


def make_config(results_dir: Path, submission_dir: Path, models, evaluation: dict) -> EvalConfig:
    from google.adk.agents.context_cache_config import ContextCacheConfig
    from google.adk.apps._configs import EventsCompactionConfig

    turns = evaluation.get("max_turns", evaluation.get("max_llm_calls"))
    return EvalConfig(
        tasks_path=TASK_DATA / "tasks.jsonl",
        snapshots_dir=TASK_DATA / "snapshots",
        results_dir=results_dir,
        submission_dir=submission_dir,
        models=models,
        sandbox="subprocess",
        # Same defaults as scripts/inference.py on the scorer.
        timeout_seconds=int(evaluation.get("timeout_seconds", 300)),
        verification_timeout_seconds=300,
        max_time_minutes=float(evaluation.get("max_time_minutes", 60.0)),
        max_tool_calls=int(evaluation.get("max_tool_calls", 100)),
        max_turns=int(turns) if turns is not None else None,
        limits=LIMITS,
        generation_constraints=GEN_CONSTRAINTS,
        adapter_manifest=discover_adapters(str(submission_dir), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS),
        context_cache_config=ContextCacheConfig(min_tokens=2048, ttl_seconds=1800, cache_intervals=10),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5
        ),
        graph_dir=str(TASK_DATA / "graphs"),
        embeddings_dir=str(TASK_DATA / "embeddings"),
        wheels_dir=TASK_DATA / "wheels",
        display_mode="quiet",
    )


def make_evaluator(config: EvalConfig) -> Evaluator:
    evaluator = Evaluator(config)
    # system_site_packages=False keeps Kaggle's own packages out of the task sandbox.
    evaluator.sandbox = evaluator.docker = SubprocessManager(
        timeout_seconds=config.harness.command_timeout_seconds or 300, system_site_packages=False
    )
    return evaluator


class WallLimit(Exception):
    """Raised between tasks when the kernel's own wall-clock allowance is used up."""


LAST_REPLY = {"at": None, "stalled": False}  # time of the last model reply; see record_llm_call
VLLM_LOG = {"path": None}
STALL_MINUTES = 8.0


def out_of_time() -> bool:
    """Stop starting tasks at the wall limit, or when the model server has gone quiet.

    A run on 2026-11-15 kept going for 30 minutes after the server stopped answering; every
    episode then waits for its own time cap and the quota is spent on nothing.
    """
    if (LAST_REPLY["at"] and (time.time() - LAST_REPLY["at"]) / 60.0 > STALL_MINUTES
            and SERVER["restarts"] >= MAX_RESTARTS):
        if not LAST_REPLY["stalled"]:
            LAST_REPLY["stalled"] = True
            log(f"GDA_STALL no model reply for {STALL_MINUTES} min; skipping the remaining tasks")
        return True
    limit = CONFIG.get("max_wall_minutes")
    return bool(limit) and (time.time() - T0) / 60.0 > float(limit)


def save_vllm_log_tail(suffix: str = "") -> None:
    """Keep the end of the server log and its error lines with the outputs."""
    try:
        lines = Path(VLLM_LOG["path"]).read_text(errors="replace").splitlines()
        bad = [ln for ln in lines if re.search(r"error|exception|traceback|killed|out of memory|abort|GDA_PARSER_STRAY", ln, re.I)]
        strays = sum("GDA_PARSER_STRAY" in ln for ln in lines)
        if strays:
            log(f"GDA_PARSER_STRAY seen {strays} times in the server log{suffix}")
        (OUT / f"vllm_tail{suffix}.log").write_text("\n".join(["# error lines", *bad[-200:], "# tail", *lines[-300:]]) + "\n")
    except Exception as exc:  # noqa: BLE001
        log(f"could not save the vLLM log: {exc}")


# --------------------------------------------------------------------------- server guard
# The model server stopped answering twice in its first minutes (2026-11-15 at 8 concurrent
# episodes, 2026-11-21 at 16): its log simply ends, with no error. The guard records host
# memory and the server's state every 30 s (monitor.jsonl); when the server process has
# exited, or no reply came for STALL_MINUTES, it saves what it can (server_failure_N.json,
# vllm_tail_N.log), restarts the server and lets the episodes go on. New episodes wait while
# it restarts; episodes that overlapped a failure are listed in run_meta.json
# ("server_failures") so that scoring can leave them out.

SERVER = {"obj": None, "restarts": 0, "failures": []}
SERVER_OK = threading.Event()
SERVER_OK.set()
GUARD_STOP = threading.Event()
MAX_RESTARTS = 6
HEALTH_FAIL_SECONDS = 120  # health check failing this long = hung server


def _meminfo() -> dict:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        info[key] = int(value.split()[0]) / 2**20
    return {"total": round(info["MemTotal"], 1), "available": round(info["MemAvailable"], 1),
            "swap_free": round(info.get("SwapFree", 0.0), 1)}  # fmt: skip


def _top_rss(count: int = 8) -> list:
    rows = []
    for folder in Path("/proc").iterdir():
        if not folder.name.isdigit():
            continue
        try:
            rss = next(ln for ln in (folder / "status").read_text().splitlines() if ln.startswith("VmRSS"))
            cmd = (folder / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:100]
            rows.append([round(int(rss.split()[1]) / 2**20, 1), int(folder.name), cmd])
        except Exception:  # noqa: BLE001  (processes come and go)
            continue
    return sorted(rows, reverse=True)[:count]


def server_snapshot() -> dict:
    srv = SERVER["obj"]
    proc = getattr(srv, "process", None)
    exit_code = None if proc is None else proc.poll()
    return {
        "t": round(time.time() - T0), "mem_gib": _meminfo(), "load1": round(os.getloadavg()[0], 1),
        "server_alive": proc is not None and exit_code is None, "server_exit": exit_code,
        "since_reply_s": round(time.time() - LAST_REPLY["at"]) if LAST_REPLY["at"] else None,
        "healthy": bool(srv.is_healthy()) if srv is not None else None,
    }


def _kill_leftover_servers() -> None:
    """vLLM's engine and worker processes can outlive their parent and keep the GPUs."""
    for folder in Path("/proc").iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            cmd = (folder / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except Exception:  # noqa: BLE001
            continue
        if "vllm" in cmd.lower() and "eval_kernel" not in cmd:
            try:
                os.kill(int(folder.name), 9)
            except Exception:  # noqa: BLE001
                pass


def restart_server(reason: str) -> None:
    srv = SERVER["obj"]
    SERVER_OK.clear()
    number = SERVER["restarts"] = SERVER["restarts"] + 1
    snap = {**server_snapshot(), "reason": reason, "top_rss_gib": _top_rss()}
    last_reply = LAST_REPLY["at"]
    try:
        snap["dmesg"] = subprocess.run(["dmesg", "-T"], capture_output=True, text=True, timeout=10, check=False).stdout.splitlines()[-40:]
    except Exception as exc:  # noqa: BLE001
        snap["dmesg"] = f"unavailable: {exc}"
    log(f"GDA_RESTART {number}/{MAX_RESTARTS}: {reason}; " + json.dumps(
        {k: snap[k] for k in ("mem_gib", "server_alive", "server_exit", "since_reply_s", "healthy")}))
    write_json(OUT / f"server_failure_{number}.json", snap)
    save_vllm_log_tail(f"_{number}")
    LAST_REPLY["at"] = None
    try:
        srv.stop(timeout=30)
    except Exception as exc:  # noqa: BLE001
        log(f"server.stop failed: {exc}")
    _kill_leftover_servers()
    time.sleep(10)
    begin = time.time()
    try:
        srv.start()
        VLLM_LOG["path"] = srv.log_path
        log(f"vLLM restarted in {round(time.time() - begin)}s")
    except Exception as exc:  # noqa: BLE001
        log(f"GDA_RESTART_FAILED {exc}")
        SERVER["restarts"] = MAX_RESTARTS
    SERVER["failures"].append({"last_reply_at": last_reply or begin, "restarted_at": time.time(), "reason": reason})
    LAST_REPLY["at"] = time.time()
    LAST_REPLY["stalled"] = False
    SERVER_OK.set()


def guard_server() -> None:
    while not GUARD_STOP.wait(30):
        try:
            snap = server_snapshot()
            append_jsonl(OUT / "monitor.jsonl", snap)
            if SERVER["restarts"] >= MAX_RESTARTS or not SERVER_OK.is_set():
                continue
            if snap["healthy"]:
                SERVER["unhealthy_since"] = None
            elif SERVER.get("unhealthy_since") is None:
                SERVER["unhealthy_since"] = time.time()
            if not snap["server_alive"]:
                restart_server(f"server process exited with code {snap['server_exit']}")
            elif SERVER.get("unhealthy_since") and time.time() - SERVER["unhealthy_since"] > HEALTH_FAIL_SECONDS:
                SERVER["unhealthy_since"] = None
                restart_server(f"health check failing for over {HEALTH_FAIL_SECONDS} s")
            elif snap["since_reply_s"] and snap["since_reply_s"] > STALL_MINUTES * 60:
                restart_server(f"no model reply for {snap['since_reply_s']} s (health check {'passes' if snap['healthy'] else 'fails'})")
        except Exception as exc:  # noqa: BLE001
            log(f"guard_server: {exc}")


# --------------------------------------------------------------------------- controls mode


def run_controls() -> None:
    dummy = SCRATCH / "no_submission"
    dummy.mkdir(exist_ok=True)
    config = make_config(OUT / "controls", dummy, ModelRegistry(), {})
    evaluator = make_evaluator(config)
    out_path = OUT / "controls.jsonl"
    lock = threading.Lock()
    kinds = CONFIG.get("control_kinds") or ["gold", "empty"]

    async def one(task_id: str, kind: str) -> None:
        CURRENT_TASK.set(task_id)
        task = TASKS[task_id]
        start = time.time()
        row = {"instance_id": task_id, "repo": task.repo, "kind": kind}
        try:
            snapshot, base_snapshot, patch_path = resolve_task_snapshot_paths(config.snapshots_dir, task_id, task.repo)
            res = await verification.verify_task(
                evaluator.docker, config, task, snapshot,
                base_snapshot_path=base_snapshot, patch_path=patch_path,
                agent_patch=task.patch if kind == "gold" else "", agent_error=None,
                trace=SessionTrace(), start_time=time.perf_counter(),
            )
            row.update(resolved=bool(res.resolved), exit_code=res.test_exit_code, error=res.error,
                       test_output_tail=(res.test_output or "")[-1500:])
        except Exception as exc:
            row.update(resolved=False, exit_code=None, error=f"{type(exc).__name__}: {exc}",
                       test_output_tail=traceback.format_exc()[-1500:])
        row["seconds"] = round(time.time() - start, 1)
        with lock:
            append_jsonl(out_path, row)
        log(f"control {kind:5s} {task_id}: resolved={row['resolved']} exit={row['exit_code']} {row['seconds']}s")

    async def main() -> None:
        sem = asyncio.Semaphore(int(CONFIG.get("concurrency", 4)))

        async def guarded(task_id: str, kind: str) -> None:
            async with sem:
                if not out_of_time():
                    await one(task_id, kind)

        await asyncio.gather(*(guarded(t, k) for t in TASK_IDS for k in kinds))

    run_async(main())
    rows = [json.loads(line) for line in out_path.read_text().splitlines()]
    gold_ok = sorted(r["instance_id"] for r in rows if r["kind"] == "gold" and r["resolved"])
    empty_ok = sorted(r["instance_id"] for r in rows if r["kind"] == "empty" and r["resolved"])
    summary = {
        "tasks": len(TASK_IDS),
        "gold_resolved": len(gold_ok),
        "gold_failed": sorted(r["instance_id"] for r in rows if r["kind"] == "gold" and not r["resolved"]),
        "empty_resolved": empty_ok,  # should be empty: a task that passes with no patch measures nothing
        "gradable": sorted(set(gold_ok) - set(empty_ok)),
        "sandbox_errors": SANDBOX_ERRORS,
    }
    write_json(OUT / "controls_summary.json", summary)
    log(f"CONTROLS gold={len(gold_ok)}/{len(TASK_IDS)} empty_pass={len(empty_ok)} gradable={len(summary['gradable'])}")


# --------------------------------------------------------------------------- agent mode


def write_bundles() -> dict[str, Path]:
    """Materialise the embedded bundles and run the scorer's structural validator on each."""
    bundles: dict[str, Path] = {}
    for name, files in CONFIG["bundles"].items():
        folder = SCRATCH / "agents" / name
        shutil.rmtree(folder, ignore_errors=True)
        for rel, text in files.items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            if isinstance(text, dict) and "attached" in text:  # large file from a dataset
                hits = sorted(glob.glob(f"/kaggle/input/**/{text['attached']}", recursive=True))
                if not hits:
                    raise SystemExit(f"GDA_FATAL bundle {name}: {text['attached']} is not attached")
                shutil.copyfile(hits[0], folder / rel)
            elif isinstance(text, dict):  # small binary file (test adapter weights)
                (folder / rel).write_bytes(base64.b64decode(text["b64"]))
            else:
                (folder / rel).write_text(text, encoding="utf-8")
        for adapter, ref in (CONFIG.get("adapter_kernels") or {}).items():
            target = folder / "adapters" / adapter
            if not target.is_dir():
                continue
            slug, _, run = ref.partition(":")
            slug = slug.removeprefix("dataset/")  # a private dataset instead of a kernel's output
            hits = sorted(
                h for h in glob.glob(f"/kaggle/input/**/{slug}/**/adapter_model.safetensors", recursive=True)
                if not run or f"/{run}/" in h
            )
            if len(hits) != 1:
                raise SystemExit(f"GDA_FATAL adapter {adapter}: expected one adapter in kernel {ref}, found {hits}")
            for item in ("adapter_model.safetensors", "adapter_config.json"):
                shutil.copyfile(Path(hits[0]).parent / item, target / item)
            log(f"bundle {name}: adapter {adapter} taken from {hits[0]} "
                f"({(target / 'adapter_model.safetensors').stat().st_size / 2**20:.0f} MiB)")
        validate_directory(folder, limits=LIMITS)
        bundles[name] = folder
        log(f"bundle {name}: official validate_directory OK")
    return bundles


def describe_agent(agent, depth: int = 0) -> list[dict]:
    """Flat description of a compiled agent tree: class, tools, sub-agents."""
    tools = []
    for tool in getattr(agent, "tools", None) or []:
        tools.append(getattr(tool, "name", None) or getattr(tool, "__name__", None) or type(tool).__name__)
    rows = [{
        "depth": depth, "name": getattr(agent, "name", "?"), "class": type(agent).__name__,
        "tools": tools, "output_key": getattr(agent, "output_key", None),
        "model": str(getattr(getattr(agent, "model", None), "model", getattr(agent, "model", None))),
    }]
    for sub in getattr(agent, "sub_agents", None) or []:
        rows.extend(describe_agent(sub, depth + 1))
    return rows


def run_compile() -> None:
    """Compile every bundle with the official compiler. No model, no GPU; runs on the CPU machine."""
    from adk_submission import compile_submission
    from google.adk.models.lite_llm import LiteLlm

    def stub(name: str):
        return LiteLlm(model=f"openai/{name}", api_base="http://127.0.0.1:9/v1", api_key="EMPTY")

    task_id = (TASK_IDS or sorted(TASKS))[0]
    task = TASKS[task_id]
    report = {}
    for name, folder in write_bundles().items():
        row = {"ok": False}
        try:
            cfg_file = next((folder / n for n in ("eval_config.yaml", "eval_config.yml") if (folder / n).is_file()), None)
            raw = (yaml.safe_load(cfg_file.read_text()) or {}) if cfg_file else {}
            models = ModelRegistry()
            models.register(CONFIG["model"], stub(CONFIG["model"]))
            for adapter_dir in sorted((folder / "adapters").glob("*/")):
                models.register(adapter_dir.name, stub(adapter_dir.name))
            config = make_config(OUT / "compile" / name, folder, models, raw.get("evaluation", raw))
            evaluator = make_evaluator(config)
            ctx = SwegemmaContext(
                docker_manager=evaluator.docker, container_id="", problem_statement=task.problem_statement,
                hints_text="", task=task, repo=task.repo, graph_dir=config.graph_dir,
                embeddings_dir=config.embeddings_dir, budget=config.budget, harness=config.harness,
            )
            agent = compile_submission(
                submission_dir=config.submission_dir, tool_registry=ctx.create_tools(), model_registry=config.models,
                limits=config.limits, generation_constraints=config.generation_constraints,
                adapter_manifest=config.adapter_manifest,
                adapter_resolver_fn=lambda base, info, m=config.models: agent_runner.resolve_swegemma_adapter(base, info, m),
            )
            row.update(ok=True, tree=describe_agent(agent))
            log(f"bundle {name}: compile_submission OK -> {json.dumps(row['tree'])[:600]}")
        except Exception as exc:
            row.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-3000:])
            log(f"bundle {name}: COMPILE FAILED {row['error']}")
        report[name] = row
    write_json(OUT / "compile_report.json", report)


def run_agents() -> None:
    import litellm
    import torch
    from adk_submission import VllmConfig, VllmServer

    litellm.drop_params = True
    bundles = write_bundles()

    model_name = CONFIG["model"]
    model_cfg = glob.glob(f"/kaggle/input/**/{model_name}/**/config.json", recursive=True)
    if not model_cfg:
        raise SystemExit(f"GDA_FATAL model weights for {model_name} are not attached")
    model_path = Path(sorted(model_cfg)[0]).parent
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(gpu_count)]
    tp_size = 4 if gpu_count >= 4 else (2 if gpu_count >= 2 else 1)
    log(f"gpus={gpu_names} tensor_parallel={tp_size} model={model_path}")
    extra_args = {
        "gemma-4-12b-it-qat-w4a16-ct": ("--hf-overrides", '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}'),
    }.get(model_name, ())

    lora_modules = {}
    for folder in bundles.values():
        for adapter_dir in sorted((folder / "adapters").glob("*/")):
            if (adapter_dir / "adapter_config.json").is_file():
                if lora_modules.get(adapter_dir.name, str(adapter_dir)) != str(adapter_dir):
                    log(f"adapter name {adapter_dir.name} is used by two bundles; the first one is served")
                lora_modules.setdefault(adapter_dir.name, str(adapter_dir))
    log(f"adapters served: {sorted(lora_modules) or 'none'}")

    start = time.time()
    server = VllmServer(
        VllmConfig(
            model=str(model_path), port=8000, host="127.0.0.1", tool_call_parser="gemma4", reasoning_parser="gemma4",
            max_model_len=32768,
            dtype="bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "auto",
            gpu_memory_utilization=0.90, enable_auto_tool_choice=True, enable_lora=bool(lora_modules), max_loras=1,
            max_lora_rank=128, scheduler_reserve_full_isl=False, tensor_parallel_size=tp_size,
            startup_timeout=60 * 20, extra_args=extra_args,
        ),
        lora_modules=lora_modules or None,
    )
    server.start()
    startup_seconds = round(time.time() - start, 1)
    log(f"vLLM ready in {startup_seconds}s")
    VLLM_LOG["path"] = server.log_path
    SERVER["obj"] = server
    LAST_REPLY["at"] = time.time()  # silence counts from here: gda-berth-rl1 never got a first reply
    threading.Thread(target=guard_server, daemon=True).start()
    try:  # which sampling defaults does the server apply when a request omits them?
        server_log = Path(server.log_path).read_text(errors="replace")
        for line in server_log.splitlines():
            if re.search(r"sampling param|generation.config|default_sampling", line, re.I):
                log(f"vllm: {line.strip()[:400]}")
    except Exception as exc:
        log(f"could not read the vLLM log: {exc}")
    models = server.create_model_registry(aliases=[model_name], model_prefix="openai/", api_key="EMPTY")

    install_call_capture()
    runs_path = OUT / "runs.jsonl"
    meta = {
        "model": model_name, "gpus": gpu_names, "tensor_parallel": tp_size, "vllm_startup_seconds": startup_seconds,
        "harness_install_seconds": INSTALL_SECONDS, "bundles": {}, "task_ids": TASK_IDS, "repeats": int(CONFIG.get("repeats", 1)),
        "swegemma": getattr(swegemma, "__version__", "?"), "adapters": sorted(lora_modules), "concurrency": int(CONFIG.get("concurrency", 1)),
    }
    try:
        for rep in range(int(CONFIG.get("repeats", 1))):
            evaluators, results = {}, {}
            for name, folder in bundles.items():
                cfg_file = next((folder / n for n in ("eval_config.yaml", "eval_config.yml") if (folder / n).is_file()), None)
                raw = (yaml.safe_load(cfg_file.read_text()) or {}) if cfg_file else {}
                evaluation = {**raw.get("evaluation", raw), **(CONFIG.get("eval_overrides") or {})}
                meta["bundles"][name] = evaluation
                evaluators[name] = make_evaluator(make_config(OUT / "eval" / name / f"r{rep}", folder, models, evaluation))
                results[name] = []
            # The scorer runs one task at a time. For collecting rollouts, several tasks can
            # share the server: vLLM batches their requests, so throughput rises several-fold.
            # Per-task wall time then no longer matches the scorer; use call caps, not time caps.
            workers = max(1, int(CONFIG.get("concurrency", 1)))
            lock = threading.Lock()

            async def run_job(index, task_id, name, evaluator, rep=rep, results=results):
                while not SERVER_OK.is_set():  # the guard is restarting the model server
                    await asyncio.sleep(5)
                if out_of_time():
                    return
                # Context variables are per asyncio task and are carried into asyncio.to_thread,
                # which is how the harness reaches our sandbox setup.
                CURRENT_TASK.set(task_id)
                CURRENT_RUN.set((name, rep, task_id))
                task = TASKS[task_id]
                config = evaluator.config
                ctx = SwegemmaContext(
                    docker_manager=evaluator.docker, container_id="", problem_statement=task.problem_statement,
                    hints_text=getattr(task, "hints_text", "") or "", task=task, repo=task.repo,
                    graph_dir=config.graph_dir, embeddings_dir=config.embeddings_dir,
                    budget=config.budget, harness=config.harness,
                )
                begin = time.time()
                row = {"bundle": name, "rep": rep, "instance_id": task_id, "repo": task.repo}
                try:
                    res = await evaluator.evaluate_task(task=task, task_index=index, total_tasks=len(TASK_IDS), context=ctx)
                    with lock:
                        results[name].append(res)
                        append_task_result(res, config.results_dir, list(results[name]))
                    row.update(resolved=bool(res.resolved), exit_code=res.test_exit_code, error=res.error,
                               patch_chars=len(res.agent_patch or ""))
                except Exception as exc:
                    row.update(resolved=False, exit_code=None, error=f"{type(exc).__name__}: {exc}", patch_chars=0)
                    log(traceback.format_exc()[-2000:])
                row.update(
                    started_at=round(begin, 1), ended_at=round(time.time(), 1),
                    total_seconds=round(time.time() - begin, 1),
                    agent_seconds=round(float(getattr(ctx, "agent_elapsed_seconds", 0.0) or 0.0), 1),
                    tool_calls=ctx.tool_calls_used, llm_calls=ctx.llm_calls_used,
                    patch_submitted=bool(ctx.patch_submitted), total_tokens=int(getattr(ctx, "total_tokens", 0) or 0),
                )
                with lock:
                    append_jsonl(runs_path, row)
                log(f"[{index}/{len(TASK_IDS)}] r{rep} {name} {task_id}: resolved={row['resolved']} "
                    f"agent={row['agent_seconds']}s total={row['total_seconds']}s calls={row['tool_calls']} "
                    f"llm={row['llm_calls']} patch={row['patch_chars']}")

            jobs = [(index, task_id, name, evaluator) for index, task_id in enumerate(TASK_IDS, 1)
                    for name, evaluator in evaluators.items()]
            if workers == 1:
                # Scorer-like: one task at a time, a fresh event loop per task (the proven path).
                for job in jobs:
                    POOL.submit(lambda j=job: asyncio.run(run_job(*j))).result()
            else:
                # Rollout collection: all jobs on one event loop, limited by a semaphore, so
                # the model client and litellm's logging worker see a single loop.
                async def run_all(jobs=jobs):
                    gate = asyncio.Semaphore(workers)
                    loop = asyncio.get_running_loop()
                    loop.set_default_executor(ThreadPoolExecutor(max_workers=max(32, workers * 8)))

                    async def gated(job):
                        async with gate:
                            await run_job(*job)

                    await asyncio.gather(*(asyncio.create_task(gated(job)) for job in jobs))

                POOL.submit(lambda: asyncio.run(run_all())).result()
            if out_of_time():
                log("wall limit reached; remaining tasks were skipped")
                raise WallLimit
    except WallLimit:
        pass
    finally:
        GUARD_STOP.set()
        meta["server_restarts"] = SERVER["restarts"]
        meta["server_failures"] = SERVER["failures"]
        save_vllm_log_tail()
        try:
            server.stop()
        except Exception as exc:
            log(f"server.stop failed: {exc}")
        meta["sandbox_errors"] = SANDBOX_ERRORS
        meta["wall_seconds"] = round(time.time() - T0)
        write_json(OUT / "run_meta.json", meta)
        if (OUT / "eval").is_dir():  # one archive downloads far faster than thousands of files
            shutil.make_archive(str(OUT / "eval"), "zip", root_dir=OUT / "eval")
            shutil.rmtree(OUT / "eval", ignore_errors=True)


CURRENT_RUN: contextvars.ContextVar = contextvars.ContextVar("gda_run", default=None)
_CAPTURE_LOCK = threading.Lock()
_CAPTURED_IDS: set = set()


def _plain(value):
    """Best-effort conversion of litellm / pydantic objects to JSON-ready data."""
    for attr in ("model_dump", "dict"):
        if hasattr(value, attr):
            try:
                return getattr(value, attr)()
            except Exception:
                pass
    return value


def record_llm_call(kwargs, response) -> None:
    """Append one model call (exact request messages, tools, reply) to the run's capture file."""
    LAST_REPLY["at"] = time.time()
    try:
        run = CURRENT_RUN.get()
        response_id = getattr(response, "id", None)
        with _CAPTURE_LOCK:
            if response_id and response_id in _CAPTURED_IDS:
                return  # the sync and the async callback can both fire for one call
            _CAPTURED_IDS.add(response_id)
        message = _plain(response.choices[0].message) if getattr(response, "choices", None) else {}
        message = message if isinstance(message, dict) else {}
        optional = kwargs.get("optional_params") or {}
        row = {
            "ts": time.time(), "run": list(run) if run else None, "model": kwargs.get("model"),
            "messages": [_plain(m) for m in (kwargs.get("messages") or [])],
            "tools": optional.get("tools") or kwargs.get("tools"),
            # every scalar the client actually sends, so dropped settings (top_k?) are visible
            "params": {k: v for k, v in optional.items() if k == "extra_body" or isinstance(v, (int, float, str, bool))},
            "response": {
                "content": message.get("content"), "reasoning_content": message.get("reasoning_content"),
                "tool_calls": message.get("tool_calls"),
                "finish_reason": getattr(response.choices[0], "finish_reason", None) if getattr(response, "choices", None) else None,
            },
            "usage": _plain(getattr(response, "usage", None)),
        }
        if run:
            path = OUT / "eval" / run[0] / f"r{run[1]}" / "llm_calls" / f"{run[2]}.jsonl"
        else:
            path = OUT / "eval" / "unassigned_llm_calls.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with _CAPTURE_LOCK, path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    except Exception as exc:  # capture must never break a run
        log(f"llm call capture failed: {type(exc).__name__}: {exc}")


def install_call_capture() -> None:
    if CONFIG.get("capture_calls", True) is False:
        return
    try:
        import litellm
        from litellm.integrations.custom_logger import CustomLogger

        class Capture(CustomLogger):
            def log_success_event(self, kwargs, response_obj, start_time, end_time):
                # Runs in a worker thread without our context for async calls; the async
                # hook below handles those. Only record genuinely synchronous calls here.
                if CURRENT_RUN.get() is not None:
                    record_llm_call(kwargs, response_obj)

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
                record_llm_call(kwargs, response_obj)

        litellm.callbacks = [*list(getattr(litellm, "callbacks", []) or []), Capture()]
        log("llm call capture installed")
    except Exception as exc:
        log(f"llm call capture not installed: {type(exc).__name__}: {exc}")


def _run_with_task(coro, task_id: str):
    CURRENT_TASK.set(task_id)
    return asyncio.run(coro)


# --------------------------------------------------------------------------- entry point

write_json(OUT / "kernel_config.json", {k: v for k, v in CONFIG.items() if k != "bundles"} | {"bundles": sorted(CONFIG.get("bundles", {}))})
try:
    if MODE == "controls":
        run_controls()
    elif MODE == "agent":
        run_agents()
    elif MODE == "compile":
        run_compile()
    else:
        raise SystemExit(f"GDA_FATAL unknown mode {MODE!r}")
    log("GDA_DONE")
except SystemExit:
    raise
except Exception:
    log("GDA_FAILED\n" + traceback.format_exc())
    raise
