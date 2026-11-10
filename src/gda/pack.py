"""Validate and package a submission directory into ``submission.zip``.

The scorer compiles the archive with ``adk-submission`` and rejects anything outside
its declarative schema. A rejected or over-budget archive still burns the one
submission we get per day, so everything that can be checked offline is checked here.
This is an approximation of the official validator (which only exists inside the
Kaggle wheelhouse), not a replacement: run ``adk_submission.validate_directory`` in a
Kaggle notebook before the first upload of any structurally new submission.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import budget, limits

_ADAPTER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_TEXT_INCLUDE_SUFFIXES = {".md", ".txt"}
_YAML_SUFFIXES = {".yaml", ".yml"}
_ZIP_EPOCH = (2026, 1, 1, 0, 0, 0)  # fixed timestamp so equal inputs give equal archives


@dataclass
class Report:
    root: Path
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    models: set[str] = field(default_factory=set)
    adapters: set[str] = field(default_factory=set)
    agents: list[str] = field(default_factory=list)
    tools: set[str] = field(default_factory=set)
    evaluation: dict[str, Any] = field(default_factory=dict)
    file_count: int = 0
    total_bytes: int = 0
    instruction_chars: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def model(self) -> str | None:
        return next(iter(self.models)) if len(self.models) == 1 else None

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "small_model_bonus_eligible": self.model in limits.SMALL_MODELS,
            "adapters": sorted(self.adapters),
            "agents": self.agents,
            "tools": sorted(self.tools),
            "evaluation": self.evaluation,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "instruction_chars": self.instruction_chars,
        }


class _Include:
    def __init__(self, target: str) -> None:
        self.target = target


class _Loader(yaml.SafeLoader):
    pass


_Loader.add_constructor("!include", lambda loader, node: _Include(loader.construct_scalar(node)))


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _load_yaml(path: Path, report: Report, stack: tuple[Path, ...] = ()) -> Any:
    """Parse a YAML file, expanding ``!include`` relative to the including file."""
    root = report.root
    if path in stack:
        report.error(f"{_rel(path, root)}: !include cycle")
        return None
    if len(stack) > limits.MAX_INCLUDE_DEPTH:
        report.error(f"{_rel(path, root)}: !include nesting deeper than {limits.MAX_INCLUDE_DEPTH}")
        return None
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_Loader)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        report.error(f"{_rel(path, root)}: cannot parse YAML ({exc})")
        return None

    def expand(node: Any) -> Any:
        if isinstance(node, _Include):
            return resolve_include(node.target)
        if isinstance(node, dict):
            return {k: expand(v) for k, v in node.items()}
        if isinstance(node, list):
            return [expand(v) for v in node]
        return node

    def resolve_include(target: str) -> Any:
        where = f"{_rel(path, root)}: !include {target}"
        if not target or "\x00" in target or Path(target).is_absolute():
            report.error(f"{where}: must be a relative path")
            return None
        # HARNESS_README says '..' components are blocked, but the official sample
        # submission includes '../prompts/analyzer.md' from sub_agents/. Only escaping
        # the submission root is treated as fatal here.
        inc = path.parent / target
        if not _inside(inc, root):
            report.error(f"{where}: resolves outside the submission root")
            return None
        if not inc.is_file():
            report.error(f"{where}: file not found")
            return None
        suffix = inc.suffix.lower()
        if suffix in _TEXT_INCLUDE_SUFFIXES:
            return inc.read_text(encoding="utf-8")
        if suffix in _YAML_SUFFIXES:
            return _load_yaml(inc, report, (*stack, path))
        report.error(f"{where}: only .md/.txt/.yaml/.yml can be included")
        return None

    return expand(data)


def _normalize_model(name: str) -> str:
    for prefix in limits.MODEL_PROVIDER_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _check_generation(cfg: Any, where: str, report: Report) -> None:
    if cfg is None:
        return
    if not isinstance(cfg, dict):
        report.error(f"{where}: generate_content_config must be a mapping")
        return
    for key in cfg:
        if key in limits.FORBIDDEN_GENERATION_FIELDS:
            report.error(f"{where}: generate_content_config.{key} is rejected by the compiler")
        elif key not in limits.ALLOWED_GENERATION_FIELDS:
            report.warn(f"{where}: unknown generate_content_config field {key!r}")
    max_out = cfg.get("max_output_tokens")
    if max_out is not None and not (
        isinstance(max_out, int) and 1 <= max_out <= limits.MAX_CONTEXT_TOKENS
    ):
        report.error(f"{where}: max_output_tokens must be in 1..{limits.MAX_CONTEXT_TOKENS}")
    thinking = cfg.get("thinking_config")
    if thinking is None:
        return
    if not isinstance(thinking, dict):
        report.error(f"{where}: thinking_config must be a mapping")
        return
    tb = thinking.get("thinking_budget")
    if tb is not None and not (isinstance(tb, int) and 0 <= tb <= limits.MAX_CONTEXT_TOKENS):
        report.error(f"{where}: thinking_budget must be in 0..{limits.MAX_CONTEXT_TOKENS}")
    if "thinking_level" in thinking:
        report.warn(
            f"{where}: thinking_level maps to reasoning_effort and is dropped on the vLLM "
            "endpoint; use thinking_budget + include_thoughts instead"
        )
    if isinstance(tb, int) and tb > 0 and thinking.get("include_thoughts") is False:
        report.warn(
            f"{where}: include_thoughts=false strips reasoning from history; community "
            "ablations lost about a quarter of solved tasks with this setting"
        )
    if isinstance(tb, int) and isinstance(max_out, int) and tb >= max_out:
        report.warn(f"{where}: thinking_budget >= max_output_tokens leaves no room for a tool call")


def _check_adapter(name: Any, where: str, report: Report) -> None:
    if not isinstance(name, str) or not _ADAPTER_NAME.fullmatch(name):
        report.error(f"{where}: adapter name {name!r} must match [A-Za-z0-9][A-Za-z0-9._-]*")
        return
    report.adapters.add(name)
    adir = report.root / "adapters" / name
    cfg_path = adir / "adapter_config.json"
    weights = adir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights.is_file():
        report.error(
            f"{where}: adapter {name!r} needs adapters/{name}/adapter_config.json and "
            "adapter_model.safetensors"
        )
        return
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report.error(f"adapters/{name}/adapter_config.json: unreadable ({exc})")
        return
    rank = cfg.get("r")
    if not isinstance(rank, int) or rank < 1:
        report.error(f"adapters/{name}/adapter_config.json: missing integer rank 'r'")
    elif rank > limits.MAX_LORA_RANK:
        report.error(f"adapters/{name}: rank {rank} exceeds max_lora_rank {limits.MAX_LORA_RANK}")
    if cfg.get("peft_type") not in (None, "LORA"):
        report.warn(f"adapters/{name}: peft_type {cfg.get('peft_type')!r}, vLLM serves LORA only")


def _resolve_config_path(target: Any, declared_in: Path, where: str, report: Report) -> Path | None:
    if not isinstance(target, str) or not target or Path(target).is_absolute():
        report.error(f"{where}: config_path must be a relative path")
        return None
    for base in (declared_in.parent, report.root):
        candidate = base / target
        if candidate.is_file():
            if not _inside(candidate, report.root):
                report.error(f"{where}: config_path {target} resolves outside the submission root")
                return None
            return candidate
    report.error(f"{where}: config_path {target} not found")
    return None


def _check_skill(target: Any, where: str, report: Report) -> None:
    if not isinstance(target, str) or Path(target).is_absolute():
        report.error(f"{where}: skill path must be relative")
        return
    sdir = report.root / target
    manifest = sdir / "SKILL.md"
    if not _inside(sdir, report.root) or not manifest.is_file():
        report.error(f"{where}: skill {target!r} needs a SKILL.md manifest")
        return
    head = manifest.read_text(encoding="utf-8")
    if not re.match(r"---\s*\n.*?^name:\s*\S+.*?^---\s*$", head, flags=re.DOTALL | re.MULTILINE):
        report.error(f"{_rel(manifest, report.root)}: YAML frontmatter with 'name:' is required")


def _walk_agent(
    cfg: Any,
    source: Path,
    report: Report,
    visited: set[Path],
    depth: int = 0,
    label: str | None = None,
) -> None:
    where = label or _rel(source, report.root)
    if not isinstance(cfg, dict):
        report.error(f"{where}: agent config must be a mapping")
        return
    if depth > 50:
        report.error(f"{where}: agent nesting deeper than 50")
        return
    name = cfg.get("name")
    if not isinstance(name, str) or not name:
        report.error(f"{where}: agent 'name' is required")
        name = "?"
    report.agents.append(name)
    agent_class = cfg.get("agent_class", "LlmAgent")
    if agent_class not in limits.AGENT_CLASSES:
        report.error(f"{where}: unsupported agent_class {agent_class!r}")

    if agent_class == "LlmAgent":
        model = cfg.get("model")
        if isinstance(model, str) and model:
            report.models.add(_normalize_model(model))
        else:
            report.error(f"{where}: LlmAgent {name!r} must declare 'model'")
        if "adapter" in cfg and cfg["adapter"] is not None:
            _check_adapter(cfg["adapter"], where, report)
        instruction = cfg.get("instruction")
        if instruction is None or (isinstance(instruction, str) and not instruction.strip()):
            report.warn(f"{where}: agent {name!r} has no instruction")
        elif not isinstance(instruction, str):
            report.error(f"{where}: instruction must be a string")
        else:
            report.instruction_chars += len(instruction)
            if len(instruction) > limits.MAX_INSTRUCTION_CHARS:
                report.error(f"{where}: instruction exceeds {limits.MAX_INSTRUCTION_CHARS} chars")
        _check_generation(cfg.get("generate_content_config"), where, report)
        for skill in cfg.get("skills") or []:
            _check_skill(skill, where, report)
        for tool in cfg.get("tools") or []:
            if isinstance(tool, str):
                if tool not in limits.BUILTIN_TOOLS:
                    report.error(f"{where}: unknown tool {tool!r}")
                report.tools.add(tool)
            elif isinstance(tool, dict) and "agent_tool" in tool:
                spec = tool["agent_tool"]
                target = spec.get("config_path") if isinstance(spec, dict) else None
                _follow(target, source, where, report, visited, depth)
            elif isinstance(tool, dict):
                _walk_agent(
                    tool, source, report, visited, depth + 1, f"{where} (inline tool agent)"
                )
            else:
                report.error(f"{where}: unsupported tools entry {tool!r}")
    elif agent_class == "LoopAgent":
        iterations = cfg.get("max_iterations", 500)
        if not (isinstance(iterations, int) and 1 <= iterations <= 500):
            report.error(f"{where}: max_iterations must be in 1..500")
    if agent_class == "ParallelAgent":
        report.warn(
            f"{where}: ParallelAgent is reported broken on the scorer's ADK 1.x "
            "(adk-python issue 7324); verify on Kaggle before relying on it"
        )

    for sub in cfg.get("sub_agents") or []:
        if isinstance(sub, dict) and "config_path" in sub:
            _follow(sub["config_path"], source, where, report, visited, depth)
        elif isinstance(sub, dict):
            _walk_agent(sub, source, report, visited, depth + 1, f"{where} (inline sub-agent)")
        else:
            report.error(f"{where}: unsupported sub_agents entry {sub!r}")


def _follow(
    target: Any, source: Path, where: str, report: Report, visited: set[Path], depth: int
) -> None:
    path = _resolve_config_path(target, source, where, report)
    if path is None:
        return
    resolved = path.resolve()
    if resolved in visited:
        return
    visited.add(resolved)
    _walk_agent(_load_yaml(path, report), path, report, visited, depth + 1)


def _check_files(report: Report) -> list[Path]:
    root = report.root
    files: list[Path] = []
    yaml_count = 0
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            report.error(f"{_rel(path, root)}: symlinks are not permitted")
            continue
        if path.is_dir():
            continue
        files.append(path)
        suffix = path.suffix.lower()
        if suffix not in limits.ALLOWED_EXTENSIONS:
            report.error(f"{_rel(path, root)}: extension {suffix or '(none)'} is not allowed")
        if suffix in _YAML_SUFFIXES:
            yaml_count += 1
        report.total_bytes += path.stat().st_size
    report.file_count = len(files)
    if report.file_count > limits.MAX_FILE_COUNT:
        report.error(f"{report.file_count} files exceeds the {limits.MAX_FILE_COUNT} limit")
    if yaml_count > limits.MAX_YAML_FILES:
        report.error(f"{yaml_count} YAML files exceeds the {limits.MAX_YAML_FILES} limit")
    if report.total_bytes >= limits.MAX_TOTAL_SIZE_BYTES:
        report.error(f"unpacked size {report.total_bytes / 1024**3:.2f} GiB must stay below 3 GiB")
    return files


def _check_eval_config(report: Report, n_tasks: int) -> None:
    root = report.root
    found = [root / n for n in limits.EVAL_CONFIG_NAMES if (root / n).is_file()]
    section: dict[str, Any] = {}
    if found:
        raw = _load_yaml(found[0], report) or {}
        section = raw.get("evaluation", raw) if isinstance(raw, dict) else {}
        if not isinstance(section, dict):
            report.error(f"{found[0].name}: 'evaluation' must be a mapping")
            section = {}
        for key, value in section.items():
            if key not in limits.EVAL_CONFIG_KEYS:
                report.warn(f"{found[0].name}: key {key!r} is not read by the scorer")
            elif isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                report.error(f"{found[0].name}: {key} must be a positive number")
    else:
        report.warn("no eval_config.yaml: scorer defaults apply (60 min, 100 tool calls per task)")
    report.evaluation = dict(section)

    cap = section.get("max_time_minutes", limits.DEFAULT_MAX_TIME_MINUTES)
    if isinstance(cap, (int, float)) and not isinstance(cap, bool) and cap > 0:
        est = budget.estimate(float(cap), n_tasks=n_tasks)
        report.evaluation["worst_case_hours"] = round(est.worst_case_hours, 2)
        if est.margin_hours < 0:
            report.warn(
                f"worst case exceeds the {limits.RUN_LIMIT_HOURS:g} h run limit (no score if it "
                f"happens): {est.describe()}"
            )
        elif est.margin_hours < 0.5:
            report.warn(f"under 30 min of margin on the run limit: {est.describe()}")
        timeout = section.get("timeout_seconds", 300)
        if isinstance(timeout, (int, float)) and timeout >= cap * 60:
            report.warn(
                f"timeout_seconds={timeout:g} lets a single command consume the whole "
                f"{cap:g} min task budget"
            )


def validate(submission_dir: str | Path, n_tasks: int = limits.EXPECTED_TEST_TASKS) -> Report:
    root = Path(submission_dir)
    report = Report(root=root)
    if not root.is_dir():
        report.error(f"{root}: not a directory")
        return report

    files = _check_files(report)

    roots = [root / n for n in limits.ROOT_CONFIG_NAMES if (root / n).is_file()]
    if len(roots) != 1:
        names = ", ".join(p.name for p in roots) or "none"
        report.error(f"exactly one root config is required at the archive root (found: {names})")
        return report

    visited = {roots[0].resolve()}
    _walk_agent(_load_yaml(roots[0], report), roots[0], report, visited)

    # The scorer also reads 'model:' from agent YAML files that nothing references.
    eval_names = set(limits.EVAL_CONFIG_NAMES)
    for path in files:
        if path.suffix.lower() not in _YAML_SUFFIXES or path.resolve() in visited:
            continue
        if path.parent == root and path.name in eval_names:
            continue
        data = _load_yaml(path, report)
        if isinstance(data, dict) and isinstance(data.get("model"), str):
            report.models.add(_normalize_model(data["model"]))
            report.warn(f"{_rel(path, root)}: agent YAML is not referenced from the root agent")

    if len(report.models) > 1:
        report.error(f"all agents must share one base model, found: {sorted(report.models)}")
    for model in sorted(report.models):
        if model not in limits.ALLOWED_MODELS:
            report.error(
                f"model {model!r} is not permitted; allowed: {sorted(limits.ALLOWED_MODELS)}"
            )

    adapters_dir = root / "adapters"
    if adapters_dir.is_dir():
        for child in sorted(adapters_dir.iterdir()):
            if child.is_dir() and child.name not in report.adapters:
                report.warn(
                    f"adapters/{child.name} is not referenced by any agent but will still be "
                    "loaded by vLLM"
                )

    if "submit_patch" not in report.tools:
        report.warn("no agent declares submit_patch; only the automatic diff fallback will apply")
    if len(report.agents) > 500:
        report.error(f"{len(report.agents)} agents exceeds the 500 limit")

    _check_eval_config(report, n_tasks)
    return report


def _git_commit(cwd: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def pack(
    submission_dir: str | Path,
    out_dir: str | Path,
    n_tasks: int = limits.EXPECTED_TEST_TASKS,
) -> tuple[Report, Path | None]:
    """Validate, then write ``<out_dir>/submission.zip`` and ``manifest.json`` next to it."""
    report = validate(submission_dir, n_tasks=n_tasks)
    if not report.ok:
        return report, None

    root = report.root
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    zip_path = out / "submission.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            info = zipfile.ZipInfo(_rel(path, root), date_time=_ZIP_EPOCH)
            info.external_attr = 0o644 << 16
            # LoRA weights are incompressible; storing them keeps packing fast.
            stored = path.suffix.lower() == ".safetensors"
            info.compress_type = zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED
            with path.open("rb") as src, zf.open(info, "w", force_zip64=True) as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)

    digest = hashlib.sha256()
    with zip_path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    manifest = {
        "submission_dir": root.as_posix(),
        "git_commit": _git_commit(root),
        "zip_sha256": digest.hexdigest(),
        "zip_bytes": zip_path.stat().st_size,
        **report.summary(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return report, zip_path
