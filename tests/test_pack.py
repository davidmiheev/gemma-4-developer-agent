import json
import zipfile
from pathlib import Path

import pytest

from gda import budget, pack, tasks

REPO = Path(__file__).resolve().parents[1]
MODEL = "gemma-4-31b-it-qat-w4a16-ct"


def make(tmp_path: Path, files: dict[str, str]) -> Path:
    root = tmp_path / "sub"
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def minimal(**extra: str) -> dict[str, str]:
    files = {
        "agent.yaml": (
            f"name: a\nmodel: {MODEL}\ninstruction: !include prompts/system.md\n"
            "tools: [run_command, submit_patch]\n"
        ),
        "prompts/system.md": "Fix the bug.\n",
        "eval_config.yaml": "evaluation:\n  max_time_minutes: 4.5\n  timeout_seconds: 60\n",
    }
    files.update(extra)
    return files


@pytest.mark.parametrize("name", sorted(p.name for p in (REPO / "submissions").iterdir()))
def test_repo_submissions_are_valid(name):
    report = pack.validate(REPO / "submissions" / name)
    assert report.errors == []
    # A thin margin is a deliberate choice; a worst case over the limit is not allowed.
    assert [w for w in report.warnings if not w.startswith("under 30 min of margin")] == []


def test_minimal_ok(tmp_path):
    report = pack.validate(make(tmp_path, minimal()))
    assert report.ok, report.errors
    assert report.model == MODEL
    assert report.instruction_chars == len("Fix the bug.\n")


def test_missing_root_config(tmp_path):
    files = minimal()
    del files["agent.yaml"]
    assert any("root config" in e for e in pack.validate(make(tmp_path, files)).errors)


def test_two_root_configs(tmp_path):
    files = minimal(**{"root_agent.yaml": f"name: b\nmodel: {MODEL}\n"})
    assert any("root config" in e for e in pack.validate(make(tmp_path, files)).errors)


def test_disallowed_extension(tmp_path):
    report = pack.validate(make(tmp_path, minimal(**{"notes.ipynb": "{}"})))
    assert any(".ipynb" in e for e in report.errors)


def test_unknown_tool_and_model(tmp_path):
    files = minimal()
    files["agent.yaml"] = "name: a\nmodel: gemma-4-27b-it\ninstruction: x\ntools: [web_search]\n"
    errors = pack.validate(make(tmp_path, files)).errors
    assert any("web_search" in e for e in errors)
    assert any("not permitted" in e for e in errors)


def test_mixed_models_across_sub_agents(tmp_path):
    files = minimal()
    files["agent.yaml"] += "  \nsub_agents:\n  - config_path: sub_agents/b.yaml\n"
    files["sub_agents/b.yaml"] = (
        "name: b\nmodel: openai/gemma-4-12b-it-qat-w4a16-ct\n"
        "instruction: !include ../prompts/system.md\n"
    )
    report = pack.validate(make(tmp_path, files))
    assert any("share one base model" in e for e in report.errors)
    assert report.agents == ["a", "b"]


def test_include_escaping_root(tmp_path):
    (tmp_path / "secret.md").write_text("x")
    files = minimal()
    files["agent.yaml"] = f"name: a\nmodel: {MODEL}\ninstruction: !include ../secret.md\n"
    assert any("outside" in e for e in pack.validate(make(tmp_path, files)).errors)


def test_symlink_rejected(tmp_path):
    root = make(tmp_path, minimal())
    (root / "prompts" / "link.md").symlink_to(root / "prompts" / "system.md")
    assert any("symlink" in e for e in pack.validate(root).errors)


def test_adapter_checks(tmp_path):
    files = minimal()
    files["agent.yaml"] += "adapter: main\n"
    root = make(tmp_path, files)
    assert any("adapter 'main' needs" in e for e in pack.validate(root).errors)

    adir = root / "adapters" / "main"
    adir.mkdir(parents=True)
    (adir / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    (adir / "adapter_config.json").write_text(json.dumps({"r": 256, "peft_type": "LORA"}))
    assert any("rank 256" in e for e in pack.validate(root).errors)

    (adir / "adapter_config.json").write_text(json.dumps({"r": 16, "peft_type": "LORA"}))
    report = pack.validate(root)
    assert report.ok, report.errors
    assert report.adapters == {"main"}


def test_generation_config_checks(tmp_path):
    files = minimal()
    files["agent.yaml"] += (
        "generate_content_config:\n  max_output_tokens: 99999\n  response_schema: {}\n"
        "  thinking_config: {thinking_budget: 1024, include_thoughts: false}\n"
    )
    report = pack.validate(make(tmp_path, files))
    assert any("max_output_tokens" in e for e in report.errors)
    assert any("response_schema" in e for e in report.errors)
    assert any("include_thoughts" in w for w in report.warnings)


def test_over_budget_warns(tmp_path):
    files = minimal(**{"eval_config.yaml": "evaluation:\n  max_time_minutes: 8\n"})
    report = pack.validate(make(tmp_path, files))
    assert report.ok
    assert any("worst case exceeds" in w for w in report.warnings)


def test_pack_is_deterministic(tmp_path):
    root = make(tmp_path, minimal())
    _, first = pack.pack(root, tmp_path / "out1")
    _, second = pack.pack(root, tmp_path / "out2")
    assert first.read_bytes() == second.read_bytes()
    with zipfile.ZipFile(first) as zf:
        assert "agent.yaml" in zf.namelist()
    manifest = json.loads((tmp_path / "out1" / "manifest.json").read_text())
    assert manifest["model"] == MODEL and len(manifest["zip_sha256"]) == 64


def test_pack_refuses_invalid(tmp_path):
    root = make(tmp_path, minimal(**{"x.bin": "no"}))
    report, zip_path = pack.pack(root, tmp_path / "out")
    assert zip_path is None and not report.ok
    assert not (tmp_path / "out").exists()


def test_budget_numbers():
    est = budget.estimate(4.5, n_tasks=120, overhead_minutes=0.5, startup_minutes=13)
    assert est.worst_case_hours == pytest.approx((13 + 120 * 5.0) / 60)
    assert est.max_safe_tasks == 141
    assert budget.estimate(6.0, n_tasks=120).margin_hours < 0


def test_patch_helpers():
    patch = "--- a/pkg/a.py\n+++ b/pkg/a.py\n@@ -1,3 +1,4 @@\n-x = 1\n+x = 2\n+y = 3\n\n z = 0\n"
    assert tasks.patch_files(patch) == ["pkg/a.py"]
    assert tasks.changed_lines(patch) == 3
