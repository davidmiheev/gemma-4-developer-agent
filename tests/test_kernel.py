import base64
import json
import re
from pathlib import Path

import pytest

from gda import kernel

REPO = Path(__file__).resolve().parents[1]
BASELINE = REPO / "submissions" / "baseline_31b"


def embedded_config(kernel_dir: Path) -> dict:
    script = (kernel_dir / "eval_kernel.py").read_text()
    compile(script, "eval_kernel.py", "exec")
    encoded = re.search(r'^CONFIG_B64 = "([A-Za-z0-9+/=]+)"$', script, flags=re.MULTILINE).group(1)
    return json.loads(base64.b64decode(encoded))


def test_agent_kernel_embeds_bundle_and_metadata(tmp_path):
    config = kernel.agent_config([BASELINE], ["rich_3043"], repeats=2, max_wall_minutes=90)
    out = kernel.build("gda-test", config, "l4x4", owner="someone", out_root=tmp_path)
    got = embedded_config(out)
    assert got["mode"] == "agent" and got["task_ids"] == ["rich_3043"] and got["repeats"] == 2
    assert got["bundles"]["baseline_31b"]["agent.yaml"] == (BASELINE / "agent.yaml").read_text()
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "someone/gda-test" and meta["is_private"] is True
    assert meta["machine_shape"] == "NvidiaL4" and meta["enable_internet"] is False
    assert meta["competition_sources"] == [kernel.COMPETITION]
    assert meta["model_sources"] == ["google/gemma-4/Other/gemma-4-31b-it-qat-w4a16-ct/2"]


def test_controls_kernel_runs_on_cpu_without_model(tmp_path):
    out = kernel.build(
        "gda-c", kernel.controls_config(None, 4), "cpu", owner="o", out_root=tmp_path
    )
    assert embedded_config(out) == {"mode": "controls", "task_ids": None, "concurrency": 4}
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["enable_gpu"] is False and meta["model_sources"] == []
    assert "machine_shape" not in meta


def test_agent_mode_needs_gpu(tmp_path):
    config = kernel.agent_config([BASELINE], None)
    with pytest.raises(ValueError, match="needs a GPU"):
        kernel.build("gda-x", config, "cpu", owner="o", out_root=tmp_path)


def test_invalid_bundle_is_refused(tmp_path):
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "agent.yaml").write_text("name: a\nmodel: not-a-model\ninstruction: x\n")
    with pytest.raises(ValueError, match="not permitted"):
        kernel.agent_config([bad], None)


def test_read_task_ids_skips_comments_and_blanks(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("# dev split\nrich_1\n\nfastapi_2  # note\n")
    assert kernel.read_task_ids(path) == ["rich_1", "fastapi_2"]
    assert kernel.read_task_ids(None) is None


def test_agent_config_carries_rollout_settings():
    config = kernel.agent_config(
        [REPO / "submissions" / "baseline_31b"],
        ["a"],
        concurrency=6,
        eval_overrides={"max_time_minutes": 30},
    )
    assert config["concurrency"] == 6
    assert config["eval_overrides"] == {"max_time_minutes": 30}
    assert kernel.agent_config([REPO / "submissions" / "baseline_31b"], None)["concurrency"] == 1


def test_small_adapter_weights_are_embedded_as_base64():
    files, report = kernel.load_bundle(REPO / "submissions" / "lora_check")
    blob = files["adapters/identity/adapter_model.safetensors"]
    assert set(blob) == {"b64"} and len(base64.b64decode(blob["b64"])) > 1000
    assert report.adapters == {"identity"}


def test_adapter_from_a_private_dataset_is_attached_as_a_dataset(tmp_path):
    bundle = REPO / "experiments" / "locate_graph_rl"
    config = kernel.agent_config([bundle], ["rich_3043"],
                                 adapter_kernels={"rl_r0": "dataset/gda-adapters:rl_r0"})  # fmt: skip
    out = kernel.build("gda-test", config, "l4x4", owner="someone", out_root=tmp_path)
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert "someone/gda-adapters" in meta["dataset_sources"]
    if (bundle / "skills/cg/scripts/cg_vendor.txt").exists():  # built by scripts/build_vendor.py
        assert "someone/gda-cg-vendor" in meta["dataset_sources"]
    assert meta["kernel_sources"] == []
    assert embedded_config(out)["adapter_kernels"] == {"rl_r0": "dataset/gda-adapters:rl_r0"}
