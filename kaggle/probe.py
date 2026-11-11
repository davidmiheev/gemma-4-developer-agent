"""Kaggle machine probe: prints hardware, runtime and attached inputs as one JSON line.

Run as a script kernel on any machine shape. It starts no model and uses seconds of quota.
"""

import glob
import json
import os
import platform
import shutil
import subprocess
import sys


def sh(cmd: str) -> str:
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        return (out.stdout + out.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERR {exc}"


info = {
    "gpus": sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"),
    "cpu_count": os.cpu_count(),
    "cpu_model": sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2"),
    "mem_total_gb": round(int(sh("grep MemTotal /proc/meminfo | awk '{print $2}'") or 0) / 1024**2, 1),
    "disk_working": sh("df -h /kaggle/working | tail -1"),
    "disk_tmp": sh("df -h /tmp | tail -1"),
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "docker": shutil.which("docker") or "absent",
    "git": sh("git --version"),
    "internet": sh("curl -s -m 5 -o /dev/null -w '%{http_code}' https://pypi.org || true"),
    "torch": sh(f"{sys.executable} -c 'import torch;print(torch.__version__, torch.cuda.device_count())'"),
    "inputs": sorted(
        p for p in glob.glob("/kaggle/input/*/*/*/*") + glob.glob("/kaggle/input/*/*") if os.path.isdir(p)
    )[:60],
    "kaggle_env": {k: v for k, v in os.environ.items() if k.startswith("KAGGLE_") and "TOKEN" not in k and "KEY" not in k and "SECRET" not in k},
}
print("PROBE_JSON " + json.dumps(info))
with open("/kaggle/working/probe.json", "w") as fh:
    json.dump(info, fh, indent=2)
