"""Kaggle TPU probe: what hardware and libraries a TPU session has, and whether the JAX
weights of Gemma 4 31B and Google's JAX Gemma library (with LoRA) can be used there.

Costs TPU quota only (separate from GPU quota). Pushed by hand:
    kaggle kernels push -p dist/kernels/gda-tpu-probe --accelerator TpuV5E8
"""

import glob
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback

T0 = time.time()
REPORT: dict = {}


def log(msg):
    print(f"[probe {time.time() - T0:5.0f}s] {msg}", flush=True)


def sh(cmd, timeout=600):
    try:
        done = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, check=False)
        return (done.stdout + done.stderr).strip()[-3000:]
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


def step(name, fn):
    try:
        REPORT[name] = fn()
    except Exception:  # noqa: BLE001
        REPORT[name] = {"error": traceback.format_exc()[-2500:]}
    log(f"{name}: {json.dumps(REPORT[name], default=str)[:3000]}")
    with open("/kaggle/working/report.json", "w") as fh:
        json.dump(REPORT, fh, indent=2, default=str)


def versions():
    out = {}
    for name in ("jax", "jaxlib", "flax", "optax", "tensorflow", "torch", "torch_xla", "keras",
                 "keras_hub", "gemma", "kauldron", "transformers", "orbax-checkpoint", "numpy"):
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def machine():
    return {
        "python": sys.version.split()[0],
        "cpus": os.cpu_count(),
        "memory_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30),
        "disk": sh("df -h /kaggle/working /tmp | tail -2"),
        "env": {k: v for k, v in os.environ.items() if "TPU" in k or "XLA" in k or "JAX" in k},
        "internet": sh("curl -sS -m 10 -o /dev/null -w '%{http_code}' https://pypi.org/simple/pip/"),
    }


def devices():
    import jax

    devs = jax.devices()
    out = {"count": len(devs), "kind": str(devs[0]), "platform": devs[0].platform}
    try:
        out["memory_stats"] = devs[0].memory_stats()
    except Exception as exc:  # noqa: BLE001
        out["memory_stats"] = str(exc)
    return out


def model_files():
    out = {}
    for root in sorted(glob.glob("/kaggle/input/**/gemma-4-31b-it", recursive=True))[:3]:
        files = []
        total = 0
        for path in sorted(glob.glob(root + "/**", recursive=True)):
            if os.path.isfile(path):
                size = os.path.getsize(path)
                total += size
                if len(files) < 40:
                    files.append([path[len(root):], round(size / 2**30, 2)])
        out[root] = {"gib": round(total / 2**30, 1), "files": files}
    out["inputs"] = sh("ls /kaggle/input /kaggle/input/* | head -40")
    return out


def gemma_library():
    out = {"before": importlib.metadata.version("gemma") if versions()["gemma"] else None}
    if not out["before"]:
        out["pip"] = sh(f"{sys.executable} -m pip install -q gemma 2>&1 | tail -5", 900)
        out["pip_git"] = None
    import gemma
    from gemma import gm

    out["version"] = getattr(gemma, "__version__", None)
    out["nn"] = sorted(n for n in dir(gm.nn) if "emma" in n or "LoRA" in n or "ora" in n.lower())
    out["ckpts"] = sorted(n for n in dir(gm.ckpts.CheckpointPath) if "4" in n or "GEMMA4" in n.upper())[:60]
    return out


def gemma_library_git():
    """The released package may lag behind; look at the repository head as well."""
    out = {"pip": sh(f"{sys.executable} -m pip install -q -U "
                     "'gemma @ git+https://github.com/google-deepmind/gemma.git' 2>&1 | tail -5", 900)}
    code = ("import gemma; from gemma import gm; import importlib.metadata as m;"
            "print(m.version('gemma'));"
            "print(sorted(n for n in dir(gm.nn) if 'emma' in n or 'ora' in n.lower()));"
            "print(sorted(n for n in dir(gm.ckpts.CheckpointPath) if '4' in n)[:80])")
    out["fresh_import"] = sh(f"{sys.executable} -c \"{code}\"", 300)
    return out


def matmul_speed():
    """Raw throughput of one chip, to compare with an L4 (bf16 8192x8192 matmul)."""
    import jax
    import jax.numpy as jnp

    x = jnp.ones((8192, 8192), jnp.bfloat16)
    f = jax.jit(lambda a: (a @ a).sum())
    f(x).block_until_ready()
    start = time.time()
    for _ in range(20):
        f(x).block_until_ready()
    seconds = (time.time() - start) / 20
    return {"seconds_per_matmul": round(seconds, 4), "tflops": round(2 * 8192**3 / seconds / 1e12, 1)}


step("machine", machine)
step("versions", versions)
step("devices", devices)
step("model_files", model_files)
step("matmul_speed", matmul_speed)
step("gemma_library", gemma_library)
step("gemma_library_git", gemma_library_git)
step("versions_after", versions)
log("done")
