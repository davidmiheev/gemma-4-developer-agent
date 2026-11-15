"""Pack Jedi, parso and pyflakes into one text file a skill may carry.

A submission may only contain .py/.txt/.md/.json/.yaml files and the sandbox is offline, so
the pure-Python packages (with Jedi's type stubs, which are .pyi files) are zipped and
base64-encoded into ``cg_vendor.txt``. ``tools/cg.py`` unpacks it into the temp directory on
first use. The file is not kept in the repository; run this before packing a bundle that
uses `refs`, `whatis` or `check`:

    python scripts/build_vendor.py experiments/NAME/skills/cg/scripts

All three packages are MIT-licensed; their licence files stay inside the archive.
"""

from __future__ import annotations

import base64
import io
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PACKAGES = ["jedi==0.19.2", "parso==0.8.7", "pyflakes==4.1.0"]


def build() -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-q", "-d", tmp, *PACKAGES],
                       check=True)  # fmt: skip
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as out:
            for wheel in sorted(Path(tmp).glob("*.whl")):
                with zipfile.ZipFile(wheel) as source:
                    for info in sorted(source.infolist(), key=lambda i: i.filename):
                        if info.is_dir() or info.filename.endswith(("RECORD", "WHEEL", "INSTALLER")):
                            continue
                        fixed = zipfile.ZipInfo(info.filename, date_time=(2026, 1, 1, 0, 0, 0))
                        fixed.compress_type = zipfile.ZIP_DEFLATED
                        out.writestr(fixed, source.read(info))
        return buffer.getvalue()


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    blob = base64.b64encode(build()).decode()
    text = "\n".join(blob[i : i + 120] for i in range(0, len(blob), 120)) + "\n"
    for target in argv:
        path = Path(target) / "cg_vendor.txt"
        path.write_text(text)
        print(f"{path}: {len(text) / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
