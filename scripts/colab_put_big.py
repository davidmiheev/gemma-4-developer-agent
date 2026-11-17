"""Upload a large file to a Colab runtime in chunks (single uploads above about 60 MB get
"400 Bad Request"). Writes REMOTE.part, then renames it, so a reader never sees half a file.

    /root/ds-agent/src/colab_mcp/.venv/bin/python scripts/colab_put_big.py NAME LOCAL REMOTE
"""

import base64
import sys

from colab_cli.common import state
from colab_cli.contents import ContentsClient

CHUNK = 32 * 2**20


def main(name: str, local: str, remote: str) -> None:
    client = ContentsClient(state.get_session(state.resolve_session(name)))
    part = remote + ".part"
    with open(local, "rb") as handle:
        data = handle.read()
    pieces = [data[i : i + CHUNK] for i in range(0, len(data), CHUNK)] or [b""]
    for n, piece in enumerate(pieces, start=1):
        number = -1 if n == len(pieces) else n
        client._request("PUT", part, json_data={
            "name": part.split("/")[-1], "path": part, "type": "file", "format": "base64",
            "content": base64.b64encode(piece).decode("ascii"), "chunk": number})
        print(f"chunk {n}/{len(pieces)}", flush=True)
    client._request("PATCH", part, json_data={"path": remote.lstrip("/")})
    size = client._request("GET", remote, params={"content": "0"}).get("size")
    print(f"uploaded {local} -> {remote}: {size} bytes (local {len(data)})")


if __name__ == "__main__":
    main(*sys.argv[1:4])
