#!/bin/bash
# Thin wrapper around the Colab command-line tool for long jobs. See docs/COLAB.md for why
# each step is done this way.
#
#   scripts/colab.sh up NAME GPU          request a runtime (L4, G4, A100, ...); waits up to 25 min
#   scripts/colab.sh put NAME LOCAL REMOTE
#   scripts/colab.sh start NAME JOB.sh    run a shell script on the runtime as one long cell
#   scripts/colab.sh get NAME REMOTE [N]  print the last N lines (default 20) of a remote file
#   scripts/colab.sh fetch NAME REMOTE LOCAL
#   scripts/colab.sh watch NAME REMOTE_OUT LOCAL_DIR [MIN]  keep a local copy of the saved adapter
#   scripts/colab.sh reattach NAME          after a restart here: hold the kernel connection again
#   scripts/colab.sh list                 runtimes that exist on the server, and the balance
#   scripts/colab.sh down NAME            stop the runtime, then stop anything left on the server
set -u
COLAB=${COLAB:-/root/ds-agent/src/colab_mcp/.venv/bin/colab}
PY=$(dirname "$COLAB")/python
WORK=${COLAB_WORK:-${TMPDIR:-/tmp}/gda-colab}
mkdir -p "$WORK"
quiet() { grep -v "new version\|colab update\|silence this check" || true; }

case "${1:-}" in
up)
  if pgrep -f "colab new" > /dev/null; then
    echo "a 'colab new' request is still pending; not sending a second one"; exit 1
  fi
  # A request that is killed locally can still be granted later: never retry blindly.
  # Our network proxy closes a connection held open for about 7 minutes ("server_draining"),
  # which surfaced as "Connection reset by peer" and ended the request. A 5-minute read
  # timeout makes the tool itself give up first, ask Colab whether the runtime was granted
  # meanwhile, and only then ask again (its own retry path), up to 6 times.
  COLAB_CLI_REQUEST_TIMEOUT=300 COLAB_CLI_ASSIGN_RETRIES=6 COLAB_CLI_RETRY_BACKOFF=5 \
    nohup timeout 2400 "$COLAB" new --gpu "$3" --session "$2" > "$WORK/$2.new.log" 2>&1 &
  echo "requested; poll with: scripts/colab.sh list"
  ;;
put)
  # One request per file fails with "400 Bad Request" somewhere above 45 MB: send big files
  # in chunks (scripts/colab_put_big.py).
  if [ "$(stat -c %s "$3")" -gt $((40 * 2**20)) ]; then
    (cd / && "$PY" "$(cd "$(dirname "$0")" && pwd)/colab_put_big.py" "$2" "$(realpath "$3")" "$4") 2>&1 | quiet | tail -1
  else
    timeout 900 "$COLAB" upload -s "$2" "$3" "$4" 2>&1 | quiet | tail -1
  fi
  ;;
start)
  timeout 120 "$COLAB" upload -s "$2" "$3" /content/job.sh 2>&1 | quiet | tail -1
  cat > "$WORK/$2.cell.py" <<'EOF'
import os, subprocess
if os.path.exists("/content/job.exit"):
    os.remove("/content/job.exit")
with open("/content/job.log", "w") as log:
    code = subprocess.run(["bash", "/content/job.sh"], stdout=log, stderr=subprocess.STDOUT,
                          stdin=subprocess.DEVNULL).returncode
open("/content/job.exit", "w").write(str(code))
print("job finished with exit code", code)
EOF
  rm -f "$WORK/$2.cell.log"
  # The cell keeps the kernel busy, which is what keeps the runtime alive. The local command
  # may lose its connection; the cell goes on running, and results are read with get/fetch.
  nohup "$COLAB" exec -s "$2" --timeout 86400 -f "$WORK/$2.cell.py" > "$WORK/$2.cell.log" 2>&1 &
  echo "started; follow with: scripts/colab.sh get $2 /content/job.log"
  ;;
get)
  out="$WORK/$2.$(basename "$3")"
  rm -f "$out"  # never show an old copy when the download fails
  timeout 120 "$COLAB" download -s "$2" "$3" "$out" 2>&1 | quiet | grep -v Downloaded
  tr '\r' '\n' < "$out" 2> /dev/null | tail -n "${4:-20}"
  ;;
fetch) timeout 1800 "$COLAB" download -s "$2" "$3" "$4" 2>&1 | quiet | tail -1 ;;
reattach)
  # After this machine restarts: queue a trivial cell behind the running job, which holds a
  # connection to the kernel again (the job itself goes on), and restart the adapter copies.
  echo 'print("reattached")' > "$WORK/attach.py"
  nohup "$COLAB" exec -s "$2" --timeout 86400 -f "$WORK/attach.py" > "$WORK/$2.attach.log" 2>&1 &
  echo "reattached; restart the copies with: scripts/colab.sh watch $2 REMOTE_OUT LOCAL_DIR"
  ;;
watch)
  # scripts/colab.sh watch NAME REMOTE_OUT LOCAL_DIR [MINUTES]: copy the latest saved adapter
  # and the logs here every few minutes, so a lost runtime loses little.
  mkdir -p "$4"
  while pgrep -f "colab exec -s $2" > /dev/null; do
    for f in adapter/adapter_model.safetensors adapter/adapter_config.json training_summary.json bench.json; do
      mkdir -p "$4/$(dirname $f)"
      timeout 900 "$COLAB" download -s "$2" "$3/$f" "$4/$f.part" > /dev/null 2>&1 && mv "$4/$f.part" "$4/$f"
    done
    sleep $(( ${5:-15} * 60 ))
  done
  ;;
list)
  "$COLAB" sessions 2>&1 | quiet
  "$COLAB" usage 2>&1 | quiet
  ;;
down)
  timeout 120 "$COLAB" stop -s "$2" 2>&1 | quiet | tail -1
  # Runtimes the local tool does not know about (granted after a cancelled request) bill too.
  (cd / && "$PY" - <<'EOF'
from colab_cli.common import state
for a in state.client.list_assignments():
    print("stopping leftover runtime", a.endpoint)
    state.client.unassign(a.endpoint)
EOF
  ) 2>&1 | quiet
  "$COLAB" usage 2>&1 | quiet
  ;;
*) sed -n 2,12p "$0" ;;
esac
