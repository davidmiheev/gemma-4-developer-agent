#!/usr/bin/env bash
# Download competition data and the official harness wheelhouse into ./data (gitignored).
# Requires the Kaggle CLI with credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)
# and accepted competition rules. The full competition bundle is several GB
# (129 snapshots, 256 graphs, 256 embedding archives, 124 wheels).
set -euo pipefail

COMP="gemma-4-developer-agent"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data"
mkdir -p "$DATA/competition" "$DATA/wheelhouse"

if [[ "${1:-}" == "--light" ]]; then
  # Only what is needed for task analysis and packaging work.
  for f in tasks.jsonl HARNESS_README.md; do
    kaggle competitions download -c "$COMP" -f "$f" -p "$DATA/competition"
  done
else
  kaggle competitions download -c "$COMP" -p "$DATA/competition"
  (cd "$DATA/competition" && unzip -q -o "$COMP.zip" && rm "$COMP.zip")
  # swegemma / adk-submission / adk-eval-core / vLLM wheels used by the scorer.
  kaggle datasets download metric/gemma-4-developer-agent-wheelhouse -p "$DATA/wheelhouse" --unzip
fi
echo "Data in $DATA"
