#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate
SPLIT="${1:-test}"
RUN_TAG="${2:-}"
if [ -n "$RUN_TAG" ]; then
  python src/analyze.py --split "$SPLIT" --run-tag "$RUN_TAG"
else
  python src/analyze.py --split "$SPLIT"
fi
python src/plot_results.py --split "$SPLIT"