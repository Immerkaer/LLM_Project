#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .venv/bin/activate
RUN_TAG="${1:-smoke}"
python src/run_eval.py --split dev --limit 3 --skip-strong-baseline --resume --run-tag "$RUN_TAG"