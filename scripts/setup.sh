#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

if ! python3 -m venv .venv 2>/dev/null; then
  echo "venv creation failed; if on Ubuntu/Debian, install python3-venv first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  echo "Created .env from .env.example — paste your SCHOOL_API_BASE_URL and SCHOOL_API_KEY before running."
fi

chmod +x scripts/*.sh 2>/dev/null || true
echo "Setup complete."