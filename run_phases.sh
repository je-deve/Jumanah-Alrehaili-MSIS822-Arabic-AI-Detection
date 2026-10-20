#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -f .venv/bin/activate ]; then
  echo 'Create the virtual environment: bash setup_mac.sh' >&2
  exit 1
fi
source .venv/bin/activate
python -m src.verify
python -m src.phase1
python -m src.phase2
python -m pytest -q
echo 'Both phases completed.'
