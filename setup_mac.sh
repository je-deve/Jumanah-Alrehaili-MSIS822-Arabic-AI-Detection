#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if command -v python3.11 >/dev/null 2>&1; then
  PYTHON_BIN=python3.11
else
  PYTHON_BIN=python3
fi
"$PYTHON_BIN" - <<'PY'
import sys
print("Python:", sys.version.split()[0])
if sys.version_info[:2] != (3, 11):
    raise SystemExit("Please install Python 3.11 first.")
PY

if [ "${1:-}" = "--reset" ]; then
  rm -rf .venv
elif [ -d .venv ]; then
  echo 'Existing .venv found. Use bash setup_mac.sh --reset to recreate it.'
  exit 2
fi

"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name msis822-src --display-name 'MSIS822 SRC (.venv)'
python -m src.verify
python -m pytest -q
echo 'Ready: python -m src.phase1 && python -m src.phase2'
