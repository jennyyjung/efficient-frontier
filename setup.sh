#!/usr/bin/env bash
# One-time setup: creates a local virtual environment and installs dependencies.
# Usage: ./setup.sh   then   source .venv/bin/activate && python frontier.py
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 not found. Install it from https://www.python.org/downloads/ or run: xcode-select --install" >&2
  exit 1
fi

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip --quiet
.venv/bin/python -m pip install -r requirements.txt --quiet
echo "Ready. Run:  source .venv/bin/activate && python frontier.py"
