#!/usr/bin/env bash
# Create the virtual environment in .venv and install the pinned packages.
#   ./setup.sh                              uses python3.11
#   PYTHON=/path/to/python3.11 ./setup.sh   uses another interpreter
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3.11}"
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
  echo "Python 3.11 is required. Set PYTHON to its path, for example: PYTHON=/usr/local/bin/python3.11 ./setup.sh" >&2
  exit 1
fi

"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -r requirements.txt
# Editable, because the package finds config.yaml, data/, and results/ relative to its own location.
.venv/bin/python -m pip install --quiet --no-deps -e .
echo "Done. Next: ./run.sh"
