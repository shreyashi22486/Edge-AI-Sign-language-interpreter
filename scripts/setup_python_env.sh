#!/usr/bin/env bash
# Creates .venv/ and installs the laptop-side tools (camera/display app,
# dataset tools, training) as the gt-* commands.
#   ./scripts/setup_python_env.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[ml,dev]"

echo
echo "Done. Activate with:  source .venv/bin/activate"
echo "Then try:            gt-run --help"
