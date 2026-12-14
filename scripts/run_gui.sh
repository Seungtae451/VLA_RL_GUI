#!/usr/bin/env bash
# Start the GUI on http://127.0.0.1:7893/ (extra args pass through, e.g. --port 7891 --no-browser).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || { echo "먼저 설치하세요:  bash scripts/setup.sh"; exit 1; }
[ "${IRV_KEEP_PYTHONPATH:-0}" = "1" ] || unset PYTHONPATH PYTHONHOME
R2S="$(cd ../Real_to_sim 2>/dev/null && pwd || true)"
export PATH="$HOME/.local/bin:${R2S:+$R2S/.tools/bin:}$PATH"
exec .venv/bin/python gui/server.py "$@"
