#!/usr/bin/env bash
# Idempotently (re)create /workspace/scan/.venv from requirements.txt
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
LOCK="$D/.bootstrap.lock"
exec 9>"$LOCK"; flock -w 300 9
if [ -x "$D/.venv/bin/python" ] && "$D/.venv/bin/python" -c "import pandas,numpy,yfinance,requests" 2>/dev/null; then exit 0; fi
rm -rf "$D/.venv.tmp"
python3 -m venv "$D/.venv.tmp"
"$D/.venv.tmp/bin/pip" install -q --disable-pip-version-check -r "$D/requirements.txt"
rm -rf "$D/.venv"; mv "$D/.venv.tmp" "$D/.venv"
# venv scripts embed path; fix shebangs after move
sed -i "s#$D/.venv.tmp#$D/.venv#g" "$D/.venv/bin/"* 2>/dev/null || true
echo "bootstrap: venv ready" >&2
