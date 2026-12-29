#!/usr/bin/env bash
# Offline repository checks for BeeFast (no GPU, no CUDA build).
# Works on Linux CI and from Git Bash on Windows.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PY="${BEEFAST_CHECK_PYTHON:-}"
if [ -z "$PY" ]; then
  for candidate in python3 python py; do
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info[0] == 3 else 1)' >/dev/null 2>&1; then
        PY="$candidate"
        break
      fi
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "check_repo.sh: Python 3 not found (set BEEFAST_CHECK_PYTHON)" >&2
  exit 1
fi

exec "$PY" tests/check_repo.py "$@"
