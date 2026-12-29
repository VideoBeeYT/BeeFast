#!/usr/bin/env bash
# Enable/configure ccache for BeeFast when ccache is installed (script never installs packages).
# Usage: scripts/bee-ccache.sh [enable|stats|disable]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRESET="${BEE_PRESET:-bee-qwen4}"
if [ -n "${BEE_BUILD_DIR:-}" ]; then
  BUILD_DIR="$BEE_BUILD_DIR"
elif [ "$PRESET" = "bee" ]; then
  BUILD_DIR="$ROOT/build-bee"
elif [ "$PRESET" = "bee-lean" ]; then
  BUILD_DIR="$ROOT/build-bee-lean"
else
  BUILD_DIR="$ROOT/build-qwen4"
fi
if ! command -v ccache >/dev/null 2>&1; then
  echo "ccache is not installed on this host; BeeFast builds directly (ninja incremental)."
  echo "When ccache is available later, run: scripts/bee-ccache.sh enable"
  exit 1
fi
export CCACHE_DIR="${CCACHE_DIR:-$HOME/.cache/ccache}"
case "${1:-enable}" in
  enable)
    ccache --max-size="${CCACHE_MAXSIZE:-2G}" --set-config=max_size="${CCACHE_MAXSIZE:-2G}" >/dev/null 2>&1 || ccache -M "${CCACHE_MAXSIZE:-2G}"
    ccache --set-config=compression=true >/dev/null 2>&1 || true
    cmake --preset "$PRESET" -B "$BUILD_DIR" -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache
    echo "ccache enabled in $BUILD_DIR (CCACHE_DIR=$CCACHE_DIR, max ${CCACHE_MAXSIZE:-2G})"
    ;;
  stats) ccache -s ;;
  disable)
    cmake --preset "$PRESET" -B "$BUILD_DIR" -DCMAKE_CXX_COMPILER_LAUNCHER= -DCMAKE_CUDA_COMPILER_LAUNCHER=
    echo "ccache disabled in $BUILD_DIR"
    ;;
  *) echo "usage: $0 [enable|stats|disable]" >&2; exit 2 ;;
esac
