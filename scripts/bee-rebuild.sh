#!/usr/bin/env bash
# BeeFast incremental rebuild helper.
# Usage: scripts/bee-rebuild.sh [target] [-- extra ninja args]
#   target defaults to vx (the only target needed for serving/benchmarking).
#   Default preset/build dir: bee-qwen4 / build-qwen4 (the BeeFast install).
#   Other presets: BEE_PRESET=bee or BEE_PRESET=bee-lean; or set BEE_BUILD_DIR.
#   Only changed TUs are recompiled, then archive + gold link.
#   Example: scripts/bee-rebuild.sh vx
#            scripts/bee-rebuild.sh vx -- -d explain
# After editing a source file, ninja rebuilds only that TU + dependent archive + link (gold).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PRESET="${BEE_PRESET:-bee-qwen4}"
BUILD_DIR="${BEE_BUILD_DIR:-$ROOT/build-bee}"
if [ -z "${BEE_BUILD_DIR:-}" ]; then
  case "$PRESET" in
    bee-lean) BUILD_DIR="$ROOT/build-bee-lean" ;;
    bee-qwen4) BUILD_DIR="$ROOT/build-qwen4" ;;
  esac
fi
JOBS="${BEE_JOBS:-4}"

TARGET="vx"
if [ "${1:-}" != "" ] && [ "${1:0:1}" != "-" ]; then
  TARGET="$1"; shift
fi
EXTRA=("$@")

if [ ! -f "$BUILD_DIR/build.ninja" ]; then
  echo "[bee] no build dir at $BUILD_DIR -> running full configure+build"
  "$ROOT/scripts/bee-build.sh" configure-fresh
fi

now() { date +%s.%N; }
t0=$(now)
ninja -C "$BUILD_DIR" -j "$JOBS" "$TARGET" "${EXTRA[@]}"
t1=$(now)
awk -v a="$t0" -v b="$t1" 'BEGIN{printf "[bee] rebuild time: %.2f s\n", b-a}'
if [ -e "$BUILD_DIR/vx" ] && [ "$TARGET" = "vx" ]; then
  ls -lh "$BUILD_DIR/vx" | awk '{print "[bee] binary: "$9" "$5}'
  if [ "${BEE_VERIFY:-1}" = "1" ]; then
    "$BUILD_DIR/vx" --version 2>&1 | head -3 || true
  fi
fi
