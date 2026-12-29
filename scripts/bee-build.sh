#!/usr/bin/env bash
# BeeFast build helper: fast V100 (sm_70) single-arch Release build.
# Usage: scripts/bee-build.sh [configure|build|clean|clean-configure|full|lean-configure|lean-build|qwen4|qwen4-configure|qwen4-build]
#   qwen4 = minimal Qwen4-only build in build-qwen4 (preset bee-qwen4; ~15 CUDA TUs, stubbed unrelated backends)
# Env: BEE_JOBS (default 4), BEE_BUILD_DIR, BEE_PRESET (default bee), BEE_FORCE_CCACHE=0/1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PRESET="${BEE_PRESET:-bee}"
BUILD_DIR="${BEE_BUILD_DIR:-$ROOT/build-bee}"
if [ -z "${BEE_BUILD_DIR:-}" ]; then
  case "$PRESET" in
    bee-lean) BUILD_DIR="$ROOT/build-bee-lean" ;;
    bee-qwen4) BUILD_DIR="$ROOT/build-qwen4" ;;
  esac
fi
JOBS="${BEE_JOBS:-4}"
CUDA_BIN="/usr/local/cuda-12.9/bin/nvcc"

# --- optional compiler cache (ccache/sccache), auto-detected; nothing is installed here ---
LAUNCHER_ARGS=()
if [ "${BEE_FORCE_CCACHE:-0}" != "0" ] && command -v ccache >/dev/null 2>&1; then
  export CCACHE_DIR="${CCACHE_DIR:-$HOME/.cache/ccache}"
  LAUNCHER_ARGS=(-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)
elif command -v sccache >/dev/null 2>&1; then
  LAUNCHER_ARGS=(-DCMAKE_CXX_COMPILER_LAUNCHER=sccache -DCMAKE_CUDA_COMPILER_LAUNCHER=sccache)
fi

now() { date +%s.%N; }
elapsed() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.2f", b-a}'; }
mem_mb() { awk '/MemAvailable:/{print int($2/1024)}' /proc/meminfo; }

check_env() {
  [ -x "$CUDA_BIN" ] || { echo "ERROR: $CUDA_BIN not found" >&2; exit 1; }
  command -v ninja >/dev/null || { echo "ERROR: ninja not found" >&2; exit 1; }
  command -v cmake >/dev/null || { echo "ERROR: cmake not found" >&2; exit 1; }
}

configure() {
  check_env
  local extra=("$@")
  echo "[bee] configure preset=$PRESET dir=$BUILD_DIR (linker=gold, arch=sm_70, Release)"
  if [ "${#LAUNCHER_ARGS[@]}" -gt 0 ]; then
    echo "[bee] compiler cache launcher: ${LAUNCHER_ARGS[*]}"
  elif command -v ccache >/dev/null 2>&1; then
    echo "[bee] ccache present but not enabled (set BEE_FORCE_CCACHE=1 to use it)"
  else
    echo "[bee] ccache/sccache not installed -> direct compile (ninja incremental still fast)"
  fi
  local t0 t1
  t0=$(now)
  cmake --preset "$PRESET" -B "$BUILD_DIR" "${LAUNCHER_ARGS[@]}" "${extra[@]}"
  t1=$(now)
  echo "[bee] configure time: $(elapsed "$t0" "$t1") s"
}

build() {
  local target="${1:-vx}"
  shift || true
  if [ ! -f "$BUILD_DIR/build.ninja" ]; then
    echo "[bee] build dir not configured; configuring first"
    configure
  fi
  local free; free=$(mem_mb)
  local jobs="$JOBS"
  if [ "$free" -lt 2500 ]; then
    jobs=2
    echo "[bee] low free RAM (${free} MB) -> jobs=2"
  fi
  echo "[bee] build target=$target dir=$BUILD_DIR jobs=$jobs target=$BUILD_DIR/vx"
  local t0 t1
  t0=$(now)
  ninja -C "$BUILD_DIR" -j "$jobs" "$target" "$@"
  t1=$(now)
  echo "[bee] build time: $(elapsed "$t0" "$t1") s"
  if [ -e "$BUILD_DIR/vx" ]; then
    ls -lh "$BUILD_DIR/vx" | awk '{print "[bee] binary: "$9" "$5}'
  fi
}

clean() {
  echo "[bee] removing $BUILD_DIR"
  rm -rf "$BUILD_DIR"
}

case "${1:-build}" in
  configure) shift || true; configure "$@" ;;
  configure-fresh) shift || true; clean; configure "$@" ;;
  build) shift || true; build vx "$@" ;;
  vx) shift || true; build vx "$@" ;;
  all) shift || true; build all "$@" ;;
  clean) clean ;;
  clean-configure) clean; configure ;;
  full) clean; configure; build vx ;;
  lean-configure) PRESET=bee-lean BEE_BUILD_DIR="$ROOT/build-bee-lean" configure ;;
  lean-build) PRESET=bee-lean BEE_BUILD_DIR="$ROOT/build-bee-lean" build vx ;;
  qwen4-configure) PRESET=bee-qwen4 BEE_BUILD_DIR="$ROOT/build-qwen4" configure ;;
  qwen4-build) PRESET=bee-qwen4 BEE_BUILD_DIR="$ROOT/build-qwen4" build vx ;;
  qwen4) PRESET=bee-qwen4 BEE_BUILD_DIR="$ROOT/build-qwen4" configure; PRESET=bee-qwen4 BEE_BUILD_DIR="$ROOT/build-qwen4" build vx ;;
  status)
    echo "BUILD_DIR=$BUILD_DIR"; ls -lh "$BUILD_DIR/vx" 2>/dev/null || echo "vx not built"
    ;;
  *) echo "usage: $0 [configure|configure-fresh|build|vx|all|clean|clean-configure|full|lean-configure|lean-build|qwen4|qwen4-configure|qwen4-build|status]" >&2; exit 2 ;;
esac
