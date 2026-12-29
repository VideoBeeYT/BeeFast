#!/usr/bin/env bash
# BeeFast one-command installer for Linux + NVIDIA V100 (sm_70) rigs.
# Builds the minimal Qwen4 engine (bee-qwen4 preset), builds the optional PLE
# keeper, installs the 'beefast' CLI and writes ~/.config/beefast/config.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PRESET="bee-qwen4"
BUILD_DIR="${BEEFAST_BUILD_DIR:-$REPO/build-qwen4}"
JOBS="${BEEFAST_JOBS:-6}"
PREFIX="${BEEFAST_PREFIX:-$HOME/.local}"
PREFIX_SET=0
SYSTEM=0
NO_KEEPER=0
SKIP_BUILD=0
ASSUME_YES=0
MODEL_DIR=""
DRAFTER_DIR=""
PORT=""
CTX=""

usage() {
  cat <<'EOF'
BeeFast installer

Usage:
  ./install.sh [options]

What it does:
  - checks Linux, CUDA/nvcc, cmake, ninja, compilers and the NVIDIA driver
  - configures and builds the minimal Qwen4 engine (cmake preset bee-qwen4,
    ninja target vx -> build-qwen4/vx plus vx-prefill/vx-serve/vx-spec/vx-tier)
  - builds the optional PLE page-cache keeper (build-qwen4/ple-keeper)
  - installs the 'beefast' CLI into ~/.local/bin (or $PREFIX/bin)
  - writes ~/.config/beefast/config and auto-detects model/drafter files
  - prints next steps (beefast doctor, beefast fetch, beefast serve)

Options:
  --prefix DIR       Install the beefast CLI under DIR/bin (default: ~/.local)
  --system           Use /usr/local as the prefix (uses sudo if needed)
  --no-keeper        Do not build the optional PLE keeper
  --skip-build       Do not run cmake/ninja; use the existing build-qwen4/vx
  --model-dir DIR    Model folder to search for the Swift Qwen4 VTQ shards
  --drafter-dir DIR  DFlash2-B16 drafter folder
  --port N           Default server port stored in config (default: 8094)
  --ctx N            Default serve context size stored in config (default: 262144, 256K)
  --jobs N           Parallel build jobs for ninja (default: 6; env BEEFAST_JOBS)
  --yes, -y          Non-interactive / assume yes (install never prompts)
  --help, -h         Show this help and exit

Environment:
  BEEFAST_JOBS          Default parallel jobs (same as --jobs)
  BEEFAST_PREFIX        Default CLI prefix (same as --prefix)
  BEEFAST_BUILD_DIR     Build directory (default: <repo>/build-qwen4)
  BEEFAST_CONFIG        Config file path (default: ~/.config/beefast/config)
  BEEFAST_SKIP_GPU_CHECK=1  Allow building even if nvidia-smi/driver is absent

Examples:
  ./install.sh
  ./install.sh --model-dir ~/models/swift-vtq4-vtq11 --drafter-dir ~/models/dflash2_qwen4
  ./install.sh --prefix ~/.local --jobs 4
  ./install.sh --skip-build --no-keeper
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --prefix)
      [ $# -ge 2 ] || { echo "install.sh: --prefix requires a directory" >&2; exit 2; }
      PREFIX="$2"; PREFIX_SET=1; shift 2
      ;;
    --prefix=*)
      PREFIX="${1#--prefix=}"; PREFIX_SET=1; shift
      ;;
    --system)
      SYSTEM=1; shift
      ;;
    --no-keeper)
      NO_KEEPER=1; shift
      ;;
    --skip-build)
      SKIP_BUILD=1; shift
      ;;
    --model-dir)
      [ $# -ge 2 ] || { echo "install.sh: --model-dir requires a path" >&2; exit 2; }
      MODEL_DIR="$2"; shift 2
      ;;
    --model-dir=*)
      MODEL_DIR="${1#--model-dir=}"; shift
      ;;
    --drafter-dir)
      [ $# -ge 2 ] || { echo "install.sh: --drafter-dir requires a path" >&2; exit 2; }
      DRAFTER_DIR="$2"; shift 2
      ;;
    --drafter-dir=*)
      DRAFTER_DIR="${1#--drafter-dir=}"; shift
      ;;
    --port)
      [ $# -ge 2 ] || { echo "install.sh: --port requires a number" >&2; exit 2; }
      PORT="$2"; shift 2
      ;;
    --port=*)
      PORT="${1#--port=}"; shift
      ;;
    --ctx)
      [ $# -ge 2 ] || { echo "install.sh: --ctx requires a number" >&2; exit 2; }
      CTX="$2"; shift 2
      ;;
    --ctx=*)
      CTX="${1#--ctx=}"; shift
      ;;
    --jobs)
      [ $# -ge 2 ] || { echo "install.sh: --jobs requires a number" >&2; exit 2; }
      JOBS="$2"; shift 2
      ;;
    --jobs=*)
      JOBS="${1#--jobs=}"; shift
      ;;
    --yes|-y)
      ASSUME_YES=1; shift
      ;;
    --)
      shift; break
      ;;
    *)
      echo "install.sh: unknown option '$1'" >&2
      echo "Try: ./install.sh --help" >&2
      exit 2
      ;;
  esac
done

step() { printf '[beefast] %s\n' "$*"; }
ok()   { printf '[  ok  ] %s\n' "$*"; }
warn() { printf '[ warn ] %s\n' "$*" >&2; }
fail() { printf '[ fail ] %s\n' "$*" >&2; }

PREFIX="${PREFIX/#\~/$HOME}"
case "$JOBS" in
  ''|*[!0-9]*) echo "install.sh: --jobs must be a positive integer" >&2; exit 2 ;;
esac
if [ "$JOBS" -lt 1 ]; then
  echo "install.sh: --jobs must be >= 1" >&2
  exit 2
fi
if [ "$SYSTEM" = "1" ] && [ "$PREFIX_SET" = "0" ]; then
  PREFIX="/usr/local"
fi
BIN_DIR="$PREFIX/bin"

printf '\n'
printf '  BeeFast installer\n'
printf '  =================\n\n'
step "Repository: $REPO"
step "Build dir : $BUILD_DIR"
step "CLI prefix: $PREFIX"

# ---------------------------------------------------------------------------
# Platform and dependency checks
# ---------------------------------------------------------------------------
OS_NAME="$(uname -s 2>/dev/null || echo unknown)"
if [ "$OS_NAME" != "Linux" ]; then
  fail "BeeFast targets Linux x86_64 with NVIDIA CUDA (detected: $OS_NAME)."
  echo "       Build and run ./install.sh on the Linux V100 rig. For manual steps see docs/BUILD.md." >&2
  exit 1
fi

MISSING=()
HINTS=()

# CUDA / nvcc
NVCC=""
if [ -x /usr/local/cuda-12.9/bin/nvcc ]; then
  NVCC="/usr/local/cuda-12.9/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC="$(command -v nvcc)"
fi
if [ -z "$NVCC" ]; then
  MISSING+=("nvcc (CUDA 12.9)")
  HINTS+=("Install CUDA 12.9 Toolkit (e.g. /usr/local/cuda-12.9) or add nvcc to PATH.")
else
  NVCC_VER="$("$NVCC" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9.]*\).*/\1/p' | head -n 1 || true)"
  if [ "$NVCC" != "/usr/local/cuda-12.9/bin/nvcc" ]; then
    warn "Using nvcc at $NVCC (${NVCC_VER:-unknown version}); the preset expects /usr/local/cuda-12.9/bin/nvcc."
  else
    ok "CUDA nvcc: $NVCC (${NVCC_VER:-version unknown})"
  fi
  case "${NVCC_VER:-}" in
    12.*) ;;
    "") warn "Could not read nvcc version from '$NVCC --version'." ;;
    *) warn "nvcc version ${NVCC_VER} is not 12.x; the bee-qwen4 preset is tested with CUDA 12.9 sm_70." ;;
  esac
fi

# cmake
CMAKE=""
if command -v cmake >/dev/null 2>&1; then
  CMAKE="$(command -v cmake)"
  CMVER="$(cmake --version 2>/dev/null | head -n 1 | awk '{print $3}' || true)"
  ok "cmake: $CMAKE (${CMVER:-version unknown})"
  if [ -n "$CMVER" ]; then
    if [ "$(printf '%s\n' "3.25" "$CMVER" | sort -V | head -n 1)" != "3.25" ]; then
      MISSING+=("cmake >= 3.25 (found $CMVER)")
      HINTS+=("Upgrade CMake (the CMakePresets.json preset schema v6 needs 3.25+).")
    fi
  fi
else
  MISSING+=("cmake")
  HINTS+=("Install CMake 3.25+ (Ubuntu: sudo apt-get install cmake).")
fi

# ninja
if command -v ninja >/dev/null 2>&1; then
  ok "ninja: $(command -v ninja) ($(ninja --version 2>/dev/null || echo '?'))"
else
  MISSING+=("ninja")
  HINTS+=("Install Ninja (Ubuntu: sudo apt-get install ninja-build).")
fi

# C++ host compiler
CXX=""
if [ -x /usr/bin/c++ ]; then
  CXX="/usr/bin/c++"
elif command -v c++ >/dev/null 2>&1; then
  CXX="$(command -v c++)"
elif command -v g++ >/dev/null 2>&1; then
  CXX="$(command -v g++)"
fi
if [ -z "$CXX" ]; then
  MISSING+=("C++ compiler (c++/g++)")
  HINTS+=("Install GCC 13+ (Ubuntu: sudo apt-get install build-essential g++-13).")
else
  ok "C++ compiler: $CXX ($("$CXX" --version 2>/dev/null | head -n 1 || echo 'version unknown'))"
fi

# GNU gold linker (preset asks for -fuse-ld=gold; fall back to default linker)
GOLD_OK=0
if command -v ld.gold >/dev/null 2>&1; then
  GOLD_OK=1
  ok "GNU gold linker: available"
else
  warn "ld.gold not found; will configure without -fuse-ld=gold (default linker)."
fi

# Python (needed by the beefast CLI and helper scripts)
PYTHON=""
for py_cand in python3 python; do
  py_path="$(command -v "$py_cand" 2>/dev/null || true)"
  if [ -n "$py_path" ] && "$py_path" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 8) else 1)' >/dev/null 2>&1; then
    PYTHON="$py_path"
    break
  fi
done
if [ -z "$PYTHON" ]; then
  MISSING+=("python3 (>= 3.8)")
  HINTS+=("Install Python 3.8+ (Ubuntu: sudo apt-get install python3).")
else
  ok "python: $PYTHON ($("$PYTHON" --version 2>&1 | head -n 1))"
fi

# GCC for the optional keeper
GCC=""
if command -v gcc >/dev/null 2>&1; then
  GCC="$(command -v gcc)"
elif command -v cc >/dev/null 2>&1; then
  GCC="$(command -v cc)"
fi

# NVIDIA driver / GPUs
GPU_SUMMARY=""
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_INFO="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || true)"
  if [ -n "$GPU_INFO" ]; then
    GPU_COUNT="$(printf '%s\n' "$GPU_INFO" | wc -l | tr -d ' ')"
    DRIVER="$(printf '%s\n' "$GPU_INFO" | head -n 1 | awk -F, '{gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}')"
    ok "NVIDIA driver ${DRIVER:-unknown} with ${GPU_COUNT} GPU(s):"
    printf '%s\n' "$GPU_INFO" | sed 's/^/          /'
    GPU_SUMMARY="$GPU_INFO"
    case "$GPU_INFO" in
      *V100*|*v100*) : ;;
      *) warn "No Tesla V100 detected in nvidia-smi output; BeeFast tuning targets V100 (sm_70)." ;;
    esac
    DRV_MAJOR="${DRIVER%%.*}"
    case "$DRV_MAJOR" in
      ''|*[!0-9]*) warn "Could not parse driver version '$DRIVER'." ;;
      *)
        if [ "$DRV_MAJOR" -lt 550 ]; then
          warn "Driver $DRIVER is old for CUDA 12.9 (575+ recommended). The engine may fail to start."
        elif [ "$DRV_MAJOR" -lt 575 ]; then
          warn "Driver $DRIVER is below the 575+ recommendation for CUDA 12.9; update if you hit CUDA errors."
        fi
        ;;
    esac
  else
    if [ "${BEEFAST_SKIP_GPU_CHECK:-0}" = "1" ]; then
      warn "nvidia-smi returned no GPU data (BEEFAST_SKIP_GPU_CHECK=1: continuing)."
    else
      MISSING+=("NVIDIA driver/GPU (nvidia-smi returned no GPU)")
      HINTS+=("Install/repair the NVIDIA driver (575+ recommended) or set BEEFAST_SKIP_GPU_CHECK=1 to build anyway.")
    fi
  fi
else
  if [ "${BEEFAST_SKIP_GPU_CHECK:-0}" = "1" ]; then
    warn "nvidia-smi not found (BEEFAST_SKIP_GPU_CHECK=1: continuing)."
  else
    MISSING+=("nvidia-smi (NVIDIA driver)")
    HINTS+=("Install the NVIDIA driver (575+ recommended) or set BEEFAST_SKIP_GPU_CHECK=1 to build anyway.")
  fi
fi

if [ "${#MISSING[@]}" -gt 0 ]; then
  printf '\n'
  fail "Missing required dependencies:"
  i=0
  while [ "$i" -lt "${#MISSING[@]}" ]; do
    printf '         - %s\n' "${MISSING[$i]}" >&2
    printf '           hint: %s\n' "${HINTS[$i]}" >&2
    i=$((i + 1))
  done
  printf '\n       Fix the items above, then re-run ./install.sh\n' >&2
  exit 1
fi
step "All required build and runtime tools were found."

# ---------------------------------------------------------------------------
# Build engine (bee-qwen4 preset)
# ---------------------------------------------------------------------------
if [ "$SKIP_BUILD" = "1" ]; then
  step "--skip-build: not running cmake/ninja."
  if [ ! -x "$BUILD_DIR/vx" ]; then
    fail "engine binary not found: $BUILD_DIR/vx (remove --skip-build or build first)."
    exit 1
  fi
  ok "Using existing engine: $BUILD_DIR/vx"
else
  # Drop jobs on very low free RAM (the 16 GB rig can get tight).
  if [ -r /proc/meminfo ]; then
    MEM_AVAIL_MB="$(awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo || true)"
    if [ -n "$MEM_AVAIL_MB" ] && [ "$MEM_AVAIL_MB" -lt 2500 ] && [ "$JOBS" -gt 2 ]; then
      warn "Only ${MEM_AVAIL_MB} MB RAM available; lowering ninja jobs from $JOBS to 2."
      JOBS=2
    fi
  fi
  step "Configuring BeeFast ($PRESET) into $BUILD_DIR ..."
  CMAKE_ARGS=(--preset "$PRESET" -B "$BUILD_DIR")
  if [ "$NVCC" != "/usr/local/cuda-12.9/bin/nvcc" ]; then
    CMAKE_ARGS+=("-DCMAKE_CUDA_COMPILER=$NVCC")
  fi
  if [ "$CXX" != "/usr/bin/c++" ]; then
    CMAKE_ARGS+=("-DCMAKE_CXX_COMPILER=$CXX" "-DCMAKE_CUDA_HOST_COMPILER=$CXX")
  fi
  if [ "$GOLD_OK" != "1" ]; then
    CMAKE_ARGS+=("-DCMAKE_EXE_LINKER_FLAGS=-Wl,--threads -Wl,--thread-count=4")
  fi
  if ! (cd "$REPO" && cmake "${CMAKE_ARGS[@]}"); then
    fail "CMake configure failed (see errors above)."
    echo "       Check CUDA 12.9, cmake >= 3.25, ninja and compiler paths." >&2
    exit 1
  fi
  step "Building target vx with ninja (-j$JOBS). The first build can take 15+ minutes on a Xeon ..."
  if ! (cd "$REPO" && ninja -C "$BUILD_DIR" -j"$JOBS" vx); then
    fail "Build failed (see errors above)."
    echo "       Common fixes: lower jobs (./install.sh --jobs 2 or BEEFAST_JOBS=2), close memory-heavy apps, verify CUDA 12.9." >&2
    exit 1
  fi
  if [ ! -x "$BUILD_DIR/vx" ]; then
    fail "Build finished but $BUILD_DIR/vx is missing or not executable."
    exit 1
  fi
  ok "Built engine: $BUILD_DIR/vx"
  for link in vx-prefill vx-serve vx-spec vx-tier; do
    if [ -e "$BUILD_DIR/$link" ] || [ -L "$BUILD_DIR/$link" ]; then
      :
    else
      warn "Multicall link $BUILD_DIR/$link was not created; prefill/bench helpers may need it."
    fi
  done
  VER_LINE="$("$BUILD_DIR/vx" --version 2>&1 | head -n 1 || true)"
  if [ -n "$VER_LINE" ]; then
    ok "Engine version: $VER_LINE"
  fi
fi

# ---------------------------------------------------------------------------
# Optional PLE keeper
# ---------------------------------------------------------------------------
KEEPER_BIN="$BUILD_DIR/ple-keeper"
KEEPER_STATUS="not built (--no-keeper)"
if [ "$NO_KEEPER" = "1" ]; then
  if [ -x "$KEEPER_BIN" ]; then
    KEEPER_STATUS="skipped (--no-keeper; existing binary kept)"
  fi
  step "Skipping PLE keeper (--no-keeper)."
else
  if [ -n "$GCC" ] && [ -f "$REPO/tools/ple_keeper.c" ]; then
    step "Building PLE keeper: $KEEPER_BIN"
    if (cd "$REPO" && "$GCC" -O2 -Wall -Wextra -pthread -o "$KEEPER_BIN" tools/ple_keeper.c); then
      KEEPER_STATUS="built: $KEEPER_BIN"
      ok "Built PLE keeper: $KEEPER_BIN"
    else
      KEEPER_STATUS="build failed (optional; continuing)"
      warn "Could not build the optional PLE keeper; continuing without it."
    fi
  else
    KEEPER_STATUS="skipped (gcc not found; optional)"
    warn "gcc not found; skipping the optional PLE keeper. Install build-essential to build it later."
  fi
fi

# ---------------------------------------------------------------------------
# Config + CLI installation
# ---------------------------------------------------------------------------
if [ -n "${BEEFAST_CONFIG:-}" ]; then
  CONFIG_PATH="$BEEFAST_CONFIG"
else
  CONFIG_PATH="${XDG_CONFIG_HOME:-$HOME/.config}/beefast/config"
fi

if [ ! -f "$REPO/scripts/beefast" ]; then
  fail "CLI script missing: $REPO/scripts/beefast"
  exit 1
fi
chmod +x "$REPO/scripts/beefast" 2>/dev/null || true

CFG_ARGS=(config --write)
if [ -n "$MODEL_DIR" ]; then
  CFG_ARGS+=(--model-dir "$MODEL_DIR")
fi
if [ -n "$DRAFTER_DIR" ]; then
  CFG_ARGS+=(--drafter-dir "$DRAFTER_DIR")
fi
if [ -n "$PORT" ]; then
  CFG_ARGS+=(--port "$PORT")
fi
if [ -n "$CTX" ]; then
  CFG_ARGS+=(--ctx "$CTX")
fi

step "Writing BeeFast config: $CONFIG_PATH"
if ! BEEFAST_CONFIG="$CONFIG_PATH" \
     BEEFAST_REPO="$REPO" \
     BEEFAST_BIN="$BUILD_DIR/vx" \
     BEEFAST_KEEPER_BIN="$KEEPER_BIN" \
     BEEFAST_ASSETS_DIR="$REPO/assets" \
     "$PYTHON" "$REPO/scripts/beefast" "${CFG_ARGS[@]}"; then
  fail "Could not write BeeFast config."
  exit 1
fi
SHOW_OUT="$(BEEFAST_CONFIG="$CONFIG_PATH" "$PYTHON" "$REPO/scripts/beefast" config --show-paths 2>/dev/null || true)"
CFG_MODEL="$(printf '%s\n' "$SHOW_OUT" | sed -n 's/^BEEFAST_MODEL=//p' | head -n 1)"
CFG_SHARD2="$(printf '%s\n' "$SHOW_OUT" | sed -n 's/^BEEFAST_MODEL_SHARD2=//p' | head -n 1)"
CFG_DRAFTER="$(printf '%s\n' "$SHOW_OUT" | sed -n 's/^BEEFAST_DRAFTER_DIR=//p' | head -n 1)"
CFG_PORT="$(sed -n 's/^BEEFAST_PORT=//p' "$CONFIG_PATH" 2>/dev/null | tr -d "'\"" | head -n 1 || true)"
CFG_CTX="$(sed -n 's/^BEEFAST_CTX=//p' "$CONFIG_PATH" 2>/dev/null | tr -d "'\"" | head -n 1 || true)"

# Install CLI symlink into $BIN_DIR.
SUDO=""
if ! mkdir -p "$BIN_DIR" 2>/dev/null; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
    if ! sudo mkdir -p "$BIN_DIR"; then
      fail "Cannot create $BIN_DIR (even with sudo). Try a different --prefix."
      exit 1
    fi
  else
    fail "Cannot create $BIN_DIR and sudo is not available. Use --prefix DIR."
    exit 1
  fi
fi
CLI_TARGET="$BIN_DIR/beefast"
if [ -z "$SUDO" ] && [ ! -w "$BIN_DIR" ]; then
  if command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  else
    fail "$BIN_DIR is not writable and sudo is not available. Use --prefix DIR."
    exit 1
  fi
fi
if [ -n "$SUDO" ]; then
  step "Installing CLI with sudo: $CLI_TARGET -> $REPO/scripts/beefast"
  if ! sudo ln -sfn "$REPO/scripts/beefast" "$CLI_TARGET"; then
    fail "Could not install CLI symlink at $CLI_TARGET."
    exit 1
  fi
else
  if ! ln -sfn "$REPO/scripts/beefast" "$CLI_TARGET"; then
    fail "Could not install CLI symlink at $CLI_TARGET."
    exit 1
  fi
fi
ok "Installed CLI: $CLI_TARGET -> $REPO/scripts/beefast"

PATH_OK=0
case ":$PATH:" in
  *":$BIN_DIR:"*) PATH_OK=1 ;;
esac

# ---------------------------------------------------------------------------
# Summary and next steps
# ---------------------------------------------------------------------------
printf '\n'
printf '  BeeFast install complete.\n'
printf '  =========================\n'
printf '  repo    : %s\n' "$REPO"
printf '  engine  : %s\n' "$BUILD_DIR/vx"
printf '  keeper  : %s\n' "$KEEPER_STATUS"
printf '  CLI     : %s -> %s\n' "$CLI_TARGET" "$REPO/scripts/beefast"
printf '  config  : %s\n' "$CONFIG_PATH"
printf '  port    : %s\n' "${CFG_PORT:-8094}"
printf '  ctx     : %s\n' "${CFG_CTX:-262144}"
if [ -n "$CFG_MODEL" ]; then
  printf '  model   : %s\n' "$CFG_MODEL"
else
  printf '  model   : not found yet (run: beefast fetch)\n'
fi
if [ -n "$CFG_SHARD2" ]; then
  printf '  shard2  : %s\n' "$CFG_SHARD2"
else
  printf '  shard2  : not found yet\n'
fi
if [ -n "$CFG_DRAFTER" ]; then
  printf '  drafter : %s\n' "$CFG_DRAFTER"
else
  printf '  drafter : not found yet (run: beefast fetch)\n'
fi
printf '\n'
printf '  Next steps:\n'
if [ "$PATH_OK" = "0" ]; then
  printf '    1. Add the CLI to your PATH for this shell:\n'
  printf '         export PATH="%s:$PATH"\n' "$BIN_DIR"
  printf '       (add that line to ~/.bashrc to keep it after a new login)\n'
  printf '    2. beefast doctor\n'
  printf '    3. beefast fetch       # only if model/drafter above are not found yet\n'
  printf '    4. beefast serve       # or: beefast bench all\n'
else
  printf '    1. beefast doctor\n'
  printf '    2. beefast fetch       # only if model/drafter above are not found yet\n'
  printf '    3. beefast serve       # or: beefast bench all\n'
fi
printf '\n'
if [ "$ASSUME_YES" = "1" ]; then
  step "Non-interactive mode (--yes): no prompts were needed."
fi
exit 0
