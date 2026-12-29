# AGENTS.md - BeeFast contributor notes

BeeFast is an experimental VoltaXceed v1.1.0 fork targeting Swift-Qwen4-35B-A3B
VTQ 1.1 4.0 bpw on 2x Tesla V100-PCIE-16GB (sm_70). This file is the quick
orientation for contributors and coding agents.

## Repository layout

- `src/` - upstream VoltaXceed engine plus BeeFast changes. Fork work is mostly
  in `src/kern/vtq_direct_dense.cuh`, `src/prefill/tpep_pf_ops.cu`,
  `src/prefill/pf_engine.cuh`, `src/gpu/engine_*`, `src/kern/*expert*`,
  `src/spec/`, `src/multi/pcie_peer_probe.*`, `src/qwen4_only_stubs.cpp`, and
  `src/qwen4_only_kcheck_stub.cu`.
- `CMakeLists.txt`, `CMakePresets.json`, `cmake/`, `fork/` - build system and
  V100 sm_70 presets (`bee`, `bee-lean`, `bee-qwen4`).
- `scripts/bee-build.sh`, `scripts/bee-rebuild.sh`, `scripts/bee-ccache.sh` -
  fork build helpers. Other scripts are upstream tooling.
- `tests/` - upstream host/GPU test fixtures; kept so CMake configures.
- `third_party/` - vendored dependencies and their licenses.
- `assets/` - Qwen4 runtime assets, the results image, and its generator.
- `benchmarks/` - benchmark prompts (including `qwen4_35b/ctx_4k.tok` and
  `qwen4_35b/sparkdash/code_c1.json`).
- `docs/BUILD.md`, `docs/RESULTS.md` - fork build and benchmark notes.
- `docs/CLI_AND_ENV.md`, `docs/PRECISION_MODES.md` - upstream reference docs.
- `tools/ple_keeper.c`, `tools/README.md` - optional PLE page-cache keeper.
- `LICENSE`, `NOTICE.md`, `THIRD_PARTY_NOTICES.md` - licensing and credits.

## Golden rules

- Do not commit models (`*.gguf`), drafters, compiled binaries, build dirs,
  server logs, `.team/`, credentials, or other secrets.
- Keep authored docs and scripts pure ASCII with LF line endings. Do not
  reformat or "ASCII-fy" upstream source/tests unnecessarily; upstream UTF-8
  strings and test data are intentional.
- Preserve upstream MIT notices. BeeFast additions use the fork license in
  Part 2 of `LICENSE`.
- Never claim targets are reached, never invent benchmark numbers, and always
  state the rig and conditions when quoting results.

## Safety rules (V100 rig)

- ECC stays on. Do not disable ECC or ignore new corrected/uncorrected errors
  or retired pages.
- HBM stays at stock 877.5 MHz (V100). Never overclock HBM, especially GPU1 (it had
  recovered retired HBM pages in its history). SM stays at stock 1380 MHz.
- Keep the 200 W power cap and 85% chassis fan duty. V100 cards are passive.
- Keep the UnderVolta guard/deadman armed while serving or benchmarking. The
  +200 (GPU0) / +100 (GPU1) VFE offsets are card-specific (GPU1 +300 failed a 300 s soak); do not raise them
  without re-running verification and the hard stress test.
- Do not run heavy GPU jobs while another benchmark or server is active. Stop
  competing services first and check `nvidia-smi` health before timing runs.
- Do not run GPU commands or benchmarks from documentation-only tasks.

## Build (Linux, CUDA 12.9, V100 sm_70)

The presets assume CUDA at `/usr/local/cuda-12.9/bin/nvcc`, host compiler
`/usr/bin/c++`, Ninja, and GNU gold. On the test rig the host Xeon has no
AVX2, so runtime always uses `VX_CPU_ISA=scalar`.

```bash
# Minimal Qwen4-only binary (recommended)
cmake --preset bee-qwen4
ninja -C build-qwen4 -j6 vx
# equivalent helper:
bash scripts/bee-build.sh qwen4

# Incremental rebuild
BEE_PRESET=bee-qwen4 bash scripts/bee-rebuild.sh vx
# or: ninja -C build-qwen4 -j6 vx

# Full upstream-scope V100 build (much larger, slow on this Xeon)
cmake --preset bee
ninja -C build-bee -j4 vx

# Smoke check
./build-qwen4/vx --version
./build-qwen4/vx inspect /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf
```

`VX_QWEN4_ONLY=ON` (the `bee-qwen4` preset) compiles about 15 CUDA translation
units and stubs unrelated backends; `vx gpu-kcheck` returns 2 and vision CUDA
is absent. `engine_pf_gemm.cu` is the slowest TU (about 11 min on the test
Xeon). Use `-j2` if host RAM is tight. See `docs/BUILD.md`.

## Benchmark commands

Common environment:

```bash
export VX_CPU_ISA=scalar
export VX_AUTO_VRAM_PLAN=0
export VX_ASSETS_DIR="$PWD/assets"
```

Decode (403.8 median / 422.1 peak tok/s on the test rig):

```bash
export VX_TP_HOST_FP16=0
export VX_DFLASH2_MODEL=/path/to/dflash2_qwen4
export VX_DFLASH2_VOCAB=/path/to/dflash2_qwen4/qwen4_ko_vocab64k_ids.txt
export VX_DFLASH2_BLOCK=16
export VX_VTQ_QP=1
export VX_VOLTA_VTQ_DIRECT=1
export VX_GDN_FUSE_NORM=1
export VX_QSA_ALL_FUSE=1
export VX_DECODE_PHASES=1
export VX_MMAP_PREFETCH=0

./build-qwen4/vx bench /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf \
  --set benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json \
  --each-item --n 1 --slots 1 --rows 16 --ctx 4096 --reps 4 --max-tokens 256 \
  --temperature 0 --no-think --no-reuse --no-relax --kv f16 --ple-map \
  --stages 0,1 --parallel tp_ep --stage-link host --out decode_keeper.json
```

Optional PLE keeper (must be built and started before decode to keep the
11.52 GB PLE shard resident; it locks about 11 GB of host RAM):

```bash
gcc -O2 -Wall -Wextra -pthread -o ple-keeper tools/ple_keeper.c
./ple-keeper --path /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00002-of-00002.gguf \
  --status-file /run/beefast/ple.json --threads 8
```

Prefill (4,895 tok/s, 0.836 s for 4,096 tokens, warm steady):

```bash
export VX_TP_HOST_FP16=0
export VX_PF_MOE_ZEROSYNC=0
export VX_PF_FA2_DENSE=1
export VX_PF_FA2_SPARSE=1
export VX_TP_P2P_SKIP_PRECHECK=1
export VX_PF_TIMES=1
export VX_TP_HOST_CPU_REDUCE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
unset VX_DRAFTER VX_DFLASH2_MODEL VX_DFLASH2_VOCAB VX_DFLASH2_BLOCK 2>/dev/null || true

./build-qwen4/vx-prefill prefill /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf \
  --stages 0,1 --parallel tp_ep --mode default --kv f16 \
  --max-requests 1 --max-context 4097 --opt-in pf_hi \
  --prompts benchmarks/prompts/qwen4_35b/ctx_4k.tok --bench 4 --stage-link p2p
```

Ignore the cold run 1 (host page-in) and warm-up run 2 when reporting prefill;
runs 3-4 are the warm steady result. Decode GOLD mode excludes the cold rep 0.
Never silently switch flags (`--stage-link host` for decode vs `p2p` for
prefill, `VX_TP_HOST_FP16=0`, `--no-relax`, etc.) when comparing numbers.

## Target status

- Prefill target 6,000 tok/s (4K): not reached (4,895 tok/s, 82%).
- Decode target 500 tok/s: not reached (403.8 median / 422.1 peak, 81%).
- Results are for one rig/card pair only; see `docs/RESULTS.md` and
  `docs/BUILD.md` before changing anything.
