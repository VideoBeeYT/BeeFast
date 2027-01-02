# BeeFast maintainer and contributor notes

BeeFast is an experimental VoltaXceed v1.1.0 fork: our custom high-speed
Qwen4-35B-A3B inference engine for Tesla V100 / V100S (`sm_70`). These are the
internal developer/maintainer notes (repository layout, test commands, benchmark
protocol, internals). For the user-facing AI-agent installation and
troubleshooting playbook, see [AGENTS.md](../AGENTS.md) and
[docs/QUICKSTART.md](QUICKSTART.md).

**Support this project:** Please click **Star** and **Watch** on
https://github.com/VideoBeeYT/BeeFast so it ranks higher on GitHub and gets
recommended to more people. That's the least you can do to support my work!

## How to use BeeFast (quickstart path)

```bash
git clone https://github.com/VideoBeeYT/BeeFast.git
cd BeeFast
./install.sh                      # builds bee-qwen4 + keeper, installs beefast CLI
beefast fetch && beefast doctor   # download model/drafter, verify host
beefast serve                     # or: beefast bench all
```

- `./install.sh` options: `--help`, `--prefix DIR`, `--system`, `--no-keeper`,
  `--skip-build`, `--model-dir DIR`, `--drafter-dir DIR`, `--port N`,
  `--ctx N`, `--jobs N`, `--yes`.
- `beefast` commands: `doctor`, `serve`, `bench [decode|prefill|all]`,
  `keeper start|stop|status`, `fetch`, `config`, `stop`,
  `logs [all|keeper|bench]`, `edit-config`.
- Config: `~/.config/beefast/config` (KEY=VALUE; override with
  `$BEEFAST_CONFIG` or same-named env vars).
- Manual build fallback: `cmake --preset bee-qwen4 && ninja -C build-qwen4 -j6 vx`
  (or `bash scripts/bee-build.sh qwen4`); see `docs/BUILD.md`.
- Beginner walkthrough: `docs/QUICKSTART.md`. Troubleshooting:
  `docs/TROUBLESHOOTING.md`. Benchmark details: `docs/RESULTS.md`.

## Repository layout

- `src/` - upstream VoltaXceed engine plus BeeFast changes. Most fork work is
  in `src/kern/vtq_direct_dense.cuh`, `src/prefill/tpep_pf_ops.cu`,
  `src/prefill/pf_engine.cuh`, `src/gpu/engine_*`, `src/kern/*expert*`,
  `src/spec/`, `src/multi/pcie_peer_probe.*`, `src/qwen4_only_stubs.cpp`,
  `src/qwen4_only_kcheck_stub.cu`.
- `install.sh` - root one-command installer/builder + CLI setup.
- `scripts/beefast` - user-facing `beefast` CLI (fetch/doctor/serve/bench/
  keeper/config/logs/stop); helper modules `scripts/beefast_*.py` when present.
- `scripts/bee-build.sh`, `scripts/bee-rebuild.sh`, `scripts/bee-ccache.sh` -
  fork build helpers.
- `CMakeLists.txt`, `CMakePresets.json`, `cmake/`, `fork/` - build system and
  V100 `sm_70` presets (`bee`, `bee-lean`, `bee-qwen4`).
- `tests/` - upstream host/GPU fixtures plus offline checks
  (`tests/check_repo.py`, `tests/check_repo.sh`, `tests/test_cli.sh`).
- `third_party/` - vendored dependencies and their licenses.
- `assets/` - Qwen4 runtime assets (popularity/vocab), results showcase
  (`beefast-results.png`, `make_beefast_results.py`), quickstart/architecture
  diagram (`architecture.png`, `make_beefast_architecture.py`).
- `benchmarks/` - benchmark prompts (`qwen4_35b/ctx_4k.tok`,
  `qwen4_35b/sparkdash/code_c1.json`).
- `tools/ple_keeper.c`, `tools/README.md` - optional PLE page-cache keeper.
- `docs/QUICKSTART.md`, `docs/BUILD.md`, `docs/RESULTS.md`,
  `docs/TROUBLESHOOTING.md` - BeeFast docs.
- `docs/CLI_AND_ENV.md`, `docs/PRECISION_MODES.md` - upstream reference docs.
- `README.md`, `AGENTS.md` (user-facing AI-agent playbook), `docs/MAINTAINERS.md` (this file), `VERSION`, `CHANGELOG.md`, `docs/VERSIONS.md`, `LICENSE`, `NOTICE.md`, `THIRD_PARTY_NOTICES.md`.

## Golden rules

- Do not commit models (`*.gguf`), drafters, compiled binaries, build dirs,
  server logs, `.team/`, credentials, or other secrets. `.team/` is ignored.
- Keep authored docs, generated visual scripts and README text pure ASCII with
  LF line endings. Do not reformat or "ASCII-fy" upstream source/tests
  unnecessarily; upstream UTF-8 strings/test data are intentional.
- Preserve upstream MIT notices. BeeFast additions are also under the MIT
  License in `LICENSE` (see `NOTICE.md` for attribution).
- Never claim unreached targets are reached (6,000 tok/s prefill milestone IS
  reached; stretch targets 6,500 prefill / 500 decode / 1M context are NOT
  reached yet), never invent benchmark numbers, and always state the
  rig/conditions when quoting results. Keep numbers consistent across
  `README.md`, `docs/RESULTS.md`, `docs/VERSIONS.md` and
  `assets/make_beefast_results.py`: prefill 6,055 tok/s (0.676 s 4K warm),
  decode 403.8 median / 422.1 peak tok/s, E[tau] 9.68, TTFT 121 ms,
  GPU0 +200 / GPU1 +200, V100S untested.
- Versioning: bump `VERSION`, update `scripts/beefast` fallback if needed,
  add a dated `CHANGELOG.md` section and a `docs/VERSIONS.md` row, then tag
  `vX.Y.Z` and publish a GitHub Release.
- All authored markdown links/images must resolve relatively. No "COMING SOON"
  text. No false V100S performance claims.
- Do not run GPU commands or benchmarks from documentation-only tasks.

## Safety rules (V100 / V100S rig)

- ECC stays on. Never disable ECC or ignore new corrected/uncorrected errors,
  retired pages, Xid events, or an UnderVolta `emergency.lock`.
- HBM clocks stay stock: V100 877.5 MHz, V100S ~1107 MHz. Never overclock HBM
  (especially GPU1, which has recovered pages in its history). Keep SM clocks
  stock; never lock V100S to 1380 MHz (V100S keeps its own boost ~1597 / base
  1245).
- Keep the 200 W cap on V100 (250 W stock for V100S), 85% chassis fan duty
  (cards are passive; Fintek F71889A on our test box), and the UnderVolta
  guard/deadman armed while serving or benchmarking.
- Undervolt offsets are per card and silicon-dependent. Our rig runs
  UnderVolta RAM-only VFE GPU0 +200 / GPU1 +200 after GPU1 failed a 300 s soak
  at +300; a fresh 300 s soak at GPU0 +200 / GPU1 +200 passed, and the pushed
  UnderVolta auto-calibration independently settled on the same +200/+200.
  New cards start at UnderVolta's uniform +100 floor; verify, run a 300 s hard
  soak, back off on any anomaly. Never raise offsets without re-verifying.
  V100S undervolting is untested.
- Do not run heavy GPU jobs while another benchmark/server is active. Stop
  competing services and check `nvidia-smi` health before timing runs.
- V100S 32GB is supported by the `sm_70` build but **untested**: no V100S
  performance/savings claims, validate clocks/power/PLE behavior yourself.
- Experimental software, no warranty; authors are not responsible for hardware
  damage or data loss. Validate outputs and check GPU health before trusting
  long runs.

## Build and test commands

On the test rig (Linux, CUDA 12.9 at `/usr/local/cuda-12.9/bin/nvcc`,
`/usr/bin/c++` GCC 13, Ninja, gold linker, Xeon without AVX2):

```bash
# Easy build + install
./install.sh                     # or: ./install.sh --skip-build / --jobs 2
bash scripts/bee-build.sh qwen4  # manual helper (BEE_JOBS=2 on 16 GB host)
cmake --preset bee-qwen4 && ninja -C build-qwen4 -j6 vx
BEE_PRESET=bee-qwen4 bash scripts/bee-rebuild.sh vx
./build-qwen4/vx --version

# Offline repository/CLI checks (safe, no GPU needed)
python3 tests/check_repo.py
bash tests/check_repo.sh
bash tests/test_cli.sh           # if present

# CLI smoke / dry runs (no GPU work)
./scripts/beefast --help
./scripts/beefast doctor --no-gpu
./scripts/beefast serve --dry-run
./scripts/beefast bench all --dry-run
```

`VX_QWEN4_ONLY=ON` (`bee-qwen4` preset) compiles the Qwen4 CUDA translation
units including Qwen4 ViT vision (`src/vision/vision_cuda.cu`) and stubs
unrelated backends; `vx gpu-kcheck` returns 2. `engine.cu` and
`engine_pf_gemm.cu` are the slowest TUs on the test Xeon. A changed CUDA file
rebuilds only that TU, the archive, and link. See `docs/BUILD.md`.

## Benchmark commands (manual/raw engine)

Common environment: `VX_CPU_ISA=scalar`, `VX_AUTO_VRAM_PLAN=0`,
`VX_ASSETS_DIR="$PWD/assets"`.

Decode (current headline 403.8 median / 422.1 peak tok/s):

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

Or simply: `beefast bench decode` / `beefast bench all`.

Prefill (current headline 6,055 tok/s, 0.676 s for 4,096 tokens, warm steady):
set `VX_PF_DENSE_ALL=1` for direct invocation, unset `VX_DRAFTER VX_DFLASH2_*`,
and run:

```bash
export VX_PF_DENSE_ALL=1
./build-qwen4/vx-prefill prefill /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf \
  --stages 0,1 --parallel tp_ep --mode default --kv f16 \
  --max-requests 1 --max-context 4097 --opt-in pf_hi \
  --prompts benchmarks/prompts/qwen4_35b/ctx_4k.tok \
  --bench 3 --stage-link p2p
```

Optional PLE keeper (locks ~11 GB host RAM; skip on memory-tight hosts):

```bash
gcc -O2 -Wall -Wextra -pthread -o ple-keeper tools/ple_keeper.c
./ple-keeper --path /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00002-of-00002.gguf \
  --status-file /run/beefast/ple.json --threads 8
# or: beefast keeper start|status|stop
```

Ignore cold run 1 (host page-in) for prefill; latest run uses warm steady
runs 2-3 (`--bench 3`); earlier 4-run baselines used runs 3-4. Decode GOLD mode excludes cold rep 0. Never silently
switch flags (`--stage-link host` decode vs `p2p` prefill, `VX_TP_HOST_FP16=0`,
`--no-relax`, etc.) when comparing numbers.

## Target status

- Prefill 6,000 tok/s milestone: **reached** (6,055 tok/s, 0.676 s); next stretch target 6,500 tok/s is **not reached** (93%).
- Prefill notes: P1 direct FP16 attention output + P3 RS+inject/HC norm fusion gave the measured win (default on; `VX_PF_ATTN_F16_OUT=0` / `VX_PF_FUSE_RS_NORM=0` disable); P2 fused VTQ gate+up+SiLU is fallback-only and did not run on the cuBLAS-default hot path. Plus WY2 GDN: 5,757 -> 5,907 -> 6,055 tok/s. Experimental P4 AG overlap / P5 2-head FA2 / P6 FFN overlap were slower and are not shipped. int8 P2P wire (`VX_PF_WIRE_I8=1`) was slower (5,210) and stays off; WY CH=64 was 5,866, keep CH=32.
- Decode target 500 tok/s: **not reached** (403.8 median / 422.1 peak, ~81%).
- Results are for one rig/card pair only; V100S is untested; see
  `docs/RESULTS.md` and `docs/BUILD.md` before changing anything.

## Docs/visual maintenance

- All repo artwork is pixel-art style (Press Start 2P, 4x nearest-neighbor
  upscale). `assets/beefast-banner.png`, `beefast-results.png`,
  `beefast-milestone.png`, `beefast-discord.png` and `architecture.png` are
  generated by `python3 assets/make_beefast_pixel.py` (needs Pillow; downloads
  the OFL-licensed Press Start 2P font if missing).
- Legacy smooth-style generators (`make_beefast_results.py`,
  `make_beefast_milestone.py`, `make_beefast_discord.py`,
  `make_beefast_architecture.py`) are kept for reference only.
- Keep README short and beginner-friendly; put detailed flags/methodology in
  `docs/`. Update all docs and visuals together when headline numbers or the
  CLI interface change.
