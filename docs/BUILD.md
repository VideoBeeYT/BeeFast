# Building BeeFast

## Easiest path: `./install.sh` + `beefast`

For normal use you do not need to run CMake by hand. From the repository root:

```bash
./install.sh
beefast fetch
beefast doctor
beefast serve        # or: beefast bench all
```

`./install.sh` builds the recommended `bee-qwen4` binary (`build-qwen4/vx`)
and the PLE keeper (unless `--no-keeper`), installs the `beefast` CLI to
`~/.local/bin/beefast` (or `--prefix DIR` / `--system`), and writes
`~/.config/beefast/config`. Options: `--help`, `--prefix DIR`, `--system`,
`--no-keeper`, `--skip-build`, `--model-dir DIR`, `--drafter-dir DIR`,
`--port N`, `--ctx N`, `--jobs N`, `--yes`. See
[QUICKSTART.md](QUICKSTART.md) for the complete beginner walkthrough.

The rest of this document covers what `./install.sh` builds, the presets, the
Qwen4-only cuts, PLE keeper details and manual/advanced builds. It is based on
the server build notes for the minimal Qwen4 V100 build (`bee-qwen4`) and the
general Volta presets.

## Test environment

| Item | Value on the test rig |
| --- | --- |
| OS | Ubuntu 24.04 x86_64 |
| GPU | 2x Tesla V100-PCIE-16GB (`sm_70`); V100S 32GB is `sm_70` too but untested |
| CPU | Intel Xeon E5-1650, 6 cores / 12 threads, no AVX2 |
| RAM | 16 GB host RAM |
| CUDA | CUDA 12.9 at `/usr/local/cuda-12.9/bin/nvcc` |
| Host compiler | `/usr/bin/c++` (GCC 13) |
| Linker | GNU gold (`-fuse-ld=gold`) |
| Build tool | CMake 3.25+ with Ninja; Python 3 for helper scripts |
| Driver | 580.x branch (580.196.07 on the test rig) |

The presets in `CMakePresets.json` use absolute paths for the CUDA compiler
and host compiler (`/usr/local/cuda-12.9/bin/nvcc`, `/usr/bin/c++`). If your
machine uses different paths, override them on the configure command line or
edit a local copy of the preset. Runtime must use `VX_CPU_ISA=scalar` on this
Xeon because it has no AVX2.

## Presets

| Preset | Build dir | What it builds |
| --- | --- | --- |
| `bee` | `build-bee` | Full Volta `sm_70` Release build (`vx` and supporting targets), all upstream model families. |
| `bee-lean` | `build-bee-lean` | MoE-focused subset: disables dense/AXD, DeepSeek-V4.1 and Hy4 (`CX_MODEL_SCOPE=moe`, `CX_ENABLE_DS41=OFF`, `CX_ENABLE_HY4=OFF`). |
| `bee-qwen4` | `build-qwen4` | Minimal Qwen4 VTQ/MoE build (`VX_QWEN4_ONLY=ON`). Recommended for BeeFast. |

All presets use `CMAKE_BUILD_TYPE=Release`, `VX_CUDA=ON`, `VX_CUDA_ARCH=70-real`,
`VX_KV_MODE=f16`, multicall enabled, fatbin compression enabled, and no
warnings-as-errors (`VX_WERROR=OFF`) on the fork presets.

## Recommended manual build: minimal Qwen4 binary

`./install.sh` runs this for you; the manual equivalent is:

```bash
cmake --preset bee-qwen4
ninja -C build-qwen4 -j6 vx
```

or with the helper script:

```bash
bash scripts/bee-build.sh qwen4
```

The helper checks that `/usr/local/cuda-12.9/bin/nvcc`, `ninja` and `cmake`
exist. `BEE_JOBS` sets parallelism (default 4); if free RAM drops below about
2.5 GB the script automatically drops to 2 jobs. The test rig used `-j6` for
the Qwen4 build.

The build produces `build-qwen4/vx` (about 66-68 MB on the test rig) and the
multicall symlinks `vx-serve`, `vx-prefill`, `vx-spec`, and `vx-tier`.
Quick checks:

```bash
./build-qwen4/vx --version
./build-qwen4/vx inspect /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf
```

On a successful inspect, the model line starts with `qwen4exp: 40 layers`
and the binding reports 912 tensors with 0 unknown and 0 missing.

### Build time expectations

- The Qwen4-only build is small in CUDA surface area: about 15 CUDA
  translation units plus host code. On the test Xeon, the compile itself was
  roughly 14 minutes when most host objects were reused from an earlier build.
- `engine_pf_gemm.cu` is the slowest translation unit (about 11 minutes on
  that Xeon under contention). `engine_dense_gemv_inject.cu` and its
  `ss4`/`combine`/`store` siblings, `engine_hc3_expert.cu`, `engine_s1_gemv.cu`,
  and `engine_dense_expert.cu` take roughly 2-7 minutes each.
- A cold build from an empty build directory compiles every host and CUDA
  object, so allow considerably longer (tens of minutes to over an hour on
  this CPU) and keep at least a few GB of free disk.
- Incremental host-only edits relink in a few seconds. A changed CUDA file
  only rebuilds that translation unit, the archive, and the link.
- `scripts/bee-rebuild.sh vx` (with `BEE_PRESET=bee-qwen4`) or
  `ninja -C build-qwen4 -j6 vx` are the normal incremental commands.
- `bash scripts/bee-ccache.sh enable` wires in ccache only if it is installed;
  nothing is installed automatically.

## What `VX_QWEN4_ONLY=ON` changes

`VX_QWEN4_ONLY` is an option in `CMakeLists.txt` used by the `bee-qwen4`
preset. It keeps the ABI settings of the full build but removes unrelated
backends:

- Excluded CUDA sources: Mistral 5, Gemma 4, dense/AXD, DeepSeek-V4.1,
  Hy4, `qwen4_fitq2_engine.cu`, and `engine_kcheck.cu`.
- Excluded host libraries: `vxdense_host`, `vxds_host`, and `vxhy4_host`
  (placeholders are created so unused test fixture targets still configure).
- Link-level stubs in `src/qwen4_only_stubs.cpp` and
  `src/qwen4_only_kcheck_stub.cu`: excluded model backends fail loudly if
  called; `vx gpu-kcheck` returns exit code 2.
- Kept real: Qwen4 GGUF/VTQ loading, the Qwen4 GPU engine including
  `engine_s1_gemv`, `engine_dense_gemv_*`, `engine_hc3_expert`,
  `engine_dense_expert`, `engine_pf_gemm`, TP-EP prefill (`tpep_pf_ops`),
  DFlash2/MTP/speculative decoding, PLE/tier/offload host code, HTTP serve,
  and **Qwen4 ViT vision CUDA** (`src/vision/vision_cuda.cu`, with raw-mmproj
  streaming/resident weights and `VX_VISION_WEIGHTS`).

Consequences: in the `bee-qwen4` build, only Qwen4-family models are usable;
Qwen4 image input via `--mmproj` is available (Gemma 4 / Mistral 5 vision
remains excluded); `vx gpu-kcheck` is not available. Build the `bee` preset if
you need the other backends.

## Optional: PLE page-cache keeper

On 16 GB cards the 11.52 GB PLE shard cannot stay in VRAM. The optional
helper in `tools/ple_keeper.c` maps shard 2 read-only, warms every page, and
calls `mlock()` so the table stays in host RAM across engine restarts.

```bash
gcc -O2 -Wall -Wextra -pthread -o ple-keeper tools/ple_keeper.c

# Show current residency without warming or locking:
./ple-keeper --path /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00002-of-00002.gguf --check

# Warm, lock, and stay running (needs memlock allowance, e.g. root or
# LimitMEMLOCK=12G in a systemd unit; warm took ~26 s, lock ~0.8 s on the rig):
./ple-keeper --path /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00002-of-00002.gguf \
  --status-file /run/beefast/ple.json --threads 8

# One-shot warm and lock, then exit:
./ple-keeper --path /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00002-of-00002.gguf --once
```

Options: `--path`, `--status-file`, `--threads N` (1-32), `--once`, `--check`,
`--no-mlock`, `--min-size BYTES` (default requires at least 10 GiB). The PLE
keeper is a benchmark aid, not required to build or start BeeFast. It locks
about 11 GB of host RAM, which is most of a 16 GB machine; do not run it next
to other large processes, and skip it (`--no-mlock` or no keeper) if memory is
tight. See `tools/README.md`.

## Model files

The benchmarked model is `Swift-Qwen4-35B-A3B-VTQ-4.0bpw` (VTQ 1.1):

- Shard 1 (core): `...-00001-of-00002.gguf`, 17,948,156,768 bytes, SHA256
  begins `9b786860`.
- Shard 2 (PLE / ngram): `...-00002-of-00002.gguf`, 11,520,258,272 bytes,
  SHA256 begins `7cac1c77`.
- Both shards sit in one directory; pass the shard-1 path to `vx`.
- The drafter is a separate DFlash2-B16 directory containing the draft model
  and `qwen4_ko_vocab64k_ids.txt`.
- `VX_ASSETS_DIR` must point at this repository's `assets/` directory (or an
  installed copy) so `qwen4_popularity.txt` and the Qwen4 vocabulary lists are
  found.

The model and drafter are not included in this repository. Get them with
`beefast fetch`, or place your own copies locally and run
`beefast config --model-dir /path/to/model --drafter-dir /path/to/dflash2_qwen4 --write`
(`beefast config --show-paths` shows the active paths). `beefast doctor` checks
that the model, PLE shard, drafter vocab and assets are present. Check the
model/drafter authors' licenses before downloading or redistributing weights.

## Runtime environment used for benchmarks

Common:

```bash
export VX_CPU_ISA=scalar
export VX_AUTO_VRAM_PLAN=0
export VX_MMAP_PREFETCH=0
export VX_ASSETS_DIR=/path/to/BeeFast/assets
```

Decode (`vx bench`):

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
```

Prefill (`vx-prefill prefill`):

```bash
export VX_PF_MOE_ZEROSYNC=0
export VX_PF_FA2_DENSE=1
export VX_PF_FA2_SPARSE=1
export VX_TP_P2P_SKIP_PRECHECK=1
export VX_PF_TIMES=1
export VX_TP_HOST_CPU_REDUCE=0
```

`VX_CPU_ISA=scalar` is required on this Xeon; AVX2 code would fault on it.
Do not enable CUDA graphs on this fork's multi-GPU path unless you have
verified them for your exact build. `VX_PF_DEBUG_MOE=1` exists as a temporary
diagnostic for the cuBLAS MoE path and is not needed for normal runs.

Prefill can spread the cuBLAS products of the experts over several CUDA
streams at once; `VX_PF_FITQ_GEMM_STREAMS` holds that count as a whole
number from 1 to 4. The default is 4, so no export is needed for normal
runs; the value 1 runs them one after the other on one stream, as
version 0.3.2 did. Every extra stream has its own cuBLAS handle and its
own workspace of at most 4 MiB on each card.

Prefill on two cards over the direct link reads a pass in two halves that
take turns. While the rows of one half travel between the cards, the card
computes the other half. The halves need `--stage-link p2p` and `--opt-in
pf_hi`, and `beefast bench prefill` sets both by itself. They are used when
the pass holds one prompt and 2048 to 4096 rows. The link option defaults
to `--stage-link auto`; on cards that permit it, the engine selects
`--stage-link p2p`, so the two halves still work, but `--opt-in pf_hi`
remains required. If at least 7 GiB of card memory is free, a pass may
exceed 4096 rows, and such passes are not handled in two halves;
`VX_PF_TPEP_CHUNK=4096` limits every pass to a maximum of 4096 rows. Every
other pass runs in one piece, as version 0.3.2 did, and on systems other
than Linux every pass does. `pass_in_halves` in `src/prefill/pf_engine.cuh`
holds the full list of conditions. `VX_PF_HALVES_MIN_ROWS` sets another
smallest number of rows, never below 512. A pass in halves also has a
shorter exchange of rows at its start and at its end. The value 0 for
`VX_PF_HALVES` switches the halves and the shorter exchange off. The log
gets one line on the transfers of every run, and it says how many passes
were halved. No export is needed for normal runs.

`vx-prefill prefill` with `--logits-out NAME` writes the logits of every
row, one file for each prompt; the first file is `NAME.0.f32`. With
`--kl-ref FILE` it compares them with such a file. Both options now also
work on two cards (TP-EP). The comparison prints `FAIL` when the number of
rows differs or when the mean KL is above `0.001`. On two cards
`VX_PF_LOGITS_LAST=1` keeps only the last row of a prompt, so both files
of a comparison need the same setting.

A pass that is read in halves can unpack the expert weights of the
coming layer ahead of time. It runs on a second CUDA stream, while
the card computes on. The step needs no memory of its own. It uses
the two buffers of the products while they are idle. It is used only
when the separate buffer for the down weights exists, which the engine
makes when about 3 GiB of card memory beyond its size are free.
Before the weights are used, the addresses of the experts are compared.
If anything differs, they are unpacked at the usual moment. The value 0
for `VX_PF_HALVES_AHEAD` switches this step off and leaves the halves
on. With `VX_PF_HALVES` at 0 it is off too. No export is needed for
normal runs.

## Serving

The supported easy path is the installed CLI:

```bash
beefast serve                       # default http://127.0.0.1:8094/v1, ctx 262144 (256K)
beefast serve --port 8094 --ctx 8192 --host 127.0.0.1
beefast stop
beefast logs all --lines 100
```

`beefast serve` sets the required V100/BeeFast environment, model/drafter,
assets and keeper state automatically from `~/.config/beefast/config`.
Flags: `--ctx N`, `--port N`, `--host ADDR`, `--no-drafter`, `--no-keeper`,
`--extra-args "..."`, `--dry-run` (see `beefast serve --help`). Keep the
localhost binding unless you intentionally expose the API behind a firewall.

Raw engine fallback (advanced; check `./build-qwen4/vx serve --help` and
`docs/CLI_AND_ENV.md` for the full flag list):

```bash
VX_CPU_ISA=scalar VX_AUTO_VRAM_PLAN=0 VX_ASSETS_DIR="$PWD/assets" \
./build-qwen4/vx serve /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf \
  --stages 0,1 --parallel tp_ep --slots 1 --ctx 65536 --no-relax \
  --host 127.0.0.1 --port 8094
```

Serving was not the focus of the published benchmark numbers; see
[RESULTS.md](RESULTS.md) for benchmark methodology.

## Triage

- `vx --version` should print `VoltaXceed 1.1.0` (the fork keeps the upstream
  brand string) with compiled SMs including `70-real` and CUDA 12.9.
- Configure errors about missing `gold` or `cuda-12.9`: install binutils gold
  and CUDA 12.9, or override the compiler paths in the preset.
- If the build is killed by the OOM killer on a 16 GB host, lower jobs
  (`ninja -C build-qwen4 -j2 vx` or `BEE_JOBS=2`).
- If PLE warm-up is slow on every run, check whether the PLE keeper is active
  and whether `mincore` reports the shard as resident.
