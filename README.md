# BeeFast

**Experimental VoltaXceed v1.1.0 fork for fast Qwen4-35B-A3B inference on
2x Tesla V100-PCIE-16GB (sm_70).**

BeeFast is a focused, local performance fork of
[VoltaXceed v1.1.0](https://github.com/wjsghk7664/VoltaXceed) (from
[CUDAXceed v1.1.0](https://github.com/wjsghk7664/CUDAXceed)). It targets one
specific setup: `Swift-Qwen4-35B-A3B` in the VTQ 1.1 4.0 bpw format on a
two-card V100-16GB machine with a scalar (no-AVX2) Xeon host. It is not a
general-purpose replacement for upstream yet.

![BeeFast results on 2x Tesla V100-16GB](assets/beefast-results.png)

## Results (latest, one test rig)

| Workload | BeeFast result | Previous run | Target | Notes |
| --- | ---: | ---: | ---: | --- |
| Prefill, 4,096-token prompt | **4,895 tok/s** (0.836 s) | 4,513 tok/s | 6,000 tok/s | Warm steady runs 2-3: 0.836 s; FP16 attention RS + HC/glue FP16 path. About 82% of target. |
| Decode, code prompt, 256 tokens | **403.8 tok/s median / 422.1 tok/s peak** | 392.5 / 396.1 | 500 tok/s | 3 measured reps, `T=0`, `--no-relax`, DFlash2-B16 drafter, PLE-keeper resident. About 81% median of target. |
| Decode speculation | `E[tau] = 9.68` (765 tokens / 79 windows) | `E[tau] = 9.44` | - | Mean accepted window length. |
| Decode latency | TTFT 121 ms | TTFT 121 ms | - | First token after prefill of the 256-token request. |

Honest status:

- The targets of **6,000 tok/s prefill** and **500 tok/s decode** are **not
  yet reached** on this rig.
- Decode median/peak exclude the first, cold repetition (310.3 tok/s in the
  JSON log); the benchmark counts the best 3 of 4 runs under `--each-item`.
- These numbers come from **one rig and one pair of cards**. Expect different
  results on other V100 cards, hosts, drivers, cooling, or model revisions.
- This is an experimental personal fork. Treat every number as a data point,
  not a guarantee.

Detailed tables, exact commands, log excerpts, and future targets are in
[`docs/RESULTS.md`](docs/RESULTS.md).

## Test rig

| Part | Details |
| --- | --- |
| GPUs | 2x Tesla V100-PCIE-16GB, `sm_70`, PCIe Gen3 x16, 16 GB HBM2 each |
| Host CPU | Intel Xeon E5-1650, 6 cores / 12 threads, no AVX2 (`VX_CPU_ISA=scalar`) |
| Host RAM | 16 GB total; the 11.52 GB PLE shard is page-cache mapped, not loaded into VRAM |
| Clocks / power | SM 1380 MHz, HBM 877.5 MHz stock, 200 W cap per card, ECC on |
| Cooling | 85% PWM chassis fans through a Fintek F71889A controller (V100 cards are passive) |
| Undervolt | UnderVolta RAM-only VFE curve per-card offsets: GPU0 +200 / GPU1 +100 (GPU1 +300 failed a sustained soak); 300 s soak at +200/+100 passed |
| Guard | ECC/page-retirement watcher and deadman armed during runs |
| Model | Swift-Qwen4-35B-A3B, VTQ 1.1 4.0 bpw (17.95 GB core shard + 11.52 GB PLE shard) |
| Drafter | DFlash2-B16 (KO) with 64K draft vocabulary, block size 16 |
| Runtime | Context 4096, F16 KV cache, PLE mapped from shard 2 and kept resident, no relaxation |

## What is BeeFast?

BeeFast keeps the VoltaXceed codebase and CLI, then adds V100-specific
optimizations for the Qwen4 VTQ path:

- **Qwen4-only minimal build.** The `bee-qwen4` CMake preset
  (`VX_QWEN4_ONLY=ON`) strips unrelated model backends and stubs them at link
  time. Only about 15 CUDA translation units are built, and only the `vx`
  target is needed. The full `bee` and MoE-only `bee-lean` presets remain.
- **Faster VTQ decode.** VTQ QP arena loading is enabled by default
  (`VX_VTQ_QP=1`), with a Volta VTQ direct decode bridge
  (`VX_VOLTA_VTQ_DIRECT=1`), a fused hc3 VTQ expert path, GDN norm fusion
  (`VX_GDN_FUSE_NORM=1`), and QSA all-fuse (`VX_QSA_ALL_FUSE=1`).
- **Faster prefill.** Volta FlashAttention-2 dense and sparse kernels
  (`VX_PF_FA2_DENSE=1`, `VX_PF_FA2_SPARSE=1`), a cuBLAS grouped VTQ MoE
  prefill port, TP-EP 2 with a P2P stage link (`--stage-link p2p`), and
  `--opt-in pf_hi`.
- **Host-mapped PLE.** On 16 GB cards the 11.52 GB per-layer-embedding table
  cannot live in VRAM. BeeFast maps it from shard 2 and the optional
  [`tools/ple_keeper.c`](tools/ple_keeper.c) helper warms and `mlock`s it in
  host page cache so it stays resident across runs.
- **Startup and link tuning.** PCIe peer probing avoids P2P when it is slower
  than the host mailbox, `VX_MMAP_PREFETCH=0` stops competing background
  reads, and optional phase timing (`VX_DECODE_PHASES=1`) helps profile each
  window.
- **DFlash2-B16 defaults.** Suffix-drafter takeover defaults and the B16
  draft vocabulary path used for the decode result.

See [`docs/BUILD.md`](docs/BUILD.md) for build details and
[`docs/RESULTS.md`](docs/RESULTS.md) for the benchmark environment.

## Quick start

Requirements: Linux x86_64, CUDA 12.9 (`/usr/local/cuda-12.9`), CMake 3.24+,
Ninja, GCC/G++ 13, GNU gold linker, Python 3, and a recent NVIDIA driver.
A 2x V100-16GB machine is strongly recommended; the full `bee` preset also
targets other model families, but this fork is tuned only for the setup above.

```bash
# Build the minimal Qwen4-only binary (recommended for BeeFast)
cmake --preset bee-qwen4
ninja -C build-qwen4 -j6 vx

# Or let the helper script configure and build for you:
# bash scripts/bee-build.sh qwen4
```

The build produces `build-qwen4/vx` plus multicall links `vx-serve`,
`vx-prefill`, `vx-spec`, and `vx-tier`. Check it with `./build-qwen4/vx --version`.

For a full upstream-style build use `cmake --preset bee` and
`ninja -C build-bee -j4 vx`. Builds are long on this Xeon (the full preset is
much larger than `bee-qwen4`), so read [`docs/BUILD.md`](docs/BUILD.md) before
starting a cold build.

Minimal decode benchmark example (edit the model and drafter paths):

```bash
export VX_CPU_ISA=scalar
export VX_AUTO_VRAM_PLAN=0
export VX_TP_HOST_FP16=0
export VX_ASSETS_DIR="$PWD/assets"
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
  --stages 0,1 --parallel tp_ep --stage-link host --out decode.json
```

Prefill benchmarking uses `vx-prefill` with `--stage-link p2p` and
`--opt-in pf_hi`; the exact commands and environment are in
[`docs/RESULTS.md`](docs/RESULTS.md) and [`docs/BUILD.md`](docs/BUILD.md).
The PLE keeper is optional; see [`tools/README.md`](tools/README.md).

## Documentation

- [`docs/BUILD.md`](docs/BUILD.md) - build presets, V100 `sm_70` notes, helper
  scripts, Qwen4-only stubs, PLE keeper, and runtime setup.
- [`docs/RESULTS.md`](docs/RESULTS.md) - latest prefill and decode runs,
  benchmark protocol, flags, caveats, earlier results, and future targets.
- [`docs/CLI_AND_ENV.md`](docs/CLI_AND_ENV.md) - upstream CLI and environment
  variable reference (ASCII-normalized copy).
- [`docs/PRECISION_MODES.md`](docs/PRECISION_MODES.md) - upstream precision
  and VRAM planning modes (ASCII-normalized copy).
- [`AGENTS.md`](AGENTS.md) - contributor/agent notes: layout, commands,
  benchmark flags, and safety rules.
- [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
  [`NOTICE.md`](NOTICE.md) - attribution and license scope.
- [`assets/make_beefast_results.py`](assets/make_beefast_results.py) - script
  that regenerates the results image.

## Safety and compatibility

- **Experimental fork.** Only the Qwen4/VTQ path is tuned and tested here.
  In the `bee-qwen4` build, unrelated models (Mistral 5, Gemma 4, dense/AXD,
  DeepSeek-V4.1, Hy4, vision CUDA, FITQ2 engine, `gpu-kcheck`) are excluded
  or stubbed. Use `--vision off` for serving.
- **Keep HBM stock.** Never overclock HBM on these cards, especially GPU1.
  The test rig keeps HBM at 877.5 MHz and SM at 1380 MHz.
- **Keep ECC on.** ECC, retired-page checks, the 200 W cap, and the
  guard/deadman belong on every run. Do not disable them to chase a score.
- **Undervolt is separate and card-specific.** The reference rig now runs
  GPU0 +200 / GPU1 +100 VFE offsets from UnderVolta after GPU1 failed a
  sustained soak at +300. Undervolting mistakes can cause silent wrong
  results. Start at the uniform +100 floor, verify outputs, run a 300 s hard
  soak, and back off on any anomaly. See
  [UnderVolta](https://github.com/VideoBeeYT/UnderVolta).
- **V100S compatibility (untested).** The build targets Volta `sm_70`, so it
  is also expected to run on Tesla V100S PCIe 32GB (same GV100 ISA, higher
  clocks, HBM2e, 250 W TDP). No V100S tuning or validation has been done;
  clock, power, and PLE placement behavior will differ.
- **16 GB host RAM is tight.** The PLE keeper locks about 11 GB of host
  memory; do not run it alongside another large memory user. If memory is
  tight, skip the keeper (`--no-mlock` or no keeper) and accept slower
  warm-up.
- **No warranty.** This is research/enthusiast software. Validate outputs
  and check GPU health before trusting long runs.

## Credits and license

- Upstream: [VoltaXceed](https://github.com/wjsghk7664/VoltaXceed) and
  [CUDAXceed](https://github.com/wjsghk7664/CUDAXceed) by wjsghk7664 (MIT).
- Companion project: [UnderVolta](https://github.com/VideoBeeYT/UnderVolta)
  for V100 VFE undervolting and the guard/deadman.
- Third-party components: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
  (httplib, nlohmann/json, minja, stb, llama.cpp/ggml, Strata, BASALT,
  sparkDash prompts, FITQ, and others).
- License: upstream code remains MIT (Part 1 of [`LICENSE`](LICENSE)).
  Original BeeFast additions are under the BeeFast Fork License - MIT terms
  plus the Anthropic/Claude exclusion used by UnderVolta (Part 2 of
  [`LICENSE`](LICENSE)). See [`NOTICE.md`](NOTICE.md) for scope.
