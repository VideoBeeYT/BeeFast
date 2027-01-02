# BeeFast Benchmark Results

Snapshot date: 2027-01-02 (vision added; earlier numbers from 2026-12-29). All numbers below were measured on the single test
rig described here; they have not been independently reproduced. Results vary
with cards, host, drivers, cooling, ambient, model revisions and flags.

## Headline (current)

| Metric | Result | Target | Status |
| --- | ---: | ---: | --- |
| Prefill, 4,096-token prompt (warm steady) | **8,148 tok/s** in 0.503 s at 200 W (8,213 at 250 W) | 6,500 tok/s (stretch) | **6,500 target smashed - 125%** (PR #2, v0.4.0) |
| Decode, code prompt, 256 tokens, greedy T=0 | **403.8 tok/s median / 422.1 tok/s peak** | 500 tok/s | 81% median / 84% peak, **not reached** |
| Speculation efficiency | E[tau] 9.68 (765 tokens / 79 windows) | - | mean accepted window length |
| Decode TTFT | 121 ms | - | first token after prompt prefill |
| Vision, Qwen4 BF16/F32 mmproj on CUDA (v0.5.0) | **0.51 s encode / 1.09 s wall** (480 tok); **2.20 s encode / 2.68 s wall** (1024 tok, warm resident) | <1 s overall | 480-token image under 1 s; 1024-token still above target; first image +5.84 s for resident cache |

**v0.4.0 community results (PR #2 / PR #5; not re-run on this reference rig yet):**
- P2P fast prefill (PR #2): **8,148 tok/s at 200 W**, **8,213 tok/s at 250 W** on a 4,096-token prompt (+24-36% across 2K-46K; previous v0.3.0: 6,055 tok/s in 0.676 s). Method: four CUDA expert streams, two-half reads, unpack-ahead.
- One-server direct-link bulk push (PR #5): 4-slot test reading 16,000 tokens **4.2x faster (910 -> 3,796 tok/s)**; writers ~236-328 tok/s depending setup; cached first token 30.4 -> 24.7 ms.
- Repeatable T=0 drafting (PR #4): `VX_STEADY_DRAFT=1` gives identical repeated answers (16/16 across 4 starts) at ~5.5% median cost (opt-in).
- Drawn draft words (PR #9, opt-in `VX_DFLASH2_DRAW=0.5`): on the contributor rig (2x V100-PCIE-16GB, 250 W cap, 1,380 MHz, `VX_TP_PUSH_SPLIT=1 VX_TP_PUSH_PACK=1`, `--no-reuse --no-relax --stage-link p2p --opt-in pf_hi`, 1 slot, `vx bench`), mean of two starts: thinking prompts 157.1 -> 176.7 tok/s, easy coding 379.7 -> 399.4 tok/s first ask and 400.9 -> 428.2 tok/s asked again (two equal starts differ by up to 3.6 %). Not re-run on this reference rig yet.

The original **6,000 tok/s prefill milestone is reached** (6,055 tok/s in
0.676 s). The next stretch targets - 6,500 tok/s prefill, 500 tok/s decode and
1M context - are **not yet reached**. BeeFast is under active development;
treat every number as one data point on one rig, not a guarantee. Version
history and progress: [docs/VERSIONS.md](VERSIONS.md).

## Vision (Qwen4 mmproj CUDA)

Measured on 2027-01-02 with the v0.5.0 build (`origin/main` `1469cdb` plus the
nvcc cast fix), `mmproj-BF16.gguf` (902.8 MB BF16/F32, 27-layer ViT, 27L
Qwen3-VL merger), `--vision-max-tokens 1024`, `VX_VISION_WEIGHTS=auto`
(resident selected: 847.5 MiB FP16 cache, 138.6 MiB pooled workspace, 0.0 MiB
streaming slots), greedy T=0, thinking off, server on port 8094. Images were
synthetic 1024x1024, 1024x768 and 768x640 screenshots plus
`/home/gabriels/hard-gui-test.png`; all visible labels were read exactly.

| Image / grid | Vision tokens | Warm CUDA encode | Preprocess | Vision log total | HTTP wall (encode + LLM) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 768x640 -> 48x40 | 480 | 509.9 ms | 30.6 ms | 544.4 ms | 1.086 s |
| 1024x768 -> 64x48 | 768 | 1,267.8 ms | 38.0 ms | 1,310.2 ms | 2.000 s |
| 1024x1024 -> 64x64 | 1024 | 2,199.1 ms | 56.0 ms | 2,260.5 ms | 2.682 s |

- First 1024-token image (cold resident load): **8,220.8 ms** total, of which
  **5,835.5 ms** was reading/converting the resident cache; warm encode was
  **8,092.4 ms** on that first image, then 2,199.1 ms on a fresh warm image.
- Quality path: the raw BF16/F32 mmproj is mmap-read directly (no 0.9 GB host
  heap copy) and never quantized. BF16 linears become FP16 for Tensor Core GEMMs
  with FP32 accumulation; norms, biases, position embeddings and attention stay
  FP32; `v.patch_embd.weight` and `.1` run as two separate FP16 GEMMs summed in
  FP32. `VX_VISION_GELU=auto` selects tanh for FFN (`clip.use_gelu`) and erf
  for the merger.
- The <1 s overall target is met for the 480-token image, **not yet** for
  768/1024-token images; the 1024-token warm path still needs optimization.
  GPU ECC corrected/uncorrected stayed 0/0 and retired pages pending = No
  after the run.

## Context support

- **256K context verified on 2x V100-16GB**: `vx serve --ctx 262144 --kv f16` reports `max_context=262144`, `KV-BUDGET kv_total=4.40 GB`, VRAM use ~12.1 GB (GPU0) / ~13.4 GB (GPU1) after load, and a short request completed. Default `beefast serve` context is 262144; speed benchmarks below use 4096 tokens so numbers stay comparable. `--ctx` accepts 256..1048576 (model supports 1M).

## Test rig

| Component | Details |
| --- | --- |
| GPUs | 2x Tesla V100-PCIE-16GB, `sm_70`, PCIe Gen3 x16, 16 GB HBM2 each, 80 SMs |
| Host CPU | Intel Xeon E5-1650, 6 cores / 12 threads, no AVX2; `VX_CPU_ISA=scalar` |
| Host RAM | 16 GB (16.7 GB reported); about 2.4-2.8 GB free while the engine runs |
| GPU clocks | SM 1380 MHz (max), HBM 877.5 MHz stock; never overclocked |
| Power / ECC | 200 W cap per GPU, ECC on, retired pages 0/0, guard and deadman armed |
| Cooling | 85% PWM chassis fans through Fintek F71889A; V100 cards are passive |
| Undervolt | UnderVolta RAM-only VFE per-card offsets GPU0 +200 / GPU1 +200; fresh 300 s soak at these offsets passed |
| Driver / CUDA | NVIDIA 580.196.07 / CUDA 12.9, `sm_70` target |
| Build | `build-qwen4/vx` from the `bee-qwen4` preset, compiled on the rig |

The undervolt offsets are specific to these two cards: GPU1 failed a 300 s
soak at +300 (Xid 172/48/13); the reference rig now runs GPU0 +200 / GPU1 +200
and passed a fresh 300 s soak (STRESS OK, 0 ECC/Xid/memory errors, hashes
identical, max_temp 65.0 C, max_power 191.9 W; the guard's 65 C warm tier
temporarily capped power to 130 W during the artificial hard soak). The pushed
UnderVolta auto-calibration independently settled on the same +200/+200
offsets and passed its own 300 s soak. A matching vBIOS does not make an offset
safe on another card; start at UnderVolta's uniform +100 floor and verify/soak
before trusting an offset.

## Model, drafter, and runtime

- Model: `Swift-Qwen4-35B-A3B`, VTQ 1.1, 4.0 bpw.
  - Shard 1 (core): 17,948,156,768 bytes, SHA256 prefix `9b786860`.
  - Shard 2 (PLE): 11,520,258,272 bytes, SHA256 prefix `7cac1c77`.
- Drafter: `dflash2_qwen4` (DFlash2-B16 KO), ~790 MB class, draft vocabulary
  `qwen4_ko_vocab64k_ids.txt`, block size 16.
- Placement: TP-EP 2 (`--stages 0,1 --parallel tp_ep`), one slot, context
  4096, F16 KV cache, PLE mapped from shard 2 (`--ple-map`).
- PLE residency: the 11.52 GB table lives in host page cache, not VRAM.
  The PLE keeper warmed 11,520,258,272 bytes in 25.86 s (100% resident) and
  locked it with `mlock` in 0.761 s. During the decode run the engine logged
  "PLE rows from the mapped file (auto RAM-resident: 11.52 GB table in page
  cache, 2.4 GB available RAM)".
- Precision/relaxation: `--no-relax` (strict lossless verification), greedy
  `T=0`, `--no-think`, `--no-reuse`.

Common runtime environment for both benchmarks:

```bash
export VX_CPU_ISA=scalar
export VX_AUTO_VRAM_PLAN=0
export VX_ASSETS_DIR=/path/to/BeeFast/assets
```

## Methodology

- **Prefill:** 4,096-token prompt (`benchmarks/prompts/qwen4_35b/ctx_4k.tok`,
  md5 `3149c92809b6f127dc362c74a9a85117`), `--bench 3` for the latest run
  (earlier baseline used `--bench 4`). Run 1 includes cold page-in; the
  published figure uses warm steady runs 2-3 at 0.676 s (earlier 5,907 tok/s /
  0.693 s run and 4,513 tok/s baseline are kept below as history).
- **Decode:** single-stream code prompt
  `benchmarks/prompts/qwen4_35b/sparkdash/code_c1.json`
  (`sd_code_binary_search`, 256 generated tokens), `--each-item --n 1
  --reps 4`. The first cold repetition is excluded (for example 310 tok/s);
  the benchmark reports the best 3 measured repetitions (GOLD mode).
- **Honesty rules:** never mix flag sets between numbers. Decode uses
  `--stage-link host`; prefill uses `--stage-link p2p` + `--opt-in pf_hi` and
  unsets drafter env vars. `VX_TP_HOST_FP16=0` and `--no-relax` are used in
  both. Targets are not claimed as reached.

## Prefill: 6,055 tok/s at 4K (0.676 s; 6,000 milestone reached)

Command (equivalent direct invocation; unset any inherited drafter variables):

```bash
export VX_CPU_ISA=scalar
export VX_AUTO_VRAM_PLAN=0
export VX_ASSETS_DIR=/path/to/BeeFast/assets
export VX_TP_HOST_FP16=0
export VX_PF_MOE_ZEROSYNC=0
export VX_PF_FA2_DENSE=1
export VX_PF_DENSE_ALL=1
export VX_PF_FA2_SPARSE=1
export VX_TP_P2P_SKIP_PRECHECK=1
export VX_PF_TIMES=1
export VX_TP_HOST_CPU_REDUCE=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
unset VX_DRAFTER VX_DFLASH2_MODEL VX_DFLASH2_VOCAB VX_DFLASH2_BLOCK 2>/dev/null || true

./build-qwen4/vx-prefill prefill /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf \
  --stages 0,1 --parallel tp_ep --mode default --kv f16 \
  --max-requests 1 --max-context 4097 \
  --opt-in pf_hi \
  --prompts benchmarks/prompts/qwen4_35b/ctx_4k.tok \
  --bench 3 --stage-link p2p
```

Latest run: **6,055 tok/s** (0.676 s for 4,096 tokens) with:
- **P1** direct FP16 attention output GEMM (skips FP32 output + `pack_ybuf`),
- **P3** fused RS+inject with next-layer HC norm (one hyper pass),
- P2 fused VTQ gate+up+SiLU is included for the non-cuBLAS fallback path but
  does not run on the current cuBLAS-default hot path; measured gain was P1+P3.
- Volta two-stage WY GDN, FP16 P2P wire, dense-all Volta FA2, cuBLAS VTQ MoE.

Next token remained `23683`; 0 failures. The 5,907 tok/s (0.693 s) step added
Volta WY2 GDN (`pf_gdn_wy2_volta.cuh`, default on; `VX_PF_GDN_WY2=0` disables),
up from 5,757 tok/s (0.711 s). Experimental patches P4 AG-overlap + local
projections, P5 2-head dense FA2 and P6 FFN AG/shared overlap were all slower
in A/B and are not shipped/enabled. The int8 P2P wire experiment was slower
(5,210 tok/s) and remains off by default; the CH=64 WY variant was also slower
(5,866 tok/s), so CH=32 stays default.

Earlier baseline runs (same prompt/protocol, before latest prefill changes):

| Run | Total time | Prompt tokens | Effective tok/s | Note |
| ---: | ---: | ---: | ---: | --- |
| 1 | 9.121 s | 4,096 | 442.5 (bench) / 449.0 (wall) | Cold: host prep 7.929 s page-in; not representative |
| 2 | 1.113 s | 4,096 | 3,678.7 (bench) / 3,678.9 (wall) | Warm-up: host prep 0.208 s |
| 3 | 0.907 s | 4,096 | **4,513.4 (bench) / 4,513.9 (wall)** | Warm steady; host prep 0.004 s |
| 4 | 0.908 s | 4,096 | 4,509.3 (bench) / 4,509.7 (wall) | Warm steady; host prep 0.003 s |

All four baseline runs produced the same next token (`23683`), a basic
correctness check; the latest next token also remained `23683`.

## Decode: 403.8 median / 422.1 peak tok/s

Command (PLE keeper resident):

```bash
export VX_CPU_ISA=scalar
export VX_AUTO_VRAM_PLAN=0
export VX_ASSETS_DIR=/path/to/BeeFast/assets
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
  --stages 0,1 --parallel tp_ep --stage-link host \
  --out decode_keeper.json
```

Latest result: **403.8 tok/s median / 422.1 tok/s peak**, E[tau] 9.68 (765
tokens / 79 windows), TTFT 121 ms, verify ~22.57 ms average per window. PLE
keeper resident (11.52 GB, 100% locked) plus direct-expert R=16 grid cap
48 -> 64.

Earlier decode results for context (names are benchmark logs from the test
rig, not shipped in this repo):

| Configuration | Median tok/s | Peak tok/s | E[tau] | Note |
| --- | ---: | ---: | ---: | --- |
| Earlier baseline (with keeper) | 392.53 | 396.09 | 9.44 (765 / 81) | Best-of-3 after cold rep 310.35 tok/s |
| Earlier best, no keeper | 383.8 | 388.5 | 9.33 (765 / 82) | PLE not locked resident |
| Current latest | **403.8** | **422.1** | 9.68 (765 / 79) | Keeper resident + grid cap 48 -> 64 |
| Tree-1 variant | 386.3 | 397.3 | 9.22 (765 / 83) | Lower median, not headline |
| FP16 host wire + CPU_REDUCE=0 variant | 278.4 | 336.6 | 7.97 (765 / 96) | Slower on this Xeon, not recommended |

The first repetition after engine startup is consistently slower (for
example 310 tok/s and 165 ms TTFT) until drafter, caches and PLE pages are
warm. Published median/peak exclude that cold repetition. Historical context
from earlier research notes: stock upstream v1.1.0 was around 155.65 tok/s
with different flags; intermediate BeeFast QP + suffix + B16 path was about
258 tok/s median. Those are historical references, not re-run for this
snapshot.

## Remaining gap and future targets

| Goal | Current | Needed | Ideas / status |
| --- | ---: | ---: | --- |
| Prefill 4K | **8,148 tok/s (0.503 s, v0.4.0)** | 6,500 tok/s stretch (~0.630 s) | 6,500 target smashed - 125% (PR #2 four streams + two-half reads + unpack-ahead, v0.4.0; previous 6,055 tok/s). P4-P6 overlap/FA2 experiments were slower |
| Decode | 403.8 median / 422.1 peak | 500 tok/s | At E[tau] ~9.7, 500 tok/s needs ~19.4 ms/window vs ~24.3 ms; verify dominates (MoE ~10 ms, GDN ~5.3 ms, QSA ~4.3 ms, draft ~1.5 ms); drawn drafts (PR #9, opt-in) +7-12% on the contributor rig |
| TTFT | 121 ms | Lower | Draft prep and verify pipeline warm-up; not optimized yet |
| Wider evaluation | 1 prompt, 3 reps | More prompts/kinds | Structured, prose, multi-context runs not done |
| Quality | Greedy token consistency + upstream kernel checks | KL/task evaluation | No full KL/benchmark quality evaluation run for this snapshot |
| Portability | 1 rig, 2x V100-16GB | Other V100/V100S rigs | V100S untested; card-to-card variance untested |

## Caveats

- Single rig, one card pair, single-stream, one 256-token code prompt for
  decode; not independently reproduced.
- Warm steady-state prefill numbers (latest run 2-3; earlier baseline runs 3-4); cold runs include host page-in of model and PLE shard.
- PLE is resident in host page cache, not VRAM; decode depends on host memory
  bandwidth and PLE residency.
- Results depend on the per-card +200/+200 VFE undervolt and 200 W cap; stock
  voltage or different thermal conditions may change clocks and throughput.
- Model and DFlash2 drafter are external files not shipped in this repo; exact
  GGUF/drafter revisions matter.
- Negative/regression notes: DFlash2 tree=1, forced full proposals,
  FP16+CPU_REDUCE=0 host wire, host LL8, int8 P2P prefill wire (5,210 tok/s),
  WY CH=64 (5,866 tok/s), and prefill P4/P5/P6 overlap/FA2 experiments
  regressed or hung.
