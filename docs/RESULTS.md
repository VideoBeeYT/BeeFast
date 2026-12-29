# BeeFast Benchmark Results

Snapshot date: 2026-12-29. All numbers below were measured on the single
test rig described here; they have not been independently reproduced.

## Current headline

| Metric | Result | Target | Status |
| --- | ---: | ---: | --- |
| Prefill, 4,096-token prompt (warm steady) | **4,513 tok/s** in 0.907 s | 6,000 tok/s | 75.2% of target, not reached |
| Decode, code prompt, 256 tokens, T=0 | **392.5 tok/s median / 396.1 tok/s peak** | 500 tok/s | 78.5% median / 79.2% peak, not reached |
| Speculation efficiency | E[tau] 9.44 (765 tokens / 81 windows) | - | mean accepted window length |
| Decode TTFT | 121 ms | - | first token after prompt prefill |
| Previous decode result (no PLE keeper) | 383.8 tok/s median / 388.5 tok/s peak | 500 tok/s | E[tau] 9.33 (765 / 82) |

The targets of 6,000 tok/s prefill and 500 tok/s decode on this 2x V100-16GB
rig are **not yet reached**. See "Remaining gap and future targets" below.

## Test rig

| Component | Details |
| --- | --- |
| GPUs | 2x Tesla V100-PCIE-16GB, `sm_70`, PCIe Gen3 x16, 16 GB HBM2 each, 80 SMs |
| Host CPU | Intel Xeon E5-1650, 6 cores / 12 threads, no AVX2; `VX_CPU_ISA=scalar` |
| Host RAM | 16 GB (16.7 GB reported); about 2.4-2.8 GB free while the engine runs |
| GPU clocks | SM 1380 MHz (max), HBM 877.5 MHz stock; never overclocked |
| Power / ECC | 200 W cap per GPU, ECC on, retired pages 0/0, guard and deadman armed |
| Cooling | 85% PWM chassis fans through Fintek F71889A; V100 cards are passive |
| Undervolt | UnderVolta RAM-only VFE curve offset +200 (GPU0) / +300 (GPU1) |
| Driver / CUDA | NVIDIA 580.196.07 / CUDA 12.9, sm_70 target |
| Build | `build-qwen4/vx` from the `bee-qwen4` preset, compiled on the rig |

The undervolt offsets are specific to these two cards. A matching vBIOS does
not make an offset safe on another card; use UnderVolta's verification and
stress tools and start conservative.

## Model, drafter, and runtime

- Model: `Swift-Qwen4-35B-A3B`, VTQ 1.1, 4.0 bpw.
  - Shard 1 (core): 17,948,156,768 bytes, SHA256 prefix `9b786860`.
  - Shard 2 (PLE): 11,520,258,272 bytes, SHA256 prefix `7cac1c77`.
- Drafter: `dflash2_qwen4` (DFlash2-B16 KO), 790 MB class, draft vocabulary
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

Runtime env for both benchmarks:

```bash
export VX_CPU_ISA=scalar
export VX_AUTO_VRAM_PLAN=0
export VX_ASSETS_DIR=/path/to/BeeFast/assets
```

## Prefill: 4,513 tok/s at 4K

### Command

The original run used a small wrapper script on the server that called
`vx-prefill prefill` through `ports/research/scripts/prefill_bench.sh`; that
research folder is not part of this repository. The equivalent direct
command is:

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

./build-qwen4/vx-prefill prefill /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf \
  --stages 0,1 --parallel tp_ep --mode default --kv f16 \
  --max-requests 1 --max-context 4097 \
  --opt-in pf_hi \
  --prompts benchmarks/prompts/qwen4_35b/ctx_4k.tok \
  --bench 4 --stage-link p2p
```

The wrapper also unset any inherited `VX_DFLASH2_*`/`VX_DRAFTER` variables
(no drafter is used for prefill) and used the same 4,096-token prompt file
(`md5 3149c92809b6f127dc362c74a9a85117`).

### Measured runs

Log: `beefast_dense_4k.log` from the test rig (not included in the repo).

| Run | Total time | Prompt tokens | Effective tok/s | Note |
| ---: | ---: | ---: | ---: | --- |
| 1 | 9.121 s | 4,096 | 442.5 (bench) / 449.0 (wall) | Cold: host prep 7.929 s (page-in of the model/PLE); not representative |
| 2 | 1.113 s | 4,096 | 3,678.7 (bench) / 3,678.9 (wall) | Warm-up: host prep 0.208 s |
| 3 | 0.907 s | 4,096 | **4,513.4 (bench) / 4,513.9 (wall)** | Warm steady; host prep 0.004 s; logits out at 0.907 s |
| 4 | 0.908 s | 4,096 | 4,509.3 (bench) / 4,509.7 (wall) | Warm steady; host prep 0.003 s; logits out at 0.907 s |

Run 3 breakdown (from the log): chunk 4097, sub 4096, 1 pass; layers 0.900 s
(GDN 0.576 s, QSA 0.324 s); GPU span 0.906-0.907 s; host prep 0.004 s; link
time 0.000 s; 0 failures. All four runs produced the same next token (23683),
which is a basic correctness check. The published figure uses the warm steady
runs 3-4, not the cold run.

## Decode: 392.5 median / 396.1 peak tok/s

### Command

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
  --stages 0,1 --parallel tp_ep --stage-link host \
  --out decode_keeper.json
```

Prompt: `sd_code_binary_search` (code, 256 generated tokens). The PLE keeper
was running and holding shard 2 resident in host RAM.

### Measured repetitions

JSON log: `beefast_decode_keeper.json` from the test rig (not included in the repo).

| Rep | Windows | Wall time | Steady tok/s | TTFT | Note |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 33 | 0.9880 s | 310.35 | 165.0 ms | Cold first repetition; excluded from median/peak |
| 1 | 27 | 0.7815 s | 387.16 | 121.6 ms | Counted |
| 2 | 27 | 0.7717 s | **392.53** | 120.8 ms | Counted; median |
| 3 | 27 | 0.7657 s | **396.09** | 120.6 ms | Counted; peak |

Summary from the benchmark: median **392.53 tok/s**, peak **396.09 tok/s**,
E[tau] **9.44** (765 tokens across 81 measured windows), minimum TTFT
**121 ms** (120.61 ms in JSON). The benchmark prints:
`ITEM [sd_code_binary_search] T=0.0 GOLD (best-of-3, excl. warmup): peak 396.09 tok/s (med 392.53), E[tau]=9.44 (765/81), min TTFT 121 ms`.

Decode phase timing (`VX_DECODE_PHASES=1`, averaged over 114 windows
including rep 0): total 24.288 ms per window, draft 1.439 ms, verify
22.634 ms, accept 0.010 ms, commit 0.204 ms. Verify dominates the window cost.

At E[tau] 9.44 and 24.3 ms per window, the steady rate is roughly
392 tok/s, which matches the median result.

### Earlier decode runs

| Run | Median tok/s | Peak tok/s | E[tau] | Notes |
| --- | ---: | ---: | ---: | --- |
| Without PLE keeper (earlier best) | 383.8 | 388.5 | 9.33 (765 / 82) | Same flags and prompt; PLE not locked resident |
| With PLE keeper (`beefast_decode_keeper`) | **392.5** | **396.1** | 9.44 (765 / 81) | Published result |
| Later tree-1 variant (`beefast_decode_tree1`) | 386.3 | 397.3 | 9.22 (765 / 83) | Similar peak, lower median; not used as headline |
| FP16 host wire + GPU reduce variant | 278.4 | 336.6 | 7.97 (765 / 96) | Slower on this Xeon; not recommended |

The first repetition after engine startup is consistently slower (for
example 310 tok/s and 165 ms TTFT) until the drafter, caches, and host-mapped
PLE pages are warm. The published median/peak therefore summarize the 3
measured repetitions after the cold rep, as the benchmark's GOLD mode does.

For context, the same code prompt and 16 GB rig with stock upstream v1.1.0
reported in the earlier research notes (Swift DFlash2-B8, not identical
flags) was around 155.65 tok/s; the intermediate BeeFast QP + suffix + B16
path reported about 258 tok/s median. Those are historical reference points
from the server research notes, not re-run for this snapshot.

## Remaining gap and future targets

| Goal | Current | Needed | Ideas / status |
| --- | ---: | ---: | --- |
| Prefill 4K | 4,513 tok/s (0.907 s) | 6,000 tok/s (0.683 s) | Cut about 0.224 s from the 0.900 s layer span. GDN (0.576 s) and QSA (0.324 s) dominate; more Volta FA2/GDN overlap, fewer MoE sync waits, and further GDN chunk tuning are candidates. Not done. |
| Decode | 392.5 median / 396.1 peak tok/s | 500 tok/s | With E[tau] around 9.4, 500 tok/s needs about 19 ms per window instead of 24 ms. Verify (22.6 ms) is the main target, plus higher acceptance or cheaper draft overhead. Not done. |
| TTFT | 121 ms | Lower | Draft prep and verify pipeline warm-up; not optimized yet. |
| Wider evaluation | 1 prompt, 3 reps | More prompts/kinds | Add structured, prose, and multi-context runs and report variance. Not done. |
| Quality | Greedy sanity check | KL / task evaluation | Only output consistency and upstream kernel checks were used here; no full KL or benchmark-suite quality evaluation was run for this snapshot. |
| Portability | 1 rig, 2 cards | Other V100 rigs | Presets assume CUDA 12.9 and specific host paths; card-to-card variance and non-undervolted stock V100s are untested. |

## Caveats

- Single rig and card pair, single-stream, one 256-token code prompt for
  decode. Not independently reproduced.
- Warm steady-state prefill numbers (runs 3-4); the cold run was 9.12 s due to
  host page-in of the model and PLE shard.
- PLE is resident in host page cache, not VRAM; decode depends on host
  memory bandwidth and PLE residency.
- Results depend on the +200/+300 VFE undervolt and 200 W cap. Stock voltage
  or different thermal conditions may change clocks and throughput.
- The model and DFlash2 drafter are external files not shipped in this
  repository; exact GGUF/drafter revisions matter.
