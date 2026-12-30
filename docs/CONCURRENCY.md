# Concurrent agents (multi-slot serving)

`vx serve` uses continuous batching across request slots. The `beefast serve`
wrapper currently defaults to `--slots 1`; for concurrent agents launch `vx
serve` directly (or pass `--extra-args`) with explicit slots/active cap and
row budget:

```bash
cd ~/BeeFast
export VX_CPU_ISA=scalar VX_AUTO_VRAM_PLAN=0 VX_TP_HOST_FP16=0
export VX_ASSETS_DIR="$PWD/assets"
export VX_DFLASH2_MODEL=/path/to/dflash2_qwen4 VX_DFLASH2_BLOCK=16
export VX_DFLASH2_VOCAB=/path/to/qwen4_ko_vocab64k_ids.txt
export VX_DFLASH2_Q8=1 VX_DFLASH2_Q4=0
export VX_VTQ_QP=1 VX_VOLTA_VTQ_DIRECT=1 VX_GDN_FUSE_NORM=1 VX_QSA_ALL_FUSE=1
export VX_DECODE_PHASES=1 VX_MMAP_PREFETCH=0
export VX_KV_POOL_PAGES=4096   # 4 slots x 64K ctx / 64-token pages
./build-qwen4/vx serve /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf \
  --stages 0,1 --parallel tp_ep --stage-link host \
  --slots 4 --max-active 4 --rows 64 --ctx 65536 --kv f16 \
  --ple-map --no-relax --mix interleave --decode-gap-ms 200 \
  --park 0 --no-reuse --host 127.0.0.1 --port 8094
```

Notes:
- Always pass `--stage-link host` with TP-EP (PR #1 also makes `beefast serve`
  do this and fixes pre-stage P2P/host fallback).
- `--slots N` sizes per-slot KV/state; `--max-active N` caps active requests;
  `--rows 64` gives each of 4 DFlash2 requests the full 16-row draft budget
  (auto rows for slots>=3 is 32).
- `--ctx` is per slot. For N>1 with ctx>16384 the automatic paged-KV pool trims
  aggregate capacity, so set `VX_KV_POOL_PAGES = N * ceil(ctx / 64)` (e.g. 4 x
  64K f16 = 4096 pages). Never let host KV spill (`KvTier::Ram`) engage on a
  16 GB host with PLE resident.
- Long prompts are prefilled one chunk per scheduler tick; with `--mix
  interleave` decoders run between chunks. Prompts <=256 tokens are boosted
  ahead of decode, so short prompts serialize prefills (TTFT rises with N).
  `--mix separate` blocks decoders for the whole prefill.

## Measured on the reference rig (2x V100-PCIE-16GB)

Setup: `--slots 4 --max-active 4 --rows 64 --ctx 65536 --kv f16`, stock KO
DFlash2-B16 drafter with 64K vocab, greedy T=0, thinking off, `--no-reuse`,
`--park 0`, 256 output tokens per request, same short agent prompt sent by N
simultaneous HTTP `/v1/chat/completions` streams; 3 measured repetitions after
one warm-up. Peak VRAM: ~12,566 MiB GPU0 / ~14,024 MiB GPU1 (4 x 64K f16).
Zero errors/timeouts.

| Concurrent agents | Aggregate decode tok/s (median) | Per-agent decode tok/s (median) | Mean TTFT | Max TTFT |
|---:|---:|---:|---:|---:|
| 1 | 122.9 | 122.9 | 172 ms | 172 ms |
| 2 | 164.7 | 84.3 | 257 ms | 367 ms |
| 3 | 189.1 | 62.9 | 361 ms | 542 ms |
| 4 | 250.5 | 62.0 | 445 ms | 707 ms |

The 4-slot server config is slower per single request than the default
single-slot `beefast serve` headline (403.8 tok/s decode); the above isolates
concurrent scaling in this configuration, not the single-stream maximum.
Aggregate decode rises ~2x from 1 to 4 active agents without errors. Full raw
JSON: `conc_http_fixed.json` (kept alongside the evaluation artifacts).

## Maximum context per agent

With the stock DFlash2 drafter (Qwen4 body = 30 GDN + 10 QSA layers; per-card
KV f16 = 11.25 KiB/token plus indexer; 31.7 MiB state/slot; GPU1 also holds the
drafter) and ~700 MiB safety margin, with `VX_KV_POOL_PAGES` set to the full
allocation and `--ctx` per slot:

| Concurrent agents | f16 (default) | i8 / k8v4 (lossy opt-in) | q4 (lossy opt-in) |
|---:|---|---|---|
| 1 | 256K | 512K | 1M |
| 2 | 128K | 256K | 512K |
| 3 | 128K (ceiling ~146K) | 128K | 256K |
| 4 | 64K (ceiling ~109K; 96K borderline) | 128K | 192K safe / 256K tight |

Without `VX_KV_POOL_PAGES`, the auto pool for 4 slots at 64K is only ~90K tokens
total (~22.5K average per agent), not 4 x 64K. `--ctx 262144` at 4 slots f16
does not fit in 16 GB/card. Quantized KV modes are explicit lossy opt-ins; f16
is the quality default.
