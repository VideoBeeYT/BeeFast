# Changelog

All notable changes to BeeFast are documented here. Versions use semantic
versioning and every release has a matching git tag and GitHub Release; see
[docs/VERSIONS.md](docs/VERSIONS.md) for the progress table.

## Unreleased

### Fixed

- **256K K/V no longer spills to host RAM on TP-EP cards with free VRAM:**
  the R=1 automatic `KvTier::Ram` cap compared the whole-model weight
  total with one card's VRAM, so every TP-EP card looked like an offload
  card. It now compares that rank's share (layer slice, routed experts
  over `ep_world`, and dense over `ep_world` only when TP-dense shards
  it). `--kv-ram=0` is no longer needed to keep 256K K/V in VRAM.

## 0.5.0 - 2027-01-02

### Added

- **Fast high-fidelity Qwen4 vision (CUDA mmproj streaming/resident):**
  - The Qwen4-only build now compiles `src/vision/vision_cuda.cu`. For
    standalone Qwen4 `mmproj` GGUF files (e.g. BF16/F32 `mmproj-BF16.gguf`),
    weights stay in the read-only mmap and are read directly (no ~0.9 GB host
    heap copy). A persistent per-device state pools the scratch workspace,
    pinned 2x16 MiB write-combined feeder, stream and cuBLAS handle.
  - `VX_VISION_WEIGHTS=auto|stream|resident`: `auto` keeps a converted FP16
    weight cache in VRAM when free VRAM allows, otherwise streams each layer
    twice-buffered through the pinned feeder (zero permanent weight VRAM;
    ~74 ms H2D at 1024 tokens hidden behind compute). `VX_VISION_DEVICE`,
    `VX_VISION_GELU=auto|tanh|erf`, `VX_VISION_CPU_FALLBACK` and
    `VX_VISION_TIMING` are also available.
  - Quality: BF16 linear weights use FP16 Tensor Core GEMMs with FP32
    accumulation; all norms, biases, position embeddings and attention stay
    FP32. The two still-image patch-conv weights (`v.patch_embd.weight` and
    `.1`) now run as two separate FP16 GEMMs added in FP32 instead of
    pre-summing and rounding once. The planner reserves VRAM dynamically from
    `--vision-max-tokens` and weight mode instead of a fixed 256 MiB.
  - Self-healing serve service docs: `docs/QUICKSTART.md` now shows a
    systemd unit/drop-in for the inference server with `Restart=on-failure`,
    `RestartSec=10` and `OOMScoreAdjust=-500`, so an OOM kill on a tight-memory
    host no longer leaves the server down and returning 502s.

### Changed

- **16-byte swap packets, by Sibalabs:**
  - A new setting, VX_TP_PUSH_PACK, is off by default and
    changes nothing while it is off. With 1, two cards on a
    direct link run one job that swaps and adds the lane
    parts, both swaps of a layer, in 16-byte packets of whole
    FP32 numbers. On a PCIe pair VX_TP_LL8 needs no value;
    over NVLink it must be 0; 1 rejects the load.

- **Drawn draft words, by Sibalabs:**
  - A new setting, VX_DFLASH2_DRAW, takes a number above 0. For
    a chat that samples (temperature above 0) without a grammar,
    with a drafter that has no thread of its own and that does
    have pair scores, the drafter proposes a chain and at each
    position of that chain one word is drawn from the 16 best
    drafter words for that position, with the odds sharpened by
    the number, so the checking model keeps its own odds. It is
    off by default, and drawn drafts, drawn words, short drafts
    and drawing time appear in the per-request statistics line.

- **`VX_TP_PUSH_SPLIT` default on (after v0.4.0):** splits direct-link row transfer + add into two GPU jobs when bulk push is active; set `VX_TP_PUSH_SPLIT=0` to use the single-job path.
- **Native peer atomics are asked before the cards load (PR #8, rezzabmaster/Sibalabs):** the TP-EP link learns how the rows go (bulk, 8-byte or 16-byte packets) before the graphs are recorded, so NVLink machines keep LL8/LL16; linking may only drop the direct-atomic path, never add it. The `[vx] tp_ep link:` log line now names how the rows go.
- **CI builds and runs the host-only fixtures on every push and PR** (no GPU needed), so stale test expectations are caught automatically.
- **README results table and results image include PR #9's drawn-draft decode numbers** (428.2 tok/s best, contributor 250 W rig, opt-in), clearly labelled next to the reference-rig 403.8 median / 422.1 peak.

### Fixed

- **Vision CUDA nvcc cast fix:** the resident patch `W1` conversion now uses
  `reinterpret_cast<const float*>` for the F32 byte offset, fixing the nvcc
  `invalid type conversion` error when building `vision_cuda.cu`.
- **PR #8-#10 merged:** ask-link-before-load for TP-EP, lossless drawn drafts
  (`VX_DFLASH2_DRAW`, opt-in), and 16-byte packed direct-link swaps
  (`VX_TP_PUSH_PACK`, opt-in). The reference serve script enables
  `VX_TP_PUSH_PACK=1 VX_TP_LL8=0 VX_DFLASH2_DRAW=0.5 VX_TP_PUSH_SPLIT=1`.
- **GitHub release notes for v0.4.0 and v0.3.2 no longer show literal `?`** in place of dashes/arrows in titles and progress ranges; the published release bodies were re-saved with ASCII punctuation.
- **README top badges no longer show the UPSTREAM pill** (its badge SVG was removed); the upstream credit and MIT notice remain in the Credits section and `NOTICE.md`.
- **Wave1b host fixture matches the `VX_TP_PUSH_SPLIT` default-on:** it still expected the old off-by-default behaviour and failed on main.

## 0.4.0 - 2027-01-01

### Contributors

- **PRs #2-#7 by rezzabmaster (Sibalabs):** faster TP-EP P2P prefill, prefill buffer-race fix, repeatable steady drafting (`VX_STEADY_DRAFT=1`), fast reading + fast writing in one server (direct link + bulk push on PCIe), `VX_PAGED_SPLITK_FUSED` default fix, and optional `VX_TP_PUSH_SPLIT`.
- **Four-stream cuBLAS expert prefill method by wjsghk7664**, ported from VoltaXceed v0.4.5 (MIT License; see NOTICE.md).

### Changed

- **Fast reading and fast writing in one server (PR #5, rezzabmaster/Sibalabs):**
  - Direct P2P TP-EP link now uses bulk push on PCIe (LL8 small-packet path only where cards report native atomics, e.g. NVLink), giving fast prefill and fast decode in the same server.
  - `beefast serve` passes `--stage-link auto`; the engine tests the direct link before building stages and logs `[vx] tp_ep link: ...`. Existing `VX_TP_P2P_SKIP_PRECHECK` is preserved.
  - Measured with 4 slots + `pf_hi`: read 16,000 tokens 910 -> 3,796 tok/s; 1 writer 239.1 -> 235.9 tok/s; 2 writers 178.2 -> 181.7; 4 writers 189.1 -> 192.5; cached-prompt first token 30.4 -> 24.7 ms.
- **Repeatable speculative answers at T=0 (PR #4, rezzabmaster/Sibalabs):**
  - New opt-in `VX_STEADY_DRAFT=1` (off by default) takes draft length from the fixed cost table instead of running timing estimates, removing run-to-run variation at temperature 0.
  - Measured: all 16 repeated prompts word-for-word identical across four starts with it on; ~5.5% lower median speed with built-in table (single prompts 14% slower to 3% faster), none in median with card-calibrated table.

- **Faster prefill, ported by Sibalabs:**
  - The cuBLAS products of an expert layer now run on up to four CUDA
    streams at once, no longer one after the other on one stream.
  - The method is by wjsghk7664, from VoltaXceed v0.4.5 (MIT License,
    see NOTICE.md); the v1.1.0 base of BeeFast does not have it.
  - Measurement: 4,096-token prompt, median of warm runs 3 to 7, two
    series: 6,555.0 and 6,547.7 tok/s, before 6,037.5 and 6,033.7 tok/s.
    Rig: 2x Tesla V100-PCIE-16GB, 250 W cap on each card. The next token
    is unchanged (23683). It takes 38 MiB more memory on each card.
  - `VX_PF_FITQ_GEMM_STREAMS=1` switches it off; the default is 4.
- **Faster prefill read in two halves, by Sibalabs:**
  - On two cards with `--stage-link p2p` and `--opt-in pf_hi`, a pass
    holding one prompt and 2,048 to 4,096 rows is read in two halves
    that take turns; while the rows of one half travel between the
    cards, the card computes the other half.
  - At the start of such a pass 16 rows travel, no longer the whole
    lane state of 67 MB each way; at its end too, when only the last
    row is wanted.
  - Measured on a 4,096-token prompt, median of warm runs 2 to 4, two
    series: 7,710.9 and 7,703.6 tok/s, with the four streams alone 6,541.8 and
    6,528.0 tok/s. Rig: 2x Tesla V100-PCIE-16GB, 250 W cap on each card.
    The next token is unchanged.
  - `VX_PF_HALVES=0` switches both off; `VX_PF_HALVES_MIN_ROWS` sets
    another smallest number of rows, never below 512. On systems other
    than Linux every pass is read in one piece.
- **Faster prefill because expert weights are unpacked ahead, by Sibalabs:**
  - In a pass read in halves, the card unpacks the weights of the
    experts of the coming layer on a second CUDA stream while it
    computes on, so the products find them ready.
  - It needs no memory of its own; it happens only when the separate
    buffer for the down weights exists, else the weights are unpacked
    at the usual moment.
  - For a 4,096-token prompt, median of warm runs 2 to 4, two series:
    8,212.8 and 8,228.7 tok/s, with the halves alone 7,710.9 and 7,703.6 tok/s.
    Rig: 2x Tesla V100-PCIE-16GB, 250 W cap on each card. The next
    token is unchanged.
  - The value 0 of `VX_PF_HALVES_AHEAD` switches only this step off;
    the halves stay on.

### Fixed

- **`VX_PAGED_SPLITK_FUSED` now defaults off when unset (PR #6, rezzabmaster/Sibalabs):** both readers use a shared helper matching the settings list; each card logs the actual plan (`two jobs` vs `fused, N parts`); documented in `docs/CLI_AND_ENV.md` with a test.
- **Prefill no longer clobbers rows a peer card may still read, by Sibalabs:**
  - On the card-to-card link, attention could put its result in a buffer
    that the peer card was still reading, since no wait protected the read.
    If the peer was late, the pass logits could become NaN and the output
    could be lost.
  - Any one case was enough: a pass larger than 4,096 rows, a pass split by
    `VX_PF_TPEP_SUB`, a pass using drafter taps, or the final layer of a
    pass taken in two halves.
  - The result now goes to attention's own input, which is already spent
    and read by no other card. This needs no new memory and no extra wait.
  - When both ranks run on one card, the pass is no longer taken in two
    halves, since the ranks would share one buffer set.

### Added

- **Optional `VX_TP_PUSH_SPLIT=1` (PR #7, rezzabmaster/Sibalabs):** off by default; splits direct-link row transfer + add into two GPU jobs for a small gain when bulk push is active.
- **Logits of prefill can be written and compared on two cards, by Sibalabs:**
  - `--logits-out` and `--kl-ref` of `vx-prefill prefill` now also
    work on two cards (TP-EP); until now they worked on one card only.
  - With `VX_PF_LOGITS_LAST=1` on two cards, only the last row
    of a prompt is written.

## 0.3.2 - 2026-12-30

### Highlights

- **Multi-agent concurrency benchmarked and documented (4 slots, 2x V100-16GB):**
  - Best-case code prompt, f16 KV, 4x64K ctx, stock KO DFlash2-B16: combined decode
    **487.3 tok/s** at 4 agents (per-agent 105.4 tok/s, combined E2E 333.5 tok/s,
    mean TTFT 307 ms). Worst-case agent/prose prompt: **292.1 tok/s** combined
    (per-agent 67.4 tok/s, E2E 221.4 tok/s, TTFT 359 ms).
  - 1 -> 4 agents combined decode on code prompt: 228.1 -> 415.4 -> 412.4 -> 487.3 tok/s.
  - Context/prefill sweep started (f16 4K-32K prompt points); HTTP-serve prefill
    measured at ~0.7-1.1k tok/s (the 6,055 tok/s headline is the dedicated
    `vx-prefill` benchmark). 64K prompt point and i8 4x128K sweep were not completed
    in this pass; q4 KV remains experimental and untested.
  - Per-agent context limits documented: 4 agents = 64K f16 / 128K i8; set
    `VX_KV_POOL_PAGES = slots * ceil(ctx/64)` or the KV pool auto-trims.
- README + `docs/CONCURRENCY.md` updated with tables, exact server flags, pitfalls
  (`--stage-link host`, `--rows 64`, `--opt-in pf_hi`, `VX_KV_POOL_PAGES`) and
  1CatRT lessons (shared KV pool/max-concurrency, prefill lane, prefix reuse).

### Notes

- This is a benchmark/results release on top of v0.3.1 (which contained PR #1).
- No engine binary behavior changed in this release; concurrency numbers are from
  one reference rig and vary with prompt mix and draft acceptance.

## 0.3.1 - 2026-12-30

### Fixed

- **Slow `beefast serve` decode with TP-EP (PR #1 by nlitend1):**
  - `beefast serve` now passes `--stage-link host`, like `beefast bench decode`.
  - `--stage-link auto` checks the P2P preconditions before building TP-EP
    stages, so a host fallback no longer leaves decode several times slower.
  - The Linux BAR1 precheck accepts the `0x` prefix used in sysfs `resource`.
  - Reporter measurement: `served code_c1` went from 65.6 tok/s (0.3.0) to
    ~510 tok/s with the fixes; `tests/check_repo.sh` (158) and
    `tests/test_cli.sh` (143) pass.

### Added

- Concurrent-agent serving guide and measured 1-4 agent scaling plus per-agent
  context limits in `docs/CONCURRENCY.md` (4-slot, 4x64K f16, `--stage-link host`).

## 0.3.0 - 2026-12-29

### Highlights

- **6,000 tok/s prefill milestone broken:** 4K warm prefill reached
  **6,055 tok/s (0.676 s)**, up from 5,907 tok/s (0.693 s) in 0.2.0 (+148
  tok/s); next token unchanged (`23683`), 0 failures.
- **Winning prefill patches (default on):**
  - P1 direct FP16 attention output GEMM (skips the FP32 attention-output
    write and `pack_ybuf` round-trip).
  - P3 fused RS+inject with next-layer HC norm (single hyper pass).
  - P2 (fallback fused VTQ gate+up+SiLU) is included for the non-cuBLAS path
    but does not run on the current cuBLAS-default hot path; measured gain came
    from P1+P3.
- **Rejected in A/B (not shipped/default off in experiments):** P4 AG-overlap
  + local projections, P5 2-head dense FA2, P6 FFN AG/shared overlap were all
  slower than baseline in the combined run; int8 P2P wire (5,210 tok/s) and
  WY CH=64 (5,866 tok/s) remain slower too.
- **Milestone artwork:** `assets/beefast-milestone.png` (generator
  `assets/make_beefast_milestone.py`).
- **Version tracking:** `VERSION`, `docs/VERSIONS.md`, versioned CHANGELOG,
  git tags and GitHub Releases; `beefast --version` reads `VERSION`.

### Latest measured results (one 2x V100-16GB rig)

- **Prefill (4,096-token prompt, warm steady):** 6,055 tok/s in 0.676 s
  (6,000 tok/s milestone reached; 93% of the next 6,500 tok/s stretch goal).
- **Decode (code prompt, 256 tokens, T=0):** 403.8 tok/s median / 422.1 tok/s
  peak (target 500 tok/s; not yet reached, about 81% median).
- **Speculation / latency:** E[tau] 9.68 (765 tokens / 79 windows), TTFT 121 ms.
- **Context:** 256K verified (`--ctx 262144`); 1M streaming mode is in progress
  and not claimed as shipped.
- **Undervolt / clocks on the test rig:** UnderVolta RAM-only VFE offsets
  GPU0 +200 / GPU1 +200 (card-specific; GPU1 failed a sustained soak at +300;
  uniform +100 is the safe floor for new cards). SM 1380 MHz, HBM 877.5 MHz
  stock, 200 W cap, ECC on. HBM is never overclocked.
- **Tesla V100S (PCIe 32GB):** untested. The sm_70 build is expected to run on
  V100S, but no V100S tuning, validation or performance claims are made.

### Known limitations

- Experimental personal fork; only the Swift-Qwen4-35B-A3B VTQ 1.1 4.0 bpw /
  DFlash2-B16 / `VX_CPU_ISA=scalar` path is tuned and tested.
- 16 GB host RAM is tight when the PLE keeper locks about 11 GB.
- Upstream VoltaXceed brand/version strings are preserved.
- See `docs/RESULTS.md`, `docs/BUILD.md`, `docs/TROUBLESHOOTING.md`, and
  `SECURITY.md` for details and safety notes.

## 0.2.0 - 2026-12-29

- **Prefill:** wire the Volta two-stage WY GDN path (`pf_gdn_wy2_volta.cuh`)
  into `pf_launch_gdn_gch_tpep`; 4K warm prefill **5,757 -> 5,907 tok/s**
  (0.693 s), next token unchanged (`23683`), 0 failures. CH=64 variant was
  slower (5,866 tok/s); int8 P2P wire was slower (5,210 tok/s) and stays off.
- **Undervolt reference rig:** offsets **GPU0 +200 / GPU1 +200** after a fresh
  300 s hard soak passed and UnderVolta auto-calibration settled on the same
  offsets; GPU1 +300 remains banned.
- **License:** remove the Anthropic/Claude-specific restriction and exception;
  both repos now use plain MIT terms.
- **CLI/docs audit fixes:** `beefast serve` uses `BEEFAST_CTX` (256K default)
  instead of the 4096 benchmark context; `beefast doctor` accepts stock V100S
  250 W caps; `scripts/bee-rebuild.sh` defaults to `bee-qwen4`; `LICENSE` is
  standard MIT so GitHub detects MIT; CI runs `tests/test_cli.sh`.
- **Docs for AI agents:** `AGENTS.md` is a user-facing AI-agent installation,
  setup and troubleshooting playbook linked prominently in `README.md`;
  contributor/maintainer notes moved to `docs/MAINTAINERS.md`.
- Results at this tag: prefill 5,907 tok/s (0.693 s), decode 403.8 median /
  422.1 peak tok/s, E[tau] 9.68, TTFT 121 ms, 256K context verified.

## 0.1.0 - 2026-12-29

Initial public snapshot of BeeFast: an experimental VoltaXceed v1.1.0 fork
targeting Qwen4-35B-A3B VTQ 1.1 4.0 bpw inference on 2x Tesla V100-PCIE-16GB
(sm_70) with a scalar (no-AVX2) Xeon host.

### Highlights

- **Qwen4-only minimal build:** `bee-qwen4` CMake preset (`VX_QWEN4_ONLY=ON`)
  with unrelated backends stubbed at link time; `bee` and `bee-lean` presets
  remain available.
- **Faster VTQ decode:** QP arena loading (`VX_VTQ_QP=1`), Volta VTQ direct
  decode bridge (`VX_VOLTA_VTQ_DIRECT=1`), fused hc3 VTQ expert path, GDN norm
  fusion (`VX_GDN_FUSE_NORM=1`), QSA all-fuse (`VX_QSA_ALL_FUSE=1`), and
  DFlash2-B16 drafter defaults.
- **Faster prefill:** Volta FlashAttention-2 dense/sparse kernels, cuBLAS
  grouped VTQ MoE prefill port, TP-EP 2 with `--stage-link p2p`, and
  `--opt-in pf_hi`.
- **Host-mapped PLE:** PLE table mapped from shard 2 with optional
  `tools/ple_keeper.c` helper to warm and `mlock` it in host page cache.
- **Tooling and packaging:** one-command installer/CLI workflow, offline
  repository checks, GitHub Actions CI, changelog, security and contribution
  guides; 256K context verified live (`--ctx 262144`).

### Measured results at 0.1.0

- **Prefill (4,096-token prompt, warm steady):** 5,757 tok/s in 0.711 s
  (original 6,000 tok/s target not yet reached: 96%).
- **Decode (code prompt, 256 tokens, T=0):** 403.8 tok/s median / 422.1 tok/s
  peak, E[tau] 9.68, TTFT 121 ms.
- **Known limitations:** experimental fork, one rig only; 16 GB host RAM is
  tight with the PLE keeper; V100S untested; see docs.
