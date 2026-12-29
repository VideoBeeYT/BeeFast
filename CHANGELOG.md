# Changelog

All notable changes to BeeFast are documented here.

## Unreleased - 2026-12-29

- **Prefill:** wire the Volta two-stage WY GDN path (`pf_gdn_wy2_volta.cuh`)
  into `pf_launch_gdn_gch_tpep`; 4K warm prefill **5,757 -> 5,907 tok/s**
  (0.693 s), next token unchanged (`23683`), 0 failures. CH=64 variant was
  slower (5,866 tok/s); int8 P2P wire was slower (5,210 tok/s) and stays off.
- **Undervolt reference rig:** offsets now **GPU0 +200 / GPU1 +200** after a
  fresh 300 s hard soak passed and UnderVolta auto-calibration settled on the
  same offsets; GPU1 +300 remains banned.
- **License:** remove the Anthropic/Claude-specific restriction and exception;
  both repos now use plain MIT terms.
- **CLI/docs audit fixes:** `beefast serve` now uses the documented
  `BEEFAST_CTX` default (262144 = 256K) instead of the 4096 benchmark context;
  `beefast doctor` accepts stock V100S 250 W caps; `scripts/bee-rebuild.sh`
  defaults to `bee-qwen4`; `LICENSE` is standard MIT so GitHub detects MIT;
  CI now runs `tests/test_cli.sh`; QUICKSTART/AGENTS/image wording corrected.
- **Docs for AI agents:** `AGENTS.md` is now a user-facing AI-agent
  installation, setup and troubleshooting playbook (linked prominently in
  `README.md`); contributor/maintainer notes moved to `docs/MAINTAINERS.md`.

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
- **Startup and link tuning:** peer probing, `VX_MMAP_PREFETCH=0`, optional
  `VX_DECODE_PHASES=1`, and host/PCIe transfer tweaks for the Xeon + V100 rig.
- **Tooling and packaging:** one-command installer/CLI workflow (see
  `README.md` and `docs/QUICKSTART.md`), offline repository checks
  (`tests/check_repo.sh`), GitHub Actions CI, changelog, security and
  contribution guides.

### Latest measured results (one 2x V100-16GB rig)

- **Prefill (4,096-token prompt, warm steady):** 5,907 tok/s in 0.693 s
  (target 6,000 tok/s; not yet reached, about 98% of target).
- **Decode (code prompt, 256 tokens, T=0):** 403.8 tok/s median / 422.1 tok/s
  peak (target 500 tok/s; not yet reached, about 81% median of target).
- **Speculation / latency:** E[tau] 9.68 (765 tokens / 79 windows), TTFT
  121 ms.
- **Undervolt / clocks on the test rig:** UnderVolta RAM-only VFE offsets
  GPU0 +200 / GPU1 +200 (card-specific; GPU1 failed a sustained soak at +300;
  uniform +100 is the safe floor for new cards). SM 1380 MHz, HBM 877.5 MHz
  stock, 200 W cap, ECC on. HBM is never overclocked.
- **Targets not reached:** 6,000 tok/s prefill and 500 tok/s decode remain
  future targets. Results are from one rig and two cards; other V100 cards,
  hosts, drivers, cooling, or model revisions may differ.
- **Tesla V100S (PCIe 32GB):** untested. The sm_70 build is expected to run on
  V100S, but no tuning, validation, or performance claims are made; keep HBM
  stock (~1107 MHz), do not force the V100 1380 MHz lock / 200 W V100 policy,
  and use UnderVolta's own-dump payload flow + verify/stress/calibrate.

### Known limitations

- Experimental personal fork; only the Swift-Qwen4-35B-A3B VTQ 1.1 4.0 bpw /
  DFlash2-B16 / `VX_CPU_ISA=scalar` path is tuned and tested.
- 16 GB host RAM is tight when the PLE keeper locks about 11 GB.
- Upstream VoltaXceed brand/version strings are preserved.
- See `docs/RESULTS.md`, `docs/BUILD.md`, `docs/TROUBLESHOOTING.md`, and
  `SECURITY.md` for details and safety notes.
