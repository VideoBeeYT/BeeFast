# BeeFast Versions and Progress

BeeFast versions are tracked with semantic versioning. Each release has a git
tag, a GitHub Release, an entry in [CHANGELOG.md](../CHANGELOG.md) and new
measured results below. The machine-readable current version is [VERSION](../VERSION).

| Version | Date | Prefill (4K warm) | Decode (median / peak) | Context | Main changes |
| --- | --- | --- | --- | --- | --- |
| [v0.1.0](https://github.com/VideoBeeYT/BeeFast/releases/tag/v0.1.0) | 2026-12-29 | 5,757 tok/s (0.711 s) | 403.8 / 422.1 tok/s | 256K verified | Initial public snapshot: Qwen4-only V100 build, installer/CLI, docs, tests, DFlash2-B16 defaults |
| [v0.2.0](https://github.com/VideoBeeYT/BeeFast/releases/tag/v0.2.0) | 2026-12-29 | 5,907 tok/s (0.693 s) | 403.8 / 422.1 tok/s | 256K verified | Volta two-stage WY GDN wired (5,757 -> 5,907); user-facing AGENTS playbook; MIT cleanup; CLI/doctor audit fixes; rig +200/+200 |
| [v0.3.0](https://github.com/VideoBeeYT/BeeFast/releases/tag/v0.3.0) | 2026-12-29 | **6,055 tok/s (0.676 s)** | 403.8 / 422.1 tok/s | 256K verified | **6,000 tok/s prefill milestone broken:** P1 direct FP16 attention output + P3 RS+inject+HC norm fusion (P2 fallback VTQ fusion not active on cuBLAS hot path); P4-P6 rejected as slower; version tracking + milestone art |
| [v0.3.1](https://github.com/VideoBeeYT/BeeFast/releases/tag/v0.3.1) | 2026-12-30 | 6,055 tok/s (0.676 s) | 403.8 / 422.1 tok/s | 256K verified | PR #1 by nlitend1: fix slow serve decode on TP-EP host-link fallback (serve passes `--stage-link host`, early P2P precondition, Linux BAR1 `0x` parse; reporter serve code 65.6 -> ~510 tok/s); concurrent-agent 1-4 scaling + context limits in `docs/CONCURRENCY.md` |
| [v0.3.2](https://github.com/VideoBeeYT/BeeFast/releases/tag/v0.3.2) | 2026-12-30 | 6,055 tok/s (0.676 s) | 403.8 / 422.1 tok/s | 256K verified | Multi-agent concurrency benchmark in README + docs/CONCURRENCY.md: 4-agent combined decode 487.3 tok/s (best code) / 292.1 tok/s (worst agent prose), per-agent context table (4x64K f16 / 4x128K i8), partial f16 context/prefill sweep; q4 experimental only |
| [v0.4.0](https://github.com/VideoBeeYT/BeeFast/releases/tag/v0.4.0) | 2027-01-01 | **8,148 tok/s at 200 W / 8,213 at 250 W** (PR #2 P2P prefill benchmark; 4K) | 403.8 / 422.1 tok/s (server 1-writer direct-link PR #5: ~236-328 tok/s in 4-slot test) | 256K verified | PRs #2-#7 by rezzabmaster/Sibalabs: faster TP-EP P2P prefill (+24-36%, four streams/halves/ahead), P2P prefill race fix, `VX_STEADY_DRAFT=1` repeatable T=0, direct-link bulk push + `serve --stage-link auto` (read 16k 910->3,796 tok/s), `VX_PAGED_SPLITK_FUSED` default fix, optional `VX_TP_PUSH_SPLIT`; `--logits-out`/`--kl-ref` two-card support |
| [v0.5.0](https://github.com/VideoBeeYT/BeeFast/releases/tag/v0.5.0) | 2027-01-02 | 8,148 tok/s (PR #2, unchanged) | 403.8 / 422.1 tok/s; **428.2 tok/s** drawn-draft opt-in on contributor rig (PR #9) | 256K verified | **Fast high-fidelity Qwen4 CUDA vision:** raw BF16/F32 mmproj mmap, streaming/resident FP16 weights, pooled workspace, pinned feeder, dynamic VRAM reserve, separate FP32-summed patch `W0/W1`; PRs #8-#10 (ask-link-before-load, lossless drawn drafts, 16-byte packed direct-link swaps); CUDA vision (resident): 480 tok 0.51 s encode / 1.09 s wall, 1024 tok 2.20 s encode / 2.68 s wall (first load +5.84 s); exact labels verified |
| Next (planned) | TBD | target 6,500 tok/s | target 500 tok/s | target 1M streaming | Remaining prefill gap ~46 ms; decode verify fusion, drafter retrain (dflash2 on 2x RTX PRO 6000 in progress), 1M int8 streaming, vision batch/streaming improvements, load-time and easy-update improvements |

## Reading the numbers

- All figures are from one reference rig: 2x Tesla V100-PCIE-16GB (`sm_70`,
  PCIe, 80 SMs), Xeon E5-1650 without AVX2, 16 GB host RAM, 200 W cap, ECC on,
  HBM stock 877.5 MHz, UnderVolta +200/+200, 85% chassis fans.
- Prefill = 4,096-token prompt, warm steady runs; Decode = 256-token code
  prompt, greedy T=0, strict `--no-relax`, DFlash2-B16 drafter, PLE keeper
  resident.
- `v0.1.0`/`v0.2.0`/`v0.3.0`/`v0.3.1`/`v0.3.2`/`v0.4.0`/`v0.5.0` releases are historical snapshots; the roadmap
  row is a goal, not a measured claim.
- Version labels are also used in the source `VERSION` file and printed by
  `beefast --version` / `beefast version`.

## Roadmap progress tracker

| Goal | Target | Best measured | Status |
| --- | ---: | ---: | --- |
| Prefill 4K | 6,000 tok/s | 8,148 tok/s (v0.4.0, PR #2) | **Reached** |
| Prefill 4K stretch | 6,500 tok/s | 8,148 tok/s (v0.4.0, PR #2) | **Reached - 125%** |
| Decode code prompt | 500 tok/s | 403.8 median / 422.1 peak | ~81% median - in progress |
| Context | 1M tokens | 256K verified (F16 KV) | 1M int8 streaming design/patches ready, not yet shipped |
| GPU vision | max quality BF16/FP32 on GPU, <1 s overall | CUDA vision (resident): 480 tok 0.51 s encode / 1.09 s wall, 1024 tok 2.20 s encode / 2.68 s wall (first load +5.84 s); exact labels verified | **Shipped in v0.5.0** - raw-mmproj BF16/F32 CUDA path, streaming/resident weights |
| Load time | faster startup | ~134-140 s prefill / ~164-177 s decode+serve cold | parallel rank load + ordered expert prefetch proposed |
| Easy updates | one-command update | manual git pull + rebuild | design report ready (`UPDATER_INVESTIGATION`); not yet in CLI |
| Drafter | higher E[tau] | E[tau] 9.68 (KO B16); Swift B8 tested 5.88 | DFlash2 retrain on 2x RTX PRO 6000 in progress (community) |
| More models | broader model support | Qwen4-35B-A3B only today | More model support coming soon |
