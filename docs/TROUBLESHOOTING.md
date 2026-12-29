# BeeFast Troubleshooting

Common problems and fixes for BeeFast on Tesla V100 / V100S Linux hosts.
Run `beefast doctor` first when available - it checks CUDA, build tooling, GPU
visibility, model files, and runtime environment. Use `beefast <cmd> --help`
for the exact flags in your installed version.

## Install and build problems

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Unsupported GPU` / no Volta GPU found | GPU is not a Tesla V100/V100S (`sm_70`) or driver is missing | Install a recent NVIDIA driver, confirm `nvidia-smi` lists Tesla V100 or V100S, retry `./install.sh` or run `beefast doctor` |
| `nvcc: not found` / CUDA 12.9 missing | CUDA toolkit not installed | Install CUDA 12.9 at `/usr/local/cuda-12.9` (build presets use `/usr/local/cuda-12.9/bin/nvcc`) or override compiler paths in the CMake preset, then rerun `./install.sh` |
| Configure error about `gold` linker | GNU gold missing | Install binutils/gold (`-fuse-ld=gold`) or adjust `CMAKE_EXE_LINKER_FLAGS` in a local preset copy |
| CMake/Ninja missing | Build tools not installed | Install CMake 3.25+, Ninja, GCC/G++ 13, Python 3; rerun `./install.sh` |
| Build killed / OOM during compilation | Host has 16 GB RAM and too many parallel jobs | Lower parallelism: `BEE_JOBS=2 bash scripts/bee-build.sh qwen4` or `ninja -C build-qwen4 -j2 vx` |
| Build takes very long | `engine_pf_gemm.cu` (~11 min on Xeon E5-1650) and cold build are slow | Let the first `bee-qwen4` build finish; later incremental builds with `ninja -C build-qwen4` or `scripts/bee-rebuild.sh vx` are much faster |
| `--version` prints `VoltaXceed 1.1.0` | Expected: BeeFast keeps the upstream brand/version string | Confirm compiled SMs include `70-real` and CUDA 12.9; `sm_70` is required for V100/V100S |
| Manual build fails on compiler paths | Presets hardcode `/usr/local/cuda-12.9/bin/nvcc` and `/usr/bin/c++` | Override on the CMake command line or edit a local preset; see `docs/BUILD.md` |

## Model and download problems

| Symptom | Cause | Fix |
| --- | --- | --- |
| `model files missing` / no GGUF found | Model shards not downloaded or path wrong | Run `beefast fetch` (downloads model/drafter via the BeeFast helper) or download the VTQ 1.1 4.0 bpw Swift-Qwen4-35B-A3B shards and DFlash2-B16 drafter manually; see `docs/QUICKSTART.md` and `docs/BUILD.md` |
| Only shard 1 or shard 2 present | Both model shards are required in one directory; pass shard 1 to the engine | Check shard 1 (~17.95 GB) and shard 2 PLE (~11.52 GB) sizes; ~28 GB total model disk needed |
| Drafter missing / decode falls back or fails | DFlash2-B16 directory or vocab file not set | Run `beefast fetch` or set `VX_DFLASH2_MODEL`, `VX_DFLASH2_VOCAB`, `VX_DFLASH2_BLOCK=16`; verify with `beefast doctor` |
| `VX_ASSETS_DIR` errors / popularity or vocab not found | Assets directory not configured | `beefast` sets env paths automatically; manual runs set `VX_ASSETS_DIR=/path/to/BeeFast/assets`. `beefast doctor` reports asset status |
| Infinite download slow or checksum fails | Network or partial download | Check disk space (~28 GB model + drafter), retry `beefast fetch`; resume-capable or manual download instructions in `docs/QUICKSTART.md` |
| Model loads but inspect shows unknown/missing tensors | Wrong model revision or corrupted shard | Re-download the VTQ 1.1 4.0 bpw Swift-Qwen4-35B-A3B files; `vx inspect` should report 912 tensors, 0 unknown, 0 missing |

## Memory and startup problems

| Symptom | Cause | Fix |
| --- | --- | --- |
| OOM / killed on a 16 GB host | Host RAM too tight, especially with PLE keeper locking ~11.5 GB | Stop other memory users; skip/stop the PLE keeper (`--no-mlock` or no keeper) if memory is tight, accepting slower warm-up; use `-j2` for builds |
| Slow first request / slow first load | Cold host page-in of the 11.52 GB PLE shard + model caches | Warm shard 2 (`cat` or `ple-keeper --once`) and let the first request warm caches; run 2-3 warm runs before timing; try the PLE keeper (`tools/ple_keeper.c`, see `docs/BUILD.md`) |
| Engine killed by Linux OOM killer | PLE keeper locks most of 16 GB RAM plus other processes | Check `dmesg`/`journalctl -k` for OOM; reduce host memory use, do not run keeper alongside another big process, or use keeper's `--no-mlock`/skip it |
| PLE warm-up repeats every run | Keeper not running or pages evicted | Start `ple-keeper` with enough `LimitMEMLOCK`/root (`--status-file`, `--threads 8`); it warmed 11.52 GB in ~26 s and locked it in ~0.8 s on the test rig |
| PLE `mlock` permission denied | memlock limit too low | Run as root or set `LimitMEMLOCK=12G` in a systemd unit; or use `--no-mlock`/skip keeper |
| Very low free RAM during serve | Engine + page cache + keeper on 16 GB host | Expect ~2.4-2.8 GB free while engine runs; close other apps; avoid simultaneous builds/serving |

## Runtime and server problems

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Address already in use` / port busy | Another BeeFast/server process using the port | Stop the old server or pick another port (`beefast serve --port ...`; see `beefast serve --help`); confirm with `ss -ltnp` |
| Cannot reach server from another machine | Bound to `127.0.0.1` (default) or firewall | If exposing on LAN, bind the intended host/interface and restrict with firewall; keep localhost default for safety. Check `beefast serve --help` |
| Server starts then exits / CUDA OOM | Another GPU job or wrong GPU count; 16 GB card can't hold dense full model | Ensure `nvidia-smi` shows no other compute apps; use 2x V100/V100S; check `beefast doctor`; context/model settings in `docs/CLI_AND_ENV.md` |
| `beefast serve` fails with unknown flags | Version mismatch between CLI and engine binary | Run `beefast doctor` and `beefast --help`; rebuild with `./install.sh` or run `./build-qwen4/vx serve --help` |
| Bench numbers much lower than README | Cold caches, no PLE residency, other jobs, thermal/clock cap, different cards | Warm up, run PLE keeper, stop other GPU work, verify SM/HBM stock and 200 W cap/ECC; see `docs/RESULTS.md` for exact flags and warm-run protocol. Results vary by card/rig |
| Command not found: `beefast` | Installer not run or `~/.local/bin` not in PATH | Re-run `./install.sh` from repo root or use `./scripts/beefast`/installed path printed by installer; add `~/.local/bin` to `PATH` if needed |

## Clock, ECC, and undervolt safety

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Xid 172` / `Xid 48` / `Xid 13` / ECC errors during long run | Unstable undervolt, overheating, or failing HBM | Stop the job immediately. Do not raise VFE offsets. Keep ECC on, check `nvidia-smi -q -d ECC,PAGE_RETIREMENT`; back GPU down (or to stock) and rerun a 300 s hard soak. On our rig GPU1 failed a 300 s soak at +300 (Xid 172 LRF SRAM error); GPU0 stayed +200 and both passed 300 s at GPU0 +200 / GPU1 +200. See UnderVolta |
| Temps high / power capped to 130 W | Guard thermal tiers at 65/70/75 C cap power (130/115/95 W); 79 C triggers guard shutdown latch | Improve fan/chassis airflow, ensure Fintek fan discovery/control or external cooling; wait for cooldown. 130 W cap at 65 C restores 200 W after ~120 s below 60 C on our rig |
| Unsure about undervolt offsets | Offsets are card-specific; matching vBIOS does not make an offset safe | Keep HBM clocks stock (V100 877 MHz; never OC memory), start at UnderVolta's uniform +100 floor, use `verify` + 300 s hard soak/calibration and back off on anomaly. Do not copy our +200/+200 blindly |
| `emergency.lock` / guard halted workloads | UnderVolta guard latched on ECC/Xid/thermal fault | Inspect UnderVolta logs and `nvidia-smi -q -d ECC,PAGE_RETIREMENT`; run `sudo bee-undervolt emergency-clear` after understanding cause (it refreshes the guard baseline via protection reconfigure). If real fault recurs at lower offset, revert to stock |
| Fan control missing | V100/V100S cards are passive; only Fintek F71889A (`f71882fg`) is auto-detected on our test box | Use UnderVolta's `v100-fan-max.sh --discover` to map PWM/RPM channels, or external chassis fan control; `FAN_PATH=skip` if unsupported |
| V100S behaves differently (no 1380 lock, 250 W, HBM ~1107) | V100S is untested; guard model policy differs from V100 | Keep V100S stock HBM (~1107 MHz; never lock to 1380 or treat as 877), use `V100S_POWER_CAP_W=250` / `V100S_SM_CLOCK_LOCK=skip`, start at +100 floor, verify + hard stress + calibrate (300 s soak), back off on any anomaly. No measured V100S savings are claimed |

## Still stuck?

- Run `beefast doctor` and capture its output.
- Include `nvidia-smi -q -d CLOCK,POWER,ECC,PAGE_RETIREMENT`, GPU model, driver/CUDA versions, exact command, and logs (`beefast` logs or `/var/log`/terminal output).
- Check `docs/BUILD.md`, `docs/RESULTS.md`, `docs/CLI_AND_ENV.md`, `AGENTS.md` (AI-agent installation/troubleshooting playbook), and `docs/MAINTAINERS.md` (contributor notes).
- This is experimental software provided as-is; validate outputs and check GPU health before trusting long runs. See `README.md` for safety and license notes.
