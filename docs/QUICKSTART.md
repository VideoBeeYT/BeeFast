# BeeFast Quick Start

This guide gets BeeFast running on a Linux host with 2x Tesla V100-16GB from a
fresh clone. For architecture and why BeeFast is fast, see
[README.md](../README.md); for build internals see [BUILD.md](BUILD.md); for
problems see [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Requirements

- Linux x86_64 with a recent NVIDIA driver (test rig: 580.196.07).
- CUDA 12.9 at `/usr/local/cuda-12.9` (`nvcc`), CMake 3.25+, Ninja,
  GCC/G++ 13, GNU gold linker, Python 3.
- **2x Tesla V100-16GB** (`sm_70`) tested. **V100S PCIe 32GB** is the same GV100
  ISA and expected to work, but is **untested** (no V100S performance claims).
- ~28 GB free disk for the model (17.95 GB core + 11.52 GB PLE shard) plus
  drafter (~790 MB) and build space.
- 16 GB+ host RAM recommended; 16 GB is tight because the PLE keeper locks
  about 11.5 GB in host RAM.
- Keep ECC on, stock HBM/SM clocks, and the UnderVolta guard/deadman if you
  use undervolting. Never overclock HBM.

## 1. Install (one command)

```bash
git clone https://github.com/VideoBeeYT/BeeFast.git
cd BeeFast
./install.sh
```

`./install.sh` builds the minimal Qwen4-only V100 (`sm_70`) binary
(`build-qwen4/vx`) and installs the `beefast` CLI as a symlink in
`~/.local/bin/beefast` (make sure `~/.local/bin` is on your `PATH`; use
`--prefix DIR` or `--system` for other install locations). It also builds the
PLE keeper (unless `--no-keeper`) and records paths in
`~/.config/beefast/config`.

Useful installer options (see `./install.sh --help` for all):

| Option | Meaning |
| --- | --- |
| `--prefix DIR` | CLI/prefix install directory |
| `--system` | System-wide install (`/usr/local/bin/beefast`) |
| `--skip-build` | Install/configure CLI without rebuilding |
| `--jobs N` | Build parallelism (use `2` on 16 GB hosts if OOM) |
| `--no-keeper` | Skip building the optional PLE keeper |
| `--model-dir DIR`, `--drafter-dir DIR` | Pre-seed model and drafter paths |
| `--port N`, `--ctx N` | Pre-seed default serve port/context |
| `--yes` | Non-interactive |

Upgrading later: `git pull` then `./install.sh` (incremental rebuild:
`BEE_PRESET=bee-qwen4 bash scripts/bee-rebuild.sh vx`, which targets `build-qwen4`, then `./install.sh --skip-build`).

## 2. Fetch model and drafter, then check

```bash
beefast fetch
beefast doctor
```

`beefast fetch` downloads the Swift-Qwen4-35B-A3B VTQ 1.1 4.0 bpw shards and the
DFlash2-B16 drafter into `~/models/beefast` and records paths in
`~/.config/beefast/config`. Options include `--model-only`,
`--drafter-only`, `--model-dir DIR`, `--drafter-dir DIR`, `--revision REV`,
`--no-verify`, `--dry-run`, `--yes`.

Manual Hugging Face sources verified in the fetch helper:

- Model: <https://huggingface.co/Lithreal/Qwen4-35B-A3B-SWFT-VTQ>, subfolder
  `Swift-Qwen4-35B-A3B-VTQ-4.0bpw-upstream-vtq11` (two shards).
- Drafter: <https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16>.
- Check the model/drafter cards for their own licenses/terms before
  downloading or redistributing weights.

Already have the files? Point BeeFast at them instead of downloading:

```bash
beefast config \
  --model-dir /path/to/model \
  --drafter-dir /path/to/dflash2_qwen4 \
  --write
# or set explicit files:
beefast config \
  --model /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf \
  --shard2 /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00002-of-00002.gguf \
  --drafter-vocab /path/to/dflash2_qwen4/qwen4_ko_vocab64k_ids.txt \
  --write
```

Expected model files (both shards in one directory; pass shard 1 to the engine):

- Core shard 1: `...-00001-of-00002.gguf`, 17,948,156,768 bytes.
- PLE / ngram shard 2: `...-00002-of-00002.gguf`, 11,520,258,272 bytes.
- Drafter: `dflash2_qwen4` directory (~790 MB) with
  `qwen4_ko_vocab64k_ids.txt`.

`beefast doctor` checks CUDA, build/binary, GPU visibility (`sm_70` V100/V100S),
model/drafter paths, assets and keeper/PLE status. Use `beefast doctor --json`
for machine-readable output; `--no-gpu` skips GPU probing.

## 3. Serve or benchmark

### Local HTTP server

```bash
beefast serve
```

Default OpenAI-compatible endpoint is `http://127.0.0.1:8094/v1` (change with
`beefast serve --port N --host ADDR`; context via `--ctx N`, default 262144 = 256K; benchmarks default to 4096 via `BEEFAST_BENCH_CTX`). Other flags: `--no-drafter`,
`--no-keeper`, `--extra-args "..."`, `--dry-run`. Manage it with:

```bash
beefast stop
beefast logs all --lines 100
beefast keeper status
```

Keep the default localhost binding unless you intend to expose the server; if
you bind a LAN address, protect it with firewall rules.

### Benchmarks

```bash
beefast bench all          # prefill + decode
beefast bench decode       # decode only
beefast bench prefill      # prefill only
```

Options: `--reps N`, `--max-tokens N`, `--out PATH`, `--ctx N`, `--no-keeper`,
`--no-drafter`, `--dense-all`, `--dry-run`. Results and exact methodology are in
[RESULTS.md](RESULTS.md). Use `--no-keeper` on memory-tight hosts.

### Optional PLE keeper

On 16 GB V100s the 11.52 GB PLE table lives in host page cache. The optional
keeper warms it and `mlock()`s it so it stays resident:

```bash
beefast keeper start     # add --threads N, --no-mlock, --timeout S
beefast keeper status    # --json for machine output
beefast keeper stop
```

The keeper locks ~11 GB of host RAM. Do not run it next to another large memory
user; skip it (`--no-keeper` / `--no-mlock`) if memory is tight and accept
slower warm-up.

### Run as a self-healing systemd service

Host RAM is tight (especially on 16 GB hosts with the PLE keeper locked), so the
server can be OOM-killed under pressure. A plain `Type=simple` unit without
`Restart=` then stays dead and every request returns 502 until it is started by
hand. Use a wrapper script for the environment/flags, and add restart and OOM
protection to the unit:

```ini
# /etc/systemd/system/beefast-harness.service
[Unit]
Description=BeeFast Qwen4 harness serve (127.0.0.1:8094)
After=network-online.target beefast-ple-keeper.service
Wants=beefast-ple-keeper.service

[Service]
Type=simple
User=gabriels
WorkingDirectory=/home/gabriels/BeeFast
ExecStart=/home/gabriels/BeeFast/run-harness-8094.sh
Restart=on-failure
RestartSec=10
OOMScoreAdjust=-500

[Install]
WantedBy=multi-user.target
```

`Restart=on-failure` + `RestartSec=10` brings inference back automatically after
an OOM kill or crash; `OOMScoreAdjust=-500` makes the kernel prefer other
processes (such as the PLE keeper or page cache) over the inference server if
memory runs out. Apply the same keys to an existing unit with a drop-in:

```bash
sudo mkdir -p /etc/systemd/system/beefast-harness.service.d
sudo tee /etc/systemd/system/beefast-harness.service.d/override.conf <<'EOF'
[Service]
Restart=on-failure
RestartSec=10
OOMScoreAdjust=-500
EOF
sudo systemctl daemon-reload
```

`Restart=` takes effect for future exits right after `daemon-reload`. To apply
the OOM score to an already running process without restarting the server:

```bash
echo -500 | sudo tee /proc/$(pgrep -x vx | head -1)/oom_score_adj
```

## Configuration

`beefast` stores settings in `~/.config/beefast/config` (override with
`$BEEFAST_CONFIG` or `$XDG_CONFIG_HOME`). Keys include `BEEFAST_REPO`,
`BEEFAST_BIN`, `BEEFAST_KEEPER_BIN`, `BEEFAST_ASSETS_DIR`, `BEEFAST_MODEL_DIR`,
`BEEFAST_MODEL`, `BEEFAST_MODEL_SHARD2`, `BEEFAST_DRAFTER_DIR`,
`BEEFAST_DRAFTER_VOCAB`, `BEEFAST_HOST`, `BEEFAST_PORT` (default 8094),
`BEEFAST_CTX` (default 262144 = 256K), `BEEFAST_BENCH_CTX` (default 4096), `BEEFAST_STATE_DIR`, `BEEFAST_LOG_DIR`.
Environment variables with the same names override the config file.

```bash
beefast config --show-paths
beefast config --port 8095 --ctx 8192 --write
beefast edit-config
```

## Advanced manual build

If you prefer not to use `./install.sh`:

```bash
cmake --preset bee-qwen4
ninja -C build-qwen4 -j6 vx
export VX_CPU_ISA=scalar
./build-qwen4/vx --version
./build-qwen4/vx inspect /path/to/Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00001-of-00002.gguf
```

Then invoke `./scripts/beefast ...` directly or follow the raw `vx` commands in
[BUILD.md](BUILD.md) and [RESULTS.md](RESULTS.md).

## Safety checklist

- Never overclock HBM (V100 stays 877.5 MHz stock; V100S stock ~1107 MHz).
- Keep ECC on, 200 W cap on V100, 85% chassis fans, and UnderVolta's guard/deadman
  armed when serving/benchmarking.
- Undervolt offsets are per card (our rig: GPU0 +200 / GPU1 +200); start new
  cards at UnderVolta's uniform +100 floor, verify, run a 300 s hard soak, and
  back off on any anomaly. V100S undervolting is untested here.
- 30 s install-time test temperatures are not sustained; run full 300 s soaks
  before persisting offsets.
- Experimental software provided as-is; no warranty. Validate outputs and
  check GPU health (`nvidia-smi -q -d ECC,PAGE_RETIREMENT`, `journalctl -k`) before
  trusting long runs.

Next: [TROUBLESHOOTING.md](TROUBLESHOOTING.md) if anything fails, or
[RESULTS.md](RESULTS.md) for the measured numbers and flags.
