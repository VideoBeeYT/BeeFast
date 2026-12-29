# tools

## ple_keeper.c

Optional Linux helper that keeps the Qwen4 shard-2 per-layer-embedding (PLE)
table resident in host page cache. On 16 GB V100 cards the table (about
11.52 GB) cannot live in VRAM, so BeeFast maps it from the GGUF shard. The
keeper reads every page once, calls `mlock()` so the pages are not evicted
between runs, and writes a small JSON status file.

Build:

```bash
gcc -O2 -Wall -Wextra -pthread -o ple-keeper ple_keeper.c
```

Usage:

```bash
ple-keeper [--path SHARD2.gguf] [--status-file FILE] [--threads N]
           [--once] [--check] [--no-mlock] [--min-size BYTES]
```

- Default `SHARD2.gguf` is `Swift-Qwen4-35B-A3B-VTQ-4.0bpw-00002-of-00002.gguf`
  in the current directory; pass `--path` to point at your shard 2 explicitly.
- `--threads N` sets parallel warm-up threads (1-32).
- `--check` prints `mincore()` residency and exits without warming or locking.
- `--once` warms and (unless `--no-mlock`) locks, then unlocks and exits.
- `--no-mlock` warms the pages without locking them.
- `--min-size` guards against passing the wrong file (default 10 GiB).
- Locking requires a sufficient memlock limit. On the test rig a systemd unit
  used `LimitMEMLOCK=12G`; root works as well.

Example from the test rig (11,520,258,272 bytes):

```text
ple-keeper: warmed 11520258272 bytes in 25.86 s (resident 100.0%)
ple-keeper: locked 11520258272 bytes, resident 100.00% (mlock ok, 0.761 s)
```

Caveats:

- This locks about 11 GB of host RAM, most of a 16 GB machine. Do not run it
  together with another large memory user.
- It is a benchmark/startup aid, not required to build or run BeeFast.
- Warming alone is not enough if another process evicts the pages; the decode
  result used the keeper's locked mapping.
- The keeper is Linux-only and has no GPU code.
