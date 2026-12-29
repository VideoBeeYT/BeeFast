# Contributing to BeeFast

BeeFast is an experimental VoltaXceed v1.1.0 fork focused on
Swift-Qwen4-35B-A3B VTQ inference on Tesla V100 (and eventually V100S)
systems. Contributions are welcome, but this is a narrow, measured fork:
please keep changes small, reproducible, and honest about measurements.

## Quick rules

- Keep authored docs and scripts pure ASCII with LF line endings. Do not
  "ASCII-fy" upstream source/tests or vendor files unnecessarily.
- Never commit models (`*.gguf`), drafters, vBIOS dumps, payload binaries,
  build directories, compiled binaries, caches, logs, `.team/`, credentials,
  or other secrets.
- Do not invent, round up, or cherry-pick benchmark numbers. Always state the
  rig, flags, warm-run protocol, and whether results are median/peak.
- Preserve upstream MIT notices and third-party licenses in `LICENSE`,
  `NOTICE.md`, and `THIRD_PARTY_NOTICES.md`. New BeeFast code follows Part 2
  of `LICENSE`.
- Hardware safety: ECC stays on, HBM stays stock, keep the power cap and
  chassis fan control active, and keep the UnderVolta guard/deadman armed.
  Never disable ECC or overclock HBM for a benchmark.
- Do not run heavy GPU benchmarks while another server or benchmark is
  active, and do not include secrets in issues or logs.

## Local checks before opening a PR

From the repository root (Linux or Git Bash on Windows; no GPU required):

```bash
bash tests/check_repo.sh
# equivalent:
python3 tests/check_repo.py
```

The offline check validates required files, markdown links, ASCII/LF rules,
secret/binary hygiene, shell syntax (`bash -n`), Python helper compilation,
safe `scripts/beefast --help` / `doctor` smoke tests without a GPU,
`install.sh --help`, results-number consistency across README/docs/image
generator, and documented quickstart CLI syntax.

If you have a CUDA/V100 environment and changed engine code, also build and
test there:

```bash
cmake --preset bee-qwen4
ninja -C build-qwen4 -j6 vx
./build-qwen4/vx --version
```

Then run `verify`/smoke tests and record benchmark numbers with the protocol in
`docs/RESULTS.md`.

## Pull request checklist

- [ ] `bash tests/check_repo.sh` passes.
- [ ] Authored docs/scripts are ASCII + LF; no large binaries/build outputs
      or secrets are tracked.
- [ ] Docs/README updated for user-visible CLI/build/config changes.
- [ ] Results claims cite rig, flags, and warm-run conditions; targets are
      only marked reached with real 300 s soak / verification evidence.
- [ ] Hardware safety rules (ECC, stock HBM, power cap, guard) respected.
- [ ] License/notice obligations preserved.

## Reporting bugs and security issues

- Bugs/feature requests: open a GitHub issue with environment details
  (GPU model, driver/CUDA, exact command, logs).
- Security or sensitive hardware-safety issues: follow `SECURITY.md` and use
  private GitHub vulnerability reporting instead of a public issue.

## License

By contributing, you agree that upstream portions remain under the upstream
MIT license and original BeeFast additions are licensed under the BeeFast
Fork License in Part 2 of `LICENSE` (MIT terms plus the Anthropic/Claude
exclusion described in `NOTICE.md`).
