# Security Policy

## Supported versions

BeeFast is an experimental research fork provided as-is. Security fixes are
applied to the current `main` branch only; older snapshots and personal
forks are not supported.

## Reporting a vulnerability

Please do not open a public issue for a security vulnerability. Use GitHub
private vulnerability reporting (Security -> Advisories -> Report a
vulnerability) on:

https://github.com/VideoBeeYT/BeeFast

Include, when available:

- affected commit/version, operating system, driver/CUDA version, and GPU
  model (Tesla V100 / V100S);
- exact command or configuration and whether UnderVolta undervolting, a
  custom vBIOS payload, or the PLE keeper was active;
- minimal reproduction steps and relevant logs with secrets and personal
  data removed.

This is a volunteer project; reports are handled on a best-effort basis.
Please allow reasonable time for triage and a fix before public disclosure.

## Hardware and software risk (read before running)

- **Experimental software:** BeeFast is a fork of VoltaXceed/CUDAXceed with
  V100-specific changes. It may crash, produce wrong outputs, corrupt model
  state, or cause GPU resets. Validate outputs and keep ECC, thermal/power
  caps, and the UnderVolta guard/deadman enabled.
- **Undervolting and VBIOS payloads:** UnderVolta's RAM-only VFE override is
  loaded through the NVIDIA driver registry and is never flashed. Offsets are
  card-specific and imperfect validation can cause silent wrong results or
  hangs. Start from the uniform +100 floor, generate payloads only from your
  own vBIOS dump, run verification and a hard soak/calibration, and back off
  on any ECC/Xid/temperature anomaly. Never overclock HBM.
- **Power and cooling:** Tesla V100/V100S cards are passive. Ensure adequate
  chassis airflow, keep the configured power cap and ECC enabled, and stop on
  any overheating or hardware fault. V100S is untested by this project.
- **Host memory:** the PLE keeper can `mlock` about 11.5 GB of host RAM; on a
  16 GB host this can trigger OOM kills. Check available memory first.
- **Model and drafter files:** only download models/drafters from sources you
  trust. Verify checksums/sizes when published and never commit model files,
  firmware dumps, or payloads to the repository.
- **Network exposure:** `beefast serve` and the engine API are intended for
  local/trusted use. Binding to a non-loopback interface without a firewall
  or reverse proxy exposes the service to your network.

## Secrets and repository hygiene

Do not commit passwords, API tokens, SSH keys, cloud credentials, `.env`
files, private vBIOS dumps, or other secrets. The repository check
(`tests/check_repo.sh`) scans authored files for common secret patterns,
but automated checks are not a substitute for care. Report accidental
commits immediately; rotate any exposed credential first.

## Third-party components

Upstream and vendored components keep their own licenses and security
practices; see `LICENSE`, `NOTICE.md`, and `THIRD_PARTY_NOTICES.md`. Report
vulnerabilities in upstream VoltaXceed/CUDAXceed or third-party libraries to
their respective projects as appropriate.
