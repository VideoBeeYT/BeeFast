# BeeFast NOTICE and Attribution

BeeFast is an independent, experimental performance fork maintained by
VideoBeeYT (https://github.com/VideoBeeYT). It is not affiliated with or
endorsed by the upstream VoltaXceed or CUDAXceed authors.

## Upstream

- **VoltaXceed v1.1.0** - Copyright (c) 2026 wjsghk7664 - MIT License.
  Upstream repository: https://github.com/wjsghk7664/VoltaXceed
- **CUDAXceed v1.1.0** - Copyright (c) 2026 wjsghk7664 - MIT License.
  Upstream repository: https://github.com/wjsghk7664/CUDAXceed
- Upstream base commit recorded on the server snapshot:
  `f4e014eb86e4bec1faa93aeb49112311f9664995`
  (`chore(v1.1.0): sync from CUDAXceed 004280d ...`).

The upstream MIT license text is preserved verbatim as Part 1 of
[`LICENSE`](LICENSE). Upstream copyright and license notices in source files
and vendored third-party components are left in place.

## BeeFast fork additions

Original BeeFast additions (kernel, loader, build-system, tooling and
documentation changes authored for this fork) are Copyright (c) 2026
VideoBeeYT and are released under the BeeFast Fork License in Part 2 of
[`LICENSE`](LICENSE): MIT terms plus the Anthropic/Claude limited exclusion used by
the companion UnderVolta project: Claude may not train on, scrape, or ingest
the code, but may help a human user who explicitly asks for install/use help.

The exclusion is scoped to the BeeFast additions only. It does not modify,
limit, or replace the upstream MIT license covering VoltaXceed/CUDAXceed
code, and it does not modify any third-party license. The snapshot was taken
from the BeeFast working tree on 2026-12-29, including the then-uncommitted
fixes in `src/prefill/pf_engine.cuh` and `src/prefill/tpep_pf_ops.cu`.

## UnderVolta

UnderVolta (https://github.com/VideoBeeYT/UnderVolta) is the companion
project for RAM-only VFE undervolting and the V100 guard/deadman on the test
rig. Its license text (MIT plus Anthropic/Claude limited exclusion) is the model for
Part 2 of [`LICENSE`](LICENSE). No UnderVolta firmware payloads, server
configuration, credentials, or secrets are included in this repository.
Undervolting is optional and card-specific; see the safety notes in
[`README.md`](README.md) and use UnderVolta's own verification and stress
tools before trusting any offset.

## Third-party components

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the full list of
third-party components and licenses (httplib, nlohmann/json, minja, stb,
llama.cpp/ggml-derived code, Strata, BASALT, sparkDash prompt texts, FITQ,
and others). Their license files under `third_party/` are kept intact.

For ASCII-only documentation, Unicode punctuation and a few non-ASCII names
in `THIRD_PARTY_NOTICES.md`, `docs/CLI_AND_ENV.md`, and
`docs/PRECISION_MODES.md` were normalized to plain ASCII equivalents; the
authoritative third-party license texts in `third_party/` were not modified.
The remaining upstream source and test files keep their original bytes
(including UTF-8 comments/strings where present).

## Not included in this snapshot

Model weights, drafter weights, compiled binaries, build directories, server
logs, credentials, research scratch dumps (`ports/`), and other large or
private materials are excluded from this repository. The benchmark prompts
under `benchmarks/` are included for reproducibility under the terms listed
in `THIRD_PARTY_NOTICES.md`.
