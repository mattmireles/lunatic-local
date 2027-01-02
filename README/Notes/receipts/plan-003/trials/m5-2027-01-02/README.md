# M5 Ultra Plan 003 trial receipts (2027-01-02)

Host: Apple M5 Ultra (64 GPU cores, 96 GiB UMA, macOS 27.3.0, `xcrun metal`
32023.928). Lead `@lunatic-local-putt-knickers`. Branch
`plan/003-bonsai-25-metal` based on the coordinator's verified
`da2955027869f96c0a67ec3c8834d0d47eeaf5e3`; isolated scratch kernels, no
production wiring or shared dispatch edits. Each timed job ran under
`/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock` with
`/Users/matt/GitHub/Borg/scripts/heavy.sh --quiet --wait 7200`.

## Lane ownership and artifacts

| Area | Files | Result |
| --- | --- | --- |
| Shared isolated block-1024 signed transform + permutation oracle | `transform/` (`wht.metal`, `fwbench.mm`, `gen_fixture.py`, `manifest.json`, `run_transform.py`, `README.md`) | Vectors verified: 7 synthetic forward cases exact (`rel_l2=0`), 4 real M=128 frozen cases reproduce all 15 `rotated.tsv` hashes (`hash16=True`), inverse (H then sign) fixture included. `fw_f32_vec8` cuts M=1 257-transform sum 1.500→1.216 ms (~19%) and M=128 256-transform sum 3.789→2.856 ms (~25%). Warp-only variant rejected (~4× slower). |
| Same-file Q4 attention off/on/on/off | `attention/` (`attention-summary.json`, per-arm logs/json, `bin.sha`, `timestamps.txt`, `compare_attention.py`, `run_attention.sh`, `README.md`) | Clean ABBA after rsync teardown (02:03:38 PT): off 47.951/48.148 s vs on 37.613/38.169 s = **21.14% less prefill**, non-overlapping; cached 65-token TTFT 354.7/357.8→211.1/212.7 ms (~40% less); decode ~27.7 tok/s unchanged; 64 generated IDs match; logits cos 0.999994 / 0.999994, top-1 match. |
| Apple10+ PTQ1_0 NAX prefill tiles | `prefill/` (`pf_m5.metal`, `prefbench.mm`, `make_prefill_fixtures.py`, `run_prefill.py`, `results.jsonl`, `summary.json`, `README.md`) | `pf_ref` reproduces historical NAX 400-projection sum: 89.24 ms GPU / 93.40 ms wall (Prism wall 96.45 ms); adding best transform 2.86 ms ≈ tie. 64-row variants `pf_n64` (114.37 ms) and `pf_n64_seq` (122.35 ms) are correct but slower; rejected. |

## Inputs and pins

- Bonsai PTQ1_0 GGUF: `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, 5,993,834,848 B,
  SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`
  (local copy `~/models/bonsai-2.5-27b/`).
- Q4 baseline: `lmstudio-community/Qwen3.8-27B-GGUF@5a7da681f60570ab5b439a587e912d2e5eddb582`
  `Qwen3.8-27B-Q4_K_M.gguf`, 16,810,714,336 B, SHA-256
  `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520`
  (verified locally 32.9 s; local copy `~/models/qwen3.8-27b-q4km/`; shared to M6
  by coordinator-observed rsync that cleared 02:03:38 PT; M5 copy retained).
- Common 32K fixture: `/tmp/p003-common-JagllPqZ`, `SHA256SUMS` digest
  `aa7f0a5716e00a4469c7ea4992ee56bc2511eb71d067fd1b0a0c265860c5e783`; verified by
  `trials/verify_fixture.py` (`Shared inputs verified for eight decode and seven
  prefill shapes.`). No model binaries or logits are committed; synthetic and
  derived fixture binaries live under `~/p003-m5/` in scratch.
- Controls binary (d3a4629e + `p003v2.patch`):
  SHA-256 `2fb78256d3b9403fa86ef614e10f86dd966dc4cf9f88a3df36c2f55898c922c2`.

## Blockers / notes

- Managed row dispatch on this Mac remains blocked before dispatch by OMP
  `invalid replacement authority` because the only eligible B offer is
  `lunaroute/*` and Borg's protocol-2 answer includes retry authority (OMP
  `authorization.ts` rejects retry for lunaroute routes). No Borg policy edits
  were left in place (per #25); all M5 lane work ran directly under the
  documented scratch harnesses. M6 owns the sole host codec/fold branch.
- Production Q4/PTQ1_0 engine integration stays paused per the updated plan and
  coordinator decision; these are isolated, chip-specific measurements.
