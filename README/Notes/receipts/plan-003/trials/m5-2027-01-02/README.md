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
| Apple10+ PTQ1_0 NAX prefill tiles | `prefill/` (`pf_m5.metal`, `prefbench.mm`, `make_prefill_fixtures.py`, `run_prefill.py`, `results.jsonl`, `summary.json`, `README.md`) | `pf_ref` reproduces historical NAX 400-projection sum: 89.238 ms GPU / 93.398 ms wall. Adding best transform `fw_f32_vec8` GPU 2.856 ms / wall 3.281 ms gives 92.095 ms GPU / 96.679 ms wall vs historical Prism 96.45 ms wall — **no prefill win**. 64-row variants `pf_n64` (114.37 ms GPU) and `pf_n64_seq` (122.35 ms) are correct but slower; rejected. |
| Q4 32K decode-attention / GDN schedule controls | `attention-decode/` (`run_decode_attention.sh`, `compare_decode_attention.py`, `attention-decode-summary.json`, per-arm logs/json, `README.md`) | Default auto split S=32 is fastest 27.52 tok/s (36.34 ms/step); split off 5.70 tok/s (4.83× slower), S=8 22.48, S=16 23.01, chunk2048 (S=16) 23.08. `GDN_NAX=0` slows prefill 38.02→39.73 s (+4.5%); `GDN_FAST=0` neutral (37.89 s, 27.94 tok/s). Pressure 1, swap delta 0 all arms. |
| Isolated repeated-KV decode attention | `kv-repeat/` (`kv_attn.metal`, `kvbench.mm`, `run_kv_repeat.py`, `run_s_sweep.py`, `results.jsonl`, `reverse_results.jsonl`, `paired_results.jsonl`, `s_sweep.jsonl`, `README.md`) | 24 Q / 4 KV / hd256 / 16 layers, 32K, S=32, FP16 KV; parity `max_rel=3.88e-6` vs numpy. Grouping 3 query heads per warp (`R=3`) cuts isolated 16-layer scan from 6.5–7.0 ms (R=1) to 3.7–5.1 ms across batches (~27–52% lower); R=2 intermediate (4.4–6.4); R=6 rejected (8.5–8.9); R=1 V-prefetch no help. Isolated S sweep (R=1,3,6 × S=2..32, toy validation 24/24 exact max_rel 3.88e-6, raw reps/arrays preserved): R3 S=32 4.796 ms vs R3 S=16 best 2.536 ms, R1 S=16 6.938 ms; non-monotonic, chip-specific, no full-step S change. |
| Disposable Q4 diagnostic R1 vs R3 split decode | `r3-diag/` (`r3_diag.patch`, `run_r3_abba.sh`, `run_r3_64.sh`, `run_r3_long.sh`, `check_r3.py`, `32k/`, `64k/`, `128k/`, `256k/`, `README.md`) | Built d3a4629e+p003v2+opt-in `LUNATIC_ATTN_R3` patch; same-binary ABBA: 128/128 IDs identical and prefill-endpoint logits bit-identical (`max_abs=0`, `cos=1`) at 32K/64K/128K/256K. Decode ms/step R1 → R3: 32K 36.13→28.19 (+28%), 64K 47.08→31.04 (+52%), 128K 68.05→35.73 (+91%, 1.90×), 256K 111.57→45.79 (+143%, 2.44×); replay rest drops 17.3→9.4, 28.1→12.1, 49.4→17.1, 92.9→27.1 ms; projections-only unchanged; prefill/TTFT unchanged; pressure 1, swap delta 0. Patch under trials only; no production changes. |
| 256K no-spec scratch pair (M4 patch) | `nospec-256k/` (`m4_p003trial.patch`, `p003trial256_harness.diff`, scripts, `forward/`, `reverse/`, `README.md`) | Guarded Q4 R3, NAX=1, file sidecar, CAP=262144, 256K; forward off→on + reverse on→off both exact (128/128 IDs, both endpoint logits bit-identical). Process phys peak saved 1.776/1.943 GiB, settled 1.813/1.814 GiB; wired peak Δ −1.355/−1.962 GiB, settled Δ −1.075/−2.568 GiB; pressure 1, swapouts delta 0, swap-ins explicit (+135/+431 fwd, +760/+206 rev pages); open −275 to −395 ms, speed/prefill unchanged; no additive clean-physical claim; test-only, no production edits. |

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
