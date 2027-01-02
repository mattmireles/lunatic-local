# M4 Max float-floor PTQ1_0 decode-GEMV relay (ff, Plan 003 Phase 0B)

**Date:** 2027-01-02 PT
**Host:** m4-max-studio, Apple M4 Max (32 GPU cores), 36 GiB UMA, macOS 27.3.1 (26C91).
**Plan revision:** `origin/coord/plan-003-metal caa1b0f733924ce896645724bc9cb050be83d1f0` fetched and read in isolation; M4 working branch pinned at `e732c97653b192eb3dbd0a0191c71902549dbcbf`.
**Status:** Qualifying M4 run complete; **negative result** (does not beat M4 baseline custom kernel or Prism). M2 retains kernel ownership; no production files changed.

## Inputs and method

- Bonsai GGUF `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (5,993,834,848 B, SHA-256 `929560ec…dbbe`); verified shared #82 decode inputs copied fresh into the run directory (`decode/`, manifest SHA-256 `9cb932e4…`).
- Coordinator-staged corrected float-floor source `/tmp/p003-ff-check-xblbIadm`:
  - `ff.metal` SHA-256 `cb6a7348cbc2ff730d9124424a4aaff1fe551e6dcd72a55f1611affeeef7e984`
  - `ffhost.mm` SHA-256 `b210f27e1ec456cf38203420e77b3454f07313b4441cde0d65104e902f951e8e`
  - `ffrun.py` SHA-256 `a8c0849faba23847047e2cd506398d0b1d9f4f8de79239dcf8bfb0d6dacb9b20`
- Only the two known M2 literals were changed in the copied `ffrun.py` (`GGUF` → M4 checkpoint, `COMMON` → fresh `decode/`); `path-patches.txt` records them. `ffhost` built with `xcrun clang++ -fobjc-arc -std=c++17 -O3 ffhost.mm -framework Metal -framework Foundation -o ffhost`. Run was executed via the M4 standard runner (`scripts/m4_relay.py` + `m4_run_guard.py`) in fresh directory `relay/20270102T113526Z-ff-m4-r1`, under `/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock` + `heavy.sh --quiet --wait 7200` + `monitor mem.csv` + 0.5 s pressure watchdog:
  ```sh
  M4_PY ffrun.py ./ffhost ff.metal ff --reps 21 > run.log 2> run.err
  ```
  No overlapping GPU job on M4. The harness counts `x_sums` every timed dispatch, poisons and verifies all copies on warmup/first/last timed output, returns raw `gpu_us` and `wall_us` arrays (21 reps), verifies full-row oracle L2 ≤ 0.002, and saves one `out_K_N.f32` per shape. Raw `.f32`, `weights.bin` and compiled host remain in scratch; `digests.sha256` records all hashes.
- Post-run independent signed check: `caa1b0f7 half-mask/check_outputs.py` (SHA-256 `a396cc5c…`, manifest `9cb932e4…`) via `verify-caa1b0f`; `runs/ff-m4-r1/signed-check.json`.

## Results (M4, same shared inputs; per-matrix values divide dispatch by copies)

| Shape | count | copies | ff µs/matrix median (min–max) | GB/s | ff count GPU ms | baseline mv1 GPU µs | Prism median µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blk.11.attn_k.weight` K5120 N1024 | 32 | 235 | 11.93 (11.90–24.64) | 96.1 | 0.38 | 10.98 | 5.11 |
| `blk.0.attn_gate.weight` K5120 N6144 | 48 | 40 | 71.44 (71.34–73.28) | 96.3 | 3.43 | 54.91 | 30.36 |
| `blk.0.attn_qkv.weight` K5120 N10240 | 48 | 24 | 119.02 (118.92–122.17) | 96.4 | 5.71 | 108.22 | 52.22 |
| `blk.11.attn_q.weight` K5120 N12288 | 16 | 20 | 142.85 (142.65–146.80) | 96.3 | 2.29 | 96.53 | 82.20 |
| `blk.0.ffn_gate.weight` K5120 N17408 | 128 | 14 | 202.35 (202.09–207.40) | 96.3 | 25.90 | 128.76 | 70.15 |
| `output.weight` K5120 N248320 | 1 | 1 | 2886.88 (2883.33–2961.21) | 96.3 | 2.89 | 2069.13 | 1116.88 |
| `blk.0.ssm_out.weight` K6144 N5120 | 64 | 40 | 71.09 (71.00–141.20) | 96.8 | 4.55 | 66.85 | 34.66 |
| `blk.0.ffn_down.weight` K17408 N5120 | 64 | 14 | 196.84 (196.44–201.38) | 99.0 | 12.60 | 174.35 | 113.39 |

- **Count-weighted sums (401 projections):** ff **57.744 ms** median GPU (57.662 ms min-dispatch envelope); synchronous **wall median 61.647 ms** (per-shape `wall_med/copies` joined in `comparison.json`). M4 same-inputs baseline custom `mv1` **43.714 ms** GPU / 47.345 ms wall; Prism **25.013 ms** median wall.
- **Accuracy (caa1b0f7 checker):** all 8 `ok=true`, max relative L2 **4.08e-6** (`ffrun` full-row oracle max 3.82e-6 on sampled output; worst per-shape `ffn_down` rel_l2 3.82e-6); head last 512 real rows checked `ok=true`. `ffrun` asserts finite, length N, full-row L2 ≤ 0.002; `sums_timed=true` and `verified_copies=copies` for all 8 shapes. Output SHA-256 digests are in `res_ff.json` and `runs/ff-m4-r1/digests.sha256`.
- **Raw timing order:** all 21 `gpu_us` and `wall_us` samples per shape are preserved in `res_ff.json` (and copied into `comparison.json.rows`); warmup/first/last copy verification is in `ffhost.mm` and passed. First/last outputs were verified bit-identical across copies (`verified_copies` includes 512-tail copies; head copies=1).
- **Monitor:** samples=26 over 2.637 s of harness wall; pressure min/max 1; swapouts 689480→689480 (delta 0); swapins 232399→232399 (delta 0); compressed pages 65615→65613; monitor process columns are the Python parent (ffrun), so its process max 0.65 GiB phys / 0.69 GiB peak excludes the GPU child; system wired max 4.493 GiB (first 4.085 GiB). The run is short and isolated under both locks.

## Decision

**Reject ff on M4 as a projection-path win; negative result.** It is slower than both M4 baseline `mv1` and Prism (57.74 vs 43.71 vs 25.01 ms) and far above the 22.31 ms joint budget (27.91 ms Q4-only). The M4 relay is complete and M4 holds further GEMV unless a new high-count candidate is staged. No production change.

## Receipts

- `runs/ff-m4-r1/{res_ff.json,signed-check.json,run_manifest.json,run.log,mem.csv,pressure.log,digests.sha256,source.orig.sha256,source.sha256,path-patches.txt}` (raw `.f32`/`weights.bin`/`ffhost` stay in scratch).
- `comparison.json` (per-shape GPU/wall/accuracy join against mv1/Prism + raw arrays), `scripts/{ff.metal,ffhost.mm,ffrun.py,m4_relay.py,m4_run_guard.py}`.
