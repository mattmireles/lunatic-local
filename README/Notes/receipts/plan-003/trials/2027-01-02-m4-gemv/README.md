# M4 Max PTQ1_0 decode-GEMV handoff (mv_v3, Plan 003 Phase 0B)

**Date:** 2027-01-02 PT
**Host:** m4-max-studio, Apple M4 Max (32 GPU cores), 36 GiB UMA, macOS 27.3.1 (26C91).
**Plan revision:** read `ea7b4267e752c2aa9faa16d51cbfe0321291b742`; fork base `d3a4629e22195eab76db4557c7ed15984190c87f`.
**Status:** Qualifying M4 run complete; **negative result** (does not beat M4 baseline custom kernel or Prism). No production files changed.

## Inputs and method

- Bonsai GGUF `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (5,993,834,848 B, SHA-256 `929560ec…dbbe`).
- Shared #82 decode inputs copied to scratch and checksum-verified: `decode-inputs/{act_5120.f32,act_6144.f32,act_17408.f32,shapes.json,checksums.sha}`. `shapes.json` contains all 8 frozen decode shapes and offsets; sum of `count` is 401. `verify_fixture.py` also verified all 15 rotated prefill/decode hashes on M4.
- Corrected M2 scratch relayed by the coordinator at `/tmp/p003-signed-s6w2AvBZ` (`v3.metal`, `v3host.mm`, `v3run.py`); copied into scratch, only `GGUF`/`COMMON` constants changed to M4 paths. Exact commands run (under `/usr/bin/lockf -k -t 300 /tmp/qween-gpu.lock` + `heavy.sh --quiet --wait 300`):
  ```sh
  xcrun clang++ -fobjc-arc -std=c++17 -O3 v3host.mm -framework Metal -framework Foundation -o v3host
  v3run.py: GGUF=/Users/mattmireles/GitHub/lunatic-local/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf
              COMMON=/Users/mattmireles/GitHub/lunatic-local/tmp/p003-m4/decode-inputs
  ../venv/bin/python v3run.py mv_v3 --reps 21 > mv_v3.log
  python3 -B half-mask/check_outputs.py <GGUF> <decode-inputs> mv_v3 > signed-check.json
  ```
  Local Python 3.9 + NumPy 2.0.2. Table build and activation sums are excluded from reported GPU timings (optimistic GPU only, per M2 harness); no `monitor` memory/pressure counters were captured for this short isolated GPU-only harness.
- Every `out_K_N.f32` was checked with the coordinator's independent signed scalar oracle (`/tmp/p003-verify-0dwIt8Ec/half-mask/check_outputs.py`, GGUF, `decode-inputs`); `runs/mv_v3/signed-check.json`. Output vector hashes are in `runs/mv_v3/digests.sha256`; `.f32` vectors and `tiles.bin` stay in scratch, not Git.

## Results (M4, same shared inputs)

| Shape | count | copies | mv_v3 µs/median (GB/s) | mv_v3 count ms | baseline custom mv1 GPU µs | mv1 count GPU ms | Prism median µs | Prism count ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `blk.11.attn_k.weight` K5120 N1024 | 32 | 235 | 9.08 (126.3) | 0.29 | 10.98 | 0.35 | 5.11 | 0.16 |
| `blk.0.attn_gate.weight` K5120 N6144 | 48 | 40 | 53.40 (128.9) | 2.56 | 54.91 | 2.64 | 30.36 | 1.46 |
| `blk.0.attn_qkv.weight` K5120 N10240 | 48 | 24 | 88.96 (128.9) | 4.27 | 108.22 | 5.19 | 52.22 | 2.51 |
| `blk.11.attn_q.weight` K5120 N12288 | 16 | 20 | 106.67 (129.0) | 1.71 | 96.53 | 1.54 | 82.20 | 1.32 |
| `blk.0.ffn_gate.weight` K5120 N17408 | 128 | 14 | 152.26 (128.1) | 19.49 | 128.76 | 16.48 | 70.15 | 8.98 |
| `output.weight` K5120 N248320 | 1 | 1 | 2132.30 (130.4) | 2.13 | 2069.13 | 2.07 | 1116.88 | 1.12 |
| `blk.0.ssm_out.weight` K6144 N5120 | 64 | 40 | 56.33 (122.2) | 3.60 | 66.85 | 4.28 | 34.66 | 2.22 |
| `blk.0.ffn_down.weight` K17408 N5120 | 64 | 14 | 207.10 (94.1) | 13.25 | 174.35 | 11.16 | 113.39 | 7.26 |

- **Count-weighted sums (401 projections):** `mv_v3` **47.311 ms** median GPU; weighted per-shape optimistic envelope (sum of per-shape min dispatch × count; per-shape `mv_v3_us_min` in `comparison.json`) **47.166 ms**; M4 baseline custom `mv1` **43.714 ms** GPU / 47.345 ms wall; Prism `project` **25.013 ms** median synchronous wall. Same frozen inputs, same FILE-ISOLATED weight copies (~256 MiB target), same 8 shapes; mv_v3 counts omit table build and activation sums, so this is already optimistic for mv_v3. Monitor memory/pressure counters were not captured for this short isolated harness.
- **Accuracy (independent signed oracle):** all 8 shapes pass (`ok=true`), relative L2 `1.23e-7..2.95e-7`, `attn_k` row0 `-0.451356` (expected `-0.451355`), head row0 `4.586427` (expected `4.586428`), 401 coverage. Baseline custom `mv1` also passes all 8 (`runs/baseline_mv1/baseline_signed.json`).
- mv_v3 wins on `attn_k`, `attn_gate`, `attn_qkv`, `ssm_out`, but loses on the high-count `ffn_gate` (128), `ffn_down` (64), plus `attn_q` and head; net M4 result is slower than the existing custom kernel and ~1.9× slower than Prism on the same inputs. M2 reported mv_v3 as a candidate on its own chip; M4 does not reproduce a win.

## Decision

**Reject mv_v3 on M4 as a projection-path qualification result; keep baseline `mv1` ahead of it and Prism far ahead.** No production change. Projection budget on M4 with R3 rest is 22.31 ms joint / 27.91 ms Q4-only; even the faster M4 baseline custom sum 43.71 ms GPU leaves the gate closed. Next variant (if any) must target `ffn_gate`/`ffn_down` (32.74 ms of the 47.31 ms v3 sum), `attn_q`, and the head.

## Receipts

- `runs/mv_v3/{res_mv_v3.json,signed-check.json,digests.sha256,source.sha256,mv_v3.log,quick.log}`
- `runs/baseline_mv1/{baseline_shared.jsonl,baseline_signed.json}`
- `comparison.json` (per-shape timing/accuracy join), `scripts/{v3.metal,v3host.mm,v3run.py}` (M2 relayed source hashes in `source.sha256`). Compiled `v3host`, `tiles.bin`, `out_*.f32` and `act_*.f32` remain in scratch.
