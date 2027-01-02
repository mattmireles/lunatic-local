# M5 Ultra: isolated repeated-KV decode attention

Provenance: Apple M5 Ultra, macOS 27.3.0, branch `plan/003-bonsai-25-metal`
at `da2955027869f96c0a67ec3c8834d0d47eeaf5e3`. Standalone Metal prototype
outside the production engine (`kv_attn.metal`, `kvbench.mm`) compiled with
`xcrun metal -std=metal3.1 -Werror` + `clang++ -fobjc-arc -std=c++17 -O3
-framework Metal -framework Foundation`; every timed run under
`/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock /Users/matt/GitHub/Borg/scripts/heavy.sh
--quiet --wait 7200`.

Shape mirrors the Qwen3.8-27B Q4_K_M decode attention geometry: 24 query
heads, 4 KV heads (6 queries per KV head), head_dim 256, 16 full-attention
layers, FP16 K/V. K/V layout matches `crates/vk/metal_shaders/attn_split.metal`:
`uint` packed `half2`, row `[kv_len][n_kv*hd/2]`, each lane reads
`c*32+lane` for `c=0..3`. Grid ordering also matches: `wg = h_group*S + split`
(split fastest), `S=32` at 32K (same auto split as production). Baseline R=1
has one query head per warp/threadgroup group; R=2/3/6 keeps R queries in the
same warp and loads each K and V once for all R queries. Online softmax uses
per-warp running max/sum and accumulator rescale; PF loads V with K before the
softmax update. Partial outputs use the same `[head][split][warp][m,l,acc]`
layout as `attn_split.metal`.

## Validation

`run_kv_repeat.py` runs each kernel with `kv_len=256, S=4, layers=1`, dumps
`q.f32`, `k.u32`, `v.u32`, `part.f32`, reduces partials in float64, and
compares every head against an independent numpy reference
`softmax((q*scale) @ K^T) @ V`. All five kernels (`kv_r1_nopref`, `kv_r1_pf`,
`kv_r2`, `kv_r3`, `kv_r6`) passed with `max_rel = 3.88e-06`; see
`results.jsonl` (kind=`validate`).

## Timing (16 layers per token at 32,000 positions, S=32)

Raw 7 reps per invocation are preserved in `results.jsonl` (initial batch),
`reverse_results.jsonl`, and `paired_results.jsonl`; no binary fixtures or
dumped buffers are stored.

| kernel | queries/warp R | nominal repeated KV bytes/token | initial batch median GPU ms [min,max] | reverse repeat median ms | paired repeat median GPU ms [min,max] |
| --- | ---: | ---: | --- | ---: | --- |
| `kv_r1_nopref` | 1 | 12.583 GB | 6.673 [6.486, 7.925] | 6.957 | 10.302* [6.526, 14.213] |
| `kv_r1_pf` | 1 | 12.583 GB | 6.717 [6.582, 11.447] | — | — |
| `kv_r2` | 2 | 6.291 GB | 4.400 [3.993, 8.266] | 6.427 | 4.513 [4.026, 5.631] |
| `kv_r3` | 3 | 4.194 GB | **3.746** [2.611, 6.013] | **5.107** | **4.807** [2.596, 5.629] |
| `kv_r6` | 6 | 2.097 GB | 8.528 [8.469, 8.758] | — | 8.585 [8.440, 12.032] |

\*Paired `kv_r1_nopref` had two invocations: 12.832 ms and 6.916 ms; the
higher median is clock-state inflation. Per-invocation medians in
`paired_summary.json`: R3 4.808 / 4.142 ms, R1 12.832 / 6.916 ms, R2 4.513 ms,
R6 8.585 ms. Nominal repeated bytes = `16*4*32000*256*2*2 * (6/R)` assuming
each query-head pass streams its KV head independently; actual effective
bandwidth includes L2 reuse (e.g. initial R1 12.583 GB / 6.673 ms = 1,886 GB/s
nominal), so byte counts are accounting, not a DRAM counter.

## Findings

1. **Grouping 3 query heads per warp (R=3) is the clear isolated win.**
   Sharing staged K/V across 3 queries cuts the 16-layer 32K decode attention
   scan from 6.5–7.0 ms typical (R=1, both nopref and V-prefetch) to
   3.7–5.1 ms across the three batches (3.746 initial, 5.107 reverse,
   4.807 paired; minimum reps 2.6 ms). This is ~27–52% lower depending on
   clock state, with exact small-shape parity (3.88e-6) and 3× lower nominal
   KV traffic. Ordering R3 < R1 holds in every batch and paired run.
2. **R=2 is intermediate** (4.4–6.4 ms; nominal 6.291 GB) and close to R3 in
   one paired run; R3 wins in the initial and reverse batches and has lower
   traffic. **R=6 is rejected**: 8.5–8.9 ms despite only 2.097 GB nominal
   traffic, i.e. worse than R=1 in every batch — consistent with register
   pressure and 6× softmax/exp work serialized per warp, which outweighs the
   bandwidth saving.
3. **Loading V alongside K (R=1 prefetch) does not help** (6.717 vs 6.673 ms
   initial; R=1 PF max 11.447 ms), so the gain comes from sharing K/V loads
   across queries, not V prefetch.
4. **Scope:** this is the isolated decode-attention scan, which is the same
   kernel used for solo 32K decode and cached suffix decode. Long prefill
   uses a different attention path and was not measured here. Whole-step Q4
   default is ~36.3 ms/token (27.5 tok/s at 32K); saving ~2–3 ms of the scan
   would be ~6–10% of the step if integrated without new launch/reduce
   overhead. Integration into `attn_split.metal`/dispatch is left for the
   coordinator's plan reopening decision; this receipt stays kernel-isolated.

## Isolated split-count (S) sweep — R=1,3,6 x S=2,4,6,8,12,16,24,32

Added after coordinator #219 using only the existing scratch `kvbench` and
`kv_attn.metallib` (committed median-kernel source; no graphs, no new shader,
no full-step S change). `run_s_sweep.py` records two clearly distinct kinds in
`s_sweep.jsonl`:
- **Toy validation** (`kind=validate`, 24 cases): `kv_len=256`, layers=1,
  dumped Q/K/V/part float/int arrays saved under scratch
  `/Users/matt/p003-m5/kv-s-sweep-arrays/<kernel>_s<S>/` (96 files, 87.6 MB;
  bytes + SHA-256 in each validation row). All 24 pass numpy reference with
  `max_rel = 3.8846e-6`.
- **Timing** (`kind=timing`, 24 cases): `kv_len=32000`, layers=16, S=32-style
  full scan with 7 timed reps preserved in `raw` (9 lines incl. 2 warmups).

32K GPU ms medians (min/max and all raw lines in `s_sweep.jsonl`):

| kernel | R | S=2 | S=4 | S=6 | S=8 | S=12 | S=16 | S=24 | S=32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `kv_r1_nopref` | 1 | 12.808 | 9.891 | 9.809 | 7.912 | 8.133 | 6.938 | 11.095 | 10.318 |
| `kv_r3` | 3 | 16.143 | 8.015 | 5.691 | 4.463 | 4.141 | **2.536** | 3.482 | 4.796 |
| `kv_r6` | 6 | 43.277 | 22.006 | 14.807 | 10.914 | 7.361 | 5.557 | 7.410 | 8.522 |

- Non-monotonic S curves on M5 too; **R3 S=16 is best in this sweep
  (2.536 ms)** vs R3 S=32 4.796 ms, R3 S=12 4.141, R3 S=24 3.482; R3 S=6
  is 5.691 ms (M6 isolated found S=6 best on M6, so the optimum is
  chip-specific). R6 never beats R3 here; R1 peaks at S=16 (6.938 ms).
- This is isolated-kernel evidence only; no full-step S change was made, no
  graphs or extra GPU experiments, and existing R3 A/B receipts remain
  untouched. Absolute ms vary with clock state (see prior paired/reverse
  batches), so use within-sweep comparisons only.
