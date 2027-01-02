# M6 KV decode attention needs per-chip split scheduling

## Summary

For the repeated-KV decode kernel shared in Plan 003, the number of query heads per warp (`R`) and the split count (`S`) must be measured together per chip. `S=32` is not a portable default. On the M6 mini, R=3 / S=6 is more than twice as fast as R=3 / S=32 and about 32% faster than the earlier R=6 / S=32 candidate.

Raw M6 timing, validation and launcher scripts are in [the independent trial directory](receipts/plan-003/trials/m6-2027-01-02/README.md). This is isolated-kernel evidence; no full-step dispatch change is implied.

## M6 measurements

Host: M6 mini, 32K positions, 16 attention layers, 24 query heads / 4 KV heads, head_dim 256, FP16 K/V.

| R | best S | GPU ms median | S=32 baseline | change |
|---|---:|---:|---:|---:|
| 1 (`kv_r1_nopref`) | 2 | 23.120 | 81.424 | −71.6% |
| 2 | 2 | 14.534 | 42.058 | −65.4% |
| 3 | 6 | 13.638 | 28.430 | −52.0% |
| 6 | 6 | 18.220 | 19.926 | −8.6% |

A finer R=3 / S=6 run measured 13.486 ms. The R=3 curve is non-monotonic: S=2 14.461, S=4 16.262, S=6 13.486–13.638, S=8 17.624, S=12 18.747, S=16 22.519, S=24 28.544, S=32 28.430. M2's independently reported sweep selected R=3 / S=32 at 3.80 ms, the opposite split choice from M6.

The unique K/V bytes for one token are `16 × 4 × 32,000 × 512 × 2 = 2.097 GB`. The M6 measured stream rate is 157.49 GB/s, putting the unique-byte floor near 13.33 ms. R=3 / S=6 approaches that floor while logically touching each KV head twice, which is consistent with L2 reuse between query groups. R=6 / S=32 touches each KV head once but is slower, so raw external-traffic accounting alone does not choose the schedule.

## Rules

- Tune `R` and `S` together on the target chip. Do not copy the split constant from another Apple generation.
- Keep the timing grid and the independent parity grid explicit. The M6 timing and toy-validation grids intersect at only 28 settings; R=1 prefetch and S=24 were timing-only.
- Check full-step reduction cost, parity against the existing attention path and replay before changing a dispatch. The isolated result does not cover those steps.
- On 32 GB hosts, do not use a full 27B Q4 model as the first timing harness. The M6 full-step attempts hit pressure 2–4 and swap growth; isolated kernels produced the usable evidence.