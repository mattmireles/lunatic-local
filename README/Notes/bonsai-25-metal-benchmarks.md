# Bonsai 2.5 27B on Metal, from 32K to 256K

**Decision for [Plan 003](../Plans/003-prism-bonsai-25-metal-plan.md) · 2027-01-01 PT.** Keep Prism's Metal backend as the working Bonsai reference. Stop the proposed full engine build. All three custom single-token projection estimates miss the frozen 1.5× test. Accelerate attention in the existing Qwen runtime first. Revisit a specialized path inside Lunatic only after it can compete with Prism on the same weights.

**The most useful control was running Q4 in both engines.** At 256K on the M5 Ultra, moving from Lunatic to Prism's fork with the same Qwen3.8-27B Q4_K_M file took decode from 9.23 to 19.55 tokens/s (2.12×). Switching to the different Bonsai PTQ1_0 checkpoint in Prism then took it to 22.02 (1.13×). At 32K those two ratios were 1.41× and 1.35×. The engines use different attention, recurrence precision, data layouts and sampling paths. These measurements isolate the runtime choice as a whole. They cannot attribute the entire difference to attention or establish equivalent coding quality.

[Reproduction and raw files](receipts/plan-003/README.md) · [M2 Ultra](receipts/plan-003/m2-ultra/summary.json) · [M4 Max](receipts/plan-003/m4-max/summary.json) · [M5 Ultra](receipts/plan-003/m5-ultra/summary.json)

## Decode at real populated lengths

K means **1,000 prompt tokens** throughout. Each cell is a single greedy branch with 64 outputs and 63 measured intervals after the first output. Rates are tokens/s, higher is faster. No speculative decoding. Prism means the [PrismML llama.cpp release](https://github.com/PrismML-Eng/llama.cpp/releases/tag/prism-b12397-30256a2). Lunatic at `3e5b8c02` runs **Q4 only**. The custom implementation consists of isolated kernels.

| Mac and runtime | 32K | 64K | 128K | 256K |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra · Prism Bonsai | 31.87 | 25.41 | 18.95 | 11.71 |
| M2 Ultra · Lunatic Q4 | 4.05 | 2.21 | 1.16 | 0.59 |
| M4 Max · Prism Bonsai | 27.92 | 17.58 | 8.92 | 4.21 |
| M4 Max · Lunatic Q4 | 15.62 | 13.12 | 9.97 | — |
| M5 Ultra · Prism Bonsai | 54.40 | 47.30 | 35.34 | 22.02 |
| M5 Ultra · Lunatic Q4 | 28.58 | 21.88 | 14.93 | 9.23 |
| M5 Ultra · Prism Q4 | 40.44 | 36.52 | 28.94 | 19.55 |
| M5 Ultra · Prism Bonsai Q8 KV | 46.71 | 44.18 | 32.12 | 20.21 |

The M4 Max shows a crossover. Its default staged Q4 path overtook Prism Bonsai at 128K. Its 36 GiB memory admits the 128K Q4 experiment with 131,072 slots. Q4 at 256K needs 31.10 GiB just for live state and weights, and the 262,144-slot configuration took about 35 GiB on the Ultras before allowing for other processes. The dash is an untested cell. All other primary runs reserved 262,144 slots.

### Cached continuation

Rates in tokens/s after consuming the one pending assistant token and 64 additional user tokens. The new prefix has 128 additional positions. The assistant histories depend on the model. This measures a live continuation. It bypasses the HTTP server, bank lookup and eviction.

| Mac and runtime | 32K | 64K | 128K | 256K |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra · Prism Bonsai | 32.81 | 26.03 | 18.93 | 11.73 |
| M2 Ultra · Lunatic Q4 | 4.03 | 2.21 | 1.16 | 0.59 |
| M4 Max · Prism Bonsai | 28.81 | 17.57 | 8.91 | 4.21 |
| M4 Max · Lunatic Q4 | 15.62 | 13.14 | 9.96 | — |
| M5 Ultra · Prism Bonsai | 55.51 | 46.50 | 35.25 | 22.02 |
| M5 Ultra · Lunatic Q4 | 28.59 | 21.93 | 15.01 | 9.23 |
| M5 Ultra · Prism Q4 | 40.54 | 36.54 | 28.97 | 19.40 |
| M5 Ultra · Prism Bonsai Q8 KV | 52.64 | 44.47 | 32.02 | 20.20 |

### Cumulative prefill

Seconds for the nested prefix, lower is faster. The 32K stage starts empty with a resident model. Later columns sum prompt increments after restoring the preceding prefix, excluding decode, checkpoints, model load and setup. They are not independent cold starts. Prism uses 2,048-token batches with 512-row microbatches and requests the last logits in each batch. Lunatic uses 4,096-token outer chunks with 512-row subchunks and a head at each boundary. Prism's stage sums exclude CPU token selection, Lunatic includes it. Neither measures time to first visible HTTP response.

| Mac and runtime | 32K | 64K | 128K | 256K |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra · Prism Bonsai | 151.1 | 365.4 | 903.5 | 2556.7 |
| M2 Ultra · Lunatic Q4 | 217.6 | 548.3 | 1540.1 | 4754.0 |
| M4 Max · Prism Bonsai | 212.5 | 497.1 | 1339.9 | 4135.1 |
| M4 Max · Lunatic Q4 | 198.9 | 486.6 | 1305.0 | — |
| M5 Ultra · Prism Bonsai | 37.2 | 87.9 | 232.8 | 704.2 |
| M5 Ultra · Lunatic Q4 | 47.0 | 129.7 | 403.0 | 1388.0 |
| M5 Ultra · Prism Q4 | 36.4 | 86.1 | 227.2 | 691.3 |
| M5 Ultra · Prism Bonsai Q8 KV | 37.5 | 88.9 | 235.0 | 708.2 |

## How close to the hardware limit?

The one-pass model assumes a single stream and a full vocabulary projection. Count each active weight once, replacing the embedding table with one row and excluding the unused Q4 prediction layer. Add one read of the live KV cache and one read and write of recurrent state. Divide by bandwidth. This is an optimistic reference for this dataflow. Actual DRAM traffic depends on cache hits, overfetch, temporary reads, repeated loads, and synchronization. For instance, [the split shader](../../crates/vk/metal_shaders/attn_split.metal) maps six query heads to a KV head. Different groups can request the same data. Percentages below are useful-byte rates, not measured memory-controller utilization. Speculation or batching changes the work per emitted token.

| Mac | GPU cores | RAM GiB | Rated GB/s | Stream test GB/s | Dense calibration TFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M2 Ultra](https://www.apple.com/newsroom/2023/06/apple-introduces-m2-ultra/) | 60 | 64 | 800 | 761.3 | 13.29 |
| [M4 Max](https://support.apple.com/en-us/122211) | 32 | 36 | 410 | 377.3 | 10.33 |
| [M5 Ultra](https://support.apple.com/en-us/128107) | 64 | 96 | 1,200 | 1,099.7 | 37.57 |

Apple rates are rounded decimal figures. The [read test](receipts/plan-003/bandwidth.mm) uses the best median of six thread counts on 1 GiB with checksum. Dense calibration uses the better median of two 4,096³ FP16 GEMMs. The latter describes two kernels, not the chip's compute limit. The JSON includes an approximate prefill workload for projections and triangular attention, excluding recurrence and overhead. It can beat that particular calibration.

**Milliseconds per token at rated bandwidth / measured wall milliseconds (share of rated bandwidth).** Smaller times are faster. The M4 256K Q4 cell is arithmetic only.

| Mac and runtime | 32K | 64K | 128K | 256K |
| --- | ---: | ---: | ---: | ---: |
| M2 Ultra · Prism Bonsai | 10.14 / 31.38 (32.3%) | 12.77 / 39.36 (32.4%) | 18.01 / 52.77 (34.1%) | 28.49 / 85.38 (33.4%) |
| M2 Ultra · Lunatic Q4 | 22.60 / 247.20 (9.1%) | 25.22 / 452.03 (5.6%) | 30.47 / 863.67 (3.5%) | 40.95 / 1684.72 (2.4%) |
| M4 Max · Prism Bonsai | 19.79 / 35.82 (55.3%) | 24.91 / 56.88 (43.8%) | 35.14 / 112.10 (31.3%) | 55.60 / 237.45 (23.4%) |
| M4 Max · Lunatic Q4 | 44.10 / 64.00 (68.9%) | 49.22 / 76.20 (64.6%) | 59.45 / 100.34 (59.2%) | 79.91 / — |
| M5 Ultra · Prism Bonsai | 6.76 / 18.38 (36.8%) | 8.51 / 21.14 (40.3%) | 12.01 / 28.30 (42.4%) | 19.00 / 45.42 (41.8%) |
| M5 Ultra · Lunatic Q4 | 15.07 / 34.99 (43.1%) | 16.82 / 45.71 (36.8%) | 20.31 / 66.98 (30.3%) | 27.30 / 108.38 (25.2%) |
| M5 Ultra · Prism Q4 | 15.19 / 24.73 (61.4%) | 16.94 / 27.38 (61.9%) | 20.44 / 34.56 (59.1%) | 27.43 / 51.14 (53.6%) |
| M5 Ultra · Prism Bonsai Q8 KV | 5.94 / 21.41 (27.8%) | 6.87 / 22.63 (30.4%) | 8.73 / 31.13 (28.0%) | 12.44 / 49.49 (25.1%) |

Against the measured M5 Ultra stream test, Lunatic reaches 47.0%, 40.1%, 33.1% and 27.5% as the prefix grows. At 256K that means 29.79 ms for one pass versus 108.38 ms observed. Prism Bonsai needs 20.73 ms for one pass versus 45.42 ms observed (45.6%). On M2 Ultra the corresponding 256K figures are 43.03 vs 1,684.72 ms for Lunatic and 29.94 vs 85.38 ms for Prism. The M2 result is dominated by a poor default schedule. The headroom implied by the ratio is not an achievable speedup forecast.

## How much memory must stay live?

For fixed precision, full residency, one sequence and no recomputation, sum packed model tensors, live KV and a single recurrent state. Count no duplicate maps or scratch. The [GGUF inventories](receipts/plan-003/evidence/) give Bonsai 5,982,713,856 weight bytes, including scales and auxiliary tensors. The 5,993,834,848-byte file also contains header, tokenizer and metadata. Q4 needs 16,536,406,016 active weight bytes. The actual Lunatic sidecar occupied 16,805,543,936 bytes.

- Each FP16 position uses `16 layers × 4 KV heads × 256 dimensions × 2 (K,V) × 2 bytes = 65,536 bytes`. For Q8_0 each group of 32 numbers occupies 34 bytes, so a position takes 34 KiB.
- A single state uses `48 × (48 × 128² × matrix bytes + 3 × 10,240 × 4)` bytes. Prism's FP32 matrices give 149.625 MiB, Lunatic's FP16 matrices 77.625 MiB. Both keep FP32 convolution history.
- These are format-specific lower bounds. A different precision, compression, recomputation or paging changes the bound and its costs. Merely packing three-valued symbols closer to log₂(3) bits can remove about 128 MiB from the 26.87 billion trits at uniform entropy with unchanged scales. The big long-context term is KV.

Memory columns are **GiB**. The last two columns are decimal **GB per decode step** under the one-pass assumption, including recurrent writes.

| Positions | FP16 KV | Bonsai RAM | Q4 RAM | Bonsai Q8 KV RAM | Bonsai read + write | Q4 read + write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,000 | 1.953 | 7.671 | 17.430 | 6.756 | 8.116 | 18.081 |
| 64,000 | 3.906 | 9.624 | 19.383 | 7.793 | 10.213 | 20.178 |
| 128,000 | 7.812 | 13.530 | 23.289 | 9.868 | 14.407 | 24.373 |
| 256,000 | 15.625 | 21.343 | 31.102 | 14.019 | 22.796 | 32.761 |

### Actual residency and pressure

Full sweeps, GiB. Use the Prism **settled host wired delta** and Lunatic **process footprint** as imperfect, distinct indicators. Compare a change within the same measurement method whenever possible. No-copy Metal weights can be wired while escaping process footprint accounting. Host growth includes other activity. These counters overlap, so never sum them. A final sample alone can also miss the live allocation during teardown.

| Mac and runtime | Process peak | Peak RSS | Settled process | Peak Δ wired | Settled Δ wired | Peak Δ compressed | Swapout pages | Max pressure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 Ultra · Prism Bonsai | 17.08 | 22.49 | 16.83 | 25.66 | 23.38 | 6.84 | 52 | 1 |
| M2 Ultra · Lunatic Q4 | 34.76 | 27.66 | 34.76 | 35.27 | 33.22 | 7.79 | 0 | 2 |
| M4 Max · Prism Bonsai | 17.22 | 22.06 | 16.97 | 24.93 | 23.00 | 3.67 | 0 | 2 |
| M4 Max · Lunatic Q4 | 26.04 | 24.21 | 25.99 | 26.23 | 25.53 | 0.75 | 0 | 1 |
| M5 Ultra · Prism Bonsai | 17.28 | 22.61 | 17.04 | 25.00 | 23.23 | 0.03 | 0 | 1 |
| M5 Ultra · Lunatic Q4 | 35.08 | 32.57 | 34.97 | 40.52 | 33.65 | 0.08 | 28764 | 1 |
| M5 Ultra · Prism Q4 | 17.27 | 32.25 | 17.02 | 34.72 | 32.38 | 0.04 | 0 | 1 |
| M5 Ultra · Prism Bonsai Q8 KV | 9.77 | 15.08 | 9.52 | 17.84 | 15.95 | 0.02 | 0 | 1 |

The 262,144-slot FP16 cache reserves 16 GiB regardless of how many positions are live. Prism's compact allocation is 21.72 GiB with this reserve, plus about 1.36 GiB of Metal compute buffers and 0.29 GiB of CPU scratch on M5. The [buffer log](receipts/plan-003/m5-ultra/evidence/p-buffers.txt) explains why the 17.28 GiB process peak cannot describe total RAM. At 256K, M2's 23.38 GiB held estimate is about 2.03 GiB above the live lower bound. Even deleting all that excess saves only 8.7% at fixed precision.

M2 Prism recorded 52 host swapout pages. M2 Q4 briefly hit pressure 2 and its starting wired count included pages still releasing from the preceding run. M4 Prism briefly reached pressure 2. M5 Q4 recorded 28,764 swapout pages. These are host observations, with no attribution to the engine. No affected run qualifies as a clean promotion result. The primary comparison is one sweep per arm, with no confidence interval.

**M2 capacity check.** With only 513 positions populated and 512 slots of headroom over each requested length, the [spaced allocation probes](receipts/plan-003/m2-ultra/evidence/settle/) measured 7.97 / 9.91 / 14.40 / 22.49 GiB settled wired growth for Prism and 18.84 / 21.08 / 25.43 / 34.12 GiB process footprint for Lunatic. The original back-to-back probes captured overlapping teardown, so we repeated them with 12-second gaps. These are allocation tests, not populated-history RAM or speed readings.

### Lower-precision cache

On M5 Ultra, holding Prism and Bonsai constant, switching both K and V to Q8_0 reduced [reserved KV](receipts/plan-003/m5-ultra/evidence/kv8-buffers.txt) from 16 to 8.5 GiB. The 256K live floor fell from 21.34 to 14.02 GiB. Settled wired growth fell from 23.23 to 15.95 GiB (31% less), and throughput fell from 22.02 to 20.21 tokens/s (8% slower). All 512 greedy IDs matched across the eight windows, but several suffixes repeated end markers. This is weak evidence for quality. Keep it a memory option under evaluation.

## Why the custom engine stopped

Use real checkpoint data and exactly the same rotated inputs for both implementations of each projection shape. Capture 128 Q4 activation rows from the 32K continuation. Check 5,120, 6,144 and 17,408 input widths, grouped permutation before signs and the 1,024-point normalized transform. Use one representative matrix per shape (eight for decode, seven without the head for prefill). This tests speed and sampled arithmetic. It does not validate a complete folded graph, embedding inverse or Bonsai quality.

The [fixture runner](receipts/plan-003/kernels.py) compares 128 evenly spaced output coordinates per matrix against independent unpacking and FP64 dot products. Limit relative L2 to 0.002. Two warmups, seven trials, median per shape. Times below are **ms for a count-weighted sum** of 401 projections for one token or 400 for 128 prompt rows. Both wall columns exclude transforms. The last GPU timing includes 257 or 256 custom shared transforms. Prism exposes synchronous wall time here. Its M5 128-row wall reference applies to both custom variants. The isolated sums can exceed a real graph time because of identical-shape repeats, scheduling and launch overhead.

| Mac and rows | Prism wall | Custom wall | Custom GPU | Transform GPU | GPU total | Max relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 Ultra · 1 | 19.27 | 39.70 | 34.51 | 1.16 | 35.67 | 1.8e-07 |
| M2 Ultra · 128 | 469.00 | 524.09 | 518.48 | 4.30 | 522.78 | 0.00021 |
| M4 Max · 1 | 29.23 | 51.05 | 47.66 | 1.14 | 48.80 | 1.5e-07 |
| M4 Max · 128 | 680.76 | 605.71 | 601.54 | 5.77 | 607.31 | 0.00021 |
| M5 Ultra · 1 | 20.08 | 37.30 | 33.16 | 1.40 | 34.56 | 1.7e-07 |
| M5 Ultra · 128 | 96.45 | 320.63 | 316.03 | 3.44 | 319.46 | 0.00021 |
| M5 Ultra · 128 NAX | — | 91.46 | 86.94 | 4.00 | 90.94 | 0.00021 |

The optimistic estimate adds the best passing GPU time by shape, including transforms, to a Lunatic replay with the 401 projections removed. The replay retains attention, recurrence, 96 alpha/beta matrices, Q8 writes, normalization, embedding and argmax. Its stale activations are useful only for timing. We also measured projections alone and subtracted them from a full replay as a sensitivity check. Both methods reject the current design. The M4 CPU oracle emitted floating-point warnings. Repeating the entire series with a direct FP64 sum instead of the BLAS product gave identical relative errors for all 69 records.

**32K screen, ms/token.** Budget equals baseline wall time divided by 1.5 minus remaining replay time. A negative value means even free projections would miss. Speed ratio compares the indicated Q4 schedule to a hypothetical combined schedule, never to an executed Bonsai engine.

| Q4 schedule | Measured ms | 1.5× target ms | Remaining ms | Budget ms | Estimated ms | Speed ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M2 Ultra · default | 247.20 | 164.80 | 210.67 | -45.87 | 246.34 | 1.003× |
| M2 Ultra · stage 4 | 67.90 | 45.27 | 31.63 | 13.64 | 67.30 | 1.009× |
| M2 Ultra · test split | 64.22 | 42.82 | 28.09 | 14.72 | 63.77 | 1.007× |
| M4 Max · default | 64.00 | 42.67 | 16.34 | 26.33 | 65.14 | 0.983× |
| M4 Max · test split | 87.47 | 58.31 | 39.70 | 18.61 | 88.50 | 0.988× |
| M5 Ultra · default | 34.99 | 23.32 | 16.81 | 6.51 | 51.37 | 0.681× |

**The hardest constraint is the M5 projection budget.** The 401 folded matrices contain 5,599,641,600 bytes. After the measured 1.403 ms for shared transforms, the default 32K schedule leaves 5.108 ms to process them. That needs 1,096 GB/s of useful weights, 99.7% of the stream test. Even perfect dot products would leave almost no margin. Improving the remaining schedule or eliminating separate transforms matters more than another small projection speedup.

## Which optimizations transferred?

- **M2 stage 4** took 247.20 to 67.90 ms/token (3.64×) with matching IDs on both branches and identical saved branch-start logits. The experimental split graph reached 64.22 ms but first changed the 33rd generated ID. Prefer stage 4 for broader validation. The [zero-history diagnostic](receipts/plan-003/m2-ultra/evidence/staged/) suggests the gain grows with length. There is no populated 256K stage-4 measurement.
- **M4 split** took 64.00 to 87.47 ms/token on the real 32K prefix, with matching IDs but slightly different cached logits. Keep the stock stage-4 schedule.
- **M5 NAX attention** changed Q4 32K prefill from 45.29 and 45.30 s to 35.69 and 35.65 s in off/on/on/off order (21% less time). The 128 IDs matched each run, but [branch-start logits](receipts/plan-003/m5-ultra/evidence/control-logits.jsonl) changed slightly. Decode stayed around 29 tokens/s. Separately, NAX took the custom M5 128-row projection wall sum from 320.63 to 91.46 ms. Neither result repairs the custom single-token path.

## Forecast, conditional on a new result

Budget **zero demonstrated speedup** for the current custom implementation over Prism. My M2 Ultra stretch target for a future attention-focused implementation at 256K is 14–18 tokens/s and 22–23 GiB held with FP16 KV. The original 1.2–1.5× hypothesis requires removing roughly 14–28 ms of Prism's 85.38 ms step. At 14–18 tokens/s that consumes 42–54% of measured one-pass bandwidth, versus 35% today. The low end looks more credible. A 3–6% RAM reduction requires removing roughly 0.7–1.4 GiB of allocations. There is little spare memory beyond the current scratch space. The 8-bit experiment offers a much larger measured reduction at a speed cost.

The [plan](../Plans/003-prism-bonsai-25-metal-plan.md) lists the transfer tests, known failures and acceptance gates. Prior Qween 4B gains inform which experiments to try. They cannot predict the result on a 27B model with six query heads per KV head.
