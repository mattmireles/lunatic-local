# What changed in the five-Mac trial

**2027-01-02 PT. Use Prism for Bonsai. Keep the native graph on hold.** The best new result is in Lunatic's Qwen3.8-27B Q4_K_M attention path. It narrows the gap to Prism without changing weights. No production dispatch has changed.

[Plan 003](../../../../Plans/003-prism-bonsai-25-metal-plan.md) · [Initial 32K–256K measurements and RAM floors](../../../bonsai-25-metal-benchmarks.md) · [Inputs and budget formula](README.md)

## How close is Lunatic to the hardware limit at 32K?

The first two timing columns compare one useful pass over 18.081 GB at measured stream bandwidth with a timed Q4 token. Their ratio estimates useful bandwidth. It does not measure DRAM utilization. The right columns ask whether a native Bonsai schedule could beat both 1.5× Q4 and the frozen Prism Bonsai time. All times are milliseconds per token.

| Q4 experiment | One Q4 pass | Q4 measured | Useful bandwidth | Time left for Bonsai projections and transforms | One pass over folded weights |
| --- | ---: | ---: | ---: | ---: | ---: |
| M2 Ultra stage 8 | 23.75 | 66.91 | 35.5% | 0.68 | 7.36 |
| M4 Max split R3 | 47.92 | 62.13 | 77.1% | 22.31 | 14.84 |
| M5 Ultra split R3 | 16.44 | 28.19 | 58.3% | 9.00 | 5.09 |

On M2 the time left cannot cover a single read in this model. On M4 and M5 the 5.600 GB of projections would have to run at about **265 and 737 GB/s** after reserving the original 1.14 and 1.40 ms for transforms. This assumes the same remaining work and no extra launch cost. These are screening thresholds. The [baseline formulas and caveats](README.md#time-available-for-projections) still apply, including the 96 small projections whose format changes. The experiments have different cache capacities, and only M5 has passed the matched grouped-attention comparison against its split control without a change in either saved row and without a pressure caveat. No timing here establishes a production default.

## M2 Ultra attention staging

The [paired stage 0/4/8 controls](m2-2027-01-02/README.md) compare the generic Q4 pipeline with two specialized ones at 32,000 live tokens, 262,144 slots and split off. The two stage 8 runs averaged 66.91 ms per token. That is 35.5% of measured stream bandwidth by the [one-pass model](../../../bonsai-25-metal-benchmarks.md#how-close-to-the-hardware-limit). Both branches matched the reference IDs. The two stage 8 cached endpoint rows differed (cosine 0.999883), and repeated stock runs also drifted. One stage 8 run exactly reproduced both frozen stock hashes. **Hold any default change.**

Two [fresh stage 4 controls](https://github.com/mattmireles/lunatic-local/blob/5bcd9bc2395984d5b735eb9a90c4cd704a6cec0a/README/Notes/receipts/plan-003/trials/m2-2027-01-02/prefill-repeat-m2.json) took 67.70 and 67.77 ms on the first branch. The same inputs and schedule again yielded matching IDs but differing logits (cosines 0.999982 prefix and 0.999992 cached). The coordinator checked both raw output files for each run. A separate stage 0 repeat overlapped a shader smoke test. Exclude its performance and memory results. These runs cannot tell us whether switching pipelines changes results from the same state.

**Decode from a single saved state passed.** In the [M2 diagnostic](https://github.com/mattmireles/lunatic-local/tree/16bb87e83a74adbc29ff1392a224e759b7692b26/README/Notes/receipts/plan-003/trials/m2-2027-01-02/same-state) one 32,000-token prefill populated a file-backed Q4 graph with 36,160 slots. Each fresh graph restored the recurrent and convolution buffers and all 32 active KV planes before evaluating the same reference tokens. The harness compared output logits bit by bit at every one of 63 teacher-forced steps. It reported zero differences for stages 4, 8 and the second stage 0 against the first stage 0. This isolates the stage switch for that trajectory.

**Prefill can diverge before decode.** Repeating prefill on the same reset graph changed saved state at 27,904 and 32,000 tokens. The first differing KV bytes in plane order were at positions 20,480 and 28,672 respectively. Position 20,480 starts a full chunk, one chunk before the final partial chunk. Byte comparisons agreed in the sampled runs at 4,096, 16,384, 18,432, 19,712 and 28,672. Neither a precise threshold nor a cause follows from these samples. Capacity varied with prompt length. The checks covered every saved byte within a process. The cross-process digests sample only one byte per 64. Keep the two failing lengths as regression cases.

The [M2 isolated 32K attention kernel](https://github.com/mattmireles/lunatic-local/blob/5bcd9bc2395984d5b735eb9a90c4cd704a6cec0a/README/Notes/receipts/plan-003/trials/m2-2027-01-02/kv-repeat-m2.jsonl) took 7.46, 3.83 and 15.32 ms for one, three and six queries per group respectively. This favors three on M2 as on M5. It does not establish an end-to-end gain.

**Grouping transfers to M2, with a numerical caveat.** The [forced split test](https://github.com/mattmireles/lunatic-local/tree/d1f2c6508066753b2cc9da9cce5bf9b051807585/README/Notes/receipts/plan-003/trials/m2-2027-01-02/same-state-r3) restored one 32K state into each schedule. We averaged the two median wall times per setting in A-B-B-A order, excluding the first step in each arm. Fused stage 8 took 66.81 ms, versus 48.87 ms for R3 with 32 splits (1.37×, about 48.6% of measured one-pass bandwidth). GPU medians averaged 66.65 and 48.71 ms. Split R1 took 64.36 ms wall in one additional run. The test used 36,160 slots and a file sidecar. It excludes the readback used to compare logits.

R1 and R3 matched bit for bit across all 63 teacher-forced rows. Split versus fused differed from the first row (minimum cosine 0.998141, maximum absolute difference 1.632). All schedules agreed on the top token for 63 steps. Only the first 16 reference comparisons appear in the log, and all 16 matched the frozen continuation. The 2,113 monitor samples showed normal pressure and no swap activity. Treat R3 as diagnostic. No matched replay separated the remaining work for this arm, so do not subtract the old stage 8 replay from the new R3 time.

**Stop projection-only work as a path to a full M2 port.** With stage 8 and its matching 30.70 ms remaining replay, the 1.5× Q4 target allows 13.91 ms. To beat Prism at 31.38 ms, only **0.68 ms** remains (0.58 ms alternate). Reading the folded weights once at 761.3 GB/s takes 7.36 ms before trit arithmetic or transforms. On M2, the next opportunity is reducing the remaining work.

## M5 Ultra grouped attention

The [R3 test patch and raw measurements](https://github.com/mattmireles/lunatic-local/tree/ed43e8d0adb4cd5e61b009ce61e76902bb5f60f2/README/Notes/receipts/plan-003/trials/m5-2027-01-02/r3-diag) compare one query per group (R1) with three queries sharing a KV head (R3). Six queries share each of four KV heads. The patch also unrolls operations and changes which lane writes partial sums. The experiment measures that combination.

Each row uses the same Q4 binary in R1, R3, R3, R1 order with NAX attention, 32 splits, FP16 KV, one sequence, no speculation and no history banks. K means 1,000 populated tokens. Each arm generates 64 IDs from the prompt, then another 64 after prefilling the pending token and 64 new tokens. Throughput is the mean of the two rates per setting. The last two columns use mean step time and count one useful read of active weights and KV, plus state traffic. They use the [one-pass model](../../../bonsai-25-metal-benchmarks.md#how-close-to-the-hardware-limit). Actual DRAM traffic can differ.

| Prompt / capacity | First branch tokens/s, R1 → R3 | Cached tokens/s, R1 → R3 | R3 ms/token | Q4 one pass at 1,099.7 GB/s | R3 share of measured bandwidth |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K / 262,144 | 27.68 → 35.47 (+28%) | 27.68 → 35.52 | 28.19 | 16.44 ms | 58.3% |
| 64K / 65,536 | 21.24 → 32.22 (+52%) | 21.19 → 32.29 | 31.04 | 18.35 ms | 59.1% |
| 128K / 262,144 | 14.69 → 27.98 (+90%) | 14.68 → 27.94 | 35.73 | 22.16 ms | 62.0% |
| 256K / 262,144 | 8.96 → 21.84 (+144%) | 8.94 → 21.84 | 45.79 | 29.79 ms | 65.1% |

At **256,000 live tokens**, the M5 Ultra now generates 2.44× as fast in this Q4 test. The two R3 runs used 34.21–34.24 GiB of process footprint after the first branch. The compact Q4 estimate for this reservation is 31.48 GiB, leaving about 2.75 GiB above it. Prefill still took about 833 seconds. The [earlier Prism Bonsai run](../../../bonsai-25-metal-benchmarks.md) achieved 22.02 tokens/s, with 23.23 GiB of settled host wired growth. The nearly equal rates are from different checkpoints and runs. Their memory counters have different scopes.

The coordinator checked the original 248,320-float rows at both prefill endpoints and all 128 generated IDs per arm. The rows were finite and byte-identical within each length. Every ID matched the corresponding frozen Q4 sequence. No per-step logits were captured. From prefill through cached decode all samples showed normal pressure and zero new swapouts. The replay has no pressure samples. Capacity differs across rows, so compare memory only within a row.

- **Keep R3 as a diagnostic candidate.** The first branch saved 7.94, 16.04, 32.32 and 65.78 ms per token in order of increasing prompt length. Prefill and cached time to first token showed no material improvement from this switch. At 32K the earlier [NAX attention comparison](https://github.com/mattmireles/lunatic-local/tree/6a4161f85cc733156751959351e27df1ed636a65/README/Notes/receipts/plan-003/trials/m5-2027-01-02/attention) separately took prefill from 48.05 to 37.89 seconds and cached first token from 356 to 212 ms, with identical IDs and numerically close endpoints. Do not multiply those gains. Reject the [eight-split setting](https://github.com/mattmireles/lunatic-local/tree/6a4161f85cc733156751959351e27df1ed636a65/README/Notes/receipts/plan-003/trials/m5-2027-01-02/attention-decode) that changed prefix ID 32 (zero-based).
- **Reprice both targets.** At 32K the rest of the Q4 step measured 17.29 → 9.38 ms. Against the historical 18.38 ms Prism Bonsai step and 1.5× the faster Q4, this leaves 9.00 ms for all 401 projections and shared transforms (9.22 by alternate subtraction). The original custom sum was 34.56 ms. The 64K budget is 8.59 ms (8.83 alternate). At 128K, the 1.5× Q4 target is now tighter than Prism. It leaves 35.735 / 1.5 − 17.098 ≈ 6.73 ms (7.07 alternate). At 256K, 45.794 / 1.5 − 27.087 leaves only **3.44 ms** (3.78 alternate), below 5.09 ms for one folded read. More projection work alone cannot meet the long-context target under this model. These are prefix estimates. They still need the alpha/beta correction, a matched Prism repeat and a separate cached replay.
- **Reproduce.** Check out the linked lead revision separately. Run `python3 -B grouped.py /path/to/r3-diag/32k` here, then repeat for `64k`, `128k` and `256k`. Pass the corresponding original scratch directory as a second argument to verify the actual FP32 bytes as well as their recorded hashes. [The checker](grouped.py) verifies the recorded configuration, branch lengths, replay inventory, timings, pressure and both budgets.

## Which results transfer between chips?

Compare [M5 Ultra](https://github.com/mattmireles/lunatic-local/tree/6a4161f85cc733156751959351e27df1ed636a65/README/Notes/receipts/plan-003/trials/m5-2027-01-02) and [M6 mini](https://github.com/mattmireles/lunatic-local/tree/32b5461df622c6ae76a1a085276f6b6013fbc1aa/README/Notes/receipts/plan-003/trials/m6-2027-01-02). Times are isolated GPU milliseconds from their per-kernel medians. The coordinator recomputed the count-weighted totals. These rows cannot establish a production speedup.

| Test | M5 Ultra | M6 mini | Decision |
| --- | --- | --- | --- |
| 32K attention, groups 1 with prefetch / 2 / 3 / 6 | 6.72 / 4.40 / 3.75 / 8.53 | 82.04 / 41.90 / 29.21 / 20.28 | Keep different candidates. Reject a universal grouping. |
| 257 synthetic single-row transforms, reference → vectorized | 1.500 → 1.216 | 0.882 → 1.014 | Keep reference on M6. M5 wall time improved only 1.958 → 1.918 ms. |
| 256 real 128-row transforms, reference → fastest | 3.789 → 2.856 | 9.835 → 4.840 | Test M5 FP32 vectorized and M6 FP16 shared separately. Preserve order and rounding. |
| 400 prefill projections, reference / 64-row / sequential 64-row | 89.24 / 114.37 / 122.35 | 338.43 / 351.84 / 360.37 | Reject both wider variants on both chips. |

On M5 the 128-row wall sums for reference projections and the vectorized transform are 93.40 + 3.28 = 96.68 ms, close to the earlier 96.45 ms Prism projection measurement. The boundaries differ and neither is full prefill. On the separate M6 replication, the six-query group took 19.92 ms with prefetch and 19.96 without. The complete rerun supersedes the console-only first attempt. M6 full-step testing stopped on memory pressure with both anonymous and file-backed weights at 49,152 slots. Exclude both trials. Do not retry that workload without enough physical headroom.

### Vary query grouping and split count together

The [M6 broad sweep](https://github.com/mattmireles/lunatic-local/tree/b3a3a620e8b16257ea05793cbeacace40e204c5d/README/Notes/receipts/plan-003/trials/m6-2027-01-02/kv-repeat) overturned the six-query preference at 32 splits. Across 16 layers at 32K, R3 took 28.43 ms at 32 splits but only 13.64 ms at six. A finer sweep repeated 13.49 ms. R6 took 18.22 ms at six splits. A single read of 2.097 GB at 157.49 GB/s takes 13.32 ms. The isolated timing excludes final reduction and other model work. On M6 the 256-token validation and 32K timing grids shared 28 settings. The best R3 setting was among them.

The [M2 sweep](https://github.com/mattmireles/lunatic-local/blob/d1f2c6508066753b2cc9da9cce5bf9b051807585/README/Notes/receipts/plan-003/trials/m2-2027-01-02/kv-split-count-sweep-m2.jsonl) favored R3 at 32 splits (3.80 ms) across 24 settings.

The [M5 sweep](https://github.com/mattmireles/lunatic-local/tree/eb5553b1cb70fdf26f5a702d153763bdd48f50a2/README/Notes/receipts/plan-003/trials/m5-2027-01-02/kv-repeat) favored R3 at 16 splits (2.54 ms) versus 4.80 ms at 32. The coordinator recomputed each median from seven timed repetitions after two warm-ups and verified the 96 saved arrays against their digests. For all 24 settings at 256 tokens, the maximum relative error per head against an independent FP64 calculation was 3.89 × 10⁻⁶ or less. This validates small inputs only. At 32K the 32-split timing also varied from the earlier 3.75 ms. Compare within each sweep.

Use **32, 16 and 6 splits on M2, M5 and M6** as candidates for future tests of three-query groups. Keep the measured M5 full-model results at 32 splits. No live graph in this sweep tested the M5 or M6 optimum.

## M4 Max grouped attention

The [M4 split test](https://github.com/mattmireles/lunatic-local/tree/bc14d09b575f59307e1bbd8f2d73e841fceae706/README/Notes/receipts/plan-003/trials/2027-01-02-m4-r3) at 32K with 49,152 slots and a file sidecar measured 11.20 tokens/s for split R1 and 16.09 for R3. **The incremental gain over the usual staged path was about 4%.** The same-binary reverse pair was 16.10 R3 against 15.44 staged. An earlier staged run used a different binary and supports only a cross-check. All IDs agreed. Both split variants produced identical saved rows. The cached row differed from staged (cosine 0.999994), so keep the result diagnostic.

Using the average of both R3 prefixes, the Q4-only budget is 62.1345 / 1.5 − 13.51485 = 27.91 ms. The earlier Prism result tightens this to **22.31 ms** (22.40 alternate). The first independent custom measurement was 48.80 ms. A fresh portable candidate must cover the full output head, match the signed scalar oracle and charge transforms before comparison.

## Portable decode projections

**Reject the table kernel.** The [first M2 implementation](half-mask/README.md#signed-output-check) and its test agreed on incorrect unsigned weights. The coordinator independently checked the corrected M4 outputs against the GGUF, including every real row of the last partial head tile. Both variants passed.

On [M4 with shared inputs](https://github.com/mattmireles/lunatic-local/tree/e732c97653b192eb3dbd0a0191c71902549dbcbf/README/Notes/receipts/plan-003/trials/2027-01-02-m4-gemv), the baseline GPU sum was 43.71 ms and the corrected table version took 47.31 ms. The gate/up and down projections together took 27.64 ms in the baseline and 32.74 ms in the table version. Even taking the lower median for each of eight shapes gives **41.98 ms versus 22.31 ms available** before transforms. We have yet to time that mixed schedule. The 47.17 ms figure in the receipt uses only v3's fastest dispatch for each shape.

The GPU timings omit table construction and block sums. The separate synchronous wall totals were 47.34 ms for the baseline and 25.01 ms for Prism. No pressure trace was captured for this comparison. Use these runs to rule out this implementation for promotion. Do not infer sustained throughput, a physical limit or an end-to-end latency ratio from them.

**Reject the [row-major float-floor variant on M4](https://github.com/mattmireles/lunatic-local/tree/c78b0051fbfeda6f063fc984ea6b9e7e6e209d84/README/Notes/receipts/plan-003/trials/2027-01-02-m4-ff).** It took 57.74 ms GPU and 61.65 ms wall. The first smoke test reversed the trits and allocated storage for five blocks when a 32-word slice can touch six. We corrected both errors before timing. For example, words 32 through 63 touch blocks 4 through 9. The four-trit tail needs a zero at the end of the five coefficients.

The coordinator verified the source, all eight output vectors and the 21 timing pairs per shape. Each timed dispatch included the activation sums. Every copy matched across warm-up, first and last timed dispatches. Maximum relative L2 error was 4.08 × 10⁻⁶ on the signed sample and 3.83 × 10⁻⁶ or less across all rows against the vector reference. Pressure stayed normal with no swap-ins or swapouts. The monitor followed the Python parent, so its process peak cannot measure GPU memory use.

The [monitored M2 repeat](https://github.com/mattmireles/lunatic-local/tree/5bcd9bc2395984d5b735eb9a90c4cd704a6cec0a/README/Notes/receipts/plan-003/trials/m2-2027-01-02/ff-m2) took 49.15 ms GPU and 53.94 ms wall. All eight output vectors were byte-identical to M4. M2 used the same active shader, with an extra unused entry point. All 39 monitor samples showed normal pressure and unchanged swap counters. Peak wired memory was 4.96 GiB, an increase of 0.35 GiB during the kernel probe. Both chips miss their targets even before charging transforms.

## M4 Max memory at 32,000 live tokens

The [M4 measurements and raw traces](https://github.com/mattmireles/lunatic-local/tree/816a8e1adf8cd9357b480f56f13a0b6d1e5700bf/README/Notes/receipts/plan-003/trials/2027-01-02-m4-memory) use 49,152 slots unless specified. Settled values below are medians of ten samples before teardown. Process and host counters overlap.

| Test | Settled process GiB | Settled host wired growth GiB | Decision |
| --- | ---: | ---: | --- |
| Prism Bonsai resident → mapped | 9.11 → 3.54 | 9.15 → 9.13 | No material host saving. 28.72 → 28.73 tokens/s. |
| Lunatic Q4 resident → file, reverse-order repeat | 20.25 → 4.60 | 20.13 → 20.44 | Charge the mapped weights. No evidence of 15.65 GiB freed. |
| Prism FP16 → Q8_0 for both K and V | 3.54 → 2.13 | 9.13 → 7.74 | Keep FP16 as control. Q8 saves 1,440 MiB allocated KV but slows first-branch decode 28.73 → 27.53 tokens/s. |

The first resident Q4 run had 100 host swapouts. The repeat had zero new swapouts and normal pressure, but both arms still saw swap-ins. The 131,072-slot Q4 trial hit elevated pressure. Exclude affected results from clean memory claims. Reserving 131,072 instead of 49,152 FP16 positions alone costs 5 GiB. On Prism the wired difference was 5.25 GiB.

The smaller-cache trial matched all 128 IDs but changed endpoint logits. Cached throughput increased, while cached time to first token rose from 746 to 831 ms. K-only and V-only Q8 caused large prefill slowdowns and were stopped early. **Reject releasing prefill scratch between turns** on this workload. It saved 0.168 GiB transiently, left peak and settled use unchanged and cost about 200 ms each to release and rebuild.

**Skip unused verifier and prediction graphs in plain-decode experiments.** Skipping them for plain Q4 saved 0.771 GiB of process footprint in the initial diagnostic. The reverse-order pair on one binary confirmed 4.600 → 3.826 GiB process and 20.192 → 19.457 GiB wired growth. All 128 IDs and both saved rows matched. Pressure stayed normal, with zero new swapouts but 4 and 12 host swap-ins. Reducing prefill chunks from 512 to 256 saved only 0.090 GiB, slightly slowed prefill and changed both endpoint rows. Retain 512. The [M5 comparison](#m5-ultra-memory-at-256000-live-tokens) tests this change at a larger capacity. Preserve all paths that actually require these graphs.

## M5 Ultra memory at 256,000 live tokens

The [forward and reverse pairs](https://github.com/mattmireles/lunatic-local/tree/312ba8f3596c4e0fda7d67dd5f2862d8c07b0a80/README/Notes/receipts/plan-003/trials/m5-2027-01-02/nospec-256k) compare the same Q4 binary with and without eager allocation of the two verifier graphs and the multi-token prediction (MTP) graph. All four runs use the same file-backed sidecar, 262,144 slots, FP16 KV, three query heads per group, 32 splits and NAX prefill. They use no history banks and decode one token per step. No weights were removed.

| Order | Unused graphs | Settled process GiB | Settled host wired growth GiB | Host swap-ins (pages) | First / cached tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| First | Allocated | 18.819 | 34.233 | 135 | 21.89 / 21.76 |
| Second | Skipped | 17.006 | 33.157 | 431 | 21.94 / 21.87 |
| Third | Skipped | 17.005 | 32.690 | 206 | 21.99 / 21.96 |
| Fourth | Allocated | 18.819 | 35.258 | 760 | 21.85 / 21.79 |

**Skipping the graphs reduced settled process footprint by 1.81 GiB in both orders.** Host wired growth fell by 1.08 and 2.57 GiB respectively. All four runs had normal pressure and zero new swapouts, but all saw host swap-ins. The wired and process counters overlap. The mapped model accounts for much of the difference. Report **32.69–33.16 GiB of wired growth** in the reduced configuration against the 31.48 GiB compact reservation estimate. The host data cannot establish an exact physical saving. Settled values use the median of ten samples, excluding the final two. Each wired delta subtracts that arm's pre-launch sample.

The coordinator compared all 128 generated IDs and both saved 248,320-float rows per run against the earlier 256K R3 control. Every comparison matched bit for bit. Prefill took 832–834 seconds. Keep this as a candidate for plain decode. Speculation, switching modes and serving were outside this test.

**Why the saving grows with capacity.** The [two verifiers](../../../../../crates/model/src/gpu.rs#L1166) each allocate a [score vector per lane](../../../../../crates/model/src/gpu.rs#L2045). [MTP](../../../../../crates/model/src/gpu.rs#L2878) adds one more vector and one layer of FP16 K and V. For this checkpoint that costs `(3 + 8 + 1) × 24 × 4 + 2 × 4 × 256 × 2 = 5,248` bytes per reserved position. Increasing capacity from 49,152 to 262,144 slots therefore adds 1.041 GiB of avoidable buffers, independent of live length. The difference between the M4 and M5 process savings agrees within 0.01 GiB. Fixed costs include three [recurrent snapshots](../../../../../crates/model/src/gpu.rs#L2069) totaling 432 MiB.

## M1 CPU reference

The [corrected CPU replay](https://github.com/mattmireles/lunatic-local/tree/630a1bf121d360c61ca2d4ed33a8a8c7ff705add/README/Notes/receipts/plan-003/trials/m1-mini) matched 64 of 64 free-running IDs on each of the 134- and 1,161-token prompts. The first logit rows had cosine 0.999995 and 0.999993 against the independent capture. This checks the Prism CPU reference. It does not qualify the Lunatic prototype or establish coding quality.

The earlier 0.981511 result was invalid. [Prism's batch API](https://github.com/PrismML-Eng/llama.cpp/blob/30256a29ac568755d53fc5ee2eea3facd0a780a9/include/llama.h#L1047-L1060) rejects additions after 512 tokens at the original batch capacity. The harness ignored the failure and dropped 583 of the 1,095 prefix tokens. The corrected harness fails on the first rejected addition. With batch capacity 2,048 and microbatch 512, a single 1,095-token call and explicit 512 + 512 + 71 calls followed by the same 66 tokens produced byte-identical logits. The coordinator regenerated both input cases, verified the two reference vectors, compared the two original 248,320-float outputs and recomputed the cosine (0.999992707) and top token (328).

### M1 prefill and token counts

The [M1 Prism Metal trial](https://github.com/mattmireles/lunatic-local/tree/d588d18d92de37a2ffb36ffccbd18b1509e8d65f/README/Notes/receipts/plan-003/trials/m1-mini) reached 6.08 tokens/s over 16 generated tokens at short history. One useful pass at 58.23 GB/s takes about 103.36 ms with negligible KV, compared with 164.47 ms measured. That is 62.8% of the stream reference. Do not extrapolate to 32K.

The coordinator loaded only the pinned Prism vocabulary, applied the completion tool's trailing-newline handling and tokenized the seven input files. The five completed logs match their exact lengths (992, 1,240, 1,984, 3,968 and 5,952 tokens). The apparent 6,100-token timeout combined **two different inputs**. The 12,400-token and 20,150-token prompts timed out after 300 and 400 seconds. Neither measured a full prefill. The 5,952-token prompt completed in 221.28 seconds. Host swapouts increased by 4,844 and 35,128 during the 3,968- and 5,952-token trials, so exclude them from clean timing and RAM comparisons. The host counters cannot identify the responsible process.

## Arithmetic and host readiness

- The [masked-half test](half-mask/README.md) passed every exact case on all five chips. Default compilation changed the last bits of 3,521 of 8,192 stress sums per device. Strict arithmetic matched the ordered reference. On [real checkpoint rows](half-mask/README.md#checkpoint-projection-trial) the Prism fast path improved the weighted latency estimate in both orders on M1 (148.11 → 120.90 ms), M2 (25.95 → 19.40 ms) and M5 (25.03 → 19.60 ms). The second M4 pair was close and M6 results changed direction. These are isolated graph comparisons. The fast path is already available in Prism.
- **Host integration is blocked.** M6 preserved its phase 1 candidate separately. After three reviews the last review ended without a verdict. Seven issues remain across early refusal on three entry paths, FP32 scale validation, concurrent publication, stale sidecar validation and checking the plan against the selected matrix. Neither host code nor production dispatch is part of these trials. A further managed repair and review requires the owner's decision under the `execute-plan` skill. Keep the candidate isolated while the projection gate is closed.
