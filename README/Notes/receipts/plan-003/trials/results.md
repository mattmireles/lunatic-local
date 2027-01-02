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

The [paired stage 0/4/8 controls](m2-2027-01-02/README.md) compare the generic Q4 pipeline with two specialized ones at 32,000 live tokens, 262,144 slots and split off. The two stage 8 runs averaged 66.91 ms per token. That is 35.5% of measured stream bandwidth by the [one-pass model](../../../bonsai-25-metal-benchmarks.md#how-close-to-the-hardware-limit). Both branches matched the reference IDs. The two stage 8 cached endpoint rows differed (cosine 0.999883), and repeated stock runs also drifted. One stage 8 run exactly reproduced both frozen stock hashes. **Hold any default change.** Isolate the prefix state before attributing output differences to the decode schedule.

**Stop projection-only work as a path to a full M2 port.** After the 30.70 ms remaining replay, the 1.5× Q4 target allows 13.91 ms. To beat Prism at 31.38 ms, only **0.68 ms** remains (0.58 ms alternate). Reading the folded weights once at 761.3 GB/s takes 7.36 ms before trit arithmetic or transforms. Continue the portable projection test for M4, which has a larger budget. On M2, the next opportunity is reducing the remaining work.

## M5 Ultra grouped attention

The [R3 test patch and raw measurements](https://github.com/mattmireles/lunatic-local/tree/6a4161f85cc733156751959351e27df1ed636a65/README/Notes/receipts/plan-003/trials/m5-2027-01-02/r3-diag) compare one query per group (R1) with three queries sharing a KV head (R3). Six queries share each of four KV heads. The patch also unrolls operations and changes which lane writes partial sums. The experiment measures that combination.

Each row uses the same Q4 binary in R1, R3, R3, R1 order with NAX attention, 32 splits, FP16 KV, one sequence, no speculation and no history banks. K means 1,000 populated tokens. Each arm generates 64 IDs from the prompt, then another 64 after prefilling the pending token and 64 new tokens. Throughput is the mean of the two rates per setting. The last two columns use mean step time and count one useful read of active weights and KV, plus state traffic. They use the [one-pass model](../../../bonsai-25-metal-benchmarks.md#how-close-to-the-hardware-limit). Actual DRAM traffic can differ.

| Prompt / capacity | First branch tokens/s, R1 → R3 | Cached tokens/s, R1 → R3 | R3 ms/token | Q4 one pass at 1,099.7 GB/s | R3 share of measured bandwidth |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K / 262,144 | 27.68 → 35.47 (+28%) | 27.68 → 35.52 | 28.19 | 16.44 ms | 58.3% |
| 64K / 65,536 | 21.24 → 32.22 (+52%) | 21.19 → 32.29 | 31.04 | 18.35 ms | 59.1% |

The coordinator checked the original 248,320-float rows at both prefill endpoints and all 128 generated IDs per arm. The rows were finite and byte-identical within each length. Every ID matched the corresponding frozen Q4 sequence. No per-step logits were captured. From prefill through cached decode all samples showed normal pressure and zero new swapouts. The replay has no pressure samples. Capacity differs across rows, so compare memory only within a row.

- **Keep R3 as a diagnostic candidate.** The first branch saved 7.94 and 16.04 ms per token. Prefill and cached time to first token showed no material improvement from this switch. At 32K the earlier [NAX attention comparison](https://github.com/mattmireles/lunatic-local/tree/6a4161f85cc733156751959351e27df1ed636a65/README/Notes/receipts/plan-003/trials/m5-2027-01-02/attention) separately took prefill from 48.05 to 37.89 seconds and cached first token from 356 to 212 ms, with identical IDs and numerically close endpoints. Do not multiply those gains. Reject the [eight-split setting](https://github.com/mattmireles/lunatic-local/tree/6a4161f85cc733156751959351e27df1ed636a65/README/Notes/receipts/plan-003/trials/m5-2027-01-02/attention-decode) that changed prefix ID 32 (zero-based).
- **Reprice both targets.** At 32K the rest of the Q4 step measured 17.29 → 9.38 ms. Against the historical 18.38 ms Prism Bonsai step and 1.5× the faster Q4, this leaves 9.00 ms for all 401 projections and shared transforms (9.22 by alternate subtraction). The original custom sum was 34.56 ms. Even the improved 64K budget is only 8.59 ms (8.83 alternate). These are prefix estimates. They still need the alpha/beta correction, a matched Prism repeat and a separate cached replay.
- **Reproduce.** Check out the linked lead revision separately. Run `python3 -B grouped.py /path/to/r3-diag/32k` here, then repeat for `64k`. Pass the corresponding original scratch directory as a second argument to verify the actual FP32 bytes as well as their recorded hashes. [The checker](grouped.py) verifies the recorded configuration, branch lengths, replay inventory, timings, pressure and both budgets.

## Which results transfer between chips?

Compare [M5 Ultra](https://github.com/mattmireles/lunatic-local/tree/6a4161f85cc733156751959351e27df1ed636a65/README/Notes/receipts/plan-003/trials/m5-2027-01-02) and [M6 mini](https://github.com/mattmireles/lunatic-local/tree/32b5461df622c6ae76a1a085276f6b6013fbc1aa/README/Notes/receipts/plan-003/trials/m6-2027-01-02). Times are isolated GPU milliseconds from their per-kernel medians. The coordinator recomputed the count-weighted totals. These rows cannot establish a production speedup.

| Test | M5 Ultra | M6 mini | Decision |
| --- | --- | --- | --- |
| 32K attention, groups 1 with prefetch / 2 / 3 / 6 | 6.72 / 4.40 / 3.75 / 8.53 | 82.04 / 41.90 / 29.21 / 20.28 | Keep different candidates. Reject a universal grouping. |
| 257 synthetic single-row transforms, reference → vectorized | 1.500 → 1.216 | 0.882 → 1.014 | Keep reference on M6. M5 wall time improved only 1.958 → 1.918 ms. |
| 256 real 128-row transforms, reference → fastest | 3.789 → 2.856 | 9.835 → 4.840 | Test M5 FP32 vectorized and M6 FP16 shared separately. Preserve order and rounding. |
| 400 prefill projections, reference / 64-row / sequential 64-row | 89.24 / 114.37 / 122.35 | 338.43 / 351.84 / 360.37 | Reject both wider variants on both chips. |

On M5 the 128-row wall sums for reference projections and the vectorized transform are 93.40 + 3.28 = 96.68 ms, close to the earlier 96.45 ms Prism projection measurement. The boundaries differ and neither is full prefill. On the separate M6 replication, the six-query group took 19.92 ms with prefetch and 19.96 without. The complete rerun supersedes the console-only first attempt. M6 full-step testing stopped on memory pressure with both anonymous and file-backed weights at 49,152 slots. Exclude both trials. Do not retry that workload without enough physical headroom.

## M4 Max grouped attention

The [M4 split test](https://github.com/mattmireles/lunatic-local/tree/bc14d09b575f59307e1bbd8f2d73e841fceae706/README/Notes/receipts/plan-003/trials/2027-01-02-m4-r3) at 32K with 49,152 slots and a file sidecar measured 11.20 tokens/s for split R1 and 16.09 for R3. **The incremental gain over the usual staged path was about 4%.** The same-binary reverse pair was 16.10 R3 against 15.44 staged. An earlier staged run used a different binary and supports only a cross-check. All IDs agreed. Both split variants produced identical saved rows. The cached row differed from staged (cosine 0.999994), so keep the result diagnostic.

Using the average of both R3 prefixes, the Q4-only budget is 62.1345 / 1.5 − 13.51485 = 27.91 ms. The earlier Prism result tightens this to **22.31 ms** (22.40 alternate). The first independent custom measurement was 48.80 ms. A fresh portable candidate must cover the full output head, match the signed scalar oracle and charge transforms before comparison.

## Portable decode projections

**Reject the table kernel.** The [first M2 implementation](half-mask/README.md#signed-output-check) and its test agreed on incorrect unsigned weights. The coordinator independently checked the corrected M4 outputs against the GGUF, including every real row of the last partial head tile. Both variants passed.

On [M4 with shared inputs](https://github.com/mattmireles/lunatic-local/tree/e732c97653b192eb3dbd0a0191c71902549dbcbf/README/Notes/receipts/plan-003/trials/2027-01-02-m4-gemv), the baseline GPU sum was 43.71 ms and the corrected table version took 47.31 ms. The gate/up and down projections together took 27.64 ms in the baseline and 32.74 ms in the table version. Even taking the lower median for each of eight shapes gives **41.98 ms versus 22.31 ms available** before transforms. We have yet to time that mixed schedule. The 47.17 ms figure in the receipt uses only v3's fastest dispatch for each shape.

The GPU timings omit table construction and block sums. The separate synchronous wall totals were 47.34 ms for the baseline and 25.01 ms for Prism. No pressure trace was captured for this comparison. Use these runs to rule out this implementation for promotion. Do not infer sustained throughput, a physical limit or an end-to-end latency ratio from them.

## M4 Max memory at 32,000 live tokens

The [M4 measurements and raw traces](https://github.com/mattmireles/lunatic-local/tree/816a8e1adf8cd9357b480f56f13a0b6d1e5700bf/README/Notes/receipts/plan-003/trials/2027-01-02-m4-memory) use 49,152 slots unless specified. Settled values below are medians of ten samples before teardown. Process and host counters overlap.

| Test | Settled process GiB | Settled host wired growth GiB | Decision |
| --- | ---: | ---: | --- |
| Prism Bonsai resident → mapped | 9.11 → 3.54 | 9.15 → 9.13 | No material host saving. 28.72 → 28.73 tokens/s. |
| Lunatic Q4 resident → file, reverse-order repeat | 20.25 → 4.60 | 20.13 → 20.44 | Charge the mapped weights. No evidence of 15.65 GiB freed. |
| Prism FP16 → Q8_0 for both K and V | 3.54 → 2.13 | 9.13 → 7.74 | Keep FP16 as control. Q8 saves 1,440 MiB allocated KV but slows first-branch decode 28.73 → 27.53 tokens/s. |

The first resident Q4 run had 100 host swapouts. The repeat had zero new swapouts and normal pressure, but both arms still saw swap-ins. The 131,072-slot Q4 trial hit elevated pressure. Exclude affected results from clean memory claims. Reserving 131,072 instead of 49,152 FP16 positions alone costs 5 GiB. On Prism the wired difference was 5.25 GiB.

The smaller-cache trial matched all 128 IDs but changed endpoint logits. Cached throughput increased, while cached time to first token rose from 746 to 831 ms. K-only and V-only Q8 caused large prefill slowdowns and were stopped early. **Reject releasing prefill scratch between turns** on this workload. It saved 0.168 GiB transiently, left peak and settled use unchanged and cost about 200 ms each to release and rebuild.

**Retest the allocation of unused verifier and MTP graphs on an Ultra.** Skipping them for plain Q4 saved 0.771 GiB of process footprint in the initial diagnostic. The reverse-order pair on one binary confirmed 4.600 → 3.826 GiB process and 20.192 → 19.457 GiB wired growth. All 128 IDs and both saved rows matched. Pressure stayed normal, with zero new swapouts but 4 and 12 host swap-ins. Reducing prefill chunks from 512 to 256 saved only 0.090 GiB, slightly slowed prefill and changed both endpoint rows. Retain 512. Keep the speculative scratch saving provisional. Test at 256K with one schedule and identical capacity. Preserve all paths that actually require those graphs.

## M1 CPU reference

The [corrected CPU replay](https://github.com/mattmireles/lunatic-local/tree/630a1bf121d360c61ca2d4ed33a8a8c7ff705add/README/Notes/receipts/plan-003/trials/m1-mini) matched 64 of 64 free-running IDs on each of the 134- and 1,161-token prompts. The first logit rows had cosine 0.999995 and 0.999993 against the independent capture. This checks the Prism CPU reference. It does not qualify the Lunatic prototype or establish coding quality.

The earlier 0.981511 result was invalid. [Prism's batch API](https://github.com/PrismML-Eng/llama.cpp/blob/30256a29ac568755d53fc5ee2eea3facd0a780a9/include/llama.h#L1047-L1060) rejects additions after 512 tokens at the original batch capacity. The harness ignored the failure and dropped 583 of the 1,095 prefix tokens. The corrected harness fails on the first rejected addition. With batch capacity 2,048 and microbatch 512, a single 1,095-token call and explicit 512 + 512 + 71 calls followed by the same 66 tokens produced byte-identical logits. The coordinator regenerated both input cases, verified the two reference vectors, compared the two original 248,320-float outputs and recomputed the cosine (0.999992707) and top token (328).

## Arithmetic and host readiness

- The [masked-half test](half-mask/README.md) passed every exact case on all five chips. Default compilation changed the last bits of 3,521 of 8,192 stress sums per device. Strict arithmetic matched the ordered reference. On [real checkpoint rows](half-mask/README.md#checkpoint-projection-trial) the Prism fast path improved the weighted latency estimate in both orders on M1 (148.11 → 120.90 ms) and M2 (25.95 → 19.40 ms). The second M4 pair was close and M6 results changed direction. The M5 fast-path toggle is still open.
- **Host integration is blocked.** M6 preserved its phase 1 candidate separately. After three reviews the last review ended without a verdict. Seven issues remain across early refusal on three entry paths, FP32 scale validation, concurrent publication, stale sidecar validation and checking the plan against the selected matrix. Neither host code nor production dispatch is part of these trials. A further managed repair and review requires the owner's decision under the `execute-plan` skill. Keep the candidate isolated while the projection gate is closed.
