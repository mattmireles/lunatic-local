# M2 Air decode notes

First measured 2026-12-31 on stock LunaRoute `d13bfb7` (fork `main` at `2f7703c` has the same `crates/`) for [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) Phase 4. Every number below is from one MacBook Air (`Mac14,15`: Apple M2, 10-core GPU, `Apple8` family, 24 GiB, macOS 27.2.1, no fan), taken locally on that machine under `/tmp/qween-gpu.lock` inside `heavy.sh --quiet`. They do not describe another chip. The decode-roofline method and the other chips are in [decode-roofline.md](decode-roofline.md) on branch `perf/decode-roofline-01a2`; the raw output is in [the receipts](receipts/plan-001/m2-air/README.md).

Models: `Qwen3.5-0.8B-Q4_K_M.gguf` (SHA-256 `bd258782e35f7f45…`) and `Qwen3.5-4B-Q4_K_M.gguf` (`00fe7986ff5f6b46…`), the Plan 001 artifacts. Decode tool: `perf_graph --breakdown` from [PR 420](https://github.com/lunaroute/lunatic-local/pull/420) at `c66eab4`, with `LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1 PERF_BREAKDOWN_ROUNDS=5 PERF_BREAKDOWN_TOKENS=4`, position 71.

**Read every row with its GPU state.** On this Mac the decode rate falls by 25 to 40 percent after about three minutes of continuous GPU load and returns within 30 seconds of idle. Rows marked *cool* were taken after at least eight minutes without other GPU work. Rows taken between 15:19 and 16:20 PT on 2026-12-31 had Botnet jobs, a cargo build or a screen-sharing session on the same Mac, and are marked *hot*. `heavy.sh --quiet` does not see screen sharing or a Botnet job that does not hold the GPU lock.

**Quick filter:** `grep -n "— Active" README/Notes/m2-air-decode-notes.md`

---

## Issue: Sustained decode on the fanless M2 Air drops 25 to 40 percent while the memory rate does not — Active

**First spotted:** 2026-12-31
**Status:** Active. Measured, cause narrowed to the GPU's sustained state. No software fix yet.

### Summary

With the GPU cool, stock decode of Qwen3.5-4B Q4_K_M runs at 25.2 tok/s and its weight matvecs read at 76 GB/s, 91 percent of the 84 GB/s this chip streams to a plain read. After three to four minutes of continuous decode the same binary records 46 to 55 ms per token instead of 39, while a streaming read in the same minute still measures 88 GB/s. The engine is at the memory rate in bursts; the remaining decode cost on this machine is in how long the rate holds.

### Symptom

```text
cool, 4B     recorded 39.3 to 40.6 ms/token   matvec arm 35.8 to 36.9 ms (74 to 76 GB/s)
4 min later  recorded 46.3 to 55.3 ms/token   matvec arm 42.6 to 52.1 ms
same minute  memstream 1 256 8192: 88.4 GB/s
30 s idle    recorded 39.2 ms/token
```

### Method

Stock tool, 4B, one measurement every 10 s for 4 minutes 16 s, then idle gaps. All 30 measurements are in [thermal.txt](receipts/plan-001/m2-air/thermal.txt).

| Time since the first measurement | Recorded ms/token (runs) | `ProcessInfo.thermalState` |
| --- | --- | --- |
| 0 to 2 min | 39.2 to 41.4 (13 runs) | nominal, fair from the eighth run |
| 2 to 2.7 min | 40.4 to 42.9 (4 runs) | fair |
| 2.8 to 3.3 min | 46.3, 47.3, 53.0, 53.4 (4 runs) | fair |
| 3.6 to 4.4 min | 48.1, 55.3, 48.4, 46.2, 54.0 (5 runs) | fair |
| 30 s idle | 39.2 | nominal |
| 60 s idle | 39.4 | nominal |
| 120 s idle | 40.0 | nominal |
| 240 s idle | 39.3 | nominal |

The streaming read was 88.4 GB/s right after the load and 90.0 GB/s after the recovery. The same binary measured 63 to 72 ms per token during the hot session, with the matvec arm at 60 to 66 ms.

A stock server at the same model, context and prompts ran 18.2 to 18.7 tok/s over five 700-token replies in the hot session and 23.9 to 24.2 tok/s over two replies with the GPU cool. The two runs differ in GPU state and possibly in whether burst-lookup drafting was active, which the server log does not record ([sustained-summary.txt](receipts/plan-001/m2-air/sustained-summary.txt)).

### Root cause

TBD in part. Not the memory: the streaming read does not drop. Not a kernel defect that shows when the chip is cool: the same matvecs read at 74 to 76 GB/s then, and the real shader dispatched from a plain `MTLComputeCommandEncoder` reads 69.5 to 70.7 GB/s at 160 to 2,048 threadgroups. What changes is how fast the GPU executes the matvec's instructions between loads: in the hot session a plain streaming kernel with one load in flight per lane kept 70 to 78 GB/s while the matvec arm measured 42 to 45 GB/s. Which clock or power limit changes has not been measured directly; `thermalState` reports only fair and returns to nominal at once.

### Fix

Nothing to promote. The lever on this machine is fewer instructions per weight byte in the K-quant decode matvec, which would keep the matvec at the memory rate for as long as a streaming kernel stays there. That is worth 25 to 35 percent of the sustained 4B token and nothing in bursts. The instruction count is set by the scalar float block math in `crates/vk/metal_shaders/gemv_kq.metal` (about 125 vector instructions per 48 bytes read by a lane); the candidate is the `simdgroup_matrix` route that the prefill kernels on this chip already use.

### Verification

```bash
bash tmp/run_thermal.sh   # source in the receipts: 26 back-to-back measurements, then idle gaps
LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1 PERF_BREAKDOWN_ROUNDS=5 PERF_BREAKDOWN_TOKENS=4 \
  ./perf_graph --model Qwen3.5-4B-Q4_K_M.gguf --breakdown tmp/breakdown.json
./memstream 1 256 8192
```

---

## Stock decode and prefill with the GPU cool

Decode, three runs per arm at 16:28 to 16:29 PT, [summary.txt](receipts/plan-001/m2-air/summary.txt):

| Arm | 4B ms | 0.8B ms |
| --- | ---: | ---: |
| `recorded` (the shipped path) | 39.68 (25.2 tok/s) | 9.08 (110.1 tok/s) |
| `items` | 39.55 | 9.14 |
| `matvecs` | 35.84 (76.2 GB/s) | 7.13 (74.3 GB/s) |
| `matvecs_bar` | 37.52 | 8.03 |
| `full_bar` | 40.47 | 9.51 |

| Part of the token | 4B | 0.8B |
| --- | ---: | ---: |
| Matvec work | 35.84 ms, 90 percent | 7.13 ms, 79 percent |
| Drain at barriers | 1.68 ms, 4 percent | 0.89 ms, 10 percent |
| Small kernels | 2.02 ms, 5 percent | 1.12 ms, 12 percent |

`LUNATIC_METAL4=0` (the Metal 3 command queue) gave 39.3 to 40.6 ms against 39.1 to 40.6 ms for Metal 4 in three alternating pairs per model ([metal4-ab.txt](receipts/plan-001/m2-air/metal4-ab.txt)).

Streaming read (`memstream`, median of 7):

| Buffer | Threadgroups of 256 threads | GB/s |
| --- | ---: | ---: |
| 0.5 GiB | 8,192 | 83.6 (best 85.8) |
| 1 GiB | 8,192 | 77.3 |
| 2 GiB | 8,192 | 76.2 to 79.8 |
| 1 GiB | 4,096 | 74.8 |
| 2 GiB | 4,096 | 74.3 |
| 4 GiB | 4,096 (the standard configuration) | 57.7 and 63.0 |

The standard `memstream 4 256 4096` reads 23 to 27 percent low on this machine: a 4 GiB buffer does not fit beside the other 14 to 17 GiB in use, and one million threads in flight leave the memory underused. Against 84 GB/s the weight-read floor is 32.5 ms for the 4B (2.73 GB) and 6.3 ms for the 0.8B (0.53 GB); the cool tokens are 1.22 and 1.44 times that.

Prefill with the GPU cool, stock `perf_graph --pp`, average of three trials ([prefill-cool.txt](receipts/plan-001/m2-air/prefill-cool.txt)):

| Model | 512 tokens | 4,096 tokens | Hot session, 512 / 4,096 |
| --- | ---: | ---: | ---: |
| 4B | 237.6 tok/s | 212.6 tok/s | 199.7 to 222.8 / 163.6 to 176.9 |
| 0.8B | 1,403 tok/s | 1,100 tok/s | 1,321 to 1,345 / 947 to 1,018 |

The FP16 `simdgroup_matrix` matmul reference from the roofline receipts reaches 1.21 TFLOPS at 1024, 1.73 at 2048 and 1.75 TFLOPS at 4096 on this chip. The 4B's weight matmuls are about 6.1 GFLOP per token, so its cool 512-token prefill runs at about 1.46 TFLOPS, 83 percent of that reference. The reference is a plain simdgroup kernel, not the hardware ceiling.

Server rows, stock `serve --ctx 8192`, default path with burst-lookup drafting:

| Model and state | Time to ready | TTFT, 57-token prompt | Footprint after load | Footprint after replies | Decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4B, stock, in-memory weights, hot | 5.96 s | 583 to 826 ms | 3,397 MB | 3,996 MB after 3,500 tokens | 18.2 to 18.7 tok/s |
| 4B, stock, second run, in-memory weights, cool | 2.05 s | 591 to 613 ms | 3,421 MB | 3,661 MB after 1,400 tokens | 23.9 to 24.2 tok/s |
| 4B, PR 424 (`bead6bf`), in-memory weights | 5.16 s | 599 ms on the first reply | 3,296 MB | 3,540 MB after 1,400 tokens | not compared |
| 0.8B, stock, hot | 1.11 s | 145 to 170 ms | 931 MB | not sampled | 83 to 246 tok/s per reply |

`info --ctx 8192` estimates 3.32 GiB for the 4B (weights 2.54, KV 0.25, state 0.05, fixed 0.48) and 1.08 GiB for the 0.8B.

**Where the server keeps its weights** (upstream `717a247c`, clean environment, 4B plus the DFlash drafter below, context 8192, [batch5.txt](receipts/plan-001/m2-air/batch5.txt)):

| Weights | Time to ready | Footprint after load | After one reply |
| --- | ---: | ---: | ---: |
| `.qsc` files for the trunk and the drafter, default mode | 1.85 to 1.88 s | 1,190 MB | 1,298 MB |
| Trunk from its `.qsc` file, drafter laid out in memory (its file did not exist yet) | 2.83 s | 1,834 MB | 1,942 MB |
| `--sidecar memory` (both laid out in memory) | 2.4 to 2.8 s | 4,440 MB | 4,548 MB |

The default mode reuses a valid `.qsc` and prints no `laid out` line; otherwise it lays the weights out in memory and writes nothing, so a model that fits never gets its file unless `sidecar build` or `--sidecar file` writes it. These are `phys_footprint` numbers only: a file-backed mapping that the process still holds resident is not counted in it (the Decision-8B rows below show a Metal mapping of 5.4 GB counted as resident and dirty shared memory), so the 1,190 MB row does not by itself prove that less RAM is held. The resident size of the mapping by region was not read for these rows; treat the file-backed figure as the process's account, not as freed memory. The earlier rows that printed `laid out ... in memory` with the file present (5.96 s and 2.05 s to ready, 3.4 GB) were taken by a shell that had exported `LUNATIC_SIDECAR=memory`; today's runs start the server with that variable removed.


---

## DFlash drafter on the M2 Air: 1.5 times on average, not the plain greedy text — Active

**First spotted:** 2026-12-31
**Status:** Active. Measured once in a warm GPU state on upstream `717a247c`. A fix that keeps the plain greedy text is being built (below).

### Summary

`Qwen3.5-4B-DFlash-Q8_0.gguf` (0.63 GiB, `magnitudedev/Qwen3.5-4B-DFlash-GGUF`) next to the 4B trunk is picked up by `serve` on its own (backend line `metal4 (dflash+weaver+burst)`). Three greedy prompts, 512 tokens at most, plain server first and then the drafter server:

| Prompt | Plain tokens and time | Drafter tokens and time |
| --- | ---: | ---: |
| Bicycle, plain prose | 247 in 14.4 s (17.2 tok/s) | 294 in 18.4 s (16.0 tok/s) |
| Python function with explanation | 512 in 38.3 s (13.4 tok/s) | 512 in 14.3 s (35.8 tok/s) |
| Five ways to save energy | 146 in 9.4 s (15.5 tok/s) | 145 in 10.1 s (14.4 tok/s) |
| All three | 905 in 62.1 s (14.6 tok/s) | 951 in 42.8 s (22.2 tok/s) |

The drafter pays on long generations and costs a little on short ones. The numbers are from the sustained GPU state (the GPU had been decoding for about three minutes); the rate with the GPU cool is still to measure.

The greedy text changes. Each reply is the plain text for its first 765, 494 and 462 characters and then differs to the end; the drafter server gives the same text on every run. The batched verify writes FP16 logits and sums each projection in another order than the single-token step, so two logits that are close can rank the other way and the continuation leaves the plain one. Plain decode at temperature 0 does not have that step.

### Fix in progress

[PR 421](https://github.com/lunaroute/lunatic-local/pull/421) stays unrelated. On branch `perf/m2-air-dflash-exact-rescore` the greedy decisions of a verified block are compared against the margin between the two best logits of each row, and a row closer than a frozen margin is recomputed with the stock single-token step from the block's start state, the step plain decode takes. The gates are those set in `lunatic-local-plan-001` #272: the margin above the largest batched-against-single-token logit difference, exact greedy text and finish reason on the frozen prompts, exact seeded output where sampled verification is affected, matched-cut state parity, five paired runs at no less than 1.52 times decode with no cell more than 3 percent slower, and the rescore frequency and cost reported. Until they pass the drafter stays an opt-in whose output differs.

---

## Kernel changes measured on this chip: none faster

All comparisons alternate the two builds inside one session. The GPU was hot during these sessions, which lowers both sides alike.

| Change | Result on the M2 Air |
| --- | --- |
| One row per simdgroup, [PR 421](https://github.com/lunaroute/lunatic-local/pull/421) at `179318a5` against the stock tile | 4B 53.14 to 53.83 ms (1.013, one row faster in 4 of 10 runs); 0.8B 10.12 to 9.92 ms (0.981, faster in 7 of 10). No gain. |
| Load-ahead by two iterations in the Q4_K loop of `gemv_kq.metal` | 4B 48.03 and 49.13 ms against 51.38 and 51.87; 0.8B 9.64 to 10.77 against 10.23 to 10.80. Slower. |
| Staging 8 or 4 blocks per tile instead of 16 | Single-step matvec arm 43.6 ms against 56.9 and 57.1. Slower. |
| Reading each lane's activation bytes from device memory instead of staging them through threadgroup memory (standalone copy of the loop) | 27 to 32 percent slower at 160 to 8,192 threadgroups. |
| Metal 3 command queue against Metal 4 | No difference. |

Microbenchmarks behind the reading ([receipts](receipts/plan-001/m2-air/README.md)):

- The real shader, compiled from `gemv_kq.metal` and dispatched from a plain `MTLComputeCommandEncoder` with the engine's layout and random data, takes 191 µs for 576 threadgroups of 16 rows at K = 2560 (69.5 GB/s) and 669 µs for 2,048 (70.5 GB/s). Through the engine's own pipeline in the hot session the same shape took 268 µs at 512 threadgroups (43.9 GB/s). The grid-rate curve from the engine pipeline (`gemv_kq_grid_curve` on branch `tmp/m2air-knobs`) is a hot-session measurement.
- A synthetic kernel with the matvec's access pattern (16 rows per threadgroup, two rows per lane, one 8-byte code load and one 16-byte parameter load per row per iteration) and its block math reads 81 to 103 GB/s at 576 to 8,192 threadgroups, with or without a 9.7 KiB threadgroup buffer. The access pattern, the math between loads and the threadgroup memory size do not hold the real kernel back.
- A dependent-load probe with a 16 KiB threadgroup buffer ran only 10 threadgroups of 256 threads at once on the 10 cores. The static buffer size was the same in every variant of that probe, so it measures one point, not the per-core threadgroup memory of an `Apple8` core.



---

## Nemotron-3.5-Decision-8B Q4_K_M on the M2 Air: slow long-state prefill, a workspace that grows, no reuse — Active

**First spotted:** 2026-12-31
**Status:** Active. Measured on stock `717a247c`; no change made. The owner's priority for this model family.

### Summary

The decision model loads in about 2 s and holds 5.9 GB, 5.4 GB of it Metal memory for the weights. A `/v1/decisions` call costs about 13.6 ms per packed token (75 tok/s), the state is packed once per question, an identical request repeated re-prefills everything (`cached_tokens` 0), and the workspace grows to the next power of two of the longest request and stays. A 32K state is about 7 minutes of prefill for one question.

### Method

`ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF` Q4_K_M (5.37 GiB), `serve --ctx 8192`, clean environment, `vmmap --summary --resident` and `footprint` for memory ([dec8b-rows-noq.jsonl](receipts/plan-001/m2-air/dec8b-rows-noq.jsonl), [vmmap](receipts/plan-001/m2-air/dec8b-stock-8192.vmmap.txt)).

| Measure | Value |
| --- | --- |
| Time to ready | 1.85 to 2.9 s |
| `phys_footprint` after load, peak | 5,850 MB, 5.7 GB |
| By region after load: Metal shared memory | 5.4 GB resident, 5.4 GB dirty |
| By region after load: mapped file (the GGUF) | 5.4 GB virtual, 302 MB resident |
| By region after load: Malloc | 366 MB (Malloc Large 335 MB at load, 182 MB later) |
| Resident total after load | 6.2 GB |
| `phys_footprint` after one 4,157-token request, peak | 9.2 GB, 11.1 GB |
| Prefill, default layout | 296 tokens 2.7 s; 974 tokens 11.4 s; 2,197 tokens 29.9 s; 4,157 tokens 91 s |
| Packed tokens, default layout | Q=1 304; Q=2 591 (the state once per question) |
| Packed tokens, `LUNATIC_NEMOTRON_DECISION_LAYOUT=state_sees_no_questions` | Q=1 304; Q=2 360; Q=8 791 |
| Q=8 in that layout | 791 tokens 6.58 s; 1,367 tokens 13.8 s |
| That layout's prefill | 184 tokens 1.64 s; 880 tokens 7.61 s: 8.3 ms per token |
| Prefix reuse | none: an identical request repeated takes the same time and reports `cached_tokens` 0 |
| `info` | 5.21 GiB at every context; it does not model the decision workspace |

Outputs differ between the two layouts on the same state: on the 304-token state `p(ok)` is 0.0038 in the default layout and 0.0257 in the other; on the two-question set the answers are 0.954 and 0.857 against 0.893 and 0.871. The shared layout is faster and is not the default.

### A Qwen4 exact-width test that fails here

[PR 469](https://github.com/lunaroute/lunatic-local/pull/469) at `e9db6d25`, its own real-model test `qwen4_exact_width_graphs_bit_parity_real` with the first shard of Qwen4-35B-A3B UD-IQ1_M and the weights laid out in memory: the engine loads and the test stops at its first comparison, `real exact-width M=5 vs padded M=8: layer 0 row 0 col 0: 0 vs -0.0056589553`, the exact-width dump holding a zero where the padded dump holds a value. The toy test of the same change passes here. A scratch count on the same head shows the whole exact-width dump is zero (1,638,400 of 1,638,400 elements; the padded dump has none), and the pull request's owner then explained why: the exact-width graphs are enabled on Apple9 GPUs only, so on this Apple8 chip the M=5 slot is never written and the test read an empty buffer. The test now returns early on other GPUs; the engine's behavior on this chip does not change with that pull request ([seq34.txt](receipts/plan-001/m2-air/seq34.txt)).

### A state K/V cache measured here

[PR 466](https://github.com/lunaroute/lunatic-local/pull/466) at `b283c3bf` (`LUNATIC_NEMOTRON_DECISION_STATE_CACHE=1`, layout `state_sees_no_questions`), eight questions over one state, each request twice, two runs per length: 4,231 tokens 43.3 and 43.7 s for the first request, 5.85 and 5.77 s for the second; 7,111 tokens 88.7 and 92.3 s, then 7.0 and 8.1 s; answers identical between the two requests every time. Footprint after load 5,565 MB, after the 4,231-token state 6,353 MB, after the 7,111-token state 6,746 MB with a 7,741 MB peak. `cached_tokens` stays 0 on the second request. States of 520 to 880 tokens gain nothing: the second request takes the same 4.5 to 4.7 s as the first, with the cache on or off ([seq32.txt](receipts/plan-001/m2-air/seq32.txt), [seq33.txt](receipts/plan-001/m2-air/seq33.txt)).

### The decision tile and the 16-bit copies together, measured here

The scratch branch `scratch/decf16-on-460` at `42866e80` (PR 460's bounded tile with PR 465's 16-bit weight copies) against main, Decision-8B Q4_K_M, default layout, two runs each: every answer digest identical to main, and times equal within the spread between runs, from 184 tokens in 1.75 s against 1.73 to eight questions over 7,016 tokens in 61.4 and 62.7 s against 61.9 and 65.5 s; footprint after load 5,565 MB against 5,850 on the older stock build `717a247c`. The copies are off by default on this chip, so that difference comes from the newer base these branches are built on, not from the copies ([seq35.txt](receipts/plan-001/m2-air/seq35.txt)).

### A paired-head attention tile measured here

[PR 467](https://github.com/lunaroute/lunatic-local/pull/467) at `05c64608` (`LUNATIC_DECISION_PAIRED=1`, one threadgroup serving two query heads that share a key-value head) against the stock tile in the same build, alternating twice: no difference outside the spread between runs on any of the 16 requests per run, from 184 tokens in 1.7 s to eight questions over 7,016 tokens in 61.9 to 67.6 s; every answer digest identical; footprint after load 5,565 MB either way ([seq31.txt](receipts/plan-001/m2-air/seq31.txt)). The same tile measured 21 percent less time on an M2 Ultra; on this chip the time is not in that kernel's key and value reads.

### Where the time of a decision request goes on this chip (estimate from measured times)

Three measured facts bound the levers for this model on the M2 Air:

- With the state cache of [PR 466](https://github.com/lunaroute/lunatic-local/pull/466) the second request over a 4,231-token state takes 5.9 s against 43.3 s for the first, so the pass over the state is about 86 percent of a request.
- The paired attention tile of [PR 467](https://github.com/lunaroute/lunatic-local/pull/467), which halves the attention's key and value reads, changes nothing here, so that pass is not bound by those reads.
- The shared layout (`LUNATIC_NEMOTRON_DECISION_LAYOUT=state_sees_no_questions`), which packs the state once instead of once per question, takes 8.3 ms per packed token against 13.6 in the default layout and gives the 8-question request 791 packed tokens instead of thousands.

A dense forward pass costs about 16 GFLOP per token for an 8-billion-parameter model. The default-layout request of eight questions over 7,016 packed tokens took 61.9 s, which is about 1.6 TFLOPS; the same chip prefills Qwen3.5-4B at about 250 tok/s at 512 tokens, about 1.75 TFLOPS. So the state pass runs at roughly the matrix rate this chip reaches elsewhere, and the levers left on the M2 Air are to do the pass once per state rather than once per question (the shared layout) or not at all on a repeated state (the cache), not a faster kernel. These rates are arithmetic on measured times and parameter counts, not measured FLOPS.

### Long context (arithmetic, not measured)

From 13.6 ms per packed token: a 32K state is about 7.4 minutes of prefill for Q=1 in the default layout and about 59 minutes for Q=8; in the shared layout about 4.5 minutes for Q=8 at 8.3 ms per token. The workspace holds 14 F32 and U32 buffers per token, about 225 KB by the code's sizes; the measured growth after the 4K request was larger than that count predicts. At 32K that is 7 to 14 GB above the 5.4 GB of weights, at 64K twice that, and at 100K the rounding to 131,072 puts it beyond this Mac. None of these sizes was run.

### Fix

Nothing promoted. The owner's decision track (see the plan room, #321 and #373) holds the work: a workspace sized to the request and freed afterwards, a fit guard before allocation, `info` that reports the workspace, the shared layout behind an accuracy gate, and reuse of a repeated state.

---

## Issue: Long conversations of Qwen3.5-4B on the M2 Air: the cache stops at 32K tokens and decode slows with position — Fixed (PR 453 and PR 462 merged)

**First spotted:** 2026-12-31
**Status:** Fixed. Measured on stock `717a247c`. The cache limit is fixed by [PR 453](https://github.com/lunaroute/lunatic-local/pull/453) and the decode attention by [PR 462](https://github.com/lunaroute/lunatic-local/pull/462) (staged loads, off by default; `LUNATIC_ATTN_STAGE=4` enables them), both merged on 2027-01-01; [PR 464](https://github.com/lunaroute/lunatic-local/pull/464), also merged that day, shortens the cold prompt (13.0 percent less to the first token of a 19.6K-token prompt here).

### Summary

A long conversation pays in three places on this Mac. A cold prompt of 19K tokens prefills at 143 tok/s, one of 38K tokens at 85 to 93 tok/s, and one of 104K tokens in 36.6 minutes at 47 tok/s. The second turn of a conversation above about 32K tokens re-prefills the whole conversation (38K tokens: 440 s to first token) because the saved-conversation banks of the Metal engine may hold at most 1 GiB and 38K tokens of attention KV are 1.2 GiB; below 32K the second turn takes 2 to 3 s. Decoding slows as the conversation grows: 23.5 tok/s at 600 tokens, 15.0 at 10K, with short-context controls at 23 to 25 tok/s on either side, which is 2.7 µs of attention per context token per generated token. With the staged decode attention a decode step at 16K costs 60.6 ms instead of 101.6 ms and the logits do not change.

### Method

`Qwen3.5-4B-Q4_K_M.gguf`, `serve --no-draft`, clean environment, `prefix_probe.py` (one cold prompt, then two follow-up turns, reading `usage.prompt_tokens_details.cached_tokens`), `decode_vs_position.py` (a reply at a position with short-context replies before and after it) and the ignored test `crates/model/tests/qwen35_decode_position.rs` on the branch (one decode step timed whole and with only the weight matvecs). Raw rows: [seq2.txt](receipts/plan-001/m2-air/seq2.txt), [seq3.txt](receipts/plan-001/m2-air/seq3.txt), [seq4.txt](receipts/plan-001/m2-air/seq4.txt), [codelc.txt](receipts/plan-001/m2-air/codelc.txt).

### Cold prompt

| Context | Prompt tokens | Seconds to first token | Prefill rate | GPU state |
| --- | ---: | ---: | ---: | --- |
| 32768 | 18,924 | 132.6 | 143 tok/s | warm |
| 65536 | 18,819 | 149.5 | 126 tok/s | after the previous run |
| 65536 | 29,905 (18,432 shared with the previous conversation) | 140.8 | 212 tok/s of new tokens | warm |
| 65536 | 38,191 | 410.3 | 93 tok/s | after 4 minutes idle |
| 65536 | 38,377 | 454.2 | 85 tok/s | warm |
| 131072 | 65,702 | 1,010.7 | 65 tok/s | after 2 minutes idle |
| 131072 | 103,796 | 2,197.4 | 47 tok/s | after 2 minutes idle |

Doubling the prompt from 19K to 38K multiplies the time by 2.8 to 3.4; a fit of the two rows gives about 290 s of quadratic attention at 38K, 64 percent of the total. From 65K to 104K the time grows by 2.2 for 1.6 times the tokens, and a 104K-token cold prompt takes 36.6 minutes at 47 tok/s.

Qwen3.6-35B-A3B UD-IQ2_M (MoE) at context 32768 on the same local build ([seq12.txt](receipts/plan-001/m2-air/seq12.txt)): `info` 11.88 GiB with 0.62 GiB of KV; after load `phys_footprint` 12 GB (the weights are a mapped file; resident total 867 MB after load and 1.4 GB after the calls); a cold prompt of 31,964 tokens in 293.9 s (109 tok/s); the second turn 31,960 cached in 1.89 s; a 63-token reply at position 32,057 at 15.3 tok/s with the GPU warm; swap 993 MB before and after.

### A prefill attention change measured here

[PR 464](https://github.com/lunaroute/lunatic-local/pull/464) at `69147f59` (the per-row rescale of the prefill attention accumulators through a diagonal tile) against main `42d14e94`, two builds from the same main, Qwen3.5-4B Q4_K_M, context 65536, a cold 19.6K-token prompt, time to the first token, alternating: 127.6 s main, 111.0 s with the change, 127.6 s main, 110.9 s with the change, 13.0 percent less ([seq29.txt](receipts/plan-001/m2-air/seq29.txt)).

### A Q5_K decode change measured here

[PR 471](https://github.com/lunaroute/lunatic-local/pull/471) at `1e8a685c` (the fast decode block for Q5_K weights) against main `42d14e94`, Qwen3.5-4B Q5_K_M, `--no-draft`, greedy replies of 256 tokens, alternating: a chat reply 24.3 and 24.4 tok/s on main against 26.7 and 26.9 with the change (about 10 percent faster; the same change measured 2.2 percent on an M4 Max); a copy-heavy reply over a 5,085-token document 71.5 and 72.2 against 73.7 and 73.5; texts identical in every pair ([seq30.txt](receipts/plan-001/m2-air/seq30.txt)). `lunatic-local bench` on the same weights gave a composed 68.4 and 72.9 GB/s against 76.8 and 73.8 GB/s, within the spread between runs.

### Second turn of a conversation (context 65536)

| Build | Conversation tokens | Cached tokens on the second turn | Second turn, seconds to first token | Third turn |
| --- | ---: | ---: | ---: | ---: |
| stock | 18,819 | 18,815 | 2.24 | 2.08 s |
| stock | 29,905 | 29,901 | 2.62 | 2.50 s |
| stock | 38,421 | 0 | 439.9 | |
| bank budget branch | 38,191 | 38,187 | 3.38 | 3.23 s |
| bank budget branch, context 131072 | 65,702 | 65,698 | 4.88 | 4.69 s |
| bank budget and staged attention (local build) | 103,796 | 103,792 | 6.11 | 6.04 s |

The saved-conversation banks may hold 1 GiB (`max_budget` in `Qwen35MetalEngine`, one third of the free working set clamped to 1 GiB). A bank holds the attention KV of the conversation, 32 KB per token for this model, so 30,464 rows (0.95 GiB) are saved and 38,912 rows (1.24 GiB) are not: `sync_bank_anchor` returns without saving when the growth would pass the budget, and the next turn reports `cached_tokens` 0. The free working set on this Mac is about 15 GiB, so one third of it is about 5 GiB. The branch sets the budget to one third of the free working set, capped at 8 GiB, and never above one third.

### Memory (`phys_footprint`; resident total from `vmmap --summary --resident`)

| Server | After load | After calls |
| --- | ---: | ---: |
| stock, context 32768 | 1.5G | 2.5G, of which the `.qsc` mapped file 2.5G |
| stock, context 65536 | 2,623 MB | 3,674 MB after the 19K and 30K conversations |
| bank budget branch, context 65536 | 2,620 MB | 4,242 MB after the 38K conversation; swap 1,153 MB before and after |
| bank budget branch, context 131072 | 4,717 MB | 7,228 MB after the 65,702-token conversation; swap 1,153 MB before, 1,137 MB after |
| bank budget and staged attention (local build), context 131072 | 4,717 MB | 8,413 MB after the 103,796-token conversation; swap 1,001 MB before, 993 MB after |
| context 131072 (`info`) | kv 4.00 GiB, total 7.07 GiB of the 17.76 GiB heap | |

### Decode against the position (stock, context 32768)

Over HTTP, 128-token replies ([decode-vs-position.json](receipts/plan-001/m2-air/decode-vs-position.json)):

| Position of the reply | Decode | Short reply before it | Short reply after it |
| ---: | ---: | ---: | ---: |
| 610 | 23.5 tok/s | 23.4 | 25.0 |
| 2,384 | 21.4 tok/s | 25.2 | 24.1 |
| 4,912 | 18.7 tok/s | 24.6 | 24.2 |
| 10,005 | 15.0 tok/s | 24.4 | 23.3 |
| 19,014 (earlier run) | 7.8 tok/s | | |
| 103,900 (100K conversation, staged decode attention `LUNATIC_ATTN_STAGE=4`, GPU after 37 minutes of prefill) | 9.4 tok/s | | |

One decode step of the GPU test:

| Position | Step | Weight matvecs | Everything else |
| ---: | ---: | ---: | ---: |
| 2,048 | 47.2 ms | 39.8 ms | 7.4 ms |
| 8,192 | 66.4 ms | 41.5 ms | 24.9 ms |
| 16,384 | 94.8 ms | 49.3 ms | 45.5 ms |

The part that is not a weight read grows by 2.66 µs per context token; at 16K it is 48 percent of the step. Reading the attention KV of 16K tokens takes about 7 ms at the 76 GB/s this chip reads at, so the decode attention runs about six times above its memory floor. The kernel is one threadgroup of 256 threads per query head (16 threadgroups for the model), whose eight warps each walk the context one position at a time with a dependent load, score and softmax update per position.

### Fix

The bank budget: `history_bank_budget` in `crates/model/src/qwen35_metal.rs` with a unit test, [PR 453](https://github.com/lunaroute/lunatic-local/pull/453), merged on 2027-01-01; a 38K conversation keeps its cache at 1.6 GiB more Metal memory on this Mac, a 64K one at 2.5 GiB. With no working set free the budget is 0 and nothing is saved: requests still run (a 300-token and a 2,200-token request served twice on the 0.8B and the 4B with identical logits and no restored rows, `qwen35_bank_budget`), and `LUNATIC_BANK_BUDGET_MB` sets the budget for A/B runs. The budget is soft as before: a bank grown in steps, or the pinned bank, can end above it.

The decode attention is the cost, and staging its loads removes most of it. The dense Qwen3.5 decode graph runs the attention as the fused gated-Q8 kernel (op 3), one threadgroup per query head whose eight warps walk the context one position at a time. Measured on the stock graph with the position register moved (`qwen35_decode_position`, recorded step, context prefilled to 16,384): 82.6 to 89.0 ms at position 16,384 against 43.6 to 46.2 ms at position 100, where the attention reads 101 rows and everything else is the same work. So the attention over a 16K context is 40 to 46 ms of a 90 ms step; reading that context's attention KV once per query head is about 2 GB per generated token, four query heads per KV head reading the same rows.

Two earlier arms changed a per-query-head attention (op 1) that this graph never dispatches, so their "no change" timing and "identical logits" compared the stock kernel with itself; they are not counted here. A grouped variant (one threadgroup per KV head serving its four query heads) was exact when launched with two or four threadgroups per KV head and gave the same step time as the staged loop (104.0 to 62.5 ms at 16K, [seq8l.txt](receipts/plan-001/m2-air/seq8l.txt)); launched with one threadgroup per KV head it changed the logits, for a reason not found, so it was not kept (rule 7 below).

The kept change gives the op-3 kernel the staged loop the 128-wide plain decode already has: `LUNATIC_ATTN_STAGE` positions' K and V are loaded per lane before the softmax updates, each score is the plain loop's ordered dot and the recurrence keeps the plain loop's position order ([PR 462](https://github.com/lunaroute/lunatic-local/pull/462), merged on 2027-01-01). Two graphs of the same weights in one process, plain and staged, prefill the same tokens and take greedy steps from the same state:

| Position | Logits after each of 16 greedy steps | Decode step, plain | Decode step, staged | Not a weight read, plain | Not a weight read, staged |
| ---: | --- | ---: | ---: | ---: | ---: |
| 2,048 | identical | 44.1 ms | 40.1 ms (1.10x) | 8.1 ms | 3.1 ms |
| 16,384 | identical | 101.6 ms | 60.6 ms (1.68x) | 50.5 ms | 4.8 ms |

Raw rows: [seq8n.txt](receipts/plan-001/m2-air/seq8n.txt) (16K and 2K), [seq8l.txt](receipts/plan-001/m2-air/seq8l.txt) (an equivalent grouped variant at 16K: 104.0 to 62.5 ms, identical logits, not kept). Through the server, one binary with the staged loop and then with `LUNATIC_ATTN_STAGE=0`, 128-token replies ([seq10.txt](receipts/plan-001/m2-air/seq10.txt)). The Mac was in its sustained state for this series: short replies before each long reply ran at 24 tok/s and the short replies after them at 16 to 18, in both builds.

| Position of the reply | Decode, plain loop | Decode, staged |
| ---: | ---: | ---: |
| 610 | 17.2 tok/s | 19.4 tok/s |
| 10,005 | 11.5 tok/s | 14.1 tok/s |

The gain is smaller here than in the two-graph test because the sustained state slows the weight reads and so shrinks the attention's share of the step.

Batch 8 against 4 in the same test: 65.5 ms at 16K against 60.6 ms for 4, so 4 stays ([seq8o.txt](receipts/plan-001/m2-air/seq8o.txt)). Through the server, one binary run four times (plain and staged, without and with the DFlash drafter), six frozen prompts answered greedy and seeded: the SHA-256 of all 48 replies is identical between the plain and the staged build ([seq11.txt](receipts/plan-001/m2-air/seq11.txt)). The change is opt-in (`LUNATIC_ATTN_STAGE=4`) until the MoE engine, other chips and longer contexts are covered.

---

## Issue: Replies are not reproducible from run to run when they think — Fixed (PR 468 merged)

**First spotted:** 2027-01-01
**Status:** Fixed. [PR 468](https://github.com/lunaroute/lunatic-local/pull/468) merged on 2027-01-01. Found while gating [PR 462](https://github.com/lunaroute/lunatic-local/pull/462); present before that change.

### Summary

A seeded reply (`temperature 0.6`, fixed `seed`) to the same prompt differs between runs of the same binary, with the same prompt, when the reply is long and the model is allowed to think. Greedy replies and short seeded replies without thinking were identical in every run. The variation does not come from the saved-conversation cache: each differing reply below was the only request of a fresh server. So the seeded sampling does not give the same reply twice, which is what a caller with a seed expects.

### Method

`attn_single.py` sends one request to a fresh server and prints the SHA-256 of `reasoning_content` and `content` with the token counts and the finish reason. Qwen3.5-4B Q4_K_M, `serve --ctx 8192 --no-draft`, the build of `d2547429` with `LUNATIC_ATTN_STAGE=0` (the plain attention). Prompts 2 and 4 of `attn_parity.py`, `reasoning_effort: "low"`, 512 tokens.

| Prompt | Replies seen over fresh servers | Times |
| --- | --- | ---: |
| 2 | `cfd5abb6` | 7 |
| 2 | `6a68ce76` | 5 |
| 3 | `963a8a79` | 8 |
| 3 | `3b53ec32` | 1 |
| 3 | `493ed3b9` | 1 |
| 4 | `b8e9af38` | 3 |
| 4 | `38dbe7bf` | 2 |
| 4 | `be5584ce` | 2 |
| 4 | `cb7d3a6d` | 2 |
| 4 | `25513ad5` | 1 |

Twelve servers per build, six with the plain attention and six with the staged attention of PR 462; both builds produce several of the same replies for prompts 2, 3 and 4 ([seq18.txt](receipts/plan-001/m2-air/seq18.txt), [seq19.txt](receipts/plan-001/m2-air/seq19.txt)). The replies vary from run to run within one build, so the reply hashes cannot tell the staged attention from the plain one. The gated change's own exactness evidence is the two-graph test, which compares full logits bit for bit; that test does not pass through the drafter or the sampler.

### What it is not

| Change | Rows | Result |
| --- | --- | --- |
| Prompt-lookup drafter off (`LUNATIC_NO_BURST=1`), prompt 4 seeded with thinking, six fresh servers ([seq20.txt](receipts/plan-001/m2-air/seq20.txt)) | 6 | three different replies (`59ddfb4b` once, `38dbe7bf` once, `b8e9af38` four times); with the drafter on, `59ddfb4b` three and `b8e9af38` three |
| Prompt 2 seeded with thinking, drafter on and off | 12 | one reply (`cfd5abb6`) every time |
| Seeded without thinking, 512 tokens, prompts 4 and 5, drafter on and off ([seq21.txt](receipts/plan-001/m2-air/seq21.txt)) | 16 | one reply per prompt every time (`3d5818bf`, `204574be`) |

So the variation does not disappear with the prompt-lookup drafter turned off by its variable, does not appear in a 512-token seeded reply without thinking, and is not tied to the plain or the staged attention. It appears in replies that think: seeded, and (in the first set, `seq13.txt`) one greedy thinking reply.

### Where the replies part, and what moves

Eight fresh servers, plain attention, prompt 4 seeded with thinking, every streamed delta saved ([traces/](receipts/plan-001/m2-air/traces/), [seq22.txt](receipts/plan-001/m2-air/seq22.txt)): six replies are identical and two differ. Every pair that differs parts at the same place, the 336th generated token, after the reasoning text `... 3 = 3$, add carry 2 = 5`: one reply continues with `.`, the other with a new line. The decode graph itself is steady: two graphs of the same build prefilled with the same tokens and stepped 600 times hold identical logits after every step, at a 300-token and at a 2,000-token prefill ([seq23.txt](receipts/plan-001/m2-air/seq23.txt)).

The generation loop has two ways to produce a token (`Qwen35MetalEngine::generate_stream`, path B, for a server without the neural drafter): a speculative step, when the prompt-lookup drafter proposes tokens and `SpecGovernor::allow_spec` admits them, which verifies the proposed tokens and samples from the half-precision logits rows of the verification; or a plain single-token step, which samples from the single-token logits. The governor pauses and resumes speculation from measured step times (`record_spec_step(step_ms)`, a 16-step decaying window of milliseconds per token), so which way a given token takes depends on how fast the machine ran the steps before it. The two ways round the logits differently and take different numbers of draws from the seeded generator, so at a token where two candidates are nearly tied the choice can differ between runs.

Test: with a presence penalty of `0.000001` in the request the loop never takes the speculative way (`has_pp` keeps the drafter out), and the same request gives the same reply on all of eight fresh servers ([seq24.txt](receipts/plan-001/m2-air/seq24.txt), hash `e0b00038` eight times). The penalty changes the logits slightly, so that reply is not the unpenalized text; the point is that without the speculative way the seeded reply is reproducible.

Also found: `LUNATIC_NO_BURST` is read by the Dory engine only, not by this generation loop, so setting it does not switch the prompt-lookup drafter off here; the rows above that were meant to have it off still took the speculative way.

### Fix

[Draft PR 468](https://github.com/lunaroute/lunatic-local/pull/468) (branch `fix/qwen35-seeded-determinism`): every request on this path admits every proposal of the prompt-lookup drafter, so the choice of way depends only on the tokens; `LUNATIC_SPEC_GOVERNOR=1` keeps the governor for A/B runs, and `LUNATIC_NO_BURST=1` now turns the drafter off on this path. Greedy replies that think had the same defect (the argmax of the half-precision rows against the argmax of the full logits), so the rule covers greedy requests too.

| Check on the branch build | Result |
| --- | --- |
| Regression test `qwen35_seeded_determinism`, Qwen3.5-4B, the server prompt, 512 tokens, two fresh engines, four runs each | before: run 1 differs from run 0 at token 384; after: 8 runs identical at temperature 0.6 and at 0 |
| Seeded reply with thinking (prompt 4), 8 fresh servers | one reply (three before) |
| Parity prompts, 6, greedy and seeded, with and without thinking, two runs | 24 replies identical |
| With `LUNATIC_NO_BURST=1`, the same reply, 2 fresh servers | identical, and the same text as a plain-step-only reply |
| Greedy decode, every proposal admitted against the governor, one build, two alternating pairs | chat 24.0 and 24.5 against 25.4 and 23.8 tok/s; a 5,085-token document followed by listing its statuses 74.1 and 74.0 against 52.0 and 61.0; the document with an unrelated request 18.8 and 18.6 against 17.0 and 17.3; texts identical |
| Seeded decode, old build against the branch, two pairs | chat 20.0 and 19.0 against 19.1 and 19.1 tok/s; the document 24.2 and 22.3 against 25.6 and 24.8 |

Rows: [seq25.txt](receipts/plan-001/m2-air/seq25.txt), [seq26.txt](receipts/plan-001/m2-air/seq26.txt), [seq27.txt](receipts/plan-001/m2-air/seq27.txt), [seq28.txt](receipts/plan-001/m2-air/seq28.txt).

A reply still depends on which proposals the drafter makes, because the two ways take the token from different precision; that is now the same in every run, but a reply with the drafter off, or a reply made before this change, can be a different text. The drafter is the prompt-lookup one only; the path with the neural drafter is not touched and was not examined for the same effect.

---

## Pausing between requests does not help the sustained rate — Resolved (negative)

**First spotted:** 2026-12-31
**Status:** Resolved. Measured once; no change made.

64-token greedy replies to the stock 4B server (`--no-draft`, drafter-less, context 8192) for 210 s each, back to back or with an idle gap after each reply ([duty.txt](receipts/plan-001/m2-air/duty.txt)):

| Gap after each reply | Replies | Tokens | Busy share | Tokens per second of wall time | While busy, first half | While busy, second half |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 s | 68 | 3,651 | 99 percent | 17.0 | 17.1 | 15.6 |
| 1 s | 50 | 2,670 | 76 percent | 12.6 | 16.6 | 11.3 |
| 2 s | 40 | 2,091 | 63 percent | 9.9 | 15.7 | 9.8 |

A gap lowers the rate of wall time by its share of idle time and also lowers the rate while busy, so idle time does not buy a faster clock for the next reply. Continuous decode is the best duty cycle. In the 3.5-minute continuous run the second half ran at 15.6 tok/s against 24 to 25 with the GPU cool: the sustained rate of the 4B on this machine is about two thirds of its burst rate.

---

## Issue: Does a GPU keep-warm remove the first-request-after-idle penalty — Resolved (negative on this chip)

**First spotted:** 2027-01-01
**Status:** Resolved. Measured once for the plan lead's causality test; no engine change.

The question from the plan lead: when a server has been idle, is the slower first token a GPU power state that a small keep-warm could prevent? The harness (`scripts/idlewake` on branch `plan/001-agree-01a2`, commit `66e7a660`) starts the stock server on Qwen3.5-0.8B Q4_K_M, waits an idle of 3 s or 30 s, and times the first token of a request of about 170 tokens. Between requests it runs one of seven arms: nothing, a tiny GPU keep-warm, a GPU keep-warm that streams 512 MB per tick, a CPU busy loop in its own process, or the GPU keep-warm stopped 20, 100 or 500 ms before the request. Arms alternate within each of ten pairs. Stock build of upstream `main` `596a56ed` (binary SHA-256 `2034e298a82e098a`), the GPU lock held.

| Arm | Idle 3 s: median (min to max) | Idle 30 s: median (min to max) | Penalty, 30 s minus 3 s |
| --- | ---: | ---: | ---: |
| Nothing | 252.7 ms (240.0 to 270.2) | 262.4 ms (236.7 to 276.6) | 9.6 ms |
| GPU keep-warm | 251.6 ms (238.7 to 276.8) | 259.4 ms (243.4 to 284.7) | 7.9 ms |
| GPU keep-warm, streaming 512 MB per tick | 303.8 ms (292.1 to 319.6) | 300.4 ms (287.7 to 309.4) | -3.4 ms |
| CPU busy loop | 224.2 ms (219.1 to 228.5) | 227.3 ms (220.0 to 230.3) | 3.0 ms |
| GPU keep-warm stopped 20 ms before | 250.6 ms (244.9 to 273.4) | 253.7 ms (236.3 to 267.0) | 3.1 ms |
| stopped 100 ms before | 248.8 ms (236.5 to 263.7) | 259.5 ms (249.0 to 276.8) | 10.8 ms |
| stopped 500 ms before | 260.0 ms (241.3 to 274.7) | 256.2 ms (243.5 to 289.9) | -3.8 ms |

On this chip the penalty after idle is small, under 4 percent of the first-token time, and the GPU keep-warm does not remove it: it stays within 1 percent of doing nothing at both idles. The GPU keep-warm that also streams memory makes the request 14 to 20 percent slower. The CPU busy loop is the fastest arm at both idles, 11 to 13 percent quicker than doing nothing, and it is as quick after 3 s as after 30 s, so what it shows is that the first token depends on the state of the CPU when the request arrives, not on how long the GPU was idle. By the rule set for the test (a GPU keep-warm must remove at least half of the penalty) this is not a GPU power state, and a keep-warm is not worth building for this chip.

Two limits of this run. Every one of the 140 requests reported `cached_tokens` 0, so the timed request was a full prefill of about 170 tokens, not the extension of a cached prefix that the harness was written for; the arms are still compared on the same request, but the times are not the cached-extension latency. Energy use was not measured; this Mac has no sudoers line for `powermetrics`.

Rows: [idlewake-m2-air.json](receipts/plan-001/m2-air/idlewake-m2-air.json) and [the log](receipts/plan-001/m2-air/idlewake-m2-air.txt). These rows are miss mode: a full prefill each time.

### Second run, chat shape, with an idle-0 control

The plan lead's harness v2 (commit `1b7a03b0`) sends the shape a conversation takes: a warm turn whose 8-token reply comes back from the server, then after the idle a request made of that turn and a new user message. The server restores the warm turn and prefills only the new rows, so the timed request is a cached-prefix extension. Same stock build, model, machine and GPU lock; 10 pairs; idles 0, 3 and 30 s; six arms. `cached_tokens` was 157 to 159 of 187 to 192 prompt tokens on all 180 requests.

| Arm | Idle 0 s: median (min to max) | Idle 3 s: median (min to max) | Idle 30 s: median (min to max) | Rise, 0 s to 30 s |
| --- | ---: | ---: | ---: | ---: |
| Nothing | 96.0 ms (95 to 99) | 134.3 ms (129 to 140) | 145.4 ms (113 to 156) | 49 ms |
| GPU keep-warm | 96.1 ms (95 to 101) | 136.5 ms (131 to 143) | 140.1 ms (114 to 155) | 44 ms |
| GPU keep-warm, streaming 512 MB per tick | 120.1 ms (113 to 126) | 161.9 ms (141 to 181) | 167.1 ms (157 to 183) | 47 ms |
| CPU busy loop | 96.3 ms (96 to 100) | 113.4 ms (108 to 118) | 115.1 ms (108 to 120) | 19 ms |
| CPU busy loop on every core but one | 107.2 ms (99 to 128) | 143.2 ms (130 to 160) | 146.9 ms (120 to 196) | 40 ms |
| GPU keep-warm stopped 100 ms before | 118.9 ms (113 to 130) | 135.9 ms (121 to 140) | 135.4 ms (125 to 157) | 17 ms |

With a cached prefix the penalty is larger than in miss mode and most of it arrives within 3 s: the first token is 96 ms at idle 0 and 134 ms after 3 s, and 30 s adds 11 ms more. The GPU keep-warm removes none of it at any idle. One busy CPU core holds the first token at 113 to 115 ms, 21 percent under doing nothing after 3 s or 30 s and 17 ms above idle 0; with every core but one busy the gain is gone. The first token after idle therefore depends on the state of the CPU that receives the request, and it settles within 3 s. Energy use was not measured.

Rows: [idlewake-v2lead-m2air.json](receipts/plan-001/m2-air/idlewake-v2lead-m2air.json) and [the log](receipts/plan-001/m2-air/idlewake-v2lead-m2air.txt).

### Why appending words to the last user message restores nothing

The first v2 harness timed a request made of the warm prompt with new words appended to the same user message, and every row showed `cached_tokens` 0, with one or two generated tokens and in streaming or not. Token ids show the cause (Qwen3.5-0.8B tokenizer): the warm prompt is 157 tokens, the same prompt with an added question is 163, and they agree on the first 152, which is the whole user text. The saved state exists at the end of the whole prompt (159 rows) and after the reply, never at the end of the user text, so no saved state lies at or before the point where the two prompts part, and nothing can be restored. An exact repeat of a prompt restores all of it (160 of 160), and the next turn of a conversation restores the earlier turns (157 of 174). This is where a key and value cache keeps its saved states, not a regression. A request that extends the last message by a few words is served as a full prefill.

### Two changes that did not remove the penalty

The plan lead built two one-switch experiments on the same harness, chat shape, arms `none` and `cpu`, idles 0, 3 and 30 s, 10 pairs each, run in the order unset, on, unset on one binary.

| Setting | Run | Nothing: idle 0 / 3 / 30 s | One busy CPU core: idle 0 / 3 / 30 s |
| --- | --- | ---: | ---: |
| Quality-of-service class of the server's main thread set to user-interactive (`LUNATIC_QOS=interactive`, build `4db9c93f`) | unset | 95.8 / 129.9 / 143.8 ms | 96.2 / 112.6 / 115.4 ms |
| | on | 96.1 / 133.0 / 139.9 ms | 95.8 / 110.5 / 112.3 ms |
| | unset again | 95.8 / 139.4 / 141.2 ms | 95.5 / 113.8 / 124.2 ms |
| GPU completion polled instead of waited for (`LUNATIC_SPIN_WAIT=1`, build `947a97f7`) | unset | 106.1 / 128.2 / 136.6 ms | 104.7 / 111.5 / 116.9 ms |
| | on | 96.3 / 135.0 / 144.0 ms | 96.5 / 110.7 / 113.5 ms |
| | unset again | 96.6 / 131.4 / 146.7 ms | 97.5 / 115.3 / 114.8 ms |

Neither setting moves the first token outside the spread of its own two unset runs. The penalty is not the quality-of-service class the server's threads inherit, and it is not the parked thread that waits for the GPU. The polling wait costs nothing measurable: on fresh 481 to 484-token prompts the first token was 410 to 441 ms either way on Qwen3.5-0.8B and 2.37 to 2.45 s on Qwen3.5-4B, and the 64-token decode was 100 to 112 tok/s against 103 to 111 on the 0.8B and 27 to 46 tok/s either way on the 4B.

Rows: [quality of service](receipts/plan-001/m2-air/idlewake-qos-summary.txt) and [polled wait](receipts/plan-001/m2-air/idlewake-spin-summary.txt), with the [cost rows](receipts/plan-001/m2-air/idlewake-spin-cost.txt).

### A duty-cycled busy core does not reproduce the full spin

The plan lead added two arms to the same harness, one core busy 10 percent or 1 percent of every 10 ms, run in chat mode with the stock build of main `596a56ed`. First-token median ms (min to max), idle 0 / 3 / 30 s:

| Arm | Idle 0 s | Idle 3 s | Idle 30 s |
| --- | ---: | ---: | ---: |
| Nothing | 96.3 (95-98) | 136.2 (116-145) | 137.1 (124-154) |
| One core busy | 96.1 (96-97) | 111.4 (106-120) | 117.3 (108-134) |
| One core busy 10 percent of each 10 ms | 96.8 (96-98) | 134.2 (125-152) | 133.7 (119-148) |
| One core busy 1 percent of each 10 ms | 96.5 (96-97) | 133.1 (122-141) | 137.2 (123-150) |

A light-touch core does not hold the first token down: at 3 s and 30 s idle both duty arms sit within 3 ms of doing nothing, while the full busy core is 25 and 20 ms faster. Holding the frequency up needs the core actually busy, so an engine-side low-duty tick is not affordable as a fix. Rows: [idlewake-duty-m2air.json](receipts/plan-001/m2-air/idlewake-duty-m2air.json) and [the log](receipts/plan-001/m2-air/idlewake-duty-m2air.txt).

### The staged decode attention defaults on Apple M2

With the M4 default merged (#473), PR [#480](https://github.com/lunaroute/lunatic-local/pull/480) defaults the same 4-row staged loop on Apple M2 (one commit on main `3f517fa3`). One process, Qwen3.5-4B-Q4_K_M, M2 Air, logits identical after every one of 16 greedy steps at 128, 512, 1024, 2048 and 16,384 positions; step ratio 1.02x, 1.02x, 1.03x, 1.11x, 1.69x. `LUNATIC_ATTN_STAGE=0` keeps the plain loop. Apple M1 and M5 stay on the plain loop.

---

## Step-back, 2027-01-01 18:50 PT

The Elon Musk algorithm, applied to this seat's work:

1. **Requirements less dumb.** Every idle-wake assignment today (GPU power state, thread quality of service, parked wait thread, duty-cycled busy core) was falsified cleanly, one switch at a time, on the same harness and the same stock binary. The lead closed the workstream after the duty-cycle null. The one-token save was dropped by lead ruling. The M2 default for the staged decode attention (PR [#480](https://github.com/lunaroute/lunatic-local/pull/480)) is the one shippable exact default this chip can carry.
2. **Delete.** The GPU keep-warm idea is deleted (three null rows), the duty-cycled tick is deleted, the one-token pull request is deleted. Nothing else on this chip is a candidate.
3. **Simplify.** PR 480 is one condition and a unit test.
4. **Accelerate.** CI is pending; there is nothing on this chip to accelerate. The long-context coding tier is merged (#453, #462, #468, #473).
5. **Automate last.** Not applicable.

**Local or global maximum?** The decision tier at 32K to 100K context is the commercial priority, but this chip (Apple8, no Neural Accelerators) cannot run the accelerator attention path; that work lives on the M1, M4 Max, M5 Ultra and M6 lanes. The lead ruled no kernel work on this chip for decision: the state pass is about 86 percent of a request, not bound by attention reads, and the remaining levers are the shared layout and the state cache, both owned by other lanes. This seat's global maximum is therefore: keep the M2 Air rows honest, ship the exact defaults, and validate the decision tier here when the workspace and host-memory branch is published as a pull request.

**PR 481 at 32K context on this chip.** One 32K-state decision request (30,880 input tokens) with the split-source state cache: the first call took 903 s (hot GPU, fanless, this Mac throttles under sustained load), the identical repeat took 2.99 s, and Q8 over the same state took 18.56 s. Footprint after: 4,400 MB, peak 5,858 MB. The cache turns a 15-minute decision call into a 3-second one on the weakest supported Mac. Rows: [dec8b-32k-481.jsonl](receipts/plan-001/m2-air/dec8b-32k-481.jsonl).

**Am I ratholing?** No. The idle-wake workstream was assigned and is closed. The remaining open items are PR 480 review and the decision branch.

## Measurement rules for this machine

1. Before an absolute number, leave the GPU and the CPU idle for at least 8 minutes and check for `ScreensharingAgent`, Botnet jobs (`engine-scratch` under `~/Library/Application Support/Botnet/Supervisor`) and builds. `borg locks` shows Botnet's GPU lock; `heavy.sh --quiet` does not.
2. Keep one comparison inside a few minutes and alternate the two builds; the decay starts about three minutes into continuous load.
3. For a sustained rate, measure the last third of a run that is at least five minutes long.
4. `memstream 1 256 8192` or `0.5 256 8192` measures the streaming read here; `4 256 4096` does not.
5. Start servers with `env -u LUNATIC_SIDECAR -u LUNATIC_NO_BURST`; exported variables reach every later background job of the same shell and change the layout and the drafting without a word in the log.
6. Take the GPU lock for a whole batch (`lockf -t 7200 /tmp/qween-gpu.lock bash <script>`), not per command: Botnet jobs arrive in sequences and a batch that re-queues per command waits behind every one of them.
7. Check a claim of a stale binary before recording it. On 2026-12-31 the grouped decode attention variant produced the same wrong logits before and after a fix, and that was written down as a stale build; a later test (append a comment to `attn.metal`, `cargo build --release -p kernels`: `Compiling kernels`) showed that cargo does rebuild on an in-place shader edit, so the mismatch was the kernel's. The build script lists every shader it embeds with `rerun-if-changed`; nothing needs fixing there.
8. Pipe test output through `grep --line-buffered` and `awk '{print; fflush()}'`, never a final `cut`: a `cut` at the end of a pipeline holds the text until the process exits, and a 2-minute prefill then looks like a hang.
