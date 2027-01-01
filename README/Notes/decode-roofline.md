# Apple Silicon decode roofline

First measured 2026-12-31 on stock `ba17164` (engine identical to LunaRoute `ae4568f`) for [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) Phase 4. All numbers below are from one M5 Ultra (64 GPU cores, 96 GiB, macOS 27.3.1) at short context (position 71). They do not describe another chip. Measure the other chips with the commands at the end.

Quick filter: `grep -n "— Active" README/Notes/decode-roofline.md`

---

## Issue: More than half of a decode token is not weight reading — Active

**First spotted:** 2026-12-31
**Status:** Active. One kernel fix is verified bit-identical and small. The two large costs have no fix yet.

### Summary

Plain single-stream decode of dense Qwen3.5 on Metal runs at 1.8 to 2.4 times the weight-read floor for the 4B model and 3.8 to 5.5 times for the 0.8B model on an M5 Ultra. Reading weights is 51 to 53 percent of the 4B token and 31 to 32 percent of the 0.8B token. The rest is time when most GPU cores idle between dependent dispatches.

### Symptom

```text
Qwen3.5-4B Q4_K_M   recorded 5.80 ms/token (172 tok/s)   weights 2.73 GB, streaming read 1.03-1.12 TB/s, floor about 2.6 ms
Qwen3.5-0.8B Q4_K_M recorded 2.72 ms/token (368 tok/s)   weights 0.53 GB, floor about 0.5 ms
```

### Method

`perf_graph --breakdown` (branch `perf/decode-roofline-01a2`, commit `f7a208f528`) runs the same decode graph as interleaved arms and reports medians:

| Arm | What runs | 4B ms | 0.8B ms |
| --- | --- | ---: | ---: |
| `recorded` | the stock pre-recorded token | 5.80 | 2.72 |
| `matvecs` | matvec dispatches only, no barrier between consecutive matvecs (overlapped, not a valid execution) | 2.97 | 0.85 |
| `matvecs_bar` | the same matvecs with the barrier kept between dependent ones (valid ordering, no small ops) | 4.73 | 1.73 |
| `items` | every dispatch through the item list, the barriers the graph uses | 5.68 | 2.65 |
| `full_bar` | every dispatch with every barrier | 6.35 | 2.93 |

The token therefore splits into three parts:

| Part | 4B | 0.8B |
| --- | ---: | ---: |
| Matvec work, fully overlapped: 2.73 GB in 2.97 ms is 0.92 TB/s | 2.97 ms, 51 percent | 0.85 ms, 31 percent |
| Drain bubbles at the barrier before a dependent matvec: `matvecs_bar` minus `matvecs` | 1.76 ms, 30 percent | 0.88 ms, 32 percent |
| Small kernels between matvecs: `items` minus `matvecs_bar` | 0.95 ms, 16 percent | 0.92 ms, 34 percent |

A second run of the same arms two minutes later gave 5.74, 3.05, 4.89 and 6.78 ms for the 4B model. Treat each part as a share, not as a constant. A third run with the stock build of [PR 420](https://github.com/lunaroute/lunatic-local/pull/420)'s branch, GPU lock held, three repetitions, gave a 4B token of 5.87 ms (5.83 to 6.12) made of 3.11 matvecs, 1.62 drain time and 1.14 small kernels, and a 0.8B token of 2.36 ms (2.28 to 2.48) made of 0.74, 0.81 and 0.80.

A 4B token has 436 dispatches, 249 of them matvecs. A 0.8B token has 328. Each barrier between dependent matvecs costs about 10 us for the 4B shapes and 5 us for the 0.8B shapes.

### Scoreboard by chip

Isolated Botnet runs of the stock engine on the same two models, three repetitions each, medians. The M5 Ultra rows are two local runs on a shared Mac, the second with the GPU lock held, and are the least reliable. The floor is the weight bytes divided by the best uint4 streaming read measured on the same chip in the same job (`memstream`, 4 GiB); on the M5 Ultra that read ranged from 0.86 to 1.12 TB/s across the session, so its floor is a range.

| Chip | Streaming read | Model | Token ms | Matvecs ms (share, GB/s) | Bubbles ms | Small ms | Floor ms | Token over floor |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 (8 cores) | 60 GB/s | 0.8B | 12.13 | 10.18 (84 percent, 52) | 0.89 | 1.07 | 8.8 | 1.38 |
| | | 4B | 54.5 | 50.6 (93 percent, 54) | 1.5 | 2.4 | 45.4 | 1.20 |
| M2 Ultra | 758 GB/s | 0.8B | 3.60 | 1.39 (39 percent, 383) | 1.20 | 1.01 | 0.70 | 5.1 |
| | | 4B | 10.29 | 6.26 (61 percent, 438) | 2.44 | 1.59 | 3.62 | 2.85 |
| M4 Max | 387 GB/s | 0.8B | 2.96 | 1.69 (57 percent, 315) | 0.64 | 0.63 | 1.38 | 2.15 |
| | | 4B | 10.57 | 8.09 (76 percent, 339) | 1.43 | 1.06 | 7.09 | 1.49 |
| M5 Ultra, first local run | about 1,070 GB/s | 0.8B | 2.72 | 0.85 (31 percent, 620) | 0.88 | 0.92 | 0.49 | 5.5 |
| | | 4B | 5.80 | 2.97 (51 percent, 920) | 1.76 | 0.95 | 2.55 | 2.3 |
| M5 Ultra, second local run, GPU lock held | 0.86 TB/s in that run | 0.8B | 2.36 | 0.74 (32 percent, 716) | 0.81 | 0.80 | 0.47 to 0.62 | 3.8 to 5.0 |
| | | 4B | 5.87 | 3.11 (53 percent, 881) | 1.62 | 1.14 | 2.45 to 3.19 | 1.8 to 2.4 |

Three readings:

- **Small chips are near the roof.** On the M1 the matvec kernels stream at 87 to 90 percent of the measured read bandwidth and everything that is not a matvec is 16 percent of the 0.8B token and 7 percent of the 4B token. A faster decode there needs fewer weight bytes, not fewer dispatches.
- **Ultra and Max chips leave most of the token outside the matvecs.** Bubbles and small kernels are 43 to 68 percent of a 0.8B token and 24 to 47 percent of a 4B token on the M2 Ultra, the M4 Max and the M5 Ultra.
- **The M2 Ultra also streams slowly inside the matvecs**: 383 to 438 GB/s against 758 GB/s measured at the same time, 51 to 58 percent. The M4 Max reaches 81 to 88 percent and the M5 Ultra 82 to 86 percent on the 4B shapes.

The ordering cost agrees with the Qween measurement for its own decoder: about 5.1 us per dependent dispatch on an M2 Ultra and 2.5 to 4.3 us on a base M2 (Qween `README/guides/apple-silicon/dependent-dispatch-chain-cost-large-apple-gpus.md`). That engine reaches its floor when the same dispatches run unordered, so ordering is its limiter. Lunatic's M2 Ultra matvecs do not, so the K-quant matvec kernel has a second problem there.

### Threadgroup geometry of the K-quant matvec

`LUNATIC_MV_TWO_ROWS=0` gives each simdgroup one output row instead of two. Isolated Botnet runs, three repetitions per configuration, greedy output identical to stock for every configuration on every chip:

| Chip | Model | Two rows (stock), ms | One row per simdgroup, ms | Change |
| --- | --- | ---: | ---: | ---: |
| M2 Ultra, two jobs | 4B | 10.35 and 10.31 | 9.43 and 9.39 | -9.0 and -8.9 percent |
| | 0.8B | 3.73 and 3.71 | 3.46 and 3.45 | -7.1 and -7.2 percent |
| M1, one job | 4B | 54.8 | 53.5 | -2.5 percent |
| | 0.8B | 12.11 | 12.06 | -0.4 percent |
| M4 Max, two jobs | 4B | 10.30 and 10.24 | 10.25 and 10.22 | -0.5 and -0.2 percent |
| | 0.8B | 2.83 and 2.80 | 2.76 and 2.85 | -2.2 and +2.0 percent |
| M5 Ultra, local pairs under the GPU lock | 4B | 5.65 | 5.48 | -2.9 percent, faster in 5 of 6 pairs |
| | 0.8B | 2.41 | 2.28 | -5.2 percent, faster in 5 of 6 pairs |

The stock tile itself moves 1 to 2 percent between jobs on the M4 Max, so that chip neither gains nor loses measurably. Changing only the threadgroup size (64 to 1024 threads) moved nothing outside 1 percent on these three chips. The M6, M1 Air and M2 Air sweeps are still queued.

#### Where one row loses

One row per simdgroup is not better for every tensor. Two further measurements on the M5 Ultra, both with the GPU lock held:

- **Qwen3.5-9B Q4_K_M decodes slower.** In five local pairs the token went from a median of 10.79 ms with two rows to 11.75 ms with one row (faster in 0 of 5 pairs, +8.9 percent); a second paired run of the arms gave 8.35 against 8.64 ms (+3.5 percent). Greedy output is identical. Drained one by one, the 9B matvec shapes take the same time in both tiles (16.03 against 16.08 ms per token), so the loss is outside the individual matvecs; the plausible cause is how twice as many, half as long threadgroups follow one another, which was not measured.
- **Per tensor in the 4B** (`perf_graph --matvec-bench`, two rows then one row, microseconds per dispatch): `ffn_gate` and `ffn_up` (Q4_K, 9,216 rows, 2,560 wide) 28.4 and 27.0 against 28.2 and 25.9; `ssm_out` (Q5_K, 2,560 rows, 4,096 wide) 23.9 against 21.0; `attn_gate` (Q4_K, 4,096 rows, 2,560 wide) 23.4 against 32.8; `attn_qkv` (Q5_K, 8,192 rows, 2,560 wide) 29.8 against 50.7. In the 0.8B every shape got faster, by 6 to 46 percent.

The 9B has no K-quant matrix narrower than 4,096. Two rules were measured in paired isolated jobs, five pairs per model and chip, greedy output identical in every pair.

| Chip | Model | Stock in the first job | One row below a width of 4,096 | Stock in the second job | One row for a hidden size up to 2560 |
| --- | --- | ---: | ---: | ---: | ---: |
| M2 Ultra | 4B | 10.21 ms | 9.74 ms, -4.6 percent, 5 of 5 | 10.16 ms | 9.31 ms, -8.4 percent, 3 of 5 |
| | 0.8B | 3.64 ms | 3.43 ms, -5.8 percent, 5 of 5 | 3.52 ms | 3.33 ms, -5.4 percent, 4 of 5 |
| | 9B | 15.87 to 16.21 ms | 15.87 to 16.34 ms | 15.90 to 16.01 ms | 15.88 to 15.96 ms |
| M4 Max | 4B | 10.24 ms | 10.36 ms, +1.2 percent, 0 of 5 | 10.38 ms | 10.40 ms, +0.2 percent, 1 of 5 |
| | 0.8B | 3.07 ms | 2.99 ms, -2.6 percent, 4 of 5 | 3.06 ms | 2.97 ms, -2.9 percent, 3 of 5 |
| | 9B | 17.26 to 17.40 ms | 17.25 to 17.40 ms | 17.44 to 17.59 ms | 17.52 to 17.62 ms |
| M1 | 4B | 54.73 ms | 54.30 ms, -0.8 percent, 5 of 5 | 54.65 ms | 53.50 ms, -2.1 percent, 5 of 5 |
| | 0.8B | 12.12 ms | 11.89 ms, -1.9 percent, 5 of 5 | 12.35 ms | 11.90 ms, -3.6 percent, 5 of 5 |
| | 9B | 97.78 to 99.21 ms | 97.68 to 103.26 ms | not run | not run |

The rule by width keeps only part of the gain and was slower on the 4B on the M4 Max, so [PR 421](https://github.com/lunaroute/lunatic-local/pull/421) uses the rule by hidden size: one row when the hidden size is at most 2560, two rows above. It leaves the 9B on the stock tile, and the 9B rows above differ by less than 0.5 percent either way. The first job compared against a build with the stock tile and the unrolled residual-norm path, which changes the token by nothing measurable; the second against pure stock. The two candidate columns were not run against each other. No model with a hidden size between 2560 and 4096 has been measured.

**The M2 Air loses.** The lane working on that Mac measured stock against one row on an M2 Air (10 GPU cores, Apple family 8): 4B 63 to 70 ms per token with two rows, and 1 to 11 percent slower with one row in three paired runs; 0.8B from no change to 13 percent slower.

**What the pull request does.** [PR 421](https://github.com/lunaroute/lunatic-local/pull/421) takes one row per simdgroup only where it was paired-measured and won: on an M1, an M2 Ultra and an M5 Ultra, matched by device name, and only for a hidden size of at most 2560. The M5 Ultra is enabled on local pairs with the GPU lock held (4B 5.65 to 5.48 ms, 0.8B 2.41 to 2.28 ms, faster in 5 of 6 pairs each), because its fleet lane has not run. Every other GPU keeps two rows: the M2 Air and the M4 Max because they measured, and M6, M1 Air, M1 Pro, M1 Max, M1 Ultra, M3 Ultra, M2 Max, M2 Pro and the other M3 and M4 parts because they are not measured.

The M2 Air lane also measured its matvecs at about 42 GB/s against a streaming read of 71 to 81 GB/s, 52 to 59 percent. The M2 Ultra's matvecs run at 51 to 58 percent of their streaming read. Both are Apple family 8; the M1 reaches 87 to 90 percent and the M4 Max 81 to 88. The cause is not isolated; the Qween guide on the M2 Ultra (`README/guides/apple-silicon/metal-quantized-gemv-bandwidth.md`) attributes it to that generation's static register allocation and low memory-level parallelism per core. On an M2 Air, where 92 percent of a 4B token is matvec time, closing that gap is worth up to 40 percent; the M2 Air lane is testing a load-ahead variant of the matvec there.

### Matvec duration by shape

`perf_graph --matvec-bench` repeats one matvec of the decode graph with the buffer barrier between repeats, so each repeat drains as it does in the graph. Stock 0.9.0 with two rows per simdgroup, isolated runs, Qwen3.5-4B:

| Tensor | Size | Threadgroups | M2 Ultra (758 GB/s read) | M4 Max (387 GB/s read) |
| --- | ---: | ---: | ---: | ---: |
| `ffn_gate`, `ffn_up` (32 each) | 12.7 MiB | 576 | 51 to 54 us, 247 to 258 GB/s | 95 to 96 us, 138 to 139 GB/s |
| `attn_qkv` (24) | 13.8 MiB | 512 | 67 us, 214 GB/s | 97 us, 149 GB/s |
| `attn_gate` (24) | 5.6 MiB | 256 | 42 us, 139 GB/s | 85 us, 69 GB/s |
| `ffn_down` (16 + 16) | 12.7 and 18.5 MiB | 160 and 320 | 64 and 53 us | 56 and 53 us |
| `ssm_alpha`, `ssm_beta` (24 each) | 0.08 MiB | 32 | 18 to 20 us each | 13 us each |
| `token_embd` (the head, 1) | 497 MiB | 31,040 | 746 us, 699 GB/s | 1,376 us, 379 GB/s |

The head streams at 92 percent of the measured read on the M2 Ultra and 98 percent on the M4 Max. Every medium matrix takes a nearly fixed 40 to 100 us whatever its size between 5.6 and 18.5 MiB: at the head's rate the 12.7 MiB matvecs would take 17 us on the M2 Ultra and 34 us on the M4 Max. A 4B token has 144 such medium dispatches, so this floor is the largest remaining cost on those chips. The two 80 KiB projections in each linear layer cost 0.9 ms per token on the M2 Ultra and 0.6 ms on the M4 Max when drained one by one; in the graph they share a submission with the larger input projection.

Removing four block pairs of loads in flight per lane in `gemv_kq` (loads issued four pairs ahead of their math, same arithmetic order) made the 4B token 22 percent slower on the M5 Ultra (median 5.52 against 6.77 ms in five pairs); two pairs ahead changed nothing. `#pragma unroll 4` on the same loop made an M4 Max 2.9 percent slower on the 4B (slower in 5 of 5 pairs) and 5.0 percent slower on the 0.8B (slower in 4 of 5). More loads in flight per lane is not the fix. The cause was not measured; the plausible one is register pressure, since both changes add live registers and the threadgroup size sweep moved nothing. A larger activation tile (one tile of up to 40 blocks for the longest matrices, one staging and one barrier per matvec instead of three) was also slower: on an M2 Ultra the 4B token went from 9.29 to 9.78 ms (+5.3 percent, slower in 4 of 5 pairs), with greedy output unchanged. Under these knobs the kernel sits at a local optimum; the floor needs a different kernel structure, and the obvious one (more lanes per row with a cross-warp reduction) changes the summation order.

### Prefill throughput

`perf_graph --pp N` on stock 0.9.0, isolated runs, the average of three trials per repetition; the repetitions agreed within 0.2 percent except where a range is given:

| Chip | Model | 512 tokens | 4,096 tokens | 16,384 tokens |
| --- | --- | ---: | ---: | ---: |
| M2 Ultra | 0.8B | 4,880 tok/s | 3,780 tok/s | 2,110 tok/s |
| | 4B | 1,140 tok/s | 1,004 tok/s | 704 tok/s |
| M4 Max | 0.8B | 6,910 to 7,050 tok/s | 5,830 to 5,920 tok/s | 3,530 to 3,700 tok/s |
| | 4B | 1,270 to 1,320 tok/s | 1,160 to 1,200 tok/s | 891 tok/s |
| M1 | 0.8B | 946 tok/s | 710 tok/s | 377 tok/s |
| | 4B | 163 tok/s | 141 tok/s | 96 tok/s (one repetition; the job hit its time limit) |
| M5 Ultra, local, GPU lock held | 4B | 5,140 to 5,190 tok/s | 3,020 to 3,090 tok/s | not run |

A 16K-token prompt into the 4B model takes 170 s on an M1, 23 s on an M2 Ultra and 18 s on an M4 Max before the first token.

**The matrix multiplies are far from what the M5 Ultra can do.** Each prefill token of the 4B model is about 6.4 GFLOP of matrix multiplies, so the stock 5,150 tok/s is about 33 TFLOPS end to end. Apple's MLX on the same GPU and OS, FP16 matrix multiplies over the same 289 weight shapes at 512 tokens, reaches 95.4 TFLOPS, which would be 10,850 tokens per second for the multiplies alone (97.4 TFLOPS and 11,090 at 4,096 tokens); the script is `mlx_roof.py` in the receipts below. The repository's own bench (`cargo test --release --locked -p kernels --test qwen4_mm_nax bench_qwen4_mm_nax_shapes -- --ignored --nocapture`) reports 17.4 to 18.9 TFLOPS for its dense 64 by 64 tiles at 512 tokens on this GPU, and `LUNATIC_ENABLE_NAX=0` changes neither that bench nor the whole prefill by more than 0.7 percent. So the matrix-multiply kernel of the dense prefill runs at about one fifth of the rate MLX reaches on this chip, and that is the largest gap found on an M5 Ultra. The kernel dequantizes each weight tile into threadgroup memory as 16-bit on every call (`qwen4_mm.metal`, the `USE_DIRECT_MPP` path for quantized formats), so a prefill pass dequantizes most weights several times; the split of the prefill between these multiplies, the gated-deltanet chunk scan, attention and the small kernels was not measured. A kernel that dequantizes each tensor once into a 16-bit scratch and multiplies from there would change the order of the additions, so it is not a bit-identical change.

### Root cause

- **Barrier bubbles.** Metal must finish every threadgroup of one kernel before it starts the next. The last threadgroups of a matvec finish well after the rest, and nothing else runs meanwhile. With no barrier the next matvec's first threadgroups use those idle cores. The bubble is the tail of the first kernel plus the launch of the second. Halving the rows per threadgroup (`LUNATIC_MV_TWO_ROWS=0`, one row per simdgroup) cut the 4B bubbles from 1.84 to 1.31 ms but made the overlapped matvecs 4 percent slower (3.05 to 3.18 ms): the whole token improved 3.4 percent (5.74 to 5.55 ms).
- **Small kernels.** A single-threadgroup kernel costs at least 2.7 us per dispatch in a dependent chain on this GPU (`chain_bench`, op `SILU` over one element). Norm kernels cost much more when a thread loops with a load and a store per element: the GPU orders each store before the next load, so every element waits one memory latency. `ADD_RMS_NORM_QUANT` over 2560 floats with 256 threads (10 elements per thread) took 13.4 us per dispatch in `chain_bench`.
- **Not the cause.** The recorded command and the item-list path cost the same (5.80 against 5.68 ms).

### Fix

**Files:**

- `crates/vk/metal_shaders/elementwise.metal`: `add_rms_norm_quant_fixed<NT>` is the `ADD_RMS_NORM_QUANT` path for `n` from 1024 to 6144 in steps that make `n / 256` an integer from 4 to 24. It issues each pass's loads before the first store and unrolls. Thread `t` still sums `i = t + 256 j` in `j` order, `simd_sum` sees the same lanes and the eight partial sums take the same tree, so outputs are bit-identical to the generic loop.

```text
chain_bench --op 23 --n 2560:   generic loop 13.42 us per dispatch, fixed path 4.00 us
```

**This path does not change the token measurably.** Five alternating pairs on the M5 Ultra gave a median of 5.66 ms on stock and 5.61 ms with the path for the 4B model, and no change for the 0.8B. On the fleet this path has only been compared with pure stock across different jobs, never paired: builds with it decoded the 4B at 10.20 against 10.16 ms without it on the M2 Ultra, 10.24 against 10.38 on the M4 Max and 54.73 against 54.65 on an M1, and the 0.8B at 3.64 against 3.52, 3.07 against 3.06 and 12.12 against 12.35 ms, so no consistent difference. (A paired run that first looked like the proof compared two builds that both contain the path.) The kernel's time is overlapped with the matvec before it; what stays is the launch and the barrier. The path is kept on the fork branch as a record and is not proposed upstream.

The tile change is the result this note proposes. One row per simdgroup in the K-quant matvec is [PR 421](https://github.com/lunaroute/lunatic-local/pull/421) against LunaRoute `3e84acb`, with the rule by hidden size below; the two `perf_graph` modes are [PR 420](https://github.com/lunaroute/lunatic-local/pull/420). Branch `perf/decode-roofline-01a2` on the fork carries both, the norm path above, the experiment switches and the receipts.

### Memory footprint of a resident server

`footprint` after one 128-token reply, stock 0.9.0 on the M5 Ultra, weights laid out in memory (`--sidecar auto`), no drafter:

| Model | Context | `info` total | Measured footprint |
| --- | ---: | ---: | ---: |
| 0.8B | 2,048 | 1.01 GiB | 1.37 GiB |
| | 8,192 | 1.08 GiB | 1.44 GiB |
| | 32,768 | 1.36 GiB | 1.73 GiB |
| 4B | 2,048 | 3.13 GiB | 3.70 GiB |
| | 8,192 | 3.32 GiB | 3.89 GiB |
| | 32,768 | 4.07 GiB | 4.66 GiB |

Measured minus the `info` total is 0.36 to 0.37 GiB for the 0.8B and 0.57 to 0.59 GiB for the 4B at every context size, so the estimate tracks the real allocation. `info` reports a fixed 0.48 GiB for both models; a Lunatic process that has only opened the Metal device and made a few pipelines already owns 0.30 GiB, against 4 MB for a bare Metal program with one queue and one buffer. That part is Metal runtime memory, not model data. The `footprint` class table counts wired memory twice (as dirty and as wired), so this note does not split the remainder by class.

### Verification

```bash
cargo build --release --locked --features metal --bin perf_graph --bin chain_bench
./target/release/chain_bench --op 23 --n 2560 --dispatches 1000
./target/release/perf_graph --model Qwen3.5-4B-Q4_K_M.gguf --breakdown tmp/breakdown.json
```

`--breakdown` needs a quiet GPU: on a shared Mac run it under `heavy.sh --quiet`.

### Next steps

1. Measure the same arms on each chip in the fleet. The pinned Botnet jobs `roofline-r1-{m1,m1-air,m2,m2-ultra,m4,m5,m6}` run the stock tool on the 0.8B and 4B models.
2. Remove barrier bubbles without changing arithmetic. Two routes were tested on the M5 Ultra and neither is the answer:
   - A consumer kernel that spins on the previous kernel's completion flag deadlocks the GPU when the consumer's threadgroups take the slots the producer still needs (`spinchain` in [the receipts](receipts/plan-001/decode-roofline/README.md), killed twice). Metal guarantees no progress across threadgroups.
   - A grid barrier inside a persistent kernel costs 2.2 to 2.4 us on this chip for 8 to 64 resident threadgroups (`gridbar` in the same receipts), about what a dispatch boundary costs, and it still waits for the slowest threadgroup. It removes launches, not tails.
   What remains is to shorten the tail of each matvec (threadgroup size and rows per threadgroup per chip, the `geom-r1` Botnet sweep with `LUNATIC_MV_WG` and `LUNATIC_MV_TWO_ROWS`; one row per simdgroup took the 0.8B token from 2.37 to 2.17 ms in five of five pairs on the M5 Ultra) and to remove dependent dispatches (item 3).
3. Remove small dispatches. Options in order of expected gain per site: fuse the three gated-deltanet kernels between the input and output projections of each linear layer (`CONV_AB`, `RMS_NORM`, `GATED_NORM_QUANT`: 24 layers), then the per-norm small kernels.
4. Keep bit-identical arithmetic: each removed or fused kernel must leave greedy outputs and seeded draws unchanged against the stock build.

### Executable memory

- `perf_graph --breakdown` per-op ablations overstate a class's cost: skipping an op also removes the barrier between its two neighbouring matvecs.
- Per-op cost arms are only comparable within one interleaved run. Another GPU process on the same Mac changed the 4B token between 5.5 and 33 ms during this session.
- A dev-run finds its inputs in `$DEV_RUN_INPUTS`, not in the repo root; a command that names an input bare fails with exit 127 before any measurement.
- The stash list is shared by every worktree of this repository, so `git stash` in one worktree can pop another lane's entry. Build a variant from an explicit revision instead.