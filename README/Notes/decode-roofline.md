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

**The M2 Air with a cool GPU is near its roof.** The M2 Air lane's final rows (GPU cool for eight minutes, PR 420's tool): the 4B token is 39.68 ms, of which the matvecs are 35.84 ms at 76.2 GB/s against an 84 GB/s streaming read, 91 percent; drain at barriers 1.68 ms; small kernels 2.02 ms. The 0.8B token is 9.08 ms with 21 percent outside the matvecs. The same Mac throttles: after about 2 min 45 s of continuous decode the 4B token rises from 39 to 46 to 55 ms while a streaming read in the same minute still shows 88 GB/s, and 30 s idle restores 39.2 ms. An earlier reading from that Mac put the matvecs at 52 to 59 percent of the streaming read; it was taken on a warm GPU, so it does not describe the chip's sustained limit. Every absolute number from a fanless Mac needs its GPU state. The M2 Air lane also found that one row, a load-ahead, 8- or 4-block tiles, direct activation reads and Metal 3 are all no faster there, and that an external MTP drafter (`mtp-Qwen3.5-4B-Q8_0.gguf`) is not discovered on macOS although the Vulkan and CUDA engines take it; on a chip where 90 percent of the token is weight reading, a second token per pass is the largest remaining lever. Its notes are `README/Notes/m2-air-decode-notes.md` on branch `notes/m2-air-decode-roofline` of the fork.

The M2 Ultra's matvecs run at 51 to 58 percent of the streaming read in isolated Botnet jobs of about a minute each. Those jobs ran one after the other on the same host, so their GPU state is unknown; treat the M2 Ultra numbers as taken on a GPU that was not verified cool.

**The M2 Ultra's matvec gap is instruction work, and PR 443 closes part of it.** The M2 Ultra lane ablated the stock two-row K-quant matvec on a 9,216-row matrix kept in the system cache: removing the nibble-to-float conversion saves 25 percent, removing the 6-bit scale and minimum extraction 23 percent, removing the multiplies and accumulation 31 percent, and what remains, loads and staging, only 28 percent (1.29 TB/s from the cache). So on that chip the kernel is bound by per-core instruction work, not memory: 6.7 GB/s per core against the 12.6 it needs. [PR 443](https://github.com/lunaroute/lunatic-local/pull/443) converts nibble pairs in 16-bit lanes (the dot products are exact integers, so the regrouping keeps the sums bit for bit) and unpacks scales and minimums to bytes once per tile: Qwen3.5-9B 5.935 to 4.945 ms per token (16.7 percent, faster in 7 of 8 pairs), 4B 9.21 to 9.12 ms, prefill and greedy text identical. A runtime branch inside the Q4_K block costs the two-row kernel its whole gain (34.2 to 41.1 µs), so the fast path is chosen at compile time; the unrolled norm path is within noise there too.

**What a drafter buys on a memory-bound chip: 27 percent on the M1.** An isolated Botnet run on the M1 (8 GPU cores, 16 GiB) with stock 0.9.0 and the Qwen3.5-4B DFlash drafter (`qwen35-4b-dflash-Q4_K_M.gguf`, 0.35 GiB; `dflash_host.sh` in the receipts), three repetitions agreeing within 0.2 percent: plain decode 54.56 ms per token (18.33 tok/s), of which the matvecs are 51.0 ms and the small kernels 3.6 ms; with the drafter 23.31 tok/s, 2.67 tokens per step over 96 steps, each step 23.2 ms of drafting and 90.4 ms of verifying 16 tokens. Verifying 16 rows costs 1.66 times one row, so the weight read is shared well; the gain is capped by acceptance, 2.67 tokens per step, and by the drafter's own 23 ms. A step that returned 4 tokens would run at 35 tok/s. On the latency-bound M5 Ultra the same drafter gives 2.81 tokens per step and 194.8 tok/s against about 170 plain, 15 percent. On the M2 Air lane's host (an M2 with 8 GPU cores, isolated Botnet run, three repetitions) plain decode is 21.9 to 23.3 tok/s and the drafter gives 28.9 to 30.5 tok/s, 30 percent, with the same 2.67 tokens per step (17.5 ms of drafting, 70 to 73 ms of verifying). The same job is still queued on the M1 Air and M6 lanes.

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

**Where a 512-token prefill chunk goes on the M5 Ultra.** The fork's `perf_graph` can drop one class of dispatch from a prefill chunk (`LUNATIC_PF_ABLATE=gemm|gdn|other|op:N`) and list them (`LUNATIC_PF_LIST=<file>`); prefill runs in chunks of 512 tokens whose dispatch lists are identical (437 dispatches for the 4B model), so the ablation at 512 tokens describes every chunk. Two repetitions each, GPU lock held, agreement within 3 percent:

| Dropped | tok/s | ms per chunk left | Cost of what was dropped |
| --- | ---: | ---: | ---: |
| nothing | 4,707 to 5,203 | 101 | |
| the matrix multiplies (216 dispatches) | 15,247 to 15,310 | 33.5 | 67 ms, 66 percent |
| the gated-deltanet chunk scan (24) | 5,947 to 5,993 | 86 | 15 ms, 15 percent |
| the full-attention prefill of the 8 attention layers | 5,686 to 5,763 | 89 | 12 ms, 12 percent |
| the RMS norms (64) | 5,122 to 5,142 | 100 | 1 ms |
| the SwiGLU (32) and the other elementwise kernels | within noise of the full pass | | under 4 ms in total |

A wider token tile for the trunk multiplies (`LUNATIC_PF_TRUNK_BN=128`, a fork switch) gains 4 to 6 percent at 512 tokens and 3 percent at 4,096; 256 loses 5 percent.

**The matrix multiplies are held back by dequantizing per tile.** Drained one by one through the trunk pipe (best of 4; the probe is `pf_gemm_probe` in the receipts), the `ffn_gate` multiply of the 4B model (Q4_K, 9,216 by 2,560, 512 tokens) runs at 20.1 TFLOPS with the quantized weights, 19.6 at 128 tokens and 62.7 at 4,096 tokens; `attn_qkv` (Q5_K, 8,192 by 2,560) 33.0 and `ffn_down` (Q6_K, 2,560 by 9,216) 24.6 at 512 tokens. The same shape with plain 16-bit weights through the pipe's direct Metal 4 `matmul2d` path (`Q4_MM_F16`) runs at 44.8, 45.1 and 46.9 TFLOPS at 512 tokens with a 64 by 128 token tile, and 93.9, 93.1 and 87.1 TFLOPS at 4,096 tokens with the stock 64 by 64 tile, which is the rate Apple's MLX reaches on this GPU (95.4 TFLOPS over the model's weight shapes at 512 tokens, `mlx_roof.py` in the receipts). The quantized path dequantizes each 64-row weight tile into threadgroup memory for every 64-token tile, so a 512-token chunk dequantizes every weight eight times, and at 64 tokens the same multiply takes 187 µs for 23.6 million weights. The fork can dequantize the Q4_K and Q6_K trunk tensors once into 16-bit buffers at load and multiply from there (`LUNATIC_PF_F16=64`, a switch in `gpu_prefill.rs`). Probed on the same weights, the 16-bit pipe gives outputs identical to the quantized pipe bit for bit for Q4_K and Q6_K at either token tile, while Q5_K differs in up to 65 percent of the outputs by one 16-bit unit and is no faster, so it stays on the quantized path. In the whole pass on the M5 Ultra, with the stock 64 by 64 tile, the 4B model prefills at 5,521 to 5,579 tok/s against 5,121 to 5,211 at 512 tokens (7.5 percent) and 3,144 to 3,205 against 3,043 to 3,071 at 4,096 (3.5 percent), with eight prompts identical through the server; with the 128-token tile, which is twice as fast drained, the whole pass is 10 percent slower, and with 256 it is 23 percent slower, so the drained rate of a single multiply does not predict the pass. The 16-bit copies cost 4.5 GB for the 4B model and about 40 s of host dequantizing at load, which is too much for 7 percent: not proposed. Drained through the same probe on isolated Botnet runs of the M1, the M2 Ultra and the M4 Max (512 tokens, stock tile), the 16-bit pipe is faster than the quantized pipe for the same three tensors on every chip: the M1 at 2.1 to 2.2 TFLOPS against 1.2 to 1.4 (11.1 to 11.3 ms per multiply against 17.3 to 18.4), the M2 Ultra at 14.3 to 16.6 against 8.6 to 10.3, and the M4 Max at 11.5 to 11.9 against 10.1 to 10.6; on all three the 128-token tile is slower than the stock tile. In the whole pass on isolated Botnet runs the 16-bit copies gain more than on the M5 Ultra: the M2 Ultra prefills the 4B model at 1,511 to 1,512 tok/s against 1,139 at 512 tokens (32.7 percent) and 1,281 against 1,000 to 1,001 at 4,096 (28 percent), and the M4 Max at 1,433 to 1,434 against 1,318 to 1,320 (8.7 percent) and 1,293 against 1,199 to 1,201 (7.7 percent). Both are bit-identical to stock; the cost is 4.5 GB of 16-bit copies for the 4B model and about 40 s of host dequantizing at load (longer on slower chips), which is why it is not proposed in this form. That form is built on the fork: `qwen4_mm` gained an output mode that dequantizes a tensor into plain 16-bit weights in one flat, memory-bound dispatch (each thread unpacks eight weights of one 32-weight block; bit for bit the same halves as the host dequant for Q4_K and Q6_K), and `GpuPrefill` fills a shared 94 MiB scratch before each such multiply and reads it through the direct path. With no resident copies, isolated runs of the 4B model: the M2 Ultra gains 27 percent at 512 tokens (1,142 to 1,450 tok/s) and 23 percent at 4,096 (1,003 to 1,236); the M4 Max 3 percent (1,321 to 1,360) and 2.6 percent (1,202 to 1,234); the M5 Ultra 2.4 to 3.9 percent and 1.2 to 3.5 percent, with eight prompts identical through the server and the three real-checkpoint tests passing. The 0.8B model gains 7.2 percent at 4,096 tokens on the M5 Ultra. The 9B model loses 8 to 9 percent on the M5 Ultra: its 16-bit weights are re-read by every 64-token tile and at hidden size 4096 that traffic outweighs the saved dequantizing, so the copies are limited to hidden sizes of at most 2560. The M1 (8 GPU cores, 16 GiB, isolated run, two repetitions within 1 percent) gains 23 percent at 512 tokens (161.8 to 162.0 tok/s against 198.9 to 200.1) and 19 percent at 4,096 (139.1 to 139.8 against 165.1 to 166.9). The copies pay only on a chunk wide enough. The dequantizing dispatch before each multiply costs the same for any chunk length while the multiply time saved grows with the chunk: with the copies on every chunk, a 40 to 96-token warm suffix was 7 to 14 percent slower on the M1 (the M1 lane, through the server, outputs exact) and a 32-token prefill 6 to 8 percent slower on the M5 Ultra, even at 64 tokens and 4.5 to 9 percent faster from 128. So PR 445 reads the copies only when the chunk holds at least 128 uncached tokens (`F16_MIN_ROWS`); a shorter chunk, such as a follow-up turn that extends a cached prefix, keeps its quantized pipe. The M6 is slower with the copies: the M6 lane measured 377 ms against 488 ms per 512-token chunk (20 percent slower) and 4,263 against 4,924 ms at 4,096 tokens (15 percent), with a sibling session on that Mac, so the M6 keeps the quantized kernel. This is [PR 445](https://github.com/lunaroute/lunatic-local/pull/445): the copies on by default for an M2 Ultra, an M4 Max and an M5 Ultra, `LUNATIC_PF_F16=0` to disable and `1` to force on another Metal device.

**The full-attention prefill is quadratic and slow, and at long context it is most of the time.** Dropping the 8 attention layers' prefill attention (`op:2`) leaves a rate that does not depend on the context, 5,783 to 5,896 tok/s at every length:

| Prompt | Full pass | Without the attention prefill | Attention prefill | Share |
| --- | ---: | ---: | ---: | ---: |
| 1,024 tokens | 4,683 to 4,722 tok/s (217 ms) | 174 ms | 43 ms | 20 percent |
| 2,048 | 3,980 to 3,982 (514 ms) | 348 ms | 166 ms | 32 percent |
| 4,096 | 3,013 to 3,016 (1,359 ms) | 699 ms | 660 ms | 49 percent |
| 8,192 | 2,018 to 2,028 (4,057 ms) | 1,395 ms | 2,662 ms | 66 percent |

The attention prefill is 8,192 n² FLOP per layer for n tokens (16 query heads of 256 with 4 key-value heads, causal), so the kernel (`attn.metal`, `ATTEND_PREFILL`, `simdgroup_float8x8` tiles of 8 queries by 16 keys with every 16 keys loaded into threadgroup memory twice, once as keys and once as values) runs at about 1.7 to 2.5 TFLOPS (the quadratic term fitted on the four rows), against 6.4 TFLOPS for a plain `simdgroup_matrix` multiply on this GPU and about 95 for Metal 4 `matmul2d`. On an M5 Ultra an 8K prompt spends 2.7 s in this one kernel; a kernel at the `matmul2d` rate would cut the 4K prefill by about 45 percent and the 8K prefill by about 60 percent, and on chips without `matmul2d` larger tiles with fewer threadgroup loads are the lever. This changes the order of the sums, so it is not a bit-identical change.

**A `matmul2d` attention kernel exists on the fork, opt-in, waiting on the plan's output gate (`LUNATIC_ATTN_NAX=1`).** `attn.metal` gains `ATTEND_PREFILL_NAX`: one 128-thread threadgroup per (head, 32-query tile) on the Neural Accelerators; `matmul2d` forms the scores of 64 keys per step with Q, K and V read straight from device memory; the online softmax runs in FP32 through 8 KiB of threadgroup memory carved out of the stock kernel's query tile storage (12.9 KiB in all, so the kernel still fits the 32 KiB limit); P returns to a second `matmul2d` as 16-bit with 64 keys contiguous per query row; the output gate is applied as the stock kernel applies it. Same storage and accumulation precision as the stock tile path (16-bit products, FP32 sums, FP32 softmax, 16-bit probabilities), a different order of sums. Stock stays for segmented batches, draft-tree batches, head sizes other than 256 and devices without the Neural Accelerators; decode and verification are untouched. Memory: one 4 MiB 16-bit Q scratch for a 512-token chunk. Measured on the M5 Ultra with the 4B model, GPU lock held, paired arms:

| Prompt | Stock prefill | With the kernel | Gain |
| --- | ---: | ---: | ---: |
| 32 tokens | 1,360 tok/s | 1,363 tok/s | none |
| 64 | 2,347 | 2,355 | none |
| 128 | 3,607 | 3,662 | 1.5 percent |
| 256 | 4,589 | 4,773 | 4 percent |
| 512 | 5,438 to 5,439 | 5,646 to 5,712 | 4 to 5 percent |
| 4,096 | 3,942 to 3,979 | 5,276 to 5,343 | 34 percent |
| 8,192 | 2,964 to 2,973 | 4,940 to 4,942 | 66 percent |

Against a float CPU reference the kernel is within 1.5e-4 on its 16-bit outputs at 32 to 4,096 tokens and for a 512-token chunk that attends 4,096 keys; the three real-checkpoint tests of the fork (`replayed_prime_restores_the_recomputed_kv`, `scoring_an_interior_prime_keeps_both_endpoints`, `dflash_penalty_keeps_only_the_injected_prefix`) pass with the kernel forced on. Gate measurements: the last-token logits of a 512-token prompt differ from stock by at most 0.040 (mean 0.0068 over 248,320 logits) with the same top two ids and a top-two margin of 1.489 against 1.496; greedy 96-token continuations through the server are identical on 5 to 6 of 8 prompts and diverge after 140 to 240 characters at a near tie on the others, as seeded continuations do; each build is identical to itself run to run. Through the server, a cold 4,321-token prompt has a first token at 924 to 973 ms with the kernel against 1,249 to 1,251 ms on stock (three repetitions each, GPU lock held), 24.6 percent lower at the median, above the plan's 10 percent TTFT gate. The plan's Phase 4 gate also asks for exact greedy and seeded outputs on a frozen set, which a reordered-sum kernel cannot promise over long continuations. Ruled on: on a 12-prompt frozen set (3 code, 3 JSON, 3 prose, 2 chat, 1 short; 96 greedy tokens, thinking off) the M6 lane found 9 of 12 continuations identical and 3 diverging at character 108 to 263, each arm repeating its own text, and that fails the plan's exact-greedy gate, so the kernel stays opt-in on the fork (`LUNATIC_ATTN_NAX=1`) and is not proposed. Its speed stands for anyone who accepts reordered sums: on the M6 with Qwen3.5-4B at a 30K-token prompt the first token comes at 25.9 and 25.3 s against 53.3 and 53.5 s (two alternating pairs), at 60K tokens 68.9 and 81.2 s against 183.5 and 182.5 s.

### The stock attention kernel is bound by different things in a probe and in the engine

Removing one part of the stock kernel at a time (fork builds of `attn.metal`, drained on the M5 Ultra with the M2 Ultra lane's probe, one layer over 16 heads, 4,096 new tokens after no keys): without either matrix product, the softmax or the barriers the kernel changes by 10 percent or less (37 to 42 ms against 40.3); without the per-row rescale of the output accumulator 10.1 ms. The rescale multiplies each accumulator element by its row's `alpha` every key step, and writing `simdgroup_matrix` elements is expensive. When a row's running maximum did not rise, `alpha` is exactly 1 and the multiply is an identity, so it can be skipped: with that guard (bit-identical; logits after prefilling 130 to 4,096 tokens are byte for byte the same) the drained kernel takes 24.5 ms for 4,096 tokens and 5.4 ms for 512 new tokens after 35,550 keys, against 48.6 and 10.9 ms ([PR 464](https://github.com/lunaroute/lunatic-local/pull/464), a draft).

In the engine on the M5 Ultra the guard gains nothing: a 43,313-token prompt's first token comes at 47.2 s against 46.6 s, and the attention dispatches of a 512-token chunk after 3,584 keys take 6.5 ms per layer against about 1 ms for the same work in the probe. The difference is the keys and values: the probe's are untouched memory, while in the engine each of the 16 query tiles and 4 query heads of a key-value head reads every key row, and those reads bound the kernel and hide the rescale. Where that traffic is small against a chip's bandwidth the kernel is bound by its matrix work instead (the M2 Ultra lane measures it at 2.47 TFLOPS with about 72 GB/s of traffic on a 757 GB/s chip), so the guard should show there; that is for the lanes on those chips. The stock kernel runs at 3.3 to 3.5 TFLOPS on the M5 Ultra from 512 to 16,384 tokens and after 35,550 and 74,912 keys.

Later the same day: the guard became a specialization constant (3), requested by default on the M1 family, the M2 Ultra and the M5 Ultra (`LUNATIC_ATTN_RESCALE_SKIP=0|1` overrides). In the engine, same-binary pairs: 5.8 percent off the first token of a 7,367-token prompt and 8.8 percent off a 663-token append on a base M1; 5.1 percent off a 16,384-token prefill and 7.3 percent off a 37,657-token first token on the M2 Ultra; and on the M5 Ultra 36 percent off a 16,384-token prefill (13.3 against 8.5 s) and, through the server, 36 percent off the first token of a 17,322-token prompt (15.0 against 9.7 s) and 42 percent off a 43,313-token one (81 against 47 s). The earlier M5 Ultra rows that showed nothing (9.5 against 9.6 s, 46.6 against 47.2 s) compared two binaries that both ran at the guarded time; they are withdrawn. The M5 Ultra gains most because the rescale is the largest part of what that chip sustains for this kernel: sixty back-to-back batches of eight dispatches take 342 ms without the skip and 180 ms with it on the engine's own buffers (random buffers, 4,096 new tokens after none: 341 against 204). As a runtime branch the guard cost 4 to 11 percent on the M6; the specialization has not been measured there. The M2 Ultra lane's first engine pair, which had shown nothing, had run the stock binary in both arms. The M2 Ultra runs the kernel at 1.2 to 1.3 times its drained time in the engine, so there the kernel's arithmetic is the lever and drained numbers are close to engine numbers.

### The drained attention kernel's rate does not hold under sustained load on the M5 Ultra

Running the same attention dispatch twice per layer (`LUNATIC_PF_ABLATE=dup:op:2`, fork) and removing it once agree on what one pass costs in the engine: 16,384-token prefill on the M5 Ultra, 8,181 ms plain, 13,621 ms with attention twice and 2,757 ms without it, so one pass is 5.4 s. The same kernel on the same shapes, run alone with the engine's own query, key and value buffers (`LUNATIC_PF_DUMP` in the fork, `LOAD` in the probe), takes 5.0 ms per layer for 512 new tokens after 15,872 keys against about 20 ms in the engine; random or zero buffers, a dirty or evicted level-2 cache, buffer sizes from 16,384 to 262,144 rows and six or seven bound buffers all give the same 5 ms.

The difference is the load, not the dispatch: the probe reports the best of a few short batches, and those run while the GPU is in a burst state. Sixty back-to-back batches of eight dispatches of the same kernel take 366 to 382 ms per batch after the first second, against about 40 ms for the first (2.9 TFLOPS sustained against 27), a factor of 9, which is the engine's factor. With no keys before the 4,096 new tokens the same collapse appears (330 to 350 ms per batch sustained against about 50 ms for the first), so it is the state the chip settles into under this kernel's load, not the traffic of long contexts. Running only the attention dispatches in the engine (`only:op:2`, 5,339 ms), a pipe compiled for that dispatch alone over the engine's buffers, and the same over fresh copies of the buffers (`LUNATIC_PF_FRESH=pipe` and `pipe+bufs`, 5.8 and 5.9 s per pass) all cost the same as the in-list dispatch, so nothing in the engine's command stream or buffers is at fault: the engine already runs this kernel at the rate the chip sustains.

So on the M5 Ultra the long-context prefill attention is bound by what the chip sustains for this kernel, and drained burst numbers do not describe the engine: of two changes that double the burst rate, a head-major threadgroup order left the engine unchanged, while the unity rescale guard (PR 464) removes about 40 percent of the sustained time and 36 to 42 percent of a long prompt's first token. Drained numbers on this chip are burst numbers and must be read as such; the decision kernel and the dense projections were measured in the engine and stand. The remaining levers for this kernel at the sustained rate are doing less work per key and value byte (staging keys and values once for more query rows, so each row is read fewer times) and less energy per step; the plan lane has paused new tile work, so this is recorded as the direction. The chip sustains 37 to 40 TFLOPS on the decision kernel's Neural Accelerator path (PR 452, in the engine), against about 3 here on the `simdgroup_matrix` path, so the physics limit for this kernel is the accelerator path, which reorders the sums and fails the exact greedy gate. The one route not tried: whether an accelerator product over a key span of 8 reproduces the `simdgroup_matrix` product's reduction order bit for bit; if it does, an exact port exists, at the cost of many small products. A five-minute test on random data would settle it.

### The accumulator rescale is what the M5 Ultra pays for

Under sustained load the key step of the stock kernel (512 new tokens after 15,872 keys, the engine's own buffers, sixty back-to-back batches of eight dispatches) costs 336 ms; leaving out one phase at a time: without the query-times-key product 304, without two of the barriers 302, without the softmax 334 (not comparable: with the softmax gone the running maximum stays undefined and the rescale runs every step), without the value product 352 (noise). The rescale is not a phase that can be left out without the same problem, but the earlier version of it, the scalar multiply of each accumulator element, is the cost: skipping it when alpha is exactly 1 took the batches to 173 ms, and replacing it with one simdgroup multiply per accumulator tile by a diagonal tile built in registers (alpha on the diagonal, zeros elsewhere; the same product bit for bit) takes them to 114 ms. The reason: the accumulators are simdgroup matrices, and taking their thread elements for the scalar multiply makes them addressable, which the chip pays for on every later use; the diagonal tile leaves them as matrices.

With the diagonal tile in place a 16,384-token prefill on the M5 Ultra is 4,663 ms, of which by leaving one class of dispatch out at a time: the matrix multiplies 2,117 ms, the attention 1,897 ms (it was 5,400), the gated-deltanet chunk scan 498 ms, and the elementwise and other dispatches about 160 ms: the `other` class of the ablation hook is every push that is neither 20 nor 24 bytes long, which includes the 32-byte attention push, so its 2,060 ms contains the attention (a review of the note caught this). The classes add up to the whole within noise. This is [PR 464](https://github.com/lunaroute/lunatic-local/pull/464) in its final form (no switch, two files): logits after prefilling 130 to 4,096 tokens byte for byte the scalar rescale's; a 16,384-token prefill on the M5 Ultra 13.2 against 4.6 s; through the server the first token of a 17,322-token prompt 15.0 against 5.3 s and of a 43,313-token prompt 80 against 20 s. A shared-memory padding change (row stride 260 to 296 halves) changes nothing, so the cost is not bank conflicts. With the diagonal tile in place the sixty batches take 116 ms, about 9.4 TFLOPS sustained against 2.9 before; leaving phases out on top of it: without the value product 57 ms, without the query-times-key product 98, without two barriers 105. So half of what remains is the value product, the float accumulation of the half products into the output accumulators, which costs 3.4 times what the query-times-key product costs per flop under sustained load although the two do the same work; in a burst the two are nearly equal. An exact change cannot reorder that accumulation, so this is the floor for this kernel's arithmetic on this chip unless a different accumulation form reproduces it bit for bit. The same pattern, a simdgroup matrix whose thread elements are taken inside a hot loop, appears in `cohere_asr_ops.metal` and `pee_attn_d128.metal` (the attention of the speech encoders, where the owner has paused work), in `nemotron_h_ssd_chunk.metal` (the state tiles times a decay), and in the per-32-block scales of `gemm_kq.metal` (the products of a block read through their thread elements before the scale is applied). Each is a candidate for the same treatment where the scale is per row.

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
### Fleet jobs that never ran

Three dev-run jobs were submitted on 2026-12-31 for lanes that did not pick them up in thirteen hours (admission sealed, no job started): the per-chunk 16-bit prefill on the M6 (`pf16-r2-m6`, redundant since the M6 is already known to be slower with copies), and DFlash acceptance rows on the M6 and the M1 Air (`dflash-r1-m6`, `dflash-r1-m1-air`). All three were cancelled on 2027-01-01; the DFlash rows remain unmeasured on those two chips.
