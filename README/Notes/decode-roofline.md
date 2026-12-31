# Apple Silicon decode roofline

First measured 2026-12-31 on stock `ba17164` (engine identical to LunaRoute `ae4568f`) for [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) Phase 4. All numbers below are from one M5 Ultra (64 GPU cores, 96 GiB, macOS 27.3.1) at short context (position 71). They do not describe another chip. Measure the other chips with the commands at the end.

Quick filter: `grep -n "— Active" README/Notes/decode-roofline.md`

---

## Issue: More than half of a decode token is not weight reading — Active

**First spotted:** 2026-12-31
**Status:** Active. One kernel fix is verified bit-identical and small. The two large costs have no fix yet.

### Summary

Plain single-stream decode of dense Qwen3.5 on Metal runs at 2.3 times the weight-read floor for the 4B model and 5.5 times for the 0.8B model on an M5 Ultra. Reading weights is 51 percent of the 4B token and 31 percent of the 0.8B token. The rest is time when most GPU cores idle between dependent dispatches.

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

A second run of the same arms two minutes later gave 5.74, 3.05, 4.89 and 6.78 ms for the 4B model. Treat each part as a share, not as a constant.

A 4B token has 436 dispatches, 249 of them matvecs. A 0.8B token has 328. Each barrier between dependent matvecs costs about 10 us for the 4B shapes and 5 us for the 0.8B shapes.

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

In the whole 4B token the gain is small: five alternating pairs on the M5 Ultra gave a median of 5.66 ms on stock and 5.61 ms with the fix, and the 0.8B token did not change. The kernel's time is mostly overlapped with the matvec before it; what stays is the launch and the barrier.

### Verification

```bash
cargo build --release --locked --features metal --bin perf_graph --bin chain_bench
./target/release/chain_bench --op 23 --n 2560 --dispatches 1000
./target/release/perf_graph --model Qwen3.5-4B-Q4_K_M.gguf --breakdown tmp/breakdown.json
```

`--breakdown` needs a quiet GPU: on a shared Mac run it under `heavy.sh --quiet`.

### Next steps

1. Measure the same arms on each chip in the fleet. The pinned Botnet jobs `roofline-r1-{m1,m1-air,m2,m2-ultra,m4,m5,m6}` run the stock tool on the 0.8B and 4B models.
2. Remove barrier bubbles without changing arithmetic. A kernel that waits for the previous kernel's completion inside its own threads (a device atomic counter, relaxed order, since Metal on this SDK rejects any other memory order) would let its first weight loads overlap the previous kernel's tail. `tmp/membench/spinchain` in the roofline worktree tests whether that handshake is faster and correct.
3. Remove small dispatches. Options in order of expected gain per site: fuse the three gated-deltanet kernels between the input and output projections of each linear layer (`CONV_AB`, `RMS_NORM`, `GATED_NORM_QUANT`: 24 layers), then the per-norm small kernels.
4. Keep bit-identical arithmetic: each removed or fused kernel must leave greedy outputs and seeded draws unchanged against the stock build.

### Executable memory

- `perf_graph --breakdown` per-op ablations overstate a class's cost: skipping an op also removes the barrier between its two neighbouring matvecs.
- Per-op cost arms are only comparable within one interleaved run. Another GPU process on the same Mac changed the 4B token between 5.5 and 33 ms during this session.
