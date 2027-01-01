# M5 Ultra decode and long-context notes

First measured 2026-12-31 on the fork branch `perf/m5-physics-01a2` for
[Plan 001](../Plans/001-inference-throughput-and-latency-plan.md). Hardware: one
M5 Ultra (64 GPU cores, 96 GiB, macOS 27.3.0). Every timing below was taken
under `/usr/bin/lockf /tmp/qween-gpu.lock` with `heavy.sh --quiet`; the
fast-step harness needs no prefill and prints the GPU time of the recorded
M=1 graph.

Models: `Qwen3.5-4B-Q4_K_M.gguf` (Unsloth `Qwen3.5-4B-GGUF`) and its `.qsc`
sidecar, `Qwen3.5-9B-Q4_K_M.gguf`, `Qwen4-35B-A3B-UD-IQ4_XS` (two shards).

**Read every row with its GPU state.** The first fast step in a process warms
pipelines and clocks (about 100 ms); use the median of the following runs.

---

## Long-context M=1 decode is latency-bound in the fused attention tail

Stock Qwen3.5-4B at 32K context, `serve --ctx 131072 --no-draft`, 32K-token
prompt:

| quantity | stock |
| --- | ---: |
| cold TTFT (prefill) | 50.0 s |
| 128-token decode | 11.16 tok/s |

The 64K row was 180.1 s TTFT and 7.60 tok/s. The decode slowdown is the
256-thread fused `ATTEND_SIGMUL_QUANT` tail (`crates/vk/metal_shaders/attn.metal`):
one threadgroup per head, eight KV warps, one dependent K load / `simd_sum` /
online-softmax / V load chain per KV position. It reads about 30 GB/s of KV.

### Fix: split KV across threadgroups, with two recorded command buffers

**Files:** `crates/model/src/gpu.rs`, `crates/kernels/src/lib.rs`,
`crates/kernels/build.rs`, `crates/vk/metal_shaders/attn_split.metal`,
`crates/model/tests/q35_step_profile.rs`.

- `GpuDecode` records two M=1 command buffers for a head_dim=256 Qwen3.5
  model: the stock fused schedule for short context, and a split schedule for
  long context. `step()` picks by `split_for(pos)`, so short prompts keep the
  stock kernel, dispatch count and arithmetic.
- `attn_split.metal` splits the KV range into `S` contiguous chunks per head,
  with eight warps per chunk, and writes per-warp `(m, l, acc)` partials. A
  second dispatch reduces the partials in FP32, applies the sigmoid gate and
  writes the same F32 attention row and Q8_0 row/scales as the stock fused
  tail. No approximate attention, no requantization, no KV compression.
- `S =
  clamp(ceil((pos+1)/chunk), 1, S_MAX)`. Current candidate defaults on the
  M5 Ultra: `chunk = 512`, `S_MAX = 64` (under test; 32 is the fallback).
  `LUNATIC_ATTN_SPLIT_CHUNK`, `LUNATIC_ATTN_SPLIT` (force 1..S_MAX) and
  `LUNATIC_ATTN_SPLIT=0` (stock fused only) are the A/B controls.
- `pos_buf` is `[pos, split_count, 0, 0]`. The split count is dynamic per
  token, so a 32K prompt does not pay the 100K split count.
- Scratch is `n_heads * S_MAX * 8 * (2 + 2*KV_STRIDE) * 4` bytes, about
  10 MiB at S_MAX=64 for the 4B (5 MiB at 32). The prefix-bank budget is the
  separate `history_bank_budget` fix (`min(free/3, 8 GiB)`), cherry-picked
  from `cf50efd7`.

### Fast-step A/B (GPU ms, median of 3)

`Q35_MODEL=... Q35_QSC=... Q35_POS=N [LUNATIC_ATTN_SPLIT=0|N] cargo test
--release --locked --features metal -p model --test q35_step_profile -- --ignored --nocapture`

| position | stock fused | split (S) |
| ---: | ---: | ---: |
| 50 | 5.14-5.75 | 5.15-6.08 (auto S=1, stock schedule) |
| 2,048 | 9.96-9.98 | 7.56 (auto S=3 with chunk 512) |
| 32,768 | 85.4-85.7 | 9.30 (S=32) |
| 65,536 | 165.7-165.8 | 12.4 (S=32) |
| 102,400 | 256.0-256.2 | 15.9-16.0 (S=32) |

With S_MAX=32, 32K improves 8.2x, 64K 13.4x and 100K 16.0x. The S=64
result is pending; `S=32` is the current default until the cap sweep is
recorded. Forced `S=32` at 2K is 6.31 ms, but auto uses the stock schedule
below `chunk`.

### Correctness boundary

- S=1 is the stock fused command buffer, bit-identical by construction.
- S>1 changes the FP32 reduction tree: each split computes its own online
  softmax and the reduce combines them. This is exact attention over the
  full KV, but it is not bitwise equal to the stock 8-warp accumulation.
  `LUNATIC_ATTN_SPLIT=0` is the stock escape hatch.
- The first sweep of forced S values exposed a stale-partial bug when a
  split began past the KV end. `attn_split.metal` now clamps the reduce to
  the non-empty splits and zeroes `l` on the early-out. Forced `S=16` at
  `kv_len=100` is the regression case (chunk 7, split 15 starts at 105).

### Verification

```bash
# Fast-step timing, stock vs split, at arbitrary positions
Q35_MODEL=/path/Qwen3.5-4B-Q4_K_M.gguf Q35_QSC=/path/Qwen3.5-4B-Q4_K_M.qsc \
Q35_POS=32768 LUNATIC_ATTN_SPLIT=0 \
  cargo test --release --locked --features metal -p model --test q35_step_profile -- --ignored --nocapture

# Pure split-policy and prefix-budget tests
cargo test --release --locked --features metal -p model --lib attn_split_for -- --nocapture
cargo test --release --locked --features metal -p model --lib history_bank_budget -- --nocapture

# Server rows (TTFT, decode tok/s, RSS) at 32K/64K/100K, random non-repetitive prompt
python3 scripts/m5_longctx_bench.py --families qwen35-4b --targets 32768,65536,102400 \
  --random-prompt --max-tokens 128 --out /tmp/m5-longctx.json
```

### Open

- Record S_MAX=32 vs 64 at 32K/64K/100K and choose the cap.
- Server rows at 32K/64K/100K with the split default (TTFT, decode tok/s,
  peak RSS), plus 0.8B/9B (same head_dim 256) coverage.
- Output-parity runs: short prompt should be bit-identical (stock command
  buffer); long prompts need free-running greedy comparison against
  `LUNATIC_ATTN_SPLIT=0`, with first divergence and task outcome recorded.
- Prefill attention is still O(n^2) at 32K/64K; that lane is the M5
  prefill-attention work in `lunatic-local-affidavit-saffron`.
- Extend the same treatment to MTP/DFlash verify only after measuring its
  long-context share; verify uses a different attention path.
