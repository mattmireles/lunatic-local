# M2 Air decode notes

First measured 2026-12-31 on stock LunaRoute `d13bfb7` (fork `main` at `2f7703c` has the same `crates/`) for [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) Phase 4. Every number below is from one MacBook Air (`Mac14,15`: Apple M2, 10-core GPU, `Apple8` family, 24 GiB, macOS 27.2.1, no fan), taken locally on that machine under `/tmp/qween-gpu.lock` inside `heavy.sh --quiet`. They do not describe another chip. The decode-roofline method and the other chips are in [decode-roofline.md](decode-roofline.md) on branch `perf/decode-roofline-01a2`.

Models: `Qwen3.5-0.8B-Q4_K_M.gguf` (SHA-256 `bd258782e35f7f45…`) and `Qwen3.5-4B-Q4_K_M.gguf` (`00fe7986ff5f6b46…`), the Plan 001 artifacts. Tool: `perf_graph` from [PR 420](https://github.com/lunaroute/lunatic-local/pull/420) at `c66eab4` unless a row says otherwise, with `LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1 PERF_BREAKDOWN_ROUNDS=5 PERF_BREAKDOWN_TOKENS=4`, position 71.

**Quick filter:** `grep -n "— Active" README/Notes/m2-air-decode-notes.md`

---

## Issue: The Q4_K matvec uses about 55 percent of the memory read rate on the M2 Air — Active

**First spotted:** 2026-12-31
**Status:** Active. The cause is measured to the kernel, not to the chip's memory. The first fix is under test.

### Summary

Plain decode of Qwen3.5-4B Q4_K_M runs at 14 to 16 tok/s on the M2 Air and 92 percent of the token is spent inside the weight matvecs. Those matvecs read weights at about 42 GB/s while a plain streaming read of the same chip holds 71 to 81 GB/s. The M1 reaches 87 to 93 percent with the same kernel; the M2 Air reaches 55 percent. Closing the gap is worth about 1.7 times on decode for every Q4_K model on this chip.

### Symptom

```text
Qwen3.5-4B Q4_K_M   recorded 63 to 70 ms/token (14 to 16 tok/s)   weights 2.54 GiB, streaming read 75 to 84 GB/s
Qwen3.5-0.8B Q4_K_M recorded 9.9 to 12.9 ms/token (78 to 101 tok/s)
```

### Method

`perf_graph --breakdown` reports five ways to run the same decode step. Three repetitions per model, wall-clock medians:

| Arm | 4B ms | 0.8B ms |
| --- | ---: | ---: |
| `recorded` (the shipped path) | 67.09 | 10.17 |
| `items` (same dispatches through the item list) | 67.78 | 10.71 |
| `matvecs` (weight matvecs only, no barrier between them) | 64.20 | 8.22 |
| `matvecs_bar` (the same with the barrier kept) | 66.02 | 9.28 |
| `full_bar` | 68.68 | 10.96 |

| Part of the token | 4B | 0.8B |
| --- | ---: | ---: |
| Matvec work, overlapped: bytes over `matvecs` | 64.20 ms, 96 percent, 42.5 GB/s | 8.22 ms, 81 percent, 64.5 GB/s |
| Drain at barriers: `matvecs_bar` minus `matvecs` | 1.82 ms, 3 percent | 1.06 ms, 10 percent |
| Small kernels: `items` minus `matvecs_bar` | 1.76 ms, 3 percent | 1.44 ms, 14 percent |

On this chip, removing dispatch boundaries can recover at most 5 percent of the 4B token and 24 percent of the 0.8B token. The 4B token is matvec time.

### Streaming read by configuration

`memstream` (unit-stride `uint4` reads, GPU-timestamped, median of 7):

| Buffer | Threadgroup threads | Threadgroups | Median GB/s |
| --- | ---: | ---: | ---: |
| 4 GiB | 256 | 4,096 | 57.7 and 63.0 (two runs) |
| 2 GiB | 256 | 4,096 | 74.3 |
| 1 GiB | 256 | 4,096 | 74.8 |
| 2 GiB | 256 | 8,192 | 76.2 to 79.8 |
| 1 GiB | 256 | 8,192 | 77.3 |
| 0.5 GiB | 256 | 8,192 | 83.6 |
| 0.5 GiB | 256 | 16,384 | 81.3 |

The standard `memstream 4 256 4096` reads 23 to 27 percent low on this machine: a 4 GiB buffer does not fit beside the other 17 GiB in use on a 24 GiB Mac, and 1 Mi threads in flight leave the LPDDR5 bus underused. During three minutes of continuous decode, interleaved `memstream 1 256 8192` readings were 61 to 81 GB/s (median 74.6), so the read rate does not fall under sustained load here.

At 75 to 84 GB/s the weight-read floor is 32.5 to 36.4 ms for the 4B (2.73 GB of weights) and 6.3 to 7.1 ms for the 0.8B (0.53 GB). The measured tokens are 1.8 to 2.2 times (4B) and 1.4 to 2.0 times (0.8B) that floor.

### Burst and sustained

The first seconds after an idle GPU are faster than the rest. The same configuration measured 12 times over three minutes while nothing else used the GPU:

| Seconds of continuous decode | Streaming read GB/s | 4B `matvecs` ms | 4B `recorded` ms |
| --- | ---: | ---: | ---: |
| about 5 | 76.9 | 64.0 (first single step 45.0) | 67.6 |
| about 20 | 61.3 | 66.1 | 70.6 |
| about 35 | 77.6 | 65.7 | 70.1 |
| 48 to 182 | 70.8 to 81.0 | 60.1 to 67.7 | 64.0 to 71.9 |

A run that starts right after an idle period records 51.2 ms/token (matvecs 44 to 47 ms, about 62 GB/s) for its first steps and 63 to 72 ms after that. `ProcessInfo.thermalState` stayed `fair` throughout, so that API does not report the change. The streaming read does not drop with it, so the slower part is not the memory: the matvec kernel's rate depends on something that changes within seconds of sustained load, and a plain streaming kernel's does not. Not confirmed manually which clock or limit changes.

### Per-matvec duration

`perf_graph --matvec-bench` repeats one matvec of the decode graph with a barrier between repeats, so each repeat ramps up and drains alone. Stock, 4B, one run in the burst state:

| Tensor | Count | MiB | Threadgroups | µs each | GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| `token_embd` (the head) | 1 | 497.31 | 31,040 | 6,751 | 77.2 |
| `ffn_down` | 16 | 18.46 | 320 | 250 | 77.3 |
| `attn_q` | 8 | 11.25 | 512 | 186 | 63.5 |
| `attn_output` | 8 | 5.62 | 160 | 93.8 | 62.9 |
| `ffn_up` | 32 | 12.66 | 576 | 220 | 60.3 |
| `attn_gate` | 24 | 5.62 | 256 | 99.8 | 59.1 |
| `ssm_out` | 24 | 6.88 | 160 | 123 | 58.6 |
| `attn_qkv` | 24 | 13.75 | 512 | 253 | 56.9 |
| `ffn_gate` | 32 | 12.66 | 576 | 242 | 54.9 |
| `ffn_down` | 16 | 12.66 | 160 | 247 | 53.8 |
| `attn_k` | 8 | 1.41 | 64 | 35.2 | 41.9 |
| `attn_v` | 5 | 2.05 | 128 | 31.4 | 68.6 |
| `attn_v` | 3 | 1.41 | 64 | 34.7 | 42.5 |
| `ssm_beta`, `ssm_alpha` | 48 | 0.08 | 32 | 13.1 to 13.3 | 6.6 |

The head and the 320-threadgroup `ffn_down` reach the streaming rate. Every matrix from 5.6 to 13.75 MiB takes 94 to 253 µs whatever its size, and the two `ffn_down` layouts move 18.46 and 12.66 MiB in the same 250 µs. The 48 dispatches of `ssm_alpha` and `ssm_beta` move 4 MiB in 0.63 ms.

A plain streaming kernel with the same grid (576 threadgroups of 256 threads, each lane one 8-byte load per iteration, 20 KiB per threadgroup) reads at 70 to 78 GB/s with one load in flight per lane and 77 to 82 GB/s with four. So the grid shape by itself is not what holds the matvec at 42 GB/s; the work between a lane's loads is.

### Tile: one row per simdgroup is slower here

Branch `perf/decode-roofline-01a2` at `60eee14`, `LUNATIC_MV_TWO_ROWS=1` (the stock two-row tile) against `0` (one row per simdgroup, [PR 421](https://github.com/lunaroute/lunatic-local/pull/421)), alternating, three pairs:

| Model | Pair | Stock ms | One row ms | One row over stock |
| --- | ---: | ---: | ---: | ---: |
| 4B | 1 | 61.59 | 68.43 | 1.111 |
| | 2 | 67.48 | 72.01 | 1.067 |
| | 3 | 67.04 | 67.50 | 1.007 |
| 0.8B | 1 | 10.32 | 11.67 | 1.131 |
| | 2 | 12.09 | 12.26 | 1.014 |
| | 3 | 12.91 | 12.86 | 0.996 |

The tile that shortens the M2 Ultra's token by 9 percent makes this chip's 4B token 1 to 11 percent longer. A five-pair run on the revised PR 421 (`179318a5`) is recorded below when done.

Threadgroup size at the stock tile, 4B, three interleaved rounds in one session with the drift above: 128 threads gave a matvec arm of 43.1, 57.8 and 61.9 ms against 44.1, 52.3 and 60.1 at the default 256; 512 and 1,024 threads were 5 to 14 percent slower in every round.

### Root cause

TBD in part. Measured: the matvec kernel, not the memory, the grid shape or dispatch boundaries. The stock loop issues a lane's four weight loads (two rows of one parameter block and one code block), then runs about 100 vector instructions on them, then issues the next four. Whether the time is in that serialization or in how many threadgroups of this kernel each GPU core can hold at once has not been separated yet.

### Fix

**Files:**

- `crates/vk/metal_shaders/gemv_kq.metal`: the Q4_K block math is `KQ4_MATH`; `SPEC_7` = 1 or 2 selects a loop that issues each block's loads one or two iterations before the math that consumes them.
- `crates/kernels/src/lib.rs`: `LUNATIC_MV_PF=1|2` sets `SPEC_7`; unset or `0` keeps the stock loop.

Measured result: pending.

### Verification

```bash
cargo build --release --locked --features metal --bin perf_graph   # PR 420 branch for --breakdown
LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1 PERF_BREAKDOWN_ROUNDS=5 PERF_BREAKDOWN_TOKENS=4 \
  ./perf_graph --model Qwen3.5-4B-Q4_K_M.gguf --breakdown tmp/breakdown.json
./memstream 1 256 8192
cargo test --release --locked -p kernels --test metal_gemv_opt_parity gemv_kq
```

Every timed command on this machine runs inside `lockf -t 7200 /tmp/qween-gpu.lock scripts/heavy.sh --quiet <command>`.

---

## Fanless sustained decode and memory footprint

Pending.

---

## Prefill on the M2 Air

Pending.
