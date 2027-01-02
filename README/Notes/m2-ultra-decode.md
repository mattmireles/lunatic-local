# M2 Ultra decode notes

First measured 2026-12-31 on stock LunaRoute `d29093e5` for [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) Phase 4. Every number below is from one M2 Ultra (60 GPU cores, 64 GiB, macOS 27.3.1), taken locally on that machine under `/tmp/qween-gpu.lock` inside `heavy.sh --quiet`. They do not describe another chip. The method and the other chips are in `decode-roofline.md` on branch `perf/decode-roofline-01a2`; the programs and raw output are in [the receipts](receipts/plan-001/m2-ultra/README.md).

Models: `Qwen3.5-0.8B-Q4_K_M.gguf` (`bd258782e35f7f45…`), `Qwen3.5-4B-Q4_K_M.gguf` (`00fe7986ff5f6b46…`) and `Qwen3.5-9B-Q4_K_M.gguf` (`unsloth/Qwen3.5-9B-GGUF`, `main`).

**Read every row with its GPU state.** On this Mac the 0.8B token alternates between about 3.2 and about 4.4 ms in runs a few seconds apart, in both arms of a comparison, so the 0.8B cannot separate changes of a few percent. The 4B and 9B tokens were stable within 1 percent inside one batch. Compare builds by alternating them inside one batch.

**Quick filter:** `grep -n "— Active" README/Notes/m2-ultra-decode.md`

---

## Stock decode on this chip

`perf_graph` from stock `d29093e5` (the #420 tool), `LUNATIC_SIDECAR=memory LUNATIC_NO_BURST=1`, `--breakdown` with 5 rounds of 4 tokens at position 71 ([receipts](receipts/plan-001/m2-ultra/breakdown-4B-arms.txt)):

| Model | Recorded | Matvecs, no barrier | Matvecs with every barrier | Every dispatch, the graph's barriers | Small kernels | Drain at barriers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 3.39 ms | 1.27 ms (gpu) | 2.24 ms | 3.31 ms | 1.07 ms | 0.98 ms |
| 4B | 9.44 ms | 5.76 ms (gpu) | 7.62 ms | 9.37 ms | 1.87 ms | 1.87 ms |

The 4B's 2.73 GB of weights against a streaming read of 757 GB/s (`memstream 1 256 8192`) is a floor of 3.60 ms, so the token is 2.6 times its floor. The matvec arm reads at 474 GB/s, 63 percent of the streaming read. Of the 4B's small kernels, `ADD_RMS_NORM_QUANT` (op 23) costs the most: 64 dispatches, 1.92 ms ablated, 30 µs each.

Prefill with the stock binary, 512 tokens: 1,186 tok/s for the 4B (1,181 wall) and 658 tok/s for the 9B.

---

## Issue: The K-quant matvec is bound by per-core instruction work on the M2 Ultra — Fixed for Q4_K with one activation row (PR 443); Q5_K, Q6_K and multi-row open

**First spotted:** 2026-12-31
**Status:** Fixed for Q4_K by [PR 443](https://github.com/lunaroute/lunatic-local/pull/443), outputs bit-identical. The same treatment for Q5_K, Q6_K and the multi-row verify block is open.

### Summary

The two-row Q4_K decode matvec spends about half its time converting nibbles to floats and extracting 6-bit scales and mins, not reading weights. [PR 443](https://github.com/lunaroute/lunatic-local/pull/443) converts two weights per instruction and, for the two-row tile, unpacks the scales and mins once per threadgroup. Qwen3.5-9B Q4_K_M decodes 6.4 percent faster on this chip with identical text; Qwen3.5-4B, which uses one row per simdgroup here, is unchanged within noise.

### Symptom

```text
kq3 engine:gemv_kq.metal 9216 128 (two rows, K 2560, matrix repeated in the system cache)
  38.6 us per dispatch = 344 GB/s, against a 757 GB/s streaming read
with one row per simdgroup: 21.3 us = 623 GB/s
```

### Method

Parts of the block removed one at a time from a copy of the engine's loop (`kq3 stock`, 9216 rows, K 2560, two rows, 5 alternating runs; the control was 36.0 to 36.4 µs):

| Removed | Time left | Share of the control |
| --- | ---: | ---: |
| nothing | 36.4 µs | |
| the 6-bit scale and minimum extraction | 27.9 µs | 23 percent |
| the nibble-to-float conversions | 27.4 µs | 25 percent |
| the multiplies, reductions and scaled accumulations | 21.9 µs | 40 percent |
| the threadgroup activation loads | 34.8 µs | 4 percent |
| all of the above | 10.3 µs | 72 percent (1.29 TB/s from the system cache) |

### Root cause

The M2 Ultra asks 12.6 GB/s of each of its 60 cores to fill 757 GB/s. The stock two-row kernel reaches 6.4 to 6.7 GB/s per core whatever the grid (267 GB/s at 2560 rows, 405 GB/s at 131072 rows, with the weights in the system cache), which is the per-core rate the 10-core M2 Air also reaches, where it is 91 percent of that chip's memory rate. So the gap on the M2 Ultra is instruction work inside the kernel, not the memory system and not a warm GPU. A dependent device load costs about 0.53 µs here (64 hops in 33 µs; [receipts](receipts/plan-001/m2-ultra/occprobe.txt)).

### Fix

**Files:** `crates/vk/metal_shaders/gemv_kq.metal`, `crates/kernels/src/lib.rs` (PR 443).

- With one activation row a weight is a 4-bit integer and a staged activation an 8-bit integer, so every product and partial sum is an exact integer. The dot product can then be grouped differently and still match the `float4` route bit for bit: `kq4_dot` converts two weights at a time from a `ushort2` (nibbles 0 and 2 of a byte quad, then 1 and 3) and re-pairs the staged activations the same way.
- With the two-row tile the threadgroup unpacks the 8 scales and 8 mins of its rows' blocks to bytes once per tile (`sh_sc`) and each lane reads four bytes instead of extracting four 6-bit fields per block.
- `matvec_with_metal_tiles_opts` passes `SPEC_7 = 1` to declare 256-thread threadgroups. A caller that does not pass it keeps the stock block, as does a row of at most five blocks with one row per simdgroup.

| Columns per row | Two rows per simdgroup | One row per simdgroup |
| --- | ---: | ---: |
| 1024 | 5.9 percent faster | stock block |
| 2560 | 11.4 percent faster | 4.2 percent faster |
| 4096 | 12.8 percent faster | 4.8 percent faster |
| 9216 | 25.2 percent faster | 3.4 percent faster |

Each cell is five alternating pairs of the real shader file against stock, one dispatch drained, 9216 rows, faster in 5 of 5. With the weights rotated through 40 matrices so every read comes from DRAM: two rows at 4096 columns 9.6 percent faster; one row at 2560 columns unchanged (2 of 5), which is memory-bound.

In the engine, stock `d29093e5` against PR 443, 8 alternating pairs ([receipts](receipts/plan-001/m2-ultra/ab-kq9-9B.txt)):

| Model | Stock | PR 443 | |
| --- | ---: | ---: | --- |
| Qwen3.5-9B Q4_K_M | 15.910 ms (62.9 tok/s) | 14.895 ms (67.1 tok/s) | 6.4 percent, faster in 8 of 8 pairs |
| Qwen3.5-4B Q4_K_M | 9.21 ms (108.6 tok/s) | 9.13 ms (109.5 tok/s) | 0.9 percent, faster in 5 of 7 pairs |

The 9B's 5.66 GB of weights against 757 GB/s is a 7.5 ms floor, so its token is 2.1 times the floor before this change and 2.0 after. Q4_K is one of three K-quant formats in that model: drained one by one, its two Q4_K projections (`ffn_gate`, `ffn_up`) take 5.0 ms of the 16.5 ms of matvecs, the Q5_K `attn_qkv` and `ssm_out` 3.9 ms and the Q6_K `ffn_down` 2.9 ms.

The 512-token prefill followed by greedy decode prints the same text with both builds for the 0.8B, 4B and 9B.

### Qwen3.8-27B Q4_K_M on this chip (2027-01-02)

The 27B has a 5,120-wide hidden state, so its K-quant matvecs keep two rows per simdgroup. Measured with
`GpuDecode::matvec_shapes` and `bench_matvec` (497 weight matvecs in one step, each drained with the graph's
barrier; [receipt](receipts/plan-003/trials/m2-2027-01-02/decode-matvec-audit-27b.log)):

| Matrices | Dispatches | ms | GB | GB/s |
| --- | ---: | ---: | ---: | ---: |
| `ffn_down` (Q6_K, 5120 rows by 17,408) | 64 | 9.2 | 3.94 | 432 |
| `ffn_gate`, `ffn_up` (Q4_K, 17,408 rows by 5,120) | 128 | 16.4 | 6.42 | 391 |
| `attn_qkv` | 48 | 4.0 | 1.74 | 436 |
| `ssm_out` | 48 | 2.8 | 0.85 | 299 |
| `attn_gate` | 48 | 2.7 | 0.85 | 317 |
| `attn_q` | 16 | 1.6 | 0.57 | 357 |
| `output` (head) | 1 | 1.5 | 1.04 | 682 |
| `attn_output`, `attn_k`, `attn_v` | 48 | 1.8 | 0.39 | about 300 |
| `ssm_alpha`, `ssm_beta` (F32, 48 rows each) | 96 | 2.1 | 0.02 | 6 |

- The drained matvecs sum to 42.2 ms for 14.72 GiB, 375 GB/s against a 757 GB/s stream; inside the step they
  overlap to about 36 ms. The 96 alpha and beta dispatches take 21 µs each for 0.02 GiB, so 2.0 ms of a 66.6 ms
  step is the fixed cost of two small dispatches per GDN layer; one dispatch for both matrices is the fusion.
- One row per simdgroup, forced for this hidden size, is slower: 67.9 against 66.6 ms per step at 32K (five steps
  each), `ffn_gate` and `ffn_up` at 365 against 391 GB/s, with the logits byte-identical over 63 steps. The
  two-row kernel stays.

### Verification

```bash
cd ~/.borg/worktrees.noindex/lunatic-local/m2-ultra-herbs   # branch perf/m2-ultra-gemv
LUNATIC_KQ_CHECK=1 KQ2_SPEC7=1 KQ2_NB=16 KQ2_REF_ENGINE=stock.metal \
  ./kq3 engine:crates/vk/metal_shaders/gemv_kq.metal 9216 128        # "0 of 9216 rows differ"
cargo test --release --locked --features metal -p model --test all_models_23_quants
./perf_graph --model Qwen3.5-9B-Q4_K_M.gguf --pp 512 --n-gen 48
```

### Executable memory

- **A runtime branch inside the block costs the two-row kernel its whole gain.** The same fast block selected at run time (a threadgroup-size check, with the stock block compiled beside it) ran 41.1 µs against 38.8 µs stock; selected at compile time it runs 34.2 µs. Select the block with a constant the caller declares.
- **The scale table costs one-row kernels as much residency as it saves.** With one row per simdgroup the table made K 2560 0.5 percent slower and is built only for the two-row tile.
- **The table needs threadgroup memory beside the staged activations.** It adds 2 to 4 KiB to the 6 to 10 KiB of staged activations; keep three threadgroups per core.
- **The pair conversions gain nothing on short rows.** With one row per simdgroup and 1024 columns they were 0 to 8 percent slower across 256 to 8192 rows, so rows of at most five blocks keep the stock block.
- **Check a token time against its byte floor before reporting it.** An earlier version of this note and of the pull request reported the 9B at 4.9 ms per token, 16.7 percent faster. The script that read `perf_graph`'s output kept only the last digits of `15.9` (`grep -o` followed by a greedy substitution), and 4.9 ms for 5.66 GB on a 757 GB/s machine is impossible. The raw `perf_graph` lines and `--breakdown` gave the corrected 15.9 to 14.9 ms.
- **Half-width threadgroups are slower, not faster.** The K-quant matvec with 128-thread threadgroups (half as many rows per group, twice as many groups of half the length; `rows_per_group = warps × rows per simdgroup`) decoded the 4B 20.9 percent slower (9.66 to 11.68 ms per token) and the 9B 11.6 percent slower (14.97 to 16.71), slower in every pair of four, with the same greedy text. The gain from #421 (one row per simdgroup) does not continue: the activation staging is shared by fewer rows per group and costs more per row.
- **The drain is a cost per dependent dispatch, not a tail.** Halving the threadgroup length did not shorten it: at 436 dispatches and 1.87 ms it is about 4.3 µs per dispatch, the same order as the dependent-dispatch cost Qween measured on this chip. Fewer dependent dispatches is the lever, which is the small-kernel fusion work.
- **Two-row and one-row kernels behave differently.** The one-row kernel reads 623 GB/s from the system cache where the two-row kernel reads 344, and changes that help one can hurt the other. Measure both.

---

## Issue: The 27B's prefill would be a third faster with 16-bit weight copies, but the copy path is not reliable at that width — Rejected (scratch)

**First spotted:** 2027-01-02 on fork main `d3a4629e`, Qwen3.8-27B Q4_K_M (`e00082f7…3e520`), the frozen 32,000-token
prompt in 4,096-token chunks. [Receipts](receipts/plan-003/trials/m2-2027-01-02/prefill-f16-copies/README.md).

### Symptom

The 27B (hidden size 5,120) keeps the quantized prefill multiplies, which dequantize every weight tile for every
64-token tile. With the copies forced on, prefill of 4,096 tokens takes 12.6 s against 19.7 s, of 16,384 tokens 60.1 s
against 88.5 s, of 19,712 tokens 75.9 s against 110.0 s and of 28,672 tokens 110 to 123 s against 172.5 s.

### Root cause: two findings

- The speed is real and the arithmetic is exact where the copy path is deterministic: logits byte-identical at
  4,096 (3 pairs), 16,384 (2), 19,712 (1) and 28,672 tokens (3 of 4 pairs).
- At 5,120-wide matrices the copy path sometimes ends in a different state: one 28,672-token run gave cosine 0.999423
  against the stock result, another 0.880768 with a different top-1 token, and two 24,576-token runs differ from each
  other (cosine 0.997391), while the stock build repeats byte for byte at 28,672. The default scope is sound on this
  chip: Qwen3.5-4B with and without copies is byte-identical at 8,192 and 28,672 tokens.
- Not found. Hypotheses only: a dependency the copy path does not enforce at this width, or a tile or
  scratch-size case in the wide multiply that only these shapes reach.

### Fix

None. The width stays excluded (`f16_weight_copies` returns false above 2,560). Until the cause is found, do not
open the copies for hidden sizes above 2,560 on any chip.

## Issue: Drain and small kernels are 40 percent of a 4B token — Active

**First spotted:** 2026-12-31
**Status:** Active. Measured; no change yet.

### Summary

Of the 9.44 ms 4B token, 1.87 ms is the drain before a dependent dispatch and 1.87 ms is small kernels. The weight matvecs, already memory-bound with one row per simdgroup, are 5.76 ms against a 3.60 ms floor.

### Symptom

```text
4B recorded 9.44 ms/token | matvecs 5.76 ms (gpu) | drain at barriers 1.87 ms | small kernels 1.87 ms
```

### Root cause

TBD in part. A single-threadgroup norm over 2560 floats (`op 23`) costs 30 µs per dispatch here against 13.4 µs on an M5 Ultra, and 48 of the 249 matvec dispatches are the tiny `ssm_alpha` and `ssm_beta` projections (32 threadgroups, about 19 µs each drained).

### Related work

- The M6 lane's small-kernel fusion covers the same dispatch classes on another chip.

### Executable memory

- **The unrolled norm path is within noise in the engine on this chip.** The `add_rms_norm_quant_fixed` path from `perf/decode-roofline-01a2` gave 9.32 against 9.26 ms for the 4B, faster in 4 of 6 pairs, with identical text.

[Back to the notes index](README.md)

## Decode at long context: the attention over the context is most of a token

**First spotted:** 2027-01-01
**Status:** Measured on PR 462's branch (`d691d95a`), which is opt-in (`LUNATIC_ATTN_STAGE=4`).

### Symptom

A decode token of Qwen3.5-4B costs 9.5 ms at 100 tokens of context and 61.8 ms at 16,384 on this chip. The difference is the fused decode attention's walk over the context: one dependent key load, dot, warp reduction, softmax update and value load per position.

```text
position 16384: step plain 61.772 ms, staged 15.653 ms; matvecs only plain 5.882 ms; logits identical after every step
```

### Method

The pull request's test `qwen35_decode_position` (two graphs of the same weights prefilled from scratch to each position; the recorded step of each timed; 16 greedy steps with the logits compared after each), run with `QWEN35_TEST_POSITIONS=512,2048,8192` and again with `16384,32768`, `QWEN35_TEST_STAGE=4`.

| Context | Plain step | Staged step | Ratio |
| ---: | ---: | ---: | ---: |
| 2,048 | 16.8 ms | 9.9 ms | 1.69 |
| 8,192 | 36.6 ms | 12.4 ms | 2.95 |
| 16,384 | 61.8 ms | 15.7 ms | 3.95 |
| 32,768 | 114.1 ms | 22.9 ms | 4.99 |

### Reading

- The staged loop keeps the plain loop's dot and its order of updates, and the logits were identical after every one of the 16 steps at every position.
- At 16,384 the plain step spends 52 ms of 61.8 in the attention over the context; at 32,768, 105 of 114. The staged loop leaves about 6 and 13 ms of it.
- In tokens a second: 8.8 becomes 43.7 at 32,768; 16.2 becomes 63.9 at 16,384.
- Through the server (same build `a8d0456c9f624ac2`, a 16,000-token prompt at a 32,768 context, two output tokens): the first token takes 27.74 s either way; the second takes about 137 ms plain and about 34 ms staged.
- **What is left at 32,768:** the staged step still spends about 13 ms in the attention over the context. Reading the keys and values of the eight attention layers at that length is 1.07 GB, 1.4 ms at 757 GB/s, so the loop is bound by its dependent loads and warp reductions, not by reading. Splitting the context over more warps or threadgroups would need its partial sums merged, which changes the order of the softmax sums and so the bits of the result.

## Other families on this chip, stock build, default context

| Model | Dispatches a token | Decode | Prefill of 512 tokens |
| --- | ---: | ---: | ---: |
| Hy-MT3-1.8B Q4_K_M | 388 | 5.30 ms (188.8 tokens a second) | 2,559 tokens a second |
| Qwen3.5-0.8B Q4_K_M | 328 | 4.49 ms (222.8 tokens a second) | 5,274 tokens a second |
| Qwen3.5-4B Q4_K_M | 436 | 9.4 ms | 1,184 tokens a second |

## Two more forms of the long-context decode attention, neither kept (scratch)

Both on PR 462's staged loop for the fused gated decode attention (op 3), measured with two graphs of the same weights prefilled to the same tokens and timed step by step; logits compared after each of 16 greedy steps.

**The paired-head threadgroup** (one threadgroup serves the two or the four query heads of a key-value head and reads each key and value row once for all of them; `paired_decode_block.metal`):

| Context | One head a threadgroup | Two heads | Four heads | Logits |
| ---: | ---: | ---: | ---: | --- |
| 2,048 | 9.83 ms | 11.03 ms | 12.28 ms | identical after every step |
| 16,384 | 15.67 ms | 16.65 ms | 30.82 ms | identical after every step |

- It is exact and slower: with fewer threadgroups fewer warps are in flight, and the rows that four threadgroups read again come from the cache, so those reads were not the cost. The M2 Air lane had the same result on its chip.

**The context split over sixteen warps** (a threadgroup of 512 threads; sixteen partials merged where the stock loop merges eight, so the outputs are not identical; `attn-split16.patch`):

| Context | Eight warps | Sixteen warps (two runs) | Largest logit difference | Greedy token changes in 16 steps |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 9.89 ms | 9.86 and 11.37 ms | 0.29 | 0 |
| 16,384 | 15.64 ms | 13.92 and 16.91 ms | 0.18 | 0 |
| 32,768 | 22.23 ms | 18.66 and 18.64 ms | 0.16 | 0 |

- **Rejected:** 16 percent less at 32,768 tokens, none at 16,384, for outputs that differ.
- **Where this leaves long-context decode on this chip:** PR 462's staged loop is the lever (4.99 times at 32,768 tokens); neither an exact nor an order-changing reorganisation of the loop beyond it paid.

## Qwen4-35B-A3B decode on this chip: a quarter of the weight-read bound

**First spotted:** 2027-01-01
**Status:** Measured through the server and split by duplicated dispatch classes; no change built.

- **Row:** UD-IQ4_XS with its Engram table mapped zero-copy, served at an 8,192-token context, greedy, a 190-token reply twice: 92 and 96 tokens a second after the first token (about 10.7 ms a token); the first token 0.21 s on a cold graph and 0.007 s on a warm one. Qwen3.5-4B Q4_K_M in the same run: 103 tokens a second.
- **The bound:** about 3.5 billion of the model's weights take part in a token, 8.6 percent of the 20.5 GB trunk shard (about 1.8 GB) plus the rows of the 11.5 GB table; at 757 GB/s that is 2.4 to 2.6 ms a token, 385 to 400 tokens a second. The model decodes at about a quarter of it.
- **The cost split** (plan lead approved; a scratch hook in the engine's step recording, `qwen4_gpu.rs`, that lists the classes of a recorded step, duplicates one class, or keeps and drops classes; `QWEN4_BREAKDOWN`). A token is 1,066 dispatches. Duplicating a class in the recorded step keeps the data flow intact, and the step's extra time is the class's cost (190-token reply, two runs each; `qwen4-dup.txt`):

| Class | Dispatches a token | ms a token |
| --- | ---: | ---: |
| Routed experts, gate-up multiplies (`mm_moe_gu`) | 80 | 0.87 |
| Routed experts, down multiplies (`mm_moe_dn`) | 40 | 0.97 |
| Dense and attention matvecs (`kq_dense`) | 110 | 1.11 |
| Mixture-of-experts scatter and combine (`moe_ops`) | 120 | 0.96 |
| Unclassified (`other`; most likely the Engram table's row reads and gathers) | 80 | 0.99 |
| Hyper-connection operations (`hc_ops`) | 200 | 0.31 |
| Shared expert (`mm_dense_shexp`) | 80 | 0.29 (one noisy run) |
| Gated-delta projections (`mm_dense_gdn`) | 70 | 0.24 |
| Small operations (`misc_ops`) | 150 | 0.10 |
| Hyper-connection multiplies (`mm_dense_hc`) | 82 | 0.01 |
| Router, the rest | 154 | within noise |

- **Where the 10.8 ms go:** the classes sum to 5.7 ms; the other 5.1 ms is 4.8 µs for each of the 1,066 dispatches, the time between dependent dispatches on this chip (the Qwen3.5-4B graph shows 4.3 µs over 436 dispatches). The expert weight reads are 1.84 ms against a bound of about 2.5 ms for every read.
- **The lever is the number of dispatches.** The hyper-connection operations, the small operations and the hyper-connection multiplies are 432 dispatches for 0.42 ms of work; fused into fewer kernels they would save about 1.8 ms a token (17 percent) with the same arithmetic, and the same fusion serves the Qwen3.5 graph. Leaving a class out instead of duplicating it is not a measurement here: the classes that feed the router change which experts the token activates, and a step with a class left out ran slower than the whole step.
- **What the small dispatches are** (the hook's list of op codes in the step): per layer the hyper-connection chain is two `HC_LO_SILU_Q`, two `HC_GATE_MIX_Q` and one `HC_COMBINE_NORM_Q` (200 dispatches a token); in the thirty gated-delta layers one `GDN_CONV_SILU`, one `GDN_QK_NORM_GB` and one `GDN_NORM_GATE_Q` each (90); in every layer two `SWIGLU_Q` and, around the experts, `MOE_SHEXP_COMBINE` and `MOE_COMBINE_NORM_Q` (160); plus the router (40), two unclassified codes and the two table operations. Each does about 1.5 µs of work and waits about 4.8 µs.
- **The order of a layer's dispatches** (the hook's list of the first seventy of the token; a gated-delta layer): the up-mix matvec, `HC_LO_SILU_Q`, the projection matvec, `HC_GATE_MIX_Q`, the gated-delta chain (projection matvec, `GDN_CONV_SILU`, `GDN_QK_NORM_GB`, the state step, `GDN_NORM_GATE_Q`, the output matvec), `HC_COMBINE_NORM_Q`; then the same three hyper-connection steps around the mixture of experts (up-mix matvec, `HC_LO_SILU_Q`, the gate-up matvec, `HC_GATE_MIX_Q`, the shared expert and the router, the experts' gate-up, `SWIGLU_Q`, their down multiply, the combine). A sparse-attention layer puts the indexer's matvecs, two copies, the indexer's three small kernels and the sparse attention in the place of the gated-delta chain.
- **Most small dispatches stand alone between matvecs.** Each of the three hyper-connection operations sits between two matvecs, and the activation and combine steps sit between expert matvecs: about 280 of the 432 small dispatches. Fusing one of them means a matvec with the small operation as its epilogue, and these operations mix four whole residual streams across the full row width, which a matvec's threadgroups cannot do without a sync across threadgroups; the fused up-mix kernel the graph already has for 16-bit weights is disabled in exact mode for that reason. So the earlier estimate here (1.8 ms, 17 percent, by fusing 432 dispatches) was an overcount.
- **The consecutive runs that can be fused exactly:** in each of the thirty gated-delta layers the convolution, the query-key norm, the state step and the gated norm run back to back, 120 dispatches a token; one kernel for the four saves about 90 dispatches, 0.43 ms, 4 percent of the token (the first two already have a fused kernel for the multi-row verify path that a single-token path could reuse: 30 dispatches, 0.14 ms). In each of the ten sparse-attention layers the indexer's three small kernels run back to back: about 20 dispatches, 0.1 ms.
- **Reading:** the dispatch overhead is structural to this graph on this chip (1,066 dependent dispatches at 4.8 µs); the exact fusion work available is a few percent, in two or three kernel projects on the state recurrence and the indexer. Reported to the plan lead before any kernel was built; the plan lead ruled that the fusion is not built now and the lane stays on queue checks (Borg room, 2027-01-01 05:03).
- **Not built:** the measuring hook only (`qwen4-breakdown-hook.patch`), pending the plan lead's release of a scratch build.

## The PR 443 pattern on the Q6_K matvec: exact and slower (scratch, rejected)

**First spotted:** 2027-01-01
**Status:** Measured once in the engine on both Qwen3.5 models; reverted.

PR 443 converts two Q4_K weights per conversion from 16-bit lanes and tables the block scales for the two-row tile. A Q6_K weight is signed: the kernel keeps it as a signed byte holding four times the weight (the packed bits exclusive-or 128), so a 16-bit lane form has to sign-extend every lane after the exclusive-or, which is about three times the integer work of the byte unpacking it replaces.

| Model | Stock | Two weights per 16-bit conversion | Pairs faster | Greedy text |
| --- | ---: | ---: | ---: | --- |
| Qwen3.5-9B Q4_K_M | 14.92 ms a token | 15.72 ms (+5.4%) | 1 of 8 | identical |
| Qwen3.5-4B Q4_K_M | 9.15 ms a token | 9.52 ms (+4.0%) | 1 of 8 | identical |

- **Exact and slower:** the form gives the same text and costs more; the sign extension is the whole difference from the Q4_K case.
- **The scale table does not transfer:** in the Q6_K block the eight lanes of a half read different sub-block scales; the one value they share is the block's own scale, one half load and one multiply a lane.
- **The multi-row verify block is a separate item:** speculative decoding alone runs it, the standalone bench measures single-row shapes, and an engine gate needs a drafter.
- Receipts: `kq6-lane-pairs.patch` (the shader change that was measured).

## PR 471's Q5_K decode matvec on this chip

PR 471 (head `1e8a685c`, `perf/m4-qwen35-kq-matvec`) speeds up the Q5_K decode matvec. Two builds alternating on Qwen3.5-9B Q5_K_M (`unsloth/Qwen3.5-9B-GGUF`), the stock graph's default decode timing:

| Build | Decode | Pairs faster | Greedy text | Prefill of 512 tokens |
| --- | ---: | ---: | --- | ---: |
| Stock `42d14e94` | 16.985 ms a token (58.9 tokens a second) | | identical | 609.4 tokens a second |
| PR 471 `1e8a685c` | 15.520 ms (64.4 tokens a second) | 8 of 8 | | 609.1 |

- **9.4 percent more tokens a second**, outputs unchanged. The Q4_K_M 9B decodes at 14.9 ms a token here, so Q5_K remains the slower choice on this chip by about 4 percent after the PR (14 percent before).
- Receipts: `runs/pr471` (`ab.txt`, the two prefill runs).


## The 27B decode step at 32K on this chip: where the 68 ms go (2027-01-02)

Qwen3.8-27B Q4_K_M at position 32,000, stage 4, split off, `q35_step_profile` with `Q35_SWEEP=1` (867 dispatches a
step; [receipt](receipts/plan-003/trials/m2-2027-01-02/decode-step-sweep-32k.json)):

| Part | ms | Share |
| --- | ---: | ---: |
| Fused gated decode attention over the context, 16 dispatches | 26.0 | 38% |
| Weight matvecs drained on their own | 42.2 | |
| Weight matvecs, alpha and beta, argmax and other kernels, by subtraction | about 41.8 | 62% |

The attention reads 2.1 GB of keys and values per token, 2.8 ms at this chip's 757 GB/s if each byte were read once,
so it runs at about nine times that. Measured end to end from one saved 32K state
([receipt](receipts/plan-003/trials/m2-2027-01-02/README.md)), the forced split path with three query heads per warp
and 32 splits (`LUNATIC_ATTN_SPLIT=32`, the M5 diagnostic kernel, `P003_SPLIT=1` to allow the split path on this
chip) takes 48.7 ms of GPU time per step against 66.6 ms for the fused stage-8 attention: 17.9 ms less, 1.37 times faster,
with logits bit-identical to the split path with one head per warp. All runs produced the same 63 top-1 tokens, the
first 16 of them equal to the reference tokens. The fused and split kernels reduce in a different order and their
logits differ (cosine 0.998141), so this is a candidate for a separate default, not a parity-preserving swap. In the isolated harness three heads per warp is fastest at 32 splits
(3.80 ms); one head per warp takes 7.47 ms and six heads 15.30 ms at the same split count
([receipt](receipts/plan-003/trials/m2-2027-01-02/kv-split-count-sweep-m2.jsonl)).
Through the server itself, with a 34,540-token coding prompt at a 49,152-token context and prompt-lookup
speculation on, the same kernel decodes 14 percent faster after the prompt (14.0 against 12.2 tokens a second) and
17 percent faster on the cached follow-up (19.2 against 16.4), with first-token latency unchanged
([receipt](receipts/plan-003/trials/m2-2027-01-02/README.md)).

## Issue: A long prompt's prefill is not always repeatable — Active

**First measured:** 2027-01-02 on fork main `d3a4629e` for [Plan 003](../Plans/003-prism-bonsai-25-metal-plan.md), with
Qwen3.8-27B Q4_K_M (`e00082f7…3e520`) and a frozen 32,000-token prompt, 4,096-token chunks, 4,096-token scratch state
compared byte for byte. [Receipts](receipts/plan-003/trials/m2-2027-01-02/README.md).

### Symptom

Two independent processes that prefill the same 32,000 tokens end in slightly different states: prefix logits cosine
0.999982, cached logits cosine 0.999992, captured activations cosine 0.99982 to 0.99994, with 128 of 128 greedy tokens
identical.

### Method

Scratch functions in `gpu.rs` saved one graph's live state (recurrent, conv and every KV plane) so the same bytes could
be compared, and fed the same state to graphs that differ only in the fused-attention stage.

### Root cause: TBD

- Decode from one saved state is exact: stages 0, 4, 8 and a stage-0 control give 0 differing logit entries over 63
  teacher-forced steps. The decode schedule is not the source.
- Prefill of the same ids repeats byte for byte at 4,096, 16,384, 18,432 (4 + 2,048), 19,712 (4 + 3,328) and 28,672
  (7 full chunks) tokens, across graphs and, at 4,096 and 16,384, processes.
- It does not repeat at 27,904 (6 + 3,328) or 32,000 (7 + 3,328): a GDN layer's recurrent and conv state and an
  attention layer's K differ. The first differing K byte is at position 20,480 for 27,904, a boundary after five full
  chunks, and at 28,672 for 32,000, the first position of the partial chunk. Both cases have a partial tail at a high
  position, and the same tail at 16,384 repeats, but the trigger is not established; the first differing byte in
  plane-major storage need not be the earliest token chronologically.

### Fix

None yet. Until the cause is found, compare long-prompt runs on this chip by cosine and generated tokens, not byte
identity. Hypotheses not yet tested: a kernel that depends on absolute position or on a scratch buffer sized from
the position, a 16-bit position or offset intermediate, and a race that appears only at some workload shapes.

## Ternary (PTQ1_0) projections on this chip: table lookups do not pay, the float pipe is the floor (scratch)

**First measured:** 2027-01-02, for [Plan 003](../Plans/003-prism-bonsai-25-metal-plan.md) on PrismML Ternary
Bonsai 2.5 27B (`PTQ1_0`: 28 bytes per 128 weights; five base-3 trits per byte). Isolated Metal kernels in
scratch, real checkpoint bytes, GPU time per dispatch of at least 256 MiB, the [receipts](receipts/plan-003/trials/m2-2027-01-02/README.md).

### What a weight byte costs

| Kernel form | Rate | Reading |
| --- | ---: | --- |
| Coalesced word per lane, trivial work per word | 520 to 665 GB/s | The stream itself is fine in row-major and tiled layouts. |
| One lane per row, scalar loads | 72 GB/s | Each 4-byte load pulls a 32-byte sector that is not reused. |
| One table read per weight byte (table shared by every lane) | 86 to 139 GB/s | About 40 ns per read, unhidden, even with half tables or threadgroup memory. |
| Same loads, no table read | 331 to 425 GB/s | The gap is the table read, not the stream. |
| Same loads, byte arrays indexed inside unrolled loops | 120 to 167 GB/s | Write the four byte extractions out by hand; the array form is three times slower. |

### Calibration and reading

- Scalar reads from a 1 KB table: 1.5 trillion a second. FP32 FMA in a latency-bound loop: 3.5 trillion a
  second; `half2` FMA: 6.7 trillion. A hot table read therefore costs about 15 FP32 operations, and a table
  that is not resident in the core's cache costs far more.
- The float-only form of a ternary dot costs about 16 FP32 operations per weight byte: one conversion, five
  multiply-and-floor pairs, five fused multiply-adds. At this chip's FP32 rate that is about 18 ms for the
  401 projections of the 27B model, which is what the Prism kernel measures here (19.27 ms). No decode
  kernel choice on this chip makes the 27B ternary projections much cheaper than that.
- The first form of a float-only kernel that staged coefficients in threadgroup memory and synchronized
  every 32 words ran at 96 GB/s on the M4 Max: a synchronization every 128 bytes per warp costs more than the
  arithmetic it saves. Stage over hundreds of words, or keep coefficients in registers per byte-owning lane
  as the Prism kernel does.

### Codec notes that produced wrong answers until fixed

- Digit `n` of byte `b` is `(((b * 3^n) mod 256) * 3) >> 8`; the trit is digit minus one. Element `m + 16n`
  of a block carries digit `n` of byte `m`; for the two tail bytes, element `120 + h + 2m` carries digit `m`
  and digit four is zero.
- A slot table that sums `digit * x` must subtract the slot's activations once per byte; the per-block form
  subtracts the block's activation sum, scaled by the block scale, once. A kernel and an oracle that both
  omit it agree with each other and are wrong; check one row against an independent signed oracle.
- With `g_k = floor(3^k b / 256)`: digit `n` equals `g_{n+1} - 3 g_n`, so the trit-weighted sum of a byte's
  five activations is `sum_{k=1..4} g_k (y_{k-1} - 3 y_k) + g_5 y_4 - sum y`. The index order matters.
