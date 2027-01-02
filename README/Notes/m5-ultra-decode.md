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
- `S = clamp(ceil((pos+1)/chunk), 1, S_MAX)` with `chunk = 512` and
  `S_MAX = 32`. `attn_split_for` then enforces that every split, including the
  remainder split, has at least eight positions (one per warp): if the
  candidate cannot satisfy that it is reduced, and counts below eight map to
  the fused schedule. This avoids empty/idle-warp partials, which were wrong
  in the recorded-command path. `LUNATIC_ATTN_SPLIT_CHUNK`,
  `LUNATIC_ATTN_SPLIT` (force 1..S_MAX) and `LUNATIC_ATTN_SPLIT=0` (stock
  fused only) are the A/B controls.
- `pos_buf` is `[pos, split_count, 0, 0]`. The split count is dynamic per
  token, so a 32K prompt does not pay the 100K split count.
- Scratch is `n_heads * S_MAX * 8 * (2 + 2*KV_STRIDE) * 4` bytes, about
  4 MiB at S_MAX=32 for the 4B. The prefix-bank budget is the
  separate `history_bank_budget` fix (`min(free/3, 8 GiB)`), cherry-picked
  from `cf50efd7`.

### Fast-step A/B (GPU ms, median of 3)

`Q35_MODEL=... Q35_QSC=... Q35_POS=N [LUNATIC_ATTN_SPLIT=0|N] cargo test
--release --locked --features metal -p model --test q35_step_profile -- --ignored --nocapture`

| position | stock fused | split (S) |
| ---: | ---: | ---: |
| 2,048 | 9.96-9.98 | 5.8-6.0 (auto S=8) |
| 8,192 | 11.98-12.44 | 6.8 (auto S=16) |
| 32,768 | 85.4-85.7 | 9.24 (auto S=32) |
| 65,536 | 165.7-165.8 | 12.39 (auto S=32) |
| 102,400 | 256.0-256.2 | 15.89 (auto S=32) |

32K improves 8.2x, 64K 13.4x and 100K 16.1x. The other dense Qwen3.5 sizes
share head_dim 256, so the same schedule applies:

| model | 32K stock -> split | 100K stock -> split |
| --- | ---: | ---: |
| Qwen3.5-0.8B-Q4_K_M | 63.9 -> 9.7 ms | 195.9 -> 9.3 ms |
| Qwen3.5-9B-Q4_K_M | 88.4 -> 11.9 ms | 259.5 -> 18.5 ms |

At pos=50 the auto policy is S=1 and uses the stock fused command, so there
is no short-context split overhead; the fast harness's short rows are
clock/warm-up sensitive, so they are not quoted as a regression number.

### Correctness boundary

- S=1 is the stock fused command buffer, bit-identical by construction.
- S>1 changes the FP32 reduction tree: each split computes its own online
  softmax and the reduce combines them. This is exact attention over the
  full KV, but it is not bitwise equal to the stock 8-warp accumulation.
  `LUNATIC_ATTN_SPLIT=0` is the stock escape hatch.
- The split policy keeps at least eight positions per split, including the
  remainder split. Forced-S edge cases that previously read empty/idle
  partials now match stock. `attn_split.metal` also clamps the reduce to
  non-empty splits and zeroes `l` on the early-out.
- Greedy parity (`q35_split_parity`, two engines, real prefill KV): auto
  policy is identical for 8 generated tokens at N=100, 1000, 2048 and
  32768 on the 4B, and at N=1000 on the 0.8B and 9B. Forced
  S=4/8/15/16 at N=100, and S=4/8/12/15/16 at N=1000/2048, are also
  identical.
- Frozen long-prompt parity: a prefix tokenized from `AGENTS.md +
  README.md + docs/BENCHMARKS.md + the split sources` gives 0/32
  teacher-forced next-token mismatches and 32/32 free-running greedy tokens
  identical between stock and split at both 32K and 64K tokens. These are
  exact-match checks on that frozen prefix, not a proof of bitwise equality
  at every position.

### Server rows

`serve --ctx 131072 --no-draft --no-mmproj --sidecar memory`, unique-token
32K/64K prompts, 128 greedy tokens, `LUNATIC_NO_BURST=1` (the prompt n-gram
index is disabled so prompt-lookup cannot change the decode rate):

| context | stock decode | split decode | cold TTFT | peak RSS |
| ---: | ---: | ---: | ---: | ---: |
| 32K | 11.49 tok/s | 90.17 tok/s | 48.2 s | 7.7 GB |
| 64K | 5.80 tok/s | 44.45 tok/s | 178.4 s | 7.7 GB |

These are real-KV server rows with the unique-suffix prompt. The fast-step
table above zeroes the KV cache, which is useful for tuning but optimistic at
long context; the server rows are the honest decode number. Prompt-lookup
(`ShadowBurstDrafter`) is disabled with `LUNATIC_NO_BURST=1` on both arms so
the prompt cannot change the decode rate.

Prefix reuse at 38K (`prefix_probe.py`, actual assistant text appended):
cold prompt 64.66 s, follow-up 0.86 s with 38,187 cached tokens, third turn
0.55 s with 38,235 cached tokens.

### Verification

```bash
# Fast-step timing, stock vs split, at arbitrary positions
Q35_MODEL=/path/Qwen3.5-4B-Q4_K_M.gguf Q35_QSC=/path/Qwen3.5-4B-Q4_K_M.qsc \
Q35_POS=32768 LUNATIC_ATTN_SPLIT=0 \
  cargo test --release --locked --features metal -p model --test q35_step_profile -- --ignored --nocapture

# Pure split-policy and prefix-budget tests
cargo test --release --locked --features metal -p model --lib attn_split_for -- --nocapture
cargo test --release --locked --features metal -p model --lib history_bank_budget -- --nocapture

# Frozen long-prompt parity (real tokenized text, auto policy)
Q35_AUTO=1 Q35_TEXT_FILE=/tmp/frozen-m5-prompt.txt Q35_TEACHER=1 \
Q35_MODEL=/path/Qwen3.5-4B-Q4_K_M.gguf Q35_QSC=/path/Qwen3.5-4B-Q4_K_M.qsc \
Q35_N=32768 Q35_NEW=32 \
  cargo test --release --locked --features metal -p model --test q35_split_parity -- --ignored --nocapture

# Same check at 64K
Q35_AUTO=1 Q35_TEXT_FILE=/tmp/frozen-m5-prompt.txt Q35_TEACHER=1 \
Q35_MODEL=/path/Qwen3.5-4B-Q4_K_M.gguf Q35_QSC=/path/Qwen3.5-4B-Q4_K_M.qsc \
Q35_N=65536 Q35_NEW=32 \
  cargo test --release --locked --features metal -p model --test q35_split_parity -- --ignored --nocapture

# Server rows (TTFT, decode tok/s, RSS) at 32K/64K/100K, random non-repetitive prompt
LUNATIC_NO_BURST=1 python3 scripts/m5_longctx_bench.py \
  --families qwen35-4b --targets 32768,65536,102400 \
  --random-prompt --max-tokens 128 --out /tmp/m5-longctx.json
```

### Open

- 0.8B/9B server rows and a 100K no-burst server row with the split default
  (fast-step and N=1000 parity coverage already pass).
- Longer free-running greedy comparisons at 32K+ and task-level coding
  outcomes. S>1 changes FP32 reduction order; the frozen 32K check is a
  smoke test, not a bit-exactness proof.
- Prefill attention is still O(n^2), but it no longer has to run on the
  sustained `simdgroup_matrix` path: the Apple10+ NAX prefill kernel below
  avoids the M5 Ultra's collapsed work state. The `prefill-attention` lane in
  `lunatic-local-affidavit-saffron` owns the remaining prefill-tile questions.
- Extend the same treatment to MTP/DFlash verify only after measuring its
  long-context share; verify uses a different attention path.

### NAX prefill attention (Apple10+, `LUNATIC_ATTN_NAX=1`)

Follow-up to the decode work: Qwen3.5 prefill has a separate M5 problem. The
stock `attn.metal` prefill path reaches a sustained ~620 ms per eight
512-token-after-15,872-key dispatches in the drained probe, while the NAX
kernel holds ~94 ms (6.6x). The NAX path uses the same `qsa/attention` layouts
as stock but runs QK and PV as Metal 4 `matmul2d` tiles with the M=32,N=8,K=256
and M=32,N=32,K=32 shapes that the decision kernel already sustains. It does
not change the KV format, the model weights, or the FP32 accumulation. The
current kernel stages only Q/softmax state in threadgroup memory: K and V are
read as strided device tensors, so a K/V tile is read once per 32 queries
instead of once per 16. That halves K/V traffic and removes the explicit K/V
staging barrier from the prior 16-row kernel.

The `GpuPrefill` integration (the path `Qwen35MetalEngine` uses) picks the NAX
pipe only for regular `ATTEND_PREFILL`, `head_dim=256`, non-Hunyuan, and
`gpu.apple_family() >= 10`; segmented/decision prefills, relocated rows and
speculative verification stay on the stock pipe. It is **default on the
measured Apple M5 Ultra and Qwen3.5-0.8B shape only** (`n_embd=1024`, 8 query /
2 KV heads). `LUNATIC_ATTN_NAX=0` is the stock escape hatch;
`LUNATIC_ATTN_NAX=1` opts other Apple10+ devices and other `head_dim=256`
Qwen3.5 shapes in (pre-Apple10 hardware cannot construct the NAX pipe). The
4B shape is opt-in only: it had exact free-running matches on the fork base,
but after syncing upstream/main's Q5_K decode matvec change (#471), the frozen
32K gate has 32/64 free-running mismatches (teacher-forced 0/64) despite
identical prefill argmax. Do not default it again until it passes the same
frozen gate on the current tree. Qwen35Gpu's QSA prefill has a separate
experimental `LUNATIC_QSA_NAX=1` pipe with the same 16-row query tile and a
stock fallback for segmented calls; it remains opt-in and is not enabled for
Q8 KV. An exploratory 35B MoE Q8-KV server A/B was timing-neutral (13.28 s
stock vs 13.18 s NAX at 32K), so it is not used for production claims.

Real-KV server rows (`Q4_K_M`, `--ctx 131072`, no draft/mmproj):

| model / prompt | stock cold TTFT | NAX cold TTFT | decode | cold text |
| --- | ---: | ---: | ---: | --- |
| 0.8B, 32K filler, 16 tokens | 16.95 s | 3.04 s | 205-208 tok/s | identical |
| 4B, 32K synthetic, 32 tokens | 47.64 s | 9.00 s | 105.7 tok/s | identical |
| 4B, 64K synthetic, 32 tokens | 178.75 s | 23.21 s | 43.8 tok/s | identical through 32 tokens |
| 4B, 90,467-token `AGENTS.md`, 512 tokens | 326.34 s | 37.82 s | — | identical |
| 0.8B, 64K filler, 512 tokens | not rerun | 8.18 s | 54.8 tok/s | NAX-only row |
| 4B, 90K filler, 512 tokens | not rerun | 38.08 s | 41.7 tok/s | NAX-only row |
| 4B, 100K synthetic, 32 tokens | not rerun | 46.80 s | 33.6 tok/s | NAX-only row |

The NAX-only rows are current-kernel timings without a stock A/B. The 32K
0.8B/4B rows and the full 90K `AGENTS.md` row are same-session A/B runs whose
generated text matches for every token. The 4B 64K server row matches stock
through 32 tokens; the separate 512-token repeated-text caveat is below.

Frozen real-text parity (`q35_prefill_nax_parity`, `AGENTS.md` tokenized to
32K): prefill logits `cos=0.999997052`, `max_abs=0.042427`,
`mean_abs=0.007163`, identical argmax; 0/64 teacher-forced next-token
mismatches and 0/64 free-running greedy mismatches on the fork base. On the
synced upstream tree the 0.8B shape still passes 0/64 free-running at 32K
(`cos=0.999993004`, `max_abs=0.052256`, identical argmax). The same upstream
tree's 4B result is `cos=0.999995891`, `max_abs=0.031878`, identical argmax,
0/64 teacher-forced and **32/64 free-running mismatches**, so 4B is opt-in
until re-qualified. The 0.8B shape also passes 512 free-running tokens with
0/512 mismatches at 32K (`cos=0.999997295`, `max_abs=0.056871`) and at 64K
(`cos=0.999995817`, `max_abs=0.064401`) on the fork base. The full
90,467-token `AGENTS.md` prompt is a separate free-running 512-token check:
the complete generated text is identical between stock and NAX.

At 64K the frozen 4B prompt is `AGENTS.md` repeated to exactly 65,536 tokens.
The 32-row kernel has `cos=0.999994103`, `max_abs=0.035728`, identical argmax,
and 0/512 teacher-forced mismatches, but free-running greedy first diverges at
token 316 (192/512 mismatched). The 0.8B shape passes the same 512-token
free-running check at 64K. This is why the quality claim is not a bit-exactness
proof: NAX changes the FP32 reduction tree, and a near-tie can select a
different token once one trajectory is already different. The natural
full-document 90K row is the more representative long-context check, but the
4B 64K repeated-text row is retained as a known limit.

The 9B shape is **not** default. On the same frozen 32K prompt its prefill
argmax matches and all 16 teacher-forced tokens match, but free-running greedy
diverges at token 11 (5/16 mismatched). It remains stock unless
`LUNATIC_ATTN_NAX=1` is explicit; use the same frozen gate before broadening it.

Verification:

```bash
Q35_MODEL=/path/Qwen3.5-4B-Q4_K_M.gguf \
Q35_QSC=/path/Qwen3.5-4B-Q4_K_M.qsc \
Q35_N=32768 Q35_NEW=64 Q35_TEXT_FILE=AGENTS.md \
  cargo test --release --locked --features metal -p model \
  --test q35_prefill_nax_parity -- --ignored --nocapture
Q35_MODEL=/path/Qwen3.5-0.8B-Q4_K_M.gguf \
Q35_QSC=/path/Qwen3.5-0.8B-Q4_K_M.qsc \
Q35_N=32768 Q35_NEW=512 Q35_TEXT_FILE=AGENTS.md \
  cargo test --release --locked --features metal -p model \
  --test q35_prefill_nax_parity -- --ignored --nocapture
cargo test --release --locked --features metal -p model \
  --test qsa_prefill_nax_parity -- --ignored --nocapture
```

### Inkling-2-Mini long-context profile (2027-01-01)

`perf_inkling --pp 33280 --profile-pos 32768 --profile` profiles a real
512-token chunk after a valid prefix, splitting full-attention from SWA
(`crates/model/src/inkling_gpu.rs`, `crates/cli/src/bin/perf_inkling.rs`). At
position 32K the chunk is 872.6 ms: 8 full-attention dispatches are 469.3 ms
(52.9%), 40 SWA dispatches 68.5 ms (7.7%), and NVFP4 MoE gate/up + down
134.8 + 67.2 ms. At position 0 the same profile is MoE-dominated (54%), so the
32K position matters.

An experimental HD=128 NAX full-attention kernel (32 query rows, direct FP16
K/V device tensors) reduced the full-attention category to 106 ms; adding the
existing sigmoid+Q8 epilogue brought the NAX path to 214 ms, and the 32K
server TTFT from 45.8 s to 33.8 s. It was **not merged**: on the real model its
Q8/attention path changed logits immediately (4K logits cosine about 0.76 with
one full-attention layer replaced, and different free-running tokens from the
first token), so it does not meet the output-quality bar. The profiling and
full/SWA split are retained; the NAX experiment is not enabled.

```bash
perf_inkling --model /path/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --pp 33280 --profile-pos 32768 --profile
```

### Inkling exact 32/64-query tile follow-up (2027-01-01)

A quality-preserving alternative was also measured: 32- and 64-query scalar
prefill tiles (512/1024 threads, same per-warp math and reduction order as the
16-query kernel) with 2x/4x K/V reuse. Full and SWA synthetic tests matched the
16-query kernel's Q8 bytes and scales exactly. On the M5 Ultra at 32K with 512
generated tokens the text was identical for both, but TTFT did not improve:

| tile | TTFT | decode |
| --- | ---: | ---: |
| stock 16-query | 45.84 s | 29.4 tok/s |
| 32-query | 47.83 s | 29.4 tok/s |
| 64-query | 45.82 s | 29.3 tok/s |

The larger threadgroups did not beat the 16-query baseline (32-query is slower,
64-query flat), so this is not a >=1.5x headroom bucket and the exact-tile lane
was closed without merging.

### Dense 128-token trunk tile follow-up (2027-01-01)

The direct NAX dense path was extended from a 64x64 to a 64x128 token tile, and
the F16 weight-copy trunk was allowed to use it (`LUNATIC_PF_TRUNK_BN=128`).
Both the copy path and the quantized path are bit-exact on Qwen3.5-4B at 32K:
logits `cos=1.000000000`, `max_abs=0.000000`, identical argmax and 128/128
free-running tokens. The TTFT gain is only `8.052 s -> 7.965 s` (`1.011x`), so
the lane is closed under the 1.5x headroom rule. The Priority 2 roofline split
measured dense multiplies at 18% of the 32K decision pass, below the 25%
share gate, so no kernel work is taken there.
