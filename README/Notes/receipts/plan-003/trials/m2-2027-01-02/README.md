# M2 Ultra 32K attention staging

This is a coordinator-run control in the M2 lane. The M2 lead owns the portable projection trial. The two jobs used separate time windows. The original Q4 schedule did not stage KV positions on this chip. The only environment change is the number of staged positions per lane. Stage 0 runs the generic shader. Both 4 and 8 also specialize the operation and head width, so only their direct comparison isolates staging depth. Split attention is off throughout.

## Results and decision

**Hold the default.** Stage 8 gave the best time in both comparisons and exactly matched all 128 frozen IDs, as did the other settings. The [two saved logit rows](control-logits.jsonl) still differed across independent loads of the same schedule. Reproduce the same prefill state and compare the three schedules from a shared snapshot before attributing any drift or changing production dispatch.

| Stage | Prefix ms, first / second | Cached ms, first / second | Mean prefix tokens/s¹ | Remaining ms | Q4-only budget ms | Both budgets ms | Alternate ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 247.10 / 247.84 | 247.81 / 248.41 | 4.04 | 210.76 | −45.78 | −179.38 | −179.41 |
| 4 | 67.95 / 67.80 | 67.95 / 67.89 | 14.73 | 31.55 | 13.70 | −0.18 | −0.36 |
| 8 | 66.98 / 66.85 | 67.07 / 67.02 | 14.94 | 30.70 | 13.91 | 0.68 | 0.58 |

¹ [Computed](summary.json) as 1,000 divided by mean step time. Each remaining time is the mean of two 32-round replay medians. The [joint budget](../README.md#time-available-for-projections) uses the earlier 31.377 ms Prism Bonsai measurement. These are feasibility estimates, conditional on resolving parity. Q4 throughput improved 3.70× with specialization and staging together. Changing the depth alone from 4 to 8 added only 1.44% to throughput.

- **Drift.** The [old stock and stage 4 rows](frozen-logits.sha) and new c8 and e4 rows match exactly. For the new repeats at stages 0, 4 and 8, cached cosine was 0.999995, 0.999411 and 0.999883. The last two are below 0.9999, the separate PTQ parity threshold. The largest observed difference against a0 was 1.003 logits on b4 cached. Even the first branch differs before the [first timed decode](../../p003v2.patch#L348). Greedy agreement alone cannot qualify the change.
- **Memory.** The six retained trials had normal pressure, zero swap-ins and zero swapouts. Peak process footprint was 34.750–34.754 GiB. Peak host wired growth was 35.63–36.41 GiB. Peak host compressor growth reached 3.08 GiB in a0 and 2.32 GiB in d8. Do not credit an RSS reduction.

## Reproduction

Use an M2 Ultra with 64 GiB, macOS 27.3.1 and the pinned [controls build](../../controlbuild.sh). The measured binary was the original `3e5b8c02` build plus the diagnostic patch, with the same SHA-256 as the M5 lead's `d3a4629e` rebuild. [Input digests](inputs.sha) also cover the monitor, short and suffix JSON files, and the 16,810,714,336-byte Q4_K_M file. The host has 60 GPU cores and 16 KiB pages.

Copy `run.sh`, `arm.sh`, `inputs.sha`, the rebuilt `controls` and `monitor`, and `short.json` and `suffix.json` into a fresh scratch directory. Run `bash run.sh /absolute/path/to/Qwen3.8-27B-Q4_K_M.gguf`. The script checks all five hashes. If rebuilding changes the two binaries, record the source and compiler. In scratch use `shasum -a 256 controls monitor > rebuilt.sha`, append the last three lines of the original `inputs.sha` unchanged, and use the resulting file as the scratch `inputs.sha`. Keep the checkout and model outside the output directory. Only an isolated machine with sufficient memory should use the 262,144-slot capacity.

- Every process starts empty with the memory sidecar, bank budget zero, FP16 KV, greedy sampling and no speculation. The 32,000-token prompt produces 64 tokens. The second branch reuses 32,063 positions and processes 65 more tokens before another 64 outputs. Each branch times 63 decode intervals.
- The [fused kernel selection](../../../../../../crates/model/src/gpu.rs#L643) takes specialization 2 from the stage setting. The [Metal loop](../../../../../../crates/vk/metal_shaders/attn.metal#L353) preloads that many rows. `LUNATIC_ATTN_SPLIT=0` excludes the split pipeline at construction. The `split` value inside `replay.json` is the potential partition count. It does not indicate which shader ran.
- The [arm script](arm.sh) records memory every 100 ms, stops on critical or sustained elevated pressure, checks thermal warnings and preserves SHA-256s of the two logit rows and three captured activations. `phys_footprint`, RSS and host wired growth overlap. Compression and swap are host-wide. Do not add these counters.
- The planned order was 0, 4, 8 then 8, 4, 0. The retained order was 0, 4, 8, 8, 0, 4. After the first three arms the coordinator paused the queue for the M2 lead's GPU window. The first reverse stage 8 run overlapped brief projection tests during prefill from 02:47:43 to 02:48:29 PT. We excluded that entire run and restarted stage 8 at 02:50:20 after the other lead confirmed a stop. Only the uncontended repeat appears as d8. The first reverse stage 4 run was also [excluded](excluded/e4-pressure.csv.gz) after the full trace showed 40 elevated-pressure samples during prefill and 20 host swap-ins. We repeated that arm after stage 0. The retained 8 versus 4 comparison still reverses order. The second 4 versus 0 comparison does not. The fresh processes in the second half reuse the verified inputs. Each run holds both exclusive locks and releases them for at least 12 seconds before the next load.
- From a checkout with these scripts, run `python3 -B logits.py /absolute/path/to/scratch/runs > control-logits.jsonl` here while the FP32 files are available. This compares every other arm against a0 and the same-depth repeats against one another. The two rows correspond to the end of each prefill. They cannot establish per-step decode logit parity. Retain the per-arm JSON snapshots, logs and hashes and gzip each `mem.csv`. Omit the duplicated `run.jsonl`, executable, model, scratch symlinks and derived binary files. With the recorded directory layout run `python3 -B summarize.py` here to recompute the tables and the comparison with the prior Prism run. No same-session Prism repeat is implied.

## M2 lead: isolated repeated-KV decode attention (`kv-repeat-m2.jsonl`)

The [M5 harness](../m5-2027-01-02/kv-repeat/README.md) (`kvbench`, `kv_attn.metal`) plus staged variants in a
local `kv_attn_m2.metal`: 32,000 positions, 32 splits, 16 layers, three passes in forward and reverse order,
under the M2 GPU lock inside `heavy.sh --quiet`. All nine kernels match a numpy attention reference to
`max_rel = 3.88e-06`; the staged R=1 kernels write partials bit-identical to the unstaged kernel.

| kernel | queries per warp | GPU ms, median of three passes | min |
| --- | ---: | ---: | ---: |
| `kv_r1_pf` | 1 | 7.460 | 7.407 |
| `kv_r3` | 3 | 3.832 | 3.768 |
| `kv_r6` | 6 | 15.319 | 15.292 |
| `kv_s1_b4` | 1, 4 staged | 9.217 | 9.107 |
| `kv_s1_b8` | 1, 8 staged | 33.620 | 33.478 |
| `kv_s2_b4` | 2, 4 staged | 8.480 | 8.434 |
| `kv_s3_b4` | 3, 4 staged | 18.496 | 18.467 |
| `kv_s3_b8` | 3, 8 staged | 9.970 | 9.947 |
| `kv_s6_b4` | 6, 4 staged | 23.648 | 23.629 |

Sharing each key and value row across three query heads halves the 16-layer scan on this chip. Staging
more positions per lane is slower here, which differs from the M5 result.

## M2 lead: PTQ1_0 decode GEMV experiments (`gemv-m2.json`)

Scratch harnesses `tmp/ptq`, `tmp/ptq2` and `tmp/ff` in the M2 worktree; sources are not in Git. The signed
weight-stationary kernel (`v3.metal`, `v3host.mm`, `v3run.py`) is exact on all eight shapes and reproduced on
M4, and slower than the baseline kernels on both chips (M4 measured 47.3 ms for the 401 projections). On this chip a
table read per weight byte costs about 15 FP32 ops when the table is hot and far more when per-slot tables are
not resident, so lookups do not pay for ternary decode here.

### Float-floor kernel, controlled M2 run (`ff-m2/`)

The coordinator's staged snapshot of `ff.metal` (the `mv_ff` and `x_sums` kernels are the staged `cb6a7348`
text; the measured file also carries an unused second kernel, see `source.sha256`), built as
`xcrun clang++ -std=c++17 -O3 -fobjc-arc -framework Metal -framework Foundation ffhost.mm -o ffhost` and run as
`python3 ffrun.py ./ffhost ff.metal ff --reps 21` under `/tmp/qween-gpu.lock` inside `heavy.sh --quiet`, with the
staged `monitor` around it. Raw per-dispatch GPU and wall times are in `res_ff.json`; vectors are not in Git.

- All eight shapes pass the signed checker at `caa1b0f7` (`signed-check.json`), head tail included.
- Count-weighted GPU medians over the 401 projections: **49.150 ms** (min dispatch 48.724 ms), 110 to 115 GB/s on
  every shape. M4 measured the same kernel at 57.744 ms. The M2 baseline kernels are faster and Prism's kernel
  measures 19.27 ms here, so this form is rejected; its per-32-word threadgroup staging costs more than the arithmetic.
- Memory: 39 samples, pressure 1 throughout, swapouts and swapins unchanged, process peak 0.69 GiB, host wired
  peak 4.96 GiB (0.35 GiB growth).

## M2 lead: independent prefill repeat (`prefill-repeat-m2.json`)

Three arms of the control binary on this chip, identical prompt, capacity and settings: stage 0 once, stage 4 twice
(`s4`, `t4`), each a fresh process with the memory sidecar. Chunk boundaries are identical in all three runs. The two
stage-4 runs end in different states: prefix logits cosine 0.999982 (largest difference 0.062), cached logits cosine
0.999992 (0.084), captured activations cosine 0.99982 to 0.99994; all 128 generated tokens are identical. Stage 4 against
stage 0 differs by the same amount. Independent prefills cannot attribute the difference to a schedule or rule out a
schedule contribution; that needs a comparison from one saved state. Across processes on this chip, compare outputs by
cosine and generated tokens, not by byte identity.

## M2 lead: decode from one saved state, and prefill repeatability (`same-state/`)

Scratch-only diagnostics ([patch](same-state/m2-same-state-diagnostics.patch), [run script](same-state/run.sh),
[scope](same-state/scope.json)); the production tree is unchanged. Model `Qwen3.8-27B-Q4_K_M.gguf`
(`e00082f7…3e520`), the frozen 32,000 prompt ids (`4df04801…aad`), 4,096-token prefill chunks, the staged `monitor`
around every run (pressure 1 throughout, swap counters unchanged; [summary](same-state/monitor-summary.json)).

**Decode from one state is exact.** One stage-0 graph prefilled the prompt once; its live state was saved (recurrent
buffer 75,497,472 bytes, conv buffer 5,898,240 bytes, 32 KV planes of 65,536,000 bytes) and the graph dropped. A stage 0,
a stage 4, a stage 8 and a second stage 0 graph were each built fresh, reset, given that state and run for 63
teacher-forced steps with the reference tokens at capacity 36,160. Logits were compared after every step:
**0 differing entries in every pair** ([log](same-state/run-same.log)). This covers decode from one saved state only.

**Prefill repeats exactly in five tested lengths and differs in two.** The same ids prefilled twice on one graph
and, where noted, once on a second graph; state bytes compared position by position ([1](same-state/prefill-determinism-1.log),
[3](same-state/prefill-determinism-3.log), [4](same-state/prefill-determinism-4.log), [5](same-state/prefill-determinism-5.log)):

| Length | Chunks | Recurrent, conv and KV planes |
| ---: | --- | --- |
| 4,096 | 1 | byte-identical; also identical in a second process |
| 16,384 | 4 | byte-identical; also identical in a second process |
| 18,432 | 4 + 2,048 | byte-identical |
| 19,712 | 4 + 3,328 | byte-identical |
| 27,904 | 6 + 3,328 | differs: recurrent layer 33 byte 2, conv layer 34 byte 1, KV plane 22 (pair 11, K) at position 20,480, the boundary after five full chunks |
| 28,672 | 7 | byte-identical |
| 32,000 | 7 + 3,328 | differs: recurrent layer 21 byte 0 (layer 15 against the second graph), conv layer 21 byte 1 (15), KV plane 14 (pair 7, K) at position 28,672; plane 10 against the second graph |

The first differing KV byte sits at position 28,672 for 32,000 (the first position of the partial chunk; 27.2 million of
2.1 billion KV bytes differ against the second graph) and at position 20,480 for 27,904, a boundary after five full
chunks, well before the tail starts at 24,576. The first differing byte in plane-major storage need not belong to the
earliest token chronologically. Both differing cases have a partial tail at a high position, and the same 3,328-token
tail at 16,384 repeats, but the trigger is not established. The comparisons test every byte; the stride digests in the
logs sample one byte in 64 and are a hint only.

So the state drift between independent runs on this chip comes from prefill; the decode schedule adds nothing. The
mechanism is not tested. Hypotheses only: a kernel whose result depends on the absolute position or on a scratch
buffer sized from the position, a 16-bit position or offset intermediate, and a race that appears only at some
workload shapes.

## M2 lead: decode step sweep at 32K (`decode-step-sweep-32k.json`')

`q35_step_profile` with `Q35_SWEEP=1` at position 32,000, stage 4, split off: the 16 fused gated decode attention
dispatches sum to 26.0 ms of a 67.8 ms step. Projections take about 31 ms and other kernels about 11 ms. The isolated split
harness runs the same scan in 7.46 ms (one query head per warp) and 3.83 ms (three heads per warp), which sizes the
headroom; no production kernel was measured against it.

## M2 lead: forced split R3 against fused stage 8 from one state (`same-state-r3/`)

Scratch-only ([scratch patch](same-state-r3/m2-r3-same-state-scratch.patch), [test](same-state-r3/q35_r3_same_state.rs),
[run script](same-state-r3/run-r3.sh), [log](same-state-r3/run-r3.log), [monitor](same-state-r3/mem-r3.csv.gz): 2,113
samples, pressure 1, swap counters unchanged, host wired peak 35.47 GiB). Base archive `d3a4629e` plus the receipts'
`p003v2.patch`, `controls.py` (which lets the split path run on this Apple8 chip with `P003_SPLIT=1`), the M5
`r3_diag.patch` and its exact-shape guard (24 query heads, 4 KV heads, head size 256; applied by hand after the
`controls.py` edit). Production files are unchanged.

One stage-0 graph prefilled the frozen 32,000 ids once (4,096-token chunks) and its state was saved; the same model,
ids and token hashes as [above](same-state/scope.json), capacity 36,160. Each run restored that state and took 63
teacher-forced steps; the first step is a warm-up and is not timed. The path each graph took is printed at
construction: fused graph `split_ok=false r3_ok=false attn_stage=8`; split graph `split_ok=true r3_ok=true`.

| Run | GPU ms per step, median of 62 [min, max] | Wall ms median |
| --- | ---: | ---: |
| A, fused stage 8, split off, run 1 | 66.608 [66.500, 66.814] | 66.783 |
| B, forced split `LUNATIC_ATTN_SPLIT=32`, three query heads per warp, run 1 | 48.704 [48.545, 49.335] | 48.862 |
| B, run 2 | 48.725 [48.563, 49.439] | 48.878 |
| A, run 2 | 66.690 [66.524, 66.946] | 66.840 |
| C, forced split `32`, one query head per warp (sanity) | 64.215 [63.981, 64.539] | 64.363 |

- **Time (GPU ms per step, medians of 62 steps):** the forced split path with three heads per warp takes 17.9 ms less
  than the fused stage-8 attention on this chip, 1.37 times faster (66.65 against 48.71, the mean of the two runs'
  medians; 15.0 to 20.5 tokens a second at 32K). Wall medians, which include host submission, are 66.8 ms against
  48.9 ms.
- **Parity:** A1 against A2 and B1 against B2 are bit-identical, so restore and decode are exact; C against B is also
  bit-identical (0 differing entries over 63 × 248,320 logits), so three heads per warp exactly reproduce the split
  path with one head per warp. Fused against split logits differ (cosine 0.998141, largest logit difference 1.632); the
  two kernels reduce in a different order, and the cause of the difference was not analyzed further. All five runs
  produced the same 63 top-1 tokens (0 mismatches in every pair); the first 16 of them are the reference tokens.
- **Scope:** one chip, one prompt, 32K positions, decode only; the fused kernel is not parity-preserving against split.

## M2 lead: isolated split-count sweep (`kv-split-count-sweep-m2.jsonl`)

The M5 `kvbench` harness and `kv_attn_m2.metallib`, 32,000 positions, 16 layers, three passes forward and reverse,
raw seven-replicate GPU times per pass preserved. Toy validation at 256 positions passed for all 24 settings
(`max_rel` 3.88e-06); its dumped arrays lived in a temporary directory and were not kept. GPU ms, median of passes:

| queries per warp | S=2 | S=4 | S=6 | S=8 | S=12 | S=16 | S=24 | S=32 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 17.20 | 9.23 | 7.20 | 10.54 | 7.67 | 7.91 | 8.09 | 7.47 |
| 3 | 20.73 | 10.81 | 7.15 | 5.60 | 4.34 | 5.58 | 4.56 | 3.80 |
| 6 | 158.98 | 63.60 | 53.12 | 40.35 | 21.39 | 20.35 | 15.06 | 15.30 |

On this chip three heads per warp is fastest at `S=32` (3.80 ms), the setting the end-to-end run used; the curve is
not monotonic (`S=16` is slower than `S=12` and `S=24`), and six heads per warp is slowest at every split count. The
M6 mini measured its best at `S=6`, so the split count is chip-specific. No split count was changed in a full step.

### Candidate patch for integration (`same-state-r3/m2-r3-candidate.patch`)

A clean patch against fork main `d3a4629e` for the coordinator's integration decision: the M5 three-heads-per-warp
split kernel and pipeline with the exact 24/4/256 shape guard, opt-in with `LUNATIC_ATTN_R3=1`, and the split path
opened on Apple family 8 and later when that option is set (family 10 and later keep today's default). It applies to
`d3a4629e` and `cargo check --release --locked --features metal -p model` passes. The measured configuration used the
same kernel through the scratch gate (`P003_SPLIT=1`, `LUNATIC_ATTN_SPLIT=32`, `LUNATIC_ATTN_R3=1`); this patch's
own gating line has not been run end to end, and nothing here changes a default.

## M2 lead: decode matvec audit and one-row test for the 27B (`decode-matvec-audit-27b.log`)

`GpuDecode::matvec_shapes` and `bench_matvec` on fork main `d3a4629e` with the stage-8 graph: every weight matvec of
one step timed alone with the graph's barrier. Two scratch builds, one with one row per simdgroup allowed for
hidden sizes up to 5,120. Fast steps at position 32,000 with an empty cache (the step profiler), and a 16,384-token
prefill followed by 63 teacher-forced steps whose logits were written out and compared between the builds
(byte-identical). Scratch test files were removed after the run; production files are unchanged.

| Build | Step GPU ms at 32,000 (5 steps) | `ffn_gate` / `ffn_up` GB/s |
| --- | ---: | ---: |
| two rows per simdgroup (stock) | 66.55 to 66.70 | 391 |
| one row per simdgroup | 67.74 to 68.00 | 365 |

## M2 lead: 16-bit weight copies for the 27B's prefill (`prefill-f16-copies/`)

The trunk's 16-bit weight copies (default for hidden sizes up to 2,560) opened for the 27B's 5,120-wide hidden state
in a scratch build: a 4,096-token prefill takes 12.6 s against 19.7 s, 16,384 tokens 60.1 s against 88.5 s and 28,672
tokens 110 to 123 s against 172.5 s, but the copy path is not reliable at this width: at 24,576 and 28,672 tokens
some runs end in a different state (one with a different top-1), while the stock build repeats byte for byte. The
default scope is unaffected (Qwen3.5-4B with and without copies byte-identical at 8,192 and 28,672 tokens). Rejected
for this width; [details](prefill-f16-copies/README.md).

### Real-surface retest through `serve` (`same-state-r3/http-*`, `serve-*.log`)

The candidate patch built into `lunatic-local` from `d3a4629e` (binary `7b16dd7e283fb9bf…`), `serve --ctx 49152
--slots 1` on the M2 Ultra, four arms in A-B-B-A order under the GPU lock with the staged monitor. Each arm sent a
streamed `/v1/chat/completions` request with a 34,540-token coding prompt (`temperature` 0, `max_tokens` 128) and then
a follow-up turn on the same conversation (`max_tokens` 64). A is the stock engine with `LUNATIC_ATTN_STAGE=8`; B sets
`LUNATIC_ATTN_R3=1` and `LUNATIC_ATTN_SPLIT=32`. The server's own `lunatic: done` lines supply the numbers
([summary](same-state-r3/http-summary.json)):

| Arm | First-token latency, 34,540 new tokens | Decode, 128 tokens | Follow-up turn, 34,538 cached tokens |
| --- | ---: | ---: | ---: |
| A stock stage 8, run 1 | 242.8 s | 12.24 tok/s | 16.40 tok/s, first token 1.9 s |
| B split, three heads per warp, run 1 | 239.9 s | 13.97 tok/s | 19.16 tok/s, first token 1.9 s |
| B split, three heads per warp, run 2 | 231.9 s | 14.02 tok/s | 19.15 tok/s, first token 1.9 s |
| A stock stage 8, run 2 | 239.5 s | 12.24 tok/s | 16.36 tok/s, first token 1.9 s |

- Through the server the candidate decodes **14 percent faster** after the long prompt (12.24 against 14.0 tok/s) and
  **17 percent faster** on the cached follow-up (16.4 against 19.2 tok/s); first-token latency is unchanged within
  run-to-run spread (231.9 to 242.8 s). The server decodes with prompt-lookup speculation on, which is why the gain is
  smaller than the 37 percent of plain single-token steps measured from one saved state.
- The prefix cache works in both arms (34,538 of 34,557 tokens cached on the follow-up). Pressure stayed 1 with swap
  counters unchanged; host wired peak 29.7 GiB.
- The client captured no answer text from the stream in this run, so the two arms' answers were not compared here;
  the same-state test above is the output check for this kernel.
