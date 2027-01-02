# Base Apple M1 inference limits

Measurements for the 8-GPU-core, 16 GiB M1 Mac mini. This is not an M1 Pro, Max, Ultra, or fanless Air result. Use [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) for promotion gates and [Borg Plan 113](https://github.com/mattmireles/Borg/blob/main/README/Plans/113-borg-commercial-beta-launch-plan.md) for the commercial local route. Measure Lunatic's process separately from the Borg client.

## Dense text decode is close to the read limit

The [Plan 001 roofline measurements](https://github.com/mattmireles/lunatic-local/blob/perf/decode-roofline-01a2/README/Notes/decode-roofline.md) measured 60 GB/s sustained streaming reads on this device. Plain Qwen3.5-4B Q4_K_M read about 2.73 GB per step and took 54.5 ms per output token. Even if weight reads were the *only* cost, that same pass could take no less than about 45.5 ms at the measured bandwidth, or 22 tok/s. The 0.8B took 12.1 ms against an 8.8 ms weight-only floor.

The 4B DFlash experiment reached 23.31 tok/s versus 18.33 plain with an additional 0.35 GiB drafter. Each round took about 23 ms to draft and 90 ms to verify, returning 2.67 tokens on average. Skipping target passes matters more than shaving launch latency on this workload; neither aggregate draft acceptance nor steady-state tokens/s establishes a win on a short user turn.

[TalkTastic's Q6 measurements](https://github.com/TranscendenceInc/TalkTastic/blob/main/README/Notes/subtext-4b-speed.md) support the direction: 66.3 ms against a 58.5 ms pass floor on the same M1, and no alternate GEMV schedule beat stock by 5%. Its exact screen cache saw zero hits across 73 real screenshots. Its schema drafter removed 35 of 41 predictable header passes on M2 devices, not on M1. Do not use those measurements as Lunatic results.

A fixed-width sanity check on stock v0.9.0 `perf_graph` rejected a universal `B=4` cap. Exact target and drafter are [`unsloth/Qwen3.5-4B-GGUF@e87f1764`](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523) and [`Anbeeld/Qwen3.5-4B-DFlash-GGUF@a79bafa7`](https://huggingface.co/Anbeeld/Qwen3.5-4B-DFlash-GGUF/tree/a79bafa7f383f8627f925250f547fe1ebbc43ff6), both Q4_K_M and SHA-256-matched to the earlier Plan 001 artifacts. One 64-token exploratory run per prompt and arm (not a holdout):

| Prompt | Existing adaptive | `B=4` | `B=8` | `B=16` |
| --- | ---: | ---: | ---: | ---: |
| Explain a bicycle's stability | 18.68 tok/s | 18.60 tok/s | 18.78 tok/s | 17.72 tok/s |
| Python longest unique substring | 36.20 tok/s | 29.74 tok/s | 35.96 tok/s | 33.88 tok/s |
| JSON objects for the months | 50.41 tok/s | 30.03 tok/s | 44.53 tok/s | 47.50 tok/s |

`B=4` still spent 20.3–20.4 ms in draft and 85.6–91.5 ms in verify, not the hypothesized ~13/58 ms. The wider schedule returned 7.11 tokens per round on JSON versus 3.37 at four. Do not import an assumed cost curve from a different chip or hard-code a cap; measure the same proposal at each physical verification width before changing the policy. The two independent Borg verdicts (`#lunatic-local-plan-001`, thread #268) disagreed on the first experiment; exact restore across restarts already ships and fork `52c44f8` already removes unused legacy verify graphs. Measure their effect before proposing either again.

## Whisper: remove padding work without changing the encoder input

The fixed 30-second Whisper frontend used to compute a 400-point FFT for every frame, including synthesized zero padding. A frame whose window cannot touch real samples or their reflection contributes only `log10(1e-10)` before global normalization. Skip those transforms and fill the rows using the same global floor. The encoder still receives all 1,500 positions. A shorter encoder is a separate, output-changing experiment: [the Whisper M1 campaign](https://github.com/mattmireles/whisper-fine-tuner-macos/blob/main/README/notes/whisper-sub500ms-m1-inference-campaign.md) found that even the 1,200-position rung failed its frozen quality gate.

Paired release frontend microbenchmark on the M1, 21 alternating pairs, 128 mel bins:

| Input / mel canvas | Stock median | Candidate median | Pairs faster |
| --- | ---: | ---: | ---: |
| 1 s / 30 s | 3.652 ms | 0.410 ms | 21/21 |
| 10 s / 30 s | 3.406 ms | 1.456 ms | 21/21 |
| 10 s / 1,152 frames | 1.345 ms | 1.250 ms | 18/21 |
| 30 s / 30 s | 3.873 ms | 3.745 ms | 8/21 |

All 38 full-tensor comparisons against the unchanged frontend matched bit for bit. These are frontend measurements, not end-to-end speedups. For a one-second clip the change also avoids allocating and clearing about 1.85 MB of padded PCM scratch; the output tensor size is unchanged. Full-window timing showed no consistent winner.

LunaRoute [PR #438](https://github.com/lunaroute/lunatic-local/pull/438) passes seven local Whisper unit tests and matched the stock M1 Turbo Q4_1 JFK response in each window mode, including words, diagnostics and output token count. The dynamic mode itself produced different output from the fixed mode, as expected; the optimization leaves the policy unchanged.

## Whisper: the encoder projections are the larger lever

Stock v0.9.0, Turbo Q4_1, 11 s JFK, no VAD, fixed window: the standalone `WHISP_PROFILE=1` arms price the four encoder projections at approximately 1,409 ms in total and other profiled layer operations at approximately 541 ms, including 442 ms for attention. These are isolated dispatch estimates, not additive end-to-end measurements. A 10% projection gain is worth testing; a 10% frontend gain is not a substitute.

The existing `qwen4_mm.metal` kernel with the same 64×64 tile and `SG_M=2`, but 256 instead of 128 workgroup threads, used no additional threadgroup memory and cut each of five long Q4_1 projection shapes by 11–14% (seven interleaved runs, all FP16 output bits equal). Twelve smaller and tail-shape repeats also had bit-identical projection results. A weight-major dispatch grid did not help the 1,500-position shapes; increasing the token tile to 128 recovered only 2–6%.

LunaRoute [PR #440](https://github.com/lunaroute/lunatic-local/pull/440), real resident JSONL requests on `8c62216a`, with only the workgroup change; text, word timing and token count matched:

| Model, precision and clip | Encoder median | Request median | Pairs faster (request) |
| --- | ---: | ---: | ---: |
| Whisper Turbo Q4_1, JFK 11 s, fixed | 1,881.89 → 1,715.88 ms | 1,976.37 → 1,812.21 ms (−8.3%) | 5/5 |
| Whisper Turbo Q4_1, German FLEURS 10.02 s, dynamic | 622.57 → 554.07 ms | 770.80 → 700.99 ms (−9.1%) | 5/5 |
| Cohere Nano Q4_1, JFK 11 s | 124.29 → 123.51 ms | 168.50 → 169.54 ms (+0.6%) | 2/5 |
| Cohere Nano Q4_1, English FLEURS 25.68 s | 274.35 → 273.84 ms | 386.25 → 383.82 ms (−0.6%) | 3/5 |
| Whisper Turbo FP16 encoder, JFK 11 s | 1,449.76 → 1,464.12 ms | 1,544.15 → 1,554.75 ms (+0.7%) | 0/3 |

Only Whisper showed an end-to-end gain. Do not infer a Q4_K, Cohere, Nemotron, or other-chip speedup.

## Packed audio weights: file-backed Metal residency

A standalone Metal probe read every word in the 631 MiB Whisper Turbo Q4_1 packed cache, with a shared residency set explicitly requested. Two alternating pairs (`copy`, `mmap`, `mmap`, `copy`) gave a post-read *process physical footprint* of 636.8 MiB for the copied backing versus 5.4 MiB for mapped backing. Both returned the same reduction tag. Warm full scans took roughly 12–13 ms either way. The last copied arm spent 88.2 ms materializing warm pages; the first copy was cold and took 1,100.3 ms. This accounts for clean file-backed pages differently; it does not mean those actively read bytes disappeared from system DRAM.

The live Whisper pilot in [PR #442](https://github.com/lunaroute/lunatic-local/pull/442) confirmed the effect, five alternating fresh-process pairs with both disk caches already built:

| Turbo Q4_1, M1, fixed window, 11 s JFK | Stock | Mapped |
| --- | ---: | ---: |
| Cache-hit model load | 136 ms | 84 ms |
| Peak process physical footprint | 745.92 MiB | 113.81 MiB |
| Request interval after load | 2,020.55 ms | 2,030.45 ms |

The mmap outlives all bound buffers, including when a later record fails CRC and an atomic rebuild replaces the inode. The source checkpoint and cached layout keep their existing correctness checks. Cold build, disabled cache, Metal 3 queue, fixed and dynamic windows, and a corrupted last cache record all preserved transcript metadata. The corruption fixture rebuilt exactly. The first newly formatted cache still packs weights and uploads temporary buffers; this is a cache-hit result.

Sharing the same warm-cache path with Cohere and Nemotron preserved text, words and token counts across five fresh-process pairs per engine, plus cache-disabled and Metal 3 runs. The command used Q4_1, no VAD and the default fixed Whisper window:

| Engine and clip | Cache-hit load | Peak process footprint | Request interval after load |
| --- | ---: | ---: | ---: |
| Whisper Turbo, JFK 11 s | 154 → 82 ms | 746.02 → 113.95 MiB | 2,037.27 → 2,032.48 ms |
| Cohere Nano, JFK 11 s | 83 → 49 ms | 459.55 → 146.59 MiB | 226.18 → 227.94 ms |
| Nemotron 3.5 ASR Streaming 0.6B, English FLEURS 10.02 s | 87 → 43 ms | 531.94 → 128.02 MiB | 293.83 → 289.78 ms |

## Decision-8B: process footprint is not a capacity gate

Baseline `c1489484`, 16 GiB base M1, [ggml-org Nemotron 3.5 Decision 8B Q4_K_M](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF/blob/be8a762f2ec4572a4e1498fd080c122e4cdbda04/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf), SHA-256 `70d8ea741be0d1a896dac4b4dc57c750ac62a994dc919e5c47e6c72e8c0a0768`. Warm disk sidecar, Metal 4, `--ctx 8192`. The 16-repeat billing state produced deterministic repeat responses on both endpoints. `/v1/systemone` took 7.05–7.38 s for one question and 53.96–54.19 s for eight; `/v1/decisions` took 7.33 s and 56.06–56.27 s respectively. Default `StateSeesOwnQuestion` makes a distinct bidirectional sequence per question. Sharing that state with `StateSeesNoQuestions` changes attention semantics and is not a parity-preserving fix.

Readiness was 2.05 s; idle process physical footprint 359 MiB, idle RSS 6,174 MiB. Measured peak physical footprint was 2,694 MiB and peak RSS 6,193 MiB, but system-wide wired pages grew by 465,244 pages (7.10 GiB) and swap-outs by 153,620 pages (2.34 GiB of 16 KiB pages) before shutdown. A second map's `mincore` saw almost the full sidecar at readiness but only 184 MiB after inference, while system wire grew. That probe is not the residency of the Metal-imported mapping.

The `info` line calls 4.92 GiB “weights”: that includes a hard-coded 384 MiB scratch estimate and excludes both the output and input embedding tables. It reports zero persistent KV. The actual 2,048-row stock workspace sizes to about 449 MiB from tensor dimensions; it can grow with the packed request independently of advertised context. The packed sidecar carries 4,658 MiB of layer projections, a 288 MiB input embedding and 544 MiB output weights. The serving path only reads label rows from the GGUF output table. It separately copies the GGUF input table into host memory.

With the same billing state once instead of 16 repeats, SystemOne packed 156 and 1,257 tokens for one and eight questions. `/v1/decisions` packed 180 and 1,449. Two fresh processes at each configured context returned the same answers and probabilities. The test did not fill the 8K or 32K window:

| Configured context | Ready | SystemOne Q=1 / Q=8 | Peak process footprint / RSS | System wired growth | System swap-outs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 0.60–0.64 s | 2.15–2.16 / 14.09–14.13 s | 833 / 6,222 MiB | 6.25–6.75 GiB | 1.38–1.43 GiB |
| 32,768 | 1.05–1.21 s | 2.17–2.18 / 14.08–14.13 s | 832 / 6,221 MiB | 5.37–5.81 GiB | 0.78–0.98 GiB |

Wired growth and swap-outs are global `vm_stat` deltas from process start through requests, not bytes charged solely to Lunatic. Do not add either to RSS or physical footprint as though the counters describe disjoint memory.

[PR #446](https://github.com/lunaroute/lunatic-local/pull/446), commit `9d407b89`, removed the anonymous embedding copy and bounded input-activation staging. Both short endpoint payloads matched stock at both configured contexts. Idle physical footprint fell from 359 to 71 MiB; peak physical footprint from about 833 to 539 MiB; peak RSS from about 6,222 to 5,629 MiB. SystemOne timing remained approximately 2.15 s / 14.1 s. Swap-outs still occurred, so this was not a zero-swap fit.

The stock Metal trace registered all 476 projection code/parameter streams without copying. It registered three parent ranges: `0..4294967296`, `4294967296..5757861888`, and `4287528960..4316889088` (28 MiB counted twice). The allocated counter after first dispatch was 6,258,945,968 bytes with zero bytes marked nonresident by the import manager. The first two parents include unneeded input/output table ranges even though the decoder never binds them to a kernel.

[PR #448](https://github.com/lunaroute/lunatic-local/pull/448) bounds those imports to `805371904..5097226240`, `5097226240..5227282432`, and `5294391296..5757861888`: 476 imported streams, zero fallbacks, zero nonresident bytes. The same allocation counter fell to 5,357,105,072 bytes (−860.06 MiB). Both endpoints matched stock at Q=1 and Q=8 in both configured contexts. The short-run process physical footprint stayed about 832 MiB; the gain is fewer registered GPU bytes, not an equal decrease in physical footprint.

On maintainer head `8c9310f4`, which keeps #446's host-copy deletion and #449's Vulkan submission splitting, the projection planner unit and five Metal integration tests passed. A separate real Q4_K_M run on M1 at configured 8K/32K matched both endpoints at Q1/Q8 byte-for-byte (`dc47b6d2…`). The original `f63e981a` parent-window trace remains the source of the allocation figures above.

**Default-context startup cost.** On base M1, one `e7eff724` release binary with a prebuilt file sidecar chose `--ctx 26624`. After one warmup launch, time from process start to the server's ready line was 537.70–577.63 ms with automatic sizing and 511.72–523.55 ms with that same context passed explicitly, three interleaved launches per arm (medians 565.74 and 517.79 ms). No inference ran; sidecar inode, size and mtime were unchanged. The ~48 ms gap is the whole auto-sizing path, not a measurement of GPU initialization alone. If startup warrants a change, compute the default from the loaded engine's actual import base and workspace estimator instead of opening a separate device and estimating the base from GGUF tensor sizes.

At 32K **active** tokens, not merely `--ctx 32768`, the stock workspace grows to about 7 GiB. Together with the stock Metal parents it exceeds the M1's reported 11.84 GiB working-set budget, even before accounting for overlap while replacing an old workspace. Eight independent 32K questions would require about 56 GiB of workspace in the default packed layout. The short-context parity runs above do not establish long-context fit.

A tiled workspace prototype keeps full-context residual, position and packed attention rows, and reuses 1,024 rows of dense FP32 projection/FFN scratch. It does not tile the attention mask or change the model's arithmetic. On top of `9d407b89`, a 2,185-packed-token SystemOne request returned the same probabilities as untiled. One pair gave 1,422.40 → 926.94 MiB peak process footprint, 5,645.41 → 5,645.88 MiB peak RSS, and 24.67 → 24.86 s wall time. A single pair does not establish a latency regression. The cross-tile toy test also matched solo logits, reversed-question replay and short-after-growth logits exactly.

On base M1, a single **2,302-token Q1** crossing the tiling threshold also returned the same payload as the flat workspace. Peak physical footprint fell from 986.68 to 425.07 MiB, peak RSS stayed at about 5,642 MiB, and wall time was 29.35 versus 29.60 s (one pair). The rebased fit-estimator test matched the exact allocation delta at 2,560 rows and passed high-position RoPE, reordered replay, and short-after-growth checks.

The isolated **32,520-active-token Q1** on `bbea3b52` completed in 1,251.14 s (26.0 packed tok/s), with `--ctx 32768`, default isolated attention and a file sidecar. State was `"Account Beta has a duplicate $499 card charge. The customer requests a refund. Service is online. No one else reported the problem. "` repeated 1,117 times and stripped; the question was `"Was there a duplicate charge?"`. The engine answered yes, `noul=0.998295`; M4 on the same fixture returned `0.998292`. The exact cross-device comparison failed by 0.000003; that does not by itself identify a tiling-induced difference. A same-M4 comparison was requested.

The long request peaked at 1,734.32 MiB physical footprint and 6,102.02 MiB RSS. System-wide wired pages grew by 453,735 (6.92 GiB) and swap-outs by 109,964 (1.68 GiB). The run did not reject on fit and did not establish zero-swap capacity. No 64K or 100K M1 inference was run.

The same 32,520-token fixture on M4 matched **the full response JSON** across stock `c1489484`, the flat guarded workspace `ec0f7895`, and tiled `bbea3b52` (`noul=0.998292` in all three). The last pair took 159.68 → 160.11 s and peak physical footprint fell from 8,093.5 → 2,295.5 MB. That controls for workspace tiling on one chip; it does not make the M1/M4 comparison bit-exact.

The M4 capacity run on pinned `83a3d493` completed **100,003 input tokens** in 1,202.03 s with the default layout, file sidecar and `--ctx 131072`. The duplicate-charge answer was yes (`noul=0.997412`); peak process footprint/RSS were 5,347.1/7,568.6 MB, with 4.83 GiB peak process wired and no recorded process swaps. The 5.4 GiB file-backed QSC was resident. This was one Q1 capacity run, not same-prompt A/B parity, and no 100K shared Q8 or M1 row was run.

[Draft #460](https://github.com/lunaroute/lunatic-local/pull/460) ports the tile to upstream `2c61be73` without changing Vulkan's flat path or RDNA dispatch. On M1 the 2,185-token Q8 and 2,302-token Q1 payloads matched the flat references exactly. The new port measured 425.0/424.9 MiB peak process footprint, respectively; these are candidate readings, not a new A/B. The cap 2,560 allocation-delta, cross-tile RoPE, attention and replay test passed on Metal 4 and with `LUNATIC_METAL4=0`. With 387.5 MiB left for workspace, the deterministic fit test rejects 2,048 flat rows, admits 2,049 inputs at a 2,560-row tiled cap, and rejects 4,096. The old 120K HTTP rejection fixture is skipped when the tiled estimate fits, so it cannot silently become a long inference run.

The follow-up branch `perf/decision-tile-no-xn` drops the full normalized input buffer. Tiled Metal reads the corresponding full residual rows directly into a single normalized tile and stores the final residual sum directly to full residual rows. Projection/RoPE, full K/V and the attention mask are unchanged. Against #460 `6b2205cb` on M1, a real 2,144-token Q8 compared all 32,768 readout-hidden floats exactly (`073b11dd…`); tracked workspace growth at cap 2,560 was 351,026,328 → 330,054,808 bytes (−20 MiB). For exact capacities 32,768 and 100,000, the estimator drops 256 and 781.25 MiB: those are allocation projections, not large GPU dispatches or observed physical savings. Wall time was 24.249 → 24.151 s in one pair, with no speed claim. The 4,096-wide residual/RMS and cross-tile replay tests pass on both Metal paths; the flat PPLX parity test also passes.

**Shared-state K/V cache, Apple7 HTTP check.** Same-binary cache off/on pairs on `1a52ea0e` plus logging only, Q4_K_M file sidecar and `--ctx 8192`. With the opt-in `state_sees_no_questions` mask, all ten full JSON comparisons matched across the two routes. Each route built on the first Q1, hit on its repeat and when widening to Q8, rebuilt after changing state, and missed when revisiting the original state. The trace, not HTTP `cached_tokens`, establishes those hits.

| Route | State rows | Q1 first request | Q1 repeat | Q8 on the same state |
| --- | ---: | ---: | ---: | ---: |
| `/v1/systemone` | 518 | 7.329 → 7.831 s | 7.114 → 1.298 s | 13.071 → 7.268 s |
| `/v1/decisions` | 542 | 7.455 → 7.889 s | 7.315 → 1.297 s | 13.255 → 7.272 s |

Cache K/V was 72,138,752 B and 75,481,088 B, respectively. Each capture used a 235,672,728 B workspace, replaced after capture. The live normal workspace returned to 59,508,888 B; suffix workspace was about 117 MiB for Q1 and 231 MiB for Q8. No swap-outs occurred in any arm; system swap-ins ranged from 0 to 44 pages. Process physical/RSS and global wired samples varied; no resident-memory reduction or long-context claim. Apply the [logging-only patch](receipts/plan-001/m1/decision-state-http-trace.patch), build the Metal CLI, and run the [HTTP probe](receipts/plan-001/m1/decision_state_http_probe.py) with `BINARY MODEL LOG_DIR`. [Raw rows and sampled memory](receipts/plan-001/m1/decision-state-http.txt).

**Cross-PR loader compatibility.** [#424 `fdb39f31` + #460 `6b2205cb`](https://github.com/lunaroute/lunatic-local/pull/460#issuecomment-8278180700) (merge tree `051e28318`) loaded the real Q4_K_M model with its existing file sidecar on base M1. Packed-vs-eight-solo answers and input usage were exact on both HTTP routes. The fit precheck skipped the long rejection fixture; no long inference ran. [#424 + #466 `b283c3bf`](https://github.com/lunaroute/lunatic-local/pull/466#issuecomment-8278253547) (merge tree `71ebf3bbc`, includes #460) also passed all three fit predicates and the real cache test: 192 state rows, 201/264 packed Q1/Q8 tokens, 34/34 byte-exact K/V layers, bit-identical fresh/build/hit readouts and logits, two hits and one miss. These are composition checks, not measurements of long-context fit, latency, or memory.

The two Metal cache integration tests also passed (bit-exact eviction and tiled capture/suffix), as did both workspace-fit tests. Concurrency, cancellation and cache-specific tight-heap fallback were not exercised by this HTTP sequence. A possible follow-up is to bind each layer's cached state K/V directly alongside suffix-local K/V: at 32,768 rows, that would remove 4.25 GiB of logical copies per hit and about 128 MiB of combined scratch, before measuring any effect on DRAM traffic or latency.

**Q/output reuse, direct proof only.** The base-M1 attention kernel loads each `(query row, head)` into threadgroup Q storage before writing those same output slots, with no later device read of Q. For disjoint query ranges, no other group reads a row being overwritten. The [synthetic probe](receipts/plan-001/m1/decision_q_alias_probe.rs) binds one buffer as both Q and output. On both Metal paths, 4,540,416 packed words matched the non-aliased control over six runs per path (2,217 rows, 32 Q heads, eight KV heads, 66 disjoint segments, all query tails through 65 rows, nonaligned starts, untouched gaps, and one or two key spans). Reproduce by copying the receipt into `crates/model/tests/` and running `cargo test --locked --release --features metal -p model --test decision_q_alias_probe -- --nocapture`, then repeat with `LUNATIC_METAL4=0`. Reusing the full buffer and its tile would avoid 264 MiB at cap 32,768 or 789.25 MiB at cap 100,000. This is a size bound, not a runtime memory or latency measurement. No production path was changed; the separate device-query staging in #452 and the state-cache path are not qualified by this test.

**Q/output reuse, real tiled model.** On pinned #460 `6b2205cb`, the Apple7-only scratch arm reuses both full and tiled Q storage for output, with no added dispatch or replay. F32 hidden and checkpoint label-logit digests matched stock for isolated Q1 (2,302 packed tokens) and Q8 (2,144). Actual tracked workspace at cap 2,560 went from 351,026,328 to 321,666,200 B (−28 MiB), matching the runtime estimator in both arms. Gaps and overlaps were rejected before workspace growth: full coverage matters because the post-projection tile reads every row. The 32K and 100K deltas remain estimator-only. One timed pair per fixture showed no speed win. Compared with direct destination tiling, aliasing also deletes the tile allocation without replaying boundary blocks, so prefer it for this stock kernel. No production change.

Reproduce on `6b2205cb` with the [scratch integration patch](receipts/plan-001/m1/decision-q-alias-model.patch) and [probe](receipts/plan-001/m1/decision_alias_workspace_probe.rs) in `crates/model/tests/`. With `NEMOTRON_DECISION_GGUF` set to the Q4_K_M model and its sidecar present, run `cargo test --locked --release --features metal -p model --test decision_alias_workspace_probe -- --nocapture --test-threads=1` with `LUNATIC_ND_SCRATCH_ALIAS=0` and `=1`; compare the hidden and logit digests and reported workspace bytes. [Raw results](receipts/plan-001/m1/decision-q-alias-model.txt).

**Direct attention destination tile, alternative to Q/output alias.** Keep full Q/K/V and the original key spans, but write a window of attention results straight into the reusable post-projection tile. If an original 32-row block straddles the window, replay it for the next window and mask only destination writes. On base M1 Metal 4 and Metal 3, all 4,474,880 words matched stock at 2,185 rows using a 1,024-row output tile (69→71 query blocks); gaps and the end guard were untouched. A 257-row, 17-row-window stress case also matched all 526,336 words, including empty-key segments and five skipped empty windows. This proves the direct output layout, not integration with the post-projection pipeline. Dropping the full FP16 output would avoid 256 MiB at 32,768 rows or 781.25 MiB at 100,000, plus its copy into the post tile. Do not add those bytes to the Q/output alias bound: both delete the same full output plane. No measured residency or throughput claim.

On a scratch checkout of `41130dbe`, save the stock shader separately, apply the [output tile patch](receipts/plan-001/m1/decision-attention-output-tile.patch), then copy the [probe](receipts/plan-001/m1/decision_attention_output_tile_probe.rs) into `crates/model/tests/`. Run `ND_STOCK_MSL=/absolute/path/to/stock.metal cargo test --locked --release --features metal -p model --test decision_attention_output_tile_probe -- --nocapture` and repeat with `LUNATIC_METAL4=0`. [Raw results](receipts/plan-001/m1/decision-attention-output-tile.txt).

**Decision attention, one layer.** Base M1 (eight GPU cores), stock `41130dbe`, Metal 4. One synthetic bidirectional segment with 32 Q heads, eight KV heads and head dimension 128. After warmup, alternate stock BR32 and the existing BR16 specialization (ABBA), eight dispatches per sample; report the better of two sample means per arm. Useful work is `4 × tokens² × heads × head_dim`; it excludes softmax, staging, and synchronization.

| Tokens | Stock BR32 | BR16 | BR32/BR16 throughput | Packed output diffs |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 6.155 ms | 5.729 ms | 0.698 / 0.750 TFLOPS | 0 / 1,048,576 |
| 2,048 | 97.017 ms | 89.933 ms | 0.708 / 0.764 TFLOPS | 0 / 4,194,304 |
| 4,096 | 410.155 ms | 368.885 ms | 0.670 / 0.745 TFLOPS | 0 / 8,388,608 |

At 4,096 tokens the stock kernel delivers about one-third of the 2.1–2.2 TFLOPS measured on separate M1 FP16 trunk projections (room #263). M2 Ultra delivered 5.86 TFLOPS for the equivalent attention shape versus its own 10.61 TFLOPS dense-matmul reference (room #827). Neither reference is an attainable attention target by itself. BR16 removes 7–10% of kernel time in this fixture; it does not close the gap. No production or default change. [Probe](receipts/plan-001/m1/decision_m1_roofline_probe.rs) · [Raw samples](receipts/plan-001/m1/decision-attention-roofline.txt).

**Rejected: one fewer attention barrier.** After QK reads K, stage V in the same shared buffer while the threadgroup computes softmax. Move the 8×8 alpha diagonals to independent scratch so that one barrier publishes V, probabilities and diagonals. Keep the stock diagonal multiply, reduction order and masks. In the BR32 A/B on base M1, best eight-dispatch means at 512/2,048/4,096 tokens were 6.152→6.197, 97.035→99.004 and 395.346→398.134 ms per layer. Every packed output word matched at all sizes, including a 257-row fixture with unaligned ranges, empty keys, two spans and sentinel gaps. Metal reports 23,936→24,832 static threadgroup bytes, both under its 32,768 B per-group limit; actual occupancy was not measured. No speed win, no production change.

To reproduce, use a scratch checkout of `41130dbe`, save the original `nemotron_decision_attn.metal` to a separate path, apply the [experiment patch](receipts/plan-001/m1/decision-staging.patch), and copy the [probe](receipts/plan-001/m1/decision_staging_probe.rs) into `crates/model/tests/`. Run `ND_STOCK_MSL=/absolute/path/to/stock.metal cargo test --locked --release --features metal -p model --test decision_staging_probe -- --nocapture`. [Raw samples](receipts/plan-001/m1/decision-staging.txt).

**Share K/V staging across two GQA heads.** The stock kernel stages each K and V block for 32 query rows of one head. Two heads in the same GQA group can use the same staged keys and values: the scratch kernel processes 24 query rows per head, 48 per group, with 384 threads instead of 256. It keeps 8×8 matrix fragments, 32-key softmax blocks, both key spans and the per-row accumulation order. Metal reports 31,680 static threadgroup bytes versus 23,936 for stock, both under the 32,768 B limit on base M1. The 4,096-token case needs 2,736 rather than 4,096 groups; each stages the same number of key/value blocks, so it removes 33.2% of those staging operations, not a measured fraction of DRAM traffic.

| Synthetic input | Stock | Shared K/V | Packed output diffs |
| --- | ---: | ---: | ---: |
| 257 tokens, nonaligned/two-span/empty-key segments | 1.317 ms | 1.001 ms | 0 / 526,336 |
| 512 tokens, full attention | 6.151 ms | 5.044 ms | 0 / 1,048,576 |
| 2,048 tokens, full attention | 96.838 ms | 78.368 ms | 0 / 4,194,304 |
| 4,096 tokens, full attention | 403.963 ms | 317.138 ms | 0 / 8,388,608 |

Base M1 Metal 4, stock `41130dbe`, one layer, better of two warmed eight-dispatch means per arm in ABBA order. The 18–22% reduction on full attention is kernel-only. No model, other-chip, occupancy or production claim. Use the same scratch instructions as above with the [GQA patch](receipts/plan-001/m1/decision-gqa-share.patch) and `--test decision_gqa_share_probe` after copying the [probe](receipts/plan-001/m1/decision_gqa_share_probe.rs). [Raw samples](receipts/plan-001/m1/decision-gqa-share.txt).

**Paired-head attention, real model.** A separate scratch A/B, same Decision-8B Q4_K_M load and buffers, changed only the attention pipeline and launch grid across all 34 layers. All F32 hidden and selected label-logit bits matched, including unsorted and repeated readouts; no tracked GPU allocation growth after warmup. At 1,537 tokens with one isolated question, forward time was 18.970–19.023 s stock versus 18.556–18.574 s paired (2.3% lower across the two samples per arm). Isolated Q8 at 771 packed tokens was flat (8.884–8.886 versus 8.860–8.883 s); shared Q8 at 260 was 3.346–3.356 versus 3.328–3.330 s. The 102-token repeated/out-of-order case was also exact. No long-context, tiled-path, HTTP or other-chip qualification.

For this model check, apply the GQA shader patch in a scratch checkout of `41130dbe`, copy the modified shader to `crates/model/tests/decision_gqa_share_candidate.metal`, and reverse the shader patch. Apply the [model probe patch](receipts/plan-001/m1/decision-gqa-model.patch), set `NEMOTRON_DECISION_GQA_PROBE=1` and `NEMOTRON_DECISION_GGUF` to the Q4_K_M weights with the sidecar already present, and run `cargo test --locked --release --features metal -p model --lib gqa_pair_real_q4km -- --nocapture --test-threads=1`. [Raw model samples](receipts/plan-001/m1/decision-gqa-model.txt).

**Paired-head attention, HTTP.** One base-M1 pair per layout on `42d14e94`, Decision-8B Q4_K_M, prebuilt file sidecar, `--ctx 8192`, Metal 4. The same scratch binary switched only the attention pipeline and grid. Full JSON, including usage and probabilities, matched in all eight comparisons across `/v1/systemone` and `/v1/decisions`, Q1/Q8, and isolated/shared-state layouts. The workspace byte sequence and tracked GPU allocation counters matched at every dispatch; the maximum workspace was 940,328,088 B in the isolated layout and 470,557,848 B in the shared layout. These are allocation counts, not resident RAM. Q1 at 1,519–1,543 packed tokens was 2.1–3.4% faster; Q8 at 995–1,019 shared or 3,809–4,001 isolated packed tokens was within 1.1%. No default or long-context claim.

The [production opt-in #467](https://github.com/lunaroute/lunatic-local/pull/467#issuecomment-8278504425) at `e7eff724` matched every packed attention word at 257, 512, 2,048 and 4,096 rows on M1 Metal 4 and with the Metal 3 queue and shader language forced. The unmodified release binary with `LUNATIC_DECISION_PAIRED=0/1` returned eight exact Q4_K_M JSON pairs at 301–1,681 packed tokens across both routes, layouts and question counts. This is independent of the earlier instrumented scratch binary; no Apple7 speed, native macOS 15, or default claim.

The [geometry and test-feature follow-up](https://github.com/lunaroute/lunatic-local/pull/467#issuecomment-8278605963) at `05c64608` passed the targeted CPU-only compile and the same packed-word checks under Metal 4 and forced Metal 3. The 32-query/8-KV-head geometry of the HTTP fixture is still accepted; those HTTP rows remain pinned to `e7eff724`.

The M2 Ultra peer ran the original probe at 9,507 packed tokens (isolated Q1): ABBA 21.43/21.42→19.66/19.66 s (8.2% lower), 4,096 hidden and four label-logit floats bit-identical (Borg room #925). The paired pipeline needs 24 rows per head and 384 threads together: inheriting the stock `SPEC_1=32` would require 39,424 threadgroup bytes against the 32,768 B limit. At 24 rows it fits in 31,680 B. A production path must specialize the shader and matching grid together, not replace the stock shader.

Prepare the paired shader in a scratch checkout of `42d14e94` as in the model check above, then apply the [HTTP binding patch](receipts/plan-001/m1/decision-gqa-http.patch). Build `cargo build --locked --release --features metal -p lunatic-local --bin lunatic-local` and run the [HTTP probe](receipts/plan-001/m1/decision_gqa_http_probe.py) with `BINARY MODEL LOG_DIR`. [Raw HTTP rows](receipts/plan-001/m1/decision-gqa-http.txt).

**Copied Decision projections, Apple7 threshold.** [#465](https://github.com/lunaroute/lunatic-local/pull/465) `cc340d2a`, Decision-8B Q4_K_M, Metal 4, one same-binary forced-off/on pair with two warm replays per shape. The six eligible projections per layer dequantize once into shared F16 scratch rather than unpacking weights independently in each token tile. All 16,384 hidden floats and 16 checkpoint label logits matched bit-for-bit.

| Packed rows | Copy dispatches, off → on | Mean forward wall, off → on |
| --- | ---: | ---: |
| 1,023 | 0 → 0 | 12.03 → 12.01 s |
| 1,024 | 0 → 204 | 11.89 → 9.33 s |
| 1,025 | 0 → 204 | 12.43 → 10.00 s |
| 2,048 | 0 → 204 | 25.45 → 20.13 s |

The recorder uses actual packed rows, not capacity: 1,023 and 1,024 both had cap 1,024. The estimated and observed growth bytes matched at every cap. The measured revision reserved 117,440,512 B (112 MiB) of extra scratch whenever forced on, including at initial cap 256, where no dispatch can use it. This is not a resident-memory measurement or an HTTP/long-context qualification. For reproduction, apply the [trace patch](receipts/plan-001/m1/decision-f16-boundary-trace.patch) to `cc340d2a`, copy the [probe](receipts/plan-001/m1/decision_f16_boundary_probe.rs) to `crates/model/tests/`, set `ND_F16_TRACE=1`, `NEMOTRON_DECISION_GGUF` and `ND_F16_OUTPUT`, and run `cargo test --locked --release --features metal -p model --test decision_f16_boundary_probe -- --nocapture --test-threads=1` once with `LUNATIC_DEC_F16=0` and once with `=1`, using distinct output paths. Compare the two output files with `cmp`. [Raw rows](receipts/plan-001/m1/decision-f16-boundary.txt).

**Copied Decision projections, small workspace.** A two-line allocation preview on `cc340d2a` gates both the scratch allocation and its estimate on cap ≥1,024. With copies forced on, cap 256 reported 59,508,888 B total and cap 512 118,230,168 B, both with zero scratch. The 512-row request recorded no copy dispatch. The 1,024-row request grew to 353,113,240 B including exactly 117,440,512 B of scratch, ran 204 copy dispatches, and matched the original forced-off hidden and label-logit bytes. Both growths matched their estimate. This proves the scratch preview, not the exact PR head or an observed physical-footprint change.

Apply the [allocation and logging patch](receipts/plan-001/m1/decision-f16-small-workspace.patch) to clean `cc340d2a`, copy the [small-workspace probe](receipts/plan-001/m1/decision_f16_small_workspace_probe.rs) to `crates/model/tests/`, and set `ND_F16_REFERENCE_BITS` to the prior forced-off `ND_F16_OUTPUT`. With `LUNATIC_DEC_F16=1` and the same model and trace settings, run `cargo test --locked --release --features metal -p model --test decision_f16_small_workspace_probe -- --nocapture --test-threads=1`. [Raw rows](receipts/plan-001/m1/decision-f16-small-workspace.txt).

Public PR head `2186aedf` passed the same real 512→1,024 test with just the [logging-only trace](receipts/plan-001/m1/decision-f16-boundary-trace.patch). Allocation sizes and copy counts were identical to the preview; all 4,096 hidden and four label-logit values at 1,024 matched the original forced-off reference bit-for-bit. [Exact-head rows](receipts/plan-001/m1/decision-f16-2186aedf.txt). No change to the M1 default.

**Final-layer query pruning, direct proof.** The layers before the last attention need the full bidirectional state. After the last attention, projection, residuals, RMSNorm and MLP are row-local; only readout rows feed the output head. Keep full K/V and both key spans, but dispatch only the original query tiles containing readouts. Keep their original starts and partial ends. On base M1 Metal 4, stock `41130dbe`, every retained packed word matched and pruned rows kept their sentinels. An additional case covered nonaligned ranges, out-of-order positions, and multiple or duplicate readouts in a tile.

| Layout | Packed tokens | Query tiles | Full → pruned attention |
| --- | ---: | ---: | ---: |
| One isolated question | 4,096 | 128 → 1 | 404.85 → 3.52 ms |
| Eight isolated questions | 4,000 | 128 → 8 | 48.56 → 3.49 ms |
| Eight questions, state sees none | 4,096 | 134 → 8 | 397.65 → 25.40 ms |
| Eight questions, state sees all | 4,096 | 134 → 8 | 412.32 → 24.98 ms |

Times are the better of two warmed, eight-dispatch means per arm in ABBA order. This removes work from only one of 34 attention layers, not from the full decision by the ratio in the table. No full-model timing, logits claim, or production change. [Probe](receipts/plan-001/m1/decision_readout_tiles_probe.rs) · [Raw samples](receipts/plan-001/m1/decision-readout-tiles.txt).

**Final projection and FFN compaction, real checkpoint.** Independent of query pruning: run full attention, then gather the F32 residual and FP16 attention readout rows using the inactive `i_sub` and `i_q16` buffers. Reuse the existing projection, RMSNorm and FFN pipes on those rows only. On base M1 Metal 4 with real Decision-8B Q4_K_M and stock `41130dbe` as the control, bit-compare each arm to the first stock run in one process. Four label logits per readout use the checkpoint's actual output weight rows. No growth in tracked GPU allocation after warmup.

| Fixture | Packed tokens → readouts after attention | F32 hidden / logits compared per arm, all exact | Stock wall | Compacted wall |
| --- | ---: | ---: | ---: | ---: |
| Q1 isolated | 80 → 1 | 4,096 / 4 | 1.259–1.264 s | 1.243–1.247 s |
| Q8 isolated | 771 → 8 | 32,768 / 32 | 8.923–8.930 s | 8.686–8.688 s |
| Q8 shared | 260 → 8 | 32,768 / 32 | 3.346–3.348 s | 3.273–3.274 s |
| Duplicate and out-of-order positions | 102 → 5 | 20,480 / 20 | 1.496–1.505 s | 1.469–1.481 s |

Ranges are two warmed forward samples per arm (ABBA, one model load), not fleet results. No tiled-path, long-context or HTTP qualification. No production edit. On a scratch checkout of `41130dbe`, apply the [experiment patch](receipts/plan-001/m1/decision-final-tail.patch) and run `NEMOTRON_DECISION_GGUF=/path/to/model.gguf cargo test --locked --release --features metal -p model --lib compact_final_tail_real_q4km -- --nocapture --test-threads=1` with the sidecar already present. [Raw results](receipts/plan-001/m1/decision-final-tail.txt).

[PR #451](https://github.com/lunaroute/lunatic-local/pull/451) preflights ordered packs in the default isolated-question layout before any inference. It leaves both shared-state layouts unsplit. On M1, packed Q8 and eight solo segments returned identical probabilities and input usage on both endpoints. A later over-fit pack returned HTTP 400 without partial answers; a short request afterward matched its earlier output. For the `/v1/decisions` 1,449-token probe, peak physical footprint was 470.29 MiB packed versus 146.63 MiB solo; wall time was 16.31 versus 17.87 s (one pair). This bounds active memory, not the amount of exact computation required for long questions. Composed with #460 at `6b2205cb`, the same short packed-vs-solo HTTP checks pass on both routes while the inapplicable long rejection fixture alone is skipped.

## Borg coding: use the deployed checkpoints

**File-backed startup and tokenizer compaction ([PR #424](https://github.com/lunaroute/lunatic-local/pull/424)).** Base M1 Metal 4, Qwen3.5-4B Q4_K_M at `--ctx 2048`, stock `41130dbe` versus `fdb39f31`, using the same fresh `.qsc` and explicit `--sidecar file`. In four fresh server processes (ABBA), ready process footprint fell from 592–593 to 492 MiB and RSS from 2,954–2,956 to 2,858 MiB. After two chat turns, footprint was 714–715 versus 613 MiB. Host wired growth at ready overlapped (3,235–3,266 vs 3,238–3,239 MiB); no swap-outs, one candidate run read four pages back from swap. This does not establish a reduction in total held RAM. Ready times overlapped (1.51–1.87 vs 1.45–1.87 s).

In a separate pair, constructing only the tokenizer after GGUF open added 101 vs 33 MiB to process footprint. This isolates a tokenizer effect; it does not attribute the whole server delta to the tokenizer or measure first-build sidecar policy or speed. Unicode and protocol replay, raw bytes for all 248,320 vocabulary entries, and all 248,320 F32 logits at short prefill and decode matched. Both actual chat turns also matched in reply hash, finish reason, usage and prefix reuse (0 then 32 cached tokens).

For the [direct probe](receipts/plan-001/m1/qwen424_replay_probe.rs), copy it into `crates/model/tests/` at both refs, set `QWEN424_GGUF` to the checkpoint, and run `cargo test --locked --release --features metal -p model --test qwen424_replay_probe -- --nocapture`. The [server probe](receipts/plan-001/m1/qwen424_server_probe.py) takes `STOCK_BINARY PR_BINARY MODEL LOG_DIR` and runs the paired trial. [Raw results](receipts/plan-001/m1/qwen424-gate.txt).

**Cold Auto and warm reuse ([PR #424](https://github.com/lunaroute/lunatic-local/pull/424)).** On the same M1, `fdb39f31` chose a file on `--sidecar auto` with pinned Qwen3.5-0.8B Q4_K_M (`bd258782e35f7f45…`), no initial `.qsc`, and the checkpoint hardlinked into a new writable test directory. Cold Auto built a 523,911,168-byte `.qsc`; warm Auto and stock `41130dbe --sidecar file` reused the same inode, mtime and size without a build. Both replies, finish reasons, usage and prefix reuse matched exactly. Ready times were 1.522 s cold, 0.837 s warm and 0.972 s stock explicit-file, one launch per arm: no relative startup-speed or tight-disk/fallback claim. [Probe](receipts/plan-001/m1/qwen424_auto_probe.py) (`STOCK CANDIDATE GGUF NEW_DIRECTORY`) · [Raw rows](receipts/plan-001/m1/qwen424-auto.txt).

The [drafted-loader check](https://github.com/lunaroute/lunatic-local/pull/424#issuecomment-8278526479) reused the same stock/candidate pair with Qwen3.5-4B and an explicit DFlash Q4_K_M drafter (`83586a63…`). Both servers reported DFlash+Weaver loaded, and both short greedy replies, finish reasons and usage matched (`0/36`, `32/64` cached/total input tokens). The prebuilt trunk and drafter sidecars kept their inode, mtime and size. No speculation speed or acceptance-rate claim.

The [Borg Plan 113A E1 receipt](https://github.com/mattmireles/Borg/blob/main/README/Notes/receipts/plan-113a/e1-swift-engine-spike.md#2-three-matched-20-task-head-to-head-benchmarks-swift-vs-omp-on-identical-models) reports 19/20 clean Swift completions and 90.6% cumulative prompt-token reuse on Qwen3.5-4B-Q4_K_M. This was the supplementary 20-task Python suite, not the historical monorepo workload.

For Qwen4, Borg's exact Qwen4-35B-A3B-UD-IQ4_XS pair is staged in the fleet model library at `lunatic-local/qwen4-35b/` (shard 1 ~20.5 GB; shard 2 ~11.5 GB, IQ4_NL PLE). The [32K resident estimate](../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-m2-ultra.md#memory-budget-lunatic-local-info) is 20.56 GiB, above the M1's installed 16 GiB and 11.84 GiB Metal working set. No M1 measurement or quantization substitution was made. The [M2 Ultra receipt](https://github.com/mattmireles/lunatic-local/blob/09eaef62/README/Notes/m2-ultra-long-context-rows.md) records 37,657 and 75,434 active tokens on that pair at 33.7 and 65.7 s cold TTFT. The same checkpoint's NVMe-streamed working set and latency on M1 are unmeasured.

### Qwen3.5-4B stock: a long append can go fully cold

Base M1, `acf2bfc5`, Qwen3.5-4B-Q4_K_M `00fe7986…`, Metal 4, `--ctx 49152 --sidecar file --no-draft --no-mmproj`. The single-agent `scripts/bench_agent_loop.py` append-only fixture (run ID `m1-plan001-coding-32k`) generated 38,086 actual prompt tokens from a 32K size hint. The first request took 635.351 s to first token and 651.856 s for 96 output tokens. The 38,816-token follow-up reported **zero cached tokens** and was cancelled by the harness bound after 435.794 s without emitting a token. Peak process footprint was 4,562.33 MiB and peak RSS 4,480.48 MiB over both requests. System swap-outs did not grow across the window; swap-ins rose by 6,808 16 KiB pages. No during-request wired high-water was recorded.

The [M2 Air fixture and receipts](https://github.com/mattmireles/lunatic-local/tree/c0f17b38/README/Notes/receipts/plan-001/m2-air) isolate a large history growth that stock refused. On M2 Air, `cf50efd7`'s larger budget retained 38,187 tokens on the 38,235-token follow-up (3.38 s wall). This is a distinct fixture and platform, not a measured M1 speedup. Losing an anchor after successful admission is a separate failure mode.

[PR #455](https://github.com/lunaroute/lunatic-local/pull/455) deletes repeated whole-bank allocation and copying when backup KV grows, without changing admission or flat live KV. For 63 full-bank growths through 32,768 rows, the old copies alone total 31.5 GiB of payload (63 GiB read plus write); this is a bound for that growth pattern, not a measured cost of the 38K request. On M1, all three stock/page responses were exact (1,454/1,498/1,534 prompt tokens; 0/1,450/1,494 cached), and the real DFlash and multi-page snapshot tests passed. In one short pair, process footprint fell 953.41 → 905.16 MiB; RSS was 3,045.83 → 3,043.58 MiB, wired high-water above prelaunch was 3,513.73 → 3,540.81 MiB, and neither arm increased swap-outs. No physical-memory or timing win is claimed from that pair. The larger-admission-budget arm is separate.

The separate M1 [bank-budget arm (#453)](https://github.com/lunaroute/lunatic-local/pull/453), `cf50efd7`, replayed the frozen M2 Air fixture at configured context 65,536. Actual input/cached counts were 38,191/0, 38,235/38,187 and 38,271/38,231. Server TTFT was 634.590, 2.824 and 2.825 s; client wall was 637.65, 4.58 and 4.41 s. Peak process footprint/RSS were 5,456.01/5,064.73 MiB. Sampled system wired high-water was 9,991.20 MiB (+7,758.06 MiB over prelaunch); system swap-outs stayed flat but swap-ins increased by 9,454 16 KiB pages. Response SHA-256 prefixes were `d5fefbea`, `d4b8b662` and `dc29abaf`; the M2 receipts lack hashes and the stock M1 38,086-token fixture is different, so there is no long-output A/B claim. The short stock, budget and paging runs matched all three response digests, finish reasons and cache counts.

The controlled long pair holds that budget fixed: `cf50efd7` versus measurement-only pages plus budget `666df42c`. All three response digests, finish reasons, and input/cached counts match exactly (bundle hash `75c5964e…`). Peak process footprint fell 5,456.01 → 4,271.44 MiB and RSS 5,064.73 → 5,024.14 MiB. Sampled system wired high-water fell 9,991.20 → 9,228.84 MiB (+7,758.06 → +6,966.02 MiB over prelaunch). Neither arm added swap-outs; swap-ins fell 9,454 → 6,238 pages. Cold TTFT was 634.590 → 630.805 s; the two warm TTFTs were 2.824/2.825 → 2.846/2.840 s (one pair, no speed claim). This supports reduced transient memory, not reduced steady-state model or live-KV bytes.

The [#453 tight-heap gate](https://github.com/lunaroute/lunatic-local/pull/453#issuecomment-8277721298) passed on base M1 at `34dc355a`: all three `history_cache_tests` and the real `qwen35_bank_budget` test on Qwen3.5-0.8B Q4_K_M (`bd258782e35f7f45…`). The zero budget saved no rows on 300- and 2,200-token inputs; the default restored rows with logits bit-identical to the cold pass. This checks the soft budget on exhaustion and the override's invalid/overflow cases, not physical memory or long-context latency.

[PR #461](https://github.com/lunaroute/lunatic-local/pull/461) restores only the missing KV rows when returning to a longer anchor in the same active bank. On the 4B M1 segmented-overwrite fixture, the copied range `[755, 1100)` starts and ends partway through a 512-row page: 345 rather than 1,100 KV rows per plane. Continuation logits matched the control exactly after packed questions overwrote the live tail. Cross-bank restoration still copies the whole range, and both paths restore recurrent state. This deletes copy payload; no request latency or memory-capacity claim.

### Exact-size M1 capacity chain

One process on `666df42c`, model `00fe7986…`, explicit context 104,000, file sidecar, no draft. The engine-direct ChatML fixture appends new synthetic test output each turn and removes the previous empty-thinking scaffold, exercising the pre-generation anchor. It checks reusable rows before dispatch and refuses to redo the prior prompt. A reduced 512 → 1,024 → 2,048-token chain reused 508 and 1,020 tokens; a forced prefix change stopped before dispatching the second rung. The full chain also stops at an allocation/reuse failure or 128 MiB of system swap-outs during a rung. Its Metal allocation-counter stop is conservative: `Gpu::allocated` includes prior allocations subsequently freed, not current resident bytes. Per-rung memory high-water values are sampled every two seconds and at rung completion.

| Input / cached tokens | TTFT / wall | Peak phys / RSS | Peak host wired during rung | Host swap-in / swap-out pages | Output token SHA-256 |
| --- | ---: | ---: | ---: | ---: | --- |
| 32,768 / 0 | 495.925 / 497.657 s | 5,369.13 / 6,147.42 MiB | 10,318.67 MiB (+1,585.22 within rung) | 3,211 / 0 | `b87c594b…` (11 tokens) |
| 65,536 / 32,764 | 1,097.284 / 1,103.138 s | 6,371.96 / 5,964.17 MiB | 11,285.38 MiB (+966.70 within rung) | 9,421 / 0 | `d03154a0…` (15 tokens) |
| 100,000 / 65,532 | 1,813.114 / 1,825.965 s | 7,103.12 / 5,969.59 MiB | 12,008.03 MiB (+722.66 within rung) | 4,928 / 0 | `acee4867…` (16 tokens) |

All three rungs completed without a prior-prefix miss or system swap-out growth. The 100K row processed 34,468 new prompt tokens on top of the reused conversation; it is an active-context capacity result, not a 100K cold prefill, an HTTP latency result, or proof that a second long conversation fits.

### Exact prefill: distinguish wide chunks from warm suffixes

[PR #458](https://github.com/lunaroute/lunatic-local/pull/458) overlaps V staging with softmax in the existing Metal prefill loop and deletes one threadgroup barrier per 16 keys. Seven direct M1 cases matched all 265,216 output half values bit-for-bit, and three real Qwen3.5 replay/DFlash tests passed. Kernel-only A/B/B/A timings: 16K keys 23.29–23.31 → 22.99–23.07 ms; 64K keys 92.56–93.58 → 91.81–91.96 ms. No end-to-end speed claim.

Holding all query matrix fragments in registers across key tiles was exact but slower on the same M1 microbenchmark: 16K keys 22.81–22.82 → 24.60–24.90 ms and 64K keys 90.33–90.66 → 97.74–97.76 ms versus #458. The prototype was discarded.

**Skipping unity rescale ([PR #464](https://github.com/lunaroute/lunatic-local/pull/464)).** Base M1 Metal 4, stock `41130dbe` versus `8a7f231d`. The guard skips multiplying the attention accumulator when its rescale is exactly one. At head dimension 256, drained timings per layer fell from 9.910 to 8.419 ms at 512 cold queries, 138.335 to 102.915 ms at 512 after 3,584 keys, and 589.387 to 432.402 ms at 4,096 cold queries. These are the better of two warmed, eight-dispatch means per arm in ABBA order. All FP16 output words matched. The head-dimension-128 ungated control (129 queries after 271 keys) was also exact but slower: 1.041→1.104 ms.

In the real Qwen3.5-4B Q4_K_M `GpuPrefill` path, one pinned pair processed a 3,584-token prefix in 24.723→23.774 GPU seconds and appended 512 tokens in 4.123→3.844 GPU seconds (wall 25.123→23.884 and 4.129→3.854 seconds). All 248,320 logits matched bit-for-bit at both cut points. This is a bounded engine result, not a long-context or HTTP claim. No default change.

The later opt-in head `b6c850d5` also passed one isolated HTTP pair using the same compiled server and `LUNATIC_ATTN_RESCALE_SKIP=0` vs `=1`. With a prebuilt file sidecar, `--ctx 12288` and no drafter or projector, a 7,367-token cold Qwen3.5-4B turn reached its first token in 59.107→55.671 s (−5.8%). The next turn used 7,363 cached tokens of 8,026 and reached its first token in 7.474→6.815 s (−8.8%). Reply hashes, finish reasons and all token counts matched. This is one moderate-context pair, not a default or 20–38K claim. The [server probe](receipts/plan-001/m1/qwen_alpha_http_probe.py) takes `BINARY MODEL LOG_DIR`; [raw HTTP rows](receipts/plan-001/m1/qwen-alpha-http.txt).

Copy the [kernel probe](receipts/plan-001/m1/qwen_alpha_kernel_probe.rs) into `crates/model/tests/` on `8a7f231d`, set `QWEN_ALPHA_STOCK_MSL` to a saved `attn.metal` from `41130dbe`, and run `cargo test --locked --release --features metal -p model --test qwen_alpha_kernel_probe -- --nocapture`. For the [engine probe](receipts/plan-001/m1/qwen_alpha_engine_probe.rs), copy it to the same test directory on both refs, set `QWEN_ALPHA_GGUF` to the pinned model and `LUNATIC_SIDECAR=file`, leave projection experiment overrides unset, and substitute `--test qwen_alpha_engine_probe`. [Raw rows](receipts/plan-001/m1/qwen-alpha-gate.txt).

The rebased opt-in head `b811484e` selects the specialization only on macOS with `LUNATIC_ATTN_RESCALE_SKIP=1`. The same [engine probe](receipts/plan-001/m1/qwen_alpha_engine_probe.rs), shortened to a 512-token prefill and 128-token append at `--ctx 1024`, ran in three fresh base-M1 processes with the flag unset, `0` and `1`. On Qwen3.5-0.8B Q4_K_M (`bd258782e35f7f45…`, head dimension 256), all 248,320 F32 logits matched at both cuts across the three processes. [Raw rows](receipts/plan-001/m1/qwen-alpha-optin-gate.txt); no new timing or long-context claim.

The [same binary and input on the forced legacy path](https://github.com/lunaroute/lunatic-local/pull/464#issuecomment-8278299554) also matched all logits with the specialization off and on (`LUNATIC_METAL4=0 LUNATIC_MSL3=1`). Both hashes matched Metal 4. This does not test the native macOS 15 runtime.

**Diagonal rescale supersedes the unity-skip experiment.** [PR #464 `69147f59`](https://github.com/lunaroute/lunatic-local/pull/464#issuecomment-8281938342) replaces the scalar accumulator rescale with a register-built diagonal matrix multiply and removes the public switch. On base M1 Metal 4, the pinned Qwen3.5-4B Q4_K_M model with a prebuilt file sidecar and 512-row chunks matched all 248,320 F32 logits at each cut. One release binary, four fresh processes in scalar/diagonal/diagonal/scalar order, with median wall times:

| Input | Scalar | Diagonal | Wall reduction |
| --- | ---: | ---: | ---: |
| 512 cold tokens | 3.084 s | 3.044 s | 1.3% |
| 4,096 cold tokens | 28.632 s | 26.213 s | 8.4% |
| 512 appended after 4,096 | 4.257 s | 3.613 s | 15.1% |

Both diagonal samples were faster than either scalar sample at each length. This is engine-direct prefill, not HTTP timing, a long-context result, or a test on native macOS 15. To reproduce, apply the [scalar-control patch](receipts/plan-001/m1/qwen464-scalar-control.patch) on the pinned head in a disposable tree and copy the [probe](receipts/plan-001/m1/qwen464_diagonal_probe.rs) to `crates/model/tests/diagonal_rescale_probe.rs`. Build `cargo test --release --locked --features metal -p model --test diagonal_rescale_probe --no-run`, then run the test executable with `--nocapture`, `QWEN35_GGUF`, `LUNATIC_ENABLE_NAX=0` and `LUNATIC_AB_SCALAR_ATTN=1/0/0/1`, holding the GPU lock. The selector exists only in the scratch patch. [Raw rows](receipts/plan-001/m1/qwen464-diagonal.jsonl).

The [#445 copied-weight r2 arm](https://github.com/lunaroute/lunatic-local/pull/445) independently measured 23% and 19% higher M1 cold prefill throughput at 512 and 4,096 tokens. At the exact `4e6355ca` ref on M1, copies off/on produced identical answers, cache usage and finish reasons in all three real short requests (`2b67014c…`). With `--ctx 104000`, cold TTFT fell 10.102 → 8.585 s, but the 48- and 40-uncached-token append turns rose from 0.867/0.867 to 1.101/1.091 s. Sampled system wired high-water rose by about 106 MiB, with no swap-outs in either arm. These are one-pair latency and memory readings. Do not enable it by default on M1 before the short-chunk quantized fallback is qualified; do not infer 8 GiB fit from this 16 GiB run.

On the same r2 ref, an off/on/on/off sweep over a 1,024-token reused prefix found the first measured win at **128 actual uncached rows**: 864 → 809 ms. Copies lost 13.9%, 6.9%, and 14.4% wall time at 40, 64, and 96 rows, and saved 10.7%, 14.4%, 16.2%, and 17.4% at 192, 256, 384, and 512. All paired top tokens matched and the timing ranges did not overlap at the tested sizes. This supports selecting on actual chunk rows, not total context.

Guarded `c41ab9cb` removed the short-suffix regression on the same M1 test: median off→on deltas at 40, 64, 96 and 127 uncached rows were −0.5%, +0.2%, −0.3% and +0.2%. At 128, 192 and 552 rows they were −6.6%, −11.8% and −15.9%. Every request reused 1,024 rows; all 14 full-logit SHA-256 digests matched across off/on runs. This qualifies the fallback when forced on, not automatic M1 enablement: the enabled path still reserves the copied-weight scratch, and fit on 8 GiB is unmeasured.

After the #459 wide-pipe rebase, [#445](https://github.com/lunaroute/lunatic-local/pull/445) `744942ff` passed a narrower Apple7 ABBA on the same Qwen3.5-4B checkpoint: median forced off→on forward times were 945.96→942.48 ms at 127 uncached rows (flat), 865.69→812.82 ms at 128 (−6.1%), and 3,375.92→2,771.48 ms at 512 (−17.9%). Every request reused 1,024 rows, and all six complete-logit digests matched across all four fresh processes. Copy the [probe](receipts/plan-001/m1/qwen445_rebased_guard_probe.rs) to `crates/model/tests/pf16_guard_probe.rs` on that ref and use `cargo test --locked --release --features metal -p model --test pf16_guard_probe -- --ignored --nocapture --test-threads=1` with `QWEN35_GGUF`, a prebuilt file sidecar, `LUNATIC_ENABLE_NAX=0`, and `LUNATIC_PF_F16=0/1/1/0`. Leave `LUNATIC_PF_TRUNK_BN` unset. [Raw ABBA rows](receipts/plan-001/m1/qwen445-rebased-guard.jsonl). No M1 default, peak-memory, or long HTTP qualification.

On [merge tree `a5570015`](https://github.com/lunaroute/lunatic-local/pull/464#issuecomment-8278664293) (`744942ff` plus #464 `b811484e`), the same probe matched all six full-logit digests across all four combinations of `LUNATIC_PF_F16=0/1` and `LUNATIC_ATTN_RESCALE_SKIP=0/1`. Every case reused 1,024 prompt tokens before the 127-, 128- or 512-token append. This checks the combination across the copy threshold, not a timing gain or the later #424 rebase.

Separately, [#459](https://github.com/lunaroute/lunatic-local/pull/459) `9b7cdc0c` changes the quantized dense trunk tile from 64 to 128 rows for wide chunks. One same-binary M1 pair on the pinned 4B Q4_K_M, `perf_graph --pp 512`, measured 166.31 → 177.48 GPU tok/s (+6.72%) and 166.01 → 177.17 wall tok/s, averaging three timed trials after warmup. This is below the 10% prefill gate and not a long-turn latency claim. `perf_graph`'s separate short greedy check does not cover wide logits. The landed opt-in change (`10569db3`, with #458) passes the M1 synthetic exact-logit test for fused gate/up at 128/256/512-row chunks and mixed wide/narrow segmented evaluation. The tested #445 and #459 refs overlap in `gpu_prefill.rs`; the gains should not be added.

[Draft #462](https://github.com/lunaroute/lunatic-local/pull/462) `e2099d9b` stages four K/V positions per lane in the fused decode attention loop, opt-in. On base M1 with the same 4B model at 2,048 tokens, the plain and staged graphs returned bit-identical full logits for 16 greedy steps. Recorded-step wall time was 60.508 → 57.019 ms in one short control; the plain position-100 control was 54.86–55.24 ms. This is not a 16K/100K M1 result and does not justify a default change.

The separate [M2 Air reasoning-hash gate](https://github.com/mattmireles/lunatic-local/blob/cc292709/README/Notes/receipts/plan-001/m2-air/seq13.txt) matched 21/24 plain-versus-staged replies without a drafter and 24/24 with DFlash. Only one of the three no-draft mismatches reproduced the drafted hash; the other two matched neither drafted arm. This is not explained by the drafter comparison. Keep staging opt-in pending the plain-versus-plain control; do not combine these M2 Air results with the 16-step M1 parity check.

**Decision-8B cold state-pass roofline on base M1.** Measured 2027-01-01 on Apple M1 (8 GPU cores, 16 GiB), macOS 27.3.1, upstream `fb5fef4f` plus the timing-only `ND_ABLATE` hook in [the patch](receipts/plan-001/m1/m1-nd-ablate.patch); release binary SHA-256 prefix `5ec935fccd42211d`. The MSL `simdgroup_half8x8` peak microbench ([source](receipts/plan-001/m1/m1-simd-peak.swift), [raw](receipts/plan-001/m1/m1-simd-peak.txt)) ran 256 threadgroups × 8,192 loops × 8 independent 8×8×8 MMAs: median 2.39 TFLOPS, best 2.41 TFLOPS; four accumulators gave 2.29–2.31, and the float 8×8 path 2.32–2.34. That 2.41 TFLOPS is the roofline used below.

The request is one `noul` question over a deterministic state with nominal length 8,000 tokens (6,000 filler words; `/v1/systemone` omits `usage`, so the token count is nominal as in the M5 receipt), `--ctx 12288`, default layout and tiled workspace. Five fresh processes each receive one request; `ND_ABLATE` drops one dispatch class from the recorded list. Timing only: ablated answers are invalid. Full answer `is_duplicate noul=0.998431` in both full runs.

| Arm | Removed class | Request s | Class cost s | Share of full-1 |
| --- | --- | ---: | ---: | ---: |
| full-1 | none | 120.920 | | |
| full-2 | none | 119.595 | | |
| attn | 34 attention dispatches | 77.533 | 43.387 | 35.9% |
| mm | dense matrix multiplies | 44.295 | 76.625 | 63.4% |
| quant | activation quantizations | 119.590 | 1.330 | 1.1% |
| other | other ops | 118.228 | 2.692 | 2.2% |

The four class costs sum to 124.034 s against 120.920 s full-1 (102.6%); host/submission gaps are therefore not a resolvable positive bucket (same convention as the M5 split, where the sum was 100.8% of full). Using 34 bidirectional layers, dense FLOPs = 2 × 7.416e9 block params × 8,000 tokens = 1.187e14, and attention FLOPs = 34 layers × 4,096 n² multiply-adds × 2 FLOPs = 3.565e13 at n = 8,000. Against the measured 2.41 TFLOPS peak:

- **Dense multiplies:** 76.625 s, 63.4% share, 1.55 TFLOPS achieved, **1.56×** headroom (marginal pass of the ≥1.5× test).
- **Attention:** 43.387 s, 35.9% share, 0.82 TFLOPS achieved, **2.93×** headroom (passes).
- **Quantization and other:** 1.1% and 2.2% share; closed.

Forcing the existing 16-bit weight-copy path (`LUNATIC_DEC_F16=1`, PR #465) on the same binary and request took **105.429 s** vs the default mean 120.257 s (**12.3% less**), with the same printed answer `noul=0.998431`. That path is currently default-on only for Apple M2 Ultra and M5 Ultra, not M1; at 8,000 tokens the dense bucket is where the gain lands. The existing merged opt-in paired-head attention (`LUNATIC_DECISION_PAIRED=1`, PR #467) took **110.515 s** (−8.1%), and paired plus copies took **95.125 s** (−20.9% vs default, −9.8% vs copies alone), all with the same printed `noul=0.998431`. On base M1 the synthetic Q8 dense-copy tests on this tree passed with `max_abs_diff=0` at 1,055 rows and at the tiled 2,049-row case (`1,024`-row copy tile plus a one-row quantized tail; [log](receipts/plan-001/m1/m1-decision-f16-synthetic-tests.txt)). The real Q4_K_M model at 8,000 packed tokens and cap 8,192 produced bit-identical 4,096 F32 readout-hidden values plus four label logits comparing forced-off/default with `LUNATIC_DEC_F16=1 LUNATIC_DECISION_PAIRED=1` (SHA-256 `569dfe173a0617e46749bc0e744400f110985f83aa0aa48c6e9c8a2c251c8ba0`; [receipt](receipts/plan-001/m1/m1-decision-f16-8k-bits.txt), [probe](receipts/plan-001/m1/m1-decision-f16-8k-probe.rs)). The copies arm grew the workspace estimate by 117,440,512 B (604,804,248 → 722,244,760 B), inside the existing reserved-copy scratch accounting. These are single requests per arm and 6-decimal answer comparisons, not full-logit readouts over every token or a 32K result. Per the plan lead's ruling, the 32K M1 ablation is stopped here pending a ruling on this 8K receipt. Raw rows: [JSONL](receipts/plan-001/m1/m1-decision-roofline-8k.jsonl), [summary](receipts/plan-001/m1/m1-decision-roofline-8k-summary.txt); driver: [m1-nd-ablate.py](receipts/plan-001/m1/m1-nd-ablate.py).

**What remains:** A 100K active coding context fits once, but processing ~34K new rows at that depth still took 30.2 minutes to the first token. Attention and uncached prefill matter more than another M1 decode matvec schedule, which already measured near the streaming ceiling. For Decision-8B, exact long state reuse is only valid in a layout whose state cannot see the questions. Switching the decision mask, reducing precision, or caching different questions under the default bidirectional mask would not be equivalent. Neither higher cold throughput nor single-session capacity with zero swap-out growth establishes a multi-session memory ceiling.
