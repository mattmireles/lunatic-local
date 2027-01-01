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
