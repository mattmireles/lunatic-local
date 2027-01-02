# M1 mini (16 GiB) — Plan 003 CPU reference receipt

**Host:** M1 Mac Mini, Apple M1 (8 cores), 16 GiB, macOS 27.3.1.
**Date:** 2027-01-02 PT. **Branch:** `plan/003-bonsai-ptq10` (base `d3a4629e22195eab76db4557c7ed15984190c87f`, merged `coord/plan-003-metal` at `6c44eedb` and `da295502`).
**Lane:** independent verification only — no host/codec/fold files, no plan edits, no engine integration.

## Checkpoint (SHA-verified on this Mac)

- `/Users/mattmireles/GitHub/models/bonsai-2.5-27b/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`
- 5,993,834,848 bytes; SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` — matches the plan pin.
- GGUF v3, `general.architecture = qwen35`, `general.file_type = 143`, 851 tensors / 48 KV entries.
- Type histogram: 402 × type 143 (PTQ1_0), 449 × type 0 (F32). All 401 `prism.hadamard.weight_names` are PTQ1_0; the 402nd PTQ1_0 tensor is `token_embd.weight` ([5120, 248320], inverse-after-lookup).
- Tensor bytes: PTQ1_0 5.474 GiB + F32 0.098 GiB = **5.572 GiB** resident weights (file 5.58 GiB).
- `prism.hadamard.*`: version 1, block 1024, `normalized-sylvester-walsh-hadamard`, axis `input-last-dimension`, sign_mode `explicit`, sign_widths [5120, 6144, 17408] (28,672 values, all ±1, exact sum match), inverse_weight_names [`token_embd.weight`], `gdn_v_grouped = true`.

## Pinned Prism CPU reference (reproduced on this Mac)

- Runtime: `PrismML-Eng/llama.cpp` tag `prism-b12397-30256a2` (commit `30256a29ac568755d53fc5ee2eea3facd0a780a9`), shallow clone at `/Users/mattmireles/GitHub/prism-reference/prism-llama`.
- Build: `cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=<Xcode clang> -DCMAKE_CXX_COMPILER=<Xcode clang++> -DCMAKE_OSX_SYSROOT=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX26.2.sdk -DGGML_METAL=OFF -DGGML_BLAS=OFF -DGGML_CUDA=OFF` then `llama-completion`, `llama-bench`, `llama-perplexity`. The CommandLineTools SDK on this Mac is broken for C/C++ linking (`libSystem.B.tbd` declares `arm64e.x1-macos`, rejected by Apple clang 17); the Xcode 26.2 SDK sysroot works.
- `llama-completion --version` → `version: 0.7.0-dev (build 1, commit 30256a2)`.

### Greedy smoke (CPU, `-ngl 0`, `--temp 0`)

Prompt `def fibonacci(n):`, 32 tokens, non-interactive. Output fragment:

```
    elif n == 1:
        return 1
    else:
```

This establishes a successful load and decode only — not correctness of the full model or the fold. Timings: load 15.3 s, prompt eval 2.16 tok/s (4 tokens), eval 5.00 tok/s (31 tokens), `graphs reused = 30`. Interactive run: load 18.8 s, prompt eval 5.51 tok/s, eval 4.17 tok/s, output prefix `<think>\nThe user has started writing a`.

## Shared 32K fixture verification (CPU, this Mac)

Fixtures staged by the coordinator at `/tmp/p003-common-JagllPqZ` (SHA256SUMS `aa7f0a5716e00a4469c7ea4992ee56bc2511eb71d067fd1b0a0c265860c5e783`, all nine files `OK` under `shasum -a 256 -c`). Command:

```
python3 -B README/Notes/receipts/plan-003/trials/verify_fixture.py /tmp/p003-common-JagllPqZ <pinned bonsai.gguf>
```

Result: **`Shared inputs verified for eight decode and seven prefill shapes.`** The checker recomputes all 15 post-rotation digests from the raw activations and the GGUF sign vectors (including the ssm_out grouped-GDN `[128,16,3] → [128,3,16]` permutation and the block-1024 signed Hadamard with division by 32) and matches them against the frozen M2 projection records and `rotated.tsv`.

## Independent Prism CPU replay of the frozen reference (this Mac)

Snapshot staged by the coordinator at `/tmp/p003-gold-53uUWuMH` (SHA256SUMS: `reference.json` `3e5eb25a5634373d8b020ad968f90658b5e785cccedbf7cfc306e97e017eed92`, `consecutive-list.f32.gz` `dfe65099…`, `serialization-vectors.f32.gz` `95a34647…` — all `OK`). Replay tool: `replay.cpp` in this directory (scratch provenance, not part of the engine) built against the pinned runtime; case binaries extracted from `reference.json`. Machine-readable results: `replay-results.json` in this directory (both batches plus the single-batch negative control; hashes of the model-derived binaries, which are not committed).

**Case 0 — consecutive-list** (134 prompt tokens, `cached_prefix_tokens = 0`, 64 greedy steps):

- prefill cosine = **0.999995** (gate ≥ 0.9999)
- top-1: model 220 = reference 220 — **match**
- margin: model 7.456 vs reference 7.457; max abs diff 0.0613
- **greedy steps matched: 64/64, first_diff = -1**

**Case 1 — serialization-vectors** (1,161 prompt tokens, `cached_prefix_tokens = 1095`, 64 greedy steps). The cached prefix must be decoded in `n_batch = 512` ubatches (512+512+71), exactly as the reference capture did:

- prefill cosine = **0.999993** (gate ≥ 0.9999)
- top-1: model 328 = reference 328 — **match**
- margin: model 6.259 vs reference 6.264; max abs diff 0.0831
- **greedy steps matched: 64/64, first_diff = -1**

Both frozen cases reproduce on the M1: cosine ≥ 0.9999, top-1 match, 64/64 greedy tokens identical, including the multi-chunk prompt with cached continuation.

**Negative control and sensitivity check (corrected).** An earlier `single-prefix` run reported cosine 0.981511; that run was invalid — `llama_batch_ext_add_token` returns -1 when the batch is full (`n_tokens_max = llama_n_batch(ctx) = 512`), and the pre-fix `replay.cpp` ignored the return value, silently dropping 583 of the 1,095 prefix tokens. The 0.981511 figure was a truncated-input error, not a batch-numerics effect, and is withdrawn. The corrected `replay.cpp` fails closed on a bad `add_token`/`set_pos`/`set_output_logits` return; with the default `n_batch = 512` the oversized call now aborts with `fatal: llama_batch_ext_add_token returned -1 at token 512`. A valid single-prefix comparison uses `n_batch = 2048`, `n_ubatch = 512` (one call for the 1,095-token prefix, internally split into 512+512+71 ubatches) versus `chunked` at the same capacity; see `replay-results.json` for the digest comparison. `mode=no-cache-boundary` (512+512+137, no cache boundary) matches `mode=chunked` on the reported metrics (cosine 0.999993, max_abs_diff 0.083089).

## Top-2 margins (Bonsai, CPU, this Mac)

`llama-perplexity -m <bonsai.gguf> -f <20,000-byte head of crates/quant/src/dequant.rs> -c 512 --save-all-logits /tmp/corpus.logits -ngl 0`

Corpus SHA-256: `6007fccc142048e91d785aea76c9d74c06028785cf2208190626e5a049f977b3`. Final estimate PPL = 2.1049 ± 0.06661. Format check (header included): magic `_logits_` (8 B) + `n_ctx` i32 + `n_vocab` i32 + `n_chunk` i32 + `n_chunk × n_ctx` i32 token IDs, then per chunk per sequence `n_token = n_ctx − n_ctx/2 − 1 = 255` records of `nv = 2·⌈n_vocab/2⌉ + 4 = 248,324` uint16 (scale f32, min_log_prob f32, then n_vocab uint16). Scored positions = **3,825** (15 chunks × 255), verified against the file size.

- min top-2 margin: **0.0046** (4 of 3,825 positions below 0.01)
- median margin: **5.15**
- p05: 0.322, p01: 0.078
- fraction < 0.01: 0.0010; fraction < 0.1: 0.0120

Scope: this 20 KB Rust corpus only. It does not generalize to all coding, and it is not the frozen-reference margin — the frozen prompts and their margins come from the M6 row-3 freeze (case 0 observed_min_margin 2.83005, case 1 4.36077).

## M1 Prism Metal backend (Bonsai 2.5 27B PTQ1_0, this Mac)

Pinned Prism runtime rebuilt with `GGML_METAL=ON` (same tag/commit, Xcode 26.2 SDK sysroot). `llama-bench -m Ternary-Bonsai-2.5-27B-PTQ1_0.gguf -p 64 -n 16 -r 1 -ngl 99`:

- `ggml_metal_device_init: GPU family: MTLGPUFamilyMetal4 (5002)`, `has tensor = false` (no NAX on Apple7), `recommendedMaxWorkingSetSize = 12713 MB`
- pp64: **30.38 tok/s**; tg16: **6.08 tok/s**
- Load 2.2–3.6 s (vs 15–18 s CPU); greedy output coherent (`return 0 / elif`)
- Process phys_footprint after load: **5,090 MB** (`footprint`, 16 KiB pages) — below the 5.57 GiB tensor bytes, consistent with no-copy Metal mapping
- Prefill on a 1,240-token prompt: **27.82 tok/s** (35.94 ms/token)
- The earlier "~6,100-token prompt did not finish in 400 s" observation was a muddle of two runs that both exceeded their timeouts (see the bounded diagnostic below); no timed full result exists for either.

## Bounded prefill diagnostic (this Mac, Prism Metal, same checkpoint, fixed prompt text)

Prompts built from the same Fibonacci base text, `/tmp/p{1k,2k,4k,6k}.txt`, `-n 1`, `-ngl 99`, under `/tmp/qween-gpu.lock` + `heavy.sh --quiet`. Footprint sampled from the `llama-completion` child; wired/swap from `vm_stat`. Token counts verified with the pinned Prism CPU vocabulary-only counter (`/tmp/p003-count-5yOMZoIk/count`, model = pinned Bonsai GGUF):

| Prompt | Bytes | Tokens | Prompt eval | tok/s | ms/token | Footprint | Δ swapouts | Δ wired pages |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| p1k | 3,008 | 992 | 37.68 s | 26.33 | 37.98 | ~5,090 MB | n/a | +138,000 (first load) |
| p2k | 6,016 | 1,984 | 75.59 s | 26.25 | 38.10 | ~5,090 MB | n/a | n/a |
| p4k | 12,032 | 3,968 | 143.23 s | 27.70 | 36.10 | ~5,095 MB | 4,844 | −4,762 |
| p6k | 18,048 | 5,952 | 221.28 s | 26.90 | 37.18 | ~5,100 MB | 35,128 | +2,681 |

The prefill rate is constant (~26–28 tok/s) across the four measured sizes with a flat footprint. The `Δ swapouts` are cumulative host-counter deltas, not per-run attribution; the p4k/p6k runs recorded 4,844 and 35,128 swapouts, so they are excluded from clean performance and memory claims, and `vm_stat` samples do not prove cause.

**Correction of the earlier "~6,100-token prompt did not finish in 400 s" observation.** That observation was a muddle of two separate runs, neither of which produced a timed full result:

- `/tmp/longprompt.txt` (37,600 bytes, **12,400 tokens**, created 03:01:55): the first memory measurement, `-n 32`, killed at the 300 s tool timeout. At the measured ~26.9 tok/s it needs ~461 s.
- `/tmp/8kprompt.txt` (61,100 bytes, **20,150 tokens**, created 03:23:36): the second run, `-n 16`, killed at the 400 s tool timeout. At the measured ~26.9 tok/s it needs ~750 s.

My "~6,100-token" label was wrong for both. There is no evidence of a memory wall, an Apple7 fault, or a length-dependent kernel collapse; the runs simply exceeded their timeouts. No timed full result exists for either prompt.

M1 roofline for short history (frozen-report active-byte convention): 5,704,596,576 Bonsai active weight bytes (incl. one embedding row) + 2 × 156,893,184 recurrent bytes + KV at 65,536 bytes/position. At the measured 58.23 decimal GB/s that is **~103.36 ms/token** with negligible KV (the 96 ms figure covers folded projections only). Prism Metal decode at 6.08 tok/s (164.5 ms/token) ≈ **62.8%** of that one-pass bandwidth. The M1's GPU is only marginally faster than its CPU for this model (CPU 5.00 tok/s). Note: the tg16 figure is a single-run smoke, not a populated-history comparison.

## M1 lunatic-local baseline (Qwen3.5-0.8B Q4_K_M, this Mac)

Checkpoint `unsloth/Qwen3.5-0.8B-GGUF` `Qwen3.5-0.8B-Q4_K_M.gguf` (532,517,120 bytes, SHA-256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`, matches HF LFS oid). `lunatic-local info --ctx 8192`: 24 blocks (6 full-attention, 18 linear), hidden 1024, weights 0.49 GiB, total 1.08 GiB / GPU heap 11.84 GiB.

Release binary (`--features metal`, commit `1e76bcd1` + plan merge), `serve --ctx 8192 --slots 1`, loopback HTTP, greedy, prompt `def fibonacci(n):`:

- 128 tokens (cold): `total_ms=1387`, `first_ms=82` → ~98 tok/s
- 512 tokens (warm prefix): `total_ms=2095`, `first_ms=5` → ~245 tok/s (burst-lookup speculative decoding active)
- 256 tokens with `LUNATIC_NO_BURST=1` (plain decode): `total_ms=3243`, `first_ms=81` → **~81 tok/s** (≈73% of the measured 58.23 GB/s stream rate on 0.49 GiB of weights)

## M1 Metal read bandwidth (this Mac)

`bandwidth.mm` from the plan-003 receipts (1 GiB shared buffer, checksum-verified, six thread counts × 9 reps, best median): **58.23 GB/s** (range 56.4–58.2 GB/s across thread counts; rated 68.25 GB/s, ~85%). Raw JSON at `/tmp/bandwidth-m1.json` on this Mac.

## lunatic-local current-binary behavior on the pinned checkpoint

- `lunatic-local info <bonsai.gguf> --ctx 8192` prints `weights 0.10 GiB` — it silently counts only the 449 F32 tensors and ignores the 402 PTQ1_0 tensors (unknown type ⇒ `nbytes = 0`). Wrong answer, not a typed error.
- `lunatic-local serve <bonsai.gguf> --host 127.0.0.1 --port 8899 --ctx 2048` exits 1 with `Error: tensor output.weight uses ggml type id 143, which this build cannot decode` — fail-closed at the sidecar stage, before any GPU allocation.

## Not done / blocked

- M6 host-fixture replay (codec/fold/parity + malformed-input negative controls): waiting on the M6 host prototype SHA on `perf/prism-bonsai-003-m6` (held for four review findings as of 2027-01-02 02:07 PT).
- 27B Q4 baseline: not on this Mac by design (16 GiB); the identical two-chip gate needs M6 + M4/M5.
- lunatic-local `info` undercount regression check on the M6 prototype (851 packed tensors must total 5,982,713,856 bytes / 5.57 GiB, or an explicit unsupported error; `serve` must refuse before GPU allocation): to run when the M6 prototype lands.
