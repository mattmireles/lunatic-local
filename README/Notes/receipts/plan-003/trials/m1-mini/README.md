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

## Top-2 margins (Bonsai, CPU, this Mac)

`llama-perplexity -m <bonsai.gguf> -f <20,000-byte Rust source corpus> -c 512 --save-all-logits /tmp/corpus.logits -ngl 0`

Format check (header included): magic `_logits_` (8 B) + `n_ctx` i32 + `n_vocab` i32 + `n_chunk` i32 + `n_chunk × n_ctx` i32 token IDs, then per chunk per sequence `n_token = n_ctx − n_ctx/2 − 1 = 255` records of `nv = 2·⌈n_vocab/2⌉ + 4 = 248,324` uint16 (scale f32, min_log_prob f32, then n_vocab uint16). Scored positions = 255 per chunk; the run was still in flight, so counts below are a floor, not the final table.

First 8 complete chunks (2,039 positions):

- min top-2 margin: **0.0046** (4 of 2,039 positions below 0.01)
- median margin: **4.96**
- p05: 0.278, p01: 0.061
- fraction < 0.01: 0.0020; fraction < 0.1: 0.0152

Scope: this 20 KB Rust corpus only. It does not generalize to all coding, and it is not the frozen-reference margin — the frozen prompts and their margins come from the M6 row-3 freeze.

## lunatic-local current-binary behavior on the pinned checkpoint

- `lunatic-local info <bonsai.gguf> --ctx 8192` prints `weights 0.10 GiB` — it silently counts only the 449 F32 tensors and ignores the 402 PTQ1_0 tensors (unknown type ⇒ `nbytes = 0`). Wrong answer, not a typed error.
- `lunatic-local serve <bonsai.gguf> --host 127.0.0.1 --port 8899 --ctx 2048` exits 1 with `Error: tensor output.weight uses ggml type id 143, which this build cannot decode` — fail-closed at the sidecar stage, before any GPU allocation.

## Not done / blocked

- M6 host-fixture replay (codec/fold/parity + malformed-input negative controls): waiting on the M6 host prototype SHA on `perf/prism-bonsai-003-m6`.
- 27B Q4 baseline: not on this Mac by design (16 GiB); the identical two-chip gate needs M6 + M4/M5.
- Full margin table: perplexity pass still running (~8 of 15 chunks done).
