# M6 Mini Performance and Memory Footprint

Institutional memory for the M6 Mini (`Mac18,5`, 32 GiB, 12-core GPU, macOS
27.2.1, Metal 4, measured uint4 streaming read ~156 GB/s) memory and prefill
workstream. Timings are M6-only; do not transfer them across Macs.

**Quick filter:** `grep -n "— Active\|— Resolved" README/Notes/m6-mini-performance-and-footprint.md`

---

## Issue: Physics-limit claim is not established across supported models — Active

**First spotted:** 2026-12-31
**Status:** Active (owner challenged the closeout claim; scope correction)

### Summary

The M6 Mini workstream proved large memory and prefill gains for
Qwen3.5-0.8B/4B Q4_K_M on Metal, but it did **not** establish the hardware
physics limit across Lunatic Local's supported models, quantizations,
backends, modalities, or contexts. The earlier goal completion marked the
delivered slice and its checks, not a machine-wide roofline claim.

### Evidence

- Only Qwen3.5-0.8B and 4B Q4_K_M were measured on M6 Mini. No M6 rows exist
  for other architectures, MoE models, quantizations, vision/audio/TTS paths,
  or CUDA/Vulkan backends.
- M6 decode breakdown (PR 420 tool, 0.8B/4B): 4.524 / 20.612 ms per token
  against the stated 3.37 / 17.45 ms floors — ~1.34x / 1.18x floor. Matvecs
  run at ~87–88% of the ~156 GB/s streaming read, and ~20–25% of token time is
  outside matvecs (small kernels/drain).
- Prefill remains behind the packed reference at longer prompts: 4B `pp512`
  ~1.62k tok/s vs ~1.79k reference; long-prompt HTTP is ~13–23% behind those
  reference points. `PF_CHUNK=1024` and the `qwen4_mm` grid swap were rejected
  on M6.
- Most final speed claims are single-run A/Bs; only `paired1a2` had the
  five-pair alternating gate. PR #424 is a draft under audit; `52c44f8`'s
  lazy-verify/snap work is separate (`64990827`), not in #424. GDN NAX fast
  path is tolerance-based (greedy hashes matched, not bit-identical FP32).
- Unresolved observations: M2 Air one-run 5.16 s ready time with `.qsc`
  present (room #238/#240; Auto reuses valid `.qsc` before disk checks) and
  M6 `exact_1_i0` 0.40→0.46 ms (+0.06 ms) paired result.

### Fix or current status

No code fix. Scope and evidence limits are recorded here so the note's
resolved items are not read as a whole-machine claim. Keep PR #424 draft
until its audit and the remaining roofline work land.

### Next step

For any future "physics limit" claim: freeze per-model, per-quantization,
per-context paired gates; measure decode against bytes/bandwidth and prefill
against measured MMA/flops floors; include resident/runtime memory floors;
and land or account for direct-cache attention, decode matvec/instruction
efficiency, quantization prefetch, and external drafter paths.

### Related Guides

- [Plan 001 — Faster inference per prompt and per weight read](../Plans/001-inference-throughput-and-latency-plan.md)
- [Hybrid inference serving guide](../Guides/inference/hybrid-inference-serving-guide.md)

---

## Issue: Adopted resident memory reductions on M6 Mini — Resolved

**First spotted:** 2026-12-31
**Resolved:** 2026-12-31
**Status:** Resolved (branch `perf/m6-physics-01a2`, commits `f4ab53c`, `6886a3b`)

### Summary

Qwen3.5-0.8B/4B serving on M6 Mini carried duplicate weight/embedding/tokenizer
memory and a serial `.qsc` builder. Sidecar-backed embedding rows, tokenizer
trimming, parallel uncached `.qsc` builds, and reclaimable default file-backed
sidecars cut peak physical footprint by ~58% (0.8B) and ~76% (4B) versus stock
`ba17164` in default mode, with unchanged greedy hashes.

### Symptom

Stock `serve Qwen3.5-4B-Q4_K_M.gguf --ctx 8192 --no-draft` on M6:

```log
max RSS  3,867 MB      peak physical footprint  3,794 MB
after-reply footprint 3,613 MB
GGUF mapped file resident 211 MB (0.8B) / 522 MB (4B, token_embd Q6_K)
.qsc build: 7.21 s and 6,006 MB transient max RSS (single-threaded mmap read + serial SHA-256)
```

### Root Cause

- `sidecar/open.rs` called `advise_willneed("token_embd.weight")`, faulting the
  entire embedding table into the process mapping while engines also dequantized
  embeddings from it per token. The sidecar already holds the same values.
- `Gguf` cloned tokenizer arrays into `Vocab` and `Meta`; `Tokenizer` kept a
  `tok_text` clone plus `id_of`/`rank_of` string maps even when its integer
  `pair_merge` table already covered the whole vocabulary.
- `sidecar::build` was single-threaded, read through the GGUF mmap, wrote a
  fixed `model.qsc.tmp` (concurrent-launch race), and re-read the source for a
  serial SHA-256 pass.
- Default `--sidecar auto` always chose anonymous in-memory weights on a roomy
  Mac, so macOS treated weights as dirty/swap-able memory and every start
  rebuilt the image.

### Fix

**Files:**

- `crates/sidecar/src/read.rs`: `Sidecar::row_reader` / `RowReader` dequantizes
  rows from split sidecar streams without mapping GGUF data.
- `crates/model/src/gpu.rs`, `crates/model/src/gpu_prefill.rs`: use
  `emb_reader` for embedding rows; remove the eager GGUF prefetch in
  `sidecar/src/open.rs`.
- `crates/gguf/src/{lib,meta}.rs`, `crates/tokenizer/src/lib.rs`,
  `crates/serve/src/lib.rs`: `get_str_refs`, strip tokenizer metadata after
  Qwen35Metal builds its `Tokenizer`, one `Box<str>` per merge key, drop
  `tok_text`, drop `id_of`/`rank_of` once `pair_merge` is complete (with
  `raw_id_of` special-id fallback and `LUNATIC_FAST_BPE=0` fallback).
- `crates/sidecar/src/{write,memory}.rs`: parallel `F_NOCACHE` workers, unique
  PID+sequence temp file, atomic rename, no second serial SHA-256 pass.
- `crates/sidecar/src/open.rs`, `crates/cli/src/lib.rs`, `README.md`,
  `AGENTS.md`: `--sidecar auto` prefers a file-backed `.qsc` when the model
  directory is writable and free space covers `image + max(image, 1 GiB)`;
  falls back to memory on tight/read-only volumes or file-build failure.
- Companion owner branch `perf/footprint-verify-01a2` (`52c44f8`, based
  `b68cce1`): `GpuDecode::new_light` skips B=3/B=8/MTP graphs for text-only
  `Qwen35MetalEngine::open_with_verify`, FP16 `i_logits_spec` (-7.9 MB), and
  exact FP16 `snap_ssm` sizing (-28 MB 0.8B / -75 MB 4B across v+v8).

### Verification

```bash
cargo test --release -p sidecar
cargo test --release -p tokenizer
cargo test --release -p gguf
cargo test --release --locked -p kernels --test qwen4_gdn_nax
```

M6 Mini `serve --ctx 8192 --no-draft` Qwen3.5-Q4_K_M (stock `ba17164` vs final):

| Metric | 0.8B stock | 0.8B final | 4B stock | 4B final |
| --- | ---: | ---: | ---: | ---: |
| max RSS | 1,127 MB | 835 MB | 3,867 MB | 3,256 MB |
| peak footprint | 1,112 MB | 454 MB | 3,794 MB | 929 MB |
| after-reply footprint | 1,060 MB | 433 MB | 3,613 MB | 885 MB |
| warm startup ready | 0.71 s | 0.55 s | 1.27 s | 0.67 s |
| 777-token prompt `first_ms` | 148 ms | 121 ms | 621 ms | 549 ms |
| 256-token greedy hash | `3b1d9849…` | same | `2e4d37da…` | same |

Final is default Auto (file-backed `.qsc`). `--sidecar memory` remains 932 MB
(0.8B) / 3,497 MB (4B) after-reply footprint; first Auto build costs 1.22 s /
1.93 s startup (warm 0.55 / 0.67 s). `LUNATIC_FAST_BPE=0` preserves the same
hash.

### Executable Memory

Regression tests: `row_reader_matches_gguf_for_every_format`,
`concurrent_file_builds_leave_one_valid_sidecar`,
`auto_prefers_file_and_falls_back_to_memory`, tokenizer unit/parity suite,
`spec_logits_matches_platform_wire_width`, and real-model
`text_only_engine_skips_verify_graphs` (ignored, run with `QWEN35_GGUF`).
Not testable: macOS dirty-page reclaim under real memory pressure (file-backed
`.qsc` is clean/reclaimable; steady active working set is still wired).

### Related Guides

- [Plan 001 — Faster inference per prompt and per weight read](../Plans/001-inference-throughput-and-latency-plan.md)
- [Hybrid inference serving guide](../Guides/inference/hybrid-inference-serving-guide.md)
- [Prefix cache debug notes](prefix-cache.md)

---

## Issue: Qwen3.5 Metal prefill runs GDN on M5+ NAX kernels — Resolved

**First spotted:** 2026-12-31
**Resolved:** 2026-12-31
**Status:** Resolved (commit `f4ab53c`)

### Summary

`GpuPrefill` on Apple Silicon routed every GDN layer through
`qwen4_gdn_chunk.metal` (simdgroup matrix path, shared with M1–M4), while
`qwen4_prefill.rs` already used `qwen4_gdn_nax.metal` on M5+.
`pipe_q4_gdn_nax_fast`/`pipe_q4_gdn_nax` now serve Qwen3.5 GDN chunks when
`d_state == 128`, `n_v_heads % n_k_heads == 0`, and `verify_nax_ok(gpu)`, with
`LUNATIC_GDN_NAX=0` and `LUNATIC_GDN_FAST=0` escape hatches.

### Symptom

`perf_graph --pp 512` before the change: 78.6 ms (0.8B, 6,515 tok/s), 358.7 ms
(4B, 1,427 tok/s). `LUNATIC_GDN_NAX=0` reproduces those numbers on the changed
build; default is 60.0 ms (8,582 tok/s, +31.4%) and 315.3 ms (1,623 tok/s,
+13.7%). HTTP 777-token prompt `first_ms`: 147→121 ms (0.8B), 616→549 ms (4B).

### Root Cause

Only the main-chunk GDN path in `crates/model/src/gpu_prefill.rs` still called
`pipe_q4_gdn_chunk_opt`; the NAX GDN kernels and scratch sizing already existed
in `crates/kernels/src/qwen4.rs` / `qwen4_gdn_nax.metal` for Qwen4 prefill.

### Fix

**Files:**

- `crates/model/src/gpu_prefill.rs`: shared `GdnNax` solve+scan pipes and
  `gdn_nax_scratch` buffers for ordinary prompt chunks; segmented/verify paths
  keep the portable chunk kernel for now.
- `crates/kernels/src/qwen4.rs`: no change beyond existing public NAX helpers.

### Verification

```bash
cargo test --release --locked -p kernels --test qwen4_gdn_nax   # 6 passed, 2 ignored
LUNATIC_GDN_NAX=0 ./target/release/perf_graph --model model.gguf --pp 512
```

Greedy 256-token outputs on 0.8B and 4B matched the stock hashes
(`3b1d9849…`, `2e4d37da…`); `perf_graph --pp 512` greedy verify text matched
across `LUNATIC_GDN_NAX=0`, `LUNATIC_GDN_FAST=0`, and default. Note:
`qwen4_gdn_nax_fast` is the single-half scaled FP16 path upstream uses for
Qwen4 prefill (kernel tests accept its tolerance, not bit-identical FP32);
`LUNATIC_GDN_FAST=0` selects the split-FP32 NAX path (61.1 ms 0.8B / 320.2 ms
4B, still faster than the chunk kernel).

### Investigation Log

**2026-12-31**

- **Rejected:** `PF_CHUNK=1024` gave only 2.3% (0.8B) / 0% (4B) on a 1,751-token
  prompt and added ~44 MB footprint (reverted).
- **Rejected:** swapping `qwen4_mm.metal` grid to token-tile-fastest
  (`SPEC_8`) was 2.6% slower on 4B (1,613→1,572 tok/s) and ~1% slower on 0.8B
  (reverted, not committed).
- **Observed:** `LUNATIC_ENABLE_NAX=0` also disables GDN NAX via `verify_nax_ok`;
  earlier pre-GDN measurements looked identical because the chunk kernel was
  still used then.

### If This Recurs

- Measure GDN share of long-context prefill before changing the kernel further;
  2k attention and projection tiles remain the next candidates.
- Keep `LUNATIC_GDN_NAX=0` / `LUNATIC_GDN_FAST=0` for A/B and parity checks.
