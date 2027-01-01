# Direct-cache short-tail attention

First measured 2026-12-31 on an M5 Ultra with Qwen3.5-0.8B Q4_K_M. The grouped staged path defaults on for eligible NAX (M5/M6) GPUs; `LUNATIC_Q35_GROUPED_ATTN=off` restores stock.

## Issue: Qwen3.5 Metal short extension pays full K/V traffic per query head — Measured, default on NAX

**Status:** Measured on M5 Ultra; M6 row still open.

### Summary

A short suffix appended to a long cached prefix is latency-bound, but the stock Qwen3.5 attention dispatch pads work to 32-row workgroups and gives each query head its own copy of the K/V reads. A grouped kernel uses 8-position workgroups and shares each staged K/V tile across all four query heads of a KV head. That removes partial-tail work and reduces K/V rereads for tails that are not a multiple of 32 rows. A second variant that reads K/V directly in the simdgroup products was correct but slower at long prefixes, so it stays a diagnostic mode.

### Root Cause

The stock `attn.metal` grid is `ceil(n_tok/32) * n_heads`. For GQA with `n_heads = 4 * n_kv`, four workgroups read identical K/V rows. For a short tail, that also means four 32-row workgroups per KV head even when only a few rows are real. `GpuPrefill` had no way to select a short-tail-specific workgroup shape.

The grouped grid is `ceil(n_tok/8) * n_kv`. It reads about the same total K/V bytes as stock when `n_tok` is a multiple of 32, and fewer for partial 32-row tails; its measured gain also includes less wasted row work and a better-shaped tail dispatch.

The direct-read variant removes shared-memory staging but repeats each K/V read once per query head. At a 16K prefix that costs more than the staging barriers it removes.

### Fix

On eligible NAX GPUs the grouped staged path is the default. `LUNATIC_Q35_GROUPED_ATTN=off` (also `0`, `none`, `false`, case-insensitive) restores stock; unknown values also fall back to stock. `auto`/`staged` force the grouped path on non-NAX, and `direct` remains a diagnostic mode.

- `crates/vk/metal_shaders/attn_tail.metal`: one workgroup covers eight positions and all four query heads of one KV head. `staged` shares K/V through threadgroup memory; `direct` uses direct full-tile loads and scalar bounds-checked loads for the final partial tile.
- `crates/model/src/gpu_prefill.rs`: compiles the tail pipeline only for non-Hunyuan `hd == 256`, `n_heads == 4 * n_kv` layouts. `auto` selects staged; relocation uses the stock path.
- `crates/kernels/src/lib.rs`, `crates/kernels/build.rs`: macOS pipeline registration.
- `crates/model/src/qwen35_metal.rs`: bit-exact short/long prefix and continuation tests; `GroupedAttnEnv` serializes environment mutation across all tests that open `Qwen35MetalEngine`.

### Verification

Bit-exact logits and continuation state (`to_bits`) against an explicit `off` baseline, including the unset default path on NAX, for prefix lengths 1, 4, 8, 18, 31, 32, 33, 64, 114, 511 and for a 16,366-token prefix extended by 1, 18, 32, 114 and 511 tokens, then continued across the matched cut.

```bash
cd /Users/matt/.omp/wt/perf-direct-cache-tail-01a2-739993c
QWEN35_GGUF=/Users/matt/.borg/worktrees.noindex/lunatic-local/p001-01a2/tmp/assets/Qwen3.5-0.8B-Q4_K_M.gguf \
  /usr/bin/lockf -t 7200 /tmp/qween-gpu.lock \
  env PATH="$HOME/.cargo/bin:$PATH" \
  cargo test --release --locked --features metal -p model --lib grouped_ \
  -- --ignored --test-threads=3
```

Engine timing, 16,366-token prefix, one timed short extension per fresh prefill (medians of 5):

| suffix tokens | stock ms | staged ms | direct ms |
| ---: | ---: | ---: | ---: |
| 1 | 86.3 | 69.4 | 88.7 |
| 4 | 88.8 | 69.4 | 88.8 |
| 8 | 83.4 | 68.1 | 86.7 |
| 16 | 84.1 | 67.6 | 86.5 |
| 24 | 88.9 | 68.2 | 87.6 |
| 32 | 87.3 | 68.6 | 85.8 |
| 64 | 109.8 | 69.3 | 84.6 |
| 114 | 110.0 | 73.8 | 95.3 |
| 511 | 290.8 | 157.9 | 177.5 |

Real checkpoint HTTP, `/v1/completions`, 19,691-token prefix plus 11-token extension, greedy:

| mode | cold full prefill ms | short extension ms | repeat ms | cached tokens | peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 7651.0 | 106.9 | 6.35 | 19691 / 19702 | 1,406,432 KiB |
| auto (staged) | 4711.9 | 85.1 | 2.35 | 19691 / 19702 | 1,406,912 KiB |

Both modes emitted ` blue` for the extension and repeat requests. Raw logs are in [`README/evidence/direct-cache-tail-01a2/`](../evidence/direct-cache-tail-01a2/).

### If This Recurs

- Re-run the parity tests after changing head mapping, tile bounds, barriers, or the `auto` selection.
- A shorter direct variant must beat staged at the same prefix length; do not infer that from short-prefix runs.
- M6 16K short-extension timing and the five-pair HTTP gate remain open before treating the default-on path as fully qualified.

### Related

- [Prefix cache notes](prefix-cache.md)
- [Plan 001, Phase 3](../Plans/001-inference-throughput-and-latency-plan.md)
- [Qwen3.5 direct-cache prior art](../evidence/direct-cache-tail-01a2/)
