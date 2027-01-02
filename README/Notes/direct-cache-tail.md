# Direct-cache short-tail attention (Plan 001 Phase 3)

Measured on local M5 Ultra (96 GiB) with Qwen3.5-0.8B Q4_K_M and `--no-draft`, plus
M6 Mini verification. Source prototype from the direct-cache lane
(`perf/direct-cache-tail-01a2` worktree, `attn_tail.metal` + `GpuPrefill` wiring),
integrated into `plan/001-agree-01a2` and audited here.

## What it does

`crates/vk/metal_shaders/attn_tail.metal` adds a grouped Qwen3.5 GQA prefill attention
kernel: one 256-thread workgroup covers `8` query positions × `4` query heads per KV head
(`hd == 256`, `nh == 4 * nkv`), fusing Q/K softmax/PV and the output gate. Two modes:
- **staged** (`SPEC_1=0`): stage each 16-key K/V tile once and share it across the four
  query heads; keeps the stock K order and online-softmax recurrence. Default on eligible
  NAX (M5/M6) devices; `LUNATIC_Q35_GROUPED_ATTN=0|off` restores stock.
- **direct** (`SPEC_1=1`): read complete K/V tiles in place and stage only partial tiles;
  kept as an explicit diagnostic (`LUNATIC_Q35_GROUPED_ATTN=direct`), rejected as default.

Eligibility: macOS, `!cfg.hunyuan`, `hd == 256`, `nh == 4*nkv`, contiguous `relocated == 0`
prefill. Relocated/segmented/tree/other layouts and non-Metal builds retain the stock
`p_attend` path. `GpuPrefill` builds the extra pipes only for eligible shapes.

## Correctness (bit-exact logits)

Ignored real-checkpoint tests in `crates/model/src/qwen35_metal.rs`:
- `grouped_short_tail_attention_matches_stock`: compares full logits and next-4-token
  continuation for `n = 1,4,8,18,31,32,33,64,114,511` across stock/staged/direct/auto
  modes; all bit-identical (`to_bits`) on M5 Ultra and M6 Mini.
- `grouped_long_prefix_attention_matches_stock`: 16,366-token prefix + tail and matched-cut
  continuation; bit-identical against explicit stock `off` baseline (fixed after audit
  caught `None` resolving to default-on staged on NAX). M6 Mini corrected re-run: short
  10.25 s, long 199.30 s, poison nax=true 2.00 s, text-only verify-graph test 0.40 s, all
  pass; M5 Ultra corrected re-run against stock `off`: short 11.07 s, long 74.91 s, all bit-identical logits/continuations pass.
- Existing reuse/tree tests (`replayed_prime_restores_the_recomputed_kv`,
  `scoring_an_interior_prime_keeps_both_endpoints`, `poisoned_kv_is_never_read_after_cold_reset`)
  pass locally M5 after integration.

## Performance (M5 Ultra local, evidence `bench-final-*.log` and HTTP JSON)

Kernel bench: prefix 16,366 tokens, suffix 16/24/32/64/114/511, 5 samples per mode,
checksums identical across modes:

| Mode | s16 | s24 | s32 | s64 | s114 | s511 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stock (`off`) | 84.1 | 88.9 | 87.3 | 109.8 | 110.0 | 290.8 ms |
| **staged** | **67.6** | **68.2** | **68.6** | **69.3** | **73.8** | **157.9 ms** |
| direct | 86.5 | 87.6 | 85.8 | 84.6 | 95.3 | 177.5 ms |

Staged is 19.6–36.9% faster than stock for suffix 16–114 and 45.7% faster at 511; direct
re-reads K/V per query head and is not a win at long prefix (rejected). Short-prefix
(16 tokens) suffix16: stock 22.2 ms, staged 21.3 ms, direct 15.5 ms; not the Phase 3 target,
but direct wins only in that short-prefix case.

HTTP (`http-off.json`, `http-auto.json`, one resident server each, same 19,691-token prompt):
cold prefill 7,651→4,712 ms (-38.4%), 11-token short extension 106.9→85.1 ms (-20.4%),
exact repeat 6.35→2.35 ms; output `1` / ` blue` identical; peak RSS 1,406,432→1,406,912 KiB
(+0.03%). No plain-decode path changed (prefill-only).

## Gate status

Phase 3 target is a short extension ending at 16,384 positions: staged tail is >10% faster
at 16,366+16 in the kernel bench and -20.4% in the single HTTP screen. The existing evidence
is 5 samples per mode plus one HTTP pair, not five alternating paired runs; M6 correctness
is bit-exact (tests pass), while M6 16K short-extension timing remains unmeasured. Direct
mode is rejected; the old path remains for every non-eligible shape/device/relocated or
segmented path. M5/M6 `LUNATIC_Q35_GROUPED_ATTN=0` opts out.
