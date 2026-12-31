# M4 Qwen4 adaptive-width verification

**Date:** 2026-12-31  
**Branch:** `perf/m4-adaptive-speculation` (based on `upstream/main` `f42378a`)  
**Hardware:** Apple M4 Max, 128 GB, macOS 27.3.1 (26C91), host `m4-max-studio`  
**Model:** `Qwen4-35B-A3B-UD-IQ1_M` (2 GGUF shards) + `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`, `--ctx 8192 --slots 1`, greedy, 256 generated tokens  
**Status:** Negative result. No width-policy or exact-width-graph change from this slice is safe to promote under Plan 001's exact-output requirement.

## Summary

M4's non-NAX Qwen4 verify graphs are recorded at 2, 4 and 8 rows; a 5–7-row round pays for a padded 8-row graph. Recording exact 5/6/7-row graphs is substantially faster, but it changes greedy output. Changing the adaptive width policy also changes output, because different graph widths already produce different tokens on this M4 path. The safe remaining route is bit-identical kernel/dispatch work, not width selection.

## Controlled exact-width result

Prototype: `crates/model/src/qwen4_gpu.rs` records opt-in `LUNATIC_QWEN4_EXACT_WIDTH=1` graphs for 5, 6 and 7 rows and routes greedy `Argmax` verification to them. `verify_tile_rows`, `use_mm_moe` and the Q4_K LM-head argmax path accept 4–8 rows. The patch is saved as `tmp/exact-width-and-bm.patch` in the M4 worktree; it was reverted from the branch after the parity failure.

Same binary, same frozen cost table, only `LUNATIC_QWEN4_EXACT_WIDTH` changed. Decode tok/s:

| forced width | prompt | padded M=8 (`0`) | exact N (`1`) | change |
| --- | --- | ---: | ---: | ---: |
| k=5 | prose | 67.2 | 76.3 | +13.5% |
| k=5 | code | 107.9 | 128.4 | +19.0% |
| k=5 | json | 124.9 | 134.5 | +7.7% |
| k=5 | edit | 136.9 | 162.4 | +18.6% |
| k=5 | long | 68.5 | 97.4 | +42.2% |
| k=6 | prose | 67.0 | 75.0 | +11.9% |
| k=6 | code | 114.2 | 134.6 | +17.9% |
| k=6 | json | 124.6 | 145.9 | +17.1% |
| k=6 | edit | 129.1 | 135.5 | +5.0% |
| k=6 | long | 66.2 | 73.6 | +11.2% |
| k=7 | all | within noise | within noise | none (already N=8) |

Every k=5 and k=6 output hash differed between the padded and exact-width graphs, with tree on and with `LUNATIC_QWEN4_TREE=0 LUNATIC_DECODE_AHEAD=0`. The first divergent operator was not isolated. The likely N-dependent surfaces are the partial-N `qwen4_mm` path and the grouped-MoE/GDN verify paths; that is a hypothesis to test, not a confirmed root cause.

## Width-policy experiments

All used the same frozen cost table `10.720,2.391,16.916,24.989,32.654,41.145,10.773,2.393,17.056,25.070,32.790,41.315`.

- Replacing linear interpolation with a bucket step (`k=2..3 -> verify[1]`, `4..7 -> verify[2]`, `8..15 -> verify[3]`) improved code but regressed JSON/long and changed output hashes.
- Keeping the stock bucket choice but rounding k up inside an already-paid bucket (2–3→3, 4–7→7, 8–15→15) also changed output hashes. Feedback through `DraftPolicy::stepped` changes later bucket choices; same-bucket real rows are not output-invariant on this path.
- `QWEN4_EXACT_VERIFY=1 LUNATIC_MTL_MATH=safe` made short-prompt fixed-width outputs agree, but was much slower than stock (prose 77.1 vs 86.4, code 89.7 vs 125.7, json 110.7 vs 167.5, edit 116.6 vs 136.3, long 53.3 vs 84.4 tok/s) and still diverged for the long prompt at k>=2.

## Other M4 A/B checks (same binary, no output-preserving win)

| Setting | Result |
| --- | --- |
| `LUNATIC_QWEN4_KQ_TWO_ROWS=0` vs `=1` | Same output hashes; no measurable throughput difference. |
| `LUNATIC_QWEN4_MM_BM=64` vs `32` | Slower: code 118.2 vs 124.4, JSON 156.4 vs 166.2 tok/s; hashes unchanged. |
| `LUNATIC_QWEN4_MM_BN=16` / `=32` | Slower than default 8 and changed output hashes. |
| `LUNATIC_Q6KP=1` | Slightly slower than default and changed output hashes; also adds the Q6KP repack. |
| `LUNATIC_NO_FUSED_MOE_GU=1` | No improvement (code 124.6 vs 124.9, JSON 166.2 vs 165.4). |
| `LUNATIC_NO_MOE_INDIRECT=1` | Slower (code 117.6, JSON 157.2). |
| `LUNATIC_DECODE_AHEAD=0`, `LUNATIC_WIDE_BURST=0` | Runs are in `tmp/runs/env-noda` and `tmp/runs/env-nowide`; not pursued as a parity-preserving win. |

## M4 Qwen4 profile at the stock widths

`perf_qwen4 --profile --pos 16`, same model/draft:

- M=1 full step 11.08 ms: `kq_dense` 2.82, `gemv_q8` 1.98, `exps_gate_up` 1.54, `exps_down` 1.08, `kq_lm_head` 1.02, `moe_ops` 0.85, `hc_ops` 0.64 ms.
- M=8 full step 27.84 ms: `mm_moe` 8.71, `mm_dense` 6.32, `gemv_q8` 4.30, `mm_lm_head` 1.55, `gdn_deltarule` 1.38 ms.

## Reproduction artifacts on m4-max-studio

- Worktree: `/Users/mattmireles/.borg/worktrees.noindex/lunatic-local/m4-adaptive-spec`
- Benchmark driver: `tmp/bench_qwen4_width.py`; summarizer: `tmp/analyze_width.py`
- Raw results: `tmp/runs/baseline-default`, `baseline-exact`, `candidate-bucket`, `candidate-flat`, `candidate-roundup`, `exact-width-{0,1}`, `linear-exact-width-{0,1}`, `env-*`, `stock-recheck`
- Reverted prototype patch: `tmp/exact-width-and-bm.patch`
- Stock control binary: `tmp/lunatic-local-stock-f42378a`

## Recommended next step

Stay on fixed stock width selection for M4 and pursue bit-identical kernel/dispatch reductions. If exact-width graphs are revisited, first make the N=5/6/7 and N=8 verify paths bit-identical for the same real rows (start with `qwen4_mm` partial-N tiles, then grouped MoE and GDN replay), and require fixed-K hash equality before measuring end-to-end speed.