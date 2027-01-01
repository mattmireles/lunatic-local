# M4 Qwen4 adaptive-width verification

**Date:** 2026-12-31  
**Branch:** `perf/m4-live-moe` (based on `upstream/main` `a397526`); initial results on `perf/m4-adaptive-speculation` (`f42378a`)  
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
## Follow-up: live-row MoE and hybrid-width ablation

**Date:** 2026-12-31  
**Branch:** `perf/m4-live-moe` (`upstream/main` `a397526`)  
**Status:** Negative result. No production code change is proposed.

The exact N=5/6/7 graphs changed greedy output. A narrower attempt kept the complete N=8 graph (all specializations, tile shapes, strides, QSA mode, Q8 MMA, GDN `BATCH_M=8`, LM head) and only changed `PF_OP_MOE_SORT_TILES` to sort `n * k_exp` live slots instead of `8 * k_exp`.

### MoE-only live-slot trim

- Fixed-K runs (tree off, decode-ahead off, frozen cost table, `prose,code,json,edit,long`, 256 generated tokens) produced identical text hashes for all prompts at k=5, k=6 and k=7 versus `LUNATIC_QWEN4_LIVE_MOE=0`.
- Verify time barely moved: k=5 prose 34.54 -> 34.10 ms, code 35.13 -> 34.87, json 34.76 -> 34.72, edit 35.83 -> 35.30, long 37.61 -> 36.73; k=6 mostly within 0.2 ms; k=7 within noise. End-to-end tok/s changes were within run noise and sometimes negative.
- Same-process same-state parity (stock N=8 verify vs live graph, fixed n=5/6/7 at positions 0, 7, 31, comparing returned argmax rows and the next M=1 token after committing) passed for the MoE-only variant at the tested points.
- Adding token-grid trimming for `Q4_OP_HC_COMBINE`, `Q4_OP_PLE_GATE_NORM`, `Q4_OP_GDN_QK_NORM_GB` and unused `Q4_OP_RMS_NORM_Q` also passed the direct parity points but did not produce a measurable throughput win.
- Trimming the grid for `Q4_OP_HC_NORM_Q`, `Q4_OP_HC_LO_SILU_Q`, `Q4_OP_HC_GATE_MIX_Q`, `Q4_OP_GDN_NORM_GATE_Q`, `Q4_OP_ROUTER_TOP8`, shared `Q4_OP_SWIGLU_Q`, `Q4_OP_MOE_SHEXP_COMBINE`, `Q4_OP_HC_COMBINE_NORM_Q` or `Q4_OP_MOE_COMBINE_NORM_Q` produced direct argmax/state mismatches at some positions.

### Hybrid exact-width dispatch ablation

The live graph builder was extended temporarily to mix N=8 steps with N=5/6/7 steps by dispatch class. Only grouped MoE (the live-slot sort above) and the Q8 LM-head class passed same-state argmax/state parity across n=5/6/7 and positions 0, 7, 31. Taking N=5 steps for Q8 dense, qwen4_mm dense, BF16/F16 GEMV, GDN, QSA, HC, router, MoE side ops, other ops, or the non-Q8 LM head each failed direct parity in the full graph.

Kernel-level tests explain only part of this:

| Kernel pair | Same-input bit parity |
| --- | --- |
| Q8 GEMV, M=5 vs M=8 (`pipe_q8_m_opt_rows`) | exact for tested rows/K |
| Q8 hardware-matrix MMA, M=5 vs M=8 (`pipe_q8_m_mma`) | exact for tested rows/K |
| Q8 `qwen4_mm`, N=5 vs N=8 (`pipe_q4_mm_q8`) | exact for tested rows/K |
| BF16/F16 GEMV, M=5 vs M=8 (`Q4_OP_GEMV_BF16`) | differs by up to 4.5e-9 (K tile changes: `TILE_K4` 102 vs 64) |
| Q8 MMA M=4 vs `qwen4_mm` N=4 | differs by up to 6.4e-4 |

Even the bit-identical kernel pairs changed full-graph outputs when taken as N=5 steps: the live/trimmed graph leaves padded-row intermediates different, and those feed later N=8 reductions (including shared Q8 activation-scale normalization and the 8-row MoE sort). A finite same-state argmax check on the MoE-only variant therefore does not prove logits/state identity; promotion was rejected.

### Other checked levers

- **M=1 two-row Q8 pairing (`two_rows=true`):** output matched the 8-row-unpaired kernel, but fixed-k0 end-to-end tok/s fell (prose 88.6 -> 87.7, code 88.5 -> 88.0, json 88.2 -> 87.7, edit 87.8 -> 87.5, long 81.7 -> 80.9). Not enabled.
- **`LUNATIC_QWEN4_PF_OPS_NATIVE=0`:** changed hashes and was much slower; rejected.
- **`LUNATIC_QWEN4_MM_MOE=0`:** changed hashes and was slower; rejected.
- **`LUNATIC_NO_HC_FUSE=1`:** fixed-K hashes matched on the tested prompts, but throughput was mixed/slower; not enabled.
- **`LUNATIC_WIDE_BURST=0`:** faster on the short edit workload (174.9 vs 136.3 tok/s) but changes long-prompt hashes (`cad4c3af` vs `f84783de` at the frozen table); wide is not bit-identical to ordinary verify and its eligibility also changes proposals. Not enabled.
- **Prefill chunk size (`QWEN4_PF_NCAP` 512/2048):** changed long/prose hashes and made TTFT slower; rejected.

### Conclusion

The M4 Qwen4 verify path has no promotable exact-output speed win from the width/dispatch changes tested here. The remaining safe direction is a bit-identical kernel/dispatch reduction that never changes padded-row intermediates (for example, a single N=8 kernel family with an explicit live-row bound whose live-row arithmetic and padded-row writes match the stock graph), plus the same fixed-K hash, same-state logits, and seeded-replay gates from Plan 001. Raw benchmark artifacts and the temporary parity harnesses remain untracked under `tmp/` in the M4 worktree.
