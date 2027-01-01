# M4 Max decode and prefill notes

Measured on one Apple M4 Max (Apple9, 36 GiB unified memory, no NAX, Metal 4, macOS 27.3.1) for [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) and the M4 performance lane. Measurements ran under `/Users/mattmireles/GitHub/Borg/scripts/heavy.sh --quiet` with models in `/Users/mattmireles/GitHub/lunatic-local/models/`. They do not describe another chip.

**Read every row with its model and build.** Qwen3.5-4B-Q5_K_M was the main model (3.14 GB GGUF); Qwen3.5-9B-Q4_K_M and Qwen4-35B-A3B-UD-IQ1_M are called out separately. Compare builds by alternating them inside one batch.

**Quick filter:** `grep -n "— Active" README/Notes/m4-max-decode.md`

---

## Issue: Qwen3.5 Q5_K decode matvec is instruction-bound (PR 471) — Resolved

**First spotted:** 2027-01-01
**Status:** Fixed by [PR 471](https://github.com/lunaroute/lunatic-local/pull/471) (branch `perf/m4-qwen35-kq-matvec`, head `1e8a685c`), CI green and CLEAN at the time of writing.

### Summary

The Q4_K fast decode block from [PR 443](https://github.com/lunaroute/lunatic-local/pull/443) was generalized to Q5_K: the 6-bit scale/min table is built once per 256-thread tile, 5-bit weights are reconstructed from low nibbles plus the high-bit plane, and exact integer pair dot products reuse the activations across the two rows. `pipe_kq_contig_m_spec_rows` now passes `SPEC_7=1` on macOS so Qwen35Gpu dense/MoE and Qwen4 dense single-row callers use the fast Q4_K/Q5_K block too.

### Fix

**Files:**

- `crates/vk/metal_shaders/gemv_kq.metal`: Q5_K fast path in the `SPEC_3 == 1` block.
- `crates/kernels/src/inkling.rs`: `SPEC_7=1` in `pipe_kq_contig_m_spec_rows` on macOS.
- `crates/kernels/tests/metal_gemv_opt_parity.rs`: `gemv_kq_fast_path_bit_parity`.

### Verification

- `cargo test --release --locked -p kernels --test metal_gemv_opt_parity gemv_kq_fast_path_bit_parity`: passes, bit-identical fast vs stock outputs for Q4_K/Q5_K at K=2560 and K=9216.
- `gemv_kq_two_rows_parity`, `gemv_kq_q6k_halfwarp_and_kquant_batches_match_cpu`, and `all_models_23_quants` (5/5) pass.
- Qwen3.5-4B-Q5_K_M, alternating pairs: 11.06 -> 10.82 ms/token wall (~2.2%), 90.4 -> 92.4 wall tok/s, greedy text identical on three prompts.
- Qwen3.5-9B-Q4_K_M, paired runs: 16.74 -> 16.64 ms/token (~0.6%), greedy text identical (hash 589c59af6af2).
- Qwen4-35B-A3B-UD-IQ1_M M=1 profile: `kq_dense` 2.76 -> 2.66 ms (~3.6%); same greedy text.

### Rejected Q6_K variant

A lane-form Q6_K fast path was bit-identical (`gemv_kq_fast_path_bit_parity`) but full decode was slower on 4B (10.765 -> 10.875 ms median over six pairs) and Qwen3.5-9B (16.64 -> 16.73 ms), consistent with the M2 Studio finding that signed Q6_K weights make the 16-bit lane conversion ~4-5% slower. Reverted; no Q6_K change in PR 471.

---

## Issue: dense Qwen3.5 prefill attention diagonal-tile rescale (PR 464) — Resolved on M4 gate

**Status:** [PR 464](https://github.com/lunaroute/lunatic-local/pull/464) head `69147f59`; default candidate pending owner merge. M4 gate positive.

Two builds from the same source (`42d14e94` base vs `69147f59`), Qwen3.5-4B-Q5_K_M, no switch, alternating pairs:

| Prefill | Base wall/GPU tok/s | PR 464 wall/GPU tok/s | Change |
| --- | ---: | ---: | ---: |
| 512 | 1291.42 / 1294.45 | 1296.72 / 1299.59 | +0.4% |
| 4,096 | 1177.86 / 1180.27 | 1219.35 / 1221.93 | +3.5% |
| 16,384 (ABBA pair 1/2) | 883.90/883.79 wall (885.25/885.16 GPU) | 983.37/983.45 wall (985.07/985.15 GPU) | +11.3% throughput / -10.2% time |

Greedy verify text was identical across all four 16K runs (hash 4a4e52be405ea40a over the printed prefix). M2 Ultra exactness across six shapes (8.4-73.9M words) and other chips are in PR 464; no M4 word-for-word logits run was made by this lane.

---

## Issue: fused decode attention staged loop (PR 462) — M4 gate positive, opt-in pending promotion

**Status:** [PR 462](https://github.com/lunaroute/lunatic-local/pull/462) head `97842d7b`; M4 gate positive. M4 default-promotion patch is stacked on branch `perf/m4-staged-decode-default`, commit `3ac1d55539` on top of `97842d7b` (held until #462 is audited/CI-green and merged).

M4 Max, Qwen3.5-4B-Q5_K_M, fresh `.qsc`, `qwen35_decode_position` test with two graphs of the same weights in one process (`LUNATIC_ATTN_STAGE=4` vs plain):

| Position | Plain step | Staged step | Ratio | Not-weight-read plain -> staged |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 15.51 ms (GPU 15.39) | 11.03 ms (GPU 11.00) | 1.41x | 6.86 -> 2.42 ms |
| 16,384 | 47.69 ms (GPU 47.56) | 14.04 ms (GPU 13.78) | 3.40x | 38.99 -> 5.42 ms |

Matvecs-only 8.66 vs 8.61 ms; 16 greedy steps from token 7 had full 248,320 logits bit-identical after every step at both positions. Fresh-server greedy and two seeded T=0.6 no-thinking 48-token requests matched across stage0/stage4 (hashes 648f6f64067721e7, 5543fed3706aae33, 71acb5898c702ca9).

Qwen3.5-9B-Q4_K_M, same test with a fresh `.qsc`: 2K step 21.73 -> 17.71 ms (1.23x), not-weight-read 6.78 -> 2.73 ms; 16K 54.41 -> 20.84 ms (2.61x), not-weight-read 39.48 -> 5.92 ms; matvecs-only ~14.9 ms; 16 greedy steps bit-identical full logits at both positions.

The stacked M4 promotion patch (`crates/model/src/gpu.rs` only) defaults stage 4 for device names beginning `Apple M4` when `LUNATIC_ATTN_STAGE` is absent; explicit `0` keeps plain, `4`/`8` override, malformed/empty strings keep plain, and device/stage resolves once per `GpuDecode` (in #462 head `97842d7b`). `op_class_tests` 3/3 pass; M1 default stays off.

---

## Issue: wide dense-trunk token tile (PR 459) — Negative on M4 Max Q5_K_M

**Status:** Do not include M4 in a default-wide set without a Q4_K_M M4 row.

[PR 459](https://github.com/lunaroute/lunatic-local/pull/459) head `55f33d4a`, one binary, `LUNATIC_PF_TRUNK_BN` unset/64 vs `=128`, Qwen3.5-4B-Q5_K_M, alternating pairs:

- pp512: stock 1289.64/1290.55 wall tok/s (GPU 1292.69/1293.55) -> wide 1261.63/1262.10 (GPU 1264.36/1264.83): **wide 2.2% slower in both pairs**.
- pp4096: stock 1178.40/1178.07 (GPU 1180.79/1180.51) -> wide 1154.52/1154.54 (GPU 1156.80/1156.87): **wide 2.0% slower in both pairs**.
- Greedy verify text identical across all runs.

The M2 Ultra note already records that the M4 Max Q5_K_M row is negative; see [m2-ultra-decode.md](m2-ultra-decode.md). Keep M4 on the stock 64-token tile.

---

## Qwen4-35B-A3B-UD-IQ1_M M=1 profile on M4 Max

`perf_qwen4 --model models/qwen4/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf --no-draft --ctx 4096 --profile` (stock upstream plus PR 471), full step 10.1-10.5 ms (~95-99 GPU tok/s), GPU 11.91 GiB allocated:

| Category | ms | Dispatches | us/dispatch |
| --- | ---: | ---: | ---: |
| kq_dense | 2.73 | 80 | 34.2 |
| gemv_q8 | 1.94 | 292 | 6.6 |
| exps_gate_up | 1.42 | 80 | 17.7 |
| kq_lm_head | 1.02 | 1 | 1024.8 |
| exps_down | 0.92 | 40 | 23.1 |
| moe_ops | 0.83 | 121 | 6.9 |
| hc_ops | 0.59 | 204 | 2.9 |
| gemv_bf16 | 0.48 | 62 | 7.7 |
| gdn_deltarule | 0.35 | 30 | 11.8 |
| router_ops | 0.26 | 40 | 6.4 |

Active weights are about 2 GB/token; the largest headroom is the IQ MoE expert matvecs (~110 GB/s effective) and Q8/BF16 projections (~150-260 GB/s), not the launch gaps alone. A scratch exact fusion of `Q4_OP_GDN_CONV_SILU` + `Q4_OP_GDN_QK_NORM_GB` for M4 reduced steps 1103 -> 1073 and matched greedy text, but paired decode was 92.71 vs 92.73 tok/s (within noise); discarded.

### If This Recurs

Re-measure on the exact M4 Max with alternating same-build pairs under `heavy.sh --quiet`; check whether the active queue has promoted #462/#464 before re-testing long-context decode/prefill.
