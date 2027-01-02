# M6 mini — independent Plan 003 kernel receipts

Host: Apple M6 mini (`Mac18,5`, 12 CPU cores, 32 GB unified memory, macOS 27.2.1), isolated worktree `perf/prism-bonsai-003-m6`. These are independent measurements, not a Bonsai runtime integration and not a phase acceptance receipt. The unreviewed host branch remains separate; do not consume it as a Phase 1 base.

Coordinator revision used for fixture tooling: `origin/coord/plan-003-metal` at `da2955027869f96c0a67ec3c8834d0d47eeaf5e3`, with M5 transform/prefill/kv-repeat sources from `origin/plan/003-bonsai-25-metal` at `22a6ef537c59da81fac727821b0ca078ab42a021`.

## Inputs and environment

- Bonsai PTQ1_0: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF@28a7093cc25bc151cc2b284c5570f12ce343fdcf`, 5,993,834,848 bytes, SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`.
- Q4 baseline: `lmstudio-community/Qwen3.8-27B-GGUF@5a7da681f60570ab5b439a587e912d2e5eddb582`, 16,810,714,336 bytes, SHA-256 `e00082f779fa385cee8c68a3ec8833a75778cc87272240b942f74e0b8243e520`.
- Coordinator common inputs copied to `tmp/plan003-common`: `SHA256SUMS` digest `aa7f0a5716e00a4469c7ea4992ee56bc2511eb71d067fd1b0a0c265860c5e783`; `verify_fixture.py` passed all 8 decode and 7 prefill shapes against the pinned GGUF signs.
- Frozen Prism CPU reference: `tools/prism_reference/frozen/reference.json` SHA-256 `3e5eb25a5634373d8b020ad968f90658b5e785cccedbf7cfc306e97e017eed92`; `freeze.py check` passes the 134/1161-token prompts, minima 2.830050/4.360771. Independent M1 replay reports cosine 0.999995/0.999993 and 64/64 IDs.
- Full PTQ1_0 checkpoint scan through the codec validation path: 209,920,000 canonical blocks accepted.
- All GPU timing used `/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock` with `heavy.sh --quiet`. Scoped `cargo`/Metal compiler builds ran outside the timed sections.

The `scripts/` directory preserves the M6 launchers. They assume the same scratch layout used here (`tmp/plan003-common`, `tmp/prism-reference/...`, `tmp/m5-latest/...`) and regenerate fixtures from the pinned GGUF; binary fixtures and model-derived logits stay out of Git.

## Signed block-1024 transform

Source: M5 `transform/` at `22a6ef53`, copied to `tmp/p003-m6/transform` and regenerated into `tmp/p003-m6/transform-fixtures`. Raw output: `transform/results.jsonl` and `transform/summary.json`; generated manifest: `transform/manifest.json`.

All synthetic and real-M=128 outputs were exact (`relative_l2 = 0`, `hash16=True`). Weighted sums:

| kernel | M6 decode 257 ms | M6 M=128 F32 ms | M6 M=128 F16 ms |
|---|---:|---:|---:|
| `fw_ref256` | 0.8820 | 9.8352 | — |
| `fw_f32_shared8` | 1.0152 | 9.4587 | — |
| `fw_f32_vec8` | 1.0135 | 9.5017 | — |
| `fw_f32_warp` (rejected) | 3.9542 | — | — |
| `fw_f16_shared8` | — | — | 4.8400 |
| `fw_f16_vec8` | — | — | 6.1372 |

The M5 decode winner does not transfer: `fw_f32_vec8` is about 15% slower than `fw_ref256` at M=1 on M6. M=128 F16 shared8 is the fastest measured transform group here. This is a chip-specific dispatch decision, not an architecture claim.

## NAX prefill tiles

Source `prefill/` at `22a6ef53`; `pf_m5.metal` compiled with `metal4.0`. Fixtures and manifest: `prefill/fixtures-manifest.json`; results: `prefill/results.jsonl`, `prefill/summary.json`. All 400 projections match the independent decoded-weight oracle with maximum `relative_l2 = 1.21e-6`.

| kernel | GPU sum ms | wall sum ms |
|---|---:|---:|
| `pf_ref` | 338.4310 | 343.8423 |
| `pf_n64` | 351.8395 | 356.6323 |
| `pf_n64_seq` | 360.3701 | 365.4949 |

`pf_ref` is also fastest on M6; both 64-row variants are rejected. The absolute 400-projection sum is about 3.8x M5's 89.238 ms, so these isolated kernels do not reopen the paused Bonsai path.

## Repeated-KV decode attention

Source `kv-repeat/` at `22a6ef53`, same Qwen35 24Q/4KV/HD256/16-layer geometry, 32,000 positions, S=32, FP16 K/V. Small-shape validation: all five kernels match an independent numpy attention reference with `max_rel = 3.88e-06`. Raw files: `kv-repeat/results.jsonl` (includes all 7 reps) and `kv-repeat/summary.json`.

| kernel | R | GPU ms median | min–max ms | nominal KV bytes/token | implied GB/s |
|---|---:|---:|---:|---:|---:|
| `kv_r1_nopref` | 1 | 82.2613 | 81.879–83.842 | 12.583 GB | 153 |
| `kv_r1_pf` | 1 | 82.0433 | 81.796–84.371 | 12.583 GB | 153 |
| `kv_r2` | 2 | 41.9044 | 41.676–43.429 | 6.291 GB | 150 |
| `kv_r3` | 3 | 29.2081 | 28.786–30.077 | 4.194 GB | 144 |
| `kv_r6` | 6 | 20.2815 | 19.886–20.554 | 2.097 GB | 103 |

M6 ordering differs from M5: R=6 is fastest here, while R=3 already removes 64.5% of the R=1 scan. This is kernel-isolated evidence only. A full-step R=6 candidate requires its own opt-in diagnostic build, parity, pressure and replay checks; the published R3 patch only covers R=3.

A follow-up run added no-prefetch R=2/R=3/R=6 kernels. The exact source delta is `kv-repeat/nopref.patch`; the rerun had its output directory created, so raw reps are in `kv-repeat/nopref-results.jsonl` (summary `nopref-summary.json`, console `nopref-rerun.log`).

| kernel | R | GPU ms median | min–max ms |
|---|---:|---:|---:|
| `kv_r1_nopref` | 1 | 82.3530 | 81.906–83.617 |
| `kv_r2` | 2 | 42.9060 | 42.723–43.258 |
| `kv_r3` | 3 | 29.0953 | 28.240–29.600 |
| `kv_r6` | 6 | 19.9208 | 19.861–20.117 |
| `kv_r2_nopref` | 2 | 41.5393 | 41.471–42.356 |
| `kv_r3_nopref` | 3 | 28.1388 | 28.048–28.191 |
| `kv_r6_nopref` | 6 | 19.9564 | 19.837–20.106 |

On this rerun removing V-prefetch helps R=2/R=3 by roughly 3%, while R=6 is neutral. R=6 remains the M6 leader; the earlier failed console-only attempt is superseded by this raw JSON receipt.

### Split-count sweep: the largest M6 kernel lever

`S` was swept from 2 to 32 for R=1/2/3/6 at 32,000 positions and 16 layers. Raw timing is `kv-repeat/s-sweep-all.jsonl`; reproduction loop: `scripts/run-s-sweep.sh`.

The timing grid and independent toy-validation grid are different, and only 28 settings intersect:

- Timing: `kv_r1_nopref`, `kv_r1_pf`, `kv_r2`, `kv_r3`, `kv_r6` × S=2,4,6,8,12,16,24,32 at 32,000 positions.
- Independent validation: `kv_r1_nopref`, `kv_r2`, `kv_r3`, `kv_r6` × S=1,2,3,4,6,8,12,16,32,64 at 256 positions (`kv-repeat/s-validate.jsonl`, max `3.8846e-6`).
- The best timing settings for `kv_r1_nopref` (S=2), `kv_r2` (S=2), `kv_r3` (S=6) and `kv_r6` (S=6) are inside that intersection. `kv_r1_pf` was timed but not included in the toy-validation grid, and S=24 was timed but not independently validated.

| kernel | best S | GPU ms median | S=32 baseline | change |
|---|---:|---:|---:|---:|
| `kv_r1_nopref` | 2 | 23.120 | 81.424 | −71.6% |
| `kv_r1_pf` | 2 | 23.182 | 81.855 | −71.7% |
| `kv_r2` | 2 | 14.534 | 42.058 | −65.4% |
| `kv_r3` | 6 | **13.638** | 28.430 | −52.0% |
| `kv_r6` | 6 | 18.220 | 19.926 | −8.6% |

R=3 / S=6 is the M6 winner so far: 31.5% below the earlier R=6 / S=32 configuration and 52% below the published kernel at its default split. The full R=3 curve is non-monotonic (S=2 14.461, S=4 16.262, S=6 13.638, S=8 17.624, S=12 18.747, S=16 22.519, S=24 28.544, S=32 28.430), so `S` must be measured per chip and per R rather than derived from the R=32 default. This is isolated-kernel evidence; full-step reduction, pressure and replay checks remain required.

A final same-session no-prefetch control (`kv-repeat/s-best-nopref.jsonl`) measured R=2 / S=2 14.942 ms, R=3 / S=6 13.749 ms and R=6 / S=6 18.261 ms. The matching prefetch kernels remain faster for R=2/R=3 and tied at R=6, so the M6 leader does not change. Those three NOPF timing settings were not added to the independent validation grid.

For scale, the unique K/V bytes for one token at these dimensions are `16 layers × 4 KV heads × 32,000 positions × 512 bytes × 2 (K+V) = 2.097 GB`. At the measured 157.49 GB/s stream rate the unique-byte floor is about 13.33 ms. R=3 / S=6 reaches 13.638 ms while logically touching each KV head twice, which is consistent with L2 reuse between the two query groups. R=6 / S=32 touches each KV head once but leaves 19.926 ms, so raw DRAM-traffic accounting alone does not choose the fastest schedule.

## Measured memory bandwidth

The coordinator's `bandwidth.mm` stream test (1 GiB read, 256-thread threadgroups, 7 timed reps per thread count) gives a best median of **157.49 GB/s** here; medians by thread count are 147.44 / 157.33 / 156.70 / 156.90 / 154.08 / 151.01 GB/s for 262,144 through 8,388,608 threads. Raw samples are in `bandwidth.jsonl` (stderr, if any, in `bandwidth.log`). This is a measured stream ceiling for useful-byte roofline accounting, not a memory-controller counter. Re-reading it makes the repeated-KV R=1 scan already reach about 98% of that ceiling in the table above; R=6 changes the work per token rather than increasing the available bandwidth.

## Full-step Q4 R1/R3 status

No valid full-step result is published for this 32 GB host.

- The first ABBA attempt used a 15.65 GiB in-memory sidecar at CAP=49152. It reached pressure 4 after sidecar load and more than 600,000 new swapout pages in the first arm.
- A file-backed sidecar rerun reduced resident process memory, but still recorded pressure 2 and 219,069 additional swapout pages before the 20,480-token chunk (about 3.34 GiB of swap writes).
- Both runs were stopped under the coordinator's stability rule before completing an R1/R3 comparison. Their partial logs remain in scratch (`tmp/p003-m6/r3-runtime/`, `tmp/p003-m6/r3-runtime-file/`) and are excluded from this receipt. No full-step timing or parity claim is made on M6.

The isolated transform, prefill-tile and repeated-KV results above ran without the 16.8 GB sidecar and are the M6 evidence for this round.