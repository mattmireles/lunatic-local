# M5 Ultra isolated block-1024 signed transform fixture

Provenance: Apple M5 Ultra (64 GPU cores, 96 GiB, macOS 27.3.0), `xcrun metal`
32023.928. Branch `plan/003-bonsai-25-metal` at `da2955027869f96c0a67ec3c8834d0d47eeaf5e3`
(clean coord revision; isolated scratch kernels, no production wiring). Host lock
`/tmp/qween-gpu.lock` + `heavy.sh --quiet`. Timings were taken before the M5→M6
rsync transfer started (01:53 PT). Primary `results.jsonl` is the checked clean
run. Raw-rep output capture was added after that run, so a follow-up rerun is
kept separately as `results_raw_rerun.jsonl` / `summary_raw_rerun.json` rather
than overwriting the checked medians; future runs preserve all 7 raw reps.

## What is here

- `wht.metal`: reference `fw_ref256` (existing receipts kernel), `fw_f32_shared8`
  / `fw_f16_shared8` (improved 8-warp layout with register stages), `fw_f32_vec8`
  / `fw_f16_vec8` (vector `float4`/`half4` load-store layout), and the rejected
  warp-only `fw_f32_warp` / `fw_f16_warp` controls.
- `fwbench.mm`: isolated Metal harness; dispatch loop with 2 warmups + 7 timed
  reps, copy-consistency and finiteness checks, outputs the final row.
- `gen_fixture.py`: portable oracle/generator (`--gguf`, `--common`, `--out`,
  `--manifest`). Binary `.in/.out` and sign files stay in scratch
  (`--out ~/p003-m5/transform-fixtures`); Git holds only this generator and
  `manifest.json`.
- `manifest.json`: hashes only, in three separate sections:
  - `synthetic_forward`: 7 exact deterministic vectors (4 F32 M=1 widths/perms
    including GDN `ssm_out` perm and 3 F16 M=4 cases).
  - `real_m128`: 4 real M=128 cases from the coordinator's frozen M2 activations
    (`/tmp/p003-common-JagllPqZ`, `SHA256SUMS` digest
    `aa7f0a5716e00a4469c7ea4992ee56bc2511eb71d067fd1b0a0c265860c5e783`). The
    generator reproduces all 15 `rotated.tsv` hashes and records
    `rotated_tsv_verified.sha256` (`2e31afca…4385`).
  - `inverse`: embedding inverse order (`H` then signs) for width 5120 and the
    composition check `forward_input(inverse_embedding_row(z)) == z`.
- `run_transform.py`: fixture/manifest runner; verifies output hashes and logs
  `results.jsonl` + `summary.json`.

Signs come from the pinned Bonsai GGUF
(`929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`) metadata
`prism.hadamard.sign_values` (`sign_widths=[5120,6144,17408]`). Oracle:
`y = H(signs * permute(x))` blockwise 1024 with division by 32; the grouped-GDN
permutation maps tiled `[rep=3,nk=16,hd=128]` to grouped `[nk=16,rep=3,hd=128]`.

## Reproduce

```sh
cd README/Notes/receipts/plan-003/trials/m5-2027-01-02/transform
python3 gen_fixture.py --gguf /path/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  --common /tmp/p003-common-JagllPqZ --out /tmp/m5-transform-fixtures \
  --manifest manifest.json
xcrun metal -std=metal3.1 -Werror -c wht.metal -o /tmp/wht.air
xcrun metallib /tmp/wht.air -o /tmp/wht.metallib
clang++ -fobjc-arc -std=c++17 -O3 -framework Metal -framework Foundation \
  fwbench.mm -o /tmp/fwbench
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock \
  ~/GitHub/Borg/scripts/heavy.sh --quiet --wait 7200 \
  python3 run_transform.py /tmp/fwbench /tmp/wht.metallib /tmp/m5-transform-fixtures
```

## Verified correctness

- All 7 synthetic forward cases: `relative_l2 = 0` (bit-exact) for
  `fw_f32_shared8`, `fw_f32_vec8`, `fw_f16_shared8`, `fw_f16_vec8`, and the warp
  controls.
- Real M=128 frozen activations: `fw_ref256`, `fw_f32_shared8`, `fw_f32_vec8`
  outputs are bit-identical to the independent oracle and, rounded to FP16,
  match `rotated.tsv` hashes (`hash16=True`) for `std_5120`, `gdn_6144_perm`,
  and `gatef_17408`. `fw_f16_shared8`/`fw_f16_vec8` match the FP16-boundary
  oracle (input rounded to FP16 first) at `relative_l2 = 0`.
- Inverse coverage: generator asserts `H(H(x)) == x` (<2e-5), parity-matrix
  agreement (<2e-5), and `forward_input(inverse_embedding_row(z)) == z` (<2e-5).

## Timing results (M5 Ultra, GPU µs per dispatch, median of 7 reps)

Decode M=1 `decode257` weighted sum uses counts `{5120:129 (incl. head),
6144-perm:48, 6144-plain:16, 17408:64}`:

| kernel | 5120 | 6144-perm | 6144-plain | 17408 | weighted 257 sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fw_ref256` F32 | 5.88 | 5.77 | 5.75 | 5.83 | **1.500 ms** |
| `fw_f32_shared8` F32 | 5.04 | 4.99 | 5.02 | 5.08 | **1.296 ms** |
| `fw_f32_vec8` F32 | 4.63 | 4.60 | 4.69 | 5.04 | **1.216 ms** |
| `fw_f32_warp` F32 (rejected) | 22.53 | 18.62 | 20.38 | 18.01 | 5.278 ms |

M=128 prefill `prefill256` weighted sum uses counts `{5120:128, 6144-perm:48,
6144-plain:16, 17408:64}` (no head, matching the 400 trunk projections):

| kernel / input | 5120 | 6144-perm | 6144-plain | 17408 | weighted 256 sum |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fw_ref256` F32 | 12.23 | 13.71 | 13.79 | 21.00 | **3.789 ms** |
| `fw_f32_shared8` F32 | 10.67 | 11.14 | 11.20 | 23.27 | **3.569 ms** |
| `fw_f32_vec8` F32 | 10.19 | 11.06 | 10.77 | 13.25 | **2.856 ms** |
| `fw_f16_shared8` F16 | 9.58 | 11.54 | 10.72 | 22.81 | **3.412 ms** |
| `fw_f16_vec8` F16 | 9.32 | 9.60 | 9.72 | 18.88 | **3.017 ms** |

Weighted wall sums for the same 256 M=128 transforms: `fw_ref256` 4.323424 ms,
`fw_f32_shared8` 3.957552 ms, `fw_f32_vec8` **3.281424 ms**, `fw_f16_shared8`
3.805952 ms, `fw_f16_vec8` 3.377392 ms. The 89.2384 + 2.8562 ms GPU sum and
93.3979 + 3.2814 = 96.6793 ms wall sum in `../prefill` are separate metrics.

Ranges (min/max over 7 reps) and wall times are in `results.jsonl`. The 17408
F32 row shows visible clock/cache variability across batches (`fw_ref256`
12.09–33.52 µs, `fw_f32_vec8` 11.81–25.41 µs across the timed reps). A separate
raw-rep rerun (`results_raw_rerun.jsonl`, all 7 raw reps per shape) measured
weighted GPU sums M=128: `fw_ref256` 4.474 ms, `fw_f32_shared8` 3.597,
`fw_f32_vec8` 3.512, `fw_f16_shared8` 3.324, `fw_f16_vec8` 2.959; decode257:
`fw_ref256` 1.515 ms, `fw_f32_shared8` 1.233, `fw_f32_vec8` 1.264 (warps
9.819). Robust result across both batches: improved 8-warp layouts cut the
decode sum ~16–19% and M=128 sum ~21–25%; F16 is not consistently faster than
F32 vec8 despite half the traffic.

## Cost of not sharing transforms (decode)

With `fw_f32_vec8` medians, 257 shared transforms cost **1.216 ms/token**; wiring
all 401 folded projections to separate transforms costs **~1.95 ms/token**
(401-count weighted by width: 273×4.63 + 48×4.60 + 16×4.69 + 64×5.04 µs), an
extra ~0.74 ms/token on the M5 32K budget (6.51 ms Q4-only, 1.57 ms against both
targets). Shared transform buffers per unique live input remain mandatory; the
fixture gives M2/M6 the exact vectors and permutation oracle for the fused
`qwen4_pf_ops` implementation.

## Rejected variants

- Warp-only (32 threads, 32 values/lane, zero shared/barriers): correct but
  ~4–5× slower per dispatch (18–23 µs median, up to 45 µs), rejected.
- `fw_f16_shared8` does not beat `fw_f16_vec8`; the F16 boundary remains a
  fallback for shapes where the engine already holds half activations, not a
  universal speed win over `fw_f32_vec8`.
