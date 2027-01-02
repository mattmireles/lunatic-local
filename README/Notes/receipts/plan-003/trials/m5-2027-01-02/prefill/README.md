# M5 Ultra: PTQ1_0 NAX prefill tile experiments (128 rows)

Provenance: Apple M5 Ultra, macOS 27.3.0, branch `plan/003-bonsai-25-metal` at
`da2955027869f96c0a67ec3c8834d0d47eeaf5e3`; isolated standalone
`pf_m5.metal` / `prefbench.mm` (no production wiring). Inputs are the
coordinator's frozen M2 raw activations at `/tmp/p003-common-JagllPqZ`
(`SHA256SUMS` digest `aa7f0a5716e00a4469c7ea4992ee56bc2511eb71d067fd1b0a0c265860c5e783`),
rotated by the independent oracle in
`../transform/gen_fixture.py` and rounded to F16 once for the prefill boundary
(`make_prefill_fixtures.py` keeps binaries in `~/p003-m5/prefill-fixtures`,
manifest hashes only here). Pinned GGUF SHA
`929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`.

Kernels:
- `pf_ref`: copy of the receipt `prefill/pf.metal` M5 NAX kernel
  (`matmul2d(32,32,128)`, 32 output rows ×128 tokens per 128-thread WG,
  8.25 KiB shared weight tile).
- `pf_n64`: attempts 64 output rows/WG with two `matmul2d` accumulators and a
  16.9 KiB shared tile.
- `pf_n64_seq`: attempts 64 output rows/WG sequentially in the same 8.25 KiB
  tile, reusing the activation pointer for two ops.

Reference: independent Python PTQ1_0 decode of 128 evenly spaced output rows ×
all 128 token rows (f16-rounded rotated inputs; `rel_l2 ≤ 1.21e-6` for every
kernel/shape, well under the historical 0.002 limit).

## Results (M=128, GPU µs per full projection, median of 7 reps; copies ≈ 256 MiB of weights)

| tensor (k→n) | count | pf_ref | pf_n64 | pf_n64_seq |
| --- | ---: | ---: | ---: | ---: |
| attn_k (5120→1024) | 32 | 103.24 | 167.15 | 173.93 |
| attn_gate (5120→6144) | 48 | 120.32 | 170.20 | 181.90 |
| attn_qkv (5120→10240) | 48 | 151.75 | 217.21 | 227.08 |
| attn_q (5120→12288) | 16 | 174.03 | 230.74 | 230.88 |
| ffn_gate/up (5120→17408) | 128 | 286.68 | 288.36 | 321.02 |
| ssm_out (6144→5120) | 64* | 135.41 | 193.14 | 209.88 |
| ffn_down (17408→5120) | 64 | 386.40 | 585.32 | 608.42 |
| **400-projection GPU sum** | 400 | **89.238 ms** | 114.368 ms | 122.352 ms |
| **400-projection wall sum** | 400 | **93.398 ms** | 119.107 ms | 126.752 ms |

`*` count 64 combines ssm_out (48, grouped perm) and attn_output (16, no perm)
as in the historical `shapes` table; the kernel sees the same post-rotation
contiguous input and timing is perm-independent.

- `pf_ref` reproduces the historical NAX custom sum (~86.9–88.1 ms GPU for 400
  trunk projections; this clean run 89.2384 ms GPU / 93.3979 ms wall). Adding
  the best measured 256-transform cost (`../transform` `fw_f32_vec8`:
  GPU 2.8562 ms, wall 3.281424 ms) gives GPU 92.0946 ms and **wall 96.6793 ms**
  vs historical Prism 96.45 ms wall (different chip-local inputs) — **no
  prefill win**. The GPU and wall sums are separate metrics.
- Both 64-row variants are **rejected**: correctness passes, but `pf_n64` is
  28% slower and `pf_n64_seq` 37% slower in the 400-projection GPU sum. The
  extra accumulators/shared tile (occupancy) and extra barriers outweigh the
  halved activation traffic.
- Per-shape medians/ranges and wall times for the primary checked run
  (`pf_ref` 89.2384 ms GPU / 93.3979 ms wall) are in `results.jsonl`; a
  follow-up raw-rep rerun is stored separately as `results_raw_rerun.jsonl`
  and `summary_raw_rerun.json` (all 7 raw reps; `pf_ref` 90.9464 ms GPU /
  94.0234 ms wall, `pf_n64` 116.183 / 119.741, `pf_n64_seq` 118.890 / 122.057
  — absolute clock drift, same ordering and conclusion). `run_prefill.py` now
  writes raw reps for future runs.

## Reproduce

```sh
cd README/Notes/receipts/plan-003/trials/m5-2027-01-02/prefill
python3 make_prefill_fixtures.py --gguf /path/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf \
  --common /tmp/p003-common-JagllPqZ --out /tmp/m5-prefill-fixtures
xcrun metal -std=metal4.0 -Werror -c pf_m5.metal -o /tmp/pf_m5.air
xcrun metallib /tmp/pf_m5.air -o /tmp/pf_m5.metallib
clang++ -fobjc-arc -std=c++17 -O3 -framework Metal -framework Foundation \
  prefbench.mm -o /tmp/prefbench
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock \
  ~/GitHub/Borg/scripts/heavy.sh --quiet --wait 7200 \
  python3 run_prefill.py /tmp/prefbench /tmp/pf_m5.metallib /tmp/m5-prefill-fixtures
```

Handoff to M6: `pf_ref` (NAX prefill) and the `fw_f32_vec8` transform kernel are
the only M5 NAX wins so far; please reproduce on M6's Apple10+ host if available.
The 400-projection sum still exceeds the 32K Q4-only budget after transforms;
this lane does not reopen production integration.
