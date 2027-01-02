# PTQ1_0 masked-half arithmetic check

This probe exercises the FP16 subnormal trick used in [Prism's single-column Metal kernel](https://github.com/PrismML-Eng/llama.cpp/blob/30256a29ac568755d53fc5ee2eea3facd0a780a9/ggml/src/ggml-metal/kernels/mul_mv.metal#L1508-L1623). [Dispatch](https://github.com/PrismML-Eng/llama.cpp/blob/30256a29ac568755d53fc5ee2eea3facd0a780a9/ggml/src/ggml-metal/ggml-metal-ops.cpp#L3216-L3230) enables it for eligible single-column F32 inputs unless disabled. Every nonzero masked digit is a binary16 subnormal. A compiler, chip or kernel change can therefore matter even when the host identities are correct. The probe tests arithmetic in this implementation. It cannot identify which pipeline a released Prism binary selected.

## Measured on 2027-01-02 PT

The coordinator built once on M5 Ultra with Apple Metal 32023.928 and Metal 3.1. The same host executable and two libraries ran under the GPU and heavy-job locks, one device at a time per host. Each log includes the actual chip, OS, binary hashes, compiler modes and outcomes. No weights are read.

| Chip | Conversion failures / 1,280 | Exact partial-dot failures / 264,192 | Default order differences / 8,192 | Strict order differences / 8,192 |
| --- | ---: | ---: | ---: | ---: |
| [M1](m1.log) | 0 | 0 | 3,521 | 0 |
| [M2 Ultra](m2.log) | 0 | 0 | 3,521 | 0 |
| [M4 Max](m4.log) | 0 | 0 | 3,521 | 0 |
| [M5 Ultra](m5.log) | 0 | 0 | 3,521 | 0 |
| [M6](m6.log) | 0 | 0 | 3,521 | 0 |

**Decision.** The small nonzero half values survived conversion. Keep the masked-half approach eligible for a checkpoint test. Default compilation changed the last bits of some sums on every chip, with a maximum normalized error of 4.94 × 10⁻⁷. All passed the stress tolerance. The strict build matched the ordered FP32 reference on every tested lane. Start with strict arithmetic for parity work and compare the optimized version separately. None of these tests establish a speedup.

## Checkpoint projection trial

After the synthetic checks passed, the coordinator ran [Prism's projection harness](../../prism/project.cpp) on the eight [shared decode shapes](../decode.sha256). Each trial used the same release libraries, the same [binary hashes](bins.sha), the checked GGUF and identical post-rotation inputs. Each cell sums the median wall times of eight representative matrices multiplied by their actual counts, including the head (401 projections total). Units are ms. These are throughput estimates for independent synchronous ggml graphs. They exclude process startup, weight upload, transforms, attention and recurrence.

| Chip | Off first | On first | On second | Off second | Mean off / on | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [M1](m1/summary.json) | 151.08 | 120.02 | 121.77 | 145.14 | 1.225× | On won in both orders. |
| [M2 Ultra](m2/summary.json) | 25.76 | 18.36 | 20.43 | 26.13 | 1.338× | On won in both orders. |
| [M4 Max](m4/summary.json) | 39.13 | 33.77 | 33.36 | 33.47 | 1.081× | Second pair differs by only 0.11 ms. |
| [M5 Ultra](m5/summary.json) | 24.84 | 19.47 | 19.72 | 25.22 | 1.277× | On won in both orders. |
| [M6](m6/summary.json) | 74.87 | 64.61 | 61.68 | 56.16 | 1.038× | Order reversed the result. |
| [M6 repeat](m6b/summary.json) | 62.09 | 69.91 | 77.07 | 51.67 | 0.774× | No consistent gain across the two runs. |

The [runner](project.py) sets `GGML_METAL_PTQ1_SN=0/1/1/0` in fresh processes. Each graph uses at least 256 MiB of distinct weight buffers, two warmups and seven timed runs. The release compiler logs show `kernel_mul_mv_ptq1_0_f32_sn_r8` loaded in each on process and the ordinary `kernel_mul_mv_ptq1_0_f32_nsg=1…` in each off process. A pipeline-load log alone cannot establish every dispatch. Output bytes changed between modes for all matrices and repeated exactly within each mode. Maximum sampled relative L2 error against the independent FP64 scalar oracle was 4.27 × 10⁻⁶. The oracle checks 128 rows per shape for one input. Generation quality needs separate evaluation.

Each chip directory contains `rows.jsonl` with all timings and errors, `summary.json`, `host.log`, `stderr.log.gz` and `mem.csv.gz`. Pressure was normal with zero new host swapouts. The [monitor](../../monitor.c) observes the Python parent and host counters. Its process columns omit child GPU allocations and cannot estimate model footprint.

To reproduce, build `project` in scratch with the [pinned release](../../prism/fetch_prism.sh), prepare the [shared M=1 inputs](../README.md#common-kernel-inputs), and run the following from the directory containing `project`, `monitor` and `decode/`. Point `RUNNER` at this checkout's `project.py` and `GGUF` at the pinned checkpoint. Use an empty destination and stop on elevated pressure.

```sh
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock \
  "$HOME/GitHub/Borg/scripts/heavy.sh" --quiet --wait 7200 \
  ./monitor mem.csv python3 -B "$RUNNER" ./project "$GGUF" decode results
```

## Signed output check

**Reject the first M2 table kernel.** Its 48.23 ms estimate is invalid. It used the base-three digits 0, 1, 2 as weights. Its NumPy test added one to the signed digits and made the same mistake. The [independent FP64 check](m2-unsigned-failure.json) failed all eight matrices, with relative L2 error 0.352–2.222. For example, row zero of the vocabulary head was 2.02647 instead of 4.58643. The rejected scratch snapshot had SHA-256 prefixes `3b81a0f80703` (Metal), `4ba24bd3a149` (host), `503d1002248b` (Python) and `3d69fc13fdee` (timing JSON).

The [corrected source and M4 timings](https://github.com/mattmireles/lunatic-local/tree/e732c97653b192eb3dbd0a0191c71902549dbcbf/README/Notes/receipts/plan-003/trials/2027-01-02-m4-gemv) subtract the sum of the 128 activations once per block before multiplying by the block scale. The independent check uses signed digits directly. On M4 the [corrected table variant](m4-v3-signed.json) and [row-major control](m4-mv1-signed.json) passed on all eight shapes. The largest sampled relative L2 errors were 2.96 × 10⁻⁷ or less. Both also passed all 512 real rows in the head's last 1,024-row tile.

Run [check_outputs.py](check_outputs.py) in this directory against each variant's fresh output folder containing one `out_K_N.f32` per shape. Preserve the output and input hashes before trying another variant.

```sh
python3 -B check_outputs.py "$GGUF" "$DECODE_DIR" "$OUTPUT_DIR" > signed-check.json
```

The check pins the GGUF and activation manifests, checks all values for finiteness and compares 128 evenly spaced rows per shape plus the head tail against FP64. The relative L2 limit is 0.002 for each check. The eight representative matrices have a combined timing weight of 401. They cover three input widths and a single post-rotation vector per width. They cannot verify every layer or the preceding rotations. This v3 harness saved only the first copy from warm-up. For any candidate that could pass the speed screen, verify the final timed outputs across copies as well and include setup work in the step.

## Run in disposable scratch

Copy `build.sh`, `masked.metal` and `qualify.mm` into one directory on each Mac. Work there. The offline build includes the host-only check and prints hashes. Use `METAL_STD=metal4.0 bash build.sh` for a separate Metal 4 build. Record the actual flags and hashes on each host.

```bash
sw_vers
xcrun metal --version
bash build.sh
./qualify --cpu
```

With the physical Mac's exclusive GPU lock held, run both commands below independently. Each creates one command buffer for two small dispatches. No checkpoint, network connection or model runtime is needed.

```bash
./qualify default.metallib
./qualify strict.metallib --ordered
```

Alternatively, from a shell **outside** the GPU lock, run both checks under one lock. Use this only where the coordinator's normal quiet wrapper is available.

```bash
/usr/bin/lockf -k -t 7200 /tmp/qween-gpu.lock "$HOME/GitHub/Borg/scripts/heavy.sh" --quiet --wait 7200 bash -c '
  rc=0
  ./qualify default.metallib || rc=$?
  ./qualify strict.metallib --ordered || rc=$?
  exit "$rc"
'
```

## Interpretation

- Exit 0 from `--cpu` checks the generated table against an independent floor-difference formula and validates both FP64 signed-trit and ordered FP32 references. The local CPU run found 5,865 of 8,192 stress partials differ between rounded direct sums and the FP32 operation order. The generated table equals the 256 [Prism entries](https://github.com/PrismML-Eng/llama.cpp/blob/30256a29ac568755d53fc5ee2eea3facd0a780a9/ggml/src/ggml-metal/kernels/dequantize.h#L197-L218), SHA-256 `86baec150fd5476d2b9af233b2cddf483fcd332f88c9e874d282cd9021392d9d` for 512 little-endian bytes.
- Exit 0 from a device run requires exact bit patterns in all 256 × 5 combinations for both lanes of a masked half2 and a scalar half, including its raw mask. Each two-bit digit `d` at shift `2j` must widen to `d × 2^(2j−24)`. A field failure can identify flushing or a mask error. The second kernel independently consumes the values inside FP32 FMAs.
- Every one-hot case (128 positions × 256 byte values) and 256 mixed dyadic blocks must produce numerically exact partial dots on all eight lanes, with signed zero treated equally. All 26 packed bytes are exercised, including the two four-digit tails. The five scale cases include the smallest positive normal and subnormal binary16 scale. A failure confined to scale `0001` suggests separate scale handling.
- In 1,024 additional blocks with varying magnitudes, each of the 8,192 partials must be finite and within `64 × FLT_EPSILON × |scale| × sum(abs(x_lane))` of the FP64 signed dot. This diagnostic tolerance allows FP32 cancellation and reassociation. The ordered FP32 reference uses unsigned digits in the source FMA sequence and subtracts the activation sum before applying the scale. `stress_diff_ordered` reports differences from that sequence. `--ordered` requires zero differences, ignoring the sign of zero. The strict library adds `-fno-fast-math` to the default `-O3 -std=metal3.1`. A default pass with differences is evidence of numerical drift, even when the magnitude check passes. Repeat the default library with `--ordered` to make drift fatal.
- Device exit 1 means a numerical check failed. Exit 2 indicates a usage, runtime, build-input or host-oracle error. Keep the first failing row and lane, library hash and device details. Neither library is the vendor binary. This is a per-lane arithmetic test before SIMD reduction, with bounded synthetic F32 inputs. It covers neither overflow extremes nor full row reduction, checkpoint layout validation, transform order, throughput, logits or model parity.
