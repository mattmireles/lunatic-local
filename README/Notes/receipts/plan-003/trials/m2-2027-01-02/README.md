# M2 Ultra 32K attention staging

This is a coordinator-run control in the M2 lane. The M2 lead owns the portable projection trial. The two jobs used separate time windows. The original Q4 schedule did not stage KV positions on this chip. The only environment change is the number of staged positions per lane. Stage 0 runs the generic shader. Both 4 and 8 also specialize the operation and head width, so only their direct comparison isolates staging depth. Split attention is off throughout.

## Results and decision

**Hold the default.** Stage 8 gave the best time in both comparisons and exactly matched all 128 frozen IDs, as did the other settings. The [two saved logit rows](control-logits.jsonl) still differed across independent loads of the same schedule. Reproduce the same prefill state and compare the three schedules from a shared snapshot before attributing any drift or changing production dispatch.

| Stage | Prefix ms, first / second | Cached ms, first / second | Mean prefix tokens/s¹ | Remaining ms | Q4-only budget ms | Both budgets ms | Alternate ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 247.10 / 247.84 | 247.81 / 248.41 | 4.04 | 210.76 | −45.78 | −179.38 | −179.41 |
| 4 | 67.95 / 67.80 | 67.95 / 67.89 | 14.73 | 31.55 | 13.70 | −0.18 | −0.36 |
| 8 | 66.98 / 66.85 | 67.07 / 67.02 | 14.94 | 30.70 | 13.91 | 0.68 | 0.58 |

¹ [Computed](summary.json) as 1,000 divided by mean step time. Each remaining time is the mean of two 32-round replay medians. The [joint budget](../README.md#time-available-for-projections) uses the earlier 31.377 ms Prism Bonsai measurement. These are feasibility estimates, conditional on resolving parity. Q4 throughput improved 3.70× with specialization and staging together. Changing the depth alone from 4 to 8 added only 1.44% to throughput.

- **Drift.** The [old stock and stage 4 rows](frozen-logits.sha) and new c8 and e4 rows match exactly. For the new repeats at stages 0, 4 and 8, cached cosine was 0.999995, 0.999411 and 0.999883. The last two are below 0.9999, the separate PTQ parity threshold. The largest observed difference against a0 was 1.003 logits on b4 cached. Even the first branch differs before the [first timed decode](../../p003v2.patch#L348). Greedy agreement alone cannot qualify the change.
- **Memory.** The six retained trials had normal pressure, zero swap-ins and zero swapouts. Peak process footprint was 34.750–34.754 GiB. Peak host wired growth was 35.63–36.41 GiB. Peak host compressor growth reached 3.08 GiB in a0 and 2.32 GiB in d8. Do not credit an RSS reduction.

## Reproduction

Use an M2 Ultra with 64 GiB, macOS 27.3.1 and the pinned [controls build](../../controlbuild.sh). The measured binary was the original `3e5b8c02` build plus the diagnostic patch, with the same SHA-256 as the M5 lead's `d3a4629e` rebuild. [Input digests](inputs.sha) also cover the monitor, short and suffix JSON files, and the 16,810,714,336-byte Q4_K_M file. The host has 60 GPU cores and 16 KiB pages.

Copy `run.sh`, `arm.sh`, `inputs.sha`, the rebuilt `controls` and `monitor`, and `short.json` and `suffix.json` into a fresh scratch directory. Run `bash run.sh /absolute/path/to/Qwen3.8-27B-Q4_K_M.gguf`. The script checks all five hashes. If rebuilding changes the two binaries, record the source and compiler. In scratch use `shasum -a 256 controls monitor > rebuilt.sha`, append the last three lines of the original `inputs.sha` unchanged, and use the resulting file as the scratch `inputs.sha`. Keep the checkout and model outside the output directory. Only an isolated machine with sufficient memory should use the 262,144-slot capacity.

- Every process starts empty with the memory sidecar, bank budget zero, FP16 KV, greedy sampling and no speculation. The 32,000-token prompt produces 64 tokens. The second branch reuses 32,063 positions and processes 65 more tokens before another 64 outputs. Each branch times 63 decode intervals.
- The [fused kernel selection](../../../../../../crates/model/src/gpu.rs#L643) takes specialization 2 from the stage setting. The [Metal loop](../../../../../../crates/vk/metal_shaders/attn.metal#L353) preloads that many rows. `LUNATIC_ATTN_SPLIT=0` excludes the split pipeline at construction. The `split` value inside `replay.json` is the potential partition count. It does not indicate which shader ran.
- The [arm script](arm.sh) records memory every 100 ms, stops on critical or sustained elevated pressure, checks thermal warnings and preserves SHA-256s of the two logit rows and three captured activations. `phys_footprint`, RSS and host wired growth overlap. Compression and swap are host-wide. Do not add these counters.
- The planned order was 0, 4, 8 then 8, 4, 0. The retained order was 0, 4, 8, 8, 0, 4. After the first three arms the coordinator paused the queue for the M2 lead's GPU window. The first reverse stage 8 run overlapped brief projection tests during prefill from 02:47:43 to 02:48:29 PT. We excluded that entire run and restarted stage 8 at 02:50:20 after the other lead confirmed a stop. Only the uncontended repeat appears as d8. The first reverse stage 4 run was also [excluded](excluded/e4-pressure.csv.gz) after the full trace showed 40 elevated-pressure samples during prefill and 20 host swap-ins. We repeated that arm after stage 0. The retained 8 versus 4 comparison still reverses order. The second 4 versus 0 comparison does not. The fresh processes in the second half reuse the verified inputs. Each run holds both exclusive locks and releases them for at least 12 seconds before the next load.
- From a checkout with these scripts, run `python3 -B logits.py /absolute/path/to/scratch/runs > control-logits.jsonl` here while the FP32 files are available. This compares every other arm against a0 and the same-depth repeats against one another. The two rows correspond to the end of each prefill. They cannot establish per-step decode logit parity. Retain the per-arm JSON snapshots, logs and hashes and gzip each `mem.csv`. Omit the duplicated `run.jsonl`, executable, model, scratch symlinks and derived binary files. With the recorded directory layout run `python3 -B summarize.py` here to recompute the tables and the comparison with the prior Prism run. No same-session Prism repeat is implied.

## M2 lead: isolated repeated-KV decode attention (`kv-repeat-m2.jsonl`)

The [M5 harness](../m5-2027-01-02/kv-repeat/README.md) (`kvbench`, `kv_attn.metal`) plus staged variants in a
local `kv_attn_m2.metal`: 32,000 positions, 32 splits, 16 layers, three passes in forward and reverse order,
under the M2 GPU lock inside `heavy.sh --quiet`. All nine kernels match a numpy attention reference to
`max_rel = 3.88e-06`; the staged R=1 kernels write partials bit-identical to the unstaged kernel.

| kernel | queries per warp | GPU ms, median of three passes | min |
| --- | ---: | ---: | ---: |
| `kv_r1_pf` | 1 | 7.460 | 7.407 |
| `kv_r3` | 3 | 3.832 | 3.768 |
| `kv_r6` | 6 | 15.319 | 15.292 |
| `kv_s1_b4` | 1, 4 staged | 9.217 | 9.107 |
| `kv_s1_b8` | 1, 8 staged | 33.620 | 33.478 |
| `kv_s2_b4` | 2, 4 staged | 8.480 | 8.434 |
| `kv_s3_b4` | 3, 4 staged | 18.496 | 18.467 |
| `kv_s3_b8` | 3, 8 staged | 9.970 | 9.947 |
| `kv_s6_b4` | 6, 4 staged | 23.648 | 23.629 |

Sharing each key and value row across three query heads halves the 16-layer scan on this chip. Staging
more positions per lane is slower here, which differs from the M5 result.

## M2 lead: PTQ1_0 decode GEMV experiments (`gemv-m2.json`)

Scratch harnesses `tmp/ptq`, `tmp/ptq2` and `tmp/ff` in the M2 worktree; sources are not in Git. The signed
weight-stationary kernel (`v3.metal`, `v3host.mm`, `v3run.py`) is exact on all eight shapes and reproduced on
M4, and slower than the baseline kernels on both chips (M4 measured 47.3 ms for the 401 projections). On this chip a
table read per weight byte costs about 15 FP32 ops when the table is hot and far more when per-slot tables are
not resident, so lookups do not pay for ternary decode here.
