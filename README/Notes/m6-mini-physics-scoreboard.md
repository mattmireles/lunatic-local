# M6 Mini Physics Scoreboard

Institutional memory for per-family performance measurements on the M6 Mini (`Mac18,5`, 32 GiB,
12-core GPU, macOS 27.2.1, Metal 4, Apple family 11). Each row compares a served model with the
hardware floor: decode against bytes per token over the measured streaming read rate, prefill
against measured tensor throughput, and resident memory against the weights. Timings are M6-only.

**Quick filter:** `grep -n "— Active\|— Resolved" README/Notes/m6-mini-physics-scoreboard.md`

---

## Issue: Physics scoreboard across model families — Active

**First spotted:** 2026-12-31
**Status:** Active (first full sweep done; gaps below are open)

### Method

- `scripts/m6_scoreboard_models.sh tmp/m6/models` fetches one checkpoint per Metal family.
- `scripts/m6_scoreboard.py --model <gguf or dir> --label <name> --modes plain,default --out rows.jsonl`
  starts `lunatic-local serve --ctx 8192`, sends fixed prompts (short, ~900-token long, code,
  prose; greedy; a warm pass then a cold nonced pass), and reads the `lunatic: done` lines plus
  `/usr/bin/time -l` (`maximum resident set size`, `peak memory footprint`). Decode rate is
  `gen / (total_ms - first_ms)` on a repeated prompt, so prefill is excluded.
- `scripts/m6_scoreboard_audio.py` synthesises one 12.6 s clip with Caramel-2 and runs every ASR
  and diarization checkpoint in `tmp/m6/models/{asr,diar}` on it.
- `scripts/paired_decode.sh A B model` runs two `perf_graph` binaries in alternating pairs under
  the GPU lock and reports medians.
- Floor reference: this GPU's streaming read measured 143.5 GB/s (`vk::probe_bw`, 512 MiB);
  GEMV kernels at hidden 4096 reach 90–98% of it. "x" is measured ms per token over that floor;
  below 1.0x means the model reads fewer bytes than the listed basis per token (looped, sparse or
  MoE weights).

### Rows (stock `717a247c` + PR 437, GPU idle, `serve --ctx 8192`)

| Model | Bytes/token basis | Floor | Plain code / prose tok/s | Default code / prose tok/s | Cold TTFT (~0.9k tok) | Max RSS | Peak footprint |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| Qwen3.5-4B Q4_K_M | 2.74 GB | 19.1 ms | 48.9 (1.07x) / 47.3 (1.11x) | 48.4 / 48.3 | 665 ms | 3,141 MB | 1,369 MB |
| Qwen3.5-4B Q4_K_M + DFlash Q8_0 | 2.74 GB | 19.1 ms | 48.0 / 47.4 | 128.9 (0.41x) / 64.5 (0.81x) | 675 ms | 3,130 MB | 1,345 MB |
| Qwen3.5-4B IQ4_XS | 2.48 GB | 17.3 ms | 50.1 (1.16x) / 49.6 (1.17x) | 50.5 / 50.7 | 806 ms | 2,867 MB | 1,345 MB |
| Qwen3.5-4B Q8_0 | 4.48 GB | 31.2 ms | 29.9 (1.07x) / 30.2 (1.06x) | — | 731 ms | 4,750 MB | 1,370 MB |
| Qwen3.5-9B Q4_K_M | 5.68 GB | 39.6 ms | 26.7 (0.95x) / 26.5 (0.95x) | 26.7 / 24.4 | 1,289 ms | 5,863 MB | 1,366 MB |
| Tencent Hy-MT3-1.8B Q4_K_M | 1.35 GB | 9.4 ms | 104.0 (1.02x) / 94.3 (1.13x) | 99.0 / 97.0 | 311 ms | 1,380 MB | 683 MB |
| NVIDIA Nemotron-3-Nano-4B Q4_K_M | 2.90 GB | 20.2 ms | 44.0 (1.12x) / 44.6 (1.11x) | 48.1 / 43.7 | 694 ms | 3,406 MB | 2,549 MB |
| NVIDIA Dory 2.0 4B BF16 (2 loops) | 8.24 GB | 57.4 ms | 17.8 (0.98x) / 17.8 (0.98x) | 26.9 (0.65x) / 20.9 | 1,087 ms | 9,897 MB | 2,685 MB |
| Fermion Neutrino-2 | 5.01 GB | 34.9 ms | 43.5 (0.66x) / 42.9 (0.67x) | — | 2,303 ms | 796 MB | 13,728 MB |
| Muse Glimmer 1.5 30B INT4-Q4_K | 15.69 GB | 109.3 ms | 10.1 (0.90x) / 10.0 (0.91x) | 58.5 (0.16x) / 26.1 (0.35x) | 1,771 ms | 14,333 MB | 14,325 MB |
| Inkling-2-Mini UD-IQ4_XS | 15.73 GB | 109.6 ms | 34.4 (0.26x) / 33.8 (0.27x) | 54.1 (0.17x) / 34.5 (0.26x) | 3,751 ms | 17,124 MB | 3,647 MB |
| Qwen3.6-35B-A3B UD-IQ4_XS | 17.73 GB | 123.6 ms | 51.0 (0.16x) / 48.5 (0.17x) | 47.2 / 46.6 | 775 ms | 18,452 MB | 2,052 MB |
| Flint v1.1 UD-IQ2_XXS | 11.90 GB | 83.0 ms | 69.4 (0.17x) / 69.2 (0.17x) | 77.5 / 78.7 | 675 ms | 11,933 MB | 915 MB |

Default is the server's own drafter choice: DFlash for dense Qwen3.5 when the drafter sits beside
the model, DFlash-2 for Glimmer, dspark for Inkling, inline MTP for Qwen3.6 (47 vs 51 tok/s plain),
Flint's drafter (77 vs 69 tok/s). Qwen3.5-9B has no drafter here and runs plain.

Audio, one 12.64 s clip: Caramel-2 TTS (`--steps 7 --best-of 1`) 3.70 s, RTF 0.29 (3.4x real
time) but `ttfa` equals the whole synthesis; Cohere Transcribe 2.0 Nano 72 ms (176x real time);
Whisper large-v3-turbo 356 ms (35x); Nemotron-3-Diarization 158 ms (80x). Voice ID was not run.

### Findings

- **Dense decode is at the memory ceiling.** Qwen3.5 (0.95–1.17x), Hy-MT3 (1.02x), Nemotron-3-Nano
  (1.12x), Dory 2.0 BF16 (0.98x) and Glimmer plain (0.90x) read their weights once per token at
  close to the streaming rate. The 4B matvec arm is 19.2 ms for 2.73 GB, 99% of the 19.1 ms floor;
  the rest of its 20.8 ms token is ~1.5 ms of small ops and ~0.9 ms of dispatch gaps.
- **Small ops are already fused** (`op 23` is residual-add + RMSNorm + Q8, `op 32` is conv + SiLU +
  alpha/beta). What remains is launch overhead and cross-workgroup reductions, worth roughly
  0.5–0.9 ms of a 21 ms token.
- **Drafters are the decode lever, and verify is their limit.** Qwen3.5-4B with the 0.69 GB DFlash
  drafter reaches 129 vs 48 tok/s on code and 64 vs 48 on prose; Glimmer 30B reaches 58 vs 10 on code.
  Per step the 4B drafts for 10.3 ms and verifies 16 rows in 32–35 ms against a 19 ms byte floor.
  Verify measured on the real engine: 20.6 ms at 1 row, 25.6 at 4, 30.8 at 8, 35.1 at 16 rows, so
  16 rows cost 1.7x one row. Tile-shape changes to the 16-row tier (64x16, 64x8, 64x64) moved it by
  at most 5 percent, so the extra cost is in the row-scaling kernels and needs kernel-level profiling.
- **MTP-inline files do not draft on Metal for dense Qwen3.5.** `unsloth/Qwen3.5-*-MTP-GGUF` carries
  an inline `nextn` block and `info` counts it, but `Qwen35MetalEngine` never calls `GpuDecode`'s MTP
  graphs, so it serves at plain speed (`metal4 (burst-lookup)`).
- **Inkling-2-Mini prefill is slow:** ~900 tokens take 3.75 s cold (about 240 tok/s), against
  0.68–1.8 s for the other large models on this Mac.
- **Memory:** Glimmer keeps 14.3 GB of footprint and Dory 2.0's default on-load `q4_1` mode raises
  footprint from 2.7 GB to 5.5 GB; Qwen3.6-35B, Flint and Neutrino-2 keep a small footprint with
  the weights file-mapped (RSS 11.9–18.5 GB).
- **Nemotron-H chat was broken on Metal** (fixed in PR 437): its `pixtral` pre-tokenizer made the
  tokenizer Tekken, so chat used the Mistral renderer and every turn ended after 0–1 tokens. Nemotron-H
  still reports `cached_tokens = 0` on an identical replay (no prefix cache on Metal).
- **PR 421 (one row per simdgroup) on M6:** 4B −1.16% median (5/5 pairs), 0.8B −1.8% (3/5 pairs,
  noise); M6 stays off that gate.

### Next step

- Measure active bytes per token for the MoE models (Qwen3.6-35B-A3B, Inkling-2-Mini, Flint,
  Neutrino-2) so their floors are real numbers rather than whole-file bounds.
- Profile the Inkling-2-Mini prefill path (240 tok/s) and the 16-row verify kernels.

### Related Guides

- [M6 Mini performance and footprint](m6-mini-performance-and-footprint.md)
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md)
