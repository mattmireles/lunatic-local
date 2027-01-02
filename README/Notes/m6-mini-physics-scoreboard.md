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

### Decision-8B and long context (stock `8c62216a`, `scripts/m6_decision_footprint.py`)

| Model | Context | State | Max RSS | Peak footprint | Resident when idle | Q=1 | Q=8 | Swapouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron-3.5-Decision-8B Q4_K_M | 8,192 | ~3.3k tok | 6,224 MB | 846 MB | 6,861 MB (dirty 841 MB) | 227–239 ms | 1.96–2.11 s | 0 pages |
| Nemotron-3.5-Decision-8B Q4_K_M | 32,768 | ~3.3k tok | 6,224 MB | 846 MB | 6,861 MB (dirty 841 MB) | 227–239 ms | 1.96–2.11 s | 0 pages |
| Nemotron-3.5-Decision-8B Q4_K_M, PR 424 loader | 8,192 / 32,768 | ~3.3k tok | 6,221 MB | 842 MB | 6,861 MB | 227–239 ms | 1.97–2.06 s | 0 pages |

- The PR 424 loader does not move this engine: it holds its own copy of `token_embd` and a
  full `n_tok x n_embd` host buffer. A 32K-token state did not finish its first call within
  4.5 minutes on this Mac while another session held the GPU outside the lock (about 128 MB
  free, 2.3 GB swapped), so long-state rows still need a quiet machine.
- Answers are identical at both context sizes and with both loaders (`is_duplicate` 0.9991,
  `owner` billing, `urgency` 1.970, `refund_due` 0.9973, `prod_impact` 0.9976, `channel` phone,
  `priority` 1.958, `needs_eng` 0.842).

### Long context on M6 (stock `7ad0bdc2`, GPU lock held, warm server)

| Model | Prompt | Context | First token | Peak footprint | Max RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nemotron-3.5-Decision-8B Q4_K_M, Q=1 | 8,035 tokens | 32,768 | 17.75 s (`StateSeesNoQuestions` 18.13 s) | 2,293 MB | 6,083 MB |
| Nemotron-3.5-Decision-8B Q4_K_M, Q=1 | 16,035 tokens | 32,768 | 50.07 s (`StateSeesNoQuestions` 50.89 s) | 4,187 MB | 6,583 MB |
| Qwen3.5-4B Q4_K_M | 30,000 tokens | 32,048 | 55.5 s (about 540 tok/s) | 3,403 MB | 3,956 MB |
| Qwen3.5-4B Q4_K_M, upstream `9b5f3a26` + PR 424 GDN NAX | 30,000 tokens | 32,048 | 53.0 s | 2,611 MB | 3,893 MB |
| Qwen3.5-4B Q4_K_M, fork `e11e98cd`, same-binary pair, `LUNATIC_ATTN_NAX` off against on (off, on, on, off; fresh server each run; context 32,048) | 8,000 / 30,000 characters | 32,048 | 8K: 6,824 / 6,884 ms off, 4,680 / 4,707 ms on. 30K: 52,729 / 52,840 ms off, 24,012 / 24,681 ms on | — | each arm repeats within 1%; reply identical across all eight runs on this prompt |
| Qwen3.5-4B Q4_K_M, fork `e11e98cd`, attention kernel on in every run, gated-delta fast path (`LUNATIC_GDN_FAST=1`) against the reference path (`LUNATIC_GDN_FAST=0`); fast, reference, reference, fast; fresh server each run | 30,000 characters | 32,048 | fast 22,676 / 24,593 ms, reference 23,066 / 24,285 ms (ratio 0.998, ranges overlap) | — | the gated-delta scan is not a measurable share of the remaining 24 s; reply identical in all four runs |
| Qwen3.5-4B Q4_K_M, fork `e11e98cd`, `perf_graph --pp` GPU time (one run of three trials per cell), `LUNATIC_ATTN_NAX` off / on | 512 / 2,048 / 4,096 tokens | — | per prompt token: 697 / 670 µs at 512, 804 / 729 µs at 2,048, 977 / 804 µs at 4,096 | — | the cost per prompt token rises with length (with the kernel on, 1.20x from 512 to 4,096 tokens; off, 1.40x); the kernel does not change the fixed per-token cost, about 670 µs, and reduces only the part that grows with length |
| Qwen3.5-4B Q4_K_M | 60,000 tokens | 62,048 | 191.6 s | 5,527 MB | 4,986 MB |
| Qwen4-35B-A3B UD-IQ4_XS | 30,000 tokens | 32,048 | 10.9 s (about 2,750 tok/s) | 22,680 MB | 16,829 MB |
| Qwen3.5-9B Q4_K_M | 30,000 tokens | 32,048 | 66.6 s (`LUNATIC_ATTN_NAX` 38.0 s) | 3,400 MB | 6,745 MB |
| Qwen3.5-27B IQ4_XS (`671ac5fe` binary, sidecar built on first load) | 30,000 tokens (22,896 by the server's count) | 32,048 | 221.2 s (about 104 tok/s) | 4,820 MB | 12,881 MB |
| Qwen3.5-4B Q4_K_M | 100,000 tokens | 104,448 | 497.6 s | 8,977 MB | 6,395 MB |
| Nemotron-3.5-Decision-8B Q4_K_M, chunked workspace (`perf/decision-chunked-fit` `83a3d493`), Q=1 | 8,035 tokens | 32,768 | 16.03 s | 605 MB | 5,722 MB |
| Nemotron-3.5-Decision-8B Q4_K_M, chunked workspace, Q=1 | 16,035 tokens | 32,768 | 47.59 s | 894 MB | 5,824 MB |
| Nemotron-3.5-Decision-8B Q4_K_M, upstream/main `dfe334b9` (right-sized workspace), Q=1 | 8,035 tokens | 32,768 | 17.41 s | 1,555 MB | 5,721 MB |
| Nemotron-3.5-Decision-8B Q4_K_M, PR 452 head `86ecc8f4` (runtime-source equivalent to the current head `6360ab15`), Q=1, stock vs `LUNATIC_DEC_ATTN=1`, single-question default layout | 8,035 tokens | 32,768 | 20.3 s stock -> 15.6 s kernel (medians of nine frozen cases; every case 1.27-1.32x faster) | — | ~5.9 GB resident, zero new swap-outs |
| Nemotron-3.5-Decision-8B Q4_K_M, same binary, **five alternating pairs** (ten fresh servers: stock, kernel, repeated five times), single-question default layout | 8,035 tokens | 32,768 | **19.96 s stock -> 15.40 s kernel** (median of case medians over five pairs; every case 1.29-1.30x) | — | no answer change in any pair; largest stock-vs-kernel probability difference 0.0017; each arm returns the identical probability on all five passes |
| Nemotron-3.5-Decision-8B Q4_K_M, PR 452 head `5bb5d358`, **five alternating pairs** (ten fresh servers: stock, kernel, repeated five times), single-question default layout | 16,000 tokens | 32,768 | **56.51 s stock -> 39.08 s kernel** (median of case medians over five pairs; every case 1.44-1.45x) | — | no answer change in any pair; largest stock-vs-kernel probability difference 0.0007; each arm returns the identical probability on all five passes; zero new swap-outs |
| Nemotron-3.5-Decision-8B Q4_K_M, PR 452 head `5bb5d358`, **five alternating pairs** (ten fresh servers: stock, kernel, repeated five times), single-question default layout | 32,000 tokens | 32,768 | **183.33 s stock -> 119.56 s kernel** (median of case medians over five pairs; every case 1.53x) | — | no answer change in any pair; largest stock-vs-kernel probability difference 0.0008; each arm returns the identical probability on all five passes; zero new swap-outs over the 4.6-hour run |
| Nemotron-3.5-Decision-8B Q4_K_M, merged tree `bdeee4c0` (PR 452 and PR 460 landed), **five alternating pairs** (ten fresh servers: stock, kernel, repeated five times), single-question default layout | 16,000 tokens | 32,768 | **54.32 s stock -> 37.36 s kernel** (median of case medians over five pairs; every case 1.45-1.46x; stock passes 53.86-54.59 s, kernel passes 36.88-37.73 s) | — | no answer change in any pair; largest stock-vs-kernel probability difference 0.0007; each arm returns the identical probability on all five passes; zero new swap-outs |
| Nemotron-3.5-Decision-8B Q4_K_M, merged tree `fd6d224f` (upstream `fb5fef4f`, includes PR 472; binary `44c15473`), one alternating pair, single-question default layout | 16,000 tokens | 32,768 | **54.71 s stock -> 37.78 s kernel** (per-case 1.44-1.50x) | — | no answer change; largest probability difference 0.000732; per-case probabilities identical to the `bdeee4c0` five-pair run; zero new swap-outs |
| Nemotron-3.5-Decision-8B Q4_K_M, merged tree `fd6d224f`, first pair of a five-pair run stopped partway (different server session and binary build from the row above) | 16,000 tokens | 32,768 | 54.96 s stock -> 38.01 s kernel (1.45x, pass 0 of a planned five) | — | not a full gate; the five-pair gate on record is the `bdeee4c0` row |
| Nemotron-3.5-Decision-8B Q4_K_M, PR 452 head `86ecc8f4` (runtime-source equivalent to the current head `6360ab15`), Q=1, stock vs `LUNATIC_DEC_ATTN=1`, single-question default layout | 16,035 tokens | 32,768 | 56.9 s stock -> 39.8 s kernel (medians of nine frozen cases; every case faster, 1.42-1.46x) | — | ~5.9 GB resident, zero new swap-outs |
| Nemotron-3.5-Decision-8B Q4_K_M, PR 452 head `86ecc8f4` (runtime-source equivalent to the current head `6360ab15`), Q=1, stock vs `LUNATIC_DEC_ATTN=1`, single-question default layout | 32,000 tokens | 32,768 | 184.2 s stock -> 121.6 s kernel (medians of nine frozen cases; every case 1.45-1.52x faster) | — | ~6.2 GB resident, zero new swap-outs |
| Qwen4-35B-A3B UD-IQ4_XS, ctx 65,536, engine `metal4 (plain+f16gdn+kv_nvfp4)` | 60,000 tokens | 65,536 | 19.7 s (first token; about 3,000 tok/s) | 3,237 MB | 12,988 MB |

- Correction (2027-01-01): the stalls recorded in this paragraph, and the "wired about 12 GB"
  figure, were caused by a leftover Decision-8B server from this lane's own footprint measurement
  that held 7.5 GB of GPU memory, not by the layout or the request. With it stopped, three
  questions in one request at a 16,035-token state run at about 6 GB resident with zero new
  swap-outs: on the PR 452 binary, nine frozen cases give no answer change across all 27 answers,
  a largest probability change of 0.0011, and a median 59.8 s stock against 41.0 s with
  `LUNATIC_DEC_ATTN=1` (1.46x). The tightest margin in that set is the urgency score on case 70
  (+0.06), which keeps its answer on both paths. The original 8K paragraph follows.
- The PR 452 gate script with the default StateSeesOwnQuestions layout could not run at 8K on
  this Mac: it packs the state once per question, and stalled three times.
  With `LUNATIC_NEMOTRON_DECISION_LAYOUT=state_sees_no_questions` on both arms it completes:
  27 frozen cases at an 8,035-token state give 0 flips, max probability delta 0.00096 (nine
  cases with margins at or below 0.14 all keep the stock pick), and 16.1-16.4 s with the
  attention kernel against 21.5-21.7 s on stock. A single-question call on the same build at
  ctx 32,768 takes 17.6 s with a 1,559 MB footprint (upstream/main: 17.4 s). With each frozen
  case asked as one question on the default layout: 0 decision flips of 9, largest probability delta
  0.0017, median 19.9 s stock against 15.0 s with the kernel.
- `phys_footprint` understates what the decision engine holds: about 9.3 GB stayed wired system-wide
  during the chunked 8K and 16K runs, and a 16K Q=8 run stalled with 13 GB wired while another session
  kept 7.9 GB in swap. Q=8 beyond 8K is not measurable on this Mac in that state.
- Decision-8B with a 32,000-token state (Q=1) fits this 32 GB Mac. Correction (2027-01-01): an earlier
  revision said it did not finish within 12 minutes, wired about 11.5 GB while 5.9 GB sat in swap, and
  "does not fit with the stock workspace sizing". That run was competing with a leftover Decision-8B
  server from this lane's own footprint measurement that held 7.5 GB of GPU memory; the stall was
  memory contention from that process, not the workspace. With it stopped the full gate above ran at
  about 6.2 GB resident with zero new swap-outs, and a stock 32K request takes about 184 s. The 6.2 GB
  is the server process's resident size, not its total working set.
- Both engines slow down by about 3x per doubling of the prompt length below 16K: attention
  dominates and runs far below the chip's multiply rate. The decision workspace adds about
  2 GB per 8K state tokens on top of the 5.8 GB mapping; the shared-state layout changes nothing
  at Q=1. An earlier 32K-state call that did not finish in 5.5 minutes ran while a leftover
  server from this lane's own measurement held the GPU and is not a result.

### Idle first-request latency (M6, 2027-01-01)

Plan 001's idle-wake causality test on Apple M6 (Mac18,5, macOS 27.2.1). Stock binary
`9fb0fef8...6147a2` built from `bdeee4c0` (upstream/main plus PRs 452/460/465, no environment
set), Qwen3.5-0.8B-Q4_K_M, `serve --ctx 16384 --no-draft --no-mmproj`, harness on
`plan/001-agree-01a2` under the GPU lock. First-token time as the client sees it, ms;
n=10 per cell (median [min-max]).

Arms: `none`; `gpu` (a tiny keepwarm Metal kernel every 20 ms); `gpu_mem` (keepwarm streaming
512 MB per tick); `cpu` (one busy core in a separate process); `gpu_stop_<ms>` (keepwarm stopped
that many ms before the request); `cpu_duty_<p>` (one core spinning p percent of every 10 ms).

Harness `66e7a660`, idles 3 and 30 s, seven arms. No prefix hits: the prompts are 168-173 tokens
and every request has `cached_tokens = 0` (the only anchor saved is at the full prompt length, the
stride is 512 tokens, and each timed suffix differs from the warm one), so the timed request is a
cold prefill of the prompt plus one token.

| arm | idle 3 s | idle 30 s |
| --- | ---: | ---: |
| `none` | 82.44 [74.49-85.82] | 82.98 [77.08-85.79] |
| `gpu` | 79.45 [67.42-84.68] | 83.00 [64.55-85.05] |
| `gpu_mem` | 104.17 [76.21-126.16] | 114.15 [84.42-124.25] |
| `cpu` | 53.95 [52.13-58.79] | 54.48 [52.62-55.83] |
| `gpu_stop_20` | 81.88 [73.10-88.20] | 84.00 [74.28-86.21] |
| `gpu_stop_100` | 82.22 [74.33-85.69] | 83.76 [79.49-85.78] |
| `gpu_stop_500` | 82.39 [69.26-84.86] | 82.92 [75.97-85.38] |

Harness `e0397de3`, idles 1 and 30 s, four arms. Cached prefix extension: 157-159 of 187-190
prompt tokens cached on all 80 rows.

| arm | idle 1 s | idle 30 s |
| --- | ---: | ---: |
| `none` | 38.84 [33.15-39.92] | 41.50 [35.00-45.36] |
| `cpu` | 30.27 [29.96-31.33] | 31.44 [30.78-32.60] |
| `cpu_duty_10` | 37.34 [31.87-39.92] | 41.46 [36.39-45.27] |
| `cpu_duty_1` | 37.06 [34.11-39.79] | 43.01 [32.88-45.43] |

- **GPU keep-warm removes nothing.** `gpu` is 4% better than `none` at 3 s and 0% at 30 s,
  `gpu_mem` is 26-38% worse, and the `gpu_stop` arms are within noise of `none`. Not GPU power
  state.
- **One busy CPU core removes the whole penalty.** 28.4 ms at 3 s and 28.5 ms at 30 s in the miss
  shape (82.4 -> 54.0, 83.0 -> 54.5), which is the same as a request arriving under 0.5 s after
  the previous one (server-side warm median 58 ms). 8.6 ms at 1 s and 10.1 ms at 30 s in the
  cached shape (38.84 -> 30.27, 41.50 -> 31.44). The server's own `first_ms` shows the same split
  (cpu 53.0/52.5 against none 79.5/80.0 ms in the miss shape), so the time is inside the server.
- **The miss shape does not grow from 3 s to 30 s** (82.44 against 82.98); the 1 s smoke was
  already 80.7 against 54.3 with `cpu`. The slow state is entered within about a second and stays
  flat.
- **Duty ticks do not hold the fast state.** `cpu_duty_10` saves 1.5 ms of the 8.6 ms penalty at
  1 s (18%) and 0.0 ms at 30 s; `cpu_duty_1` saves 1.8 ms (21%) at 1 s and is 1.5 ms slower than
  `none` at 30 s. Both ranges overlap `none` at both idles.
- Plan room context: the other chips tested (M2 Air, M4 Max, M5 Ultra) give the same answer --
  GPU arms nothing, `gpu_mem` worse, one busy CPU core recovers the penalty. `LUNATIC_QOS=interactive`
  does nothing on M2 Air, and a spin-wait build (`LUNATIC_SPIN_WAIT=1`) is the next switch on
  that lane. No engine change came out of the M6 rows.

### Pull request state

- PR 424 (`perf/m6-mini-upstream`, the M6 memory and GDN prefill work) is merged upstream
  (`0f11c6ed`, 2027-01-01) at `fdb39f31`.
- PR 452 (the Decision-8B attention path on the Neural Accelerators, opt-in) is merged upstream
  (`73e7f3bc`, 2027-01-01). The M6's five-pair rows in this note were measured at its `5bb5d358`
  head, before the merge commit.
- PR 437 (Nemotron chat rendering) is merged upstream (`09d1a5ec`).
- PR 464 (the diagonal-tile rescale of the prefill attention accumulators) is merged upstream
  (`bc94e594`, 2027-01-01); the M6 pair is in the fleet table below.
- This branch was merged with upstream/main at `8cca84e5` (after PRs 460 and 465 landed) and again
  at `fd6d224f` (upstream `fb5fef4f`, 2027-01-01: PRs 464, 465, 466, 467, 468, 469, 470, 471, 472,
  473, 474, 477). PR 460 and PR 465 change the Decision-8B engine's scratch sizing and the small
  Qwen3.5 models' prefill, so the decision rows above describe the code before PR 460, except the
  merged-tree 16K row. That row was rerun on the `8cca84e5` tree (source `bdeee4c0`, binary built
  from it): 54.32 s stock against 37.36 s kernel, 1.45x, no answer change, largest probability
  difference 0.0007. Both arms are about 4% faster than before PR 460 (56.5 -> 39.1 s on the
  `5bb5d358` head), so the speedup holds. The 8K, 32K and multi-question rows have not been rerun
  on a merged tree. The `fd6d224f` merge also brings PR 466 (opt-in lossless state K/V cache),
  PR 467 (opt-in paired-head tile for the decision attention) and PR 472 (a fix to the accelerator
  decision attention), all merged after the 16K row was measured. On the `fd6d224f` tree one
  alternating pair at 16K (binary `44c15473`) gives 54.71 s stock against 37.78 s kernel, 1.45x,
  no answer change, largest probability difference 0.000732, and the per-case probabilities are
  identical to the `bdeee4c0` five-pair run, so PR 472 changes nothing measurable at Q=1. A
  five-pair run on that tree was stopped after its first pair (54.96 -> 38.01 s, 1.45x) at the
  user's wrap-up, so `fd6d224f` has one full pair and a second pair's pass 0, not a five-pair gate.
- PR 476 (decision attention default-on for accelerator devices at 32,768 tokens or fewer, with
  `LUNATIC_DEC_ATTN=0` opting out) is open at `93afdaab`; the M5 lane's default-vs-off gate is in
  the plan room. The M6 rows in this note were measured with the kernel opt-in and the switch set on
  the kernel arm only.

### Fleet pull requests measured on M6

| Change | 4B Q4_K_M | 9B Q4_K_M | Verdict for M6 |
| --- | ---: | ---: | --- |
| PR 421 one row per simdgroup | 20.76 to 20.52 ms/token (-1.16%, 5/5 pairs) | — | below the 5% gate; M6 stays off |
| PR 443 gemv_kq instruction cuts | 20.11 to 20.01 ms/token (-0.5%, 5/5 pairs) | 36.68 to 36.04 ms/token (-1.7%, 4/5 pairs) | small gain; M6's matvec is memory-bound |
| PR 445 16-bit weight copies | pp512 377 to 488 ms (-20%), pp4096 4,263 to 4,924 ms (-15%) | — | slower on M6; stays off |
| PR 458 overlap V staging with prefill softmax (default) | pp4096 about 1,060-1,140 tok/s against about 960 before it | — | helps on M6 |
| `LUNATIC_PF_TRUNK_BN=128` wide token tile | pp512 315 -> 375 ms (-16%), pp4096 3,601 / 3,857 -> 4,063 / 4,101 ms (-8 to -11%) | — | slower on M6; keep off |
| PR 464 first version, the unity-rescale skip (fork `8a7f231d`) | 4B pp512 315 -> 354 ms (-11%), pp4096 within noise; 9B pp512 625 -> 650 ms (-4%); greedy text identical | — | no gain on M6; superseded by the row below |
| PR 464 current head `69147f59`, the diagonal-tile rescale, as a same-model pair on this Mac (base `42d14e94`, the last upstream commit before PR 464, against new `69147f59`; no switch; five alternating rounds; GPU time, median of three trials per run) | Qwen3.5-4B Q4_K_M: pp512 383.6 -> 372.7 ms (-2.8%), pp4096 4,100.5 -> 3,376.8 ms (-17.6%); new faster in 5 of 5 paired rounds at both sizes | — | gains on M6; greedy verify line identical |
| PR 464 current head `69147f59`, same pair on the 9B (three alternating rounds) | Qwen3.5-9B Q4_K_M: pp512 676.1 -> 654.4 ms (-3.2%), pp4096 6,466.6 -> 5,736.7 ms (-11.3%); new faster in 3 of 3 paired rounds at both sizes | — | gains on M6; greedy verify line identical |
| NAX attention kernel (fork `164601e3`, `LUNATIC_ATTN_NAX=1`) | Qwen3.5-4B first token: 8K prompt 6.82 -> 4.88 s (1.4x), 16K 19.2 -> 11.7 s (1.64x), 30K 53.3 / 53.5 -> 25.9 / 25.3 s (2.1x, two alternating pairs), 60K 182.5 -> 68.9 s (2.6x), 100K 497.6 -> 142.3 s (3.5x); 9B at 30K 66.6 -> 38.0 s (1.75x) | — | 4B greedy text: 9 of 12 frozen short prompts and 1 of 4 long prompts identical, each arm repeating itself; 9B: 10 of 12 short and 3 of 4 long prompts identical. Opt-in only. |
| GDN NAX fast path (`LUNATIC_GDN_FAST=1`, on by default) against the split FP32 path, upstream/main `8f4dbdca` | 4B greedy text: 12 of 12 short and 4 of 4 long prompts identical | — | the default GDN path keeps greedy text on this set; the attention kernel does not |

The frozen set is `scripts/m6_attn_parity.py` (Qwen3.5-4B Q4_K_M, `--ctx 8192`, greedy, thinking off,
96 tokens; 3 code, 3 JSON, 3 prose, 2 chat and 1 short prompt, each arm run twice). On four
8,000-token licence prompts (`--only long`) only 1 of 4 answers is identical; the others diverge at
characters 36, 95 and 252. The 4B's first-token gain starts at 8K on this chip (1.4x), not above it as on the M5 Ultra.

Second-opinion debate `lunatic-local-plan-001` #724 (two independent reviewers) agreed that the
attention kernel only helps dense Qwen3.5 at long context, that a last-position margin fallback
cannot restore identical text, and that bit-exact agreement with `matmul2d` is unproven. The
recommended exact path is a scheduling-only rewrite of the stock kernel (spread the softmax over
all eight simdgroups, fewer barriers), bounded by the 32 KiB threadgroup limit at head size 256.

### Inkling-2-Mini dense multiply (held on the fork, default off)

`LUNATIC_INK_GEMM_Q8_NAX=1` routes Inkling's Q8_0 dense projections through the NAX `qwen4_mm`
kernel: pp512 338 to 380 tok/s (+12.6%). It is not bit-identical (`gemm_q8` applies both scales
in FP32 after an exact integer product, `qwen4_mm` pre-scales in FP16), and the synthetic
23-format test flips its prefill argmax, so it is not proposed. The exact variant needs the
post-scaling added to `qwen4_mm`. Inkling prefill spends 58% in the grouped expert multiplies and
19% in dense `gemm_q8`; an RTX 3090 does 2,558 tok/s pp512 and 101 tok/s decode on the same file.

### Next step

Decision and coding rows measured on this Mac on 2027-01-01 (details in the tables above):

- **Decision-8B, PR 452 kernel (`LUNATIC_DEC_ATTN=1`, opt-in).** Five alternating pairs at an 8K,
  16K and 32K state; three questions in one 16K request; eight questions in one 16K request on 26
  near-threshold cases. No answer changed in any of them; speedup 1.30x at 8K, 1.45x at 16K, 1.53x at
  32K over five pairs. The path is not exact (probabilities move by up to about 0.002), and none of
  it supports a default on another chip.
  On the head these rows were measured against (`86ecc8f4`, runtime-source equivalent to
  `6360ab15`), the accelerator path is used only when the switch is on, the GPU has Neural
  Accelerators, the head size is 128, and the request is at most 32,768 tokens
  (`ATTENTION_LONG_CONTEXT_MAX_TOKENS` in `crates/kernels/src/nemotron_decision.rs`); a longer
  request falls back to the stock tile path with no speedup. The single-question requests in these
  rows were under that limit, so the one-question rows at 8K, 16K and 32K describe the accelerator
  path. The 32K row sits just under the limit, so no state above 32K has a measured speedup on this
  head.
  Unresolved for the three-question and eight-question 16K rows: on that head the path was chosen by
  the packed row count, and PR 452's next commit (`5bb5d358`) states that a three-question request
  above about 10,900 state tokens therefore never reached the accelerator path. Yet in both runs the
  kernel arm's answers differ from the stock arm's (on all 27 three-question rows and on 193 of 208
  eight-question rows) and the kernel arm is faster by the same 1.44-1.46x as the single-question
  run, which a stock-versus-stock comparison would not show. Those two facts have not been
  reconciled, so these two rows should not be cited as accelerator-path measurements until they
  are rerun on `5bb5d358` or the discrepancy is explained.
  Rerun on `5bb5d358` (2027-01-01): three questions in one request, **default layout**, nine frozen
  cases at a 16,035-token state. No answer change across the 27 answers, largest probability change
  0.0012, median 170.1 s stock against 117.7 s with `LUNATIC_DEC_ATTN=1` (1.45x), about 6.2 GB
  resident, zero new swap-outs. The two paths differ on 24 of the 27 rows, so on this head the
  default-layout request does reach the accelerator path. Its speedup matches the old head's
  default-layout result (1.46x), which suggests the old head reached the accelerator path for these
  requests too; that is an inference from the matching numbers, not a direct observation.
- **Coding at long context.** Qwen3.5-27B IQ4_XS at 30K (221 s to first token, decode at its memory
  floor) and Qwen4-35B-A3B at 60K in a 65,536 context (19.7 s to first token; fits by swapping about
  3 GB).
- **PR 464 on the M6.** The current head is faster than its base on two models at two prefill sizes
  with identical greedy text; the earlier M6 row that found it slower measured the PR's first version.

Still open on this Mac:

- The PR 452 default gate as the plan defines it: five alternating pairs per chip. Done on this
  Mac at all three lengths, each with no answer change and identical probabilities on every pass:
  8K state (1.30x, on the older runtime-equivalent head), 16K state (1.45x) and 32K state (1.53x),
  the last two on the current head `5bb5d358`. The 16K five-pair was rerun on the merged tree
  (`bdeee4c0`, after PR 460): 54.32 -> 37.36 s, 1.45x, no answer change, max probability
  difference 0.0007. On the current merged tree (`fd6d224f`, which adds PR 472): one full pair
  54.71 -> 37.78 s (1.45x) and one pass of a second pair (54.96 -> 38.01 s), no answer change,
  same per-case probabilities. A full five-pair run on `fd6d224f` was stopped at pass 1 of 10
  when this lane wrapped up; the five-pair gate on record remains the `bdeee4c0` one. Nothing
  above the 32,768-token limit has a speedup
  on this path, and the plan room's M5 result at 100K tokens found the stock model's own answers
  do not separate the choices there.
- The Qwen4-35B-A3B 30K and 60K rows use different cache formats, so the effect of context length
  on that model's first-token time is not established; one pair at a fixed cache setting would
  settle it. Neither long-context row's output was checked against a reference.
- Decode on the dense models (Qwen3.5-4B, 9B, 27B) runs at this Mac's memory floor, so plain decode
  has nothing left to gain there. The remaining decode lever is a draft model, which the owner has
  paused.
- No dispatch-count or per-dispatch-cost measurement exists for the Qwen4 graph on this Mac, so
  whether the small-operation fusion seen on other chips would gain here is unknown.

### Decision-8B first-request "hang" was a measurement fault (2027-01-01, correction)

An earlier revision of this note reported that a fresh Decision-8B server hangs its first request in
a GPU wait. That report was wrong and is withdrawn. What was actually observed:

- **Reproduction with separate log files.** A fresh `serve --ctx 32768` (binary rebuilt from
  `6ee65cf5`) answers a 40-token `/v1/systemone` request sent as soon as `/v1/models` answers in
  0.27 s (`is_duplicate` 0.999027), with Metal 4 on. The same request sent through the real
  `serve::http::serve_with_opts` in-process returns HTTP 200 in 0.28 s.
- **Why it looked like a hang.** The reproduction script pointed the server's stdout and the probe's
  result at the same file. The server holds the file open without append mode, so its later writes
  overwrote the probe's line. The script then also treated `/status` as proof: this server does not
  count decision requests (`requests.submitted` stays 0 after a successful `/v1/systemone`), so a
  zero counter was never evidence of a hang. In the three runs that were read as hangs (Metal 4 on,
  `LUNATIC_METAL4=0`, `LUNATIC_METAL4=0 LUNATIC_MSL3=1`) the script finished 5-6 s after the request
  arrived, which a 300 s hang could not have done.
- **What is still true.** The 16K single-question gate did not complete on this Mac in the first
  attempt of the day: its client sat for over six minutes while one probe request, sent to the same
  server from another process, returned in 100.5 s. A `sample` of that server showed one worker
  inside `NemotronDecisionGpu::eval_readout_hidden` -> `NdWorkspace::submit` ->
  `Gpu::submit_recorded` -> `wait_shared_event`. That sample was taken while my probe was in flight,
  so it is consistent with a 16K readout in progress rather than a stuck one. Whether the 16K gate
  client's own request ever ran was not determined before the server was stopped.
- **The Metal 4 wait has no timeout.** `wait_shared_event` (`crates/vk/objc/metal_rt.mm`) blocks
  with `DISPATCH_TIME_FOREVER` and the Metal 4 submit does not check the command buffer status. That
  is a real robustness gap (a lost signal would hang the server until `SIGKILL`), but no run on this
  Mac has been shown to hit it.
- **Established on the way, and kept:** `crates/serve/tests/nemotron_decision_replay.rs` replays a
  `/v1/systemone` body through the server's parser, prompt builder and eval on the real model
  (94 state tokens + one 75-token suffix, 169 packed; 0.29 s direct, 0.32 s on a Tokio blocking
  worker, 0.35 s after a 120 s idle, 0.28 s through `serve_with_opts`). The engine suite
  `crates/model/tests/nemotron_decision.rs` passes (6 tests), and its `real_8b` test passes on the
  Q4_K_M model against the CPU reference (cosine 1.000000, max diff 0.0055).

### Related Guides

- [M6 Mini performance and footprint](m6-mini-performance-and-footprint.md)
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md)
