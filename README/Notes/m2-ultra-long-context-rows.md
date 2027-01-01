# M2 Ultra long-context rows: decision and coding models

First measured 2026-12-31 on stock LunaRoute `7ad0bdc2` for [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) and the owner's order of 2026-12-31 (decision models first, coding models second, long context first within both). Every number below is from one M2 Ultra (60 GPU cores, 64 GiB, macOS 27.3.1) with the weights laid out in memory and no other timed job on the GPU. They do not describe another chip. The decode-side rows for this chip are in [M2 Ultra decode](m2-ultra-decode.md); the programs and raw output are in [the receipts](receipts/plan-001/m2-ultra/README.md).

**Read each latency with its question count and layout.** A decision request runs one forward pass over everything it packs, so the same state costs eight times more under the default layout with eight questions than with the state shared once.

**Quick filter:** `grep -n "— Active" README/Notes/m2-ultra-long-context-rows.md`

---

## Decision: Nemotron-3.5-Decision-8B Q4_K_M

`ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF`, 5.77 GB, `lunatic-local serve <gguf> --ctx N`, one request per cell with a synthetic state that carries eight recorded billing facts, one per eighth of its depth, after one warm request of the same size unless marked first. `phys_footprint` is read with `/usr/bin/footprint -p`.

| Input tokens | Layout | Questions | Latency | Answers matching the facts | Footprint peak |
| ---: | --- | ---: | ---: | --- | ---: |
| 144 | default | 1 | 0.43 s (first request after load) | 1 of 1 | 6.3 GB |
| 9,507 | default | 1 | 21.4 s | 1 of 1 | not sampled |
| 9,507 | default | 8 | 182.9 s (packs 76,172 tokens) | 8 of 8 | not sampled |
| 9,507 | `state_sees_no_questions` | 1 | 21.5 s | 1 of 1 | not sampled |
| 9,507 | `state_sees_no_questions` | 8 | 22.9 s (packs 10,120 tokens) | 8 of 8 | not sampled |
| 30,915 | default | 1 | 146.6 s | 1 of 1 | 13.3 GB |
| 30,915 | `state_sees_no_questions` | 1 | 146.0 s | 1 of 1 | 13.3 GB |
| 30,915 | `state_sees_no_questions` | 8 | 149.3 s (packs 31,528 tokens) | 8 of 8 | 13.3 GB |
| 65,790 | `state_sees_no_questions` | 8 | 567.0 s; the first request of that size took 572.9 s | 8 of 8 | 35.8 GB |
| about 100,000 | `state_sees_no_questions` | 8 | no answer after 40.5 minutes, when the run was stopped | not returned | 35 GB while running |

- **Load:** ready 1.3 to 1.5 s after start, `phys_footprint` 5.85 GB.
- **Latency model up to 64K:** the per-token cost is linear in the state length, `1.14 ms + 1.16e-4 ms × tokens`, fitted on the 9,507- and 30,915-token rows. It gives 579 s at 65,790 tokens against 567 to 573 s measured. The 100,000-token row did not follow it: the line predicts 21 minutes and the request had not returned after 40.5 minutes. It was not retried, and whether the limit is the attention kernel or memory pressure on the Mac (0.5 GB free and 9 GB in the compressor while it ran) was not separated.
- **Effective rate:** the forward pass does about 9.5 TFLOPS at 9,507 tokens, 7.0 at 30,915 and 6.1 at 65,790 (16 GFLOP per token for the dense layers and `4 × 34 × tokens × 4096` for bidirectional attention). The attention share grows with the state and runs at a lower rate than the rest.
- **Answers:** every answer matched the recorded facts at every length and in both layouts: the city of a named invoice, whether a named invoice appears (three present, one absent), the size class of an amount, and the number of cities. The two layouts do not give the same probabilities (for example 0.99959 against 0.99934 for the same city at 9,507 tokens); the decisions were the same in these cells.
- **Memory:** the workspace grows to the next power of two above the packed token count and costs about 229 KB per token of that capacity. At 65,790 packed tokens it is sized for 131,072, so 35.8 GB is also what a 100,000-token state needs; a 32,768-token capacity is 7.5 GB above the weights.

### Executable memory

- **The default layout multiplies the state by the question count.** At 30,915 tokens eight questions would pack 247,320 tokens: about 57 GB of workspace on this machine, not attempted. `LUNATIC_NEMOTRON_DECISION_LAYOUT=state_sees_no_questions` packed 31,528 tokens for the same request in 149 s.
- **A 9,507-token state was served with `--ctx 8192`** and the fact near its end was found, so that path does not cut the input at `--ctx`.
- **Take `phys_footprint` before and during a request.** The load footprint (5.85 GB) says nothing about a long request (35.8 GB).

---

## Coding: Qwen4-35B-A3B UD-IQ4_XS

`unsloth/Qwen4-35B-A3B-GGUF` revision `e1bd2361`, the two trunk shards (20.5 and 11.5 GB) with the IQ4_NL Engram table (11.5 GB), `lunatic-local serve <first shard> --ctx 131072 --sidecar memory`. One streamed chat reply per cell, greedy, thinking off, a synthetic transcript with a recorded fact per eighth of its depth and a question about the last one; `repeat` sends the same prompt again at once with the same cache key.

| Prompt tokens | Cold time to first token | Prefill rate | Repeat time to first token | Cached tokens on the repeat | Fact found |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4,569 | 4.28 s (first request after load) | about 1,070 tok/s | 0.27 s, then 0.20 s | 4,569 | yes |
| 37,657 | 33.7 s | 1,118 tok/s | 0.004 s | 37,657 | yes |
| 75,434 | 65.7 s | 1,149 tok/s | 0.52 s | 75,434 | yes |

- **Load and memory:** ready 16.3 s from a cold start and 6.4 s with the files still cached; `phys_footprint` 22.5 GB after load, 25.6 GB at the peak with a 131,072-token context. `lunatic-local info` estimates 19.72 GiB of trunk weights, 0.40 GiB of KV at 32K, 0.78 at 64K and 1.56 at 128K, and maps the Engram table zero-copy.
- **Capacity:** the 131,072-token context fits on this machine with about 38 GB to spare.
- **The first reply after load is slower:** the 4,569-token cell's 4.28 s includes pipeline warm-up; the same size prefills at the rate of the longer cells afterwards.

### Executable memory

- **Check that a miss is the model and not the test.** With thinking on and a 24-token cap the 37,657-token cell returned no answer; the same prompt with thinking off and a 72-token cap returned the fact.
- **Long prompts share a prefix.** The 75,434-token cell reported 4,096 cached tokens on its cold request because the earlier cells began with the same text.

---

## Issue: A decision on a long state is recomputed for every request — Active

**First spotted:** 2026-12-31
**Status:** Active. Measured; no change yet.

### Summary

Every `/v1/systemone` request on Nemotron-3.5-Decision runs the whole state again: two 30,915-token requests a few seconds apart each took 146 s, where Qwen4-35B-A3B answers the same 37,657-token prompt again in 0.004 s. On a 65,790-token state one batch of eight questions costs 9.5 minutes.

### Root Cause

TBD in part. With `state_sees_no_questions` the state rows do not attend to the questions, so the state's keys and values at every layer are the same for any later question set; the engine has no place to keep them between requests.

### Related work

- [Decision-model memory](decision-model-memory.md) (branch `plan/001-agree-01a2`) lists the engine's host and workspace costs and who owns them.

---

## Open rows for this chip

- Qwen3.5-4B and Qwen3.5-9B at 32K and 64K prompts (time to first token and memory).
- The 100,000-token decision row: a complete request, with the Mac's memory state recorded beside it.
- A 100,000-token decision state in the default layout was not attempted: it packs eight copies of it, 1,024 KB of workspace capacity per state token by the per-token figure, about 190 GB for 100,000 tokens.

[Back to the notes index](README.md)
