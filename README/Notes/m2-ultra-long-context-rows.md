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
| 65,790, on `41130dbe` (after PR 450 and PR 451) | `state_sees_no_questions` | 8 | 563.9 s; the first request of that size took 566.2 s | 8 of 8 | 33.8 GB |
| about 100,000 | `state_sees_no_questions` | 8 | no answer after 40.5 minutes, when the run was stopped | not returned | 35 GB while running |

- **Load:** ready 1.3 to 1.6 s after start, `phys_footprint` 5.85 GB at `7ad0bdc2` and 5.56 GB at `41130dbe`.
- **What each lever is worth on this chip, at 30,915 tokens:** an attention kernel at about three quarters of the matmul rate would take the request from 146 s to about 110 s; 16-bit copies of the Q4_K and Q6_K projections, which are 38 to 47 percent of a trunk multiply here, from 146 s to about 125 s; both together about 90 s. Reusing the state between requests is the only change that makes a repeated decision fast.
- **After PR 450 and PR 451 (`41130dbe`)** the same 65,790-token request peaks at 33.8 GB against 35.8 GB before, and takes the same time. The workspace still costs about 28 GB above the weights for this state, about 425 KB per token of a capacity rounded up to 512 tokens; a 100,000-token state needs about 48 GB by that figure and only just fits the 51.8 GiB working set. The workspace sizing did not change the latency because no time went into sizing it.
- **Latency model up to 64K:** the per-token cost is linear in the state length, `1.14 ms + 1.16e-4 ms × tokens`, fitted on the 9,507- and 30,915-token rows. It gives 579 s at 65,790 tokens against 567 to 573 s measured. The 100,000-token row did not follow it: the line predicts 21 minutes and the request had not returned after 40.5 minutes. It was not retried, and whether the limit is the attention kernel or memory pressure on the Mac (0.5 GB free and 9 GB in the compressor while it ran) was not separated.
- **Where the time goes:** the attention kernel drained alone (`nd_attn_probe`, one layer, all 32 heads, one segment over the whole state) runs at 5.9 TFLOPS at 4,096 and 9,507 tokens, 5.2 at 16,384 and 5.1 at 30,915, against 10.61 TFLOPS for the same chip's plain `simdgroup` FP16 matmul. Per layer it takes 252 ms at 9,507 tokens and 3.08 s at 30,915, so the 34 layers take 8.6 s of the 22.9 s request at 9,507 tokens and 105 s of the 146 s at 30,915. The rest is the dense layers: about 14 s and 49 s, about 10.6 TFLOPS. An earlier reading of this note put the attention share at 1.4 TFLOPS; that came from fitting request times and was wrong.
- **Answers:** every answer matched the recorded facts at every length and in both layouts: the city of a named invoice, whether a named invoice appears (three present, one absent), the size class of an amount, and the number of cities. The two layouts do not give the same probabilities (for example 0.99959 against 0.99934 for the same city at 9,507 tokens); the decisions were the same in these cells.
- **Memory at `7ad0bdc2`:** the workspace grew to the next power of two above the packed token count and costed about 229 KB per token of that capacity. At 65,790 packed tokens it was sized for 131,072, so 35.8 GB is also what a 100,000-token state needed; a 32,768-token capacity was 7.5 GB above the weights. [PR 450](https://github.com/lunaroute/lunatic-local/pull/450) has since changed the growth to 64-token tile multiples (512-token steps above an initial 256), so these two footprint figures describe the earlier build; the latencies do not depend on it.

- **16-bit copies of six dense projections (PR 465, branch `9f104268`, `LUNATIC_DEC_F16=1` against `0` on one build).** Query, key, value, output, gate and up read 16-bit copies dequantized into a shared scratch for requests of 1,024 tokens or more; the down projection stays quantized. At 9,507 tokens with the shared layout: one question 17.92 and 17.91 s with copies against 21.49 and 21.49 s without (16.6 percent less); eight questions 19.27 and 19.25 s against 23.01 and 23.01 s (16.3 percent less); the eight answers identical across all four runs; `phys_footprint` 5.57 GB after load in both and 10.24 GB peak with copies against 9.94 GB without.

- **The same copies at 31,528 tokens, eight questions, shared layout:** 136.7 and 137.1 s against 149.0 and 148.5 s (8.0 percent less), identical answers, `phys_footprint` 5.57 GB after load and 12.3 GB peak in both arms. The dense layers are about 49 s of the 149 s at this length and about 14 s of the 22.9 s at 9,507, which is the shape of the two gains.
- **Both together: PR 465's copies (head `a26a8db5`) with PR 467's paired tile on top (scratch build `51c6b026d142a120`, alternating pairs, identical answers in every row):** at 9,507 tokens 16.13 s for one question and 17.34 s for eight, against 17.9 and 19.3 s with copies alone and 21.5 and 23.0 s stock; at 31,528 tokens with eight questions 105.9 s against 137.5 s with copies alone and 149.0 s stock. 25 and 29 percent less than stock, with the footprint unchanged (12.3 GB peak at 31,528 tokens).
- **PR 445's default on this chip (measured on the PR 465 stack, head `bfa44c73`):** a 4,096-token prefill of Qwen3.5-4B takes 3,164 ms of GPU time with `LUNATIC_PF_F16` unset against 3,936 ms forced off (19.6 percent less, two alternating pairs, greedy text identical); the 9B shows no difference (6,705 against 6,707 ms), which is that pull request's scope. Memory: served at a 32,768-token context, `phys_footprint` is 4.27 GB after load against 4.18 GB with copies forced off, and 4.71 against 4.62 GB at peak after a 4,097-token prompt: 91 MB more in every row, one scratch buffer, not a copy of the weights.
- **The default on this chip (head `bfa44c73`, one build `ab4e9170e1c01834`):** with `LUNATIC_DEC_F16` unset one question takes 17.90 s and eight 19.26 and 19.25 s; forced off (`LUNATIC_DEC_F16=0`) 21.48 and 21.47 s, and 23.00 and 22.99 s; identical answers; `phys_footprint` 5.57 GB after load in both and 10.24 GB peak with the default against 9.94 GB.

- **The copies on PR 460's tiled workspace** (the roofline lane's scratch branch `scratch/decf16-on-460` at `42866e80`: PR 465's head on PR 460's head, the dequantizing dispatch per tile of at least 1,024 rows, the one-row tail quantized; one build `0b9870ceac500091`, alternating pairs): at 9,507 tokens one question 22.12 and 22.12 s with copies off against 18.87 and 18.88 s on (14.7 percent less) and eight questions 23.67 and 23.66 s against 20.40 and 20.34 s (13.9 percent less); at 31,528 tokens with eight questions 151.5 and 150.8 s against 140.6 and 139.9 s (7.2 percent less). The answers are identical in every run. The peak footprint rises by the one shared scratch: 6.88 to 7.10 GB at 9,507 tokens and 7.16 to 7.28 GB at 31,528. Under tiling the copies keep most of their gain on this chip, where the M5 Ultra keeps 2 to 3 percent.
- **The dense projections with a wide token tile (scratch build, not a pull request).** With the 128-token tile of PR 459 on the decision model's dense projections, a 9,507-token request with eight questions took 22.10 and 22.12 s against 22.90 and 22.90 s with the stock tile (two alternating pairs, 3.4 percent), with the same eight answers and no probability difference at the printed precision. The trunk probe above gives the size of the other lever on these projections: 16-bit copies of the same weights run the same pipe at 14.0 to 18.6 TFLOPS against 8.3 to 11.3.

### Paired-head attention (the M1 lane's scratch kernel, not a pull request)

The attention kernel with two heads sharing one key-value head in each threadgroup, from the M1 lane's patches on upstream `42d14e94`, measured here:

| Where | Tokens | Stock | Paired | Less | Outputs |
| --- | ---: | ---: | ---: | ---: | --- |
| Kernel alone, one layer, all heads | 4,096 | 46.97 ms | 37.05 ms | 21.1% | no differing word |
| Real model, one isolated question | 9,507 | 21.43 s | 19.66 s | 8.2% | 4,096 hidden floats and 4 label logits exact |
| Server, eight questions, shared layout | 28,197 | 124.0 s | 99.0 s | 20.2% | whole response identical; workspace bytes and allocation counts identical |

- **In the server the response is the same bytes.** The M1 lane's HTTP probe on this chip: at its short lengths both layouts, both routes, one and eight questions, every response digest, workspace byte count and tracked allocation count matched between the stock and paired pipelines of one binary; at 28,197 tokens (its filler sentence repeated 950 times) the eight-question `/v1/systemone` response digest is the same and the request takes 99.0 s instead of 124.0 s.
- **The gain grows with the state,** as the attention share does: 8.2 percent of a forward at 9,507 tokens, 20.2 percent of a request at 28,197. The kernel fits a 32 KB threadgroup only with 24 rows per head and 384 threads together; under the stock 32-row, 256-thread pipe the same shader asks for 39,424 bytes and fails to compile on this chip.

### Status: pull request

[PR 467](https://github.com/lunaroute/lunatic-local/pull/467) makes the paired tile a specialization of the kernel (constant 4: heads a threadgroup covers), opt-in with `LUNATIC_DECISION_PAIRED=1` on a Metal device without the M5 matrix path, with a test that builds both pipes on the real constructors and finds every packed output word equal. Through the server on this chip with one build: 9,507 tokens 21.5 against 19.7 s for one question and 23.0 against 21.1 s for eight; 28,197 tokens with eight questions 124.3 against 98.6 s, the whole response identical; the stock tile's times unchanged. CI is green on both runners at `05c64608`; the M1 lane's Apple7 check found every packed word and every HTTP response of the real model equal there. It waits behind PR 460 and PR 466, which touch the same engine file. After PR 452 merged upstream (`73e7f3bc`) the pull request conflicted in the engine file; upstream main is merged into its branch (`d9162664`), the two attention paths exclusive by construction (the accelerator pipe on a device that has it, within PR 452's measured span; the paired tile only where there is no accelerator and the variable is set). On this chip with that build (`3f56e3f1e6a730d4`): the tests pass, and a 9,507-token state takes 21.52 and 21.50 s for one question and 23.03 and 23.02 s for eight with the tile off against 19.73 and 19.70 s and 21.10 and 21.09 s on (8.3 percent less), the same answers. On the M2 Air the tile shows no gain outside the spread (184 to 7,016 tokens; at 7,016 tokens 61.9 and 65.5 s against 62.6 and 67.6 s stock; the same answers and footprint; the M2 Air lane's row, 2026-01-01), so that chip stays out of any default for it; the gain measured for the tile is on the M2 Ultra and the M1.
- **PR 467 rebased on upstream main 596a56ed (2026-01-01):** upstream reworked the decision workspace's dispatch, so the paired tile is re-applied on that structure in `3f1998a2` (`OpTemplate::Attn` carries a `pair` flag that halves the head groups; query tiles use the 24-row block). The long-context accelerator override needs an accelerator-matrix device and pairing is off there, so the two cannot mix. Checks on the M2 Ultra: `cargo check --workspace --tests --features metal` passes; `decision_paired_attention` and `nemotron_decision` pass both with the default and with `LUNATIC_DECISION_PAIRED=1`. Re-timed on `3f1998a2` (same binary, `LUNATIC_DECISION_PAIRED` unset vs `=1`, alternating, two runs each, `ND_WARM=0`, Q1 and Q8, Q4_K_M, `state_sees_no_questions`; receipts `receipts/plan-001/m2-ultra/pair3f/`): 9,507 tokens: Q1 19.02/19.05 s stock → 17.17/17.21 s paired (−9.7%), Q8 20.51/20.54 → 18.58/18.59 (−9.5%); 29,083 tokens: Q1 123.7/123.6 → 95.6/95.6 s (−22.7%), Q8 126.6/126.6 → 98.0/98.0 (−22.6%). Answers with per-choice probabilities are identical across all four runs of each length; peak footprint 7,096 MB and 8,770 MB in both arms.

A rebase is prepared in a local scratch branch against PR 466's head `b283c3bf`: the paired pipe binds PR 466's full query, key, value and output rows; the push constant keeps the model's head count; the attention step template carries the heads a threadgroup covers and PR 466's shape binding divides the grid's head axis by it, for the flat and the tiled schedules; the rows a threadgroup covers are chosen where PR 466 counts the query tiles. On this chip that build (fingerprint `baf6292918b5f6aa`), through the server with the state cache off, takes 22.1 s for one question and 23.6 s for eight at 9,507 tokens with the tile off and 20.3 and 21.7 s with it on, the same answers. With the tile off this build takes 22.1 s for one question where upstream `41130dbe` took 21.5 s; that is a comparison between two builds, not a timed pair, so it suggests rather than measures a cost of about 3 percent for PR 460's tiled workspace at this length.
- **A CPU-only test build of the model crate (`--no-default-features --tests`) fails to resolve imports in eight older test files** (`llama_parity`, `pplx_decider`, `gdn_block`, `caramel2_cpu_steps`, `inkling_cpu`, the sidecar test common module and others); this predates PR 467 and is not changed by it.

### PR 466: the state's keys and values cached between requests

[PR 466](https://github.com/lunaroute/lunatic-local/pull/466) (head `b283c3bf`, which contains PR 460) keeps the exact 16-bit key and value rows of the state from one request for the next one over the same state, opt-in with `LUNATIC_NEMOTRON_DECISION_STATE_CACHE=1` in the shared layout. Decision-8B Q4_K_M, a 31,528-token state, one build (`661d3f00bd936423`):

| Request | Cache on | Cache off |
| --- | ---: | ---: |
| Eight questions (first request, builds the cache) | 153.2 s | 151.4 s |
| Four other questions over the same state | 2.22 s | 149.0 s |
| The same four again | 2.23 s | 148.8 s |

The four answers the requests share are equal in all three, and the eight facts of the first request are all answered. `phys_footprint` peak 11 GB with the cache against 7.2 GB without: about 3.8 GB more for a 31,500-token state. A rotating set of states gets nothing from the cache and keeps the last state's rows until the next one replaces them.

### PR 460: the projection and feed-forward scratch bounded by tile

[PR 460](https://github.com/lunaroute/lunatic-local/pull/460) (head `6b2205cb`) runs the Metal projections and feed-forward layers in 1,024-row tiles once the workspace exceeds 2,048 rows. The same 65,790-token request with eight questions on this chip: `phys_footprint` peak 8.6 GB against 33.8 GB on upstream `41130dbe`, the same eight answers, and 574.9 s against 563.9 s on the other build (1.9 percent more; the first request 577.5 against 566.2 s; two builds compared, each measured once at this length, not a timed pair). The state's memory is no longer its whole length times a few hundred kilobytes; a 100,000-token state that needed about 48 GB should now need about 13 GB.

### Thirty-two keys a step: 7 to 10 percent less kernel time, outputs not identical (rejected)

The plan lead approved measuring this in scratch. With the softmax and the rescale run once per 32 keys instead of once per 16 (`attn.k32.metal`; the scores and probabilities of 32 keys in shared memory, the keys and the values staged in two halves), against the stock kernel on the same random buffers:

| Shape | Stock | 32 keys a step | Share of stock | Output halves that differ | Largest difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 new tokens after no keys | 0.255 ms | 0.237 ms | 93% | 12,533 of 262,144 | 0.00195 |
| 257 new after 1,000 keys | 3.329 ms | 3.086 ms | 93% | 9,986 of 2,574,336 | 0.00195 |
| 512 new after no keys | 1.324 ms | 1.219 ms | 92% | 39,082 of 1,048,576 | 0.00195 |
| 512 new after 35,550 keys | 157.9 ms | 144.5 ms | 92% | 2,381 of 73,854,976 | 0.00195 |
| 4,096 new after no keys | 58.9 ms | 53.0 ms | 90% | 136,149 of 8,388,608 | 0.00195 |

- **Not enough for a path that is not bit-identical:** 7 to 10 percent of the kernel's time is 3 to 5 percent of a first token, under every gate in the plan, for outputs that differ by one 16-bit unit in about 5 percent of the halves.
- **Why the removal measurements overstated it:** the softmax's work is per key, not per round; larger rounds halve only the rescale.

### The diagonal-tile rescale built in registers: 33 to 36 percent of the kernel (PR 464, head `69147f59`)

The decode-roofline lane rebuilt the rescale of PR 464 as one matrix multiply by a diagonal tile built in registers (no specialization, no switch), and the owner asked for pairs on every Metal chip. On this chip, two builds alternating:

| Where | Shape | Stock `42d14e94` | Head `69147f59` | Less |
| --- | --- | ---: | ---: | ---: |
| Drained kernel, one layer | 4,096 new tokens after no keys | 58.4 and 59.2 ms | 37.3 and 37.5 ms | 36% |
| Drained kernel | 4,096 new after 35,550 keys | 1,021 ms | 654 ms | 36% |
| Drained kernel | 512 new after 16,384 keys | 73.2 ms | 48.8 ms | 33% |
| Drained kernel | 512 new after 35,550 keys | 158.1 ms | 105.3 ms | 33% |
| Engine (`perf_graph`) | 4,096-token prefill | 3,937 ms | 3,748 ms | 4.8% |
| Engine | 16,384-token prefill | 22,636 ms | 19,631 ms | 13.2% |
| Server, first token | 37,657-token prompt | 81.62 and 81.67 s | 65.58 and 65.64 s | 19.6% |

- **No regression on a short prompt and a third of the kernel on a long one.** The fact was found in all four server runs. Builds: stock `8d331396ab0eca87`, branch `b52a35789bcc9962`.
- **Why this form and not the one timed here before:** the diagonal multiply measured earlier in this note (101 percent of stock) built its tile in shared memory and loaded it back; this one builds it in registers, which takes the shared-memory round trip and the per-element access out of every step. The earlier reading that the rescale costs nothing in any exact form was wrong: it costs nothing in this form.
- **Word for word on this chip:** the two shaders compiled from source and run on the same random buffers (`attn_pf_words` with `SHADERS`): zero differing packed output words at six shapes (128 new tokens after no keys, 257 after 1,000 keys, 512 after none, 512 after 16,384 keys, 512 after 35,550 keys, 4,096 after none; 262,144 to 73,854,976 words each). The logits and greedy-text checks were not run here for this head.

### Where the decision attention kernel's time goes

The stock kernel with one phase left out, drained for one layer of all 32 heads at 16,384 tokens (stock 841 ms; `nd_attn_ablate`):

| Phase left out | Share of the stock time |
| --- | ---: |
| The query-times-key multiply | 43% |
| The row statistics of the softmax (maximum, exponentials, sum) | 86% |
| The value multiply | 85% |
| The rescale of the accumulators (a simdgroup multiply by a diagonal tile) | 97% |
| The 16-bit conversion of the probabilities | 99% |
| The reads of keys and values | 100% |
| The second and fourth barrier of each step | 100% |
| The transposed load of the key tile in the query-times-key multiply | 99% |

- **This kernel is matrix work:** the two multiplies are 72 percent of its time, with the query-times-key multiply three and a half times the cost of the value multiply for the same number of products. The likely reason is the length of the dependent chain: sixteen multiplies accumulate into one score tile, four into each output tile. Shortening that chain would change the order of the sums.
- **Nothing else is worth a change here:** the rescale is already a matrix multiply, the statistics run on every simdgroup, and the reads and barriers cost nothing measurable. The paired tile (PR 467) is what raises the share of useful work; after it this kernel is within about 30 percent of the chip's matrix rate, which is as close as an exact kernel of this shape gets.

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

## Coding: Qwen3.5-4B and 9B dense at long prompts

Same method as the Qwen4 rows, `lunatic-local serve <gguf> --ctx 262144` with the stock 64-token trunk tile, one streamed greedy reply with thinking off.

| Model | Prompt tokens | Cold time to first token | Prefill rate | Repeat time to first token | Cached tokens on the repeat | Footprint |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-4B Q4_K_M | 37,646 | 81.4 s | 463 tok/s | 0.008 s | 37,646 | 11.3 GB after load, 18.4 GB peak |
| | 75,424 | 261.6 s | 288 tok/s | 0.012 s | 75,424 | |
| | 115,604 | 565.9 s | 204 tok/s | 0.017 s | 115,604 | |
| Qwen3.5-9B Q4_K_M | 37,646 | 104.9 s | 359 tok/s | 0.008 s | 37,646 | 14.3 GB after load, 19.5 GB peak |
| | 75,424 | 305.9 s | 247 tok/s | 0.013 s | 75,424 | |

The fact at seven eighths of the depth was found at every length. Ready 2.9 s for the 4B and 3.9 s for the 9B; `lunatic-local info` estimates 11.07 GiB for the 4B and 13.81 GiB for the 9B at a 262,144-token context, so both fit with room to spare.

- **The dense models slow down four times faster than Qwen4-35B-A3B as the prompt grows.** At 37,657 tokens the 4B takes 81.4 s to the MoE model's 33.7 s; at 75,424 tokens 261.6 s against 65.7 s. The per-token cost of the 4B rises from 2.2 ms at 37,646 tokens to 4.9 ms at 115,604, where Qwen4-35B-A3B stays near 0.9 ms.
- **Memory is not the limit at these lengths.** The peak `phys_footprint` over each run was 18.4 GB for the 4B and 19.5 GB for the 9B, with the context sized to 262,144 tokens, on a 64 GiB machine.

---

## Perplexity Decider Flash v1.3 on the M2 Ultra

`pplx-decider-flash-v1.3` from its Hugging Face directory (first import 37.6 s, then 1.0 s to ready), through serve at a 32,768-token context, the default layout that packs one copy of the state per question, the same synthetic state and eight questions as the Nemotron rows.

| Tokens | Questions | Latency | Correct | Peak footprint |
| ---: | ---: | ---: | --- | ---: |
| 375 | 1 | 0.338 s | 1 of 1 | 357 MB |
| 375 | 8 | 2.559 s | 8 of 8 | 357 MB |
| 9,081 | 1 | 8.847 s | 1 of 1 | 2.7 GB |
| 9,081 | 8 | 70.155 s | 8 of 8 | 2.7 GB |
| 29,649 | 1 | 48.31 s | 1 of 1 | 4.6 GB |
| 29,649 | 8 | 382.5 s | 8 of 8 | 4.6 GB |

- **Memory is small:** 128 MB after load (the weights are read from the file) and 4.6 GB at 29,649 tokens, where Nemotron-3.5-Decision-8B needs 13.3 GB at 30,915.
- **Time is not:** one question costs 48.3 s at 29,649 tokens against 20.1 s for the Nemotron model at 30,915, and eight questions in the default layout cost 382.5 s against 149 s for the Nemotron model in its shared-state layout. Fitting the two longest one-question rows gives about 0.69 ms per token for the part that grows with the state and about 32 ns per token squared for the part that grows with its square, so the attention layers are about 28 s of the 48.3 s.

---

## Issue: The dense prefill attention kernel is the cost of a long prompt — Active

**First spotted:** 2026-12-31
**Status:** Active. Measured drained on this chip; the kernel is the decode-roofline lane's (PR 458 is its first change).

### Summary

A 75,424-token prompt takes 261.6 s to its first token on Qwen3.5-4B here. About 60 percent of that is the full-attention prefill of its eight attention layers, whose kernel runs at about 2.3 TFLOPS where the trunk matrices run at 8 to 11.

### Symptom

```text
attn prefill chunk: 512 new tokens after 74912, 16 heads (4 kv), hd 256: 255320 us per layer for all heads, 2.47 TFLOPS
attn prefill chunk: 4096 new tokens after 35550, 16 heads (4 kv), hd 256: 1020296 us per layer for all heads, 2.47 TFLOPS
```

### Method

`attn_pf_probe` (in the receipts) builds the kernel's pipe directly and times eight back-to-back dispatches of one layer's 16 heads, best of three, with the prompt laid out as one prefill chunk of new queries against the keys before it. Upstream `10569db3`, which includes PR 458.

| New queries | Keys before | Time per layer | Rate |
| ---: | ---: | ---: | ---: |
| 4,096 | 0 | 58 ms | 2.35 TFLOPS |
| 16,384 | 0 | 878 ms | 2.50 TFLOPS |
| 37,646 | 0 | 1,728 ms | 6.72 TFLOPS |
| 4,096 | 35,550 | 1,020 ms | 2.47 TFLOPS |
| 512 | 74,912 | 255 ms | 2.47 TFLOPS |
| 512 | 115,092 | 509 ms | 1.90 TFLOPS |

Two cells of the same run are not consistent with the rest and are left out of the reading: 4,096 queries after 71,328 keys took 1,223 ms and 4,096 queries after 115,092 keys 343 ms, less time for more keys. A separate check of the same kernel shows the cause is not a shorter key range: with every key, query and value zero except one value, the output shows each query attending the expected number of keys at 1,000, 60,000, 65,000, 65,600, 71,328 and 115,092 keys before the chunk, within the precision of the 16-bit output.

The share of the pass: the attention layers' work for a prompt of N tokens is about `2 × N² × 256 × 16 × 8` FLOP, which at 2.3 TFLOPS is about 160 s of the 261.6 s measured for 75,424 tokens; the rest matches the trunk rate of about 750 tok/s.

### What a faster kernel is worth on this chip (PR 464, head `8a7f231d`)

The guard that skips the output rescale when a row's running maximum did not rise, with identical outputs:

| Where | Length | Stock | With the guard | Less |
| --- | ---: | ---: | ---: | ---: |
| Drained kernel, 4,096 new tokens after no keys | 4,096 | 58.5 ms a layer | 50.8 ms | 13% |
| Drained kernel, 4,096 new after 35,550 keys | 39,646 | 1,020 ms a layer | 892 ms | 12.6% |
| Engine (`perf_graph` prefill) | 16,384 | 22.65 s | 21.48 s | 5.1% |
| Server, first token | 37,646 | 81.67 s | 75.74 s | 7.3% |

- **In the engine the attention runs near its drained rate on this chip.** Doubling every attention dispatch and removing it agree: at 4,096 tokens one pass is 570 ms of a 3,935 ms prefill (8 layers, 71 ms a layer against 58 ms drained); at 16,384 tokens 9,150 to 9,190 ms of 22,650 (1,146 ms a layer against 880 drained). The factor is 1.2 to 1.3, where the decode-roofline lane measures 9 on the M5 Ultra because there the drained rate is a burst rate.
- **The first server pair for this guard was void.** The row script took its binary from a fixed path, so both arms ran the stock build and agreed to 0.01 s. The scripts now record the SHA-256 of the binary with every row; the pair above ran binaries `74e3778a7dd70f01` (stock) and `7312ca1e981b1c17` (guard).

### Root cause: two serial phases, not the barriers or the reads

Each line below is the stock kernel with one phase left out, drained for one layer of all 16 heads (`attn_pf_ablate`, eight back-to-back dispatches, best of three). The time a removed phase takes is what its line saves.

| Phase left out | 4,096 new tokens after no keys (stock 58.6 ms) | 4,096 new after 35,550 keys (stock 1,018 ms) |
| --- | ---: | ---: |
| Nothing (stock) | 100% | 100% |
| The key and value reads from device memory | 93% | 93% |
| The second and fourth barrier of each step | 97% | 98% |
| The query-times-key multiply | 84% | 86% |
| The value multiply | 74% | 75% |
| The softmax block (one simdgroup of eight for all 32 rows) | 66% | 67% |
| The rescale of every row's accumulator | 60% | 60% |

- **The matrix work is not the limit.** The query-times-key and the value multiplies together are the kernel's useful arithmetic and removing either saves 14 to 26 percent; the two phases overlap, so the savings do not add.
- **Two phases of scalar work run serially and cost more than the arithmetic.** The softmax runs on one simdgroup while seven wait; the rescale touches every element of every row's accumulator from each thread's scalar path. Removing them saves 33 and 40 percent of the kernel's time.
- **Barriers and reads are small.** Two of the four barriers of a step cost 2 to 3 percent, and all reads of keys and values 7 percent. An earlier plan here (more rows a threadgroup to do more work between barriers, with the query rows in registers) attacked the wrong cost.

### Two exact changes that gain nothing (scratch, no pull request)

The plan lead released a scratch build with word-for-word tests. Three variants of the kernel, each compared with the stock kernel on the same random buffers (`attn_pf_words`, with a CPU reference agreeing with both to 16-bit rounding), all with every packed output word equal at 257 new tokens after 1,000 keys, 512 after no keys, 4,096 after no keys and 512 after 35,550 keys:

| Variant | 4,096 new tokens | 512 new after 35,550 keys |
| --- | ---: | ---: |
| Stock | 58.5 ms a layer | 158.0 ms |
| The softmax over all eight simdgroups (A) | 101% | 101% |
| The rescale as a matrix multiply by a diagonal tile (B) | 101% | 101% |
| A, with the row factors passed by a warp shuffle instead of shared memory (C) | 101% | 101% |
| A and B together | 114% | 105% |

- **The removal variants overstated what the phases cost.** Leaving a phase out also leaves out the writes it makes to shared memory and the dependency they create for the next phase; doing the same arithmetic in another way keeps that dependency. Further variants, timing only: with the exponentials replaced by their arguments 99 percent; with all four barriers of a step removed 87 percent; with the row factors read as constants 61 percent, the same as leaving the rescale out; with the softmax block and the rescale both left out 29 percent, when the two multiplies alone run at 8.2 TFLOPS against the chip's 10.6.
- **What that says.** The multiplies are not the limit and neither are the exponentials, the barriers or the reads of keys and values. The cost is in the per-step dependencies through shared memory between the softmax on one simdgroup and the multiplies and rescale on all eight, which the removal variants dissolve and a change of arithmetic form does not.
- **A design that would dissolve them was then built in scratch** (the plan lead released it) and is no faster either; see the next section. The earlier plan here (more rows a threadgroup, fewer barriers) attacked a 2 to 3 percent cost and is withdrawn.

### Two more exact kernels for the dense prefill attention, also no faster (scratch, no pull request)

Two forms were built and compared with the stock kernel word for word (`attn_pf_words`), both with every packed output word equal at 128 new tokens after no keys, 257 after 1,000 keys, 512 after none, 512 after 35,550 keys and 4,096 after none:

| Kernel | 4,096 new tokens (stock 58.5 ms a layer) | 512 new after 35,550 keys (stock 158 ms) |
| --- | ---: | ---: |
| Register-resident: a threadgroup of 64 rows, each simdgroup owning eight rows end to end with its query rows in registers | 139% | 134% |
| The stock threadgroup, every warp scoring its eight rows with all sixteen keys (the other half-warp's scores recomputed), the softmax on each warp's own rows, the rescale as a diagonal multiply | 134% | 120% |

- **The register-resident kernel is bound by its registers.** Leaving its two multiplies out saves two thirds of its time (81.5 to 27.2 ms), where the stock kernel's multiplies alone take 16.8 ms: 32 matrix tiles of accumulators and 32 of query rows a thread do not stay in registers.
- **The second kernel removes every cross-simdgroup dependency for the scores and probabilities and is still slower**, by about the cost of the redundant query-key multiply. The dependency through shared memory that the removal variants pointed at is not what the stock kernel pays for: it pays for the softmax and the rescale whatever form they take.
- **Five exact forms of these two phases have now been timed against the stock kernel and none is faster.** The exact lever on this kernel found so far is PR 464's guard (7 percent of a first token in the server at 37,646 tokens). A larger one would have to change the order of the softmax's sums (for example 32 keys a step instead of 16), which the plan's identical-output gate does not allow as a default.

### Executable memory

- **A faster prefill with the same greedy text can still be wrong.** The first version of this change made every trunk pipe wide and cut every trunk grid in half, including the fused gate and up projection, which kept its 64-token pipe: half of its tokens were never computed. `perf_graph --pp` printed the same greedy text, because its greedy check prefills a separate five-token prompt. The pass looked 14 to 31 percent faster; the correct change gains 4 to 9 percent. Compare the logits after the long prefill itself; the committed test now does.
- **A wider tile costs more on a short chunk.** Drained, a 16-token chunk took 1.4 to 2.3 times longer and a 64-token chunk 1.3 to 1.7 times with the 128-token tile, which is why the dispatch picks by chunk length.
- **The spec tiers share the trunk builder.** Its NVFP4 adjustment widens a 4-token tier to 8; a change there broke the 16-bit-prefill test with a zero-length shader array until the tier kept that adjustment.

---

## Issue: The dense trunk multiplies convert each weight tile for every 64 tokens — Opt-in fix in [PR 459](https://github.com/lunaroute/lunatic-local/pull/459), identical logits; not the default

**First spotted:** 2026-12-31
**Status:** PR 459 (open) adds the 128-token tile as an opt-in, `LUNATIC_PF_TRUNK_BN=128`, with a test that compares the logits of the two tiles. The default stays at 64: the whole-prefill gain is 4 to 9 percent on this chip, under the plan's 10 percent gate for a prefill default.

### Summary

The quantized trunk matrices of the dense Qwen3.5 prefill run at 8.3 to 11.3 TFLOPS on this chip where the same pipe with 16-bit copies of the same weights runs at 14.0 to 18.6: converting each 64-row weight tile back to 16-bit for every 64-token tile costs 38 to 47 percent of the multiply. A 128-token tile halves that per token. With it the whole prefill is 4 to 9 percent faster from 512 tokens up and the logits are identical.

### Symptom

```text
pf_gemm_probe Qwen3.5-4B-Q4_K_M.gguf 512 64
blk.0.ffn_gate.weight  Q4K rows 9216 x k 2560, 512 tokens, tile 64x64, quantized weights: 2341 us, 10.3 TFLOPS
blk.0.ffn_gate.weight  Q4K rows 9216 x k 2560, 512 tokens, tile 64x64, 16-bit weights:  1479 us, 16.3 TFLOPS
```

### Method

The trunk pipe alone (`pf_gemm_probe`, one dispatch drained, best of four), then the whole pass (`perf_graph --pp N`, one build, `LUNATIC_PF_TRUNK_BN=64` against the default, two alternating pairs per cell), then the logits after a prefill of real text with either tile (`pf_logits_dump`).

| | 64-token tile | Wide tile for chunks of 128 tokens or more | |
| --- | ---: | ---: | --- |
| 4B matrices drained, 512 tokens | 8.3 to 10.3 TFLOPS | 9.2 to 11.2 | 8 to 21 percent faster each |
| 4B matrices drained, 4,096 tokens | 9.4 to 11.1 | 11.1 to 12.0 | 8 to 23 percent faster each |
| 9B matrices drained, 512 tokens | 7.7 to 10.5 | 9.5 to 11.1 | 6 to 24 percent faster each |
| 4B prefill, 512 / 4,096 / 16,384 tokens | 1,184 / 1,039 / 721 tok/s | 1,266 / 1,100 / 749 tok/s | 6.9 / 5.9 / 3.9 percent faster |
| 9B prefill, 512 / 4,096 / 16,384 tokens | 658 / 610 / 485 tok/s | 717 / 661 / 516 tok/s | 9.0 / 8.3 / 6.5 percent faster |
| 4B and 9B prefill, 16 and 64 tokens | 165 and 565; 122 and 430 tok/s | the same | unchanged |
| Logits after 130, 512 and 2,000 tokens, both models | | | 0 of 248,320 differ |
| Logits through the segmented path, 411 tokens in four segments | | | 0 of 993,280 differ |

Through `lunatic-local serve`, the first token of a cold 37,657-token prompt on the 4B came after 79.1 s with the 64-token tile and 77.2 s with the wide one.

### Fix

**Files:** `crates/model/src/gpu_prefill.rs` (PR 459).

Each trunk multiply, including the fused gate and up projection, gets a second pipe with the 128-token tile beside the stock one. A dispatch uses it when the chunk has at least 128 tokens and divides its `n` grid by the tile it used. `LUNATIC_PF_TRUNK_BN=128` selects it; without that variable the stock tile is used everywhere.

### Verification

```bash
LUNATIC_PF_TRUNK_BN=128 cargo test --release --locked --features metal -p model --test all_models_23_quants
cargo test --release --locked --features metal -p model --test all_engines_batch_parity qwen35_dense_wide_token_tile_matches_the_64_token_tile
LUNATIC_PF_TRUNK_BN=128 perf_graph --model Qwen3.5-4B-Q4_K_M.gguf --pp 512   # against the same command without the variable
```

The second command is the committed check for the fault below: it builds the same model with each tile and requires equal logits for a 2,000-token prefill and for a segmented call. With the fault reintroduced it fails with 128 of 128 logits differing.

### On other chips

M1: 6.7 percent at 512 tokens; M2 Air: 7.5 to 11.0 percent at 512 tokens (those lanes' rows). M4 Max with Qwen3.5-4B Q5_K_M: 2.2 percent slower at 512 tokens and 2.0 percent slower at 4,096 (alternating pairs, identical text; the M4 lane's row, 2027-01-01), so the M4 stays on the 64-token tile until a Q4_K_M row shows otherwise. The tile is opt-in (`LUNATIC_PF_TRUNK_BN=128`).

### Executable memory

- **A faster prefill with the same greedy text can still be wrong.** The first version of this change made every trunk pipe wide and cut every trunk grid in half, including the fused gate and up projection, which kept its 64-token pipe: half of its tokens were never computed. `perf_graph --pp` printed the same greedy text, because its greedy check prefills a separate five-token prompt. The pass looked 14 to 31 percent faster; the correct change gains 4 to 9 percent. Compare the logits after the long prefill itself; the committed test now does.
- **A wider tile costs more on a short chunk.** Drained, a 16-token chunk took 1.4 to 2.3 times longer and a 64-token chunk 1.3 to 1.7 times with the 128-token tile, which is why the dispatch picks by chunk length.
- **The spec tiers share the trunk builder.** Its NVFP4 adjustment widens a 4-token tier to 8; a change there broke the 16-bit-prefill test with a zero-length shader array until the tier kept that adjustment.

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

- The wide trunk tile on the M1, M2 Air, M2 Pro and M2 Max, with `LUNATIC_PF_TRUNK_BN=64` as the control.
- The 100,000-token decision row: a complete request, with the Mac's memory state recorded beside it.
- A 100,000-token decision state in the default layout was not attempted: it packs eight copies of it, 1,024 KB of workspace capacity per state token by the per-token figure, about 190 GB for 100,000 tokens.

[Back to the notes index](README.md)

## Decision roofline: where a cold state goes on an M2 Ultra (2027-01-01)

The priority-2 receipt asked for in the room (#1513): a cold `Nemotron-3.5-Decision-8B` state at 8K and 32K tokens, split into dispatch classes, and the same 32K pass with the paired tile. Scratch build from upstream `fb5fef4f` plus fork-only measurement hooks (`ND_ABLATE` drops one class of recorded dispatch; `ND_WORK` appends each forward's dense-projection and attention FLOPs), pushed as `scratch/m2-ultra-ablate-fb5fef4f` at `c6129914` (not for merge). Binary `lunatic-local` SHA-256 `403653f721c7601a`, recorded in every row. `Q4_K_M`, default layout, one question per request, `ND_WARM=0`, one untimed first request followed by one timed request per arm; the tables use the timed request (the first is in the JSON). Full-path answers are correct (`1/1`) and stock and paired answer objects including probabilities are equal at both lengths. Ablated answers are meaningless and were kept only in the JSON.

Requests: one 8,283-token state (`--ctx 10240`, target 5,818) and one 32,754-token state (`--ctx 32768`, target 23,700); the state generator quantizes to paragraph groups, so these are the actual counts, not round numbers. FLOPs per request from `ND_WORK` (each file holds two identical one-request entries; take one): 8K `mm` 122.845661233152e12, `attn` 38.218547625984e12; 32K `mm` 485.776504651776e12, `attn` 597.623333584896e12.

| State | Arm | Full request s | Class | Class ms | Share | Class TFLOPS |
|---|---|---:|---|---:|---:|---:|
| 8K | stock | 15.291 | attention | 6,455 | 42.2% | 5.92 |
| 8K | stock | | dense multiplies | 8,660 | 56.6% | 14.19 |
| 8K | stock | | quantization | 2 | 0.0% | — |
| 8K | stock | | other ops | 82 | 0.5% | — |
| 8K | `LUNATIC_DECISION_PAIRED=1` | 13.964 | attention | 5,132 | 36.8% | 7.45 |
| 8K | paired | | dense multiplies | 8,664 | 62.0% | 14.18 |
| 8K | paired | | quantization | 6 | 0.0% | — |
| 8K | paired | | other ops | 74 | 0.5% | — |
| 32K | stock | 153.465 | attention | 118,586 | 77.3% | 5.04 |
| 32K | stock | | dense multiplies | 34,634 | 22.6% | 14.03 |
| 32K | stock | | quantization | 382 | 0.2% | — |
| 32K | stock | | other ops | 152 | 0.1% | — |
| 32K | `LUNATIC_DECISION_PAIRED=1` | 119.807 | attention | 84,777 | 70.8% | 7.05 |
| 32K | paired | | dense multiplies | 34,421 | 28.7% | 14.11 |
| 32K | paired | | quantization | 701 | 0.6% | — |
| 32K | paired | | other ops | 808 | 0.7% | — |

Raw class sums miss or exceed full by less than 1 s at 32K (−289 ms stock, −900 ms paired) and are 88–92 ms short at 8K. That is the spread between separately started servers, not positive host work, so there is no separately measurable host gap in these runs (the 32K negative gap is noise/overlap, not a remainder).

**The measured f16 matrix peak** (scratch test `f16_peak.rs`, same pipe and shape as the kernels BF16 prefill bench: 12,288 x 512 x 2,048, `gpu.run_items` batches, six dispatches per iteration): best `22.35 TFLOPS` for `BM=128 BN=256` (1.153 ms). Other tilings give 10.88 / 10.05 / 11.41 TFLOPS for `128x128`, `64x128`, `64x64`, so a tiling that mismatches the engine is not a peak to divide by. This is a plain `simdgroup_matrix` engine-pipe measurement on an M2 Ultra, which has no matrix accelerators; it is the reference the lane rule asks for, not an MLX peak (the M5 lane's 95.4 TFLOPS does not transfer).

Gate arithmetic (bucket needs a 25 percent share and 1.5x headroom against that peak):

| State | Bucket | Stock gate | Paired gate |
|---|---|---|---|
| 8K | attention | 42.2%, 22.35 / 5.92 = **3.78x**, qualifies | 36.8%, **3.00x**, qualifies |
| 8K | dense multiplies | 56.6%, **1.57x**, qualifies | 62.0%, **1.58x**, qualifies |
| 8K | quantization + other | under 1%, closed | under 1%, closed |
| 32K | attention | 77.3%, 22.35 / 5.04 = **4.44x**, qualifies | 70.8%, **3.17x**, qualifies |
| 32K | dense multiplies | 22.6%, **1.59x**, **fails the share test** | 28.7%, **1.58x**, qualifies |
| 32K | quantization + other | 0.3%, closed | 1.3%, closed |

The paired tile takes the 8K request from 15.291 to 13.964 s (−8.7 percent) and the 32K request from 153.465 to 119.807 s (−21.9 percent). At 32K it removes about 34 s of attention while the multiply time stays at 34.6 to 34.4 s; its 28.7 percent share is the same multiply cost over the smaller total, not new multiply work. The multiply headroom is only 1.58x, and most of the remaining multiply rate depends on PR 465's 16-bit copies, which this build already uses. No new kernel is ordered by this receipt; the decision is the room's.

Raw rows and scripts: `receipts/plan-001/m2-ultra/roofline/` (`run8k.sh`, `run32k.sh`, per-arm JSON with both request latencies and answers, `*-work.jsonl`, `f16-peak.log`). Re-run requires the scratch build above and `lockf -t 7200 /tmp/qween-gpu.lock bash run8k.sh` / `run32k.sh`; the peak test is `cargo test --release --locked -p kernels --test f16_peak -- --nocapture` in that worktree.
