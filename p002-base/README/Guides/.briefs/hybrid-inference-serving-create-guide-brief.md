# Hybrid GPU inference under concurrent load — Research Brief

**Kind:** create-guide
**Date:** 2026-12-29
**Status:** Blocked
**Destination:** `README/Guides/inference/hybrid-inference-serving-guide.md`
**Brief file:** `README/Guides/.briefs/hybrid-inference-serving-create-guide-brief.md`

## Topic

Hybrid GPU inference: prefix reuse, packed prefill and exact speculative decoding on Apple Silicon and GB10

## Context

The reader maintains a Rust inference engine with native Metal 3/4 and CUDA kernels, including pre-NAX and NAX Apple GPUs and an NVIDIA DGX Spark GB10 (`sm_121a`, unified memory). Workloads are single interactive chats, returning conversations, edits with supplied text and bursts of concurrent prompts. Qwen3.5/3.6 and Qwen4 mix attention, gated delta recurrence, short convolutions and sometimes routed experts. A contrasting dense architecture mixes sliding-window and global attention. Distinguish recurrent state from append-only KV, tree depth from physical rows, and device sharing from shared model state.

Three observations from local recipes motivate the questions, not claims about other engines. GB10 Qwen3.6-35B-A3B `UD-IQ4_XS` with no drafter and serial prompt ingestion took about 105 ms to first token at concurrency one and 1.49–1.51 s at sixteen on distinct roughly 170-token prompts. A base M4 Qwen4 run measured 24.86 ms for one ordinary target step, 75.99 ms for eight verification rows and 1.41 ms for commit, excluding drafting. GB10 Qwen3.5-9B GGUF NVFP4 ran at 40.85 tokens/s with an estimated 4,264 MB/step against a 233.5 GB/s streaming reference. Effective bytes divided by time are not a DRAM counter.

## Primary research goal

Write a text-only implementation and debugging field guide to the mechanisms and measured limits of reusing work across requests and candidate tokens. For each mechanism give state ownership, a correctness failure a first-token check would miss, a discriminating experiment and the limits of published evidence. Use worked examples with explicit units. Separate documentation, measured results, derived bounds and practitioner heuristics. Do not generate charts, recommend a project roadmap or add repository cross-links.

## Questions

- How do serving engines identify, retain, invalidate and restore a valid hybrid prefix across idle turns, slot reuse, divergent histories, sliding windows and paged versus linear KV without reusing another request's recurrent or draft state?
- How do implementations fork a common prefix and pack unequal suffixes through shared projections and routed experts while isolating convolution, recurrence, attention positions and output rows, and what measurements separate those gains from early delivery or decode stalls?
- On Apple Silicon, when do two to eight verification rows share weight or KV reads effectively, and how do register pressure, quantization, attention length, expert union and commit change the break-even cost per emitted token?
- Which GPU top-k, filtering and speculative rejection schemes preserve tie rules, target probabilities and seeded draws, and how do their measured costs differ between dense and screened heads on unified memory?
- How do profilers distinguish useful bytes from device traffic and unpack or scale instruction stalls from activation quantization, reductions, cache effects and occupancy on low-bit Metal and Blackwell kernels?
- At a fixed verification budget, what evidence distinguishes successful chain, tree, block and supplied-text proposals from improvements in acceptance that disappear after replay, draft overhead or a change of workload?

## Source priorities

Prioritize versioned Apple Metal and NVIDIA profiler documentation, author manuscripts and artifacts, implementation source and reproducible issues from MLX, llama.cpp, vLLM and SGLang. Investigate TreeWY, Twig, ReplaySSM, LumoTree, Hydragen, DeFT, DFlash, FlashSampling and the ANEMLL Forge M6 tree experiments as leads, not prevalidated claims. Include negative results and corrections. Attribute each number to its source, runtime, hardware, model, precision, context, batch shape, sampling policy and timing boundary where available. Label evidence from other devices as indirect.

## Avoid or treat skeptically

Do not infer correctness from aggregate token agreement, single-row logits or distributional tests alone. Separate teacher-forced replay from live serving. Do not extrapolate an attention-only result to Gated DeltaNet, an ANE split to GPU-only Metal or datacenter throughput to GB10. Mark unavailable evidence explicitly.

## Launch

- `--brief`: this file
- `--questions-file`: `README/Guides/.briefs/hybrid-inference-serving-create-guide-questions.txt`
- `--target-repo`: `lunatic-local`
- `--target-guide-path`: `README/Guides/inference/hybrid-inference-serving-guide.md`

## Do not ask

Do not select a release, propose implementation priorities or judge a local campaign.

## Local appendix

**Run:** `d3fa1575-7ca7-45ea-be56-2716516eaddc` on `m2-studio`, seeded from `17725212-c66e-4723-8f38-c9d232097fa6`.

**Recovery:** The original pinned runner stopped with `database is locked` during settlement. Its checkpoint is `m2-studio:~/.borg/research/17725212-c66e-4723-8f38-c9d232097fa6/engine/checkpoint.json`. On 2026-12-30 the corrected engine (`llm-workflows` `5620822a64`) imported the original searches, reads and 572 findings using `--seed-scope evidence`. Source state SHA-256: `d32cfb2da4d3f3a4555254ff6f7d0957df20e1b967015c15f74639cfc8b3c818`. Do not submit the brief again.

**Outcome:** Stopped during verification on 2026-12-30. The runner refused a 457,936-character request before dispatch (400,000 limit). Checkpoint: `m2-studio:~/.borg/research/d3fa1575-7ca7-45ea-be56-2716516eaddc/engine/checkpoint.json`. The seeded run had $1.13493 settled and no open calls. Its draft is not a verified source.

**Verifier recovery:** `4104c978-c8d8-455f-a7d8-e274ed8e6d8b` on `m2-studio`, engine `328ca3b3-7ec6-4e92-b383-1f54dc182c0b`. Release `ad8fdc0a` imported all 630 saved findings. Checkpoint: `m2-studio:~/.borg/research/4104c978-c8d8-455f-a7d8-e274ed8e6d8b/engine/checkpoint.json`.

**Writer stop:** Stopped (exit 1) on 2026-12-30 during the executive summary repair. Removing source excerpts still left 450,945 characters against a 400,000-character limit. The runner refused the request before dispatch. At the stop, this run had 3,424 settled calls ($6.63225) and no open charges. The draft still had 171 objections.

**Writer recovery:** [llm-workflows `686bafdc54`](https://github.com/TranscendenceInc/llm-workflows/commit/686bafdc549789e0ef76428f9594a25c016cf7b5) reduced the failing request to 368,883 characters in offline replay while keeping all 275 selected findings accessible. The M2 runner passed its live preflight. Borg accepted resume request `71d2f976-b640-4c3d-b0ca-5326b0d2c767` against `4104c978-c8d8-455f-a7d8-e274ed8e6d8b` at round 6, revision 3, with the same engine run ID, input hash and non-accelerated tier.

**Verification failure:** `4104c978-c8d8-455f-a7d8-e274ed8e6d8b` sealed `incomplete` (exit 2, `verification`). Eight problems remained after eight repairs. Of 11 conflict targets missing from the writer's evidence, seven had been rejected and four were usable but outside the outline. Do not resume the sealed run or ingest its draft.

**Draft recovery:** `82ba0928-6f54-40e1-ad39-852cd5d2e073` on `m2-studio`, engine `52618d7d-e682-4511-abc4-0d0f3e8929ea`. [llm-workflows `b8abdaa926`](https://github.com/TranscendenceInc/llm-workflows/commit/b8abdaa926998fb5d562a9c5b96384a377ba9101) gave the writer and reviewer access to both sides of each checked dispute. Offline replay expanded the selection from 275 to 282 findings with no dangling links. Borg used `--seed-scope draft` from `4104c978` (source state SHA-256 `6199b0ad697a2ea02232c7dd15c75fe6cf14f93412be26484bf1a75dc7bbd3d7`), with the original questions and standard tier. Checkpoint: `m2-studio:~/.borg/research/82ba0928-6f54-40e1-ad39-852cd5d2e073/engine/checkpoint.json`.

**Recovery outcome (2026-12-31 03:56 UTC):** `82ba0928-6f54-40e1-ad39-852cd5d2e073` sealed `incomplete` (engine exit 2, `verification`): `4 problems remain after 7 repairs (no net reduction).` The verifier flagged a claim about NAX dispatch beyond the measured M5 Max shapes, an unsupported explanation of non-monotonic timing, a claim that overlooked the K=2 and K=3 results in the source's after-fix table, and three accounts of the same chunked-prefill divergence. These are objections to the draft, not findings about this engine.

**Verification record:** `m2-studio:~/.borg/research/82ba0928-6f54-40e1-ad39-852cd5d2e073/engine/verification.json`, SHA-256 `36e2bfdb427b551f3cb729bb120656b9886b9f8acd23826160be8524381d5ab8`, matching `attempt.json`. No verified `raw-report.md` was produced. Do not resume this sealed ID or ingest the draft.

**Artifact:** none

**Ingested:** none from this sealed run. A fresh seeded run (`312c56e2-29e2-427b-8a5d-c032ab53b9de`) completed and its verified report was ingested at [README/Guides/inference/hybrid-inference-serving-guide.md](../../Guides/inference/hybrid-inference-serving-guide.md); see the [r2 brief](hybrid-inference-serving-r2-create-guide-brief.md#local-appendix).

**Related paper:** [Fast Weight Attention for Continual Learning](../../Papers/fast-weight-attention-for-continual-learning.md) separates the incoming state, shifted key and sliding-window history at a chunk boundary. This direct submission is separate from the research run.
