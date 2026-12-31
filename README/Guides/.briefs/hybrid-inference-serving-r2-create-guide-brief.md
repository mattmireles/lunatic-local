# Hybrid GPU inference under concurrent load — Research Brief

**Kind:** create-guide
**Date:** 2026-12-29
**Status:** Launched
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

**Run:** `312c56e2-29e2-427b-8a5d-c032ab53b9de` on `m2-studio`, seeded from `82ba0928-6f54-40e1-ad39-852cd5d2e073` with `--seed-scope draft` (engine run `a1f16533-9c05-4416-9c5d-500c79790be4`). Submitted 2026-12-31.

**Previous submission:** `f5d21204-0515-416c-ba4a-7dad164a9016` stopped before work (`The seed run answered a different brief`) because the new brief's date/status header changed its seed-matching content. Retried with the original brief content; do not reuse `f5d21204`.

**Outcome:** Complete 2026-12-31 10:42 UTC; verification record `passed: true` (7 repairs, 51 failed statements repaired during verification), raw report 179,235 bytes. `borg research fetch` refused with `The complete result does not match the engine's local run seal` because the seeded attempt records `timing.mode: "replay"` while the client requires `"live"`. The artifact and verification record were transferred directly from the runner and verified against the attempt's sealed SHA-256 digests (`20b6f2fd…` and `73d7c7b9…`).

**Artifact:** `/tmp/lunatic-guide-r2/raw-report.md` (SHA-256 `20b6f2fd4f515a87e12aa7806a82368707f4a540dd25b06a988850be730dcef2`); verification `/tmp/lunatic-guide-r2/verification.json` (SHA-256 `73d7c7b96ec423a3f70f4fb30b21891e5928507abe484f09c5ab09f90a443e1f`)

**Ingested:** [README/Guides/inference/hybrid-inference-serving-guide.md](../../Guides/inference/hybrid-inference-serving-guide.md)
