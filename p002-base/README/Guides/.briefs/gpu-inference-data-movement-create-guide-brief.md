# Reducing data movement in local GPU LLM inference: speculative verification, prefix reuse and hardware limits — Research Brief

**Kind:** create-guide
**Date:** 2026-12-27
**Status:** Blocked
**Destination:** `README/Guides/inference/gpu-inference-data-movement-guide.md`
**Brief file:** `README/Guides/.briefs/gpu-inference-data-movement-create-guide-brief.md`

## Topic

Reducing data movement in local GPU LLM inference: speculative verification, prefix reuse and hardware limits

## Context

lunatic-local runs local agent workloads with Rust and native Metal 3/4 on Apple M1–M6, CUDA on Ampere and Blackwell including unified-memory GB10, and Vulkan on AMD RDNA and Intel Xe. Focus on interactive single-stream and small concurrent bursts. Models include dense Glimmer with sliding and global attention and Qwen hybrids with GQA, gated recurrent state and routed experts. Engines use quantized weights, prompt lookup, speculative trees and prefix snapshots. Existing recipe measurements, not independent ground truth: base M4 Qwen4 IQ1_M target step 24.86 ms, eight-row verify 75.99 ms plus 1.41 ms commit; GB10 Glimmer NVFP4 14.72 plain vs 104.52 speculative tokens/s on one code task. GB10 streaming reference 233.5 GB/s; modeled payload can exceed that. Do not extrapolate these numbers to different devices.

Readers need to diagnose bottlenecks without assuming a small matrix saturates the bus or that a longer speculative block is better. Include failure cases, numerical equivalence vs distribution preservation, and hardware-specific limits.

## Primary research goal

Produce a text-only implementation and debugging field guide, not a roadmap. Give reproducible measurement recipes and worked cost accounting for time to first token, inter-token latency and bytes per emitted token. Separate documented mechanisms and controlled results from heuristics. Cite exact source versions, shapes, devices and negative results. No charts or generated visualizations.

## Questions

- How do practitioners measure sustainable bandwidth, kernel throughput, dispatch and synchronization on Apple Silicon Metal, CUDA and Vulkan, and distinguish modeled payload from actual DRAM traffic in decode, prefill and long context?
- How do multi-row and tree verifiers share weights, KV and routed experts across tokens, and what determines break-even including drafting, rejection, recurrent rollback, sampling and commit?
- How do engines reuse hybrid Gated DeltaNet or Mamba and attention state across requests and pack isolated suffixes or chunked prefills without corrupting caches or starving decode?

## Source priorities

Prioritize primary conference records, author manuscripts, arXiv versions and reproducible artifact evaluations. Search for Twig, LumoTree, DFlash, speculative sampling, prefix sharing and continuous batching, including follow-up and contradictory results. Check Apple GPU counters and Metal documentation, CUDA profiler references, Vulkan timestamp semantics, and actual source or issue reports from MLX, llama.cpp, vLLM and SGLang.

## Avoid or treat skeptically

Avoid marketing-only results, search snippets, undocumented performance extrapolation, and conflating aggregate throughput with single-request latency. Distinguish allocated from active context, useful payload from bus counters, and changed precision from lossless speedups.

## Launch

- `--context-file`: this file
- `--questions-file`: `README/Guides/.briefs/gpu-inference-data-movement-create-guide-questions.txt`
- `--target-repo`: lunatic-local
- `--target-guide-path`: `README/Guides/inference/gpu-inference-data-movement-guide.md`

## Do not ask

Do not recommend a roadmap, campaign decision or change to this repository.

## Local appendix

**Run:** Not started. The guides bearer was unavailable before checkpoint creation. Requested output: `llm-workflows/outputs/create-guide/gpu-inference-data-movement/2026-12-27T21-14-29/`.

**Ingested:** none
