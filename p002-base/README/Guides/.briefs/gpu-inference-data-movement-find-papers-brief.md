# GPU LLM inference efficiency: verification, hybrid state reuse and measured hardware limits — Research Brief

**Kind:** find-papers
**Date:** 2026-12-27
**Status:** Blocked
**Destination:** `README/Papers`
**Brief file:** `README/Guides/.briefs/gpu-inference-data-movement-find-papers-brief.md`

## Topic

GPU LLM inference efficiency: verification, hybrid state reuse and measured hardware limits

## Context

lunatic-local runs local agent workloads with Rust and native Metal 3/4 on Apple M1–M6, CUDA on Ampere and Blackwell including unified-memory GB10, and Vulkan on AMD RDNA and Intel Xe. Focus on interactive single-stream and small concurrent bursts. Models include dense Glimmer with sliding and global attention and Qwen hybrids with GQA, gated recurrent state and routed experts. Engines use quantized weights, prompt lookup, speculative trees and prefix snapshots. Existing recipe measurements, not independent ground truth: base M4 Qwen4 IQ1_M target step 24.86 ms, eight-row verify 75.99 ms plus 1.41 ms commit; GB10 Glimmer NVFP4 14.72 plain vs 104.52 speculative tokens/s on one code task. GB10 streaming reference 233.5 GB/s; modeled payload can exceed that. Do not extrapolate these numbers to different devices.

The local paper corpus is empty: no existing titles, DOIs or arXiv IDs. All three topics are gaps. Include foundational work when directly relevant, not general LLM training or unrelated architecture papers.

## Primary research goal

Return every directly relevant paper in discovery order for full-text ingestion, not a review. Give exact title, authors, version, normalized identifiers, faithful original abstract, primary landing page and direct open PDF and HTML links where available. Collapse versions and identify source availability.

## Questions

- Which primary papers quantify GPU batch-one or small-batch LLM inference limits with measured memory traffic, low-bit dequantization, occupancy or dispatch, especially on Apple Silicon and unified memory GPUs?
- Which papers reduce target or draft traffic per emitted token through multi-row or tree verification, prompt lookup, GPU sampling, MoE expert reuse or exact hybrid recurrent rollback, with algorithmic detail or measured costs?
- Which papers demonstrate shared-prefix caching, recurrent state checkpoints, segmented or chunked prefill and scheduling for hybrid or transformer serving with concrete isolation mechanisms or TTFT and inter-token latency evidence?

## Source priorities

Prioritize primary conference records, author manuscripts, arXiv versions and reproducible artifact evaluations. Search for Twig, LumoTree, DFlash, speculative sampling, prefix sharing and continuous batching, including follow-up and contradictory results. Use technical reports only when they present original research.

## Avoid or treat skeptically

Avoid marketing-only results, search snippets, undocumented performance extrapolation, and conflating aggregate throughput with single-request latency. Distinguish allocated from active context, useful payload from bus counters, and changed precision from lossless speedups.

## Launch

- `--context-file`: this file
- `--questions-file`: `README/Guides/.briefs/gpu-inference-data-movement-find-papers-questions.txt`
- `--target-repo`: lunatic-local
- `--target-paper-directory`: `README/Papers`

## Do not ask

Do not recommend a roadmap, campaign decision or change to this repository.

## Local appendix

**Run:** Not started. The guides bearer was unavailable before checkpoint creation. Requested output: `llm-workflows/outputs/find-papers/gpu-inference-data-movement/2026-12-27T21-14-29/`.

**Ingested:** none
