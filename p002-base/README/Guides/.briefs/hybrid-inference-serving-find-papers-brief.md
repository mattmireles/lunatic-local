# Evidence for efficient hybrid GPU inference — Research Brief

**Kind:** find-papers
**Date:** 2026-12-29
**Status:** Blocked
**Destination:** `README/Papers/`
**Brief file:** `README/Guides/.briefs/hybrid-inference-serving-find-papers-brief.md`

## Topic

Measured costs and correctness of hybrid LLM prefix reuse, packed prefill, low-bit kernels and exact speculative verification

## Context

The target repository's paper index is empty. There are no local titles, DOIs or normalized arXiv identifiers to exclude. All six mechanisms below are gaps. Papers in other repositories are leads, not local duplicates.

The target domain is small-batch and interactive inference on native Apple Silicon Metal and NVIDIA CUDA, particularly GB10. Models include dense transformers with sliding and global attention and Qwen-style hybrids with Gated DeltaNet, convolution, GQA and routed experts. Relevant workload distinctions include consecutive versus interleaved conversations, simultaneous versus staggered admission, one to sixteen active streams, greedy versus sampled verification and code edits with an existing document. Include results on other devices if the paper isolates a relevant mechanism. Record device differences, not projected speedups.

## Primary research goal

Return every directly relevant original research paper, without a count cap, in discovery order for full-text ingestion. Include primary algorithmic papers that establish an applicable state or exactness invariant, and empirical work isolating time, traffic, correctness or counterexamples. For each work provide the exact title, authors, publication date, venue or preprint status, DOI and normalized arXiv ID with source version when applicable, faithful original abstract, canonical landing page, direct full-text PDF and HTML links where available, and a concise relevance statement pointing to the specific method or result. Distinguish unavailable full text from a missing HTML version. Collapse publication and preprint records for the same work.

## Questions

- Which papers establish how hybrid attention and recurrent models checkpoint, evict, roll back or restore reusable prefixes while protecting convolution, KV and speculative state?
- Which papers isolate the benefits and costs of shared-prefix fanout, segmented prefill or chunk scheduling, especially with active-stream stalls, TTFT, tail latency or concurrent expert reuse measured?
- Which papers measure the cost of multi-row verification versus one-row decode on Apple GPUs or comparable bandwidth-limited systems, including weight or KV sharing, replay and state publication?
- Which papers derive or measure exact GPU sampling and multi-candidate rejection for speculative decoding, including top-k truncation, ties, residual distributions or RNG equivalence?
- Which papers separate low-bit weight decompression, codebook or scale arithmetic, dispatch and occupancy from sustained memory traffic in small-batch GPU inference?
- Which papers measure useful output per verification pass, byte or second for fixed-budget chain, tree, block or prompt-lookup proposals, including comparisons against strong baselines and negative results?

## Source priorities

Prefer proceedings, DOI records, author manuscripts, arXiv and primary artifact evaluations. Search citations and later corrections in both directions. Check Hydragen (2402.05099), DeFT (2404.00242), FlashSampling (2603.15854), Twig (2608.01651), TreeWY (2608.20961), LumoTree (2609.23900), ReplaySSM (2610.13778) and CrossInfer (2610.35309) as unverified leads, not a whitelist. Include relevant earlier foundational papers and more recent work. Preserve disagreements on greedy identity, distributional guarantees and end-to-end results.

## Avoid or treat skeptically

Exclude vendor marketing, blog summaries, training-only quantization, generic surveys and architecture releases without a directly relevant algorithm or measurement. A matching title alone is not evidence. Do not infer bulk throughput from one stream, live task outcomes from replay or hybrid recurrence correctness from an attention-only kernel. Never invent a citation, abstract or unavailable link.

## Launch

- `--brief`: this file
- `--questions-file`: `README/Guides/.briefs/hybrid-inference-serving-find-papers-questions.txt`
- `--target-repo`: `lunatic-local`
- `--target-paper-directory`: `README/Papers`

## Do not ask

Do not write a literature review, a roadmap or a decision about what this repository should ship.

## Local appendix

**Run:** `31b9d278-f855-4353-b3ac-b09a79acc55a` on `m2-studio`, engine `60b02489-0247-44a1-817b-163944f6b1ce`.

**Outcome:** Sealed incomplete on 2026-12-30 after 13 rounds. The pinned runner refused the next search at its shared spending limit (`failureClass=limit`). Checkpoint: `m2-studio:~/.borg/research/31b9d278-f855-4353-b3ac-b09a79acc55a/engine/checkpoint.json`. The run's own ledger entries showed $8.83872 settled and $0.02 reserved, not a $50 charge for this search.

**Artifact:** `tmp/research/hybrid-inference-serving.hN6NgfjU/paper-candidates-partial.md`, SHA-256 `ffe550ab1483d55fe5dfc4a3054709ba4d5990c9226469f02a57f318d7bf4652`. This is the rendered `--partial` export: **evidence check not complete**. It contains 305 candidates and reports 38 objections. It is not an exhaustive bibliography or a source for transcription.

**Ingested:** The [paper index](../../Papers/README.md) lists every local path and source version in discovery order. All 299 PDF transcriptions passed the source hash, metadata, cleanup and reciprocal link checks. The PDFs remain local. Use the original figures and tables to confirm visual details and the source equations to confirm notation. The local per-candidate ledger is `tmp/research/hybrid-inference-serving.hN6NgfjU/ingest-state.json`.

**Selection:** 299 distinct full texts, one superseded preprint and five exclusions. The index preserves the original numbers and gives the exclusion reasons. For the named leads:

- [Hydragen](../../Papers/hydragen-high-throughput-llm-inference-with-shared-prefixes.md) and [DeFT](../../Papers/deft-decoding-with-flash-tree-attention-for-efficient-tree-structured-llm-inference.md) cover shared and branched attention, not recurrent state.
- [ReplaySSM](../../Papers/replayssm-cache-ssm-inputs-not-state.md), [Twig](../../Papers/twig-parallel-and-memory-efficient-tree-speculative-decoding-for-hybrid-attention.md), [TreeWY](../../Papers/treewy-speculative-verification-for-gated-deltanet-hybrids.md) and [LumoTree](../../Papers/lumotree-path-parallel-speculative-verification-for-hybrid-language-models.md) address state recovery or branch verification.
- [FlashSampling](../../Papers/flashsampling-fast-and-memory-efficient-exact-sampling.md) addresses sampling traffic. [CrossInfer](../../Papers/shared-context-separate-engines-stateful-streaming-inference-for-multimodal-llms.md) measures interference across engines.

**Separate submission:** [Fast Weight Attention for Continual Learning](../../Papers/fast-weight-attention-for-continual-learning.md) specifies chunk-boundary history for sliding updates. It was supplied directly, not returned by this search.
