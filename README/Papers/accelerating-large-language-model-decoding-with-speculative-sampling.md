# Accelerating Large Language Model Decoding with Speculative Sampling

> **Paper metadata**
>
> - **Authors:** Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2023-02-02
> - **Identifier:** arXiv:2302.01318v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2302.01318v1)
> - **Ingest source:** `README/Papers/pdfs/accelerating-large-language-model-decoding-with-speculative-sampling.pdf` ([PDF](https://arxiv.org/pdf/2302.01318))
> - **Source SHA-256:** `ffa03c6ae46f3122570bacd7da358cae8659b6421162bbc25088622fd4889c37`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Testing Processor Contracts in Speculative Decoding Engines](./testing-processor-contracts-in-speculative-decoding-engines.md) — Distinguish proof of a sampling law from a numerical test of an implementation.
- [Speculative Sampling via Exponential Races](./speculative-sampling-via-exponential-races.md) — Distinguish the candidate sampling law from the law of the emitted token.
- [Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement](./recursive-speculative-decoding-accelerating-llm-inference-via-sampling-without.md) — Distinguish the candidate sampling law from the law of the emitted token.
- **Papers:** [Scaling Up, Speeding Up: A Benchmark of Speculative Decoding for Efficient LLM Test-Time Scaling](./2025-sun-scaling-up-speeding-up-benchmark-speculative.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine](./2026-billah-stacking-llm-inference-optimizations-when-individual.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Text Speeding Itself Up: Recency and Restraint in Session-Local Drafting](./2026-bosch-text-speeding-itself-up-recency-restraint.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [FACT: Fixed-Budget Allocation and Cross-Step Training for Speculative Decoding](./2026-fares-fact-fixed-budget-allocation-cross-step.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [AutoMegaKernel: A Statically-Checked Agent Harness for Self-Retargeting Megakernel Synthesis](./2026-jaber-automegakernel-statically-checked-agent-harness-self.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Speculative Decoding at Temperature Zero: A Scoped Safety-Invariance Screen with a 48,072-Sample Expansion](./2026-kadadekar-speculative-decoding-temperature-zero-scoped-safety.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [A Calibrated Instrument for Measuring How Inference Optimizations Affect Output Quality](./2026-kaplan-calibrated-instrument-measuring-how-inference-optimizations.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs](./2026-liu-gguflash-inference-engine-fast-lossless-speculative.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference](./2026-qin-vosti-specifying-implementing-verifying-deterministic-llm.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [A rigor-matched audit of periodic-step layer skipping for efficient llm inference: conflayers versus swift, with a supplemental analysis of trained routing alternatives](./2026-sikdar-rigor-matched-audit-periodic-step-layer.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Fast Inference from Transformers via Speculative Decoding](./fast-inference-from-transformers-via-speculative-decoding.md) — cited in references (arXiv:2211.17192)
- **Papers:** [Accepted Prefixes Are Not All You Need: A Negative Result on PEFT-Based Block-Diffusion Drafting](./accepted-prefixes-are-not-all-you-need-a-negative-result-on-peft-based-block.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [An Empirical Study of Speculative Decoding on Software Engineering Tasks](./an-empirical-study-of-speculative-decoding-on-software-engineering-tasks.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [AsymSpec: Efficient Cloud-Edge Speculative Decoding over Asymmetric Networks](./asymspec-efficient-cloud-edge-speculative-decoding-over-asymmetric-networks.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Bifurcated Attention: Accelerating Massively Parallel Decoding with Shared Prefixes in LLMs](./bifurcated-attention-accelerating-massively-parallel-decoding-with-shared-prefixes.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Block Verification Accelerates Speculative Decoding](./block-verification-accelerates-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](./break-the-sequential-dependency-of-llm-inference-using-lookahead-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Callo: Serving Cache-Miss Requests with Speculative Decoding on Invalidated KV under Prefill-Decode Disaggregation](./callo-serving-cache-miss-requests-with-speculative-decoding-on-invalidated-kv-under.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [CATS: Cascaded Adaptive Tree Speculation for Memory-Limited LLM Inference Acceleration](./cats-cascaded-adaptive-tree-speculation-for-memory-limited-llm-inference.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Component-Aware Self-Speculative Decoding in Hybrid Language Models](./component-aware-self-speculative-decoding-in-hybrid-language-models.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Cost-Aware Diffusion Draft Trees for Speculative Decoding](./cost-aware-diffusion-draft-trees-for-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Coupling without Communication and Drafter-Invariant Speculative Decoding](./coupling-without-communication-and-drafter-invariant-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](./d-cut-adaptive-verification-depth-pruning-for-batched-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [DASH: Drafting from Activations and State of Hybrids](./dash-drafting-from-activations-and-state-of-hybrids.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Decoding Speculative Decoding](./decoding-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation](./dspine2-scaling-speculative-decoding-with-hybrid-linear-sparse-context-and-layer.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding](./dynamic-delayed-tree-expansion-for-improved-multi-path-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [EfficientEdit: Accelerating Code Editing via Edit-Oriented Speculative Decoding](./efficientedit-accelerating-code-editing-via-edit-oriented-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Fast Collaborative Inference via Distributed Speculative Decoding](./fast-collaborative-inference-via-distributed-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding](./flashlight-preserving-accepted-prefixes-in-low-bit-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU](./gpu-resident-speculative-decoding-for-in-browser-llm-inference-with-webgpu.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Greedy Multi-Path Block Verification for Faster Decoding in Speculative Sampling](./greedy-multi-path-block-verification-for-faster-decoding-in-speculative-sampling.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Gumbo: Gumbel Optimized High-Temperature Speculative Sampling](./gumbo-gumbel-optimized-high-temperature-speculative-sampling.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [List-Level Distribution Coupling with Applications to Speculative Decoding and Lossy Compression](./list-level-distribution-coupling-with-applications-to-speculative-decoding-and-lossy.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware](./lossless-but-not-free-an-empirical-anatomy-of-speculative-decoding-on-consumer.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [LumoTree: Path-Parallel Speculative Verification for Hybrid Language Models](./lumotree-path-parallel-speculative-verification-for-hybrid-language-models.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding](./making-every-verified-token-count-adaptive-verification-for-moe-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [MELTing Point: Mobile Evaluation of Language Transformers](./melting-point-mobile-evaluation-of-language-transformers.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Memory-Efficient Speculative Decoding with Quantized Draft KV Cache](./memory-efficient-speculative-decoding-with-quantized-draft-kv-cache.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [MemSpec: Memory-Aware Runtime for Adaptive Draft Scheduling in Speculative Decoding on Edge Devices](./memspec-memory-aware-runtime-for-adaptive-draft-scheduling-in-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [MoE-Spec: Expert Budgeting for Efficient Speculative Decoding](./moe-spec-expert-budgeting-for-efficient-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Multi-Draft Speculative Sampling: Canonical Decomposition and Theoretical Limits](./multi-draft-speculative-sampling-canonical-decomposition-and-theoretical-limits.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Native Draft Architectures for Speculative Decoding in the Coding Era](./native-draft-architectures-for-speculative-decoding-in-the-coding-era.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Nucleus Speculative Decoding: Plausibility-Aware Verification Beyond Exact Distribution](./nucleus-speculative-decoding-plausibility-aware-verification-beyond-exact.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones](./overtone-decoupling-block-diffusion-proposals-from-evolving-autoregressive-backbones.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](./padding-aware-adaptive-speculative-decoding-for-efficient-deterministic-llm-serving.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [PALRAC: Parallel Linear Recurrence Accelerator for Tree-based Speculative Decoding](./palrac-parallel-linear-recurrence-accelerator-for-tree-based-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding](./pando-noise-coupled-parallel-draft-trees-for-efficient-edge-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters](./pastree-pairwise-scored-tree-based-speculative-decoding-for-block-parallel-drafters.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](./plateautree-hardware-tile-aligned-draft-tree-speculative-decoding-on-ascend-npus.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Prompt-Based Speculative Decoding for Grammatical Error Correction](./prompt-based-speculative-decoding-for-grammatical-error-correction.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache](./quantspec-self-speculative-decoding-with-hierarchical-quantized-kv-cache.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding](./quotaaccept-exact-and-optimal-sequential-verification-for-multi-candidate.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [RelayAttention for Efficient Large Language Model Serving with Long System Prompts](./relayattention-for-efficient-large-language-model-serving-with-long-system-prompts.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [ResiSpec: Enhancing Multi-Candidate Speculative Sampling via Residual Distribution Shaping](./resispec-enhancing-multi-candidate-speculative-sampling-via-residual-distribution.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [REST: Retrieval-Based Speculative Decoding](./rest-retrieval-based-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Sequoia: Scalable and Robust Speculative Decoding](./sequoia-scalable-and-robust-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [SonicSampler: Unified Tile-Aware Kernels for LLM Sampling and Speculative Verification](./sonicsampler-unified-tile-aware-kernels-for-llm-sampling-and-speculative.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [SpecHub: Provable Acceleration to Multi-Draft Speculative Decoding](./spechub-provable-acceleration-to-multi-draft-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](./specla-efficient-speculative-decoding-for-linear-attention-models.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [SpecTr: Fast Speculative Decoding via Optimal Transport](./spectr-fast-speculative-decoding-via-optimal-transport.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [SpecTr-GBV: Multi-Draft Block Verification Accelerating Speculative Decoding](./spectr-gbv-multi-draft-block-verification-accelerating-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length](./speculative-decoding-for-mixture-of-experts-models-expert-bytes-kernel-bandwidth.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design](./speculative-decoding-meets-quantization-compatibility-evaluation-and-hierarchical.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Speculative Speculative Decoding](./speculative-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [SSSD: Simply-Scalable Speculative Decoding](./sssd-simply-scalable-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](./suffixdecoding-extreme-speculative-decoding-for-emerging-ai-applications.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [The N-Grammys: Accelerating Autoregressive Inference with Learning-Free Batched Speculation](./the-n-grammys-accelerating-autoregressive-inference-with-learning-free-batched.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [The Synergy of Speculative Decoding and Batching in Serving Large Language Models](./the-synergy-of-speculative-decoding-and-batching-in-serving-large-language-models.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Towards Green Text Generation: Memory-Based Speculative Decoding](./towards-green-text-generation-memory-based-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Towards Optimal Multi-draft Speculative Decoding](./towards-optimal-multi-draft-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Traversal Verification for Speculative Tree Decoding](./traversal-verification-for-speculative-tree-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU](./tree-speculative-decoding-with-in-call-kv-repair-on-a-commercial-static-graph-npu.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Trees from Marginals: Autoregressive drafting with factorized priors](./trees-from-marginals-autoregressive-drafting-with-factorized-priors.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](./treewy-speculative-verification-for-gated-deltanet-hybrids.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [TurboDecode: Ultra-Wide Speculative Decoding for Hybrid Recurrent Language Models](./turbodecode-ultra-wide-speculative-decoding-for-hybrid-recurrent-language-models.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs](./twig-parallel-and-memory-efficient-tree-speculative-decoding-for-hybrid-attention.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [UniVer: A Unified Perspective for Multi-step and Multi-draft Speculative Decoding](./univer-a-unified-perspective-for-multi-step-and-multi-draft-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Utility-Driven Speculative Decoding for Mixture-of-Experts](./utility-driven-speculative-decoding-for-mixture-of-experts.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices](./vec-lut-vector-table-lookup-for-parallel-ultra-low-bit-llm-inference-on-edge.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [When Is a Draft Accepted? A Theory of Acceptance in Speculative Decoding](./when-is-a-draft-accepted-a-theory-of-acceptance-in-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Where Draft Trees Lose Target Mass: Exit-Guided Speculative Decoding](./where-draft-trees-lose-target-mass-exit-guided-speculative-decoding.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models](./why-speculative-decoding-works-better-than-predicted-on-sparse-moe-models.md) — cites this paper (arXiv:2302.01318)
- **Papers:** [Zero Entropy Speculative Decoding](./zero-entropy-speculative-decoding.md) — cites this paper (arXiv:2302.01318)

---

# Accelerating Large Language Model Decoding with Speculative Sampling

Charlie Chen<sup>1</sup>, Sebastian Borgeaud<sup>1</sup>, Geoffrey Irving<sup>1</sup>, Jean-Baptiste Lespiau<sup>1</sup>, Laurent Sifre<sup>1</sup> and John Jumper<sup>1</sup>

<sup>1</sup>All authors from DeepMind

We present speculative sampling, an algorithm for accelerating transformer decoding by enabling the generation of multiple tokens from each transformer call. Our algorithm relies on the observation that the latency of parallel scoring of short continuations, generated by a faster but less powerful draft model, is comparable to that of sampling a single token from the larger target model. This is combined with a novel modified rejection sampling scheme which preserves the distribution of the target model within hardware numerics. We benchmark speculative sampling with Chinchilla, a 70 billion parameter language model, achieving a 2–2.5× decoding speedup in a distributed setup, without compromising the sample quality or making modifications to the model itself.

## Introduction

Scaling transformer models to 500B+ parameters has led to large performance improvements on many natural language, computer vision and reinforcement learning tasks (Arnab et al., 2021; Brown et al., 2020; Chowdhery et al., 2022; Dosovitskiy et al., 2020; Hoffmann et al., 2022; Rae et al., 2021). However, transformer decoding remains a highly costly and inefficient process in this regime.

Transformer sampling is typically memory bandwidth bound (Shazeer, 2019), so for a given set of hardware, the time to generate a single token in transformer models is proportional to a first order approximation to the size of parameters and the size of the transformer memory. The size of language models also necessitates serving with model parallelism – adding communication overheads (Pope et al., 2022) and multiplying resource requirements. Since each new token depends on the past, many such transformer calls are required to sample a new sequence.

We present an algorithm to accelerate transformer sampling for latency critical applications, which we call speculative sampling (SpS). This is achieved by:

1. Generating a short draft of length $K$. This can be attained with either a parallel model (Stern et al., 2018) or by calling a faster, auto-regressive model $K$ times. We shall refer to this model as the **draft model**, and focus on the case where it is auto-regressive.

2. Scoring the draft using the larger, more powerful model from we wish to sample from. We shall refer to this model as the **target model**.

3. Using a modified rejection sampling scheme, accept a subset of the $K$ draft tokens from left to right, recovering the distribution of the target model in the process.

Intuitively, there are often sequences where the next token might be “obvious”. Therefore, if there is strong agreement between the draft and target model’s distributions on a given token or sub-sequence of tokens, this setup permits the generation of _multiple tokens each time the target model is called_.

We show that the expected acceptance rate of draft tokens is sufficient to offset the overhead of the drafting process for large language models, resulting in an effective and practical method for reducing sampling latency without the need for modifying the target model or biasing the sample distribution. Depending on the evaluation domain, SpS leads to a 2–2.5× speedup when sampling from Chinchilla (Hoffmann et al., 2022). Notably, the mean tokens per second with SpS often exceeds the idealised ceiling on auto-regressive sampling speed imposed by the memory bandwidth.

_Corresponding author(s): ccharlie@deepmind.com_ © 2023 DeepMind. All rights reserved

## Related Work

There has been a substantial body of work focused on improving sampling latency of large transformers and other auto-regressive models.

Since sampling performance is heavily coupled with the model size in memory, quantisation to `int8` or even `int4` (Dettmers et al., 2022; Yao et al., 2022) and distillation (Jiao et al., 2020; Sanh et al., 2019) of transformers are effective techniques for reducing sampling latency with little to no performance penalty. The observation that model size contributes less to the final performance than expected (Hoffmann et al., 2022) has also encouraged smaller language models in general.

During sampling, a cache of the keys and values is maintained for every attention layer, and could become a memory bandwidth bottleneck as the batch size increases. Methods such as multi-query attention (Shazeer, 2019) aims to improve sampling performance by shrinking this cache. However these techniques are most effective at maximising throughout (at larger batch sizes) instead of latency, especially for larger models where the majority of the memory bandwidth budget is consumed by the parameters.

Using a combination of the above techniques, in addition to a number of low-level optimisations to TPUs, Pope et al. (2022) have greatly improved the serving latency and efficiency of PaLM 540B.

There is an existing body of similar work exploiting the efficiency of transformers and sequence models operating in parallel. This includes block parallel sampling (Stern et al., 2018), aggressive decoding (Ge et al., 2022), in addition to some work in parallelizing autoregressive models in the image domain (Song et al., 2021; Wiggers and Hoogeboom, 2020). These methods have yet to be adapted to typical language model use-cases since they either only work with greedy sampling, bias the results or are focused on other modalities. Further, to our knowledge none of these techniques have been scaled to distributed setups, which is necessary for the most expensive decoders with the tens or hundreds of billions of parameters.

Coincidentally, the work in this manuscript was undertaken concurrently and independently of the work on speculative decoding from Leviathan et al. (2022). We focus more heavily the distributed serving setting for large models and offer some incremental optimisations, but otherwise the core underlying idea is the same.

## Auto-regressive Sampling

Whilst transformers can be trained efficiently and in parallel on TPUs and GPUs, samples are typically drawn auto-regressively (See algorithm 1). For most applications, auto-regressive sampling (ArS) is highly memory bandwidth bound and thus cannot make effective use of modern accelerator hardware (Shazeer, 2019). A memory bound model call only generates a single token for every sequence in the batch, hence generating multiple tokens introduces a large amount of latency in any system which makes use of it.

This is especially problematic as the number of parameters in the model increases. Since all the model parameters need to pass through at least one accelerator chip, the model size divided by the total memory bandwidth across all chips gives us a hard ceiling on the maximum auto-regressive sampling speed. Larger models also require serving on multiple accelerators, introducing a further source of latency due to inter-device communication overheads.

**Algorithm 1** Auto-regressive (ArS) with Auto-Regressive Models

Given auto-regressive target model $q(.|.)$ and initial prompt sequence $x_1, \ldots, x_t$ and target sequence length $T$.
Initialise $n \leftarrow t$.
**while** $n < T$ **do**
Sample $x_{n+1} \sim q(x | x_1, \ldots, x_n)$
$n \leftarrow n + 1$
**end while**

**Algorithm 2** Speculative Sampling (SpS) with Auto-Regressive Target and Draft Models

Given lookahead $K$ and minimum target sequence length $T$.
Given auto-regressive target model $q(.|.)$, and auto-regressive draft model $p(.|.)$, initial prompt sequence $x_0, \ldots, x_t$.
Initialise $n \leftarrow t$.
**while** $n < T$ **do**
**for** $t = 1 : K$ **do**
Sample draft auto-regressively $\tilde{x}_t \sim p(x | , x_1, \ldots, x_n, \tilde{x}_1, \ldots, \tilde{x}_{t-1})$
**end for**
In parallel, compute $K + 1$ sets of logits from drafts $\tilde{x}_1, \ldots, \tilde{x}_K$:
$q(x | , x_1, \ldots, x_n)$, $q(x | , x_1, \ldots, x_n, \tilde{x}_1)$, $\ldots$, $q(x | , x_1, \ldots, x_n, \tilde{x}_1, \ldots, \tilde{x}_K)$
**for** $t = 1 : K$ **do**
Sample $r \sim U[0, 1]$ from a uniform distribution.
**if** $r < \min\left(1, \frac{q(x | x_1, \ldots, x_{n+t-1})}{p(x | x_1, \ldots, x_{n+t-1})}\right)$, **then**
Set $x_{n+t} \leftarrow \tilde{x}_t$ and $n \leftarrow n + 1$.
**else**
sample $x_{n+t} \sim (q(x | x_1, \ldots, x_{n+t-1}) - p(x | x_1, \ldots, x_{n+t-1}))_+$ and exit for loop.
**end if**
**end for**
If all tokens $x_{n+1}, \ldots, x_{n+K}$ are accepted, sample extra token $x_{n+K+1} \sim q(x | , x_1, \ldots, x_n, x_{n+K})$ and set $n \leftarrow n + 1$.
**end while**

## Speculative Sampling

### Conditional Scoring

For speculative sampling (See algorithm 2), we first make the observation that computing the logits of a short continuation of $K$ tokens in parallel has a very similar latency to that of sampling a single token. We focus our attention on large transformers, sharded in the Megatron style (Shoeybi et al., 2019). For these models the majority of sampling time can be attributed to three components:

1. **Linear Layers:** For small batch sizes, each linear layer only processes a small number of embeddings. This causes the dense matrix multiplies in the feed-forward layers, queries, keys, values computations and the final attention projection to become memory bound. For small $K$, this will continue to be memory bound and therefore take a similar amount of time.

2. **The Attention Mechanism:** The attention mechanism is also memory bound. During sampling, we maintain a cache of all the keys and values of the previous tokens in the sequence to avoid re-computation. These KV-caches are large, and accounts for the majority of the memory bandwidth utilisation for the attention mechanism. However, since the KV-cache size does not change as we increase $K$, there is little to no delta in this component.

3. **All-reduces:** As models grow in size, its parameters need to be divided across multiple accelerators, leading to communication overheads. With Megatron, this manifests itself as an all-reduce after every feed-forward and attention layer. Since only the activations for a small number of tokens are transmitted, this operation is typically latency bound instead of throughput bound for both sampling and scoring (for small $K$). Again, this results in a similar amount of time spent in the two cases.

Other sources of overhead may exist, depending on the exact transformer implementation. Therefore it is still possible that the choice of positioning encoding, decoding method (e.g. a sort might be required for nucleus sampling), hardware limitations etc. can introduce some deltas between scoring and sampling. However, if the conditions are met such that the above components dominate then scoring should not be significantly slower for small $K$.

### Modified Rejection Sampling

We require a method to recover the distribution of the target model from samples from the draft model, and logits of said tokens from both models.

To achieve this, we introduce the following rejection sampling scheme of the drafted tokens. Given a sequence of tokens $x_1, \ldots, x_n$, and $K$ draft tokens $\tilde{x}_{n+1}, \ldots, \tilde{x}_{n+K}$ generated from $p(.|.)$, we accept $\tilde{x}_{n+1}$ with probability:

$$
\min\left(1, \frac{q(\tilde{x}_{n+1} | x_1, \ldots, x_n)}{p(\tilde{x}_{n+1} | x_1, \ldots, x_n)}\right)
$$

Where $q(\tilde{x}_{n+1} | x_1, \ldots, x_n)$ and $p(\tilde{x}_{n+1} | x_1, \ldots, x_n)$ are the probability of $\tilde{x}_{n+1}$ according to the target and draft models respectively, conditioned on the context so far.

If the token is accepted, we set $x_{n+1} \leftarrow \tilde{x}_{n+1}$ and repeat the process for $\tilde{x}_{n+2}$ until either a token is rejected or all tokens have been accepted.

If $\tilde{x}_{n+1}$ is rejected, we resample $x_{n+1}$ from the following distribution:

$$
x_{n+1} \sim (q(x | x_1, \ldots, x_n) - p(x | x_1, \ldots, x_n))_+
$$

Where $(.)_+$ denotes:

$$
(f(x))_+ = \frac{\max(0, f(x))}{\sum_x \max(0, f(x))}
$$

By applying this sequentially, we recover the distribution of the target model for the accepted tokens (see proof in Theorem 1) within hardware numerics. Note that:

- At least one token will always be generated from a draft-accept loop – if the first token is rejected, a valid token is resampled.

- Since the final token of the draft gives us the logits for the next token, if every drafted token is accepted, we can sample from it normally. This gives us a maximum of $K + 1$ tokens per loop, over the naive implementation which would only return $K$ tokens.

With standard sampling methods such as nucleus, top-k sampling and adjusting temperature, we can modify the probabilities accordingly before applying this rejection sampling scheme. We have observed that the overall acceptance rate is robust to the exact parameters used.

Because we do not interact with the body of the transformer itself, this method can be used in conjunction many other techniques for accelerating or optimising the memory use of sampling, such as quantisation and multi-query attention.

## Choice of Draft Models

Since the acceptance criterion guarantees the distribution of the target model in our samples, we are free to choose the method for drafting a continuation as long as it exposes logits, and there is a high enough acceptance rate and/or low enough latency to break-even. There exist several approaches here:

- Incorporating draft generation into the target model, and train the model from the start. This is the strategy used by Stern et al. (2018), which adds multiple heads into the transformer to generate multiple tokens.

- Using sequence level distillation (Kim and Rush, 2016) to generate a second model which predicts $K$ tokens in parallel. This strategy was employed by Ge et al. (2022).

- Set a portion of the activations of the target model as an input to the draft model, and train the draft model with this input.

Although these methods will likely yield powerful drafts, they require a large number of data generated from the target model or changes to the target model. Sequence level distillation in particular would require a large compute budget. This makes them less practical for large scale applications.

Whilst large language models produce better samples, intuitively there are "easier" tokens to predict for which smaller models may be sufficient. Therefore we may simply use a smaller version of the target language model as the draft and obtain high acceptance rates. This would also be convenient from an engineering and workflow perspective, since robust tooling for such models should already exist to train the target model in the first place.

## Results

We train a 4 billion parameter draft model optimised for sampling latency on 16 TPU v4s – the same hardware that is typically used to serve Chinchilla for research purposes. This model was trained with the same tokeniser and dataset as Chinchilla, with a slightly smaller width and with only 8 layers. The relatively few number of layers allows it to achieve a sampling speed of `1.8ms/token` compared to `14.1ms/token` for Chinchilla. For details, please refer to the hyperparameters in Table 2.

For distributed setups it is insufficient to naively choose a small model as the draft, since different models have different optimal inference setups. For example, it is typical to serve Chinchilla 70B on 16 TPU v4s (where it achieves the aforementioned `14.1ms/token`), whereas a chinchilla-optimal 7B achieves its lowest sampling latency on 4 TPU v4s (where it achieves `5ms/token`). For smaller models, the additional memory bandwidth and flops are insufficient to offset the additional communication overhead between more devices – serving a 7B on 16 TPUs actually _increases_ the latency. This means the 7B would provide only a modest speedup if used as a draft with its optimal topology, and we will not make full utilisation of the hardware during drafting.

We can sidestep this issue by training a wider model with a relatively few number of layers in order to minimise communication overhead. It has been observed that the performance of language models is relatively robust to changes in model aspect ratio (Levine et al., 2020), so this allows us to serve a powerful draft model which can be sampled rapidly on the same hardware as the target model.

Table 1 | **Chinchilla performance and speed on XSum and HumanEval with naive and speculative sampling at batch size 1 and $K = 4$.** XSum was executed with nucleus parameter $p = 0.8$, and HumanEval with $p = 0.95$ and temperature $0.8$.

| Sampling Method | Benchmark | Result | Mean Token Time | Speed Up |
|---|---|---|---|---|
| ArS (Nucleus) | XSum (ROUGE-2) | 0.112 | 14.1ms/Token | 1× |
| SpS (Nucleus) | | 0.114 | 7.52ms/Token | 1.92× |
| ArS (Greedy) | XSum (ROUGE-2) | 0.157 | 14.1ms/Token | 1× |
| SpS (Greedy) | | 0.156 | 7.00ms/Token | 2.01× |
| ArS (Nucleus) | HumanEval (100 Shot) | 45.1% | 14.1ms/Token | 1× |
| SpS (Nucleus) | | 47.0% | 5.73ms/Token | 2.46× |

### Evaluation on XSum and HumanEval

We evaluate speculative sampling with Chinchilla on two tasks and summarize the results in Table 1:

- The XSum (Narayan et al., 2018) benchmark. This is a natural language summarisation task using a 1-shot prompt where we sample a total of 11,305 sequences with a maximum sequence length 128.

- The 100-shot HumanEval task (Chen et al., 2021). This is a code generation task involves the generation of 16,400 samples with a maximum sequence length of 512.

Even with greedy sampling, a single token deviating due to numerics could result in two sequences diverging wildly. Since pseudo-random seeds are processed differently between ArS and SpS, and because the different computation graphs lead to different numerics, we cannot not expect identical outputs. However, we expect the samples to come from the same distribution within numerics and we empirically verify this by evaluating these benchmarks.

We run the tasks at batch size 1 with SpS and ArS. The time taken per SpS/ArS loop has low variance, and we can measure it directly from TPU profiles. To obtain the average speedup, standard deviations and other metrics, we log the amount of tokens generated for each speculative loop. In Table 1 we show the performance on the XSum and HumanEval benchmarks for naive and speculative sampling with Chinchilla.

We obtain a substantial speedup in both tasks, with HumanEval reaching speedups of almost 2.5×. Yet, we have parity in the benchmark metrics – the underlying samples distribution is provably the same up to numerics, and this verifies that the draft model is not biasing the results empirically. In the case of HumanEval and greedy XSum, this speedup _exceeded the theoretical memory bandwidth limit of the hardware_ for autoregressive sampling (model size divided by the total memory bandwidth).

### Acceptance rate changes per domain

It is apparent that the acceptance rate is dependent on the application and the decoding method. HumanEval achieves a significantly larger speedup — We hypothesize that this is due to a combination of code containing a lot of common sub-sequences (e.g. `for i in range(len(arr)):` would be relatively easy for a draft model to guess), is often decomposed into a smaller set of shorter tokens and the temperature value sharpening both the draft and target logits.

Figure 1 | **Left:** The average time to generate 128 tokens, with standard deviation. Note that as $K$ increases, the overall speedup plateaus or even regresses, with XSum being optimal at $K = 3$. The variance consistently increases with $K$. **Middle:** The average number of tokens accepted divided by $K + 1$ – this serves as a measure of the overall efficiency of the modified rejection scheme, which decreases with the lookahead. **Right:** Average time per loop increases approximately linearly with $K$ due to the increased number of model calls. Note that the gradient is slightly higher than the sampling speed of the draft model, due to additional overheads in nucleus decoding.

### Trade off between longer drafts and more frequent scoring

We visualise the trade-off of increasing $K$, the number of tokens sampled by the draft model in Figure 1. As $K$ increases, we need fewer scoring calls from the large models to generate the same sequence length, potentially giving us a larger speedup. However, the total loop time increases approximately linearly with the larger number of draft model calls and small increases in the scoring time. The overall efficiency of the proportion of accepted tokens decreases as $K$ increases, since later tokens depend on the acceptance of previous tokens. This results in the average speedup plateauing or even degrading with a larger $K$ (for example, XSum with nucleus’s latency is minimised at $K = 3$), depending on the domain.

Further, even though larger values of $K$ may yield marginally greater mean speedups in certain circumstances, it also increases variance of the time to generate a full sequence. This could be problematic for settings where the P90, P99 latencies of concern.

## Conclusion

In this work, we demonstrate a new algorithm and workflow for accelerating the decoding of language models. Speculative sampling does not require making any modifications to the target language model’s parameters or architecture, is provably lossless within numerics, scales well with the appropriate draft model and complements many existing techniques for reducing latency in the small batch size setting.

We optimise and scale the technique to Chinchilla 70B using a draft model which was easy to train with existing infrastructure, demonstrating that it yields a large speedup across benchmark tasks and common decoding methods in the process. We verify that it is indeed lossless empirically in its downstream tasks.

## References

- A. Arnab, M. Dehghani, G. Heigold, C. Sun, M. Lucic, and C. Schmid. Vivit: A video vision transformer. In _2021 IEEE/CVF International Conference on Computer Vision (ICCV)_, pages 6816–6826. IEEE Computer Society, 2021.

- T. Brown, B. Mann, N. Ryder, M. Subbiah, J. D. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, et al. Language models are few-shot learners. _Advances in neural information processing systems_, 33:1877–1901, 2020.

- M. Chen, J. Tworek, H. Jun, Q. Yuan, H. P. de Oliveira Pinto, J. Kaplan, H. Edwards, Y. Burda, N. Joseph, G. Brockman, A. Ray, R. Puri, G. Krueger, M. Petrov, H. Khlaaf, G. Sastry, P. Mishkin, B. Chan, S. Gray, N. Ryder, M. Pavlov, A. Power, L. Kaiser, M. Bavarian, C. Winter, P. Tillet, F. P. Such, D. Cummings, M. Plappert, F. Chantzis, E. Barnes, A. Herbert-Voss, W. H. Guss, A. Nichol, A. Paino, N. Tezak, J. Tang, I. Babuschkin, S. Balaji, S. Jain, W. Saunders, C. Hesse, A. N. Carr, J. Leike, J. Achiam, V. Misra, E. Morikawa, A. Radford, M. Knight, M. Brundage, M. Murati, K. Mayer, P. Welinder, B. McGrew, D. Amodei, S. McCandlish, I. Sutskever, and W. Zaremba. Evaluating large language models trained on code. _CoRR_, abs/2107.03374, 2021. URL `https://arxiv.org/abs/2107.03374`.

- A. Chowdhery, S. Narang, J. Devlin, M. Bosma, G. Mishra, A. Roberts, P. Barham, H. W. Chung, C. Sutton, S. Gehrmann, et al. Palm: Scaling language modeling with pathways. _arXiv preprint arXiv:2204.02311_, 2022.

- T. Dettmers, M. Lewis, Y. Belkada, and L. Zettlemoyer. Llm. int8 (): 8-bit matrix multiplication for transformers at scale. _arXiv preprint arXiv:2208.07339_, 2022.

- A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. _arXiv preprint arXiv:2010.11929_, 2020.

- T. Ge, H. Xia, X. Sun, S. Chen, and F. Wei. Lossless acceleration for seq2seq generation with aggressive decoding. _ArXiv_, abs/2205.10350, 2022.

- J. Hoffmann, S. Borgeaud, A. Mensch, E. Buchatskaya, T. Cai, E. Rutherford, D. d. L. Casas, L. A. Hendricks, J. Welbl, A. Clark, et al. Training compute-optimal large language models. _arXiv preprint arXiv:2203.15556_, 2022.

- X. Jiao, Y. Yin, L. Shang, X. Jiang, X. Chen, L. Li, F. Wang, and Q. Liu. TinyBERT: Distilling BERT for natural language understanding. In _Findings of the Association for Computational Linguistics: EMNLP 2020_, pages 4163–4174, Online, Nov. 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.findings-emnlp.372. URL `https://aclanthology.org/2020.findings-emnlp.372`.

- Y. Kim and A. M. Rush. Sequence-level knowledge distillation. _CoRR_, abs/1606.07947, 2016. URL `http://arxiv.org/abs/1606.07947`.

- Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. _ArXiv_, abs/2211.17192, 2022.

- Y. Levine, N. Wies, O. Sharir, H. Bata, and A. Shashua. The depth-to-width interplay in self-attention. _arXiv preprint arXiv:2006.12467_, 2020.

- S. Narayan, S. B. Cohen, and M. Lapata. Don’t give me the details, just the summary! topic-aware convolutional neural networks for extreme summarization. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing_, pages 1797–1807, Brussels, Belgium, Oct.-Nov. 2018. Association for Computational Linguistics. doi: 10.18653/v1/D18-1206. URL `https://aclanthology.org/D18-1206`.

- R. Pope, S. Douglas, A. Chowdhery, J. Devlin, J. Bradbury, A. Levskaya, J. Heek, K. Xiao, S. Agrawal, and J. Dean. Efficiently scaling transformer inference. _arXiv preprint arXiv:2211.05102_, 2022.

- J. W. Rae, S. Borgeaud, T. Cai, K. Millican, J. Hoffmann, F. Song, J. Aslanides, S. Henderson, R. Ring, S. Young, et al. Scaling language models: Methods, analysis & insights from training gopher. _arXiv preprint arXiv:2112.11446_, 2021.

- V. Sanh, L. Debut, J. Chaumond, and T. Wolf. Distilbert, a distilled version of bert: smaller, faster, cheaper and lighter. _arXiv preprint arXiv:1910.01108_, 2019.

- N. Shazeer. Fast transformer decoding: One write-head is all you need. _CoRR_, abs/1911.02150, 2019. URL `http://arxiv.org/abs/1911.02150`.

- M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. _arXiv preprint arXiv:1909.08053_, 2019.

- Y. Song, C. Meng, R. Liao, and S. Ermon. Accelerating feedforward computation via parallel nonlinear equation solving. In M. Meila and T. Zhang, editors, _Proceedings of the 38th International Conference on Machine Learning_, volume 139 of _Proceedings of Machine Learning Research_, pages 9791–9800. PMLR, 18–24 Jul 2021. URL `https://proceedings.mlr.press/v139/song21a.html`.

- M. Stern, N. Shazeer, and J. Uszkoreit. Blockwise parallel decoding for deep autoregressive models. _CoRR_, abs/1811.03115, 2018. URL `http://arxiv.org/abs/1811.03115`.

- A. Wiggers and E. Hoogeboom. Predictive sampling with forecasting autoregressive models. In H. D. III and A. Singh, editors, _Proceedings of the 37th International Conference on Machine Learning_, volume 119 of _Proceedings of Machine Learning Research_, pages 10260–10269. PMLR, 13–18 Jul 2020. URL `https://proceedings.mlr.press/v119/wiggers20a.html`.

- Z. Yao, R. Y. Aminabadi, M. Zhang, X. Wu, C. Li, and Y. He. Zeroquant: Efficient and affordable post-training quantization for large-scale transformers. _arXiv preprint arXiv:2206.01861_, 2022.

## Supplementary Materials

### Author Contributions

- **Initial proposal:** Charlie Chen, John Jumper and Geoffrey Irving

- **Initial Implementation, Optimisation and Scaling:** Charlie Chen

- **Modified Rejection Sampling Scheme:** John Jumper

- **Engineering Improvements:** Jean-Baptiste Lespiau and Charlie Chen

- **Experiments:** Charlie Chen, Sebastian Borgeaud and Laurent Sifre

- **Draft of Manuscript:** Charlie Chen and Sebastian Borgeaud

- **Manuscript Feedback:** Laurent Sifre, Geoffrey Irving and John Jumper

### Acknowledgements

We’d like to thank Oriol Vinyals and Koray Kavukcuoglu for your kind advice and leadership. We’d also like to thank Evan Senter for your additional feedback on the manuscript and Amelia Glaese for your support in navigating the publishing process. Finally, we’d like to thank Blake Hechtman, Berkin Ilbeyi for your valuable advice on XLA and Nikolai Grigoriev for our discussions on the various tricks that can be applied to the transformer architecture.

### Hyperparams

Table 2 | **Hyperparameters** for the draft model

| Model | $d_{\text{model}}$ | Heads | Layers | Params |
|---|---|---|---|---|
| Target (Chinchilla) | 8192 | 64 | 80 | 70B |
| Draft | 6144 | 48 | 8 | 4B |

### Proofs

**Theorem 1** (Modified Rejection Sampling recovers the target distribution). _Given discrete distributions $q$, $p$ and a single draft sample $\tilde{x} \sim p$, let $X$ be the final resulting sample. For $X = x$ to be true, we must either sample $\tilde{x} = x$ and then accept it, or resample it after $\tilde{x}$ (of any value) is rejected. Hence:_

$$
\begin{aligned}
\mathbb{P}(X = x) &= \mathbb{P}(\tilde{x} = x)\mathbb{P}(\tilde{x}\text{ accepted} \mid \tilde{x} = x) + \mathbb{P}(\tilde{x}\text{ rejected})\mathbb{P}(X = x \mid \tilde{x}\text{ rejected})
\end{aligned}
$$

_For the first term, we apply the acceptance rule:_

$$
\begin{aligned}
\mathbb{P}(\tilde{x} = x)\mathbb{P}(\tilde{x}\text{ accepted} \mid \tilde{x} = x) &= p(x) \min\left(1, \frac{q(x)}{p(x)}\right) \\
&= \min(p(x), q(x))
\end{aligned}
$$

_For the second conditional term, we apply the resampling rule:_

$$
\mathbb{P}(X = x \mid \tilde{x}\text{ rejected}) = (q(x) - p(x))_+
$$

_Where $(.)_+$ denotes:_

$$
(f(x))_+ = \frac{\max(0, f(x))}{\sum_x \max(0, f(x))}
$$

_Finally, we calculate the probability of rejection:_

$$
\begin{aligned}
\mathbb{P}(\tilde{x}\text{ rejected}) &= 1 - \mathbb{P}(\tilde{x}\text{ accepted}) \\
&= 1 - \sum_{x'} \mathbb{P}(X = x', \tilde{x}\text{ accepted}) \\
&= 1 - \sum_{x'} \min(p(x'), q(x')) \\
&= \sum_{x'} \max(0, q(x') - p(x')) \\
&= \sum_{x'} q(x') - \min(p(x'), q(x')) \\
&= \sum_{x'} \max(0, q(x') - p(x'))
\end{aligned}
$$

_This is equal to the denominator of $(q(x) - p(x))_+$, so:_

$$
\mathbb{P}(\tilde{x}\text{ rejected})\mathbb{P}(X = x \mid \tilde{x}\text{ rejected}) = \max(0, q(x) - p(x))
$$

_Hence:_

$$
\begin{aligned}
\mathbb{P}(X = x) &= \min(p(x), q(x)) + \max(0, q(x) - p(x)) \\
&= q(x)
\end{aligned}
$$

_and we have recovered the desired target._
