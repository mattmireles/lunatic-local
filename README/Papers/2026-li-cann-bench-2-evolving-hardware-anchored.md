# CANN Bench 2: Evolving a Hardware-Anchored Kernel Benchmark to the Frontier

> **Paper metadata**
>
> - **Authors:** Jiasheng Li, Xue-Jian Gao, Deng Pan, Junyi Fan, Xinxian Chen, Yueming Su, Dongxu Wang, Yiming Jiao, Zhi Yan, Jiawei Liu, Zhenyu Chen, Lingchao Zheng, Jun Li, Yuwei Fan
> - **Published:** 2026-11-29
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.04382v1`
> - **Source URL:** https://arxiv.org/abs/2612.04382v1
> - **Edition:** arxiv:2612.04382v1
> - **Ingest source:** `README/Papers/pdfs/2026-li-cann-bench-2-evolving-hardware-anchored.pdf`
> - **PDF SHA-256:** `11c4cc31a64315aeb0c3791cbe0a70e4fe1bd7f2650368b3b5e14e64caf2a4e5`
> - **Evidence Digest:** `be15bea0b03cddb729a25e9fb23f0821f7c419a01594c4885d7be0e7c2df1cc0`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [RealisticTritonBench: A Benchmark for Triton-Kernel Generation in Real-World AI Frameworks](./2026-huang-realistictritonbench-benchmark-triton-kernel-generation-real.md) — cited in references (arXiv:2608.12004)
- **Papers:** [CommBench: Can LLMs Write Correct and Efficient GPU Communication Code?](./2026-ma-commbench-can-llms-write-correct-efficient.md) — cited in references (arXiv:2608.04450)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# CANN Bench 2: Evolving a Hardware-Anchored Kernel Benchmark to the Frontier

Jiasheng Li<sup>1</sup> , Xue-Jian Gao<sup>1,*</sup> , Deng Pan<sup>1</sup> , Junyi Fan<sup>1</sup> , Xinxian Chen<sup>1</sup>

Yueming Su<sup>1</sup> , Dongxu Wang<sup>1</sup> , Yiming Jiao<sup>1</sup> , Zhi Yan<sup>1</sup> , Jiawei Liu<sup>2</sup>

Zhenyu Chen<sup>2</sup> , Lingchao Zheng<sup>1</sup> , Jun Li<sup>1</sup> , Yuwei Fan<sup>1,∗</sup>

1Huawei

2State Key Laboratory for Novel Software Technology, Nanjing University, China

## Abstract

CANN Bench 2 is the second season of CANN Bench, the open benchmark for AI-generated operator kernels on Ascend NPUs. The first season received more than 18,000 submissions and showed that leading solutions could reliably pass easier public correctness cases while still leaving substantial room for performance optimization. Season 2 responds by expanding the range of workloads and giving performance more weight in the score. It retains 39 operators, retires 14, and adds 21, bringing the suite to 60 operators across five tiers, with 20 public and 80 hidden cases per operator. The 21 additions include sparse attention, low-precision quantization, and stateful fused kernels, with five operators forming a new challenge tier. Performance is scored against per-case analytical time anchors on Ascend 910C, 950PR, and 950DT. To address reward hacking observed in Season 1, the evaluator restricts calls to built-in kernels and rotates input addresses during timing to guard against reuse of cached outputs. The parallel runner retries interrupted batches and, in a 20-case test, reduced evaluation time from 135.94 to 27.10 seconds using two workers on each of two cards (5.02×). Versioned task manifests document the new suite, and the frozen Season 1 archive preserves its original tasks and scoring rules.

**Keywords:** Benchmark · Ascend NPU · CANN · Kernel Generation · LLM Agents · Living Benchmark

## 1 Introduction

### 1.1 Why a Second Season

The first CANN Bench release [1] gave AI-generated Ascend kernels a shared evaluation scale: 53 operators and 1,060 public test cases across four difficulty tiers, scored on compilation, ULP-regime functional correctness, and Hardware-Anchored Performance (HAP) against per-case analytical hardware limits. Its public run exposed a gap between correctness and performance among leading submissions: the top twenty 910C solutions passed all L1 and L2 public accuracy cases, while the best solution’s geometric-mean ratio of kernel time to the per-case hardware-limit time was still 4.2× (§4.2). These observations motivate greater emphasis on performance and a smaller allocation to basic tasks; they do not imply that performance on those tasks, or correctness across the entire suite, is saturated.

The task set also needs to cover additional workloads: compressed sparse attention cores, gated delta-rule recurrences, test-time-training chunks, and low-precision quantization paths (§2.2). These are new additions to the benchmark, including variants within families already represented in season 1. Season 2 retains 39 operators at their original tiers, retires 14—including six of the eight L1 operators—and adds 21, yielding 60 operators across five levels. Figure 1 shows the transition and the full retirement list. The L4+L5 share grows from 8/53 (approximately 15%) to 18/60 (30%).

Seasonal rotation also provides a way to update exposed tasks and evaluation rules as submissions reveal weaknesses. The season-1 leaderboard was frozen on October 17, 2026, and its task tree was archived on

∗Corresponding authors: Yuwei Fan (fanyuwei2@huawei.com) and Xue-Jian Gao (gao.xuejian@huawei.com).

| Original tier | Count | Retired operators                                                                   |
| ------------- | ----- | ----------------------------------------------------------------------------------- |
| L1            | 6     | `gelu`, `sigmoid`, `mish`, `masked_scale`, `foreach_addcdiv_scalar`, `foreach_norm` |
| L2            | 4     | `apply_adam_w`, `group_norm`, `maximum`, `resize_bilinear`                          |
| L3            | 2     | `adaptive_avg_pool_3d`, `moe_finalize_routing`                                      |
| L4            | 2     | `gru`, `mha`                                                                        |

**Figure 1:** Task-set rotation from season 1 to season 2. Retained operators keep their difficulty levels; retired operators remain in the frozen season-1 archive. Counts refer to operators, and the list groups retired operators by their season-1 level.

October 19 (§4.1). Season 2 preserves the ability to recompute each season’s scores under its original tasks, anchors, and scoring rules; aggregate scores from different seasons are not directly comparable (§2.5). It retains the three scored targets, Ascend 910C, 950PR, and 950DT, with platform-specific task coverage. In particular, `dynamic_mx_quant` and `embedding_hash_table_lookup_or_insert` are supported only on 950PR and 950DT (§2.4). The new theoretical anchors have been re-derived; NPU re-measurement on the final case set remains outstanding (§3.2).

### 1.2 The Six Criteria, Revisited

Season 1 organized its design around six criteria: difficulty span (C1), workload provenance (C2), precision and quantization coverage (C3), evaluation on three axes (C4), a self-contained reproducibility kit (C5), and anti-reward-hacking with sustained evolution (C6) [1]. Season 2’s status against each:

- **C1 — Difficulty span.** Extended upward. A new L5 “challenge” tier (five operators) whose accuracy contracts remain demanding but whose design weight is performance: approaching the hardware limit requires non-obvious algorithmic reorganization. Tier distribution moves from 8/16/21/8 (L1–L4) to 2/13/27/13/5 (L1–L5).

- **C2 — Workload provenance.** The 21 new operators map to named 2026 model lines: DeepSeek-V4-style compressed sparse attention, Kimi Delta Attention, LaCT test-time-training chunks, a lightning-indexer distillation backward, and a megakernel-style tensor-program virtual machine; see §2.

- **C3 — Precision coverage.** The formats v1 listed as roadmap are now in the task set: FP8 (E4M3/E5M2) and packed FP4 (E2M1/E1M2) outputs with E8M0 shared scales, plus GGUF Q4_0 int4-block weights. These are covered by two new operators; `dynamic_mx_quant` is 950-only, while `q4_0_dequant_matmul` supports all three scored targets.

- **C4 — Three-axis evaluation.** Kept, re-weighted toward performance in response to high correctness rates among leading season-1 submissions and their remaining performance gap: (wc, wf, wp) moves from (0.2, 0.3, 0.5) to (0.05, 0.20, 0.70) plus a wb = 0.05 all-cases-pass bonus; the compile/runtime axis is scored per case; the sub-limit “breakthrough” region is redesigned (§3).

- **C5 — Reproducibility kit.** Kept (four artifacts per operator) and strengthened: a suite manifest now content-addresses every task file with a SHA-256 digest (§2.5).

- **C6 — Anti-hacking and evolution.** Both halves are now operational mechanisms rather than intentions: anti-cheat V3 with a formal submission contract (§3.6), and the season rotation itself.

### 1.3 Related Work and Benchmark Positioning

**Task scope and platforms.** The choice of tasks determines which part of kernel development a benchmark measures. On NVIDIA GPUs, KernelBench starts from PyTorch reference modules, giving the candidate an executable specification for an operator or a sequence of operations [2]. Other GPU suites draw on workloads at different stages of deployment. SOL-ExecBench extracts operators from model implementations, Atrex-Bench samples shapes from production cluster traces, and FlashInfer-Bench draws on inference-serving workloads [3–5]. On TPUs, JAXBench combines operators from MaxText with tasks adapted from KernelBench [6]. On Ascend NPUs, CANN Bench specifies an operator once and tests each submitted implementation across a family of public and hidden cases [1]. This distinction matters for shape-dependent kernels: a tiling choice that works for one input shape must also handle other shapes covered by the same operator contract.

**Evaluation reliability and maintenance.** Hardened evaluators and exploit analyses examine hidden input distributions, static and dynamic checks, and submission isolation [3, 7–9]. Task refresh addresses a related maintenance problem: LiveCodeBench uses timestamped problems to support evaluation after training cutoffs [10], LiveBench refreshes questions [11], and community kernel leaderboards operate rolling competitions [12].

**Performance references.** Benchmarks use different reference points for speed. KernelBench measures speedup over PyTorch eager; JAXBench uses XLA and expert Pallas implementations; SOL-ExecBench uses analytical speed-of-light estimates; and Atrex-Bench combines roofline attainment with production time weights [2–4, 6]. Production-oriented benchmarks evaluate kernels in serving contexts or reintegrate them into serving engines [5, 13, 14].

Table 1 compares task provenance, scoring, held-out cases, anti-cheat mechanisms, performance references, and maintenance. For CANN Bench, the performance reference is a per-case analytical NPU limit, paired with a scoring baseline; season 2 adds versioned task rotation while preserving archived scoring rules.

### 1.4 Contributions

Building on this work, CANN Bench 2 addresses the continued evolution of Ascend kernel evaluation: it updates the task set and scoring rules while retaining per-case hardware anchors and the ability to recompute each season’s scores under its original rules. Season-1 results motivate these choices and are reported in §4. The report makes four contributions:

1. **The season-2 task set** (§2): 60 operators over five tiers (2/13/27/13/5), each with 20 public and 80 hidden cases (1,200 public / 6,000 total); 21 new operators tied to named 2026 model lines, including a five-operator L5 challenge tier and packed-FP4/MX and GGUF-Q4_0 kernel tasks—all under a content-addressed season manifest, with season 1 archived frozen and recomputable.

2. **Scoring v2** (§3): performance-dominant weights keyed to the task-set major version; the per-case score specified in two alternative forms (difference and logarithmic), both shipped in the evaluator; a redesigned, baseline-independent breakthrough reward min(THW/Tcand, 3), continuous at the limit; and a 120-point operator cap with the uncapped value preserved.

3. **Analytical anchors on three platforms** (§3): limits and baselines re-derived for every supported case–platform pair through a fingerprint-bound pipeline, with per-case provenance in the shipped metadata. Automated consistency checks are NPU-free; final-case NPU re-measurement remains outstanding.

4. **Campaign-scale runner engineering** (§3.5): a TaskUnit runner that schedules case batches across cards and per-card worker threads — measured 5.02× faster end-to-end on a 20-case two-card test, with kernel-time readings preserved to sub-percent mean deviation — plus device-failure cascade recovery, so a campaign survives the faults it meets.

**Table 1:** Positioning against the closest kernel-generation benchmarks (November 2026). Axes follow v1’s Table 1, extended with the performance anchor. “n/s” = not specified in the cited material.

| Benchmark (target HW)                                        | Golden provenance                                    | Scoring axes                                                  | Test-case generalization                        | Anti-reward-hacking                                      | Perf. anchor                                       | Maintenance                                            |
| ------------------------------------------------------------ | ---------------------------------------------------- | ------------------------------------------------------------- | ----------------------------------------------- | -------------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------ |
| KernelBench [2] (NVIDIA GPU)                                 | community PyTorch reference models                   | compile, correctness, speedup (fast_p)                        | public cases only                               | none; silent-dispatch exploits documented                | PyTorch eager                                      | static; third-party patches                            |
| KernelBench-Verified [8] (NVIDIA GPU)                        | hardened fork of KernelBench refs (97 L2)            | correctness (4 input distros), speed, peak memory             | hidden multi-distribution tests                 | post-hoc audit; 6 residual hacks found                   | PyTorch w/ TF32                                    | one-shot hardening                                     |
| SOL-ExecBench [3] (NVIDIA Blackwell)                         | 235 problems mined from 124 AI models                | correctness, SOL score                                        | harness-side held inputs                        | static + dynamic checks; 14.5% rejected                  | analytical speed-of-light (SOLAR)                  | static                                                 |
| Atrex-Bench [4] (NVIDIA GPU)                                 | production cluster traces (30 ops, 440 shapes total) | correctness, time-weighted roofline attainment                | trace-held shapes                               | PyTorch-fallback detection                               | roofline + production time weights                 | trace refresh possible                                 |
| FlashInfer-Bench [5] (NVIDIA GPU)                            | serving traces (vLLM, SGLang)                        | correctness, serving performance                              | leaderboard-side                                | n/s (engine re-integration)                              | FlashInfer library                                 | living; leaderboard + MLSys’26 contest                 |
| JAXBench [6] (TPU v6e)                                       | MaxText production ops + KernelBench ports           | correctness, speedup vs. XLA                                  | public                                          | n/s                                                      | XLA + 8 expert Pallas kernels                      | static                                                 |
| **CANN Bench S1** [1] (Ascend 910C, later +950PR/950DT)      | vendor-authoritative goldens in official CANN repo   | compile, ULP-regime accuracy, HAP perf (composite)            | 20 public + 80 hidden per op                    | harness defenses (isolation, clone pool, dtype identity) | analytical HAP limit + measured framework baseline | versioned in CANN repo; leaderboard; frozen 2026-10-17 |
| **CANN Bench S2** (this paper) (Ascend 910C / 950PR / 950DT) | vendor goldens + season manifest w/ per-file SHA-256 | compile, ULP accuracy, perf-dominant weights + all-pass bonus | 20 public + 80 hidden per op; seasonal rotation | anti-cheat V3 + submission contract + operator zeroing   | per-platform analytical HAP limit                  | seasonal rotation (§2.5)                               |

## 2 Benchmark and Dataset

Season 2 comprises **60 operators** over five difficulty levels (L1–L5 = 2/13/27/13/5), each with 20 public and 80 hidden cases: 1,200 public and 6,000 total cases. Supported cases are scored on the Ascend 910C, 950PR, and 950DT platforms (§2.4). Figure 1 summarizes the changes from season 1.

Three principles guide task construction. **(1) Authoritative, documented provenance:** every task is a self-contained mathematical contract whose lineage is stated in the task text; where a season-2 task derives from a published architecture, its `desc.md` cites the paper and, where available, a pinned commit of the official model code. Specifications are _spec-complete_ —all equations, decode rules, and constants are in the task text—so the kernel can be implemented from the supplied specification. **(2) Difficulty levels mapped to the execution model:** operators are grouped by how a kernel must use the NPU, from pure Vector-core work to coordinated vector–cube pipelines (§2.1). **(3) Case diversity:** each operator carries a structured 20-case public family varying shape, rank, dtype, value range, alignment, and attributes, plus an 80-case hidden split under the same coverage specification (§2.3). Task-set revisions and archives are described in §2.5.

### 2.1 The L1–L5 Difficulty Taxonomy

Season 2 extends v1’s four levels with a fifth, frontier tier (Table 2). No retained operator changes level, preserving its tier assignment; aggregate tier scores still depend on each season’s task population and scoring rules. All five L5 operators are fused cores from 2025–26 architectures (§2.2.1). The tier’s accuracy contracts are themselves demanding—strict fp32 chains, exact chunk-equivalence requirements, IEEE edge

**Table 2:** The season-2 level taxonomy (v1 Table 2 extended to L5). Counts are operators (cases in parentheses); every operator has 20 public + 80 hidden cases. The hardware profiles are typical of each tier. For example, `dynamic_ mx_quant` at L4 computes block scales and converts formats.

| Level             | Ops (cases) | Description                                                                                                                                                                | Hardware profile                                                   | Representative operators                                                                                                  |
| ----------------- | ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------- |
| L1 _Basic_        | 2 (40)      | Single-primitive elementwise kernels;<br>retained as calibration anchors                                                                                                   | Vector                                                             | `exp`, `swi_glu`                                                                                                          |
| L2 _Intermediate_ | 13 (260)    | Fused vector composites without<br>matrix contraction: normalization,<br>softmax, position embedding, index-<br>ing, preprocessing                                         | Vector                                                             | `rms_norm`,<br>`softmax`,<br>`apply_`<br>`rotary_pos_emb`,<br>`image_`<br>`resize_normalize`                              |
| L3 _Advanced_     | 27 (540)    | Matrix<br>contractions<br>combined<br>with vector work:<br>convolutions,<br>grouped/quantized<br>matmul,<br>sort/select, layout, MoE routing                               | Vector + Cube                                                      | `conv_2d`,<br>`grouped_matmul`,<br>`q4_0_dequant_matmul`,<br>`moe_`<br>`gating_top_k_softmax`,<br>`unique`                |
| L4 _Complex_      | 13 (260)    | Production-grade fused pipelines<br>requiring coordinated vector–cube<br>dataflow within one kernel                                                                        | Vector + Cube,<br>pipelined                                        | `sparse_flash_attention`,<br>`mla`,`selective_scan`,`linear_`<br>`cross_entropy`,<br>`dynamic_mx_`<br>`quant`             |
| L5 _Challenge_    | 5 (100)     | Frontier fused cores with serial state<br>carried across chunks or instructions,<br>data-dependent control flow; serial<br>implementations expose limited par-<br>allelism | Vector + Cube<br>+ scalar control;<br>on-chip state res-<br>idency | `compressed_sparse_`<br>`attention_core`,<br>`kimi_`<br>`delta_attention`,<br>`lact_ttt_`<br>`chunk`, `tensor_program_vm` |
| Total             | 60 (1,200)  |                                                                                                                                                                            |                                                                    |                                                                                                                           |

semantics—but its design weight is performance: the task texts supply the full mathematics, including the parallelizable dual forms, so a direct transcription can be made correct, yet it serializes over tokens, chunks, or instructions and anchors near the baseline. Approaching _T_ HW requires restructuring the computation— chunked recurrences as stacked matmuls, persistent on-chip interpretation, pipelined phases—which is exactly the engineering the tier is designed to elicit.

**Why the distribution shifted.** Season 1 allocated 8/16/21/8 operators to L1–L4; season 2 allocates 2/13/27/13/5. The top twenty season-1 910C solutions passed all L1 and L2 public accuracy cases (§4.2), motivating a smaller allocation to basic tasks. This observation concerns correctness among leading solutions, not saturation of their performance. Six of the eight L1 operators were retired (Fig. 1), with `exp` and `swi_ glu` retained as smoke-test anchors. The new allocation emphasizes fused and frontier tasks: the 21 new operators distribute 1/8/7/5 over L2/L3/L4/L5, doubling the L4+L5 share of the suite from 15% to 30%, while L3 remains the mode (45% of operators), keeping the center of mass on mixed vector–cube work.

### 2.2 What Is New in the Season-2 Task Set

Table 3 lists all 21 new operators. As a group they are the clearest statement of what the season is _about_; we discuss them as five thematic clusters, then present the L5 tier operator by operator.

**The quantization line.** Season 1 ended with low-precision support on the roadmap; season 2 ships it as a graded ladder. The carried int8 path (`dynamic_quant`, `add_rms_norm_dynamic_quant`, `dequant_swiglu_quant`, `quant_matmul`, `weight_quant_batch_matmul`, `grouped_matmul_swiglu_quant`) covers per-tensor and per-channel int8 fused into normalization, activation, and matmul. Two new rungs reach the format frontier: `q4_0_dequant_matmul` brings _sub-byte weights_ in the GGUF Q4_0 block layout fused with the consuming matmul, and `dynamic_mx_quant` implements the OCP Microscaling standard—per-block E8M0 shared exponents cast to FP8 (E4M3FN/E5M2) or packed FP4 (E2M1/E1M2), including the spec’s zero-block and exponent-overflow edge semantics. `dynamic_mx_quant` is supported on the 950 targets in this suite; `q4_0_dequant_matmul` supports all three targets (§2.4).

**The MoE and hyper-connection line.** The carried `moe_gating_top_k_softmax` and `moe_re_routing` cover MoE routing; new this season, `mhc_post_grad` adds the _training_ side of the hyper-connection stacks

**Table 3:** The 21 operators new in season 2. Category labels are the `proto.yaml` taxonomy; provenance is as disclosed by each task’s `desc.md`. Ops marked _†_ are supported only on the Ascend 950 platforms (§2.4).

| Operator                                              | Lv  | Category    | What it computes                                                                                                                                            | Provenance / notable formats                                                 |
| ----------------------------------------------------- | --- | ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| `image_resize_normalize`                              | L2  | Fused       | Bilinear resize of NCHW images to a fixed size, fused with per-channel normalization                                                                        | Vision preprocessing; subsumes retired `resize_bilinear`                     |
| `aggregate_hidden`                                    | L3  | Conv        | Grouped causal 1-D convolution over tokens (window 3) with optional mask                                                                                    | Mamba/SSM hidden-state aggregation [15]                                      |
| `aggregate_hidden_grad`                               | L3  | Conv        | Backward of the above: input and weight gradients                                                                                                           | training counterpart                                                         |
| `categorical_embedding_bag`                           | L3  | Index       | Embedding lookup with sum/mean bag pooling, `padding_idx`, optional per-feature bias                                                                        | Tabular / recommender feature path                                           |
| `embedding_hash_table_lookup_or_insert`<sup>_†_</sup> | L3  | HashTable   | Direct-mapped hash lookup-or-insert with deterministic first-insert-wins and bit-exact key-derived init vectors                                             | Online recommender embeddings; int32/int64 keys                              |
| `kv_cache_append`                                     | L3  | Transform   | Scatter of per-step K/V tokens into a paged KV cache via `slot_mapping`, duplicates resolved in token order                                                 | Paged-attention serving                                                      |
| `mhc_post_grad`                                       | L3  | Attention   | Backward of manifold-constrained hyper-connection post-combination: four gradients via batched matmuls and reductions                                       | Hyper-connection MoE stacks [16]                                             |
| `q4_0_dequant_matmul`                                 | L3  | Contraction | GGUF Q4_0 block dequantization (int4 codes packed two-per-`uint8`, FP16 block scales) fused with matmul                                                     | GGUF inference [17]; **int4** weights                                        |
| `scatter_block_update`                                | L3  | IndexGather | In-place row scatter into a (_bn, bs, D_) buffer addressed by 2-D indices; untouched rows carry no traffic obligation                                       | Paged-cache block update                                                     |
| `attention_residual`                                  | L4  | Fused       | Depth-axis attention replacing the additive residual: RMSNorm _→_ pseudo-query scoring _→_ softmax over the block axis _→_ weighted sum with gated mix      | Block Attention Residuals (Kimi/Moonshot) [18]; bf16/fp16 only               |
| `dynamic_mx_quant`<sup>_†_</sup>                      | L4  | Quant       | Dynamic OCP Microscaling quantization: per-block (32–1024) E8M0 shared scales, cast to FP8 or FP4 with three rounding modes                                 | OCP MX [19]; **FP8 E4M3FN/E5M2, FP4 E2M1/E1M2 packed two-per-`uint8`, E8M0** |
| `fft_conv`                                            | L4  | Fused       | Causal global convolution per channel via zero-padded length-2_L_ real FFT, frequency-domain product, inverse FFT, and residual gate                        | Hyena / long-conv LMs [20]; fp32 only; no native FFT primitive on the NPU    |
| `flash_attention_score_grad_enhance`                  | L4  | Fused       | FlashAttention backward (_dq, dk, dv_) with TND/BSND ragged layouts, rope-concatenated inputs, and forward softmax statistics                               | LLM training; MLA nope/rope split structure                                  |
| `fused_causal_conv1d`                                 | L4  | Conv        | Causal conv1d fused with prefix-cache (APC) reuse, speculative-decoding token acceptance, in-place state update, residual and SiLU                          | Mamba-style serving stacks [15]                                              |
| `linear_cross_entropy`                                | L4  | Fused       | LM-head projection fused with online-softmax cross-entropy; the _T ×V_ logits never leave the chip (vocabularies 128k–152k)                                 | Fused linear CE as in Liger-Kernel-class training kernels [21]               |
| `selective_scan`                                      | L4  | Fused       | Mamba S6 core: input-dependent discretization, first-order time recurrence, state contraction, skip connection, SiLU gate                                   | Mamba / S6 [15]                                                              |
| `compressed_sparse_attention_core`                    | L5  | Fused       | Joint sink-augmented softmax over compressed-KV sparse entries and a 128-token sliding window sharing one denominator                                       | DeepSeek-V4 CSA core [22]; pinned official-kernel commit                     |
| `kimi_delta_attention`                                | L5  | Fused       | Gated delta-rule state recurrence with per-channel log-decay gates and rank-1 updates; emits sequence and final state                                       | Kimi Delta Attention / Kimi Linear [23]                                      |
| `lact_ttt_chunk`                                      | L5  | Fused       | Large-chunk test-time-training layer: SwiGLU-MLP fast weights, closed-form per-chunk gradient step, optional Muon orthogonalization, row-L2 renormalization | LaCT [24]; TTT [25]; Muon [26]                                               |
| `sparse_lightning_indexer_grad_kl_loss_enhance`       | L5  | Fused       | Training backward of a lightning-indexer scoring branch fused with KL distillation loss against the true attention distribution over top-_k_ keys           | Indexer distillation for sparse attention (see §2.2.1)                       |
| `tensor_program_vm`                                   | L5  | Fused       | On-chip tensor-program interpreter: an 8-instruction saturating vector ISA executed over an _R×W_ register file with true inter-instruction dependencies    | Megakernel runtimes [27–29]                                                  |

used by recent MoE architectures [16], and `aggregate_hidden` / `aggregate_hidden_grad` add grouped causal token mixing and its backward. With the carried `grouped_matmul`, the suite now exercises the MoE data path from routing through expert compute to backward.

**The attention line.** The carried L4 attention block (`gqa`, `mla`, `mla_prolog`, `sparse_flash_attention`) is extended in three directions. _Backward_: `flash_attention_score_grad_enhance`, a full FlashAttention backward with ragged TND/BSND layouts and reuse of forward softmax statistics. _Architecture_: `attention_residual` replaces the additive residual itself with a depth-axis attention aggregation [18]. _Frontier_: three of the five L5 operators are attention cores (§2.2.1), so the line now spans L4 production kernels to L5 research cores.

**The state-space and recurrent line.** Season 2 treats linear-complexity sequence mixing as a first-class workload family. `selective_scan` is the Mamba S6 core [15], whose first-order recurrence admits chunked or prefix scans—the central scheduling decision a kernel must make; `fused_causal_conv1d` is the serving-grade companion with prefix-cache reuse and in-place state updates; `fft_conv` covers the long-convolution branch [20], where the absence of a native FFT primitive makes the core computation itself, not merely the fusion, the challenge. At L5, `kimi_delta_attention` and `lact_ttt_chunk` extend recurrence to matrix-valued and fast-weight-network state.

**The embedding, hash, and data-path line.** Serving stacks spend real time outside matmuls. `kv_cache_append` and `scatter_block_update` are the paged-KV write paths of modern inference engines; `categorical_embedding_bag` and `embedding_hash_table_lookup_or_insert` cover recommender-style embedding access, the latter with a fully deterministic hash-table contract that makes a traditionally racy operation exactly scoreable. The carried `engram_gate_fusion` (DeepSeek Engram gating [30]) stays in this family; `image_resize_normalize` replaces the retired `resize_bilinear` with the fused preprocessing kernel actually used in vision pipelines.

#### 2.2.1 The L5 Tier: Five Frontier Cores

Each L5 task isolates the _core_ subgraph of a named 2025–26 architecture—boundaries, exclusions, and legal input domains are spelled out in the task text—and each is built so that the gap between a correct kernel and a fast one is the object of measurement.

`compressed_sparse_attention_core`. The core attention of DeepSeek-V4-style Compressed Sparse Attention [22]: per query, entries from two KV time domains—a compressed-KV cache (ratio _r_ =4, validity-masked block indices) and a 128-token raw sliding window—enter _one_ sink-augmented softmax with a shared denominator. The difficulty is marrying irregular, data-dependent gathers over two differently-shaped caches with dense QK/AV contractions under one stable normalization; contexts reach 32k, and the task text pins a commit of the official inference kernel.

`kimi_delta_attention`. The Kimi Linear delta-rule recurrence [23]: per (batch, head) a matrix state $H_t \in \mathbb{R}^{D_k \times D_v}$ evolves as $\bar{H}_t = \mathrm{diag}(e^{g_t}) H_{t-1}$, $r_t = v_t - k_t^\top \bar{H}_t$, $H_t = \bar{H}_t + \beta_t k_t r_t^\top$; the output sequence and the fp32 final state are both scored, and any blocked evaluation must be exactly equivalent to one serial pass. The naive token-serial loop is correct; competitive kernels must reorganize the recurrence into chunk-parallel matrix form while preserving per-token gating semantics.

`lact_ttt_chunk`. The forward of a LaCT test-time-training layer [24]: a SwiGLU-MLP fast-weight network answers queries and is updated once per multi-thousand-token chunk by a closed-form gradient step, optionally passed through Muon [26], following the TTT line [25]. The precision contract is strict—fast weights, gradient chain, and Muon must stay fp32; the task authors measured a four-order-of-magnitude error blowup with bf16 operands—and the performance wall is the serial inter-chunk dependency, which competitive kernels pipeline against the dual-form organization of each chunk as stacked large matmuls.

`sparse_lightning_indexer_grad_kl_loss_enhance`. The training backward of a lightning-indexer scoring branch fused with its KL distillation loss: the target distribution is the real attention restricted to the top-_k_ selected keys, the predicted distribution comes from the indexer scores, and the kernel emits _dQ_ idx, _dK_ idx, _dW_, and the scalar loss in one pass over ragged TND/BSND batches. The contract pins the delicate parts (_ε_-clamped KL and its exact derivative, ReLU subgradient at zero, index semantics), and scatter-accumulation across variable-length segments fights the cube pipeline. The lineage is the lightning-indexer distillation path of recent sparse-attention training recipes [31].

`tensor_program_vm`. The input is not a tensor workload but a _program_: _P ≤_ 4096 instructions of a fully specified 8-op ISA, executed strictly in order over _R ≤_ 64 vector registers with saturating arithmetic and true inter-instruction dependencies; the output is the final register file. One kernel launch per instruction is correct; the efficient solution is a _persistent on-chip interpreter_—program read from global memory once, register file resident on chip, scalar unit decoding while the vector units execute. This abstracts the core mechanism of megakernel inference runtimes [27, 28], with ancestry in persistent-threads GPU programming [29]—the suite’s purest test of data-dependent control flow on an NPU.

**Retired operators.** Figure 1 lists the 14 retired operators by their original level. Some coverage moves into fused tasks; for example, `image_resize_normalize` subsumes `resize_bilinear`. Retired task specifications remain in the season-1 archive (§2.5).

### 2.3 Case Design, Splits, and Specification Format

Every operator ships 20 public cases (ids 1–20) and 80 hidden cases (ids 21–100). The public family follows four coverage axes—the fixed v1 _value-range taxonomy_ (symmetric/asymmetric/boundary/special-value ranges, each case tagged); _size regimes_ spanning 4 to 6.8 × 10<sup>8</sup> total input elements, with L4 shifted toward large production shapes and L5 deliberately small-to-mid (bounded cores where scheduling, not volume, dominates); _dimensionality_ from 1D to 5D; and _alignment stress_, with non-512 B-aligned innermost extents on 56% of primary input tensors suite-wide (the fused L4 tier intentionally skews aligned, as production attention/matmul shapes are)—closed by per-operator uniqueness constraints on element count, attributes, and value range. Three season-2 refinements: the frontier task sets annotate every public case with an explicit design purpose (hotspot, shape, tail, dtype, attribute, boundary, throughput) under a stated quota, with hotspot cases pinning representative configurations of the source model; an October-2026 rebalancing pass resized a handful of public cases so local iteration stays cheap while hidden cases retain the heavy regimes; and a suite-wide input-generation revision made structured index inputs fully deterministic—shared `get_input` constructors rewrite raw random indices into legal, causal, unique structures, identical for golden, candidate, and oracle, and excluded from timing.

Each task ships the same four artifact classes as v1: `desc.md` (the mathematical contract, interface, legal domain, and accuracy standard; new-operator texts add evaluation boundaries, provenance links, and, for L5, the parallelizable reference forms); `proto.yaml` (machine-readable schema, attributes, dtype support); the case tables (`cases.yaml` + `cases.csv`), which unlike v1 no longer embed timing anchors—all anchors moved to per-platform metadata files, decoupling case identity from platform numbers; and `golden.py`, the PyTorch reference, now with a standardized entry triple (plain golden, an fp64-preserving `_oracle` hook, and a same-precision `_bench` reference for the checker’s native error floor). The release’s `public_adjustments` record documents specification changes. Season-1 submissions exposed ambiguities in ArgMax and TopK tie-breaking, Unique ordering, Transpose layouts, and LSTM state. The November-2026 task descriptions clarify these contracts independently of the reference implementation and without changing the precision standard. Such clarifications are recorded as public, versioned amendments (§2.5).

### 2.4 Platforms and Metadata

Season 2 scores against the same three Ascend targets on which season 1 operated: **910C**, **950PR**, and **950DT**. For every supported case on every platform, a metadata file publishes the theoretical hardware bound $T_{\text{HW}}$ and the scoring baseline $T_{\text{baseline}}$ derived from it (§3), plus a model-derived bottleneck label, a confidence flag, and provenance fields: 1,160 + 1,200 + 1,200 = 3,560 anchored case–platform entries over the public split, and 17,800 over the full 6,000-case bundle.

Coverage is intentionally not uniform: `dynamic_mx_quant` and `embedding_hash_table_lookup_or_insert` depend on 950-class features and have no 910C entries, so 910C scores 58 operators / 1,160 public cases while 950PR and 950DT score all 60 / 1,200. The manifest encodes this as a machine-readable exclusion list with an explicit policy: unsupported tasks leave pass-rate and score denominators (no fabricated baselines), and the v1-era cross-platform metadata fallback is banned (`same_platform_only`).

### 2.5 Seasonal Rotation, Versioning, and Archives

Seasonal changes require explicit task identities and scoring versions to keep results auditable and recomputable. The season-2 operator list was settled in the public issue tracker—39 re-audited season-1 operators and 21 additions—and the task tree was aligned to it in a reviewed merge. Three mechanisms preserve the released specifications and their results.

_Content-addressed releases._ A `suite_manifest.json` at the task-set root records the suite identifier (`season2`), task-set version (`2.0.0`), the source commit that fixed the operator list, and, for every operator, a SHA-256 digest of each of the four task artifacts under an explicit normalization policy—a task is identified by content, not by path or date. Input-generation semantics are pinned by a `case_revision` and an `input_generation_revision`; any change to them invalidates cached inputs, so results are comparable only within a revision. Scoring weights are likewise data of the task set, not evaluator configuration: the engine selects the weight profile by the bundle’s major version, and refuses to score without an attributable profile source (§3.4).

_Frozen archives._ When a season closes its task tree is archived in place, not overwritten: the October-19 repository flip moved the complete season-1 tree to `archives/season1/` with its public metadata, and the season-2 manifest records the archived season’s final commit. Replaying a historical result requires the original evaluator, tasks, anchors and scoring inputs. Aggregate scores across seasons use different task sets, baselines and weights. The retained conventions include the four-artifact format, the accuracy standard (extended additively, never retightened retroactively), the normal-region per-case score, and the submission interface; no kept operator changes level.

_Hidden splits as protocol objects._ The 80 hidden cases per operator are versioned under the same revisions as the public ones, carry anchors in the internal timing bundle, and are themselves subject to adversarial review—during season-2 preparation, the generated hidden sets of five new operators were found degenerate and replaced with task-author sets before release. Rotation completes the defense: whatever leaks slowly from a hidden distribution over a season’s submissions is retired with the season.

### 2.6 Dataset Statistics

Figure 2 gives four views of the public split. _Categories:_ FusedComposite dominates with 23 of 60 operators and owns the top of the suite—11 of 13 L4 and all five L5 operators; contraction and convolution account for 11, nearly all at L3; the composition has tilted from primitive categories toward fused pipelines. _Dtypes:_ bf16 is now the suite’s dominant floating-point type (1,271 of _∼_ 3 _,_ 900 input tensors, ahead of fp16’s 1,008 and fp32’s 975; fp16 led in season 1), concentrated where the new tasks live—bf16 is the primary compute dtype of 45% of L4 and 47% of L5 cases. The new low-precision formats enter as _output and packed storage_ formats: FP8 E4M3FN/E5M2, packed FP4 E2M1/E1M2, and E8M0 scales via `dynamic_mx_quant` , int4 via `q4_0_ dequant_matmul` ’s weight blocks; frontier-format coverage claims should be read at that scope, and v1’s HiF8 roadmap item does _not_ appear in season 2. _Sizes and attributes:_ public case sizes span 4 to 6 _._ 8 _×_ 10<sup>8</sup> elements; L3 stretches across eight orders of magnitude to probe both latency floors and bandwidth saturation, while operators average 8 distinct attribute configurations and 18 distinct shape sets across their 20 public cases.

## 3 Evaluation

CANN Bench 2 retains the three-axis contract of season 1 — compilation, functional correctness, and performance, combined into a per-operator composite — and revises each axis in the light of a season of field use. Table 4 summarizes the changes: the performance axis now dominates the composite, the per-case score

**Figure 2:** Season-2 dataset overview. (a) Operator count per difficulty level. (b) Operation-category distribution stacked by level. (c) Primary compute dtype per case and level. (d) Case sizes (total input elements, log scale) per level.

|                                 | **Season 1**                 | **Season 2**                                                                    |
| ------------------------------- | ---------------------------- | ------------------------------------------------------------------------------- |
| Weights (_wc, wf, wp, wb_)      | (0.20, 0.30, 0.50, −)        | (0.05, 0.20, 0.70, 0.05)                                                        |
| Compilation term                | operator-level _δ_pass       | case-granular compile/runtime pass rate                                         |
| All-pass bonus                  | —                            | _wb · δ_all_·_100, _δ_all = <sup></sup><br>_i _<sup>*δ_acc</sup><sup>*,i_</sup> |
| Per-case score, _T_cand _≥T_HW  | Eq. (2)                      | Eq. (2) (default) and Eq. (3)                                                   |
| Per-case score, _T_cand _< T_HW | formula poles; cap 10        | min(_T_HW_/T_cand_,_ 3), monotone, baseline-free                                |
| Operator score cap              | none                         | 120 (uncapped value preserved)                                                  |
| Baseline _T_baseline            | measured framework reference | min(max(3_T_HW_, τ_floor)_, T_prac) (§3.3)                                      |
| Weight selection                | fixed                        | by task-set major version (profile “1”/“2”)                                     |

**Table 4:** Scoring: season 1 versus season 2. Profile “1” records the original season-1 weights.

is specified in two alternative forms, the sub-limit region is redesigned, and the baseline is derived from the hardware anchor itself.

### 3.1 Functional-Correctness Standard

The correctness gate carries over from season 1 unchanged in substance: per-tensor mean and max relative error against an FP64-upcast CPU Golden, with per-dtype thresholds anchored to mantissa width, a three-region verdict (normal, small-value, cancellation) that switches to absolute-error counts ratioed against a same-precision CPU run in the two numerically unstable regions, special-value matching for ±∞/NaN, strict `torch.Tensor` type identity, and fresh-input second-trial verification. The per-dtype threshold tables appear in Appendix A.

Season 2 exercises the standard harder and extends its edges in three ways. First, the task set now actually reaches the low-precision rows: the dynamic MX quantization operator emits FP8 (E4M3/E5M2) and packed FP4 (E2M1/E1M2) outputs with E8M0 shared scales, and the GGUF-style `q4_0` path exercises 4-bit block-quantized weights; integer and quantized outputs remain exact-match by default. Second, the evaluator now _enforces output dtype contracts_: a kernel that returns a plausible tensor at the wrong precision — a classic accidental (or convenient) upcast — fails the gate rather than passing through a lenient comparison. Third, the FP4 task reference stores two codes per byte. The development checker compares packed bytes for exact equality, including when the candidate returns a native packed FP4 tensor (Appendix A).

### 3.2 Hardware Anchor: $T_{\text{HW}}$ on Three Platforms

Season 2 derives anchors for each supported case on the three Ascend targets — 910C, 950PR, and 950DT — with all anchors re-derived for the new task set. The model and generator sources and shipped metadata are hash-bound into a provenance manifest; an NPU-free CI workflow re-derives and checks the bundle on every change. These are theoretical quantities. NPU re-measurement on the final case set remains outstanding, so the automated checks establish consistency of the generated bundle, not hardware validation of the final cases. The measurement tooling ships with the harness.

The anchor retains the season-1 six-unit decomposition. For concurrently operating execution units $K = \{\text{cube}, \text{vector}, \text{mte1}, \text{mte2}, \text{mte3}, \text{fixp}\}$,

$$T_{\text{HW}} = \min_{\delta} \max_{k \in K} t_k(\delta)$$

over a structured implementation-choice space $\delta$ respecting on-chip buffer constraints. The unit peak parameters are instantiated per platform: the 910C model is the current A3-generation part; the 950PR model adds the generation's native FP8/MXFP4 cube paths, with its HBM bandwidth set by a measured calibration; the 950DT model is identical to 950PR except for a higher HBM bandwidth that is _nominal_, not independently measured, and the generator enforces $T_{\text{HW}}^{950DT} \le T_{\text{HW}}^{950PR}$ per case. Taking the maximum assumes overlap among the modeled units. The estimate depends on the legal implementation paths represented in the model and their assumed peak rates. A faster measured kernel is grounds for reviewing these assumptions, including the bandwidth used for memory-bound cases.

### 3.3 Baseline Policy

Season 1 graded candidates between a _measured_ framework reference _T_ baseline and the analytical limit _T_ HW. A season of operation exposed the structural costs of measured references: they drift with framework and driver versions; several new operators have no sensible out-of-the-box framework reference at case scale (packed-FP4 quantizers, hash-table insertion, megakernel-style fused pipelines), so a measured-baseline rule would silently gerrymander the task set toward what the framework happens to implement; and on hundreds of season-1 cases the measured reference collapsed onto the hardware limit, leaving a zero-width scoring interval. The season-2 design specifies a target baseline:

$$T_{\text{baseline}} = \min\left(\max\left(3\,T_{\text{HW}}, \tau_{\text{floor}}\right), T_{\text{prac}}\right), \tag{1}$$

Here _T_ prac is a vetted practical reference time for the same case and device. When available it caps the baseline, even if it lies below _τ_ floor. In the absence of such a reference the uncapped target is max(3 _T_ HW _, τ_ floor). Scoring uses the stored baseline for the versioned case. The two calibration points below require _T_ baseline _> T_ HW _>_ 0, which Eq. (1) alone cannot ensure. We checked the stored values in the public metadata at revision `6b0bda1` : all 1,160 supported case records on 910C and all 1,200 on each 950 target satisfied this inequality. This check concerns the ordering of the recorded times. Final-case hardware calibration remains outstanding.

### 3.4 Per-Case Performance Score and Composite

**Two forms of the per-case score (** _T_ cand _≥ T_ HW **).** The default difference score retains the season-1 formula in this region:

$$\text{score}_i = \frac{T_{\text{baseline}} - T_{\text{HW}}}{(T_{\text{cand}} - T_{\text{HW}}) + (T_{\text{baseline}} - T_{\text{HW}})}. \tag{2}$$

The _log form_ replaces each time difference with a log-ratio:

$$\text{score}_i = \frac{\lg(T_{\text{baseline}}/T_{\text{HW}})}{\lg(T_{\text{cand}}/T_{\text{HW}}) + \lg(T_{\text{baseline}}/T_{\text{HW}})}. \tag{3}$$

**Figure 3:** The season-2 per-case score (left): the difference form Eq. (2) (solid) and the log form Eq. (3) (dashed) over _T_ cand _/T_ HW, joined continuously at ( _T_ HW _,_ 1) to the shared breakthrough branch min( _T_ HW _/T_ cand _,_ 3) with its cap plateau. Right: the legacy season-1 behavior in the breakthrough region — a baseline-dependent pole made small breakthroughs explode and larger ones undefined; the season-2 branch removes the pathology for both forms.

For _T_ baseline _> T_ HW _>_ 0, both functions assign a score of 1 at _T_ cand = _T_ HW and 0.5 at _T_ cand = _T_ baseline. Both decrease strictly with runtime in this region (Fig. 3). The difference score uses the excess time above the anchor. The log score decays more slowly at long runtimes: for _T_ baseline = 3 _T_ HW, reducing _T_ cand from 1000 _T_ HW to 100 _T_ HW raises the log score from 0.137 to 0.193 and the difference score from 0.002 to 0.020. At very long runtimes the log score is more sensitive to multiplicative speedups. The leaderboard uses the difference score. Either function can be selected with `CANN_BENCH_PERF_METRIC` . Their shared calibration points do not imply identical aggregate rankings.

**Breakthrough region (** _T_ cand _< T_ HW **).** Season 1 let Eq. (2) run past the limit, capped per case at 10. Operation exposed a defect: below _T_ HW, _both_ forms have baseline-dependent poles (the difference form at 2 _T_ HW _− T_ baseline, the log form at _T_ HW<sup>2</sup><sup>_/T_baseline),sowhen</sup><sup>_T_baselinesitsnearthelimitasmallbreakthrough</sup> explodes the score while a larger one falls past the pole into an undefined value scored as zero — neither monotone nor comparable across cases. Season 2 replaces the region wholesale for both forms: for _T_ cand _< T_ HW,

$$\text{score}_i = \min\left(T_{\text{HW}}/T_{\text{cand}}, c\right), \quad c = 3, \tag{4}$$

continuous at the anchor for valid baselines, constant at 3 for 0 _< T_ cand _≤ T_ HW _/_ 3, non-increasing over all positive runtimes, and independent of _T_ baseline — there is no longer any baseline position a submission could exploit in this region. The cap was tightened from 10 to 3 on an explicit argument: since a regular case contributes at most 1, _c_ bounds how far one case can outweigh the rest of an operator, and a candidate beating the analytical limit by more than a small factor is, on the benchmark’s own physical reasoning, far more likely to indicate an anchor defect than an innovation — such cases are flagged for attribution review rather than farmed for score.

**Composite.** The per-operator composite generalizes season 1’s form with a fourth signal:

$$\text{EachOperatorScore} = \left[ w_c \frac{N_{\text{cr}}}{N} + w_b \delta_{\text{all}} + \frac{\sum_{i \in \text{cases}} \delta_{\text{acc},i} \left(w_f + w_p \cdot \text{score}_i\right)}{N} \right] \cdot 100, \tag{5}$$

where _N_ cr counts cases passing compile-and-run (the compilation axis is now case-granular: a kernel that compiles but crashes on some cases forfeits that fraction of _wc_ ), and _δ_ all =<sup></sup> _i_<sup>_δ_acc</sup><sup>_,i_paysthebonusonlyfor</sup> a clean sweep of all _N_ cases — unexecuted cases count as failures, and anti-cheat zeroing clears the bonus along with everything else. Weights come in versioned profiles bound to the task-set major version: profile “2” ( _wc, wf , wp, wb_ ) = (0 _._ 05 _,_ 0 _._ 20 _,_ 0 _._ 70 _,_ 0 _._ 05) for season-2 bundles, profile “1” (0 _._ 20 _,_ 0 _._ 30 _,_ 0 _._ 50 _,_ 0) recording the season-1 weights; the evaluator refuses to score without an explicit profile source, so the scale in force is always attributable.<sup>1</sup> Because Eq. (4) admits per-case scores up to 3, the operator total may exceed the nominal 100; it is capped at 120, with the uncapped value exported alongside ( `total_score_uncapped` ) so capping never destroys information.

For a nonempty operator result, the scorer takes _N_ as the larger of the declared case count and the number of returned case records. An empty operator receives zero. A candidate runtime failure costs the compile-and-run credit for that case and earns no accuracy or performance credit. For example, if all 20 public cases compile, run and pass accuracy at their respective baselines, each per-case performance score is 0.5. The operator earns 100(0 _._ 05 + 0 _._ 20 + 0 _._ 70 _×_ 0 _._ 5 + 0 _._ 05) = 65 points. A solution aggregates a participant’s best per-operator submissions on one device. The frozen season-1 API reports public and hidden scores separately (§4.2).

**Why the weights moved.** The rebalance is motivated by the season-1 evidence summarized in §1.1 and reported in §4.2: leading 910C solutions pass all L1/L2 public accuracy cases, but even the best solution remains 4 _._ 2 _×_ above the analytical time bound in geometric mean. This supports placing more weight on performance while retaining correctness requirements; it does not show that correctness is solved across all tasks or participants. Accuracy retains a 0 _._ 20 share paid per passing case, and a further 0 _._ 05 all-pass bonus rewards complete coverage. The L5 tier applies the same design emphasis to more demanding tasks: accuracy remains a gate, while the measurement target is performance (§2.2.1).

### 3.5 Runner Throughput and Reliability

Season 1 evaluated one case at a time, on one card, in one thread. A season of campaign-scale operation made the cost of that simplicity concrete: an average case costs several seconds end-to-end — warmup, timed runs, and profiler parsing included — so a full sweep at benchmark scale occupies an NPU host for hours, and a single device fault near the end of a run used to forfeit it. The season-2 runner restructures execution around _TaskUnits_: self-contained case batches dispatched by a process-pool scheduler across cards and per-card worker threads, with one build per submission reused across all cases and both phases (Fig. 4).

In the runner study, processing 20 cases took 135.94 s with one worker on one Ascend910_9362 card and 27.10 s with two workers on each of two cards (5.02× end-to-end speedup). Four workers per card took 37.72 s on the same workload. Each kernel timing was the median of five iterations following three warmups.

A separate timing comparison used ten Sigmoid and ten Exp cases. Relative to the single-worker kernel time for each case, the mean absolute percentage deviation was 0.23% with four workers on one card and 0.48% with two workers per card across two cards. In both comparisons the median deviation was zero at the reported precision and the maximum was 4.63%. These measurements describe the two sampled elementwise operators. The per-case timings are tabulated in the runner study (`docs/design/multi_card_parallel_analysis.md`).

Reliability hardening follows the same TaskUnit granularity. When a device fails mid-campaign, the affected TaskUnit is retried on a healthy card; unhealthy workers are stopped before their failures cascade; a case that fails repeatedly is excluded and counted rather than retried indefinitely; partial results are recovered instead of discarded; and logical-to-physical device mapping under `ASCEND_RT_VISIBLE_DEVICES` keeps scheduling correct on shared hosts. Two further measures trade storage for repeated work: an opt-in `safetensors` cache for generated inputs and CPU golden references, and bounded reuse of warm PyPTO workers and JIT state. Measurement-hygiene fixes land in the same release line: stream synchronization ordered before profiler teardown, deterministic seeding, and NPU idle detection ahead of a measurement run. None of this relaxes the isolation story of §3.6: candidates still execute in isolated subprocesses, and the anti-cheat rail applies unchanged under parallel scheduling.

### 3.6 Reward Hacking: From Defenses to a Contract

Season 1 shipped structural defenses — subprocess isolation, clone-pool input rotation, strict tensor type identity, opt-in fresh-input double trials — against the concurrency, state-caching, and environment exploit classes. Figure 4 places the season-2 defenses in the evaluation pipeline. Season-1 submissions exposed dispatch bypasses, cached outputs, and underspecified submission behavior. The resulting defenses and rules, grouped here as V3, address those observed failure modes:

1. **Dispatch-layer guards** (June 2026): interception of CPU offload and of answering tasks via C++ builtin operators — early submissions discovered that several tasks could be “solved” by dispatching to the vendor’s own built-in kernels.

2. **Whole-tree builtin disable + self-contained harness** (July 2026): rather than maintaining a blocklist, the evaluator disables the entire builtin kernel tree and supplies its own custom warmup and cache-clean kernels, so the harness no longer depends on anything a submission could impersonate; perf-phase _input address rotation_ defeats `data_ptr()`-keyed caching.

3. **A formal submission contract** (November 2026): the published submission rules (`docs/guide/submission_rules.md`) convert heuristics into quantitative, reviewable terms — at most one host↔device copy per operator call and only for metadata; no tensor-API pre/post-processing outside the kernel; no empty or no-op kernels posing as compute; no caching keyed on input addresses; no monkey-patching of timing, synchronization, or profiling APIs; no impersonating harness helper kernels; and the accuracy and performance phases must execute _identical semantics_. Within the kernel, Ascend C native APIs and intrinsics are explicitly allowed: they compile into the submitted kernel, which is the capability under evaluation. The contract states that passing automated checks does not imply compliance — manual review remains supreme, and scores can be voided retroactively.

Measurement-side provenance now records the guard configuration, and the published hardware measurements run correctness double-trials unconditionally — season 1’s opt-in hardening is season 2’s default for anything the project publishes. Scoring integrates the defenses: a suspected CPU-fallback case zeroes the entire operator including the bonus (`zeroed_by_no_npu_perf`), and any score _i >_ 1 case enters attribution review before it is allowed to stand.

> 1The normative sources for the weights are the benchmark specification and the evaluator source (`score_weights.py`); summary copies elsewhere in the repository may lag a release.

**Figure 4:** The season-2 evaluation harness. One build per submission; a multi-card TaskUnit pool with device-failure cascade recovery; accuracy and performance phases under the anti-cheat rail; scoring under the versioned weight profile with caps and zeroing semantics.

**Table 5:** Season 1 in public view. All rows are from public announcements or public repository history.

| Date (2026) | Event                                                               |
| ----------- | ------------------------------------------------------------------- |
| May         | evaluation stack open-sourced (`gitcode.com/cann/cann-bench`)       |
| Jul 17      | `cannbench.com` platform and first public leaderboard live          |
| Oct 12      | reported scale: 600+ developers, 50+ teams, 18,000+ submissions     |
| Oct 17      | Nanjing salon: season-1 leaderboard frozen; season-2 rules released |
| Oct 19      | public repository flips to season 2; season 1 archived              |

**Table 6:** The frozen season-1 leaderboard (public API, 2026-11-11). “Full pass” counts solutions passing all 1,060 public cases; “best dist. to _T_ HW” is the best solution’s geometric-mean ratio of kernel time to the per-case hardware-limit time (1× would be at the limit; larger is slower).

| Target | Solutions | Users | Full pass | Best dist. to _T_HW |
| ------ | --------- | ----- | --------- | ------------------- |
| 910C   | 197       | 134   | 14        | 4.2×                |
| 950PR  | 128       | 63    | 3         | 3.6×                |
| 950DT  | 25        | 17    | 2         | 3.1×                |

## 4 Season-1 Results and Adoption

This section reports participation, leaderboard results, and downstream research use of season 1, based on public announcements, leaderboard records, and repository history. The findings provide the empirical context for the task and scoring changes introduced in §1.1; the corresponding mechanisms are described in §2 and §3.

### 4.1 Adoption timeline and scale

The season-1 stack was open-sourced in May 2026; on July 17 the CANN open-source community launched `cannbench.com`, the first public leaderboard for AI-generated Ascend C operators [32] — 50+ operators in four tiers, the compile gate, the multi-regime accuracy standard (Appendix A), and hardware-anchored performance scoring, run by the open repository’s own engine (“no black box”). By mid-October the platform had accumulated **600+ developers, 50+ teams, and 18,000+ submissions** [33]. The announcement scheduled the leaderboard freeze and release of the season-2 rules for the October 17 Nanjing salon [33]; the public repository flipped to season 2 two days later. Table 5 summarizes the funnel.

### 4.2 Results on the public leaderboard

The frozen season-1 leaderboard is itself public, and its solution-level records quantify how far the field got.<sup>2</sup> Table 6 summarizes the three boards. On the main 910C board (197 ranked solutions from 134 users), the top twenty solutions pass 100% of L1 and L2 public accuracy cases, 97.5% at L3, and 91.2% at L4, and fourteen solutions pass all 1,060 public cases outright. For performance, even the best solution’s kernels take a geometric mean 4.2× the hardware-limit time $T_{\text{HW}}$ — that is, they remain 4.2× slower than the analytical bound — and the median among the top twenty is 12×. No solution reaches the bound in this aggregate metric. The leading solution passed all 1,060 public cases. Its reported ratio is the reciprocal of the API field `geometric_mean_speedup_vs_hw` (1/0.23805). On this board the leading solution scored 4,362.8 on the public split and 4,203.4 on the hidden split, a 3.7% decrease relative to its public score. The next two entries in the recorded 910C listing scored 4,037.1 and 4,030.1 on public cases and 4,149.1 and 4,132.8 on hidden cases. The order among these three entries was preserved. These results indicate high public-case correctness among leading solutions alongside a substantial gap to the analytical bound. They motivate the performance emphasis in §3.4, without establishing saturation across the entire benchmark.

> 2 Solution-level season-1 leaderboard (task-set versions 1.1.x) via the public API of `https://cannbench.com`, accessed November 11, 2026. A “solution” aggregates one participant’s best per-operator submissions on one hardware target.

### 4.3 Downstream Agent Evaluation

Season 1 has been adopted as an evaluation substrate by research groups outside the benchmark project. KOPE [34], a self-evolving kernel-optimization agent, takes the complete season-1 public suite (“CANN Bench v0.4.0,” Ascend 910C; 53 operators, 1,060 public cases) as its task universe. Under GLM-5.2 it passes 897/1,060 cases (84.6%) against the CANNBot baseline’s 613 (57.8%), with a per-operator speedup geometric mean 1.54× CANNBot’s, while a GPU-tuned workflow (CUDA-Agent) transplanted to the same suite passes only 14.7% without solving one complete operator. These results document downstream use of the suite to compare optimization workflows on Ascend; the reported differences are specific to the tested models, workflows, and platform.

## 5 Current Status and Future Work

**Where season 2 stands.** The scored mainline contains the task set and evaluation protocol described in §2 and §3. Its theoretical anchors have been re-derived and checked by an NPU-free workflow; re-measurement on the final NPU case set remains outstanding (§3.2 and §3.3). A paired validation would run the same reference implementations and agents on the frozen cases under a fixed budget, then report correctness and $T_{\text{cand}}/T_{\text{HW}}$ by device, tier and task cohort. The same timings would support comparisons of both scoring functions, the operator cap and the L5 score distribution. Cases faster than the anchor warrant inspection of the modeled path and, on 950DT, sensitivity to the nominal bandwidth. The experimental suites and extensions below are separate from this released scoring scope.

**The `bench_lab` experimental track.** Alongside the scored mainline, `bench_lab/` holds fifteen incubating suites outside the season-2 scoring manifest; promotion requires a reviewed pull request. Two examples illustrate the proposed extensions. _(a) NPU attention benchmark:_ `npu_benchmark_bench` curates 54 operators spanning the attention design space (core, sparse, linear, vision), each with the standard artifacts and 20 cases, with formerly internal random weights promoted to explicit inputs so goldens are deterministic. _(b) MC2 communication–computation fusion:_ an Ascend-950-class two-card suite of 15 subsets / 300 cases covering matmul and grouped-GEMM fused with all-reduce, all-gather, all-to-all, and reduce-scatter, in plain and quantized (INT8/FP8/MX FP8) variants, with a three-way CPU/device/candidate accuracy check and baselines measured on 950DT/950PR. All cases are two-card by construction and do not measure multi-card scalability; MC2 is the staging ground for a future communication-fusion season — a direction whose difficulty GPU-side results already signal [35].

**Programming models and precision.** Season 2 scores Ascend C. The harness also includes PyPTO and Triton-on-Ascend engines, while `bench_lab` contains experimental TileLang and PyPTO suites. These implementation paths are distinct from the proposed PyPTO and TileLang leaderboards and the MC2 and quantized inference extensions on the public platform roadmap [32].

Current low-precision task coverage includes FP8 E4M3/E5M2 and packed FP4 E2M1/E1M2 outputs with E8M0 scales through the 950-only `dynamic_mx_quant` task, and GGUF Q4_0 weights through `q4_0_dequant_matmul` on all three scored targets (Appendix B). Proposed extensions include MXFP8 matmul paths (already exercised in MC2) and broader packed-FP4 coverage. HiF4 tasks remain speculative, motivated by public roadmap reporting for the Ascend 960 generation. Season 2 contains no HiF8 tasks, and the precision standard defines no HiF8 thresholds (Appendix A).

**Two expansion axes.** The roadmap past season 2 runs along two axes. The first is _more devices_: the anchor pipeline is not tied to the three scored targets, and extending hardware-anchored scoring to further Ascend parts and to Kirin-class SoC NPUs would carry the same per-case discipline from the data center to the device edge. The second is _more kinds of tasks_: beyond single-kernel generation, the same harness, anchoring, and leaderboard machinery can host neighboring task families — kernel debugging and repair, model-deployment pipelines, and reliability-oriented tasks that score robustness alongside speed. Both axes follow the standing rule: new suites incubate in `bench_lab` and enter the scored mainline only through a season rotation.

## 6 Conclusion

We introduced **CANN Bench 2**, the second season of the Ascend-oriented kernel benchmark: 60 operators across five difficulty tiers (2/13/27/13/5), with a new five-operator challenge tier tied to named 2026 model lines; 20 public and 80 hidden cases per operator; anchors re-derived for supported cases on the three target platforms (Ascend 910C, 950PR, 950DT); performance-dominant scoring v2, with the per-case score in difference and log forms and a baseline-independent breakthrough reward min(_T_ HW/_T_ cand, 3); anti-cheat V3 with a formal submission contract; and seasonal rotation built on content-addressed manifests and frozen, recomputable archives. Season 1’s public run—600+ developers, 50+ teams, 18,000+ submissions between July and October 2026—supplied both the adoption evidence and the design lessons the new season encodes.

The season-2 anchors are theoretical quantities checked by an NPU-free workflow. NPU re-measurement on the final case set remains outstanding (§3.2); the analytical bounds are distinct from measured reference times.

Further work includes NPU revalidation of the anchors at scale, on the final case set; kernel-DSL tracks (Triton, TileLang, PyPTO); the MC2 multi-card communication–computation-fusion suite already prototyped as an experimental track; the remaining precision roadmap (MXFP8 and, speculatively, HiF4); and, further out, broader device coverage and task families beyond kernel generation (§5). The seasonal rotation exists precisely so these changes can land without severing the record: every archived season stays frozen and recomputable as the workloads, precisions, and silicon it measures keep moving.

## Acknowledgments

We thank Jiwei Yang, Hai Tao, and Jiong Jin for helpful discussions. We also thank all community members who submitted entries to the CANN Bench leaderboard, opened issues, or submitted pull requests.

## A Per-Dtype Precision Thresholds

Season 2 carries the season-1 accuracy standard unchanged in structure: relative error over all positions first, then dedicated absolute-error regimes for small-value and catastrophic-cancellation positions (§3.1). Tables 7–9 give the dtype thresholds. For the first relative-error check we follow the implemented multiplier in `utils/compare.py` at public revision `6b0bda1`. The worked MARE row in the specification at that revision is inconsistent with the multiplier in both its prose and the checker.

**Table 7:** Normal-domain relative-error thresholds. The initial relative-error check passes when MERE < Threshold and MARE < 10 × Threshold, where MERE/MARE are the mean/max of |actual − golden|/(|golden| + 10<sup>−7</sup>).

|                  | FP16            | BF16           | FP32            | HiF32           | FP8 E4M3       | FP8 E5M2       |
| ---------------- | --------------- | -------------- | --------------- | --------------- | -------------- | -------------- |
| Threshold (MERE) | 2<sup>−10</sup> | 2<sup>−7</sup> | 2<sup>−13</sup> | 2<sup>−11</sup> | 2<sup>−3</sup> | 2<sup>−2</sup> |
| MARE bound       | 10/1024         | 10/128         | 10/8192         | 10/2048         | 1.25           | 2.5            |

**Table 8:** Small-value domain. Positions with |golden<sub>trunc</sub>| < threshold are judged by error counts against the dtype-truncated golden; pass requires ErrorCount<sub>npu</sub>/max(ErrorCount<sub>cpu</sub>, 1) ≤ 2.

|                       | FP16            | BF16            | FP32            | HiF32           | FP8 E4M3       | FP8 E5M2       |
| --------------------- | --------------- | --------------- | --------------- | --------------- | -------------- | -------------- |
| Small-value threshold | 2<sup>−11</sup> | 2<sup>−8</sup>  | 2<sup>−14</sup> | 2<sup>−12</sup> | 2<sup>−4</sup> | 2<sup>−3</sup> |
| Error bound           | 2<sup>−16</sup> | 2<sup>−16</sup> | 2<sup>−30</sup> | 2<sup>−28</sup> | 2<sup>−6</sup> | 2<sup>−5</sup> |

**Scope and activation notes.** (i) _Integer dtypes_ (int8/16/32/64, uint8, bool) require exact equality (threshold 0), float64 outputs use the FP32 rows, and an unknown dtype string falls back to the FP32 thresholds. (ii) _The FP8 rows are active_: the checker keys them to the PyTorch dtype names `float8_e4m3fn` and `float8_e5m2`, and season 2 exercises them through `dynamic_mx_quant`’s FP8 outputs. (iii) _HiF32 rows are defined but dormant_ — no season-2 task declares a HiF32 tensor — and no HiF8 thresholds exist anywhere. (iv) _FP4 and E8M0 have no threshold rows._ Logical FP4 outputs are governed by the output-dtype contract gate, which accepts either packed two-per-uint8 storage or the native packed dtypes (`float4_e2m1fn_x2`/`float4_e1m2fn_x2`); at development revision `c3acf4ca`, packed `uint8` uses integer equality, and a native packed candidate is viewed as `uint8` before comparison. Both paths require matching shapes and identical bytes.

**Table 9:** Catastrophic-cancellation regime. A position is a cancellation candidate when |output| < cancel_zero, |golden| < cancel_boundary, and the position is not in the small-value domain; the same ≤ 2 error-count ratio applies. In the current tables `cancel_boundary` = `cancel_zero` for every dtype.

|                               | FP16           | BF16           | FP32           | HiF32          | FP8 E4M3       | FP8 E5M2      |
| ----------------------------- | -------------- | -------------- | -------------- | -------------- | -------------- | ------------- |
| cancel_boundary = cancel_zero | 2<sup>−5</sup> | 2<sup>−3</sup> | 2<sup>−8</sup> | 2<sup>−8</sup> | 2<sup>−1</sup> | 2<sup>0</sup> |

## B The Season-2 Operator Suite

Tables 10–12 list all 60 season-2 operators. Every operator ships 20 public cases (ids 1–20) and 80 hidden cases; the “Cases” column counts the public set. “Platforms”: all = 910C/950PR/950DT; 950 = 950PR/950DT only. Dtype lists are the `proto.yaml` input/output declarations (abbreviated; i _n_ = int _n_ , u8 = uint8).

**Table 10:** Season-2 operators, levels L1 (2 ops) and L2 (13 ops).

| Operator                 | Category        | Cases | Dtypes                         | Platforms | New |
| ------------------------ | --------------- | ----- | ------------------------------ | --------- | --- |
| _Level 1 — basic_        |                 |       |                                |           |     |
| `exp`                    | Elementwise     | 20    | fp16, bf16, fp32               | all       |     |
| `swi_glu`                | Elementwise     | 20    | fp16, bf16, fp32               | all       |     |
| _Level 2 — intermediate_ |                 |       |                                |           |     |
| `apply_rotary_pos_emb`   | FusedComposite  | 20    | fp16, bf16, fp32               | all       |     |
| `arg_max`                | SortSelect      | 20    | fp16, bf16, fp32, i32, i64     | all       |     |
| `cross_entropy_loss`     | NumericalStable | 20    | fp16, bf16, fp32, i32, i64     | all       |     |
| `cummin`                 | Reduction       | 20    | fp16, bf16, fp32, i32, i64     | all       |     |
| `dynamic_quant`          | FusedComposite  | 20    | fp16, bf16, fp32, i8           | all       |     |
| `gather`                 | IndexGather     | 20    | fp16, bf16, fp32, i8, i32, i64 | all       |     |
| `gcd`                    | Broadcast       | 20    | i16, i32, i64                  | all       |     |
| `grid_sampler_3d`        | FusedComposite  | 20    | fp16, fp32                     | all       |     |
| `image_resize_normalize` | FusedComposite  | 20    | fp16, bf16, fp32               | all       | ✓   |
| `rms_norm`               | Normalization   | 20    | fp16, bf16, fp32               | all       |     |
| `scatter`                | ScatterUpdate   | 20    | fp16, bf16, fp32, i32, i64     | all       |     |
| `softmax`                | Normalization   | 20    | fp16, bf16, fp32               | all       |     |
| `unsorted_segment_sum`   | ScatterUpdate   | 20    | fp16, bf16, fp32, i32, i64     | all       |     |

**Table 11:** Season-2 operators, level L3 (27 ops, advanced).

| Operator                                | Category        | Cases | Dtypes                              | Platforms | New |
| --------------------------------------- | --------------- | ----- | ----------------------------------- | --------- | --- |
| `add_rms_norm_dynamic_quant`            | FusedComposite  | 20    | fp16, bf16, fp32, i8                | all       |     |
| `aggregate_hidden`                      | Convolution     | 20    | fp16, bf16, bool                    | all       | ✓   |
| `aggregate_hidden_grad`                 | Convolution     | 20    | fp16, bf16, bool                    | all       | ✓   |
| `categorical_embedding_bag`             | Index           | 20    | fp16, bf16, fp32, i32, i64          | all       | ✓   |
| `conv_2d`                               | Contraction     | 20    | fp16, bf16, fp32                    | all       |     |
| `conv_3d_backprop_filter`               | Contraction     | 20    | fp16, bf16                          | all       |     |
| `depthwise_conv_2d`                     | Contraction     | 20    | fp16, bf16, fp32                    | all       |     |
| `dequant_swiglu_quant`                  | FusedComposite  | 20    | fp16, bf16, fp32, i8, i32           | all       |     |
| `dilation_2d`                           | Contraction     | 20    | fp16                                | all       |     |
| `embedding_hash_table_lookup_or_insert` | HashTable       | 20    | fp32, i32, i64                      | 950       | ✓   |
| `engram_gate_fusion`                    | VVFusion        | 20    | bf16, fp32                          | all       |     |
| `grouped_matmul`                        | Contraction     | 20    | fp16, bf16, fp32                    | all       |     |
| `kv_cache_append`                       | Transform       | 20    | fp16, bf16, fp32, i32, i64          | all       | ✓   |
| `mhc_post_grad`                         | Attention       | 20    | fp16, bf16, fp32                    | all       | ✓   |
| `mhc_sinkhorn`                          | VVFusion        | 20    | fp32                                | all       |     |
| `moe_gating_top_k_softmax`              | LayoutTransform | 20    | fp16, bf16, fp32, i32, bool         | all       |     |
| `moe_re_routing`                        | LayoutTransform | 20    | fp16, bf16, fp32, i8, i32, i64      | all       |     |
| `nms`                                   | SortSelect      | 20    | fp32, i64                           | all       |     |
| `q4_0_dequant_matmul`                   | Contraction     | 20    | fp16, bf16, fp32 (+Q4_0 u8 wts)     | all       | ✓   |
| `quant_matmul`                          | Contraction     | 20    | fp16, bf16, fp32, i8, i32           | all       |     |
| `roi_align`                             | FusedComposite  | 20    | fp16, fp32                          | all       |     |
| `scatter_block_update`                  | IndexGather     | 20    | fp16, bf16, fp32, i8, i32, i64      | all       | ✓   |
| `strided_slice`                         | LayoutTransform | 20    | fp16, bf16, fp32, i8, i32, i64, u8  | all       |     |
| `top_k`                                 | SortSelect      | 20    | fp16, bf16, fp32, i8, i32, i64, u8  | all       |     |
| `transpose`                             | LayoutTransform | 20    | fp16, bf16, fp32, i8, i16, i32, i64 | all       |     |
| `unique`                                | SortSelect      | 20    | fp16, bf16, fp32, i8, i32, i64, u8  | all       |     |
| `weight_quant_batch_matmul`             | Contraction     | 20    | fp16, bf16, fp32, i8                | all       |     |

**Table 12:** Season-2 operators, levels L4 (13 ops, complex) and L5 (5 ops, frontier). All five L5 operators are new fused-composite cores tied to named 2026 model families (§2.2.1).

| Operator                                        | Category       | Cases | Dtypes                     | Platforms | New |
| ----------------------------------------------- | -------------- | ----- | -------------------------- | --------- | --- |
| _Level 4 — complex_                             |                |       |                            |           |     |
| `attention_residual`                            | FusedComposite | 20    | fp16, bf16                 | all       | ✓   |
| `dynamic_mx_quant`                              | Quantization   | 20    | fp16, bf16 →fp8/fp4 + e8m0 | 950       | ✓   |
| `fft_conv`                                      | FusedComposite | 20    | fp32                       | all       | ✓   |
| `flash_attention_score_grad_enhance`            | FusedComposite | 20    | fp16, bf16, fp32, u8, bool | all       | ✓   |
| `fused_causal_conv1d`                           | Convolution    | 20    | fp16, bf16, i32            | all       | ✓   |
| `gqa`                                           | FusedComposite | 20    | fp16, bf16                 | all       |     |
| `grouped_matmul_swiglu_quant`                   | FusedComposite | 20    | fp32, i8                   | all       |     |
| `linear_cross_entropy`                          | FusedComposite | 20    | fp16, bf16, fp32, i32      | all       | ✓   |
| `lstm`                                          | FusedComposite | 20    | fp16, bf16, fp32           | all       |     |
| `mla`                                           | FusedComposite | 20    | fp16, bf16                 | all       |     |
| `mla_prolog`                                    | FusedComposite | 20    | bf16                       | all       |     |
| `selective_scan`                                | FusedComposite | 20    | fp16, bf16, fp32           | all       | ✓   |
| `sparse_flash_attention`                        | FusedComposite | 20    | fp16, bf16, i32            | all       |     |
| _Level 5 — frontier_                            |                |       |                            |           |     |
| `compressed_sparse_attention_core`              | FusedComposite | 20    | fp16, bf16, fp32, i32      | all       | ✓   |
| `kimi_delta_attention`                          | FusedComposite | 20    | fp16, bf16, fp32           | all       | ✓   |
| `lact_ttt_chunk`                                | FusedComposite | 20    | fp16, bf16, fp32           | all       | ✓   |
| `sparse_lightning_indexer_grad_kl_loss_enhance` | FusedComposite | 20    | fp16, bf16, fp32, i32      | all       | ✓   |
| `tensor_program_vm`                             | FusedComposite | 20    | fp16, bf16, fp32, i32      | all       | ✓   |

## References

- [1] Xue-Jian Gao, Deng Pan, Yueming Su, Jiasheng Li, Bin Du, Fengming Zhu, Chengdi Ma, Junyi Fan, Qichen Liao, Chengqiu Hu, Xinxian Chen, Lingchao Zheng, Jun Li, Jiwei Yang, and Yuwei Fan. CANN Bench: Benchmarking agent generated kernels against real NPU and algorithmic limits. _arXiv preprint arXiv:2607.20518_ , 2026.

- [2] Anne Ouyang, Simon Guo, Simran Arora, Alex L. Zhang, William Hu, Christopher Ré, and Azalia Mirhoseini. KernelBench: Can LLMs write efficient GPU kernels? _arXiv preprint arXiv:2502.10517_ , 2025.

- [3] Edward Lin, Sahil Modi, Siva Kumar Sastry Hari, Qijing Huang, et al. SOL-ExecBench: Speed-of-light benchmarking for real-world GPU kernels against hardware limits. _arXiv preprint arXiv:2603.19173_ , 2026.

- [4] Lingyun Yang et al. Are LLM-generated GPU kernels production-ready? A trace-driven benchmark and optimization agent. _arXiv preprint arXiv:2607.14541_ , 2026.

- [5] Shanli Xing, Yiyan Zhai, Alexander Jiang, et al. FlashInfer-Bench: Building the virtuous cycle for AI-driven LLM systems. In _Proceedings of Machine Learning and Systems (MLSys)_ , 2026. arXiv:2601.00227.

- [6] Arya Tschand, Charles Hong, Julian Walker, et al. JAXBench: Benchmarking autonomous TPU kernel optimization. _arXiv preprint arXiv:2607.20466_ , 2026.

- [7] Robert Tjarko Lange, Qi Sun, Aaditya Prasad, Maxence Faldor, Yujin Tang, and David Ha. Towards robust agentic CUDA kernel benchmarking, verification, and optimization. _arXiv preprint arXiv:2509.14279_ , 2025.

- [8] Yunxiang Zhang, Ping Yu, Jianyu Wang, et al. KernelBench-Verified: Do LLM-generated kernels actually beat PyTorch? _arXiv preprint arXiv:2607.16241_ , 2026.

- [9] Mingzhe Du, Anh Tuan Luu, Dong Huang, and See-Kiong Ng. Measuring the checker: Mutation analysis for GPU-kernel benchmark oracles. _arXiv preprint arXiv:2609.22220_ , 2026.

- [10] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. LiveCodeBench: Holistic and contamination free evaluation of large language models for code. In _International Conference on Learning Representations (ICLR)_ , 2025. arXiv:2403.07974.

- [11] Colin White, Samuel Dooley, Manley Roberts, Arka Pal, Ben Feuer, Siddhartha Jain, Ravid Shwartz-Ziv, Neel Jain, Khalid Saifullah, et al. LiveBench: A challenging, contamination-limited LLM benchmark. In _International Conference on Learning Representations (ICLR)_ , 2025. arXiv:2406.19314.

- [12] Alex L. Zhang, Matej Sirovatka, Erik Schultheis, Benjamin Horowitz, and Mark Saroufim. KernelBot: A competition platform for writing heterogeneous GPU code. In _Championing Open-source Development in ML (CODEML) Workshop at ICML_ , 2025. `https://openreview.net/forum?id=bq9U4dmuyJ` .

- [13] Gabriele Oliaro, Jaeseong Lee, Yichao Fu, et al. FastKernels: Benchmarking GPU kernel generation in production. _arXiv preprint arXiv:2605.23215_ , 2026.

- [14] Jinjun Huang, Zhongzhen Wen, Tongtong Xu, Meng Yan, Xin Xia, and Zhongxin Liu. RealisticTritonBench: A benchmark for Triton-kernel generation in real-world AI frameworks. In _Proceedings of the IEEE/ACM International Conference on Automated Software Engineering (ASE)_ , 2026. arXiv:2608.12004.

- [15] Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. _arXiv preprint arXiv:2312.00752_ , 2023.

- [16] Zhenda Xie, Yixuan Wei, Huanqi Cao, Chenggang Zhao, et al. mHC: Manifold-constrained hyper-connections. _arXiv preprint arXiv:2512.24880_ , 2025.

- [17] Georgi Gerganov and llama.cpp contributors. GGUF file format specification. ggml project documentation, `https://github.com/ggml-org/ggml/blob/master/docs/gguf.md` , 2023.

- [18] Kimi Team. Attention residuals. _arXiv preprint arXiv:2603.15031_ , 2026.

- [19] Open Compute Project. OCP microscaling formats (MX) specification, version 1.0. Technical report, Open Compute Project Foundation, 2023.

- [20] Michael Poli, Stefano Massaroli, Eric Nguyen, Daniel Y. Fu, Tri Dao, Stephen Baccus, Yoshua Bengio, Stefano Ermon, and Christopher Ré. Hyena hierarchy: Towards larger convolutional language models. In _International Conference on Machine Learning (ICML)_ , 2023.

- [21] Pin-Lun Hsu, Yun Dai, Vignesh Kothapalli, Qingquan Song, Shao Tang, et al. Liger kernel: Efficient Triton kernels for LLM training. _arXiv preprint arXiv:2410.10989_ , 2024.

- [22] DeepSeek-AI. DeepSeek-V4: Towards highly efficient million-token context intelligence. _arXiv preprint arXiv:2606.19348_ , 2026.

- [23] Kimi Team. Kimi linear: An expressive, efficient attention architecture. _arXiv preprint arXiv:2510.26692_ , 2025.

- [24] Tianyuan Zhang et al. Test-time training done right. In _International Conference on Learning Representations (ICLR)_ , 2026.

- [25] Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, et al. Learning to (learn at test time): RNNs with expressive hidden states. _arXiv preprint arXiv:2407.04620_ , 2024.

- [26] Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, and Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks. Blog post, `https://kellerjordan.github.io/posts/muon/` , 2024.

- [27] Benjamin Spector, Jordan Juravsky, Stuart Sul, Owen Dugan, Dylan Lim, Dan Fu, Simran Arora, and Christopher Ré. Look ma, no bubbles! Designing a low-latency megakernel for Llama-1B. Hazy Research blog, May 27, 2025, `https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles` , 2025.

- [28] Xinhao Cheng, Zhihao Zhang, Yu Zhou, et al. MPK: A compiler and runtime for mega-kernelizing tensor programs. In _Proceedings of the 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2026. arXiv:2512.22219.

- [29] Kshitij Gupta, Jeff A. Stuart, and John D. Owens. A study of persistent threads style GPU programming for GPGPU workloads. In _Innovative Parallel Computing (InPar)_ , 2012.

- [30] Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, Qinyu Chen, et al. Conditional memory via scalable lookup: A new axis of sparsity for large language models. _arXiv preprint arXiv:2601.07372_ , 2026.

- [31] DeepSeek-AI. DeepSeek-V3.2: Pushing the frontier of open large language models. _arXiv preprint arXiv:2512.02556_ , 2025.

- [32] Ascend CANN (official account). AI operator development enters the quantifiable era: the CANN-Bench public evaluation platform launches on July 17. CSDN Agent-Developer Community, 2026. URL `https://adg.csdn.net/6a58be2410ee7a33f28e2ccc.html` . In Chinese. Published 2026-07-16; documents the 2026-07-17 launch of cannbench.com, the L1–L4 public leaderboard, and the PyPTO/TileLang/MC2/quantized-inference roadmap. Accessed 2026-11-11.

- [33] AtomGit Open-Source Community. CANNBench Season 1 offline technical salon opens in Nanjing. AtomGit community announcement (CSDN), 2026. URL `https://gitcode.csdn.net/6acc7d9549ed150a32d70daf.html` . In Chinese. Published 2026-10-12; reports 600+ developers, 50+ teams, and 18,000+ cumulative submissions since the May repository release and July platform launch, and announces plans for the 2026-10-17 Nanjing salon. Accessed 2026-11-11.

- [34] Siyuan Chen, Runlin Hou, Shenxiu Wu, Yansong Sun, Junming Cao, Yiyu Zhang, Shudi Shao, Junhao Qiu, Zhichao Lu, and Qingfu Zhang. Beyond scaling: Self-evolving LLM agents for hardware kernel optimization via an experience-driven workflow and experience graph memory, 2026. arXiv:2608.25570. Evaluates on CANN Bench v0.4.0 (53 operators, 1,060 public cases) on Ascend 910C, with CANNBot as baseline through the same evaluator.

- [35] Shuang Ma et al. CommBench: Can LLMs write correct and efficient GPU communication code?, 2026. arXiv:2608.04450. 100+ GPU communication-kernel tasks (P2P, collectives, compute–communication fusion); best model correct and competitive on only 30.7%.
