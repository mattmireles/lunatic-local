# SonicSampler: Unified Tile-Aware Kernels for LLM Sampling and Speculative Verification

> **Paper metadata**
>
> - **Authors:** Pragaash Ponnusamy, Shivam Sahni, Jue WANG, Tri Dao
> - **Venue/status:** Third Annual Conference on Language Modeling (COLM 2026)
> - **Published:** 2026; arXiv 2026-05-24
> - **Identifier:** DOI 10.52202/087202-0451; arXiv:2607.20475v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2607.20475v1) · [Publication](https://doi.org/10.52202/087202-0451)
> - **Ingest source:** `README/Papers/pdfs/sonicsampler-unified-tile-aware-kernels-for-llm-sampling-and-speculative-verification.pdf` ([PDF](https://arxiv.org/pdf/2607.20475))
> - **Source SHA-256:** `dff9eda53879399a4616d79726b6a02924002adbc58888844d40c06f56c07bfc`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2607.20475v1) — panel captions for Figure 9; HTML SHA-256 `abf93bb0ff7c4dc80e5b9101f1cf3d7806354a2095fa50c1ba1a385e3554e4ed`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) — Measure fused filtering and speculative verification on device.
- [Qrita: High-performance Top-k and Top-p Algorithm for GPUs using Pivot-based Truncation and Selection](./qrita-high-performance-top-k-and-top-p-algorithm-for-gpus-using-pivot-based.md) — Distinguish output projection, candidate selection and verification costs.
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Fast Inference from Transformers via Speculative Decoding](./fast-inference-from-transformers-via-speculative-decoding.md) — cited in references (arXiv:2211.17192)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)
- **Papers:** [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](./flashinfer-efficient-and-customizable-attention-engine-for-llm-inference-serving.md) — cited in references (arXiv:2501.01005)

---

# SonicSampler: Unified Tile-Aware Kernels for LLM Sampling and Speculative Verification

Pragaash Ponnusamy<sup>∗</sup>, Shivam Sahni<sup>∗</sup>, Jue Wang, Tri Dao

Together AI

∗Equal Contribution

Sampling in LLM inference comprises a combinatorial set of logit processing, token selection, and verification operations for speculative decoding. However, existing implementations either accelerate only subsets of this pipeline, rely on multiple kernel launches, or assume homogeneous sampling behavior across a batch, limiting support for dynamic serving workloads and preventing efficient CUDA Graph execution. 

We present SonicSampler, a unified suite of tile-aware Triton kernels that vertically fuses the complete sampling pipeline into a fixed, workload-aware execution model. Our kernels support dynamic per-request sampling behaviors, including grammar-constrained decoding, repetition, frequency and presence penalties, logit bias, temperature scaling, top-𝑘 / top-𝑝 / min-𝑝 filtering, and speculative verification - within a single batched kernel while remaining fully CUDA Graph-compatible. Central to our approach is a novel hierarchical two-stage top-𝑘 algorithm that achieves up to 10x speedup over competitive baselines and exploits the low-entropy structure of LLM outputs to enable efficient selection over large vocabularies. 

Across heterogeneous speculative decoding workloads, SonicSampler achieves up to 16x speedup over state-of-the-art baselines while preserving flexible batched execution.

**Correspondence:** {pragaash,ssahni,jue,tri}@together.ai **Code:** TBA **Date:** May 2026 

## 1 Introduction

The performance of large language model (LLM) inference is increasingly critical across latency-sensitive applications, from real-time speech interfaces to agentic workflows where smaller models must execute within tight time budgets (Défossez et al., 2024; Belcak et al., 2025). While much of the systems effort has focused on accelerating the model forward pass, the effectiveness of LLM generation also depends on the _efficiency_ and _flexibility_ of sampling–the process of converting model logits into discrete token decisions. Sampling is not merely a post-processing detail; rather, it governs output diversity, controllability, and structural validity (Holtzman et al., 2020; Zhu et al., 2023; Willard and Louf, 2023; Dong et al., 2025). It also enables quality improvement strategies such as best-of-𝑁 decoding, where multiple diverse candidates are drawn and selected to enhance the final quality of the output (Wang et al., 2022; Chen et al., 2023b; Li et al., 2025a; Wang et al., 2025b). Improving LLM serving therefore requires not only faster model execution but also a sampling pipeline that is both efficient and expressive under realistic deployment constraints.

This sampling bottleneck is particularly acute in speculative decoding (Leviathan et al., 2023; Chen et al., 2023a), where lightweight draft models propose candidate continuations that must be sampled and verified against the target distribution. As drafters grow increasingly lightweight, e.g. Medusa heads (Cai et al., 2024), EAGLE (Li et al., 2025b), and multi-token prediction (Gloeckle et al., 2024), the relative cost of the downstream sampling pipeline grows correspondingly. In practice, this pipeline is not a single primitive but a heterogeneous composition of operations, including grammar-constrained masking, repetition, frequency and presence penalties, logit bias, temperature scaling, top-𝑘 / top-𝑝 / min-𝑝 filtering, stochastic or greedy token selection, and speculative verification (Fan et al., 2018; Holtzman et al., 2020; Nguyen et al., 2025; Hewitt et al., 2022).

Existing kernel implementations fail to address this complexity adequately. Some accelerate isolated components such as grammar masking, penalty application, or probability filtering, but leave the overall pipeline fragmented across multiple kernel launches, incurring additional overhead and intermediate memory traffic. Others partially fuse sampling, yet assume homogeneous behavior across the batch and, therefore, cannot support the mixed greedy and stochastic configurations that arise under continuous batching (Yu et al., 2022). Critically, many top-𝑘 implementations are also incompatible with CUDA Graph, forfeiting the launch-overhead amortization that is increasingly essential in production serving engines (Yu et al., 2022; Kwon et al., 2023; NVIDIA, 2023; Zheng et al., 2024). 

In this work, we present **SonicSampler** , a unified suite of tile-aware Triton (Tillet et al., 2019) kernels that vertically fuse the complete sampling pipeline, from logit processing through speculative verification, into a CUDA Graph-compatible execution model. Our kernels support both _singular_ mode (standard and draft-model inference) and _multistep_ mode (verification), with fully dynamic per-request configurations within batched dispatch via compact bit-level indicators. Central to our approach is a reformulation of the top-𝑘 bottleneck. While filtering nominally requires global reductions across vocabularies of 2<sup>17</sup> –2<sup>18</sup> tokens, practical next-token distributions are highly concentrated; thus, the effective support relevant for sampling is far smaller than the full vocabulary. This motivates a bounded candidate set with 𝑘=128, which is sufficient whenever the probability mass outside the retained set is negligible for the chosen truncation rule. We verify this empirically in Section 4.5, showing that top-128 retains nearly all relevant mass and preserves downstream accuracy. 

Leveraging this, we introduce a _two-stage hierarchical top-_ 𝑘 algorithm. Stage 1 tiles across vocabulary blocks, applying the full logit-processing prologue before reducing each tile to 𝑘 candidates via an adaptive radix or bitonic selection, encoded under a monotonicity- and stability-preserving lexicographic scheme. Stage 2 gathers and merges candidates across blocks into the final top-𝑘. This map-reduce formulation maximizes arithmetic intensity by fusing compute-dense prologues and epilogues with the reduction stages. 

As such, we summarize our contributions as follows: 

- We present a unified CUDA Graph-compatible kernel suite that fuses logit processing, sampling, and speculative verification while supporting mixed greedy and stochastic decoding within a single batched workload. 

- We introduce a two-stage tile-aware hierarchical top-𝑘 algorithm that achieves up to **10x** speedup over existing radix- and bitonic-based alternatives. 

- We demonstrate sampling speedups of up to 𝟏𝟔𝐱 on speculative decoding workloads over FlashInfer and other state-of-the-art baselines. 

## 2 Related Work

Existing sampling systems can be categorized along three axes: kernel fusion, support for heterogeneous sampling, and compatibility with CUDA Graph. While prior work explores different points in this design space, none jointly satisfy all three requirements. We provide a focused discussion of representative approaches here, and defer a more comprehensive review to Appendix A and present a feature comparison in Appendix B. 

**_Standalone sampling kernels._** Kernel libraries such as FlashInfer (Ye et al., 2025) and XGrammar (Dong et al., 2025) provide efficient implementations of key components in the sampling pipeline, including top-𝑘/top-𝑝 selection and grammar-constrained decoding. These works establish strong building blocks for production systems, though they operate as separate kernels when composed together. 

**_Fused sampling kernels._** Some recent approaches (Modular Inc., 2025) introduce partial fusion of sampling within a single kernel. However, these designs assume homogeneous sampling configurations and cannot natively support mixed greedy and stochastic decoding within a batched workload, limiting their applicability in production serving. 

Orthogonal efforts such as MegaKernel (Cheng et al., 2025) fuse the model forward pass into a single execution unit, reducing kernel launch overhead, and are complementary as they target model execution rather than sampling.

FlashSampling (Ruiz et al., 2026) reduces memory traffic by fusing the LM head with downstream sampling, targeting an inference stage complementary to post-logit processing. It also briefly notes a two-stage decomposition of top-𝑘 for future work. Our work instead focuses on the system design required to realize such a decomposition efficiently in practice. 

**_Efficient top-_** 𝑘 **_selection._** A separate line of work focuses on accelerating top-𝑘 selection itself, spanning multipass radix selection (Li et al., 2024; Wang et al., 2025a), bitonic-based streaming kernels (Tillet et al., 2019), and hybrid or distribution-aware schemes (Ye et al., 2025; Park et al., 2026). These methods treat selection as an isolated primitive and do not account for its tight coupling with upstream logit transformations and downstream sampling or verification steps, missing opportunities for vertical fusion. 

Taken together, these works provide efficient primitives and partial fusion strategies for LLM inference and sampling. SonicSampler builds on these insights by unifying logit processing, sampling, and verification within a CUDA Graph-compatible execution model that supports heterogeneous batched workloads. 

## 3 SonicSampler

This section presents SonicSampler in detail. Our design is guided by three principles: (1) exploit the inherent structure of the sampling workload to maximize fusion opportunities, (2) provide theoretical grounding for algorithmic simplifications, and (3) support the full heterogeneity of production serving within a single batched dispatch. 

### 3.1 Background

To ground the design of SonicSampler, we first introduce the LLM sampling pipeline and its constituent operations. These operations define the computational structure that our execution model seeks to optimize. 

LLM sampling transforms model logits into discrete tokens through a sequence of logit processing, truncation, sampling, and (optionally) speculative verification steps. Given logits 𝐱∈ℝ<sup>𝑉</sup> , these operations produce a probability distribution and select the next token. 

**_Logit Processing._** We view logit processing as a sequence of transformations applied to the raw logits, including grammar masking, repetition and frequency penalties, logit bias, and temperature scaling (Keskar et al., 2019; Dong et al., 2025; Hinton et al., 2015). These operations act independently on each token and, therefore, form a _map-style_ computation that is fully parallelizable across the vocabulary. 

**_Probability Truncation._** Truncation methods such as top-𝑘, top-𝑝, and min-𝑝 select a subset of candidate tokens (Fan et al., 2018; Holtzman et al., 2020; Nguyen et al., 2025). In contrast to logit processing, these operations depend on comparisons across tokens (e.g., ranking or cumulative probability) and thus require _global reduction_ over the vocabulary. Notably, we show in equation (12) (Appendix) that min-𝑝 can be reformulated to avoid explicit softmax. 

**_Top-_** 𝑘 **_Selection Primitives._** Ranking-based truncation on GPUs is typically realized through general-purpose top-𝑘 selection primitives. _Radix-based selection_ partitions keys by successive digit groups from most to least significant, recursing into the bucket containing the 𝑘-th element at each pass (Alabi et al., 2012). _Bitonic-based selection_ builds on bitonic sorting networks (Batcher, 1968), whose regular, branch-free structure maps naturally onto SIMT execution and especially effective for tile-local, fixed-size reductions (Satish et al., 2009; Shanbhag et al., 2018). 

**_Sampling._** Token selection can be expressed as an arg max over perturbed logits via Gumbel-Max reparameterization (Jang et al., 2016), unifying stochastic and greedy sampling under a single formulation: 𝑥<sup>∗</sup> = arg max𝑖(𝑥𝑖 + 𝜖𝑖), where 𝜖𝑖 introduces stochasticity.

**Figure 1** SonicSampler’s two-stage tile-aware fused sampling pipeline for the Singular ( _non-speculative_ ) workload. **Stage 1** ( _top, left-to-right_ ) vertically fuses grammar masking, repetition penalties, logit bias, and temperature scaling with Lexicographic Encoding and per-tile Local Top-𝑘 via Optimized Bitonic or Adaptive Radix-Bitonic selection ( _right panel_ ), writing only the packed 𝑘 results per tile to the HBM scratchpad as the sole cross-kernel memory boundary. **Stage 2** ( _bottom, right-to-left_ ) re-indexes across tiles, performs global Top-𝑘 reduction through bitonic merge networks with ascending / descending alternating tile layout, applies probability truncation, and emits the selected token via Gumbel-Noise and ArgMax, completing a clockwise data loop through the shared HBM band. The Adaptive Radix-Bitonic strategy ( _right_ ) screens on the 6 most-significant bits via a single-pass optimized reduction tree, branching to a 2-Pass Radix Select on the lower 10 bits or falling back to an Optimized Bitonic selection. 

**_Speculative Verification._** Speculative decoding accelerates inference by having a draft model propose candidate tokens, which are accepted when 𝑢⋅𝑞(𝑑) ≤𝑝(𝑑) for 𝑢∼𝒰(0, 1), or, in the case of a rejection, sampled from the residual distributioñ 𝑝(𝑥) ∝max{0, 𝑝(𝑥) −𝑞(𝑥)} (Leviathan et al., 2023). 

These components exhibit a characteristic structure, i.e. element-wise transformations followed by global reductions, which motivates the workload-aware execution model introduced next. Detailed formulations are deferred to Appendix C. 

### 3.2 Workload-Aware Execution Model

Existing implementations dispatch each sampling stage as a separate kernel, incurring launch overhead and intermediate materialization, while the top-𝑘 reduction itself executes as a single-program streaming pass over the full vocabulary, thereby limiting occupancy to 𝐵 concurrent programs and precluding tiled execution. We decompose the global reduction into a _two-stage hierarchical_ operation over vocabulary tiles of size 𝐵𝑁: 

1. **Stage 1** launches 𝐵⋅𝑍𝑣 programs (where 𝑍𝑣 = ⌈𝑉/(𝐵𝑁)⌉), each fusing the logit-processing prologue with a tile-local top-𝑘 reduction that emits 𝑘 packed candidates to a scratchpad in global memory. 

2. **Stage 2** launches 𝐵 programs, each gathering the 𝑍𝑣 ⋅𝑘 packed candidates and performing a cross-tile merge followed by a vertically fused epilogue of probability truncation, Gumbel perturbation, and arg max selection. 

This decomposition increases Stage 1 parallelism by a factor of 𝑍𝑣 relative to single-stage formulations while confining all inter-tile communication to a compact 𝐵⋅𝑍𝑣 ⋅𝑘 scratchpad of packed uint32 entries. The fusion boundaries are chosen so that no intermediate logit or probability vector is ever materialized at vocabulary scale between the two stages. 

### 3.3 Entropy Sufficiency for Bounded Top-𝑘

The two-stage decomposition requires bounding the number of candidates retained from each tile. We establish that for well-trained LLMs, a modest bound of 𝑘= 128 suffices to capture the effective probability mass under the practical top-𝑝 threshold.

**_Theoretical Analysis._** Consider a probability distribution over 𝑉 tokens where mass 𝑃 is concentrated in 𝐾 candidates (the top-𝑘 set) and mass (1 −𝑃) is distributed over the remaining 𝑉−𝐾 tokens. The Shannon entropy of such a distribution is bounded by: 

$$H \le H^{(2)}(P) + P\log_2 K + (1-P)\log_2(V-K) \tag{1}$$



where 𝐻<sup>(2)</sup> (𝑃) = −𝑃log2 𝑃−(1 −𝑃) log2(1 −𝑃) is the binary entropy. This follows from the Schur-concavity of entropy, where the uniform distribution of mass within each partition maximizes entropy. Rearranging for 𝐾 when 𝑉≫𝐾, we’d have: 

$$K \ge \frac{P}{V^{(1/P)}-1}\cdot 2^{H/P} = PV\cdot \sqrt[P]{\frac{\mathrm{Perplexity}}{V}} \tag{2}$$



For 𝐾= 128 and 𝑉= 2<sup>17</sup> , the maximum satisfiable entropy is therefore given by: 

$$H \le 17 - P(10 + \log_2 P) \tag{3}$$



Now, with 𝑃= 0.95 (a typical top-𝑝 threshold), this yields 𝐻≲7.6 bits. In the limiting case of 𝜏→∞ where 𝐻→log2 𝑉, we would require 𝐾≥𝑃𝑉, but this regime is practically irrelevant. 

**_Empirical Grounding._** Du et al. (2025) show that optimal temperatures for multi-sample inference typically satisfy 𝜏< 1.0, where higher temperatures increase improper token selection. Consequently, well-trained LLMs produce peaked distributions with probability mass concentrated in a small candidate set. This places practical sampling in the regime 𝐻≤7 bits, making 𝑘= 128 sufficient. We validate this in Section 4.5, showing negligible residual mass beyond top-𝑘 and no loss in downstream accuracy on GPQA-Diamond. 

### 3.4 Two-Stage Hierarchical Top-𝑘

We decompose vocabulary-scale top-𝑘 selection into two stages: tile-local reduction in the first stage, followed by cross-tile merging in the second. This decomposition maximizes parallelism by launching independent programs across vocabulary tiles, each fusing the logit processing prologue with local candidate selection. The tile-local reduction admits two strategies, namely an optimized bitonic network and an adaptive radix-bitonic filter (see Figure 1), which we detail after establishing the encoding that underlies both. 

**_Numerical Lexicographic Encoding._** To enable correct ordering across the sign boundary while preserving index stability, we encode bfloat16 values into a lexicographically ordered unsigned integer representation. Given 𝑥∈𝔽16, let 𝛽(𝑥) denote its bit-reinterpretation as uint16 and 𝜎(𝑥) = 𝟏[𝛽(𝑥) ≥2<sup>15</sup> ] be the sign indicator. The encoding is thus given by: 

$$\phi(x) = \beta(x) \oplus \mu(\sigma(x)) \quad \text{s.t.} \quad \mu(s) = \begin{cases} 2^{15}, & \text{if } s = 0 \\ 2^{16}-1, & \text{otherwise} \end{cases}$$



This maps non-negative values to [2<sup>15</sup> , 2<sup>16</sup> −1] via MSB toggle (preserving order) and negative values to [0, 2<sup>15</sup> −1] via bitwise complement (reversing order to maintain monotonicity with increasing magnitude). The encoding is self-dual: 

$$\phi^{-1}(y) = y \oplus \mu(1-\sigma'(y)) \quad \text{s.t.} \quad \sigma'(y) = \mathbf{1}[y \ge 2^{15}]$$



For stable sorting, we pack the encoded values in the upper-16 bits with the inverted indices in the lower half, i.e. the finalized transform being given by: 

$$\psi(x, i, n) = \phi(x)\cdot 2^{16} + (n-1)\oplus i$$



where 𝑛 is the tile size and 𝑖∈{0, … , 𝑛−1} is the position index. The index complement ensures descending index priority among tied values, guaranteeing stability. We also generalize this transform to enable alternating relative indices, detailed in Appendix D.

**Algorithm 1** Compare-and-Swap

```
Require: Packed 𝐯∈ℕ^(2𝑛) (hypercube), pair 𝜌∈{0,1}^2, flip 𝑓, dimension 𝑑, total 𝑛
Ensure: Swapped 𝐯′∈ℕ^(2𝑛)
1: 𝑜←𝑛−𝑑−1                     ⊳ Outer axis
2: 𝐫←𝐯⊕XorReduce(𝐯, axis=𝑜)
3: 𝜎←𝑓⊕Expand(𝜌, 𝑜, 𝑑)
4: return Select(𝜎≠0, max(𝐯,𝐫), min(𝐯,𝐫))
```

**Algorithm 2** Screen-Combine

```
Require: (𝑚𝑎, 𝑐𝑎), (𝑚𝑏, 𝑐𝑏)∈ℕ×ℕ
Ensure: (𝑚′, 𝑐′)∈ℕ×ℕ
1: 𝑚′←max(𝑚𝑎, 𝑚𝑏)                       ⊳ IMNMX
2: ̂𝑐←Select(𝑚𝑎=𝑚𝑏, 𝑐𝑎+𝑐𝑏, 𝑐𝑏)          ⊳ IADD
3: 𝑐′←Select(𝑚𝑎>𝑚𝑏, 𝑐𝑎, ̂𝑐)
4: return (𝑚′, 𝑐′)
```



**_Optimized Bitonic Top-_** 𝑘 **_Selection._** Our primary reduction employs bitonic networks for their regular, data-independent, and highly parallelizable comparison patterns. Algorithms 1 and 3 present the critical pieces of our innnovation while supplementary and encapsulating portions of the overall algorithm (HypercubeMerge, BitonicSelection) are detailed in Appendix E. The CAS primitive (Algorithm 1) expresses the conditional swap as explicit min/max operations followed by a conditional select, rather than the conventional bitwise-XOR formulation. This enables the compiler to emit fused IMNMX.U32.U32 instructions that perform each compare-and-swap in a single cycle on SM90+ hardware. 

BitonicTopK (Algorithm 8) operates on a hypercube view of the packed tile in two phases: 𝜅= log2 𝑘 merge stages sort every 𝑘-width slice, then a max-reduction along the fold axis reduces the tile from 𝐵𝑁 to 𝑅⋅𝑘 candidates within the register file. The remaining 𝐹 folds are performed by BitonicFold (Algorithm 3), which, at each iteration, reshapes into [𝑅∕2<sup>𝑖</sup> , 2, 𝑘] and transposes to [𝑅∕2<sup>𝑖</sup> , 𝑘, 2] before splitting. This reshape-transpose-split sequence forces the compiler to emit a convert_layout that places a complete pair of 𝑘-element sub-tiles within each warp, compiling the subsequent max to a warp-local IMNMX reduction tree with no inter-warp barriers. While this sequence inevitably triggers an exchange through shared memory, i.e., a STS-BAR-LDS chain, this re-layout is effectively only triggered once, while subsequent sequences share the same layout and are compiled away. The order parameter 𝛿= block_id mod 2 alternates sort direction across tiles, enabling Stage 2 to merge pre-sorted alternating sub-tiles via BitonicReduction (Algorithm 6) without re-sorting. 

**_Adaptive Radix-Bitonic Selection._** As an alternative, we exploit a distributional property of LLM logits: ∼99.82% of vocabulary tiles share a single mode in the upper 6 bits of their 𝜙-encoded values at unit scale, rising to 99.99% with a power-of-two scaling factor (e.g., 𝑠= 4). This permits radix-based threshold computation over only the lower 10 bits. 

Algorithm 4 describes the strategy. The screening phase (lines 1–4) scales, encodes, and performs a single fused reduction via ScreenCombine (Algorithm 2) that simultaneously computes the modal 6-bit value 𝜃 and its frequency 𝑐. The combine operator tracks both quantities in one tree reduction, compiling to an interleaved IMNMX–IADD sequence that avoids a separate counting pass and halves inter-warp synchronization relative to a two-pass approach. 

When 𝑐≥𝑘 (sparse path), SparseThreshold (Algorithm 10) performs two 5-bit radix passes over 32-bin warp-local histograms. Each pass invokes RadixPartition (Algorithm 12), which identifies the pivot via a sum-based count (IADD tree) and computes the margin via a masked-max (intra-warp IMNMX tree). Input values are XOR-inverted before histogramming, transforming the suffix-sum needed for descending top-𝑘 into an ascending prefix-sum compatible with the hardware CumSum primitive. When 𝑐< 𝑘 (dense path), the algorithm falls back to the optimized bitonic top-𝑘 (Algorithm 7). 

**_Stage 1: Tile-Local Reduction._** The first-stage kernel tiles across batch rows and vocabulary blocks. Each program instance loads a 𝐵𝑁-element logit tile, applies the logit-processing prologue, i.e., grammar masking, repetition, frequency, and presence penalties, logit bias, and temperature scaling, conditioned on per-request bit-level indicators (Section 3.5), and invokes either the bitonic or adaptive radix-bitonic reduction. The bitonic path writes 𝑘 packed candidates in alternating ascending-descending order keyed on block_id parity, while the adaptive path writes 𝑘 candidates in coalesced order via a cumsum-based scatter. Full pseudocode is provided in Algorithms 11 and 13 within Appendix E.

**Algorithm 3** Bitonic Fold

```
Require: Block 𝐆∈ℕ^(𝑅×𝑘), pair 𝜌, rows 𝑅, target 𝑘, folds 𝐹, order 𝛿
Ensure: Reduced candidates 𝐲∈ℕ^𝑘
 1: 𝑛←log2(𝑅⋅𝑘)+1, 𝜅←log2 𝑘
 2: 𝐁←𝐆
 3: for 𝑖←1 to 𝐹 do
 4:   𝐁←Reshape(𝐁, [𝑅∕2^𝑖, 2, 𝑘])               ⊳⊳ Pair adjacent sub-tiles along dim 1
 5:   𝐋, 𝐑←Split(Transpose(𝐁, [0, 2, 1]))        ⊳⊳ Triggers convert_layout: each warp holds a full (𝐋, 𝐑) pair
 6:   𝐁←max(𝐋, 𝐑)                               ⊳⊳ Warp-local IMNMX tree, zero inter-warp bar.sync
 7:   ̂𝐇←Reshape(𝐁, [2]^(𝑛−𝑖−1))                  ⊳⊳ Hypercube view for bitonic merge
 8:   if 𝑖 < 𝐹 then
 9:     𝑓←Expand(𝜌, 𝐹−𝑖−1, 𝜅)                 ⊳⊳ Intermediate fold: parity-dependent ordering
10:     ̂𝐇←HypercubeMerge(̂𝐇, 𝜌, 𝑓, 𝜅, 𝑛−𝑖−1)
11:   else
12:     ̂𝐇←HypercubeMerge(̂𝐇, 𝜌, 𝛿, 𝜅, 𝑛−𝑖−1)    ⊳⊳ Final fold: caller-specified order 𝛿
13:   end if
14:   𝐁←̂𝐇
15: end for
16: return Reshape(𝐁, [𝑘])                      ⊳⊳ Flatten collapsed hypercube to 𝑘 winners
``` 

**Algorithm 4** Adaptive Radix-Bitonic Selection

```
Require: Logits 𝐱∈ℝ^(𝐵𝑁), indices 𝐈, target 𝑘, scale 𝑠, block_id
Ensure: Top-𝑘 candidates written to scratchpad 𝑌
 1: 𝐞←𝜙(𝐱⋅𝑠)                                     ⊳ Encode scaled logits (uint16)
 2: 𝐮←𝐞≫10                                        ⊳ Upper 6 bits
 3: (𝜃, 𝑐)←Reduce((𝐮, 𝟏), ScreenCombine)         ⊳ Fused max-count scan
 4: 𝐌←(𝐮=𝜃)
 5: if 𝑐≥𝑘 then                                    ⊳ Sparse path: radix over lower 10 bits
 6:   𝜃, 𝑚←SparseThreshold(𝐞, 𝐌, 𝜃, 𝑘)           ⊳ Two-pass 5-bit radix (Algorithm 10)
 7:   RadixSelection(𝑌, 𝐞, 𝜃, 𝑚, 𝐈, 𝑘, block_id)
 8: else                                            ⊳ Dense path: bitonic fallback
 9:   𝐩←𝜓(𝐞, 𝐈, 𝐵𝑁)                              ⊳ Pack with inverted indices
10:   BitonicSelection(𝑌, 𝐩, 𝑘, block_id)
11: end if
``` 

**_Stage 2: Cross-Tile Merge._** The second-stage kernel gathers 𝑍𝑣 × 𝑘 packed entries from the scratchpad, remaps tile-local indices to absolute vocabulary positions, and performs a final cross-tile top-𝑘 reduction. When Stage 1 uses the bitonic path, the alternating sort order permits a direct BitonicReduction (Algorithm 6) that merges pre-sorted sub-tiles without re-sorting; otherwise, a full BitonicTopK is applied. Following the merge, the kernel decodes the packed entries, applies the probability-truncation epilogue (top-𝑘, top-𝑝, min-𝑝 masking via cumulative softmax), adds pre-drawn Gumbel noise, and selects the final token via arg max. For speculative verification, it additionally materializes the draft probabilities over the selected indices via fast, stable softmax computation. 

**_Complexity Analysis._** Let 𝑉 denote vocabulary size, 𝑍𝑣 = ⌈𝑉/(𝐵𝑁)⌉ the number of tiles, 𝑘 the candidate bound, and 𝜅= log2 𝑘. Stage 1 launches 𝐵⋅𝑍𝑣 programs. 

On the _bitonic path_ , each program performs 𝑂(𝐵𝑁 log<sup>2</sup> 𝑘) work: the initial 𝜅 merge stages contribute ∑<sub>𝑠=1</sub><sup>𝜅</sup> 𝑠 CAS passes over 𝐵𝑁 elements, i.e., 𝑂(𝐵𝑁⋅𝜅<sup>2</sup>), dominating the subsequent fold phase with complexity 𝑂(𝐵𝑁⋅𝜅). 

On the _radix path_ (sparse case), each program performs 𝑂(𝐵𝑁) work via a single screening reduction and two histogram passes. Stage 2 launches 𝐵 programs: 𝑂(𝑍𝑣 ⋅𝑘⋅log 𝑘) per program when merging alternating sub-tiles (fold-only reduction), or 𝑂(𝑍𝑣 ⋅𝑘⋅log<sup>2</sup> 𝑘) when applying a full bitonic top-𝑘 to unordered sub-tiles.

Since 𝑍𝑣 ⋅𝑘≪𝑉, Stage 1 dominates in both cases, yielding 𝑂(𝐵⋅𝑉⋅log<sup>2</sup> 𝑘) total work for the bitonic path and 𝑂(𝐵⋅𝑉) for the radix path. A single-program streaming top-𝑘 performs 𝑂(𝑉⋅log 𝑘) work per row but admits only 𝐵 concurrent programs; our formulation trades a modest work factor of log 𝑘 (bitonic) or none (radix) for a 𝑍𝑣× increase in Stage 1 parallelism. 

### 3.5 Batch-Level Dynamism via Bit-Level Indicators

Production serving requires heterogeneous mixtures of greedy and stochastic sampling within a single batch. Instead of host-side conditioning and multiple kernel dispatches, which break CUDA Graph compatibility, SonicSampler encodes each request as a compact bit-level indicator (see Figure 2) loaded once per program instance. Consequently, the subsequent execution paths and parameter loads are conditioned on this indicator, allowing greedy and stochastic requests to coexist within a single batched launch without host-side branching. 

Notably, greedy requests follow a streamlined series of local argmax paths, while stochastic requests execute the full pipeline. On NVIDIA Hopper and newer GPUs, we further leverage Programmatic Dependent Launch (PDL) to overlap the two stages by triggering Stage 2 preparation as Stage 1 completes, effectively hiding Stage 2 launch latency at larger batch sizes. 

|**Bit(s)**|**Operation**|
|---|---|
|0x001|Grammar bit-mask|
|0x002|Repetition penalty|
|0x004|Frequency penalty|
|0x008|Presence penalty|
|0x010|Logit bias|
|0x020|Temperature scaling|
|0x040|Greedy selection|
|0x080|Top-𝑘 filtering|
|0x100|Top-𝑝 filtering|
|0x200|Min-𝑝 filtering|
|0x400|Top-𝑘 log-probabilities|



**Figure 2** Bit-level encoding of sampling operations in SonicSampler. 

## 4 Experiments

We evaluate SonicSampler across three key dimensions: 

1. _End-to-end decoding performance_ under realistic, heterogeneous workloads, 

2. _Kernel-level efficiency_ of the sampling pipeline, with a focus on our two-stage top-𝑘 algorithm, and 

3. _Correctness_ , ensuring that bounded top-𝑘 sampling preserves distributional fidelity and downstream task accuracy. 

### 4.1 Experimental Setup

Experiments are run on NVIDIA B200 GPUs (driver 575.57.08) with Triton v3.5.1. All floating-point inputs, e.g., logits, use bfloat16, while integer-based inputs use int32. Latency is measured with do_bench_cudagraph from the triton.testing suite, with a 500 ms repetition time per configuration before taking the mean latency, synchronizing the GPU, flushing the CUDA cache, and invoking garbage collection between iterations. 

### 4.2 End-to-End Performance

We evaluate SonicSampler in end-to-end decoding to measure its impact on practical inference performance. Experiments are conducted on Qwen3-8B with Eagle3 using stochastic sampling (𝜏= 0.6, top-𝑝= 0.9, top-𝑘= 128). Since TRT-LLM does not natively sample during drafting, we extend it with its own target-model sampling kernels for a fair comparison. 



**Figure 3** End-to-end decode throughput with Eagle3 on Qwen3-8B TP=4 with T=0.6, top-𝑝=0.9, top-𝑘=128. 

As shown in Figure 3, SonicSampler improves decoding throughput across all lookahead values, achieving 15-17% speedups (+80-120 TPS) over the TRT-LLM baseline. The advantage grows with 𝛾, reflecting the increasing share of sampling in per-token latency under speculative decoding. By unifying the sampling pipeline into a single CUDA Graph-compatible execution, SonicSampler reduces kernel launch overhead and intermediate memory traffic, translating directly into system-level speedups.

**Figure 4** Sampling latency breakdown by implementation across workloads with each panel corresponding to a decoding regime. Stacked segments show the incremental cost of each sampling modifier. The dashed lines for FlashInfer indicate that distribution truncation via top-p and min-p reduces pivot overhead, yielding non-monotonic scaling. 

### 4.3 Sampling Latency Breakdown

Figure 4 decomposes sampling latency across five decoding regimes: non-speculative decoding (± top-𝑘 logprob), singular draft step, and multi-step verification (± top-𝑘 logprob). Within each regime, we progressively enable sampling operations, from base sampling to temperature scaling, top-𝑘, top-𝑝, and min-𝑝 filtering. We compare against FlashInfer and two additional baselines: _Naive_ , which mirrors SonicSampler’s pipeline using native PyTorch operations without dynamic workload support, and _Indicator_ , its torch.compiled variant. 

SonicSampler consistently achieves the lowest latency across all regimes, yielding approximately 2.5–4× over Indicator, 5–6× over Naive, and 10–16× over FlashInfer. Baseline implementations incur progressively higher costs due to repeated kernel launches and intermediate memory traffic, leading to steadily increasing latency. In particular, FlashInfer exhibits a pronounced increase in latency when top-𝑘 is applied. In contrast, SonicSampler’s fused design absorbs these operations with minimal marginal overhead. 

### 4.4 Top-𝑘 Kernel Performance

We evaluate Top-𝑘 selection in isolation to quantify the efficiency of our two-stage algorithm for large-vocabulary sampling. We use 2D logit tensors of shape (𝐵, 𝑉) with fixed 𝐾= 128, sweeping 𝑉 from 2<sup>13</sup> to 2<sup>18</sup> and 𝐵∈ {1, 2, 4, 8, 16, 32}. Latency is measured on inputs drawn from Zipf(𝛼= 1.1) following prior work (Li et al., 2024; Park et al., 2026); correctness is additionally verified on 𝒰(128.6, 128.7) and all-zero inputs. All baselines are run under matched configurations (precision, input shapes, and hardware), e.g., TileLang uses its native compiler, while RadiK is evaluated as a precompiled CUDA C++ binary. For a subset of methods, we apply minimal adaptations to ensure correctness and compatibility with large vocabulary sizes and bfloat16 inputs. Notably, these modifications are conservative and, where measurable, do not degrade and, in some cases, slightly improve the baseline performance. 

**_FlashInfer._** FlashInfer’s sampling kernel generates Gumbel noise internally from a random seed, which breaks CUDA graph compatibility. We modify the kernel to accept precomputed Gumbel noise as an external input, enabling CUDA graph capture and ensuring a fair comparison with our approach. We also adapt the kernel to operate on bfloat16 inputs to match our evaluation precision. 

**_TileLang-TopK._** The original implementation supports only float32 inputs. We extend it to support bfloat16 by introducing an explicit cast path during input loading and promoting values to float32 for intermediate computation. We additionally increase the shared-memory buffer size from 4,096 to 16,384 entries to avoid silent truncation of candidates at large vocabulary sizes. Even with this adjustment, TileLang-TopK remains limited to 𝑉≤2<sup>17</sup> due to shared-memory capacity constraints.

**Figure 5** Top-𝑘 kernel latency (𝜇s, log scale) vs. vocabulary size 𝑉 for 𝑘= 128 across batch sizes 𝐵∈{1, 2, 4, 8, 16, 32}. Triton-TopK is limited to 𝑉≤2<sup>15</sup>; TileLang-TopK to 𝑉≤2<sup>17</sup>. 

**_Triton-TopK._** The original implementation uses a fused value-index packing scheme that restricts the maximum supported vocabulary size to 𝑉≤2<sup>15</sup> . We retain this implementation as-is and report configurations beyond this limit as unsupported. 

As shown in Figure 5, SonicSampler achieves the lowest latency across all evaluated configurations and scales robustly with both vocabulary size and batch size. In contrast, existing approaches either incur higher constant overhead or degrade more sharply as vocabulary size increases. The advantage is most pronounced at moderate batch sizes and larger vocabularies, where global reduction increasingly dominates runtime. At higher batch sizes, where the regimes become increasingly compute-bound, the relative speedup narrows but remains substantial. 



**Figure 6** Top-𝑘=128 speedup over the best baseline. 

**_Speedup._** Figure 6 summarizes the relative gains, showing that SonicSampler consistently outperforms the best across baselines by 2–5× in most configurations. Detailed comparisons against FlashInfer and TileLang are deferred to Appendix G. These results demonstrate that our two-stage Top-𝑘 algorithm provides both lower latency and more robust scaling, forming the foundation of SonicSampler’s end-to-end performance gains.

| 𝐵 | 𝑉=8K bit | 𝑉=8K adp | 𝑉=16K bit | 𝑉=16K adp | 𝑉=32K bit | 𝑉=32K adp | 𝑉=64K bit | 𝑉=64K adp | 𝑉=128K bit | 𝑉=128K adp | 𝑉=256K bit | 𝑉=256K adp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|1|**1.00**|1.33|**1.00**|1.16|**1.00**|1.20|**1.00**|1.24|**1.00**|1.22|**1.00**|1.14|
|2|**1.13**|1.37|**1.02**|1.21|**1.00**|1.20|**1.00**|1.24|**1.00**|1.23|**1.01**|1.14|
|4|**1.15**|1.37|**1.02**|1.23|**1.00**|1.20|**1.01**|1.25|**1.01**|1.23|**1.14**|1.15|
|8|**1.15**|1.37|**1.04**|1.23|**1.01**|1.20|**1.02**|1.26|1.26|**1.23**|1.57|**1.47**|
|16|**1.17**|1.37|**1.14**|1.25|**1.11**|1.21|1.41|**1.36**|1.87|**1.72**|**2.33**|2.50|
|32|**1.28**|1.39|**1.33**|1.46|1.55|**1.47**|**2.13**|2.23|**2.71**|3.07|**3.83**|4.42|



**Table 1** Normalized latency of bitonic (bit) vs. adaptive (adp) sorting strategies across vocab sizes and batch sizes on B200 (𝑘= 128). All values are divided by min(bitonic1, adaptive1) for the corresponding architecture and vocab size, so 1.00 anchors the fastest batch_size = 1 configuration. **Bold** marks the lower (better) value per cell; ties bold both. 

**_Strategy Selection._** Our top-𝑘 kernel supports two strategies, namely an optimized bitonic variant and an adaptive variant. As shown in Table 1, neither strategy dominates across all batch sizes. Their relative performance varies with different batch sizes. SonicSampler benchmarks both strategies offline and selects the faster variant for each batch size at runtime. We also show a similar trend holding for H100 in Appendix G. 

### 4.5 Effective Losslessness under Bounded Top-𝑘

SonicSampler is exact for the full logit processing pipeline, including temperature scaling, top-𝑘 selection, frequency/presence penalties, etc. The only potential approximation arises in nucleus sampling when the post-top-𝑝 support exceeds 128 tokens, as our kernel assumes at most 128 nonzero entries. 





**Figure 7** Effective losslessness and end-to-end validation. (a) Residual probability mass outside top-𝑘 on DeepSeek v3.1 logits. (b) Fraction of steps where top-𝑘 mass exceeds top-𝑝 thresholds; (c) End-to-end accuracy of DeepSeek v3.1 on GPQA-Diamond. 

**_Support truncation analysis._** We quantify this effect on DeepSeek v3.1 (DeepSeek-AI et al., 2025a) logits. As shown in Figure 7 (a), the residual probability mass outside top-𝑘 decays rapidly, reaching ∼10<sup>−8</sup> at 𝑘= 128. Figure 7 (b) shows that at 𝑘= 128, over 98.7% of decoding steps already exceed 𝑝≥0.999, and 96.1% exceed 𝑝≥0.9999, while standard thresholds (e.g., 𝑝= 0.9, 0.95) are effectively always satisfied. Thus, although top-𝑝 under bounded top-𝑘 is theoretically lossy, the excluded mass is negligible in practice, making our kernels _effectively lossless_ . Results on other models can be found in Appendix I. 

**_End-to-end accuracy._** To further validate that this has no practical impact, we evaluate end-to-end task performance. As shown in Figure 7 (c), on GPQA-Diamond with DeepSeek v3.1 (temperature 0.6, top-𝑝 0.9), SonicSampler matches the Torch-based baseline. The negligible difference, well within statistical variance, confirms that the bounded-support assumption does not affect downstream accuracy, reinforcing that SonicSampler is effectively lossless in real workloads. Appendix H presents results on other datasets.

## 5 Conclusion and Future Directions

We presented SonicSampler, a CUDA Graph-compatible framework that fuses the full sampling pipeline into a single workload-aware kernel, achieving the lowest kernel latency and consistent end-to-end speedups across diverse settings. These results show that optimizing sampling directly yields system-level gains and requires co-design across operator efficiency, vertical fusion, and support for heterogeneous workloads. Future work includes extending to beam search and deeper integration with upstream and downstream components. 

## References

- Tolu Alabi, Jeffrey D Blanchard, Bradley Gordon, and Russel Steinbach. Fast k-selection algorithms for graphics processing units. _Journal of Experimental Algorithmics (JEA)_ , 17:4–1, 2012. 

- Kenneth E Batcher. Sorting networks and their applications. In _Proceedings of the April 30–May 2, 1968, spring joint computer conference_ , pages 307–314, 1968. 

- Peter Belcak, Greg Heinrich, Shizhe Diao, Yonggan Fu, Xin Dong, Saurav Muralidharan, Yingyan Celine Lin, and Pavlo Molchanov. Small language models are the future of agentic ai. _arXiv preprint arXiv:2506.02153_ , 2025. 

- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads, 2024. https://arxiv.org/abs/2401.10774. 

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling, 2023a. https://arxiv.org/abs/2302.01318. 

- Xinyun Chen, Renat Aksitov, Uri Alon, Jie Ren, Kefan Xiao, Pengcheng Yin, Sushant Prakash, Charles Sutton, Xuezhi Wang, and Denny Zhou. Universal self-consistency for large language model generation. _arXiv preprint arXiv:2311.17311_ , 2023b. 

- Xinhao Cheng, Zhihao Zhang, Yu Zhou, Jianan Ji, Jinchen Jiang, Zepeng Zhao, Ziruo Xiao, Zihao Ye, Yingyi Huang, Ruihang Lai, Hongyi Jin, Bohan Hou, Mengdi Wu, Yixin Dong, Anthony Yip, Zihao Ye, Songting Wang, Wenqin Yang, Xupeng Miao, Tianqi Chen, and Zhihao Jia. Mirage persistent kernel: A compiler and runtime for mega-kernelizing tensor programs, 2025. https://arxiv.org/abs/2512.22219. 

- DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Haowei Zhang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Li, Hui Qu, J. L. Cai, Jian Liang, Jianzhong Guo, Jiaqi Ni, Jiashi Li, Jiawei Wang, Jin Chen, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Xu, Leyi Xia, Liang Zhao, Litong Wang, Liyue Zhang, Meng Li, Miaojun Wang, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingming Li, Ning Tian, Panpan Huang, Peiyi Wang, Peng Zhang, Qiancheng Wang, Qihao Zhu, Qinyu Chen, Qiushi Du, R. J. Chen, R. L. Jin, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runxin Xu, Ruoyu Zhang, Ruyi Chen, S. S. Li, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaoqing Wu, Shengfeng Ye, Shengfeng Ye, Shirong Ma, Shiyu Wang, Shuang Zhou, Shuiping Yu, Shunfeng Zhou, Shuting Pan, T. Wang, Tao Yun, Tian Pei, Tianyu Sun, W. L. Xiao, Wangding Zeng, Wanjia Zhao, Wei An, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, X. Q. Li, Xiangyue Jin, Xianzu Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaojin Shen, Xiaokang Chen, Xiaokang Zhang, Xiaosha Chen, Xiaotao Nie, Xiaowen Sun, Xiaoxiang Wang, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xinnan Song, Xinxia Shan, Xinyi Zhou, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, Y. K. Li, Y. Q. Wang, Y. X. Wei, Y. X. Zhu, Yang Zhang, Yanhong Xu, Yanhong Xu, Yanping Huang, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Li, Yaohui Wang, Yi Yu, Yi Zheng, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Ying Tang, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yu Wu, Yuan Ou, Yuchen Zhu, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yukun Zha, Yunfan Xiong, Yunxian Ma, Yuting Yan, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhen Huang, Zhen Zhang, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhipeng Xu, Zhiyu Wu, Zhongyu Zhang, Zhuoshu Li, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Ziyi Gao, and Zizheng Pan. Deepseek-v3 technical report, 2025a. https://arxiv.org/abs/2412.19437. 

- DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenhao Xu, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Erhang Li, Fangqi Zhou, Fangyun Lin, Fucong Dai, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Hanwei Xu, Hao Li, Haofen Liang, Haoran Wei, Haowei Zhang, Haowen Luo, Haozhe Ji, Honghui Ding, Hongxuan Tang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, Jialiang Huang, Jiashi Li, Jiaxin Xu, Jiewen Hu, Jingchang Chen, Jingting Xiang, Jingyang Yuan, Jingyuan Cheng, Jinhua Zhu, Jun Ran, Junguang Jiang, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kaige Gao, Kang Guan, Kexin Huang, Kexing Zhou, Kezhao Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Wang, Liang Zhao, Liangsheng Yin, Lihua Guo, Lingxiao Luo, Linwang Ma, Litong Wang, Liyue Zhang, M. S. Di, M. Y Xu, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingxu Zhou, Panpan Huang, Peixin Cong, Peiyi Wang, Qiancheng Wang, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Ruiling Xu, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runqiu Yin, Runxin Xu, Ruomeng Shen, Ruoyu Zhang, S. H. Liu, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoyuan Chen, Shengding Hu, Shengyu Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, Songyang Zhou, Tao Ni, Tao Yun, Tian Pei, Tian Ye, Tianyuan Yue, Wangding Zeng, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjun Gao, Wentao Zhang, Xi Gao, Xiangwen Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xingyou Li, Xinyu Yang, Xinyuan Li, Xu Chen, Xuecheng Su, Xuehai Pan, Xuheng Lin, Xuwei Fu, Y. Q. Wang, Yang Zhang, Yanhong Xu, Yanru Ma, Yao Li, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Qian, Yi Yu, Yichao Zhang, Yifan Ding, Yifan Shi, Yiliang Xiong, Ying He, Ying Zhou, Yinmin Zhong, Yishi Piao, Yisong Wang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyuan Liu, Yonglun Yang, Yongqiang Guo, Yongtong Wu, Yu Wu, Yuan Cheng, Yuan Ou, Yuanfan Xu, Yuduan Wang, Yue Gong, Yuhan Wu, Yuheng Zou, Yukun Li, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehua Zhao, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhixian Huang, Zhiyu Wu, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihui Gu, Zijia Zhu, Zilin Li, Zipeng Zhang, Ziwei Xie, Ziyi Gao, Zizheng Pan, Zongqing Yao, Bei Feng, Hui Li, J. L. Cai, Jiaqi Ni, Lei Xu, Meng Li, Ning Tian, R. J. Chen, R. L. Jin, S. S. Li, Shuang Zhou, Tianyu Sun, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xinnan Song, Xinyi Zhou, Y. X. Zhu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, Dongjie Ji, Jian Liang, Jianzhong Guo, Jin Chen, Leyi Xia, Miaojun Wang, Mingming Li, Peng Zhang, Ruyi Chen, Shangmian Sun, Shaoqing Wu, Shengfeng Ye, T. Wang, W. L. Xiao, Wei An, Xianzu Wang, Xiaowen Sun, Xiaoxiang Wang, Ying Tang, Yukun Zha, Zekai Zhang, Zhe Ju, Zhen Zhang, and Zihua Qu. Deepseek-v3.2: Pushing the frontier of open large language models, 2025b. https://arxiv.org/abs/2512.02556. 

- Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé Jégou, Edouard Grave, and Neil Zeghidour. Moshi: a speech-text foundation model for real-time dialogue. _arXiv preprint arXiv:2410.00037_ , 2024. 

- Yixin Dong, Charlie F. Ruan, Yaxing Cai, Ruihang Lai, Ziyi Xu, Yilong Zhao, and Tianqi Chen. Xgrammar: Flexible and efficient structured generation engine for large language models, 2025. https://arxiv.org/abs/2411.15100. 

- Weihua Du, Yiming Yang, and Sean Welleck. Optimizing temperature for language models with multi-sample inference, 2025. https://arxiv.org/abs/2502.05234. 

- Angela Fan, Mike Lewis, and Yann Dauphin. Hierarchical neural story generation. In _Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 889–898, 2018. 

- Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. Better & faster large language models via multi-token prediction, 2024. https://arxiv.org/abs/2404.19737. 

- John Hewitt, Christopher Manning, and Percy Liang. Truncation sampling as language model desmoothing. In Yoav Goldberg, Zornitsa Kozareva, and Yue Zhang, editors, _Findings of the Association for Computational Linguistics: EMNLP 2022_ , pages 3414–3427, Abu Dhabi, United Arab Emirates, December 2022. Association for Computational Linguistics. doi: 10.18653/v1/2022.findings-emnlp.249. https://aclanthology.org/2022.findings-emnlp.249/. 

- Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. Distilling the knowledge in a neural network. _arXiv preprint arXiv:1503.02531_ , 2015. 

- Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, and Yejin Choi. The curious case of neural text degeneration, 2020. https://arxiv.org/abs/1904.09751. 

- Eric Jang, Shixiang Gu, and Ben Poole. Categorical reparameterization with gumbel-softmax. _arXiv preprint arXiv:1611.01144_ , 2016. 

- Nitish Shirish Keskar, Bryan McCann, Lav R. Varshney, Caiming Xiong, and Richard Socher. Ctrl: A conditional transformer language model for controllable generation, 2019. https://arxiv.org/abs/1909.05858. 

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention, 2023. https://arxiv.org/abs/2309.06180. 

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding, 2023. https://arxiv.org/abs/2211.17192.

- Wenzhe Li, Yong Lin, Mengzhou Xia, and Chi Jin. Rethinking mixture-of-agents: Is mixing different large language models beneficial?, 2025a. https://arxiv.org/abs/2502.00674. 

- Yifei Li, Bole Zhou, Jiejing Zhang, Xuechao Wei, Yinghan Li, and Yingda Chen. Radik: Scalable and optimized gpu-parallel radix top-k selection. In _Proceedings of the 38th ACM International Conference on Supercomputing_ , ICS ’24, pages 537–548. ACM, May 2024. doi: 10.1145/3650200.3656596. http://dx.doi.org/10.1145/3650200.3656596. 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle: Speculative sampling requires rethinking feature uncertainty, 2025b. https://arxiv.org/abs/2401.15077. 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle-3: Scaling up inference acceleration of large language models via training-time test. _arXiv preprint arXiv:2503.01840_ , 2025c. 

- Modular Inc. MAX Platform, 2025. https://github.com/modular/modular. 

- Minh Nhat Nguyen, Andrew Baker, Clement Neo, Allen Roush, Andreas Kirsch, and Ravid Shwartz-Ziv. Turning up the heat: Min-p sampling for creative and coherent llm outputs, 2025. https://arxiv.org/abs/2407.01082. 

- NVIDIA. Tensorrt-llm: A tensorrt toolbox for optimized large language model inference. https://github.com/NVIDIA/TensorRT-LLM, 2023. 

- OpenAI, :, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K. Arora, Yu Bai, Bowen Baker, Haiming Bao, Boaz Barak, Ally Bennett, Tyler Bertao, Nivedita Brett, Eugene Brevdo, Greg Brockman, Sebastien Bubeck, Che Chang, Kai Chen, Mark Chen, Enoch Cheung, Aidan Clark, Dan Cook, Marat Dukhan, Casey Dvorak, Kevin Fives, Vlad Fomenko, Timur Garipov, Kristian Georgiev, Mia Glaese, Tarun Gogineni, Adam Goucher, Lukas Gross, Katia Gil Guzman, John Hallman, Jackie Hehir, Johannes Heidecke, Alec Helyar, Haitang Hu, Romain Huet, Jacob Huh, Saachi Jain, Zach Johnson, Chris Koch, Irina Kofman, Dominik Kundel, Jason Kwon, Volodymyr Kyrylov, Elaine Ya Le, Guillaume Leclerc, James Park Lennon, Scott Lessans, Mario Lezcano-Casado, Yuanzhi Li, Zhuohan Li, Ji Lin, Jordan Liss, Lily, Liu, Jiancheng Liu, Kevin Lu, Chris Lu, Zoran Martinovic, Lindsay McCallum, Josh McGrath, Scott McKinney, Aidan McLaughlin, Song Mei, Steve Mostovoy, Tong Mu, Gideon Myles, Alexander Neitz, Alex Nichol, Jakub Pachocki, Alex Paino, Dana Palmie, Ashley Pantuliano, Giambattista Parascandolo, Jongsoo Park, Leher Pathak, Carolina Paz, Ludovic Peran, Dmitry Pimenov, Michelle Pokrass, Elizabeth Proehl, Huida Qiu, Gaby Raila, Filippo Raso, Hongyu Ren, Kimmy Richardson, David Robinson, Bob Rotsted, Hadi Salman, Suvansh Sanjeev, Max Schwarzer, D. Sculley, Harshit Sikchi, Kendal Simon, Karan Singhal, Yang Song, Dane Stuckey, Zhiqing Sun, Philippe Tillet, Sam Toizer, Foivos Tsimpourlas, Nikhil Vyas, Eric Wallace, Xin Wang, Miles Wang, Olivia Watkins, Kevin Weil, Amy Wendling, Kevin Whinnery, Cedric Whitney, Hannah Wong, Lin Yang, Yu Yang, Michihiro Yasunaga, Kristen Ying, Wojciech Zaremba, Wenting Zhan, Cyril Zhang, Brian Zhang, Eddie Zhang, and Shengjia Zhao. gpt-oss-120b & gpt-oss-20b model card, 2025. https://arxiv.org/abs/2508.10925. 

- Jongseok Park, Sunga Kim, Alvin Cheung, and Ion Stoica. Qrita: High-performance top-k and top-p algorithm for gpus using pivot-based truncation and selection, 2026. https://arxiv.org/abs/2602.01518. 

- Tomas Ruiz, Zhen Qin, Yifan Zhang, Xuyang Shen, Yiran Zhong, and Mengdi Wang. Flashsampling: Fast and memory-efficient exact sampling. _arXiv preprint arXiv:2603.15854_ , 2026. 

- Nadathur Satish, Mark Harris, and Michael Garland. Designing efficient sorting algorithms for manycore gpus. In _2009 IEEE International Symposium on Parallel & Distributed Processing_ , pages 1–10. IEEE, 2009. 

- Anil Shanbhag, Holger Pirk, and Samuel Madden. Efficient top-k query processing on massively parallel hardware. In _Proceedings of the 2018 International Conference on Management of Data_ , pages 1557–1570, 2018. 

- 5 Team, Aohan Zeng, Xin Lv, Qinkai Zheng, Zhenyu Hou, Bin Chen, Chengxing Xie, Cunxiang Wang, Da Yin, Hao Zeng, Jiajie Zhang, Kedong Wang, Lucen Zhong, Mingdao Liu, Rui Lu, Shulin Cao, Xiaohan Zhang, Xuancheng Huang, Yao Wei, Yean Cheng, Yifan An, Yilin Niu, Yuanhao Wen, Yushi Bai, Zhengxiao Du, Zihan Wang, Zilin Zhu, Bohan Zhang, Bosi Wen, Bowen Wu, Bowen Xu, Can Huang, Casey Zhao, Changpeng Cai, Chao Yu, Chen Li, Chendi Ge, Chenghua Huang, Chenhui Zhang, Chenxi Xu, Chenzheng Zhu, Chuang Li, Congfeng Yin, Daoyan Lin, Dayong Yang, Dazhi Jiang, Ding Ai, Erle Zhu, Fei Wang, Gengzheng Pan, Guo Wang, Hailong Sun, Haitao Li, Haiyang Li, Haiyi Hu, Hanyu Zhang, Hao Peng, Hao Tai, Haoke Zhang, Haoran Wang, Haoyu Yang, He Liu, He Zhao, Hongwei Liu, Hongxi Yan, Huan Liu, Huilong Chen, Ji Li, Jiajing Zhao, Jiamin Ren, Jian Jiao, Jiani Zhao, Jianyang Yan, Jiaqi Wang, Jiayi Gui, Jiayue Zhao, Jie Liu, Jijie Li, Jing Li, Jing Lu, Jingsen Wang, Jingwei Yuan, Jingxuan Li, Jingzhao Du, Jinhua Du, Jinxin Liu, Junkai Zhi, Junli Gao, Ke Wang, Lekang Yang, Liang Xu, Lin Fan, Lindong Wu, Lintao Ding, Lu Wang, Man Zhang, Minghao Li, Minghuan Xu, Mingming Zhao, Mingshu Zhai, Pengfan Du, Qian Dong, Shangde Lei, Shangqing Tu, Shangtong Yang, Shaoyou Lu, Shijie Li, Shuang Li, Shuang-Li, Shuxun Yang, Sibo Yi, Tianshu Yu, Wei Tian, Weihan Wang, Wenbo Yu, Weng Lam Tam, Wenjie Liang, Wentao Liu, Xiao Wang, Xiaohan Jia, Xiaotao Gu, Xiaoying Ling, Xin Wang, Xing Fan, Xingru Pan, Xinyuan Zhang, Xinze Zhang, Xiuqing Fu, Xunkai Zhang, Yabo Xu, Yandong Wu, Yida Lu, Yidong Wang, Yilin Zhou, Yiming Pan, Ying Zhang, Yingli Wang, Yingru Li, Yinpei Su, Yipeng Geng, Yitong Zhu, Yongkun Yang, Yuhang Li, Yuhao Wu, Yujiang Li, Yunan Liu, Yunqing Wang, Yuntao Li, Yuxuan Zhang, Zezhen Liu, Zhen Yang, Zhengda Zhou, Zhongpei Qiao, Zhuoer Feng, Zhuorui Liu, Zichen Zhang, Zihan Wang, Zijun Yao, Zikang Wang, Ziqiang Liu, Ziwei Chai, Zixuan Li, Zuodong Zhao, Wenguang Chen, Jidong Zhai, Bin Xu, Minlie Huang, Hongning Wang, Juanzi Li, Yuxiao Dong, and Jie Tang. Glm-4.5: Agentic, reasoning, and coding (arc) foundation models, 2025. https://arxiv.org/abs/2508.06471. 

- Philippe Tillet, H. T. Kung, and David Cox. Triton: an intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages_ , MAPL 2019, pages 10–19, New York, NY, USA, 2019. Association for Computing Machinery. ISBN 9781450367196. doi: 10.1145/3315508.3329973. https://doi.org/10.1145/3315508.3329973. 

- Lei Wang, Yu Cheng, Yining Shi, Zhengju Tang, Zhiwen Mo, Wenhao Xie, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, and Zhi Yang. Tilelang: A composable tiled programming model for ai systems, 2025a. https://arxiv.org/abs/2504.17577. 

- Tianchun Wang, Zichuan Liu, Yuanzhou Chen, Jonathan Light, Weiyang Liu, Haifeng Chen, Xiang Zhang, and Wei Cheng. On the effect of sampling diversity in scaling llm inference. _arXiv preprint arXiv:2502.11027_ , 2025b. 

- Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. Self-consistency improves chain of thought reasoning in language models. _arXiv preprint arXiv:2203.11171_ , 2022. 

- Brandon T. Willard and Rémi Louf. Efficient guided generation for large language models, 2023. https://arxiv.org/abs/2307.09702. 

- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report, 2025. https://arxiv.org/abs/2505.09388. 

- Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, and Luis Ceze. Flashinfer: Efficient and customizable attention engine for llm inference serving, 2025. https://arxiv.org/abs/2501.01005. 

- Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. Orca: A distributed serving system for {Transformer-Based} generative models. In _16th USENIX symposium on operating systems design and implementation (OSDI 22)_ , pages 521–538, 2022. 

- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody H Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E Gonzalez, et al. Sglang: Efficient execution of structured language model programs. _Advances in neural information processing systems_ , 37:62557–62583, 2024. 

- Wenhong Zhu, Hongkun Hao, and Rui Wang. Penalty decoding: Well suppress the self-reinforcement effect in open-ended text generation. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ , pages 1218–1228, 2023.

## A Extended Related Work

We provide a more detailed survey of prior work on LLM sampling, top-𝑘 selection, and kernel fusion for completeness. 

**_FlashInfer._** FlashInfer (Ye et al., 2025) provides GPU kernels for top-𝑘 and top-𝑝 sampling using a sorting-free, pivot-based formulation. Kernels are organized around specific operations (e.g., min_p_sampling_from_probs), with separate code paths for greedy and stochastic sampling. The pivot selection procedure is data-dependent, with performance characteristics that vary across temperature settings, and each iteration performs block-level reduction over the full vocabulary. 

**_XGrammar._** XGrammar (Dong et al., 2025) enables efficient grammar-constrained decoding via byte-level pushdown automaton masking, with CPU-side mask generation overlapped with GPU inference to hide latency. The grammar mask is computed on the CPU and transferred to the GPU, where it is applied to logits as a standalone kernel prior to sampling. 

**_Mojo / MAX._** Modular Inc. (2025) provides a fused GPU kernel (topk_fused_sampling) that jointly handles top-𝑘 filtering, nucleus sampling, temperature scaling, and stochastic selection in a single launch. Mixed greedy/stochastic batches are routed entirely to the stochastic path when any non-greedy request is present. The fused kernel does not return intermediate probability distributions, which makes integration with speculative verification tricky. MAX’s graph compiler supports operator fusion via MLIR-based IR, with the sampling stage executing as a separate compiled graph from the model forward pass. 

**_MegaKernel._** The MegaKernel approach (Cheng et al., 2025) pursues end-to-end kernel fusion by compiling multi-layer LLM inference into a single megakernel, thereby reducing launch overhead and enabling cross-operator pipelining. While this is aligned with SonicSampler’s broader fusion perspective, MegaKernel focuses on the model forward pass rather than the sampling stage, and thus does not directly target challenges such as large-vocabulary top-𝑘 reduction or the composition of heterogeneous sampling strategies (e.g., greedy, nucleus, and grammar-constrained sampling) in dynamically batched settings.

**_Top-_** 𝑘 **_Selection Algorithms._** Efficient top-𝑘 selection over modern LLM vocabularies (𝑉≥2<sup>17</sup> ) remains an open challenge, with existing approaches trading off between CUDA Graph compatibility, data type flexibility, and scalability: 

_(1) RadiK._ RadiK (Li et al., 2024) implements multi-pass radix selection, where each radix pass is delimited by CPU-GPU synchronization, rendering it incompatible with CUDA Graph capture. Its public release additionally supports only fp32, limiting its applicability in mixed-precision inference pipelines prevalent in modern deployments. 

_(2) Triton Streaming Bitonic._ Triton’s streaming bitonic top-𝑘, while being the most proximal to our implementation in that we share the underlying bitonic network implementation, is currently constrained to 𝑉< 2<sup>15</sup> due to its fused value-index packing scheme, which reserves 16 bits for indices within a wider sorting key. Additionally, the block-wise streaming design forces it to loop over vocabulary blocks within a single program, which limits opportunities for cross-block parallelism. 

_(3) FlashInfer Top-_ 𝑘 _Variants._ FlashInfer provides two top-𝑘 paths selected by a heuristic wrapper that considers 𝑘, vocabulary size, and data type. FilteredTopK uses a single-CTA, shared-memory-intensive 8-bit coarse histogram with iterative radix refinement, but is constrained to 𝑘≤2048 with 128KB shared memory, and is further limited to vocabulary sizes below dtype-dependent thresholds (16K for fp16/bf16, 32K for fp32). Beyond these thresholds, the wrapper falls back to Multi-CTA RadixTopK, which chunks rows across thread blocks with global histogram coordination, with associated atomic and synchronization costs. 

_(4) TileLang._ TileLang (Wang et al., 2025a) provides a tile-aware multi-pass radix selection implementation that proves competitive with our approach (Section 4). Its top-𝑘 kernel assigns a single thread block per batch element, iterating over vocabulary tiles sequentially within each block. In contrast, our two-stage decomposition distributes vocabulary blocks across independent thread blocks in the first phase, increasing SM occupancy, followed by a lightweight merge over partial results. 

_(5) Qrita._ Qrita (Park et al., 2026) combines Gaussian 𝜎-truncation, which prunes the search space by thresholding logits to statistical outliers, with a quaternary pivot search that halves iteration count relative to binary search. However, the single-CTA Triton implementation limits SM utilization for large vocabularies, as each program must sequentially iterate over vocabulary blocks exceeding the thread block size. Performance is also data-dependent, with 𝜎-truncation effectiveness conditioned on the logit distribution conforming to its Gaussian assumption. As a standalone top-𝑘 primitive, Qrita does not address fusion with the surrounding logit processing pipeline. 

**_Large-Scale Selection._** The need for fast top-𝑘 over large 𝑁 extends beyond vocabulary selection. DeepSeek-V3.2’s Lightning Indexer (DeepSeek-AI et al., 2025b) performs sparse attention token selection over context lengths approaching 10<sup>5</sup> , driving demand for efficient top-𝑘 implementations in frameworks such as TileLang and FlashInfer. This underscores the broader applicability of scalable top-𝑘 algorithms. Yet within the sampling context, top-𝑘 is uniquely positioned: it is preceded by a dense chain of element-wise logit transformations and followed by probability normalization and stochastic selection. This structure presents an opportunity for vertical fusion that standalone top-𝑘 implementations, designed as isolated primitives, cannot exploit. 

**_FlashSampling._** FlashSampling (Ruiz et al., 2026) accelerates sampling by fusing the LM head with downstream sampling operations, reducing memory traffic between logit generation and token selection. FlashSampling operates at the boundary between the model forward pass and token selection, whereas the post-logit pipeline—logit processing, top-𝑘/top-𝑝 filtering, and speculative verification—constitutes a separate stage of the inference stack. 

## B Feature Comparison

Table 2 summarizes the feature coverage across existing implementations. SonicSampler is the only implementation providing unified coverage of the complete sampling pipeline while maintaining CUDA Graph compatibility and supporting mixed greedy/stochastic batches. 

| Implementation | Grammar | Penalties | Bias | Truncation | Verify | CG | Mixed G/S |
|---|---|---|---|---|---|---|---|
| FlashInfer | × | × | × | ✓ | ✓ | × | × |
| Torch | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | × |
| Mojo | × | × | × | ✓ | × | × | × |
| **SonicSampler** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

**Table 2** Feature comparison of sampling kernels. ✓ indicates full support, × indicates no support. ‘Penalties’ denotes repetition, frequency, and presence penalties; ‘Truncation’ denotes top-𝑘, top-𝑝, and min-𝑝 probability truncation; ‘Verify’ denotes speculative verification; ‘CG’ denotes CUDA Graph compatibility; and ‘Mixed G/S’ denotes mixed greedy/stochastic batch support.

## C Background: Detailed Formulation

We formalize the logit processing, sampling, and verification operations that constitute the LLM sampling pipeline. Let 𝐱∈ℝ<sup>𝑉</sup> denote raw logits over a vocabulary of size 𝑉, and 𝐩= Softmax(𝐱) the corresponding probability distribution. 

### C.1 Logit Processing Operations

**_Grammar Bit-Masking._** Constrained decoding enforces structural validity by masking logits corresponding to tokens that would violate grammatical constraints. Given a binary mask 𝐦∈{0, 1}<sup>𝑉</sup> derived from a finite-state machine state, we apply: 

$$x_i \leftarrow \begin{cases} x_i & \text{if } m_i = 1 \\ -\infty & \text{otherwise} \end{cases} \tag{4}$$



**_Repetition Penalties._** To discourage degenerate repetition in open-ended generation, three complementary penalties are applied to previously generated tokens. Let 𝑐𝑖 ∈ℕ0 denote the number of times token 𝑖 has appeared in the decoded sequence so far, and let 𝛼rep ≥1, 𝛽freq ≥0, and 𝛾pres ≥0 be the repetition, frequency, and presence penalty coefficients, respectively. 

The _multiplicative repetition penalty_ contracts positive logits and amplifies negative logits for any previously generated token, preserving the sign-dependent asymmetry needed to maintain the correct probability ordering: 

$$\tilde{x}_i = \begin{cases} x_i/\alpha_{\mathrm{rep}} & \text{if } c_i > 0 \text{ and } x_i > 0, \\ x_i\cdot\alpha_{\mathrm{rep}} & \text{if } c_i > 0 \text{ and } x_i \le 0, \\ x_i & \text{otherwise.} \end{cases} \tag{5}$$



The _frequency penalty_ then applies an additive reduction proportional to each token’s occurrence count, and the _presence penalty_ applies a flat additive reduction to every token that has appeared at least once, yielding the final penalized logit: 

$$x_i \leftarrow \tilde{x}_i - \beta_{\mathrm{freq}}\cdot c_i - \gamma_{\mathrm{pres}}\cdot\mathbb{I}[c_i > 0]. \tag{6}$$



Setting 𝛼rep = 1, 𝛽freq = 0, 𝛾pres = 0 recovers the unpenalized logits. 

**_Logit Bias._** Request-specific additive biases 𝐛∈ℝ<sup>𝑉</sup> : 

$$x_i \leftarrow x_i + b_i \tag{7}$$



**_Temperature._** Temperature 𝜏> 0 modulates distribution entropy: 

$$x_i \leftarrow x_i/\tau \tag{8}$$



Lower temperatures sharpen the distribution toward the mode; higher temperatures increase diversity. 

### C.2 Probability Truncation

**_Top-_** 𝑘 **_._** Restricts the candidate set to the 𝑘 highest-probability tokens, which is analogous to selecting the 𝑘 highest valued logits, as Softmax is inherently a monotonic and order-preserving transformation: 

$$\mathcal{T}_k = \{i : \mathrm{rank}(x_i) \le k\} \tag{9}$$



**_Top-_** 𝑝 **_(Nucleus)._** Select the minimal set whose cumulative probability exceeds the threshold 𝑝 (Holtzman et al., 2020): 

$$\mathcal{T}_p = \arg\min_{S} |S| \quad \text{s.t.} \quad \sum_{i\in S} p_i \ge p, \; p_i \ge p_j \;\forall i\in S, j\notin S \tag{10}$$



**_Min-_** 𝑝 **_._** Establishes a probability floor relative to the maximum. The naive formulation requires computing the full softmax: 

$$\mathcal{T}_\theta = \{i : p_i \ge \theta\cdot\max_j p_j\} \tag{11}$$



However, we observe that this criterion admits a simplification in logit space. Since ln 𝑝𝑖 = 𝑥𝑖 − ln ∑<sub>𝑗</sub> 𝑒<sup>𝑥𝑗</sup>, we have: 

$$p_i \ge \theta\cdot\max_j p_j \;\Leftrightarrow\; \ln p_i \ge \ln\theta + \max_j\ln p_j \;\Leftrightarrow\; x_i \ge M + \ln\theta \tag{12}$$



where 𝑀= max𝑗 𝑥𝑗. This reduces min-𝑝 filtering to a simple threshold comparison against the maximum logit, avoiding explicit softmax computation until after truncation. In fact, we leverage this critical simplification towards optimizing the min-𝑝 processing within SonicSampler.

### C.3 Sampling

**_Gumbel-Max Reparameterization._** Sampling from a categorical distribution can be reformulated as a deterministic arg max over perturbed logits. If 𝐠= (𝑔1, … , 𝑔𝑉) are i.i.d. samples from Gumbel(0, 1), then: 

$$x^* = \arg\max_i (g_i + \ln p_i) \sim \mathrm{Categorical}(\mathbf{p}) \tag{13}$$



Since 𝑔𝑖 = −ln 𝑧𝑖 where 𝑧𝑖 ∼ Exp(1), and noting that the log-partition function is constant across indices, we obtain: 

$$x^* = \arg\max_i (x_i - \ln z_i) \tag{14}$$



This formulation unifies stochastic sampling with the arg max operation used in greedy decoding, enabling a single code path where greedy selection corresponds to 𝑧𝑖 = 1 for all 𝑖. 

### C.4 Speculative Verification

In speculative decoding, a draft model proposes a sequence of 𝐿 candidate tokens (𝑑1, … , 𝑑𝐿) with probabilities 𝑞(𝑑𝓁). The target model computes probabilities 𝑝(𝑑𝓁) for each candidate. Verification proceeds sequentially: token 𝑑𝓁 is accepted if (Leviathan et al., 2023): 

$$u_{\ell} \le \frac{p(d_{\ell})}{q(d_{\ell})}, \quad u_{\ell} \sim \mathrm{Uniform}(0,1) \tag{15}$$



Upon rejection at position 𝓁, a correction token is sampled from the residual distribution: 

$$\tilde{p}(x) = \mathrm{normalize}(\max\{0, p(x) - q(x)\}) \tag{16}$$



The first rejected position determines the acceptance length, and decoding continues from the corrected token. 

**_Draft-to-Target Mapping._** Tree-structured speculation methods such as EAGLE-3 (Li et al., 2025c) require mapping between draft and target token indices during verification. Let 𝜋∶{1, … , 𝐿} →{1, … , 𝐿<sup>′</sup> } denote the mapping from draft positions to target positions. This indirection is applied during probability lookup and token writeback in the verification kernel. 

## D Generalized Packing Transform for Alternating Sub-Tiles

The basic packing transform 𝜓(𝑥, 𝑖, 𝑛) = 𝜙(𝑥)⋅2<sup>16</sup> + (𝑛−1)⊕𝑖 encodes a value–index pair into a single uint32 for tile-local sorting. In Stage 2, the scratchpad contains 𝑍′<sub>𝑣</sub>⋅𝑘 packed entries across 𝑍′<sub>𝑣</sub> vocabulary blocks (where 𝑍′<sub>𝑣</sub> = 2<sup>⌈log2 𝑍𝑣⌉</sup>), and the bitonic fold expects alternating ascending–descending sub-tiles. We therefore assign _relative indices_ across the full scratchpad such that the packed representation preserves each block’s sort order from Stage 1. 

**_Forward Transform_** Ψ **_._** Let 𝑗∈[0, 𝑍′<sub>𝑣</sub>) be the block index, 𝑟∈[0, 𝑘) the position within block 𝑗, 𝜋<sub>𝑗</sub> = 𝑗mod 2 the block parity, and 𝑁 = 𝑍′<sub>𝑣</sub>⋅𝑘 the total scratchpad width. Recall that Stage 1 writes block 𝑗’s candidates in ascending order when 𝜋<sub>𝑗</sub> = 0 and descending order when 𝜋<sub>𝑗</sub> = 1. Define the alternating mask 

$$\mu(j) = (N-1)\oplus((1-\pi_j)(k-1)) \tag{17}$$



and the generalized relative index 

$$\Psi(j, r) = (jk + r)\oplus\mu(j) \tag{18}$$



Expanding by parity and writing j̄ = (𝑍′<sub>𝑣</sub> − 1) − 𝑗 for the bit-complement of 𝑗 within ⌈log<sub>2</sub> 𝑍′<sub>𝑣</sub>⌉ bits: 

$$\Psi(j, r) = \begin{cases} \bar{j}k + r & \text{if } \pi_j = 0 \text{ (ascending)}, \\ \bar{j}k + (k-1-r) & \text{if } \pi_j = 1 \text{ (descending)}. \end{cases} \tag{19}$$

For ascending blocks, Ψ increases with 𝑟, matching the ascending value order; for descending blocks, Ψ decreases with 𝑟, matching the descending value order. The block complement j̄ arranges the sub-tiles into the interleaved pattern expected by the bitonic fold network. 

Stage 2 replaces each entry’s tile-local packed index with Ψ(𝑗, 𝑟) while separately pre-computing the absolute vocabulary indices 

$$\mathrm{abs}[j, r] = j\cdot BN + ((p_{j,r}\wedge 0\mathrm{xFFFF})\oplus(BN-1)) \tag{20}$$



where 𝑝𝑗,𝑟 is the original packed uint32 from Stage 1 and the XOR with (𝐵𝑁 −1) inverts the tile-local index complement from the basic packing transform 𝜓. 

**_Inverse Transform_** Ψ<sup>−1</sup> **_._** After the bitonic reduction selects 𝑘 winners with relative indices {𝓁′<sub>0</sub>, … , 𝓁′<sub>𝑘−1</sub>}, the original block and position are recovered as follows. First, apply the total complement: 

$$\tilde{\ell} = \ell' \oplus (N-1) \tag{21}$$



Then extract the block index and correct the within-block position: 

$$\hat{j} = \tilde{\ell}\gg\kappa \tag{22}$$
$$\hat{r} = (\tilde{\ell}\wedge(k-1))\oplus((1-\hat{j}\bmod 2)\cdot(k-1)) \tag{23}$$





where 𝜅= log2 𝑘. The position correction in equation (23) re-applies the parity-dependent index flip from 𝜇(𝑗), yielding the original within-block position 𝑟 for both parities. The absolute vocabulary index is then recovered via a gather: 

$$a = \mathrm{abs}[\hat{j},\hat{r}] = \mathrm{abs}[\hat{j}k + \hat{r}] \tag{24}$$



**_Correctness._** We verify the round-trip Ψ<sup>−1</sup> ◦Ψ = id for both parities. For an ascending block (𝜋𝑗 = 0): 

$$\ell' = \bar{j}k + r \tag{25}$$
$$\tilde{\ell} = jk + (k-1-r) \tag{26}$$





which yields ĵ = 𝑗 and: 

$$\hat{r} = (k-1-r)\oplus(k-1) = r \tag{27}$$



For a descending block (𝜋𝑗 = 1): 

$$\ell' = \bar{j}k + (k-1-r) \tag{28}$$
$$\tilde{\ell} = jk + r \tag{29}$$



which gives ĵ = 𝑗 and r̂ = 𝑟⊕0 = 𝑟. In both cases, the original (𝑗, 𝑟) pair is recovered exactly. 

## E Supplementary Algorithms

This appendix provides the complete pseudocode for the algorithms referenced but not fully detailed in the main text. 

**Algorithm 5** Hypercube Merge

```
Require: Hypercube 𝐯∈ℕ^(2𝑛), pair 𝜌, flip 𝑓, stage 𝑠, total 𝑛
Ensure: Merged 𝐯′∈ℕ^(2𝑛)
1: for 𝑖←0 to 𝑠−1 do
2:   𝐯←CAS(𝐯, 𝜌, 𝑓, 𝑠−𝑖−1, 𝑛)
3: end for
4: return 𝐯
```

**Algorithm 6** Bitonic Reduction (Cross-Tile Merge)

```
Require: Block 𝐁∈ℕ^(𝑅×𝑘), rows 𝑅, target 𝑘, total columns 𝑁
Ensure: Reduced candidates 𝐲∈ℕ^𝑘
1: 𝑛←log2 𝑁+1, 𝜅←log2 𝑘, 𝐹←log2 𝑅
2: 𝜌←{0, 1}
3: 𝐲←BitonicFold(𝐁, 𝜌, 𝑅, 𝑘, 𝐹, 𝛿=1, 𝑛, 𝜅)
4: return 𝐲
```

**Algorithm 7** Bitonic Selection (Stage 1 Write-Out)

```
Require: Scratchpad 𝑌, batch 𝑏, block 𝑗, packed 𝐩∈ℕ^(𝐵𝑁), target 𝑘
Ensure: 𝑘 candidates written to 𝑌[𝑏, 𝑗⋅𝑘∶(𝑗+1)𝑘]
1: 𝐲←BitonicTopK(𝐩, 𝑗 mod 2, 𝑘, 𝐵𝑁)      ⊳ Alternating order
2: Store(𝑌+𝑏⋅𝑆𝑌+𝑗⋅𝑘, 𝐲)
```

**Algorithm 8** Bitonic Top-𝑘 Selection

```
Require: Packed values 𝐩∈ℕ^(𝐵𝑁), order 𝛿∈{0,1}, target 𝑘
Ensure: Top-𝑘 candidates 𝐲∈ℕ^𝑘
 1: 𝑛←log2 𝐵𝑁, 𝜅←log2 𝑘
 2: 𝐹←𝑛−𝜅−1, 𝑅←2^𝐹
 3: 𝐇←Reshape(𝐩, [2]^𝑛)                 ⊳ Hypercube view
 4: 𝜌←{0, 1}
 5: for 𝑠←1 to 𝜅 do                     ⊳ Sort 𝑘-width slices
 6:   𝑓←Expand(𝜌, 𝑛−𝑠−1, 𝑠)
 7:   𝐇←HypercubeMerge(𝐇, 𝜌, 𝑓, 𝑠, 𝑛)
 8: end for
 9: 𝐇←max(𝐇, axis=𝐹)                   ⊳ Reduce folds
10: if 𝐹 > 0 then
11:   𝑓←Expand(𝜌, 𝐹−1, 𝜅)
12:   𝐇←HypercubeMerge(𝐇, 𝜌, 𝑓, 𝜅, 𝑛−1)
13:   𝐆←Reshape(𝐇, [𝑅, 𝑘])
14:   𝐲←BitonicFold(𝐆, 𝜌, 𝑅, 𝑘, 𝐹, 𝛿)
15: else
16:   𝐇←HypercubeMerge(𝐇, 𝜌, 𝛿, 𝜅, 𝑛−1)
17:   𝐲←Reshape(𝐇, [𝑘])
18: end if
19: return 𝐲
```

**Algorithm 9** Radix Selection (Stage 1 Write-Out)

```
Require: Scratchpad 𝑌, batch 𝑏, block 𝑗, encoded 𝐞, threshold 𝜃, margin 𝑚, indices 𝐈, target 𝑘, tile size 𝐵𝑁
Ensure: 𝑘 candidates written to 𝑌[𝑏, 𝑗⋅𝑘∶(𝑗+1)𝑘]
1: 𝐩←𝜓(𝐞, 𝐈, 𝐵𝑁)                                       ⊳ Pack with inverted indices
2: 𝐪←(𝐞=𝜃) & (CumSum(𝐞=𝜃) ≤𝑚)                        ⊳ Margin tie-breaking
3: 𝐌←(𝐞>𝜃) | 𝐪                                          ⊳ Selection mask
4: pos←CumSum(𝐌)−𝐌                                      ⊳ Coalesced positions
5: MaskedStore(𝑌+𝑏⋅𝑆𝑌+𝑗⋅𝑘+pos, 𝐩, mask=𝐌)
```

**Algorithm 10** Sparse Threshold (Two-Pass Radix)

```
Require: Encoded 𝐞∈ℕ^(𝐵𝑁), mask 𝐌, initial threshold 𝜃0, target 𝑘
Ensure: Threshold 𝜃, margin 𝑚
 1: 𝛽←5, ℬ←32, 𝜇←ℬ−1                    ⊳ 5-bit radix with 32 bins
 2:                                         ⊳ Pass 1: Mid-span bits [5:10)
 3: 𝐯←((𝐞≫𝛽) & 𝜇) ⊕𝜇                    ⊳ Invert for descending order
 4: ℎ, 𝑚←RadixPartition(𝐯, 𝐌, 𝑘, ℬ)
 5: 𝜃←((𝜃0≪𝛽) | (ℎ⊕𝜇))≪𝛽
 6: if 𝑚 > 0 then                          ⊳ Pass 2: Low-span bits [0:5)
 7:   𝐌←𝐌 & (𝐯=ℎ)
 8:   𝐯←(𝐞 & 𝜇) ⊕𝜇
 9:   𝑡, 𝑚←RadixPartition(𝐯, 𝐌, 𝑚, ℬ)
10:   if ℎ=0 and 𝑡=0 then                 ⊳ Degenerate boundary case
11:     𝜃←𝜃 | (𝜇−1); 𝑚←0
12:   else
13:     𝜃←𝜃 | (𝑡⊕𝜇)
14:   end if
15: else
16:   𝜃←𝜃 | 𝜇
17: end if
18: return 𝜃, 𝑚
```

**Algorithm 11** Stage 1: Tile-Local Reduction Kernel

```
Require: Logits 𝑋∈ℝ^(𝐿×𝑉), indicators 𝐳∈ℕ^𝐵, scratchpad 𝑌, tile size 𝐵𝑁, target 𝑘, mode∈{bitonic, adaptive}
Ensure: Packed top-𝑘 candidates per tile in 𝑌
 1: 𝑏←ProgramId(0), 𝑗←ProgramId(1)
 2: 𝐱←𝑋[𝑏, 𝑗⋅𝐵𝑁∶(𝑗+1)𝐵𝑁]                        ⊳ Load logit tile (masked at boundary)
 3:                                                 ⊳ — Logit Processing Prologue —
 4: 𝐱←GrammarMask(𝐱, 𝑧𝑏)
 5: 𝐱←RepetitionPenalty(𝐱, 𝑧𝑏)
 6: 𝐱←LogitBias(𝐱, 𝑧𝑏)
 7: 𝐱←Temperature(𝐱, 𝑧𝑏)
 8:                                                 ⊳ — Tile-Local Top-𝑘 Reduction —
 9: if 𝑧𝑏 indicates greedy then
10:   GreedyReduction(𝑌, 𝑏, 𝑗, 𝐱)                  ⊳ Scalar arg max
11: else if mode = adaptive then
12:   RadixBitonic(𝑌, 𝑏, 𝑗, 𝐱, 𝐈, 𝑘, 𝑠)           ⊳ Algorithm 4
13: else
14:   𝐩←𝜓(𝐱, 𝐈, 𝐵𝑁)
15:   BitonicSelection(𝑌, 𝑏, 𝑗, 𝐩, 𝑘)             ⊳ Algorithm 7
16: end if
```

**Algorithm 12** Radix Partition

```
Require: Values 𝐯, mask 𝐌, upper bound 𝑢, bins ℬ
Ensure: Pivot 𝑝, margin 𝑚
1: 𝐡←CumSum(Histogram(𝐯, ℬ, mask=𝐌))
2: 𝐛←(𝐡≤𝑢)
3: 𝑝←Sum(𝐛)                                ⊳⊳ IADD reduction tree
4: 𝑡←max(Select(𝐛, 𝐡, 𝟎))                  ⊳⊳ Masked IMNMX tree
5: 𝑚←Select(𝑝 > 0, 𝑢−𝑡, 𝑢)
6: return (𝑝, 𝑚)
```

**Algorithm 13** Stage 2: Cross-Tile Merge and Selection Kernel

```
Require: Scratchpad 𝑌∈ℕ^(𝐿×𝑍𝑣𝑘), indicators 𝐳, Gumbel noise 𝐠, parameters (𝑘𝑏, 𝑝𝑏, 𝑛𝑏), target 𝑘, alternating flag
Ensure: Selected token 𝑡∈ℕ, log-probability 𝑤∈ℝ
 1: 𝑏←ProgramId(0)
 2: if 𝑧𝑏 indicates greedy then
 3:   𝑡←GreedyMaximum(𝑌, 𝑏)                    ⊳ arg max over 𝑍𝑣 scalar entries
 4: else
 5:                                           ⊳ — Cross-Tile Merge —
 6:   Load [𝑍𝑣, 𝑘] packed entries; remap tile-local to absolute indices
 7:   if alternating then
 8:     𝐯, 𝐣←BitonicReduction(𝑌𝑏, 𝑍𝑣, 𝑘)      ⊳ Algorithm 6
 9:   else
10:     𝐯, 𝐣←BitonicTopK(𝑌𝑏, 1, 𝑘, 𝑍𝑣⋅𝑘)
11:   end if
12:   Decode: 𝐯←𝜙^(−1)(𝐯upper); 𝐣←Gather(abs. indices, 𝐣)
13:                                           ⊳ — Probability Truncation Epilogue —
14:   𝐯←TopKMask(𝐯, 𝑘𝑏)
15:   𝐯←TopPMask(𝐯, 𝑝𝑏)                       ⊳ Cumulative softmax
16:   𝐯←MinPMask(𝐯, 𝑛𝑏)                       ⊳ log-domain threshold (equation (12))
17:                                           ⊳ — Gumbel-Max Token Selection —
18:   𝑡←𝐣[arg max(𝐯−𝐠[𝐣])]
19: end if
20: return 𝑡
```



## F Baseline Implementation Details

We evaluate all baselines under matched configurations (precision, input shapes, and hardware). TileLang uses its native compiler, and RadiK is evaluated as a precompiled CUDA C++ binary. For a subset of methods, we apply minimal adaptations to ensure correctness and compatibility with large vocabulary sizes and bfloat16 inputs; these modifications are conservative and, where measurable, do not degrade and in some cases slightly improve the baseline performance. 

**_FlashInfer._** FlashInfer’s sampling kernel generates Gumbel noise internally from a random seed, which breaks CUDA graph compatibility. We modify the kernel to accept precomputed Gumbel noise as an external input, enabling CUDA graph capture and ensuring a fair comparison with our approach. We also adapt the kernel to operate on bfloat16 inputs to match our evaluation precision. 

**_TileLang-TopK._** The original implementation supports only float32 inputs. We extend it to support bfloat16 by introducing an explicit cast path during input loading and promoting values to float32 for intermediate computation. We additionally increase the shared-memory buffer size from 4,096 to 16,384 entries to avoid silent truncation of candidates at large vocabulary sizes. Even with this adjustment, TileLang-TopK remains limited to 𝑉≤2<sup>17</sup> due to shared-memory capacity constraints. 

**_Triton-TopK._** The original implementation uses a fused value-index packing scheme that restricts the maximum supported vocabulary size to 𝑉≤2<sup>15</sup> . We retain this implementation as-is and report configurations beyond this limit as unsupported. 

## G Additional Top-𝑘 Results

Figure 8 reports additional Top-𝑘 results comparing SonicSampler against FlashInfer and TileLang. This figure complements the main-text evaluation by providing a more focused view of the strongest baseline implementations. Across the tested settings, SonicSampler consistently outperforms both methods, with the relative gains generally increasing as the vocabulary size and workload scale grow.

**Figure 8** Top-𝑘 speedup against FlashInfer and TileLang for 𝑘= 128 on B200. 

| 𝐵 | 𝑉=8K bit | 𝑉=8K adp | 𝑉=16K bit | 𝑉=16K adp | 𝑉=32K bit | 𝑉=32K adp | 𝑉=64K bit | 𝑉=64K adp | 𝑉=128K bit | 𝑉=128K adp | 𝑉=256K bit | 𝑉=256K adp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|1|**1.00**|1.31|**1.00**|1.21|**1.00**|1.24|**1.00**|1.24|**1.00**|1.24|**1.00**|1.14|
|2|**1.13**|1.33|**1.02**|1.21|**1.00**|1.24|**1.00**|1.23|**1.02**|1.25|**1.00**|1.12|
|4|**1.13**|1.33|**1.05**|1.23|**1.01**|1.26|**1.00**|1.24|**1.02**|1.25|**1.12**|1.14|
|8|**1.13**|1.38|**1.07**|1.25|**1.03**|1.26|**1.02**|1.26|1.29|**1.27**|1.57|**1.46**|
|16|**1.13**|1.38|**1.18**|1.25|**1.17**|1.29|1.39|**1.34**|1.88|**1.76**|2.54|**2.49**|
|32|**1.29**|1.40|**1.45**|1.57|1.64|**1.56**|**2.09**|2.10|**3.00**|3.10|**4.53**|**4.53**|



**Table 3** Normalized latency of bitonic (bit) vs. adaptive (adp) sorting strategies across vocab sizes and batch sizes on H100 (𝑘= 128). All values are divided by min(bitonic1, adaptive1) for the corresponding architecture and vocab size, so 1.00 anchors the fastest batch_size = 1 configuration. **Bold** marks the lower (better) value per cell; ties bold both. 

## H Additional Accuracy Results

Figure 9 shows that the introduction of the constrained Top-𝑘 setting (𝑘≤128) in SonicSampler does not degrade the model quality across benchmarks. In GPQA, both configurations achieve nearly identical accuracy (78.0 vs. 78.2), with overlapping error bars that indicate no statistically significant differences. 

On AIME 2024, we observe the same trend where average accuracy remains unchanged. Importantly, these differences fall within the observed variance across runs, suggesting that the constrained sampling space does not negatively impact solution diversity or correctness. 

## I Additional Probability Mass Validation under Bounded Top-𝑘

This section extends the bounded Top-𝑘 analysis from Section 4.5 to additional models. In the main text, we show on DeepSeek v3.1 that the residual probability mass outside the retained Top-𝑘 set decays rapidly, making bounded Top-𝑘 effectively lossless in practice. Figure 10 shows that the same qualitative behavior holds across GLM-4.7 (Team et al., 2025), GPT-OSS-120B (OpenAI et al., 2025), and Qwen3-8B (Yang et al., 2025). Across these models, probability mass concentrates quickly in a small candidate set, providing further empirical support for using 𝑘= 128 in SonicSampler.

**Figure 9** End-to-end accuracy on DeepSeek-V3.1. Error bars show standard deviation over 10 runs.

(a) DeepSeek-V3.1 - GPQA

(b) DeepSeek-V3.1 - AIME 2024

**Figure 10** Residual probability mass outside the Top-𝑘 set on additional models. Across all three model families, probability mass decays rapidly with 𝑘, indicating that bounded Top-𝑘 retains the effective support relevant for practical sampling thresholds.
