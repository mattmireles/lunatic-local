# PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks

> **Paper metadata**
>
> - **Authors:** Marina Neseem, Ganesh Ajjanagadde, Sweta Priyadarshi, Vikram Suresh, Rangharajan Venkatesan, Ben Keller, Aniket Shivam, Pradeep Ramani, Andrii Skliar, Luke Alonso, Tijmen Blankevoort, Brucek Khailany
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-07
> - **Identifier:** arXiv:2612.11878v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.11878v1)
> - **Ingest source:** `README/Papers/pdfs/prq-vector-quantization-with-pseudo-random-implicit-codebooks.pdf` ([PDF](https://arxiv.org/pdf/2612.11878v1))
> - **Source SHA-256:** `96313bae81310d0e9a7cb7b958d2c8233cf512e3b6fb54f41889de0d4594efc1`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2612.11878v1) — panel captions for Figures 2, 6; HTML SHA-256 `1979e3d8f2a48d6a664062ef8d0fe2bb27455e726c4e60dd9a367bbda01d52fd`.

## Repository context

Results for up to 32 tokens are not a batch-one measurement. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — E · Which operations keep useful traffic below the streaming rate?
- [Unfolding the Leech Lattice: Fused Multi-Shell Decoding and VRAM Layouts for 2-Bit LLM Weights](./unfolding-the-leech-lattice-fused-multi-shell-decoding-and-vram-layouts-for-2-bit.md) — Compare reconstruction work per consumed compressed weight.
- [QTIP: Quantization with Trellises and Incoherence Processing](./qtip-quantization-with-trellises-and-incoherence-processing.md) — Compare reconstruction work per consumed compressed weight.

---

# PRQ: Vector Quantization with Pseudo-Random Implicit Codebooks

**Marina Neseem**<sup>1</sup> **Ganesh Ajjanagadde**<sup>1</sup> **Sweta Priyadarshi**<sup>1</sup> **Vikram Suresh**<sup>1</sup> **Rangharajan Venkatesan**<sup>1</sup> **Ben Keller**<sup>1</sup> **Aniket Shivam**<sup>1</sup> **Pradeep Ramani**<sup>1</sup> **Andrii Skliar**<sup>1</sup> **Luke Alonso**<sup>1</sup> **Tijmen Blankevoort**<sup>1</sup> **Brucek Khailany**<sup>1</sup>

> <sup>1</sup>Nvidia. Correspondence to: Marina Neseem <mneseem@nvidia.com>.

## Abstract

Large language models are often bottlenecked by memory bandwidth and storage, motivating ultra-low-bit parameter compression. Existing vector quantization (VQ) methods rely on explicit codebooks or complex structured decoding, making high-dimensional VQ costly. We show that increasing vector dimension consistently improves reconstruction quality and prove that random codebooks in $2d$ dimensions outperform any structured codebook in $d$ dimensions at the same bitrate. We introduce PRQ which represents vectors as compact pseudo-random seeds and decodes them directly into FP4 values through lightweight deterministic generation. PRQ enables large, implicit high-dimensional codebooks without codebook storage, with efficient on-the-fly decoding for FP4 tensor-core inference. Across the Qwen3.8, Gemma-4, DeepSeek-V4, and Nemotron-3.5 families, PRQ achieves competitive accuracy with prior VQ methods on reasoning and agentic benchmarks. With finetuning, 16-dimensional PRQ achieves Pareto-optimal accuracy–compression trade-offs at 1 bit per parameter, extending beyond the commonly assumed 2-bit limit. On DGX Spark, PRQ achieves up to $3.7\times$ GEMM speedup and up to 38% higher end-to-end generation throughput over NVFP4.

## 1. Introduction

Compressing large language models (LLMs) is essential for efficient deployment as model scale continues to grow (Hoffmann et al., 2022). This challenge is particularly pronounced in Mixture-of-Experts (MoE) architectures, which significantly increase total parameter count while activating only a subset per token (Shazeer et al., 2017; Liu et al., 2024). During autoregressive decoding, moving model weights can limit performance, making parameter compression valuable for reducing both memory requirements and inference latency (Yuan et al., 2024).

Vector quantization (VQ) offers an attractive rate–distortion trade-off below 4 bits per weight by jointly encoding multiple weights: a $d$-dimensional vector represented by a $b$-bit index requires $b/d$ bits per weight. Increasing vector dimension can improve reconstruction quality, but makes efficient decoding more challenging. Explicit codebooks incur storage and lookup overheads (van Baalen et al., 2024; Malinovskii et al., 2025), while structured and additive codebooks introduce reconstruction costs (Egiazarian et al., 2024; Tseng et al., 2024b;a; Savkin et al., 2025; Yang et al., 2026). These costs can erode the inference gains from compression.

Random codebooks offer a promising route to high-dimensional VQ. Classical rate–distortion theory establishes their asymptotic optimality (Shannon, 1959). We show that, for an isotropic Gaussian source in the high-rate limit, random codebooks in $2d$ dimensions achieve lower expected distortion than any $d$-dimensional quantizer at the same bits per element, for $d \ge 4$. Exploiting this advantage requires efficient decoding from large, high-dimensional codebooks.

We introduce PRQ, a VQ method that represents each vector as a compact pseudo-random seed and reconstructs it through lightweight deterministic generation (Figure 1). During encoding, PRQ searches for a seed whose generated vector closely approximates the input. During decoding, a linear congruential generator (LCG) (Press et al., 2007; Knuth, 2014) maps the seed to a packed vector of FP4 values, enabling efficient FP4 tensor-core inference. PRQ thus supports large implicit codebooks without codebook storage or lookups.

Our contributions are as follows:

- We introduce PRQ, a vector quantization method that represents vectors as compact seeds into implicit PRNG-generated codebooks. Its LCG-based decoder generates a packed FP4 vector using at most two integer multiply-add operations (Section 2).
- We establish theoretical foundations for codebook design. Rate-distortion analysis identifies E2M1 (FP4) as the optimal 4-bit element format among those analyzed (Section A.6). For isotropic Gaussian sources in the high-rate limit, our dimension-doubling theorem shows that random codebooks in $2d$ dimensions outperform any $d$-dimensional quantizer at the same bits per element for $d \ge 4$ (Theorem A.2).
- We demonstrate that PRQ achieves competitive accuracy with prior 2-bit and 3-bit compression methods across multiple LLMs and benchmarks. With finetuning, we further show that 1-bit-per-weight compression can lie on the accuracy–compression Pareto frontier, extending the practical operating range beyond 2 bits per weight (Section 4).
- We develop fused GPU kernels for 1-, 2- and 3-bit PRQ on the NVIDIA DGX Spark supporting both FP4 and BF16 activations, which run up to $3.7\times$ faster than NVFP4 at the kernel level and deliver up to 38% higher end-to-end throughput (Section 5).

_Figure 1._ PRQ encoding and decoding pipeline. (a) Encoding, PRQ partitions the input tensor into vectors and selects a seed whose PRNG-generated values approximate each vector, storing only the seed. (b) Decoding, an LCG computes $z = (as + c) \bmod 2^w$, where $s$ is the stored seed and $a$ and $c$ are fixed constants. The output is interpreted directly as $w/4$ packed FP4 values.

## 2. Random Vector Quantization

We first review vector codebooks and microscaled FP4 formats, then describe PRQ’s codebook construction, decoding, encoding, and design choices.

### 2.1. Vector Codebooks

A vector codebook $C \subset \mathbb{R}^d$ contains $M = 2^b$ codewords:

$$C \triangleq \{c_1, c_2, \ldots, c_M\}.$$

Representing each $d$-dimensional vector by a $b$-bit index corresponds to a bitrate of $R = b/d$ bits per element.

Codebooks differ in how their codewords are constructed and represented. _Random codebooks_ draw codewords independently from a distribution $q$ over $\mathcal{A}^d$, where $\mathcal{A}$ is the element alphabet. _Algebraically structured codebooks_ exploit geometric structure, such as subsets of the D4, E8, or Leech lattices (Tseng et al., 2024a; Savkin et al., 2025; Kaplan & Ordentlich, 2025; van der Ouderaa et al., 2026), or trellis structures (Marcellin & Fischer, 1990; Tseng et al., 2024b). _Data-calibrated codebooks_ adapt their codewords to the input distribution (Egiazarian et al., 2024; Malinovskii et al., 2025; Park et al., 2025).

The codebook representation determines the cost of reconstructing a vector from its index. Explicit representations require codeword storage and lookups, while implicit representations reconstruct codewords through computation. PRQ uses compact seeds as indices into an implicit pseudorandom codebook, generating FP4 codewords directly during decoding.

### 2.2. Microscaled FP4 Formats

Microscaled FP4 formats, including MXFP4 and NVFP4 (Darvish Rouhani et al., 2023; NVIDIA, 2025), combine 4-bit values with a shared higher-precision scale for each block of elements. NVFP4, for example, uses E2M1 values with a shared E4M3 microscale per 16-element block. We distinguish the _block size_, which determines scale sharing, from the _vector dimension_, which determines how many elements are jointly encoded. In PRQ, each block contains one or more vectors, allowing randomness-based compression within the microscaled FP4 representation.

### 2.3. PRQ Codebook Construction

PRQ represents codewords implicitly through pseudorandom generation. Let $\mathcal{S}$ denote the seed space, such as $\mathcal{S} = \{0, 1, \ldots, 2^{16} - 1\}$ for 16-bit seeds. A deterministic PRNG maps each seed $s \in \mathcal{S}$ to a $4d$-bit output, which is partitioned into 4-bit groups and interpreted as E2M1 values:

$$c_s = \phi(\mathrm{PRNG}(s)) \in \mathbb{R}^d,$$

where $\phi$ denotes the fixed bit-to-FP4 mapping.

The resulting codebook $C = \{c_s : s \in \mathcal{S}\}$ requires no explicit storage during inference, since each codeword is reconstructed from its seed. For a $b$-bit seed, the nominal bitrate is $R = b/d$ bits per element, excluding scales. For example, expanding a 16-bit seed into a 32-bit LCG output produces eight FP4 values at 2 bits per element.

**Why random codebooks suffice.** Classical rate-distortion theory establishes that appropriately distributed random codebooks asymptotically achieve the normalized Gaussian rate–distortion limit $D(R) = 2^{-2R}$ as dimension increases (Shannon, 1959). Our dimension-doubling theorem (Theorem A.2) further shows that, for an isotropic Gaussian source in the high-rate limit and $d \ge 4$, random codebooks in $2d$ dimensions achieve lower expected distortion than any $d$-dimensional quantizer at the same bits per element.

These results motivate increasing vector dimension, which we evaluate empirically for PRQ’s deterministic pseudorandom FP4 codebooks. Figure 2 illustrates this dimensionality benefit: PRQ’s E2M1 codebooks closely track the Gaussian codebook baseline at $R = 1$ and $R = 2$, with a small finite-alphabet penalty (Appendix A.6).

_Figure 2._ Gaussian rate–distortion comparison across vector dimensions. PRQ’s E2M1 random codebooks closely track the Gaussian (FP32) baseline with negligible finite-alphabet penalty. While structured lattices (D4, E8) perform better at the same dimension, dimension doubling closes the gap: PRQ at $d = 16$ surpasses E8 at $d = 8$ for 1-bit, while PRQ at $d = 8$ surpasses D4 at $d = 4$ for 2-bit.

(a) $R=1$ bit/element, $d=2$ to $16$.

(b) $R=2$ bits/element, $d=2$ to $10$.

### 2.4. PRQ Decoding

At inference time, PRQ reconstructs each vector from its stored seed $s$ using 32-bit integer multiply-add (IMAD) operations:

$$z_j = (a_j s + \beta_j) \bmod 2^{32},$$

where $(a_j, \beta_j)$ are fixed constant pairs, distinct for each $j$. The outputs are concatenated or truncated according to Table 1 to form a $4d$-bit sequence $\mathbf{b}$. Each 4-bit group is interpreted directly as an E2M1 value, yielding the codeword $c_s = \phi(\mathbf{b})$.

_Table 1._ PRQ decoding configurations. Bitrates exclude shared microscales. Each IMAD uses 32-bit arithmetic.

| Variant | Seed bits | IMADs | $d$ | Output bits used |
|---|---|---|---|---|
| PRQ1 | 16 | 2 | 16 | Concatenate two 32-bit outputs |
| PRQ2 | 16 | 1 | 8 | Full 32-bit output |
| PRQ3 | 12 | 1 | 4 | Least significant 16 bits |

Together with the shared microscale $\alpha_B$ of the containing block $B$, the codeword represents the reconstructed weights $\hat{w} = \alpha_B c_s$. The packed FP4 values and microscale are consumed directly by tensor cores (NVIDIA, 2017), after microscale broadcast in registers to match HW matrix multiplication (MMA) instruction expectations. Seed expansion and FP4 reinterpretation operate entirely in registers, requiring no codebook reads from global memory.

### 2.5. PRQ Encoding

For each block $B$, the encoder first computes a shared microscale $\alpha_B$. We use max-based scaling for post-training quantization (PTQ), based on the block’s maximum absolute value, and RMS-based scaling for quantization-aware distillation (QAD), based on its root-mean-square value. Each vector $w \in \mathbb{R}^d$ within the block is normalized as $\tilde{w} = w/\alpha_B$ and encoded by selecting the nearest codeword:

$$s^* = \arg\min_{s \in \mathcal{S}} \|\tilde{w} - c_s\|_2^2.$$

The compressed representation stores one seed per vector and one microscale per block.

**Hierarchical search.** For offline PTQ, exhaustive search over $\mathcal{S}$ is practical as a one-time cost. When encoding speed matters, such as during QAD or online quantization, PRQ accelerates search using an inverted-file (IVF) index (Knuth, 1998). The codebook is materialized once and partitioned into coarse clusters. For each normalized input $\tilde{w}$, the encoder probes the $T$ nearest clusters and searches their codewords using the same nearest-neighbor objective. With $T = 4$, this reduces search cost by approximately $15\times$ with negligible quality loss (Appendix A.10).

### 2.6. PRQ Design Choices

**Element format: E2M1 (FP4).** Our finite-alphabet rate–distortion analysis identifies E2M1 as the best 4-bit element format among those analyzed at rates $R \in \{1, 2, 3\}$ (Appendix A.6, Table 9). At $R \le 2$, the analyzed 8-bit formats provide negligible additional benefit (Remark A.8). E2M1 also matches NVFP4’s native element format (NVIDIA, 2025), avoiding format conversion during inference.

**Effective bitrate.** For a $b$-bit seed representing $d$ elements and a $b_\alpha$-bit microscale shared across a block $B$, the effective bitrate is

$$R_{\mathrm{eff}} = \frac{b}{d} + \frac{b_\alpha}{|B|}.$$

Increasing $d$ at fixed seed width reduces the seed cost per weight, while the scale overhead remains unchanged for a given microscaling configuration.

**PRNG family.** Across the PRNG families evaluated in Appendix A.5, we observe negligible differences in quantization accuracy. We therefore select an LCG for its low decoding cost. For example, PRQ2b uses $z = (1664525 s + 1013904223) \bmod 2^{32}$, which maps to a single 32-bit integer multiply-add on the GPU (Section 5).

## 3. Related Work

**LLM compression and quantization.** Post-training quantization (PTQ) compresses pretrained LLMs without retraining, making it the dominant deployment approach. AWQ (Lin et al., 2024) uses activation-aware scaling, OmniQuant (Shao et al., 2024) learns quantization transformations and clipping parameters, and GPTQ (Frantar et al., 2023) performs Hessian-aware low-bit quantization. LOBCQ (Elangovan et al., 2025) reduces reconstruction error by assigning tensor blocks to locally optimized quantizers. While these methods perform well at 4 bits, accuracy degrades sharply at 2–3 bits because scalar quantization cannot exploit the joint structure of weight vectors. WaterSIC (Lifar et al., 2026) takes an information-theoretic approach and achieves near-optimal distortion, but requires runtime entropy decoding.

**Vector Quantization.** Vector quantization jointly encodes parameter blocks, providing better rate-distortion tradeoffs than scalar quantization at the cost of exponentially growing codebooks. AQLM (Egiazarian et al., 2024) and GPTVQ (van Baalen et al., 2024) learn explicit codebooks but incur storage and lookup overheads at inference. More recent methods replace explicit codebooks with structured representable sets, including E8 lattices (Tseng et al., 2024a; Savkin et al., 2025), hierarchical D4 lattices (Kaplan & Ordentlich, 2025), the Leech lattice (van der Ouderaa et al., 2026), and trellis codes (Tseng et al., 2024b; Yang et al., 2026), reducing storage costs but introducing algebraic decoding and additional structured transforms during inference. In contrast, PRQ generates codewords pseudorandomly from short seeds at decode time, requiring at most two integer multiply-add per vector without extra storage overheads.

**PRNGs for LLM compression.** SeedLM (Shafipour et al., 2025) also proposed using PRNGs for weight compression by representing weight blocks as linear combinations of a PRNG-generated random matrix and calibrated low-precision coefficients, requiring a matrix-vector multiply during decoding. This design also incurs coefficient overhead that reduces the effective bit budget available for seed representation, negatively impacting accuracy. Specifically, at 3 bpw—the lowest rate SeedLM targets—SeedLM achieves $-4.42$ in log2 NMSE, trailing PRQ’s random codebook ($-4.80$) by $0.38$. In contrast, PRQ generates codewords directly from compact seeds, eliminating matrix–vector operations and enabling more efficient decoding while achieving higher accuracy.

## 4. LLM Quantization Accuracy Results

We evaluate _PRQ_ on dense and mixture-of-experts LLMs spanning a range of model sizes. Our evaluation includes Qwen3.8-27B and Qwen3.8-Flash-Next (Qiu et al., 2026), Nemotron-3.5 Lightning and Nemotron-3.5 Super (Jhunjhunwala et al., 2026), Gemma-4-26B-A4B (Team et al., 2026), DeepSeek-V4 Flash (Xu et al., 2026), and Llama-2 7B (Touvron et al., 2024).

We first compare PRQ’s pseudo-random codebooks with prior VQ codebooks at 2 and 3 bits per weight under post-training quantization (Section 4.1). We then evaluate quantization-aware distillation, including compression to 1 bit per weight (Section 4.2), and compare PRQ with previous work in literature on Llama-2 7B (Section 4.3).

### 4.1. Post-Training Quantization Results

We evaluate PRQ under post-training quantization (PTQ) (Nagel et al., 2021), quantizing pretrained weights without fine-tuning while leaving activations in full precision. We compare PRQ with the CLVQ codebooks (Pages & Printems, 2003) used in HIGGS (Malinovskii et al., 2025), the E8P lattice codebook from QuIP# (Tseng et al., 2024a), and K-means codebooks learned from sampled LLM weight vectors. The K-means codebooks match PRQ’s vector dimension and number of entries. These comparisons use a common scaling scheme—one max-based scale per 128 weights—to assess codebook quality rather than reproduce each method’s complete quantization pipeline. We also include IQ formats (ikawrakow, 2024; lla, 2024) with their native scaling and NVFP4 as a 4-bit baseline. Among the compared VQ codebooks, PRQ uniquely reconstructs FP4 elements that can be consumed directly by FP4 tensor cores; the others use different element grids or, for K-means, BF16 values. Our goal is to determine whether PRQ’s pseudo-random codebooks can match structured and data-calibrated alternatives without explicit codebook storage or data-dependent codebook construction.

Table 3 specifies the weight tensors quantized in each model. PRQ, CLVQ, E8P, and K-means use a max-based FP8 scale per 128 weights, while IQ formats and NVFP4 retain their native scaling. We evaluate knowledge, scientific reasoning, code generation, tool use, and scientific coding using MMLU-Pro (Hendrycks et al., 2021), GPQA (Rein et al., 2024), LiveCodeBench (Jain et al., 2025), Tau2 (Barres et al., 2025), and SciCode (Tian et al., 2024), respectively.

_Table 2._ Post-training quantization of different formats. Each entry is the mean of five benchmarks (MMLU-Pro, GPQA Diamond, LiveCodeBench, Tau2, and SciCode). _Codebook shape_ is the codebook dimension each method must keep and look up at decode time (entries $\times$ dimension); PRQ regenerates its codewords from the index and stores none. Best quantized result per bit width in bold.

| Bits | Method | Stored Codebook Shape | Super 3.5 | Lightning 3.5 | Gemma 4 26B | Qwen Flash-Next | Qwen 27B | DeepSeek V4 Flash | Mean |
|---|---|---|---|---|---|---|---|---|---|
| 16 | Baseline | – | 77.1 | 67.7 | 69.9 | 80.6 | 78.4 | 78.7 | 75.4 |
| 4.5 | NVFP4 | none | 76.8 | 67.7 | 69.3 | 80.7 | 78.1 | 78.0 | 75.1 |
| 3.06 | HIGGS | 64$\times$2 | 76.5 | **66.7** | **69.5** | 80.5 | 76.8 | **78.8** | 74.8 |
| 3.06 | IQ3 XXS | 256$\times$4 | 76.3 | 65.9 | 69.4 | 80.0 | 73.9 | 78.5 | 74.0 |
| 3.06 | K-means | 4096$\times$4 | 76.2 | 66.4 | 68.4 | **81.0** | **77.6** | 78.1 | 74.6 |
| 3.06 | **PRQ-3 (ours)** | none | **76.7** | **66.7** | 69.4 | 80.1 | 77.5 | 78.2 | 74.7 |
| 2.06 | E8P | 256$\times$8 | 74.7 | 62.8 | 64.2 | 78.1 | 65.1 | 68.9 | 69.0 |
| 2.06 | HIGGS | 256$\times$4 | 75.5 | 63.1 | 64.4 | 77.7 | 59.7 | 53.8 | 65.7 |
| 2.06 | K-means | 65536$\times$8 | 75.3 | **63.5** | 64.0 | 78.3 | **70.1** | **78.0** | 71.5 |
| 2.06 | IQ2 XXS | 256$\times$8 | 74.4 | 58.8 | 64.8 | 75.2 | 30.8 | 55.4 | 59.9 |
| 2.06 | **PRQ-2 (ours)** | none | **75.6** | 62.7 | **65.2** | **79.3** | 65.8 | 74.9 | 70.6 |

_Table 3._ Weights quantized in each model. Only weights are quantized; attention, embeddings, the output head, normalization layers, routers and shared experts stay in BF16

| Model | Quantized Weights | Quantized Weights (%) |
|---|---|---|
| Nemotron 3.5 Super | Routed experts | 92.8 |
| Nemotron 3.5 Lightning | Routed experts | 93.0 |
| Gemma 4 26B-A4B | All experts | 88.5 |
| Qwen 3.8 Flash-Next | Routed experts | 68.1 |
| DeepSeek V4 Flash | Routed experts | 97.4 |
| Qwen 3.8 27B | All MLP layers | 62.6 |

Table 2 compares the formats across six models. At 3 bits, PRQ, HIGGS, and K-means achieve similar average accuracy, all within one percentage point of the full-precision baseline. PRQ thus matches structured and learned codebooks without explicit codebook storage. At 2 bits, performance varies more substantially across codebooks and models. PRQ ranks first on three of the six models and second overall, within one percentage point of a K-means calibrated codebook with the same number of entries and vector dimension. The K-means codebook contains 65,536 eight-dimensional BF16 codewords, requiring 1 MiB of storage and a lookup for each decoded vector. PRQ instead reconstructs each codeword in registers with a single integer multiply-add, avoiding codebook storage and lookup overhead. E8P, HIGGS, and IQ2 XXS exhibit larger accuracy drops on Qwen3.8-27B and DeepSeek-V4 Flash. These results show that PRQ remains competitive at 2 bits despite its inexpensive decoding and composability with the fastest available 4 bit MMA instructions.

Table 4 reports results across seven benchmarks for Nemotron 3.5 Super as well as run-to-run variation noise. At 3 bits, all formats perform similarly and remain close to full precision. At 2 bits, PRQ leads on four benchmarks and achieves a mean score close to HIGGS. Its lower scores on Tau2 and SWE-bench Verified are comparable to the observed run-to-run variability. At 1 bit, the accuracy gap between codebooks becomes larger, and the accuracy significantly degrades compared to the BF16 model. Section 4.2 evaluates accuracy recovery through quantization-aware distillation. Per-benchmark results for the other models, and results with microblock scaling (block size 16), are in Appendix B.

_Table 4._ Per-benchmark results for Nemotron 3.5 Super. Mean is over the seven benchmarks to its left;<sup>‡</sup>: mean over six benchmarks. $\pm$ is the standard deviation across repeat runs. Best quantized result per bit width in bold.

| Bits | Method | MMLU-Pro | GPQA | LCB | Tau2 | SciCode | IFBench | SWE-V | Mean |
|---|---|---|---|---|---|---|---|---|---|
| 16 | Baseline | 87.3$\pm$0.3 | 90.2$\pm$1.1 | 88.7$\pm$0.8 | 71.9$\pm$1.9 | 47.3$\pm$2.1 | 72.8$\pm$1.8 | 70.2$\pm$2.0 | 75.5$\pm$0.6 |
| 4.5 | NVFP4 | 87.3$\pm$0.3 | 89.8$\pm$1.0 | 87.9$\pm$0.2 | 71.8$\pm$1.1 | 47.2$\pm$1.8 | 72.2$\pm$1.7 | 69.8$\pm$2.1 | 75.2$\pm$0.5 |
| 3.06 | HIGGS | **87.5$\pm$0.3** | 88.9$\pm$2.0 | 87.5$\pm$0.5 | 71.5$\pm$1.5 | **46.9$\pm$0.9** | 73.0$\pm$1.1 | **70.1$\pm$2.0** | **75.1$\pm$0.5** |
| 3.06 | IQ3 XXS | 87.0$\pm$0.3 | 89.6$\pm$1.1 | 86.3$\pm$1.0 | 71.9$\pm$2.5 | 46.6$\pm$3.1 | 72.4$\pm$1.7 | 70.0$\pm$2.0 | 74.8$\pm$0.7 |
| 3.06 | K-means | 87.0$\pm$0.3 | 89.2$\pm$1.2 | 87.7$\pm$0.5 | **72.1$\pm$2.9** | 45.1$\pm$2.6 | **73.5$\pm$0.9** | 68.4$\pm$2.1 | 74.7$\pm$0.7 |
| 3.06 | **PRQ-3 (ours)** | 87.4$\pm$0.3 | **89.7$\pm$1.0** | **88.0$\pm$0.3** | 71.9$\pm$1.6 | 46.6$\pm$1.7 | 71.3$\pm$1.7 | 69.0$\pm$2.1 | 74.8$\pm$0.5 |
| 2.06 | E8P | 86.1$\pm$0.3 | 86.8$\pm$1.3 | 83.8$\pm$0.6 | 70.7$\pm$1.2 | 45.8$\pm$1.9 | **73.2$\pm$1.6** | 67.4$\pm$2.1 | 73.4$\pm$0.5 |
| 2.06 | HIGGS | 86.2$\pm$0.3 | 87.9$\pm$1.3 | 84.1$\pm$0.6 | **73.9$\pm$2.9** | 45.3$\pm$2.6 | 71.5$\pm$1.5 | **70.0$\pm$2.0** | **74.1$\pm$0.7** |
| 2.06 | K-means | 86.3$\pm$0.3 | 88.3$\pm$0.5 | 85.1$\pm$0.7 | 73.6$\pm$3.5 | 43.3$\pm$1.6 | 72.0$\pm$1.3 | 66.8$\pm$2.1 | 73.6$\pm$0.7 |
| 2.06 | IQ2 XXS | 86.0$\pm$0.3 | 87.0$\pm$1.4 | 82.2$\pm$0.8 | 72.2$\pm$2.0 | 44.6$\pm$2.5 | 70.8$\pm$1.3 | 67.8$\pm$2.1 | 73.0$\pm$0.6 |
| 2.06 | **PRQ-2 (ours)** | **86.5$\pm$0.3** | **89.0$\pm$1.2** | **85.5$\pm$0.9** | 70.3$\pm$0.9 | **46.8$\pm$2.4** | 72.1$\pm$2.2 | 67.8$\pm$2.1 | 74.0$\pm$0.6 |
| 1.06 | E8 | 70.2$\pm$0.4 | 50.3$\pm$3.2 | 43.0$\pm$0.8 | 45.2$\pm$2.0 | 26.2$\pm$2.1 | 53.0$\pm$1.3 | – | 48.0$\pm$0.8<sup>‡</sup> |
| 1.06 | K-means | **77.3$\pm$0.4** | **64.0$\pm$2.7** | **53.7$\pm$2.5** | **55.2$\pm$2.4** | **36.1$\pm$2.4** | **66.1$\pm$2.0** | – | 58.7$\pm$0.9<sup>‡</sup> |
| 1.06 | **PRQ-1 (ours)** | 71.6$\pm$0.4 | 48.3$\pm$2.1 | 48.2$\pm$0.5 | 45.4$\pm$3.1 | 28.5$\pm$2.7 | 57.1$\pm$1.8 | – | 49.9$\pm$0.8<sup>‡</sup> |

_Figure 3._ Quantization-aware distillation results for Nemotron-3 family of models. 1-bit PRQ Super lies on the Pareto frontier and achieves 17% higher relative accuracy than a higher-precision Nano model at a comparable compressed size.

### 4.2. Quantization-Aware Distillation Results

We evaluate whether quantization-aware distillation (QAD) (Xin et al., 2026) can recover accuracy lost under PTQ and enable effective 1-bit compression. A high-precision teacher supervises a low-bit student whose weights are quantized during the forward pass. The training objective combines next-token prediction with a distillation loss that aligns the student’s output distribution with the teacher’s. We additionally use a Jaccard-based objective to encourage overlap between their top-$k$ token sets. Each student is trained on 10B–20B tokens.

To explore the accuracy–model-size Pareto frontier, we apply QAD to Nemotron-3 Nano, a 30B-parameter MoE with 3B active parameters (Blakeman et al., 2025), and Nemotron-3 Super, a 120B-parameter MoE with 12B active parameters (Chandiramani et al., 2026). We train Nano using eight formats spanning 1–4 bits per weight, and Super using PRQ1b, PRQ2b, and NVFP4. Figure 3 shows the resulting trade-offs.

Among the evaluated configurations, 1-bit PRQ Super lies on the accuracy–model-size Pareto frontier. It achieves 17% higher relative accuracy than a higher precision Nano, demonstrating the benefit of allocating a similar memory budget to a larger model at lower precision. This extends the observed Pareto frontier to 1 bit per weight, beyond the operating points at 2 bits and above reported by ParetoQ (Liu et al., 2025) and QuIP# (Tseng et al., 2024a).

After QAD, vector formats at the same nominal bitrate achieve similar mean scores at 2 and 3 bits. PRQ therefore retains competitive accuracy while avoiding explicit codebook storage and using lightweight decoding. Per-benchmark results for the trained models appear in Appendix Table 20.

### 4.3. Comparison to Literature

We evaluate PRQ on Llama-2 7B and compare with published results for prior weight compression methods. Table 5 summarizes WikiText perplexity and downstream task accuracy. At 3 bits per weight, PRQ achieves competitive perplexity and the highest reported accuracy on all five downstream tasks among the compared methods. At 2 bits per weight, PRQ outperforms other VQ formats on most baselines. Moreover, microscaling significantly improves PRQ’s perplexity and most downstream scores while modestly increasing its effective bitrate. Overall, PRQ provides competitive compression quality without explicit codebook storage or lookup-based decoding. Since baseline results are drawn from their respective papers and may differ in evaluation protocols and fine-tuning settings, this comparison complements the controlled codebook evaluation in Section 4.1.

_Table 5._ Quantization methods across benchmarks on Llama-2 7B. Entries marked with “–” were not reported in the corresponding papers.

| Method | Bits | WikiText$\downarrow$ | ARC-E$\uparrow$ | ARC-C$\uparrow$ | Winogrande$\uparrow$ | BoolQ$\uparrow$ | PiQA$\uparrow$ |
|---|---|---|---|---|---|---|---|
| BF16 | 16 | 5.1101 | 73.74 | 45.05 | 69.3 | 79.39 | 78.73 |
| AWQ | 3 | 24 | – | – | – | – | – |
| OMNIQuant | 3 | 6.58 | 62.6 | 35.3 | 63.6 | – | 73.6 |
| AQLM | 3 | **5.46** | 67.8 | 38.7 | – | – | 76.6 |
| QUIP# NO FT | 3 | 5.6 | 53.1 | 37.7 | 67.6 | 70.6 | 76.7 |
| SeedLM | 3 | 6.6 | 69.87 | 41.21 | 66.3 | 74.28 | – |
| HIGGS | 3.25 | 5.559 | – | – | – | – | – |
| LO-BCQ | 3.375 | 5.79 | – | – | – | – | – |
| LO-BCQ | 3.5 | 5.72 | – | – | – | – | – |
| **PRQ-3 (Ours)** | **3.06** | 5.5618 | **71.17** | **43.09** | **68.19** | **75.93** | **78.35** |
| OMNIQuant | 2 | 37.4 | 35.2 | 21.6 | 51.5 | – | 57.5 |
| QUIP# (NO FT) | 2 | 8.22 | 42.8 | 32.5 | **62.4** | 62.3 | 71.2 |
| Quip (FT) | 2 | – | 26 | 19.4 | 51.8 | 54.6 | – |
| HIGGS | 2 | 8.637 | – | – | – | – | – |
| **PRQ-2 (Ours)** | 2.0625 | **8.1813** | **55.89** | **32.85** | 56.35 | **62.63** | **71.22** |
| LO-BCQ | 2.375 | 8.02 | – | – | – | – | – |
| **PRQ-2 (Ours)** | 2.125 | **7.8042** | 57.45 | 34.64 | 60.62 | 68.1 | 73.01 |
| **PRQ-2 (Ours)** | 2.25 | **7.3681** | 60.06 | 35.49 | 63.85 | 72.17 | 73.01 |

## 5. Kernel Design and Performance

To analyze the performance benefits of weight compression using PRQ, we implement fused matrix-multiply kernels that read PRQ seeds, decode them to vectors, and do the multiplication in a single pass. Then we profile the kernels on DGX Spark (NVIDIA), a local-AI system whose unified memory makes weight traffic the limiting resource.

### 5.1. Kernel Design

Our fused GEMM kernels target the SM 120 architecture of DGX Spark and are written in CuTe DSL (Thakkar et al., 2025). Only the compact representation reaches shared memory: seeds, one FP8 scale per 128 weights, and activations. Each warp expands its seeds directly into the FP4 operand registers of the block-scaled tensor-core instruction, so there is no expanded weight buffer and no codebook lookup.

Decoding costs one 32-bit integer multiply-add per seed: $z = (1664525 s + 1013904223) \bmod 2^{32}$ yields eight FP4 weights for PRQ2 and four for PRQ3. PRQ1 uses two such multiply-adds with different constants to produce sixteen weights, avoiding a 64-bit multiply. The scale is replicated to the tensor cores’ 16-element granularity in registers. Each kernel has an _A4_ variant for NVFP4 activations and an _A16_ variant for BF16 activations, and tile shapes are tuned per matrix shape and token count.

### 5.2. Kernel Performance

**Setup.** We benchmark the standalone kernels on DGX Spark, timing the two MLP projections of one expert from each of five models (Nemotron 3.5 Super and Lightning, Gemma 4 26B, Qwen 3.8 Flash-Next and DeepSeek V4 Flash; shapes in Table 22) for $T = 1$ to 4096 tokens per call, which covers both the bandwidth-bound and the compute-bound regime. Variants with FP4 activations (A4) are compared with the CUTLASS NVFP4 kernel, and variants with BF16 activations (A16) with BF16 torch.mm. We report the median latency over repeated runs, summed over the two projections.

**Bandwidth-bound regime.** Table 6 summarizes the results. At one token, the regime of autoregressive decoding, the GEMM is bound by how fast weights can be read, and the speedup grows with the reduction in weight bytes relative to NVFP4 ($4.2\times$, $2.2\times$ and $1.5\times$ for PRQ1, PRQ2 and PRQ3): PRQ1 is 2.2–3.7$\times$ faster, PRQ2 1.6–2.3$\times$ and PRQ3 1.5–1.7$\times$. The ordering PRQ1 $>$ PRQ2 $>$ PRQ3 holds for every model up to 32 tokens, which shows that the register decode does not erase the bandwidth saving even at one bit per weight. Against the BF16 torch.mm baseline the gain is larger, up to 9.7$\times$ for PRQ1.

_Table 6._ Kernel speedup on DGX Spark: range over five models of the combined latency of the two MLP projections. A4 kernels are compared with NVFP4, A16 kernels with BF16.

| Tokens | PRQ1 | PRQ2 | PRQ3 |
|---|---|---|---|
| _FP4 activations, speedup over NVFP4_ | | | |
| 1 | 2.16–3.72 | 1.63–2.33 | 1.47–1.68 |
| 32 | 2.17–3.66 | 1.75–2.33 | 1.49–1.67 |
| 128 | 1.24–2.81 | 1.16–2.10 | 0.93–1.51 |
| 512 | 1.22–1.47 | 1.19–1.36 | 1.13–1.22 |
| 4096 | 1.08–1.25 | 1.02–1.20 | 1.00–1.21 |
| _BF16 activations, speedup over BF16_ | | | |
| 1 | 3.74–9.66 | 3.24–6.38 | 2.63–4.68 |
| 32 | 2.64–8.22 | 2.40–6.44 | 2.20–4.75 |
| 128 | 2.50–3.23 | 2.36–3.15 | 2.12–2.98 |
| 512 | 1.30–1.60 | 1.31–1.47 | 1.28–1.60 |
| 4096 | 1.07–1.34 | 0.92–1.38 | 0.97–1.18 |

**Compute-bound regime.** With more tokens each weight is reused across more activations and the kernel becomes compute-bound. At 512 tokens all three formats remain 1.1–1.5$\times$ faster than NVFP4, and at 4096 tokens PRQ1 remains faster than NVFP4 on every model (1.08–1.25$\times$). PRQ falls below parity in only 5 of the 180 measured cases, by at most 8%, all at 128 tokens or more. PRQ is thus substantially faster in the bandwidth-bound regime that governs token generation and at least on par with the NVFP4 and BF16 baselines elsewhere.

_Figure 4._ End-to-end performance on DGX Spark, normalized to NVFP4 (dashed line); higher is better. Top: time-to-first-token speedup against input length. Bottom: generation throughput against batch size. Nemotron 3.5 Super does not fit in memory in BF16.

### 5.3. End-to-End Performance

**Setup.** We integrate the kernels into vLLM and measure time to first token (TTFT) and output tokens per second (TPS) on DGX Spark for three models: Gemma 4 26B-A4B, Qwen 3.8 27B and Nemotron 3.5 Super, quantizing the layers listed in Table 3. We compare BF16, NVFP4, IQ2, PRQ2 and PRQ1 over input lengths of 1K to 128K tokens with 4K output tokens, and over batch sizes 2 to 16.

**Faster generation than NVFP4 and BF16.** Figure 4 shows the results relative to NVFP4. PRQ raises generation throughput most where the quantized weights dominate what is read per token. On Qwen 3.8 27B, where every MLP is quantized, PRQ2 and PRQ1 deliver 15–27% and 20–38% more tokens per second than NVFP4 across the sweep, and 1.7–2.4$\times$ the throughput of BF16. On Nemotron 3.5 Super, PRQ1 is 13–14% faster than NVFP4 for a single request and up to 31% faster at batch size 4. On Gemma 4, PRQ1 gains 6–8% for a single request and is at parity with NVFP4 at larger batch sizes.

**Faster prefill than IQ2 at the same bit rate.** IQ2 and PRQ2 store weights at the same rate, and their generation throughput is close, with PRQ2 ahead by 6–8% on Qwen 3.8 27B. They differ sharply in prefill. IQ2’s time to first token is 1.2–1.8$\times$ that of PRQ2 at 8K input tokens and 1.06–1.42$\times$ at 128K; on Qwen 3.8 27B it is slower even than BF16. PRQ stays within 5% of NVFP4’s time to first token on Gemma 4 and Qwen 3.8 27B, and lowers it by 11–15% on Nemotron 3.5 Super at 8K to 128K input tokens, because its weights decode directly into FP4 operands and use the same tensor cores.

## 6. Conclusion

We introduced PRQ, a vector quantization format with no stored codebook: weights are short seeds that a linear congruential generator expands into FP4 values inside the matrix multiply. PRQ matches stored-codebook methods at 3 bits per weight and stays within about one point of the explicit calibrated codebook at 2 bits, and with quantization-aware distillation it reaches the Pareto front at 1 bit. On DGX Spark, our kernels are up to 3.7$\times$ faster than NVFP4 and improve end-to-end throughput by up to 38%. An implicit pseudo-random codebook is thus sufficient for accurate low-bit LLM weights, and removing the codebook is what makes them fast.

## Acknowledgements

We thank Rasoul Shafipour and Charbel Sakr for the discussions. We also thank Asma Kuriparambil Thekkumpate, Suguna Varshini Velury, and Kinjal Patel for their help with evaluations and implementations.

## References

- SOTA 3-bit quants. llama.cpp, GitHub pull request #5196, 2024. URL https://github.com/ggml-org/llama.cpp/pull/5196.
- Arimoto, S. An algorithm for computing the capacity of arbitrary discrete memoryless channels. _IEEE Transactions on Information Theory_, 18(1):14–20, 1972.
- Barres, V., Dong, H., Ray, S., Si, X., and Narasimhan, K. $\tau^2$-Bench: Evaluating conversational agents in a dual-control environment. _arXiv preprint arXiv:2506.07982_, 2025.
- Blackman, D. and Vigna, S. Scrambled linear pseudorandom number generators. _ACM Transactions on Mathematical Software_, 47(4):1–32, 2021. doi: 10.1145/3460772.
- Blahut, R. E. Computation of channel capacity and rate-distortion functions. _IEEE Transactions on Information Theory_, 18(4):460–473, 1972.
- Blakeman, A., Grattafiori, A., Basant, A., Gupta, A., Khattar, A., Renduchintala, A., Vavre, A., Shukla, A., Bercovich, A., Ficek, A., et al. Nemotron 3 nano: Open, efficient mixture-of-experts hybrid Mamba-transformer model for agentic reasoning. _arXiv preprint arXiv:2512.20848_, 2025.
- Chandiramani, A., Blakeman, A., Olaoye, A., Gupta, A., Somasamudramath, A., Khattar, A., Adesoba, A., Renduchintala, A., Asif, A., Agrawal, A., et al. Nemotron 3 super: Open, efficient mixture-of-experts hybrid Mamba-transformer model for agentic reasoning. _arXiv preprint arXiv:2604.12374_, 2026.
- Chee, J., Cai, Y., Kuleshov, V., and De Sa, C. QuIP: 2-bit quantization of large language models with guarantees. In _Advances in Neural Information Processing Systems_, volume 36, 2023.
- Chee, J., Backurs, A., Heck, R., Zhang, L., Kulkarni, J., Rothvoss, T., and Gopi, S. DiscQuant: A quantization method for neural networks inspired by discrepancy theory. In _Conference on Learning Theory (COLT)_, pp. 924–951, 2025.
- Conway, J. H. and Sloane, N. J. A. _Sphere Packings, Lattices and Groups_, volume 290. Springer Science & Business Media, 2013.
- Darvish Rouhani, B., Zhao, R., More, A., Hall, M., Khodamoradi, A., Deng, S., Choudhary, D., Cornea, M., Dellinger, E., Denolf, K., Stosic, D., Elango, V., Golub, M., Heinecke, A., James-Roxby, P., Jani, D., Kolhe, G., Langhammer, M., Li, A., Melnick, L., Mesmakhosroshahi, M., Rodriguez, A., Schulte, M., Shafipour, R., Shao, L., Siu, M., Dubey, P., Micikevicius, P., Naumov, M., Verrilli, C., Wittig, R., Burger, D., and Chung, E. Microscaling data formats for deep learning. _arXiv preprint arXiv:2310.10537_, 2023.
- DeepSeek-AI. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. _Nature_, 645(8081):633–638, 2025. doi: 10.1038/s41586-025-09422-z.
- Egiazarian, V., Panferov, A., Kuznedelev, D., Frantar, E., Babenko, A., and Alistarh, D. Extreme compression of large language models via additive quantization. In _International Conference on Machine Learning_, 2024.
- Egiazarian, V., Castro, R. L., Kuznedelev, D., Panferov, A., Kurtic, E., Pandit, S., Marques, A., Kurtz, M., Ashkboos, S., Hoefler, T., and Alistarh, D. Bridging the gap between promise and performance for microscaling FP4 quantization. _arXiv preprint arXiv:2509.23202_, 2026.
- Elangovan, R., Sakr, C., Raghunathan, A., and Khailany, B. BCQ: Block clustered quantization for 4-bit (W4A4) LLM inference. _Transactions on Machine Learning Research_, 2025.
- Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. GPTQ: Accurate post-training quantization for generative pre-trained transformers. In _International Conference on Learning Representations_, 2023.
- Gray, R. and Neuhoff, D. Quantization. _IEEE Transactions on Information Theory_, 44(6):2325–2383, 1998. doi: 10.1109/18.720541.
- Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. Measuring massive multitask language understanding. In _International Conference on Learning Representations_, 2021.
- Hoffmann, J., Borgeaud, S., Mensch, A., Buchatskaya, E., Cai, T., Rutherford, E., de Las Casas, D., Hendricks, L. A., Welbl, J., Clark, A., et al. Training compute-optimal large language models. In _Advances in Neural Information Processing Systems_, volume 35, 2022.
- ikawrakow. SOTA 2-bit quants. llama.cpp, GitHub pull request #4773, 2024. URL https://github.com/ggml-org/llama.cpp/pull/4773.
- Jain, N., Han, K., Gu, A., Li, W.-D., Yan, F., Zhang, T., Wang, S., Solar-Lezama, A., Sen, K., and Stoica, I. LiveCodeBench: Holistic and contamination free evaluation of large language models for code. In _International Conference on Learning Representations_, 2025.
- Jhunjhunwala, A., Srivastava, A. A., Gupta, A., Garg, A., Khattar, A., Wildish, A., Rajfer, A., Renduchintala, A., Asif, A., Miranda, A. F., et al. Nemotron 3.5 super and lightning: Open, efficient mixture-of-experts hybrid mamba-transformer models for agentic ai. _arXiv preprint arXiv:2610.38095_, 2026.
- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., and Narasimhan, K. Swe-bench: Can language models resolve real-world github issues? In _International Conference on Learning Representations_, volume 2024, pp. 54107–54157, 2024.
- Kaplan, I. and Ordentlich, O. High-rate nested-lattice quantized matrix multiplication with small lookup tables. In _IEEE International Symposium on Information Theory (ISIT)_, 2025.
- Knuth, D. E. _The Art of Computer Programming: Sorting and Searching, volume 3_. Addison-Wesley Professional, 1998.
- Knuth, D. E. _The Art of Computer Programming: Seminumerical Algorithms, Volume 2_. Addison-Wesley Professional, 2014.
- Lapidoth, A. On the role of mismatch in rate distortion theory. _IEEE Transactions on Information Theory_, 43(1):38–47, 1997.
- Lifar, E., Savkin, S., Ordentlich, O., and Polyanskiy, Y. WaterSIC: Information-theoretically (near) optimal linear layer quantization. _arXiv preprint arXiv:2603.04956_, 2026.
- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., and Han, S. AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. In _Proceedings of Machine Learning and Systems (MLSys)_, volume 6, pp. 87–100, 2024.
- Liu, A., Feng, B., Wang, B., Wang, B., Liu, B., Zhao, C., Deng, C., Ruan, C., Dai, D., Guo, D., et al. DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model. _arXiv preprint arXiv:2405.04434_, 2024.
- Liu, Z., Zhao, C., Huang, H., Chen, S., Zhang, J., Zhao, J., Roy, S., Jin, L., Xiong, Y., Shi, Y., et al. ParetoQ: Improving scaling laws in extremely low-bit LLM quantization. In _Advances in Neural Information Processing Systems_, 2025.
- Malinovskii, V., Panferov, A., Ilin, I., Guo, H., Richtárik, P., and Alistarh, D. Pushing the limits of large language model quantization via the linearity theorem. In _Annual Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)_, 2025.
- Marcellin, M. W. and Fischer, T. R. Trellis coded quantization of memoryless and gauss-markov sources. _IEEE transactions on communications_, 38(1):82–93, 1990.
- Micikevicius, P., Stosic, D., Burgess, N., Cornea, M., Dubey, P., Grisenthwaite, R., Ha, S., Heinecke, A., Judd, P., Kamalu, J., Mellempudi, N., Oberman, S., Shoeybi, M., Siu, M., and Wu, H. FP8 formats for deep learning. _arXiv preprint arXiv:2209.05433_, 2022.
- Nagel, M., Amjad, R. A., van Baalen, M., Louizos, C., and Blankevoort, T. Up or down? adaptive rounding for post-training quantization. In _International Conference on Machine Learning_, 2020.
- Nagel, M., Fournarakis, M., Amjad, R. A., Bondarenko, Y., van Baalen, M., and Blankevoort, T. A white paper on neural network quantization. _arXiv preprint arXiv:2106.08295_, 2021.
- NVIDIA. NVIDIA DGX Spark. https://www.nvidia.com/en-gb/products/workstations/dgx-spark/ (accessed December 7, 2026).
- NVIDIA. Programming Tensor Cores in CUDA 9, October 2017. URL https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/.
- NVIDIA. Introducing NVFP4 for Efficient and Accurate Low-Precision Inference, June 2025. URL https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/.
- NVIDIA. NeMo Evaluator SDK: Scalable, reproducible evaluation of AI models, 2026. URL https://github.com/NVIDIA-NeMo/evaluator.
- Olver, F. W. J., Daalhuis, A. B. O., Lozier, D. W., Schneider, B. I., Boisvert, R. F., Clark, C. W., Miller, B. R., Saunders, B. V., Cohl, H. S., and McClain, M. A. NIST digital library of mathematical functions, 2024. URL https://dlmf.nist.gov/. Release 1.2.3.
- O’Neill, M. E. PCG: A family of simple fast space-efficient statistically good algorithms for random number generation. Technical Report HMC-CS-2014-0905, Harvey Mudd College, 2014.
- Ordentlich, O. and Polyanskiy, Y. High-rate quantized matrix multiplication: Theory and practice. _arXiv preprint arXiv:2601.17187_, 2026.
- Pages, G. and Printems, J. Optimal quadratic quantization for numerics: The Gaussian case. _Monte Carlo Methods and Applications_, 9(2):135–165, 2003. doi: 10.1515/156939603322663321.
- Park, G., Bae, J., Kim, B., Ryu, J., Kim, H., Kwon, S. J., Lee, D., et al. CodeGEMM: A codebook-centric approach to efficient GEMM in quantized LLMs. _arXiv preprint arXiv:2512.17970_, 2025.
- Polyanskiy, Y. and Wu, Y. _Information Theory: From Coding to Learning_. Cambridge University Press, Cambridge, 2025.
- Pook-Kolb, D., Agrell, E., and Allen, B. Optimized lattice quantizers in dimensions up to 16. _IEEE Transactions on Information Theory_, 2025. early access, doi:10.1109/TIT.2025.3544413.
- Press, W. H., Teukolsky, S. A., Vetterling, W. T., and Flannery, B. P. _Numerical Recipes: The Art of Scientific Computing_. Cambridge University Press, 3rd edition, 2007. ISBN 978-0-521-88068-8.
- Pyatkin, V., Malik, S., Graf, V., Ivison, H., Huang, S., Dasigi, P., Lambert, N., and Hajishirzi, H. Generalizing verifiable instruction following. In _Advances in Neural Information Processing Systems_, 2025.
- Qiu, Z., Wang, Z., Li, X., Li, Y., Xu, Y., Wang, Y., Zhang, H., Men, R., Mao, B., Zhang, C., et al. On the design of qwen3.8-next architecture: Evaluation, efficiency, and training stability. _arXiv preprint arXiv:2608.30320_, 2026.
- Rein, D., Hou, B. L., Stickland, A. C., Petty, J., Pang, R. Y., Dirani, J., Michael, J., and Bowman, S. R. GPQA: A graduate-level Google-proof q&a benchmark. In _Conference on Language Modeling (COLM)_, 2024.
- Robbins, H. A remark on Stirling’s formula. _The American Mathematical Monthly_, 62(1):26–29, 1955. doi: 10.2307/2308012.
- Savkin, S., Porat, E., Ordentlich, O., and Polyanskiy, Y. NestQuant: Nested lattice quantization for matrix products and LLMs. In _International Conference on Machine Learning_, pp. 53042–53062, 2025.
- Shafipour, R., Harrison, D., Horton, M., Marker, J., Bedayat, H., Mehta, S., Rastegari, M., Najibi, M., and Naderiparizi, S. SeedLM: Compressing LLM weights into seeds of pseudo-random generators. In _International Conference on Learning Representations_, 2025.
- Shannon, C. E. Coding theorems for a discrete source with a fidelity criterion. _IRE Nat. Conv. Rec._, 4:142–163, 1959.
- Shao, W., Chen, M., Zhang, Z., Xu, P., Zhao, L., Li, Z., Zhang, K., Gao, P., Qiao, Y., and Luo, P. OmniQuant: Omnidirectionally calibrated quantization for large language models. In _International Conference on Learning Representations_, 2024.
- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q. V., Hinton, G. E., and Dean, J. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. In _International Conference on Learning Representations_, 2017.
- Team, G., Abd, S. E., Aggarwal, V., Algayres, R., Andreev, A., Bachem, O., Ballantyne, I., Brick, C., Cărbune, V., Casbon, M., et al. Gemma 4 technical report. _arXiv preprint arXiv:2607.02770_, 2026.
- Thakkar, V., Cecka, C., Shah, T., Shah, J., VanKoughnett, P., and Asai, R. CUTLASS 3.x: Orthogonal, reusable, and composable abstractions for GEMM kernel design. NVIDIA Technical Blog, July 2025. URL https://developer.nvidia.com/blog/cutlass-3-x-orthogonal-reusable-and-composable-abstractions-for-gemm-kernel-design/.
- Tian, M., Gao, L., Zhang, S. D., Chen, X., Fan, C., Guo, X., Haas, R., Ji, P., Krongchon, K., Li, Y., et al. SciCode: A research coding benchmark curated by scientists. _Advances in Neural Information Processing Systems_, 37:30624–30650, 2024.
- Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., Bashlykov, N., Batra, S., Bhargava, P., Bhosale, S., et al. Llama 2: Open foundation and fine-tuned chat models. In _International Conference on Learning Representations_, 2024.
- Tseng, A., Chee, J., Sun, Q., Kuleshov, V., and De Sa, C. QuIP#: Even better LLM quantization with Hadamard incoherence and lattice codebooks. In _International Conference on Machine Learning_, 2024a.
- Tseng, A., Sun, Q., Hou, D., and De Sa, C. QTIP: Quantization with trellises and incoherence processing. In _Advances in Neural Information Processing Systems_, volume 37, pp. 59597–59620, 2024b.
- van Baalen, M., Kuzmin, A., Nair, S. S., Ren, Y., Mahurin, E., Patel, C., Subramanian, S., Lee, S., Nagel, M., Soriaga, J., and Blankevoort, T. FP8 versus INT8 for efficient deep learning inference. _arXiv preprint arXiv:2303.17951_, 2023.
- van Baalen, M., Kuzmin, A., Koryakovskiy, I., Nagel, M., Couperus, P., Bastoul, C., Mahurin, E., Blankevoort, T., and Whatmough, P. GPTVQ: The blessing of dimensionality for LLM quantization. In _ICML 2024 Workshop on Efficient Systems for Foundation Models (ES-FoMo-II)_, 2024.
- van der Ouderaa, T. F. A., van Baalen, M., Whatmough, P., and Nagel, M. Leech lattice vector quantization for efficient LLM compression. _arXiv preprint arXiv:2603.11021_, 2026.
- Xin, M., Priyadarshi, S., Xin, J., Kartal, B., Vavre, A., Kuriparambil Thekkumpate, A., Chen, Z., Mahabaleshwarkar, A. S., Shahaf, I., Bercovich, A., Patel, K., Velury, S. V., Luo, C., Cheng, Z., Chen, J., Yu, C.-H., Ping, W., Rybakov, O., Tajbakhsh, N., Olabiyi, O., Stosic, D., Wu, D., Han, S., Chung, E., Turuvekere Sreenivas, S., Catanzaro, B., Suhara, Y., Blankevoort, T., and Mao, H. Quantization-aware distillation for NVFP4 inference accuracy recovery. _arXiv preprint arXiv:2601.20088_, 2026.
- Xu, A., Lin, B., Xue, B., Wang, B., Xu, B., Wu, B., Zhang, B., Lin, C., Dong, C., Ling, C., et al. Deepseek-v4: Towards highly efficient million-token context intelligence. _arXiv preprint arXiv:2606.19348_, 2026.
- Yang, L., Dao, T., Netravali, R., Saha, R., and Balın, M. F. Sealkv: Accurate low-bit kv compression for faster llm inference. _arXiv preprint arXiv:2612.02036_, 2026.
- Yuan, Z., Shang, Y., Zhou, Y., Dong, Z., Zhou, Z., Xue, C., Wu, B., Li, Z., Gu, Q., Lee, Y. J., et al. LLM inference unveiled: Survey and roofline model insights. _arXiv preprint arXiv:2402.16363_, 2024.
- Zador, P. Asymptotic quantization error of continuous signals and the quantization dimension. _IEEE Transactions on Information Theory_, 28(2):139–149, 1982.

## A. Method

### A.1. Weight Distortion and Gaussian Rate–Distortion

Consider a linear layer with weight matrix $W \in \mathbb{R}^{d \times a}$ and activation vector $X \in \mathbb{R}^{d \times 1}$, producing output $Y = X^\top W$. Since columns of $W$ can be quantized independently without loss of generality for $d \gg 1$ (Ordentlich & Polyanskiy, 2026, Section IV), we analyze distortion for a single column $w \in \mathbb{R}^d$:

$$D = \frac{1}{d}\mathbb{E}\left[(X^\top (w - \hat{w}))^2\right] = \frac{1}{d}(w - \hat{w})^\top \Sigma_X (w - \hat{w}), \tag{1}$$

where $\Sigma_X = \mathbb{E}[XX^\top]$. Squared error is justified as a distortion measure by the linearity of quantization error propagation (Malinovskii et al., 2025, Thm. 1), and is the optimization objective used by leading sub-4-bit methods including QuIP# (Tseng et al., 2024a), AQLM (Egiazarian et al., 2024), GPTVQ (van Baalen et al., 2024), QTIP (Tseng et al., 2024b), and WaterSIC (Lifar et al., 2026).

Following the standard analytical model of (Ordentlich & Polyanskiy, 2026; Lifar et al., 2026), we model weight vectors as $w \sim \mathcal{N}(0, I_d)$. While LLM weight distributions are not exactly Gaussian, we verify that the format ranking predicted by this analysis matches measurements on DeepSeek R1 routed expert weights (Section A.8).

Under this model, at high rate the information-theoretic optimum—assuming the decoder knows $\Sigma_X$—is the classical waterfilling solution (cf. (Polyanskiy & Wu, 2025, Section 26.1.2), and (Ordentlich & Polyanskiy, 2026, Section IV) for the exact expression without the high-rate assumption):

$$D^*_{\mathrm{hr}}(R) = (\det \Sigma_X)^{1/d} 2^{-2R}. \tag{2}$$

Without $\Sigma_X$-adaptive encoding or decoding, a standard nearest neighbor vector quantizer can achieve only

$$D_{\mathrm{iso}}(R) = \frac{\operatorname{tr}(\Sigma_X)}{d} 2^{-2R}. \tag{3}$$

The gap between (2) and (3) is precisely the AM–GM gap on the eigenvalues of $\Sigma_X$—the domain of adaptive rounding methods such as GPTQ (Frantar et al., 2023), AdaRound (Nagel et al., 2020), DiscQuant (Chee et al., 2025), and WaterSIC (Lifar et al., 2026), which is orthogonal to our contribution.

Our focus is the _base format_: the vector quantization codebook used _after_ any adaptive rounding. The case $\Sigma_X = cI$ isolates base format quality: (1) reduces to $(c/d)\|w - \hat{w}\|^2$, the constant $c$ cancels in relative comparisons, adaptive rounding provides no benefit, and all accuracy rests on the codebook. The relevant metric is then the normalized Gaussian mean squared error (NMSE):

$$\mathrm{NMSE} = \frac{1}{d}\mathbb{E}\|w - \hat{w}\|^2, \qquad w \sim \mathcal{N}(0, I_d), \tag{4}$$

benchmarked against the Shannon rate–distortion limit $2^{-2R}$ (Shannon, 1959). In the following sections, we use Gaussian NMSE as the guiding metric for format design.

### A.2. Classical Rate–Distortion and Vector Quantization

A vector quantizer maps a source vector $w \in \mathbb{R}^d$ to the nearest codeword in a codebook $C \subset \mathbb{R}^d$ of size $|C| = 2^b$, at rate $R = b/d$ bits per element. For a Gaussian source $w \sim \mathcal{N}(0, I_d)$, Shannon’s rate–distortion function gives the information-theoretic minimum NMSE at any rate (Shannon, 1959):

$$D_{\mathrm{Shannon}}(R) = 2^{-2R}. \tag{5}$$

At high rate, the NMSE of an optimal $d$-dimensional vector quantizer satisfies $D_{\mathrm{VQ}}(R, d) = c_d \cdot 2^{-2R}$ where $c_d \ge 1$ is the Zador–Gersho constant (Zador, 1982) (see (Gray & Neuhoff, 1998, eq. (30)) for a survey). We know that $c_d \to 1$ as $d \to \infty$ (Shannon, 1959). Shannon’s random coding argument shows that this optimality is achieved without structured codebooks:

**Theorem A.1** (Shannon (Shannon, 1959)). _Let $w \sim \mathcal{N}(0, I_d)$ and let $C = \{c_1, \ldots, c_{2^b}\}$ with each $c_i \overset{\mathrm{i.i.d.}}{\sim} \mathcal{N}(0, (1 - 2^{-2b/d}) I_d)$. Define the nearest-neighbor quantizer $q(w) = \arg\min_{c \in C} \|w - c\|^2$. Then for any fixed rate $R = b/d > 0$ and any fixed $\epsilon > 0$,_

$$\Pr\left(\frac{1}{d}\|w - q(w)\|^2 > 2^{-2R} + \epsilon\right) \to 0 \quad \text{as } d \to \infty, \tag{6}$$

_where the probability is over both $w$ and $C$._

See (Polyanskiy & Wu, 2025, Ch. 24–25) for a modern treatment. The practical significance of Theorem A.1 is that optimal algebraic structure is unnecessary: at sufficient dimension, a random codebook suffices. The key question is how quickly the convergence occurs, and whether the required dimension is practically achievable—which we address in the following sections.

### A.3. Random Codebooks vs. Structured Quantizers

Theorem A.1 guarantees that random codebooks achieve the Shannon bound as $d \to \infty$, but does not specify how quickly. To quantify the finite-dimensional gap, we decompose the Zador–Gersho constant $c_d$ from the previous section.

At high rate, the Gaussian NMSE of a $d$-dimensional quantizer factorizes as (Gray & Neuhoff, 1998, eq. (30))

$$\mathrm{NMSE}(R, d) = G_d \cdot \sigma_d \cdot 2^{-2R}, \qquad c_d = G_d \cdot \sigma_d, \tag{7}$$

where $G_d$ is the normalized second moment of the quantizer cells and $\sigma_d = 2\pi\left(1 + \frac{2}{d}\right)^{(d+2)/2}$ is a source-dependent factor common to all quantizers in dimension $d$, computed from the Gaussian density via (Gray & Neuhoff, 1998, eq. (30)). This factorization is asymptotically exact as $R \to \infty$ and provides a sufficiently accurate approximation for $R \ge 2$ (Ordentlich & Polyanskiy, 2026, Section I), (Gray & Neuhoff, 1998).

**Zador’s bounds.** Zador (Zador, 1982) proved asymptotically matching bounds on the normalized second moment:

$$G_d^{\mathrm{lb}} = \frac{\Gamma(d/2 + 1)^{2/d}}{(d + 2)\pi}, \tag{8}$$

$$G_d^{\mathrm{ub}} = \frac{\Gamma(d/2 + 1)^{2/d}\Gamma(1 + 2/d)}{d\pi}, \tag{9}$$

where the lower bound is the sphere packing bound and the upper bound is achieved by random codebooks. For the best known lattice in dimension $d$, the values of $G_d^{\mathrm{lat}}$ are tabulated in (Conway & Sloane, 2013; Pook-Kolb et al., 2025).

Table 7 compares $c_d^{\mathrm{lb}} = G_d^{\mathrm{lb}} \cdot \sigma_d$—a lower bound on the gap-to-Shannon of _any_ quantizer in dimension $d$—with $c_{2d}^{\mathrm{ub}} = G_{2d}^{\mathrm{ub}} \cdot \sigma_{2d}$, the gap achieved by a random codebook in dimension $2d$.

_Table 7._ Dimension doubling from Zador’s bounds: the gap to Shannon ($c_d$) of any quantizer in dimension $d$ vs. a random codebook in dimension $2d$. Best known lattice values from (Conway & Sloane, 2013; Pook-Kolb et al., 2025) shown for reference.

| $d$ | $c_d^{\mathrm{lb}}$ (any quantizer) | $c_d^{\mathrm{lat}}$ (best lattice) | $c_{2d}^{\mathrm{ub}}$ (random) |
|---|---|---|---|
| 4 | 1.59 | 1.62 ($D_4$) | 1.53 |
| 8 | 1.35 | 1.37 ($E_8$) | 1.28 |
| 16 | 1.21 | 1.24 ($\Lambda_{16}$, Barnes–Wall) | 1.15 |
| 24 | 1.15 | 1.17 ($\Lambda_{24}$, Leech) | 1.11 |

In every row, $c_{2d}^{\mathrm{ub}} < c_d^{\mathrm{lb}} \le c_d^{\mathrm{lat}}$: a random codebook in dimension $2d$ achieves lower high-rate Gaussian NMSE than _any possible_ quantizer in dimension $d$, not merely the best known lattice. This is not a coincidence: **Theorem A.2** (Dimension doubling). _For all integers $d \ge 3$,_

$$c_{2d}^{\mathrm{ub}} = G_{2d}^{\mathrm{ub}} \cdot \sigma_{2d} < G_d^{\mathrm{lb}} \cdot \sigma_d = c_d^{\mathrm{lb}}, \tag{10}$$

_where $G_d^{\mathrm{lb}}, G_{2d}^{\mathrm{ub}}$ are Zador’s bounds (8)–(9) and $\sigma_d = 2\pi\left(1 + \frac{2}{d}\right)^{(d+2)/2}$._

The bound $d \ge 3$ is sharp: the inequality reverses at $d = 1$ and $d = 2$.

**Interpretation.** At rate $R$ bits per element, a quantizer in $\mathbb{R}^d$ uses a codebook of $2^{dR}$ vectors, while one in $\mathbb{R}^{2d}$ uses $2^{2dR}$—the _square_ of the codebook size. Theorem A.2 asserts that this exponential increase, deployed as a structureless random codebook, more than compensates for any lattice or codebook engineering in the lower dimension. In the high-rate regime, no vector quantizer in $\mathbb{R}^d$—however carefully designed—can match the Gaussian NMSE of a random codebook in $\mathbb{R}^{2d}$ at the same rate.

### A.4. Proof of Theorem A.2

_Proof._ Define the ratio

$$f(d) \triangleq \frac{c_{2d}^{\mathrm{ub}}}{c_d^{\mathrm{lb}}} = \underbrace{\frac{(d+2)\Gamma(d+1)^{1/d}\Gamma\left(1+\frac{1}{d}\right)}{2d\,\Gamma\left(\frac{d}{2}+1\right)^{2/d}}}_{A(d)} \cdot \underbrace{\frac{\left(1+\frac{1}{d}\right)^{d+1}}{\left(1+\frac{2}{d}\right)^{(d+2)/2}}}_{B(d)}. \tag{11}$$

The theorem asserts $f(d) < 1$ for all integers $d \ge 3$. Taking logarithms:

$$\ln f(d) = \underbrace{\ln\frac{d+2}{2d} + \frac{1}{d}\ln\Gamma(d+1) + \ln\Gamma\left(1+\frac{1}{d}\right) - \frac{2}{d}\ln\Gamma\left(\frac{d}{2}+1\right)}_{\ln A(d)} + \underbrace{(d+1)\ln\left(1+\frac{1}{d}\right) - \frac{d+2}{2}\ln\left(1+\frac{2}{d}\right)}_{\ln B(d)}. \tag{12}$$

We show $\ln f(d) < 0$ by deriving a rigorous upper bound.

**Small $d$ ($4 \le d \le 14$).** Direct computation at 50-digit precision (mpmath) gives $f(3) = 0.9857\ldots$, $f(4) = 0.9620\ldots$, $f(5) = 0.9525\ldots$, $\ldots$, $f(14) = 0.9525$, all strictly less than 1.

**Large $d$ ($d \ge 15$).** Stirling’s series (Olver et al., 2024, §5.11(i)) gives, for all real $x > 0$:

$$\ln\Gamma(x+1) = x\ln x - x + \frac{1}{2}\ln(2\pi x) + \theta(x), \qquad \frac{1}{12x+1} < \theta(x) < \frac{1}{12x}. \tag{13}$$

The upper bound follows from the alternating-series property of the Stirling remainder (Olver et al., 2024, §5.11(ii)); the tighter lower bound is due to Robbins (Robbins, 1955).

We now bound each term in (12).

_Bounding $\ln A(d)$._ Applying (13) to $\Gamma(d+1)$ with the upper bound on $\theta(d)$, and to $\Gamma(d/2+1)$ with the lower bound on $\theta(d/2)$, the leading logarithmic terms combine with the prefactor:

$$\ln\frac{d+2}{2d} + \ln d - \ln\frac{d}{2} = \ln\left(1+\frac{2}{d}\right) \le \frac{2}{d}, \tag{14}$$

where the first equality is algebraic and the inequality is $\ln(1+x) \le x$. The remaining Stirling contributions are:

$$\frac{1}{d}\left[\ln\Gamma(d+1) - d\ln d + d\right] \le \frac{\ln(2\pi d)}{2d} + \frac{1}{12d^2}, \tag{15}$$

$$\frac{2}{d}\left[\ln\Gamma\left(\frac{d}{2}+1\right) - \frac{d}{2}\ln\frac{d}{2} + \frac{d}{2}\right] \ge \frac{\ln(\pi d)}{d} + \frac{2}{d(6d+1)}. \tag{16}$$

For $\ln\Gamma(1+1/d)$, the alternating series (Olver et al., 2024, §5.7(i)) $\ln\Gamma(1+x) = -\gamma x + \sum_{k=2}^{\infty}(-1)^k \zeta(k) x^k/k$ truncated after the positive $k=2$ term gives:

$$\ln\Gamma\left(1+\frac{1}{d}\right) \le -\gamma/d + \pi^2/(12d^2). \tag{17}$$

_Bounding $\ln B(d)$._ Truncating the alternating series $\ln(1+x) = x - x^2/2 + x^3/3 - \cdots$ after a positive term (upper bound) or negative term (lower bound):

$$(d+1)\ln\left(1+\frac{1}{d}\right) \le 1 + \frac{1}{2d} - \frac{1}{6d^2} + \frac{1}{3d^3}, \tag{18}$$

$$\frac{d+2}{2}\ln\left(1+\frac{2}{d}\right) \ge 1 + \frac{1}{d} - \frac{2}{d^2}. \tag{19}$$

_Assembly._ Substituting (14)–(19) into (12), the constant terms from the exponential bounds cancel ($+1-1=0$) and we collect $O(1/d)$ and $O(1/d^2)$ contributions (dropping the negative $-2/(d(6d+1))$ from (16)):

- $O(1/d)$: $\frac{2}{d} + \frac{\ln 2 - \ln\pi}{2d} - \frac{\gamma}{d} + \frac{1}{2d} - \frac{1}{d} - \frac{\ln d}{2d} \le \frac{1.394 - \ln d}{2d}$,
- $O(1/d^2)$ and smaller: $\frac{1}{12d^2} + \frac{\pi^2}{12d^2} - \frac{1}{6d^2} + \frac{2}{d^2} + \frac{1}{3d^3} \le \frac{3}{d^2}$ (for $d \ge 15$).

Rounding the $O(1/d)$ coefficient up:

$$\ln f(d) \le U(d) \le \frac{1.4 - \ln d}{2d} + \frac{3}{d^2}. \tag{20}$$

Define $g(d) = 1.4\,d - d\ln d + 6$, so that $U(d) \le g(d)/(2d^2)$. Since $g'(d) = 0.4 - \ln d < 0$ for all $d \ge 2$, $g$ is strictly decreasing; and $g(15) = 21 - 15\ln 15 + 6 < -13 < 0$. Therefore $g(d) < 0$, and hence $\ln f(d) < 0$, for all $d \ge 15$. Combining both cases, $f(d) < 1$ for all $d \ge 4$.

_Remark A.3._ Numerically, the minimum of $f$ over the integers occurs at $d = 8$ ($f \approx 0.947$); for $d \ge 9$, $f(d)$ increases monotonically towards 1.

_Remark A.4._ The factor of 2 in Theorem A.2 is conservative: numerically, the minimum dimension $m$ such that $c_m^{\mathrm{ub}} < c_d^{\mathrm{lb}}$ satisfies $m \approx d + d/\ln d$ (e.g., $m = 123$ at $d = 100$). Any fixed multiplicative increase $d \mapsto (1+\epsilon)d$ suffices for $d$ large enough.

### A.5. PRNG Insensitivity

A practical concern is whether NMSE depends on the PRNG used to construct the codebook. We fix the E2M1 alphabet at $d = 8$ and rate $R = 2$ (the operating point of our CUDA kernels) and build codebooks deterministically: for each seed $s \in \{0, 1, \ldots, 2^{Rd} - 1\}$, we evaluate a PRNG $c(s)$ and interpret its first $4d = 32$ output bits as 8 E2M1 nibbles, yielding one codeword. Because E2M1 encodes $+0$ and $-0$ as distinct nibbles that map to the same float value, the effective codebook may contain duplicate vectors (see Remark A.5 below). The codebook is the complete image of $c$ over the seed space—at most $2^{16} = 65536$ distinct entries. NMSE is computed over $2^{20}$ i.i.d. $\mathcal{N}(0, I_8)$ test vectors with optimization over a global scale in E4M3 format (Micikevicius et al., 2022) (4 exponent, 3 mantissa bits). Measurements are empirically stable to two decimal places in log2(NMSE).

Table 8 compares four structurally different PRNGs. All four yield log2(NMSE) = $-3.37$ (Shannon limit: $-4.0$).

_Table 8._ PRNG insensitivity at $d = 8$, $R = 2$.

| PRNG | log2(NMSE) |
|---|---|
| **LCG (32-bit)** (Press et al., 2007) | **$-3.37$** |
| SHA-256 | $-3.37$ |
| xoshiro256** (Blackman & Vigna, 2021) | $-3.37$ |
| PCG64 (O’Neill, 2014) | $-3.37$ |

At $d = 4$ ($2^8 = 256$ codewords), some PRNG-dependent variation is visible ($\sim 0.1$ in log2(NMSE)); by $d = 6$ ($2^{12} = 4096$ codewords) the spread shrinks below $0.02$, and at $d = 8$ all four agree to measurement precision. This is explained by concentration of measure: $2^{Rd}$ points in $\mathbb{R}^d$ cover the Gaussian source nearly as well as an i.i.d. sample once $2^{Rd}$ is sufficiently large relative to the dimension. The PRNG need only produce nibbles without extreme bias. In particular, the single multiply-add of the LCG ($s \mapsto 1664525 \cdot s + 1013904223 \bmod 2^{32}$) used in our kernels at bitrate 2 matches a cryptographic hash on NMSE to within measurement precision.

_Remark A.5 (Codebook collisions from signed zero)._ Because E2M1 encodes $+0$ and $-0$ as distinct nibbles that map to the same float, some PRNG codebooks contain duplicate codeword vectors: at $d = 8$, $R = 2$, SHA-256 has 3 collisions and xoshiro256**/PCG64 each have 1, out of $M = 65536$ entries. The LCG codebook happens to have none. This is consistent with the birthday paradox: collapsing $\pm 0$ leaves 15 distinct float values per element, so the number of distinct $d$-dimensional codewords is $15^d$. The expected collision count is $\binom{M}{2}/15^d \approx M^2/(2 \cdot 15^d) \approx 0.84$ at $d = 8$, since $M = 2^{16} \approx 1.3 \times 15^{d/2}$ places us squarely at the birthday threshold. Observing 0–3 collisions across PRNGs is thus expected, and has no measurable effect on NMSE.

### A.6. Finite-Alphabet Rate-Distortion

The preceding analysis assumes codebooks drawn from continuous $\mathbb{R}^d$. In practice, each codeword element is stored in a hardware floating-point format—E2M1, E1M2, E3M0, etc.—so the reconstruction alphabet is a _finite_ set $\mathcal{A} \subset \mathbb{R}$ of $K$ levels determined by the format specification (sign bit, exponent width $x$, mantissa width $y$; total element width $1+x+y$ bits).

This changes the information-theoretic problem. Let $X \sim \mathcal{N}(0, 1)$ and let $\mathcal{A}$ be a finite output alphabet with $K = |\mathcal{A}|$ levels. The _finite-alphabet rate-distortion function_ is

$$D_{\mathcal{A}}^*(R) = \inf_{P_{Y|X}:\, Y \in \mathcal{A},\, I(X;Y) \le R} \mathbb{E}\left[(X - Y)^2\right], \tag{21}$$

where the infimum is over all stochastic maps from $X$ to $\mathcal{A}$ satisfying the mutual information constraint (Polyanskiy & Wu, 2025, Chapter 24). The infimum implicitly optimizes the output marginal $q(y) = \mathbb{E}_X[P_{Y|X}(y \mid X)]$. For i.i.d. random codebooks whose elements are drawn from a fixed generation distribution $q$ over $\mathcal{A}$, the correct asymptotic distortion limit (Lapidoth, 1997, Theorem 1) is the _type-optimized_ R-D function

$$D_\infty(R) = \inf_{P_{Y|X}:\, Y \in \mathcal{A},\, \mathbb{E}_X\left[D_{\mathrm{KL}}(P_{Y|X}(\cdot \mid X) \,\|\, q)\right] \le R} \mathbb{E}\left[(X - Y)^2\right], \tag{22}$$

where the constraint penalizes deviation from $q$ via the combined cost $I(X;Y) + D_{\mathrm{KL}}(P_Y \| q) \le R$. A method-of-types argument (Polyanskiy & Wu, 2025, Chapter 25) shows that the encoder in a large i.i.d. codebook can exploit “atypical” codewords—whose element distribution $p$ deviates from $q$—at a rate penalty $D_{\mathrm{KL}}(p \| q)$. Optimizing over $p$ yields $D_\infty(R) \ge D_{\mathcal{A}}^*(R)$; the gap measures the price of the generation marginal $q$. By a standard product argument (Polyanskiy & Wu, 2025, Chapter 24), these per-element bounds apply to $d$-dimensional codebooks $\mathcal{A}^d$ at rate $R$ bits per element for all $d$. Thus, $D_\infty(R)$ is the correct asymptotic limit for i.i.d. codebooks from $q$.

**Relation to Shannon’s bound.** Shannon’s classical rate-distortion function $D^*(R) = 2^{-2R}$ optimizes over a continuous reconstruction alphabet. For any finite $\mathcal{A}$, $D_\infty(R) \ge D_{\mathcal{A}}^*(R) \ge D^*(R)$: the finite alphabet and the generation marginal $q$ each add cost. The gaps quantifies the cost of the hardware constraint of the native alphabet, the software constraint of direct interpretation of pseudorandomness, and depends on both the alphabet geometry (level spacing) and the target rate.

**Numerical computation.** We compute $D_\infty(R)$ by solving the Lagrangian dual of (22). At inverse temperature $\beta > 0$, the optimal test channel is the Gibbs form with $q$ as frozen base measure: $P^*_{Y|X}(y \mid x) \propto q(y)\exp(-\beta(x-y)^2)$. No bias parameters or root-finding are needed—the output marginal $P_Y$ is left free to deviate from $q$, and the effective rate $R_{\mathrm{eff}} = \mathbb{E}_X[D_{\mathrm{KL}}(P_{Y|X}(\cdot \mid X) \| q)]$ is evaluated directly. For each $s$, we bisect on $\beta$ to hit the target rate. For comparison, we also compute $D_{\mathcal{A}}^*(R)$ via unconstrained Blahut-Arimoto (Blahut, 1972; Arimoto, 1972): $P(y \mid x) \propto q(y)\exp(-\beta(x-y)^2)$, $q^{\mathrm{new}}(y) = \mathbb{E}_X[P(y \mid X)]$, iterated until $\|q^{\mathrm{new}} - q\|_\infty < 10^{-10}$. Expectations over the Gaussian source are evaluated by Gauss–Hermite quadrature (Press et al., 2007, §4.6) with 100 nodes; we verify that increasing to 150 nodes changes log2 $D$ by less than $10^{-3}$. The scale parameter $s$ (mapping the format’s base levels to $y_k = s \cdot a_k$) is optimized via a grid search at each $\beta$, with the grid centered on $s_{\mathrm{est}} = 1/\mathrm{rms}(A)$ (since $X \sim \mathcal{N}(0, 1)$).

**Codebook generation marginal.** Each ExMy format maps $2^{1+x+y}$ raw bit patterns to $K$ unique levels. When $x+y \ge 1$, the patterns $+0$ and $-0$ map to the same level 0, giving it twice the probability mass under a uniform raw-index distribution. We use this hardware and software-faithful distribution as the generation marginal $q$ in (22), so that the bound reflects the true cost of the format as implemented in silicon with directly interpreted pseudorandomness.<sup>1</sup>

> <sup>1</sup>Ignoring the $\pm 0$ degeneracy and treating 0 as a single codeword would undercount the entropy cost and produce an optimistic bound.

**The shortlist.** Table 9 computes $D_\infty(R)$ at rate $R = 2$ bits per element for all distinct ExMy formats from 4-bit ($x+y = 3$) through 8-bit ($x+y = 7$). Since E0M$y$ and E1M$(y-1)$ produce the same $K$ uniformly spaced levels up to a power-of-2 scale factor, they are R-D equivalent; the table lists them jointly (e.g., E1M6 / E0M7). Note that E0M7 corresponds to sign-magnitude INT8, not two’s complement. Sign-magnitude is in fact slightly superior: at $R = 2$, E0M3 achieves log2 $D_\infty = -3.67$ versus $-3.59$ for two’s complement INT4 ($K = 16$), because the symmetric grid and doubled mass on 0 better match the Gaussian source. The gap narrows at 8 bits ($-3.64$ vs $-3.63$) as the asymmetry becomes a smaller fraction of the range.

_Table 9._ Type-optimized rate-distortion $D_\infty(R)$ at $R = 2$ bits/element for all distinct ExMy formats from 4-bit to 8-bit. $D_\infty$ is the asymptotic NMSE limit of random codebooks whose elements are drawn i.i.d. from $q$ (uniform over raw indices); see (22). Shannon continuous-alphabet bound: log2 $D^* = -4.00$. Best format per tier in bold.

| Tier | Format | $K$ | log2 $D_\infty$ | log2 $D_\infty + 4$ |
|---|---|---|---|---|
| 4-bit | **E2M1** | 15 | **$-3.87$** | 0.13 |
| | E1M2 / E0M3 | 15 | $-3.67$ | 0.33 |
| | E3M0 | 15 | $-3.38$ | 0.62 |
| 5-bit | **E2M2** | 31 | **$-3.90$** | 0.10 |
| | E1M3 / E0M4 | 31 | $-3.66$ | 0.34 |
| | E3M1 | 31 | $-3.48$ | 0.52 |
| | E4M0 | 31 | $-2.87$ | 1.13 |
| 6-bit | **E2M3** | 63 | **$-3.90$** | 0.10 |
| | E1M4 / E0M5 | 63 | $-3.65$ | 0.35 |
| | E3M2 | 63 | $-3.49$ | 0.51 |
| | E4M1 | 63 | $-2.92$ | 1.08 |
| | E5M0 | 63 | $-2.44$ | 1.56 |
| 7-bit | **E2M4** | 127 | **$-3.91$** | 0.09 |
| | E1M5 / E0M6 | 127 | $-3.64$ | 0.36 |
| | E3M3 | 127 | $-3.48$ | 0.52 |
| | E4M2 | 127 | $-2.92$ | 1.08 |
| | E5M1 | 127 | $-2.48$ | 1.52 |
| | E6M0 | 127 | $-2.11$ | 1.89 |
| 8-bit | **E2M5** | 253 | **$-3.90$** | 0.10 |
| | E1M6 / E0M7 | 253 | $-3.64$ | 0.36 |
| | E3M4 | 253 | $-3.49$ | 0.51 |
| | E4M3 | 253 | $-2.93$ | 1.07 |
| | E5M2 | 253 | $-2.49$ | 1.51 |
| | E6M1 | 253 | $-2.17$ | 1.83 |
| | E7M0 | 253 | $-1.95$ | 2.05 |

Several patterns emerge from Table 9.

**E2M$y$ dominates every tier.** At every element width, the format with 2 exponent bits achieves the lowest distortion. E2M1’s logarithmic spacing concentrates levels near the origin where the Gaussian density peaks, while allocating a few outlier levels for the tails—an efficient match to the source geometry. This is consistent with the empirical finding of van Baalen et al. (van Baalen et al., 2023) that FP8-E2 minimizes scalar MSE for Gaussian inputs. Our rate-distortion analysis confirms and extends this observation to all element widths and rates via Blahut-Arimoto. Formats with $x \ge 4$ exponent bits perform poorly: their extreme dynamic range places most levels far from the Gaussian bulk, and the encoder must pay a large KL tax to avoid these useless levels.

**E2M1 is optimal among 4-bit formats at $R = 1, 2, 3$.** The optimality of E2M1 among 4-bit formats is not specific to $R = 2$. At $R = 1$, the 4-bit log2 $D_\infty$ values are $-1.99$ (E2M1), $-1.94$ (E1M2), $-1.86$ (E3M0); at $R = 3$, they are $-5.55$ (E2M1), $-5.31$ (E1M2), $-4.51$ (E3M0). E2M1 achieves the lowest distortion at every tested rate $R \in \{1, 2, 3\}$.

**Diminishing returns beyond 4-bit elements at sub-4-bit encoding rates.** At rates $R \approx 2$ bits per element—the regime most relevant to our work—the gap between the best 4-bit format (E2M1, $-3.87$) and the best 5-bit format (E2M2, $-3.90$) for random codebooks is only $0.03$ in log2 $D$. Going from 5-bit to 8-bit yields _no further improvement_: log2 $D_\infty$ saturates at $-3.90$ for E2M2, E2M3, E2M4, and E2M5 ($K = 253$) alike. This is _not_ a claim that 8-bit and 4-bit elements are equivalent in general; at higher rates ($R > 4$), the larger alphabet would prevail. But in the sub-4-bit encoding regime, the additional mantissa bits refine the level grid in regions that are already well-covered.

_Remark A.6 (Converse for random codebooks)._ The values in Table 9 are the asymptotic NMSE limits of random codebooks whose elements are drawn i.i.d. from $q$ (uniform over raw indices). No such random codebook can achieve log2(NMSE) $< -3.87$ with E2M1 elements at 2 bits per element, regardless of dimension. This is both a converse and an achievability result (as $d \to \infty$). Optimizing the codebook generation distribution yields the tighter bound $D_{\mathcal{A}}^*(R)$ (Remark A.8).

_Remark A.7 (Early saturation of element width)._ At rate $R = 2$ bits per element, the type-optimized distortion saturates at log2 $D_\infty \approx -3.90$ once the element width reaches 5 bits (E2M2, $K = 31$). Increasing to 6-bit ($K = 63$), 7-bit ($K = 127$), or even 8-bit ($K = 253$) yields no measurable benefit: E2M5 achieves $-3.90$, a mere $0.03$ improvement over 4-bit E2M1. This saturation is inherent: at rate $R$, the encoder selects among $2^{dR}$ codewords, each a $d$-vector over $\mathcal{A}$. When $K \gg 2^R$ (here $K = 31$ vs. $2^2 = 4$), the bottleneck is the rate constraint itself, not alphabet resolution (Polyanskiy & Wu, 2025, Chapter 24).

_Remark A.8 (The FP8 dead zone)._ At low-to-moderate rates, the 8-bit tier provides _no meaningful distortion improvement_ over 4-bit E2M1 for random codebooks drawn from uniform raw indices:

| $R$ | E2M1 | E2M5 | Gap |
|---|---|---|---|
| 1 | $-1.99$ | $-1.99$ | 0.004 |
| 2 | $-3.87$ | $-3.90$ | 0.03 |
| 3 | $-5.55$ | $-5.77$ | 0.21 |

The “FP8 dead zone” persists at $R \le 2$ even though the encoder is free to exploit atypical codewords (whose element distribution deviates from $q$): the KL penalty for such deviations consumes rate that would otherwise reduce distortion. The additional 238 levels of an 8-bit alphabet are wasted when the rate constraint limits the encoder to $2^{dR}$ codewords regardless of alphabet size (Remark A.7). At $R = 3$ the gap opens to $0.21$: the 4-bit alphabet’s $K = 15$ levels begin to limit resolution. We verify this by solving the _unconstrained_ Blahut-Arimoto problem (optimizing $q$ jointly with the test channel). At $R = 2$, E2M1 reaches log2 $D_{\mathcal{A}}^* = -3.99$ and E2M5 reaches $-4.00$, both essentially at the Shannon bound. The dead zone is therefore the price of uniform-index codebook generation: with an optimized generation distribution, both formats reach Shannon, but this would sacrifice the $O(1)$-per-element decoding that makes random codebooks practical in SW (Section 5).

**Convergence with dimension.** Figure 5 plots the empirical NMSE of random i.i.d. codebooks as a function of codebook dimension $d$ at rate $R = 2$ for three finite-alphabet formats—E2M1 (4-bit), E2M5 (best 8-bit), and E4M3 (OCP FP8)—alongside a Gaussian (FP32) codebook whose elements are drawn i.i.d. from $\mathcal{N}(0, 1)$. The Gaussian curve converges to the Shannon bound $D^*(R) = 2^{-2R}$, yet is virtually indistinguishable from E2M1 and E2M5 at every dimension tested: the finite alphabet costs almost nothing at $R = 2$. Both E2M1 and E2M5 converge rapidly toward their respective $D_\infty$ bounds ($-3.87$ and $-3.90$), as guaranteed by the type-optimized R-D theorem (22), and are themselves nearly indistinguishable—confirming the FP8 dead zone at practical codebook sizes, not just in the asymptotic limit. E4M3, despite having the same $K = 253$ levels, converges much more slowly: its $D_\infty = -2.93$ is far worse due to the large KL tax the encoder pays to avoid the At the moderate dimensions in the figure, E4M3 has not yet reached its asymptotic limit, since the optimal codeword type deviates strongly from $q$ and requires exponentially many codewords (large $d$) to populate. The uneven rate of descent at small $d$ (e.g., $d = 3 \to 4$) reflects codebook-to-codebook fluctuation: with only $2^{Rd}$ codewords in a $K^d$-element space, the realized codebook quality varies significantly across random seeds.

**Interpretation.** To our knowledge, the finite-alphabet R-D analysis provides the first systematic rate-distortion comparison of hardware floating-point formats for sub-4-bit vector quantization. Prior VQ methods choose output formats heuristically (Chee et al., 2023; Egiazarian et al., 2024; van Baalen et al., 2024); Table 9 and the rate sweep above show that E2M1 is information-theoretically optimal among 4-bit formats at every rate $R \in \{1, 2, 3\}$. At $R \le 2$, wider elements (5–8 bit) close at most $0.015$ additional bits of the gap to Shannon ($0.03$ in log2 $D$) for random codebooks from uniform raw indices; at $R = 3$ the gap grows to $0.11$ bits ($0.21$ in log2 $D$) as the 4-bit alphabet’s $K = 15$ levels begin to limit resolution (Remark A.8). Unconstrained Blahut-Arimoto optimization confirms this gap is the price of uniform-index codebook generation: with an optimized generation distribution, all formats with $\ge 1$ mantissa bit reach the Shannon bound at $R = 2$ (Remark A.8). Combined with Blackwell’s native FP4 tensor core support, this makes E2M1 the unique format that is simultaneously optimal in distortion and hardware throughput.

_Figure 5._ Random codebook NMSE vs. dimension $d$ at rate $R = 2$ bits/element. Dashed lines show $D_\infty$ bounds from Table 9; the dotted line is the Shannon bound $D^*(R) = 2^{-2R}$. A Gaussian (FP32) codebook converges to Shannon but offers no practical advantage over E2M1 or E2M5, confirming that the finite alphabet costs almost nothing at this rate. E2M1 and E2M5 are indistinguishable (FP8 dead zone, Remark A.8). E4M3 converges to a much worse limit; convergence is slow because the optimal codeword type deviates strongly from $q$.

### A.7. From Theory to Practice

The preceding analysis makes three predictions:

1. E2M1 is the optimal 4-bit element format at rates $R = 1$–3 (Table 9).
2. Wider elements (5–8 bit) offer negligible improvement (Remark A.7).
3. A random codebook suffices (Theorems A.1–A.2).

E2M1 maps directly to Blackwell’s NVFP4 format, the native input type for the FP4 tensor core GEMM instruction. The information-theoretically optimal format is therefore also the format with the highest hardware throughput—no format conversion overhead at inference time. PRQ exploits this alignment: E2M1 codewords are generated by a single 32-bit LCG at rate $R = 2$, and the fused dequantize-GEMM kernel (Section 5) decodes them directly into the tensor core pipeline at line rate.

### A.8. Gaussian assumption validation.

The analysis above models weight vectors as $w \sim \mathcal{N}(0, I_d)$. While LLM weight distributions are not exactly Gaussian, what matters for format selection is not the distributional assumption per se, but whether the _format ranking_ it predicts transfers to real weights. We verify this on DeepSeek R1 weights (DeepSeek-AI, 2025), testing both _shared_ experts (active on every token) and _routed_ experts (sparsely activated). For each of the three distinct 4-bit and three distinct 8-bit ExMy formats, we draw a random codebook ($d = 4$, $R = 2$, $M = 2^{Rd} = 256$) and block-scale-quantize down proj matrices (block size 128, 255 scale steps for FP8 sweep) across 8 evenly spaced layers (layers 3, 11, 19, ..., 59), with 4 routed experts per layer. For shared experts we additionally test the fused gate up proj projection. To control for codebook randomness, we repeat with three independent seeds and report mean $\pm$ std of log2 NMSE (lower is better). The measured ranking matches the Gaussian-theory prediction from Table 9 in all cases—across both expert types, projection types, and both element widths. Within each element width, the format with the lowest $D_\infty$ achieves the lowest empirical NMSE:

| Format | $D_\infty$ | Shared down | Shared gate up | Routed down |
|---|---|---|---|---|
| **4-bit entry formats (within-width ranking) at dim $d = 4$, bitrate $R = 2$ for PRQ** | | | | |
| E2M1 | $-3.87$ | $-2.85 \pm 0.01$ | $-2.84 \pm 0.00$ | $-2.95 \pm 0.01$ |
| E1M2 / E0M3 | $-3.67$ | $-2.64 \pm 0.01$ | $-2.72 \pm 0.01$ | $-2.93 \pm 0.01$ |
| E3M0 | $-3.38$ | $-2.53 \pm 0.03$ | $-2.49 \pm 0.03$ | $-2.48 \pm 0.03$ |
| **8-bit entry formats (within-width ranking) at dim $d = 4$, bitrate $R = 2$ for PRQ** | | | | |
| E2M5 | $-3.90$ | $-2.83 \pm 0.02$ | $-2.83 \pm 0.02$ | $-2.96 \pm 0.02$ |
| E1M6 / E0M7 | $-3.64$ | $-2.61 \pm 0.01$ | $-2.70 \pm 0.01$ | $-2.92 \pm 0.01$ |
| E3M4 | $-3.49$ | $-2.45 \pm 0.04$ | $-2.45 \pm 0.04$ | $-2.39 \pm 0.04$ |

The ranking is consistent across expert types: routed experts, despite their sparser activation patterns, exhibit the same format ordering as shared experts. Note that the best 8-bit format (E2M5) offers no improvement over the best 4-bit format (E2M1) in any setting, consistent with the FP8 dead-zone effect (Remark A.8).

### A.9. Geometric structure of our low-precision pseudorandom codebooks

_Figure 6._ Structure of randomly generated low-precision codebooks compared with unquantized calibrated codebooks learned by high-dimensional Lloyd-Max quantization on sampled weights, and with the E8P lattice codebook from QuIP# (Tseng et al., 2024a). All codebooks are visualized using PCA.

(a) Unquantized Kmeans Codebook

(b) Psuedorandom FP4 Codebook

(c) E8P Codebook

Figure 6 compares the geometric structure of different vector quantization codebooks after projection into two dimensions using PCA. The unquantized calibrated codebook learned through high-dimensional Lloyd-Max clustering exhibits a dense and approximately isotropic distribution, reflecting adaptation to the underlying weight distribution. The proposed pseudorandom FP4 codebook produces a similarly uniform and isotropic structure despite being generated implicitly from pseudo-random seeds rather than learned centroids, suggesting that random low-precision codebooks can approximate the coverage properties of calibrated vector quantizers. In contrast, the E8P lattice codebook from QuIP# exhibits a highly structured and discretized geometry with strong axis-aligned regularity. These results highlight that pseudorandom implicit codebooks preserve the high-dimensional coverage characteristics of learned codebooks while avoiding explicit storage and complex lattice decoding.

### A.10. Hierarchical search rate distortion

The hierarchical search achieves reconstruction quality nearly identical to exhaustive search while substantially reducing the number of evaluated entries. Increasing the number of probes consistently improves NMSE, although gains become marginal beyond 4 probes. Using 64 or 128 clusters is sufficient to recover near-exhaustive performance while searching only a small fraction of the LUT. For example, with 128 clusters and 8 probes, the method achieves -3.34 log2(NMSE) compared to the exhaustive-search baseline of -3.35 while evaluating only 4,224 entries. This demonstrates that the proposed hierarchical search preserves rate–distortion performance with significant search reduction. In KV-cache evaluations, we use 64 clusters with exhaustive Top-4 cluster search, reducing the search space from 64K to approximately 4K entries with negligible impact on reconstruction quality.

_Table 10._ Effect of number of clusters and probes on search complexity and reconstruction error for the hierarchical codebook search at 2 bits.

| #Clusters | Top-K Clusters | Total #Entries Searched | log2(NMSE) |
|---|---|---|---|
| 1 (exhaustive) | 1 | 65536 | -3.35 |
| 16 | 1 | 4112 | -2.50 |
| 16 | 2 | 8208 | -3.29 |
| 16 | 4 | 16400 | -3.34 |
| 16 | 8 | 32784 | -3.35 |
| 32 | 1 | 2080 | -2.52 |
| 32 | 2 | 4128 | -3.23 |
| 32 | 4 | 8224 | -3.33 |
| 32 | 8 | 16416 | -3.35 |
| 64 | 1 | 1088 | -2.70 |
| 64 | 2 | 2112 | -3.23 |
| 64 | 4 | 4160 | -3.32 |
| 64 | 8 | 8256 | -3.35 |
| 128 | 1 | 640 | -2.73 |
| 128 | 2 | 1152 | -3.16 |
| 128 | 4 | 2176 | -3.28 |
| 128 | 8 | 4224 | -3.34 |

## B. Accuracy Evaluations

### B.1. PTQ Setup

For all PTQ evaluations, we use pretrained models downloaded from Hugging Face and quantize them using the open-source ModelOpt framework. For our vector formats, we implement custom quantization plugins that first apply abs-max block scaling, then partition each block into one or more vectors.

### B.2. Evals Details

We evaluate PRQ across a diverse set of benchmarks covering knowledge, reasoning, code generation, agentic tool use, instruction following, scientific programming and software engineering. Knowledge and reasoning ability are evaluated using MMLU-Pro (Hendrycks et al., 2021) and GPQA Diamond (Rein et al., 2024). Code generation is evaluated on LiveCodeBench v6 (Jain et al., 2025), and multi-turn agentic tool use on Tau2 (Barres et al., 2025). Instruction-following quality is assessed using IFBench (Pyatkin et al., 2025), and scientific programming ability on SciCode (Tian et al., 2024). For Nemotron 3.5 Super we additionally report SWE-bench Verified (Jimenez et al., 2024). Several benchmarks are averaged over repeated runs: GPQA, Tau2, IFBench and SciCode over 8 repeats and LiveCodeBench over 3; MMLU-Pro and SWE-bench Verified are single runs. Table 11 summarizes the evaluation setup and reported metrics. A run that could not finish, because the quantized model no longer terminated its reasoning on some questions, is scored with its unanswered questions counted as wrong. All benchmarks were run with the open-source NVIDIA NeMo Evaluator (NVIDIA, 2026).

_Table 11._ Evaluation benchmarks and reported metrics used throughout the paper.

| Benchmark | Category | Metric | Repeats |
|---|---|---|---|
| MMLU-Pro (Hendrycks et al., 2021) | Knowledge | Accuracy | 1 |
| GPQA Diamond (Rein et al., 2024) | Reasoning | Accuracy, Avg@8 | 8 |
| LiveCodeBench v6 (Jain et al., 2025) | Code Generation | Pass@1, Avg@3 | 3 |
| Tau2 (Barres et al., 2025) | Agentic Tool Use | Mean Reward, Avg@8 | 8 |
| IFBench (Pyatkin et al., 2025) | Instruction Following | Mean Reward, Avg@8 | 8 |
| SciCode (Tian et al., 2024) | Scientific Coding | Sub-task Acc., Avg@8 | 8 |
| SWE-bench Verified (Jimenez et al., 2024) | Software Engineering | Resolved Rate | 1 |

### B.3. Detailed Weight PTQ Results

The main paper reports per-benchmark results for Nemotron 3.5 Super (Table 4). Tables 12, 13, 14, 15 and 16 give the same comparison for the other five models. All results use one scale per 128 weights and quantize weights only.

_Table 12._ Per-benchmark results for Nemotron 3.5 Lightning.

| Bits | Method | MMLU-Pro | GPQA | LCB | Tau2 | SciCode | IFBench | Mean |
|---|---|---|---|---|---|---|---|---|
| 16 | Baseline | 82.2$\pm$0.3 | 76.6$\pm$1.1 | 80.7$\pm$0.6 | 64.5$\pm$2.1 | 34.7$\pm$2.2 | 72.9$\pm$1.9 | 68.6$\pm$0.6 |
| 4.5 | NVFP4 | 81.8$\pm$0.4 | 76.4$\pm$2.1 | 80.4$\pm$1.5 | 64.5$\pm$1.7 | 35.2$\pm$2.1 | 74.1$\pm$2.3 | 68.7$\pm$0.7 |
| 3.06 | HIGGS | 80.8$\pm$0.4 | 73.8$\pm$2.0 | **78.8$\pm$0.8** | **66.1$\pm$2.8** | **33.9$\pm$1.1** | 74.8$\pm$1.1 | 68.0$\pm$0.6 |
| 3.06 | IQ3 XXS | 80.6$\pm$0.4 | 74.2$\pm$1.5 | 77.5$\pm$1.3 | 65.3$\pm$2.8 | 31.7$\pm$2.8 | 72.2$\pm$1.5 | 66.9$\pm$0.8 |
| 3.06 | K-means | **81.6$\pm$0.4** | **75.6$\pm$2.2** | 78.1$\pm$0.5 | 64.6$\pm$1.8 | 32.3$\pm$4.3 | 73.1$\pm$1.9 | 67.6$\pm$0.9 |
| 3.06 | **PRQ (ours)** | 81.4$\pm$0.4 | 74.9$\pm$2.0 | 78.6$\pm$1.1 | 65.6$\pm$1.7 | 33.0$\pm$1.7 | **75.0$\pm$2.0** | **68.1$\pm$0.6** |
| 2.06 | E8P | 78.1$\pm$0.4 | 67.7$\pm$1.5 | 70.3$\pm$0.4 | 65.8$\pm$2.2 | **32.2$\pm$1.2** | 71.2$\pm$1.5 | 64.2$\pm$0.5 |
| 2.06 | HIGGS | 78.3$\pm$0.4 | 69.0$\pm$2.2 | 69.8$\pm$0.5 | **66.7$\pm$2.4** | 31.5$\pm$2.4 | **72.9$\pm$1.6** | 64.7$\pm$0.7 |
| 2.06 | K-means | **78.8$\pm$0.4** | **70.5$\pm$2.4** | **73.3$\pm$1.5** | 63.7$\pm$2.5 | 31.0$\pm$2.1 | 72.5$\pm$1.8 | **65.0$\pm$0.8** |
| 2.06 | IQ2 XXS | 76.3$\pm$0.4 | 58.5$\pm$2.6 | 65.3$\pm$1.2 | 64.0$\pm$3.5 | 29.7$\pm$2.2 | 67.2$\pm$1.4 | 60.2$\pm$0.9 |
| 2.06 | **PRQ (ours)** | 78.6$\pm$0.4 | 68.6$\pm$1.3 | 72.0$\pm$1.2 | 63.5$\pm$2.8 | 30.7$\pm$2.2 | 70.0$\pm$1.8 | 63.9$\pm$0.7 |

_Table 13._ Per-benchmark results for Gemma 4 26B.

| Bits | Method | MMLU-Pro | GPQA | LCB | Tau2 | SciCode | IFBench | Mean |
|---|---|---|---|---|---|---|---|---|
| 16 | Baseline | 85.3$\pm$0.3 | 81.4$\pm$1.7 | 81.2$\pm$0.6 | 61.5$\pm$2.0 | 40.0$\pm$1.7 | 77.4$\pm$1.1 | 71.1$\pm$0.6 |
| 4.5 | NVFP4 | 85.0$\pm$0.3 | 78.7$\pm$2.5 | 80.5$\pm$1.7 | 60.7$\pm$2.5 | 41.4$\pm$1.7 | 77.8$\pm$0.8 | 70.7$\pm$0.7 |
| 3.06 | HIGGS | 84.1$\pm$0.3 | **80.2$\pm$1.0** | **82.2$\pm$0.6** | 61.4$\pm$2.0 | 39.6$\pm$1.1 | 76.3$\pm$2.1 | 70.6$\pm$0.5 |
| 3.06 | IQ3 XXS | 84.2$\pm$0.3 | 78.3$\pm$1.1 | 81.6$\pm$0.3 | **61.5$\pm$2.5** | 41.5$\pm$1.6 | **76.8$\pm$1.0** | **70.7$\pm$0.6** |
| 3.06 | K-means | **84.4$\pm$0.3** | 79.3$\pm$2.2 | 81.8$\pm$0.6 | 55.4$\pm$1.7 | 41.1$\pm$2.3 | 76.0$\pm$1.6 | 69.7$\pm$0.7 |
| 3.06 | **PRQ (ours)** | 84.1$\pm$0.3 | 79.2$\pm$1.4 | 80.2$\pm$0.8 | 61.0$\pm$1.9 | **42.4$\pm$1.8** | 76.8$\pm$1.2 | 70.6$\pm$0.6 |
| 2.06 | E8P | 81.2$\pm$0.4 | 73.1$\pm$2.5 | 72.5$\pm$1.0 | 57.1$\pm$2.6 | 36.8$\pm$1.7 | 75.6$\pm$1.9 | 66.1$\pm$0.8 |
| 2.06 | HIGGS | 81.2$\pm$0.4 | 71.7$\pm$2.3 | 75.0$\pm$0.7 | 57.3$\pm$2.1 | 36.9$\pm$0.9 | 75.9$\pm$1.5 | 66.3$\pm$0.6 |
| 2.06 | K-means | **81.4$\pm$0.4** | 71.8$\pm$1.3 | 74.6$\pm$1.7 | 56.3$\pm$1.7 | 35.8$\pm$1.6 | 75.3$\pm$1.3 | 65.9$\pm$0.6 |
| 2.06 | IQ2 XXS | 80.6$\pm$0.4 | **73.7$\pm$1.7** | **77.1$\pm$0.6** | 52.5$\pm$1.2 | **40.1$\pm$2.5** | **76.6$\pm$1.3** | **66.7$\pm$0.6** |
| 2.06 | **PRQ (ours)** | 81.2$\pm$0.4 | 72.2$\pm$1.6 | 74.0$\pm$2.6 | **61.1$\pm$1.7** | 37.4$\pm$1.8 | 74.4$\pm$1.1 | 66.7$\pm$0.7 |

_Table 14._ Per-benchmark results for Qwen Flash-Next.

| Bits | Method | MMLU-Pro | GPQA | LCB | Tau2 | SciCode | IFBench | Mean |
|---|---|---|---|---|---|---|---|---|
| 16 | Baseline | 88.1$\pm$0.3 | 92.7$\pm$0.5 | 94.3$\pm$0.3 | 81.3$\pm$2.1 | 46.7$\pm$2.1 | 75.5$\pm$1.1 | 79.8$\pm$0.5 |
| 4.5 | NVFP4 | 88.1$\pm$0.3 | 92.6$\pm$1.8 | 94.6$\pm$0.8 | 81.9$\pm$2.9 | 46.3$\pm$2.2 | 75.3$\pm$1.1 | 79.8$\pm$0.7 |
| 3.06 | HIGGS | 87.4$\pm$0.3 | **92.4$\pm$1.1** | 94.2$\pm$0.8 | **83.0$\pm$1.4** | 45.6$\pm$2.5 | 76.6$\pm$1.0 | 79.8$\pm$0.6 |
| 3.06 | IQ3 XXS | 87.7$\pm$0.3 | 91.4$\pm$0.8 | 94.1$\pm$0.6 | 82.2$\pm$1.8 | 44.5$\pm$2.6 | 76.4$\pm$1.3 | 79.4$\pm$0.6 |
| 3.06 | K-means | **87.8$\pm$0.3** | 91.7$\pm$0.9 | **95.4$\pm$1.0** | 82.3$\pm$2.5 | **48.0$\pm$2.1** | **76.6$\pm$1.2** | **80.3$\pm$0.6** |
| 3.06 | **PRQ (ours)** | 87.2$\pm$0.3 | 92.1$\pm$0.7 | 94.4$\pm$0.1 | 80.2$\pm$2.5 | 46.3$\pm$1.9 | 75.4$\pm$1.4 | 79.3$\pm$0.6 |
| 2.06 | E8P | 86.5$\pm$0.3 | 89.3$\pm$1.1 | 93.0$\pm$0.7 | **80.0$\pm$2.0** | 41.8$\pm$1.7 | 76.3$\pm$1.0 | 77.8$\pm$0.5 |
| 2.06 | HIGGS | 86.2$\pm$0.3 | 90.6$\pm$1.2 | 92.7$\pm$0.4 | 77.5$\pm$1.7 | 41.2$\pm$1.3 | 76.4$\pm$1.3 | 77.4$\pm$0.5 |
| 2.06 | K-means | 86.2$\pm$0.3 | 89.9$\pm$1.4 | 93.5$\pm$0.9 | 76.6$\pm$1.8 | 45.4$\pm$2.2 | **76.6$\pm$1.4** | 78.0$\pm$0.6 |
| 2.06 | IQ2 XXS | 85.6$\pm$0.3 | 87.9$\pm$1.4 | 89.8$\pm$0.5 | 71.9$\pm$1.6 | 40.6$\pm$2.5 | 73.2$\pm$1.4 | 74.8$\pm$0.6 |
| 2.06 | **PRQ (ours)** | **86.7$\pm$0.3** | **90.8$\pm$1.3** | **93.8$\pm$0.4** | 79.2$\pm$2.3 | **46.1$\pm$1.4** | 76.5$\pm$1.2 | **78.9$\pm$0.5** |

_Table 15._ Per-benchmark results for Qwen 27B. Entries marked as _t_ out indicate runs that timed out due to severe accuracy degradation.<sup>∗</sup>: the run did not finish after 10$\times$ time; its unanswered questions are counted as wrong in the Mean.

| Bits | Method | MMLU-Pro | GPQA | LCB | Tau2 | SciCode | IFBench | Mean |
|---|---|---|---|---|---|---|---|---|
| 16 | Baseline | 85.6$\pm$0.3 | 90.0$\pm$1.0 | 93.3$\pm$1.1 | 77.2$\pm$2.2 | 46.0$\pm$1.5 | 74.9$\pm$0.4 | 77.8$\pm$0.5 |
| 4.5 | NVFP4 | 85.3$\pm$0.3 | 90.4$\pm$1.4 | 92.5$\pm$0.0 | 78.2$\pm$3.0 | 44.2$\pm$2.2 | 74.4$\pm$1.6 | 77.5$\pm$0.7 |
| 3.06 | HIGGS | 84.2$\pm$0.3 | 88.3$\pm$0.6 | 90.4$\pm$1.0 | 75.9$\pm$2.5 | **45.1$\pm$3.0** | 73.8$\pm$1.0 | 76.3$\pm$0.7 |
| 3.06 | IQ3 XXS | 84.1$\pm$0.3 | 88.2$\pm$1.9 | 84.0$\pm$0.9 | 73.3$\pm$1.2 | 39.8$\pm$2.6 | 73.2$\pm$1.3 | 73.8$\pm$0.6 |
| 3.06 | K-means | **84.9$\pm$0.3** | 87.9$\pm$1.3 | **93.0$\pm$0.4** | 77.7$\pm$2.0 | 44.4$\pm$2.3 | 74.8$\pm$1.0 | **77.1$\pm$0.6** |
| 3.06 | **PRQ (ours)** | 84.8$\pm$0.3 | **89.5$\pm$1.5** | 92.1$\pm$1.6 | **78.1$\pm$1.6** | 42.8$\pm$2.1 | **75.3$\pm$1.1** | 77.1$\pm$0.6 |
| 2.06 | E8P | 80.8$\pm$0.4 | 77.5$\pm$2.1 | 67.0$\pm$1.3 | **72.3$\pm$3.4** | 28.1$\pm$2.3 | **66.1$\pm$1.4** | 65.3$\pm$0.8 |
| 2.06 | HIGGS | 76.7$\pm$0.4 | 61.4$\pm$2.9 | 64.2$\pm$2.2 | 68.3$\pm$2.2 | 28.0$\pm$1.4 | 57.5$\pm$1.5 | 59.4$\pm$0.8 |
| 2.06 | K-means | **81.0$\pm$0.4** | **77.7$\pm$2.1** | **85.2$\pm$0.7** | 67.3$\pm$1.8 | **39.4$\pm$1.9** | 61.2$\pm$1.3 | **68.6$\pm$0.6** |
| 2.06 | IQ2 XXS | 66.0$\pm$0.4 | 31.9$\pm$1.3 | 13.4$\pm$0.2 | 40.4$\pm$1.8 | out | 27.0$\pm$2.0 | 30.1$\pm$0.7<sup>∗</sup> |
| 2.06 | **PRQ (ours)** | 80.0$\pm$0.4 | 76.8$\pm$2.1 | 66.2$\pm$1.7 | 70.7$\pm$1.9 | 35.3$\pm$1.9 | 57.7$\pm$1.2 | 64.4$\pm$0.7 |

_Table 16._ Per-benchmark results for DeepSeek V4 Flash.

| Bits | Method | MMLU-Pro | GPQA | LCB | Tau2 | SciCode | IFBench | Mean | SWE-V |
|---|---|---|---|---|---|---|---|---|---|
| 16 | Baseline | 86.6$\pm$0.3 | 87.5$\pm$1.6 | 89.9$\pm$1.2 | 85.7$\pm$1.8 | 43.6$\pm$2.5 | 82.2$\pm$0.8 | 79.3$\pm$0.6 | 70.2$\pm$2.0 |
| 4.5 | NVFP4 | 86.4$\pm$0.3 | 88.3$\pm$1.4 | 89.6$\pm$1.3 | 83.7$\pm$2.0 | 42.2$\pm$1.7 | 81.5$\pm$1.4 | 78.6$\pm$0.6 | 73.8$\pm$2.0 |
| 3.06 | HIGGS | 86.2$\pm$0.3 | **88.4$\pm$1.2** | **90.0$\pm$0.6** | **84.8$\pm$1.4** | 44.5$\pm$2.0 | 79.9$\pm$1.0 | **79.0$\pm$0.5** | **74.1$\pm$2.0** |
| 3.06 | IQ3 XXS | **86.4$\pm$0.3** | 87.9$\pm$0.9 | 89.4$\pm$0.7 | 83.8$\pm$1.0 | **45.0$\pm$1.9** | 79.9$\pm$1.3 | 78.7$\pm$0.5 | 72.4$\pm$2.0 |
| 3.06 | K-means | 86.3$\pm$0.3 | 88.4$\pm$1.7 | 89.1$\pm$0.3 | 84.4$\pm$2.1 | 42.2$\pm$2.1 | 80.8$\pm$1.0 | 78.5$\pm$0.6 | 72.8$\pm$2.0 |
| 3.06 | **PRQ (ours)** | 86.1$\pm$0.3 | 87.8$\pm$0.8 | 89.3$\pm$0.5 | 84.4$\pm$1.3 | 43.3$\pm$2.3 | **80.9$\pm$1.5** | 78.6$\pm$0.5 | 73.0$\pm$2.0 |
| 2.06 | E8P | 83.6$\pm$0.3 | 80.4$\pm$1.5 | 71.7$\pm$2.0 | 70.4$\pm$2.3 | 38.7$\pm$2.5 | 68.4$\pm$3.0 | 68.9$\pm$0.9 | 59.8$\pm$2.2 |
| 2.06 | HIGGS | 81.6$\pm$0.4 | 74.4$\pm$2.5 | 58.2$\pm$1.1 | 20.2$\pm$2.4 | 34.7$\pm$2.6 | 61.1$\pm$1.9 | 55.0$\pm$0.8 | 10.8$\pm$1.4 |
| 2.06 | K-means | **85.5$\pm$0.3** | **86.6$\pm$1.7** | **88.0$\pm$0.9** | **85.4$\pm$2.1** | **44.2$\pm$2.2** | **77.6$\pm$1.7** | **77.9$\pm$0.7** | **71.4$\pm$2.0** |
| 2.06 | IQ2 XXS | 81.4$\pm$0.4 | 70.3$\pm$3.1 | 55.4$\pm$1.8 | 35.2$\pm$2.0 | 33.5$\pm$1.7 | 58.7$\pm$2.2 | 55.7$\pm$0.8 | 7.4$\pm$1.2 |
| 2.06 | **PRQ (ours)** | 85.3$\pm$0.3 | 85.5$\pm$1.7 | 80.7$\pm$2.8 | 82.8$\pm$2.1 | 40.3$\pm$2.8 | 73.5$\pm$1.9 | 74.7$\pm$0.9 | 71.3$\pm$2.0 |

_Table 17._ Weight PTQ results on Nemotron-3 Nano with microblock scaling (Block Size=16).

_Accuracy (%)_

| Method | Bits | Dim | MMLU$\uparrow$ | GPQA$\uparrow$ | AIME$\uparrow$ | LiveCode$\uparrow$ | IF$\uparrow$ | SciCode$\uparrow$ | Ruler$\uparrow$ | Average$\uparrow$ |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 16 | - | 54.07 | 75.51 | 35.00 | 68.50 | 64.42 | 31.66 | 95.18 | 60.62 |
| NVFP4 | 4.5 | 1 | 53.82 | 75.51 | 35.00 | 67.99 | 65.12 | 32.45 | 95.02 | 60.70 |
| CLVQ (HIGGS) | 3.5 | 2 | 52.10 | 72.73 | 37.29 | 67.62 | 63.42 | 32.54 | 95.46 | 60.17 |
| PRQ (Ours) | 3.5 | 4 | **52.58** | 72.47 | 36.04 | **68.50** | **64.46** | 31.56 | 94.92 | 60.08 |
| E8P (QUIP#) | 2.5 | 8 | 41.20 | 57.58 | 28.75 | 51.10 | 57.46 | 20.61 | 93.63 | 50.05 |
| CLVQ (HIGGS) | 2.5 | 4 | 45.64 | 61.36 | 28.75 | 52.72 | 59.21 | 23.67 | 93.83 | 52.17 |
| Lloyd-Max | 2.5 | 8 | 48.48 | 67.93 | 34.58 | **65.05** | 63.12 | **30.87** | 94.91 | 57.85 |
| PRQ (Ours) | 2.5 | 8 | **50.16** | **69.70** | **33.54** | 63.80 | **63.42** | 30.37 | **95.46** | **58.06** |
| E8 | 1.5 | 8 | 25.94 | 26.52 | 0.21 | 0.00 | 22.79 | 49.31 | 84.98 | 29.96 |
| Lloyd-Max | 1.5 | 16 | **33.84** | 40.91 | 4.38 | 22.98 | 48.92 | **11.74** | 91.96 | 36.39 |
| PRQ (Ours) | 1.5 | 16 | 33.43 | **44.70** | **9.17** | **32.82** | **50.12** | 11.44 | **92.70** | **39.20** |

_Table 18._ Weight post-training quantization results on Nemotron-3 Super 120B-A12B. Block Size 16

_Accuracy (%)_

| Method | Bits | Dim | MMLU | GPQA | AIME | LiveCode | IF | SciCode | Ruler | Average |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 16 | - | 80.78 | 80.30 | 91.88 | 74.08 | 61.71 | 41.52 | 96.62 | 75.27 |
| NVFP4 | 4.5 | 1 | 80.52 | 79.80 | 92.08 | 75.40 | 62.71 | 42.50 | 96.88 | 75.70 |
| CLVQ (HIGGS) | 3.5 | 2.5 | 80.64 | 78.28 | 90.83 | 71.51 | 63.62 | 39.84 | 96.75 | 74.50 |
| PRQ (Ours) | 3.5 | 4 | 79.99 | 80.56 | 90.83 | 75.70 | 61.75 | 40.43 | 96.61 | 75.12 |
| E8P (QUIP#) | 2.5 | 8 | 75.52 | 61.62 | 70.42 | 59.62 | 59.38 | 32.25 | 95.45 | 64.89 |
| CLVQ (HIGGS) | 2.5 | 4 | 77.05 | 66.16 | 71.67 | 60.87 | 58.25 | 33.83 | 95.37 | 66.17 |
| Lloyd-Max | 2.5 | 4 | 79.42 | 76.52 | 89.79 | **71.73** | 61.21 | 40.43 | 96.39 | 73.64 |
| Lloyd-Max | 2.5 | 8 | **79.60** | **77.27** | **90.00** | 71.59 | 62.33 | 40.14 | **96.45** | **73.91** |
| PRQ (Ours) | 2.5 | 8 | 78.25 | 77.02 | 88.96 | 68.50 | **64.21** | **40.73** | 96.12 | 73.40 |
| E8 | 1.5 | 8 | 30.91 | 25.25 | 0.00 | – | 14.75 | – | 90.08 | – |
| Lloyd-Max | 1.5 | 4 | 65.95 | 56.31 | 36.04 | – | 54.54 | 24.36 | 94.35 | – |
| Lloyd-Max | 1.5 | 8 | 59.97 | 40.40 | 11.25 | – | 49.96 | | 93.48 | |
| Lloyd-Max | 1.5 | 16 | 63.74 | 42.42 | 17.29 | 29.96 | 50.62 | 18.84 | 93.52 | 45.20 |
| Binary | 1.5 | 1 | 35.18 | 27.02 | 0.00 | – | 23.21 | – | 90.18 | |
| PRQ (Ours) | 1.5 | 16 | 65.67 | 53.28 | 32.71 | 46.62 | 54.46 | 25.94 | 94.27 | 53.28 |

_Table 19._ Weight PTQ results on DeepSeek-R1 with microblock scaling (block size 16). Entries marked as _t_ out indicate runs that timed out due to severe accuracy degradation.

_Accuracy (%)_

| Method | Bits | Dim | MMLU$\uparrow$ | GPQA$\uparrow$ | AIME$\uparrow$ | LiveCode$\uparrow$ | SciCode$\uparrow$ | Average$\uparrow$ |
|---|---|---|---|---|---|---|---|---|
| Baseline | 16 | - | 86.98 | 71.21 | 64.79 | 60.21 | 41.86 | 65.01 |
| NVFP4 | 4.5 | 1 | 86.95 | 71.21 | 64.70 | 60.21 | 41.86 | 64.99 |
| CLVQ (HIGGS) | 3.5 | 2 | 86.90 | 71.21 | 63.54 | 59.40 | 38.76 | 63.96 |
| PRQ (Ours) | 3.5 | 4 | **86.98** | 70.83 | **64.79** | **59.99** | **40.24** | **64.57** |
| E8P (QUIP#) | 2.5 | 8 | 83.54 | 64.46 | 46.67 | 46.40 | 34.22 | 55.06 |
| CLVQ (HIGGS) | 2.5 | 4 | 84.05 | 65.40 | 48.54 | 47.21 | 32.74 | 55.59 |
| PRQ (Ours) | 2.5 | 8 | **86.53** | **69.13** | **61.46** | **58.88** | **38.06** | **62.81** |
| Binary | 1.5 | 1 | 43.32 | tout | tout | 0.00 | tout | – |
| E8 | 1.5 | 8 | 35.53 | tout | tout | tout | tout | – |
| Lloyd-Max | 1.5 | 16 | 75.83 | 50.57 | 16.88 | 24.82 | 17.36 | 37.09 |
| PRQ (Ours) | 1.5 | 16 | **79.18** | **55.43** | **31.25** | **34.88** | **23.96** | **44.94** |

**Results with FP4 microscaling** Tables 17, 18, and 19 report PTQ results on Nemotron-3 Nano (Blakeman et al., 2025), Nemotron-3 Super (Chandiramani et al., 2026) and DeepSeek-R1 (DeepSeek-AI, 2025) respectively with microscaling (block size 16).

### B.4. QAD setup and results on Nemotron models

Further we extended QAD on a larger Nemotron-3 Super model 120B MoE with 12B active parameters (Chandiramani et al., 2026). A detailed table 20 and 21 comparing PRQ against prior codebooks, including the Gaussian-grid codebooks used in HIGGS (Malinovskii et al., 2025), the E8/E8P lattice-based codebooks from QUIP (Tseng et al., 2024a), and binary codebooks at 1 bit is shown for Nemotron Nano and Nemotron Super models.

QAD requires significantly less data than the original model training. The exact amount of tokens depend on the model size and task complexity. For Nemotron-3 Nano model we required 10–20B tokens for the model to convergence where as for Nemotron-3 Super we were able to reach convergence within 3B tokens.

Ablations were performed over learning rate(lr) and loss functions. We studied 4 different learning rate obtained from last stage of post-training and found that lr 5e-6 with cosine decay reaching minimum lr of 5e-7 gave the best accuracy recovery. We also studied 4 loss functions - KL divergence, Hidden-cosine, Jensen-Shannon Divergence (Egiazarian et al., 2026) and Jaccard loss and found out that Jaccard loss gave the best accuracy recovery even in the most aggressive case of 1 bit. To have a consistent recipe for all formats, we kept the same learning rate schedule and loss function across all formats.

GPU requirements per-format for each model is as follows: Nemotron Nano was finetuned on 5,120 Nvidia H100 GPU-hrs and Nemotron Super required 24,500 H100 GPU-hrs.

_Table 20._ Weight Quantization-Aware Distillation results on Nemotron-3 Nano

_Accuracy (%) Higher is better_

| Method | Bits | Dim | MMLU | GPQA | AIME | LiveCode | IF | SciCode | Ruler | Average |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 16 | – | 54.02 | 74.40 | 35.21 | 67.84 | 65.20 | 31.85 | 95.45 | 60.57 |
| NVFP4 | 4.5 | 1 | 54.25 | 71.91 | 33.95 | 66.88 | 62.50 | 31.75 | 94.95 | 59.46 |
| CLVQ (HIGGS) | 3 | 2 | 52.98 | 73.43 | 35.00 | 67.76 | 64.00 | 33.33 | 94.67 | 60.17 |
| PRQ (Ours) | 3 | 4 | 53.98 | 74.54 | 35.41 | 66.96 | 62.96 | 29.68 | 94.30 | 59.69 |
| E8P (QUIP#) | 2 | 8 | 52.60 | 71.72 | 33.33 | 67.69 | 63.54 | 31.95 | 94.64 | 59.35 |
| CLVQ (HIGGS) | 2 | 4 | 54.65 | 70.51 | 33.13 | 64.32 | 62.40 | 30.67 | 94.56 | 58.61 |
| PRQ (Ours) | 2 | 8 | 52.54 | 70.20 | 33.33 | 65.79 | 62.36 | 30.28 | 94.82 | 58.47 |
| E8 | 1 | 8 | 51.09 | 58.28 | 30.42 | 56.68 | 54.17 | 22.09 | 93.48 | 52.32 |
| Binary | 1 | 1 | 36.31 | 21.92 | 0.20 | 1.83 | 18.47 | 0 | 74.09 | 21.83 |
| PRQ (Ours) | 1 | 16 | 51.22 | 61.62 | 31.87 | 58.81 | 58.76 | 25.64 | 94.20 | 54.58 |

_Table 21._ Weight Quantization-Aware Distillation results on Nemotron-3 Super. Entries marked ”–” either timed out or didn’t successfully run.

_Accuracy (%) Higher is better_

| Method | Bits | Dim | MMLU | GPQA | AIME | LiveCode | IF | SciCode | Ruler | Average |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 16 | – | 80.84 | 79.80 | 91.46 | 75.99 | 62.58 | 40.53 | 96.81 | 75.43 |
| NVFP4 | 4.5 | 1 | 80.43 | 79.60 | 92.29 | 74.89 | 62.83 | 40.34 | 96.68 | 75.29 |
| CLVQ (HIGGS) | 3 | 2 | 78.39 | 79.29 | 90.21 | 74.89 | 62.80 | 41.32 | 96.83 | 74.81 |
| E8P (QUIP#) | 2 | 8 | 79.66 | – | 90.63 | – | 61.63 | 41.32 | 96.94 | – |
| CLVQ (HIGGS) | 2 | 4 | 73.1 | – | 68.54 | – | – | 32.94 | 95.50 | – |
| PRQ (Ours) | 2 | 8 | 80.08 | 77.98 | 91.04 | 73.35 | 60.83 | 41.12 | 96.71 | 74.44 |
| E8 | 1 | 8 | 65.79 | – | 50.83 | 64.61 | – | 40.53 | 95.40 | – |
| Binary | 1 | 1 | 58.94 | – | 10.83 | – | – | – | 82.41 | – |
| PRQ (Ours) | 1 | 16 | 77.02 | 73.73 | 82.50 | 68.36 | 58.62 | 35.99 | 96.65 | 70.41 |

## C. Raw Performance Measurements on DGX Spark

This appendix lists the measurements summarized in Section 5.

### C.1. Kernel Benchmark

**Workloads.** Each model contributes the two projections of one MLP (Table 22). $T$ is the number of input tokens of one GEMM call. PRQ1, PRQ2 and PRQ3 use one signed scale per 128 weights. A4 kernels take FP4 activations with one scale per 16 elements and are compared with the CUTLASS NVFP4 kernel; A16 kernels take BF16 activations and are compared with BF16 torch.mm.

**Measurement.** Each kernel is captured in a CUDA graph and timed with CUDA events, with the L2 cache flushed before every timed replay. A reported latency is the median of the trial medians (two warm-ups, three trials, three samples per trial). Tile shapes were tuned on the Nemotron 3.5 Super and Lightning projections; the other shapes were swept over the winning configurations for the same token count and variant, and the winners were timed again for reporting. Given the sample count, gaps of a few percent around parity are within measurement noise. Latencies cover the GEMM only and exclude activation quantization, packing, nonlinearities and routing.

_Table 22._ Projections timed in the kernel benchmark, as output width $\times$ reduction width.

| Model | First projection | First | Down |
|---|---|---|---|
| Nemotron 3.5 Super | up | 5376$\times$4096 | 4096$\times$5376 |
| Nemotron 3.5 Lightning | up | 3712$\times$2688 | 2688$\times$3712 |
| Gemma 4 26B | gate+up | 4224$\times$2816 | 2816$\times$2112 |
| Qwen 3.8 Flash-Next | gate+up | 1280$\times$2560 | 2560$\times$640 |
| DeepSeek V4 Flash | gate+up | 4096$\times$4096 | 4096$\times$2048 |

### C.2. End-to-End Measurements

Tables 26 and 27 give the absolute vLLM measurements behind Figure 4: time to first token (TTFT, seconds) and output tokens per second (TPS), with 4K output tokens in every run. Nemotron 3.5 Super does not fit in memory in BF16. A dash marks a configuration that was not measured.

_Table 23._ Combined latency of the two projections for the NVFP4 and BF16 baselines ($\mu$s) and speedup of each PRQ kernel: NVFP4 latency divided by the A4 kernel’s, BF16 latency divided by the A16 kernel’s. Values below one mean PRQ is slower. Table 6 reports the range of each column over the five models.

| Model | $T$ | Baseline NVFP4 | Baseline BF16 | PRQ1 (A4) | PRQ2 (A4) | PRQ3 (A4) | PRQ1 (A16) | PRQ2 (A16) | PRQ3 (A16) |
|---|---|---|---|---|---|---|---|---|---|
| Nemotron 3.5 Super | 1 | 175.5 | 476.9 | 3.71 | 2.33 | 1.68 | 9.66 | 6.38 | 4.54 |
| | 8 | 176.0 | 498.1 | 3.63 | 2.35 | 1.68 | 10.19 | 6.58 | 4.78 |
| | 32 | 177.6 | 520.9 | 3.65 | 2.33 | 1.67 | 8.22 | 6.44 | 4.71 |
| | 128 | 183.5 | 537.0 | 2.81 | 2.10 | 1.51 | 3.13 | 3.02 | 2.77 |
| | 512 | 246.5 | 730.0 | 1.42 | 1.36 | 1.20 | 1.30 | 1.32 | 1.28 |
| | 4096 | 1277.3 | 4333.5 | 1.17 | 1.13 | 1.00 | 1.09 | 1.08 | 1.06 |
| Nemotron 3.5 Lightning | 1 | 84.4 | 270.3 | 2.74 | 1.90 | 1.47 | 8.32 | 6.08 | 4.52 |
| | 8 | 84.6 | 269.9 | 2.63 | 1.90 | 1.49 | 8.24 | 5.99 | 4.73 |
| | 32 | 84.8 | 282.0 | 2.61 | 1.90 | 1.49 | 6.00 | 5.54 | 4.47 |
| | 128 | 90.6 | 295.7 | 1.86 | 1.65 | 1.27 | 3.23 | 3.15 | 2.84 |
| | 512 | 133.8 | 389.3 | 1.34 | 1.23 | 1.13 | 1.39 | 1.42 | 1.34 |
| | 4096 | 651.1 | 2044.3 | 1.20 | 1.16 | 1.00 | 1.07 | 0.92 | 1.05 |
| Gemma 4 26B | 1 | 95.3 | 254.7 | 2.87 | 2.06 | 1.58 | 6.88 | 5.22 | 4.31 |
| | 8 | 78.8 | 241.1 | 2.77 | 1.95 | 1.50 | 7.42 | 5.62 | 4.40 |
| | 32 | 93.0 | 273.9 | 2.77 | 1.87 | 1.54 | 5.49 | 4.89 | 4.07 |
| | 128 | 86.2 | 273.9 | 1.92 | 1.64 | 1.36 | 2.96 | 2.97 | 2.98 |
| | 512 | 121.5 | 339.6 | 1.42 | 1.31 | 1.17 | 1.33 | 1.36 | 1.34 |
| | 4096 | 690.6 | 2069.4 | 1.25 | 1.01 | 1.04 | 1.10 | 0.96 | 0.97 |
| Qwen 3.8 Flash-Next | 1 | 43.0 | 84.3 | 2.16 | 1.63 | 1.57 | 3.74 | 3.24 | 2.63 |
| | 8 | 36.9 | 71.9 | 2.06 | 1.80 | 1.39 | 3.51 | 2.93 | 2.50 |
| | 32 | 43.5 | 79.7 | 2.17 | 1.75 | 1.52 | 2.64 | 2.40 | 2.20 |
| | 128 | 37.6 | 85.4 | 1.24 | 1.16 | 0.93 | 2.50 | 2.36 | 2.12 |
| | 512 | 52.2 | 117.5 | 1.22 | 1.19 | 1.16 | 1.34 | 1.30 | 1.28 |
| | 4096 | 314.4 | 778.0 | 1.08 | 1.20 | 1.21 | 1.34 | 1.38 | 1.18 |
| DeepSeek V4 Flash | 1 | 113.2 | 338.7 | 3.12 | 2.12 | 1.62 | 8.84 | 6.31 | 4.68 |
| | 8 | 109.3 | 349.2 | 2.88 | 1.95 | 1.61 | 8.91 | 6.23 | 4.65 |
| | 32 | 100.7 | 332.6 | 2.63 | 1.98 | 1.50 | 7.15 | 5.83 | 4.75 |
| | 128 | 106.4 | 355.0 | 2.17 | 1.72 | 1.35 | 3.23 | 3.10 | 2.80 |
| | 512 | 170.5 | 566.6 | 1.47 | 1.31 | 1.22 | 1.60 | 1.47 | 1.60 |
| | 4096 | 802.6 | 2570.2 | 1.22 | 1.18 | 1.06 | 1.11 | 1.11 | 1.08 |

_Table 24._ Latency of each projection in $\mu$s (Nemotron 3.5 Super, Nemotron 3.5 Lightning, Gemma 4 26B). _first_ is the up or fused gate+up projection of Table 22.

| Model | Proj. | $T$ | Baseline NVFP4 | Baseline BF16 | PRQ1 (A4) | PRQ2 (A4) | PRQ3 (A4) | PRQ1 (A16) | PRQ2 (A16) | PRQ3 (A16) |
|---|---|---|---|---|---|---|---|---|---|---|
| Nemotron 3.5 Super | first | 1 | 87.8 | 273.4 | 24.6 | 37.6 | 52.3 | 24.6 | 37.8 | 53.0 |
| | | 8 | 87.3 | 248.5 | 24.3 | 36.6 | 51.9 | 24.3 | 38.6 | 52.2 |
| | | 32 | 88.8 | 258.1 | 24.3 | 37.6 | 53.0 | 28.9 | 39.9 | 55.3 |
| | | 128 | 90.8 | 265.9 | 30.4 | 42.8 | 61.1 | 79.6 | 81.6 | 91.9 |
| | | 512 | 120.5 | 374.5 | 87.7 | 91.9 | 102.2 | 262.5 | 270.0 | 278.6 |
| | | 4096 | 628.4 | 2137.8 | 539.4 | 554.7 | 621.6 | 1942.2 | 1948.4 | 2007.8 |
| | down | 1 | 87.7 | 203.5 | 22.7 | 37.9 | 52.2 | 24.8 | 36.9 | 51.9 |
| | | 8 | 88.8 | 249.5 | 24.3 | 38.5 | 52.9 | 24.6 | 37.0 | 51.9 |
| | | 32 | 88.8 | 262.9 | 24.3 | 38.6 | 53.2 | 34.5 | 40.9 | 55.3 |
| | | 128 | 92.7 | 271.0 | 34.8 | 44.7 | 60.4 | 92.2 | 96.0 | 102.1 |
| | | 512 | 126.0 | 355.6 | 85.8 | 89.9 | 102.4 | 299.0 | 284.7 | 290.8 |
| | | 4096 | 648.9 | 2195.7 | 550.6 | 577.3 | 660.7 | 2042.2 | 2047.9 | 2072.7 |
| Nemotron 3.5 Lightning | first | 1 | 41.7 | 133.3 | 14.7 | 22.2 | 28.7 | 16.4 | 22.2 | 29.4 |
| | | 8 | 42.7 | 135.9 | 16.1 | 22.2 | 28.5 | 16.4 | 22.5 | 28.7 |
| | | 32 | 41.7 | 142.3 | 16.1 | 22.4 | 28.7 | 22.2 | 24.3 | 31.4 |
| | | 128 | 45.8 | 148.2 | 22.2 | 26.3 | 34.4 | 50.9 | 51.2 | 57.2 |
| | | 512 | 71.7 | 208.4 | 53.1 | 60.1 | 63.2 | 136.9 | 138.2 | 147.2 |
| | | 4096 | 333.5 | 1037.0 | 272.5 | 284.8 | 314.4 | 934.9 | 1038.4 | 974.5 |
| | down | 1 | 42.7 | 137.0 | 16.1 | 22.3 | 28.6 | 16.1 | 22.2 | 30.4 |
| | | 8 | 41.9 | 133.9 | 16.1 | 22.2 | 28.4 | 16.4 | 22.6 | 28.4 |
| | | 32 | 43.1 | 139.7 | 16.4 | 22.2 | 28.4 | 24.8 | 26.6 | 31.7 |
| | | 128 | 44.8 | 147.5 | 26.4 | 28.4 | 36.7 | 40.7 | 42.7 | 47.0 |
| | | 512 | 62.1 | 180.9 | 46.7 | 48.8 | 55.0 | 143.0 | 136.8 | 143.0 |
| | | 4096 | 317.6 | 1007.3 | 268.3 | 276.6 | 334.9 | 973.5 | 1175.6 | 972.9 |
| Gemma 4 26B | first | 1 | 61.7 | 167.6 | 21.1 | 29.9 | 39.9 | 21.2 | 30.4 | 36.8 |
| | | 8 | 47.4 | 156.4 | 16.2 | 24.3 | 31.5 | 18.1 | 24.7 | 32.5 |
| | | 32 | 59.4 | 187.1 | 21.2 | 31.5 | 37.2 | 25.6 | 33.5 | 42.0 |
| | | 128 | 50.7 | 175.9 | 24.6 | 30.5 | 36.9 | 51.9 | 55.3 | 59.4 |
| | | 512 | 73.6 | 213.7 | 53.0 | 56.0 | 63.1 | 159.4 | 155.3 | 159.8 |
| | | 4096 | 380.2 | 1196.3 | 318.3 | 324.3 | 367.3 | 1060.6 | 1272.5 | 1255.7 |
| | down | 1 | 33.5 | 87.1 | 12.1 | 16.4 | 20.5 | 15.8 | 18.4 | 22.3 |
| | | 8 | 31.4 | 84.7 | 12.3 | 16.1 | 20.9 | 14.3 | 18.1 | 22.3 |
| | | 32 | 33.6 | 86.8 | 12.3 | 18.1 | 23.3 | 24.3 | 22.5 | 25.3 |
| | | 128 | 35.5 | 98.0 | 20.2 | 22.2 | 26.4 | 40.6 | 36.8 | 32.5 |
| | | 512 | 47.8 | 126.0 | 32.8 | 36.5 | 40.7 | 96.3 | 93.9 | 94.2 |
| | | 4096 | 310.4 | 873.1 | 234.5 | 356.1 | 294.1 | 816.9 | 881.4 | 869.5 |

_Table 25._ Latency of each projection in $\mu$s (Qwen 3.8 Flash-Next, DeepSeek V4 Flash).

| Model | Proj. | $T$ | Baseline NVFP4 | Baseline BF16 | PRQ1 (A4) | PRQ2 (A4) | PRQ3 (A4) | PRQ1 (A16) | PRQ2 (A16) | PRQ3 (A16) |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen 3.8 Flash-Next | first | 1 | 29.6 | 57.1 | 12.0 | 18.2 | 17.5 | 14.5 | 16.1 | 20.2 |
| | | 8 | 22.5 | 45.3 | 9.9 | 12.3 | 16.4 | 12.3 | 14.3 | 18.4 |
| | | 32 | 22.5 | 48.3 | 10.3 | 12.9 | 16.2 | 18.2 | 18.8 | 22.2 |
| | | 128 | 22.5 | 53.0 | 18.4 | 20.3 | 26.3 | 20.2 | 22.1 | 24.2 |
| | | 512 | 27.7 | 74.6 | 22.5 | 22.5 | 24.5 | 55.0 | 55.3 | 57.1 |
| | | 4096 | 181.6 | 532.2 | 175.0 | 144.1 | 141.1 | 393.9 | 379.6 | 473.4 |
| | down | 1 | 13.4 | 27.2 | 7.9 | 8.2 | 9.9 | 8.0 | 9.9 | 11.9 |
| | | 8 | 14.3 | 26.6 | 8.0 | 8.2 | 10.2 | 8.2 | 10.2 | 10.3 |
| | | 32 | 21.0 | 31.4 | 9.8 | 12.0 | 12.4 | 12.0 | 14.5 | 14.1 |
| | | 128 | 15.0 | 32.4 | 12.0 | 12.2 | 14.0 | 14.0 | 14.0 | 16.1 |
| | | 512 | 24.5 | 43.0 | 20.2 | 21.2 | 20.7 | 32.8 | 34.8 | 34.8 |
| | | 4096 | 132.8 | 245.8 | 117.2 | 118.7 | 119.0 | 186.3 | 185.0 | 184.5 |
| DeepSeek V4 Flash | first | 1 | 76.6 | 226.3 | 23.0 | 33.5 | 45.8 | 24.3 | 33.5 | 46.8 |
| | | 8 | 73.7 | 233.5 | 23.9 | 36.5 | 43.7 | 25.1 | 35.8 | 50.2 |
| | | 32 | 64.2 | 211.0 | 22.2 | 30.8 | 41.7 | 28.4 | 34.8 | 43.6 |
| | | 128 | 69.4 | 225.3 | 30.4 | 37.6 | 48.9 | 71.4 | 73.7 | 81.8 |
| | | 512 | 111.4 | 404.1 | 73.2 | 84.7 | 89.0 | 235.5 | 270.0 | 234.5 |
| | | 4096 | 494.3 | 1721.9 | 425.7 | 438.0 | 483.5 | 1527.5 | 1531.5 | 1578.7 |
| | down | 1 | 36.6 | 112.4 | 13.2 | 19.8 | 24.3 | 14.1 | 20.2 | 25.5 |
| | | 8 | 35.5 | 115.7 | 14.1 | 19.5 | 24.3 | 14.1 | 20.2 | 24.9 |
| | | 32 | 36.5 | 121.6 | 16.0 | 20.2 | 25.2 | 18.1 | 22.2 | 26.3 |
| | | 128 | 37.0 | 129.7 | 18.6 | 24.2 | 29.8 | 38.6 | 40.7 | 44.8 |
| | | 512 | 59.1 | 162.5 | 42.7 | 45.0 | 50.9 | 119.0 | 116.1 | 118.9 |
| | | 4096 | 308.4 | 848.3 | 234.3 | 241.3 | 270.2 | 780.3 | 790.2 | 803.4 |

_Table 26._ End-to-end results on DGX Spark for a single request, by input length (tokens). TTFT in seconds (lower is better), TPS in output tokens per second (higher is better).

| Model | Format | TTFT 1K | TTFT 8K | TTFT 32K | TTFT 128K | TPS 1K | TPS 8K | TPS 32K | TPS 128K |
|---|---|---|---|---|---|---|---|---|---|
| Qwen 3.8 27B | BF16 | 0.73 | 5.44 | 23.7 | 129.0 | 4.5 | 4.4 | 4.3 | 3.8 |
| | NVFP4 | 0.39 | 3.26 | 15.4 | 96.2 | 7.9 | 7.7 | 7.4 | 6.2 |
| | IQ2 | 0.92 | 5.72 | 25.0 | 133.0 | 9.3 | 9.1 | 8.6 | 7.0 |
| | PRQ2 (ours) | 0.42 | 3.27 | 15.2 | 93.8 | 10.0 | 9.7 | 9.2 | 7.4 |
| | PRQ1 (ours) | 0.41 | 3.27 | 15.1 | 94.1 | 10.9 | 10.6 | 10.0 | 7.8 |
| Nemotron 3.5 Super | BF16 | | | does not fit in memory | | | | | |
| | NVFP4 | 0.63 | 3.42 | 14.5 | 69.5 | 11.5 | 11.5 | 11.4 | 10.9 |
| | IQ2 | 0.57 | 3.80 | 15.8 | 75.1 | 12.6 | 12.6 | 12.5 | 12.0 |
| | PRQ2 (ours) | 0.46 | 2.95 | 12.6 | 61.5 | 12.4 | 12.4 | 12.5 | 12.0 |
| | PRQ1 (ours) | 0.44 | 2.92 | 12.7 | 61.9 | 13.0 | 13.0 | 12.9 | 12.3 |
| Gemma 4 26B | BF16 | 0.29 | 1.71 | 9.86 | 103.3 | 23.2 | 22.7 | 21.5 | 17.9 |
| | NVFP4 | 0.16 | 1.28 | 8.07 | 79.5 | 29.1 | 28.6 | 27.1 | 22.1 |
| | IQ2 | 0.18 | 1.52 | 9.04 | 83.7 | 30.9 | 30.4 | 28.3 | 22.8 |
| | PRQ2 (ours) | 0.15 | 1.26 | 7.98 | 79.2 | 31.1 | 30.4 | 28.4 | 22.8 |
| | PRQ1 (ours) | 0.14 | 1.25 | 8.00 | 79.1 | 31.5 | 30.9 | 29.2 | 23.4 |

_Table 27._ End-to-end results on DGX Spark for concurrent requests, by batch size. TTFT in seconds (lower is better), TPS in output tokens per second (higher is better).<sup>∗</sup>: not measured; interpolated from the measurements at batch sizes 4 and 16 (TTFT linearly, TPS geometrically).

| Model | Format | TTFT 2 | TTFT 4 | TTFT 8 | TPS 2 | TPS 4 | TPS 8 |
|---|---|---|---|---|---|---|---|
| Qwen 3.8 27B | BF16 | 35.4 | 60.9 | 110.0 | 4.0 | 3.6 | 3.0 |
| | NVFP4 | 24.2 | 42.0 | 78.2 | 6.8 | 5.8 | 4.5 |
| | IQ2 | 36.9 | 64.5 | 116.1 | 7.8 | 6.5 | 4.8 |
| | PRQ2 (ours) | 23.3 | 40.4 | 73.7 | 8.4 | 7.0 | 5.2 |
| | PRQ1 (ours) | 23.0 | 40.1 | 73.2 | 9.0 | 7.4 | 5.4 |
| Nemotron 3.5 Super | BF16 | does not fit in memory | | | | | |
| | NVFP4 | 19.1 | 33.0 | 60.0<sup>∗</sup> | 10.4 | 7.8 | 7.2<sup>∗</sup> |
| | IQ2 | 23.9 | 42.2 | 75.0 | 11.4 | 9.4 | 6.9 |
| | PRQ2 (ours) | 19.1 | 34.2 | 62.4 | 11.4 | 9.5 | 7.1 |
| | PRQ1 (ours) | 19.0 | 34.2 | 62.3 | 12.1 | 10.3 | 7.9 |
| Gemma 4 26B | BF16 | 14.8 | 24.9 | 44.5 | 18.7 | 13.2 | 9.2 |
| | NVFP4 | 11.7 | 19.7 | 36.3 | 27.8 | 21.8 | 15.2 |
| | IQ2 | 13.6 | 22.8 | 41.4 | 28.1 | 21.2 | 14.4 |
| | PRQ2 (ours) | 12.2 | 20.7 | 37.3 | 28.4 | 21.4 | 14.8 |
| | PRQ1 (ours) | 12.2 | 20.6 | 37.2 | 29.1 | 22.0 | 15.2 |
