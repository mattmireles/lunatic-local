# Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design

> **Paper metadata**
>
> - **Authors:** Yudi Zhang, Weilin Zhao, Xu Han, Tiejun Zhao, Wang Xu, Hailong Cao, Conghui Zhu
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2025-05-28; revision 2025-05-29
> - **Identifier:** arXiv:2505.22179v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2505.22179v2)
> - **Ingest source:** `README/Papers/pdfs/speculative-decoding-meets-quantization-compatibility-evaluation-and-hierarchical-framework-design.pdf` ([PDF](https://arxiv.org/pdf/2505.22179v2))
> - **Source SHA-256:** `e008af73be36eb76c9539c2c1f7fcc0d1a00bd67386211cf913ffb1088452795`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2505.22179v2) — panel captions for Figures 2, 3; HTML SHA-256 `1fb05cc6ca9f2ccc85e21ed77251dc224df6b8232195bff2a281565645ab00c8`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [BASS: Batched Attention-optimized Speculative Sampling](./bass-batched-attention-optimized-speculative-sampling.md) — Compare verification widths only after naming hardware, precision and timing boundary.
- [Recurrent Drafter for Fast Speculative Decoding in Large Language Models](./recurrent-drafter-for-fast-speculative-decoding-in-large-language-models.md) — Compare verification widths only after naming hardware, precision and timing boundary.
- [CATS: Cascaded Adaptive Tree Speculation for Memory-Limited LLM Inference Acceleration](./cats-cascaded-adaptive-tree-speculation-for-memory-limited-llm-inference.md) — Compare proposal quality with total verification work.
- **Papers:** [Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine](./2026-billah-stacking-llm-inference-optimizations-when-individual.md) — cites this paper (arXiv:2505.22179)
- **Papers:** [FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding](./flashlight-preserving-accepted-prefixes-in-low-bit-speculative-decoding.md) — cites this paper (arXiv:2505.22179)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving](./qserve-w4a8kv4-quantization-and-system-co-design-for-efficient-llm-serving.md) — cited in references (arXiv:2405.04532)
- **Papers:** [QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache](./quantspec-self-speculative-decoding-with-hierarchical-quantized-kv-cache.md) — cited in references (arXiv:2502.10424)

---

# Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design

Yudi Zhang<sup>1</sup>, Weilin Zhao<sup>2</sup>, Xu Han<sup>2</sup>, Tiejun Zhao<sup>1*</sup>, Wang Xu<sup>2∗</sup>, Hailong Cao<sup>1</sup>, Conghui Zhu<sup>1</sup>

1Faculty of Computing, Harbin Institute of Technology, Harbin, China. 2Tsinghua University, Beijing, China.

yudizhang@stu.hit.edu.cn, tjzhao@hit.edu.cn, xwjim812@gmail.com

## Abstract

Speculative decoding and quantization effectively accelerate memory-bound inference of large language models. Speculative decoding mitigates the memory bandwidth bottleneck by verifying multiple tokens within a single forward pass, which increases computational effort. Quantization achieves this optimization by compressing weights and activations into lower bit-widths and also reduces computations via low-bit matrix multiplications. To further leverage their strengths, we investigate the integration of these two techniques. Surprisingly, experiments applying the advanced speculative decoding method EAGLE-2 to various quantized models reveal that the memory benefits from 4-bit weight quantization are diminished by the computational load from speculative decoding. Specifically, verifying a tree-style draft incurs significantly more time overhead than a single-token forward pass on 4-bit weight quantized models. This finding led to our new speculative decoding design: a hierarchical framework that employs a small model as an intermediate stage to turn tree-style drafts into sequence drafts, leveraging the memory access benefits of the target quantized model. Experimental results show that our hierarchical approach achieves a 2.78× speedup across various tasks for the 4-bit weight Llama-3-70B model on an A100 GPU, outperforming EAGLE-2 by 1.31×. Code available at https://github.com/AI9Stars/SpecMQuant.

## 1 Introduction

The excellent performance of Large Language Models (LLMs) across diverse domains has driven their widespread integration into everyday applications (Brown et al., 2020; Grattafiori et al., 2024; Guo et al., 2025). However, the large-scale parameters and auto-regressive decoding make inference memory-bound (Patterson, 2004; Shazeer, 2019), particularly on the single-batch inference of resource-constrained devices with model weights dominating memory bandwidth.

* indicates corresponding authors.

To mitigate this memory bandwidth bottleneck, speculative decoding (Leviathan et al., 2023; Chen et al., 2023) and quantization (Frantar et al., 2022; Xiao et al., 2023) are commonly employed in LLM deployment. ***Speculative decoding*** generates multiple tokens in a single forward pass by verifying draft outputs, reducing memory access frequency through increased computation. Among these methods, self-speculative decoding uses a draft model with the same architecture as the target model (Sun et al., 2024a; Sadhukhan et al., 2025). On the other hand, another approach employs a lightweight and independent draft model (Cai et al., 2024; Li et al., 2024b). Concurrently, ***quantization*** improves LLM inference efficiency by reducing memory and computation demands, including weight-only quantization (Frantar et al., 2022), weight-activation quantization (Xiao et al., 2023), and KV cache quantization (Hooper et al., 2024).

Recently, several studies have explored integrating quantization into self-speculative frameworks, whose draft model shares the architecture with the target model but differs in precision. QSpec (Zhao et al., 2024) drafts using 4-bit weights shared with the target model but employing lower-precision 4-bit activations. QuantSpec (Tiwari et al., 2025) drafts with 4-bit quantized weights and a 4-bit hierarchical KV cache. ML-SpecQD (Georganas et al., 2025) similarly employs the 4-bit version of the target model as the draft and further introduces a smaller 4-bit model to enable a multi-level speculative decoding method.

However, self-speculative decoding, which uses the same architecture for both draft and target models, inherently limits speedup. In contrast, speculative decoding methods with a lightweight draft model achieve superior speedup, as demonstrated by the state-of-the-art approach EAGLE (Li et al., 2025). To further enhance acceleration and combine the benefits of speculative decoding and quantization, we integrate these two techniques by applying the speculative decoding method with a lightweight draft model to a quantized target model. Given that speculative decoding and quantization mitigate memory bottlenecks from different perspectives, it is necessary to study their compatibility systematically. In this paper, we explore two key questions: (1) **How does the integration of speculative decoding and quantization perform?** Do these two techniques conflict in terms of mitigating memory bottlenecks? (2) **Within the integrated framework, what are the dominant factors that affect the overall speedup?**

To achieve the objectives, we first integrated the advanced speculative method EAGLE-2 (Li et al., 2024a) and various optimized quantization kernels into a highly optimized native C and CUDA implementation. This implementation filters out non-algorithmic overheads from Python inefficiencies (Zhao et al., 2025), thereby revealing each method’s true speedup. The results of reliable experiments across various integration schemes show that EAGLE-2 provides limited benefit for 4-bit weight quantized models (W4A16 and W4A8), indicating a potential conflict. Subsequently, we systematically experimented with various draft tree sizes to identify the factors behind the integration conflict. We find that the increased computational load of tree-style draft verification undermines the memory access benefits from 4-bit weight quantization, leading to limited compatibility.

Motivated by this finding, we propose to design a hierarchical speculative decoding framework for W4A16 quantized models, which have low memory bandwidth demand and near-lossless performance. To fully leverage the memory advantages of such 4-bit quantized models, we introduce an intermediate stage between EAGLE-2 and the quantized target model, which employs a small model for tree-style verification, turning tree drafts into sequence drafts, enabling fast and accurate drafting without imposing significant verification computational overhead. Across various tasks with the W4A16 Llama-3-70B model on a single A100 GPU, our hierarchical framework achieves 2.78× speedup, outperforming the advanced EAGLE-2 method by 1.31×.

## 2 Preliminary

In this section, we present the speculative decoding method EAGLE-2, the quantization schemes (W8A8, W4A16, and W4A8) investigated in this paper, and the performance of quantized models.

### 2.1 Speculative Decoding

Speculative Decoding presents a draft-then-verify decoding paradigm. EAGLE-2 uses a lightweight module that consists of a single Transformer layer and uses the original LM Head to generate tree-style draft tokens auto-regressively. It dynamically adjusts the draft tree structure by adopting beam-search algorithm based on the softmax output of the draft model. During drafting, the draft model forwards $d$ times and selects the top $n$ probability tokens from the beam search history as the draft, where $d$ is the search depth and $n$ is the tree size.

Let $\tau(n, d)$ denote the expected accepted length, defined as the expected number of tokens accepted by the target model after verifying the drafts. $T_d$ and $T_t$ denote the decoding time of the draft model and target model, respectively. $T_v(n)$ denotes the time taken by the target model to verify $n$ tokens. $T_{\mathrm{avg}}^{\mathrm{sd}}$ represents the expected latency per token for speculative decoding. The speedup effect of speculative decoding can be understood with the following equation (Sadhukhan et al., 2025):

$$
\frac{T_{\mathrm{avg}}^{\mathrm{sd}}}{T_t} = \frac{1}{\tau(n, d)}\left(d \cdot \frac{T_d}{T_t} + \frac{T_v(n)}{T_t}\right) \tag{1}
$$

The impressive speedup achieved by EAGLE-2 is mainly attributed to three factors:(1) a high excepted accepted length $\tau(n, d)$, (2) a low draft-to-target decoding time ratio $T_d/T_t$ close to 0, (3) a low target verification-to-decoding time ratio $T_v(n)/T_t$ close to 1. In addition, these three factors also guide our subsequent speed analysis when combined with quantization.

### 2.2 Quantization

Quantization methods compress model weights and activations into low-bit representations. In this paper, we denote x-bit weight and y-bit activation quantization precision in LLM as WxAy. The following is a brief introduction of quantization precisions and algorithms investigated in this paper:

***W8A8:*** For 8-bit weight-activation quantization, SmoothQuant (Xiao et al., 2023) shifts the quantization difficulty from activations to weights. We adopted SmoothQuant with channel-wise scaling in our W8A8 experiments. This method leverages INT8 Tensor Cores to lower computation costs.

***W4A16:*** GPTQ (Frantar et al., 2022) adopts second-order information to minimize precision loss for weight-only quantization. We adopted GPTQ to symmetrically quantize weights to 4-bit with a group size of 128 while keeping activation 16-bit. This method mitigates memory bottleneck.

***W4A8:*** To achieve 4-bit weights and 8-bit activations, QoQ (Lin et al., 2024b) employs an asymmetric scheme with better accuracy performance and QQQ (Zhang et al., 2024) employs a symmetric quantization scheme for superior efficiency. They support 4-bit weight quantization with both per-channel and per-group granularity, while enabling matrix multiplications on INT8 Tensor Cores.

In both W4A8 quantization methods, rotation with Hadamard transformation (Ashkboos et al., 2024) was introduced as a general offline quantization optimization. Inspired by Sun et al. (2024b) demonstrating that Hadamard transformation can improve the flatness of model weights, we also applied rotation optimization to the W4A16 quantization. Additionally, a subset of 128 sequences sampled from the Pile validation dataset (Gao et al., 2020) was used for calibration.

To evaluate the performance of different quantization precisions, we conduct experiments on Llama-3-8B-Instruct and Llama-3-70B-Instruct models (Grattafiori et al., 2024) quantized with various algorithms. Three benchmarks are evaluated: WikiText2 (Merity et al., 2016) for perplexity, GSM8K (Cobbe et al., 2021) for arithmetic reasoning, and HumanEval (Chen et al., 2021) for code generation. As shown in Table 1, W8A8 and W4A16 achieve the best performance and maintain near-lossless performance, followed by the asymmetric W4A8 quantization method (QoQ), while the symmetric W4A8 algorithm (QQQ) exhibits the most significant degradation.

| Precision | Algorithm | Llama-3-8B-Instruct WikiText2↓ | Llama-3-8B-Instruct GSM8K↑ | Llama-3-8B-Instruct HumanEval↑ | Llama-3-70B-Instruct WikiText2↓ | Llama-3-70B-Instruct GSM8K↑ | Llama-3-70B-Instruct HumanEval↑ |
|---|---|---|---|---|---|---|---|
| FP16 | - | 8.28 | 76.95 | 61.59 | 5.32 | 91.05 | 78.65 |
| W8A8 | SmoothQuant | 8.37(+0.09) | 77.33(+0.38) | 58.54(−3.05) | 5.87(+0.55) | 90.60(−0.45) | 74.39(−4.26) |
| W4A16 | GPTQ-g128 | 8.73(+0.45) | 73.18(−3.77) | 53.05(−8.54) | 5.86(+0.54) | 89.31(−1.74) | 75.00(−3.65) |
| W4A16 | GPTQ-g128+Rot | 8.55(+0.27) | 73.69(−3.26) | 57.93(−3.66) | 5.89(+0.57) | 90.22(−0.83) | 76.22(−2.43) |
| W4A8 | QoQ | 8.73(+0.45) | 73.39(−3.56) | 54.27(−7.32) | 5.97(+0.65) | 88.86(−2.19) | 73.78(−4.87) |
| W4A8 | QoQ-g128 | 8.63(+0.35) | 74.07(−2.88) | 56.10(−5.49) | 5.76(+0.44) | 89.69(−1.36) | 73.78(−4.87) |
| W4A8 | QQQ | 8.84(+0.56) | 71.65(−5.30) | 50.61(−10.98) | 6.44(+1.12) | 87.57(−3.48) | 73.78(−4.87) |
| W4A8 | QQQ-g128 | 8.76(+0.48) | 71.65(−5.30) | 52.44(−9.15) | 6.10(+0.78) | 89.31(−1.74) | 74.39(−4.26) |

Table 1: WikiText2 perplexity with 2048 sequence length, 8-shot performance on GSM8K and zero-shot performance on HumanEval of different quantized method on Llama-3-8B-Instruct and Llama-3-70B-Instruct.

## 3 Experimental Study for Integration

In this section, we first present the setup and our experimental results in Section 3.1 and Section 3.2, respectively. While integration improves overall speedup, applying EAGLE-2 on 4-bit weight quantized models (W4A16 and W4A8) yields limited additional speedups compared to higher precision settings. To investigate this limitation, Section 3.3 explores the underlying factors that hinder further memory bandwidth optimization through experiments with varying draft tree sizes.

### 3.1 Experimental Setup

**Models and Datasets.** We conduct experiments on Llama-3 series models (Grattafiori et al., 2024), including Llama-3-8B-Insturct and Llama-3-70B-Instruct. And we evaluate the decoding speedup of different methods using the multi-turn conversation dataset MT-Bench (Zheng et al., 2023).

**Speculative Decoding.** We adopt EAGLE-2 (Li et al., 2024a) as the speculative method and the implementation in native C and CUDA (Zhao et al., 2025). Following the original settings of EAGLE-2, we set the search depth $d$ to 6 and the tree size $n$ to 60 for the Llama-3-8B-Instruct model, and a search depth $d$ of 6 and a tree size $n$ of 48 for the Llama-3-70B-Instruct model. And we keep the draft model FP16 precision due to the main bottleneck of drafting is the language model head and softmax operation, which are not quantizable (Zhao et al., 2025). Moreover, GPTQ quantization to the draft model leads to substantial degradation of the acceptance rate (Zhao et al., 2024).

**Quantization Methods.** We evaluate several representative quantization methods: W8A8, W4A16, W4A8-QoQ, W4A8-QoQ-g128, W4A8-QQQ, and W4A8-QQQ-g128. For W4A16, we use advanced Marlin kernels (Frantar et al., 2025) adapted by vLLM (Kwon et al., 2023). For W8A8, W4A8-QoQ, and W4A8-QoQ-g128, we adopt the implementation from QServe (Lin et al., 2024b). For W4A8-QQQ and W4A8-QQQ-g128, we employ novel kernels from QQQ (Zhang et al., 2024).

**Hardware.** Experiments are conducted on a single NVIDIA 80G A100 and a single RTX 3090, representing high-performance and consumer-grade GPUs, respectively.

Figure 1: Comparison of speedup ratios for Llama-3-8B (relative to FP16) and Llama-3-70B (relative to W8A8) under various quantization methods and with EAGLE-2 integration. Solid bars show speedup from quantization alone, dashed bars represent the additional speedup from EAGLE-2, and red arrows indicate the relative speedup achieved by EAGLE-2 across different quantized models.

### 3.2 Experimental Observation

Figure 1 presents the speedup performance of speculative decoding EAGLE-2, various quantization methods, and their integration. It also includes the relative speedup improvement contributed by EAGLE-2 while integrating.

**EAGLE-2 vs. quantization.** We compare the speedup achieved by applying EAGLE-2 to FP16 models with the speedup obtained through various quantization methods across different hardware platforms. EAGLE-2 achieves a higher speedup on the high-performance device A100 due to its computation-intensive design as shown in Figure 1(a), while quantization of 4-bit weights (W4A16 and W4A8) yields higher gains on the customer-grad GPU RTX 3090 for its high reduction of memory demands demonstrated in Figure 1(b). Notably, EAGLE-2 is a lossless acceleration method, while quantization may introduce performance degradation, though W4A16 is considered to be nearly lossless.

**Integration and compatibility.** The dashed bars in Figure 1 show that integrating EAGLE-2 with quantization yields additional speedup compared to using either technique alone, except when EAGLE-2 is applied to W4A16 8B model on the RTX 3090. To evaluate the compatibility between EAGLE-2 and different quantization precisions, we present the relative speedup brought by EAGLE-2 across models with different precisions in Figure 1. We observe that, for models with 4-bit weight quantization (W4A16 and W4A8), the relative speedup provided by EAGLE-2 drops significantly compared to FP16 and W8A8, indicating lower compatibility, with W4A16 exhibiting the lowest compatibility. This limited compatibility suggests a potential conflict between 4-bit weight quantization and the EAGLE-2 method. A plausible hypothesis is that *the increased computational overhead from EAGLE-2 diminishes the memory benefits of 4-bit weight optimization, resulting in limited speedup.*

### 3.3 Factors behind Integration Conflict

As indicated in Equation 1, the speedup of speculative decoding depends on three key factors: the average accepted length $\tau(n, d)$, the draft to target decoding time ratio $T_d/T_t$, and the target verification to decoding time ratio $T_v(n)/T_t$. To further understand the conflict underlying the limited compatibility between EAGLE-2 and 4-bit weight quantized models, we analyze the impact of three factors on overall speedup when applying EAGLE-2 to various quantization schemes.

We perform experiments by varying the draft tree size $n$ and corresponding draft forward passes $d$, the only variables in Equation 1 that are strongly correlated with the three factors. For Llama-3-8B and Llama-3-70B, we use $n \in \{30, 40, 50, 60\}$ and $n \in \{24, 32, 40, 48\}$ respectively, with corresponding draft forward passes $d \in \{3, 4, 5, 6\}$. For W4A8, we use the symmetric quantization method QQQ, as it offers higher decoding speedup.

Experimental results are shown in Figures 2 and 3, with speedup in Figures 2c, 2f, and 3c. We find that the size of drafts significantly affects the overall speedup, with **fewer drafts yielding a higher speedup in 4-bit weight models.**

Figure 2: Comparison of average accepted length, verification-to-decoding ratio, and speedup for various quantization precisions (FP16, W8A8, W4A16, W4A8-QQQ, W4A8-QQQ-g128) on Llama-3-8B with EAGLE-2, evaluated on A100 and RTX 3090. Panels (a–c) show A100 results; (d–f) show RTX 3090 results.

(a) Accepted Length (8B, A100)

(b) Verification Ratio (8B, A100)

(c) Speedup (8B, A100)

(d) Accepted Length (8B, 3090)

(e) Verification Ratio (8B, A100)

(f) Speedup (8B, 3090)

***Quantization has minimal impact on average accepted length.*** For different quantization precisions in Figure 2a, 2d, and 3a, the decrease in the average accepted length $\tau$ caused by quantization is minimal compared to FP16, with W4A16 and W8A8 exhibiting nearly no degradation. However, although the average accepted length $\tau$ increases with draft tree size, this increase does not result in improved speedup for 4-bit weight models. It suggests that changes in average accepted length are not the primary factor affecting the integrated speedup for 4-bit weight models.

***Higher draft-to-target decoding time ratio from quantization partly contributes to the higher speedup of fewer drafts.*** The ratio of draft to target decoding time $T_d/T_t$ is another factor affecting the speedup. The decoding speed of the 4-bit weight quantized model is improved compared to the FP16 model as shown in Figure 1, which in turn increases the ratio of draft to target decoding time $T_d/T_t$. According to Leviathan et al. (2023), if the acceptance rate remains almost unchanged while this ratio increases, the optimal speedup is achieved with fewer draft forward passes. This indicates that the increased draft-to-target decoding ratio is one reason why fewer drafts yield higher speedup.

***Verification-to-decoding time ratio of 4-bit weight models favors fewer drafts and undermines EAGLE-2 compatibility.*** As shown in Figures 2b, 2e, and 3b, 4-bit weight quantized models exhibit a significantly greater increase trend in the verification-to-decoding time ratio $T_v(n)/T_t$ with draft tree size compared to FP16 and W8A8 models. For example, the 8B model on the A100 with a draft tree size of 60 shows a ratio below 1.2 for FP16 and W8A8, while W4A16 reaches 1.8, significantly exceeding the ideal value of 1. As a consequence, the increase in the verification-to-decoding ratio for 4-bit quantized models with growing draft tree size drives the decline in integrated speedup, despite gains from longer average accepted length. This clearly indicates the incompatibility between 4-bit weight models and the EAGLE-2 method, where the heavy computation time $T_v(n)$ required during draft verification undermines the memory efficiency gained by the 4-bit weight quantization.

To confirm that the verification-to-decoding ratio and draft-to-decoding ratio contribute to the negative correlation between speedup and draft-tree size in 4-bit quantized models, we compare the speedup of FP16 and W4A16 models with EAGLE-2 under three draft configurations : (1) full-sized tree with 6 forward passes, (2) half-sized tree with 6 forward passes, and (3) half-sized tree with 3 forward passes. Figure 4 shows that reducing tree size decreases speedup for FP16 but improves it for W4A16, indicating that smaller trees better preserve memory efficiency under W4A16’s higher verification-to-decoding ratio. Further W4A16 speedup from fewer draft forward passes also confirms the impact of the higher draft-to-decoding ratio, which is more pronounced in 8B models, since the gap between draft and target model sizes is smaller than that in 70B models.

Figure 3: Comparison of average accepted length, verification-to-decoding ratio, and speedup for various quantization precisions (W8A8, W4A16, W4A8-QQQ, W4A8-QQQ-g128) on Llama-3-70B with EAGLE-2 on A100.

(a) Accepted Length (70B, A100)

(b) Verification Ratio (70B, A100)

(c) Speedup (70B, A100)

In addition, to demonstrate that the increased verification-to-decoding ratio primarily causes the conflict between 4-bit quantization and EAGLE-2 in memory optimization, we compare two methods on a W4A16 70B model: EAGLE-2 and the vanilla speculative decoding. For the latter, we employ a W4A16 8B draft model to generate sequence-style drafts. As shown in Figure 4, despite the increased draft overhead, the vanilla speculative decoding approach outperforms EAGLE-2 due to the low computational cost of its sequential draft verification. This result highlights that the heavy computational cost of tree-style draft verification in EAGLE-2 undermines the memory access advantages of 4-bit weight quantization, explaining the conflict underlying their limited compatibility.

## 4 Hierarchical Framework

For near-lossless W4A16 models, EAGLE-2 is mainly bottlenecked by tree-style draft verification, while vanilla speculative decoding is limited by drafting overhead. To overcome the limitations of both methods, we propose a hierarchical speculative decoding framework. We also evaluate the hierarchical framework across multiple tasks.

### 4.1 Methodology

Building upon the EAGLE-2 framework, we introduce a hierarchical design for W4A16 models by introducing a small intermediate model between the draft and target stages. We adjust the original EAGLE-2 to perform tree-style speculation for the small intermediate model, whose outputs subsequently serve as the draft inputs for the final target model. This hierarchical framework mainly consists of two levels: the compute-intensive drafting stage and the memory-efficient verification stage. Through the small model as a bridge, it achieves an effective combination of efficient tree-style drafting and sequential draft verification.

Figure 4: Speedup comparison of different EAGLE-2 configurations and vanilla speculative decoding on Llama-3 models. EG-2(6/3, full/half) uses 6 or 3 draft passes with full (60, 48) or half (30, 24) tree sizes; SP(6) denotes vanilla speculative decoding with 6 draft passes.

**Computation-intensive drafting stage.** This stage accelerates the small model drafting using EAGLE-2. In each draft iteration, the lightweight EAGLE-2 draft model generates an initial draft of length $d_1$, and the small model performs multi-token drafting through verification. This process repeats until the draft length of the small model exceeds draft length $d$. The small model undertakes the computation-intensive tree-based verification, converting the tree-based drafts into sequential drafts, thus enabling high-speed drafting.

**Memory-efficient verification stage.** In this verification stage, the target model verifies the sequential draft with length $d$ from the smaller model to generate multiple tokens in one forward pass. Compared to directly applying tree-based draft verification, sequential draft verification enables further memory access optimization while fully retaining the memory advantages of 4-bit weight models, achieving orthogonality between speculative decoding and 4-bit weight quantization.

### 4.2 Experimental Setup

**Dataset.** We use SpecBench (Xia et al., 2024) as the evaluation dataset for our method, which includes six types of text generation tasks: machine translation (MT.), multi-turn conversation (Conv.), retrieval-augmented generation (RAG), arithmetic reasoning (Math), question answering (QA), and document summarization (Summ.).

**Models and Evaluation.** We adopted W4A16 Llama-3-70B as the target model. We evaluate our hierarchical speculative decoding framework (HierSpec) and three baselines: vanilla auto-regressive decoding (Vanilla AR), vanilla speculative decoding (Vanilla SP), and EAGLE-2 method. W4A16 Llama-3-8B serves as the small intermediate model in HierSpec and the draft model in Vanilla SP. Average acceptance length $\tau$ and decoding speed (tokens/s) are reported. Given our hierarchical design, we also report the draft latency (the draft model’s prefilling time), excluded from decoding time. For a systematic comparison, we vary the draft length $d$: $\{6, 7\}$ for Vanilla SP, and $d \in \{3, 4, 5, 6\}$ with corresponding tree sizes $\{24, 32, 40, 48\}$ for EAGLE-2, following Section 3.3. For HierSpec, the first-level draft length $d_1 \in \{3, 4\}$ matches the optimal EAGLE-2 setting for 8B, and the second-level $d \in \{6, 7\}$ follows Vanilla SP. All experiments are conducted on a single NVIDIA 80GB A100 GPU.

Figure 5: Comparison of drafting time (per draft length) and verification time of three speculative decoding methods applied on W4A16 Llama-3-70B on A100.

### 4.3 Main Results

Table 2 compares the average acceptance length $\tau$ and decoding speed (tokens/s) of different methods on W4A16 Llama-3-70B with different draft lengths. Experiment results demonstrate that our proposed HierSpec achieves the highest decoding speed on average and also consistently outperforms baselines across various tasks. Specifically, HierSpec with $d_1 = 3$ and $d = 6$ outperforms the other configurations, achieving an average decoding speed 98.19 tokens/s, which is 1.31× over the best of EAGLE-2 and 1.21× over the best of Vanilla SP. In addition, the average acceptance length of Hierspec shows some increase compared to Vanilla SP, as the tree-level drafting in the first hierarchical level generates additional tokens beyond the draft length $d$. Table 3 reports the draft latency (ms) of different methods. Although our hierarchical framework has a larger prefill overhead, this cost is amortized over decoding steps, making it more suitable for long text generation.

| Method | d | MT. τ | MT. Tok/s | Conv. τ | Conv. Tok/s | RAG τ | RAG Tok/s | Math τ | Math Tok/s | QA τ | QA Tok/s | Summ. τ | Summ. Tok/s | Avg. τ | Avg. Tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla AR | - | 1.00 | 35.86 | 1.00 | 35.08 | 1.00 | 35.02 | 1.00 | 35.49 | 1.00 | 35.66 | 1.00 | 34.59 | 1.00 | 35.28 (1.0×) |
| Vanilla SP | 6 | 4.45 | 78.54 | 4.71 | 79.77 | 4.81 | 86.55 | 5.57 | 92.07 | 4.28 | 73.64 | 4.66 | 75.40 | 4.72 | 81.33 (2.31×) |
| | 7 | 4.74 | 77.75 | 5.10 | 80.24 | 5.19 | 87.36 | 6.12 | 95.57 | 4.55 | 73.06 | 5.00 | 74.77 | 5.09 | 81.46 (2.31×) |
| EAGLE-2 | 3 | 3.18 | 74.14 | 3.28 | 74.48 | 3.40 | 76.98 | 3.49 | 79.54 | 2.99 | 68.88 | 3.16 | 70.34 | 3.25 | 74.06 (2.10×) |
| | 4 | 3.44 | 74.27 | 3.63 | 76.51 | 3.77 | 79.03 | 3.92 | 82.41 | 3.19 | 67.61 | 3.42 | 69.78 | 3.57 | 74.93 (2.12×) |
| | 5 | 3.60 | 64.61 | 3.82 | 67.46 | 4.00 | 70.58 | 4.14 | 72.18 | 3.28 | 57.78 | 3.56 | 60.65 | 3.73 | 65.54 (1.86×) |
| | 6 | 3.65 | 62.41 | 3.93 | 66.22 | 4.09 | 68.06 | 4.23 | 70.21 | 3.31 | 55.45 | 3.59 | 58.29 | 3.81 | 63.44 (1.80×) |
| HierSpec | 6(3) | 4.84 | **92.12** | 5.30 | **98.23** | 5.35 | 105.65 | 6.58 | 120.29 | 4.62 | **83.61** | 5.16 | **89.21** | 5.28 | **98.19 (2.78×)** |
| | 6(4) | 4.82 | 86.02 | 5.17 | 90.45 | 5.28 | 98.76 | 6.36 | 112.12 | 4.61 | 77.13 | 5.14 | 82.34 | 5.19 | 91.14 (2.58×) |
| | 7(3) | 4.99 | 91.06 | 5.47 | 97.79 | 5.56 | **106.09** | 6.82 | **120.89** | 4.80 | 83.39 | 5.37 | 88.76 | 5.46 | 98.00 (2.78×) |
| | 7(4) | 5.12 | 86.29 | 5.64 | 93.27 | 5.75 | 102.75 | 7.18 | 116.70 | 4.89 | 76.94 | 5.48 | 82.45 | 5.62 | 93.06 (2.64×) |

Table 2: Average accepted length $\tau$ and decoding speed **Tok/s** of different methods on W4A16 Llama-3-70B with different draft lengths $d$. The numbers in draft length parentheses (e.g., 3 in 6(3)) denote the draft length $d_1$ of EAGLE-2 for the small model in the first hierarchy. And the numbers in decoding speed parentheses (2.78×) represent the speedup compared to the W4A16 vanilla auto-regressive approach.

| Method | MT. | Conv. | RAG | Math | QA | Summ. | Avg. |
|---|---|---|---|---|---|---|---|
| Vanilla SP | 60.9 | 71.6 | 91.8 | 63.3 | 57.3 | 95.3 | 73.4 |
| EAGLE-2 | 3.8 | 6.4 | 9.4 | 4.8 | 3.7 | 10.3 | 6.4 |
| HierSpec | 63.7 | 75.1 | 94.1 | 65.3 | 59.9 | 100.2 | 76.4 |

Table 3: Draft latency (ms) of different methods on W4A16 Llama-3-70B on A100.

Figure 5 compares the drafting time per draft length and verification time per iteration across speculative decoding methods at $d = 6$. Vanilla SP exhibits a drafting bottleneck with 1.93× longer drafting time than EAGLE-2, while EAGLE-2 faces a verification bottleneck with 1.53× longer verification time than Vanilla SP. Our HierSpec approaches EAGLE-2 in drafting time and matches Vanilla SP in verification time. It combines efficient drafting with memory-efficient verification, leading to further speedup in the integration of speculative decoding with 4-bit weight quantization.

### 4.4 Integration with EAGLE-3

We further assess HierSpec by integrating with the EAGLE-3 (Li et al., 2025) method. Given that the training details of EAGLE-3 remain unpublished, we can only experiment with the publicly available checkpoints. For the 70B model size, only Llama-3.3-70B has an available EAGLE-3 checkpoint, which we adopt as our baseline. For our HierSpec method, due to the absence of an 8B model in the Llama-3.3 series, we can only adopt an 8B model from the Llama-3.1 series as the intermediate model. Even under this unfair configuration, HierSpec still achieves a further speedup over EAGLE-3, as shown in Appendix A.

## 5 Related Work

This section introduces the related work on accelerating LLM inference using quantization and speculative decoding.

### 5.1 Quantization of LLMs

Quantization reduces LLM memory footprint and accelerates inference. *Weight-only quantization* only quantizes the model weights and is highly effective for memory-bound LLM inference. GPTQ (Frantar et al., 2022) uses second-order information to minimize rounding errors, while AWQ (Lin et al., 2024a) and SqueezeLLM (Kim et al., 2024) prioritize important weights. QuIP# (Tseng et al., 2024) applies pre-quantization transformations. *Weight-activation quantization* further reduces computation by quantizing both weights and activations. To alleviate the impact of activation outliers, LLM.int8() (Dettmers et al., 2022) performs mixed-precision decomposition, SmoothQuant (Xiao et al., 2023) and OmniQuant (Shao et al., 2024) adopt per-channel scaling transformation. Further, QuaRot (Ashkboos et al., 2024) and FlatQuant (Sun et al., 2024b) apply Hadamard transformation and Affine Transformation, respectively. *KV cache quantization* (Liu et al., 2024; Hooper et al., 2024) quantizes key and value caches to mitigate the KV bottleneck in the long-context inference. However, long-context inference is not included in our work.

### 5.2 Speculative Decoding

Speculative decoding (Leviathan et al., 2023; Chen et al., 2023) accelerates LLM inference by drafting multiple tokens and verifying them in parallel. One line of work uses external and lightweight components for draft generation to enable low-cost drafting. Medusa (Cai et al., 2024) and EAGLE series works (Li et al., 2024b,a, 2025) employ an LM head and a single Transformer layer as draft models with tree-style drafting, respectively. EAGLE-3 (Li et al., 2025) further achieves state-of-the-art performance via Training-Time Test.

Another line of work, self-speculative decoding, shares the model architecture between draft and target models for better alignment. Triforce (Sun et al., 2024a) and MagicDec (Sadhukhan et al., 2025) draft with sparse KV-cache to mitigate KV bottleneck. Recently, several studies also integrated quantization into self-speculative frameworks. QSpec (Zhao et al., 2024) accelerates batch inference for 4-bit weight-only models using shared weights and 4-bit activations, but fails in single-batch settings. QuantSpec (Tiwari et al., 2025) improves long-context efficiency using 4-bit weights and KV caches, though limited gains on short contexts. ML-SpecQD (Georganas et al., 2025) adopts the 4-bit target model as the draft model and further introduces a tiny 4-bit model for multi-level speculative decoding, but the FP16 target model limits deployment.

However, our work focuses on integrating speculative decoding with a lightweight draft model into quantized target models for further acceleration.

## 6 Conclusion

In this work, we systematically study the compatibility of speculative decoding and quantization when applied jointly to LLMs under various precisions and speculative decoding configurations. Our study reveals that the substantial computation overhead from the tree-style verification of speculative decoding undermines the memory bandwidth benefits of 4-bit weight quantization. Motivated by this finding, we propose a hierarchical speculative decoding framework for W4A16 models, leveraging a small model as a bridge to enable both efficient drafting and memory-efficient verification. Experimental results show that our method achieves a 2.78× speedup over auto-regressive decoding and a 1.31× speedup over the EAGLE-2 approach, enhancing the compatibility of these two techniques.

## Limitations

Our current research focuses primarily on weight-only quantization and weight-activation quantization across several common tasks, while lacking assessments under some conditions, such as long-context tasks with KV cache quantization. Nevertheless, our study remains systematic and comprehensive, providing a more effective speculative decoding framework based on our findings. In the future, we will explore the integration of these two techniques in more challenging tasks.

## References

- Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman. 2024. Quarot: Outlier-free 4-bit inference in rotated llms. In *Proceedings of NeurIPS*, pages 100213–100240.
- Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, and 1 others. 2020. Language models are few-shot learners. In *Proceedings of NeurIPS*, pages 1877–1901.
- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In *Proceedings of ICML*, pages 5209–5235.
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*.
- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, and 1 others. 2021. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*.
- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, and 1 others. 2021. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*.
- Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. 2022. Gpt3. int8 (): 8-bit matrix multiplication for transformers at scale. In *Proceedings of NeurIPS*, pages 30318–30332.
- Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. 2022. Gptq: Accurate post-training quantization for generative pre-trained transformers. *arXiv preprint arXiv:2210.17323*.
- Elias Frantar, Roberto L Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. 2025. Marlin: Mixed-precision auto-regressive parallel inference on large language models. In *Proceedings of PPoPP*, pages 239–251.
- Leo Gao, Stella Biderman, Sid Black, Laurence Golding, Travis Hoppe, Charles Foster, Jason Phang, Horace He, Anish Thite, Noa Nabeshima, and 1 others. 2020. The pile: An 800gb dataset of diverse text for language modeling. *arXiv preprint arXiv:2101.00027*.
- Evangelos Georganas, Dhiraj Kalamkar, Alexander Kozlov, and Alexander Heinecke. 2025. Ml-specqd: Multi-level speculative decoding with quantized drafts. *arXiv preprint arXiv:2503.13565*.
- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, and 1 others. 2024. The llama 3 herd of models. *arXiv preprint arXiv:2407.21783*.
- Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, and 1 others. 2025. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. *arXiv preprint arXiv:2501.12948*.
- Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W Mahoney, Sophia Shao, Kurt Keutzer, and Amir Gholami. 2024. Kvquant: Towards 10 million context length llm inference with kv cache quantization. In *Proceedings of NeurIPS*, pages 1270–1303.
- Sehoon Kim, Coleman Richard Charles Hooper, Amir Gholami, Zhen Dong, Xiuyu Li, Sheng Shen, Michael W Mahoney, and Kurt Keutzer. 2024. Squeezellm: Dense-and-sparse quantization. In *Proceedings of ICML*, pages 23901–23923.
- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. In *Proceedings of SOSP*, pages 611–626.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In *Proceedings of ICML*, pages 19274–19286.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024a. Eagle-2: Faster inference of language models with dynamic draft trees. In *Proceedings of EMNLP*, pages 7421–7432.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024b. Eagle: Speculative sampling requires rethinking feature uncertainty. In *Proceedings of ICML*, pages 28935–28948.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. Eagle-3: Scaling up inference acceleration of large language models via training-time test. *arXiv preprint arXiv:2503.01840*.
- Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. 2024a. Awq: Activation-aware weight quantization for on-device llm compression and acceleration. In *Proceedings of MLSys*, pages 87–100.
- Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, and Song Han. 2024b. Qserve: W4a8kv4 quantization and system co-design for efficient llm serving. *arXiv preprint arXiv:2405.04532*.
- Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. 2024. Kivi: A tuning-free asymmetric 2bit quantization for kv cache. In *Proceedings of ICML*, pages 32332–32344.
- Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. 2016. Pointer sentinel mixture models. In *Proceedings of ICLR*.
- David A Patterson. 2004. Latency lags bandwith. *Communications of the ACM*, 47(10):71–75.
- Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen, Vashisth Tiwari, Ruihang Lai, Jinyuan Shi, Ian En-Hsu Yen, Avner May, Tianqi Chen, and Beidi Chen. 2025. Magicdec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. In *Proceedings of ICLR*.
- Wenqi Shao, Mengzhao Chen, Zhaoyang Zhang, Peng Xu, Lirui Zhao, Zhiqian Li, Kaipeng Zhang, Peng Gao, Yu Qiao, and Ping Luo. 2024. Omniquant: Omnidirectionally calibrated quantization for large language models. In *Proceedings of ICLR*.
- Noam Shazeer. 2019. Fast transformer decoding: One write-head is all you need. *arXiv preprint arXiv:1911.02150*.
- Hanshi Sun, Zhuoming Chen, Xinyu Yang, Yuandong Tian, and Beidi Chen. 2024a. Triforce: Lossless acceleration of long sequence generation with hierarchical speculative decoding. In *Proceedings of COLM*.
- Yuxuan Sun, Ruikang Liu, Haoli Bai, Han Bao, Kang Zhao, Yuening Li, Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, and 1 others. 2024b. Flatquant: Flatness matters for llm quantization. *arXiv preprint arXiv:2410.09426*.
- Rishabh Tiwari, Haocheng Xi, Aditya Tomar, Coleman Hooper, Sehoon Kim, Maxwell Horton, Mahyar Najibi, Michael W Mahoney, Kurt Keutzer, and Amir Gholami. 2025. Quantspec: Self-speculative decoding with hierarchical quantized kv cache. *arXiv preprint arXiv:2502.10424*.
- Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, and Christopher De Sa. 2024. Quip #: Even better llm quantization with hadamard incoherence and lattice codebooks. In *Proceedings of ICML*, pages 48630–48656.
- Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. 2024. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In *Findings of the ACL*, pages 7655–7671.
- Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. 2023. Smoothquant: Accurate and efficient post-training quantization for large language models. In *Proceedings of ICML*, pages 38087–38099.
- Ying Zhang, Peng Zhang, Mincong Huang, Jingyang Xiang, Yujie Wang, Chao Wang, Yineng Zhang, Lei Yu, Chuan Liu, and Wei Lin. 2024. Qqq: Quality quattuor-bit quantization for large language models. *arXiv preprint arXiv:2406.09904*.
- Juntao Zhao, Wenhao Lu, Sheng Wang, Lingpeng Kong, and Chuan Wu. 2024. Qspec: Speculative decoding with complementary quantization schemes. *arXiv preprint arXiv:2410.11305*.
- Weilin Zhao, Tengyu Pan, Xu Han, Yudi Zhang, Ao Sun, Yuxiang Huang, Kaihuo Zhang, Weilun Zhao, Yuxuan Li, Jianyong Wang, and 1 others. 2025. Frspec: Accelerating large-vocabulary language models via frequency-ranked speculative sampling. *arXiv preprint arXiv:2502.14856*.
- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, and 1 others. 2023. Judging llm-as-a-judge with mt-bench and chatbot arena. In *Proceedings of NeurIPS*, pages 46595–46623.

## Appendix A EAGLE-3 Performance

Although the lack of public training details hinders the integration of EAGLE-3 into our hierarchical framework, we assess HierSpec with publicly available EAGLE-3 checkpoints. For EAGLE-3, we adopt Llama-3.3-70B-Instruct as the target model, which is the only 70B size model with an available EAGLE-3 checkpoint. For HierSpec, due to the absence of the 8B size model in Llama-3.3 series, we select W4A16 Llama-3.1-8B-Instruct as the small intermediate model. Even under such an unfair configuration, HierSpec achieves a further speedup over our highly optimized EAGLE-3 implementation as presented in Table 4. Under the same draft length $d = 6$, the average accepted length of Vanilla SP is smaller than EAGLE-3. And the average accepted length of HierSpec shows an obvious degradation on some tasks compared to the HierSpec for W4A16 Llama-3-70B-Instruct. This suggests that the inferior alignment between the intermediate small model Llama-3.1-8B-Instruct and the target model Llama-3.3-70B-Instruct limits the potential of our HierSpec framework.

| Method | d | MT. τ | MT. Tok/s | Conv. τ | Conv. Tok/s | RAG τ | RAG Tok/s | Math τ | Math Tok/s | QA τ | QA Tok/s | Summ. τ | Summ. Tok/s | Avg. τ | Avg. Tok/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Vanilla AR | - | 1.00 | 36.11 | 1.00 | 34.90 | 1.00 | 34.82 | 1.00 | 35.41 | 1.00 | 35.57 | 1.00 | 34.41 | 1.00 | 35.20 (1.0×) |
| Vanilla SP | 6 | 4.23 | 77.31 | 4.60 | 76.40 | 4.44 | 77.05 | 5.39 | 91.87 | 4.23 | 72.84 | 4.26 | 68.30 | 4.54 | 77.30 (2.20×) |
| | 7 | 4.48 | 75.11 | 4.95 | 75.82 | 4.72 | 75.98 | 5.90 | 92.76 | 4.49 | 71.54 | 4.55 | 67.14 | 4.87 | 76.39 (2.17×) |
| EAGLE-3 | 3 | 3.30 | 87.63 | 3.54 | 88.72 | 3.47 | 87.42 | 3.69 | 94.98 | 3.31 | 86.00 | 3.35 | 83.75 | 3.48 | 88.08 (2.50×) |
| | 4 | 3.74 | 95.90 | 4.12 | 98.86 | 4.04 | 98.55 | 4.31 | 108.02 | 3.75 | 93.55 | 3.83 | 91.05 | 4.02 | 97.65 (2.77×) |
| | 5 | 4.05 | 85.30 | 4.60 | 90.78 | 4.48 | 90.73 | 4.95 | 101.47 | 4.13 | 84.96 | 4.17 | 82.47 | 4.47 | 89.28 (2.54×) |
| | 6 | 4.20 | 85.60 | 4.95 | 95.49 | 4.81 | 95.09 | 5.39 | 107.50 | 4.39 | 87.41 | 4.44 | 85.09 | 4.79 | 92.70 (2.63×) |
| HierSpec | 6(3) | 4.60 | 94.16 | 5.23 | 101.86 | 4.92 | 99.65 | 6.41 | 126.64 | 4.65 | 91.29 | 4.71 | 87.12 | 5.11 | **100.12 (2.84×)** |
| | 6(4) | 4.59 | 90.22 | 5.03 | 94.91 | 4.83 | 94.30 | 6.01 | 118.47 | 4.61 | 86.21 | 4.68 | 82.45 | 4.97 | 94.43 (2.68×) |
| | 7(3) | 4.66 | 92.08 | 5.30 | 100.92 | 5.04 | 99.60 | 6.55 | 127.05 | 4.76 | 90.43 | 4.83 | 85.97 | 5.21 | 99.34 (2.82×) |
| | 7(4) | 4.81 | 88.50 | 5.59 | 100.28 | 5.25 | 100.49 | 7.00 | 127.76 | 4.90 | 86.57 | 4.98 | 82.58 | 5.45 | 97.69 (2.78×) |

Table 4: Average accepted length $\tau$ and decoding speed **Tok/s** of different methods on W4A16 Llama-3.3-70B with different draft lengths $d$. The numbers in draft length parentheses (e.g., 3 in 6(3)) denote the draft length of EAGLE-3 for the small model W4A16 Llama-3.1-8B in the first hierarchy. And the numbers in decoding speed parentheses (2.84×) represent the speedup compared to the W4A16 vanilla auto-regressive approach.
