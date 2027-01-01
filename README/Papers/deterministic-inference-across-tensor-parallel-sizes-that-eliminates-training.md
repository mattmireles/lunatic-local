# Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch

> **Paper metadata**
>
> - **Authors:** Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, Zirui Liu
> - **Venue/status:** ICML 2026, PMLR 306
> - **Published:** arXiv 2025-11-21; revision 2026-05-29
> - **Identifier:** arXiv:2511.17826v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2511.17826v2)
> - **Ingest source:** `README/Papers/pdfs/deterministic-inference-across-tensor-parallel-sizes-that-eliminates-training-inference-mismatch.pdf` ([PDF](https://arxiv.org/pdf/2511.17826))
> - **Source SHA-256:** `7e9e221d9ee23447f24a562254d3c881cc828f97362ebe71905066733e154bcd`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2511.17826v2) — panel captions for Figure 4; HTML SHA-256 `b59b6cadcc62712432c549a42defdc9f5a4f3ea68f23bed8d50488cf6a8f500f`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — Identify reductions that change when a batch or parallel layout changes.
- [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](./padding-aware-adaptive-speculative-decoding-for-efficient-deterministic-llm-serving.md) — Identify reductions that change when a batch or parallel layout changes.
- **Papers:** [FoldAttention: Declared-Reference Softmax for Fast Decode and Deterministic Backward](./2026-achanta-foldattention-declared-reference-softmax-fast-decode.md) — cites this paper (arXiv:2511.17826)
- **Papers:** [Deterministic LLM Inference Across GPU Kernels: Power-of-Two INT8 Quantization Scales and the Limits of Tolerance-Based Conformance](./2026-chen-deterministic-llm-inference-across-gpu-kernels.md) — cites this paper (arXiv:2511.17826)
- **Papers:** [The Integer Alibi: Localizing Cross-Kernel Divergence in INT8-Quantized LLM Inference](./2026-chen-integer-alibi-localizing-cross-kernel-divergence.md) — cites this paper (arXiv:2511.17826)
- **Papers:** [MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference](./2026-chu-margingate-sparse-margin-triggered-verification-batch.md) — cites this paper (arXiv:2511.17826)
- **Papers:** [AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking](./2026-pan-agentreplay-token-wise-trace-replay-is.md) — cites this paper (arXiv:2511.17826)
- **Papers:** [Making every stage of medical device document assessment with large language models deterministic](./2026-suzuki-making-every-stage-medical-device-document.md) — cites this paper (arXiv:2511.17826)
- **Papers:** [MoE Pretraining:Parallelism Layout Changes the Model, Not Quality](./2026-xin-moe-pretraining-parallelism-layout-changes-model.md) — cites this paper (arXiv:2511.17826)
- **Papers:** [The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in Weight-Only LLM Quantization](./2026-zhao-calibration-forward-is-part-artifact-build.md) — cites this paper (arXiv:2511.17826)

---

# Deterministic Inference across Tensor Parallel Sizes That Eliminates Training–Inference Mismatch

**Ziyang Zhang**<sup>* 1</sup> **Xinheng Ding**<sup>* 2</sup> **Jiayi Yuan**<sup>3</sup> **Rixin Liu**<sup>3</sup> **Huizi Mao**<sup>4</sup> **Jiarong Xing**<sup>3</sup> **Zirui Liu**<sup>2</sup>

> *Equal contribution 1Independent Researcher 2University of Minnesota, Minneapolis, Minnesota, USA<sup>3</sup> Rice University, Houston, Texas, USA<sup>4</sup> NVIDIA Corp., Santa Clara, California, USA. Correspondence to: Zirui Liu <zrliu@umn.edu>.

## Abstract

Deterministic inference is increasingly critical for Large language model (LLM) applications such as LLM-as-a-judge evaluation, multi-agent systems, and reinforcement learning (RL). However, existing LLM serving frameworks can produce different outputs for identical inputs when tensor parallel (TP) size or batch size changes, even under greedy decoding. This arises from the nonassociativity of floating-point arithmetic and inconsistent reduction orders across GPUs. While prior work has addressed batch-size–related nondeterminism through batch-invariant kernels, determinism across different TP sizes remains an open problem, particularly in RL settings, where the training engine typically uses Fully Sharded Data Parallel (FSDP) (i.e., TP = 1) while the rollout engine relies on multi-GPU TP to maximize the inference throughput, creating a probability mismatch that can degrade or even collapse training. We identify and analyze the root causes of TP-induced inconsistency and propose **Tree-Based Invariant Kernels (TBIK)**, a set of custom matrix multiplication and reduction kernels that guarantee bit-wise identical results across TP sizes. Our key insight is to enforce a consistent reduction order across and within GPUs. We implement TBIK in Triton and integrate it into vLLM and FSDP, achieving **bit-wise deterministic inference** across different TP sizes and **zero probability divergence** between rollout and training engines in RL pipelines. By eliminating mismatches caused by different parallelization strategies, TBIK enables **true on-policy RL at scale for the first time**, leading to improved model performance and faster convergence.

## 1. Introduction

Large language models (LLMs) are increasingly powering various real-world applications (Chang et al., 2024; Yuan et al., 2025b; Yan et al., 2025). In many of these scenarios, reproducibility is essential, meaning the generation process must be deterministic: given a fixed random seed and identical inputs, the model should produce the same outputs across different system configurations and different runs.

We emphasize that determinism is particularly crucial in three contexts. _(1) Evaluation with LLM-as-a-judge_ (Zheng et al., 2023; Li et al., 2024; Thakur et al., 2025; Zhou et al., 2025; Zhang & Jing, 2026), where LLMs are used as evaluators to assess the quality of other models. If the judge model produces inconsistent evaluation for same inputs, the comparison becomes unreliable. _(2) Multi-agent systems_, where multiple LLMs collaboratively complete one task (Guo et al., 2024; Tian et al., 2025). The nondeterminism of one model can cascade across the entire system, producing divergent trajectories and making debugging challenging (Huang et al., 2025). _(3) Reinforcement Learning (RL) with LLMs_ (Shao et al., 2024; Sheng et al., 2025; DeepSeek-AI, 2025), where training and rollout usually use different frameworks (e.g., Fully Sharded Data Parallel (FSDP) (Zhao et al., 2023) vs. vLLM (Kwon et al., 2023)) and configurations (e.g., different tensor-parallel (TP) sizes). As shown in Figure 1, the probabilities computed by the training and rollout engines exhibit a large gap, which can significantly affect the learning process and make an on-policy RL process behave more like off-policy (Yao et al., 2025b).

Unfortunately, prior studies have shown that determinism is a _missing_ property in today’s LLM systems. Even under greedy decoding, changing system configurations such as batch size and TP size (Yuan et al., 2025a; He & Lab, 2025) can cause the same input to produce different outputs, leading to up to 9% variation in accuracy on the AIME dataset (Yuan et al., 2025a).

The fundamental reason is that floating-point (FP) arithmetic is non-associative, so different computation orders may lead to different results due to rounding errors. In LLM serving systems, such variations arise from multiple sources, including continuous batching (Yu et al., 2022), parallel strategies such as tensor parallelism, and different kernel implementations, etc.

To address this issue, (He & Lab, 2025) introduced _batch-invariant operations_, including batch-invariant FlexAttention (Dong et al., 2024), RMSNorm, and matrix multiplication (MatMul) kernels, which guarantees that inference results remain the same regardless of batch sizes. However, as its name indicated, this technique is currently limited to eliminating variances from batch sizes. Yet, as discussed above, many other factors, often even harder to control, can also contribute to nondeterminism.

In this work, we aim to achieve _fully_ deterministic LLM inference and ensure bit-wise alignment between rollout and training in RL pipelines. We found that tensor parallelism is one of the most critical and practically unresolved sources of nondeterminism, representing the last missing piece toward fully deterministic inference.

To address this challenge, our key idea is to align the accumulation order across GPUs, ensuring that matrix multiplications and inter-GPU reductions follow a consistent arithmetic sequence regardless of TP size. Based on this idea, we propose **Tree-Based Invariant Kernels (TBIK)**, which achieve fully deterministic inference and bit-wise alignment between vLLM and FSDP in RL pipelines.

In summary, our contributions are threefold.:

- Identify tensor-parallelism-induced nondeterminism under varying TP sizes and analyze its impact on benchmark evaluation and RL training.

- Propose Tree-Based Invariant Kernels, which enforce a fixed and consistent computation order for both intra-GPU matrix multiplications and inter-GPU All-Reduce operations, thereby eliminating TP-induced nondeterminism.

- Enable fully deterministic inference and address probability discrepancies in RL pipelines by integrating TBIK into vLLM and FSDP, resulting in truly on-policy RL training.

_Figure 1._ Illustration of probability discrepancies in RL training. Different frameworks and TP sizes produce noticeably probability gap for the same response, hindering stable and truly on-policy RL.

## 2. Background

### 2.1. IEEE 754 FP Operations are Non-Associative

A widely known issue associated with IEEE 754 floating point operations is that they are _non-associative_, namely, $(a + b) + c \neq a + (b + c)$ (Yuan et al., 2025a). This means that the order in which numbers are added can affect the final result due to accumulated rounding errors.

Many algorithm and system-level efforts are employed to mitigate this issue. Fused Multiply-Add (FMA) (NVIDIA Corporation, 2025) is used to compute $x * y + z$ with an exact double-length product, followed by an addition with a single rounding. In MatMul and Flash-Attention (Dao et al., 2022) kernels, a common practice is to use FP32 accumulator for reducing intermediate results. Other commonly used operations like Softmax, RMSNorm, and RoPE, are all set to FP32 by default.

### 2.2. Sources of Nondeterminism

In modern serving systems, there are several factors that can change the order of FP operations, thus affecting final results. _(1) Continuous batching_ (Yu et al., 2022), which dynamically changes the set of requests in a batch and the batch size. _(2) Different implementations of operations_, such as the use of Split-K versus Non-Split-K MatMul (NVIDIA Corporation), yield nondeterministic results because Split-K requires accumulating partial sums whose combination order varies based on thread scheduling. _(3) Hyperparameters of operations_, like the block size for MatMul and Flashattention, also change the specific sequence of accumulation steps within a kernel. _(4) Collective operations in parallel systems_, like All-Reduce, are often nondeterministic, causing the final aggregated value to differ. _(5) Parallel strategies_ like TP, which shard workloads across GPUs. _(6) Different GPU architectures_, which may rely on different low-level instruction sets for MatMul, such as wgmma on Hopper.

Due to these factors, prior work (Yuan et al., 2025a) shows that even under greedy decoding, inference outputs can diverge significantly across different batch sizes, GPU architectures, and TP configurations.

_Figure 2._ Accuracy standard deviation of Qwen3-8B on AIME24 dataset under different TP sizes (TP = 1/2/4/8).

## 3. Motivation and Challenges

### 3.1. Motivation: Nondeterministism Impact to RL

Nondeterminism can impact many scenarios as mentioned in Section 1. Here, we use the most popular area, LLM-based Reinforcement Learning (RL) as an example to showcase its impact. For the ease of illustration, following (Yao et al., 2025a), we use the REINFORCE algorithm as an example which updates the policy $\pi_\theta$ via

$$
\theta \leftarrow \theta + \mu \cdot \underbrace{\mathbb{E}_{a \sim \pi(\theta)}}_{\text{rollout}} \left[ \underbrace{R(a) \cdot \nabla_\theta \log \pi(a, \theta)}_{\text{training}} \right],
$$

where $a$ is the token generated by the policy network $\pi_\theta$ and $R(a)$ is the reward. In practice, rollout generation is executed by inference engines such as vLLM and SGLang (Zheng et al., 2024), while model training uses a separate backend (e.g., FSDP). Such a hybrid design update the parameters as follows:

$$
\theta \leftarrow \theta + \mu \cdot \mathbb{E}_{a \sim \pi_{\text{rollout}}(\theta)} \left[ R(a) \cdot \nabla_\theta \log \pi_{\text{learner}}(a, \theta) \right].
$$

Even if $\pi_{\text{sampler}}$ and $\pi_{\text{learner}}$ share an identical parameters $\theta$, differences in kernel implementations and framework settings (e.g., TP size) can result in large discrepancies in probability calculations as shown in Figure 1, which implicitly converts an on-policy update into an off-policy one (Yao et al., 2025a; Li et al., 2025). This mismatch can destabilize training and negatively affect convergence and policy performance. Note that this problem is much more severe in Mixture-of-Experts (MoE) models (Fedus et al., 2022; Yang et al., 2025) compared to dense models, as a small perturbation in probability may cause the router to select entirely different experts. An extended discussion of related work on RL mismatch is provided in Appendix A.

### 3.2. Batch-Invariant Operations and System Parallelism

To address this problem, (He & Lab, 2025) introduced _batch-invariant operations_ (BIO), including batch-invariant FlexAttention, RMSNorm, and MatMul kernels, which guarantees that inference results remain deterministic regardless of batch sizes. Specifically, it achieves this by parallelizing the computation along the batch dimension and making each batch element compute independently, which guarantees a fixed reduction order regardless of the batch size. For example, in RMSNorm, each batch element is processed on a single compute core, eliminating inter-core communication for feature-dimension reductions. In MatMul, each core computes the dot products for a 2D tile and performs the full reduction locally, following a non-Split-K strategy. See Appendix B for a schematic illustration.

However, “batch-invariant” is only the first step towards achieving fully deterministic inference. As we explained in Section 2.2, there are many other factors contributing to nondeterminism. The most important ones are those related to parallelisms. To understand the problem, here, we first provide a brief overview of the three most commonly used parallel strategies in serving systems and discuss how BIO behave under each of them.

**Data Parallelism (DP)**. Each GPU holds a complete copy of the model but processes a different subset of batch samples, which effectively shards the workload along the batch-size dimension. Changing the degree of DP parallelism is therefore equivalent to changing the batch size, and BIO ensure results to remain consistent.

**Pipeline Parallelism (PP)**. Different layers of the model are distributed across multiple GPUs or nodes, **which is the default inter-node parallelization strategy**. The intermediate activations are sequentially passed to the next stage to complete the forward computation. So, changing the PP degree does not affect determinism.

**Tensor Parallelism (TP)**. The weight matrix of each layer is sharded across multiple GPUs, and the complete output of the layer is obtained by aggregating the partial results computed on different GPUs. **TP is the default intra-node parallelization strategy**. As we analyze later in Section 3.3, changing the TP configuration can alter the model’s outputs, and batch-invariant kernels are not effective in handling such variations. We evaluate the same prompts from the AIME24 dataset under four TP settings (1/2/4/8) and find that the outputs are all different across these configurations. Moreover, solely changing the TP size leads to over 4% accuracy variation on the AIME24 dataset for Qwen3-8B, as shown in Figure 2.

It is worth noting that TP is widely used in LLM serving systems, and its size is routinely tuned for performance based on different environments. TP size mismatches are particularly unavoidable in RL pipelines, where rollout engines typically use large TP sizes to maximize inference throughput, while training engines often adopt different strategies, such as FSDP with TP=1, to improve memory efficiency.

_Figure 3._ Illustration of tensor-parallel weight partitioning in the Transformer model architecture (e.g., Qwen3 Dense) in vLLM. In this configuration, the _QKV proj_, _gate proj_, _up proj_, and _lm head_ layers are _column-parallel_, while the _o proj_ and _down proj_ layers are _row-parallel_. For non-MatMul operations such as RMSNorm and RoPE, parameters and computations are not split across GPUs, and these layers are omitted from the figure for clarity.

### 3.3. Why BIO Fail Under Different TP Sizes?

In this section, we first explain the weight-sharding strategy employed in tensor parallelism and then identify the underlying reasons why batch-invariant operations fail to ensure TP invariance.

Figure 3 illustrates how the weights of transformer models are split under tensor parallel in vLLM. In general, TP distributes workloads in two complementary ways: **Column Parallel** and **Row Parallel**. Specifically, the _QKV proj_ in self-attention and the _up proj_ and _gate proj_ in the feed-forward network (FFN) are implemented as **column-parallel** operations. In column-parallel mode (Figure 4a), the weight matrix $W \in \mathbb{R}^{K \times N}$ is split along its output dimension into $C$ blocks, where $C$ is the number of GPUs:

$$
W_i \in \mathbb{R}^{K \times \frac{N}{C}}, \quad i = 1, \ldots, C,
$$

Each GPU computes a partial result

$$
O_i = X W_i, \quad O_i \in \mathbb{R}^{M \times \frac{N}{C}},
$$

and the output is obtained by stacking all partial results:

$$
O = XW = \begin{bmatrix} XW_1 & XW_2 & \cdots & XW_C \end{bmatrix}.
$$

_Figure 4._ Illustrations of column-parallel and row-parallel MatMul.

(a) Column-parallel matrix multiplication.

(b) Row-parallel matrix multiplication.

In contrast, the _o proj_ in attention and the _down proj_ in the FFN are **row-parallel**. In row-parallel mode (Figure 4b), the input matrix $X$ is split along its columns while the weight matrix $W$ is split along its rows, so that each GPU holds a slice

$$
X_i \in \mathbb{R}^{M \times \frac{K}{C}}, \quad W_i \in \mathbb{R}^{\frac{K}{C} \times N}, \quad i = 1, \ldots, C,
$$

Each GPU computes the partial product $X_i W_i$, and the final output matrix is obtained by summing all partial results across GPUs:

$$
XW = \sum_{i=1}^{C} X_i W_i.
$$

This design requires a collective all-reduce operation to merge the partial results, making the output sensitive to the order of summation.

The rationale behind this design is rooted in how data flows through Transformer layers. The outputs of column-parallel layers (e.g., the _up proj_) serve as inputs to subsequent row-parallel layers (e.g., the _down proj_). Because the column-parallel layers naturally partition their outputs along the feature dimension, these partitions can be directly consumed by the row-parallel layers without additional synchronization. However, the row-parallel linear layer, which serves as the final layer in both the self-attention and FFN modules, must aggregate results from all GPUs through all-reduce operations to obtain the complete output of the current module.

**Changing the TP size alters the computation order of the row-parallel layer**. For the column-parallel layer, changing the TP size does not affect the output, since the outputs from each GPU are mutually independent and no accumulation occurs along the shared dimension. However, in the case of a row-parallel layer, both the input $X$ and the weights $W$ are partitioned across GPUs along the $K$ dimension. Each GPU computes a partial result of size $M \times N$, and the layers aggregate all partial results across GPUs through elementwise reductions. Even if the reduction algorithm itself is deterministic, the number of participating devices can alter the computation order for each element. As illustrated in Figure 5, when using the standard cuBLAS GEMM for matrix multiplication, each GPU first performs a local reduction along the $K$ dimension sequentially, after which the partial results are further reduced across GPUs via NCCL along the same dimension. Thus, different TP sizes change the reduction order, which can lead to divergent outputs. Consequently, BIO alone cannot guarantee reproducibility across different TP configurations.

## 4. Tree-Based Invariant Kernels

In this section, we introduce the design and implementation of **Tree-Based Invariant Kernels (TBIK)**, which achieve bit-wise deterministic inference across varying TP sizes.

### 4.1. Overview and Design Principle

To achieve fully deterministic inference across different TP sizes, intra-GPU MatMul and inter-GPU reduction must be co-designed to ensure that the global accumulation order of floating-point operations is invariant. Based on this insight, we propose **TBIK**, which enforces a fixed hierarchical reduction structure spanning both intra-GPU and inter-GPU computation.

The core principle of TBIK is to make the accumulation order independent of the TP size. Specifically, we impose a fixed full binary-tree reduction topology shared by local MatMul and distributed collective operations. Each partial MatMul result corresponds to a leaf node, while internal nodes perform deterministic pairwise accumulation. Because the reduction tree is fixed and does not depend on the number of GPUs, all TP configurations follow identical accumulation paths, thereby guaranteeing deterministic results. A theoretical proof is provided in Appendix C.

### 4.2. Components of TBIK

The overall workflow of TBIK is illustrated in Figure 5, which comprises two stages: (i) intra-GPU reduction within a Tree-Based MatMul kernel, as shown in Figure 11 and (ii) inter-GPU reduction with a custom Tree-Based All-Reduce kernel that follows the same tree topology.

**Intra-GPU Reduction.** We implement the intra-GPU reduction using Triton (Tillet et al., 2019), where MatMul is computed in tiles. Specifically, the input matrices are partitioned into tiles along the $K$ dimension, and we denote by $T_K$ the total number of such tiles. Under tensor parallelism with $C$ GPUs, each GPU processes $\frac{T_K}{C}$ tiles.

To ensure a deterministic local accumulation order, we organize the intra-GPU reduction as a fixed binary tree rather than a sequential accumulation. Intermediate partial results are stored at different levels of the tree, whose depth is $L = \log_2 \frac{T_K}{C}$. Each partial MatMul result corresponds to a leaf node, and internal nodes perform pairwise accumulation according to the predefined tree topology.

Because the reduction tree is fixed and independent of the TP size, the accumulation order within each GPU remains identical across all TP configurations. The detailed kernel implementation is described in Appendix D.1.

**Inter-GPU Reduction.** After local accumulation, per-GPU partial results are synchronized using a Tree-Based all-reduce operation. Crucially, the inter-GPU reduction follows the same binary-tree topology as the intra-GPU reduction, preserving the global accumulation order. The implementation of tree all-reduce is provided in Appendix D.2.

_Figure 5._ Comparison between the cuBLAS GEMM with NCCL Ring Reduce (left) and our Tree-Based Invariant Kernels (right). In the Ring Reduce, inter-GPU communication follows a ring pattern, while intra-GPU reduction is performed sequentially. In contrast, TBIK adopts a hierarchical tree structure for both intra- and inter-GPU reductions, ensuring a consistent reduction order across different TP sizes.

## 5. Evaluation

We designed our experiments to mainly answer three research questions: **RQ1.** Whether our proposed methods can achieve bit-wise identical results across different TP sizes? **RQ2.** What is the overhead introduced by our methods? **RQ3.** Can our methods fundamentally solve the precision mismatch problem in RL training?

### 5.1. Evaluation Metrics

We evaluate the reproducibility of model outputs using two metrics: **Count of Unique Outputs**, and **Maximum Probability Divergence**.

**Count of Unique Outputs:** We count the number of distinct generated token sequences for the same prompt across $K$ runs:

$$
U = |\text{unique}(\{y_1, y_2, \ldots, y_K\})|.
$$

A value of $U = 1$ indicates outputs are the same across settings.

**Maximum Probability Divergence:** To evaluate bitwise reproducibility, we compute $\Delta_i$, the maximum divergence of the top-5 predictive probabilities at position $i \in \{1, \ldots, L\}$ across $K$ experimental settings, and report the average divergence over all positions. Bit-wise identical outputs yield a value of zero.

### 5.2. Experiment Setup

We conduct experiments on four models from different families: Qwen3-8B, Qwen3-32B (Yang et al., 2025), Mistral-7B-Instruct-v0.3 (Mistral AI, 2024), and Llama-3.1-8B-Instruct (Meta AI, 2024). The Qwen models are evaluated under the thinking mode with a maximum output length of 8192, while the instruct models are evaluated with a maximum output length of 2048. We evaluate our models on two commonly used benchmarks, AIME24 (Jia, 2024) and AMC23 (AI-MO, 2024), which test numerical reasoning and mathematical problem-solving capabilities. We evaluate the reproducibility of LLMs under random sampling with fixed random seeds and decoding parameters, which better reflects real-world usage scenarios.

Our experiments evaluate three methods: (1) vanilla BF16 inference, (2) inference using only **Batch-Invariant Operations (BIO)**, and (3) inference combining our **Tree-Based Invariant Kernels** with **Batch-Invariant Operations (BIO+TBIK)**. For **BIO**, we use the implementation from (He & Lab, 2025). For each model–dataset pair, we evaluate under 12 different runtime configurations, representing all combinations of 4 TP sizes (1/2/4/8), and 3 batch sizes (8/16/32), to simulate diverse deployment environments commonly encountered in real-world inference. For the Qwen3-32B model, due to GPU memory limitations, we adopt 9 runtime configurations with 3 TP settings (2/4/8), and 3 BS settings (8/16/32).

We repeat all the above experiments on two different GPU types, i.e., NVIDIA RTX PRO 6000 and NVIDIA L40S, to verify the consistency of results across heterogeneous hardware environments. Experiments are conducted using vLLM (Kwon et al., 2023) as the inference backend. More details about experiment setup, please refer to Appendix E and F.

### 5.3. Reproducibility Evaluation

As shown in Table 1, under vanilla BF16 inference, the average Count of Unique Outputs is close to the number of different runtime configurations, indicating that changing any single system configuration leads to different outputs. When only BIO are applied, the average Count of Unique Outputs decreases, since consistent outputs are obtained across different batch sizes when TP equals 1 or 2, reflecting the “batch invariance” property<sup>1</sup>. However, this approach fails to maintain consistency when _TP >_ 2 or when different TP sizes are used. In contrast, our BIO+TBIK setting consistently produces identical inference outputs across all system configurations.

> <sup>1</sup>To clarify, BIO ensures consistent results across different batch sizes when running with either TP=1 or TP=2. However, the outputs produced under TP=1 and TP=2 are not identical to each other.

_Table 1._ **Average Count of Unique Outputs on AIME24 and AMC23.** For each prompt, outputs are generated under 12 runtime configurations (BS=8/16/32; TP=1/2/4/8). Qwen3-32B was evaluated under 9 configurations (BS=8/16/32; TP=2/4/8). “1” indicates identical outputs across all configurations.

| **Model** | **Method** | **AIME’24** | **AMC’23** |
|---|---|---|---|
| Qwen3-8B | BF16 | 12.00 | 10.85 |
| | BIO | 7.87 | 7.78 |
| | BIO+TBIK | **1** | **1** |
| Mistral-7B-Instruct | BF16 | 12.00 | 11.08 |
| | BIO | 7.97 | 7.75 |
| | BIO+TBIK | **1** | **1** |
| Llama-3.1-8B-Instruct | BF16 | 9.60 | 9.85 |
| | BIO | 7.20 | 7.13 |
| | BIO+TBIK | **1** | **1** |
| Qwen3-32B | BF16 | 9.00 | 8.00 |
| | BIO | 6.90 | 6.75 |
| | BIO+TBIK | **1** | **1** |

Table 2 reports the average Maximum Probability Divergence on two datasets. Compared with vanilla BF16 inference, BIO slightly reduces probability divergence but still exhibits non-negligible discrepancies. In contrast, BIO+TBIK achieves a strictly zero Maximum Probability Divergence across all experimental settings, demonstrating bit-wise deterministic LLM inference. The above results were obtained on NVIDIA L40s, more experimental results on NVIDIA RTX PRO 6000 can be found in the Appendix G.

_Table 2._ **Average Maximum Probability Divergence on AIME24 and AMC23(**_×_ 10<sup>_−_3</sup>**).** A larger value indicates greater numerical discrepancies, while 0 means bit-wise identical outputs.

| **Model** | **Method** | **AIME’24** | **AMC’23** |
|---|---|---|---|
| Qwen3-8B | BF16 | 10.01 | 6.79 |
| | BIO | 9.10 | 6.90 |
| | BIO+TBIK | **0** | **0** |
| Mistral-7B-Instruct | BF16 | 17.37 | 19.88 |
| | BIO | 14.10 | 15.87 |
| | BIO+TBIK | **0** | **0** |
| Llama-3.1-8B-Instruct | BF16 | 26.48 | 31.09 |
| | BIO | 27.54 | 21.06 |
| | BIO+TBIK | **0** | **0** |
| Qwen3-32B | BF16 | 8.01 | 9.80 |
| | BIO | 7.79 | 8.97 |
| | BIO+TBIK | **0** | **0** |

### 5.4. Performance Evaluation

In this section, we present the performance evaluation of our Tree-Based MatMul Kernel, as well as the end-to-end latency after integrating TBIK into the SGLang (Zheng et al., 2024) backend.

**Kernel-Level Comparison.** For the kernel throughput analysis shown in Figure 6, we observe that our MatMul kernel runs slower than cuBLAS at small $M$ due to the fixed block-size constraint, which introduces noticeable computation overhead. As the batch size increases, our kernel achieves 63% of cuBLAS performance, reaching around 120 TFLOPS in BF16 compared to 190 TFLOPS for cuBLAS. This overhead primarily stems from the additional temporary accumulators required for tree-reduction operations, which increase both I/O and arithmetic operations. Under the FP32 setting, the impact of these overheads is mitigated, and both kernels achieve comparable performance. **We emphasize that our current implementation of Tree-Based MatMul kernels primarily serves to demonstrate that TP-Invariant deterministic inference is achievable.** The performance can be further improved by incorporating advanced optimizations such as block size tuning, and warp specialization, which have been shown to significantly enhance performance (Yu et al., 2025).

_Figure 6._ Throughput comparison between our Tree-Based MatMul kernels and cuBLAS MatMul kernels on BF16 and FP32 as _M_ varies, with _K_ = 6144 and _N_ = 2048.

**End-to-End Latency Comparison.** We measured the end-to-end latency of the Qwen3-8B model using four NVIDIA H20 (TP=4) with NVLink across different input and output lengths, with a batch size of 64. For BIO, we use implementation by SGLang. As shown in Figure 7, fully deterministic inference using BIO+TBIK introduces substantial overhead compared with vanilla BF16 inference. The overhead can be clearly attributed to two components: the BIO module alone contributes about 10 _∼_ 33% overhead relative to BF16, while pure TBIK (the additional cost on top of BIO) contributes another 5 _∼_ 30% relative to BF16. Taken together, these effects result in a total BIO+TBIK overhead ranging from 22% to 63% compared to the vanilla BF16 baseline. For TBIK, the contributors to this cost are the lower throughput of the unoptimized Tree-Based MatMul compared to cuBLAS BF16, and the sub-optimal deterministic Tree-Based All-Reduce operation we employ. A fine-grained decomposition of TBIK’s computational costs can be found in Appendix H. It reveals that the MatMul kernel accounts for 2 _∼_ 25% of the overhead and the All-Reduce operation incurs a maximum of 10% overhead.

_Figure 7._ End-to-end latency of the Qwen3-8B model on four NVIDIA H20 GPUs with NVLink, evaluated under varying input and output lengths with a batch size of 64.

In summary, we show that the performance of deterministic inference is acceptable. Despite the substantial overhead introduced by deterministic inference compared with normal-mode execution, this trade-off is indispensable for scenarios that demand reliable debugging and reproducible results. The performance can be further enhanced by applying advanced optimizations to the Tree-Based MatMul kernel and Tree-Based All-Reduce components of TBIK, in addition to improved integration and more comprehensive optimization for the BIO module within vLLM and SGLang.

### 5.5. Bridging the Probability Gap Between vLLM and FSDP in RL

Here we integrate TBIK into the RL training pipeline to solve the probability mismatch problem between training and rollout engines. Specifically, we patch our kernels to both vLLM and FSDP. The implementation details is provided in the Appendix I.1.

As a result, we successfully achieve full determinism across both **vLLM** and **FSDP**. We first examine the per-token probability differences between the two engines on AIME prompts. As shown in Figure 9, BIO slightly reduces the probability discrepancy between the two engines, but a noticeable gap still remains. In contrast, TBIK completely **eliminates the probability gap**, producing bit-wise identical probabilities across all tokens.

_Figure 9._ Statistics of per-token probability differences between vLLM (TP = 4) and FSDP (TP = 1) on Qwen3-8B with four NVIDIA L40S GPUs. Our method eliminates all probability gaps.

We then evaluate our approach on RL training using the GSM8K dataset (Cobbe et al., 2021) with four L40S GPUs, where vLLM performs rollout with a TP size of 4. Detailed training configurations are provided in Appendix I.2. We measure key RL metrics, including **Entropy**, **KL Divergence** between the rollout and training engines, **Reward**, and **Pass@1** rate. As shown in Figure 8, the vanilla BF16 setting exhibits a persistent mismatch between the rollout and training engines, resulting in a nonzero KL divergence throughout training. BIO improves stability and reduces the divergence, but a noticeable gap still remains. In contrast, TBIK achieves zero KL divergence, indicating **bit-wise identical results between rollout and training**, which enables faster convergence, consistently higher rewards, and improved Pass@1 performance. Notably, TBIK surpasses a Pass@1 of 0.6 within the first 20 training steps and ultimately reaches 0.73, compared to 0.68 for BIO and 0.60 for BF16.

_Figure 8._ RL training(GRPO) metrics on GSM8K using Qwen3-1.7B with four L40S GPUs.

## 6. Conclusion and Future Work

We presented TBIK, a framework that achieves deterministic LLM inference across different TP sizes. By enforcing a unified binary-tree reduction order for both intra- and inter-GPU computations, TBIK eliminates nondeterminism introduced by tensor parallelism. When integrated into vLLM and FSDP, TBIK produces bit-wise identical outputs across TP configurations and frameworks. More importantly, by eliminating the probability mismatch between the rollout and training engines, TBIK enables true on-policy RL in practical multi-GPU settings. Our RL experiments show faster convergence and stronger final performance, demonstrating that closing this numerical gap is critical for stable and effective RL training.

Looking forward, a natural extension of this work is to support quantized data types commonly used in efficient LLM(Lin et al., 2024; Frantar et al., 2022; Liu et al., 2024; Yuan et al., 2024). By bringing the same determinism guarantees to quantized settings, we hope to elevate deterministic inference from a “good-to-have” property to a “must-have” requirement for reliable evaluation and on-policy RL training.

## Impact Statement

This paper presents work whose goal is to advance the field of machine learning by improving the determinism and reproducibility of large language model inference and reinforcement learning pipelines. The primary impact of this work is technical, aiming to enhance experimental reliability, fair benchmarking, and stable on-policy reinforcement learning.

We do not foresee immediate negative ethical implications arising directly from this work. More deterministic and reproducible systems may, in fact, support responsible research practices by making results easier to verify and compare. As with most advances in large-scale machine learning systems, the broader societal consequences depend on downstream applications of the models themselves, which are outside the scope of this paper.

## References

- AI-MO. Aimo validation amc. Hugging Face Datasets, 2024. URL https://huggingface.co/datasets/AI-MO/aimo-validation-amc. Dataset; 83 rows; Apache-2.0 license.

- Chang, Y., Wang, X., Wang, J., Wu, Y., Yang, L., Zhu, K., Chen, H., Yi, X., Wang, C., Wang, Y., et al. A survey on evaluation of large language models. _ACM transactions on intelligent systems and technology_, 15(3):1–45, 2024.

- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. _CoRR_, abs/2110.14168, 2021. URL https://arxiv.org/abs/2110.14168.

- Dao, T., Fu, D., Ermon, S., Rudra, A., and Re, C.´ Flashattention: Fast and memory-efficient exact attention with io-awareness. _Advances in neural information processing systems_, 35:16344–16359, 2022.

- DeepSeek-AI. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. _CoRR_, abs/2501.12948, 2025. doi: 10.48550/ARXIV.2501.12948. URL https://doi.org/10.48550/arXiv.2501.12948.

- Dong, J., Feng, B., Guessous, D., Liang, Y., and He, H. Flex attention: A programming model for generating optimized attention kernels. _CoRR_, abs/2412.05496, 2024. doi: 10.48550/ARXIV.2412.05496. URL https://doi.org/10.48550/arXiv.2412.05496.

- Fedus, W., Zoph, B., and Shazeer, N. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. _J. Mach. Learn. Res._, 23:120:1–120:39, 2022. URL https://jmlr.org/papers/v23/21-0998.html.

- Frantar, E., Ashkboos, S., Hoefler, T., and Alistarh, D. Gptq: Accurate post-training quantization for generative pretrained transformers. _arXiv preprint arXiv:2210.17323_, 2022.

- Guo, T., Chen, X., Wang, Y., Chang, R., Pei, S., Chawla, N. V., Wiest, O., and Zhang, X. Large language model based multi-agents: A survey of progress and challenges. In _Proceedings of the Thirty-Third International Joint Conference on Artificial Intelligence, IJCAI 2024, Jeju, South Korea, August 3-9, 2024_, pp. 8048–8057. ijcai.org, 2024. URL https://www.ijcai.org/proceedings/2024/890.

- He, H. and Lab, T. M. Defeating nondeterminism in llm inference. _Thinking Machines Lab: Connectionism_, 2025. doi: 10.64434/tml.20250910. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/.

- Huang, J.-t., Zhou, J., Jin, T., Zhou, X., Chen, Z., Wang, W., Yuan, Y., Lyu, M. R., and Sap, M. On the resilience of llm-based multi-agent collaboration with faulty agents. In _Proceedings of the 42nd International Conference on Machine Learning_, ICML’25. JMLR.org, 2025.

- Jia, M. Aime2024, 2024. URL https://huggingface.co/datasets/Maxwell-Jia/AIME_2024.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with pagedattention. In Flinn, J., Seltzer, M. I., Druschel, P., Kaufmann, A., and Mace, J. (eds.), _Proceedings of the 29th Symposium on Operating Systems Principles, SOSP 2023, Koblenz, Germany, October 23-26, 2023_, pp. 611–626. ACM, 2023. doi: 10.1145/3600006.3613165. URL https://doi.org/10.1145/3600006.3613165.

- Li, H., Dong, Q., Chen, J., Su, H., Zhou, Y., Ai, Q., Ye, Z., and Liu, Y. Llms-as-judges: A comprehensive survey on llm-based evaluation methods. _CoRR_, abs/2412.05579, 2024. doi: 10.48550/ARXIV.2412.05579. URL https://doi.org/10.48550/arXiv.2412.05579.

- Li, Y., Liu, J., Xu, J., Tong, Y., Li, Z., Liu, Q., and Wang, B. Trust region masking for long-horizon llm reinforcement learning. _arXiv preprint arXiv:2512.23075_, 2025.

- Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., and Han, S. Awq: Activation-aware weight quantization for on-device llm compression and acceleration. _Proceedings of machine learning and systems_, 6:87–100, 2024.

- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., and Hu, X. Kivi: A tuning-free asymmetric 2bit quantization for kv cache. _arXiv preprint arXiv:2402.02750_, 2024.

- LMSYS Organization. Sglang: Deterministic inference in large language model serving. https://lmsys.org/blog/2025-09-22-sglang-deterministic/, September 2025. Accessed: 2025-10-29.

- Meta AI. The llama 3 herd of models. _arXiv preprint arXiv:2407.21783_, 2024. URL https://arxiv.org/abs/2407.21783.

- Mistral AI. Mistral 7b instruct v0.3: Open-weight instruction-tuned model. https://mistral.ai/news/mistral-7b/, 2024. Accessed: 2025-10-30.

- NVIDIA Corporation. Efficient gemm in CUTLASS. NVIDIA Developer Documentation. URL https://docs.nvidia.com/cutlass/media/docs/cpp/efficient_gemm.html.

- NVIDIA Corporation. Floating Point and IEEE 754, 2025. URL https://docs.nvidia.com/cuda/floating-point/index.html.

- Qi, P., Liu, Z., Zhou, X., Pang, T., Du, C., Lee, W. S., and Lin, M. Defeating the training-inference mismatch via fp16. _arXiv preprint arXiv:2510.26788_, 2025.

- Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Zhang, M., Li, Y. K., Wu, Y., and Guo, D. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. _CoRR_, abs/2402.03300, 2024. doi: 10.48550/ARXIV.2402.03300. URL https://doi.org/10.48550/arXiv.2402.03300.

- Sheng, G., Zhang, C., Ye, Z., Wu, X., Zhang, W., Zhang, R., Peng, Y., Lin, H., and Wu, C. Hybridflow: A flexible and efficient rlhf framework. In _Proceedings of the Twentieth European Conference on Computer Systems_, pp. 1279–1297, 2025.

- Thakur, A. S., Choudhary, K., Ramayapally, V. S., Vaidyanathan, S., and Hupkes, D. Judging the judges: Evaluating alignment and vulnerabilities in LLMs-as-judges. In Arviv, O., Clinciu, M., Dhole, K., Dror, R., Gehrmann, S., Habba, E., Itzhak, I., Mille, S., Perlitz, Y., Santus, E., Sedoc, J., Shmueli Scheuer, M., Stanovsky, G., and Tafjord, O. (eds.), _Proceedings of the Fourth Workshop on Generation, Evaluation and Metrics (GEM²)_, pp. 404–430, Vienna, Austria and virtual meeting, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-261-9. URL https://aclanthology.org/2025.gem-1.33/.

- Tian, F., Luo, A., Du, J., Xian, X., Specht, R., Wang, G., Bi, X., Zhou, J., Srinivasa, J., Kundu, A., Fleming, C., Zhang, R., Liu, Z., Hong, M., and Ding, J. An outlook on the opportunities and challenges of multi-agent AI systems. _CoRR_, abs/2505.18397, 2025. doi: 10.48550/ARXIV.2505.18397. URL https://doi.org/10.48550/arXiv.2505.18397.

- Tillet, P., Kung, H., and Cox, D. D. Triton: an intermediate language and compiler for tiled neural network computations. In Mattson, T., Muzahid, A., and Solar-Lezama, A. (eds.), _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, MAPL@PLDI 2019, Phoenix, AZ, USA, June 22, 2019_, pp. 10–19. ACM, 2019. doi: 10.1145/3315508.3329973. URL https://doi.org/10.1145/3315508.3329973.

- vLLM Project. Issue #18547: Discussion on deterministic inference and chunked prefill in vllm. https://github.com/vllm-project/vllm/issues/18547, 2025. Accessed: 2025-10-30.

- Yan, S., Li, R., Luo, Z., Wang, Z., Li, D., Jing, L., He, K., Wu, P., Ni, J., Michalopoulos, G., Zhang, Y., Zhang, Z., Zhang, M., Chen, Z., and Du, X. LMRBENCH: Evaluating LLM agent’s ability on reproducing language modeling research. In Christodoulopoulos, C., Chakraborty, T., Rose, C., and Peng, V. (eds.), _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing_, pp. 6164–6186, Suzhou, China, November 2025. Association for Computational Linguistics. ISBN 979-8-89176-332-6. doi: 10.18653/v1/2025.emnlp-main.314. URL https://aclanthology.org/2025.emnlp-main.314/.

- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., Zheng, C., Liu, D., Zhou, F., Huang, F., Hu, F., Ge, H., Wei, H., Lin, H., Tang, J., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., Bao, K., Yang, K., Yu, L., Deng, L., Li, M., Xue, M., Li, M., Zhang, P., Wang, P., Zhu, Q., Men, R., Gao, R., Liu, S., Luo, S., Li, T., Tang, T., Yin, W., Ren, X., Wang, X., Zhang, X., Ren, X., Fan, Y., Su, Y., Zhang, Y., Zhang, Y., Wan, Y., Liu, Y., Wang, Z., Cui, Z., Zhang, Z., Zhou, Z., and Qiu, Z. Qwen3 technical report. _CoRR_, abs/2505.09388, 2025. doi: 10.48550/ARXIV.2505.09388. URL https://doi.org/10.48550/arXiv.2505.09388.

- Yao, F., Liu, L., Zhang, D., Dong, C., Shang, J., and Gao, J. On the rollout-training mismatch in modern rl systems. In _NeurIPS 2025 Workshop on Efficient Reasoning_.

- Yao, F., Liu, L., Zhang, D., Dong, C., Shang, J., and Gao, J. Your efficient rl framework secretly brings you off-policy rl training, August 2025a. URL https://fengyao.notion.site/off-policy-rl.

- Yao, F., Liu, L., Zhang, D., Dong, C., Shang, J., and Gao, J. Your efficient rl framework secretly brings you off-policy rl training, August 2025b. URL https://fengyao.notion.site/off-policy-rl.

- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.-G. Orca: A distributed serving system for {Transformer-Based} generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_, pp. 521–538, 2022.

- Yu, H., Ren, M., Maher, B., Nay, S., Zhu, G., and Jiang, S. Enabling advanced gpu features in pytorch – warp specialization. https://pytorch.org/blog/warp-specialization/, February 2025. PyTorch Blog.

- Yuan, J., Liu, H., Zhong, S., Chuang, Y.-N., Li, S., Wang, G., Le, D., Jin, H., Chaudhary, V., Xu, Z., et al. Kv cache compression, but what must we give in return? a comprehensive benchmark of long context capable approaches. _arXiv preprint arXiv:2407.01527_, 2024.

- Yuan, J., Li, H., Ding, X., Xie, W., Li, Y.-J., Zhao, W., Wan, K., Shi, J., Hu, X., and Liu, Z. Understanding and mitigating numerical sources of nondeterminism in llm inference. In Belgrave, D., Zhang, C., Lin, H., Pascanu, R., Koniusz, P., Ghassemi, M., and Chen, N. (eds.), _Advances in Neural Information Processing Systems_, volume 38, pp. 169819–169851. Curran Associates, Inc., 2025a. URL https://proceedings.neurips.cc/paper_files/paper/2025/file/f80094a824ba5912d4a2de169c404a40-Paper-Conference.pdf.

- Yuan, J., Zhang, J., Wen, A., and Hu, X. The science of evaluating foundation models. _arXiv preprint arXiv:2502.09670_, 2025b.

- Zhang, Z. and Jing, L. User-level safety alignment. In _ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)_, pp. 18547–18551, 2026. doi: 10.1109/ICASSP55912.2026.11461922.

- Zhao, Y., Gu, A., Varma, R., Luo, L., Huang, C., Xu, M., Wright, L., Shojanazeri, H., Ott, M., Shleifer, S., Desmaison, A., Balioglu, C., Damania, P., Nguyen, B., Chauhan, G., Hao, Y., Mathews, A., and Li, S. Pytorch FSDP: experiences on scaling fully sharded data parallel. _Proc. VLDB Endow._, 16(12):3848–3860, 2023. doi: 10.14778/3611540.3611569. URL https://www.vldb.org/pvldb/vol16/p3848-huang.pdf.

- Zheng, C., Liu, S., Li, M., Chen, X.-H., Yu, B., Gao, C., Dang, K., Liu, Y., Men, R., Yang, A., et al. Group sequence policy optimization. _arXiv preprint arXiv:2507.18071_, 2025.

- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E., et al. Judging llm-as-a-judge with mt-bench and chatbot arena. _Advances in neural information processing systems_, 36:46595–46623, 2023.

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C. W., and Sheng, Y. Sglang: Efficient execution of structured language model programs. In Globersons, A., Mackey, L., Belgrave, D., Fan, A., Paquet, U., Tomczak, J. M., and Zhang, C. (eds.), _Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024_, 2024. URL http://papers.nips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html.

- Zhou, S., Xie, W., Li, J., Zhan, Z., Song, M., Yang, H., Espinoza, C., Welton, L., Mai, X., Jin, Y., Xu, Z., Chung, Y., Xing, Y., Tsai, M., Schaffer, E., Shi, Y., Liu, N., Liu, Z., and Zhang, R. Automating expert-level medical reasoning evaluation of large language models. _npj Digit. Medicine_, 9(1), 2025. doi: 10.1038/S41746-025-02208-7. URL https://doi.org/10.1038/S41746-025-02208-7.

## A. Related Work on RL mismatch

Beyond our specific kernel-level solution, the community has proposed several effective algorithm-level fixes to stabilize RL training, particularly in the presence of Training-Inference Mismatch. These methods include adopting FP16 as the model dtype to reduce numerical divergence caused by BF16 precision errors(Qi et al., 2025); applying Sequence-level Importance Sampling (SIS) (Li et al., 2025) to compute importance weights over entire generated sequences and use sequence-level reweighting or masked IS to correct distribution shift across trajectories; using Truncated Importance Sampling (TIS)(Yao et al.) to compute token-level importance ratios and truncate them to correct probability discrepancies in a stable way; and utilizing Group Sequence Policy Optimization (GSPO)(Zheng et al., 2025), which performs optimization at the sequence level rather than token level, lowering variance and stabilizing training. Nevertheless, these methods only partially alleviate the mismatch and do not realize bitwise identical true on-policy reinforcement learning.

## B. Batch Invariant Operations

Batch Invariant Operations implement kernels to make each sample follows a fixed computation path independent of the batch size. For RMSNorm, each token is handled independently, and the reduction over the hidden dimension is performed with a fixed accumulation order. For MatMul, each input row is computed independently with a fixed tiling strategy and a fixed reduction order along the $K$ dimension. Therefore, changing the batch size only changes how many rows are launched, but does not change the computation order of any individual row. Figure 10 illustrates the BIO implementations for RMSNorm and MatMul.

_Figure 10._ Implementations in Batch Invariant Operations. Left: RMSNorm. Right: MatMul.

## C. Theoretical Proof

Here, we provide a theoretical proof of the correctness of TBIK.

**Operator definition.** Define $\mathcal{T}(\cdot)$ on sequences by recursion on the full binary-tree topology:

$$
\mathcal{T}(k_1, \ldots, k_{2^t}) =
\begin{cases}
k_1, & t = 0, \\
k_1 \oplus k_2, & t = 1, \\
\mathcal{T}\left(\mathcal{T}(k_1, \ldots, k_{2^{t-1}}), \mathcal{T}(k_{2^{t-1}+1}, \ldots, k_{2^t})\right), & t > 1.
\end{cases}
$$

That is, $\mathcal{T}(\cdot)$ performs pairwise reductions following the parent–child structure of $\mathcal{T}_*$, where each internal node applies the operator $\oplus$ to the outputs of its two child subtrees.

**Theorem 1.** _Let $N$ be the total number of tiles and $C$ be the TP size, where $C$ is a power of two. If the $N$ tiles are evenly partitioned across the $C$ GPUs, then under the operator $\mathcal{T}(\cdot)$ defined above, the hierarchical reduction order is fixed regardless of TP sizes. Proof sketch._ Define $M = N/C$ as the number of tiles per GPU, and assign each GPU $d = 1, \ldots, C$ the contiguous tiles

$$
L_d = \{k_{(d-1)M+1}, \ldots, k_{dM}\}.
$$

We prove that

$$
\mathcal{T}(k_1, \ldots, k_N) = \mathcal{T}\left(\mathcal{T}(L_1), \ldots, \mathcal{T}(L_C)\right),
$$

where $\mathcal{T}(\cdot)$ is the binary-tree operator defined above.

**Base case ($C = 1$).** When there is only one GPU, $L_1$ contains all tiles, so

$$
\mathcal{T}(k_1, \ldots, k_N) = \mathcal{T}(L_1),
$$

and the statement trivially holds.

**Inductive step.** Assume the equality holds for $C/2$ GPUs. For $C$ GPUs, split the GPUs into the first half (blocks $L_1, \ldots, L_{C/2}$) and the second half (blocks $L_{C/2+1}, \ldots, L_C$). By the induction hypothesis, the reductions within each half satisfy

$$
\mathcal{T}(k_1, \ldots, k_{N/2}) = \mathcal{T}(\mathcal{T}(L_1), \ldots, \mathcal{T}(L_{C/2}))
$$

$$
\mathcal{T}(k_{N/2+1}, \ldots, k_N) = \mathcal{T}(\mathcal{T}(L_{C/2+1}), \ldots, \mathcal{T}(L_C)).
$$

The global reduction applies $\mathcal{T}$ to these two halves:

$$
\mathcal{T}(k_1, \ldots, k_N) = \mathcal{T}\left(\mathcal{T}(k_1, \ldots, k_{N/2}), \mathcal{T}(k_{N/2+1}, \ldots, k_N)\right),
$$

which by the induction hypothesis equals

$$
\mathcal{T}\left(\mathcal{T}(L_1), \ldots, \mathcal{T}(L_C)\right).
$$

Hence, by recursion, the hierarchical reduction executes the exact same sequence of pairwise $\oplus$ operations as the global reduction, so the result is bitwise-identical.

## D. Implementation Details of TBIK

### D.1. Tree-Based MatMul Kernel

To realize a tree-structured accumulation with a fixed reduction order, intermediate partial results must be temporarily stored. In TBIK, each GPU is responsible for processing $\frac{T_K}{C}$ tiles along the reduction dimension, where $T_K$ is the total number of tiles and $C$ denotes the number of GPUs. We show that at least $L$ accumulators are required, where

$$
L = \log_2\left(\frac{T_K}{C}\right)
$$

corresponds to the depth of the binary reduction tree. Accordingly, we allocate an accumulator buffer $S$ of shape [$L$, Block$_M$, Block$_N$] for computing each output tile.

During computation, tiles of shape [Block$_M$, Block$_K$] from $A$ and [Block$_K$, Block$_N$] from $B$ are loaded sequentially. Each partial product is first accumulated into the level-0 buffer of $S$. To track the reduction state, we maintain a counter tensor Count of length $L$, where Count[$l$] records the number of partial sums currently stored at level $l$. When Count[$l$] reaches two, a _carry-over_ operation is triggered: the two partial sums at level $l$ are reduced and propagated to level $l + 1$ via

$$
S[l + 1] = S[l + 1] + S[l],
$$

after which both the value and the counter at level $l$ are cleared. This hierarchical reduction proceeds until all tiles along the $K$-dimension are processed, and the final output is stored in $S$[$L$].

When $T_K$ is not a power of two, as in the down proj layer of Qwen3-1.7B with $K = 6144$ and power-of-two Block$_K$, we introduce an adaptive parameter $K_{\text{first}}$ to control how many tiles are accumulated before the first carry-over. Although this relaxes the strict binary pattern at the first reduction level, the overall accumulation order remains invariant as long as

$$
\frac{T_K}{C} \times K_{\text{first}} \ge \text{TP}_{\max}.
$$

Figure 11 illustrates the overall workflow of the Tree-Based MatMul kernel in TBIK, and Algorithm 1 details its implementation.

_Figure 11._ Illustration of our Tree-Based MatMul kernel.

### D.2. Tree-Based All-Reduce

We do not directly adopt NCCL’s built-in tree all-reduce algorithm because NCCL only allows users to specify a tree topology **across nodes**, while **within each node** it still defaults to a chain-based reduction. In typical deployment scenarios, tensor parallelism is applied to multiple GPUs within the same node. Therefore, to ensure that reductions within a node also strictly follow a tree-structured topology, we implement a customized tree all-reduce algorithm as shown in Algorithm 2.

**Algorithm 1** Tree-Based MatMul Kernel

```
Require: Matrices A ∈ R^{M×K}, B ∈ R^{K×N}, block sizes
BM, BN, BK, total tiles T = K/BK, first level tile
count K_first, reduction depth L = log2(T/K_first) + 1
Ensure: Output matrix C ∈ R^{M×N}
for all blocks (m, n) in grid (⌈M/BM⌉, ⌈N/BN⌉) in
parallel do
  Initialize local accumulator: acc[BM][BN] ← 0
  Initialize scratch buffers: S[L][BM][BN] ← 0
  Initialize counters: Count[L] ← 0
  for t = 0 to T − 1 do
    Load tile At = A[m : m + BM, tBK : (t + 1)BK]
    Load tile Bt = B[tBK : (t + 1)BK, n : n + BN]
    acc ← acc + AtBt
    level ← 0
    while level < L do
      if (level = 0 and Count[level] + 1 = K_first) or
      (level > 0 and Count[level] + 1 = 2) then
        acc ← acc + S[level]
        S[level] ← 0
        Count[level] ← 0
        level ← level + 1
      else
        S[level] ← acc
        Count[level] ← Count[level] + 1
        break
      end if
    end while
  end for
  C[m : m + BM, n : n + BN] ← acc
end for
```

**Algorithm 2** Tree-Based All-Reduce

```
Require: Local tensor x on rank r, world size W = 2^q
Ensure: All-reduced tensor x
buf ← x
// Reduce phase
for ℓ = 0 to q − 1 do
  s ← 2^ℓ
  if r mod 2s = 0 then
    buf ← buf + RECV(r + s)
  else if r mod 2s = s then
    SEND(buf, r − s)
    break
  end if
end for
// Broadcast phase
for ℓ = q − 1 down to 0 do
  s ← 2^ℓ
  if r mod 2s = 0 then
    SEND(buf, r + s)
  else if r mod 2s = s then
    buf ← RECV(r − s)
  end if
end for
return buf
```

## E. Supplementary Experiment Setup Details

### E.1. Decoding Parameters for Random Sampling

The decoding parameters are set to (temperature = 0.6, top-p = 0.95, top-k = 20) for reasoning models, and (temperature = 0.7, top-p = 0.8, top-k = 20) for non-reasoning models following the official best practice provided in the Qwen3 Techinical Report (Yang et al., 2025).

### E.2. Deterministic Inference in vLLM

To enable deterministic inference with vLLM, all our experiments are conducted in eager mode, under which CUDA Graphs are disabled, and prefix caching is turned off. We fix the random seed to 42.

However, the vLLM v1 engine enables chunked prefill by default and does not allow users to disable it (vLLM Project, 2025). This chunking strategy potentially conflicts with the requirements for deterministic inference (LMSYS Organization, 2025). To efficiently handle long prompts under limited GPU memory, vLLM divides the prefill process of a sequence into multiple chunks. This chunked execution alters the computation and scheduling order—even when the underlying computation kernels are deterministic. Moreover, this process is invisible to users and cannot be explicitly controlled.

We observed that these implicit optimizations can indeed affect model outputs in practice. When the model size or batch size are large, GPU memory is constrained. Under these conditions, the inference process is not run-to-run deterministic, and batch-invariant operations (BIO) cannot fully ensure reproducible outputs when the batch size changes, even at TP=1. To eliminate the impact of such serving-system scheduling behaviors on our method evaluation, we set `max_num_seqs=1` for the Qwen3-32B experiments on NVIDIA L40S with TP=2.

## F. TBIK Block Size Selection

In this section, we present the block sizes used in TBIK, namely Block$_M$, Block$_N$, and Block$_K$. To achieve optimal throughput, we employ different configurations for different data types, as summarized in Table 5. The block sizes are determined via a grid search over the values [16, 32, 64, 128, 256] on NVIDIA L40S GPUs, and for each data type we select the configuration that yields the highest throughput.

_Table 5._ Block size setting for TBIK.

| **Dtype** | **BLOCKM** | **BLOCKK** | **BLOCKN** |
|---|---|---|---|
| BF16 | 64 | 256 | 128 |
| FP16 | 64 | 256 | 128 |
| FP32 | 32 | 128 | 64 |

## G. Supplementary Reproducibility Evaluation Results

### G.1. Average Count of Unique Outputs on NVIDIA RTX PRO 6000 GPU

As shown in Tables 3, vanilla BF16 inference exhibits high nondeterminism under varying system configurations. The BIO can partially mitigate this issue by reducing the average number of unique outputs, as consistent results are achieved when the TP size is 1 or 2 with varying batch sizes. When combining BIO with TBIK, the average number of unique outputs across all models on both the AIME24 and AMC23 datasets drops to one, indicating fully deterministic outputs under all tested configurations. This observation is consistent with our experimental findings on NVIDIA L40S GPUs.

_Table 3._ **Average Count of Unique Outputs on AIME24 and AMC23.** For each prompt, outputs are generated under 12 runtime configurations (BS=8/16/32; TP=1/2/4/8). Qwen3-32B was evaluated under 9 configurations (BS=8/16/32; TP=2/4/8). “1” indicates identical outputs across all configurations.

| **Model** | **Method** | **AIME’24** | **AMC’23** |
|---|---|---|---|
| Qwen3-8B | BF16 | 12.00 | 11.20 |
| | BIO | 7.87 | 7.53 |
| | BIO+TBIK | **1** | **1** |
| Mistral-7B-Instruct | BF16 | 11.97 | 11.13 |
| | BIO | 7.97 | 7.58 |
| | BIO+TBIK | **1** | **1** |
| Llama-3.1-8B-Instruct | BF16 | 9.37 | 9.55 |
| | BIO | 7.00 | 6.80 |
| | BIO+TBIK | **1** | **1** |
| Qwen3-32B | BF16 | 9.00 | 8.20 |
| | BIO | 6.87 | 6.73 |
| | BIO+TBIK | **1** | **1** |

### G.2. Average Maximum Probability Divergence on NVIDIA RTX PRO 6000 GPU

_Table 4._ **Average Maximum Probability Divergence on AIME24 and AMC23(**_×_ 10<sup>_−_3</sup>**).** A larger value indicates greater numerical discrepancies, while 0 means the predicted token probability distributions are bitwise identical across all evaluated runtime configurations.

| **Model** | **Method** | **AIME’24** | **AMC’23** |
|---|---|---|---|
| Qwen3-8B | BF16 | 9.72 | 7.63 |
| | BIO | 8.35 | 7.14 |
| | BIO+TBIK | **0** | **0** |
| Mistral-7B-Instruct | BF16 | 15.58 | 19.48 |
| | BIO | 14.85 | 17.44 |
| | BIO+TBIK | **0** | **0** |
| Llama-3.1-8B-Instruct | BF16 | 31.84 | 27.04 |
| | BIO | 31.65 | 25.95 |
| | BIO+TBIK | **0** | **0** |
| Qwen3-32B | BF16 | 9.84 | 9.34 |
| | BIO | 8.32 | 8.57 |
| | BIO+TBIK | **0** | **0** |

Table 4 present the average Maximum Probability Divergence on two datasets. Compared with vanilla BF16 inference, BIO slightly reduces the fluctuation of token predictive probabilities due to its parallel strategy and control over reduction operations. However, it still fails to handle variations caused by changes in TP. In contrast, BIO+TBIK achieves a strictly zero Maximum Probability Divergence across all experimental settings, demonstrating bit-wise deterministic LLM inference. This observation is consistent with our experimental findings on NVIDIA L40S GPUs.

## H. Supplementary Performance Evaluation Results

### H.1. Fine-grained Latency Breakdown of TBIK

To better understand the contributions of the two core components in TBIK—the Tree-Based MatMul kernel and the Tree-Based All-Reduce operation—to the overall end-to-end performance, we evaluate five configurations: (1) vanilla BF16 inference, (2) BIO enabled, (3) BIO with Tree-Based All-Reduce only (without Tree-Based MatMul), and (4) BIO with Tree-Based MatMul only (without Tree-Based All-Reduce), (5) BIO with both components enabled.

Figure 12 presents the latency breakdown across different input/output lengths. Although the Tree-Based MatMul exhibits lower throughput compared with the cuBLAS BF16 implementation, it introduces only 2–25% overhead. This limited impact arises because the row-split linear layer accounts for only a small fraction of the model’s total computation, and therefore its inefficiency has minimal effect on end-to-end latency.

In contrast, the Tree-Based All-Reduce operation incurs a maximum overhead of approximately 10%. This overhead is evaluated on GPUs equipped with NVLink and is mainly due to the current lack of low-level kernel optimizations in our custom implementation, rather than inherent limitations of the tree-based design itself.

_Figure 12._ Fine-grained end-to-end latency breakdown of the Qwen3-8B model on four NVIDIA H20 GPUs under varying input/output lengths with a batch size of 64.

## I. Implementation and Training Details for On-Policy RL

### I.1. Framework Modifications for vLLM and FSDP

Below we introduce the implementation details besides our kernels to make sure they are aligned. To eliminate these discrepancies, we introduce the following framework-level modifications for both vLLM and FSDP:

1. **Linear Layers.** We replace standard linear layers with customized kernels to ensure both batch and TP invariance. Specifically, we employ BIO for column-parallelized layers in vLLM (qkv proj, up proj, gate proj, and lm head), and our Tree-Based MatMul kernel for row-parallelized layers (down proj and o proj).

2. **Attention.** To ensure determinism, we fix the tile size in TritonAttention to enable batch invariance. Additionally, we disable chunked prefill in vLLM and enforce both the prefill and decode phases to use the same attention kernel. This adjustment is necessary because FSDP training only involves the prefill phase; therefore, we disable these decoding-side optimizations in vLLM. The same modified attention backend is also applied to FSDP.

3. **Other Kernels.** For other kernels, including RMSNorm, RoPE embedding, and SiLU activation, we used the same kernel implementations as in vLLM for FSDP to ensure consistency.

### I.2. RL Training Details

We evaluate TBIK in an online RL setting using GRPO on the GSM8K dataset. All experiments are conducted on four NVIDIA L40s GPUs, where vLLM runs with TP size 4 and FSDP runs with TP size 1.

We sample 256 GSM8K questions for training and 64 questions for evaluation. The maximum number of new tokens is set to 512. We use a group size of 8, a rollout batch size of 64, and a training batch size of 32. The learning rate is fixed at 1 × 10<sup>−5</sup> throughout training.
