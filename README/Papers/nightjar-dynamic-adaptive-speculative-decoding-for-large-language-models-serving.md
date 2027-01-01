# Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving

> **Paper metadata**
>
> - **Authors:** Rui Li, Zhaoning Zhang, Libo Zhang, Huaimin Wang, Xiang Fu, Zhiquan Lai
> - **Venue/status:** Journal of Systems Architecture
> - **Published:** 2026-09; arXiv 2025-12-27; revision 2026-06-15
> - **Identifier:** DOI 10.1016/j.sysarc.2026.103889; arXiv:2512.22420v5
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2512.22420v5) · [Publication](https://doi.org/10.1016/j.sysarc.2026.103889)
> - **Ingest source:** `README/Papers/pdfs/nightjar-dynamic-adaptive-speculative-decoding-for-large-language-models-serving.pdf` ([PDF](https://arxiv.org/pdf/2512.22420))
> - **Source SHA-256:** `b9e589d917faa76fdaf2859342a3a25b2b30859cfa581d9ba87eba30f0585533`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [The Synergy of Speculative Decoding and Batching in Serving Large Language Models](./the-synergy-of-speculative-decoding-and-batching-in-serving-large-language-models.md) — Compare speculation depth under changing batch pressure.
- [CORE-DRAFT: Cost-Reward Modeling for Draft Length Routing in Batched Speculative Decoding](./core-draft-cost-reward-modeling-for-draft-length-routing-in-batched-speculative.md) — Compare speculation depth under changing batch pressure.
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (arXiv:2406.16858)
- **Papers:** [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput](./turbospec-closed-loop-speculation-control-system-for-optimizing-llm-serving-goodput.md) — cited in references (arXiv:2406.14066)
- **Papers:** [Speculative Decoding: Performance or Illusion?](./speculative-decoding-performance-or-illusion.md) — cited in references (arXiv:2601.11580)
- **Papers:** [MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding](./magicdec-breaking-the-latency-throughput-tradeoff-for-long-context-generation.md) — cited in references (arXiv:2408.11049)
- **Papers:** [TETRIS: Optimal Draft Token Selection for Batch Speculative Decoding](./tetris-optimal-draft-token-selection-for-batch-speculative-decoding.md) — cited in references (arXiv:2502.15197)

---

# Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving

Rui Li<sup>a</sup>, Zhaoning Zhang<sup>a,∗</sup>, Libo Zhang<sup>a</sup>, Huaimin Wang<sup>a</sup>, Xiang Fu<sup>a</sup> and Zhiquan Lai<sup>a</sup>

*<sup>a</sup>State Key Laboratory of Complex & Critical Software Environment, National Key Laboratory of Parallel and Distributed Computing, College of Computer Science and Technology, National University of Defense Technology, Changsha, Hunan, China*

> ∗Corresponding author

> lirui.r21@nudt.edu.cn (R. Li); zhangzhaoning@nudt.edu.cn (Z. Zhang); zhanglibo@nudt.edu.cn (L. Zhang); hmwang@nudt.edu.cn (H. Wang); fuxiang13@nudt.edu.cn (X. Fu); zqlai@nudt.edu.cn (Z. Lai)

> ORCID(s): 0009-0009-9320-2798 (Z. Zhang)

**Keywords:** speculative decoding, large language models serving, resource efficient inference, dynamic real-time request loads

**Abstract**

Speculative decoding (SD) accelerates LLM inference by verifying draft tokens in parallel. However, this method presents a critical trade-off: it improves throughput in low-load, memory-bound systems but degrades performance in high-load, compute-bound environments due to verification overhead. Existing speculative decoding methods use fixed lengths and cannot adapt to workload changes or decide when to stop speculation. The cost of restarting speculative inference also remains unquantified. Under high load, the benefit of speculation diminishes, while retaining the draft model reduces KV cache capacity, limiting batch size and degrading throughput. To overcome this, we propose Nightjar, a resource-aware adaptive speculative framework. It first adjusts to the request load by dynamically selecting the optimal speculative length for different batch sizes. Crucially, Nightjar proactively disables speculative decoding when the MAB planner determines that speculation is no longer beneficial, and during the disabled phase, offloads the draft model to the CPU only under GPU memory pressure. This reclaims memory for the KV cache, thereby facilitating larger batch sizes and maximizing overall system throughput. Experiments show that Nightjar achieves up to 14.76% higher throughput than standard speculative decoding and up to 20.18% lower latency in the main benchmark suite under dynamic request arrival rates for real-time LLM serving scenarios.

## 1. Introduction

Large language models (LLMs) are increasingly deployed in real-world applications, where they serve concurrent requests with varying throughput requirements. However, LLM serving suffers from high latency and low throughput due to the strictly sequential dependency of autoregressive decoding, which limits parallelism and leads to poor GPU utilization [7, 34].

Speculative decoding (SD) [18, 37] accelerates inference by allowing a draft model to propose multiple candidate tokens, while the target model verifies them in parallel, which is theoretically lossless in terms of accuracy. This reduces the strictly sequential dependency in autoregressive decoding and increases concurrency. From a roofline perspective (Figure 1), under small batch sizes, speculative decoding raises arithmetic intensity by verifying multiple draft tokens per weight, enhancing utilization in the memory-bound regime. As batch size increases, both SD and autoregressive decoding move toward the compute-bound regime. In this region, performance is capped by the hardware’s compute ceiling, and the additional verification overhead of SD not only fails to improve throughput but can even reduce it.

However, current speculative decoding serving systems (e.g., in vLLM [16]) often use a fixed speculative length, which is not optimal for dynamic request loads. The optimal speculative length depends on batch size, token acceptance rates, and hardware characteristics. An excessively long speculative length increases the time spent on draft generation and imposes significant verification overhead, whereas a length that is too short fails to fully capitalize on the potential speedup of speculative decoding. The system should also simply disable speculation when the overhead outweighs the benefits.

**Figure 1:** Conceptual roofline model illustrating the performance shift in LLM inference between Vanilla Decoding (w/o SD) and Standard Speculative Decoding (SD); positions are illustrative.

Furthermore, model-based draft models consume both compute resources and GPU memory, unlike model-free approaches such as N-gram that use almost no additional memory. However, model-free methods lack generalizability and are often restricted to specific domains like code generation [25]. Under high request load, the memory occupied by these draft models directly competes with the KV cache. Reclaiming this space for the KV cache would facilitate larger batch sizes and significantly maximize overall system throughput.

Most optimizations for speculative decoding fail to account for dynamic workloads in real-world serving. Early works targeted single requests [32, 38, 39, 6, 14] or static batches [31, 13], making them unsuitable for fluctuating request loads. Newer dynamic approaches [31, 24, 15, 22] also have limitations. For example, SpecServe [15] and TETRIS [33] rely on draft confidence, which scales poorly with large batch sizes. DSD [24] optimizes speculative length using historical acceptance rates, but it suffers from a speculation reactivation difficulty: once speculation is disabled, no new speculative observations are collected, making re-enabling harder, and it also wastes GPU memory by keeping the idle draft model resident. Similarly, BanditSpec [13] introduces a Multi-Armed Bandit approach for hyperparameter selection, but its static design fails to incorporate real-time batch sizes as context and overlooks the heavy KV cache reconstruction penalty

Even if speculative length is chosen adaptively, resource contention for draft model weights and KV cache remains unresolved. While existing works such as Oneiros [20] and eLLM [35] attempt to optimize GPU memory through memory remapping or shared pools, they predominantly focus on general-purpose memory management within or across models. Consequently, they overlook the intrinsic coupling between speculative policy decisions and memory allocation, particularly the dependency between speculative length selection and draft model residency.

Therefore, we need a system that adapts to request load changes and balances costs and benefits in real time. It must be capable of dynamically selecting an appropriate speculative strategy for different batch sizes, including disabling it when necessary. To address this core challenge, we propose **Nightjar**, a contextual bandit approach for speculative length selection in dynamic, real-time LLM services. A key feature of our approach is its ability to learn an effective speculative length for different batch sizes under changing serving conditions, without requiring prior knowledge of request difficulty or model characteristics. At a system level, Nightjar seeks to maximize serving efficiency, equivalently minimizing the effective latency per committed token under dynamic load. We also consider the cost of switching the speculative length from 0 to a positive number. When we disable speculative decoding, we offload the draft model to free up memory for the KV cache, which allows for larger batch sizes. Later, if the request load drops, we reload the draft model in the background to speed up inference again. Implemented on vLLM [16] and evaluated on three real-world datasets, Nightjar speeds up LLM inference and outperforms existing baselines, proving its effectiveness in real-world scenarios.

## 2. Background

### 2.1. LLM Serving and PagedAttention

Text generation in Large Language Models is an autoregressive and serial process. This means the system generates only one token at a time. The next token strictly depends on all previously generated tokens.

To avoid recomputing past data, modern LLM serving systems save the hidden states of past tokens in the GPU memory. This is called the KV cache [28]. To improve hardware utilization, systems batch multiple requests together. However, static batching is inefficient: since requests have varying lengths, the GPU must wait for the longest one to finish before launching the next batch.

To solve this compute waste, Orca [36] introduced continuous batching (or iteration-level scheduling). Instead of waiting for the whole batch to finish, it dynamically evicts finished requests and inserts new ones at every decoding step.

While continuous batching improves compute utilization, it complicates memory management. Because output lengths are unknown and requests dynamically enter and leave the batch, allocating contiguous KV cache memory becomes difficult, leading to severe memory fragmentation and limiting batch size.

To address this, vLLM [16] introduces PagedAttention, which partitions the KV cache into fixed-size blocks and maps logical tokens to non-contiguous physical memory. This design eliminates external fragmentation and enables efficient memory sharing and swapping under continuous batching.

### 2.2. Speculative Decoding

Even with PagedAttention solving the memory allocation issue, step-by-step token generation still faces a major performance bottleneck. Since the system only generates one token at a time, the GPU’s massive computing units (ALUs) spend most of their time waiting for data to load from memory. The system is heavily memory-bound.

To break this slow serial execution and improve hardware utilization, Speculative Decoding [18] was proposed. It changes the traditional step-by-step generation into a draft-then-verify pipeline. Two models work together in this process:

- **Drafting:** First, the system uses a small, fast draft model to quickly guess the next $\gamma$ tokens in a row. Here, $\gamma$ is the speculative length.

- **Verifying:** Next, the system feeds these $\gamma$ draft tokens into the large target model all at once. The target model uses its parallel computing power to verify all $\gamma$ tokens in a single forward pass.

If the draft model guesses correctly, the system outputs multiple tokens in one step, greatly speeding up the process. If a token is guessed wrong, the target model discards it at the error point and automatically corrects it with the right token.

Through this design, speculative decoding turns a memory-bound serial process into a compute-bound parallel process. It achieves significant speedups without losing any output accuracy.

## 3. Motivation

While speculative decoding can significantly improve performance in theory, its effectiveness in real-world LLM serving is highly dependent on workload characteristics and system conditions.

### 3.1. Dynamic Speculative Decoding Length Selection

In speculative decoding, the draft model generates $\gamma$ tokens, which are subsequently verified by the target model in parallel. Consequently, the total latency per decoding step is the sum of the draft model’s generation time and the target model’s verification time. The actual number of tokens produced per step equals the number of accepted tokens ($n$) plus one bonus token. While increasing the speculative length $\gamma$ can potentially raise the number of accepted tokens, it also incurs higher computational cost. If the acceptance rate (the ratio of accepted tokens to $\gamma$) is low, the added overhead may outweigh the gains, ultimately leading to a decrease in overall throughput.

We empirically validate this trade-off<sup>1</sup>. In this figure, the reported behavior corresponds to model-based speculative decoding under this fixed target/draft-model pairing; it is not a model-free N-gram setting. As shown in Figure 2(a), SD provides significant speedups at lower request loads. For instance, a speculative length ($\gamma$) of 3 improves throughput by 15.5% at 15 QPS while a speculative length of 2 yields better improvement than 3 at QPS=25. However, as the load increases, Vanilla Decoding (w/o SD) surpasses SD’s performance. At high loads (Figure 2(b)), the overhead becomes detrimental, leading to a performance degradation of up to 30.25% compared to Vanilla Decoding (w/o SD). This confirms that SD excels in the memory-bound regime, while its verification overhead becomes detrimental when the system is compute-bound.

> <sup>1</sup>Experiments were conducted on the ShareGPT dataset using vLLM with the DeepSeek-R1-Distill-Qwen-7B target model and the DeepSeek-R1-DRAFT-Qwen2.5-0.5B draft model [2] on an RTX 4090 GPU.

**Figure 2:** Throughput under varying request rates. (a) 100 requests; (b) 200 requests. $\gamma$ denotes the speculative length (tokens generated by the draft model per step). Note: configurations with $\gamma \ge 4$ are omitted at high QPS due to GPU out-of-memory (OOM) errors.

The core challenge lies in the dynamic and unpredictable nature of real-world LLM serving request loads. Consequently, a fixed speculative length is inherently suboptimal, as a configuration tuned for low-load efficiency can degrade service under high request load. The optimal speculative length is not a static value but a dynamic variable dependent on real-time factors like system load, hardware characteristics, and token acceptance rates [29].

**Figure 3:** Memory occupation for different draft methods. The reported memory footprints are measured on an RTX 4090 GPU under the 7B serving configuration, using DeepSeek-R1-Distill-Qwen-7B as the target model. For the model-based methods, the compared drafts include DeepSeek-R1-DRAFT-Qwen2.5-0.5B and Eagle; N-gram is a model-free baseline and therefore introduces almost no additional neural-model memory footprint.

### 3.2. Memory underutilization

Beyond adaptive length selection, memory capacity introduces an additional system-level constraint. Table 1 shows that the KV cache can consume a large amount of GPU memory, and its size grows rapidly with context length. Because memory is limited, a larger KV cache means there is less space available for the draft model’s weights. This resource contention exposes a problem with static memory partitioning: as the KV cache grows, it leaves less space for draft models, which lowers system throughput.

**Table 1**

KV cache memory occupation for different models for a single request (batch size 1).

| **Context Length** | **Vicuna-13B** | **DeepSeek-R1-Distill-Qwen-7B** |
|---|---|---|
| 1,024 (1K) | 800 MiB | 56 MiB |
| 4,096 (4K) | 3,200 MiB | 224 MiB |
| 8,192 (8K) | 6,400 MiB | 448 MiB |
| 32,768 (32K) | 25,600 MiB | 1,792 MiB |

As shown in Figure 3, draft models (N-gram, DeepSeek-R1-DRAFT-Qwen2.5-0.5B [2], Eagle [21]) occupy varying GPU memory, impacting KV cache capacity. While their weights are smaller than the main model, they constrain memory under high loads. This memory overhead is particularly critical for large-scale models. Consider a standard deployment of DeepSeek-V3 671B [12] across 10×H100 (80GB) GPUs. The 14B MTP draft model, distributed via tensor parallelism, consumes 1.4GB of GPU memory per GPU, which is extremely valuable, equivalent to the storage of ∼49k KV cache tokens. Current systems (e.g., vLLM [16]) retain draft models even when SD is disabled, wasting memory.

**Figure 4:** The Nightjar architecture operates across three layers: (1) the **Scheduler** manages incoming requests; (2) the **Planner** makes step-wise decisions to toggle speculation; (3) the **Memory Manager** dynamically reallocates resources between model weights and the KV cache pool based on system load.

This inefficiency stems from the rigid separation between draft model weights and the KV cache in GPU memory, preventing flexible reallocation and increasing KV cache pressure.

## 4. System Architecture

Figure 4 shows the architecture of Nightjar. It consists of three main components that work together to make serving decisions: the Scheduler, the Planner, and the Memory Manager.

**1) Scheduler and Planner Layer.** At the top level, the *Request Scheduler* runs at every decode step and handles continuous batching for incoming requests. It feeds real-time batch statistics (current batch size $B$) to the **Nightjar Planner**, which employs a contextual multi-armed bandit engine to determine the optimal speculative length $\gamma$ for the current decoding step. This decision is reused within the current bin rather than being resampled at every step.

**2) Engine Execution Layer.** Driven by the Planner’s decision, the execution engine dynamically switches between two modes:

- *Speculative Decoding (Right):* When the Planner selects $\gamma > 0$, the system engages the draft model to propose tokens, which are verified in parallel by the target model.

- *Vanilla Decoding (w/o SD) (Left):* If the Planner selects $\gamma = 0$, speculative decoding is disabled and the system reverts to standard autoregressive decoding.

**3) Memory Management Layer.** Underlying the execution is an elastic Memory Manager. As shown in the bottom panel of Figure 4, this module manages the contention between draft model weights and the KV cache. It implements a "Squeeze/Expand" mechanism: when the speculative decoding is disabled and memory is insufficient for the KV cache, it offloads the draft model to host memory to expand the KV cache pool, maximizing batch size. Conversely, during low load, it reallocates memory to reload the draft model before re-enabling speculative decoding, ensuring accelerated inference. Reload restores the system’s ability to speculate, but the Planner may still keep $\gamma = 0$ until speculation again becomes favorable.

This design helps Nightjar handle workload changes by adjusting both algorithms and system resources.

## 5. Multi-Armed Bandit for Speculative Length Selection

In this section, we introduce the multi-armed bandit (MAB) for speculative length selection.

### 5.1. Problem Statement

In continuous batching [16] for LLM serving, the batch size can vary at each decoding step. We consider batch sizes $B \in \mathcal{B} = \{1, 2, \dots, B_{\max}\}$ and speculative lengths $\gamma \in \{0, 1, \dots, \Gamma_{\max}\}$. While performance is often evaluated using **goodput** $g_{B,\gamma}$ (tokens/s) [24]. Here, $g_{B,\gamma}$ denotes the average number of committed tokens per decoding step divided by the corresponding step latency, where the committed tokens include all successfully verified draft tokens plus one additional target-model bonus token. Directly maximizing goodput ignores the heavy latency overhead caused by KV cache reconstruction during strategy switches.

To explicitly account for switching overhead, we formulate the problem in terms of the *effective* latency per token. At time $t$, the algorithm plays arm $\gamma_t$ and observes the latency per token $\ell_t(\gamma_t)$ (the inverse of the goodput at that step). The *empirical mean* latency for batch size $B$ and arm $\gamma$ is $\tilde{\ell}_{B,\gamma} = \frac{1}{N_{B,\gamma}} \sum_{s:\gamma_s=\gamma, B_s=B} \ell_s(\gamma)$, where $N_{B,\gamma}$ is the number of steps that selected $\gamma$ under batch size $B$ (the sum runs over observed latencies at those steps).

Since the token acceptance rate is unknown a priori, we model this as a regret minimization task over $T$ steps. Let $\gamma_t$ denote the speculative length chosen at step $t$. We define the **Loss** observed at step $t$, denoted as $L_t(\gamma_t)$, to be the realized latency per token plus the switching overhead:

$$
L_t(\gamma_t) = \ell_t(\gamma_t) + \mathbb{I}(\gamma_{t-1} = 0 \wedge \gamma_t > 0) \cdot \frac{C_{\mathrm{switch}}}{\gamma_t} \tag{1}
$$

where $\mathbb{I}(\cdot)$ is the indicator function and $C_{\mathrm{switch}}$ is the latency overhead of KV cache reconstruction amortized over the post-switch tokens.

This overhead corresponds to the KV cache reconstruction cost incurred when re-enabling speculative decoding. When the system transitions from $\gamma = 0$ to $\gamma > 0$, the draft model, which remained inactive during autoregressive decoding, must perform an additional prefill pass to reconstruct the missing KV cache states. This introduces a one-time system-level latency. We amortize this cost by dividing it by $\gamma_t$, which serves as a lightweight proxy for the post-switch token yield. Since the selected arm is locked within each bin (Algorithm 1), the one-time overhead is naturally spread over subsequent decoding steps.

**Figure 5:** Illustration of the Nightjar algorithm’s three-level hierarchy. Each batch size maintains its own independent timeline. This timeline is organized into **Blocks ($j_B$)** of exponentially growing duration, which govern the long-term scheduling behavior. These blocks are further divided into fixed-size **Bins ($b_B$)**, the basic units for controlling the exploration-exploitation trade-off. Each **round ($\tau_B$)** is a decoding step.

We compare against the best fixed arm in hindsight under the same batch size sequence. Formally, for each batch size $B$, let $\mu_{B,\gamma}$ denote the mean latency per token for arm $\gamma$ when the batch size is $B$. We define

$$
\gamma^*(B) = \arg\min_{\gamma \in \{0,\dots,\Gamma_{\max}\}} \mu_{B,\gamma}. \tag{2}
$$

The cumulative regret over horizon $T$ is

$$
R(T) = \sum_{t=1}^{T}\left(\ell_t(\gamma_t) + \mathbb{I}(\gamma_{t-1} = 0 \wedge \gamma_t > 0) \cdot \frac{C_{\mathrm{switch}}}{\gamma_t} - \ell_t(\gamma^*(B_t))\right) \tag{3}
$$

Our goal is to find an arm that minimizes $R(T)$. We summarize the key notations and their descriptions in Table 2.

### 5.2. Algorithm Design

Contextual MAB can take dynamic request batch size or input sequences as context, such as linear Thompson [1] or LinUCB [19], which have been successfully applied in online prediction settings like configuration selection [30]. However, their complexity makes them questionable for latency-sensitive dynamic serving environments. We adopt the relatively simple framework ADA-BINGREEDY proposed in [27]. Its bin-level locking is particularly suitable here because it suppresses action oscillation and amortizes real switching costs, whereas simple linear contextual models are less robust to the strongly nonlinear reward surface of speculative serving. A key difference between [27] and our approach is that we develop a request batch mechanism to handle varying request patterns, and we design a **loss function** that explicitly considers the speculative length switching cost.

**Table 2**

Summary of key notations used in Nightjar for speculative length selection.

| **Symbol** | **Description** |
|---|---|
| *System Parameters & Cost Model* | |
| $B, B_{\max}$ | Current and maximum batch size, where $B \in \{1, \dots, B_{\max}\}$. |
| $\gamma, \Gamma_{\max}$ | Current and maximum speculative length (draft tokens). |
| $\delta_{\max}$ | Effective skip length, defined as $\max_{1 \le i \le B} \delta_i$ (max lag in a batch). |
| $C_{\mathrm{switch}}$ | Constant representing the KV cache reconstruction cost in the loss function. |
| *MAB Hierarchical Structure* | |
| $t$ | Global decoding time step index. |
| $j_B$ | Block index for batch size $B$, governing long-term scheduling scales. |
| $b_B$ | Bin index within block $j_B$, controlling exploration probability ($p \propto 1/b_B$). |
| $\tau_B$ | Round counter within bin $b_B$. |
| $H_B$ | Duration of the current block, growing exponentially as $2^{j_B-1}$. |
| *Performance Metrics & Regret Analysis* | |
| $g_{B,\gamma}$ | Goodput (tokens/s) under batch size $B$ and speculative length $\gamma$. |
| $\ell_t(\gamma_t)$ | Observed latency per token at time $t$ when arm $\gamma_t$ is played (only this is observed). |
| $\tilde{\ell}_{B,\gamma}$ | Empirical mean latency, $\frac{1}{N_{B,\gamma}} \sum_{s:\gamma_s=\gamma, B_s=B} \ell_s(\gamma_s)$, used for arm selection. |
| $\mu_{B,\gamma}$ | Mean latency per token for batch size $B$ and arm $\gamma$. |
| $\gamma^*(B)$ | Optimal speculative length for batch size $B$ (minimizes $\mu_{B,\gamma}$). |
| $L_t(\gamma_t)$ | Realized loss at step $t$ with speculative length $\gamma_t$, including latency and switching penalty. |
| $R(T)$ | Cumulative regret (in terms of latency) over horizon $T$. |

As shown in Figure 5, the Nightjar algorithm adaptively selects the speculative length $\gamma$ for each batch under continuous batching by organizing time into blocks and bins to balance exploration and exploitation.

Figure 6 gives a concrete short-trace example. If the observed batch sizes are (3, 4, 4, 2, 4, 4, 4), then only the steps with batch size 4 are counted on the local timeline of $B = 4$, yielding five local rounds. These local rounds are grouped into bins and then blocks; within one bin, the selected $\gamma$ is kept fixed and is updated only when a new bin starts. An epoch is a higher-level logical phase on this same per-batch-size local timeline.

To explicitly account for the switching overhead, we reformulate the maximization of goodput into the minimization of latency per token. Formally, at global time $t$ with batch size $B$, the selected speculative length $\gamma_t$ for an exploitation step is determined by minimizing the effective latency:

**Figure 6:** A concrete example of the hierarchy under continuous batching. The top row shows the global batch-size trace, while the bottom row shows the local timeline for $B = 4$. Orange rounds denote exploration and green rounds denote exploitation.

$$
\gamma_t = \arg\min_{\gamma \in \{0,1,\dots,\Gamma_{\max}\}}\left\{\tilde{\ell}_{B,\gamma} + \mathbb{I}(\gamma_{t-1} = 0 \wedge \gamma > 0) \cdot \frac{C_{\mathrm{switch}}}{\gamma}\right\} \tag{4}
$$

The second term captures the KV cache reconstruction overhead incurred when re-enabling speculative decoding.

Algorithm 1 details the execution flow. To handle the asynchronous nature of continuous batching, Nightjar maintains independent state variables for each batch size $B$, organizing time into a hierarchical structure of *blocks* (indexed by $j_B$) and *bins* (indexed by $b_B$).

**Algorithm 1:** Nightjar algorithm.

```
Input: Max speculative length Γmax, Max batch size Bmax
Initialize: Global time t ← 1
1  for B = 1 to Bmax do
2      // Initialize per-batch hierarchy states
3      jB ← 1, HB ← 1, bB ← 1, τB ← 1
4  for each time step t = 1, 2, … do
5      Receive current batch size B = Bt
6      if τB = 1 then
7          // Bin Start: Select Strategy & Arm
8          Let p = 1/bB
9          Sample u ~ Uniform(0, 1)
10         if u < p then
11             // Exploration: Random Arm
12             γcurr ~ Uniform({0, …, Γmax})
13         else
14             // Exploitation: Best Arm (Lock for Bin)
15             γcurr ← Eq. (4)
16         // Execute the locked arm for this step
17         Play γt ← γcurr
18         Observe and update statistic \tilde{ℓ}_{B,γt}
19         τB ← τB + 1
20         if τB > √HB then
21             // Bin Completed
22             bB ← bB + 1, τB ← 1
23             if bB > √HB then
24                 // Block Completed
25                 jB ← jB + 1, HB ← 2^{jB−1}, bB ← 1
26         t ← t + 1
```

**Initialization and Bin Selection.** For every time step $t$, the algorithm identifies the current batch size $B$. Critical decision-making occurs at the onset of a new bin (when the round counter $\tau_B = 1$). At this step, the algorithm determines the bin type: it is designated as an *exploration* bin with probability $1/b_B$ and as an *exploitation* bin otherwise. This decaying exploration probability encourages more exploration in early stages and gradually shifts toward exploitation as $b_B$ increases.

**Arm Selection and Execution.** If it is an exploration bin, $\gamma$ is sampled uniformly from the available search space to ensure coverage (Lines 10–12). Conversely, in an exploitation bin, the algorithm selects the optimal $\gamma$ by solving Eq. (4) (Lines 13–15). For all subsequent steps within the bin, the system executes this fixed $\gamma$, observes the realized goodput $g_t$, and updates the internal counters. This locking mechanism is essential for bounding the switching cost.

A key feature of Nightjar is its exponential time scaling. A bin concludes when the round counter $\tau_B$ exceeds $\sqrt{H_B}$, and a block concludes when the bin counter $b_B$ exceeds $\sqrt{H_B}$ (Lines 20–25). Upon the completion of a block, the block size is updated via $H_B \leftarrow 2^{j_B-1}$. This exponential growth ensures that as the history length $j_B$ increases, the duration of stable exploitation phases grows significantly, allowing the system to capitalize on refined goodput estimates.

**Prefill Cost Modeling.** The effectiveness of Eq. (4) relies on an accurate estimation of $C_{\mathrm{switch}}$, which represents the KV cache reconstruction latency. This cost is not static; it varies based on the hardware state and the synchronization gap between the draft and target models.

**Table 3**

Measured switching cost ($C_{\mathrm{switch}}$) across varying batch sizes and input lengths for DeepSeek-R1-Distill-Qwen-7B [8], evaluated on an NVIDIA RTX 4090.

| **Input Length** | **Batch Size** | $C_{\mathrm{switch}}$ (ms) |
|---|---|---|
| 128 | 32 | 17.87 |
| 128 | 64 | 28.53 |
| 256 | 32 | 20.65 |
| 256 | 64 | 22.33 |
| 512 | 32 | 24.30 |
| 512 | 64 | 102.03 |

We quantify this overhead using the *effective skip length*, defined as $\delta_{\max} = \max\{\delta_1, \dots, \delta_B\}$, where $\delta_i$ is skip length for request $i$, defined as the number of tokens for which the draft model has not computed KV cache during the disabled speculation phase and must re-prefill when speculation is re-enabled. The algorithm queries an offline-populated lookup table $C_{\mathrm{switch}}(\delta_{\max}, B)$ (Table 3) to obtain the precise cost. To construct this table, we performed offline profiling across a grid of input lengths and geometrically increasing batch sizes (e.g., 2, 4, 8, ...). Specifically, we recorded the prefill time for the standalone target model ($T_{\mathrm{base}}$) and the prefill time with speculative decoding enabled ($T_{\mathrm{SD}}$). The switching cost is derived from the difference $C_{\mathrm{switch}} = T_{\mathrm{SD}} - T_{\mathrm{base}}$. At runtime, unseen $(\delta_{\max}, B)$ pairs are estimated by interpolation over nearby profiled points, and the resulting table is deployment-specific rather than hardware-agnostic. As shown in Table 3, on an RTX 4090 setup, this cost can range from 17.87 ms to over 102.03 ms, making dynamic retrieval essential.

**Overhead.** The arm selection execution time is approximately 1e-5 seconds, while the average generation time per token in the LLM is 0.034 seconds, a difference of nearly 3400 times. This minimal overhead demonstrates the exceptional efficiency of our method, as the cost of dynamic arm selection is negligible compared to the intrinsic latency of token generation.

### 5.3. Theoretical Guarantees for System Stability

While dynamic speculative decoding introduces the risk of system thrashing (i.e., frequent KV cache reconstruction), Nightjar’s hierarchical bin-locking mechanism mathematically bounds this overhead. By restricting strategy switches to bin boundaries, the total number of switches is tightly bounded. As detailed in Appendix A, we formulate the cumulative regret $R(T)$ in terms of the system’s token latency. Theoretical analysis proves that Nightjar achieves a sublinear cumulative regret of $R(T) = \tilde{O}(\sqrt{T})$. This guarantees that the system rapidly converges to the optimal hardware-aware speculative length without suffering from linear performance degradation caused by strategy switching.

## 6. Elastic Memory Management for Model-Based Draft Models

When request load is high, KV cache memory becomes constrained, leading to frequent swaps or request drops. In this setting, the draft model occupies valuable GPU memory, further reducing the space available for the KV cache and worsening system throughput. To address this, we propose a dynamic offloading mechanism for model-based draft models. As illustrated in Figure 7, we offload the draft model weights to the host memory, analogous to LoRA adapter management, thereby reclaiming GPU memory to expand the capacity of the original KV cache. Both KV cache and draft model sizes are measured in bytes for consistency. Let $M_{\mathrm{orig}}$ denote the baseline KV cache memory size (bytes); the expanded memory size is $M_{\mathrm{scale}} = M_{\mathrm{orig}} + S_{\mathrm{draft}}$, where $S_{\mathrm{draft}}$ is the draft model weight memory size (bytes). Equivalently, in block count: $N_{\mathrm{scale}} = N_{\mathrm{orig}} + N_{\mathrm{draft}}$ with $N_{\mathrm{draft}} = \lceil S_{\mathrm{draft}} / B_{\mathrm{block}} \rceil$ and $B_{\mathrm{block}}$ the bytes per KV cache block. Symmetrically, when system load decreases, the KV cache is compressed back to its baseline size, and the draft model weights are reloaded to GPU memory to resume speculative decoding. Both KV cache expansion and contraction are performed asynchronously with respect to ongoing decoding and do not block the generation pipeline.

**Figure 7:** (a) vLLM virtualizes the KV cache but separates model weights and KV cache memory. (b) Nightjar logically unifies them in a shared memory pool, enabling dynamic reallocation.

**Table 4**

Summary of key notations used in Nightjar for elastic memory management.

| **Symbol** | **Description** |
|---|---|
| $M_{\mathrm{orig}}, M_{\mathrm{scale}}$ | Baseline and expanded KV cache memory size (bytes); $M_{\mathrm{scale}} = M_{\mathrm{orig}} + S_{\mathrm{draft}}$. |
| $S_{\mathrm{draft}}$ | Draft model weight memory size (bytes). |
| $B_{\mathrm{block}}$ | Bytes per KV cache block. |
| $N_{\mathrm{orig}}, N_{\mathrm{scale}}, N_{\mathrm{draft}}$ | KV cache capacity in blocks: baseline, expanded, and draft-equivalent ($N_{\mathrm{draft}} = \lceil S_{\mathrm{draft}} / B_{\mathrm{block}} \rceil$). |
| $N_{\mathrm{free}}$ | Number of currently available physical KV cache blocks. |
| $\tau_{\mathrm{low}}$ | Critical scarcity threshold (in blocks) triggering memory expansion. |
| $T_{\mathrm{persist}}$ | Temporal window size for validating low-memory states. |
| $|\mathcal{W}_{\mathrm{wait}}|$ | Cardinality of the request waiting queue. |

### 6.1. Trigger Conditions for Dynamic Adjustment

The system employs an elasticity policy based on real-time KV cache block availability and request queue status. A **KV cache expansion** event is triggered when the following conditions are all met: (1) Speculative decoding is disabled and the draft model weights have been successfully offloaded from GPU memory; (2) The number of available memory blocks, denoted as $N_{\mathrm{free}}$, falls below a critical threshold $\tau_{\mathrm{low}}$ ($N_{\mathrm{free}} < \tau_{\mathrm{low}}$); (3) The low-memory state persists for a continuous window of $T_{\mathrm{persist}}$ scheduling steps.

Conversely, a **KV cache contraction** is initiated to reload the draft model when: (1) The waiting queue is empty ($|\mathcal{W}_{\mathrm{wait}}| = 0$); (2) Sufficient free blocks exist to accommodate both the draft model and a safety buffer ($N_{\mathrm{free}} > N_{\mathrm{draft}} + \tau_{\mathrm{low}}$). In practice, contraction is drain-aware: it does not require the expanded region to be completely drained. It can proceed once reclamation no longer requires moving a large amount of live KV state, and can otherwise be deferred until more blocks become drainable. This hysteresis design ensures that speculative decoding remains disabled during high-load phases (where $N_{\mathrm{free}} < \tau_{\mathrm{low}}$), thereby preventing resource thrashing. In implementation, the reload condition is also required to persist for multiple consecutive steps, so transient low-load fluctuations do not trigger immediate reload. We summarize the key notations and their descriptions in Table 4.

### 6.2. Non-blocking Asynchronous Migration

Once an expansion decision is made, the system first offloads the draft model weights to host memory. During this phase, draft model weights are immediately evicted from GPU memory, while a backup copy remains in host memory. The reclaimed GPU memory is then reassigned to the KV cache pool. Conversely, when contraction is triggered, the system reloads the draft model to GPU memory after the KV cache is shrunk to its original capacity.

Both offloading and reloading are executed using asynchronous CUDA streams with non-blocking Direct Memory Access (DMA). This design enables data transfer to overlap with ongoing computation, ensuring that memory management operations incur negligible impact on the serving latency of the primary model.

### 6.3. Mechanism of KV cache expansion

Upon triggering expansion, the system dynamically reallocates GPU memory. The Model Executor allocates an additional physical memory region of size $S_{\mathrm{draft}}$, which is logically attached to the KV cache pool. Subsequently, the Block Manager updates its internal state: (1) The set of allocatable physical block indices is expanded to include the new range $[K_{\mathrm{boundary}}, K_{\mathrm{total}})$; (2) Reference counters for these newly instantiated blocks are initialized to zero; (3) The new block indices are appended to the free block queue. Crucially, this process does not require relocating existing KV blocks, thereby avoiding large-scale memory copying and minimizing reconfiguration overhead.

### 6.4. KV cache contraction and Logical Remapping

Contraction requires reclaiming the extended memory region while ensuring that active sequences remain uninterrupted. As depicted in Figure 8, the process involves five sequential steps:

**Step 1: Identification of Eviction Candidates.** The system scans the page tables of all active sequences to identify the set of physical blocks $\mathcal{E}_{\mathrm{evict}}$ located in the memory region to be reclaimed (i.e., blocks with ID $\ge K_{\mathrm{boundary}}$). These blocks must be migrated to the preserved memory region $[0, K_{\mathrm{boundary}})$.

**Step 2: Construction of Migration Plan.** The system verifies that the free list contains a sufficient number of slots whose physical block IDs are strictly less than $K_{\mathrm{boundary}}$. A one-to-one mapping $\pi : b_{\mathrm{old}} \to b_{\mathrm{new}}$ is then constructed, assigning each block in $\mathcal{E}_{\mathrm{evict}}$ to an available slot in the preserved region $[0, K_{\mathrm{boundary}})$. This mapping serves as the basis for the subsequent metadata update and data migration phases. Blocks selected for migration are first marked as reserved and removed from the allocator’s free list, preventing new allocations from targeting them. The compaction process then proceeds asynchronously on a separate CUDA stream.

Since decoding accesses KV blocks exclusively through logical mappings, and metadata updates are applied atomically before physical reclamation, ongoing generation is unaffected. Newly arriving requests are allocated only from the preserved region, ensuring safe concurrency between allocation, decoding, and migration.

**Step 3: Metadata Update and Remapping.** For each block requiring migration, the system performs atomic metadata updates: (a) A new physical block object is instantiated, inheriting the token sequence and size of the original; (b) Predecessor pointers are updated, if a predecessor block is also part of the migration set, the pointer is redirected to its new location; otherwise, the original reference is maintained; (c) The logical Block Table is updated to map the sequence to the new physical block IDs; (d) The reference counter for the new block is incremented, and it is marked as allocated. All block table remapping operations are protected by a global allocator-level synchronization barrier, ensuring that no decoding thread observes partially updated mappings. Finally, the old physical block is released, ensuring the logical sequence remains consistent with the physical memory state.

**Step 4: Vectorized Data Migration.** Following the metadata update, the physical data transfer is executed according to the mapping $\pi$. The migration is powered by a custom high-performance kernel (implemented in Triton) utilizing a tile-based parallelization strategy. Each thread block manages the transfer of a complete KV cache block via vectorized load/store instructions. By decoupling memory reclamation from model execution, we avoid potential deadlock scenarios caused by hold-and-wait resource patterns. When contraction is triggered, only a small number of active sequences typically reside in the extended region. As a result, the number of blocks requiring migration is limited. Combined with our Triton-optimized vectorized migration kernel, the overall overhead remains negligible.

**Step 5: Allocator State Finalization.** Post-migration, the block allocator trims its index set, removing IDs $\ge K_{\mathrm{boundary}}$ and clearing associated reference counts, effectively finalizing the contraction.

**Figure 8:** Overview of the KV cache block contraction and logical table remapping process. The system ensures data consistency during physical memory compaction through vectorized data migration.

### 6.5. System Correctness and Consistency Guarantee

While Nightjar optimizes resource allocation through dynamic model offloading and contextual bandit scheduling, it mathematically preserves the strong consistency of speculative decoding. The system guarantees that the final output distribution is strictly equivalent to that of the standalone target model. We ensure this absolute correctness through two key architectural designs:

**State Consistency during Dynamic Switching.** In Nightjar, the scheduling and execution are rigidly synchronized at a step-level granularity. The generation process alternates cleanly between standard autoregressive decoding and speculative decoding. When the MAB planner decides to disable speculative decoding ($\gamma \to 0$) for the next step, the system seamlessly transitions back to the standard autoregressive mode. In this state, the draft model does not generate any speculative tokens, and consequently, no parallel verification is invoked. Because the verification of any preceding speculative step is strictly finalized before the new step commences, there are no leftover unverified tokens. The target model simply generates the next token autoregressively, ensuring mathematical equivalence at every step boundary.

**Transparency and Atomicity of Physical Memory Migration.** The dynamic memory management, including KV cache page table remapping and physical memory migration via Triton kernels, is transparent to the upper execution engine. Crucially, Nightjar structurally isolates these memory operations from the speculative execution phase. Physical memory movements are strictly triggered only when speculative decoding is entirely disabled. Specifically, *KV cache expansion* occurs exclusively when $\gamma = 0$ and the draft model has already been evicted from the GPU memory. Similarly, *KV cache contraction* (reclaiming memory for the draft model) is executed before speculative decoding is re-enabled, while the draft model is still absent from the GPU memory. Because these physical data migrations happen solely during the pure autoregressive generation phase, the target model’s attention mechanism always accesses a secure, uncorrupted, and mathematically consistent historical KV cache. This temporal isolation guarantees that memory compression and movement never interfere with the correctness of the generated outputs.

**Figure 9:** Distribution of input and output lengths across three datasets.

## 7. Experiments

### 7.1. Experiment setup

**Settings.** We select DeepSeek-R1-Distill-Qwen-7B [8] and Vicuna-13B [26] as target models and match them with DeepSeek-R1-DRAFT-Qwen2.5-0.5B [2] and vicuna-68m [9] as draft models respectively. The model pair for the 7B target model is operated on a single RTX 4090 (24GB) GPU, and the model pair for the 13B target model operates on an A100 (40GB) GPU. Nightjar is implemented by extending the vLLM [16]. In our implementation, we set $T_{\mathrm{persist}} = 3$ to avoid reacting to short-term fluctuations.

**Workloads.** To simulate a dynamic user environment, we generate request arrivals using a Poisson distribution. We also selected real-world production traces from the Azure LLM Inference Dataset [4], and chose a segment with dynamic request rates as shown in Figure 11. For online chatting, we utilize datasets from ShareGPT [3], Alpaca [17]. For other tasks, we utilize SpecBench [34], which is composed of 480 randomly selected instances from six widely used databases. For each dataset, we use 480 instances. The input and output length distribution is presented in Figure 9.

**Baselines.** We evaluate the total token throughput (tokens/s) and mean end-to-end latency of Nightjar against baseline methods:

- **Standard Speculative Decoding (SD):** Implemented on top of vLLM, this baseline employs a vanilla chain-style draft generation ($\gamma = 3$), where the draft model generates a sequence of candidate tokens followed by parallel verification from the target model.

- **Vanilla Decoding (w/o SD):** This baseline does not use speculative decoding, where the target model directly generates the response tokens without using the draft model.

- **Dynamic Speculative Decoding (DSD) [24]:** This method utilizes a linear regression model to predict execution latency and estimates the expected acceptance rate based on historical statistics. It dynamically selects the speculative length by computing goodput as the ratio of the expected number of accepted tokens (accepted length +1) to the predicted execution time, and choosing the length that maximizes this value.

- **BanditSpec [13]:** This approach treats the selection of speculative length as a Multi-Armed Bandit problem, leveraging a variant of the Upper Confidence Bound (UCB) algorithm for optimization. However, it does not explicitly incorporate batch size as a contextual feature in its decision-making process.

- **TETRIS [33]:** Given a fixed speculative length (similar to standard SD), TETRIS keeps the draft generation process unchanged but redesigns the verification phase. Within a predefined computational budget, it prioritizes the verification of tokens with the highest predictive entropy across a batch to improve verification efficiency.

Our result is averaged over five independent runs.

**Figure 10:** Method comparison at low request rate and high request rate for 7B model.

## 8. Experiment Results

### 8.1. Static request rate

Nightjar maintains high throughput under different loads by dynamically adjusting its speculation strategy. As shown in Figure 10, in the detailed breakdown by request rate on ShareGPT dataset, under low request rates (Request Rate < 4) where speculative decoding outperforms standard decoding, Nightjar maximizes efficiency by selecting the optimal draft length. Conversely, under high request rates where speculative decoding performs worse than the baseline due to its overhead, Nightjar disables speculation to prevent performance degradation, achieving strong performance across both low- and high-load settings. Note that data for $\gamma = 5$ at 20 QPS is excluded from Figure 10 owing to GPU memory limitations.

**Figure 11:** Request rate trace.

**Figure 12:** Throughput trace for 7B model under dynamic request rate.

**Table 5**

Throughput (tokens/s) comparison for 7B and 13B models.

| **Method** | **7B Alpaca** | **7B ShareGPT** | **7B SpecBench** | **13B Alpaca** | **13B ShareGPT** | **13B SpecBench** |
|---|---|---|---|---|---|---|
| w/o SD | 2072.38 | 3653.61 | 3207.28 | 438.13 | 1290.04 | 673.48 |
| SD | 1920.63 | 3593.36 | 3044.80 | 628.47 | 1689.53 | 964.02 |
| BanditSpec | 1860.74 | 3428.75 | 2631.43 | 679.82 | 1383.81 | 763.15 |
| DSD | 2044.40 | 3614.65 | 2789.51 | 603.32 | 1244.96 | 692.01 |
| TETRIS | 1875.91 | 3597.21 | 2974.14 | 702.65 | 1628.86 | 985.40 |
| Nightjar (ours) | **2102.73** | **3734.23** | **3326.20** | **721.23** | **1729.68** | **1061.82** |

### 8.2. Dynamic request rate

For the 7B model under dynamic request rate (Figure 11), as shown in Figure 12, during low request load periods, Nightjar achieves the highest peak throughput by dynamically selecting the optimal speculative length. Conversely, during high-load phases, it strategically disables speculation and reverts to Vanilla Decoding (w/o SD). This prevents the severe performance degradation that plagues other speculative methods, allowing Nightjar to maintain consistently superior overall throughput across varying request load conditions. DSD’s predictions are less accurate during low request load, leading to throughput degradation, but perform better under high request load, while TETRIS exhibits performance drops under high request load due to its high overhead in large batch size and BanditSpec is not suitable for dynamic batch size.

As summarized in Table 5, Nightjar delivers the best throughput among the compared methods across the six main 7B/13B benchmark settings. Averaged across the six main 7B/13B benchmark settings, our method improves throughput by 27.29% over Vanilla Decoding (w/o SD). Relative to dynamic speculative baselines, it surpasses DSD and BanditSpec by 22.89% and 19.76% on average, respectively. Compared with Standard Speculative Decoding (SD), Nightjar improves throughput by 8.32% on average across the six main 7B/13B benchmark settings and by up to 14.76% on 13B Alpaca.

**Table 6**

Mean end-to-end latency (ms) comparison for 7B and 13B models.

| **Method** | **7B Alpaca** | **7B ShareGPT** | **7B SpecBench** | **13B Alpaca** | **13B ShareGPT** | **13B SpecBench** |
|---|---|---|---|---|---|---|
| w/o SD | 8876.14 | 6938.47 | 7654.05 | 32222.49 | 9350.87 | 23831.74 |
| SD | 11110.68 | 7047.49 | 8567.04 | 24671.40 | 8152.97 | 14912.97 |
| BanditSpec | 12340.83 | 7799.63 | 9288.23 | 29077.32 | 9667.04 | 19294.42 |
| DSD | 9183.21 | 6499.12 | 8301.02 | **21212.44** | 10057.72 | 22361.71 |
| TETRIS | 11734.19 | 7409.62 | 8789.48 | 22133.43 | **8046.25** | 14937.37 |
| Nightjar (ours) | **8868.17** | **6534.76** | **7618.85** | 21525.49 | 8133.92 | **14691.81** |

As shown in Table 6, Nightjar also provides favorable end-to-end latency across the six main 7B/13B benchmark settings, reducing mean latency by 15.16% on average relative to Vanilla Decoding (w/o SD), and by up to 20.18% relative to Standard Speculative Decoding (SD). For the representative 13B cases where Nightjar achieves higher throughput with a small E2E-latency penalty, Appendix F shows that Nightjar improves throughput by serving more requests with larger or more efficient decoding batches, but a subset of requests experiences longer prefill/queueing delay, which slightly raises mean end-to-end latency.

### 8.3. Ablation and Analysis

### 8.3.1. Bandit Methods

We conduct ablation experiments on 7B model. Figure 13 additionally compares epsilon-greedy, context-aware multi-armed bandit methods (with batch size as context), and the ADA-BINGREEDY baseline. Our method consistently achieves optimal performance across different request rate levels. LinUCB assumes linear relationships between rewards and contexts, which don’t hold for LLM speculative serving scenarios. Throughput depends not only on hardware but also on acceptance rates and model types, making linear models unsuitable for this complex scenario.

**Figure 13:** Context-aware bandit method comparison on Alpaca, ShareGPT and SpecBench datasets.

Compared with ADA-BINGREEDY, Nightjar consistently achieves better performance across varying workloads. This improvement highlights the importance of explicitly modeling the switching cost $C_{\mathrm{switch}}$, which is ignored in the original ADA-BINGREEDY formulation.

To better explain how Nightjar’s dynamic speculative length selection improves throughput, we next analyze per-step runtime statistics under a representative fixed-load setting (10 req/s). Unlike the dynamic-trace experiment above, this analysis uses a static offered load and is intended to expose the mechanism behind the observed throughput differences. As shown in Table 7, Nightjar achieves the highest throughput and goodput while also yielding the lowest mean step latency. Its acceptance rate remains competitive with the strongest speculative baselines, which indicates that the gain does not come from an unusually conservative policy that simply disables useful speculation. Instead, Nightjar benefits from selecting a moderate speculative length that preserves acceptance quality while reducing verification overhead, thereby improving effective per-step efficiency.

**Table 7**

ShareGPT medium-load per-step runtime statistics. Throughput is the end-to-end system serving metric reported by the benchmark. Goodput is computed as the average per-step committed-token throughput rather than from the ratio of the separately reported mean committed tokens/step and mean step latency. “Committed tokens/step” averages the committed token count over decode steps, and “Step latency” averages per-step decode latency.

| **Method** | **Throughput** | **Goodput** | **Acceptance rate** | **Mean $\gamma$** | **Committed/step** | **Step latency (ms)** |
|---|---|---|---|---|---|---|
| SD | 1623.3 | 487.4 | 0.656 | 3.00 | 26.0 | 61.12 |
| DSD | 1641.1 | 679.9 | 0.528 | 1.64 | 25.3 | 39.21 |
| BanditSpec | 1675.2 | 746.0 | **0.690** | 2.52 | 30.9 | 45.32 |
| TETRIS | 1660.5 | 686.9 | 0.625 | 3.00 | **35.5** | 52.13 |
| Nightjar | **1729.8** | **784.2** | 0.667 | 2.43 | 28.0 | **37.18** |

Throughput and goodput are reported in tokens/s.

### 8.3.2. Efficacy of Dynamic Model Offloading

**Figure 14:** Performance comparison of Nightjar and Nightjar (w/o offload).

For the 7B model, the impact of our dynamic loading and offloading mechanism is assessed by comparing Nightjar with Nightjar (w/o offload). Results in Figure 14 demonstrate that offloading becomes increasingly beneficial as the system enters the compute-bound regime at high request rates, reaching a peak throughput of 6315.9 tokens/s at 35 req/s, a substantial improvement over the 5982.6 tokens/s achieved by Nightjar (w/o offload).

In addition to throughput gains, offloading also improves the average time-to-first-token (TTFT) by 47.2% (Figure 14). This reduction is mainly attributed to the expanded KV cache capacity after releasing the draft model weights, which allows the scheduler to admit more requests without triggering memory pressure or swap operations. As a result, prefill execution can start earlier, reducing queuing delay and improving first-token latency under high load. These results confirm that freeing GPU memory by offloading draft models effectively expands the KV cache capacity for the target model, translating not only to higher service concurrency but also to improved responsiveness.

**Table 8**

Controlled fairness ablation under the same hardware budget.

Tok/s / Mean E2E (ms)

| **Method** | **1 req/s** | **5 req/s** | **10 req/s** |
|---|---|---|---|
| **ShareGPT** | | | |
| SD | 247.63 / 3111.65 | 1179.26 / 4501.51 | 1902.96 / 7845.07 |
| DSD | 247.49 / 3217.29 | 1168.51 / 4575.76 | 2158.25 / 7733.15 |
| BanditSpec | 246.99 / 3295.07 | 1167.04 / 5294.95 | 1905.25 / 12257.89 |
| TETRIS | 246.83 / 4327.34 | 1152.00 / 6683.42 | 2027.79 / 10609.52 |
| Nightjar (w/o offload) | 247.96 / 3088.74 | 1182.37 / 4478.93 | 2161.42 / 7492.16 |
| Nightjar | **248.21 / 3061.28** | **1184.12 / 4459.35** | **2164.88 / 7428.54** |
| **Alpaca** | | | |
| SD | 47.97 / 3020.38 | 229.35 / 3915.60 | 429.08 / 5334.04 |
| DSD | 47.88 / 3180.50 | 229.16 / 4084.76 | 424.34 / 5521.23 |
| BanditSpec | 47.92 / 3288.30 | 223.05 / 4900.58 | 400.09 / 8154.61 |
| TETRIS | 47.83 / 4080.08 | 225.12 / 5642.79 | 406.93 / 8287.42 |
| Nightjar (w/o offload) | 48.08 / 2994.83 | 229.92 / 3890.71 | 431.15 / 5288.63 |
| Nightjar | **48.22 / 2938.44** | **230.41 / 3846.92** | **433.76 / 5204.57** |
| **SpecBench** | | | |
| SD | 273.41 / 3284.93 | 1305.68 / 5001.60 | 2376.60 / 7839.67 |
| DSD | 273.22 / 3365.63 | 1289.38 / 5008.76 | 2333.93 / 9161.06 |
| BanditSpec | 273.12 / 3393.12 | 1282.55 / 6082.61 | 1952.63 / 15864.94 |
| TETRIS | 272.41 / 4508.26 | 1270.44 / 7310.77 | 2082.02 / 14016.29 |
| Nightjar (w/o offload) | 273.76 / 3206.41 | 1308.91 / 4971.85 | 2391.64 / 7794.58 |
| Nightjar | **274.08 / 3188.72** | **1312.44 / 4926.14** | **2408.73 / 7718.36** |

Table 8 compares Nightjar with and without elastic offloading under the same hardware budget. Across ShareGPT, Alpaca, and SpecBench, *Nightjar (w/o offload)* consistently stays ahead of the strongest static-memory baseline, showing that adaptive control alone already brings stable gains. Enabling offload further improves throughput and latency in most settings, indicating that elastic memory management provides an additional system-level benefit on top of the control policy.

To better explain the benefit of dynamic offloading, we further examine the burst-spike stress trace from the perspective of speculation disabling, offload/reload events, and memory adaptation. The trace shows that, under high request pressure, Nightjar disables speculative decoding and coordinates this transition with elastic memory management: it offloads the draft model when needed, expands the KV-cache budget, and admits more requests for concurrent processing. This elastic memory management helps Nightjar process the burst faster than static-memory baselines by allowing the system to serve more requests during the high-load phase. Detailed timelines are provided in Appendix C.

### 8.3.3. Compare with different speculative length

As shown in Figure 15, when compared against the best-performing fixed speculative lengths (such as $\gamma = 2$ or $\gamma = 4$ at their peak efficiency) for 13B model, Nightjar consistently maintains a 1% to 16% performance advantage. This demonstrates exceptional robustness, as Nightjar never falls behind the optimal static configuration.

**Table 9**

Added 128K-context performance experiment on Llama-3.1-8B with draft model Llama-3.2-1B using two L20 48GB GPUs (TP=2), with 122880-token inputs and 16-token outputs. “#Prompts” denotes the number of simultaneously injected long-context prompts.

| **#Prompts (simultaneous)** | **Variant** | **Throughput** | **Mean TTFT** | **P99 E2E** | **Mean E2E** |
|---|---|---|---|---|---|
| 2 | Nightjar w/ offload | 2969.78 | 60219.14 | 82737.98 | 82666.96 |
| | Nightjar (w/o offload) | 2788.81 | 60269.17 | 88106.86 | 88035.75 |
| 8 | Nightjar w/ offload | 2538.15 | 216403.01 | 387078.10 | 255369.77 |
| | Nightjar (w/o offload) | 2327.35 | 217154.55 | 388760.71 | 259706.70 |
| 16 | Nightjar w/ offload | 2596.50 | 379297.19 | 723068.78 | 469455.77 |
| | Nightjar (w/o offload) | 2516.59 | 414642.20 | 780591.13 | 462159.05 |

Throughput is reported in tokens/s; TTFT and E2E are reported in ms.

**Figure 15:** Throughput comparison for static request rate on SpecBench dataset. Comparison among different speculative length $\gamma$ for 13B model.

### 8.3.4. Scalability Analysis on Multi-GPU Settings

**Figure 16:** Performance comparison of 30B model.

In this experiment, we deploy a 30B-scale model across two NVIDIA L20 (48GB) GPUs using tensor parallelism. Specifically, we use Qwen2.5-32B-Instruct as the target model and Qwen2.5-0.5B-Instruct as the draft model. As shown in Figure 16, by comparing Nightjar against other baselines, we observe that Nightjar maintains its performance advantage even when scaling to larger models distributed across multiple GPUs. Compared with strong adaptive baselines, Nightjar improves throughput by 20.7% and 24.0% over DSD and BanditSpec on Alpaca, 5.7% and 5.6% on ShareGPT, and 8.9% and 5.8% on SpecBench, respectively. It also consistently outperforms all fixed speculative lengths and Vanilla Decoding (w/o SD), showing that Nightjar can still effectively adapt speculative decoding decisions under the larger memory and multi-GPU execution setting. These results confirm that the proposed design generalizes well beyond single-node settings and remains effective for serving large models in distributed environments.

### 8.3.5. Long-Context Evaluation

We further evaluate Nightjar in a KV-dominant long-context setting. As shown in Table 9, the offload variant consistently improves throughput over the non-offload variant at 128K context. It also reduces mean E2E latency at 2 and 8 simultaneous prompts. At 16 prompts, throughput still improves, but mean E2E latency no longer decreases. These results indicate that, in the 128K setting, elastic offloading helps relieve KV-cache pressure, although the end-to-end latency benefit becomes limited at higher concurrency. Detailed memory-adaptation statistics are provided in Appendix D.

### 8.3.6. Overhead of Elastic Memory Operations

**Table 10**

Overhead of elastic memory operations for 30B model on 2 L20 GPUs.

| **Operation** | **Latency** |
|---|---|
| KV cache block expansion | 143.9 ms |
| KV cache block contraction (Triton-accelerated) | 11.9 ms |
| Draft Model Reload Dispatch (CPU Overhead) | 21.9 $\mu$s |

As shown in Table 10, we further quantified the overhead of these dynamic adjustments to ensure they do not disrupt real-time serving for 30B model on 2 L20 GPUs. The KV cache expansion process completes in 143.9 ms, which is acceptable because it is triggered only after sustained memory pressure and is used to reclaim draft-model memory for the KV cache during high-load phases. Conversely, KV cache contraction, accelerated by our custom Triton kernel, completes in just 11.9 ms, enabling efficient draft-model reload when the system transitions back to low-load states. The reported 21.9 $\mu$s cost is the CPU dispatch overhead for issuing an asynchronous reload. The PCIe transfer proceeds in the background, and the system continues serving requests with speculation disabled until the draft model is ready. We provide a more detailed discussion of transfer time under different bandwidth conditions in Appendix E.

### 8.3.7. Sensitivity to Trigger Thresholds

We further evaluate the sensitivity of system performance to the free KV cache threshold $\tau_{\mathrm{low}}$, which serves as a key control parameter in the memory elasticity mechanism. Figure 17 illustrates that the system reaches an optimal throughput plateau of approximately 6110 tok/s at a 10% free cache threshold, which significantly exceeds the fixed baseline performance of 5768.12 tok/s. This result indicates that a 10% buffer provides the ideal balance between sustaining speculative decoding and preventing memory exhaustion, ensuring robust QoS under high request load.

**Figure 17:** Performance comparison across different thresholds.

### 8.3.8. Sensitivity to the Persistence Window

**Table 11**

Sensitivity of Nightjar to the persistence window $T_{persist}$.

| $T_{persist}$ | Throughput (tokens/s) | Mean E2E Latency (ms) | Offload Count |
|---|---|---|---|
| 1 | 1416.50 | 8419.28 | 5 |
| 2 | 1615.59 | 8119.68 | 2 |
| 3 | 1692.48 | 7620.77 | 1 |
| 5 | 1642.87 | 7958.10 | 1 |
| 8 | 1567.59 | 8729.64 | 1 |

Table 11 shows how the persistence window affects switching behavior. When $T_{\mathrm{persist}}$ is too small, the system reacts quickly but performs more offload/reload operations; when it is too large, the system responds more slowly to sustained memory pressure. $T_{\mathrm{persist}} = 3$ gives the best result in our setting, with the highest throughput (1692.48 tokens/s), the lowest mean E2E latency (7620.77 ms), and only one offload. We therefore use $T_{\mathrm{persist}} = 3$ as the default setting.

## 9. Related Work

### 9.1. Speculative Decoding in LLM Serving

While various approaches have sought to optimize speculative decoding, they often fail to address the dynamic and unpredictable nature of real-world LLM serving loads. Initial efforts focused on single-request optimization [32, 38, 39, 6, 14] or static offline batches [31, 13], employing predictive algorithms [38] or confidence-based methods [15, 32, 33], but their static policies cannot handle the changing request rates in real-world environments. More recent works have explored dynamic speculation length adjustment in serving systems [31, 24, 15, 22], yet they exhibit significant limitations. For instance, SpecServe [15] and TETRIS [33] rely on draft confidence scores, but this can lead to poor performance with large batch sizes and still requires generating at least one token. DSD [24] optimizes length via linear goodput modeling, but its reliance on past average acceptance rates introduces a critical vulnerability. Because these methods depend on historical speculative observations, disabling speculation also stops the collection of fresh acceptance statistics, which can make later reactivation less reliable. Our exploration-exploitation approach is designed to mitigate this risk. Although BanditSpec [13] introduces a Multi-Armed Bandit paradigm, it is constrained by its static design, which is incompatible with the continuous batching [16] of modern serving systems. In addition, current methods usually ignore the “switching cost” incurred when re-enabling speculative decoding from a length of 0, which is the overhead of KV cache reconstruction for the draft model.

### 9.2. Unified Memory Management for Weights and KV cache in LLM Serving

Oneiros [20] targets multi-model deployment by introducing a dynamic memory remapping engine that redirects GPU memory reserved for model parameters to the KV cache. Unlike Nightjar, which completely offloads draft model weights when they are not in use, Oneiros operates on active models. By performing remapping at layer granularity, it enables models to remain in a serving state while utilizing asynchronous transfers to fetch required parameters in real-time before execution. eLLM [35] focuses on intra-model efficiency, enabling the KV cache and activation tensors to borrow space from a shared physical memory pool, effectively breaking the traditional isolation between these resources. FineServe [5] provides a unified management framework for both weights and KV cache across multiple models, specifically addressing the challenges of serving models with heterogeneous quantization precisions. These works primarily optimize memory sharing among continuously active models or tensors. In contrast, Nightjar is designed specifically for speculative decoding, where draft model residency and KV cache capacity compete for GPU memory across decoding modes. By offloading the draft model during non-speculative phases, Nightjar enlarges the KV cache block pool under high load, enabling higher achievable concurrency rather than merely redistributing memory among active components. Nightjar is complementary to recent hardware-software co-design efforts for efficient LLM inference [23], while our contribution focuses on serving-time speculative control and memory adaptation under dynamic workloads. Related system-level work also includes Teegraph [11] and Subtraction of Hyperledger Fabric [10], which likewise emphasize practical system design under resource constraints.

## 10. Conclusion and Future Work

In this paper, we presented *Nightjar*, a dynamic adaptive framework for speculative decoding in real-world LLM serving. We show that speculative decoding is not universally beneficial: while it improves performance under low load, its verification overhead and draft model memory footprint can degrade efficiency under high load. Nightjar addresses this by jointly optimizing speculative length selection and GPU memory allocation, dynamically disabling speculation and offloading the draft model to expand KV cache capacity when necessary. A current limitation is that the switching-cost estimates are obtained from offline profiling and queried through a deployment-specific lookup table. Future work will focus on online calibration for new hardware environments and on extending Nightjar to multi-GPU and distributed serving. Overall, our results highlight the importance of coordinating speculative policies with memory resource management under dynamic workloads.

## A. Appendix A: Detailed Theoretical Analysis of Regret Bound

In this appendix, we provide the complete derivation of the regret bound for the Nightjar algorithm. We demonstrate that the hierarchical bin-based structure effectively controls the switching cost, ensuring sublinear regret. Our objective is to minimize the cumulative latency per token. A key aspect of our formulation is the specific structure of the loss function, which penalizes strategy switches inversely proportional to the speculative length.

### A.1. Assumptions

We analyze the regret under the standard stochastic setting. For each batch size $B$, and each arm $\gamma \in \{0, \dots, \Gamma_{\max}\}$, the per-step latency $\ell_t(\gamma)$ is drawn i.i.d. from a stationary distribution with mean $\mu_{B,\gamma}$ whenever $B_t = B$. We assume bounded losses: $\ell_t(\gamma) \in [0, \ell_{\max}]$. The switching-cost lookup table provides a uniform upper bound $C_{\mathrm{switch}}(\delta_{\max,t}, B_t) \le C_{\max}$ for all feasible $(\delta_{\max,t}, B_t)$.

### A.2. Regret Decomposition

Recall the loss

$$
L_t(\gamma_t) = \ell_t(\gamma_t) + \mathbb{I}(\gamma_{t-1} = 0 \wedge \gamma_t > 0) \cdot \frac{C_{\mathrm{switch}}(\delta_{\max,t}, B_t)}{\gamma_t}. \tag{5}
$$

The benchmark is the best fixed arm per batch size: $\gamma^*(B) = \arg\min_\gamma \mu_{B,\gamma}$. Thus the cumulative regret is

$$
\begin{aligned}
R(T) &= \sum_{t=1}^{T}\left(\ell_t(\gamma_t) - \ell_t(\gamma^*(B_t))\right) + \sum_{t=1}^{T}\mathbb{I}(\mathrm{switch}_t)\cdot\frac{C_{\mathrm{switch}}(\delta_{\max,t}, B_t)}{\gamma_t} \\
&\triangleq R_{\mathrm{perf}}(T) + R_{\mathrm{switch}}(T).
\end{aligned} \tag{6}
$$

### A.3. Bounding the Switching Regret

Since any valid switch implies $\gamma_t \ge 1$ and the switching cost is bounded by $C_{\mathrm{switch}}(\delta_{\max,t}, B_t) \le C_{\max}$, it follows that:

$$
\frac{C_{\mathrm{switch}}(\delta_{\max,t}, B_t)}{\gamma_t} \le C_{\max}. \tag{7}
$$

By bin locking, a switch can only occur at bin boundaries. Let $T_B = \sum_{t=1}^{T}\mathbb{I}(B_t = B)$ be the number of steps with batch size $B$. The Nightjar schedule for each $B$ partitions its own timeline into blocks of length $H_B = 2^{j_B-1}$, each containing $\Theta(\sqrt{H_B})$ bins. Hence the number of bins (and thus switches) on the $B$-timeline is $O(\sqrt{T_B})$. Summing over all batch sizes yields

$$
S_T \le \sum_{B=1}^{B_{\max}} O(\sqrt{T_B}) \le O(\sqrt{B_{\max} T}), \tag{8}
$$

$$
R_{\mathrm{switch}}(T) \le C_{\max} S_T = \tilde{O}(\sqrt{T}). \tag{9}
$$

treating $B_{\max}$ as a constant.

### A.4. Bounding the Performance Regret

Within each $B$-timeline, Nightjar follows the ADA-BINGREEDY schedule: in bin $b_B$ it explores with probability $p_{b_B} = 1/b_B$, otherwise exploits using the empirically best arm. In a block with $K_B = \Theta(\sqrt{H_B})$ bins, the expected number of exploration bins is $\sum_{b_B=1}^{K_B}\frac{1}{b_B} = O(\log K_B)$. Each bin lasts $\Theta(\sqrt{H_B})$ steps and incurs per-step regret at most $\ell_{\max}$, so the exploration regret per block is $O(\ell_{\max}\sqrt{H_B}\log H_B)$. Summing over geometrically increasing blocks up to horizon $T_B$ gives $R_{\mathrm{explore}}^{(B)}(T_B) = \tilde{O}(\sqrt{T_B})$.

For exploitation bins, since $\ell_t(\gamma) \in [0, \ell_{\max}]$ and samples are i.i.d. with mean $\mu_{B,\gamma}$, Hoeffding’s inequality implies that the probability of choosing a suboptimal arm decays exponentially with the number of samples. Following the analysis of ADA-BINGREEDY [27], the exploitation regret is dominated by the exploration term, yielding $R_{\mathrm{perf}}^{(B)}(T_B) = \tilde{O}(\sqrt{T_B})$. Summing over $B$ and using $\sum_B \sqrt{T_B} \le \sqrt{B_{\max} T}$, we obtain $R_{\mathrm{perf}}(T) = \tilde{O}(\sqrt{T})$.

### A.5. Conclusion

Combining $R_{\mathrm{switch}}(T) = \tilde{O}(\sqrt{T})$ and $R_{\mathrm{perf}}(T) = \tilde{O}(\sqrt{T})$ completes the proof:

$$
R(T) = \tilde{O}(\sqrt{T}). \tag{10}
$$

## B. Appendix B: Model-Free Drafting Control

Table 12 shows that Nightjar’s adaptive speculative-length selection also generalizes to a model-free draft setting. In this control experiment there is no neural draft model and thus no draft-model offload/reload mechanism, so the gain comes only from adaptive speculative-length selection.

**Table 12**

Lightweight control experiment for model-free N-gram drafting on ShareGPT using DeepSeek-R1-Distill-Qwen-7B.

| Req/s | Nightjar with N-gram ($\gamma_{\max} = 5$) Throughput | Latency | Fixed N-gram ($\gamma = 1$) Throughput | Latency | Fixed N-gram ($\gamma = 3$) Throughput | Latency | Fixed N-gram ($\gamma = 5$) Throughput | Latency | Vanilla Decoding (w/o SD) Throughput | Latency |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 359.26 | 3352.75 | 347.90 | 3482.04 | 194.19 | 3386.52 | 194.29 | 3438.75 | 194.69 | 3422.72 |
| 3 | 380.46 | 3770.04 | 374.79 | 3804.87 | 375.46 | 3805.02 | 374.77 | 3825.88 | 366.29 | 3751.15 |
| 5 | 461.92 | 3984.00 | 449.91 | 4081.49 | 451.55 | 4078.01 | 454.25 | 4006.54 | 446.07 | 4045.15 |

## C. Appendix C: Bursty Stress-Test Details

Figure 18 further shows when speculation is disabled during the burst-spike trace. With elastic memory management, speculation is disabled only after the Memory Manager has already attempted adaptation; in the corresponding static-memory baseline, disabled intervals appear earlier and persist for more steps. This confirms that Nightjar does not keep speculation enabled unconditionally, but delays and shortens disabled intervals through elastic memory management. Tables 13 and 14 further confirm that bursty arrivals can trigger real memory adaptation and nonzero KV migration, but the migration stage remains bounded relative to end-to-end request latency. Even in the burst-spike trace, where 292 KV blocks are moved and 49 sequences are affected, the recorded KV-migration stage is 12.15 ms.

**Figure 18:** Burst-spike stress-test timeline showing when speculation is disabled. Nightjar delays entry into the disabled state compared with the static-memory baseline.

**Table 13**

Stress-test comparison under three workload traces: Burst spike (mostly moderate load with short sharp bursts), High/low oscillation (alternating sustained high-load and low-load phases), and Synchronized multi-peak (multiple request streams peaking at similar times).

| Trace | Variant | Total throughput (tokens/s) | Mean E2E (ms) | P99 E2E (ms) |
|---|---|---|---|---|
| Burst spike | Nightjar | 1934.54 | 12287.56 | 16146.50 |
| | Nightjar (w/o offload) | 1793.88 | 12294.09 | 17238.36 |
| High/low oscillation | Nightjar | 1394.27 | 6479.80 | 10147.85 |
| | Nightjar (w/o offload) | 1259.86 | 7567.89 | 11007.64 |
| Synchronized multi-peak | Nightjar | 724.47 | 6537.22 | 9690.76 |
| | Nightjar (w/o offload) | 707.28 | 8537.36 | 12829.96 |

**Table 14**

Memory adaptation and KV-migration timing in the stress traces.

| Trace | Adapt. cycles | KV mig. events | Moved blocks | Affected seqs | KV mig. ms | Expand / contract ms |
|---|---|---|---|---|---|---|
| Burst spike | 1 | 1 | 292 | 49 | 12.15 | 88.95 / 306.00 |
| High/low oscillation | 1 | 1 | 57 | 42 | 2.48 | 10.01 / 32.70 |
| Synchronized multi-peak | 3 | 3 | 0 | 0 | 3.02 / 2.84 / 0.90 | 13.70 / 9.86; 9.88 / 9.98; 5.08 / 3.26 |

## D. Appendix D: Long-Context Memory Adaptation Details

**Table 15**

Memory-adaptation evidence from the 128K-context traces, with measured KV-cache expansion/contraction counts and elapsed times.

| **#Prompts** | **Variant** | **KV expand count / time** | **KV contract count / time** |
|---|---|---|---|
| 2 | Nightjar w/ offload | 1 / 553.51 ms | 1 / 659.87 ms |
| 8 | Nightjar w/ offload | 1 / 571.87 ms | 1 / 844.28 ms |
| 16 | Nightjar w/ offload | 1 / 574.95 ms | 1 / 890.05 ms |

The results in Table 15 show that Nightjar’s elastic memory management remains effective in a KV-dominant long-context setting. Across all three runs, the system completes one expansion and one contraction cycle, and the contraction stage remains bounded. This indicates that longer contexts increase KV pressure and can delay draft-model reload, but in the evaluated traces they do not necessarily force large KV migration during contraction.

## E. Appendix E: PCIe Transfer Sensitivity

Table 16 makes the transfer-level assumption explicit using the measured BF16 weight payload of the 0.5B draft model, 942.511 MiB (approximately 0.92 GiB). The 21.9 $\mu$s number in the main text is only the CPU-side dispatch overhead; the transfers themselves can take tens to hundreds of milliseconds depending on PCIe bandwidth and concurrency. For example, the single-transfer completion time at 23 GiB/s is 40.02 ms, while 8 concurrent transfers increase it to 320.15 ms, and the same 8-transfer case reaches 613.61 ms at 12 GiB/s. This is why Nightjar treats reload as a background transfer rather than something that blocks request execution.

**Table 16**

Background completion time for draft-model offload/reload under different effective PCIe bandwidths. We use a 942.511 MiB BF16 0.5B draft model; the reported value is the wall-clock time until all concurrent transfers finish, not the CPU-side dispatch overhead.

| Transfer concurrency | Total transferred data | 12 GiB/s | 16 GiB/s | 23 GiB/s | 32 GiB/s | 64 GiB/s |
|---|---|---|---|---|---|---|
| 1 | 0.92 GiB | 76.70 ms | 57.53 ms | 40.02 ms | 28.76 ms | 14.38 ms |
| 2 | 1.84 GiB | 153.40 ms | 115.05 ms | 80.04 ms | 57.53 ms | 28.76 ms |
| 4 | 3.68 GiB | 306.80 ms | 230.10 ms | 160.07 ms | 115.05 ms | 57.53 ms |
| 8 | 7.36 GiB | 613.61 ms | 460.21 ms | 320.15 ms | 230.10 ms | 115.05 ms |

## F. Appendix F: 13B Latency-Breakdown Case Study

Table 17 shows that the small end-to-end latency penalty mainly comes from front-end waiting time rather than slower per-token decoding. The TPOT values are nearly identical across the compared methods. In other words, on Vicuna-13B the throughput gain mainly comes from serving more requests with larger or more efficient decoding batches, which can leave some requests waiting longer in the queue and therefore increases TTFT slightly.

**Table 17**

Latency breakdown on Vicuna-13B for the representative cases where Nightjar trades a small latency increase for higher throughput.

| Dataset | Method | Throughput (tokens/s) | Mean TTFT (ms) | Mean TPOT (ms) | Mean E2E latency (ms) |
|---|---|---|---|---|---|
| | DSD | 603.32 | 248.59 | 49.23 | **21212.44** |
| Alpaca | TETRIS | 702.65 | 538.02 | 61.18 | 22133.43 |
| | Nightjar | **721.23** | 371.29 | 50.04 | 21525.49 |
| | DSD | 1244.96 | 2913.21 | 52.05 | 10057.72 |
| ShareGPT | TETRIS | 1628.86 | 1658.82 | 55.67 | **8046.25** |
| | Nightjar | **1729.68** | 2113.21 | 55.65 | 8133.92 |

## G. Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the authors used Gemini in order to polish the manuscript. After using this tool/service, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article.

## CRediT authorship contribution statement

**Rui Li:** Conceptualization, Methodology, Data curation, Writing - original draft, Writing - review & editing. **Zhaoning Zhang:** Supervision. **Libo Zhang:** Visualization, Investigation. **Huaimin Wang:** Project administration. **Xiang Fu:** Funding acquisition. **Zhiquan Lai:** Writing - review & editing.

## References

- [1] Agrawal, S., Goyal, N., 2013. Thompson sampling for contextual bandits with linear payoffs, in: International conference on machine learning, PMLR. pp. 127–135.

- [2] Alamios, 2024. Deepseek-r1-draft-qwen2.5-0.5b. https://huggingface.co/alamios/DeepSeek-R1-DRAFT-Qwen2.5-0.5B. Accessed: 2025-10-30.

- [3] anon8231489123, 2023. Sharegpt. https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered. Accessed: 2025-11-20.

- [4] Azure, M., 2023. Azure public dataset. https://github.com/Azure/AzurePublicDataset. Accessed: 2025-11-20.

- [5] Bin, K., Choi, S., Son, J., Choi, J., Bae, D., Baek, D., Moon, K., Jang, M., Lee, H., 2025. Fineserve: Precision-aware kv slab and two-level scheduling for heterogeneous precision llm serving. arXiv preprint arXiv:2509.06261 .

- [6] Brown, O., Wang, Z., Do, A., Mathew, N., Yu, C., 2024. Dynamic depth decoding: Faster speculative decoding for llms. arXiv preprint arXiv:2409.00142 .

- [7] Chitty-Venkata, K.T., Mittal, S., Emani, M., Vishwanath, V., Somani, A.K., 2023. A survey of techniques for optimizing transformer inference. Journal of Systems Architecture 144, 102990.

- [8] DeepSeek, 2024. Deepseek-r1-distill-qwen-7b. https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B. Accessed: 2025-11-20.

- [9] double7, . vicuna-68m. Hugging Face Model Hub. URL: https://huggingface.co/double7/vicuna-68m. accessed: 2025-11-14.

- [10] Fu, X., Ma, H., Ding, B., Wang, H., Shi, P., 2024. Subtraction of hyperledger fabric: A blockchain-based lightweight storage mechanism for digital evidences. J. Syst. Archit. 153, 103182.

- [11] Fu, X., Wang, H., Shi, P., Ma, X., Zhang, X., 2022. Teegraph: trusted execution environment and directed acyclic graph-based consensus algorithm for iot blockchains. Sci. China Inf. Sci. 65.

- [12] Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., Zhu, Q., Ma, S., Wang, P., Bi, X., et al., 2025. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948 .

- [13] Hou, Y., Zhang, F., Du, C., Zhang, X., Pan, J., Pang, T., Du, C., Tan, V.Y., Yang, Z., 2025. Banditspec: Adaptive speculative decoding via bandit algorithms. arXiv preprint arXiv:2505.15141 .

- [14] Huang, K., Guo, X., Wang, M., 2024. Specdec++: Boosting speculative decoding via adaptive candidate lengths. arXiv preprint arXiv:2405.19715 .

- [15] Huang, K., Wu, H., Shi, Z., Zou, H., Yu, M., Shi, Q., 2025. Specserve: Efficient and slo-aware large language model serving with adaptive speculative decoding. arXiv preprint arXiv:2503.05096 .

- [16] Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C.H., Gonzalez, J., Zhang, H., Stoica, I., 2023. Efficient memory management for large language model serving with pagedattention, in: Proceedings of the 29th symposium on operating systems principles, pp. 611–626.

- [17] Lab, T., 2023. Alpaca dataset. https://huggingface.co/datasets/tatsu-lab/alpaca. Accessed: 2025-10-15.

- [18] Leviathan, Y., Kalman, M., Matias, Y., 2023. Fast inference from transformers via speculative decoding, in: International Conference on Machine Learning, PMLR. pp. 19274–19286.

- [19] Li, L., Chu, W., Langford, J., Schapire, R.E., 2010. A contextual-bandit approach to personalized news article recommendation, in: Proceedings of the 19th international conference on World wide web, pp. 661–670.

- [20] Li, R., Pal, S., Pullu, V.N., Sinha, P., Ryoo, J., John, L.K., Yadwadkar, N.J., 2025a. Oneiros: Kv cache optimization through parameter remapping for multi-tenant llm serving, in: Proceedings of the 2025 ACM Symposium on Cloud Computing, pp. 88–101.

- [21] Li, Y., Wei, F., Zhang, C., Zhang, H., 2024. Eagle-2: Faster inference of language models with dynamic draft trees. arXiv preprint arXiv:2406.16858 .

- [22] Li, Z., Chen, Z., Delacourt, R., Oliaro, G., Wang, Z., Chen, Q., Lin, S., Yang, A., Zhang, Z., Chen, Z., et al., 2025b. Adaserve: Slo-customized llm serving with fine-grained speculative decoding. arXiv e-prints , arXiv–2501.

- [23] Liu, B., Zou, Z., Yan, X., Kang, X., Chen, X., Hu, B., Lin, J., Du, H., Yang, J., Si, X., et al., 2026. A 51.6 $\mu$j/token subspace-rotation-based dual-quantized large-language-model accelerator with fused scale-activation int datapath and rearranged bit-slice lut computation, in: 2026 IEEE International Solid-State Circuits Conference (ISSCC), IEEE. pp. 536–538.

- [24] Liu, X., Daniel, C., Hu, L., Kwon, W., Li, Z., Mo, X., Cheung, A., Deng, Z., Stoica, I., Zhang, H., 2024. Optimizing speculative decoding for serving large language models using goodput. arXiv preprint arXiv:2406.14066 .

- [25] Liu, X., Yu, J., Park, J., Stoica, I., Cheung, A., 2025. Speculative decoding: Performance or illusion? arXiv preprint arXiv:2601.11580 .

- [26] lmsys, . vicuna-13b-v1.5. Hugging Face Model Hub. URL: https://huggingface.co/lmsys/vicuna-13b-v1.5. accessed: 2025-11-14.

- [27] Luo, H., Wei, C.Y., Agarwal, A., Langford, J., 2018. Efficient contextual bandits in non-stationary worlds, in: Conference On Learning Theory, PMLR. pp. 1739–1776.

- [28] Pope, R., Douglas, S., Chowdhery, A., Devlin, J., Bradbury, J., Heek, J., Xiao, K., Agrawal, S., Dean, J., 2023. Efficiently scaling transformer inference. Proceedings of machine learning and systems 5, 606–624.

- [29] Sadhukhan, R., Chen, J., Chen, Z., Tiwari, V., Lai, R., Shi, J., Yen, I.E.H., May, A., Chen, T., Chen, B., 2024. Magicdec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. arXiv preprint arXiv:2408.11049 .

- [30] Stolcke, A., Raju, A., Vaz, C., He, D., Ravichandran, V., Trinh, V.A., et al., 2023. Adaptive endpointing with deep contextual multi-armed bandits, in: ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), IEEE. pp. 1–5.

- [31] Su, Q., Giannoula, C., Pekhimenko, G., 2023. The synergy of speculative decoding and batching in serving large language models. arXiv preprint arXiv:2310.18813 .

- [32] Wang, J., Su, Y., Li, J., Xia, Q., Ye, Z., Duan, X., Wang, Z., Zhang, M., 2025. Opt-tree: Speculative decoding with adaptive draft tree structure. Transactions of the Association for Computational Linguistics 13, 188–199.

- [33] Wu, Z., Zhou, Z., Verma, A., Prakash, A., Rus, D., Low, B.K.H., 2025. Tetris: Optimal draft token selection for batch speculative decoding. arXiv preprint arXiv:2502.15197 .

- [34] Xia, H., Yang, Z., Dong, Q., Wang, P., Li, Y., Ge, T., Liu, T., Li, W., Sui, Z., 2024. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding, in: Findings of the Association for Computational Linguistics ACL 2024, pp. 7655–7671. doi:10.18653/v1/2024.findings-acl.456.

- [35] Xu, J., Zhang, R., Xiong, Y., Guo, C., Liu, Z., Zhou, Y., Hu, W., Wu, H., Shao, C., Wang, Z., et al., 2025. ellm: Elastic memory management framework for efficient llm serving. arXiv preprint arXiv:2506.15155 .

- [36] Yu, G.I., Jeong, J.S., Kim, G.W., Kim, S., Chun, B.G., 2022. Orca: A distributed serving system for {Transformer-Based} generative models, in: 16th USENIX symposium on operating systems design and implementation (OSDI 22), pp. 521–538.

- [37] Zhang, L., Zhang, Z., Li, R., Tian, Z., Mei, S., Li, D., et al., 2025. Dovetail: A cpu/gpu heterogeneous speculative decoding for llm inference, in: Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pp. 17393–17406.

- [38] Zhang, S., Wang, H., Ma, D., Zhu, Z., Chen, L., Lan, K., Yu, K., 2024a. Adaeagle: Optimizing speculative decoding via explicit modeling of adaptive draft structures. arXiv preprint arXiv:2412.18910 .

- [39] Zhang, Z., Xu, J., Liang, T., Chen, X., He, Z., Wang, R., Tu, Z., 2024b. Draft model knows when to stop: A self-verification length policy for speculative decoding. arXiv preprint arXiv:2411.18462 .
