# AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Soohyun Cha, Jungi Lee, Jaewoong Sim
> - **Venue/status:** NeurIPS 2026
> - **Published:** arXiv 2026-11-28
> - **Identifier:** arXiv:2611.38572v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.38572v1)
> - **Ingest source:** `README/Papers/pdfs/adatree-serving-aware-adaptive-tree-construction-for-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2611.38572))
> - **Source SHA-256:** `2c54a2531f6ebb208068c22bf184924f583f1c8dd8d6db444df0c7bd90a42fc1`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Where Draft Trees Lose Target Mass: Exit-Guided Speculative Decoding](./where-draft-trees-lose-target-mass-exit-guided-speculative-decoding.md) — Charge each extra branch to a fixed proposal and verification budget.
- [Sequoia: Scalable and Robust Speculative Decoding](./sequoia-scalable-and-robust-speculative-decoding.md) — Charge each extra branch to a fixed proposal and verification budget.

---

# AdaTree: Serving-Aware Adaptive Tree Construction for Speculative Decoding

Soohyun Cha<sup>∗</sup>  
Seoul National University  
soohyun.cha@snu.ac.kr

Jungi Lee  
Seoul National University  
jungi.lee@snu.ac.kr

Jaewoong Sim  
Seoul National University  
jaewoong@snu.ac.kr

> ∗ The author is now at Samsung Research (soohyun.cha@samsung.com).

## Abstract

Speculative decoding accelerates generative inference of large language models (LLMs) by using a small draft model to propose multiple candidate tokens, which are then verified in parallel with the target model in a single decoding iteration. While the state-of-the-art method of tree-based speculative decoding helps improve generation throughput over non-speculative inference, deploying it in LLM serving systems often yields suboptimal performance due to dynamically changing serving conditions. In particular, our analysis shows that the optimal tree configuration—the one that maximizes performance—varies with two key serving conditions: request rate and per-request characteristics. Based on the analysis, we present AdaTree, a plug-in component for LLM serving systems that dynamically adapts tree configurations to varying serving conditions. AdaTree predicts model execution time and acceptance length across different tree configurations and selects the one that maximizes speculative decoding efficiency. To capture the non-linear relationship between tree configuration and model execution time, AdaTree employs decision trees as its core modeling primitive. Our evaluation shows that AdaTree consistently outperforms both chain-based and static tree-based speculative decoding across diverse serving conditions.

## 1 Introduction

Speculative decoding (SD) is a popular technique that alleviates the sequential bottleneck of autoregressive generation in large language models (LLMs) through a two-stage decoding approach [4, 16]. In the first stage, a lightweight draft model rapidly proposes multiple candidate tokens. In the second stage, the target model verifies these candidates _in parallel_ and accepts the longest prefix consistent with its own output distribution. This allows multiple tokens to be generated within a single forward pass of the target model, thereby accelerating LLM inference. For drafting, state-of-the-art methods organize candidate tokens as a tree [3, 7, 18, 23] rather than as a chain [4] to increase the number of accepted tokens per iteration (i.e., the acceptance length).

However, prior work typically relies on fixed tree configurations, limiting its effectiveness in practical serving environments where the request rate and per-request characteristics fluctuate over time. For example, when batch sizes are small and compute resources are underutilized, drafting larger token trees would be advantageous as they can potentially increase the acceptance length with a negligible increase in verification overhead. Conversely, when batch sizes are large and compute utilization is already high, larger trees would substantially increase verification time; in such cases, smaller trees may provide better overall performance despite accepting fewer tokens per iteration. Similarly, for requests that are easy for the draft model to predict, a deeper tree would increase the acceptance length, as longer candidate sequences are likely to be accepted more often; for harder requests, however, it would merely add drafting overhead.

In this paper, we first analyze the relationship between the optimal token tree structure and two key serving conditions: request rate and request characteristics (e.g., token predictability). We observe that dynamically adjusting the tree configuration in response to fluctuations in these conditions is crucial for maximizing the performance benefits of speculative decoding.

Motivated by this observation, we propose AdaTree, a plug-in component for LLM serving systems that adapts the token tree structure to changing serving conditions. AdaTree predicts model execution time and acceptance length for different tree configurations and selects the one that maximizes speculative decoding efficiency. Specifically, it employs decision trees to capture the non-linear relationship between the tree configuration and model execution time. We integrate AdaTree into the official codebase of a state-of-the-art tree-based SD method [20], which we extend with continuous batching [37], and evaluate it under diverse serving conditions. Our results show that AdaTree consistently outperforms baseline approaches that use static configurations for speculative decoding.

Our contributions are as follows:

- We analyze how the optimal tree structure varies with request rate and per-request characteristics, and show that adapting it to these serving conditions is essential for maximizing SD performance, particularly in long-context scenarios.
- We propose AdaTree, a plug-in software component for LLM serving systems that automatically adjusts the size and depth of the token tree. It uses XGBoost [6] to predict model execution time, which exhibits non-linear characteristics.
- We demonstrate that an adaptive token tree accelerates generative inference in fluctuating serving environments compared to SD with a static tree structure.

## 2 Background

### 2.1 Speculative Decoding

Speculative decoding (SD) [4, 16] is a lossless LLM acceleration technique that repeatedly drafts multiple tokens with a lightweight draft model and verifies them in parallel with the base LLM, referred to as the target model. We denote the draft and target models as $M_D$ and $M_T$, respectively.

Early SD work drafts tokens sequentially, forming a token chain [4], and subsequent work has explored diverse drafting strategies. BiLD [13] stops drafting when the maximum prediction probability of the draft model falls below a threshold. Kangaroo [21] adopts a similar early-stopping policy but uses a shallow sub-network of the target model as the draft model. MagicDec [27] uses a compressed KV cache for drafting to keep its cost low in long-context, large-batch scenarios.

### 2.2 Token Tree-based SD

Instead of organizing draft tokens as a chain, subsequent work also organizes them in a tree structure to increase the number of accepted tokens per iteration. SpecInfer [23] introduces tree-mask attention with an ensemble of draft models. Medusa [3] attaches extra decoding heads to the target model to predict multiple future tokens in parallel. Sequoia [7] uses dynamic programming to find an optimal tree structure offline. EAGLE [19] advances tree-based SD with a new draft model structure and training method.

Some recent work constructs draft trees dynamically rather than relying on a predefined tree topology. GLIDE with a CAPE [9] adjusts the number of draft tokens based on the draft token probability while expanding along only a single fixed branch. EAGLE-2 [18] selectively expands branches at runtime, achieving state-of-the-art performance [35]. EAGLE-3 [20] extends EAGLE-2 with a new training method.

Figure 1 illustrates the tree construction process of EAGLE-2. As shown in Figure 1(a), it first selectively expands branches for the top-$k_e$ (e.g., 2 in the figure) nodes with the highest probabilities from the draft model. Once the tree reaches the maximum depth $d$ (e.g., 3 in the figure), it selects the top-$k_s$ nodes (e.g., 7 in the figure) with the highest probabilities, as shown in Figure 1(b). Finally, as shown in Figure 1(c), the target model verifies all selected nodes in parallel, accepts the tokens with correct outputs, and generates one bonus token. The _acceptance length_ is defined as the number of accepted tokens, including the bonus token but excluding the root token, which the target model has already generated. We further define _tree expansion width_ as the number of nodes expanded at each level (i.e., $k_e$), _tree size_ as the number of tokens in the tree after node selection (i.e., $k_s$), and _tree depth_ as the maximum distance from the root node to any leaf node (i.e., $d$).

Figure 1: Draft tree construction and verification in EAGLE-2. (a) Tree expansion through successive forward passes of the draft model. (b) Node selection to form the final draft tree. (c) Tree verification by the target model.

### 2.3 LLM Serving Systems

Modern LLM serving systems employ _continuous batching_ [37], a fine-grained batching technique that adds new requests and removes completed ones at every iteration. Under continuous batching, both the batch size and the request characteristics can fluctuate over time. Some prior work [28, 25, 34, 17] adaptively adjusts the number of draft tokens based on the batch size, but these methods are designed specifically for chain-based drafting and do not directly extend to tree-based SD, which requires jointly adapting tree size and depth.

## 3 Characterization of Tree-based Speculative Decoding

For a given tree construction algorithm, two key parameters influence the performance of SD: _tree size_ and _depth_. Both affect the acceptance length, but they incur different costs: tree size mainly affects the target model’s verification time, whereas tree depth mainly affects the draft model’s execution time. In this section, we analyze the performance of tree-based SD by varying these two parameters. We show that their optimal values, where performance is maximized, vary with two serving conditions: _request rate_ and _request characteristics_. Furthermore, the performance gap between suboptimal and optimal tree configurations widens in long-context scenarios, further motivating the need for adaptive tree construction. Implementation details are described in Section 5.1.

### 3.1 Optimal Tree Size Varies with Request Rate

As the request rate increases, more requests are aggregated into each batch. The target model verifies the tree nodes of all requests in the batch in parallel, while the draft model sequentially expands each tree one level at a time. Thus, the optimal tree size varies with the request rate, since a higher request rate results in more trees to be verified in parallel.

Figure 2 presents the speedup of tree-based SD over autoregressive decoding (AD) across varying tree sizes and request rates, which we analyze in terms of acceptance length and verification time. For the experiments, we use Llama-3.1-8B-Instruct [10] as the target model with its EAGLE draft model, the GSM8K dataset [8], and an NVIDIA RTX Pro 6000 Blackwell GPU.

**Benefit of Increasing Tree Size.** The speedup initially increases with tree size. This is because a larger tree covers more candidate continuations and thus increases the acceptance length, as shown in Figures 2(a) and (b).

**Computational Overhead of Increasing Tree Size.** Beyond a certain size, however, the speedup decreases because verification time grows linearly with tree size once verification shifts from memory bandwidth-bound to compute-bound, as shown in Figures 2(a) and (c). Consequently, the computational overhead eventually outweighs the benefit of improved acceptance length.

Figure 2: (a) Speedup of tree-based SD over AD under varying tree sizes for three different request rates. (b) Acceptance length of tree-based SD across tree sizes. (c) Verification time normalized to that of AD for three batch sizes, representing the average batch size at each request rate.

**Variation with Different Request Rates.** At a request rate of 0.25 requests/s (average batch size of 2), the speedup continues to increase up to a tree size of 60. This is because verification remains memory bandwidth-bound up to this size, so its latency stays comparable to that of AD, as shown in Figure 2(c). Conversely, at a higher request rate (e.g., 4 requests/s), larger batches (e.g., average batch size of 32) cause the verification to saturate into a compute-bound regime more rapidly as the tree size grows, since the target model needs to verify more trees in parallel. Meanwhile, the acceptance length remains unchanged across batch sizes, so the benefit of SD does not increase with larger batches. As a result, as shown in Figure 2(a), the optimal tree size decreases as the batch size grows with higher request rates. This implies that the tree size should be dynamically adjusted based on the request rate.

### 3.2 Optimal Tree Depth Varies with Request Characteristics

The optimal tree depth varies with request characteristics because the acceptance length, the primary benefit of using tree-based SD, depends on how predictable each request is for the draft model. Figure 3 presents the speedup of tree-based SD over AD across varying tree depths on two datasets with distinct categories: NQA [14] for question answering and HumanEval [5] for code completion.

**Benefit of Increasing Tree Depth.** The speedup increases with tree depth up to a certain point. This is because a deeper tree increases the acceptance length by allowing longer draft sequences to be accepted.

**Computational Overhead of Increasing Tree Depth.** The acceptance length, however, eventually saturates because the draft model fails to predict certain tokens due to its limited capacity. Consequently, the speedup decreases at greater depth, making the additional runs of the draft model wasteful.

**Variation with Different Request Characteristics.** As shown in Figure 3(a), the speedup continues to increase up to a depth of 5 for HumanEval, whereas it peaks at 4 for NQA. This is because the acceptance length for HumanEval grows more sharply at depth 4 than for NQA, as shown in Figure 3(b), making additional draft model runs less beneficial for NQA. The longer acceptance length in HumanEval is likely due to its nature as a code completion task, which contains more structured and recurring subsequences that are easier for the draft model to predict, whereas NQA, a question answering task, has a more diverse context, resulting in a lower acceptance length [4]. This implies that the tree depth should be dynamically adjusted based on per-request characteristics.

Figure 3: (a) Speedup of tree-based SD over AD across tree depths, evaluated on two different datasets, NQA and HumanEval. (b) Acceptance length of tree-based SD across varying depths.

### 3.3 Growing Necessity of Optimal Tree in Long-Context Serving Scenarios

Recent LLM workloads increasingly involve reasoning models [12, 36], which produce long chain-of-thought outputs, and agentic workflows [32], which accumulate long contexts over multi-turn interactions. In such long-context scenarios, constructing an optimal tree becomes more critical, as a growing key-value (KV) cache amplifies the memory bandwidth bottleneck during token generation.

To illustrate this, Figure 4 compares speedups across different tree sizes on two representative datasets: NQA (short context and output) and CNN (long context and output). As shown in Figure 4(a), CNN exhibits higher speedups that vary more widely with tree size than those of NQA, despite its lower acceptance length (3.08 vs. 3.22). We attribute this to two factors.

First, as shown in Figure 4(b), attention accounts for a larger fraction of the total execution time in CNN due to its longer context (1043 tokens vs. 281 for NQA). This makes overall inference more bandwidth-bound and reduces the relative cost of the additional computation that SD introduces in the linear layers.

Second, the average batch size for CNN (18.0) is larger than that for NQA (3.4) because longer outputs cause requests to linger in the serving system. An optimal tree enables earlier request completion, which directly reduces the batch size and thus per-iteration execution time. For instance, as shown in Figure 4(c), SD with an optimal tree reduces the average batch size of CNN from 18.0 to 4.0, resulting in a 1.7× reduction in per-iteration execution time.

In sum, long-context workloads widen the gap between optimal and suboptimal tree configurations, thereby making adaptive tree construction increasingly consequential.

Figure 4: (a) Speedup of tree-based SD over AD under varying tree sizes, evaluated on the two datasets (NQA and CNN) under 1.0 requests/sec. (b) Execution time breakdown of AD for two datasets. (c) Execution time breakdown of CNN for AD and SD with an optimal tree size of 30.

## 4 AdaTree: A Plug-in Component for Adaptive Speculative Decoding

We propose AdaTree, a plug-in component for LLM serving systems that dynamically controls tree size and depth based on the request rate and per-request characteristics. AdaTree selects the tree configuration that maximizes estimated throughput, which captures the trade-off between execution cost and acceptance length.

### 4.1 Optimization Objective

We define _per-iteration throughput_ as the total number of accepted tokens divided by the batch execution time, following [22, 34]. The per-iteration throughput, denoted as $R$, is expressed as a function of two variables related to SD, tree size $k_s$ and tree depth $d$, along with two factors that depend on the serving conditions, batch size $b$, determined by the request rate of the system, and requests within a batch $r_{1:b}$:

$$ R = \frac{\sum_{j=1}^{b} \tau(r_j)}{d \cdot T(k_e, b, M_D) + T(k_s, b, M_T)}, \tag{1} $$

where $k_e$ denotes the tree expansion width described in Section 2.2 (fixed at 10 following [18]), $\tau(r_j)$ denotes the acceptance length for the $j$-th request in the batch, $M_T$ and $M_D$ refer to the target and draft models, respectively, and $T$ denotes the execution time for a given model. Given the batch size and requests at each iteration, we aim to determine the optimal values of $k_s$ and $d$ that maximize the per-iteration throughput $R$, as expressed below.

$$ k_s, d = \arg\max_{k_s, d} R(k_s, d, b, r_{1:b}) \tag{2} $$

In the following subsections, we describe how to estimate the values of the functions in Equation 1, namely $\tau$ and $T$.

### 4.2 Estimating Acceptance Length

Since the acceptance length $\tau(r_j)$ is unknown prior to the target model’s verification, we use an estimated value $\hat{\tau}(r_j)$ to predict the acceptance length of a given token tree, $T_r$. We begin with the expectation based on the draft model’s logits [18], as follows:

$$ \tau(r_j) \approx \hat{\tau}(r_j) = \sum_{v \in r_j} p_v, \quad \text{where } p_v = \prod_{u \in \mathrm{path}(v)} P(u \mid c_u). \tag{3} $$

$v$ denotes each node in the draft tree, and $p_v$ represents the probability of acceptance for the node $v$ based on the draft model’s logits for the request $r_j$. Node $u$ refers to a token residing in a draft path between the root and node $v$ ($\mathit{path}(v)$), and $c_u$ corresponds to the preceding tokens of node $u$.

Since the small draft model does not exactly match the target model’s probability distribution, the draft model can be overconfident in its predictions. This can lead to an overestimated acceptance length (Equation 3) and trigger wasteful executions of the draft model.

To mitigate this overestimation, we apply temperature scaling [11] as a calibration technique for the draft model’s logits before computing softmax probabilities to smooth the probability distribution when calculating Equation 3.

While temperature scaling affects the entire distribution, reducing overestimated probabilities is more critical for system efficiency. This is because such overestimation directly leads to unnecessary executions of the draft model, whereas underestimation only results in more conservative decisions, without wasting any computation, since the undrafted tokens can still be drafted in the next iteration.

### 4.3 Estimating Execution Time using XGBoost

Since we cannot determine the exact execution time $T$ in Equation 1, we design an execution time estimation function, $\hat{T}$, for the model $M$ and GPU of the serving system. This function, $\hat{T}$, takes three inputs that influence arithmetic intensity and execution time: batch size $b$, context length $n_{\text{context}}$ (i.e., the number of tokens of the KV cache), and input token length $n_{\text{token}}$. Note that $n_{\text{token}}$ is the tree size $k_s$ for the target model and the tree expansion width $k_e$ for the draft model. The estimated execution times for the target model $M_T$ and the draft model $M_D$ are expressed as follows.

$$ T(k_s, b, M_T) \approx \hat{T}_{M_T}(b, n_{\text{context}}, k_s), \tag{4} $$

$$ T(k_e, b, M_D) \approx \hat{T}_{M_D}(b, n_{\text{context}}, k_e) \tag{5} $$

**Nonlinear Behavior of Model Execution Time.** The model execution time for a single iteration can be approximated as a linear function [22] of the total number of context tokens within a batch, $N_{\text{context}} = \sum_{j=1}^{b} n_{\text{context},j}$, and the total number of input tokens within a batch, $N_{\text{token}} = \sum_{j=1}^{b} n_{\text{token},j}$, based on the model’s arithmetic intensity. However, the actual execution time exhibits nonlinear behavior with respect to $N_{\text{token}}$, as the linear operator gradually shifts from being memory bandwidth-bound to compute-bound as arithmetic intensity increases.

Figure 5(a) shows the target model’s execution time as a function of the number of input tokens. When the number of tokens is small, execution time remains nearly constant, as loading the model weights dominates the small amount of computation, keeping the operation memory bandwidth-bound. As the number of tokens increases, however, the execution time scales approximately linearly with the number of tokens, because the increased computation translates directly into additional execution latency. Due to this _nonlinear_ behavior, execution time cannot be accurately modeled using a linear equation, as shown by the yellow line in Figure 5(b).

Figure 5: (a) Model execution time as a function of the number of input tokens for Qwen3-32B on a Pro 6000 Blackwell GPU. (b) Comparison of execution time predictions using linear regression and XGBoost against the measured execution time shown in (a).

**XGBoost as a Predictor for Model Execution Time.** To handle this nonlinearity, we employ **_XGBoost_** [6], an ensemble of decision trees, to predict execution time. The model takes as input a 3-dimensional vector: batch size $b$, maximum context length within a batch $n_{\text{context,max}}$, and the total number of input tokens $N_{\text{token}} = \sum_{j=1}^{b} n_{\text{token},j}$. Each decision tree produces a prediction by traversing branches based on binary conditions at each node. These outputs from all decision trees are then aggregated to form the final prediction of execution time, which allows the model to capture the nonlinear trends as the number of input tokens varies.

XGBoost outperforms linear regression in predicting execution time, particularly when compute resources are underutilized with low arithmetic intensity, which is a typical scenario in speculative decoding. As shown in Figure 5(b), the blue line (XGBoost) closely follows the flat trends in bandwidth-bound regions, while the yellow line (linear regression) always predicts a linear trend.

### 4.4 Integration of Performance Estimator into the Generation Pipeline

Figure 6(a) shows the AdaTree framework, in which the estimation methods described in Section 4.2 and Section 4.3 are integrated into the generative LLM inference pipeline.

Figure 6: (a) Overview of our framework, AdaTree. (b) XGBoost that captures nonlinear model execution time.

**Execution Flow of AdaTree.** AdaTree determines the optimal tree structure through the following iterative process:

**Step 1. Tree expansion**: The draft model runs once to create an initial tree of depth 1 (i.e., $i$=1).

**Step 2. Estimation of acceptance length**: AdaTree estimates the total acceptance length of the batch, $\sum_{j=1}^{b} \hat{\tau}(r_j)$, for varying candidate tree sizes using the draft model’s logits.

**Step 3. Estimation of execution time**: AdaTree predicts execution times for both the target and draft models, $\hat{T}_{M_T}$ and $\hat{T}_{M_D}$, across candidate sizes using XGBoost (Figure 6(b)).

**Step 4. Throughput comparison**: Based on the estimates from **Steps 2** and **3**, AdaTree calculates per-iteration throughput at the current depth using Equation 1, and identifies $R_1$, the maximum throughput across the candidate sizes. For the initial depth, $R_{\mathit{max}}$ is initialized to $-\infty$ and is immediately updated to $R_1$.

Following the initial iteration, the draft model runs again (**Step 1**) to expand the tree by one level (i.e., $i$=2). AdaTree estimates the acceptance length and execution times in the same manner as at depth 1 (**Steps 2** and **3**), and determines the maximum per-iteration throughput $R_2$ (**Step 4**). If $R_2$ exceeds $R_{\mathit{max}}$, which indicates that a deeper tree is likely to improve throughput further, $R_{\mathit{max}}$ is updated to $R_2$, and the same process (**Steps 1**–**4**) continues for the next depth (i.e., 3). Otherwise, tree expansion is immediately terminated, which effectively reduces wasteful execution of the draft model.

**Step 5. Tree verification**: The final trees are constructed using the size that yielded the maximum throughput $R_i$ during the last iteration of the draft model. Trees are then verified in parallel by the target model, and the entire process (**Steps 1**–**5**) is repeated using the newly accepted tokens.

We provide a walk-through example in Section A.1.

## 5 Evaluation

### 5.1 Setting

**Models.** We use Llama-3.1-8B-Instruct [10] as the target model and its draft model trained with EAGLE-3 [20], a state-of-the-art method for training draft models. Results on additional models are provided in Section A.2 and Section A.3. All model weights are obtained from Hugging Face [33].

**Hardware Platforms.** We evaluate AdaTree on a recent high-end GPU, the NVIDIA RTX Pro 6000 Blackwell. To demonstrate generalizability, we also provide further evaluations on a consumer-grade GPU, the RTX 3090, in Section A.4.

**Datasets.** We evaluate on Spec-Bench [35], a benchmark for speculative decoding that includes six datasets, each representing a distinct language modeling task: MT-Bench (multi-turn conversation), WMT (German-to-English translation), CNN (summarization), NQA (question answering), GSM8K (mathematical reasoning), and DPR (retrieval-augmented generation). We additionally evaluate on HumanEval [5], a benchmark for code completion, and ShareGPT [2], which consists of prompts from user-shared conversations paired with GPT-4-generated responses [30]. Request arrivals follow a Poisson process following [37, 15, 1], with the maximum generation length limited to 512.

**Baseline Designs.** We compare AdaTree to AD, SpS (speculative decoding using a static chain) [4], and EAGLE-3 [20]. For EAGLE-3, we use a tree size of 60 and a depth of 8, as specified in [20]. For SpS, we set the chain length to 8 to match the depth of EAGLE-3.

**Implementation.** We extend the official codebase of EAGLE-3 to support online serving for tree-based SD, where requests are dynamically added to and removed from the batch at each iteration [37]. Tree attention for batched inference is implemented using Triton [29]. For acceptance length estimation, we apply temperature scaling with a value of 1.2 to the logits of the draft model.

### 5.2 Main Results

We evaluate performance by measuring the average end-to-end execution time for requests and report it as a speedup over AD. To show that AdaTree consistently outperforms SD with static configurations under fluctuating serving conditions, we vary the request rate and characteristics. For each condition, we also analyze the main source of the performance gain.

### 5.2.1 Performance Comparison with Varying Request Rates

Figure 7 compares AdaTree with the baselines. As shown in Figure 7(a), AdaTree outperforms SpS and EAGLE-3 across all request rates, achieving up to a 1.2× speedup over the better of the two baselines at 3.0 requests/s. This gain stems mainly from _dynamically adjusting the tree size_ to the request rate and the resulting batch size. AdaTree selects a tree size suited to the current batch size, preventing verification from becoming heavily compute-bound while maintaining a higher acceptance length than SpS.

To identify the source of the performance gain, we report acceptance length, verification time, and _token efficiency_, which is defined as the acceptance length per unit verification time, in Figures 7(b)-(d) at a request rate of 2.0. Verification time is measured at a batch size of 3, which approximates the average batch sizes observed under SpS, EAGLE-3, and AdaTree (3.1, 2.6, and 2.6, respectively).

Figure 7: Performance comparison with varying request rates using GSM8K dataset on RTX Pro 6000 Blackwell. (a) Speedup of SpS, EAGLE-3, and AdaTree over AD. (b) Average acceptance length. (c) Normalized verification time to that of AD at a batch size of 3. (d) Token efficiency, defined as the average acceptance length divided by the verification time.

As shown in Figure 7(b), AdaTree achieves a higher acceptance length (5.4) than SpS (4.4), preserving the primary benefit of tree-based drafting over chain-based drafting. Meanwhile, by constructing a smaller tree (size 32) than EAGLE-3 (size 60), AdaTree reduces verification time by 1.3×, as shown in Figure 7(c). Consequently, as shown in Figure 7(d), AdaTree achieves the highest token efficiency by identifying an optimal balance between acceptance length and verification overhead.

Note that the end-to-end speedup in Figure 7(a) exceeds the token efficiency gain in Figure 7(d), as the former is evaluated in a dynamic serving environment where batch sizes fluctuate across iterations, and early-exiting requests progressively reduce the batch size, further amplifying AdaTree’s advantage.

### 5.2.2 Performance Comparison with Varying Request Characteristics

As shown in Figure 8(a), AdaTree outperforms SpS and EAGLE-3 across all datasets, achieving up to 1.3× speedup over the better of the two baselines on CNN, with an average of 1.26× speedup across all datasets. The key source of speedup is the _dynamic adjustment of tree depth_ in response to diverse request characteristics. AdaTree achieves this by estimating the throughput at every depth and terminating tree expansion as soon as it determines that constructing a deeper tree would be wasteful, avoiding unnecessary draft model runs.

To identify the source of this performance gain, we report acceptance length, the number of draft model runs, and _drafting efficiency_, which is defined as acceptance length per number of draft model runs, in Figure 8(b)-(d). We select three datasets representing low, mid, and high acceptance lengths: WMT, NQA, and GSM8K, respectively.

Figure 8: Performance comparison with varying datasets on RTX Pro 6000 Blackwell at request rate of 2.0. (a) Speedup of SpS, EAGLE-3, and AdaTree over AD. (b) Average acceptance length. (c) Average number of draft model runs. (d) Drafting efficiency, defined as the average acceptance length divided by the number of draft model runs.

SpS and EAGLE-3 always run the draft model a fixed number of times, which causes wasteful executions when the average acceptance length is relatively low. For example, as shown in Figure 8(b), WMT exhibits an acceptance length of 4.1 with EAGLE-3, implying that nearly half of draft model runs (i.e., 8 times) are wasteful. For such requests, AdaTree constructs a shallower tree, executing the draft model only 4.5 times, while achieving an acceptance length of 3.6, as shown in Figure 8(b)-(c). In contrast, for requests with a high acceptance length, such as GSM8K (6.4 with EAGLE-3), AdaTree constructs a deeper tree (depth of 6.2) to fully utilize its prediction capability. Consequently, as shown in Figure 8(d), AdaTree achieves the highest drafting efficiency across diverse request characteristics by adaptively terminating tree expansion at the optimal depth.

Table 1: Speedup and tail latency on the first 5K requests of the Azure LLM inference trace.

| Scheme | Speedup | P50 | P90 | P99 |
|---|---|---|---|---|
| AD | 1.00× | 63.9s | 75.2s | 109.6s |
| SpS | 1.21× | 48.6s | 70.5s | 97.0s |
| EAGLE-3 | 0.73× | 68.6s | 101.5s | 139.0s |
| AdaTree | 1.60× | 43.2s | 57.8s | 80.5s |

**Requests with Long Context and Output.** As shown in Figure 8(a), MT, CNN, and ShareGPT exhibit higher speedups compared to other datasets, even though their acceptance lengths are not the highest. This is because their context and output lengths are long, which lead to larger batch sizes under the same request rate. Consequently, the performance gain of AdaTree, which enables earlier exit of requests, is maximized because the reduced batch size substantially reduces the per-iteration latency, as discussed in Section 3.3. For example, AdaTree reduces the average batch size of MT from 28.6 to 5.9.

**Serving a Realistic Request Trace.** We evaluate AdaTree on the Azure LLM inference trace [24], which provides real-world request arrival times along with input and output lengths. Because the trace omits prompt contents for privacy, we sample each prompt from the PG-19 dataset [26] to match the input length of the trace. We replay the first 5K requests and report speedup over AD, along with P50, P90, and P99 latency.

As shown in Table 1, AdaTree outperforms static SD baselines on the real-world trace, which exhibits greater fluctuation in request rate (standard deviation of 2.4, compared to 2.2 of a Poisson distribution) and higher variance in output length (standard deviation of 168 vs. 104 for Spec-Bench). Importantly, AdaTree does not degrade P50, P90, or P99 latency demonstrating that it does not penalize the performance of individual requests.

Note that the system heavily shifts into a compute-bound regime for this trace because the long average output length (288) causes requests to linger longer in the system and increases the average batch size (e.g., 59 for AD) under the average request rate of 4.9. This is why EAGLE-3 with a static tree even performs worse than AD. We emphasize that AdaTree effectively survives and outperforms baselines in this extreme scenario (keeping the 1.32× speedup over the better of the baselines) by adapting to the serving scenario, constructing a much smaller tree by constraining the size and depth. We note that under such compute-bound conditions, hardware with a higher TFLOPS-to-memory-bandwidth ratio would be required to increase the absolute speedup of SD.

## 6 Conclusion and Limitation

Speculative decoding is a widely adopted technique for mitigating the memory bandwidth-bound nature of autoregressive LLM inference. When serving LLMs with SD, however, a statically configured token tree leads to suboptimal performance. In this work, we focus on two key parameters of the token tree that primarily determine SD performance: tree size and depth. Building on an analysis of how their optimal values vary with request rate and request characteristics, we propose AdaTree, a plug-in component that enhances SD in LLM serving frameworks. By estimating model execution time and acceptance length, AdaTree dynamically adjusts tree size and depth, consistently delivering higher performance than SD with static chains and trees across diverse serving conditions.

We evaluate AdaTree with SD using a separate autoregressive transformer draft model, as it achieves state-of-the-art acceptance rates. Future work could extend AdaTree to self-drafting models, non-transformer models (e.g., statistical models), or recently proposed block diffusion drafters that generate multiple draft tokens in parallel. For example, such parallel drafters may require revisiting how we model the execution time of the draft model, as they generate logits for multiple draft positions at once, unlike sequential autoregressive drafters.

## Acknowledgments and Disclosure of Funding

We are grateful to the anonymous reviewers for their constructive comments and valuable feedback. This work was supported by the Institute for Information & Communications Technology Planning & Evaluation (IITP) grants funded by the Korean government (MSIT) (No. RS-2025-02214652, No. RS-2026-25524173, No. RS-2022-00156295). Jaewoong Sim is the corresponding author.

## References

- [1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav Gulavani, Alexey Tumanov, and Ramachandran Ramjee. Taming Throughput-Latency tradeoff in LLM inference with Sarathi-Serve. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, 2024.
- [2] anon8231489123. ShareGPT Vicuna unfiltered dataset. `https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered`, 2023.
- [3] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _International Conference on Machine Learning (ICML)_, 2024.
- [4] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_, 2023.
- [5] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_, 2021.
- [6] Tianqi Chen and Carlos Guestrin. XGBoost: A scalable tree boosting system. In _Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)_, 2016.
- [7] Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable and robust speculative decoding. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2024.
- [8] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_, 2021.
- [9] Cunxiao Du, Jing Jiang, Xu Yuanchen, Jiawei Wu, Sicheng Yu, Yongqi Li, Shenggui Li, Kai Xu, Liqiang Nie, Zhaopeng Tu, and Yang You. GliDe with a CaPE: a low-hassle method to accelerate speculative decoding. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_, 2024.
- [10] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_, 2024.
- [11] Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q Weinberger. On calibration of modern neural networks. In _International Conference on Machine Learning (ICML)_, 2017.
- [12] Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. OpenAI o1 system card. _arXiv preprint arXiv:2412.16720_, 2024.
- [13] Sehoon Kim, Karttikeya Mangalam, Suhong Moon, Jitendra Malik, Michael W. Mahoney, Amir Gholami, and Kurt Keutzer. Speculative decoding with big little decoder. In _Proceedings of the 37th International Conference on Neural Information Processing Systems (NeurIPS)_, 2023.
- [14] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, et al. Natural Questions: a benchmark for question answering research. _Transactions of the Association for Computational Linguistics_, 2019.
- [15] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_, 2023.
- [16] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning (ICML)_, 2023.
- [17] Rui Li, Zhaoning Zhang, Libo Zhang, Huaimin Wang, Xiang Fu, and Zhiquan Lai. Nightjar: Dynamic adaptive speculative decoding for large language models serving. _Journal of Systems Architecture_, 2026.
- [18] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, 2024.
- [19] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_, 2024.
- [20] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2025.
- [21] Fangcheng Liu, Yehui Tang, Zhenhua Liu, Yunsheng Ni, Duyu Tang, Kai Han, and Yunhe Wang. Kangaroo: Lossless self-speculative decoding for accelerating LLMs via double early exiting. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems (NeurIPS)_, 2024.
- [22] Xiaoxuan Liu, Cade Daniel, Langxiang Hu, Woosuk Kwon, Zhuohan Li, Xiangxi Mo, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. Optimizing speculative decoding for serving large language models using goodput. _arXiv preprint arXiv:2406.14066_, 2024.
- [23] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), Volume 3_, 2024.
- [24] Microsoft Azure. Azure LLM inference trace 2023. `https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md`, 2023.
- [25] Haifeng Qian, Sujan Kumar Gonugondla, Sungsoo Ha, Mingyue Shang, Sanjay Krishna Gouda, Ramesh Nallapati, Sudipta Sengupta, Xiaofei Ma, and Anoop Deoras. BASS: Batched attention-optimized speculative sampling. In _Findings of the Association for Computational Linguistics (ACL Findings)_, 2024.
- [26] Jack W. Rae, Anna Potapenko, Siddhant M. Jayakumar, Chloe Hillier, and Timothy P. Lillicrap. Compressive transformers for long-range sequence modelling. In _The Eighth International Conference on Learning Representations (ICLR)_, 2020.
- [27] Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen, Vashisth Tiwari, Ruihang Lai, Jinyuan Shi, Ian En-Hsu Yen, Avner May, Tianqi Chen, and Beidi Chen. MagicDec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. In _The Thirteenth International Conference on Learning Representations (ICLR)_, 2025.
- [28] Qidong Su, Christina Giannoula, and Gennady Pekhimenko. The synergy of speculative decoding and batching in serving large language models. _arXiv preprint arXiv:2310.18813_, 2023.
- [29] Philippe Tillet, Hsiang-Tsung Kung, and David Cox. Triton: an intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL)_, 2019.
- [30] Guan Wang, Sijie Cheng, Xiyuan Zhan, Xiangpeng Li, Sen Song, and Yang Liu. OpenChat: Advancing open-source language models with mixed-quality data. In _The Twelfth International Conference on Learning Representations (ICLR)_, 2024.
- [31] Jikai Wang, Yi Su, Juntao Li, Qingrong Xia, Zi Ye, Xinyu Duan, Zhefeng Wang, and Min Zhang. OPT-Tree: Speculative decoding with adaptive draft tree structure. _Transactions of the Association for Computational Linguistics_, 2025.
- [32] Lei Wang, Chen Ma, Xueyang Feng, Zeyu Zhang, Hao Yang, Jingsen Zhang, Zhiyuan Chen, Jiakai Tang, Xu Chen, Yankai Lin, et al. A survey on large language model based autonomous agents. _Frontiers of Computer Science_, 2024.
- [33] Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Rémi Louf, Morgan Funtowicz, et al. Transformers: State-of-the-art natural language processing. In _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP): System Demonstrations_, 2020.
- [34] Zhaoxuan Wu, Zijian Zhou, Arun Verma, Alok Prakash, Daniela Rus, and Bryan Kian Hsiang Low. TETRIS: Optimal draft token selection for batch speculative decoding. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL), Volume 1: Long Papers_, 2025.
- [35] Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In _Findings of the Association for Computational Linguistics (ACL Findings)_, 2024.
- [36] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_, 2025.
- [37] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. Orca: A distributed serving system for Transformer-Based generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_, 2022.

## A Appendix

### A.1 A Walk-Through Example of AdaTree

Figure 9: A walk-through example in which AdaTree selects an optimal tree of size 50 and depth 3.

In Figure 9, we provide a walk-through example in which AdaTree selects an optimal tree of size 50 and depth 3.

The draft model constructs an initial tree with depth 1 and size 10. At depth 1, the maximum throughput is estimated as 50 at size 10 ($R_1 = 50$). Since $R_{\mathit{max}}$ is initialized as negative infinity, we continue to expand the tree.

The draft model runs again and then expands the tree to depth 2, with a total size of 110 (10 original nodes + 100 new child nodes). At depth 2, the maximum throughput is estimated as 65 at size 40 ($R_2 = 65$). Since this is higher than that at depth 1 ($R_2 > R_1$), we continue to expand the tree.

The draft model runs again and then expands the tree to depth 3, with a total size of 210 (110 original nodes + 100 new child nodes). At depth 3, the maximum throughput is estimated as 60 at size 50 ($R_3 = 60$). Since this is lower than that at depth 2 ($R_3 < R_2$), we terminate tree expansion.

We construct the final tree of depth 3 and size 50, which yields the maximum throughput at the final depth. Note that the tree of size 40 at depth 2 ($R_2 = 65$) is no longer attainable at this point: the draft model has already run three times, and this drafting cost is incurred regardless of which tree is selected. Therefore, among the trees available after the third draft model execution, we select the one with the maximum estimated throughput. The target model verifies it in parallel and accepts tokens that match its output.

The process above repeats using the newly accepted tokens.

### A.2 Extension to Other Target Models

To demonstrate the generalizability of our framework to diverse model types and scales, we additionally evaluate the Qwen3 [36] series, specifically Qwen3-8B and Qwen3-32B. As discussed in Section 4.3, we train separate XGBoost models to predict the execution time for each model. Using the trained XGBoost models, our framework supports new target models without tuning any other thresholds. We evaluate AdaTree using the Qwen3 series as the target model and the draft model from EAGLE-3, similar to the methodology in Section 5.2.

### Performance Comparison to Llama-3.1-8B-Instruct

As shown in Figure 10(a), (b), and Figure 11(a), (b), AdaTree consistently outperforms SpS and EAGLE-3 across varying request rates and datasets for both Qwen3-8B and Qwen3-32B, demonstrating that AdaTree is generalizable and scalable across different model families and sizes.

Figure 10: Speedup of SpS, EAGLE-3, and AdaTree over AD with varying request rates for (a) Qwen3-8B and (b) 32B, using EAGLE-3 and GSM8K dataset on Pro 6000 Blackwell.

Figure 11: Speedup of SpS, EAGLE-3, and AdaTree over AD with varying datasets for (a) Qwen3-8B at 1.0 requests/s and (b) 32B at 0.5 requests/s, using EAGLE-3 on Pro 6000 Blackwell.

When compared to Llama-3.1-8B-Instruct, the target model used in our main evaluation in Section 5.2, the speedup of SpS and EAGLE-3 over AD is generally lower for Qwen3. This is because Qwen3 exhibits a lower acceptance length for the same dataset. For example, for GSM8K, the acceptance length for Llama-3.1-8B-Instruct is 6.4, whereas those for Qwen3-8B and 32B are 3.9 and 3.4, respectively.

On the other hand, the relative performance gain of AdaTree over the baselines (SpS and EAGLE-3) is larger for Qwen3. For example, AdaTree achieves up to 1.8× and 1.5× speedup over the better of SpS and EAGLE-3 for Qwen3-8B and 32B, respectively, while achieving 1.2× for Llama-3.1-8B-Instruct. This is because Qwen3, which is trained as a thinking model [36], produces longer outputs due to the intermediate thinking content, which increases the average batch size, as discussed in Section 3.3. Consequently, the effect of early request exit enabled by AdaTree is maximized, as the optimal tree selection more significantly reduces the batch size and per-iteration execution time.

### A.3 Extension to Other Draft Models

There are other methods for training the draft model, such as EAGLE [19]. While our main evaluation employs EAGLE-3 [20], which achieves state-of-the-art performance, we additionally provide experimental results with EAGLE to demonstrate the scalability of our framework across different draft model versions. Our framework can be seamlessly adapted to a new draft model by simply training a lightweight XGBoost for it, which takes only a few minutes. We evaluate our framework using the draft model trained by EAGLE, similar to the methodology in Section 5.2, with EAGLE-2’s tree construction method for fair comparison.

### Performance Comparison with Varying Request Rates

As shown in Figure 12(a), the speedup of SpS and EAGLE-2 over AD is generally lower than that achieved with EAGLE-3 (Figure 7(a)). This is because the draft model trained by EAGLE-3 predicts target model tokens more accurately than EAGLE, yielding a higher average acceptance length (e.g., 6.41 vs 4.38 for the same dataset, GSM8K), as shown in Figure 7(b) and Figure 12(b).

Despite the variations in draft model performance, AdaTree consistently outperforms SpS and EAGLE-2, as shown in Figure 12(a). The primary source of performance gain is its dynamic adjustment of tree size according to the request rate, consistent with the behavior of AdaTree observed with EAGLE-3. Trends in the number of verified tokens by AdaTree (Figure 12(c)) remain similar to those observed with EAGLE-3, because the computational overhead from verification is determined by the target model, regardless of the choice of the draft model.

Figure 12: Performance comparison with varying request rates using the draft model from EAGLE and GSM8K dataset on Pro 6000 Blackwell. (a) Speedup of SpS, EAGLE-2, and AdaTree over AD. (b) Average acceptance length. (c) Average number of tokens processed per target model iteration, normalized to that of SpS.

### Performance Comparison with Varying Request Characteristics

Figure 13: Performance comparison with varying datasets using the draft model from EAGLE at 2.0 requests/s on Pro 6000 Blackwell. (a) Speedup of SpS, EAGLE-2, and AdaTree over AD. (b) Average acceptance length. (c) Average number of draft model runs.

As shown in Figure 13(a), AdaTree consistently outperforms SpS and EAGLE-2 by executing the draft model fewer times and constructing a shallower tree, effectively adapting to the lower acceptance length of EAGLE. For example, as shown in Figure 13(b) and (c), AdaTree runs the draft model only 4.9 times for HumanEval (achieving an acceptance length of 3.61), whereas it executes the draft model 7.1 times when using EAGLE-3 as a draft model to achieve an acceptance length of 5.71.

### A.4 Extension to Consumer-Grade GPU

To demonstrate generalizability, we also provide further evaluations on a consumer-grade GPU, the RTX 3090, similar to that done on RTX Pro 6000 Blackwell in Section 5.2. We evaluate a narrower range of request rates on the 3090 than on the RTX Pro 6000 Blackwell, because the smaller GPU memory capacity of the 3090 limits the maximum allowable batch size.

### Performance Comparison with Varying Request Rates

As shown in Figure 14, AdaTree consistently outperforms SpS and EAGLE-3 across all request rates by dynamically adjusting the tree size. A key difference on consumer-grade hardware is that AdaTree constructs smaller trees compared to the high-end GPU at the same request rate (e.g., size of 49 on Pro 6000 Blackwell and 33 on 3090 at 0.5 requests/s). This is because the ratio of compute capability (i.e., TFLOPS of the tensor core) to the memory bandwidth is lower on the 3090 GPU, and thus, the saturation to a compute-bound regime starts at smaller tree sizes.

Figure 14: Performance comparison with varying request rates using GSM8K dataset on RTX 3090. (a) Speedup of SpS, EAGLE-3, and AdaTree over AD. (b) Average acceptance length. (c) Average number of tokens processed per target model iteration, normalized to that of SpS.

### Performance Comparison with Varying Request Characteristics

As shown in Figure 15, AdaTree consistently outperforms SpS and EAGLE-3 across all datasets by dynamically adjusting the tree depth. Since the acceptance length, a metric tied to the request characteristics, is independent of the underlying hardware, the performance trends remain consistent with those observed for the Pro 6000 Blackwell in Section 5.2.2 (Figure 8).

Figure 15: Performance comparison with varying datasets on RTX 3090 at request rate of 0.5. (a) Speedup of SpS, EAGLE-3, and AdaTree over AD. (b) Average acceptance length. (c) Average number of draft model runs.

### A.5 Offline and Runtime Execution Overhead of AdaTree

We discuss the offline and runtime execution overhead of integrating AdaTree’s throughput estimation into an LLM serving system.

### Offline Overhead of AdaTree

For a given target model and hardware platform (e.g., GPU), we profile the model execution time for varying batch sizes, context lengths, and input lengths, which serve as training data for XGBoost. Profiling takes approximately two hours per combination of target model and GPU used in our evaluation. As XGBoost is a lightweight machine learning model, training XGBoost only takes a few seconds. Note that this profiling is a one-time cost, and once XGBoost is trained, it is used continuously in serving systems where batch sizes and request patterns keep fluctuating.

### Runtime Execution Overhead of AdaTree

To demonstrate the execution overhead of our new throughput estimation module, we present an execution time breakdown of a model iteration. We evaluate three request rates of 0.5, 2.0, and 6.0 requests/s (average batch sizes: 1.1, 2.3, and 8.7) using the GSM8K dataset on the Pro 6000 Blackwell GPU.

Throughput estimation takes less than 4% of the total execution time. Notably, it constitutes a smaller ratio as the request rate and resulting batch size increase, because the execution time of throughput estimation does not scale with batch size, unlike model operations. This highlights the scalability of AdaTree as a lightweight throughput estimation module for online serving, where continuous batching [37, 15] is employed.

Figure 16: Latency breakdown of a single model iteration when AdaTree is integrated.

### A.6 Comparison to Other Adaptive Speculative Decoding

We compare AdaTree to two adaptive speculative decoding designs, Tetris [34] and OPT-Tree [31]. Since Tetris adjusts chain-based speculative decoding by constraining the total chain length to a fixed budget, we extend it to tree decoding for comparison, denoting it as Tetris+Tree, by capping the total tree size at the GPU’s theoretical knee point. For OPT-Tree, which stops expansion when the increase in cumulative probability falls below a fixed threshold, we set the threshold to 0.8 as in the original paper and select the best tree size by sweeping over values. We report speedup over AD using the GSM8K dataset for varying request rates.

Table 2: Speedup over AD for adaptive baselines.

| Request Rate | EAGLE-3 | AdaTree | Tetris+Tree | OPT-Tree |
|---|---|---|---|---|
| 2.0 reqs/s | 4.00 | 4.09 | 3.62 | 3.44 |
| 3.0 reqs/s | 4.19 | 4.66 | 4.25 | 4.00 |
| 4.0 reqs/s | 4.71 | 5.98 | 5.47 | 5.02 |

As shown in Table 2, AdaTree consistently outperforms both adaptive baselines across varying serving conditions for the following reasons.

First, for Tetris+Tree, setting the number of verified tokens to the theoretical knee point is not always optimal. The acceptance length does not grow linearly (Figure 2(b)), so pushing too many tokens beyond a certain point is wasteful. In addition, the computation cost still slowly increases in the bandwidth-bound region (Figure 5(a)) because of a term proportional to the total tree size (e.g., activation reads), and the growing tree size also results in additional drafting cost.

Second, a static confidence threshold in OPT-Tree is particularly suboptimal in batched serving. When the batch size is small, relaxing the threshold is better because the verification cost is relatively cheap in the bandwidth-bound region, making it beneficial to push more tokens. However, when the batch size increases, a stricter threshold is required because the verification cost becomes more expensive.

In contrast, AdaTree optimizes per-iteration throughput by jointly considering the acceptance probability and execution time of target and draft models using XGBoost.

## NeurIPS Paper Checklist

### 1. Claims

Question: Do the main claims made in the abstract and introduction accurately reflect the paper’s contributions and scope?

Answer: [Yes]

Justification: The claims in the abstract and introduction are discussed in detail throughout the main body and evaluation.

Guidelines:

- The answer [N/A] means that the abstract and introduction do not include the claims made in the paper.
- The abstract and/or introduction should clearly state the claims made, including the contributions made in the paper and important assumptions and limitations. A [No] or [N/A] answer to this question will not be perceived well by the reviewers.
- The claims made should match theoretical and experimental results, and reflect how much the results can be expected to generalize to other settings.
- It is fine to include aspirational goals as motivation as long as it is clear that these goals are not attained by the paper.

### 2. Limitations

Question: Does the paper discuss the limitations of the work performed by the authors?

Answer: [Yes]

Justification: We discuss the limitations of our work in conclusion (Section 6).

Guidelines:

- The answer [N/A] means that the paper has no limitation while the answer [No] means that the paper has limitations, but those are not discussed in the paper.
- The authors are encouraged to create a separate “Limitations” section in their paper.
- The paper should point out any strong assumptions and how robust the results are to violations of these assumptions (e.g., independence assumptions, noiseless settings, model well-specification, asymptotic approximations only holding locally). The authors should reflect on how these assumptions might be violated in practice and what the implications would be.
- The authors should reflect on the scope of the claims made, e.g., if the approach was only tested on a few datasets or with a few runs. In general, empirical results often depend on implicit assumptions, which should be articulated.
- The authors should reflect on the factors that influence the performance of the approach. For example, a facial recognition algorithm may perform poorly when image resolution is low or images are taken in low lighting. Or a speech-to-text system might not be used reliably to provide closed captions for online lectures because it fails to handle technical jargon.
- The authors should discuss the computational efficiency of the proposed algorithms and how they scale with dataset size.
- If applicable, the authors should discuss possible limitations of their approach to address problems of privacy and fairness.
- While the authors might fear that complete honesty about limitations might be used by reviewers as grounds for rejection, a worse outcome might be that reviewers discover limitations that aren’t acknowledged in the paper. The authors should use their best judgment and recognize that individual actions in favor of transparency play an important role in developing norms that preserve the integrity of the community. Reviewers will be specifically instructed to not penalize honesty concerning limitations.

### 3. Theory assumptions and proofs

Question: For each theoretical result, does the paper provide the full set of assumptions and a complete (and correct) proof?

Answer: [N/A]

Justification: The paper does not include theoretical results.

Guidelines:

- The answer [N/A] means that the paper does not include theoretical results.
- All the theorems, formulas, and proofs in the paper should be numbered and cross-referenced.
- All assumptions should be clearly stated or referenced in the statement of any theorems.
- The proofs can either appear in the main paper or the supplemental material, but if they appear in the supplemental material, the authors are encouraged to provide a short proof sketch to provide intuition.
- Inversely, any informal proof provided in the core of the paper should be complemented by formal proofs provided in appendix or supplemental material.
- Theorems and Lemmas that the proof relies upon should be properly referenced.

### 4. Experimental result reproducibility

Question: Does the paper fully disclose all the information needed to reproduce the main experimental results of the paper to the extent that it affects the main claims and/or conclusions of the paper (regardless of whether the code and data are provided or not)?

Answer: [Yes]

Justification: We tried to include all the necessary details, such as dataset, model types, and GPUs, to implement our proposal and reproduce the main results.

Guidelines:

- The answer [N/A] means that the paper does not include experiments.
- If the paper includes experiments, a [No] answer to this question will not be perceived well by the reviewers: Making the paper reproducible is important, regardless of whether the code and data are provided or not.
- If the contribution is a dataset and/or model, the authors should describe the steps taken to make their results reproducible or verifiable.
- Depending on the contribution, reproducibility can be accomplished in various ways. For example, if the contribution is a novel architecture, describing the architecture fully might suffice, or if the contribution is a specific model and empirical evaluation, it may be necessary to either make it possible for others to replicate the model with the same dataset, or provide access to the model. In general. releasing code and data is often one good way to accomplish this, but reproducibility can also be provided via detailed instructions for how to replicate the results, access to a hosted model (e.g., in the case of a large language model), releasing of a model checkpoint, or other means that are appropriate to the research performed.
- While NeurIPS does not require releasing code, the conference does require all submissions to provide some reasonable avenue for reproducibility, which may depend on the nature of the contribution. For example

(a) If the contribution is primarily a new algorithm, the paper should make it clear how to reproduce that algorithm.

(b) If the contribution is primarily a new model architecture, the paper should describe the architecture clearly and fully.

(c) If the contribution is a new model (e.g., a large language model), then there should either be a way to access this model for reproducing the results or a way to reproduce the model (e.g., with an open-source dataset or instructions for how to construct the dataset).

(d) We recognize that reproducibility may be tricky in some cases, in which case authors are welcome to describe the particular way they provide for reproducibility. In the case of closed-source models, it may be that access to the model is limited in some way (e.g., to registered users), but it should be possible for other researchers to have some path to reproducing or verifying the results.

### 5. Open access to data and code

Question: Does the paper provide open access to the data and code, with sufficient instructions to faithfully reproduce the main experimental results, as described in supplemental material?

Answer: [Yes]

Justification: The code is publicly available at `https://github.com/snu-comparch/AdaTree`.

Guidelines:

- The answer [N/A] means that paper does not include experiments requiring code.
- Please see the NeurIPS code and data submission guidelines (`https://neurips.cc/public/guides/CodeSubmissionPolicy`) for more details.
- While we encourage the release of code and data, we understand that this might not be possible, so [No] is an acceptable answer. Papers cannot be rejected simply for not including code, unless this is central to the contribution (e.g., for a new open-source benchmark).
- The instructions should contain the exact command and environment needed to run to reproduce the results. See the NeurIPS code and data submission guidelines (`https://neurips.cc/public/guides/CodeSubmissionPolicy`) for more details.
- The authors should provide instructions on data access and preparation, including how to access the raw data, preprocessed data, intermediate data, and generated data, etc.
- The authors should provide scripts to reproduce all experimental results for the new proposed method and baselines. If only a subset of experiments are reproducible, they should state which ones are omitted from the script and why.
- At submission time, to preserve anonymity, the authors should release anonymized versions (if applicable).
- Providing as much information as possible in supplemental material (appended to the paper) is recommended, but including URLs to data and code is permitted.

### 6. Experimental setting/details

Question: Does the paper specify all the training and test details (e.g., data splits, hyperparameters, how they were chosen, type of optimizer) necessary to understand the results?

Answer: [Yes]

Justification: We discuss those details in Section 5.1 Setting.

Guidelines:

- The answer [N/A] means that the paper does not include experiments.
- The experimental setting should be presented in the core of the paper to a level of detail that is necessary to appreciate the results and make sense of them.
- The full details can be provided either with the code, in appendix, or as supplemental material.

### 7. Experiment statistical significance

Question: Does the paper report error bars suitably and correctly defined or other appropriate information about the statistical significance of the experiments?

Answer: [No]

Justification: The experimental results reported in the paper are all model execution time, which we conducted in an isolated GPU system. Thus, we observe almost no variance in the measured times and did not report related mean or standard deviations.

Guidelines:

- The answer [N/A] means that the paper does not include experiments.
- The authors should answer [Yes] if the results are accompanied by error bars, confidence intervals, or statistical significance tests, at least for the experiments that support the main claims of the paper.
- The factors of variability that the error bars are capturing should be clearly stated (for example, train/test split, initialization, random drawing of some parameter, or overall run with given experimental conditions).
- The method for calculating the error bars should be explained (closed form formula, call to a library function, bootstrap, etc.)
- The assumptions made should be given (e.g., Normally distributed errors).
- It should be clear whether the error bar is the standard deviation or the standard error of the mean.
- It is OK to report 1-sigma error bars, but one should state it. The authors should preferably report a 2-sigma error bar than state that they have a 96% CI, if the hypothesis of Normality of errors is not verified.
- For asymmetric distributions, the authors should be careful not to show in tables or figures symmetric error bars that would yield results that are out of range (e.g., negative error rates).
- If error bars are reported in tables or plots, the authors should explain in the text how they were calculated and reference the corresponding figures or tables in the text.

### 8. Experiments compute resources

Question: For each experiment, does the paper provide sufficient information on the computer resources (type of compute workers, memory, time of execution) needed to reproduce the experiments?

Answer: [Yes]

Justification: The experiments are conducted in a single GPU system, which we discuss in Section 5.1.

Guidelines:

- The answer [N/A] means that the paper does not include experiments.
- The paper should indicate the type of compute workers CPU or GPU, internal cluster, or cloud provider, including relevant memory and storage.
- The paper should provide the amount of compute required for each of the individual experimental runs as well as estimate the total compute.
- The paper should disclose whether the full research project required more compute than the experiments reported in the paper (e.g., preliminary or failed experiments that didn’t make it into the paper).

### 9. Code of ethics

Question: Does the research conducted in the paper conform, in every respect, with the NeurIPS Code of Ethics https://neurips.cc/public/EthicsGuidelines?

Answer: [Yes]

Justification: The research conforms with the NeurIPS Code of Ethics.

Guidelines:

- The answer [N/A] means that the authors have not reviewed the NeurIPS Code of Ethics.
- If the authors answer [No], they should explain the special circumstances that require a deviation from the Code of Ethics.
- The authors should make sure to preserve anonymity (e.g., if there is a special consideration due to laws or regulations in their jurisdiction).

### 10. Broader impacts

Question: Does the paper discuss both potential positive societal impacts and negative societal impacts of the work performed?

Answer: [N/A]

Justification: There is no societal impact of the work performed.

Guidelines:

- The answer [N/A] means that there is no societal impact of the work performed.
- If the authors answer [N/A] or [No], they should explain why their work has no societal impact or why the paper does not address societal impact.
- Examples of negative societal impacts include potential malicious or unintended uses (e.g., disinformation, generating fake profiles, surveillance), fairness considerations (e.g., deployment of technologies that could make decisions that unfairly impact specific groups), privacy considerations, and security considerations.
- The conference expects that many papers will be foundational research and not tied to particular applications, let alone deployments. However, if there is a direct path to any negative applications, the authors should point it out. For example, it is legitimate to point out that an improvement in the quality of generative models could be used to generate Deepfakes for disinformation. On the other hand, it is not needed to point out that a generic algorithm for optimizing neural networks could enable people to train models that generate Deepfakes faster.
- The authors should consider possible harms that could arise when the technology is being used as intended and functioning correctly, harms that could arise when the technology is being used as intended but gives incorrect results, and harms following from (intentional or unintentional) misuse of the technology.
- If there are negative societal impacts, the authors could also discuss possible mitigation strategies (e.g., gated release of models, providing defenses in addition to attacks, mechanisms for monitoring misuse, mechanisms to monitor how a system learns from feedback over time, improving the efficiency and accessibility of ML).

### 11. Safeguards

Question: Does the paper describe safeguards that have been put in place for responsible release of data or models that have a high risk for misuse (e.g., pre-trained language models, image generators, or scraped datasets)?

Answer: [N/A]

Justification: We do not release data or models.

Guidelines:

- The answer [N/A] means that the paper poses no such risks.
- Released models that have a high risk for misuse or dual-use should be released with necessary safeguards to allow for controlled use of the model, for example by requiring that users adhere to usage guidelines or restrictions to access the model or implementing safety filters.
- Datasets that have been scraped from the Internet could pose safety risks. The authors should describe how they avoided releasing unsafe images.
- We recognize that providing effective safeguards is challenging, and many papers do not require this, but we encourage authors to take this into account and make a best faith effort.

### 12. Licenses for existing assets

Question: Are the creators or original owners of assets (e.g., code, data, models), used in the paper, properly credited and are the license and terms of use explicitly mentioned and properly respected?

Answer: [Yes]

Justification: We properly referenced the codes or methods from a third party in Section 5.1.

Guidelines:

- The answer [N/A] means that the paper does not use existing assets.
- The authors should cite the original paper that produced the code package or dataset.
- The authors should state which version of the asset is used and, if possible, include a URL.
- The name of the license (e.g., CC-BY 4.0) should be included for each asset.
- For scraped data from a particular source (e.g., website), the copyright and terms of service of that source should be provided.
- If assets are released, the license, copyright information, and terms of use in the package should be provided. For popular datasets, `paperswithcode.com/datasets` has curated licenses for some datasets. Their licensing guide can help determine the license of a dataset.
- For existing datasets that are re-packaged, both the original license and the license of the derived asset (if it has changed) should be provided.
- If this information is not available online, the authors are encouraged to reach out to the asset’s creators.

### 13. New assets

Question: Are new assets introduced in the paper well documented and is the documentation provided alongside the assets?

Answer: [N/A]

Justification: This work does not release new assets.

Guidelines:

- The answer [N/A] means that the paper does not release new assets.
- Researchers should communicate the details of the dataset/code/model as part of their submissions via structured templates. This includes details about training, license, limitations, etc.
- The paper should discuss whether and how consent was obtained from people whose asset is used.
- At submission time, remember to anonymize your assets (if applicable). You can either create an anonymized URL or include an anonymized zip file.

### 14. Crowdsourcing and research with human subjects

Question: For crowdsourcing experiments and research with human subjects, does the paper include the full text of instructions given to participants and screenshots, if applicable, as well as details about compensation (if any)?

Answer: [N/A]

Justification: The paper does not involve crowdsourcing nor research with human subjects.

Guidelines:

- The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.
- Including this information in the supplemental material is fine, but if the main contribution of the paper involves human subjects, then as much detail as possible should be included in the main paper.
- According to the NeurIPS Code of Ethics, workers involved in data collection, curation, or other labor should be paid at least the minimum wage in the country of the data collector.

### 15. Institutional review board (IRB) approvals or equivalent for research with human subjects

Question: Does the paper describe potential risks incurred by study participants, whether such risks were disclosed to the subjects, and whether Institutional Review Board (IRB) approvals (or an equivalent approval/review based on the requirements of your country or institution) were obtained?

Answer: [N/A]

Justification: This paper does not involve research with human subjects.

Guidelines:

- The answer [N/A] means that the paper does not involve crowdsourcing nor research with human subjects.
- Depending on the country in which research is conducted, IRB approval (or equivalent) may be required for any human subjects research. If you obtained IRB approval, you should clearly state this in the paper.
- We recognize that the procedures for this may vary significantly between institutions and locations, and we expect authors to adhere to the NeurIPS Code of Ethics and the guidelines for their institution.
- For initial submissions, do not include any information that would break anonymity (if applicable), such as the institution conducting the review.

### 16. Declaration of LLM usage

Question: Does the paper describe the usage of LLMs if it is an important, original, or non-standard component of the core methods in this research? Note that if the LLM is used only for writing, editing, or formatting purposes and does not impact the core methodology, scientific rigor, or originality of the research, declaration is not required.

Answer: [N/A]

Justification: The core method development in this research does not involve LLMs as one of the components. Our work is about accelerating the LLM serving through the flexible use of speculative decoding technique. Thus, LLM only serves as the workload of our study. We describe the used LLMs in Section 5.1.

Guidelines:

- The answer [N/A] means that the core method development in this research does not involve LLMs as any important, original, or non-standard components.
- Please refer to our LLM policy in the NeurIPS handbook for what should or should not be described.
