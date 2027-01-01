# Opportunistic Expert Activation: Batch-Aware Expert Routing for Faster Decode Without Retraining

> **Paper metadata**
>
> - **Authors:** Costin-Andrei Oncescu, Qingyang Wu, Wai Tong Chung, Robert Wu, Bryan Gopal, Junxiong Wang, Tri Dao, Ben Athiwaratkun
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2025-11-04
> - **Identifier:** arXiv:2511.02237v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2511.02237v1)
> - **Ingest source:** `README/Papers/pdfs/opportunistic-expert-activation-batch-aware-expert-routing-for-faster-decode-without-retraining.pdf` ([PDF](https://arxiv.org/pdf/2511.02237))
> - **Source SHA-256:** `3dc80489c05460924a41326af34f833882197a2e70c99a9c7223d5f633b7386b`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [Ferry: Coordinated Expert Movement in Lossless Batched MoE Offloading](./ferry-coordinated-expert-movement-in-lossless-batched-moe-offloading.md) — Separate unchanged routing from expert-selection changes when amortizing reads.
- [XShare: Collaborative in-Batch Expert Sharing for Faster MoE Inference](./xshare-collaborative-in-batch-expert-sharing-for-faster-moe-inference.md) — Separate unchanged routing from expert-selection changes when amortizing reads.
- **Papers:** [AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding](./acceptmoe-commitment-weighted-self-sizing-verifier-expert-sets-for-efficient-moe.md) — cites this paper (arXiv:2511.02237)
- **Papers:** [BASE: Batch-Aware Selection of Experts Using Predicted Removal Error for Efficient MoE Decoding](./base-batch-aware-selection-of-experts-using-predicted-removal-error-for-efficient.md) — cites this paper (arXiv:2511.02237)
- **Papers:** [Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length](./speculative-decoding-for-mixture-of-experts-models-expert-bytes-kernel-bandwidth.md) — cites this paper (arXiv:2511.02237)

---

# Opportunistic Expert Activation: Batch-Aware Expert Routing for Faster Decode Without Retraining

**Costin-Andrei Oncescu**<sup>1 2</sup> **Qingyang Wu**<sup>2</sup> **Wai Tong Chung**<sup>2</sup> **Robert Wu**<sup>2</sup> **Bryan Gopal**<sup>2</sup> **Junxiong Wang**<sup>2</sup> **Tri Dao**<sup>3 2</sup> **Ben Athiwaratkun**<sup>2</sup>

<sup>1</sup>Harvard University. Part of the work was done when Costin was interning at Together AI. <sup>2</sup>Together AI <sup>3</sup>Princeton University. Correspondence to: Costin-Andrei Oncescu <concescu@g.harvard.edu>.

## Abstract

An increasing number of LLMs employ Mixture-of-Experts (MoE) architectures where the feed-forward layer is replaced by a pool of experts and each token only activates a small subset of them. During autoregressive generation, these models often enter a memory-bound regime even for moderate batch sizes because the average expert load grows more slowly than in an equivalent dense feedforward layer. Consequently, MoE latency is governed by the number of activated experts. We introduce a framework for **dynamically** re-routing token-to-expert mapping to lower this number (and thus, the decode latency) while preserving a comparable quality. Our best results use a **batch-aware routing** that works by having tokens **piggyback** experts that have already been loaded into memory due to being crucial to other tokens within the same batch. Empirically, we evaluate our method on the Qwen3-30B and Qwen3-235B models with a batch size of 16. Without any statistically significant loss in accuracy, our approach achieves latency reductions of 39% and 15% in the MoE layer decode latency, respectively.

## 1 Introduction

Mixture-of-Experts (MoE) architectures have contributed significantly to the state-of-the-art in language modeling (Liu et al., 2024a; Kimi Team et al., 2025; Yang et al., 2025a). They replace the feedforward layer with a pool of experts — smaller feedforward layers — and route each input to only a small subset of the pool. By employing this sparse and conditional computation, MoEs decouple model size from the computation cost, allowing for more amenable model scaling.

When deploying these models, serving frameworks (Kwon et al., 2023; Zheng et al., 2024) usually batch several requests and proceed in two steps: prefill and decode. During the prefill stage, prompts are processed together in parallel across sequence length, much as a normal forward pass would. Then, decoding is the process of sequentially (autoregressively) generating one new token at a time, in parallel across a batch. This stage has a lower arithmetic intensity than prefill and is often memory-bound (Rajbhandari et al., 2022), where runtime is limited by data movement bandwidth rather than arithmetic throughput.

Because decoding dominates serving time for long sequences and interactive workloads, reducing its latency directly improves user experience and cost efficiency.

**The problem.** During decode, it takes a larger batch size to get into a regime where experts are not memory-bound. This is because when each token activates *k* experts out of *N*, the average per-expert load increases only at a rate of *k/N* which is low by design in MoEs (e.g. 1/16 in Qwen3). Coupled with the arithmetic intensity being roughly 100–200 (NVIDIA, 2022), the sparsity factor *N/k* results in required batch sizes of order of thousands for MoEs to be in compute bound regime (e.g. ≈1.6k for Qwen3). Hence, for moderate batch sizes, the latency of an MoE layer is not dominated by the computational load of individual experts, but rather by the overhead of fetching the weights of all activated experts from the high-bandwidth memory (HBM) to the on-chip one (SRAM) (Rajbhandari et al., 2022). Consequently, latency becomes effectively linear in the number of unique activated experts, a number that can grow quickly with batch size in spite of each token activating only a few experts; this is because we need to activate the union of all these small sets of experts.

This paper introduces Opportunistic Expert Activation (OEA), a batch-aware routing framework designed to lower decode latency by explicitly minimizing the number of unique active experts per batch during inference. OEA operates without any model retraining and comprises two stages:

**Algorithm 1** Simplified OEA Routing Algorithm

1. **Input:** Token embeddings $x_{1..B}$, Initial number of experts per token $k$, Sorted expert indices $e_{i,j}$ for each token $i$ and rank $j$. Hyperparameter: $k_0$.
2. {Phase 1: Determine Baseline Experts}
3. **for** $i = 1$ **to** $B$ **do**
4. $S_i^{\mathrm{base}} \leftarrow \{e_{i,1}, \ldots, e_{i,k_0}\}$
5. **end for**
6. 
7. {Phase 2: Opportunistic Piggybacking}
8. $S^{\mathrm{base}} \leftarrow \bigcup_{i=1}^{B} S_i^{\mathrm{base}}$ {Union of all required experts}
9. **for** $i = 1$ **to** $B$ **do**
10. $S_i \leftarrow S_i^{\mathrm{base}}$ {Initialize final set with baseline}
11. **for** $j = k_0 + 1$ **to** $N$ **do**
12. **if** $|S_i| > k$ **then**
13. **break**
14. **end if**
15. **if** $e_{i,j} \in S^{\mathrm{base}}$ **then**
16. $S_i \leftarrow S_i \cup \{e_{i,j}\}$
17. **end if**
18. **end for**
19. **end for**
20. **Output:** Final expert sets $S_1, \ldots, S_B$

_Figure 1._ Mean MoE latency as a function of the number of activated experts within a decode batch. The average is computed over all layers and decode steps across a GPQA evaluation of the vanilla Qwen3-30B-A3B model.

1. Firstly, OEA sets a minimum quality baseline for each token by keeping the first few of its expert choices to guarantee crucial computations take place.

2. Then, OEA opportunistically augments this baseline by routing tokens to additional, lower-priority experts only if those experts already need to be loaded due to another token’s baseline requirement within the same batch.

This “piggybacking” mechanism allows the model to recover some of the performance that is potentially lost due to activating fewer experts, practically for free since it preserves the number of activated experts (and thus latency).

**Relation to Prior Work.** OEA is complementary to approaches that reduce the number of experts activated *per token* (Lu et al., 2024). In contrast, our piggybacking phase can be applied on top of such methods at no added cost. Moreover, unlike prior dynamic batch-aware routing strategies (Gupta et al., 2024), OEA guarantees a batch-independent quality baseline for every token, ensuring consistent per-token computation regardless of batch composition.

**Contributions** Our contributions are as follows:

- We formalize the MoE decode latency problem under a memory-bound roofline model, showing that reducing the number of unique active experts is the primary optimization target.
- We propose OEA, a dynamic routing algorithm that provides a tunable trade-off between model quality and system performance.
- We evaluate OEA on the Qwen3-30B and Qwen3-235B models, demonstrating its ability to substantially reduce the number of active experts and, consequently, MoE latency, while maintaining performance on both downstream tasks and language modeling perplexity. At a batch size of 16, OEA achieves latency reductions of 39% on the 30B model and 15% on the 235B model.

## 2 Background and Motivation

Modern state-of-the art MoE models such as Kimi K2 (Kimi Team et al., 2025), Deepseek-V3 (Liu et al., 2024a) and Qwen3 (Yang et al., 2025a) fundamentally incorporate the same setup (excluding potentially shared experts) popularized by Shazeer et al. (2017) — namely, they replace the feedforward layer of a transformer with sets of *N* experts $E_1, \ldots E_N : \mathbb{R}^D \to \mathbb{R}^D$ (where *D* is the embedding dimension) and a router scoring function $R : \mathbb{R}^D \to \Delta^N$ that assigns a normalized score $R(x)_i$ to each expert *i*. The output of the MoE module is then computed via:

$$\mathrm{moe}(x) = \sum_{i \in S} \frac{R(x)_i}{\sum_{j \in S} R(x)_j} E_i(x) \tag{1}$$

where $S = \mathrm{Top}_k(R(x))$ is the set of indices of top-*k* values of the router’s scores. The extra normalization factor is optional, but enabled in Qwen3, the model we evaluate. Henceforth, we use *B* for batch size.

Typically, serving these models is done by batching requests and proceeding in the following two stages:

1. The **prefill stage**, where activations and KV caches are computed for the prompts. This passes over entire prompts’ at once, thus increasing the effective (token) batch size (i.e., sequence length × batch size) of the MoE layers, resulting in heavier loads for each expert.

2. The (iterative) **decode stage** where, at a given decode step, exactly one token of each sequence in the batch is processed for next-token prediction. Crucially, the effective batch size passed to the MoE layers is now only equal to the batch size.

Note that the low effective (token) batch size seen during decoding is further exacerbated by the fact that the average expert load only increases at a rate of *k/N* per token. This raises the threshold batch size for reaching the compute-bound regime, implying that even moderately-sized batches can still result in memory-bounded experts. In this regime, the time to fetch expert’s weights from HBM into on-chip SRAM dominates the time needed to compute $E_i$’s outputs. Consequently, for each expert, latency depends primarily on whether it is activated at all: if no token is routed to it, its weights need not be fetched and thus incur no latency, whereas once it is activated and fetched, the marginal cost to serving additional tokens is negligible. Therefore, when experts are not executed in parallel, overall MoE latency scales with the number of activated experts.

To illustrate how quickly this quantity grows, consider, for example, a setting where each token activates *k* = 8 experts out of *N* = 128 total ones (as is the case for Qwen3). For a batch size of 16 tokens, any number of experts between 8 and 128 could be employed. Assuming uniform routing (which the models are trained to balance), the expected number of activated experts is $82^1$. Note that this represents an increase of up to 10× over a batch size of 1 (where the token only triggers *k* = 8 experts). This is not the case in non-MoE architectures where both a batch size of 1 and one of 16 would deem a memory-bound regime and thus incur a fixed one-time fetching cost.

<sup>1</sup>The exact formula is $N(1 - (1 - \frac{k}{N})^B)$ where *B* is the batch size.

In summary, reducing the number of activated experts directly targets the dominant term of MoE decode latency in the memory-bound regime. We cover the rest of the related work in Section 5 where we also put our method in perspective.

## 3 Our Framework

### 3.1 Latency and Number of Activated Experts

To formalize the argument introduced in Section 2, we adopt a simplified latency model for the computation performed by one expert. Let $f(n)$ represent the time it takes an expert to process *n* tokens and let it be given by $f(0) = 0$ and $f(n) = an + b$ for $n > 0$. Here, *b* is the cost of fetching the expert’s weights from the high-bandwidth memory (HBM) into on-chip SRAM, while *a* is the computation time it takes to process one token. It follows that the total latency of a whole MoE block is given by:

$$\sum_{i=1}^{N} f(\mathrm{cnt}_i) = \sum_{i=1}^{N} b \cdot \mathbf{1}_{\mathrm{cnt}_i > 0} + a \cdot \mathrm{cnt}_i = b \cdot T + a \cdot Bk \tag{2}$$

where $\mathrm{cnt}_i$ is the number of tokens routed to expert $E_i$; *T* is the number of experts that have at least one token routed to them; *B* is the batch size; *N* is the total number of experts; and *k* is the number of experts activated per token.

Equation 2 shows that the overall latency is given by a memory-bound term linear in the number of active experts *T* and a compute-bound term linear in the total computation load *Bk*. Whether we are in a compute- or memory-bound regime only indicates which of these terms dominates, but as a general statement, it directly follows that reducing *T* lowers the latency. If the loads $\mathrm{cnt}_i$ are small enough to be in a memory-bound regime (Rajbhandari et al., 2022), the total latency is dominated by *b · T* and thus we can expect almost proportional gains to the drop in *T*.

While this description is a simplification — it does not account for system-level effects such as kernel launch overhead, padding to equalize expert loads, or the use of optimized kernels like Grouped GEMM (Hejazi, 2024) — these factors do not alter the constraint. Grouped GEMM can improve efficiency by batching computations for different experts, but it still requires all activated expert weights to be loaded into on-chip memory, meaning the latency remains fundamentally tied to *T* in the memory-bound regime. We confirm this empirically (Figure 1).

Finally, note that $\mathrm{cnt}_i \le B$, since each token can route to an expert at most once; this holds for any potential rerouting as well. Furthermore, for the original top-*k* routing, if we are to further assume it to be uniform, it follows that $E[\mathrm{cnt}_i] = Bk/N$ which is much lower and thus increases the threshold for *B* to be in a compute-bound regime. We henceforth turn our focus on optimizing *T* and assume we are in a regime where this translates (as shown empirically) to lower overall latency.

To achieve this, we modify token routing during inference while preserving empirical performance. This approach is motivated by recent studies demonstrating the robustness of MoE models to re-routing (Li et al., 2025; Gupta et al., 2024). While several approaches have explored *static expert pruning* (Lu et al., 2024; Liu et al., 2024b) — permanently removing experts to save memory — this inevitably constrains the model’s capacity. In contrast, our goal is to develop methods that maintain a minimum level of performance in the worst case while enabling full recovery of the model’s original performance in the best case.

_Table 1._ Ablation across $k_0$: Benchmark accuracies for Phase 1 (pruned, top-$k_0$) vs simplified OEA routing (top-$k_0$+piggybacking) on Qwen3-30B-A3B. **Pruned** refers to using top $k_0$ experts per token, **OEA** does additional piggybacking and vanilla represents the default model. Results averaged over 4 runs. Setups that are no worse than vanilla (standard-error adjusted) are in bold.

| Benchmark | $k_0=3$ Pruned | $k_0=3$ OEA | $k_0=4$ Pruned | $k_0=4$ OEA | $k_0=5$ Pruned | $k_0=5$ OEA | $k_0=6$ Pruned | $k_0=6$ OEA | $k_0=7$ Pruned | $k_0=7$ OEA | VANILLA |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AIME24 | 51.2 | **80.0** | 75.8 | **81.9** | **80.6** | **81.5** | **80.2** | **80.8** | **82.5** | **78.5** | **80.4** |
| GPQA | 45.7 | **58.6** | 54.3 | **59.3** | 56.2 | **61.1** | 58.3 | **62.2** | **59.7** | **60.6** | **60.2** |
| LIVECODEBENCH | 37.4 | **61.2** | 58.2 | **62.7** | **63.2** | **62.0** | **63.1** | **63.1** | **63.0** | **62.5** | **62.1** |
| MATH 500 | 91.1 | **93.5** | **92.7** | **93.1** | **92.6** | **93.3** | **93.1** | **93.1** | **93.3** | **93.2** | **92.8** |

_Table 2._ Ablation across $k_0$: Benchmark accuracies for Phase 1 (pruned, top-$k_0$) and simplified OEA routing (top-$k_0$+piggybacking) on Qwen3-235B-A22B. **Pruned** refers to using top $k_0$ experts per token, **OEA** does additional piggybacking and vanilla represents the default model. Results averaged over 3 runs. Setups that are no worse than vanilla (standard-error adjusted) are in bold.

| Benchmark | $k_0=3$ Pruned | $k_0=3$ OEA | $k_0=4$ Pruned | $k_0=4$ OEA | $k_0=5$ Pruned | $k_0=5$ OEA | $k_0=6$ Pruned | $k_0=6$ OEA | VANILLA |
|---|---|---|---|---|---|---|---|---|---|
| AIME24 | 17.5 | 81.4 | 69.4 | 82.5 | 81.9 | **83.6** | 82.8 | **83.6** | **85.0** |
| GPQA | 43.8 | 66.3 | 56.4 | **67.7** | 60.6 | **67.5** | 64.1 | 67.5 | **68.4** |
| LIVECODEBENCH | 5.7 | 63.4 | 27.4 | 67.1 | 53.5 | 66.1 | 60.8 | 66.1 | **68.5** |
| MATH 500 | 80.9 | **94.4** | 93.3 | **94.8** | **94.5** | **94.7** | **94.5** | 94.3 | **94.7** |

### 3.2 The Proposed Routing Algorithm

**Why two algorithms?** While Algorithm 2 describes our method — OEA — in its *full generality*, following exhaustive experiments, we conclude that a *simplified* version of it, described in Algorithm 1, recovers its performance while requiring fewer hyperparameters. We hereby describe its most general form and then touch on how to simplify at the end of Section 4.1.

Following Section 3.1’s argument, OEA aims to minimize the number of activated experts *T* within a decode batch. Its core constraint is to ensure that the overall response quality, for any given sequence in the batch, does not significantly degrade. This motivates a two-stage approach that works by first establishing a quality baseline for each token *independently*, and then opportunistically recovering lost performance by exploiting the shared computation within the batch.

**Notation.** Suppose the *B* tokens in the batch are $x_1 \ldots x_B$, and that their sorted expert index scores are $e_{i,j}$ where $e_i$ is a permutation such that,

$$R(x_i)_{e_{i,1}} \ge R(x_i)_{e_{i,2}} \ge \cdots \ge R(x_i)_{e_{i,N}},$$

where $e_{i,j}$ represents the $j^{\mathrm{th}}$ expert choice of $i^{\mathrm{th}}$ token. In particular, the default router (as described in Section 2) routes token $x_i$ to experts in the set $\mathrm{Top}_k(R(x_i)) = \{e_{i,1}, \ldots, e_{i,k}\}$. Our target is to decide sets $S_1, \ldots, S_B \subseteq \{1, \ldots N\}$ where $S_i$ represents the set of experts that the $i^{\mathrm{th}}$ token routes to.

**Phase 1: Baseline expert selection.** The first phase guarantees a minimum foundation for each token, irrespective of how it is batched. For each token $x_i$, we create this baseline by activating the first $n_i$ experts, thus creating a base set of experts $S_i^{\mathrm{base}} = \{e_{i,1}, \ldots, e_{i,n_i}\}$. This is motivated by empirical findings that the top-ranked experts are disproportionately critical to output quality (Gupta et al., 2024). The number of base experts is determined by two hyperparameters: (1) a fixed upper bound $k_0 \in \{1 \ldots N\}$; and (2) a cumulative score $p \in (0, 1]$, following $n_i = \min(k_0, t_i)$ where $t_i$ is the minimum number of experts it takes to reach a cumulative mass of *p*, such that,

$$\sum_{j=1}^{t_i-1} R(x_i)_j < p \le \sum_{j=1}^{t_i} R(x_i)_j.$$

Intuitively, $t_i$ is a function of the normalized scores — it is defined exactly as in Huang et al. (2024a). While their work pretrained a model with a regularizer factor to ensure that $n_i$ is low on average, no such guarantee is assumed here. And thus, we decide to further cap $n_i$ by $k_0$. In general, it should never help to set $k_0 > k$ where *k* is the model’s default configuration. Finally, note that by setting $p = 1$, we essentially have a fixed $k_0$ and by setting $k_0 = N$, we practically have the top-*p* method of Huang et al. (2024a), so we generalize and abstract on both methods. We decided to adopt this approach to allow the number of experts to be adaptive to the router scores so that harder instances can demand more experts.

**Algorithm 2** OEA Routing Algorithm

1. **Input:** Token embeddings $x_{1..B}$, Router scores $R(x_i)$, Sorted expert indices $e_{i,j}$ for each token $i$ and rank $j$. Hyperparameters: $k_0, p, k^{\mathrm{max}}, \mathrm{maxP}$.
2. {Phase 1: Determine Baseline Experts}
3. **for** $i = 1$ **to** $B$ **do**
4. Find $t_i = \min\{t' \mid \sum_{j=1}^{t'} R(x_i)_{e_{i,j}} \ge p\}$
5. $n_i \leftarrow \min(k_0, t_i)$ {Number of baseline experts}
6. $S_i^{\mathrm{base}} \leftarrow \{e_{i,1}, \ldots, e_{i,n_i}\}$
7. **end for**
8. 
9. {Phase 2: Opportunistic Piggybacking}
10. $S^{\mathrm{base}} \leftarrow \bigcup_{i=1}^{B} S_i^{\mathrm{base}}$ {Union of all required experts}
11. **for** $i = 1$ **to** $B$ **do**
12. $S_i \leftarrow S_i^{\mathrm{base}}$ {Initialize final set with baseline}
13. **for** $j = n_i + 1$ **to** $\mathrm{maxP}$ **do**
14. **if** $|S_i| > k^{\mathrm{max}}$ **then**
15. **break**
16. **end if**
17. **if** $e_{i,j} \in S^{\mathrm{base}}$ **then**
18. $S_i \leftarrow S_i \cup \{e_{i,j}\}$
19. **end if**
20. **end for**
21. **end for**
22. **Output:** Final expert sets $S_1, \ldots, S_B$

This $(k_0, p)$-heuristic can select experts deemed critical to at least one token’s predictions, and therefore the set of all essential experts $S^{\mathrm{base}} = \bigcup_{i=1}^{B} S_i^{\mathrm{base}}$ to activate.

**Phase 2: Opportunistic piggybacking.** Instead of adding any new experts into the mix, this second phase opportunistically recovers some performance by allowing tokens to *piggyback* onto experts already included in $S^{\mathrm{base}}$, thus maintaining the number of activated experts $T = |S^{\mathrm{base}}|$. For each token *i*, we traverse experts in decreasing order of their scores and select those in $S^{\mathrm{base}}$ provided that (1) the number of selected experts does not exceed $k^{\mathrm{max}}$ and (2) the expert’s rank does not fall below a threshold position maxP. These constraints ensure that the selected experts do not degrade performance, either by over-diversifying expert usage or by selecting experts poorly aligned with the current token.

**Weighting after rerouting.** Once the routing sets $S_i$ are chosen, we keep the model’s original router scores and renormalize them following Equation (1). Intuitively, this preserves the model’s learned preferences among the experts we keep, while ensuring mixture weights still sum to 1.

Other choices like using the weights of top-*k* are possible, but we leave such optimization to future work.

## 4 Experimental Setup and Empirical Results

**Hardware and model.** Unless otherwise specified, all our experiments were performed on one NVIDIA H100 80GB GPU each, while using Qwen3-30B-A3B (Yang et al., 2025a) under bfloat16 precision. This model has 48 layers, each with *N* = 128 experts of which *k* = 8 are activated per token, 32 query heads and 4 KV heads, an embedding dimension of 2048 and per-expert hidden dimension of 768; each expert uses SwiGLU-based (Shazeer, 2020) feedforward network which entails 3 matrix multiplications of sizes 2048 × 768.

### 4.1 Cross-Entropy Experiments

**Motivation.** We use cross-entropy on a pretraining dataset as a granular proxy for the compound effect of our router intervention. We do this because:

- It is much cheaper to measure cross-entropy than downstream performance thanks to its parallel computation. Thus, we can perform a large hyperparameter sweep to determine the *optimal* setting of OEA. Based on these findings, we suggest a simplified version of OEA (Algorithm 1) that we then evaluate on standard benchmarks in Section 4.2.

- Unlike benchmarks, cross-entropy provides a more statistically reliable estimate of modeling quality since it provides dense, per-token signal rather than sparse, task-level evaluation.

**Dataset.** In the first round of experiments, we evaluated cross-entropy loss on a subset of the FineWeb-Edu dataset (Penedo et al., 2024), which we selected as a high-quality and diverse proxy since Qwen3’s pretraining data is not public. We randomly selected 2048 sequences, each containing at least 8192 tokens to ensure a fixed batch size across positions since OEA is sensitive by construction to batch size. In particular, a batch size of 1 deems the piggybacking redundant.

**Methodology.** We simulate *L* decoding steps (sequence length) but execute them efficiently in parallel. At step *t*, we form a batch from the *t*-th token of each sequence and run routing *only within that step*: both the Phase 1 pruning and Phase 2 piggybacking are computed using tokens that share the same position *t*. No information (experts or scores) is shared across different positions, so piggybacking never crosses decode steps. We then process all steps in parallel by grouping expert workloads post-routing, which yields the same routing decisions as true sequential decode while enabling a fast, batched implementation for measurement. Throughout this computation, we track the *average number of activated experts* across positions and layers, as well as *average cross-entropy*.

**Experiments.** The parallel speedup allows for a comprehensive sweep of hyperparameters: $k_0 \in \{4, 5, 6, 7, 8\}$, $k^{\mathrm{max}} \in \{7, 8, 9, 10, 11\}$, $p \in \{0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1\}$ and $\mathrm{maxP} \in \{8, 16, 32, 128\}$. On top of these, we also considered stopping after Phase 1 (for the same ranges of $k_0, p$) and forgoing the piggybacking — we refer to this as *Phase 1* or *pruned* routing. For each such routing algorithm, we swept $B \in \{8, 16, 32, 64\}$. We used 128 sequences and the full length of 8192 for *B* = 8 and cut sequence length by half for every batch doubling to keep the activation memory fixed and able to fit in the memory of a GPU. We also doubled the number of sequences for every batch doubling to keep the overall number of tokens fixed at 1M.

Equipped with these runs, we can investigate the effects of our design choices. There are four degrees of freedom corresponding to the four hyperparameters: $k_0$ and *p* determine the pruning extent while $k^{\mathrm{max}}$ and maxP control whether adding an extra expert starts hurting.<sup>2</sup>

<sup>2</sup>Note that setting $p = 1$ is equivalent to not using it at all and so is the case for $\mathrm{maxP} = 128$.

**Ablations.** For each experiment, we define its performance as a trade-off between cross-entropy and the average number of activated experts — the objective is to minimize both. To assess the effect of each hyperparameter value on performance, we plot the Pareto frontier of all experiments conducted with that value. As our purpose is to limit cross-entropy degradation, we plot the increase in cross-entropy with respect to a vanilla MoE and track across runs. Furthermore, as a lot of runs present negligible differences in cross-entropy and average number of activated experts, we round the increase in cross-entropy to the closest multiple of 0.005 and the average number of activated experts to the closest multiple of 0.1 to avoid crowding the plots.

**Piggybacking gains.** Since our algorithm’s core addition over a form of adaptive pruning is the piggybacking phase, the salient question is whether Phase 2 truly adds value: we answer this in the affirmative, as shown in Figure 2. We find three consistent patterns regarding hyperparameter choice. The ablation plots corresponding to them are available in the Appendix A.

1. **Using** *p* < 1 **does not help.** Setting *p* = 1 (equivalent to using top-$k_0$ in Phase 1) performs on par with *p* < 1 (Figure 9). This holds across both OEA and the partial “pruned” (Phase 1 only) case. We considered employing a top-*p* scheme to allow the choice of base quality to be a function of the router scores, but there is no significant marginal gain from this adaptivity.

2. $k^{\mathrm{max}} = k$ **works best.** Interestingly, we find that bounding the number of experts per token at exactly *k* works better than both smaller and larger choices (Figure 7). Naturally, one expects more experts to help but interestingly, using $k^{\mathrm{max}} = 9$ experts does not really improve above $k^{\mathrm{max}} = 8$; in fact, further increasing to $k^{\mathrm{max}} = 10, 11$ actually results in degradation.

3. **Setting** $\mathrm{maxP} < N$ **does not help.** Our ablation over maxP (Figure 6) shows that refraining from piggybacking onto an activated expert due to it being too far down a token’s preference list is detrimental for the optimal values of $k^{\mathrm{max}}$. It is worth noting that maxP could only make a difference when we do not have $k^{\mathrm{max}}$ activated experts in the top-maxP preferences of a token, which becomes less likely with the increase in *B* (and thus $|S^{\mathrm{base}}|$). Finally, one important consequence of maxP = 8 strictly hurting is proving that using out-of-policy experts confers a strict advantage. This is contrary to the thesis that those experts are not trained to be useful for this one token.

**Simplifying OEA** Putting these together, we conclude that we can drop the usage of top-*p* in Phase 1 and that of maxP in Phase 2, as well as set $k^{\mathrm{max}}$ to be *k*. This leaves us with a simplified version of the OEA routing which is presented in Algorithm 1. Figure 3 shows that our hyperparameter findings are jointly consistent, suggesting the simplified algorithm to be as performant as its general counterpart. A major benefit is therefore the reduced cost of hyperparameter sweeps prior to deploying the model: $k_0$ itself controls both the guaranteed baseline quality and the drop in activated experts.

_Figure 2._ The y-axis shows the cross-entropy delta relative to the baseline (lower left is better). The two types of dots correspond to the Pareto frontiers of pruned and OEA experiments at batch size *B* = 16. OEA consistently performs better.

_Figure 3._ The y-axis shows the cross-entropy delta relative to the baseline (lower left is better). The two types of dots correspond to the Pareto frontiers of simplified OEA and the rest of experiments at batch size *B* = 16. Simplified OEA performs comparably to the best hyperparameter choices.

### 4.2 Downstream Evaluations

**Qwen3-235B-A22B model.** We benchmark our approach on both the Qwen3-30B and Qwen3-235B-A22B models. The latter doubles the number of layers (96), embedding dimension (4096) and expert hidden dimension (1536) while the same attention head configuration top-8/128 routing. All experiments are performed under tensor parallelism across 8 H100 GPUs within a single HGX H100 node interconnected via NVSwitch (18 NVLink per GPU pair).

**Setup.** We conducted downstream evaluation on four benchmarks: AIME 24, MATH 500 (Hendrycks et al., 2021), GPQA (Rein et al., 2024) and LiveCodeBench (Jain et al., 2024). All accuracy reported is an average over four runs of each for Qwen3-30B (and three runs for Qwen3-235B), with the exception of AIME 24 which we evaluate four times more runs (since it only has 30 data points and, thus, higher variance). For all runs, we use a temperature of 0.6, top-*p* sampling with *p* = 0.95 and generate up to 32768 tokens. We integrate our router into the SGLang framework (Zheng et al., 2024). For each run, we track the batch size, number of activated experts and the latency for every layer and decode step. Note that, throughout the serving process, batch size can and does vary as requests are finished, enqueued or retracted. Since our routing algorithm only benefits latency in moderate batch size regimes, we use it only during decode, not prefill.

**Experiments.** Informed by our findings from Section 4.1, we only used the recommended settings and thus only tried the simplified algorithm (1) parameterized only by $k_0$. We tested all values of $k_0 \in \{3, 4, 5, 6, 7\}$ on Qwen3-30B, and all except $k_0 = 7$ on Qwen3-235B due to computational constraints. We also evaluated post-Phase 1 (pruned) routing (as in Section 4.1) for the same set of $k_0$ values. As batch size cannot be fixed in SGLang, we use its `--max-running-requests` option to set a maximum batch size. We could not do this for a batch size of 32 due to the large KV cache size, so we report OEA numbers for a batch size bounded at 16.

**Piggybacking gains.** Tables 1 and 2 report the average performances of the pruned (Phase 1) approach, of the simplified OEA, and of the base model ($k_0$=8) for the 30B and 235B model, respectively. We find that:

- **Qwen3-30B** : Across all benchmarks, except GPQA, using top-5 rather than top-8 experts does not make a statistically significant difference.<sup>3</sup> However, further lowering it to 4 and 3 starts showing substantial degradation. OEA manages to recover lost performance even for $k_0 = 3$ while fundamentally not incurring any extra cost over its pruned counterpart; this is the marginal gain of piggybacking and our main contribution.

- **Qwen3-235B** : In the basic pruning setup, performance drops sharply at $k_0 = 5$ falling below the base model by 15% on LiveCodeBench, 8% on GPQA. In contrast, OEA at $k_0 = 5$ maintains performance on all benchmarks except for LiveCodeBench where its accuracy declines slightly by 2%.

<sup>3</sup>A result $\mu \pm \mathrm{se}$ is considered standard-error adjusted worse than $\mu_{\mathrm{vanilla}} \pm \mathrm{se}_{\mathrm{vanilla}}$ when $\mu + \mathrm{se} < \mu_{\mathrm{vanilla}} - \mathrm{se}_{\mathrm{vanilla}}$

**Relationship between latency and the number of activated experts.** The central hypothesis of this work (introduced in Section 3.1) is that for moderate batch sizes, the MoE latency scales linearly with the number of activated experts. To confirm this, we tracked all the (*T*, latency) pairs obtained at all decode steps and all layers. Figure 1 shows the average latency for a fixed number of activated experts across the whole GPQA run of the vanilla Qwen3-30B model (across decode steps and layers); the standard errors are all less than $2 \cdot 10^{-4}$ indicating that latency is well predicted by these means. Since the MoE module itself was left unchanged, this trend is independent of the routing strategy. Strikingly, the linear trend fits regression at $R^2 > 0.99$, thus affirming the thesis of this work: latency is linearly controlled by the number of activated experts.

**Latency gains via reducing active experts.** Building on the above, we examine how OEA’s reduced expert activation translates to practical latency reductions. For the Qwen3-30B model, Table 4 reports the average number of active experts (aggregated over layers and decode steps) as a function of $k_0$, with $k_0 = 3$ halving the number of activated experts. As shown in Table 3, this corresponds to latency reductions of 39% for $k_0 = 3$ and 23% for $k_0 = 5$. For Qwen3-235B, the results in Table 5 show a 15% speedup at $k_0 = 5$; we attribute this smaller relative reduction to the additional overhead of tensor parallel’s all-reduce.

## 5 Related Work

The challenge of optimizing MoE inference latency is an active area of research (Liu et al., 2024c). OEA builds upon lessons from works on alternative routing mechanisms, architectural innovations, and other dynamic inference-time strategies, while distinguishing in several ways.

### 5.1 Foundational MoE Routing and Its System-Level Challenges

The modern MoE paradigm in Transformers was established by Shazeer et al. with the Sparsely-Gated MoE layer (2017), which employs a trainable gating network to route each token to a top-*k* subset of experts. Their goal was to decouple the model parameters from the computational cost of training to enable scaling of larger LLMs.

However, this approach introduces significant systems-level challenges. The most notable is **load imbalance** (where the router ends up favoring a subset of “popular” experts) leads to router collapse, leaving other experts and their associated parameters and hardware underutilized. To address this matter, load-balancing losses are employed during training (Shazeer et al., 2017; Fedus et al., 2022; Liu et al., 2024a).

More central to our work are the issues that arise in batched inference for large sparsity. Serving systems (Kwon et al., 2023; Zheng et al., 2024) rely on batching to achieve high throughput, but this forces the activation of the union of all experts selected by any token in the batch, quickly negating MoE’s sparsity and deeming MoE layers to be memory-bound for moderate batch sizes.

### 5.2 Alternative Routing and Architectural Paradigms

To address these fundamental issues, paradigms going beyond token-centric top-*k* routing have been explored.

**Expert choice routing.** Zhou et al. (2022) inverted the selection logic, allowing each expert to select its top-*k* preferred tokens from the batch. This is an inherently batch-aware mechanism that guarantees perfect load balancing by design, eliminating the need for auxiliary losses. While it enables a variable number of experts per token, its purpose is optimizing throughput via load balancing rather than minimizing the number of active experts to reduce latency.

**Architectural solutions (shared experts).** Models like DeepSeek-V3 (Liu et al., 2024a) and Kimi K2 (Kimi Team et al., 2025) incorporate a hybrid architecture with both “routed” and “shared” experts. The shared experts process every token in the batch, providing a form of guaranteed computational reused core. This allows for system co-optimization, such as hiding communication latency behind the shared expert’s computation. Such approaches represent a static design solution to shared computation, contrasting with our dynamic, runtime approach that requires no architectural modifications.

### 5.3 Dynamic Inference-Time Optimizations

OEA best fits under the paradigm of dynamic, inference-time optimizations that modify MoE behavior without retraining. Such approaches are crucially different from static pruning methods that permanently remove experts they expect to not be crucial to performance. While effective for compression, the behavior of the dropped experts cannot be recovered if a token depended on them. Such issues could in principle be mitigated by making exclusion decisions adaptive to the batch, although then the model size cannot be reduced.

**Token-centric dynamic skipping.** One category of dynamic methods operates on a per-token basis. Lu et al. (2024) proposed dynamically skipping a secondary expert if its router score is significantly lower than the primary one, saving computation on a per-token basis. Similarly, the Online Dynamic Pruning (ODP) technique identifies less important tokens and assigns them fewer experts (Huang et al., 2024b). These methods are not explicitly batch-aware and thus miss opportunities for shared computation.

**Expert offloading and prefetching.** In environments that are memory constrained environments, model weights are stored on CPU and offloaded on a need basis. Systems like Pre-gated MoE (Hwang et al., 2024) employ predictive prefetching, where information from the current layer is used to anticipate and pre-load experts for the next layer while the current layer’s computation is underway. These systems optimize for memory transfer costs across time (inter-batch), whereas our method optimizes for computational reuse within a single batch.

**Comparison to related work.** The most closely related work is Lynx, a framework that also uses a batch-aware routing to reduce active experts (Gupta et al., 2024). They employ a fundamentally different, subtractive approach: first the union of experts that would normally be activated is computed; then, the least popular among these experts are dropped. Crucially, this risks removing an expert that, while unpopular across the batch, is critical to a single token’s accuracy. In contrast, OEA is an additive and opportunistic framework. It first guarantees the critical computation for every token, ensuring a baseline quality. It then opportunistically augments this baseline by “piggybacking” on experts that are already active, recovering model capacity at *zero* additional latency cost. This additive approach provides a more robust trade-off between performance and accuracy, particularly for modern models with a high number of activated experts (*k* > 2), where the hierarchical importance of experts observed by Lynx may be less pronounced. Finally, note that our piggybacking phase can be added to any routing-changing approach (static or dynamic) — including Lynx — to gain free quality recovery.

## 6 Discussion

**Effect of batch distribution.** OEA’s effectiveness depends strongly on the tokens’ distribution within a batch. When tokens come from similar distributions, they tend to overlapping experts resulting in a smaller $S^{\mathrm{base}}$ which limits piggybacking’s gains. This is the regime that our benchmarks represent, making the reported performance a conservative estimate. In contrast, the cross-entropy experiments in Section 4.1 correspond to a more diverse token distribution which enlarges $S^{\mathrm{base}}$ and allows piggybacking to recover more of the base model’s performance.

**A note on padding.** During our experiments, under default configuration of SGLang, we noticed the average number of tokens (and average latency) in batches of size 7 exceed that of batches of size 8, which was counter-intuitive. This is because SGLang captures CUDA Graphs for a set of batch-sizes and when it needs to process a certain batch size *B*, it looks up the smallest $B' > B$ that has been captured and pads the batch up to size $B'$. While for classic feedforward networks and attention, the specific contents of the batch do not influence the kernel’s runtime, this is not the case for MoEs, especially under the memory-bound batch regime we operate. What happened was that the padding token activated on average more experts “out-of-distribution” (that were not activated by real tokens already) than an $8^{\mathrm{th}}$ realistic one would. Thus this seemingly inoffensive padding ended up costing more than processing an extra real token, when it should ideally not add any more experts. In our experiments we simply fixed this by capturing CUDA Graphs up to size 16 (thus ensuring no padding), but we do make the general note that there is value in adding a padding mask and using it to zero out the padding tokens’ expert choices.

## 7 Conclusion and Future Directions

In this work, we introduce OEA, a new expert routing algorithm targeting the problem of memory-bound MoE decoding under moderate batch sizes. OEA achieves this by reducing the number of activated experts per decode batch. To do this, it first activates a few top experts per token deemed crucial to its performance and then opportunistically piggybacks some more that were crucial to other tokens in the batch. This approach results in MoE latency speed-ups of 39% and 15% for the Qwen3-30B and Qwen3-235B models, respectively, without statistically significant degradation in benchmark accuracy.

_Table 3._ Average MoE layer latency (in microseconds) when using **simplified OEA** (top-$k_0$ + piggybacking) on Qwen3-30B-A3B.

| Benchmark | $k_0=3$ | $k_0=4$ | $k_0=5$ | $k_0=6$ | $k_0=7$ | VANILLA |
|---|---|---|---|---|---|---|
| AIME24 | 97.9 | 110.5 | 122.0 | 138.4 | 147.4 | 158.0 |
| GPQA | 111.0 | 125.4 | 143.2 | 159.0 | 172.5 | 184.1 |
| LIVECODEBENCH | 102.7 | 117.1 | 132.2 | 146.5 | 157.3 | 170.8 |
| MATH 500 | 115.6 | 130.4 | 146.7 | 161.5 | 174.7 | 189.9 |
| AVERAGE | 106.8 | 120.9 | 136.0 | 151.3 | 163.0 | 175.7 |
| NORMALIZED AVERAGE | 0.61 | 0.69 | 0.77 | 0.86 | 0.93 | 1.00 |

_Table 4._ Average number of activated experts when using **simplified OEA** (top-$k_0$ + piggybacking) on Qwen3-30B-A3B.

| Benchmark | $k_0=3$ | $k_0=4$ | $k_0=5$ | $k_0=6$ | $k_0=7$ | VANILLA |
|---|---|---|---|---|---|---|
| AIME24 | 22.2 | 26.5 | 30.5 | 36.0 | 39.2 | 43.0 |
| GPQA | 26.5 | 31.4 | 37.5 | 42.9 | 47.6 | 51.6 |
| LIVECODEBENCH | 23.8 | 28.7 | 33.9 | 38.7 | 42.5 | 47.2 |
| MATH 500 | 27.9 | 33.0 | 38.6 | 43.7 | 48.3 | 53.5 |
| AVERAGE | 25.1 | 29.9 | 35.1 | 40.3 | 44.4 | 48.8 |
| NORMALIZED AVERAGE | 0.51 | 0.61 | 0.72 | 0.83 | 0.91 | 1.00 |

_Table 5._ Average MoE layer latency (in microseconds), including *all-reduce* when using simplified OEA (top-$k_0$ + piggybacking) on Qwen3-235B-A22B.

| Benchmark | $k_0=3$ | $k_0=4$ | $k_0=5$ | $k_0=6$ | VANILLA |
|---|---|---|---|---|---|
| AIME24 | 86.4 | 92.6 | 98.8 | 105.7 | 118.4 |
| GPQA | 86.7 | 93.8 | 99.5 | 104.7 | 116.0 |
| LIVECODEBENCH | 88.2 | 95.3 | 102.8 | 108.6 | 121.1 |
| MATH 500 | 89.6 | 97.4 | 104.4 | 108.7 | 122.2 |
| AVERAGE | 87.7 | 94.8 | 101.4 | 106.9 | 119.4 |
| NORMALIZED AVERAGE | 0.73 | 0.79 | 0.85 | 0.90 | 1.00 |

**Batch adaptivity.** The cross-entropy’s analysis (Figure 5d) shows negligible degradation at *B* = 64. Larger batches naturally increase $S^{\mathrm{base}}$, enabling piggybacking to approximate the original routing more closely. This observation suggests an approach where the routing scheme is a function of the batch-size (e.g. using a bigger (safer) $k_0$ at a lower batch size). We leave determining such batch-size-dependent $k_0$-choice as an open problem.

**Extension to expert parallelism.** Although OEA assumes experts are not executed in parallel, adapting to the expert-parallel setting is possible — the latency is then driven by the *maximum* number of activated experts per machine. Hence, one immediate equivalent to our method is to do piggybacking independently on each machine while potentially increasing $k_0$ in the machines that activate fewer experts (have a smaller $S^{\mathrm{base}}$).

**Layer heterogeneity.** Empirically, we observe that the average number of active experts varies significantly across layers. This, coupled with previous empirical findings (Gupta et al., 2024; Yang et al., 2025b), suggests that adapting our method’s hyperparameters independently for each layer could further improve its performance.

**Routing robustness and model co-designing.** At its core, our method relies on pretrained models’ routing being robust to slight changes. Therefore, further understanding or quantifying the routing robustness limits, or even having models’ pretraining be co-designed with this purpose in mind could further increase router flexibility and thus improve OEA’s scope. This includes tackling the challenge mentioned in Section 3.2 of how to adapt expert weights when expert routing is modified.

## References

- Fedus, W., Zoph, B., and Shazeer, N. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *Journal of Machine Learning Research*, 23(120):1–39, 2022.

- Gupta, V., Sinha, K., Gavrilovska, A., and Iyer, A. P. Lynx: Enabling efficient moe inference through dynamic batch-aware expert selection. *arXiv preprint arXiv:2411.08982*, 2024.

- Hejazi, B. Introducing grouped gemm apis in cublas and more performance updates. https://developer.nvidia.com/blog/introducing-grouped-gemm-apis-in-cublas-and-more-performance-updates/, June 2024. NVIDIA Developer Blog, June 12, 2024.

- Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. Measuring mathematical problem solving with the math dataset. *arXiv preprint arXiv:2103.03874*, 2021.

- Huang, Q., An, Z., Zhuang, N., Tao, M., Zhang, C., Jin, Y., Xu, K., Chen, L., Huang, S., and Feng, Y. Harder tasks need more experts: Dynamic routing in moe models. *arXiv preprint arXiv:2403.07652*, 2024a.

- Huang, W., Liao, Y., Liu, J., He, R., Tan, H., Zhang, S., Li, H., Liu, S., and Qi, X. Mixture compressor for mixture-of-experts llms gains more. *arXiv preprint arXiv:2410.06270*, 2024b.

- Hwang, R., Wei, J., Cao, S., Hwang, C., Tang, X., Cao, T., and Yang, M. Pre-gated moe: An algorithm-system co-design for fast and scalable mixture-of-expert inference. In *2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)*, pp. 1018–1031. IEEE, 2024.

- Jain, N., Han, K., Gu, A., Li, W.-D., Yan, F., Zhang, T., Wang, S., Solar-Lezama, A., Sen, K., and Stoica, I. Livecodebench: Holistic and contamination free evaluation of large language models for code. *arXiv preprint arXiv:2403.07974*, 2024.

- Kimi Team, Bai, Y., Bao, Y., Chen, G., Chen, J., Chen, N., Chen, R., Chen, Y., Chen, Y., Chen, Y., et al. Kimi K2: Open agentic intelligence. *arXiv preprint arXiv:2507.20534*, 2025.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the 29th symposium on operating systems principles*, pp. 611–626, 2023.

- Li, Z., Li, Z., and Zhou, T. R2-t2: Re-routing in test-time for multimodal mixture-of-experts. *arXiv preprint arXiv:2502.20395*, 2025.

- Liu, A., Feng, B., Xue, B., Wang, B., Wu, B., Lu, C., Zhao, C., Deng, C., Zhang, C., Ruan, C., et al. Deepseek-v3 technical report. *arXiv preprint arXiv:2412.19437*, 2024a.

- Liu, E., Zhu, J., Lin, Z., Ning, X., Blaschko, M. B., Yan, S., Dai, G., Yang, H., and Wang, Y. Efficient expert pruning for sparse mixture-of-experts language models: Enhancing performance and reducing inference costs. *arXiv preprint arXiv:2407.00945*, 2024b.

- Liu, J., Tang, P., Wang, W., Ren, Y., Hou, X., Heng, P.-A., Guo, M., and Li, C. A survey on inference optimization techniques for mixture of experts models. *arXiv preprint arXiv:2412.14219*, 2024c.

- Lu, X., Liu, Q., Xu, Y., Zhou, A., Huang, S., Zhang, B., Yan, J., and Li, H. Not all experts are equal: Efficient expert pruning and skipping for mixture-of-experts large language models. *arXiv preprint arXiv:2402.14800*, 2024.

- NVIDIA. H100 tensor core gpu architecture white paper. Technical report, NVIDIA Corporation, 2022. URL https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c.

- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C. A., Von Werra, L., Wolf, T., et al. The fineweb datasets: Decanting the web for the finest text data at scale. *Advances in Neural Information Processing Systems*, 37:30811–30849, 2024.

- Rajbhandari, S., Li, C., Yao, Z., Zhang, M., Aminabadi, R. Y., Awan, A. A., Rasley, J., and He, Y. Deepspeed-moe: Advancing mixture-of-experts inference and training to power next-generation ai scale. In *International conference on machine learning*, pp. 18332–18346. PMLR, 2022.

- Rein, D., Hou, B. L., Stickland, A. C., Petty, J., Pang, R. Y., Dirani, J., Michael, J., and Bowman, S. R. Gpqa: A graduate-level google-proof q&a benchmark. In *First Conference on Language Modeling*, 2024.

- Shazeer, N. Glu variants improve transformer. *arXiv preprint arXiv:2002.05202*, 2020.

- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., and Dean, J. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *arXiv preprint arXiv:1701.06538*, 2017.

- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., et al. Qwen3 technical report. *arXiv preprint arXiv:2505.09388*, 2025a.

- Yang, H., Shi, L., Li, Q., Li, Z., Wang, P., Du, B., Shen, M., and Zhao, H. Faster moe llm inference for extremely large models. *arXiv preprint arXiv:2505.03531*, 2025b.

- Zheng, L., Yin, L., Xie, Z., Sun, C. L., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., et al. Sglang: Efficient execution of structured language model programs. *Advances in neural information processing systems*, 37:62557–62583, 2024.

- Zhou, Y., Lei, T., Liu, H., Du, N., Huang, Y., Zhao, V., Dai, A. M., Le, Q. V., Laudon, J., et al. Mixture-of-experts with expert choice routing. *Advances in Neural Information Processing Systems*, 35:7103–7114, 2022.

## Appendix A More Benchmark Results

Tables 6 and 8 show the benchmark accuracies of *simplified OEA* together *with the standard errors* across the 4 Qwen3-30B, respectively 3 Qwen3-235B runs.

Tables 7 and 9 show the benchmark accuracies for the *pruned* routers (top-$k_0$) *with the standard errors* across the 4 Qwen3-30B, respectively, 3 Qwen3-235B runs.

Furthermore, Table 10 shows the average number of activated experts while using simplified OEA routing on Qwen3-235B.

For the Qwen3-235B model, we report, in Figure 4, the average latency (across decode steps and layers) for a fixed number of activated experts across a complete run of GPQA.

## Appendix B Cross Entropy Ablation Plots

### B.1 Pruned vs OEA ablation

We performed ablations for all batch sizes showing the Pareto frontier of OEA-based experiments in contrast to simple pruning (based on phase 1). The results are shown in Figure 5 and confirm the piggybacking’s (phase 2) gains.

### B.2 Ablation over maxP

Pareto frontiers corresponding to each of the values of maxP are displayed in Figure 6 for all batch sizes *B* and support the fact that maxP = 128 is optimal while maxP = 8 is strictly worse.

_Table 6._ Ablation across $k_0$: Benchmark accuracies, *standard error included*, of **simplified OEA** routing (top-$k_0$+piggybacking) on Qwen3-30B-A3B. Vanilla represents the default model.

| Benchmark | $k_0=3$ | $k_0=4$ | $k_0=5$ | $k_0=6$ | $k_0=7$ | VANILLA |
|---|---|---|---|---|---|---|
| AIME24 | 80.0 ± 0.59 | 81.9 ± 0.71 | 81.5 ± 0.62 | 80.8 ± 0.90 | 78.5 ± 1.33 | 80.4 ± 0.99 |
| GPQA | 58.6 ± 1.22 | 59.3 ± 0.15 | 61.1 ± 1.69 | 62.2 ± 0.56 | 60.6 ± 0.36 | 60.2 ± 0.83 |
| LIVECODEBENCH | 61.2 ± 0.94 | 62.7 ± 0.53 | 62.0 ± 0.33 | 63.1 ± 0.57 | 62.5 ± 0.47 | 62.1 ± 0.94 |
| MATH 500 | 93.5 ± 0.29 | 93.1 ± 0.29 | 93.3 ± 0.27 | 93.1 ± 0.30 | 93.2 ± 0.08 | 92.8 ± 0.22 |

_Table 7._ Ablation across $k_0$: Benchmark accuracies, *standard error included*, of **pruned** routing (top-$k_0$) on Qwen3-30B-A3B. Vanilla represents the default model.

| Benchmark | $k_0=3$ | $k_0=4$ | $k_0=5$ | $k_0=6$ | $k_0=7$ | VANILLA |
|---|---|---|---|---|---|---|
| AIME24 | 51.2 ± 1.42 | 75.8 ± 0.83 | 80.6 ± 0.86 | 80.2 ± 0.40 | 82.5 ± 0.83 | 80.4 ± 0.99 |
| GPQA | 45.7 ± 0.84 | 54.3 ± 0.53 | 56.2 ± 0.43 | 58.3 ± 0.25 | 59.7 ± 2.01 | 60.2 ± 0.83 |
| LIVECODEBENCH | 37.4 ± 0.83 | 58.2 ± 1.41 | 63.2 ± 0.95 | 63.1 ± 0.76 | 63.0 ± 0.77 | 62.1 ± 0.94 |
| MATH 500 | 91.1 ± 0.37 | 92.7 ± 0.26 | 92.6 ± 0.13 | 93.1 ± 0.29 | 93.3 ± 0.26 | 92.8 ± 0.22 |

### B.3 Ablation over $k^{\mathrm{max}}$

Ablations over the value of $k^{\mathrm{max}}$ are depicted in Figure 7, with a different Pareto frontier computed for each $k^{\mathrm{max}}$. Note that $k^{\mathrm{max}} = 8$ and $k^{\mathrm{max}} = 9$ perform comparably with others being strictly worse.

### B.4 Simplified OEA contrasted with other settings

Figure 8 contrasts the Pareto frontier of simplified OEA (Algorithm 1) with all the other settings (pruned and general OEA together). It shows no meaningful trade-off losses.

### B.5 Ablation over *p*

We grouped experiments by whether *p* = 1 (thus having a static $k_0$ core experts per token) or *p* < 1, as well as whether they use a pruned (phase-1) routing or an OEA-based routing. Pareto frontiers for these 4 groups are depicted in Figure 9. Note that within both pruned and OEA, it consistently holds that *p* = 1 approximately recovers performance of *p* < 1.

_Figure 4._ Mean MoE latency as a function of the number of activated experts within a decode batch. The average is computed over all layers and decode steps across a GPQA evaluation of the vanilla Qwen3-235B-A22B model (under a tensor parallel degree of 8).

_Table 8._ Ablation across $k_0$: Benchmark accuracies, *standard error included*, of **simplified OEA** routing (top-$k_0$+piggybacking) on Qwen3-235B-A22B. Vanilla represents the default model.

| Benchmark | $k_0=3$ | $k_0=4$ | $k_0=5$ | $k_0=6$ | VANILLA |
|---|---|---|---|---|---|
| AIME24 | 81.4 ± 1.21 | 82.5 ± 0.48 | 83.6 ± 1.39 | 83.6 ± 1.11 | 85.0 ± 0.96 |
| GPQA | 66.3 ± 0.67 | 67.7 ± 1.05 | 67.5 ± 0.67 | 67.5 ± 0.45 | 68.4 ± 0.34 |
| LIVECODEBENCH | 63.4 ± 0.75 | 67.1 ± 0.73 | 66.1 ± 0.63 | 66.1 ± 0.12 | 68.5 ± 0.21 |
| MATH 500 | 94.4 ± 0.46 | 94.8 ± 0.31 | 94.7 ± 0.13 | 94.3 ± 0.18 | 94.7 ± 0.18 |

_Table 9._ Ablation across $k_0$: Benchmark accuracies, *standard error included*, of **pruned** routing (top-$k_0$) on Qwen3-235B-A22B. Vanilla represents the default model.

| Benchmark | $k_0=3$ | $k_0=4$ | $k_0=5$ | $k_0=6$ | VANILLA |
|---|---|---|---|---|---|
| AIME24 | 17.5 ± 0.96 | 69.4 ± 0.73 | 81.9 ± 1.39 | 82.8 ± 1.21 | 85.0 ± 0.96 |
| GPQA | 43.8 ± 0.61 | 56.4 ± 0.73 | 60.6 ± 1.54 | 64.1 ± 1.01 | 68.4 ± 0.34 |
| LIVECODEBENCH | 5.7 ± 0.72 | 27.4 ± 1.19 | 53.5 ± 0.73 | 60.8 ± 0.24 | 68.5 ± 0.21 |
| MATH 500 | 80.9 ± 0.18 | 93.3 ± 0.27 | 94.5 ± 0.44 | 94.5 ± 0.18 | 94.7 ± 0.18 |

_Table 10._ Average number of activated experts when using **simplified OEA** (top-$k_0$ + piggybacking) on Qwen3-235B-A22B.

| Benchmark | $k_0=3$ | $k_0=4$ | $k_0=5$ | $k_0=6$ | VANILLA |
|---|---|---|---|---|---|
| AIME24 | 27.5 | 32.9 | 38.4 | 43.9 | 53.2 |
| GPQA | 27.4 | 33.3 | 38.6 | 43.1 | 51.6 |
| LIVECODEBENCH | 28.8 | 34.9 | 41.2 | 45.8 | 55.1 |
| MATH 500 | 29.6 | 36.2 | 42.4 | 46.2 | 56.0 |
| AVERAGE | 28.3 | 34.4 | 40.2 | 44.7 | 54.0 |
| NORMALIZED AVERAGE | 0.53 | 0.64 | 0.74 | 0.83 | 1.00 |

_Figure 5._ The y-axis shows the cross-entropy delta relative to the baseline (lower left is better). The two types of dots correspond to the Pareto frontiers of pruned and OEA experiments at all batch-sizes *B*. OEA consistently performs better.

_Figure 6._ The y-axis shows the cross-entropy delta relative to the baseline (lower left is better). The four types of dots correspond to the Pareto frontiers of experiments using different values of maxP. maxP consistently performs best, whereas maxP = 8 is strictly worse than it.

_Figure 7._ The y-axis shows the cross-entropy delta relative to the baseline (lower left is better). The five types of dots correspond to the Pareto frontiers experiments using different values of $k^{\mathrm{max}}$. $k^{\mathrm{max}} \in \{8, 9\}$ perform best while all others perform strictly worse.

_Figure 8._ The y-axis shows the cross-entropy delta relative to the baseline (lower left is better). The two types of dots correspond to the Pareto frontiers of simplified OEA and the rest of experiments at all batch-sizes *B*. Simplified OEA performs comparably to the best hyperparameter choices.

_Figure 9._ The y-axis shows the cross-entropy delta relative to the baseline (lower left is better). We split dots as per the legend (by whether *p* = 1 and whether they use pruned or OEA-based routings) and report the Pareto frontiers of each group for all batch sizes *B*. Always using *p* = 1 does not compromise substantial performance within either group.
