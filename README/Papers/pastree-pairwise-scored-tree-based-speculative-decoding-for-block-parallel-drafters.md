# PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters

> **Paper metadata**
>
> - **Authors:** Soohyun Cha, Joonseok Oh, Jungwon Lee, Eunji Jeong, Jijoong Moon
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-23
> - **Identifier:** arXiv:2612.38485v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.38485v1)
> - **Ingest source:** `README/Papers/pdfs/pastree-pairwise-scored-tree-based-speculative-decoding-for-block-parallel-drafters.pdf` ([PDF](https://arxiv.org/pdf/2612.38485))
> - **Source SHA-256:** `0c69783af270d18b1ce9361887763e6427d3e0bcff72704e3a42bbd9a3da5404`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [The Budget Decides the Drafter: Cross-Entropy Rates for Speculative Decoding](./the-budget-decides-the-drafter-cross-entropy-rates-for-speculative-decoding.md) — Charge each extra branch to a fixed proposal and verification budget.
- [TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding](./treespark-calibrated-load-adaptive-draft-trees-for-semi-autoregressive-speculative.md) — Charge each extra branch to a fixed proposal and verification budget.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [ReplaySSM: Cache SSM Inputs, Not State](./replayssm-cache-ssm-inputs-not-state.md) — cited in references (arXiv:2610.13778)
- **Papers:** [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](./specla-efficient-speculative-decoding-for-linear-attention-models.md) — cited in references (arXiv:2607.16673)
- **Papers:** [Cost-Aware Diffusion Draft Trees for Speculative Decoding](./cost-aware-diffusion-draft-trees-for-speculative-decoding.md) — cited in references (arXiv:2606.01813)

---

# PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters

Soohyun Cha<sup>1</sup> Joonseok Oh<sup>1</sup> Jungwon Lee<sup>1</sup> Eunji Jeong<sup>1</sup> Jijoong Moon<sup>1</sup>

<sup>1</sup>Samsung Research, Samsung Electronics. Correspondence to: Soohyun Cha <soohyun.cha@samsung.com>, Jijoong Moon <jijoong.moon@samsung.com>.

Preprint.

## Abstract

Block diffusion drafters have emerged as the state of the art for speculative decoding due to their low drafting overhead, but extending them to tree-structured candidates is non-trivial. Unlike autoregressive drafters, they predict a block of tokens *in parallel* rather than conditioning each token on the preceding one. Existing work thus builds trees using *marginal* probabilities, which we find suboptimal, since the ranking of candidates at each position remains the same regardless of the preceding token. We observe that recent block diffusion drafters include modules that score adjacent token pairs, and these scores can serve as a first-order *approximate conditional* probability that ranks candidates more accurately. Based on this observation, we propose PASTree, a training-free, pairwise-scored tree-based speculative decoding framework that scores tree nodes with this approximate probability. On the system side, we find that higher acceptance lengths do not directly translate into speedup in production serving frameworks due to non-negligible tree verification overhead. PASTree therefore also optimizes the two key verification operations, attention and gated delta net, by exploiting the tree topology. We implement PASTree in SGLang and evaluate it across various models, datasets, and hardware platforms. In our main evaluation, it achieves 1.17× and 1.14× average speedup over the state-of-the-art chain- and tree-based baselines, respectively, by both improving acceptance length and reducing verification overhead with tree-aware kernels.

## 1 Introduction

LLM workloads increasingly generate long outputs, as applications involve multi-turn interactions (Yang et al., 2024a) and models perform reasoning as an inherent feature (OpenAI, 2025; Qwen Team, 2025; DeepSeek-AI, 2025). As outputs grow longer, the decode phase, in which the LLM generates tokens in an autoregressive manner, dominates the end-to-end inference time. The decode phase is bounded by memory bandwidth, since all weights and key-value (KV) cache must be loaded from off-chip memory to generate a single token. Beyond data centers, there is also growing demand to run LLMs around the 30B scale on desktop computers (e.g., DGX Spark (NVIDIA, 2025)) for local agents, where a single user is served at a small batch size. The bandwidth bottleneck is more severe on those devices, which offer much lower memory bandwidth than data center GPUs.

Speculative decoding (Leviathan et al., 2023; Chen et al., 2023) alleviates this bottleneck by quickly proposing multiple candidate tokens with a lightweight draft model and verifying them in parallel with the original target model. Among various draft models, block diffusion drafters (Chen et al., 2026; Cheng et al., 2026; Inco AI, 2026) have recently emerged as the state of the art, generating an *entire block* of candidate tokens in a single forward pass, which reduces the drafting time. To increase the acceptance length, recent work organizes these candidates into a tree structure (Ringel & Romano, 2026; Oh et al., 2026).

However, we find that existing tree decoding for block diffusion drafters leaves room for improvement in both which candidate nodes are selected for the tree (*algorithm*) and how the tree’s algorithmic gain, namely higher acceptance length, translates into end-to-end speedup (*system*).

On the algorithmic side, existing approaches score each candidate token by its *marginal* probability, so the ranking of child candidates remains the same regardless of the parent token, as shown in Figure 1(a). We instead repurpose the normalized output of the drafter’s pair scoring module as a first-order *approximate conditional* probability of each candidate given its parent. This approximation ranks child candidates more accurately, making the tree more likely to include the correct token, as shown in Figure 1(b).

On the system side, we find that the increased acceptance length of a tree does not directly translate into end-to-end speedup in a production serving framework, since verification, which accounts for the largest share of execution time (Liu et al., 2026), incurs additional overhead in two key operations: attention and gated delta net (GDN), a linear attention layer increasingly adopted in recent open-weight models. We observe that a large part of this overhead comes not from their inherent compute cost but from implementations that do not exploit the tree topology. We therefore optimize both kernels accordingly: for attention, we load the custom mask only for the tree part rather than the entire context, and for GDN, we bound the number of sequential steps by the tree depth rather than the number of tokens.

Combining these, we propose PASTree, a **PA**irwise-**S**cored **Tree**-based speculative decoding framework that models the pairwise relationship between adjacent draft tokens when selecting candidate nodes for the tree and efficiently verifies the resulting tree with tree-aware kernels.

*Figure 1.* Tree node selection of DDTree and PASTree under the same budget of 8. The number below each node is its path score.

We implement PASTree in SGLang and evaluate it across various models, datasets, and hardware platforms. In our main evaluation, PASTree achieves 4.50× average speedup over autoregressive decoding. Compared to the state-of-the-art chain- and tree-based baselines, it achieves 1.17× and 1.14× average speedup, respectively, by both improving acceptance length and reducing verification overhead.

To summarize, our contributions are as follows:

- We propose a pairwise-scored tree node selection algorithm that scores each node using the output of the drafter’s pair scoring module, repurposed as a first-order approximate conditional probability.

- We propose efficient tree-aware verification kernels for attention and GDN operations.

- We implement PASTree in SGLang and evaluate it across various models, datasets, and hardware platforms, showing 1.14× average speedup over the best baseline in our main evaluation.

## 2 Background

### 2.1 Block Diffusion-Based Speculative Decoding

**Speculative Decoding** Speculative decoding (Leviathan et al., 2023; Chen et al., 2023) accelerates generative LLM inference by using a lightweight draft model to propose multiple candidate tokens and then verifying them in parallel with the target model in a single pass. Since only the candidates that match the target model’s output are accepted, it guarantees lossless acceleration without changing the output quality.

**Block Diffusion-Based Draft Model** Recently, block diffusion-based draft models have emerged as an alternative to autoregressive draft models (Li et al., 2024a; 2025). Instead of executing the draft model multiple times sequentially, DFlash (Chen et al., 2026) generates an entire block of draft tokens in a *single forward pass* using a block diffusion backbone. This parallel drafting reduces drafting overhead and, in turn, enables higher acceptance length under the same drafting time. DSpark (Cheng et al., 2026) appends a first-order Markov head to a DFlash-style block diffusion backbone, which adds a bias to the logit of each token based on the preceding token. DFlash-2 (Inco AI, 2026) achieves the state-of-the-art acceptance length by introducing local convolution and appending a path selector, which scores adjacent token pairs.

### 2.2 Tree-Structured Drafting

**In Autoregressive Draft Models** Prior work on autoregressive draft models organizes candidate tokens into a tree topology, which improves acceptance length by allowing more tokens to be verified in a single pass. Instead of a fixed tree topology (Li et al., 2024a; Miao et al., 2024; Chen et al., 2024), the state-of-the-art tree construction algorithm (Li et al., 2024b) selectively expands tree branches from the most probable draft tokens at runtime. During verification, the target model applies a tree attention mask so that each token attends only to its ancestors.

**In Block Diffusion-Based Draft Models** However, tree construction algorithms designed for autoregressive draft models *cannot* be directly applied to block diffusion-based draft models. This is because these draft models generate logits for all token positions within a block in parallel, so each position’s probability is a *marginal* probability rather than one conditioned on all tokens sampled at previous positions. Consequently, branch expansion from position $p$ to $p+1$ cannot be determined based on the conditional probability $P[t_{p+1} \mid t_0, \ldots, t_p]$, since it is never computed. Existing work (Ringel & Romano, 2026; Oh et al., 2026) builds the tree by greedily adding the highest-scoring candidate, where each candidate’s score is the product of the *marginal* probabilities along its path from the root.

We discuss further related work in Section A.1.

### 2.3 Efficient Implementation of Gated Delta Net

Recent open-weight models, such as the Qwen3.5 family (Qwen Team, 2026), mix gated delta net (GDN) (Yang et al., 2025) layers with attention layers. GDN inherently updates per-token state in a *recurrent* manner, and this sequential characteristic does not match well with GPUs with powerful parallel compute capability. Due to this gap, several implementation variants have been proposed to leverage parallelism depending on the *number of input tokens*, and on whether the tokens are *speculative or not*.

#### 2.3.1 Chunkwise Parallel Computation

In the *prefill* phase, serving frameworks adopt a chunkwise parallel implementation (Yang et al., 2024b).

The recurrent state update at each token is given by

$$S_t = \left(I - k_t k_t^\top\right) S_{t-1} + k_t v_t^\top, \tag{1}$$

where we omit the gating term $g$ and step size $\beta$ for brevity. Within a chunk of size $C$ and assuming a zero initial state, Eq. (1) can be unrolled by defining $u_t$ such that

$$S_t = \sum_{i=1}^{t} k_i u_i^\top. \tag{2}$$

Substituting Eq. (2) into Eq. (1) yields a vector-level equation for $u_t$ in terms of only the preceding factors,

$$u_t + \sum_{i=1}^{t-1}\left(k_t^\top k_i\right) u_i = v_t. \tag{3}$$

Solving for $u_t$ for all $t$ in the chunk reduces to a single lower-triangular linear system

$$(I + L)U = V, \tag{4}$$

where $L_{ij} = k_i^\top k_j$ for $j < i$ and 0 otherwise, and $U, V \in \mathbb{R}^{C \times d_v}$ stack the per-token $u_t^\top$ and $v_t^\top$ rows. Once $U$ is obtained, both the *final state* and all *per-token outputs* follow from a small number of matrix multiplications.

On the other hand, in the *decode* phase, Eq. (1) is computed straightforwardly.

#### 2.3.2 Replaying Accepted Tokens in Speculative Decoding

In speculative decoding, which tokens are accepted is unknown until the forward pass completes. A naive implementation is to store the state for *every* drafted token so that it can be rolled back to any of them. However, this per-token state write-back to off-chip memory becomes a bottleneck, since each state is a $d_k \times d_v$ matrix, typically kept in FP32.

ReplaySSM (Liou et al., 2026) avoids this by caching the raw per-token activations (e.g., $\mathbf{k}_t$ and $\mathbf{v}_t$, which are BF16 vectors) instead of intermediate states, and reconstructing (i.e., *replaying*) the state only for the accepted tokens. Serving frameworks adopt ReplaySSM for chain-structured speculative decoding.

#### 2.3.3 Existing GDN Implementation for Verifying Trees

A tree differs from a chain in that a node only attends to its ancestors rather than to all tokens of the preceding indices.

SpecLA (Wang et al., 2026) accounts for this by replacing the causal mask with an *ancestor mask* when constructing $\mathbf{L}$ in Eq. (4). However, it does not find chunkwise parallelism over the tree to be the best solution, since the associated setup overhead is *not amortized* well at typical tree sizes. It instead decomposes the tree into chains that share no nodes with one another and computes each chain sequentially.

## 3 Motivation and Opportunity

Existing work, such as DDTree (Ringel & Romano, 2026), ranks candidates by marginal probability, which ignores that a child token’s likelihood depends on which parent is selected. We first illustrate this limitation with an intuitive example (Section 3.1) and show that simply enlarging the tree cannot be a fundamental solution (Section 3.2).

Instead, we explore an algorithmic opportunity in the pair scoring module included in recent block diffusion drafters (e.g., the path selector of DFlash-2 and the Markov head of DSpark). Since this module scores *adjacent* token pairs, it captures the parent-child dependency and can be reused for tree node scoring (Section 3.3). Unless otherwise specified, we use DFlash-2 as it is the state-of-the-art drafter, and thus describe our approach with its path selector. We discuss the extension to DSpark in Section A.5 to show that our approach is not specific to DFlash-2.

In addition, we observe that verifying trees incurs non-negligible overhead in a production serving framework, which prevents the algorithmic gain of a tree from fully translating into end-to-end serving performance. We find that much of this overhead stems from kernel implementations that do not exploit the tree topology (Section 3.4).

### 3.1 Marginal Probabilities Lead to Suboptimal Trees

As discussed in Section 2.2, the block diffusion drafter’s output at position $p+1$ approximates a marginal probability that averages over all candidate parent tokens at position $p$. Consequently, every tree node at position $p$ is assigned the *same* ranking of children, regardless of which token it *actually* holds. This implicitly assumes that the next token does not depend on the preceding one. In natural language, however, the next token often *depends* strongly on the preceding one.

Figure 1(a) illustrates this with the prompt “. . . Science was shaped by Isaac Newton, Charles Darwin,”. As shown in Figure 1(a), the last verified token is a comma (“,”), and the target model’s reference is “Marie Curie,”. At position 2, the drafter assigns *Einstein* a much higher marginal probability (0.74) than *Curie* (0.11), since *Einstein* follows the more likely *Albert*. Because every parent shares this ranking, DDTree selects *Einstein* under *Marie* as well, spending half of the budget on the incompatible pairs *Albert Curie* and *Marie Einstein*. The correct child *Curie* under *Marie* is explored but never selected, as its path score (0.04) falls below that of every selected node, so only *Marie* is accepted.

### 3.2 Increasing the Tree Size Is Not Always Free

**Acceptance Length Does Not Grow Linearly** Even though using the marginal probability is suboptimal, a tree achieves a higher acceptance length than a chain, since it verifies more candidates at once. As shown in Figure 2, the acceptance length of such trees (e.g., DDTree) increases as the tree size grows. However, this gain diminishes quickly as the size grows further.

**Verifying a Tree Is Not Always Free** From another perspective, verifying a larger tree is no longer free beyond a certain point. To quantify this, we measure the execution time of GEMM, one of the most representative operations in verification, with varying numbers of input tokens.

As shown in Figure 3, on H100, GEMM time remains nearly flat up to 72 tokens, as GEMM stays bandwidth-bound, and rises only to about 1.1× from 80 tokens. On DGX Spark, the transition occurs slightly earlier and much more sharply, reaching about 1.4× at 72 tokens and 1.6× from 88 tokens. These transition points depend on both the hardware and the GEMM kernel implementation.

*Figure 2.* Acceptance length of DDTree with varying tree sizes. For size 16, we report the DFlash-2 chain of length 16.

*Figure 3.* GEMM execution time, normalized to that of a single token, with varying numbers of input tokens on H100 and DGX Spark.

Therefore, enlarging the tree is a platform-dependent *bonus* for a given tree construction algorithm. To consistently improve performance under a fixed tree size, the improvement must start from the *algorithm* itself (i.e., which candidate nodes are selected).

### 3.3 Reusing the Pair Scoring Module

**Path Selector Module in DFlash-2** DFlash-2 augments DFlash with a *path selector* module that scores each pair of candidate tokens at adjacent positions, capturing their dependency. Specifically, given a candidate token $T_{t-1}$ at position $t-1$ and a candidate token $T_t$ at position $t$, the path selector computes a pair score as follows:

$$S_t(T_{t-1}, T_t) = U_t(T_t) + \left\langle A(T_{t-1}) \odot H(h_t), B(T_t) \right\rangle, \tag{5}$$

where $U_t(T_t)$ is the drafter’s logit for $T_t$, $A$ and $B$ are learned token embeddings, $H$ is a learned projection, $h_t$ is the drafter’s hidden state at position $t$, $\odot$ denotes elementwise multiplication, and $\langle \cdot, \cdot \rangle$ denotes the inner product.

DFlash-2 uses this score to construct a chain by greedily appending the highest-scoring successor at each position.

**Approximate Conditional Probabilities** Let $T_1, \ldots, T_c$ denote the tokens that are already verified, and let $T_{c+1}, \ldots, T_{c+b}$ denote the draft tokens predicted in parallel within the block, where $b$ is the block size of the drafter.

The target model decodes autoregressively and thus computes the *true conditional* probability $P[T_t \mid T_1, \ldots, T_{t-1}]$. The block diffusion draft model, on the other hand, predicts the entire block in parallel, so it produces $P[T_{c+k} \mid T_1, \ldots, T_c]$ for the $k$-th position within the block, the marginal probability with respect to the *intra-block predecessors* $T_{c+1}, \ldots, T_{c+k-1}$.

While we cannot compute the true conditional probability, we can *approximate* it by leveraging the pair score between all adjacent positions. Applying softmax to $S_{c+k}(T_{c+k-1}, T_{c+k})$ over all candidates at position $c+k$, we can *repurpose* the result as a first-order approximate conditional probability, $P[T_{c+k} \mid T_1, \ldots, T_c, T_{c+k-1}]$. Although it does not capture dependencies on non-adjacent intra-block predecessors, it additionally conditions on the immediate predecessor, and is thus closer to the true conditional probability than the marginal one.

*Figure 4.* Top-*k* recall rate under the two scoring metrics (*k* = 4). At each position, the target model’s token serves as the gold reference, and the pair score is computed with the gold token at the preceding position. We use 20 samples from MT-Bench.

**Effectiveness of the Approximation** To quantify how well the normalized pair score serves as an approximate conditional probability, we measure the top-*k* recall rate at each draft position using two scoring metrics, the marginal probability and our first-order approximation. It is defined as how often the reference token, generated by the target model, is included among the top-*k* candidates when ranked by a given metric. Assuming that nodes are greedily appended to the tree in order of their score, this metric serves as a *rough proxy* for how often a tree of a given budget could include the correct token.

As shown in Figure 4, the top-*k* recall rate diminishes as the block position increases for both scoring metrics. This is intuitive, since a later position is farther from the already-decoded tokens, and thus has more preceding draft tokens that it is *not conditioned* on. Nevertheless, the recall rate under the approximate conditional probability decreases *more slowly* than that under the marginal one by additionally conditioning on the immediate predecessor. For example, at position 7, it remains around 0.6, while that under the marginal probability falls to around 0.45.

To summarize, ranking draft tokens with our approximation yields a better-ranked candidate pool than with the marginal probability under the same budget (i.e., the same *k* in Figure 4), suggesting headroom for selecting better nodes under the same budget.

### 3.4 Non-Negligible Tree Verification Overhead

The fundamental assumption behind speculative decoding is that verifying multiple tokens at once adds *negligible* cost, since the decode phase is bandwidth-bound. However, this assumption does not hold in a production serving framework for two key operations: attention and GDN. To quantify this, we measure the execution time of each operation.

*Table 1.* Attention execution time for Muse-Glimmer-30B, normalized to autoregressive decoding. We use a chain length of 16 and a tree size of 48, as in our evaluation.

| Context Length | 4K | 16K | 64K |
|---|---|---|---|
| Chain | 1.2 | 1.2 | 1.3 |
| Tree | 2.2 | 3.2 | 6.0 |

*Table 2.* Normalized GDN execution time (relative to autoregressive decoding) for Qwen3.8-27B.

| Num. Input Tokens | 1 | 16 | 32 | 48 |
|---|---|---|---|---|
| Normalized Time | 1.0 | 6.2 | 8.8 | 11.5 |

**Attention with Tree Mask** First, we compare attention for autoregressive decoding, a chain, and a tree.

As shown in Table 1, the chain takes only up to 1.3× the time of autoregressive decoding. In contrast, the tree takes 2.2× at 4K, and this grows to 6.0× as the context grows.

**Gated Delta Net (GDN)** Second, we compare GDN for autoregressive decoding and trees of varying sizes. As shown in Table 2, the execution time of GDN grows steadily with the number of tokens, reaching 6.2× that of autoregressive decoding for 16 tokens and 11.5× for 48 tokens. Thus, unlike the matrix multiplications in Section 3.2, GDN does not remain nearly free even at small tree sizes.

**Opportunity for Kernel Optimizations** We observe that a substantial part of the overhead of both operations comes from their implementation rather than their inherent computation. For attention, each tree token serves as a query and attends to the context, which consists of the *history* (i.e., the already-verified tokens) and the tree tokens. The existing kernel loads a custom mask over the entire context, even though the mask over the history is trivial since every tree token attends to the entire history. For GDN, existing implementations compute the states sequentially, underutilizing the parallel compute resources. Both observations suggest room for improvement by exploiting the tree topology.

## 4 PASTree: Pairwise-Scored Tree-Based Speculative Decoding

We propose PASTree, an end-to-end pairwise-scored tree-based speculative decoding framework that addresses both inefficiencies identified in Section 3: how accurately candidates are selected for the tree, and how efficiently the tree is verified. First, PASTree selects candidate nodes for the tree by scoring and ranking them with first-order approximate conditional probabilities (Section 4.1). Second, it verifies the tree with tree-aware attention and GDN kernels to actually translate the algorithmic gain into serving performance (Section 4.2).

### 4.1 Pairwise-Scored Tree Node Selection

**Tree Construction via Max-Heap Expansion** Following existing work (Ringel & Romano, 2026), PASTree constructs the tree via max-heap expansion, which greedily adds the candidate with the highest score to the tree at each step. Specifically, it maintains a max-heap where the cumulative score over its path from the root serves as the key for each node, and at each step pops the top candidate and adds it to the tree. It then pushes two new candidates onto the heap: the next-ranked sibling of the added node (width expansion) and its top-1 ranked child (depth expansion).

We provide the full procedure in Algorithm 1 (Section A.2).

**Scoring with Approximate Conditional Probability** The root node corresponds to the last verified token, and each node at depth $t$ corresponds to a candidate token $T_t \in C_t$ for the $t$-th draft position. Here, $C_t$ is the set of top-$K$ tokens at position $t$ ranked by the drafter’s logit $U_t$, where we use $K = 16$ as computing pair scores over the entire vocabulary is costly.

Both the ranking and the heap key in the max-heap expansion are determined by the normalized pair score $s(T_{t-1}, T_t) \in (0, 1]$: child nodes are ranked in descending order of $s$, and the heap key of a node is the product of $s$ along the path from the root. Compared to existing work, PASTree computes $s$ as follows:

$$s(T_{t-1}, T_t) = \begin{cases} \frac{\exp U_t(T_t)}{\sum_{T' \in \mathcal{V}} \exp U_t(T')} & \text{(marginal)} \\ \frac{\exp S_t(T_{t-1}, T_t)}{\sum_{T' \in C_t} \exp S_t(T_{t-1}, T')} & \text{(PASTREE)} \end{cases} \tag{6}$$

Existing approaches apply softmax to the drafter’s logit $U_t$ over the vocabulary $\mathcal{V}$, independently of the parent. In contrast, PASTree computes the pair score between the parent token $T_{t-1}$ and each candidate in $C_t$ ($S_t$ in Eq. (5)), and applies softmax to these pair scores to obtain the first-order approximate conditional probability. As a result, the children are ranked differently depending on the parent.

**Implementation** Although the number of candidate paths grows exponentially as children are expanded along depth, each pair score only involves *two adjacent positions*, so it is enough to compute the *K × K* (e.g., $K = 16$) scores for every adjacent position pair, yielding only $D \cdot K^2$ scores in total, where $D$ is the depth. We therefore compute all of them in a batch on the GPU, transfer them to the host, and normalize and rank every parent’s children with one vectorized softmax and sort, so that tree construction only performs table lookups.

**A Walk-Through Example** Figure 1(b) revisits the same example under the same budget of 8. Each parent at position 1 now has its own ranking of children: *Albert* is followed by *Einstein*, but *Marie* by *Curie* (0.99). PASTree thus selects *Curie* under *Marie*, completing the correct path “*Marie Curie,*”, while the incompatible pairs are explored but not selected. As a result, every selected branch forms a coherent continuation, and all three draft tokens are accepted instead of one.

### 4.2 Kernel Support for Efficient Tree Verification

Verifying tree-shaped candidates requires the target model to run tree-specific variants of its key operations. We present practical kernel optimizations for two such operations: attention and gated delta net (GDN).

#### 4.2.1 Efficient Masking in Tree Attention

Tree verification requires a custom attention mask, since each node must attend only to its ancestors, rather than to all tokens at preceding positions.

**Implementation** Existing kernels (e.g., FlashInfer (Ye et al., 2025)) support this via a custom-mask API that expects a mask over the *entire* context of shape $[N_{\text{tree}}, N_c + N_{\text{tree}}]$, where $N_{\text{tree}}$ is the tree size and $N_c$ is the length of the already-verified history. This is wasteful, however, since every tree node *always* attends to the entire history regardless of the tree topology. The mask is non-trivial only within the tree part, so the effective mask size is $[N_{\text{tree}}, N_{\text{tree}}]$, not $[N_{\text{tree}}, N_c + N_{\text{tree}}]$.

We address this by modifying the kernel to generate and load the mask *only* for the tree part, reusing the existing mask-free path for attention over the history. This eliminates the mask processing over the history, whose cost scales with the context length.

While we implement it on top of FlashInfer, the underlying idea of generating and loading the mask only for the tree part is applicable to other attention kernels (Dao, 2024; Shah et al., 2024; Kwon et al., 2023).

**Microbenchmark** To quantify the benefit of our mask-efficient attention kernel, we measure the execution time of the attention layers while varying the context length in three settings: (1) *Chain*; (2) *Tree with Full Mask*, the existing kernel; and (3) *Tree with Efficient Mask*, our proposed kernel.

As shown in Figure 5, our kernel consistently reduces the execution time, achieving a 1.2× speedup at 2K and up to 2.1× at 64K. The speedup grows with the context length, since the mask unnecessarily loaded by the existing kernel scales with the context length. The remaining gap between the tree and the chain comes from the larger number of query tokens attending to the entire history, which is inherent to verifying more tokens.

*Figure 5.* Execution time of the attention layers with varying context lengths. We use a chain length of 16 and a tree size of 48. We measure with Muse-Glimmer-30B on H100.

#### 4.2.2 Inverse-Free Parallelized GDN for Trees

**Leveraging the Tree Topology** SpecLA (Wang et al., 2026) finds chunkwise parallelism inefficient for trees, since the overhead of the triangular solve is not amortized well. However, we observe that in tree verification, $L_{ij}$ in Eq. (4) is non-zero only if $j$ is an ancestor of $i$, so the longest dependency chain in $\mathbf{L}$ is bounded by the tree depth $d$ rather than the tree size $T$, where $d \ll T$ in practice (e.g., $d \le 7$ for $T = 24$).

**Finite Series Expansion Instead of Inverse Matrix** Formally, the solution of Eq. (4) is given by the Neumann series (Meyer, 2000)

$$U = (I + L)^{-1} V = \sum_{m=0}^{\infty} N^m V, \quad N = -L. \tag{7}$$

$\mathbf{L}$ is not only strictly lower triangular but can also be viewed as a *weighted adjacency matrix* of the ancestor relation, in which each node has an edge to each of its ancestors with weight $k_i^\top k_j$, and the same holds for $\mathbf{N}$. This interpretation reveals that $\mathbf{N}^m$ captures only the ancestor pairs that are *at least m levels apart*. By the definition of matrix multiplication,

$$(N^2)_{ij} = \sum_k N_{ik} N_{kj}, \tag{8}$$

where $N_{ik}$ and $N_{kj}$ are both non-zero only if there exists a path $i \to k \to j$ (i.e., $k$ is an ancestor of $i$ and $j$ is an ancestor of $k$). Hence, $(\mathbf{N}^2)_{ij}$ can be non-zero only if $j$ is at least *two* levels above $i$, so that at least one intermediate ancestor $k$ exists between them. For example, if $j$ is the parent of $i$, no such $k$ exists and $(\mathbf{N}^2)_{ij} = 0$, even though $N_{ij} \neq 0$.

Generalizing this, since each additional factor of $\mathbf{N}$ requires *one more* intermediate ancestor, $(\mathbf{N}^m)_{ij}$ is non-zero only if $j$ is an ancestor of $i$ *at least m levels above* it.

Since no node is more than $d$ levels below any of its ancestors in a tree of depth $d$, $\mathbf{N}^m = \mathbf{0}$ for all $m > d$ in Eq. (7). Therefore, the series terminates exactly, without any convergence condition:

$$U = \sum_{m=0}^{d} N^m V. \tag{9}$$

To summarize, the number of terms is bounded by the tree depth $d$ rather than the size $T$.

Note that this is a *tree-specific* property. In a causal chunk, by contrast, every preceding token acts as an ancestor, so the same argument only bounds the series by $T$ terms.

**Binary Factorization as a Reduction Technique** The sum in Eq. (9) can be padded to $2^M$ terms with $M = \lceil \log_2(d + 1) \rceil$, which factorizes as

$$U = \sum_{m=0}^{2^M-1} N^m V = \prod_{s=0}^{M-1}\left(I + N^{2^s}\right) V. \tag{10}$$

We compute Eq. (10) by applying its $M$ factors one at a time. Let $\mathbf{U}^{(s)}$ denote the result after applying the first $s$ factors to $\mathbf{V}$, and let $\mathbf{X}^{(s)} = \mathbf{N}^{2^s}$ be the power used in the next factor. Starting from $\mathbf{U}^{(0)} = \mathbf{V}$ and $\mathbf{X}^{(0)} = \mathbf{N}$, we update

$$U^{(s+1)} = \left(I + X^{(s)}\right) U^{(s)}, \quad X^{(s+1)} = X^{(s)} X^{(s)}, \quad s = 0, \ldots, M - 1, \tag{11}$$

which yields $\mathbf{U} = \mathbf{U}^{(M)}$. This shortens the sequential chain from $d$ to $M$ steps, each consisting of dense GEMMs.

We recover the recurrent state by replaying only the accepted path, as in ReplaySSM.

**Microbenchmark** To quantify the benefit of our inverse-free GDN kernel, we measure the execution time of the GDN layers while varying the tree size. We compare four implementations: (1) *Store all*, which stores the recurrent state for every node; (2) *ReplaySSM* (Section 2.3.2) extended to trees, which decomposes the tree into independent root-to-leaf chains and processes each chain sequentially, similar to SpecLA; (3) *Inverse-based chunkwise parallel* computation, which is discussed but not adopted in SpecLA; and (4) our *Inverse-free chunkwise parallel* computation.

*Figure 6.* Execution time of the GDN layers with varying tree sizes. We measure with Qwen3.8-27B on H100. We assume acceptance lengths of 5 and 6 for the chain and the tree, respectively, and set the depth to 7. AD refers to autoregressive decoding.

As shown in Figure 6, our inverse-free kernel consistently outperforms the other designs across all measured tree sizes. *ReplaySSM* and the inverse-based approach avoid the HBM write-back cost of *Store all*, but their execution time still grows steadily with the tree size. In contrast, our inverse-free kernel remains nearly flat up to 56 tokens, as the number of sequential steps is bounded by the *tree depth* rather than the number of tokens. For example, at a tree size of 48, it is 2.3× and 2.7× faster than *ReplaySSM* and the inverse-based approach, respectively.

## 5 Evaluation

### 5.1 Settings

**Serving Platform** We integrate PASTree into SGLang (Zheng et al., 2024) (version 0.5.18), an open-source LLM serving framework (Section A.8). We evaluate on two hardware platforms: the NVIDIA H100 GPU and DGX Spark.

**Models** We evaluate three target models around the 30B scale with different architectures: Muse-Glimmer-30B with sliding window attention layers, Qwen3.8-27B with GDN layers, and Qwen3-30B-A3B with MoE layers. For the first two, we use the DFlash-2 drafters released on Hugging Face (Wolf et al., 2020), with block sizes of 16 and 8, respectively. Since Qwen3-30B-A3B has no released DFlash-2 drafter, we train one ourselves with a block size of 16 using SpecForge (Li et al., 2026), an open-source framework for training drafters. We run the target models in FP8 and NVFP4 on H100 and DGX Spark, respectively.

**Datasets** We evaluate on datasets spanning three domains: (1) *General*: MT-Bench (Zheng et al., 2023), Alpaca (Taori et al., 2023), and CNN/DM (Hermann et al., 2015); (2) *Math*: GSM8K (Cobbe et al., 2021) and AIME2025 (AIME25) (OpenCompass, 2025); and (3) *Coding*: HumanEval (Chen et al., 2021) and SWE-bench Lite (SWELite) (Jimenez et al., 2024).

We evaluate on the first 80 samples of each dataset and limit the maximum output length to 1024 tokens. For AIME25, which requires long reasoning, we set the maximum output length to 16,384 tokens for all 30 samples.

**Baselines** We compare PASTree against DFlash-2 (Inco AI, 2026) and DDTree (Ringel & Romano, 2026), the state-of-the-art chain- and tree-based baselines for block diffusion-based drafting, respectively. We do not compare to Bastion (Oh et al., 2026), as it uses the same marginal scoring as DDTree and additionally adapts the tree size, which is orthogonal to PASTree. Under a fixed tree size, it reduces to DDTree. We use the existing implementation of DFlash-2 in SGLang. For DDTree, we implement it on top of the existing tree decoding path. For PASTree, we report two variants: PASTree (Alg), which applies only our node selection algorithm (Section 4.1), and PASTree (Alg+Kern) (or simply PASTree), which additionally applies our kernels (Section 4.2).

### 5.2 Main Evaluation

#### 5.2.1 Speedup

As our main serving performance metric, we measure average decode TPS across all evaluated requests. Unless otherwise specified, we use Muse-Glimmer-30B and the DFlash-2 drafter on H100 with batch size 1 and greedy decoding.

We first report the speedup over autoregressive decoding.

*Figure 7.* Speedup over autoregressive decoding for Muse-Glimmer-30B on H100. We use a tree size of 48, which yields the best speedup.

As shown in Figure 7, PASTree consistently achieves the highest speedup across all datasets, reaching up to 5.30× (4.50× on average) over autoregressive decoding. PASTree achieves up to 1.21× and 1.18× (1.17× and 1.14× on average) speedup over DFlash-2 and DDTree, respectively. Notably, DDTree improves only marginally over DFlash-2 (3.94× vs. 3.83× on average over autoregressive decoding) and even underperforms it on CNN/DM and AIME25, even though it verifies 3× more tokens at once. This indicates that, in a production serving framework, the algorithmic gain from increased acceptance length does not directly translate into end-to-end speedup due to tree verification overhead. PASTree closes this gap through two complementary sources, which we analyze below.

#### 5.2.2 Acceptance Length

To break down the algorithmic source of our performance improvement, we report the average acceptance length in Figure 8. Since our kernel optimizations do not change the acceptance length, we report a single number for PASTree.

*Figure 8.* The average acceptance length over all evaluated requests in Figure 7.

As shown in Figure 8, PASTree consistently achieves the highest acceptance length, 1.33× and 1.10× higher than DFlash-2 and DDTree on average, respectively. Since PASTree uses the same tree budget (48) as DDTree, this improvement comes from filling the tree with candidates more likely to be accepted, enabled by our approximate conditional probability that captures pairwise dependency.

With identical verification cost, this gain translates almost directly into a 1.10× speedup of PASTree (Alg) over DDTree. In contrast, compared to DFlash-2, the higher acceptance length of a tree does not translate proportionally into speedup due to its higher verification overhead than that of a chain. Specifically, DDTree’s 1.21× higher acceptance length yields only 1.03× speedup, and PASTree (Alg)’s 1.33× higher acceptance length yields only 1.13× speedup. Our kernels narrow this gap by reducing the verification overhead, which we analyze in Section 5.2.3.

#### 5.2.3 Verification Time

To quantify the benefit of our kernel optimizations, we compare the verification time using the baseline and our mask-efficient attention kernels, while varying the context length.

*Table 3.* Speedup in verification time with our mask-efficient attention kernel over the baseline kernel, with a tree size of 48 as in Figure 7.

| Context Length | 2K | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|
| Speedup | +2% | +2% | +4% | +7% | +13% |

As shown in Table 3, our kernel consistently improves the verification time, with the improvement growing from 2% at 2K to 13% at 32K, since the mask unnecessarily loaded by the baseline kernel scales with the context length. In the main evaluation, this yields an additional 4% end-to-end speedup over PASTree (Alg) on average in Figure 7, which grows for long context requests (Section 5.3.3).

Overall, PASTree achieves a 1.14× average speedup over DDTree, to which our kernels contribute an additional 1.04× on top of our algorithmic gain.

### 5.3 Extended Evaluation

To demonstrate that PASTree generalizes across deployment settings, we extend our evaluation to additional hardware platforms, models, and long context requests. Additional results, including batched serving (Section A.3) and another drafter, DSpark (Section A.5), are provided in Section A.

#### 5.3.1 Serving on a Desktop Computer

We evaluate PASTree on DGX Spark, a desktop computer designed for running local agents.

As shown in Figure 9, PASTree achieves the highest speedup, outperforming DFlash-2 and DDTree by 1.21× and 1.11× on average, respectively. Notably, the algorithmic gain alone translates into a larger speedup than on H100, with PASTree (Alg) achieving 1.19× speedup over DFlash-2, higher than 1.13× on H100 and even than the full gain of PASTree on H100 (1.17×).

*Figure 9.* Speedup over autoregressive decoding on DGX Spark. We use a tree size of 48, which yields the best speedup.

Since DGX Spark has much lower memory bandwidth, loading model weights dominates each decoding iteration even more than on H100, making the fixed costs of speculative decoding relatively small. Thus, reducing the number of iterations with a higher acceptance length yields a larger end-to-end gain. On the other hand, the gain from our kernels is marginal. Since DGX Spark has a lower ratio of bandwidth to compute throughput than H100, the bandwidth-bound GEMM takes a larger portion of the verification time than on H100, leaving less for attention, which saturates to compute-bound earlier than GEMM due to GQA (i.e., multiple query heads sharing one KV head).

#### 5.3.2 Serving Hybrid and MoE Models

**Hybrid GDN Model** We evaluate Qwen3.8-27B, a hybrid model that interleaves GDN layers with full attention layers. For DFlash-2, we use ReplaySSM, the state-of-the-art GDN kernel for chain verification, to compare against the strongest chain baseline.

*Figure 10.* Speedup over autoregressive decoding using Qwen3.8-27B. We use a tree size of 24, which yields the best speedup.

As shown in Figure 10, PASTree achieves the highest average speedup, outperforming DFlash-2 and DDTree by 1.05× and 1.19×, respectively. Unlike on Muse-Glimmer in Figure 7, DDTree underperforms DFlash-2, as verifying a tree through GDN layers is substantially more expensive than verifying a chain. PASTree (Alg) improves over DDTree by 1.06× through a higher acceptance length, but still underperforms DFlash-2. Our inverse-free GDN kernel provides an additional 1.13× speedup over PASTree (Alg), allowing PASTree to surpass DFlash-2, and thus translating the algorithmic gain of the tree into an *actual* speedup on a hybrid GDN model.

As shown in Figure 11, PASTree achieves the highest acceptance length, 1.22× and 1.06× higher than DFlash-2 and DDTree on average, respectively. On HumanEval, however, DFlash-2 already reaches an acceptance length of about 7.6, close to the upper bound of 8, leaving little headroom for the tree to improve it further. For such easy workloads, where the chain alone saturates the acceptance length, the verification cost of a tree cannot be amortized. Adaptively falling back to the chain depending on the workload could avoid this overhead, which we leave as future work.

*Figure 11.* The average acceptance length using Qwen3.8-27B over all evaluated requests in Figure 10.

*Table 4.* Speedup in verification time with our inverse-free chunkwise parallel GDN kernel over the baseline kernel on Qwen3.8-27B, with a sample of context length of 2K from InfiniteBench.

| Tree Size | 24 | 32 | 40 | 48 |
|---|---|---|---|---|
| Speedup | +17% | +22% | +28% | +33% |

As shown in Table 4, verification with our GDN kernel is 17% faster than with the existing kernel at a tree size of 24, and the gain grows to 33% at 48, since our kernel’s time is bounded by the tree depth rather than the number of tokens. The average end-to-end gain (1.13×) is smaller than that at a tree size of 24 in Table 4, since the benefit of our kernel depends on the tree depth, which varies across samples. In addition, the drafting time also accounts for part of the total time, apart from verification.

**MoE Model** We also evaluate Qwen3-30B-A3B, a mixture-of-experts (MoE) model. PASTree achieves the highest average speedup, outperforming DFlash-2 and DDTree by 1.06× and 1.11×, respectively. The gain is smaller than on Muse-Glimmer-30B (Figure 7), since a tree activates more experts during verification than a chain. Due to this inherent overhead, DDTree underperforms DFlash-2 despite its higher acceptance length. PASTree (Alg) closes this gap by improving the acceptance length by 1.09× over DDTree, performing slightly better than DFlash-2. Our mask-efficient kernel further reduces the verification overhead and provides an additional 1.05× speedup, thus translating the algorithmic gain of the tree into an actual speedup on an MoE model as well.

We report full results for this MoE model in Section A.4.

#### 5.3.3 Serving Long Context Requests

**Settings** To evaluate how PASTree scales with context length, we use the English book summarization task (*En.Sum*) from InfiniteBench (Zhang et al., 2024). We take the first 20 samples with at least 120K tokens and truncate each to its first 2K–96K tokens before applying the chat template, while keeping the summarization instruction unchanged. We limit the maximum output length to 1024 tokens.

*Figure 12.* Speedup over autoregressive decoding for varying context length. We use a tree size of 48, which yields the best speedup.

*Figure 13.* The average acceptance length over all evaluated requests in Figure 12.

**Evaluation** As shown in Figure 12, PASTree achieves the highest speedup at all context lengths, outperforming DFlash-2 and DDTree by up to 1.25× (at 8K) and 1.42× (at 96K), respectively. The gain from our kernels grows with the context length, as shown in Table 3. Both DDTree and PASTree (Alg) fall behind DFlash-2 from 64K, as the verification overhead offsets the gain from the tree. With our mask-efficient attention kernel, PASTree remains faster than DFlash-2 at all context lengths. As shown in Figure 13, PASTree achieves the highest acceptance length at every context length.

## 6 Conclusion

We present PASTree, which improves existing speculative tree decoding for block diffusion drafters on both the algorithm and system sides. Algorithmically, we repurpose the output of the drafter’s pair scoring module as an approximate conditional probability to rank child nodes according to their selected parent without retraining. On the system side, we reduce tree verification overhead with tree-aware attention and GDN kernels. We implement PASTree in SGLang and show that it achieves 4.50× and 1.14× average speedup over autoregressive decoding and the best baseline, respectively, in our main evaluation.

Future work includes integrating runtime tree size adaptation (including falling back to a chain at large batch sizes or on easy workloads) into production serving frameworks while maintaining compatibility with components such as CUDA graphs. Such adaptation is orthogonal to PASTree, which selects better nodes under the same budget and verifies the tree more efficiently whenever a tree is used.

## References

- Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B., Tumanov, A., and Ramjee, R. Taming Throughput-Latency tradeoff in LLM inference with Sarathi-Serve. In *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 2024.

- Ankner, Z., Parthasarathy, R., Nrusimha, A., Rinard, C., Ragan-Kelley, J., and Brandon, W. Hydra: Sequentially-dependent draft heads for Medusa decoding. In *Conference on Language Modeling (COLM)*, 2024.

- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In *International Conference on Machine Learning (ICML)*, 2024.

- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023.

- Chen, J., Liang, Y., and Liu, Z. DFlash: Block diffusion for flash speculative decoding. In *International Conference on Machine Learning (ICML)*, 2026.

- Chen, M., Tworek, J., Jun, H., Yuan, Q., Pinto, H. P. d. O., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

- Chen, Z., May, A., Svirschevski, R., Huang, Y., Ryabinin, M., Jia, Z., and Chen, B. Sequoia: Scalable and robust speculative decoding. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

- Cheng, X., Yu, X., Shao, C., Li, J., Xiong, Y., Qian, Y., Zhu, J., Ma, S., Zhang, X., Ye, J., et al. DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation. *arXiv preprint arXiv:2607.05147*, 2026.

- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

- Dao, T. FlashAttention-2: Faster attention with better parallelism and work partitioning. In *International Conference on Learning Representations (ICLR)*, 2024.

- DeepSeek-AI. DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv preprint arXiv:2501.12948*, 2025.

- Hermann, K. M., Kocisky, T., Grefenstette, E., Espeholt, L., Kay, W., Suleyman, M., and Blunsom, P. Teaching machines to read and comprehend. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2015.

- Huang, J., Zhang, Y., Zhang, Q., Lin, H., Xu, H., and Zhang, L. Domino: Decoupling causal modeling from autoregressive drafting in speculative decoding. *arXiv preprint arXiv:2605.29707*, 2026.

- Inco AI. DFlash 2: Keep drafting parallel. https://inco.ai/blog/dflash2/, 2026.

- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., and Narasimhan, K. SWE-bench: Can language models resolve real-world GitHub issues? In *International Conference on Learning Representations (ICLR)*, 2024.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023.

- Leviathan, Y., Kalman, M., and Matias, Y. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning (ICML)*, 2023.

- Li, S., Wang, C., Zhu, Y., Wang, Y., Yin, F., Shi, S., Chen, Y., Dong, X., Chen, Q., Pan, J., et al. SpecForge: A flexible and efficient open-source training framework for speculative decoding. *arXiv preprint arXiv:2603.18567*, 2026.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE: Speculative sampling requires rethinking feature uncertainty. In *International Conference on Machine Learning (ICML)*, 2024a.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-2: Faster inference of language models with dynamic draft trees. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2024b.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

- Liou, Z.-W., Nover, H., Naik, A., Skliar, A., Shovkun, I., Shahaf, I., and Dao, T. ReplaySSM: Cache SSM inputs, not state. *arXiv preprint arXiv:2610.13778*, 2026.

- Liu, X., Yu, J., Park, J., Stoica, I., and Cheung, A. Speculative decoding: Performance or illusion? In *Proceedings of Machine Learning and Systems (MLSys)*, 2026.

- Meyer, C. D. *Matrix Analysis and Applied Linear Algebra*. SIAM, 2000.

- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., et al. SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), Volume 3*, 2024.

- NVIDIA. NVIDIA DGX Spark. https://www.nvidia.com/en-us/products/workstations/dgx-spark/, 2025.

- Oh, S., Cao, N., Kim, Y., Jung, H., Ahmad, H., Bae, S., and Yun, S.-Y. Bastion: Budget-aware speculative decoding with tree-structured block diffusion drafting. *arXiv preprint arXiv:2605.29727*, 2026.

- OpenAI. gpt-oss-120b & gpt-oss-20b model card. *arXiv preprint arXiv:2508.10925*, 2025.

- OpenCompass. AIME 2025 dataset: Problems from the American Invitational Mathematics Examination 2025-I & II. https://huggingface.co/datasets/opencompass/AIME2025, 2025.

- Qwen Team. Qwen3 technical report. *arXiv preprint arXiv:2505.09388*, 2025.

- Qwen Team. Qwen3.5: Towards native multimodal agents. https://qwen.ai/blog?id=qwen3.5, 2026.

- Ringel, L. and Romano, Y. Accelerating speculative decoding with block diffusion draft trees. In *Conference on Language Modeling (COLM)*, 2026.

- Sandler, J., Christopher, J., Hartvigsen, T., and Fioretto, F. SpecDiff-2: Scaling diffusion drafter alignment for faster speculative decoding. In *Proceedings of Machine Learning and Systems (MLSys)*, 2026.

- Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., and Dao, T. FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

- Svirschevski, R., May, A., Chen, Z., Chen, B., Jia, Z., and Ryabinin, M. SpecExec: Massively parallel speculative decoding for interactive LLM inference on consumer devices. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

- Taori, R., Gulrajani, I., Zhang, T., Dubois, Y., Li, X., Guestrin, C., Liang, P., and Hashimoto, T. B. Stanford Alpaca: An instruction-following LLaMA model. https://github.com/tatsu-lab/stanford_alpaca, 2023.

- Wang, Z., Han, X., Yang, Z., Liu, F., Li, X., Gu, R., Zhong, S., and Tian, C. SpecLA: Efficient speculative decoding for linear-attention models. *arXiv preprint arXiv:2607.16673*, 2026.

- Wolf, T., Debut, L., Sanh, V., Chaumond, J., Delangue, C., Moi, A., Cistac, P., Rault, T., Louf, R., Funtowicz, M., et al. Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP): System Demonstrations*, 2020.

- Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., and Press, O. SWE-agent: Agent-computer interfaces enable automated software engineering. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024a.

- Yang, S., Wang, B., Zhang, Y., Shen, Y., and Kim, Y. Parallelizing linear transformers with the delta rule over sequence length. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024b.

- Yang, S., Kautz, J., and Hatamizadeh, A. Gated delta networks: Improving Mamba2 with delta rule. In *International Conference on Learning Representations (ICLR)*, 2025.

- Yao, S., Shinn, N., Razavi, P., and Narasimhan, K. *τ*-bench: A benchmark for tool-agent-user interaction in real-world domains. In *International Conference on Learning Representations (ICLR)*, 2025.

- Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., et al. FlashInfer: Efficient and customizable attention engine for LLM inference serving. In *Proceedings of Machine Learning and Systems (MLSys)*, 2025.

- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.-G. Orca: A distributed serving system for Transformer-Based generative models. In *16th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 2022.

- Zhang, S., Qiu, H., He, H., and Dai, Y. Cost-aware diffusion draft trees for speculative decoding. *arXiv preprint arXiv:2606.01813*, 2026.

- Zhang, X., Chen, Y., Hu, S., Xu, Z., Chen, J., Hao, M., Han, X., Thai, Z., Wang, S., Liu, Z., et al. *∞*Bench: Extending long context evaluation beyond 100K tokens. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL), Volume 1: Long Papers*, 2024.

- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., et al. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., et al. SGLang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

## A Appendix

### A.1 Related Work

**Tree-Based Speculative Decoding** Compared to constructing candidate tokens in a chain (Leviathan et al., 2023; Chen et al., 2023), constructing them in a tree achieves a higher acceptance length by considering multiple candidates at each position in a single verification pass.

SpecInfer (Miao et al., 2024) proposes tree-shaped candidate verification, which computes attention over the candidate tokens with a tree mask. Similar to SpecInfer, EAGLE (Li et al., 2024a) and Sequoia (Chen et al., 2024) fill the draft tokens into a statically defined tree topology, where Sequoia optimizes the topology offline for the given hardware. In contrast, SpecExec (Svirschevski et al., 2024) and EAGLE-2 (Li et al., 2024b) *selectively* expand branches at runtime, achieving a higher acceptance length than static trees by adapting to the context. EAGLE-3 (Li et al., 2025), a state-of-the-art autoregressive drafter, further improves the draft model itself while retaining the dynamic tree of EAGLE-2.

These works rely on the *conditional* probability of each child given its parent, computed by the *autoregressive drafter*.

**Parallel Drafting** Parallel drafters have been proposed to reduce the drafting overhead of autoregressive drafters, which run sequentially for each draft token position.

Medusa (Cai et al., 2024) attaches multiple lightweight decoding heads to the last hidden state of the target model, each of which predicts a token at a different position in parallel. Hydra (Ankner et al., 2024) conditions each head on the tokens sampled by the preceding heads, improving the acceptance length compared to Medusa.

SpecDiff-2 (Sandler et al., 2026) uses a pretrained diffusion language model as the drafter and fine-tunes it with a distillation objective that accounts for the gap between the drafter’s marginal and the verifier’s conditional distributions, which shares our motivation in Section 3.1 but addresses it from a training perspective, unlike our *training-free* approach.

DFlash (Chen et al., 2026) instead adopts a lightweight block diffusion drafter conditioned on the target model’s hidden states. This drafter takes a block of mask tokens as input and generates all of them in a single forward pass. DSpark (Cheng et al., 2026) appends a Markov head to the last hidden state of a DFlash-style backbone, which biases the logit of each position based on the preceding token. Domino (Huang et al., 2026) appends a lightweight recurrent encoder and an MLP to a DFlash-style backbone, which sequentially correct the logit of each draft position based on the draft tokens sampled at the preceding positions. DFlash-2 (Inco AI, 2026) inserts a local convolution into a DFlash-style backbone and appends a path selector that scores adjacent token pairs.

Since block diffusion-based drafting achieves a higher acceptance length for a given drafting time, these drafters outperform the state-of-the-art autoregressive drafter (i.e., EAGLE-3), as shown in DFlash (Chen et al., 2026).

**Tree Decoding with Parallel Drafters** Since block diffusion drafters generate a block of draft tokens *in parallel*, the output distribution at each position is not conditioned on its intra-block predecessors, but is a *marginal* over them. Thus, the tree construction algorithms for autoregressive drafters described above *cannot* be directly applied to these drafters, as those algorithms interpret the drafter output as the conditional probability of each child given its parent.

DDTree (Ringel & Romano, 2026) constructs a tree from the marginal distributions of a block diffusion drafter, greedily adding the node with the highest cumulative probability to the tree. In contrast, PASTree repurposes the pair scoring module of recent drafters (e.g., the path selector of DFlash-2 and the Markov head of DSpark) as a *first-order approximate conditional probability*, ranking child candidates differently depending on their parent without retraining. PASTree also provides tree-aware verification kernels, which are applicable regardless of how tree nodes are selected.

Bastion (Oh et al., 2026) and CaDDTree (Zhang et al., 2026) select tree nodes in the same manner as DDTree, but additionally adapt the tree size dynamically based on the drafting and verification costs. Since they determine *how large* the tree should be rather than *which nodes* should be selected, they are orthogonal to PASTree.

**Speculative Decoding for Serving Systems** In line with prior work (Liu et al., 2026) that evaluates speculative decoding on a production serving framework (i.e., vLLM), we implement and evaluate PASTree in SGLang, where key optimizations such as KV cache management, continuous batching, chunked prefill, and CUDA graphs are enabled.

The prior work shows that the speedup of speculative decoding diminishes as the batch size increases, and that the benefit of a tree quickly diminishes beyond a batch size of one. While PASTree also faces the same trend, it *pushes* the batch size up to which a tree outperforms a chain further than the existing tree work (Section A.3).

It also observes a large variance across datasets, where even a simple n-gram drafter achieves a high speedup on code-editing workloads. Similarly, we observe that the chain outperforms the tree on HumanEval, a coding task, with the hybrid GDN model (Section 5.3.2), since the chain already achieves an acceptance length close to the upper bound.

Finally, it finds that verification dominates the execution time, as in our breakdown (Section A.7). This motivates us to reduce the verification overhead with tree-aware kernels.

### A.2 Tree Construction Algorithm

Algorithm 1 presents the full tree construction algorithm based on the max-heap expansion described in Section 4.1.

**Algorithm 1** Tree Construction Algorithm

```
1: Input: root r, tree size N, max depth D, max width K
2: Output: draft tree T
3: T ← {r}
4: H ← empty max-heap of (b, γ, γ−) // key = γ
5: c0 ← CHILDREN(r)[1]
6: γ0 ← SCORE(r, c0)
7: PUSH(H, (r→c0, γ0, 1))
8: while |T| ≤ N and H ≠ ∅ do
9:   (b, γ, γ−) ← POP(H) // highest cum. score
10:  v ← LEAF(b)
11:  p ← PARENT(v)
12:  T ← T ∪ {v} // γ is v's path score
13:  if DEPTH(v) < D then // depth exp.
14:    c ← CHILDREN(v)[1]
15:    γc ← γ · SCORE(v, c)
16:    PUSH(H, (b ⊕ c, γc, γ))
17:  end if
18:  if RANK(v) < K then // width exp.
19:    u ← SIBLINGS(v)[RANK(v)+1]
20:    γu ← γ− · SCORE(p, u)
21:    PUSH(H, (b:−1 ⊕ u, γu, γ−))
22:  end if
23: end while
24: return T

function SCORE(p, c)
1: if mode = MARGINAL then
2:   return softmax(Ut)[c] // DDTree
3: else
4:   return softmax(St(p, ·))[c] // PASTREE
5: end if
```

Each heap entry holds a branch $b$, i.e., the path from the root to a candidate node, along with its path score $\gamma$ and the path score of its parent $\gamma^-$. CHILDREN($v$) returns the candidates at the next position sorted in descending order of SCORE($v, \cdot$), and RANK($v$) denotes the ranking of $v$ among its siblings. $b \oplus c$ appends $c$ to $b$, and $b:{-1}$ removes the last node of $b$. When a node is popped, its top-ranked child (lines 13–17) and its next-ranked sibling (lines 18–22) are pushed onto the heap.

DDTree and PASTree differ in SCORE, so for PASTree, CHILDREN($v$) yields a different ranking for each parent $v$.

### A.3 Serving Multi-Requests

**Settings** We evaluate PASTree under multi-request serving by varying the request rate. Following prior work on LLM serving (Yu et al., 2022; Kwon et al., 2023; Agrawal et al., 2024), we simulate request arrivals with a Poisson process and serve them with continuous batching. We use CNN/DM as the dataset, with the same target model and hardware as in the main evaluation (Section 5.2).

Since the same request rate may impose a different load depending on the hardware platform (e.g., the type and number of GPUs), we also report the maximum batch size during serving in parentheses, which directly reflects the peak load regardless of the platform. As in the main evaluation, we measure the average decode TPS across all requests and report the speedup over autoregressive decoding.

*Table 5.* Tree size selected for each method at each request rate, which yields the best speedup among the swept sizes.

| Request Rate | DDTree | PASTree (Alg) | PASTree (Alg+Kern) |
|---|---|---|---|
| 0.0625 | 48 | 48 | 48 |
| 0.125 | 40 | 48 | 48 |
| 0.25 | 24 | 40 | 40 |
| 0.5 | 24 | 24 | 24 |
| ≥0.75 | 16 | 16 | 16 |

For each request rate, we sweep several tree sizes offline and set the one that yields the best speedup for each method, as shown in Table 5. Existing approaches that adapt the tree size (Oh et al., 2026) are orthogonal to PASTree: they determine *how large* the tree should be, whereas PASTree determines *which* candidates fill a given budget and how efficiently the resulting tree is verified, so PASTree improves the tree at any chosen size. Integrating such runtime size adaptation into a production serving framework, which requires compatibility with existing components such as CUDA graphs, is a promising direction that we leave as future work.

**Evaluation** As shown in Figure 14, PASTree achieves the highest speedup at low request rates (where the maximum batch size is 7 or below), outperforming DFlash-2 by up to 1.09×. At higher request rates, DFlash-2 starts to outperform PASTree, since a larger batch makes verification compute-bound, so verifying more tokens in a tree is no longer free (Figure 3). DDTree suffers from this overhead much earlier, falling slightly behind DFlash-2 even at the lowest request rate (maximum batch size of 2). In contrast, PASTree extends the batch size up to which a tree outperforms a chain to 5 with node selection alone by improving acceptance length, and further to 7 with our kernels by reducing verification overhead.

*Figure 14.* Speedup over autoregressive decoding for varying request rate.

### A.4 Serving an MoE Model

**Settings** We evaluate PASTree on Qwen3-30B-A3B, an MoE model that activates 8 out of 128 experts per token. Since no DFlash-2 drafter is publicly available on Hugging Face for this model, we train one ourselves with a block size of 16. We follow the training recipe of DFlash (Chen et al., 2026) and SpecForge (Li et al., 2026).

*Figure 15.* Speedup over autoregressive decoding using Qwen3-30B-A3B. We use a tree size of 32, which yields the best speedup.

*Figure 16.* The average acceptance length using Qwen3-30B-A3B over all evaluated requests in Figure 15.

**Evaluation** As shown in Figure 15, PASTree achieves the highest average speedup, outperforming DFlash-2 and DDTree by 1.06× and 1.11×, respectively. The overall speedup over autoregressive decoding (2.22× on average) is lower than on Muse-Glimmer-30B (4.50× in Figure 7), even though the average acceptance lengths are comparable (6.32 on Qwen3-30B-A3B in Figure 16 and 6.45 on Muse-Glimmer-30B). This is because verifying multiple tokens is more expensive for an MoE model. Unlike a dense model, where all tokens share the same weights, each additional token may be routed to different experts during verification, so the amount of expert weights loaded from HBM grows with the number of input tokens. Consequently, as in the hybrid GDN model (Section 5.3.2), DDTree underperforms DFlash-2 (1.99× vs. 2.10×), even though its acceptance length (5.81) is higher than that of DFlash-2 (4.87). PASTree (Alg) closes this gap with a higher acceptance length (6.32), and our kernels provide an additional 1.05× speedup on top of it.

As shown in Figure 16, PASTree achieves 1.30× and 1.09× higher acceptance length than DFlash-2 and DDTree on average, respectively, close to the ratios on Muse-Glimmer-30B (1.33× and 1.10×). This shows that our approximate conditional probability remains effective with a self-trained path selector, not only with the officially released drafters.

In terms of speedup, PASTree outperforms DDTree on every dataset and DFlash-2 on all datasets except HumanEval and SWE-Lite. On HumanEval, DFlash-2 already reaches a high acceptance length (9.9), so the improvement from the tree is not enough to amortize the verification cost. On SWE-Lite, PASTree yields a slightly lower acceptance length than DDTree, yet our kernels still allow it to outperform DDTree and perform on par with DFlash-2.

### A.5 Generalizing PASTree to Other Drafters

To demonstrate that PASTree is not limited to DFlash-2, we apply it to another drafter with a module that captures the pairwise relationship between adjacent tokens. Specifically, we evaluate DSpark (Cheng et al., 2026), whose acceptance length lies between those of DFlash and DFlash-2.

**Settings** DSpark appends a first-order Markov head to a DFlash-style block diffusion backbone, which adds a low-rank bias to the backbone logit $U_t$ based on the preceding token: $U_t(T_t) + \langle W_1(T_{t-1}), W_2(T_t) \rangle$, where $W_1$ and $W_2$ are learned token embeddings. Like DFlash-2’s path selector in Eq. (5), this adds a parent-dependent bias to the drafter logit, so PASTree uses it as $S_t$ in Eq. (6) without modification. Specifically, as with DFlash-2, PASTree selects the top-*K* (*K* = 16) candidates at each position by $U_t$, passes all candidate pairs of adjacent positions through the Markov head in a single batch to obtain their pair scores, and applies softmax over the children of each parent. For DDTree, we use the marginal probability obtained from $U_t$, as with DFlash-2.

We use the DSpark drafter released on Hugging Face for Muse-Glimmer-30B with a block size of 15.

*Figure 17.* Speedup over autoregressive decoding using DSpark as a drafter. We use a tree size of 48, which yields the best speedup.

*Figure 18.* The average acceptance length using DSpark as a drafter over all evaluated requests in Figure 17.

**Evaluation** As shown in Figure 17, PASTree achieves the highest speedup on every dataset, outperforming DSpark and DDTree by 1.24× and 1.23× on average, respectively. Although DDTree improves the acceptance length over the DSpark chain by 1.14× (Figure 18), it yields only a marginal speedup due to the tree verification overhead. PASTree (Alg) improves over DDTree by 1.18×, and our kernels provide an additional 1.04× speedup.

This shows that PASTree generalizes beyond DFlash-2 to drafters with a module that scores adjacent token pairs.

### A.6 Serving Agentic Workloads

To evaluate PASTree in multi-turn agent applications, we consider workloads that interleave model generation with tool execution. We examine whether its gains in acceptance length and decoding speed persist when the agent generates structured tool calls and natural-language replies from accumulated interaction histories.

**Settings** We use *τ*-bench (Yao et al., 2025), which provides customer-service tasks in the retail and airline domains. To compare all methods under identical agent contexts, we first generate and fix trajectories using autoregressive Muse-Glimmer-30B as both the agent and the user simulator. We use all 165 test tasks, collecting up to 10 assistant responses per task. For each agent response, we extract the preceding conversation prefix, including the tool definitions and recorded tool responses, yielding 1,569 generation requests. All methods receive the same prefixes, and we measure decode TPS and acceptance length only for the agent’s generation of the next response. Customer utterances and tool outputs serve as fixed input context; user simulation and tool execution are excluded from measurement. We limit the maximum output length to 1024 tokens.

*Table 6.* Speedup over autoregressive decoding and acceptance length on agentic workloads. We use a tree size of 48.

| Method | Speedup | Accept. Length |
|---|---|---|
| DFlash-2 | 3.51× | 4.00 |
| DDTree | 3.65× | 5.12 |
| PASTree (Alg) | 3.88× | 5.51 |
| PASTree (Alg+Kern) | 4.04× | 5.51 |

**Evaluation** As shown in Table 6, PASTree outperforms the block diffusion drafter baselines, achieving 1.15× and 1.11× speedup over DFlash-2 and DDTree, respectively. It also achieves 1.38× and 1.08× higher acceptance length, respectively. Both metrics show trends similar to those in Section 5.2.

Notably, more than half of the generation requests in this workload are tool calls, which follow an agent-specific output format rather than free-form text. Nevertheless, both the speedup from speculative decoding itself and the additional gain from PASTree are consistent with those observed on chat, coding, and mathematical reasoning workloads.

### A.7 Per-Iteration Execution Time Breakdown

**Settings** To analyze the drafting and verification overhead, we break down the per-iteration latency of DFlash-2, DDTree, and PASTree (Alg+Kern) into three components. *Target* denotes the forward pass of the target model for verification. *Draft* includes the forward pass and LM head of the drafter, along with the post-processing of the drafter’s KV cache. *Tree* includes all operations specific to tree decoding: transferring the required tensors from GPU to CPU and constructing the tree on the host, generating the tree attention mask, sampling target tokens after verification, post-processing the KV cache of the tree, and gathering the hidden states of the accepted tokens.

We use Muse-Glimmer-30B with the first sample of InfiniteBench at a context length of 2K, and limit the output length to 64 tokens. We use a tree size of 48 for DDTree and PASTree as in the main evaluation, and report the average over three runs after one warm-up run, normalized to the latency of a single autoregressive decoding iteration. We measure each component with CUDA events without additional synchronization, while the target and draft forward passes run with CUDA graphs as in the main evaluation.

*Figure 19.* Per-iteration latency breakdown of DFlash-2, DDTree, and PASTree. Latency is normalized to that of autoregressive decoding.

**Evaluation** As shown in Figure 19, verifying a tree increases the target time over the chain by 10% for DDTree, which PASTree reduces to 8% with our mask-efficient attention kernel. The draft time remains nearly the same across all methods, since the drafter runs the same forward pass and the methods differ only in how its outputs are combined to construct the candidate structure (e.g., chain or tree). The tree-related overhead is inherent to tree decoding, but PASTree slightly reduces it compared to DDTree by generating the tree attention mask only for the tree part.

Note that although PASTree still takes 12% longer per iteration than DFlash-2, its higher acceptance length outweighs this cost, resulting in the end-to-end speedup in Figure 7.

### A.8 Integrating PASTree into SGLang

**Existing Implementation** In SGLang, each speculative decoding method is implemented as a subclass of BaseSpecWorker, which owns the draft model and runs one decode step (i.e., draft, verify, and commit) in forward batch generation(). SGLang already provides DFlashWorkerV2 for DFlash-2, which generates a block of tokens in a single forward pass of the draft model and verifies it as a chain. SGLang also natively supports tree decoding (e.g., tree attention and tree topology-aware greedy token acceptance).

**Implementing DDTree** However, SGLang’s DFlash support is limited to chain drafts, and tree decoding is available only for other drafters (e.g., autoregressive drafters such as EAGLE-3 (Li et al., 2025)). We thus first implement DDTree as DDTreeWorkerV2, a subclass of DFlashWorkerV2 that reuses its draft forward pass and draft KV cache management, and overrides forward batch generation() to dispatch each decode step to forward tree decode(). Instead of making a chain from the draft output, forward tree decode() passes the draft hidden states to score and build tree(), which builds a candidate tree based on marginal probabilities from the LM head, and then verifies this tree instead of a chain.

**Implementing PASTree** We implement PASTree as PASTreeWorkerV2, a subclass of DDTreeWorkerV2. PASTree differs from DDTree only in how candidate paths are scored when building the tree: PASTree uses pairwise scores from the DFlash-2 path selector, whereas DDTree uses marginal probabilities. Accordingly, PASTreeWorkerV2 overrides only score and build tree() and inherits drafting, tree verification, and KV cache management unchanged.
