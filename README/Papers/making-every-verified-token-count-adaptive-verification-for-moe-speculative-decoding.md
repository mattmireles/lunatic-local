# Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Lehan Pan, Ziyang Tao, Xiao Wang, Zhimeng Zhao, Meng Wang, Yanyong Zhang
> - **Venue/status:** Findings of the Association for Computational Linguistics: EMNLP 2026
> - **Published:** 2026; arXiv 2026-05-01; revision 2026-09-05
> - **Identifier:** DOI 10.18653/2026.findings-emnlp.380; arXiv:2605.00342v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2605.00342v2) · [Publication](https://doi.org/10.18653/2026.findings-emnlp.380)
> - **Ingest source:** `README/Papers/pdfs/making-every-verified-token-count-adaptive-verification-for-moe-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2605.00342))
> - **Source SHA-256:** `de6b8ea3323255be6612dc7fc6f8eb69eb415e214bb07b1c9bf708aed7a27c83`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding](./acceptmoe-commitment-weighted-self-sizing-verifier-expert-sets-for-efficient-moe.md) — Count the union of activated experts when widening a batch or tree.
- [Routing the Speculation: Expert-Activation Footprint as a Missing Dimension in MoE Speculative Decoding](./routing-the-speculation-expert-activation-footprint-as-a-missing-dimension-in-moe.md) — Count the union of activated experts when widening a batch or tree.
- **Papers:** [Hibana: Fast Agentic Inference on Unified-Memory Devices](./hibana-fast-agentic-inference-on-unified-memory-devices.md) — cites this paper (arXiv:2605.00342)
- **Papers:** [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — cites this paper (arXiv:2605.00342)
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [MoE-Spec: Expert Budgeting for Efficient Speculative Decoding](./moe-spec-expert-budgeting-for-efficient-speculative-decoding.md) — cited in references (arXiv:2602.16052)
- **Papers:** [Utility-Driven Speculative Decoding for Mixture-of-Experts](./utility-driven-speculative-decoding-for-mixture-of-experts.md) — cited in references (arXiv:2506.20675)

---

# Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding

Lehan Pan<sup>1</sup>, Ziyang Tao<sup>1</sup>, Xiao Wang<sup>2</sup>, Zhimeng Zhao<sup>2</sup>, Meng Wang<sup>2</sup>, Yanyong Zhang<sup>1*</sup>

1University of Science and Technology of China

2Tianyijiaotong Technology Ltd., Suzhou, China

{lhpan,ziyangtao}@mail.ustc.edu.cn, yanyongz@ustc.edu.cn

{xiao.wang,zhimeng.zhao,meng.wang}@tyjt-ai.com

*The Corresponding Author.

## Abstract

Tree-based speculative decoding accelerates autoregressive generation by verifying multiple draft candidates in parallel, but this advantage weakens for sparse Mixture-of-Experts (MoE) models. As the draft tree grows, different branches activate different experts, expanding the union of activated experts and substantially increasing target-side verification cost. We propose EVICT, a training-free, hyperparameter-free, and lossless adaptive verification method for MoE speculative decoding. EVICT makes every verified token count by truncating the draft tree before target verification and retaining only the cost-effective prefix. It leverages fine-grained drafter signals to estimate candidate benefit, combines them with offline-profiled verification cost, and remains highly compatible with the high-performance graph-based serving framework SGLang. Extensive experiments on diverse MoE backbones and benchmarks show that EVICT achieves up to 2.35× speedup over autoregressive decoding and an average 1.21× speedup over the state-of-the-art baseline EAGLE-3, while significantly reducing unnecessary expert activations during verification.

## 1 Introduction

Mixture-of-Experts (MoE) offers an attractive way to scale language models by increasing parameter capacity without proportionally increasing per-token computation through conditional activation of experts (Shazeer et al., 2017; Lepikhin et al., 2020; Fedus et al., 2022; Du et al., 2022; DeepSeek-AI et al., 2025; GLM-5-Team et al., 2026; Team et al., 2026; Cao et al., 2026). In parallel, speculative decoding has emerged as a lossless technique for accelerating autoregressive generation (Leviathan et al., 2023; Chen et al., 2023), and tree-based variants further improve efficiency by organizing drafted candidates into a token tree that can be verified in parallel (Miao et al., 2024; Li et al., 2024b; Cai et al., 2024; Chen et al., 2024). These two lines of progress naturally suggest speculative decoding as a promising acceleration strategy for modern MoE language models.

Figure 1: Average activated experts and per-iteration latency versus tree size of Qwen3-30B-A3B, averaged across a full inference run. Larger trees activate more experts, thus incur higher iteration latency.

However, the standard intuition from dense models does not directly carry over to sparse MoE targets (Huang et al., 2025). For MoE, each token activates only a small subset of experts, but tree verification aggregates the union of experts activated by all verified nodes (McDanel et al., 2026). As a result, enlarging the draft tree can quickly increase the number of activated experts and the per-iteration latency. As shown in Figure 1, larger trees activate more experts and incur higher iteration latency, while Figure 2 shows that target verification already dominates the latency budget of speculative decoding under moderate tree size. Together, these observations reveal a central tension for MoE speculative decoding: a larger tree may improve draft coverage, yet simultaneously worsen the very bottleneck that determines end-to-end latency.

Figure 2: Per-iteration latency breakdown averaged across a full inference run. In all cases, Target Verify dominates the latency budget, highlighting target verification as the main bottleneck.

This problem is especially pronounced in the small-batch, low-latency regime, where experts are sparsely activated. In this setting, the goal should not be to maximize accepted tokens by aggressively enlarging the draft tree. Instead, every draft token should be worth its cost: some draft tokens are valuable because they are likely to contribute to the final accepted path, whereas others add little acceptance benefit but trigger substantial extra expert activation and memory traffic. This perspective differs from prior tree-based speculative decoding methods (Li et al., 2024a; Wang et al., 2025a; Liu et al., 2026b), which mainly optimize draft-tree construction from the acceptance side.

Motivated by this observation, we propose **EVICT**, a training-free, hyperparameter-free, and lossless **E**fficient **V**erification strategy via **I**dentifying **C**ost-effective **T**ree prefixes. EVICT leverages fine-grained drafter signals to estimate the benefit of candidates, combines them with offline-profiled verification cost, and decides at each decoding step how many draft nodes are actually worth verifying. Crucially, EVICT is co-designed with the serving system SGLang (Zheng et al., 2024): rather than introducing intricate runtime control that disrupts efficient kernels, it remains compatible with high-performance inference frameworks by pre-capturing verification graphs and fusing the added online logic into the draft graph. Our contributions are threefold:

- We formulate MoE speculative decoding as a cost-effective verification problem, showing that the key is not to maximize draft acceptance alone, but to select the verification prefix with the best benefit-to-cost trade-off.
- We propose EVICT, a MoE-cost-aware adaptive verification method that exploits fine-grained drafter information while remaining compatible with modern serving frameworks.
- Across various MoE models and benchmarks, EVICT achieves an average 1.21× speedup over the state-of-the-art method EAGLE-3 (Li et al., 2025), while substantially reducing unnecessary expert activations during verification. Additional results validate the method across batch sizes, drafting backbones, and a dense target model.

## 2 Preliminaries

We briefly review the tree-based speculative decoding framework used in EAGLE-3 (Li et al., 2025). Its sampling-time verification process forms the theoretical foundation of our method, and we further analyze why MoE models can suffer performance degradation under speculative decoding.

### 2.1 Tree-Based Speculative Decoding

Given a target model $M_t$ and a draft model $M_d$, at time $t$, one speculative decoding step starts from a prefix $x_{\le t}$. The target model first produces the next-token distribution

$$p_{t+1}(\cdot) = P_{M_t}(\cdot \mid x_{\le t}), \tag{1}$$

from which one token $x_{t+1}$ is sampled. Conditioned on $x_{\le t+1}$, $M_d$ repeatedly extends a fixed number of draft tokens to produce a well-structured token tree $T$ rooted at $x_{t+1}$, with the same number of tokens at each layer. The tree is then pruned, as described in Section 3.2.1 and Fig. 3 (a), to meet a predefined token budget $k$, yielding $T_k$. The target model then verifies all nodes in $T_k$ in a single forward pass, using the attention mask shown in Fig. 4 (c). For each node $v \in T$ and $v' \in T_k$, we obtain the draft and target distributions

$$q_{t+1}^{T}(v) = P_{M_d}(v \mid x_{<v}), \qquad p_{t+1}^{T_k}(v') = P_{M_t}(v' \mid x_{<v'}), \tag{2}$$

where $x_{<v}$ and $x_{<v'}$ denote the prefix tokens of $v$ and $v'$, respectively.

Under sampling, the verified tree is consumed layer by layer. Once verification reaches an intermediate layer, the shallower part of the tree has already collapsed into a single surviving path ending at intermediate node $u$, as illustrated in Fig. 3 (b). The local decision therefore only concerns its children $\mathrm{Child}(u)$ sequentially. For each $c \in \mathrm{Child}(u)$, the verifier accepts $c$ with probability $p_{t+1}^{T}(c)$. Upon acceptance, the surviving path is extended to $c$, and verification advances to the next layer. Upon rejection, the mass of $c$ is removed, updating the distribution for each $w \in \mathrm{Child}(u)$:

$$p_{t+1}^{T}(w) = \begin{cases} 0, & w = c, \\ \dfrac{p_{t+1}^{T}(w)}{1 - p_{t+1}^{T}(c)}, & w \ne c. \end{cases} \tag{3}$$

The verifier then continues with the next sibling of $c$ using the updated distribution. If all siblings are rejected, a fresh token is sampled from the final residual distribution. Overall, this sampling logic preserves the original target distribution.

After the draft tree yields one accepted path, decoding returns to Equation (1) for the next speculative iteration.

Figure 3: Overview of tree-based speculative decoding, including draft-tree construction, target verification, and tree-based sampling.

### 2.2 MoE Verification Cost

We consider the case where the target model $M_t$ is a sparsely activated MoE model with $N$ experts. At each MoE layer, given a hidden state $\mathbf{h} \in \mathbb{R}^{d}$, the router computes expert scores $\mathbf{W}_g \mathbf{h} \in \mathbb{R}^{N}$, where $\mathbf{W}_g \in \mathbb{R}^{N \times d}$ and each row of $\mathbf{W}_g$ can be viewed as the centroid vector of the corresponding expert. The router then selects the top-$k$ experts:

$$E(h) = \mathrm{TopK}(\mathbf{W}_g \mathbf{h}, k), \tag{4}$$

where $\mathrm{TopK}(\cdot, k)$ returns the indices of the $k$ largest values. The selected scores are normalized into expert weights, e.g., by softmax or sigmoid depending on the architecture, and the layer output is the corresponding weighted sum. Thus, each token activates only $k \ll N$ experts at an MoE layer.

In speculative decoding, however, the target model verifies the entire draft tree $T$ in one pass. Let $H = \{ \mathbf{h}_v \mid v \in T \}$ be the hidden states of all verified tree nodes. The activated experts at this layer are then

$$E(H) = \bigcup_{h \in H} E(h). \tag{5}$$

As the tree grows, this union can expand rapidly because different branches may route to different experts. Consequently, speculative decoding can substantially increase the number of activated experts in a target pass, further aggravating the memory-bandwidth bottleneck of LLM inference (Yuan et al., 2024) and offsetting its speedup.

The efficiency of MoE speculative decoding varies across expert-unsaturated, expert-saturated, and compute-bound regimes. EVICT primarily targets the expert-unsaturated, memory-bound regime; Appendix A provides the detailed roofline analysis.

## 3 Method

### 3.1 Accepted Length Estimation

The key quantity for tree selection is the expected number of tokens committed in one speculative step. Let $A(T)$ denote the accepted length of a draft tree $T$. Under the standard tree-based speculative decoding rule in Section 2.1, the expected accepted length can be written as

$$\mathbb{E}[A(T)] = \sum_{v \in T} \prod_{u \in \mathrm{Path}(x_{t+1}, v)} p_{t+1}^{T}(u), \tag{6}$$

where $\mathrm{Path}(x_{t+1}, v)$ denotes the path from the root $x_{t+1}$ to node $v$. We provide the derivation in Appendix B.

Equation 6 is exact but requires target probabilities after verification. To estimate this quantity before verification, we replace each target factor with the corresponding draft probabilities and define the score of a node as

$$\mathrm{Score}(v) := \prod_{u \in \mathrm{Path}(x_{t+1}, v)} q_{t+1}^{T}(u). \tag{7}$$

Using draft probabilities as empirical proxies for target-side acceptance, a pre-verification estimate of tree quality for adaptive truncation is given by

$$\widehat{\mathbb{E}}[A(T)] = \sum_{v \in T} \mathrm{Score}(v). \tag{8}$$

Appendix C.1 validates this approximation across low- and high-acceptance workloads using calibration analysis.

Figure 4: (a) EVICT selects the verification budget by balancing the estimated accepted length against the profiled verification cost, and chooses the utility-maximizing prefix size. (b) Given the selected budget, EVICT truncates the draft tree into an ancestor-closed cost-effective prefix, while EAGLE-3 verifies additional low-utility nodes under a fixed tree budget. (c) The retained prefix is verified in a single target-model forward pass using a tree attention mask. (d) By verifying fewer draft nodes, EVICT reduces the union of activated experts in the MoE target model, thereby lowering target-side verification cost.

### 3.2 Utility-Guided Tree Truncation

To balance the gain in expected accepted length against the growing verification cost, we first prune the well-structured draft tree under a fixed budget (Section 3.2.1), then select the best verification prefix via a utility objective (Section 3.2.2), and finally enable efficient online decisions through offline cost profiling (Section 3.2.3).

### 3.2.1 Pruning a Well-Structured Draft Tree

Existing tree-based speculative decoding methods, such as EAGLE-3 (Li et al., 2025) and OPT-Tree (Wang et al., 2025a), prune the well-structured draft tree $T$ before verification and retain the top-$k$ nodes ranked by cumulative scores, yielding a truncated tree $T_k$ under a verification budget $k$. This truncation is well defined because the cumulative score of a child cannot exceed that of its parent, making the selected node set automatically ancestor-closed and hence a valid tree. Moreover, since the estimated accepted length is the sum of node scores, the resulting $\widehat{\mathbb{E}}[A(T_k)]$ is optimal among all valid $k$-node subtrees of $T$.

### 3.2.2 Choosing Best Prefix for Verification

However, maximizing $\widehat{\mathbb{E}}[A(T_k)]$ alone is not sufficient for end-to-end acceleration of an MoE model, because verification cost also grows with $k$. Let $C(k)$ denote the latency of a whole speculative iteration when the top-$k$ draft nodes are kept and verified, and let $C_{\mathrm{AR}}$ denote the per-token latency of standard autoregressive decoding on the same target model. Following prior work (Saxena et al., 2025), we define the expected speculation utility as

$$U(k) := C_{\mathrm{AR}} \frac{\widehat{\mathbb{E}}[A(T_k)]}{C(k)}, \tag{9}$$

and maximize this iteration-level utility, since it is equivalent to minimizing average time per output token (TPOT). Under this average-case view, $C_{\mathrm{AR}}$ is constant for a fixed target model. We therefore select the best prefix

$$k^{\star} = \arg\max_{1 \le k \le \mathrm{draft\_tokens}} \frac{\widehat{\mathbb{E}}[A(T_k)]}{C(k)}, \tag{10}$$

and verify $T_{k^{\star}}$ at each iteration.

In difficult contexts, node confidence drops quickly and $\widehat{\mathbb{E}}[A(T_k)]$ saturates while $C(k)$ grows, leading to early truncation; in easy contexts, high-confidence nodes persist in deeper layers, so $\widehat{\mathbb{E}}[A(T_k)]$ keeps increasing and can justify a larger $C(k)$. The verification budget thus adapts automatically to the local difficulty of each decoding step.

### 3.2.3 Profiling Cost before Runtime

To evaluate Equation 10, we directly profile the end-to-end speculative-step latency $C(k)$ for all feasible $k \in \{1, \ldots, \mathrm{draft\_tokens}\}$ at initialization time and store the measurements in a lookup table. Here, $C(k)$ estimates the expected average cost for verification length $k$ under a fixed runtime configuration; it is not an exact per-step prediction for the particular expert set activated by the current verified tokens. Figure 1 and Appendix C.1 validates the stability of this average cost profile across workloads. Therefore, pre-profiling and table lookup provide a reliable estimate during online decoding. At runtime, utility maximization reduces to computing prefix cumulative sums of node scores to obtain $\widehat{\mathbb{E}}[A(T_k)]$ for all $k$, performing element-wise division by the corresponding costs $C(k)$, and taking an arg max over $k$.

| Method | Alpaca | GSM8K | HumanEval | QA | MT-Bench | CNN/DM | Average |
|---|---|---|---|---|---|---|---|
| | **Temperature = 0** | | | | | | |
| Vanilla | 149.75 | 143.58 | 143.71 | 144.62 | 143.10 | 142.02 | 144.46 (1.00×) |
| Lookahead | 94.82 | 99.17 | 99.33 | 93.60 | 101.59 | 80.62 | 94.86 (0.66×) |
| EAGLE-3 | 173.01 | 208.74 | 209.32 | 152.79 | 171.08 | 143.12 | 176.34 (1.22×) |
| +DDD | 156.67 | 201.38 | 203.56 | 140.22 | 159.16 | 133.18 | 165.70 (1.15×) |
| **+EVICT** | **183.82** | **258.35** | **265.52** | **162.54** | **190.34** | **156.35** | **202.82 (1.40×)** |
| | **Temperature = 1** | | | | | | |
| Vanilla | 146.27 | 140.14 | 140.33 | 141.81 | 140.13 | 139.71 | 141.40 (1.00×) |
| Lookahead | 92.45 | 98.10 | 97.38 | 89.69 | 99.00 | 79.76 | 92.73 (0.66×) |
| EAGLE-3 | 165.50 | 203.51 | 207.00 | 145.62 | 162.26 | 136.80 | 170.11 (1.20×) |
| +DDD | 151.18 | 198.93 | 199.54 | 134.23 | 152.31 | 129.72 | 160.99 (1.14×) |
| **+EVICT** | **174.84** | **249.97** | **259.22** | **155.60** | **180.18** | **151.19** | **195.17 (1.38×)** |

Table 1: Decoding speed (token/s) of our proposed EVICT and baselines on Qwen3-30B-A3B across various benchmarks and temperatures. Values in parentheses indicate the speedup ratio relative to the Vanilla baseline.

### 3.3 SGLang Integration

To eliminate potential overhead from framework-level inefficiencies and to provide a more convincing evaluation of our method, we build our implementation on top of SGLang (Zheng et al., 2024), a state-of-the-art inference system with support for CUDA-graph-based speculative decoding. Since CUDA graph is crucial for inference speedup, our added runtime operations are designed to remain fully and seamlessly compatible with CUDA graph execution.

**Target Graph Capture.** SGLang captures target and draft CUDA graphs once at initialization and replays them during decoding. Because our verification length is adaptive, a single target-verify graph is insufficient. We therefore pre-capture a set of verify graphs for different verification lengths, and at runtime directly dispatch the one matching the selected length without recapture.

**Draft Graph Fusion.** To further minimize the latency introduced by our method, we fuse the additional runtime operations into the draft graph during initialization. After the draft tree is constructed, scores for all candidate nodes become available. We then execute the runtime operations described in Section 3.2.3 within the draft graph capture region.

## 4 Experiments

### 4.1 Experimental Setup

**Models and Datasets.** We evaluate EVICT on three MoE backbones with different model scales and routing sparsity, as well as a dense target model; detailed configurations are provided in Appendix C.2. Following standard protocols, we use six representative benchmarks: MT-Bench (Zheng et al., 2023) for multi-turn dialogue, Alpaca (Ding et al., 2023) for instruction following, GSM8K (Cobbe et al., 2021) for mathematical reasoning, HumanEval (Chen et al., 2021) for code generation, QA (Kwiatkowski et al., 2019) for question answering, and CNN/DM (Nallapati et al., 2016) for summarization.

**Baselines and Implementation.** We compare EVICT with autoregressive decoding and three acceleration baselines, as detailed in Appendix C.3. All main experiments use a single-request setting (batch_size=1) under the same SGLang framework (Zheng et al., 2024); for EAGLE-family methods and EVICT, we use draft-model weights from SpecBundle (Li et al., 2026). We report mean accepted tokens (MAT) and decoding speed (token/s), with further implementation details in Appendix C.4. For high-concurrency scenario, Appendix C.5 reports larger-batch experiments (batch_size=4,8,16,32,64) under a common vLLM setup with both EAGLE-3 and DFlash (Chen et al., 2026) drafters.

### 4.2 Decoding Speed

Table 1 reports the main decoding-speed results on Qwen3-30B-A3B, while the full results on the other two MoE backbones are provided in Appendix C.6. Overall, EVICT delivers substantial decoding acceleration, achieving speedups between 1.08× and 2.35× over standard autoregressive generation. These results reveal two primary advantages: **(I) Consistent superiority over the state of the art.** Across all evaluated settings, EVICT strictly outperforms the SOTA baseline EAGLE-3, as well as Lookahead and DDD, yielding a 1.21× speedup over EAGLE-3 on average. The degradation of Lookahead suggests that MoE speculative decoding requires sufficiently accurate drafts to offset verification overhead, while the gap over DDD shows that confidence-based dynamic drafting alone is insufficient without a MoE-cost-aware strategy. **(II) Pronounced gains on math and coding.** On GSM8K and HumanEval, model outputs tend to be highly structured and predictable, leading to an inherently higher MAT (Table 2). EVICT consistently excels in these settings, maintaining high relative speedups over EAGLE-3 across temperatures, ranging from 1.23× to 1.27× on Qwen3-30B-A3B. These improvements confirm that our utility-guided tree truncation strategy effectively preserves high-value draft tokens while curtailing unnecessary MoE verification overhead. EVICT also remains beneficial on a dense target, with full results in Appendix C.7.

### 4.3 Trading MAT for Verification Overhead

As demonstrated in Table 2 and Appendix C.8, EVICT generally yields a lower MAT compared to EAGLE-3. This reduction is particularly pronounced on benchmarks where EAGLE-3’s acceptance rate is already relatively low (e.g., QA and CNN/DM). However, rather than a drawback, this highlights a key advantage of our approach: instead of relying on aggressively increasing draft acceptance, it adaptively selects a verification budget that better matches the benefit-to-cost ratio of each draft tree. By intentionally trading a marginal drop in MAT for a significant reduction in verification overhead, EVICT achieves higher overall decoding speed even in harder, low-acceptance regimes. To better understand this mechanism, we examine the intermediate statistics during decoding in Figure 5.

**Adaptive Token Verification.** Fig. 5 (a) compares the number of verified tokens at each step as a function of MAT. A striking pattern emerges: EVICT verifies 74.7% fewer tokens than EAGLE-3 across the entire MAT range on average, with the strongest reduction appearing at both the low- and high-MAT extremes. When MAT is low (difficult contexts), additional draft tokens provide only marginal gains in expected acceptance but incur substantial verification overhead; EVICT discards these marginal tokens instead of verifying them. Conversely, when MAT is high (easy contexts), a small number of tokens is already sufficient to achieve a high acceptance length, rendering further verification of tail tokens unnecessary. Thus, EVICT dynamically adapts the verification budget to context difficulty, rather than applying a fixed policy.

**Cost Reduction via Expert Sparsity.** Fig. 5 (b) and (c) illustrate the direct causal consequence of this adaptive truncation. Because EVICT verifies fewer tokens per step, the target MoE model needs to activate fewer unique experts. As shown in Fig. 5 (b), this substantially reduces the number of active experts by 32.5% on average, compared with EAGLE-3. In MoE models, verification cost is dominated not only by token count but also by the diversity of experts loaded. Shrinking the union of activated experts across the draft tree alleviates memory bandwidth pressure during the forward pass. This translates directly into 26.6% lower verification latency on average, as shown in Fig. 5 (c). This confirms that our advantage comes from selectively verifying only the tokens whose expected benefit justifies their cost.

Figure 5: **Adaptive verification significantly reduces MoE verification cost.** The x-axis denotes the mean accepted tokens (MAT). By dynamically truncating low-value draft tokens across diverse contexts (a), EVICT substantially decreases the number of activated experts (b), which directly translates to lower target-model verification latency (c) compared to EAGLE-3’s fixed-size trees.

| Benchmark | Temperature = 0 EAGLE-3 | Temperature = 0 EVICT | Temperature = 1 EAGLE-3 | Temperature = 1 EVICT |
|---|---|---|---|---|
| Alpaca | 3.19 | 2.53 | 3.03 | 2.42 |
| GSM8K | 4.64 | 4.24 | 4.58 | 4.14 |
| HumanEval | 4.57 | 4.24 | 4.50 | 4.10 |
| MT-Bench | 3.46 | 2.79 | 3.24 | 2.64 |
| QA | 3.07 | 2.41 | 2.90 | 2.27 |
| CNN/DM | 2.95 | 2.33 | 2.84 | 2.29 |
| Average | 3.65 (100%) | 3.09 (84.7%) | 3.52 (100%) | 2.98 (84.7%) |

Table 2: Mean accepted token (MAT) of Qwen3-30B-A3B on EVICT and EAGLE-3 across various benchmarks and temperatures. Values in parentheses indicate the ratio compared to EAGLE-3.

### 4.4 Ablation Study

### 4.4.1 Ablating Framework Overhead

To fully realize the theoretical efficiency gains of our adaptive truncation strategy, it is critical to address the associated system-level overheads. Figure 6 presents a comprehensive ablation of decoding speed across six datasets, comparing our method against EAGLE-3 under three different implementation regimes: native PyTorch, SGLang eager execution, and SGLang with CUDA graphs.

**The Necessity of System-Level Optimization.** As illustrated in Figure 6, relying solely on native PyTorch execution yields extremely low throughput for both methods, owing to inefficient compute kernels. While migrating to SGLang’s eager mode provides a substantial baseline improvement, an interesting phenomenon emerges: EVICT slightly underperforms EAGLE-3 in this regime. This performance inversion occurs because our dynamic truncation strategy introduces additional runtime operations such as calculating the expected accepted length and finding the utility-maximizing prefix (Section 3.2.2). In an eager execution environment, these extra CPU-bound calculations become a new bottleneck. Although our approach significantly reduces the GPU verification workload, the resulting latency reduction is entirely offset by the introduced CPU overhead.

Figure 6: Decoding speed (token/s) of EVICT and EAGLE-3 for Qwen3-30B-A3B under different inference frameworks

**Unleashing Performance via Graph Fusion.** The situation reverses dramatically when CUDA graphs are enabled. As detailed in Section 3.3, we integrate our adaptive logic directly into SGLang by capturing target graphs of various lengths and fusing the tree truncation operations into the draft graph. This co-design of algorithm and system infrastructure completely eliminates the CPU overhead associated with dynamic tree pruning. Consequently, the GPU is unblocked to fully exploit the reduced verification cost. As shown in Figure 6, our graph-fused implementation strictly outperforms EAGLE-3’s graph implementation across all benchmarks, demonstrating that our adaptive verification algorithm translates into state-of-the-art end-to-end acceleration when properly supported by modern inference frameworks.

### 4.4.2 Ablating Cost-Aware Selection

We ablate the cost-aware component of EVICT by removing the profiled verification cost $C(k)$ from the selection objective. Specifically, we truncate the draft tree solely according to draft-score coverage: given $K$ total draft nodes sorted by cumulative score and $S_k = \sum_{i=1}^{k} \mathrm{Score}(v_i)$, we select the smallest prefix satisfying $S_k / S_K \ge \rho$. Under this formulation, EAGLE-3 corresponds to the special case $\rho = 1$, where all draft nodes under the fixed budget are verified.

As shown in Figure 7, both the score-coverage variants and DDD are cost-agnostic strategies that rely only on drafter-side confidence, and they consistently underperform EVICT. Moreover, their performance depends on manually chosen thresholds such as $\rho$: aggressive truncation may discard useful draft nodes, while conservative truncation still retains costly low-value nodes. In contrast, EVICT is hyperparameter-free for tree truncation and automatically selects the expected optimal cutoff by balancing estimated draft benefit with profiled MoE verification cost. These results confirm that adaptive truncation alone is insufficient; explicitly modeling target-side verification cost is crucial for efficient MoE speculative decoding.

Figure 7: Decoding speed (token/s) of EVICT, DDD, EAGLE-3, and score-coverage variants with $\rho \in \{0.7, 0.4\}$ on Qwen3-30B-A3B.

## 5 Related Work

### 5.1 Mixture-of-Experts

Mixture-of-Experts (MoE) improves the capacity-efficiency trade-off by activating only a small subset of parameters for each token. Following the sparse-gated formulation of (Shazeer et al., 2017), subsequent work including GShard (Lepikhin et al., 2020), Switch Transformer (Fedus et al., 2022), and GLaM (Du et al., 2022) established MoE as a scalable paradigm for large language models. Recent frontier-scale and highly sparse MoE models (DeepSeek-AI et al., 2025; GLM-5-Team et al., 2026; Team et al., 2026; Cao et al., 2026) further amplify systems pressure at inference time. In particular, MoE introduces nontrivial overheads in operator execution, expert-parallel communication, and load balancing, motivating specialized optimizations (Gale et al., 2023; Mao et al., 2026; Han et al., 2025). These characteristics make inference efficiency a central bottleneck in modern MoE systems (Liu et al., 2026a) and directly motivate acceleration techniques such as speculative decoding.

### 5.2 Tree-based Speculative Decoding

Tree-based speculative decoding extends early chain-based drafting by verifying multiple candidates in parallel. Starting from SpecInfer (Miao et al., 2024), subsequent work mainly improves draft-tree construction, including context-aware dynamic trees in EAGLE-2 (Li et al., 2024b) and adaptive tree optimization in OPT-Tree (Wang et al., 2025a) and TALON (Liu et al., 2026b), to improve acceptance efficiency or reduce drafting cost. However, such methods primarily optimize drafting, while in large-scale MoE inference verification can become the dominant bottleneck, and highly dynamic strategies are often difficult to integrate with standard high-performance serving kernels. ECHO (Hu et al., 2026) addresses this issue in high-concurrency compute-bound settings, whereas our method instead targets the orthogonal regime of low-latency MoE speculative decoding.

### 5.3 Speculative Decoding for MoE

In memory-constrained offloading scenarios, SpecMoEOff (Wang et al., 2025c) and SP-MoE (Wang et al., 2025b) utilize speculative decoding to amortize CPU–GPU transfer and expert loading latency. For online serving, MoESD (Huang et al., 2025) shows that MoE-specific verification costs can dominate end-to-end efficiency, motivating MoE-aware optimization; however, it primarily analyzes when conventional speculative decoding benefits sparse MoE models rather than proposing a drop-in decoding algorithm. Utility-based adaptive speculation (Saxena et al., 2025) mitigates this issue only through coarse-grained control of conventional chain-based speculation. MoE-Spec (McDanel et al., 2026) reduces verification overhead via expert budgeting, but introduces an explicit quality-efficiency trade-off by truncating the active expert set. In contrast, our method leverages fine-grained drafter information and remains fully lossless without modifying the target model’s verification semantics.

## 6 Conclusion

We introduce EVICT, a training-free and lossless MoE-cost-aware adaptive verification method that requires no manually tuned hyperparameters. EVICT selects the utility-maximizing tree prefix by balancing estimated accepted length against profiled average verification cost. Experiments on various MoE backbones and benchmarks show that EVICT consistently improves decoding speed over strong baselines, achieving an average 1.21× speedup over EAGLE-3. Additional results validate its behavior across batch sizes, drafting backbones, and a dense target model.

## Limitations

Although EVICT demonstrates strong acceleration for MoE speculative decoding, several limitations remain and motivate further investigation:

**Robustness of Estimation.** EVICT depends on estimating both the average verification cost of a tree prefix and its expected acceptance benefit. Our calibration and cost-stability results support these estimators across low- and high-acceptance workloads, but runtime conditions and domain shift may still affect their accuracy. A promising direction is to develop more robust and adaptive estimation strategies.

**Effectiveness at Large Batch Sizes.** EVICT’s benefit at larger batch sizes is workload dependent. On low-MAT QA, its gains persist through batch size 64, whereas on high-MAT HumanEval most drafted tokens are already useful and EVICT remains broadly comparable to the untruncated backbones. This reduced headroom in high-acceptance or compute-bound regimes limits the benefit available from adaptive verification.

## References

- Oscar Brown, Zhengjie Wang, Andrea Do, Nikhil Mathew, and Cheng Yu. 2024. Dynamic depth decoding: Faster speculative decoding for llms. *arXiv preprint arXiv:2409.00142*.
- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple llm inference acceleration framework with multiple decoding heads. *arXiv preprint arXiv:2401.10774*.
- Ruisheng Cao, Mouxiang Chen, Jiawei Chen, Zeyu Cui, Yunlong Feng, Binyuan Hui, Yuheng Jing, Kaixin Li, Mingze Li, Junyang Lin, Zeyao Ma, Kashun Shum, Xuwu Wang, Jinxi Wei, Jiaxi Yang, Jiajun Zhang, Lei Zhang, Zongmeng Zhang, Wenting Zhao, and Fan Zhou. 2026. Qwen3-coder-next technical report. *Preprint*, arXiv:2603.00729.
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. *Preprint*, arXiv:2302.01318.
- Jian Chen, Yesheng Liang, and Zhijian Liu. 2026. DFlash: Block diffusion for flash speculative decoding. *arXiv preprint arXiv:2602.06036*.
- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, and 39 others. 2021. Evaluating large language models trained on code. *Preprint*, arXiv:2107.03374.
- Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. 2024. Sequoia: Scalable and robust speculative decoding. *Advances in Neural Information Processing Systems*, 37:129531–129563.
- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. *Preprint*, arXiv:2110.14168.
- DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, and 181 others. 2025. Deepseek-v3 technical report. *Preprint*, arXiv:2412.19437.
- Ning Ding, Yulin Chen, Bokai Xu, Yujia Qin, Zhi Zheng, Shengding Hu, Zhiyuan Liu, Maosong Sun, and Bowen Zhou. 2023. Enhancing chat language models by scaling high-quality instructional conversations. *Preprint*, arXiv:2305.14233.
- Nan Du, Yanping Huang, Andrew M Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun, Yanqi Zhou, Adams Wei Yu, Orhan Firat, Barret Zoph, Liam Fedus, Maarten P Bosma, Zongwei Zhou, Tao Wang, Emma Wang, Kellie Webster, Marie Pellat, Kevin Robinson, and 8 others. 2022. GLaM: Efficient scaling of language models with mixture-of-experts. In *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pages 5547–5569. PMLR.
- William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *Journal of Machine Learning Research*, 23(120):1–39.
- Trevor Gale, Deepak Narayanan, Cliff Young, and Matei Zaharia. 2023. Megablocks: Efficient sparse training with mixture-of-experts. *Proceedings of Machine Learning and Systems*, 5:288–304.
- GLM-5-Team, :, Aohan Zeng, Xin Lv, Zhenyu Hou, Zhengxiao Du, Qinkai Zheng, Bin Chen, Da Yin, Chendi Ge, Chenghua Huang, Chengxing Xie, Chenzheng Zhu, Congfeng Yin, Cunxiang Wang, Gengzheng Pan, Hao Zeng, Haoke Zhang, Haoran Wang, and 168 others. 2026. Glm-5: from vibe coding to agentic engineering. *Preprint*, arXiv:2602.15763.
- Yu Han, Lehan Pan, Jie Peng, Ziyang Tao, Wuyang Zhang, and Yanyong Zhang. 2025. Grace-moe: Grouping and replication with locality-aware routing for efficient distributed moe inference. *arXiv preprint arXiv:2509.25041*.
- Xinyi Hu, Yuhao Shen, Baolin Zhang, Hengxin Zhang, Jun Dai, Shuang Ge, Lei Chen, Yue Li, and Mingcheng Wan. 2026. Echo: Elastic speculative decoding with sparse gating for high-concurrency scenarios. *arXiv preprint arXiv:2604.09603*.
- Zongle Huang, Lei Zhu, Zongyuan Zhan, Ting Hu, Weikai Mao, Xianzhi Yu, Yongpan Liu, and Tianyu Zhang. 2025. Moesd: Unveil speculative decoding’s potential for accelerating sparse moe. *arXiv preprint arXiv:2505.19645*.
- Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. 2019. Natural questions: A benchmark for question answering research. *Transactions of the Association for Computational Linguistics*, 7:453–466.
- Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. 2020. Gshard: Scaling giant models with conditional computation and automatic sharding. *arXiv preprint arXiv:2006.16668*.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In *Proceedings of the 40th International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 19274–19286. PMLR.
- Shenggui Li, Chao Wang, Yikai Zhu, Yubo Wang, Fan Yin, Shuai Shi, Yefei Chen, Xiaomin Dong, Qiaoling Chen, Jin Pan, Ji Li, Laixin Xie, Yineng Zhang, Lei Yu, Yonggang Wen, Ivor Tsang, and Tianwei Zhang. 2026. Specforge: A flexible and efficient open-source training framework for speculative decoding. *Preprint*, arXiv:2603.18567.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024a. Eagle-2: Faster inference of language models with dynamic draft trees. In *Proceedings of the 2024 conference on empirical methods in natural language processing*, pages 7421–7432.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024b. Eagle: Speculative sampling requires rethinking feature uncertainty. *arXiv preprint arXiv:2401.15077*.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. Eagle-3: Scaling up inference acceleration of large language models via training-time test. *Preprint*, arXiv:2503.01840.
- Jiacheng Liu, Peng Tang, Wenfeng Wang, Yuhang Ren, Xiaofeng Hou, Pheng Ann Heng, Minyi Guo, and Chao Li. 2026a. A survey on inference optimization techniques for mixture of experts models. *ACM Computing Surveys*, 58(10):1–37.
- Tianyu Liu, Qitan Lv, Yuhao Shen, Xiao Sun, and Xiaoyan Sun. 2026b. Talon: Confidence-aware speculative decoding with adaptive token trees. *arXiv preprint arXiv:2601.07353*.
- Ziming Mao, Yihan Zhang, Chihan Cui, Zhen Huang, Kaichao You, Zhongjie Chen, Zhiying Xu, Zhenyu Gu, Scott Shenker, Costin Raiciu, Yang Zhou, and Ion Stoica. 2026. Uccl-ep: Portable expert-parallel communication. *Preprint*, arXiv:2512.19849.
- Bradley McDanel, Steven Li, Sruthikesh Surineni, and Harshit Khaitan. 2026. Moe-spec: Expert budgeting for efficient speculative decoding. *arXiv preprint arXiv:2602.16052*.
- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. 2024. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3*, ASPLOS ’24, page 932–949, New York, NY, USA. Association for Computing Machinery.
- Ramesh Nallapati, Bowen Zhou, Cicero dos Santos, Ça˘glar Gülçehre, and Bing Xiang. 2016. Abstractive text summarization using sequence-to-sequence RNNs and beyond. In *Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning*, pages 280–290, Berlin, Germany. Association for Computational Linguistics.
- QwenTeam, An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, and 42 others. 2025. Qwen3 technical report. *Preprint*, arXiv:2505.09388.
- Anish Saxena, Po-An Tsai, Hritvik Taneja, Aamer Jaleel, and Moinuddin Qureshi. 2025. Utility-driven speculative decoding for mixture-of-experts. *arXiv preprint arXiv:2506.20675*.
- Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *arXiv preprint arXiv:1701.06538*.
- Kimi Team, Yifan Bai, Yiping Bao, Y. Charles, Cheng Chen, Guanduo Chen, Haiting Chen, Huarong Chen, Jiahao Chen, Ningxin Chen, Ruijue Chen, Yanru Chen, Yuankun Chen, Yutian Chen, Zhuofu Chen, Jialei Cui, Hao Ding, Mengnan Dong, Angang Du, and 181 others. 2026. Kimi k2: Open agentic intelligence. *Preprint*, arXiv:2507.20534.
- Ling Team, Ang Li, Ben Liu, Binbin Hu, Bing Li, Bingwei Zeng, Borui Ye, Caizhi Tang, Changxin Tian, Chao Huang, Chao Zhang, Chen Qian, Chenchen Ju, Chenchen Li, Chengfu Tang, Chilin Fu, Chunshao Ren, Chunwei Wu, Cong Zhang, and 123 others. 2025. Every activation boosted: Scaling general reasoner to 1 trillion open language foundation. *Preprint*, arXiv:2510.22115.
- Jikai Wang, Yi Su, Juntao Li, Qingrong Xia, Zi Ye, Xinyu Duan, Zhefeng Wang, and Min Zhang. 2025a. Opt-tree: Speculative decoding with adaptive draft tree structure. *Transactions of the Association for Computational Linguistics*, 13:188–199.
- Ne Wang, Wenxiang Lin, Lin Zhang, Shaohuai Shi, Ruiting Zhou, and Bo Li. 2025b. Sp-moe: Expediting mixture-of-experts training with optimized pipelining planning. In *IEEE INFOCOM 2025-IEEE Conference on Computer Communications*, pages 1–10. IEEE.
- Zhibin Wang, Zhonghui Zhang, Yuhang Zhou, Zibo Wang, Mo Zhou, Peng Jiang, Weilin Cai, Chengying Huan, Rong Gu, Sheng Zhong, and Chen Tian. 2025c. Accelerating mixture-of-experts inference by hiding offloading latency with speculative decoding. *Preprint*, arXiv:2508.21706.
- Zhihang Yuan, Yuzhang Shang, Yang Zhou, Zhen Dong, Zhe Zhou, Chenhao Xue, Bingzhe Wu, Zhikai Li, Qingyi Gu, Yong Jae Lee, Yan Yan, Beidi Chen, Guangyu Sun, and Kurt Keutzer. 2024. Llm inference unveiled: Survey and roofline model insights. *Preprint*, arXiv:2402.16363.
- Yao Zhao, Zhitian Xie, Chen Liang, Chenyi Zhuang, and Jinjie Gu. 2024. Lookahead: An inference acceleration framework for large language model with lossless generation accuracy. In *Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, pages 6344–6355.
- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. 2023. Judging LLM-as-a-judge with MT-bench and chatbot arena. In *Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track*.
- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. Sglang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems*, volume 37, pages 62557–62583. Curran Associates, Inc.

## A Roofline Regimes

For a dense model, the roofline analysis yields two regimes:

1. **Memory-bound.** Verifying multiple candidates reuses the same model weights, increasing arithmetic intensity approximately with number of verified tokens. Consequently, a multi-token verification pass can have latency close to that of a one-token pass. If $\ell$ tokens are accepted, the target-side speedup can approach $\ell$.
2. **Compute-bound.** Once verification crosses the roofline ridge point, performance becomes limited by the hardware’s peak compute throughput. Consequently, a multi-token verification pass takes longer than a one-token forward pass. If its latency is $p$ times that of a one-token pass, the target-side speedup decreases from the ideal $\ell$ to $\ell/p$.

MoE models retain the compute-bound regime but further split the dense model’s memory-bound regime according to expert saturation, expanding the above two regimes into three. Following MoESD (Huang et al., 2025), under independent and approximately uniform routing, the expected number of unique experts activated by $t$ tokens is

$$N_{\mathrm{uniq}}(t) = M\left[1 - \left(1 - \frac{K}{M}\right)^t\right], \tag{11}$$

where $M$ is the total number of experts and $K$ is the number activated per token. This gives:

1. **Expert-unsaturated, memory-bound.** When $t$ is small, $N_{\mathrm{uniq}}(t) \approx Kt$. computation and expert-weight traffic increase together. Arithmetic intensity improves little, and verification cost grows nearly linearly with the number of candidates.
2. **Expert-saturated, memory-bound.** When $t$ is moderate, $N_{\mathrm{uniq}}(t) \approx M$, additional speculative tokens increasingly reuse already activated experts. Arithmetic intensity increases without a comparable increase in expert-weight traffic, making the marginal verification cost more dense-like and allowing the target-side speedup to again approach $\ell$.
3. **Compute-bound.** At sufficiently high concurrency, verification latency scales approximately with the verified-token count, reducing the target-side speedup toward $\ell/p$.

These regimes clarify the complementary scopes of existing approaches:

- EVICT primarily targets expert-unsaturated, latency-oriented inference, where truncating low-utility nodes limits unnecessary expert-union growth.
- MoESD identifies the expert-saturated, moderate-batch regime in which MoE speculative decoding can be particularly favorable.
- ECHO (Hu et al., 2026) targets high-concurrency, compute-bound serving through batch-level verification-budget allocation.

## B Derivation of Expected Accepted Length

Let $A(T)$ denote the accepted length of a draft tree $T$. For each node $v \in T$, define $I_v$ as the indicator that $v$ lies on the finally accepted path. Then

$$A(T) = \sum_{v \in T} I_v, \tag{12}$$

and by linearity of expectation,

$$\mathbb{E}[A(T)] = \sum_{v \in T} P(I_v = 1). \tag{13}$$

Under the sequential tree verification rule described in Section 2.1, a node $v$ lies on the accepted path only if all nodes along the path from the root $x_{t+1}$ to $v$ are successively accepted. Therefore,

$$P(I_v = 1) = \prod_{u \in \mathrm{Path}(x_{t+1}, v)} p_{t+1}^{T}(u). \tag{14}$$

Substituting this expression into the expectation above yields

$$\mathbb{E}[A(T)] = \sum_{v \in T} \prod_{u \in \mathrm{Path}(x_{t+1}, v)} p_{t+1}^{T}(u), \tag{15}$$

which proves Equation 6.

| Dataset | Metric | [0, 0.1) | [0.1, 0.2) | [0.2, 0.3) | [0.3, 0.4) | [0.4, 0.5) | [0.5, 0.6) | [0.6, 0.7) | [0.7, 0.8) | [0.8, 0.9) | [0.9, 1] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| QA | Draft Confidence | 0.0715 | 0.1556 | 0.2501 | 0.3469 | 0.4446 | 0.5347 | 0.6489 | 0.7758 | 0.8810 | 0.9998 |
| | Target Acc. Rate | 0.0728 | 0.1832 | 0.2874 | 0.3796 | 0.4632 | 0.5537 | 0.6611 | 0.7848 | 0.8727 | 0.9817 |
| HumanEval | Draft Confidence | 0.0866 | 0.1633 | 0.2556 | 0.3486 | 0.4477 | 0.5347 | 0.6503 | 0.7773 | 0.8820 | 1.0000 |
| | Target Acc. Rate | 0.1540 | 0.1838 | 0.2961 | 0.3887 | 0.4445 | 0.5063 | 0.6577 | 0.7663 | 0.8861 | 0.9911 |

Table 3: Calibration of drafter confidence against empirical acceptance.

| Dataset | k=1 | k=4 | k=8 | k=12 | k=16 | k=20 | k=24 | k=28 | k=32 |
|---|---|---|---|---|---|---|---|---|---|
| QA | 6.83 ± 0.15 | 8.02 ± 0.29 | 9.17 ± 0.34 | 9.43 ± 0.40 | 10.01 ± 0.38 | 10.77 ± 0.48 | 10.62 ± 0.49 | 10.36 ± 0.57 | 11.06 ± 0.56 |
| HumanEval | 7.04 ± 0.24 | 8.15 ± 0.28 | 9.75 ± 1.17 | 10.17 ± 0.52 | 10.70 ± 0.74 | 10.90 ± 0.52 | 11.16 ± 0.50 | 11.05 ± 0.68 | 11.40 ± 0.61 |

Table 4: Profiled speculative-step latency in milliseconds (mean ± standard deviation).

## C Experimental Details

### C.1 Estimator Validation

**Benefit Estimation.** We group draft tokens into ten intervals by their draft confidence (conditional probability given by draft model) and compare mean confidence with real acceptance rate after target verification. As shown in Table 3, acceptance increases monotonically with confidence on both QA and HumanEval, supporting the use of drafter confidence to rank candidate benefit. The expected calibration errors (ECEs) are 0.0204 and 0.0107, respectively. ECE measures the gap between predicted confidence and empirical acceptance frequency, so these small values show that the proxy remains well calibrated in both low- and high-MAT regimes. The individual-outcome Brier scores are 0.1659 and 0.0731; the lower value on HumanEval is consistent with its more predictable high-MAT workload, whereas QA exhibits greater per-node uncertainty despite retaining good aggregate calibration.

**Cost Estimation.** We profile every verification length $k \in [1, 32]$ on QA and HumanEval, using 32 measurements for each $k$. Table 4 reports the single-token cost and every fourth length. Across all 32 profiled points, the raw cost curves have Pearson correlation 0.961, showing strong linear agreement in how latency grows with $k$, and Spearman correlation 0.924, showing that the relative ordering of verification lengths by cost is also well preserved. The MAE of 0.57 ms and MAPE of 5.84% quantify the remaining absolute mismatch between workloads. Because uniformly scaling $C(k)$ does not change the maximizing $k$, the profile shape is more important for EVICT’s decision than its absolute level. After mean normalization, the MAE is only 2.63%, and the relative growth is nearly identical, with $C(32)/C(1) = 1.620$ on QA and 1.619 on HumanEval. Together, these statistics indicate that offline profiling captures a stable cost shape despite workload-dependent routing variation, supporting its use for online prefix selection.

### C.2 Model Configurations

We evaluate EVICT on three MoE backbones with diverse model scales and routing sparsity patterns, together with one dense target model. Specifically, Qwen3-30B-A3B has 30B total parameters, 3B active parameters, 128 experts, and activates 8 experts per token (QwenTeam et al., 2025); Qwen3-235B-A22B has 235B total parameters, 22B active parameters, 128 experts, and activates 8 experts per token (QwenTeam et al., 2025); and Ling-flash-2.0 has 103B total parameters, 6.1B active parameters, 256 experts, and activates 8 experts per token (Team et al., 2025). We additionally use Hunyuan-7B-Instruct, a dense instruction-tuned model, to test whether EVICT’s adaptive verification benefits generalize beyond sparse expert routing.

To ensure full reproducibility, Table 5 lists the exact Hugging Face checkpoints used in our experiments. For a strictly fair comparison with EAGLE-3, all EAGLE-family methods, including EAGLE-3, DDD, and EVICT, use the same target-model checkpoints and the same EAGLE-3 draft-model checkpoints. Therefore, any performance differences among these methods can be attributed to the decoding and verification strategy rather than differences in draft-model weights.

### C.3 Baselines

**Vanilla.** Standard autoregressive decoding without speculative acceleration.

**Lookahead.** Lookahead (Zhao et al., 2024) is a lossless multi-branch decoding framework that does not rely on an auxiliary draft model. It retrieves candidate continuations from previous contexts with a trie structure and verifies multiple branches in parallel with the target model.

**EAGLE-3.** EAGLE-3 (Li et al., 2025) is a state-of-the-art tree-based speculative decoding method. It improves draft quality through direct token prediction and multi-layer feature fusion, then constructs a draft token tree for parallel target verification.

**Dynamic Depth Decoding (DDD).** Based on EAGLE-2, DDD (Brown et al., 2024) extends tree drafting with confidence-based dynamic depth. It adaptively stops tree expansion according to drafter confidence, but does not explicitly model target-side MoE verification cost.

| Target Model Checkpoint | EAGLE-3 Draft Model Checkpoint |
|---|---|
| Qwen/Qwen3-30B-A3B-Instruct-2507 | lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex |
| inclusionAI/Ling-flash-2.0 | AQ-MedAI/Ling-Flash-2.0-eagle3 |
| Qwen/Qwen3-235B-A22B-Instruct-2507 | lmsys/SGLang-EAGLE3-Qwen3-235B-A22B-Instruct-2507-SpecForge-Meituan |
| tencent/Hunyuan-7B-Instruct | AngelSlim/Hunyuan-7B-Instruct_eagle3 |

Table 5: Exact Hugging Face checkpoints for target models and their corresponding EAGLE-3 draft models.

### C.4 Implementation Details

All experiments are conducted using the SGLang inference engine (Zheng et al., 2024) on NVIDIA A100 SXM4 80GB GPUs. For models that do not fit on a single GPU, we enable tensor parallelism. Specifically, Ling-flash-2.0 is evaluated with TP=4, and Qwen3-235B-A22B is evaluated with TP=8.

For EAGLE-3, DDD, and EVICT, we adopt the same base tree configuration with steps=4, topk=8, and draft_tokens=32. This configuration provides a balanced trade-off among tree depth, tree width, and verification overhead. Lookahead and EAGLE-3 are already integrated in SGLang, while DDD is not officially supported. We therefore reimplement DDD by applying its dynamic-depth policy on top of the same EAGLE-3 drafting pipeline in SGLang, using the same draft weights and tree configuration as EAGLE-3 and EVICT for fair comparison.

### C.5 Larger-Batch Evaluation

We evaluate EVICT beyond the single-request setting on QA and HumanEval with batch sizes from 4 to 64. All methods use the same vLLM setup and aggregate decoding throughput metric. EVICT’s variable verification lengths are supported through piecewise CUDA Graph execution. We apply the same EVICT selection rule to both EAGLE-3 and DFlash drafting backbones. Table 6 reports the complete results.

| Method | BS=4 | BS=8 | BS=16 | BS=32 | BS=64 |
|---|---|---|---|---|---|
| **QA (low MAT)** | | | | | |
| Vanilla AR | 454 | 754 | 1,280 | 2,126 | 3,519 |
| EAGLE-3 | 569 | 984 | 1,530 | 2,228 | 2,935 |
| EAGLE-3 + EVICT | **598** | **1,026** | **1,724** | **2,763** | **3,953** |
| DFlash | 603 | 1,015 | 1,610 | 2,245 | 2,852 |
| DFlash + EVICT | **662** | **1,110** | **1,805** | **2,823** | **3,968** |
| **HumanEval (high MAT)** | | | | | |
| Vanilla AR | 435 | 742 | 1,249 | 2,109 | 3,418 |
| EAGLE-3 | 1,387 | **2,583** | **4,299** | **6,223** | **8,298** |
| EAGLE-3 + EVICT | **1,416** | 2,420 | 3,994 | 6,020 | 8,215 |
| DFlash | 1,398 | 2,044 | 3,572 | 5,252 | 6,354 |
| DFlash + EVICT | 1,226 | **2,098** | **3,638** | **5,568** | **6,448** |

Table 6: Aggregate decoding throughput (token/s) across batch sizes in the common vLLM setup. EVICT is applied to both EAGLE-3 and DFlash drafting backbones.

On low-MAT QA, EVICT consistently improves both backbones across all batch sizes, with gains reaching 34.7% over EAGLE-3 and 39.1% over DFlash at BS=64. On high-MAT HumanEval, where most draft tokens are already useful, EVICT has less headroom: it largely preserves EAGLE-3’s strong acceleration and improves DFlash at BS=8–64. Overall, EVICT remains effective beyond batch size 1, particularly in low-MAT regimes.

### C.6 More Results on Decoding Speed

Tables 7 and 8 report additional decoding-speed results on Ling-flash-2.0 and Qwen3-235B-A22B. Consistent with the main results in Section 4.2, EVICT achieves the best decoding speed across all benchmarks and temperatures. Compared with EAGLE-3, EVICT further improves average decoding speed by 1.22× on Ling-flash-2.0 and 1.25× on Qwen3-235B-A22B. Lookahead remains below vanilla decoding, and DDD consistently lags behind EVICT, further confirming that accurate drafting and cost-aware verification are both crucial for efficient MoE speculative decoding.

| Method | Alpaca | GSM8K | HumanEval | QA | MT-Bench | CNN/DM | Average |
|---|---|---|---|---|---|---|---|
| | **Temperature = 0** | | | | | | |
| Vanilla | 179.80 | 174.90 | 174.51 | 175.32 | 174.57 | 174.37 | 175.58 (1.00×) |
| Lookahead | 118.59 | 138.02 | 130.89 | 121.47 | 133.59 | 104.45 | 124.50 (0.71×) |
| EAGLE-3 | 225.62 | 255.58 | 254.55 | 198.58 | 221.97 | 193.60 | 224.98 (1.28×) |
| +DDD | 217.71 | 253.64 | 253.06 | 187.23 | 212.33 | 180.66 | 217.44 (1.24×) |
| **+EVICT** | **267.44** | **348.52** | **351.07** | **225.28** | **270.96** | **216.51** | **279.96 (1.59×)** |
| | **Temperature = 1** | | | | | | |
| Vanilla | 174.50 | 170.31 | 169.86 | 170.78 | 170.29 | 170.29 | 171.01 (1.00×) |
| Lookahead | 119.35 | 135.04 | 128.99 | 117.18 | 129.01 | 102.95 | 122.09 (0.71×) |
| EAGLE-3 | 216.64 | 250.50 | 249.55 | 188.61 | 213.12 | 185.41 | 217.30 (1.27×) |
| +DDD | 209.16 | 249.89 | 244.41 | 180.36 | 203.17 | 174.18 | 210.19 (1.23×) |
| **+EVICT** | **249.98** | **336.81** | **335.78** | **208.96** | **254.83** | **208.19** | **265.76 (1.55×)** |

Table 7: Decoding speed (token/s) on Ling-flash-2.0 across benchmarks and temperatures. Values in parentheses indicate speedup over vanilla autoregressive decoding.

| Method | Alpaca | GSM8K | HumanEval | QA | MT-Bench | CNN/DM | Average |
|---|---|---|---|---|---|---|---|
| | **Temperature = 0** | | | | | | |
| Vanilla | 82.69 | 79.61 | 80.61 | 84.11 | 80.68 | 83.64 | 81.89 (1.00×) |
| Lookahead | 59.53 | 65.50 | 63.32 | 57.01 | 64.73 | 50.69 | 60.13 (0.73×) |
| EAGLE-3 | 120.22 | 146.38 | 144.34 | 96.31 | 112.68 | 89.49 | 118.24 (1.44×) |
| +DDD | 109.68 | 137.71 | 137.64 | 92.17 | 107.17 | 89.14 | 112.25 (1.37×) |
| **+EVICT** | **143.73** | **187.43** | **188.12** | **117.17** | **137.81** | **111.89** | **147.69 (1.80×)** |
| | **Temperature = 1** | | | | | | |
| Vanilla | 81.99 | 79.01 | 76.73 | 83.65 | 80.99 | 82.56 | 80.82 (1.00×) |
| Lookahead | 59.52 | 64.60 | 62.96 | 55.67 | 63.50 | 50.46 | 59.45 (0.74×) |
| EAGLE-3 | 119.65 | 143.43 | 141.31 | 93.15 | 108.28 | 88.14 | 115.66 (1.43×) |
| +DDD | 108.91 | 135.65 | 135.70 | 90.77 | 105.36 | 86.97 | 110.56 (1.37×) |
| **+EVICT** | **140.46** | **184.44** | **183.21** | **112.48** | **134.18** | **108.98** | **143.96 (1.78×)** |

Table 8: Decoding speed (token/s) on Qwen3-235B-A22B across benchmarks and temperatures. Values in parentheses indicate speedup over vanilla autoregressive decoding.

### C.7 Dense-Model Comparison

We additionally evaluate EVICT on the dense Hunyuan-7B-Instruct target model. Table 9 shows that EVICT improves EAGLE-3 on every benchmark by 2.6%–11.3%, demonstrating that adaptive verification also generalizes to dense models. Since the full EAGLE-3 tree $k = K$ (number of verified tokens equals to size of whole tree) remains a feasible candidate, EVICT can retain the original verification budget when truncation is not beneficial; empirically, it does not regress on any workload. The gains are smaller than those observed on MoE targets, consistent with EVICT’s primary motivation of reducing the additional expert-union cost in sparse MoE verification.

| Method | Alpaca | GSM8K | HumanEval | QA | MT-Bench | CNN/DM | Average |
|---|---|---|---|---|---|---|---|
| Vanilla AR | 138.79 | 140.69 | 139.94 | 141.33 | 140.98 | 142.05 | 140.63 (1.00×) |
| EAGLE-3 | 139.92 | 231.45 | 245.45 | 143.27 | 194.84 | 139.55 | 182.41 (1.30×) |
| **+EVICT** | **154.19** | **256.94** | **264.84** | **156.86** | **200.17** | **151.87** | **197.48 (1.40×)** |

Table 9: Decoding speed (token/s) on the dense Hunyuan-7B target at Temperature = 0. Values in parentheses indicate speedup over vanilla autoregressive decoding. EVICT improves EAGLE-3 on all six benchmarks.

### C.8 More Results on MAT

Tables 10 and 11 report additional MAT results on Ling-flash-2.0 and Qwen3-235B-A22B. EVICT consistently retains most of EAGLE-3’s accepted length while verifying fewer draft nodes, matching the trend observed in Section 4.3. Together with the decoding-speed results, these results confirm that EVICT improves end-to-end efficiency by trading a modest reduction in MAT for a larger reduction in MoE verification overhead.

| Benchmark | Temperature = 0 EAGLE-3 | Temperature = 0 EVICT | Temperature = 1 EAGLE-3 | Temperature = 1 EVICT |
|---|---|---|---|---|
| Alpaca | 3.72 | 3.20 | 3.56 | 3.05 |
| GSM8K | 4.71 | 4.48 | 4.71 | 4.37 |
| HumanEval | 4.75 | 4.53 | 4.69 | 4.39 |
| MT-Bench | 3.76 | 3.27 | 3.60 | 3.14 |
| QA | 3.39 | 2.95 | 3.27 | 2.80 |
| CNN/DM | 3.31 | 2.85 | 3.21 | 2.78 |
| Average | 3.94 (100%) | 3.55 (90.1%) | 3.84 (100%) | 3.42 (89.1%) |

Table 10: Mean accepted tokens (MAT) on Ling-flash-2.0 across benchmarks and temperatures. Values in parentheses indicate ratios relative to EAGLE-3.

| Benchmark | Temperature = 0 EAGLE-3 | Temperature = 0 EVICT | Temperature = 1 EAGLE-3 | Temperature = 1 EVICT |
|---|---|---|---|---|
| Alpaca | 3.18 | 2.61 | 3.12 | 2.54 |
| GSM8K | 4.58 | 3.99 | 4.43 | 4.00 |
| HumanEval | 4.56 | 4.11 | 4.53 | 4.03 |
| MT-Bench | 3.39 | 2.81 | 3.28 | 2.71 |
| QA | 2.90 | 2.38 | 2.85 | 2.34 |
| CNN/DM | 2.82 | 2.34 | 2.77 | 2.30 |
| Average | 3.57 (100%) | 3.04 (85.2%) | 3.50 (100%) | 2.99 (85.4%) |

Table 11: Mean accepted tokens (MAT) on Qwen3-235B-A22B across benchmarks and temperatures. Values in parentheses indicate ratios relative to EAGLE-3.

## D LLM Usage

We used LLM-based assistants during the preparation of this work for language polishing, wording suggestions, assistance in understanding related papers, and suggestions on possible code modifications. The assistants were not used to generate the research idea, design the algorithm, conduct experiments, implement the method, analyze results, or make scientific claims. All algorithmic decisions, code implementation, experimental analysis, and final writing decisions were made and verified by the authors.

LLM-based assistants are not listed as authors, as they do not meet the authorship criteria. The authors take full responsibility for all content in this paper.
