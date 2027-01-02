# RheoSampling: Resolving the One-Hot Dilemma in Stochastic Dynamic-Tree Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Qiao Hu, Yepeng Weng, Bo Zhang, Takehisa Yairi
> - **Venue/status:** NeurIPS 2026
> - **Published:** arXiv 2026-09-18; revision 2026-11-24
> - **Identifier:** arXiv:2609.21827v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.21827v2)
> - **Ingest source:** `README/Papers/pdfs/rheosampling-resolving-the-one-hot-dilemma-in-stochastic-dynamic-tree-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2609.21827))
> - **Source SHA-256:** `bf3ece1a672aeceb2a398a611116c8b1ebcafc5c46274a4988ed2a7eb591c708`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [UniVer: A Unified Perspective for Multi-step and Multi-draft Speculative Decoding](./univer-a-unified-perspective-for-multi-step-and-multi-draft-speculative-decoding.md) — Compare residual mass after rejecting earlier candidates.
- [Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement](./recursive-speculative-decoding-accelerating-llm-inference-via-sampling-without.md) — Compare residual mass after rejecting earlier candidates.

---

# RheoSampling: Resolving the One-Hot Dilemma in Stochastic Dynamic-Tree Speculative Decoding

**Qiao Hu**<sup>1</sup><sup>_∗_</sup> **Yepeng Weng**<sup>2</sup><sup>_,_3</sup><sup>_∗†_</sup> **Bo Zhang**<sup>4</sup><sup>_,_5</sup> **Takehisa Yairi**<sup>2</sup>

1 National Center for Mathematics and Interdisciplinary Sciences (NCMIS), AMSS, CAS

2 The University of Tokyo 3Lenovo AI Technology Center

4 SKLMS and AMSS, Chinese Academy of Sciences

5 School of Mathematical Sciences, University of Chinese Academy of Sciences `huqiao2020@amss.ac.cn, yweng@g.ecc.u-tokyo.ac.jp`

> _∗_ Equal Contribution.

> _†_ Corresponding author.

## Abstract

Speculative decoding accelerates LLM inference by drafting multiple tokens in parallel, with tree-based methods further improving efficiency through structured hierarchies. Dynamic-tree methods such as EAGLE-3 achieve excellent performance under greedy decoding via deterministic top- _K_ expansion and global pruning. However, in stochastic decoding ( _T >_ 0), this mechanism collapses the draft distribution into one-hot probabilities, causing a severe drop in acceptance rate. This exposes an apparent dilemma: dynamic-tree methods sacrifice stochastic sampling to preserve context-aware topology, while static-tree methods preserve stochastic sampling with context-agnostic structures. The issue arises because the same probability distribution is used for two conflicting tasks: constructing the tree and verifying the tokens. This coupling makes direct injection of randomness extremely challenging, as we are faced with a complex stochastic process. We resolve this by decoupling these two roles: RheoSampling assigns a token sampled from the draft distribution a _proxy probability_ (for tree expansion and pruning) alongside its _true sampling probability_ (for verification). Specifically, we inject a sampled token among the deterministic top- _K_ slots and treat it with different probabilities in the construction and verification process, making RheoSampling the first dynamic-tree method with both context-aware top- _K_ construction and stochastic sampling while maintaining losslessness. We establish the lossless guarantee through a novel equivalence-class analysis that compresses the stochastic tree space into tractable classes. An OT-based verification strategy and a sparse draft mechanism ensure that theoretical gains translate into practical efficiency. Experiments across diverse LLMs and benchmarks demonstrate consistent improvements in acceptance rate and speedup over state-of-the-art dynamic tree methods. This framework may provide a template for analyzing other complex stochastic tree structures.

## 1 Introduction

Large Language Models (LLMs) [17, 18, 6, 24] have demonstrated remarkable capabilities across diverse tasks, yet their autoregressive decoding nature incurs high inference latency. Speculative decoding [11, 2] mitigates this bottleneck by employing a lightweight draft model to predict multiple future tokens in parallel, which are then verified by the target model in a single forward pass. Early approaches draft tokens in a single chain. To further increase the probability of matching the target distribution per step, recent works have shifted towards tree-based speculative decoding [15, 4, 23, 1, 13, 12, 14], which organizes multiple candidate sequences as a tree.

While initial tree methods employed static or fixed tree structures, state-of-the-art approaches such as EAGLE-2/3 [12, 14] adopt dynamic tree construction, where the draft topology is contextually adapted at each step. These methods typically follow an _expand-then-rerank_ paradigm: they greedily expand the draft tree by selecting tokens with the highest path probabilities, then rerank and prune candidates to fit a global verification budget. Notably, this entire pipeline is essentially _deterministic_ : once the draft distribution is computed, the tree topology and selected candidates are fully determined, with no randomness involved. Under greedy decoding ( _T_ = 0), this deterministic paradigm is highly effective. However, under stochastic decoding ( _T >_ 0), this mechanism collapses the draft distribution into degenerate one-hot probabilities during verification, causing the under-exploration of tail distribution and a severe acceptance-rate drop. This exposes an apparent dilemma: dynamic-tree methods sacrifice stochastic sampling to preserve context-aware topology, while static-tree methods preserve stochastic sampling with context-agnostic structures.

In this paper, we propose **RheoSampling** (Rheostat Sampling), a hybrid paradigm that resolves this challenge. The root difficulty is not merely introducing randomness, but handling a complex stochastic process: the tree topology and the sampled token identities are tightly coupled, yielding a probability space too vast for direct analysis. We overcome this through two synergistic innovations: a _dual-identity_ probability design that decouples tree construction from verification, and a novel equivalence-class analysis that compresses the dynamic tree space into tractable classes. Specifically, we insert a single sampled token into the top- _K_ candidate pool, immediately following the top- _m_ deterministic tokens. We then apply a _dual treatment_ to the sampled token: during dynamic tree construction, it is assigned a _proxy probability_ to compete with deterministic candidates for expansion and survival; during verification, it is evaluated using its _true sampling probability_ , guaranteeing losslessness. By decoupling the probabilities for tree construction and verification, RheoSampling injects stochasticity into dynamic drafting and materializes it in the final tree.

To further improve the acceptance rate of RheoSampling, we design a simple yet efficient verification algorithm based on Optimal Transport (OT) and prove its losslessness. Furthermore, we introduce a sparse draft distribution strategy to reduce computational overhead. Extensive experiments across diverse LLMs and benchmarks demonstrate that RheoSampling consistently outperforms top- _K_ - based dynamic trees in both acceptance rate and wall-clock speedup in standard stochastic decoding.

Our contributions are summarized as follows:

- **Dual-identity decoupling for the one-hot dilemma.** RheoSampling gives a stochastically sampled token two independent probability identities: a _proxy probability_ for tree construction and a _true sampling probability_ for verification. This decoupling resolves the conflict between dynamic top- _K_ construction and stochastic sampling, making RheoSampling the first method to achieve both with rigorous losslessness.

- **Equivalence-class analysis for losslessness.** We develop an equivalence-class methodology that reduces the stochastic tree space to a tractable form, yielding the first rigorous proof of losslessness for stochastic dynamic trees. This analytical framework may provide a template for analyzing other complex stochastic tree structures.

- **Efficient algorithmic design.** We design a verification algorithm for RheoSampling based on Optimal Transport, and introduce a sparse draft distribution that enables efficient sampling over large vocabularies, translating theoretical gains directly into wall-clock speedup.

- **Comprehensive empirical validation.** Extensive experiments on various LLMs and tasks show that RheoSampling consistently achieves higher acceptance rates and speedups over the EAGLE-3 baseline, validating its robustness and generality.

## 2 Preliminaries

### 2.1 Tree-Based Speculative Decoding

Tree-based speculative decoding organizes multiple candidate sequences into a tree structure _T_ , allowing the target model to verify diverse drafting paths in parallel. Early approaches employed static tree topologies constructed heuristically ( _e.g.,_ SpecInfer [15], EAGLE-1 [13]). To further improve tree quality and hit rates, recent works have shifted to dynamic, context-aware construction (e.g., EAGLE-2/3 [12, 14]), where the tree topology adapts to the context. _Unless otherwise specified, we refer to EAGLE as the dynamic tree variant throughout this paper._

Figure 1: Illustration of acceptance rates under different sampling strategies. (a) Sample-based verification: the acceptance rate equals the distribution overlap $\sum_x \min(p(x), q(x))$. (b) Top-1-based verification: the draft deterministically selects $x_{\text{top}1} = \arg\max_x q(x)$, yielding an acceptance rate of $p(x_{\text{top}1})$, which equals the probability mass the target model assigns to this single point.

EAGLE employs an _expand-then-rerank_ paradigm for dynamic tree construction. At each decoding step, the draft model performs parallel forward passes on _K_ selected parent nodes to obtain next-token distributions. For each parent, it selects the top- _K_ tokens to form a candidate pool, resulting in _K × K_ leaf nodes per layer. Each candidate’s path score is the cumulative probability along its root-to-leaf path. Based on these scores, another top- _K_ selection determines which nodes to expand in the next layer. This process continues until reaching depth _D_ , after which the tree is pruned to satisfy a global budget _N_ , keeping the nodes with the highest scores. A concrete example of this tree-construction procedure is provided in Appendix E.

This mechanism inherently collapses the stochastic draft distribution into a deterministic selection. Specifically, because tokens are exclusively chosen via top- _K_ operations, the actual _proposal distribution_ degenerates into a set of point masses. Consequently, the rich long-tail probability information in _q_ is entirely discarded during tree expansion.

### 2.2 Sampling and Verification Strategies

To illustrate the differences between sampling strategies, consider the single-draft scenario (Fig. 1). For standard speculative sampling ( _i.e.,_ rejection sampling) [11, 2], the acceptance rate equals the overlap between the target distribution _p_ and the draft distribution _q_ , formally $\alpha_* = \sum_x \min(p(x), q(x))$. In contrast, under top-1 sampling, the draft deterministically selects the token with the highest _q_ ( _x_ ), and the acceptance rate reduces to the target probability assigned to this single candidate, which is typically much smaller than $\alpha_*$ at high temperature.

These considerations also exist in multi-draft scenarios. In fact, pure top- _K_ sampling suffers from an intrinsic limitation. Even when the draft model perfectly matches the target, top- _K_ sampling cannot achieve 100% acceptance rate if the target assigns positive probability mass outside the candidate set, violating the _optimal transport property_ , which is discussed in Sequoia [4]. Modern multi-draft strategies such as recursive rejection sampling [15, 25, 13, 9] and OT-based [20, 19, 8, 22] methods rely on the presence of _at least one stochastically sampled token_ within the candidate set. In brief, even a single stochastic token in the candidate pool provides the distributional flexibility for advanced verification algorithms; on the contrary, pure top- _K_ selection inherently lacks this operational space, precluding any non-trivial allocation strategy.

## 3 Method

### 3.1 The Incompatibility of Stochastic Sampling and Dynamic Tree Construction

Replacing top- _K_ with direct sampling seems like the natural way to fix the one-hot collapse. However, this naive substitution fails structurally, because it destroys the foundation that dynamic tree construction relies upon.

**Ranking by draft probability and its limits.** Dynamic tree methods such as EAGLE-2/3 use draft probability _q_ ( _x_ ) to rank tokens. Tokens with higher _q_ ( _x_ ) are selected as parent nodes for expansion, and path scores are computed by multiplying _q_ ( _x_ ) along the path. Under greedy decoding ( _T_ = 0), this works well because the draft model’s top choice is usually aligned with the target one. However, under non-greedy sampling ( _T >_ 0), whether a token is accepted depends on the ratio _p_ ( _x_ ) _/q_ ( _x_ ), not on the size of _q_ ( _x_ ) itself. A token with small _q_ ( _x_ ) can still be accepted if _p_ ( _x_ ) is large enough, and a high _q_ ( _x_ ) does not necessarily guarantee a high acceptance rate. Thus, _q_ ( _x_ ) is no longer a reliable indicator of acceptance. If we directly replace top- _K_ selection with stochastic sampling and use _q_ ( _x_ ) to rank the sampled tokens, the rules for expanding and pruning the tree become unclear.

**The deeper trap: breaking losslessness.** A more essential failure arises when sampled tokens are ranked by their raw probabilities. Because a token’s value determines its own rank, its survival through pruning depends on its identity. Conditioning on survival distorts the token’s conditional distribution away from the original sampling distribution. Once the verification probability no longer matches this distorted distribution, the lossless property is broken.

### 3.2 RheoSampling: Dual-Identity Decoupling for Dynamic Trees

The naive approach fails because it ties a token’s survival in the tree to its own sampling probability. This coupling distorts the conditional distribution of surviving tokens, breaking losslessness. To resolve this, we propose **RheoSampling** , which decouples these two roles. Its core idea is to assign _two independent probability identities to a single stochastic token_ : a proxy probability for tree construction (expansion, reranking and pruning), and its true sampling probability for verification.

**Hybrid sampling mechanism.** Consider a candidate pool with _K_ slots at each expansion step. RheoSampling allocates these slots as follows: first, deterministically select the top- _m_ tokens with highest draft probabilities (the lead tokens); second, sample _one_ representative token _xs_ from the residual distribution _q_ ˜ (the tail beyond top- _m_ ); finally, fill the remaining _K − m −_ 1 slots with the highest-ranked tokens from the remaining vocabulary (the fill tokens). This yields a mixed candidate set combining high-probability tokens with a single stochastic probe into the distribution tail.

**Dual treatment of the sampled token.** The critical innovation lies in how _xs_ is treated. During tree construction, it carries a **proxy probability** $q_{\text{proxy}}(x_s) = \min\{q(x_m), z\}$, where $z = 1 - \sum_{i=1}^{m} q(x_i)$ is the residual mass and $q(x_m)$ is the _m_ -th deterministic probability. This construction places _xs_ ahead of all fill tokens within the candidate pool, ensuring its survival through global pruning is _independent of its realized identity_ . This is an essential property for preserving the losslessness (see Section 4). In particular, when _m_ = 0, we set the proxy probability to $q(x_1) + \epsilon$, anchoring the sampled token at the first slot; here $+\epsilon$ is purely symbolic and denotes that ties with $q(x_1)$ are broken in favor of the sampled slot. During verification, the token is evaluated using its **true sampling probability** $\tilde{q}(x_s)$, not the proxy. This dual treatment ensures the tree is built on controlled, principled estimates that preserve structural quality, while verification remains lossless by respecting the actual sampling distribution.

**The rheostat parameter.** By varying _m_ , we control the proxy probability assigned to _xs_ and the number of deterministic lead tokens preceding it. A smaller _m_ assigns a larger proxy, increasing the sampled token’s survival probability and ensuring stochastic exploration materializes in the final tree, but reduces the deterministic backbone. Conversely, a larger _m_ preserves high-quality tree topology yet risks pruning the sampled node, as its proxy weight places it at a lower rank. Thus, _m_ acts as a rheostat, balancing stochastic survival against structural quality.

**Efficient implementation via sparse distributions.** To mitigate computational overhead from sampling over large vocabularies, we employ a sparse draft distribution strategy. We truncate logits to the top-128 entries prior to softmax, setting remaining logits to _−∞_ . This yields a sparse distribution that enables efficient sampling without iterating over the full vocabulary. Losslessness is preserved as long as verification employs the _same_ truncated distribution used for drafting, and acceptance rate is maintained because top-128 entries capture most probability mass of the draft distribution (see Appendix B for more details).

### 3.3 RheoVerification: Better Acceptance via Optimal Transport

We develop an associated verification mechanism based on Optimal Transport (OT) for RheoSampling to further improve the acceptance rate, as shown in Algorithm 1. We provide a rigorous proof of its losslessness in Section 4, together with an approximate analysis of its advantage over vanilla sequential rejection verification (Appendix D.3).

Figure 2: Illustrative comparison of multi-draft verification strategies in a simplified two-draft scenario. Starting with the initial top-1 token, the second candidate is either deterministically selected (a) or stochastically sampled (b, c). (a) Top- _K_ : Covers only isolated point masses. (b) RRS-based: Explores the distribution tail but verifies sequentially. (c) OT-based (Ours): Globally reallocates the probability mass (using the normalized draft _q_ ˜, resulting in larger overlap with target _p_ ).

**Algorithm overview.** Given the pruned candidate set _C_ = _{u_ 1 _, . . . , un}_ at a layer, if the sampled token _us_ survives reranking ( _s̸_ = _−_ 1), we first verify it independently using its _true_ sampling probability _q_ ˜( _us_ ). With probability $\min(1, p(u_s)/\tilde{q}(u_s))$ the token is accepted and we descend into its subtree. If rejected, we compute the residual distribution $r = \mathrm{norm}(\max(0, p - \tilde{q}))$ and perform recursive rejection over the remaining candidates under _r_ . Should every candidate be rejected, we sample once from the final residual. When no sampled token is present ( _s_ = _−_ 1), the verification procedure degenerates to standard top- _K_ verification and relies solely on the target _p_ .

**Relation to RRS.** A naive alternative for verification is to apply Recursive Rejection Sampling without replacement (RRSw) over the candidates. While RRSw preserves losslessness, it verifies candidates sequentially without globally reallocating the probability mass. As illustrated in Figure 2, pure top- _K_ covers only the isolated point masses. The advantage of our OT-based verification over RRSw lies precisely in achieving higher acceptance rate of the sampled token, effectively utilizing its stochastic flexibility to maximize the overall structural overlap with the target distribution. We provide empirical results in Appendix A.

**Algorithm 1** RheoVerification

**Require:** Target distribution _p_ ; tail draft _q_ ˜; candidates _C_ = _{u_ 1 _, . . . , un}_ ; sample index _s_ ( _−_ 1 if pruned)

**Ensure:** Next token _u_<sup>_∗_</sup>

1: **if** _s̸_ = _−_ 1 **then**
2: _us ←C_ [ _s_ ]
3: _η ∼_ Uniform(0 _,_ 1)
4: **if** _η ≤_ min(1 _, p_ ( _us_ ) _/q_ ˜( _us_ )) **then**
5: **return** _us_
6: **end if**
7: _C ←C \ {us}_
8: _r ←_ norm(max(0 _, p − q_ ˜))
9: **else**
10: _r ← p_
11: **end if**
12: **for** _ui ∈C_ in arbitrary order **do**
13: _η ∼_ Uniform(0 _,_ 1)
14: **if** _η ≤ r_ ( _ui_ ) **then**
15: **return** _ui_
16: **end if**
17: _r_ ( _ui_ ) _←_ 0; _r ←_ norm( _r_ )
18: **end for**
19: Sample _u_<sup>_∗_</sup> _∼ r_
20: **return** _u_<sup>_∗_</sup>

## 4 Theoretical Guarantees

**The coupling challenge.** Establishing losslessness for RheoSampling is substantially harder than for static-tree speculative decoding. In a dynamic tree, the stochastic token _Y ∼ q_ ˜ not only determines its own value, but also determines the identities of the subsequent fill tokens. These in turn affect the path scores of deeper nodes and thereby influence which branches survive global pruning. Consequently, the pruned tree _TR_ is inherently random: both its topology and the token fillings at each node are stochastic, and the two sources of randomness are tightly coupled. We overcome this difficulty via an equivalence-class analysis (full proof in Appendix C; numerical verification in Appendix C.5).

**Theorem 1** (Losslessness of RheoSampling) **.** _For any pruning budget $R \ge 1$, any length $L \ge 1$, and any token sequence $\mathbf{Seq} = (v_1, \ldots, v_L)$, let $T_R$ denote the random pruned tree produced by the RheoSampling draft mechanism followed by global top-$R$ pruning, and $p$ is the target model’s distribution. Then_

$$
\mathbb{E}_{T_R}\!\left[\Pr\!\left(\mathrm{Rheo}(T_R)_{1:L} = \mathbf{Seq}\right)\right] = p(\mathbf{Seq}), \tag{1}
$$

_where $\mathrm{Rheo}(T_R)$ is the output sequence of applying Algorithm 1 on $T_R$ layer-by-layer; once the output token at some layer is a leaf of $T_R$ or is not a node of $T_R$, the remaining tokens are drawn autoregressively from $p$ (equivalently, by fresh lossless rounds)._

**Proof sketch.** (i) The proxy of the sampled slot is fixed before sampling and dominates every fill token (Lemma 4), so whether the slot survives pruning is independent of the realized _Y_ . (ii) We group unpruned trees into equivalence classes [ _U_ ] _R_ that prune to the same _TR_ . (iii) We induct on _R_ . Within a class [ _U_ ] _k_ , the ( _k_ +1)-th admitted node always occupies the same slot (Lemma 7). If this slot is deterministic, it merely adds a candidate to sequential rejection and leaves the output distribution unchanged; if it is the sampled slot, the class splits by the realized token _v_ with proportions _q_ ˜( _v_ ), and averaging Algorithm 1 over _v ∼ q_ ˜ recovers exactly _p_ at that layer. Each increment of _R_ thus preserves the output distribution, and the base case _R_ = 1 reduces to sampling from _p_ .

**A necessary bound on the proxy.** Independence of the proxy from the realized sampled token is necessary but not sufficient: the proxy must also satisfy the ranking bound $q_{\text{proxy}} \ge q(x_{m+1})$ (Lemma 4). Otherwise the survival of the sampled slot depends on the sampled token, and conditioning on survival distorts the conditional distribution away from _q_ ˜. Consider a vocabulary _{A, B, C}_ with draft distribution _{_ 0.5 _,_ 0.3 _,_ 0.2 _}_ . Table 1 shows the rankings under two proxy choices with _K_ = 3, _m_ = 1.

- Rheo-proxy probability: $q_{\text{proxy}} = \min\{q(A), 1 - q(A)\} = 0.5$. The sampled token always sits at rank 2 regardless of the sampled token _Y_ , so its survival is independent of _Y_ .

- Adhoc-proxy probability: $q_{\text{proxy}} = 0.25$. The rank of _Y_ varies with the fill tokens. Conditioned on survival, _Y_ is forced to be _B_ with probability 1, rather than _q_ ˜( _B_ ) = 0.6. Algorithm 1 then evaluates _Y_ against the wrong base probability, breaking losslessness.

Table 1: Candidate-pool rankings and survival under two proxy choices.

| Proxy | Sampled Y | Fill tokens | Pool ranking ($R = 2$) | Survival tokens |
|---|---|---|---|---|
| Rheo: 0.5 | $\tilde{q}(B) = 0.6$ | $C$ | $A(0.5) \ge Y(0.5) \ge C(0.2)$ | $A, Y \leftarrow B$ |
| | $\tilde{q}(C) = 0.4$ | $B$ | $A(0.5) \ge Y(0.5) \ge B(0.3)$ | $A, Y \leftarrow C$ |
| Adhoc: 0.25 | $\tilde{q}(B) = 0.6$ | $C$ | $A(0.5) \ge Y(0.25) \ge C(0.2)$ | $A, Y \leftarrow B$ |
| | $\tilde{q}(C) = 0.4$ | $B$ | $A(0.5) \ge B(0.3) \ge Y(0.25)$ | $A, B$ |

**Remark 2.** _Table 1 shows that_ **_Rheo-proxy_** _design fixes the sampled slot at rank $m + 1$ within a single pool, making the local sibling order frozen. Yet across the full tree, the realized token $Y$ still enters the path scores of all descendants, and this in turn determines which branches survive global pruning. Hence, the_ **_pruned tree topology_** _remains an endogenous random variable coupled with the sampled tokens, and a rigorous proof must account for this compounding randomness (Appendix C)._

We derive a closed-form per-layer acceptance rate (Theorem 3); the proof and a comparison with the natural RRSw baseline (which places the sampled token later) are deferred to Appendices D.1–D.3. As shown in Appendix D.3, under the approximation of Eq. (19), Rheo dominates RRSw, which directly motivates the stochastic-first strategy of Algorithm 1; this dominance is not guaranteed for every pair ( _p, q_ ) without the approximation (Appendix F).

**Theorem 3** (Single-layer acceptance rate) **.** _Fix a parent prefix and a local pool size $n$ that is determined before sampling (i.e., not conditioned on which candidates survive global pruning). Given the resulting candidate pool $C$ with $|C| = n$ and $s \neq -1$ in Algorithm 1, let $\mathrm{Top}_n$ be the $n$ highest-$q$ tokens and $x_n$ the $n$-th. The per-layer acceptance rate, averaged over $Y \sim \tilde{q}$ and the randomness of Algorithm 1, is_

$$
\begin{aligned}
A^{\text{Rheo}} &= \sum_{v \in \text{Top}_{n-1}} p(v) + \sum_{v \notin \text{Top}_{n-1}} \min\left(p(v), \tilde{q}(v)\right) + r(x_n)\sum_{v \in \text{Top}_{n-1}} \max\left(0, \tilde{q}(v) - p(v)\right) \\
&\le \sum_{v \in \text{Top}_n} p(v) + \sum_{v \notin \text{Top}_n} \min\left(p(v), \tilde{q}(v)\right),
\end{aligned}
\tag{2}
$$

_where $r = \mathrm{norm}(\max(0, p - \tilde{q}))$. In addition, $A^{\text{Rheo}} = \sum_{v \in \text{Top}_n} p(v)$ for $s = -1$._

## 5 Experiments

### 5.1 Experimental Setup

**Datasets and Models.** We evaluate RheoSampling across six diverse benchmarks: Alpaca [21], GSM8K [5], HumanEval [3], MT-bench [26], Natural Questions [10], and CNN/DailyMail [16]. Each dataset consists of 80 questions, spanning instruction following, mathematical reasoning, code generation, multi-turn dialogue, question answering, and summarization, ensuring a comprehensive assessment of generation quality and efficiency. For target models, we employ Llama-3.1-8B-Instruct [6], Vicuna-13B-v1.3 [26], and DeepSeek-R1-Distill-Llama-8B [7]. All draft models use the officially released EAGLE-3 checkpoints [14] without further fine-tuning.

**Metrics and Implementation.** We report two primary metrics: _average acceptance length_ ( _τ_ ), defined as the average number of tokens accepted per drafting-verification cycle, and _actual speedup_ , measured as the wall-clock time reduction relative to autoregressive decoding. Our implementation builds upon the open source EAGLE codebase [13, 12, 14]. The default size of the decoding tree is 60 and the draft depth is 8, following the original EAGLE-3 setting. All experiments are conducted on a single NVIDIA A6000 GPU over three independent runs with different random seeds. Unless otherwise specified, we adopt the default temperature _T_ = 1.0 and the rheostat parameter _m_ = 1.

### 5.2 Main Results

Table 2 presents the end-to-end evaluation of RheoSampling against the vanilla Top- _K_ baseline across six benchmarks and three target models. RheoSampling achieves consistent improvements in mean acceptance length ( _τ_ ) across all configurations, with mean gains (averaged over the six benchmarks) ranging from +0.14 (Vicuna-13B) to +0.22 (DeepSeek-R1-Distill-8B). The absolute improvement varies by task and model, reflecting differences in draft-target alignment and distribution tail mass. Nevertheless, the average gains over pure top- _K_ sampling are consistently observed across all three random seeds.

These improvements in acceptance length translate directly into wall-clock speedup, though the relative speedup improvement is slightly smaller than the _τ_ gain. For instance, on Llama-3.1-8B, _τ_ improves by 4.2% (5.04 _→_ 5.25) while speedup increases by 3.2% (2.84 _× →_ 2.93 _×_ ). This stems from the additional overhead of sampling and verifying the stochastic probe, which is not present in the pure Top- _K_ baseline. Nevertheless, the net speedup is positive across all models, confirming that the theoretical benefits of stochastic exploration outweigh its marginal computational cost.

### 5.3 Ablation Study on Rheostat Parameter

As shown in Figure 3, _m_ = 1 achieves the best or near-best performance in most settings. _m_ = 0 and _m_ = 2 remain viable and outperform the Top- _K_ baseline, but _m ≥_ 3 suffers from diminishing proxy probability, so the sampled token is pruned during reranking, yielding marginal gains.

**Verification perspective.** When _m_ = 0, the residual distribution _q_ ˜ degenerates to the full draft distribution _q_ , reducing the verification of the sampled token to standard rejection sampling. As a result, the OT-based probability reallocation, which benefits from the exclusion of top- _m_ mass to raise the normalized residual probability, is not fully exploited. As _m_ increases, the top- _m_ mass enters the normalization denominator, enabling higher theoretical acceptance bounds under the OT framework; however, excessively large _m_ suppresses the proxy probability below the survival threshold, preventing the sampled token from realizing these gains in the final tree.

Table 2: Main results with EAGLE-3 on six different tasks. We report the mean acceptance length (mean±std over 3 runs) and the end-to-end speedup. V-13B, L31-8B and DSL-8B denote Vicuna-13B-v1.3, Llama-3.1-8B-Instruct and DeepSeek-R1-Distill-Llama-8B, respectively.

| Model | Sampling | Alpaca | Math | Code | MT | QA | Sum | $\tau$ | Speedup |
|---|---|---|---|---|---|---|---|---|---|
| V-13B | Top- _K_ | 5.59±0.09 | 5.85±0.09 | 6.66±0.13 | 5.69±0.06 | 4.91±0.08 | 5.80±0.03 | 5.75±0.03 | 3.37 _×_ |
| V-13B | Rheo | **5.92**±0.05 | **5.87**±0.05 | **6.72**±0.06 | **5.88**±0.09 | **5.00**±0.04 | **5.94**±0.07 | **5.89**±0.03 | **3.43** _×_ |
| L31-8B | Top- _K_ | 5.68±0.02 | 5.50±0.03 | 6.11±0.09 | 4.60±0.06 | 3.89±0.04 | 4.49±0.07 | 5.04±0.02 | 2.84 _×_ |
| L31-8B | Rheo | **6.03**±0.12 | **5.60**±0.08 | **6.23**±0.03 | **4.84**±0.14 | **4.14**±0.04 | **4.66**±0.07 | **5.25**±0.03 | **2.93** _×_ |
| DSL-8B | Top- _K_ | 4.48±0.04 | 6.70±0.05 | 5.43±0.09 | 4.93±0.02 | 4.08±0.05 | 4.32±0.06 | 4.99±0.01 | 2.89 _×_ |
| DSL-8B | Rheo | **4.79**±0.06 | **6.71**±0.07 | **5.79**±0.05 | **5.16**±0.05 | **4.35**±0.05 | **4.47**±0.06 | **5.21**±0.02 | **2.99** _×_ |

Figure 3: Ablation on the rheostat parameter _m_ . **Top row:** Llama-3.1-8B-Instruct across tasks (GSM8K, HumanEval, Natural Questions). **Bottom row:** Results on MT-bench across different target models (Llama-3.1-8B-Instruct, DeepSeek-R1-Distill-Llama-8B, Vicuna-13B-v1.3).

**Tree structure perspective.** The impact of the sampled token on tree topology depends on its assigned slot. Under _m_ = 0, the proxy equals _q_ ( _x_ 1) with ties broken in favor of the sampled slot, anchoring the token at the first slot. Therefore, if the sampled token coincides with the original top-1 candidate, the behavior of tree expansion and pruning at this node is effectively identical to pure Top- _K_ ; otherwise, the tree will alter, introducing unpredictable structural deviation. In this sense, _m_ = 0 is an exception: it may preserve the original structure by chance, or perturb it significantly. By contrast, for any _m >_ 0, the proxy injection definitely affects the tree structure, though the impact becomes increasingly modest as _m_ grows and more deterministic tokens precede the sampled one.

**The sweet spot of rheostat.** Under standard stochastic decoding conditions, _m_ = 1 strikes a favorable balance: it anchors the sampled token at the second slot, ensuring sufficient proxy mass to survive reranking while fully leveraging the OT-based verification advantage. The structural impact is moderate and stable, unlike the all-or-nothing behavior of _m_ = 0. In fact, this trade-off is temperature-dependent. We analyze this interaction in Section 5.4.

Figure 4: Temperature ablation on Llama-3.1-8B-Instruct across MT-bench, GSM8K, and HumanEval. The dashed grey line marks the _T_ = 0 (greedy decoding) reference.

### 5.4 Impact of Temperature

**Decoupling tree construction from temperature.** An important implementation detail is that tree construction (expansion and reranking) operates on the _original_ draft probabilities without temperature scaling, consistent with standard EAGLE practice. Temperature only affects the sampling and verification stages. This decoupling is necessary because low temperatures can distort the relative ranking of tokens and destroy the ordinal information.

**Acceptance Overview.** Figure 4 demonstrates the impact of temperature. As temperature decreases, the distribution becomes increasingly sharp, causing any probability-based sampling to degenerate toward deterministic top-token selection. Mathematically, the verification strategies such as Top- _K_ , RRS-based or our OT-based scheme become nearly equivalent in this limit, and their difference in acceptance rate narrows. All methods exhibit rising acceptance lengths as _T_ drops, though their respective structural behaviors remain distinct.

**Degeneracy asymmetry.** When _T →_ 0, RheoSampling degenerates along two axes: _sampling degeneracy_ (the stochastic probe converges to deterministic selection) and _structural degeneracy_ (the tree topology matches pure Top- _K_ ). Yet _m_ = 0 and _m_ = 1 degenerate differently. Under _m_ = 0, the proxy is _q_ ( _x_ 1) + _ϵ_ . At low temperature, the residual concentrates on the true top-1 candidate, which is almost surely sampled. Since the proxy closely matches the original top-1 probability used for tree construction, the resulting topology is identical to pure Top- _K_ . Thus, _m_ = 0 achieves _dual degeneracy_ : both sampling and structure collapse to the Top- _K_ baseline. Under _m_ = 1, only sampling degenerates. At _T →_ 0, the residual concentrates on the true second-ranked token, but its proxy min _{q_ ( _x_ 1) _, z}_ does not equal its original probability _q_ ( _x_ 2). While verification evaluates the token using its true sampling probability, tree construction still operates on a mismatched proxy, perturbing path scores. Consequently, _m_ = 1 exhibits only _single degeneracy_ : sampling collapses to Top- _K_ , but the tree structure remains distinct. This structural discrepancy causes the acceptance gap between _m_ = 1 and the Top- _K_ / _m_ = 0 baselines as _T →_ 0.

**Remarks on proxy design.** As discussed in Section 4 and Lemma 4, any proxy probability that does not depend on the realized sampled token and is no smaller than _q_ ( _xm_ +1) (with ties broken in favor of the sampled slot) preserves the losslessness guarantee. Setting the proxy to _q_ ( _xm_ +1) + _ϵ_ would achieve the “dual degeneracy” for arbitrary _m_ at low temperature, since the sampled token would carry its true original ranking probability into tree construction. Conversely, our choice of min _{q_ ( _xm_ ) _, z}_ prioritizes the survival probability of the sampled token during reranking by granting it a larger proxy mass. _Both proxy designs are valid instantiations within the RheoSampling framework; the choice of proxy is a matter of empirical tuning, not theoretical necessity._

## 6 Related Work

**Speculative decoding and tree structures.** Speculative decoding introduces a drafting-verification paradigm that accelerates LLM inference without sacrificing generation quality [11, 2]. Early works primarily employed static tree structures for parallel verification, such as the manually designed trees in Medusa [1] and SpecInfer [15], as well as EAGLE-1 [13]. Subsequent research shifted towards dynamic, context-aware tree construction. EAGLE-2 [12] and EAGLE-3 [14] employ an expand-then-rerank paradigm that adaptively selects candidates based on path probabilities. Opt-Tree [23] shares the motivation for context-aware dynamic construction, employing a slightly different optimization-based approach. Sequoia [4] adopts a hardware-aware tree topology via dynamic programming.

**Multi-draft verification strategies.** Verification strategies have evolved from chain-based to tree-based settings. SpecInfer [15] introduced Recursive Rejection Sampling (RRS) for multi-draft scenarios, later refined into RRS without replacement [13, 4, 25, 9] to prevent repeat sampling of identical tokens. From an optimal transport (OT) perspective, SpecTr [20] first formulated multi-draft verification as OT problem. Subsequent works such as SpecHub [19] and Greedy method [8] explored hybrid drafting strategies that combine deterministically selected drafts with sampled tokens. However, these approaches are designed for static candidate pools, whereas RheoSampling integrates hybrid stochasticity into _dynamic_ tree construction, enabling context-aware expansion with lossless OT-based verification.

## 7 Conclusion

We present **RheoSampling** , resolving the one-hot dilemma in dynamic-tree speculative decoding where deterministic expansion inherently conflicts with stochastic generation. By assigning a sampled token a _proxy probability_ for context-aware tree construction and its _true sampling probability_ for OT-based verification, our dual-identity framework successfully decouples topology from randomness. Crucially, we establish the first rigorous proof of losslessness for stochastic dynamic trees through a novel equivalence-class analysis that compresses the otherwise intractable probability space. Coupled with a sparse draft mechanism, RheoSampling translates these theoretical guarantees into consistent empirical speedups and superior acceptance rates over state-of-the-art baselines. By unifying dynamic topologies with mathematically sound stochastic sampling, this work provides a foundational template for adapting advanced verification algorithms to complex tree structures.

## Acknowledgments and Disclosure of Funding

We thank the Academy of Mathematics and Systems Science, Chinese Academy of Sciences, The University of Tokyo, and Lenovo AI Technology Center for their support of this work.

## References

- [1] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _Proceedings of the International Conference on Machine Learning_ .

- [2] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ .

- [3] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. 2021. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_ .

- [4] Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. 2024. Sequoia: Scalable and robust speculative decoding. In _Advances in Neural Information Processing Systems 37: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024_ .

- [5] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_ .

- [6] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, et al. 2024. The llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ .

- [7] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang, Shirong Ma, Xiao Bi, Xiaokang Zhang, Xingkai Yu, Yu Wu, Z. F. Wu, Zhibin Gou, Zhihong Shao, Zhuoshu Li, Ziyi Gao, Aixin Liu, Bing Xue, Bingxuan Wang, Bochao Wu, Bei Feng, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chong Ruan, Damai Dai, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Hanwei Xu, Honghui Ding, Huazuo Gao, Hui Qu, Hui Li, Jianzhong Guo, Jiashi Li, Jingchang Chen, Jingyang Yuan, Jinhao Tu, Junjie Qiu, Junlong Li, J. L. Cai, Jiaqi Ni, Jian Liang, Jin Chen, Kai Dong, Kai Hu, Kaichao You, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Liang Zhao, Litong Wang, Liyue Zhang, Lei Xu, Leyi Xia, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingxu Zhou, Meng Li, Miaojun Wang, Mingming Li, Ning Tian, Panpan Huang, Peng Zhang, Qiancheng Wang, Qinyu Chen, Qiushi Du, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, R. J. Chen, R. L. Jin, Ruyi Chen, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shengfeng Ye, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, S. S. Li, Shuang Zhou, Shaoqing Wu, Tao Yun, Tian Pei, Tianyu Sun, T. Wang, Wangding Zeng, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, W. L. Xiao, Wei An, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xiaowen Sun, Xiaoxiang Wang, Xinnan Song, Xinyi Zhou, Xianzu Wang, Xinxia Shan, Y. K. Li, Y. Q. Wang, Y. X. Wei, Yang Zhang, Yanhong Xu, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Yu, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yuan Ou, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Y. X. Zhu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Ying Tang, Yukun Zha, Yuting Yan, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhicheng Ma, Zhigang Yan, Zhiyu Wu, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Zizheng Pan, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, and Zhen Zhang. 2025. Deepseek-r1 incentivizes reasoning in llms through reinforcement learning. _Nature_ , 645(8081):633–638.

- [8] Zhengmian Hu, Tong Zheng, Vignesh Viswanathan, Ziyi Chen, Ryan A. Rossi, Yihan Wu, Dinesh Manocha, and Heng Huang. 2025. Towards optimal multi-draft speculative decoding. In _Proceedings of the International Conference on Learning Representations_ .

- [9] Wonseok Jeon, Mukul Gagrani, Raghavv Goel, Junyoung Park, Mingu Lee, and Christopher Lott. 2024. Recursive speculative decoding: Accelerating LLM inference via sampling without replacement. _arXiv preprint arXiv:2402.14160_ .

- [10] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. 2019. Natural questions: A benchmark for question answering research. _Transactions of the Association for Computational Linguistics_ , 7:452–466.

- [11] Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA_ .

- [12] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE-2: faster inference of language models with dynamic draft trees. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, EMNLP 2024, Miami, FL, USA, November 12-16, 2024_ .

- [13] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE: speculative sampling requires rethinking feature uncertainty. In _Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024_ .

- [14] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Annual Conference on Neural Information Processing Systems_ .

- [15] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. 2024. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3, ASPLOS 2024, La Jolla, CA, USA, 27 April 2024- 1 May 2024_ .

- [16] Ramesh Nallapati, Bowen Zhou, Cícero Nogueira dos Santos, Çaglar Gülçehre, and Bing Xiang. 2016. Abstractive text summarization using sequence-to-sequence rnns and beyond. In _Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning, CoNLL 2016, Berlin, Germany, August 11-12, 2016_ .

- [17] OpenAI. 2023. GPT-4 technical report. _arXiv preprint arXiv:2303.08774_ .

- [18] OpenAI. 2026. Openai GPT-5 system card. _arXiv preprint arXiv:2601.03267_ .

- [19] Ryan Sun, Tianyi Zhou, Xun Chen, and Lichao Sun. 2024. Spechub: Provable acceleration to multi-draft speculative decoding. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, EMNLP 2024, Miami, FL, USA, November 12-16, 2024_ .

- [20] Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, and Felix X. Yu. 2023. Spectr: Fast speculative decoding via optimal transport. In _Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023_ .

- [21] Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. 2023. Stanford alpaca: An instruction-following llama model. `https://github.com/tatsu-lab/stanford_alpaca` .

- [22] Rahul Krishna Thomas and Arka Pal. 2026. Global resolution: Optimal multi-draft speculative sampling via convex optimization. In _The Fourteenth International Conference on Learning Representations_ .

- [23] Jikai Wang, Yi Su, Juntao Li, Qingrong Xia, Zi Ye, Xinyu Duan, Zhefeng Wang, and Min Zhang. 2025. Opt-tree: Speculative decoding with adaptive draft tree structure. _Trans. Assoc. Comput. Linguistics_ .

- [24] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. 2025. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_ .

- [25] Sen Yang, Shujian Huang, Xinyu Dai, and Jiajun Chen. 2024. Multi-candidate speculative decoding. _arXiv preprint arXiv:2401.06706_ .

- [26] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. 2023. Judging llm-as-a-judge with mt-bench and chatbot arena. In _Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023_ .

## A Comparison on Verification Strategies

While RheoSampling’s hybrid draft strategy inherently improves acceptance by covering the distribution tail, the verification algorithm itself also contributes to the final rate. As we have mentioned in 3.3, we design RheoVerification from an Optimal Transport perspective, achieving a higher acceptance rate for the sampled token while maintaining losslessness. In contrast, Recursive Rejection Sampling without replacement (RRSw) processes candidates sequentially without such global optimization.

Table 3 presents the end-to-end performance across multiple benchmarks. RheoSampling paired with RRSw already outperforms the vanilla Top- _K_ baseline, confirming the benefit of injecting stochasticity into the draft tree. Replacing RRSw with RheoVerification yields further consistent gains, validating that the RheoVerification captures additional acceptance probability beyond sequential rejection.

To isolate the pure effect of the verification strategy, we conduct a controlled demo experiment on MT-bench with fixed settings: draft depth is restricted to one layer, and the three candidate slots are set to top-1, sampled token, and the highest-ranked token outside the first two. Under this configuration, the difference between the two Rheo rows stems solely from the verification algorithm. As shown in Table 4, RheoVerification achieves 85.4% acceptance, compared to 83.5% under RRSw and 80.0% under vanilla Top- _K_ . The 3.5% gap between RRSw and Top- _K_ reflects the gain from hybrid sampling alone, while the additional 1.9% gap between RheoVerification and RRSw precisely reflects the gain from OT-based mass allocation.

Table 3: End-to-end performance comparison across benchmarks. RheoSampling combined with RheoVerification consistently outperforms both the RRSw variant and the vanilla Top- _K_ baseline.

| Sampling | Verification | Alpaca | GSM8K | HumanEval | MT-bench | Natural Q. | CNN/DM | Average |
|---|---|---|---|---|---|---|---|---|
| Top- _K_ | Vanilla | 5.68 | 5.50 | 6.11 | 4.60 | 3.89 | 4.49 | 5.04 |
| Rheo | RRSw | 5.88 | 5.47 | 6.18 | 4.67 | 4.09 | 4.58 | 5.15 |
| | Rheo | **6.03** | **5.60** | **6.23** | **4.84** | **4.14** | **4.66** | **5.25** |

Table 4: Acceptance rate comparison under controlled settings (MT-bench, draft depth=1, fixed candidate slots: top-1, sampled-1, and top-1 of remaining).

| Sampling | Verification | Acceptance |
|---|---|---|
| Top- _K_ | Vanilla | 80.0% |
| Rheo | RRSw | 83.5% |
| | Rheo | **85.4%** |

## B Discussion on Sparse Draft Probability

To validate the practical impact of sparse draft distributions, we conduct ablation studies on MT-bench, measuring draft coverage, acceptance length ( _τ_ ), and drafting latency across varying support sizes. Results are summarized in Table 5.

**Impact on acceptance rate.** As shown in Table 5, the primary purpose of the _Full_ configuration is to provide an empirical reference value (4.89) using the dense draft distribution. Sparse support sizes from 128 to 1024 achieve comparable _τ_ values (4.78–4.85), confirming that truncation does not systematically degrade acceptance performance. This is expected for two reasons: first, even at support size 128, the coverage of the original draft distribution exceeds 91% on MT-bench (even higher on other datasets such as _∼_ 96% on Alpaca and _∼_ 95% on HumanEval), meaning the sparse and dense distributions are nearly identical for practical purposes. Second, the sparse operation only affects the single stochastically sampled token, leaving all deterministic top- _K_ candidates untouched. The minor fluctuations in _τ_ across support sizes are well within statistical noise, and notably, the 128-support configuration actually outperforms the 512-support variant, suggesting that sparse approximation does not introduce consistent penalty.

**Latency.** For support sizes below 1024, drafting latency remains stable (within _±_ 0.2 ms of the 128 baseline), indicating that sparse truncation introduces negligible overhead to the overall tree construction pipeline. We adopt 128 as the default to avoid over-engineering hyperparameters.

Table 5: Effect of sparse support size on draft coverage and average acceptance length ( _τ_ ). The _Full_ row provides an empirical reference using the dense vocabulary distribution. Drafting latency is reported for completeness; the Full configuration uses native PyTorch operators such as concatenation and multinomial, and is not optimized for speed.

| Sampling | Support Size | Coverage of q | $\tau$ | Drafting Latency |
|---|---|---|---|---|
| Rheo | 128 | 91.0% | 4.84 | 13.1 ms |
| | 256 | 91.8% | 4.85 | 13.2 ms |
| | 512 | 92.2% | 4.78 | 13.3 ms |
| | 1024 | 94.1% | 4.83 | 13.3 ms |
| | Full | 100.0% | 4.89 | 18.8 ms<sup>_†_</sup> |
| Top-K | N/A | N/A | 4.60 | 12.9 ms |

> _†_ PyTorch native implementation over the full vocabulary and not optimized for speed; included as a _τ_ reference only.

## C Losslessness of RheoSampling

### C.1 Setup and Notation

Let _p_ denote the target next-token distribution at a given decoding layer, conditioned on the prefix generated so far. Let _q_ denote the original draft distribution over the full/sparse vocabulary _V_ .

**Hybrid candidate pool.** For a fixed parent node, the top- _m_ deterministic tokens _{x_ 1 _, . . . , xm}_ with probabilities _{q_ ( _xi_ ) _}_<sup>_m_</sup> _i_ =1<sup>, and the residual mass</sup>

$$
z = 1 - \sum_{i=1}^{m} q(x_i).
$$

The stochastic token _Y_ is sampled from the tail distribution

$$
\tilde{q}(Y) = \frac{q(Y)}{z}, \qquad \forall Y \notin \{x_1, \ldots, x_m\}.
$$

The remaining _K − m −_ 1 slots are filled with the highest-ranked tokens from _V \ {x_ 1 _, . . . , xm, Y }_ without replacement, denoted _{Xm_ +2 _, . . . , XK}_ . Each node in the candidate pool carries a _proxy probability_ for tree construction:

- Top- _m_ tokens: _q_ proxy( _xi_ ) = _q_ ( _xi_ ), _i_ = 1 _, . . . , m_ ;

- Sampled token: _q_ proxy( _Y_ ) = min _{q_ ( _xm_ ) _, z}_ ;

- Fill tokens: _q_ proxy( _Xj_ ) = _q_ ( _Xj_ ), _j_ = _m_ + 2 _, . . . , K_ .

_Special case m_ = 0 _._ Here _xm_ is undefined and _z_ = 1. We set _q_ proxy( _Y_ ) = _q_ ( _x_ 1) + _ϵ_ as in Section 3, where + _ϵ_ is symbolic: numerically _q_ proxy( _Y_ ) = _q_ ( _x_ 1), and any tie with a fill token is resolved in favor of the sampled slot, which occupies the first (leftmost) slot and is therefore handled by the sibling-order tie-breaking rule below. Throughout this appendix, min _{q_ ( _xm_ ) _, z}_ is read as this convention when _m_ = 0.

**Path scores and global pruning.** For any node _u_ in the unpruned tree _U_ , its path proxy score is the product of proxy probabilities along the root-to- _u_ path. The global pruning operator Prune _R_ ( _U_ ) retains exactly the _R_ nodes with highest path scores (ties broken arbitrarily but deterministically). Given _U_ , the pruned tree _TR_ = Prune _R_ ( _U_ ) is fully deterministic.

**Tie-breaking rule.** Global top- _R_ pruning ranks nodes first by path proxy score in descending order. When scores are equal, we break ties by depth (shallower nodes prioritized over deeper nodes) and then by left-to-right sibling order. Under this rule, the pruned dynamic tree is always ancestor-closed and connected.

**Verification input.** At a fixed layer _ℓ_ of the pruned tree _TR_ , let _C_ = _{u_ 1 _, . . . , un}_ be the set of candidate tokens at that layer, and let _s ∈{−_ 1 _,_ 1 _, . . . , n}_ indicate the index of the sampled token ( _s_ = _−_ 1 if the sampled node was pruned away).

### C.2 Structural Properties of the Proxy Scores

The first lemma states that, within any single candidate pool, the sampled token is always ranked above every fill token, regardless of its realized identity.

**Lemma 4** (Local ranking preservation) **.** _The proxy probability of the sampled token satisfies_

$$
q_{\text{proxy}}(Y) = \min\{q(x_m), z\} \ge q(x_{m+1}),
$$

_where $q(x_{m+1})$ is the $(m + 1)$-th largest probability in the draft distribution $q$. Consequently, the proxy probability of every fill token $X_j$ satisfies $q(X_j) \le q_{\text{proxy}}(Y)$._

_Proof._ By sorting, _q_ ( _xm_ +1) _≤ q_ ( _xm_ ). Moreover $z = \sum_{i=m+1}^{|V|} q(x_i) \ge q(x_{m+1})$. Hence _q_ ( _xm_ +1) _≤_ min _{q_ ( _xm_ ) _, z}_ = _q_ proxy( _Y_ ). For _m_ = 0, _q_ proxy( _Y_ ) = _q_ ( _x_ 1) numerically, and the bound holds with equality. Since every fill token is drawn from _V \ {x_ 1 _, . . . , xm, Y }_ , its proxy probability is at most _q_ ( _xm_ +1).

Lemma 4 guarantees that, although the _identities_ of the fill tokens _Xj_ depend on the realized _Y_ (due to sampling without replacement), their _scores_ can never surpass the sampled token’s proxy score. This fixes the sampled node at rank _m_ + 1 inside its sibling group.

The second lemma captures the ancestor-closed nature of global pruning.

**Lemma 5** (Ancestor monotonicity) **.** _For any node $u$ in an unpruned dynamic tree $U$, let $S(u)$ denote its path proxy score (the product of proxy probabilities along the root-to-$u$ path). If $v$ is a child of $u$, then $S(v) \le S(u)$._

_Proof. $S(v) = S(u) \cdot q_{\text{proxy}}(v)$ and $q_{\text{proxy}}(v) \le 1$ by construction._

### C.3 Proof of Theorem 1 via Equivalence Classes

We now turn to the main result. For any unpruned tree _U_ and any positive integer _R_ , the pruned tree _TR_ = Prune _R_ ( _U_ ) is a deterministic function of _U_ . We define the equivalence class

$$
[U]_R = \left\{ U' \mid \mathrm{Prune}_R(U') = T_R \right\},
$$

which collects all unpruned trees that prune to the same _R_ -node tree. Let Rheo([ _U_ ] _R_ ) denote the random output sequence obtained by running Algorithm 1 layer-by-layer on _TR_ . The randomness of Rheo([ _U_ ] _R_ ) is fully from the internal coin flips of Algorithm 1. As in Theorem 1, once the output leaves _TR_ (the emitted token is a leaf or not a node of _TR_ ), the output is continued autoregressively from _p_ , so Rheo([ _U_ ] _R_ ) is defined for every length; throughout, **Seq** = ( _v_ 1 _, . . . , vL_ ) has an arbitrary fixed length _L_ and the event _{_ Rheo = **Seq** _}_ refers to the first _L_ output tokens.

Our goal is to prove that, for any sequence **Seq** and any _R ≥_ 1,

$$
\mathbb{E}_{[U]_R}\!\left[\Pr\!\left(\mathrm{Rheo}([U]_R) = \mathbf{Seq}\right)\right] = p(\mathbf{Seq}), \tag{3}
$$

where _p_ ( **Seq** ) is the probability assigned to **Seq** by standard autoregressive sampling from the target model.

**Theorem 6** (Losslessness) **.** _Equation_ (3) _holds for every positive integer R and every sequence_ **Seq** _._

_Proof._ We proceed by mathematical induction on _R_ .

**Base case (** _R_ = 1 **).** The pruned tree _T_ 1 contains exactly one node, which must reside at depth 1 by Lemma 5. Two sub-cases arise:

_Case m_ = 0 _._ The retained node is the sampled token. Its proxy probability is _q_ ( _x_ 1) + _ϵ_ , so it is ranked first among the depth-1 candidates: no fill token exceeds _q_ ( _x_ 1), and any tie is broken in favor of the sampled slot. Consequently, Algorithm 1 performs standard rejection sampling with proposal _q_ ˜ and target _p_ . The losslessness is trivial.

_Case m >_ 0 _._ The retained node is the top-1 deterministic candidate. Algorithm 1 sets _s_ = _−_ 1 and _r ← p_ , so the output is sampled directly from _p_ .

In both cases, the expectation E[ _U_ ]1 [Pr(Rheo([ _U_ ]1) = **Seq** )] = _p_ ( **Seq** ).

**Inductive hypothesis.** Assume that for _R_ = _k_ and all sequences **Seq**,

$$
\mathbb{E}_{[U]_R}\!\left[\Pr\!\left(\mathrm{Rheo}([U]_R) = \mathbf{Seq}\right)\right] = p(\mathbf{Seq}). \tag{4}
$$

**Inductive step (** _R_ = _k_ + 1 **).** Fix an arbitrary equivalence class [ _U_ ] _k_ and consider all unpruned trees _U_<sup>_′_</sup> _∈_ [ _U_ ] _k_ . For each such _U_<sup>_′_</sup> , let _u_<sup>_′_</sup> be the unique node in Prune _k_ +1( _U_<sup>_′_</sup> ) _\_ Prune _k_ ( _U_<sup>_′_</sup> ) (the newly admitted ( _k_ + 1)-th node). The following structural fact is essential and its proof is deferred to Appendix C.4.

**Lemma 7** (Slot determinism) **.** _For any equivalence class_ [ _U_ ] _k, if the node u_<sup>_′_</sup> = Prune _k_ +1( _U_<sup>_′_</sup> ) _\_ Prune _k_ ( _U_<sup>_′_</sup> ) _exists for some U_<sup>_′_</sup> _∈_ [ _U_ ] _k, then_

_1._ **_(Topological invariance)_** _The slot of u_<sup>_′_</sup> _are identical across all U_<sup>_′_</sup> _∈_ [ _U_ ] _k, which means that_ Prune _k_ +1( _U_<sup>_′_</sup> ) _have the same topological structure for all U_<sup>_′_</sup> _∈_ [ _U_ ] _k._ 

_2._ **_(Deterministic consistency)_** _If the slot type of u_<sup>_′_</sup> _is deterministic (top-m slot or fill slot), then_ Prune _k_ +1( _U_<sup>_′_</sup> ) _is identical for every U_<sup>_′_</sup> _∈_ [ _U_ ] _k, which means_ [ _U_ ] _k_ +1 _⊂_ [ _U_ ] _k._ 

_3._ **_(Stochastic fidelity)_** _If the slot type of u_<sup>_′_</sup> _is sampled, then_ $[U]_k = \bigsqcup_v [U]_k^{(v)}$ _are partitioned into disjoint subclasses according to the realized token $v$ of $u'$, and the proportion of each subclass equals $\tilde{q}(v)$._ 

By Lemma 5 and the tie-breaking rule, _u_<sup>_′_</sup> is a leaf in _Tk_ +1 = Prune _k_ +1( _U_<sup>_′_</sup> ), so it affects only the single layer _ℓ_ where it resides. Let _Tk_ = Prune _k_ ( _U_<sup>_′_</sup> ) (which is constant for all _U_<sup>_′_</sup> _∈_ [ _U_ ] _k_ by definition) and let _C_ be the candidate set of _Tk_ at layer _ℓ_ .

We now split the analysis according to the slot type of _u_<sup>_′_</sup> .

_Case 1: deterministic slot (top-m or fill)._ By Lemma 7(2), the pruned tree _Tk_ +1 is identical for every _U_<sup>_′_</sup> _∈_ [ _U_ ] _k_ . During RheoSampling, the verification on _Tk_ and _Tk_ +1 proceeds identically until layer _ℓ_ . Algorithm 1 processes _u_<sup>_′_</sup> as an additional point mass in the sequential-rejection pool. Whether _u_<sup>_′_</sup> is accepted directly or bypassed, the total probability mass allocated to each token remains governed by the target distribution _r_ (or _p_ ). The presence of _u_<sup>_′_</sup> alters only the acceptance length, not the marginal output distribution at layer _ℓ_ . Moreover, since _u_<sup>_′_</sup> is a leaf of _Tk_ +1, by the same continuation argument as in Case 2 below, the conditional law of the tokens after layer _ℓ_ given the emitted token is identical for _Tk_ and _Tk_ +1. Hence, for every _U_<sup>_′_</sup> _∈_ [ _U_ ] _k_ ,

$$
\Pr\!\left(\mathrm{Rheo}([U']_{k+1}) = \mathbf{Seq}\right) = \Pr\!\left(\mathrm{Rheo}([U]_k) = \mathbf{Seq}\right). \tag{5}
$$

_Case 2: sampled slot._ By Lemma 7(3), the equivalence class [ _U_ ] _k_ is partitioned into subclasses [ _U_ ]<sup>(</sup> _k_<sup>_v_)</sup> indexed by the realized token _v_ of _u_<sup>_′_</sup> , with Pr( _U_<sup>_′_</sup> _∈_ [ _U_ ]<sup>(</sup> _k_<sup>_v_))=</sup><sup>_q_˜(</sup><sup>_v_).For each</sup><sup>_v_,the pruned tree</sup> is _Tk_<sup>(</sup> +1<sup>_v_)=</sup><sup>_Tk∪{u_</sup> _v_<sup>_′}_, where</sup><sup>_u′_</sup> _v_<sup>denotes the sampled node filled with token</sup><sup>_v_.At layer</sup><sup>_ℓ_,</sup><sup>_Tk_has</sup> _s_ = _−_ 1 (the sampled slot was previously empty), while _Tk_<sup>(</sup> +1<sup>_v_)has</sup><sup>_s̸_=</sup><sup>_−_1 pointing to</sup><sup>_u_</sup> _v_<sup>_′_with true</sup> sampling probability _q_ ˜( _v_ ).

Algorithm 1 first tests _u_<sup>_′_</sup> _v_<sup>with acceptance probability min(1</sup><sup>_, p_(</sup><sup>_v_)</sup><sup>_/q_˜(</sup><sup>_v_)).If accepted, the output at</sup> layer _ℓ_ is _v_ ; if rejected, the residual distribution

$$
r = \mathrm{norm}\left(\max(0, p - \tilde{q})\right)
$$

is verified over the deterministic candidate set _C_ . Let _h_ res( _C, vℓ_ ) denote the probability that Algorithm 1, operating on the deterministic set _C_ under target distribution _r_ , outputs token _vℓ_ (the token appearing in **Seq** at layer _ℓ_ ). A standard sequential-rejection argument shows _h_ res( _C, vℓ_ ) = _r_ ( _vℓ_ ).

Averaging over the realized token _v ∼ q_ ˜, the probability of emitting _vℓ_ at layer _ℓ_ is

$$
\begin{aligned}
&\sum_v \tilde{q}(v)\left[I(v = v_\ell)\min\left(1, \frac{p(v)}{\tilde{q}(v)}\right) + \left(1 - \min\left(1, \frac{p(v)}{\tilde{q}(v)}\right)\right) h_{\text{res}}(C, v_\ell)\right] \\
&= \min\left(p(v_\ell), \tilde{q}(v_\ell)\right) + h_{\text{res}}(C, v_\ell)\sum_v \max\left(0, \tilde{q}(v) - p(v)\right) \\
&= \min\left(p(v_\ell), \tilde{q}(v_\ell)\right) + \frac{\max\left(0, p(v_\ell) - \tilde{q}(v_\ell)\right)}{\sum_t \max(0, p(t) - \tilde{q}(t))} \cdot \sum_v \max\left(0, p(v) - \tilde{q}(v)\right) \\
&= \min\left(p(v_\ell), \tilde{q}(v_\ell)\right) + \max\left(0, p(v_\ell) - \tilde{q}(v_\ell)\right) = p(v_\ell).
\end{aligned}
\tag{6}
$$

Meanwhile, _Tk_ at layer _ℓ_ (with _s_ = _−_ 1 and _r ← p_ ) also emits _vℓ_ with probability _p_ ( _vℓ_ ).

It remains to check that the continuation after layer _ℓ_ is also unchanged. The two trees _Tk_ and _Tk_<sup>(</sup> +1<sup>_v_)</sup> coincide everywhere except for the leaf _u_<sup>_′_</sup> _v_<sup>, so the verification before layer</sup><sup>_ℓ_is identical.Conditional</sup> on emitting a token _w_ at layer _ℓ_ : if _w ∈ C_ , both trees descend into the same subtree of _w_ (which does not contain _u_<sup>_′_</sup> _v_<sup>); otherwise</sup><sup>_w_is either the leaf</sup><sup>_u′_</sup> _v_<sup>of</sup><sup>_T_(</sup> _k_ +1<sup>_v_)or not a node of either tree (note that</sup><sup>_v∈/C_,</sup> since the sampled token is distinct from its deterministic siblings), and in both trees the remaining tokens are drawn autoregressively from _p_ ( _· | v_ 1: _ℓ−_ 1 _, w_ ). Hence the conditional law of the tokens after layer _ℓ_ given ( _v_ 1: _ℓ−_ 1 _, w_ ) is identical for _Tk_ and _Tk_<sup>(</sup> +1<sup>_v_), and combining it with the equality of the</sup> layer- _ℓ_ marginals above, we obtain

$$
\mathbb{E}_{U' \in [U]_k}\!\left[\Pr\!\left(\mathrm{Rheo}([U']_{k+1}) = \mathbf{Seq}\right)\right] = \Pr\!\left(\mathrm{Rheo}([U]_k) = \mathbf{Seq}\right). \tag{7}
$$

**Completing the induction.** Combining Eq. (5) of Case 1 and Eq. (7) of Case 2, for every equivalence class [ _U_ ] _k_ we have

$$
\mathbb{E}_{U' \in [U]_k}\!\left[\Pr\!\left(\mathrm{Rheo}([U']_{k+1}) = \mathbf{Seq}\right)\right] = \Pr\!\left(\mathrm{Rheo}([U]_k) = \mathbf{Seq}\right). \tag{8}
$$

Taking expectation over all [ _U_ ] _k_ ,

$$
\begin{aligned}
\mathbb{E}_{[U]_{k+1}}\!\left[\Pr\!\left(\mathrm{Rheo}([U]_{k+1}) = \mathbf{Seq}\right)\right] &= \mathbb{E}_{[U]_k}\!\left[\mathbb{E}_{U' \in [U]_k}\!\left[\Pr\!\left(\mathrm{Rheo}([U']_{k+1}) = \mathbf{Seq}\right)\right]\right] \\
&= \mathbb{E}_{[U]_k}\!\left[\Pr\!\left(\mathrm{Rheo}([U]_k) = \mathbf{Seq}\right)\right] = p(\mathbf{Seq}),
\end{aligned}
\tag{9}
$$

where the last equality is the induction hypothesis (4). Thus Eq. (3) holds for _R_ = _k_ + 1.

By mathematical induction, Theorem 6 holds for every positive integer _R_ . Further, Theorem 1 holds and RheoSampling is lossless.

### C.4 Deferred Proof of Lemma 7 (Slot Determinism)

_Proof of Lemma 7._ We prove the three statements in order.

**Step 1: Existence of the** ( _k_ + 1) **-th slot in every** _U ∈_ [ _U_ ] _k_ **.** Fix _U_<sup>_′_</sup> _∈_ [ _U_ ] _k_ and let _u_<sup>_′_</sup> = Prune _k_ +1( _U_<sup>_′_</sup> ) _\_ Prune _k_ ( _U_<sup>_′_</sup> ). Let _P_<sup>_′_</sup> be the parent of _u_<sup>_′_</sup> . If _P_<sup>_′_</sup> is the root, it is expanded in every tree and the slot of _u_<sup>_′_</sup> trivially exists; otherwise _P_<sup>_′_</sup> _∈_ Prune _k_ ( _U_<sup>_′_</sup> ) = _Tk_ by Lemma 5. Because every _U ∈_ [ _U_ ] _k_ shares the same _Tk_ , it follows that _P_<sup>_′_</sup> _∈_ Prune _k_ ( _U_ ) for all _U ∈_ [ _U_ ] _k_ .

We claim that _P_<sup>_′_</sup> is expanded in every _U ∈_ [ _U_ ] _k_ . Suppose not: there exists some _U ∈_ [ _U_ ] _k_ in which _P_<sup>_′_</sup> is _not expanded_ . At depth _ℓ_ = depth( _P_<sup>_′_</sup> ), the tree-construction policy expands exactly the _K_ nodes with highest path scores. Since _P_<sup>_′_</sup> is expanded in _U_<sup>_′_</sup> (because its child _u_<sup>_′_</sup> exists), it belongs to the top- _K_ at depth _ℓ_ in _U_<sup>_′_</sup> . Since _P_<sup>_′_</sup> is _not expanded_ in _U_ , there must be _K_ other nodes at depth _ℓ_ in _U_ which are higher priority than _P_<sup>_′_</sup> . Because _P_<sup>_′_</sup> _∈ Tk_ and _Tk_ collects the globally highest _k_ nodes in _U_ , any node with higher priority than _P_<sup>_′_</sup> must also belong to _Tk_ . Thus these _K_ nodes all lie in _Tk_ = Prune _k_ ( _U_<sup>_′_</sup> ), and therefore appear at depth _ℓ_ in _U_<sup>_′_</sup> as well, with the same higher priority. Consequently, in _U_<sup>_′_</sup> the node _P_<sup>_′_</sup> is ranked below at least _K_ nodes at depth _ℓ_ and cannot be expanded. This creates a contradiction since _P_<sup>_′_</sup> has a child _u_<sup>_′_</sup> in _U_<sup>_′_</sup> . Hence _P_<sup>_′_</sup> is expanded in every _U ∈_ [ _U_ ] _k_ , and the child slot occupied by _u_<sup>_′_</sup> exists in all of them.

**Step 2: Score invariance and uniqueness.** Fix any _U ∈_ [ _U_ ] _k_ , let _u_ be its ( _k_ + 1)-th node, with parent _P_ , which is either the root or a node of _Tk_ . In both cases, its path score _STk_ ( _P_ ) is frozen by _Tk_ (the root has score 1) and is therefore identical across [ _U_ ] _k_ . Let slot( _u_ ) be the corresponding slot of _u_ in _U_ , then we inspect the three possible slot types of slot( _u_ ) to prove its path score _SU_ (slot( _u_ )) is also frozen by _Tk_ :

_Top-m slot._ The token _xi →_ slot( _u_ ) and its draft probability _q_ ( _xi_ ) are deterministic functions of the parent. Hence the slot score _SU_ (slot( _u_ )) = _STk_ ( _P_ ) _· q_ ( _xi_ ) is a constant over [ _U_ ] _k_ .

_Sampled slot._ The proxy probability _q_ proxy( _Y_ ) = min _{q_ ( _xm_ ) _, z}_ depends only on the top- _m_ probabilities and the residual mass, all of which are fixed before sampling. Thus the slot score _SU_ (slot( _u_ )) = _STk_ ( _P_ ) _· q_ proxy( _Y_ ) is likewise constant over all _U ∈_ [ _U_ ] _k_ , independent of the realized token _Y_ .

_Fill slot._ By Lemma 4, the sampled sibling always has proxy score at least _q_ ( _xm_ +1), dominating every fill token including _u_ . Therefore the sampled sibling of _u_ must already belong to _Tk_ , which freezes its realized token and hence the remaining vocabulary is deterministic. Consequently the fill token and its slot score _SU_ (slot( _u_ )) are identical across the whole equivalence class _U ∈_ [ _U_ ] _k_ .

Now fix _U, U_<sup>_′_</sup> _∈_ [ _U_ ] _k_ and let _u, u_<sup>_′_</sup> be their respective ( _k_ + 1)-th nodes. By Step 1, the slot of _u_ exists in _U_<sup>_′_</sup> and the slot of _u_<sup>_′_</sup> exists in _U_ . Let _σ_ and _σ_<sup>_′_</sup> denote these two slots, respectively. Then we create a particular tree _T_ = _Tk ∪{σ, σ_<sup>_′_</sup> _}_ with tokens _u → σ_ and _u_<sup>_′_</sup> _→ σ_<sup>_′_</sup> . In _U_ , since _u_ is the ( _k_ + 1)-th node, slot _σ_<sup>_′_</sup> cannot outrank _σ_ ; hence path score _SU_ ( _σ_<sup>_′_</sup> ) _≤ SU_ ( _σ_ ) and then _ST_ ( _σ_<sup>_′_</sup> ) _≤ ST_ ( _σ_ ). Symmetrically, in _U_<sup>_′_</sup> , we have _SU ′_ ( _σ_ ) _≤ SU ′_ ( _σ_<sup>_′_</sup> ) and then _ST_ ( _σ_ ) _≤ ST_ ( _σ_<sup>_′_</sup> ). Therefore _ST_ ( _σ_<sup>_′_</sup> ) = _ST_ ( _σ_ ) in tree _T_ . Because the global tie-breaking rule (depth first, then left-to-right) is deterministic and fixed, the same slot wins the ( _k_ + 1)-th rank in these three trees _U, U_<sup>_′_</sup> and _T_ . Hence _σ_ = _σ_<sup>_′_</sup> , establishing topological invariance (1).

**Step 3: Deterministic consistency (2).** If the slot type of _u_<sup>_′_</sup> is top- _m_ or fill, Step 2 shows that its token and score are both frozen by _Tk_ . Hence Prune _k_ +1( _U_<sup>_′_</sup> ) is identical for every _U_<sup>_′_</sup> _∈_ [ _U_ ] _k_ .

**Step 4: Stochastic fidelity (3).** If the slot of _u_<sup>_′_</sup> is sampled, its proxy score is constant (Step 2), while the realized token _Y_ is drawn from _q_ ˜ during tree construction. Moreover, _Tk_ contains no node whose token or score depends on _Y_ : such nodes are the fill siblings of this slot and the descendants of this slot, all of which rank below the slot itself (Lemma 4, Lemma 5, and the tie-breaking rule) and hence lie outside _Tk_ ; and, as in Step 1, whether a node of _Tk_ is expanded is determined only by higher-priority nodes, which also lie in _Tk_ . Thus membership in [ _U_ ] _k_ does not depend on _Y_ , and since _Y_ is sampled independently of the remaining randomness that determines _Tk_ , conditioning on [ _U_ ] _k_ leaves _Y ∼ q_ ˜. Because the survival of this slot in the global top-( _k_ + 1) depends only on the constant proxy score and not on realized sample token _u_<sup>_′_</sup> , the equivalence class [ _U_ ] _k_ is partitioned into subclasses $[U]_k^{(v)} = \{U' \in [U]_k \mid u' = v\}$ whose proportions are exactly _q_ ˜( _v_ ).

### C.5 Numerical Verification on an Enumerable Tree

Downstream accuracy parity is not a direct test of distributional fidelity, and sequence-level divergences cannot be estimated reliably on real LLM outputs. We therefore complement the proof with a controlled finite-state experiment in which both the exact target sequence distribution and every stochastic tree realization can be enumerated.

**Setup.** We use a vocabulary _{A, B, C, D, E}_ , _K_ = 3, _m_ = 1, draft depth 2, and a global pruning budget of _R_ = 6 out of the 3 + 3 _×_ 3 = 12 unpruned nodes. The draft and target distributions at the root and after each first token are listed in Table 6. At every parent, the candidate pool consists of the top-1 token, one token sampled from _q_ ˜, and the highest-probability remaining fill token; the sampled slot receives _q_ proxy = min _{q_ ( _x_ 1) _, z}_ . All three first-layer nodes are expanded by the same rule, with independent tail samples, after which global top-6 pruning is applied with the tie-breaking rule of Appendix C.1. Algorithm 1 is then executed layer by layer. If the first-layer output is not a node of the pruned tree, or the accepted node has no surviving child, the second token is drawn from _p_ ( _· |_ first token), which is equivalent to starting a fresh lossless round at that prefix.

Table 6: Draft ( _q_ ) and target ( _p_ ) distributions of the toy experiment. The first row is the root distribution; each subsequent row is conditioned on the first token.

| Prefix | A | B | C | D | E | A | B | C | D | E |
|---|---|---|---|---|---|---|---|---|---|---|
| | **q** | **q** | **q** | **q** | **q** | **p** | **p** | **p** | **p** | **p** |
| ∅ | 0.40 | 0.25 | 0.15 | 0.12 | 0.08 | 0.20 | 0.10 | 0.30 | 0.25 | 0.15 |
| _A_ | 0.42 | 0.24 | 0.16 | 0.11 | 0.07 | 0.18 | 0.12 | 0.30 | 0.25 | 0.15 |
| _B_ | 0.38 | 0.27 | 0.14 | 0.13 | 0.08 | 0.25 | 0.10 | 0.20 | 0.30 | 0.15 |
| _C_ | 0.34 | 0.29 | 0.18 | 0.11 | 0.08 | 0.12 | 0.28 | 0.18 | 0.22 | 0.20 |
| _D_ | 0.46 | 0.20 | 0.15 | 0.12 | 0.07 | 0.30 | 0.08 | 0.24 | 0.18 | 0.20 |
| _E_ | 0.36 | 0.23 | 0.19 | 0.13 | 0.09 | 0.16 | 0.20 | 0.14 | 0.28 | 0.22 |

**Procedure.** Each pool admits 4 possible tail samples, so the four pools (root and three first-layer nodes) yield $4^4 = 256$ tree realizations, each weighted by the product of its _q_ ˜ probabilities. For every realization we integrate the outcomes of Algorithm 1 analytically in exact rational arithmetic, which gives the exact induced distribution _p_ ˆ over all 25 length-two sequences; we compare it with the autoregressive target _p_ ( _a_ ) _p_ ( _b | a_ ). As a diagnostic control, we repeat the computation with the invalid identity-dependent proxy _q_ proxy = _q_ ( _Y_ ). For reference, we also run $10^5$ Monte Carlo trials of both the full RheoSampling pipeline and vanilla target sampling, with fixed seeds 20261024 (vanilla) and 20261025 (RheoSampling); these Monte Carlo rows vary at the $10^{-3}$ level across seeds. A reference implementation is provided in the supplementary material.

Table 7: Sequence-level fidelity on the enumerable toy tree ( _R_ = 6).

| Method | TV | KL($\hat{p} \parallel p$) | Max error |
|---|---|---|---|
| Exact RheoSampling | 0 | 0 | 0 |
| Monte Carlo, vanilla target sampling | $8.09 \times 10^{-3}$ | $2.08 \times 10^{-4}$ | $2.06 \times 10^{-3}$ |
| Monte Carlo, RheoSampling | $7.82 \times 10^{-3}$ | $2.05 \times 10^{-4}$ | $1.76 \times 10^{-3}$ |
| Exact, invalid proxy $q(Y)$ | $3.52 \times 10^{-2}$ | $1.41 \times 10^{-2}$ | $2.11 \times 10^{-2}$ |

**Results.** As shown in Table 7, the exact distribution produced by RheoSampling coincides with the target as rational numbers on all 25 sequences, and its Monte Carlo deviation is comparable to that of vanilla target sampling under the same budget. The same exact equality holds for every budget _R ∈{_ 1 _, . . . ,_ 12 _}_ . In contrast, the invalid proxy _q_ ( _Y_ ) incurs a clear systematic bias for every 2 _≤ R ≤_ 11; the bias vanishes only in the degenerate cases _R_ = 1 (only the top-1 node survives) and _R_ = 12 (no pruning), where survival is trivially independent of _Y_ . This confirms that the experiment is sensitive to violations of the losslessness condition, and that the identity-independent proxy of Lemma 4 is what preserves the target distribution under global pruning.

## D The Superiority of RheoVerification

### D.1 Single-layer Rheo-acceptance Rate (Proof of Theorem 3)

**Setup.** Let _x_ 1 _, x_ 2 _, . . ._ be the vocabulary sorted by draft probability _q_ in descending order. A candidate pool of size _n_ consists of:

- top- _m_ deterministic tokens _{x_ 1 _, . . . , xm}_ ;

- one sampled token _Y ∼ q_ ˜, where _q_ ˜( _v_ ) = _q_ ( _v_ ) _/z_ for _v ∈{/ x_ 1 _, . . . , xm}_ and $z = 1 - \sum_{i=1}^{m} q(x_i)$;

- _n − m −_ 1 fill tokens, i.e. the highest- _q_ tokens from _V \ {x_ 1 _, . . . , xm, Y }_ .

Throughout this section (including Appendix D.2), Pr[output = _v_ ] denotes the probability that _v_ is output as an _accepted candidate_ , excluding the final fallback sample of Algorithm 1; the acceptance rate is the sum of these probabilities over _v_ .

**Always-present tokens.** The first _n−_ 1 tokens Top _n−_ 1 = _{x_ 1 _, . . . , xn−_ 1 _}_ appear in _every_ realization of the pool:

- _x_ 1 _, . . . , xm_ are deterministic;

- each _xj_ ( _m_ + 1 _≤ j ≤ n −_ 1) is either the sampled token (if _Y_ = _xj_ ) or a fill token (if _Y̸_ = _xj_ ).

**Output probability of** _v ∈_ Top _n−_ 1 **.** For any _v ∈_ Top _n−_ 1, Algorithm 1 outputs _v_ via two paths:

$$
\begin{aligned}
\Pr[\text{output} = v] &= \tilde{q}(v)\min\left(1, \frac{p(v)}{\tilde{q}(v)}\right) + r(v)\sum_{t \neq v}\tilde{q}(t)\max\left(0, 1 - \frac{p(t)}{\tilde{q}(t)}\right) \\
&= \min\left(p(v), \tilde{q}(v)\right) + \frac{\max\left(0, p(v) - \tilde{q}(v)\right)}{Z}\cdot\left(Z - \max(0, \tilde{q}(v) - p(v))\right) \\
&= p(v),
\end{aligned}
\tag{10}
$$

where $Z = \sum_w \max(0, \tilde{q}(w) - p(w)) = \sum_w \max(0, p(w) - \tilde{q}(w))$ and $r = \mathrm{norm}(\max(0, p - \tilde{q}))$. The last equality follows from the identity $\min(a, b) + \max(0, a - b) = a$.

Summing Eq. (10) over _v ∈_ Top _n−_ 1 yields the first term of Theorem 3.

**Output probability of** _v ∈/_ Top _n−_ 1 **.** For such _v_ , two cases arise according to whether _v_ = _xn_ .

_Case 3a: v_ = _xn._ This token enters the pool as a fill token _iff Y ∈{xm_ +1 _, . . . , xn−_ 1 _}_ (as the last fill token), and as the sampled token iff _Y_ = _xn_ ; otherwise it is absent. Its output probability therefore decomposes as

$$
\begin{aligned}
\Pr[\text{output} = x_n] &= \tilde{q}(x_n)\min\left(1, \frac{p(x_n)}{\tilde{q}(x_n)}\right) + r(x_n)\sum_{j=m+1}^{n-1}\tilde{q}(x_j)\max\left(0, 1 - \frac{p(x_j)}{\tilde{q}(x_j)}\right) \\
&= \min\left(p(x_n), \tilde{q}(x_n)\right) + r(x_n)\sum_{v \in \text{Top}_{n-1}}\max\left(0, \tilde{q}(v) - p(v)\right).
\end{aligned}
\tag{11}
$$

_Case 3b: v ∈/_ Top _n._ Such a token can only appear as the sampled token _Y_ = _v_ , and it never survives into the fill set because the fill slots are exhausted by Top _n−_ 1 _∪{xn} \ {Y }_ . Hence

$$
\Pr[\text{output} = v] = \tilde{q}(v)\min\left(1, \frac{p(v)}{\tilde{q}(v)}\right) = \min\left(p(v), \tilde{q}(v)\right). \tag{12}
$$

**Summation.** Adding Eqs. (10), (11), and (12) over their respective token sets gives

$$
A^{\text{Rheo}} = \sum_{v \in \text{Top}_{n-1}} p(v) + \sum_{v \notin \text{Top}_{n-1}} \min\left(p(v), \tilde{q}(v)\right) + r(x_n)\sum_{v \in \text{Top}_{n-1}} \max\left(0, \tilde{q}(v) - p(v)\right), \tag{13}
$$

which establishes the equality of (2). The inequality of (2) is trivial since

$$
\sum_{v \in \text{Top}_{n-1}} \max\left(0, \tilde{q}(v) - p(v)\right) \le Z \quad \text{and} \quad p(x_n) = \min\left(p(x_n), \tilde{q}(x_n)\right) + r(x_n)\cdot Z. \quad \square
$$

### D.2 Single-layer RRSw-acceptance Rate

**Setup (RRSw baseline).** The candidate pool is identical to that in Theorem 3, but the verification order is changed. The sampled token _Y ∼ q_ ˜ is evaluated _after_ the deterministic top- _m_ tokens and _before_ fill tokens.

Let _p_ ˜ be the renormalized restriction of _p_ to the complement of Top _m_ = _{x_ 1 _, . . . , xm}_ . The verifier first performs sequential rejection over Top _m_ under _p_ ; if all are rejected, it tests _Y_ under _p_ ˜; if _Y_ is also rejected, the remaining fill token _xn_ is tested under _r_ RRSw = norm(max(0 _,_ ˜ _p − q_ ˜)). Trivially, sequential rejection over _{x_ 1 _, . . . , xm}_ under the original target _p_ recovers

$$
A := \sum_{i=1}^{m} p(x_i) = \sum_{v \in \text{Top}_m} p(v). \tag{14}
$$

**Always-present tail tokens.** For each _v ∈{xm_ +1 _, . . . , xn−_ 1 _}_ , two paths lead to acceptance:

$$
\begin{aligned}
\Pr[\text{output} = v] &= (1 - A)\left[\tilde{q}(v)\min\left(1, \frac{\tilde{p}(v)}{\tilde{q}(v)}\right) + r_{\text{RRSw}}(v)\sum_{t \neq v}\tilde{q}(t)\max\left(0, 1 - \frac{\tilde{p}(t)}{\tilde{q}(t)}\right)\right] \\
&= (1 - A)\left[\min\left(\tilde{p}(v), \tilde{q}(v)\right) + \frac{\max\left(0, \tilde{p}(v) - \tilde{q}(v)\right)}{\tilde{Z}}\left(\tilde{Z} - \max(0, \tilde{q}(v) - \tilde{p}(v))\right)\right] \\
&= (1 - A)\cdot \tilde{p}(v) = p(v),
\end{aligned}
\tag{15}
$$

where $\tilde{Z} = \sum_w \max(0, \tilde{q}(w) - \tilde{p}(w)) = \sum_w \max(0, \tilde{p}(w) - \tilde{q}(w))$. Together with Eq. (14), the first _n −_ 1 tokens contribute $\sum_{v \in \text{Top}_{n-1}} p(v)$.

**Output probability of** _v ∈/_ Top _n−_ 1 **.** For such _v_ , two cases arise according to whether _v_ = _xn_ .

_Case 3a: v_ = _xn._ This token enters the pool as a fill token iff _Y ∈{xm_ +1 _, . . . , xn−_ 1 _}_ (as the last fill token), and as the sampled token iff _Y_ = _xn_ . Conditioned on the prefix Top _m_ being rejected (probability 1 _− A_ ), its output probability therefore decomposes as

$$
\begin{aligned}
\Pr[\text{output} = x_n] &= (1 - A)\left[\min\left(\tilde{q}(x_n), \tilde{p}(x_n)\right) + r_{\text{RRSw}}(x_n)\sum_{j=m+1}^{n-1}\tilde{q}(x_j)\max\left(0, 1 - \frac{\tilde{p}(x_j)}{\tilde{q}(x_j)}\right)\right] \\
&= (1 - A)\left[\min\left(\tilde{p}(x_n), \tilde{q}(x_n)\right) + r_{\text{RRSw}}(x_n)\sum_{v \in \text{Top}_{n-1}}\max\left(0, \tilde{q}(v) - \tilde{p}(v)\right)\right].
\end{aligned}
\tag{16}
$$

_Case 3b: v ∈/_ Top _n._ Such a token can only appear as the sampled token _Y_ = _v_ . Therefore

$$
\Pr[\text{output} = v] = (1 - A)\tilde{q}(v)\min\left(1, \frac{\tilde{p}(v)}{\tilde{q}(v)}\right) = (1 - A)\min\left(\tilde{p}(v), \tilde{q}(v)\right). \tag{17}
$$

**Summation.** Adding the contributions from Eqs. (14), (15), (16) and (17) yields

$$
A^{\text{RRSw}} = \sum_{v \in \text{Top}_{n-1}} p(v) + \sum_{v \notin \text{Top}_{n-1}} \min\left(p(v), (1 - A)\tilde{q}(v)\right) + (1 - A)\cdot r_{\text{RRSw}}(x_n)\sum_{v \in \text{Top}_{n-1}} \max\left(0, \tilde{q}(v) - \tilde{p}(v)\right), \tag{18}
$$

where _r_ RRSw = norm(max(0 _,_ ˜ _p − q_ ˜)) and _A_ = $\sum_{v \in \text{Top}_m} p(v)$.

### D.3 Approximate Comparison: Rheo vs. RRSw

**Approximation assumption.** In both acceptance-rate formulas, the margin-token terms involve a finite sum over Top _n−_ 1:

$$
S^{\text{Rheo}} = \sum_{v \in \text{Top}_{n-1}} \max\left(0, \tilde{q}(v) - p(v)\right), \qquad S^{\text{RRSw}} = \sum_{v \in \text{Top}_{n-1}} \max\left(0, \tilde{q}(v) - \tilde{p}(v)\right).
$$

Because _q_ ˜ is dominated by its top-ranked entries (it is a renormalized tail of the draft distribution), the omitted tail contribution is negligible. We therefore approximate

$$
S^{\text{Rheo}} \approx Z := \sum_v \max\left(0, \tilde{q}(v) - p(v)\right), \qquad S^{\text{RRSw}} \approx \tilde{Z} := \sum_v \max\left(0, \tilde{q}(v) - \tilde{p}(v)\right). \tag{19}
$$

**Case 3a under approximation.** Plugging Eq. (19) into the margin-token terms:

$$
\begin{aligned}
\text{Rheo: } & \min\left(p(x_n), \tilde{q}(x_n)\right) + r(x_n)S^{\text{Rheo}} \approx \min\left(p(x_n), \tilde{q}(x_n)\right) + \max\left(0, p(x_n) - \tilde{q}(x_n)\right) = p(x_n), \\
\text{RRSw: } & (1 - A)\left[\min\left(\tilde{p}(x_n), \tilde{q}(x_n)\right) + r_{\text{RRSw}}(x_n)S^{\text{RRSw}}\right] \approx (1 - A)\left[\min\left(\tilde{p}(x_n), \tilde{q}(x_n)\right) + \max\left(0, \tilde{p}(x_n) - \tilde{q}(x_n)\right)\right] = p(x_n).
\end{aligned}
$$

Thus, under the approximation, the margin-token contributions are equal.

**Case 3b (strict inequality).** For every _v ∈/_ Top _n_ , the tail-overlap terms satisfy

$$
\min\left(p(v), \tilde{q}(v)\right) \ge \min\left(p(v), (1 - A)\tilde{q}(v)\right),
$$

with strict inequality whenever $(1 - A)\tilde{q}(v) < p(v) < \tilde{q}(v)$.

**Net difference.** Collecting the two cases, the approximate acceptance rates become

$$
\begin{aligned}
A^{\text{Rheo}} &\approx \sum_{v \in \text{Top}_{n-1}} p(v) + p(x_n) + \sum_{v \notin \text{Top}_n} \min\left(p(v), \tilde{q}(v)\right), \\
A^{\text{RRSw}} &\approx \sum_{v \in \text{Top}_{n-1}} p(v) + p(x_n) + \sum_{v \notin \text{Top}_n} \min\left(p(v), (1 - A)\tilde{q}(v)\right).
\end{aligned}
$$

Hence

$$
A^{\text{Rheo}} - A^{\text{RRSw}} \approx \sum_{v \notin \text{Top}_n} \left[\min\left(p(v), \tilde{q}(v)\right) - \min\left(p(v), (1 - A)\tilde{q}(v)\right)\right] \ge 0.
$$

The gap is strictly positive as soon as there exists any tail token _v_ with $(1 - A)\tilde{q}(v) < p(v) < \tilde{q}(v)$. In other words, **under this approximation, stochastic-first improves acceptance by preserving the full tail-draft overlap** , whereas sequential RRSw compresses the overlap by the prefix mass _A_ . When the approximation is loose (i.e., _q_ ˜ places substantial mass outside Top _n−_ 1), the margin-token terms no longer cancel, and the dominance is not guaranteed.

## E Example of Dynamic Tree Construction

We illustrate the EAGLE-style expand-then-rerank procedure of Section 2.1 with expansion width _K_ = 10, depth _D_ = 8, and global budget _N_ = 60 (the default setting in Section 5). The root first produces 10 candidate tokens at the first layer. Each of these nodes is expanded into 10 children, yielding 100 candidates at the second layer, among which the 10 with the highest path scores are selected for further expansion; here the path score of a node is the product of draft probabilities along its root-to-node path. This process repeats until the eighth layer, producing 10 + 7 _×_ 100 = 710 candidate nodes in total. Finally, global reranking retains the 60 highest-scoring nodes (including the root) across all layers; by Lemma 5, the retained set is ancestor-closed and hence forms a valid tree.

Selection for expansion is distinct from final retention: a node that is not expanded may still survive global reranking, and an expanded node may still have all its children discarded. Thus, the candidates generated during local expansion do not yet constitute the final verification tree. In RheoSampling, each local candidate pool consists of the lead, sampled, and fill tokens. The fill tokens are deterministic candidates rather than additional samples from the tail distribution _q_ ˜, and the sampled token enters the path scores through its proxy probability _q_ proxy rather than its draft probability.

## F Limitations

While RheoSampling successfully injects stochasticity into dynamic-tree speculative decoding and provides rigorous lossless guarantees, several limitations merit discussion.

**Engineering overhead at low temperatures.** When the sampling temperature _T_ approaches zero, the target distribution becomes increasingly sharp, and the practical benefit of stochastic exploration diminishes. Even with _m_ = 0, RheoSampling still pays the overhead of sampling, proxy assignment, and OT-based verification that pure deterministic top- _K_ expansion avoids. In greedy or low-temperature decoding, where the acceptance-length advantage becomes negligible, this extra cost is wasted. For such settings, standard top- _K_ dynamic trees remain the more efficient choice, and RheoSampling is not a universal replacement.

**Sensitivity to the rheostat parameter** _m_ **.** The hyperparameter _m_ controls the number of deterministic lead tokens and critically determines whether the stochastically sampled token survives global pruning. While _m_ = 0 and _m_ = 1 were empirically identified as two attractive operating points, the optimal choice depends on the draft-target alignment and the temperature, and a universally optimal setting does not exist. This means _m_ may require light tuning when deploying RheoSampling on a new model or task, which limits plug-and-play generality. An adaptive strategy for selecting _m_ would help address this in future work.

**Analytical gap in dominance over RRSw.** In Appendix D.3, we provide an approximate comparison showing that RheoVerification dominates the recursive rejection sampling without replacement (RRSw) baseline. This derivation relies on the approximation that the finite sum over the top( _n −_ 1) tokens captures nearly all the residual mass, and the dominance is not guaranteed when this approximation is loose. Although the empirical evidence (Table 4 and the end-to-end results) consistently favors RheoVerification in realistic settings, a precise characterization of the conditions under which RheoVerification dominates RRSw remains an open question.
