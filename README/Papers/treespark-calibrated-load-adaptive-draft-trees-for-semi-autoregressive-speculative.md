# TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Huapeng Zhou, Huayu Wang, Xinyu Wang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-08-12
> - **Identifier:** arXiv:2609.22098v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.22098v1)
> - **Ingest source:** `README/Papers/pdfs/treespark-calibrated-load-adaptive-draft-trees-for-semi-autoregressive-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2609.22098))
> - **Source SHA-256:** `9fe2f80d21478c74b2e14a054be15dc83b4c31875faa1afd635ed7d87f2f0b93`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [PASTree: Pairwise-Scored Tree-Based Speculative Decoding for Block-Parallel Drafters](./pastree-pairwise-scored-tree-based-speculative-decoding-for-block-parallel-drafters.md) — Charge each extra branch to a fixed proposal and verification budget.
- [Cost-Aware Diffusion Draft Trees for Speculative Decoding](./cost-aware-diffusion-draft-trees-for-speculative-decoding.md) — Charge each extra branch to a fixed proposal and verification budget.
- **Papers:** [Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding](./pando-noise-coupled-parallel-draft-trees-for-efficient-edge-speculative-decoding.md) — cites this paper (arXiv:2609.22098)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (DOI 10.1145/3620666.3651335)

---

# TREESPARK: CALIBRATED, LOAD-ADAPTIVE DRAFT TREES FOR SEMI-AUTOREGRESSIVE SPECULATIVE DECODING

Huapeng Zhou<sup>1</sup> Huayu Wang<sup>2</sup> Xinyu Wang<sup>1,3</sup>

<sup>1</sup>Boson AI <sup>2</sup>University of Washington <sup>3</sup>McGill University. Correspondence to: Huapeng Zhou <zhouhp.me@gmail.com>.

*Preprint.*

## ABSTRACT

Speculative decoding accelerates language-model inference by letting a cheap drafter propose tokens that the target model verifies in parallel. Recent block drafters make drafting nearly free: a single backbone pass emits an entire block of draft tokens. Draft trees promise a further gain — several alternative continuations verified in one target forward — but existing constructions rank candidates by per-position marginals that ignore which parent a candidate extends, so on semi-autoregressive drafters wider trees mostly add mis-ranked nodes; and a tree of fixed size ignores how much speculation each decoding round, and each serving load, can support. We introduce TreeSpark, which reads a parent-conditioned distribution from the drafter’s existing Markov head at negligible cost, calibrates it into an edge-acceptance estimate, and lets path survival govern everything else: best-first expansion, per-round stopping, and a load-adaptive serving policy. Sampling siblings without replacement, with matching residuals in recursive rejection, keeps decoding lossless at any temperature. Adaptive trees improve on matched fixed budgets at every temperature; against a tuned chain on the same drafter, TreeSpark accepts 15–25% more draft tokens per round and decodes 8–14% faster in single-request wall-clock, and under rising load it gracefully shrinks the tree back to the chain. Code and artifacts: https://github.com/PopSoda2002/TreeSpark. 

## 1 INTRODUCTION

Speculative decoding reduces the number of target-model forward passes by drafting several tokens and verifying them together (Leviathan et al., 2023; Chen et al., 2023). Its performance depends on both the number of tokens committed in each round and the cost of drafting and verifying them. These quantities need not move together: acceptance varies across token positions, requests, and datasets, while target verification often dominates runtime (Liu et al., 2026). Verifying more candidates may therefore increase accepted length yet reduce end-to-end throughput. 

A conventional draft is a chain: each token depends on its predecessor, but one rejection invalidates the remaining suffix. A draft tree instead covers multiple continuations around uncertain prefixes and verifies them in a single target forward pass using a tree attention mask (Miao et al., 2024; Cai et al., 2024). That broader coverage requires more verified tokens, and its benefit diminishes as batching makes verification compute-bound (Liu et al., 2026). The right tree size consequently depends on both the current decoding round and the current system load. 

Parallel block drafters introduce a second challenge. Their backbone emits one marginal distribution per depth, independent of the token selected at the preceding depth. Building a tree directly from these marginals assigns the same child distribution to different parents, so additional nodes need not represent plausible continuations of the branches on which they appear. An effective one-pass tree therefore needs both parent-specific conditional distributions and a rule for deciding how many candidates to verify. 

TreeSpark, illustrated in Figure 1, obtains the parent-specific distributions from the semi-autoregressive factorization of DSpark (Cheng et al., 2026) and builds its per-round budget rule from calibrated acceptance estimates. One backbone pass produces base logits _Ud_ for every draft position. For a candidate at depth _d_ with parent token _xp_ , DSpark’s existing Markov head adds a low-rank transition bias,

$$q_{0,d}(\cdot \mid x_p) = \mathrm{softmax}(U_d + B(x_p, \cdot)). \tag{1}$$

Evaluating another parent requires only an embedding lookup and a rank- _r_ matrix–vector product, rather than another backbone pass. The shared base logits can thus support a tree while retaining the predecessor conditioning used by the original chain. Without this correction, a marginal tree built on the co-trained DSpark backbone underperforms the chain even with 8 _×_ its verification budget (§5.2). 

Conditional probability alone is not a calibrated node value. Although raw _q_ 0 ranks edges well, it overestimates how often they match the target. DSpark’s confidence head does not resolve this problem because it never observes the candidate token. A target verification pass, however, labels every materialized edge. We use these labels to fit $\hat{p} = \sigma(a\,\mathrm{logit}(q_0) + b)$ on edges whose ancestors were accepted—the population relevant to path survival. The Qwen3-4B fit attains held-out ECE 0.0105. Each drafter–target pair requires only two fitted parameters, which are then reused across domains and sampling temperatures. TreeSpark prioritizes candidates by the product of $\hat{p}$ along each path and stops when the best remaining product falls below $\theta$. The verification budget is therefore chosen for each round, while the serving runtime selects $\theta$ from a measured, load-dependent ladder (§3.4–§4).

_Figure 1._ One round of TreeSpark. **(1)** A shared drafter backbone produces block logits, while the rank-_r_ Markov head supplies a parent-specific conditional distribution. **(2)** Products of calibrated edge-acceptance probabilities estimate path survival, and best-first expansion stops when the best remaining candidate falls below $\theta$. **(3)** A single target forward verifies the resulting tree by exact matching at $T=0$ or recursive rejection sampling at $T>0$. The runtime adjusts $\theta$ as load changes, shrinking the tree toward the chain when verification becomes more expensive.

Nonzero-temperature decoding also requires a correct sampling procedure. Deterministic top- _k_ children are not proposal samples and therefore bias a recursive rejection walk. TreeSpark instead draws siblings without replacement from the residual _qT_ . During verification, it reconstructs each proposal from the shared logits and sibling draw order before applying recursive rejection sampling. This procedure preserves the target distribution for any tree produced by the stopping rule. In a high-entropy test, deterministic top- _k_ verification has total variation 0.46, whereas TreeSpark has empirical deviation comparable to the finite-sample reference from direct target sampling (§3.3). 

Experiments on Qwen3-4B/8B/14B and six benchmarks show that parent conditioning yields 9–16% more accepted tokens per target forward than DDTree at the same budget. At _T ∈{_ 0 _,_ 0.5 _,_ 1 _}_ , adaptive stopping lies above the matched fixed-budget acceptance–verification-cost frontier. On Qwen3-4B, the final implementation improves accepted length by 15–25% and runs 8–14% faster than the DSpark chain in single-request wall-clock measurements. Serving measurements further show why budget must remain a runtime decision: a large fixed tree that performs well at batch size one becomes net-negative under load, whereas the controller reduces tree size and eventually selects the chain. 

### Contributions.

- We construct a one-pass conditional tree by evaluating DSpark’s Markov head for each concrete parent, without retraining or additional backbone passes (§3). 

- We calibrate edge-acceptance probabilities and use path survival to set the verification budget per round, exposing _θ_ as a load-dependent runtime control (§3.4, §4). 

- We combine without-replacement expansion with recursive rejection sampling to preserve the target distribution exactly at nonzero temperature (§3.3). 

- We evaluate three target-model scales on six to nine tasks under greedy and sampled decoding, with single-request and batched execution and ablations of conditioning, calibration, and fixed budgets (§5). 

## 2 BACKGROUND AND RELATED WORK

**Chain speculation and tree verification.** Classical speculative decoding drafts one continuation and accepts a prefix with a rejection sampler that preserves the target distribution (Leviathan et al., 2023; Chen et al., 2023). SpecInfer represents several continuations as a prefix-sharing token tree and verifies them in one target forward pass (Miao et al., 2024), while Medusa predicts multiple children with parallel heads (Cai et al., 2024). Subsequent work improves tree shape: EAGLE-2 grows dynamic trees from draft confidence (Li et al., 2024), and OPT-Tree and Sequoia optimize topology under acceptance and hardware models (Wang et al., 2025; Chen et al., 2024). In a serving system, however, the additional verification work must also be accounted for. A production-scale study finds that target verification dominates runtime and that the small-batch advantage of wide trees can disappear as batch size increases (Liu et al., 2026). TreeSpark therefore treats tree size as a runtime decision rather than fixing one topology for all rounds and loads. 

**One-pass and semi-autoregressive drafters.** A drafter must balance proposal quality against its own latency. PRISM refactors parameter use in autoregressive draft models to improve this trade-off (Wang et al., 2026a). SpecDiff2 uses discrete diffusion for parallel drafting and trains the drafter to agree more closely with the verifier (Sandler et al., 2026). DFlash produces a block in one lightweight diffusion pass, with a marginal distribution at each position (Chen et al., 2026). Domino restores causal dependence with a GRU correction (Huang et al., 2026), whereas DSpark uses a low-rank Markov correction based on the immediately preceding token (Cheng et al., 2026). TreeSpark reuses DSpark’s released factorization: it shares the parallel backbone logits across the tree and evaluates the Markov correction for each parent. It neither retrains nor realigns the drafter; calibration only estimates whether the target will accept a particular edge proposed by the fixed drafter. 

**Trees from parallel drafts.** DDTree grows a best-first, fixed-budget tree directly from DFlash’s per-position marginals (Ringel & Romano, 2026). TAPS adds target-aware path selection (Wang et al., 2026b); CaDDTree introduces a cost-aware stopping rule under a verification-latency model (Zhang et al., 2026); and TreeFlash learns an auxiliary approximation to autoregressive conditioning (Rheinboldt et al., 2026). SpecBlock adds iterative block drafting (Shi et al., 2026), while Spec-AUF changes masked-drafter training to match accept-until-fail inference (Yang & Li, 2026). These methods modify candidate selection, stopping, drafting, or training for a parallel drafter, but a marginal backbone still assigns the same distribution to distinct parents at a given depth. In our ablation, applying such a marginal construction to DSpark underperforms its original chain. Evaluating the available Markov correction separately for each parent eliminates this failure mode. 

**Concurrent parent-conditioned parallel trees.** PCTree is architecturally closest to our conditional expansion: it also reuses DSpark’s Markov head to score concrete parents and batches frontier expansions. It operates under a fixed node budget and reports greedy verification (Li et al., 2026). DominoTree makes the analogous change to Domino by using the GRU-corrected conditional, rather than a marginal score, in its heap (Lin & Jang, 2026). Its sampled decoder uses deterministic drafts with exact-match acceptance, and its adaptive experiment uses uncalibrated path probabilities. JetSpec instead trains a causal parallel head for conditioned tree drafting (Hu et al., 2026). Together, these concurrent works show that one-pass trees benefit from parent-conditioned scores. TreeSpark focuses on the complementary questions of budget control and sampling correctness: it calibrates acceptance on the survival-conditioned population, stops using the resulting absolute path value, and applies recursive rejection sampling to genuine proposals at nonzero temperature. 

**Speculation under serving load.** Speculation can lose goodput when concurrency makes verification compute-bound (Liu et al., 2025; 2026). TurboSpec and AdaSpec adapt chain length to load or latency targets (Liu et al., 2025; Huang et al., 2025); DSpark likewise schedules chain length from confidence and engine cost. SparseSpec co-designs self-speculation with batching, delayed verification, and KV management (Zhao et al., 2026), while CaDDTree chooses the size of a marginal tree from a latency model. TreeSpark estimates the marginal value of each additional conditional-tree node and exposes the stopping threshold to the runtime. Our measured engine uses a threshold ladder indexed by (batch size _, T_ ) and falls back to the chain when no branching configuration improves wall-clock performance (§4). 

## 3 TREESPARK: MARKOV-CONDITIONED DRAFT TREES

### 3.1 Preliminaries: the semi-autoregressive drafter

A DSpark drafter attached to a target LLM has three components: (i) a small bidirectional backbone over a block of $b$ positions, conditioned on features from $t$ target layers; (ii) a rank-$r$ Markov head $B(x, v) = \langle W_1[x], W_2[v]\rangle$, where $r \ll |V|$; and (iii) a confidence head $c(h, x) = \sigma(w^\top [h; W_1[x]])$. A single backbone pass over $[x_{\text{anchor}}, [\mathrm{M}], \ldots, [\mathrm{M}]]$ produces hidden states $h_1, \ldots, h_b$ and base logits $U_1, \ldots, U_b$.

**Block semantics.** We use one-based indices in the paper to match Figure 1; the implementation tensors are zero-based. In a checkpoint tensor, row _m−_ 1 predicts the draft token at offset _m_ after the anchor, so each block produces _b_ drafts. This LM-shifted alignment must be made explicit because an in-place interpretation can appear to work on DSpark: the Markov head alone acts as a bigram model and can conceal the offset error in end-to-end tests. Appendix A reports an alignment probe that distinguishes the two interpretations. 

The chain decoder samples token $k$ from $\mathrm{softmax}(U_k + B(x_{k-1}))$. The backbone provides parallel context features, and the Markov head contributes first-order sequential dependence.

### 3.2 Path-conditioned best-first expansion

Each node in a draft tree has a depth $d \in \{1, \ldots, b\}$ relative to the anchor and a parent token $x_p$. From a single backbone pass, TreeSpark constructs this tree in best-first order, subject to a node cap $N$:

1. **Child distributions.** A candidate token at depth $d$, whose parent token is $x_p$, is drawn from $q_{0,d}(\cdot \mid x_p) = \mathrm{softmax}(U_d + B(x_p, \cdot))$. Evaluating $B(x_p, \cdot)$ requires one row lookup from $W_1$ and one $|V| \times r$ matrix–vector product, but no additional drafter pass. Candidates on distinct branches at the same depth therefore receive distinct, parent-conditioned distributions.

2. **Priorities.** A max-heap holds candidate children keyed by _calibrated path survival_ , the product of $\hat{p}(\text{edge})$ (Eq. 3, §3.4) along the path from the root. This product estimates the probability that the entire path will be accepted and hence the node’s marginal contribution to expected accepted length. The heap selects the globally best candidate. At _T_ =0, the candidate is the highest-probability unused token under its parent’s conditional; at _T>_ 0, it is drawn without replacement (§3.3). Materializing a node creates one slot for its first child and, up to a cap of _K_ siblings, one slot for its parent’s next child. Expansion continues until the stopping rule in §3.5 fires; a fixed budget _N_ is the special case _θ_ =0. Raw path log-probability $\sum \log q$ and the trained confidence head are evaluated only as ablations (§5.2, §3.4). 

3. **Verification.** The flattened tree is verified in one target forward pass using a standard tree attention mask and per-depth position ids. The decoder commits the longest surviving root path—using exact target-token matching for greedy decoding or the procedure in §3.3 for sampling—followed by one correction or bonus token from the target posterior. As in chain DSpark, the hidden states on the accepted path become the target features for the next round. 

Algorithm 1 summarizes the procedure. Greedy and sampled decoding differ only in how a child token is selected (line 10 versus line 12). At $T>0$, the heap uses the admissible pre-draw bound $S(v)\,\hat{p}(\text{max } q_0 \text{ unused})$, and queued parents are processed in one batched GPU operation. Because a sampled value is never used to decide whether its own slot is admitted, batching does not affect the losslessness argument in §3.3. 

Our primary ablation is a _marginal_ tree that scores children using $\mathrm{softmax}(U_d)$ alone, transplanting DDTree’s construction onto the DSpark drafter. Because the backbone was co-trained with the Markov head, these uncorrected marginals misrank branches and spend verification budget on unlikely paths (§5.2).

**Algorithm 1** TreeSpark tree expansion (one round)

- **Require:** anchor $x_0$, target features $F$, block length $b_{\mathrm{blk}}$, price $\theta$, temperature $T$, caps $(N, K)$; Markov head $B(\cdot, \cdot)$, calibration $(a, b)$
- 1: $U_{1:b_{\mathrm{blk}}} \leftarrow \mathrm{Backbone}(F, [x_0, [\mathrm{M}], \ldots, [\mathrm{M}]])$ $\triangleright$ one drafter forward
- 2: set the root depth to $d=0$; for any parent $v$ at depth $d$, define $q_{0,d+1}(\cdot \mid v) \leftarrow \mathrm{softmax}(U_{d+1} + B(x_v, \cdot))$; if $T>0$, define $q_{T,d+1}$ likewise from logits $/T$; $\hat{p}(\cdot \mid v) \leftarrow \sigma(a\,\mathrm{logit}\,q_{0,d+1} + b)$ $\triangleright$ score with $q_0$, draw with $q_T$
- 3: $S(\mathrm{root}) \leftarrow 1$; $H \leftarrow \{\mathrm{slot}(\mathrm{root})\}$; $T \leftarrow \emptyset$
- 4: **while** $|T| < N$ **and** $H \neq \emptyset$ **do**
- 5: pop from $H$ the slot of parent $v$ maximizing the candidate survival $S(v) \cdot \hat{p}(\text{best unused token} \mid v)$
- 6: **if** that survival $< \theta$ **then**
- 7: **break** $\triangleright$ marginal node below its verification price
- 8: **end if**
- 9: **if** $T = 0$ **then**
- 10: $x_c \leftarrow$ best unused token of $q_{0,d+1}(\cdot \mid v)$
- 11: **else**
- 12: $x_c \sim q_{T,d+1}(\cdot \mid v)$ restricted to unused tokens $\triangleright$ without replacement
- 13: **end if**
- 14: $S(c) \leftarrow S(v) \cdot \hat{p}(x_c \mid v)$; add $c = (x_c, d+1)$ to $T$ with parent $v$
- 15: push $\mathrm{slot}(c)$ if $d+1 < b_{\mathrm{blk}}$; re-push $\mathrm{slot}(v)$ if $v$ has $< K$ children
- 16: **end while**
- 17: **return** $T$ as (tokens, parents, depths); verification recomputes each visited parent’s conditionals from $(U, \text{draw order})$, using exact matching at $T=0$ and recursive rejection sampling at $T>0$

### 3.3 Lossless sampled trees

Greedy tree verification reproduces greedy target decoding by construction. Sampling requires more care because an incorrect proposal procedure can silently change the output distribution. 

**The failure mode.** A tempting approach is to expand the tree deterministically with the top- _k_ children and then apply the standard recursive rejection walk: accept each child _x_ with probability min(1 _, p_ ( _x_ ) _/q_ ( _x_ )) and subtract _q_ from the target residual after a rejection (Miao et al., 2024). This procedure is biased because recursive rejection requires candidates sampled from the proposal, not deterministically selected modes. Table 9 shows that the bias can be large. When _q ≈ p_ , the first top- _k_ candidate is almost always accepted, concentrating the output near the argmax. 

**Without-replacement sampled expansion.** For children at depth $d$, TreeSpark draws the $j$th sibling from the _residual proposal_

$$q_{T,d}^{(j)} = \mathrm{norm}\left(q_{T,d} \cdot \mathbb{1}\left[\cdot \notin \{x^{(1)}, \ldots, x^{(j-1)}\}\right]\right). \tag{2}$$

Here, previously drawn siblings are removed from the node’s conditional $q_{T,d}$, and the remaining mass is renormalized. Verification reconstructs the same $q_{T,d}^{(j)}$ bit-for-bit from the backbone output and draw order rather than storing it (§5.5). It visits siblings in draw order, accepts $x^{(j)}$ with probability $\min(1, p_j(x^{(j)}) / q_{T,d}^{(j)}(x^{(j)}))$, and after rejection updates the target residual to $p_{j+1} = \mathrm{norm}(\max(p_j - q_{T,d}^{(j)}, 0))$.

**Proposition 1.** _For any node, any number of siblings, and any adaptive policy whose choice of the next node to expand depends only on already-materialized values, the tree walk above emits tokens drawn exactly from the target distribution p, provided that each new slot is admitted before its token value is observed and that draws are neither discarded nor reordered according to their values._ 

_Proof sketch._ At stage $j$, conditioned on all preceding siblings being rejected, the residual target $p_j$ is fixed and $x^{(j)} \sim q_{T,d}^{(j)}$. This is an ordinary one-step speculative sampling operation and therefore preserves $p_j$ by the standard argument (Leviathan et al., 2023). Composing stages over siblings and recursing over depth preserves $p$. The tree shape may depend on values already drawn, because this only chooses which valid proposal sequence to extend. In contrast, discarding or reordering a draw according to its value would violate the requirement that the stage-$j$ candidate follow $q_{T,d}^{(j)}$. □ 

Without-replacement draws also improve efficiency: siblings cannot duplicate one another, which redistributes the depth–sibling budget as candidates are removed. In our initial implementation, i.i.d. draws with replacement caused sampled trees to underperform the chain ( _τ_ 2.10 versus 4.94 at equal budget in an isolated H200 rerun over 150 prompts and three repetitions). Without-replacement expansion removes this collapse (§5.4). 

### 3.4 What predicts edge acceptance

Expansion order, branching, and total tree size should all reflect the probability that the target will accept an edge. Tree verification supplies the required labels without an extra target pass. Under a tree attention mask, the row for node _i_ attends only to its root path, so the verifier reveals whether every materialized node—accepted or not—matches the target model’s greedy prediction at its parent. We instrument greedy Markov-tree decoding with $N=28$ and $K=8$ on 8 prompts from each of six benchmarks, yielding 34,216 labeled edges for Qwen3-4B. We use global even-indexed prompts for fitting and odd-indexed prompts for held-out evaluation. After selecting the fitting population with this split, we refit the deployed two-scalar map on all 12,561 ancestors-accepted edges. Its coefficients are 0.67 _/−_ 0.46; the split-only refit gives similar values, 0.69 _/−_ 0.44. Table 6 states explicitly which rows are pooled descriptions and which use the held-out split. 

The drafter provides two possible edge-acceptance predictors: its trained confidence head _c_ and the Markov probability _q_ ( _x | xp_ ) assigned to the candidate token. Table 6 clearly favors the latter. The confidence head ranks edges poorly (AUC 0.699); adding it to a logistic model on top of logit( _q_ ) changes AUC by only 0.0004, with a fitted weight of 0.01. This result follows from the architecture: the confidence head receives ( _hd, W_ 1[ _xp_ ]) but not the candidate token, so it assigns the same score to all siblings. As a path prior in the earlier fixed-budget sweeps, it adds only +0.031–0.064 accepted tokens per target forward ( _τ_ ) under greedy decoding in the isolated stored-proposal H200 rerun and reduces the end-to-end acceleration ratio (AR; matched target-only latency divided by speculative latency) for _N ∈{_ 14 _,_ 28 _,_ 56 _}_ (2.871 _× →_ 2.573 _×_ at _N_ =56). At _T_ =1 and _N_ =56, both metrics decline: _τ_ 5.393 _→_ 5.292 and AR speedup 1.918 _× →_ 1.453 _×_ (225 prompts, three H200 repetitions). The AR comparisons in this paragraph are internal to that stored-proposal harness and archived with the artifacts. 

The Markov probability ranks edges well (pooled AUC 0.883) but overestimates acceptance: its mean prediction is 0.622, compared with a realized rate of 0.498. A two-parameter Platt map corrects the scale, but the fitting population matters. Path-survival products condition an edge on all of its ancestors being accepted. Fitting on every materialized edge also includes counterfactual contexts whose ancestors were rejected, which biases the estimates for high-confidence edges downward. On held-out ancestors-accepted edges, this all-edges fit has ECE 0.059. Fitting only on ancestors-accepted training edges reduces held-out ECE to 0.0105. We then refit that selected model on the pooled ancestors-accepted set for deployment, obtaining

$$\hat{p}(\text{edge}) = \sigma\left(a \cdot \mathrm{logit}\, q_0 + b\right), \quad a = 0.67, \; b = -0.46. \tag{3}$$

The held-out split gives ECE 0.0105 and AUC 0.948. Adding sibling rank provides no further improvement. The resulting value function consists of two scalars fitted once from labels already produced during decoding.

**Generality of the two scalars.** A single fit transfers across content domains. ECE ranges from 0.019 to 0.035 on the six evaluation suites; per-domain refits improve it by at most 0.01, and leave-one-domain-out fits keep held-out ECE at or below 0.040 with nearly unchanged coefficients ( _a ∈_ [0.66 _,_ 0.71]). The model pair has a larger effect: scale-specific refits yield _a_ = 0.69 _/_ 0.72 _/_ 0.79 for Qwen3-4B/8B/14B, with test ECE 0.008–0.015. Calibration is therefore specific to a drafter–target pair rather than a domain. No temperature-specific refit is needed. Sampled expansion draws from the temperature-scaled conditional _qT_ , which must be reconstructed for lossless verification (§3.3), while the calibrator receives the corresponding unscaled _q_ 0, the input on which it was fitted. Both are recovered analytically from the same logits. Feeding _qT_ to the calibrator instead creates an input mismatch and removes the observed robustness across temperatures (§5.5). 

### 3.5 Calibrated adaptive budgets

For a calibrated $\hat{p}$, a candidate node’s expected contribution to accepted length is its _path survival_, $\prod_{e \in \mathrm{path}} \hat{p}(e)$. This quantity provides both a priority for best-first expansion and a stopping signal that a fixed node budget cannot express. In the adaptive variant of TreeSpark, cumulative $\log \hat{p}$ determines heap order, and expansion stops when the best remaining path survival falls below $\theta$, subject to a node cap of 64. The threshold has a direct interpretation as the minimum expected accepted tokens per additional verified token. A serving scheduler can therefore set this marginal price from the current load (§4). Because $\hat{p}$ and $\theta$ affect only tree shape, they do not change the losslessness result in Proposition 1. Easy rounds receive larger trees, while difficult rounds approach a short chain; the budget is determined per round rather than by a fixed offline choice. 

## 4 LOAD-AWARE TREE SHAPING FOR SERVING

Better offline acceptance does not necessarily translate into higher serving goodput. At batch size 1, verifying 56 tokens costs only slightly more than verifying 7. At higher concurrency, however, verification FLOPs compete across requests, and oversized trees can reduce aggregate goodput (Liu et al., 2025). The tree budget needed to outperform the chain also increases with temperature (§5.4). Because all tree shapes share one drafter-backbone pass, TreeSpark can vary the shape from a 56-node tree to a 7-node chain, or disable speculation, without changing the drafter. We extend DSpark’s load-aware control of draft length to load-aware control of tree shape. 

The controller has three components: 

1. **Cost model.** We express measured step latency as _L_ (bs _, N_ ), where _N_ is the number of verified tree nodes and _T_ remains reserved for sampling temperature. 

2. **Per-request budget allocation.** In each round, the scheduler chooses $\{N_i\}$ to maximize expected accepted tokens per unit step time. Calibrated path survival (Eq. 3) gives the expected contribution of each candidate. Greedy water-filling suffices for the concave per-request gain curves; under a uniform marginal price, this allocation reduces exactly to the $\theta$ stopping rule. Thus, the scheduler controls tree size by setting $\theta$ from the current load.

**Algorithm 2** Price-ladder construction (offline, once per deployment)

- **Require:** engine, measured step-latency model $L(\mathrm{bs}, N)$, operating grid $B \times T$, chain baseline
- 1: **for** $(\mathrm{bs}, T) \in B \times T$ **do**
- 2: $\Theta \leftarrow$ neighborhood of the cost-model optimum $\arg\max_\theta \mathrm{bs}\cdot\tau(\theta, T)/L(\mathrm{bs}, \bar{N}(\theta, T))$ $\triangleright$ cost model proposes candidate prices
- 3: **for** $\theta \in \Theta$ **do**
- 4: $\mathrm{margin}(\theta) \leftarrow$ same-GPU interleaved A/B vs. the chain: engines prebuilt, arms alternating rep by rep, warm-up rep discarded, paired diffs $\triangleright$ measurement selects the deployed price
- 5: **end for**
- 6: **if** $\max_\theta \mathrm{margin}(\theta) > 0$ with sign-consistent wins **then**
- 7: $\theta^*(\mathrm{bs}, T) \leftarrow \arg\max_\theta \mathrm{margin}(\theta)$
- 8: **else**
- 9: $\theta^*(\mathrm{bs}, T) \leftarrow \bot$ chain $\triangleright$ sentinel selecting $K=1$, $N=b$
- 10: **end if**
- 11: **end for**
- 12: **return** the policy ladder; at serving time $\theta$ (or the chain sentinel) is a lookup per round, re-derived only when hardware, drafter, or temperature regime changes

3. **Graceful degradation.** As load increases, the optimizer contracts trees toward chains and then toward no speculation, recovering DSpark’s trimmed-chain scheduler as a one-dimensional special case. Proposition 1 applies to every such shaping policy. In the measured engine at bs=16, the best branching trees trail the chain by 2.4% at _T_ =1 and 1.5% at _T_ =0.5. The policy therefore selects the code-identical chain member, giving parity in those cells. Algorithm 2 specifies the construction, Table 1 reports the measured ladder, and Figure 2 shows how the selected price and per-request tree sizes change with the active batch. 

An independent final-recompute H200 reproduction of the Table 4 protocol, archived with the artifacts, supports both the result and the need for deployment-specific calibration. The adaptive tree retains +5.7–12.8% throughput over the chain at every temperature, while the hardware changes the $T=0$ wall-clock optimum from $\theta=0.02$ to $\theta=0.05$. Algorithm 2 therefore rebuilds the ladder for each deployment rather than fixing it globally.

_Table 1._ Measured price ladder $\theta^*(\mathrm{bs}, T)$ constructed by Algorithm 2. Each strict-tree entry reports the selected $\theta$, its wall-clock margin over the chain, and its paired win count (A100 engine; same-GPU interleaved A/B runs with prebuilt engines and the warm-up repetition discarded). Each selected $\theta$ also beat the neighboring probes. At bs=16 and $T>0$, no branching tree was faster than the chain. At $T=1$, the probes $\theta \in \{0.05, 0.10, 0.15, 0.4\}$ trailed by 12/4.6/2.4/7%; at $T=0.5$, $\theta=0.15$ trailed by 1.5% (0/5). The ladder therefore selects its chain member in those cells, giving parity by code identity. Intermediate batch sizes use the shipped interpolation stated below; Fig. 3(a) provides modeled context rather than a cell-by-cell certification.

| | $T=0$ | $T=0.5$ | $T=1.0$ |
|---|---|---|---|
| bs=1 | 0.02: +7.5% (5/5) | 0.05: +6.1% (3/3) | 0.05: +3.0–3.4% (7/8) |
| bs=16 | 0.15: +2.1% (4/4) | chain (parity) | chain (parity) |

**Measured cost model.** At _T_ =0, we directly measure decode-step latency _L_ (bs _, k_ ) on an A100-40GB with Qwen3-4B in bf16 and 512-token cached prefixes, using the median of 15 measurements. We combine these latencies with the per-request ( _τ,_ verified) operating points from §5.3 to estimate goodput as bs _· τ/L_ (Fig. 3(a); the full grid appears in Table 8). Up to bs=4, latency remains 34–38 ms for both _k_ =1 and _k_ =56, so the largest tree performs best. From bs=16 onward, verification becomes compute-bound; at bs=64, _k_ =56 costs 7.3 _×_ as much as _k_ =1. Consequently, the offline-optimal _N_ =56 tree becomes net-negative, whereas the modeled best- _θ_ envelope follows the upper frontier. At bs=64, it provides +7% goodput over the best fixed shape of any size, and no single fixed shape remains within 20% of the envelope at every load. 

**Scheduler-level simulation under churn.** We next simulate continuous batching using measured costs. Requests arrive as a Poisson process into a 64-slot batch; each step uses $L(\mathrm{bs}, \bar{k})$ from the cost model. Fixed policies replay each prompt’s measured rounds in order. For the adaptive policy, each step selects _θ_ from the current batch size and samples a round from the same prompt’s trace under that _θ_ , preserving prompt-level difficulty after a policy switch. We use _θ_ =0.02 for bs _≤_ 4, 0.05 for 5 _≤_ bs _≤_ 8, and 0.15 above 8, matching the _T_ =0 dynamic-engine controller. Each fixed shape reaches a different saturation point: _N_ =56 at 1.2k tok/s, _N_ =28 at 1.8k, and the chain at 2.4k. The load-adaptive policy reaches 2.77k tok/s, +15% over the chain and +82% over no speculation. At the two highest offered loads, it exceeds the best fixed _θ_ selected in hindsight by +3.4–4.5% and lowers P99 completion latency by 48% relative to the chain at _λ_ =20 req/s. The simulation excludes drafter cost and prefill contention; their effect in a production deployment remains to be measured.

**Real dynamic batching in a lossless research engine.** Finally, we implement a minimal dynamic-batching engine. It uses a preallocated per-row KV buffer, writes every tree token to a fresh offset, and never moves tokens. Rejected nodes never enter the row’s valid set, and a per-step ancestor-bitmask attention mask defines visibility. Requests are prefilled on admission, verified in one physically batched forward pass per step, and removed when complete. At batch size 1, the engine reproduces the reference implementation token-for-token. 

On an A100 at _T_ =0, a pool of 48 requests spends 14.6 s in cumulative target-model forwards under target-only decoding and 4.3 s under adaptive TreeSpark, a 3.4 _×_ reduction. End to end, the chain improves throughput over no speculation by +16% (326 versus 281 tok/s), the fixed _N_ =56 tree is net-negative at 224 tok/s, and the adaptive policy exceeds the chain by the certified +2.1% in Table 1 as _θ_ contracts its trees toward chains. 

At batch size 1, the same dynamic-engine harness gives the chain a 4.43 _×_ AR speedup over its matched target-only path, consistent with DSpark’s published serving factor. The adaptive tree adds +11% throughput (119.6 versus 108.1 tok/s) and reduces cumulative time in target-model forwards from 8.2 to 6.9 s: per-round target cost is flat in _k_ at this batch size, while higher _τ_ requires fewer rounds. With both configurations CUDA-graphed, the gain is +7%. 

Every wall-clock comparison in these dynamic-engine measurements uses same-GPU interleaved A/B runs with prebuilt engines, alternating repetitions, and the warm-up discarded. Cross-GPU comparisons on the shared host showed 5–70% tenant noise and are not used. Cross-request batched drafting and production kernels are still needed for deployment; the validated scheduler interface they require is _θ_ as a per-round price. 

## 5 OFFLINE EVALUATION

### 5.1 Setup

**Models.** We evaluate Qwen3-4B, Qwen3-8B, and Qwen3-14B as target models. Each target uses the corresponding official DeepSpec checkpoints: dspark qwen3 * block7, a semi-autoregressive drafter with $b=7$ and $r=256$, and dflash qwen3 * block7, the same architecture with the Markov and confidence heads removed. Both drafter families were trained with the same pipeline and data, isolating the mechanism studied here. 

**Benchmarks.** The primary evaluation uses 25 prompts from each of GSM8K, MATH-500, HumanEval, MBPP, MT-Bench, and Alpaca, matching the drafters’ released evaluation suites. We generate 200 new tokens per prompt with the chat template and thinking disabled, as in drafter training. We report $\tau$, the number of generated tokens per target forward, equal to accepted draft length plus one. Every configuration is lossless; under greedy decoding, all methods therefore produce identical outputs, leaving $\tau$ as the quantity that varies.

_Figure 2._ Round-by-round $\theta$ adaptation under churn (48 requests, Poisson arrivals at 4/s, $T=0$, A100). **Left:** The ladder reads the active batch each round. Trees shrink as the batch fills and grow again as it drains; near the end of the run, the controller returns to the $\sim$25-node regime associated with $\theta=0.02$. **Right:** Distribution of tree sizes at each selected price. Higher $\theta$ shifts the distribution toward the chain, while variation within each price reflects the survival profile of the individual request.

_Figure 3._ Serving results at $T=0$; colors denote the same policy in both panels. **(a)** Combining measured step costs with measured acceptance shifts the best shape from the largest tree in the memory-bound regime (bs $\le$ 4) to small adaptive trees in the compute-bound regime (bs $\ge$ 16); the adaptive curve is the modeled best $\theta$ at each load. **(b)** In a scheduler-level simulation with request churn, each fixed shape saturates at a different rate. The load-adaptive tree reaches the highest capacity, about +15% over the chain; the fixed $N=56$ tree, which is optimal at bs=1, has the lowest capacity under load. Real-engine measurements in the text confirm the same trends.

**Supplemental protocol.** We additionally evaluate AIME25, LiveCodeBench, and Arena-Hard-v2. The sampling evaluation uses 25 prompts per task, while the adaptive evaluation uses 17 calibration-disjoint prompts per task. Wall-clock results are means over three full H200 repetitions in bf16 with SDPA. Timing includes prompt processing through output sampling but excludes model and dataset loading. We report _τ_ , AR speedup over the matched target-only decoder, and verified-node utilization, defined as committed draft-path nodes divided by verified non-root nodes. For all H200 measurements, the AR denominator is our purpose-built, KV-cached target-only decoder with the same model, prompts, sampling parameters, token limit, and timing boundary. 

**Methods.** We compare the DFlash chain; DDTree, a marginal best-first tree on DFlash, with _N ∈{_ 7 _,_ 14 _,_ 28 _,_ 56 _}_ ; the DSpark chain; and TreeSpark at the same budgets. We also evaluate a marginal-scored tree on the DSpark drafter as the ablation in finding (1). A chain is a linear tree with _K_ =1 and _N_ =7, so verification-cost comparisons at equal _N_ are exact. 

### 5.2 Main results: parent conditioning makes semi-AR trees effective

Table 2 summarizes the greedy results. Three findings hold at every model scale and on every benchmark. 


_Table 2._ Accepted tokens per target forward ( _τ_ ) under greedy decoding on 150 prompts from the original six benchmarks. Budgets count verified draft tokens per round ( _N_ is a fixed per-round node quota; the _θ_ stop is not used here, so this isolates parent conditioning at budgets matched to DDTree — §5.3 compares quota against price). Chains cannot exceed _N_ =7: the block-7 drafter yields seven depths per backbone pass, and only branching spends more. Markov-conditioned trees improve monotonically with budget and outperform marginal DDTree at every matched budget. Finding (1) reports the marginal-scored DSpark ablation, which underperforms the chain. 

| Target | Method | $N=7$ | $N=14$ | $N=28$ | $N=56$ |
|---|---|---|---|---|---|
| Qwen3-4B | DFlash chain | 3.86 | – | – | – |
| | DDTree | 4.18 | 4.60 | 4.89 | 5.13 |
| | DSpark chain | 4.39 | – | – | – |
| | TreeSpark | **4.57** | **5.18** | **5.50** | **5.81** |
| Qwen3-8B | DFlash chain | 3.96 | – | – | – |
| | DDTree | 4.25 | 4.66 | 4.98 | 5.19 |
| | DSpark chain | 4.58 | – | – | – |
| | TreeSpark | **4.79** | **5.37** | **5.78** | **6.02** |
| Qwen3-14B | DFlash chain | 4.13 | – | – | – |
| | DDTree | 4.39 | 4.80 | 5.13 | 5.33 |
| | DSpark chain | 4.61 | – | – | – |
| | TreeSpark | **4.83** | **5.45** | **5.88** | **6.11** |



**(1) Marginal trees fail on the evaluated DSpark drafter.** Applying DDTree’s construction to DSpark gives 2.60–2.72 _τ_ at _N_ =7 and only 3.14–3.33 at _N_ =28. Thus, even at 4 _×_ the chain’s budget, the marginal tree remains below the _N_ =7 chain; it also remains below at 8 _×_ budget (not shown). The co-trained backbone marginals do not rank branches effectively, so most additional nodes are assigned to poor paths. On DFlash, where marginals are the sole training signal, DDTree behaves as expected in our runs: it improves over the chain by +6–8% at equal budget, with larger gains at larger budgets. The failure is therefore specific to the semi-autoregressive co-training setup, not to tree drafting. 

**(2) Markov conditioning makes trees effective.** At equal verification budget, TreeSpark outperforms the chain (4.57 versus 4.39 on 4B), and its _τ_ increases monotonically with budget. At _N_ =56, it improves over the chain by +31–33%. Relative to DDTree at the same budget, the gain is +9–16%. Moreover, TreeSpark at _N_ =14 matches or exceeds DDTree at _N_ =56, reducing verification budget by 4 _×_ . This gap becomes important when verification compute is contended (§4). 

**(3) The trained confidence prior adds little.** When added to TreeSpark in the sweep (not shown), it improves greedy $\tau$ on 4B by only +0.03–0.07. The gain decreases to +0.00–0.03 on 14B, and the prior is harmful under sampling (§5.4). The final method therefore omits it and uses only the calibrated $q$ score (§3.4).

**Significance.** We use a paired per-prompt bootstrap with 10k resamples. The archived test evaluates the sweep’s strongest variant, which still included the subsequently removed confidence prior whose increment is at most 0.07. Against DDTree at $N=56$, the gain is +0.75 $\tau$ on 4B (95% CI [+0.69, +0.81]; wins on 145/150 prompts) and +0.86 on 8B ([+0.79 _,_ +0.94]; 147 _/_ 150 wins). The corresponding prior-free mean margins in Table 2 are +0.68 and +0.83 at _N_ =56, both substantially larger than the reported interval widths. 

### 5.3 Adaptive budgets dominate fixed budgets

Figure 4 evaluates the calibrated stopping rule from §3.5 on Qwen3-4B using 102 held-out prompts, 17 from each of the original six benchmarks. The prompts are disjoint from calibration, and decoding is greedy.<sup>1</sup> Table 3 extends the evaluation to all nine tasks and all three model scales, adding wall-clock and node-accounting metrics. 

Three observations emerge. **(1) Strict dominance on the six-task frontier.** At every operating point in Fig. 4, the adaptive policy improves both accepted length and verification cost relative to the nearest fixed budget (paired bootstrap, 10k resamples). Against _N_ =28, it gains +0.073 _τ_ (95% CI [+0.031 _,_ +0.115]) while verifying 5.2 fewer tokens per round (CI [ _−_ 6.2 _, −_ 4.1]). Against _N_ =14, it gains +0.058 ([+0.018 _,_ +0.099]) while verifying 1.1 fewer tokens. Against _N_ =7, it gains +0.089 ([+0.036 _,_ +0.145]) at equal cost. At _θ_ =0.02, the adaptive tree comes within 0.12 _τ_ of fixed _N_ =56 while reducing verification cost by 59%. Per-round tree size ranges from 7 nodes at p10 to 38 at p90, showing that the policy assigns larger budgets to rounds that can use them. 

**(2) Calibration is essential to the stopping rule.** Using the same rule with the all-edges-fit calibrator, whose fitting population is biased for the estimand in Table 6, is worse at every $\theta$. The corrected fit gains +0.14 to +0.43 $\tau$ in paired comparisons, with every CI excluding zero. The difference is largest where the threshold is most restrictive: at $\theta=0.15$, $\tau$ is 5.35 rather than 4.92. Miscalibration also changes the operational meaning of $\theta$: the same threshold produces a smaller tree and a lower-$\tau$ operating point. CondAdaptive reports related budget saturation (Lin & Jang, 2026). In our setting, fitting two scalars on the appropriate conditional population corrects the problem without changing the stopping rule.

> 1This protocol uses 150 new tokens and calibration-disjoint prompts, unlike Table 2; absolute $\tau$ values must therefore not be compared across the two evaluations.

_Table 3._ Calibrated adaptive evaluation at $T=0$ on the nine-task suite (153 held-out prompts per model, three H200 repetitions). Verified is the mean number of non-root draft nodes per round; AR is speedup over the matched target-only decoder; Util. is the fraction of verified nodes on the committed path; Uncommitted is $1 - \mathrm{Util}$. Bold marks the highest AR among displayed rows. Fixed-budget H200 rows are omitted for compactness; the best omitted AR is 3.463× for $N=14$ on 14B, compared with 3.458× for TreeSpark $\theta=0.05$. Separate Qwen3-4B frontiers under the 102-prompt protocol appear in Table 5 and Fig. 4. Per-dataset $\tau$ on the three additional tasks appears in Table 7 (App. B).

| Target | Config | Verified | $\tau$ | AR speedup | Util. | Uncommitted |
|---|---|---|---|---|---|---|
| Qwen3-4B | chain $N=7$ | 7.00 | 4.961 | 3.124× | 51.23% | 48.77% |
| | TreeSpark $\theta=0.15$ | 6.96 | 5.179 | 3.198× | 56.92% | 43.08% |
| | TreeSpark $\theta=0.05$ | 12.99 | 5.795 | **3.373×** | 33.93% | 66.07% |
| | TreeSpark $\theta=0.02$ | 23.17 | 6.150 | 3.318× | 20.19% | 79.81% |
| Qwen3-8B | chain $N=7$ | 7.00 | 5.183 | 3.158× | 53.13% | 46.87% |
| | TreeSpark $\theta=0.15$ | 7.02 | 5.356 | 3.153× | 58.63% | 41.37% |
| | TreeSpark $\theta=0.05$ | 13.44 | 5.979 | **3.391×** | 33.88% | 66.12% |
| | TreeSpark $\theta=0.02$ | 24.30 | 6.286 | 3.278× | 19.51% | 80.49% |
| Qwen3-14B | chain $N=7$ | 7.00 | 5.110 | 3.165× | 52.71% | 47.29% |
| | TreeSpark $\theta=0.15$ | 7.20 | 5.368 | 3.273× | 58.01% | 41.99% |
| | TreeSpark $\theta=0.05$ | 13.74 | 5.936 | **3.458×** | 33.27% | 66.73% |
| | TreeSpark $\theta=0.02$ | 24.05 | 6.273 | 3.417× | 20.00% | 80.00% |

**(3) Reordering alone provides little benefit.** At fixed $N$, replacing the $\log q$ heap priority with $\log \hat{p}$ improves $\tau$ by only +0.03–0.04; the confidence intervals exclude zero at _N_ =14 and _N_ =56. The calibrated magnitude matters when absolute values determine stopping and allocation, but contributes little when only rank is used (cf. §3.4). 

The wall-clock results in Table 3 show the same tradeoff across scales. TreeSpark _θ_ =0.05 is the fastest adaptive operating point at each scale, reaching 3.37 _× /_ 3.39 _× /_ 3.46 _×_ AR on 4B/8B/14B, compared with 3.12 _×_ –3.17 _×_ for the chain. It is the overall maximum on 4B and 8B; on 14B, it trails the fixed _N_ =14 maximum by only 0.005 _×_ (3.458 _×_ versus 3.463 _×_ ), while verifying slightly fewer nodes and attaining higher _τ_ . The adaptive operating point commits 34% of its verified nodes, compared with 17% for fixed _N_ =28. Fixed _N_ =56 has the highest _τ_ among fixed budgets but falls to 2.8 _×_ –3.0 _×_ AR. Thus, _τ_ and wall-clock rankings do not coincide: within the adaptive family, _θ_ =0.05 provides the best measured AR point, while _θ_ =0.02 provides the best measured _τ_ point. 

The conditional calibrator remains accurate across model scales, with held-out ECE 0.0083/0.0141/0.0150 for 4B/8B/14B. Fixed $N=56$, although best in $\tau$ among the fixed budgets, is slower end to end than the mid-budget operating points at every scale. This is the acceptance–verification-cost tradeoff that $\tau$ alone does not capture.

_Table 4._ DSpark chain and adaptive TreeSpark with the final recompute implementation (A100, six-task held-out suite, 102 prompts, one same-GPU sequential pass per temperature). AR is wall-clock speedup over the matched target-only decoder in the same cache-free reference harness (both arms cache-free, unlike the KV-cached H200 protocol of Table 3), which runs at 30.3 tok/s for $T=0$ and 28.8 tok/s for $T>0$. The adaptive policy uses the batch-size-1 ladder value: $\theta=0.02$ at $T=0$ and $\theta=0.05$ otherwise. These AR values are comparable only within this recompute harness. Earlier stored-proposal fixed-$N$ ladders remain available in the artifacts.

| | $T=0$ | | $T=0.5$ | | $T=1.0$ | |
|---|---|---|---|---|---|---|
| Decoder | $\tau$ | AR | $\tau$ | AR | $\tau$ | AR |
| DSpark chain $N=7$ | 5.07 | 3.30× | 5.13 | 3.14× | 4.97 | 3.06× |
| TreeSpark | **6.34** | **3.75×** | **5.92** | **3.38×** | **5.72** | **3.38×** |



### 5.4 Sampling: losslessness and temperature behavior

Table 9 provides an empirical check of Proposition 1. The sampled tree’s TV distance, 0.047, is comparable to the finite-sample deviation of direct target sampling, 0.066, whereas the deterministic top- _k_ control has TV distance 0.46. For example, the control emits a token with target probability _p_ =0.344 only 6% of the time. We deliberately choose a position with a diffuse target distribution so that the test is sensitive to this bias. 

Table 4 reports end-to-end results for the final recompute implementation. The adaptive tree improves _τ_ over the DSpark chain at every temperature: by +25% at _T_ =0 and by +15% under sampling. It is also faster in wall-clock time. AR speedup is 3.75 _×_ versus 3.30 _×_ at _T_ =0, 3.38 _×_ versus 3.14 _×_ at _T_ =0.5, and 3.38 _×_ versus 3.06 _×_ at _T_ =1, corresponding to gains of +14%, +8%, and +10%. 


The earlier stored-proposal sweep showed the reverse within-harness ranking — trees topped _τ_ while the chain stayed fastest end to end; §5.5 traces this to per-node bookkeeping that the final recompute verifier eliminates. 

The greedy-trained confidence priority is harmful throughout sampled decoding, so the final TreeSpark omits it and uses the calibrated Markov score $\hat{p}(q_0)$ at every temperature. 

### 5.5 The unified method at temperature

At matched verification cost, the adaptive tree lies above the fixed-budget frontier by +0.06–+0.22 _τ_ at both sampled temperatures (Table 5). The strongest comparisons improve both metrics. At _T_ =1, _θ_ =0.02 exceeds _N_ =28 by +0.151 _τ_ (95% CI [+0.030 _,_ +0.278]) while verifying 2.45 fewer tokens per round. At _T_ =0.5, the corresponding gain is +0.118 ([+0.016 _,_ +0.222]) with 3.0 fewer verified tokens. 

Two ablations identify the source of this advantage. First, supplying the calibrator with temperature-scaled _qT_ rather than _q_ 0 enlarges trees by 1.2–1.9 _×_ at the same _θ_ and reduces the advantage to a tie with the fixed frontier. Calibration must therefore preserve the absolute scale used by the stopping rule. Second, the verification rule matters under sampling. As temperature increases, deterministic-draft exact-match verification loses effectiveness. In the earlier fixed-budget sweeps at _T_ =1 and matched _N_ =56, sampled trees retain +11% _τ_ over exact-match DDTree on the legacy six-task suite and +7% on the nine-task suite. DominoTree likewise reports that its advantage over DDTree narrows to ties and losses as _T_ increases (Lin & Jang, 2026). Rejection sampling from the true proposals retains the tree’s acceptance advantage, reaching +22% _τ_ over the chain at _T_ =1. 

The initial stored-proposal implementation kept one full-vocabulary proposal for every node, adding overhead linear in tree size and leaving the chain fastest within that harness. The released recompute implementation stores no per-node proposal vectors. Instead, it reconstructs each visited parent’s proposal bit-for-bit from the backbone output and draw order (§3.3) and batches tree expansion. Same-GPU interleaved A/B comparisons within the final harness show that the adaptive tree exceeds the chain at batch size 1 by +3.0– 3.4% at _T_ =1 ( _θ_ =0.05; 7/8 paired wins across two seed sets) and by +6.1% at _T_ =0.5 (3/3). Numerical AR values from the stored-proposal and recompute harnesses are not cross-comparable. 

At bs=16 under sampling, no branching tree in the _θ_ sweep outperforms the chain. The ladder therefore selects its code-identical chain member, giving parity in those cells (Table 1). At _T_ =0, where verification does not require proposal reconstruction, the adaptive tree improves both _τ_ and wall-clock performance at both measured batch sizes; at bs=16, the wall-clock gain is +2.1% with 4/4 paired wins (Tables 3 and 1). 

### 5.6 Cost accounting

In each round, TreeSpark performs at most _N_ heap pops. Each pop requires one _|V | × r_ matrix–vector product, one softmax, and one top- _K_ operation; at _T>_ 0, child selection instead uses one _K_ -draw without-replacement sample over the vocabulary. With _r_ =256 and _|V |_ =152k, this costs approximately 80M FLOPs per node, compared with roughly 8 GFLOPs for each target-token forward that speculation can avoid. The drafter still performs one backbone pass regardless of tree shape. Verification expands the target forward from 7 to _N_ tokens, which is the tradeoff measured in Table 2 and controlled by the scheduler in §4. Stage-level timings agree with this accounting: in the batch-size-1 engine, the complete drafter side, including backbone and expansion, takes 7–16 ms per round, compared with 34–36 ms for target verification (§4). 

## 6 DISCUSSION AND LIMITATIONS

**Wall-clock scope.** The single-request wall-clock measurements (Tables 3 and 4) run in a Python research harness against a matched target-only decoder, not in the continuous-batching serving implementation of §4. Production batched goodput and tail latency therefore remain to be measured. 

**Block depth and conditioning.** The released drafters use _b_ =7, which caps the accepted length of each round. Evaluating deeper blocks requires retraining, although the drafter training pipeline is public. The Markov head also conditions only on the immediate parent. On deeper branches, its predictions therefore approach marginal behavior, consistent with the measured diminishing returns with depth. 

**Value estimation.** A candidate-token-aware confidence head trained for this setting is a natural extension of the current two-scalar calibration. We evaluate calibration across three model scales, held-out domains, and _T ∈{_ 0 _,_ 0.5 _,_ 1 _}_ using analytic _q_ 0 as input. One zero-shot mismatch remains: calibration labels use greedy token matches, whereas verification at _T>_ 0 uses the rejection rule. The temperature results suggest that this mismatch is small, but we do not isolate it directly. 

**Coverage.** We have not evaluated the Gemma4-12B model pair or conducted a same-environment comparison with EAGLE-3. 

**Concurrent work.** Conditional tree drafting is developing rapidly, including DominoTree, PCTree, and JetSpec. The components introduced here—lossless sampled expansion, acceptance calibration with the correct fitting population and input, and a budget interface for serving—are independent of the particular drafter and are designed to apply to models with inexpensive conditional heads. 

## 7 CONCLUSION

Draft trees can be combined with semi-autoregressive drafters, but they must use the drafter’s conditional predictions: marginal tree constructions fail on the co-trained backbones studied here. TreeSpark turns DSpark’s Markov head into a provably lossless tree drafter without additional backbone passes, improving over DDTree by 9–16% at equal verification budget across three model scales. Per-edge acceptance is accurately estimated by a two-scalar calibration of the drafter’s conditional score, rather than by its trained confidence head, provided that the fitting population matches the path-survival estimand. The resulting threshold gives the serving scheduler a per-round price for tree growth. On Qwen3-4B, across every evaluated temperature, this rule dominates the fixed-budget acceptance–verification-cost frontier, making tree shape a controllable serving variable. 

## REFERENCES

- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 5209–5235. PMLR, 2024. 

- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ , 2023. 

- Chen, J., Liang, Y., and Liu, Z. DFlash: Block diffusion for flash speculative decoding. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_ , 2026. arXiv:2602.06036. 

- Chen, Z., May, A., Svirschevski, R., Huang, Y., Ryabinin, M., Jia, Z., and Chen, B. Sequoia: Scalable and robust speculative decoding. In _Advances in Neural Information Processing Systems 37 (NeurIPS)_ , 2024. 

- Cheng, X., Yu, X., Shao, C., Li, J., Xiong, Y., Qian, Y., Zhu, J., Ma, S., Zhang, X., Ye, J., Chen, Q., Deng, C., Yu, J., Dai, D., Zhang, Z., Wei, Y., Tan, Y., Yang, W., Xu, R., Wu, Y., Xu, Z., Wang, X., Chen, M., Tian, R., Bi, X., Hao, Z., Chen, S., Cao, H., Zhang, W., Xu, A., Zhang, H., Zhao, D., and Liang, W. DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation. _arXiv preprint arXiv:2607.05147_ , 2026. 

- Hu, L., Feng, Z., Wu, Y., Yuan, H., Zhao, Y., Qian, Y.-Y., Wang, B., Zhao, P., Jiang, D., Zhu, Y., Rosing, T., and Zhang, H. JetSpec: Breaking the scaling ceiling of speculative decoding with parallel tree drafting. _arXiv preprint arXiv:2606.18394_ , 2026. 

- Huang, J., Zhang, Y., Zhang, Q., Lin, H., Xu, H., and Zhang, L. Domino: Decoupling causal modeling from autoregressive drafting in speculative decoding. _arXiv preprint arXiv:2605.29707_ , 2026. 

- Huang, K., Wu, H., Shi, Z., Zou, H., Yu, M., and Shi, Q. AdaSpec: Adaptive speculative decoding for fast, SLO-aware large language model serving. In _Proceedings of the 2025 ACM Symposium on Cloud Computing (SoCC)_ , pp. 361–374. ACM, 2025. doi: 10.1145/3772052.3772239. 

- Leviathan, Y., Kalman, M., and Matias, Y. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning (ICML)_ , volume 202 of _Proceedings of Machine Learning Research_ , pp. 19274–19286. PMLR, 2023. 

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-2: Faster inference of language models with dynamic draft trees. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , pp. 7421–7432. Association for Computational Linguistics, 2024. doi: 10.18653/v1/2024.emnlp-main.422. 

- Li, Z., Li, T., Xie, C., Song, X., and Lu, H. From chains to trees: Parent-conditioned drafting for semi-autoregressive speculative decoding. _arXiv preprint arXiv:2608.02123_ , 2026. 

- Lin, S. S. and Jang, J.-S. R. DominoTree: Conditional tree-structured drafting with domino for speculative decoding. _arXiv preprint arXiv:2607.08642_ , 2026. 

- Liu, X., Park, J., Hu, L., Kwon, W., Li, Z., Zhang, C., Du, K., Mo, X., You, K., Cheung, A., Deng, Z., Stoica, I., and Zhang, H. Turbospec: Closed-loop speculation control system for optimizing LLM serving goodput. _arXiv preprint arXiv:2406.14066_ , 2025. 

- Liu, X., Yu, J., Park, J., Stoica, I., and Cheung, A. Speculative decoding: Performance or illusion? In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 1719–1741. MLSys, 2026. 

- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., Shi, C., Chen, Z., Arfeen, D., Abhyankar, R., and Jia, Z. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3 (ASPLOS)_, pp. 932–949. ACM, 2024. doi: 10.1145/3620666.3651335.

- Rheinboldt, P., Berdoz, F., and Wattenhofer, R. TreeFlash: Parallel AR-approximation for faster speculative decoding. _arXiv preprint arXiv:2606.03819_ , 2026. 

- Ringel, L. and Romano, Y. Accelerating speculative decoding with block diffusion draft trees. _arXiv preprint arXiv:2604.12989_ , 2026. 

- Sandler, J., Christopher, J., Hartvigsen, T., and Fioretto, F. SpecDiff-2: Scaling diffusion drafter alignment for faster speculative decoding. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 1128–1147. MLSys, 2026. 

- Shi, W., Xu, Q., Deng, F., Wu, Y., Liu, J., Xu, Y., Chen, H., Zhu, J., Xu, J., Huang, X., Yang, J., and Zhou, X. SpecBlock: Block-iterative speculative decoding with dynamic tree drafting. _arXiv preprint arXiv:2605.07243_ , 2026. 

- Wang, J., Su, Y., Li, J., Xia, Q., Ye, Z., Duan, X., Wang, Z., and Zhang, M. OPT-tree: Speculative decoding with adaptive draft tree structure. _Transactions of the Association for Computational Linguistics_ , 13:188–199, 2025. doi: 10.1162/tacl_a_00735. 

- Wang, X., Chen, Y., Zhen, M., Liu, F., Zheng, X., Liu, X., Xu, H., and Li, M. PRISM: Parametrically refactor inference for speculative decoding draft models. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 2172–2185. MLSys, 2026a. 

- Wang, Z., Huang, J., and Chen, X. TAPS: Target-aware prefix tree selection for diffusion-drafted speculative decoding. _arXiv preprint arXiv:2606.00487_ , 2026b. 

- Yang, T. and Li, M. Spec-AUF: Accept-until-fail training under train-inference misalignment for masked block drafters. _arXiv preprint arXiv:2607.01893_ , 2026. 

- Zhang, S., Qiu, H., He, H., and Dai, Y. Cost-aware diffusion draft trees for speculative decoding. _arXiv preprint arXiv:2606.01813_ , 2026. 

- Zhao, Y., Tang, J., Zhu, K., Ye, Z., Chang, C.-C., Lin, C., Park, J., Xiao, G., Abdelfattah, M. S., Gao, M., Kasikci, B., Han, S., and Stoica, I. Accelerating large-scale reasoning model inference with sparse self-speculative decoding. In _Proceedings of Machine Learning and Systems_ , volume 8, pp. 251–265. MLSys, 2026. 

_Table 5._ Fixed and adaptive variants of the method in §3.2–§3.5 at $T > 0$ (Qwen3-4B, 102 held-out prompts). Each entry reports verified draft tokens per round / $\tau$. When calibration uses $q_0$, adaptive stopping lies above the matched fixed frontier at both temperatures. Bold identifies the adaptive member of each matched-cost comparison, not the column maximum.

| Config | $T=0.5$ | $T=1.0$ |
|---|---|---|
| chain ($N=7$) | 7.0 / 5.13 | 7.0 / 4.97 |
| fixed $N=14$ | 13.6 / 5.87 | 14.0 / 5.59 |
| fixed $N=28$ | 26.4 / 6.20 | 28.0 / 5.92 |
| fixed $N=56$ | 51.1 / 6.52 | 56.0 / 6.28 |
| TreeSpark $\theta=0.15$ | 7.1 / **5.36** | 7.5 / **5.08** |
| TreeSpark $\theta=0.05$ | 13.2 / **5.93** | 14.6 / **5.73** |
| TreeSpark $\theta=0.02$ | 23.3 / **6.32** | 25.5 / **6.08** |



## A BLOCK-SEMANTICS ALIGNMENT PROBE

We first obtain greedy continuations from the target. For each candidate block semantics, we then draft one block per round and verify the resulting greedy chain. This isolated H200 probe uses 48 prompts, eight from each original task, and generates 150 new tokens. Its metric is the number of committed draft tokens divided by the number of target-verification rounds. On dspark qwen3 4b block7, LM-shifted decoding yields 3.492 accepted draft tokens per round, compared with 1.275 under the in-place interpretation. On dflash qwen3 4b block7, the corresponding values are 3.043 and 0.015. Under the incorrect in-place interpretation, the DSpark Markov head retains enough bigram-level signal to obscure the alignment error; DFlash is nearly degenerate. Every result in this paper uses the verified LM-shifted semantics. 

## B ADDITIONAL TABLES AND FIGURES

Tables 5–9 and Figure 4 collect the deferred results referenced from the main text: the _T>_ 0 fixed-versus-TreeSpark grid, edge-acceptance prediction, per-dataset _τ_ on the added tasks, the modeled goodput grid, the acceptance–cost frontier, and the empirical losslessness check. 

## C REPRODUCIBILITY

All drafter checkpoints and evaluation prompts are available through DeepSpec. We validate every greedy configuration against direct decoding; the linear tree ( _K_ =1) also reproduces chain drafting token-for-token. Code is publicly available at https://github.com/PopSoda2002/TreeSpark; the raw experiment artifacts, the scripts that produced them, and the step-by-step reproduction manual are attached to the same repository’s v0.1.0 release as an archive, and every reported result records its GPU metadata. 


_Table 6._ Acceptance prediction on 34,216 Qwen3-4B tree edges. Full-pool rows are descriptive; held-out rows fit even-indexed prompts and evaluate odd-indexed prompts.$^\dagger$ restricts evaluation to the 6,256 ancestors-accepted edges. The AUC change from 0.883 to 0.948 comes from this population change, not Platt scaling.



| Acceptance predictor | AUC | ECE |
|---|---|---|
| **Full pool (descriptive)** | | |
| confidence head $c$ (raw) | 0.699 | 0.260 |
| Markov conditional $q_0$ (raw) | 0.883 | 0.131 |
| **Held-out odd-indexed prompts** | | |
| $c$ + Platt (all-edge fit) | 0.702 | 0.070 |
| $q_0$ (raw)$^\dagger$ | 0.948 | 0.042 |
| $q_0$ + Platt (all-edge fit)$^\dagger$ | 0.948 | 0.059 |
| $q_0$ + Platt (conditional fit)$^\dagger$ | 0.948 | 0.0105 |

_Figure 4._ Acceptance–cost frontier (Qwen3-4B, 102 held-out prompts, greedy). Calibrated adaptive stopping (green) lies above the fixed-budget line (blue) at every operating point. The same stopping rule with the miscalibrated all-edges fit (gray, dashed) falls below it, with the largest gap at the most restrictive threshold. 

_Table 7._ Per-dataset $\tau$ on the three additional tasks for TreeSpark $\theta=0.05$ in the three-scale evaluation.

| Target | AIME25 | LiveCodeBench | Arena-Hard-v2 |
|---|---|---|---|
| Qwen3-4B | 6.398 | 6.005 | 4.337 |
| Qwen3-8B | 6.756 | 6.279 | 4.460 |
| Qwen3-14B | 6.617 | 6.547 | 4.282 |



_Table 8._ Modeled $T=0$ goodput (tokens/s) from measured step costs and acceptance. Adaptive is the per-load oracle envelope over $\theta \in \{0.02, 0.05, 0.15\}$, shown as an upper frontier rather than the shipped ladder at every intermediate load; bold marks the row maximum.

| bs | no-spec | chain $N=7$ | fixed $N=56$ | adaptive |
|---|---|---|---|---|
| 1 | 31 | 140 | **182** | 176 |
| 4 | 123 | 563 | **745** | 683 |
| 8 | 247 | 1134 | 1034 | **1425** |
| 16 | 495 | 2034 | 1231 | **2153** |
| 32 | 1000 | 2555 | 1312 | **2718** |
| 64 | 1524 | 2798 | 1342 | **2984** |

_Table 9._ Empirical losslessness at $T=1.0$: total variation from the analytic target at a high-entropy position over 300 one-round trials. Direct target sampling is the finite-sample reference.

| Estimator | TV to analytic $p$ |
|---|---|
| Direct target sampling (reference) | 0.066 |
| TreeSpark sampled tree (ours) | 0.047 |
| Top-$k$ + naive rejection (control) | 0.462 |
