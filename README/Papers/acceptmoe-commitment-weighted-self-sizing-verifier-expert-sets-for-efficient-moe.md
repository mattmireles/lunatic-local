# AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Shuang Liang, Hao Mark Chen, Zhiwen Mo, Qianzhou Wang, Guoyu Li, Lingxiao Ma, Wayne Luk
> - **Venue/status:** Accepted at AAAI 2027, Main Technical Track
> - **Published:** arXiv 2026-08-04; revision 2026-12-14
> - **Identifier:** arXiv:2608.02989v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2608.02989v2)
> - **Ingest source:** `README/Papers/pdfs/acceptmoe-commitment-weighted-self-sizing-verifier-expert-sets-for-efficient-moe-speculative-decodin.pdf` ([PDF](https://arxiv.org/pdf/2608.02989v2))
> - **Source SHA-256:** `e5519c62625a0fe55f5b0ed9b480744dabae7453c18fdd7e6b9c85984d7f3b6a`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models](./why-speculative-decoding-works-better-than-predicted-on-sparse-moe-models.md) — Count the union of activated experts when widening a batch or tree.
- [Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding](./making-every-verified-token-count-adaptive-verification-for-moe-speculative-decoding.md) — Count the union of activated experts when widening a batch or tree.
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [MoE-Spec: Expert Budgeting for Efficient Speculative Decoding](./moe-spec-expert-budgeting-for-efficient-speculative-decoding.md) — cited in references (arXiv:2602.16052)
- **Papers:** [Opportunistic Expert Activation: Batch-Aware Expert Routing for Faster Decode Without Retraining](./opportunistic-expert-activation-batch-aware-expert-routing-for-faster-decode-without.md) — cited in references (arXiv:2511.02237)
- **Papers:** [Utility-Driven Speculative Decoding for Mixture-of-Experts](./utility-driven-speculative-decoding-for-mixture-of-experts.md) — cited in references (arXiv:2506.20675)
- **Papers:** [XShare: Collaborative in-Batch Expert Sharing for Faster MoE Inference](./xshare-collaborative-in-batch-expert-sharing-for-faster-moe-inference.md) — cited in references (arXiv:2602.07265)

---

# AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding

Shuang Liang<sup>1∗</sup>, Hao Mark Chen<sup>1</sup>, Zhiwen Mo<sup>1</sup>, Qianzhou Wang<sup>1</sup>, Guoyu Li<sup>1</sup>, Lingxiao Ma<sup>2</sup>, Wayne Luk<sup>1</sup>

<sup>1</sup>Imperial College London, London, UK

<sup>2</sup>Tile-AI

shuang.liang@imperial.ac.uk

## Abstract

Speculative decoding verifies a tree of draft tokens in one target-model forward pass. For a mixture-of-experts (MoE) target, however, parallel verification can activate the union of the experts selected by all tree nodes, even though only a small subset of those nodes reaches the accepted output. Token count, activated-expert union size, and expert-weight traffic are therefore distinct cost measures: reducing the token workload need not shrink the expert union proportionally, and under offloading, transfer traffic also depends on cache residency. We introduce AcceptMoE, a verifier-side expert selector that combines target-router scores with offline-estimated commitment probabilities and automatically adjusts the number of eligible experts for each verification block, eliminating the need for a user-specified expert budget. Under offloading, AcceptMoE conditions expert eligibility on cache residency instead of predicting natural routes and prefetching the corresponding expert weights. Restricting target-expert eligibility changes the model distribution. Across 12 model–task pairs spanning three MoE targets and four benchmarks, full-residency AcceptMoE stays within 0.27 percentage points of natural-routing EAGLE-3 speculative decoding (90.63% vs. 90.90%), and residency-aware pruning shifts mean accuracy by −0.27 points relative to the unpruned selector. Served with SGLang at batch size one, AcceptMoE reaches 1.290× the throughput of this baseline with all expert weights in GPU memory and 2.06× under physical expert offloading, reducing host-to-device traffic by 73.6%–77.1%.

Code — https://github.com/IMSeonL/AcceptMoE

## Introduction

Autoregressive decoding remains a dominant cost in large language model (LLM) inference because every output token requires a full forward pass through the model (Yang et al. 2025; Guo et al. 2025; OpenAI 2025). Speculative decoding (SD) (Cai et al. 2024; Li et al. 2024b; Chen et al. 2025) amortizes this cost by using a draft mechanism to propose a block of tokens that the target verifies in one forward pass. The verifier then accepts a prefix according to a rule that preserves the target distribution.

∗Corresponding author.

Copyright © 2027, Association for the Advancement of Artificial Intelligence (www.aaai.org). This work is published under the CC BY 4.0 license: https://creativecommons.org/licenses/by/4.0/.

For an MoE target, however, parallel verification can inflate expert-weight traffic. Although each token activates only its top-$k$ experts, different draft-tree nodes can select different experts (Dai et al. 2024). A verification block can therefore access the union of all per-node top-$k$ expert sets, whose cardinality may substantially exceed $k$. The size of this union determines the number of distinct expert weights accessed during verification. **Challenge 1: Natural routing incurs expert-weight traffic for draft branches that are ultimately discarded, so pruning verified tokens does not guarantee a commensurate drop in the activated-expert union.**

*Draft-side selection* determines which draft nodes are retained for target verification, whereas *verifier-side expert selection* determines which target experts remain eligible for the resulting verification block. Because the two decisions act on distinct cost axes, EVICT reports 74.7% fewer verified tokens than EAGLE-3 yet only 32.5% fewer activated experts (Pan et al. 2026).

A verifier-side expert selector determines the eligible expert set to which each token’s routing is restricted. MoE-Spec constructs this set by aggregating router mass over the verification block and retaining a prescribed number $B$ of experts at each layer (McDanel et al. 2026). Its set size must be fixed in advance, while its aggregation weights every draft position equally despite their unequal probabilities of reaching the output. **Challenge 2: A fixed expert budget must be supplied in advance, but the optimal expert budget varies across models and tasks.**

AcceptMoE addresses both limitations by constructing commitment-weighted router demand for each verification block. For each draft position, we estimate offline the probability that a node proposed there is committed to the output and use this probability to weight target-router scores before summing them across the block. AcceptMoE ranks experts by this weighted demand and retains the highest-ranked non-anchor experts while preserving the natural top-$k$ experts of the root token at full residency. It determines how many non-anchor experts to retain using the effective rank of their demand distribution, defined as the exponential of its entropy. Concentrated demand yields a smaller set, whereas diffuse demand yields a larger one. As a result, the eligible set is recomputed and self-sized for every verification block with no predefined expert budget. Across the 12 model–task pairs, the rounded per-pair mean set size selected by AcceptMoE ranges from 23 to 34 experts.

**Challenge 3: Under expert offloading, transfer cost depends on which selected experts are nonresident, not only on the set cardinality.** AcceptMoE addresses this with *residency-aware pruning*: it orders selected nonresident experts by increasing commitment-weighted demand and removes the longest prefix allowed by the removal allowance and minimum-set-size constraint. Prior offloading systems for speculative MoE decoding predict the target’s natural expert routes and prefetch the corresponding expert weights. AcceptMoE instead makes expert eligibility a function of the resident set, without requiring a learned expert predictor or a predefined expert budget. Our contributions are as follows.

- **Commitment-weighted expert demand.** To resolve **Challenge 1**, we replace the uniform router-mass aggregation of prior verifier-side selectors with target-router scores weighted by position-dependent commitment probabilities estimated offline. This places greater weight on demand from draft positions that are more likely to be committed. At matched per-pair budgets $B_0$, AcceptMoE-$B$ (combining commitment weighting with the root anchor) improves mean accuracy across the 12 model–task pairs by 2.45 percentage points over unanchored MoE-Spec.
- **Self-sizing expert sets.** To resolve **Challenge 2**, we derive the expert-set size from the effective rank of the same demand, removing the expert budget that prior selectors must be given in advance. Across five budget-swept pairs, self-sizing stays within 0.97 percentage points on average (at most 1.83 points) of the best fixed budget in each sweep.
- **Residency-aware pruning.** To resolve **Challenge 3**, we evaluate the same demand against the resident set and prune low-demand nonresident members, making expert eligibility a function of the expert cache rather than a prefetch schedule. Compared with the unpruned selector, this stage reduces expert-weight traffic by 38.6%–48.6%. Its mean accuracy change over the 12 pairs is −0.27 percentage points, with per-pair changes from −1.83 to +1.22 points.

Evaluated end to end in SGLang across three MoE targets and four tasks at batch size one, full-residency AcceptMoE stays within 0.27 percentage points of Standard SD (EAGLE-3 with natural target routing). It reaches **1.290**× the throughput of Standard SD with all experts resident, decoding at up to **257** tokens per second on one RTX PRO 6000 Blackwell, and **2.06**× under physical expert offloading on one RTX 5090, while reducing host-to-device traffic by **73.6%–77.1%**.

## Related Work

### Speculative Decoding

Speculative decoding uses a draft mechanism to propose a block of tokens that the target model verifies in one parallel forward pass (Stern, Shazeer, and Uszkoreit 2018), with an accept/reject rule that preserves the target distribution (Leviathan, Kalman, and Matias 2023). Many subsequent methods vary the drafter. Medusa and Parallel Prompt Decoding (PPD) let the target draft its own continuations using parallel decoding heads or trained prompt tokens, respectively (Cai et al. 2024; Chen et al. 2025). EAGLE drafts autoregressively in feature space, with EAGLE-2 adding dynamic draft trees and EAGLE-3 using direct token drafting over fused multi-level features (Li et al. 2024b,a, 2025).

### Mixture-of-Experts Optimization

Sparse MoE layers decouple parameter count from per-token compute and are used by many large open-weight models (Jiang et al. 2024; Dai et al. 2024). Their memory footprint has motivated *expert pruning*, which removes or merges experts offline from router, task, or expert-similarity statistics (Chen et al. 2022; Zhang et al. 2025), *expert skipping*, which drops low-value experts per token at run time (Huang et al. 2026; Lu et al. 2024; Huang et al. 2025a), and dynamic per-token expert allocation (Aghdam, Jin, and Wu 2024). *Expert sharing* instead routes a parallel workload through a shared expert subset. Opportunistic activation reuses experts already selected in the batch (Oncescu et al. 2025), XShare maximizes aggregate gating mass over a per-batch subset (Vankov et al. 2026), and dynamic expert sharing selects a compact expert coreset for a parallel diffusion-decoding block (Chen et al. 2026a). Expert sharing is the family closest to ours, since it also chooses one expert set for a parallel workload. AcceptMoE specifically uses the position-dependent commitment structure of a speculative verification tree and derives the expert-set cardinality for each block.

### Speculative Decoding for MoE Models

A recent line of work studies how speculation interacts with MoE sparsity. MoESD analyzes how batch size and sparsity affect target efficiency and speculative speedup (Huang et al. 2025b), whereas Cascade measures speculation utility online and selects a speculation length, disabling speculation altogether when its measured utility falls below one (Saxena et al. 2025). Neither method changes verifier expert routing.

Under expert offloading, SP-MoE uses draft-model attention outputs with the target router to predict and prefetch experts needed for verification (Chen et al. 2026b). Specter uses a quantized MoE draft model for multi-step expert lookahead, then orchestrates prefetching, caching, and draft length (Wang et al. 2026). Both systems schedule weight movement around the target’s natural expert routes without restricting expert eligibility.

Draft-side selection determines which draft nodes enter target verification. EVICT selects an ancestor-closed prefix by combining drafter scores with offline-profiled verification cost (Pan et al. 2026). EcoSpec addresses expert scattering by fine-tuning a target-specific expert predictor and using a dynamic expert buffer to select a specified number of draft nodes based on acceptance likelihood and predicted marginal expert cost (Xie et al. 2026). Both methods preserve the target’s natural top-$k$ routing and the distribution-preserving semantics of speculative verification while selecting the retained draft-node set before target-model verification begins. In contrast, AcceptMoE runs inside the serving engine after the verification block is fixed and requires no auxiliary expert predictor, routing supervision, or additional model inference.

Verifier-side methods constrain expert eligibility after the verification block has been fixed. In its speculative mode, XShare performs hierarchical expert selection under per-request and batch capacities (Vankov et al. 2026). MoE-Spec aggregates router probabilities over the draft tree and retains the top $B$ experts at each layer (McDanel et al. 2026). These methods select experts subject to externally specified capacity constraints. By contrast, AcceptMoE derives both expert-set membership and per-block cardinality from commitment-weighted demand and, under offloading, prunes nonresident members based on the current resident set.

## Method

AcceptMoE constructs one eligible expert set for each MoE layer and verification block. Figure 1 summarizes the three stages used under full residency. Panel (a) computes *commitment-weighted demand* by scaling each token’s natural top-$k$ router probabilities by the marginal likelihood that its draft position reaches the output. Panel (b) combines a root anchor with this demand: demand ranking selects the non-anchor experts, and demand concentration determines how many are retained. Panel (c) restricts every token’s routing to the resulting set during verification. Under expert offloading, AcceptMoE adds a residency-aware pruning stage that removes low-demand nonresident experts subject to the removal allowance and minimum set size.

Figure 1: AcceptMoE constructs a layer- and block-specific verifier expert set. Position-dependent commitment probabilities weight target-router demand, the root token’s natural top-$k$ experts seed the set, and effective rank determines how many additional experts are retained.

### Verifier-Side Expert Selection

Consider one target MoE layer with $E$ experts and per-token top-$k$ routing. A draft-side selection policy has already produced a verification block $V$ containing $T$ tokens. For token $t \in V$, let $z_t \in \mathbb{R}^E$ denote the target-router logits, $r_t = \mathrm{softmax}(z_t)$ the router distribution, and $d_t$ the draft position, given by block offset for a chain and tree depth for a tree. Natural routing selects $K_t = \mathrm{TopK}_k(r_t)$, so the layer’s activated expert union is

$$U_{\mathrm{nat}}(V) = \bigcup_{t \in V} K_t. \tag{1}$$

A verifier-side expert selector constructs one layer- and block-specific eligible expert set $S \subseteq [E]$, where $[E] = \{1, \ldots, E\}$. The layer routes each token by

$$\tilde{K}_t(S) = \mathrm{TopK}_k(z_t + M_S), \tag{2}$$

where $(M_S)_e = 0$ for $e \in S$ and $(M_S)_e = -\infty$ otherwise. The implementation applies this logit mask, or an equivalent zero-probability mask, in the corresponding backend and preserves the target’s native post-top-$k$ weighting. Dispatch under this constraint is stage (c) of Figure 1, and setting $S = [E]$ recovers Standard SD. A fixed-budget selector takes $|S|$ as a hyperparameter and determines only membership, whereas AcceptMoE derives both membership and cardinality from the current block. Because the mask changes the target router’s logits, any such selector is an approximation rather than a distribution-preserving optimization.

### Commitment-Weighted Demand

Aggregate router mass, $\sum_t r_{t,e}\mathbf{1}[e \in K_t]$, weights every token in the verification block equally. Two properties of the draft tree argue against this choice. Deeper positions are less likely to reach the accepted prefix, and while verification evaluates sibling branches together, at most one root-to-leaf path can be committed. AcceptMoE therefore weights each position by how often a node proposed there is committed to the model’s output. For draft position $d$, we estimate $\hat{p}_d = c_d/m_d$ from offline verification traces, where $m_d$ is the number of proposed nodes observed at position $d$ and $c_d$ is the number of those nodes that lie on the accepted output prefix. This is a marginal commitment probability, not the conditional acceptance rate usually reported for speculative decoders. The estimates are calibrated once from unlabeled training-split traces and frozen before evaluation.

Let $N_d = \sum_t \mathbf{1}[d_t = d]$ be the number of tokens at position $d$ in the block. AcceptMoE assigns token $t$ the importance

$$\alpha_t = \hat{p}_{d_t}^{\beta} N_{d_t}^{-1/2}, \tag{3}$$

where $\beta$ controls how sharply the commitment estimates are applied (default $\beta = 0.5$). The $N_{d_t}^{-1/2}$ factor discounts wide tree levels sublinearly, so their aggregate weight grows as $\sqrt{N_d}$ rather than $N_d$. Expert utility is

$$u_e = \sum_{t=1}^{T} \alpha_t r_{t,e}\mathbf{1}[e \in K_t], \quad e \in [E]. \tag{4}$$

An expert therefore receives router probability mass only through the natural top-$k$ set of some token, with lower weights at positions that are less likely to be committed. Because Eq. 4 uses only target-router outputs already available in the verifier and the offline position weights, it requires no additional model inference.

### Self-Sizing the Eligible Expert Set

Expert-set construction ranks experts by $u_e$ and always includes the root anchor

$$A = \bigcup_{t \in T_{\mathrm{anc}}} K_t, \tag{5}$$

where $T_{\mathrm{anc}}$ contains the designated anchor tokens. For EAGLE this is the depth-0 root. Before residency-aware pruning, its natural top-$k$ set guarantees coverage for the one token that is certain to be committed, while every other eligible expert is selected by estimated demand.

Let $R = [E] \setminus A$ denote the non-anchor experts and $U_R$ the utilities restricted to $R$. AcceptMoE retains the top-ranked experts of $R$ and derives their number from the shape of $U_R$. Let $Z = \sum_{j \in R} u_j$. When $Z > 0$, define $q_e = u_e/Z$ and

$$n_{\mathrm{er}} = \left\lceil \exp\left(-\sum_{e \in R} q_e \log q_e\right) \right\rceil. \tag{6}$$

The eligible expert set is $S = A \cup \mathrm{Top}_{n_{\mathrm{er}}}(U_R)$, of total size $|A| + n_{\mathrm{er}}$. The quantity $n_{\mathrm{er}}$ rounds the effective-rank functional (Roy and Vetterli 2007)—the exponential of the residual demand entropy—up to an integer. It approaches one when residual demand concentrates on a single expert and $m$ when the demand spreads uniformly over $m$ experts, so a block whose demand is concentrated is served by a smaller set. A minimum-size constraint enforces $|S| \ge k$. If the residual utilities are all zero, AcceptMoE retains only as many non-anchor experts as that constraint requires.

### Residency-Aware Pruning

The size of $S$ bounds the number of distinct experts that can be activated, but does not determine weight-transfer traffic under partial residency. A resident expert executes without a host-to-device transfer, whereas a nonresident expert triggers a weight load and can evict a cached expert. AcceptMoE therefore treats the resident set as a runtime signal of transfer cost and prunes $S$ with the same utility.

Each MoE layer maintains an $X$-slot expert pool in GPU memory while keeping full expert weights in pinned host memory, capping how many experts stay resident rather than which experts remain eligible. A nonresident expert is loaded on demand without prefetching when it receives tokens. If the block’s routed expert union after masking exceeds $X$, tokens are partitioned into several waves, each of whose routed expert union fits in the pool.

For each layer, let $H$ be the current LRU resident set and $C = S \setminus H$ the nonresident members of $S$ (including any nonresident anchor experts). AcceptMoE removes a subset $D \subseteq C$ and routes the block through $S \setminus D$ under the same constrained top-$k$ rule as Eq. 2. Tokens whose natural experts were removed are rerouted to retained experts, which need not themselves be resident. Any such expert is loaded on demand when it first receives a token. At full residency $C = \varnothing$ and this step leaves $S$ unchanged.

The removal is bounded by the natural assignments that forming $S$ has already displaced. Let $v_e = \sum_t \mathbf{1}[e \in K_t]$ be the token assignment count under natural top-$k$ routing and $K = \bigcup_t K_t$. Restricting the layer to $S$ already displaces $a(S) = \sum_{e \in K \setminus S} v_e$ natural assignments, and we allow pruning to remove at most that many more natural assignments, which we call the removal allowance. Let $\pi$ order the experts in $C$ by increasing utility $u_e$, breaking ties by expert index. We remove the longest prefix that respects the removal allowance and the minimum-size constraint:

$$m^{\star} = \max\left\{m \in \{0, \ldots, |C|\} : \sum_{j=1}^{m} v_{\pi(j)} \le a(S),\ |S| - m \ge k\right\}, \qquad D^{\star} = \{\pi(1), \ldots, \pi(m^{\star})\}. \tag{7}$$

The final eligible expert set is $S' = S \setminus D^{\star}$. Pruning is governed solely by the removal allowance and the minimum-size constraint, without a tuned transfer-cost threshold.

### Design Properties and Overhead

At depth $d$, the expected number of committed tokens is $N_d\hat{p}_d$; choosing $\beta = 0.5$ with $N_d^{-1/2}$ in Eq. 3 makes the level’s aggregate token weight equal $\sqrt{N_d\hat{p}_d}$, tempering both depth decay and wide-level dominance. While the effective-rank term in Eq. 6 is mathematically the effective expert count of the residual demand distribution, taking $n_{\mathrm{er}}$ as the non-anchor budget is a tuning-free heuristic rather than an accuracy bound; likewise, $a(S)$ in Eq. 7 scales pruning with each block’s initial routing displacement as an adaptive proxy rather than a formal error guarantee. Because Eqs. 3–7 reuse the target router’s top-$k$ outputs and per-layer cache state, constructing the eligible set adds only $O(Tk + E \log E)$ scalar work per MoE layer, with no auxiliary predictor or extra model forward pass.

## Experiments

**Models and tasks.** We evaluate three target–draft model pairs: Qwen3-30B-A3B-Instruct-2507, Qwen3-Coder-30B-A3B-Instruct, and GPT-OSS-120B, each with its corresponding EAGLE-3 draft model. We generate one greedy completion for every example in the full evaluation sets of GSM8K (Cobbe et al. 2021) (flexible exact match), MATH500 (Lightman et al. 2024) (math_verify), HumanEval (Chen et al. 2021), and MBPP (Austin et al. 2021) (pass@1 for both code benchmarks). For GPT-OSS, we extract and score the final Harmony channel on all four benchmarks. We report full-residency accuracy and accuracy under residency-aware pruning with $X = 48$ slots per MoE layer. In offload accuracy evaluation, each layer’s LRU cache starts empty and persists across requests. To keep full-split scoring tractable without PCIe transfer stalls, Qwen tracks the same LRU cache state in HBM and GPT-OSS runs the packed slot cache with GPU-resident expert weights (16k-token cap), with full hardware and parity details in our code release.

**Baselines.** All speculative methods use the same EAGLE-3 draft tree with five draft steps, an EAGLE top-$k$ of 10, and 64 draft tokens, isolating verifier-side expert selection. The baselines are target-only autoregressive decoding (Vanilla AR), Standard SD with the target model’s native top-$k$ routing, and two fixed-budget verifier-side selectors at the same $B_0$: Count-$B$, which keeps the experts receiving the most natural top-$k$ votes in the block, and our MoE-Spec baseline (McDanel et al. 2026), which sums top-$k$-restricted router mass over the verification block and retains the top $B_0$ experts.

For each model–task pair, we compute the mean per-call AcceptMoE expert-set size on the first 100 evaluation prompts and round it to the nearest integer (half values rounded up). If the first and second 50-prompt halves disagree after rounding, we extend to the full split (two of the 12 pairs). Because $B_0$ is derived solely from unlabeled selector traces, it is fixed prior to evaluating any fixed-budget baseline. AcceptMoE-$B$ is our matched-budget variant, which uses the same commitment-weighted utility and root anchor as AcceptMoE but holds the expert-set size at $B_0$. At the same budget, MoE-Spec and AcceptMoE-$B$ directly compare expert-selection policies. Comparing AcceptMoE-$B$ with AcceptMoE contrasts fixed-budget and self-sizing selection, with $B_0$ matched to the rounded mean capacity selected by AcceptMoE. For each target–draft pair and draft tree, commitment probabilities are estimated once from 210 unlabeled training-split prompts (70 each from GSM8K, MATH, and MBPP) and held fixed across tasks ($\hat{p}_{1:5}$: (0.158, 0.056, 0.042, 0.038, 0.035) for Qwen3-Instruct, (0.151, 0.061, 0.043, 0.034, 0.028) for Qwen3-Coder, and (0.191, 0.083, 0.057, 0.044, 0.036) for GPT-OSS).

**Throughput measurement.** Full-residency throughput is measured at batch size one on one NVIDIA RTX PRO 6000 Blackwell using SGLang 0.5.12.post1 (Zheng et al. 2024), synchronous Spec V1, overlap scheduling disabled, and CUDA Graphs enabled. After one untimed warm-up request using evaluation example 50, we time examples 0–49 in fixed order, generating exactly 256 output tokens per prompt while ignoring EOS. We run three repetitions from fresh server instances, rotate the method order across repetitions, and sum output tokens and timed generation across the three repetitions to compute throughput for each model–task pair.

Physical expert-offloading throughput is measured for all three targets on one NVIDIA RTX 5090. At $X = 48$, all runs fit within its 32 GB memory. GPT-OSS has the largest expert-pool footprint and uses 28.60 GiB at peak. Each configuration uses batch size one, 20 frozen prompts, one untimed warm-up request, greedy decoding with EOS ignored, and exactly 256 generated tokens per prompt. We report the median of three fresh-server repetitions. The offload runtime uses SGLang 0.5.12.post1 with overlap scheduling and CUDA Graphs disabled because the physical slot cache requires eager execution. Non-expert target weights, the draft model, the KV cache, and the per-layer slot pools remain on the GPU. Qwen expert weights are stored in pinned host memory in BF16, whereas GPT-OSS expert weights retain their native packed-MXFP4 representation in pinned host memory. Load-time redirection ensures that the complete checkpoint expert stacks are never simultaneously loaded into GPU memory. Host-to-device (H2D) traffic and cache-hit statistics are collected in separate single-repetition instrumented runs over the same prompts and are excluded from throughput aggregation.

### Accuracy

Table 1 separates the two decisions a verifier-side selector makes. The *Fixed budget* regime holds the number of selected experts at $B_0$ and changes only the expert-selection policy. The *Self-sizing* regime lets AcceptMoE determine size per verification block.

Count-$B$ and MoE-Spec require the deployment to supply $B$. The pair-specific budget $B_0$ (23–34 experts) matches each fixed-budget baseline’s set size to AcceptMoE on the same workload rather than forcing one global $B$.

At this matched budget, expert membership still affects accuracy. Ranking by vote count reaches 82.72% on average and MoE-Spec reaches 88.15%, compared with 90.60% for AcceptMoE-$B$. Aggregate router mass gives every draft node equal weight even though at most one root-to-leaf path is accepted, so demand from discarded branches can displace experts used by committed tokens. Anchoring the depth-0 root and weighting demand by commitment probability protect committed tokens from such displacement. Because cardinality is fixed, the 2.45-point gain over MoE-Spec reflects the membership rule rather than the number of selected experts. The two selectors also have similar acceptance behavior. Across the 12 pairs, $\tau$ differs between AcceptMoE and MoE-Spec by at most 0.16 tokens (median absolute difference 0.03, signed median within 0.01), confirming that the accuracy gap is not driven by changes in accepted length.

With self-sizing, AcceptMoE determines expert membership and cardinality per block. Its mean accuracy over the 12 pairs is 0.27 points below Standard SD, with a mean absolute per-pair difference of 0.43 points and a maximum of 1.22 points. Compared with self-sizing, fixing the size at $B_0$ yields a mean absolute per-pair difference of 0.74 points and a maximum of 2.44 points. Self-sizing thus matches the mean accuracy of the workload-matched fixed budget (90.63% vs. 90.60%) without profiling $B_0$ in advance.

Under expert offloading, AcceptMoE uses an expert pool of $X = 48$ slots per MoE layer and modifies expert eligibility according to the current expert-cache state. To measure the accuracy effect of this cache-aware optimization, we compare it with the same selector with residency-aware pruning disabled on the same offload stack (90.53% mean). Enabling pruning changes mean accuracy by −0.28 points across the eight Qwen pairs and −0.27 points across the four GPT-OSS pairs, with per-pair changes from −1.83 to +1.22 points (−0.27 points overall).

| Method | GSM8K Inst. | GSM8K Coder | GSM8K OSS | MATH500 Inst. | MATH500 Coder | MATH500 OSS | HumanEval Inst. | HumanEval Coder | HumanEval OSS | MBPP Inst. | MBPP Coder | MBPP OSS | Acc. | vs. AR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Expert budget $B_0$ | 34 | 28 | 24 | 32 | 26 | 23 | 31 | 33 | 25 | 30 | 33 | 24 | – | – |
| $\tau$, Standard SD | 4.04 | 3.52 | 4.73 | 4.62 | 4.06 | 5.04 | 3.82 | 4.77 | 4.32 | 4.36 | 4.80 | 4.58 | – | – |
| $\tau$, MoE-Spec | 3.96 | 3.52 | 4.84 | 4.66 | 3.94 | 5.06 | 3.86 | 4.77 | 4.31 | 4.24 | 4.84 | 4.56 | – | – |
| $\tau$, AcceptMoE | 3.97 | 3.55 | 4.75 | 4.66 | 4.07 | 5.04 | 3.81 | 4.74 | 4.34 | 4.40 | 4.82 | 4.55 | – | – |
| **Natural routing** | | | | | | | | | | | | | | |
| Vanilla AR | **95.98** | 94.24 | 90.45 | 95.80 | **88.00** | 93.20 | **93.29** | **93.29** | **94.51** | 78.60 | 78.60 | **96.20** | **91.01** | – |
| Standard SD | 95.53 | 93.93 | 91.43 | 95.60 | 87.40 | 93.80 | **93.29** | **93.29** | 92.68 | 79.60 | **78.80** | 95.40 | 90.90 | −0.1% |
| **Fixed budget $B_0$** | | | | | | | | | | | | | | |
| Count-$B$ | 90.98 | 91.51 | 90.90 | 94.80 | 82.00 | 93.00 | 76.83 | 63.41 | 90.24 | 67.20 | 61.20 | 90.60 | 82.72 | −9.1% |
| MoE-Spec | 94.77 | 92.72 | **91.89** | 96.00 | 84.60 | **94.00** | 89.63 | 80.49 | 91.46 | 76.40 | 71.40 | 94.40 | 88.15 | −3.1% |
| AcceptMoE-$B$ | **95.98** | 94.16 | 91.05 | **97.00** | 87.00 | **94.00** | 89.63 | 92.68 | **94.51** | **80.00** | 76.60 | 94.60 | 90.60 | −0.5% |
| **Self-sizing expert set** | | | | | | | | | | | | | | |
| AcceptMoE | 95.53 | **94.47** | 91.28 | 96.00 | 86.80 | 93.80 | 92.07 | 92.68 | 92.68 | 79.40 | 78.20 | 94.60 | 90.63 | −0.4% |
| AcceptMoE (Offload) | 95.38 | 93.78 | 91.28 | 95.60 | 87.40 | 93.80 | 93.29 | 93.29 | 90.24 | 79.00 | 76.60 | 93.40 | 90.26 | – |

Table 1: Task accuracy (%) for Qwen3-Instruct (Inst.), Qwen3-Coder (Coder), and GPT-OSS-120B (OSS). $B_0$ is the rounded mean number of experts selected by AcceptMoE on each model–task pair and is supplied to the fixed-budget methods. $\tau$ is the mean accepted length per target pass from the fixed-length full-residency throughput runs. Bold marks the best result per column among the six full-residency rows. The final Acc. column is the unweighted mean over the 12 pairs, and vs. AR is its relative change from Vanilla AR.

Figure 2: End-to-end throughput with all expert weights resident in GPU memory (one RTX PRO 6000 Blackwell).

### End-to-End Throughput

Figure 2 reports end-to-end throughput. AcceptMoE outperforms Standard SD on all 12 model–task pairs, with a mean speedup of 1.290× and a per-pair range of 1.217–1.339×. Both AcceptMoE and Standard SD achieve a mean accepted length of 4.39 tokens, differing by at most 0.07 tokens on any pair. Because accepted length is unchanged, the speedup stems directly from smaller eligible sets reducing per-pass MoE compute and weight traffic. Combining output tokens and timed generation across the four tasks for each model gives per-model speedups of 1.249–1.318×. The gain is smaller on GPT-OSS, which activates fewer experts per token ($k = 4$ vs. $k = 8$) and thus forms a smaller natural expert union.

Figure 3: End-to-end throughput under physical expert offloading (one RTX 5090, $X = 48$ slots per MoE layer).

Expert offloading exposes the cost of the verifier-side expert union. Under natural routing, each verification pass can touch experts scattered across the entire draft tree, lowering cache reuse and inflating H2D transfers enough to outweigh parallel verification. In the instrumented runs, Standard SD spends 65%–78% of wall time on average per model in host-side expert-fetch stalls and is slower than Vanilla AR on seven of the eight Qwen pairs. AcceptMoE restricts the eligible expert union for each verification block, cutting this per-model fetch-stall share to 27%–35%. It outperforms both Standard SD and Vanilla AR on all 12 model–task pairs with a mean speedup of 2.06× over Standard SD. Figure 3 reports the throughput results, and Figure 4(a) reports the stall shares. Standard SD remains faster than Vanilla AR on all four GPT-OSS pairs because GPT-OSS’s packed-MXFP4 weights, fewer MoE layers (36 vs. 48), and sparser routing ($k = 4$ vs. $k = 8$) roughly halve per-token transfer volume relative to Qwen3.

Figure 4: Offload mechanism and ablations: (a) fetch-stall share of wall time; (b) fixed-budget accuracy sweep (stars mark self-sized mean set size); (c) expert-weight traffic and (d) cache hit rate without and with residency-aware pruning.

| Method | H2D (MiB/tok) ↓ Inst. | H2D (MiB/tok) ↓ Coder | H2D (MiB/tok) ↓ OSS | Hit rate (%) ↑ Inst. | Hit rate (%) ↑ Coder | Hit rate (%) ↑ OSS |
|---|---|---|---|---|---|---|
| Vanilla AR | 888 | 721 | 438 | 81.0 | 83.5 | 81.0 |
| Standard SD | 2394 | 2025 | 1243 | 73.0 | 74.4 | 74.3 |
| AcceptMoE | **633** | **464** | **298** | **83.8** | **87.0** | **88.5** |
| ∆ | −73.6% | −77.1% | −76.0% | +10.8 | +12.6 | +14.2 |

Table 2: Expert-weight traffic and cache behavior under offloading. For each model, H2D (host-to-device MiB per output token) and hit rate are computed from summed counters across four tasks; ∆ gives AcceptMoE’s percentage change in H2D and percentage-point change in hit rate relative to Standard SD. Qwen uses BF16 and GPT-OSS packed MXFP4, so byte counts are not comparable across targets.

Table 2 quantifies this mechanism. Standard SD transfers more expert-weight data than Vanilla AR on all three targets and has a lower cache hit rate. Compared with Standard SD, AcceptMoE reduces expert-weight traffic per output token by 73.6%–77.1% and raises the expert-cache hit rate by 10.8–14.2 percentage points.

### Ablation Study

In this section, we ablate two components of AcceptMoE: self-sizing and residency-aware pruning.

**Self-sizing versus measured fixed budgets.** The fixed-budget sweep in Figure 4(b) evaluates five model–task pairs while holding the membership rule fixed. Across these sweeps, self-sizing stays within 0.97 percentage points on average (at most 1.83 points) of each curve’s best fixed budget, whereas the smallest displayed budgets drop by 23.2–92.1 points. Fixed budgets also need not transfer across targets: on HumanEval, $B = 25$ is optimal for GPT-OSS-120B but falls 9.1 points below Qwen3-Coder’s best fixed budget.

**Residency-aware pruning.** To isolate residency awareness, we compare AcceptMoE against the unpruned self-sized selector (Figure 4(c,d)). Enabling pruning reduces expert-weight traffic by 38.6%–48.6%, raises cache hit rate by 6.9–8.2 percentage points, and improves per-model pooled throughput by 4.6%–15.1% (with two Qwen3-Coder pairs slower with pruning enabled), delivering its largest traffic reduction and speedup on GPT-OSS. Mean accuracy changes by −0.27 points across the 12 pairs (−1.83 to +1.22 per pair).

## Conclusion

We presented AcceptMoE, a verifier-side expert selector for speculative decoding with MoE targets. AcceptMoE combines target-router scores with offline commitment probabilities to self-size the eligible expert set per verification block, and under partial residency prunes low-demand nonresident experts without a learned expert predictor. Across three targets and four tasks, full-residency AcceptMoE stays within 0.27 percentage points of Standard SD, while residency-aware pruning shifts mean accuracy by −0.27 points relative to the unpruned selector. Compared with Standard SD, AcceptMoE achieves 1.290× throughput with all experts resident and 2.06× under physical offloading, reducing host-to-device traffic by 73.6%–77.1%. Future work includes composing AcceptMoE with asynchronous expert prefetching and draft-side tree pruning, which target transfer overlap and draft-tree size respectively.

## Acknowledgments

The support of the UK EPSRC (Grants EP/W03221X/1, EP/V028251/1, EP/S030069/1, EP/X036006/1), UKRI (Grant 256), Altera, and AMD is gratefully acknowledged.

## References

- Aghdam, M. A.; Jin, H.; and Wu, Y. 2024. DA-MoE: Towards Dynamic Expert Allocation for Mixture-of-Experts Models. arXiv:2409.06669.
- Austin, J.; Odena, A.; Nye, M.; Bosma, M.; Michalewski, H.; Dohan, D.; Jiang, E.; Cai, C.; Terry, M.; Le, Q.; and Sutton, C. 2021. Program Synthesis with Large Language Models. arXiv:2108.07732.
- Cai, T.; Li, Y.; Geng, Z.; Peng, H.; Lee, J. D.; Chen, D.; and Dao, T. 2024. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. arXiv:2401.10774.
- Chen, H. M.; Luk, W.; Yiu, K. F. C.; Li, R.; Mishchenko, K.; Venieris, S. I.; and Fan, H. 2025. Hardware-Aware Parallel Prompt Decoding for Memory-Efficient Acceleration of LLM Inference. arXiv:2405.18628.
- Chen, H. M.; Mo, Z.; Lee, R.; Wang, Q.; Li, D.; Hu, S. X.; Luk, W.; Hospedales, T.; and Fan, H. 2026a. Dynamic Expert Sharing: Decoupling Memory from Parallelism in Mixture-of-Experts Diffusion LLMs. arXiv:2602.00879.
- Chen, L.; Wen, Z.; Wu, T.; Wu, C.; Zhai, E.; Chen, X.; and Zhang, X. 2026b. SP-MoE: Speculative Decoding and Prefetching for Accelerating MoE-based Model Inference. arXiv:2510.10302.
- Chen, M.; Tworek, J.; Jun, H.; Yuan, Q.; Pinto, H. P. D. O.; Kaplan, J.; Edwards, H.; Burda, Y.; Joseph, N.; Brockman, G.; et al. 2021. Evaluating Large Language Models Trained on Code. arXiv:2107.03374.
- Chen, T.; Huang, S.; Xie, Y.; Jiao, B.; Jiang, D.; Zhou, H.; Li, J.; and Wei, F. 2022. Task-Specific Expert Pruning for Sparse Mixture-of-Experts. arXiv:2206.00277.
- Cobbe, K.; Kosaraju, V.; Bavarian, M.; Chen, M.; Jun, H.; Kaiser, L.; Plappert, M.; Tworek, J.; Hilton, J.; Nakano, R.; Hesse, C.; and Schulman, J. 2021. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168.
- Dai, D.; Deng, C.; Zhao, C.; Xu, R.; Gao, H.; Chen, D.; Li, J.; Zeng, W.; Yu, X.; Wu, Y.; et al. 2024. DeepSeekMoE: Towards ultimate expert specialization in mixture-of-experts language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 1280–1297.
- Guo, D.; Yang, D.; Zhang, H.; Song, J.; Wang, P.; Zhu, Q.; Xu, R.; Zhang, R.; Ma, S.; Bi, X.; et al. 2025. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. *Nature*, 645(8081): 633–638.
- Huang, W.; Liao, Y.; Liu, J.; He, R.; Tan, H.; Zhang, S.; Li, H.; Liu, S.; and Qi, X. 2025a. Mixture compressor for mixture-of-experts LLMs gains more. In *International Conference on Learning Representations*, 68628–68648.
- Huang, Y.; Wang, Z.; Yuan, Z.; Ding, Y.; Gong, R.; Guo, J.; Liu, X.; and Zhang, J. 2026. MoDES: Accelerating Mixture-of-Experts Multimodal Large Language Models via Dynamic Expert Skipping. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 30205–30215.
- Huang, Z.; Zhu, L.; Zhan, Z.; Hu, T.; Mao, W.; Yu, X.; Liu, Y.; and Zhang, T. 2025b. MoESD: Unveil Speculative Decoding’s Potential for Accelerating Sparse MoE. *Advances in Neural Information Processing Systems*, 38: 125276–125311.
- Jiang, A. Q.; Sablayrolles, A.; Roux, A.; Mensch, A.; Savary, B.; Bamford, C.; Chaplot, D. S.; Casas, D. d. l.; Hanna, E. B.; Bressand, F.; et al. 2024. Mixtral of Experts. arXiv:2401.04088.
- Leviathan, Y.; Kalman, M.; and Matias, Y. 2023. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, 19274–19286. PMLR.
- Li, Y.; Wei, F.; Zhang, C.; and Zhang, H. 2024a. EAGLE-2: Faster inference of language models with dynamic draft trees. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 7421–7432.
- Li, Y.; Wei, F.; Zhang, C.; and Zhang, H. 2024b. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. In *Proceedings of the 41st International Conference on Machine Learning*, 28935–28948. PMLR.
- Li, Y.; Wei, F.; Zhang, C.; and Zhang, H. 2025. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. In *Advances in Neural Information Processing Systems*, volume 38, 136737–136756.
- Lightman, H.; Kosaraju, V.; Burda, Y.; Edwards, H.; Baker, B.; Lee, T.; Leike, J.; Schulman, J.; Sutskever, I.; and Cobbe, K. 2024. Let’s verify step by step. In *International Conference on Learning Representations*, 39578–39601.
- Lu, X.; Liu, Q.; Xu, Y.; Zhou, A.; Huang, S.; Zhang, B.; Yan, J.; and Li, H. 2024. Not all experts are equal: Efficient expert pruning and skipping for mixture-of-experts large language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 6159–6172.
- McDanel, B.; Li, S.; Surineni, S.; and Khaitan, H. 2026. MoE-Spec: Expert Budgeting for Efficient Speculative Decoding. arXiv:2602.16052.
- Oncescu, C.-A.; Wu, Q.; Chung, W. T.; Wu, R.; Gopal, B.; Wang, J.; Dao, T.; and Athiwaratkun, B. 2025. Opportunistic Expert Activation: Batch-Aware Expert Routing for Faster Decode Without Retraining. arXiv:2511.02237.
- OpenAI. 2025. gpt-oss-120b & gpt-oss-20b Model Card. arXiv:2508.10925.
- Pan, L.; Tao, Z.; Wang, X.; Zhao, Z.; Wang, M.; and Zhang, Y. 2026. Making every verified token count: Adaptive verification for MoE speculative decoding. In *Findings of the Association for Computational Linguistics: EMNLP 2026*, 8025–8040.
- Roy, O.; and Vetterli, M. 2007. The Effective Rank: A Measure of Effective Dimensionality. In *Proceedings of the 15th European Signal Processing Conference (EUSIPCO)*, 606–610.
- Saxena, A.; Tsai, P.-A.; Taneja, H.; Jaleel, A.; and Qureshi, M. 2025. Utility-Driven Speculative Decoding for Mixture-of-Experts. arXiv:2506.20675.
- Stern, M.; Shazeer, N.; and Uszkoreit, J. 2018. Blockwise parallel decoding for deep autoregressive models. *Advances in Neural Information Processing Systems*, 31.
- Vankov, D.; Ivkin, N.; Ulrich, K.; Song, X.; Khetan, A.; and Karypis, G. 2026. XShare: Collaborative in-Batch Expert Sharing for Faster MoE Inference. arXiv:2602.07265.
- Wang, W.; Hou, X.; Xia, X.; Wang, X.; Zhang, M.; Tang, P.; Liu, J.; and Li, C. 2026. Specter: Fast MoE Inference via Quantization-Enabled Multi-Step Speculative Offloading. arXiv:2511.14102.
- Xie, J.; Liu, R.; Huang, H.; Ling, Y.; Dai, H.; Zheng, Y.; and Hu, W. 2026. Less Experts, Faster Decoding: Cost-Aware Speculative Decoding for Mixture-of-Experts. arXiv:2607.12696.
- Yang, A.; Li, A.; Yang, B.; Zhang, B.; Hui, B.; Zheng, B.; Yu, B.; Gao, C.; Huang, C.; Lv, C.; et al. 2025. Qwen3 Technical Report. arXiv:2505.09388.
- Zhang, Z.; Liu, X.; Cheng, H.; Xu, C.; and Gao, J. 2025. Diversifying the expert knowledge for task-agnostic pruning in sparse mixture-of-experts. In *Findings of the Association for Computational Linguistics: ACL 2025*, 86–102.
- Zheng, L.; Yin, L.; Xie, Z.; Sun, C.; Huang, J.; Yu, C. H.; Cao, S.; Kozyrakis, C.; Stoica, I.; Gonzalez, J. E.; et al. 2024. SGLang: Efficient execution of structured language model programs. *Advances in Neural Information Processing Systems*, 37: 62557–62583.
