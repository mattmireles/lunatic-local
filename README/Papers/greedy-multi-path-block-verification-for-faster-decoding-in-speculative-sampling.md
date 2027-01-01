# Greedy Multi-Path Block Verification for Faster Decoding in Speculative Sampling

> **Paper metadata**
>
> - **Authors:** Rahul Thomas, David Hidary, Arka Pal
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-02-18; revision 2026-10-03
> - **Identifier:** arXiv:2602.16961v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2602.16961v2)
> - **Ingest source:** `README/Papers/pdfs/greedy-multi-path-block-verification-for-faster-decoding-in-speculative-sampling.pdf` ([PDF](https://arxiv.org/pdf/2602.16961))
> - **Source SHA-256:** `cecd7c3c80f01e045541a699d0082824a197905a2692504ca49319ac80479be1`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Block Verification Accelerates Speculative Decoding](./block-verification-accelerates-speculative-decoding.md) — Compare block and path acceptance rules, including the corrected hierarchical test.
- [SpecTr-GBV: Multi-Draft Block Verification Accelerating Speculative Decoding](./spectr-gbv-multi-draft-block-verification-accelerating-speculative-decoding.md) — Compare block and path acceptance rules, including the corrected hierarchical test.
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](./break-the-sequential-dependency-of-llm-inference-using-lookahead-decoding.md) — cited in references (arXiv:2402.02057)
- **Papers:** [REST: Retrieval-Based Speculative Decoding](./rest-retrieval-based-speculative-decoding.md) — cited in references (arXiv:2311.08252)
- **Papers:** [Towards Optimal Multi-draft Speculative Decoding](./towards-optimal-multi-draft-speculative-decoding.md) — cited in references (arXiv:2502.18779)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)
- **Papers:** [Traversal Verification for Speculative Tree Decoding](./traversal-verification-for-speculative-tree-decoding.md) — cited in references (arXiv:2505.12398)
- **Papers:** [QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding](./quotaaccept-exact-and-optimal-sequential-verification-for-multi-candidate.md) — cites this paper (arXiv:2602.16961)

---

# Greedy Multi-Path Block Verification for Faster Decoding in Speculative Sampling

**Rahul Thomas**<sup>1 2</sup> **David Hidary**<sup>2</sup> **Arka Pal**<sup>1</sup>

## Abstract

The goal of $L$-step speculative decoding is to accelerate autoregressive decoding of a target model by using a cheaper draft model to generate a candidate path of $L$ tokens. Based on a verification algorithm involving target and draft model probabilities, a prefix of the candidate sequence is accepted, and an additional correction token is sampled from a residual distribution to ensure that the final output adheres to the target distribution. While standard speculative decoding uses a verification algorithm which is independent at each token on the path, a recent extension called block verification uses a joint condition involving all sampled on-path probabilities. Block verification (BV) was shown to be optimal over all verification algorithms which use only on-path probabilities, improving on standard speculative decoding. In this work, we first show that block verification is optimal even over verification algorithms that use off-path probabilities, by constructing an information-agnostic linear program (LP). Further, we can extend our LP to the setting where the draft model samples multiple candidate paths, and use it to construct a natural class of multi-path block verification generalizations. While computing the optimal algorithm in this class is not tractable, by considering a stricter class of greedy algorithms, we can formulate an efficient method called greedy multi-path block verification (GBV). Empirically, GBV can improve block efficiency by over 30% and reduce decoding walltimes by over 15% relative to BV. On Llama-3 70B, GBV can improve the end-to-end decoding throughput over SOTA multi-path verification methods by more than 15%.

<sup>1</sup>Ritual <sup>2</sup>Columbia University. Correspondence to: Rahul Thomas <rahulkrishnathomas@gmail.com>.

*Preprint. October 6, 2026.*

## 1. Introduction

Large language models (LLMs) achieve strong results across code, language, and reasoning (Zhu et al., 2024; Kasneci et al., 2023; Thirunavukarasu et al., 2023). Most LLM families, such as Qwen (Bai et al., 2023), GPT (Radford et al., 2018; 2019; Brown et al., 2020; OpenAI, 2023), and Llama (Touvron et al., 2023b;a) employ autoregressive decoding. When inference is performed with these transformer-based architectures on GPUs, end-to-end latency is dominated by memory bandwidth rather than compute (Fu et al., 2024).

Speculative sampling (Chen et al., 2023; Leviathan et al., 2023) aims to reduce such punitive costs when sampling from a large *target model*. This procedure autoregressively decodes a candidate sequence from a cheaper *draft model*, performs a target model forward pass over the candidate sequence to obtain target distribution values, and then alters the sequence through a randomized *verification algorithm* so that the resulting output matches the target model distribution. As inference is bandwidth-bound, the target forward pass over the candidate sequence has negligible overhead over a standard forward pass. Thus, speculative sampling decodes multiple tokens per target model call and speeds up inference without impacting downstream performance.

In **standard speculative sampling**, the draft model proposes a length $L$ draft block, and the verification algorithm independently accepts or rejects each token based on target and draft model distributions values along the bock. The longest prefix with no rejections is chosen, and an additional token is sampled from a residual distribution, ensuring that at least one token is always generated. While this procedure significantly improves decoding efficiency, it suffers when early tokens have low acceptance. If the first token is almost always rejected due to a poor draft suggestion, then even if subsequent tokens are always accepted, there is no speedup.

To overcome this early-token bottleneck, recent work on **block verification (BV)** (Sun et al., 2024b) replaces independent token-wise verification with independent prefix-wise verification, and selects the longest accepted prefix. An additional token is still sampled, but the residual distribution is altered to ensure the output still matches the target distribution. This ensures that more tokens can be accepted when earlier tokens are likely to be rejected. Block verification is empirically 5-8% faster than standard speculative sampling. In fact, it is provably optimal over all verification algorithms that only use target and draft probability distributions along the draft block, including standard speculative sampling.

In this paper, we frame the optimal verification algorithm as a solution to a linear program (LP), and extend the LP to the setting of *multiple* i.i.d. generated draft sequences. Our contributions are as follows.

- **Single-Path Information-Agnostic LP.** We develop an LP that encodes feasible speedups from verification algorithms that must still return a candidate sequence prefix and an additional token, but are now given access to the *full joint* target and draft distributions, not just on-path values. We show that block verification is still optimal in this setting. That is, the prefix output requirement is the bottleneck to improving optimal decoding efficiency, not off-path information access.

- **Multi-Path Information-Agnostic LP.** We extend the single-path LP to the setting where the draft model i.i.d. samples $K > 1$ candidate sequences, considering verification algorithms which return a prefix of one of the paths and an additional token. Unlike the $K = 1$ setting, we find that knowledge of off-path target and draft distributions can improve decoding efficiency. We show that the optimal verification algorithm in this setting is to probabilistically select one of the $K$ paths, and then run block verification on that single path with a skewed draft distribution.

- **Greedy Approximation Schemes.** The optimal solution to the multi-path LP involves an infeasible nonlinear optimization problem over the joint target and draft distributions. Thus, we explore a class of greedy approximations: algorithms which globally rank all possible candidate sequences, select the highest-ranking of the $K$ paths, and run block verification on that path. We show that these can be viewed as outputs of a greedy polymatroid algorithm in the multi-path LP.

- **Greedy Multi-Path Block Verification (GBV).** Many greedy approximation schemes require the full joint target and draft distributions. However, when the global ranking is tree-based, only on-path values are required. We devise a simple tree-based rule that results in wallclock speedups of over 15% relative to BV, and provide theoretical justification for this rule.

## 2. Background

We first review standard speculative sampling and its extensions. We start with the case where only one draft block is generated, and then cover multi-path extensions.

### 2.1. Single-Path

Denote the target model by $M_p$, and the draft model by $M_q$, which are assumed to share a common vocabulary $V$. We use the sequence notation $a_{1:k} = (a_1, \ldots, a_k)$ for tokens $a_1, \ldots, a_k \in V$ and the inclusive slicing notation $a_{i:j} = (a_i, \ldots, a_j)$, with the empty sequence convention $a_{i,j} = \emptyset$ for $j < i$. Given a context $c$, the target and draft models induce next-token distribution $p(\cdot|c)$ and $q(\cdot|c)$, respectively. In autoregressive sampling, these further induce next-$k$-token distributions through conditional factorization:

$$q_k(a_{1:k}|c) = \prod_{i=1}^{k} q(a_i|c, a_{1:i-1}), \tag{1}$$

$$p_k(a_{1:k}|c) = \prod_{i=1}^{k} p(a_i|c, a_{1:i-1}). \tag{2}$$

In $L$-step speculative sampling, we autoregressively sample a draft block of $L$ tokens from the draft distribution $q_L$ and call the target model $M_p$ on this block *once*, to obtain target and draft next-token probabilities along the block. Through a randomized rule called the **verification algorithm**, we accept the first $\tau \in \{0, \ldots, L\}$ of these $L$ tokens and sample an additional correction token, such that this output matches the true target distribution. The **block efficiency** $\mathbb{E}[\tau + 1]$ is the average number of decoded tokens per $M_p$ call; in the special case where the target and draft distributions are identical, it achieves its maximum value of $L + 1$. When a cheap draft model is used and $L$ is not too large, block efficiency is an accurate indicator of walltime speedup.

**Speculative sampling.** The original schemes of Chen et al. (2023); Leviathan et al. (2023) first generate a draft block $a_{1:L} \sim q_L(\cdot|c)$. They *independently* accept each token $a_i$ with probability $\min(1, p(a_i|a_{1:i-1})/q(a_i|a_{1:i-1}))$, and $\tau$ is the maximum value such that $a_{1:\tau}$ consists of only accepted tokens. Essentially, they choose the longest prefix of acceptances. Finally, they sample an additional correction token $y \sim p_{\text{res}}^{\text{token}}(\cdot|c, a_{1:i})$ from a residual distribution,

$$p_{\text{res}}^{\text{token}}(\cdot|c, a_{1:i}) \propto \max\{p(\cdot|c, a_{1:i}) - q(\cdot|c, a_{1:i}), 0\}, \tag{3}$$

as long as $\tau < L$. If $\tau = L$, they just sample $y \sim p(\cdot|c, a_{1:L})$ directly from the target. This ensures that the final output $(a_{1:\tau}, y)$ matches the target distribution.

**Draft extensions.** Some recent works have improved upon block efficiency in speculative sampling by altering the drafting phase, through retrieval or cascading (He et al., 2023; Chen et al., 2024), hierarchical drafting (Sun et al., 2024a), distillation (Zhou et al., 2023; Liu et al., 2023), layer skipping (Zhang et al., 2023; Elhoushi et al., 2024), or multi-token heads (Gloeckle et al., 2024; Samragh et al., 2025)). We instead focus on methods which improve block efficiency by altering the verification algorithm, and these can be integrated with the above works for further gains.

**Tree verification.** Monte Carlo tree verification from Hu & Huang (2024) provably improves the block efficiency of standard speculative sampling. While the underlying tree structure might suggest this is a multi-path method, we emphasize that it is a single-path algorithm: Section 5 in Hu & Huang (2024) specifies a linear chain of draft tokens. This means it is provably worse than block verification: see the third paragraph of Section 7 in Sun et al. (2024b).

**Block verification (BV).** To improve block efficiency in the verification stage, Sun et al. (2024b) relax the token-independence assumption for acceptance in standard speculative sampling. They sample the draft block $a_{1:L} \sim q_L(\cdot|c)$, and define on-path weights $w$ from $w(\emptyset|c) = 1$:

$$w(a_{1:i}|c) = \min\left\{1, \frac{w(a_{1:i-1}|c)p(a_i|a_{1:i-1})}{q(a_i|a_{1:i-1})}\right\}. \tag{4}$$

They independently accept each prefix $a_{1:i}$ with probability

$$r(a_{1:i}|c) = \sum_{x \in V} \max\{p(x|c, a_{1:i}) - q(x|c, a_{1:i}), 0\}, \tag{5}$$

$$h^{\text{block}}(a_{1:i}|c) = \frac{r(a_{1:i}|c)}{1 - w(a_{1:i}|c) + r(a_{1:i}|c)}, \tag{6}$$

for $i < L$, and $a_{1:L}$ with probability $w(a_{1:L}|c)$. They select the longest accepted prefix, of length $\tau$, and sample a correction token $y \sim p_{\text{res}}^{\text{block}}(\cdot|c, a_{1:i})$, a weighted version of $p_{\text{res}}^{\text{token}}$ proportional to the following vector,

$$\max\{w(a_{1:i}|c)p(\cdot|c, a_{1:i}) - q(\cdot|c, a_{1:i}), 0\}, \tag{7}$$

if $\tau < L$. If $\tau = L$, they sample $y \sim p(\cdot|c, a_{1:L})$. Like in speculative sampling, the output $(a_{1:\tau}, y)$ follows the target distribution. Sun et al. (2024b) prove that block verification achieves the highest block efficiency among any verification algorithm that only takes in on-path distribution values.

### 2.2. Multi-Path

There are also recent lines of work that extend $L$-step speculative sampling to the *multi-path* setting (Sun et al., 2023; Spector & Re, 2023; Cai et al., 2024; Li et al., 2024). In this setting, $K > 1$ length-$L$ draft blocks are sampled from $q_L$. The target model $M_p$ is again called *once* on all draft blocks in parallel, to obtain target and draft next-token probabilities along all $K$ paths. Then, using a **multi-path verification algorithm**, a prefix of one of the blocks is accepted, and an additional correction token from a residual distribution is sampled in order to match the target distribution. Block efficiency is defined in the same way as previously. For moderate $K$ and $L$, leveraging GPU parallelization, there is generally little overhead in performing the batched forward pass across $K$ sequences, relative to a forward pass on one sequence (Agrawal et al., 2024; Dao et al., 2022).

We use the concept of a **draft tree** to enumerate all distinct prefixes among the $K$ sampled paths. We will compare our methods against two categories of multi-path verification algorithms which select a node from the draft tree, i.e. a prefix of one of the blocks, in different ways.

**OTLP-based algorithms.** These perform a top-down traversal of the draft tree. At each step, they compute a feasible solution of an optimal transport linear program (OTLP) to determine the next token and progress to a child node, terminating when they land off the draft tree. SpecTr (Sun et al., 2023), NSS (Miao et al., 2024), and SpecInfer (Miao et al., 2024) are key examples, and recent theoretical OTLP solvers (Khisti et al., 2025; Hu et al., 2025) further improve block efficiency.

**Traversal verification.** To the best of our knowledge, traversal verification in Weng et al. (2025) is the only multi-path algorithm that traverses the draft tree from the bottom-up. Like our algorithm in Section 5, this reduces to BV in the single-path $K = 1$ case. In our experiments, traversal verification and our methods outperform OTLP-based methods, but are each effective in different $(p, q)$ regimes.

## 3. Single-Path Information-Agnostic LP

We first formally define the class of single-path verification algorithms. We denote $V_{\le k} = V_0 \cup V_1 \cup \ldots \cup V_k$, where $V_k$ is the set of length-$k$ sequences of tokens in $V$, and thus $V_{\le k}$ is the set of sequences of length $\le k$. We use $L$ to denote the draft block length. For the remainder of the paper, we use notation from Section 2, omitting the context $c$ and subscripts on $p, q$ when they are clear.

**Definition 3.1** (Single-path draft verification algorithm). A **single-path verification algorithm** $\Phi$ takes in a sampled draft block $X_{1:L} \sim q_L(\cdot)$, and the full $L$-step target and draft distributions $p_L$ and $q_L$, and returns a nonempty sequence in $V_{\le L+1}$. It is **valid** under:

- **Prefix-matching:** the algorithm returns a (possibly empty) prefix $X_{1:\tau}$ of the draft block followed by an additional correction token $Y$, for some $\tau \in \{0, \ldots, L\}$.

- **Target-matching:** for any context $c$, any draft and target models $M_p$ and $M_q$, and any block length $L$, when we generate $L - \tau$ additional tokens $Z \sim p_{L-\tau}(\cdot|X_{1:\tau}, Y)$, we have $(X_{1:\tau}, Y, Z) \sim_p p_{L+1}(\cdot)$, where $\sim_p$ denotes equality of distributions.

If we also require that $\Phi$ can only take in the *on-path* target and draft distributions $p(\cdot|X_{1:i}), q(\cdot|X_{1:i})$ for $i \in \{0, \ldots, L\}$, then it is called **information-restricted**.

Target-matching means that sampling from $M_p$ autoregressively after verification, until a total of $L + 1$ tokens are generated, gives the same result as just sampling $L + 1$ tokens from $M_p$ autoregressively without verification. This guarantees that running the verification algorithm and appending its output to the context iteratively maintains the target distribution, even as $\tau$ varies: see Lemma 2 in Appendix B of Sun et al. (2024b) for a formal proof.

Prefix-matching forces the verification output to only deviate from the draft block at its last token. This is a strict modeling requirement, not a technical convenience. To bypass prefix-matching while maintaining the target distribution, one must access the next-token target distribution $p(\cdot|c)$ for contexts $c$ outside the draft tree. This is not possible without performing another $M_p$ forward pass, which would defeat the goal of speculative decoding: generating multiple tokens in one target call.

Importantly, our definition is *less strict* than in Sun et al. (2024b), because they only consider the class of valid single-path *information-restricted* verification algorithms, and prove that block verification is optimal in this class. Surprisingly, we find that block verification is optimal in the class of *all* valid single-path verification algorithms. To prove this, we first define node budgets, which represent how much mass a verification algorithm has allocated along a path relative to the target distribution.

**Definition 3.2.** For any single-path verification algorithm $\Phi$, we define **node budgets** for $a_{1:i} \in V_{\le L+1}$:

$$D_\Phi(a_{1:i}) = 1 - \sum_{j=1}^{i} \frac{P(X_{1:\tau} = a_{1:j-1}, Y = a_j)}{p(a_{1:j})}. \tag{8}$$

This can be represented by a function $D_\Phi : V_{\le L+1} \to \mathbb{R}$.

Using node budget variables, we define the **single-path information-agnostic LP** in Theorem 3.3, which describes what values of $D_\Phi$ a valid single-path verification algorithm $\Phi$ can induce. Here, the chain of $D_\Phi$ inequalities along paths encode the target-matching constraint, and the pointwise upper bounds on $D_\Phi p$ encode prefix-matching. We defer the proof to Section B, as the special case $K = 1$ of the multi-path LP in Theorem 4.3, which we prove in Section A.

**Theorem 3.3.** *A single-path verification algorithm* $\Phi$ *is valid if and only if the node budgets* $D_\Phi : V_{\le L+1} \to \mathbb{R}$ *are* feasible *in the following LP:*

$$\begin{aligned}
&\max \sum_{a_{1:i} \in V_{\le L}} D_\Phi(a_{1:i}) p(a_{1:i}) && (9)\\
&\text{s.t. } 1 = D_\Phi(a_{1:0}) \ge D_\Phi(a_{1:1}) \ge \ldots \ge D_\Phi(a_{1:L}) && (10)\\
&\qquad\ge D_\Phi(a_{1:L+1}) = 0 \quad \forall a_{1:L+1} \in V_{L+1}, && (11)\\
&\qquad D_\Phi(a_{1:i}) p(a_{1:i}) \le q(a_{1:i}) \quad \forall a_{1:i} \in V_{\le L}. && (12)
\end{aligned}$$

*The objective value is the block efficiency* $\mathbb{E}[\tau + 1]$ *for* $\Phi$.

Because the feasibility conditions in the single-path LP only involve pointwise and pathwise inequalities, it is not hard to compute the optimal objective value and node budgets for a valid single-path verification algorithm, by using greedy allocation along paths. These node budgets match those derived from block verification, and thus block verification is the optimal valid single-path algorithm.

**Theorem 3.4.** *Block verification, which is a valid single-path verification algorithm* $\Phi_{\text{BV}}$, *achieves the highest block efficiency of any valid single-path verification algorithm.*

See Section C for a proof of Theorem 3.4. These results show that prefix-matching is the key barrier to improving acceptance: even with access to the full joint target and draft distributions, prefix-matching (pointwise upper bounds on $D_\Phi p$ terms) prevents us from getting better block efficiency (the sum of $D_\Phi p$ terms) than block verification. This motivates us to explore verification algorithms that draft *multiple* candidate paths in the next section. In this setting, the valid prefix output space grows, thereby loosening the prefix-matching requirement and improving block efficiency.

## 4. Multi-Path Information Agnostic LP

Now, we show that off-path distribution information can improve block efficiency when $K > 1$ draft paths are generated, even with prefix-matching and target-matching requirements. We first define the class of multi-path verification algorithms, and extend Theorem 3.3 to these algorithms.

**Definition 4.1** ($K$-path draft verification algorithm). A $K$-path verification algorithm $\Phi$ takes in $K$ i.i.d. sampled draft blocks $X_{1:L}^{(1)}, \ldots, X_{1:L}^{(K)} \sim q_L(\cdot|c)$, and the full $L$-step distributions $p_L$ and $q_L$, and returns a nonempty sequence in $V_{\le L+1}$. It is **valid** under:

- **Prefix-matching:** the algorithm returns a (possibly empty) prefix $X_{1:\tau}$ of *some* draft block followed by a correction token $Y$, for some $\tau \in \{0, \ldots, L\}$.

- **Target-matching:** this is the same as in Theorem 3.1.

If $\Phi$ can only take in the *on-path* target and draft distributions, which are $p(\cdot|X_{1:i}^{(k)}), q(\cdot|X_{1:i}^{(k)})$ for $k \in [K]$ and $i \in \{0, \ldots, L\}$, then it is called **information-restricted**.

To the best of our knowledge, all existing valid multi-path verification algorithms (Section 2.2) are information-restricted. We are the first to consider theoretical efficiency limits in the absence of information-restriction, and encode prefix-matching and target-matching into an LP.

To extend the single-path LP from Theorem 3.3 to this setting, we first define node budgets $D_\Phi$ in the same way as Theorem 3.2. We also require the notion of an *antichain*, which is a set of variable-length paths in $V_{\le L}$ where no path is a prefix of another. Antichains are useful because the mass of an autoregressive distribution over an antichain can be computed by summing its probabilities at all antichain elements, due to the disjointness of autoregressively sampling antichain elements.

**Definition 4.2.** An **antichain** of $V_{\le L}$ is a subset of $V_{\le L}$ where no sequence in the antichain is a prefix of another. We denote the set of all antichains in $V_{\le L}$ by $A(V_{\le L})$.

Now, to form the **multi-path information-agnostic LP** in Theorem 4.3, we replace the pointwise upper bounds on $D_\Phi p$ by subset-sum upper bounds over antichains. As mentioned at the end of Section 3, this corresponds to altering the prefix output space. The proof uses Hall-type feasibility constraints, and is fairly involved. Due to space constraints, we defer the proof to Section A.

**Theorem 4.3.** *A $K$-path verification algorithm* $\Phi$ *is valid if and only if the node budgets* $D_\Phi : V_{\le L+1} \to \mathbb{R}$ *are* feasible *in the following LP:*

$$\begin{aligned}
&\max \sum_{a_{1:i} \in V_{\le L}} D_\Phi(a_{1:i}) p(a_{1:i}) && (13)\\
&\text{s.t. } 1 = D_\Phi(a_{1:0}) \ge D_\Phi(a_{1:1}) \ge \ldots \ge D_\Phi(a_{1:L}) && (14)\\
&\qquad\ge D_\Phi(a_{1:L+1}) = 0 \quad \forall a_{1:L+1} \in V_{L+1}, && (15)\\
&\qquad 1 - \sum_{a_{1:i} \in T} D_\Phi(a_{1:i}) p(a_{1:i}) \ge && (16)\\
&\qquad\qquad \left(1 - \sum_{a_{1:i} \in T} q(a_{1:i})\right)^K \quad \forall T \in A(V_{\le L}). && (17)
\end{aligned}$$

*The objective value is the block efficiency* $\mathbb{E}[\tau + 1]$ *for* $\Phi$.

This reduces to the single-path LP in the case $K = 1$. However, for $K > 1$, there is a important distinction: the upper bound on sums of $D_\Phi p$ now represent a *submodular* function of $T$, unlike the *additive (modular)* pointwise upper bounds on $D_\Phi p$ in Theorem 3.3. We now explain how this submodularity naturally arises from a **path selection rule** in valid $K$-path verification algorithms. In Theorem 4.4 (proof in Section D), we first prove a canonical decomposition of such algorithms into randomized selection of one of the drafted $K$ paths, followed by valid single-path verification.

**Lemma 4.4.** *A valid $K$-path verification algorithm has the following equivalent definition. First, given $K$ paths sampled i.i.d. from $q$, randomly select one through a path selection rule* $\Gamma$, *which can depend on off-path probability values. Say this path follows the distribution* $q^\Gamma$ *over* $V_L$. *Then, run a valid single-path verification algorithm on this path with target values* $p$ *and draft values* $q^\Gamma$.

We call $q^\Gamma$ the **skewed draft distribution** induced by $\Gamma$. As this is a distribution over $V_L$, just as for $p_L, q_L$, we can extend it to distribution over each $V_i$ for $0 \le i \le L$, and then use these to induce an autoregressive distribution:

$$q^\Gamma(a_{1:i}) = \sum_{a_{i+1:L} \in V_{L-i}} q^\Gamma(a_{1:L}) \quad \forall a_{1:i} \in V_{\le L}, \tag{18}$$

$$q^\Gamma(a_{k+1:i}|a_{1:k}) = \frac{q^\Gamma(a_{1:i})}{q^\Gamma(a_{1:k})} \quad \forall a_{1:i} \in V_{\le L}. \tag{19}$$

Not all distributions can be realized as the skewed draft distribution of a path selection rule, given a fixed draft $q$ and path count $K$. In fact, as in Theorem 4.5, the realizable distributions are those which satisfy a submodular inequality like that in Theorem 4.3. For a proof, see Section E.

**Lemma 4.5.** *Fix $K$, a draft distribution $q$, and a distribution $r$. Then* $r = q^\Gamma$ *for some randomized path selection rule* $\Gamma$ *over $K$ drafts sampled i.i.d. from $q$ if and only if the following holds over all antichains* $T \in A(V_{\le L})$:

$$\sum_{a_{1:i} \in T} r(a_{1:L}) \le 1 - \left(1 - \sum_{a_{1:i} \in T} q(a_{1:i})\right)^K. \tag{20}$$

This shows that Theorem 4.4 corresponds to **linearizing** the submodular constraints in Theorem 4.3. Indeed, consider replacing the *submodular* upper bounds in the multi-path LP with the *additive (modular)* upper bounds $\sum_{a_{1:i} \in T} q^\Gamma(a_{1:i})$. By the upper bound in Theorem 4.5, any solution to this **linearized LP** will satisfy the original multi-path LP. In fact, this linearized LP is precisely the single-path LP^1^ where the draft distribution is the skewed draft $q^\Gamma$ rather than the original $q$. This corresponds to running valid single-path verification with target $p$ and draft $q^\Gamma$, as in Theorem 4.4.

For a given $q^\Gamma$, using the result of Theorem 3.4, the optimal valid single-path verification algorithm to run here is precisely block verification. This leads to an explicit description of the optimal valid multi-path verification algorithm in Theorem 4.6, which we prove in Section F.

This optimization problem is intractable to solve exactly, since it requires knowledge of the full joint and target distributions. Furthermore, even if the optimal $q^\Gamma$ can be computed, there is no guarantee that we can compute an efficient path selection rule $\Gamma$ to induce this skewed draft distribution.

**Theorem 4.6.** *The optimal valid multi-path verification algorithm randomly chooses one of the $K$ i.i.d. blocks with* $\Gamma$ *and then runs single-path block verification on that path with target values* $p$ *and draft values* $q^\Gamma$, *for some path selection rule* $\Gamma$. *Furthermore, the optimal choice of* $\Gamma$ *can be determined by solving the following optimization:*

$$\begin{aligned}
&\max \sum_{a_{1:i} \in V_{\le L}} \min_{0 \le k \le i} p(a_{k+1:i}|a_{1:k}) q^\Gamma(a_{1:k}) && (21)\\
&\text{s.t. } 1 - \sum_{a_{1:L} \in T} q^\Gamma(a_{1:L}) \ge && (22)\\
&\qquad\qquad \left(1 - \sum_{a_{1:L} \in T} q(a_{1:L})\right)^K \quad \forall T \subseteq V_L. && (23)
\end{aligned}$$

^1^See Section B for an explanation of how the sums reduce to pointwise inequalities like in Theorem 3.3.

Therefore, we turn to approximation-based schemes. By Theorem 4.7, we can obtain a near-optimal solution by making all ratios $q^\Gamma/p$ close to one. For a proof, see Section G.

**Lemma 4.7.** *For a fixed* $q^\Gamma$, *the objective value in Theorem 4.6 is lower bounded by*

$$(L + 1) \cdot \min_{a_{1:i} \in V_{\le L}} \frac{q^\Gamma(a_{1:i})}{p(a_{1:i})}. \tag{24}$$

This shows that when $q^\Gamma = p$ is feasible in Theorem 4.6, we can get an optimal block efficiency of $L + 1$, i.e. we always accept a full length-$L$ path and an additional token. However, even determining a rule $\Gamma$ that achieves $q^\Gamma$ near $p$ is difficult. Thus, in the next section, we restrict ourselves to a more tractable class of *greedy* algorithms, where one can both explicitly compute the randomized rule $\Gamma$ and the resulting distribution values $q^\Gamma$. This explicit characterization is necessary to apply Theorem 4.4, because block verification requires exact draft probability values $q^\Gamma$ along the selected path, and it is impossible to exactly sample from $q^\Gamma$ without an explicit randomized rule $\Gamma$.

## 5. Greedy Multi-Path Block Verification

We now design an explicit path selection rule $\Gamma$ where the skewed draft distribution $q^\Gamma$ is heuristically close to $p$ and simple to compute, using only on-path probability values. This leads to our main algorithm: **greedy multi-path block verification (GBV)**. We first define the class of greedy verification algorithms, which contains GBV.

**Definition 5.1.** A **greedy multi-path valid verification algorithm** forms a global ranking on paths in $V_L$, and always selects the highest-ranked drafted path in the path selection rule $\Gamma$ (Theorem 4.4).

In the context of the multi-path LP, each greedy multi-path valid verification algorithms can be viewed as the output of a greedy polymatroid algorithm (Schrijver et al., 2003) on the submodular feasibility constraints in Theorem 4.3, with the algorithm-selected order being the same as the global ranking. Due to space constraints, we expand on this connection in detail in Section H.

If the global ordering of paths is $V_L = \{P_1, \ldots, P_M\}$, then one selects $P_i$ from $\Gamma$ if and only if all $K$ drafted paths lie in $\{P_1, \ldots, P_i\}$, but do not all lie $\{P_1, \ldots, P_{i-1}\}$. Thus, we can explicitly write:

$$q^\Gamma(P_i) = \left(\sum_{j=1}^{i} q(P_j)\right)^K - \left(\sum_{j=1}^{i-1} q(P_j)\right)^K. \tag{25}$$

Again, computing this for arbitrary global orderings may require off-path probability values. However, when paths are ordered by a tree-based rule, only on-path values are needed. Tree-based rules create a global ranking by generating local orderings at all prefixes in $V_{\le L}$, and then combine them to induce a lexicographic ordering over all length-$L$ paths.

**Definition 5.2.** A global ranking of paths in $V_L$ is **tree-based** if the ranking can be obtained as follows. Define an injective function $\pi_{a_{1:i}} : V \to \mathbb{R}$ at each $a_{1:i} \in V_{\le L}$, only using the values $p(\cdot|a_{1:i}), q(\cdot|a_{1:i})$. Then, assign to each path $a_{1:L} \in V_L$ the $L$-tuple $O(a_{1:L}) = (\pi_{a_{1:i-1}}(a_i))_{i=1}^L$. Finally, rank the paths $a_{1:L} \in V_L$ in increasing lexicographic order of $O(a_{1:L})$.

Now, the question remains of how to choose the local orderings $\pi_{a_{1:i}}$. Our key observation is that from Equation (25), and the convexity of $X \mapsto X^K$, we get

$$\frac{q^\Gamma(P_1)}{q(P_1)} \le \frac{q^\Gamma(P_2)}{q(P_2)} \le \ldots \le \frac{q^\Gamma(P_M)}{q(P_M)}. \tag{26}$$

That is, $q^\Gamma/q$ increases along the global ranking. Hence, to make $q^\Gamma/p$ heuristically close to one, we would also like $p/q$ to increase along the global ranking. Again, enforcing this strict global requirement is difficult, as it requires knowledge of the full joint $p_L$ and $q_L$. Therefore, we further relax this to a tree-based ranking, by making each local ordering follow $p/q$ in increasing order:

$$\pi_{a_{1:i}}(x) = \frac{p(x|a_{1:i})}{q(x|a_{1:i})}. \tag{27}$$

We denote the path selection rule induced by these $\pi_{a_{1:i}}$ as $\Gamma_g$. Now, we can efficiently compute each $q^{\Gamma_g}(a_{1:i})$ using Equation (25). By definition of the lexicographic ordering, the second sum consists of all paths $b_{1:L}$ where for some $0 \le j \le i - 1$, we have $b_{1:j} = a_{1:j}$ and $\pi_{a_{1:j}}(b_{j+1}) < \pi_{a_{1:j}}(a_{j+1})$. The first sum contains all these paths, as well as all paths $b_{1:L}$ with $b_{1:i} = a_{1:i}$. This leads to the following closed form expression for $q^{\Gamma_g}(a_{1:i})$:

$$\begin{aligned}
&\left(q(a_{1:i}) + \sum_{j=0}^{i-1} q(a_{1:j}) \sum_{\pi_{a_{1:j}}(t) < \pi_{a_{1:j}}(a_{j+1})} q(t|a_{1:j})\right)^K && (28)\\
&-\left(\sum_{j=0}^{i-1} q(a_{1:j}) \sum_{\pi_{a_{1:j}}(t) < \pi_{a_{1:j}}(a_{j+1})} q(t|a_{1:j})\right)^K. && (29)
\end{aligned}$$

**Algorithm 1** Greedy Multi-Path Block Verification

- **input** Draft blocks $X_{1:L}^{(1)}, \ldots, X_{1:L}^{(K)}$  
  Target and draft probabilities $p(\cdot | X_{1:i}^{(k)}), q(\cdot | X_{1:i}^{(k)})$

1: **for** $k = 1, \ldots, K$ **do**  
2: $\quad O_k \leftarrow \left[p(X_i^{(k)} | X_{1:i-1}^{(k)})/q(X_i^{(k)} | X_{1:i-1}^{(k)})\right]_{i=1}^L$  
3: **end for**  
4: $k_0 \leftarrow \arg\max_k O_k$ under lexicographic ordering  
5: **for** $i = 1, \ldots, L$ **do**  
6: $\quad$ Compute $q^{\Gamma_g}(\cdot | X_{1:i}^{(k_0)})$ from $p(\cdot | X_{1:i}^{(k)}), q(\cdot | X_{1:i}^{(k)})$ using Equation (29)  
7: **end for**  
8: Run block verification on $X_{1:L}^{(k_0)}$ with target and draft probabilities $p(\cdot | X_{1:i}^{(k_0)}), q^{\Gamma_g}(\cdot | X_{1:i}^{(k_0)})$

In fact, given a fixed $a_{1:i-1}$, we can efficiently compute all $q^{\Gamma_g}(a_{1:i})$ for $a_i \in V$. Using the above expression, these $|V|$ quantities have the exact same terms except at $q(a_{1:i})$ and the $j = i - 1$ term in the summation. We can compute the former over all $a_i \in V$ in $O(|V|)$ time by multiplying the conditional distribution $q(\cdot|a_{1:i-1})$ by $q(a_{1:i-1})$. The latter is a sum of $q(t)$ over all $t \in V$ with $\pi_{a_{1:i-1}}(t) < \pi_{a_{1:i-1}}(a_i)$, so we can use a cumulative sum over the ordering on $V$ induced by $\pi_{a_{1:i-1}}$. From these $|V|$ values, we can compute conditional probabilities $q^{\Gamma_g}(\cdot|a_{1:i})$ using Equation (19).

Finally, now that we have an explicit path selection rule $\Gamma_g$ and corresponding skewed draft $q^{\Gamma_g}$ values, both of which are efficient to compute and only depend on on-path probabilities, we can follow Theorem 4.4 and use block verification with $q^{\Gamma_g}$ for the valid single-path verification algorithm. This results in **greedy multi-path block verification (GBV)**, which we explicitly enumerate in Algorithm 1. In the case $K = 1$, this is equivalent to single-path block verification with draft distribution $q$ and target distribution $p$, because $\Gamma_g$ only has one path to select, and thus $q^{\Gamma_g} = q$.

## 6. Experiments

We now test GBV for $K = 1, 2, 3, 4$ paths^2^. As mentioned in Section 5, the case $K = 1$ is equivalent to single-path block verification from Sun et al. (2024b), so it is our baseline approach. For all experiments, we select a block length of $L = 8$. We evaluate single-batch sampling from two target-draft model pairs: OPT 6.7B/350M and OPT 6.7B/125M (Zhang et al., 2022). All temperatures are set to 1.0. For each pair, we evaluate our algorithm on three datasets: GSM8K, HumanEval, and MATH500 (Chen et al., 2021; Hendrycks et al., 2021; Cobbe et al., 2021). We take 500 random problems from the test split of each dataset (HumanEval only has 164). We run our experiments on a Paperspace machine with an A100-80GB and an Intel Xeon Gold 6342 CPU (12 cores, 2.80 GHz). We measure *block efficiency* as the number of generated tokens per call to the target model (higher is better), and *walltime* as average milliseconds per token generated (lower is better).

^2^We release our code here with implementations of other multi-path methods.

| Model pair | K | Block efficiency ↑ (tokens/$M_p$-call) | | |
|---|---|---|---|---|
| | | GSM8K | HumanEval | MATH500 |
| OPT 6.7B/350M | 1 | 3.294 | 3.157 | 3.227 |
| | 2 | 3.827 | 3.538 | 3.721 |
| | 3 | 3.867 | 3.809 | 3.856 |
| | 4 | **3.884** | **3.863** | **3.896** |
| OPT 6.7B/125M | 1 | 2.937 | 2.653 | 2.814 |
| | 2 | 3.407 | 3.023 | 3.274 |
| | 3 | 3.526 | 3.233 | 3.392 |
| | 4 | **3.562** | **3.503** | **3.493** |

*Table 1.* We compute the block efficiency (tokens per target model call) for decoding with GBV, for target-draft model pairs OPT 6.7B/350M and OPT 6.7B/125M on up to 500 prompts from each of the datasets GSM8K, HumanEval, and MATH500. Larger numbers are better. In all settings, efficiency improves as $K$ increases from 1 (block verification baseline) to 4.

Our block efficiency results are shown in Table 1. Across all model pairs and datasets, increasing the number of draft paths $K$ monotonically improves block efficiency. From $K = 1$ to $K = 4$, block efficiency gains range from 17.91% to 32.04%, with an average 23.08% gain across all six model pair and dataset combinations. However, we also observe diminishing returns for higher $K$: on average, there is a 14.98% increase from $K = 1$ to $K = 2$, a 4.40% increase from $K = 2$ to $K = 3$, and a 2.54% increase from $K = 3$ to $K = 4$. Thus, while GBV significantly improves block efficiency, the most impactful gains are in the $K = 2$ setting.

| Model pair | K | Walltime ↓ (ms/token) | | |
|---|---|---|---|---|
| | | GSM8K | HumanEval | MATH500 |
| OPT 6.7B/350M | 1 | 44.482 | 46.955 | 45.851 |
| | 2 | 39.592 | 43.373 | 40.473 |
| | 3 | **38.862** | **41.017** | **38.889** |
| | 4 | 48.473 | 50.656 | 48.440 |
| OPT 6.7B/125M | 1 | 34.479 | 38.824 | 36.022 |
| | 2 | 30.862 | 35.648 | 32.166 |
| | 3 | **30.109** | **33.627** | **31.163** |
| | 4 | 39.831 | 41.297 | 40.329 |

*Table 2.* We compute the walltimes (ms/token) for decoding with GBV, for target-draft model pairs OPT 6.7B/350M and OPT 6.7B/125M on up to 500 prompts from each of the datasets GSM8K, HumanEval, and MATH500. Smaller numbers are better. In all settings, walltimes improve as $K$ increases from 1 (block verification baseline) to 3, but drop off at $K = 4$.

While block efficiency improvements are significant, they do not perfectly align with our walltime results in Table 2. Here, gains are no longer monotonic from $K = 1$ to $K = 4$. There are significant improvements from $K = 1$ to $K = 3$, with an average reduction in walltime by 13.34% across all settings. For OPT 6.7B/350M and MATH500, this even reaches a 15.19% reduction. However, $K = 4$ always performs worse than the baseline $K = 1$, with an average increase of 9.39% in walltime. This is due to the increased computation cost of performing the batched target forward pass over $K = 4$ paths (see Section 2.2), which negates block efficiency gains.

We also analyze decoding efficiency across datasets. The relative gains in block efficiency from $K = 1$ to $K = 4$ are highest for HumanEval (27.20% average across model pairs), followed by MATH500 (22.43%) and GSM8K (19.60%). For walltimes, the best setting $K = 3$ reduces walltime relative to the baseline $K = 1$ by 12.65% for GSM8K, 14.34% for MATH500, and 13.02% for HumanEval (averaged across model pairs). While HumanEval benefits most from extra paths in block efficiency, these do not directly translate to walltime gains.

We further examine the impact of target and draft model sizes. Averaged across datasets, the larger draft (350M) achieves 13.72% higher block efficiency than the smaller draft (125M) for $K = 3$. However, the smaller draft achieves a 20.14% lower average walltime than the larger draft in the same setting. While a larger draft model can improve block efficiency, this comes at the expense of increased latency in draft sequence generation.

For practical usage, we recommend the setting $L = 8, K = 3$. This achieves nearly all of the block efficiency gains of $K = 4$, without incurring a significant spike in latency due to batched target calls. In all settings, $K = 3$ presents the fastest walltime. In multi-batch settings, $K = 2$ is also a viable alternative, as it has around a 10% average walltime reduction compared to block verification. Our results demonstrate that GBV significantly reduces end-to-end latency in autoregressive decoding.

### 6.1. Other Model Families and Datasets

While $K = 4$ has the highest block efficiency in our OPT experiments, this is not universally true. In Section I, we widen our experimental coverage to include model families with much larger target models (Qwen-3 32B/0.6B and Llama-3 70B/8B) and non-academic datasets (MGSM and ToolBench). In all these settings, we find that block verification outperforms GBV with $K > 1$ in both block efficiency and walltime. We also provide a systems breakdown of relative draft and target pass costs and the KV-cache footprint to explain cost breakdowns for larger models. These results show how to best deploy GBV. For some families (OPT) $K = 3$ is optimal, whereas for others (Qwen-3 and Llama-3) the best choice is to revert to block verification, which is equivalent to GBV with $K = 1$.

### 6.2. Temperature Ablations

In Section J, we expand our Qwen-3 32B/0.6B experiments for GSM8K in Section I from temperature 1.0 target sampling to 0.2, 0.4, 0.6, and 0.8. We find that block verification performs worse and GBV with $K > 1$ performs better at lower temperatures. At temperature 0.2, GBV with $K = 3$ is over 0.6 tokens/s faster than block verification. Thus, even for model families where block verification is better at temperature one, GBV with $K > 1$ can perform better than block verification at low temperatures.

### 6.3. Draft Length Ablations

In Section K, we perform ablations on the draft length $L$. We find that increasing our $L = 8$ setting to $L = 16, 24$ yields modest gains in block efficiency, but throughput degrades rapidly. Following a systems breakdown similar to Section I, we explain this occurs because longer block lengths push more relative work into the drafting bottleneck. We find the ideal choice of $L$ is somewhere around 8.

### 6.4. Comparison to Multi-Path Methods

Finally, we compare GBV to multi-path verification algorithms SpecTr (Sun et al., 2023), SpecInfer (Miao et al., 2024), and traversal verification (Weng et al., 2025). The rationale for using these methods along with detailed results and discussion are in Section L. Traversal verification beats GBV at temperature 1.0 by up to 1.0 tokens/s, GBV beats traversal verification at temperature 0.2 by up to 1.6 tokens/s, and other methods lag behind. In its best setting of $K = 2$ for temperature 0.2, we find that GBV achieves nearly 11.5 tokens/s. *No other method even achieves over 10 tokens/s in any setting.* Thus, GBV is the SOTA multi-path verification algorithm at low temperatures.

## 7. Conclusion

We developed a single-path information-agnostic linear program (LP) which encodes feasible speedups for valid verification algorithms in speculative sampling, and showed that block verification remains optimal even with access to off-path probabilities. We further extended our LP to the setting where multiple draft paths are generated. While this multi-path LP is not feasible to solve exactly, by approximating it with a class of greedy verification algorithms, we developed a generalization of block verification, called greedy multi-path block verification. This significantly improves decoding efficiency relative to block verification. Future work could further explore the class of greedy verification schemes, or explore alternative approximation to the multi-path LP.

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here.

## References

- Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B. S., Tumanov, A., and Ramjee, R. Taming throughput-latency tradeoff in llm inference with sarathi-serve. In *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI ’24)*, 2024. URL https://www.usenix.org/system/files/osdi24-agrawal.pdf.

- Bai, J., Bai, S., Chu, Y., Cui, Z., Dang, K., Deng, X., Fan, Y., Ge, W., Han, Y., Huang, F., et al. Qwen technical report. *arXiv preprint arXiv:2309.16609*, 2023.

- Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. Language models are few-shot learners. In *Advances in Neural Information Processing Systems*, volume 33, pp. 1877–1901, 2020.

- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple llm inference acceleration framework with multiple decoding heads. *arXiv preprint arXiv:2401.10774*, 2024.

- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023.

- Chen, M., Tworek, J., Jun, H., et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

- Chen, Z., Yang, X., Lin, J., Sun, C., Chang, K., and Huang, J. Cascade speculative drafting for even faster llm inference. *Advances in Neural Information Processing Systems*, 37: 86226–86242, 2024.

- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, Ł., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., and Re, C.´ Flashattention: Fast and memory-efficient exact attention with io-awareness. In *Advances in Neural Information Processing Systems (NeurIPS 2022)*, 2022. URL https://openreview.net/pdf?id=H4DqfPSibmx.

- Elhoushi, M., Shrivastava, A., Liskovich, D., Hosmer, B., Wasti, B., Lai, L., Mahmoud, A., Acun, B., Agarwal, S., Roman, A., et al. Layerskip: Enabling early exit inference and self-speculative decoding. *arXiv preprint arXiv:2404.16710*, 2024.

- Fu, Y., Bailis, P., Stoica, I., and Zhang, H. Break the sequential dependency of llm inference using lookahead decoding. *arXiv preprint arXiv:2402.02057*, 2024.

- Gale, D. A theorem on flows in networks. In *Classic Papers in Combinatorics*, pp. 259–268. Springer, 1957.

- Gloeckle, F., Idrissi, B. Y., Roziere, B., Lopez-Paz, D., and Synnaeve, G. Better & faster large language models via multi-token prediction. *arXiv preprint arXiv:2404.19737*, 2024.

- He, Z., Zhong, Z., Cai, T., Lee, J. D., and He, D. Rest: Retrieval-based speculative decoding. *arXiv preprint arXiv:2311.08252*, 2023.

- Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. Measuring mathematical problem solving with the math dataset. *arXiv preprint arXiv:2103.03874*, 2021.

- Hu, Z. and Huang, H. Accelerated speculative sampling based on tree monte carlo. In *Forty-first International Conference on Machine Learning*, 2024.

- Hu, Z., Zheng, T., Viswanathan, V., Chen, Z., Rossi, R. A., Wu, Y., Manocha, D., and Huang, H. Towards optimal multi-draft speculative decoding. *arXiv preprint arXiv:2502.18779*, 2025.

- Kasneci, E., Seßler, K., Kuchemann,¨ S., Bannert, M., Dementieva, D., Fischer, F., Gasser, U., Groh, G., Gunnemann, S., H¨ ullermeier, E., Krusche, S., Kutyniok,¨ G., Michaeli, T., Nerdel, C., Pfeffer, J., Poquet, O., Sailer, M., Schmidt, A., Seidel, T., and Kasneci, G. Chatgpt for good? on opportunities and challenges of large language models for education. *Learning and Individual Differences*, 103:102274, 01 2023. doi: 10.1016/j.lindif.2023.102274.

- Khisti, A. J., Ebrahimi, M., Dbouk, H., Behboodi, A., Memisevic, R., and Louizos, C. Multi-draft speculative sampling: Canonical decomposition and theoretical limits. In *The Thirteenth International Conference on Learning Representations*, 2025.

- Leviathan, Y., Kalman, M., and Matias, Y. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, pp. 19274–19286. PMLR, 2023.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. Eagle: Speculative sampling requires rethinking feature uncertainty. *arXiv preprint arXiv:2401.15077*, 2024.

- Liu, X., Hu, L., Bailis, P., Cheung, A., Deng, Z., Stoica, I., and Zhang, H. Online speculative decoding. *arXiv preprint arXiv:2310.07177*, 2023.

- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., et al. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3*, pp. 932–949, 2024.

- OpenAI. Gpt-4 technical report. *arXiv preprint arXiv:2303.08774*, 2023.

- Radford, A., Narasimhan, K., Salimans, T., and Sutskever, I. Improving language understanding by generative pre-training. https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf, 2018.

- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., and Sutskever, I. Language models are unsupervised multitask learners. https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf, 2019.

- Samragh, M., Kundu, A., Harrison, D., Nishu, K., Naik, D., Cho, M., and Farajtabar, M. Your llm knows the future: Uncovering its multi-token prediction potential. *arXiv preprint arXiv:2507.11851*, 2025.

- Schrijver, A. et al. *Combinatorial optimization: polyhedra and efficiency*, volume 24. Springer, 2003.

- Spector, B. and Re, C. Accelerating llm inference with staged speculative decoding. *arXiv preprint arXiv:2308.04623*, 2023.

- Sun, H., Chen, Z., Yang, X., Tian, Y., and Chen, B. Triforce: Lossless acceleration of long sequence generation with hierarchical speculative decoding. *arXiv preprint arXiv:2404.11912*, 2024a.

- Sun, Z., Suresh, A. T., Ro, J. H., Beirami, A., Jain, H., and Yu, F. Spectr: Fast speculative decoding via optimal transport. *Advances in Neural Information Processing Systems*, 36:30222–30242, 2023.

- Sun, Z., Mendlovic, U., Leviathan, Y., Aharoni, A., Ro, J. H., Beirami, A., and Suresh, A. T. Block verification accelerates speculative decoding. *arXiv preprint arXiv:2403.10444*, 2024b.

- Thirunavukarasu, A. J., Ting, D. S. J., Elangovan, K., Gutierrez, L., Tan, T. F., and Ting, D. S. W. Large language models in medicine. *Nature Medicine*, 29:1930–1940, 2023. doi: 10.1038/s41591-023-02459-w. URL https://www.nature.com/articles/s41591-023-02459-w. Review Article, Published: 17 July 2023.

- Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Goyal, N., Hambro, E., Azhar, H., Rodriguez, A., et al. Llama 2: Open foundation and finetuned chat models. *arXiv preprint arXiv:2310.11387*, 2023a.

- Touvron, H., Lavril, T., Izacard, G., Martinet, X., Lachaux, M.-A., Lacroix, T., Roziere, B., Goyal, N., Hambro, E., Azhar, H., et al. Llama: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*, 2023b.

- Weng, Y., Hu, Q., Chen, X., Liu, L., Mei, D., Qiu, H., Tian, J., and Shi, Z. Traversal verification for speculative tree decoding. *arXiv preprint arXiv:2505.12398*, 2025.

- Zhang, J., Wang, J., Li, H., Shou, L., Chen, K., Chen, G., and Mehrotra, S. Draft & verify: Lossless large language model acceleration via self-speculative decoding. *arXiv preprint arXiv:2309.08168*, 2023.

- Zhang, S., Roller, S., Goyal, N., Artetxe, M., Chen, M., Chen, S., Dewan, C., Diab, M., Li, X., Lin, X. V., et al. Opt: Open pre-trained transformer language models. *arXiv preprint arXiv:2205.01068*, 2022.

- Zhou, Y., Lyu, K., Rawat, A. S., Menon, A. K., Rostamizadeh, A., Kumar, S., Kagy, J.-F., and Agarwal, R. Distillspec: Improving speculative decoding via knowledge distillation. *arXiv preprint arXiv:2310.08461*, 2023.

- Zhu, W., Liu, H., Dong, Q., Xu, J., Huang, S., Kong, L., Chen, J., and Li, L. Multilingual machine translation with large language models: Empirical results and analysis, 2024. URL https://arxiv.org/abs/2304.04675.

## A. Proof of Multi-Path Information-Agnostic LP

In this section, we prove the multi-path information-agnostic LP in Theorem 4.3. Our proof begins with a key lemma that dictates when one can sample from one distribution given data from another, with the conditional distribution (often called the transport) to induce the former restricted to a given support. In our context, the restricted support represents the prefix-matching requirement, the distribution from which we are given data is induced by i.i.d. sampling paths from the draft model, and the distribution from which we would like to sample is that of the verification algorithm output.

**Lemma A.1** (Bipartite Transport Feasibility). *Let $G = (A \cup B, E \subseteq A \times B)$ be a bipartite graph, with probability distributions $a(\cdot)$ and $b(\cdot)$ over $A$ and $B$, respectively. Then the following conditions are equivalent, where $N(\cdot)$ denotes neighborhoods:*

*1. There exists a joint distribution $\pi(\cdot, \cdot)$ over $A \times B$ with marginal distributions $a(\cdot)$ and $b(\cdot)$, such that $\pi(x, y) = 0$ for all $(x, y) \notin E$.*

*2. For any $S \subseteq A$, we have $\sum_{x \in S} a(x) \le \sum_{y \in N(S)} b(y)$.*

*Proof.* Condition 1 is equivalent to the feasibility of the following LP in variables $\pi_{x,y} \ge 0$:

$$\begin{aligned}
&\sum_{x \in A} \pi_{x,y} = b(y) && \forall y \in B,\\
&\sum_{y \in B} \pi_{x,y} = a(x) && \forall x \in A,\\
&\pi_{x,y} = 0 && \forall (x, y) \notin E.
\end{aligned} \tag{30}$$

We can incorporate the zero equality condition into the sum equalities to turn this into:

$$\begin{aligned}
&\sum_{x \in N(y)} \pi_{x,y} = b(y) && \forall y \in B,\\
&\sum_{y \in N(x)} \pi_{x,y} = a(x) && \forall x \in A.
\end{aligned} \tag{31}$$

Now, Gale’s feasibility theorem for bipartite supply-demand networks (Gale, 1957) implies this LP is feasible in nonnegative variables if and only if

$$\begin{aligned}
&\sum_{x \in S} a(x) \le \sum_{y \in N(S)} b(x) && \forall S \subseteq A,\\
&\sum_{x \in A} a(x) = \sum_{y \in B} b(x).
\end{aligned} \tag{32}$$

The equality condition is automatically satisfied, since $a(\cdot), b(\cdot)$ are probability distributions, so both sides become one. Thus, Condition 1 is equivalent to Condition 2.

Using this, we can prove the following lemma, which dictates what distributions are feasible for a $K$-path verification algorithm $\Phi$ which satisfies prefix-matching. We do not enforce target-matching yet, so this algorithm is not necessarily valid. For any $K$-path verification algorithm $\Phi$, denote $R_\Phi(\cdot)$ as the distribution of the output of $\Phi$, which is supported over $V_{\le L+1} \setminus V_0$, i.e. all nonempty paths of length $\le L + 1$. We need the nonempty requirement as we must output at least one token. As we prove in Theorem A.2, a collection of subset-sum inequalities over a particular bipartite graph exactly describes the set of $R_\Phi$ which can be realized by some $\Phi$ satisfying prefix-matching.

**Lemma A.2** (Prefix-Matching). *Construct the bipartite graph $G$ with left vertices $V_{\le L+1} \setminus V_0$, right vertices $(V_L)^K$, and edges $E$ consisting of all pairs*

$$a_{1:i}, \left(a_{1:L}^{(1)}, \ldots, a_{1:L}^{(K)}\right) \in \left(V_{\le L+1} \setminus V_0\right) \times V_L^K, \quad a_{1:i-1} \in \left\{a_{1:i-1}^{(1)}, \ldots, a_{1:i-1}^{(K)}\right\}. \tag{33}$$

*The values $R_\Phi(a_{1:i})$ for $a_{1:i} \in V_{\le L+1} \setminus V_0$ are feasible for a $K$-path verification algorithm $\Phi$ that satisfies prefix-matching if and only if they are nonnegative, sum to one, and*

$$\sum_{a_{1:i} \in S} R_\Phi(a_{1:i}) \le \sum_{\left(a_{1:L}^{(1)}, \ldots, a_{1:L}^{(K)}\right) \in N(S)} \prod_{k=1}^{K} q\left(a_{1:L}^{(k)}\right) \quad \forall S \subseteq V_{\le L+1} \setminus V_0, \tag{34}$$

*where $N(\cdot)$ denotes a neighborhood in $G$.*

*Proof.* The sum to one equality and nonnegative requirements are equivalent to requiring that $R_\Phi$ is a valid probability distribution. Now, given that $R_\Phi$ is a valid probability distribution, we observe that the prefix-matching requirement is equivalent to the following: given $K$ i.i.d. sampled paths

$$X_{1:L}^{(1)}, \ldots, X_{1:L}^{(K)} \sim q(\cdot), \tag{35}$$

there is a conditional distribution (randomized rule) $\pi(\cdot|X_{1:L}^{(1)}, \ldots, X_{1:L}^{(K)})$ over $V_{\le L+1} \setminus V_0$ which is supported only over prefixes of these paths plus an additional token, such that sampling from $\pi$ results in the distribution $R_\Phi$. Given the construction of the graph $G$, we can alternatively express the restricted support requirement on $\pi(\cdot|\cdot)$ as $\pi(v_l|v_r) = 0$ for all left vertices $v_l$ and right vertices $v_r$ with $(v_l, v_r) \notin E$. Thus, by turning this conditional distribution into a joint distribution, as $R_\Phi$ is a distribution over left vertices and i.i.d. sampling from $q(\cdot)$ is a distribution over right vertices, Theorem A.1 directly applies to show that prefix-matching is equivalent to

$$\sum_{a_{1:i} \in S} R_\Phi(a_{1:i}) \le \sum_{\left(a_{1:L}^{(1)}, \ldots, a_{1:L}^{(K)}\right) \in N(S)} \prod_{k=1}^{K} q\left(a_{1:L}^{(k)}\right) \quad \forall S \subseteq V_{\le L+1} \setminus V_0. \tag{36}$$

The product term is the probability of sampling $K$ paths i.i.d from $q$. This completes the proof.

Now, we move onto the target-matching requirement. Again, we can establish a necessary and sufficient condition for a $K$-path verification algorithm $\Phi$ to satisfy target-matching terms of the $R_\Phi$ values. Now, the condition is path-wise summation requirement.

**Lemma A.3** (Target-Matching). *The values $R_\Phi(a_{1:i})$ for $a_{1:i} \in V_{\le L+1} \setminus V_0$ are feasible for a $K$-path verification algorithm $\Phi$ that satisfies prefix-matching if and only if they are nonnegative, sum to one, and*

$$\sum_{i=0}^{L} \frac{R_\Phi(a_{1:i+1})}{p(a_{1:i+1})} = 1 \quad \forall a_{1:L+1} \in V_{L+1}. \tag{37}$$

*Proof.* Target-matching asserts that sampling from $p_{L+1}(\cdot)$ is equivalent to sampling the output $(X_{1:\tau}, Y) \sim R_\Phi$ of the verification algorithm and then sampling an additional $L - \tau$ tokens from $Z_{1:L-\tau} \sim p_{L-\tau}(\cdot|X_{1:\tau}, Y)$. For a given path $a_{1:L+1} \in V_{L+1}$, the probability of sampling this path from the former method is $p_{L+1}(a_{1:L+1})$. The probability of sampling it from the latter method is

$$P(X_{1:\tau} = a_{1:\tau}, Y = a_{\tau+1}, Z_{1:L-\tau} = a_{\tau+2:L+1}) \tag{38}$$

$$= \sum_{i=0}^{L} P(\tau = i, X_{1:\tau} = a_{1:\tau}, Y = a_{\tau+1}, Z_{1:L-\tau} = a_{\tau+2:L+1}) \tag{39}$$

$$= \sum_{i=0}^{L} P(\tau = i, X_{1:\tau} = a_{1:i}, Y = a_{i+1}, Z_{1:L-\tau} = a_{i+2:L+1}) \tag{40}$$

$$= \sum_{i=0}^{L} P((X_{1:\tau}, Y) = a_{1:i+1}) p(a_{i+2:L+1}|a_{1:i+1}) \tag{41}$$

$$= \sum_{i=0}^{L} R_\Phi(a_{1:i+1}) \cdot \frac{p(a_{1:L+1})}{p(a_{1:i+1})}. \tag{42}$$

Setting these two equal for all paths $a_{1:L+1}$ and dividing out the $p(a_{1:L+1}) = p_{L+1}(a_{1:L+1})$ term gives the desired condition.

By combining the prefix-matching and target-matching lemmas, we can now write down the multi-path LP, in a form which is slightly more complicated than in Theorem 4.3, and is in terms of variables $R_\Phi$ rather than the node budgets $D_\Phi$. We will use the notion of a parent set and minimal set.

**Definition A.4.** For each $S \subseteq V_{\le L+1} \setminus V_0$, the **parent set** $\text{par}(S) \subseteq V_{\le L}$ of $S$ consists of all $a_{1:i} \in V_{\le L}$ where $a_{1:i+1} \in S$ for some $a_{i+1} \in V$. For each $S \subseteq V_{\le L}$, the **minimal set** $\min(S) \subseteq S$ of $S$ consists of all $a_{1:i} \in S$ where no proper prefix of $a_{1:i}$ appears in $S$, i.e. $a_{1:0}, \ldots, a_{1:i-1} \notin S$. Note that an antichain (Theorem 4.2) is precisely a subset $S \subseteq V_{\le L}$ where $\min(S) = S$, and any minimal set $\min(S)$ is also an antichain because $\min(\min(S)) = \min(S)$. We will use parent and minimal sets to remove redundant inequalities in the Theorem A.2.

**Lemma A.5** (Unsimplified Multi-Path LP). *The values $R_\Phi(a_{1:i})$ for $a_{1:i} \in V_{\le L+1} \setminus V_0$ are feasible for a valid $K$-path verification algorithm $\Phi$ if and only if they are nonnegative, sum to one, and are feasible in*

$$\max \sum_{i=1}^{L+1} \sum_{a_{1:i} \in V_i} i R_\Phi(a_{1:i}), \tag{43}$$

$$\text{s.t. } \sum_{i=0}^{L} \frac{R_\Phi(a_{1:i+1})}{p(a_{1:i+1})} = 1 \quad \forall a_{1:L+1} \in V_{L+1}, \tag{44}$$

$$\sum_{a_{1:i} \in T} \sum_{j=i+1}^{L+1} \sum_{a_{i+1:j} \in V_{j-i}} R_\Phi(a_{1:j}) \le 1 - \left(1 - \sum_{a_{1:i} \in T} q(a_{1:i})\right)^K \quad \forall T \in A(V_{\le L}). \tag{45}$$

*Furthermore, the objective value is precisely the block efficiency* $\mathbb{E}[\tau + 1]$ *for* $\Phi$.

*Proof.* First, fix a subset $S \subseteq V_{\le L+1} \setminus V_0$. The neighborhood $N(S) \subseteq (V_L)^K$ induced by the graph $G$ in Theorem A.2 is the set of $K$-tuples of length-$L$ paths where at least one path has a prefix in $\text{par}(S)$. So, the complement of $N(S)$ consists of all $K$-tuples of length-$L$ paths where no path has a prefix in $\text{par}(S)$. Now, note that a path has a prefix in $\text{par}(S)$ if and only if it has a prefix in $\min(\text{par}(S))$. Because $\min(\text{par}(S))$ is an antichain (i.e. no two distinct elements in it are a prefix of the same path), disjointness shows that the probability that a length $L$-path sampled from $q(\cdot)$ has a prefix in $\min(\text{par}(S))$ is $\sum_{a_{1:i} \in \min(\text{par}(S))} q(a_{1:i})$. Using these observations, we simplify:

$$\begin{aligned}
&\sum_{\left(a_{1:L}^{(1)}, \ldots, a_{1:L}^{(K)}\right) \in N(S)} \prod_{k=1}^{K} q\left(a_{1:L}^{(k)}\right) = 1 - \sum_{\left(a_{1:L}^{(1)}, \ldots, a_{1:L}^{(K)}\right) \notin N(S)} \prod_{k=1}^{K} q\left(a_{1:L}^{(k)}\right) && (46)\\
&= 1 - \left(1 - \sum_{a_{1:i} \in \min(\text{par}(S))} q(a_{1:i})\right)^K. && (47)
\end{aligned}$$

Thus, the prefix-matching inequalities from Theorem A.2 become:

$$\sum_{a_{1:i} \in S} R_\Phi(a_{1:i}) \le 1 - \left(1 - \sum_{a_{1:i} \in \min(\text{par}(S))} q(a_{1:i})\right)^K \quad \forall S \subseteq V_{\le L+1} \setminus V_0. \tag{48}$$

We now make the key observation that many of these inequalities are redundant. For any $a_{1:i}$ with a proper (i.e. not full) prefix in $\min(\text{par}(S))$, we can add $a_{1:i}$ to $S$ without changing $\min(\text{par}(S))$, keeping the right hand side constant. This also increases the left hand side (since $R_\Phi$ is nonnegative). Thus, the strictest of these inequalities are precisely those where $S$ includes all paths with a proper prefix in $\min(\text{par}(S))$. For a fixed $T = \min(\text{par}(S))$, this makes $S$ the set of all $a_{1:j}$ where $a_{1:i} \in T$ for some $i < j$. Since all antichains are achievable as some $\min(\text{par}(S))$, this turns the above collection of inequalities into

$$\sum_{a_{1:i} \in T} \sum_{j=i+1}^{L+1} \sum_{a_{i+1:j} \in V_{\le j-i}} R_\Phi(a_{1:j}) \le 1 - \left(1 - \sum_{a_{1:i} \in T} q(a_{1:i})\right)^K \quad \forall T \in A(V_{\le L}). \tag{49}$$

This covers the prefix-matching. The target-matching requirement remains the same as in Theorem A.3. Thus, all that remains is to show the objective values is the block efficiency. This holds as $R_\Phi(a_{1:i})$ is the probability that $\Phi$ outputs $a_{1:i}$, and the total number of tokens generated with this output is $i$, so summing over all possible outputs $a_{1:i} \in V_{\le L+1} \setminus V_0$ gives the desired result.

Finally, we can prove the multi-path LP in Theorem 4.3. The only remaining step to derive this is to turn the variables $R_\Phi$ into variables $D_\Phi$ representing node budgets.

*Proof.* By the definition of $D_\Phi$ in Theorem 3.2, we see that

$$D_\Phi(a_{1:i}) = 1 - \sum_{j=1}^{i} \frac{R_\Phi(a_{1:i})}{p(a_{1:i})} \quad \forall a_{1:i} \in V_{\le L+1}. \tag{50}$$

The target-matching condition simply implies that each $D_\Phi(a_{1:L+1}) = 0$. Now, observe that

$$R_\Phi(a_{1:i}) = D_\Phi(a_{1:i-1}) p(a_{1:i}) - D_\Phi(a_{1:i}) p(a_{1:i}) \quad \forall a_{1:i} \in V_{\le L}. \tag{51}$$

for all. Thus, incorporating the nonnegativity constraint on $R_\Phi$, we get

$$1 = D_\Phi(a_{1:0}) \ge D_\Phi(a_{1:1}) \ge \ldots \ge D_\Phi(a_{1:L}) \ge D_\Phi(a_{1:L+1}) = 0 \quad \forall a_{1:L+1} \in V_{L+1}. \tag{52}$$

Next, observe that for any $a_{1:i} \in V_{\le L}$, we have the following telescoping identity:

$$\begin{aligned}
&\sum_{j=i+1}^{L+1} \sum_{a_{i+1:j} \in V_{j-i}} R_\Phi(a_{1:j}) && (53)\\
&= \sum_{j=i+1}^{L+1} \sum_{a_{i+1:j} \in V_{j-i}} D_\Phi(a_{1:j-1}) p(a_{1:j}) - \sum_{j=i+1}^{L+1} \sum_{a_{i+1:j} \in V_{j-i}} D_\Phi(a_{1:j}) p(a_{1:j}) && (54)\\
&= \sum_{j=i}^{L} \sum_{a_{i+1:j+1} \in V_{j+1-i}} D_\Phi(a_{1:j}) p(a_{1:j+1}) - \sum_{j=i+1}^{L+1} \sum_{a_{i+1:j} \in V_{j-i}} D_\Phi(a_{1:j}) p(a_{1:j}) && (55)\\
&= D_\Phi(a_{1:i}) p(a_{1:i}) + \sum_{j=i+1}^{L} \sum_{a_{i+1:j+1} \in V_{j+1-i}} D_\Phi(a_{1:j}) p(a_{1:j+1}) && (56)\\
&\quad - \sum_{j=i+1}^{L} \sum_{a_{i+1:j} \in V_{j-i}} D_\Phi(a_{1:j}) p(a_{1:j}) - 0 && (57)\\
&= D_\Phi(a_{1:i}) p(a_{1:i}) + \sum_{j=i+1}^{L} D_\Phi(a_{1:j}) \left(\sum_{a_{i+1:j+1} \in V_{j+1-i}} p(a_{1:j+1}) - \sum_{a_{i+1:j} \in V_{j-i}} p(a_{1:j})\right) && (58)\\
&= D_\Phi(a_{1:i}) p(a_{1:i}) + \sum_{j=i+1}^{L} D_\Phi(a_{1:j}) (p(a_{1:i}) - p(a_{1:i})) = D_\Phi(a_{1:i}) p(a_{1:i}). && (59)
\end{aligned}$$

This means the condition that all $R_\Phi$ sum to one is automatically satisfied by applying this identity for $i = 0$. This also reduces the antichain condition in the unsimplified multi-path LP to

$$\sum_{a_{1:i} \in T} D_\Phi(a_{1:i}) p(a_{1:i}) \le 1 - \left(1 - \sum_{a_{1:i} \in T} q(a_{1:i})\right)^K \quad \forall T \in A(V_{\le L}). \tag{60}$$

This covers all conditions, so all that remains is to show that the objective reduces to the desired expression. This holds by interchanging the order of summation, and using the telescoping identity:

$$\begin{aligned}
&\sum_{i=1}^{L+1} \sum_{a_{1:i} \in V_i} i R_\Phi(a_{1:i}) = \sum_{i=1}^{L+1} \sum_{j=0}^{i-1} \sum_{a_{1:i} \in V_i} R_\Phi(a_{1:i}) && (61)\\
&= \sum_{j=0}^{L} \sum_{i=j+1}^{L+1} \sum_{a_{1:i} \in V_i} R_\Phi(a_{1:i}) && (62)\\
&= \sum_{j=0}^{L} \sum_{i=j+1}^{L+1} \sum_{a_{1:j} \in V_j} \sum_{a_{j+1:i} \in V_{j-i}} R_\Phi(a_{1:i}) && (63)\\
&= \sum_{j=0}^{L} \sum_{a_{1:j} \in V_j} \sum_{i=j+1}^{L+1} \sum_{a_{j+1:i} \in V_{j-i}} R_\Phi(a_{1:i}) = \sum_{a_{1:j} \in V_{\le L}} D_\Phi(a_{1:j}) p(a_{1:j}). && (64)
\end{aligned}$$

This completes the reduction to the desired form for the multi-path LP.

## B. Proof of Single-Path Information-Agnostic LP

Using the multi-path in Theorem 4.3, it is easy to prove the single-path LP in Theorem 3.3 by reducing it to the case $K = 1$. This works because a valid single-path verification algorithm is precisely the same as a valid $K$-path verification algorithm in the case $K = 1$.

*Proof.* It suffices to show that when $K = 1$, the multi-path information-agnostic LP from Theorem 4.3 reduces to the single-path LP. Indeed, the antichain condition becomes

$$\sum_{a_{1:i} \in T} D_\Phi(a_{1:i}) p(a_{1:i}) \le \sum_{a_{1:i} \in T} q(a_{1:i}) \quad \forall T \in A(V_{\le L}). \tag{65}$$

This forces the pointwise conditions $D_\Phi(a_{1:i}) p(a_{1:i}) \le q(a_{1:i})$, since by taking the singleton antichains $T = \{a_{1:i}\}$. Furthermore, these pointwise conditions imply the antichain conditions through summation. All other conditions and the objective function remain the same. Hence, we obtain the desired single-path LP.

## C. Proof of Block Verification Optimality

Using the single-path LP, we can prove that block verification is optimal in the class of valid single-path verification algorithms (Theorem 3.4). We will use results from Sun et al. (2024b). The idea is to show that $D_{\Phi_{\text{BV}}}$ for the single-path block verification algorithm $\Phi_{\text{BV}}$ are tight in the single-path LP.

*Proof.* From Lemma 4 in Appendix B of Sun et al. (2024b), we have for each path $a_{1:i} \in V_{\le L}$ that

$$P(\tau \ge i|X_{1:i} = a_{1:i}) = w(a_{1:i}) \tag{66}$$

under $\Phi_{\text{BV}}$, where weights $w$ are defined in Equation (4). Now, because $\Phi_{\text{BV}}$ is a valid verification algorithm, we can use the telescoping identity from the proof of Theorem 4.3 at the end of Section A (with $R_{\Phi_{\text{BV}}}$ defined similarly as the distribution of the output of $\Phi_{\text{BV}}$) to show

$$\begin{aligned}
&D_{\Phi_{\text{BV}}}(a_{1:i}) p(a_{1:i}) = \sum_{j=i+1}^{L+1} \sum_{a_{i+1:j} \in V_{j-i}} R_{\Phi_{\text{BV}}}(a_{1:j}) && (67)\\
&= \sum_{j=i+1}^{L+1} \sum_{a_{i+1:j} \in V_{j-i}} P(\tau = j - 1, X_{1:j-1} = a_{1:j-1}, Y = a_j) && (68)\\
&= \sum_{j=i+1}^{L+1} P(\tau = j - 1, X_{1:i} = a_{1:i}) = P(\tau \ge i, X_{1:i} = a_{1:i}) && (69)\\
&= P(\tau \ge i|X_{1:i} = a_{1:i}) P(X_{1:i} = a_{1:i}) = w(a_{1:i}) q(a_{1:i}). && (70)
\end{aligned}$$

Thus, to show block verification is optimal, it suffices to show that for any valid single-path verification algorithm $\Phi$ and path $a_{1:i} \in V_{\le L}$, we have $D_\Phi(a_{1:i}) p(a_{1:i}) \le w(a_{1:i}) q(a_{1:i})$, as then the objective value for $\Phi$ (the block efficiency, i.e. the sum of these $D_\Phi p$ terms) cannot exceed the objective value for $\Phi_{\text{BV}}$ (the sum of the $D_{\Phi_{\text{BV}}} p$ terms) in the single-path LP. The proof is by induction on $i$. For the base case $i = 0$, this is clear as $w(a_{1:0}) q(a_{1:0}) = 1 = D_\Phi(a_{1:0}) p(a_{1:0})$. Now, suppose this statement holds for $i$. To prove it for $i + 1$, we use the single-path conditions to obtain

$$\begin{aligned}
&D_\Phi(a_{1:i+1}) p(a_{1:i+1}) \le D_\Phi(a_{1:i}) p(a_{1:i+1}) && (71)\\
&= D_\Phi(a_{1:i}) p(a_{1:i}) p(a_{i+1}|a_{1:i}) && (72)\\
&\le w(a_{1:i}) q(a_{1:i}) p(a_{i+1}|a_{1:i}) && (73)\\
&= q(a_{1:i+1}) \cdot \frac{p(a_{i+1}|a_{1:i})}{q(a_{i+1}|a_{1:i})} \cdot w(a_{1:i}) && (74)\\
&\le q(a_{1:i+1}) \cdot \min\left\{1, \frac{p(a_{i+1}|a_{1:i})}{q(a_{i+1}|a_{1:i})} \cdot w(a_{1:i})\right\} = q(a_{1:i+1}) w(a_{1:i+1}). && (75)
\end{aligned}$$

The last inequality holds by using the pointwise $D_\Phi p \le q$ bound from the single-path LP. This completes the induction, and thus the proof that block verification is optimal.

## D. Proof of Path Selection Decomposition

In this section, we prove Theorem 4.4, which states that any valid $K$-path verification algorithm can be decomposed into a randomized path selection rule which chooses one of the $K$ paths, and then a valid single-path verification algorithm that operates on an skewed draft distribution.

*Proof.* Let $\Phi$ denote the valid verification algorithm. This takes in $K$ paths $P_1, \ldots, P_K$ i.i.d. sampled from $q(\cdot)$, and samples a nonempty path in $V_{\le L+1}$ using a conditional distribution $\pi(\cdot|P_1, \ldots, P_K)$, which can depend on off-path target and draft distribution values. This is constrained to only output $(X_{1:\tau}, Y)$ where $X_{1:\tau}$ is a prefix of one of $P_1, \ldots, P_K$ and $Y \in V$. Thus, we can conditionally factorize $\pi$ into a prefix selection rule $\pi_1$ on prefixes of $P_1, \ldots, P_K$ conditioned over $P_1, \ldots, P_K$, and an additional token rule $\pi_2$ on $V$ conditioned over $P_1, \ldots, P_K, X_{1:\tau}$:

$$\pi(X_{1:\tau}, Y | P_1, \ldots, P_K) = \pi_1(X_{1:\tau}|P_1, \ldots, P_K) \pi_2(Y | P_1, \ldots, P_K, X_{1,\tau}). \tag{76}$$

For each prefix $a_{1:i}$ of some path in $P_1, \ldots, P_K$, denote its multiplicity $m(a_{1:i}) \ge 1$ as the number of paths that contain it as a prefix. For example, $m(\emptyset) = K$. Then, we define a path selection rule $\pi_3$ on $[K]$ conditioned over $P_1, \ldots, P_K$, as:

$$\pi_3(k_0|P_1, \ldots, P_K) = \sum_{i=0}^{L} \pi_1((P_{k_0})_{1:i}|P_1, \ldots, P_K) m((P_{k_0})_{1:i})^{-1}. \tag{77}$$

To see this is a valid probability distribution, observe that for each distinct $a_{1:i}$ appearing as a prefix of one of $P_1, \ldots, P_K$, when we sum the above formula over all $k_0 \in [K]$, we have exactly $m(a_{1:i})$ terms in the sum above with $(P_{k_0})_{1:i} = a_{1:i}$, each of which are $\pi_1(a_{1:i}|P_1, \ldots, P_K) m(a_{1:i})^{-1}$. Thus, the terms containing $a_{1:i}$ cancel to $\pi_1(a_{1:i}|P_1, \ldots, P_K)$, and summing this over all *distinct* $a_{1:i}$ gives a result of 1, because $\pi_1$ is a valid distribution. Also, define a prefix selection rule $\pi_4$ on prefixes of $P_{k_0}$ conditioned over $P_1, \ldots, P_K, k_0 \in [K]$:

$$\pi_4((P_{k_0})_{1:i}|P_1, \ldots, P_K, k_0) = \frac{\pi_1((P_{k_0})_{1:i}|P_1, \ldots, P_K) m((P_{k_0})_{1:i})^{-1}}{\sum_{i=0}^{L} \pi_1((P_k)_{1:i}|P_1, \ldots, P_K) m((P_k)_{1:i})^{-1}}, \tag{78}$$

which is also a valid probability distribution. We see that when sampling $k_0 \sim \pi_3(\cdot|P_1, \ldots, P_k)$ and then $X_{1:\tau} \sim \pi_4(\cdot|P_1, \ldots, P_K, k_0)$, we have

$$\begin{aligned}
&P(X_{1:\tau} = a_{1:i}|P_1, \ldots, P_K) && (79)\\
&= \sum_{k_0 \in [K]} \pi_3(k_0|P_1, \ldots, P_k) \pi_4(a_{1:i}|P_1, \ldots, P_K, k_0) && (80)\\
&= \sum_{k_0 \in [K], (P_{k_0})_{1:i} = a_{1:i}} \pi_3(k_0|P_1, \ldots, P_k) \pi_4(a_{1:i}|P_1, \ldots, P_K, k_0) && (81)\\
&= \sum_{k_0 \in [K], (P_{k_0})_{1:i} = a_{1:i}} \pi_1(a_{1:i}|P_1, \ldots, P_K) m(a_{1:i})^{-1} && (82)\\
&= m(a_{1:i}) \pi_1(a_{1:i}|P_1, \ldots, P_K) m(a_{1:i})^{-1} = \pi_1(a_{1:i}|P_1, \ldots, P_K). && (83)
\end{aligned}$$

Thus, sampling from $\pi_3$ and then $\pi_4$ is equivalent to sampling from $\pi_1$, so sampling from $\pi$ is equivalent to sampling in the order $\pi_3, \pi_4, \pi_2$. Now, let $\pi_5$ be the distribution formed by sampling from $\pi_4$ and then $\pi_2$. Then sampling from $\pi$ is equivalent to sampling in the order $\pi_3, \pi_5$, where $\pi_3$ is a path selection rule conditioned on $P_1, \ldots, P_K$, and $\pi_5$ returns $(X_{1:\tau}, Y)$ conditioned only the selected path and $P_1, \ldots, P_K$. Now, denote $q^{\pi_3}$ as the true distribution of the path select by $\pi_3$. Then the output of $\Phi$ follows the distribution induced by sampling a *single* path from $q^{\pi_3}$, and sampling from $\pi_5$ conditioned only on that single path (the conditioning over $P_1, \ldots, P_K$ will cancel). To meet target-matching and prefix-matching, $\pi_5$ must correspond to a valid single-path verification algorithm with draft distribution $q^{\pi_3}$ and target distribution $p$. This completes the proof of the decomposition into a path selection rule $\pi_3$ and a valid single-path verification algorithm with draft values being the true distribution of the $\pi_3$-selected path.

## E. Proof of Skewed Draft Distribution Feasibility

Here, we prove Theorem 4.5, which describes when a distribution can be realized as a skewed draft distribution $q^\Gamma$ from a given draft $q$ and path count $K$. The proof is a direct application of Theorem A.1.

*Proof.* Define the bipartite graph $G$ with left vertices $(V_L)^K$, right vertices $V_L$, and edges $E$ consisting of pairs $((P_1, \ldots, P_K), P_k)$ for all $P_1, \ldots, P_K \in V_L$ and $k \in [K]$. Our distribution over left vertices is i.i.d. sampling from $q$, and our distribution over right vertices is $r$. We would like to find when there is a joint distribution on $(V_L)^K \times V_L$ supported on $E$, whose marginals are the left and right vertex distributions. Theorem A.1 shows such a distribution exists if and only if

$$\sum_{P \in S} r(P) \le \sum_{(P_1, \ldots, P_K) \in N(S)} \prod_{k=1}^{K} q(P_k) \quad \forall S \subseteq V_L. \tag{84}$$

Here, $N(\cdot)$ denotes neighborhoods in $G$. Thus, $N(S)$ consists of all $(P_1, \ldots, P_K)$ where some $P_k \in S$. This means the complement of $N(S)$ is precisely $(V_L \setminus S)^K$, so the above becomes

$$\sum_{P \in S} r(P) \le 1 - \left(\sum_{P \in V_L \setminus S} q(P)\right)^K \quad \forall S \subseteq V_L. \tag{85}$$

We are almost at our desired condition, except we need to show this holds for all antichains $S \in A(V_L)$. Indeed, for an antichain $S$, consider the set $P_S \subseteq V_L$ of length-$L$ paths with a prefix in the antichain. No path in $P_S$ can have two distinct elements in $S$ as a prefix. Thus, the mass of $q$ over $S$ is the same as the mass of $q$ over $P_S$:

$$\sum_{a_{1:i} \in S} q(a_{1:i}) = \sum_{a_{1:i} \in S} \sum_{a_{i+1:L} \in V_{L-i}} q(a_{1:L}) = \sum_{a_{1:L} \in P_S} q(a_{1:L}). \tag{86}$$

The same holds for $r$, because it is also a distribution over $V_L$. Thus, the antichain conditions reduce to the conditions for $S \subseteq V_L$ above, as desired.

## F. Proof of Optimal Multi-Path Algorithm Description

Now, we prove Theorem 4.6, which describes the optimal multi-path valid verification algorithm as a solution to a nonlinear optimization problem.

*Proof.* The first part of the theorem is a direct consequence of the fact that block verification is the optimal single-path valid verification algorithm (Theorem 3.4), and any valid multi-path verification algorithm can be decomposed into path selection and valid single-path verification (Theorem 4.4). Now, we prove the second part of the theorem, using this description. Recall from the proof of Theorem 4.5 in Section E that a distribution $q^\Gamma$ can be realized from a given draft $q$ and path count $K$ with a path selection rule if and only if

$$q^\Gamma(a_{1:L}) \le 1 - \left(1 - \sum_{a_{1:L} \in T} q(a_{1:L})\right)^K \quad \forall T \subseteq V_L. \tag{87}$$

This covers the feasibility condition, so all that remains is to show the objective function in the theorem equals the block efficiency for block verification run on $q^\Gamma$. By using the expression for $D_{\Phi_{\text{BV}}} p$ in the proof of Theorem 3.4 in Section C, the objective value in the single-path LP (Theorem 3.3) simplifies to

$$\sum_{a_{1:i} \in V_{\le L}} D_{\Phi_{\text{BV}}}(a_{1:i}) p(a_{1:i}) = \sum_{a_{1:i} \in V_{\le L}} w(a_{1:i}) q^\Gamma(a_{1:i}), \tag{88}$$

where the weights $w$ are defined as in Equation (4), but with $q$ replaced by $q^\Gamma$. Thus, all that remains is to show that

$$w(a_{1:i}) q^\Gamma(a_{1:i}) = \min_{0 \le k \le i} p(a_{k+1:i}|a_{1:k}) q^\Gamma(a_{1:k}). \tag{89}$$

The proof is by induction on $i$. For $i = 0$, this is clear as both sides are one. Now, suppose this statement holds for $i$. To show it is true for $i + 1$, observe that

$$\begin{aligned}
&w(a_{1:i+1}) q^\Gamma(a_{1:i+1}) = \min\left\{1, \frac{p(a_{i+1}|a_{1:i})}{q^\Gamma(a_{i+1}|a_{1:i})} w(a_{1:i})\right\} q^\Gamma(a_{1:i+1}) && (90)\\
&= \min\left\{q^\Gamma(a_{1:i+1}), p(a_{i+1}|a_{1:i}) q^\Gamma(a_{1:i}) w(a_{1:i})\right\} && (91)\\
&= \min\left\{q^\Gamma(a_{1:i+1}), p(a_{i+1}|a_{1:i}) \cdot \min_{0 \le k \le i} p(a_{k+1:i}|a_{1:k}) q^\Gamma(a_{1:k})\right\} && (92)\\
&= \min\left\{q^\Gamma(a_{1:i+1}), \min_{0 \le k \le i} p(a_{k+1:i+1}|a_{1:k}) q^\Gamma(a_{1:k})\right\} && (93)\\
&= \min_{0 \le k \le i+1} p(a_{k+1:i+1}|a_{1:k}) q^\Gamma(a_{1:k}). && (94)
\end{aligned}$$

This completes the proof.

## G. Proof of Optimal Multi-Path Lower Bound

We now prove Theorem 4.7, which lower bounds the objective value in Theorem 4.6.

*Proof.* Denote the minimum value of $q^\Gamma/p$ as

$$\epsilon = \min_{a_{1:i} \in V_{\le L}} \frac{q^\Gamma(a_{1:i})}{p(a_{1:i})}. \tag{95}$$

Then for each $a_{1:i} \in V_{\le L}$ and $0 \le k \le i$, we have the lower bound

$$p(a_{k+1:i}|a_{1:k}) q^\Gamma(a_{1:k}) = \frac{q^\Gamma(a_{1:k})}{p(a_{1:k})} \cdot p(a_{1:i}) \ge \epsilon \cdot p(a_{1:i}). \tag{96}$$

Thus, we have the desired lower bound on the objective value:

$$\sum_{a_{1:i} \in V_{\le L}} \min_{0 \le k \le i} p(a_{k+1:i}|a_{1:k}) q^\Gamma(a_{1:k}) \ge \sum_{a_{1:i} \in V_{\le L}} \epsilon \cdot p(a_{1:i}) = (L + 1)\epsilon. \tag{97}$$

## H. Greedy Polymatroid Connection

Here, we describe the connection between greedy multi-path valid verification algorithms (Theorem 5.1) and the greedy polymatrid algorithm. We start with Theorem 4.6, but only consider the feasibility condition:

$$q^\Gamma(a_{1:L}) \le 1 - \left(1 - \sum_{a_{1:L} \in T} q(a_{1:L})\right)^K \quad \forall T \subseteq V_L. \tag{98}$$

As previously mentioned, the right hand side is a submodular function $\psi(T)$ in $T$. Note that the inequality must also be an equality at $T = V_L$ to ensure that $q^\Gamma$ is a probability distribution. Thus, to find *some* feasible $q^\Gamma$ satisfying these submodular constraints, we can use the greedy polymatroid algorithm from Schrijver et al. (2003), which aims to maximize the sum of $q^\Gamma$ terms given the above constraints. First, we fix any ordering $\{P_1, \ldots, P_M\}$ on $V_L$. Then, a feasible solution is

$$q^\Gamma(P_i) = \psi(\{P_1, \ldots, P_i\}) - \psi(\{P_1, \ldots, P_{i-1}\}). \tag{99}$$

This is precisely what Equation (25) reduces to when the path selection rule $\Gamma$ is induced by the *reversed* global ordering $\{P_M, \ldots, P_1\}$. Thus, greedy multi-path valid verification algorithms are simply outputs of the greedy polymatroid algorithm for the multi-path LP feasibility conditions.

## I. Other Model Families and Datasets

Here, we expand our original evaluations for OPT-6.7B/350M/125M on GSM8K, HumanEval, and MATH500. We broaden our model family coverage to include model pairs Qwen-3 32B/0.6B and Llama-3 70B/8B, which allows us to test the efficacy of our approach on much larger target models. Due to memory constraints, the Llama-3 experiments were run on a Paperspace machine with 4xA6000 and an Intel Xeon Gold 5315Y CPU (32 cores, 3.20 GHz). We further expand the Qwen-3 dataset coverage to include 500 prompts from MGSM and ToolBench, to measure performance on diverse, non-academic tasks. Our block efficiency results for $L = 8$ and temperature 1.0 target sampling are shown in Table 3, and walltime numbers are in Table 4.

Interestingly, for Qwen-3, the single-path block verification baseline, i.e. $K = 1$, is most effective. On GSM8K, block efficiency is 4.32 tokens/$M_p$-call at $K = 1$, but decreases to 3.91, 3.57, and 3.43 for $K = 2, 3, 4$ respectively, while walltime increases from 79.6 to 92.8, 100.5, and 106.1 ms/token. Similar trends hold across HumanEval, MATH500, MGSM, and ToolBench. Likewise, for Llama-3, $K = 1$ again appears to be the optimal setting. Nevertheless, unlike Qwen-3, there can be meaningful gains at higher $K$. On GSM8K, the walltime decreases by nearly 10% from $K = 3$ to $K = 4$.

| Model pair | Dataset | Block efficiency (tokens/$M_p$-call) | | | |
|---|---|---|---|---|---|
| | | $K = 1$ | $K = 2$ | $K = 3$ | $K = 4$ |
| Qwen-3 32B/0.6B | GSM8K | **4.322** | 3.910 | 3.571 | 3.429 |
| | HumanEval | **4.204** | 3.423 | 3.331 | 2.960 |
| | MATH500 | **4.342** | 3.917 | 3.693 | 3.411 |
| | MGSM | **4.329** | 3.973 | 3.468 | 3.445 |
| | ToolBench | **3.090** | 2.706 | 2.791 | 2.681 |
| Llama-3 70B/8B | GSM8K | **4.943** | 4.430 | 4.271 | 4.625 |
| | HumanEval | **5.993** | 4.806 | 4.473 | 4.370 |

*Table 3.* We compute the block efficiency (tokens per target model call) for decoding with GBV, for target-draft model pairs Qwen-3 32B/0.6B and Llama-3 70B/8B on up to 500 prompts from each of the datasets GSM8K, HumanEval, and MATH500, MGSM, and ToolBench (only the first two for Llama-3). Larger numbers are better. In almost all settings, efficiency decreases monotonically as $K$ increases from 1 (block verification baseline) to 4.

In our Llama-3 70B/8B experiments, we profiled draft tree size and saw that it grows roughly linearly with $K$, at around 9, 16, 24, 29 for $K = 1, 2, 3, 4$. Across the $K$ sweep, the fraction of walltime spent in draft and target passes remains nearly constant (around 50% draft and 40% target), and the peak target and draft KV-cache footprints remain in a narrow band (target is around 80 MB on GSM8K and 110 MB on HumanEval, with the draft being around 40 MB for both).

| Model pair | Dataset | Walltime (ms/token) | | | |
|---|---|---|---|---|---|
| | | $K = 1$ | $K = 2$ | $K = 3$ | $K = 4$ |
| Qwen-3 32B/0.6B | GSM8K | **79.638** | 92.823 | 100.547 | 106.123 |
| | HumanEval | **84.166** | 106.051 | 109.215 | 124.554 |
| | MATH500 | **81.517** | 91.133 | 97.880 | 106.575 |
| | MGSM | **80.992** | 90.312 | 102.296 | 105.387 |
| | ToolBench | **113.563** | 132.477 | 128.405 | 133.973 |
| Llama-3 70B/8B | GSM8K | **114.123** | 133.188 | 136.272 | 123.545 |
| | HumanEval | **96.063** | 124.540 | 131.889 | 135.186 |

*Table 4.* We compute the walltimes (ms/token) for decoding with GBV, for target-draft model pairs Qwen-3 32B/0.6B and Llama-3 70B/8B on up to 500 prompts from each of the datasets GSM8K, HumanEval, and MATH500, MGSM, and ToolBench (only the first two for Llama-3). Smaller numbers are better. In almost all settings, walltime increases monotonically as $K$ increases from 1 (block verification baseline) to 4.

This shows that increasing $K$ scales FLOPs and KV traffic in proportion to the larger tree, rather than changing the draft bottleneck. Even if block efficiency is high, end-to-end walltime degrades with $K$.

For Qwen-3 32B/0.6B, we performed the same profiling with similar results. Again, draft tree size grows approximately linearly with $K$. The peak KV-cache footprint also stays in a narrow band as $K$ increases, with the target ranging from roughly 60 to 120 MB across datasets and the draft from around 30 to 50 MB. Further, draft and target pass times also remain nearly constant relative to the walltime. However, compared to Llama-3, the key difference is that 70% of time is spent in drafting and only around 20% is in the batched target forward pass, with only small variations across $K$.

The target forward pass dominates the cost for Llama-3 significantly more than for Qwen-3. We also observe worse walltimes for the same block efficiencies. For example, Qwen-3 on ToolBench sees essentially the same walltimes for $K = 1$ and $K = 2$ as Llama-3 on GSM8K, even though Llama-3 has significantly higher block efficiencies than Qwen-3 (around 1.9 and 1.7 higher tokens/$M_p$-call for $K = 1$ and $K = 2$). Differences in hardware setups may additionally explain and influence these relative target and draft costs.

## J. Temperature Ablations

To measure the impact of temperature on walltime speedups in GBV, we evaluate GBV on Qwen-3 32B/0.6B for GSM8K (500 prompts) with temperatures 0.2, 0.4, 0.6, 0.8, also including the temperature 1.0 run from Table 3. Our results are shown in Table 5.

Importantly, we find that GBV performs better at low temperature settings, which directly opposes block verification trends. Whereas standard block verification (the $K = 1$ rows) walltimes increase from under 80 ms/token to over 90 ms/token from temperatures 0.2 to 1.0, GBV with $K = 3$ sees its walltimes decrease from over 100 ms/token at temperature 1.0 to under 86 ms/token for lower temperatures (0.2, 0.4, 0.6), with its highest throughput at temperature 0.6. These results also show that temperature 1.0 sampling achieves over 10% lower throughput than all other GBV $K = 3$ settings, so our results in Section 6 actually reflect GBV in its worst-performing setting.

Even as we noted in Section I and Table 3 that standard BV may outperform GBV for Qwen-3 32B/0.6B, this finding no longer holds at low temperatures. For example, GBV with $K = 3$ achieves a throughput of around 5.6% higher tokens/s than BV when the target temperature is 0.2. Even at slightly higher temperatures of 0.4 and 0.6, GBV achieves a higher block efficiency than BV, and achieves similar throughput. Thus, even for model pairs where GBV with $K > 1$ does not outperform BV at temperature 1.0 sampling, it may still be preferable over BV at low temperatures.

| $K$ | $M_p$ Temp. | Block Efficiency (tokens/$M_p$-call) | Throughput (tokens/s) | Walltime (ms/token) |
|---|---|---|---|---|
| 1 | 0.2 | 3.867 | 11.034 | 90.626 |
| 1 | 0.4 | 4.313 | 12.407 | 80.598 |
| 1 | 0.6 | 4.308 | 12.368 | 80.851 |
| 1 | 0.8 | **4.430** | **12.761** | **78.362** |
| 1 | 1.0 | 4.322 | 12.557 | 79.638 |
| 3 | 0.2 | 4.219 | 11.661 | 85.759 |
| 3 | 0.4 | 4.333 | 11.911 | 83.954 |
| 3 | 0.6 | **4.492** | **12.149** | **82.311** |
| 3 | 0.8 | 4.161 | 11.341 | 88.173 |
| 3 | 1.0 | 3.571 | 9.946 | 100.547 |

*Table 5.* We evaluate how temperature impacts the block efficiency, throughput, and walltime for GBV with $K = 1, 3$ when run on Qwen-3 32B/0.6B with GSM8K (500 prompts) and $L = 8$. We use temperature 0.2, 0.4, 0.6, 0.8, and 1.0 sampling from the target model. While BV ($K = 1$) performs best at high temperatures (0.8, 1.0), GBV ($K = 3$) works better at low temperatures (0.2, 0.4, 0.6).

## K. Draft Length Ablations

Here, we provide ablation experiments on $L$, the draft block length. We extend our $L = 8$ results for Qwen-3 32B/0.6B on GSM8K with temperature 1.0 target sampling to larger draft lengths: $L = 16$ and $L = 24$. Our results are shown in Table 6.

As $L$ increases, block efficiency improves only modestly, while throughput degrades rapidly. For example, at $K = 1$, the block efficiency increases from 4.32 for $L = 8$ to 5.67 and 5.79 for $L = 16$ and $L = 24$, but the walltime grows from roughly 80 ms/token to 103 ms/token and 140 ms/token. The effect is worse for $K \ge 2$, where moving from $L = 8$ to $L = 24$ more than doubles the walltime.

The draft and target costs also shift substantially: the draft time, as a percentage of the end-to-end walltime, grows from about 71% at $L = 8$ to 80% and 86% at $L = 16, 24$, while the target share drops to as low as 10%. Coupled with our analysis of the draft bottleneck in Section I, this indicates longer blocks increase aggregate cost by pushing more work into the draft bottleneck.

| $L$ | $K$ | Block Efficiency (tokens/$M_p$-call) | Walltime (ms/token) | Draft Cost (%walltime) | Target Cost (%walltime) |
|---|---|---|---|---|---|
| | **1** | **4.322** | **79.638** | **71.5** | **21.3** |
| 8 | 2 | 3.910 | 92.823 | 71.3 | 21.0 |
| | 3 | 3.571 | 100.547 | 71.1 | 21.1 |
| | 4 | 3.429 | 106.123 | 70.8 | 21.3 |
| | **1** | **5.667** | **102.970** | **81.7** | **13.2** |
| 16 | 2 | 4.016 | 149.775 | 81.0 | 13.3 |
| | 3 | 3.915 | 155.406 | 80.5 | 13.6 |
| | 4 | 3.742 | 163.200 | 80.1 | 13.9 |
| | **1** | **5.794** | **140.411** | **86.0** | **9.9** |
| 24 | 2 | 4.275 | 196.937 | 85.0 | 10.2 |
| | 3 | 3.945 | 218.631 | 84.3 | 10.8 |
| | 4 | 3.628 | 240.142 | 83.4 | 11.5 |

*Table 6.* We evaluate GBV with $1 \le K \le 4$ for Qwen-3 32B/0.6B temperature 1.0 sampling on GSM8K (500 prompts), over varying draft block lengths $L = 8, 16, 24$. We report block efficiency, walltime, and draft and target forward pass runtimes as percentages of end-to-end walltime. We find that around $L = 8$ is an ideal length for avoiding more pronounced draft bottlenecks.

## L. Multi-Path Comparison

To empirically compare GBV to other multi-path methods, we implement six other speculative decoding algorithms in our code: standard speculative decoding (Leviathan et al., 2023; Chen et al., 2023), block verification (Sun et al., 2024b), NSS (Miao et al., 2024), SpecInfer (Miao et al., 2024), SpecTr (Sun et al., 2023), and traversal verification (Weng et al., 2025). SpecInfer provably improves NSS and block verification provably improves standard speculative decoding, so we only benchmark GBV against SpecInfer, SpecTr, and block verification.

We run comparison experiments for Llama-3 70B/8B on GSM8K (the same 500 prompts as previous experiments) for $L = 8$. We test $K = 2, 3$ as well as temperature 0.2, 1.0 sampling from the target model. Our block efficiency, throughput, and walltime numbers are shown in Table 7. Due to poor preliminary decoding rates and Llama-3 70B memory footprint, we do not run SpecTr and SpecInfer, the worst-performing temperature 1.0 algorithms, at temperature 0.2.

For temperature 1.0 sampling, GBV and traversal verification perform significantly better than SpecTr and SpecInfer. For both $K = 2, 3$, GBV achieves over 1.1 token/s higher throughput than SpecTr and over 1.6 token/s higher than SpecInfer. While traversal verification does outperform GBV in these settings, coming out on top, the incremental gains are less significant: GBV achieves around 0.6 fewer token/s for $K = 2$ and 0.9 fewer token/s for $K = 3$.

| $M_p$ Temp. | $K$ | Method | Block Efficiency (tokens/$M_p$-call) | Throughput (tokens/s) | Walltime (ms/token) |
|---|---|---|---|---|---|
| 1.0 | 2 | GBV | 4.430 | 7.508 | 133.188 |
| | | SpecTr | 3.716 | 6.355 | 157.365 |
| | | SpecInfer | 3.259 | 5.603 | 178.480 |
| | | **Traversal** | **4.760** | **8.114** | **123.245** |
| 1.0 | 3 | GBV | 4.271 | 7.338 | 136.272 |
| | | SpecTr | 3.540 | 6.211 | 161.002 |
| | | SpecInfer | 3.239 | 5.686 | 175.879 |
| | | **Traversal** | **4.779** | **8.260** | **121.065** |
| 0.2 | 2 | **GBV** | **6.730** | **11.415** | **87.602** |
| | | Traversal | 5.650 | 9.773 | 102.319 |
| 0.2 | 3 | **GBV** | **5.663** | **9.775** | **102.299** |
| | | Traversal | 5.763 | 9.962 | 100.379 |

*Table 7.* We compare GBV, SpecTr, SpecInfer, and traversal verification for Llama-3 70B/8B on GSM8K (500 prompts). We report block efficiency and throughput (higher is better), and walltime (lower is better), for $K = 2, 3$ and temperature 0.2, 1.0 sampling from the target model. While traversal verification outperforms other methods for temperature 1.0, GBV achieves over 1.5 tokens/s higher throughput at temperature 0.2.

On the other hand, at lower temperatures like 0.2, the trend flips: GBV now performs better than traversal verification. While throughput and block efficiency gains are negligible for $K = 3$ (only around 0.1 more tokens/$M_p$-call and 0.2 higher token/s), the benefits for $K = 2$ are significant: GBV achieves with over 1.6 higher token/s than traversal verification, and over 1.1 higher tokens/$M_p$-call. In fact, GBV at temperature 0.2 with $K = 2$ achieves the highest throughput by far out of all tested settings: no other method for Llama-3 70B/8B achieves over 10 tokens/s throughput. This suggests that GBV outperforms traversal verification for low temperatures and sharper $p$ distributions.
