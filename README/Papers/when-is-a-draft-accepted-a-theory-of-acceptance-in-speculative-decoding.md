# When Is a Draft Accepted? A Theory of Acceptance in Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Aaryam Sharma
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-06-29
> - **Identifier:** arXiv:2606.30265v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2606.30265v1)
> - **Ingest source:** `README/Papers/pdfs/when-is-a-draft-accepted-a-theory-of-acceptance-in-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2606.30265))
> - **Source SHA-256:** `bbe6f221c16e34bde65aab394ce166ccc96a702561fbeec0cf70664be89fa31e`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Revisiting Lossy Verification in Speculative Decoding: Mechanisms, Trade-offs, and Failure Modes](./revisiting-lossy-verification-in-speculative-decoding-mechanisms-trade-offs.md) — Distinguish proof of a sampling law from a numerical test of an implementation.
- [Total Variation Distance Estimation in Autoregressive Models](./total-variation-distance-estimation-in-autoregressive-models.md) — Distinguish proof of a sampling law from a numerical test of an implementation.
- **Papers:** [Vega-Fafnir: Is Greedy Decoding the Same Decoding? Where Rounding Noise in Speculative Verification Comes From and What Removing It Costs](./vega-fafnir-is-greedy-decoding-the-same-decoding-where-rounding-noise-in-speculative.md) — cites this paper (arXiv:2606.30265)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (DOI 10.1145/3620666.3651335)

---

# When Is a Draft Accepted? A Theory of Acceptance in Speculative Decoding

**Aaryam Sharma**<sup>\*</sup>

_a584shar@uwaterloo.ca_

_Independent Researcher_

_Waterloo, Ontario, Canada_

<sup>\*</sup>Website: https://aaryam.info/

## Abstract

Speculative decoding accelerates language model inference by using a fast drafter to propose candidate tokens that are then verified by a larger target model. Existing theory largely studies the stochastic, distribution-preserving setting, where the goal is to exactly sample from the target distribution. In contrast, many practical systems use greedy decoding, relaxed acceptance rules, or tree-based candidate sets, where success is governed by local ranking and threshold events rather than exact distributional equality. We develop a theory for these regimes. We identify that many common acceptance criteria have rejection regions that can be characterized as lower level sets of the target distribution. For these, we characterize the exact KL divergence required for rejection yielding exact certificates and sharp margin-based bounds for strict greedy decoding, additive and multiplicative relaxed acceptance, top-(m) relaxed criteria, and entropy-thresholded acceptance. We then extend the framework to greedy tree decoding, deriving exact and margin-only certificates for when the target greedy token remains covered by the drafter's top-(m) candidates. Finally, we evaluate the resulting certificates on Qwen3 models, showing that relaxed and tree-based criteria substantially enlarge the region of certified acceptance, especially on decoding steps with low target model distribution margin. These results complement existing distribution-preserving analyses of speculative decoding by characterizing the deterministic local acceptance events common in practical inference systems.

## 1 Introduction

Most autoregressive LLMs generate only one token at a time. This means that generating $t$ tokens requires $t$ forward passes since each output token becomes part of the input for the next token. This is increasingly expensive as the size of deployed models grows. In a time when LLMs are being deployed in latency-sensitive applications, this bottleneck is a major concern.

Speculative decoding is a technique that addresses this limitation by introducing a smaller, faster draft model that proposes one or more future tokens that the larger target model verifies in parallel. The foundational speculative decoding and speculative sampling algorithms showed that this approach can significantly accelerate generation while maintaining the same output distribution as the target model (Leviathan et al., 2023; Chen et al., 2023).

These drafters range from lightweight n-gram proposals to trained neural models that share layers, hidden states, or embeddings with the target model, and drafts may be produced as a single sequence or as a tree of candidate continuations (Section 2).

The performance of a speculative decoding technique is typically measured using the length of tokens accepted as well as latency and throughput gains. However, these metrics are not always measured in the same setting. While many speculative decoding methods aim to match the target model distribution exactly, a large focus of recent research has been on relaxing this requirement. These relaxed criteria furnish substantial practical performance benefits, yet have received comparatively little theoretical treatment.

Indeed, most theoretical analyses of speculative decoding today focus on the exact sampling setting, studying stochastic sampling, unbiasedness, or optimal transport (Yin et al., 2024; Sun et al., 2023; Ahn et al., 2023). This leaves open the deterministic, local questions that govern the methods used in practice: greedy decoding, relaxed greedy decoding, and tree-based greedy variants.

This paper seeks to address this gap by providing a theoretical analysis of the local properties of speculative decoding. We begin by analyzing a family of acceptance methods under the bounds of KL divergence between target and draft output distributions. Our primary observation is that many practical acceptance rules, including greedy acceptance, relaxed acceptance, and even Medusa-style relaxed acceptance, can be characterized as lower level sets of the target distribution. We hence convert the problem of acceptance into a question about how much KL divergence is required before a draft can be rejected. We provide exact certificates such that if the target model and draft model KL divergences are smaller than the certificate we guarantee acceptance. We provide tight lower and upper bounds to these thresholds. We also similarly analyze a simple tree-based greedy decoding method relating the branching amount to local acceptance. Finally, we compute statistics on model output distributions of Qwen3 models (Yang et al., 2025) and empirically analyze the bounds derived in our theoretical analysis.

Our contributions are as follows:

- We develop a unified certificate for single draft token acceptance criteria whose rejection regions are lower level sets of the target distribution, obtaining bounds on strict greedy, additive relaxation, multiplicative relaxation, top-$m$ relaxed acceptance, and entropy-based acceptance as corollaries.
- We derive tight lower and upper bounds on the exact minimum KL required for rejection, and construct examples showing that these bounds are tight for various acceptance criteria.
- We extend the single draft token framework to greedy tree decoding when branching with factor $m$, deriving exact conditions for acceptance and general bounds. We also derive a universal $\log(m + 1)$ upper bound on the tree certificate, extending the $\log(2)$ ceiling of the single-token case.
- We empirically evaluate the resulting certificates on Qwen3 models (Yang et al., 2025) and show how relaxed and tree-based criteria enlarge the region of certified acceptance, especially on low confidence steps.

## 2 Related Works

Speculative execution predates modern language models, but its use for neural autoregressive decoding was developed in the context of blockwise parallel decoding by Stern et al. (2018) who proposed predicting several future positions in parallel and accepting the longest prefix verified by the target model. The modern LLM formulation based on speculative sampling was introduced by Leviathan et al. (2023) and Chen et al. (2023) who showed that this method can exactly sample from the target model distribution while achieving significant speedups.

**Architectural variants.** Much subsequent research improves the algorithm through architectural changes to the drafter. Kangaroo and Draft & Verify reuse parts of the target model itself within the draft model (Zhang et al., 2024; Liu et al., 2024). Multi-head approaches such as Medusa and Hydra attach additional heads that predict future tokens based on the last target hidden state (Cai et al., 2024; Ankner et al., 2024). Models such as EAGLE, HASS, and Combined Token/Embedding Speculators use drafters that share hidden states or embeddings with the target model (Li et al., 2024a;b; 2026; Wertheimer et al., 2024; Zhang et al., 2025), and parallel drafters such as DFlash use target hidden states to generate drafts in a single forward pass, while PARD-2 can run on both target model hidden states and standalone (Chen et al., 2026; An et al., 2026a;b).

**Acceptance criteria.** Another popular research direction explores alternatives to exact-match acceptance. Medusa and Hydra relax exact matching with an entropy-based criterion that admits high-probability nongreedy tokens (Cai et al., 2024; Ankner et al., 2024). Popular inference libraries provide similar support: TensorRT-LLM uses a multiplicative margin for greedy decoding, while SGLang offers a multiplicative, sampling-based relaxation (NVIDIA Corporation, 2026; Zheng et al., 2024; SGLang Team, 2026). Fuzzy Speculative Decoding determines acceptance using divergences between the target and draft distributions (Holsman et al., 2025), and SPRINTER introduces a verifier that calls the target model only when the verifier rejects a draft (Zhong et al., 2025). MARS additionally accounts for the margin between the top two target tokens, accepting the second-most-likely token when it is close enough to the most likely one (Song et al., 2026). In another line of work, tree-based methods such as SpecInfer, EAGLE-2, and SEQUOIA explore multiple draft sequences in parallel where draft tokens are proposed and verified as a tree (Miao et al., 2024; Li et al., 2024b; Chen et al., 2024).

**Theoretical analysis.** Most theoretical work targets the distribution-preserving setting. SpecTr formulates speculative decoding through optimal transport and studies transport-based acceptance rules (Sun et al., 2023), and SpecTr++ improves the resulting transport plan (Ahn et al., 2023). Yin et al. (2024) model speculative decoding as a Markov chain, derive expected-rejection formulas, prove the optimality of standard rejection-based speculative decoding within an unbiased algorithm class, and study batch decoding and the trade-off between inference cost and output quality. These results, close to ours in spirit, focus on stochastic output preservation and rejection-based efficiency. In contrast, we study deterministic local acceptance in strict greedy, relaxed acceptance, entropy-based, and tree-based criteria. Our analysis asks when local acceptance is stable when draft and target model distributions diverge.

## 3 Preliminaries

### 3.1 Speculative Decoding

In this section, we provide a mathematical formulation for speculative decoding, and introduce the necessary notation and definitions to facilitate our theoretical analysis.

Let us define the current sequence of tokens as $x_0, ..., x_n$. In a standard autoregressive decoding process, the model generates the next token $x_{n+1}$ based on the previous tokens $x_0, ..., x_n$. This is highlighted in Algorithm 1. However, this technique is limited in that it can only generate one token at a time. On the other hand, a transformer forward pass can score multiple positions in parallel once a sequence is given. Speculative decoding exploits this by drafting several tokens cheaply and verifying them with one target-model call.

In speculative decoding, a smaller draft model is introduced. This model is typically significantly faster than the target model. Given the same input sequence, this model is used to generate a sequence of $k$ draft tokens $y_1, ..., y_k$. The larger target model then verifies the correctness of these $k$ tokens in parallel, and accepts a prefix of these tokens based on a certain acceptance criterion. Often, the first rejected token is resampled from the target model, and if no tokens are rejected the target model generates an extra token.

Let us define $p(\cdot | x_0, ..., x_n)$ as the probability distribution of the next token $x_{n+1}$ for the target model, and $q(\cdot | x_0, ..., x_n)$ as the analogous probability distribution for the draft model.

```text
Algorithm 1 Autoregressive Decoding
Input: Prefix x_{1:n}, target model p
1: for t = n + 1, n + 2, ... do
2:   Sample x_t ~ p(. | x_{1:t-1})
3: end for

Algorithm 2 Speculative Decoding (General)
Input: Prefix x_{1:n}, draft model q, target model p, draft length k
1: Draft: Sample y_1, ..., y_k from q
2: Verify: Compute p(. | x_{1:n}, y_{1:i-1}) for i = 1, ..., k
3: Accept: Accept a prefix y_{1:tau} for some tau <= k
```

While several algorithms exist for speculative decoding, among the most commonly used are speculative sampling and greedy decoding. Speculative sampling is a sampling approach that exactly simulates the target model's output distribution. Here, the draft tokens are sampled according to the draft model's probability distribution, and accepted based on a probabilistic acceptance criterion. Greedy decoding, on the other hand, is a deterministic approach wherein the draft tokens proposed are those with the highest probability, and a token is accepted iff it is the token with the highest probability under the target model distribution and its prefix has been accepted. For speculative sampling, we define for any two probability distributions $p$ and $q$ the distribution $[p - q]_+$ as the normalized probability distribution of $\max(0, p - q)$. A standard result establishes that under speculative sampling, the per-token acceptance probability equals $1 - \mathrm{TV}(p, q)$ (Leviathan et al., 2023; Yin et al., 2024).

```text
Algorithm 3 Speculative Sampling (Chen et al., 2023; Leviathan et al., 2023)
Input: Prefix x_{1:n}, draft model q, target model p, draft length k
1: for i = 1, ..., k do
2:   Sample y_i ~ q(. | x_{1:n}, y_{1:i-1})
3: end for
4: for i = 1, ..., k do
5:   Let p_i(.) := p(. | x_{1:n}, y_{1:i-1}), q_i(.) := q(. | x_{1:n}, y_{1:i-1})
6:   Sample r ~ Uniform[0, 1]
7:   if r <= min(1, p_i(y_i) / q_i(y_i)) then
8:     Accept y_i
9:   else
10:    Resample y_i ~ [p_i - q_i]_+(.). Break.
11:  end if
12: end for

Algorithm 4 Greedy Speculative Decoding
Input: Prefix x_{1:n}, draft model q, target model p, draft length k
1: for i = 1, ..., k do
2:   y_i <- arg max_v q(. | x_{1:n}, y_{1:i-1})
3: end for
4: for i = 1, ..., k do
5:   Let p_i(.) := p(. | x_{1:n}, y_{1:i-1})
6:   if y_i = arg max_v p_i(v) then
7:     Accept y_i
8:   else
9:     y_i <- arg max_v p_i(v). Break.
10:  end if
11: end for
```

### 3.2 Relaxed Greedy Acceptance

Strict greedy acceptance requires the draft token to coincide with the target's argmax. Several practical systems relax this requirement, accepting draft tokens whose target probability is close to that of the argmax. We analyze two such criteria.

Let $p_i(\cdot) := p(\cdot | x_{1:n}, y_{1:i-1})$ denote the target distribution at step $i$, and let $x_i^* := \arg\max_v p_i(v)$ be the target's argmax. We consider:

- **Additive relaxation** with margin $t \in [0, 1]$: accept $y_i$ if $y_i = x_i^*$ or $p_i(y_i) > p_i(x_i^*) - t$.
- **Multiplicative relaxation** with factor $\alpha \in (0, 1]$: accept $y_i$ if $y_i = x_i^*$ or $p_i(y_i) > \alpha \cdot p_i(x_i^*)$.

Strict greedy decoding is recovered by setting $t = 0$ or $\alpha = 1$. The multiplicative form is used in TensorRT-LLM relaxed acceptance (NVIDIA Corporation, 2026), while we will demonstrate that additive margins provide useful theoretical guarantees. Both criteria modify only the acceptance test in Algorithm 4; the drafting step is unchanged.

### 3.3 Tree-Based Greedy Decoding

Tree-based speculative decoding generalizes the linear draft sequence to a tree of candidate continuations, allowing multiple drafts to be verified in parallel (Miao et al., 2024; Li et al., 2024b; Chen et al., 2024). Our analysis focuses on a simple symmetric tree where at each level $i = 1, ..., k$, the drafter proposes the top $m$ tokens under the draft distribution producing $m^k$ candidate sequences.

Formally, let $\mathrm{top}_m(q_i)$ denote the set of $m$ tokens with highest probability under $q_i$. A path $(y_1, ..., y_k)$ in the tree is accepted up to depth $\tau$ if, for every $i \le \tau$, the target argmax $x_i^*$ lies in $\mathrm{top}_m(q_i)$ conditioned on $y_{1:i-1}$. The accepted token at each level is $x_i^*$ itself.

Setting $m = 1$ recovers strict greedy decoding. Larger $m$ trades verification cost (which scales with the number of tree nodes) for a higher chance that the target argmax is covered at each level.

## 4 Single Draft Token Acceptance Criteria

A draft token is accepted or rejected according to a criterion comparing it against the target distribution $p$. The acceptance criteria of several practical speculative decoders such as strict greedy decoding, additive and multiplicative relaxation, and entropy-thresholded acceptance, all reject a draft token exactly when it lies in a lower level set of $p$. In this section, we prove that a single exact KL certificate governs the acceptance of every such criterion. We apply this result to the individual acceptance criteria as corollaries from which we derive interpretable lower and upper bounds and show that they are tight by constructing examples.

### 4.1 Setup

Throughout this section, we fix a decoding step, thereby fixing our conditioning context. We thus suppress the dependence on the prefix $x_{1:n}$ since all the probabilities and results are conditioned on this context prefix. We write $p, q \in \Delta^{|V|-1}$ for the target and draft distributions over the vocabulary $V$, and

$$x_0 := \arg\max_{v \in V} p(v)$$

for the target's argmax. We assume throughout that $x_0$ is unique.

When $q$ has multiple modes, we assume the worst case for acceptance, that if any mode of $q$ lies in the rejection region, the drafter selects it. This makes our results valid under any deterministic tie-breaking rule even in the worst case.

A _rejection region_ is a set $R \subseteq V \setminus \{x_0\}$ such that the draft is rejected precisely when $\arg\max_v q(v) \cap R \neq \emptyset$. As KL divergence is a common training objective for speculative drafters, the quantity of interest is the minimum KL divergence that permits rejection,

$$R_p(R) := \inf\left\{ \mathrm{KL}(p \,\|\, q) : \arg\max_v q(v) \cap R \neq \emptyset \right\}.$$

This is the exact certificate for the acceptance criterion, since $\mathrm{KL}(p \,\|\, q) < R_p(R)$ guarantees acceptance for any $q$. In this section, our acceptance criteria are of the form $p(v) > c$ for some constant $c$ that may depend on $p$. Hence, $R = \{v \in V : p(v) \le c\}$ is a lower level set of $p$. The discussions below aim to explore the setting where $\mathrm{KL}(p \,\|\, q) \le \epsilon$ holds.

Since target language models use a softmax output layer, we assume throughout this section that $p(v) > 0$ for every $v \in V$. The arguments can be extended to distributions with zero coordinates by restricting to the support of $p$, but the full-support case is the relevant one for our setting.

### 4.2 Exact Certificate for Single-Token Acceptance

**Lemma 4.1** (Reduction to single-token problems). _For any token $x_1 \in V \setminus \{x_0\}$, define_

$$M(x_1) := \inf_{q \in \Delta^{|V|-1}} \mathrm{KL}(p \,\|\, q) \quad \text{subject to} \quad q(v) \le q(x_1) \text{ for all } v \in V.$$

_Then $R_p(R) = \min_{x_1 ∈ R} M(x_1)$._

_Proof._ The constraint in $M(x_1)$ forces $x_1$ to be a mode of $q$. If $\arg\max_v q(v) \cap R \neq \emptyset$, then choosing $x_1$ to be that argmax shows $q$ is feasible for $M(x_1)$, so $\mathrm{KL}(p \,\|\, q) \ge M(x_1) \ge \min_{x_1 \in R} M(x_1)$.

Conversely, the minimizer of any $M(x_1)$ with $x_1 \in R$ has $x_1$ as a mode, hence its argmax lies in $R$, so it is feasible for $R_p(R)$. The two bounds coincide.

**Lemma 4.2** (Single Token Minimizer). _Fix $x_1 \in V \setminus \{x_0\}$. Let $c(x_1)$ be the unique level guaranteed by Lemma A.3, and set_

$$A(x_1) := \{x_1\} \cup \{v \neq x_1 : p(v) > c(x_1)\}, \qquad s(x_1) := \sum_{v \in A(x_1)} p(v).$$

_Then the minimizer of $M(x_1)$ is_

$$q^*(v) = \begin{cases} c(x_1) & v \in A(x_1), \\ p(v) & v \notin A(x_1), \end{cases}$$

_with_

$$c(x_1) = \frac{s(x_1)}{|A(x_1)|},$$

_and_

$$M(x_1) = s(x_1) \cdot \mathrm{KL}\left( \frac{p|_{A(x_1)}}{s(x_1)} \,\Big\|\, \mathrm{Unif}(A(x_1)) \right).$$

_Proof._ First, we observe that the problem is convex, since KL is convex in its second argument and the constraints are linear. The interior of the simplex is strictly feasible, so KKT conditions are necessary and sufficient.

With simplex multiplier $μ$ and inequality multipliers $λ_v ≥ 0$ for $v ≠ x_1$, we obtain the Lagrangian as:

$$L(q, \lambda, \mu) = \mathrm{KL}(p \,\|\, q) + \sum_{v \neq x_1} \lambda_v \left( q(v) - q(x_1) \right) + \mu \left( \sum_v q(v) - 1 \right).$$

Stationarity gives the conditions

$$-\frac{p(v)}{q(v)} + \lambda_v + \mu = 0 \quad \text{for } v \neq x_1,$$

$$-\frac{p(x_1)}{q(x_1)} - \sum_{v \neq x_1} \lambda_v + \mu = 0.$$

Let $c := c(x_1)$ and $A := A(x_1)$. Let us verify each KKT condition at $q^*$. For $v \notin A$, we have $q^*(v) = p(v)$, so stationarity forces $\lambda_v + \mu = 1$. The constraint $q^*(v) \le q^*(x_1) = c$ holds since $p(v) \le c$ for $v \notin A$. We set $\lambda_v = 0$, giving $\mu = 1$, and also satisfying complementary slackness for these inequality conditions.

For $v ∈ A \setminus \{x_1\}$, we have $q^*(v) = c$, and stationarity gives $λ_v = p(v)/c - μ = p(v)/c - 1$. Since $v ∈ A \setminus \{x_1\}$ requires $p(v) > c$, we get $λ_v > 0$. The constraint $q^*(v) = q^*(x_1)$ is active, so complementary slackness holds. The remaining stationarity condition at $x_1$ is

$$\frac{p(x_1)}{c} = \mu - \sum_{v \neq x_1} \lambda_v = 1 - \sum_{v \in A \setminus \{x_1\}} \left( \frac{p(v)}{c} - 1 \right).$$

Multiplying through by $c$ and rearranging, this is equivalent to $|A| \cdot c = p(x_1) + \sum_{v \in A \setminus \{x_1\}} p(v) = \sum_{v \in A} p(v)$, which is the defining equation of $c$. Finally, $q^*$ satisfies the simplex constraint since by the same identity, $\sum_v q^*(v) = |A| \cdot c + \sum_{v \notin A} p(v) = \sum_{v \in A} p(v) + \sum_{v \notin A} p(v) = 1$. At $q^*$, the terms for $v \notin A$ contribute zero to the KL since $q^*(v) = p(v)$. Writing $s := s(x_1)$ and $k := k(x_1) := |A|$, and using $c = s/k$,

$$M(x_1) = \sum_{v \in A} p(v) \log \frac{p(v)}{c} = \sum_{v \in A} p(v) \log \frac{k \cdot p(v)}{s} = s \sum_{v \in A} \frac{p(v)}{s} \log \frac{p(v)/s}{1/k}.$$

The final expression is exactly $s \cdot \mathrm{KL}\left( p|_A/s \,\|\, \mathrm{Unif}(A) \right)$.

**Lemma 4.3** (Minimizing token). _$M(x_1)$ is non-increasing in $p(x_1)$. Consequently, if $R$ has a most-probable element $x^* := \arg\max_{v ∈ R} p(v)$, then $\min_{x_1 ∈ R} M(x_1) = M(x^*)$._

_Proof._ Let $x_i, x_j$ with $p(x_i) \le p(x_j)$, and let $q$ be the minimizer of $M(x_i)$ from Lemma 4.2. Since $x_i$ is a mode of $q$, $q(x_i) \ge q(x_j)$. Define $q'$ by swapping the values $q(x_i)$ and $q(x_j)$. Then $q'(x_j) = q(x_i) \ge q(v)$ for all $v$, so $x_j$ is a mode of $q'$ and $q'$ is feasible for $M(x_j)$. A direct computation gives

$$\mathrm{KL}(p \,\|\, q) - \mathrm{KL}(p \,\|\, q') = \left( p(x_j) - p(x_i) \right) \log \frac{q(x_i)}{q(x_j)} \ge 0,$$

as both factors are non-negative. Hence $M(x_j) \le M(x_i)$, establishing monotonicity. The minimum over $R$ is therefore attained at its most probable element $x^*$.

**Theorem 4.4** (Exact certificate). _Let $R \subseteq V \setminus \{x_0\}$ be a rejection region with a most-probable element $x^* := \arg\max_{v \in R} p(v)$, and let $c, A := A(x^*), s := s(x^*)$ be as in Lemma 4.2. Then_

$$R_p(R) = s \cdot \mathrm{KL}\left( \frac{p|_A}{s} \,\Big\|\, \mathrm{Unif}(A) \right).$$

_In particular, $\mathrm{KL}(p \,\|\, q) < R_p(R)$ guarantees acceptance under the criterion whose rejection region is $R$._

_Proof._ Combine Lemmas 4.1, 4.2, and 4.3: the reduction gives $R_p(R) = \min_{x_1 \in R} M(x_1)$, the swap lemma evaluates this at $x^*$, and the single-token minimizer lemma gives the closed form of $M(x^*)$.

### 4.3 General Lower Bound

To obtain more interpretable bounds we show that the problem can be relaxed to a two token problem. For all our acceptance criteria below, this two-token relaxation gives tight worst-case bounds based on relevant margins and thresholds. While the exact certificate depends on $p$, the asymptotic behavior is captured by the two-token construction.

Now, for $a, b > 0$ and $d \in [0, 1)$, define

$$G(a, b) := a \log \frac{2a}{a + b} + b \log \frac{2b}{a + b},$$

$$g(d) := \frac{1 + d}{2} \log(1 + d) + \frac{1 - d}{2} \log(1 - d),$$

We can see that these are related by

$$G(a, b) = (a + b)\, g\left( \frac{a - b}{a + b} \right).$$

**Lemma 4.5** (Two-token lower bound). _For any rejection region $R$ with most-probable element $x^*$ under $p$,_

$$R_p(R) \ge G\left( p(x_0), p(x^*) \right) = \left( p(x_0) + p(x^*) \right) g\left( \frac{p(x_0) - p(x^*)}{p(x_0) + p(x^*)} \right).$$

_Moreover $G$ is decreasing in its second argument: $\frac{\partial G}{\partial b} = \log\left( \frac{2b}{a+b} \right) < 0$ for $b < a$. Hence if $R \subseteq \{v : p(v) \le c\}$ for some threshold $c < p(x_0)$,_

$$R_p(R) \ge G\left( p(x_0), c \right) = \left( p(x_0) + c \right) g\left( \frac{p(x_0) - c}{p(x_0) + c} \right).$$

_Proof._ By Lemma 4.1 and 4.3, $R_p(R) = M(x^*)$. Relax the defining problem of $M(x^*)$ by keeping only the single constraint $q(x_0) \le q(x^*)$ and dropping all the other conditions of the form $q(v) \le q(x^*)$. Fewer constraints can only lower the minimum. In this relaxed problem, the optimizer equalizes $q(x_0)$ and $q(x^*)$ and leaves all other coordinates unchanged, so the resulting value is exactly $G(p(x_0), p(x^*))$. The monotonicity of $G$ in its second argument follows by direct differentiation, and applying it with $p(x^*) \le c$ gives the threshold form.

### 4.4 General Upper Bound

In this section, for any single draft token acceptance criterion, we show a general upper bound on the certificates. We find that this is $\le 2 \log(2)/|A|$ where $A$ is the active set of tokens from Lemma 4.2. Since $|A| \ge 2$ for any rejection region, this implies a universal $\log(2)$ ceiling on the KL thresholds. Since every single token acceptance threshold is at most $\log(2)$, no criterion of this form can guarantee acceptance for all $q$ with $\mathrm{KL}(p \,\|\, q) > \log(2)$.

**Theorem 4.6** (Upper bound for single-token certificates). _Let $R \subseteq V \setminus \{x_0\}$ be any rejection region with a most-probable element, and let $R_p(R)$ be the exact certificate of Theorem 4.4. Let $k := |A|$ denote the size of the active set at the optimum. Then $k \ge 2$ and_

$$R_p(R) \le \frac{2}{k} \log 2 \le \log 2,$$

_with the second inequality strict for $k \ge 3$. The bound is sharp in the limit for $k = 2$, $p(x_0) \to 1$, $p(x^*) \to 0$, both inequalities are attained._

_Proof._ By Theorem 4.4 and Lemma 4.2,

$$R_p(R) = s \cdot \mathrm{KL}\left( \frac{p|_A}{s} \,\Big\|\, \mathrm{Unif}(A) \right),$$

where $A = \{x^*\} \cup \{v \neq x^* : p(v) > c\}$ is the active set used in computing $c$, $s := \sum_{v \in A} p(v)$. The active set always contains $x^*$ and $x_0$ so $k \ge 2$.

Write $ν ∈ Δ^{k-1}$ for the distribution $ν_v := p(v)/s$ on $A$. By construction of $A$, the $k - 1$ tokens $v ∈ A \setminus \{x^*\}$ have $p(v) > c = s/k$, hence $ν_v > 1/k$, and for _x_<sup>∗</sup> we have $ν_{x^*} < 1/k$. Thus $ν$ lies in the constraint set

$$\Omega_k := \left\{ \nu \in \Delta^{k-1} : \nu_v > \frac{1}{k} \text{ for } k - 1 \text{ indices}, \; \nu_{x^*} < \frac{1}{k} \text{ for the remaining index} \right\}.$$

In terms of $\nu$ and $s$,

$$R_p(R) = s \left( \log k - H(\nu) \right).$$

Since $s \le 1$, it suffices to show $\log k - H(\nu) \le (2/k) \log 2$ for all $\nu \in \overline{\Omega}_k$, where $\overline{\Omega}_k$ is the closure of $\Omega_k$ obtained by replacing strict inequalities with non-strict ones.

Now, the function $\log k - H(ν)$ is convex in $ν$ (since $H$ is concave), and $\overline{Ω}_k$ is a polytope. Hence the maximum of $\log k - H(ν)$ over $\overline{Ω}_k$ is attained at an extreme point.

Relabel the coordinates so that _x_<sup>∗</sup> corresponds to index $k$. Then

$$\overline{\Omega}_k = \left\{ \nu \in \Delta^{k-1} : \nu_i \ge \frac{1}{k} \text{ for } i = 1, \dots, k - 1, \; 0 \le \nu_k \le \frac{1}{k} \right\}.$$

The extreme points of $\overline{\Omega}_k$ are determined by which inequalities are tight, so the active constraints are:

$$\nu_i = 1/k \; (i = 1, \dots, k - 1), \quad \nu_k = 0 \text{ or } \nu_k = 1/k, \quad \sum_i \nu_i = 1.$$

An extreme point of a polytope in $\mathbb{R}^k$ has at least $k$ active constraints. Among these, the simplex equality is always active. The remaining $k - 1$ active constraints fix all but one $\nu_i$ to either $1/k$ or $0$. We have two cases:

- (a) $\nu_k = 0$. Then $k - 2$ of the indices $i \in \{1, \dots, k - 1\}$ are fixed at $1/k$, and the remaining one absorbs the residual mass: $\nu_1 = 1 - (k - 2)/k = 2/k$ (WLOG relabel this to index 1).
- (b) $\nu_k = 1/k$. Then $k - 2$ of the indices $i \in \{1, \dots, k - 1\}$ are fixed at $1/k$, and the remaining one is WLOG $\nu_1 = 1 - (k - 1)/k = 1/k$. This makes $\nu = \mathrm{Unif}(A)$.

Case (b) attains $0$, so the maximum is attained at case (a).

At the case (a) extreme point $\nu^* = (2/k, 1/k, \dots, 1/k, 0)$ with $k - 2$ copies of $1/k$,

$$H(\nu^*) = -\frac{2}{k} \log \frac{2}{k} - (k - 2) \cdot \frac{1}{k} \log \frac{1}{k} - 0 \cdot \log 0 = \log k - \frac{2}{k} \log 2,$$

Therefore

$$\log k - H(\nu^*) = \frac{2}{k} \log 2,$$

and by convexity,

$$\sup_{\nu \in \overline{\Omega}_k} \left( \log k - H(\nu) \right) = \frac{2}{k} \log 2.$$

Multiplying by $s \le 1$ gives $R_p(R) \le (2/k) \log 2$, establishing the first inequality of the proposition.

For sharpness at $k = 2$ we take $V = \{x_0, x^*\}$ with $p(x_0) = 1 - \epsilon$, $p(x^*) = \epsilon$ for any criterion whose rejection region contains $x^*$ when $p(x^*) = \epsilon$ (for example, additive relaxed with $t = 1 - 2\epsilon$, or strict greedy). The active set is $A = \{x_0, x^*\}$ and

$$R_p(R) = G(1 - \epsilon, \epsilon) = (1 - \epsilon) \log(2(1 - \epsilon)) + \epsilon \log(2\epsilon) \xrightarrow{\epsilon \to 0} \log 2.$$

Hence the upper bound is sharp in the limit.

### 4.5 Greedy Decoding

The first setting that we apply the single-token acceptance result is to the strict greedy token acceptance case. Under strict greedy decoding, the draft token is accepted if and only if it matches the target argmax $x_0$ which we assume is unique. Let

$$x_1 := \arg\max_{v \neq x_0} p(v), \qquad \gamma_p := p(x_0) - p(x_1),$$

so $\gamma_p$ is the target margin. The rejection region is

$$R_{\mathrm{greedy}} = V \setminus \{x_0\} = \{v \in V : p(v) \le p(x_1)\}.$$

Theorem 4.4 therefore specializes immediately to the following exact certificate.

**Corollary 4.7** (Exact KL certificate for greedy agreement). _Let $p \in \Delta^{|V|-1}$ have a unique argmax $x_0$, and let $x_1 \in \arg\max_{v \neq x_0} p(v)$. Define_

$$M^*(p) := p(x_0) \log \frac{2 p(x_0)}{p(x_0) + p(x_1)} + p(x_1) \log \frac{2 p(x_1)}{p(x_0) + p(x_1)}.$$

_Then_

$$\inf\left\{ \mathrm{KL}(p \,\|\, q) : \arg\max_v q(v) \cap R_{\mathrm{greedy}} \neq \emptyset \right\} = M^*(p),$$

_and the infimum is attained by $q^*$ with $q^*(x_0) = q^*(x_1) = \frac{1}{2}(p(x_0) + p(x_1))$ and $q^*(v) = p(v)$ for $v \notin \{x_0, x_1\}$. Consequently, if $\mathrm{KL}(p \,\|\, q) < M^*(p)$, the greedy speculative draft is accepted._

_Proof._ This is a direct application of Theorem 4.4 with $R_{\mathrm{greedy}}$. The most-probable element of $R_{\mathrm{greedy}}$ is $x_1$. Since every $v \notin \{x_0, x_1\}$ has $p(v) \le p(x_1) < \frac{1}{2}(p(x_0) + p(x_1)) = c(x_1)$, the active set in Lemma 4.2 is exactly $A = \{x_0, x_1\}$. The resulting formula is $M(x_1) = G(p(x_0), p(x_1))$, which is precisely $M^*(p)$, and the stated $q^*$ is the corresponding minimizer from Lemma 4.2.

Before we use $G$ to analyze the behavior of $M^*(p)$, we first give a simple sufficient condition for greedy acceptance that follows from Pinsker's inequality.

**Proposition 4.8** (Simple Margin Condition for Greedy Acceptance). _Suppose that $\mathrm{KL}(p \,\|\, q) \le \epsilon$. If $\gamma_p > \sqrt{2\epsilon}$, then the draft token is always accepted under greedy decoding._

_Proof._ By Pinsker's inequality, we know that:

$$\mathrm{TV}(p, q) \le \sqrt{\frac{1}{2} \mathrm{KL}(p \,\|\, q)}.$$

In particular, $\forall v \in V : |p(v) - q(v)| \le \sqrt{\epsilon/2}$ This implies that for any token $v$:

$$q(v) \le p(v) + \sqrt{\frac{\epsilon}{2}} \le p(x_1) + \sqrt{\frac{\epsilon}{2}} < p(x_0) - \sqrt{\frac{\epsilon}{2}} \le q(x_0)$$

Thus, the (unique) mode of $q$ is the same as $p$, and the draft token is accepted under greedy decoding.

We now show that the rate $\sqrt{2\epsilon}$ is in fact optimal up to an $O(\epsilon^{3/2})$ correction as $\epsilon \to 0$.

**Theorem 4.9** (Asymptotic tightness of $\sqrt{2\epsilon}$). _For every $p$, $M^*(p) \ge g(\gamma_p)$, with equality when $p$ is supported on $\{x_0, x_1\}$. Moreover, Lemmas A.1 and A.2 imply that, as $\epsilon \to 0$,_

$$g^{-1}(\epsilon) = \sqrt{2\epsilon} \left( 1 - \frac{\epsilon}{6} + O(\epsilon^2) \right).$$

_In particular, the following are true as guarantees for greedy acceptance:_

_(i) (Sufficient.) If $\mathrm{KL}(p \,\|\, q) \le \epsilon$ and $\gamma_p > g^{-1}(\epsilon)$, the greedy draft is always accepted._

_(ii) (Necessary.) For every $ϵ > 0$ and every $d ≤ \sqrt{2ϵ/(1 + 2ϵ)}$, there exist $p, q$ with $γ_p = d$ and $\mathrm{KL}(p \,\|\, q) ≤ ϵ$ such that $\arg\max q ≠ \arg\max p$._

_Proof._ By Corollary 4.7 we know that,

$$M^*(p) = G(p(x_0), p(x_1)) = (p(x_0) + p(x_1))\, g\left( \frac{p(x_0) - p(x_1)}{p(x_0) + p(x_1)} \right) = s\, g\left( \frac{d}{s} \right),$$

where $d = \gamma_p$ and $s = p(x_0) + p(x_1)$.

We now minimize over $s \in [d, 1]$ at fixed $d$. Differentiating,

$$\frac{d}{ds} \left[ s\, g\left( \frac{d}{s} \right) \right] = g\left( \frac{d}{s} \right) - \frac{d}{s} g'\left( \frac{d}{s} \right).$$

A direct calculation gives $g'(x) = \frac{1}{2} \log \frac{1+x}{1-x}$, and substituting into $g(x) - x g'(x)$ yields

$$g(x) - x g'(x) = \frac{1}{2} \log(1 - x^2).$$

This is negative for all $x \in (0, 1)$, so $s\, g(d/s)$ is strictly decreasing in $s$. The minimum over $s \in [d, 1]$ is therefore attained at $s = 1$, giving

$$M^*(p) \ge g(d) = g(\gamma_p),$$

with equality when $s = 1$, i.e., when the support of $p$ is $\{x_0, x_1\}$.

The bounds for $g$ are proved in Lemma A.1, and the expansion of $g^{-1}$ is proved in Lemma A.2.

Now, for sufficiency, if $\mathrm{KL}(p \,\|\, q) ≤ ϵ$ and $γ_p > g^{-1}(ϵ)$, then $g(γ_p) > ϵ$, so by Corollary 4.7,

$$M^*(p) \ge g(\gamma_p) > \epsilon \ge \mathrm{KL}(p \,\|\, q),$$

The KL divergence between $p$ and $q$ is smaller than the minimum required for changing the mode, and hence the greedy draft is accepted.

For necessity, we provide a worst-case construction for $p$ and $q$. Fix $d \le \sqrt{2\epsilon/(1 + 2\epsilon)}$. Construct $p, q$ on $\{x_0, x_1\}$ with

$$p(x_0) = \frac{1 + d}{2}, \qquad p(x_1) = \frac{1 - d}{2}, \qquad q(x_0) = q(x_1) = \frac{1}{2}.$$

Then $\gamma_p = d$. Computing gives $\mathrm{KL}(p \,\|\, q) = g(d)$, and the upper bound on $g$ yields $\mathrm{KL}(p \,\|\, q) \le d^2/(2(1 - d^2)) \le \epsilon$ by the choice of $d$. Yet $\arg\max q = \{x_0, x_1\} \neq \{x_0\} = \arg\max p$, so the greedy draft is rejected.

Corollary 4.7 tells us that the minimum KL divergence for which greedy acceptance can fail is $M^*(p)$, and it tells us that the worst case happens when $q$ distributes probability equally. In Theorem 4.9, the reduction from $M^*(p)$ to $g(\gamma_p)$ shows us that this cost depends to the leading order on the target's margin $\gamma_p$.

This provides a useful insight into speculative decoding. Greedy speculative decoding depends extensively on the target distribution's margin. A confident target model that has a large margin will be an easier speculative target.

On low margin target distributions, even a small draft-target divergence may be sufficient to cause the greedy criterion to reject. The KL loss during training or as an evaluation metric is not the same as promising greedy acceptance uniformly.

### 4.6 Additive Relaxed Acceptance

The first relaxation of greedy acceptance that we analyze is additive relaxation under a margin $t \in [0, 1]$. Under this, the draft token $y = \arg\max_v q(v)$ is accepted whenever

$$p(y) > p(x_0) - t.$$

Equivalently, the rejection region is

$$R_t = \{v \in V : p(v) \le p(x_0) - t\},$$

so the general single-token theorem again applies directly to give us an exact KL threshold.

**Corollary 4.10** (Exact KL certificate for additive relaxed acceptance). _Fix $t \in [0, 1]$ with $R_t \neq \emptyset$, and let_

$$x_t^* := \arg\max_{v \in R_t} p(v).$$

_Let $c := c(x_t^*)$, $A := A(x_t^*)$, and $s := s(x_t^*)$ be as in Lemma 4.2. Then_

$$\inf\left\{ \mathrm{KL}(p \,\|\, q) : \arg\max_v q(v) \in R_t \right\} = R_p(t) := s \cdot \mathrm{KL}\left( \frac{p|_A}{s} \,\Big\|\, \mathrm{Unif}(A) \right).$$

The next result gives the corresponding asymptotically sharp sufficient condition in terms of the relaxation margin $t$.

**Theorem 4.11** (Asymptotically optimal $t^2/2$ rate). _For every $p$ and every $t ∈ [0, 1]$ with $R_t ≠ ∅$,_

$$R_p(t) \ge g(t) \ge \frac{t^2}{2} + \frac{t^4}{12},$$

_where $g(d) = \frac{1+d}{2} \log(1 + d) + \frac{1-d}{2} \log(1 - d)$ as in Theorem 4.9. In particular, if $\mathrm{KL}(p \,\|\, q) \le \epsilon$ and_

$$t > \sqrt{2\epsilon}\left( 1 - \frac{\epsilon}{6} + O(\epsilon^2) \right),$$

_then the additive relaxed criterion accepts. The bound is asymptotically tight: there exist $p, q$ with $\mathrm{KL}(p \,\|\, q) = g(t) = t^2/2 + O(t^4)$ and $\arg\max_v q(v) \in R_t$._

_Proof._ By Corollary 4.10, $R_p(t) = M(x_t^*)$. Writing

$$d := p(x_0) - p(x_t^*), \qquad s := p(x_0) + p(x_t^*),$$

we have $d \ge t$ and, by Lemma 4.5,

$$R_p(t) \ge G(p(x_0), p(x_t^*)) = s\, g\left( \frac{d}{s} \right) \ge g(d) \ge g(t),$$

where the penultimate inequality is the monotonicity statement proved in Theorem 4.9, and the final inequality uses $d \ge t$ together with $g'(x) = \frac{1}{2} \log \frac{1+x}{1-x} > 0$ on $(0, 1)$. Lemma A.1 then gives

$$g(t) \ge \frac{t^2}{2} + \frac{t^4}{12}.$$

The condition $g(t) > \epsilon$ ensures acceptance via $R_p(t) \ge g(t) > \epsilon \ge \mathrm{KL}(p \,\|\, q)$. Lemma A.2 gives

$$g^{-1}(\epsilon) \le \sqrt{2\epsilon}\left( 1 - \frac{\epsilon}{6} + O(\epsilon^2) \right).$$

Hence $t > \sqrt{2\epsilon}(1 - \epsilon/6 + O(\epsilon^2))$ implies acceptance.

For tightness, use the same two-point construction as in Theorem 4.9, replacing $d$ by $t$. Then $\mathrm{KL}(p \,\|\, q) = g(t) = t^2/2 + O(t^4)$ and the draft is rejected under the additive criterion.

Under strict greedy decoding, we showed in Section 4.5 that a training KL bound of $\epsilon$ certifies acceptance only when the target margin satisfies $\gamma_p > \sqrt{2\epsilon}(1 - \epsilon/6 + O(\epsilon^2))$. By Theorem 4.11, we know that additive relaxation thus replaces the target model margin with a user-controllable parameter. I.e., setting $t = \sqrt{2\epsilon}(1 - \epsilon/6 + O(\epsilon^2))$ guarantees acceptance regardless of the actual target margin. Therefore, additive relaxed acceptance converts a property of the target model ($\gamma_p$) into a property of the algorithm ($t$).

This has several advantages. Firstly, it allows us to guarantee acceptance in a wider range of target distributions, especially under low margin. It also enables the intuitive possibility that if some set of tokens are close enough to the target argmax, then they could be accepted as well, for example, if the top two tokens are very close in probability, it may be acceptable to accept either of them. In several circumstances, the target model cannot be retrained. This therefore allows us to improve acceptance rates by setting an acceptance margin instead of relying on the target model's margin, which may be small in many cases.

However, the relaxation changes the model's output characteristics since it allows for different trajectories of accepted tokens. This may have implications for the quality of the generated text, and it may be desirable to keep $t$ as small as possible while still increasing acceptance length.

### 4.7 Multiplicative Relaxed Acceptance

Under multiplicative relaxation with factor $\alpha \in (0, 1]$, the draft token is accepted whenever either it matches the target argmax or its target probability exceeds an $\alpha$-fraction of the target maximum. Equivalently, rejection occurs when the draft argmax lies in the lower level set

$$R_\alpha^\times := \{v \in V \setminus \{x_0\} : p(v) \le \alpha p(x_0)\}.$$

Assuming $R_\alpha^\times \neq \emptyset$, this is again a lower level set of $p$, so the general single-token KL threshold specializes directly.

**Corollary 4.12** (Exact KL certificate for multiplicative relaxed acceptance). _Let_

$$x_\alpha^* := \arg\max_{v \in R_\alpha^\times} p(v),$$

_and let $c := c(x_\alpha^*)$, $A := A(x_\alpha^*)$, and $s := s(x_\alpha^*)$ be as in Lemma 4.2. Then_

$$\inf\left\{ \mathrm{KL}(p \,\|\, q) : \arg\max_v q(v) \in R_\alpha^\times \right\} = R_p^\times(\alpha) := s \cdot \mathrm{KL}\left( \frac{p|_A}{s} \,\Big\|\, \mathrm{Unif}(A) \right).$$

_Proof._ Apply Theorem 4.4 with rejection region $R_\alpha^\times$.

While the exact certificate has the same structure as in the previous cases, the resulting general lower bound is different because the rejection threshold also depends on $p(x_0)$.

**Theorem 4.13** (Asymptotic rate for multiplicative relaxed acceptance). _For every $p$ and every $\alpha \in (0, 1]$ with $R_\alpha^\times \neq \emptyset$,_

$$R_p^\times(\alpha) \ge p(x_0) \left( \log \frac{2}{1 + \alpha} + \alpha \log \frac{2\alpha}{1 + \alpha} \right) = p(x_0) \left( \frac{(1 - \alpha)^2}{4} + \frac{(1 - \alpha)^3}{8} + O\left( (1 - \alpha)^4 \right) \right)$$

_as $\alpha \to 1$. In particular, if $\mathrm{KL}(p \,\|\, q) \le \epsilon$ and_

$$\epsilon < p(x_0) \left( \log \frac{2}{1 + \alpha} + \alpha \log \frac{2\alpha}{1 + \alpha} \right),$$

_then the multiplicative criterion accepts. The bound is asymptotically tight: there exist $p, q$ with $\mathrm{KL}(p \,\|\, q) = p(x_0)\left( \log \frac{2}{1+\alpha} + \alpha \log \frac{2\alpha}{1+\alpha} \right)$ and $\arg\max_v q(v) \in R_\alpha^\times$._

_Proof._ By Corollary 4.12, $R_p^\times(\alpha) = M(x_\alpha^*)$. By the same relaxation as in Theorem 4.11, we see that:

$$R_p^\times(\alpha) \ge G\left( p(x_0), \alpha p(x_0) \right)$$

by the threshold form of Lemma 4.5, since $R_\alpha^\times \subseteq \{v : p(v) \le \alpha p(x_0)\}$. Writing

$$g^\times(b) := \log \frac{2}{1 + b} + b \log \frac{2b}{1 + b},$$

this lower bound becomes

$$R_p^\times(\alpha) \ge p(x_0)\, g^\times(\alpha).$$

Taylor-expanding $g^\times$ at $\alpha = 1$,

$$g^\times(\alpha) = \frac{(1 - \alpha)^2}{4} + \frac{(1 - \alpha)^3}{8} + O\left( (1 - \alpha)^4 \right).$$

For tightness, take $V = \{x_0, x_1\}$ and

$$p = \left( \frac{1}{1 + \alpha}, \frac{\alpha}{1 + \alpha} \right), \qquad q = \left( \frac{1}{2}, \frac{1}{2} \right).$$

Then $p(x_1) = \alpha\, p(x_0)$, so $x_1 \in R_\alpha^\times$. Under the worst-case tie-breaking convention, $x_1 \in \arg\max_v q(v)$ triggers rejection. The KL is

$$\mathrm{KL}(p \,\|\, q) = \frac{1}{1 + \alpha} \log \frac{2}{1 + \alpha} + \frac{\alpha}{1 + \alpha} \log \frac{2\alpha}{1 + \alpha} = p(x_0)\, g^\times(\alpha),$$

matching the lower bound.

The two relaxed criteria differ in how they convert a KL bound into an acceptance guarantee. Additive relaxed acceptance depends only on the margin parameter $t$, while the multiplicative relaxed acceptance depends on the top token probability $p(x_0)$ as well as the factor $\alpha$.

Multiplicative relaxation is therefore more conservative on less confident distributions but more relaxed on confident target distributions. On the other hand, the additive criterion is uniform. This means that the multiplicative criterion may be more effective for a user that wants to control the acceptance rate based on target model confidence.

### 4.8 Top-m Relaxed Acceptance

A natural relaxed acceptance setting in practice, for example in TensorRT-LLM (NVIDIA Corporation, 2026), is to accept the draft token if it is among the top $m$ tokens of the target distribution and also satisfies a multiplicative relaxation threshold (we also consider additive thresholds).

Let $x^{[1]}, x^{[2]}, \dots$ enumerate $V$ in non-increasing order of $p$-value. The top-$m$ test is satisfied when the draft token $y$ satisfies $p(y) > p(x^{[m]})$. The additive relaxation test is satisfied when $p(y) > p(x_0) - t$. The multiplicative relaxation test is satisfied when $p(y) > \alpha\, p(x_0)$.

**Corollary 4.14** (Relaxed Top-m threshold acceptance). _The rejection region of the top-m relaxed criterion is the level set $R_θ = \{v ∈ V : p(v) ≤ θ\}$ with $θ = \max\left( p(x_0) - t, p(x^{[m]}) \right)$ for the additive relaxation, and $θ = \max\left( α\, p(x_0), p(x^{[m]}) \right)$ for the multiplicative relaxation._

_Let $x_\theta^* := \arg\max_{v \in R_\theta} p(v)$ and define the threshold margin $\gamma_\theta := p(x_0) - \theta$. Then Theorem 4.4 gives the exact certificate $R_p(\theta) := M(x_\theta^*)$, and by the threshold form of Lemma 4.5,_

$$R_p(\theta) \ge G\left( p(x_0), \theta \right) = \left( p(x_0) + \theta \right) g\left( \frac{\gamma_\theta}{p(x_0) + \theta} \right) \ge \frac{\gamma_\theta^2}{2\left( p(x_0) + \theta \right)} + \frac{\gamma_\theta^4}{12\left( p(x_0) + \theta \right)^3}.$$

_Proof._ This is a direct application of Theorem 4.4 with rejection region $R_\theta$.

This mixed criterion is governed by which threshold is more restrictive. Indeed, if $p(x^{[m]}) > p(x_0) - t$, then the top-$m$ condition dominates the additive relaxation, so the rejection region is $\{v : p(v) \le p(x^{[m]})\}$ and the threshold margin is $p(x_0) - p(x^{[m]})$. An example of this is when $\max_v p(v) \le t$. On the other hand, if we consider the tight construction for additive relaxed acceptance from Theorem 4.11, the rejection region is $\{v : p(v) \le p(x_0) - t\}$ and the threshold margin is $t$. The same can be seen in the multiplicative case.

### 4.9 Entropy Based Acceptance

Methods such as Medusa and Hydra accept draft tokens via an entropy-dependent threshold (Cai et al., 2024; Ankner et al., 2024): a token $y$ is accepted if[^1]

$$p(y) > \min\left( \epsilon_0, \delta_0 e^{-H(p)} \right) =: \theta_H,$$

where $H(p)$ is the Shannon entropy of the target distribution and $\epsilon_0, \delta_0 > 0$ are hyperparameters.

The key observation is that, for a fixed target $p$, the threshold $\theta_H$ is a constant. We assume that $\theta_H < p(x_0)$ for otherwise this acceptance criterion always rejects any draft token trivially. The criterion is therefore an absolute-threshold criterion as well and Theorem 4.4 applies directly.

**Corollary 4.15** (Typical acceptance). _The rejection region of the entropy-based criterion is $R_{\theta_H}$ with $\theta_H = \min(\epsilon_0, \delta_0 e^{-H(p)}) < p(x_0)$, and Theorem 4.4 gives the exact certificate $R_p(\theta_H)$ together with the bound_

$$R_p(\theta_H) \ge \left( p(x_0) + \theta_H \right) g\left( \frac{\gamma_H}{p(x_0) + \theta_H} \right) \ge \frac{\gamma_H^2}{2\left( p(x_0) + \theta_H \right)} + \frac{\gamma_H^4}{12\left( p(x_0) + \theta_H \right)^3}, \qquad \gamma_H := p(x_0) - \theta_H,$$

[^1]: We state the criterion with strict inequality. With a non-strict acceptance condition, our tightness construction approaches the bound in a limit. In practice, exact equality is exceptionally unlikely, so the difference is negligible.

## 5 Tree Based Acceptance

### 5.1 Setup and Notation

We restrict our exploration to the simplest tree-based decoding scheme where at each level, the drafter proposes the top $m$ tokens under $q$, and the target verifies all $m$ candidates in parallel. This section analyzes the local acceptance condition at a single tree level. The single token case of Section 4.5 corresponds to $m = 1$.

Following Sections 4.5 and 4.6, we work at a fixed conditioning context, with $p$ and $q$ the target and draft distributions over the vocabulary $V$. Let $x_0 := \arg\max_v p(v)$ as before. Write the tokens of $V \setminus \{x_0\}$ in non-increasing order of $p$-value as $x_{(1)}, x_{(2)}, \dots$, so that $p(x_{(1)}) \ge p(x_{(2)}) \ge \cdots$.

The drafter selects $\mathrm{top}_m(q) := \{v_1, \dots, v_m\}$, the $m$ tokens with highest $q$-value. The target accepts the level if $x_0 \in \mathrm{top}_m(q)$; otherwise it rejects. Equivalently, rejection occurs when at least $m$ tokens have $q$-value at least $q(x_0)$. Under the worst-case tie-breaking convention of Section 3.1, the rejection region is

$$R_m^{\mathrm{tree}} := \left\{ q \in \Delta^{|V|-1} : \left| \{v \neq x_0 : q(v) \ge q(x_0)\} \right| \ge m \right\}.$$

We define the $m$-th order margin of $p$ as

$$\gamma_m := p(x_0) - p(x_{(m)}),$$

i.e., the gap between the target's argmax and its $(m + 1)$-th most probable token. For $m = 1$, $\gamma_1 = \gamma_p$ recovers the strict greedy margin.

### 5.2 Exact Certificate for top-m acceptance.

We characterize the minimum KL divergence required to push $x_0$ out of the top $m$ tokens of $q$. The construction is similar to Corollary 4.10, but with the rejection region defined by an $m$-token constraint. This results in a similar expression for the KL threshold, but with a different re-arrangement of probability mass, namely starting from the least probable of the top $m + 1$ tokens instead of the most.

**Theorem 5.1** (Exact KL certificate for tree-based greedy decoding). _Let $S^* := \{x_{(1)}, \dots, x_{(m)}\}$ be the $m$ most probable tokens of $V \setminus \{x_0\}$. Let $r$ be the unique solution to_

$$p(x_0) - r = \sum_{i=1}^m \left( r - p(x_{(i)}) \right)_+. \tag{1}$$

_and define $A := \{x_0\} ∪ \{v ∈ S^* : p(v) < r\}$, $s := ∑_{v ∈ A} p(v)$, $k := |A|$. Then_

$$\inf\left\{ \mathrm{KL}(p \,\|\, q) : q \in R_m^{\mathrm{tree}} \right\} = R_p^{\mathrm{tree}}(m) := s \cdot \mathrm{KL}\left( \frac{p|_A}{s} \,\Big\|\, \mathrm{Unif}(A) \right).$$

_Proof._ For any set $S \subseteq V \setminus \{x_0\}$ with $|S| = m$, define

$$M(S) := \min_q \mathrm{KL}(p \,\|\, q) \quad \text{subject to} \quad q(v) \ge q(x_0) \text{ for all } v \in S.$$

A $q \in R_m^{\mathrm{tree}}$ has $m$ tokens with $q$-value $\ge q(x_0)$; taking $S$ to be any such set of $m$ tokens shows $q$ is feasible for $M(S)$. If $q$ is feasible for some $M(S)$, then it has at least $m$ tokens with $q$-value $\ge q(x_0)$ and thus $q \in R_m^{\mathrm{tree}}$. Hence

$$\inf\left\{ \mathrm{KL}(p \,\|\, q) : q \in R_m^{\mathrm{tree}} \right\} = \min_{|S| = m, \, S \subseteq V \setminus \{x_0\}} M(S).$$

Let us now fix $S$. We show that the minimizer of $M(S)$ is

$$q^*(v) = \begin{cases} r_S & v \in A_S, \\ p(v) & v \notin A_S, \end{cases}$$

where $A_S := \{x_0\} \cup \{v \in S : p(v) < r_S\}$ and $r_S$ is the unique solution of the equation equation 1 with $S^*$ replaced by $S$ which exists by Lemma A.4.

We can check the KKT conditions as in Lemma 4.2. Use the constraints $q(x_0) - q(v) ≤ 0$, $v ∈ S$ with multipliers $λ_v ≥ 0$. The Lagrange multiplier for the simplex condition is $μ = 1$ once again. For each $v ∈ A_S \setminus \{x_0\}$, the constraint is active, since $q^*(v) = r_S = q^*(x_0)$, and we set $λ_v = 1 - \frac{p(v)}{r_S} ≥ 0$.

For each $v \in S \setminus A_S$, we have $p(v) \ge r_S$, hence

$$q^*(v) = p(v) \ge r_S = q^*(x_0),$$

and we set $\lambda_v = 0$. For $v \notin S \cup \{x_0\}$, there is no inequality multiplier, and stationarity gives $q^*(v) = p(v)$. Finally, the stationarity condition at $x_0$ is

$$-\frac{p(x_0)}{r_S} + 1 + \sum_{v \in A_S \setminus \{x_0\}} \left( 1 - \frac{p(v)}{r_S} \right) = 0,$$

which is exactly equivalent to the defining equation for $r_S$. Hence dual feasibility, complementary slackness, and stationarity are satisfied. The construction in Lemma A.4 preserves primal feasibility as well, so $q^*$ is the minimizer of $M(S)$.

Substituting $q^*$ into the KL objective, the terms outside $A_S$ vanish, and using $r_S = (\sum_{v \in A_S} p(v))/|A_S|$ gives

$$M(S) = \left( \sum_{v \in A_S} p(v) \right) \cdot \mathrm{KL}\left( \frac{p|_{A_S}}{\sum_{v \in A_S} p(v)} \,\Big\|\, \mathrm{Unif}(A_S) \right).$$

We show $S^* = \{x_{(1)}, \dots, x_{(m)}\}$ minimizes $M(S)$. Suppose $v ∈ S$, $w ∉ S ∪ \{x_0\}$, with $p(w) ≥ p(v)$. Let $S' = (S \setminus \{v\}) ∪ \{w\}$. Let $q$ be the minimizer for $S$.

We have two cases. If $q(w) \ge q(x_0)$, then $q$ is already feasible for $M(S')$, and so $M(S') \le M(S)$.

Otherwise, $q(w) < q(x_0)$ and by feasibility of $q$, $q(v) \ge q(x_0)$. So if we define $q'$ by swapping $q(v)$ and $q(w)$, we have $q'(w) = q(v) \ge q(x_0)$, so $q'$ is feasible for $M(S')$. A direct computation gives

$$\mathrm{KL}(p \,\|\, q) - \mathrm{KL}(p \,\|\, q') = \left( p(w) - p(v) \right) \log \frac{q(v)}{q(w)} \ge 0,$$

since both factors are non-negative. Hence $M(S') \le M(S)$. Iterating, the minimum is attained at $S^*$, the $m$ tokens of largest $p$-value outside $\{x_0\}$. The corresponding $r$, $A$, and threshold match the statement.

### 5.3 Lower bound

We have now obtained an exact certificate $R_p^{\mathrm{tree}}(m)$. To provide further interpretability, we now derive an explicit lower bound based only on the tree margin $\gamma_m$, which generalizes the strict greedy rate of Section 4.5. For this proof, we use the Donsker-Varadhan variational representation of KL divergence, which gives us: for any function $h : V \to \mathbb{R}$,

$$\mathrm{KL}(p \,\|\, q) \ge \mathbb{E}_p[h] - \log \mathbb{E}_q[e^h]. \tag{2}$$

By choosing $h$ appropriately and optimizing over a free parameter, we obtain a clean closed-form lower bound.

**Theorem 5.2** (Tree-margin Lower Bound via Donsker–Varadhan). _For every $p$ and every $m \ge 1$ with $R_m^{\mathrm{tree}} \neq \emptyset$,_

$$R_p^{\mathrm{tree}}(m) \ge B_m(\gamma_m),$$

_where, for $\gamma \in [0, 1)$,_

$$B_m(\gamma) := (1 + \gamma) \log \tau_0 - \log \frac{\tau_0^2 + (m - 1)\tau_0 + 1}{m + 1}$$

_and $\tau_0 > 1$ is the unique positive root of_

$$(1 - \gamma)\tau^2 - \gamma(m - 1)\tau - (1 + \gamma) = 0.$$

_The bound is exactly attainable: for every $γ ∈ (0, 1)$, there exist $p, q$ with $γ_m = γ$ and $\mathrm{KL}(p \,\|\, q) = B_m(γ)$._

_Asymptotically, as $\gamma \to 0$,_

$$B_m(\gamma) = \frac{m + 1}{4}\gamma^2 + \frac{(5 - m)(m + 1)^2}{192}\gamma^4 + O(\gamma^6).$$

_In particular, if $\mathrm{KL}(p \,\|\, q) \le \epsilon$ and $\gamma_m > \sqrt{\frac{4\epsilon}{m+1}}(1 + O(\epsilon))$, the draft is accepted._

_Proof._ The Donsker-Varadhan representation equation 2 gives a lower bound on $\mathrm{KL}(p \,\|\, q)$ for any choice of $h : V \to \mathbb{R}$. For $\tau > 1$, we use the function

$$h(v) = \begin{cases} 2 \log \tau & v = x_0, \\ 0 & v = x_{(m)}, \\ \log \tau & \text{otherwise}. \end{cases}$$

We first compute $\mathbb{E}_p[h]$. The contribution from $x_0$ is $2 p(x_0) \log \tau$, from $x_{(m)}$ is $0$, and from all other tokens is $(1 - p(x_0) - p(x_{(m)})) \log \tau$. Summing gives

$$\mathbb{E}_p[h] = \left( 1 + p(x_0) - p(x_{(m)}) \right) \log \tau = (1 + \gamma_m) \log \tau.$$

Next, we bound $\mathbb{E}_q[e^h]$. By construction,

$$\mathbb{E}_q[e^h] = \tau^2 q(x_0) + \tau \left( 1 - q(x_0) - q(x_{(m)}) \right) + q(x_{(m)}) = \tau + (\tau^2 - \tau) q(x_0) + (1 - \tau) q(x_{(m)}).$$

By Theorem 5.1, we have

$$R_p^{\mathrm{tree}}(m) = M(S^*), \qquad S^* = \{x_{(1)}, \dots, x_{(m)}\}.$$

Therefore, it suffices to lower-bound $\mathrm{KL}(p \,\|\, q)$ for arbitrary $q$ feasible for $M(S^*)$, i.e. for arbitrary $q$ satisfying

$$q(x_{(i)}) \ge q(x_0), \quad i = 1, \dots, m.$$

For such $q$, in particular, $q(x_{(m)}) \ge q(x_0)$. With $\tau > 1$, the coefficient $(1 - \tau)$ is negative, so

$$\mathbb{E}_q[e^h] \le \tau + (\tau^2 - \tau) q(x_0) + (1 - \tau) q(x_0) = \tau + (\tau - 1)^2 q(x_0).$$

Furthermore, the $m + 1$ tokens $\{x_0, x_{(1)}, \dots, x_{(m)}\}$ all have $q$-value $\ge q(x_0)$, so we must have $q(x_0) \le 1/(m + 1)$. Hence

$$\mathbb{E}_q[e^h] \le \tau + \frac{(\tau - 1)^2}{m + 1} = \frac{\tau^2 + (m - 1)\tau + 1}{m + 1}.$$

Substituting both bounds into equation 2 gives for every $\tau > 1$:

$$\mathrm{KL}(p \,\|\, q) \ge (1 + \gamma_m) \log \tau - \log \frac{\tau^2 + (m - 1)\tau + 1}{m + 1}.$$

We now optimize for $\tau$. Differentiating with respect to $\tau$, setting the derivative to zero, and rearranging:

$$(1 - \gamma_m)\tau^2 - \gamma_m(m - 1)\tau - (1 + \gamma_m) = 0.$$

The product of roots is $-(1 + \gamma_m)/(1 - \gamma_m) < 0$ for $\gamma_m \in (0, 1)$, so this quadratic has exactly one positive root, which we denote $\tau_0$. $\tau_0 > 1$ since plugging in $\tau = 1$ gives us $-m\gamma_m < 0$ and the quadratic is positive for $\tau \to \infty$.

$$\tau_0 = \frac{\gamma_m(m - 1) + \sqrt{\gamma_m^2(m - 1)^2 + 4(1 - \gamma_m^2)}}{2(1 - \gamma_m)}.$$

We verify that $\tau_0$ is a maximizer (not a minimizer) of the right-hand side. Let

$$F(\tau) := (1 + \gamma_m) \log \tau - \log \frac{\tau^2 + (m - 1)\tau + 1}{m + 1}.$$

At the boundary $τ = 1$, $F(1) = -\log\left( (m + 1)/(m + 1) \right) = 0$ and

$$F'(1) = (1 + \gamma_m) - \frac{m + 1}{m + 1} = \gamma_m > 0,$$

so $F$ is increasing at $\tau = 1$. As $\tau \to \infty$, $F(\tau) \sim (\gamma_m - 1) \log \tau \to -\infty$ since $\gamma_m < 1$. Hence $F$ attains its maximum on $(1, \infty)$ at an interior critical point. Since $\tau_0$ is the unique such critical point, it is the maximizer, and $B_m(\gamma_m) := F(\tau_0)$ is the optimal lower bound from this family.

The resulting bound is $B_m(\gamma_m)$ as stated. We finally derive the series $B_m(\gamma)$ near $\gamma = 0$. Substituting the Puiseux expansion of $\tau_0$ at $\gamma = 0$, we get

$$B_m(\gamma) = \frac{m + 1}{4}\gamma^2 + \frac{(5 - m)(m + 1)^2}{192}\gamma^4 + O(\gamma^6).$$

The bound $B_m(\gamma)$ can be attained exactly. For every $\gamma \in (0, 1)$, there exist $p, q$ with $\gamma_m = \gamma$ and $\mathrm{KL}(p \,\|\, q) = B_m(\gamma)$. Let $\tau = \tau_0(\gamma)$ and $A = \tau^2 + (m - 1)\tau + 1$. Take $V = \{x_0, x_1, \dots, x_m\}$ and

$$p(x_0) = \frac{\tau^2}{A}, \quad p(x_i) = \frac{\tau}{A} \text{ for } i = 1, \dots, m - 1, \quad p(x_m) = \frac{1}{A},$$

with $q$ uniform on $V$, i.e. $q(v) = 1/(m + 1)$ for every $v$. Then $\sum_v p(v) = A/A = 1$, and

$$p(x_0) - p(x_m) = \frac{\tau^2 - 1}{A} = \gamma,$$

where the last equality follows from the constraint at the optimum (equivalently, $τ$ satisfies the quadratic by construction). Under the worst-case tie-breaking convention, $q$ uniform places $x_0$ outside $\mathrm{top}_m(q)$, so $q ∈ R_m^{\mathrm{tree}}$. Computing the KL,

$$\mathrm{KL}(p \,\|\, q) = \frac{\tau^2}{A} \log \frac{(m + 1)\tau^2}{A} + \frac{(m - 1)\tau}{A} \log \frac{(m + 1)\tau}{A} + \frac{1}{A} \log \frac{m + 1}{A}$$

$$= \frac{2\tau^2 + (m - 1)\tau}{A} \log \tau + \frac{\tau^2 + (m - 1)\tau + 1}{A} \log \frac{m + 1}{A}$$

$$= (1 + \gamma) \log \tau - \log \frac{A}{m + 1} = B_m(\gamma),$$

where the second line groups the $\log \tau$ and $\log((m + 1)/A)$ contributions, and the third uses the optimality identity $(2\tau^2 + (m - 1)\tau)/A = 1 + \gamma$.

For the acceptance threshold, if $B_m(\gamma_m) > \epsilon \ge \mathrm{KL}(p \,\|\, q)$, the draft is accepted. Inverting the leading term gives the stated bound $\gamma_m > \sqrt{\frac{4\epsilon}{m+1}}(1 + O(\epsilon))$.

Theorem 5.2 shows that tree-branching at a single level reduces the required margin from $\sqrt{2\epsilon}$ to $\sqrt{4\epsilon/(m + 1)}$ which is a $\sqrt{(m + 1)/2}$ improvement for the same training KL bound. Equivalently, branching with $m$ candidates guarantees acceptance under a KL bound $(m + 1)/2$ times larger than strict greedy decoding at the same margin.

### 5.4 General upper bound

Similar to the single-token case, we can also derive a general upper bound on the KL threshold for tree-based acceptance similar to Theorem 4.6. However, we observe that instead of $\log(2)$, the upper bound is $\log(m + 1)$.

**Theorem 5.3** (Upper bound for tree-based certificates). _Let $R_p^{\mathrm{tree}}(m)$ be the exact tree certificate of Theorem 5.1. Then_

$$R_p^{\mathrm{tree}}(m) \le \log(m + 1),$$

_and the bound is sharp in the limit $p(x_0) \to 1$ with $p(x_{(1)}), \dots, p(x_{(m)}) \to 0$._

_Proof._ By Theorem 5.1,

$$R_p^{\mathrm{tree}}(m) = s \cdot \mathrm{KL}\left( \frac{p|_A}{s} \,\Big\|\, \mathrm{Unif}(A) \right),$$

where $A = \{x_0\} \cup \{v \in S^* : p(v) < r\}$ is the active set and $s = \sum_{v \in A} p(v)$. Writing $\nu := p|_A/s \in \Delta^{|A|-1}$,

$$R_p^{\mathrm{tree}}(m) = s \left( \log |A| - H(\nu) \right) \le s \log |A| \le \log |A|,$$

using $H(\nu) \ge 0$ and $s \le 1$. Since $A \subseteq \{x_0\} \cup S^*$ and $|S^*| = m$, we have $|A| \le m + 1$, giving $R_p^{\mathrm{tree}}(m) \le \log(m + 1)$.

For sharpness, take $V = \{x_0, x_1, \dots, x_m\}$ with

$$p(x_0) = 1 - m\epsilon, \qquad p(x_i) = \epsilon \text{ for } i = 1, \dots, m,$$

for small $\epsilon > 0$. Here $S^* = \{x_1, \dots, x_m\}$. Solving the defining equation equation 1 for $r$: since all $m$ tokens in $S^*$ have equal probability $\epsilon < r$, the active set is $A = \{x_0, x_1, \dots, x_m\}$ with $|A| = m + 1$, and $r = s/(m + 1) = 1/(m + 1)$. The certificate is

$$R_p^{\mathrm{tree}}(m) = (1 - m\epsilon) \log \left( (m + 1)(1 - m\epsilon) \right) + m\epsilon \log \left( (m + 1)\epsilon \right) \xrightarrow{\epsilon \to 0} \log(m + 1),$$

since the first term tends to $\log(m + 1)$ and the second, $m\epsilon \log((m + 1)\epsilon) \to 0$. Hence the bound is attained in the limit.

## 6 Empirical Study of Local Acceptance

In many of our results, we have derived bounds in terms of various kinds of margins on the target model probability distribution. In this section, we provide empirical evidence that margins are typically large in practice, but also that small margins can occur in some cases.

### 6.1 Setup

We estimate the target model distributions of Qwen/Qwen3-1.7B and Qwen/Qwen3-4B models (Yang et al., 2025). We use the UltraChat 200k dataset (Ding et al., 2023) for evaluation. We choose 500 random prompts with at least 64 prompt tokens. Our generations last 128 steps. We finally store and analyze the target model distributions at each step of generation.

### 6.2 Model Distributions

We first analyze the distribution of the top token probability $p(x_0)$ across decoding steps in Table 1 and Figure 1.

We first observe that target models are typically very confident. Indeed, the mean top token probability is $\approx 0.85$ for Qwen3-1.7B and $\approx 0.87$ for Qwen3-4B, and the median is even higher at $\approx 0.97$ and $\approx 0.99$ respectively. The gap between the mean and median indeed suggests a long tail of low-margin steps which is where the relaxed criteria and tree-based acceptance can provide the most benefit.

We also observe that the median cumulative probability of the top-3 tokens for both models rounds to 1, meaning that almost all of the probability mass concentrates on a few tokens on typical steps. Even on the hard tail of low-margin steps (p5), the top 5 tokens carry $\ge 0.79$ of the mass and the top 10 carry $\ge 0.90$.

These observations do not by themselves imply high acceptance for an arbitrary drafter. Instead, they show that many target model distributions have local acceptance certificates. Consequently, a drafter that achieves small KL on such prefixes would be certified for acceptance by our bounds. The low-probability tail is where relaxed or tree-based criteria can improve the KL thresholds and allow higher acceptance rates.

Table 1: Distribution of top-$k$ cumulative target probability $\sum_{i=1}^k p_{(i)}$ over decoding steps, where $p_{(i)}$ is the $i$-th largest target probability.

| $k$ | Qwen3-1.7B Mean | Qwen3-1.7B Med | Qwen3-1.7B p5 | Qwen3-1.7B p25 | Qwen3-4B Mean | Qwen3-4B Med | Qwen3-4B p5 | Qwen3-4B p25 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.845 | 0.969 | 0.343 | 0.846 | 0.871 | 0.988 | 0.391 | 0.886 |
| 3 | 0.963 | 1.000 | 0.715 | 0.984 | 0.974 | 1.000 | 0.787 | 0.992 |
| 5 | 0.980 | 1.000 | 0.792 | 0.995 | 0.988 | 1.000 | 0.852 | 0.998 |
| 10 | 0.991 | 1.000 | 0.901 | 0.999 | 0.995 | 1.000 | 0.927 | 1.000 |
| 25 | 0.997 | 1.000 | 0.964 | 1.000 | 0.998 | 1.000 | 0.976 | 1.000 |

(a) Qwen3-1.7B (b) Qwen3-4B

Figure 1: Distribution of the probability of the argmax token of both models. More than 40% of steps have a top-1 probability close to 1, however there is a long tail of low-probability steps.

### 6.3 KL Certificates

We also analyze the exact certificates for each acceptance criterion. For each criterion, we report the Mean, Median, p5 and p25 quantiles of the KL threshold distribution across decoding steps in Table 2. We focus on the lower quantiles because the upper quantiles are typically very large and less informative about the differences between criteria. Figure 2 shows the fraction of steps with certificates larger than $\epsilon$.

Higher certificates mean that the criterion is more tolerant of training error. We can see that additive relaxed acceptances are both more tolerant than strict greedy acceptance, although median for $t = 0.1$ is very close to the greedy case. The same can be seen for multiplicative relaxed acceptance with $\alpha = 0.5$. These relaxed acceptances mainly increase the certificate size on the tail of low margin steps as shown by increases in p5 quantiles.

On the other hand, Medusa's entropy based acceptance ($\epsilon_0 = 0.1$, $\delta_0 = 0.09$) substantially lifts the tail, with p5 $\approx 0.375$ for both models. This is because the entropy-based threshold is typically much smaller than the top-1 probability, so the margin $\gamma_H$ is typically large even on low-margin steps.

Finally, tree branching at $m = 2$ doubles the median certificate compared to strict greedy acceptance, and substantially lifts the tail as well. Increasing $m$ further continues to increase the certificates, although with diminishing returns.

Note the steep drop at $\log(2)$ for the greedy case which empirically validates the certificate upper bound in Theorem 4.6 and corresponds to the large number of confident steps with $p(x_0) \approx 1$ which matches our limiting construction in Theorem 4.6.

Table 2: Empirical distribution of exact KL certificates over decoding steps. Higher certificates mean more tolerant of training error. We report the Mean, Median, 5th Percentile and 25th Percentile certificate values.

| Criterion | Qwen3-1.7B Mean | Qwen3-1.7B Med | Qwen3-1.7B p5 | Qwen3-1.7B p25 | Qwen3-4B Mean | Qwen3-4B Med | Qwen3-4B p5 | Qwen3-4B p25 |
|---|---|---|---|---|---|---|---|---|
| Strict greedy | 0.438 | 0.559 | 0.006 | 0.160 | 0.468 | 0.619 | 0.007 | 0.217 |
| Additive ($t = 0.1$) | 0.445 | 0.559 | 0.023 | 0.178 | 0.475 | 0.619 | 0.025 | 0.236 |
| Additive ($t = 0.3$) | 0.482 | 0.573 | 0.102 | 0.272 | 0.505 | 0.625 | 0.107 | 0.315 |
| Mult. ($\alpha = 0.5$) | 0.464 | 0.560 | 0.061 | 0.235 | 0.492 | 0.619 | 0.066 | 0.288 |
| Mult. ($\alpha = 0.1$) | 0.555 | 0.610 | 0.279 | 0.435 | 0.573 | 0.643 | 0.296 | 0.465 |
| Medusa ($\epsilon_0 = 0.1$, $\delta_0 = 0.09$) | 0.598 | 0.646 | 0.375 | 0.522 | 0.606 | 0.664 | 0.378 | 0.536 |
| Tree ($m = 2$) | 0.772 | 0.962 | 0.071 | 0.448 | 0.820 | 1.036 | 0.099 | 0.538 |
| Tree ($m = 4$) | 1.213 | 1.456 | 0.249 | 0.862 | 1.276 | 1.541 | 0.327 | 0.995 |
| Tree ($m = 8$) | 1.736 | 2.038 | 0.531 | 1.355 | 1.814 | 2.126 | 0.663 | 1.520 |

(a) Qwen3-1.7B (b) Qwen3-4B

Figure 2: Both models have similar output distributions and hence have similar greedy certificate distributions. We note that there is a sharp drop at $\log(2)$ because the certificate is bounded above by $\log(2)$ which corresponds to the large number of very certain generation steps. We maintain the same x-limits across all graphs for easier comparison.

In Table 3, we analyze the sensitivity of the additive and multiplicative certificates to the threshold parameters $t$ and $\alpha$. We can see that small values of $t$ and large values of $\alpha$ are close to the greedy case, while large $t$ and small $\alpha$ substantially increase the certificates. We note that the values of $t$ smaller than 0.1 and $\alpha$ larger than 0.5 have negligible effect on the certificates.

This phenomenon is also illustrated in Figure 3 and Figure 4, where we plot the fraction of steps with certificates larger than $\epsilon$ for different values of $t$ and $\alpha$. We can see that the curves for $t = 0.01$ and $\alpha = 0.9$ are almost identical to the greedy case, while larger $t$ and smaller $\alpha$ substantially increase the fraction of steps with large certificates. We also note that the same drop at $\log(2)$ occurs for all curves, which corresponds to the large number of very certain steps with $p(x_0) \approx 1$ consistent with Theorem 4.6.

For the mixed certificate of top-m and additive relaxed acceptance case, we notice that for small $t$ as we expected, the certificate is mostly determined by the additive relaxation threshold, while for smaller $m$ and larger $t$ the top-m gate has a greater effect. Namely, we find that the certificates for $t = 0.1, m = 2$ and $t = 0.2, m = 2$ are mostly constrained by $m = 2$ while for larger $m$ the additive branch is more constraining. In addition, for $t = 0.2$ the effect of the top-m condition can be seen to be more pronounced as $m$ increases as there is a small distinction between $m = 4$ and $m = 6$ in both models.

(a) Qwen3-1.7B (b) Qwen3-4B

Figure 3: Additive relaxed certificate comparison across different values of $t$. We see the same drop at $\log(2)$ as in the greedy case corresponding to the limiting case in Theorem 4.6.

(a) Qwen3-1.7B (b) Qwen3-4B

Figure 4: Multiplicative relaxed certificate comparison across different values of $\alpha$. We see the same drop at $\log(2)$ as in the greedy case corresponding to the limiting case in Theorem 4.6.

Finally, we also examine the Tree-based acceptance certificates. We also observe the $\log(m+1)$ upper bound from Theorem 5.3 in practice for $m$-branching which is indeed higher than $\log(2)$ for single-token criteria.

### 6.4 Guaranteed Acceptance Lengths

In practice, one of the most common metrics for evaluating the quality of a draft model is the expected acceptance length, i.e., the expected number of tokens accepted before the first rejection. We can use our certificates to derive lower bounds on this quantity assuming that each draft can have unlimited length similar to Yin et al. (2024).

For a fixed $\epsilon$, call a position $\epsilon$-certified for a criterion if its exact certificate exceeds $\epsilon$. We compute the average length of consecutive $\epsilon$-certified positions along the generated trajectories. If a drafter satisfies $\mathrm{KL}(p_h \,\|\, q_h) < \epsilon$ at every position in such a run, then the corresponding tokens are guaranteed to be accepted.

Table 3: Sensitivity of additive and multiplicative certificates to the threshold parameters.

| Additive certificate | | | Multiplicative certificate | | |
|---|---|---|---|---|---|
| $t$ | p5 (1.7B) | p5 (4B) | $\alpha$ | p5 (1.7B) | p5 (4B) |
| 0.01 | 0.008 | 0.008 | 0.9 | 0.008 | 0.008 |
| 0.05 | 0.011 | 0.014 | 0.7 | 0.027 | 0.030 |
| 0.10 | 0.023 | 0.025 | 0.5 | 0.061 | 0.066 |
| 0.20 | 0.056 | 0.061 | 0.3 | 0.125 | 0.141 |
| 0.30 | 0.102 | 0.107 | 0.2 | 0.176 | 0.196 |
| 0.50 | 0.217 | 0.218 | 0.1 | 0.279 | 0.296 |

Table 4: Top-$m$ additive relaxed acceptance 5th percentile of the certificate.

| $t$ | p5 (1.7B) $m = 2$ | p5 (1.7B) $m = 4$ | p5 (1.7B) $m = 6$ | p5 (1.7B) $m = 8$ | p5 (4B) $m = 2$ | p5 (4B) $m = 4$ | p5 (4B) $m = 6$ | p5 (4B) $m = 8$ |
|---|---|---|---|---|---|---|---|---|
| 0.01 | 0.008 | 0.008 | 0.008 | 0.008 | 0.011 | 0.011 | 0.011 | 0.011 |
| 0.05 | 0.011 | 0.012 | 0.012 | 0.012 | 0.014 | 0.015 | 0.015 | 0.015 |
| 0.10 | 0.018 | 0.023 | 0.024 | 0.024 | 0.023 | 0.027 | 0.027 | 0.027 |
| 0.20 | 0.037 | 0.054 | 0.056 | 0.057 | 0.045 | 0.060 | 0.063 | 0.063 |

In Tables 5 and 6, we report these certifiable acceptance lengths assuming that at each step we are able to guarantee $\mathrm{KL}(p, q) < \epsilon$. We vary $\epsilon$ from 0.01 to 0.69 (which is approximately $\log(2)$, the universal ceiling for single-token criteria) to see how the expected certifiable acceptance length changes as we relax the training KL bound. A token is accepted if its exact certificate exceeds $\epsilon$. The number of steps we sampled exceeds 63000.

We observe that for very accurate draft models, usually unattainable in practice, the relaxed criteria can cause very long certifiable acceptance runs. However, in the more realistic regimes where $\epsilon$ is larger, we see certifiable acceptance length of around 2 to 5 for single-token criteria which are quite consistent with many speculative decoding papers (Li et al., 2026; Chen et al., 2026).

Some relaxed acceptance schemes can cause almost every draft to be accepted. This is not necessarily beneficial, since it may cause quality degradation in extreme cases, for instance when the KL bound $\epsilon$ is as large as $0.3$ under our Medusa settings.

Comparing the tree based acceptance to the single-token criteria, we see that it can substantially increase the certifiable acceptance lengths with also no output quality degradation as our tree-based analysis performs strict greedy acceptance. However, this also increases the computational requirements significantly.

(a) Qwen3-1.7B (b) Qwen3-4B

Figure 5: Tree certificate comparison.

Table 5: Mean certifiable acceptance length for Qwen3-1.7B as a function of the training KL bound $\epsilon$. Each entry is the empirical mean accepted run starting from a random decoding position, where a position is accepted if its exact certificate exceeds $\epsilon$. We capped the run lengths at 100. The ones exceeding 100 are marked with $>100$.

| Criterion | 0.01 | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 0.69 |
|---|---|---|---|---|---|---|---|---|
| Strict greedy | 12.06 | 6.51 | 4.83 | 3.53 | 2.90 | 2.49 | 2.16 | 1.36 |
| Additive ($t = 0.1$) | 34.57 | 8.37 | 5.41 | 3.71 | 2.97 | 2.51 | 2.16 | 1.37 |
| Additive ($t = 0.3$) | $>100$ | $>100$ | 17.79 | 5.53 | 3.55 | 2.73 | 2.23 | 1.38 |
| Mult. ($\alpha = 0.5$) | $>100$ | 26.16 | 8.42 | 4.46 | 3.27 | 2.61 | 2.17 | 1.37 |
| Mult. ($\alpha = 0.1$) | $>100$ | $>100$ | $>100$ | 63.18 | 13.07 | 5.21 | 2.86 | 1.38 |
| Medusa ($\epsilon_0 = 0.1$, $\delta_0 = 0.09$) | $>100$ | $>100$ | $>100$ | $>100$ | 45.38 | 12.57 | 4.61 | 1.43 |
| Tree ($m = 2$) | 57.15 | 22.25 | 13.57 | 8.02 | 5.81 | 4.36 | 3.55 | 2.72 |
| Tree ($m = 4$) | $>100$ | 68.99 | 41.51 | 21.95 | 14.14 | 10.31 | 7.88 | 5.31 |
| Tree ($m = 8$) | $>100$ | $>100$ | 90.03 | 54.67 | 36.46 | 25.27 | 18.78 | 11.93 |

Table 6: Mean certifiable acceptance length for Qwen3-4B as a function of the training KL bound $\epsilon$. Each entry is the empirical mean accepted run starting from a random decoding position, where a position is accepted if its exact certificate exceeds $\epsilon$. We capped the run lengths at 100. The ones exceeding 100 are marked with $>100$.

| Criterion | 0.01 | 0.05 | 0.10 | 0.20 | 0.30 | 0.40 | 0.50 | 0.69 |
|---|---|---|---|---|---|---|---|---|
| Strict greedy | 13.65 | 7.42 | 5.60 | 4.07 | 3.31 | 2.81 | 2.44 | 1.47 |
| Additive ($t = 0.1$) | 36.13 | 9.69 | 6.38 | 4.31 | 3.40 | 2.84 | 2.44 | 1.47 |
| Additive ($t = 0.3$) | $>100$ | 98.09 | 19.67 | 6.39 | 4.05 | 3.07 | 2.51 | 1.48 |
| Mult. ($\alpha = 0.5$) | $>100$ | 34.21 | 10.44 | 5.32 | 3.78 | 2.97 | 2.45 | 1.47 |
| Mult. ($\alpha = 0.1$) | $>100$ | $>100$ | $>100$ | 74.15 | 16.24 | 6.30 | 3.30 | 1.49 |
| Medusa ($\epsilon_0 = 0.1$, $\delta_0 = 0.09$) | $>100$ | $>100$ | $>100$ | 99.57 | 45.57 | 13.33 | 5.06 | 1.55 |
| Tree ($m = 2$) | 64.57 | 28.39 | 17.25 | 10.24 | 7.30 | 5.27 | 4.19 | 3.16 |
| Tree ($m = 4$) | $>100$ | 84.46 | 54.05 | 29.54 | 19.03 | 13.82 | 10.44 | 6.65 |
| Tree ($m = 8$) | $>100$ | $>100$ | $>100$ | 73.77 | 50.31 | 35.21 | 26.67 | 16.14 |

## 7 Conclusion

In this paper, we connected speculative decoding to local stability. While much existing theory focuses on exact stochastic sampling and distribution preservation, many practical decoding variants are governed by deterministic local events such as whether the draft mode matches the target mode, whether a drafted token lies above a relaxed target threshold, or whether a draft tree covers the target greedy token. We showed that these events admit exact KL certificates. For several cases when a single token is drafted, we identified rejection regions that were lower-level sets of the target model distribution. This framework recovers strict greedy decoding, additive and multiplicative relaxation, top-(m) relaxed acceptance, and entropy-based acceptance as special cases.

Our formulation also enables us to derive lower bounds on these KL thresholds for each criterion, and additionally construct examples that are asymptotically tight and in a few cases exact. We also derived universal upper bounds, showing that no single-token criterion of this form can have a KL threshold larger than $\log(2)$, and that for tree-based decoding with branching factor $m$ this ceiling extends to $\log(m + 1)$. Both bounds are tight in the limit.

These results highlight the role of target margins. Greedy decoding is often difficult on target distributions with small margins. Additive relaxed acceptance replaces this uncontrolled margin by a user-chosen tolerance, while multiplicative relaxation provides an acceptance method based on model confidence. Drafting multiple tokens such as branching at each step reduces the margin requirement from $\sqrt{2\epsilon}$ to $\sqrt{4\epsilon/(m + 1)}$. Empirical certificate diagnostics on Qwen3 models show that these effects are substantial in practice, particularly on the steps with low margin where greedy acceptance is least stable.

We would like to conclude this paper by posing some additional questions. The guarantees of this paper are local, in that they certify acceptance at a fixed prefix under a draft-target KL bound. A study on how successive drafts change these assumptions is an interesting direction and further bridges theory to practice. Furthermore, many tree-based decoding methods are dynamic, in that the tree structure can change at each draft step. Another question would be to develop a theory for these dynamic methods. Another question is whether other assumptions on the target distribution could lead to improved guarantees.

## References

- Kwangjun Ahn, Ahmad Beirami, Ziteng Sun, and Ananda Theertha Suresh. Spectr++: Improved transport plans for speculative decoding of large language models. In _NeurIPS 2023 Workshop Optimal Transport and Machine Learning_, 2023. URL https://openreview.net/forum?id=o8ZGNn9LpN.
- Zihao An, Huajun Bai, Ziqiong Liu, Dong Li, and Emad Barsoum. PARD: Accelerating LLM inference with low-cost PARallel draft model adaptation. In _The Fourteenth International Conference on Learning Representations_, 2026a. URL https://openreview.net/forum?id=XbOyv7iVGL.
- Zihao An, Taichi Liu, Ziqiong Liu, Dong Li, Ruofeng Liu, and Emad Barsoum. PARD-2: Target-Aligned Parallel Draft Model for Dual-Mode Speculative Decoding, 2026b. URL https://arxiv.org/abs/2605.08632. Version Number: 1.
- Zachary Ankner, Rishab Parthasarathy, Aniruddha Nrusimha, Christopher Rinard, Jonathan Ragan-Kelley, and William Brandon. Hydra: Sequentially-dependent draft heads for medusa decoding. In _First Conference on Language Modeling_, 2024. URL https://openreview.net/forum?id=FbhjirzvJG.
- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning_, ICML'24. JMLR.org, 2024.
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating Large Language Model Decoding with Speculative Sampling, 2023. URL https://arxiv.org/abs/2302.01318. Version Number: 1.
- Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block Diffusion for Flash Speculative Decoding, 2026. URL https://arxiv.org/abs/2602.06036. Version Number: 2.
- Zhuoming Chen, Avner May, Ruslan Svirschevski, Yu-Hsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable and robust speculative decoding. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_, 2024. URL https://openreview.net/forum?id=rk2L9YGDi2.
- Ning Ding, Yulin Chen, Bokai Xu, Yujia Qin, Zhi Zheng, Shengding Hu, Zhiyuan Liu, Maosong Sun, and Bowen Zhou. Enhancing chat language models by scaling high-quality instructional conversations, 2023.
- Maximilian Holsman, Yukun Huang, and Bhuwan Dhingra. Fuzzy speculative decoding for a tunable accuracy-runtime tradeoff. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), _Findings of the Association for Computational Linguistics: ACL 2025_, pp. 26257–26273, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-256-5. doi: 10.18653/v1/2025.findings-acl.1346. URL https://aclanthology.org/2025.findings-acl.1346/.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_, ICML'23. JMLR.org, 2023.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle: speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning_, ICML'24. JMLR.org, 2024a.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_, pp. 7421–7432, Miami, Florida, USA, 2024b. Association for Computational Linguistics. doi: 10.18653/v1/2024.emnlp-main.422. URL https://aclanthology.org/2024.emnlp-main.422.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _The Thirty-ninth Annual Conference on Neural Information Processing Systems_, 2026. URL https://openreview.net/forum?id=4exx1hUffq.
- Fangcheng Liu, Yehui Tang, Zhenhua Liu, Yunsheng Ni, Duyu Tang, Kai Han, and Yunhe Wang. Kangaroo: Lossless self-speculative decoding for accelerating LLMs via double early exiting. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_, 2024. URL https://openreview.net/forum?id=lT3oc04mDp.
- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_, pp. 932–949, La Jolla CA USA, April 2024. ACM. ISBN 979-8-4007-0386-7. doi: 10.1145/3620666.3651335. URL https://dl.acm.org/doi/10.1145/3620666.3651335.
- NVIDIA Corporation. TensorRT-LLM: A TensorRT toolbox for optimized large language model inference, 2026. URL https://github.com/NVIDIA/TensorRT-LLM. Accessed: 2026-06-05.
- SGLang Team. SGLang: A high-performance serving framework for large language models and multimodal models, 2026. URL https://github.com/sgl-project/sglang. Accessed: 2026-06-05.
- Jingwei Song, Xinyu Wang, Hanbin Wang, Xiaoxuan Lei, Bill Shi, Shixin Han, Eric Yang, Xiao-Wen Chang, and Lynn Ai. Mars: Unleashing the power of speculative decoding via margin-aware verification, 2026. URL https://arxiv.org/abs/2601.15498.
- Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. Blockwise parallel decoding for deep autoregressive models. In _Proceedings of the 32nd International Conference on Neural Information Processing Systems_, NIPS'18, pp. 10107–10116, Red Hook, NY, USA, 2018. Curran Associates Inc.
- Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, and Felix Yu. Spectr: Fast speculative decoding via optimal transport. In _Thirty-seventh Conference on Neural Information Processing Systems_, 2023. URL https://openreview.net/forum?id=SdYHLTCC5J.
- Davis Wertheimer, Joshua Rosenkranz, Thomas Parnell, Sahil Suneja, Pavithra Ranganathan, Raghu Ganti, and Mudhakar Srivatsa. Accelerating Production LLMs with Combined Token/Embedding Speculators, 2024. URL https://arxiv.org/abs/2404.19124. Version Number: 2.
- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report, 2025. URL https://arxiv.org/abs/2505.09388.
- Ming Yin, Minshuo Chen, Kaixuan Huang, and Mengdi Wang. A theoretical perspective for speculative decoding algorithm. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_, 2024. URL https://openreview.net/forum?id=wSqpNeMVLU.
- Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. Draft & verify: Lossless large language model acceleration via self-speculative decoding. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pp. 11263–11282, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.607. URL https://aclanthology.org/2024.acl-long.607/.
- Lefan Zhang, Xiaodan Wang, Yanhua Huang, and Ruiwen Xu. Learning harmonized representations for speculative sampling. In _The Thirteenth International Conference on Learning Representations_, 2025. URL https://openreview.net/forum?id=T9u56s7mbk.
- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_, 2024. URL https://openreview.net/forum?id=VqkAKQibpq.
- Meiyu Zhong, Noel Teku, and Ravi Tandon. Speeding up speculative decoding via sequential approximate verification, 2025. URL https://arxiv.org/abs/2502.04557.

## A Appendix

In the appendix, we provide additional proofs for the results stated in the main text.

### A.1 Bounds and inverse expansion for g

**Lemma A.1** (Bounds for $g$). _For every $d ∈ [0, 1)$,_

$$\frac{d^2}{2} + \frac{d^4}{12} \le g(d) \le \frac{d^2}{2(1 - d^2)}.$$

_Proof._ The Taylor expansion of $g$ at the origin is

$$g(d) = \sum_{i=1}^\infty \frac{d^{2i}}{(2i - 1)(2i)}.$$

All coefficients are non-negative, so truncating after the $d^4$ term gives

$$g(d) \ge \frac{d^2}{2} + \frac{d^4}{12}.$$

For the upper bound, note that $g(0) = g'(0) = 0$ and

$$g''(x) = \frac{1}{2(1 + x)} + \frac{1}{2(1 - x)} = \frac{1}{1 - x^2}.$$

Hence $g''(x) \le 1/(1 - d^2)$ for every $x \in [0, d]$. Integrating both sides twice from $0$ to $d$ gives:

$$g(d) \le \frac{d^2}{2(1 - d^2)}.$$

**Lemma A.2** (Expansion of $g^{-1}$). _The function $g$ is strictly increasing on $[0, 1)$, so $g^{-1}$ is well defined on $[0, \log 2)$. As $\eta \to 0$,_

$$g^{-1}(\eta) = \sqrt{2\eta}\left( 1 - \frac{\eta}{6} + O(\eta^2) \right).$$

_Proof._ Since

$$g'(d) = \frac{1}{2} \log \frac{1 + d}{1 - d},$$

we have $g'(d) > 0$ for every $d \in (0, 1)$, and hence $g$ is strictly increasing. The Taylor expansion at the origin is

$$g(d) = \frac{d^2}{2} + \frac{d^4}{12} + O(d^6).$$

Consider

$$g(\sqrt{t}) = \sum_{i=1}^\infty \frac{t^i}{(2i - 1)(2i)}.$$

The power series inverse of $g(\sqrt{t})$ at $t = 0$ is:

$$t = 2\eta - \frac{2}{3}\eta^2 + O(\eta^3)$$

Taking square roots gives us

$$d = \sqrt{2\eta}\left( 1 - \frac{\eta}{6} + O(\eta^2) \right),$$

as claimed.

### A.2 Lemmas for Construction

**Lemma A.3.** _Let $V$ be finite, fix $x_1 \in V$, and let $p : V \to \mathbb{R}$. Then there exists a unique real number $c = c(x_1)$ satisfying_

$$c = \frac{p(x_1) + \sum_{v \neq x_1 : p(v) > c} p(v)}{1 + \left| \{v \neq x_1 : p(v) > c\} \right|} \in [p(x_1), 1].$$

_Proof._ Let us define

$$F(t) := p(x_1) - t + \sum_{v \neq x_1} \max\{p(v) - t, 0\}.$$

Since $V$ is finite, $F$ is a continuous function of $t$. Moreover, if $s < t$, then

$$F(s) - F(t) = (t - s) + \sum_{v \neq x_1} \left( \max\{p(v) - s, 0\} - \max\{p(v) - t, 0\} \right).$$

Since each term in the sum is non-negative, $F(s) > F(t)$, so $F$ is strictly decreasing. Also,

$$\lim_{t \to -\infty} F(t) = +\infty, \qquad \lim_{t \to +\infty} F(t) = -\infty.$$

Thus, there exists a $c$ such that $F(c) = 0$ by the intermediate value theorem. Rewriting the equation $F(c) = 0$ gives the desired fixed-point equation for $c$.

Since $F$ is strictly decreasing, the solution is unique.

Finally, since each $p(v) \in [0, 1]$, the right-hand side of the fixed-point equation is a convex combination of numbers in $[p(x_1), 1]$, so $c$ must also lie in $[p(x_1), 1]$.

**Lemma A.4.** _For any $p$ and $m$ with $x_0, x_1, ..., x_m$ satisfying $p(x_0) > p(x_1) \ge \cdots \ge p(x_m)$, there exists a unique solution $r$ to the equation_

$$p(x_0) - r = \sum_{i=1}^m \left( r - p(x_i) \right)_+.$$

_Proof._ The function

$$F(r) := p(x_0) - r - \sum_{i=1}^m \left( r - p(x_i) \right)_+$$

is continuous. It is differentiable on all but finitely many points (those being the $x_1, \dots, x_m$). Where it is differentiable, the derivative is:

$$F'(r) = -1 - \sum_{i=1}^m \mathbf{1}\{r > p(x_i)\} \le -1$$

It is hence strictly decreasing. At the endpoints, we have $F(0) = p(x_0) > 0$ and $F(p(x_0)) = -\sum_{i=1}^m \left( p(x_0) - p(x_i) \right)_+ < 0$. By the intermediate value theorem, there exists a solution to $F(r) = 0$ with $r \in (0, p(x_0))$, and by strict monotonicity, the solution is unique.
