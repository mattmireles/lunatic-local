# SpecTr: Fast Speculative Decoding via Optimal Transport

> **Paper metadata**
>
> - **Authors:** Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, Felix Yu
> - **Venue/status:** Advances in Neural Information Processing Systems 36
> - **Published:** 2023; arXiv 2023-10-23; revision 2024-01-18
> - **Identifier:** DOI 10.52202/075280-1314; arXiv:2310.15141v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2310.15141v2) · [Publication](https://doi.org/10.52202/075280-1314)
> - **Ingest source:** `README/Papers/pdfs/spectr-fast-speculative-decoding-via-optimal-transport.pdf` ([PDF](https://arxiv.org/pdf/2310.15141))
> - **Source SHA-256:** `282933bead429a13c239f739376490365d724e124fc9b1a4737be27e8c80bfc4`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Global Resolution: Optimal Multi-Draft Speculative Sampling via Convex Minimization](./global-resolution-optimal-multi-draft-speculative-sampling-via-convex-minimization.md) — Check the scope of multi-draft acceptance bounds against the assumed proposal law.
- [Towards Optimal Multi-draft Speculative Decoding](./towards-optimal-multi-draft-speculative-decoding.md) — Check the scope of multi-draft acceptance bounds against the assumed proposal law.
- **Papers:** [Block Verification Accelerates Speculative Decoding](./block-verification-accelerates-speculative-decoding.md) — cites this paper (arXiv:2310.15141)
- **Papers:** [Decoding Speculative Decoding](./decoding-speculative-decoding.md) — cites this paper (arXiv:2310.15141)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Inference with Reference: Lossless Acceleration of Large Language Models](./inference-with-reference-lossless-acceleration-of-large-language-models.md) — cited in references (arXiv:2304.04487)

---

# SpecTr: Fast Speculative Decoding via Optimal Transport

**Ziteng Sun**$^*$ **Ananda Theertha Suresh**$^*$ **Jae Hun Ro**
Google Research, New York
zitengsun@google.com, theertha@google.com, jaero@google.com

**Ahmad Beirami** **Himanshu Jain** **Felix Yu**
Google Research, New York
beirami@google.com, himj@google.com, felixyu@google.com

> $^*$Equal contribution.

## Abstract

Autoregressive sampling from large language models has led to state-of-the-art results in several natural language tasks. However, autoregressive sampling generates tokens one at a time making it slow, and even prohibitive in certain tasks. One way to speed up sampling is *speculative decoding*: use a small model to sample a *draft* (block or sequence of tokens), and then score all tokens in the draft by the large language model in parallel. A subset of the tokens in the draft are accepted (and the rest rejected) based on a statistical method to guarantee that the final output follows the distribution of the large model. In this work, we provide a principled understanding of speculative decoding through the lens of optimal transport (OT) with *membership cost*. This framework can be viewed as an extension of the well-known *maximal-coupling* problem. This new formulation enables us to generalize the speculative decoding method to allow for a set of $k$ candidates at the token-level, which leads to an improved optimal membership cost. We show that the optimal draft selection algorithm (transport plan) can be computed via linear programming, whose best-known runtime is exponential in $k$. We then propose a valid draft selection algorithm whose acceptance probability is $(1 - 1/e)$-optimal multiplicatively. Moreover, it can be computed in time almost linear with size of domain of a single token. Using this new draft selection algorithm, we develop a new autoregressive sampling algorithm called *SpecTr*, which provides speedup in decoding while ensuring that there is no quality degradation in the decoded output. We experimentally demonstrate that for state-of-the-art large language models, the proposed approach achieves a wall clock speedup of 2.13X, a further 1.37X speedup over speculative decoding on standard benchmarks.

## 1 Introduction

Autoregressive language models have shown to achieve state-of-the-art results in several natural language tasks [2, 5, 26, 27]. During inference, given a context $x^t := x(1), x(2) …, x(t)$, an autoregressive model $M_b$ generates successive tokens $x(t+1), x(t+2), …$ via temperature sampling [1, 10], where the next token $x(t + 1)$ is drawn from the temperature-scaled distribution $M_b(· | x^t)$. If the temperature is zero, i.e., greedy decoding, the next token is determined by the maximum likelihood method i.e., $x(t+1) = \arg\max_{x ∈ Ω} M_b(x | x^t)$, where $Ω$ is the domain of a single token also referred to as the vocabulary. The sampling approach can be further combined with other sampling primitives such as nucleus sampling [16] and top-$k$ sampling [9, 23].

All these approaches are autoregressive decoding$^2$ methods, where tokens are generated serially one after another, which can be slow or even prohibitive in several applications [24]. Hence, several techniques have been proposed to improve the speed of decoding. Before we proceed further, we first present some notations and a simplified computational model.

**Notations.** We use $x^{i:j}$ to denote the sequence $x(i), x(i + 1), …, x(j)$ and when $i = 1$, we simply use $x^j = x^{1:j}$. $x(i)$ denotes the $i$-th entry of $x$. Subscripts are used to distinguish between different sequences, e.g., $x_1^t$ and $x_2^t$ denote two sequences of length $t$. We use $[n]$ to denote the set $\{1, …, n\}$.

### A simplified computational model.

- **Standard inference.** Given a context _x_<sup>_t_</sup>, with $O(t^2)$ computation and $O(1)$ time, an autoregressive model $M_b$ can compute $M_b(y | x^t)$, the (temperature-scaled) probability of all possible next tokens $y ∈ Ω$.
- **Parallelization along the time axis.** Given a context _x_<sup>_t_</sup>, with $O(t^2)$ computation and $O(1)$ time, an autoregressive model $M_b$ can compute $M_b(y | x^i)$, for all $y ∈ Ω$ and $i ∈ \{1, 2, …, t\}$.
- **Parallelization along time and batch axis.** Let $K$ be the maximum batch size that can be used during the inference of the autoregressive model. Given several contexts, $x_1^t, x_2^t, … x_K^t$, with $O(Kt^2)$ computation and $O(1)$ time, an autoregressive model $M_b$ can compute $M_b(y | x_j^i)$, for all $y ∈ Ω$, $i ∈ [t]$, and $j ∈ [K]$.$^3$

The above computation model shows that parallelizing along time and batch axes does not increase the computation time. It is a simplified characterization of the typical hardware, such as TPUs and GPUs, used in neural network inference. Previous approaches also assume similar computational model to devise faster decoding algorithms [19, 4]. In practice, there will be some overhead depending on hardware, implementation and resource utilization. In Appendix E, we experimentally verify that the theoretical gains are largely preserved for a large transformer model in practice. We also note that there are efficient transformer architectures, which reduces the computation cost from $O(t^2)$ to $O(t \log t)$ (see [25] for a detailed survey). Such approaches are orthogonal to the focus of this paper, and they can be easily combined with our approach.

Broadly speaking, multiple previous approaches proposed to guess a few possible future tokens using an efficient model. They then compute several conditional probability distributions from the large model based on the guesses. Computing the distributions takes $O(1)$ time due to parallelization along the time axis. The guessed tokens are then accepted or rejected based on a statistical method such that the accepted tokens are effectively samples from the large model. This guarantees that there is provably no degradation in the quality of the decoded output compared to that of the large model. When the guesses are plausible under the large model, multiple tokens will be accepted, leading to a larger gain in latency improvement. We will further characterize the acceptance probability as a function of the closeness of the distributions of large model and the small model. While this approach incurs the same computation cost as vanilla decoding (under the simplified computational model assumed in this paper), it can significantly improve decoding latency due to parallelization.

The goal of this work is to provide a principled understanding of the above approaches and discuss optimality conditions and algorithmic improvements. We start by providing a more formal overview of speculative decoding and related works.

## 2 Previous works and speculative decoding

Previous approaches make use of parallelization along the time axis to provide speedups. They first predict multiple tokens and validate if these multiple tokens can be generated by the model with the corresponding sampling or decoding scheme. For greedy decoding, multiple tokens can be predicted by a separate model [24], aggressive decoding [11], or retrieval augmented text [29]. For sampling, recently [19, 4] proposed an algorithm called speculative decoding, and we provide an overview of this algorithm in the rest of the section. Suppose we have access to a computationally-inexpensive draft model $M_s$, which predicts the next token given the context, and the predictions of $M_s$ are close to that of $M_b$ for most contexts. Suppose we have obtained prefix _x_<sup>_t_</sup>. The next iteration of the speculative algorithm can be broken down into three steps (see Fig. 1 for an illustration).

> $^2$In this work, we use the words *sampling* and *decoding* interchangably to refer to the process of sequentially generating tokens from a language model.

> $^3$When the assumption holds, one could naively batch multiple decoding contexts, which improves decoding throughput, but not the latency of each context.

Figure 1: One iteration of speculative decoding [19, 4]. Tokens in blue are decoded tokens from previous iterations, which are used as context for the current iteration. Tokens in red are drafts from the small model based on the context. The underlined tokens are the newly decoded tokens in the current iteration, where underlined red tokens represent tokens selected from the draft and underlined green token is selected from the residual distribution.

1. **Draft construction.** The draft model is used to efficiently and “speculatively” sample $L$ tokens, $\tilde{x}(t + 1), …, \tilde{x}(t + L)$. We keep the conditional probabilities on the next token $M_s(y | x^t, \tilde{x}^{t+1:t+i})$ for each $i < L$ and $∀ y ∈ Ω$.
2. **Conditional probability computation.** After observing the samples, we compute the conditional distributions $M_b(y | x^t, \tilde{x}^{t+1:t+i})$ for each $i ≤ L$ and $∀ y ∈ Ω$ in parallel (along time axis) in $O(1)$ time.
3. **Draft selection.** Validate and select first $L'$ of the $L$ tokens and set $x(t + i) = \tilde{x}(t + i)$ for $i ≤ L'$ given the draft sequence and the conditional probabilities from both models. Sample a token $\tilde{x}(t + L' + 1)$ from a *residual* distribution as a *correction* to the rejected token.$^4$

After this step, we use $x_1^{t+L'+1}$ as the next context and sample the next few tokens using speculative decoding iteratively. For a complete statement of the algorithm, we refer the readers to [19, 4]. The crux of the above steps is draft selection, which given a draft sequence and the conditional probabilities from both models, selects a valid sequence such that the output has the same distribution as that of the large model. In speculative decoding, this is achieved via recursively applying a token-level maximal coupling algorithm, which is provided in Algorithm 1. Note that for the draft selection, Algorithm 1 is applied where $p$ is the conditional distribution of the draft model $M_s(· | x^t)$ and $q$ is the conditional distribution of the large model $M_b(· | x^t)$ (which may be further conditioned on the newly decoded tokens).

**Algorithm 1** Token-level maximal coupling

**Input:** Distributions $p, q$, Draft sample $X ∼ p$.

1. Compute the *residual* distribution $p^{\mathrm{res}}$ where $∀ x ∈ Ω$, $p^{\mathrm{res}}(x) = \frac{q(x) - \min\{p(x), q(x)\}}{1 - \sum_{x'} \min\{p(x'), q(x')\}}$.
2. Sample $η ∼ U(0, 1)$.
3. **if** $η ≤ \min\left(1, \frac{q(X)}{p(X)}\right)$ **then**
4. &nbsp;&nbsp;&nbsp;&nbsp;**Return** $Y = X$. {Accept the draft token.}
5. **end if**
6. **Return** $Y ∼ p^{\mathrm{res}}$. {Sample a corrected token from the residual distribution.}

Algorithm 1 returns a random variable $Y$ which either is the accepted input $X$ or a sample from the residual distribution $p^{\mathrm{res}}$, which is defined in Step 1 of Algorithm 1. The algorithm is recursively applied as long as the draft tokens are accepted to select the first $L' ≤ L$ tokens from the draft model. For the first rejected token, the sample $Y$ from the residual distribution is used as a *correction*. Previous works showed that if $X ∼ p$, then $Y ∼ q$ [19, 4]. In the case of the draft selection, this means that the output of the algorithm is distributed according to $M_b(· | x^t)$, which is exactly the desired outcome. Furthermore

$$ \Pr(Y = X) = \sum_{x \in \Omega} \min(p(x), q(x)) = 1 - d_{\mathrm{TV}}(p, q), $$

where $d_{\mathrm{TV}}$ is the total variation distance between $p$ and $q$. The closer $p$ and $q$ are in $d_{\mathrm{TV}}$, the higher the chance of $Pr(Y = X)$, and fewer the number of serial calls to the larger model. In the ideal case, if $p = q$, then $Pr(Y = X) = 1$, i.e., the draft token is always accepted, and when used for speculative decoding we have $L' = L$. Together with the extra sampled token$^5$ from $M_b$, $L + 1$ tokens are obtained in one iteration. In such a case, based on our computational model (Section 1), assuming the decoding time of draft model is negligible, the speedup is $(L + 1)$ times.

> $^4$See Algorithm 1 for definition of the residual distribution. When $L' = L$, no token is rejected. The residual will just be the conditional probability $M_b(· | x^{t+L})$, which gives an *extra* decoded token.

> $^5$When $L' = L$, $x(t + L + 1)$ is sampled from $M_b(· | x^{t+L})$.

Figure 2: One iteration of *SpecTr*. Tokens in blue are decoded tokens from previous iterations, which are used as context for the current iteration. Tokens in red are drafts from the small model based on the context. The underlined tokens are the newly decoded tokens in the current iteration, where underlined red tokens represent tokens selected from the draft and underlined green token is selected from the residual distribution. See Fig. 3 for a more detailed run of the draft selection step.

## 3 Our contributions

From a theoretical viewpoint, the speculative decoding algorithm raises multiple questions.

- What is the relationship between speculative decoding and the broader literature of sampling in statistics?
- Is speculative decoding optimal in an information-theoretic sense?
- Speculative decoding uses parallelization along time to speed up decoding; would it be possible to use parallelization along batch (number of drafts) to further improve decoding speed?

We provide answers to all the above questions in this work. We first relate the problem of speculative decoding to the broader and well-studied discrete optimal transport theory through a token-level coupling problem (Section 4). With this connection, it becomes clear that the token-level draft selection is the optimal solution for optimal transport with indicator cost function and also related to the problem of maximal coupling [8]. Based on the connection to optimal transport, we show that one can further speed up the decoding by parallelizing along the batch axis by using multiple drafts from the draft model (Section 5).

More precisely, we formulate the token-level draft selection problem as a discrete optimal transport problem with membership cost, which is referred to as OTM. Discrete optimal transport can be solved with a linear program, but the number of variables is exponential in batch size, which can be prohibitive. To address this, we propose a valid transport plan that can be efficiently computed. Moreover, it achieves a $(1 - 1/e)$-approximation of the optimal acceptance probability (Section 6).

With the theoretically motivated algorithms and guarantees, we circle back to speeding up decoding and propose a new algorithm called *SpecTr* and theoretically show that it can be used to derive valid sequences from the large model with better speedups (Section 7). See Fig. 2 for an illustration of *SpecTr*. Compared to speculative decoding (Fig. 1), the main difference lies in the number of sampled drafts sampled from the small model and the selection algorithm that selects a valid sequence from multiple draft sequences. We remark here that the latter requires completely new statistical tools, and the connection between the token-level draft selection and OTM is critical for obtaining valid transport plans with good guarantees. We view this as one of the main contributions of the work. Similar to speculative decoding, there is provably no degradation in the quality of the decoded output compared that of the large model.

We then experimentally demonstrate the benefit of our approach on standard datasets (Section 8). More precisely, we show that for state-of-the-art large language models, *SpecTr* achieves a wall clock speedup of 2.13X, a further 1.37X speedup over speculative decoding on standard benchmarks.

Figure 3: An example run of the sequence-level draft selection in *SpecTr* with $L = 4$ and 4 draft sequences. In the first step, there are 4 drafts tokens, and the token-level draft selection algorithm selects the word ‘*be*’ which appeared thrice. Note that all tokens following ‘*be*’ are valid draft tokens from the small model. In the second step, there are 3 drafts and the selection algorithm selects ‘*liked*’. The next token-level selection algorithm will have two drafts (‘*by*’ and ‘*for*’) and it selects ‘*by*’. Finally, there is only one draft following ‘*by*’, and the selection algorithm doesn’t select it and outputs ‘*three*’ as a correction. The process ends and a total of 4 tokens are generated.

## 4 Token-level draft selection and optimal transport

In this section, we focus on the draft selection step of *SpecTr*. We start by considering the case when $L = 1$, which is a token-level draft selection problem. In particular, given context _x_<sup>_t_</sup>, let $X_1, … X_k$ be a collection of draft tokens sampled from the small model, e.g., sampled *i.i.d.* from $M_s(· | x^t)$. Note that by our assumption of the computation model, we could compute the following conditional probabilities from the large model in parallel (along time and batch axes):

$$ M_b(\cdot | x^t) \qquad \text{and} \qquad \forall i \in [k], \quad M_b(\cdot | x^t, X_i). $$

The goal of the draft selection algorithm $f : Ω^k → Ω$ is to output $Y = f(X^k)$, whose distribution follows $M_b(· | x^t)$, and hence is a valid sample from the large model. Moreover, when $Y ∈ \{X_1, …, X_k\}$, we could sample an extra token from $M_b(· | x^t, Y)$ without calling $M_b$ since we have already computed the conditional probabilities $M_b(· | x^t, Y)$. Hence we would like to maximize the probability that we accept one token from the set of drafts.

When $L > 1$, the drafts are sequences sampled from $M_s$, a sequence of token-level draft selection algorithms could be used along the time axis to select a valid sequence from the $M_b$. See an example in Fig. 3. The full details about the sequence-level selection algorithm is provided in Section 7.

The reminder of the section will be focused on the token-level draft selection problem. From the above discussion, there are the two main goals of the draft selection problem.

- **Validity.** The output token is always a valid token from the large model *i.e.*, its distribution follows the conditional probability of the large model. This guarantees that there is no quality degradation compared to the large model.
- **Maximizing acceptance.** The higher the probability that we accept a draft token, the more serial computation we can save through parallelization, and hence better speedup.

Before proposing our framework to achieve the above goals, we would like to first discuss the technical challenge of draft selection with multiple draft tokens. One attempt is to sequentially apply the acceptance phase of Algorithm 1 (line 3 - 5) to each draft token $X_i$ with $p = M_s(· | x^t)$ and $q = M_b(· | x^t)$. However, this approach would not guarantee that the final accepted token is from the desired distribution. To see this, consider the example of $p = Ber(1)$ and $q = Ber(1/2)$.$^6$ Then we have $∀ i = 1, …, k$, $X_i = 1$ and each of them will be accepted with probability $1/2$. After applying Algorithm 1 to all $X_i$’s, the probability of getting a 1 will be at least $1 - 1/2^k$ and hence the output distribution would not be $Ber(1/2)$ for $k > 1$. Therefore the algorithm does not produce valid samples, which is a requirement of the draft selection problem.

> <sup>6</sup> $Ber(b)$ denotes a Bernoulli distribution with the probability of seeing a head $b$.

In this work, we conduct a principled investigation of the draft selection problem, and show that these two main goals could be captured by the framework of optimal transport with a properly defined cost function. Next we define optimal transport formally and then connect it to draft selection with one draft. The generalization to multiple drafts is provided in Section 5.

**Coupling and optimal transport.** To simplify notations, we assume $Ω$ is a discrete domain. **Definition 1** (Coupling). For two probability distributions $P$ over $X$ and $Q$ over $Y$, we say a joint distribution $π$ supported over $X × Y$ is a coupling between $P$ and $Q$ if $∀ x, y$, $π(x, y) ≥ 0$,

$$ \forall y \in \mathcal{Y}, \quad \sum_{x \in \mathcal{X}} \pi(x, y) = Q(y), \qquad \text{and} \qquad \forall x \in \mathcal{X}, \quad \sum_{y \in \mathcal{Y}} \pi(x, y) = P(x). $$

We use $\Pi(P, Q)$ to denote the set of all possible couplings between $P$ and $Q$.

When it is clear from context, we will overload notation and refer to the probabilistic mapping $f_π : X → Y$ introduced by the conditional probability $π(y | x) := π(x, y)/P(x)$ as a coupling, which is also referred to as a transport plan from $P$ to $Q$ [28]. In this paper, we will set $P$ to be the distribution of the draft tokens and $Q$ to be the target distribution of the output token. In this case, the $f_π$ is a valid draft selection algorithm. Formally, this is stated in the claim below.

**Claim 1.** *For all $π ∈ \Pi(P, Q)$, let $f_π$ be the probabilistic mapping defined above. If $X ∼ P$, then $f_π(X) ∼ Q$.*

In this paper, we will design selection algorithms by finding valid couplings between the draft distribution and target distribution to guarantee validity of the output tokens.

**Definition 2** (Optimal Transport (OT) [28]). For a cost function $c : X × Y → ℝ_+$, the *transportation cost* of a coupling is defined as:

$$ C(\pi) = \mathbb{E}_{X,Y \sim \pi}[c(X, Y)]. $$

The *optimal transport plan* is the coupling $π ∈ \Pi(P, Q)$ that minimizes the transportation cost.

**Speculative decoding with one draft token.** With these definitions in place, we can see that with $X = Y = Ω$, the domain of the tokens and $P = p, Q = q$, we recover the speculative decoding objective with one draft token using the cost function of *indicator cost*, which captures the resampling cost, defined below:

$$ \forall x \in \Omega,\ y \in \Omega, \quad c(x, y) = \mathbb{1}\{y \neq x\}. $$

The transportation cost of the coupling will be $C(π) = 𝔼_{X,Y ∼ π}[\mathbb{1}\{Y ≠ X\}] = Pr_{X,Y ∼ π}(Y ≠ X)$. This optimal transport cost is known to be

$$ \min_{\pi \in \Pi(p,q)} \Pr_{X,Y \sim \pi}(Y \neq X) = \sum_{x \in \Omega} \min(p(x), q(x)), \tag{1} $$

which is achieved by the maximal coupling between $p$ and $q$ stated in Algorithm 1 [8]. And hence speculative sampling achieves the optimal cost with one draft token.

## 5 Optimal transport with multiple draft tokens

In this section, we generalize token-level selection to allow for multiple drafts. More formally, let $X = Ω^k$ for some $k ∈ ℕ_+$, which is the space of $k$ draft tokens from $Ω$ and $Y = Ω$, which is the space of the final sampled token from the desired distribution. To characterize the resampling cost with multiple draft tokens, we use the cost function of *membership cost*, defined below:

$$ \forall x \in \Omega^k,\ y \in \Omega, \quad c(x, y) = \mathbb{1}\{y \notin S(x)\}, $$

where $S(x) = \{o ∈ Ω \mid o \text{ appears in } x\}$ denotes the set of distinct elements in $x$. When $k = 1$, it recovers the indicator cost mentioned before. The transportation cost of the coupling is

$$ C(\pi) = \mathbb{E}_{X,Y \sim \pi}[\mathbb{1}\{Y \notin S(X)\}] = \Pr_{X,Y \sim \pi}(Y \notin S(X)). \tag{2} $$

We will also refer to the above cost $C(π)$ as the *rejection probability* due to its probabilistic interpretation. And similarly, $α(π) := 1 - C(π) = Pr_{X,Y ∼ π}(Y ∈ S(X))$ will be the *acceptance probability.* From now on we will use membership cost as the default cost function and refer to the optimal transport solution as *optimal transport with membership cost* (OTM). We use $π^*$ to denote the coupling that minimizes this cost $π^* = \arg\min_{π ∈ \Pi(P,Q)} C(π)$;$^7$ and the cost $C(π^*)$ is referred to as the *optimal transport cost* between $P$ and $Q$. We use $α(P, Q) = 1 - C(π^*)$ to denote the corresponding optimal acceptance probability.

> $^7$The existence of optimal coupling in discrete domain is well-known, e.g., see [28]. When the optimal coupling is not unique, we use $π^*$ to denote one of the optimal couplings.

**Draft selection with *i.i.d.* draft tokens.** In this paper, we will mainly focus on the case when the draft tokens are *i.i.d.* samples from a base distribution.$^8$ Let $p, q$ be supported over $Ω$ and the goal is to obtain one valid token from $q$ given $k$ *i.i.d.* samples from $p$. For *SpecTr* with context _x_<sup>_t_</sup>, we have $p = M_s(· | x^t)$ and $q = M_b(· | x^t)$. We set $P = p^{\otimes k}$, a product distribution whose marginals are all $p$, and $Q = q$. The OT problem we want to solve is the following:

> $^8$The above generic formulation immediately allows generalization to more complex draft selection strategies, such as sampling $k$ tokens without replacement, or using a different drafting distribution for each draft.

$$ \min C(\pi) \quad \text{s.t.} \quad \pi \in \Pi(p^{\otimes k}, q). \tag{3} $$

We overload notation and denote the *optimal acceptance probability* as $α_k(p, q) := α(p^{\otimes k}, q) = 1 - C(π^*)$. To better understand the quantity, we state a few properties about $α_k$.

**Lemma 1.** *(Appendix A.2) The optimal acceptance probability statisfies the following properties.*

- ***Monotonicity.*** *For any $p, q$ and $k ≥ 1$, $α_k(p, q) ≤ α_{k+1}(p, q)$.*
- ***Consistency.*** *If $∀ x ∈ Ω$, $q(x)/p(x)$ is bounded, we have $\lim_{k → ∞} α_k(p, q) = 1$. Else, $\lim_{k → ∞} α_k(p, q) = \sum_{x ∈ Ω} \mathbb{1}\{p(x) > 0\} q(x)$.*

The above properties demonstrate that for a large $k$, the value of $α_k$ can become large. Hence increasing $k$ could increase the acceptance probability, leading to further speedups. We now focus on computing the optimal transport plan and the optimal acceptance probability.

**OTM via Linear programming.** Optimal transport in discrete domain has been studied extensively [17, 22, 14], and it is shown that the optimal transport problem is equivalent to the following linear programming problem:

$$ \min \sum_{x \in \Omega^k} \sum_{y \in \Omega} \pi(x, y) \mathbb{1}\{y \notin S(x)\} \quad \text{s.t.} \quad \pi \in \Pi(P, Q). \tag{4} $$

The linear program in (4) has $|Ω|^{k+1}$ variables and $|Ω|^k + |Ω|$ equality constraints (see Definition 1). Linear programming can be solved in time polynomial in the number of variables and constraints [7, 22, 18],$^9$ implying the following lemma.

> $^9$To our best knowledge, the best practical computation bound (through interior-point method) is $O(|Ω|^{3k})$ [22] and the best theoretical computation bound is $O(|Ω|^{2.5k})$ [18].

**Lemma 2.** *Given $p, q$ over $Ω$, the solution to Eq. (3) can be computed in time $O(|Ω|^{O(k)})$.*

We refer to the optimal coupling obtained above as OTM-$k$ and denote it as $π^{\mathrm{OTM}-k}$. When $k = 1$, there is a closed form expression for the optimal acceptance cost (see Eq. (1)), whereas for larger values of $k$, we are unaware of a general closed form expression. In Appendix A.1, we provide an information-theoretic upper (and lower) bound, which is tight up to a multiplicative constant of $1 - (1 - 1/k)^k ≥ 1 - 1/e$.

While solving OTM in Eq. (4) gives the plan with optimal acceptance probability, to the best of our knowledge, the best-known runtime will be exponential in $k$, which can be prohibitive when either the vocabulary size $|Ω|$ or the number of draft tokens $k$ is large.$^{10}$ In the next section, we will present a selection algorithm that can be efficiently computed and show that it achieves an acceptance probability of at least $(1 - (1 - 1/k)^k)α_k ≥ (1 - 1/e)α_k$.

> $^{10}$For discrete OT, Sinkhorn algorithm could be used to solve an entropy-regularized version of OT, which has a better computation complexity [6]. However, the computation cost of the algorithm will still have a linear dependence on $|Ω|^k$, which can be prohibitive.

## 6 Draft selection via $k$-sequential selection

In this section, we present a sequential selection algorithm (K-SEQ), an approximate solution$^{11}$ to the optimal transport problem in Eq. (3), which can be efficiently computed in time almost linear in $|Ω|$ and logarithmic in $k$. The algorithm is presented in Algorithm 2.

> $^{11}$Note here that the solution still satisfies the constrains in Eq. (3), and hence is a valid transport plan. The term *approximate* here means that the solution is not the exact minimizer of the cost in Eq. (3).

**Algorithm 2** $k$-sequential selection algorithm (K-SEQ).

**Input:** Distributions $p, q$, samples $X_1, …, X_k ∼^{\mathrm{i.i.d.}} p$. $ρ ∈ [1, k]$: division factor.

1. Let $β_{p,q}(ρ) = \sum_{x ∈ Ω} \min(p(x), q(x)/ρ)$ and $p_{\mathrm{acc}} = 1 - (1 - β_{p,q}(ρ))^k$. Compute $p^{\mathrm{res}}$ where $∀ x ∈ Ω$, $p^{\mathrm{res}}(x) = \frac{q(x) - \min\left\{p(x), \frac{q(x)}{ρ}\right\} \frac{p_{\mathrm{acc}}}{β_{p,q}(ρ)}}{1 - p_{\mathrm{acc}}}$. (5)
2. **for** $i = 1, 2, …, k$ **do**
3. &nbsp;&nbsp;&nbsp;&nbsp;Sample $η_i ∼ U(0, 1)$.
4. &nbsp;&nbsp;&nbsp;&nbsp;**if** $η_i ≤ \min\left(1, \frac{q(X_i)}{ρ · p(X_i)}\right)$ **then**
5. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Return** $Y = X_i$. {Return the $i$th draft token.}
6. &nbsp;&nbsp;&nbsp;&nbsp;**end if**
7. **end for**
8. **Return** $Y ∼ p^{\mathrm{res}}$. {Sample a corrected token from the residual distribution.}

At a high-level, the algorithm goes over all $k$ draft samples generated from $p$ sequentially, and decides on whether to accept each $X_i$ based on the ratio $q(X_i)/p(X_i)$. The algorithm output the first accepted sample or result from a residual distribution $p^{\mathrm{res}}$ if none of the samples is accepted. To guarantee that the the final returned token is a valid sample from $q$, we choose an appropriate $ρ ∈ [1, k]$ and accept $X_i$ with probability $\min(1, q(X_i)/(ρ · p(X_i)))$ instead of $\min(1, q(X_i)/(p(X_i)))$ as in Algorithm 1. In Theorem 1, we show that with appropriately chosen $ρ$’s, Algorithm 2 is indeed valid transportation plans from $p^{\otimes k}$ to $q$. Moreover, to find the best transportation plan within the family, we only need to search over a single parameter $ρ$, which reduces the computation cost significantly. We also show that searching over this sub-family of couplings won’t decrease the optimal acceptance probability by a multiplicative constant. The performance of Algorithm 2 is stated in Theorem 1.

**Theorem 1.** *Let $β_{p,q}(ρ) = \sum_{x ∈ Ω} \min\left(p(x), \frac{q(x)}{ρ}\right)$ and $ρ^*$ be the solution to the identity below.*

$$ 1 - (1 - \beta_{p,q}(\rho))^k = \rho\beta_{p,q}(\rho). \tag{6} $$

*When $ρ ≥ ρ^*$, the coupling $π_ρ^{\mathrm{K\text{-}SEQ}}$ in Algorithm 2 is a valid transport plan from $p^{\otimes k}$ to $q$. When $ρ = ρ^*$, we have $α(π_{ρ^*}^{\mathrm{K\text{-}SEQ}}) ≥ (1 - e^{-1})α_k(p, q)$.*

*Moreover, $ρ^*$ can be computed up to accuracy $δ$ in time $O(|Ω| \log((k - 1)/δ))$.*

We provide the proof in Appendix C.1. In Appendix B, using a few canonical examples of distributions, we plot the acceptance probability of K-SEQ and compare it with the optimal acceptance probability $α_k$. It can be shown that K-SEQ could have a strictly worse acceptance probability compared to the OTM solution for certain cases while there also exist non-trivial cases where K-SEQ achieves the optimal acceptance probability.

Concurrent and recent work of [21, 20] has proposed another efficient algorithm for the draft selection phase. To the best of our knowledge, there is no optimality guarantee proved for their proposed algorithm. In Appendix B.3, we present its acceptance probability empirically for the canonical case of Bernoulli distributions, and show that both our proposed algorithms (OTM and K-SEQ) have a higher acceptance probability.

## 7 SpecTr: Application of OTM in autoregressive sampling

In this section, we describe how OTM can be used to speed up auto-regressive sampling, which we refer to as *SpecTr* sampling. Similar to speculative decoding, each iteration of *SpecTr* can be decomposed into three phases (Fig. 2):

1. **Draft set construction.** Given current context _x_<sup>_t_</sup>, use the draft model sample a set of $K$ draft sequences with length $L$, denoted by $S = \{z^L ∼ M_s(· | x^t)\}$. We keep the conditional probabilities $M_s(y | x^t, z^i)$ for all $y ∈ Ω$, $i ≤ L$ and $z^L ∈ S$.
2. **Conditional probability computation.** Compute the conditional probabilities on the next token for the large model $M_b(y | x^t, z^i)$ for all $y ∈ Ω$, $i ≤ L$ and $z^L ∈ S$ in parallel.
3. **Draft selection.** Select first $L'$ of the $L$ tokens and set $x(t + i) = z(i)$ for $i ≤ L'$ and some $z ∈ S$ given the set of draft sequences and the conditional probabilities from both models. Sample a token from a *residual* distribution as a correction to the rejected tokens.

The conditional probability computation step takes $O(1)$ when $|S|$ is not large based on our simplified computations model. We mainly focus on the draft set construction phase and draft selection phase.

**Algorithm 3** Draft selection with multiple candidates (DraftSelection).

**Input:** Input sequence _x_<sup>_t_</sup>; draft sequence length: $L$; draft sequences $S = \{z_i^L \mid i ≤ |S|\}$.

1. Compute a transport plan (using linear programming in Lemma 2 for an optimal solution or Algorithm 2 for a suboptimal solution) from $M_s(· | x^t)^{\otimes |S|}$ to $M_b(· | x^t)$, denoted by $π_t$.
2. Get the multi-set of next token-level drafts: $S_z = \{z_i(1)\}_{i ∈ [|S|]}$ and compute $Y = f_{π_t}(S_z)$.
3. **if** $L = 1$ **then**
4. &nbsp;&nbsp;&nbsp;&nbsp;**if** $Y ∈ S_z$ **then**
5. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Sample $Y' ∼ M_b(· | (x^t, Y))$.
6. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Return** $(x^t, Y, Y')$. {Sample an extra token if the last token is accepted.}
7. &nbsp;&nbsp;&nbsp;&nbsp;**else**
8. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**Return** $(x^t, Y)$. {Stop and return the corrected token and previous accepted tokens.}
9. &nbsp;&nbsp;&nbsp;&nbsp;**end if**
10. **end if**
11. Let $S_{\mathrm{next}} = \{z^{2:L} \mid z ∈ S \text{ and } z(1) = Y\}$ be the set that consists of sub-sequences of the candidates that agree with the selected next token.
12. **if** $S_{\mathrm{next}} = ∅$ **then**
13. &nbsp;&nbsp;&nbsp;&nbsp;**Return** $(x^t, Y)$. {Stop and return the corrected token and previous accepted tokens.}
14. **else**
15. &nbsp;&nbsp;&nbsp;&nbsp;**Return** DraftSelection$((x^t, Y), L - 1, S_{\mathrm{next}})$. {Keep the draft token and proceed to the next time step.}
16. **end if**

**Draft set with *i.i.d.* draft sequences.** Given context _x_<sup>_t_</sup>, a natural way to come up with a set of $K$ drafts is to independently sample $K$ draft sequences from $M_s(· | x^t)$, *i.e.*,

$$ z_1^L, z_2^L, \ldots, z_K^L \sim^{\mathrm{i.i.d.}} M_s(\underbrace{\cdot, \cdot, \ldots \cdot}_{L \text{ dots}} | x^t). \tag{7} $$

The draft set construction method in (7) can be generalized to a prefix-tree based algorithm. However, this generalized version did not perform better in our experiments. We include this construction in Appendix D for completeness.

**Draft selection with multiple candidates.** We present the sequence-level selection algorithm given a set of draft sequences in Algorithm 3. We assume the conditional probabilities on the next token are available given any prefix in the candidate set since they are computed in parallel in the second phase, and won’t list them as inputs explicitly in Algorithm 3.

A sample run of the algorithm is presented in Fig. 3. The algorithm proceeds in a recursive fashion. Given prompt _x_<sup>_t_</sup> and a candidate set $S$ sampled from $M_s(· | x^t)$, the algorithm first computes a token-level draft selection algorithm $f_π : Ω^{|S|} → Ω$ which is a transport plan from $M_s(· | x^t)^{\otimes |S|}$ to $M_b(· | x^t)$. Then $f_π$ is applied to the set of first tokens of the draft sequences in $S$ to obtained a valid token $Y$ from $M_b(· | x^t)$. If $Y$ is not the last token ($L ≥ 2$), we filter out sequences in $S$ whose first token is not $Y$ and denote the remaining sequences as $S_{\mathrm{next}}$ and feed it to the algorithm with context $(x^t, Y)$ and draft length $L - 1$. This goes on until we have $L = 1$ or $S_{\mathrm{next}} = ∅$.

In this case when $Y$ is the last token (*i.e.*, $L = 1$) and $Y ∈ S$, we have the choice to sample an additional token $M_b(· | (x^t, Y))$ since this conditional probability is already computed in the second phase. Due to the property of the token-level selection algorithms and the autoregressive structure of language models, it can be shown that $Y$ is always a valid sample from $M_b(· | x^t)$. Let $L'$ be the number of decoded tokens in one iteration. Note that this is a random variable in the range $[1, L+1]$.

The formal quality guarantee is stated in Theorem 2. We present the proof in Appendix C.2.

**Theorem 2.** *Assume all drafts in the set $S$ are generated from the small model with input _x_<sup>_t_</sup>, or more precisely, $∀ z ∈ S$,*

$$ \forall i \in [1, L], \quad z(i) \sim M_s(\cdot | x^t, z^{i-1}). \tag{8} $$

*Let $(x^t, Y^τ)$ be the output of Algorithm 3 where $τ$ is the length of the newly decoded tokens, then it satisfies that $Y^{1:τ}$ is distributed according to $M_b(·, ·, … · | x^t)$. More precisely, For any $τ_0 ∈ [1, L + 1]$, and any $τ_0$-length, sequence $o^{τ_0} = (o(1), …, o(τ_0)) ∈ Ω^{τ_0}$, we have*

$$ \Pr(Y^{\tau_0} = o^{\tau_0} \mid \tau = \tau_0) = \prod_{i=1}^{\tau_0} M_b(o(i) \mid x^t, o^{i-1}). $$

## 8 Experiments

We empirically evaluate *SpecTr* and compare it with two methods: (1) the baseline auto-regressive decoding; and (2) speculative decoding with $K = 1$. Note that all three methods effectively generate samples from the same baseline large model, and hence the quality of the two speculative decoding methods is *provably* neutral to that of the large model. Thus, we will only focus on measuring the speedup in our experiments. In the simplified computation model, we made the following assumptions: (1) Decoding time from small models is negligible compared to decoding from the small model; (2) Parallelization along the batch and time axis doesn’t increase the time for a serial call to the large model. With these, the theoretical speedup compared to baseline decoding will be the average number of decoded tokens per serial call, which is called *block efficiency* [19], defined below

$$ \text{Block efficiency} := \frac{\text{Total number of decoded tokens}}{\text{Number of serial calls to } M_b}. $$

However, in real deployment of the *SpecTr* algorithm, the actual end-to-end (wall clock) speedup is further impacted by the following aspects. (1) The decoding time for $M_s$ might not be negligible; (2) Parallelization along the batch and time axis might increase the time for a single call to $M_b$; (3) Overhead due to the implementation of additional functionalities in *SpecTr* such as the draft selection algorithm and switching between models. These factors will depend on how the algorithm is implemented and optimized. In our experiment, we consider both the block efficiency, and average wall clock speedup with our implementation of *SpecTr*.

We first present the performance of our algorithm and compare it to speculative decoding using state-of-the-art PALM-2 models with prompts from the one-billion language benchmark (LM1B) [3]. In Appendix E, we use a pair of smaller transformer models to break down different affecting factors mentioned above. In Table 1, we use PALM-2-Gecko and PALM-2-Bison as the small model and large model, respectively [13, 12]. The wall clock speedup is normalized by the wall clock latency of baseline autoregressive decoding. The time we log include all above mentioned aspects. In the considered parameter configurations, the wall clock speedup increases as $K$ and $L$ increases. As seen from the table, the actual wall clock speedup is smaller than the theoretical speedup of block efficiency, which is consistent with what we expected. Importantly, the benefit from *SpecTr* outweighs these overheads. In particular, when $L = 8$ and $K = 8$, our proposed *SpecTr* algorithm has a speedup of 2.13x, a further 1.37x increase compared to speculative decoding ($K = 1$).

Table 1: Experimental results on the LM1B dataset with PALM-2-Gecko as the small model and PALM-2-Bison as the large model. Results are averaged over 1000 test prompts and 3 random seeds.

| Algorithm | $K$ | $L$ | Block efficiency | Relative wall clock speedup (normalized by baseline) |
|---|---|---|---|---|
| Baseline | - | - | 1.0 | 1.0 |
| Speculative | 1 | 4 | 2.4 | 1.67 |
| *SpecTr* | 8 | 4 | **3.1** | **2.08** |
| Speculative | 1 | 8 | 2.9 | 1.56 |
| *SpecTr* | 8 | 8 | **4.0** | **2.13** |

## 9 Acknowledgements

Authors thank Asaf Aharoni, Kwangjun Ahn, Badih Ghazi, Sanjiv Kumar, Teodor Marinov, Michael Riley, and NeurIPS reviewers for helpful comments and discussions.

## References

- [1] David H Ackley, Geoffrey E Hinton, and Terrence J Sejnowski. A learning algorithm for boltzmann machines. *Cognitive science*, 9(1):147–169, 1985.
- [2] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. *Advances in neural information processing systems*, 33:1877–1901, 2020.
- [3] Ciprian Chelba, Tomas Mikolov, Mike Schuster, Qi Ge, Thorsten Brants, Phillipp Koehn, and Tony Robinson. One billion word benchmark for measuring progress in statistical language modeling. *arXiv preprint arXiv:1312.3005*, 2013.
- [4] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023.
- [5] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. Palm: Scaling language modeling with pathways. *arXiv preprint arXiv:2204.02311*, 2022.
- [6] Marco Cuturi. Sinkhorn distances: Lightspeed computation of optimal transport. In C.J. Burges, L. Bottou, M. Welling, Z. Ghahramani, and K.Q. Weinberger, editors, *Advances in Neural Information Processing Systems*, volume 26. Curran Associates, Inc., 2013.
- [7] George B Dantzig. Linear programming. *Operations research*, 50(1):42–47, 2002.
- [8] Frank Den Hollander. Probability theory: The coupling method. *Lecture notes available online (http://websites.math.leidenuniv.nl/probability/lecturenotes/CouplingLectures.pdf)*, 2012.
- [9] Angela Fan, Mike Lewis, and Yann Dauphin. Hierarchical neural story generation. *arXiv preprint arXiv:1805.04833*, 2018.
- [10] Jessica Ficler and Yoav Goldberg. Controlling linguistic style aspects in neural language generation. *arXiv preprint arXiv:1707.02633*, 2017.
- [11] Tao Ge, Heming Xia, Xin Sun, Si-Qing Chen, and Furu Wei. Lossless acceleration for seq2seq generation with aggressive decoding. *arXiv preprint arXiv:2205.10350*, 2022.
- [12] Google AI. Introducing PaLM 2, 2023. `https://blog.google/technology/ai/google-palm-2-ai-large-language-model/`.
- [13] Google PaLM-2 Team. PaLM 2 technical report, 2023.
- [14] Wenshuo Guo, Nhat Ho, and Michael Jordan. Fast algorithms for computational optimal transport and wasserstein barycenter. In Silvia Chiappa and Roberto Calandra, editors, *Proceedings of the Twenty Third International Conference on Artificial Intelligence and Statistics*, volume 108 of *Proceedings of Machine Learning Research*, pages 2088–2097. PMLR, 26–28 Aug 2020.
- [15] Jonathan Heek, Anselm Levskaya, Avital Oliver, Marvin Ritter, Bertrand Rondepierre, Andreas Steiner, and Marc van Zee. Flax: A neural network library and ecosystem for JAX, 2023.
- [16] Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, and Yejin Choi. The curious case of neural text degeneration. *arXiv preprint arXiv:1904.09751*, 2019.
- [17] Leonid V Kantorovich. On the translocation of masses. In *Dokl. Akad. Nauk. USSR (NS)*, volume 37, pages 199–201, 1942.
- [18] Yin Tat Lee and Aaron Sidford. Path finding methods for linear programming: Solving linear programs in o (vrank) iterations and faster algorithms for maximum flow. In *2014 IEEE 55th Annual Symposium on Foundations of Computer Science*, pages 424–433. IEEE, 2014.
- [19] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, pages 19274–19286. PMLR, 2023.
- [20] Yuhui Li, Chao Zhang, and Hongyang Zhang. Eagle: Lossless acceleration of llm decoding by feature extrapolation, 2023. `https://sites.google.com/corp/view/eagle-llm`.
- [21] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. Specinfer: Accelerating generative large language model serving with speculative inference and token tree verification, 2023.
- [22] Ofir Pele and Michael Werman. Fast and robust earth mover’s distances. In *2009 IEEE 12th international conference on computer vision*, pages 460–467. IEEE, 2009.
- [23] Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, et al. Language models are unsupervised multitask learners. *OpenAI blog*, 1(8):9, 2019.
- [24] Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. Blockwise parallel decoding for deep autoregressive models. *Advances in Neural Information Processing Systems*, 31, 2018.
- [25] Yi Tay, Mostafa Dehghani, Dara Bahri, and Donald Metzler. Efficient transformers: A survey. *ACM Computing Surveys*, 55(6):1–28, 2022.
- [26] Romal Thoppilan, Daniel De Freitas, Jamie Hall, Noam Shazeer, Apoorv Kulshreshtha, Heng-Tze Cheng, Alicia Jin, Taylor Bos, Leslie Baker, Yu Du, et al. Lamda: Language models for dialog applications. *arXiv preprint arXiv:2201.08239*, 2022.
- [27] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. LLaMA: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*, 2023.
- [28] Cédric Villani et al. *Optimal transport: old and new*, volume 338. Springer, 2009.
- [29] Nan Yang, Tao Ge, Liang Wang, Binxing Jiao, Daxin Jiang, Linjun Yang, Rangan Majumder, and Furu Wei. Inference with reference: Lossless acceleration of large language models. *arXiv preprint arXiv:2304.04487*, 2023.

## A Properties of optimal transport cost

### A.1 Information-theoretic upper (and lower) bound of $α_k$.

Below we provide an information-theoretic upper (and lower) bound in Lemma 3, which is tight up to a multiplicative constant of $1 - (1 - 1/k)^k ≥ 1 - 1/e$. The proof is presented in Appendix A.3. For the case of $k = 1$, the upper bound matches the optimal acceptance probability.

**Lemma 3.** *For any two distributions $p, q$ and $∀ k ≥ 1$, we have*

$$ (1 - (1 - 1/k)^k) \cdot \bar{\alpha}_k(p, q) \le \alpha_k(p, q) \le \bar{\alpha}_k(p, q), $$

*where*

$$ \bar{\alpha}_k(p, q) = \min_{\Omega_0 \subset \Omega} \left\{ \sum_{y \in \Omega_0} \min\{q(y), 1 - (1 - p(y))^k\} + \sum_{x^k \in \Omega^k} \min\left\{ \prod_{i=1}^k p(x_i), \sum_{y \in x^k \cap \Omega_0^c} q(y) \right\} \right\}. \tag{9} $$

In Appendix B, we plot $α_k$ as a function of $k$ for a few simple pairs of $(p, q)$’s as illustrative examples. We note that the upper bound in Lemma 3 is tight for examples considered in Appendix B.

### A.2 Proof of Lemma 1

We first prove *monotonicity*. By definition,

$$ \alpha_k(p, q) = 1 - \min_{\pi \in \Pi(p^{\otimes k}, q)} \Pr_{X^k, Y \sim \pi}(Y \notin S(X^k)) = \max_{\pi \in \Pi(p^{\otimes k}, q)} \Pr_{X^k, Y \sim \pi}(Y \in S(X^k)) $$

Moreover, for any $π ∈ \Pi(p^{\otimes k}, q)$, we can construct $π' ∈ \Pi(p^{\otimes k+1}, q)$ by setting

$$ \forall x^{k+1} \in \Omega^{k+1},\ y \in \Omega, \quad \pi'(x^{k+1}, y) = \pi(x^k, y)p(x(k + 1)), $$

*i.e.*, adding and independent sample from $p$ to _X_<sup>_k_</sup>.

Hence we have

$$ \begin{aligned}
\alpha_k(p, q) &= \max_{\pi \in \Pi(p^{\otimes k}, q)} \Pr_{X^k, Y \sim \pi}(Y \in S(X^k)) \\
&= \max_{\pi \in \Pi(p^{\otimes k}, q)} \Pr_{X^{k+1}, Y \sim \pi'}(Y \in S(X^k)) \\
&\le \max_{\pi \in \Pi(p^{\otimes k}, q)} \Pr_{X^{k+1}, Y \sim \pi'}(Y \in S(X^{k+1})) \\
&\le \max_{\pi' \in \Pi(p^{\otimes k+1}, q)} \Pr_{X^{k+1}, Y \sim \pi'}(Y \in S(X^{k+1})) \\
&= \alpha_{k+1}(p, q).
\end{aligned} $$

Next we prove *consistency*. We start with the case when $∀ x ∈ Ω$, $q(x)/p(x) < ∞$. To prove this, we will show that Algorithm 2 with $ρ_{\max} = \max_{x ∈ Ω} q(x)/p(x)$ statisifies

$$ \lim_{k \to \infty} \alpha(\pi_{\rho_{\max}}^{\mathrm{K\text{-}SEQ}}) = 1. $$

Since $α(π_{ρ_{\max}}^{\mathrm{K\text{-}SEQ}}) ≤ α_k(p, q)$, the above equation implies $\lim_{k → ∞} α_k(p, q) = 1$. Notice that by Lemma 4 and Theorem 1, $π_{ρ_{\max}}^{\mathrm{K\text{-}SEQ}}$ is a valid coupling, and

$$ \alpha(\pi_{\rho_{\max}}^{\mathrm{K\text{-}SEQ}}) = 1 - (1 - \beta_{p,q}(\rho_{\max}))^k, $$

where $β_{p,q}(ρ) = \sum_{x ∈ Ω} \min(p(x), \frac{q(x)}{ρ}) ≥ 1/ρ_{\max} > 0$. Taking $k → ∞$ concludes the proof.

For the case when $q(x)/p(x)$ is unbounded, there exists $x ∈ Ω$ such that $q(x) > 0$ and $p(x) = 0$. Let

$$ p_{\mathrm{off}} = \sum_{x \in \Omega} \mathbb{1}\{p(x) = 0\} q(x). $$

Let $x_0$ be such that $p(x_0) > 0$. We define $q'$ such that

$$ q' = \begin{cases} 0, & \text{if } p(x) = 0, \\ q(x), & \text{if } p(x) > 0 \text{ and } x \neq x_0, \\ q(x) + p_{\mathrm{off}}, & \text{if } x = x_0. \end{cases} $$

Then we have $d_{\mathrm{TV}}(q, q') = p_{\mathrm{off}}$, and hence by subadditivity of transport cost,

$$ \alpha_k(p, q) \ge \alpha_k(p, q') - p_{\mathrm{off}}. $$

Moreover, we have $∀ x ∈ Ω$, $q'(x)/p(x) < ∞$. Hence

$$ \lim_{k \to \infty} \alpha_k(p, q) \ge \lim_{k \to \infty} \alpha_k(p, q') - p_{\mathrm{off}} = 1 - p_{\mathrm{off}} = \sum_{x \in \Omega} \mathbb{1}\{p(x) > 0\} q(x). $$

### A.3 Proof of Lemma 3

For the upper bound, it would be enough to show that for any $π ∈ \Pi(p^{\otimes k}, q)$, and any $Ω_0 ⊂ Ω$, we have

$$ \Pr(Y \in S(X^k)) \le \sum_{y \in \Omega_0} \min\{q(y), 1 - (1 - p(y))^k\} + \sum_{x^k \in \Omega^k} \min\left\{ \prod_{i=1}^k p(x_i), \sum_{y \in S(x^k) \cap \Omega_0^c} q(y) \right\}. $$

$$ \begin{aligned}
\Pr(Y \in S(X^k)) &= \sum_{y \in \Omega} \sum_{x^k \in \Omega^k} \Pr(X^k = x^k, Y = y) \cdot \mathbb{1}\{y \in S(x^k)\} \\
&= \sum_{y \in \Omega_0} \sum_{x^k \in \Omega^k} \Pr(X^k = x^k, Y = y) \cdot \mathbb{1}\{y \in S(x^k)\} + \sum_{y \in \Omega_0^c} \sum_{x^k \in \Omega^k} \Pr(X^k = x^k, Y = y) \cdot \mathbb{1}\{y \in S(x^k)\} \\
&= \sum_{y \in \Omega_0} \Pr(y \in S(x^k), Y = y) + \sum_{x^k \in \Omega^k} \sum_{y \in S(x^k) \cap \Omega_0^c} \Pr(X^k = x^k, Y = y) \\
&\le \sum_{y \in \Omega_0} \min\{\Pr(y \in S(x^k)), q(y)\} + \sum_{x^k \in \Omega^k} \min\left\{\Pr(X^k = x^k), \sum_{y \in S(x^k) \cap \Omega_0^c} q(y)\right\} \\
&= \sum_{y \in \Omega_0} \min\{1 - (1 - p(y))^k, q(y)\} + \sum_{x^k \in \Omega^k} \min\left\{\prod_{i=1}^k p(x_i), \sum_{y \in S(x^k) \cap \Omega_0^c} q(y)\right\}.
\end{aligned} $$

For the lower bound, we show that K-SEQ achieves an acceptance probability of at least $(1 - (1 - 1/k)^k)\bar{α}_k(p, q)$, see Eq. (11), implying the lower bound guarantee.

## B Comparison between $α(π_{ρ^*}^{\mathrm{K\text{-}SEQ}})$ and $α_k$ for simple examples.

We illustrate the acceptance probabilities for our proposed token-level selection algorithms using a few simple examples and plot them in Figures 4 and 5. The analysis for these simple distributions is presented in Appendix B.1 and Appendix B.2.

**Pairs of Bernoulli distributions.** Let $Ber(b)$ be a Bernoulli distribution with probability $b$ of getting a head. In Figure 4, we plot the acceptance probability comparison between OTM-$k$ and K-SEQ for different Bernoulli distributions $q = Ber(b)$ as a function of $k$ when $p = Ber(0.25)$. Note that when $p = q$ ($b = 0.25$), the acceptance probability is always one for both methods. When $p ≠ q$, the acceptance probabilities for both methods increase as $k$ increases before they reach one. When $b = 0.1$ or $0.75$, K-SEQ has a worse acceptance probability compared to the OTM-$k$ algorithm. When $b = 1$, the two algorithms have the same performance.

Figure 4: Acceptance probability comparison between OTM-$k$ and K-SEQ when $p = Ber(0.25)$ and $q = Ber(b)$.

Figure 5: Optimal acceptance probability ($α_k$) as a function of $k$ when $p = U(d)$ for $d = 120$ and $q = U(d_q)$.

**Pairs of uniform distributions.** Let $U(d)$ denote a uniform distribution over $[d]$. In Figure 5, we plot the optimal acceptance probability for different uniform functions $q$ as a function of $k$. For these distributions, it can be shown that K-SEQ achieves the optimal acceptance probability $α_k$. Hence only $α_k$ is plotted. Observe that all acceptance probabilities are monotonically increasing and tend to one when $k → ∞$, as stated in Lemma 1.

### B.1 Calculations for $α_k$.

In this section, we provide a sketch of optimal acceptance probability calculations for results in Figures 4 and 5.

### Figure 4: $Ber(p)$ and $Ber(q)$.

The optimal acceptance probability is

$$ \alpha_k(\operatorname{Ber}(p), \operatorname{Ber}(q)) = \min(q, 1 - (1 - p)^k) + \min(1 - q, 1 - p^k). \tag{10} $$

Setting $Ω_0 = \{0, 1\}$ in Lemma 3 yields the upper bound. For the lower bound observe that since $Ω = \{0, 1\}$, $\mathbb{1}\{y ∉ S(x^k)\} < 1$ if and only if _x_<sup>_k_</sup> is $0^k$ or $1^k$. Hence,

$$ \begin{aligned}
\alpha_k(\operatorname{Ber}(p), \operatorname{Ber}(q)) &= \pi(X^k \notin \{0^k, 1^k\}) + \max_\pi \left\{ \pi(Y = 0, X^k = 0^k) + \pi(Y = 1, X^k = 1^k) \right\} \\
&= 1 - p^k - (1 - p)^k + \max_\pi \left\{ \pi(Y = 0, X^k = 0^k) + \pi(Y = 1, X^k = 1^k) \right\}.
\end{aligned} $$

Consider the transport plan $π$ given by $π(1^k, 1) = \min(p^k, q)$, $π(1^k, 0) = p^k - \min(p^k, q)$, $π(0^k, 0) = \min((1 - p)^k, 1 - q)$, and $π(0^k, 1) = (1 - p)^k - \min((1 - p)^k, 1 - q)$. It can be checked that this is a valid transport plan. To see this matches the upper bound on the optimal cost from Lemma 3, notice that

$$ \begin{aligned}
&1 - p^k - (1 - p)^k + \max_\pi \left\{ \pi(Y = 0, X^k = 0^k) + \pi(Y = 1, X^k = 1^k) \right\} \\
&= 1 - p^k - (1 - p)^k + \min(p^k, q) + \min((1 - p)^k, 1 - q).
\end{aligned} $$

If $p^k ≤ q$ and $(1 - p)^k ≤ 1 - q$, then the above equation simplifies to 1 and (10) also simplifies to 1. If $p^k > q$ and $(1 - p)^k ≤ 1 - q$, then the above equation simplifies to $1 + q - p^k$ and (10) also simplifies to the same quantity. Similarly, the proof applies for $p^k ≤ q$ and $(1 - p)^k > 1 - q$.

### Figure 5: $p = U(d)$ and $q = U(d/r)$.

The optimal acceptance probability is

$$ \alpha_k(U(d), U(d/r)) = 1 - (1 - 1/r)^k. $$

We first prove $α_k(U(d), U(d/r)) ≥ 1 - (1 - 1/r)^k$ by a construction. Let $S(X^k)$ be the set of unique symbols in _X_<sup>_k_</sup>. Consider the following transport plan, where $Y$ is drawn uniformly from $S(X^k) ∩ [d/r]$ and draws a new uniform sample from $[d/r]$ if $S(X^k) ∩ [d/r] = ∅$. Observe that since $U(d)$ is uniform over $[d]$, this is a valid transport plan and furthermore,

$$ \alpha_k(U(d), U(d/r)) \ge \Pr(S(X)^k \cap [d/r] \neq \emptyset) = 1 - (1 - 1/r)^k. $$

The upper bound follows by setting $Ω_0 = [d] \setminus [d/r]$ in Lemma 3.

$$ \alpha_k(U(d), U(d/r)) \le \Pr(S(X^k) \cap [d/r] \neq \emptyset) = 1 - (1 - 1/r)^k. $$

### B.2 Acceptance probability of K-SEQ for the example in Figure 5

In this section, we show that for the example in Figure 5, K-SEQ achieves the optimal acceptance accuracy. In this case, $p = U(d)$ and $q = U(d/r)$. Recall that the optimal acceptance probability is

$$ \alpha_k(U(d), U(d/r)) = 1 - (1 - 1/r)^k. $$

For $U(d)$ and $U(d/r)$, we have

$$ \beta(\rho) = \sum_{x \in [d]} \min\{p(x), q(x)/\rho\} = \frac{1}{\max\{r, \rho\}}. $$

And hence solving $1 - (1 - β(ρ))^k = ρβ(ρ)$ gives $ρ^* = r(1 - (1 - 1/r)^k)$. And be Theorem 1, we have

$$ \alpha(\pi_{\rho^*}^{\mathrm{K\text{-}SEQ}}) \ge 1 - (1 - \beta(\rho^*))^k = 1 - (1 - 1/r)^k. $$

And the equality holds since this is an upper bound for any coupling.

### B.3 Comparison to multi-round rejection sampling in [21, 20]

In this section, we compare our proposed draft selection algorithms (OTM and K-SEQ) to the multiround rejection sampling algorithm (MULTI-ROUND) in concurrent and recent work of [21, 20] (see Algorithm 1 in [20]) using the example of Bernoulli distributions. As Figure 6 demonstrates, both our proposed algorithms outperform their algorithm. The advantage of OTM is demonstrated by the fact it is the optimal algorithm under the validity guarantee of the final accepted token. Our proposed efficient algorithm K-SEQ also outperforms MULTI-ROUND for the considered examples. We leave a systematic comparison of the algorithms as future work.

Figure 6: Acceptance probability comparison among OTM-$k$, K-SEQ and MULTI-ROUND when $p = Ber(0.25)$ and $q = Ber(b)$. When $b = 0.25$, all three algorithms achieve an acceptance probability of 1, and hence omitted in the plot.

## C Analysis of *SpecTr*

### C.1 Proof of Theorem 1

We start by proving the following lemma on $ρ^*$.

**Lemma 4.** *Let*

$$ f(\rho) = 1 - (1 - \beta_{p,q}(\rho))^k - \rho\beta_{p,q}(\rho). $$

*Then we have Let $ρ^*$ be the solution to Eq. (6). Then when $d_{\mathrm{TV}}(p, q) ∈ (0, 1)$,*

- *$f(ρ)$ is monotone in $ρ$ in $[1, ∞)$;*
- *$ρ^* ∈ \left[1, \min\left\{k, \max_x \frac{q(x)}{p(x)}\right\}\right]$.*

*Proof.* It would enough to prove the followings: (1) $f(ρ)$ is monotone in $ρ$ in $[1, ∞)$; (2) $f(1) ≥ 0$; (3) $f(k) ≤ 0$; (4) $f\left(\max_x \frac{q(x)}{p(x)}\right) ≤ 0$.

To see (1), since $β_{p,q}(ρ)$ is decreasing in $ρ$, so is $1 - (1 - β_{p,q}(ρ))^k$. Moreover, $ρβ_{p,q}(ρ) = \sum_x \min\{ρ p(x), q(x)\}$, which is non-decreasing in $ρ$. Hence we have $1 - (1 - β_{p,q}(ρ))^k - ρβ_{p,q}(ρ)$ is decreasing.

To see (2), note that when $ρ = 1$, $β_{p,q}(ρ) = 1 - d_{\mathrm{TV}}(p, q)$. Hence we have

$$ 1 - (1 - \beta_{p,q}(1))^k = 1 - d_{\mathrm{TV}}(p, q)^k \ge 1 - d_{\mathrm{TV}}(p, q). $$

When $ρ = k$, (3) holds since for $x ∈ [0, 1]$, we have $1 - (1 - x)^k ≤ kx$. Moreover, when $ρ = \max_x \frac{q(x)}{p(x)} > 1$, we have $β_{p,q}(ρ) = 1/ρ$ and (4) holds since

$$ 1 - (1 - \beta_{p,q}(\rho))^k = 1 - (1 - 1/\rho)^k < 1 = \rho \cdot 1/\rho. $$

Next we prove Theorem 1, we will break the proof into four parts: (1) computation efficiency; (2) K-SEQ $π_ρ^{\mathrm{K\text{-}SEQ}}$ is a valid transport plan; (3) acceptance probability; (4) optimality guarantee of $π_{ρ^*}^{\mathrm{K\text{-}SEQ}}$.

**Computation efficiency.** Note that Lemma 4 immediately implies that $ρ^*$ can be computed up to arbitrary accuracy $δ$ in time $O(|Ω| \log((k - 1)/δ))$ using binary search over $[1, k]$.

**Valid transport plan.** We next prove that $π_ρ^{\mathrm{K\text{-}SEQ}}$ is a valid transport plan when $ρ ≥ ρ^*$. By Lemma 4, when $ρ ≥ ρ^*$, we have $1 - (1 - β_{p,q}(ρ))^k ≥ ρβ_{p,q}(ρ)$. Recall that $p_{\mathrm{acc}} = 1 - (1 - β_{p,q}(ρ))^k$, and

$$ \forall x \in \Omega, \quad p^{\mathrm{res}}(x) = \frac{q(x) - \min\left\{p(x), \frac{q(x)}{\rho}\right\} \frac{p_{\mathrm{acc}}}{\beta_{p,q}(\rho)}}{1 - p_{\mathrm{acc}}}. $$

$∀ x ∈ Ω$, we have

$$ \min\left(p(x), \frac{q(x)}{\rho}\right) \frac{p_{\mathrm{acc}}}{\beta_{p,q}(\rho)} \le \frac{1 - (1 - \beta_{p,q}(\rho))^k}{\rho\beta_{p,q}(\rho)} q(x) \le q(x), $$

this implies $p^{\mathrm{res}}(x) ≥ 0$ for all $x ∈ Ω$. Moreover,

$$ \sum_{x \in \Omega} p^{\mathrm{res}}(x) = \sum_{x \in \Omega} \frac{q(x) - \min\left\{p(x), \frac{q(x)}{\rho}\right\} \frac{p_{\mathrm{acc}}}{\beta_{p,q}(\rho)}}{1 - p_{\mathrm{acc}}} = 1. $$

Hence $p^{\mathrm{res}}$ is a valid distribution. It remains to show that the marginal of $Y$ is $q$. We first compute the probability of the output $Y = x$. Note that probability that $Y = X_1$ is

$$ p(X_1) \min\left(1, \frac{q(X_1)}{\rho p(X_1)}\right) = \min\left(p(X_1), \frac{q(X_1)}{\rho}\right). $$

Hence

$$ \Pr(Y = X_1 = x) = \min\left(p(x), \frac{q(x)}{\rho}\right). $$

Therefore,

$$ \Pr(Y = X_1) = \sum_x \min\left(p(x), \frac{q(x)}{\rho}\right) = \beta(\rho). $$

Similarly, probability that

$$ \Pr(Y = X_2 = x) = \Pr(Y \neq X_1)\Pr(Y = X_2 | Y \neq X_1) = (1 - \beta_{p,q}(\rho)) \min\left(p(x), \frac{q(x)}{\rho}\right). $$

Hence,

$$ \begin{aligned}
&\Pr\left(Y = x, \text{ one of } X^k \text{ is accepted}\right) \\
&= \sum_{i=0}^{k-1} \Pr(X_1, \ldots, X_i \text{ are rejected}, X_{i+1} \text{ is accepted, and } X_{i+1} = x) \\
&= \sum_{i=0}^{k-1} (1 - \beta_{p,q}(\rho))^i \cdot p(x) \cdot \min\left(1, \frac{q(x)}{p(x)\rho}\right) \\
&= \min\left(p(x), \frac{q(x)}{\rho}\right) \cdot \sum_{i=0}^{k-1} (1 - \beta_{p,q}(\rho))^i \\
&= \min\left(p(x), \frac{q(x)}{\rho}\right) \frac{1 - (1 - \beta_{p,q}(\rho))^k}{\beta_{p,q}(\rho)}.
\end{aligned} $$

Summing over all symbols $x$ yields

$$ \Pr(\text{one of } X^k \text{ is accepted}) = \sum_x \min\left(p(x), \frac{q(x)}{\rho}\right) \frac{1 - (1 - \beta_{p,q}(\rho))^k}{\beta_{p,q}(\rho)} = 1 - (1 - \beta_{p,q}(\rho))^k. $$

Hence we have

$$ \begin{aligned}
\Pr(Y = x) &= \Pr\left(Y = x, \text{ one of } X^k \text{ is accepted}\right) + \left(1 - \Pr\left(\text{one of } X^k \text{ is accepted}\right)\right) p^{\mathrm{res}}(x) \\
&= \min\left(p(x), \frac{q(x)}{\rho}\right) \frac{1 - (1 - \beta_{p,q}(\rho))^k}{\beta_{p,q}(\rho)} \\
&\quad + \left(1 - (1 - \beta_{p,q}(\rho))^k\right) \frac{q(x) - \min\left\{p(x), \frac{q(x)}{\rho}\right\} \frac{1 - (1 - \beta_{p,q}(\rho))^k}{\beta_{p,q}(\rho)}}{1 - (1 - \beta_{p,q}(\rho))^k} \\
&= q(x).
\end{aligned} $$

**Acceptance probability.** The acceptance probability holds since

$$ \alpha(\pi_\rho^{\mathrm{K\text{-}SEQ}}) \ge \Pr(\text{one of } X^k \text{ is accepted}) = 1 - (1 - \beta_{p,q}(\rho))^k. $$

**Optimality guarantee of $π_{ρ^*}^{\mathrm{K\text{-}SEQ}}$.** It can be seen that $β(ρ)$ is decreasing in $ρ$, and so is $1 - (1 - β_{p,q}(ρ))^k$. Hence we have

$$ \alpha(\pi_{\rho^*}^{\mathrm{K\text{-}SEQ}}) \ge 1 - (1 - \beta_{p,q}(\rho^*))^k \ge 1 - (1 - \beta_{p,q}(k))^k = c_k(p, q) \cdot \sum_x \min\{kp(x), q(x)\}, $$

where

$$ c_k(p, q) = \frac{1 - (1 - \beta_{p,q}(k))^k}{k\beta_{p,q}(k)} \in [1 - (1 - 1/k)^k, 1). $$

The statement holds since $f(x) = \frac{1 - (1 - x)^k}{kx}$ in monotonically decreasing when $x ∈ (0, 1/k]$ and $f(1/k) = 1 - (1 - 1/k)^k$, $\lim_{x → 0+} f(x) = 1$. Moreover, $∀ x ≥ 0$, $kx ≥ 1 - (1 - x)^k$. Hence we have

$$ \begin{aligned}
\alpha(\pi_{\rho^*}^{\mathrm{K\text{-}SEQ}}) &\ge (1 - (1 - 1/k)^k) \cdot \sum_x \min\{kp(x), q(x)\} \\
&\ge (1 - (1 - 1/k)^k) \sum_x \min\{1 - (1 - p(x))^k, q(x)\} \tag{11} \\
&\ge (1 - (1 - 1/k)^k) \alpha_k(p, q), \tag{12}
\end{aligned} $$

where the last inequality is due to the upper bound in Lemma 3 with $Ω_0 = Ω$.

### C.2 Proof of Theorem 2

We prove the theorem via induction. When $L = 1$, $τ ∈ \{1, 2\}$. Let $k = |S|$. Since for the first step, $f_π$ in Algorithm 3 is a valid transport plan from $M_s(· | x^t)^{\otimes k}$ to $M_b(· | x^t)$. We have $Y_1 ∼ M_b(· | x^t)$, which completes the proof when $τ = 1$. When $τ = 2$, we have $Y_2 ∼ M_b(· | x^t, Y_1)$ as stated in Step 5 of Algorithm 3. Hence the statement holds.

Suppose the theorem holds for $L = ℓ ≥ 1$, we next prove that it holds for $L = ℓ + 1$. Let $Y_{x^t}^τ$ be the output sequence given context _x_<sup>_t_</sup>. When $τ = 1$, since for the first step, $f_π$ in Algorithm 3 is a valid transport plan from $M_s(· | x^t)^{\otimes k}$ to $M_b(· | x^t)$, we have $Y_1 ∼ M_b(· | x^t)$. When $τ > 1$, $S_{\mathrm{next}} ≠ ∅$ and by the assumption in Eq. (8), $S_{\mathrm{next}}$ contains $k' = |S_{\mathrm{next}}|$ drafts from $M_s(· | (x^t, Y_1))$ with length $ℓ$. Let $Y_{x^t, Y_1}^{τ'}$ be the output sequence given context $(x^t, Y_1)$, by the induction assumption, we have for any $τ_0 ∈ [1, ℓ + 1]$, and any $τ_0$-length, sequence $o^{τ_0} = (o(1), …, o(τ_0)) ∈ Ω^{τ_0}$, we have

$$ \Pr\left(Y_{x^t, Y_1}^{\tau'} = o^{\tau_0} \middle| \tau' = \tau_0\right) = \prod_{i=1}^{\tau_0} M_b(o(i) \mid x^t, Y_1, o^{i-1}). $$

Note that in this case $τ = τ' + 1$, and for any $(τ_0 + 1)$-length sequence $o^{τ_0+1} = (o(1), …, o(τ_0), o(τ_0 + 1)) ∈ Ω^{τ_0+1}$, we have

$$ \begin{aligned}
\Pr\left(Y_{x^t}^\tau = o^{\tau_0+1} \middle| \tau = \tau_0 + 1\right) &= \Pr(Y_1 = o_1) \cdot \Pr\left(Y_{x^t, o_1}^{\tau'} = o^{\tau_0} \middle| \tau' = \tau_0\right) \\
&= M_b(o(1) \mid x^t) \cdot \prod_{i=1}^{\tau_0} M_b(o(i + 1) \mid x^t, o^i) \\
&= \prod_{i=1}^{\tau_0+1} M_b(o(i) \mid x^t, o^{i-1}).
\end{aligned} $$

Combining the two cases, we complete the proof.

## D Candidate set construction via a prefix-tree

As discussed in Section 1, the size of the draft set $S$ is constrained by the number of parallel computations that can be supported in the hardware. Hence it is important to design the draft set carefully to allow for a longer sequence of accepted candidate sets. In addition to the *i.i.d.* draft set selection approach listed in Section 7, we present an algorithm that samples a draft set that forms the leaves of a prefix tree. Given a draft set size $K$, the algorithm can be specified by a sequence of parameter $(k_1, k_2, …, k_L)$ satisfying $\prod_{i=1}^L k_i = K$.

The algorithm starts with a root node with sequence $x^{1:t}$ and forms a prefix tree of depth $L$. At depth $i ∈ [1 : L - 1]$, each node is expanded by a factor of $k_{i+1}$ and each of its children will contain a sequence that satisfies: (1) Its prefix agrees with the sequence in the parent node; (2) The next token is sampled from the conditional probability given the prefix in small model. These child nodes will be at depth $i + 1$ and the process goes until it hits depth $L$. We give a detailed description of the algorithm in Algorithm 4.

**Algorithm 4** Draft set selection via prefix-tree.

**Input:** Input sequence _x_<sup>_t_</sup>; expansion factors at each level: $(k_1, k_2, …, k_L)$.

1. $S_0 = \{x^t\}$.
2. **for** $i = 0, 1, 2, …, L - 1$ **do**
3. &nbsp;&nbsp;&nbsp;&nbsp;$S_{i+1} = ∅$.
4. &nbsp;&nbsp;&nbsp;&nbsp;**for** all $\text{seq} ∈ S_i$ **do**
5. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;Sample $k_{i+1}$ *i.i.d.* tokens $X_1, X_2, …, X_{k_{i+1}}$ from $M_b(· | \text{seq})$.
6. &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;$S_{i+1} = S_{i+1} ∪ \{(\text{seq}, X_i), i = 1, 2, … k_{i+1}\}$.
7. &nbsp;&nbsp;&nbsp;&nbsp;**end for**
8. **end for**
9. **Return** $S_L$.

## E Additional experiments

In this section, we perform a detailed investigation of different factors that affect the speed of *SpecTr* with smaller transformer models. We train decoder-only transformer models on the LM1B dataset based on the example provided in the FLAX library [15]. For the draft model, we use transformer models with $2M$, $6M$ and $20M$ parameters, and for the large model we use a $97M$ parameter transformer model.

We first provide a verification of the computational model introduced in Section 1 by reporting the latencies of using the large model to compute the probabilistic distributions with parallelization over time and batch axes. As shown in Table 2, the latency stays roughly constant in these setting.

Similar to Table 2, we report relative latency when parallelizing across the time and batch axes using the small $6M$ draft model in Table 3. In Table 3, the reported relative latencies are relative to the large $97M$ model to get a sense of the relative cost of sampling multiple drafts with the small model compared to the large model.

Table 2: Average latency with parallelization along the time axis and batch axis. We report average latency with standard deviation over 1,000 runs using a $97M$ transformer relative to length = 4 and batch = 1 on GPU.

| Relative latency | batch = 1 | batch = 2 | batch = 4 | batch = 8 |
|---|---|---|---|---|
| length = 4 | 1.00 ± 0.16 | 1.01 ± 0.15 | 1.06 ± 0.10 | 1.10 ± 0.16 |
| length = 8 | 1.01 ± 0.18 | 1.09 ± 0.25 | 1.10 ± 0.09 | 1.42 ± 0.4 |

Table 3: Average latency with parallelization along the time axis and batch axis. We report average latency with standard deviation over 1,000 runs using a $6M$ transformer relative to the $97M$ transformer with length = 4 and batch = 1 on GPU.

| Relative latency | batch = 1 | batch = 2 | batch = 4 | batch = 8 |
|---|---|---|---|---|
| length = 4 | 0.18 ± 0.02 | 0.19 ± 0.04 | 0.18 ± 0.09 | 0.20 ± 0.13 |
| length = 8 | 0.17 ± 0.04 | 0.19 ± 0.05 | 0.16 ± 0.02 | 0.18 ± 0.04 |

To see how the size of size of the draft model will affect the block efficiency, we also include results for varying draft model sizes with the same $97M$ large model for LM1B in Table 4. These draft models were produced by either halving ($2M$) or doubling ($20M$) the original $6M$ draft model’s number of layers, embedding dimension, MLP dimension, and number of attention heads. As expected, the larger draft models improve all speculative methods’ block efficiency with SpecTr maintaining the best performance across all draft model sizes.

Table 4: Experimental results on the LM1B dataset with varying draft model sizes and the $97M$ transformer as the large model. All results are over 1000 test prompts averaged over three different random seeds and sampling temperature of 1.0 for both the draft and large models.

| Draft model | Algorithm | $K$ | $L$ | Block efficiency |
|---|---|---|---|---|
| $2M$ Transformer | Baseline | - | - | 1.00 |
| | Speculative | 1 | 4 | 1.86 ± 0.02 |
| | *SpecTr* | 2 | 4 | 2.07 ± 0.01 |
| | *SpecTr* | 4 | 4 | 2.32 ± 0.00 |
| | *SpecTr* | 8 | 4 | **2.56 ± 0.01** |
| | Speculative | 1 | 8 | 1.91 ± 0.01 |
| | *SpecTr* | 2 | 8 | 2.15 ± 0.01 |
| | *SpecTr* | 4 | 8 | 2.41 ± 0.00 |
| | *SpecTr* | 8 | 8 | **2.68 ± 0.01** |
| $6M$ Transformer | Baseline | - | - | 1.00 |
| | Speculative | 1 | 4 | 2.21 ± 0.01 |
| | *SpecTr* | 2 | 4 | 2.43 ± 0.01 |
| | *SpecTr* | 4 | 4 | 2.74 ± 0.01 |
| | *SpecTr* | 8 | 4 | **2.99 ± 0.02** |
| | Speculative | 1 | 8 | 2.33 ± 0.01 |
| | *SpecTr* | 2 | 8 | 2.61 ± 0.02 |
| | *SpecTr* | 4 | 8 | 2.96 ± 0.03 |
| | *SpecTr* | 8 | 8 | **3.27 ± 0.02** |
| $20M$ Transformer | Baseline | - | - | 1.00 |
| | Speculative | 1 | 4 | 2.71 ± 0.01 |
| | *SpecTr* | 2 | 4 | 2.96 ± 0.00 |
| | *SpecTr* | 4 | 4 | 3.28 ± 0.02 |
| | *SpecTr* | 8 | 4 | **3.49 ± 0.03** |
| | Speculative | 1 | 8 | 3.12 ± 0.02 |
| | *SpecTr* | 2 | 8 | 3.48 ± 0.04 |
| | *SpecTr* | 4 | 8 | 3.85 ± 0.05 |
| | *SpecTr* | 8 | 8 | **4.15 ± 0.04** |
