# Total Variation Distance Estimation in Autoregressive Models

> **Paper metadata**
>
> - **Authors:** Eric Price, Kevin Tian, Zhiyang Xun, Yusong Zhu
> - **Venue/status:** Preliminary version accepted at NeurIPS 2026
> - **Published:** arXiv 2026-07-21; revision 2026-11-10
> - **Identifier:** arXiv:2607.19510v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2607.19510v2)
> - **Ingest source:** `README/Papers/pdfs/total-variation-distance-estimation-in-autoregressive-models.pdf` ([PDF](https://arxiv.org/pdf/2607.19510))
> - **Source SHA-256:** `fea1e75133187a1ee76f9ae5b1498712331937246d7ac9811e10d2353aa9ed95`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [When Is a Draft Accepted? A Theory of Acceptance in Speculative Decoding](./when-is-a-draft-accepted-a-theory-of-acceptance-in-speculative-decoding.md) — Distinguish proof of a sampling law from a numerical test of an implementation.
- [Testing Processor Contracts in Speculative Decoding Engines](./testing-processor-contracts-in-speculative-decoding-engines.md) — Distinguish proof of a sampling law from a numerical test of an implementation.
- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)

---

Total Variation Distance Estimation in Autoregressive Models

Eric Price<sup>∗</sup> Kevin Tian<sup>†</sup> Zhiyang Xun<sup>‡</sup> Yusong Zhu<sup>§</sup>

> ∗University of Texas at Austin, `ecprice@cs.utexas.edu`.
>
> †University of Texas at Austin, `kjtian@cs.utexas.edu`.
>
> ‡University of Texas at Austin, `zxun@cs.utexas.edu`.
>
> §University of Texas at Austin, `zhuys@utexas.edu`.
>
> Authors are listed in alphabetical order.
>
> A preliminary version of this paper was accepted to NeurIPS 2026.

## Abstract

Modern LLM deployments use a number of implementation choices and inference optimizations (e.g., batching, custom kernels, quantization) on top of fixed weights, so two engines serving "the same model" can produce meaningfully different distributions. We study the problem of estimating the total variation (TV) distance between two length-$n$ autoregressive distributions to additive error $\varepsilon$, under three access models:

- Under *sample* access, we use $\tilde{O}(\frac{n^2 K}{\varepsilon^2})$ queries, where $K$ is the maximum support of the next-token distribution. This improves upon the $\tilde{O}(\frac{n^3 m}{\varepsilon^5})$-query estimator of [MKP25], where $m \ge K$ is the total size of the token alphabet.
- Under *logit* access, we use $O(\frac{n}{\varepsilon^2})$ queries, and this is tight.
- Under *noisy logit* access, we can smoothly interpolate between the above two guarantees: if probability values are given to $\sigma$ relative error, we use $\tilde{O}(\frac{n+n^2\sigma^2}{\varepsilon^2})$ queries.

We complement our theoretical results with an empirical evaluation of our algorithms, for example measuring the distance between `sglang` and `vllm` serving identical weights. Our experiments highlight the robustness and practicality of estimating the total variation distance, which remains estimable where the KL divergence is infinite. Our code is available at `https://github.com/XunZhiyang/llm-tv-estimation`.

## 1 Introduction

While the behavior of a large language model (LLM) is often idealized as being determined by its model weights, in practice a wide variety of choices — GPUs, batching, kernels, and low-level numerical effects — can noticeably change its output behavior [HT25]. Other inference-time optimizations, e.g., weight quantization [FAHA22, LTT<sup>+</sup>24], KV quantization [LYJ<sup>+</sup>24, HKM<sup>+</sup>24], and lossy speculative decoding methods [ZLR<sup>+</sup>24, LWZZ24], deliberately introduce approximation errors in exchange for greater efficiency. Other times, it has been documented that model providers simply serve with bugs [CTLI25]. More broadly, different providers of the same open-weight models can exhibit significant differences in latency, throughput, cost, and performance [Art26, Cla25].

These considerations motivate the problem of eliciting differences between two LLMs. We approach this issue from the perspective of *distribution testing*: under an appropriate notion of API access to two distributions $\mu, \pi$ over $\Sigma^n$, representing LLMs generating length-$n$ sequences over a token alphabet $\Sigma$, can we estimate the distance between $\mu, \pi$? From a practical perspective, such an estimator could then be used by a user for comparing model providers (how close is the cheap provider to the expensive one?), and conversely, a model provider can use the estimator to test how well a candidate more-efficient inference stack matches their old stack.

In this paper, to evaluate such distributional changes, we focus on measuring the *total variation (TV) distance* between two LLMs. The TV distance, whose definition is recalled in (2), is a convenient and interpretable statistical distance. For example, bounding the TV distance also directly implies bounds on the change to any distinguishing test, e.g., the loss on a fixed evaluation metric.

Prior work on evaluating distributional changes in LLMs [Fir24, DKKR24] often measure the KL divergence, whose definition is also recalled in (2). From a practical standpoint, this has several disadvantages. The KL divergence between distributions is unbounded when their supports are disjoint, so it is not possible to estimate in general to $\varepsilon$ precision from finite samples, as this would require support recovery. Smoothed approximations to the KL can be used by e.g., introducing pseudocounts, but these strategies do not have a uniform approximation guarantee and require hyperparameter selection. In contrast, the TV distance is bounded in $[0, 1]$, and therefore it inherits an interpretable scale. Moreover, the TV distance is robust to small implementation differences, such as restricting next-token distributions to their top-$k$ elements for $k = 20$ vs. $k = 30$, or censoring swear words. Such differences alter the support and thus cause KL to diverge. Measuring KL has thus far remained the practitioner default largely because of the chain rule: the sequence-level KL divergence is the sum of the expected per-token KL divergences, so per-step logit comparisons give unbiased estimators. TV has no such decomposition, which is the technical obstacle this paper addresses. For further discussion on the impact of the choice of distance metric, see Appendix A.

### 1.1 Our results

We describe results under three models of accessing LLMs: sample access, logit access, and noisy distribution access. These are formalized in Definitions 1, 2, and 3, but we informally describe them here. Throughout, we fix two distributions $\pi, \mu$ over $\Sigma^n$ whose TV distance we want to estimate, and we define $m := |\Sigma|$. We also let $K \in [m]$ denote the maximum support size of any next-token distribution $\pi(x_i \mid x_{<i})$ or $\mu(x_i \mid x_{<i})$, where $x_{<i} \in \Sigma^{i-1}$ is a specified prefix. As one motivation, LLM APIs typically support specifying a $k \in \mathbb{N}^+$ and sampling from the top-$k$ tokens. Due to nondeterminism in which tokens reach the threshold, the total support size $K$ is somewhat larger than $k$, but we find it to be well below $2k$ in practice (Figure 7 in Appendix B.4).

**Sample access.** The simplest and most general access model we consider is *sample access*: we can query any prefix $x_{<i}$ and get a sample from the next-token distribution $\pi(x_i \mid x_{<i})$. This oracle is explicitly studied by [AFL24, MKP25], and has an intellectual history in the recent theoretical computer science literature on conditional property testing [CFGM13, ACK14, CRS15, BC18].

**Theorem 1** (Informal, cf. Corollary 1, Corollary 2). *There is an algorithm that estimates $TV(π, μ)$ up to error $ε$ with probability $≥ (9/10)$, using $O(\frac{n^2 K}{ε^2} · \log^2((1/ε)))$ queries to prefix sampling oracles to both $π$ and $μ$. Moreover, any algorithm achieving the same guarantee requires $Ω(\frac{nK}{ε^2 \log K})$ queries.*

The most directly-related result to our upper bound in Theorem 1 is by [MKP25], whose Theorem 1 uses $O(\frac{n^3 m}{\varepsilon^5})$ prefix sampling oracle queries. Theorem 1 is better in terms of sequence length $n$, accuracy $\varepsilon$, and it saves an $\frac{m}{K}$ factor when the support is sparse.<sup>1</sup> This $\frac{m}{K}$ factor can be quite large: for reference, Qwen has $m=151,643$ tokens and recommends sampling with $k = 20$ [Qwe26].

> <sup>1</sup>Depending on $m$ rather than $K$ appears inherent to the [MKP25] strategy, which involved "taming" distributions by padding with a $\frac{1}{m}$-scaled uniform distribution (see discussion after their Theorem 4.8).

<!-- figure 1 -->

Figure 1: **Inference engines as noisy logit oracles.** A served model is treated as a per-token log-probability oracle: querying a fixed prefix repeatedly, we measure the relative standard deviation $\sigma$ of the returned probabilities ($\sigma^2$ is the relative-variance parameter of Definition 3; five Qwen models, bf16, top-$k = 20$; calibration in Appendix B.3). (a) $\sigma$ by attention backend under two batching conditions: *isolated* (the query alone in a fixed batch; solid) and *served* (the query batched with other, varying requests, as in production; full bar height). cuDNN is noisy even in isolation; FlashAttention-2 and math are deterministic in isolation and acquire noise only when served. (b) The distribution of single-call log-probability deviations. (c) $\sigma^2$ against the API top-$k$ truncation: $\sigma^2 \ll K$ throughout, so the noisy-logit bound $(n+n^2\sigma^2)/\varepsilon^2$ of Theorem 3 is far below the sampling bound $n^2K/\varepsilon^2$ of Theorem 1.

**Logit queries.** Beyond providing sample access, many LLM APIs also return the logits: we can query any prefix $x_{<i}$ and see the full vector $\pi(x_i \mid x_{<i})$. This is much more powerful — for instance, it lets us compute $\pi(x)$ with $n$ queries — leading to a better sample complexity.

**Theorem 2** (Informal, cf. Theorems 4, 5). *There is an algorithm that estimates $\mathrm{TV}(\pi, \mu)$ up to error $\varepsilon$ with probability $\ge \frac{9}{10}$, using $O(\frac{n}{\varepsilon^2})$ queries to prefix logit oracles to both $\pi$ and $\mu$. Moreover, this oracle query complexity is tight up to constant factors for any algorithm.*

To our knowledge, we are the first paper to formalize the corresponding TV distance estimation problem under logit access. As discussed, the logit variant of the problem is natural in practical settings where the entire next-token sampling distribution can be queried, and Theorem 5 provides matching upper and lower bounds for its query complexity.

Our upper bound is proven using a simple observation: $O(n)$ queries to prefix logits allows exact computation of a likelihood-ratio $\frac{\pi(x)}{\mu(x)}$, for any sequence $x \in \Sigma^n$. This allows us to repurpose a TV estimator from [CR14], which uses $O(\frac{1}{\varepsilon^2})$ likelihood-ratio queries. We complement this algorithm with a matching distribution over hard instances $\pi$ and $\mu$, indexed by a hidden parameter $p \in [0, 1]$. For this construction, we reduce estimating $\mathrm{TV}(\pi, \mu)$ to learning $p$ up to additive error $\varepsilon$. By carefully defining the hard instance, we show that $\approx n$ prefix logit oracle queries are needed to simulate one toss $\sim \mathrm{Bern}(p)$, at which point $\approx \frac{1}{\varepsilon^2}$ tosses are necessary.

**Noisy logits.** Unfortunately, while LLM APIs do return logits, those logits are often not reliable. The issues (batching, kernels, precision) that motivate this paper by making LLM implementations unreliable can also make the computation of logits non-deterministic. Figure 1 measures this noise across five models and three attention backends.

To model this, for any given prefix $x_{<i}$ we can no longer query the vector $p := \pi(x_i \mid x_{<i})$ directly.

Figure 2: **Denoising separates true distance from oracle noise.** (a) Per-token log-probability differences against a fixed reference (cuDNN, served): the oracle against itself and auto (SDPA's automatic backend selection) against cuDNN yield the same zero-centered spike, while pairs that genuinely differ (a changed batching condition; FlashAttention-2; math) yield broadened distributions. (b) The same pairs under the TV estimator: as the repetition count $r$ grows, $\mathrm{TV}(\text{auto}, \text{cuDNN})$ decays along the *self-noise floor* (the estimated TV between an oracle and an independent copy of itself), whereas $\mathrm{TV}(\text{math}, \text{FlashAttention-2})$ stabilizes.

Instead, we suppose that we can sample from an unbiased estimator with bounded relative variance; that is, we can sample a random vector $\hat{p}$ such that $\mathbb{E}[\hat{p}] = p$ and

$$\mathbb{E}_{a \sim p}\mathrm{Var}\left(\frac{\hat{p}_a}{p_a}\right) \le \sigma^2. \tag{1}$$

This is implied, for instance, by estimating the final logits (before the softmax) to additive $\Theta(\sigma^2)$-variance Gaussian noise, see Lemma 5.

We believe this to be a fairly reasonable model. The challenge and non-determinism in sampling from an LLM comes from computing the logits, not in taking the final softmax, and whatever process produces the logits and corresponding $\hat{p}$, the average of $\hat{p}$ really will be the true $p$ — unbiasedness is thus a matter of definition rather than an empirical assumption, and what the experiments document is the noise itself. The main caveat is that we need independence across samples.

Figure 2 previews the estimator developed in this paper under this noise model. The two backend pairs in the figure produce per-token deviations of nearly identical width and cannot be separated by single queries. Averaging over repeated queries separates them: the estimated TV between auto and cuDNN decreases with the repetition count until it reaches the self-noise floor, identifying the two backends as serving the same distribution (auto dispatches to the cuDNN kernel), while the estimated TV between math and FlashAttention-2 converges to a positive value that further repetition does not reduce.

The "noisy prefix distribution model" (1) (see also Definition 3) *smoothly interpolates* between the previous models (Lemma 4). If $\sigma = 0$, it is precisely the logit query model. With just sample access, we can consider the sample $a \sim p$ as an unbiased one-hot distribution $e_a$, with relative variance

$$\sigma^2 := \sum_{a \in \mathrm{supp}(p)} \frac{1}{p_a}\mathrm{Var}[p_a] = \sum_{a \in \mathrm{supp}(p)} (1 - p_a) = |\mathrm{supp}(p)| - 1 < K.$$

Our last main result gives an efficient query complexity bound under noisy logit access.

**Theorem 3** (Informal, cf. Theorems 6, 7). *There is an algorithm that estimates $\mathrm{TV}(\pi, \mu)$ up to error $\varepsilon$ with probability $\ge \frac{9}{10}$, using $O(\frac{n+n^2\sigma^2}{\varepsilon^2}\log^2(\frac{1}{\varepsilon}))$ queries to noisy prefix distribution oracles for both $\pi$ and $\mu$. Moreover, any algorithm achieving the same guarantee requires $\Omega(n \cdot \frac{1 \vee \sigma^2}{\varepsilon^2 \log K})$ queries.*

Theorem 3 precisely recovers Theorem 1, and it recovers Theorem 2 up to $\log^2 \frac{1}{\varepsilon}$.

To prove Theorem 3, we first consider an alternative representation of the TV distance (cf. (6) in Lemma 1), which allows us to avoid the "distribution taming" step caused by the unbounded estimators used by the [MKP25] algorithm. As we discuss in Section 4.2, this simple change already improves the query complexity of [MKP25] to $\approx \frac{n^2 K}{\varepsilon^4}$. To achieve our tightest result in Section 4.3, we use a variance reduction scheme patterned off of multilevel Monte Carlo (MLMC) estimation, a classical technique in statistics [Hei01, Gil15]. Our approach is particularly inspired by an MLMC scheme from [Gil08], which trades off cheaper query complexities with larger variances at different levels of estimation, using a telescoping sum.

Our lower bound is based on a rare-escape embedding of a hard instance for finite-domain TV estimation. Specifically, we embed a hard pair $(P, Q)$ into autoregressive distributions $\pi_P, \mu_Q$ that usually emit deterministic stay tokens, but with probability $\Theta(\frac{1}{n})$ escape and reveal one draw from $P$ or $Q$. This preserves TV distance up to constants, while making each prefix query contain only a $\Theta(\frac{1}{n})$ fraction of the effective information about the underlying finite-domain instance. Since noisy prefix queries to the embedded processes can be simulated from i.i.d. samples of $P, Q$, classical finite-domain lower bound given by [JHW18] implies that the dependence on support size or noise is unavoidable in our setting. The remaining main gap is therefore in the sequence-length dependence: our lower and upper bounds differ by one additional factor of $n$.

We summarize our theoretical results in Table 1, which illustrates the tradeoff between Theorems 1 and 2 that is interpolated in Theorem 3: the stronger logit query model improves the query complexity by a factor of $n$ and eliminates the dependence on $K$. An intriguing question which we leave open for future work is whether this separation is inherent, i.e., if superlinear-in-$n$ lower bounds or subquadratic-in-$n$ upper bounds can be proven for the prefix sampling oracle access model.

**Experiments.** Beyond the oracle characterization of Figures 1 and 2, Section 5 presents a case study of independent interest: the TV distance between two production inference engines, `vllm` and `sglang`, serving identical `Qwen3-0.6B` weights, including how the estimate depends on the serving configuration, and a validation of the multilevel schedule of Algorithm 3 on real noisy oracles. Appendix B collects the supporting material: a synthetic validation with known ground truth (Appendix B.2), the calibration of $\sigma$ (Appendix B.3), the construction of a faithful scoring oracle and the bias of standard sequence-scoring APIs (Appendix B.5), and the dependence of the measured distance on the top-$k$ truncation and on the prompt (Appendices B.9 and B.10), as well as an empirical account of the cost of sample-only access (Appendix B.11).

### 1.2 Related work

**TV estimation under conditional access.** TV estimation is a quantitative analogue of distribution testing: an additive estimator immediately yields tolerant and non-tolerant testers by thresholding. With i.i.d. samples, even non-tolerant identity testing over {0, 1}<sup>n</sup> requires Ω(2<sup>n/2</sup>) samples [CDVV14, VV17], which motivates stronger sampling interfaces. Conditional sampling oracles have been extensively studied in theoretical computer science (TCS), from full conditioning on arbitrary events [CFGM13] to more restricted oracles such as pair [ACK14], interval [CRS15, Nar20], subcube [BC18, CCK<sup>+</sup>21, CCR<sup>+</sup>25], and prefix [BCP<sup>+</sup>24, AFL24] oracles. Subcube and prefix models are closest to the autoregressive sampling setting. However, most prior work focuses on non-tolerant testing rather than distance estimation; see [Can20] for a broader survey.

| **Oracle** | **Prior upper** | **Our upper** | **Prior lower** | **Our lower** |
|---|---|---|---|---|
| Sampling | $\frac{n^3 m}{\varepsilon^5}$ [MKP25] | $\frac{n^2 K}{\varepsilon^2}$ | $\frac{n}{\log n}$ [CDKS20] | $\frac{nK}{\varepsilon^2}$ |
| Logit | – | $\frac{n}{\varepsilon^2}$ | – | $\frac{n}{\varepsilon^2}$ |
| Noisy logit | – | $\frac{n+n^2\sigma^2}{\varepsilon^2}$ | $\frac{n}{\log n}$ [CDKS20] | $\frac{n+n\sigma^2}{\varepsilon^2}$ |

Table 1: Prefix query complexity bounds for TV estimation over $\Sigma^n$ with logarithmic factors omitted. Here $m := |\Sigma|$, and $K \le m$ is the maximum support size of any next-token distribution.

The closest theoretical works to ours study TV estimation under prefix sampler access. On the upper-bound side, [MKP25, BCP<sup>+</sup>24, Ada25] consider essentially the same sampler oracle as ours. [MKP25] show that O(n<sup>3</sup> m/ε<sup>5</sup>) queries suffice, while [BCP<sup>+</sup>24] improve the bound to O(n<sup>2</sup> m/ε<sup>4</sup>) when one of $π, μ$ is known. Using a different approach, [Ada25] obtain an O(n<sup>2</sup>/ε<sup>4</sup>) bound, but only for $m = 2$. On the lower-bound side, [CDKS20] prove an $Ω(n/\log n)$ lower bound for non-tolerant testing, which also implies hardness for TV estimation. In addition, [Ada25] prove an Ω(n<sup>2</sup>/ε<sup>2</sup>) lower bound for elementwise probability mass estimation. Although this does not rule out an o(n<sup>2</sup>) TV estimator, it suggests that sharper bounds may require new techniques. A separate line of work studies TV estimation with numerical probability access: [CR14, BGMV20] assume direct queries to $P(x)$ and $Q(x)$ and show that Θ(1/ε<sup>2</sup>) queries are necessary and sufficient. Their algorithms can be adapted to our prefix-logit setting, yielding an O(n/ε<sup>2</sup>)-query algorithm, but their lower bounds do not apply because their hard instances do not capture prefix structures.

**Auditing distribution shifts in LLMs.** Auditing whether an LLM API serves the model it claims to provide has become a central question in trustworthy model deployment. Some works approach this problem through downstream task performance [EGD<sup>+</sup>24, CZZ24]. However, task accuracy is only an indirect proxy for model substitution: two models may achieve similar correctness while inducing substantially different output distributions, leading to changes in token usage, response style, or generation quality. A more direct approach is therefore to audit the model-induced output distribution itself, where the core question becomes whether, and by how much, the served distribution differs from the claimed one. Several recent works take this distributional perspective. [GLG24] proposes a model-equality test, corresponding to non-tolerant testing in TCS, and uses MMD as the test statistic. While empirically promising, this approach lacks theoretical guarantees and was later found to be less effective under subtle substitutions, such as lower-precision inference or partial-time model replacement [CSZS25]. [ZYQ<sup>+</sup>25] strengthens detection via rank-based nonparametric tests, but its complexity and significance analyses rely on assumptions on the log-ranks of model outputs. [AHSL24] reported changes in LLM output distributions when varying setups such as prompt formulation and sampling temperature but did not provide explicit finite-sample error bounds for their estimators. Finally, [AVC25] proposes an algorithm for estimating KL divergence between LLMs, but its analysis assumes bounded estimator variance, which can be very large or even infinite.

## 2 Preliminaries

In this section, we introduce preliminaries used throughout the paper. Section 2.1 fixes notation; Section 2.2 defines the oracles used to describe autoregressive models; and Section 2.3 collects basic properties of TV distance used in our analysis.

### 2.1 Notation

**Probability.** For a state space $Ω$, we let $\mathcal{P}(Ω)$ denote all probability measures over $Ω$. For an event $E \subseteq Ω$, we let $\mathrm{I}(E)$ denote the corresponding 0-1 indicator random variable, and $μ(E)$ denote the probability of the event. We let $\mathbb{E}[·]$ and $\mathrm{Var}[·]$ denote the expectation and variance. We frequently use the following distances (and divergences) between two distributions $μ, π ∈ \mathcal{P}(Ω)$, where $dω$ denotes a counting measure if $Ω$ is discrete:

$$\begin{aligned}
\mathrm{TV}(\mu, \pi) &:= \frac{1}{2}\int_\Omega |\mu(\omega) - \pi(\omega)|\,d\omega = \sup_{E \subseteq \Omega}\big(\mu(E) - \pi(E)\big),\\
\mathrm{KL}(\mu \| \pi) &:= \int_\Omega \log\left(\frac{d\mu}{d\pi}(\omega)\right)\mu(\omega)\,d\omega,\\
\chi^2(\mu \| \pi) &:= \int_\Omega \left(\left(\frac{\mu(\omega)}{\pi(\omega)}\right)^2 - 1\right)\pi(\omega)\,d\omega.
\end{aligned} \tag{2}$$

**Autoregressive models.** Throughout, we let $\Sigma$ be a finite alphabet with $m := |\Sigma|$, and let $\Sigma^n$ denote the space of length-$n$ sequences. In an LLM setting, $\Sigma$ represents a tokenizer vocabulary, and $n$ is a sequence length. When comparing two distributions $\pi$ and $\mu$, we reserve use of the letter $K \in [m]$ to denote the maximum support size of any (prefix-conditional) next-token distribution, i.e., $\pi(X_{i+1} = \cdot \mid X_1, \ldots, X_i)$ or $\mu(X_{i+1} = \cdot \mid X_1, \ldots, X_i)$. Next-token distributions in $\mathcal{P}(\Sigma)$ are typically implicitly specified as $\mathrm{softmax}(\ell)$ for logits $\ell \in \mathbb{R}^m$, where $\mathrm{softmax}(\ell) \propto \exp(\ell)$.

Finally we introduce some notation for manipulating sequences. For x ∈ Σ<sup>n</sup> and $0 ≤ i ≤ n$, we write $x_{1:i} = (x_1, …, x_i)$, with $x_{1:0} = ∅$. For $π ∈ \mathcal{P}(Σ^n)$, let $π_{1:i}$ denote the marginal distribution of $X_{1:i}$. We also use $π_{x_{1:i}}(a)$ as shorthand for the next-token distribution $π(X_{i+1} = a ∣ X_{1:i} = x_{1:i})$. For sequences s ∈ Σ<sup>m</sup> and s' ∈ Σ<sup>n</sup>, let s ⊕ s' ∈ Σ<sup>m+n</sup> denote their concatenation. When the domain is clear, we use $e_a$ to denote the a<sup>th</sup> basis vector; typically, this is used when $a ∈ Σ$ so that $e_a ∈ \mathcal{P}(Σ)$.

### 2.2 Oracle definitions

We introduce three oracle models for autoregressive distributions, corresponding to different levels of access to an autoregressive model. The strongest model is exact prefix logit access. This corresponds to a white-box setting: one can run the model forward pass at a given prefix and read off the next-token log-probabilities, as if the model weights and inference procedure were directly available.

**Definition 1** (Prefix logit oracle). *Let $\pi \in \mathcal{P}(\Sigma^n)$. For any prefix $x_{1:i} \in \Sigma^i$ with $0 \le i < n$, the prefix logit oracle returns the vector of next-token log-probabilities*<sup>2</sup>

$$\mathcal{O}^{\pi}_{\mathrm{logit}}(x_{1:i}) := \left(\log \pi(X_{i+1} = a \mid X_{1:i} = x_{1:i})\right)_{a \in \Sigma}. \tag{3}$$

> <sup>2</sup>If $\pi(X_{1:i} = x_{1:i}) = 0$, the conditional distribution is undefined; in this case, one may define the oracle to return a distinguished symbol $\perp$. Throughout the paper, unless explicitly specified, our analysis will not invoke it.

We also use the notation

$$\mathcal{O}^{\pi}_{\mathrm{logit}}(x_{1:i}, a) := \log \pi(X_{i+1} = a \mid X_{1:i} = x_{1:i}), \quad a \in \Sigma. \tag{4}$$

It is clear that one query to the vector oracle (3) simulates one scalar oracle query (4) at no additional cost. In the reverse direction, a scalar oracle simulates the full vector oracle using $m$ scalar queries. We ignore this alphabet-size distinction in our main complexity statements under prefix logit oracle access. This convention is natural for LLMs, where a single forward pass produces all logits simultaneously, and log-probabilities differ from logits only by a softmax normalization.

The second model is prefix sampling access. This model is a special case of the more general conditional sampling oracle model that has received substantial attention in the theoretical computer science literature [CFGM13, ACK14, CRS15, BC18]. Under this model, the algorithm cannot directly inspect the model logits, but it can request a token sampled from the model's next-token conditional distribution. This is also a natural abstraction for closed-source or commercial language models that do not allow explicit access under Definition 1.

**Definition 2** (Prefix sampler oracle). *Let $π ∈ \mathcal{P}(Σ^n)$. For any prefix $x_{1:i} ∈ Σ^i$ with $0 ≤ i < n$, the prefix sampler oracle returns*

$$\mathcal{O}^{\pi}_{\mathrm{samp}}(x_{1:i}) \sim \pi(\cdot \mid X_{1:i} = x_{1:i}).$$

Finally, we introduce a noisy prefix logit oracle in Definition 3. This is the most general oracle considered in this paper, subsuming both exact prefix logit queries and prefix sampling queries as special cases. The oracle returns an unbiased random sketch of the next-token distribution, with a noise level parameterized by relative variance. Beyond being a convenient parameterization for analysis, this model captures self-inconsistency in LLM inference, where inference-time randomness can perturb the logits and induce different next-token distributions for the same prefix. We substantiate these interpretations in Section 4.1, and highlight the practical relevance of modeling query noise in Figure 2, where the estimated distance between an autoregressive model and itself is positive until the query noise is averaged away.

**Definition 3** (Noisy prefix distribution oracle). *Let $\pi \in \mathcal{P}(\Sigma^n)$. For any prefix $x_{1:i} \in \Sigma^i$ with $0 \le i < n$, the noisy prefix distribution oracle with relative variance $\sigma^2$ returns an unbiased vector $\mathcal{O}^{\pi}_{\mathrm{ndist}}(x_{1:i}) \in \mathcal{P}(\Sigma)$. Writing $p_i = \pi_{x_{1:i}}$ and $\hat{p} = \mathcal{O}^{\pi}_{\mathrm{ndist}}(x_{1:i})$, the oracle satisfies $\mathbb{E}[\hat{p}] = p_i$ and*

$$\mathbb{E}_{a \sim p_i}\mathrm{Var}\left(\frac{\hat{p}_a}{p_i(a)}\right) \le \sigma^2,$$

*where $\mathbb{E}$ on the left and $\mathrm{Var}$ on the right are over the internal randomness of $\mathcal{O}_{\mathrm{ndist}}$.*

Lemma 4 proves that Definition 2 is a case of Definition 3 with $\sigma^2 \le K$. Notably, Definition 2 is the hardest case of Definition 3, so we may always assume that $\sigma^2 \in [0, K]$. This is because we can always simulate Definition 2 by querying $a \sim \mathcal{O}_{\mathrm{ndist}}(x_{1:i})$ and outputting $e_a$, because $\mathbb{E}[\mathcal{O}_{\mathrm{ndist}}(x_{1:i})] = \pi_{x_{1:i}}$. We also give broader motivation for our relative variance parameterization in Lemma 5.

We use the following unified formulation for our main distance estimation problem under all three oracle models. The distributions $\pi$ and $\mu$ are only accessed through their corresponding oracles, and the goal is to estimate their TV distance to additive accuracy $\varepsilon$.

**Problem 1** (TV estimation). *Let $π, μ ∈ \mathcal{P}(Σ^n)$. Assume access to appropriate prefix oracles for $μ$ and $π$, denoted $\mathcal{O}^{π}, \mathcal{O}^{μ}$. Given $ε, δ ∈ (0, 1)$, design an algorithm that outputs $\hat{d}$ such that*

$$\mathbb{P}\left[\left|\hat{d} - \mathrm{TV}(\mu, \pi)\right| \le \varepsilon\right] \ge 1 - \delta.$$

*The query complexity is the total number of calls to 𝒪<sup>π</sup> and 𝒪<sup>μ</sup>.*

Across our analysis, we instantiate 𝒪<sup>π</sup> and 𝒪<sup>μ</sup> with the access models in Definitions 1, 2, and 3.

### 2.3 Properties of TV distance

Here we derive some equivalent formulations of the TV distance used in our estimation algorithms. We use the notation $(x)_+ := \max(x, 0)$.

**Lemma 1** (Equivalent representations of total variation). *Let $π, μ ∈ \mathcal{P}(Σ^n)$, then $\mathrm{TV}(π, μ)$ admits the following equivalent representations:*

$$\mathrm{TV}(\pi, \mu) = \mathbb{E}_{X \sim \pi}\left[1 - \frac{\mu(X)}{\pi(X)}\right], \tag{5}$$

$$\mathrm{TV}(\pi, \mu) = \mathbb{E}_{X \sim \frac{\pi+\mu}{2}}\left[\frac{|\pi(X) - \mu(X)|}{\pi(X) + \mu(X)}\right]. \tag{6}$$

*Proof.* By definition,

$$\mathrm{TV}(\pi, \mu) = \frac{1}{2}\sum_{x \in \Sigma^n} |\mu(x) - \pi(x)| = \sum_{x \in \Sigma^n} (\pi(x) - \mu(x))_+.$$

We first prove (5) by noting that

$$\mathbb{E}_{X \sim \pi}\left[1 - \frac{\mu(X)}{\pi(X)}\right] = \sum_{x \in \mathrm{supp}(\pi)} \pi(x)\left(1 - \frac{\mu(x)}{\pi(x)}\right) = \sum_{x \in \Sigma^n} (\pi(x) - \mu(x))_+ = \mathrm{TV}(\pi, \mu).$$

A similar direct calculation yields (6):

$$\mathbb{E}_{X \sim \frac{\pi+\mu}{2}}\left[\frac{|\pi(X) - \mu(X)|}{\pi(X) + \mu(X)}\right] = \frac{1}{2}\sum_{x \in \Sigma^n} |\pi(x) - \mu(x)| = \mathrm{TV}(\pi, \mu).$$

## 3 TV Estimation via Prefix Logit Queries

In this section, we study Problem 1 under access to the prefix logit oracles $(\mathcal{O}^{\pi}_{\mathrm{logit}}, \mathcal{O}^{\mu}_{\mathrm{logit}})$. We first present our distance estimator and prove its query-complexity upper bound in Section 3.1. The key observation is that exact prefix logit access simulates an exact log-probability oracle over full trajectories: for any $x \in \Sigma^n$,

$$\ell_{\pi}(x) := \log \pi(x_{1:n}) = \sum_{i=0}^{n-1} \log \pi(x_{i+1} \mid x_{1:i}), \tag{7}$$

and a similar expression holds for $\mu$. Hence, density evaluations for $\pi$ or $\mu$ cost $n$ prefix logit oracle queries. We adapt the likelihood-ratio estimator of [CR14], which is a bounded, unbiased estimator for $\mathrm{TV}(\pi, \mu)$ leveraging query access to $\frac{\mu}{\pi}$ via (5), achieving query complexity $O\left(\frac{n}{\varepsilon^2}\log \frac{1}{\delta}\right)$. In Section 3.2, we show that this reduction is tight in the worst case for any algorithm with prefix logit oracle access. In particular, our lower bound construction implies that, when $n \gg 1$, any algorithm solving Problem 1 with access to $(\mathcal{O}^{\pi}_{\mathrm{logit}}, \mathcal{O}^{\mu}_{\mathrm{logit}})$ requires $\Omega(\frac{n}{\varepsilon^2})$ queries.

### 3.1 Likelihood-ratio estimator

Our estimator in Algorithm 1 follows from the likelihood-ratio representation in equation (5): it is the empirical mean of a truncated likelihood-ratio functional evaluated on samples from one of the two distributions. To implement Algorithm 1, we need two primitives: (a) sampling a trajectory from one distribution, and (b) evaluating the probability of a given trajectory under either $\pi$ or $\mu$. Both primitives are available from accessing prefix logit oracles. Firstly, sampling can be performed sequentially by querying the prefix logit oracle, and drawing the next token appropriately. Moreover, given a trajectory $x_{1:n}$, its log-probability is computed via (7). Each primitive therefore requires $n$ queries. Since the estimator averages bounded independent summands, standard concentration inequalities recalled in Theorem 4 give the desired high-probability guarantee.

**Algorithm 1** LogitAccessTV($\mathcal{O}^{\pi}_{\mathrm{logit}}, \mathcal{O}^{\mu}_{\mathrm{logit}}, \varepsilon, \delta$)

```
1: N ← ⌈ log(2/δ) / (2ε²) ⌉
2: Generate X_1, ..., X_N ~ π via O_logit^π   i.i.d.
3: for i = 1, ..., N do
4:   L_{π,i} ← log π(X_i), L_{μ,i} ← log μ(X_i)    ▷ Evaluate using n prefix logit oracle queries via (7).
5:   R_i ← (1 − exp(L_{μ,i} − L_{π,i}))_+
6: end for
7: d̂ ← (1/N) Σ_{i=1}^N R_i
8: return d̂
```

**Theorem 4.** *Algorithm 1 solves Problem 1 with $O\left(\frac{n}{\varepsilon^2}\log \frac{1}{\delta}\right)$ queries to $(\mathcal{O}^{\pi}_{\mathrm{logit}}, \mathcal{O}^{\mu}_{\mathrm{logit}})$.*

*Proof.* Letting $\log 0 := -\infty$, we obtain that $R_i = \left(1 - \frac{\mu(X_i)}{\pi(X_i)}\right)_+$. By Lemma 1, we know that $\mathbb{E}[R_i] = \mathrm{TV}(\pi, \mu)$. Moreover, since $\{R_i\}_{i \in [N]} \in [0, 1]$ are independent, Hoeffding's inequality gives

$$\mathbb{P}\left[\left|\frac{1}{N}\sum_{i=1}^{N} R_i - \mathrm{TV}(\pi, \mu)\right| \ge \varepsilon\right] \le 2\exp(-2N\varepsilon^2).$$

Taking $N$ as stated gives the desired probability bound. Each sequence log-likelihood evaluation and sample generation uses $n$ queries, which gives us $3nN = O\left(\frac{n}{\varepsilon^2}\log \frac{1}{\delta}\right)$ query complexity bound.

### 3.2 Lower bound

In this subsection, we take $\Sigma = \{0, 1\}$ to be a binary alphabet. We provide a hard instance showing that, for constant $\delta$, Theorem 4 achieves the optimal query complexity up to a constant factor. Intuitively, this hard instance reduces to estimating a parameter $p \in (0, 1)$ up to error $\varepsilon$, in a way such that it takes $\approx n$ prefix logit queries to reveal one sample $\sim \mathrm{Bern}(p)$.

**Hard instance construction.** Fix $r ∈ [1, n - 2]$, let $t = n - r$, and set $L := |Σ^r| = 2^r$. We divide any $x ∈ Σ^n$ into two parts: $x = u ⊕ z$, where $u ∈ Σ^r$, $z ∈ Σ^t$. The prefix $u$ serves as a block index, while the suffix $z$ specifies a leaf inside that block. In each block, we randomly choose whether $μ_u, π_u ∈ \mathcal{P}(Σ^t)$ are identical or separated. If they are separated, they share the same $(t - 1)$-bit prefix inside the block and differ only at the final bit, so the discrepancy takes $t$ queries to reveal. Formally, for $p ∈ [0, 1]$, define $(μ, π) ∼ \mathcal{D}_p$ as follows. For each $u ∈ Σ^r$, draw

$$X_u \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(p), \quad Z_u \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\{0, 1\}^{t-1}), \quad B_u \stackrel{\text{i.i.d.}}{\sim} \mathrm{Unif}(\{0, 1\}).$$

Let $a_u := Z_u \oplus B_u$, $b_u := Z_u \oplus (1 - B_u)$, be sibling leaves. Define distributions $\mu_u, \pi_u \in \mathcal{P}(\Sigma^t)$ as

$$(\mu_u, \pi_u) = \begin{cases} (\frac{1}{2}\delta_{a_u} + \frac{1}{2}\delta_{b_u}, \frac{1}{2}\delta_{a_u} + \frac{1}{2}\delta_{b_u}), & X_u = 0,\\ (\delta_{a_u}, \delta_{b_u}), & X_u = 1. \end{cases}$$

Finally, let $\mu(u \oplus z) := \frac{1}{L}\mu_u(z)$, $\pi(u \oplus z) := \frac{1}{L}\pi_u(z)$. A sample from $\mu$ is generated by drawing $u \sim \mathrm{Unif}(\Sigma^r)$ and then drawing $z \sim \mu_u$; a sample from $\pi$ is generated analogously using $\pi_u$.

This construction makes the TV distance easy to compute. Since different prefixes $u$ define disjoint blocks, the global distance decomposes as the average of the suffix distances:

$$\mathrm{TV}(\mu, \pi) = \frac{1}{L}\sum_{u \in \Sigma^r} \mathrm{TV}(\mu_u, \pi_u) = \frac{1}{L}\sum_{u \in \Sigma^r} X_u. \tag{8}$$

The above display shows that, under $(\mu, \pi) \sim \mathcal{D}_p$, $\mathrm{TV}(\mu, \pi)$ is exactly the empirical average of $L$ i.i.d. Bernoulli variables. Hence, $\mathrm{TV}(\mu, \pi)$ is close to $p$ with high probability. Therefore, we can show that an accurate estimate of $\mathrm{TV}(\mu, \pi)$ distinguishes the two hypotheses

$$H_0 : (\mu, \pi) \sim \mathcal{D}_{p_0}, \quad H_1 : (\mu, \pi) \sim \mathcal{D}_{p_1},$$

whenever $p_1 - p_0$ is sufficiently large.

**Lemma 2.** *Let $0 \le p_0 < p_1 \le 1$ and set $\Delta := \frac{p_1 - p_0}{4}$. Suppose $A$ estimates $\mathrm{TV}(\mu, \pi)$ within additive error $\Delta$ with probability at least $\frac{2}{3}$ for every fixed pair $(\mu, \pi)$. Then there is a tester distinguishing $\mathcal{D}_{p_0}$ from $\mathcal{D}_{p_1}$ with success probability at least $\frac{2}{3} - 2\exp(-2L\Delta^2)$.*

*Proof.* By (8) and Hoeffding's inequality, we know that for $(\mu, \pi) \sim \mathcal{D}_p$,

$$\mathbb{P}\left[|\mathrm{TV}(\mu, \pi) - p| > \Delta\right] \le 2\exp(-2L\Delta^2).$$

The tester runs $A$ and outputs $p_1$ iff $\hat{d} \ge \frac{p_0 + p_1}{2}$. Conditioned on the success of the tester and $|\mathrm{TV}(\mu, \pi) - p| \le \Delta$, we have $|\hat{d} - p| \le 2\Delta = \frac{p_1 - p_0}{2}$. Therefore, if $p = p_0$, then $\hat{d} \le \frac{p_0 + p_1}{2}$; if $p = p_1$, then $\hat{d} \ge \frac{p_0 + p_1}{2}$. Hence the tester succeeds on these two events. Applying a union bound gives a success probability of at least $\frac{2}{3} - 2\exp(-2L\Delta^2)$.

Lemma 2 shows it is enough to lower bound the oracle query complexity of estimating $\mathrm{TV}(\mu, \pi)$. Intuitively, we wish to show that many $(u, X_u)$ must be revealed to perform this estimate.

We then introduce Lemma 3 showing that with only $B$ prefix queries, any adaptive algorithm can reveal at most $O(\frac{B}{t})$ such blocks $u$ in expectation. We formalize this through the query-answer transcript. A possibly randomized adaptive algorithm chooses each query $W_i \in \Sigma^n$ as a function of its private randomness and the previous query-answer pairs. We write

$$\mathrm{Tr} = (W_1, \mathcal{O}(W_1)), \ldots, (W_T, \mathcal{O}(W_T))$$

for the full transcript, where $\mathcal{O}(W_i)$ is the oracle answer and $T ≤ B$ is the stopping time. For simplicity, we assume that $\mathcal{O}(W_i)$ reveals both $\mathcal{O}^{π}_{\mathrm{logit}}(W_i)$ and $\mathcal{O}^{μ}_{\mathrm{logit}}(W_i)$, which is without loss of generality up to a constant factor in the oracle query complexity.

The crux of Lemma 3's argument is that $X_u$ can affect the transcript only if the algorithm queries the hidden parent $u \oplus Z_u$. Hence, before learning anything about $X_u$, the algorithm must locate the hidden string $Z_u \in \{0, 1\}^{t-1}$. We capture this notion formally by bounding the mutual information between the transcript and the initially-random set of strings $Z = (Z_u)_{u \in \Sigma^r}$.

**Lemma 3.** *Consider any adaptive algorithm interacting with the oracle in Definition 1 on an instance $(\mu, \pi)$ drawn from $\mathcal{D}_p$. Suppose its worst-case query complexity is $B$. Let $G \subseteq \Sigma^r$ be the set of $u \in \Sigma^r$ for which $W_j = u \oplus Z_u$ for some $j \le T$. There is a universal constant $C > 0$ such that*

$$\mathbb{E}[|G|] \le C \cdot \frac{B}{t}.$$

*Proof.* Throughout, let $q$ denote a random seed specifying internal randomness, which is drawn and fixed before interactions with $\mathcal{O}$. Thus, the algorithm is deterministic conditioned on $q$.

Let $\ell = t - 1 \ge \frac{t}{2}$ and let $Z = (Z_u)_{u \in \Sigma^r}$. Inside any block $u \in \Sigma^r$, both $\mu_u$ and $\pi_u$ are supported on the two sibling leaves $Z_u \oplus B_u$ and $Z_u \oplus (1 - B_u)$. Hence, before $u \oplus Z_u$ is queried, the oracle only reveals whether the queried prefix is consistent with $Z_u$ and, if so, reveals the next bit of $Z_u$.<sup>3</sup> When the hidden $u \oplus Z_u$ is queried, the answer is $(\frac{1}{2}(e_0 + e_1), \frac{1}{2}(e_0 + e_1))$ if $X_u = 0$, and is $(\delta_{B_u}, \delta_{1-B_u})$ if $X_u = 1$. Therefore $X_u$ can affect the oracle answer only at the query $u \oplus Z_u$.

Let $\mathrm{Tr}$ be the full transcript. We first upper bound the mutual information $I(Z; \mathrm{Tr} \mid s)$. As shown above, each oracle answer lies in a constant-sized set so each query contributes at most $h_0 = O(1)$ bits of mutual information about $Z$. Because the algorithm makes at most $B$ queries, we have $I(Z; \mathrm{Tr} \mid q) \le h_0 B$. Averaging over the internal randomness $q$, we obtain $I(Z; \mathrm{Tr}) \le h_0 B$.

Conversely, if $u \in G$, then the transcript contains a query of the form $u \oplus Z_u$, so it determines the full string $Z_u$. Thus, after observing the transcript, revealed blocks $u$ have no remaining entropy in their hidden parents, while each unrevealed block $u$ has at most $\ell$ bits of remaining entropy. Hence

$$H(Z \mid \mathrm{Tr}) \le \ell\left(L - \mathbb{E}[|G|]\right).$$

Since the unconditional entropy $H(Z) = L\ell$, we get

$$I(Z; \mathrm{Tr}) = H(Z) - H(Z \mid \mathrm{Tr}) \ge \ell\,\mathbb{E}[|G|].$$

Combining the upper and lower bounds gives

$$\mathbb{E}[|G|] \le \frac{h_0 B}{\ell} \le 2h_0\frac{B}{t},$$

where we used $\ell = t - 1 \ge \frac{t}{2}$.

> <sup>3</sup>If not, the model returns the distinguished symbol $(\perp, \perp)$, which is included in the transcript and carries only $O(1)$ bits.

We are now ready to prove the lower bound. Lemma 2 shows that a TV estimator for our random instance can distinguish whether the underlying bias is $p_0$ or $p_1$. In the construction, this bias appears only through the variables $X_u \sim \mathrm{Bern}(p)$; conditioned on these variables, the remaining randomness in $Z_u$ and $B_u$ is independent of $p$.

Thus, given an unknown coin of bias $p \in \{p_0, p_1\}$, we can simulate the oracle for $(\mu, \pi) \sim \mathcal{D}_p$ by lazily drawing a coin sample only when the transcript reveals some $X_u$. By Lemma 3, a cost-$B$ transcript reveals only $O(\frac{B}{t})$ such blocks in expectation. Hence a cost-$B$ TV estimator would yield a coin distinguisher using only $O(\frac{B}{t})$ coin samples. Combining this result with classic sample complexity lower bounds for Bernoulli parameter estimation yields Theorem 5.

**Theorem 5.** *Fix any $\varepsilon \in (0, \frac{1}{8})$, and let $n = \Omega(\log \frac{1}{\varepsilon})$ for a sufficiently large constant. Any algorithm that solves Problem 1 with probability at least $\frac{2}{3}$ requires $\Omega(\frac{n}{\varepsilon^2})$ queries to $(\mathcal{O}^{\pi}_{\mathrm{logit}}, \mathcal{O}^{\mu}_{\mathrm{logit}})$.*

*Proof.* Set $p_0 = \frac{1}{2}, p_1 = \frac{1}{2} + 4\varepsilon$. By assumption we can set $r = \Omega(\log \frac{1}{\varepsilon})$ large enough so that $n \ge 2^r$ and the error term in Lemma 2 satisfies $2\exp(-2L\varepsilon^2) \le \frac{1}{100}$. Suppose that there is an estimator $A$ with worst-case prefix-query cost $B$. By Lemma 2, $A$ yields a distinguisher between

$$(\mu, \pi) \sim \mathcal{D}_{p_0} \quad \text{and} \quad (\mu, \pi) \sim \mathcal{D}_{p_1}$$

with success probability at least $\frac{2}{3} - \frac{1}{100} > \frac{3}{5}$.

We now simulate this distinguisher in an equivalent way, using an unknown coin of bias $p \in \{p_0, p_1\}$. The simulator samples all of the hidden $Z_u$ and $B_u$ using its own randomness, but does not sample $X_u$ in advance. Whenever the distinguishing algorithm reveals an $X_u$, equivalently when some $W_i = u \oplus Z_u$ in the transcript, the simulator flips the unknown coin and stores it as $X_u$. By lazy sampling, the simulated transcript has exactly the same law as the true transcript under $\mathcal{D}_p$.

Let $N$ be the number of coin samples used by the simulator. Since each coin sample corresponds to one revealed block, Lemma 3 implies $\mathbb{E}[N] \le C\frac{B}{t}$. By Markov's inequality, we may truncate the simulation so that it uses at most $100C\frac{B}{t}$ coin samples while losing only $\frac{1}{100}$ of success probability. Thus, we obtain a tester distinguishing $\mathrm{Bern}(p_0)$ from $\mathrm{Bern}(p_1)$ with success probability $> \frac{3}{5}$ using $O(\frac{B}{t})$ coin samples. Classical results, e.g., [Can22], imply that distinguishing $\mathrm{Bern}(p_0)$ from $\mathrm{Bern}(p_1)$ requires $\Omega(\frac{1}{\varepsilon^2})$ samples, which implies $B = \Omega(\frac{t}{\varepsilon^2}) = \Omega(\frac{n}{\varepsilon^2})$.

**Remark 1** (Extension to weaker prefix oracles). *The same lower bound also applies to weaker access models, such as noisy prefix distribution or prefix sampler oracles. The only oracle-specific part of the proof is Lemma 3, where we show that a transcript of $B$ prefix queries can reveal at most $O(B/t)$ hidden blocks in expectation. This step is information-theoretic: the bottleneck is locating the hidden parent $u ⊕ Z_u$, before which the transcript contains no information about the block variable $X_u$. Since noisy distribution access and sampler access are no more informative than exact prefix-logit access, the same mutual-information bound on the revealed set $G$ continues to hold. The remaining reduction from TV estimation to distinguishing $\mathrm{Bern}(p_0)$ from $\mathrm{Bern}(p_1)$ is unchanged, and therefore these weaker oracle models inherit the same Ω(n/ε<sup>2</sup>) lower bound.*

## 4 TV Estimation via Noisy Prefix Distribution Queries

In this section, we study Problem 1 under access to the noisy prefix distribution oracles $(\mathcal{O}^{π}_{\mathrm{ndist}}, \mathcal{O}^{μ}_{\mathrm{ndist}})$. We begin by motivating the noisy prefix distribution oracle definition in Definition 3 and justifying the claims from Section 2.2, particularly, that our results for Definition 3 with σ<sup>2</sup> = k capture the prefix sampling oracle in Definition 2. We then present our basic estimator and its approximation guarantee in Section 4.2, followed by an improved variance reduction argument based on multilevel Monte Carlo in Section 4.3 that yields our final query complexity bound. In Section 4.4, we show that the dependence on the noise level σ<sup>2</sup> and the effective support size $K$ in the upper bound is unavoidable by providing a hard construction, leaving open the dependence on $n$.

### 4.1 Motivation for the relative variance model

Here we give two basic justifications for the relative variance parameterization used in our noisy prefix distribution oracle (Definition 3). First, under this parameterization, Definition 3 subsumes the two oracle models introduced earlier: exact logit queries correspond to zero-noise sketches, while prefix-conditional samples correspond to random one-hot probability vectors with $\sigma^2 \le k$.

**Lemma 4.** *A prefix logit oracle (Definition 1) is a noisy prefix distribution oracle (Definition 3) with $σ^2 = 0$. Moreover, drawing $a ∈ Σ$ from a prefix sampler oracle (Definition 2) and outputting $e_a ∈ \mathcal{P}(Σ)$ is a noisy prefix distribution oracle with $σ^2 = k$.*

*Proof.* The first statement is trivial. For the second, consider any $π ∈ \mathcal{P}(Σ^n)$ and any prefix s ∈ Σ<sup>i</sup> with $i ∈ [n - 1]$. Then letting $a ∼ \mathcal{O}^{π}_{\mathrm{samp}}(s)$, we have $\mathbb{E}e_a = π_s$ by definition, and

$$\mathbb{E}_{a \sim \pi_s}\chi^2(e_a \| \pi_s) = \mathbb{E}_{a \sim \pi_s}\left[\sum_{b \in \Sigma: [\pi_s]_b > 0} \frac{(\mathrm{I}_{a=b} - \pi_s(b))^2}{\pi_s(b)}\right]$$

$$= \mathbb{E}_{a \sim \pi_s}\left[\frac{(1 - \pi_s(a))^2}{\pi_s(a)} + \sum_{b \neq a} \frac{\pi_s(b)^2}{\pi_s(b)}\right] = \mathbb{E}_{a \sim \pi_s}\left[\frac{1 - \pi_s(a)}{\pi_s(a)}\right] = \mathbb{E}_{a \sim \pi_s}\left[\frac{1}{\pi_s(a)}\right] - 1 \le |\mathrm{supp}(\pi_s)| \le k.$$

Second, Definition 3 also captures a simple form of noisy logit access with linear noise. Since language models produce logits before applying the softmax, a natural abstraction of inference-time instability is as an additive perturbation to the logits. Lemma 5 shows that small (additive) Gaussian logit perturbations induce bounded relative variance at the distributional level.

**Lemma 5.** *Fix ℓ ∈ ℝ<sup>m</sup>, let $s(ξ) := \mathrm{softmax}(ℓ + ξ) ∈ 𝒫(Σ)$, and let $s_a(ξ) = \mathrm{softmax}(ℓ + ξ)_a$, for all $a ∈ Σ$. Let $p := 𝔼_{ξ}[s(ξ)]$, where ξ ∼ 𝒩(0, γ<sup>2</sup> $I_{m}$) is an isotropic Gaussian. If $γ^2 < \frac{1}{2}$, then*

$$V := \mathbb{E}_{\xi \sim \mathcal{N}(0, \gamma^2 I_m)}\left[\sum_{a \in \Sigma} \frac{(s_a(\xi) - p_a)^2}{p_a}\right] \le \frac{2\gamma^2}{1 - 2\gamma^2}.$$

*Proof.* By the Gaussian Poincaré inequality (Corollary 2.17, [VH14]), for any smooth (infinitely-differentiable) function $f$ on $\mathbb{R}^m$, if $\xi \sim \mathcal{N}(0, \gamma^2 I_m)$,

$$\mathrm{Var}[f(\xi)] \le \gamma^2 \mathbb{E}\|\nabla f(\xi)\|_2^2.$$

Applying this fact to the scalar function $f(\xi) = s_a(\xi)$ for each $a \in \Sigma$, and using the fact that $\nabla_{\xi} s_a(\xi) = s_a(e_a - s)$ with $\|e_a - s\|_2^2 \le 2$, gives $\mathrm{Var}[s_a(\xi)] \le 2\gamma^2 \mathbb{E}\left[s_a^2(\xi)\right]$. Thus,

$$V = \sum_{a \in \Sigma} \frac{\mathrm{Var}[s_a(\xi)]}{p(a)} \le 2\gamma^2 \sum_{a \in \Sigma}\frac{\mathbb{E}\left[s_a^2(\xi)\right]}{p(a)} = 2\gamma^2(V + 1).$$

We conclude the proof by rearranging the above inequality.

### 4.2 Estimator construction

In this section, we develop a basic estimator for solving Problem 1 under the noisy access afforded by Definition 3. A naïve application of this estimator yields a suboptimal $\approx \frac{n^2\sigma^2}{\varepsilon^4}$ query complexity, which is improved by a variance reduction scheme in Section 4.3.

To begin, we recall the mixture representation of the TV distance (6) from Lemma 1:

$$\mathrm{TV}(\pi, \mu) = \mathbb{E}_{X \sim M}[Z(X)], \quad M = \frac{\pi + \mu}{2}, \quad Z_{\pi,\mu}(x) := \begin{cases} \frac{|\pi(x) - \mu(x)|}{\pi(x) + \mu(x)}, & \pi(x) + \mu(x) > 0,\\ 0, & \pi(x) = \mu(x) = 0. \end{cases} \tag{9}$$

When $(\pi, \mu)$ is clear from context, we write $Z(x)$ instead of $Z_{\pi,\mu}(x)$. Our strategy is to construct an empirical approximation $\hat{Z}$ to $Z$ and then bound the expected squared error $\mathbb{E}_{X \sim M}[(\hat{Z}(X) - Z(X))^2]$. As a first step, we explain how to construct an approximation to each of the quantities $\pi(x)$ and $\mu(x)$ required by $Z$. Fix some $r \in \mathbb{N}$ and prefix $s \in \Sigma^{<n}$. We define a random estimator

$$\hat{p}_{s,r} := \frac{1}{r}\sum_{j=1}^{r} Y^{\pi}_{s,j} \in \mathcal{P}(\Sigma), \quad Y^{\pi}_{s,j} \stackrel{\text{i.i.d.}}{\sim} \mathcal{O}^{\pi}_{\mathrm{ndist}}(s). \tag{10}$$

In other words, $\hat{p}_{s,r}$ simply queries the noisy prefix distribution oracle $\mathcal{O}^{π}_{\mathrm{ndist}}(s)$ for $r$ times in total, and averages the outputs. For any distribution $π ∈ \mathcal{P}(Σ^n)$ and any $r ∈ \mathbb{N}$, we can therefore define a corresponding empirical distribution $\hat{π}_r$ as follows: for a string x ∈ Σ<sup>n</sup>, we let

$$\hat{\pi}_r(x) := \prod_{i=0}^{n-1} \hat{p}_{x_{1:i},r}(x_{i+1}) \tag{11}$$

be a random estimator for $\pi(x)$, where each of the $\hat{p}_{x_{1:i},r}(x_{i+1})$ is estimated via (10) using $r$ independent queries to $\mathcal{O}_{\mathrm{ndist}}(x_{1:i})$. Thus, one evaluation of $\hat{\pi}_r$ requires $nr$ queries to $\mathcal{O}_{\mathrm{ndist}}$.

We first bound the expected χ<sup>2</sup> divergence between $π ∈ \mathcal{P}(Σ^n)$ and its empirical counterpart $\hat{π}_r$, where expectations are over the randomness defining $\hat{π}_r$ (e.g., in the oracle queries).

**Lemma 6.** *For any $\pi \in \mathcal{P}(\Sigma^n)$, let $\hat{\pi}_r$ be defined in (11), where for each prefix $s \in \Sigma^{<n}$, we generate an estimate $\hat{p}_{s,r}$ as in (10) independently. Then if $\mathcal{O}_{\mathrm{ndist}}$ is a noisy prefix distribution oracle (Definition 3) with relative variance $\sigma^2$, there is a universal constant $C$ such that for any $r \ge Cn\sigma^2$,*

$$\mathbb{E}\left[\chi^2(\hat{\pi}_r \| \pi)\right] \le \frac{Cn\sigma^2}{r}.$$

*Proof.* We observe that almost surely $\hat{\pi}_r \ll \pi$, since any token with zero conditional probability under any $\pi(\cdot \mid s)$ receives zero mass under $\hat{p}_{s,r}$. Hence

$$1 + \chi^2(\hat{\pi}_r \| \pi) = \mathbb{E}_{X \sim \pi}\left[\left(\frac{\hat{\pi}_r(X)}{\pi(X)}\right)^2\right],$$

where the expectation also includes the randomness of querying $\mathcal{O}_{\mathrm{ndist}}$. For any fixed prefix s ∈ Σ<sup><n</sup>,

$$\mathbb{E}_{a \sim \pi_s}\left[\left(\frac{\hat{p}_{s,r}(a)}{\pi_s(a)}\right)^2\right] = \sum_{a: \pi_s(a) > 0}\frac{\mathbb{E}[\hat{p}_{s,r}(a)^2]}{\pi_s(a)} = \sum_{a: \pi_s(a) > 0}\left(\pi_s(a) + \frac{\mathrm{Var}[\hat{p}_{s,r}(a)]}{\pi_s(a)}\right) \le 1 + \frac{\sigma^2}{r}.$$

Applying this one-step estimate sequentially along the path $X_1, \ldots, X_n$, and using independence of the estimators $\hat{p}_{s,r}$ across prefixes $s$, gives the claim:

$$\mathbb{E}_{X \sim \pi}\left[\left(\frac{\hat{\pi}_r(X)}{\pi(X)}\right)^2\right] \le \left(1 + \frac{\sigma^2}{r}\right)^n \le 1 + \frac{Cn\sigma^2}{r}.$$

In implementing the estimator $\hat{\pi}_r$ in (11), it is helpful to assume that in the background, a data structure has queried $\mathcal{O}_{\mathrm{ndist}}(s)$ for $r$ times for every prefix $s \in \Sigma^{<n}$. When our algorithm requires an estimate $\hat{\pi}_r(x)$, the data structure lazily provides the estimates $\hat{p}_{s,r}$ for each $s = x_{1:i}$, and we use these estimates to compute $\hat{\pi}_r(x)$. We similarly define an estimator $\hat{\mu}_r$ for each $r \in \mathbb{N}$.

We are now ready to define our empirical approximation $\hat{Z}$ to $Z$ in (9). For fixed $r \in \mathbb{N}$, define $\hat{\pi}_r$ and $\hat{\mu}_r$ as in (11), which we have query access to. We then let

$$\hat{Z}(x) := \frac{|\hat{\pi}_r(x) - \hat{\mu}_r(x)|}{\hat{\pi}_r(x) + \hat{\mu}_r(x)} \tag{12}$$

for any $x$ where $π(x) + μ(x) > 0$. If we observe $\hat{π}_r(x) + \hat{μ}_r(x) = 0$, we set the corresponding $\hat{Z}(x) = 0$. In Lemma 7 and 8, we reduce bounding the squared error between $\hat{Z}$ and $Z$ to understanding the χ<sup>2</sup> divergences between $(\hat{π}_r, π)$ and $(\hat{μ}_r, μ)$.

**Lemma 7.** *For $u, v \ge 0$, let $\phi(u, v) := \frac{|u - v|}{u + v}$. Then for all $a, b, c, d \ge 0$ with $a + b > 0$,*

$$|\phi(c, d) - \phi(a, b)| \le 4\frac{|c - a| + |d - b|}{a + b}.$$

*Proof.* Let $s := a + b$, $t := c + d$, and $\Delta := |c - a| + |d - b|$. If $t \ge \frac{s}{2}$, then

$$|\phi(c, d) - \phi(a, b)| \le \left|\frac{c - d}{t} - \frac{a - b}{s}\right| \le \frac{|(c - d) - (a - b)|}{t} + \frac{|t - s|}{st}|a - b| \le \frac{\Delta}{t} + \frac{\Delta}{t} \le \frac{4\Delta}{s}.$$

We conclude the proof by noting that when $t < \frac{s}{2}$, $\Delta > \frac{s}{2}$, while $|\phi(c, d) - \phi(a, b)| \le 1$.

**Lemma 8.** *Let $\mathcal{O}^{\pi}_{\mathrm{ndist}}, \mathcal{O}^{\mu}_{\mathrm{ndist}}$ respectively be noisy prefix distribution oracles with relative variance $\sigma^2$ for $\pi, \mu \in \mathcal{P}(\Sigma^n)$. There is a universal constant $C > 0$ such that, for every $r \ge Cn\sigma^2$, defining $M, Z$ as in (9) and $\hat{Z}$ as in (12),*

$$\mathbb{E}_{X \sim M}\left[\left(\hat{Z}(X) - Z(X)\right)^2\right] \le \frac{Cn\sigma^2}{r}.$$

*Proof.* Observe that for $X ∼ M$, we must have $π(X) + μ(X) > 0$ by definition. Applying Lemma 7 with $(a, b, c, d) ← (π(X), μ(X), \hat{π}_r(X), \hat{μ}_r(X))$ shows that

$$|\hat{Z}(X) - Z(X)| \le 4\frac{|\hat{\pi}_r(X) - \pi(X)| + |\hat{\mu}_r(X) - \mu(X)|}{\pi(X) + \mu(X)}.$$

Therefore, using $(a + b)^2 \le 2a^2 + 2b^2$ and $M = \frac{\pi + \mu}{2}$,

$$\mathbb{E}_{X \sim M}\left[\left(\hat{Z}(X) - Z(X)\right)^2\right] \le 16\sum_{x \in \Sigma^n}\frac{(\hat{\pi}_r(x) - \pi(x))^2 + (\hat{\mu}_r(x) - \mu(x))^2}{\pi(x) + \mu(x)}$$

$$\le 16\chi^2(\hat{\pi}_r \| \pi) + 16\chi^2(\hat{\mu}_r \| \mu).$$

Taking expectations over the randomness of $\hat{\pi}_r$, $\hat{\mu}_r$ and applying Lemma 6 proves the claim.

Lemma 8 already implies a nontrivial algorithm for solving Problem 1. In particular, taking $r = O(\frac{n\sigma^2}{\varepsilon^2})$ in Lemma 8 implies that $\hat{Z}$ has bias $\varepsilon$ with respect to $Z$, and each evaluation of $\hat{Z}$ requires $O(nr)$ queries. Combining this calculation with the $O(\frac{1}{\varepsilon^2})$ evaluations of $\hat{Z}$ required to estimate its expectation to $\varepsilon$ additive error gives a total query complexity of

$$O\left(\frac{n^2\sigma^2}{\varepsilon^2}\right) \cdot O\left(\frac{1}{\varepsilon^2}\right) = O\left(\frac{n^2\sigma^2}{\varepsilon^4}\right).$$

This bound already improves upon the $O(\frac{n^3}{\varepsilon^5})$ queries required by the prior work of [MKP25] in the regime $m = |\Sigma| = O(1)$. In Section 4.3, we show how to use the squared error bound in Lemma 8 in a black-box way within a variance reduction scheme to improve this complexity bound.

**Remark 2** (Asymmetric noise). *Lemma 8 generalizes straightforwardly to settings where there is asymmetry in the relative variance bounds for $\mathcal{O}^{π}_{\mathrm{ndist}}, \mathcal{O}^{μ}_{\mathrm{ndist}}$. In particular, if these bounds are respectively $σ_{π}$<sup>2</sup>, $σ_{μ}$<sup>2</sup>, and we instead use $r_{π} ∈ \mathbb{N}$ oracle queries at each prefix to define $\hat{π}_{r_{π}}$ (similarly, $r_{μ} ∈ \mathbb{N}$ queries to define $\hat{μ}_{r_{μ}}$), it is simple to extend Lemma 8 to yield an expected squared error of*

$$\frac{Cn\sigma_{\mu}^2}{r_{\mu}} + \frac{Cn\sigma_{\pi}^2}{r_{\pi}}.$$

*This asymmetry could be useful in saving samples when, e.g., we have exact query access to one of the autoregressive models $(\pi, \mu)$, but we have noisy or sample access to the other. To ease notational burden, we assume $\sigma_{\mu} = \sigma_{\pi}$ for simplicity henceforth.*

### 4.3 Variance reduction through multilevel Monte Carlo

In this subsection, we improve upon a naïve application of Lemma 8 by estimating a telescoping sequence of increasingly-accurate approximations in a *multilevel Monte Carlo* (MLMC) variance reduction scheme. The analysis of our variance-reduced scheme uses Lemma 8 in a black-box way. Fix an integer $L = O(\log \frac{1}{\varepsilon})$ in the following discussion, and for all levels $\ell = 0, 1, \ldots, L$, define

$$r_{\ell} := 1 + cn\sigma^2 2^{\ell}, \tag{13}$$

where $c$ is a large constant and $σ$ parameterizes the relative variance of $\mathcal{O}^{π}_{\mathrm{ndist}}, \mathcal{O}^{μ}_{\mathrm{ndist}}$. The key to our variance reduction is to couple the external draw $X ∼ M$ in adjacent levels, so that the correction from level $ℓ - 1$ to level $ℓ$ has variance proportional to its approximation error.

More concretely, for all $\ell = 0, 1, \ldots, L$, let $Z_{\ell}$ denote a random independent copy of the estimator $\hat{Z}$ in (12), with $r \leftarrow r_{\ell}$ as set in (13). Also, define

$$\theta_{\ell} := \mathbb{E}[Z_{\ell}(X)], \quad \theta := \mathrm{TV}(\pi, \mu) = \mathbb{E}_{X \sim M}[Z(X)],$$

where whenever we take expectations over $Z_{\ell}$, we also include the randomness from the noisy queries to $\mathcal{O}_{\mathrm{ndist}}$. By Lemma 8, choosing a large enough $c$ yields

$$\mathbb{E}\left[(Z_{\ell}(X) - Z(X))^2\right] \le C2^{-\ell}.$$

Therefore, by the Cauchy-Schwarz inequality,

$$|\theta_{\ell} - \theta| = |\mathbb{E}[Z_{\ell}(X) - Z(X)]| \le \sqrt{\mathbb{E}\left[(Z_{\ell}(X) - Z(X))^2\right]} \le C2^{-\ell/2}, \tag{14}$$

so that if $L = O(\log \frac{1}{\varepsilon})$ is large enough, $|\theta_L - \theta| \le \frac{\varepsilon}{2}$. Our goal is thus to estimate $\theta_L$ to $\frac{\varepsilon}{2}$ additive error. To do so, we write it as a telescoping sum:

$$\theta_L = \theta_0 + \sum_{\ell=1}^{L}(\theta_{\ell} - \theta_{\ell-1}). \tag{15}$$

Our goal is now to design estimators for each element $\theta_{\ell} - \theta_{\ell-1}$ within the sum (15). To do so, we couple the outer draw $X \sim M$ used to define these estimators. In particular, define $Z_{-1}(\cdot) \equiv 0$ for simplicity, and for each $\ell = 0, 1, \ldots, L$, define an estimator

$$Y_{\ell} := Z_{\ell}(X) - Z_{\ell-1}(X), \quad \text{where } X \sim M. \tag{16}$$

It is clear that this construction yields

$$\mathbb{E}[Y_0] = \theta_0, \quad \mathbb{E}[Y_{\ell}] = \theta_{\ell} - \theta_{\ell-1} \text{ for } \ell = 0, 1, \ldots, L.$$

We now bound the variance of each estimator $Y_{\ell}$.

**Lemma 9.** *For every $ℓ = 0, …, L$, we have $Var[Y_{ℓ}] ≤ \min(4, C2^{-ℓ})$ for a universal constant $C > 0$. Moreover, we can obtain an i.i.d. copy of $Y_{ℓ}$ using O(n + n<sup>2</sup>σ<sup>2</sup> 2<sup>ℓ</sup>) queries to $𝒪^{π}_{\mathrm{ndist}}$ and $𝒪^{μ}_{\mathrm{ndist}}$.*

*Proof.* The bound $\mathrm{Var}[Y_{\ell}] \le 4$ is immediate because each $Z_{\ell}(X)$ lies in $[0, 1]$ by definition, so each $Y_{\ell}$ lies in $[-1, 1]$. For the remaining bound, letting $\ell \ge 1$,

$$Y_{\ell} = Z_{\ell}(X) - Z_{\ell-1}(X) = (Z_{\ell}(X) - Z(X)) + (Z(X) - Z_{\ell-1}(X)), \tag{17}$$

where $X ∼ M$. Thus, applying (a + b)<sup>2</sup> ≤ 2a<sup>2</sup> + 2b<sup>2</sup>,

$$\mathrm{Var}[Y_{\ell}] \le \mathbb{E}[Y_{\ell}^2] \le 2\mathbb{E}\left[(Z_{\ell}(X) - Z(X))^2\right] + 2\mathbb{E}\left[(Z_{\ell-1}(X) - Z(X))^2\right] \le C2^{-\ell},$$

where the last step follows from adjusting the constant $C$ in Lemma 8. The query complexity is immediate from the definition of $\hat{Z}$ and our sample bound $r_{\ell}$ in (13).

The proof of Lemma 9 reveals why it is important that the same $X \sim M$ is used to define $Z_{\ell}$ and $Z_{\ell-1}$ in the coupled increment $Y_{\ell}$. Indeed, if different samples were used, then the identity (17) would not hold and we would not inherit the separate squared error bounds from Lemma 8.

Lemma 9 shows that the coupled increments $Y_{\ell}$ have geometrically-decaying variance across levels. This suggests a non-uniform sampling strategy, using more i.i.d. draws of $Y_{\ell}$ on coarse levels (small $\ell$), where the variance is larger, and fewer samples on fine levels (large $\ell$), where each sample is more expensive. By balancing the per-level variance contribution against the per-level sampling cost, we obtain an MLMC estimator that reduces the total query complexity.

We now explain how to allocate samples across levels. Let

$$N_{\ell} := A \cdot \frac{L + 1}{\varepsilon^2}\cdot 2^{-\ell}, \quad \ell = 0, 1, \ldots, L, \tag{18}$$

where $A > 0$ is a universal constant. Let $Y_{\ell,1}, \ldots, Y_{\ell,N_{\ell}}$ be independent copies of $Y_{\ell}$, and define

$$T := \frac{1}{N_0}\sum_{j=1}^{N_0} Y_{0,j} + \sum_{\ell=1}^{L}\frac{1}{N_{\ell}}\sum_{j=1}^{N_{\ell}} Y_{\ell,j}. \tag{19}$$

Our final estimator simply takes the median of $\log(\frac{1}{\delta})$ copies of $T$ defined in (19). We provide pseudocode for the overall method in Algorithms 2 and 3, and analyze its correctness in Theorem 6.

**Algorithm 2** CoupledIncrement($\mathcal{O}^{\pi}_{\mathrm{ndist}}, \mathcal{O}^{\mu}_{\mathrm{ndist}}, \ell, \sigma, n$)

```
1: X ~ M = 1/2 (π + μ)                      ▷ Uses n queries to O_ndist^ν for ν ~ unif.{μ, π}, as O_ndist^ν simulates O_samp^ν
2: Z_ℓ(X) ← copy of Ẑ in (12) with r ← r_ℓ in (13)   ▷ Uses n r_ℓ queries to (O_ndist^π, O_ndist^μ)
3: if ℓ = 0 then
4:   Z_{ℓ−1}(X) ← 0
5: else
6:   Z_{ℓ−1}(X) ← copy of Ẑ in (12) with r ← r_{ℓ−1} in (13)   ▷ Uses n r_{ℓ−1} queries to (O_ndist^π, O_ndist^μ)
7: end if
8: return Z_ℓ(X) − Z_{ℓ−1}(X)
```

**Algorithm 3** NoisyDistAccessTV($\mathcal{O}^{\pi}_{\mathrm{ndist}}, \mathcal{O}^{\mu}_{\mathrm{ndist}}, \varepsilon, \delta, \sigma, n$)

```
1: R ← ⌈10 log(1/δ)⌉
2: L ← ⌈C + 2 log₂(1/ε)⌉
3: for s = 1, ..., R do
4:   T_s ← 0                   ▷ Running sum for s^th evaluation of T in (19)
5:   for ℓ = 0, ..., L do
6:     S_ℓ ← 0
7:     for j = 1, ..., N_ℓ do
8:       Y_{ℓ,j} ← CoupledIncrement(O_ndist^π, O_ndist^μ, ℓ, σ, n)
9:       S_ℓ ← S_ℓ + Y_{ℓ,j}
10:    end for
11:    T_s ← T_s + S_ℓ / N_ℓ    where N_ℓ is as in (18)
12:  end for
13: end for
14: return median{T_1, ..., T_R}
```

We are now ready to prove Theorem 3, stated slightly more formally here:

**Theorem 6.** *If $(\mathcal{O}^{\pi}_{\mathrm{ndist}}, \mathcal{O}^{\mu}_{\mathrm{ndist}})$ are respectively noisy prefix distribution oracles with relative variance $\sigma^2$ for $(\pi, \mu)$, Algorithm 3 solves Problem 1 with $O(\frac{n+n^2\sigma^2}{\varepsilon^2}\log^2(\frac{1}{\varepsilon})\log(\frac{1}{\delta}))$ queries to $(\mathcal{O}^{\pi}_{\mathrm{ndist}}, \mathcal{O}^{\mu}_{\mathrm{ndist}})$.*

*Proof.* We follow the notation in Algorithm 3. Observe that for any $s = 1, \ldots, R$, we have $\mathbb{E}[T_s] = \theta_L$ by using the calculation (15). Thus, for a large enough constant in the choice of $L$, (14) implies $|\mathbb{E}[T_s] - \theta| \le \frac{\varepsilon}{2}$. Moreover, by independence across calls to CoupledIncrement, we have by applying the variance bound in Lemma 9 that

$$\mathrm{Var}[T_s] = \sum_{\ell=0}^{L}\frac{\mathrm{Var}[Y_{\ell}]}{N_{\ell}} \le \frac{4}{N_0} + \sum_{\ell=1}^{L}\frac{C2^{-\ell}}{N_{\ell}}.$$

Using $N_{\ell}$ as defined in (18), each summand is at most $O\left(\frac{\varepsilon^2}{A(L+1)}\right)$. Hence, by choosing $A$ sufficiently large, we obtain that $\mathrm{Var}[T_s] \le \frac{\varepsilon^2}{12}$. Chebyshev's inequality then gives the single-estimate bound

$$\mathbb{P}\left[|T_s - \mathrm{TV}(\pi, \mu)| > \varepsilon\right] \le \mathbb{P}\left[|T_s - \theta_L| > \frac{\varepsilon}{2}\right] \le \frac{4\mathrm{Var}[T_s]}{\varepsilon^2} \le \frac{1}{3}.$$

Finally, a standard application of Hoeffding's inequality shows that the median of $R$ independent copies of an estimator $T$ obeying the above bound lies within $\varepsilon$ of $\theta = \mathrm{TV}(\pi, \mu)$ with probability at least $1 - \delta$. The query complexity follows from Lemma 9 with our definition (18):

$$R\sum_{\ell=0}^{L} N_{\ell}\cdot O\left(n + n^2\sigma^2 2^{\ell}\right) = O\left(\frac{(n+n^2\sigma^2)(L+1)^2\log(\frac{1}{\delta})}{\varepsilon^2}\right) + O\left((n+n^2\sigma^2)2^L\log(\frac{1}{\delta})\right),$$

where we conclude by using that $2^L = O(\frac{1}{\varepsilon^2})$ by our choice of $L$.

As a corollary of Theorem 6 and the oracle reduction in Lemma 4, we obtain a query complexity bound for Problem 1 under prefix sampling oracle access.

**Corollary 1.** *Algorithm 3 solves Problem 1 with $O(\frac{n^2 K}{\varepsilon^2}\log^2(\frac{1}{\varepsilon})\log \frac{1}{\delta})$ queries to $(\mathcal{O}^{\pi}_{\mathrm{samp}}, \mathcal{O}^{\mu}_{\mathrm{samp}})$.*

### 4.4 Lower bound

In Section 3.2, we proved an information-theoretic $\Omega(\frac{n}{\varepsilon^2})$ lower bound for Problem 1 under prefix logit access. Since exact logit access is more informative than noisy conditional access, this immediately implies the same lower bound for noisy oracles. However, this argument does not explain whether the dependence on the noise level $\sigma^2$ and the effective support size $K$ (i.e., in the case of prefix sampler oracles) in the upper bound of Section 4.3 is unavoidable.

In this section, we reduce our noisy-prefix estimation problem to classical finite-domain TV estimation under i.i.d. sample access. The reduction is two-fold. First, we embed any marginal distributions $P, Q ∈ 𝒫(Ω)$ into rare-escape autoregressive distributions $π_P, μ_Q$: the process usually emits a deterministic "stay" token, and with probability $Θ(\frac{1}{n})$ escapes and reveals one draw from $P$ or $Q$. This preserves the target up to constants, $TV(π_P, μ_Q) = Θ(TV(P, Q))$. Second, we show that calibrated noisy prefix queries to $π_P, μ_Q$ can be simulated using i.i.d. samples from $P, Q$. Since useful information appears only through the rare escape event, each prefix query carries only $Θ(\frac{1}{n})$ effective samples. Hence a fast noisy-prefix estimator would imply a fast i.i.d. estimator for $TV(P, Q)$, contradicting a known single-marginal lower bound on distance estimation in finite domains, unless the number of prefix queries is larger by a factor of $n$.

We first recall the classical sample complexity lower bound for TV estimation problem between two distributions on a finite domain in [JHW18].

**Proposition 1** (Theorem 1, [JHW18]). *For every $m ≥ 2$ and $η ∈ (0, (1/2))$, any algorithm that solves Problem 1 for arbitrary $P, Q ∈ \mathcal{P}(Ω)$ with $|Ω| = m$ under i.i.d. sample access with constant success probability must use $Ω(\frac{m}{ε^2 \log m})$ total samples.*

**Hard case construction.** We now embed the finite-domain problem into our autoregressive TV estimation task. Suppose that $m \ge K \ge 3$, $n \ge 2$. Let $\Sigma = \{0\} \cup [m]$ and $\Omega = [K - 1]$. Fix arbitrary $P, Q \in \mathcal{P}(\Omega)$. We only put probability mass on the sufficient support $\tilde{\Omega} = \{0\} \cup \Omega$ and treat $0$ as a stay token and symbols in $\Omega$ as escape labels. Set

$$q := \frac{1}{n}, \quad \alpha_n := 1 - (1 - q)^n.$$

Note that $α_n = Θ(1)$ for $n ≥ 2$. We construct two autoregressive distributions $π_P, μ_Q ∈ \mathcal{P}(Σ^n)$. For every alive prefix 0<sup>i</sup>, $0 ≤ i ≤ n - 1$, define

$$\pi_P(0 \mid 0^i) = \mu_Q(0 \mid 0^i) = 1 - q, \quad \pi_P(a \mid 0^i) = qP(a), \quad \mu_Q(a \mid 0^i) = qQ(a), \quad \forall a \in \Omega.$$

In other words, at each all-zeroes prefix, with probability $1 - q$ the next sample is a $0$, and with probability $q$ it draws from the relevant finite-domain distribution $P$ or $Q$. After the process emits an escape label $a \in \Omega$, all remaining tokens are deterministically $0$ under both $\pi_P$ and $\mu_Q$. On prefixes with zero probability under both laws, we define the two conditional distributions identically; such answers contain no information about $P$ or $Q$ and can only make the instance easier.

The only strings with nonzero probability are $0^n$ and strings of the form

$$0^i \oplus a \oplus 0^{n-i-1}, \quad i = 0, \ldots, n - 1, \ a \in \Omega.$$

Both $π_P$ and $μ_Q$ assign probability (1 - q)<sup>n</sup> to 0<sup>n</sup>. For s = 0<sup>i</sup> ⊕ a ⊕ 0<sup>n-i-1</sup>, we have

$$\pi_P(s) = (1 - q)^i qP(a), \quad \mu_Q(s) = (1 - q)^i qQ(a).$$

Therefore,

$$\mathrm{TV}(\pi_P, \mu_Q) = \frac{1}{2}\sum_{s \in \Sigma^n} |\pi_P(s) - \mu_Q(s)| = \frac{1}{2}\sum_{i \in [n-1]}(1 - q)^i q \sum_{a \in \Omega} |P(a) - Q(a)|$$

$$= (1 - (1 - q)^n)\mathrm{TV}(P, Q) = \alpha_n \mathrm{TV}(P, Q).$$

Since $\alpha_n = \Theta(1)$, any estimator for $\mathrm{TV}(\pi_P, \pi_Q)$ can be transferred into an estimator of $\mathrm{TV}(P, Q)$ with only a factor of constant loss.

**Simulating noisy prefix queries from i.i.d. samples.** We then give an explicit way to simulate the noisy prefix oracles of $\pi_P, \mu_Q$ with sample oracles of $P, Q$. Set $M := \left\lceil\frac{K-1}{\sigma^2}\right\rceil$. At an alive prefix, letting $e_{\omega}$ be the point mass on state $\omega \in \Sigma$, the true next-token distributions are

$$r_P := (1 - q)e_0 + qP, \quad r_Q := (1 - q)e_0 + qQ.$$

A noisy query to $\pi_P$ returns the empirical distribution

$$Y^{\pi} := \frac{1}{M}\sum_{j \in [M]} e_{A_j}, \quad A_j \stackrel{\text{i.i.d.}}{\sim} r_P.$$

Equivalently, each $A_j$ can be generated by first flipping a $\mathrm{Bern}(q)$ coin: if it is $0$, output the stay-alive symbol $0$; otherwise draw one sample from $P$. Thus one alive query to $\pi_P$ uses at most $M$ i.i.d. samples from $P$. Similarly, a noisy query to $\mu_Q$ returns

$$Y^{\mu} := \frac{1}{M}\sum_{j \in [M]} e_{B_j}, \quad B_j \stackrel{\text{i.i.d.}}{\sim} r_Q,$$

which can be simulated using at most $M$ i.i.d. samples from $Q$. After escape, the conditional distribution is deterministic, and the oracle simply returns the corresponding point mass.

The oracle is unbiased since E[Y<sup>π</sup>] = $r_{P}$, E[Y<sup>μ</sup>] = $r_{Q}$. Moreover, for the relative variance, we have

$$\mathbb{E}\chi^2(Y^{\pi} \| r_P) = \sum_{a: r_P(a) > 0}\frac{\mathrm{Var}(Y^{\pi}(a))}{r_P(a)} = \frac{1}{M}\sum_{a: r_P(a) > 0}(1 - r_P(a)) = \frac{|\mathrm{supp}(r_P)| - 1}{M} \le \frac{K - 1}{M} \le \sigma^2.$$

A similar argument holds for $(Y^{\mu}, r_Q)$. Therefore the above simulation defines a valid noisy prefix distribution oracle with relative variance at most $\sigma^2$.

**Theorem 7.** *Fix $m \ge K \ge 3$, $n \ge \Omega(\log \frac{1}{\varepsilon})$, and $\varepsilon \in (0, c_0)$. Any algorithm that solves Problem 1 with constant success probability under noisy prefix distribution oracle access with relative variance at most $\sigma^2$, requires $\Omega(n \cdot \frac{1 \vee \sigma^2}{\varepsilon^2 \log K})$ oracle queries.*

*Proof.* The $\Omega(\frac{n}{\varepsilon^2})$ term is already implied by Theorem 5. It remains to prove the noise-dependent term. We work with the hard instances constructed above, and suppose that there is an algorithm $A$ that estimates $\mathrm{TV}(\pi_P, \mu_Q)$ to additive error $\varepsilon$ using at most $B$ noisy prefix queries with constant success probability. We use $A$ to build an ordinary i.i.d. sample estimator for $\mathrm{TV}(P, Q)$.

To answer a query to the $\pi_P$ oracle at an alive prefix, the simulator draws $M$ samples from $r_P = (1 - q)e_0 + qP$. Each such sample is generated by first drawing $C_j \sim \mathrm{Bern}(q)$: if $C_j = 0$, the simulator outputs $0$; if $C_j = 1$, it uses one fresh i.i.d. sample from $P$ and outputs that label. Thus one noisy prefix query to $\pi_P$ consumes $\mathrm{Bin}(M, q)$ samples from $P$, with expectation $Mq$. The simulation for $\mu_Q$ is identical, using samples from $Q$. All escaped or off-path queries are answered deterministically and consume no samples.

Therefore, if $A$ makes at most $B$ oracle queries, the expected total number $N$ of ordinary i.i.d. samples used from $P$ and $Q$ satisfies $\mathbb{E}[N] ≤ BMq = BM/n$. By Markov's inequality, we may truncate the simulation after a sufficiently large constant multiple of $BM/n$ samples while losing only a constant amount of success probability. Let $\hat{D}$ be the output of $A$, and return $\hat{d} := \hat{D}/α_n$. Since $\mathrm{TV}(π_P, μ_Q) = α_n \mathrm{TV}(P, Q)$ and $α_n = Θ(1)$, this gives an i.i.d. sample estimator for $\mathrm{TV}(P, Q)$ to additive error $O(ε)$, using $O(BM/n)$ total samples, with constant success probability. By Proposition 1, this is possible only if

$$\frac{BM}{n} = \Omega\left(\frac{K}{\varepsilon^2 \log K}\right).$$

Since $M = O(K/\sigma^2)$, we obtain $B = \Omega(n\sigma^2/(\varepsilon^2 \log K))$. Combining this with the $\Omega(n/\varepsilon^2)$ lower bound, and weakening the latter to $\Omega(n/(\varepsilon^2 \log K))$, gives $B = \Omega(n \cdot \frac{1 \vee \sigma^2}{\varepsilon^2 \log K})$, as claimed.

As a corollary of Theorem 7 and the oracle reduction in Lemma 4, we obtain a query complexity bound for Problem 1 under noisy prefix distribution oracle access.

**Corollary 2.** *Fix $m \ge 3$, $n \ge 2$, and $\varepsilon \in (0, c_0)$. Any algorithm that solves Problem 1 with constant success probability under prefix sampler oracle access, over instances whose next-token supports have size at most $K$, requires $\Omega(\frac{nK}{\varepsilon^2 \log K})$ oracle queries.*

## 5 Case study: vllm vs. sglang

We return to the motivating question of whether we can measure how far the served distribution moves when the serving stack changes. In this section, we fix one serving configuration and measure the TV distance between the output distributions of `vllm` and `sglang` serving identical `Qwen3-0.6B` weights (bf16, top-$k = 20$) under that configuration (Appendix B.1).

Figure 3: **The total variation distance between two inference engines.** `vllm` and `sglang` serving identical `Qwen3-0.6B` weights (bf16, top-$k = 20$), measured at the sampling condition ($B = N = 512$, replay scoring; Appendix B.5). The estimate decomposes at the trajectory level into a *shared-support log-probability difference* (both engines retain every sampled token and only the probabilities differ; purple) and *support mismatch* (some sampled token receives zero mass from one engine's top-$k$, so the empirical KL diverges; gray). (a) The distance grows with sequence length, with the mismatch component reaching about half of the estimate at $n = 500$. (b) The same decomposition across six prompts; the distance varies with the token-confidence profile of the content (Appendix B.10).

Our estimators need each engine's log-probability for every sampled sequence. The engines' built-in scoring APIs compute these on a different code path from generation and are biased relative to the sampling distribution (Appendix B.5 quantifies this bias). We instead *replay* each sequence through the engine: at every step, a logit processor overrides the sampled token with the next token of the given sequence, and we record the log-probability the engine computed at that step.

Figure 3 reports the result: $\mathrm{TV}(\pi, \mu) = 0.586$ at length $n = 500$ on the reference prompt. The measured distance does not depend solely on the engine pair: it grows with the sequence length, its *support mismatch* component (trajectories containing a token to which one engine's top-$k$ assigns zero mass, on which an empirical KL is infinite) grows to about half of the estimate at $n = 500$, and it varies across prompts by an amount comparable to its own magnitude. The takeaway from this experiment is that cross-engine distances should be reported together with the length, truncation, and serving configuration under which they were measured.

At the reference measurement, each engine generated its $N = 512$ sequences in a single batch; we call this the *sampling condition*. Rescoring the same trajectories while changing only the scoring-time batch construction changes the estimate substantially: fixed scoring batches of $B = 256$ and $B = 1024$ give $0.363$ and $0.423$, compared with $0.586$ under the sampling condition (protocol and estimand in Appendix B.6). The sensitivity to the serving condition is of the same order as the sensitivity to the prompt. The oracle noise depends on the condition as well: the per-call relative standard deviation $\sigma$ is $\approx 3 \times 10^{-4}$ at the sampling condition, rises to $\sigma = 0.019$ for `vllm` at $B = 256$ (`sglang`'s replays there are bit-identical across repeats), and is at most $0.006$ for either engine at $B = 1024 \ge N$.

Figure 4: **Multilevel variance reduction on two noisy conditions from the case study.** (a) Engine pair, $n = 2000$: dashed curves are fixed single-level configurations (repetition count $r$), each flattening at its bias floor; the green curve is the pilot-chosen schedule at each budget, all pilot costs included (protocol in Appendix B.7). (b) Engine pair, $B = 256$ rescoring: schedules sharing the top level $r = 16$ converge to the same answer, with inner levels setting only the speed of convergence; a shallow top level ($r = 2$, dashed) converges to a different, biased value.

Two of the measurements above provide noisy instances on which to test the multilevel schedule of Algorithm 3: the $B = 256$ rescoring oracle, and the long-sequence measurement at $n = 2000$ (Appendix B.8), for which the required number of repeated queries per position, $r \gtrsim n\sigma^2$, is substantial even at small per-call noise. The best schedule depends on the oracle noise, so we choose it from the data: the first 64 trajectories serve as a pilot, from which we estimate the variance at each level and select the schedule; the pilot's cost is included in every budget we report (protocol in Appendix B.7). Figure 4(a) then compares budgets at equal accuracy: to reach a given accuracy, the pilot-chosen schedule needs up to $\approx 1.3\times$ less budget than the best single-level estimator, i.e., a single fixed repetition count $r$ chosen with hindsight separately for each accuracy. Figure 4(b) shows that the method is robust to the choice of schedule: whatever the inner levels, the multilevel estimator is unbiased for the value defined by its top level, which sets the bias floor exactly as the fixed $r$ of a single-level estimator does. Schedules sharing the same top level therefore converge to the same value and differ only in how quickly.

## 6 Conclusion

Measuring the KL divergence between LLMs has become a basic tool in LLM research, while the TV distance, the most natural alternative to KL, remains underexplored. The KL and TV have complementary strengths: the former is unbounded and sensitive to changes in the tail, whereas the latter can saturate quickly for large distribution changes. Motivated by the strengths of TV as an estimable quantity from finite samples, in this paper, we studied how to efficiently measure the TV distance between the output distributions of two LLMs.

To capture the situation when measuring real-world deployments, we propose three levels for modeling the query access given by LLMs: *sample-only access, exact logit access, and noisy logit access*, the last of which reflects the nondeterminism of LLM inference. We designed algorithms that are more sample-efficient than prior work under all three access models, proved tightness of our exact logit access upper bound, and validated the practicality of our estimators experimentally.

Our experiments show that, in settings like distance estimation where the object of interest is the distribution change itself, the noisy-logit model is both faithful and necessary. We thus believe that our formulation of this model holds independent interest beyond TV estimation. For instance, the existing literature on measuring KL divergence generally treats the returned logits as exact, without accounting for nondeterminism.

Finally, we highlight some considerations for practitioners using our estimators.

1. The measured value is sensitive to the measurement condition. For the same model weights, serving choices such as the kernels or the batching shift the output distribution itself (Figure 3). Distances should therefore be reported with stated measurement condition.

2. Scoring the same next-token prediction repeatedly denoises the measurement. Without denoising, the estimated TV distance is systematically inflated. One caveat of such denoising is that repeated scores are not perfectly independent, since each evaluation can alter the system state seen by the next. In our experimental setup, this correlation is small enough that the repeats are approximately independent, and repeated scoring achieves its purpose.

3. All scoring must follow the generation path exactly. A sequence-scoring API, for example, invokes batching strategies and other execution details that differ from those of generation. Consequently, it produces scores different from the distribution the engine generates from.

4. The magnitude of the oracle noise differs across inference engines. A small pilot sample is enough to learn the noise of the engine at hand: on the pilot, given the target accuracy of the final measurement, one can directly select the best denoising level or multilevel schedule, and then use it when scoring at full scale.

## Acknowledgments

This work is supported by the NSF AI Institute for Foundations of Machine Learning (IFML).

## References

- [ACK14] Jayadev Acharya, Clément L Canonne, and Gautam Kamath. A chasm between identity and equivalence testing with conditional queries. *arXiv preprint arXiv:1411.7346*, 2014.
- [Ada25] Tomer Adar. Tight simulation of a distribution using conditional samples. *arXiv preprint arXiv:2506.18444*, 2025.
- [AFL24] Tomer Adar, Eldar Fischer, and Amit Levi. Improved bounds for high-dimensional equivalence and product testing using subcube queries. *arXiv preprint arXiv:2408.02347*, 2024.
- [AHSL24] Julian Arnold, Flemming Holtorf, Frank Schäfer, and Niels Lörch. Phase transitions in the output distribution of large language models. *arXiv preprint arXiv:2405.17088*, 2024.
- [Art26] Artificial Analysis. gpt-oss-120B (high): API provider performance benchmarking & price analysis. `https://artificialanalysis.ai/models/gpt-oss-120b/providers#evaluations`, 2026. Accessed: 2026-05-04.
- [AVC25] Afra Amini, Tim Vieira, and Ryan Cotterell. Better estimation of the kullback–leibler divergence between language models. *arXiv preprint arXiv:2504.10637*, 2025.
- [BC18] Rishiraj Bhattacharyya and Sourav Chakraborty. Property testing of joint distributions using conditional samples. *ACM Transactions on Computation Theory (TOCT)*, 10(4):1–20, 2018.
- [BCP<sup>+</sup>24] Rishiraj Bhattacharyya, Sourav Chakraborty, Yash Pote, Uddalok Sarkar, and Sayantan Sen. Testing self-reducible samplers. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 38, pages 7952–7960, 2024.
- [BGMV20] Arnab Bhattacharyya, Sutanu Gayen, Kuldeep S Meel, and NV Vinodchandran. Efficient distance approximation for structured high-dimensional distributions via learning. *Advances in Neural Information Processing Systems*, 33:14699–14711, 2020.
- [Can20] Clément L Canonne. A survey on distribution testing: Your data is big. but is it blue? *Theory of Computing*, pages 1–100, 2020.
- [Can22] Clément L Canonne. A short note on an inequality between kl and tv. *arXiv preprint arXiv:2202.07198*, 2022.
- [CCK<sup>+</sup>21] Clément L Canonne, Xi Chen, Gautam Kamath, Amit Levi, and Erik Waingarten. Random restrictions of high dimensional distributions and uniformity testing with subcube conditioning. In *Proceedings of the 2021 ACM-SIAM Symposium on Discrete Algorithms (SODA)*, pages 321–336. SIAM, 2021.
- [CCR<sup>+</sup>25] Deeparnab Chakrabarty, Xi Chen, Simeon Ristic, C Seshadhri, and Erik Waingarten. Monotonicity testing of high-dimensional distributions with subcube conditioning. In *Proceedings of the 57th Annual ACM Symposium on Theory of Computing*, pages 1019–1030, 2025.
- [CDKS20] Clement Canonne, Ilias Diakonikolas, Daniel Kane, and Alistair Stewart. Testing bayesian networks, 2020.
- [CDVV14] Siu-On Chan, Ilias Diakonikolas, Paul Valiant, and Gregory Valiant. Optimal algorithms for testing closeness of discrete distributions. In *Proceedings of the twenty-fifth annual ACM-SIAM symposium on Discrete algorithms*, pages 1193–1203. SIAM, 2014.
- [CFGM13] Sourav Chakraborty, Eldar Fischer, Yonatan Goldhirsh, and Arie Matsliah. On the power of conditional samples in distribution testing. In *Proceedings of the 4th conference on Innovations in Theoretical Computer Science*, pages 561–580, 2013.
- [Cla25] Chris Clark. Provider variance: Introducing exacto. `https://openrouter.ai/announcements/provider-variance-introducing-exacto`, October 2025. OpenRouter Announcement.
- [Cov99] Thomas M Cover. *Elements of information theory*. John Wiley & Sons, 1999.
- [CR14] Clément Canonne and Ronitt Rubinfeld. Testing probability distributions underlying aggregated data. In *International Colloquium on Automata, Languages, and Programming*, pages 283–295. Springer, 2014.
- [CRS15] Clément L Canonne, Dana Ron, and Rocco A Servedio. Testing probability distributions using conditional samples. *SIAM Journal on Computing*, 44(3):540–616, 2015.
- [CSZS25] Will Cai, Tianneng Shi, Xuandong Zhao, and Dawn Song. Are you getting what you pay for? auditing model substitution in llm apis. *arXiv preprint arXiv:2504.04715*, 2025.
- [CTLI25] Xiaoyu Chu, Sacheendra Talluri, Qingxian Lu, and Alexandru Iosup. An empirical characterization of outages and incidents in public services for large language models. In *Proceedings of the 16th ACM/SPEC International Conference on Performance Engineering, ICPE 2025*, pages 69–80. ACM, 2025.
- [CZZ24] Lingjiao Chen, Matei Zaharia, and James Zou. How is chatgpt's behavior changing over time? *Harvard Data Science Review*, 6(2), 2024.
- [DKKR24] Abhinav Dutta, Sanjeev Krishnan, Nipun Kwatra, and Ramachandran Ramjee. Accuracy is not all you need. In *Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024*, 2024.
- [EGD<sup>+</sup>24] Sabri Eyuboglu, Karan Goel, Arjun Desai, Lingjiao Chen, Mathew Monfort, Chris Ré, and James Zou. Model changelists: Characterizing updates to ml models. In *Proceedings of the 2024 ACM Conference on Fairness, Accountability, and Transparency*, pages 2432–2453, 2024.
- [FAHA22] Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. Gptq: Accurate post-training quantization for generative pre-trained transformers. *arXiv preprint arXiv:2210.17323*, 2022.
- [Fir24] Fireworks AI. How fireworks evaluates quantization precisely and interpretably, 2024. Fireworks AI Blog.
- [Gil08] Michael B Giles. Multilevel monte carlo path simulation. *Operations research*, 56(3):607–617, 2008.
- [Gil15] Michael B Giles. Multilevel monte carlo methods. *Acta numerica*, 24:259–328, 2015.
- [GLG24] Irena Gao, Percy Liang, and Carlos Guestrin. Model equality testing: Which model is this api serving? In *The Thirteenth International Conference on Learning Representations*, 2024.
- [GS02] Alison L Gibbs and Francis Edward Su. On choosing and bounding probability metrics. *International statistical review*, 70(3):419–435, 2002.
- [Hei01] Stefan Heinrich. Multilevel monte carlo methods. In *International Conference on Large-Scale Scientific Computing*, pages 58–67. Springer, 2001.
- [HKM<sup>+</sup>24] Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. Kvquant: Towards 10 million context length LLM inference with KV cache quantization. In *Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024*, 2024.
- [HT25] Horace He and Thinking Machines Lab. Defeating nondeterminism in LLM inference. *Thinking Machines Lab: Connectionism*, September 2025. `https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/`.
- [JHW18] Jiantao Jiao, Yanjun Han, and Tsachy Weissman. Minimax estimation of the $l_1$ distance. *IEEE Transactions on Information Theory*, 64(10):6672–6706, 2018.
- [LTT<sup>+</sup>24] Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Wei-Ming Chen, Wei-Chen Wang, Guangxuan Xiao, Xingyu Dang, Chuang Gan, and Song Han. Awq: Activation-aware weight quantization for on-device llm compression and acceleration. *Proceedings of machine learning and systems*, 6:87–100, 2024.
- [LWZZ24] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: faster inference of language models with dynamic draft trees. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, EMNLP 2024*, pages 7421–7432. Association for Computational Linguistics, 2024.
- [LYJ<sup>+</sup>24] Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen (Henry) Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. KIVI: A tuning-free asymmetric 2bit quantization for KV cache. In *Forty-first International Conference on Machine Learning, ICML 2024*, Proceedings of Machine Learning Research, pages 32332–32344. PMLR / OpenReview.net, 2024.
- [MKP25] Kuldeep S Meel, Gunjan Kumar, and Yash Pote. Distance estimation for high-dimensional discrete distributions. In *International Conference on Artificial Intelligence and Statistics*, pages 955–963. PMLR, 2025.
- [Nar20] Shyam Narayanan. On distribution testing in the conditional sampling model. *arXiv preprint arXiv:2007.09895*, 2020.
- [Qwe26] Qwen Team. Qwen3.5: Towards native multimodal agents, February 2026.
- [SV16] Igal Sason and Sergio Verdú. $f$-divergence inequalities. *IEEE Transactions on Information Theory*, 62(11):5973–6006, 2016.
- [VH14] Ramon Van Handel. Probability in high dimension. Technical report, Princeton University, 2014.
- [VV17] Gregory Valiant and Paul Valiant. An automatic inequality prover and instance optimal identity testing. *SIAM Journal on Computing*, 46(1):429–455, 2017.
- [ZLR<sup>+</sup>24] Yongchao Zhou, Kaifeng Lyu, Ankit Singh Rawat, Aditya Krishna Menon, Afshin Rostamizadeh, Sanjiv Kumar, Jean-François Kagy, and Rishabh Agarwal. Distillspec: Improving speculative decoding via knowledge distillation. In *The Twelfth International Conference on Learning Representations, ICLR 2024*. OpenReview.net, 2024.
- [ZYQ<sup>+</sup>25] Xiaoyuan Zhu, Yaowen Ye, Tianyi Qiu, Hanlin Zhu, Sijun Tan, Ajraf Mannan, Jonathan Michala, Raluca Ada Popa, and Willie Neiswanger. Auditing black-box llm apis with a rank-based uniformity test. *arXiv preprint arXiv:2506.06975*, 2025.

## A Comparison between TV and KL

The comparison between TV and KL has a long history in probability, statistics, and information theory [Cov99, GS02, SV16, Can22]. Here we sketch the aspects most relevant to our setting. We first recall several standard comparisons between total variation distance and KL divergence. A classical relation is Pinsker's inequality,

$$\mathrm{TV}(P, Q) \le \sqrt{\frac{1}{2}\mathrm{KL}(P \| Q)},$$

which shows that small KL divergence implies small TV distance. However, this relation is only one-sided and can be loose in several regimes. For example, two distributions may be arbitrarily close in TV while having infinite KL divergence if their supports do not match. Concretely, considering $P_{\varepsilon} = \mathrm{Bern}(\varepsilon)$, $Q = \mathrm{Bern}(0)$, we have

$$\mathrm{TV}(P_{\varepsilon}, Q) = \varepsilon, \quad \mathrm{KL}(P_{\varepsilon} \| Q) = +\infty.$$

This illustrates that KL is highly sensitive to support mismatch, whereas TV only charges the amount of probability mass on which the two distributions differ. Conversely, when two distributions are already very far apart, TV saturates at its maximum value $1$, while KL, being unbounded, can still reflect different degrees of separation.

The two quantities also differ in their operational meanings. TV admits the optimal coupling characterization

$$\mathrm{TV}(P, Q) = \inf_{\gamma \in \Gamma(P, Q)} \mathbb{P}_{(X, Y) \sim \gamma}[X \neq Y],$$

where $\Gamma(P, Q)$ denotes the set of all couplings of $P$ and $Q$. Equivalently, there exists a maximal coupling such that

$$\mathbb{P}[X = Y] = 1 - \mathrm{TV}(P, Q).$$

Thus, a statement such as $\mathrm{TV}(P, Q) = 0.01$ has a clear sample-level meaning: the two distributions can be coupled so that their samples are exactly identical with probability $0.99$. This makes TV particularly natural for measuring observable output-level discrepancy between two generative distributions.

TV also has a direct decision-theoretic interpretation. Consider the binary Bayesian testing problem where one first samples a hidden label $H \in \{0, 1\}$ uniformly at random, and then observes $X \sim P$ if $H = 0$ and $X \sim Q$ if $H = 1$. The minimum possible probability of error over all decision rules is

$$P_{\mathrm{err}}^{\star} = \frac{1 - \mathrm{TV}(P, Q)}{2}.$$

Thus, TV directly measures the distinguishability of two distributions. In other words, if two APIs are treated as black-box generators and we want to detect whether their output distributions differ, TV gives the fundamental statistical limit of distinguishability. A small TV implies that no black-box detector can reliably tell the two APIs apart from a single output sample, whereas a large TV implies that the two APIs are distinguishable with small Bayesian error.

Compared with TV, KL divergence and its variants are more widely used in empirical machine learning. For example, the cross-entropy loss used to train language models satisfies

$$\mathbb{E}_{X \sim P}[-\log Q_{\theta}(X)] = H(P) + \mathrm{KL}(P \| Q_{\theta}),$$

and perplexity is an exponential transformation of this average log-loss. Thus, standard language-model training can be viewed as minimizing a KL-type objective.

This popularity is partly due to two practical advantages. First, KL admits an exact chain rule under autoregressive factorization:

$$\mathrm{KL}(P \| Q) = \sum_{t=1}^{n}\mathbb{E}_{X_{<t} \sim P}\left[\mathrm{KL}\left(P_t(\cdot \mid X_{<t}) \| Q_t(\cdot \mid X_{<t})\right)\right].$$

Thus, a sequence-level KL decomposes into token-level terms that are directly accessible from prefix probabilities. Second, KL-based objectives are smooth and naturally compatible with gradient-based training. In contrast, TV is bounded and operationally meaningful, but it lacks an analogous chain rule and is less convenient as a direct differentiable loss.

## B Experimental details and additional results

This appendix records the experimental setup behind Figures 1–4: hardware and software (Appendix B.1), the synthetic validation of Algorithm 3 (Appendix B.2), the calibration of the noise parameter $\sigma$ (Appendix B.3), the empirical top-$k$ support size (Appendix B.4), and the construction and validation of the replay scoring oracle (Appendix B.5). It also gives the measurement and evaluation protocols of the case study (Appendices B.6 and B.7) and four additional measurements referenced from the main text: the dependence of the cross-engine distance on the sequence length (Appendix B.8), its dependence on the top-$k$ truncation (Appendix B.9), its dependence on the prompt (Appendix B.10), and the empirical cost of sample-only access (Appendix B.11).

### B.1 Setup

**Hardware and software.** All GPU experiments ran on single NVIDIA GH200 nodes (96GB HBM3e) of a shared SLURM-managed cluster, with toolchain `gcc 14.2.0` / `cuda 12.8` / `python 3.11.8`. The engine experiments use `vllm 0.19.1` (`enforce_eager=True`, prefix caching disabled) with `torch 2.10.0+cu128` and `transformers 5.7.0`, and `sglang 0.5.10.post1` (CUDA graph capture disabled) with `torch 2.9.1+cu128` and `transformers 5.3.0`, in isolated virtual environments; graph capture and prefix caching are disabled so that determinism properties of the measurement reflect the model computation rather than request-level caching. The attention-backend experiments of Figures 1 and 2 use HuggingFace Transformers (`torch 2.10.0+cu128`, `transformers 4.57.6`) with the PyTorch SDPA backend pinned to cuDNN, FlashAttention-2, or math, on Qwen3-0.6B, Qwen3-1.7B, Qwen3-8B, Qwen2.5-7B, and Qwen3-30B-A3B (a 30B mixture-of-experts model), all in bf16. Synthetic experiments run on CPU with NumPy, master seed 10.

**Synthetic hard instance.** We use the binary autoregressive lower-bound construction of Section 3.2: each sequence factors as $x = u \oplus z$ with $u \in \Sigma^r$ a block index and $z \in \Sigma^{n-r}$ a within-block leaf, and within each active block the discrepancy between $\pi$ and $\mu$ is concentrated at the final bit. Throughout the synthetic experiments we fix $n = 128$, $r = 12$ (the block-index length of Section 3.2; not a repetition count), $p_{\mathrm{active}} = 0.4$, $\alpha = 0.49$, giving $\mathrm{TV}(\pi, \mu) = 0.388$ by direct enumeration. The noisy oracle of Definition 3 is realized by adding zero-mean Gaussian noise of standard deviation $\sigma\sqrt{\hat{p}(1 - \hat{p})}$ to each realized next-token probability (deterministic transitions remain deterministic, and the average over repeated queries converges to the true probability); at $\sigma = 0$ this reduces to the exact prefix logit oracle of Definition 1. The perturbation is applied to the realized-token probability only (a scalar sketch of the vector oracle), and individual draws are left unclipped (they may leave $[0, 1]$), so the construction satisfies the unbiasedness and relative-variance conditions of Definition 3 exactly while relaxing simplex membership; the only guard is that the $r$-averaged probability is clipped to $[10^{-12}, 1]$ before the logarithm. The sample oracle is realized as the one-hot empirical frequency of resampled tokens.

**Cross-engine sampling protocol.** The shared input is the system prompt `"You are a helpful assistant."` followed by a user prompt, tokenized by the Qwen3 chat template to a 30-token prefix. Each side samples $N = 512$ continuations of length $n = 500$ in a single `generate` call ($B = N = 512$; top-$k = 20$, temperature 1, EOS suppressed for fixed-length sampling); the $\pi$ side (`vllm`) uses base seed 0 and the $\mu$ side (`sglang`) base seed 1, with an independent per-call seed offset for each repeated scoring pass. Sampling and scoring for one engine take place within a single engine session, since reloading kernels between passes can produce spuriously byte-identical repeats. The reference prompt is `"Tell me a story about a robot learning to paint."`; the cross-prompt experiment of Figure 3(b) repeats the identical protocol on five further prompts (an explanation, a history question, a literature summary, a Chinese-language explanation, and a coding task). We store $R = 16$ scoring passes per side for the reference measurement, $R = 64$ for the $n = 2000$ run, and $R = 128$ and $R = 32$ for the $B = 256$ and $B = 1024$ rescoring conditions of Appendix B.6.

**Repeat-axis hygiene.** Serving stacks batch queries internally, so consecutive scoring passes can share scheduler state and be serially correlated along the repeat axis: on the stored pools we measure short-lag autocorrelations of up to $\pm 0.08$ (`vllm`) and slow drift (`sglang`). All statistics computed along the repeat axis (variances, half-splits, level increments) are therefore evaluated after an independent uniform permutation of the repeats at each (trajectory, position) cell, and multilevel quantities are averaged over 20 such permutations. The permutation does not make dependent repeats independent: it makes them exchangeable, so that at the level of second moments the residual dependence is a common per-cell component, which cancels to leading order in the difference-based statistics used here (the half-split calibration of Appendix B.3 and the coupled level increments). The diagnostics are sensitive to this step: evaluating the same quantities in raw serving order inflates the variance ratios $\rho_{\ell}$ by roughly $2\times$ and the peak saving of Figure 4(a) from $\approx 1.3\times$ to $\approx 1.8\times$. The permutation is therefore part of the protocol; one dataset-specific exception is noted in Appendix B.7.

### B.2 Synthetic validation

**Exact-logit sanity check.** At $\sigma = 0$, Algorithm 1 reduces to a standard outer-trajectory Monte Carlo on the bounded estimator $R = (1 - \exp(L_{\mu} - L_{\pi}))_+$, with $\mathbb{E}[R] = \mathrm{TV}(\pi, \mu)$ by Lemma 1. Figure 5 plots the empirical mean absolute error against $1/\sqrt{N}$ and overlays the Gaussian-asymptotic reference $\sqrt{2/\pi}\sqrt{\mathrm{Var}(R)/N}$. The fitted slope is $-0.493$ against the theoretical $-0.500$, and the empirical curve sits slightly below the reference because $R \in [0, 1]$ has shorter-than-Gaussian tails. This confirms that the synthetic instance, the true-TV computation, and the estimator are mutually consistent before any noise is added.

**Multilevel depth and the variance-ratio diagnostic.** On the same instance with noise level $\sigma > 0$, the benefit of including each additional level of Algorithm 3 is captured by the empirical variance ratio

$$\rho_{\ell} := \frac{\mathrm{Var}[Y_{\ell}]}{\mathrm{Var}[Z_{\ell}]} = \frac{\mathrm{Var}(Z_{\ell} - Z_{\ell-1})}{\mathrm{Var}(Z_{\ell})},$$

Figure 5: Mean absolute error of Algorithm 1 on the synthetic hard instance at $\sigma = 0$ (exact logits), against $1/\sqrt{N}$, with $\mathrm{TV}(\pi, \mu) = 0.388$ known by enumeration. The dashed line is the Gaussian-asymptotic reference $\sqrt{2/\pi}\sqrt{\mathrm{Var}(R)/N}$. The fitted slope is $-0.493$ against the theoretical $-0.500$.

Figure 6: Mean absolute error against oracle-call budget for 1-, 2-, 3-, and 4-level instantiations of Algorithm 3 on the synthetic hard instance, at three noise levels $\sigma \in \{0.04, 0.5, 0.8\}$. Column titles report the variance ratio $\rho_{\ell}$ at each level of the deepest schedule.

where $Y_{ℓ}$ and $Z_{ℓ}$ are the coupled level-$ℓ$ increment and estimator defined in (12)–(16). When $ρ_{ℓ} \ll 1$, the cheaper level $ℓ - 1$ provides an essentially free variance reduction at level $ℓ$; when $ρ_{ℓ}$ is of order one, level $ℓ - 1$ adds cost without reducing variance and should be dropped. Figure 6 sweeps $σ ∈ \{0.04, 0.5, 0.8\}$ across four schedule depths under matched query budget, with $ρ_{ℓ}$ for each level reported in the column titles. All schedules converge to the shared $r = 256$ target at every $σ$ (its residual bias sets the error floor visible at $σ = 0.5, 0.8$), and the empirical winner tracks $ρ_{ℓ}$ throughout: at $σ = 0.04$ all $ρ_{ℓ} < 0.02$ and the deepest (4-level) schedule matches the accuracy of the single-level estimator at $r = 256$ with roughly $7×$ less budget; as $σ$ grows, $ρ_1$ rises past $1$ and the optimal depth shrinks. Since $ρ_{ℓ}$ is measurable on a small calibration sample, the depth can be chosen before the estimation budget is spent; the pilot protocol of Appendix B.7 operationalizes this on real data.

### B.3 Calibration of the noise parameter $\sigma$

The parameter $\sigma^2$ of Definition 3 is the relative variance of a single oracle output against the *true* prefix-conditional distribution $p$. On a real model, $p$ is unavailable, so we substitute an empirical proxy and correct for its residual noise. On a cache of $R_{\max}$ repeated queries at each of a large sample of (trajectory, position) cells, we split the repeats into two disjoint halves $A$ and $B$ of size $R_{\mathrm{half}}$, let $\hat{p}_{r,A}$ be the average of the first $r$ repeats of $A$ and $\hat{p}_B$ the full average over $B$ (both unbiased, and approximately independent; see Appendix B.1), and use the fact that, by Lemma 6, to leading order

$$\mathbb{E}\left[\chi^2(\hat{p}_{r,A} \| \hat{p}_B)\right] \approx \sigma^2\left(\frac{1}{r} + \frac{1}{R_{\mathrm{half}}}\right).$$

The $\chi^2$ statistic is evaluated on the union of the top-$k$ sets across repeats, so it includes probability mass that moves across the truncation boundary between calls. Measuring the left-hand side, averaging over cells, and dividing by the prefactor yields one $\sigma^2$ estimate per averaging depth $r$; if the noisy-oracle model holds, these estimates must coincide. On `Qwen3-0.6B` with $R_{\max} = 248$ ($100 \times 500$ cells, $r \in \{1, 2, 4, 8, 16, 32, 64, 124\}$) the eight estimates agree within $\pm 15\%$, indicating that $\sigma^2$ is a property of the serving configuration rather than an artifact of the chosen depth. The five-model measurement of Figure 1(a,c) applies the same estimator with $r = 1$ on $1,500$ subsampled cells per configuration, under the two batching conditions defined there: *isolated* (the query alone in a fixed batch, on a warmed-up model) and *served* (the query batched with other, varying concurrent requests within a serving session).

Two remarks on the functional. First, the union-support $\chi^2$ is the conservative choice: a variant restricted to the probability of the realized token only, which measures the noise the estimator experiences on shared support, is smaller (by about $3\times$ at $k = 20$ on `Qwen3-0.6B`); the theorems consume the conservative value. Second, single-call deviations are heavy-tailed (excess kurtosis $\approx 9$; Figure 1(b)), so variance-type aggregation across cells is essential; median-type aggregates measure the width of the central peak and underestimate $\sigma^2$ by roughly $4\times$. The distribution across cells is also heavy-tailed: at $k = 20$, the 99th percentile of the per-cell estimate is roughly $12\times$ the mean and the largest observed cell is roughly $100\times$, so a worst-case per-prefix bound is correspondingly larger than the averages reported here.

### B.4 Empirical top-$k$ support size

The bounds in the introduction are stated in terms of the support size $K$ of the next-token distribution. When the API exposes a stated top-$k$ parameter, the relevant $K$ is the union of per-call top-$k$ sets across the $r$ repeated queries used at a fixed prefix; nondeterminism in which tokens reach the truncation threshold can make this union strictly larger than $k$. Figure 7 measures the union size at $k = 20$ on all five models over $r$ up to $64$: the union exceeds the stated $k$ by 3–5% on the dense models and by $\sim 10\%$ on the MoE (whose expert routing perturbs the truncation boundary), and endpoints for $k = 5$ and $k = 100$ lie in the same 3–10% range. The per-cell tails are moderate as well: the 99th-percentile union stays below $1.2k$ on the dense models and $1.35k$ on the MoE, and the largest union observed in any cell is $1.75k$. The practical $K$ is therefore comparable to the API-exposed $k$ and far below $2k$.

Figure 7: Mean empirical top-$k$ support union $|\bigcup_{i \le r} \text{top-}k(i)|/k$ against the number of repeated queries $r$ at a fixed prefix ($k = 20$; $1,500$ (trajectory, position) cells per model). Across five models the union exceeds the stated $k$ by at most $\sim 10\%$, far below $2k$.

### B.5 The replay scoring oracle

**Construction.** Given a production engine and a sampled trajectory $X$, the case study requires an oracle whose output is distributed as the engine's *own* next-token distribution at every prefix of $X$. We obtain one in three steps. *(i)* Trajectories are sampled natively as in Appendix B.1. *(ii)* A per-request logit processor forces each sampling step to the corresponding token of $X$ (teacher forcing), so the engine decodes along $X$ through its ordinary decode path; the processor records the step's top-$k$ log-softmax *before* the forcing is applied, since log-probabilities returned by the engine are computed after the processor and are contaminated by it. *(iii)* The captured top-$k$ log-probabilities are renormalized over the top-$k$ set, giving one unbiased draw of the next-token distribution; $r$ independent replays give $r$ approximately i.i.d. draws (Appendix B.1 measures the serial correlation across passes). Because the replayed computation matches generation position-by-position (same decode kernels, same batch shape), the replay oracle scores the same distribution the engine samples from.

**Validation.** Three checks confirm the construction. The forcing is exact: the rate at which an engine assigns zero mass to its own sampled token is $0$ under replay scoring. The captured values agree with the log-probabilities observed at sampling time to $\sim 4 \times 10^{-5}$. Repeated replays under the sampling-time batch shape agree to a per-call relative standard deviation of $\sigma \approx 3 \times 10^{-4}$, more than three orders of magnitude below the distances we report.

**Sequence-level scoring APIs are biased.** The engines' sequence-level log-probability API scores an entire given sequence in one call and is the interface a practitioner would reach for first. It is not faithful to the sampling distribution: its execution path and tie-breaking differ from those of generation. On the same trajectories, it assigns zero mass to 37% of `sglang`'s own sampled trajectories (0.6% for `vllm`; both rates are 0 under replay scoring), and it systematically compresses the shared-support log-probability differences; the net effect moves the estimated TV from $0.586$ to $0.550$ (Figure 8). This failure is a bias rather than noise (its repeat variance is $\sim 10^{-8}$ and does not accumulate along the sequence), so black-box TV measurements must verify that the scoring path matches the generation path, which the replay construction provides.

Figure 8: Self-scoring faithfulness of two scoring interfaces. Because oracle noise at this condition is small, a faithful scoring oracle should almost never assign zero mass to a token the engine itself just sampled. Under replay scoring the rate is $0$ for both engines; under the sequence-level log-probability API it is $0.6\%$ for `vllm` and $37\%$ for `sglang`, a deterministic bias (repeat variance $\sim 10^{-8}$) caused by the mismatch between the scoring and generation paths. The net effect moves the estimated cross-engine TV from $0.586$ (replay) to $0.550$ (sequence API).

### B.6 Case-study measurement protocol

**Estimator decomposition.** The plug-in estimator $\hat{Z}$ of (12) splits at the trajectory level into the two components shown in Figures 3 and 9. If both engines assign positive $r$-averaged mass to every sampled token of the trajectory, then $\hat{Z} = \tanh(|\log \hat{\pi}_r - \log \hat{\mu}_r|/2)$ (the *shared-support log-probability difference*); if at least one position receives zero mass from one engine's $r$-averaged top-$k$, then $\hat{Z} = 1$ exactly (the *support mismatch* component, on which the empirical KL divergence is $+\infty$). At the reference condition, the mismatch component accounts for $0.29$ of the $0.586$ estimate at $n = 500$; its growth with sequence length is shown in Appendix B.8.

**Symmetric scoring.** The mixture representation gives $\mathbb{E}_{X \sim \pi}[\hat{Z}] + \mathbb{E}_{X \sim \mu}[\hat{Z}] = 2\,\mathrm{TV}(\pi, \mu)$ in the exact limit, so averaging the two one-sided expectations cancels the second-order bias that either incurs alone. All reported distances use this symmetric average, with one exception noted in Table 2; on the reference data the two one-sided estimates differ from their mean by at most $\pm 0.011$ ($\sim 2\%$), and the residual effect of the averaging depth ($r = 8$ against a held-out deep reference) is $\sim 0.002$.

**Serving-condition rescoring.** The rescoring experiments of Section 5 keep the trajectories and the engines fixed and change only the scoring-time batch construction: the $N = 512$ targets are partitioned into fixed batches of size $B \in \{256, 1024\}$ (padding sequences complete the batch at $B = 1024$), with the batch composition independently resampled at every repeat, and both scoring-side truncations $k \in \{20, 100\}$ stored; the reported rescoring values and the multilevel evaluation of Appendix B.7 use the $k = 100$ readout. Because the trajectories remain those of the sampling condition, the estimand of a rescoring dataset is $\frac{1}{2}\mathbb{E}_{X \sim \pi}[\hat{Z}] + \frac{1}{2}\mathbb{E}_{X \sim \mu}[\hat{Z}]$ with the oracles evaluated at batch size $B$; it is not $\mathrm{TV}(\pi_B, \mu_B)$, which would require resampling the trajectories under each condition. Holding the trajectory measure fixed makes the comparison a controlled one, in which only the scoring oracle changes. The resulting oracle noise is a property of the condition: at $B = 256$, `vllm`'s scheduler is active and its oracle carries $\sigma = 0.019$ while `sglang`'s repeats are bit-identical; at $B = 1024 \ge N$ the noise is small for both engines ($\sigma \le 0.006$).

### B.7 Multilevel evaluation protocol

Figure 4 evaluates the multilevel schedule of Algorithm 3 under a protocol in which every quantity the method needs is estimated from the data it would see. The first $P = 64$ trajectories serve as a pilot whose queries count against the budget; the pilot estimates per-level variances and biases, selects among all schedules of at most four levels on a fixed grid of repetition counts, and allocates samples across the selected levels proportionally to $\sqrt{V_{\ell}/r_{\ell}}$. Reported curves average over 40 independent pilot draws and 20 repeat-axis permutations (Appendix B.1). RMSE is computed analytically per configuration: the bias of each level is measured against a deep reference built from a held-out half of the stored repeats (floored at its paired standard error), and variances are taken from the full data, so the pilot affects selection only; budget points beyond the stored cache ($6.6 \times 10^7$ queries per side) extrapolate the $1/N$ variance scaling around the measured bias floors. The pilot's queries are recycled into the final estimate; a replay-based control (300 simulations per budget) shows that recycling introduces no detectable selection bias (both arms carry the same plug-in bias of the selected level) while improving RMSE by $\approx 45\%$ at small budgets.

| **Dataset (condition)** | **$\theta$** | **RMSE ratio** | **Peak saving** |
|---|---|---|---|
| Engine pair, $n = 2000$ (sampling condition) | $0.68$ (one-sided) | $0.80$ | $4.4\times$ |
| Engine pair, $B = 256$ rescoring | $0.363$ | $0.91$ | $1.5\times$ |
| Engine pair, $B = 1024$ rescoring | $0.423$ | $1.00$ | — |

Table 2: Multilevel evaluation on the case-study datasets. $\theta$ is the estimand of the dataset (a TV only for the sampling-condition rows; Appendix B.6); the RMSE ratio is the minimum, over budgets, of the pilot-chosen multilevel RMSE divided by the pilot-chosen single-level RMSE (values below 1 favor multilevel); the peak saving is the equal-accuracy budget ratio against the pilot-chosen single level (the same baseline as the RMSE ratio; Figure 4(a) additionally reports the saving against the stronger hindsight-best family). The $n = 2000$ dataset is scored one-sided; the identity of Appendix B.6 bounds the deviation from the symmetric value. Multilevel helps where the oracle carries averageable noise and degrades to a single level where the oracle is deterministic ($B = 1024$).

Two baselines are reported. The *pilot-chosen single level* is given the same pilot information and must likewise pick one repetition count; the *hindsight-best single-level family* is the pointwise lower envelope of all fixed single-level curves (the dashed family in Figure 4(a)), which no realizable procedure can attain. The headline saving of $\approx 1.3\times$ in the main text is measured against the latter, stronger baseline; against the pilot-chosen single level the peak saving on the same dataset is $\sim 4.4\times$. Table 2 summarizes the three case-study datasets under this protocol. The $n = 2000$ dataset evaluates the schedule on the $\pi$-side arm of the estimator: the full estimator is the average of the two one-sided arms, and the multilevel schedule operates on the repeat axis within each arm, so arm-level comparisons carry over to the full estimator. The degenerate row is informative: at $B = 1024$ both oracles are nearly deterministic, so there is no noise for a multilevel schedule to average and the pilot correctly degrades to a single level (this row is evaluated in serving order: its residual deviations are rare, serially clustered serving-state switches rather than per-query noise, and a repeat-exchangeable permutation would misread them as averageable). A mismatch-dominated distance degenerates for a structural reason: a trajectory locked at $\hat{Z} = 1$ carries no repeat variance, so repetition and multilevel schedules have nothing to average, and at tight truncations, where mismatch dominates the distance (Appendix B.9), multilevel offers no gain.

### B.8 Dependence on the sequence length

A separate campaign repeats the reference configuration with declared length $n = 2000$. It gives $0.541$ at $n = 500$, against the reference value $0.586$, and $0.677$ at $n = 2000$, where the support-mismatch component covers 48% of trajectories.

Figure 9: The cross-engine TV depends strongly on the API top-$k$ truncation ($n = 500$; sampling and scoring use the same truncation). As $k$ grows from 5 to 100 the estimate falls from $0.86$ to $0.45$: the support-mismatch component (gray; empirical KL = $\infty$) collapses from $0.73$ to $0.06$, while the shared-support log-probability difference (purple) grows from $0.13$ to $0.39$.

The gap to the reference value traces to `sglang`'s admission policy: it reserves KV cache at the declared length, and $512 \times 2000$ tokens do not fit one GH200 (112 KiB per token, $\approx 111$ GB), so its running batch is smaller from the first decode step and differs again between the sampling and scoring passes. Its rate of assigning zero mass to its own sampled tokens, $0$ in the reference campaign, is here $19\%$ of trajectories at $n = 500$ and $52\%$ at $n = 2000$. `vllm` is unaffected: its trajectories agree bit-for-bit with the reference campaign over the first 500 tokens.

The $n = 2000$ values are therefore specific to this campaign, and part of the mismatch component reflects the scoring-environment split rather than the engine difference. The multilevel evaluation of Table 2 is unaffected, since its estimand is defined by the campaign's own oracles.

### B.9 Dependence on the top-$k$ truncation

The cross-engine distance is a property of the served distribution at a stated API truncation. Resampling and rescoring the reference configuration at top-$k \in \{5, 20, 100\}$ (the same truncation used for sampling and scoring) moves the estimate from $0.86$ to $0.59$ to $0.45$ at $n = 500$: the support-mismatch component collapses from $0.73$ to $0.06$ as the truncation loosens, while the shared-support component grows from $0.13$ to $0.39$ (Figure 9). A substantial part of the distance at tight truncations therefore consists of probability mass moving across the truncation boundary; since the three measurements do not exhibit a plateau, we do not extrapolate a truncation-free limit, and we report cross-engine distances at a stated top-$k$; larger values of $k$ reduce the truncation-sensitive component.

### B.10 Prompt dependence and token confidence

Figure 3(b) shows the cross-engine distance varying from $0.37$ (code) to $0.59$ (story) across prompts. A comparison of the two extremes suggests that this variation is largely attributable to the token-confidence profile of the content rather than to prompt-specific engine behavior (Figure 10). The per-token log-probability differences of the two prompts belong to the same distribution family, the code prompt being only $\sim 21\%$ narrower ($\sigma_{\Delta} = 0.040$ against $0.051$); the code prompt concentrates its sampled-token probabilities near $1$ (mean $0.70$ against $0.54$); and after binning per-token differences by the token probability $\hat{p}$, both prompts fall on a single curve $\sigma(\Delta \mid \hat{p}) \approx 0.09(1 - \hat{p})$. On this pair of prompts, per-token engine disagreement is a function of token confidence alone, with the prompt entering only through its confidence profile: high-confidence tokens both disagree less and sit far from the truncation boundary (making support mismatch rare), so high-confidence content is smaller in both components. We report this as a suggestive observation from the two extreme prompts rather than a validated mechanism.

Figure 10: Why the cross-engine distance varies with the prompt (story vs. code; positions where both engines retain the sampled token). (a) The per-token log-probability differences $\Delta_t$ of the two prompts belong to the same distribution family; code is $\sim 21\%$ narrower ($\sigma_{\Delta} = 0.040$ vs. $0.051$). (b) Sampled-token probabilities: the code prompt concentrates near $\hat{p} \approx 1$ (mean $0.70$ vs. $0.54$). (c) Binning $\Delta_t$ by token probability, both prompts follow one curve $\sigma(\Delta \mid \hat{p}) \approx 0.09(1 - \hat{p})$: on this pair of prompts, per-token disagreement is a function of token confidence alone, with the prompt entering only through its confidence profile.

### B.11 The cost of sample-only access

The access hierarchy of the introduction has a direct empirical counterpart. On the synthetic instance, running the same estimator with the three oracles of Definitions 1–3 shows exact-logit access converging at the clean Monte Carlo rate (fitted slope $-0.50$), sample access converging markedly more slowly (slope $-0.32$), and noisy-logit access interpolating between them as $\sigma^2$ varies; at RMSE $0.05$, sample access requires roughly $600\times$ more queries than logit access, and the gap widens with the accuracy requirement (Figure 11). On the real engine data the cost is more extreme: the median per-sequence minimum realized-token probability is $\sim 8 \times 10^{-4}$, so resolving every token from samples requires $\gtrsim 10^3$ resamples per position, and a naive fixed-$r$ product estimator recovers only $0.16$ of the replay-oracle value $0.586$ even at $2.5 \times 10^5$ resamples per sequence. When the distributional difference lies partly on low-probability tokens, logit access is necessary in practice.

Figure 11: Logit versus sample access: the same estimator run with different oracles on the synthetic hard instance (true TV = $0.388$ by enumeration; 64 repetitions per point). Exact-logit access (Definition 1) converges at the Monte Carlo rate (slope $-0.50$); sample access (Definition 2) converges more slowly (slope $-0.32$); noisy-logit access (Definition 3, $\sigma \in \{0.04, 0.16, 0.5\}$) interpolates between them. At equal RMSE $0.05$, sample access requires $\approx 600\times$ more queries.
