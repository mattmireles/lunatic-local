# Gumbo: Gumbel Optimized High-Temperature Speculative Sampling

> **Paper metadata**
>
> - **Authors:** Jonah Wonkyu Yi, Daniel Y. Fu, Yu-Xiang Wang
> - **Venue/status:** Accepted at NeurIPS 2026
> - **Published:** arXiv 2026-12-28
> - **Identifier:** arXiv:2612.44440v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.44440v1)
> - **Ingest source:** `README/Papers/pdfs/gumbo-gumbel-optimized-high-temperature-speculative-sampling.pdf` ([PDF](https://arxiv.org/pdf/2612.44440v1))
> - **Source SHA-256:** `480476201e03d91185888db08920c45ac85d9c158cc4c531d907b5d756d857e0`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Zero Entropy Speculative Decoding](./zero-entropy-speculative-decoding.md) — Contrast shared random draws with equality in distribution.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Coupling without Communication and Drafter-Invariant Speculative Decoding](./coupling-without-communication-and-drafter-invariant-speculative-decoding.md) — cited in references (DOI 10.1109/isit63088.2025.11195663)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (DOI 10.18653/v1/2024.emnlp-main.422)

---

# GUMBO: GUMBEL OPTIMIZED HIGH-TEMPERATURE SPECULATIVE SAMPLING

**Jonah Yi**<sup>1,2</sup> **Daniel Y. Fu**<sup>1,2</sup> **Yu-Xiang Wang**<sup>1</sup>

<sup>1</sup>University of California, San Diego <sup>2</sup>Together AI

```
{jwy010,danfu,yuxiangw}@ucsd.edu
```

## Abstract

Speculative sampling is a widely used method for losslessly accelerating Large Language Model (LLM) inference. State-of-the-art speculative sampling methods (e.g. EAGLE series) use a dynamic draft tree where the draft tree structure is adjusted based on context with drafter temperature implicitly set to _T_ = 0, i.e. greedy drafting. However, greedy drafting performs poorly as the temperature of the target model increases. Moreover, we show that naively instantiating the dynamic draft-tree with drafter temperature _T >_ 0 leads to an incorrect distribution. Exact fixes exist, but naively recovering the reranked draft distribution is computationally prohibitive, requiring $O(|V|^k)$ computation, where $V$ and $k$ denote vocabulary and number of child nodes. We address these limitations by introducing GUMBO, a new speculative sampling algorithm designed for high-temperature settings that uses only $O(|V|)$ compute. GUMBO is _drafter-invariant_ in that it does not require the draft distribution during verification. Additionally, GUMBO increases the average acceptance length and speedup by expanding and reranking the dynamic draft tree based on Gumbel scores rather than draft probabilities. At the heart of GUMBO is a multi-draft generalization of the communication-free coupling principles and Gumbel sampling of Daliri et al. [8], which is of independent interest. Replacing EAGLE-3’s speculative sampler with GUMBO results in up to a +20.5% increase in speedup at a temperature of 1.0 across four models and five datasets, without altering the draft model.

## 1 Introduction

Speculative sampling is a popular method for losslessly accelerating LLM inference [14, 22, 28, 32, 33]. It samples draft tokens using a smaller draft model during the drafting stage, then chooses to accept or reject each of these tokens _in parallel_ using the original target model during the verification stage [4, 14, 27]. Speedup is determined by the amount of draft tokens accepted, and to maximize this speedup, methods aim to improve the average amount of tokens accepted (i.e. average acceptance length) [3, 14, 16].

**Notations.** We use _V_ to denote the vocabulary and _|V|_ to denote the vocabulary size. _x_ and _y_ denote the draft and target token. _pv_ := _p_ ( _v_ ) and _qv_ := _q_ ( _v_ ) are shorthand for _y_ = _v_ and _x_ = _v_ where _x_ and _y_ are drawn from the draft and target distribution. _G_ = ( _Gv_ ) _v∈V_ denotes Gumbel noise with _Gv_ i.i.d. _∼_ Gumbel(0 _,_ 1). _L_ denotes the maximum number of accepted tokens in a speculative step. _k_ denotes the branching factor.

The temperature _T_ of the target or drafter perturbs the corresponding target distribution _p_ or draft distribution _q_ to be sharper or flatter [24]. To avoid notational clutter, we write _p_ and _q_ instead of _pT_ and _qT_ , except when needed to be made explicit, e.g. _pT_ =1.0. Note that when sampling tokens in a greedy setting ( _T_ = 0.0), instead of perturbing the distribution with temperature and sampling, greedy sampling [16] finds the argmax or argmax top-k of the logits instead (Algorithm 8).

**Naive verification in speculative sampling and greedy drafting.** In its simplest form, the drafting stage involves a recursive sampling of the drafter _q_ (next token _|_ prefix), which generates draft tokens _xt_ +1 _, ..., xt_ + _L_ starting from the current frontier prefix = _x≤t_ . Verification then samples _yt_ + _ℓ ∼ p_ (next token _|x<t_ + _ℓ_ ) for _ℓ_ = 1 _, ..., L_ in parallel and accepts every _yt_ + _ℓ_ until the first _ℓ_ such that _yt_ + _ℓ̸_ = _xt_ + _ℓ_ . When the draft distribution _q_ is greedy, i.e., one token has probability 1, all others 0, this naive acceptance rule is optimal.

**Speculative sampling, enhanced acceptance rate, and coupling.** When _q_ is not greedy, however, this naive verification approach can be strictly improved by “speculative sampling” – a rejection-sampling-like idea introduced by Leviathan et al. [14], i.e., accept _yt_ + _ℓ_ = _xt_ + _ℓ_ if _q_ ( _xt_ + _ℓ|x<t_ + _ℓ_ ) _≤ p_ ( _xt_ + _ℓ|x<t_ + _ℓ_ ), otherwise reject with probability 1 _− p_ ( _xt_ + _ℓ|x<t_ + _ℓ_ ) _/q_ ( _xt_ + _ℓ|x<t_ + _ℓ_ ) and sample _yt_ + _ℓ_ from a residual distribution _p_<sup>_′_</sup> ( _x_ ) = _norm_ ( _max_ (0 _, p_ ( _x_ ) _− q_ ( _x_ ))).

To see the latter is better for non-greedy _q_ , consider the case when _p_ = _q_ = uniform( _V_ ). The naive verification accepts with probability 1 _/|V|_ , while speculative sampling accepts with probability 1.

The key idea behind speculative sampling is to not sample _yt_ + _ℓ_ independently from _p_ (next token _|x<t_ + _ℓ_ ), but rather sample it from a conditional distribution _π_ ( _y|x_ = _xt_ + _ℓ_ ) where _π_ is a joint distribution of two random variables _x, y_ satisfying $\pi(y) = \sum_x \pi(x,y) = p(\text{next token} \mid x_{<t+\ell})$ and $\pi(x) = \sum_y \pi(x,y) = q(\text{next token} \mid x_{<t+\ell})$. This is known as a _coupling_ . The naive verification approach chooses _π_ ( _x, y_ ) = _q_ ( _x_ ) _p_ ( _y_ ), while speculative sampling implicitly uses the _optimal_ joint distribution _π_ such that _π_ ( _x_ = _y_ ) (i.e., the acceptance probability by the naive verification) is maximized. Specifically, the optimal acceptance probability _π_ ( _x_ = _y_ ) = 1 _−_ TV( _p, q_ ).

Notice that if the drafter _q_ is greedy (one can always make any drafter _q_ greedy by choosing temperature = 0) then the naive approach that takes _x_ = _qgreedy, y ∼ p_ and accepts if _y_ = _x_ is trivially optimal, but the TV( _p, qgreedy_ ) might be significantly larger than TV( _p, q_ ) especially when the target _p_ has higher entropy.

**High temperature settings.** The higher entropy setting matters in practice because several workloads rely on stochastic decoding to generate diverse candidates, including RL rollouts, self-consistency, test-time search, best-of-N generation, and synthetic-data generation. For example, InstructGPT [23] used _T_ = 1 for PPO rollouts, Self-Consistency [30] samples multiple independent reasoning paths, and the ReAct [34] evaluation includes a CoT-SC baseline that samples 21 trajectories at _T_ = 0.7. These examples establish the practical relevance of stochastic decoding, although they do not imply that every such workload has high token-level entropy.

**Greedy dynamic draft trees.** State-of-the-art (SOTA) speculative sampling methods go well beyond a single chain of draft tokens. A common configuration is to use greedy drafting to build a draft tree with branching factor _k_ , then dynamically prune the draft tree so the total number of tokens to verify in parallel is bounded by _N_ [16–18, 35]. The dynamic pruning is done by a reranking algorithm that reorders draft tokens based on draft probability [16]. This approach, which we call the _dynamic draft tree with greedy drafters_ , is implemented on SGLang and appears in subsequent extensions that adapt the draft-tree depth dynamically [2, 37], as well as in speculative decoding methods that orthogonally improve drafting and verification [10, 31, 36].

**“Why greedy drafting?”** Existing work does not fully explain why SOTA speculative samplers use greedy drafting rather than the original speculative sampling method, which is more general and can achieve a higher acceptance probability. One hypothesis is that the practical workloads involve target distributions _p_ that are mostly low-entropy and nearly greedy — but the stochastic workloads above show that is not always the case. Another hypothesis is that it is more difficult to derive the corresponding optimal coupling that is compatible with “dynamic draft trees”.

We investigate these two hypotheses. In Section 2.1, we confirm (by theory and simulated experiments) that when the target temperature increases, dynamic draft trees with greedy drafters perform significantly worse. We show greedy drafting’s acceptance rate is bounded by the target model’s maximum probability, which naturally decreases with temperature (Proposition 2).

In Section 2.2, we show that speculative sampling with a non-greedy drafter and dynamic draft trees are not compatible. In order to implement the original speculative sampling algorithm, we need the full probability distribution of every draft token in the draft-tree. They are easy to obtain if the draft tree is not pruned [1, 3, 15], but become more complex if the tree is dynamically pruned using modern techniques. We prove that it takes $O(|V|^k)$ time to compute them by naive exact enumeration (Proposition 4). On the other hand, if we ignore this issue and simply run speculative sampling with the drafter probability naively, then we are no longer sampling from the correct target distribution (Section 2.2).

**A summary of our results.** We introduce GUMBO — a new speculative sampler that uses a different “coupling” method inspired by the Gumbel-softmax trick (see Figure 1). The “drafter-invariant” property of GUMBO allows us to use any temperature _T >_ 0 in the drafting distribution _q_ while retaining the statistical and system benefits of dynamic draft trees. The samples remain _provably correct_ in sampling from the target distribution while using only _O_ ( _|V|_ ) computation. The implementation of GUMBO is almost identical to the greedy drafting, and is therefore deployable in existing systems with minimal changes.

GUMBO is supported by strong theoretical guarantees and thorough empirical evaluation.

- **Theory:** In Section 3, we analyze the properties of _k_ -draft GUMBO.

   - **GUMBO verification** We show that the _k_ -draft GUMBO drafting distribution is equivalent to a Plackett-Luce distribution (a.k.a.“exponential races”) which allows us to write the exact acceptance probability in an analytical form. The formula can then be computed explicitly using a dynamic programming algorithm. Unlike in greedy-sampling where the acceptance probability is capped at $\max_{\text{distinct }\{w_1,\ldots,w_k\}} \sum_{i\in[k]} p(w_i)$, the acceptance probability of _k_ -draft GUMBO monotonically increases as _k_ increases and can reach 1 if (1) _p_ = _q_ or (2) _k_ = _|V|_ .

   - **– Optimal verification** We also characterize the optimal coupling of the _k_ -draft GUMBO proposal distribution, which is a solution to a certain max-flow/min-cut problem over the Plackett-Luce Top- _k_ set [11]. This generalizes the results of Daliri et al. [8] for _k_ = 1 and the results of Sun et al. [28] from i.i.d. sampling to sampling without replacement. Through simulation, we show that simple _k_ -draft GUMBO verification is only slightly suboptimal compared to the computationally infeasible optimal coupling, and that for moderate _k_ it often gives higher acceptance probability compared to the optimal SpecTr [28] that uses the i.i.d. _k_ -drafts.

- **Experiments:** We implement GUMBO in production-level LLM inference systems and conduct a thorough empirical evaluation. These results are reported in Section 4. Specifically:

   - **Performance in high-temperature:** We show that GUMBO improves the acceptance rate in high-temperature settings compared to EAGLE-3 and speeds up LLM inference by up to +20.5% and outperforms EAGLE-3 across 13/20 settings (four models and five datasets) when the temperature is 1.0.

   - **Performance in SGLang:** By integrating GUMBO into SGLang, we show GUMBO’s compatibility with a production inference framework and improved performance relative to EAGLE-3.

**Related work:** Our work builds upon numerous existing works on speculative decoding [8, 14–17, 28]. Specifically, the Gumbel sampling method and its draft-invariance property were first introduced by Daliri et al. [8], then generalized to multi-draft variants by Rowan et al. [26] and Kobus and Gunduz [12]. The approach of Rowan et al. [26] is very different from ours as it uses i.i.d. drafts. Our k-draft GUMBO is essentially the same as the “exponential races speculative decoding” (ERSD) method in [12] due to the equivalence of Gumbel Top- _K_ and exponential races. Our main theoretical contribution is an exact formula of the acceptance rate for _k ≥_ 1 rather than conservative bounds.

Beyond Gumbel sampling, Hu et al. [11] studied the optimal _k_ -draft speculative decoding, which generalizes the optimal transport-framework of Sun et al. [28] by also considering “without replacement” sampling. Our characterization of the optimal coupling for GUMBO (Theorem 12) follows their max-flow/min-cut formulation. Their method has a higher acceptance rate than ours, but is more computationally complex to implement. In particular, the optimal method is not drafter-invariant and, outside of special cases (the objective function is q-convex), requires exponential (in _k_ ) time to compute, whereas GUMBO’s drafter-invariant coupling requires only _O_ ( _|V |_ ) time. To the best of our knowledge, we are the first to enable non-greedy drafting with dynamic draft trees [16] while maintaining both efficiency and correctness. On the system front, we are also the first to integrate a drafter-invariant speculative decoding method into a realistic LLM inference tool [38].

Figure 1: Visual representation of GUMBO. GUMBO drafting samples its draft tokens using the Gumbel-max top- _k_ of the draft distribution with presampled Gumbel noise, the dynamic draft tree reranks draft tokens based on their softmax Gumbel score, and GUMBO verification accepts the draft token which is the Gumbel-max of the target distribution (or rejects all the draft tokens and samples the Gumbel-max token instead) using the target distribution and the same Gumbel noise used for GUMBO drafting. Note that GUMBO verification does not require the draft distribution.

## 2 Limitations of greedy drafting and dynamic draft trees

In this section, we explore the limitations of greedy drafting (Section 2.1) and drafting with temperature in dynamic draft trees (Section 2.2). We show that greedy drafting causes speculative samplers to perform worse as temperature increases, but drafting with temperature using dynamic draft trees and naively recovering the draft distribution is computationally infeasible because it requires $O(|V|^k)$ computational operations to maintain losslessness.

### 2.1 Limitations of greedy drafting

As shown in Algorithm 9, the greedy drafting verification algorithm’s acceptance rate is only dependent upon the target probability of the draft token. This dependence leads to greedy drafting’s probability of acceptance being bounded by the maximum probability of the target distribution. As temperature increases, the distribution becomes flatter and the upper bound of a probability naturally decreases. Thus, the upper bound of acceptance rate for greedy drafting is bound to decrease as temperature increases as well.

Figure 2: Comparing greedy drafting and GUMBO across temperature and TV distance.

**Proposition 1.** _Assume Algorithm 9 verifies distinct draft candidates x_ 1 _, . . . , xk under target distribution p. Then the unconditional probability that the algorithm accepts any draft candidate satisfies_ $\Pr[\text{Flag} = \text{True}] \le \max_{\text{distinct }\{w_1,\ldots,w_k\}} \sum_{i\in[k]} p(w_i)$.

**Proposition 2.** _Given a target probability distribution p that is not uniform on its support, and_ 1 _≤ k < |_ supp( _p_ ) _|. Then the upper bound_ $B_k(T) = \max_{\text{distinct }\{w_1,\ldots,w_k\}} \sum_{i=1}^k p_T(w_i)$ _from Proposition 1 strictly decreases as the temperature_ _T increases._

Proofs of these propositions are detailed in Section D.1.

Note that the acceptance probability may be _≪_ 1 even if the draft _q_ and target _p_ are the same.

There is a common understanding that draft-target alignment is central to acceptance rate [40], but these properties of greedy drafting break this notion. We explore this further with two experiments that measure greedy drafting’s acceptance rate across temperature and draft-target alignment, shown in Figure 2. The left graph shows that greedy drafting decreases in acceptance rate with an increase in temperature, even when the draft model is equivalent to the target model. The right graph shows that greedy drafting is upper-bounded by the maximum probability even as the draft and target models get extremely close in TV distance.

### 2.2 Limitations of non-greedy drafting in dynamic draft trees

Dynamic draft trees rerank their draft tokens before verification, which is guaranteed to alter the probability distribution of the first draft token verified. Given this property, any dynamic draft tree sampling drafters with temperature will need to at least recover the altered distribution of the first candidate. However, doing so naively requires an exponential amount of compute.

**Proposition 3.** _Let q be a non-greedy draft distribution, let x_ 1 _,··· ,k be k >_ 1 _tokens sampled without replacement from q, and let X_ := _argmaxx∈{x_ 1 _,··· ,k}q_ ( _x_ ) _denote the first draft token after reranking the sampled tokens by draft probability with ties broken by any fixed deterministic rule. Then X does not follow the original draft distribution q; that is, X̸ ∼ q._

**Proposition 4.** _Let q be a non-greedy draft distribution, let x_ 1 _,··· ,k be k >_ 1 _tokens sampled without replacement from q, and let X denote the first draft token after reranking the sampled tokens by draft probability: X_ := _argmaxx∈{x_ 1 _,··· ,k}q_ ( _x_ ) _with ties broken by any fixed deterministic rule._

_Then, for any v ∈V,_

$$\Pr(X = v) = \sum_{\substack{x_1,\cdots,k \in V^k_{\neq} \\ v = \arg\max_{x \in x_1,\cdots,k} q(x)}} \Pr(X_1 = x_1, \ldots, X_k = x_k),$$

_where_ $V^k_{\neq} := \{x_{1,\cdots,k} \in V^k : x_i \neq x_j \text{ for } i \neq j\}$. _A naive exact computation of this marginal by direct enumeration therefore sums over_ $\left|V^k_{\neq}\right| = \frac{|V|!}{(|V|-k)!}$ _ordered draft samples, which is_ $O(|V|^k)$.

Table 1: Comparison of drafting methods on a dynamic draft tree.

| Method | Complexity | Draft Time | Lossless |
|---|---|---|---|
| Greedy drafting | $O(\lvert V\rvert)$ | 0.106 ms | ✓ |
| Temp. drafting w/ resampling (naive) | $O(\lvert V\rvert^k)$ | 124.140 s | ✓ |
| Temp. drafting w/o resampling | $O(\lvert V\rvert)$ | 0.107 ms | ✗ |
| GUMBO | $O(\lvert V\rvert)$ | 0.173 ms | ✓ |

Detailed proofs and an example of how the marginal distribution of the first candidate is altered are shown in Section D.2. Table 1 shows the computational infeasibility of non-greedy dynamic draft trees empirically, though the setting has significantly fewer child nodes ( _k_ = 2, EAGLE-2 [16] defaults to 10) to obtain results in a timely manner. As shown, drafting with temperature with resampling results in a substantial increase in computational time, whereas not recovering the draft distribution is no longer lossless.

## 3 GUMBO: speculative sampling for high temperature

In this section, we introduce GUMBO, a drafter-invariant speculative sampling algorithm designed for high temperature. We propose our drafting and verification algorithm (Section 3.1). We analyze GUMBO’s storage and compute requirements and its acceptance rate (Section 3.2). We then calibrate dynamic draft trees to prioritize tokens more likely to be accepted with GUMBO (Section 3.3).

### 3.1 GUMBO drafting & verification

As seen in Algorithm 1, GUMBO drafting chooses its _k_ draft tokens for verification by finding the Gumbel-max top- _k_ of the draft distribution _q_ and Gumbel noise _G_ . By doing so, GUMBO provably samples from the draft distribution with the appropriate temperature.

**Proposition 5.** _The output distribution of output tokens x_ 1 _,··· ,k of Gumbo multi-round drafting (Algorithm 1) is distributed as a sample of k tokens drawn without replacement from the draft distribution q [Theorem 1 of Kool et al. [13]]._

As seen in Algorithm 2, during GUMBO verification, a single target token _y_ is chosen by finding the Gumbel-max of the target distribution _p_ and the same Gumbel noise _G_ used for drafting. Any draft token _x_ 1 _,··· ,k_ equivalent to _y_ is accepted and returned, and if no such draft token exists, they are all rejected and _y_ is returned instead. Even though GUMBO verification does not use the draft distribution for rejection and renormalization like standard speculative sampling, it still losslessly outputs the original target distribution.

**Proposition 6.** _Let y denote the token output of Gumbo multi-round verification (Algorithm 2). Then y ∼ p. Moreover, Gumbo multi-round verification is drafter-invariant [26], i.e., the verification algorithm does not require the draft probabilities as inputs._

Intuitively, GUMBO drafting is equivalent to sampling with temperature, and GUMBO verification retains losslessness and is strongly drafter invariant due to the Gumbel-max trick, which states that taking the argmax of Gumbel scores (log probabilities + Gumbel noise) is equivalent to sampling from the same distribution, and the Gumbel-max- _k_ trick, which states that taking the argmax top-k of the same scores is equivalent to sampling without replacement. Detailed proofs are given in Section D.3.

The main benefit of drafter-invariance is that, unlike standard speculative decoding, GUMBO does not need to recover the draft distribution for verification. This benefit is negligible for speculative decoding with static draft chains and draft trees, but is the key to enabling speculative decoding with temperature for dynamic draft trees. As shown in Section 2, a dynamic draft tree that is not drafter-invariant either needs to be greedy and have a bounded acceptance rate, or recover the draft distribution, which takes $O(|V|^k)$ time by naive enumeration.

### 3.2 GUMBO computation complexity & acceptance rate

The most complex operation in GUMBO drafting and verification is computing the Gumbel-max top- _k_ and the Gumbelmax. Thus, GUMBO drafting and verification have only _O_ ( _|V|_ ) storage and computational complexity, as proven in Section D.3. Analyzing GUMBO drafting and verification, we also find that it has a computable exact acceptance rate.

**Proposition 7.** _Gumbo drafting (Algorithm 1) and verification (Algorithm 2) both have O_ ( _|V|_ ) _storage and computational complexity._

| **Algorithm 1 GUMBO multi-round drafting** | **Algorithm 2 GUMBO multi-round verification** |
|---|---|
| **Input:** Draft distribution $q$, the same i.i.d. Gumbel R.V. $G \sim \mathrm{Gumbel}(0,1)$ used for verification. | **Input:** Target distribution $p$, samples $x_{1,\cdots,k}$, the same i.i.d. Gumbel RVs $G \sim \mathrm{Gumbel}(0,1)$ used for drafting. |
| $x_{1,\ldots,k} \leftarrow \arg\text{-top}k_{w\in V}(\log q_w + G_w)$ | $y \leftarrow \arg\max_{w\in V}(\log p(w) + G_w)$ |
| **return** $x_{1,\cdots,k}$ | **return** $(\mathbf{True}\{y \in \{x_1, \ldots, x_k\}\}, y)$ |

**Theorem 8** (Exact acceptance rate) **.** _Let x_ 1: _k be drawn from Algorithm 1 with input q and y be returned by Algorithm 2 with p. Let the Gumbel noise sequence passed into Algorithm 1 and Algorithm 2 be shared, then_

$$A_k(p, q) := \Pr[y \in x_{1:k}] = \sum_{i=1}^{|V|} \int_0^\infty e^{-t} \left[ \sum_{\substack{A \subseteq H_i \\ |A| \le k-1}} \prod_{j \in A} \left(e^{-\alpha_{ij}t} - e^{-\beta_{ij}t}\right) \prod_{j \in H_i \setminus A} e^{-\beta_{ij}t} \prod_{\substack{j \notin H_i \\ j \neq i}} e^{-\alpha_{ij}t} \right] dt, \tag{1}$$

_where αij, βij, Hi are defined for distinct i, j ∈_ [ _|V|_ ] _(p, q be the target and draft distribution) as_

$$\alpha_{ij} = \frac{p_j}{p_i}, \qquad \beta_{ij} = \frac{q_j}{q_i},$$

_and define the set of items that can precede i in the draft ranking conditional on y_ = _i:_

$$H_i = \left\{ j \neq i : \frac{q_j}{p_j} > \frac{q_i}{p_i} \right\} = \left\{ j \neq i : \beta_{ij} > \alpha_{ij} \right\}.$$

The proof is deferred to Appendix B.

The expression of the acceptance rate is complex but exact. It is also explicitly computable through dynamic programming (see (3) and Algorithm 3). _AK_ ( _p, q_ ) is a strict generalization of the results in Daliri et al. [8]: When choosing $k = 1$, it recovers the expression from the proof of Theorem 3 in [8] $A_1(p, q) = \sum_{i=1}^n \left(\sum_{j=1}^n \max\left\{\frac{p_j}{p_i}, \frac{q_j}{q_i}\right\}\right)^{-1}$, which satisfies that $\mathrm{TV}(p, q) \le 1 - A_1(p, q) \le \frac{2\mathrm{TV}(p, q)}{1 + \mathrm{TV}(p, q)}$.

As _k_ increases, the acceptance probability increases monotonically, and when _k_ = _|V|_ , the acceptance rate = 1.

A comparison of _Ak_ ( _p, q_ ) for our GUMBO verification in Algorithm 2 with the theoretical-optimal verification method for GUMBO drafting<sup>1</sup> is given in Figure 3. The result suggests that even though our method is straightforward to implement, its acceptance rate is close to being optimal. Note that computing the optimal coupling also requires exponential (in _k_ ) compute, making it computationally infeasible in practice. Lastly, GUMBO drafting can be viewed as a “sample without replacement” counterpart of SpecTr [28]’s sampling with replacement method. As _k_ increases at moderate _T_ , our simple verification method outperforms the optimal with-replacement method from SpecTr.

### 3.3 GUMBO calibrated dynamic draft tree

Empirical testing shows that in most settings, our new method of sampling and verifying draft tokens increases the average acceptance length over EAGLE-3 [17], but the gain is limited by how we expand and rerank tokens in our dynamic draft tree. This is because the dynamic draft tree’s expansion and reranking, which ultimately determine whether a token is verified, depend on how we estimate the global acceptance rate _Vi_ of each token _xi_ in the draft tree, which measures whether it is worthwhile keeping _xi_ for the verification phase.

The global acceptance rate _Vi_ is defined to be P( _xi_ is accepted) while local acceptance rate is defined to be P( _xi_ is accepted _|_ Parent( _xi_ ) is accepted). Global acceptance rate can be computed using the product sum of the local acceptance rates. In EAGLE-3 [17], the local acceptance rate is simply _p_ ( _xi|_ Parent( _xi_ )) and thus the draft probability _q_ ( _xi|_ Parent( _xi_ )) would be a meaningful plug-in estimate.

The issue is that it is not an accurate predictor for GUMBO. For example, when switching over from greedy drafting to GUMBO drafting and verification running LLaMA-Instruct 3.1 8B [19] on the MT-Bench [39] dataset, we observe that the AUC-ROC score for predicting acceptance using draft-probabilities drops from 0.8964 to 0.8395.

> 1Described and analyzed in Section B.4 as the solution to a max-flow min-cut problem.

Figure 3: Comparison of without-replacement shared-Gumbel acceptance with both optimal benchmarks. The experiments use _|V|_ = 8, independent Dirichlet(0.7) pairs ( _p, q_ ), and 30 trials per value of _k_ . The shared-Gumbel without-replacement method is not optimal for the without-replacement law, but for moderate and large _k_ it often exceeds the optimal acceptance attainable by any coupling whose draft tokens are sampled i.i.d. with replacement.

Beyond greedy drafting, the local acceptance rate is more complicated. It is P( _y_ = _xi|x_ 1: _k,_ Parent( _xi_ )) where _xi_ is one of the tokens in the realized drafts _x_ 1: _k_ . The conditioning on _x_ 1: _k_ cannot be dropped as in the greedy case. This suggests conditioning on the realized Gumbel noises _Gw_ . To avoid collapsing to argmax, we propose taking an adjusted round of softmax with the observed Gumbel noise added to the logits. The softmax of logits and Gumbel noise is a reasonably accurate predictor of the (local) token acceptance for GUMBO, with an AUC-ROC score of 0.8795 for GUMBO.

This brings us to our new global acceptance rate estimator

$$\hat{V}_i = \prod_{x_j \in \mathrm{Path}(\mathrm{root}, x_i)} \mathrm{softmax}\left(\log q_{j,T=1.0}(u) + G_{j,u} T\right)(x_j).$$

Using softmax Gumbel-scores for our dynamic draft tree results in significantly fewer rejections due to the dynamic draft tree pruning tokens that would otherwise be accepted or failing to expand tokens that are accepted. Ablation (Appendix F.1) shows that the amount of additional acceptance length our new global acceptance rate estimator provides depends on temperature. This new global acceptance rate estimator dominates the aggregate improvement at _T_ = 1, whereas shared-Gumbel sampling and its interaction with calibration dominate at _T_ = 1.5.

## 4 Experiments

We evaluate GUMBO on average acceptance length and speedup compared to EAGLE-3 [17] (Section 4.1) and evaluate its performance on the highly optimized, production-grade SGLang framework (Section 4.2).

**Models.** We conduct experiments on the open-source models with official draft models provided by EAGLE-3: Vicuna 13B (V 13B) [6], LLaMA-Instruct 3.1 8B (L31 8B), LLaMA-Instruct 3.3 70B (L33 70B) [19], and DeepSeek-R1-Distill-LLaMA 8B (DSL 8B) [9]. For our draft models, we use the official EAGLE-3 models provided [17].

**Tasks.** We evaluate on five tasks: multi-turn conversation, code generation, mathematical reasoning, instruction following, and summarization using the MT-bench [39], HumanEval [5], GSM8K [7], Alpaca [29], and CNN/Daily Mail [21] datasets respectively.

**Metrics.** As proven in Section 3.1, GUMBO preserves the original target model distribution, ensuring no loss in performance. Instead of measuring the output quality, we thus assess acceleration performance using:

- **Speedup ratio:** The speedup ratio relative to vanilla autoregressive decoding.

- **Average acceptance length** _τ_ **:** The average number of tokens generated per drafting-verification cycle.

**Comparison.** We use autoregressive decoding as the benchmark for speedup ratios (1.00x) and compare GUMBO’s performance to the original EAGLE-3, which uses a draft tree with greedy drafting. The precise implementation details of these methods and the measurements of variance are in Appendix A.

### 4.1 Effectiveness

Table 2 compares the performance of GUMBO and EAGLE-3 in temperatures of 0.5, 1.0, and 1.5 representing lower-temperature reference, practically motivated stochastic-decoding, and stress test settings. In high-temperature (temperature=1.0) settings, GUMBO has greater acceptance length and speedup compared to EAGLE-3 across most models and datasets, with up to a +20.5% increase in speedup and +21.7% increase in acceptance length. The one exception is the LLaMA 3.3 70B model [19], where Gumbo performs slightly worse across datasets.

In lower temperature settings (temperature=0.5), GUMBO performs marginally better than EAGLE-3 in the majority of settings, but the difference is small, with _≤_ 0.10x per-model mean differences in speedup in all models. However, in very high-temperature settings (temperature=1.5), GUMBO shows a substantial performance improvement over EAGLE-3 in all models except LLaMA 3.3 70B [19]. GUMBO notably achieves speedup over vanilla autoregressive decoding in multiple settings where EAGLE-3’s speedup is _<_ 1.00x.

Table 2: Speedup over autoregressive decoding and average acceptance length _τ_ across datasets, models, and temperatures.

| Model | Method | MT-bench Speedup | MT-bench _τ_ | HumanEval Speedup | HumanEval _τ_ | GSM8K Speedup | GSM8K _τ_ | Alpaca Speedup | Alpaca _τ_ | CNN/DM Speedup | CNN/DM _τ_ | Mean Speedup | Mean _τ_ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | **Temperature=0.5** | | | | | | | | |
| | EAGLE | **4.03x** | 6.86 | 4.42x | 7.98 | **3.88x** | **6.60** | 3.89x | 6.70 | **3.90x** | 6.70 | 4.02x | 6.97 |
| V 13B | GUMBO | 3.93x | **6.92** | **4.67x** | **8.10** | 3.81x | 6.59 | **4.02x** | **6.89** | 3.85x | **6.74** | **4.06x** | **7.05** |
| L31 8B | EAGLE | 3.63x | 6.09 | 4.21x | 6.98 | 3.61x | 6.29 | 3.78x | 6.67 | 3.17x | 5.27 | 3.68x | 6.26 |
| | GUMBO | **3.69x** | **6.18** | **4.26x** | **6.99** | **3.73x** | **6.35** | **3.98x** | **6.78** | **3.26x** | **5.33** | **3.78x** | **6.33** |
| | EAGLE | 4.43x | **5.88** | 5.09x | 6.87 | 4.72x | **6.37** | 5.07x | **6.53** | **3.92x** | **5.17** | 4.65x | **6.16** |
| L33 70B | GUMBO | **4.43x** | 5.84 | **5.21x** | **6.87** | **4.72x** | 6.31 | **5.16x** | 6.50 | 3.91x | 5.10 | **4.69x** | 6.12 |
| DSL 8B | EAGLE | 3.39x | 5.59 | **3.91x** | 6.37 | 4.43x | 7.22 | 3.06x | 5.30 | **3.06x** | 4.90 | 3.57x | 5.88 |
| | GUMBO | **3.44x** | **5.72** | 3.89x | **6.55** | **4.53x** | **7.32** | **3.22x** | **5.42** | 3.02x | **4.93** | **3.62x** | **5.99** |
| | | | | | **Temperature=1.0** | | | | | | | | |
| | EAGLE | 3.52x | 5.71 | 3.84x | 6.45 | **3.46x** | **5.90** | 3.11x | 5.40 | **3.36x** | 5.95 | 3.46x | 5.89 |
| V 13B | GUMBO | **3.57x** | **6.00** | **3.97x** | **6.85** | 3.41x | 5.90 | **3.48x** | **6.11** | 3.34x | **6.00** | **3.55x** | **6.17** |
| L31 8B | EAGLE | 2.47x | 4.10 | 3.72x | 6.13 | 2.77x | 4.63 | 3.22x | 5.43 | 2.68x | 4.43 | 2.97x | 4.94 |
| | GUMBO | **2.98x** | **4.99** | **3.76x** | **6.32** | **3.12x** | **5.30** | **3.52x** | **6.01** | **2.84x** | **4.74** | **3.25x** | **5.47** |
| | EAGLE | **4.34x** | **5.67** | **5.03x** | **6.52** | **4.54x** | **6.17** | **4.89x** | **6.37** | **3.83x** | **5.11** | **4.53x** | **5.97** |
| L33 70B | GUMBO | 3.81x | 5.30 | 4.96x | 6.41 | 4.39x | 5.86 | 4.74x | 6.01 | 3.61x | 4.68 | 4.30x | 5.65 |
| | EAGLE | 2.78x | 4.67 | 3.40x | 5.46 | 3.90x | 6.43 | 2.82x | 4.37 | 2.64x | 4.31 | 3.11x | 5.05 |
| DSL 8B | GUMBO | **2.91x** | **5.04** | **3.64x** | **5.95** | **4.08x** | **6.63** | **3.07x** | **4.84** | **2.69x** | **4.41** | **3.28x** | **5.37** |
| | | | | | **Temperature=1.5** | | | | | | | | |
| | EAGLE | 0.74x | 1.18 | 0.68x | 1.13 | 0.75x | 1.29 | 0.70x | 1.20 | 0.80x | 1.39 | 0.74x | 1.24 |
| V 13B | GUMBO | **1.80x** | **2.89** | **1.68x** | **2.79** | **1.75x** | **2.93** | **1.64x** | **2.91** | **1.74x** | **3.06** | **1.72x** | **2.92** |
| | EAGLE | 0.67x | 1.08 | 0.72x | 1.19 | 0.72x | 1.16 | 0.69x | 1.12 | 0.67x | 1.09 | 0.70x | 1.13 |
| L31 8B | GUMBO | **1.36x** | **2.21** | **1.38x** | **2.33** | **1.45x** | **2.30** | **1.40x** | **2.30** | **1.35x** | **2.18** | **1.39x** | **2.27** |
| | EAGLE | 2.17x | 2.85 | 2.27x | 2.96 | **4.07x** | **5.64** | **3.05x** | **4.04** | **3.23x** | **4.33** | **2.96x** | **3.97** |
| L33 70B | GUMBO | **2.37x** | **3.07** | **2.68x** | **3.50** | 3.09x | 4.16 | 2.86x | 3.81 | 2.48x | 3.25 | 2.69x | 3.56 |
| | EAGLE | 0.74x | 1.20 | 1.06x | 1.71 | 0.74x | 1.14 | 0.70x | 1.13 | 0.69x | 1.13 | 0.79x | 1.26 |
| DSL 8B | GUMBO | **1.06x** | **1.71** | **1.51x** | **2.38** | **1.07x** | **1.62** | **1.01x** | **1.60** | **0.97x** | **1.56** | **1.12x** | **1.77** |

### 4.2 GUMBO in SGLang

We also evaluate GUMBO on SGLang with CUDA optimizations. The major additional memory requirement of GUMBO is its Gumbel noise. Thus, we allocate a Gumbel noise buffer based on the maximum batch size, the number of layers of speculative decoding, and the vocabulary size. This buffer is allocated once at engine startup as a single tensor and reused across every speculative iteration. We use other CUDA optimizations from EAGLE-3 [17].

Figure 4: Comparison between GUMBO’s and EAGLE-3’s SGLang speedup for LLaMA-Instruct 3.1 8B across datasets and batch sizes. GUMBO consistently offers greater speedup, but neither is faster than the autoregressive baseline because of tree-attention overhead.

We test the LLaMA 3.1 model [19] at temperature 1.0 for speedup across the five datasets and batch sizes 1, 2, and 4. As shown in Figure 4, the GUMBO enables consistently greater speedup than EAGLE-3.

## 5 Limitations and future work

In this section, we discuss some of the limitations of GUMBO and directions for future work.

**Limitations.** Greedy drafting can outperform GUMBO on sharp, poorly aligned targets, such as LLaMa-Instruct 3.3 70B at _T_ = 1.0 (Appendix F.2). GUMBO’s speedup drops at higher temperature as draft-target mismatch grows (Appendix F.4). SGLang tree-attention overhead makes GUMBO slower than autoregressive decoding. This downside can be limited with a throughput gate (Appendix F.5). GUMBO’s full-vocabulary Gumbel buffer adds modest overhead (Appendix F.3).

**Sampling and expanding draft tree without the Gumbel-max trick.** With our drafter-invariant verification algorithm, we are not restricted to using the Gumbel score when choosing draft tokens. Our preliminary experiments suggest that a calibrated equation using the draft logit and Gumbel noise meaningfully improves upon GUMBO, especially when GUMBO underperforms greedy drafting.

## 6 Conclusion

We explore the limitations of modern speculative decoding in high-temperature settings and introduce GUMBO, a new speculative sampler designed to increase speedup and the average acceptance length of high-temperature speculative decoding. We prove that GUMBO enables sampling draft tokens with temperature in a dynamic draft tree, verification without requiring draft token probabilities, and better acceptance rate prediction when sampling draft tokens with temperature. GUMBO applied to EAGLE-3 substantially increases its average acceptance length and speedup without requiring additional training.

## Acknowledgments and Disclosure of Funding

This work is partially supported by a gift by Google and gifts by Together AI and AMD under the FAR Research Grant. JY is partially supported by the National Science Foundation Graduate Research Fellowship Program under Grant No. DGE-2545911. We thank Hayden Prairie and Sunil Madhow for the brainstorming sessions and Ziteng Sun for early discussions of Gumbel sampling for speculative decoding.

## References

- [1] Z. Ankner, R. Parthasarathy, A. Nrusimha, C. Rinard, J. Ragan-Kelley, and W. Brandon. Hydra: Sequentially-dependent draft heads for medusa decoding. _ArXiv_ , abs/2402.05109, 2024. URL `https://api.semanticscholar.org/CorpusID:267523522` .

- [2] O. Brown, Z. Wang, A. Do, N. Mathew, and C. Yu. Dynamic depth decoding: Faster speculative decoding for llms, 08 2024.

- [3] T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, and T. Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning_ , ICML’24. JMLR.org, 2024.

- [4] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. M. Jumper. Accelerating large language model decoding with speculative sampling. _ArXiv_ , abs/2302.01318, 2023. URL `https://api.semanticscholar.org/CorpusID:256503945` .

- [5] M. Chen et al. Evaluating large language models trained on code. _ArXiv_ , abs/2107.03374, 2021. URL `https://api.semanticscholar.org/CorpusID:235755472` .

- [6] W.-L. Chiang, Z. Li, Z. Lin, Y. Sheng, Z. Wu, H. Zhang, L. Zheng, S. Zhuang, Y. Zhuang, J. E. Gonzalez, I. Stoica, and E. P. Xing. Vicuna: An open-source chatbot impressing gpt-4 with 90%* chatgpt quality, March 2023. URL `https://lmsys.org/blog/2023-03-30-vicuna/` .

- [7] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman. Training verifiers to solve math word problems. _ArXiv_ , abs/2110.14168, 2021. URL `https://api.semanticscholar.org/CorpusID:239998651` .

- [8] M. Daliri, C. Musco, and A. Suresh. Coupling without communication and drafter-invariant speculative decoding. pages 1–6, 06 2025. doi: 10.1109/ISIT63088.2025.11195663.

- [9] D. Guo et al. Deepseek-r1 incentivizes reasoning in llms through reinforcement learning. _Nature_ , 645(8081): 633–638, 2025. ISSN 1476-4687. doi: 10.1038/s41586-025-09422-z. URL `http://dx.doi.org/10.1038/s41586-025-09422-z` .

- [10] S. Hu, J. Li, X. Xie, Z. Lu, K.-C. Toh, and P. Zhou. Griffin: Effective token alignment for faster speculative decoding. _Advances in Neural Information Processing Systems_ , 38:125648–125673, 2026.

- [11] Z. Hu, T. Zheng, V. Viswanathan, Z. Chen, R. A. Rossi, Y. Wu, D. Manocha, and H. Huang. Towards optimal multi-draft speculative decoding. In _International Conference on Learning Representations (ICLR-25)_ , 2025.

- [12] S. Kobus and D. Gunduz. Speculative sampling via exponential races. In _Findings of the Association for Computational Linguistics: ACL 2025_ , pages 18189–18204, 2025.

- [13] W. Kool, H. van Hoof, and M. Welling. Stochastic beams and where to find them: The gumbel-top-k trick for sampling sequences without replacement. In _International Conference on Machine Learning_ , 2019. URL `https://api.semanticscholar.org/CorpusID:76662039` .

- [14] Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_ , ICML’23. JMLR.org, 2023.

- [15] Y. Li, F. Wei, C. Zhang, and H. Zhang. Eagle: speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning_ , ICML’24. JMLR.org, 2024.

- [16] Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In Y. Al-Onaizan, M. Bansal, and Y.-N. Chen, editors, _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_ , pages 7421–7432, Miami, Florida, USA, Nov. 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.emnlp-main.422. URL `https://aclanthology.org/2024.emnlp-main.422/` .

- [17] Y. Li, F. Wei, C. Zhang, and H. Zhang. Eagle-3: Scaling up inference acceleration of large language models via training-time test. _Advances in Neural Information Processing Systems_ , 38:136737–136756, 2026.

- [18] S. Liu, Y. Ye, Q. Zhu, Z. Cao, and Y. He. Heterospec: Leveraging contextual heterogeneity for efficient speculative decoding, 2025. URL `https://arxiv.org/abs/2505.13254` .

- [19] Llama Team, AI @ Meta. The llama 3 herd of models, 2024. URL `https://arxiv.org/abs/2407.21783` .

- [20] R. D. Luce. _Individual choice behavior : A theoretical analysis_ , volume 4. Wiley New York, 1959.

- [21] R. Nallapati, B. Zhou, C. dos Santos, Ç. Gu˙lçehre, and B. Xiang. Abstractive text summarization using sequence-to-sequence RNNs and beyond. In S. Riezler and Y. Goldberg, editors, _Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning_ , pages 280–290, Berlin, Germany, Aug. 2016. Association for Computational Linguistics. doi: 10.18653/v1/K16-1028. URL `https://aclanthology.org/K16-1028/` .

- [22] H. Narasimhan, W. Jitkrittum, A. S. Rawat, S. Kim, N. Gupta, A. K. Menon, and S. Kumar. Faster cascades via speculative decoding. In _International Conference on Learning Representations_ , volume 2025, pages 44949–44987, 2025.

- [23] L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. Wainwright, P. Mishkin, C. Zhang, S. Agarwal, K. Slama, A. Ray, et al. Training language models to follow instructions with human feedback. _Advances in neural information processing systems_ , 35:27730–27744, 2022.

- [24] S. Ouyang, S. Wang, M. Jiang, M. Zhong, D. Yu, J. Han, and Y. Shen. Temperature-centric investigation of speculative decoding with knowledge distillation. In Y. Al-Onaizan, M. Bansal, and Y.-N. Chen, editors, _Findings of the Association for Computational Linguistics: EMNLP 2024_ , pages 13125–13137, Miami, Florida, USA, Nov. 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.findings-emnlp.767. URL `https://aclanthology.org/2024.findings-emnlp.767/` .

- [25] R. L. Plackett. The analysis of permutations. _Journal of the Royal Statistical Society Series C: Applied Statistics_ , 24(2):193–202, 1975.

- [26] J. Rowan, B. Phan, and A. Khisti. List-level distribution coupling with applications to speculative decoding and lossy compression. 2025. URL `https://api.semanticscholar.org/CorpusID:279243616` .

- [27] M. Stern, N. Shazeer, and J. Uszkoreit. Blockwise parallel decoding for deep autoregressive models. In _Proceedings of the 32nd International Conference on Neural Information Processing Systems_ , NIPS’18, page 10107–10116, Red Hook, NY, USA, 2018. Curran Associates Inc.

- [28] Z. Sun, A. T. Suresh, J. H. Ro, A. Beirami, H. Jain, and F. Yu. Spectr: Fast speculative decoding via optimal transport. _Advances in Neural Information Processing Systems_ , 36:30222–30242, 2023.

- [29] R. Taori, I. Gulrajani, T. Zhang, Y. Dubois, X. Li, C. Guestrin, P. Liang, and T. B. Hashimoto. Alpaca: A strong, replicable instruction-following model. _Stanford Center for Research on Foundation Models. https://crfm.stanford.edu/2023/03/13/alpaca.html_ , 3(6):7, 2023.

- [30] X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, A. Chowdhery, and D. Zhou. Self-consistency improves chain of thought reasoning in language models. _arXiv preprint arXiv:2203.11171_ , 2022.

- [31] Y. Weng, Q. Hu, X. Chen, L. Liu, D. Mei, H. Qiu, J. Tian, et al. Traversal verification for speculative tree decoding. _Advances in Neural Information Processing Systems_ , 38:77899–77924, 2026.

- [32] H. Xia, Z. Yang, Q. Dong, P. Wang, Y. Li, T. Ge, T. Liu, W. Li, and Z. Sui. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In L.-W. Ku, A. Martins, and V. Srikumar, editors, _Findings of the Association for Computational Linguistics: ACL 2024_ , pages 7655–7671, Bangkok, Thailand, Aug. 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.findings-acl.456. URL `https://aclanthology.org/2024.findings-acl.456/` .

- [33] M. Yan, S. Agarwal, and S. Venkataraman. Decoding speculative decoding. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_ , pages 6460–6473, 2025.

- [34] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao. React: Synergizing reasoning and acting in language models. _arXiv preprint arXiv:2210.03629_ , 2022.

- [35] L. Zhang, X. Wang, Y. Huang, and R. Xu. Learning harmonized representations for speculative sampling. In _International Conference on Learning Representations_ , volume 2025, pages 35367–35388, 2025.

- [36] W. Zhao, T. Pan, X. Han, Y. Zhang, A. Sun, Y. Huang, K. Zhang, W. Zhao, Y. Li, J. Zhou, et al. Fr-spec: Accelerating large-vocabulary language models via frequency-ranked speculative sampling. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 3909–3921, 2025.

- [37] H. Zheng and X. Wang. Faster speculative decoding via effective draft decoder with pruned candidate tree. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pages 9856–9868, 2025.

- [38] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng. Sglang: efficient execution of structured language model programs. In _Proceedings of the 38th International Conference on Neural Information Processing Systems_ , NIPS ’24, Red Hook, NY, USA, 2024. Curran Associates Inc. ISBN 9798331314385.

- [39] L. Zheng et al. Judging llm-as-a-judge with mt-bench and chatbot arena. In _Proceedings of the 37th International Conference on Neural Information Processing Systems_ , NIPS ’23, Red Hook, NY, USA, 2023. Curran Associates Inc.

- [40] Y. Zhou, K. Lyu, A. S. Rawat, A. Menon, A. Rostamizadeh, S. Kumar, J.-F. Kagy, and R. Agarwal. Distillspec: Improving speculative decoding via knowledge distillation. In _International Conference on Learning Representations (ICLR)_ , 2024. URL `https://openreview.net/forum?id=rsY6J3ZaTF` .

## A Experiment Details

### A.1 Implementation Details

**Hardware:** All experiments were run on 8x B200 GPUs unless overwise specified. SGLang experiments were run on 8x H200 GPUs. One process was run per GPU, with the exception of LLaMA-Instruct 3.3 70B processes which ran on 4 GPUs.

**Figure 2:** In both experiments, we use LLaMA-Instruct 3.1 8B [19] as our target model and measure the acceptance rate of greedy drafting and GUMBO with a draft chain of length 3 across different settings. For the first experiment we use the same LLaMA model for drafting, and for the second experiment we set the temperature to 1.0 and change the draft distributions to be a set TV distance away from the target distributions. Speedup is the ratio of pooled throughput, total generated tokens over total wall time across all seeds and questions, to that of autoregressive decoding pooled over its seeds; _τ_ is the mean over seeds.

**Table 1:** The Vicuna-13B [6] ( _|V|_ = 32000) model was run with 2 child nodes ( _k_ = 2), and the time it took to draft the first draft token, and derive the resampled distribution for "Temp. drafting w/ resampling", was measured.

**Table 2:** EAGLE-3 (Apache-2.0) [17] and GUMBO were compared using the same parameters: 60 draft tokens verified, 10 child nodes ( _k_ = 10), depth of 8, and 512 max tokens for generation. 16 runs were recorded and the average is displayed on the table.

**Figure 4:** EAGLE-3 [17] and GUMBO were compared using the same parameters: temperature of 1.0, 60 draft tokens verified, 10 child nodes, depth of 5, and 512 max tokens for generation.

### A.2 Broader Impact

GUMBO accelerates the performance of LLMs in high temperature settings. The potential positive and negative social impacts LLMs already have, such as both increased productivity and increased misinformation, could be amplified with the deployment of this method.

### A.3 Full Table

Table 3: Speedup over autoregressive decoding and average acceptance length _τ_ on MT-bench, HumanEval, and GSM8K across models and temperatures. Speedup is the ratio of pooled throughput, total generated tokens over total wall time across all seeds and questions, to that of autoregressive decoding pooled over its seeds; its _±_ is the standard deviation across seeds of the per-seed throughput ratio. _τ_ is the mean _±_ standard deviation across seeds. (Part 1 of 2; the remaining datasets and the overall mean are reported in Table 4.)

| Model | Method | MT-bench Speedup | MT-bench _τ_ | HumanEval Speedup | HumanEval _τ_ | GSM8K Speedup | GSM8K _τ_ |
|---|---|---|---|---|---|---|---|
| | | | | **Temperature=0.5** | | | |
| V 13B | EAGLE | 4.0305±0.0384 | 6.8577±0.0672 | 4.4155±0.1001 | 7.9806±0.1844 | 3.8790±0.0446 | 6.5963±0.0771 |
| | GUMBO | 3.9290±0.0484 | 6.9206±0.0891 | 4.6729±0.0389 | 8.0954±0.0704 | 3.8110±0.0379 | 6.5919±0.0726 |
| L31 8B | EAGLE | 3.6302±0.0246 | 6.0949±0.0411 | 4.2132±0.0374 | 6.9814±0.0645 | 3.6054±0.0243 | 6.2856±0.0443 |
| | GUMBO | 3.6898±0.0195 | 6.1836±0.0349 | 4.2573±0.0294 | 6.9916±0.0506 | 3.7338±0.0367 | 6.3460±0.0633 |
| L33 70B | EAGLE | 4.4275±0.0317 | 5.8803±0.0423 | 5.0885±0.0424 | 6.8656±0.0580 | 4.7206±0.0461 | 6.3683±0.0656 |
| | GUMBO | 4.4284±0.0270 | 5.8403±0.0347 | 5.2107±0.0390 | 6.8700±0.0529 | 4.7239±0.0458 | 6.3072±0.0643 |
| DSL 8B | EAGLE | 3.3905±0.0344 | 5.5884±0.0582 | 3.9101±0.0253 | 6.3718±0.0406 | 4.4308±0.0588 | 7.2224±0.0990 |
| | GUMBO | 3.4425±0.0182 | 5.7172±0.0317 | 3.8866±0.0228 | 6.5467±0.0398 | 4.5282±0.0408 | 7.3175±0.0676 |
| | | | | **Temperature=1.0** | | | |
| V 13B | EAGLE | 3.5186±0.0609 | 5.7148±0.1012 | 3.8428±0.2385 | 6.4542±0.3959 | 3.4626±0.0830 | 5.9050±0.1416 |
| | GUMBO | 3.5711±0.0421 | 6.0033±0.0742 | 3.9661±0.0619 | 6.8537±0.1092 | 3.4064±0.0411 | 5.8996±0.0756 |
| L31 8B | EAGLE | 2.4729±0.0841 | 4.0994±0.1409 | 3.7235±0.0594 | 6.1308±0.0989 | 2.7683±0.2035 | 4.6281±0.3458 |
| | GUMBO | 2.9810±0.0362 | 4.9898±0.0634 | 3.7641±0.0593 | 6.3159±0.1029 | 3.1240±0.0575 | 5.3036±0.1026 |
| L33 70B | EAGLE | 4.3402±0.0347 | 5.6738±0.0467 | 5.0304±0.0466 | 6.5168±0.0614 | 4.5440±0.0395 | 6.1715±0.0549 |
| | GUMBO | 3.8126±0.0318 | 5.2981±0.0453 | 4.9641±0.0356 | 6.4119±0.0474 | 4.3916±0.0448 | 5.8596±0.0637 |
| DSL 8B | EAGLE | 2.7758±0.0371 | 4.6723±0.0637 | 3.3954±0.0303 | 5.4575±0.0489 | 3.8973±0.1631 | 6.4329±0.2758 |
| | GUMBO | 2.9076±0.0447 | 5.0397±0.0800 | 3.6406±0.0237 | 5.9459±0.0402 | 4.0761±0.0311 | 6.6289±0.0530 |
| | | | | **Temperature=1.5** | | | |
| V 13B | EAGLE | 0.7393±0.0177 | 1.1752±0.0282 | 0.6816±0.0271 | 1.1318±0.0441 | 0.7487±0.0375 | 1.2925±0.0646 |
| | GUMBO | 1.8008±0.0135 | 2.8929±0.0223 | 1.6755±0.0193 | 2.7883±0.0329 | 1.7467±0.0263 | 2.9322±0.0460 |
| L31 8B | EAGLE | 0.6678±0.0043 | 1.0783±0.0069 | 0.7240±0.0260 | 1.1876±0.0428 | 0.7213±0.0120 | 1.1572±0.0193 |
| | GUMBO | 1.3572±0.0089 | 2.2134±0.0147 | 1.3828±0.0124 | 2.3289±0.0212 | 1.4469±0.0098 | 2.3018±0.0160 |
| L33 70B | EAGLE | 2.1677±0.1190 | 2.8491±0.1576 | 2.2712±0.1903 | 2.9615±0.2482 | 4.0682±0.2214 | 5.6440±0.3198 |
| | GUMBO | 2.3661±0.0646 | 3.0733±0.0849 | 2.6793±0.0916 | 3.5015±0.1219 | 3.0877±0.0800 | 4.1622±0.1134 |
| DSL 8B | EAGLE | 0.7389±0.0269 | 1.2049±0.0437 | 1.0615±0.0813 | 1.7126±0.1307 | 0.7357±0.0271 | 1.1433±0.0419 |
| | GUMBO | 1.0635±0.0175 | 1.7064±0.0285 | 1.5091±0.0374 | 2.3822±0.0600 | 1.0662±0.0145 | 1.6234±0.0222 |

## B Theoretical Analysis of Multi-draft Gumbel-Speculative Decoding

In this section, we develop the theory for Gumbo.

The result for _K_ = 1 i.e., single draft was fully developed by Daliri et al. [8]. A natural question to ask is whether their results for the Gumbel speculative decoding method can be generalized to the multi-draft version. Specifically, what is the acceptance probability when _K >_ 1? Is it efficiently computable? How does the performance of the multi-draft Gumbo compare to the optimal coupling under sampling without replacement? Lastly, how does our method compare to the optimal coupling for the multi-draft SpecTr [28] (which corresponds to multi-draft generated through sampling _with replacement_ )?

We provide thorough answers to these questions in the remainder of this section.

### B.1 Problem Setup

Let $\Omega = \{1, \ldots, n\}$ be finite. Throughout this note, $p = (p_i)_{i=1}^n$ denotes the _target_ distribution and $q = (q_i)_{i=1}^n$ denotes the _draft_ distribution, both with full support. Let _Gi_ be iid standard Gumbel random variables. The shared-Gumbel construction draws

$$S_K = \mathrm{TopK}_i\{\log q_i + G_i\}, \qquad Y = \arg\max_i \{\log p_i + G_i\},$$

where _SK_ is the unordered set of the _K_ largest draft scores. The acceptance event is

$$\{Y \in S_K\}.$$

The law of the ordered draft list generated by the Gumbel Top- _K_ construction is the Plackett–Luce law: for a sequence ( _i_ 1 _, . . . , iK_ ) of distinct items,

$$\Pr\{I_1 = i_1, \ldots, I_K = i_K\} = \prod_{r=1}^K \frac{q_{i_r}}{1 - \sum_{s<r} q_{i_s}}.$$

This is the standard sampling-without-replacement distribution induced by sequential choices proportional to the remaining weights. The model is usually attributed to Luce’s choice axiom and Plackett’s distribution over permutations; see [20, 25].

Table 4: Speedup over autoregressive decoding and average acceptance length _τ_ on Alpaca and CNN/DM across models and temperatures, together with the overall mean across all five datasets. Speedup is the ratio of pooled throughput, total generated tokens over total wall time across all seeds and questions, to that of autoregressive decoding pooled over its seeds; its _±_ is the standard deviation across seeds of the per-seed throughput ratio. _τ_ is the mean _±_ standard deviation across seeds. The “Mean” column averages the per-dataset values and reports the RMS of the per-dataset standard deviations. (Part 2 of 2; see Table 3 for the remaining datasets.)

| Model | Method | Alpaca Speedup | Alpaca _τ_ | CNN/DM Speedup | CNN/DM _τ_ | Mean Speedup | Mean _τ_ |
|---|---|---|---|---|---|---|---|
| | | | | **Temperature=0.5** | | | |
| V 13B | EAGLE | 3.8888±0.0561 | 6.6979±0.0994 | 3.9028±0.0431 | 6.7001±0.0701 | 4.0233±0.0608 | 6.9665±0.1089 |
| | GUMBO | 4.0175±0.0535 | 6.8867±0.0922 | 3.8487±0.0488 | 6.7389±0.0922 | 4.0558±0.0459 | 7.0467±0.0839 |
| L31 8B | EAGLE | 3.7799±0.0438 | 6.6719±0.0811 | 3.1726±0.0194 | 5.2706±0.0348 | 3.6802±0.0313 | 6.2609±0.0559 |
| | GUMBO | 3.9831±0.0334 | 6.7792±0.0585 | 3.2577±0.0198 | 5.3335±0.0333 | 3.7844±0.0286 | 6.3268±0.0496 |
| L33 70B | EAGLE | 5.0703±0.0390 | 6.5347±0.0537 | 3.9213±0.0269 | 5.1726±0.0354 | 4.6456±0.0379 | 6.1643±0.0521 |
| | GUMBO | 5.1626±0.0538 | 6.5018±0.0692 | 3.9096±0.0212 | 5.1005±0.0277 | 4.6871±0.0392 | 6.1239±0.0524 |
| DSL 8B | EAGLE | 3.0550±0.0299 | 5.2998±0.0528 | 3.0551±0.0190 | 4.8963±0.0280 | 3.5683±0.0361 | 5.8757±0.0607 |
| | GUMBO | 3.2211±0.0235 | 5.4159±0.0415 | 3.0163±0.0170 | 4.9312±0.0296 | 3.6189±0.0259 | 5.9857±0.0442 |
| | | | | **Temperature=1.0** | | | |
| V 13B | EAGLE | 3.1084±0.1498 | 5.4025±0.2675 | 3.3592±0.0535 | 5.9513±0.1035 | 3.4583±0.1362 | 5.8855±0.2321 |
| | GUMBO | 3.4760±0.1044 | 6.1079±0.1969 | 3.3443±0.0369 | 6.0049±0.0705 | 3.5528±0.0625 | 6.1739±0.1157 |
| L31 8B | EAGLE | 3.2180±0.1282 | 5.4259±0.2202 | 2.6755±0.0513 | 4.4298±0.0865 | 2.9716±0.1193 | 4.9428±0.2026 |
| | GUMBO | 3.5214±0.0906 | 6.0139±0.1630 | 2.8386±0.0295 | 4.7360±0.0485 | 3.2458±0.0587 | 5.4719±0.1040 |
| L33 70B | EAGLE | 4.8904±0.0639 | 6.3703±0.0862 | 3.8296±0.0278 | 5.1077±0.0377 | 4.5269±0.0443 | 5.9680±0.0597 |
| | GUMBO | 4.7361±0.0461 | 6.0058±0.0596 | 3.6080±0.0211 | 4.6769±0.0295 | 4.3025±0.0370 | 5.6505±0.0506 |
| DSL 8B | EAGLE | 2.8178±0.0518 | 4.3733±0.0813 | 2.6398±0.0361 | 4.3116±0.0575 | 3.1052±0.0811 | 5.0495±0.1359 |
| | GUMBO | 3.0668±0.0558 | 4.8428±0.0915 | 2.6922±0.0282 | 4.4136±0.0488 | 3.2767±0.0386 | 5.3742±0.0657 |
| | | | | **Temperature=1.5** | | | |
| V 13B | EAGLE | 0.7049±0.0291 | 1.2013±0.0496 | 0.8043±0.0753 | 1.3882±0.1345 | 0.7358±0.0423 | 1.2378±0.0741 |
| | GUMBO | 1.6445±0.0236 | 2.9099±0.0431 | 1.7405±0.0369 | 3.0606±0.0710 | 1.7216±0.0252 | 2.9168±0.0461 |
| L31 8B | EAGLE | 0.6921±0.0136 | 1.1248±0.0222 | 0.6700±0.0089 | 1.0861±0.0146 | 0.6950±0.0149 | 1.1268±0.0243 |
| | GUMBO | 1.4033±0.0141 | 2.3000±0.0235 | 1.3463±0.0070 | 2.1830±0.0112 | 1.3873±0.0107 | 2.2654±0.0179 |
| L33 70B | EAGLE | 3.0519±0.3118 | 4.0416±0.4175 | 3.2275±0.2211 | 4.3294±0.3068 | 2.9573±0.2216 | 3.9651±0.3024 |
| | GUMBO | 2.8629±0.1249 | 3.8143±0.1708 | 2.4782±0.0319 | 3.2498±0.0432 | 2.6948±0.0844 | 3.5602±0.1148 |
| DSL 8B | EAGLE | 0.7015±0.0150 | 1.1338±0.0240 | 0.6909±0.0136 | 1.1274±0.0221 | 0.7857±0.0412 | 1.2644±0.0660 |
| | GUMBO | 1.0063±0.0083 | 1.6037±0.0137 | 0.9671±0.0109 | 1.5574±0.0177 | 1.1225±0.0205 | 1.7746±0.0329 |

### B.2 Exact acceptance probability

The main calculation is easiest after converting Gumbels to exponential races. Let _Ei_ iid _∼_ Exp(1). Since $G_i \overset{d}{=} -\log E_i$, $\log q_i + G_i = -\log(E_i/q_i)$, $\log p_i + G_i = -\log(E_i/p_i)$.

Therefore

$$S_K = \text{the } K \text{ smallest items according to } E_i/q_i, \qquad Y = \arg\min_i E_i/p_i.$$

For distinct _i, j_ , define

$$\alpha_{ij} = \frac{p_j}{p_i}, \qquad \beta_{ij} = \frac{q_j}{q_i},$$

and define the set of items that can precede _i_ in the draft ranking conditional on _Y_ = _i_ :

$$H_i = \left\{ j \neq i : \frac{q_j}{p_j} > \frac{q_i}{p_i} \right\} = \left\{ j \neq i : \beta_{ij} > \alpha_{ij} \right\}.$$

**Theorem 9** (Exact shared-Gumbel Top- _K_ acceptance probability) **.** _For the shared-Gumbel coupling above, AK_ ( _p, q_ ) := P _{Y ∈ SK}_

$$A_K(p, q) := \Pr\{Y \in S_K\} = \sum_{i=1}^n \int_0^\infty e^{-t} \left[ \sum_{\substack{A \subseteq H_i \\ |A| \le K-1}} \prod_{j \in A} \left(e^{-\alpha_{ij}t} - e^{-\beta_{ij}t}\right) \prod_{j \in H_i \setminus A} e^{-\beta_{ij}t} \prod_{\substack{j \notin H_i \\ j \neq i}} e^{-\alpha_{ij}t} \right] dt. \tag{2}$$

_Equivalently,_

$$A_K(p, q) = \sum_{i=1}^n \int_0^\infty e^{-t} [z^{\le K-1}] \left\{ \prod_{j \in H_i} \left[ e^{-\beta_{ij}t} + z\left(e^{-\alpha_{ij}t} - e^{-\beta_{ij}t}\right) \right] \prod_{\substack{j \notin H_i \\ j \neq i}} e^{-\alpha_{ij}t} \right\} dt, \tag{3}$$

_where_ [ _z_<sup>_≤K−_1</sup> ] _denotes the sum of coefficients of z_<sup>0</sup> _, . . . , z_<sup>_K−_1</sup> _._

_Proof._ Fix _i_ and condition on _Ei_ = _t_ . The event _Y_ = _i_ is equivalent to

$$\frac{E_i}{p_i} < \frac{E_j}{p_j} \quad \text{for all } j \neq i,$$

or

$$E_j > \frac{p_j}{p_i} t = \alpha_{ij} t \quad \text{for all } j \neq i.$$

Item _j_ precedes _i_ in the draft ranking exactly when

$$\frac{E_j}{q_j} < \frac{E_i}{q_i},$$

or

$$E_j < \frac{q_j}{q_i} t = \beta_{ij} t.$$

Thus, under the constraint _Y_ = _i_ , item _j_ can precede _i_ only if

$$\alpha_{ij}t < E_j < \beta_{ij}t,$$

which is possible exactly when _βij > αij_ , i.e. _j ∈ Hi_ .

For _j ∈ Hi_ , the probability that _j_ precedes _i_ while remaining consistent with _Y_ = _i_ is

$$\Pr\{\alpha_{ij}t < E_j < \beta_{ij}t\} = e^{-\alpha_{ij}t} - e^{-\beta_{ij}t}.$$

The probability that _j ∈ Hi_ does not precede _i_ while remaining consistent with _Y_ = _i_ is

$$\Pr\{E_j > \beta_{ij}t\} = e^{-\beta_{ij}t}.$$

For _j ∈/ Hi_ , item _j_ cannot precede _i_ conditional on _Y_ = _i_ , and its contribution is simply

$$\Pr\{E_j > \alpha_{ij}t\} = e^{-\alpha_{ij}t}.$$

The event _i ∈ SK_ means that at most _K −_ 1 items precede _i_ in the draft ranking. If _A ⊆ Hi_ denotes the set of items that precede _i_ , then _|A| ≤ K −_ 1. Multiplying the independent contributions over _j̸_ = _i_ , and then integrating against the density _e_<sup>_−t_</sup> of _Ei_ , gives (2). The generating-function form (3) is the same calculation with a marker _z_ for every item that precedes _i_ .

**Corollary 10** (Recovery of the _K_ = 1 formula) **.** _For K_ = 1 _,_ 

$$A_1(p, q) = \sum_{i=1}^n \left(\sum_{j=1}^n \max\left\{\frac{p_j}{p_i}, \frac{q_j}{q_i}\right\}\right)^{-1}.$$

_Proof._ For _K_ = 1, only the empty set _A_ = ∅ appears in (2). Hence the _i_ th contribution is

$$\int_0^\infty \exp\left[-t\left(1 + \sum_{j \in H_i} \beta_{ij} + \sum_{\substack{j \notin H_i \\ j \neq i}} \alpha_{ij}\right)\right] dt.$$

Since _j ∈ Hi_ exactly when _βij > αij_ , the denominator is

$$1 + \sum_{j \neq i} \max\{\alpha_{ij}, \beta_{ij}\} = \sum_{j=1}^n \max\left\{\frac{p_j}{p_i}, \frac{q_j}{q_i}\right\}.$$

**Corollary 11** (Endpoint and monotonicity) **.** _The sequence AK_ ( _p, q_ ) _is nondecreasing in K, and_

$$A_n(p, q) = 1.$$

_Proof._ The event _{Y ∈ SK}_ is nested in _K_ . When _K_ = _n_ , _SK_ = Ω, so acceptance is certain.

### B.3 Algorithm for exact evaluation

The finite expansion of Theorem 9 gives the following exact algorithm. The algorithm is exponential in the number of indices whose draft-to-target likelihood ratio exceeds that of _i_ , but it is useful for moderate vocabulary sizes and for validating approximations.

**Algorithm 3** Exact shared-Gumbel Top- _K_ acceptance probability

**Require:** Target distribution _p ∈_ R<sup>_n_</sup> , draft distribution _q ∈_ R<sup>_n_</sup> , integer _K ∈{_ 1 _, . . . , n}_ . **Ensure:** _AK_ ( _p, q_ ) = P _{Y ∈ SK}_ .

1: _A ←_ 0. 2: **for** _i_ = 1 to _n_ **do** 3: _αj ← pj/pi_ for all _j_ , and _βj ← qj/qi_ for all _j_ . 4: _H ←{j̸_ = _i_ : _βj > αj}_ . 5: _L ←{j̸_ = _i_ : _βj ≤ αj}_ . 6: **for** each subset _B ⊆ H_ with _|B| ≤ K −_ 1 **do** 7: _c_ 0 _←_ $\sum_{j\in L} \alpha_j + \sum_{j\in H\setminus B} \beta_j$. 8: **for** each subset _C ⊆ B_ **do** 9: _d ←_ 1 + _c_ 0 + $\sum_{j\in C} \beta_j + \sum_{j\in B\setminus C} \alpha_j$. 10: _A ← A_ + ( _−_ 1)<sup>_|C|_</sup> _/d_ . 11: **end for** 12: **end for** 13: **end for** 14: **return** _A_ .

### B.4 Optimal coupling for without-replacement Top-_K_

Let _µK_ denote the law of the unordered Plackett–Luce Top- _K_ set _S_ generated from the draft distribution _q_ . We now ask for the largest possible acceptance probability over all couplings of _S ∼ µK_ and _Y ∼ p_ :

$$A_K^*(p, q) = \sup_\gamma \Pr_\gamma\{Y \in S\}.$$

**Theorem 12** (Optimal multi-draft coupling as a max-flow/min-cut problem) **.** _Let S ∼ µK be the Plackett–Luce Top-K set under the draft distribution q, and let Y ∼ p. Then_

$$A_K^*(p, q) = \min_{B \subseteq \Omega} \left[ p(B) + \Pr\{S \not\subseteq B\} \right] \tag{4}$$

$$= 1 - \sup_{C \subseteq \Omega} \left[ p(C) - \Pr\{S \cap C \neq \emptyset\} \right]_+. \tag{5}$$

_Proof._ Construct a bipartite flow network. The source is connected to each _K_ -set _S_ with capacity _µK_ ( _S_ ). A set node _S_ is connected to item node _i_ with infinite capacity if and only if _i ∈ S_ . Finally, item node _i_ is connected to the sink with capacity _pi_ . A feasible flow of value _a_ routes mass from realized draft sets to accepted target items contained in those sets. Thus the maximum flow equals _A_<sup>_∗_</sup> _K_<sup>(</sup><sup>_p, q_).</sup>

By the max-flow/min-cut theorem, the optimal value is the minimum cut capacity. Consider a cut specified by a subset _B ⊆_ Ω of item nodes placed on the source side. To avoid cutting infinite-capacity edges, every set node _S_ on the source side must satisfy _S ⊆ B_ . Hence the finite cut capacity is

$$p(B) + \sum_{S \not\subseteq B} \mu_K(S) = p(B) + \Pr\{S \not\subseteq B\}.$$

Minimizing over _B_ proves (4). Setting _C_ = _B_<sup>_c_</sup> gives

$$p(B) + \Pr\{S \not\subseteq B\} = 1 - p(C) + \Pr\{S \cap C \neq \emptyset\} = 1 - \left(p(C) - \Pr\{S \cap C \neq \emptyset\}\right).$$

The set _C_ = ∅ gives zero inside the supremum, so the positive-part notation in (5) is harmless.

**Remark 13** (Computability) **.** _The max-flow formulation is exact and finite, but the literal graph has one left node for each K-subset of_ Ω _, i.e._ $\binom{n}{K}$ _set nodes. Therefore the exact method is polynomial in_ $\binom{n}{K}$ _, but exponential in K when K is part of the input. For fixed small K, enumerating ordered Plackett–Luce prefixes takes O_ ( _n_<sup>_K_</sup> ) _time and is practical for moderate n. For language-model vocabulary sizes, this exact optimal computation is not directly scalable without additional structure, approximation, or sampling._

**Algorithmic description.** The exact optimal-coupling computation has two conceptually separate steps. First, compute the unordered Plackett–Luce Top- _K_ law _µK_ by summing the probabilities of all ordered prefixes that lead to the same set. Second, solve the min-cut dual in Theorem 12. In the implementation used for the experiments below, we do not explicitly run a generic max-flow routine; instead, we enumerate cuts directly using (5). For each candidate obstruction set _C ⊆_ Ω, we compute the amount of target mass _p_ ( _C_ ) that wants to land in _C_ , subtract the probability that a draft set intersects _C_ , and keep the largest positive deficit. This gives

$$A_K^*(p, q) = 1 - \max_{C \subseteq \Omega} \left[ p(C) - \sum_{S: S \cap C \neq \emptyset} \mu_K(S) \right]_+.$$

The maximizing set _C_ is also useful diagnostically: it identifies the target region that is hardest for the without-replacement draft mechanism to cover.

### B.5 Small-scale numerical comparison

The table below compares the exact shared-Gumbel acceptance _AK_ with the exact optimal acceptance _A_<sup>_∗_</sup> _K_<sup>on random</sup> Dirichlet instances. Each row reports averages over independent random target-draft pairs ( _p, q_ ).

**Algorithm 4** Exact optimal acceptance by Plackett–Luce enumeration and cut dual

**Require:** Target distribution _p ∈_ R<sup>_n_</sup> , draft distribution _q ∈_ R<sup>_n_</sup> , integer _K_ . **Ensure:** _A_<sup>_∗_</sup> _K_<sup>(</sup><sup>_p, q_).</sup> 1: Initialize _µ_ ( _S_ ) _←_ 0 for all _K_ -subsets _S_ . 2: **for** each ordered length- _K_ sequence ( _i_ 1 _, . . . , iK_ ) of distinct items **do** 3: _w ←_ $\prod_{r=1}^K q_{i_r} / \left(1 - \sum_{s<r} q_{i_s}\right)$. 4: _S ←{i_ 1 _, . . . , iK}_ . 5: _µ_ ( _S_ ) _← µ_ ( _S_ ) + _w_ . 6: **end for** 7: _δ ←_ 0. 8: **for** each subset _C ⊆_ Ω **do** 9: _h ←_ $\sum_{S:S\cap C \neq \emptyset} \mu(S)$. 10: _δ ←_ max _{δ,_ $\sum_{i\in C} p_i - h$}_. 11: **end for** 12: **return** 1 _− δ_ .

| _n_ | _K_ | mean _AK_ | mean _A_<sup>_∗_</sup> _K_ | mean gap $A_K^* - A_K$ |
|---|---|---|---|---|
| 6 | 1 | 0.4150 | 0.4697 | 0.0547 |
| 6 | 2 | 0.6216 | 0.6761 | 0.0545 |
| 6 | 3 | 0.7753 | 0.8204 | 0.0451 |
| 6 | 4 | 0.8476 | 0.8930 | 0.0453 |
| 6 | 5 | 0.9405 | 0.9668 | 0.0263 |
| 6 | 6 | 1.0000 | 1.0000 | 0.0000 |
| 8 | 1 | 0.4007 | 0.4640 | 0.0633 |
| 8 | 2 | 0.5905 | 0.6533 | 0.0628 |
| 8 | 3 | 0.7170 | 0.7688 | 0.0517 |
| 8 | 4 | 0.7652 | 0.8064 | 0.0411 |
| 8 | 5 | 0.8504 | 0.8876 | 0.0372 |
| 8 | 6 | 0.9323 | 0.9624 | 0.0301 |
| 8 | 7 | 0.9188 | 0.9394 | 0.0206 |
| 8 | 8 | 1.0000 | 1.0000 | 0.0000 |

These experiments suggest that the shared-Gumbel coupling is often close to the optimal without-replacement coupling on small random instances, but it is not generally optimal. The gap vanishes at _K_ = _n_ and recovers the usual optimal-coupling gap behavior at _K_ = 1.

Figure 5: Exact small-scale comparison between the shared-Gumbel Top- _K_ acceptance probability $A_K$ and the optimal without-replacement acceptance probability $A_K^*$. The experiments use independent random Dirichlet target-draft pairs $(p, q)$ with concentration parameter 0.7. Bars show the mean gap $A_K^* - A_K$.

Figure 5 plots the same experiment. The shared-Gumbel curve tracks the optimal curve closely on these random instances, but there is a visible gap for intermediate _K_ . The figure also illustrates the endpoint identity _An_ = _A_<sup>_∗_</sup> _n_<sup>= 1.</sup>

### B.6 Comparison with optimal with-replacement drafts

The preceding optimal-coupling benchmark uses a without-replacement draft set. A natural additional baseline is the optimal membership coupling when the _K_ drafts are sampled _with replacement_ , as in the membership-OT formulation of SpecTr [28]. In that setting the draft object is an iid tuple

$$T = (X_1, \ldots, X_K), \qquad X_r \overset{\text{iid}}{\sim} q,$$

and the acceptance event is

$$\{Y \in \{X_1, \ldots, X_K\}\}.$$

This is a different draft law from the Plackett–Luce Top- _K_ set. Therefore a without-replacement algorithm can have an acceptance probability larger than the optimal with-replacement acceptance probability without contradicting optimality: the feasible couplings are being optimized over different draft distributions.

**Theorem 14** (Optimal with-replacement membership coupling) **.** _Let T_ = ( _X_ 1 _, . . . , XK_ ) _with Xr ∼ q, and let Y ∼ p. The largest possible acceptance probability over all couplings of T and Y is_

$$A_{K,\mathrm{wr}}^*(p, q) = 1 - \sup_{C \subseteq \Omega} \left[ p(C) - \Pr\{\{X_1, \ldots, X_K\} \cap C \neq \emptyset\} \right]_+$$

$$= 1 - \sup_{C \subseteq \Omega} \left[ p(C) - \left(1 - (1 - q(C))^K\right) \right]_+. \tag{6}$$

_Proof._ The proof is the same max-flow/min-cut argument as Theorem 12, except that the left nodes are now ordered tuples _t_ = ( _x_ 1 _, . . . , xK_ ) with mass $\prod_{r=1}^K q_{x_r}$. A tuple node is connected to item _i_ exactly when _i ∈ {x_ 1 _, . . . , xK}_. The min-cut dual gives

$$1 - \sup_{C \subseteq \Omega} \left[ p(C) - \Pr\{\{X_1, \ldots, X_K\} \cap C \neq \emptyset\} \right]_+.$$

For iid drafts, the probability of missing _C_ in all _K_ draws is $(1 - q(C))^K$, so the hit probability is $1 - (1 - q(C))^K$.

**Algorithm 5** Exact optimal acceptance for with-replacement drafts

**Require:** Target distribution _p ∈_ R<sup>_n_</sup> , draft distribution _q ∈_ R<sup>_n_</sup> , integer _K_ . **Ensure:** _A_<sup>_∗_</sup> _K,_ wr_<sup>(</sup><sup>_p, q_).</sup> 

- 1: _δ ←_ 0. 

- 2: **for** each subset _C ⊆_ Ω **do** 

3: _pC ←_ $\sum_{i\in C} p_i$, _qC ←_ $\sum_{i\in C} q_i$. 

- 4: _hC ←_ 1 _−_ (1 _− qC_ )<sup>_K_</sup> . 

5: _δ ←_ max _{δ, pC − hC}_ . 

- 6: **end for** 

- 7: **return** 1 _− δ_ . 

For small vocabularies we can evaluate (6) exactly by enumerating subsets _C_ . The experiments below compare three quantities on the same random target-draft pairs ( _p, q_ ): the exact shared-Gumbel without-replacement acceptance _AK_ , the optimal without-replacement acceptance _A_<sup>_∗_</sup> _K_<sup>, and the optimal with-replacement acceptance</sup><sup>_A∗_</sup> _K,_ wr_<sup>.</sup>

Figure 6: Fraction of random instances in which the shared-Gumbel without-replacement acceptance $A_K$ exceeds the optimal with-replacement acceptance $A_{K,\mathrm{wr}}^*$. The same experimental setup as Figure 3 is used. The win fraction rises above 1/2 for moderate $K$ and is high for larger $K$, reflecting the coverage advantage of sampling without replacement.

| _n_ | _K_ | mean _AK_ | mean _A_<sup>_∗_</sup> _K_ | mean _A_<sup>_∗_</sup> _K,_wr_ | mean _AK −A_<sup>_∗_</sup> _K,_wr_ | frac. _AK > A_<sup>_∗_</sup> _K,_wr_ |
|---|---|---|---|---|---|---|
| 8 | 1 | 0.4007 | 0.4640 | 0.4640 | -0.0633 | 0.000 |
| 8 | 2 | 0.5905 | 0.6533 | 0.6067 | -0.0163 | 0.300 |
| 8 | 3 | 0.7170 | 0.7688 | 0.6929 | 0.0242 | 0.667 |
| 8 | 4 | 0.7652 | 0.8064 | 0.7354 | 0.0298 | 0.767 |
| 8 | 5 | 0.8504 | 0.8876 | 0.7421 | 0.1083 | 0.900 |
| 8 | 6 | 0.9323 | 0.9624 | 0.7959 | 0.1364 | 0.900 |
| 8 | 7 | 0.9188 | 0.9394 | 0.7508 | 0.1680 | 0.833 |
| 8 | 8 | 1.0000 | 1.0000 | 0.8271 | 0.1729 | 0.767 |

Figures 3 and 6 illustrate the main empirical point. For _K_ = 1 the with- and without-replacement draft laws coincide, so the optimal with-replacement curve equals the usual maximal-coupling benchmark and lies above shared Gumbel. For larger _K_ , repeated samples reduce the coverage of iid with-replacement drafts, while Gumbel Top- _K_ enforces diversity by construction. Consequently the shared-Gumbel without-replacement acceptance can be larger than the optimal with-replacement acceptance, even though shared Gumbel remains below the optimal without-replacement curve. Figure 6 shows that this is not just a statement about averages: on a substantial fraction of the random instances, the shared-Gumbel without-replacement scheme outperforms the best possible with-replacement coupling.

Conducting a temperature sweep on the same setting as Figure 6, however, we see that the advantage shared-Gumbel without-replacement has over the best possible with-replacement coupling steadily decreases as temperature rises. We ran a temperature sweep over _T ∈_ [0.25 _,_ 2.0]. To isolate the effect of temperature, we drew a single set of ( _p, q_ ) pairs and tempered the same pairs at every value of _T_ .

How often shared-Gumbel sampling without replacement acceptance exceeds optimal sampling with replacement:

| _T_ | Win, _K_=2 | Win, _K_=4 |
|---|---|---|
| 0.25 | 0.825 | 0.981 |
| 0.50 | 0.656 | 0.954 |
| 0.75 | 0.461 | 0.899 |
| 1.00 (Fig. 6) | 0.285 | 0.802 |
| 1.25 | 0.157 | 0.667 |
| 1.50 | 0.077 | 0.515 |
| 1.75 | 0.035 | 0.373 |
| 2.00 | 0.014 | 0.258 |

For _K_ = 2, the win rate falls below 50% at roughly _T_ = 0.7; for _K_ = 4, it does so near _T_ = 1.5. The coverage advantage is therefore strongest for low-temperature, peaked distributions and disappears fastest at small _K_ . Note however that these lower temperature settings ( _T ≤_ 1.0) are where speculative decoding is practically used.

## C Algorithms

### C.1 Speculative Sampling

**Algorithm 6** Multi-round speculative sampling drafting

```
Input: Draft distribution q, number of samples k
i ← 1
for i ≤ k do
    Sample ti ∼ q
    qi ← q
    q(ti) = 0
    q ← norm(q)
    i ← i + 1
end for
return t1,...,k, q1,...,k
```

**Algorithm 7** Multi-round speculative sampling verification

```
Input: Target distribution p, samples t1,...,k, and distributions q1,...,k for each i from 1 to k, where ti is sampled from qi.
i ← 1
for i ≤ k do
    r ← U(0, 1)
    if r < p(ti)/qi(ti) then
        return ti
    end if
    p ← norm((p − qi)+)
    i ← i + 1
end for
Sample t ∼ p
return t
```

### C.2 Greedy Speculative Sampling

**Algorithm 8** Greedy multi-round speculative sampling drafting

```
Input: Draft distribution q, number of samples k
i ← 1
for i ≤ k do
    ti ← argmaxu q(u)
    q(ti) = 0
    i ← i + 1
end for
return t1,...,k
```

**Algorithm 9** Greedy multi-round speculative sampling verification

```
Input: Target distribution p, samples t1,...,k
i ← 1
for i ≤ k do
    r ← U(0, 1)
    if r < p(ti)/1 then
        return True, ti
    end if
    p(ti) ← 0
    p ← norm(p)
    i ← i + 1
end for
Sample t ∼ p
return False, t
```

## D Other omitted proofs

### D.1 Greedy Speculative Sampling Proofs

**Proposition 15** (Restating Proposition 1) **.** _Assume Algorithm 9 verifies distinct draft candidates x_ 1 _, . . . , xk under target distribution p. Then the unconditional probability that the algorithm accepts any draft candidate satisfies_ $\Pr[\text{Flag} = \text{True}] \le \max_{\text{distinct }\{w_1,\ldots,w_k\}} \sum_{i\in[k]} p(w_i)$.

_Proof._ Let _p_ 0 = _p_ denote the original target distribution, and suppose the distinct draft candidates verified by the algorithm are _x_ 1 _, . . . , xk_ . For _i ∈_ [ _k_ ], define

$$S_{i-1} := \sum_{j<i} p_0(x_j).$$

After the algorithm rejects _x_ 1 _, . . . , xi−_ 1, it sets their probabilities to zero and renormalizes. Therefore the current distribution, denoted _pi−_ 1, satisfies

$$p_{i-1}(x_i) = \frac{p_0(x_i)}{1 - S_{i-1}}.$$

The probability that the algorithm reaches round _i_ is the probability that all previous candidates have been rejected:

$$\prod_{j<i} (1 - p_{j-1}(x_j)) = \prod_{j<i} \left(1 - \frac{p_0(x_j)}{1 - S_{j-1}}\right) = \prod_{j<i} \frac{1 - S_j}{1 - S_{j-1}} = 1 - S_{i-1}.$$

Hence the unconditional probability that the algorithm accepts _xi_ is

$$\Pr[\text{accept } x_i] = \Pr[\text{reach round } i] \cdot p_{i-1}(x_i) = (1 - S_{i-1}) \frac{p_0(x_i)}{1 - S_{i-1}} = p_0(x_i).$$

Since the events of accepting different draft candidates are disjoint,

$$\Pr[\text{Flag} = \text{True}] = \sum_{i=1}^k \Pr[\text{accept } x_i] = \sum_{i=1}^k p_0(x_i).$$

Finally, because _x_ 1 _, . . . , xk_ are distinct,

$$\sum_{i=1}^k p_0(x_i) \le \max_{\text{distinct } \{w_1,\ldots,w_k\}} \sum_{i=1}^k p_0(w_i).$$

Since _p_ 0 = _p_ , this gives

$$\Pr[\text{Flag} = \text{True}] \le \max_{\text{distinct } \{w_1,\ldots,w_k\}} \sum_{i\in[k]} p(w_i).$$

**Proposition 16** (Restating Proposition 2) **.** _Given a target probability distribution p that is not uniform on its support, and_ 1 _≤ k < |_ supp( _p_ ) _|. Then the upper bound_ $B_k(T) = \max_{\text{distinct }\{w_1,\ldots,w_k\}} \sum_{i=1}^k p_T(w_i)$ _from Proposition 1 strictly decreases as the temperature T increases._

_Proof._ Let supp( _p_ ) = _{v_ 1 _, . . . , vn}_ , where _n_ = _|_ supp( _p_ ) _|_ , and write

$$p_T(w) = \frac{p(w)^{1/T}}{\sum_{v \in \mathrm{supp}(p)} p(v)^{1/T}}.$$

Since temperature scaling preserves the ordering of probabilities, we may index the support so that

$$p(v_1) \ge p(v_2) \ge \cdots \ge p(v_n) > 0.$$

Then

$$B_k(T) = \sum_{i=1}^k p_T(v_i).$$

Set _α_ = 1 _/T_ . It suffices to show that

$$F_k(\alpha) := \frac{\sum_{i=1}^k p(v_i)^\alpha}{\sum_{j=1}^n p(v_j)^\alpha}$$

is strictly increasing in _α_ , since increasing _T_ decreases _α_ .

Let

$$A(\alpha) = \sum_{i=1}^k p(v_i)^\alpha, \qquad Z(\alpha) = \sum_{j=1}^n p(v_j)^\alpha.$$

Then _Fk_ ( _α_ ) = _A_ ( _α_ ) _/Z_ ( _α_ ), and

$$\frac{d}{d\alpha} \log F_k(\alpha) = \frac{A'(\alpha)}{A(\alpha)} - \frac{Z'(\alpha)}{Z(\alpha)}.$$

Equivalently,

$$\frac{d}{d\alpha} \log F_k(\alpha) = \sum_{i=1}^k \frac{p(v_i)^\alpha}{A(\alpha)} \log p(v_i) - \sum_{j=1}^n \frac{p(v_j)^\alpha}{Z(\alpha)} \log p(v_j).$$

The first term is the average of log _p_ ( _v_ ) over the top- _k_ elements, weighted proportionally to _p_ ( _v_ )<sup>_α_</sup> . The second term is the corresponding average over the whole support.

Because _v_ 1 _, . . . , vk_ are the _k_ largest-probability elements, every log _p_ ( _vi_ ) with _i ≤ k_ is at least every log _p_ ( _vj_ ) with _j > k_ . Moreover, since _p_ is not uniform on its support and _k < n_ , the top- _k_ set cannot have the same weighted average as the entire support. Hence

$$\frac{A'(\alpha)}{A(\alpha)} > \frac{Z'(\alpha)}{Z(\alpha)}.$$

Therefore

$$\frac{d}{d\alpha} \log F_k(\alpha) > 0,$$

so _Fk_ ( _α_ ) is strictly increasing in _α_ .

Since _α_ = 1 _/T_ is strictly decreasing in _T_ , it follows that

$$B_k(T) = F_k(1/T)$$

is strictly decreasing as _T_ increases.

### D.2 Dynamic Draft Tree Proofs

**Proposition 17** (Restating Proposition 3) **.** _Let q be a non-greedy draft distribution, let x_ 1 _,··· ,k be k >_ 1 _tokens sampled without replacement from q, and let X_ := _argmaxx∈{x_ 1 _,··· ,k}q_ ( _x_ ) _denote the first draft token after reranking the sampled tokens by draft probability with ties broken by any fixed deterministic rule. Then X does not follow the original draft distribution q; that is, X̸ ∼ q._

Figure 7: Example probability distribution used for proofs

_Proof._ Let _M_ = _{i_ : _qi_ = max _j qj}_ be the set of maximum-probability tokens under the draft distribution. Since _q_ is non-greedy, there exists some token _u ∈/ M_ with _qu >_ 0. Under the original draft distribution,

$$\Pr(X_1 \in M) = q(M),$$

where $q(M) = \sum_{i\in M} q_i$.

After sampling _k >_ 1 tokens and reranking by draft probability, the first verification candidate lies in _M_ whenever at least one token from _M_ appears among the sampled tokens. Therefore,

$$\Pr(X \in M) = \Pr(S_k \cap M \neq \emptyset).$$

The event _{X_ 1 _∈ M }_ is contained in _{Sk ∩ M̸_ = _∅}_ . Moreover, the containment is strict because for any _u ∈/ M_ with _qu >_ 0,

$$\Pr(X_1 = u, X_2 \in M) = q_u \frac{q(M)}{1 - q_u} > 0.$$

Thus,

$$\Pr(X \in M) > q(M) = \Pr(X_1 \in M).$$

Hence the marginal distribution of the first verification candidate differs from the original draft distribution _q_ .

**Proposition 18** (Restating Proposition 4) **.** _Let q be a non-greedy draft distribution, let x_ 1 _,··· ,k be k >_ 1 _tokens sampled without replacement from q, and let X denote the first draft token after reranking the sampled tokens by draft probability: X_ := _argmaxx∈{x_ 1 _,··· ,k}q_ ( _x_ ) 

_with ties broken by any fixed deterministic rule._

_Then, for any v ∈V,_

$$\Pr(X = v) = \sum_{\substack{x_1,\cdots,k \in V^k_{\neq} \\ v = \arg\max_{x \in x_1,\cdots,k} q(x)}} \Pr(X_1 = x_1, \ldots, X_k = x_k),$$

_where_ $V^k_{\neq} := \{x_{1,\cdots,k} \in V^k : x_i \neq x_j \text{ for } i \neq j\}$.

_A naive exact computation of this marginal by direct enumeration therefore sums over_

$$\left|V^k_{\neq}\right| = \frac{|V|!}{(|V| - k)!}$$

_ordered draft samples, which is_ $O(|V|^k)$.

_Proof._ Let

$$A_v := \left\{ (x_1, \ldots, x_k) \in V^k_{\neq} : v = \arg\max_{x \in \{x_1, \ldots, x_k\}} q(x) \right\},$$

where ties are broken according to the fixed deterministic rule.

Since the draft tokens are sampled without replacement, every possible ordered sample ( _X_ 1 _, . . . , Xk_ ) lies in $V^k_{\neq}$. Moreover, the reranked output _X_ is a deterministic function of the ordered sample ( _X_ 1 _, . . . , Xk_ ). Therefore the event _{X_ = _v}_ can be written as the disjoint union

$$\{X = v\} = \bigsqcup_{(x_1, \ldots, x_k) \in A_v} \{X_1 = x_1, \ldots, X_k = x_k\}.$$

Taking probabilities and using finite additivity gives

$$\Pr(X = v) = \sum_{(x_1, \ldots, x_k) \in A_v} \Pr(X_1 = x_1, \ldots, X_k = x_k).$$

Equivalently,

$$\Pr(X = v) = \sum_{\substack{x_1,\cdots,k \in V^k_{\neq} \\ v = \arg\max_{x \in x_1,\cdots,k} q(x)}} \Pr(X_1 = x_1, \ldots, X_k = x_k).$$

It remains to count the number of ordered draft samples that a naive enumeration ranges over. The first token can be chosen in _|V|_ ways, the second in _|V| −_ 1 ways, and so on, until the _k_ -th token, which can be chosen in _|V| − k_ + 1 ways. Hence

$$\left|V^k_{\neq}\right| = |V|(|V|-1)\cdots(|V|-k+1) = \frac{|V|!}{(|V|-k)!}.$$

For fixed _k_ , this quantity is _O_ ( _|V|_<sup>_k_</sup> ), since

$$\frac{|V|!}{(|V|-k)!} = \prod_{i=0}^{k-1} (|V|-i) \le |V|^k.$$

Thus a naive exact computation by direct enumeration sums over _O_ ( _|V|_<sup>_k_</sup> ) ordered draft samples.

**Proposition 19.** _The reranking phase of EAGLE 2 may alter the probability distribution of draft tokens._

_Proof._ This is best shown through an example. Consider a top-2 expansion with the probability distribution in Figure 7 as the draft probability _q_ of our first layer. Given that the reranking phase of dynamic draft trees sorts the candidates in order of value (which in this case is just the draft probability), the probability that the first candidate is any one of these draft tokens is not equal to their draft probability.

For a draft token to be the first candidate, no other token with a higher value than it can be chosen for the top-k expansion alongside it. Thus for _t_ to be our first candidate amongst our 2 sampled tokens _X_ 1 _, X_ 2

$$P(t \text{ chosen as next candidate}) = P(t \in \{X_1, X_2\} \text{ and } t \text{ is the highest-value token among them}).$$

If the set of tokens with a lower value than _t_ is defined as _Lt_ ,

$$L_t = \{q(i) < q(t)\}.$$

Then _t_ is the next candidate if _t_ is one of the first 2 samples and the other sampled token is in _Lt_ .

This probability is

$$\sum_{a \in L_t} \left( \frac{q(t)}{q(a)} \frac{1}{1 - q(t)} + \frac{q(a)}{q(t)} \frac{1}{1 - q(a)} \right).$$

Thus the actual probability each token is chosen as next candidate is:

$$P(A \text{ chosen as next candidate}) = \left(\frac{0.4 \times 0.3}{0.6} + \frac{0.3 \times 0.4}{0.7}\right) + \left(\frac{0.4 \times 0.2}{0.6} + \frac{0.2 \times 0.4}{0.8}\right) + \left(\frac{0.4 \times 0.1}{0.6} + \frac{0.1 \times 0.4}{0.9}\right) \approx 0.716$$

$$P(B \text{ chosen as next candidate}) = \left(\frac{0.3 \times 0.2}{0.7} + \frac{0.2 \times 0.3}{0.8}\right) + \left(\frac{0.3 \times 0.1}{0.7} + \frac{0.1 \times 0.3}{0.9}\right) \approx 0.237$$

$$P(C \text{ chosen as next candidate}) = \left(\frac{0.2 \times 0.1}{0.8} + \frac{0.1 \times 0.2}{0.9}\right) \approx 0.047$$

$$P(D \text{ chosen as next candidate}) = 0$$

Note that the probability _D_ is chosen as next candidate is 0 because there are no tokens in the _LD_ set.

This is substantially different from the original draft distribution, biasing towards tokens with higher draft probability. If verification uses the original draft distribution, we will be heavily biasing towards these higher-probability tokens unintentionally.

**Proposition 20.** _For top-k expansion with a vocabulary of size V , recovering the probability distribution of the next candidate through naive enumeration takes approximately O_ ( _kV_<sup>_k_</sup> ) _computational complexity._

_Proof._ Generalizing the process of recovering the actual probability of sampling the next candidate from Proposition 19, let the vocabulary be _t_ 1 _, ..., tV_ and the corresponding probability distribution be _p_ = ( _p_ ( _t_ 1) _, ..., p_ ( _tV_ )). For token _t_ , define

$$L_t = \{t_i : p(t_i) < p(t)\}.$$

**Then given that**

$$P(t \text{ chosen as next candidate}) = P(t \in \{X_1, \ldots, X_k\} \text{ and } t \text{ is the highest-value token among them}),$$

the probability that _t_ is among the first _k_ samples without replacement and is the highest-probability token among them is found by summing over all length- _k_ samples with _t_ where all other tokens have probabilities less than _p_ ( _t_ ).

$$P(t \text{ chosen as next candidate}) = \sum_{\substack{(x_1, \ldots, x_k) \text{ distinct}, \\ t \in (x_1, \ldots, x_k), \, x_j \in L_t \cup \{t\}}} \prod_{j=1}^k \frac{p(x_r)}{1 - \sum_{l=1}^{r-1} p(x_l)} = \sum_{r=1}^k \sum_{\substack{(x_1, \ldots, x_{k-1}) \in L_t \\ \text{distinct}}} \prod_{j=1}^k \frac{p(y_j)}{1 - \sum_{l=1}^{j-1} p(y_l)}$$

where _yr_ = _t_ and the remaining _y_ values are the ordered tokens ( _x_ 1 _, ..., xk−_ 1).

If we let _mt_ = _|Lt|_ , the number of ordered sequences to check is

$$k \times m_t(m_t - 1)\cdots(m_t - k + 2) = k \frac{m_t!}{(m_t - k + 1)!}.$$

Including the _O_ ( _k_ ) cost of evaluating each sequence, the computational cost for one _t_ is

$$O\left(k^2 \frac{m_t!}{(m_t - k + 1)!}\right).$$

For all tokens, the total cost is

$$O\left(k^2 \sum_{t=1}^V \frac{m_t!}{(m_t - k + 1)!}\right) \approx O(k V^k).$$

### D.3 Gumbo Proofs

**Proposition 21** (Restating Proposition 5) **.** _The output distribution of output tokens x_ 1 _,··· ,k of Gumbo multi-round drafting (Algorithm 1) is distributed as a sample of k tokens drawn without replacement from the draft distribution q [Theorem 1 of Kool et al. [13]]._

_Proof._ Let _Gw_ , for _w ∈V_ , be independent Gumbel(0 _,_ 1) random variables. The algorithm returns the ordered top- _k_ elements of the perturbed scores

$$\log q_w + G_w.$$

Since the _Gw_ ’s are continuous, ties occur with probability zero.

We first rewrite the Gumbel perturbations using exponential random variables. If _Ew ∼_ Exp(1), then

$$-\log E_w \sim \mathrm{Gumbel}(0, 1).$$

Thus we may write _Gw_ = _−_ log _Ew_ , giving

$$\log q_w + G_w = \log q_w - \log E_w = -\log\left(\frac{E_w}{q_w}\right).$$

Therefore, ordering tokens by decreasing log _qw_ + _Gw_ is equivalent to ordering them by increasing

$$T_w := \frac{E_w}{q_w}.$$

For every _w_ with _qw >_ 0, we have

$$T_w \sim \mathrm{Exp}(q_w),$$

and the random variables _{Tw}w∈_ supp( _q_ ) are independent.

Now consider the ordered top- _k_ output

$$(x_1, \ldots, x_k).$$

In an exponential race, the probability that the first arrival is token _x_ 1 is

$$\Pr(x_1 \text{ is first}) = \frac{q(x_1)}{\sum_{w \in \mathrm{supp}(q)} q(w)} = q(x_1).$$

Conditioned on _x_ 1 arriving first, the memoryless property of exponential random variables implies that the remaining arrival times are again independent exponentials with rates _{q_ ( _w_ ) : _w̸_ = _x_ 1 _}_ . Therefore,

$$\Pr(x_2 \text{ is second} \mid x_1 \text{ is first}) = \frac{q(x_2)}{1 - q(x_1)}.$$

Iterating this argument, for any distinct _x_ 1 _, . . . , xk ∈_ supp( _q_ ),

$$\Pr\left(\arg\text{-top}k(\log q_w + G_w) = (x_1, \ldots, x_k)\right) = \prod_{i=1}^k \frac{q(x_i)}{1 - \sum_{j<i} q(x_j)}.$$

This is exactly the probability of drawing _k_ tokens sequentially without replacement from the draft distribution _q_ : at each step, the next token is sampled from _q_ restricted to the tokens not previously selected and then renormalized. Hence the output

$$x_{1,\ldots,k} = \arg\text{-top}k_{w\in V}(\log q_w + G_w)$$

is distributed as a sample of _k_ tokens drawn without replacement from _q_ , as stated by the Gumbel-top- _k_ trick [13, Theorem 1].

**Proposition 22** (Restating Proposition 6) **.** _Let y denote the token output of Gumbo multi-round verification (Algorithm 2). Then y ∼ p. Moreover, Gumbo multi-round verification is drafter-invariant [26], i.e., the verification algorithm does not require the draft probabilities as inputs._

_Proof._ The verification algorithm defines

$$y = \arg\max_{w\in V} \{\log p(w) + G_w\},$$

where the random variables _{Gw}w∈V_ are i.i.d. Gumbel(0 _,_ 1). By the Gumbel-max trick, for every _v ∈V_ ,

$$\Pr(y = v) = \Pr\left(\log p(v) + G_v \ge \log p(w) + G_w \text{ for all } w \in V\right) = p(v).$$

Hence _y ∼ p_ .

The algorithm then returns

$$(\mathrm{True}\{y \in \{x_1, \ldots, x_k\}\}, y).$$

This membership test can affect only the Boolean acceptance flag, not the token _y_ itself. Therefore the token returned by verification has marginal distribution _p_ , regardless of the draft candidates _x_ 1 _, . . . , xk_ .

Finally, the verification step uses only the target distribution _p_ , the candidate set _{x_ 1 _, . . . , xk}_ , and the shared Gumbel variables _{Gw}w∈V_ . It never evaluates or requires the draft probabilities _q_ ( _xi_ ) or _q_ ( _w_ ). Thus Gumbo multi-round verification is drafter-invariant in the sense of Rowan et al. [26].

**Proposition 23** (Restating Proposition 7) **.** _Gumbo drafting (Algorithm 1) and verification (Algorithm 2) both have O_ ( _|V|_ ) _storage and computational complexity._

_Proof._ Let _n_ = _|V|_ .

In Gumbo drafting, the algorithm computes one perturbed score

$$\log q(w) + G_w$$

for each _w ∈V_ , and then returns the top _k_ tokens by these scores. Storing the Gumbel variables, or equivalently the perturbed scores, requires _O_ ( _n_ ) storage. The scores can be computed by one pass over the vocabulary, which costs _O_ ( _n_ ) time. The top _k_ elements can also be maintained during this pass using a size- _k_ priority queue, requiring _O_ ( _n_ log _k_ ) time and _O_ ( _k_ ) additional storage. Since _k ≤ n_ , the storage is _O_ ( _n_ ); when _k_ is treated as fixed, or when a linear-time selection routine is used, the computational cost is _O_ ( _n_ ).

In Gumbo verification, the algorithm computes

$$\log p(w) + G_w$$

for each _w ∈V_ and takes the maximum. This requires one pass over the vocabulary, so the computational cost is _O_ ( _n_ ). The algorithm must store the shared Gumbel variables, or equivalently access the same Gumbel variables used during drafting, which requires _O_ ( _n_ ) storage. The maximization itself uses only _O_ (1) additional storage.

Thus both Gumbo drafting and Gumbo verification require _O_ ( _|V|_ ) storage. Their computations are linear in the vocabulary size, up to the standard top- _k_ selection step in drafting, which is _O_ ( _|V|_ ) for fixed _k_ or with linear-time selection. Therefore both algorithms have _O_ ( _|V|_ ) storage and computational complexity.

## E Dynamic Draft Trees

**Algorithm 10** Dynamic Draft Tree Reranking

```
Input: Samples x(1),··· ,(k), global acceptance rate estimator Vˆi
z(1),··· ,(k) ← argsort(Vx(1), · · · , Vx(k))
return z(1),··· ,(k)
```

**Algorithm 11** Dynamic Draft Tree Single Layer Reranking

```
Input: Samples x(1),··· ,(k), draft distribution q
z(1),··· ,(k) ← argsort(q(x(1)), · · · , q(x(k)))
return z(1),··· ,(k)
```

As introduced by Li et al. [16], dynamic draft trees primarily consist of an expansion and reranking phase. GUMBO specifically focuses on the reranking phase and how it affects the marginal distribution when the drafters are not sampled greedily.

The algorithm for reranking for a full draft tree and abstracted to a single layer is shown in Algorithms 10 and 11. Note that with Algorithm 11 in a greedy setting, _x_<sup>(1)</sup><sup>_,··· ,_(</sup><sup>_k_)</sup> = _z_<sup>(1)</sup><sup>_,··· ,_(</sup><sup>_k_)</sup> trivially.

## F Ablations

### F.1 Attribution of the Empirical Gains

We ran an ablation to separate the effects of draft-tree sampling, Gumbel-score tree expansion, and Gumbel-score tree ranking. Note that Gumbel-score calibration includes both expansion and reranking/pruning the dynamic draft tree.

Acceptance length _τ_ (mean over 16 seeds, MT-Bench; standard error _≤_ 0.05; DeepSeek-8B: first turn only):

| Model | _T_ | EAGLE | shared-Gumbel sampling/verification | Gumbel expansion | Gumbel reranking | Gumbel calibration | full |
|---|---|---|---|---|---|---|---|
| LLaMA-3.1-8B | 1.0 | 4.10 | 4.46 | 4.20 | 4.35 | 4.38 | 4.99 |
| LLaMA-3.1-8B | 1.5 | 1.08 | 1.69 | 1.08 | 1.08 | 1.08 | 2.21 |
| DeepSeek-8B | 1.0 | 4.67 | 4.68 | 4.81 | 4.91 | 5.05 | 5.04 |
| DeepSeek-8B | 1.5 | 1.20 | 1.53 | 1.22 | 1.22 | 1.22 | 1.71 |
| Vicuna-13B | 1.0 | 5.71 | 5.77 | 5.87 | 5.97 | 6.06 | 6.00 |
| Vicuna-13B | 1.5 | 1.18 | 2.14 | 1.17 | 1.17 | 1.18 | 2.89 |

As seen in the table above, the importance of each of the components depends on temperature. At _T_ = 1.0, the majority of improvement comes from calibration, particularly Gumbel-score tree reranking, while at _T_ = 1.5, sampling contributes most of the gain, and combining it with calibration pushes the average acceptance length further.

### F.2 Underperformance on LLaMA 3.3 70B

At _T_ = 1.0, the 70B target has substantially lower per-position entropy than the 8B target (80 MT-Bench questions _×_ 2 turns _×_ 16 seeds per model, verified positions; GUMBO with persistent float64 noise, tree 60/8/10, temperature-only sampling, 512-token cap per turn, one NVIDIA B200 per process, warm-up passes excluded):

| Target @ _T_ = 1.0 | mean _H_ | median _H_ | % positions _H_ < 0.01 | median max-prob |
|---|---|---|---|---|
| LLaMA-3.1-8B | 1.006 | 0.287 | 31.1% | 0.938 |
| LLaMA-3.3-70B | 0.168 | 7.9 _×_ 10<sup>_−_5</sup> | 63.6% | 1.000 |

The 70B distribution is therefore about 6 _×_ sharper on average and effectively one-hot at most positions. This near-deterministic regime leaves less room for Gumbo’s stochastic draft selection to improve acceptance.

Moreover, at every matched target-entropy bin, the 70B draft distribution diverges more from its target than the 8B draft does in terms of total variation distance (TVD):

| Target entropy (nats) | TVD 70B (_n_) | TVD 8B (_n_) | ∆(70B _−_ 8B) |
|---|---|---|---|
| < 0.01 | 0.127 (6883) | 0.082 (2976) | +0.045 |
| 0.01–0.1 | 0.389 (1093) | 0.155 (1377) | +0.234 |
| 0.1–0.5 | 0.473 (1301) | 0.256 (1620) | +0.217 |
| 0.5–1.0 | 0.490 (1158) | 0.349 (1741) | +0.141 |
| 1.0–2.0 | 0.614 (368) | 0.442 (1920) | +0.172 |
| > 2.0 | 0.730 (26) | 0.544 (2256) | +0.186 |

Gumbo helps most when the target distribution is broad enough for stochastic sampling to matter. At _T_ = 1.0, LLaMA-3.3-70B is nearly deterministic at most positions, and its weaker draft-target agreement further reduces acceptance at matched entropy.

### F.3 Runtime and Memory Breakdown

We profiled LLaMA-3.1-8B with EAGLE-3 on a single H100 using MT-Bench at _T_ = 1 (60-token tree, depth 8, top- _k_ = 10).

Runtime per decode step (share of step; ms/step):

| Component | % of step | ms/step | Attribution |
|---|---|---|---|
| Target verification (Gumbel-max coupling) | 1.75% | 1.04 | Gumbo |
| Gumbel generation | 0.14% | 0.08 | Gumbo-added |
| Gumbel buffer indexing (slice/gather/perturb) | 0.48% | 0.28 | Gumbo-added |
| Top-_k_ selection (draft sampler) | 1.80% | 1.07 | shared w/ EAGLE |
| Tree construction / reranking | 5.54% | 3.30 | shared w/ EAGLE |
| Target forward (tree decoding) | 61.5% | 36.7 | unavoidable |
| Drafter forward + KV update | 28.8% | 17.2 | shared w/ EAGLE |

The operations added specifically by Gumbo—generating and indexing the shared Gumbel noise—take 0.57 ms, or about 1.2% of each step. Coupled verification accounts for another 1.64%, but it replaces EAGLE’s existing verification stage rather than adding a new stage. About 89% of runtime remains in the target and drafter forward passes.

Gumbo adds about 6.60 MiB of persistent memory: 4.89 MiB for the reusable Gumbel buffer and 0.24 MiB for the draft-to-target ID map. This is approximately 0.039% of the 16.7 GiB model-weight footprint. The buffer is allocated once and resampled in place.

### F.4 Degradation in High-Temperature

On both LLaMA-3.1-8B and Vicuna-13B, high-temperature coincides with greater draft-target mismatch and lower token acceptance. From _T_ = 0.5 to _T_ = 1.5, root TVD rises from 0.21 to 0.55 for LLaMA-3.1-8B and from 0.18 to 0.52 for Vicuna, while Gumbo’s token acceptance falls from 0.87 to 0.55 and from 0.90 to 0.66. The resulting shorter acceptance lengths also reduce speedup.

Gumbo high-temperature decomposition — LLaMA-3.1-8B (MT-Bench)

| Metric | _T_=0.5 | _T_=1.0 | _T_=1.25 | _T_=1.5 |
|---|---|---|---|---|
| Token-level GUMBO acceptance | 0.87 | 0.82 | 0.64 | 0.55 |
| Draft _↔_ target TVD (root) | 0.21 | 0.30 | 0.52 | 0.55 |
| Avg acceptance length — GUMBO | 6.18 | 4.99 | 2.73 | 2.21 |
| Avg acceptance length — EAGLE-3 | 6.09 | 4.10 | 1.37 | 1.08 |
| Speedup vs AR — GUMBO | 3.69 _×_ | 2.98 _×_ | 1.66 _×_ | 1.36 _×_ |
| Speedup vs AR — EAGLE-3 | 3.63 _×_ | 2.47 _×_ | 0.83 _×_ | 0.67 _×_ |
| Speedup GUMBO vs EAGLE-3 | 1.02 _×_ | 1.21 _×_ | 2.00 _×_ | 2.03 _×_ |

Gumbo high-temperature decomposition for Vicuna-13B (MT-Bench)

| Metric | _T_=0.5 | _T_=1.0 | _T_=1.25 | _T_=1.5 |
|---|---|---|---|---|
| Token-level GUMBO acceptance | 0.90 | 0.87 | 0.76 | 0.66 |
| Draft _↔_ target TVD (root) | 0.18 | 0.23 | 0.43 | 0.52 |
| Avg acceptance length — GUMBO | 6.92 | 6.00 | 3.92 | 2.89 |
| Avg acceptance length — EAGLE-3 | 6.86 | 5.71 | 2.66 | 1.18 |
| Speedup vs AR — GUMBO | 3.93 _×_ | 3.57 _×_ | 2.29 _×_ | 1.80 _×_ |
| Speedup vs AR — EAGLE-3 | 4.03 _×_ | 3.52 _×_ | 1.61 _×_ | 0.74 _×_ |
| Speedup GUMBO vs EAGLE-3 | 0.97 _×_ | 1.01 _×_ | 1.42 _×_ | 2.44 _×_ |

Gumbo still substantially extends the temperature range over which speculative decoding remains beneficial. At _T_ = 1.5, EAGLE-3 falls below the autoregressive baseline—0.67× on LLaMA-3.1-8B and 0.74× on Vicuna-13B—whereas Gumbo remains a net speedup at 1.36× and 1.80×, respectively.

### F.5 SGLang Throughput Gate

To mitigate the downsides of GUMBO compared to autoregressive decoding at larger batch sizes, we implemented a one-way throughput gate. After a short warmup, it compares Gumbo’s throughput with a separately measured AR reference for the same configuration and falls back to AR when Gumbo is slower.

Gumbo speedup for LLaMA-3.1-8B for CNN/DM at _T_ = 1.0

| Batch | Ungated/AR | Decision | Gated/AR |
|---|---|---|---|
| 8 | 0.77 _×_ [0.61, 0.93] | Fall back (5/5) | 0.89 _×_ [0.86, 0.91] |
| 16 | 0.53 _×_ [0.44, 0.62] | Fall back (5/5) | 0.84 _×_ [0.83, 0.85] |
| 32 | 0.35 _×_ [0.30, 0.40] | Fall back (5/5) | 0.73 _×_ [0.70, 0.75] |

Across this three-cell sweep, the gate raises mean throughput from 0.55 _×_ to 0.82 _×_ AR and improves the worst case from 0.35 _×_ to 0.73 _×_ . The gate substantially limits the downside but does not provide a hard 1.00 _×_ floor.

We note that Figure 4 reflects both algorithmic and systems effects. Autoregressive decoding is more heavily engineered, while speculative decoding has an algorithmic advantage but lacks kernel level optimization to support dynamic draft trees. This actually gives more head-room for speculative decoding methods. Previously there was no reason to carefully optimize kernels for them. Our paper broadens the reach and adds to the community-wide effort in improving the implementation so there will be head-to-head fair comparisons soon. At the moment, we believe it is reasonable to compare with EAGLE under the same kernel-side support, so the comparison is informative on the algorithm side.
