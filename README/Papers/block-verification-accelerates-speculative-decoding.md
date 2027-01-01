# Block Verification Accelerates Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Ziteng Sun, Uri Mendlovic, Yaniv Leviathan, Asaf Aharoni, Jae Hun Ro, Ahmad Beirami, Ananda Theertha Suresh
> - **Venue/status:** ICLR 2025
> - **Published:** 2025; arXiv 2024-03-15; revision 2025-04-10
> - **Identifier:** arXiv:2403.10444v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2403.10444v3)
> - **Ingest source:** `README/Papers/pdfs/block-verification-accelerates-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2403.10444))
> - **Source SHA-256:** `d9b527802866f10046adf722c0844797971e414f0a57567ba7dd97413d6593cb`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Greedy Multi-Path Block Verification for Faster Decoding in Speculative Sampling](./greedy-multi-path-block-verification-for-faster-decoding-in-speculative-sampling.md) — Compare block and path acceptance rules, including the corrected hierarchical test.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [REST: Retrieval-Based Speculative Decoding](./rest-retrieval-based-speculative-decoding.md) — cited in references (arXiv:2311.08252)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (arXiv:2305.09781)
- **Papers:** [SpecTr: Fast Speculative Decoding via Optimal Transport](./spectr-fast-speculative-decoding-via-optimal-transport.md) — cited in references (arXiv:2310.15141)
- **Papers:** [Inference with Reference: Lossless Acceleration of Large Language Models](./inference-with-reference-lossless-acceleration-of-large-language-models.md) — cited in references (arXiv:2304.04487)
- **Papers:** [Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding](./dynamic-delayed-tree-expansion-for-improved-multi-path-speculative-decoding.md) — cites this paper (arXiv:2403.10444)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cites this paper (arXiv:2403.10444)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cites this paper (arXiv:2403.10444)
- **Papers:** [Multi-Draft Speculative Sampling: Canonical Decomposition and Theoretical Limits](./multi-draft-speculative-sampling-canonical-decomposition-and-theoretical-limits.md) — cites this paper (arXiv:2403.10444)
- **Papers:** [Revisiting Lossy Verification in Speculative Decoding: Mechanisms, Trade-offs, and Failure Modes](./revisiting-lossy-verification-in-speculative-decoding-mechanisms-trade-offs.md) — cites this paper (arXiv:2403.10444)
- **Papers:** [SpecTr-GBV: Multi-Draft Block Verification Accelerating Speculative Decoding](./spectr-gbv-multi-draft-block-verification-accelerating-speculative-decoding.md) — cites this paper (arXiv:2403.10444)
- **Papers:** [Towards Optimal Multi-draft Speculative Decoding](./towards-optimal-multi-draft-speculative-decoding.md) — cites this paper (arXiv:2403.10444)
- **Papers:** [Trees from Marginals: Autoregressive drafting with factorized priors](./trees-from-marginals-autoregressive-drafting-with-factorized-priors.md) — cites this paper (arXiv:2403.10444)

---

# BLOCK VERIFICATION ACCELERATES SPECULATIVE DECODING

**Ziteng Sun**<sup>*</sup> Google Research zitengsun@

**Uri Mendlovic**<sup>*</sup> Google Research urimend@

**Yaniv Leviathan**<sup>*</sup> Google Research leviathan@

**Asaf Aharoni**<sup>*</sup> **Jae Hun Ro**<sup>*</sup> **Ahmad Beirami**<sup>*</sup> Google Research Google Research Google Research asafaharoni@ jaero@ beirami@

**Ananda Theertha Suresh**<sup>*</sup> Google Research theertha@

> \* All emails @google.com.

## ABSTRACT

Speculative decoding is an effective method for lossless acceleration of large language models during inference. It uses a fast model to draft a block of tokens which are then verified in parallel by the target model, and provides a guarantee that the output is distributed identically to a sample from the target model. In prior works, draft verification is performed independently token-by-token. Surprisingly, we show that this approach is not optimal. We propose *Block Verification*, a simple draft verification algorithm that verifies the entire block jointly and provides additional wall-clock speedup. We prove that the proposed mechanism is optimal in the expected number of tokens produced each iteration and specifically is never worse than the standard token-level verification. Empirically, block verification provides modest but consistent wall-clock speedups over the standard token verification algorithm of 5%-8% in a range of tasks and datasets. Given that block verification does not increase code complexity, maintains the strong lossless guarantee of the standard speculative decoding verification algorithm, cannot deteriorate performance, and, in fact, consistently improves it, it can be used as a good default in speculative decoding implementations.

## 1 INTRODUCTION

Large language models (LLMs) (Chowdhery et al., 2022; Touvron et al., 2023; Achiam et al., 2023; Gemini Team et al., 2023) are often decoded through autoregressive sampling, where generating $k$ tokens requires $k$ costly serial evaluations of the model. To improve generation latency, Leviathan et al. (2022) proposed *speculative decoding*, which enables an LLM to generate several tokens concurrently. In each iteration, conditioned on the current decoded prefix, a guess of the next block of $\gamma$ tokens is made by a fast drafter (*e.g.*, a small model or a heuristic). Each of the resulting $\gamma + 1$ prefixes are then evaluated by the large target model in parallel. To guarantee that the final output follows the same distribution as that of the large model, some of the generated tokens are accepted while others are rejected. The accepted tokens<sup>1</sup> are then appended to the prefix, and the process repeats until generation ends. See Figure 1 and Algorithm 3.

> 1 With an extra token sampled from either a residual distribution or the large model distribution.

In Leviathan et al. (2022), the drafts are verified through a sequence of token-level rejection steps. More specifically, given a prefix $\mathbf{c}$, let $X_1, X_2, \ldots, X_\gamma$ be one sample block of length $\gamma$ from the draft model $M_s$, where $\forall i \le \gamma$, $X_i \sim M_s(\cdot \mid \mathbf{c}, X^{i-1})$. Using the conditional distributions under the target large model $M_b$ returned by the parallel evaluation step ($\forall 0 \le i \le \gamma$, $M_b(\cdot \mid \mathbf{c}, X^i)$), the algorithm iterates over the draft tokens sequentially, and accepts each token $X_i$ with probability

$$
\min\left\{1, \frac{M_b(X_i \mid \mathbf{c}, X^{i-1})}{M_s(X_i \mid \mathbf{c}, X^{i-1})}\right\}. \tag{1}
$$

Figure 1: One iteration of speculative decoding (Algorithm 3). The prefixes and verified tokens are in blue, the unverified tokens from the draft model are in red, and the tokens sampled from the residual distribution are underlined.

The process continues until a token is rejected, at which point an extra token is sampled, for free, according to a residual distribution (see Algorithm 1 and Leviathan et al. (2022) for more details). We refer to this algorithm as *Token Verification*. Since its introduction in Leviathan et al. (2022), this token-by-token verification procedure has been the standard for follow-up works (see Section 7).

In this work, we make the surprising observation that *the standard token verification algorithm, is not optimal*, and propose a *strictly better method*. Our key observation is that we can increase the number of accepted tokens, while maintaining the identical distribution guarantee, by *jointly verifying the entire block of draft tokens* instead of verifying each token independently. Our proposed algorithm, which we call *Block Verification*, has the following advantages:

- **Simple to use.** The algorithm is a plug-and-play replacement of the standard token verification algorithm of speculative decoding. It does not incur additional computation or code complexity costs. See Algorithms 1 and 2 for a side-by-side comparison.
- **Identical distribution.** Importantly, our method is not an approximation and maintains the identical distribution guarantee of speculative decoding (Theorem 1).
- **Optimal improvement.** With the same drafting model, the speedup of block verification is no worse than that of standard token verification. Moreover, we show that block verification is an optimal verification procedure (Theorem 2).

We empirically test *block verification* and compare it with the standard *token verification* on a range of tasks and datasets. We show that our algorithm consistently improves over block efficiency (i.e. the expected number of generated tokens) by 7%-10% and overall empirical wall clock times by 5%-8% (see Table 1). Notably, our algorithm provides improvements only through the verification phase of speculative decoding, and hence the improvements can be combined with improvements obtained from other works that aim at improving the drafting phase. Since these improvements come for free, our block verification algorithm can be used as the draft verification algorithm by default in speculative decoding implementations.

## 2 A MOTIVATING EXAMPLE

The standard token verification algorithm stochastically rejects draft tokens with a higher probability from $M_s$ than from $M_b$. This is necessary to guarantee that the generated tokens follow the same distribution as that of $M_b$. Our main observation is that considering whether to reject a block of draft tokens jointly, instead of one-by-one, can result in accepting more tokens. We now illustrate this through a simple example.

Consider the following trivial language model whose token space consists only of 2 tokens: A and B. Further, assume that both the large model *Mb* and the small model *Ms* are context-independent, and specifically that $\forall \mathbf{c}$,

$$
M_b(A) = 1/3,\quad M_b(B) = 2/3,\quad M_s(A) = 2/3,\quad M_s(B) = 1/3. \tag{2}
$$

In this setting, token verification will accept each draft token $X$ independently with probability 1 if $X = B$ and 1/2 if $X = A$. With a block size of $\gamma = 2$, since the total variation (TV) distance $d_{\mathrm{TV}}(M_b, M_s) = 1/3$, the expected number of accepted tokens<sup>2</sup> from $M_s$ with the token verification algorithm is $1 - 1/3 + (1 - 1/3)^2 = 10/9$ (see analysis in Leviathan et al. (2022)).

> 2 This is different from the number of generated token in one iteration, which is the number of accepted tokens plus one (corrected token).

**An ideal algorithm with full information.** Suppose an algorithm can decide on what tokens to accept from $M_s$ based on the *full joint distributions* of both tokens, *i.e.,*

$$
M_b(AA) = 1/9,\quad M_b(AB) = 2/9,\quad M_b(BA) = 2/9,\quad M_b(BB) = 4/9,
$$
$$
M_s(AA) = 4/9,\quad M_s(AB) = 2/9,\quad M_s(BA) = 2/9,\quad M_s(BB) = 1/9.
$$

The algorithm would have performed the following improved acceptance logic: always accept $X_1X_2$ when $X_1X_2 = AB$, $BA$, or $BB$ since $M_b(X_1X_2) \ge M_s(X_1X_2)$, and accept $AA$ with probability $M_b(AA)/M_s(AA) = 1/4$ (correcting the samples to $BB$). The expected number of accepted tokens from $M_s$ now becomes: $2(M_s(AB) + M_s(BA) + M_s(BB) + 1/4 \times M_s(AA)) = 12/9 > 10/9$. This illustrates the benefit of considering the distribution of draft blocks jointly.

**Verification with partial information.** In general the full distribution over the next block of tokens is intractable to calculate. Instead, we only have access to the conditional distributions of the next token along the *sample path* of the draft block, $M_b(\cdot \mid \mathbf{c}, X^i)$, $M_s(\cdot \mid \mathbf{c}, X^i)$ for various $i$'s. To emphasize, the ideal rejection logic does not need access to the full distribution, but care is needed in properly assigning the residual distribution. Our block verification does exactly this, as follows.

For the simple toy example describe above, we propose the following improved algorithm, which is a simplified version of the general block verification algorithm stated in Algorithm 2. When the draft tokens $X_1X_2 = AB$ or $BB$, $\Pr(\text{Accept } X_1X_2) = 1$ similar to the idealized algorithm. When $X_1X_2 = AA$, $\Pr(\text{Accept } X_1X_2) = 1/4$, and else the algorithm rejects both tokens and only corrects the first token to B since the algorithm doesn't have access to $M_b(\cdot \mid B)$. When $X_1X_2 = BA$, it always accepts B, and then accepts A with probability $1/2$ (else it corrects the second token to B). Importantly, the marginal distributions of the generated tokens at the first token and the second token are always $M_b(\cdot)$. Moreover, the algorithm only uses distributions that are conditioned on the sample path of the draft block, and hence it works in the partial information setting. We then simply add the generated tokens to the prefix and proceed to the next iteration. The expected number of accepted tokens is $2\times(M_s(AB)+M_s(BB))+(1+1/2)\times M_s(BA)+1/4\times 2\times M_s(AA) = 11/9$, which is better than the $10/9$ obtained by token verification. This example proves the following result:

**Lemma 1.** *The standard token verification algorithm of speculative decoding is not optimal.*

Note that while the expected number of accepted tokens in the example for block verification (11/9) is higher than that of the standard token verification algorithm (10/9), it is still less than that of the ideal algorithm with access to the full distribution (12/9). In Section 4, we show that block verification is indeed optimal in the partial information case, with natural assumptions.

## 3 BLOCK VERIFICATION

In this section, we extend the above intuition to develop a general block verification algorithm, which works for standard speculative decoding with partial information. The high-level idea is to couple the acceptance of each draft token with other draft tokens. To do this, the algorithm considers draft sub-blocks with different lengths, and decides whether to accept each sub-block independently. The final accepted draft block is the longest accepted sub-block in the above process. The acceptance probabilities for each sub-block and the residual distributions are carefully chosen to maintain the distribution guarantee of the final output, and achieve optimal speedup.

See Algorithm 2 for a sketch implementation of block verification, and Algorithm 1 for a sketch implementation of the standard token verification for comparison. Note that the implementations follow the same overall structure (the differences are highlighted).

**Algorithm 1** Token Verification

```text
Input: Draft block X^γ; small model distributions ∀i < γ, M_s(· | c, X^i); large model distributions ∀i ≤ γ, M_b(· | c, X^i).
1: Sample η_1, ..., η_γ ∼ U(0, 1).
2: Set τ = 0.
3: for i = 1, ... γ do
4:   Set h_i^token = min{ M_b(X_i|c,X^{i−1}) / M_s(X_i|c,X^{i−1}), 1 }.
5:   if η_i ≤ h_i^token then
6:     Set τ = i.
7:   else
8:     break.
9:   end if
10: end for
11: if τ = γ then
12:   Sample Y from M_b(· | c, X^γ).
13: else
14:   Sample Y from p_res^token(· | c, X^τ) as in Equation (3).
15: end if
16: Return X^τ, Y.
```

**Algorithm 2** Block Verification

```text
Input: Draft block X^γ; small model distributions ∀i < γ, M_s(· | c, X^i); large model distributions ∀i ≤ γ, M_b(· | c, X^i).
1: Sample η_1, ..., η_γ ∼ U(0, 1).
2: Set τ = 0, p_0 = 1.
3: for i = 1, ... γ do
4:   Set p_i = min{ p_{i−1} M_b(X_i|c,X^{i−1}) / M_s(X_i|c,X^{i−1}), 1 }.
5:   Set h_i^block as in Equation (5).
6:   if η_i ≤ h_i^block then
7:     Set τ = i.
8:   else
9:     continue.
10:   end if
11: end for
12: if τ = γ then
13:   Sample Y from M_b(· | c, X^γ).
14: else
15:   Sample Y from p_res^block(· | c, X^τ) as in Equation (4).
16: end if
17: Return X^τ, Y.
```

Residual distribution in Algorithm 1 (Line 15): $\forall x \in \mathcal{X}$,

$$
p_{\mathrm{res}}^{\mathrm{token}}(x \mid \mathbf{c}, X^i) = \frac{\max\{M_b(x \mid \mathbf{c}, X^i) - M_s(x \mid \mathbf{c}, X^i), 0\}}{\sum_{x' \in \mathcal{X}} \max\{M_b(x' \mid \mathbf{c}, X^i) - M_s(x' \mid \mathbf{c}, X^i), 0\}}. \tag{3}
$$

Residual distribution in Algorithm 2 (Line 15): $\forall x \in \mathcal{X}$,

$$
p_{\mathrm{res}}^{\mathrm{block}}(x \mid \mathbf{c}, X^i) = \frac{\max\{p_i \cdot M_b(x \mid \mathbf{c}, X^i) - M_s(x \mid \mathbf{c}, X^i), 0\}}{\sum_{x' \in \mathcal{X}} \max\{p_i \cdot M_b(x' \mid \mathbf{c}, X^i) - M_s(x' \mid \mathbf{c}, X^i), 0\}}. \tag{4}
$$

Acceptance probability in Algorithm 2 (Line 5): $h_\gamma^{\mathrm{block}} = p_\gamma$, and when $i < \gamma$,

$$
h_i^{\mathrm{block}} = \frac{\sum_{x' \in \mathcal{X}} \max\{p_i \cdot M_b(x' \mid \mathbf{c}, X^i) - M_s(x' \mid \mathbf{c}, X^i), 0\}}{\sum_{x' \in \mathcal{X}} \max\{p_i \cdot M_b(x' \mid \mathbf{c}, X^i) - M_s(x' \mid \mathbf{c}, X^i), 0\} + 1 - p_i}. \tag{5}
$$

Figure 2: The acceptance probabilities and residual distributions in Algorithms 1 and 2.

Importantly, token verification stops as soon as a token is rejected (the **break** in Line 9 of Algorithm 1), while block verification always operates on the full block. Equivalently, in token verification, $\tau = \arg\min\{\eta_i \le h_i^{\mathrm{token}}\}$ while in block verification, $\tau = \arg\max\{\eta_i \le h_i^{\mathrm{block}}\}$. This difference makes block verification tend to accept longer sub-blocks compared to token verification, resulting in higher block efficiencies. In Figure 3, we plot the empirical complementary CDF of the acceptance length for both algorithms with the toy models introduced in Equation (2) to demonstrate this.

See Algorithm 3 for the outer loop of the speculative decoding algorithm, which remains unchanged for both verification methods. See Figure 2 for additional definitions. See Appendix A for sketch Python implementations. Due to the simplicity of the change, the algorithm can be easily implemented without incurring additional code complexity in practical systems.

Figure 3: Empirical complementary CDF of $\tau$ for both algorithms with draft length $\gamma = 10$. The draft and target models are the context-independent toy models introduced in Equation (2).

**Algorithm 3** Speculative decoding (SPECDEC) (Leviathan et al., 2022)

```text
Input: Prefix c, target model M_b, draft model M_s. Draft length γ. Verification algorithm VERIFY.
1: while E.O.S ∉ (X^τ, Y) do
2:   Sample X_1, ..., X_γ ∼ M_s(· | c) using autoregressive sampling, keep the conditional probabilities at each step M_s(· | c, X^i) for i = 0, ..., γ − 1. {Obtain draft block.}
3:   Call the large model M_b and compute conditional probabilities M_b(· | c, X^i) for i = 0, 1, ..., γ in parallel. {Parallel scoring.}
4:   Get the accepted tokens with draft verification {Draft verification and correction.}
     X^τ, Y = VERIFY(X^γ, {M_s(· | c, X^i)}_{i=0}^{γ−1}, {M_b(· | c, X^i)}_{i=0}^{γ}).
5:   c ← c, X^τ, Y. {Add decoded tokens to the prefix.}
6: end while
```

**Theoretical guarantees.** Speculative decoding with block verification preserves the distribution of its outputs (Theorem 1). Moreover, block verification achieves the *optimal* speedup among all valid draft verification algorithms in the outer loop of speculative decoding (Algorithm 3), resulting in a strict improvement over the standard token verification (Theorem 2). We defer the formal statements and the intuitions the parameter choices in Algorithm 2 to Section 4.

## 4 THEORETICAL GUARANTEES

In this section, we present the formal theoretical guarantees of block verification. Notably, that it produces the correct distribution and that it is optimal in terms of the expected number of generated tokens. Let $M^*(\cdot \mid \mathbf{c})$ denote the distribution of the sequence up to the end of the generative process under model $M$ and context $\mathbf{c}$.

**Definition 1** (Valid draft verification algorithm). A draft verification algorithm VERIFY takes the draft block $X^\gamma$, small model distributions and large model distributions along the sample path, namely $\forall i < \gamma, M_s(\cdot \mid \mathbf{c}, X^i)$ and $\forall i \le \gamma, M_b(\cdot \mid \mathbf{c}, X^i)$ as inputs, and outputs a prefix $X^\tau, \tau \le \gamma$ of $X^\gamma$, and an additional token $Y$. VERIFY is said to be a valid draft verification algorithm if $\forall \mathbf{c}$, models $M_s, M_b$, and block length $\gamma$, the outputs of Algorithm 3 (SPECDEC) with verification algorithm VERIFY satisfy

$$
\mathrm{SPECDEC}(\mathbf{c}, M_b, M_s, \gamma, \mathrm{VERIFY}) \sim_p M_b^*(\cdot \mid \mathbf{c}), \tag{6}
$$

*i.e.*, the distribution of the outputs is preserved.

> 3 We use $\sim_p$ to denote that two distributions are the same.

Note for example that the standard token verification algorithm is a valid draft verification algorithm (Appendix A.1 in Leviathan et al. (2022)).

We now claim the following:

**Theorem 1.** *Block verification (Algorithm 2) is a valid draft verification algorithm.*

In other words, speculative decoding with block verification preserves the distribution of the output sequence.

We now further claim that block verification is optimal for all valid draft verification algorithms<sup>4</sup>.

> 4 We use BLOCKVERIFY and TOKENVERIFY to denote block verification and token verification respectively when convenient.

**Theorem 2.** *For $i > 0$, let $N(i)$ be the number of decoded tokens after $i$ iterations in Algorithm 3. For any valid draft verification algorithm VERIFY in Definition 1, we have $\forall \mathbf{c}, M_s, M_b, \gamma$, and $i$,*

$$
\mathbb{E}_{\mathrm{BLOCKVERIFY}}[N(i)] \ge \mathbb{E}_{\mathrm{VERIFY}}[N(i)],
$$

*where the randomness is over the randomness of the draft block and the randomness of the algorithm.*

*In particular,*

$$
\mathbb{E}_{\mathrm{BLOCKVERIFY}}[N(i)] \ge \mathbb{E}_{\mathrm{TOKENVERIFY}}[N(i)].
$$

In other words, among all valid verification algorithms, speculative decoding with block verification decodes the highest number of tokens in expectation in a fixed number of iterations. Note that since the computation overhead added by block verification is negligibly small, this establishes the overall optimality of the block verification algorithm. In particular, block verification provides a greater speedup than the standard token verification. We defer the proofs to Appendix B. Below we give intuitions on the algorithm changes that contribute to achieving the above guarantees.

**Intuition on parameter choices and theoretical guarantees.** The key quantities for achieving the speedup and distribution matching guarantees are $p_i$'s. In Lemma 3 in Appendix B.1, we show that $p_i$ corresponds to the probability that the sub-block $X^i$ will be kept in the final output. This is guaranteed by choosing the per-step acceptance probability properly since block verification keeps the longest accepted sub-block. Next we discuss how $p_i$'s contribute to the distribution matching and optimality guarantees.

*Distribution matching guarantee (Theorem 1).* To start, we ignore the minimum operation in the recursive definition of $p_i$'s. In such case, each $p_i$ is simply $M_b(X^i \mid \mathbf{c})/M_s(X^i \mid \mathbf{c})$, which is an upper bound on the actual $p_i$'s. As shown in Lemma 3, for any $X^i$, the probability that it is in the accepted block is $M_s(X^i)p_i(X^i)$. Since the draft block $X^i$ is generated with probability $M_s(X^i \mid \mathbf{c})$, this guarantees that the probability of getting $X^i$ by accepting it from the draft will be at most $M_b(X^i \mid \mathbf{c})$, and hence the algorithm is not accepting $X^i$ more than needed.

The remaining part is to choose a suitable residual distribution $p_{\mathrm{res}}^{\mathrm{block}}$'s so that the distribution on the next token follows *Mb*(· ∣ X<sup>i</sup>). Note that for any possible next token $x$, (X<sup>i</sup>, x) could also be obtained by accepting X<sup>i+1</sup> when $X_{i+1} = x$, with a probability of *Ms*(X<sup>i</sup>, x)$p_{i+1}$(X<sup>i</sup>, x), which should be subtracted to obtain the residual mass on (X<sup>i</sup>, x). This leads to the choice of $p_{\mathrm{res}}^{\mathrm{block}}$ in Equation (4) after proper normalization.

*Optimality guarantee (Theorem 2).* For optimality guarantee, the main proof is to show that for any prefix $X^i$ in the draft block, $p_i(X^i)$ is the maximum probability that a valid verification algorithm can accept $X^i$, which is stated in Lemma 4. This implies that in one iteration, block verification accepts the most tokens in expectation, and the multi-iteration case can be obtained by an induction argument.

To see that why $p_i(X^i)$ is the upper bound on the acceptance probability, we show that this is necessary to guarantee that for any prefix $X^i$ that could be obtained from multiple draft sample paths, the distribution over subsequent tokens are always the same $M_b(\cdot \mid \mathbf{c}, X^i)$. This enables block verification to be used as a plug-and-play replacement of token verification in the outer loop of speculative decoding (Algorithm 3).

Finally, we note that the optimality guarantee holds for all verification algorithms that can be used in Algorithm 3 as is. Specifically, there exist verification procedures that force the decoding logic to depend on the previous accept/reject decisions that produce more accepted tokens in average *in one iteration*. However, this will affect the decoding speed in subsequent iterations. In Appendix C, we present such an algorithm and name it *greedy block verification*. We empirically observe that block verification consistently outperforms it, so we include it mainly as a theoretical result.

## 5 EXPERIMENT SETUP

We conduct experiments using PALM-2 models (Chowdhery et al., 2022), and Vicuna models (Chiang et al., 2023).

For the experiments on PALM-2 models, we use PALM-2-S as the large target model and PALM-2-XXS / PALM-2-XXXS as the small drafter model. The order of the sizes of the models is PALM-2-XXXS $<$ PALM-2-XXS $<$ PALM-2-S. We evaluate on prompts from a wide range of datasets and tasks, including language modeling with one-billion language benchmark (LM1B) (Chelba et al., 2013), ChatGPT prompts sourced from LearnGPT (GPT Prompt) (Rashad, 2023), reasoning questions (WebQA) (Berant et al., 2013), physical commonsense reasoning questions (PIQA) (Bisk et al., 2020), scraped conversations with ChatGPT (ShareGPT) (Rashad, 2023; RyokoAI, 2023), summarization tasks (XSum) (Narayan et al., 2018), grade school math problems (GSM8K) (Cobbe et al., 2021), and German to English translation (WMT DeEn) (Bojar et al., 2014). For all datasets, we decode the first 1000 prompts using a max input prompt length of 512 and decode up to 128 output tokens. We use a batch size of 1 in all experiments except for the experiments in Appendix D.1. Note that since our method only modifies the verification phase of the algorithm and doesn't introduce additional draft tokens, the speedup we get is independent of the batch size. We use a temperature of 1.0 for the experiments on PALM-2 models.

For Vicuna family of models (Chiang et al., 2023), we conduct the set of experiments in Spec-Bench (Xia et al., 2024). We discussed detailed settings for these expereiments in Section 6.2.

## 6 RESULTS

We focus our main experiments on the comparison between block verification and token verification. Recent works (Sun et al., 2023; Miao et al., 2023) have extended speculative decoding to the case with multiple draft blocks to improve block efficiency. However, these methods also increase the required computation from the large model to verify the drafts, which is undesirable when query batching is performed. We empirically show that our method outperforms these methods in the large batch setting even with only one draft block. We defer the results to Appendix D.1 and focus on the one draft case in the main section below.

### 6.1 EXPERIMENTAL RESULTS ON PALM-2 MODELS

We empirically compare speculative decoding with block verification to speculative decoding with token verification, and find that block verification provides small yet consistent improvements in a wide range of settings, both when measuring idealized *block efficiency* and real world *wall clock time*.

*Block efficiency* measures the speedup in an idealized settings where we neglect the evaluation time of the draft model and assume that we have enough compute capacity for evaluating the large model on all draft prefixes in parallel. Specifically, it measures the average number of decoded tokens per serial call to the target model. We observe consistent improvements for all datasets and draft models. For $\gamma = 8$ with PALM-2-XXS as the drafter, the improvement in block efficiency ranges from 7.00% to 10.06% with an average of 8.30%.

We also observe consistent improvements in *wall clock time*, which measures the actual speedup, including all the real-world overheads. See (Leviathan et al., 2022; Chen et al., 2023a) for a more detailed discussion of these overheads. For $\gamma = 8$ with PALM-2-XXS as the drafter, the improvement in block efficiency ranges from 5.36% to 8.14% with an average of 6.49%. The detailed numbers for this setting are listed in Table 1.

Table 1: Speedup comparison between token verification (TOKENV) and block verification (BLOCKV) with $\gamma = 8$ with PALM-2-S as the target model and PALM-2-XXS as the draft model on various datasets and tasks. We list the average and standard deviation across 3 runs with different seeds on 1000 test prompts.

| Dataset | Block efficiency TOKENV | Block efficiency BLOCKV | Block efficiency Improve. ↑% | Wall clock time speedup over baseline TOKENV | Wall clock time speedup over baseline BLOCKV | Wall clock time speedup over baseline Improve. ↑% |
|---|---|---|---|---|---|---|
| LM1B | 3.21 ± 0.01 | 3.49 ± 0.02 | 8.68 ± 0.79 | 2.17 ± 0.01 | 2.32 ± 0.01 | 6.85 ± 0.74 |
| GPT Prompt | 3.41 ± 0.04 | 3.76 ± 0.02 | 10.06 ± 1.66 | 2.30 ± 0.02 | 2.48 ± 0.01 | 8.14 ± 1.55 |
| WebQA | 3.44 ± 0.01 | 3.70 ± 0.01 | 7.53 ± 0.24 | 2.32 ± 0.00 | 2.45 ± 0.01 | 5.75 ± 0.22 |
| PIQA | 3.40 ± 0.02 | 3.68 ± 0.00 | 8.30 ± 0.62 | 2.29 ± 0.01 | 2.44 ± 0.00 | 6.52 ± 0.58 |
| ShareGPT | 3.34 ± 0.01 | 3.62 ± 0.03 | 8.45 ± 0.98 | 2.25 ± 0.01 | 2.40 ± 0.02 | 6.68 ± 0.91 |
| XSum | 3.49 ± 0.02 | 3.76 ± 0.01 | 7.63 ± 0.94 | 2.35 ± 0.01 | 2.49 ± 0.01 | 5.82 ± 0.88 |
| GSM8K | 3.81 ± 0.01 | 4.15 ± 0.03 | 8.74 ± 0.56 | 2.55 ± 0.01 | 2.73 ± 0.02 | 6.84 ± 0.51 |
| WMT-DeEn | 3.19 ± 0.01 | 3.41 ± 0.02 | 7.00 ± 0.78 | 2.15 ± 0.01 | 2.27 ± 0.01 | 5.36 ± 0.73 |
| Average | 3.41 | 3.70 | 8.30 | 2.30 | 2.45 | 6.49 |

**The effect of draft length $\gamma$.** We also perform comparisons of the algorithms for other block lengths ($\gamma = 4$ and $\gamma = 6$) and observe consistent improvements. We plot the average improvement over all datasets in Figure 5 with the numbers in Figure 4. With the same drafter, the relative improvement of block verification over token verification increases as $\gamma$ increases. This is consistent with our intuition since when $\gamma = 1$, the two algorithms are the same and as $\gamma$ increases, block verification would benefit more from coordinating the acceptance rule considering the realization of all tokens in the draft block.

As shown in Figure 4, similar to token verification, the block efficiency of block verification increases as $\gamma$ increases. However, the wall clock speedup peaks at a certain draft length ($\gamma = 4$ or $\gamma = 6$ for all settings) due to the increased computation cost in the verification phase. Hence we focus on $\gamma \le 8$ in our experiments.

**The effect of the drafter.** We also consider the effect of the quality of the drafter on the improvement. In Figure 4, we list the average block efficiency and wall clock speed up under different draft lengths for both drafters. Note that PALM-2-XXS is a larger model than PALM-2-XXXS, and hence a better drafter in terms of quality, as demonstrated by the better average block efficiencies in the table. In Figure 5, we plot the average improvement under different drafter models, PALM-2-XXS and PALM-2-XXXS. The improvements hold for both drafters. And the relative improvement in block efficiency under PALM-2-XXS is greater than that under PALM-2-XXXS. This shows that the improvement obtained from block verification can be combined with the improvement on the quality of the drafter, and the improvement might be more significant under better drafters.

Detailed results for experiments performed with different drafters, different datasets, and different draft lengths are listed in Appendix D.

### 6.2 EXPERIMENTAL RESULTS ON SPEC-BENCH WITH VICUNA MODELS

We also conduct the set of experiments proposed in Spec-Bench (Xia et al., 2024) with Vicuna family of models (Chiang et al., 2023). The benchmark includes various generation subtasks including multi-turn conversation, retrieval-augmented generation, summarization, translation, question answering, and mathematical reasoning. See Xia et al. (2024) for a detailed discussion of the subtasks. For all experiments in this section, we use a single NVIDIA H100 GPU with a batch size of 1 and a max generation length of 1024. We use Vincuna-7B-v1.3 as the target model and Vincuna-68M as the draft model. To study the effect of temperature, we consider temperatures in $\{0.2, 0.6, 1.0\}$ and fix $\gamma = 8$. The results are listed in Table 2. The reported numbers are the average of 3 runs.

| $\gamma$ | Drafter | TOKENV BE | TOKENV WS | BLOCKV BE | BLOCKV WS |
|---|---|---|---|---|---|
| 4 | XXS | 2.89 | 2.44 | 2.99 | 2.50 |
| | XXXS | 2.35 | 2.36 | 2.43 | 2.43 |
| 6 | XXS | 3.23 | 2.43 | 3.43 | **2.54** |
| | XXXS | 2.50 | 2.39 | 2.63 | 2.50 |
| 8 | XXS | 3.41 | 2.30 | **3.70** | 2.45 |
| | XXXS | 2.57 | 2.28 | 2.73 | 2.40 |

Figure 4: Table on average block efficiency (BE) and wall clock speedup (WS) across all datasets for token verification (TOKENV) and block verification (BLOCKV) with different $\gamma$. The large model is PALM-2-S and the drafter model is either PALM-2-XXS (XXS) or PALM-2-XXXS (XXXS).

Figure 5: Average relative improvement of block verification over token verification in block efficiency (BE) and wall clock speedup (WS) across all datasets for different drafters and draft lengths.

Our algorithm obtains consistent improvement compared to token verification (up to 8.7% in block efficiency and up to 6.7% in wall clock speedup) across different draft lengths for all temperatures bigger than 0. This demonstrates the applicability of our method for different families of models.

**The effect of temperature.** Note that for temperature of 0, which corresponds to greedy decoding, our algorithm degenerates to token verification and doesn't provide additional speedups. In non-zero temperature settings, the advantage is consistent and the additional improvement is higher for larger temperatures. The observation is consistent with the intuition behind the algorithm, which obtains improvement on block efficiency by coordinating the randomness in the acceptance decisions at different token locations.

Table 2: Speedup comparisons between token verification (TOKENV) and block verification (BLOCKV) on Spec-Bench (Xia et al., 2024) for temperature $T \in \{0.2, 0.6, 1.0\}$. We use Vicuna-7B-v1.3 as the target model and Vicuna-68M as the draft model. $\gamma = 8$ for all experiments and each number is an average of 3 runs.

| $T$ | Block efficiency TOKENV | Block efficiency BLOCKV | Block efficiency Improve. ↑% | Wall clock speedup over baseline TOKENV | Wall clock speedup over baseline BLOCKV | Wall clock speedup over baseline Improve. ↑% |
|---|---|---|---|---|---|---|
| 0.2 | 2.75 | 2.85 | 3.72 | 1.22 | 1.24 | 1.66 |
| 0.6 | 2.75 | 2.90 | 5.32 | 1.23 | 1.29 | 4.24 |
| 1.0 | 2.79 | 3.04 | 8.70 | 1.27 | 1.34 | 6.07 |

## 7 RELATED WORK

**Parallel decoding.** Our work improves speculative decoding (Leviathan et al., 2022), a framework for decoding several tokens concurrently. *Draft and verify* (Stern et al., 2018) was an earlier work, which proposed to independently predict and decode several tokens in parallel, for the greedy decoding case (zero temperature). Speculative decoding has later also been proposed in Chen et al. (2023a).

**Single draft improvements.** There have been many works aiming to improve speculative decoding without making use of more than one decoding draft. In Table 3, we list a set of works in the draft and verify framework with a breakdown of their drafting and verification algorithms. See Xia et al. (2024) for a comprehensive study. In the single-draft case, several works have worked on improving the drafting phase of speculative decoding (He et al., 2023; Chen et al., 2023b; Sun et al., 2024; Zhou et al., 2023; Liu et al., 2023; Gloeckle et al., 2024; Zhang et al., 2024; Elhoushi et al., 2024). However, these algorithms all use the same token verification algorithm. Our proposed block verification algorithm can be used in tandem with the drafting techniques in Table 3, yielding combined gains. We leave a more systematic study of the improvement of block verification in these cases for future study.

Table 3: Recent works based on the draft and verify framework. Temperature 0 refers to greedy decoding and non-zero temperature refers to sampling.

| Work | # drafts | Temp. | Drafting | Verification |
|---|---|---|---|---|
| Stern et al. (2018) | 1 | 0 | parallel softmax layers | token matching |
| Yang et al. (2023) | 1 | 0 | additional text | token matching |
| Leviathan et al. (2022) | 1 | ≥0 | small LM | TOKENVERIFY (Algorithm 1) |
| Chen et al. (2023a) | 1 | ≥0 | small LM | TOKENVERIFY (Algorithm 1) |
| He et al. (2023) | 1 | ≥0 | database retrieval | TOKENVERIFY (Algorithm 1) |
| Chen et al. (2023b) | 1 | ≥0 | cascade of small LMs | TOKENVERIFY (Algorithm 1) |
| Sun et al. (2024) | 1 | ≥0 | hierarchical drafters | TOKENVERIFY (Algorithm 1) |
| Zhou et al. (2023) | 1 | ≥0 | distilled small LMs | TOKENVERIFY (Algorithm 1) |
| Liu et al. (2023) | 1 | ≥0 | distilled small LMs | TOKENVERIFY (Algorithm 1) |
| Gloeckle et al. (2024) | 1 | ≥0 | parallel softmax layers | TOKENVERIFY (Algorithm 1) |
| Zhang et al. (2024) | 1 | ≥0 | layer skip | TOKENVERIFY (Algorithm 1) |
| Elhoushi et al. (2024) | 1 | ≥0 | early exit | TOKENVERIFY (Algorithm 1) |
| **This work** | 1 | ≥0 | small LM | BLOCKVERIFY (Algorithm 2) |
| Sun et al. (2023) | ≥2 | ≥0 | small LM | SpecTr |
| Miao et al. (2023) | ≥2 | ≥0 | small LM | multi-round TOKENVERIFY |
| Li et al. (2024) | ≥2 | ≥0 | small LM | multi-round TOKENVERIFY |
| Chen et al. (2024) | ≥2 | ≥0 | small LM | multi-round TOKENVERIFY |

The only other work that we are aware of that improves the verification step in speculative decoding is the independent work of Hu and Huang (2024), which uses tree Monte Carlo to improve speculative decoding in the single draft case, and have proved that their algorithm improves over token verification. On the contrary, we prove that our algorithm achieves the optimal speedup among all valid verification algorithms, including theirs. Our algorithm also requires minimal changes to the original token verification algorithm, making it easy to implement and adapt everywhere in practice.

**Multiple drafts.** Recently, speculative decoding is extended to multiple drafts (Sun et al., 2023; Miao et al., 2023) and new verification algorithms for the multi-draft scenario are proposed (Li et al., 2024; Chen et al., 2024). While increasing the number of draft sequences has shown to improve the overall speedup, it comes at the cost of more computation. In Appendix D.1, we show that in the large batch setting, where the inference is less memory bound, our method outperforms these methods without increasing the number of draft blocks. In all of these works, the verification algorithm is a generalization of the token verification procedure. Extending block verification to the multi-sample case is an interesting future direction.

## 8 DISCUSSION

We showed that the standard *token verification* algorithm used by speculative decoding is not optimal. Further, we proposed a new verification algorithm, *block verification* and proved that it is an optimal verification algorithm. We also demonstrated empirically that block verification consistently outperforms token verification in a range of tasks. While the theoretical proofs are somewhat involved, the actual implementation of block verification is not more complex than the standard algorithm (see Appendix A), and since our proposed algorithm can only perform better, never worse, than the standard token verification algorithm (see Theorem 2), it can be used as a good default in speculative decoding implementations.

## REFERENCES

- J. Achiam, S. Adler, S. Agarwal, L. Ahmad, I. Akkaya, F. L. Aleman, D. Almeida, J. Altenschmidt, S. Altman, S. Anadkat, et al. Gpt-4 technical report. *arXiv preprint arXiv:2303.08774*, 2023.
- J. Berant, A. Chou, R. Frostig, and P. Liang. Semantic parsing on Freebase from question-answer pairs. In D. Yarowsky, T. Baldwin, A. Korhonen, K. Livescu, and S. Bethard, editors, *Proceedings of the 2013 Conference on Empirical Methods in Natural Language Processing*, pages 1533–1544, Seattle, Washington, USA, Oct. 2013. Association for Computational Linguistics. URL https://aclanthology.org/D13-1160.
- Y. Bisk, R. Zellers, R. Le bras, J. Gao, and Y. Choi. Piqa: Reasoning about physical commonsense in natural language. *Proceedings of the AAAI Conference on Artificial Intelligence*, 34(05):7432–7439, Apr. 2020. doi: 10.1609/aaai.v34i05.6239. URL https://ojs.aaai.org/index.php/AAAI/article/view/6239.
- O. Bojar, C. Buck, C. Federmann, B. Haddow, P. Koehn, J. Leveling, C. Monz, P. Pecina, M. Post, H. Saint-Amand, R. Soricut, L. Specia, and A. s. Tamchyna. Findings of the 2014 workshop on statistical machine translation. In *Proceedings of the Ninth Workshop on Statistical Machine Translation*, pages 12–58, Baltimore, Maryland, USA, June 2014. Association for Computational Linguistics. URL http://www.aclweb.org/anthology/W/W14/W14-3302.
- C. Chelba, T. Mikolov, M. Schuster, Q. Ge, T. Brants, P. Koehn, and T. Robinson. One billion word benchmark for measuring progress in statistical language modeling. *arXiv preprint arXiv:1312.3005*, 2013.
- C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023a.
- Z. Chen, X. Yang, J. Lin, C. Sun, J. Huang, and K. C.-C. Chang. Cascade speculative drafting for even faster llm inference. *arXiv preprint arXiv:2312.11462*, 2023b.
- Z. Chen, A. May, R. Svirschevski, Y. Huang, M. Ryabinin, Z. Jia, and B. Chen. Sequoia: Scalable, robust, and hardware-aware speculative decoding, 2024.
- W.-L. Chiang, Z. Li, Z. Lin, Y. Sheng, Z. Wu, H. Zhang, L. Zheng, S. Zhuang, Y. Zhuang, J. E. Gonzalez, I. Stoica, and E. P. Xing. Vicuna: An open-source chatbot impressing gpt-4 with 90%* chatgpt quality, March 2023. URL https://lmsys.org/blog/2023-03-30-vicuna/.
- A. Chowdhery, S. Narang, J. Devlin, M. Bosma, G. Mishra, A. Roberts, P. Barham, H. W. Chung, C. Sutton, S. Gehrmann, et al. Palm: Scaling language modeling with pathways. *arXiv preprint arXiv:2204.02311*, 2022.
- K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.
- M. Elhoushi, A. Shrivastava, D. Liskovich, B. Hosmer, B. Wasti, L. Lai, A. Mahmoud, B. Acun, S. Agarwal, A. Roman, A. A. Aly, B. Chen, and C.-J. Wu. Layerskip: Enabling early exit inference and self-speculative decoding, 2024.
- Gemini Team, R. Anil, S. Borgeaud, Y. Wu, J.-B. Alayrac, J. Yu, R. Soricut, J. Schalkwyk, A. M. Dai, A. Hauth, et al. Gemini: a family of highly capable multimodal models. *arXiv preprint arXiv:2312.11805*, 2023.
- F. Gloeckle, B. Y. Idrissi, B. Rozi`ere, D. Lopez-Paz, and G. Synnaeve. Better & faster large language models via multi-token prediction, 2024.
- Z. He, Z. Zhong, T. Cai, J. D. Lee, and D. He. Rest: Retrieval-based speculative decoding. *arXiv preprint arXiv:2311.08252*, 2023.
- Z. Hu and H. Huang. Accelerated speculative sampling based on tree monte carlo. In *Forty-first International Conference on Machine Learning*, 2024. URL https://openreview.net/forum?id=stMhi1Sn2G.
- W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the 29th Symposium on Operating Systems Principles*, SOSP '23, page 611–626, New York, NY, USA, 2023. Association for Computing Machinery. ISBN 9798400702297. doi: 10.1145/3600006.3613165. URL https://doi.org/10.1145/3600006.3613165.
- Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, pages 19274–19286. PMLR, 2022.
- Y. Li, F. Wei, C. Zhang, and H. Zhang. Eagle: Speculative sampling requires rethinking feature uncertainty, 2024.
- X. Liu, L. Hu, P. Bailis, I. Stoica, Z. Deng, A. Cheung, and H. Zhang. Online speculative decoding, 2023.
- X. Miao, G. Oliaro, Z. Zhang, X. Cheng, Z. Wang, R. Y. Y. Wong, Z. Chen, D. Arfeen, R. Abhyankar, and Z. Jia. Specinfer: Accelerating generative llm serving with speculative inference and token tree verification. *arXiv preprint arXiv:2305.09781*, 2023.
- S. Narayan, S. B. Cohen, and M. Lapata. Don't give me the details, just the summary! topic-aware convolutional neural networks for extreme summarization. *ArXiv*, abs/1808.08745, 2018.
- J. P. Quirk and R. Saposnik. Admissibility and measurable utility functions. *The Review of Economic Studies*, 29(2):140–146, 1962.
- M. Rashad. Chatgpt-prompts. https://huggingface.co/datasets/MohamedRashad/ChatGPT-prompts, 2023.
- RyokoAI. Sharegpt. https://huggingface.co/datasets/RyokoAI/ShareGPT52K, 2023.
- M. Stern, N. Shazeer, and J. Uszkoreit. Blockwise parallel decoding for deep autoregressive models. *Advances in Neural Information Processing Systems*, 31, 2018.
- H. Sun, Z. Chen, X. Yang, Y. Tian, and B. Chen. Triforce: Lossless acceleration of long sequence generation with hierarchical speculative decoding, 2024.
- Z. Sun, A. T. Suresh, J. H. Ro, A. Beirami, H. Jain, and F. Yu. Spectr: Fast speculative decoding via optimal transport. *arXiv preprint arXiv:2310.15141*, 2023.
- H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, T. Lacroix, B. Rozi`ere, N. Goyal, E. Hambro, F. Azhar, et al. Llama: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*, 2023.
- C. Villani et al. *Optimal transport: old and new*, volume 338. Springer, 2009.
- H. Xia, Z. Yang, Q. Dong, P. Wang, Y. Li, T. Ge, T. Liu, W. Li, and Z. Sui. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In L.-W. Ku, A. Martins, and V. Srikumar, editors, *Findings of the Association for Computational Linguistics ACL 2024*, pages 7655–7671, Bangkok, Thailand and virtual meeting, Aug. 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.findings-acl.456. URL https://aclanthology.org/2024.findings-acl.456.
- N. Yang, T. Ge, L. Wang, B. Jiao, D. Jiang, L. Yang, R. Majumder, and F. Wei. Inference with reference: Lossless acceleration of large language models. *arXiv preprint arXiv:2304.04487*, 2023.
- J. Zhang, J. Wang, H. Li, L. Shou, K. Chen, G. Chen, and S. Mehrotra. Draft & verify: Lossless large language model acceleration via self-speculative decoding, 2024.
- Y. Zhou, K. Lyu, A. S. Rawat, A. K. Menon, A. Rostamizadeh, S. Kumar, J.-F. Kagy, and R. Agarwal. Distillspec: Improving speculative decoding via knowledge distillation, 2023.

## A PYTHON IMPLEMENTATION

In this section we provide a sketch implementation of block verification (Algorithm 2) in Python. Note that these are meant for illustration purposes only and are not fit for practical use.

Let $V = |\mathcal{X}|$ be the size of the vocabulary. The inputs to the algorithm are:

- ps: an $(γ+1)× V$ numpy array with the distributions from the large model *Mb*(· ∣ **c**, X<sup>i</sup>);
- qs: an $γ × V$ numpy array with the distributions from the draft model *Ms*(· ∣ **c**, X<sup>i</sup>);
- drafts: a length-$\gamma$ numpy array with the ids of the draft tokens $X^\gamma$;

```python
def block_verification(
    ps: np.ndarray, qs: np.ndarray, drafts: np.ndarray) -> list[int]:
    draft_length, vocab_size = qs.shape
    qs.resize((draft_length+1, vocab_size))  # Append a zero vector
    token_sequence = []  # Will include the token sequence we return
    accept_probability = 1.0  # Acceptance prob. for each sub-block
    probability_ratios = ps / qs
    # Add one token to indicate rejecting the sequence
    vocab_plus_one = np.arange(vocab_size + 1)
    for token_index, token_value in enumerate(xs):
        # Unnormalized residual probability
        sampling_weights[:vocab_size] = np.maximum(
            0, ps[token_index] * accept_probability - qs[token_index])
        # Unnormalized probability of rejecting the sequence
        sampling_weights[vocab_size] = 1 - accept_probability
        sampling_weights /= np.sum(sampling_weights)
        chosen_token = np.random.choice(vocab_plus_one,
                                        p=sampling_weights)
        # Update the sequence
        if chosen_token < vocab_size:
            token_sequence = xs[:token_index] + [chosen_token]
        # Update the acceptance probability
        accept_probability = min(1, probability_ratios[
            token_index, token_value] * accept_probability)
    return token_sequence
```

For reference, here is a sketch implementation of the token verification algorithm (Algorithm 1):

```python
def token_verification(
    ps: np.ndarray, qs: np.ndarray, drafts: np.ndarray) -> list[int]:
    draft_length, vocab_size = qs.shape
    qs.resize((draft_length+1, vocab_size))  # Append a zero vector.
    token_sequence = []  # Will include the token sequence we return
    probability_ratios = ps / qs
    token_index = 0
    vocab_range = np.arange(vocab_size)
    for token_value in xs:
        accept_probability = probability_ratios[token_index, token_value]
        if (not np.isfinite(accept_probability) or
                np.random.random() > accept_probability):  # Rejection
            break
        token_index += 1
        token_sequence.append(token_value)
        # Calculate the residual distribution
        sampling_weights = np.maximum(0, ps[token_index] - qs[token_index])
        sampling_weights /= np.sum(sampling_weights)
    token_sequence.append(np.random.choice(vocab_range,
                                           p=sampling_weights))
    return token_sequence
```

## B FORMAL PROOFS

We start by setting up a few necessary notations. Let $\mathcal{X}$ be the space of output tokens. For $\ell > 1$, we use $M^\ell(\cdot \mid \mathbf{c})$ to denote the joint distribution of the next $\ell$ tokens conditioned on the prefix under $M$, *i.e.*, for all $x_1, \ldots x_\ell \in \mathcal{X}^\ell$, $M^\ell(x_1, \ldots, x_\ell \mid \mathbf{c}) = \prod_{i=1}^{\ell} M(x_i \mid \mathbf{c}, x^{i-1})$. We use $M^*(\cdot \mid \mathbf{c})$ to denote the distribution of the sequence up to the end of the generative process. Below we first describe a necessary and sufficient condition for a valid draft verification algorithm in Algorithm 3.

**Lemma 2.** *$\forall \mathbf{c}, M_s, M_b, \gamma$, let $X^\gamma$ be generated from $M_s^\gamma(\cdot \mid \mathbf{c})$, and*

$$
X^\tau, Y = \mathrm{VERIFY}(X^\gamma, \{M_s(\cdot \mid \mathbf{c}, X^i)\}_{i=0}^{\gamma-1}, \{M_b(\cdot \mid \mathbf{c}, X^i)\}_{i=0}^{\gamma}).
$$

*Let $Z^{\gamma-\tau}$ be generated from $M_b^{\gamma-\tau}(\cdot \mid \mathbf{c}, X^\tau, Y)$.*

*VERIFY is a valid draft verification algorithm (Definition 1) if and only if $\forall \mathbf{c}, M_s, M_b, \gamma$,*

$$
X^\tau, Y, Z^{\gamma-\tau} \sim_p M_b^{\gamma+1}(\cdot \mid \mathbf{c}). \tag{7}
$$

*Proof.* We first prove the forward direction (Equation (7) implies that VERIFY satisfies Definition 1) by induction on the maximum generation length of $M_b(\cdot \mid \mathbf{c})$. When the maximum generation length is 0, for all new context $\mathbf{c}'$, we have the next token is a point mass over E.O.S, *i.e.*,

$$
M_b(x \mid \mathbf{c}, \mathbf{c}') = \delta\{x = \mathrm{E.O.S}\}.
$$

Then Equation (7) implies that VERIFY will only output E.O.S, which is the same as Definition 1. Suppose Equation (6) holds for all context and $M_b$ with generation length at most $T$, for a context $\mathbf{c}$ and $M_b$ with maximum generation length at most $T + 1$, we have that the output of $\mathrm{SPECDEC}(\mathbf{c}, M_b, M_s, \gamma, \mathrm{VERIFY})$ is

$$
X^\tau, Y, \mathrm{SPECDEC}((\mathbf{c}, X^\tau, Y), M_b, M_s, \gamma, \mathrm{VERIFY}).
$$

Let $Z^{\gamma-\tau}$ be the first $\gamma - \tau$ tokens from $\mathrm{SPECDEC}((\mathbf{c}, X^\tau, Y), M_b, M_s, \gamma, \mathrm{VERIFY})$, and $O^*$ be the tokens after. Since $X^\tau, Y$ is at least of length one, the generation length of $M_b(\cdot \mid \mathbf{c}, X^\tau, Y)$ is at most $T$. By the induction hypothesis, we have

$$
Z^{\gamma-\tau} \sim_p M_b^{\gamma-\tau}(\cdot \mid \mathbf{c}, X^\tau, Y),
$$

and

$$
O^* \sim_p M_b^*(\cdot \mid \mathbf{c}, X^\tau, Y, Z^{\gamma-\tau}).
$$

And hence by Equation (7),

$$
\begin{aligned}
\mathrm{SPECDEC}(\mathbf{c}, M_b, M_s, \gamma, \mathrm{VERIFY}) &= X^\tau, Y, \mathrm{SPECDEC}((\mathbf{c}, X^\tau, Y), M_b, M_s, \gamma, \mathrm{VERIFY}) \\
&= X^\tau, Y, Z^{\gamma-\tau}, O^* \\
&\sim_p M_b^*(\cdot \mid \mathbf{c}).
\end{aligned}
$$

This completes the proof for the forward direction.

For the backward direction, we have Equation (6) implies that for all $X^\tau, Y$,

$$
\mathrm{SPECDEC}((\mathbf{c}, X^\tau, Y), M_b, M_s, \gamma, \mathrm{VERIFY})[:\gamma - \tau]^5 \sim_p M_b^{\gamma-\tau}(\cdot \mid \mathbf{c}, X^\tau, Y).
$$

Let $Z^{\gamma-\tau}$ be a draw from $M_b^{\gamma-\tau}(\cdot \mid \mathbf{c}, X^\tau, Y)$, then

$$
Z^{\gamma-\tau} \sim_p \mathrm{SPECDEC}((\mathbf{c}, X^\tau, Y), M_b, M_s, \gamma, \mathrm{VERIFY})[:\gamma - \tau].
$$

> 5 We use $\mathbf{v}[i:j]$ to denote the entries $i$ to $j$ in $\mathbf{v}$.

And hence when $X^\tau, Y$ is the output of VERIFY,

$$
\begin{aligned}
X^\tau, Y, Z^{\gamma-\tau} &\sim_p X^\tau, Y, \mathrm{SPECDEC}((\mathbf{c}, X^\tau, Y), M_b, M_s, \gamma, \mathrm{VERIFY})[:\gamma - \tau] \\
&\sim_p \mathrm{SPECDEC}(\mathbf{c}, M_b, M_s, \gamma, \mathrm{VERIFY})[:\gamma + 1] \\
&\sim_p M_b^{\gamma+1}(\cdot \mid \mathbf{c}),
\end{aligned}
$$

where the last derivation follows from Equation (6) in Definition 1.

In all proofs below, we fix the context $\mathbf{c}$, and the models $M_s$ and $M_b$. We note that the proofs won't use specific information about these choices and hence can be easily extended to all cases.

### B.1 PROOF OF THEOREM 1

By Lemma 2, it would be enough to prove that block verification satisfies Equation (7). For simplicity, we often refer to the sequence $(X^\tau, Y, Z^{\gamma-\tau})$ by $O^{\gamma+1}$. Note that $O^{\gamma+1} \sim M_b(\cdot \mid \mathbf{c}, O^\gamma)$ always holds since when $\tau < \gamma$, $O^{\gamma+1} \sim M_b(\cdot \mid \mathbf{c}, O^\gamma)$ by definition and when $\tau = \gamma$, $O^{\gamma+1} = Y \sim M_b(\cdot \mid \mathbf{c}, X^\gamma) = M_b(\cdot \mid \mathbf{c}, O^\gamma)$. Hence it is enough to prove the following

$$
\forall \ell \le \gamma,\ \forall x^\ell \in \mathcal{X}^\ell,\quad \Pr\left(O^\ell = x^\ell\right) = M_b^\ell(x^\ell \mid \mathbf{c}), \tag{8}
$$

Note that in block verification, $p_i$'s depend on the draft tokens $X^\gamma$. The following definition makes this explicit. Let $p_i$ be such that $p_0 = 1$, and $\forall 1 \le i \le \gamma$, $x^i \in \mathcal{X}^i$,

$$
p_i(x^i \mid \mathbf{c}) = \min\left\{p_{i-1}(x^{i-1} \mid \mathbf{c})\frac{M_b(x_i \mid \mathbf{c}, x^{i-1})}{M_s(x_i \mid \mathbf{c}, x^{i-1})}, 1\right\}. \tag{9}
$$

For most cases, when the prefix $\mathbf{c}$ is clear, we will ignore $\mathbf{c}$ and simply use $p_i(x^i) = p_i(x^i \mid \mathbf{c})$. We will only make the prefix explicit when necessary.

We first state the following lemma on the distribution of the number of tokens accepted by block verification.

**Lemma 3.** *Let $X^\gamma \sim M_s^\gamma(\cdot \mid \mathbf{c})$, and*

$$
X^\tau, Y = \mathrm{BLOCKVERIFY}(X^\gamma, \{M_s(\cdot \mid \mathbf{c}, X^i)\}_{i=0}^{\gamma-1}, \{M_b(\cdot \mid \mathbf{c}, X^i)\}_{i=0}^{\gamma}).
$$

*Then we have $\forall i \le \gamma$, and $x^i \in \mathcal{X}^i$,*

$$
\Pr\left(\tau \ge i \mid X^i = x^i\right) = p_i(x^i).
$$

We first prove Theorem 1 based on Lemma 3 and defer the proof of the lemma to Appendix B.3. We prove Equation (8) by induction on the time index $\ell$. When $\ell = 1$, $O_1$ is either $X_1$, or a residual sample from $p_{\mathrm{res}}^{\mathrm{block}}(\cdot \mid \mathbf{c})$ where

$$
p_{\mathrm{res}}^{\mathrm{block}}(\cdot \mid \mathbf{c}) = \frac{\max\{M_b(x \mid \mathbf{c}) - M_s(x \mid \mathbf{c}), 0\}}{\sum_{x'} \max\{M_b(x' \mid \mathbf{c}) - M_s(x' \mid \mathbf{c}), 0\}},
$$

Hence we have $\forall x \in \mathcal{X}$, by Lemma 3,

$$
\begin{aligned}
\Pr(O_1 = x) &= \Pr(O_1 = x, \tau \ge 1) + \Pr(O_1 = x, \tau = 0) \\
&= \Pr(X_1 = x)\Pr(\tau \ge 1 \mid X_1 = x) + \sum_{x'} \Pr(X_1 = x')(1 - \Pr(\tau \ge 1 \mid X_1 = x')) \cdot p_{\mathrm{res}}^{\mathrm{block}}(x \mid \mathbf{c}) \\
&= M_s(x \mid \mathbf{c}) \cdot p_1(x) + \sum_{x'} M_s(x' \mid \mathbf{c})(1 - p_1(x')) \cdot p_{\mathrm{res}}^{\mathrm{block}}(x \mid \mathbf{c}) \\
&= \min\{M_b(x \mid \mathbf{c}), M_s(x \mid \mathbf{c})\} + \sum_{x'} \max\{M_b(x' \mid \mathbf{c}) - M_s(x' \mid \mathbf{c}), 0\} \cdot p_{\mathrm{res}}^{\mathrm{block}}(x \mid \mathbf{c}) \tag{10} \\
&= \min\{M_b(x \mid \mathbf{c}), M_s(x \mid \mathbf{c})\} + \max\{M_b(x \mid \mathbf{c}) - M_s(x \mid \mathbf{c}), 0\} \tag{11} \\
&= M_b(x \mid \mathbf{c}),
\end{aligned}
$$

where Equation (10) comes from the definition of $p_1$ in Equation (9) and Equation (11) is due to Equation (4) with $i = 0$. Hence the Equation (8) holds for $ℓ = 1$. Suppose Equation (8) holds up to $ℓ < γ$. For $ℓ = ℓ + 1$, we have $O_{ℓ+1}$ is either equal to $X_{ℓ+1}$ when $τ ≥ ℓ + 1$, or a sample from $p_{\mathrm{res}}^{\mathrm{block}}(· ∣ \mathbf{c}, X^ℓ)$ when $τ = ℓ$, or a sample from $M_b(· ∣ \mathbf{c}, O^ℓ)$ when $τ < ℓ$. Hence $\Pr(O_{ℓ+1} = x_{ℓ+1})$ can be broken down below:

$$
\Pr\left(O_{\ell+1} = x_{\ell+1}\right) = \Pr\left(O_{\ell+1} = x_{\ell+1}, \tau \ge \ell + 1\right) + \Pr\left(O_{\ell+1} = x_{\ell+1}, \tau = \ell\right) + \Pr\left(O_{\ell+1} = x_{\ell+1}, \tau < \ell\right) \tag{12}
$$

For the first term ($\tau \ge \ell + 1$), we have

$$
\begin{aligned}
\Pr\left(O_{\ell+1} = x_{\ell+1}, \tau \ge \ell + 1\right) &= \Pr\left(X_{\ell+1} = x_{\ell+1}\right) \cdot \Pr\left(\tau \ge \ell + 1 \mid X_{\ell+1} = x_{\ell+1}\right) \\
&= M_s(x_{\ell+1} \mid \mathbf{c}) \cdot p_{\ell+1}(x_{\ell+1}) \\
&= M_s(x^\ell \mid \mathbf{c}) \cdot \min\{p_\ell(x^\ell)M_b(x_{\ell+1} \mid \mathbf{c}, x^\ell), M_s(x_{\ell+1} \mid \mathbf{c}, x^\ell)\}. \tag{13}
\end{aligned}
$$

For the second term ($\tau = \ell$), we have

$$
\begin{aligned}
\Pr\left(O_{\ell+1} = x_{\ell+1}, \tau = \ell\right) &= \Pr\left(X^\ell = x^\ell\right) \cdot \Pr\left(\tau = \ell \mid X^\ell = x^\ell\right) \cdot \Pr\left(O_{\ell+1} = x_{\ell+1} \mid O^\ell = x^\ell, \tau = \ell\right) \\
&= \Pr\left(X^\ell = x^\ell\right) \cdot \Pr\left(\tau = \ell \mid X^\ell = x^\ell\right) \cdot p_{\mathrm{res}}^{\mathrm{block}}(x_{\ell+1} \mid \mathbf{c}, x^\ell).
\end{aligned}
$$

Note that,

$$
\begin{aligned}
\Pr\left(\tau = \ell \mid X^\ell = x^\ell\right) &= \Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right) - \sum_x M_s(x \mid \mathbf{c}, x^\ell) \cdot \Pr\left(\tau \ge \ell + 1 \mid \mathbf{c}, X^{\ell+1} = x^\ell, x\right) \\
&= p_\ell(x^\ell) - \sum_x M_s(x \mid \mathbf{c}, x^\ell) \cdot p_{\ell+1}(x^\ell, x) \\
&= p_\ell(x^\ell) - \sum_x \min\{p_\ell(x^\ell)M_b(x \mid \mathbf{c}, x^\ell), M_s(x \mid \mathbf{c}, x^\ell)\} \\
&= \sum_x \max\{p_\ell(x^\ell)M_b(x \mid \mathbf{c}, x^\ell) - M_s(x \mid \mathbf{c}, x^\ell), 0\}.
\end{aligned}
$$

And hence by the definition of $p_{\mathrm{res}}^{\mathrm{block}}(x_{\ell+1} \mid \mathbf{c}, x^\ell)$ in Equation (4), we have

$$
\Pr\left(O_{\ell+1} = x_{\ell+1}, \tau = \ell\right) = M_s(x^\ell \mid \mathbf{c}) \cdot \max\{p_\ell(x^\ell)M_b(x_{\ell+1} \mid \mathbf{c}, x^\ell) - M_s(x_{\ell+1} \mid \mathbf{c}, x^\ell), 0\}. \tag{14}
$$

For the third term ($\tau < \ell$), by induction, and the generation process of $O^{\gamma+1}$, we have

$$
\begin{aligned}
\Pr\left(O_{\ell+1} = x_{\ell+1}, \tau < \ell\right) &= \Pr\left(O^\ell = x^\ell, \tau < \ell\right) \cdot \Pr\left(O_{\ell+1} = x_{\ell+1} \mid O^\ell = x^\ell, \tau < \ell\right) \\
&= \left(\Pr\left(O^\ell = x^\ell\right) - \Pr\left(O^\ell = x^\ell, \tau \ge \ell\right)\right) \cdot M_b(x_{\ell+1} \mid \mathbf{c}, x^\ell) \\
&= \left(M_b(x^\ell \mid \mathbf{c}) - M_s(x^\ell \mid \mathbf{c})p_\ell(x^\ell)\right) \cdot M_b(x_{\ell+1} \mid \mathbf{c}, x^\ell) \tag{15}
\end{aligned}
$$

Plugging Equations (13) to (15) into Equation (12), we get $∀ x_{ℓ+1} ∈ 𝒳^{ℓ+1}$,

$$
\Pr\left(O_{\ell+1} = x_{\ell+1}\right) = M_b(x_{\ell+1} \mid \mathbf{c}),
$$

completing the induction step and hence the proof of Equation (8) and Theorem 1.

### B.2 PROOF OF THEOREM 2

We first state the following lemma, which when combined with Lemma 3, shows that in one iteration, among all valid draft verification algorithms, block verification accepts each subsequence with the highest probability.

**Lemma 4.** *For draft verification algorithms that satisfy the constraints in Lemma 2, we have $\forall i \le \gamma$, and $x^i \in \mathcal{X}^i$,*

$$
\Pr\left(\tau \ge i \mid X^i = x^i\right) \le p_i(x^i).
$$

We defer the proof of the lemma to Appendix B.4 and first prove Theorem 2 based on the lemma.

We start by breaking down the expected number of decoded tokens $\mathbb{E}_{\mathrm{VERIFY}}[N(i)]$ into the distribution of $N(i)$ on different sample paths. Let $O^* = O_1, O_2, \ldots,$ be the complete output sequence from speculative decoding. We set all tokens after E.O.S to be E.O.S as well. Then we have

$$
\mathbb{E}_{\mathrm{VERIFY}}[N(i)] = \sum_{\ell=1}^{\infty} \Pr_{\mathrm{VERIFY}}(N(i) \ge \ell) = \sum_{x^* \in \mathcal{X}^*} \sum_{\ell=1}^{\infty} \Pr_{\mathrm{VERIFY}}(O^* = x^*, N(i) \ge \ell).
$$

Hence it would be enough to prove the following.

**Lemma 5.** *For all draft verification algorithms that satisfy the constraints in Lemma 2, we have $\forall \mathbf{c}$, and output $x^* \in \mathcal{X}^*$*

$$
\Pr_{\mathrm{VERIFY}}(O = x^*, N(i) \ge \ell \mid \mathbf{c}) \le \Pr_{\mathrm{BLOCKVERIFY}}(O = x^*, N(i) \ge \ell \mid \mathbf{c}). \tag{16}
$$

We prove the lemma by induction on the number of iterations $i$. We first prove the following lemma for all verification algorithms.

**Lemma 6.** *For all $\ell \le \gamma$,*

$$
\Pr_{\mathrm{VERIFY}}(O^* = x^*, \tau \ge \ell \mid \mathbf{c}) = \Pr_{\mathrm{VERIFY}}\left(O^\ell = x^\ell, \tau \ge \ell \mid \mathbf{c}\right) \cdot M_b^*(x^{\ell+1:*} \mid \mathbf{c}, x^\ell).
$$

*Proof.* When $\Pr_{\mathrm{VERIFY}}\left(O^\ell = x^\ell, \tau \ge \ell \mid \mathbf{c}\right) = 0$, the bound is trivial since both sides are 0. Otherwise we have

$$
\begin{aligned}
\Pr_{\mathrm{VERIFY}}(O^* = x^*, \tau \ge \ell \mid \mathbf{c}) &= \Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*}, O^\ell = x^\ell, \tau \ge \ell \mid \mathbf{c}\right) \\
&= \Pr_{\mathrm{VERIFY}}\left(O^\ell = x^\ell, \tau \ge \ell \mid \mathbf{c}\right) \cdot \Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*} \mid O^\ell = x^\ell, \tau \ge \ell, \mathbf{c}\right).
\end{aligned}
$$

It would be enough to show that

$$
\Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*} \mid O^\ell = x^\ell, \tau \ge \ell, \mathbf{c}\right) = M_b^*(x^{\ell+1:*} \mid \mathbf{c}, x^\ell). \tag{17}
$$

Note that

$$
\begin{aligned}
M_b^*(x^{\ell+1:*} \mid \mathbf{c}, x^\ell) &= \Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*} \mid O^\ell = x^\ell, \mathbf{c}\right) \\
&= \Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*}, \tau \ge \ell \mid O^\ell = x^\ell, \mathbf{c}\right) \\
&\quad + \Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*}, \tau < \ell \mid O^\ell = x^\ell, \mathbf{c}\right) \\
&= \Pr_{\mathrm{VERIFY}}\left(\tau \ge \ell \mid O^\ell = x^\ell, \mathbf{c}\right) \Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*} \mid O^\ell = x^\ell, \tau \ge \ell, \mathbf{c}\right) \\
&\quad + \Pr_{\mathrm{VERIFY}}\left(\tau < \ell \mid O^\ell = x^\ell, \mathbf{c}\right) \Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*} \mid O^\ell = x^\ell, \tau < \ell, \mathbf{c}\right). \tag{18}
\end{aligned}
$$

When $\Pr_{\mathrm{VERIFY}}\left(\tau < \ell \mid O^\ell = x^\ell, \mathbf{c}\right) = 0$, we have $\Pr_{\mathrm{VERIFY}}\left(\tau \ge \ell \mid O^\ell = x^\ell, \mathbf{c}\right) = 1$, and hence

$$
\Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*} \mid O^\ell = x^\ell, \tau \ge \ell, \mathbf{c}\right) = M_b^*(x^{\ell+1:*} \mid \mathbf{c}, x^\ell).
$$

When $\Pr_{\mathrm{VERIFY}}\left(τ < ℓ ∣ O^ℓ = x^ℓ, \mathbf{c}\right) > 0$, since VERIFY is a valid verification algorithm (Definition 1), we have tokens starting from location $ℓ + 1$ is valid draw from $M_b(· ∣ \mathbf{c}, x^ℓ)$, *i.e.*,

$$
\Pr_{\mathrm{VERIFY}}\left(O^{\ell+1:*} = x^{\ell+1:*} \mid O^\ell = x^\ell, \tau < \ell, \mathbf{c}\right) = M_b^*(x^{\ell+1:*} \mid \mathbf{c}, x^\ell).
$$

Plugging this into Equation (18) completes the proof.

When $i = 1$, we have that $N(1) = \tau + 1$, where $\tau$ is the number of accepted tokens. Hence we have

$$
\begin{aligned}
\Pr_{\mathrm{VERIFY}}(O^* = x^*, N(1) \ge \ell \mid \mathbf{c}) &= \Pr_{\mathrm{VERIFY}}(O^* = x^*, \tau \ge \ell - 1 \mid \mathbf{c}) \\
&= \Pr_{\mathrm{VERIFY}}\left(O^{\ell-1} = x^{\ell-1}, \tau \ge \ell - 1 \mid \mathbf{c}\right) \cdot M_b^*(x^{\ell:*} \mid \mathbf{c}, x^{\ell-1}) \quad \triangleleft \text{Lemma 6} \\
&= M_s(x^{\ell-1} \mid \mathbf{c})M_b^*(x^{\ell:*} \mid \mathbf{c}, x^{\ell-1}) \Pr_{\mathrm{VERIFY}}\left(\tau \ge \ell - 1 \mid X^{\ell-1} = x^{\ell-1}, \mathbf{c}\right),
\end{aligned}
$$

where the last equality is because $\Pr_{\mathrm{VERIFY}}\left(O^{\ell-1} = x^{\ell-1}, \tau \ge \ell - 1 \mid \mathbf{c}\right)$ is the probability of the event that $O^{\ell-1} = x^{\ell-1}$ is contained in the accepted tokens, which happens under the joint of two events: (1) The first $\ell - 1$ tokens in the draft block from the small model $X^{\ell-1} = x^{\ell-1}$. This probability is $M_s(x^{\ell-1} \mid \mathbf{c})$; (2) Conditioned on $X^{\ell-1} = x^{\ell-1}$, at least $\ell - 1$ tokens are accepted, this is $\Pr_{\mathrm{VERIFY}}\left(\tau \ge \ell - 1 \mid X^{\ell-1} = x^{\ell-1}, \mathbf{c}\right)$, and hence

$$
\Pr_{\mathrm{VERIFY}}\left(O^{\ell-1} = x^{\ell-1}, \tau \ge \ell - 1 \mid \mathbf{c}\right) = M_s(x^{\ell-1} \mid \mathbf{c}) \cdot \Pr_{\mathrm{VERIFY}}\left(\tau \ge \ell - 1 \mid X^{\ell-1} = x^{\ell-1}, \mathbf{c}\right).
$$

Similarly, we have

$$
\Pr_{\mathrm{BLOCKVERIFY}}(O^* = x^*, N(1) \ge \ell \mid \mathbf{c}) = M_s(x^{\ell-1} \mid \mathbf{c})M_b^*(x^{\ell:*} \mid \mathbf{c}, x^{\ell-1}) \Pr_{\mathrm{BLOCKVERIFY}}\left(\tau \ge \ell - 1 \mid X^{\ell-1} = x^{\ell-1}, \mathbf{c}\right).
$$

Note that Lemmas 3 and 4 imply that for all verification algorithm, we have

$$
\Pr_{\mathrm{VERIFY}}\left(\tau \ge \ell - 1 \mid X^{\ell-1} = x^{\ell-1}, \mathbf{c}\right) \le \Pr_{\mathrm{BLOCKVERIFY}}\left(\tau \ge \ell - 1 \mid X^{\ell-1} = x^{\ell-1}, \mathbf{c}\right).
$$

Combining these, we have

$$
\Pr_{\mathrm{VERIFY}}(O^* = x^*, N(1) \ge \ell \mid \mathbf{c}) \le \Pr_{\mathrm{BLOCKVERIFY}}(O^* = x^*, N(1) \ge \ell \mid \mathbf{c}). \tag{19}
$$

Suppose the lemma holds for all iterations up to $i$, for the $(i + 1)$th iteration, let $\tau_{i+1}$ be the number of tokens accepted in the $(i + 1)$th iteration, we have

$$
\begin{aligned}
\Pr_{\mathrm{VERIFY}}(O^* = x^*, N(i + 1) \ge \ell \mid \mathbf{c}) &= \sum_{\ell' < \ell} \Pr_{\mathrm{VERIFY}}(O^* = x^*, N(i) = \ell', N(i + 1) \ge \ell \mid \mathbf{c}) \\
&= \sum_{\ell' < \ell} \Pr_{\mathrm{VERIFY}}(O^* = x^*, N(i) = \ell' \mid \mathbf{c}) \Pr_{\mathrm{VERIFY}}(\tau_{i+1} \ge \ell - \ell' - 1 \mid \mathbf{c}, O^* = x^*, N(i) = \ell') \\
&= \Pr_{\mathrm{VERIFY}}(O^* = x^* \mid \mathbf{c}) \sum_{\ell' < \ell} \Pr_{\mathrm{VERIFY}}(N(i) = \ell' \mid O^* = x^*, \mathbf{c}) \cdot \Pr_{\mathrm{VERIFY}}(\tau_{i+1} \ge \ell - \ell' - 1 \mid \mathbf{c}, O^* = x^*, N(i) = \ell') \\
&= M_b(x^* \mid \mathbf{c}) \sum_{\ell' < \ell} \Pr_{\mathrm{VERIFY}}(N(i) = \ell' \mid O^* = x^*, \mathbf{c}) \Pr_{\mathrm{VERIFY}}(\tau_{i+1} \ge \ell - \ell' - 1 \mid \mathbf{c}, O^* = x^*, N(i) = \ell') \tag{20}
\end{aligned}
$$

Let $\eta_{\mathrm{VERIFY}}$ be a random variable distributed according to $\Pr_{\mathrm{VERIFY}}(N(i) = \ell' \mid O^* = x^*, \mathbf{c})$, and

$$
f_{\mathrm{VERIFY}}(\eta) = \Pr_{\mathrm{VERIFY}}(\tau_{i+1} \ge \ell - \eta - 1 \mid \mathbf{c}, O^* = x^*, N(i) = \eta).
$$

Plugging these into Equation (20), we have

$$
\Pr_{\mathrm{VERIFY}}(O^* = x^*, N(i + 1) \ge \ell \mid \mathbf{c}) = M_b(x^* \mid \mathbf{c})\mathbb{E}_{\eta_{\mathrm{VERIFY}}}[f_{\mathrm{VERIFY}}(\eta_{\mathrm{VERIFY}})]
$$

Note that let $\mathbf{c}_\eta = \mathbf{c}, x^\eta$, we have

$$
\begin{aligned}
f_{\mathrm{VERIFY}}(\eta) &= \Pr_{\mathrm{VERIFY}}(\tau_{i+1} \ge \ell - \eta - 1 \mid \mathbf{c}, O^* = x^*, N(i) = \eta) \\
&= \Pr_{\mathrm{VERIFY}}\left(\tau \ge \ell - \eta - 1 \mid \mathbf{c}_\eta, O^* = x^{\eta+1:*}\right) \tag{21}
\end{aligned}
$$

where Equation (21) is due to the iterative structure of speculative decoding and after generating $O^\eta = x^\eta$ in the first $i$ iterations ($N(i) = \eta$), the next iteration is the same as generating from scratch with context $\mathbf{c}_\eta = \mathbf{c}, x^\eta$. Similarly, we have

$$
f_{\mathrm{BLOCKVERIFY}}(\eta) = \Pr_{\mathrm{BLOCKVERIFY}}\left(\tau \ge \ell - \eta - 1 \mid \mathbf{c}_\eta, O^* = x^{\eta+1:*}\right).
$$

Note that $\forall \mathbf{c}$, $x^* \in \mathcal{X}^*$, and $i$, we have

$$
\begin{aligned}
\Pr_{\mathrm{BLOCKVERIFY}}(\tau \ge i \mid \mathbf{c}, O^* = x^*) &= \frac{\Pr_{\mathrm{BLOCKVERIFY}}(O^* = x^*, \tau \ge i \mid \mathbf{c})}{\Pr_{\mathrm{BLOCKVERIFY}}(O^* = x^* \mid \mathbf{c})} \\
&= \frac{\Pr_{\mathrm{BLOCKVERIFY}}(O^* = x^*, \tau \ge i \mid \mathbf{c})}{M_b^*(x^* \mid \mathbf{c})} \\
&\ge \frac{\Pr_{\mathrm{VERIFY}}(O^* = x^*, \tau \ge i \mid \mathbf{c})}{M_b^*(x^* \mid \mathbf{c})} \tag{22} \\
&= \Pr_{\mathrm{VERIFY}}(\tau \ge i \mid \mathbf{c}, O^* = x^*), \tag{23}
\end{aligned}
$$

where Equation (22) is due to Equation (19) and that $N(1) = \tau + 1$. Equation (23) implies that $f_{\mathrm{BLOCKVERIFY}}(\eta) \ge f_{\mathrm{VERIFY}}(\eta)$, and hence we have

$$
\Pr_{\mathrm{VERIFY}}(O^* = x^*, N(i + 1) \ge \ell \mid \mathbf{c}) = M_b(x^* \mid \mathbf{c})\mathbb{E}_{\eta_{\mathrm{VERIFY}}}[f_{\mathrm{VERIFY}}(\eta)] \le M_b(x^* \mid \mathbf{c})\mathbb{E}_{\eta_{\mathrm{VERIFY}}}[f_{\mathrm{BLOCKVERIFY}}(\eta)].
$$

Note that $\Pr_{\mathrm{BLOCKVERIFY}}(O^* = x^*, N(i + 1) \ge \ell \mid \mathbf{c}) = M_b(x^* \mid \mathbf{c})\mathbb{E}_{\eta_{\mathrm{BLOCKVERIFY}}}[f_{\mathrm{BLOCKVERIFY}}(\eta)]$. It would be enough to prove that

$$
\mathbb{E}_{\eta_{\mathrm{VERIFY}}}[f_{\mathrm{BLOCKVERIFY}}(\eta)] \le \mathbb{E}_{\eta_{\mathrm{BLOCKVERIFY}}}[f_{\mathrm{BLOCKVERIFY}}(\eta)]. \tag{24}
$$

Next we prove Equation (24) using the lemma below.

**Lemma 7** (Quirk and Saposnik (1962)). *Let $f : \mathbb{R} \to \mathbb{R}$ be an increasing function and $X_1$ stochastically dominates $X_2$, meaning $\forall x$, we have $\Pr(X_1 \ge x) \ge \Pr(X_2 \ge x)$, then we have*

$$
\mathbb{E}[f(X_1)] \ge \mathbb{E}[f(X_2)].
$$

By the induction hypothesis, we have $\eta_{\mathrm{BLOCKVERIFY}}$ stochastically dominates (Quirk and Saposnik, 1962) $\eta_{\mathrm{VERIFY}}$ for any valid verification algorithm. It remains to show that $f_{\mathrm{BLOCKVERIFY}}(\eta)$ is an increasing function. By definition, since $0 \le \tau \le \gamma$, when $\eta < \ell - \gamma - 1$, $f_{\mathrm{BLOCKVERIFY}}(\eta) = 0$ and when $\eta > \ell - 1$, $f_{\mathrm{BLOCKVERIFY}}(\eta) = 1$. When $\ell - \gamma - 1 \le \eta \le \ell - 2$, by definition and Lemma 3, $f_{\mathrm{BLOCKVERIFY}}(\eta) = p_{\ell-\eta-1}(x^{\eta+1:\ell-1} \mid \mathbf{c}, x^\eta)$. To see that $p_{\ell-\eta-1}(x^{\eta+1:\ell-1} \mid \mathbf{c}, x^\eta)$ is an increasing function of $\eta$, for $\eta' = \eta + 1$, we can obtain $p_{\ell-\eta'-1}(x^{\eta'+1:\ell-1} \mid \mathbf{c}, x^{\eta'})$ by following the same recursion steps as in Equation (9) but replacing $p_1(x^{\eta+1:\ell-1} \mid \mathbf{c}, x^\eta)$ with $p_0(x^{\eta+2:\ell-1} \mid \mathbf{c}, x^{\eta+1}) = 1$, and hence only increasing the values.

This proves that $f_{\mathrm{BLOCKVERIFY}}$ is increasing and hence Equation (24) holds. This implies that the induction step holds due to Lemma 7, completing proof of Theorem 2.

### B.3 PROOF OF LEMMA 3

Note that in Line 4 of Algorithm 2, $p_i = p_i(X^i)$. We prove the statement by backward induction. When $i = \gamma$, we have by definition of $h_\gamma^{\mathrm{block}}$ in Figure 2, $\forall x^\gamma \in \mathcal{X}^\gamma$,

$$
\Pr(\tau \ge \gamma \mid X^\gamma = x^\gamma) = h_\gamma^{\mathrm{block}} = p_\gamma(x^\gamma).
$$

Suppose the statement holds for $i \ge \ell$. When $i = \ell - 1$, we have

$$
\begin{aligned}
\Pr\left(\tau \ge \ell - 1 \mid X^{\ell-1} = x^{\ell-1}\right) &= \sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1}) \cdot \Pr\left(\tau \ge \ell - 1 \mid X^\ell = x^\ell\right) \\
&= \sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1}) \cdot \left(\Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right) + \Pr\left(\tau = \ell - 1 \mid X^\ell = x^\ell\right)\right) \\
&= \sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1}) \cdot \left(\Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right) + \Pr\left(\tau < \ell \mid X^\ell = x^\ell\right) \cdot h_{\ell-1}^{\mathrm{block}}\right) \tag{25} \\
&= \sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1}) \cdot \left(p_\ell(x^\ell) + (1 - p_\ell(x^\ell)) \cdot h_{\ell-1}^{\mathrm{block}}\right) \\
&= \sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1}) \cdot p_\ell(x^\ell) + h_{\ell-1}^{\mathrm{block}} \cdot \sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1}) \cdot (1 - p_\ell(x^\ell)) \\
&= \sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1}) \cdot p_\ell(x^\ell) + h_{\ell-1}^{\mathrm{block}} \cdot \left(1 - \sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1})p_\ell(x^\ell)\right). \tag{26}
\end{aligned}
$$

Equation (25) above holds since $\tau = \ell - 1$ happens under the joint event of $\tau < \ell$ and $\eta_{\ell-1} < h_{\ell-1}^{\mathrm{block}}$. Note that in the definition of $h_{\ell-1}^{\mathrm{block}}$ (Equation (5)),

$$
\begin{aligned}
&\sum_x \max\{p_{\ell-1}(x^{\ell-1})M_b(x \mid \mathbf{c}, x^{\ell-1}) - M_s(x \mid \mathbf{c}, x^{\ell-1}), 0\} \\
&= \sum_x p_{\ell-1}(x^{\ell-1})M_b(x \mid \mathbf{c}, x^{\ell-1}) - \min\{p_{\ell-1}(x^{\ell-1})M_b(x \mid \mathbf{c}, x^{\ell-1}), M_s(x \mid \mathbf{c}, x^{\ell-1})\} \\
&= p_{\ell-1}(x^{\ell-1}) - \sum_x \min\{p_{\ell-1}(x^{\ell-1})M_b(x \mid \mathbf{c}, x^{\ell-1}), M_s(x \mid \mathbf{c}, x^{\ell-1})\}
\end{aligned}
$$

Plugging this into Equation (5),

$$
h_{\ell-1}^{\mathrm{block}} = \frac{p_{\ell-1}(x^{\ell-1}) - \sum_x \min\{p_{\ell-1}(x^{\ell-1})M_b(x \mid \mathbf{c}, x^{\ell-1}), M_s(x \mid \mathbf{c}, x^{\ell-1})\}}{1 - \sum_x \min\{p_{\ell-1}(x^{\ell-1})M_b(x \mid \mathbf{c}, x^{\ell-1}), M_s(x \mid \mathbf{c}, x^{\ell-1})\}}. \tag{27}
$$

Moreover, we have by the definition of $p_\ell(x^\ell)$,

$$
\begin{aligned}
\sum_{x^\ell \in \mathcal{X}} M_s(x^\ell \mid \mathbf{c}, x^{\ell-1}) \cdot p_\ell(x^\ell) &= \sum_{x^\ell \in \mathcal{X}} \min\{p_{\ell-1}(x^{\ell-1})M_b(x^\ell \mid \mathbf{c}, x^{\ell-1}), M_s(x^\ell \mid \mathbf{c}, x^{\ell-1})\} \\
&= \sum_{x \in \mathcal{X}} \min\{p_{\ell-1}(x^{\ell-1})M_b(x \mid \mathbf{c}, x^{\ell-1}), M_s(x \mid \mathbf{c}, x^{\ell-1})\}. \tag{28}
\end{aligned}
$$

Plugging Equation (28) and Equation (27) into Equation (26), we get

$$
\Pr\left(\tau \ge \ell - 1 \mid X^{\ell-1} = x^{\ell-1}\right) = p_{\ell-1}(x^{\ell-1}),
$$

as desired. The lemma hence follows by induction.

### B.4 PROOF OF LEMMA 4

Recall that we use $O^{γ+1}$ to denote the sequence $(X^τ, Y, Z^{γ-τ})$ in Equation (7). Without loss of generality, we only consider $o^ℓ$ such that $\Pr(O^ℓ = o^ℓ) > 0$ and $\Pr(X^ℓ = o^ℓ) > 0$ since otherwise Pr(τ ≥ i ∣ X<sup>i</sup> = x<sup>i</sup>) is either zero or ill-defined. We break the proof into the two cases below. If $∀ i < ℓ$, it satisfies that $p_{i-1}(x^{i-1})M_b(x_i ∣ \mathbf{c}, x^{i-1}) ≤ M_s(x_i ∣ \mathbf{c}, x^{i-1})$, then we have in the recursive formula of $p_i$'s in Algorithm 2, we always have

$$
p_i(x^i) = p_{i-1}(x^{i-1})\frac{M_b(x_i \mid \mathbf{c}, x^{i-1})}{M_s(x_i \mid \mathbf{c}, x^{i-1})},
$$

and hence

$$
p_{\ell-1}(x^{\ell-1}) = \frac{M_b(x^{\ell-1} \mid \mathbf{c})}{M_s(x^{\ell-1} \mid \mathbf{c})},
$$

And for $x^\ell$, we have

$$
p_\ell(x^\ell) = \min\left\{\frac{M_b(x^\ell \mid \mathbf{c})}{M_s(x^\ell \mid \mathbf{c})}, 1\right\}.
$$

Note that

$$
\Pr\left(O^\ell = x^\ell, \tau \ge \ell\right) = \Pr\left(X^\ell = x^\ell\right)\Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right) = M_s(x^\ell \mid \mathbf{c})\Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right)
$$

Moreover, we have $\Pr\left(O^\ell = x^\ell, \tau \ge \ell\right) \le \Pr\left(O^\ell = x^\ell\right) = M_b(x^\ell \mid \mathbf{c})$, and

$$
\Pr\left(O^\ell = x^\ell, \tau \ge \ell\right) = \Pr\left(X^\ell = x^\ell\right)\Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right) \le \Pr\left(X^\ell = x^\ell\right) = M_s(x^\ell \mid \mathbf{c}).
$$

Hence

$$
\Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right) = \frac{\Pr\left(O^\ell = x^\ell, \tau \ge \ell\right)}{M_s(x^\ell \mid \mathbf{c})} \le \min\left\{\frac{M_b(x^\ell \mid \mathbf{c})}{M_s(x^\ell \mid \mathbf{c})}, 1\right\} = p_\ell(x^\ell).
$$

In the other case, there must exist some $i$ such that $p_{i-1}(x^{i-1})M_b(x_i \mid \mathbf{c}, x^{i-1}) > M_s(x_i \mid \mathbf{c}, x^{i-1})$, then we have

$$
p_i(x^i) = \min\left\{p_{i-1}(x^{i-1})\frac{M_b(x_i \mid \mathbf{c}, x^{i-1})}{M_s(x_i \mid \mathbf{c}, x^{i-1})}, 1\right\} = 1.
$$

WLOG, let $i$ be the largest such index. In this case, we have $\forall i < j < \ell$, $p_{j-1}(x^{j-1})M_b(x_j \mid \mathbf{c}, x^{j-1}) \le M_s(x_j \mid \mathbf{c}, x^{j-1})$, and hence

$$
p_\ell(x^\ell) = p_i(x^i)\frac{M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)}{M_s^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)} = \frac{M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)}{M_s^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)}.
$$

Moreover, by definition, we have

$$
p_{i-1}(x^{i-1}) \le p_{i-2}(x^{i-2})\frac{M_b(x^{i-1} \mid \mathbf{c}, x^{i-2})}{M_s(x^{i-1} \mid \mathbf{c}, x^{i-2})} \le \ldots \le \frac{M_b^{i-1}(x^{i-1} \mid \mathbf{c})}{M_s^{i-1}(x^{i-1} \mid \mathbf{c})},
$$

and hence when $p_{i-1}(x^{i-1})M_b(x_i \mid \mathbf{c}, x^{i-1}) > M_s(x_i \mid \mathbf{c}, x^{i-1})$,

$$
\frac{M_b(x^i \mid \mathbf{c})}{M_s(x^i \mid \mathbf{c})} = \frac{M_b^{i-1}(x^{i-1} \mid \mathbf{c})}{M_s^{i-1}(x^{i-1} \mid \mathbf{c})} \cdot \frac{M_b(x_i \mid \mathbf{c}, x^{i-1})}{M_s(x_i \mid \mathbf{c}, x^{i-1})} \ge p_{i-1}(x^{i-1}) \cdot \frac{M_b(x_i \mid \mathbf{c}, x^{i-1})}{M_s(x_i \mid \mathbf{c}, x^{i-1})} > 1.
$$

Hence

$$
\Pr\left(O^i = x^i, \tau \ge i\right) = \Pr\left(X^i = x^i\right)\Pr\left(\tau \ge i \mid X^i = x^i\right) \le M_s(x^i \mid \mathbf{c}) < M_b(x^i \mid \mathbf{c}),
$$

and $\Pr\left(O^i = x^i, \tau < i\right) = \Pr\left(O^i = x^i\right) - \Pr\left(O^i = x^i, \tau \ge i\right) = M_b(x^i \mid \mathbf{c}) - M_s(x^i \mid \mathbf{c}) > 0$. Note that when $O^i = x^i, \tau < i$, by constraints in Equation (7), we have

$$
\Pr\left(O^{i+1:\ell} = x^{i+1:\ell} \mid O^i = x^i, \tau < i\right) = M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i).
$$

This implies

$$
\begin{aligned}
\Pr\left(O^\ell = x^\ell\right) &= \Pr\left(O^i = x^i, \tau < i\right) \cdot \Pr\left(O^{i+1:\ell} = x^{i+1:\ell} \mid O^i = x^i, \tau < i\right) \\
&\quad + \Pr\left(O^i = x^i, \tau \ge i\right)\Pr\left(O^{i+1:\ell} = x^{i+1:\ell} \mid O^i = x^i, \tau \ge i\right) \\
&= \Pr\left(O^i = x^i, \tau < i\right) \cdot M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i) \\
&\quad + \Pr\left(O^i = x^i, \tau \ge i\right)\Pr\left(O^{i+1:\ell} = x^{i+1:\ell} \mid O^i = x^i, \tau \ge i\right)
\end{aligned}
$$

Moreover, we have

$$
\Pr\left(O^\ell = x^\ell\right) = M_b(x^i)M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)
$$

Combining both, we get

$$
\begin{aligned}
1 &= \frac{\Pr\left(O^\ell = x^\ell\right)}{M_b(x^i)M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)} \\
&= \Pr\left(\tau < i \mid O^i = x^i\right) + \Pr\left(\tau \ge i \mid O^i = x^i\right)\frac{\Pr\left(O^{i+1:\ell} = x^{i+1:\ell} \mid O^i = x^i, \tau \ge i\right)}{M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)}, \\
&= 1 - \Pr\left(\tau \ge i \mid O^i = x^i\right)\left(\frac{\Pr\left(O^{i+1:\ell} = x^{i+1:\ell} \mid O^i = x^i, \tau \ge i\right)}{M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)} - 1\right),
\end{aligned}
$$

and this implies that (note by assumption $\Pr\left(\tau \ge i \mid O^i = x^i\right) \ne 0$),

$$
\Pr\left(O^{i+1:\ell} = x^{i+1:\ell} \mid O^i = x^i, \tau \ge i\right) = M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i). \tag{29}
$$

Hence

$$
\begin{aligned}
\Pr\left(O^\ell = x^\ell, \tau \ge \ell\right) &\le \Pr\left(O^\ell = x^\ell, \tau \ge i\right) \\
&= \Pr\left(O^i = x^i, \tau \ge i\right)\Pr\left(O^{i+1:\ell} = x^{i+1:\ell} \mid O^i = x^i, \tau \ge i\right) \\
&\le M_s(x^i \mid \mathbf{c})p_i(x^i)M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i) \\
&= M_s(x^i \mid \mathbf{c})M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i).
\end{aligned}
$$

If $\Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right) > p_\ell(x^\ell)$, we have

$$
\begin{aligned}
\Pr\left(O^\ell = x^\ell, \tau \ge \ell\right) &= \Pr\left(X^\ell = x^\ell\right)\Pr\left(\tau \ge \ell \mid X^\ell = x^\ell\right) \\
&> M_s(x^\ell \mid \mathbf{c})p_\ell(x^\ell) \\
&= M_s(x^\ell \mid \mathbf{c})\frac{M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)}{M_s^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i)} \\
&= M_s(x^i \mid \mathbf{c})M_b^{\ell-i}(x^{i+1:\ell} \mid \mathbf{c}, x^i),
\end{aligned}
$$

which leads to a contradiction. This completes the proof.

## C GREEDY BLOCK VERIFICATION

In this section, we show that it is possible to accept more tokens than block verification (Algorithm 2) *in one iteration* with a modification to the speculative decoding framework in Algorithm 3 that allows the decoding logic to depend on the previous accept/reject decisions. However, as shown in Table 4, the resulting algorithm, greedy block verification, doesn't improve over block verification. We include the description and analysis of the algorithm as a theoretical result. The claims in the main paper holds independent of the results in this section.

We start by introducing the algorithm (Algorithm 4) and then discuss the necessary modifications to maintain the identity distribution guarantee.

The above greedy block verification algorithm has a similar procedure as block verification (Algorithm 2) with differences in the setting of of acceptance probabilities and residual distributions, as highlighted.

Similar to Algorithm 2, Algorithm 4 maintains a list of probabilities $\tilde{p}_i$'s, which satisfies that $\min\{1, \tilde{p}_i\}$ is the probability that the subblock $X^i$ is accepted. $h_i$'s are chosen to achieve the above acceptance guarantee, and $p_{\mathrm{res}}^{\mathrm{greedy}}$'s are chosen to maintain the identical distribution guarantee.

Note that compared to $p_i$ in block verification, the recursive definition of $\tilde{p}_i$ doesn't have a minimum over one term, hence it is always an upper bound on $p_i$'s. This leads to a higher acceptance probability for every subblock in greedy block verification (Theorem 3). However, Algorithm 4 cannot be used directly in the iterative implementation of speculative decoding in Algorithm 3. To see this, consider the simple example in Section 2. Greedy block verification will perform the following:

**Algorithm 4** Greedy block verification

```text
Input: Draft block X^γ; small model distributions ∀i < γ, M_s(· | c, X^i); target model distributions ∀i ≤ γ, M_b(· | c, X^i).
1: Sample η_1, ..., η_γ ∼ U(0, 1).
2: Set τ = 0, p_0 = 1.
3: for i = 1, ..., γ − 1 do
4:   Set p̃_i = p̃_{i−1} M_b(X_i|c,X^{i−1}) / M_s(X_i|c,X^{i−1}).
5:   Set h_i = (Σ_x max{p̃_i M_b(x|c,X^i) − M_s(x|c,X^i), 0}) / (Σ_x max{M_s(x|c,X^i) − p̃_i M_b(x|c,X^i), 0})
6:   if η_i ≤ h_i then
7:     Set τ = i.
8:   else
9:     continue.
10:   end if
11: end for
12: p̃_γ = p̃_{γ−1} M_b(X_γ|c,X^{γ−1}) / M_s(X_γ|c,X^{γ−1})
13: if η_γ < p̃_γ then
14:   Set τ = γ, and sample Y from M_b(· | c, X^γ).
15: else
16:   Sample Y from p_res^greedy(· | c, X^τ) as below:
     p_res^greedy(x | c, X^i) = max{p̃_i · M_b(x | c, X^i) − M_s(x | c, X^i), 0} / Σ_{x′∈X} max{p̃_i · M_b(x′ | c, X^i) − M_s(x′ | c, X^i), 0}.   (30)
17: end if
18: Return X^τ, Y.
```

Accept $X_1X_2 = AB, BA, BB$ with probability one, and sample an extra token from $M_b(\cdot)$. Accept $X_1X_2 = AA$ with probability 1/4 and sample an extra token from $M_b(\cdot)$. When $X_1X_2 = AA$ is rejected, accept no tokens and sample a correction token $Y = B$. Note that in this case, if the algorithm uses $Y$ as the context for the next iteration and sample based on $M_b$, the next token will be A with probability $1/3$. This makes the total probability of generating BA as the first two tokens

$$
M_s(BA)\Pr(\text{Accept } BA) + M_s(AA)\Pr(\text{Reject } AA \text{ and } Y = B)M_b(A) = 2/9 \cdot 1 + 4/9 \cdot 3/4 \cdot 1/3 = 1/3,
$$

which is higher than $M_b(BA) = 2/9$. This violates the identical distribution guarantee. Below we introduce a distribution modification algorithm, which can be used with Algorithm 4 to maintain the identical distribution guarantee.

It can be shown that if $X^\tau, Y$ are returned in Algorithm 4, and the next $\tau - \gamma - 1$ tokens are sampled according to $M_{\mathrm{new}}$ from Algorithm 5, the identical distribution guarantee is maintained. In particular, we have the following lemma:

**Lemma 8.** *Let $X^\gamma \sim M_s^\gamma(\cdot \mid \mathbf{c})$ be the draft tokens and $X^\tau, Y$ be the output from Algorithm 4. Let $M_{\mathrm{new}}$ be the modified distribution based on Algorithm 5, and $Z^{\gamma-\tau-1} \sim M_{\mathrm{new}}^{\gamma-\tau-1}(\cdot \mid \mathbf{c}, X^\tau, Y)$. Then we have*

$$
X^\tau, Y, Z^{\gamma-\tau-1} \sim M_b^\gamma(\cdot \mid \mathbf{c}).
$$

The proof is presented in Appendix C.3. The above leads to the following speculative decoding algorithm with greedy block verification, presented in Algorithm 6. Note that Lemma 8 implies that it maintains the identical distribution guarantee.

**Algorithm 5** Distribution modification

```text
Input: Small model M_s; target model M_b; draft length γ; generated tokens from Algorithm 4 X^τ, Y.
1: Let M′_b be such that ∀i ≤ γ − τ − 1, and x^i ∈ X^i, M_new(x^i | c, X^τ, Y, x^{i−1}) = max{M_b(c, X^τ, Y, x^i) − M_s(c, X^τ, Y, x^i), 0} / Σ_{x′∈X} max{M_b(c, X^τ, Y, x^{i−1}, x′) − M_s(c, X^τ, Y, x^{i−1}, x′), 0},   (31)
   {Modify the distribution at rejected locations.}
   and ∀i > γ − τ − 1, and x^i ∈ X^i,
   M_new(x^i | c, X^τ, Y, x^{i−1}) = M_b(x^i | c, X^τ, Y, x^{i−1})
   {Keep the distributions for future locations unchanged.}
2: Return M_new.
```

**Algorithm 6** Speculative decoding with greedy block verification

```text
Input: Prefix c, large model M_b, draft model M_s. Draft length γ..
1: while E.O.S ∉ (X^τ, Y) do
2:   Sample X_1, ..., X_γ ∼ M_s(· | c) using autoregressive sampling, keep the conditional probabilities at each step M_s(· | c, X^i) for i = 0, ..., γ − 1. {Obtain draft block.}
3:   Call the large model M_b and compute conditional probabilities M_b(· | c, X^i)^6 for i = 0, 1, ..., γ in parallel. {Parallel scoring.}
4:   Get the accepted tokens with draft verification {Draft verification and correction.}
     X^τ, Y = VERIFY(X^γ, {M_s(· | c, X^i)}_{i=0}^{γ−1}, {M_b(· | c, X^i)}_{i=0}^{γ}).
5:   c ← c, X^τ, Y. {Add decoded tokens to the prefix.}
6:   M_b ← DISTRIBUTIONMODIFY(M_b, M_s, γ, X^τ, Y) {Modify target distribution.}
7: end while
```

> 6 In cases where $M_b$ is not the original large transformer model. $M_b$ can be obtained by evaluating using the original large model, and then perform the modification in Equation (31).

### C.1 COMPARISON TO BLOCK VERIFICATION.

In one draft iteration, with the same pair of draft and target distributions, greedy block verification is always better.

**Theorem 3** (Informal). *In one draft iteration with the same models $M_s, M_b$ and draft length $\gamma$, greedy block verification decodes at least as many tokens as block verification.*

The theorem is proved in Appendix C.3. However, due to the distribution modification step, the target distribution might change after the first iteration, which might affect the expected number of accepted tokens. For example, in the Bernoulli example considered in Section 2, when the draft block $X_1X_2 = AA$ and they are rejected by greedy block verification. It can be shown that the modified distribution will be a point mass on token B. And in future iterations, if the algorithm still uses $M_s$ as the draft model, there is lower chance that the draft tokens will be accepted. Hence, theoretically it is unclear whether one approach dominates the other.

**Empirical comparison.** We conduct the same set of experiments in Section 6 on greedy block verification to compare the two approaches empirically. We list the block efficiency comparison when PALM-2-XXS is used as the drafter and $\gamma = 8$ in Table 4. As we can see, while greedy block verification still consistently improves over token verification, the improvement is less significant compared to block verification. The trend is the same for wall clock numbers as well as in other parameter settings. Hence we recommend using block verification instead of the greedy version.

Table 4: Block efficiency comparison between among token verification, block verification, and greedy block verification with $\gamma = 8$. Each statistic is computed using 1000 test prompts from different datasets on various tasks (each run is an average with 3 different random seeds).

| Dataset | Token Verification | Block verification | Greedy block verification |
|---|---|---|---|
| LM1B | 3.21 | **3.49** | 3.30 |
| GPT Prompt | 3.41 | **3.76** | 3.51 |
| WebQA | 3.44 | **3.70** | 3.52 |
| PIQA | 3.40 | **3.68** | 3.49 |
| ShareGPT | 3.34 | **3.62** | 3.44 |
| XSum | 3.49 | **3.76** | 3.59 |
| GSM8K | 3.81 | **4.15** | 3.96 |
| WMT-DeEn | 3.19 | **3.41** | 3.26 |

### C.2 PROOF OF LEMMA 8

In the proof, we ignore the context $\mathbf{c}$ and the proof will generalize to arbitrary $\mathbf{c}$. We start by introducing two useful quantities.

$$
p_{\mathrm{remain}}(x^i) := \sum_x \max\{M_b(x^i, x) - M_s(x^i, x), 0\}, \tag{32}
$$

$$
p_{\mathrm{rej}}(x^i) := \sum_x \max\{M_s(x^i, x) - M_b(x^i, x), 0\}. \tag{33}
$$

Note that $p_i$ in Algorithm 4 depends on the draft block $x^i$, and by the recursive definition of $\tilde{p}_i$'s, we have $\tilde{p}_i = \frac{M_b(x^i)}{M_s(x^i)}$. Hence we have

$$
h_i = \frac{\sum_x \max\{\tilde{p}_i M_b(x \mid \mathbf{c}, X^i) - M_s(x \mid \mathbf{c}, X^i), 0\}}{\sum_x \max\{M_s(x \mid \mathbf{c}, X^i) - \tilde{p}_i M_b(x \mid \mathbf{c}, X^i), 0\}} = \frac{p_{\mathrm{remain}}(x^i)}{p_{\mathrm{rej}}(x^i)}.
$$

Moreover, the expression for $\tilde{p}_i$ also implies that $p_{\mathrm{res}}^{\mathrm{greedy}}(\cdot \mid \mathbf{c}, X^\tau) = M_{\mathrm{new}}(\cdot \mid \mathbf{c}, X^\tau)$ (defined in Equation (30) and Equation (31) resepectively).

We now prove the following lemma about the acceptance length $\tau$ in Algorithm 4.

**Lemma 9.** *For all $\ell \in [1, \gamma]$, and $x^\ell \in \mathcal{X}^\ell$,*

$$
\Pr\left(X^\ell = x^\ell, \tau \ge \ell\right) = \min\{M_b(x^\ell), M_s(x^\ell)\}.
$$

*Proof.* We prove this by induction in the backward direction. When $ℓ = γ$, Step 12-14 in Algorithm 4 accepts $X^γ$ with probability

$$
\Pr(\tau = \gamma \mid X^\gamma = x^\gamma) = \min\{1, \tilde{p}_\gamma\} = \min\left\{1, \frac{M_b(x^\gamma)}{M_s(x^\gamma)}\right\},
$$

and hence

$$
\Pr(X^\gamma = x^\gamma, \tau \ge \gamma) = \Pr(X^\gamma = x^\gamma)\Pr(\tau = \gamma \mid X^\gamma = x^\gamma) = \min\{M_s(x^\gamma), M_b(x^\gamma)\}.
$$

Suppose the equation holds for $\ell \ge \ell_0$, for $\ell = \ell_0 - 1$, we have

$$
\Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau \ge \ell_0 - 1\right) = \Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau \ge \ell_0\right) + \Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau = \ell_0 - 1\right).
$$

Next we consider the two terms separately. For the first term, due to the induction assumption, we have

$$
\Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau \ge \ell_0\right) = \sum_{x \in \mathcal{X}} \min\{M_b(x^{\ell_0-1}, x), M_s(x^{\ell_0-1}, x)\}
$$

For the second term, we have

$$
\begin{aligned}
\Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau = \ell_0 - 1\right) &= \Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau \le \ell_0 - 1\right) \cdot \Pr\left(X^{\ell_0-1} \text{ is accepted.}\right) \tag{34} \\
&= \Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau \le \ell_0 - 1\right) \cdot \Pr(\eta_{\ell_0-1} \le h_{\ell_0-1}) \\
&= \left(\Pr\left(X^{\ell_0-1} = x^{\ell_0-1}\right) - \Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau \ge \ell_0\right)\right) \cdot \min\left\{1, \frac{p_{\mathrm{remain}}(x^{\ell_0-1})}{p_{\mathrm{rej}}(x^{\ell_0-1})}\right\} \\
&= \left(\sum_{x \in \mathcal{X}} M_s(x^{\ell_0-1}, x) - \min\{M_b(x^{\ell_0-1}, x), M_s(x^{\ell_0-1}, x)\}\right) \cdot \min\left\{1, \frac{p_{\mathrm{remain}}(x^{\ell_0-1})}{p_{\mathrm{rej}}(x^{\ell_0-1})}\right\} \tag{35} \\
&= p_{\mathrm{rej}}(x^{\ell_0-1}) \cdot \min\left\{1, \frac{p_{\mathrm{remain}}(x^{\ell_0-1})}{p_{\mathrm{rej}}(x^{\ell_0-1})}\right\} \tag{36} \\
&= \min\left\{p_{\mathrm{remain}}(x^{\ell_0-1}), p_{\mathrm{rej}}(x^{\ell_0-1})\right\}.
\end{aligned}
$$

In the above derivation, Equation (34) is due to that Algorithm 4 is outputing the longest accepted subblock. Equation (35) is due to the induction hypothesis. Equation (36) is due to the definition of $p_{\mathrm{rej}}$ in Equation (33).

Combining the two terms, we have

$$
\begin{aligned}
\Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau \ge \ell_0 - 1\right) &= \Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau \ge \ell_0\right) + \Pr\left(X^{\ell_0-1} = x^{\ell_0-1}, \tau = \ell_0 - 1\right) \\
&= \sum_{x \in \mathcal{X}} \min\{M_b(x^{\ell_0-1}, x), M_s(x^{\ell_0-1}, x)\} + \min\left\{p_{\mathrm{remain}}(x^{\ell_0-1}), p_{\mathrm{rej}}(x^{\ell_0-1})\right\} \\
&= \min\Bigg\{\sum_{x \in \mathcal{X}} \min\{M_b(x^{\ell_0-1}, x), M_s(x^{\ell_0-1}, x)\} + p_{\mathrm{remain}}(x^{\ell_0-1}), \\
&\qquad \sum_{x \in \mathcal{X}} \min\{M_b(x^{\ell_0-1}, x), M_s(x^{\ell_0-1}, x)\} + p_{\mathrm{rej}}(x^{\ell_0-1})\Bigg\} \\
&= \min\left\{\sum_{x \in \mathcal{X}} M_b(x^{\ell_0-1}, x), \sum_{x \in \mathcal{X}} M_s(x^{\ell_0-1}, x)\right\} \tag{37} \\
&= \min\{M_b(x^{\ell_0-1}), M_s(x^{\ell_0-1})\},
\end{aligned}
$$

which is the desired quantity in the lemma. This concludes the proof. Here Equation (37) is due to the definition of $p_{\mathrm{remain}}$ and $p_{\mathrm{rej}}$ in Equation (32) and Equation (33).

Next we proceed to prove Lemma 8. Let $O^γ = (X^τ, Y, Z^{γ-τ-1})$. It would be enough to show that for all $i ≤ γ$ and x<sup>i</sup> ∈ 𝒳<sup>i</sup>,

$$
\Pr\left(O^i = x^i\right) = M_b(x^i).
$$

We prove this via induction. Note that the corollary holds for $i = 0$, which is the trivial case and both sides are equal to 1. Suppose the claim holds for $i \le i_0$. This means $\forall x^{i_0} \in \mathcal{X}^{i_0}$, we have $\Pr\left(O^{i_0} = x^{i_0}\right) = M_b(x^{i_0})$.

When $i = i_0 + 1$, by the algorithm, we have that either $\tau \ge i_0 + 1$, where $O_{i_0+1}$ is an accepted token, or $\tau \le i_o$, where $O_{i_0+1}$ is sampled according to $M_{\mathrm{new}}(\cdot \mid O^{i_0})$ (or $p_{\mathrm{res}}^{\mathrm{greedy}}(\cdot \mid O^{i_0})$, which is the same as $M_{\mathrm{new}}(\cdot \mid O^{i_0})$). By Lemma 9, we have

$$
\begin{aligned}
\Pr\left(O^{i_0+1} = x^{i_0+1}\right) &= \Pr\left(O^{i_0+1} = x^{i_0+1}, \tau \ge i_0 + 1\right) + \Pr\left(O^{i_0+1} = x^{i_0+1}, \tau \le i_0\right) \\
&= \Pr\left(X^{i_0+1} = x^{i_0+1}, \tau \ge i_0 + 1\right) + \Pr\left(O^{i_0} = x^{i_0}, \tau \le i_0\right) \cdot M_{\mathrm{new}}(x^{i_0+1} \mid x^{i_0}) \\
&= \Pr\left(X^{i_0+1} = x^{i_0+1}, \tau \ge i_0 + 1\right) + \left(\Pr\left(O^{i_0} = x^{i_0}\right) - \Pr\left(O^{i_0} = x^{i_0}, \tau \ge i_0 + 1\right)\right) \cdot M_{\mathrm{new}}(x^{i_0+1} \mid x^{i_0}) \\
&= \min\{M_b(x^{i_0+1}), M_s(x^{i_0+1})\} + \left(M_b(x^{i_0}) - \sum_x \min\{M_b(x^{i_0}, x), M_s(x^{i_0}, x)\}\right) \cdot M_{\mathrm{new}}(x^{i_0+1} \mid x^{i_0}) \tag{38} \\
&= \min\{M_b(x^{i_0+1}), M_s(x^{i_0+1})\} + \sum_x \max\{M_b(x^{i_0}, x) - M_s(x^{i_0}, x), 0\} \cdot M_{\mathrm{new}}(x^{i_0+1} \mid x^{i_0}) \\
&= \min\{M_b(x^{i_0+1}), M_s(x^{i_0+1})\} + \max\{M_b(x^{i_0}, x_{i_0+1}) - M_s(x^{i_0}, x_{i_0+1}), 0\} \tag{39} \\
&= M_b(x^{i_0+1}).
\end{aligned}
$$

Here Equation (38) follows by the induction hypothesis, and Equation (39) follows by the definition of $M_{\mathrm{new}}$ in Equation (31). By induction, this concludes the proof.

### C.3 PROOF OF THEOREM 3

To prove Theorem 3, we first observe the following: For Algorithm 4, let $\tau$ be the number of accepted tokens, due to Lemma 9, we have

$$
\mathbb{E}_{X^\gamma \sim M_s^\gamma}[\tau] = \sum_{\ell=1}^{\gamma} \Pr(\tau \ge \ell) = \sum_{\ell=1}^{\gamma} \sum_{x^\ell \in \mathcal{X}^\ell} \Pr\left(X^\ell = x^\ell, \tau \ge \ell\right) = \sum_{\ell=1}^{\gamma} \sum_{x^\ell \in \mathcal{X}^\ell} \min\{M_s(x^\ell), M_b(x^\ell)\}.
$$

Next we show that the above expected acceptance length is optimal for a family of draft verification algorithms that performs a coupling between sample blocks from the draft and target distributions. For all $x^\gamma, y^\gamma \in \mathcal{X}^\gamma$, let the *maximum common prefix length* be defined as

$$
\beta(x^\gamma, y^\gamma) := \max_{\ell \le \gamma}\{\forall i \le \ell, x_i = y_i\}.
$$

Formally, let $π$ be a joint distribution over $𝒳^γ × 𝒳^γ$, then Algorithm 4 solves the following optimization problem.

$$
\max_\pi \mathbb{E}_{X^\gamma, y^\gamma \sim \pi}[\beta(X^\gamma, y^\gamma)], \tag{40}
$$

subject to constraints

$$
\sum_{y^\gamma} \pi(x^\gamma, y^\gamma) = M_s(x^\gamma), \quad \forall x^\gamma \in \mathcal{X}^\gamma, \tag{41}
$$

$$
\sum_{x^\gamma} \pi(x^\gamma, y^\gamma) = M_b(y^\gamma), \quad \forall y^\gamma \in \mathcal{X}^\gamma. \tag{42}
$$

In this above formulation, the marginal distributions satisfy $X^\gamma \sim M_s^\gamma$ and $Y^\gamma \sim M_b^\gamma$. And the maximum common prefix length refers to the number of accepted tokens in one iteration of speculative decoding. Note that the optimization problem can be viewed as an optimal transport problem (Villani et al., 2009) between distributions $M_s^\gamma(\cdot)$ and $M_b^\gamma(\cdot)$ with the cost function being $(\gamma - \beta(X^\gamma, Y^\gamma)$. The next lemma establishes the optimality of Algorithm 4 in solving this problem.

**Lemma 10.** *The solution to Equation (40) is upper bounded by*

$$
\sum_{\tau=1}^{\gamma} \sum_{x^\tau \in \mathcal{X}^\tau} \min\{M_s(x^\ell), M_b(x^\ell)\}
$$

*Proof of Lemma 10:* For all $π$ that satisfies Equations (41) and (42) and $X^γ, Y^γ ∼ π$, we have

$$
\begin{aligned}
\mathbb{E}_{X^\gamma, Y^\gamma}[\beta(X^\gamma, Y^\gamma)] &\overset{(a)}{=} \sum_{\ell \le \gamma} \Pr_{X^\gamma, Y^\gamma}(\beta(X^\gamma, Y^\gamma) \ge \ell) \\
&= \sum_{\ell \le \gamma} \sum_{x^\ell} \Pr_{X^\gamma, Y^\gamma}\left(X^\ell = Y^\ell = x^\ell, \beta(X^\gamma, Y^\gamma) \ge \ell\right) \\
&\le \sum_{\ell \le \gamma} \sum_{x^\ell} \Pr_{X^\gamma, Y^\gamma}\left(X^\ell = Y^\ell = x^\ell\right) \\
&\overset{(b)}{\le} \sum_{\ell \le \gamma} \sum_{x^\ell} \min\left\{\Pr\left(X^\ell = x^\ell\right), \Pr\left(Y^\ell = x^\ell\right)\right\} \\
&= \sum_{\ell \le \gamma} \sum_{x^\ell} \min\{M_s^\ell(x^\ell), M_b^\ell(x^\ell)\}.
\end{aligned}
$$

Here (a) follows from the fact that for a positive integer random variable $\mathbb{E}[X] = \sum_i \Pr(X \ge i)$; (b) follows from the fact that the joint probability is upper bounded by the minimum of the marginals.

Then Theorem 3 holds by noticing that block verification Algorithm 2 is also an instance of the coupling by setting $X^\gamma$ to be the draft tokens and $Y^\gamma = (X^\tau, Y', Z^{\gamma-\tau-1})$ where $(X^\tau, Y')$ are the outputs from Algorithm 2 and $Z^{\gamma-\tau-1} \sim M_b(\cdot \mid \mathbf{c}, X^\tau, Y)$ (Lemma 2).

## D ADDITIONAL EXPERIMENTAL RESULTS

### D.1 COMPARISON TO SPECULATIVE DECODING WITH MULTIPLE DRAFTS.

Recent works (Sun et al., 2023; Miao et al., 2023) have extended speculative decoding to the case with multiple draft blocks to improve block efficiency. However, these methods also increase the required computation from the large model to verify the drafts. In high-throughput LLM serving systems, query batching (Kwon et al., 2023) is a common technique where multiple prefixes are decoded at the same time. In these cases, the inference will be less memory bound and there will not be enough extra parallel compute to evaluate the increased number of drafts without decreasing latency.

We empirically compare block verification and SpecTr (Sun et al., 2023), SpecInfer (Miao et al., 2023) with query batching. We set the batch size $B = 8$ and use PALM-2-XXS as the draft model. In Table 5, we list the wall clock speedup and block efficiency for $\gamma = 8$. The number of draft blocks for SpecTr and SpecInfer are taken to be 2, which is the one that achieves the lowest latency over $\{2, 4, 8\}$ when $B = 8, \gamma = 8$.

We observe that while SpecTr and SpecInfer can achieve higher block efficiencies, due to the increased computation to evaluate more candidates, our method achieves better speedup than SpecTr and SpecInfer, demonstrating the advantage of our method in the common practical setting with query batching.

### D.2 DETAILED RESULTS WITH OTHER PARAMETER SETTINGS

In this section, we present experimental results for the same set of experiments described in Section 6 with different block lengths ($\gamma = 4, 6, 8$) and different drafters (PALM-2-XXS and PALM-2-XXXS):

- Table 6. Drafter: PALM-2-XXS, $\gamma = 4$.
- Table 7. Drafter: PALM-2-XXS, $\gamma = 6$.
- Table 8. Drafter: PALM-2-XXXS, $\gamma = 4$.
- Table 9. Drafter: PALM-2-XXXS, $\gamma = 6$.
- Table 10. Drafter: PALM-2-XXXS, $\gamma = 8$.

Table 5: $\gamma = 8, B = 8$. Speedup comparison between token verification (TOKENV) and block verification (BLOCKV) with PALM-2-XXS as the draft model on various datasets and tasks.

| Dataset | Wall clock time over baseline TOKENV | Wall clock time over baseline BLOCKV | Wall clock time over baseline SpecTr | Wall clock time over baseline SpecInfer | Block efficiency TOKENV | Block efficiency BLOCKV | Block efficiency SpecTr | Block efficiency SpecInfer |
|---|---|---|---|---|---|---|---|---|
| GPT Prompt | 1.300 | **1.381** | 1.290 | 1.263 | 3.394 | 3.715 | **3.898** | 3.833 |
| WebQA | 1.302 | **1.368** | 1.279 | 1.274 | 3.451 | 3.7 | **3.933** | 3.894 |
| ShareGPT | 1.267 | **1.333** | 1.244 | 1.236 | 3.366 | 3.63 | **3.824** | 3.78 |
| GSM8K | 1.353 | **1.445** | 1.344 | 1.319 | 3.856 | 4.179 | **4.356** | 4.277 |
| XSum | 1.328 | **1.403** | 1.300 | 1.285 | 3.487 | 3.768 | **3.949** | 3.897 |
| PIQA | 1.305 | **1.377** | 1.270 | 1.280 | 3.401 | 3.685 | **3.846** | 3.82 |
| LM1B | 1.274 | **1.344** | 1.253 | 1.245 | 3.218 | 3.494 | **3.669** | 3.629 |
| WMT-DeEn | 1.222 | **1.293** | 1.204 | 1.194 | 3.165 | 3.422 | **3.603** | 3.56 |

Table 6: Speedup comparison between token verification (TOKENV) and block verification (BLOCKV) with $\gamma = 4$ and PALM-2-XXS being the draft model. Each statistic is computed using 1000 test prompts from different datasets on various tasks (each run is an average with 3 different random seeds). Numbers after $\pm$ represent standard deviation.

| Dataset | Block efficiency TOKENV | Block efficiency BLOCKV | Block efficiency Improve. ↑% | Wall clock time speedup over baseline TOKENV | Wall clock time speedup over baseline BLOCKV | Wall clock time speedup over baseline Improve. ↑% |
|---|---|---|---|---|---|---|
| LM1B | 2.78 ± 0.01 | 2.88 ± 0.01 | 3.48 ± 0.24 | 2.36 ± 0.00 | 2.42 ± 0.01 | 2.51 ± 0.22 |
| GPT Prompt | 2.88 ± 0.01 | 3.00 ± 0.00 | 4.33 ± 0.25 | 2.43 ± 0.01 | 2.51 ± 0.00 | 3.43 ± 0.24 |
| WebQA | 2.91 ± 0.01 | 2.99 ± 0.01 | 2.83 ± 0.65 | 2.45 ± 0.01 | 2.50 ± 0.01 | 1.94 ± 0.61 |
| PIQA | 2.89 ± 0.00 | 2.99 ± 0.01 | 3.48 ± 0.21 | 2.44 ± 0.00 | 2.50 ± 0.01 | 2.66 ± 0.20 |
| ShareGPT | 2.85 ± 0.01 | 2.95 ± 0.00 | 3.48 ± 0.19 | 2.41 ± 0.01 | 2.47 ± 0.00 | 2.63 ± 0.17 |
| XSum | 2.94 ± 0.01 | 3.03 ± 0.01 | 3.24 ± 0.51 | 2.48 ± 0.01 | 2.54 ± 0.01 | 2.35 ± 0.48 |
| GSM8K | 3.12 ± 0.01 | 3.21 ± 0.02 | 3.06 ± 0.95 | 2.62 ± 0.01 | 2.68 ± 0.02 | 2.19 ± 0.89 |
| WMT-DeEn | 2.75 ± 0.01 | 2.83 ± 0.01 | 2.99 ± 0.09 | 2.33 ± 0.01 | 2.38 ± 0.01 | 2.18 ± 0.09 |
| Average | 2.89 | 2.99 | 3.36 | 2.44 | 2.50 | 2.49 |

Table 7: Speedup comparison between token verification (TOKENV) and block verification (BLOCKV) with $\gamma = 6$ and PALM-2-XXS being the draft model. Each statistic is computed using 1000 test prompts from different datasets on various tasks (each run is an average with 3 different random seeds). Numbers after $\pm$ represent standard deviation.

| Dataset | Block efficiency TOKENV | Block efficiency BLOCKV | Block efficiency Improve. ↑% | Wall clock time speedup over baseline TOKENV | Wall clock time speedup over baseline BLOCKV | Wall clock time speedup over baseline Improve. ↑% |
|---|---|---|---|---|---|---|
| LM1B | 3.08 ± 0.01 | 3.27 ± 0.01 | 6.42 ± 0.07 | 2.32 ± 0.01 | 2.43 ± 0.01 | 5.00 ± 0.06 |
| GPT Prompt | 3.22 ± 0.01 | 3.44 ± 0.02 | 6.55 ± 0.83 | 2.42 ± 0.00 | 2.54 ± 0.02 | 5.06 ± 0.77 |
| WebQA | 3.26 ± 0.01 | 3.44 ± 0.01 | 5.60 ± 0.22 | 2.45 ± 0.01 | 2.55 ± 0.01 | 4.24 ± 0.21 |
| PIQA | 3.22 ± 0.02 | 3.43 ± 0.02 | 6.36 ± 0.78 | 2.42 ± 0.01 | 2.54 ± 0.01 | 4.92 ± 0.72 |
| ShareGPT | 3.18 ± 0.02 | 3.37 ± 0.01 | 6.13 ± 0.53 | 2.39 ± 0.02 | 2.50 ± 0.01 | 4.74 ± 0.49 |
| XSum | 3.29 ± 0.01 | 3.48 ± 0.01 | 5.91 ± 0.82 | 2.47 ± 0.01 | 2.58 ± 0.01 | 4.47 ± 0.47 |
| GSM8K | 3.56 ± 0.01 | 3.80 ± 0.03 | 6.86 ± 0.60 | 2.66 ± 0.01 | 2.80 ± 0.02 | 5.38 ± 0.56 |
| WMT-DeEn | 3.04 ± 0.01 | 3.19 ± 0.01 | 4.92 ± 0.29 | 2.29 ± 0.01 | 2.37 ± 0.01 | 3.57 ± 0.27 |
| Average | 3.23 | 3.43 | 6.10 | 2.43 | 2.54 | 4.67 |

Table 8: Speedup comparison between token verification (TOKENV) and block verification (BLOCKV) with $\gamma = 4$ and PALM-2-XXXS being the draft model. Each statistic is computed using 1000 test prompts from different datasets on various tasks (each run is an average with 3 different random seeds). Numbers after $\pm$ represent standard deviation.

| Dataset | Block efficiency TOKENV | Block efficiency BLOCKV | Block efficiency Improve. ↑% | Wall clock time speedup over baseline TOKENV | Wall clock time speedup over baseline BLOCKV | Wall clock time speedup over baseline Improve. ↑% |
|---|---|---|---|---|---|---|
| LM1B | 2.24 ± 0.00 | 2.33 ± 0.01 | 4.23 ± 0.44 | 2.25 ± 0.00 | 2.34 ± 0.01 | 3.89 ± 0.41 |
| GPT Prompt | 2.41 ± 0.02 | 2.48 ± 0.01 | 2.96 ± 1.00 | 2.42 ± 0.02 | 2.48 ± 0.01 | 2.72 ± 0.94 |
| WebQA | 2.38 ± 0.01 | 2.45 ± 0.01 | 2.87 ± 0.13 | 2.39 ± 0.01 | 2.45 ± 0.01 | 2.63 ± 0.12 |
| PIQA | 2.36 ± 0.01 | 2.43 ± 0.01 | 3.22 ± 0.37 | 2.37 ± 0.01 | 2.44 ± 0.01 | 2.97 ± 0.35 |
| ShareGPT | 2.34 ± 0.00 | 2.42 ± 0.01 | 3.49 ± 0.12 | 2.35 ± 0.00 | 2.42 ± 0.01 | 3.16 ± 0.12 |
| XSum | 2.38 ± 0.01 | 2.45 ± 0.01 | 2.91 ± 0.63 | 2.39 ± 0.01 | 2.45 ± 0.01 | 2.68 ± 0.60 |
| GSM8K | 2.51 ± 0.01 | 2.58 ± 0.02 | 2.99 ± 0.47 | 2.51 ± 0.01 | 2.58 ± 0.02 | 2.74 ± 0.44 |
| WMT-DeEn | 2.22 ± 0.00 | 2.28 ± 0.00 | 2.59 ± 0.09 | 2.24 ± 0.00 | 2.29 ± 0.00 | 2.37 ± 0.08 |
| Average | 2.35 | 2.43 | 3.16 | 2.36 | 2.43 | 2.89 |

Table 9: Speedup comparison between token verification (TOKENV) and block verification (BLOCKV) with $\gamma = 6$ and PALM-2-XXXS being the draft model. Each statistic is computed using 1000 test prompts from different datasets on various tasks (each run is an average with 3 different random seeds). Numbers after $\pm$ represent standard deviation.

| Dataset | Block efficiency TOKENV | Block efficiency BLOCKV | Block efficiency Improve. ↑% | Wall clock time speedup over baseline TOKENV | Wall clock time speedup over baseline BLOCKV | Wall clock time speedup over baseline Improve. ↑% |
|---|---|---|---|---|---|---|
| LM1B | 2.36 ± 0.01 | 2.48 ± 0.00 | 4.93 ± 0.46 | 2.27 ± 0.01 | 2.37 ± 0.00 | 4.55 ± 0.43 |
| GPT Prompt | 2.58 ± 0.04 | 2.72 ± 0.02 | 5.57 ± 1.29 | 2.46 ± 0.03 | 2.59 ± 0.01 | 5.10 ± 1.22 |
| WebQA | 2.54 ± 0.00 | 2.68 ± 0.02 | 5.46 ± 0.50 | 2.43 ± 0.00 | 2.55 ± 0.01 | 5.02 ± 0.47 |
| PIQA | 2.50 ± 0.00 | 2.62 ± 0.01 | 5.06 ± 0.39 | 2.39 ± 0.00 | 2.50 ± 0.01 | 4.66 ± 0.37 |
| ShareGPT | 2.47 ± 0.01 | 2.60 ± 0.01 | 5.10 ± 0.49 | 2.37 ± 0.01 | 2.48 ± 0.01 | 4.69 ± 0.46 |
| XSum | 2.54 ± 0.01 | 2.67 ± 0.01 | 4.83 ± 0.47 | 2.43 ± 0.01 | 2.54 ± 0.01 | 4.45 ± 0.44 |
| GSM8K | 2.71 ± 0.03 | 2.83 ± 0.00 | 4.27 ± 0.89 | 2.58 ± 0.02 | 2.69 ± 0.00 | 3.92 ± 0.84 |
| WMT-DeEn | 2.31 ± 0.01 | 2.43 ± 0.02 | 5.38 ± 0.57 | 2.21 ± 0.00 | 2.32 ± 0.01 | 4.99 ± 0.54 |
| Average | 2.50 | 2.63 | 5.07 | 2.39 | 2.50 | 4.67 |

Table 10: Speedup comparison between token verification (TOKENV) and block verification (BLOCKV) with $\gamma = 8$ and PALM-2-XXXS being the draft model. Each statistic is computed using 1000 test prompts from different datasets on various tasks (each run is an average with 3 different random seeds). Numbers after $\pm$ represent standard deviation.

| Dataset | Block efficiency TOKENV | Block efficiency BLOCKV | Block efficiency Improve. ↑% | Wall clock time speedup over baseline TOKENV | Wall clock time speedup over baseline BLOCKV | Wall clock time speedup over baseline Improve. ↑% |
|---|---|---|---|---|---|---|
| LM1B | 2.40 ± 0.01 | 2.55 ± 0.01 | 6.19 ± 0.43 | 2.13 ± 0.01 | 2.25 ± 0.01 | 5.28 ± 0.40 |
| GPT Prompt | 2.66 ± 0.01 | 2.82 ± 0.02 | 6.28 ± 1.01 | 2.35 ± 0.01 | 2.47 ± 0.02 | 5.37 ± 0.95 |
| WebQA | 2.61 ± 0.01 | 2.78 ± 0.00 | 6.27 ± 0.49 | 2.31 ± 0.01 | 2.43 ± 0.00 | 5.39 ± 0.46 |
| PIQA | 2.57 ± 0.01 | 2.76 ± 0.01 | 7.48 ± 0.51 | 2.27 ± 0.01 | 2.42 ± 0.01 | 6.51 ± 0.47 |
| ShareGPT | 2.54 ± 0.01 | 2.71 ± 0.01 | 6.63 ± 0.72 | 2.25 ± 0.01 | 2.38 ± 0.01 | 5.68 ± 0.68 |
| XSum | 2.60 ± 0.01 | 2.77 ± 0.00 | 6.46 ± 0.49 | 2.30 ± 0.01 | 2.43 ± 0.00 | 5.53 ± 0.46 |
| GSM8K | 2.82 ± 0.02 | 2.98 ± 0.03 | 5.48 ± 1.18 | 2.49 ± 0.01 | 2.60 ± 0.03 | 4.62 ± 1.11 |
| WMT-DeEn | 2.37 ± 0.00 | 2.49 ± 0.01 | 5.33 ± 0.46 | 2.10 ± 0.00 | 2.20 ± 0.01 | 4.53 ± 0.43 |
| Average | 2.57 | 2.73 | 6.27 | 2.28 | 2.40 | 5.36 |
