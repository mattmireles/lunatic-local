# List-Level Distribution Coupling with Applications to Speculative Decoding and Lossy Compression

> **Paper metadata**
>
> - **Authors:** Joseph Rowan, Truong Buu Phan, Ashish Khisti
> - **Venue/status:** Advances in Neural Information Processing Systems 38
> - **Published:** 2025; arXiv 2025-06-05; revision 2026-01-11
> - **Identifier:** DOI 10.52202/085713-0197; arXiv:2506.05632v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2506.05632v3) · [Publication](https://doi.org/10.52202/085713-0197)
> - **Ingest source:** `README/Papers/pdfs/list-level-distribution-coupling-with-applications-to-speculative-decoding-and-lossy-compression.pdf` ([PDF](https://arxiv.org/pdf/2506.05632))
> - **Source SHA-256:** `4027b8dc0dadd1a92d195d170d9aa4c657adb0d215d6389f2967ac35ef4afd61`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

The proceedings give Truong Buu Phan; the manuscript uses Buu Phan. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Fast Inference from Transformers via Speculative Decoding](./fast-inference-from-transformers-via-speculative-decoding.md) — Distinguish the candidate sampling law from the law of the emitted token.
- [Speculative Sampling via Exponential Races](./speculative-sampling-via-exponential-races.md) — Distinguish the candidate sampling law from the law of the emitted token.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Recursive Speculative Decoding: Accelerating LLM Inference via Sampling Without Replacement](./recursive-speculative-decoding-accelerating-llm-inference-via-sampling-without.md) — cited in references (arXiv:2402.14160)
- **Papers:** [Zero Entropy Speculative Decoding](./zero-entropy-speculative-decoding.md) — cites this paper (arXiv:2506.05632)

---

# List-Level Distribution Coupling with Applications to Speculative Decoding and Lossy Compression

**Joseph Rowan**<sup>1</sup> **Buu Phan**<sup>1</sup> **Ashish Khisti**<sup>1</sup>

<sup>1</sup>University of Toronto

`{joseph.rowan,truong.phan}@mail.utoronto.ca`, `akhisti@ece.utoronto.ca`

## Abstract

We study a relaxation of the problem of coupling probability distributions — a list of samples is generated from one distribution and an *accept* is declared if any one of these samples is identical to the sample generated from the other distribution. We propose a novel method for generating samples, which extends the Gumbel-max sampling suggested in Daliri et al. [9] for coupling probability distributions. We also establish a corresponding lower bound on the acceptance probability, which we call the *list matching lemma*. We next discuss two applications of our setup. First, we develop a new mechanism for multi-draft speculative sampling that is simple to implement and achieves performance competitive with baselines such as SpecTr [38] and SpecInfer [34] across a range of language tasks. Our method also guarantees a certain degree of *drafter invariance* with respect to the output tokens which is not supported by existing schemes. We also provide a theoretical lower bound on the token level acceptance probability. As our second application, we consider distributed lossy compression with side information in a setting where a source sample is compressed and available to multiple decoders, each with independent side information. We propose a compression technique that is based on our generalization of Gumbel-max sampling and show that it provides significant gains in experiments involving synthetic Gaussian sources and the MNIST image dataset.

## 1 Introduction

Coordinated sampling, where samples are drawn from two distributions in such a way that the probability of the samples being equal is maximized, is a fundamental problem in probability [17, 18, 37, 40] with applications to machine learning [9, 25, 38], data compression [12, 39] and information theory [8, 26]. The general problem is as follows. Consider two parties, Alice and Bob, who wish to generate samples $X$ and $Y$ from distributions $p_X$ and $q_Y$ respectively. For now, we limit our attention to the case where $p_X$ and $q_Y$ are discrete; importance sampling will later allow us to extend the discussion to approximate sampling from continuous distributions as well. A first goal is to construct a scheme that Alice and Bob can follow to maximize the matching or acceptance probability $\Pr[X = Y]$ while ensuring each sample follows the appropriate marginal distribution. If they both have access to $p_X$ and $q_Y$, the problem reduces to that of finding the best joint distribution for $X$ and $Y$ subject to the marginal constraints, which is called a *maximal coupling* between $p_X$ and $q_Y$ [40]. For discrete distributions, such an coupling can be found and the resulting optimal matching probability is $\Pr[X = Y] = 1 - d_{\mathrm{TV}}(p_X, q_Y)$, where $d_{\mathrm{TV}}$ is the total variation distance [17, 37, 40].

However, the requirement that both parties can access $p_X$ and $q_Y$ precludes the use of maximal couplings in many settings where it is desirable to limit communication between Alice and Bob, meaning each can no longer sample with full knowledge of the other's distribution. Sampling methods based on common randomness offer a convenient solution, and have been shown to achieve matching probabilities close to that of the maximal coupling despite their relative simplicity [9]. In particular, if Alice and Bob both sample from $p_X$ and $q_Y$ by applying the Gumbel-max trick to shared random numbers, it is possible to achieve $\Pr[X = Y] \ge (1 - d_{\mathrm{TV}}(p_X, q_Y))/(1 + d_{\mathrm{TV}}(p_X, q_Y))$, which is a lower bound in the communication-free setting [2, 9].

In this paper, we are interested in an extension of the communication-free coupling problem where one of the parties, say Alice, generates $K$ independent samples from $p_X$. Letting the set of Alice's samples be $\{X^{(1)}, …, X^{(K)}\}$, the new matching probability is taken to be $\Pr[Y ∈ \{X^{(1)}, …, X^{(K)}\}]$; intuitively, Alice's output is said to match Bob's if at least one sample agrees. However, it is not immediately obvious how $Y$ and X<sup>(1)</sup>, …, X<sup>(K)</sup> should be sampled in this new setting if we wish to maximize the matching probability. As a solution, we introduce a simple algorithm that we call *Gumbel-max list sampling* (GLS) to generate coupled samples, together with a corresponding lower bound on the acceptance probability. On the practical side, we apply GLS to derive a new algorithm for multi-draft speculative decoding [34, 38], a popular technique for accelerating inference from large language models (LLMs). Later, we also demonstrate an application to distributed lossy compression when independent side information is available at each of $K$ separate decoders, extending the classical formulation of Wyner and Ziv [45]. In summary, our contributions are:

1. We present GLS as a conceptually simple framework for coordinated sampling from discrete distributions when one party produces multiple proposals, extending the single-proposal Gumbel-max coupling technique in Daliri et al. [9], and establish a theoretical lower bound on the matching probability.

2. Based on GLS, we describe a novel multi-draft speculative decoding scheme. Our scheme differs from prior approaches [34, 38], as it does not involve rejection sampling and satisfies a certain notion of *drafter invariance* with respect to the output tokens, for which we give a formal definition.

3. We use GLS to devise a compression technique for distributed lossy source coding where a sample is compressed and sent simultaneously to several decoders, each having access to independent side information. We conduct experiments and show improved rate-distortion performance on Gaussian sources and the MNIST image dataset.

## 2 Related work

**Couplings and coordinated sampling.** From a theoretical perspective, couplings between probability distributions have been used to prove results in probability theory, including limit theorems, convergence results and various inequalities [17, 18, 40]. A reference on these mathematical techniques can be found in Thorisson [40], including algorithms for constructing maximal couplings and their relationship to the total variation distance. More relevant to this paper are techniques that create couplings via common random numbers, which can be applied in very general contexts [13, 14]. In particular, applications to categorical distributions have been studied under the name of weighted coordinate sampling [2, 33]. Recently, Daliri et al. [9] demonstrated how Gumbel-max sampling can be used to generate such couplings and simultaneously introduced the idea of drafter-invariant speculative decoding, though their results and theory were limited to the single-draft case. Part of our contribution is an extension of their work to settings with multiple proposals.

**Lossy source coding via channel simulation.** Lossy compression schemes based on channel simulation rely on similar probabilistic tools to those examined in this paper. While perfect reconstruction can be achieved with an unbounded number of samples, as established by Li and El Gamal [27] through the Poisson functional representation lemma (PFRL), practical methods often resort to importance sampling to communicate approximate samples from continuous distributions [15, 39]. Extending this to the classical problem of source coding with side information at the decoder as posed by Wyner and Ziv [45], Li and Anantharam [26] introduced the Poisson matching lemma (PML), which they used to prove a one-shot version of the Wyner-Ziv theorem along with non-asymptotic variants of other standard results from information theory. However, the PML construction still requires access to an infinite number of samples. Phan et al. [36] adapted the PML to practical settings through importance sampling at the cost of allowing a bounded error probability, introducing a framework called the importance matching lemma (IML). We use GLS to derive an extension where there are several independent decoders with independent side information.

**Speculative decoding.** Speculative decoding, concurrently introduced by Leviathan et al. [25] and Chen et al. [5], is a popular technique for accelerating inference from LLMs. The main idea is to use a small draft model to parallelize autoregressive decoding from a larger target model, adopting a draft-then-verify approach. Follow-up works have focused on aligning the drafter more closely with the target [32, 49], decreasing the cost of running the draft model [4, 28] or optimizing the length of speculative generation [31]. Most pertinent to our work are multi-draft extensions of speculative decoding where several draft tokens are selected as candidates for verification to increase the expected number of accepted tokens [20]. While maximal couplings are generally used for single-draft methods, they prove intractable in the multi-draft case, where methods based on heuristics or approximations of optimal transport are often used instead [34, 38]. Directly relevant to our contribution is the single-draft drafter-invariant speculative decoding technique recently proposed by Daliri et al. [9], which demonstrates a scheme based on common random numbers instead of rejection sampling. Our work extends this idea to the multi-draft setting.

## 3 Gumbel-max List Sampling

Recalling the setup from section 1, where Bob samples $Y$ from $q_Y$ and Alice samples $X^{(1)}, \ldots, X^{(K)}$ from $p_X$ without communication, how should these samples be generated to maximize the acceptance probability? As a motivating example, take $K = 2$ and let the support of $p_X$ and $q_Y$ be $\{1, 2\}$. Using the Gumbel-max approach from Daliri et al. [9], we could start by choosing shared i.i.d. random numbers $S_1, S_2 \sim \mathrm{Exp}(1)$ and sampling

$$Y = \arg\min\left(\frac{S_1}{q_Y(1)}, \frac{S_2}{q_Y(2)}\right) \quad \text{and} \quad X^{(1)} = \arg\min\left(\frac{S_1}{p_X(1)}, \frac{S_2}{p_X(2)}\right), \qquad (1)$$

which would ensure that Pr[X<sup>(1)</sup> = Y] ≥ (1 - $d_{TV}$($p_{X}$, $q_{Y}$))/(1 + $d_{TV}$($p_{X}$, $q_{Y}$)) [9]. But, how should we choose X<sup>(2)</sup>? Unfortunately, if we use $S_1$ and $S_2$ again to sample X<sup>(2)</sup>, we would always get X<sup>(1)</sup> = X<sup>(2)</sup>. Hence, the matching probability would not increase with the number of samples from Alice. An alternative is to create independent random numbers $S_3, S_4 ∼ \mathrm{Exp}(1)$ and take

$$X^{(2)} = \arg\min\left(\frac{S_3}{p_X(1)}, \frac{S_4}{p_X(2)}\right). \qquad (2)$$

This *does* increase the acceptance probability, but there is now no coupling between $X^{(2)}$ and $Y$. As a result $P[X^{(2)} = Y]$ in general can be very small and we cannot expect a large gain compared to when Alice only generates $X^{(1)}$. The key idea of our GLS algorithm is to instead couple $X^{(1)}$ and $X^{(2)}$ with $Y$ simultaneously using a minimum operation over the shared exponential random variables. More precisely, we choose

$$Y = \arg\min\left(\frac{\min\{S_1, S_3\}}{q_Y(1)}, \frac{\min\{S_2, S_4\}}{q_Y(2)}\right),$$

while $X^{(1)}$ and $X^{(2)}$ are sampled as in (1) and (2). Intuitively, our approach coordinates $X^{(1)}$ and $X^{(2)}$ symmetrically with Bob's choice of $Y$, increasing the probability that at least one matches. We now describe GLS for arbitrary $N$ and $K$ and provide a lower bound on the acceptance probability.

We assume without loss of generality that $p_X$ and $q_Y$ are both on the alphabet $Ω = \{1, …, N\}$. In what follows we will call $p_X$ the proposal or draft distribution and $q_Y$ the target distribution; to simplify the notation we define $p_i := p_X(i)$ and $q_i := q_Y(i)$. Further let $\{\{S_i^{(k)}\}_{i=1}^N\}_{k=1}^K$ be $K$ sets of $N$ i.i.d. random variables, with $S_{i}$<sup>(k)</sup> ∼ Exp(1) for all $i$ and $k$. In practice, we can easily generate the $S_{i}$<sup>(k)</sup>'s given a source of uniform random numbers by taking $S_i^{(k)} = -\ln U_i^{(k)}$ where each $U_{i}$<sup>(k)</sup> ∼ Unif[0, 1]. The GLS procedure is as follows, and is also summarized in algorithm 1.

1. Select $Y = \arg\min_{1 \le i \le N} \min_{1 \le k \le K} S_i^{(k)}/q_i$ to generate a sample from $q_Y$.

2. Select $X^{(k)} = \arg\min_{1 \le i \le N} S_i^{(k)}/p_i$, $k = 1, \ldots, K$, to generate i.i.d. samples from $p_X$.

The acceptance probability is $\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\}]$. Before stating our main theorem, which will give a lower bound on this quantity, the following proposition is needed to establish that GLS returns valid samples from $p_X$ and $q_Y$. The proof can be found in appendix A.1.

### Algorithm 1 Gumbel-max List Sampling

1: **function** SAMPLEGLS($p_X$, $q_Y$)
2: Choose i.i.d. uniform random variables $\{\{U_i^{(k)}\}_{i=1}^N\}_{k=1}^K$ on $[0, 1]$.
3: $Y \leftarrow \arg\min_{1 \le i \le N} \min_{1 \le k \le K} [-\ln U_i^{(k)} / q_i]$
4: $X^{(k)} \leftarrow \arg\min_{1 \le i \le N} [-\ln U_i^{(k)} / p_i]$, $1 \le k \le K$
5: **if** $Y \in \{X^{(1)}, \ldots, X^{(K)}\}$ **then return** accept **else return** reject

**Proposition 1.** *The procedure described above (GLS) generates samples such that:*

1. $\Pr[X^{(k)} = j] = p_j$ for all $k \in \{1, \ldots, K\}$ and $j \in \{1, \ldots, N\}$.

2. $\Pr[Y = j] = q_j$ for all $j \in \{1, \ldots, N\}$.

With these preliminaries out of the way, we can state our lower bound, which we call the *list matching lemma* (LML). Again, the proof is deferred to appendix A.2.

**Theorem 1** (List matching lemma). *The matching probability is bounded below as*

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\}] \ge \sum_{j=1}^{N} \frac{K}{\sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (K - 1)q_i/q_j]}. \qquad (3)$$

*Furthermore, conditioned on $Y = j$, we have*

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j] \ge \left(1 + \frac{q_j}{K p_j}\right)^{-1}. \qquad (4)$$

*Remark* 1. The bound in Equation (3) recovers the exact matching probability in three important cases, namely for degenerate distributions where $p_X$ has all its mass on one element, when $K = 1$ for any pair of distributions, and when $p_X$ and $q_Y$ are identical. These special cases are considered further and proven in appendix A.7.

Theorem 1 can be seen as a direct extension to the discrete case of the PML in Li and Anantharam [26, Lemma 1 on p. 3] and is in fact identical when there is a single proposal. Li and Anantharam did not however consider any precise counterpart to theorem 1, though they did discuss a different list decoding setting with multiple samples from one decoder [26, Remark 10 on p. 10]. From (4), we see that, for any $j$ such that $q_j > 0$ and $p_j > 0$, the matching probability achieved by GLS approaches 1 for large $K$. Moreover, an analog to proposition 1 holds if we instead sample independently from $K$ potentially different draft distributions $p_X^{(1)}, \ldots, p_X^{(K)}$. Since the notation becomes somewhat cumbersome, the formal statement and proof of this extension are relegated to appendix A.3.

## 4 Application to drafter-invariant multi-draft speculative decoding

Using GLS to sample from the output distribution of an LLM suggests a simple but novel algorithm for drafter-invariant multi-draft speculative decoding, analogous to the single-draft procedure from Daliri et al. [9], which uses standard Gumbel-max sampling. In this section, we review the mathematical formulation of multi-draft speculative decoding, define what exactly we mean by drafter invariance and present our new algorithm along with a lower bound on the token acceptance probability.

### 4.1 Problem setup and drafter invariance

Let $M_b$ and $M_{s}$<sup>(k)</sup> be the target and draft LLMs respectively, where $1 ≤ k ≤ K$. $M_b$ and $M_{s}$<sup>(k)</sup> take the form of conditional distributions $M_b(· ∣ x_{1:t})$ and $M_{s}$<sup>(k)</sup>(· ∣ $x_{1:t}$), which give the probability of a token appearing at position $t + 1$ given the context $x_{1:t} := (x_1, …, x_t)$. For convenience, we will refer to the context as $\mathbf{c}$ and assume the alphabet is $Ω = \{1, …, N\}$. In multi-draft speculative decoding [34, 38], $K$ independent drafts of length $L$, which we denote $X_{1:L}$<sup>(1)</sup>, …, $X_{1:L}$<sup>(K)</sup>, are generated using either batching or tree attention [34] from $M_{s}$<sup>(1)</sup>, …, $M_{s}$<sup>(K)</sup> and then verified in parallel by the target model. In practice, the draft tokens are often i.i.d. and only a single draft model $M_s$ is used [38]. If at least one of the $K$ candidate tokens is accepted at each step, the first such token is appended to the output sequence. If all are rejected, the verification procedure stops and an extra token is sampled from an appropriately chosen residual distribution. The final output sequence is $Y_{1:τ}$, where $τ$ is the number of accepted tokens plus one.

We propose the following notion of drafter invariance, which we later show empirically can be accommodated without decreasing the inference speed. Intuitively, our notion requires that a given set of draft sequences must always induce the same output distribution regardless of the draft models that generated them. To state this condition formally, we write $X_{1:L}^{(k)} = X_{1:L}(M_s^{(k)})$ in what follows to show the dependence between each draft sequence and the language model that produced it. In appendix B, we further connect our notion to one introduced in Daliri et al. [9] for single-draft speculative decoding only.

**Definition 1** (Conditional drafter invariance). *A multi-draft speculative decoding algorithm is conditionally drafter invariant if, for all $1 \le j \le \tau$,*

$$\begin{aligned}
&\Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}, X_{1:L}(M_s^{(1)}) = x_{1:L}^{(1)}, \ldots, X_{1:L}(M_s^{(K)}) = x_{1:L}^{(K)}] \\
&\quad = \Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}, X_{1:L}(\tilde{M}_s^{(1)}) = x_{1:L}^{(1)}, \ldots, X_{1:L}(\tilde{M}_s^{(K)}) = x_{1:L}^{(K)}]
\end{aligned}$$

*for any choice of language models $M_s^{(1)}, \ldots, M_s^{(K)}$ and $\tilde{M}_s^{(1)}, \ldots, \tilde{M}_s^{(K)}$.*

In the following section, we will present a conditionally drafter-invariant speculative decoding algorithm based on GLS. Existing schemes, including SpecTr [38] and SpecInfer [34], do not satisfy conditional drafter invariance since their token verification procedures depend explicitly on the draft model's logits. Consequently, modifications affecting the draft model will propagate to the output even if the draft tokens themselves remain unchanged.

### 4.2 An algorithm for drafter-invariant multi-draft speculative decoding

Our approach involves coupled sampling from the draft and target models via GLS. Supposing we wish to use $K$ i.i.d. drafts from a single model $M_s$, at each decoding step we use the proposal distribution $p_X = M_s(\cdot \mid \mathbf{c})$ and the target distribution $q_Y = M_b(\cdot \mid \mathbf{c})$, then draw coupled samples according to algorithm 1. This procedure is detailed in algorithm 2, which also keeps track of the set of currently viable drafts and accounts for the fact that, in practical speculative decoding implementations, all the draft tokens must be generated autoregressively ahead of time.

The results developed in section 3 allow us to state some important properties of our method. Using the LML directly with the proposal and target distributions as above immediately gives the following lower bound on the token-level acceptance probability.

**Proposition 2.** *Let $M_s(\cdot \mid \mathbf{c})$ be $p_X$ and $M_b(\cdot \mid \mathbf{c})$ be $q_Y$ . Then, the probability of accepting at least one token at the current step with $K$ active drafts and context $\mathbf{c}$ satisfies*

$$\Pr[\text{accept}] \ge \sum_{j=1}^{N} \frac{K}{\sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (K - 1)q_i/q_j]}.$$

Moreover, proposition 1 leads to a guarantee of sequence-level correctness, such that the distribution over all sequences of output tokens matches that of autoregressive inference from the target model. We can also show conditional drafter invariance. Proofs can be found in appendix A.4.

**Proposition 3.** *For any given $\tau$ and for all $1 \le j \le \tau$, the output of algorithm 2 satisfies $\Pr[Y_{1:j} = y_{1:j}] = M_b(y_{1:j} \mid \mathbf{c})$ . Also, algorithm 2 is conditionally drafter invariant in the sense of definition 1.*

### 4.3 Experiments

**LLM inference with i.i.d. drafts.** Our first experiment evaluates our drafter-invariant multi-draft scheme in a typical LLM inference setting with i.i.d. draws from one draft model. The target model is Qwen 2.5-7 B [47] and, following Leviathan et al. [25], we use a smaller model from the same series, Qwen 2.5-0.5 B, as the drafter. To measure performance across a range of language tasks, prompts are executed from the GSM8K [7], HumanEval [6] and NaturalReasoning [48] datasets. All experiments are run on a single Nvidia RTX6000 Ada GPU with 48 GB of memory. Results are summarized in table 1, where we show the number of accepted tokens for each call to the large model, which is referred to as the block efficiency (BE), along with the percentage speedup in token rate (TR) relative to single-draft speculative decoding [25]. Further experimental results and details are provided in appendix D.1. Our method's token-rate performance matches that of SpecInfer [34] and SpecTr [38] within one standard error of the mean across all cases, even though these schemes do not offer drafter invariance, and exceeds that of the single-draft invariant scheme in Daliri et al. [9]. Our observations agree with recent results in Khisti et al. [20] showing that existing multi-draft algorithms perform almost equally well when i.i.d. drafts are used.

| Strategy | GSM8K BE | GSM8K TR (%) | HumanEval BE | HumanEval TR (%) | NaturalReasoning BE | NaturalReasoning TR (%) |
|---|---|---|---|---|---|---|
| SpecInfer [34] | 4.75 ± 0.00 | 4.56 ± 0.20 | 4.54 ± 0.01 | 7.89 ± 0.85 | 4.19 ± 0.01 | 12.49 ± 0.56 |
| SpecTr [38] | 4.78 ± 0.00 | 3.75 ± 0.17 | 4.56 ± 0.01 | 7.09 ± 0.77 | 4.22 ± 0.01 | 12.89 ± 0.96 |
| Our scheme | 4.78 ± 0.00 | 4.83 ± 0.24 | 4.55 ± 0.01 | 8.03 ± 0.97 | 4.18 ± 0.00 | 12.75 ± 1.14 |
| Daliri et al. [9] | 4.16 ± 0.01 | 0.63 ± 0.24 | 3.69 ± 0.01 | 0.04 ± 0.30 | 3.32 ± 0.00 | −2.23 ± 0.29 |

Table 1: LLM inference with i.i.d. drafts; we use $L = 4$ and $K = 8$ for the multi-draft methods. Token rates (TR) are shown as percentage speedups relative to single-draft speculative decoding, which has mean block efficiency (BE) 4.18, 3.75 and 3.43 on GSM8K, HumanEval and NaturalReasoning respectively.

**Guidelines on the choice of $K$.** The choice of $K$ in practical speculative decoding applications presents a crucial tradeoff. While increasing $K$ boosts the acceptance probability in line with proposition 2, it requires more computation to generate and verify the additional drafts, especially when large models are used. Adding more drafts offers performance gains so long as these operations can be done in parallel, yet there comes a point when available resources become oversubscribed and slowdowns ensue if $K$ is made too large. Furthermore, as memory requirements scale linearly with $K$, VRAM capacity can be become a limiting factor, all the more so when KV caching is enabled. We find that increasing $K$ up to 6 and in many cases 8 gives consistent wall-clock speedups, consistent with previous work on multi-draft speculative decoding [19, 34, 38]; concrete measurements for different values of $K$ may be found in appendix D.1.

**LLM inference with diverse drafts.** Our second experiment examines a more challenging scenario where several different drafters are used, each misaligned with the target. Using a collection of draft models, each exhibiting some degree of diversity during the training process, can naturally lead to improved efficiency. For example, training or fine-tuning the draft models on different tasks may alleviate the challenge of finding a single general-purpose, fast drafter. In our present paper we introduce diversity across different models as well as potential misalignment with the target model by varying the sampling temperature.

Specifically, we focus on experiments with $K = 2$ drafts where the temperature of each drafter is changed independently and is mismatched to the target, which itself has temperature 2.0. SpecTr verification can no longer be used because it is specialized to identically distributed proposals; comparisons to SpecInfer, which is the dominant verification strategy in concurrent empirical work [28, 29], remain possible. As shown in table 2, our method outperforms SpecInfer with respect to token rates on GSM8K [7], HumanEval [6] and MBPP [1] in the mismatched draft setting. Moreover, our scheme is less sensitive to the order in which the drafts appear, whereas SpecInfer's recursive rejection scheme [34] favors coupling with the first proposal — comparing the first and second rows of table 2, SpecInfer often exhibits slower token rates than single-draft speculative decoding when the first drafter's temperature deviates the most from the target in the 0.5/1.0 configuration, yet this weakness disappears when the drafts' order is swapped. Again, additional experimental results can be found in appendix D.1.

### Algorithm 2 Drafter-invariant multi-draft speculative decoding

1: Choose $L + 1$ sets of i.i.d. uniform random variables $\{\{U_i^{(j,k)}\}_{i=1}^N\}_{k=1}^K$, where $1 \le j \le L + 1$.
2: **for** $j = 1, \ldots, L$ **do**
3: **for** $k = 1, \ldots, K$ **do in parallel**
4: $p_X^{(j,k)} \leftarrow M_s(\cdot \mid X_{1:(j-1)}^{(k)}, \mathbf{c})$, $X_j^{(k)} \leftarrow \arg\min_{1 \le i \le N}[-\ln U_i^{(j,k)}/p_i^{(j,k)}]$
5: **for** $j = 1, \ldots, L + 1$ and $k = 1, \ldots, K$ **do in parallel**
6: $q_Y^{(j,k)} \leftarrow M_b(\cdot \mid X_{1:(j-1)}^{(k)}, \mathbf{c})$
7: Let the set of active drafts be $S = \{1, \ldots, K\}$.
8: **for** $j = 1, \ldots, L$ **do**
9: $Y_j \leftarrow \arg\min_{1 \le i \le N} \min_{k \in S}[-\ln U_i^{(j,k)}/q_i^{(j,k)}]$
10: **for** $k \in S$ **do**
11: **if** $X_j^{(k)} \neq Y_j$ **then** $S \leftarrow S \setminus \{k\}$
12: **if** $S = \emptyset$ **then return** $Y_1, \ldots, Y_j$
13: $Y_{L+1} \leftarrow \arg\min_{1 \le i \le N} \min_{k \in S}[-\ln U_i^{(L+1,k)}/q_i^{(L+1,k)}]$
14: **return** $Y_1, \ldots, Y_{L+1}$

| Strategy | Tmp. 1/2 | GSM8K BE | GSM8K TR (%) | HumanEval BE | HumanEval TR (%) | MBPP BE | MBPP TR (%) |
|---|---|---|---|---|---|---|---|
| SpecInfer [34] | 0.5/1.0 | 4.26 ± 0.02 | 0.06 ± 1.02 | 3.57 ± 0.02 | −1.96 ± 0.67 | 3.66 ± 0.01 | −1.87 ± 0.79 |
| SpecInfer [34] | 1.0/0.5 | 4.44 ± 0.03 | 4.57 ± 1.80 | 3.80 ± 0.03 | 4.13 ± 1.60 | 3.90 ± 0.02 | 4.77 ± 0.55 |
| SpecInfer [34] | 1.0/1.0 | 4.51 ± 0.02 | 6.02 ± 1.35 | 3.87 ± 0.02 | 6.32 ± 0.36 | 3.95 ± 0.02 | 5.17 ± 1.13 |
| Our scheme | 0.5/1.0 | 4.75 ± 0.02 | 11.50 ± 1.78 | 4.00 ± 0.01 | 9.80 ± 0.82 | 3.94 ± 0.02 | 5.64 ± 0.66 |
| Our scheme | 1.0/0.5 | 4.75 ± 0.02 | 11.40 ± 1.58 | 3.96 ± 0.02 | 8.77 ± 0.99 | 3.96 ± 0.02 | 5.99 ± 1.01 |
| Our scheme | 1.0/1.0 | 4.83 ± 0.02 | 13.68 ± 1.67 | 4.08 ± 0.02 | 12.15 ± 0.83 | 4.08 ± 0.01 | 8.57 ± 0.60 |

Table 2: LLM inference with diverse drafts; we use $L = 5$, $K = 2$ and the target temperature is 2.0. The temperatures of drafters 1 and 2 vary and are reported in the second column. Token rates (TR) are shown as percentage speedups relative to single-draft speculative decoding with drafter temperature 1.0, which has mean block efficiency (BE) 4.28, 3.65 and 3.71 on GSM8K, HumanEval and MBPP respectively.

### 4.4 Limitations

While our GLS-based speculative decoding algorithm as presented in algorithm 2 mostly functions as a drop-in replacement for standard speculative decoding [25], care must be taken when the vocabulary size is large. As in other multi-draft algorithms [34, 38], memory requirements to store the draft and target logits for each step scale as $O(NK)$, while we also need to generate a similarly large quantity of shared random numbers and compute the arg min across these sets. In practice, enabling top-K sampling significantly reduces this burden by allowing us to throw away all but $M \ll N$ high-probability tokens. Our experiments use the full Qwen 2.5 set of 151 936 possible tokens, demonstrating that large vocabularies are well-handled by GLS in a real-world inference setting. On the other hand, speculative decoding may fail to enhance performance with a poorly aligned draft model or extreme temperature mismatch; our approach can benefit from the proliferation of complementary techniques that encourage better draft-target alignment to obtain more robust performance [46, 49].

## 5 Application to lossy compression with side information

We now present an application of GLS to a distributed lossy compression problem with one encoder and $K$ decoders, where each has access to independent side information, thereby extending the compression technique presented in Phan et al. [36] to a list decoding setting. Our setup is distinct from a more common multi-decoder extension of Wyner-Ziv coding where the decoders access side information with different levels of statistical correlation with the source, and are required to produce reconstructions of varying fidelity [41]. In contrast we allow multiple chances to decode the compressed source representation using independent side information samples, related to list decoding approaches in information theory [11]. We are motivated by practical scenarios where shared data is compressed and sent to each decoder for later use in a downstream task, and overall success is predicated on at least one decoder completing the task correctly. Conceptually, this mirrors the set-membership definition of matching probability used in theorem 1.

As a concrete example, consider a decentralized vision-based aircraft detection system where a base station captures a large-scale image of the sky, while several remote sub-stations obtain images with a narrower field of view from particular locations. After a compressed representation of the base station's image is broadcast, each sub-station uses its private image as side information to reconstruct the global view, then uses this reconstruction along with the local image as input to a detection algorithm. The system as a whole is declared successful if at least one sub-station detects the aircraft overhead, reflecting the standard notion of detection probability in distributed detection theory [42]. In this paper, we limit our discussion to the intermediate reconstruction error, leaving the mechanics of any downstream detection to future work as these will depend on the specifics of the application.

Figure 1: Problem setting for lossy compression with side information at the decoder.

### 5.1 Problem setup and coding scheme

Figure 1 gives an overview of our coding scheme. The encoder observes a realization of $A \sim p_A$ from the source, which should be broadcast identically to $K$ decoders at a rate of $R$ bits per sample via a message $M$. Decoder $k$, where $1 \le k \le K$, further observes the side information $T_k \sim p_{T|A}$ and combines this with the message sent by the encoder to produce an output $W_k$ that aims to follow the conditional distribution $p_{W|A}$ and marginal $p_W$. The $T_k$'s are taken to be i.i.d. and $p_{W|A}$ is usually chosen to satisfy an expected distortion constraint $\mathbb{E}[d(A, \hat{A})]$, where $d$ is a distortion metric and $\hat{A}$ is the final reconstruction, calculated as $\hat{A} = g(W, T)$ for some decoding function $g$. We limit our attention here to discrete probability distributions, although we further show in appendix C how our scheme can be extended to continuous distributions through importance sampling.

Following Phan et al. [36], we let $p_{W|T}$ be the conditional distribution of $W$ given the side information $T$, which can readily be calculated as $p_{W|T}(w \mid t) = \sum_{a'} p_{W|A}(w \mid a')p_{A|T}(a' \mid t)$. Assuming $W \in \{1, \ldots, N\}$, we generate $N$ uniform integers $\ell_1, \ldots, \ell_N$ i.i.d. on $\{1, \ldots, L_{\max}\}$, where $L_{\max}$ is a positive integer. We define the random tuple $B = (W, \ell)$ distributed according to $p_B(w, \ell) = p_W(w)/L_{\max}$ and the associated samples $B_i = (i, \ell_i)$ for $1 \le i \le N$, thereby covering the full sample space of $W$. Using the procedure described in section 3, we also let $\{\{S_i^{(k)}\}_{i=1}^N\}_{k=1}^K$ be $K$ sets of $N$ i.i.d. Exp(1) random variables. To sample from $p_{B|A}$, given that $A = a$ is observed, the encoder selects an index $Y$ given by

$$Y = \arg\min_{1 \le i \le N} \min_{1 \le k \le K} \frac{S_i^{(k)}}{p_{B|A}(B_i \mid a)} = \arg\min_{1 \le i \le N} \min_{1 \le k \le K} \frac{S_i^{(k)}}{p_{W|A}(i \mid a)}.$$

Supposing $Y = j$, the encoder transmits the message $M = \ell_j$ so that decoder $k$ has access to the tuple $Z_k = (T_k, \ell_j)$. The rate is therefore $R = \log L_{\max}$ bits, as this is the bit-width of $M$. The target distribution used by each decoder is taken to be $p_{B|Z}(w, \ell \mid t, \ell_j) = p_{W|T}(w \mid t)1_{\{\ell = \ell_j\}}$. Finally, given $T_k = t_k$, decoder $k$ selects the index $X^{(k)}$ according to

$$X^{(k)} = \arg\min_{1 \le i \le N} \frac{S_i^{(k)}}{p_{B|Z}(B_i \mid t_k, \ell_j)} = \arg\min_{1 \le i \le N} \frac{S_i^{(k)}}{p_{W|T}(i \mid t_k)1_{\{\ell_i = \ell_j\}}}.$$

### 5.2 Bound on the error probability

To apply GLS in the compression setting, our analysis must include the source, side information and message sent by the encoder. We therefore start by outlining a modified GLS procedure that allows the encoder to condition its output on the source $A$, while the decoder's output is conditioned on a set of related random variables $Z_1^K := \{Z_k\}_{k=1}^K$. As in section 3, we consider discrete marginal distributions $p_X$ and $q_Y$ on $\Omega = \{1, \ldots, N\}$, but now assume they are related by arbitrary conditional distributions $q_{Y|A}$, $p_{Z|Y,A}$ and $p_{X|Z}$. The common randomness $\{\{S_i^{(k)}\}_{i=1}^N\}_{k=1}^K$ is as before. We also define $q_j(a) := q_{Y|A}(j \mid a)$ and $p_j(z) := p_{X|Z}(j \mid z)$. The new sampling strategy is as follows:

1. Upon observing $A = a$, the encoder selects $Y = \arg\min_{1 \le i \le N} \min_{1 \le k \le K} S_i^{(k)}/q_i(a)$ to generate a sample from $q_{Y|A}$.

2. Given $Y = j$, we sample $Z_1, \ldots, Z_K$ i.i.d. according to $p_{Z|Y,A}(\cdot \mid j, a)$.

3. Given $Z_k = z_k$, decoder $k$ selects $X^{(k)} = \arg\min_{1 \le i \le N} S_i^{(k)}/p_i(z_k)$.

Figure 2: Experiments on a Gaussian source. (a)–(c): Matching probability, from left to right: GLS without side information, GLS with side information, baseline with side information. The baseline does not benefit from multiple decoders without side information. (d): Rate-distortion curves for GLS and baseline (BL) schemes.

We also derive a corresponding extension of the LML to bound the matching probability of the conditional GLS scheme. Intuitively, while the LML in theorem 1 deals with the case where no communication is permitted, here we control the amount of communication by choosing $p_{Z|Y,A}$.

**Theorem 2** (Conditional LML). *Using the strategy above, the error probability satisfies*

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j, A = a, Z_1^K = z_1^K] \ge \sum_{k=1}^{K} \left(K + \frac{q_j(a)}{p_j(z_k)}\right)^{-1}.$$

Theorem 2 follows from the LML by realizing that $\{\{S_i^{(k)}\}_{i=1}^N\}_{k=1}^K \to (Y, A) \to Z_1^K$ forms a Markov chain, and therefore the $Z_k$'s are conditionally independent of the shared randomness given $Y$ and $A$. The full proof is given in appendix A.5. Using theorem 2, we now have the following bound on the error probability of our coding scheme. The proof can be found in appendix A.6.

**Proposition 4.** *For the coding scheme in section 5.1, the error probability is bounded above as*

$$\Pr[Y \notin \{X^{(1)}, \ldots, X^{(K)}\}] \le 1 - \mathbb{E}_{A,W,T}\left[\left(1 + \frac{2^{i(W;A|T)}}{K L_{\max}}\right)^{-1}\right] \qquad (5)$$

*where $i_{W,A|T}(w; a \mid t) = \log(p_{W|A}(w \mid a)/p_{W|T}(w \mid t))$ is the conditional information density.*

**Synthetic Gaussian source.** As a canonical example, we consider a Gaussian source $A \sim \mathcal{N}(0, 1)$. The side information is $T_k = A + \zeta_k$, where $\zeta_k \sim \mathcal{N}(0, \sigma_{T|A}^2)$ and $\sigma_{T|A}^2 = 0.5$. The encoder's target distribution follows $p_{W|A}(\cdot \mid a) = \mathcal{N}(a, \sigma_{W|A}^2)$, with $\sigma_{W|A}^2$ interpreted as the distortion permitted by the compression scheme. Note that since the target distribution is now continuous, it is not possible to achieve perfect reconstruction with a finite number of samples. However, we can get arbitrarily close by using importance sampling and then applying GLS to an empirical distribution defined by the importance weights, as detailed in appendix C. Moreover, a closed form for the decoder's target distribution $p_{W|T}$ exists in the Gaussian case, and turns out to be $p_{W|T}(\cdot \mid t) = \mathcal{N}(t/\sigma_T^2, \sigma_W^2 - 1/\sigma_T^2)$. Concerning the reconstruction function $g$, decoder $k$ forms the minimum mean squared error (MMSE) estimate of $A$ given $T_k$ and $W_k$, and we then choose the estimate with the least distortion among all decoders. The target distribution and MMSE estimator are both derived in appendix D.3, along with other experimental details.

Figure 2 illustrates how the matching probability increases in both the rate and the number of decoders, while the observed distortion decreases. We also show comparisons to a baseline scheme where all decoders share the same set of random numbers; we are not aware of any other competitive baseline for the list decoding setting considered here. GLS-based decoding improves substantially over the baseline when $K > 1$, particularly at low rates, as the probability of matching with the encoder at least once is increased. For $K = 1$, both methods are equivalent to the single-decoder technique described in Phan et al. [36, p. 6].

**Lossy compression on MNIST.** We now apply our technique to distributed image compression [35, 43] using the MNIST dataset [24]. In our experiments, the right half of each image is the source while the side information is a randomly selected $7 \times 7$ crop from the left half. We adopt a neural compression technique similar to that in Phan et al. [36] using a $\beta$-variational autoencoder ($\beta$-VAE) [16]. Details of our setup are given in appendix D.4, where we also describe how the $\beta$-VAE architecture fits into our coding scheme as laid out in section 5.1.

Figure 3: Examples showing success and failure modes of our compression scheme on MNIST.

Figure 4: Rate-distortion curves on MNIST for GLS and baseline (BL) schemes.

Figure 3 shows some representative examples from our image compression pipeline. Errors may occur at the encoder, decoder or both; cases where the encoder's output is correct but the decoder's is not are caused by error events of the type dealt with in (5). Our scheme's rate-distortion performance improves with the number of decoders as shown in figure 4; comparisons to the same baseline used in the previous experiment, with only one set of random numbers, demonstrate consistent improvements particularly at lower rates.

### 5.3 Limitations

Unlike speculative decoding applications, which most often operate in single-GPU or homogeneous multi-GPU environments [4, 28], lossy compression algorithms may conceivably see deployment in distributed systems and we therefore must consider how to communicate the shared randomness between the encoder and decoder. This is usually done by sharing or agreeing upon a random seed before starting the compression procedure, the cost of which may be amortized across many transmissions [39]. Furthermore, our error probability analysis assumes that floating-point operations have the same deterministic behavior at both the encoder and decoder, which may be violated in practice. We emphasize that these limitations are not unique to GLS but rather applicable to methods based on Gumbel-max sampling or common randomness more generally, which benefit from numerous implementation techniques within the machine learning [22], compression [36, 39] and coordinated sampling [2, 8] literature.

## 6 Conclusion

We studied the problem of coupling probability distributions without communication when several samples are available from one of the distributions, and introduced the GLS algorithm to draw coupled samples in this setting along with a lower bound on the resulting acceptance probability. These results were then used to derive novel algorithms for drafter-invariant multi-draft speculative decoding and lossy compression with side information. Avenues for future work include applying GLS with importance sampling to generalize speculative decoding to models with continuous sample spaces such as diffusion models [3]. Furthermore, an alternative relaxation of distribution coupling might allow both parties to generate a list and declare an *accept* if the intersection between the lists is nonempty. Finding relevant practical applications as well as efficient sampling techniques for such a generalization is another interesting direction for further research. We have made the code for all our experiments available at https://github.com/jsrowan/MultiDraftSpeculativeDecoding.

## 7 Acknowledgements

We thank Hitachi Solutions for funding the present research. Resources used in preparing this research were moreover provided, in part, by the Province of Ontario, the Government of Canada through CIFAR, and companies sponsoring the Vector Institute (www.vectorinstitute.ai/partnerships/).

## References

- [1] J. Austin, A. Odena, M. Nye, M. Bosma, H. Michalewski, D. Dohan, E. Jiang, C. Cai, M. Terry, Q. Le, and C. Sutton. Program synthesis with large language models, 2021. URL https://arxiv.org/abs/2108.07732.

- [2] M. Bavarian, B. Ghazi, E. Haramaty, P. Kamath, R. L. Rivest, and M. Sudan. Optimality of correlated sampling strategies. *Theory of Computing*, 16(12):1–18, 2020.

- [3] V. D. Bortoli, A. Galashov, A. Gretton, and A. Doucet. Accelerated diffusion models via speculative sampling. In *Proceedings of the 42nd International Conference on Machine Learning*, pages 12590–12631, 2025.

- [4] T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, and T. Dao. Medusa: simple LLM inference acceleration framework with multiple decoding heads. In *Proceedings of the 41st International Conference on Machine Learning*, pages 5209–5235, 2024.

- [5] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper. Accelerating large language model decoding with speculative sampling, 2023. URL https://arxiv.org/abs/2302.01318.

- [6] M. Chen, J. Tworek, H. Jun, Q. Yuan, H. P. de Oliveira Pinto, J. Kaplan, H. Edwards, Y. Burda, N. Joseph, G. Brockman, A. Ray, R. Puri, G. Krueger, M. Petrov, H. Khlaaf, G. Sastry, P. Mishkin, B. Chan, S. Gray, N. Ryder, M. Pavlov, A. Power, L. Kaiser, M. Bavarian, C. Winter, P. Tillet, F. P. Such, D. Cummings, M. Plappert, F. Chantzis, E. Barnes, A. Herbert-Voss, W. H. Guss, A. Nichol, A. Paino, N. Tezak, J. Tang, I. Babuschkin, S. Balaji, S. Jain, W. Saunders, C. Hesse, A. N. Carr, J. Leike, J. Achiam, V. Misra, E. Morikawa, A. Radford, M. Knight, M. Brundage, M. Murati, K. Mayer, P. Welinder, B. McGrew, D. Amodei, S. McCandlish, I. Sutskever, and W. Zaremba. Evaluating large language models trained on code, 2021. URL https://arxiv.org/abs/2107.03374.

- [7] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman. Training verifiers to solve math word problems, 2021. URL https://arxiv.org/abs/2110.14168.

- [8] P. Cuff. Communication requirements for generating correlated random variables. In *2008 IEEE International Symposium on Information Theory*, pages 1393–1397, 2008.

- [9] M. Daliri, C. Musco, and A. T. Suresh. Coupling without communication and drafter-invariant speculative decoding. In *IEEE International Symposium on Information Theory*, 2025.

- [10] D. Dua, Y. Wang, P. Dasigi, G. Stanovsky, S. Singh, and M. Gardner. DROP: a reading comprehension benchmark requiring discrete reasoning over paragraphs. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics*, pages 2368–2378, 2019.

- [11] P. Elias. List decoding for noisy channels. Technical report, Research Laboratory of Electronics, Massachusetts Institute of Technology, 1957.

- [12] G. Flamich, M. Havasi, and J. M. Hernández-Lobato. Compressing images by encoding their latent representations with relative entropy coding. In *Advances in Neural Information Processing Systems*, volume 33, pages 16131–16141, 2020.

- [13] S. Gal, R. Y. Rubinstein, and A. Ziv. On the optimality and efficiency of common random numbers. *Mathematics and Computers in Simulation*, 26(6):502–512, 1984.

- [14] P. Glasserman and D. D. Yao. Some guidelines and guarantees for common random numbers. *Management Science*, 38(6):884–908, 1992.

- [15] M. Havasi, R. Peharz, and J. M. Hernández-Lobato. Minimal random code learning: getting bits back from compressed model parameters. In *7th International Conference on Learning Representations*, 2019.

- [16] I. Higgins, L. Matthey, A. Pal, C. Burgess, X. Glorot, M. Botvinick, S. Mohamed, and A. Lerchner. *β*-VAE: learning basic visual concepts with a constrained variational framework. In *International Conference on Learning Representations*, 2017.

- [17] F. D. Hollander. Probability theory: the coupling method. Lecture notes, Leiden University, 2012. URL https://mathematicaster.org/teaching/lcs22/hollander_coupling.pdf.

- [18] P. E. Jacob. Couplings and Monte Carlo. Lecture notes, Harvard University, 2020. URL https://sites.google.com/site/pierrejacob/cmclectures.

- [19] W. Jeon, M. Gagrani, R. Goel, J. Park, M. Lee, and C. Lott. Recursive speculative decoding: accelerating LLM inference via sampling without replacement, 2024. URL https://arxiv.org/abs/2402.14160.

- [20] A. J. Khisti, M. R. Ebrahimi, H. Dbouk, A. Behboodi, R. Memisevic, and C. Louizos. Multi-draft speculative sampling: canonical decomposition and theoretical limits. In *13th International Conference on Learning Representations*, 2025.

- [21] D. P. Kingma and J. Ba. Adam: a method for stochastic optimization. In *International Conference on Learning Representations*, 2015.

- [22] W. Kool, H. V. Hoof, and M. Welling. Stochastic beams and where to find them: the Gumbel-top-*k* trick for sampling sequences without replacement. In *Proceedings of the 36st International Conference on Machine Learning*, pages 3499–3508, 2019.

- [23] A. Krizhevsky. Learning multiple layers of features from tiny images. Technical report, 2009.

- [24] Y. Lecun, L. Bottou, Y. Bengio, and P. Haffner. Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11):2278–2324, 1998.

- [25] Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. In *Proceedings of the 40th International Conference on Machine Learning*, pages 19274–19286, 2023.

- [26] C. T. Li and V. Anantharam. A unified framework for one-shot achievability via the poisson matching lemma. In *2019 IEEE International Symposium on Information Theory*, pages 942–946, 2019.

- [27] C. T. Li and A. El Gamal. Strong functional representation lemma and applications to coding theorems. *IEEE Transactions on Information Theory*, 64(11):6967–6978, 2018.

- [28] Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE: speculative sampling requires rethinking feature uncertainty. In *Proceedings of the 41st International Conference on Machine Learning*, pages 28935–28948, 2024.

- [29] Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, 2024.

- [30] C.-Y. Lin. ROUGE: a package for automatic evaluation of summaries”. In *Text Summarization Branches Out*, pages 74–81, 2004.

- [31] T. Liu, Y. Li, Q. Lv, K. Liu, J. Zhu, W. Hu, and X. Sun. PEARL: parallel speculative decoding with adaptive draft length. In *13th International Conference on Learning Representations*, 2025.

- [32] X. Liu, L. Hu, P. Bailis, A. Cheung, Z. Deng, I. Stoica, and H. Zhang. Online speculative decoding. In *Proceedings of the 41st International Conference on Machine Learning*, pages 31131–31146, 2024.

- [33] M. Manasse, F. McSherry, and K. Talwar. Consistent weighted sampling. Technical Report MSR-TR-2010-73, Microsoft Research, 2010.

- [34] X. Miao, G. Oliaro, Z. Zhang, X. Cheng, Z. Wang, Z. Zhang, R. Y. Y. Wong, A. Zhu, L. Yang, X. Shi, C. Shi, Z. Chen, D. Arfeen, R. Abhyankar, and Z. Jia. Specinfer: accelerating large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems*, pages 932–949, 2024.

- [35] N. Mital, E. Özyilkan, A. Garjani, and D. Gündüz. Neural distributed image compression using common information. In *2022 Data Compression Conference*, pages 182–191, 2022.

- [36] B. Phan, A. Khisti, and C. Louizos. Importance matching lemma for lossy compression with side information. In *Proceedings of the 27th International Conference on Artificial Intelligence and Statistics*, pages 1387–1395, 2024.

- [37] S. Roch. *Modern discrete probability: an essential toolkit*. Cambridge University Press, 2024.

- [38] Z. Sun, A. T. Suresh, J. H. Ro, A. Beirami, H. Jain, and F. Yu. SpecTr: fast speculative decoding via optimal transport. In *Advances in Neural Information Processing Systems*, volume 36, pages 30222–30242, 2023.

- [39] L. Theis and N. Y. Ahmed. Algorithms for the communication of samples. In *Proceedings of the 39th International Conference on Machine Learning*, pages 21308–21328, 2022.

- [40] H. Thorisson. *Coupling, stationarity, and regeneration*. Springer, 2000.

- [41] R. Timo, T. Chan, and A. Grant. Rate distortion with side-information at many decoders. *IEEE Transactions on Information Theory*, 57(8):5240–5257, 2011.

- [42] R. Viswanathan and P. K. Varshney. Distributed detection with multiple sensors: part I — fundamentals. *Proceedings of the IEEE*, 85(1):54–63, 1997. doi: 10.1109/5.554208.

- [43] J. Whang, A. Nagle, A. Acharya, H. Kim, and A. G. Dimakis. Neural distributed source coding. *IEEE Journal on Selected Areas in Information Theory*, 5:493–508, 2024.

- [44] T. Wolf, L. Debut, V. Sanh, J. Chaumond, C. Delangue, A. Moi, P. Cistac, T. Rault, R. Louf, M. Funtowicz, J. Davison, S. Shleifer, P. von Platen, C. Ma, Y. Jernite, J. Plu, C. Xu, T. L. Scao, S. Gugger, M. Drame, Q. Lhoest, and A. M. Rush. Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pages 38–45, 2020.

- [45] A. D. Wyner and J. Ziv. The rate-distortion function for source coding with side information at the decoder. *IEEE Transactions on Information Theory*, 22(1):1–10, 1976.

- [46] H. Xia, Z. Yang, Q. Dong, P. Wang, Y. Li, T. Ge, T. Liu, W. Li, and Z. Sui. Unlocking efficiency in large language model inference: a comprehensive survey of speculative decoding. In *Findings of the Association for Computational Linguistics*, pages 7655–7671, 2024.

- [47] A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Li, D. Liu, F. Huang, H. Wei, H. Lin, J. Yang, J. Tu, J. Zhang, J. Yang, J. Yang, J. Zhou, J. Lin, K. Dang, K. Lu, K. Bao, K. Yang, L. Yu, M. Li, M. Xue, P. Zhang, Q. Zhu, R. Men, R. Lin, T. Li, T. Tang, T. Xia, X. Ren, X. Ren, Y. Fan, Y. Su, Y. Zhang, Y. Wan, Y. Liu, Z. Cui, Z. Zhang, and Z. Qiu. Qwen 2.5 technical report, 2025. URL https://arxiv.org/abs/2412.15115.

- [48] W. Yuan, J. Yu, S. Jiang, K. Padthe, Y. Li, D. Wang, I. Kulikov, K. Cho, Y. Tian, J. E. Weston, and X. Li. NaturalReasoning: reasoning in the wild with 2.8M challenging questions, 2025. URL https://arxiv.org/abs/2502.13124.

- [49] Y. Zhou, K. Lyu, A. S. Rawat, A. K. Menon, A. Rostamizadeh, S. Kumar, J.-F. Kagy, and R. Agarwal. DistillSpec: improving speculative decoding via knowledge distillation. In *12th International Conference on Learning Representations*, 2024.

## Appendices

## A Proofs

In this section we prove the results in the main paper. For clarity, each theorem is restated and then a proof is given.

### A.1 Proof of proposition 1

**Proposition 1.** *The GLS procedure, as described in section 3, generates samples such that:*

1. $\Pr[X^{(k)} = j] = p_j$ for all $k \in \{1, \ldots, K\}$ and $j \in \{1, \ldots, N\}$.

2. $\Pr[Y = j] = q_j$ for all $j \in \{1, \ldots, N\}$.

*Proof.* Since the $S_i^{(k)}$'s are i.i.d., the $X^{(k)}$'s will be also and it therefore suffices to check the distribution of $X^{(1)}$. Note that

$$X^{(1)} = j \implies \frac{S_j^{(1)}}{p_j} \le \frac{S_i^{(1)}}{p_i}\ \forall i \neq j \implies S_j^{(1)} \le \min_{i \neq j}\frac{S_i^{(1)}}{p_i/p_j}.$$

The left-hand side is an exponential random variable with parameter $\lambda = 1$, and the right-hand side is an independent exponential random variable with parameter $\lambda = \sum_{i \neq j} p_i/p_j$. So,

$$\Pr[X^{(1)} = j] = \frac{1}{1 + \sum_{i \neq j} p_i/p_j} = p_j$$

as required. Next, we look at the distribution of $Y$. Define $S_j^* = \min_{1 \le k \le K} S_j^{(k)}$. Then,

$$Y = j \implies \frac{S_j^*}{q_j} \le \frac{S_i^*}{q_i}\ \forall i \neq j \implies S_j^* \le \min_{i \neq j}\frac{S_i^*}{q_i/q_j}.$$

On the left-hand side, $S_j^*$ is an exponential random variable with parameter $\lambda = K$, while the right-hand side is an independent exponential random variable with parameter $\lambda = K\sum_{i \neq j} q_i/q_j$. Finally,

$$\Pr[Y = j] = \frac{K}{K + K\sum_{i \neq j} q_i/q_j} = q_j.$$

### A.2 Proof of theorem 1

**Theorem 1** (List matching lemma). *The matching probability is bounded below as*

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\}] \ge \sum_{j=1}^{N} \frac{K}{\sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (K - 1)q_i/q_j]}. \qquad (3)$$

*Furthermore, conditioned on $Y = j$, we have*

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j] \ge \left(1 + \frac{q_j}{K p_j}\right)^{-1}. \qquad (4)$$

Figure 5: Distributions used in the proof of theorem 1 in the case of $K = 2$ and $N = 2$.

*Proof.* To analyze the matching probability, we conceptualize the scheme slightly differently as follows. Instead of taking the minimum over $1 \le k \le K$ to obtain $\{S_i^*\}_{i=1}^N$ like in the proof of proposition 1, we form a flattened sequence of the $S_i^{(k)}$'s by defining

$$\{T_i\}_{i=1}^{NK} = \{S_1^{(1)}, \ldots, S_N^{(1)}, S_1^{(2)}, \ldots, S_N^{(2)}, \ldots, S_1^{(K)}, \ldots, S_N^{(K)}\}.$$

We also introduce an augmented target distribution $\tilde{q}_{\tilde{Y}}$ on the extended alphabet $\tilde{\Omega} = \{1, \ldots, KN\}$ defined by the probabilities

$$(\tilde{q}_1, \ldots, \tilde{q}_{KN}) = \left(\frac{q_1}{K}, \ldots, \frac{q_N}{K}, \ldots, \frac{q_1}{K}, \ldots, \frac{q_N}{K}\right) \qquad (6)$$

and corresponding output Y<sup>˜</sup>. The setup is visualized in figure 5 for the simplest case of $N = 2$ and $K = 2$. There, $Y = 1$ for example corresponds to either Y<sup>˜</sup> = 1 or Y<sup>˜</sup> = 3. In general,

$$Y = j \iff \tilde{Y} = j + (k - 1)N \text{ for some } k \in \{1, \ldots, K\}.$$

By symmetry of the construction,

$$\begin{aligned}
\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\}] &= \sum_{j=1}^{N} \Pr[Y = j, j \in \{X^{(1)}, \ldots, X^{(K)}\}] \\
&= \sum_{j=1}^{N} K \Pr[\tilde{Y} = j, j \in \{X^{(1)}, \ldots, X^{(K)}\}] \\
&\ge \sum_{j=1}^{N} K \Pr[\tilde{Y} = j, X^{(1)} = j].
\end{aligned} \qquad (7)$$

Since the analysis will be the same for any $j$, we now focus on finding the probability of the event $\tilde{Y} = 1$ and $X^{(1)} = 1$

$$\begin{aligned}
&\tilde{Y} = 1 \text{ and } X^{(1)} = 1 \implies \frac{T_1}{\tilde{q}_1} \le \min_{2 \le i \le KN}\frac{T_i}{\tilde{q}_i} \quad \text{and} \quad \frac{T_1}{p_1} \le \min_{2 \le i \le N}\frac{T_i}{p_i} \\
&\implies T_1 \le \min\left\{\frac{T_2}{\max\{\tilde{q}_2/\tilde{q}_1, p_2/p_1\}}, \ldots, \frac{T_N}{\max\{\tilde{q}_N/\tilde{q}_1, p_N/p_1\}}, \frac{T_{N+1}}{\tilde{q}_{N+1}/\tilde{q}_1}, \ldots, \frac{T_{KN}}{\tilde{q}_{KN}/\tilde{q}_1}\right\}.
\end{aligned}$$

The right-hand side is an exponential random variable independent of the left-hand side. If its parameter is $\lambda$ then, taking into account the definition of the $\tilde{q}_i$'s, we have

$$1 + \lambda = \sum_{i=1}^{N} \max\left\{\frac{q_i}{q_1}, \frac{p_i}{p_1}\right\} + \sum_{k=2}^{K}\sum_{i=1}^{N}\frac{q_i}{q_1} = \sum_{i=1}^{N}\left[\max\left\{\frac{q_i}{q_1}, \frac{p_i}{p_1}\right\} + (K - 1)\frac{q_i}{q_1}\right].$$

Therefore, by the properties of independent exponential random variables,

$$\Pr[\tilde{Y} = 1, X^{(1)} = 1] = \frac{1}{\sum_{i=1}^{N}[\max\{q_i/q_1, p_i/p_1\} + (K - 1)q_i/q_1]}. \qquad (8)$$

Combining with (7) establishes the bound in (3). We now turn our attention to (4) and find

$$\Pr[Y = j, Y \in \{X^{(1)}, \ldots, X^{(K)}\}] = \Pr[Y = j, j \in \{X^{(1)}, \ldots, X^{(K)}\}] \ge K \Pr[\tilde{Y} = j, X^{(1)} = j] \qquad (9)$$

by the same symmetry argument used to show (7). Since our choice of $j = 1$ in establishing (8) was arbitrary, we can apply that result for each $j$ to get

$$\Pr[Y = j, Y \in \{X^{(1)}, \ldots, X^{(K)}\}] \ge \frac{K}{\sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (K - 1)q_i/q_j]}.$$

Finally,

$$\begin{aligned}
\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j] &= \Pr[Y = j, Y \in \{a^{(1)}, \ldots, a^{(K)}\}]/\Pr[Y = j] \\
&\ge \frac{K}{q_j \sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (K - 1)q_i/q_j]} \\
&= \frac{K}{K + q_j \sum_{i=1}^{N}\max\{0, p_i/p_j - q_i/q_j\}} \\
&\ge \frac{K}{K + q_j/p_j} = \left(1 + \frac{q_j}{K p_j}\right)^{-1}
\end{aligned}$$

As an aside, we can now easily find a related relaxed version of (3) by means of the relationship

$$\begin{aligned}
\Pr[Y \in \{X^{(1)}, \ldots, X^{(2)}\}] &= \sum_{j=1}^{N} \Pr[Y = j] \Pr[Y \in \{X^{(1)}, \ldots, X^{(2)}\} \mid Y = j] \\
&\ge \sum_{j=1}^{N} q_j \left(1 + \frac{q_j}{K p_j}\right)^{-1}
\end{aligned}$$

since $\Pr[Y = j] = q_j$ by proposition 1.

### A.3 Extension of proposition 1 to non-identically distributed proposals

We briefly consider the case where the proposals are drawn independently from $K$ different distributions. Let these distributions be $p_X^{(1)}, \ldots, p_X^{(K)}$ and define $p_i^{(K)} := p_X^{(K)}(i)$ for convenience. In this setting, $X^{(k)}$ is sampled from the corresponding $p_X^{(k)}$, but the sampling procedure and the common randomness are otherwise identical to the setup in proposition 1. We then have the following extension of that result.

**Proposition 5.** *The procedure described above generates samples such that:*

1. $\Pr[X^{(k)} = j] = p_j^{(k)}$ for all $k \in \{1, \ldots, K\}$ and $j \in \{1, \ldots, N\}$.

2. $\Pr[Y = j] = q_j$ for all $j \in \{1, \ldots, N\}$.

*Proof.* The proof is very similar to that of proposition 1. We start by checking the distribution of any X<sup>(k)</sup> for $1 ≤ k ≤ K$. Note that

$$X^{(k)} = j \implies \frac{S_j^{(k)}}{p_j^{(k)}} \le \frac{S_i^{(k)}}{p_i^{(k)}}\ \forall i \neq j \implies S_j^{(k)} \le \min_{i \neq j}\frac{S_i^{(k)}}{p_i^{(k)}/p_j^{(k)}}.$$

The left-hand side is an exponential random variable with parameter $λ = 1$, and the right-hand side is an independent exponential random variable with parameter λ = ∑${}_{i ≠ j}$ $p_{i}$<sup>(k)</sup>/$p_{j}$<sup>(k)</sup>. So,

$$\Pr[X^{(k)} = j] = \frac{1}{1 + \sum_{i \neq j} p_i^{(k)}/p_j^{(k)}} = p_j^{(k)}$$

as required. Next, note that the selection procedure for $Y$ does not involve the $p_i^{(k)}$'s at all. Because the introduction of these probabilities is the only deviation from the setting of proposition 1, the correctness of $Y$'s distribution follows immediately from that result.

### A.4 Proof of proposition 3

**Proposition 3.** *For any given $\tau$ and for all $1 \le j \le \tau$, the output of algorithm 2 satisfies $\Pr[Y_{1:j} = y_{1:j}] = M_b(y_{1:j} \mid \mathbf{c})$ . Also, algorithm 2 is conditionally drafter invariant in the sense of definition 1.*

*Proof.* We start by proving the first part of the proposition, which establishes sequence-level correctness. For convenience and to connect the setup more easily to GLS, we first abstract the details of Gumbel-max sampling by defining sets of independent random variables $\{\{S_i^{(j,k)}\}_{i=1}^N\}_{k=1}^K$ for all $1 \le j \le L$, where $S_i^{(j,k)} = -\ln U_i^{(j,k)}$. We then have that each $S_i^{(j,k)} \sim \mathrm{Exp}(1)$. Further let $S_{j-1}$ be the set of viable candidate drafts immediately before sampling $Y_j$, which allows us to keep track of changes to $S$ in algorithm 2 during the proof. When the maximum draft length is $L$, we have $\tau \in \{1, \ldots, L + 1\}$ due to the possibility of selecting an extra token if the full draft sequence is accepted. For any $\tau$, we need to verify the distribution of $Y_1, \ldots, Y_\tau$, which we do by induction. First, consider $Y_1$. Before the first step, $S_0 = \{1, \ldots, K\}$, so algorithm 2 makes the selection

$$Y_1 = \arg\min_{1 \le i \le N} \min_{1 \le k \le K} \frac{S_i^{(1,k)}}{q_i^{(1,k)}} = \arg\min_{1 \le i \le N} \min_{1 \le k \le K} \frac{S_i^{(1,k)}}{M_b(i \mid \mathbf{c})}.$$

The second equality follows because the algorithm assigns $q_i^{(1,k)} = M_b(i ∣ \mathbf{c})$ for all $k$. Then, $\Pr[Y_1 = y_1] = M_b(y_1 ∣ \mathbf{c})$ for all $y_1 ∈ Ω$, by proposition 1. Next, the rejection loop keeps only the drafts $k$ satisfying $X_{1}$<sup>(k)</sup> = $Y_{1}$. Hence, $X_{1}$<sup>(k)</sup> = $Y_{1}$ for any $k ∈ S_1$.

Next we look at the distribution of $Y_2$. Here, we get

$$Y_2 = \arg\min_{1 \le i \le N} \min_{k \in S_1} \frac{S_i^{(2,k)}}{q_i^{(2,k)}} = \arg\min_{1 \le i \le N} \min_{k \in S_1} \frac{S_i^{(2,k)}}{M_b(i \mid X_1^{(k)}, \mathbf{c})}.$$

However, from the previous step we know that $X_{1}$<sup>(k)</sup> = $Y_{1}$ for any $k ∈ S_1$. Therefore, $\Pr[Y_2 = y_2 ∣ Y_1 = y_1] = M_b(y_2 ∣ y_1, \mathbf{c})$ by proposition 1 and consequently

$$\Pr[Y_{1:2} = y_{1:2}] = M_b(y_2 \mid y_1, \mathbf{c})M_b(y_1 \mid \mathbf{c}) = M_b(y_{1:2} \mid \mathbf{c}).$$

Moreover, if $L > 1$, the subsequent rejection stage removes from the set of viable candidates any draft not satisfying $X_2^{(k)} = Y_2$, and so $S_2 = \{k \mid X_1^{(k)} = Y_1, X_2^{(k)} = Y_2\} = \{k \mid X_{1:2}^{(k)} = Y_{1:2}\}$. In general, assume that $\Pr[Y_{1:j} = y_{1:j}] = M_b(y_{1:j} \mid \mathbf{c})$ and $X_{1:j}^{(k)} = Y_{1:j}$ for all $k \in S_j$, for some $1 \le j < \tau$. Implicitly, $j < L + 1$, otherwise the generation would have already been completed. The next token is selected according to

$$\begin{aligned}
Y_{j+1} &= \arg\min_{1 \le i \le N} \min_{k \in S_j} \frac{S_i^{(j+1,k)}}{q_i^{(j+1,k)}} \\
&= \arg\min_{1 \le i \le N} \min_{k \in S_j} \frac{S_i^{(j+1,k)}}{M_b(i \mid X_{1:j}^{(k)}, \mathbf{c})} \\
&= \arg\min_{1 \le i \le N} \min_{k \in S_j} \frac{S_i^{(j+1,k)}}{M_b(i \mid Y_{1:j}, \mathbf{c})}
\end{aligned}$$

and hence, $\Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}] = M_b(y_{j+1} \mid y_{1:j}, \mathbf{c})$. Also,

$$\Pr[Y_{1:(j+1)} = y_{1:(j+1)}] = M_b(y_{j+1} \mid y_{1:j}, \mathbf{c})M_b(y_{1:j} \mid \mathbf{c}) = M_b(y_{1:(j+1)} \mid \mathbf{c}).$$

If $j < L$, the rejection step enures that

$$S_{j+1} = S_j \cap \{k \mid X_{j+1}^{(k)} = Y_{j+1}\} = \{k \mid X_{1:j}^{(k)} = Y_{1:j}\} \cap \{k \mid X_{j+1}^{(k)} = Y_{j+1}\} = \{k \mid X_{1:j}^{(k)} = Y_{1:j}\}.$$

On the other had, if $j = L$, the entire sequence up to $\tau$ is now complete because $\tau \le L + 1$, and there are no more sampling or rejection steps. This concludes the inductive step which, along with the case for $j = 1$, makes up the proof for any $1 \le j \le \tau$.

We next prove our claim of conditional drafter invariance. The randomness is encapsulated by $R = \{\{S_i^{(j,k)}\}_{i=1}^N\}_{k=1}^K$. Above, as an intermediate step to proving sequence-level correctness, we showed by induction that for any $0 \le j < \tau$, any $k$ in $S_j$ satisfies $X_{1:j}^{(k)} = Y_{1:j}$. Then, looking at the selection of $Y_{j+1}$, we have

$$\begin{aligned}
Y_{j+1} &= \arg\min_{1 \le i \le N} \min_{k \in S_j} \frac{S_i^{(j+1,k)}}{q_i^{(j+1,k)}} \\
&= \arg\min_{1 \le i \le N} \min_{k \in S_j} \frac{S_i^{(j+1,k)}}{M_b(i \mid X_{1:j}^{(k)}, \mathbf{c})} \\
&= \arg\min_{1 \le i \le N} \min_{k \in S_j} \frac{S_i^{(j+1,k)}}{M_b(i \mid Y_{1:j}, \mathbf{c})}
\end{aligned}$$

as seen previously. From this, given $R$, $\mathbf{c}$ and $Y_{1:j}$, $Y_{j+1}$ only depends on the draft sequences through $S_j$. Starting from $Y_1$, we see that since $S_0 = \{1, \ldots, K\}$,

$$Y_1 = \arg\min_{1 \le i \le N} \min_{1 \le k \le K} \frac{S_i^{(1,k)}}{M_b(i \mid \mathbf{c})}.$$

As the draft tokens do not play any role in this expression, we get

$$\Pr[Y_1 = y_1 \mid R, \mathbf{c}, \{X_{1:L}^{(k)}\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] = \Pr[Y_1 = y_1 \mid R, \mathbf{c}]$$

which proves drafter invariance for $Y_1$. Note that we have written $\{X_{1:L}^{(k)}\}_{k=1}^K$ instead of $X_{1:L}^{(1)}, \ldots, X_{1:L}^{(K)}$ to simplify the notation somewhat. Now $Y_2$ is chosen according to

$$Y_2 = \arg\min_{1 \le i \le N} \min_{k \in S_1} \frac{S_i^{(2,k)}}{q_i^{(2,k)}} = \arg\min_{1 \le i \le N} \min_{k \in S_1} \frac{S_i^{(2,k)}}{M_b(i \mid X_1^{(k)}, \mathbf{c})}.$$

Explicitly, $S_1 = \{k ∣ X_1^{(k)} = Y_1\}$. Hence, the choice of $Y_2$ depends only on the values of the draft tokens $\{X_{1:L}^{(k)}\}_{k=1}^K$ and not on the language models used to generate them. We can then write

$$\begin{aligned}
&\Pr[Y_2 = y_2 \mid Y_1 = y_1, R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_2 = y_2 \mid Y_1 = y_1, R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K]
\end{aligned}$$

for any choice of $M_s^{(1)}, \ldots, M_s^{(K)}$ and $\tilde{M}_s^{(1)}, \ldots, \tilde{M}_s^{(K)}$. Also,

$$\begin{aligned}
&\Pr[Y_{1:2} = y_{1:2} \mid R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_2 = y_2 \mid Y_1 = y_1, R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\qquad \times \Pr[Y_1 = y_1 \mid R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_2 = y_2 \mid Y_1 = y_1, R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\qquad \times \Pr[Y_1 = y_1 \mid R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{1:2} = y_{1:2} \mid R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K]
\end{aligned}$$

Therefore, conditional drafter invariance is satisfied for $Y_{1:2}$. To extend the general case and thus complete the proof, we assume that $Y_{1:j}$ satisfies conditional drafter invariance, where $1 \le j < \tau$. That is,

$$\begin{aligned}
&\Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K]
\end{aligned}$$

for any choice of $M_{s}$<sup>(1)</sup>, …, $M_{s}$<sup>(K)</sup> and M<sup>˜</sup>${}_{s}$<sup>(1)</sup>, …, M<sup>˜</sup>${}_{s}$<sup>(K)</sup>. Since

$$Y_{j+1} = \arg\min_{1 \le i \le N} \min_{k \in S_j} \frac{S_i^{(j+1,k)}}{M_b(i \mid Y_{1:j}, \mathbf{c})}$$

and $S_j = \{k \mid X_{1:j}^{(k)} = Y_{1:j}\}$, we again see that $Y_{j+1}$ only depends on the values of the draft tokens $\{X_{1:L}^{(k)}\}_{k=1}^K$ and not on the underlying probability model. Therefore,

$$\begin{aligned}
&\Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}, R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}, R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K]
\end{aligned}$$

By the induction hypothesis,

$$\begin{aligned}
&\Pr[Y_{1:(j+1)} = y_{1:(j+1)} \mid R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}, R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\qquad \times \Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}, R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\qquad \times \Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{1:(j+1)} = y_{1:(j+1)} \mid R, \mathbf{c}, \{X_{1:L}(\tilde{M}_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K]
\end{aligned}$$

Since we have already shown that conditional drafter invariance holds for $Y_1$, it then holds for all sequences $Y_{1:j}$, where $1 \le j \le \tau$.

### A.5 Proof of theorem 2

**Theorem 2** (Conditional LML). *Using the strategy above, the error probability satisfies*

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j, A = a, Z_1^K = z_1^K] \ge \sum_{k=1}^{K} \left(K + \frac{q_j(a)}{p_j(z_k)}\right)^{-1}.$$

*Proof.* We begin by following a similar approach to the proof of theorem 1, but we condition on $A$ and the $Z_k$'s where necessary. Following the setup introduced in appendix A.2, we define

$$\{T_i\}_{i=1}^{KN} = \{S_1^{(1)}, \ldots, S_N^{(1)}, S_1^{(2)}, \ldots, S_N^{(2)}, \ldots, S_1^{(K)}, \ldots, S_N^{(K)}\}$$

and this time use a conditional augmented target distribution $\tilde{q}_{\tilde{Y}|A}$ on $\tilde{\Omega} = \{1, \ldots, KN\}$ with output $\tilde{Y}$. Given $A = a$, this distribution is defined by the probabilities

$$(\tilde{q}_1(a), \ldots, \tilde{q}_{KN}(a)) = \left(\frac{q_1(a)}{K}, \ldots, \frac{q_N(a)}{K}, \ldots, \frac{q_1(a)}{K}, \ldots, \frac{q_N(a)}{K}\right).$$

With this setup, we find

$$\begin{aligned}
&\Pr[Y = j, j \in \{X^{(1)}, \ldots, X^{(K)}\} \mid A = a, Z_1^K = z_1^K] \\
&\quad = \sum_{k=1}^{K} \Pr[\tilde{Y} = j + (k - 1)N, j \in \{X^{(1)}, \ldots, X^{(K)}\} \mid A = a, Z_1^K = z_1^K] \\
&\quad \ge \sum_{k=1}^{K} \Pr[\tilde{Y} = j + (k - 1)N, X^{(k)} = j \mid A = a, Z_1^K = z_1^K].
\end{aligned} \qquad (10)$$

As before, the analysis proceeds in the same manner regardless of the values of $j$ and $k$. For simplicity, we therefore consider the probability

$$\begin{aligned}
&\Pr[\tilde{Y} = 1, X^{(1)} = 1 \mid A = a, Z_1^K = z_1^K] \\
&\quad = \Pr[X^{(1)} = 1 \mid \tilde{Y} = 1, A = a, Z_1^K = z_1^K] \Pr[\tilde{Y} = 1 \mid A = a, Z_1^K = z_1^K].
\end{aligned} \qquad (11)$$

We start by computing

$$\begin{aligned}
&\Pr[X^{(1)} = 1 \mid \tilde{Y} = 1, A = a, Z_1^K = z_1^K] \\
&\quad = \Pr\left[\frac{T_1}{p_1(z_1)} \le \min_{2 \le i \le N}\frac{T_i}{p_i(z_1)} \;\middle|\; \tilde{Y} = 1, A = a, Z_1^K = z_1^K\right] \\
&\quad = \Pr\left[\frac{T_1}{p_1(z_1)} \le \min_{2 \le i \le N}\frac{T_i}{p_i(z_1)} \;\middle|\; \tilde{Y} = 1, A = a\right].
\end{aligned} \qquad (12)$$

To get the second equality above, we note that by construction $\{T_i\}_{i=1}^{KN} \to (Y, A) \to Z_1^K$ forms a Markov chain, as noted in section 5.2. Since $Y$ is a deterministic function of $\tilde{Y}$, $\{T_i\}_{i=1}^{KN} \to (\tilde{Y}, A) \to Z_1^K$ is also a Markov chain and hence the $T_i$'s are conditionally independent of $Z_1^K$ given $\tilde{Y}$ and $A$. We can now leverage a similar analysis to that in appendix A.2 to compute the required probability by first noting that

$$\begin{aligned}
&\Pr\left[\frac{T_1}{p_1(z_1)} \le \min_{2 \le i \le N}\frac{T_i}{p_i(z_1)} \;\middle|\; \tilde{Y} = 1, A = a\right] \\
&\quad = \Pr\left[\frac{T_1}{p_1(z_1)} \le \min_{2 \le i \le N}\frac{T_i}{p_i(z_1)}, \tilde{Y} = 1 \;\middle|\; A = a\right] / \Pr[\tilde{Y} = 1 \mid A = a].
\end{aligned} \qquad (13)$$

Now, conditioned on $A = a$,

$$\begin{aligned}
&\frac{T_1}{p_1(z_1)} \le \min_{2 \le i \le N}\frac{T_i}{p_i(z_1)} \text{ and } \tilde{Y} = 1 \\
&\implies \frac{T_1}{p_1(z_1)} \le \min_{2 \le i \le N}\frac{T_i}{p_i(z_1)} \text{ and } \frac{T_1}{\tilde{q}_1(a)} \le \min_{2 \le i \le KN}\frac{T_i}{\tilde{q}_i(a)} \\
&\implies T_1 \le \min\left\{\frac{T_2}{\max\{\tilde{q}_2(a)/\tilde{q}_1(a), p_2(z_1)/p_1(z_1)\}}, \ldots, \frac{T_N}{\max\{\tilde{q}_N(a)/\tilde{q}_1(a), p_N(z_1)/p_1(z_1)\}}, \frac{T_{N+1}}{\tilde{q}_{N+1}(a)/\tilde{q}_1(a)}, \ldots, \frac{T_{KN}}{\tilde{q}_{KN}(a)/\tilde{q}_1(a)}\right\}.
\end{aligned}$$

We now note that the $T_i$'s are generated independently of the source $A$, and therefore remain i.i.d. Exp(1) random variables after conditioning on $A = a$. We can then follow our earlier approach leveraging the properties of independent exponential random variables to see that the right-hand side is an exponential random variable and is independent of the left-hand side. Let its parameter be $\lambda$. Then, using the definition of the $\tilde{q}_i(a)$'s to simplify the result, we have

$$1 + \lambda = \sum_{i=1}^{N} \max\left\{\frac{q_i(a)}{q_1(a)}, \frac{p_i(z_1)}{p_1(z_1)}\right\} + \sum_{k=2}^{K}\sum_{i=1}^{N}\frac{q_i(a)}{q_1(a)} = \sum_{i=1}^{N}\left[\max\left\{\frac{q_i(a)}{q_1(a)}, \frac{p_i(z_1)}{p_1(z_1)}\right\} + (K - 1)\frac{q_i(a)}{q_1(a)}\right].$$

As before, we then get

$$\Pr\left[\frac{T_1}{p_1(z_1)} \le \min_{2 \le i \le N}\frac{T_i}{p_i(z_1)}, \tilde{Y} = 1 \;\middle|\; A = a\right] = \frac{1}{\sum_{i=1}^{N}[\max\{q_i(a)/q_1(a), p_i(z_1)/p_1(z_1)\} + (K - 1)q_i(a)/q_1(a)]}. \qquad (14)$$

Putting together (11)–(14) gives

$$\begin{aligned}
&\Pr[\tilde{Y} = 1, X^{(1)} = 1 \mid A = a, Z_1^K = z_1^K] \\
&\quad = \frac{\Pr[\tilde{Y} = 1 \mid A = a, Z_1^K = z_1^K]/\Pr[\tilde{Y} = 1 \mid A = a]}{\sum_{i=1}^{N}[\max\{q_i(a)/q_1(a), p_i(z_1)/p_1(z_1)\} + (K - 1)q_i(a)/q_1(a)]} \\
&\quad = \frac{q_1(a)\Pr[\tilde{Y} = 1 \mid A = a, Z_1^K = z_1^K]/\Pr[\tilde{Y} = 1 \mid A = a]}{K + q_1(a)\sum_{i=1}^{N}\max\{0, p_i(z_1)/p_1(z_1) - q_i(a)/q_1(a)\}} \\
&\quad \ge \frac{q_1(a)}{K + q_1(a)/p_1(z_1)}\frac{\Pr[\tilde{Y} = 1 \mid A = a, Z_1^K = z_1^K]}{\Pr[\tilde{Y} = 1 \mid A = a]} \\
&\quad = q_1(a)\left(K + \frac{q_1(a)}{p_1(z_1)}\right)^{-1}\frac{\Pr[\tilde{Y} = 1 \mid A = a, Z_1^K = z_1^K]}{\Pr[\tilde{Y} = 1 \mid A = a]}.
\end{aligned}$$

We next note that, given $A = a$, the selection procedure for $Y$ is

$$Y = \arg\min_{1 \le i \le N} \min_{1 \le k \le K} \frac{S_i^{(k)}}{q_i(a)}$$

and the $S_{i}$<sup>(k)</sup>'s are i.i.d. Exp(1) random variables independent of $A$. As a result, the distribution guarantee of proposition 1 still holds for $Y$ such that $Y$ is sampled exactly from $q_{Y|A}$ and $\Pr[Y = 1 ∣ A = a] = q_1(a)$. Then,

$$\Pr[\tilde{Y} = 1 \mid A = a] = q_1(a)/K \qquad (15)$$

by symmetry and so

$$\Pr[\tilde{Y} = 1, X^{(1)} = 1 \mid A = a, Z_1^K = z_1^K] = \left(1 + \frac{q_1(a)}{K p_1(z_1)}\right)^{-1}\Pr[\tilde{Y} = 1 \mid A = a, Z_1^K = z_1^K]$$

or, generalizing to any $j$ and $k$,

$$\Pr[\tilde{Y} = j + (k - 1)N, X^{(k)} = j \mid A = a, Z_1^K = z_1^K] = \left(1 + \frac{q_j(a)}{K p_j(z_k)}\right)^{-1}\Pr[\tilde{Y} = j + (k - 1)N \mid A = a, Z_1^K = z_1^K].$$

Going back to (10), we see that

$$\begin{aligned}
&\Pr[Y = j, j \in \{X^{(1)}, \ldots, X^{(K)}\} \mid A = a, Z_1^K = z_1^K] \\
&\quad \ge \sum_{k=1}^{K}\left(1 + \frac{q_j(a)}{K p_j(z_k)}\right)^{-1}\Pr[\tilde{Y} = j + (k - 1)N \mid A = a, Z_1^K = z_1^K].
\end{aligned}$$

Then, going from the joint to the conditional probability,

$$\begin{aligned}
&\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j, A = a, Z_1^K = z_1^K] \\
&\quad = \frac{\Pr[Y = j, j \in \{X^{(1)}, \ldots, X^{(K)}\} \mid A = a, Z_1^K = z_1^K]}{\Pr[Y = j \mid A = a, Z_1^K = z_1^K]} \\
&\quad \ge \frac{\sum_{k=1}^{K}\left(1 + \frac{q_j(a)}{K p_j(z_k)}\right)^{-1}\Pr[\tilde{Y} = j + (k - 1)N \mid A = a, Z_1^K = z_1^K]}{\Pr[Y = j \mid A = a, Z_1^K = z_1^K]}.
\end{aligned} \qquad (16)$$

We now claim that

$$\Pr[\tilde{Y} = j + (k - 1)N \mid A = a, Z_1^K = z_1^K] = \Pr[Y = j \mid A = a, Z_1^K = z_1^K]/K. \qquad (17)$$

Without loss of generality, assume $j = 1$ and $k = 1$. Applying Bayes' rule, we see that

$$\Pr[\tilde{Y} = 1 \mid A = a, Z_1^K = z_1^K] = \frac{\Pr[Z_1^K = z_1^K \mid \tilde{Y} = 1, A = a]\Pr[\tilde{Y} = 1 \mid A = a]}{\Pr[Z_1^K = z_1^K \mid A = a]}.$$

As seen earlier in (15), Pr[Y<sup>˜</sup> = 1 ∣ A = a] = Pr[Y = 1 ∣ A = a]/K by symmetry. Furthermore, since $Y$ is a deterministic function of Y<sup>˜</sup> and Y<sup>˜</sup> → (Y, A) → $Z_{1}$<sup>K</sup> forms a Markov chain,

$$\begin{aligned}
\Pr[Z_1^K = z_1^K \mid \tilde{Y} = 1, A = a] &= \Pr[Z_1^K = z_1^K \mid Y = 1, \tilde{Y} = 1, A = a] \\
&= \Pr[Z_1^K = z_1^K \mid Y = 1, A = a]
\end{aligned}$$

and so

$$\begin{aligned}
\Pr[\tilde{Y} = 1 \mid A = a, Z_1^K = z_1^K] &= \frac{\Pr[Z_1^K = z_1^K \mid Y = 1, A = a]\Pr[Y = 1 \mid A = a]/K}{\Pr[Z_1^K = z_1^K \mid A = a]} \\
&= \Pr[Y = 1 \mid A = a, Z_1^K = z_1^K]/K.
\end{aligned}$$

Since the same argument works for arbitrary $j$ and $k$, we have shown (17). Finally, substituting back into (16) gives

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j, A = a, Z_1^K = z_1^K] \ge \sum_{k=1}^{K}\left(K + \frac{q_j(a)}{p_j(z_k)}\right)^{-1}$$

### A.6 Proof of proposition 4

**Proposition 4.** *For the coding scheme in section 5.1, the error probability is bounded above as*

$$\Pr[Y \notin \{X^{(1)}, \ldots, X^{(K)}\}] \le 1 - \mathbb{E}_{A,W,T}\left[\left(1 + \frac{2^{i(W;A|T)}}{K L_{\max}}\right)^{-1}\right] \qquad (5)$$

*where $i_{W,A|T}(w; a \mid t) = \log(p_{W|A}(w \mid a)/p_{W|T}(w \mid t))$ is the conditional information density.*

*Proof.* To obtain the desired result, it is first necessary to identify the target distributions used at the encoder and decoder in the coding scheme from section 5.1, then match these to $q_{Y|A}$ and $p_{X|Z}$ in theorem 2. Doing this, we have $q_{Y|A}(i \mid a) = p_{B|A}(B_i \mid a)$ and $p_{X|Z}(i \mid t, \ell) = p_{B|Z}(B_i \mid t, \ell)$. Recall that we defined $Z_k = (T_k, \ell_j)$ to encapsulate the side information and message available to decoder $k$ when the selected index is $Y = j$. We also defined $B_i = (i, \ell_i)$. Given $T_k = t_k$, each $X^{(k)}$ is then sampled using the target distribution $p_{X|Z}(\cdot \mid t_k, \ell_j)$, and our sampling process generates $X^{(1)}, \ldots, X^{(K)}$. Applying theorem 2, we get

$$\begin{aligned}
&\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j, A = a, Z_1^K = \{(t_k, \ell_j)\}_{k=1}^K] \\
&\quad \ge \sum_{k=1}^{K}\left(K + \frac{q_{Y|A}(j \mid a)}{p_{X|Z}(j \mid t_k, \ell_j)}\right)^{-1} \\
&\quad = \sum_{k=1}^{K}\left(K + \frac{p_{B|A}(j, \ell_j \mid a)}{p_{B|Z}(j, \ell_j \mid t_k, \ell_j)}\right)^{-1} \\
&\quad = \sum_{k=1}^{K}\left(K + \frac{p_{W|A}(j \mid a)/L_{\max}}{p_{W|T}(j \mid t_k)}\right)^{-1} \\
&\quad = \sum_{k=1}^{K}\left(K + 2^{i_{W,A|T}(j; a \mid t_k)}/L_{\max}\right)^{-1}
\end{aligned}$$

where $i_{W,A|T}(j; a \mid t_k) = \log(p_{W|A}(j \mid a)/p_{W|T}(j \mid t_k))$ is the conditional information density. After removing the conditioning, we get

$$\begin{aligned}
\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\}] &\ge \mathbb{E}_{A,W,T}\left[\sum_{k=1}^{K}(K + 2^{i(W;A|T)}/L_{\max})^{-1}\right] \\
&= K \mathbb{E}_{A,W,T}\left[(K + 2^{i(W;A|T)}/L_{\max})^{-1}\right] \\
&= \mathbb{E}_{A,W,T}\left[\left(1 + \frac{2^{i(W;A|T)}}{K L_{\max}}\right)^{-1}\right].
\end{aligned}$$

By taking the complement we finally get a bound on the error probability,

$$\Pr[Y \notin \{X^{(1)}, \ldots, X^{(K)}\}] \le 1 - \mathbb{E}_{A,W,T}\left[\left(1 + \frac{2^{i(W;A|T)}}{K L_{\max}}\right)^{-1}\right].$$

### A.7 Proof of remark 1

**Degenerate proposal distribution.** First consider the case where the distribution $p_X$ has all its mass on one element. Without loss of generality, let us assume $p_1 = 1$ and $p_j = 0$ for all $j \neq 1$. On the left-hand side of (3), since $X^{(1)} = X^{(2)} = \cdots = X^{(K)} = 1$ for every outcome in the sample space, we get

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\}] = \Pr[Y = 1].$$

Now evaluate the right-hand side of (3). Since $q_i/q_1 \ge p_i/p_1$ for all $1 \le i \le N$, the $j = 1$ term in the outer sum evaluates to

$$\begin{aligned}
\frac{K}{\sum_{i=1}^{N}[\max\{q_i/q_1, p_i/p_1\} + (K - 1)q_i/q_1]} &= \frac{K}{\sum_{i=1}^{N}[q_i/q_1 + (K - 1)q_i/q_1]} \\
&= \frac{K}{K/q_1} = q_1.
\end{aligned}$$

We will evaluate the remaining terms more carefully by taking limits. For $j \neq 1$,

$$\begin{aligned}
&\lim_{p_2, \ldots, p_N \to 0} \frac{K}{\sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (K - 1)q_i/q_j]} \\
&\quad = \lim_{p_2, \ldots, p_N \to 0} \frac{K p_j}{\sum_{i=1}^{N}[\max\{q_i p_j/q_j, p_i\} + (K - 1)q_i p_j/q_j]} \\
&\quad = \frac{\lim_{p_2, \ldots, p_N \to 0}[K p_j]}{\lim_{p_2, \ldots, p_N \to 0}\sum_{i=1}^{N}[\max\{q_i p_j/q_j, p_i\} + (K - 1)q_i p_j/q_j]}.
\end{aligned}$$

We can now directly evaluate the numerator and the denominator separately. The numerator becomes zero, and as for the denominator we get

$$\begin{aligned}
&\lim_{p_2, \ldots, p_N \to 0} \sum_{i=1}^{N}\left[\max\left\{\frac{q_i p_j}{q_j}, p_i\right\} + (K - 1)\frac{q_i p_j}{q_j}\right] \\
&\quad = (K - 1)\frac{p_j}{q_j} + \max\left\{\frac{q_1 p_j}{q_j}, p_1\right\} + \sum_{i=2}^{N}\max\left\{\frac{q_i p_j}{q_j}, p_i\right\}_{p_2, \ldots, p_N=0} \\
&\quad = p_1 = 1.
\end{aligned}$$

Therefore, $j \neq 1$ terms are all zero. The right-hand side of (3) becomes $q_1 = \Pr[Y = 1]$, verifying that the bound is exact for this class of distributions.

**The case of $K = 1$.** Next, we will work out the matching probability for $K = 1$ explicitly as a special case to confirm that our bound recovers the exact expression. When $K = 1$, the matching probability is

$$\Pr[Y = X^{(1)}] = \sum_{j=1}^{N} \Pr[Y = j, X^{(1)} = j].$$

For convenience, we will drop the superscript on X<sup>(1)</sup> and also on the $S_{i}$<sup>(1)</sup>'s during the analysis. With $K = 1$, the GLS procedure can therefore be written more simply as

1. Select $Y = \arg\min_{1 \le i \le N} S_i/q_i$ to generate a sample from $q_Y$.

2. Select $X = \arg\min_{1 \le i \le N} S_i/p_i$ to generate a sample from $p_X$.

Without loss of generality assume $j = 1$. We can then focus on finding the probability of the event

$$\begin{aligned}
Y = 1 \text{ and } X = 1 &\implies \frac{S_1}{q_1} \le \min_{2 \le i \le N}\frac{S_i}{q_i} \text{ and } \frac{S_1}{p_1} \le \min_{2 \le i \le N}\frac{S_i}{p_i} \\
&\implies S_1 \le \min_{2 \le i \le N}\frac{S_i}{\max\{q_i/q_1, p_i/p_1\}}.
\end{aligned}$$

The RHS is an exponential random variable independent of the LHS. If its parameter is $\lambda$, then we get

$$1 + \lambda = \sum_{i=1}^{N} \max\left\{\frac{q_i}{q_1}, \frac{p_i}{p_1}\right\}.$$

Therefore, by the properties of independent exponential random variables,

$$\Pr[Y = 1, X = 1] = \frac{1}{\sum_{i=1}^{N}\max\{q_i/q_1, p_i/p_1\}}.$$

Therefore after generalizing to arbitrary $j$ we get

$$\Pr[Y = X] = \sum_{j=1}^{N}\frac{1}{\sum_{i=1}^{N}\max\{q_i/q_j, p_i/p_j\}}.$$

This is exactly the RHS of (3) evaluated for $K = 1$.

**Identical draft and proposal distributions.** Next, we examine the case when $p_X$ and $q_Y$ are identical, i.e. $p_i = q_i$ for all $1 \le i \le N$. From our proof of proposition 1 in appendix A.1 recall that

$$Y = j \implies \frac{S_j^*}{q_j} \le \frac{S_i^*}{q_i}\ \forall i \neq j$$

where $S_j^* = \min_{1 \le k \le K} S_j^{(k)}$. Therefore, choosing $Y = j$ implies that there exists some $k$ such that

$$\frac{S_j^{(k)}}{q_j} \le \frac{S_i^{(l)}}{q_i}\ \forall (i, l) \neq (j, k) \implies \frac{S_j^{(k)}}{q_j} \le \frac{S_i^{(k)}}{q_i}\ \forall i \neq j.$$

But, since $p_i = q_i$ for all $1 \le i \le N$,

$$\frac{S_j^{(k)}}{p_j} \le \frac{S_i^{(k)}}{p_i}\ \forall i \neq j \implies X^{(k)} = j.$$

In summary, if $Y = j$ then there exists some $k$ such that X<sup>(k)</sup> = j also, and hence $\Pr[Y ∈ \{X^{(1)}, …, X^{(K)}\}] = 1$. And under our assumption that $p_i = q_i$ for all $1 ≤ i ≤ N$, the right-hand side of (3) simplifies to

$$\begin{aligned}
\sum_{j=1}^{N}\frac{K}{\sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (K - 1)q_i/q_j]} &= \sum_{j=1}^{N}\frac{K}{\sum_{i=1}^{N}[q_i/q_j + (K - 1)q_i/q_j]} \\
&= \sum_{i=1}^{N} q_j = 1.
\end{aligned}$$

## B Connection to the notion of drafter invariance from Daliri et al. [9]

In Daliri et al. [9], an intuitive notion of drafter invariance is proposed for single-draft speculative decoding with the following interpretation: given fixed random numbers, the output of the speculative decoding algorithm is a function of the context and target model weights only. Our notion as stated in definition 1 is somewhat weaker, since we allow the output to depend also on the draft sequences, yet we still require that a given set of draft sequences always produce the same conditional output distribution. To formalize the notion of Daliri et al. [9] and extend it to the multi-draft case, we propose the following more restrictive definition, which we call *strong drafter invariance*.

**Definition 2** (Strong drafter invariance). *Let $R$ be the source of randomness used to draw samples, e.g. the output of a random number generator. A multi-draft speculative decoding algorithm is strongly drafter invariant if, for all $1 \le j \le \tau$,*

$$\Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}, X_{1:L}^{(1)} = x_{1:L}^{(1)}, \ldots, X_{1:L}^{(K)} = x_{1:L}^{(K)}] = \Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}].$$

Unfortunately, satisfying definition 2 incurs a performance penalty in multi-draft implementations, which can be seen empirically from the extended results in appendix D.1. To see why, note that the choice of $Y_j$ at each step $j$ in algorithm 2 depends on the current set of active drafts $S$, which itself is a function of the preceding draft tokens. To completely remove any dependence on the draft sequences as required by definition 2, we would need to keep $S$ fixed throughout the procedure, wastefully coupling the target model's output to draft tokens that have already been rejected. Regardless, we now show how our method as described in algorithm 2 can be modified to support strong drafter invariance by way of the following proposition.

**Proposition 6.** *If the minimum is taken over all $k \in \{1, \ldots, K\}$ in lines 9 and 13 of algorithm 2 instead of over $k \in S$, strong drafter invariance holds in the sense of definition 2.*

*Proof.* We extend the proof of conditional drafter invariance set out in appendix A.4. There, we showed that

$$\Pr[Y_1 = y_1 \mid R, \mathbf{c}, \{X_{1:L}^{(k)}\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] = \Pr[Y_1 = y_1 \mid R, \mathbf{c}]$$

which is enough to prove strong drafter invariance for $Y_1$. As a result, we only need to modify the inductive step of the proof. Take some $1 \le j < \tau$. With the modification that the minimum is taken over all $k \in \{1, \ldots, K\}$ instead of over $k \in S$ in lines 9 and 13 of algorithm 2, $Y_{j+1}$ is selected as

$$Y_{j+1} = \arg\min_{1 \le i \le N}\min_{1 \le k \le K}\frac{S_i^{(j+1,k)}}{M_b(i \mid Y_{1:j}, \mathbf{c})}.$$

From this, given $R$, $\mathbf{c}$ and $Y_{1:j}$, the draft tokens are not involved, either directly or indirectly, in the choice of $Y_{j+1}$. More precisely,

$$\begin{aligned}
&\Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}, R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}, R, \mathbf{c}].
\end{aligned}$$

Now assume that $Y_{1:j}$ satisfies strong drafter invariance. As a result,

$$\begin{aligned}
&\Pr[Y_{1:(j+1)} = y_{1:(j+1)} \mid R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}, R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\qquad \times \Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}, \{X_{1:L}(M_s^{(k)})\}_{k=1}^K = \{x_{1:L}^{(k)}\}_{k=1}^K] \\
&\quad = \Pr[Y_{j+1} = y_{j+1} \mid Y_{1:j} = y_{1:j}, R, \mathbf{c}] \Pr[Y_{1:j} = y_{1:j} \mid R, \mathbf{c}] \\
&\quad = \Pr[Y_{1:(j+1)} = y_{1:(j+1)} \mid R, \mathbf{c}]
\end{aligned}$$

Therefore, strong drafter invariance holds for all sequences $Y_{1:j}$, where $1 \le j \le \tau$.

We can also obtain a lower bound on the token-level acceptance probability of the strongly drafter-invariant scheme. Assume the drafts are i.i.d. from the same model $M_s$, thus using the same setting as proposition 2. Reexamining the steps in the proof of theorem 1 found in appendix A.2, we see that if the number of active drafts at the current step is $J \le K$, one of these $J$ candidates must match the target for a token to be accepted. On the other hand, rejection now occurs if the target matches any of the remaining $K - J$ drafts, or none at all. Specifically, assuming without loss of generality that the active drafts are $X^{(1)}, \ldots, X^{(J)}$, (7) becomes

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(J)}\}] \ge \sum_{j=1}^{N} J \Pr[\tilde{Y} = j, X^{(1)} = j].$$

However, the augmented target distribution described in (6) remains unchanged, because all $K$ drafts remain coupled through the common randomness. This includes the $K - J$ drafts that have already been rejected during previous steps. Following the same analysis as in appendix A.2 then shows that the probability of accepting at least one token at the current step with context $\mathbf{c}$ is bounded below as

$$\Pr[\text{accept}] \ge \sum_{j=1}^{N} \frac{J}{\sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (K - 1)q_i/q_j]}.$$

where $p_X := M_s(\cdot \mid \mathbf{c})$ and $q_Y := M_b(\cdot \mid \mathbf{c})$. Conversely, with $J$ active drafts proposition 2 gives

$$\Pr[\text{accept}] \ge \sum_{j=1}^{N} \frac{J}{\sum_{i=1}^{N}[\max\{q_i/q_j, p_i/p_j\} + (J - 1)q_i/q_j]}.$$

for the original conditionally drafter-invariant algorithm. Since $J \le K$, we can see that requiring strong drafter invariance reduces the lower bound, providing some theoretical insight into the poor performance observed in appendix D.1 when using this scheme for LLM inference.

## C Extension to continuous distributions via importance sampling

It is not possible to enumerate the entire sample space when dealing with continuous distributions. At first glance, this appears to preclude the use of GLS in such settings. However, we can obtain approximate samples through importance sampling as described in Phan et al. [36]. For clarity, we skip the general case and instead proceed directly to the source coding application set out in section 5.1 of the main paper, removing the assumption that $W$ is discrete. To start, we choose some sufficiently large $N$ and generate $N$ i.i.d. samples of $W$ following $p_W$. Let these samples be $U_1^N := \{U_i\}_{i=1}^N$. Recall that $p_W$ is the marginal target distribution for the decoder's output. Again, let $\ell_1, \ldots, \ell_N$ be uniform random integers selected from $\{1, \ldots, L_{\max}\}$. We then have the tuples $B_i = (U_i, \ell_i)$ forming part of the common randomness, the difference from section 5.1 being that the $U_i$'s are now also random, whereas in the discrete case they were fixed to enumerate the whole sample space.

At the encoder, we want to sample $Y$ approximately from $p_{B|A}$ given the observation $A = a$. Therefore, we introduce the *unnormalized* importance weights

$$\tilde{\lambda}_{q,i}(U_i) = \frac{p_{B|A}(B_i \mid a)}{p_B(B_i)} = \frac{p_{W|A}(U_i \mid a)}{p_W(U_i)}.$$

Similarly, the decoders should use the target distribution $p_{B|Z}$, where decoder $k$ has access to $Z_k = (T_k, \ell_j)$. Here, $j$ is the selected index at the encoder and $\ell_j$ is the associated random integer. Given $T_k = t_k$, we define

$$\tilde{\lambda}_{p,i}^{(k)}(U_i) = \frac{p_{B|Z}(B_i \mid t_k, \ell_j)}{p_B(B_i)} = \frac{p_{W|T}(U_i \mid t_k)1_{\{\ell_i = \ell_j\}}}{p_W(U_i)/L_{\max}}.$$

The final normalized importance weights are

$$\lambda_{q,i}(U_1^N) = \frac{\tilde{\lambda}_{q,i}(U_i)}{\sum_{j=1}^{N}\tilde{\lambda}_{q,j}(U_j)} \quad \text{and} \quad \lambda_{p,i}^{(k)}(U_1^N) = \frac{\tilde{\lambda}_{p,i}^{(k)}(U_i)}{\sum_{j=1}^{N}\tilde{\lambda}_{p,j}^{(k)}(U_j)}.$$

The index selection at the encoder and decoder simply proceeds as

$$Y = \arg\min_{1 \le i \le N}\min_{1 \le k \le K}\frac{S_i^{(k)}}{\lambda_{q,i}(U_1^N)} \quad \text{and} \quad X^{(k)} = \arg\min_{1 \le i \le N}\frac{S_i^{(k)}}{\lambda_{p,i}^{(k)}(U_1^N)}.$$

The output of decoder $k$ is then taken to be $W_k = U_{X^{(k)}}$. Conditional on $U_1^N$, the bound on the index matching probability stated in proposition 4 holds. However, we need a bound that is conditional only on $U_j$. To start, we write down the bound when conditioning on $U_1^N$, drawing from the development in appendix A.6.

$$\begin{aligned}
&\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j, A = a, Z_1^K = z_1^K, U_1^N = u_1^N] \\
&\quad \ge \sum_{k=1}^{K}\left(K + \frac{\lambda_{q,j}(u_1^N)}{\lambda_{p,j}^{(k)}(u_1^N)}\right)^{-1} \\
&\quad = \sum_{k=1}^{K}\left(K + \frac{\tilde{\lambda}_{q,j}(u_j)}{\tilde{\lambda}_{p,j}^{(k)}(u_j)}\frac{\sum_{i=1}^{N}\tilde{\lambda}_{p,i}^{(k)}(u_1^N)}{\sum_{i=1}^{N}\tilde{\lambda}_{q,i}(u_1^N)}\right)^{-1}.
\end{aligned}$$

For simplicity, let us assume for now without loss of generality that $j = 1$. We want to remove the conditioning on $U_2, \ldots, U_N$, which can be done by taking the expectation to get

$$\begin{aligned}
&\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = 1, A = a, Z_1^K = z_1^K, U_1 = u_1] \\
&\quad \ge \mathbb{E}_{U_2^N}\left[\sum_{k=1}^{K}\left(K + \frac{\tilde{\lambda}_{q,1}(u_1)}{\tilde{\lambda}_{p,1}^{(k)}(u_1)}\frac{\sum_{i=1}^{N}\tilde{\lambda}_{p,i}^{(k)}(U_1^N)}{\sum_{i=1}^{N}\tilde{\lambda}_{q,i}(U_1^N)}\right)^{-1} \;\middle|\; Y = 1, A = a, Z_1^K = z_1^K, U_1 = u_1\right] \\
&\quad = \sum_{k=1}^{K}\mathbb{E}_{U_2^N}\left[\left(K + \frac{\tilde{\lambda}_{q,1}(u_1)}{\tilde{\lambda}_{p,1}^{(k)}(u_1)}\frac{\sum_{i=1}^{N}\tilde{\lambda}_{p,i}^{(k)}(U_1^N)}{\sum_{i=1}^{N}\tilde{\lambda}_{q,i}(U_1^N)}\right)^{-1} \;\middle|\; Y = 1, A = a, Z_1^K = z_1^K, U_1 = u_1\right] \\
&\quad \ge \sum_{k=1}^{K}\left(K + \frac{\tilde{\lambda}_{q,1}(u_1)}{\tilde{\lambda}_{p,1}^{(k)}(u_1)}\mathbb{E}_{U_2^N}\left[\frac{\sum_{i=1}^{N}\tilde{\lambda}_{p,i}^{(k)}(U_1^N)}{\sum_{i=1}^{N}\tilde{\lambda}_{q,i}(U_1^N)} \;\middle|\; Y = 1, A = a, Z_1^K = z_1^K, U_1 = u_1\right]\right)^{-1}
\end{aligned}$$

where the last step uses Jensen's inequality. To simplify the inner expectation, we use the following lemma, stated here without proof, which extracted from the proof of theorem 3 in Phan et al. [36].

**Lemma 1** ([36, p. 23]). *We have that*

$$\mathbb{E}_{U_2^N}\left[\frac{\sum_{i=1}^{N}\tilde{\lambda}_{p,i}^{(k)}(U_1^N)}{\sum_{i=1}^{N}\tilde{\lambda}_{q,i}(U_1^N)} \;\middle|\; Y = 1, A = a, Z_1^K = z_1^K, U_1 = u_1\right] \le \mu_k(N, u_1) \qquad (18)$$

*where*

$$\mu_k(N, u_1) = \frac{\tilde{\lambda}_{p,1}^{(k)}(u_1) + \bar{N}}{\tilde{\lambda}_{q,1}(u_1) + \bar{N}} + \frac{K(\bar{N})}{\bar{N}}\left(1 + \frac{\tilde{\lambda}_{q,1}(u_1)}{\bar{N}}\right) + \frac{2\omega L(\bar{N})}{\bar{N}}\left(1 + \frac{\tilde{\lambda}_{q,1}(u_1)}{\bar{N}}\right).$$

*In the equation above, we define N<sup>¯</sup> = N - 1 and*

$$\begin{aligned}
K(\bar{N}) &= \frac{4(\omega - 1)}{(1 + \tilde{\lambda}_{q,1}(u_1)/\bar{N})^2}\left(1 + \frac{(N + 1)\omega}{N}\right) \\
&\quad \times \sqrt{2 + 4\left(\frac{\tilde{\lambda}_{p,1}^{(k)}(u_1) + \bar{N}}{2\tilde{\lambda}_{q,1}(u_1) + \bar{N}}\right)^2\left[\frac{1 + (N + 1)\omega}{\bar{N}^2} + \frac{\omega - 1}{\bar{N}}\right]}
\end{aligned}$$

$$L(\bar{N}) = \frac{\sqrt{\omega - 1}}{\sqrt{d_5(p_W \| p_{W|A}(\cdot \mid a)) - d_3(p_W \| p_{W|A}(\cdot \mid a))^2} + (\omega - 1)d_3(p_W \| p_{W|A}(\cdot \mid a))}$$

*where, for all $m \ge 1$,*

$$d_{m+1}(p_W, p_{W|A}(\cdot \mid a)) = \mathbb{E}_{W \sim p_W}\left[\frac{p_W(W)^m}{p_{W|A}(W \mid a)^m}\right]$$

*and $\omega$ is chosen so that, for all $a$ and $w$, $p_{W|A}(w \mid a)/p_W(w) \le \omega$.*

Using lemma 1, or more specifically (18), and generalizing to arbitrary $j$, we see that

$$\begin{aligned}
&\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j, A = a, Z_1^K = z_1^K, U_j = u_j] \\
&\quad \ge \sum_{k=1}^{K}\left(K + \mu_k(N, u_j)\frac{\tilde{\lambda}_{q,j}(u_j)}{\tilde{\lambda}_{p,j}^{(k)}(u_j)}\right)^{-1} \\
&\quad \ge \sum_{k=1}^{K}\left(K + \hat{\mu}(N, u_j)\frac{\tilde{\lambda}_{q,j}(u_j)}{\tilde{\lambda}_{p,j}^{(k)}(u_j)}\right)^{-1}
\end{aligned}$$

where $\hat{\mu}(N, u_j) := \max_{1 \le k \le K}\mu_k(N, u_j)$. Using the definitions of $\tilde{\lambda}_{q,j}(u_j)$ and $\tilde{\lambda}_{p,j}^{(k)}(u_j)$,

$$\begin{aligned}
&\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\} \mid Y = j, A = a, Z_1^K = z_1^K, U_j = u_j] \\
&\quad \ge \sum_{k=1}^{K}\left(K + \hat{\mu}(N, u_j)\frac{p_{W|A}(u_j \mid a)/L_{\max}}{p_{W|T}(u_j \mid t_k)}\right)^{-1} \\
&\quad = \sum_{k=1}^{K}\left(K + \hat{\mu}(N, u_j)2^{i_{W,A|T}(u_j; a \mid t_k)}/L_{\max}\right)^{-1}.
\end{aligned}$$

To proceed and find a counterpart to the coding theorem in proposition 4, we use the fact that for any $\varepsilon > 0$, there exists some $M_k$ such that $\mu_k(N, u_j) \le 1 + \varepsilon$ for all $N \ge M_k$ and $1 \le j \le N$ [36, p. 24]. Hence, with $M = \max_{1 \le k \le K} M_k$, we see that $\hat{\mu}(N, u_j) \le 1 + \varepsilon$ for all $N \ge M$ and $1 \le j \le N$. As a result, after removing the conditioning and following the steps used in the proof of proposition 4 in appendix A.6, we get

$$\Pr[Y \in \{X^{(1)}, \ldots, X^{(K)}\}] \ge \mathbb{E}_{A,W,T}\left[\left(1 + \frac{(1 + \varepsilon)2^{i(W;A|T)}}{K L_{\max}}\right)^{-1}\right]$$

and the associated error probability bound is

$$\Pr[Y \notin \{X^{(1)}, \ldots, X^{(K)}\}] \le 1 - \mathbb{E}_{A,W,T}\left[\left(1 + \frac{(1 + \varepsilon)2^{i(W;A|T)}}{K L_{\max}}\right)^{-1}\right].$$

Figure 6: Proof of concept on random toy distributions.

## D Additional experimental details

### D.1 Multi-draft speculative decoding

**Proof of concept on toy distributions.** As a simple demonstration of our method with arbitrary discrete distributions, we generate 100 random instances of $p_X$ and $q_Y$ each containing $N = 10$ elements, while the number of proposals is varied between 1 and 20. Results are shown in figure 6. As well as showing the token-level matching rate achieved by SpecTr [38], SpecInfer [34] and our algorithm, we also plot the optimal multi-draft acceptance rate *with* communication, which can be computed via a linear programming approach [38], at least for distributions on small alphabets. Note that while this calculation provides a useful upper bound, there is currently no multi-draft token selection scheme that can achieve the optimum in practice. Despite involving no communication between the drafter and the target, our algorithm is competitive with state-of-the-art methods, especially when the number of drafts is large.

**LLM inference.** Implementations of SpecInfer [34], SpecTr [38] and our drafter-invariant schemes can be found in the provided code. To obtain performance measurements, each speculative decoding configuration is tested on 200 prompts from the GSM8K [7], NaturalReasoning [48], MBPP [1] and DROP [10] datasets, and 164 prompts from HumanEval [6]. Our full set of results is given in tables 3 and 4; please note that not all datasets and configurations are reported in the main paper. We also include results for the strongly drafter-invariant scheme described in appendix B. The target model is Qwen 2.5-7 B [47] while the drafter is Qwen 2.5-0.5 B, and we use top-K sampling with $K = 50$. For our experiments with i.i.d. drafts in table 3, the temperature is 1.0 throughout and the maximum draft length is $L = 4$. When we use diverse drafts in table 4, the target temperature is 2.0, the two draft temperatures are varied and $L = 5$.

As described in the main text, the block efficiency is equal to the average number of tokens accepted during each iteration of the speculative decoding algorithm, while token rates are calculated from wall-clock measurements and reported as percentage speedups relative to single-draft speculative decoding with the same draft length. We compute the mean across all prompts for each dataset, then repeat the experiments 5 times with different random seeds. For a configuration-dataset pair, this gives us five measurements each for the average block efficiency and token rate. Let these be $\mathrm{BE}_1, \ldots, \mathrm{BE}_5$ and $\mathrm{TR}_1, \ldots, \mathrm{TR}_5$. As our final result, we report

$$\mathrm{BE} = \mathrm{mean}(\mathrm{BE}_1, \ldots, \mathrm{BE}_5), \quad \mathrm{TR} = \mathrm{mean}(\mathrm{TR}_1, \ldots, \mathrm{TR}_5)$$

while the error bars show one standard error of the mean,

$$\sigma_{\mathrm{BE}} = \mathrm{std}(\mathrm{BE}_1, \ldots, \mathrm{BE}_5)/\sqrt{5}, \quad \sigma_{\mathrm{TR}} = \mathrm{std}(\mathrm{TR}_1, \ldots, \mathrm{TR}_5)/\sqrt{5}$$

where the std operator is the usual sample standard deviation formula. If $x$ is a vector of $M$ independent measurements in $\mathbb{R}$, this is

$$\mathrm{std}(x) = \sqrt{\frac{\sum_{i=1}^{M}(x_i - \bar{x})^2}{M - 1}}, \quad \bar{x} = \mathrm{mean}(x).$$

On a NVIDIA RTX6000 Ada GPU with 48 GB of memory, each configuration can be tested on a single dataset in around 1 hour.

| Strategy | K | GSM8K BE | GSM8K TR (%) | HumanEval BE | HumanEval TR (%) | NaturalReasoning BE | NaturalReasoning TR (%) | MBPP BE | MBPP TR (%) | DROP BE | DROP TR (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SpecInfer [34] | 2 | 4.47 ± 0.01 | 3.75 ± 0.21 | 4.11 ± 0.02 | 6.07 ± 0.53 | 3.75 ± 0.01 | 6.26 ± 0.26 | 4.04 ± 0.01 | 6.51 ± 0.51 | 3.33 ± 0.01 | 8.08 ± 0.61 |
| SpecInfer [34] | 4 | 4.64 ± 0.01 | 5.20 ± 0.23 | 4.35 ± 0.01 | 8.69 ± 0.27 | 3.99 ± 0.01 | 10.63 ± 0.32 | 4.30 ± 0.01 | 10.92 ± 0.53 | 3.58 ± 0.00 | 10.46 ± 0.19 |
| SpecInfer [34] | 6 | 4.72 ± 0.00 | 5.39 ± 0.23 | 4.46 ± 0.01 | 8.60 ± 0.92 | 4.12 ± 0.01 | 12.35 ± 0.31 | 4.41 ± 0.01 | 12.65 ± 0.45 | 3.72 ± 0.01 | 10.98 ± 0.41 |
| SpecInfer [34] | 8 | 4.75 ± 0.00 | 4.56 ± 0.20 | 4.54 ± 0.01 | 7.89 ± 0.85 | 4.19 ± 0.01 | 12.49 ± 0.56 | 4.49 ± 0.01 | 13.81 ± 0.47 | 3.82 ± 0.01 | 10.60 ± 0.24 |
| SpecTr [38] | 2 | 4.46 ± 0.01 | 2.27 ± 0.29 | 4.13 ± 0.01 | 4.80 ± 1.04 | 3.76 ± 0.01 | 5.44 ± 0.54 | 4.04 ± 0.01 | 5.21 ± 0.43 | 3.31 ± 0.01 | 6.35 ± 0.34 |
| SpecTr [38] | 4 | 4.66 ± 0.01 | 4.08 ± 0.13 | 4.36 ± 0.01 | 7.39 ± 0.96 | 4.02 ± 0.01 | 10.00 ± 0.33 | 4.32 ± 0.01 | 10.07 ± 0.43 | 3.60 ± 0.02 | 10.03 ± 0.55 |
| SpecTr [38] | 6 | 4.74 ± 0.01 | 4.30 ± 0.35 | 4.48 ± 0.01 | 7.70 ± 0.78 | 4.13 ± 0.01 | 11.51 ± 0.43 | 4.43 ± 0.00 | 11.77 ± 0.29 | 3.72 ± 0.01 | 9.97 ± 0.34 |
| SpecTr [38] | 8 | 4.78 ± 0.00 | 3.75 ± 0.17 | 4.56 ± 0.01 | 7.09 ± 0.77 | 4.22 ± 0.01 | 12.89 ± 0.96 | 4.50 ± 0.01 | 12.81 ± 0.50 | 3.79 ± 0.01 | 8.82 ± 0.32 |
| Our scheme | 2 | 4.47 ± 0.00 | 3.02 ± 0.28 | 4.08 ± 0.01 | 4.70 ± 0.78 | 3.68 ± 0.02 | 4.52 ± 1.42 | 4.02 ± 0.00 | 5.46 ± 0.27 | 3.27 ± 0.01 | 5.74 ± 0.57 |
| Our scheme | 4 | 4.66 ± 0.01 | 5.18 ± 0.26 | 4.37 ± 0.01 | 8.52 ± 0.77 | 3.96 ± 0.01 | 9.86 ± 0.96 | 4.30 ± 0.01 | 10.72 ± 0.28 | 3.56 ± 0.00 | 9.98 ± 0.30 |
| Our scheme | 6 | 4.74 ± 0.01 | 5.33 ± 0.25 | 4.47 ± 0.01 | 8.54 ± 1.02 | 4.10 ± 0.01 | 12.14 ± 0.85 | 4.43 ± 0.01 | 12.79 ± 0.46 | 3.73 ± 0.01 | 10.90 ± 0.26 |
| Our scheme | 8 | 4.78 ± 0.00 | 4.83 ± 0.24 | 4.55 ± 0.01 | 8.03 ± 0.97 | 4.18 ± 0.00 | 12.75 ± 1.14 | 4.51 ± 0.01 | 13.54 ± 0.41 | 3.82 ± 0.01 | 10.60 ± 0.34 |
| Strongly invariant | 2 | 4.45 ± 0.01 | 3.02 ± 0.41 | 4.03 ± 0.01 | 3.18 ± 0.87 | 3.65 ± 0.01 | 3.56 ± 1.10 | 4.00 ± 0.02 | 4.29 ± 0.60 | 3.25 ± 0.02 | 3.74 ± 0.24 |
| Strongly invariant | 4 | 4.63 ± 0.00 | 4.45 ± 0.57 | 4.28 ± 0.01 | 6.23 ± 0.76 | 3.91 ± 0.01 | 8.25 ± 1.01 | 4.26 ± 0.01 | 8.71 ± 0.17 | 3.53 ± 0.01 | 7.87 ± 0.44 |
| Strongly invariant | 6 | 4.72 ± 0.00 | 5.23 ± 0.47 | 4.40 ± 0.01 | 6.69 ± 0.55 | 4.02 ± 0.01 | 9.84 ± 1.08 | 4.38 ± 0.01 | 10.85 ± 0.44 | 3.67 ± 0.00 | 7.92 ± 0.66 |
| Strongly invariant | 8 | 4.76 ± 0.01 | 4.49 ± 0.44 | 4.46 ± 0.01 | 5.99 ± 0.69 | 4.09 ± 0.01 | 10.32 ± 1.13 | 4.44 ± 0.01 | 11.46 ± 0.48 | 3.75 ± 0.02 | 7.40 ± 0.99 |
| Daliri et al. [9] | 1 | 4.16 ± 0.01 | 0.63 ± 0.24 | 3.69 ± 0.01 | 0.04 ± 0.30 | 3.32 ± 0.00 | −2.23 ± 0.29 | 3.61 ± 0.01 | −0.69 ± 0.33 | 2.94 ± 0.01 | 0.10 ± 0.46 |

Table 3: LLM inference with i.i.d. drafts; we use $L = 4$. Token rates (TR) are shown as percentage speedups relative to single-draft speculative decoding, which has mean block efficiency (BE) 4.18, 3.75, 3.43, 3.68, 3.00 and token rate 58.83, 53.08, 48.30, 52.54, 42.44 tokens/s on GSM8K, HumanEval, NaturalReasoning, MBPP and DROP respectively.

| Strategy | Temp. | GSM8K BE | GSM8K TR (%) | HumanEval BE | HumanEval TR (%) | NaturalReasoning BE | NaturalReasoning TR (%) | MBPP BE | MBPP TR (%) | DROP BE | DROP TR (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SpecInfer [34] | 0.5/1.0 | 4.26 ± 0.02 | 0.06 ± 1.02 | 3.57 ± 0.02 | −1.96 ± 0.67 | 3.04 ± 0.02 | −6.55 ± 0.61 | 3.66 ± 0.01 | −1.87 ± 0.79 | 3.21 ± 0.21 | 4.22 ± 0.99 |
| SpecInfer [34] | 1.0/0.5 | 4.44 ± 0.03 | 4.57 ± 1.80 | 3.80 ± 0.03 | 4.13 ± 1.60 | 3.29 ± 0.02 | 1.12 ± 0.99 | 3.90 ± 0.02 | 4.77 ± 0.55 | 3.31 ± 0.02 | 7.83 ± 1.08 |
| SpecInfer [34] | 1.5/1.0 | 4.63 ± 0.02 | 8.75 ± 1.70 | 3.99 ± 0.03 | 9.67 ± 1.26 | 3.60 ± 0.02 | 11.28 ± 0.88 | 4.05 ± 0.01 | 10.70 ± 0.59 | 3.31 ± 0.02 | 9.11 ± 0.74 |
| SpecInfer [34] | 1.0/1.5 | 4.57 ± 0.03 | 7.43 ± 1.60 | 3.95 ± 0.02 | 8.19 ± 0.82 | 3.44 ± 0.01 | 6.06 ± 0.37 | 3.98 ± 0.02 | 8.48 ± 0.91 | 3.30 ± 0.02 | 9.15 ± 0.83 |
| SpecInfer [34] | 2.0/1.0 | 4.53 ± 0.01 | 6.38 ± 1.43 | 3.88 ± 0.01 | 6.75 ± 0.72 | 3.51 ± 0.02 | 9.12 ± 0.98 | 3.91 ± 0.01 | 6.83 ± 0.63 | 3.19 ± 0.01 | 5.50 ± 0.44 |
| SpecInfer [34] | 1.0/2.0 | 4.55 ± 0.02 | 6.53 ± 1.79 | 3.82 ± 0.02 | 4.73 ± 1.22 | 3.42 ± 0.02 | 5.71 ± 0.73 | 3.91 ± 0.01 | 6.89 ± 0.33 | 3.21 ± 0.02 | 6.28 ± 0.79 |
| SpecInfer [34] | 1.0/1.0 | 4.51 ± 0.02 | 6.02 ± 1.35 | 3.87 ± 0.02 | 6.32 ± 0.36 | 3.36 ± 0.01 | 3.37 ± 0.44 | 3.95 ± 0.02 | 5.17 ± 1.13 | 3.30 ± 0.02 | 9.36 ± 0.93 |
| Our scheme | 0.5/1.0 | 4.75 ± 0.02 | 11.50 ± 1.78 | 4.00 ± 0.01 | 9.80 ± 0.82 | 3.27 ± 0.01 | −0.37 ± 0.15 | 3.94 ± 0.02 | 5.64 ± 0.66 | 3.21 ± 0.01 | 4.67 ± 0.66 |
| Our scheme | 1.0/0.5 | 4.75 ± 0.02 | 11.40 ± 1.58 | 3.96 ± 0.02 | 8.77 ± 0.99 | 3.25 ± 0.01 | −0.94 ± 0.57 | 3.96 ± 0.02 | 5.99 ± 1.01 | 3.23 ± 0.01 | 4.79 ± 0.51 |
| Our scheme | 1.5/1.0 | 4.77 ± 0.02 | 11.37 ± 1.81 | 4.03 ± 0.01 | 10.42 ± 0.41 | 3.41 ± 0.01 | 4.58 ± 0.36 | 4.02 ± 0.02 | 9.59 ± 0.83 | 3.22 ± 0.01 | 6.26 ± 0.51 |
| Our scheme | 1.0/1.5 | 4.77 ± 0.02 | 11.56 ± 1.57 | 3.99 ± 0.03 | 9.17 ± 0.98 | 3.42 ± 0.02 | 4.71 ± 0.88 | 4.00 ± 0.01 | 9.00 ± 0.63 | 3.23 ± 0.02 | 6.19 ± 0.43 |
| Our scheme | 2.0/1.0 | 4.63 ± 0.02 | 8.15 ± 1.16 | 3.87 ± 0.02 | 5.79 ± 0.77 | 3.31 ± 0.01 | 1.74 ± 0.69 | 3.86 ± 0.03 | 4.95 ± 0.64 | 3.12 ± 0.01 | 2.80 ± 0.36 |
| Our scheme | 1.0/2.0 | 4.62 ± 0.03 | 8.25 ± 1.29 | 3.87 ± 0.01 | 6.08 ± 0.72 | 3.32 ± 0.01 | 1.67 ± 0.56 | 3.88 ± 0.02 | 5.74 ± 0.43 | 3.13 ± 0.01 | 3.17 ± 0.76 |
| Our scheme | 1.0/1.0 | 4.83 ± 0.02 | 13.68 ± 1.67 | 4.08 ± 0.02 | 12.15 ± 0.83 | 0.00 ± 0.01 | 4.79 ± 0.91 | 4.08 ± 0.01 | 8.57 ± 0.60 | 3.27 ± 0.01 | 7.67 ± 0.29 |
| Strongly invariant | 0.5/1.0 | 4.22 ± 0.03 | −1.17 ± 1.21 | 3.49 ± 0.04 | −4.74 ± 1.34 | 2.93 ± 0.02 | −10.09 ± 0.96 | 3.60 ± 0.03 | −3.92 ± 1.27 | 3.05 ± 0.02 | −1.12 ± 0.38 |
| Strongly invariant | 1.0/0.5 | 4.27 ± 0.03 | −0.07 ± 1.00 | 3.48 ± 0.03 | −5.20 ± 1.31 | 2.95 ± 0.01 | −9.19 ± 0.76 | 3.57 ± 0.03 | −4.49 ± 0.75 | 3.06 ± 0.02 | −0.58 ± 0.96 |
| Strongly invariant | 1.5/1.0 | 4.44 ± 0.02 | 3.98 ± 0.91 | 3.56 ± 0.03 | −2.39 ± 0.60 | 3.14 ± 0.01 | −3.31 ± 0.81 | 3.69 ± 0.02 | −0.83 ± 1.34 | 3.05 ± 0.00 | −0.90 ± 0.71 |
| Strongly invariant | 1.0/1.5 | 4.35 ± 0.02 | 1.71 ± 0.61 | 3.63 ± 0.03 | 0.85 ± 1.15 | 3.10 ± 0.01 | −4.35 ± 1.16 | 3.71 ± 0.01 | −0.63 ± 0.88 | 3.08 ± 0.02 | 0.22 ± 0.86 |
| Strongly invariant | 2.0/1.0 | 4.31 ± 0.02 | 0.68 ± 0.70 | 3.47 ± 0.03 | −5.00 ± 0.97 | 3.02 ± 0.02 | −6.89 ± 1.07 | 3.57 ± 0.01 | −4.24 ± 0.95 | 2.97 ± 0.02 | −3.72 ± 0.68 |
| Strongly invariant | 1.0/2.0 | 4.29 ± 0.01 | 0.73 ± 0.73 | 3.50 ± 0.02 | −4.17 ± 1.18 | 3.02 ± 0.02 | −6.78 ± 0.77 | 3.55 ± 0.02 | −4.55 ± 1.21 | 2.98 ± 0.01 | −3.25 ± 0.68 |
| Strongly invariant | 1.0/1.0 | 4.34 ± 0.02 | 1.56 ± 0.68 | 3.61 ± 0.01 | −1.30 ± 0.94 | 3.08 ± 0.01 | −4.82 ± 1.14 | 3.73 ± 0.01 | 0.06 ± 0.88 | 3.08 ± 0.02 | 0.39 ± 0.56 |

Table 4: LLM inference with diverse drafts; we use $L = 5$, $K = 2$ and the target temperature is 2.0. The temperatures of drafters 1 and 2 vary and are reported in the second column. Token rates (TR) are shown as percentage speedups relative to single-draft speculative decoding with drafter temperature 1.0, which has mean block efficiency (BE) 4.28, 3.65, 3.19, 3.71, 3.06 and token rate 52.00, 44.15, 38.61, 44.70, 36.42 tokens/s on GSM8K, HumanEval, NaturalReasoning, MBPP and DROP respectively.

| Strategy | GSM8K BE | GSM8K TR (%) | HumanEval BE | HumanEval TR (%) | NaturalReasoning BE | NaturalReasoning TR (%) |
|---|---|---|---|---|---|---|
| SpecInfer [34] | 2.35 ± 0.00 | 14.16 ± 1.55 | 1.98 ± 0.01 | −0.29 ± 0.66 | 2.14 ± 0.01 | 11.44 ± 0.73 |
| SpecTr [38] | 2.35 ± 0.01 | 13.41 ± 2.10 | 1.99 ± 0.01 | −0.39 ± 1.01 | 2.14 ± 0.00 | 11.32 ± 0.48 |
| Our scheme | 2.34 ± 0.01 | 14.65 ± 1.90 | 2.00 ± 0.01 | 1.58 ± 0.74 | 2.13 ± 0.00 | 12.08 ± 0.38 |
| Daliri et al. [9] | 1.64 ± 0.00 | 1.39 ± 0.30 | 1.48 ± 0.00 | 2.69 ± 0.49 | 1.54 ± 0.00 | 2.83 ± 0.66 |

Table 5: LLM inference with i.i.d. drafts using $L = 4$; the drafter is Llama 2-68 M and the target is Llama 2-7 B. Token rates (TR) are shown as percentage speedups relative to single-draft speculative decoding, which has mean block efficiency (BE) 1.65, 1.48 and 1.55 on GSM8K, HumanEval and NaturalReasoning respectively.

| Strategy | Tmp. 1/2 | GSM8K BE | GSM8K TR (%) | HumanEval BE | HumanEval TR (%) | MBPP BE | MBPP TR (%) |
|---|---|---|---|---|---|---|---|
| SpecInfer [34] | 0.5/1.0 | 2.21 ± 0.01 | −12.51 ± 1.09 | 2.61 ± 0.04 | −4.73 ± 1.67 | 2.46 ± 0.03 | −5.99 ± 1.14 |
| SpecInfer [34] | 1.0/0.5 | 2.44 ± 0.02 | −2.47 ± 0.88 | 2.79 ± 0.03 | 3.02 ± 1.17 | 2.65 ± 0.02 | 1.09 ± 1.85 |
| SpecInfer [34] | 1.0/1.0 | 2.57 ± 0.01 | 2.11 ± 0.73 | 2.94 ± 0.02 | 7.50 ± 1.04 | 2.79 ± 0.01 | 6.86 ± 1.23 |
| Our scheme | 0.5/1.0 | 2.67 ± 0.03 | 5.88 ± 1.46 | 3.63 ± 0.02 | 33.85 ± 1.11 | 3.33 ± 0.02 | 25.71 ± 1.81 |
| Our scheme | 1.0/0.5 | 2.69 ± 0.02 | 6.33 ± 1.49 | 3.67 ± 0.04 | 34.67 ± 1.63 | 3.31 ± 0.03 | 23.87 ± 1.47 |
| Our scheme | 1.0/1.0 | 2.88 ± 0.01 | 13.00 ± 1.12 | 3.72 ± 0.03 | 35.90 ± 1.40 | 3.51 ± 0.03 | 32.20 ± 2.37 |

Table 6: LLM inference with diverse drafts using $L = 5$ and a target temperature of 2.0; the drafter is Llama 3-1 B and the target is Llama 3-8 B. Token rates (TR) are shown as percentage speedups relative to single-draft speculative decoding with drafter temperature 1.0, which has mean block efficiency (BE) 2.42, 2.73 and 2.61 on GSM8K, HumanEval and MBPP respectively.

**Results on Llama models.** To illustrate our speculative decoding framework's effectiveness on other popular families of LLMs, we run a smaller set of experiments on open-source Llama models, mirroring those shown in tables 1 and 2 in the main paper. As in those results, we set $K = 8$. In table 5, we use a lightweight Llama 2-68 M drafter distilled by Miao et al. [34] for SpecInfer coupled with a Llama 2-7 B target, and set $K = 8$. Since the small 68 M drafter performs badly with a temperature mismatch, we use larger models from the Llama 3 series in table 6 with a 1 B drafter and 8 B target. There, we use $K = 2$.

**Empirical matching probability, comparison to the LML bound and scaling with $K$.** We further provide some numerical results in table 7 comparing the empirical average matching probability, using the target and proposal distributions for the next token seen during our speculative decoding experiments, to our lower bound in theorem 1. These demonstrate that the matching probability and lower bound both increase monotonically with $K$, and that the LML bound is quite close to the true probability for practical distributions of interest.

For completeness, we also show below the same empirical matching probabilities for SpecInfer [34] and SpecTr [38] in table 8. Our approach performs similarly to or in many cases better than these methods, even though they do not offer any drafter-invariance property.

**Absolute token rate measurements.** Since concrete performance measurements are tightly coupled to our specific hardware configuration and unrelated optimizations enabled by the LLM inference library, in our case Huggingface Transformers [44], we focus on relative speedups to provide a fair comparison between different speculative decoding algorithms. Nevertheless, to provide context around our reported gains, it may be necessary to convert to throughput in tokens per second. To facilitate this, we provide the throughput for single-draft speculative decoding in the captions of tables 3 and 4. Since all other numbers are relative to this baseline, they may be converted to absolute quantities as needed.

| Dataset | K = 2 Emp. | K = 2 LML | K = 4 Emp. | K = 4 LML | K = 6 Emp. | K = 6 LML | K = 8 Emp. | K = 8 LML |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 0.949 | 0.936 | 0.972 | 0.956 | 0.979 | 0.965 | 0.982 | 0.971 |
| HumanEval | 0.919 | 0.903 | 0.950 | 0.931 | 0.962 | 0.945 | 0.971 | 0.953 |
| NaturalReasoning | 0.862 | 0.844 | 0.905 | 0.884 | 0.926 | 0.904 | 0.937 | 0.916 |

Table 7: Empirical (Emp.) matching probability during speculative decoding compared to the LML bound.

| Dataset | K = 2 SI | K = 2 ST | K = 4 SI | K = 4 ST | K = 6 SI | K = 6 ST | K = 8 SI | K = 8 ST |
|---|---|---|---|---|---|---|---|---|
| GSM8K | 0.948 | 0.927 | 0.969 | 0.938 | 0.976 | 0.944 | 0.981 | 0.948 |
| HumanEval | 0.919 | 0.891 | 0.948 | 0.908 | 0.960 | 0.916 | 0.967 | 0.922 |
| NaturalReasoning | 0.864 | 0.837 | 0.904 | 0.864 | 0.921 | 0.878 | 0.932 | 0.887 |

Table 8: Empirical matching probability for both SpecInfer (SI) [34] and SpecTr (ST) [38].

| Dataset | Algorithm | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|---|
| GSM8K | SpecInfer | 0.737 ± 0.004 | 0.592 ± 0.007 | 0.647 ± 0.008 |
| GSM8K | Our scheme | 0.801 ± 0.005 | 0.701 ± 0.011 | 0.745 ± 0.009 |
| HumanEval | SpecInfer | 0.656 ± 0.003 | 0.466 ± 0.006 | 0.545 ± 0.005 |
| HumanEval | Our scheme | 0.710 ± 0.001 | 0.555 ± 0.003 | 0.628 ± 0.002 |
| MBPP | SpecInfer | 0.676 ± 0.004 | 0.497 ± 0.003 | 0.580 ± 0.004 |
| MBPP | Our scheme | 0.728 ± 0.006 | 0.588 ± 0.011 | 0.659 ± 0.010 |

Table 9: ROUGE scores measuring decoding consistency for our scheme and the non-invariant SpecInfer [34].

### D.2 Ablation and empirical analysis of drafter invariance

Here, we further justify our definition of drafter invariance by way of an ablation study that sets out to show that adopting drafter-invariant speculative decoding has a positive impact on decoding consistency across runs in practice when the draft model is changed. We also provide some salient examples to demonstrate the property's robustness.

To quantify the effect of drafter invariance on decoding consistency, we run 200 prompts from the GSM8K [7], HumanEval [6] and NaturalReasoning [48] datasets using $K = 2$ drafts. Each prompt is run twice using the same random seed. The drafts are i.i.d., but the drafter model temperature is changed from 1.0 in the first run to 0.5 in the second. We compute ROUGE scores [30] to measure the similarity of the two generated output sequences; perfect decoding consistency would mean a score of 1.0 for all of the ROUGE-1, ROUGE-2 and ROUGE-L metrics. We let the draft length be $L = 4$ and average over 4 random seeds. Results are given in table 9. Our conditionally drafter-invariant scheme givens higher similarity scores in each case compared to the non-invariant SpecInfer baseline, confirming that drafter invariance provides more consistent outputs when faced with changes to the draft model, even though our notion is not strong enough to guarantee that the outputs always remain exactly the same. Moreover, in appendix B we demonstrate a slightly modified scheme that provides what we refer to as *strong drafter invariance*, which provably gives perfect decoding consistency. However, this comes at a cost to the block efficiency, as seen in tables 3 and 4.

While the ROUGE scores from our ablation study provide a more comprehensive way to examine the real-world impact of drafter invariance, we also give a concrete example from GSM8K where non-invariant speculative decoding causes the output to diverge significantly from the original after changing the draft model, all while retaining the same random seed. We adopt the same setting as before with $K = 2$ i.i.d. drafts and the draft model temperature changing from 1.0 to 0.5 between runs, comparing against SpecInfer [34]. It should be emphasized that all forms of speculative decoding preserve the output distribution exactly; therefore, it is not the quality of outputs that is degraded but rather their stability or consistency faced with changes to the drafter. In this particular example, our scheme achieves perfect consistency between the two trials; we do not guarantee this in general, but the ROUGE scores from our ablation study demonstrate that we do perform better in this sense on average.

*Prompt:*

```
Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of
babysitting. How much did she earn?
```

*SpecInfer (not invariant), draft temperature 1.0:*

```
To determine how much Weng earned for babysitting for 50 minutes, we first need to
convert the time from minutes to hours. We know that there are 60 minutes in an
hour, so we can convert 50 minutes to hours by dividing 50 by 60:
\[
\text{Time in hours} = \frac{50}{60} = \frac{5}{6} \text{ hours}
\]
Next, we calculate the earnings by multiplying the time in hours by her hourly rate
of $12:
\[
\text{Earnings} = 12 \times \
```

*SpecInfer (not invariant), draft temperature 0.5:*

```
To determine how much Weng earned for her 50 minutes of babysitting, we need to
follow these steps:
1. Identify Weng's hourly wage.
2. Convert the babysitting time from minutes to hours.
3. Calculate the earnings based on the time worked.
First, Weng's hourly wage is $12. Since she babysat for 50 minutes, we need to
convert 50 minutes into hours. There are 60 minutes in an hour, so we can convert 50
minutes to hours by dividing 50 by 60:
\[ \text{Time in hours} = \frac{
```

*Our scheme (invariant), draft temperature 1.0:*

```
To determine how much Weng earned for 50 minutes of babysitting at a rate of $12 per
hour, we need to follow these steps:
1. Convert the time from minutes to hours.
2. Multiply the time in hours by the hourly rate.
First, we convert 50 minutes to hours. Since there are 60 minutes in an hour, we
divide 50 by 60:
\[
\frac{50}{60} = \frac{5}{6} \text{ hours}
\]
Next, we multiply the time in hours by the hourly rate of $12:
```

*Our scheme (invariant), draft temperature 0.5:*

```
To determine how much Weng earned for 50 minutes of babysitting at a rate of $12 per
hour, we need to follow these steps:
1. Convert the time from minutes to hours.
2. Multiply the time in hours by the hourly rate.
First, we convert 50 minutes to hours. Since there are 60 minutes in an hour, we
divide 50 by 60:
\[
\frac{50}{60} = \frac{5}{6} \text{ hours}
\]
Next, we multiply the time in hours by the hourly rate of $12:
```

### D.3 Synthetic Gaussian source

In this section, we provide some key derivations and details of our experimental procedure for evaluating GLS on the synthetic Gaussian source, and give more numerical results.

**Decoder target distribution.** To determine the decoder target distribution $p_{W|T}$, we first recapitulate the problem setting and the random variables involved. The Gaussian source is $A \sim \mathcal{N}(0, 1)$ while the target distribution at the encoder given $A = a$ is $p_{W|A}(\cdot \mid a) = \mathcal{N}(a, \sigma_{W|A}^2)$. Meanwhile, the side information at decoder $k$ is $T_k = A + \zeta_k$, where $\zeta_k \sim \mathcal{N}(0, \sigma_{T|A}^2)$. Since we are only analyzing one decoder individually, we will drop the $k$ subscript in what follows and more simply write $T$ and $\zeta$. To summarize, we have

$$W = A + \eta \quad \text{and} \quad T = A + \zeta$$

where $\eta$ and $\zeta$ are independent zero-mean Gaussians with variances $\sigma_\eta^2 = \sigma_{W|A}^2$ and $\sigma_\zeta^2 = \sigma_{T|A}^2$ respectively. From this, we see that $W$ and $T$ are jointly distributed as

$$\begin{pmatrix} W \\ T \end{pmatrix} \sim \mathcal{N}(0, \Sigma_{W,T}), \quad \text{where } \Sigma_{W,T} = \begin{pmatrix} \mathbb{E}[W^2] & \mathbb{E}[WT] \\ \mathbb{E}[TW] & \mathbb{E}[T^2] \end{pmatrix} = \begin{pmatrix} 1 + \sigma_\eta^2 & 1 \\ 1 & 1 + \sigma_\zeta^2 \end{pmatrix}. \qquad (19)$$

The variance of $W$ is $\sigma_W^2 = 1 + \sigma_\eta^2$ and that of $T$ is $\sigma_T^2 = 1 + \sigma_\zeta^2$. We then know that $p_{W|T}$ is a Gaussian distribution with mean and variance

$$\mu_{W|T} = \frac{T}{1 + \sigma_\zeta^2} = \frac{T}{\sigma_T^2}, \quad \sigma_{W|T}^2 = 1 + \sigma_\eta^2 - \frac{1}{1 + \sigma_\zeta^2} = \sigma_W^2 - \frac{1}{\sigma_T^2}.$$

That is, $p_{W|T}(\cdot \mid t) = \mathcal{N}(t/\sigma_T^2, \sigma_W^2 - 1/\sigma_T^2)$ as asserted in the main paper.

**MMSE estimator.** We now derive the MMSE estimator for the synthetic Gaussian source when side information is available at the decoder. To find the estimator, we assume that the encoder and decoder indices match, i.e. $W_k = W$. Recall that proposition 4 in the main paper gives a lower bound for the probability of this event. We proceed by finding the joint distribution of $A$, $W$ and $T$. In fact,

$$\begin{bmatrix} A \\ W \\ T \end{bmatrix} \sim \mathcal{N}\left(0, \begin{bmatrix} 1 & \Sigma_{A,(W,T)} \\ \Sigma_{(W,T),A} & \Sigma_{W,T} \end{bmatrix}\right), \quad \text{where } \Sigma_{(W,T),A} = \Sigma_{A,(W,T)}^T = \begin{bmatrix} \mathbb{E}[AW] \\ \mathbb{E}[AT] \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$$

and $\Sigma_{W,T}$ was found earlier in (19). Then, the MMSE estimate is

$$\hat{A} = \mathbb{E}[A \mid W, T] = \Sigma_{A,(W,T)}\Sigma_{W,T}^{-1}\begin{bmatrix} W \\ T \end{bmatrix} = \frac{\sigma_\zeta^2 W + \sigma_\eta^2 T}{\sigma_\eta^2 + \sigma_\zeta^2 + \sigma_\eta^2\sigma_\zeta^2}.$$

To conclude, given $T_k = t_k$ and $W_k = w_k$, the reconstruction output by decoder $k$ is given by

$$g(w_k, t_k) = \frac{\sigma_\zeta^2 w_k + \sigma_\eta^2 t_k}{\sigma_\eta^2 + \sigma_\zeta^2 + \sigma_\eta^2\sigma_\zeta^2}.$$

**Experiment parameters and further results.** First, we briefly outline the parameters used for the experiment. The number of samples from the prior is $N = 2^{15}$ for all tests and the source, as mentioned in the main paper, is $A \sim \mathcal{N}(0, 1)$. The conditional variance of the side information given $A$ is fixed at $\sigma_{T|A}^2 = 0.5$ throughout. We control the rate by varying $L_{\max}$, considering $L_{\max} \in \{2^1, 2^2, 2^3, 2^4, 2^5, 2^6\}$. For each $L_{\max}$, the resulting distortion is minimized over the encoder's target distribution by exploring different values of $\sigma_{W|A}^2$, selecting from $\sigma_{W|A}^2 \in \{0.01, 0.008, 0.006, 0.005, 0.003, 0.002, 0.001\}$ and choosing the best across $10^4$ trials. The distortion incurred by the best configuration is then further evaluated on $10^5$ trials. This procedure is carried out for $K \in \{1, 2, 3, 4\}$, where $K$ is the number of decoders. Finally, the entire experiment is repeated 10 times and the results are averaged to obtain those reported in table 10. The error bars show one standard error of the mean, calculated as in appendix D.1 using all 10 trials.

Running one full repetition of the experiment takes around 4 hours when performing the calculations on a Nvidia Tesla T4 GPU with 16 GB of memory. The exact same procedure is used to generate results for the baseline scheme described in the main paper, and these are shown in table 11. We also show the value of $σ_{W|A}$<sup>2</sup> that most often minimizes the distortion in each case.

| K | L_max | σ²_W\|A | Distortion (dB) | K | L_max | σ²_W\|A | Distortion (dB) |
|---|---|---|---|---|---|---|---|---|
| 1 | 2¹ | 0.008 | −9.7032 ± 0.0193 | 3 | 2¹ | 0.005 | −18.3884 ± 0.0163 |
| 1 | 2² | 0.010 | −12.7474 ± 0.0226 | 3 | 2² | 0.003 | −21.6187 ± 0.0164 |
| 1 | 2³ | 0.010 | −16.0116 ± 0.0369 | 3 | 2³ | 0.001 | −25.0515 ± 0.0213 |
| 1 | 2⁴ | 0.003 | −19.5491 ± 0.0237 | 3 | 2⁴ | 0.001 | −28.5329 ± 0.0128 |
| 1 | 2⁵ | 0.002 | −23.4012 ± 0.0132 | 3 | 2⁵ | 0.001 | −31.2575 ± 0.0161 |
| 1 | 2⁶ | 0.001 | −27.3470 ± 0.0183 | 3 | 2⁶ | 0.001 | −33.1515 ± 0.0108 |
| 2 | 2¹ | 0.010 | −15.2069 ± 0.0148 | 4 | 2¹ | 0.005 | −20.6834 ± 0.0176 |
| 2 | 2² | 0.005 | −18.3377 ± 0.0164 | 4 | 2² | 0.001 | −23.9418 ± 0.0197 |
| 2 | 2³ | 0.002 | −21.7032 ± 0.0101 | 4 | 2³ | 0.001 | −27.4313 ± 0.0106 |
| 2 | 2⁴ | 0.001 | −25.3886 ± 0.0104 | 4 | 2⁴ | 0.001 | −30.4379 ± 0.0188 |
| 2 | 2⁵ | 0.001 | −28.8619 ± 0.0169 | 4 | 2⁵ | 0.001 | −32.6616 ± 0.0106 |
| 2 | 2⁶ | 0.001 | −31.4737 ± 0.0152 | 4 | 2⁶ | 0.001 | −34.1082 ± 0.0102 |

Table 10: Results using GLS with a Gaussian source.

| K | L_max | σ²_W\|A | Distortion (dB) | K | L_max | σ²_W\|A | Distortion (dB) |
|---|---|---|---|---|---|---|---|---|
| 1 | 2¹ | 0.010 | −9.7163 ± 0.0195 | 3 | 2¹ | 0.010 | −13.8197 ± 0.0368 |
| 1 | 2² | 0.008 | −12.6968 ± 0.0273 | 3 | 2² | 0.010 | −17.4640 ± 0.0211 |
| 1 | 2³ | 0.008 | −16.0124 ± 0.0153 | 3 | 2³ | 0.010 | −21.0096 ± 0.0185 |
| 1 | 2⁴ | 0.003 | −19.5518 ± 0.0270 | 3 | 2⁴ | 0.003 | −24.6996 ± 0.0126 |
| 1 | 2⁵ | 0.001 | −23.3905 ± 0.0105 | 3 | 2⁵ | 0.001 | −28.6864 ± 0.0123 |
| 1 | 2⁶ | 0.001 | −27.3705 ± 0.0135 | 3 | 2⁶ | 0.001 | −32.0109 ± 0.0156 |
| 2 | 2¹ | 0.010 | −12.5143 ± 0.0356 | 4 | 2¹ | 0.010 | −14.6125 ± 0.0272 |
| 2 | 2² | 0.010 | −15.9916 ± 0.0205 | 4 | 2² | 0.010 | −18.3350 ± 0.0157 |
| 2 | 2³ | 0.008 | −19.4843 ± 0.0137 | 4 | 2³ | 0.008 | −21.9300 ± 0.0238 |
| 2 | 2⁴ | 0.003 | −23.1495 ± 0.0240 | 4 | 2⁴ | 0.002 | −25.5269 ± 0.0210 |
| 2 | 2⁵ | 0.001 | −27.1988 ± 0.0092 | 4 | 2⁵ | 0.001 | −29.4994 ± 0.0100 |
| 2 | 2⁶ | 0.001 | −30.7772 ± 0.0169 | 4 | 2⁶ | 0.001 | −32.7141 ± 0.0208 |

Table 11: Results using the baseline decoding scheme with a Gaussian source.

### D.4 Distributed image compression

We now give details on our distributed image compression experiments.

**Neural network architectures.** The following notations are used to denote the different layers in our networks:

1. conv($a, b, c, d, e$): A convolution layer with $a$ input features, $b$ output features, kernel size $c$, stride $d$ and input padding $e$.

2. upconv($a, b, c, d, e, f$): A transposed convolution layer with $a$ input features, $b$ output features, kernel size $c$, stride $d$, input padding $e$ and output padding $f$.

3. fc($a, b$): A fully-connected layer with input size $a$ and output size $b$.

4. do($p$): A dropout layer with dropout probability $p$.

5. cat($a, b$): Concatenates two tensors of shapes $a$ and $b$.

The network layers are enumerated in table 12 and follow the network constructions in Phan et al. [36]. The encoder's target distribution $p_{W|A}$ is taken to be a four-dimensional Gaussian with uncorrelated components, where the mean and variance of each component are generated by the encoder network from an input image. More precisely, if we let the image be $a$, the encoder network produces two embeddings $e_1(a)$ and $e_2(a)$, each in $\mathbb{R}^4$. Then, $p_{W|A}(\cdot \mid a) = \mathcal{N}(e_1(a), \mathrm{diag}(e_2(a)))$, and we arbitrarily choose $W \sim \mathcal{N}(0, 1)$ as the marginal distribution, which is also the $\beta$-VAE's prior. On the other hand, decoder $k$ is tasked with generating a reconstruction given the side information $t_k$ and an embedding $w_k \in \mathbb{R}^4$, which is selected depending on the message sent by the encoder. Rather than using the $14 \times 14$ side information image directly, we employ a projection network to extract a length-128 feature vector $e(t_k)$ before feeding this representation into the decoder network along with $w_k$ to get $\hat{a}^{(k)} = g(w_k, e(t_k))$ for $1 \le k \le K$. The final estimate $\hat{a}$ is chosen from among the $\hat{a}^{(k)}$'s such that the distortion is minimized.

The estimator network is another important component of our compression protocol, since it acts as a proxy for $p_{W|T}$. Recall from section 5.1 and its extension in appendix C that this distribution is used to select the index at the decoder; using this index, decoder $k$ picks $W_k$ from the shared list of samples taken from the prior. In practice, the estimator network takes a $14 \times 14$ side information image as its input and extracts 128-dimensional features, which are then concatenated with a sample $w \in \mathbb{R}^4$. The final part of the network is classifies whether this joint embedding comes from the joint distribution $p_{W,T}$ or the product of the marginals $p_W p_T$. Its output therefore stands in for $p_{W|T}$.

**Network loss functions.** The $\beta$-VAE is trained using the rate-distortion loss function

$$\mathcal{L}_{\mathrm{VAE}}(a, \hat{a}) = \beta(a - \hat{a}) - D_{\mathrm{KL}}[p_{W|A}(\cdot \mid a) \| p_W].$$

Note that since the marginal and conditional distributions $p_W$ and $p_{W|A}$ are both Gaussian, $D_{\mathrm{KL}}$ has a closed form. The neural estimator uses the binary cross-entropy (BCE) loss function. If we let its output as a function of side information $t$ and given sample $w$ be $h(w, t)$, the loss is

$$\mathcal{L}_{\mathrm{estimator}}(w, t) = \mathrm{BCE}(h(w, t), 1_{\{w \text{ was sampled from } p_{W|T}(\cdot \mid t)\}})$$

where $1$ is the indicator function.

**Table 12: Neural network architectures.**

| Layer | (a) Encoder |
|---|---|
| 0 | Input (1 × 28 × 28) |
| 1 | conv(1, 128, 3, 1, 1), ReLU |
| 2 | conv(128, 128, 3, 2, 1), ReLU |
| 3 | conv(128, 128, 3, 2, 1), ReLU |
| 4 | fc(6272, 512), ReLU |
| 5 | fc(512, 8) |

| Layer | (b) Decoder |
|---|---|
| 0 | Input (132) |
| 1 | fc(132, 512), ReLU |
| 2 | fc(132, 6272), ReLU |
| 3 | upconv(128, 64, 3, 2, 1, 1), ReLU |
| 4 | upconv(64, 32, 3, 2, 1, 1), do(0.5), ReLU |
| 5 | upconv(32, 1, 3, 1, 1, 0), tanh |

| Layer | (c) Projection |
|---|---|
| 0 | Input (1 × 14 × 14) |
| 1 | conv(1, 32, 3, 1, 1), ReLU |
| 2 | conv(32, 64, 3, 2, 1), ReLU |
| 3 | conv(64, 128, 3, 2, 1), ReLU |
| 4 | fc(2048, 512), ReLU |
| 5 | fc(512, 128) |

| Layer | (d) Estimator |
|---|---|
| 0 | Input (1 × 14 × 14) |
| 1 | conv(1, 32, 3, 1, 1), ReLU |
| 2 | conv(32, 64, 3, 2, 1), ReLU |
| 3 | conv(64, 128, 3, 2, 1), ReLU |
| 4 | fc(2048, 512), ReLU |
| 5 | fc(512, 128), cat(128, 4) |
| 6 | fc(132, 128), LeakyReLU |
| 7 | fc(128, 128), LeakyReLU |
| 8 | fc(128, 128), LeakyReLU |
| 9 | fc(128, 128), LeakyReLU |
| 10 | fc(128, 1), Sigmoid |

**Training and evaluation procedure.** We use the MNIST dataset [24] with the usual train-test split of 60 000 and 10 000 images respectively and batch size 64. All models are trained for 30 epochs on a Nvidia Tesla T4 GPU with 16 GB of memory using the Adam optimizer [21]. The learning rate is 10<sup>-3</sup> and we set $β_1 = 0.9$, $β_2 = 0.99$. The encoder, decoder, projection and estimator networks are trained jointly in an end-to-end manner, and we create sets of models for $β ∈ \{0.15, 0.35, 0.55, 0.75, 0.95\}$ to cover a broad range of rate-distortion tradeoffs at the encoder side. Jointly training the networks takes around 45 minutes for each $β$.

At test time, we vary $L_{\max}$ to control the rate, considering $L_{\max} \in \{2^2, 2^3, 2^4, 2^5, 2^6\}$. For each configuration, we additionally optimize over $N$, which is the number of samples from the prior, and the VAE parameter $\beta$ using a grid search where $N \in \{2^7, 2^8, 2^9, 2^{10}, 2^{11}, 2^{12}\}$ and $\beta \in \{0.15, 0.35, 0.55, 0.75, 0.95\}$. The experiment is repeated 5 times and the results averaged, with the same procedure also being followed for the baseline scheme described in the main paper. We provide error bars showing one standard error of the mean, which is again calculated as in appendix D.1 with the number of trials now being 5. Each instance of the full experiment takes approximately 6 hours to run, and this is done for $K \in \{1, 2, 3, 4\}$. Complete results are given in tables 13 and 14, where we also give the values of $N$ and $\beta$ that are most often optimal in each case.

| K | L_max | N | β | MSE | K | L_max | N | β | MSE |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2² | 2⁷ | 0.15 | 0.1027 ± 0.0002 | 3 | 2² | 2⁹ | 0.15 | 0.0791 ± 0.0000 |
| 1 | 2³ | 2⁷ | 0.15 | 0.0942 ± 0.0001 | 3 | 2³ | 2⁷ | 0.15 | 0.0738 ± 0.0002 |
| 1 | 2⁴ | 2⁷ | 0.15 | 0.0852 ± 0.0002 | 3 | 2⁴ | 2⁷ | 0.15 | 0.0694 ± 0.0001 |
| 1 | 2⁵ | 2⁷ | 0.15 | 0.0766 ± 0.0001 | 3 | 2⁵ | 2⁷ | 0.15 | 0.0660 ± 0.0001 |
| 1 | 2⁶ | 2⁷ | 0.15 | 0.0693 ± 0.0002 | 3 | 2⁶ | 2⁸ | 0.35 | 0.0599 ± 0.0002 |
| 2 | 2² | 2⁹ | 0.15 | 0.0860 ± 0.0001 | 4 | 2² | 2⁷ | 0.15 | 0.0751 ± 0.0001 |
| 2 | 2³ | 2⁷ | 0.15 | 0.0792 ± 0.0001 | 4 | 2³ | 2⁷ | 0.15 | 0.0710 ± 0.0001 |
| 2 | 2⁴ | 2⁷ | 0.15 | 0.0734 ± 0.0001 | 4 | 2⁴ | 2⁷ | 0.15 | 0.0671 ± 0.0001 |
| 2 | 2⁵ | 2⁷ | 0.15 | 0.0687 ± 0.0002 | 4 | 2⁵ | 2⁸ | 0.35 | 0.0635 ± 0.0001 |
| 2 | 2⁶ | 2⁷ | 0.35 | 0.0636 ± 0.0002 | 4 | 2⁶ | 2⁸ | 0.35 | 0.0564 ± 0.0001 |

Table 13: Results using GLS for distributed image compression on MNIST.

**More compression experiments on CIFAR-10.** To show that GLS generalizes to more complex image datasets, we provide some further results on CIFAR-10 [23] under the same setup as our MNIST experiments. The side information samples are now 16 × 16 patches uniformly selected from the left half of the 3-channel, 32 × 32 image. Results for the MSE distortion are shown in tables 15 and 16, where we vary both $K$ and $L_{\max}$. Note that the baseline and GLS compression schemes are functionally identical for $K = 1$, but as is the case on MNIST, GLS offers gains for $K > 1$. For each $K, L_{\max}$ pair, setting N = 2<sup>7</sup> and $β = 0.15$ gave the strongest results.

| K | L_max | N | β | MSE | K | L_max | N | β | MSE |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2² | 2⁷ | 0.15 | 0.1025 ± 0.0001 | 3 | 2² | 2⁷ | 0.15 | 0.0906 ± 0.0002 |
| 1 | 2³ | 2⁷ | 0.15 | 0.0937 ± 0.0002 | 3 | 2³ | 2⁷ | 0.15 | 0.0832 ± 0.0003 |
| 1 | 2⁴ | 2⁷ | 0.15 | 0.0850 ± 0.0002 | 3 | 2⁴ | 2⁷ | 0.15 | 0.0757 ± 0.0002 |
| 1 | 2⁵ | 2⁷ | 0.15 | 0.0764 ± 0.0002 | 3 | 2⁵ | 2⁷ | 0.15 | 0.0704 ± 0.0001 |
| 1 | 2⁶ | 2⁷ | 0.15 | 0.0693 ± 0.0002 | 3 | 2⁶ | 2⁷ | 0.35 | 0.0653 ± 0.0001 |
| 2 | 2² | 2⁷ | 0.15 | 0.0941 ± 0.0002 | 4 | 2² | 2⁹ | 0.15 | 0.0886 ± 0.0001 |
| 2 | 2³ | 2⁷ | 0.15 | 0.0865 ± 0.0002 | 4 | 2³ | 2⁷ | 0.15 | 0.0815 ± 0.0001 |
| 2 | 2⁴ | 2⁷ | 0.15 | 0.0783 ± 0.0002 | 4 | 2⁴ | 2⁷ | 0.15 | 0.0747 ± 0.0002 |
| 2 | 2⁵ | 2⁷ | 0.15 | 0.0718 ± 0.0002 | 4 | 2⁵ | 2⁷ | 0.15 | 0.0694 ± 0.0002 |
| 2 | 2⁶ | 2⁷ | 0.15 | 0.0669 ± 0.0001 | 4 | 2⁶ | 2⁷ | 0.35 | 0.0639 ± 0.0002 |

Table 14: Results using the baseline decoding scheme for distributed image compression on MNIST.

| K | L_max | N | β | MSE | K | L_max | N | β | MSE |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2² | 2⁷ | 0.15 | 0.1119 ± 0.0003 | 3 | 2² | 2⁷ | 0.15 | 0.0839 ± 0.0001 |
| 1 | 2³ | 2⁷ | 0.15 | 0.1054 ± 0.0002 | 3 | 2³ | 2⁷ | 0.15 | 0.0778 ± 0.0003 |
| 1 | 2⁴ | 2⁷ | 0.15 | 0.0963 ± 0.0001 | 3 | 2⁴ | 2⁷ | 0.15 | 0.0710 ± 0.0001 |
| 1 | 2⁵ | 2⁷ | 0.15 | 0.0846 ± 0.0003 | 3 | 2⁵ | 2⁷ | 0.15 | 0.0641 ± 0.0000 |
| 1 | 2⁶ | 2⁷ | 0.15 | 0.0710 ± 0.0001 | 3 | 2⁶ | 2⁷ | 0.15 | 0.0590 ± 0.0001 |
| 2 | 2² | 2⁷ | 0.15 | 0.0925 ± 0.0001 | 4 | 2² | 2⁷ | 0.15 | 0.0788 ± 0.0001 |
| 2 | 2³ | 2⁷ | 0.15 | 0.0860 ± 0.0002 | 4 | 2³ | 2⁷ | 0.15 | 0.0733 ± 0.0001 |
| 2 | 2⁴ | 2⁷ | 0.15 | 0.0787 ± 0.0003 | 4 | 2⁴ | 2⁷ | 0.15 | 0.0673 ± 0.0002 |
| 2 | 2⁵ | 2⁷ | 0.15 | 0.0698 ± 0.0003 | 4 | 2⁵ | 2⁷ | 0.15 | 0.0618 ± 0.0001 |
| 2 | 2⁶ | 2⁷ | 0.15 | 0.0616 ± 0.0002 | 4 | 2⁶ | 2⁷ | 0.15 | 0.0579 ± 0.0001 |

Table 15: Results using GLS for distributed image compression on CIFAR-10.

| K | L_max | N | β | MSE | K | L_max | N | β | MSE |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2² | 2⁷ | 0.15 | 0.1113 ± 0.0001 | 3 | 2² | 2⁷ | 0.15 | 0.0982 ± 0.0002 |
| 1 | 2³ | 2⁷ | 0.15 | 0.1048 ± 0.0002 | 3 | 2³ | 2⁷ | 0.15 | 0.0914 ± 0.0002 |
| 1 | 2⁴ | 2⁷ | 0.15 | 0.0959 ± 0.0003 | 3 | 2⁴ | 2⁷ | 0.15 | 0.0831 ± 0.0002 |
| 1 | 2⁵ | 2⁷ | 0.15 | 0.0846 ± 0.0003 | 3 | 2⁵ | 2⁷ | 0.15 | 0.0734 ± 0.0004 |
| 1 | 2⁶ | 2⁷ | 0.15 | 0.0710 ± 0.0002 | 3 | 2⁶ | 2⁷ | 0.15 | 0.0639 ± 0.0001 |
| 2 | 2² | 2⁷ | 0.15 | 0.1019 ± 0.0003 | 4 | 2² | 2⁷ | 0.15 | 0.0956 ± 0.0002 |
| 2 | 2³ | 2⁷ | 0.15 | 0.0958 ± 0.0002 | 4 | 2³ | 2⁷ | 0.15 | 0.0888 ± 0.0002 |
| 2 | 2⁴ | 2⁷ | 0.15 | 0.0867 ± 0.0003 | 4 | 2⁴ | 2⁷ | 0.15 | 0.0812 ± 0.0001 |
| 2 | 2⁵ | 2⁷ | 0.15 | 0.0767 ± 0.0001 | 4 | 2⁵ | 2⁷ | 0.15 | 0.0718 ± 0.0003 |
| 2 | 2⁶ | 2⁷ | 0.15 | 0.0659 ± 0.0002 | 4 | 2⁶ | 2⁷ | 0.15 | 0.0629 ± 0.0001 |

Table 16: Results using the baseline decoding scheme for distributed image compression on CIFAR-10.
