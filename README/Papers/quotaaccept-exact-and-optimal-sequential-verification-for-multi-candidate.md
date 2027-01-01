# QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Zhi-Kai Chen, Mo-Han Ding, Wen-Hao Guo, De-Chuan Zhan, Han-Jia Ye
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-18
> - **Identifier:** arXiv:2612.31275v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.31275v1)
> - **Ingest source:** `README/Papers/pdfs/quotaaccept-exact-and-optimal-sequential-verification-for-multi-candidate-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2612.31275v1))
> - **Source SHA-256:** `36af26e3cd9149ad021f26dff57eec92f0ab15aabfe71789f8f2d0524a49430a`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2612.31275v1) — checked the superscript in the zero threshold D° against the author TeX; single-letter indices in prose can be flat as in the PDF text layer; HTML SHA-256 `d2d618d84211227fc4dc94dbeffc5499810ad56ca921ea7bba1b2ccfe05aef0a`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [ResiSpec: Enhancing Multi-Candidate Speculative Sampling via Residual Distribution Shaping](./resispec-enhancing-multi-candidate-speculative-sampling-via-residual-distribution.md) — Compare residual mass after rejecting earlier candidates.
- [UniVer: A Unified Perspective for Multi-step and Multi-draft Speculative Decoding](./univer-a-unified-perspective-for-multi-step-and-multi-draft-speculative-decoding.md) — Compare residual mass after rejecting earlier candidates.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Greedy Multi-Path Block Verification for Faster Decoding in Speculative Sampling](./greedy-multi-path-block-verification-for-faster-decoding-in-speculative-sampling.md) — cited in references (arXiv:2602.16961)

---

# QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding

Zhi-Kai Chen<sup>1,2</sup> Mo-Han Ding<sup>3</sup> Wen-Hao Guo<sup>1,2</sup> De-Chuan Zhan<sup>1,2</sup> Han-Jia Ye<sup>1,2</sup>

<sup>1</sup> School of Artificial Intelligence, Nanjing University, China

<sup>2</sup> National Key Laboratory for Novel Software Technology, Nanjing University, China

<sup>3</sup> University of Warwick

## Abstract

Autoregressive decoding generates one token at a time, limiting the speed of language model inference. In speculative decoding, a smaller model drafts tokens, and the target model verifies them in parallel. Acceptance and correction rules preserve the target distribution. In multi-candidate speculative decoding, the draft model independently samples a group of candidates for the next token, and accepting any one of them lets decoding continue along its draft branch. We aim to maximize the probability that at least one candidate in this group is accepted when the verifier must decide on each candidate before inspecting the next. Considering all candidates jointly can require solving a multidimensional convex optimization problem at each new prefix, eroding the gains from accepting more tokens. We introduce QuotaAccept, which treats each token’s target probability as a quota shared across checks. It uses one-dimensional root finding to determine how much of each quota to reserve for later checks. We prove that QuotaAccept achieves the highest acceptance probability among all sequential verifiers that exactly preserve the target distribution. In our main SpecBench evaluation across three model pairs, QuotaAccept accepts 6.2% to 13.8% more draft tokens per round than SpecInfer. Our code is available at https://github.com/Czzzk/QuotaAccept.

## 1 Introduction

Large language models (LLMs) excel at tasks such as question answering and translation (Brown et al., 2020). However, high inference latency can limit their use in interactive applications (Pope et al., 2023). A key bottleneck is autoregressive decoding, in which the model generates one token at a time, conditioning each prediction on the prompt and previously generated tokens (Bengio et al., 2003). Generating $n$ tokens therefore requires $n$ sequential forward passes.

Speculative decoding reduces the number of forward passes through the target model while preserving its sampling distribution (Leviathan et al., 2023; Chen et al., 2023). In each round, a smaller draft model proposes a short sequence of tokens. The target model then computes the conditional probabilities of all draft tokens in parallel using a single forward pass (Vaswani et al., 2017; Stern et al., 2018). A verifier checks the tokens in order using the probabilities assigned by both models. Each round produces the accepted prefix followed by one more token, either a correction at the first rejection or a sample from the target model if the entire draft is accepted.

With one candidate per position, rejecting a token ends the round because the rest of the draft depends on it. Multi-candidate speculative decoding offers a group of alternatives for the next token (Yang et al., 2026a). In our setting, the draft model samples these candidates independently at the same prefix. Each candidate can have its own continuation, forming a tree that the target model verifies in parallel (Cai et al., 2024; Svirschevski et al., 2024). If the verifier rejects the entire group, it draws a fallback token and ends the round. Once a candidate is accepted, verification continues along its branch without another forward pass.

More candidates give the verifier more opportunities to accept a draft token. However, these opportunities are constrained by the need to preserve the target distribution. The total probability of accepting a given token across all checks therefore cannot exceed its target probability. Accepting a token more often at early checks leaves less probability available for accepting it later. Conversely, reserving more probability for later checks reduces the chance of accepting the current candidate. The challenge is to balance these effects to maximize the probability of accepting at least one candidate from the group.

A natural approach to this problem is to consider all candidates jointly and decide which one, if any, to accept. To preserve the target distribution, the verifier must coordinate its choices across all possible candidate groups. This leads to an optimal transport problem (Sun et al., 2023). Although the optimal acceptance probability can be computed efficiently (Hu et al., 2025), constructing a verifier that attains it remains computationally challenging. Recent work reformulates this problem as a multidimensional convex optimization problem (Thomas and Pal, 2026). Since the draft and target distributions change with each new prefix, the verifier must repeatedly solve such optimization problems during decoding. The resulting computational overhead can offset the speedup gained from accepting more draft tokens.

Can we simplify this optimization by making acceptance decisions sequentially? A sequential verifier decides whether to accept each candidate before inspecting the next (Miao et al., 2024; Sun et al., 2023). Since the candidates are sampled independently, the next candidate still follows the original draft distribution after any sequence of rejections. This property allows us to bound how much of each token’s target probability later checks can use without considering all possible candidate combinations. How much probability should the verifier reserve for these later checks to maximize the chance of accepting a candidate from the group?

We introduce QuotaAccept, an exact and optimal sequential verifier. It treats each token’s target probability as a shared quota and works backward from the last check to determine how much to reserve for later checks (Figure 1). We prove that QuotaAccept maximizes group acceptance probability among all exact sequential verifiers, including those that use the full history of rejected candidates. All QuotaAccept thresholds are determined by a single scalar, the fallback probability. Computing these thresholds therefore reduces to a one-dimensional root-finding problem. Finally, we prove that applying QuotaAccept along the branches of a fixed-shape draft tree preserves the target model’s distribution over complete sequences under our sampling protocol (Section 5.1).

We find that the gap between optimal sequential and optimal joint verification is small in practice. In our main SpecBench evaluation (Xia et al., 2024) across three model pairs, QuotaAccept falls only 0.29 to 1.11 percentage points short of the joint optimum in average first-step acceptance probability (Table 2). Meanwhile, verification accounts for approximately 1% of the end-to-end generation time (Table 4). This combination of high acceptance and low verification cost translates into throughput improvements of 2.77% on OLMo 2, 2.42% on Llama 3, and 3.89% on OPT over K-SEQ, the fastest baseline (Table 1).

We summarize our three contributions below.

- We propose QuotaAccept, a sequential verifier that allocates each token’s target probability across checks. A single scalar equation determines all acceptance thresholds.
- We prove that QuotaAccept maximizes group acceptance probability among all exact sequential verifiers and preserves the target sequence distribution under our draft-tree protocol.
- We quantify the gap between optimal sequential and joint acceptance rates and measure verification cost and end-to-end throughput across three model pairs at two temperatures.

## 2 Related Work

**Single-candidate speculative decoding.** The draft model proposes a single continuation, and the target model verifies it in one pass (Leviathan et al., 2023; Chen et al., 2023). The standard verifier checks tokens in order and samples a correction at the first rejection. The round ends because the rest of the draft depends on the rejected token. Block verification uses the entire draft to decide how long a prefix to accept (Sun et al., 2025), but each position still offers only one candidate.

**Multi-candidate speculative decoding.** A draft tree can offer several candidates for the next token at the same prefix (Yang et al., 2026a). SpecInfer organizes continuations proposed by small draft models into a token tree (Miao et al., 2024). Medusa combines predictions from additional decoding heads to form candidate paths (Cai et al., 2024). SpecExec builds its tree from the most probable continuations under the draft model (Svirschevski et al., 2024). The target model verifies all branches in parallel, allowing the verifier to accept another candidate after a rejection.

**Optimal verification at a tree node.** How often can a verifier accept one of these candidates while preserving the target distribution? When the verifier sees all candidates at once, SpecTr formulates this problem as optimal transport (Sun et al., 2023). Transport duality gives an efficient way to compute the optimal acceptance probability (Hu et al., 2025). Constructing a verifier that attains this bound can be computationally expensive. To reduce this cost, IS-LP uses a truncated linear program to select one candidate from each pair (Khisti et al., 2025). This pairwise approximation need not attain the optimal acceptance probability. Sequential verifiers decide whether to accept each candidate before seeing the next. K-SEQ, for example, applies the same scaled likelihood-ratio test at every check (Sun et al., 2023). For i.i.d. candidates, we derive a tight upper bound on group acceptance for all exact sequential verifiers, including those that use the full history of rejections. QuotaAccept attains this bound by computing position-specific thresholds once per node and testing each candidate in constant time.

## 3 Preliminaries

Fix a prefix $h$ and a vocabulary $V$. Let $p(y) = P_{\text{target}}(y ∣ h)$ and $q(y) = P_{\text{draft}}(y ∣ h)$ denote the target and draft probabilities of the next token. A verifier is *exact* if its output $Z$ satisfies $\Pr(Z = y) = p(y)$ for every $y ∈ V$.

**Single-candidate speculative decoding.** Given $X ∼ q$, the verifier accepts $X$ with probability $a(X)$. It emits $X$ on acceptance and draws a correction from $p_{\text{corr}}$ on rejection (Leviathan et al., 2023; Chen et al., 2023). The single-step rule uses

$$
a(X) = \min\left\{1, \frac{p(X)}{q(X)}\right\}, \qquad p_{\text{corr}}(y) = \frac{[p(y) - q(y)]_+}{\sum_{v \in V} [p(v) - q(v)]_+}, \tag{1}
$$

where $[t]_+ = \max\{t, 0\}$. Acceptance contributes $\min\{p(y), q(y)\}$ to the probability of emitting $y$, and correction supplies the remaining $[p(y) - q(y)]_+$. Together they give $p(y)$. The overall acceptance probability is

$$
\beta_1 = \mathbb{E}_{X \sim q}[a(X)] = \sum_{y \in V} \min\{p(y), q(y)\}. \tag{2}
$$

This is the maximum agreement probability over all couplings of $p$ and $q$ (Levin and Peres, 2017, Proposition 4.7). Distillation (Zhou et al., 2024) and online adaptation (Liu et al., 2024) aim to increase the overlap by bringing $q$ closer to $p$.

**Multi-candidate speculative decoding.** Given $h$, we draw $b$ candidates $X_1, …, X_b$ independently from $q$ for the same position and retain duplicates. Alternatives include sampling without replacement (Jeon et al., 2024) and drawing from a sparse joint distribution (Sun et al., 2024). Independence ensures that the next candidate still has law $q$ after any sequence of rejections. A sequential verifier $π$ decides whether to accept *Xj* using only $X_1, …, X_j$ and independent private randomness $U$. If check $j$ is the first to accept (event *Aj*), the verifier emits *Xj* and follows its branch. If all checks fail (event $T_{b+1}$), it draws a fallback token and ends the round. The fallback distribution may depend on the entire group and $U$. List-level coupling measures whether the output matches any candidate (Rowan et al., 2025). We count only decisions that continue along a draft branch, so a matching fallback still counts as a rejection.

We maximize the probability of accepting a candidate from the group while preserving the target distribution,

$$
\max_{\pi\ \text{sequential}} \beta(\pi) = \sum_{j=1}^{b} \Pr_\pi(A_j) \qquad \text{subject to} \qquad \Pr_\pi(Z = y) = p(y), \quad y \in V. \tag{3}
$$

## 4 Motivation

After an early rejection, the verifier can accept another candidate and follow its branch using the same target pass. What makes later candidates harder to accept? Consider SpecInfer’s recursive rejection sampling (Miao et al., 2024) with independent draws from $q$ at a fixed prefix.

**Residual drift.** After each rejection, SpecInfer updates the current target distribution using Eq. (1). The next check uses this residual distribution, while the next candidate still follows $q$. We measure this *residual drift* (Chen et al., 2026b) by the total variation distance between the target at each check and $q$. At a fixed prefix, this distance equals the rejection probability given that the check is reached.

**Early exhaustion of target probabilities.** An exact verifier must divide each token’s target probability among the checks and fallback,

$$
\underbrace{\sum_{j=1}^{b} \Pr(A_j, X_j = y)}_{\text{acceptance}} + \underbrace{\Pr(T_{b+1}, Z = y)}_{\text{fallback}} = p(y).
$$

Figure 1: QuotaAccept in multi-candidate speculative decoding. (a) Position-specific thresholds determine how much of each token’s target probability goes to each check and how much remains for fallback. (b) With two candidates, the gain in acceptance at the second check outweighs the loss at the first. (c) The target model verifies the tree in one pass. At each visited node, QuotaAccept tests the children in draw order and follows the first child it accepts.

SpecInfer assigns $\min\{p(y), q(y)\}$ to accepting $y$ at the first check. When $p(y) ≤ q(y)$, this exhausts $p(y)$. The draft still proposes $y$ with probability $q(y)$, but no later check can accept it.

Viewing $p(y)$ as a shared *quota* suggests reserving some of it for later checks. A later check can use this quota only if the verifier reaches it and the candidate is $y$. Reserving too much may sacrifice an early acceptance without gaining one later. How much of each token’s quota should we reserve to maximize group acceptance?

## 5 QuotaAccept: Optimal Sequential Verification

QuotaAccept tests candidates in draw order against the same $p$, lowering the thresholds at each check (Figure 1a). Its thresholds allocate each token’s quota $p(y)$ backward, reserving as much as later checks can use. In Figure 1b, the second check gains more acceptance probability than the first loses, reducing fallback. In Figure 1c, the verifier rejects $X_1$, accepts $X_2$, and follows its branch.

### 5.1 Sequential Verification

The target model verifies a fixed-shape draft tree in a single forward pass. At each node with prefix $h$, the draft model independently samples candidates from $q(· ∣ h)$, retaining duplicates. Since reaching a node depends only on its ancestors’ candidates and verification decisions, its candidates remain i.i.d. upon arrival. Under this protocol, applying an exact verifier with fresh, independent randomness at each node preserves the target sequence distribution (Lemma 21 in Appendix G).

We therefore focus on a single node with $b$ i.i.d. candidates $X_1, …, X_b ∼ q$. Our optimality result covers all exact sequential verifiers, including those that adapt to previously rejected candidates (Appendix A).

**Definition 1** (Sequential verifier). A *sequential verifier* knows $p, q, b$ and has private randomness $U$ independent of the candidates. Until it accepts a candidate, it *tests* each $X_j$ in order using only $(X_1, …, X_j, U)$. It emits the first accepted candidate or, if all are rejected, a *fallback* token whose law may depend on $(X_1, …, X_b, U)$. It is *exact* if its output has law $p$. Its acceptance probability is $β = 1 - x$, where $x$ is the probability of fallback. A fallback matching a candidate does not count as acceptance.

### 5.2 The Rule

**The quota bound.** How much of $p(y)$ can we reserve for positions $j, …, b$? For an exact sequential verifier, let $c_j$ be the probability of testing $X_j$ and $m_j(y)$ the probability of accepting $y$ at position $j$. Exactness requires $∑_i m_i(y) ≤ p(y)$. Whether the verifier reaches $j$ depends only on earlier candidates and $U$. Since $X_j$ is independent of both, $m_j(y) ≤ c_j q(y)$. Let $\bar{D}_j = ∑_{i=j}^{b} c_i$ be the expected number of tests in this suffix, with $\bar{D}_{b+1} = 0$. For all $j, y$, we obtain (Lemma 10)

$$
\sum_{i \ge j} m_i(y) \le \min\{p(y), \bar{D}_j q(y)\}. \tag{4}
$$

**Allocating the quota.** We want later checks to use as much of each quota as (4) allows. We therefore seek a rule that attains this bound for every suffix and token. Write *Dj* for the rule’s value of D<sup>¯</sup>${}_{j}$, so $c_j = D_j - D_{j+1}$. Subtracting the equality at $j + 1$ from that at $j$ isolates the share of check $j$. If a tested *Xj* = y is accepted with probability *aj*(y), then

$$
c_j q(y) a_j(y) = \min\{p(y), D_j q(y)\} - \min\{p(y), D_{j+1} q(y)\}. \tag{5}
$$

To recover the conditional acceptance probability, we divide by $c_j q(y)$, the probability of testing $X_j$ and seeing $y$. With $r(y) = p(y)/q(y)$ for $q(y) > 0$ and $[z]_+ = \max\{z, 0\}$, this gives

$$
a_j(y) = \min\left\{1, \frac{[r(y) - D_{j+1}]_+}{D_j - D_{j+1}}\right\}. \tag{6}
$$

For $r(y) ≤ D_{j+1}$, later checks can use all of $p(y)$, so check $j$ rejects $y$. For $r(y) ≥ D_j$, checks $j, …, b$ can accept at most $D_j q(y) ≤ p(y)$ of $y$, so check $j$ accepts $y$; in between, acceptance rises linearly. The expected test counts $D_j$ and $D_{j+1}$ thus act as thresholds on the ratio $r(y)$. These thresholds decrease with $j$, while those of recursive rejection sampling (RRS) in SpecInfer (Miao et al., 2024) increase (Appendix E).

**Fallback.** To preserve $p$, fallback must supply the mass left after acceptance. Setting $j = 1$ in (4) with equality assigns $\min\{p(y), D_1 q(y)\}$ to acceptance. If all checks fail, we therefore sample from

$$
p'(y) \propto [p(y) - D_1 q(y)]_+. \tag{7}
$$

If $x = 0$, fallback never occurs and $p'$ is arbitrary. Theorem 3 shows that this fallback restores $p$ exactly (Appendix C).

### 5.3 Choosing the Thresholds

The thresholds must reproduce the test probabilities $c_j = D_j - D_{j+1}$ used in (5). We can enforce this by summing (4) over tokens. For a suffix with $D$ expected tests, the acceptance bound $Ψ(D)$ and the excess above the quotas $φ(D) = D - Ψ(D)$ are

$$
\Psi(D) = \sum_y \min\{p(y), D q(y)\}, \tag{8}
$$

$$
\varphi(D) = \sum_y [D q(y) - p(y)]_+. \tag{9}
$$

To relate this bound to $x$, observe that every run reaching $j$ either accepts in the suffix or falls back. The suffix therefore accounts for acceptance probability $c_j - x ≤ Ψ(\bar{D}_j)$. Substituting $c_j = \bar{D}_j - \bar{D}_{j+1}$ gives

$$
\varphi(\bar{D}_j) \le x + \bar{D}_{j+1}, \qquad j = 1, \ldots, b, \tag{10}
$$

for every exact sequential verifier (Lemma 10). Attaining each token’s bound requires equality in (10). There are no tests after $b$, and the first test is certain, so our thresholds must satisfy

$$
\varphi(D_j) = x + D_{j+1}, \qquad j = 1, \ldots, b, \qquad D_{b+1} = 0, \qquad D_1 - D_2 = 1. \tag{11}
$$

**Solving for $x$.** Each threshold depends on how much the later checks will use: check $j$ leaves tokens with $r(y) ≤ D_{j+1}$ to them. We therefore start from the last check: for a trial fallback probability $x$, we set $D_{b+1}(x) = 0$ and compute the thresholds backward from $j = b$ to $1$. We invert $φ$ on its strictly increasing part, taking $φ^{-1}(0)$ to be its largest zero (Lemma 6). To ensure that the first candidate is always tested, we choose $x ∈ [0, 1]$ so that $Γ(x) = 0$, where

$$
D_j(x) = \varphi^{-1}\left(x + D_{j+1}(x)\right), \tag{12}
$$

$$
\Gamma(x) = D_1(x) - D_2(x) - 1. \tag{13}
$$

**Proposition 2** (Thresholds). $Γ$ is continuous and strictly increasing on $[0, 1]$ with $Γ(0) ≤ 0 ≤ Γ(1)$, so it has a unique root $x_{\mathrm{QA}}$. The thresholds $D_j = D_j(x_{\mathrm{QA}})$ solve (11) with $x = x_{\mathrm{QA}}$ and satisfy $D_1 > ⋯ > D_b > 0$.

Appendix B proves Proposition 2. With $b = 1$, there is no later check to reserve quota for. Then $D_1 = 1$ gives the single-step rule and $x_{\mathrm{QA}} = \mathrm{TV}(p, q) = ∑_y [p(y) - q(y)]_+$, the total variation distance (Appendix B).

Using $x$ as the unknown also serves two later steps. It is the quantity we minimize, so the optimality proof below compares a smaller $x$ through the same backward recursion; and every trial $x$ satisfies all of (11) except $D_1 - D_2 = 1$, so for an approximate root a corrected fallback restores exactness (Appendix F.1).

### 5.4 Exactness and Optimality

To verify the allocation in (5), we check that QuotaAccept reaches each position with the predicted probability.

**Theorem 3** (Exactness). For all $p, q$ and $b ≥ 1$, QuotaAccept emits a token with law $p$. It tests $X_j$ with probability $D_j - D_{j+1}$ and accepts a candidate from the group with probability $β_{\mathrm{QA}} = 1 - x_{\mathrm{QA}} = Ψ(D_1)$.

*Proof sketch.* We track the probability left after each check. Set $c_j = D_j - D_{j+1}$ for $j ≤ b$ and $c_{b+1} = x_{\mathrm{QA}}$. Then (11) and $Ψ(0) = 0$ give $Ψ(D_j) = c_j - x_{\mathrm{QA}}$ for $j ≤ b + 1$. If check $j$ is reached with probability *cj*, summing (5) over $y$ gives $Ψ(D_j) - Ψ(D_{j+1}) = c_j - c_{j+1}$. This leaves $c_{j+1}$ for the next check or fallback, proving the test probabilities by induction from $c_1 = 1$.

To recover the output law, sum (5) over $j$. The terms telescope to $\min\{p, D_1 q\}$, and fallback adds $x_{\mathrm{QA}} p' = [p - D_1 q]_+$, giving $p$.

QuotaAccept fixes its thresholds in advance. Could a verifier accept more often by adapting to the identities of rejected candidates?

**Theorem 4** (Optimality). Every exact sequential verifier, including those whose decisions depend on rejected candidates or private randomness, has $β ≤ β_{\mathrm{QA}}$.

*Proof idea.* A lower fallback probability would force fewer expected tests in every suffix. Indeed, suppose $x < x_{\mathrm{QA}}$. Working backwards from D<sup>¯</sup>${}_{b+1}$ = D${}_{b+1}$ = 0, (10) gives φ(D<sup>¯</sup>${}_{j}$) ≤ x + D<sup>¯</sup>${}_{j+1}$ &lt; x${}_{QA}$ + D${}_{j+1}$ = φ(D${}_{j}$), so D<sup>¯</sup>${}_{j}$ &lt; D${}_{j}$. At $j = 1$ this implies 1 - x ≤ Ψ(D<sup>¯</sup>${}_{1}$) ≤ Ψ(D${}_{1}$) = 1 - x${}_{QA}$, a contradiction.

The bound applies to RRS and to K-SEQ (Sun et al., 2023) with an admissible scale $γ$ (Appendix E). Seeing all candidates lets a verifier attain the optimal acceptance probability $β_{\mathrm{optimal}}$ (Hu et al., 2025). Thus $\max\{β_{\mathrm{RRS}}, β_{\mathrm{KSEQ}}\} ≤ β_{\mathrm{QA}} ≤ β_{\mathrm{optimal}}$, and either inequality can be strict for $b ≥ 2$ (Proposition 12). Appendices C and D prove Theorems 3 and 4.

### 5.5 Computation

Algorithm 1 summarizes the rule. Since verification follows one path, we compute thresholds only at visited internal nodes. At each, sorting costs $O(|V| \log |V|)$, bisection $O(b \log |V| \log(1/ϵ))$, and each test $O(1)$ (Appendix F). Using the upper

**Algorithm 1** QuotaAccept at one node. The verifier tests candidates in order using position-specific thresholds. If all are rejected, it samples a fallback token from the remaining quota.

**Input:** laws $p$, $q$; candidates $X_1, …, X_b \overset{\text{iid}}{∼} q$ in draw order  
**Output:** a token with law $p$

1. sort $r(y)$ for $q(y) > 0$ and form prefix sums of $p, q$
2. $x_{\mathrm{QA}} \leftarrow$ root of $Γ$ on $[0, 1]$ ▷ Eq. (13)
3. $D_{b+1} \leftarrow 0$; **for** $j = b, …, 1$: $D_j \leftarrow φ^{-1}(x_{\mathrm{QA}} + D_{j+1})$
4. **for** $j = 1, …, b$ **do**
5. $a \leftarrow \min\{1, [r(X_j) - D_{j+1}]_+ / (D_j - D_{j+1})\}$
6. with probability $a$: **return** $X_j$ ▷ accept
7. **end for**
8. **return** $Y ∼ p' \propto [p - D_1 q]_+$ ▷ fallback

endpoint of a bisection interval of width $ϵ$ with the corrected fallback in Appendix F.1 preserves exactness and reduces acceptance by at most $ϵ$. Our implementation avoids most of this work. One $O(|V|)$ pass groups tokens into buckets by $r$, from which we obtain intervals containing $x_{\mathrm{QA}}$ and every *Dj*; a test needs the exact thresholds only when its uniform falls inside the corresponding interval. When the remaining candidates are all the same token $y$ and $r(y) ≥ \min\{1, D_b^+\}$, where D${}_{b}$<sup>+</sup> is the upper end of the interval for *Db*, we accept $y$ directly. Both steps leave the output law unchanged (Appendix F.2).

## 6 Experiments

### 6.1 Experimental setup

**Data and models.** We use the first-turn prompts from SpecBench (Xia et al., 2024), covering dialogue, translation, summarization, mathematical reasoning, question answering, and retrieval-augmented generation. We evaluate draft and target pairs from OLMo 2 (OLMo Team et al., 2025), Llama 3 (Grattafiori et al., 2024), and OPT (Zhang et al., 2022). Table 1 gives the model sizes.

**Baselines.** SpecInfer (Miao et al., 2024) updates the target distribution after each rejection. K-SEQ (Sun et al., 2023) uses one scale for all checks in a group. IS-LP (Khisti et al., 2025) selects a candidate through a sequence of pairwise comparisons using a truncated linear program. We run all four verifiers in the same decoding engine and measure speedup over target-only autoregressive decoding (AR) for each model and temperature.

**Implementation detail.** Each round uses a fixed tree with branching factors $(4, 2, 1, 1)$. The draft model samples four root candidates independently and two continuations per candidate. Each continuation extends for two more steps, giving eight paths of length four. After an acceptance, we retain all paths matching the accepted prefix. We generate 64 tokens per prompt at batch size one on a single RTX PRO 6000, with both models at $T = 1.0$ or both at $T = 0.7$. Appendix H describes the implementation and timing protocol.

**Metrics.** We divide the number of output tokens by total wall time, including prefill, to obtain throughput. Accept length $L$ is the mean number of draft tokens accepted per round, excluding fallback and bonus tokens. At each prompt’s first node, we compare each method’s acceptance probability $β$ with the optimal value $β_{\mathrm{optimal}}$ in Eq. (17) (Hu et al., 2025).

Table 1: End-to-end performance on SpecBench with a fixed $(4, 2, 1, 1)$ draft tree. Throughput (tok/s) includes prefill, and $×$AR denotes speedup over target-only autoregressive decoding. Accept length ($L$) is the mean number of draft tokens accepted per round. Bold marks the best result for each model pair and temperature.

| $T$ | Method | OLMo 2 (1B→13B) tok/s | $×$AR | Accept length | Llama 3 (1B→8B) tok/s | $×$AR | Accept length | OPT (125M→13B) tok/s | $×$AR | Accept length |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | AR | 42.87 | 1.00 | – | 68.34 | 1.00 | – | 47.14 | 1.00 | – |
| | SpecInfer (Miao et al., 2024) | 62.96 | 1.47 | 2.59 | 71.72 | 1.05 | 2.88 | 77.12 | 1.64 | 1.92 |
| | K-SEQ (Sun et al., 2023) | 63.76 | 1.49 | 2.66 | 72.83 | 1.07 | 2.97 | 79.89 | 1.69 | 2.05 |
| | IS-LP (Khisti et al., 2025) | 62.67 | 1.46 | 2.67 | 71.97 | 1.05 | 3.02 | 70.73 | 1.50 | 1.72 |
| | QuotaAccept (Ours) | **65.53** | **1.53** | **2.77** | **74.59** | **1.09** | **3.06** | **83.00** | **1.76** | **2.19** |
| 0.7 | AR | 42.88 | 1.00 | – | 68.34 | 1.00 | – | 47.14 | 1.00 | – |
| | SpecInfer | 62.77 | 1.46 | 2.59 | 72.58 | 1.06 | 2.93 | 84.01 | 1.78 | 2.21 |
| | K-SEQ | 63.43 | 1.48 | 2.65 | 72.85 | 1.07 | 2.97 | 85.93 | 1.82 | 2.32 |
| | IS-LP | 62.59 | 1.46 | 2.67 | 72.08 | 1.05 | 3.03 | 82.17 | 1.74 | 2.22 |
| | QuotaAccept (Ours) | **64.46** | **1.50** | **2.71** | **74.12** | **1.08** | **3.04** | **87.77** | **1.86** | **2.40** |

Table 2: First-step acceptance on SpecBench with both models at $T = 1.0$. For each method, we report the probability $β$ of accepting one of $b = 4$ independent candidates and the gap $β_{\mathrm{optimal}} - β$ in percentage points (pp). We average both over prompts before rounding. Bold and underline mark the best and second-best methods.

| Model pair | SpecInfer $β$ (%) | Gap (pp) | K-SEQ $β$ (%) | Gap (pp) | IS-LP $β$ (%) | Gap (pp) | QuotaAccept (Ours) $β$ (%) | Gap (pp) | Optimal $β_{\mathrm{optimal}}$ (%) |
|---|---|---|---|---|---|---|---|---|---|
| OLMo 2 (1B→13B) | 79.75 | 4.67 | 81.41 | 3.01 | 83.10 | 1.32 | **83.87** | **0.55** | 84.42 |
| Llama 3 (1B→8B) | 71.80 | 3.50 | 73.13 | 2.18 | 74.50 | 0.80 | **75.02** | **0.29** | 75.31 |
| OPT (125M→13B) | 81.48 | 7.61 | 84.18 | 4.90 | 70.50 | 18.58 | **87.97** | **1.11** | 89.08 |

### 6.2 Main results

**End-to-end performance.** At $T = 1.0$, QuotaAccept achieves the highest throughput and accept length on all three pairs (Table 1). Compared with SpecInfer, it accepts 6.8% more draft tokens per round on OLMo 2, 6.2% more on Llama 3, and 13.8% more on OPT. Against the fastest baseline, K-SEQ, the gains in $L$ are 4.07%, 3.04%, and 6.48%. The corresponding gains in end-to-end throughput are 2.77%, 2.42%, and 3.89%. All three paired 95% confidence intervals for throughput gains exclude zero (Table 5).

**Optimality gap.** Since QuotaAccept attains the sequential optimum (Theorem 4), $β_{\mathrm{optimal}} - β_{\mathrm{QA}}$ measures how much acceptance probability is lost by deciding sequentially. At $T = 1.0$, QuotaAccept comes closest to $β_{\mathrm{optimal}}$ on all three model pairs (Table 2). Its mean gap is 0.55 percentage points on OLMo 2 and 0.29 on Llama 3, compared with 1.32 and 0.80 for IS-LP, the closest baseline on both pairs. On OPT, the closest baseline is K-SEQ with a gap of 4.90 percentage points. QuotaAccept narrows this gap to 1.11.

**Consistency check.** Table 2 computes $β$ from each method’s acceptance law. To check that the implementations used in our runs attain these values and remain lossless, we call every verifier 1,000 times at each of the 480 first nodes, each time with four fresh candidates from $q$. The measured acceptance rates match $β$ to within 0.06 percentage points, and none of the twelve $χ^2$ tests of the emitted tokens against the target law rejects at the 1% level (Table 3; details in Appendix H.4).

Table 3: Consistency check at the 480 first nodes in Table 2 ($T = 1.0$, $b = 4$, 1,000 calls per verifier per node). Entries show empirical minus theoretical acceptance rates in percentage points. All 95% intervals include zero. Parentheses give $p$-values from $χ^2$ tests of emitted tokens against the target law.

| Model | SpecInfer | K-SEQ | IS-LP | QuotaAccept |
|---|---|---|---|---|
| OLMo 2 | +0.04 (0.19) | +0.03 (0.15) | −0.04 (0.32) | −0.01 (0.62) |
| Llama 3 | −0.03 (0.76) | +0.02 (0.37) | −0.01 (0.99) | +0.00 (0.42) |
| OPT | +0.03 (0.76) | +0.06 (0.80) | +0.05 (0.04) | +0.01 (0.59) |

**Solver overhead.** SpecInfer applies the standard speculative sampling rule recursively without a numerical solver. K-SEQ solves for a shared scale $γ$, IS-LP solves a truncated linear program for pairwise selection, and QuotaAccept solves for position-specific thresholds $D_j$. To estimate the overhead of using a solver during verification, we compare each method with SpecInfer on the same draft tree shape. We divide the increase in mean verification time per round $Δ t$ by the gain in accept length $Δ L$ to obtain the extra time per additional accepted draft token (Table 4).

QuotaAccept adds 0.25, 0.32, and 0.25 ms per round on OLMo 2, Llama 3, and OPT, respectively. It has the lowest $Δ t/Δ L$ on all three pairs. On OPT, it costs 0.02 ms more per round than K-SEQ but doubles the gain in $L$ (0.27 vs. 0.13). Each additional accepted token thus costs 0.93 ms for QuotaAccept and 1.76 ms for K-SEQ.

Table 4: Solver overhead on SpecBench. Round reports full verification time per round. Decode and Total give its shares of decoding and end-to-end time. $Δ t/Δ L$ measures extra verification time per additional draft token accepted relative to SpecInfer. A dash indicates no gain in $L$. Bold marks column minima per model pair.

| Model | Method | Round (ms) | Decode (%) | Total (%) | $Δ t/Δ L$ (ms/token) |
|---|---|---|---|---|---|
| OLMo 2 | K-SEQ | 0.52 | 0.99 | 0.92 | 4.39 |
| | IS-LP | 1.56 | 2.93 | 2.73 | 18.15 |
| | QuotaAccept (Ours) | **0.46** | **0.88** | **0.82** | **1.39** |
| Llama 3 | K-SEQ | 0.56 | 1.12 | 1.06 | 3.93 |
| | IS-LP | 1.83 | 3.53 | 3.36 | 11.52 |
| | QuotaAccept (Ours) | **0.53** | **1.05** | **1.00** | **1.77** |
| OPT | K-SEQ | **0.43** | **1.23** | **1.15** | 1.76 |
| | IS-LP | 0.88 | 2.50 | 2.35 | – |
| | QuotaAccept (Ours) | 0.45 | 1.28 | 1.19 | **0.93** |

### 6.3 Temperature ablation

Lowering both temperatures to 0.7 increases QuotaAccept’s throughput on OPT by 5.75%, from 83.00 to 87.77 tokens/s, while throughput drops by 1.63% on OLMo 2 and 0.62% on Llama 3. On OPT, K-SEQ also speeds up, narrowing QuotaAccept’s lead from 3.89% to 2.14%. At $T = 0.7$, the gains over K-SEQ are 1.61% on OLMo 2 and 1.75% on Llama 3.

On Llama 3 at $T = 0.7$, IS-LP has a slightly smaller gap to $β_{\mathrm{optimal}}$ than QuotaAccept (0.159 vs. 0.165 percentage points). Their accept lengths are 3.03 and 3.04 tokens per round, respectively. QuotaAccept generates 2.84% more tokens per second than IS-LP.

## 7 Conclusion

QuotaAccept treats each token’s target probability as a quota shared across the checks in a candidate group. Its position-specific thresholds preserve the target model’s output distribution and maximize the probability of accepting a candidate among exact sequential verifiers. Across three model pairs and two temperatures on SpecBench, QuotaAccept achieves the highest accept length and end-to-end throughput among the four verifiers. Its advantage over K-SEQ comes primarily from completing generation in fewer rounds.

## Limitations

Our guarantees for fixed draft trees may not extend to adaptive trees (Li et al., 2024a; Wang et al., 2025). Maximizing acceptance at a single node does not guarantee faster generation. The cost of drafting and verification can outweigh the savings from fewer target model passes (Yan et al., 2025). Our measurements cover one tree shape, one GPU, batch size one, and one base seed. The paired intervals quantify variation across prompts only.

## References

- Yoshua Bengio, Réjean Ducharme, Pascal Vincent, and Christian Jauvin. 2003. A neural probabilistic language model. *Journal of Machine Learning Research*, 3:1137–1155.
- Ondřej Bojar, Christian Buck, Christian Federmann, Barry Haddow, Philipp Koehn, Johannes Leveling, Christof Monz, Pavel Pecina, Matt Post, Herve Saint-Amand, Radu Soricut, Lucia Specia, and Aleš Tamchyna. 2014. Findings of the 2014 Workshop on Statistical Machine Translation. In *Proceedings of the Ninth Workshop on Statistical Machine Translation*, pages 12–58, Baltimore, Maryland, USA. Association for Computational Linguistics.
- Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel Ziegler, Jeffrey Wu, Clemens Winter, and 12 others. 2020. Language models are few-shot learners. In *Advances in Neural Information Processing Systems*, volume 33, pages 1877–1901. Curran Associates, Inc.
- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 5209–5235. PMLR.
- Jaeyoung Cha, Hanseul Cho, and Chulhee Yun. 2026. Layer verification accelerates speculative tree decoding. In *ICML 2026 Workshop on Resource-Adaptive Foundation Model Inference*.
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. *Preprint*, arXiv:2302.01318.
- Zhi-Kai Chen, Jun-Peng Jiang, Han-Jia Ye, and De-Chuan Zhan. 2025. Hawk: Leveraging spatial context for faster autoregressive text-to-image generation. In *Advances in Neural Information Processing Systems*, volume 38, pages 139275–139298. Curran Associates, Inc.
- Zhi-Kai Chen, Song-Yan Li, De-Chuan Zhan, and Han-Jia Ye. 2026a. SchemaFill: Efficient LLM tool calling via slot-parallel speculative decoding. *Preprint*, arXiv:2610.07086.
- Zhi-Kai Chen, Jun-Jie Tao, Wei-Xiang Mao, De-Chuan Zhan, and Han-Jia Ye. 2026b. ResiSpec: Enhancing multi-candidate speculative sampling via residual distribution shaping. *Preprint*, arXiv:2608.24411.
- Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. 2024. Sequoia: Scalable and robust speculative decoding. In *Advances in Neural Information Processing Systems*, volume 37, pages 129531–129563. Curran Associates, Inc.
- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. *Preprint*, arXiv:2110.14168.
- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, Amy Yang, Angela Fan, Anirudh Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, Archie Sravankumar, Artem Korenev, Arthur Hinsvark, et al. 2024. The Llama 3 herd of models. *Preprint*, arXiv:2407.21783.
- Zhenyu He, Zexuan Zhong, Tianle Cai, Jason Lee, and Di He. 2024. REST: Retrieval-based speculative decoding. In *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 1582–1595. Association for Computational Linguistics.
- Zhengmian Hu and Heng Huang. 2024. Accelerated speculative sampling based on tree Monte Carlo. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 19216–19251. PMLR.
- Zhengmian Hu, Tong Zheng, Vignesh Viswanathan, Ziyi Chen, Ryan Rossi, Yihan Wu, Dinesh Manocha, and Heng Huang. 2025. Towards optimal multidraft speculative decoding. In *The Thirteenth International Conference on Learning Representations*, pages 3181–3203.
- Kaixuan Huang, Xudong Guo, and Mengdi Wang. 2025. SpecDec++: Boosting speculative decoding via adaptive candidate lengths. In *Second Conference on Language Modeling*.
- Wonseok Jeon, Mukul Gagrani, Raghav Goel, Junyoung Park, Mingu Lee, and Christopher Lott. 2024. Recursive speculative decoding: Accelerating LLM inference via sampling without replacement. In *ICLR 2024 Workshop on Large Language Model Agents*.
- Vladimir Karpukhin, Barlas Oguz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and Wen-tau Yih. 2020. Dense passage retrieval for open-domain question answering. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 6769–6781, Online. Association for Computational Linguistics.
- Ashish Khisti, MohammadReza Ebrahimi, Hassan Dbouk, Arash Behboodi, Roland Memisevic, and Christos Louizos. 2025. Multi-draft speculative sampling: Canonical decomposition and theoretical limits. In *The Thirteenth International Conference on Learning Representations*, pages 1593–1633.
- Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. 2019. Natural Questions: A benchmark for question answering research. *Transactions of the Association for Computational Linguistics*, 7:452–466.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from Transformers via speculative decoding. In *Proceedings of the 40th International Conference on Machine Learning*, volume 202 of *Proceedings of Machine Learning Research*, pages 19274–19286. PMLR.
- David A. Levin and Yuval Peres. 2017. *Markov Chains and Mixing Times*, second edition. American Mathematical Society, Providence, RI.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024a. EAGLE-2: Faster inference of language models with dynamic draft trees. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pages 7421–7432. Association for Computational Linguistics.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024b. EAGLE: Speculative sampling requires rethinking feature uncertainty. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 28935–28948. PMLR.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In *Advances in Neural Information Processing Systems*, volume 38, pages 136737–136756. Curran Associates, Inc.
- Yijun Lin, Jin-Hao Sheng, Qingyue Cai, and Feng Zhou. 2026. SpecTr-GBV: Multi-draft block verification accelerating speculative decoding. In *Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing*, pages 30562–30578, Budapest, Hungary. Association for Computational Linguistics.
- Xiaoxuan Liu, Lanxiang Hu, Peter Bailis, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. 2024. Online speculative decoding. In *Proceedings of the 41st International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 31131–31146. PMLR.
- XiaoFan Lu, Yixiao Zeng, Marco Levorato, FeiYang Ma, and ZiXu Yu. 2024. Improving multi-candidate speculative decoding. In *Proceedings of The 4th NeurIPS Efficient Natural Language and Speech Processing Workshop*, volume 262 of *Proceedings of Machine Learning Research*, pages 382–394. PMLR.
- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. 2024. SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3*, pages 932–949. Association for Computing Machinery.
- Ramesh Nallapati, Bowen Zhou, Cicero dos Santos, Çağlar Gülçehre, and Bing Xiang. 2016. Abstractive text summarization using sequence-to-sequence RNNs and beyond. In *Proceedings of the 20th SIGNLL Conference on Computational Natural Language Learning*, pages 280–290, Berlin, Germany. Association for Computational Linguistics.
- OLMo Team, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Shane Arora, Akshita Bhagia, Yuling Gu, Shengyi Huang, Matt Jordan, Nathan Lambert, Dustin Schwenk, Oyvind Tafjord, Taira Anderson, David Atkinson, Faeze Brahman, Christopher Clark, Pradeep Dasigi, Nouha Dziri, and 24 others. 2025. 2 OLMo 2 furious (COLM’s version). In *Second Conference on Language Modeling*, pages 10016–10054.
- Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Kopf, Edward Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, and 2 others. 2019. PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems*, volume 32. Curran Associates, Inc.
- Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Jonathan Heek, Kefan Xiao, Shivani Agrawal, and Jeff Dean. 2023. Efficiently scaling Transformer inference. In *Proceedings of Machine Learning and Systems*, volume 5, pages 606–624.
- Joseph Rowan, Truong Buu Phan, and Ashish Khisti. 2025. List-level distribution coupling with applications to speculative decoding and lossy compression. In *Advances in Neural Information Processing Systems*, volume 38, pages 5576–5619. Curran Associates, Inc.
- Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. 2018. Blockwise parallel decoding for deep autoregressive models. In *Advances in Neural Information Processing Systems*, volume 31, pages 10107–10116. Curran Associates, Inc.
- Ryan Sun, Tianyi Zhou, Xun Chen, and Lichao Sun. 2024. SpecHub: Provable acceleration to multidraft speculative decoding. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, pages 20620–20641. Association for Computational Linguistics.
- Ziteng Sun, Uri Mendlovic, Yaniv Leviathan, Asaf Aharoni, Jae Hun Ro, Ahmad Beirami, and Ananda Theertha Suresh. 2025. Block verification accelerates speculative decoding. In *The Thirteenth International Conference on Learning Representations*, pages 24965–24994.
- Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, and Felix Yu. 2023. SpecTr: Fast speculative decoding via optimal transport. In *Advances in Neural Information Processing Systems*, volume 36, pages 30222–30242. Curran Associates, Inc.
- Ruslan Svirschevski, Avner May, Zhuoming Chen, Beidi Chen, Zhihao Jia, and Max Ryabinin. 2024. SpecExec: Massively parallel speculative decoding for interactive LLM inference on consumer devices. In *Advances in Neural Information Processing Systems*, volume 37, pages 16342–16368. Curran Associates, Inc.
- Rahul Thomas, David Hidary, and Arka Pal. 2026. Greedy multi-path block verification for faster decoding in speculative sampling. *Preprint*, arXiv:2602.16961.
- Rahul Thomas and Arka Pal. 2026. Global Resolution: Optimal multi-draft speculative sampling via convex optimization. In *The Fourteenth International Conference on Learning Representations*, pages 81274–81307.
- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In *Advances in Neural Information Processing Systems*, volume 30. Curran Associates, Inc.
- Jikai Wang, Yi Su, Juntao Li, Qingrong Xia, Zi Ye, Xinyu Duan, Zhefeng Wang, and Min Zhang. 2025. OPT-Tree: Speculative decoding with adaptive draft tree structure. *Transactions of the Association for Computational Linguistics*, 13:188–199.
- Yepeng Weng, Qiao Hu, Xujie Chen, Li Liu, Dianwen Mei, Huishi Qiu, Jiang Tian, and Zhongchao Shi. 2025. Traversal verification for speculative tree decoding. In *Advances in Neural Information Processing Systems*, volume 38, pages 77899–77924. Curran Associates, Inc.
- Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Remi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer, Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, and 3 others. 2020. Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pages 38–45, Online. Association for Computational Linguistics.
- Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. 2024. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In *Findings of the Association for Computational Linguistics: ACL 2024*, pages 7655–7671. Association for Computational Linguistics.
- Minghao Yan, Saurabh Agarwal, and Shivaram Venkataraman. 2025. Decoding speculative decoding. In *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 6460–6473. Association for Computational Linguistics.
- Sen Yang, Shujian Huang, Xinyu Dai, and Jiajun Chen. 2026a. Multi-candidate speculative decoding. In *Natural Language Processing and Chinese Computing (NLPCC 2025)*, volume 16102 of *Lecture Notes in Computer Science*, pages 335–348. Springer.
- Wenhan Yang, Anirudh Rao, and Ashwin Chandra. 2026b. HAWK: Rethinking multimodal drafting for speculative decoding. *Preprint*, arXiv:2610.00623.
- Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. 2024. Draft & Verify: Lossless large language model acceleration via self-speculative decoding. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 11263–11282. Association for Computational Linguistics.
- Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona Diab, Xian Li, Xi Victoria Lin, Todor Mihaylov, Myle Ott, Sam Shleifer, Kurt Shuster, Daniel Simig, Punit Singh Koura, Anjali Sridhar, Tianlu Wang, and Luke Zettlemoyer. 2022. OPT: Open pre-trained transformer language models. *Preprint*, arXiv:2205.01068.
- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, Hao Zhang, Joseph Gonzalez, and Ion Stoica. 2023. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. In *Advances in Neural Information Processing Systems*, volume 36, pages 46595–46623. Curran Associates, Inc.
- Yongchao Zhou, Kaifeng Lyu, Ankit Singh Rawat, Aditya Krishna Menon, Afshin Rostamizadeh, Sanjiv Kumar, Jean-François Kagy, and Rishabh Agarwal. 2024. DistillSpec: Improving speculative decoding via knowledge distillation. In *The Twelfth International Conference on Learning Representations*.

## A Setting

All sums over $y$ run over the vocabulary $V$. For $g ≥ 0$ on $V$, $\|g\| = ∑_y g(y)$, and $p(H) = ∑_{y ∈ H} p(y)$ for $H ⊆ V$. Let $S = \{y : q(y) > 0\}$; only tokens in $S$ can be candidates, and $r(y)$ is defined on $S$. Since $∑_y (p(y) - q(y)) = 0$, $∑_y [p(y) - q(y)]_+ = ∑_y [q(y) - p(y)]_+ = \mathrm{TV}(p, q)$.

**Sequential verifiers.** The candidates $X_1, …, X_b$ are independent with law $q$, and the private randomness $U$ is independent of them. A sequential verifier consists of decisions $δ_j ∈ \{0, 1\}$, each a function of $(X_1, …, X_j, U)$, and a fallback rule that assigns a law on $V$ to each value of $(X_1, …, X_b, U)$. Let $T_j = \{δ_1 = ⋯ = δ_{j-1} = 0\}$ ($X_j$ is tested; $T_1$ is everything, $T_{b+1}$ means all are rejected) and $A_j = T_j ∩ \{δ_j = 1\}$. The events $A_1, …, A_b, T_{b+1}$ partition the space; the emitted token is $Z = X_j$ on $A_j$ and is drawn from the fallback law on $T_{b+1}$. We write $c_j = \Pr(T_j)$, $m_j(y) = \Pr(A_j, X_j = y)$, $x = \Pr(T_{b+1})$ and $β = 1 - x$.

A verifier is *history-free* if it is given by a table $a_j(y) ∈ [0, 1]$ and a fixed fallback law $F$: with $u_1, …, u_b$ uniform on $[0, 1]$ and $X_1, …, X_b, u_1, …, u_b$ independent, $δ_j = 1$ iff $u_j ≤ a_j(X_j)$, and the fallback token is drawn from $F$ independently of everything else. QuotaAccept is history-free with the table (6) and $F = p'$ (any law if $x_{\mathrm{QA}} = 0$).

**Lemma 5** (History-free verifiers). For a history-free verifier define $π_1 = 1$ and $π_{j+1} = π_j \left(1 - ∑_y q(y) a_j(y)\right)$. Then $\Pr(T_j) = π_j$, $m_j(y) = π_j q(y) a_j(y)$, $x = π_{b+1}$, and the emitted token equals $y$ with probability $∑_j m_j(y) + π_{b+1} F(y)$.

*Proof.* $T_j$ is determined by $(X_i, u_i)_{i<j}$, which is independent of $(X_j, u_j)$, so $\Pr(A_j, X_j = y) = \Pr(T_j) q(y) a_j(y)$ and $\Pr(T_{j+1}) = \Pr(T_j) - ∑_y \Pr(A_j, X_j = y)$; induction gives the first three claims. The fallback token is independent of $T_{b+1}$, which gives the last.

## B Thresholds

Let $D^{∘} = \min_{y ∈ S} r(y) ≥ 0$. A token with $q(y) = 0$ contributes 0 to $φ$, so

$$
\varphi(D) = \sum_{y \in S} q(y) [D - r(y)]_+. \tag{14}
$$

**Lemma 6** ($Ψ$ and $φ$). For $0 ≤ D ≤ D'$:

- (a) $φ(D) = D - Ψ(D) = ∑_y [D q(y) - p(y)]_+$ and $∑_y [p(y) - D q(y)]_+ = 1 - Ψ(D)$;
- (b) $0 ≤ φ(D') - φ(D) ≤ D' - D$ and $0 ≤ Ψ(D') - Ψ(D) ≤ D' - D$;
- (c) $Ψ(0) = φ(0) = 0$, $Ψ ≤ 1$ and $φ(D) ≥ D - 1$;
- (d) $φ(D) = 0$ iff $D ≤ D^{∘}$;
- (e) $φ$ maps $[D^{∘}, ∞)$ continuously and strictly increasingly onto $[0, ∞)$. Its inverse $φ^{-1}$ is continuous and strictly increasing, and $φ^{-1}(0) = D^{∘}$, the largest zero of $φ$; for $t > 0$, $φ^{-1}(t)$ is the only solution of $φ(D) = t$.

*Proof.* (a) Use $∑_y q(y) = ∑_y p(y) = 1$ and $z - \min\{w, z\} = [z - w]_+$. (b) Each term $q(y) [D - r(y)]_+$ in (14) is nondecreasing with slope at most $q(y)$; then use $Ψ = D - φ$. (c) $Ψ(D) ≤ ∑_y p(y) = 1$. (d) Read off (14). (e) If D<sup>∘</sup> ≤ D &lt; D<sup>′</sup> and D > D<sup>∘</sup>, some $y ∈ S$ has $r(y) < D$, and its term in (14) grows by q(y)(D<sup>′</sup> - D) > 0; if D = D<sup>∘</sup>, then φ(D) = 0 &lt; φ(D<sup>′</sup>) by (d). So $φ$ is strictly increasing on [D<sup>∘</sup>, ∞), and by (b), (c), (d) and the intermediate value theorem it maps this interval onto $[0, ∞)$. A solution of $φ(D) = t > 0$ lies in (D<sup>∘</sup>, ∞) by (d).

**Lemma 7** (The threshold functions). For $x ≥ 0$, the functions $D_j(x)$ of (12) are continuous and strictly increasing for $j ≤ b$, and

$$
\varphi\left(D_j(x)\right) = x + D_{j+1}(x), \tag{15}
$$

$$
D_j(x) - D_{j+1}(x) = x + \Psi\left(D_j(x)\right). \tag{16}
$$

In particular $Γ(x) = x + Ψ(D_1(x)) - 1$.

*Proof.* Downward induction on $j$: $x \mapsto x + D_{j+1}(x)$ is continuous, strictly increasing and nonnegative, and φ<sup>-1</sup> is continuous and strictly increasing (Lemma 6(e)). (15) is φ(φ<sup>-1</sup>(t)) = t, and (16) follows from $φ(D) = D - Ψ(D)$.

*Proof of Proposition 2.* By Lemma 7, $Γ(x) = x + Ψ(D_1(x)) - 1$ is continuous and strictly increasing, and $Γ(0) ≤ 0 ≤ Γ(1)$ by Lemma 6(c). So $Γ$ has a unique root $x_{\mathrm{QA}} ∈ [0, 1]$, and $D_j = D_j(x_{\mathrm{QA}})$ satisfies (11) by (15) and $Γ(x_{\mathrm{QA}}) = 0$.

For the ordering, $c_j = D_j - D_{j+1} = x_{\mathrm{QA}} + Ψ(D_j)$ by (16), which is positive if $x_{\mathrm{QA}} > 0$. Let $x_{\mathrm{QA}} = 0$. If D<sup>∘</sup> = 0, then D${}_{j}$ = φ<sup>-1</sup>(0) = 0 for all $j$, contradicting $D_1 - D_2 = 1$; so D<sup>∘</sup> > 0. Every *Dj* ($j ≤ b$) is a value of φ<sup>-1</sup>, so D${}_{j}$ ≥ D<sup>∘</sup>, and D<sup>∘</sup> q(y) ≤ p(y) for all $y$ gives c${}_{j}$ = Ψ(D${}_{j}$) ≥ Ψ(D<sup>∘</sup>) = D<sup>∘</sup> > 0.

**The case $b = 1$.** The equations read $φ(D_1) = x$, $D_1 = 1$, so $x_{\mathrm{QA}} = φ(1) = \mathrm{TV}(p, q)$, (6) is $a_1(y) = \min\{1, r(y)\}$, and (7) is the normalised $[p - q]_+$: the single-step rule.

## C Proof of exactness

Let $x = x_{\mathrm{QA}}$, $D_j = D_j(x_{\mathrm{QA}})$, $c_j = D_j - D_{j+1} > 0$ and

$$
\mu_j(y) = \min\{p(y), D_j q(y)\} - \min\{p(y), D_{j+1} q(y)\}.
$$

**Lemma 8.** $c_j q(y) a_j(y) = μ_j(y)$ for all $j$ and $y$, with *aj* as in (6).

*Proof.* Both sides vanish if $q(y) = 0$. Otherwise divide by $q(y)$: for $c = D_j - D_{j+1} > 0$, $\min\{c, [r - D_{j+1}]_+\} = \min\{r, D_j\} - \min\{r, D_{j+1}\}$, since both sides equal $r$ clamped to $[D_{j+1}, D_j]$, minus $D_{j+1}$.

*Proof of Theorem 3.* By (11) and $φ(D) = D - Ψ(D)$, $Ψ(D_j) = c_j - x$ for $j ≤ b$, and $Ψ(D_{b+1}) = 0$. Hence $\|μ_j\| = Ψ(D_j) - Ψ(D_{j+1})$ equals $c_j - c_{j+1}$ for $j < b$ and $c_b - x$ for $j = b$. Apply Lemma 5: if $π_j = c_j$, then $m_j = c_j q a_j = μ_j$ by Lemma 8, so $π_{j+1} = c_j - \|μ_j\|$, which is $c_{j+1}$ for $j < b$ and $x$ for $j = b$. Since $π_1 = 1 = c_1$, *Xj* is tested with probability *cj*, all candidates are rejected with probability $x$, and $β_{\mathrm{QA}} = 1 - x = Ψ(D_1)$.

Summed over $j$, $μ_j(y)$ telescopes to $\min\{p(y), D_1 q(y)\}$. By Lemma 6(a), $∑_y [p(y) - D_1 q(y)]_+ = 1 - Ψ(D_1) = x$. If $x > 0$, the fallback contributes $x p'(y) = [p(y) - D_1 q(y)]_+$, and the two parts sum to $p(y)$. If $x = 0$, every $[p(y) - D_1 q(y)]_+$ is 0, so $\min\{p(y), D_1 q(y)\} = p(y)$.

## D Proof of optimality

**Lemma 9** (Constraints). For every sequential verifier: (a) $c_1 = 1$, $c_{j+1} = c_j - \|m_j\|$ for $j < b$, and $x = c_b - \|m_b\|$; (b) $0 ≤ m_j(y) ≤ c_j q(y)$; (c) $∑_j m_j(y) ≤ \Pr(Z = y)$.

*Proof.* (a) $T_{j+1} = T_j \setminus A_j$. (c) $Z = X_j$ on $A_j$. (b) $T_j$ is determined by $(X_1, …, X_{j-1}, U)$, which is independent of $X_j$, so $m_j(y) ≤ \Pr(T_j, X_j = y) = c_j q(y)$.

**Lemma 10** (Suffix bound). For an exact sequential verifier with $\bar{D}_j = c_j + ⋯ + c_b$ and $\bar{D}_{b+1} = 0$: (a) (4) holds; (b) $∑_{i ≥ j} \|m_i\| = c_j - x$; (c) $φ(\bar{D}_j) ≤ x + \bar{D}_{j+1}$, which is (10).

*Proof.* (a) By Lemma 9(c) and exactness, $∑_{i ≥ j} m_i(y) ≤ p(y)$; by (b) of the same lemma, $∑_{i ≥ j} m_i(y) ≤ \bar{D}_j q(y)$. (b) Telescope Lemma 9(a). (c) Sum (a) over $y$ and use (b): $c_j - x ≤ Ψ(\bar{D}_j)$, and $c_j = \bar{D}_j - \bar{D}_{j+1}$.

For QuotaAccept, $m_i = μ_i$ (proof of Theorem 3), whose sum over $i ≥ j$ telescopes to $\min\{p, D_j q\}$, and $\bar{D}_j = D_j$; so (4) and (10) hold with equality.

*Proof of Theorem 4.* Let an exact sequential verifier have all-reject probability $x$, and suppose $x < x_{\mathrm{QA}}$. We show $\bar{D}_j < D_j$ for $j = b, …, 1$. Put $\bar{D}_{b+1} = D_{b+1} = 0$ and assume $\bar{D}_{j+1} ≤ D_{j+1}$. By Lemma 10(c) and (11),

$$
\varphi(\bar{D}_j) \le x + \bar{D}_{j+1} < x_{\mathrm{QA}} + D_{j+1} = \varphi(D_j),
$$

so $\bar{D}_j < D_j$ because $φ$ is nondecreasing. At $j = 1$, summing Lemma 10(a) over $y$ and using (b) gives $1 - x ≤ Ψ(\bar{D}_1) ≤ Ψ(D_1) = 1 - x_{\mathrm{QA}}$ (Theorem 3), so $x ≥ x_{\mathrm{QA}}$, a contradiction. Hence $β = 1 - x ≤ β_{\mathrm{QA}}$, with equality for QuotaAccept.

The argument covers history-dependent and randomised verifiers because Lemma 9 does.

## E Comparisons

**RRS.** RRS keeps a residual $p^{(j)}$, $p^{(1)} = p$, accepts $X_j = y$ with probability $\min\{1, p^{(j)}(y)/q(y)\}$, and after a rejection sets $p^{(j+1)} = [p^{(j)} - q]_+ / t_j$ with $t_j = ∑_y [p^{(j)}(y) - q(y)]_+$; the fallback is drawn from $p^{(b+1)}$. It is history-free. A tested candidate is rejected with probability $∑_y [q(y) - p^{(j)}(y)]_+ = t_j$, so $c_1^{\mathrm{RRS}} = 1$ and $c_{j+1}^{\mathrm{RRS}} = c_j^{\mathrm{RRS}} t_j$. Once $c_j^{\mathrm{RRS}} = 0$ later positions are never tested, and both sides of the identities below are read as 0. Let $E_0 = 0$ and $E_j = c_1^{\mathrm{RRS}} + ⋯ + c_j^{\mathrm{RRS}}$.

**Lemma 11** (RRS in threshold form). For $j ≤ b + 1$, $c_j^{\mathrm{RRS}} p^{(j)}(y) = [p(y) - E_{j-1} q(y)]_+$. Consequently: (a) for $c_j^{\mathrm{RRS}} > 0$, RRS accepts a tested $X_j = y$ with probability $\min\{1, [r(y) - E_{j-1}]_+ / (E_j - E_{j-1})\}$, the ramp (6) on the band $[E_{j-1}, E_j]$; (b) $c_{j+1}^{\mathrm{RRS}} = 1 - Ψ(E_j)$; (c) RRS is exact and $β_{\mathrm{RRS}} = Ψ(E_b)$.

*Proof.* Induction on $j$; for $j = 1$ both sides are $p$. If $c_j^{\mathrm{RRS}} > 0$, then $c_j^{\mathrm{RRS}} [p^{(j)} - q]_+ = [[p - E_{j-1} q]_+ - c_j^{\mathrm{RRS}} q]_+ = [p - E_j q]_+$, using $[[w]_+ - z]_+ = [w - z]_+$ for $z ≥ 0$; the left side is $c_{j+1}^{\mathrm{RRS}} p^{(j+1)}$. (a) Divide by $c_j^{\mathrm{RRS}} q(y)$. (b) Sum the identity for $j + 1$ over $y$ and use Lemma 6(a). (c) As in Lemma 8, position $j$ accepts $y$ with mass $\min\{p, E_j q\} - \min\{p, E_{j-1} q\}$; these telescope to $\min\{p, E_b q\}$, and the fallback adds $c_{b+1}^{\mathrm{RRS}} p^{(b+1)} = [p - E_b q]_+$.

Since $E_j$ increases with $j$, the RRS bands move up, while those of QuotaAccept move down.

**K-SEQ.** K-SEQ (Sun et al., 2023) accepts every tested $X_j = y$ with probability $\min\{1, p(y)/(γ q(y))\}$ for a constant $γ ≥ 1$. A tested candidate is accepted with probability $λ_γ = Ψ(γ)/γ$, independently of the past, so all candidates are rejected with probability $(1 - λ_γ)^b$, and token $y$ is accepted with total probability $σ_γ \min\{p(y), γ q(y)\}/γ$, where $σ_γ = ∑_{j=1}^{b} (1 - λ_γ)^{j-1}$. Since $σ_γ λ_γ = 1 - (1 - λ_γ)^b$, a fallback law making K-SEQ exact exists iff $σ_γ \min\{p(y), γ q(y)\} ≤ γ p(y)$ for all $y$ (e.g. $γ = b$); we call such $γ$ *admissible*. Then K-SEQ is a history-free exact sequential verifier with $β_{\mathrm{KSEQ}} = 1 - (1 - λ_γ)^b$.

**Optimal acceptance probability.** An exact verifier may condition $Z$ on all $b$ candidates subject to $Z ∼ p$. Its acceptance probability is $\Pr(Z ∈ \{X_1, …, X_b\})$. For every $H ⊆ V$, $Z$ is a candidate only if $Z ∈ H$ or some candidate lies outside $H$, so this probability is at most $p(H) + 1 - q(H)^b$. The best value

$$
\beta_{\mathrm{optimal}} = 1 + \min_{H \subseteq V} \left(p(H) - q(H)^b\right) \tag{17}
$$

is attained (Hu et al., 2025). This bound applies to every exact sequential verifier since acceptance implies a match.

**Proposition 12** (Comparisons). For all $p, q, b$ and admissible $γ$, $\max\{β_{\mathrm{RRS}}, β_{\mathrm{KSEQ}}\} ≤ β_{\mathrm{QA}} ≤ β_{\mathrm{optimal}}$. For every $b ≥ 2$ each inequality can be strict.

*Proof.* The inequalities follow from Theorem 4, Lemma 11(c), the K-SEQ paragraph, and the last sentence before the proposition.

*First inequality.* Let $p = (\frac{1}{2}, \frac{1}{2})$ and $q = (\kappa, 1 - \kappa)$ with $(1 - \kappa)^b = \frac{1}{2}$. The verifier that accepts $X_j$ for $j < b$ iff $X_j = y_1$ and always accepts $X_b$ emits $y_1$ with probability $1 - (1 - \kappa)^b = \frac{1}{2}$ and never falls back, so $β_{\mathrm{QA}} = 1$. RRS rejects $X_1$ with probability $\frac{1}{2} - \kappa$, after which every residual is the point mass at $y_1$, so $β_{\mathrm{RRS}} = 1 - (\frac{1}{2} - \kappa)(1 - \kappa)^{b-1} < 1$. For K-SEQ, $λ_γ < 1$ for all $γ ≥ 1$ (as $Ψ ≤ 1$, and $Ψ(1) = \frac{1}{2} + \kappa$), so $β_{\mathrm{KSEQ}} < 1$.

*Second inequality.* Let $q = (\frac{1}{2}, \frac{1}{4}, \frac{1}{4})$ and $p = (1 - 2^{-b}, \frac{1}{4} 2^{-b}, \frac{3}{4} 2^{-b})$. Then $p(H) ≥ q(H)^b$ for all $H$: singletons and two-element sets containing $y_1$ are clear for $b ≥ 2$, and $\{y_2, y_3\}$ gives equality. So $β_{\mathrm{optimal}} = 1$. Suppose an exact sequential verifier has $x = 0$. Let $N$ be the event that some candidate is $y_1$; $\Pr(N) = p(y_1)$, and since every emitted token is an accepted candidate, $\Pr(N \setminus \{Z = y_1\}) = 0$. For $j < b$, the event $B_j$ that $X_j ≠ y_1$ is accepted is independent of $X_b$, and $B_j ∩ \{X_b = y_1\} ⊆ N \setminus \{Z = y_1\}$, so $\Pr(B_j) = 0$. Hence, up to null events, $Z = y_2$ iff $X_b = y_2$ and no earlier candidate is $y_1$, which has probability $\frac{1}{4} 2^{-(b-1)} = 2 p(y_2)$, a contradiction. So $x_{\mathrm{QA}} > 0$ and $β_{\mathrm{QA}} < 1 = β_{\mathrm{optimal}}$.

## F Computation

Sort the distinct ratios $r(y)$, $y ∈ S$, as $ρ_1 < ⋯ < ρ_M$ ($ρ_1 = D^{∘}$, $ρ_{M+1} = ∞$), and let $Q_k$, $P_k$ be the sums of $q$ and $p$ over the tokens with $r(y) ≤ ρ_k$, and $\Phi_k = φ(ρ_k)$.

**Lemma 13.** (a) $φ = 0$ on $[0, ρ_1]$ and $φ(D) = Q_k D - P_k$ on $[ρ_k, ρ_{k+1}]$. (b) $\Phi_1 = 0$ and $\Phi_{k+1} = \Phi_k + Q_k(ρ_{k+1} - ρ_k)$, so the $\Phi_k$ increase. (c) If $k(t)$ is the largest $k$ with $\Phi_k ≤ t$, then φ<sup>-1</sup>(t) = (t + P${}_{k(t)}$)/Q${}_{k(t)}$.

*Proof.* (a) and (b) follow from (14). For (c), $D = (t + P_k)/Q_k$ lies on the piece $[ρ_k, ρ_{k+1})$ with $k = k(t)$ and solves $φ(D) = t$; since $D ≥ ρ_1$, it is $φ^{-1}(t)$.

**Cost.** Ratios, sort and prefix sums cost $O(V \log V)$ with $V = |V|$. One $φ^{-1}$ is a binary search over the $\Phi_k$, $O(\log V)$, so one $Γ(x)$ costs $O(b \log V)$. Bisection on $[0, 1]$ keeps $Γ(x_{\mathrm{hi}}) ≥ 0$, $x_{\mathrm{hi}} > 0$ and $x_{\mathrm{QA}} ∈ [x_{\mathrm{lo}}, x_{\mathrm{hi}}]$, and reaches width $ϵ$ in $\lceil \log_2(1/ϵ) \rceil$ steps. Each test needs $r(X_j)$ and two thresholds, $O(1)$.

### F.1 An exact variant for an approximate root

Thresholds from an approximate root no longer satisfy $D_1 - D_2 = 1$, and with the fallback (7) the output law is in general not $p$. Let x<sup>˜</sup> ∈ (0, 1] with Γ(x<sup>˜</sup>) ≥ 0 (e.g. $x_{\mathrm{hi}}$), D<sup>˜</sup>${}_{j}$ = D${}_{j}$(x<sup>˜</sup>), c<sup>˜</sup>${}_{j}$ = D<sup>˜</sup>${}_{j}$ - D<sup>˜</sup>${}_{j+1}$ and η = Γ(x<sup>˜</sup>) = c<sup>˜</sup>${}_{1}$ - 1 ≥ 0. The variant uses (6) with D<sup>˜</sup>${}_{j}$ in place of *Dj*, and the fallback

$$
\tilde{p}'(y) = \frac{\eta p(y) + \left[p(y) - \tilde{D}_1 q(y)\right]_+}{\tilde{x}}. \tag{18}
$$

**Proposition 14** (Approximate root). The variant is an exact sequential verifier, and its acceptance probability $\tilde{β}$ satisfies $1 - \tilde{x} ≤ \tilde{β} ≤ β_{\mathrm{QA}}$. If $\tilde{x}$ is the right end of a bisection interval of width at most $ϵ$, then $β_{\mathrm{QA}} - \tilde{β} ≤ ϵ$.

*Proof.* By (16), $\tilde{c}_j = \tilde{x} + Ψ(\tilde{D}_j) > 0$, so Lemma 8 applies with tildes; the masses $\tilde{μ}_j$ have $\|\tilde{μ}_j\| = \tilde{c}_j - \tilde{c}_{j+1}$ ($j < b$) and $\tilde{c}_b - \tilde{x}$ ($j = b$). By Lemma 5 and induction, $π_j = \tilde{c}_j/\tilde{c}_1$, position $j$ accepts $y$ with mass $\tilde{μ}_j(y)/\tilde{c}_1$, and all are rejected with probability $\tilde{x}/(1 + η)$. The numerator of (18) is nonnegative with mass $η + 1 - Ψ(\tilde{D}_1) = \tilde{x}$, so $\tilde{p}'$ is a law, and the output law is

$$
\frac{\min\{p, \tilde{D}_1 q\} + \left[p - \tilde{D}_1 q\right]_+ + \eta p}{1 + \eta} = p.
$$

Finally $\tilde{β} = 1 - \tilde{x}/(1 + η) ≥ 1 - \tilde{x}$, $\tilde{β} ≤ β_{\mathrm{QA}}$ by Theorem 4, and $\tilde{x} ≥ x_{\mathrm{QA}}$ since $Γ$ is increasing, so $β_{\mathrm{QA}} - \tilde{β} ≤ \tilde{x} - x_{\mathrm{QA}}$.

### F.2 Deciding tests from bounds

Fix $p$, $q$ and $b ≥ 2$; for $b = 1$ the thresholds are $D_1 = 1$, $D_2 = 0$ and need no computation. For $t ≥ 0$ we use $φ^{-1}(t) = \max\{D ≥ 0 : φ(D) ≤ t\}$, which agrees with Lemma 6(e), and the same definition for the bounding pairs below. By Proposition 2 and since $D_j - D_{j+1}$ is a test probability (Theorem 3), $0 < D_j ≤ b - j + 1 ≤ b$.

**Bounding pairs.** Partition $S$ into buckets; for a bucket $B$ let $P_B = p(B)$, $Q_B = q(B)$, and let a finite interval $[ℓ_B, u_B]$ contain $r(y)$ for all $y ∈ B$ (e.g. the smallest and largest ratio in $B$). Let $P_∞ = p(V \setminus S)$. The *lower pair* (p<sup>-</sup>, q<sup>-</sup>) has one token $(P_B, Q_B)$ per bucket and one token $(P_∞, 0)$. The *upper pair* (p<sup>+</sup>, q<sup>+</sup>) also has $(P_∞, 0)$; a bucket with $ℓ_B < u_B$ and $ℓ_B < b + 2$ becomes the two tokens (ℓ${}_{B}$ q<sup>′</sup>${}_{B}$, q<sup>′</sup>${}_{B}$) and (u${}_{B}$ q<sup>′</sup>'${}_{B}$, q<sup>′</sup>'${}_{B}$), where q<sup>′</sup>${}_{B}$ = (u${}_{B}$ Q${}_{B}$ - P${}_{B}$)/(u${}_{B}$ - ℓ${}_{B}$) and q<sup>′</sup>'${}_{B}$ = Q${}_{B}$ - q<sup>′</sup>${}_{B}$, and every other bucket stays one token $(P_B, Q_B)$. We write φ<sup>±</sup>, x<sup>±</sup> for the functions and fallback probabilities of QuotaAccept on these pairs. Computing all $P_B, Q_B, ℓ_B, u_B$ is one pass over $V$, and for $m$ buckets the pairs have at most $2m + 1$ tokens.

**Lemma 15** (Sandwich). Both are pairs of probability vectors, φ<sup>-</sup> ≤ φ on $[0, ∞)$ and φ ≤ φ<sup>+</sup> on $[0, b + 2]$.

*Proof.* Since $ℓ_B Q_B ≤ P_B ≤ u_B Q_B$, $0 ≤ q'_B ≤ Q_B$, and $ℓ_B q'_B + u_B q''_B = P_B$, so masses are preserved. Let $φ_B(D) = ∑_{y ∈ B} [D q(y) - p(y)]_+$; tokens outside $S$ contribute nothing to any of the three functions. First, $[D Q_B - P_B]_+ ≤ φ_B(D)$. Second, $φ_B$ is convex, vanishes on $[0, ℓ_B]$ and equals $D Q_B - P_B$ on $[u_B, ∞)$; the two-token function agrees with it there and is linear on $[ℓ_B, u_B]$, so it is the chord of $φ_B$ and lies above it. A bucket kept as one token in the upper pair either has $ℓ_B = u_B$, where $φ_B(D) = [D Q_B - P_B]_+$, or has $ℓ_B ≥ b + 2$, where both functions vanish on $[0, b + 2]$. Sum over buckets.

**Lemma 16** (Comparison). Let $(p_1, q_1)$ and $(p_2, q_2)$ be pairs, possibly on different vocabularies, with $φ_1 ≤ φ_2$ on $[0, b]$. Then $x_1 ≤ x_2$ for QuotaAccept with $b$ candidates.

*Proof.* This is the argument of Theorem 4. Let D${}_{j}$<sup>(i)</sup> be the thresholds of pair $i$, all in $[0, b]$, and suppose $x_2 < x_1$. If D${}_{j+1}$<sup>(2)</sup> ≤ D${}_{j+1}$<sup>(1)</sup>, which holds for $j = b$, then φ${}_{1}$(D${}_{j}$<sup>(2)</sup>) ≤ φ${}_{2}$(D${}_{j}$<sup>(2)</sup>) = x${}_{2}$ + D${}_{j+1}$<sup>(2)</sup> &lt; x${}_{1}$ + D${}_{j+1}$<sup>(1)</sup> = φ${}_{1}$(D${}_{j}$<sup>(1)</sup>), so D${}_{j}$<sup>(2)</sup> &lt; D${}_{j}$<sup>(1)</sup>. At $j = 1$, Ψ${}_{1}$(D${}_{1}$<sup>(2)</sup>) = D${}_{1}$<sup>(2)</sup> - φ${}_{1}$(D${}_{1}$<sup>(2)</sup>) ≥ D${}_{1}$<sup>(2)</sup> - x${}_{2}$ - D${}_{2}$<sup>(2)</sup> = 1 - x${}_{2}$ > 1 - x${}_{1}$ = Ψ${}_{1}$(D${}_{1}$<sup>(1)</sup>), contradicting D${}_{1}$<sup>(2)</sup> &lt; D${}_{1}$<sup>(1)</sup> and Lemma 6(b).

By Lemmas 15 and 16, $x^- ≤ x_{\mathrm{QA}} ≤ x^+$. Set $D_{b+1}^± = 0$ and, for $j = b, …, 2$,

$$
D_j^- = (\varphi^+)^{-1}\left(x^- + D_{j+1}^-\right), \qquad D_j^+ = \min\left\{b - j + 1, (\varphi^-)^{-1}\left(x^+ + D_{j+1}^+\right)\right\},
$$

and $D_1^± = D_2^± + 1$.

**Lemma 17** (Threshold intervals). $D_j^- ≤ D_j ≤ D_j^+$ for $j = 1, …, b + 1$.

*Proof.* Backward induction from $j = b + 1$; for $j = 1$ use $D_1 = D_2 + 1$. Each φ<sup>-1</sup> is nondecreasing. Upper end: φ<sup>-</sup> ≤ φ gives $\{D : φ(D) ≤ t\} ⊆ \{D : φ^-(D) ≤ t\}$, so D${}_{j}$ = φ<sup>-1</sup>(x${}_{QA}$ + D${}_{j+1}$) ≤ φ<sup>-1</sup>(x<sup>+</sup> + D${}_{j+1}$<sup>+</sup>) ≤ (φ<sup>-</sup>)<sup>-1</sup>(x<sup>+</sup> + D${}_{j+1}$<sup>+</sup>), and $D_j ≤ b - j + 1$. Lower end: let t = x<sup>-</sup> + D${}_{j+1}$<sup>-</sup> ≤ 1 + b - j and $D^* = (φ^+)^{-1}(t)$. Since φ<sup>+</sup>(D) ≥ D - 1 by Lemma 6(c), $D^* ≤ t + 1 ≤ b + 2$, so $φ(D^*) ≤ φ^+(D^*) ≤ t$ and $D^* ≤ φ^{-1}(t) ≤ φ^{-1}(x_{\mathrm{QA}} + D_{j+1}) = D_j$.

**Deciding a test.** Up to a null event, check $j$ accepts *Xj* = y iff $r(y) > τ_j(u_j) = (1 - u_j) D_{j+1} + u_j D_j$: if $r(y) ≥ D_j$ both sides accept, and otherwise $u_j < [r(y) - D_{j+1}]_+ / (D_j - D_{j+1})$ rearranges to this inequality. As $τ_j$ is nondecreasing in *Dj* and $D_{j+1}$, the procedure accepts if r(y) > τ${}_{j}$<sup>+</sup>, rejects if r(y) ≤ τ${}_{j}$<sup>-</sup>, where τ${}_{j}$<sup>±</sup> = (1 - u${}_{j}$) D${}_{j+1}$<sup>±</sup> + u${}_{j}$ D${}_{j}$<sup>±</sup>, and otherwise computes $x_{\mathrm{QA}}$ and the *Dj* (once per node) and applies (6). If all checks reject, it repeatedly draws $Y$ with probability proportional to $g = [p - D_1^- q]_+$ and an independent uniform u<sup>′</sup>, and returns $Y$ if u<sup>′</sup> g(Y) &lt; f(Y), where $f = [p - D_1 q]_+$; it computes $D_1$ only if $u' g(Y) ≥ [p(Y) - D_1^+ q(Y)]_+$.

**Proposition 18** (Bounds). With the same candidates and uniforms $u_1, …, u_b$, the procedure almost surely accepts the same candidate as QuotaAccept or falls back on the same event, and the fallback token has law $p'$.

*Proof.* By Lemma 17, $τ_j^- ≤ τ_j(u_j) ≤ τ_j^+$, so an early decision agrees with the exact one, and otherwise the exact one is used. In the fallback, $[p - D_1^+ q]_+ ≤ f ≤ g$, so each round returns $y$ with probability proportional to $g(y) · f(y)/g(y) = f(y)$, which is rejection sampling from $f/\|f\| = p'$.

**Identical candidates.** On near-deterministic nodes $x_{\mathrm{QA}}$ can be of the order of floating-point rounding, so the intervals for $D_2, …, D_b$ stay wide and many tests remain undecided. There, the remaining candidates are often a single repeated token, and the following shortcut decides the node.

**Lemma 19** (Last threshold). $D_b ≤ 1$. Hence, if $r(y) ≥ \min\{1, D_b^+\}$, then $a_b(y) = 1$.

*Proof.* Since $D_1 ≥ 1$, Theorem 3 and Lemma 6(a),(b) give $x_{\mathrm{QA}} = 1 - Ψ(D_1) ≤ 1 - Ψ(1) = φ(1)$, and $φ(D_b) = x_{\mathrm{QA}}$. If $φ(1) > 0$, Lemma 6(e) gives D${}_{b}$ = φ<sup>-1</sup>(x${}_{QA}$) ≤ φ<sup>-1</sup>(φ(1)) = 1. If $φ(1) = 0$, then $x_{\mathrm{QA}} = 0$ and D${}_{b}$ = D<sup>∘</sup> ≤ 1, as $∑_{y ∈ S} p(y) ≤ 1 = ∑_{y ∈ S} q(y)$. Finally $a_b(y) = \min\{1, r(y)/D_b\}$ and $D_b ≤ \min\{1, D_b^+\}$.

*Shortcut:* if check $j$ is reached, $X_j = ⋯ = X_b = y$ and $r(y) ≥ \min\{1, D_b^+\}$, accept *Xj* without using $u_j, …, u_b$ (without bounding pairs, use *Db* in place of D${}_{b}$<sup>+</sup>; Lemma 19 covers both).

**Proposition 20** (Shortcut). With the same candidates and uniforms, QuotaAccept with the shortcut, alone or with the procedure above, almost surely emits the same token as QuotaAccept and accepts in the same event; the accepted index can differ only within $\{j, …, b\}$. In particular its output has law $p$ and its acceptance probability is $β_{\mathrm{QA}}$, although it looks ahead at $X_{j+1}, …, X_b$ and so is not sequential in the sense of Appendix A.

*Proof.* Checks before $j$ are unchanged (Proposition 18). When the shortcut fires at $j$, QuotaAccept accepts $y$ at one of the checks $j, …, b$: if checks $j, …, b - 1$ reject, check $b$ accepts by Lemma 19.

Within a tree, the node verifier still emits a token with law $p$ using only its children and its own randomness, so Lemma 21 still applies. The shortcut can change which of several identical children is accepted, so per-position test frequencies (Theorem 3) can change. In floating point, x<sup>-</sup> and x<sup>+</sup> are the lower and upper ends of bisection brackets for the two pairs (the intervals only need x<sup>-</sup> ≤ x${}_{QA}$ ≤ x<sup>+</sup>, and D${}_{j}$<sup>±</sup> are nondecreasing in x<sup>±</sup>); we widen every interval outward by a margin that covers rounding, and fire the shortcut only if $p(y) ≥ (1 + 10^{-12}) \min\{1, D_b^+\} q(y)$, so rounding can only send a test to the exact solve.

## G Tree verification

A round starts from the committed sequence $h_0$. The tree shape is fixed before drafting: node $ν$ has $b_ν ≥ 0$ children in a fixed order, every non-root node carries a token, and $h_ν$ is $h_0$ followed by the tokens on the path to $ν$. We assume:

- (T1) Given the tokens of all nodes that are not strict descendants of $ν$, the children of $ν$ are independent with law $q(· ∣ h_ν)$; equal tokens stay separate children.
- (T2) A visited node $ν$ with $b_ν ≥ 1$ runs a verifier that is exact for $p(· ∣ h_ν)$, $q(· ∣ h_ν)$, $b_ν$, on its children in an order independent of their tokens (a random order is part of the node’s randomness), with randomness independent of the tree and of other nodes. An accepted child is committed and visited next; otherwise the fallback is committed and the round ends.
- (T3) A visited leaf commits one token drawn from $p(· ∣ h_ν)$ with fresh randomness, and the round ends.
- (T4) Given the new committed sequence, the next tree and its randomness are independent of earlier rounds.

**Lemma 21** (Tree verification). Under (T1)–(T4), the committed sequence follows the target law.

We prove that every committed token, given the tokens committed before it, has law $p(· ∣ h)$; the chain rule then gives the lemma.

*Proof. One node.* For a node $ν$ of some round, let $W_ν$ be the token committed at $ν$ when $ν$ is visited (accepted child, fallback, or leaf draw), and let $G_ν$ consist of everything from earlier rounds, the tokens of the current tree outside the strict descendants of $ν$, and the randomness at the strict ancestors of $ν$. (S1) Whether $ν$ is visited, and $h_ν$, are determined by $G_ν$: they depend only on the decisions at the ancestors, which use their children and their own randomness. (S2) Given $G_ν$, the children of $ν$ are i.i.d. $q(· ∣ h_ν)$: by (T4) and (T2), given $h_0$ the earlier rounds, the current tree and the ancestors’ randomness are independent, so conditioning on the first and last does not change the law given by (T1). (S3) By (T2), the randomness at $ν$ is independent of $G_ν$ and of the children. So, given $G_ν$ on $\{ν\ \text{visited}\}$, the verifier at $ν$ runs on $b_ν$ i.i.d. candidates with independent randomness, and exactness (or (T3) at a leaf) gives

$$
\Pr(W_\nu = z \mid G_\nu) = p(z \mid h_\nu) \qquad \text{on } \{\nu\ \text{visited}\}. \tag{19}
$$

*The committed sequence.* Let $Z_1, Z_2, …$ be the committed tokens after the prompt, and fix $t$, $h$ of length $t - 1$ and $z$. For a round $n$ and a node $ν$ of its tree (a set that does not depend on the drafted tokens), let $B_{n,ν} = \{ν\ \text{visited}, h_ν = h\}$. Exactly one visited node has a prefix with $t - 1$ tokens after the prompt, and $Z_t$ is committed there; so the $B_{n,ν}$ are disjoint, their union is $\{Z_{<t} = h\}$, and $Z_t = W_ν$ on $B_{n,ν}$. Since $B_{n,ν}$ is determined by $G_ν$, (19) gives $\Pr(B_{n,ν}, W_ν = z) = \Pr(B_{n,ν}) p(z ∣ h)$, and summing over $(n, ν)$,

$$
\Pr(Z_{<t} = h, Z_t = z) = \Pr(Z_{<t} = h) p(z \mid h).
$$

## H Evaluation details

### H.1 Prompts and models

SpecBench draws its dialogue prompts from eight MT-Bench categories (Zheng et al., 2023), giving 13 categories across the six tasks. Translation uses WMT14 German–English (Bojar et al., 2014), summarization uses CNN/DailyMail (Nallapati et al., 2016), and mathematical reasoning uses GSM8K (Cobbe et al., 2021). The two question answering tasks use Natural Questions (Kwiatkowski et al., 2019). For retrieval-augmented generation, each prompt already contains five passages retrieved by DPR (Karpukhin et al., 2020).

The OLMo 2 pair uses the 1B (0425) and 13B (1124) Instruct checkpoints. The Llama pair uses Llama 3.2-1B-Instruct and Llama 3.1-8B-Instruct. Both pairs use the target tokenizer’s chat template with a generation prompt. For the OPT-125M and OPT-13B base models, we prepend the beginning-of-sequence token to the raw prompt. We normalize over 100,352 output logits for OLMo 2, 128,256 for Llama 3, and 50,272 for OPT, with no top-$k$ or nucleus filtering. All methods generate exactly 64 tokens per prompt, ignoring end-of-sequence markers.

### H.2 Decoding and verification

**Draft tree.** We fix the branching factors before drafting to isolate verification from adaptive stopping (Lu et al., 2024; Huang et al., 2025). The eight paths share four root draws. Each draw contributes one candidate, even when two draws give the same token. After accepting a token, we pool the children of all matching branches in tree order. For example, if two root draws match the accepted token, the next group has four candidates. This pooling extends the single-child traversal in Appendix G. Conditional on all draws through the current depth and the decisions so far, the retained parents have the same prefix and their children are still independent draws from the same draft distribution. The group size is fixed by that history, so the one-node argument in Eq. (19) applies to the pooled group.

**Baseline implementations.** SpecInfer starts each node with the target distribution and updates it using Eq. (1) after a rejection. For K-SEQ, we solve for a common scale $γ ∈ [1, b]$ at each node using

$$
1 - (1 - \lambda_\gamma)^b = \gamma \lambda_\gamma, \qquad \lambda_\gamma = \Psi(\gamma)/\gamma.
$$

The GPU solver sorts the ratios $p(y)/q(y)$ and uses cumulative masses to locate the interval containing the root. IS-LP uses a GPU implementation of pairwise selection (Khisti et al., 2025, Algorithm 2 and Remark 3). For a pair with laws $u$ and $v$, we rank tokens by decreasing $p(y) - u(y)v(y)$ and solve the linear program over the top five tokens. If either token falls outside this set, we select the higher-ranked token. The winner of the tournament undergoes single-candidate verification.

**QuotaAccept.** We use the standard QuotaAccept (QA) rule for acceptance and fallback given in Eqs. (6) and (7).

### H.3 Timing and paired comparisons

**Hardware and software.** We ran timed requests serially on one NVIDIA RTX PRO 6000 Blackwell Workstation Edition with PyTorch 2.7.1 (Paszke et al., 2019), CUDA 12.8, and Transformers 4.51.3 (Wolf et al., 2020). We used BF16 weights, FP64 probability calculations, a static key–value cache, and the memory-efficient scaled dot-product attention backend. Prefill ran eagerly and decoding used CUDA graphs. We sampled GPU usage about every 150 ms. No other observed compute process occupied 1 GiB or more of GPU memory during any timed block.

**Requests.** Each model pair, temperature, and method received two untimed warm-up prompts. For each subsequent prompt, we randomly permuted the order of the five methods. We derived a common seed for the five requests from base seed zero, the model pair, the temperature, and the prompt identifier. We synchronized the GPU before and after each request. AR prefills the entire prompt once. Each speculative method prefills the draft and target models once each, copies the caches across paths, and processes the last prompt token in the first decoding round. Throughput counts only output tokens retained after truncation. Table 6 compares decoding speedups with prefill excluded. We compute accept length $L$ by dividing the total number of accepted draft tokens by the number of rounds, counting the complete final round even when the output is truncated.

**Uncertainty.** For Table 5, we draw 2,000 bootstrap samples with replacement from the prompts for each model pair and temperature. We keep all five timings together for each sampled prompt. For baseline $B$ and QuotaAccept, the percentage gain on a resample is $100(∑_i t_{B,i} / ∑_i t_{\mathrm{QA},i} - 1)$, where $t_{m,i}$ is the wall time for request $i$ under method $m$. We report the 2.5th and 97.5th percentiles. These intervals are pointwise and condition on the measured runs.

**Measuring solver overhead.** For Table 4, we sum the host wall time spent in the verifier over all visited nodes. We include solver time, candidate selection, acceptance checks, fallback sampling, and internal synchronization. We exclude model forward passes and add no synchronization at the verifier boundaries. Dividing the sum by the number of rounds gives the mean verification time $t$ in milliseconds. Dividing it by decoding time and end-to-end time gives the Decode and Total percentages, respectively.

Let $t_0$ and $L_0$ denote the SpecInfer means for the same model pair, temperature, and draft tree shape. The difference $Δ t = t - t_0$ measures the net change in verification time, including any change in the number of nodes visited per round. We use unrounded means to compute

$$
\frac{\Delta t}{\Delta L} = \frac{t - t_0}{L - L_0}, \qquad L > L_0.
$$

IS-LP on OPT takes longer than SpecInfer and accepts fewer draft tokens per round, so we omit the ratio for that comparison.

### H.4 Consistency of the implementations

We recompute the first-node laws $p$ and $q$ of all 480 prompts at $T = 1.0$ with the decoding engine of our runs; the resulting theoretical values match Table 2 to within $3 × 10^{-16}$. At each node we then call every verifier 1,000 times on $b = 4$ fresh i.i.d. candidates from $q$ and record whether it accepts and which token it emits. Table 3 reports the empirical acceptance rate, averaged over the 480 nodes, minus the theoretical value. Its 95% interval uses the binomial variance at each node; all twelve intervals contain zero. To test the output law, we compare the emitted tokens at each node with $p$ over the eight most probable tokens and the remainder, merging cells with expected count below five, and pool the $χ^2$ statistics over nodes. None of the twelve tests rejects at the 1% level; the smallest $p$-value, 0.04 for IS-LP on OPT, is unremarkable among twelve tests.

Table 5: QuotaAccept’s relative gain in end-to-end throughput (%) with paired 95% bootstrap confidence intervals. We pair the methods by prompt within each model pair and temperature.

| Model | $T$ | vs. SpecInfer | vs. K-SEQ | vs. IS-LP |
|---|---|---|---|---|
| OLMo 2 | 1.0 | 4.08 [2.74, 5.36] | 2.77 [1.47, 4.04] | 4.56 [3.33, 5.74] |
| | 0.7 | 2.69 [1.41, 4.01] | 1.61 [0.42, 2.85] | 2.98 [1.68, 4.31] |
| Llama 3 | 1.0 | 4.00 [2.90, 5.11] | 2.42 [1.30, 3.58] | 3.65 [2.43, 4.88] |
| | 0.7 | 2.13 [1.09, 3.21] | 1.75 [0.73, 2.78] | 2.84 [1.80, 3.91] |
| OPT | 1.0 | 7.62 [6.07, 9.23] | 3.89 [2.41, 5.45] | 17.34 [15.48, 19.20] |
| | 0.7 | 4.47 [2.70, 6.21] | 2.14 [0.42, 3.87] | 6.82 [4.93, 8.61] |

Table 6: Decoding speedup over autoregressive decoding ($×$AR) on SpecBench, excluding prefill. Table 1 reports end-to-end speedup including prefill.

| Method | OLMo 2 $T = 1.0$ | OLMo 2 $T = 0.7$ | Llama 3 $T = 1.0$ | Llama 3 $T = 0.7$ | OPT $T = 1.0$ | OPT $T = 0.7$ |
|---|---|---|---|---|---|---|
| SpecInfer | 1.52 | 1.52 | 1.06 | 1.08 | 1.69 | 1.86 |
| K-SEQ | 1.54 | 1.53 | 1.08 | 1.08 | 1.76 | 1.90 |
| IS-LP | 1.51 | 1.51 | 1.07 | 1.07 | 1.54 | 1.81 |
| QuotaAccept (Ours) | 1.59 | 1.56 | 1.11 | 1.10 | 1.83 | 1.95 |
