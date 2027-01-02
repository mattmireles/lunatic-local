# Overcoming Joint Intractability with Lossless Hierarchical Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Yuxuan Zhou, Fei Huang, Heng Li, Fengyi Wu, Tianyu Wang, Jianwei Zhang, Junyang Lin, Zhi-Qi Cheng
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-01-09; revision 2026-12-19
> - **Identifier:** arXiv:2601.05724v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2601.05724v3)
> - **Ingest source:** `README/Papers/pdfs/overcoming-joint-intractability-with-lossless-hierarchical-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2601.05724))
> - **Source SHA-256:** `645b69c7682615d53c5ad0723c82a4c40d5900e5f0ef3e2db06e179ed40dab12`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Version 3 corrects the uncapped test used in earlier revisions. Do not use the withdrawn results for single-draft, multi-draft or EAGLE-3 comparisons. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [SpecTr-GBV: Multi-Draft Block Verification Accelerating Speculative Decoding](./spectr-gbv-multi-draft-block-verification-accelerating-speculative-decoding.md) — Compare block and path acceptance rules, including the corrected hierarchical test.
- [Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding](./dynamic-delayed-tree-expansion-for-improved-multi-path-speculative-decoding.md) — Compare block and path acceptance rules, including the corrected hierarchical test.

---

# Overcoming Joint Intractability with Lossless Hierarchical Speculative Decoding

Yuxuan Zhou<sup>1∗</sup>, Fei Huang<sup>2</sup>, Heng Li<sup>1</sup>, Fengyi Wu<sup>3</sup>, Tianyu Wang<sup>3</sup>, Jianwei Zhang<sup>2</sup>, Junyang Lin<sup>2†</sup>, Zhi-Qi Cheng<sup>3†</sup>

1Independent Researcher
2Qwen Team, Alibaba Inc.
3University of Washington

zhouyuxuanyx@gmail.com, junyang.ljy@alibaba-inc.com, zhiqics@uw.edu

∗Work done during internship at Qwen Team, Alibaba Inc.

†Corresponding author.

## Abstract

Verification is a key bottleneck in improving inference speed while maintaining distribution fidelity in Speculative Decoding. Recent work has shown that sequence-level verification leads to a higher number of accepted tokens compared to token-wise verification. However, existing solutions often rely on surrogate approximations or are constrained by partial information, struggling with joint intractability. In this work, we propose _Hierarchical Speculative Decoding (HSD)_, a provably lossless verification method that significantly boosts the expected number of accepted tokens and overcomes joint intractability by balancing excess and deficient probability mass across accessible branches. Our extensive large-scale experiments demonstrate that HSD yields consistent improvements in acceptance rates across diverse model families and benchmarks. Moreover, its strong explainability and generality make it readily integrable into a wide range of speculative decoding frameworks. Notably, with sampled EAGLE-3 draft trees, HSD decodes 9.0% faster than EAGLE-3 without compromising distribution fidelity. Code is available at https://github.com/ZhouYuxuanYX/Hierarchical-Speculative-Decoding.

## 1 Introduction

_Revision note (arXiv v3)._ Following the initial release, we found that the earlier implementation deviated from Algorithms 2 and 3 by running a lossy variant (omitting the full-draft prefix cap and carrying over prefix ratios across drafts/paths), and that lossless single-draft HSD coincides with Blockwise verification. This revision keeps the theory and algorithms unchanged, strengthens Theorem 7 from ≥ to equality, defaults the released code to lossless verification, labels the earlier single- and multi-draft results accordingly, and replaces top-_k_ EAGLE-3H with lossless HSD on sampled EAGLE-3 draft trees (Section I).

Inference speed has become paramount for Large Language Models (LLMs) (Achiam et al., 2023; Touvron et al., 2023; Bai et al., 2023), which generate text auto-regressively. Recent advances in test-time scaling (OpenAI, 2024; Guo et al., 2025; Yu et al., 2025; Peng et al., 2025) have further underscored its importance. While techniques like pruning (Frankle and Carbin, 2018; Sun et al., 2023a) and quantization (Shen et al., 2020; Xiao et al., 2023) improve efficiency but sacrifice performance, Speculative Decoding (Leviathan et al., 2023) achieves speedups while preserving the target model's distribution, making it a particularly appealing alternative. It adopts a smaller model to make proposals and a larger model to select from them with a grounded verification strategy. Most approaches prioritize the drafting phase, but further gains face diminishing returns. Driven by the verification bottleneck, recent methods (Cai et al., 2024; Zhou et al., 2024; Narasimhan et al., 2024) trade off fidelity for speed, relying on task-specific tuning; their performance typically remains constrained to carefully curated scenarios.

Recent work (Sun et al., 2024; Qin et al., 2025) shows that jointly verifying draft tokens can improve the expected number of accepted tokens, but faces joint intractability: simply applying the resampling strategy used in tokenwise verification (Leviathan et al., 2023) would require full joint probabilities over all possible decoding paths to correctly recover the target distribution, which is computationally infeasible. To address this, Qin et al. (2025) employs a lossy fixed acceptance threshold, while Sun et al. (2024) proposes Blockwise Verification, which provably recovers the target distribution. However, both the underlying mechanism of Blockwise Verification and its compatibility with other methods remain unclear.

In this work, we propose Hierarchical Speculative Decoding (HSD), a provably lossless verification method built upon a novel hierarchical branch resampling strategy. In speculative decoding, resampling recovers portions of the target distribution that exceed the draft probability. As illustrated in Figure 1, HSD organizes multiple resampling distributions hierarchically across successive levels, with each distribution recovering only the partial target within its branch and resampling occurring immediately after the last accepted token. This design ensures the full target distribution is recovered in expectation while maximizing the expected number of accepted tokens, pushing the limits of lossless verification and enabling more efficient decoding. Notably, Blockwise verification focuses on independent verification with unclear potential for integration, while our method is designed to easily combine with other approaches, such as the widely adopted multi-draft setups.

Figure 1: **Overview of HSD**. HSD accepts the draft **_X_**_τ_ by scanning backward from _γ_ to _τ_, and then performs a single resampling at position _τ_ + 1 using the corresponding distribution from the resampling hierarchy.

**In summary, our contributions are as follows**:

- We introduce _Hierarchical Speculative Decoding_ (HSD), a lossless and explainable verification method that integrates seamlessly with existing speculative decoding frameworks while remaining largely orthogonal to them.
- In the lossless single-draft setting, HSD matches Blockwise verification (Theorem 7), improving block efficiency and decoding speed by 3.1% on average over tokenwise verification (the Blockwise rows of Table 1); larger single-draft margins in Tables 1 and 3 (up to 12.3%) come from an earlier lossy variant (Section I).
- HSD extends directly to multi-draft settings and to sampled draft trees. With sampled EAGLE-3 draft trees, HSD decodes 2.9% faster than tokenwise verification on trees of the same shape and 9.0% faster than EAGLE-3, without compromising distribution fidelity.

## 2 Related Work

Follow-up research on speculative decoding (Leviathan et al., 2023) can be organized into two main phases: the drafting phase and the verification phase.

**Drafting Phase.** Drafting methods can be grouped into three categories: _(1) Single-draft._ Early SD methods (Leviathan et al., 2023) inspired PaSS (Monea et al., 2023) and Draft&Verify (Zhang et al., 2024), improving efficiency via multi-token generation or selective layer skipping. GLIDE (Du et al., 2024) (shared KV-cache) offers further speedups but requires task-specific tuning. _(2) Retrieval-based._ LLM-A (Yang et al., 2023) and ReST (He et al., 2023) generate drafts from reference texts, potentially reducing latency, but face database limitations, distribution gaps, and reliance on greedy decoding. _(3) Multi-draft._ Tree-attention frameworks—SpecInfer (Miao et al., 2024), Medusa (Cai et al., 2024), and Eagle (Li et al., 2024; Fan et al., 2026)—expand many branches, quickly exhausting memory. Medusa and Eagle also predict drafts from the target model's hidden features rather than a separate draft model, further boosting speed but requiring task-specific tuning.

**Verification Phase.** Verification methods trade fidelity for speed. Lossless approaches (Sun et al., 2023b; Yang et al., 2024; Hu et al., 2025) guarantee exact recovery but are costly. Block Verification (Sun et al., 2024) partially alleviates this bottleneck but offers low interpretability and integrity. Lossy methods—including BiLD (Kim et al., 2023), MTAD (Qin et al., 2025), DistillSpec (Zhou et al., 2024), Medusa-2 (Cai et al., 2024), SpecCascade (Narasimhan et al., 2024) and CoS (Fu et al., 2025) increase speed but compromise distribution fidelity and require task-specific tuning. In addition, Medusa and EAGLE always accept the first draft token to improve throughput, trading off exact recovery of the target distribution.

## 3 Revisiting Tokenwise Speculative Decoding

In tokenwise speculative sampling (Leviathan et al., 2023), each token _x_<sub>t</sub> is drafted from _q_(_x_<sub>t</sub>) and verified against _p_(_x_<sub>t</sub>). It is accepted with probability _h_(_x_<sub>t</sub>) = min{1, _p_(_x_<sub>t</sub>)/_q_(_x_<sub>t</sub>)}, or rejected and replaced from _P_<sub>res</sub>(_x_<sub>t</sub>). Thus the probability that _x_<sub>t</sub> is finally produced ("yielded") is:

$$P(x_t \text{ yielded}) = P(x_t \text{ drafted and accepted}) + P(\tilde{x}_t \text{ drafted and rejected}, x_t \text{ resampled}). \tag{1}$$

**Accept term.** If _x_<sub>t</sub> is proposed by _q_ and accepted,

$$P(x_t \text{ drafted and accepted}) = q(x_t)\, h(x_t) = q(x_t)\, \min\{1, p(x_t)/q(x_t)\}. \tag{2}$$

**Resampling term.** When a draft _x̃_<sub>t</sub> is rejected, the verifier resamples from

$$P_{\mathrm{res}}(x_t) = \frac{p(x_t) - \min\{p(x_t), q(x_t)\}}{\sum_{\tilde{x}_t \in V} \left(p(\tilde{x}_t) - \min\{p(\tilde{x}_t), q(\tilde{x}_t)\}\right)}.$$

The total probability of rejection is $\sum_{\tilde{x}_t \in V} q(\tilde{x}_t)(1 - h(\tilde{x}_t))$, giving

$$P(\tilde{x}_t \text{ drafted and rejected}, x_t \text{ resampled}) = \left[\sum_{\tilde{x}_t \in V} q(\tilde{x}_t)(1 - h(\tilde{x}_t))\right] P_{\mathrm{res}}(x_t). \tag{3}$$

**Final distribution.** The sum $\sum_{\tilde{x}_t \in V} q(\tilde{x}_t)(1 - h(\tilde{x}_t))$ corresponds to the total _excess mass_ assigned by the draft distribution to tokens where it allocates more probability than the target, while the denominator of _P_<sub>res</sub>(_x_<sub>t</sub>) measures the total _deficient mass_, i.e., the probability assigned by the target to tokens where it allocates more than the draft. For tokenwise distributions these match ($D_{\mathrm{LK}}(q, p) = D_{\mathrm{LK}}(p, q)$), so they cancel, yielding

$$P(x_t \text{ is yielded}) = q(x_t)h(x_t) + D_{\mathrm{LK}}(q, p)\frac{p(x_t) - q(x_t)h(x_t)}{D_{\mathrm{LK}}(p, q)} = p(x_t).$$

## 4 Theoretical Foundations of Hierarchical Speculative Decoding

For any **lossless speculative decoding**, the probability of generating an output decomposes into two parts: (1) the probability a draft is _accepted_, becoming the final output, and (2) the probability a draft is _rejected_, triggering a corrective resampling step. In _token-wise_ speculative decoding, resampling is straightforward because each token's probability is directly accessible. In contrast, full joint probabilities over sequences are intractable for auto-regressive models. **Hierarchical Speculative Decoding (HSD)** overcomes this via _hierarchical branch resampling_, where multiple resampling distributions at different levels recover _partial target distributions_, which together statistically recover the full distribution. This section formalizes the theoretical foundations.

### 4.1 Recovery of Partial Distributions

To guide recovery within accessible subsets, we extend the divergence from Leviathan et al. (2023) to partial distributions. Let _ω_ be a token or sequence, Ω the full sample space, and _p_(·), _q_(·) the target and draft distributions. For Ω′ ⊆ Ω, define the _generalized divergence_:

**Definition 1. Generalized Divergence.** Given two distributions _p_ and _q_ over a sample space Ω, and a subset Ω′ ⊆ Ω, the _generalized divergence_ over Ω′ is defined as:

$$D_{\Omega'}(p, q) = \sum_{\tilde{\omega} \in \Omega'} \max\{p(\tilde{\omega}) - q(\tilde{\omega}), 0\}. \tag{4}$$

The _generalized divergence_ _D_<sub>Ω′</sub>(_p_, _q_) measures the total _deficient mass_, i.e., how much probability mass is missing in the draft _q_ relative to the target _p_ within the subset Ω′. The reverse divergence _D_<sub>Ω′</sub>(_q_, _p_) measures the corresponding _excess mass_. In the whole space Ω, this is symmetric (see Lemma 1 in Section A.1) and reduces to the divergence from Leviathan et al. (2023) (see Lemma 2 in Section A.4), which underpins standard token-wise speculative decoding.

Next, we formalize the condition under which the partial target distribution is fully recoverable:

**Theorem 1.** **_Partial Distribution Recovery._** _A target distribution over_ Ω′ ⊆ Ω _can be fully recovered via resampling iff_ _D_<sub>Ω′</sub>(_p_, _q_) ≤ _D_<sub>Ω′</sub>(_q_, _p_)_. (See proof in Section A.2.)_

Intuitively, this ensures the "trigger mass" in the draft is sufficient to compensate for the deficit in the target distribution. Over the full space Ω, symmetry guarantees full recoverability.

### 4.2 Resampling Within the Accessible Branch

With these definitions, we analyze resampling within _accessible branches_ along a draft sequence. Although computing full joint probabilities is intractable, the probabilities of all next tokens over the vocabulary _V_ are accessible given any prefix **_X_**<sub>1:_t_−1</sub>. We define a _branch_ as:

$$\mathrm{Branch}(X_{1:t-1}) = \{X_{1:t} = (X_{1:t-1}, \tilde{x}_t) \mid \tilde{x}_t \in V\}. \tag{5}$$

Branch divergence will guide redistribution of excess probability mass to correct local deficits.

Since only joint probabilities _p_(**_X_**<sub>1:_t_</sub>) within a given branch Branch(**_X_**<sub>1:_t_−1</sub>) are available, we introduce _branch divergence_ to quantify local deficits in the draft:

### Definition 2. Branch Divergence

$$D_{\mathrm{Branch}}(p, q \mid X_{1:t-1}) = \sum_{X_{1:t} \in \mathrm{Branch}(X_{1:t-1})} \max\{p(X_{1:t}) - q(X_{1:t}), 0\} \tag{6}$$

Branch divergence captures how much probability mass is missing locally. Unlike total divergence, it is inherently asymmetric, motivating the definition of _branch asymmetry_:

### Definition 3. Asymmetry of Branch Divergence

$$\Delta_{\mathrm{Branch}}(X_{1:t-1}) = D_{\mathrm{Branch}}(p, q \mid X_{1:t-1}) - D_{\mathrm{Branch}}(q, p \mid X_{1:t-1}) \tag{7}$$

Asymmetry essentially reflects the probabilistic imbalance within the current branch. Here, Δ<sub>Branch</sub> > 0 indicates a deficit that cannot be corrected within the branch alone, while Δ<sub>Branch</sub> < 0 represents excess mass available to support other branches. It can be computed as follows:

**Theorem 2.** _Quantifying Asymmetry of Branch Divergence (see proof in Section A.3):_

$$\Delta_{\mathrm{Branch}}(X_{1:t-1}) = p(X_{1:t-1}) - q(X_{1:t-1}), \tag{8}$$

From Theorem 1 and Theorem 2, we conclude that resampling can fully recover the target distribution over a branch whenever the draft has enough probability mass to cover the deficit:

**Corollary 3.** _The target distribution over the Branch(_**_X_**<sub>1:_t_−1</sub>_) can be recovered via resampling, under the following condition:_

$$p(X_{1:t-1}) \le q(X_{1:t-1}) \quad \text{or, equivalently,} \quad r(X_{1:t-1}) \le 1 \tag{9}$$

where $r(X_{1:t-1}) = \frac{p(X_{1:t-1})}{q(X_{1:t-1})}$ denotes the probability ratio.

For drafts of length _γ_, the full target distribution cannot be recovered by applying verification solely within the accessible Branch(**_X_**<sub>1:_γ_−1</sub>). However, we observe that the unused probability mass in certain branches can be leveraged to compensate for the unrecoverable mass in other branches, from a statistical perspective. This motivates the hierarchical branch resampling approach discussed next.

### 4.3 Resampling in a Hierarchy of Accessible Branches

Accessible branch divergences naturally form a hierarchical structure that enables systematic redistribution of excess probability mass. Specifically:

### Theorem 4. Hierarchy of Branch Divergence

_The total positive asymmetry of branch divergence across child branches is equal to the parent branch divergence, and vice versa. Specifically:_

$$\sum_{\substack{\Delta_{\mathrm{Branch}}(X_{1:t-2},\tilde{x}_{t-1})>0}} \Delta_{\mathrm{Branch}}(X_{1:t-2},\tilde{x}_{t-1}) = D_{\mathrm{Branch}}(p, q \mid X_{1:t-2}), \quad \text{and vice versa,} \tag{10}$$

_where_ **_X_**<sub>1:_t_−2</sub>,_x̃_<sub>_t_−1</sub> _ranges over all possible Branches with the shared prefix_ **_X_**<sub>1:_t_−2</sub>_, and_ **_X_**<sub>1:_t_−2</sub> _is the accessible branch along the draft sequence. (See Section A.5 for the proof.)_

This result guarantees that excess mass from overrepresented branches can be aggregated to offset deficits in underrepresented branches. Thus, hierarchical branch resampling guarantees exact recovery of the target distribution, even when individual branches cannot. This provides a rigorous theoretical foundation for deriving Hierarchical Speculative Decoding.

**Algorithm 1** Naive HSD

```text
Require: Target probabilities: {p(·), ..., p(·|X_{1:γ})}
Require: Draft probabilities: {q(·), ..., q(·|X_{1:γ−1})}
Require: Draft tokens X_{1:γ} = {x_1, ..., x_γ}
1: Initialize τ = 0
2: for t in γ : 1 do
3:   Sample η_t ∼ U(0, 1)
4:   if h_t ≥ η_t then
5:     Set τ = t          #accept X_{1:t}
6:     break
7:   else
8:     Set τ = t − 1      #reject x_t
9:     continue           #step back
10:  end if
11: end for
12: if τ = γ then
13:  Sample token from p(·|X_{1:γ})          #bonus token
14: else
15:  for t in τ : γ − 1 do
16:    Sample token from P_res(· | X_{1:t})  #resample
17:  end for
18: end if
Ensure: [X_{1:τ}, x̃_{τ+1}, ..., x̃_γ]
```

**Algorithm 2** HSD

```text
Require: Target probabilities: {p(·), ..., p(·|X_{1:γ})}
Require: Draft probabilities: {q(·), ..., q(·|X_{1:γ−1})}
Require: Draft tokens X_{1:γ} = {x_1, ..., x_γ}
1: Initialize τ = 0
2: for t in γ : 1 do
3:   Sample η_t ∼ U(0, 1)
4:   if h_t ≥ η_t then
5:     Set τ = t          #accept X_{1:t}
6:     break
7:   else
8:     Set τ = t − 1      #reject x_t
9:     continue           #step back
10:  end if
11: end for
12: if τ = γ then
13:  Sample token from p(·|X_{1:γ})          #bonus token
14: else
15:  Sample token from P*_res(· | X_{1:τ})   #resample
16: end if
Ensure: [X_{1:τ}, token]
```

## 5 Hierarchical Speculative Decoding

Guided by the theoretical foundations, we first develop a _naive algorithm_ (see Section 5.1) that exactly recovers the target distribution. The procedure evaluates a candidate sequence **_X_**<sub>1:_γ_</sub> and scans backward to identify the longest accepted prefix **_X_**<sub>1:_τ_</sub>, then recursively resamples positions _τ_ + 1 through _γ_ using the corresponding distributions from the resampling hierarchy.

This naive approach, however, still requires _γ_ − _τ_ − 1 additional calls to the target model (for _τ_ < _γ_, as position _τ_ + 1 is already available from the initial target forward pass), since the subsequent resampled branches are inaccessible. To remove this overhead, we introduce _Capped Branch Resampling_, yielding our final _Hierarchical Speculative Decoding (HSD)_. HSD recovers the target distribution with just one resampling step within the accessible branches. Concretely, after the resampling step at line 15 in Algorithm 2, HSD only needs to sample from the target distribution to continue generation until _γ_, which can be replaced by another speculative decoding step, eliminating additional target calls.

### 5.1 Naive Hierarchical Speculative Decoding

Specifically, the acceptance probability is computed according to the following formula:

**_Acceptance Probability_** _h_<sub>_γ_</sub> = min{_r_(**_X_**<sub>1:_γ_</sub>), 1}, and when _t_ < _γ_:

$$h_t = \frac{D_{\mathrm{Branch}}(p, q \mid X_{1:t})}{\max\{D_{\mathrm{Branch}}(p, q \mid X_{1:t}), D_{\mathrm{Branch}}(q, p \mid X_{1:t})\}}, \tag{11}$$

_Branch Resampling Probability_ (line 16 in Algorithm 1):

$$P_{\mathrm{res}}(x_t \mid X_{1:t-1}) = \frac{\max\{p(X_{1:t}) - q(X_{1:t}), 0\}}{D_{\mathrm{Branch}}(p, q \mid X_{1:t-1})} \tag{12}$$

_Branch Divergence_ _D_<sub>Branch</sub>(_p_, _q_ | **_X_**<sub>1:_t_−1</sub>) is defined in Definition 2. By construction, the _Branch Resampling Probability_ is defined within the accessible Branch(**_X_**<sub>1:_t_−1</sub>), i.e., _P_<sub>res</sub>(**_X_**<sub>1:_t_</sub> | Branch(**_X_**<sub>1:_t_−1</sub>)), which reduces to the token-level form _P_<sub>res</sub>(_x_<sub>t</sub> | **_X_**<sub>1:_t_−1</sub>).

The probability of the Target Model generating a sequence **_X_**<sub>1:_γ_</sub> can be decomposed into two disjoint events: (i) full acceptance of the draft, or (ii) at least one rejection followed by resampling:

$$P(X_{1:\gamma} \text{ is yielded}) = P(X_{1:\gamma} \text{ is sampled as draft, } X_{1:\gamma} \text{ is accepted}) + \sum_{\tilde{X}_{1:\gamma} \neq X_{1:\gamma}} P(\tilde{X}_{1:\gamma} \text{ sampled and rejected, } X_{1:\gamma} \text{ resampled}). \tag{13}$$

_Accept term:_ probability for the case when **_X_**<sub>1:_γ_</sub> is sampled as draft and then directly accepted.

$$P(X_{1:\gamma} \text{ is sampled as draft, } X_{1:\gamma} \text{ is accepted}) = \underbrace{q(X_{1:\gamma})}_{\text{sample probability}} \underbrace{\min\{r(X_{1:\gamma}), 1\}}_{\text{accept probability at } \gamma} \tag{14}$$

If _r_(**_X_**<sub>1:_γ_</sub>) ≤ 1, this equals the target probability _p_(**_X_**<sub>1:_γ_</sub>). Otherwise, it is equal to _q_(**_X_**<sub>1:_γ_</sub>), and the residual probability _p_(**_X_**<sub>1:_γ_</sub>) − _q_(**_X_**<sub>1:_γ_</sub>) is compensated via resampling.

_Resampling term (partially resampled):_ This term accounts for all cases where **_X_**<sub>1:_γ_</sub> is obtained by resampling. Note that the accepted prefix must exactly match the corresponding subsequence of **_X_**<sub>1:_γ_</sub> for this contribution to apply. Therefore, we can further decompose it by summing over all possible positions _τ_ + 1 of the first rejected token, with _τ_ being the length of the longest accepted prefix:

$$\sum_{\tau=0}^{\gamma-1}\sum_{\tilde{X}_{\tau+1:\gamma}} P(\tilde{X}_{1:\gamma} \text{ sampled and rejected}, X_{1:\gamma} \text{ resampled}) = \sum_{\tau=0}^{\gamma-1}\sum_{\tilde{X}_{\tau+1:\gamma}} q(X_{1:\tau}\tilde{X}_{\tau+1:\gamma}) \cdot \prod_{t=\tau+1}^{\gamma}(1-h_t) \cdot h_\tau \cdot \prod_{t=\tau+1}^{\gamma} P_{\mathrm{res}}(x_t \mid X_{1:t-1}) \tag{15}$$

**Explanation of terms:**

1. **Sampling:** _q_(**_X_**<sub>1:_τ_</sub>**_X̃_**<sub>_τ_+1:_γ_</sub>) is the probability of generating the initial draft sequence.
2. **Backward Scan:** $\prod_{t=\tau+1}^{\gamma}(1-h_t)$ corresponds to scanning backward from the end, rejecting tokens until the first accepted prefix is found.
3. **Acceptance:** _h_<sub>_τ_</sub> is the probability of accepting the longest prefix **_X_**<sub>1:_τ_</sub>.
4. **Resampling:** $\prod_{t=\tau+1}^{\gamma} P_{\mathrm{res}}(x_t)$ resamples the remaining positions to recover exactly the target probability.

This decomposition defines the procedure underlying Algorithm 1 and provides the basis for its provable losslessness. The complete proof is given in Section B.2, together with an illustrative example Section B.1 showing how naive HSD recovers the target distribution.

### 5.2 Hierarchical Speculative Decoding with Capped Branch Resampling

To introduce the capped branch sampling, we first define the _Maximum Prefix Ratio Index_.

**Definition 4. Maximum Prefix Ratio Index** For candidate tokens **_X_**<sub>1:_t_</sub>, the _Maximum Prefix Ratio Index_ _m_(**_X_**<sub>1:_t_</sub>) is the position in the prefix **_X_**<sub>1:_t_−1</sub> where the joint probability ratio _r_(**_X_**<sub>1:_i_</sub>) is maximized; if no prefix exceeds 1, we set _m_(**_X_**<sub>1:_t_</sub>) = 0:

$$m(X_{1:t}) = \arg\max_{1 \le i < t} r(X_{1:i}) \quad \text{or } 0 \text{ if } \max_{1 \le i < t} r(X_{1:i}) \le 1.$$

Based on the _Maximum Prefix Ratio Index_, we define the _Capped Prefix Ratio_ _r_<sup>∗</sup> as follows:

### Definition 5. Capped Prefix Ratio

$$r^*(X_{1:t}) = \min\{r(X_{1:m(X_{1:t})}), 1\}\, r(X_{m(X_{1:t})+1:t}). \tag{16}$$

By Definition 4, either _m_(**_X_**<sub>1:_t_</sub>) > 0 with _r_(**_X_**<sub>1:_m_(**_X_**<sub>1:_t_</sub>)</sub>) > 1, or _m_(**_X_**<sub>1:_t_</sub>) = 0 with _r_(**_X_**<sub>1:0</sub>) = 1; in both cases min{_r_(**_X_**<sub>1:_m_(**_X_**<sub>1:_t_</sub>)</sub>), 1} = 1, so Equation (16) simplifies to $r^*(X_{1:t}) = r(X_{m(X_{1:t})+1:t})$.

Then we define the _Capped Branch Divergence_:

### Definition 6. Capped Branch Divergence

$$D^*_{\mathrm{Branch}}(p, q \mid X_{1:t-1}) = \sum_{\substack{X_{1:t} \in \mathrm{Branch}(X_{1:t-1});\\ r^*(X_{1:t}) > 1}} (r^*(X_{1:t}) - 1)\, q(X_{1:t}) \tag{17}$$

$$D^*_{\mathrm{Branch}}(q, p \mid X_{1:t-1}) = \sum_{\substack{X_{1:t} \in \mathrm{Branch}(X_{1:t-1});\\ r^*(X_{1:t}) \le 1}} (1 - r^*(X_{1:t}))\, q(X_{1:t}) \tag{18}$$

Finally, the acceptance probability is computed according to the following formula:

_Acceptance Probability_ _h_<sub>_γ_</sub> = min{_r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>), 1}, and when _t_ < _γ_:

$$h_t = \frac{D^*_{\mathrm{Branch}}(p, q \mid X_{1:t})}{D^*_{\mathrm{Branch}}(q, p \mid X_{1:t})}, \tag{19}$$

_Capped Branch Resampling Probability_ (line 15 in Algorithm 2):

$$P^*_{\mathrm{res}}(x_t \mid X_{1:t-1}) = \frac{\max\{q(X_{1:t})(r^*(X_{1:t}) - 1), 0\}}{D^*_{\mathrm{Branch}}(p, q \mid X_{1:t-1})} \tag{20}$$

We refer to the above strategy as _Capped Branch Resampling_. It plays a central role in enabling efficient resampling within the hierarchical branch resampling framework. The resampling distribution in Equation (20) enables recovery of the full target distribution with only a single resampling step for branches with negative asymmetry. The remaining positions can then be directly sampled from the target model, aligning with the start of the next speculative decoding step and thus incurring no extra computational cost.

We briefly clarify the core mechanism by which capping preserves the target joint distribution. From Definition 5 and Definition 6, it follows that $D^*_{\mathrm{Branch}}(p, q \mid X_{1:t-1}) = \sum_{X_{1:t} \in \mathrm{Branch}(X_{1:t-1})} \max\{q(X_{1:m(X_{1:t})}) p(X_{m(X_{1:t})+1:t}) - q(X_{1:t}), 0\}$. Through the acceptance probability and resampling probability at position _t_, we essentially guarantee that the probability of obtaining **_X_**<sub>1:_t_</sub> is equal to $q(X_{1:m(X_{1:t})}) p(X_{m(X_{1:t})+1:t})$, partially recovering the probability of the fragment **_X_**<sub>_m_(**_X_**<sub>1:_t_</sub>)+1:_t_</sub>. And the deficient probability mass $p(X_{1:m(X_{1:t})}) - q(X_{1:m(X_{1:t})})$ is statistically recovered from the resampling distributions in higher hierarchies, which corresponds to the fragments **_X̃_**<sub>1:_m_(**_X_**<sub>1:_t_</sub>)</sub> of other trajectories. An illustrative example in Section C.1 demonstrates how the algorithm recovers loss over the entire path, with a further explanation of the capped ratio provided in Section C.3.

### 5.3 Computational Efficiency

The verification stage in HSD adds negligible overhead compared to the savings from reduced target model forward passes. Thanks to parallelized computations across both the vocabulary and draft positions, HSD is nearly as efficient as tokenwise verification. Runtime measurements (Appendix H) show that verification accounts for less than 1% of total decoding time, with the majority still spent on draft and target forward passes. These results demonstrate that HSD is not only theoretically lossless but also practically efficient, as further confirmed by our experiments in Section 6.

### 5.4 Illustrative Example

We use a GSM8K question as a running example to demonstrate HSD (see Figure 2). This example emphasizes the hierarchical acceptance mechanism and the capping behavior that are key to HSD.

**Next-token probabilities.** Under the given prefix, the large (target) and small (draft) models produce the next-token probabilities:

$$\{p(\cdot \mid X_{1:\gamma})\} = \{0.7156, 1.0000, 1.0000, 1.0000, 0.0000, 0.0000, 0.0000, 1.0000, 0.0000, 0.4968\},$$
$$\{q(\cdot \mid X_{1:\gamma})\} = \{0.8771, 0.7900, 0.6514, 0.2592, 0.6773, 0.1490, 0.5775, 1.0000, 0.4611, 0.3630\}.$$

The corresponding draft tokens are: {_she_, _work_, _ed_, _45_, _-_, _40_, _=_, _5_, _hours_, _of_}.

**Joint probabilities and ratios.** We compute the joint probabilities along the draft:

$$\{p(X_{1:t})\}_{t=1}^{\gamma} = \{0.7156, 0.7156, 0.7156, 0.7156, 0, 0, 0, 0, 0, 0\},$$
$$\{q(X_{1:t})\}_{t=1}^{\gamma} = \{0.8771, 0.6929, 0.4513, 0.1170, 0.0792, 0.0118, 0.0068, 0.0068, 0.0031, 0.0011\},$$
$$\{r(X_{1:t})\}_{t=1}^{\gamma} = \{0.8159, 1.0327, 1.5855, 6.1171, 0, 0, 0, 0, 0, 0\}.$$

These ratios exhibit early growth above 1 (at _t_ = 2, 3, 4) and collapse to 0 once the target probability vanishes (from _t_ ≥ 5).

**Maximum prefix indices and capped ratios.** Following Definition 4 and Definition 5, the maximum prefix indices and capped ratios are $\{m(X_{1:t})\}_{t=1}^{\gamma} = \{0, 0, 2, 3, 4, 4, 4, 4, 4, 4\}$ and $\{r^*(X_{1:t})\}_{t=1}^{\gamma} = \{0.8159, 1.0327, 1.5352, 3.8580, 0, 0, 0, 0, 0, 0\}$ (with clamped values $\min\{1, r^*(X_{1:t})\} = \{0.8159, 1, 1, 1, 0, 0, 0, 0, 0, 0\}$).

**Capped branch divergences and acceptance.** On the full vocabulary branch Branch(**_X_**<sub>1:_t_</sub>), we evaluate the capped branch divergences:

$$\{D^*_{\mathrm{Branch}}(p, q \mid X_{1:t})\}_{t=1}^{\gamma} = \{0.0227, 0.2416, 0.3343, 0.0991, 0, 0, 0, 0, 0, 0\},$$
$$\{D^*_{\mathrm{Branch}}(q, p \mid X_{1:t})\}_{t=1}^{\gamma} = \{0.1842, 0.2416, 0.3343, 0.0991, 0.0792, 0.0118, 0.0068, 0.0068, 0.0031, 0.0011\}.$$

The hierarchical acceptance (Eq. 19) then yields $\{h_t\}_{t=1}^{\gamma} = \{0.1231, 1, 1, 1, 0, 0, 0, 0, 0, 0\}$.

Acceptance saturates at _t_ = 2, 3, 4, implying the first four tokens are validated, i.e., _n_<sub>match</sub> = 4.

**Comparison to tokenwise verification.** For a tokenwise baseline that validates strictly left-to-right, the per-position magnitudes are $\{h_t^{\mathrm{tokenwise}}\}_{t=1}^{\gamma} = \{0.8159, 1, 1, 1, 0, 0, 0, 1, 0, 1\}$. Since the baseline commits at the first position, an initial _h_<sub>1</sub> = 0.8159 may trigger rejection and discard the entire draft block.

**GSM8K Example**

Eliza’s rate per hour for the first 40 hours she works each week is $10. She also receives an overtime pay of 1.2 times her regular hourly rate. If Eliza worked for 45 hours this week, how much are her earnings for this week?

To determine Eliza’s earnings for the week, we need to calculate both her regular pay and her overtime pay.

1. **Calculate Regular Pay:**

   - Eliza’s regular rate is $10 per hour.

   - She worked 40 hours at her regular rate.

   - Regular pay: 40 hours × $10/hour = $400.

2. **Calculate Overtime Pay:**

   - Eliza worked a total of 45 hours, so

Figure 2: GSM8K question with the generated prefix. The text shown is the printed output of the decoded string in Markdown format.

## 6 Experiments

In this section, we empirically demonstrate the superiority of HSD with comparison on various benchmarks and configurations, comprehensive ablation studies, and in-depth analysis of results.

### 6.1 Experiment Setting

**Experiments Setup.** Experiments are conducted with the widely adopted GPTQ-quantized 8-bit instruction-tuned Qwen2.5 series (Bai et al., 2023). By default, we employ the 0.5B as the draft model and 72B as the target model, with a temperature of 1. We leverage GSM8K (Cobbe et al., 2021) for mathematical problem-solving, HumanEval (Chen et al., 2021) for code generation, and CNN/DailyMail (See et al., 2017) for text summarization. All experiments were conducted on a single NVIDIA H20 GPU with 96 GB of memory, unless otherwise specified.

**Baselines and Metrics.** We compare two lossless verification methods—Token-wise and Blockwise—using two metrics: _Block Efficiency_ (tokens/step) and _Decoding Speed_ (tokens/second). _Block Efficiency_ measures the average tokens generated per serial call to the target model, reflecting intrinsic efficiency independent of hardware. _Decoding Speed_ indicates tokens produced per second for practical reference. Additional details and extended evaluations are in Section E.

### 6.2 Experiment Results

**Main results.** Table 1 reports single-draft performance on the Qwen2.5 suite (0.5B draft; 14B, 32B, and 72B targets). In lossless mode, single-draft HSD coincides with Blockwise verification (Theorem 7), improving over Tokenwise verification by **3.1% in BE** and **3.1% in DS** on average across all nine settings (1.4%–2.3% BE on GSM8K, 2.1%–5.8% on HumanEval, and 1.7%–4.6% on CNN/DailyMail). The HSD (fast) rows were measured with an earlier lossy variant that omitted the prefix cap of Definition 5 in the full-draft test (kept in the code as optional fast mode); this variant yields **5.2%–5.4%** BE at 14B/32B and **3.3%** at 72B on GSM8K (up to **10.7%** DS), **3.3%–12.3%** BE and **4.4%–11.4%** DS on HumanEval, and **4.2%–8.4%** BE and **3.6%–7.2%** DS on CNN/DailyMail, averaging **6.2% in BE** and **6.7% in DS**. The gaps over Blockwise in Tables 1 and 3 arise from that uncapped test and run-to-run variation (Section I).

Table 1: Single-draft Block Efficiency (BE) and Decoding Speed (DS) on Qwen2.5 (percentage gains over Tokenwise in parentheses). In lossless mode, single-draft HSD coincides with Blockwise (bold). † Earlier lossy uncapped variant (fast mode; Section I).

| Method | Block Efficiency (Tokens/Step) | | | Decoding Speed (Tokens/Second) | | |
|---|---|---|---|---|---|---|
| | 14B | 32B | 72B | 14B | 32B | 72B |
| **GSM8K** | | | | | | |
| Tokenwise | 5.99 | 6.14 | 6.44 | 82.28 | 53.87 | 31.49 |
| **Blockwise (= HSD)** | **6.13 (+2.3%)** | **6.26 (+2.0%)** | **6.53 (+1.4%)** | **86.06 (+4.6%)** | **54.91 (+1.9%)** | **31.79 (+1.0%)** |
| HSD (fast)† | 6.30 (+5.2%) | 6.47 (+5.4%) | 6.65 (+3.3%) | 91.05 (+10.7%) | 57.12 (+6.0%) | 32.52 (+3.3%) |
| **HumanEval** | | | | | | |
| Tokenwise | 4.83 | 4.89 | 5.23 | 74.21 | 45.68 | 26.31 |
| **Blockwise (= HSD)** | **5.11 (+5.8%)** | **5.15 (+5.3%)** | **5.34 (+2.1%)** | **78.14 (+5.3%)** | **48.15 (+5.4%)** | **26.96 (+2.5%)** |
| HSD (fast)† | 5.29 (+9.5%) | 5.49 (+12.3%) | 5.40 (+3.3%) | 81.09 (+9.3%) | 50.88 (+11.4%) | 27.48 (+4.4%) |
| **CNN/DailyMail** | | | | | | |
| Tokenwise | 2.39 | 2.36 | 2.35 | 37.28 | 21.89 | 11.90 |
| **Blockwise (= HSD)** | **2.50 (+4.6%)** | **2.42 (+2.5%)** | **2.39 (+1.7%)** | **38.54 (+3.4%)** | **22.31 (+1.9%)** | **12.10 (+1.7%)** |
| HSD (fast)† | 2.59 (+8.4%) | 2.46 (+4.2%) | 2.45 (+4.3%) | 39.96 (+7.2%) | 22.78 (+4.1%) | 12.33 (+3.6%) |

**Multi-draft.** To evaluate HSD beyond a single draft, we compare it against tokenwise Recursive Rejection Sampling (RRS) with replacement (Yang et al., 2024), which scales cleanly without tree attention; Blockwise verification does not directly extend to this setting and is omitted. Table 2 reports the 11-draft comparison from the earlier lossy implementation (averaging 5.9% higher BE and 4.7% higher DS over tokenwise RRS), which has not been re-run in lossless mode at 72B scale. On small synthetic distributions, exact enumeration confirms that lossless Algorithm 3 matches the target distribution (TV ≤ 5 × 10<sup>−16</sup>) and accepts 0.3%–3.3% more tokens per step than RRS with replacement (Section I).

Table 2: Single-draft and multi-draft comparison against tokenwise verification (Qwen2.5-0.5B/72B; percentage gains over the corresponding Tokenwise baseline in parentheses). † Earlier lossy implementation, not re-run in lossless mode for multi-draft (Section I).

| Method | Block Efficiency (Tokens/Step) | | | Decoding Speed (Tokens/Second) | | |
|---|---|---|---|---|---|---|
| | GSM8K | HumanEval | CNN/DailyMail | GSM8K | HumanEval | CNN/DailyMail |
| Tokenwise | 6.44 | 5.23 | 2.35 | 31.49 | 26.31 | 11.90 |
| **Blockwise (= HSD)** | **6.53 (+1.4%)** | **5.34 (+2.1%)** | **2.39 (+1.7%)** | **31.79 (+1.0%)** | **26.96 (+2.5%)** | **12.10 (+1.7%)** |
| HSD (fast)† | 6.65 (+3.3%) | 5.40 (+3.3%) | 2.45 (+4.3%) | 32.52 (+3.3%) | 27.48 (+4.4%) | 12.33 (+3.6%) |
| Tokenwise Multi-draft | 8.65 | 7.96 | 3.79 | 37.66 | 35.72 | 15.38 |
| HSD Multi-draft† | 8.89 (+2.8%) | 8.26 (+3.8%) | 4.21 (+11.1%) | 38.41 (+2.0%) | 36.83 (+3.1%) | 16.75 (+8.9%) |

**Ablation on Temperature.** Across temperatures _t_ ∈ {0.6, 0.8, 1.0} (Table 3(a)), lossless single-draft HSD (Blockwise row) consistently outperforms Tokenwise verification, with larger gains at higher entropy (_t_ = 1.0). The HSD (fast) row reflects the earlier uncapped variant (Section I).

**Ablation on Draft Length.** Across draft lengths _γ_ ∈ {5, 10, 15} (Table 3(b)), lossless single-draft HSD (Blockwise row) scales steadily over Tokenwise verification, reaching 7.74 tokens/step and 51.75 tokens/second at _γ_ = 15 (+1.7% BE, +1.4% DS); the HSD (fast) row reaches 7.88 tokens/step and 52.95 tokens/second under the earlier uncapped variant (Section I).

Table 3: Ablations on sampling temperature and draft length on GSM8K (Qwen2.5-0.5B/72B). Lossless single-draft HSD matches Blockwise (bold). † Earlier lossy uncapped variant (Section I).

(a) Ablation on temperature (_γ_ = 10).

| Method | Block Efficiency | | | Decoding Speed | | |
|---|---|---|---|---|---|---|
| | _t_ = 0.6 | _t_ = 0.8 | _t_ = 1.0 | _t_ = 0.6 | _t_ = 0.8 | _t_ = 1.0 |
| Tokenwise | 6.81 | 6.70 | 6.44 | 32.86 | 32.18 | 31.49 |
| **Blockwise (= HSD)** | **6.83** | **6.74** | **6.53** | **33.07** | **32.33** | **31.79** |
| HSD (fast)† | 6.86 | 6.79 | 6.65 | 33.21 | 32.90 | 32.52 |

(b) Ablation on draft length (_t_ = 1.0).

| Method | Block Efficiency | | | Decoding Speed | | |
|---|---|---|---|---|---|---|
| | _γ_ = 5 | _γ_ = 10 | _γ_ = 15 | _γ_ = 5 | _γ_ = 10 | _γ_ = 15 |
| Tokenwise | 4.48 | 6.44 | 7.61 | 12.01 | 31.49 | 51.03 |
| **Blockwise (= HSD)** | **4.52** | **6.53** | **7.74** | **12.14** | **31.79** | **51.75** |
| HSD (fast)† | 4.59 | 6.65 | 7.88 | 12.35 | 32.52 | 52.95 |

**Extended Results.** We conducted additional experiments using Llama-3.1-70B-Instruct and Llama3.1-8B-Instruct pair (non-quantized version), with model weights distributed on 8 H20 GPUs. The results are shown in Table 4a. Moreover, we integrated HSD into EAGLE-3 with Llama-3.1-8B-Instruct in Table 4b. EAGLE-3 drafts its tree by top-_k_, so every draft probability is 1, and with such deterministic drafts no lossless verifier accepts more tokens than tokenwise verification. We therefore let the EAGLE-3 draft head sample its tree at _T_ = 1 and verify it with HSD, which block-verifies paths of first-drawn children and continues with the next child under the resampling distribution when a path stops. HSD decodes 2.9% faster than recursive rejection sampling without replacement (RRSw) on trees of the same shape and 9.0% faster than EAGLE-3 with its default tree. Although this advantage over deterministic top-_k_ drafting is specific to stochastic decoding (_T_ > 0), matched-temperature sampling (_T_ = 1) with exact rejection sampling is increasingly the practical regime for both RL training rollouts—where preserving the exact on-policy distribution under rising entropy is critical and greedy drafting degrades sharply (Li et al., 2026)—and realistic open-ended serving workloads (Liu et al., 2026; Zhou et al., 2026; GLM Team, 2026); see Section I for the setup and further results.

Table 4: Extended results. (a) Llama-3.1-8B/70B on GSM8K; lossless single-draft HSD matches Blockwise (bold), while † uses the earlier lossy implementation (Section I). (b) EAGLE-3 on Llama-3.1-8B-Instruct over six tasks: the draft head samples its tree (the spine tree of Table A.5), verified by RRSw or lossless tree HSD; speedup is relative to EAGLE-3.

(a) Evaluation using the Llama-3.1 model family.

| Method | Single-draft Block Eff. | Single-draft Decoding Speed | Multi-draft Block Eff. | Multi-draft Decoding Speed |
|---|---|---|---|---|
| Tokenwise | 6.83 | 8.41 | 8.72 | 10.21 |
| **Blockwise (= HSD)** | **7.32 (+7.2%)** | **8.87 (+5.5%)** | N/A | N/A |
| HSD† | 7.43 (+8.8%) | 9.18 (+9.2%) | 9.00 (+3.2%) | 11.02 (+7.9%) |

(b) Integration with EAGLE-3.

| Tree | Verifier | Block Eff. | Speedup |
|---|---|---|---|
| EAGLE-3 | Tokenwise | 4.22 | – |
| Sampled | RRSw | 4.38 (+3.8%) | +6.0% |
| **Sampled** | **HSD (Ours)** | **4.51 (+6.9%)** | **+9.0%** |

## 7 Conclusion

We introduced _Hierarchical Speculative Decoding_ (HSD), a lossless verification framework based on hierarchical branch resampling. For a single draft, HSD recovers the exact acceptance rule and expected length of blockwise verification from a branch-mass perspective. Because its residuals are defined per branch, the same principle extends directly to multi-draft verification and sampled draft trees: integrated with EAGLE-3 on sampled trees, lossless tree HSD decodes 2.9% faster than tokenwise tree verification (RRSw) and 9.0% faster than default EAGLE-3 without altering the target distribution.

## References

- Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. _arXiv preprint arXiv:2303.08774_, 2023.
- Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, et al. Qwen technical report. _arXiv preprint arXiv:2309.16609_, 2023.
- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads. In _International Conference on Machine Learning_, pages 5209–5235. PMLR, 2024.
- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code, 2021. URL https://arxiv.org/abs/2107.03374.
- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems, 2021. URL https://arxiv.org/abs/2110.14168.
- Cunxiao Du, Jing Jiang, Xu Yuanchen, Jiawei Wu, Sicheng Yu, Yongqi Li, Shenggui Li, Kai Xu, Liqiang Nie, Zhaopeng Tu, et al. Glide with a cape: a low-hassle method to accelerate speculative decoding. In _Proceedings of the 41st International Conference on Machine Learning_, pages 11704–11720, 2024.
- Jiaming Fan, Daming Cao, Xiangzhong Luo, Jiale Fu, Chonghan Liu, and Xu Yang. Flatter tokens are more valuable for speculative draft model training. _arXiv preprint arXiv:2601.18902_, 2026.
- Jonathan Frankle and Michael Carbin. The lottery ticket hypothesis: Finding sparse, trainable neural networks. _arXiv preprint arXiv:1803.03635_, 2018.
- Jiale Fu, Yuchu Jiang, Junkai Chen, Jiaming Fan, Xin Geng, and Xu Yang. Fast large language model collaborative decoding via speculation. In _International Conference on Machine Learning_, pages 17764–17782. PMLR, 2025.
- GLM Team. GLM-5.2: Built for long-horizon tasks. https://z.ai/blog/glm-5.2, 2026. Z.ai blog.
- Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. _arXiv preprint arXiv:2501.12948_, 2025.
- Zhenyu He, Zexuan Zhong, Tianle Cai, Jason D Lee, and Di He. Rest: Retrieval-based speculative decoding. _arXiv preprint arXiv:2311.08252_, 2023.
- Zhengmian Hu, Tong Zheng, Vignesh Viswanathan, Ziyi Chen, Ryan A Rossi, Yihan Wu, Dinesh Manocha, and Heng Huang. Towards optimal multi-draft speculative decoding. _arXiv preprint arXiv:2502.18779_, 2025.
- Sehoon Kim, Karttikeya Mangalam, Suhong Moon, Jitendra Malik, Michael W Mahoney, Amir Gholami, and Kurt Keutzer. Speculative decoding with big little decoder. _Advances in Neural Information Processing Systems_, 36:39236–39256, 2023.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning_, pages 19274–19286. PMLR, 2023.
- Yucheng Li, Huiqiang Jiang, Yang Xu, Jianxin Yang, Yi Zhang, Yizhong Cao, Yuhao Shen, Fan Zhou, Rui Men, Jianwei Zhang, An Yang, Bowen Yu, Bo Zheng, Fei Huang, Junyang Lin, Dayiheng Liu, and Jingren Zhou. Breaking entropy bounds: Accelerating RL training via MTP with rejection sampling. _arXiv preprint arXiv:2606.12370_, 2026.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle: speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning_, pages 28935–28948, 2024.
- Hong Liu, Rui Cen, Junhan Shi, Guangshuo Qin, Jiebin Zhang, Tianyu Liu, Runzhi Fan, Guoliang Zhao, Ruobing Xie, Kai Zhang, Song Liu, Guanghua Yu, and Jianchen Zhu. AngelSpec: Towards real-world high performance inference with speculative decoding. _arXiv preprint arXiv:2607.25852_, 2026.
- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_, pages 932–949, 2024.
- Giovanni Monea, Armand Joulin, and Edouard Grave. Pass: Parallel speculative sampling. _arXiv preprint arXiv:2311.13581_, 2023.
- Harikrishna Narasimhan, Wittawat Jitkrittum, Ankit Singh Rawat, Seungyeon Kim, Neha Gupta, Aditya Krishna Menon, and Sanjiv Kumar. Faster cascades via speculative decoding. _arXiv preprint arXiv:2405.19261_, 2024.
- OpenAI. Openai o1 system card. https://arxiv.org/abs/2412.16720, 2024. Accessed: 2025-05-12.
- Yingzhe Peng, Gongrui Zhang, Miaosen Zhang, Zhiyuan You, Jie Liu, Qipeng Zhu, Kai Yang, Xingzhong Xu, Xin Geng, and Xu Yang. Lmm-r1: Empowering 3b lmms with strong reasoning abilities through two-stage rule-based rl. _arXiv preprint arXiv:2503.07536_, 2025.
- Zongyue Qin, Ziniu Hu, Zifan He, Neha Prakriya, Jason Cong, and Yizhou Sun. Optimized multi-token joint decoding with auxiliary model for llm inference. In _The Thirteenth International Conference on Learning Representations_, 2025.
- Abigail See, Peter J. Liu, and Christopher D. Manning. Get to the point: Summarization with pointer-generator networks. In _Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 1073–1083, Vancouver, Canada, July 2017. Association for Computational Linguistics. doi: 10.18653/v1/P17-1099. URL https://www.aclweb.org/anthology/P17-1099.
- Sheng Shen, Zhen Dong, Jiayu Ye, Linjian Ma, Zhewei Yao, Amir Gholami, Michael W Mahoney, and Kurt Keutzer. Q-bert: Hessian based ultra low precision quantization of bert. In _Proceedings of the AAAI Conference on Artificial Intelligence_, volume 34, pages 8815–8821, 2020.
- Mingjie Sun, Zhuang Liu, Anna Bair, and J Zico Kolter. A simple and effective pruning approach for large language models. _arXiv preprint arXiv:2306.11695_, 2023a.
- Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, and Felix Yu. Spectr: Fast speculative decoding via optimal transport. _Advances in Neural Information Processing Systems_, 36:30222–30242, 2023b.
- Ziteng Sun, Uri Mendlovic, Yaniv Leviathan, Asaf Aharoni, Ahmad Beirami, Jae Hun Ro, and Ananda Theertha Suresh. Block verification accelerates speculative decoding. _arXiv preprint arXiv:2403.10444_, 2024.
- Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_, 2023.
- Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Remi Louf, Morgan Funtowicz, Joe Davison, Sam Shleifer, Patrick von Platen, Clara Ma, Yacine Jernite, Julien Plu, Canwen Xu, Teven Le Scao, Sylvain Gugger, Mariama Drame, Quentin Lhoest, and Alexander Rush. Transformers: State-of-the-art natural language processing. In Qun Liu and David Schlangen, editors, _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations_, pages 38–45, Online, October 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.emnlp-demos.6. URL https://aclanthology.org/2020.emnlp-demos.6/.
- Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. Smoothquant: Accurate and efficient post-training quantization for large language models. In _International Conference on Machine Learning_, pages 38087–38099. PMLR, 2023.
- Nan Yang, Tao Ge, Liang Wang, Binxing Jiao, Daxin Jiang, Linjun Yang, Rangan Majumder, and Furu Wei. Inference with reference: Lossless acceleration of large language models. _arXiv preprint arXiv:2304.04487_, 2023.
- Sen Yang, Shujian Huang, Xinyu Dai, and Jiajun Chen. Multi-candidate speculative decoding. _arXiv preprint arXiv:2401.06706_, 2024.
- Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, et al. Dapo: An open-source llm reinforcement learning system at scale. _arXiv preprint arXiv:2503.14476_, 2025.
- Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. Draft& verify: Lossless large language model acceleration via self-speculative decoding. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 11263–11282, 2024.
- Yongchao Zhou, Kaifeng Lyu, Ankit Singh Rawat, Aditya Krishna Menon, Afshin Rostamizadeh, Sanjiv Kumar, Jean-François Kagy, and Rishabh Agarwal. Distillspec: Improving speculative decoding via knowledge distillation. In _The Twelfth International Conference on Learning Representations_, 2024.
- Yuxuan Zhou, Junyuan Shang, Tianyu Wang, Chunrui Zheng, Zichang Liu, Wenbin Chang, Shuohuan Wang, and Dianhai Yu. ECHO: Efficient causal self-recursion beyond auxiliary multi-token prediction. _arXiv preprint arXiv:2610.24766_, 2026.

## Appendix

### A Theoretical Foundation

#### A.1 Symmetry of Total Divergence

**Lemma 1.** **_Symmetry of Total Divergence._**

$$D_\Omega(p, q) = D_\Omega(q, p). \tag{A.1}$$

_Proof._ From Definition 1, we know:

$$D_\Omega(p, q) - D_\Omega(q, p) = \sum_{\tilde{\omega} \in \Omega} \max\{p(\tilde{\omega}) - q(\tilde{\omega}), 0\} - \sum_{\tilde{\omega} \in \Omega} \max\{q(\tilde{\omega}) - p(\tilde{\omega}), 0\}$$
$$= \sum_{\substack{\tilde{\omega} \in \Omega\\ p(\tilde{\omega}) \ge q(\tilde{\omega})}} (p(\tilde{\omega}) - q(\tilde{\omega})) - \sum_{\substack{\tilde{\omega} \in \Omega\\ q(\tilde{\omega}) > p(\tilde{\omega})}} (q(\tilde{\omega}) - p(\tilde{\omega}))$$
$$= \sum_{\tilde{\omega} \in \Omega} p(\tilde{\omega}) - \sum_{\tilde{\omega} \in \Omega} q(\tilde{\omega})$$
$$= 0 \quad \text{(since both } p \text{ and } q \text{ sum to 1 over the full sample space } \Omega\text{)} \tag{A.2}$$

Thus, _D_<sub>Ω</sub>(_p_, _q_) = _D_<sub>Ω</sub>(_q_, _p_), completing the proof.

#### A.2 Partial Distribution Recovery

_Proof of Theorem 1._ Let _P_(_w_ is yielded) denote the total probability of producing _w_ ∈ Ω′. By construction, this can be decomposed as

$$P(w \text{ is yielded}) = P(w \text{ is drafted \& accepted}) + P(w \text{ is drafted \& rejected}, w \text{ is resampled}), \tag{A.3}$$

where acceptance occurs with probability _h_(_w_) = min{_p_(_w_)/_q_(_w_), 1}, and resampling follows the distribution _P_<sub>res</sub>(· | Ω′) with total trigger mass _D_<sub>Ω′</sub>(_q_, _p_). Here, the total trigger mass represents the sum of probabilities of all draft outcomes in Ω′ that are rejected. Hence,

$$P(w \text{ is yielded}) = h(w)\, q(w) + D_{\Omega'}(q, p)\, P_{\mathrm{res}}(w \mid \Omega'). \tag{A.4}$$

Noting that _h_(_w_) _q_(_w_) = min{_p_(_w_), _q_(_w_)}, we have

$$P(w \text{ is yielded}) = \min\{p(w), q(w)\} + D_{\Omega'}(q, p)\, P_{\mathrm{res}}(w \mid \Omega'). \tag{A.5}$$

To match the target distribution exactly (_P_(_w_ is yielded) = _p_(_w_)), we require

$$P_{\mathrm{res}}(w \mid \Omega') = \frac{p(w) - \min\{p(w), q(w)\}}{D_{\Omega'}(q, p)} = \frac{\max\{p(w) - q(w), 0\}}{D_{\Omega'}(q, p)}. \tag{A.6}$$

Summing over all _w_ ∈ Ω′ gives

$$\sum_{w \in \Omega'} P_{\mathrm{res}}(w \mid \Omega') = \frac{D_{\Omega'}(p, q)}{D_{\Omega'}(q, p)}. \tag{A.7}$$

For _P_<sub>res</sub>(· | Ω′) to be a valid probability distribution, this sum must not exceed 1. Therefore, the necessary and sufficient condition is

$$D_{\Omega'}(p, q) \le D_{\Omega'}(q, p), \tag{A.8}$$

which completes the proof.

#### A.3 Quantification Analysis of Asymmetry

_Proof._ From Definition 3 and Definition 2, we obtain:

$$\Delta_{\mathrm{Branch}}(X_{1:t-1}) = \sum_{X_{1:t} \in \mathrm{Branch}(X_{1:t-1})} \max\{p(X_{1:t}) - q(X_{1:t}), 0\} - \sum_{X_{1:t} \in \mathrm{Branch}(X_{1:t-1})} \max\{q(X_{1:t}) - p(X_{1:t}), 0\}$$
$$= \sum_{X_{1:t} \in \mathrm{Branch}(X_{1:t-1})} p(X_{1:t}) - \sum_{X_{1:t} \in \mathrm{Branch}(X_{1:t-1})} q(X_{1:t})$$
$$= \sum_{x_t \in V} p(X_{1:t-1}) p(x_t \mid X_{1:t-1}) - \sum_{x_t \in V} q(X_{1:t-1}) q(x_t \mid X_{1:t-1})$$
$$= p(X_{1:t-1}) - q(X_{1:t-1}) \quad \left(\text{since } \sum_{x_t \in V} p(x_t \mid X_{1:t-1}) = 1\right) \tag{A.9}$$

#### A.4 Relation to the Divergence in Leviathan et al. (2023)

**Lemma 2.** _The total divergence is equivalent to the divergence defined in Leviathan et al. (2023) for token distributions over the full sample space._

_Proof._ Following Leviathan et al. (2023), let _x̃_ denote a token, and omit conditions in the token probabilities for simplicity. From Definition 3.2 in Leviathan et al. (2023), we have:

$$D_{\mathrm{LK}}(p, q) = \sum_{\tilde{x} \in \Omega} \left|\frac{p(\tilde{x}) - q(\tilde{x})}{2}\right| = \frac{1}{2}\left(\sum_{\tilde{x} \in \Omega} \max\{p(\tilde{x}) - q(\tilde{x}), 0\} + \sum_{\tilde{x} \in \Omega} \max\{q(\tilde{x}) - p(\tilde{x}), 0\}\right) \tag{A.10}$$

From Lemma 1, we know that _D_<sub>Ω</sub>(_p_, _q_) = _D_<sub>Ω</sub>(_q_, _p_), so we can write:

$$D_\Omega(p, q) = \frac{D_\Omega(p, q) + D_\Omega(q, p)}{2} = \frac{1}{2}\left(\sum_{\tilde{x} \in \Omega} \max\{p(\tilde{x}) - q(\tilde{x}), 0\} + \sum_{\tilde{x} \in \Omega} \max\{q(\tilde{x}) - p(\tilde{x}), 0\}\right) \tag{A.11}$$

Therefore, _D_<sub>Ω</sub>(_p_, _q_) = _D_<sub>LK</sub>(_p_, _q_), completing the proof.

#### A.5 Hierarchy of Divergence

_Proof._ Proof of Theorem 4.

From Theorem 2, we recall that:

$$\Delta_{\mathrm{Branch}}(X_{1:t-2}, \tilde{x}_{t-1}) = p(X_{1:t-2}, \tilde{x}_{t-1}) - q(X_{1:t-2}, \tilde{x}_{t-1}). \tag{A.12}$$

Therefore, summing over the cases where this difference is positive gives:

$$\sum_{\substack{\tilde{x}_{t-1} \in V\\ \Delta_{\mathrm{Branch}}(X_{1:t-2},\tilde{x}_{t-1}) > 0}} \Delta_{\mathrm{Branch}}(X_{1:t-2}, \tilde{x}_{t-1}) = \sum_{\tilde{x}_{t-1} \in V} \max\{p(X_{1:t-2}, \tilde{x}_{t-1}) - q(X_{1:t-2}, \tilde{x}_{t-1}), 0\}. \tag{A.13}$$

By Definition 2, this is precisely the branch divergence one level higher _D_<sub>Branch</sub>(_p_, _q_ | **_X_**<sub>1:_t_−2</sub>), thus completing the proof.

### B Lossless of Naive Hierarchical Speculative Decoding

#### B.1 Illustrative Example

For example, consider the case where _r_(**_X_**<sub>1:_γ_</sub>) > 1, _r_(**_X_**<sub>1:_γ_−1</sub>) > 1, and _r_(**_X_**<sub>1:_γ_−2</sub>) ≤ 1. The accept term is simply equal to _q_(**_X_**<sub>1:_γ_</sub>), so we only need to check whether the resampling term equals _p_(**_X_**<sub>1:_γ_</sub>) − _q_(**_X_**<sub>1:_γ_</sub>). According to Equation (12), we know _P_<sub>res</sub>(_x_<sub>_γ_−2</sub> | **_X_**<sub>1:_γ_−3</sub>) = 0. Consequently, contributions from positions earlier than _γ_ − 1 in the sum above vanish, which implies that the resampling term for **_X_**<sub>1:_γ_</sub> arises solely from resampling at positions _γ_ and _γ_ − 1 as follows:

$$\sum_{\tilde{x}_\gamma} P(\text{sample } X_{1:\gamma-1}\tilde{x}_\gamma, \text{ reject } \tilde{x}_\gamma, \text{ accept } X_{1:\gamma-1}, \text{ resample } x_\gamma) + \sum_{\tilde{X}_{\gamma-1:\gamma}} P(\text{sample } X_{1:\gamma-2}\tilde{X}_{\gamma-1:\gamma}, \text{ reject } \tilde{X}_{\gamma-1:\gamma}, \text{ accept } X_{1:\gamma-2}, \text{ resample } X_{\gamma-1:\gamma})$$
$$= \sum_{\tilde{x}_\gamma} \underbrace{q(X_{1:\gamma-1}\tilde{x}_\gamma)}_{\text{draft probability}} \cdot \underbrace{(1 - h_\gamma)}_{\text{reject backwards at } \tau + 1 = \gamma} \cdot \underbrace{h_{\gamma-1}}_{\text{accept } X_{1:\gamma-1}} \cdot \underbrace{P_{\mathrm{res}}(x_\gamma)}_{\text{resample at } \tau + 1 = \gamma}$$
$$+ \sum_{\tilde{x}_{\gamma-1}} \sum_{\tilde{x}_\gamma} \underbrace{q(X_{1:\gamma-2}\tilde{x}_{\gamma-1}\tilde{x}_\gamma)}_{\text{draft probability}} \cdot \underbrace{(1 - h_\gamma)(1 - h_{\gamma-1})}_{\text{reject backwards at } \tau + 1 = \gamma - 1} \cdot \underbrace{h_{\gamma-2}}_{\text{accept } X_{1:\gamma-2}} \cdot \underbrace{P_{\mathrm{res}}(x_{\gamma-1})P_{\mathrm{res}}(x_\gamma)}_{\text{resample at } \gamma - 1, \gamma} \tag{A.14}$$

From Definition 2, the excess probability mass that triggers resampling is _D_<sub>Branch</sub>(_q_, _p_ | **_X_**<sub>1:_γ_−1</sub>) = $\sum_{\tilde{x}_\gamma} q(X_{1:\gamma-1}\tilde{x}_\gamma)(1 - h_\gamma)$. Then we have:

$$= D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma-1}) \cdot 1 \cdot \frac{p(X_{1:\gamma}) - q(X_{1:\gamma})}{D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-1})} + \sum_{\tilde{x}_{\gamma-1}} D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma-2}\tilde{x}_{\gamma-1}) \left(1 - \frac{D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-2}\tilde{x}_{\gamma-1})}{D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma-2}\tilde{x}_{\gamma-1})}\right) P_{\mathrm{res}}(x_{\gamma-1})P_{\mathrm{res}}(x_\gamma) \tag{A.15}$$

From Definition 3 and Theorem 4, we know that $∑_{\tilde{x}_{γ-1}} \big(D_{\mathrm{Branch}}(q, p ∣ X_{1:γ-2}\tilde{x}_{γ-1}) - D_{\mathrm{Branch}}(p, q ∣ X_{1:γ-2}\tilde{x}_{γ-1})\big) = D_{\mathrm{Branch}}(q, p ∣ X_{1:γ-2})$. Then we have:

$$= \frac{D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma-1})}{D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-1})} \cdot (p(X_{1:\gamma}) - q(X_{1:\gamma})) + D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma-2}) \cdot \frac{p(X_{1:\gamma-1}) - q(X_{1:\gamma-1})}{D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-2})} \cdot \frac{p(X_{1:\gamma}) - q(X_{1:\gamma})}{D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-1})} \tag{A.16}$$

We know from Definition 3 and Theorem 2 that _p_(**_X_**<sub>1:_γ_−1</sub>) − _q_(**_X_**<sub>1:_γ_−1</sub>) = _D_<sub>Branch</sub>(_p_, _q_ | **_X_**<sub>1:_γ_−1</sub>) − _D_<sub>Branch</sub>(_q_, _p_ | **_X_**<sub>1:_γ_−1</sub>). Then we have:

$$= \frac{D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma-1})}{D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-1})} \cdot (p(X_{1:\gamma}) - q(X_{1:\gamma})) + \frac{\big(D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-1}) - D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma-1})\big)}{D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-1})} \cdot (p(X_{1:\gamma}) - q(X_{1:\gamma}))$$
$$= p(X_{1:\gamma}) - q(X_{1:\gamma}) \tag{A.17}$$

#### B.2 General Proof

**Lemma 3** (Rejection-Resampling Sum Reduction (Tokenwise)). _Let_ 0 < _m_ < _γ_ _be such that the acceptance ratios satisfy:_

$$r(x_\gamma) > 1,\ r(x_{\gamma-1}) > 1,\ \ldots,\ r(x_{\gamma-m+1}) > 1, \qquad r(x_{\gamma-m}) \le 1. \tag{A.18}$$

_Then, the total probability of obtaining the output via resampling over the last_ _m_ _positions is:_

$$\sum_{i=0}^{m-1} P(x_{\gamma-i} \text{ is rejected}) \prod_{j=0}^{i} P(X_{1:\gamma-j} \text{ is resampled}) = p(X_{1:\gamma}) - q(X_{1:\gamma}). \tag{A.19}$$

_Proof._ We begin by defining auxiliary quantities to simplify the notation. For _i_ = 0, 1, …, _m_, let

$$\Delta^+_i := D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma-i}), \qquad \Delta^-_i := D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma-i}), \tag{A.20}$$

where Δ<sup>−</sup><sub>_i_</sub> quantifies the probability mass to be corrected due to overestimation by _q_, and Δ<sup>+</sup><sub>_i_</sub> represents the mass available to be allocated from alternate paths. Define also the recursive product term:

$$P_i := \prod_{j=0}^{i} \frac{\Delta^+_j - \Delta^-_j}{\Delta^+_{j+1}}, \quad \text{for } 0 \le i \le m - 1. \tag{A.21}$$

Using these, the rejection-resample contribution becomes:

$$\sum_{i=1}^{m-1} P(x_{\gamma-i} \text{ is rejected}) \prod_{j=0}^{i} P(X_{1:\gamma-j} \text{ is resampled}) = \sum_{i=1}^{m-1} \Delta^-_i P_i + (\Delta^+_{m-1} - \Delta^-_{m-1}) P_{m-1}. \tag{A.22}$$

Now observe the recurrence:

$$\Delta^+_{k+1} P_{k+1} = (\Delta^+_k - \Delta^-_k) P_k, \tag{A.23}$$

which implies:

$$(\Delta^+_k - \Delta^-_k) P_k = \Delta^+_{k+1} P_{k+1}. \tag{A.24}$$

We apply this recurrence in reverse to simplify Equation (A.22) by telescoping the sum:

$$\sum_{i=1}^{m-1} \Delta^-_i P_i + (\Delta^+_{m-1} - \Delta^-_{m-1}) P_{m-1} = \sum_{i=1}^{m-2} \Delta^-_i P_i + \Delta^+_{m-1} P_{m-1}$$
$$= \sum_{i=1}^{m-3} \Delta^-_i P_i + \Delta^+_{m-2} P_{m-2}$$
$$\ldots$$
$$= \Delta^+_1 P_1$$
$$= \Delta^+_0 - \Delta^-_0$$
$$= p(X_{1:\gamma}) - q(X_{1:\gamma}), \tag{A.25}$$

where the final equality follows from the definition:

$$\Delta^+_0 - \Delta^-_0 = D_{\mathrm{Branch}}(q, p \mid X_{1:\gamma}) - D_{\mathrm{Branch}}(p, q \mid X_{1:\gamma}) = p(X_{1:\gamma}) - q(X_{1:\gamma}). \tag{A.26}$$

This completes the proof.

**Lemma 4** (No Resampling of Earlier Prefixes (Tokenwise)). _Let_ **_X_**<sub>1:_γ_</sub> = [_x_<sub>1</sub>, _x_<sub>2</sub>, …, _x_<sub>_γ_</sub>] _be a token block, and suppose that for some index_ _m_, _the acceptance ratios satisfy:_

$$r(x_\gamma) > 1,\ r(x_{\gamma-1}) > 1,\ \ldots,\ r(x_{\gamma-m+1}) > 1, \qquad r(x_{\gamma-m}) \le 1. \tag{A.27}$$

_Then for all_ _t_ ≤ _γ_ − _m_, _the resampling probability satisfies:_

$$P(X_{1:t} \text{ is resampled}) = 0. \tag{A.28}$$

_Proof._ We use the resampling probability formula:

$$P_{\mathrm{res}}(X_{1:t}) = \frac{\max\{p(X_{1:t}) - q(X_{1:t}), 0\}}{\max\{D_{\mathrm{Branch}}(p, q \mid X_{1:t}), D_{\mathrm{Branch}}(q, p \mid X_{1:t})\}}. \tag{A.29}$$

At position _t_ = _γ_ − _m_, we are given that the acceptance probability

$$r(x_{\gamma-m}) = \min\left\{1, \frac{p(X_{1:\gamma-m})}{q(X_{1:\gamma-m})}\right\} \le 1, \tag{A.30}$$

implying _p_(**_X_**<sub>1:_γ_−_m_</sub>) ≤ _q_(**_X_**<sub>1:_γ_−_m_</sub>). Therefore,

$$p(X_{1:\gamma-m}) - q(X_{1:\gamma-m}) \le 0, \tag{A.31}$$

and hence:

$$P_{\mathrm{res}}(X_{1:\gamma-m}) = 0. \tag{A.32}$$

This completes the proof.

**Theorem 5** (Lossless).

$$P(\text{yield } X_{1:\gamma}) = p(X_{1:\gamma}). \tag{A.33}$$

_Proof._ The total probability is the sum of the acceptance and resampling paths. We analyze two cases based on the relative probabilities.

**Case 1:** _p_(**_X_**<sub>1:_γ_</sub>) < _q_(**_X_**<sub>1:_γ_</sub>) In this case, the acceptance probability for the draft is $\frac{p(X_{1:\gamma})}{q(X_{1:\gamma})}$. The probability of generating **_X_**<sub>1:_γ_</sub> via resampling is 0, as there is no probability deficit to recover.

$$P(\text{yield } X_{1:\gamma}) = P(X_{1:\gamma} \text{ is accepted}) + P(X_{1:\gamma} \text{ is resampled})$$
$$= q(X_{1:\gamma}) \cdot \frac{p(X_{1:\gamma})}{q(X_{1:\gamma})} + 0$$
$$= p(X_{1:\gamma}). \tag{A.34}$$

**Case 2:** _p_(**_X_**<sub>1:_γ_</sub>) ≥ _q_(**_X_**<sub>1:_γ_</sub>) Here, the acceptance probability for the draft is 1. The resampling path must compensate for the probability deficit. Per lemma 3 and lemma 4, the total probability of all relevant resampling paths is exactly _p_(**_X_**<sub>1:_γ_</sub>) − _q_(**_X_**<sub>1:_γ_</sub>).

$$P(\text{yield } X_{1:\gamma}) = P(X_{1:\gamma} \text{ is accepted}) + P(X_{1:\gamma} \text{ is resampled})$$
$$= q(X_{1:\gamma}) \cdot 1 + \big(p(X_{1:\gamma}) - q(X_{1:\gamma})\big)$$
$$= p(X_{1:\gamma}). \tag{A.35}$$

These two cases cover all probability events. In both cases, the total probability correctly recovers _p_(**_X_**<sub>1:_γ_</sub>), proving the method is lossless.

### C Lossless of Hierarchical Speculative Decoding

#### C.1 Illustrative Example

Let _p_(·) be the target and _q_(·) the draft. For a prefix **_X_**<sub>1:_t_</sub>,

$$r(X_{1:t}) := \frac{p(X_{1:t})}{q(X_{1:t})}, \qquad r(X_{a+1:b} \mid X_{1:a}) := \frac{p(X_{a+1:b} \mid X_{1:a})}{q(X_{a+1:b} \mid X_{1:a})},$$

so _r_(**_X_**<sub>1:_b_</sub>) = _r_(**_X_**<sub>1:_a_</sub>) _r_(**_X_**<sub>_a_+1:_b_</sub> | **_X_**<sub>1:_a_</sub>). Let _m_ be the last (largest) index < _γ_ at which the running maximum of _r_(**_X_**<sub>1:_t_</sub>) is attained and exceeds 1; let _n_ < _m_ be the previous such index (two-peak case).

As in definition 5, the capped ratio at the end of the draft is

$$r^*(X_{1:\gamma}) := \min\{r(X_{1:m}), 1\}\, r(X_{m+1:\gamma} \mid X_{1:m}) = r(X_{m+1:\gamma} \mid X_{1:m}),$$

and the _accept_ term is

$$A_\gamma := q(X_{1:\gamma}) \min\{1, r^*(X_{1:\gamma})\}.$$

We will also use three _resample_ contributions: _T_<sub>_γ_</sub> (at level _γ_), _T_<sub>_m_</sub> (at level _m_), and _T_<sub>_n_</sub> (at level _n_).

**Two-peak example:** _n_ < _m_ < _γ_. From definition 4, we have _r_(**_X_**<sub>1:_n_</sub>) > 1, then _r_(**_X_**<sub>1:_m_</sub>) > _r_(**_X_**<sub>1:_n_</sub>), and no larger value occurs in (_m_, _γ_). This forces _r_(**_X_**<sub>_n_+1:_m_</sub> | **_X_**<sub>1:_n_</sub>) > 1; otherwise _m_ could not be a new maximum.

**Step 1: accept + top-level resample.** Since min{1, _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>)} + max{0, _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) − 1} = _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) = _r_(**_X_**<sub>_m_+1:_γ_</sub> | **_X_**<sub>1:_m_</sub>), whether _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) ≤ 1 (so _T_<sub>_γ_</sub> = 0) or _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) > 1 (so _A_<sub>_γ_</sub> = _q_(**_X_**<sub>1:_γ_</sub>) and _T_<sub>_γ_</sub> = (_r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) − 1) _q_(**_X_**<sub>1:_γ_</sub>)), we always obtain

$$H_1 := A_\gamma + T_\gamma = q(X_{1:\gamma})\, r(X_{m+1:\gamma} \mid X_{1:m}) = q(X_{1:m})\, p(X_{m+1:\gamma} \mid X_{1:m}).$$

_Intuition._ The suffix **_X_**<sub>_m_+1:_γ_</sub> is now under _p_; the prefix **_X_**<sub>1:_m_</sub> is still under _q_.

**Step 2: add the** _m_ **-term** Let _R_<sub>_n_→_m_</sub> := _r_(**_X_**<sub>_n_+1:_m_</sub> | **_X_**<sub>1:_n_</sub>) > 1. The resample at level _m_ contributes

$$T_m := q(X_{1:m})\, (R_{n \to m} - 1)\, p(X_{m+1:\gamma} \mid X_{1:m}),$$

hence

$$H_2 := H_1 + T_m = R_{n \to m}\, q(X_{1:m})\, p(X_{m+1:\gamma} \mid X_{1:m}) = q(X_{1:n})\, p(X_{n+1:\gamma} \mid X_{1:n}).$$

_Intuition._ The block **_X_**<sub>_n_+1:_m_</sub> is converted to _p_; only **_X_**<sub>1:_n_</sub> remains under _q_.

**Step 3: add the** _n_ **-term** If _r_(**_X_**<sub>1:_n_</sub>) > 1,

$$T_n := q(X_{1:n})\, (r(X_{1:n}) - 1)\, p(X_{n+1:\gamma} \mid X_{1:n}),$$
$$H_3 := H_2 + T_n = p(X_{1:\gamma}).$$

If instead _r_(**_X_**<sub>1:_n_</sub>) ≤ 1, then _T_<sub>_n_</sub> = 0 and _H_<sub>2</sub> = _p_(**_X_**<sub>1:_γ_</sub>) already.

_Intuition._ Each nonzero term "tops up" the exact deficit of _q_ on its block until the whole path is under _p_. Thus

$$A_\gamma + T_\gamma + T_m + T_n = p(X_{1:\gamma})$$

in this two-peak case, exhibiting the (lossless) invariance of the total probability under the HSD accept–resample rule.

#### C.2 General Proof

**Definition 7** (Sequence of Unique Capping Indices). For a given maximum sequence length _γ_, the sequence of maximum prefix ratio indices (_m_(1), _m_(2), …, _m_(_γ_)) is generated according to Definition 4. Let _U_ be the set of unique values in the sequence of capping indices:

$$U = \{m(t) \mid 1 < t \le \gamma\} \setminus \{0\} \tag{A.36}$$

The **Sequence of Unique Capping Indices**, denoted by _M_<sup>∗</sup>, is the ordered sequence of the elements in _U_:

$$M^* = (m^*_1, \ldots, m^*_L) \tag{A.37}$$

where 0 = _m_<sup>∗</sup><sub>0</sub> < _m_<sup>∗</sup><sub>1</sub> < … < _m_<sup>∗</sup><sub>_L_</sub> < _γ_ and _L_ ≥ 0 is the number of positive unique capping points (with _M_<sup>∗</sup> empty and _L_ = 0 if no prefix **_X_**<sub>1:_i_</sub> for 1 ≤ _i_ < _γ_ has _r_(**_X_**<sub>1:_i_</sub>) > 1).

With these definitions, we can now establish the key properties of the prefix-capped joint ratio: **Lemma 5** (Property of _r_<sup>∗</sup>(**_X_**<sub>1:_i_</sub>) between neighboring unique capping indices). _Let m_<sup>∗</sup><sub>_l_</sub> _and m_<sup>∗</sup><sub>_l_+1</sub> _be two consecutive unique capping indices, and suppose_

$$m^*_l < i < m^*_{l+1}. \tag{A.38}$$

_For every such_ _i_, _we have_ _r_<sup>∗</sup>(**_X_**<sub>1:_i_</sub>) ≤ 1.

**Lemma 6** (Property of _r_<sup>∗</sup>(**_X_**<sub>1:_m_<sup>∗</sup><sub>_l_</sub>) at unique capping indices). _Let m_<sup>∗</sup><sub>_l_−1</sub> _and m_<sup>∗</sup><sub>_l_</sub> _be two consecutive unique capping indices, we have_

$$r^*(X_{1:m^*_l}) = r(X_{m^*_{l-1}+1:m^*_l}) > 1.$$

We now define the acceptance and resampling probability masses:

**Definition 8** (Accepted Probability Mass). The probability mass for accepting the full sequence **_X_**<sub>1:_γ_</sub> is:

$$P(X_{1:\gamma} \text{ is accepted}) = \min(1, r^*(X_{1:\gamma}))\, q(X_{1:\gamma}), \tag{A.39}$$

**Definition 9** (Resampling Probability Mass). Let **_X_**<sub>1:_γ_</sub> be a full sequence of length _γ_, and let _M_<sup>∗</sup> = (_m_<sup>∗</sup><sub>1</sub>, _m_<sup>∗</sup><sub>2</sub>, …, _m_<sup>∗</sup><sub>_L_</sub>) be its Sequence of Unique Capping Indices. The total probability mass under the draft _q_ and target _p_ of generating this sequence can be decomposed as:

### Total Generation Probability

$$P(X_{1:\gamma} \text{ is generated}) = P(X_{1:\gamma} \text{ is accepted}) + P(X_{1:\gamma} \text{ is resampled})$$
$$= \min(1, r^*(X_{1:\gamma}))\, q(X_{1:\gamma}) + \sum_{l=1}^{L} \max(0, r(X_{m^*_{l-1}+1:m^*_l}) - 1)\, q(X_{1:m^*_l})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}) + \max(0, r^*(X_{1:\gamma}) - 1)\, q(X_{1:\gamma}) \tag{A.40}$$

We now establish the key lemma that characterizes the resampling probability mass:

**Lemma 7** (Hierarchical Resampling Probability Mass). _The total generation probability can be decomposed into acceptance and resampling masses as stated in Definition 9. Only unique capping indices contribute to resampling mass, and the explicit form for the resampling mass at each unique capping index is:_

$$P(X_{1:m^*_l} \text{ is resampled})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}) = \max(0, r(X_{m^*_{l-1}+1:m^*_l}) - 1)\, q(X_{1:m^*_l})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}) \tag{A.41}$$

To prove the lossless property, we introduce the segmented probability function:

**Definition 10** (Segmented Probability Function). For each _l_ ∈ {1, …, _L_}, we define the segmented probability function _F_<sub>_l_</sub> as:

$$F_l = q(X_{1:m^*_l})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}) = \left[\prod_{i=1}^{m^*_l} q(x_i \mid X_{1:i-1})\right]\left[\prod_{i=m^*_l+1}^{\gamma} p(x_i \mid X_{1:i-1})\right], \tag{A.42}$$

This function represents a hybrid probability measure that uses the draft distribution _q_ up to position _m_<sup>∗</sup><sub>_l_</sub> and the target distribution _p_ for the remaining positions, where **_X_**<sub>1:0</sub> is equal to the prefix.

We establish the telescoping property of resampling mass:

**Lemma 8** (Telescoping of Resampling Mass). _For each_ _l_ ∈ {1, …, _L_}, _the mass of the resampling at the unique capping index_ _m_<sup>∗</sup><sub>_l_</sub> _can be expressed as:_

$$P(X_{1:m^*_l} \text{ is resampled}) = F_{l-1} - F_l. \tag{A.43}$$

_Proof._ We show that the resampling mass at the unique capping index _m_<sup>∗</sup><sub>_l_</sub> equals _F_<sub>_l_−1</sub> − _F_<sub>_l_</sub> (with _m_<sup>∗</sup><sub>0</sub> = 0).

1. EXPRESS _F_<sub>_l_−1</sub> IN TERMS OF _F_<sub>_l_</sub>. We have $P(X_{1:m^*_l} \text{ is resampled})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}) = \big(r(X_{m^*_{l-1}+1:m^*_l}) - 1\big)\, q(X_{1:m^*_l})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l})$.

First note

$$q(X_{1:m^*_l}) = q(X_{1:m^*_{l-1}})\, q(X_{m^*_{l-1}+1:m^*_l} \mid X_{1:m^*_{l-1}}),$$
and
$$p(X_{m^*_{l-1}+1:m^*_l} \mid X_{1:m^*_{l-1}}) = r(X_{m^*_{l-1}+1:m^*_l})\, q(X_{m^*_{l-1}+1:m^*_l} \mid X_{1:m^*_{l-1}}).$$

Hence

$$F_{l-1} = q(X_{1:m^*_{l-1}})\, p(X_{m^*_{l-1}+1:\gamma} \mid X_{1:m^*_{l-1}}) = q(X_{1:m^*_{l-1}})\, p(X_{m^*_{l-1}+1:m^*_l} \mid X_{1:m^*_{l-1}})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l})$$
$$= q(X_{1:m^*_{l-1}})\Big[r(X_{m^*_{l-1}+1:m^*_l})\, q(X_{m^*_{l-1}+1:m^*_l} \mid X_{1:m^*_{l-1}})\Big] p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l})$$
$$= r(X_{m^*_{l-1}+1:m^*_l})\Big[q(X_{1:m^*_{l-1}})\, q(X_{m^*_{l-1}+1:m^*_l} \mid X_{1:m^*_{l-1}})\Big] p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l})$$
$$= r(X_{m^*_{l-1}+1:m^*_l})\, q(X_{1:m^*_l})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}) = r(X_{m^*_{l-1}+1:m^*_l})\, F_l.$$

2. COMPUTE THE DIFFERENCE _F_<sub>_l_−1</sub> − _F_<sub>_l_</sub>.

$$F_{l-1} - F_l = \Big[r(X_{m^*_{l-1}+1:m^*_l})\, F_l\Big] - F_l = \big(r(X_{m^*_{l-1}+1:m^*_l}) - 1\big)\, F_l = \big(r(X_{m^*_{l-1}+1:m^*_l}) - 1\big)\, q(X_{1:m^*_l})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}).$$

This completes the proof that the resampling contribution at segment _l_ equals _F_<sub>_l_−1</sub> − _F_<sub>_l_</sub>.

**Theorem 6** (Lossless Recovery). _Under the prefix-adaptive speculative decoding scheme, the total probability of generating any sequence_ **_X_**<sub>1:_γ_</sub> _equals the target distribution probability:_

$$P(X_{1:\gamma} \text{ is generated}) = p(X_{1:\gamma}). \tag{A.44}$$

_Proof._ From Lemma 7, we have the total generation probability decomposition:

$$P(X_{1:\gamma} \text{ is generated}) = P(X_{1:\gamma} \text{ is accepted}) + P(X_{1:\gamma} \text{ is resampled}) + P(x_\gamma \text{ is resampled})$$
$$= \min(1, r^*(X_{1:\gamma}))\, q(X_{1:\gamma}) + \sum_{l=1}^{L} \max(0, r(X_{m^*_{l-1}+1:m^*_l}) - 1)\, q(X_{1:m^*_l})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}) + \max(0, r^*(X_{1:\gamma}) - 1)\, q(X_{1:\gamma}) \tag{A.45}$$

From Lemma 8, we know that for each _l_ ∈ {1, …, _L_}:

$$F_{l-1} - F_l = \big(r(X_{m^*_{l-1}+1:m^*_l}) - 1\big)\, q(X_{1:m^*_l})\, p(X_{m^*_l+1:\gamma} \mid X_{1:m^*_l}) \tag{A.46}$$

Therefore, we can rewrite the generation probability as:

$$P(X_{1:\gamma} \text{ is generated}) = \min(1, r^*(X_{1:\gamma}))\, q(X_{1:\gamma}) + \sum_{l=1}^{L} (F_{l-1} - F_l) + \max(0, r^*(X_{1:\gamma}) - 1)\, q(X_{1:\gamma}) \tag{A.47}$$

Since _m_(**_X_**<sub>1:_γ_</sub>) = _m_<sup>∗</sup><sub>_L_</sub> (with _m_<sup>∗</sup><sub>0</sub> = 0 if _L_ = 0), by Definition 5 we have _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) = _r_(**_X_**<sub>_m_<sup>∗</sup><sub>_L_</sub>+1:_γ_</sub>). Notice that min(1, _a_) + max(0, _a_ − 1) = _a_ for every _a_ ≥ 0:

**Case 1:** If _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) = _r_(**_X_**<sub>_m_<sup>∗</sup><sub>_L_</sub>+1:_γ_</sub>) ≤ 1, then the _γ_-level resampling term is 0 and:

$$\min(1, r^*(X_{1:\gamma}))\, q(X_{1:\gamma}) + \max(0, r^*(X_{1:\gamma}) - 1)\, q(X_{1:\gamma}) = r(X_{m^*_L+1:\gamma})\, q(X_{1:\gamma}) + 0 = q(X_{1:m^*_L})\, p(X_{m^*_L+1:\gamma} \mid X_{1:m^*_L}) = F_L. \tag{A.48}$$

**Case 2:** If _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) = _r_(**_X_**<sub>_m_<sup>∗</sup><sub>_L_</sub>+1:_γ_</sub>) > 1, then the full draft is accepted with probability 1 and resampled at position _γ_ with mass (_r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) − 1) _q_(**_X_**<sub>1:_γ_</sub>), giving:

$$\min(1, r^*(X_{1:\gamma}))\, q(X_{1:\gamma}) + \max(0, r^*(X_{1:\gamma}) - 1)\, q(X_{1:\gamma}) = q(X_{1:\gamma}) + \big(r(X_{m^*_L+1:\gamma}) - 1\big)\, q(X_{1:\gamma}) = r(X_{m^*_L+1:\gamma})\, q(X_{1:\gamma}) = q(X_{1:m^*_L})\, p(X_{m^*_L+1:\gamma} \mid X_{1:m^*_L}) = F_L. \tag{A.49}$$

Therefore, we have:

$$P(X_{1:\gamma} \text{ is generated}) = F_L + \sum_{l=1}^{L} (F_{l-1} - F_l) = F_L + (F_0 - F_1) + (F_1 - F_2) + \cdots + (F_{L-1} - F_L) = F_L + F_0 - F_L = F_0 \tag{A.50}$$

Now we evaluate _F_<sub>0</sub>. From Definition 10, we have:

$$F_0 = q(X_{1:m^*_0})\, p(X_{m^*_0+1:\gamma} \mid X_{1:m^*_0}) \tag{A.51}$$

By our convention, _m_<sup>∗</sup><sub>0</sub> = 0, so:

$$F_0 = q(X_{1:0})\, p(X_{1:\gamma} \mid X_{1:0}) = 1 \cdot p(X_{1:\gamma}) = p(X_{1:\gamma}) \tag{A.52}$$

Therefore:

$$P(X_{1:\gamma} \text{ is generated}) = p(X_{1:\gamma}) \tag{A.53}$$

This completes the proof of lossless recovery.

#### C.3 An Extended Explanation of the Capped Ratio

Let _r_(_x_<sub>1</sub>), _r_(_x_<sub>2</sub> | _x_<sub>1</sub>), …, _r_(_x_<sub>t</sub> | **_X_**<sub>1:_t_−1</sub>) ∈ ℝ<sub>>0</sub> be a sequence of token ratios.

Define the cumulative product up to index _t_ as:

$$r(X_{1:t}) = \prod_{i=1}^{t} r(x_i \mid X_{1:i-1}), \tag{A.54}$$

where **_X_**<sub>1:0</sub> denotes the empty prefix (with _r_(**_X_**<sub>1:0</sub>) = 1).

Let _j_<sup>∗</sup> = _m_(**_X_**<sub>1:_t_</sub>) be the maximum prefix ratio index of Definition 4, i.e., _j_<sup>∗</sup> = arg max<sub>1≤_j_<_t_</sub> _r_(**_X_**<sub>1:_j_</sub>) if max<sub>1≤_j_<_t_</sub> _r_(**_X_**<sub>1:_j_</sub>) > 1, and _j_<sup>∗</sup> = 0 otherwise. Then the capped cumulative ratio _r_<sup>∗</sup>(**_X_**<sub>1:_t_</sub>) is given by:

$$r^*(X_{1:t}) = \min\left\{\prod_{i=1}^{j^*} r(x_i \mid X_{1:i-1}), 1\right\} \cdot \prod_{i=j^*+1}^{t} r(x_i \mid X_{1:i-1}) = \prod_{i=j^*+1}^{t} r(x_i \mid X_{1:i-1}). \tag{A.55}$$

This caps the prefix ratio at 1 at its running peak _j_<sup>∗</sup> and carries forward only the suffix ratio thereafter. When _γ_ = 3, let us illustrate the recovery of target probability on a concrete case where _r_(_x_<sub>1</sub>) > 1, _r_(_x_<sub>2</sub> | _x_<sub>1</sub>) < 1 (so _r_(**_X_**<sub>1:2</sub>) < _r_(_x_<sub>1</sub>)), and _r_(**_X_**<sub>1:3</sub>) > _r_(_x_<sub>1</sub>) > 1 (hence _m_(**_X_**<sub>1:2</sub>) = _m_(**_X_**<sub>1:3</sub>) = 1 and _r_<sup>∗</sup>(**_X_**<sub>1:3</sub>) = _r_(**_X_**<sub>2:3</sub> | _x_<sub>1</sub>) > 1). The acceptance term is:

$$P(X_{1:3} \text{ is accepted}) = q(X_{1:3}) \min\{1, r^*(X_{1:3})\} = q(X_{1:3}). \tag{A.56}$$

The resampling contributions across the three positions (each followed by target continuation) are:

$$P(X_{1:3} \text{ is resampled}) = D^*_{\mathrm{Branch}}(q, p \mid X_{1:2}) \cdot \frac{\max\big((r^*(X_{1:3}) - 1)q(X_{1:3}), 0\big)}{D^*_{\mathrm{Branch}}(q, p \mid X_{1:2})}$$
$$+ D^*_{\mathrm{Branch}}(q, p \mid x_1) \cdot \frac{\max\big((r^*(X_{1:2}) - 1)q(X_{1:2}), 0\big)}{D^*_{\mathrm{Branch}}(q, p \mid x_1)} \cdot p(x_3 \mid X_{1:2})$$
$$+ D^*_{\mathrm{Branch}}(q, p \mid X_{1:0}) \cdot \frac{\max\big((r^*(x_1) - 1)q(x_1), 0\big)}{D^*_{\mathrm{Branch}}(q, p \mid X_{1:0})} \cdot p(x_2 \mid x_1)\, p(x_3 \mid X_{1:2})$$
$$= \big(p(x_3 \mid X_{1:2})\, p(x_2 \mid x_1)\, q(x_1) - q(X_{1:3})\big) + 0 + \big(p(x_1) - q(x_1)\big)\, p(x_2 \mid x_1)\, p(x_3 \mid X_{1:2}) = p(X_{1:3}) - q(X_{1:3}). \tag{A.57}$$

Adding the acceptance term _q_(**_X_**<sub>1:3</sub>) recovers _p_(**_X_**<sub>1:3</sub>) exactly.

### D Expected Number of Accepted Tokens

We conduct efficiency analysis based on the expected acceptance length E[_τ_]. For a given draft length _γ_, the expected number of accepted tokens for the tokenwise speculative decoding (Leviathan et al., 2023), blockwise verification (Sun et al., 2024), and our HSD are as follows:

**Lemma 9.** **_Expected Number of Accepted Tokens_** _(See Section D.1 for proof.)_

$$E[\tau]_{\mathrm{token}} = \sum_{i=1}^{\gamma} \prod_{k=1}^{i} h_k^{\mathrm{token}}, \qquad E[\tau]_{\mathrm{block}} = \sum_{i=1}^{\gamma} \left[1 - \prod_{k=i}^{\gamma} \left(1 - h_k^{\mathrm{block}}\right)\right], \qquad E[\tau]_{\mathrm{branch}} = \sum_{i=1}^{\gamma} \left[1 - \prod_{k=i}^{\gamma} (1 - h_k)\right] \tag{A.58}$$

We establish Theorem 7, which shows that HSD attains the expected number of accepted tokens of blockwise verification, and hence at least that of tokenwise verification:

**Theorem 7.** _HSD and Blockwise Achieve Better Expected Number of Accepted Tokens_

$$E[\tau]_{\mathrm{branch}} = E[\tau]_{\mathrm{block}} \ge E[\tau]_{\mathrm{token}} \tag{A.59}$$

_for every draft length_ _γ_. (See Section D.2 and Section I for proof.)

Figure A.1: The average acceptance probability of the entire draft (_τ_ = _γ_) on GSM8K. The HSD bar used the earlier, uncapped full-draft test; with the cap it equals Blockwise (Section I).

We reveal that limitations on acceptance probability in each method directly cause the gap from the ideal case w.r.t. expected accepted tokens. Let $r(x_t) = \frac{p(x_t)}{q(x_t)}$. The acceptance probability of the entire draft _h_<sub>_γ_</sub> is ideally $\min\left\{\prod_{t=1}^{\gamma} r(x_t), 1\right\}$. In contrast, tokenwise acceptance is $h^{\mathrm{token}} = \prod_{t=1}^{\gamma} \min\{r(x_t), 1\}$, blockwise adopts $h^{\mathrm{block}} = \min\{1, r_\gamma, r_{\gamma-1}r_\gamma, \ldots, r_1 r_2 \cdots r_\gamma\}$ (see Lemma 11), and HSD uses $h^{\mathrm{ours}} = \min\left\{\min\left\{\prod_{t=1}^{m(x_\gamma)} r(x_t), 1\right\} \prod_{t=m(x_\gamma)+1}^{\gamma} r(x_t), 1\right\}$. By Lemma 11, _h_<sup>ours</sup> = _h_<sup>block</sup> (Section I). See the average acceptance probability _h_<sub>_γ_</sub> on GSM8K in Fig. A.1.

Let _τ_ ∈ {0, 1, …, _γ_} denote the number of accepted tokens in a decoding attempt. Since _τ_ is a non-negative, integer-valued random variable, the tail-sum identity applies with lattice spacing _a_ = 1.

**Lemma 10** (Tail Expectation). _Let_ _X_ _be a non-negative random variable with values in_ {_na_ : _n_ = 0, 1, 2, …} _for some_ _a_ > 0_. Then:_

$$E[X] = a \sum_{k=1}^{\infty} \Pr(X \ge k). \tag{A.60}$$

_Proof._ Start with the right-hand side:

$$a \sum_{k=1}^{\infty} \Pr(X \ge ka) = a \sum_{k=1}^{\infty} \sum_{\ell \ge k} \Pr(X = \ell a) = a \sum_{\ell=1}^{\infty} \Pr(X = \ell a) \sum_{k=1}^{\ell} 1 = \sum_{\ell=1}^{\infty} \ell a \cdot \Pr(X = \ell a) = E[X]. \tag{A.61}$$

#### D.1 Expected Token Length Derivation

### Token wise Speculative Decoding

Referring to _Block-wise Verification_ (Sun et al., 2024), the authors prove that it achieves a longer expected token length than the token-wise verification (Leviathan et al., 2023) (see Appendix B.2 in Sun et al. 2024).

### Hierarchical Speculative Decoding

Let _η_<sub>1</sub>, …, _η_<sub>_γ_</sub> ∼ U(0, 1) be the random draws used in verification. The accepted length is defined as:

$$\tau := \max\{i \le \gamma : \eta_i \le h_i\}, \tag{A.62}$$

where _h_<sub>_i_</sub> is the acceptance probability at step _i_. By the tail-sum identity:

$$E[\tau] = \sum_{i=1}^{\gamma} \Pr(\tau \ge i). \tag{A.63}$$

If we define the event _S_<sub>_i_</sub> := {_η_<sub>_i_</sub> ≤ _h_<sub>_i_</sub>}, and assume independence of the draws, then:

$$\Pr(\tau \ge i) = 1 - \prod_{k=i}^{\gamma} (1 - h_k). \tag{A.64}$$

Substituting into Equation (A.63), we obtain:

$$E[\tau] = \sum_{i=1}^{\gamma} \left[1 - \prod_{k=i}^{\gamma} (1 - h_k)\right]. \tag{A.65}$$

### Blockwise Verification

In Algorithm 2 (blockwise decoding), the decoding continues even if some _η_<sub>_i_</sub> > _h_<sup>block</sup><sub>_i_</sub>; the resampling happens only at the end. Therefore, the token count _τ_ still satisfies the same form. Let _h_<sup>block</sup><sub>_i_</sub> be the acceptance probability at step _i_ computed via blockwise rules, and define events:

$$S_i := \{\eta_i \le h^{\mathrm{block}}_i\}, \quad \text{so } \Pr(S_i) = 1 - h^{\mathrm{block}}_i. \tag{A.66}$$

We then have:

$$\Pr(\tau \ge i) = 1 - \prod_{k=i}^{\gamma} (1 - h^{\mathrm{block}}_k), \tag{A.67}$$

and hence the expected number of accepted tokens under blockwise decoding is:

$$E[\tau]_{\mathrm{block}} = \sum_{i=1}^{\gamma} \left[1 - \prod_{k=i}^{\gamma} (1 - h^{\mathrm{block}}_k)\right]. \tag{A.68}$$

#### D.2 Token Length Comparison

We show that in the single-draft setting, HSD and Blockwise verification (Sun et al., 2024) have identical acceptance probabilities _h_<sup>branch</sup><sub>_t_</sub> = _h_<sup>block</sup><sub>_t_</sub> for every _t_ ∈ {1, …, _γ_} (and identical resampling distributions), hence E[_τ_]<sup>branch</sup> = E[_τ_]<sup>block</sup> ≥ E[_τ_]<sup>token</sup> for every draft length _γ_.

**Blockwise Acceptance Clamp.** In Algorithm 2 of Sun et al. (2024), Blockwise verification maintains a running clamp _p_<sub>_t_</sub> = min{_p_<sub>_t_−1</sub> _r_(_x_<sub>_t_</sub> | **_X_**<sub>1:_t_−1</sub>), 1} with _p_<sub>0</sub> = 1, which admits the following suffix-minimum characterization:

**Lemma 11** (Suffix–minimum characterization of _p_<sub>_t_</sub>) **.** _Let_ {_r_<sub>_i_</sub>}<sup>∞</sup><sub>_i_=1</sub> ⊆ [0, ∞) _and define the sequence_ {_p_<sub>_t_</sub>}<sub>_t_≥0</sub> _recursively by_

$$p_0 = 1, \qquad p_t = \min\{p_{t-1} r_t, 1\}, \quad t \ge 1. \tag{A.69}$$

_Then for every_ _t_ ≥ 0

$$p_t = \min_{0 \le s \le t} \prod_{i=s+1}^{t} r_i, \tag{A.70}$$

_(with the empty product for_ _s_ = _t_ _equal to_ 1_)_. Equivalently,_

$$p_t = \min\{1, r_t, r_{t-1}r_t, \ldots, r_1 r_2 \cdots r_t\}. \tag{A.71}$$

_Proof._ We prove (A.70) by induction on _t_.

**Base case (** _t_ = 0 **).** For _t_ = 0 the right-hand side becomes

$$\min_{0 \le s \le 0} (\text{empty product}) = 1 = p_0, \tag{A.72}$$

so the claim holds.

**Inductive step.** Assume (A.70) holds for some _t_ − 1 ≥ 0. Using the recurrence,

$$p_t = \min\{1, p_{t-1} r_t\}. \tag{A.73}$$

By the induction hypothesis,

$$p_{t-1} = \min_{0 \le s \le t-1} \prod_{i=s+1}^{t-1} r_i. \tag{A.74}$$

Substituting,

$$p_t = \min\left\{1, \left[\min_{0 \le s \le t-1} \prod_{i=s+1}^{t-1} r_i\right] r_t\right\}. \tag{A.75}$$

Multiplying every candidate product in the inner minimum by _r_<sub>_t_</sub> and then taking the outer minimum yields all suffix products $\prod_{i=s+1}^{t} r_i$ for _s_ = 0, …, _t_ − 1, together with the empty product 1 for _s_ = _t_. Hence (A.70) holds for _t_, completing the induction.

**Equivalence of Capped Ratio and Clamp.** Write _R_<sub>_s_</sub> = _r_(**_X_**<sub>1:_s_</sub>) = $\prod_{i=1}^{s} r_i$ with _R_<sub>0</sub> = 1, and _M_<sub>_t_</sub> = max<sub>0≤_s_≤_t_</sub> _R_<sub>_s_</sub>. By Lemma 11,

$$p_t = \min_{0 \le s \le t} \frac{R_t}{R_s} = \frac{R_t}{\max_{0 \le s \le t} R_s} = \frac{R_t}{M_t}. \tag{A.76}$$

By Definitions 4 and 5, _m_(**_X_**<sub>1:_t_+1</sub>) achieves _M_<sub>_t_</sub> = max<sub>0≤_s_≤_t_</sub> _R_<sub>_s_</sub>, so for any continuation _x_<sub>_t_+1</sub> ∈ _V_,

$$r^*(X_{1:t+1}) = \frac{R_{t+1}}{M_t} = \frac{R_t}{M_t}\, r(x_{t+1} \mid X_{1:t}) = p_t\, r(x_{t+1} \mid X_{1:t}). \tag{A.77}$$

In particular, at _t_ = _γ_, _h_<sub>_γ_</sub> = min{_r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>), 1} = min{_R_<sub>_γ_</sub>/_M_<sub>_γ_−1</sub>, 1} = _R_<sub>_γ_</sub>/_M_<sub>_γ_</sub> = _p_<sub>_γ_</sub> = _h_<sup>block</sup><sub>_γ_</sub>.

**Capped Branch Divergence Difference and Acceptance Probability.** For any _t_ < _γ_, summing over _x_<sub>_t_+1</sub> ∈ _V_ gives

$$D^*_{\mathrm{Branch}}(q, p \mid X_{1:t}) - D^*_{\mathrm{Branch}}(p, q \mid X_{1:t}) = \sum_{x_{t+1} \in V} \big(1 - r^*(X_{1:t+1})\big)\, q(X_{1:t+1}) = q(X_{1:t}) \sum_{x_{t+1} \in V} \big(q(x_{t+1} \mid X_{1:t}) - p_t\, p(x_{t+1} \mid X_{1:t})\big) = (1 - p_t)\, q(X_{1:t}), \tag{A.78}$$

and similarly $D^*_{\mathrm{Branch}}(p, q ∣ X_{1:t}) = q(X_{1:t}) ∑_{x_{t+1}} \big(p_t\, r(x_{t+1} ∣ X_{1:t}) - 1\big)_+ q(x_{t+1} ∣ X_{1:t})$. Substituting Equation (A.78) into Equation (19) cancels the common positive factor _q_(**_X_**<sub>1:_t_</sub>):

$$h^{\mathrm{branch}}_t = \frac{D^*_{\mathrm{Branch}}(p, q \mid X_{1:t})}{D^*_{\mathrm{Branch}}(q, p \mid X_{1:t})} = \frac{D^*_{\mathrm{Branch}}(p, q \mid X_{1:t})}{D^*_{\mathrm{Branch}}(p, q \mid X_{1:t}) + (1 - p_t)\, q(X_{1:t})} = \frac{\sum_{x_{t+1}} \big(p_t\, r(x_{t+1} \mid X_{1:t}) - 1\big)_+ q(x_{t+1} \mid X_{1:t})}{\sum_{x_{t+1}} \big(p_t\, r(x_{t+1} \mid X_{1:t}) - 1\big)_+ q(x_{t+1} \mid X_{1:t}) + 1 - p_t} = h^{\mathrm{block}}_t, \tag{A.79}$$

where (_a_)<sub>+</sub> = max{_a_, 0}. Thus _h_<sup>branch</sup><sub>_t_</sub> = _h_<sup>block</sup><sub>_t_</sub> for all _t_ ∈ {1, …, _γ_} (and the resampling distribution in Equation (20) likewise coincides with Blockwise verification), yielding E[_τ_]<sup>branch</sup> = E[_τ_]<sup>block</sup> ≥ E[_τ_]<sup>token</sup>, where the second inequality follows from Sun et al. (2024).

Table A.1: Mean and standard deviation over 5 seeds on GSM8K (Qwen2.5-0.5B/72B). Lossless single-draft HSD matches Blockwise (bold). † Earlier lossy uncapped variant (Section I).

| Metric | Tokenwise | Blockwise (= HSD) | HSD (fast)† |
|---|---|---|---|
| Block Efficiency | 6.40±0.10 | **6.51±0.09** | 6.64±0.04 |
| Decoding Speed | 31.52±0.06 | **31.70±0.05** | 32.61±0.02 |

Table A.2: GSM8K accuracy across target model sizes (Qwen2.5-0.5B draft). † Earlier lossy uncapped variant (Section I).

| Metric | Method | 72B | 32B | 14B |
|---|---|---|---|---|
| GSM8K (Accuracy) | Tokenwise | 0.8213 | 0.8213 | 0.8327 |
| | HSD (fast)† | 0.8517 | 0.8479 | 0.8327 |

Table A.3: Ablation on prefix capping in branch divergences (Qwen2.5-0.5B/72B). † Both rows used the earlier uncapped full-draft test (Section I).

| Dataset | Method | ACC | BE | DS |
|---|---|---|---|---|
| GSM8K | HSD (no branch cap)† | 84.40±1.75% | 6.76±0.05 | 33.63±0.53 |
| | HSD (+ branch cap)† | 84.96±0.93% | 6.63±0.06 | 32.73±0.55 |
| HumanEval | HSD (no branch cap)† | 80.61±0.69% | 5.60±0.06 | 29.15±0.43 |
| | HSD (+ branch cap)† | 82.47±1.15% | 5.45±0.08 | 27.54±0.48 |

### E Extended Experiments

All HSD rows in this section were measured with the earlier lossy uncapped variant (Section I); in lossless mode, single-draft HSD matches Blockwise.

**Result Robustness.** Table A.1 reports averages and standard deviations over 5 seeds on GSM8K; lossless single-draft HSD matches the Blockwise column, while HSD (fast) uses the earlier uncapped variant.

**Verification of Task Performance.** Table A.2 reports GSM8K accuracy from the earlier uncapped runs. Because that variant is lossy, differences between the two rows should not be read as an accuracy gain or as evidence of exact distribution recovery; losslessness of the capped algorithm is verified by exact enumeration in Section I.

**Capped Prefix Ratio Ablation Study.** Table A.3 compares removing versus keeping prefix capping in the branch divergences (both rows still used the earlier uncapped full-draft test). Dropping branch capping slightly increases speed at the cost of accuracy, confirming the role of prefix capping.

### F Python Implementation

We provide the Python implementation of our Hierarchical Speculative Decoding (HSD) algorithm in Listing 2, which builds upon the token-wise speculative decoding approach from Hugging Face Transformers v4.46.3 (Wolf et al., 2020), shown in Listing 1 for comparison. Following Hugging Face, our implementation eliminates the use of an explicit for-loop by leveraging an equivalent masking mechanism: we perform parallel sampling across all positions to determine whether to accept or reject subsequences of varying lengths, and then select the longest accepted prefix as the final output.

**Listing 1** Tokenwise Speculative Decoding (SD) SD.py

```python
import torch

def SD(candidate_input_ids, candidate_logits, new_logits, is_done_candidate, stop):
    """
    Args:
    candidate_input_ids (Tensor): Token IDs from the draft model. Shape: [batch_size, seq_len]
    candidate_logits (Tensor): Logits from the draft model. Shape: [batch_size, candidate_length, vocab_size]
    new_logits (Tensor): Logits from the target model. Shape: [batch_size, candidate_length + 1, vocab_size]
    Returns:
    valid_tokens (Tensor): Accepted token prefix with one new token sampled. Shape: [batch_size, n_matches+1]
    n_matches (int): Number of accepted tokens from the draft model.
    """
    # Convert logits to probabilities
    q = candidate_logits.softmax(dim=-1)
    p = new_logits.softmax(dim=-1)

    candidate_length = candidate_logits.shape[1]
    new_candidate_input_ids = candidate_input_ids[:, -candidate_length:]

    # Extract token-wise probabilities for the candidate tokens
    q_i = q[:, torch.arange(candidate_length), new_candidate_input_ids].squeeze(1)
    p_i = p[:, torch.arange(candidate_length), new_candidate_input_ids].squeeze(1)

    probability_ratio = p_i / q_i
    is_accepted = torch.rand_like(probability_ratio) <= probability_ratio

    # assuming batch size = 1
    n_matches = ((~is_accepted).cumsum(dim=-1) < 1).sum()  # this is 'n' in algorithm 1

    # Next token selection: if there is a rejection, adopt the resampling distribution.
    if n_matches < candidate_length:
        p_n_plus_1 = p[:, n_matches, :]
        q_n_plus_1 = q[:, n_matches, :]
        p_prime = torch.clamp((p_n_plus_1 - q_n_plus_1), min=0)
        p_prime.div_(p_prime.sum())
    else:
        p_prime = p[:, n_matches, :]

    # Ensure we don't generate beyond max_len or an EOS token.
    if is_done_candidate[0] and n_matches == candidate_length:

        # Output length is assumed to be 'n_matches + 1'. Since we won't generate another token with the target model
        # due to acceptance on EOS we fix 'n_matches'
        n_matches -= 1
        valid_tokens = candidate_input_ids[:, -candidate_length:]

    else:
        # Next token selection: if there is a rejection, adjust the distribution from the main model before sampling.
        # The selected tokens include the matches (if any) plus the next sampled tokens
        if n_matches > 0:
            if n_matches < candidate_length:
                valid_tokens = candidate_input_ids[:, -candidate_length:n_matches - candidate_length]
                if not stop(valid_tokens, scores=None):
                    t = torch.multinomial(p_prime, num_samples=1)
                    valid_tokens = torch.cat(
                        (valid_tokens, t), dim=-1)
            else:
                n_matches = n_matches-1
        else:
            valid_tokens = candidate_input_ids[:, -candidate_length:]
            if not stop(valid_tokens, scores=None):
                t = torch.multinomial(p_prime, num_samples=1)
                valid_tokens = torch.cat(
                    (valid_tokens, t), dim=-1)
            else:
                n_matches = n_matches -1
    else:
        t = torch.multinomial(p_prime, num_samples=1)
        valid_tokens = t

    return valid_tokens, n_matches
```

**Listing 2** Hierarchical Speculative Decoding (HSD) HSD.py

```python
import torch

def HSD(candidate_input_ids, candidate_logits, new_logits, is_done_candidate, stop):
    """
    Args:
    candidate_input_ids (Tensor): Token IDs from the draft model. Shape: [batch_size, seq_len]
    candidate_logits (Tensor): Logits from the draft model. Shape: [batch_size, candidate_length, vocab_size]
    new_logits (Tensor): Logits from the target model. Shape: [batch_size, candidate_length + 1, vocab_size]
    Returns:
    valid_tokens (Tensor): Accepted token prefix with one new token sampled. Shape: [batch_size, n_matches+1]
    n_matches (int): Number of accepted tokens from the draft model.
    """
    # Convert logits to probabilities
    q = candidate_logits.softmax(dim=-1)
    p = new_logits.softmax(dim=-1)
    candidate_length = candidate_logits.shape[1]
    new_candidate_input_ids = candidate_input_ids[:, -candidate_length:]

    # Extract token-wise probabilities for the candidate tokens
    q_i = q[:, torch.arange(candidate_length), new_candidate_input_ids].squeeze(1)
    p_i = p[:, torch.arange(candidate_length), new_candidate_input_ids].squeeze(1)

    # Compute cumulative joint probabilities for draft and target model
    q_prev = torch.roll(q_i, shifts=1, dims=1)
    q_prev[:, 0] = 1.0
    q_cumprod = torch.exp(torch.log(q_prev).cumsum(dim=1)).unsqueeze(-1)
    q_next = q_cumprod * q[:, :candidate_length]
    p_prev = torch.roll(p_i, shifts=1, dims=1)
    p_prev[:, 0] = 1.0
    p_cumprod = torch.exp(torch.log(p_prev).cumsum(dim=1)).unsqueeze(-1)

    # Constrain p_cumprod with q_cumprod for computing the capped resampling distribution
    ratio = p_cumprod / q_cumprod
    previous_max = 1
    new_p_previous = torch.ones_like(p_cumprod).to(p_cumprod.device)
    for k in range(candidate_length):
        if ratio[:, k] > previous_max:
            previous_max = ratio[:, k]
        new_p_previous[:, k] = p_cumprod[:, k] / previous_max
    p_next = new_p_previous * p[:, :candidate_length]

    # Construct resampling distribution p'
    diffs = p_next - q_next
    p_plus = torch.clamp(diffs, min=0.0)
    p_minus = torch.clamp(-diffs, min=0.0)
    denominator = torch.maximum(p_plus.sum(dim=-1, keepdim=True), p_minus.sum(dim=-1, keepdim=True))
    p_primes = torch.where(denominator > 0, p_plus / denominator, torch.zeros_like(p_plus))

    # Step-back probability: reject prefix with 1 - mass of p' (0 when p_next == q_next)
    step_back_probs = torch.where(
        denominator.squeeze(-1) > 0, 1.0 - p_primes.sum(dim=-1), torch.zeros_like(denominator.squeeze(-1))
    )
    step_back = torch.rand_like(step_back_probs) < step_back_probs

    # Find first position to stop (from the end)
    if step_back.all():
        stop_positions = 0
    else:
        stop_positions = candidate_length - 1 - torch.flip(~step_back, [-1]).max(-1, keepdim=True)[1]

    # Mask to decide which tokens are accepted
    select = torch.zeros_like(step_back).to(step_back.device)

    # apply cumprod on the ratio instead of the raw probabilities to avoid underflow
    # capped ratio r* (Definition 5): divide by the running maximum over the shorter prefixes
    probability_ratio = (p_i / q_i).cumprod(1).unsqueeze(-1) / previous_max
    is_accepted = torch.rand_like(probability_ratio) <= probability_ratio

    # only decide to accept or not at the last position based on the joint probability ratio
    # assign 0 to all positions when the full draft is rejected, otherwise assign 1 to the rest of the positions
    select[torch.arange(p_primes.shape[0]), stop_positions] = ~is_accepted[:, -1:]
    is_accepted = 1 - torch.cumsum(select, dim=-1)

    #### assume batch_size=1 for the current implementation
    n_matches = is_accepted.sum().item()
```

**Listing 2** Hierarchical Speculative Decoding HSD.py (cont.)

```python
    if is_done_candidate[:] and n_matches == candidate_length:
        # Output length is assumed to be 'n_matches + 1'. Since we won't generate another token with the target model
        # due to acceptance on EOS we fix 'n_matches'
        n_matches -= 1
        # valid_tokens = new_candidate_input_ids[:, : n_matches + 1]
        valid_tokens = candidate_input_ids[:, -candidate_length:]

    else:
        # Next token selection: if there is a rejection, adjust the distribution from the main model before sampling.
        gamma = candidate_length
        p_n_plus_1 = p[:, candidate_length, :]
        if n_matches < gamma:
            p_prime = p_primes[:, n_matches]
            p_prime = p_prime/p_prime.sum(-1, keepdim=True)
        else:
            p_prime = p_n_plus_1

        # The selected tokens include the matches (if any) plus the next sampled tokens
        # because if n_matches=0, we add one resampled token for sure, if n_matches=10, we add one more for sure
        # as well, because the previous if checked not stop and n_matches-candidate_length will be 0 causing problem
        if n_matches > 0 and n_matches<candidate_length:
            valid_tokens = candidate_input_ids[:, -candidate_length:n_matches-candidate_length]
            if not stop(candidate_input_ids[:, :n_matches-candidate_length], scores=None):
                t = torch.multinomial(p_prime, num_samples=1)
                valid_tokens = torch.cat(
                    (valid_tokens, t), dim=-1)
            else:
                n_matches = n_matches-1
        else:
            t = torch.multinomial(p_prime, num_samples=1)
            if n_matches==0:
                valid_tokens = t
            else:
                valid_tokens = candidate_input_ids[:, -candidate_length:]
                valid_tokens = torch.cat(
                    (valid_tokens, t), dim=-1)

    return valid_tokens, n_matches
```

### G Integration with Recursive Reject Sampling in the Multi-Draft Setup

We demonstrate in Algorithm 3 that our HSD algorithm is compatible with existing lossless multi-draft verification methods, exemplified by Recursive Reject Sampling (RRS) with replacement (Yang et al., 2024). Notably, independently sampled parallel draft sequences do not guarantee the existence of an additional draft sequence that shares the accepted subsequence as its prefix.

**Algorithm 3** Hierarchical Speculative Sampling with Recursive Rejection Sampling

```text
Require: Draft tokens: X^k_{1:γ} = {x^k_1, ..., x^k_γ}^K_{k=1};
Target probabilities for all draft tokens: {p(·), ..., p(·|X^k_{1:γ})}^K_{k=1};
Draft probabilities for all draft tokens: {q(·), ..., q(·|X^k_{1:γ})}^K_{k=1};
1: Initialize τ = 0;
2: Initialize {x^1_i}^γ_1;
3: for k in 1 : K do
4:   if X_{1:τ} = X^k_{1:τ} then
5:     for j in τ + 1 : γ do
6:       Set x_j = x^k_j   #select draft X^k_{τ+1:γ} for verification
7:     end for
8:
9:     for t in γ : τ + 1 do
10:      Compute acceptance probability h_t from Equation (19) based on the corresponding probabilities for the draft tokens: {x_{τ+1}, ..., x_γ}
11:      Sample η_t ∼ U(0, 1)
12:      if h_t ≥ η_t then
13:        Set τ = t
14:        break
15:      else
16:        Set τ = t − 1
17:        continue
18:      end if
19:    end for
20:  else
21:    continue   #skip draft X^k_{1:γ} due to prefix mismatch
22:  end if
23:
24:  if τ = γ then
25:    Sample token from p(·|X_{1:γ})  #accept the entire selected draft and sample a bonus token
26:    break
27:  else
28:    Compute P*_res(· | X_{1:τ});
29:    Set p(·|X_{1:τ}) = P*_res(· | X_{1:τ});   #set P*_res(· | X_{1:τ}) as new target distribution
        Set r(·|X_{1:τ}) = P*_res(·|X_{1:τ}) / q(x̃|X_{1:τ})   #set r(· | X_{1:τ}) as new probability ratio
30:  end if
31:
32: end for
   Sample token from P*_res(· | X_{1:τ})
Ensure: [X_{1:τ}, token]
```

### H Computation Efficiency

We begin by noting that the computational cost of the verification stage in HSD is _effectively as efficient as that of tokenwise verification_ in practice.

While there are minor differences in the computational cost of verification—whether using any of the three verification methods—these differences are **insignificant in practice** compared to the reduction in target model forward passes. Indeed, **block efficiency (or equivalently, the acceptance rate) remains the most meaningful metric for evaluating performance**. A detailed complexity analysis is provided below:

Both HSD (Eqs. 17–20 in our paper) and blockwise verification (Eqs. 4–5 in Sun et al. 2024) require summing over the vocabulary to compute the acceptance probability at each position. Therefore, HSD introduces **no theoretical overhead** compared to blockwise verification.

Moreover, our implementation is **more efficient** than that of blockwise verification (Appendix A in Sun et al. 2024). By leveraging an equivalent masking mechanism, we eliminate the for-loop and compute probabilities for all positions in parallel. This makes HSD nearly as efficient as tokenwise verification. While tokenwise verification only sums over the vocabulary at a rejected position, **our HSD computation is fully parallelized via tensor operations across both the vocabulary and the draft length** _γ_ **, which is typically much smaller than the vocabulary size** _V_.

Importantly, the computational cost of verification is negligible relative to the reduction in target model forward passes, which is the main bottleneck in verification. Below, we compare the verification cost with the forward-pass reduction for a batch size of 1.

Since the vocabulary size _V_ is much larger than the draft length _γ_, the main cost of HSD arises from computing branch divergences, which requires only 4_γV_ FLOPs:

1. _r_<sup>∗</sup>(**X**<sub>1:_t_</sub>) − 1 → _γV_ FLOPs
2. Selecting (_r_<sup>∗</sup>(**X**<sub>1:_t_</sub>) − 1 > 0) via the max operator → _γV_ FLOPs
3. Multiplication by _q_ → _γV_ FLOPs
4. Summation over the vocabulary → _γV_ FLOPs

For Qwen2.5 with _|V|_ = 151,643 and _γ_ = 10, this amounts to approximately **6.1M FLOPs**.

In contrast, **the forward-pass FLOPs per new token** in large language models are orders of magnitude larger, even with KV-cache inference. Considering the main contributions:

- _Q_ · _K_ dot products
- Attention score _×V_
- All projection/MLP FLOPs
- Ignoring softmax, LayerNorm, rotary embeddings, and bias

The per-token FLOPs can be approximated as:

$$\text{FLOPs per new token} \approx L \cdot \left[4dL_{\mathrm{past}} + 4d^2 + 2dd_{\mathrm{ff}}\right],$$

where _L_ is the number of transformer layers, _d_ is the hidden size, _d_<sub>ff</sub> is the MLP intermediate size, and _L_<sub>past</sub> is the number of cached tokens.

Using a context length _L_<sub>past</sub> = 1024, the per-token FLOPs for Qwen2.5 models are:

- Qwen2.5-0.5B: **0.374 GFLOPs**
- Qwen2.5-72B: **62.915 GFLOPs**

As shown in Table 1 in our paper, all methods achieve block efficiency larger than 2. Consequently, the cost of HSD verification is negligible relative to the reduction in target model forward passes.

To directly quantify the overhead of the verification stage, we evaluate verification cost on 100 GSM8K problems using GPTQ-quantized 8-bit Qwen2.5-72B-Instruct and Qwen2.5-0.5B-Instruct as target and draft models on a single H200 GPU. As shown in Table A.4, the verification stage consistently accounts for **less than 1%** of the total decoding time. At the same time, the vast majority of runtime is spent in the draft and target forward passes. Here, the draft forward pass accounts for about 24% of the runtime, and the target forward pass accounts for about 72% in both blockwise and HSD. The verification stage of HSD is about 20% faster than that of blockwise.

Table A.4: Runtime breakdown of Blockwise and HSD († timed with the earlier implementation; the full-draft cap adds negligible overhead).

| Component | Blockwise Mean (ms/token) | Blockwise Share | HSD (fast)† Mean (ms/token) | HSD (fast)† Share |
|---|---|---|---|---|
| **Total** | **34.168** | **100.00%** | **33.788** | **100.00%** |
| Prefill | 0.913 | 2.67% | 0.915 | 2.71% |
| Draft Forward | 8.210 | 24.03% | 7.865 | 23.28% |
| Target Forward | 24.690 | 72.26% | 24.695 | 73.09% |
| KV Cache Input | 0.007 | 0.02% | 0.005 | 0.01% |
| KV Cache Output | 0.070 | 0.20% | 0.067 | 0.20% |
| Logits Processing | 0.093 | 0.27% | 0.103 | 0.31% |
| Verification | 0.160 | 0.47% | 0.127 | 0.37% |
| Other | 0.025 | 0.08% | 0.012 | 0.03% |

### I Corrections

This version (arXiv v3) revises arXiv v2. Algorithms 2 and 3 and the definitions in Section 5.2 are unchanged. The revisions strengthen Theorem 7 from ≥ to equality with Blockwise verification in the single-draft setting, clarify that the earlier code ran a lossy variant (now switched to lossless by default), replace the earlier top-_k_ EAGLE-3H results with lossless HSD on sampled EAGLE-3 draft trees, and fix minor presentation errata from v2.

**Single-draft HSD and block verification coincide.** Write _R_<sub>_s_</sub> = _r_(**_X_**<sub>1:_s_</sub>) for the joint ratio of the first _s_ draft tokens, with _R_<sub>0</sub> = 1, and _M_<sub>_t_</sub> = max<sub>0≤_s_≤_t_</sub> _R_<sub>_s_</sub>. By Definitions 4 and 5, the capped ratio divides the joint ratio by the largest ratio among the shorter prefixes, _r_<sup>∗</sup>(**_X_**<sub>1:_t_+1</sub>) = _R_<sub>_t_+1</sub>/_M_<sub>_t_</sub>, and by Lemma 11 the clamp of block verification is _p_<sub>_t_</sub> = _R_<sub>_t_</sub>/_M_<sub>_t_</sub>. Hence:

- _h_<sub>_γ_</sub> = min{_r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>), 1} = _R_<sub>_γ_</sub>/_M_<sub>_γ_</sub> = _p_<sub>_γ_</sub>, the probability with which block verification accepts the full draft.
- For _t_ < _γ_, _r_<sup>∗</sup>(**_X_**<sub>1:_t_+1</sub>) = _p_<sub>_t_</sub> _r_(_x_<sub>_t_+1</sub> | **_X_**<sub>1:_t_</sub>). Summing over _x_<sub>_t_+1</sub> gives _D_<sup>∗</sup><sub>Branch</sub>(_q_, _p_ | **_X_**<sub>1:_t_</sub>) − _D_<sup>∗</sup><sub>Branch</sub>(_p_, _q_ | **_X_**<sub>1:_t_</sub>) = (1 − _p_<sub>_t_</sub>) _q_(**_X_**<sub>1:_t_</sub>), and substituting into Equation (19) gives $h_t = \frac{\sum_{x_{t+1}} (p_t r(x_{t+1} \mid X_{1:t}) - 1)_+ q(x_{t+1} \mid X_{1:t})}{\sum_{x_{t+1}} (p_t r(x_{t+1} \mid X_{1:t}) - 1)_+ q(x_{t+1} \mid X_{1:t}) + 1 - p_t} = h^{\mathrm{block}}_t$.
- The resampling distribution in Equation (20) is proportional to $\big(p_t p(\cdot \mid X_{1:t}) - q(\cdot \mid X_{1:t})\big)_+$, which is the distribution block verification resamples from.

Both methods therefore stop at the same position with the same probability and resample from the same distribution, so they have the same output distribution and the same expected number of accepted tokens for every draft length _γ_. The first inequality of Theorem 7 therefore holds with equality. The previous version stated it as an inequality, which remains true, but did not show that it is tight; its remark that equality holds only for _γ_ = 1 is removed. The second inequality is the result of Sun et al. (2024), and the full derivation is given in Section D.2. We confirmed the equality numerically by enumerating every draft on small random target and draft distributions (7 configurations, 20 seeds each, draft lengths 2 to 4): the acceptance probabilities of HSD and block verification differ by at most 1.5 × 10<sup>−12</sup> and their resampling distributions by at most 6 × 10<sup>−15</sup>, and both reproduce the target distribution to within 4 × 10<sup>−16</sup> in total variation distance.

HSD reaches this optimum from a different direction than block verification. Block verification derives its acceptance probabilities from a running clamp along one draft. HSD balances the excess and deficient probability mass of the accessible branches (Section 5.2) and gives the resampling distribution of every stop position explicitly (Equation (20)). Because these quantities are defined on branches, the same rule applies when several drafts share a prefix: Algorithm 3 applies it draft by draft in the multi-draft setting, and the sampled draft trees below apply it path by path. This is what makes HSD useful beyond a single draft.

**Uncapped full-draft test in the earlier implementation.** The implementation used for v1/v2 ran a lossy variant of HSD: it accepted the full draft with the uncapped ratio min{_r_(**_X_**<sub>1:_γ_</sub>), 1} instead of _h_<sub>_γ_</sub> = min{_r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>), 1} (Definition 5, Algorithm 2), while shorter-prefix acceptance probabilities and resampling distributions followed the paper. When a shorter prefix has a ratio above 1, the uncapped test accepts the full draft too often, shifting the output distribution. In exact checks on small synthetic distributions (draft lengths 2–4), it yielded 0.5–3% more tokens per step than the capped test and shifted the output by 0.06–0.15 in total variation distance. In Table 1 (_γ_ = 10), the HSD rows exceed Blockwise by 1.1%–6.6% in block efficiency. All HSD results from v1/v2 (Tables 1–3, Table 4a, Figure A.1, Section E, and Table A.4) used this uncapped full-draft test; in the single-draft tables, the margins over Blockwise come from the uncapped test and run-to-run variation. With the cap restored, single-draft HSD matches Blockwise in expectation. Listing 2 now includes the cap (previous_max), and the released code defaults to lossless verification while keeping the uncapped rule as an optional, lossy fast mode.

**Multiple drafts.** The earlier implementation also carried the previous draft's accepted-prefix joint ratio into the next draft instead of resetting it to 1 as Algorithm 3 specifies. Table 2 and the multi-draft columns of Table 4a were measured with that lossy implementation (together with the uncapped full-draft test) and have not been re-run at 72B/70B scale in lossless mode. On small synthetic distributions (2 or 3 independent drafts of length 2 or 3), lossless Algorithm 3 matches the target distribution within 5 × 10<sup>−16</sup> in total variation distance and accepts 0.3%–3.3% more tokens per step than RRS with replacement. The earlier implementation accepted 1.1%–3.2% more tokens per step than the lossless version and shifted the output by 0.09–0.26 in total variation distance, almost entirely due to the uncapped full-draft test (the ratio carry-over alone accounts for at most 0.02).

**Integration with EAGLE-3.** The earlier Table 4b replaced EAGLE-3's tokenwise verifier with HSD (EAGLE-3H). Because EAGLE-3 drafts its tree deterministically by top-_k_, every drafted token has draft probability 1; at any sampling temperature, no lossless verifier can accept a drafted prefix more often than the target model would generate it, and tokenwise verification already attains this bound. The earlier EAGLE-3H code also carried the accepted prefix's joint ratio across tree paths, biasing its output, and verification is only a small part of step latency. We therefore removed all earlier EAGLE-3H results, logs, and claims; Table 4b now reports lossless tree HSD on sampled EAGLE-3 draft trees.

**HSD on sampled EAGLE-3 draft trees.** HSD can only add accepted tokens when the drafts are sampled from the draft distribution. While deterministic top-_k_ drafting remains optimal for greedy decoding (_T_ = 0), stochastic decoding at _T_ = 1 with exact rejection sampling is the practically dominant regime in RL training rollouts—where deterministic drafting degrades sharply as policy entropy rises and distribution fidelity is required for on-policy updates (Li et al., 2026)—as well as in real-world open-ended and long-horizon serving (Liu et al., 2026; Zhou et al., 2026; GLM Team, 2026). We therefore let the EAGLE-3 draft head sample its tree at _T_ = 1: every expanded node draws 4 children from the draft distribution without replacement, 4 nodes are expanded per level over 6 draft levels (84 nodes), and no node is pruned. In the sampled tree, the expanded nodes are those with the highest path log-probability, as in EAGLE-3. In the tree with a spine, which Table 4b uses, one of the 4 expansions per level continues the path of first-drawn children under the first root child, so that this path always reaches the last level. EAGLE-3's default tree has 10 children per node and depth 5, is pruned to 59 nodes, and uses tokenwise verification. We compare two lossless verifiers on the sampled trees. RRSw is tokenwise recursive rejection sampling without replacement, the multi-draft form of tokenwise verification. Tree HSD verifies the path from a child down its first-drawn children with HSD's rule; if the walk stops at a node, it continues with that node's next child under the resampling distribution of the stop position. Enumerating all trees on small vocabularies (sampled, with a spine, and with the spine extended by 1 or 2 levels), both reproduce the target distribution to within 4.7 × 10<sup>−15</sup> in total variation distance.

The target is Llama-3.1-8B-Instruct with the EAGLE-3 draft head lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B; target and draft run at temperature 1. We use the six tasks of EAGLE (MT-Bench, HumanEval, GSM8K, Alpaca, CNN/DailyMail, and Natural Questions), the first 80 questions of each, with two seeds and batch size 1, and run all configurations back to back on the same GPU. We report decoding speed relative to EAGLE-3 and 95% bootstrap intervals over questions. The code is in the tree-hsd directory of the repository.

Table A.5: HSD on sampled EAGLE-3 draft trees (Llama-3.1-8B-Instruct, six tasks). Block efficiency in tokens per step, with the change relative to EAGLE-3; decoding speed relative to EAGLE-3 on the same GPU.

| Tree | Verifier | Block Eff. | Decoding Speed |
|---|---|---|---|
| EAGLE-3 default | Tokenwise | 4.22 | – |
| Sampled | RRSw | 4.37 (+3.6%) | +6.0% |
| With a spine | RRSw | 4.38 (+3.8%) | +6.0% |
| With a spine | HSD (Ours) | 4.51 (+6.9%) | **+9.0%** |
| Spine 2 levels longer | RRSw | 4.67 (+10.7%) | +4.9% |
| Spine 2 levels longer | HSD (Ours) | 4.77 (+13.1%) | +7.1% |
| Spine 4 levels longer | RRSw | 4.67 (+10.6%) | −2.4% |
| Spine 4 levels longer | HSD (Ours) | **4.93 (+16.8%)** | +3.0% |

On the tree with a spine, HSD leads EAGLE-3 by 6.9% (95% CI +3.5% to +10.4%) in block efficiency and by 9.0% (+5.6% to +12.5%) in decoding speed. Against RRSw on trees of the same shape, it adds 2.9% in both block efficiency (+1.1% to +4.7%) and decoding speed (+1.2% to +4.7%); the rest of the gain over EAGLE-3 comes from sampling the tree and from cheaper verification. HSD's verification, implemented with one Triton kernel per verified path, takes 0.77 ms per step, against 0.81 ms for RRSw and 1.68 ms for EAGLE-3's verification.

Different configurations generate different text, which adds noise to these comparisons. To isolate the verifier, every step also ran both verifiers 8 more times on the same tree with separate random numbers. On the same trees, HSD accepts 0.5% (+0.3% to +0.6%) more draft tokens per step than RRSw on the sampled tree, where the path under the first root child reaches the last level in only 43% of the steps, 1.5% (+1.3% to +1.7%) on the tree with a spine, and 2.6% and 3.3% with the spine 2 and 4 levels longer. The gain grows with the entropy of the task, from +0.5% on HumanEval to +3.0% on Natural Questions on the tree with a spine. Longer spines raise block efficiency further, but each extra level costs one more forward pass of the draft head (about 1.5 ms per step), so they are not faster in this implementation.

**Other errata.** This revision also fixes several minor errata from v2: the naive extra target-call count in Section 5 (_γ_ − _τ_ − 1 for _τ_ < _γ_), swapped entries and unclamped _r_<sup>∗</sup> display in Section 5.4, index and edge-case typos in Definition 5, Equation (15), and Appendices B–D (including _r_<sup>∗</sup>(**_X_**<sub>1:_γ_</sub>) > 1 in Section C.2 and the equality derivation in Section D.2), and syntax fixes in Listing 2.
