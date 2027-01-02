# Fast Weight Attention for Continual Learning

> **Paper metadata**
>
> - **Authors:** Yifan Zhang, Steve Ta, Jasper Zhang, Jichen Feng, Shuzhen Li, Yongxin Zhang, Yifeng Liu, Huizhuo Yuan, Mengdi Wang, Quanquan Gu, Andrew Chi-Chih Yao
> - **Venue/status:** arXiv preprint [cs.LG]
> - **Published:** arXiv 2026-08-27; the manuscript's title page reads March 9, 2026
> - **Identifier:** arXiv:2608.27763v1
> - **Canonical source:** [arXiv record](https://arxiv.org/abs/2608.27763v1)
> - **Ingest source:** `README/Papers/pdfs/fast-weight-attention-for-continual-learning.pdf` ([supplied PDF](https://arxiv.org/pdf/2608.27763))
> - **Source SHA-256:** `47d82adefbefe702a9b53c59f460c52412243a7a5c5b02ddb59c06e8fd32d9d7`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

The PDF retains the diagrams, plots and original typesetting. The transcription keeps their captions. Appendix E describes DeltaNet; the shifted write stream in Falcon is a different update rule, not a description of the Qwen checkpoints in this repository.

## Related repository material

- **Index:** [Papers](./README.md) — listed separately from the hybrid serving search.
- **Papers:** [TreeWY](./treewy-speculative-verification-for-gated-deltanet-hybrids.md) extends the chain's triangular solve to ancestors in a draft tree. [SketchSSM](./sketchssm-write-to-the-full-state-read-from-a-compact-sketch.md) uses a WY factorization to transform queries through buffered updates.
- **Papers:** [ReplaySSM](./replayssm-cache-ssm-inputs-not-state.md) and [DeltaLog](./deltalog-deferred-materialization-of-recurrent-states-for-linear-attention-decoding.md) reconstruct or defer recurrent writes. Compare the state needed to continue across a chunk boundary in Appendix C.7.
- **Briefs:** [Guide questions](../Guides/.briefs/hybrid-inference-serving-create-guide-brief.md#questions) and [paper search](../Guides/.briefs/hybrid-inference-serving-find-papers-brief.md#questions) — which history belongs to a new suffix after a prefix fork?
- **Notes and plans:** [Prefix cache](../Notes/prefix-cache.md#related-checks) and [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md#references) — compare state at the same logical boundary before timing a packed scan.
- **CUDA design:** [Recurrent decode vs. WY prefill](../../docs/superpowers/specs/2026-12-08-rtx3090-cuda-tp-design.md#L258), [two-pass WY32](../../docs/superpowers/specs/2026-12-08-rtx3090-sm86-tp-architecture-and-benchmarks.md#L61) and [value-split WY](../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md#L109) — compare the parallel solve and the carry between chunks.
- **Measurements:** [RTX 3090](../../docs/superpowers/specs/2026-12-15-rtx3090-qwen38-flash-next-optimization-loop.md#L64) and [GB10](../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md#L120) — the two Qwen workloads give different results for shorter sequential chunks versus two-pass WY32.

---

Yifan Zhang<sup>1,2,∗</sup>, Steve Ta<sup>2</sup>, Jasper Zhang<sup>5</sup>, Jichen Feng<sup>2</sup>, Shuzhen Li<sup>2</sup>, Yongxin Zhang<sup>1</sup>, Yifeng Liu<sup>1</sup>, Huizhuo Yuan<sup>1</sup>, Mengdi Wang<sup>2,†</sup>, Quanquan Gu<sup>1,†</sup>, Andrew Chi-Chih Yao<sup>3,†</sup>

<sup>1</sup>Bytedance Seed, <sup>2</sup>Princeton University, <sup>3</sup>Tsinghua University, <sup>4</sup>UCLA, <sup>5</sup>Hyperbolic Labs

<sup>∗</sup>Work was partially done when Yifan was at ByteDance Seed, <sup>†</sup>Corresponding authors

## Abstract

Recurrent fast-weight memories and selective state-space models compress an expanding context into a fixed-size recurrent state, making the state transition an online learning rule. We study this rule under read-after-write autoregressive semantics. For the prefix-prediction objective considered here, the local fast-memory example revealed at step t is the prefix-aligned pair (x_t, y_t) = (ϕ(k_{t−1}), v_t). The common same-step association (ϕ(k_t), v_t) remains causal, but optimizes a different internal objective. We derive normalized first-order updates for squared-error regression and negative inner-product objectives. The regression family comprises Falcon-1 (a scalar NLMS update), Falcon-2 (its per-column extension), and Falcon-3 (a sliding-window mini-batch update); Falcon-1A/Falcon-2A/Falcon-3A are the corresponding inner-product variants. We provide recurrent, masked-parallel, and chunk-parallel forms, together with numerically stable positive-decay renormalization. Representative variants remain competitive in language modeling and improve length extrapolation on variable-digit addition. This framework separates temporal alignment, plasticity, forgetting, and bounded rehearsal in recurrent sequence models.

**Date:** March 9, 2026

**Project Page:** https://github.com/yifanzhang-pro/fast-weight-attention

## 1 Introduction

Transformers [35] dominate modern language modeling because self-attention effectively captures global dependencies. Their main limitation is cost: standard attention scales quadratically, O(N<sup>2</sup>), in sequence length N. For long contexts, both the attention matrix and the memory traffic of the key-value (KV) cache become major bottlenecks.

Beyond efficiency, long-context modeling is also a continual-learning problem: the model must bind new evidence online without catastrophic interference. Transformers externalize this fast memory as a growing KV cache, whereas SSMs and fast-weight models compress it into a fixed-size recurrent state. In such architectures, the state-update rule acts as a local learning rule, and its temporal alignment determines whether the fast memory is trained on information that was actually available at prediction time [3, 23, 32, 38].

Linear Attention [20], Fast Weight Programmers and Delta Networks [30], RWKV [26], and Mamba [12] show that recurrent alternatives can be competitive while maintaining O(N) training and O(1) per-step inference. Their state-update equations are often presented at the architectural level, leaving the local objective and temporal alignment implicit.

**Figure 1** Falcon-1 vs. Falcon-2 vs. Falcon-3. Each panel shows one fast-weight update step on the fixed-size matrix state S_{t−1} ∈ **R**<sup>dₓ×dᵥ</sup>. We write q_t := ϕ(q_t) for the query feature. In panels (A)–(B), r_t := v_t − S_{t−1}<sup>⊤</sup> x_t. (A) Falcon-1 applies one scalar η_t to all dᵥ value channels; every column of S_t receives the same plasticity. (B) Falcon-2 promotes the step size to a vector η_t ∈ **R**<sup>dᵥ</sup> shown as the orange strip above the update card: each column of S_t is updated with its own gain η_{j,t}, while the write feature x_t and residual r_t remain shared. (C) Falcon-3 uses a scalar η_t and a sliding window I_t of B recent causal pairs, with window residuals r_{j,t} := v_j − S_{t−1}<sup>⊤</sup> x_j; the blue/green strips show four {x_j, v_j}_{j∈I_t} entries. The read o_t = S_t<sup>⊤</sup> q_t uses the updated state in all three cases.

Once read-after-write semantics are fixed, there is a convention mismatch: many recurrences bind the same-step pair (ϕ(k_t), v_t) (or (k_t, v_t) when ϕ is the identity), whereas the prefix-prediction objective studied here pairs the newly revealed target with the prefix feature that was available when it was predicted, namely (ϕ(k_{t−1}), v_t), or equivalently (ϕ(k_i), v_{i+1}) under standard indexing. The same-step pairing is still causal, but it optimizes a different internal fast-memory objective.

We therefore recast state-based sequence modeling as _autoregressive next-latent prediction_. The recurrent state S_t acts as a fast linear predictor from the prefix write feature x_t := ϕ(k_{t−1}) to the newly revealed target v_t. Building on Titans and ATLAS-style internal-memory views [3, 4], we make this alignment explicit and derive normalized first-order updates that remain compatible with SSD-style chunk-parallel training [9]. Our contributions are as follows:

- We identify the fast-memory training pair induced by read-after-write autoregressive modeling and separate it from the common same-step association.

- We derive Falcon-1, Falcon-2, and Falcon-3 as normalized first-order regression writes. Scalar or per-column gains β control plasticity, λ_t controls shrinkage, and the realized step sizes η are matched to the appropriate local smoothness scale.

- We derive inner-product counterparts, Falcon-1A, Falcon-2A, and Falcon-3A, using the same plasticity/forgetting semantics but interpreting the denominator as write-magnitude normalization rather than curvature normalization. Here Falcon-2A is the per-column inner-product analogue of Falcon-2.

- We give chunk-parallel implementations for the resulting recurrences and evaluate representative regression and inner-product variants in language modeling and arithmetic extrapolation.

## 2 Background

### 2.1 State Space Models

State-space representations have a long history in classical control, filtering, realization theory, and system identification. Twentieth-century foundations include Kalman filtering, state-variable realization, optimal filtering, and linear-systems theory [15, 18, 19, 21, 22]. Modern neural State Space Models (SSMs) [9, 12] process a sequence of inputs x(t) ∈ **R**<sup>d_in</sup> through a compressed latent state h(t) ∈ **R**<sup>n</sup>, producing outputs y(t) ∈ **R**<sup>d_out</sup>. A continuous-time state-space representation has the form

$$
\dot{\mathbf{h}}(t)=\mathbf{A}(t)\mathbf{h}(t)+\mathbf{B}(t)\mathbf{x}(t),\qquad \mathbf{y}(t)=\mathbf{C}(t)^\top\mathbf{h}(t),
$$

where A(t) ∈ **R**<sup>n×n</sup>, B(t) ∈ **R**<sup>n×d_in</sup>, and C(t) ∈ **R**<sup>n×d_out</sup>. Conditional on these coefficients, the dynamics are linear in the hidden state; the coefficients themselves may be fixed, time varying, or data dependent.

Modern selective SSMs, such as Mamba [12], parametrize (B, C, ∆) as functions of the current input x_t, allowing for content-aware filtering. Mamba-2 [9] further simplifies the transition matrix A to a scalar or diagonal structure, establishing a theoretical bridge known as Structured State Space Duality (SSD). This duality demonstrates that the recurrent SSM is equivalent to a specific form of causal linear attention, enabling efficient training via chunk-parallel matrix multiplications while maintaining constant-state inference.

### 2.2 Linear Attention

Linear Attention [20] circumvents the O(N<sup>2</sup>) complexity of standard attention by replacing the softmax with a kernel feature map ϕ(·) : **R**<sup>d</sup> → **R**<sup>m</sup> such that κ(q_t, k_j) = ϕ(q_t)<sup>⊤</sup> ϕ(k_j). Exploiting the associativity of matrix multiplication, the output o_t ∈ **R**<sup>dᵥ</sup> for the _t_-th token is:

$$
\mathbf{o}_t=\frac{\sum_{j=1}^{t}\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_j)\mathbf{v}_j}{\sum_{j=1}^{t}\phi(\mathbf{q}_t)^\top\phi(\mathbf{k}_j)}=\frac{\left(\sum_{j=1}^{t}\phi(\mathbf{k}_j)\mathbf{v}_j^\top\right)^\top\phi(\mathbf{q}_t)}{\phi(\mathbf{q}_t)^\top\sum_{j=1}^{t}\phi(\mathbf{k}_j)}. \tag{2.1}
$$

This formulation allows the context to be compressed into a recurrent matrix state S_t ∈ **R**<sup>m×dᵥ</sup> and a normalizer z_t ∈ **R**<sup>m</sup>:

$$
o_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)+\varepsilon_{\mathrm{attn}}},\qquad S_t=S_{t-1}+\phi(k_t)v_t^\top,\qquad z_t=z_{t-1}+\phi(k_t). \tag{2.2}
$$

For a fresh sequence, Eq. (2.2) is exactly equivalent to Eq. (2.1) when S_0 = 0, z_0 = 0, ε_attn = 0, and the denominator is nonzero. With ε_attn > 0, it is the usual stabilized positive-feature variant. The normalized form is attention-like only when the read normalizer is nonnegative; signed-feature caveats are deferred to Appendix C.2.

_Causality and indexing._ Eq. (2.2) follows the standard Transformer convention: at position t we read from the updated state (S_t, z_t), and the resulting representation is used to predict token t+1. Our next-latent alignment shifts the write stream by one: after observing v_t, we write it under the previous write feature ϕ(k_{t−1}), or equivalently, (ϕ(k_i), v_{i+1}) under standard indexing with i = t − 1. This yields the read-after-write recurrence

$$
o_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)+\varepsilon_{\mathrm{attn}}},\qquad S_t=S_{t-1}+\phi(k_{t-1})v_t^\top,\qquad z_t=z_{t-1}+\phi(k_{t-1}), \tag{2.3}
$$

where ε_attn ≥ 0 is a small stabilizer. Defining the shifted write-feature stream

$$
\widetilde{\mathbf{x}}_1:=\mathbf{0},\qquad \widetilde{\mathbf{x}}_t:=\phi(\mathbf{k}_{t-1})\quad\text{for }t\ge 2,
$$

Eq. (2.3) is exactly Eq. (2.2) with the standard write-feature stream {ϕ(k_t)}_{t=1}<sup>T</sup> replaced by {x̃_t}_{t=1}<sup>T</sup> when ε_attn = 0; for ε_attn > 0, it is the corresponding stabilized shifted variant. The boundary condition is therefore imposed in feature space rather than raw-key space.

_Normalized vs. unnormalized linear attention._ The denominator in Eq. (2.1) uses the normalizer state z_t to rescale the readout. Many SSM/SSD-style architectures instead drop the denominator (and z_t) and use an unnormalized inner-product read:

$$
o_t=S_t^\top\phi(q_t),\qquad S_t=(1-\eta_t\lambda_t)S_{t-1}+\eta_t\phi(k_{t-1})v_t^\top, \tag{2.4}
$$

with the unshifted convention recovered by replacing k_{t−1} with k_t. In this denominator-free form, state magnitude and the effective memory timescale are controlled by explicit decay (e.g., λ_t > 0) and/or gain control. Section 4.3 shows that the numerator-state update in Eq. (2.4) is exactly gradient descent on an inner-product objective. The auxiliary normalizer z_t in the normalized variants is a separate bookkeeping state for the read denominator; it is not itself obtained from that objective.

Accordingly, Eq. (2.4) is the gradient-descent update for the inner-product objective in Section 4.3. When λ_t = 0, the write is purely additive rank-one Hebbian learning; when λ_t > 0, it is additive plus scalar shrinkage. As noted in Section 2.1, Mamba-2 proves that the no-normalizer recurrence is functionally equivalent to a specific class of SSMs under the SSD framework.

### 2.3 Delta Networks

Fast Weight Programmers and Delta Networks [30] formulate sequence modeling as the online learning of a value-retrieval function. Let S_{t−1} ∈ **R**<sup>d×dᵥ</sup> denote the fast-weight state matrix. Instead of purely additive accumulation, standard Delta Networks employ an error-driven update derived from the gradient of the instantaneous squared error between the state’s reconstruction of the current key and value:

$$
\ell_t(S):=\frac{1}{2}\left\|S^\top k_t-v_t\right\|_2^2. \tag{2.5}
$$

Here, S<sup>⊤</sup> k_t represents the model’s prediction of value v_t given key k_t. The gradient with respect to the state is ∇_S ℓ_t(S) = k_t(S<sup>⊤</sup> k_t − v_t)<sup>⊤</sup>.

_Delta rule._ We denote the gradient step size by η_t; later, β_t denotes a dimensionless normalized gain and η_t the induced step size. A single online gradient step gives

$$
S_t=S_{t-1}-\eta_t\,k_t(S_{t-1}^\top k_t-v_t)^\top=(I-\eta_t k_t k_t^\top)S_{t-1}+\eta_t k_t v_t^\top. \tag{2.6}
$$

The rank-one factor performs a targeted shrinkage/edit along the current key direction; it becomes an orthogonal projection only when η_t = 1/‖k_t‖<sub>2</sub><sup>2</sup>. Gated Delta Networks add an explicit global decay gate; notation and comparison details are in Appendix C.3.

**Figure 2** Three equivalent views of denominator-free linear attention. The diagram shows the standard same-step write stream ϕ(k_t)v_t<sup>⊤</sup>; the next-latent version replaces it by the shifted stream x_t v_t<sup>⊤</sup> with x_t := ϕ(k_{t−1}). (A) The recurrent form maintains a fixed-size matrix state S_t ∈ **R**<sup>d×dᵥ</sup>. (B) For a fresh sequence (S_0 = 0), unrolling the recurrence yields a masked-attention form with a causal mask M: O = (ϕ(Q)ϕ(K)<sup>⊤</sup> ⊙ M)V. This costs O(N<sup>2</sup>) time but is fully parallel over the sequence dimension. (C) The chunk-wise parallel form interpolates between (A) and (B): the sequence is split into M chunks of size C, intra-chunk computation is performed by parallel masked attention, and a fixed-size state S<sup>(k)</sup> ∈ **R**<sup>d×dᵥ</sup> is propagated across chunks.

## 3 Autoregressive Next-Latent Prediction

In this section, we cast the recurrent write as an explicit online optimization problem. Under the read-after-write convention, the causal example revealed at step t pairs the newly observed target with the prefix write feature available when that target was predicted, namely x_t = ϕ(k_{t−1}) and y_t = v_t. Standard DeltaNet instead uses the same-step pair (ϕ(k_t), v_t); that pairing remains causal, but it corresponds to a different local fast-memory objective. We therefore model S as an online linear predictor from x_t to y_t and optimize an instantaneous ridge-regression loss [3, 4, 38]:

$$
\ell_t(\mathbf{S})\triangleq\frac{1}{2}\left\|\mathbf{S}^\top\mathbf{x}_t-\mathbf{y}_t\right\|_2^2+\frac{\lambda_t}{2}\|\mathbf{S}\|_F^2, \tag{3.1}
$$

where λ_t ≥ 0 is a regularization coefficient. While full-batch minimization of the cumulative loss corresponds to the offline solution found in methods like MesaNet [37], efficient autoregressive modeling requires an online approximation. We therefore employ Online Gradient Descent (OGD).

_Notation._ In kernelized linear attention, the key that writes to memory is typically a feature vector ϕ(k) ∈ **R**<sup>m</sup> rather than the raw key k ∈ **R**<sup>d</sup>. All derivations in this section are interpreted

$$
\mathbf{x}_t\equiv\phi(k_{t-1})\in\mathbb{R}^m,\qquad \mathbf{S}_t\in\mathbb{R}^{m\times d_v},
$$

so we treat x_t as the generic write feature and keep notation uncluttered. Queries used for retrieval, e.g., ϕ(q_t) in linear attention, live in the same feature space but need not equal x_t. Whenever a summary sentence informally refers to a pairing in raw-key space, the mathematically exact kernelized object is the corresponding write feature.

_Implicit fast-memory objective._ Eq. (3.1) is the instantaneous objective whose gradient step defines the fast-memory write rule; it is not an additional supervised loss beyond the outer autoregressive likelihood. During training, we differentiate through the update so that the slow weights (which produce (q, k, v) as well as β_t, λ_t) learn representations and gates that make these local updates useful.

_Indexing and causality conventions._ We use the read-after-write (RAW) convention throughout: after token t is observed and written, the updated state S_t is read to predict token t+1. Under next-latent alignment, the causal write pair is therefore (ϕ(k_{t−1}), v_t), or equivalently (ϕ(k_i), v_{i+1}) under standard indexing. We set S_0 = 0 and impose the feature-space boundary x_1 := 0. For update rules with explicit shrinkage, the boundary sentinel is also assigned η_1 := 0 (equivalently, α_1 = 0, γ_1 = 1 in the log-space notation); otherwise λ_1 > 0 would decay a carried state even though no data pair is written. Detailed RAW/RBW and boundary conventions are deferred to Appendix C.5.

With this convention, the internal fast-memory prediction is ŷ_t := S_{t−1}<sup>⊤</sup> x_t, with residual r_t = y_t − ŷ_t. This is distinct from the model readout at position t, which under RAW uses the updated state S_t.

_Fast memory as continual learning._ The recurrent state is the fast memory updated within the forward pass; each token provides a local training pair (x_t, y_t). Across the family, β_t controls plasticity and λ_t controls shrinkage/forgetting; the realized η_t depends on the local normalization statistic, which is smoothness-matched for regression and energy-based for the inner-product implementations.

### 3.1 Online Gradient Descent Update

The gradient of the instantaneous loss in Eq. (3.1) with respect to the state S is:

$$
\nabla_{\mathbf{S}}\ell_t(\mathbf{S})=\mathbf{x}_t(\mathbf{S}^\top\mathbf{x}_t-\mathbf{y}_t)^\top+\lambda_t\mathbf{S}. \tag{3.2}
$$

Applying a single gradient descent step with learning rate η_t yields the update rule:

$$
\begin{aligned}
\mathbf{S}_t&\leftarrow\mathbf{S}_{t-1}-\eta_t\nabla_{\mathbf{S}}\ell_t(\mathbf{S}_{t-1})\\
&=\mathbf{S}_{t-1}-\eta_t\left[\mathbf{x}_t(\mathbf{S}_{t-1}^\top\mathbf{x}_t-\mathbf{y}_t)^\top+\lambda_t\mathbf{S}_{t-1}\right]\\
&=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\eta_t\mathbf{x}_t\mathbf{r}_t^\top,
\end{aligned} \tag{3.3}
$$

where r_t ≜ y_t − S_{t−1}<sup>⊤</sup> x_t is the residual (prediction error). Note that, unlike standard Delta Networks, r_t measures the discrepancy between the prediction from the previous write feature x_t = ϕ(k_{t−1}) and the current value v_t.

This is gradient descent on the instantaneous ridge objective. With the normalized step size below, it becomes a normalized update. In the special case λ_t = 0 and ε = 0, it reduces exactly to the classical NLMS recursion; for ε > 0, it is the usual stabilized NLMS variant. Specifically, the loss ℓ_t is L_t-smooth with respect to the Frobenius norm, with smoothness constant L_t = ‖x_t‖<sub>2</sub><sup>2</sup> + λ_t. To ensure numerical stability and scale robustness, we adopt the normalized step size:

$$
\eta_t=\frac{\beta_t}{\|\mathbf{x}_t\|_2^2+\lambda_t+\varepsilon},\qquad \beta_t\in(0,2),\ \varepsilon\ge 0. \tag{3.4}
$$

We adopt the convention η_t := 0 when ‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε = 0, and also at the boundary sentinel t = 1 when x_1 = 0 is used to denote “no causal pair.” In analysis, we may take ε = 0 and assume L_t > 0. In implementations, we take ε > 0 for numerical robustness; any ε > 0 only decreases η_t and therefore preserves the descent guarantees below.

Appendix C.6 records secondary implementation details, including the β_t > 1 sign-flip regime and the positive-decay interpretation of ridge shrinkage under log-space unrolling.

### 3.2 Analysis

We show that the normalized step size yields per-step descent in the instantaneous regularized objective ℓ_t, a basic local stability property. This statement is pointwise in t: it does not imply monotone decrease of the cumulative online loss ∑_s ℓ_s or of the outer autoregressive training objective.

**Lemma 3.1** (Per-step Descent for Smooth Losses). Let f : **R**<sup>dₓ×dᵥ</sup> → **R** be L-smooth with respect to the Frobenius norm. For any step size η ∈ (0, 2/L), the gradient step S<sup>+</sup> = S − η∇f(S) satisfies

$$
f(\mathbf{S}^+)\le f(\mathbf{S})-\frac{\eta(2-\eta L)}{2}\|\nabla f(\mathbf{S})\|_F^2. \tag{3.5}
$$

_Proof._ By L-smoothness, for any S and S<sup>′</sup>,

$$
f(\mathbf{S}')\le f(\mathbf{S})+\langle\nabla f(\mathbf{S}),\mathbf{S}'-\mathbf{S}\rangle+\frac{L}{2}\|\mathbf{S}'-\mathbf{S}\|_F^2.
$$

Set S<sup>′</sup> = S<sup>+</sup> = S − η∇f(S) and simplify.

**Step-size parametrization.** Choosing η = β/L with β ∈ (0, 2) (hence requiring L > 0) yields a decrease coefficient β(2 − β)/(2L). For L > 0, the stabilized choice η = β/(L + ε) with ε ≥ 0 also lies in (0, 2/L). When L = 0, this interval is undefined; in the degenerate cases arising here (x_t = 0 and λ_t = 0, or the corresponding windowed analogue), the gradient is zero, so we define the update to be a no-op by setting η := 0.

### 3.3 Delta Networks as Regression

In this section, we interpret many previous _fast weight_ models under this optimization framework. We observe that Delta Networks and Linear Attention can be viewed as gradient updates induced by specific online objective functions.

By substituting the regression assignments x_t ← ϕ(k_{t−1}) and y_t ← v_t, Eq. (3.3) recovers the functional form of the Delta Network update rule [30], but with the critical index shift:

$$
\mathbf{S}_t=\underbrace{\left((1-\eta_t\lambda_t)\mathbf{I}_{d_x}-\eta_t\mathbf{x}_t\mathbf{x}_t^\top\right)}_{\text{Decay \& Targeted Forget}}\mathbf{S}_{t-1}+\underbrace{\eta_t\mathbf{x}_t\mathbf{y}_t^\top}_{\text{Write}},\qquad \mathbf{x}_t=\phi(k_{t-1}),\ \mathbf{y}_t=v_t. \tag{3.6}
$$

Here, the rank-one term x_t x_t<sup>⊤</sup> S_{t−1} is the left Hessian action of the squared-error loss along the current write-feature direction. Intuitively, it reduces the component of the current predictor that acts on x_t = ϕ(k_{t−1}) before adding the new target y_t = v_t.

In contrast, replacing the regression (MSE) loss with the inner-product objective of Section 4.3 removes the residual term and yields an additive write. With the standard unshifted assignment (x_t, y_t) = (ϕ(k_t), v_t) (or (k_t, v_t) in the unkernelized case), this is the familiar Linear Attention / Mamba-2 accumulation. With the next-latent assignment (x_t, y_t) = (ϕ(k_{t−1}), v_t), it becomes the one-step-shifted variant used by our methods (e.g., Falcon-3A in Section 4.5).

This regression perspective motivates a key algorithmic improvement that we analyze in Section 4: with objective-matched normalization, the rank-one regression step uses L_t = ‖x_t‖<sub>2</sub><sup>2</sup> + λ_t, while the sliding rule uses L_t<sup>(B)</sup> = λ_max(C̄_t<sup>(B)</sup>) + λ_t. This suggests that fixed learning rates are scale-mismatched for regression-style fast-weight updates; for inner-product writes, the same normalization is better viewed as a magnitude stabilizer than as a curvature requirement.

Appendix A.2 gives reference pseudocode for the sequential first-order online-ridge update.

## 4 Falcon: Fast Weight Attention

Fast-weight memories and linear-attention architectures can be interpreted as online models that update a recurrent memory during the forward pass, tracing back to classical fast-weight mechanisms and their modern instantiations in linear Transformers and Delta-style rules [2, 14, 30, 31]. In this section, we derive Falcon from two local objectives under the shifted ϕ(k_{t−1}) → v_t alignment: squared-error regression and a negative inner-product objective. This yields normalized step sizes, explicit forgetting controls, and sliding-window variants.

_Naming and formula summary._ All variants use the same causal pair

$$
\mathbf{x}_t:=\phi(k_{t-1}),\qquad \mathbf{y}_t:=\mathbf{v}_t,\qquad \mathbf{x}_1:=0,\qquad \eta_1:=0,
$$

and read after writing, o_t = S_t<sup>⊤</sup> ϕ(q_t). Let r_t := y_t − S_{t−1}<sup>⊤</sup> x_t and Diag(η_t) denote the diagonal matrix of per-column step sizes. The regression family is

$$
\begin{aligned}
\text{Falcon-1:}\quad &\mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\eta_t\,\mathbf{x}_t\mathbf{r}_t^\top,\qquad \eta_t=\frac{\beta_t}{\|\mathbf{x}_t\|_2^2+\lambda_t+\varepsilon},\\
\text{Falcon-2:}\quad &\mathbf{S}_t=\mathbf{S}_{t-1}\left(\mathbf{I}_{d_v}-\lambda_t\,\mathrm{Diag}(\boldsymbol{\eta}_t)\right)+\mathbf{x}_t(\boldsymbol{\eta}_t\odot\mathbf{r}_t)^\top,\qquad \eta_{j,t}=\frac{\beta_{j,t}}{\|\mathbf{x}_t\|_2^2+\lambda_t+\varepsilon},\\
\text{Falcon-3:}\quad &\mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\frac{\eta_t}{B_t}\sum_{j\in I_t}\mathbf{x}_j\left(\mathbf{y}_j-\mathbf{S}_{t-1}^\top\mathbf{x}_j\right)^\top,\qquad \eta_t=\frac{\beta_t}{\mu_t^{(B)}+\lambda_t+\varepsilon}.
\end{aligned}
$$

Here μ_t<sup>(B)</sup> = λ_max(B_t<sup>−1</sup> ∑_{j∈I_t} x_j x_j<sup>⊤</sup>). The inner-product family replaces the residual regression write by direct target writes:

$$
\begin{aligned}
\text{Falcon-1A:}\quad &\mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\eta_t\,\mathbf{x}_t\mathbf{y}_t^\top,\qquad \eta_t=\frac{\beta_t}{E_t+\lambda_t+\varepsilon},\\
\text{Falcon-2A:}\quad &\mathbf{S}_t=\mathbf{S}_{t-1}(\mathbf{I}_{d_v}-\lambda_t\,\mathrm{Diag}(\boldsymbol{\eta}_t))+\mathbf{x}_t(\boldsymbol{\eta}_t\odot\mathbf{y}_t)^\top,\qquad \eta_{j,t}=\frac{\beta_{j,t}}{E_t+\lambda_t+\varepsilon},\\
\text{Falcon-3A:}\quad &\mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\eta_t\bar{\mathbf{N}}_t^{(B)},\qquad \eta_t=\frac{\beta_t}{\bar{E}_t^{(B)}+\lambda_t+\varepsilon},
\end{aligned}
$$

where E_t = ‖x_t‖<sub>2</sub><sup>2</sup>, N̄_t<sup>(B)</sup> = B_t<sup>−1</sup> ∑*{j∈I_t} x_j y_j<sup>⊤</sup>, and Ē_t<sup>(B)</sup> = B_t<sup>−1</sup> ∑*{j∈I_t} ‖x_j‖<sub>2</sub><sup>2</sup>. Thus, the index 1/2/3 denotes scalar, per-column, and sliding-window dynamics, respectively. The suffix “A” denotes the inner-product objective.

**Figure 3** Conceptual Overview. (A) Many fast-weight rules bind the same-step write-feature/target pair (ϕ(k_t), v_t) as a cache-style association. Under the prefix-prediction fast-memory objective studied here, the example revealed at step t pairs a prefix write feature with the newly observed target, yielding (ϕ(k_{t−1}), v_t). (B) **Falcon-1 / Falcon-2 (Next-Latent Prediction):** the state S_{t−1} predicts v_t from the prefix feature x_t := ϕ(k_{t−1}), then performs an online NLMS-stabilized ridge-regression update. (C) **Falcon-3 / Falcon-3A (Sliding Mini-batch):** applies a mini-batch regression (or inner-product) step over an active window I_t of nominal size B (realized size B_t := |I_t| ≤ B) over causal pairs (x_j, v_j) with x_j := ϕ(k_{j−1}).

### 4.1 Scaled Linear Attention and Scaled DeltaNet

Unlike softmax attention, which uses the scaled dot product ⟨q, k⟩/√d, fast-weight recurrences are directly sensitive to the norms of queries and keys: (i) dot-product reads grow with ‖q_t‖<sub>2</sub>‖k‖<sub>2</sub>, and (ii) additive (inner-product) writes grow with the write-feature norm. To stabilize both the read and the write streams, especially under long decoding horizons and mixed precision, we use explicit feature scaling/normalization.

_Scaled features._ We define a generic RMS normalization operator for a vector u ∈ **R**<sup>d_u</sup>:

$$
\mathrm{RMSNorm}(\mathbf{u}):=\frac{\mathbf{u}}{\sqrt{\|\mathbf{u}\|_2^2/d_u+\varepsilon_{\mathrm{rms}}}},
$$

where ε_rms > 0 is a small stabilizer. Unless stated otherwise, we apply RMSNorm to the (q_t, k_t) projections used by fast-weight reads/writes, before forming dot products or outer products. This default differs from common ℓ<sub>2</sub>-normalized DeltaNet variants (e.g., in Gated DeltaNet implementations) and is substantially more stable in mixed precision because standard RMSNorm keeps coordinate magnitudes Θ(1). Moreover,

$$
\|\mathrm{RMSNorm}(\mathbf{u})\|_2^2=\frac{d_u\|\mathbf{u}\|_2^2}{\|\mathbf{u}\|_2^2+d_u\varepsilon_{\mathrm{rms}}}\le d_u,
$$

so in the usual regime ‖u‖<sub>2</sub><sup>2</sup> ≫ d_u ε_rms we indeed have ‖RMSNorm(u)‖<sub>2</sub><sup>2</sup> ≈ d_u. By default, we do not normalize values v_t; value normalization (VNorm) is optional and disabled unless explicitly enabled.

_Scaled Linear Attention._ Under next-latent alignment, we use the RMS-normalized projections in the feature space. The scalar denominator-free inner-product recurrence, denoted Falcon-1A below, is

$$
o_t=\mathbf{S}_t^\top\phi(q_t),\qquad \mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\eta_t\,\mathbf{x}_t\mathbf{v}_t^\top,\qquad \mathbf{x}_t:=\phi(k_{t-1}).
$$

Its per-column counterpart, Falcon-2A, replaces the scalar write gain by a vector η_t ∈ **R**<sup>dᵥ</sup>:

$$
\mathbf{S}_t=\mathbf{S}_{t-1}\left(\mathbf{I}_{d_v}-\lambda_t\,\mathrm{Diag}(\boldsymbol{\eta}_t)\right)+\mathbf{x}_t(\boldsymbol{\eta}_t\odot\mathbf{v}_t)^\top.
$$

The corresponding normalized numerator/denominator recurrence is recorded in Appendix C.1; in signed-feature settings, the denominator caveat in Appendix C.2 applies.

_Scaled DeltaNet and the common ridge parameterization._ For regression-style fast weights, we use the same scaled write-feature x_t inside the NLMS update:

$$
\mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\eta_t\,\mathbf{x}_t\left(\mathbf{v}_t-\mathbf{S}_{t-1}^\top\mathbf{x}_t\right)^\top,\qquad \eta_t=\frac{\beta_t}{\|\mathbf{x}_t\|_2^2+\lambda_t+\varepsilon}.
$$

In scaled implementations, the network may emit a dimensionless base ridge λ̄_t that is converted to the actual coefficient used by the recurrence, λ_t = λ̄_t E_t, where E_t is the appropriate normalization statistic: ‖x_t‖<sub>2</sub><sup>2</sup> for Falcon-2 and μ_t<sup>(B)</sup> := λ_max(C̄_t<sup>(B)</sup>) for Falcon-3. We then set

$$
\eta_t=\frac{\beta_t}{E_t+\lambda_t+\varepsilon},\qquad \alpha_t:=\eta_t\lambda_t,\qquad \gamma_t:=1-\alpha_t.
$$

Here E_t = ‖x_t‖<sub>2</sub><sup>2</sup> for the non-sliding scalar/per-column rules (Falcon-1/Falcon-2 and Falcon-1A/Falcon-2A), while E_t = μ_t<sup>(B)</sup> for Falcon-3 and E_t = Ē_t<sup>(B)</sup> for Falcon-3A. For regression, E_t is the local smoothness scale of the data term; for inner-product writes, the corresponding energy statistics in Sections 4.3 and 4.5 are practical write-magnitude controls. Exact scale-robustness identities, detached-statistics details, the normalized linear-attention recurrence, and log-space positive-decay handling are deferred to Appendix C.1 and Appendix C.6.

### 4.2 Regression Loss (Delta Network)

We formulate the state update as an autoregressive linear regression problem. At time step t, let the state be S_{t−1} ∈ **R**<sup>dₓ×dᵥ</sup>, the write feature be x_t ≜ ϕ(k_{t−1}) ∈ **R**<sup>dₓ</sup>, and the target be y_t ≜ v_t ∈ **R**<sup>dᵥ</sup>. (In the unkernelized case, ϕ is the identity and dₓ = d.) The state S_{t−1} acts as a linear predictor mapping the prefix feature x_t to the newly observed target y_t.

The instantaneous squared-error loss is

$$
f_t(\mathbf{S}):=\frac{1}{2}\left\|\mathbf{S}^\top\mathbf{x}_t-\mathbf{y}_t\right\|_2^2. \tag{4.1}
$$

Evaluated at the pre-update state, the residual is r_t ≜ y_t − S_{t−1}<sup>⊤</sup> x_t. The gradient with respect to the state is:

$$
\nabla_{\mathbf{S}}f_t(\mathbf{S}_{t-1})=\mathbf{x}_t(\mathbf{S}_{t-1}^\top\mathbf{x}_t-\mathbf{y}_t)^\top=-\mathbf{x}_t\mathbf{r}_t^\top. \tag{4.2}
$$

_Delta update (standard vs. next-latent)._ A single step of Online Gradient Descent (OGD) with learning rate η_t yields the Delta update:

$$
\begin{aligned}
\mathbf{S}_t&=\mathbf{S}_{t-1}-\eta_t\nabla_{\mathbf{S}}f_t(\mathbf{S}_{t-1})\\
&=\mathbf{S}_{t-1}+\eta_t\mathbf{x}_t\mathbf{r}_t^\top\\
&=(\mathbf{I}_{d_x}-\eta_t\mathbf{x}_t\mathbf{x}_t^\top)\mathbf{S}_{t-1}+\eta_t\mathbf{x}_t\mathbf{y}_t^\top.
\end{aligned} \tag{4.3}
$$

Under next-latent alignment we have x_t = ϕ(k_{t−1}) and y_t = v_t. Replacing k_{t−1} with k_t (equivalently, x_t ← ϕ(k_t)) recovers the unshifted DeltaNet update of Schlag et al. [30].

_L<sub>2</sub> Regularization._ Adding an L<sub>2</sub> penalty (λ_t/2)‖S‖_F<sup>2</sup> to the instantaneous loss yields the shrinkage term −η_t λ_t S_{t−1} in the online update (cf. Eq. (3.3)). Under normalized step sizes, this results in the multiplicative factor (1 − η_t λ_t), which we treat as a simple and controllable forgetting mechanism.

_Falcon-2: Adaptive Learning Rates._ We propose **Falcon-2**, which combines NLMS-style normalization with per-channel adaptive learning rates. In Appendix F, we derive a vectorized dual form that makes column-wise adaptivity computationally tractable on GPUs. This allows the step size to be a vector η_t ∈ **R**<sup>dᵥ</sup>, tailoring the update magnitude for each value channel (column of S) independently. In the models studied here, we use the standard multi-head factorization: each head carries its own fast state, and the same per-column rule is applied independently within that head.

_Per-column NLMS step sizes._ Concretely, we use an NLMS-style normalizer shared across columns and learn per-column gains (equivalently, per output-feature / column gains):

$$
\eta_{j,t}=\frac{\beta_{j,t}}{\|\mathbf{x}_t\|_2^2+\lambda_t+\varepsilon},\qquad \beta_{j,t}\in(0,2),\ \varepsilon>0.
$$

When λ_t = 0, ε = 0, and the gains are tied across channels (β_{j,t} ≡ β_t), this reduces to the classical scalar NLMS step size; otherwise, it is a column-wise NLMS generalization with a shared normalizer. Since the squared-error (ridge) loss decomposes across value coordinates (columns of S), the per-step descent argument from Lemma 3.1 applies column-wise provided 0 < β_{j,t} < 2 for all j. Equivalently, Falcon-2 is a collection of dᵥ independent scalar-step updates on a separable objective, rather than a single Frobenius-gradient step with a full matrix-valued learning rate.

_Update rule._ Let η_t = (η_{1,t}, . . . , η_{dᵥ,t})<sup>⊤</sup>. The update can be written compactly as:

$$
\mathbf{S}_t=\mathbf{S}_{t-1}\left(\mathbf{I}_{d_v}-\lambda_t\,\mathrm{Diag}(\boldsymbol{\eta}_t)\right)+\mathbf{x}_t(\boldsymbol{\eta}_t\odot\mathbf{r}_t)^\top, \tag{4.4}
$$

An expanded edit decomposition, separating the per-column shrinkage path from the feature-direction edit, is deferred to Appendix F.

**Figure 4** Three equivalent views of the Falcon-1 rank-one kernel. For readability, the displayed WY algebra uses the no-ridge case λ_t = 0; the λ_t > 0 recurrence is reduced exactly to this form by the chunk-local positive-decay renormalization in Appendix G, while the underlying no-ridge WY kernel is given in Appendix E. (A) The recurrent form maintains a fixed-size matrix state S_t ∈ **R**<sup>dₓ×dᵥ</sup> and applies the rank-one edit (I − η_t x_t x_t<sup>⊤</sup>) before writing the new target v_t under the shifted feature x_t := ϕ(k_{t−1}). (B) With U := X<sup>⊤</sup> Diag(√η), the WY form converts the recurrence into the masked pattern ϕ(Q)S_0 + (ϕ(Q)U ⊙ M)B. (C) The chunk-wise form splits the sequence into M chunks of size C and performs one multi-right-hand-side triangular solve per chunk.

_Relation to RWKV-7 and Kimi Linear Attention._ A brief comparison to RWKV-7 and Kimi Linear Attention is moved to Appendix C.6.

The equivalent column-wise recursion and the log-space positive-decay renormalization used by the chunk-parallel kernels are deferred to Appendix F.

_Chunk-parallel implementation._ Falcon-2 can be trained sequence-parallel by chunking the length axis and using a Gram/WY representation within each chunk. In the multi-head setting used here, this computation is applied independently within each head. Within a chunk, the WY/Gram form builds a shared key Gram matrix and a channel-dependent unit-lower-triangular system. The injected-value and projected-history paths share this triangular factor, so the implementation solves one merged residual system rather than two. This removes one batched TriSolve per chunk in the forward pass without changing the recurrence or asymptotic complexity, and mirrors the single-inversion form emphasized in Comba [16]. Algorithm 1 gives the single-head Falcon-2 chunk-wise forward pass with the same positive-decay convention used by the implementation. The no-ridge rank-one case is recovered by setting λ_t = 0, in which case γ_{t,j} = 1 and the chunk-local rescaling becomes the identity. Appendix F gives the exact WY/Gram algebra and complexity analysis.

**Figure 5** Three views of Falcon-2 and its batched WY kernel. (A) The general recurrent form maintains a fixed-size matrix state S_t ∈ **R**<sup>dₓ×dᵥ</sup>. Unlike Falcon-1, the step size is a vector η_t ∈ **R**<sup>dᵥ</sup>, so each value channel follows its own plasticity trajectory while sharing the write-feature direction x_t = ϕ(k_{t−1}) and residual r_t = v_t − S_{t−1}<sup>⊤</sup> x_t. (B) Panels (B)–(C) display the no-ridge rank-one kernel. For λ_t > 0, the same equations apply to the exactly equivalent channel-wise renormalized variables of Appendix F. The state factors as S_t = S_0 + X_t<sup>⊤</sup> B_t. Because η is per-channel, B is obtained from one unit-lower-triangular system L_j per value channel, with all channels sharing the write-feature Gram G = X<sup>⊤</sup> X. (C) Within each chunk, the Gram G<sup>(k)</sup> is built once; the dᵥ channel-specific systems are then solved in one batched TriSolve, and a fixed-size matrix state is propagated across chunks.

**Algorithm 1** Falcon-2 (Chunk-parallel Forward)

**Require:** Shifted write features K ∈ **R**<sup>L×dₓ</sup> with row t equal to x_t<sup>⊤</sup>, query features Q ∈ **R**<sup>L×dₓ</sup>, values V ∈ **R**<sup>L×dᵥ</sup>, per-channel step sizes η ∈ **R**<sup>L×dᵥ</sup> with η_{t,j} ≥ 0 (and η_{1,:} = 0 for the boundary sentinel), ridge coefficients λ ∈ **R**<sup>L</sup>_{≥0}, decay floor ε_γ > 0, chunk size C (assume C | L), and initial state S_init ∈ **R**<sup>dₓ×dᵥ</sup>.

**Ensure:** Outputs O ∈ **R**<sup>L×dᵥ</sup> for the per-channel recurrence s_{t,j} = ((1 − α_{t,j})I − η_{t,j} x_t x_t<sup>⊤</sup>)s_{t−1,j} + η_{t,j} v_{t,j} x_t, where α_{t,j} := min(λ_t η_{t,j}, 1 − ε_γ); if the clamp is inactive, this is the ridge update with coefficient λ_t, and otherwise it uses the effective shrinkage coefficient α_{t,j}/η_{t,j} when η_{t,j} > 0.

1. Partition the length-_L_ axis into M = L/C contiguous chunks.
2. S_in ← S_init and initialize O ← 0.
3. **for** m = 1, . . . , M **do**
4. Slice K_{(m)}, Q_{(m)} ∈ **R**<sup>C×dₓ</sup>, V_{(m)} ∈ **R**<sup>C×dᵥ</sup>, η_{(m)} ∈ **R**<sup>C×dᵥ</sup>, and λ_{(m)} ∈ **R**<sup>C</sup>.
5. Set K ← K_{(m)}<sup>⊤</sup> ∈ **R**<sup>dₓ×C</sup> and Q ← Q_{(m)}<sup>⊤</sup> ∈ **R**<sup>dₓ×C</sup>.
6. α ← min(η_{(m)} ⊙ (λ_{(m)} 1_{dᵥ}<sup>⊤</sup>), 1 − ε_γ).
7. log γ ← log1p(−α) and η̂ ← η_{(m)} ⊙ exp(−log γ).
8. Compute chunk-local log-prefixes u_{0,:} ← 0 and, for i = 1:C, u_{i,:} ← u_{i−1,:} + log γ_{i,:} and δ_{i,:} ← exp(u_{i,:}).
9. Rescale values locally: V̂_{i,:} ← V_{(m),i,:} ⊙ exp(−u_{i−1,:}) for i = 1:C.
10. Σ ← √η̂, G ← K<sup>⊤</sup> K, and M ← tril(Q<sup>⊤</sup> K, 0).
11. H ← Q<sup>⊤</sup> S_in and P ← K<sup>⊤</sup> S_in.
12. For each value channel j, form L_j ← I_C + tril(G ⊙ (Σ_{:,j}Σ_{:,j}<sup>⊤</sup>), −1).
13. B̂ ← BatchedSolveTri({L_j}_{j=1}<sup>dᵥ</sup>, Σ ⊙ (V̂ − P)).
14. B ← Σ ⊙ B̂.
15. Ô<sup>(m)</sup> ← H + MB and Ŝ_out ← S_in + KB.
16. Write O_{(m),i,:} ← Ô<sup>(m)</sup>_{i,:} ⊙ δ_{i,:} for i = 1:C.
17. S_in ← Ŝ_out Diag(δ_{C,:}).
18. **end for**
19. **return** O.

### 4.3 Inner Product Loss (Linear Attention and Mamba-2)

We now consider an Inner Product objective that encourages alignment between the state prediction and the target. We write it in minimization form and optionally add an L<sub>2</sub> penalty:

$$
\ell_t^{\mathrm{ip}}(\mathbf{S})\triangleq-\langle\mathbf{S}^\top\mathbf{x}_t,\mathbf{y}_t\rangle+\frac{\lambda_t}{2}\|\mathbf{S}\|_F^2,\qquad \lambda_t\ge 0. \tag{4.5}
$$

When λ_t = 0, the objective is linear in S (no finite minimizer) and gradient descent reduces to purely additive Hebbian writes.

_Standard vs. next-latent alignment._ If we choose the unshifted features (x_t, y_t) = (ϕ(k_t), v_t) (or (k_t, v_t) in the unkernelized case), the additive update below matches the usual Linear Attention write ϕ(k_t)v_t<sup>⊤</sup> (Eq. (2.2)). Our next-latent framework instead uses (x_t, y_t) = (ϕ(k_{t−1}), v_t), yielding a one-step shifted write stream.

_Falcon-A variants and notation._ We use the suffix “A” for the inner-product objective and keep the numerical index aligned with the regression family. Thus Falcon-1A is the scalar non-sliding inner-product rule, Falcon-2A is the per-column non-sliding inner-product rule, and Falcon-3A is the sliding-window inner-product rule in Section 4.5. As in Falcon-1/Falcon-2/Falcon-3, β_t denotes the dimensionless gain, λ_t the actual shrinkage coefficient used by the recurrence (obtained directly or via the same scale-coupled construction described above), and η_t the resulting step size. For the inner-product family, this step size should be read as an energy-normalized write gain rather than as a curvature-matched denominator. Any decay fraction α_t := η_t λ_t is derived rather than independently parameterized.

**Figure 6** Falcon-1A vs. Falcon-2A vs. Falcon-3A. Each panel shows one inner-product fast-weight update step on the fixed-size state S_{t−1} ∈ **R**<sup>dₓ×dᵥ</sup>. We write q_t := ϕ(q_t) for the query feature. Unlike the regression family (Falcon-1/2/3), these rules write the target directly rather than a residual: there is no S_{t−1}<sup>⊤</sup> x_t subtraction inside the write. Forgetting acts only on the carry—through a scalar factor in Falcon-1A/Falcon-3A and through per-column factors in Falcon-2A. (A) Falcon-1A applies one scalar η_t to all dᵥ value channels; every column of S_t receives the same energy-normalized write gain η_t = β_t/(‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε) (uniform orange shading and flat per-column bar). (B) Falcon-2A promotes the write gain to a vector η_t ∈ **R**<sup>dᵥ</sup> shown as the orange strip above the update card: each column of S_t receives its own gain η_{j,t}, while the write feature x_t and target v_t remain shared. (C) Falcon-3A returns to a scalar η_t but writes the windowed average cross-covariance N̄_t<sup>(B)</sup> = B_t<sup>−1</sup> ∑*{j∈I_t} x_j v_j<sup>⊤</sup> over a sliding window I_t of B recent causal pairs; the blue/green strips show four {x_j, v_j}*{j∈I_t} entries. The denominator η_t = β_t/(Ē_t<sup>(B)</sup> + λ_t + ε) uses the window energy Ē_t<sup>(B)</sup> as a write-magnitude normalizer. The read o_t = S_t<sup>⊤</sup> q_t uses the updated state in all three cases.

_Gradient and update._ The gradient of Eq. (4.5) is

$$
\nabla_{\mathbf{S}}\ell_t^{\mathrm{ip}}(\mathbf{S})=-\mathbf{x}_t\mathbf{y}_t^\top+\lambda_t\mathbf{S}.
$$

**Figure 7** Three equivalent views of Falcon-1A. (A) The recurrent form maintains a fixed-size matrix state S_t ∈ **R**<sup>dₓ×dᵥ</sup>. Compared with linear attention, each carry is multiplied by a scalar decay γ_t = 1 − η_t λ_t, and the write feature is the prefix feature x_t := ϕ(k_{t−1}) rather than the same-step feature ϕ(k_t). (B) Unrolling the scalar recurrence yields a masked-attention form with the same shifted features but a decay-weighted causal mask: M_{t,j} = η_j ∏_{r=j+1}<sup>t</sup> γ_r for j ≤ t and 0 otherwise. (C) The chunk-wise form splits the sequence into M chunks of size C.

A scalar gradient step gives the Linear-Attention/Mamba-2 style update, which we denote Falcon-1A:

$$
\mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\eta_t\,\mathbf{x}_t\mathbf{y}_t^\top, \tag{4.6}
$$

where x_t = ϕ(k_{t−1}) and y_t = v_t under next-latent alignment. Setting λ_t = 0 recovers the usual additive write S_t = S_{t−1} + η_t x_t y_t<sup>⊤</sup>.

_Falcon-2A: per-column inner-product write._ Because Eq. (4.5) decomposes over value coordinates, each column can use its own energy-normalized learning rate. Define

$$
\boldsymbol{\eta}_t:=(\eta_{1,t},\ldots,\eta_{d_v,t})^\top.
$$

The per-column inner-product update is

$$
\mathbf{S}_t=\mathbf{S}_{t-1}(\mathbf{I}_{d_v}-\lambda_t\,\mathrm{Diag}(\boldsymbol{\eta}_t))+\mathbf{x}_t(\boldsymbol{\eta}_t\odot\mathbf{y}_t)^\top. \tag{4.7}
$$

Equivalently, the _j_-th column evolves as

$$
\mathbf{s}_{t,j}=(1-\eta_{j,t}\lambda_t)\mathbf{s}_{t-1,j}+\eta_{j,t}y_{t,j}\mathbf{x}_t.
$$

Thus Falcon-2A is not the scalar inner-product rule; it is the per-column inner-product analogue of Falcon-2.

_Falcon-1A/Falcon-2A step sizes._ Unlike regression, the inner-product objective is λ_t-smooth independently of the write-feature energy. Accordingly, the objective-matched denominator would depend only on λ_t; in the inner-product implementations studied here, we instead retain an energy-normalized write gain to control the magnitude of the additive write. Let E_t := ‖x_t‖<sub>2</sub><sup>2</sup>, and if the scale-coupled parameterization is active set λ_t := λ̄_t E_t before applying the update. The scalar Falcon-1A step size is

$$
\eta_t=\frac{\beta_t}{E_t+\lambda_t+\varepsilon},\qquad \beta_t\in(0,2),\ \varepsilon\ge 0. \tag{4.8}
$$

The per-column Falcon-2A step sizes are

$$
\eta_{j,t}=\frac{\beta_{j,t}}{E_t+\lambda_t+\varepsilon},\qquad \beta_{j,t}\in(0,2),\ \varepsilon\ge 0. \tag{4.9}
$$

As in Eq. (3.4), we set η_t := 0 (or η_{j,t} := 0 for all j) when the denominator vanishes, and also at the boundary sentinel t = 1 when x_1 = 0 is imposed. When λ_t > 0, these choices satisfy η_t < 2/λ_t and η_{j,t} < 2/λ_t for any admissible β_t, β_{j,t}. Since ℓ_t<sup>i</sup>p is λ_t-smooth (its Hessian is λ_t I), Lemma 3.1 yields per-step descent for the unclamped scalar update, and the same argument applies column-wise to Eq. (4.7). If the later positive-decay clamp is activated for log-space unrolling, the implemented shrinkage should be interpreted as using the effective ridge coefficient λ̃_t := α_t/η_t in the scalar case, or λ̃_{j,t} := α_{j,t}/η_{j,t} in the per-column case, whenever the corresponding step size is positive. The E_t term is not required by curvature, but stabilizes the write magnitude and yields a sensible λ_t → 0 limit.

_Decay positivity._ Some parallel/unrolled forms (Section 4.6) use γ_t := 1 − η_t λ_t in log space and therefore require γ_t > 0. In implementations, compute α_t := η_t λ_t and, if necessary, clamp α_t ← min(α_t, 1 − ε_γ) before computing log γ_t = log1p(−α_t) (fp32). The clamp is inactive whenever η_t λ_t < 1 − ε_γ; in that regime, the dynamics match γ_t = 1 − η_t λ_t exactly. As above, the descent statement pertains to the unclamped recurrence. When the clamp activates, the implemented recurrence should be viewed as a numerically safe surrogate whose shrinkage path uses the effective ridge coefficient

$$
\tilde{\lambda}_t:=\alpha_t/\eta_t
$$

whenever η_t > 0 (and λ̃_t := 0 when η_t = 0), while the additive write gain remains η_t.

**Figure 8** Three equivalent views of Falcon-2A. (A) The recurrent form maintains a fixed-size matrix state S_t ∈ **R**<sup>dₓ×dᵥ</sup>. (B) Unrolling the per-column recurrence yields a masked-attention form with the same shifted features but dᵥ channel-specific decay-weighted causal masks: M_{t,j}<sup>(c)</sup> = η_{c,j} ∏*{r=j+1}<sup>t</sup> γ*{c,r} for j ≤ t and 0 otherwise. (C) The chunk-wise form splits the sequence into M chunks of size C.

**Algorithm 2** Falcon-3 (Recurrent Form)

**Require:** Query features {q_t}_{t=1}<sup>T</sup> with q_t = ϕ(q_t), shifted write-features {x_t}_{t=1}<sup>T</sup> with x_1 = 0 and x_t = ϕ(k_{t−1}) for t ≥ 2, values {v_t}_{t=1}<sup>T</sup>, window size B, gains β_t ∈ (0, 2), ridge λ_t ≥ 0, stabilizer ε > 0, init S_0 = 0.

**Ensure:** Outputs O ∈ **R**<sup>T×dᵥ</sup> with row t equal to o_t<sup>⊤</sup> = q_t<sup>⊤</sup> S_t (read-after-write), final matrix state S_T, and final FIFO buffer W_T; exact continuation across a later segment requires both S_T and W_T.

1. Initialize empty FIFO buffer W ← [ ] and output buffer O ← 0.
2. **for** t = 1, . . . , T **do**
3. **if** t = 1 **then**
4. η_t ← 0, S_t ← S_{t−1}, o_t ← S_t<sup>⊤</sup> q_t
5. Write o_t<sup>⊤</sup> into row t of O and continue
6. **end if**
7. Push (x_t, v_t) into W; if |W| > B, pop the oldest pair.
8. B_t ← |W|, U_t ← 0_{dₓ×dᵥ}
9. **for all** (x, v) ∈ W **do**
10. U_t ← U_t + x(v − S_{t−1}<sup>⊤</sup> x)<sup>⊤</sup>
11. **end for**
12. Let X_t ∈ **R**<sup>dₓ×B_t</sup> stack the write-features in W.
13. μ_t<sup>(B)</sup> ← λ_max(X_t<sup>⊤</sup> X_t)/B_t ▷ equiv. λ_max(C̄_t<sup>(B)</sup>)
14. η_t ← β_t/(μ_t<sup>(B)</sup> + λ_t + ε)
15. S_t ← (1 − η_t λ_t)S_{t−1} + (η_t/B_t) U_t
16. o_t ← S_t<sup>⊤</sup> q_t
17. Write o_t<sup>⊤</sup> into row t of O
18. **end for**
19. **return** (O, S_T, W)

### 4.4 Mini-batch Update Rule for Regression (Falcon-3)

To better capture local dependencies and reduce noise accumulation, we introduce a sliding-state mechanism: instead of updating the state from only the instantaneous residual, we take a single mini-batch gradient step on a finite history window of nominal size B.

Falcon-3 can be viewed as a sliding-window specialization of the internal-objective view exemplified by ATLAS [4], but here instantiated with a linear matrix memory, a squared-error objective, and strict next-latent alignment. Exact continuation across segment boundaries additionally requires a fixed-width tail of the last B−1 causal pairs; Appendix C.7 records the details.

_Sequence-parallel training._ After zero-padding each active window to width B, Falcon-3 becomes a fixed-rank-B low-rank recurrence. Algorithm 2 gives the reference sequential update, and Algorithm 3 gives the chunk-parallel ParallelFlow implementation based on the positive-decay reduction in Eq. (4.16). Appendix H records the driver construction and mask conventions. The inner-product counterpart (Falcon-3A) admits an explicit masked linear-attention form (Section 4.6), enabling fully vectorized training over the sequence dimension.

For t ≥ 2, let the active window indices be I_t = {j | max(2, t − B + 1) ≤ j ≤ t} and denote the realized window size by B_t := |I_t| ≤ B (so B_t ≥ 1). Define the write feature x_j := ϕ(k_{j−1}) for j ≥ 2 (so x_j = k_{j−1} when ϕ is the identity), and impose the boundary convention x_1 := 0. We set η_1 := 0, so the t = 1 write is a no-op; all windowed objectives/updates below are defined for t ≥ 2. To make the update magnitude (and hence the effective decay) invariant to the nominal window size B, we optimize the window-average squared loss:

$$
\ell_t^{\mathrm{reg},(B)}(\mathbf{S}):=\frac{1}{2B_t}\sum_{j\in I_t}\left\|\mathbf{S}^\top\mathbf{x}_j-\mathbf{v}_j\right\|_2^2+\frac{\lambda_t}{2}\|\mathbf{S}\|_F^2,\qquad (t\ge 2). \tag{4.10}
$$

**Figure 9** Three equivalent views of Falcon-3. (A) The recurrent form maintains a fixed-size matrix state S_t ∈ **R**<sup>dₓ×dᵥ</sup>. Each step writes a mini-batch gradient on the window I_t of the last B causal pairs {(ϕ(k_{j−1}), v_j)}_{j∈I_t}, with all residuals r_{j,t} = v_j − S_{t−1}<sup>⊤</sup> x_j evaluated at the pre-update state. (B) After the scalar positive-decay renormalization (the identity when λ_t = 0), zero-padding each active window to width B recasts the update as a rank-B affine recurrence S_t = S_{t−1} + A_t R_t<sup>⊤</sup> S_{t−1} + A_t R̃_t<sup>⊤</sup>. (C) Splitting the sequence into M chunks of size C yields the exact three-phase ParallelFlow algorithm.

_Sufficient Statistics._ We define the sliding covariance C_t<sup>(B)</sup> and cross-covariance N_t<sup>(B)</sup> matrices:

$$
\mathbf{C}_t^{(B)}\triangleq\sum_{j\in I_t}\mathbf{x}_j\mathbf{x}_j^\top,\qquad \mathbf{N}_t^{(B)}\triangleq\sum_{j\in I_t}\mathbf{x}_j\mathbf{v}_j^\top. \tag{4.11}
$$

Define the window-averaged statistics

$$
\bar{\mathbf{C}}_t^{(B)}:=\frac{1}{B_t}\mathbf{C}_t^{(B)},\qquad \bar{\mathbf{N}}_t^{(B)}:=\frac{1}{B_t}\mathbf{N}_t^{(B)}.
$$

Then the gradient evaluated at the pre-update state is

$$
\nabla_{\mathbf{S}}\ell_t^{\mathrm{reg},(B)}(\mathbf{S}_{t-1})=\bar{\mathbf{C}}_t^{(B)}\mathbf{S}_{t-1}-\bar{\mathbf{N}}_t^{(B)}+\lambda_t\mathbf{S}_{t-1}.
$$

_Update Rule._ We apply a block-normalized gradient step:

$$
\mathbf{S}_t=\mathbf{S}_{t-1}-\eta_t\nabla_{\mathbf{S}}\ell_t^{\mathrm{reg},(B)}(\mathbf{S}_{t-1}). \tag{4.12}
$$

Substituting the gradient yields the affine update

$$
\mathbf{S}_t=\left(\mathbf{I}_{d_x}-\eta_t\left(\bar{\mathbf{C}}_t^{(B)}+\lambda_t\mathbf{I}_{d_x}\right)\right)\mathbf{S}_{t-1}+\eta_t\bar{\mathbf{N}}_t^{(B)}. \tag{4.13}
$$

Equivalently, collecting residuals at the pre-update state yields

$$
\mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\frac{\eta_t}{B_t}\sum_{j\in I_t}\mathbf{x}_j\left(\mathbf{v}_j-\mathbf{S}_{t-1}^\top\mathbf{x}_j\right)^\top. \tag{4.14}
$$

This is the direct mini-batch analogue of Eq. (3.3): all window residuals are evaluated at the pre-update state S_{t−1}, and the update averages their rank-one gradients.

For t ≥ 2, let X_t ∈ **R**<sup>dₓ×B_t</sup> stack the active-window write-features, so that C̄_t<sup>(B)</sup> = X_t X_t<sup>⊤</sup>/B_t. We normalize by the exact local smoothness scale of the windowed ridge objective rather than by its trace upper bound:

$$
\mu_t^{(B)}:=\lambda_{\max}\left(\bar{\mathbf{C}}_t^{(B)}\right)=\frac{\|\mathbf{X}_t\|_2^2}{B_t}=\frac{\lambda_{\max}(\mathbf{X}_t^\top\mathbf{X}_t)}{B_t},\qquad \eta_t=\frac{\beta_t}{\mu_t^{(B)}+\lambda_t+\varepsilon},\qquad \beta_t\in(0,2),\ \varepsilon>0.
$$

Then L_t<sup>(B)</sup> = μ_t<sup>(B)</sup> + λ_t, so whenever L_t<sup>(B)</sup> > 0 this normalization ensures η_t ∈ (0, 2/L_t<sup>(B)</sup>) for any β_t ∈ (0, 2), and Lemma 3.1 yields per-step descent for Eq. (4.14) before any positive-decay clamp. If L_t<sup>(B)</sup> = 0 (equivalently, C̄_t<sup>(B)</sup> = 0 and λ_t = 0), then N̄_t<sup>(B)</sup> = 0 as well and the update is a no-op. Crucially, because we optimize the window average, N̄_t<sup>(B)</sup> is an average and μ_t<sup>(B)</sup> is the spectral norm of an average covariance, so neither quantity grows linearly with the nominal window size B. If the write feature itself is RMS-normalized, then

$$
\mu_t^{(B)}\le\bar{E}_t^{(B)}:=\mathrm{tr}\left(\bar{\mathbf{C}}_t^{(B)}\right)\approx d_x,
$$

so the denominator remains O(dₓ) rather than O(Bdₓ); for a generic kernel map ϕ, the correct statement is simply that μ_t<sup>(B)</sup> tracks the realized windowed smoothness scale. Consequently, neither the injection η_t N̄_t<sup>(B)</sup> nor the decay fraction α_t := η_t λ_t is systematically amplified by increasing B. If the scale-coupled ridge parameterization of Section 4.1 is enabled, replace λ_t throughout this subsection by λ_t<sup>eff</sup> := λ̄_t μ_t<sup>(B)</sup>. In the current implementation, this smoothness statistic can be treated as a statistics-only multiplier when constructing λ_t<sup>eff</sup> (detached / stop-gradient through the multiplier), while the step-size denominator still uses the live μ_t<sup>(B)</sup>. Importantly, one need not materialize the dₓ × dₓ matrix C_t<sup>(B)</sup> to evaluate either the gradient or the step size: if we stack the window write-features into X_t ∈ **R**<sup>dₓ×B_t</sup>, then

$$
\bar{\mathbf{C}}_t^{(B)}\mathbf{S}_{t-1}=\frac{1}{B_t}\mathbf{X}_t\left(\mathbf{X}_t^\top\mathbf{S}_{t-1}\right),\qquad \mu_t^{(B)}=\frac{\lambda_{\max}(\mathbf{X}_t^\top\mathbf{X}_t)}{B_t}. \tag{4.15}
$$

Since B_t ≤ B is small, μ_t<sup>(B)</sup> can be computed exactly from the B_t × B_t Gram matrix or approximated with a few power iterations. For the implemented positive-decay recurrence, define

$$
\alpha_t^{\mathrm{raw}}:=\eta_t\lambda_t,\qquad \alpha_t:=\min(\alpha_t^{\mathrm{raw}},1-\varepsilon_\gamma),\qquad \gamma_t:=1-\alpha_t,\qquad c_0:=1,\qquad c_t:=\prod_{r=1}^{t}\gamma_r,\qquad \tilde{\mathbf{S}}_t:=\mathbf{S}_t/c_t.
$$

When α_t = α_t<sup>raw</sup>, this is exactly the ridge-gradient recurrence in Eq. (4.14). If the clamp activates, the implemented shrinkage path should instead be interpreted as using the effective coefficient

$$
\tilde{\lambda}_t:=\begin{cases}\alpha_t/\eta_t,&\eta_t>0,\\ 0,&\eta_t=0,\end{cases}
$$

while keeping the same residual injection gain η_t. Thus the descent claim above applies to the unclamped update; the clamped update is a positive-decay surrogate. With this convention, the implemented recurrence is equivalent to

$$
\tilde{\mathbf{S}}_t=\tilde{\mathbf{S}}_{t-1}+\frac{\widehat{\eta}_t}{B_t}\sum_{j\in I_t}\mathbf{x}_j\left(\frac{\mathbf{v}_j}{c_{t-1}}-\tilde{\mathbf{S}}_{t-1}^\top\mathbf{x}_j\right)^\top,\qquad \widehat{\eta}_t:=\eta_t/\gamma_t. \tag{4.16}
$$

Algorithm 3 realizes Eq. (4.16) chunk-locally via log-prefix decays; Appendix C.7 records the corresponding continuation and chunk-boundary details.

**Algorithm 3** Falcon-3 via ParallelFlow (Chunk-parallel Forward)

**Require:** Queries {q_t}_{t=1}<sup>T</sup>, keys {k_t}_{t=1}<sup>T</sup>, values {v_t}_{t=1}<sup>T</sup>, feature map ϕ (default identity), window size B, gains β_t ∈ (0, 2), ridge λ_t ≥ 0, stabilizer ε > 0, decay clamp ε_γ > 0, chunk size C (assume C | T), init S_0.

**Ensure:** Outputs O ∈ **R**<sup>T×dᵥ</sup> with row t equal to o_t<sup>⊤</sup> = ϕ(q_t)<sup>⊤</sup> S_t (read-after-write), final matrix state S_T, and boundary tail T_T := {(x_j, v_j)}_{j=max(2, T−B+2)}<sup>T</sup> for exact continuation across a later segment.

1. Write/query features: set x_1 ← 0, for t ≥ 2 set x_t ← ϕ(k_{t−1}), and for all t set q_t ← ϕ(q_t).
2. Window indices I_t ← {j | max(2, t − B + 1) ≤ j ≤ t}, window sizes B_t ← |I_t|, and B_t<sup>+</sup> ← max(1, B_t).
3. Window smoothness statistics: μ_1<sup>(B)</sup> ← 0 and for t ≥ 2 set μ_t<sup>(B)</sup> ← λ_max(G_t)/B_t, where G_t := X_t<sup>⊤</sup> X_t and X_t := [x_j]_{j∈I_t} ∈ **R**<sup>dₓ×B_t</sup>.
4. Step sizes: set η_1 ← 0 and for t ≥ 2 set η_t ← β_t/(μ_t<sup>(B)</sup> + λ_t + ε).
5. Clamp decays: α_t ← min(η_t λ_t, 1 − ε_γ), log γ_t ← log1p(−α_t), γ_t ← exp(log γ_t), and η̂_t ← η_t/γ_t.
6. Partition into M = T/C chunks [a_k, b_k] = [(k−1)C+1, kC].
7. ▷ Phase 1: Intra-chunk ParallelFlow solves (parallel over chunks)
8. **for** k = 1 **to** M **in parallel do**
9. a ← a_k, b ← b_k, p ← max(2, a − B + 1), J ← {p, . . . , b}.
10. Slice Q<sup>(k)</sup> ← (q_t<sup>⊤</sup>)_{t=a}<sup>b</sup> ∈ **R**<sup>C×dₓ</sup> and gather the write pairs {(x_j, v_j)}_{j∈J}.
11. Build zero-padded window stacks X_win<sup>(k)</sup> ∈ **R**<sup>dₓ×(CB)</sup> and V_win<sup>(k)</sup> ∈ **R**<sup>dᵥ×(CB)</sup>: the i-th block of B columns contains the pairs from I_{a+i−1} (in increasing j), padded with 0 to width B.
12. Local log-prefix decays (length-C scan): δ_0<sup>(k)</sup> ← 1, u_0 ← 0, and for i = 1:C set u_i ← u_{i−1} + log γ_{a+i−1}, δ_i<sup>(k)</sup> ← exp(u_i).
13. Rescale values blockwise: divide every column in block i of V_win<sup>(k)</sup> by the scalar δ_{i−1}<sup>(k)</sup>, yielding V̂_win<sup>(k)</sup>.
14. ▷ Flatten time×rank. Same-time rank components are uncoupled; only earlier time-blocks interact inside tensorInv.
15. Driver matrices: scale block i of X_win<sup>(k)</sup> by s_i := η̂_{a+i−1}/B_{a+i−1}<sup>+</sup> to obtain A<sup>(k)</sup> ∈ **R**<sup>dₓ×(CB)</sup>; set R<sup>(k)</sup> ← −X_win<sup>(k)</sup> and R̃<sup>(k)</sup> ← V̂_win<sup>(k)</sup>.
16. (W<sup>(k)</sup>, U<sup>(k)</sup>) ← tensorInv(A<sup>(k)</sup>, R<sup>(k)</sup>, R̃<sup>(k)</sup>) ▷ block-strict-causal solve on (time, rank) pairs
17. Optional scan form: M<sup>(k)</sup> ← δ_C<sup>(k)</sup> (I_{dₓ} + A<sup>(k)</sup> W<sup>(k)</sup>) and b<sup>(k)</sup> ← δ_C<sup>(k)</sup> A<sup>(k)</sup> U<sup>(k)</sup>.
18. Cache (Q<sup>(k)</sup>, A<sup>(k)</sup>, W<sup>(k)</sup>, U<sup>(k)</sup>, δ<sup>(k)</sup>) where δ<sup>(k)</sup> := (δ_1<sup>(k)</sup>, . . . , δ_C<sup>(k)</sup>).
19. **end for**
20. ▷ Phase 2: Inter-chunk boundary propagation (sequential; equivalently an associative scan over (M<sup>(k)</sup>, b<sup>(k)</sup>))
21. S_in<sup>(1)</sup> ← S_0.
22. **for** k = 1 **to** M **do**
23. Store S_in<sup>(k)</sup>.
24. Z<sup>(k)</sup> ← U<sup>(k)</sup> + W<sup>(k)</sup> S_in<sup>(k)</sup>.
25. Ŝ_out<sup>(k)</sup> ← S_in<sup>(k)</sup> + A<sup>(k)</sup> Z<sup>(k)</sup>. ▷ chunk exit in the local renormalized domain
26. S_in<sup>(k+1)</sup> ← δ_C<sup>(k)</sup> Ŝ_out<sup>(k)</sup>. ▷ restore original scale at the chunk boundary; equiv. S_in<sup>(k+1)</sup> = M<sup>(k)</sup> S_in<sup>(k)</sup> + b<sup>(k)</sup>
27. **end for**
28. S_T ← S_in<sup>(M+1)</sup>.
29. ▷ Phase 3: Materialize token outputs (parallel over chunks)
30. **for** k = 1 **to** M **in parallel do**
31. Z<sup>(k)</sup> ← U<sup>(k)</sup> + W<sup>(k)</sup> S_in<sup>(k)</sup>.
32. H<sup>(k)</sup> ← Q<sup>(k)</sup> S_in<sup>(k)</sup> ▷ C × dᵥ
33. P<sup>(k)</sup> ← Q<sup>(k)</sup> A<sup>(k)</sup> ▷ C × (CB)
34. Define the block-causal mask L<sup>(k)</sup> ∈ {0, 1}<sup>C×(CB)</sup> by L<sup>(k)</sup>_{i,(m−1)B+1:mB} = 𝕀[m ≤ i] 1_{1×B} (read-after-write).
35. Ô<sup>(k)</sup> ← H<sup>(k)</sup> + (P<sup>(k)</sup> ⊙ L<sup>(k)</sup>) Z<sup>(k)</sup>. ▷ local-renormalized outputs
36. Row-rescale: O_{i,:}<sup>(k)</sup> ← δ_i<sup>(k)</sup> Ô_{i,:}<sup>(k)</sup> for i = 1:C, and write into rows a_k:b_k of O.
37. **end for**
38. T_T ← {(x_j, v_j)}_{j=max(2, T−B+2)}<sup>T</sup>.
39. **return** (O, S_T, T_T).

_Boundary/scan details._ The offline overlap interpretation, exact continuation requirement, and explicit associative chunk map are given in Appendix C.7 and Appendix H.1.

### 4.5 Mini-batch Update Rule for Inner Product Loss (Falcon-3A)

We apply the same sliding-window principle to the inner-product objective, while keeping the same parameter semantics as in the rest of the family: β_t is the dimensionless gain, λ_t is the actual shrinkage coefficient used by the recurrence (after any optional scale coupling), and η_t is the resulting normalized step size.

For t ≥ 2, let B_t := |I_t| ≤ B (and skip the boundary update at t = 1). The windowed loss is

$$
\ell_t^{\mathrm{ip},(B)}(\mathbf{S}):=-\frac{1}{B_t}\sum_{j\in I_t}\langle\mathbf{S}^\top\mathbf{x}_j,\mathbf{v}_j\rangle+\frac{\lambda_t}{2}\|\mathbf{S}\|_F^2. \tag{4.17}
$$

Define the window-averaged cross-covariance and write energy

$$
\bar{\mathbf{N}}_t^{(B)}:=\frac{1}{B_t}\sum_{j\in I_t}\mathbf{x}_j\mathbf{v}_j^\top,\qquad \bar{E}_t^{(B)}:=\frac{1}{B_t}\sum_{j\in I_t}\|\mathbf{x}_j\|_2^2.
$$

Then the gradient evaluated at the pre-update state is

$$
\nabla_{\mathbf{S}}\ell_t^{\mathrm{ip},(B)}(\mathbf{S}_{t-1})=-\bar{\mathbf{N}}_t^{(B)}+\lambda_t\mathbf{S}_{t-1}.
$$

Unlike Falcon-3, whose regression step size uses the local smoothness μ_t<sup>(B)</sup>, the inner-product windowed rule uses the window-energy statistic as a practical write-gain normalizer. Let E_t<sup>(B)</sup> := Ē_t<sup>(B)</sup>, and if the scale-coupled parameterization is active set λ_t := λ̄_t E_t<sup>(B)</sup> before computing the step size:

$$
\eta_t=\frac{\beta_t}{E_t^{(B)}+\lambda_t+\varepsilon},\qquad \beta_t\in(0,2),\ \varepsilon>0, \tag{4.18}
$$

with the boundary convention η_1 := 0. Applying one gradient step gives

$$
\mathbf{S}_t=(1-\eta_t\lambda_t)\mathbf{S}_{t-1}+\eta_t\bar{\mathbf{N}}_t^{(B)}. \tag{4.19}
$$

When λ_t > 0, the objective is λ_t-smooth, so Eq. (4.18) implies η_t < 2/λ_t for any β_t ∈ (0, 2), and Lemma 3.1 yields per-step descent in ℓ_t<sup>ip,(B)</sup> for the unclamped update. If the positive-decay clamp below activates, the implemented shrinkage should again be interpreted as using the effective ridge coefficient λ̃_t := α_t/η_t when η_t > 0 (and 0 when η_t = 0), rather than as an exact gradient step for the original λ_t. When λ_t = 0, the objective is linear and unbounded below, so the same normalization should be interpreted as a magnitude stabilizer for the additive write rather than as a bounded-objective guarantee.

For log-space unrolling, we introduce only the derived quantities

$$
\alpha_t^{\mathrm{raw}}:=\eta_t\lambda_t,\qquad \alpha_t:=\min(\alpha_t^{\mathrm{raw}},1-\varepsilon_\gamma),\qquad \gamma_t:=1-\alpha_t\in[\varepsilon_\gamma,1], \tag{4.20}
$$

with α_1 := 0 and γ_1 := 1. Thus, α_t and γ_t are implementation variables derived from the same (β_t, λ_t, η_t) parameterization used elsewhere; they are not separate learned controls.

Because we optimize the window average, neither the typical scale of N̄_t<sup>(B)</sup> nor the decay fraction α_t = η_t λ_t grows systematically with the nominal window size B. We again set η_t := 0 when the denominator in Eq. (4.18) vanishes (in practice, we take ε > 0). Appendix C.7 records the stationary calculation and the exact boundary-state requirements. For B = 1 and t ≥ 2, Eq. (4.19) reduces to the scalar non-sliding inner-product update, i.e. Falcon-1A; in the additive ablation λ_t ≡ 0, the write is purely additive. The per-column non-sliding analogue is Falcon-2A in Eq. (4.7).

### 4.6 Parallel (Attention) Form of Mini-batch Inner Product Update

**Algorithm 4** Chunk-parallel masked attention for Falcon-3A (Forward)

**Require:** Query features Q ∈ **R**<sup>L×dₓ</sup> (row t is ϕ(q_t)<sup>⊤</sup>), write features X ∈ **R**<sup>L×dₓ</sup> (row t is x_t<sup>⊤</sup> = ϕ(k_{t−1})<sup>⊤</sup>), values V ∈ **R**<sup>L×dᵥ</sup> (row t is v_t<sup>⊤</sup>), gains β ∈ (0, 2)<sup>L</sup>, actual ridge coefficients λ ∈ **R**<sup>L</sup>_{≥0}, stabilizer ε > 0, window size B, chunk size C (assume C | L), decay floor ε_γ > 0, initial state S_init ∈ **R**<sup>dₓ×dᵥ</sup>.

**Ensure:** Outputs O ∈ **R**<sup>L×dᵥ</sup> where row t is o_t<sup>⊤</sup> = ϕ(q_t)<sup>⊤</sup> S_t under η_1 = 0, γ_1 = 1, N̄_1<sup>(B)</sup> = 0, Ē_1<sup>(B)</sup> = 0, and for t ≥ 2, S_t = γ_t S_{t−1} + η_t N̄_t<sup>(B)</sup> with N̄_t<sup>(B)</sup> = (1/B_t)∑*{j∈I_t} x_j v_j<sup>⊤</sup> and Ē_t<sup>(B)</sup> = (1/B_t)∑*{j∈I_t} ‖x_j‖<sub>2</sub><sup>2</sup>, η_t = β_t/(Ē_t<sup>(B)</sup> + λ_t + ε), and γ_t := 1 − α_t with α_t := min(η_t λ_t, 1 − ε_γ).

1. Set I_1 ← ∅, B_1 ← 0. For t ≥ 2, define I_t = {j | max(2, t − B + 1) ≤ j ≤ t} and set B_t ← |I_t|.
2. When forming window weights, use B_t<sup>+</sup> ← max(1, B_t) so that 𝕀[j ∈ I_t]/B_t<sup>+</sup> is always well-defined.
3. Set Ē_1<sup>(B)</sup> ← 0, and for t ≥ 2 compute Ē_t<sup>(B)</sup> ← (1/B_t)∑_{j∈I_t} ‖x_j‖<sub>2</sub><sup>2</sup>.
4. If the scale-coupled ridge parameterization is active, set λ_1 ← 0 and for t ≥ 2 set λ_t ← λ̄_t Ē_t<sup>(B)</sup>; otherwise treat the provided λ_t as the actual coefficients.
5. Set η_1 ← 0. For t ≥ 2, compute η_t ← β_t/(Ē_t<sup>(B)</sup> + λ_t + ε).
6. Set α_1 ← 0, γ_1 ← 1, and log γ_1 ← 0. For t ≥ 2, compute α_t ← min(η_t λ_t, 1 − ε_γ), log γ_t ← log1p(−α_t), and γ_t ← exp(log γ_t).
7. Partition into M = L/C chunks with indices [a_k, b_k] = [(k−1)C+1, kC].
8. Initialize output buffer O ← 0_{L×dᵥ}.
9. ▷ Phase 1: Intra-chunk precomputation (parallel)
10. **for** k = 1 **to** M **in parallel do**
11. a ← a_k, b ← b_k, p ← max(2, a − B + 1), and let J := {p, p+1, . . . , b} (overlap length |J| ≤ C + B − 1).
12. Slice Q<sup>(k)</sup> ← Q_{a:b}, X_ext<sup>(k)</sup> ← X_J, V_ext<sup>(k)</sup> ← V_J, η<sup>(k)</sup> ← η_{a:b}, and log γ<sup>(k)</sup> ← (log γ)_{a:b}.
13. Compute log-prefix decays inside the chunk: u_0 ← 0 and u_i ← u_{i−1} + log γ_i<sup>(k)</sup> for i = 1, . . . , C (scan); set δ_i ← exp(u_i) and g<sup>(k)</sup> ← δ_C.
14. Build the causal decay matrix D<sup>(k)</sup> ∈ **R**<sup>C×C</sup> with D_{i,s}<sup>(k)</sup> = 𝕀[s ≤ i] exp(u_i − u_s).
15. Build the B-banded window operator A<sup>(k)</sup> ∈ **R**<sup>C×|J|</sup> (columns indexed by j ∈ J): A_{s,j}<sup>(k)</sup> = 𝕀[j ∈ I_{a+s−1}]/B_{a+s−1}<sup>+</sup>.
16. Local mask M<sup>(k)</sup> ← D<sup>(k)</sup> Diag(η<sup>(k)</sup>) A<sup>(k)</sup> ∈ **R**<sup>C×|J|</sup>.
17. Intra-chunk output O_intra<sup>(k)</sup> ← ((Q<sup>(k)</sup> X_ext<sup>(k)</sup><sup>⊤</sup>) ⊙ M<sup>(k)</sup>) V_ext<sup>(k)</sup>.
18. Chunk bias for boundary propagation: m_end<sup>(k)</sup> ← M_{C,:}<sup>(k)</sup> and B<sup>(k)</sup> ← X_ext<sup>(k)</sup><sup>⊤</sup> (Diag(m_end<sup>(k)</sup>) V_ext<sup>(k)</sup>).
19. Cache g<sup>(k)</sup>, B<sup>(k)</sup>, δ<sup>(k)</sup> := (δ_1, . . . , δ_C), and O_intra<sup>(k)</sup>.
20. **end for**
21. ▷ Phase 2: Inter-chunk recurrence (sequential over chunks or scan)
22. S_in<sup>(1)</sup> ← S_init
23. **for** k = 1 **to** M **do**
24. Store S_in<sup>(k)</sup> ▷ Needed by Phase 3 to materialize the decayed-history term
25. S_out<sup>(k)</sup> ← g<sup>(k)</sup> S_in<sup>(k)</sup> + B<sup>(k)</sup>
26. S_in<sup>(k+1)</sup> ← S_out<sup>(k)</sup>
27. **end for**
28. ▷ Phase 3: Materialize outputs (parallel)
29. **for** k = 1 **to** M **in parallel do**
30. H<sup>(k)</sup> ← Q<sup>(k)</sup> S_in<sup>(k)</sup> ▷ C × dᵥ
31. O_hist<sup>(k)</sup> ← Diag(δ<sup>(k)</sup>) H<sup>(k)</sup>
32. O<sup>(k)</sup> ← O_hist<sup>(k)</sup> + O_intra<sup>(k)</sup>
33. Write O_{a_k:b_k} ← O<sup>(k)</sup>.
34. **end for**
35. **return** O (concatenate {O<sup>(k)</sup>}_{k=1}<sup>M</sup>).

We show that the recurrent sliding-window update in Section 4.5 can be written as the sum of (i) a decayed-history term from the incoming boundary state and (ii) an (unnormalized) dot-product attention matrix with a structured causal mask. This view enables GPU-parallel training and matches the usual unrolling of gated linear recurrences into masked attention [9, 12, 28, 33, 39].

For the unclamped exposition, let λ_s denote the actual shrinkage coefficient after any optional scale coupling, and define

$$
\eta_s:=\frac{\beta_s}{\bar{E}_s^{(B)}+\lambda_s+\varepsilon},\qquad \gamma_s:=1-\eta_s\lambda_s,\qquad \delta_t:=\prod_{r=1}^{t}\gamma_r.
$$

Then the recurrence S_s = γ_s S_{s−1} + η_s N̄_s<sup>(B)</sup> unrolls to

$$
\mathbf{S}_t=\delta_t\mathbf{S}_0+\sum_{j=2}^{t}M_{t,j}\mathbf{x}_j\mathbf{v}_j^\top,
$$

where, under the boundary convention x_1 := 0 and η_1 = 0,

$$
M_{t,j}:=\sum_{s=j}^{\min(t,j+B-1)}\frac{\eta_s}{B_s}\prod_{r=s+1}^{t}\gamma_r,\qquad 2\le j\le t,
$$

and M_{t,j} := 0 otherwise. Hence, the read-after-write output is

$$
\mathbf{o}_t=\delta_t\mathbf{S}_0^\top\phi(q_t)+\sum_{j=2}^{t}M_{t,j}\langle\phi(q_t),\mathbf{x}_j\rangle\mathbf{v}_j.
$$

Equivalently, stacking query features Q ∈ **R**<sup>L×dₓ</sup>, write features X ∈ **R**<sup>L×dₓ</sup>, values V ∈ **R**<sup>L×dᵥ</sup>, and mask M ∈ **R**<sup>L×L</sup> with entries M_{t,j} = M_{t,j}, we obtain

$$
\mathbf{O}=\mathrm{Diag}(\boldsymbol{\delta})\,\mathbf{Q}\mathbf{S}_0+(\mathbf{Q}\mathbf{X}^\top\odot\mathbf{M})\mathbf{V},\qquad \boldsymbol{\delta}:=(\delta_1,\ldots,\delta_L)^\top.
$$

For the fresh-sequence default S_0 = 0, only the masked-attention term remains. Appendix D.1 gives the full derivation, the stationary special case, and the chunk-local log-space evaluation used by Algorithm 4.

_Backward pass._ The numerically stable backward pass is given in Appendix D.2; it differentiates through the structured mask, chunk-local log-decay renormalization, and normalized step-size computation.

_Relation to prior internal-objective views._ A brief comparison to test-time training and Titans- and ATLAS-style internal memory objectives is moved to Appendix C.4.

## 5 Experiments

Our empirical evaluation emphasizes the scalar and sliding inner-product variants, Falcon-1A and Falcon-3A, and includes Falcon-1.3 as a representative regression ablation. The 124M–130M-parameter language models are trained on FineWeb-Edu [25] with a matched 50B-token budget and evaluated by held-out perplexity and downstream task accuracy. We also use variable-length multi-digit addition as a controlled diagnostic for causal storage and length extrapolation. The per-column rules Falcon-2 and Falcon-2A, as well as the sliding regression rule Falcon-3, are defined but not separately benchmarked in the main tables. Unless stated otherwise, fast-weight models use the scaled formulation of Section 4.1 and the next-latent boundary convention x_1 := 0. QK-RMSNorm and QK-ℓ<sub>2</sub> denote the query/key normalization used inside the fast-weight block. In model names, ctxβ, ctxη, and ctxλ abbreviate context-conditioned β, η, and λ, respectively.

### 5.1 Language modeling experiments

We train the 124M–130M-parameter models for 100,000 optimization steps with sequence length 1,024 and global batch size 480, for a total budget of approximately 49.2B tokens. The Transformer baseline uses a LLaMA-style architecture with RoPE and SwiGLU. Recurrent baselines include RetNet/LightningAttn, Mamba-2, DeltaNet, and Gated DeltaNet. Table 1 reports small-model perplexity; Tables 2 and ?? report small- and medium-model downstream accuracy, respectively. The tables include scalar Falcon-1A variants, Falcon-3A.3 where available, and the regression ablation Falcon-1.3. Unless explicitly ablated, fast-weight models use QK-RMSNorm and lightweight short convolutions on the attention projections. Full optimization and implementation details are deferred to Appendix B. We report teacher-forced perplexity and zero-shot / one-shot downstream accuracy.

On FineWeb-Edu validation perplexity (Table 1), Falcon-1.3 is strongest overall at 17.10; Gated DeltaNet is the strongest baseline at 17.32, and Falcon-1A.3 is the best evaluated inner-product variant at 17.40. On the 124M–130M downstream evaluation (Table 2), Falcon-1A.2 has the best zero-shot average among the listed models (49.30), while Falcon-1.3 has the best recurrent one-shot average (49.54). Within the small scalar inner-product ablation, QK-RMSNorm improves FineWeb-Edu perplexity relative to QK-ℓ<sub>2</sub> normalization, and context-conditioned η improves the small-model zero- and one-shot averages over the corresponding context-conditioned β variant. The empirical takeaway is therefore not a uniform win, but that the proposed aligned, normalized updates preserve competitive language-model quality while providing the controlled arithmetic gains reported below.

**Table 1** Comparison of models with 124M-130M parameters trained for a 50B-token budget on FineWeb-Edu. Lower is better. Boldface marks the best recurrent model in each column.

Perplexity ↓

| Model                                                     | Wiki.     | LMB.      | FineEdu.  |
| --------------------------------------------------------- | --------- | --------- | --------- |
| **124M-130M parameters**                                  |           |           |           |
| (124M) Transformer (w. RoPE)                              | 33.25     | 47.43     | 17.38     |
| (130M) RetNet/LightningAttn                               | 36.86     | 65.16     | 18.79     |
| (130M) Mamba-2                                            | 34.53     | 48.74     | 17.70     |
| (130M) DeltaNet                                           | 34.19     | 52.84     | 17.84     |
| (130M) Gated DeltaNet                                     | **30.99** | **46.70** | 17.32     |
| _Ours_                                                    |           |           |           |
| (130M) **Falcon-1A.1 (QK-ℓ<sub>2</sub>-norm, ctxβ-ctxλ)** | 34.41     | 47.93     | 17.70     |
| (130M) **Falcon-1A.2 (QK-ℓ<sub>2</sub>-norm, ctxη-ctxλ)** | 34.20     | 51.01     | 17.70     |
| (130M) **Falcon-1A.3 (QK-RMSNorm, ctxη-ctxλ)**            | 34.02     | 49.84     | 17.40     |
| (130M) **Falcon-1.3 (QK-RMSNorm, ctxη-ctxλ)**             | 33.00     | 48.70     | **17.10** |

### 5.2 Variable-length arithmetic addition tasks

We use variable-length multi-digit addition as a controlled stress test for causal storage and extrapolation, following Kaiser and Sutskever [17]. Each sample presents an n-digit prompt

$$
s_{\mathrm{in}}:=\texttt{"}\,\mathrm{digits}_n(a)\texttt{+}\mathrm{digits}_n(b)\texttt{="},
$$

and asks the model to generate the reversed (n+1)-digit sum

$$
s_{\mathrm{out}}:=\texttt{"}\,\mathrm{rev}\,\mathrm{digits}_{n+1}(a+b)\texttt{"},
$$

so that the least significant digit is produced first. We train on widths sampled uniformly from {1, . . . , 32} and optimize masked next-token log-likelihood on the target suffix only.

**Table 2** Evaluation results on downstream tasks. Small models’ zero-shot and one-shot accuracy. Accuracies use `acc`; tasks marked with * use `acc_n` as in `lm-evaluation-harness`. Avg. is the unweighted average across the 8 tasks. Boldface marks the best recurrent model in each column.

Accuracy ↑

| Model                                                     | PIQA      | Hella.*   | Wino.     | ARC-e     | ARC-c*    | OBQA*     | Social IQA | SciQ      | Avg.      |
| --------------------------------------------------------- | --------- | --------- | --------- | --------- | --------- | --------- | ---------- | --------- | --------- |
| **Zero-shot (0-shot)**                                    |           |           |           |           |           |           |            |           |           |
| **124M-130M parameters**                                  |           |           |           |           |           |           |            |           |           |
| (124M) Transformer (w. RoPE)                              | 65.67     | 37.54     | 51.70     | 52.36     | 27.65     | 31.60     | 38.84      | 79.90     | 48.16     |
| (130M) RetNet/LightningAttn                               | 64.91     | 35.36     | 49.64     | 57.62     | 26.28     | 32.20     | 37.97      | 80.40     | 48.05     |
| (130M) Mamba-2                                            | 66.32     | 36.89     | 50.75     | 58.16     | 26.62     | 32.60     | 38.38      | 80.70     | 48.80     |
| (130M) DeltaNet                                           | 66.38     | 37.15     | **52.33** | 57.37     | 26.79     | **34.00** | 39.00      | 78.00     | 48.88     |
| (130M) Gated DeltaNet                                     | 65.51     | 37.75     | 49.72     | 58.88     | **27.90** | 31.60     | 38.28      | 80.60     | 48.78     |
| _Ours_                                                    |           |           |           |           |           |           |            |           |           |
| (130M) **Falcon-1A.1 (QK-ℓ<sub>2</sub>-norm, ctxβ-ctxλ)** | 66.05     | 37.27     | 50.67     | 57.62     | 27.65     | 31.60     | 38.95      | 81.10     | 48.86     |
| (130M) **Falcon-1A.2 (QK-ℓ<sub>2</sub>-norm, ctxη-ctxλ)** | **67.03** | 37.29     | **52.33** | 57.37     | 25.94     | 33.20     | 38.84      | **82.40** | **49.30** |
| (130M) **Falcon-1A.3 (QK-RMSNorm, ctxη-ctxλ)**            | 66.10     | 37.55     | 50.12     | **59.01** | 26.79     | 32.00     | 37.82      | 82.20     | 48.95     |
| (130M) **Falcon-3A.3 (QK-RMSNorm, ctxη-ctxλ)**            | 65.34     | 37.30     | 50.99     | 57.37     | 26.37     | 33.60     | **39.41**  | 81.60     | 49.00     |
| (130M) **Falcon-1.3 (QK-RMSNorm, ctxη-ctxλ)**             | 65.83     | **38.38** | 52.25     | 58.96     | 26.62     | 31.40     | 38.69      | 81.30     | 49.18     |
| **One-shot (1-shot)**                                     |           |           |           |           |           |           |            |           |           |
| (124M) Transformer (w. RoPE)                              | 66.43     | 37.55     | 50.28     | 59.64     | 29.01     | 30.00     | 39.82      | 84.60     | 49.67     |
| (130M) RetNet/LightningAttn                               | 65.13     | 35.19     | 49.64     | 56.78     | 25.85     | 28.80     | 36.44      | 81.50     | 47.42     |
| (130M) Mamba-2                                            | 66.70     | 36.61     | 51.07     | 58.63     | 26.96     | **32.40** | 37.97      | 82.90     | 49.16     |
| (130M) DeltaNet                                           | 66.27     | 36.67     | 50.36     | 57.70     | 27.39     | 32.00     | 37.72      | 79.90     | 48.50     |
| (130M) Gated DeltaNet                                     | 65.40     | 37.81     | 51.30     | 58.29     | 26.88     | 30.00     | 37.26      | 81.60     | 48.57     |
| _Ours_                                                    |           |           |           |           |           |           |            |           |           |
| (130M) **Falcon-1A.1 (QK-ℓ<sub>2</sub>-norm, ctxβ-ctxλ)** | **66.81** | 37.41     | 50.75     | 57.53     | 27.99     | **32.40** | 37.92      | 81.80     | 49.08     |
| (130M) **Falcon-1A.2 (QK-ℓ<sub>2</sub>-norm, ctxη-ctxλ)** | 66.38     | 36.97     | **52.96** | 57.32     | 27.82     | 31.40     | 37.56      | 83.20     | 49.20     |
| (130M) **Falcon-1A.3 (QK-RMSNorm, ctxη-ctxλ)**            | 65.78     | 37.22     | 49.72     | 58.88     | 27.73     | 31.40     | 37.97      | 82.40     | 48.89     |
| (130M) **Falcon-3A.3 (QK-RMSNorm, ctxη-ctxλ)**            | 65.72     | 36.47     | 51.78     | 58.29     | 26.54     | 32.00     | **38.23**  | 83.20     | 49.03     |
| (130M) **Falcon-1.3 (QK-RMSNorm, ctxη-ctxλ)**             | 65.67     | **38.09** | 52.80     | **59.55** | **29.01** | 30.40     | 37.46      | **83.40** | **49.54** |

Table 3 reports in-distribution validation accuracy and out-of-distribution teacher-forced target-suffix accuracy averaged over 33–48 digits. Falcon-3A.3 achieves the best extrapolation performance, with 87.2 mean accuracy, followed by Falcon-1A.3 at 85.9. Both outperform the baselines reported here, including RetNet/LightningAttn and the Transformer. We view this experiment as supporting evidence rather than the paper’s primary result: it isolates the memory-writing behavior of the recurrent state and shows that the proposed shifted, normalized updates extrapolate well when storage and carry propagation dominate.

**Table 3** Teacher-forced length generalization on variable-digit addition. Higher is better.

| Model                                              | Best step | Val. acc. | Mean acc. | Acc@d33/d48 |
| -------------------------------------------------- | --------- | --------- | --------- | ----------- |
| Transformer (w. RoPE)                              | 2000      | 100.0     | 65.8      | 97.0/49.0   |
| RetNet/LightningAttn                               | 2000      | 99.7      | 82.9      | 99.0/63.0   |
| Mamba-2                                            | 2000      | 100.0     | 75.2      | 100.0/51.0  |
| _Ours_                                             |           |           |           |             |
| **Falcon-1A.1 (QK-ℓ<sub>2</sub>-norm, ctxβ-ctxλ)** | 1900      | 100.0     | 80.6      | 100.0/59.0  |
| **Falcon-1A.2 (QK-ℓ<sub>2</sub>-norm, ctxη-ctxλ)** | 2000      | 100.0     | 85.2      | 100.0/63.0  |
| **Falcon-1A.3 (QK-RMSNorm, ctxη-ctxλ)**            | 1900      | 99.8      | 85.9      | 100.0/69.0  |
| **Falcon-3A.3 (QK-RMSNorm, ctxη-ctxλ)**            | 2000      | 99.9      | **87.2**  | 100.0/69.0  |
| **Falcon-1.3 (QK-RMSNorm, ctxη-ctxλ)**             | 2000      | 100.0     | 68.8      | 100.0/48.0  |

## 6 Related Work

_Efficient sequence models._ Standard Transformers [35] incur quadratic O(N<sup>2</sup>) compute and memory costs due to the materialization of the attention matrix. To address this, Linear Attention [20] reorders the matrix multiplication via kernel feature maps, effectively treating the context as a recurrent accumulation of outer products. Other subquadratic attention replacements include random-feature approximations to softmax attention, such as Performer [7], long-convolution operators such as Hyena [27], and retention-style recurrent attention [33] or RNN–Transformer hybrids [26]. Parallel development in Structured State Space Models (SSMs), such as S4 [13] and Mamba [12], utilized discretized continuous-time dynamics to achieve similar linear scaling. Recently, Mamba-2 [9] unified these paradigms under Structured State Space Duality (SSD), proving that selective SSMs are algorithmically dual to linear attention with semi-separable masks. While Mamba-2 and related SSD-style models focus on hardware utilization (via chunk-parallel scans) and expressive discretizations, they largely retain additive or gated accumulation as the state write rule. In contrast, our work re-examines the objective that induces the state update. We derive autoregressively aligned, NLMS-stabilized regression updates and sliding-window variants that remain compatible with SSD-style chunk-parallel training.

_Fast Weights and Delta Networks._ Fast-weight models [31] maintain a high-capacity short-term memory matrix updated by the input stream. In Linear Transformers Are Secretly Fast Weight Programmers, Schlag et al. [30] introduced the Delta Network, whose state update is a gradient step on a value-reconstruction error rather than a purely Hebbian write. Yang et al. [40] extended this mechanism with Mamba-style gating. Building on that optimization view, our work focuses on autoregressive feature/target alignment, objective-matched normalization, per-column and sliding-window variants, and exact chunk-parallel implementations.

_Adaptive Filtering and Online Regression._ The delta-rule updates used in fast-weight models are closely related to classical adaptive filtering, where the LMS delta rule and its normalized variant (NLMS) are standard algorithms for scale-robust online regression, and second-order methods such as recursive least squares (RLS) provide exact online ridge updates at higher cost [29]. Our NLMS-based regression family can be viewed as importing these stability and normalization principles into fast weight attention under strict causality, while remaining compatible with modern parallel implementations of linear recurrences [8, 9, 41].

_In-Context Learning as Implicit Optimization._ Recent work interprets in-context learning and test-time adaptation as implicit optimization in feature space [1, 6, 32, 36, 38]. MesaNet [37] makes this viewpoint explicit by solving least-squares problems inside the forward pass, while Titans and ATLAS optimize internal memory objectives over the stream [3, 4]. Our setting is stricter: the adapted object is a fixed-size fast-memory state, updated online under causal next-latent alignment. This yields normalized first-order and sliding-window rules that remain compatible with chunk-parallel training.

## 7 Conclusion

We recast recurrent sequence modeling as online continual learning with an explicit fast-memory objective. Under read-after-write semantics, the prefix-aligned causal training pair is ϕ(k_{t−1}) → v_t, yielding a unified family of normalized fast-weight updates: Falcon-1/Falcon-2/Falcon-3 for regression and Falcon-1A/Falcon-2A/Falcon-3A for inner-product writes. The number denotes scalar, per-column, and sliding-window dynamics, respectively, while the suffix “A” denotes the inner-product objective. This viewpoint separates temporal alignment, plasticity, forgetting, and bounded rehearsal while remaining compatible with chunk-parallel training. In the current empirical study, representative scalar regression and scalar/sliding inner-product variants remain competitive in language modeling, and the best inner-product variants improve arithmetic length extrapolation.

## References

1. Kwangjun Ahn, Xiang Cheng, Hadi Daneshmand, and Suvrit Sra. Transformers learn to implement preconditioned gradient descent for in-context learning. Advances in Neural Information Processing Systems, 36:45614–45650, 2023.
2. Jimmy Ba, Geoffrey E Hinton, Volodymyr Mnih, Joel Z Leibo, and Catalin Ionescu. Using fast weights to attend to the recent past. Advances in neural information processing systems, 29, 2016.
3. Ali Behrouz, Peilin Zhong, and Vahab Mirrokni. Titans: Learning to memorize at test time. arXiv preprint arXiv:2501.00663, 2024.
4. Ali Behrouz, Zeman Li, Praneeth Kacham, Majid Daliri, Yuan Deng, Peilin Zhong, Meisam Razaviyayn, and Vahab Mirrokni. Atlas: Learning to optimally memorize the context at test time. arXiv preprint arXiv:2505.23735, 2025.
5. Christian Bischof and Charles Van Loan. The wy representation for products of householder matrices. SIAM Journal on Scientific and Statistical Computing, 8(1):s2–s13, 1987.
6. Xiang Cheng, Yuxin Chen, and Suvrit Sra. Transformers implement functional gradient descent to learn non-linear functions in context. arXiv preprint arXiv:2312.06528, 2023.
7. Krzysztof Choromanski, Valerii Likhosherstov, David Dohan, Xingyou Song, Andreea Gane, Tamas Sarlos, Peter Hawkins, Jared Davis, Afroz Mohiuddin, Lukasz Kaiser, et al. Rethinking attention with performers. arXiv preprint arXiv:2009.14794, 2020.
8. Nicola Muca Cirone and Cristopher Salvi. Parallelflow: Parallelizing linear transformers via flow discretization. arXiv preprint arXiv:2504.00492, 2025.
9. Tri Dao and Albert Gu. Transformers are ssms: Generalized models and efficient algorithms through structured state space duality. arXiv preprint arXiv:2405.21060, 2024.
10. Daniel Y Fu, Tri Dao, Khaled K Saab, Armin W Thomas, Atri Rudra, and Christopher Ré. Hungry hungry hippos: Towards language modeling with state space models. arXiv preprint arXiv:2212.14052, 2022.
11. Riccardo Grazzi, Julien Siems, Arber Zela, Jörg KH Franke, Frank Hutter, and Massimiliano Pontil. Unlocking state-tracking in linear rnns through negative eigenvalues. arXiv preprint arXiv:2411.12537, 2024.
12. Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. arXiv preprint arXiv:2312.00752, 2023.
13. Albert Gu, Karan Goel, and Christopher Ré. Efficiently modeling long sequences with structured state spaces. arXiv preprint arXiv:2111.00396, 2021.
14. Geoffrey E Hinton and David C Plaut. Using fast weights to deblur old memories. In Proceedings of the ninth annual conference of the Cognitive Science Society, pages 177–186, 1987.
15. BL Ho and Rudolf E Kálmán. Effective construction of linear state-variable models from input/output functions: Die konstruktion von linearen modeilen in der darstellung durch zustandsvariable aus den beziehungen für ein-und ausgangsgrößen. at-Automatisierungstechnik, 14(1-12):545–548, 1966.
16. Jiaxi Hu, Yongqi Pan, Jusen Du, Disen Lan, Xiaqiang Tang, Qingsong Wen, Yuxuan Liang, and Weigao Sun. Comba: Improving bilinear rnns with closed-loop control. arXiv preprint arXiv:2506.02475, 2025.
17. Łukasz Kaiser and Ilya Sutskever. Neural gpus learn algorithms. arXiv preprint arXiv:1511.08228, 2015.
18. Rudolph E Kalman and Richard S Bucy. New results in linear filtering and prediction theory, 1961.
19. Rudolph Emil Kalman. A new approach to linear filtering and prediction problems, 1960.
20. Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are rnns: Fast autoregressive transformers with linear attention. In International conference on machine learning, pages 5156–5165. PMLR, 2020.
21. Sun-Yuan Kung. A new identification and model reduction algorithm via singular value decomposition. In Proc. 12th asilomar conf. on circuits, systems and computer, pages 705–714, 1978.
22. Sun-Yuan Kung and D Lin. A state-space formulation for optimal hankel-norm approximations. IEEE Transactions on Automatic Control, 26(4):942–946, 1981.
23. Bo Liu, Rui Wang, Lemeng Wu, Yihao Feng, Peter Stone, and Qiang Liu. Longhorn: State space models are amortized online learners. arXiv preprint arXiv:2407.14207, 2024.
24. Zicheng Liu, Siyuan Li, Li Wang, Zedong Wang, Yunfan Liu, and Stan Z Li. Short-long convolutions help hardware-efficient linear attention to focus on long sequences. arXiv preprint arXiv:2406.08128, 2024.
25. Guilherme Penedo, Hynek Kydlíček, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, Thomas Wolf, et al. The fineweb datasets: Decanting the web for the finest text data at scale. Advances in Neural Information Processing Systems, 37:30811–30849, 2024.
26. Bo Peng, Eric Alcaide, Quentin Anthony, Alon Albalak, Samuel Arcadinho, Stella Biderman, Huanqi Cao, Xin Cheng, Michael Chung, Matteo Grella, et al. Rwkv: Reinventing rnns for the transformer era. arXiv preprint arXiv:2305.13048, 2023.
27. Michael Poli, Stefano Massaroli, Eric Nguyen, Daniel Y Fu, Tri Dao, Stephen Baccus, Yoshua Bengio, Stefano Ermon, and Christopher Ré. Hyena hierarchy: Towards larger convolutional language models. In International Conference on Machine Learning, pages 28043–28078. PMLR, 2023.
28. Zhen Qin, Weigao Sun, Dong Li, Xuyang Shen, Weixuan Sun, and Yiran Zhong. Lightning attention-2: A free lunch for handling unlimited sequence lengths in large language models. arXiv preprint arXiv:2401.04658, 2024.
29. Ali H Sayed. Adaptive filters. John Wiley & Sons, 2011.
30. Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. Linear transformers are secretly fast weight programmers. In International conference on machine learning, pages 9355–9366. PMLR, 2021.
31. Jürgen Schmidhuber. Learning to control fast-weight memories: An alternative to dynamic recurrent networks. Neural Computation, 4(1):131–139, 1992.
32. Yu Sun, Xinhao Li, Karan Dalal, Jiarui Xu, Arjun Vikram, Genghan Zhang, Yann Dubois, Xinlei Chen, Xiaolong Wang, Sanmi Koyejo, et al. Learning to (learn at test time): Rnns with expressive hidden states. arXiv preprint arXiv:2407.04620, 2024.
33. Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, and Furu Wei. Retentive network: A successor to transformer for large language models. arXiv preprint arXiv:2307.08621, 2023.
34. Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, et al. Kimi linear: An expressive, efficient attention architecture. arXiv preprint arXiv:2510.26692, 2025.
35. Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural information processing systems, 30, 2017.
36. Johannes Von Oswald, Eyvind Niklasson, Ettore Randazzo, João Sacramento, Alexander Mordvintsev, Andrey Zhmoginov, and Max Vladymyrov. Transformers learn in-context by gradient descent. In International Conference on Machine Learning, pages 35151–35174. PMLR, 2023.
37. Johannes von Oswald, Nino Scherrer, Seijin Kobayashi, Luca Versari, Songlin Yang, Maximilian Schlegel, Kaitlin Maile, Yanick Schimpf, Oliver Sieberling, Alexander Meulemans, et al. Mesanet: Sequence modeling by locally optimal test-time training. arXiv preprint arXiv:2506.05233, 2025.
38. Ke Alexander Wang, Jiaxin Shi, and Emily B Fox. Test-time regression: a unifying framework for designing sequence models with associative memory. arXiv preprint arXiv:2501.12352, 2025.
39. Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. arXiv preprint arXiv:2312.06635, 2023.
40. Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving mamba2 with delta rule. arXiv preprint arXiv:2412.06464, 2024.
41. Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. arXiv preprint arXiv:2406.06484, 2024.

**Figure 10** Three equivalent views of Falcon-3A. (A) The recurrent form maintains a fixed-size matrix state S_t ∈ **R**<sup>dₓ×dᵥ</sup>. (B) Unrolling the scalar recurrence with the windowed write yields a masked-attention form with the same shifted features and a window-induced decay-weighted causal mask. The window operator is B-banded, but the resulting mask generally has a dense lower-triangular decay tail. (C) The chunk-wise form splits the sequence into M chunks of size C.

## Appendix

- A More on Background
  - A.1 Recursive Least Squares
  - A.2 First-Order Online Ridge
  - A.3 SSM Discretization
- B Experimental Setup
  - B.1 Language Model Training Setup
- C Implementation Details
  - C.1 Scaled Fast Weight Recurrences
  - C.2 Signed-Feature Normalizers
  - C.3 Step Size and Gating Conventions
  - C.4 Relation to Test-Time Training and Titans
  - C.5 Timing and Boundary Conventions
  - C.6 Implementation Notes and Related Update Rules
  - C.7 Sliding-Window Boundary State
- D Falcon-3A Mask and Backward Pass
  - D.1 Mask Identities and Chunk-Local Evaluation
  - D.2 Backward Pass
- E DeltaNet WY Parallelization
  - E.1 Affine WY Form
  - E.2 Chunk-Parallel Forward Pass
  - E.3 Chunk-Parallel Backward Pass
- F Falcon-2 Parallel Implementation
  - F.1 Per-Channel Dynamics and Shared Geometry
  - F.2 Chunk-Parallel Algorithm
- G Falcon with Shared Dynamics
  - G.1 Scalar versus Vector Step Sizes
  - G.2 Shared-WY Parallelization
  - G.3 Forward and Backward Algorithms
  - G.4 Complexity Analysis
- H Falcon-3 ParallelFlow Implementation
  - H.1 Affine Chunk Map
  - H.2 Matrix-Valued CDEs and Low-Rank Drivers
  - H.3 Mapping Falcon-3 to ParallelFlow

**Algorithm 5** Online ridge via SGD with batch size 1

**Require:** Keys {k_t}_{t=1}<sup>T</sup>, feature map ϕ (default identity), values {v_t}_{t=1}<sup>T</sup>, boundary write feature x_1 := 0 and x_t := ϕ(k_{t−1}) for t ≥ 2, ridge coefficients {λ_t}_{t=1}<sup>T</sup> with λ_t ≥ 0, gain β_t ∈ (0, 2), stabilizer ε ≥ 0 (set η_t := 0 if the denominator is 0), init S_0 = 0.

1. **for** t = 1, . . . , T **do**
2. x_t ← 0 if t = 1, else ϕ(k_{t−1}) ▷ Write feature
3. y_t ← v_t ▷ Target
4. ŷ_t ← S_{t−1}<sup>⊤</sup> x_t ▷ Fast-memory prediction
5. r_t ← y_t − ŷ_t ▷ Residual
6. η_t ← 0 if t = 1 or ‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε = 0, else β_t/(‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε)
7. S_t ← (1 − η_t λ_t)S_{t−1} + η_t x_t r_t<sup>⊤</sup>
8. **end for**

## A More on Background

**Notation.** We reuse the main-text regression notation: x_t is the write feature, typically ϕ(k_{t−1}) under next-latent alignment; y_t is the target, typically v_t; and S_t is the fast-weight state. The residual is r_t := y_t − S_{t−1}<sup>⊤</sup> x_t.

### A.1 Recursive Least Squares

Recursive least squares (RLS) realizes the exact cumulative ridge-regression solution online via the matrix inversion lemma. We record the constant-ridge, zero-prior-mean case λ > 0 with S_0 = 0. This is a reference solver, not the exact closed-form solution for the time-varying λ_t recurrences used elsewhere in the paper. Let

$$
P_{t-1}:=\left(\lambda I+\sum_{s=1}^{t-1}x_sx_s^\top\right)^{-1},\qquad P_0:=\lambda^{-1}I\quad(\lambda>0).
$$

Define the gain and covariance updates

$$
g_t=\frac{P_{t-1}x_t}{1+x_t^\top P_{t-1}x_t},\qquad P_t=P_{t-1}-g_tx_t^\top P_{t-1}. \tag{A.1}
$$

Then the parameter update is

$$
r_t:=y_t-S_{t-1}^\top x_t,\qquad S_t=S_{t-1}+g_t r_t^\top. \tag{A.2}
$$

These recursions cost O(dₓ<sup>2</sup> + dₓ dᵥ) per step, where dₓ := dim(x_t), and satisfy that S_t is the exact ridge-regression solution after processing t samples, i.e. the minimizer of the cumulative ridge objective on {(x_s, y_s)}_{s=1}<sup>t</sup> with zero prior mean. A nonzero initial state corresponds instead to a prior-centered ridge objective. Exact online solvers of this form are much harder to parallelize than first-order recurrences, which is why MesaNet [37] uses an approximate chunk-parallel approach.

### A.2 First-Order Online Ridge

Algorithm 5 records the reference sequential first-order update used throughout the main text.

### A.3 SSM Discretization

Over step size ∆_t, the exact zero-order-hold discretization of the continuous-time linear system is

$$
h_t=\bar{A}_t h_{t-1}+\bar{B}_t x_t,\qquad \bar{A}_t=e^{\Delta_t A_t},\qquad \bar{B}_t=\int_0^{\Delta_t}e^{(\Delta_t-s)A_t}B_t\,ds. \tag{A.3}
$$

When A_t is diagonal, the input integral admits the elementwise closed form

$$
\bar{B}_t=\left(A_t^{-1}\left(e^{\Delta_t A_t}-I\right)\right)B_t,
$$

where the factor A_t<sup>−1</sup>(e<sup>∆_t A_t</sup> − I) is interpreted elementwise and uses the limit (e<sup>∆a</sup> − 1)/a → ∆ as a → 0. A first-order approximation is

$$
\bar{B}_t\approx\Delta_t B_t,\qquad h_t\approx e^{\Delta_t A_t}h_{t-1}+\Delta_t B_t x_t,
$$

valid when ‖∆_t A_t‖ is small.

## B Experimental Setup

### B.1 Language Model Training Setup

For the language model runs in Section 5.1, all models are trained in bfloat16 with AdamW, tied input/output embeddings, Pre-Norm RMSNorm, no bias terms, and no dropout. We use µP-style width scaling, base learning rate 10<sup>−3</sup> with cosine decay, 2,000 warmup steps, (β_1, β_2) = (0.9, 0.95), weight decay 0.1, and gradient clipping at 1.0. Each run is performed on a single 4-GPU node with NVIDIA H100 or H200 GPUs.

## C Implementation Details

### C.1 Scaled Fast Weight Recurrences

The normalized counterpart of the denominator-free scaled linear-attention recurrence in Section 4.1 is

$$
o_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)+\varepsilon_{\mathrm{attn}}},\qquad S_t=\gamma_t S_{t-1}+\eta_t x_t v_t^\top,\qquad z_t=\gamma_t z_{t-1}+\eta_t x_t,\qquad \alpha_t:=\min(\eta_t\lambda_t,1-\varepsilon_\gamma),\qquad \gamma_t:=1-\alpha_t.
$$

When the clamp is inactive, this is exactly the update with carry 1 − η_t λ_t. If the clamp activates, the shrinkage path is instead the positive-decay surrogate with effective coefficient α_t/η_t for η_t > 0. With z_0 ≥ 0 and elementwise nonnegative feature maps, this normalized form remains attention-like only when γ_t ≥ 0 for all t; the clamp enforces γ_t ≥ ε_γ > 0. The additive normalized case in Eq. (2.3) is recovered by η_t ≡ 1 and λ_t ≡ 0. For scaled non-sliding variants, let

$$
\bar{\lambda}_t:=\lambda_{\mathrm{scale}}\,\sigma(\tilde{\lambda}_t),\qquad \lambda_t^{\mathrm{eff}}:=\bar{\lambda}_t\|\mathbf{x}_t\|_2^2.
$$

Then

$$
\eta_t=\frac{\beta_t}{\|\mathbf{x}_t\|_2^2+\lambda_t^{\mathrm{eff}}+\varepsilon},\qquad \gamma_t=1-\eta_t\lambda_t^{\mathrm{eff}}.
$$

When ε = 0 and ‖x_t‖<sub>2</sub> > 0, both the scalar decay fraction and the normalized rank-one edit term are invariant to uniform rescaling of x_t. Sliding regression variants replace ‖x_t‖<sub>2</sub><sup>2</sup> with μ_t<sup>(B)</sup> := λ_max(C̄_t<sup>(B)</sup>); sliding inner-product variants use the write-energy statistic Ē_t<sup>(B)</sup>.

### C.2 Signed-Feature Normalizers

The normalized linear-attention read

$$
o_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)+\varepsilon_{\mathrm{attn}}}
$$

is mathematically safest when the read denominator is nonnegative, as with elementwise nonnegative feature maps satisfying ϕ(·) ≥ 0 and z_t ≥ 0. In signed-feature settings, adding a positive constant does not by itself prevent the denominator from vanishing or changing sign:

$$
z_t^\top\phi(q_t)+\varepsilon_{\mathrm{attn}}
$$

can still be zero or negative. Thus denominator-free inner-product reads are the default signed-feature interpretation in this paper. If a normalized signed-feature read is desired, the implementation must use an explicit safe denominator, clamp, or other sign-stable normalization.

### C.3 Step Size and Gating Conventions

Prior DeltaNet literature often writes the raw gradient step size as β_t. We reserve η_t for the actual step size and use β_t for the dimensionless NLMS gain. This convention separates the learned plasticity control from the normalization statistic:

$$
\eta_t=\frac{\beta_t}{\|\mathbf{x}_t\|_2^2+\lambda_t+\varepsilon}
$$

for the rank-one regression rule, and analogously for the windowed and inner-product variants.

The standard Delta update

$$
S_t=(I-\eta_tk_tk_t^\top)S_{t-1}+\eta_tk_tv_t^\top
$$

contains only implicit forgetting through the rank-one edit. Gated Delta Networks [40] add an explicit scalar carry:

$$
S_t=g_t(I-\eta_tk_tk_t^\top)S_{t-1}+\eta_tk_tv_t^\top,\qquad g_t\in[0,1]. \tag{C.1}
$$

We write this gate as g_t to avoid overloading the Falcon notation, where α_t := η_t λ_t is a derived decay fraction and γ_t := 1 − α_t is the carry. The gated Delta rule and Falcon-style ridge shrinkage both provide global state decay; the main distinction is that Falcon ties the carry to the local objective and the normalized step-size parameterization.

### C.4 Relation to Test-Time Training and Titans

Test-Time Training (TTT) updates a subset of model parameters at inference by taking gradient steps on an internal, self-supervised objective, and recent work formalizes this mechanism as test-time regression in a feature space [32, 38]. Our fast-weight update is a constrained, single-step instance of this paradigm: the recurrent state S is the adapted parameter and Eq. (3.1) is the inner objective. Relative to generic TTT, we enforce strict autoregressive causality by updating only after v_t is revealed and by writing it under the prefix write feature available at prediction time, x_t = ϕ(k_{t−1}). Titans and ATLAS similarly view the recurrent state as fast memory optimized online with an internal objective over the stream [3, 4]; Falcon-3 can be read as a sliding-window specialization of that view. Our contribution is to make the write-feature/target alignment explicit and to derive normalized first-order rules and sliding-window variants compatible with SSD-style chunk-parallel training.

### C.5 Timing and Boundary Conventions

We use the read-after-write (RAW) indexing convention throughout the paper: after token t is observed and written, the updated state S_t is read to predict token t+1. This is the standard Transformer indexing shifted by one step relative to the read-before-write (RBW) view that predicts token t from prefix 1:t−1. Under next-latent alignment, the RAW update therefore uses the causal pair (ϕ(k_{t−1}), v_t), or equivalently (ϕ(k_i), v_{i+1}) under standard indexing. Figure 11 visualizes the RAW/RBW timing conventions used throughout the paper.

The four cells in Fig. 11 correspond to different local-objective conventions. Under RAW, the shifted pairing (ϕ(k_{t−1}), v_t) is aligned with the prefix feature that was available when v_t was predicted. The unshifted RAW pairing (ϕ(k_t), v_t) is still causal for next-token prediction, but it optimizes a different local objective based on same-step features. Likewise, the shifted RBW pairing is internally consistent, but it updates memory after the read that produced the position-t prediction.

We initialize S_0 = 0 and impose the feature-space boundary condition x_1 := 0. In the identity-feature case this can be realized by a zero raw BOS key; for a generic feature map the condition is imposed directly in feature space. Since x_1 = 0 suppresses only the data write, not necessarily ridge shrinkage, we also set η_1 := 0 at this boundary sentinel. Equivalently, (α_1, γ_1) = (0, 1) in the derived-variable notation used for log-space unrolling. This convention is essential when a nonzero state is carried across segments.

With this convention, the internal fast-memory prediction at step t is ŷ_t := S_{t−1}<sup>⊤</sup> x_t, whereas the model readout at position t uses the updated state S_t. The two quantities should not be conflated.

**Figure 11** Formal timing conventions. Above: We explicitly distinguish read-before-write (RBW) and read-after-write (RAW) autoregressive fast-weight updates. Under the RAW convention used in Falcon, the causally aligned training pair at step t is (ϕ(k_{t−1}), v_t), i.e., a prefix write feature paired with the newly revealed target. Below: A 2×2 design over timing convention {RBW, RAW} and write pairing {same-step, shifted} separates causal timing from mere index shifting; in the kernelized setting these pairings are understood in write-feature space, i.e. {ϕ(k_t), ϕ(k_{t−1})}.

### C.6 Implementation Notes and Related Update Rules

_Gain and step size._ We use β_t ∈ (0, 2) for the dimensionless NLMS gain and η_t for the resulting normalized step size. Some prior DeltaNet papers use β_t for the raw step size; we keep the two quantities distinct. In the unclamped ε = 0 analysis, β_t > 1 induces a negative eigenvalue along the current write-feature direction, i.e., a stable sign flip that can improve state tracking [11].

_Ridge as decay._ For λ_t > 0, the ridge term contributes the scalar carry γ_t := 1 − η_t λ_t in Eq. (3.3). The full linear transition is A_t = γ_t I_{dₓ} − η_t x_t x_t<sup>⊤</sup>, so the subspace orthogonal to x_t sees eigenvalue γ_t, while the write-feature direction sees eigenvalue 1 − η_t(‖x_t‖<sub>2</sub><sup>2</sup> + λ_t). With ε = 0 and Eq. (3.4), this directional eigenvalue equals 1 − β_t. When log-space unrolling requires positive decay, we clamp the derived fraction α_t := η_t λ_t; if the clamp activates, the implemented shrinkage may be interpreted as using an effective coefficient λ̃_t := α_t/η_t ≤ λ_t whenever η_t > 0 (and 0 when η_t = 0).

_Log-space chunk-local renormalization._ In long-context settings, direct products of positive decay factors can become numerically fragile in mixed precision. For scalar-decay recurrences of the form

$$
S_t=\left(\gamma_tI-\eta_tx_tx_t^\top\right)S_{t-1}+\eta_t x_ty_t^\top,\qquad \gamma_t>0,
$$

with y_t the write target (e.g. v_t), the unclamped carry is γ_t = 1 − η_t λ_t. Whenever positivity is not guaranteed a priori, we instead define

$$
\alpha_t:=\eta_t\lambda_t,\qquad \alpha_t\leftarrow\min(\alpha_t,1-\varepsilon_\gamma),\qquad \gamma_t:=1-\alpha_t,
$$

and compute

$$
\log\gamma_t:=\log1p(-\alpha_t)
$$

in fp32. Let

$$
c_0:=1,\qquad c_t:=\prod_{r=1}^{t}\gamma_r,\qquad \tilde{S}_t:=S_t/c_t.
$$

Then

$$
\tilde{S}_t=\left(I-\tilde{\eta}_t x_tx_t^\top\right)\tilde{S}_{t-1}+\tilde{\eta}_t x_t\tilde{y}_t^\top,\qquad \tilde{\eta}_t:=\frac{\eta_t}{\gamma_t},\qquad \tilde{y}_t:=\frac{y_t}{c_{t-1}}.
$$

Hence exact equivalence requires both step-size rescaling and inverse-decay rescaling of the write target; rescaling η_t alone is not sufficient. In chunk-parallel implementations, we do not form global products c_t; instead, we accumulate log γ_t within each chunk and apply the equivalent local renormalization to boundary states and write targets. For normalized readouts of the form

$$
o_t=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)+\varepsilon_{\mathrm{attn}}},
$$

exact output preservation additionally requires forming the ratio after undoing the common rescaling, or equivalently, rescaling the stabilizer by the same factor. With a fixed ε_attn > 0 and directly using the renormalized states inside the ratio, the equivalence is only approximate. The denominator-free recurrence is unaffected by this caveat.

_Optional local convolution._ In some implementations, we apply a short causal convolution before forming (q, k, v), following prior observations that local mixing can improve associative recall [10, 24]. This choice is orthogonal to the fast-memory update itself and is not required by the theory.

_Identity-matrix notation._ We write I_{dₓ} for the dₓ × dₓ identity in feature space, where dₓ ≜ dim(x_t) (so dₓ = d for raw keys and dₓ = m for kernelized write-features), and I_{dᵥ} for the dᵥ × dᵥ identity in value space. When the dimension is unambiguous, we write I.

_Scale-coupled ridge._ Appendix C.1 gives the exact non-sliding scale-invariance identities. Sliding regression uses the smoothness statistic μ_t<sup>(B)</sup> := λ_max(C̄_t<sup>(B)</sup>), while sliding inner-product writes use the window energy Ē_t<sup>(B)</sup>. In the current sliding-state implementation, this multiplier is treated as statistics-only (detached / stop-gradient) when forming the actual shrinkage coefficient; the step-size denominator still uses the live statistic.

_Small-Gram smoothness for Falcon-3._ For the sliding regression rule, the denominator uses

$$
\mu_t^{(B)}=\lambda_{\max}\left(\bar{\mathbf{C}}_t^{(B)}\right)=\frac{\lambda_{\max}(\mathbf{X}_t^\top\mathbf{X}_t)}{B_t},
$$

where X_t ∈ **R**<sup>dₓ×B_t</sup> stacks the active-window write-features. Because B_t ≤ B is small in the intended regime, one can either diagonalize the B_t × B_t Gram matrix exactly or approximate its top eigenvalue with a few power iterations; the theory in the main text is stated with the exact quantity.

_Relation to RWKV-7 and Kimi Linear Attention._ RWKV-style recurrent LLMs [26] and more recent delta-rule variants (e.g., RWKV-7 and Kimi Linear Attention [34]) enrich Delta-style fast weights with learned gating and in-context learning-rate control. Our formulation is complementary: we ground the write rule in a causal next-latent regression objective, make the required one-step key shift explicit, and stabilize learning with NLMS normalization. The same normalization/alignment can be used as a drop-in replacement for the local update inside delta-style blocks, independent of their particular gating or mixing parameterization.

### C.7 Sliding-Window Boundary State

For Falcon-3 and Falcon-3A, the matrix state S_t alone is not Markov for exact continuation. Exact continuation across a segment boundary also requires a fixed-width tail containing the last B−1 causal pairs {(x_j, v_j)}_{j=max(2,t−B+2)}<sup>t</sup>, or an equivalent rolling-window representation. Resetting this tail changes the near-boundary update and should be treated as an explicit boundary reset.

For Falcon-3, Algorithm 2 is written for a fresh sequence with x_1 = 0. Algorithm 3 realizes the same overlap offline by gathering the extended write-pair set J = {p, . . . , b} at the chunk entry. Passing only the matrix boundary state between disjoint segments is therefore not exact.

For Falcon-3A, aggregated statistics such as (N̄_t<sup>(B)</sup>, Ē_t<sup>(B)</sup>, B_t) are not sufficient for indefinite continuation, because the next step must remove the oldest contribution exactly. The masked-attention unrolling in Section 4.6 assumes the same overlap is available.

Away from boundaries, when λ_t = 0 and η_t = η is constant, each token appears in exactly B consecutive window-averages with weight 1/B, so its cumulative injection coefficient is ∑_{s=j}<sup>j+B−1</sup> η/B = η, independent of B. This does not make the memory strictly local: after those B direct injections, the token’s effect can persist through later carry factors. The window therefore controls an effective memory horizon rather than strict local support; strict locality would require explicit truncation or a hard zero-carry override.

## D Falcon-3A Mask and Backward Pass

### D.1 Mask Identities and Chunk-Local Evaluation

This subsection records the mask formulas underlying Section 4.6. Starting from

$$
\mathbf{O}=\mathrm{Diag}(\boldsymbol{\delta})\,\mathbf{Q}\mathbf{S}_0+(\mathbf{Q}\mathbf{X}^\top\odot\mathbf{M})\mathbf{V},\qquad \boldsymbol{\delta}:=(\delta_1,\ldots,\delta_L)^\top,
$$

the fast-weight contribution is a masked-attention term and the boundary contribution is a decayed-history term. The causal mask is step dependent (and input-conditioned through η_s when the write energy varies): each coefficient M_{t,j} is a sum of at most B decayed write coefficients η_s/B_s, and it is generally nonzero for all j ≤ t. Moreover, M_{t,j} need not be monotone in the lag t − j because token j is re-injected into N_s<sup>(B)</sup> for s = j, . . . , j + B − 1 before subsequent decay acts on the state.

In the stationary case η_s = η and γ_s = γ ∈ (0, 1),

$$
M_{t,j}=\frac{\eta}{B}\sum_{u=\max(0,t-j-B+1)}^{t-j}\gamma^u,
$$

for full-window interior positions where B_s = B throughout the contributing range. Near sequence or segment boundaries, replace B by the realized B_s in the sum. This makes the moving-sum then exponential-tail structure explicit. All expressions here follow the paper-wide read-after-write convention: the readout at position t uses the updated state S_t and is used to predict token t+1.

_Mask structure._ The mask M_{t,j} can be written explicitly as

$$
M_{t,j}=\sum_{s=j}^{\min(t,j+B-1)}\frac{\eta_s}{B_s}\prod_{r=s+1}^{t}(1-\eta_r\lambda_r), \tag{D.1}
$$

with the implemented recurrence replacing 1 − η_r λ_r by the clamped γ_r when needed. This separates the window-average accumulation from the global multiplicative carry.

_Log-space cumulative decay._ Directly forming ∏_{r=s+1}<sup>t</sup> γ_r can underflow over long sequences, especially in reduced precision. Define the log cumulative decay

$$
\alpha_t:=\min(\eta_t\lambda_t,1-\varepsilon_\gamma),\qquad \zeta_0:=0,\qquad \zeta_t:=\zeta_{t-1}+\log\gamma_t\quad(t\ge 1),
$$

with log γ_t = log1p(−α_t) computed in fp32, so that ∏_{r=s+1}<sup>t</sup> γ_r = exp(ζ_t − ζ_s) and

$$
M_{t,j}=\sum_{s=j}^{\min(t,j+B-1)}\frac{\eta_s}{B_s}\exp(\zeta_t-\zeta_s). \tag{D.2}
$$

_Chunk-local renormalization._ Even with the log representation, explicitly materializing global ζ_t and then forming exp(ζ_t − ζ_s) at very large lags can underflow in reduced precision and is unnecessary for chunked kernels. All chunk-parallel algorithms in this paper therefore reset the log-prefix to 0 at chunk boundaries, use only within-chunk differences u_i − u_s with u_0 = 0, and propagate boundary states via the chunk-exit decay g<sup>(k)</sup> = ∏_{t∈chunk k} γ_t. This is exactly the local log-decay trick used by Algorithm 4.

_Chunk-parallel evaluation._ For implementation, it is helpful to expose the mask as the composition of (i) a causal decay kernel and (ii) a B-banded moving-average window operator:

$$
D_{t,s}:=\mathbb{I}[s\le t]\prod_{r=s+1}^{t}\gamma_r,\qquad B_s^+:=\max(1,B_s),\qquad A_{s,j}:=\frac{\mathbb{I}[j\in I_s]}{B_s^+},\qquad M=D\,\mathrm{Diag}(\eta)A,
$$

where η := (η_1, . . . , η_L)<sup>⊤</sup>. Under our boundary convention (I_1 = ∅ and η_1 = 0), the s = 1 row of A is all zeros, and for all s ≥ 2 we have B_s<sup>+</sup> = B_s, so this agrees with A_{s,j} = 𝕀[j ∈ I_s]/B_s while avoiding a 0/0 definition at s = 1. This yields the three-phase chunked algorithm used in the main text: per-chunk precomputation (parallel), inter-chunk boundary propagation (short recurrence/scan), and final output materialization (parallel).

### D.2 Backward Pass

The backward pass is reverse-mode differentiation through Algorithm 4. In the final (β, λ, η) parameterization, the only nontrivial scalar chain rules come from

$$
\eta_t=\frac{\beta_t}{d_t},\qquad d_t:=\bar{E}_t^{(B)}+\lambda_t+\varepsilon,\qquad \alpha_t=\min(\eta_t\lambda_t,1-\varepsilon_\gamma),\qquad \bar{E}_t^{(B)}=\frac{1}{B_t}\sum_{j\in I_t}\|\mathbf{x}_j\|_2^2.
$$

Let η̄_t and ᾱ_t denote the adjoints arriving from the structured-mask and log-decay paths, respectively. For unclamped steps (η_t λ_t < 1 − ε_γ),

$$
\bar{\eta}_t\mathrel{+}=\lambda_t\bar{\alpha}_t,\qquad \bar{\lambda}_t\mathrel{+}=\eta_t\bar{\alpha}_t.
$$

Then

$$
\bar{\beta}_t\mathrel{+}=\frac{\bar{\eta}_t}{d_t},\qquad \bar{d}_t=-\frac{\beta_t}{d_t^2}\bar{\eta}_t,\qquad \bar{\lambda}_t\mathrel{+}=\bar{d}_t,\qquad g_t^{(E)}\mathrel{+}=\bar{d}_t,
$$

where g_t<sup>(E)</sup> denotes the adjoint of Ē_t<sup>(B)</sup>.

Finally, the window-energy path contributes

$$
\bar{\mathbf{x}}_j\mathrel{+}=2\left(\sum_{t:\,j\in I_t}\frac{g_t^{(E)}}{B_t}\right)\mathbf{x}_j.
$$

Equivalently, in the chunked notation of Algorithm 4,

$$
\bar{\mathbf{X}}_{\mathrm{ext}}^{(k)}\mathrel{+}=2\left(\left(\mathbf{A}^{(k)\top}\mathbf{g}^{(k,E)}\right)\mathbf{1}_{d_x}^\top\right)\odot\mathbf{X}_{\mathrm{ext}}^{(k)},
$$

where g<sup>(k,E)</sup> ∈ **R**<sup>C</sup> stores the adjoints of the chunk-local window energies.

If the same scale-coupled base-ridge parameterization as in Falcon-3 is used, first run the backward pass above with respect to the actual coefficients λ_t. Then apply the outer chain rule through

$$
\lambda_t=\bar{\lambda}_t\bar{E}_t^{(B)}.
$$

Thus, the base-ridge gradient is the gradient with respect to the actual coefficient multiplied by Ē_t<sup>(B)</sup>; if the multiplier is live, add the corresponding λ̄_t-scaled term to the energy gradient. With the statistics-only / stop-gradient multiplier used in the current sliding-state implementation, only the base-ridge path remains, and Ē_t<sup>(B)</sup> is treated as detached.

When the clamp is active, multiply the ᾱ_t path by the indicator 𝕀[η_t λ_t < 1 − ε_γ]. The remaining derivatives through the block-causal mask, local log-prefix decays, boundary propagation, and output materialization are unchanged once η_t and γ_t have been materialized. Because the boundary step is hard-set to η_1 = 0 and γ_1 = 1, it carries no gradient to (β_1, λ_1).

## E DeltaNet WY Parallelization

The basic Delta Network update in Section 3 has the form

$$
\mathbf{S}_t=\left(\mathbf{I}-\eta_t\mathbf{x}_t\mathbf{x}_t^\top\right)\mathbf{S}_{t-1}+\eta_t\mathbf{x}_t\mathbf{v}_t^\top, \tag{E.1}
$$

where x_t := ϕ(k_{t−1}) is the shifted write feature. This corresponds to the no-ridge rank-one case λ_t = 0 of Eq. (3.3). When ridge regularization / weight decay is enabled, Eq. (3.3) changes the transition to A_t = γ_t I − η_t x_t x_t<sup>⊤</sup> with γ_t := 1 − η_t λ_t. For γ_t > 0 one can factor A_t = γ_t(I − u′_t u′_t<sup>⊤</sup>) where u′_t := √(η_t/γ_t) x_t, and absorb ∏γ_t into a cumulative rescaling of boundary states and bias terms. For clarity, the WY derivation below presents the no-ridge rank-one case λ_t = 0.

_Explicit reduction to the no-ridge rank-one case (for λ_t > 0)._ Because γ_t is a scalar, one can reuse the WY machinery unchanged via a simple rescaling. Let c_0 := 1 and c_t := ∏*{r=1}<sup>t</sup> γ_r and define S̃_t := S_t/c_t, η̃_t := η_t/γ_t, and ṽ_t := v_t/c*{t−1}. Then the decayed recurrence is equivalent to the no-ridge rank-one recurrence

$$
\tilde{\mathbf{S}}_t=\left(\mathbf{I}-\tilde{\eta}_t\mathbf{x}_t\mathbf{x}_t^\top\right)\tilde{\mathbf{S}}_{t-1}+\tilde{\eta}_t\mathbf{x}_t\tilde{\mathbf{v}}_t^\top,\qquad \mathbf{o}_t=c_t\tilde{\mathbf{o}}_t.
$$

**Chunk-local renormalization.** Forming c_t (or c_{t−1}<sup>−1</sup>) over long sequences can underflow or overflow; all chunk-wise kernels therefore apply this rescaling within each chunk by resetting the log-prefix decay to 0 at chunk boundaries (see Algorithm 1 and Algorithm 8).

_Step-size convention._ Throughout this appendix, η_t denotes the actual step size used in the rank-one update (e.g., the NLMS step size from Eq. (3.4)). In the no-ridge rank-one setting treated here (λ_t = 0), a gain β_t ∈ (0, 2) corresponds to

$$
\eta_t=\frac{\beta_t}{\|\mathbf{x}_t\|_2^2+\varepsilon},
$$

with the usual convention η_t := 0 when the denominator vanishes. Hence η_t ≥ 0 and √η_t is well-defined.

### E.1 Affine WY Form

We explicitly define the affine structure. Write

$$
A_t:=I-\eta_t x_t x_t^\top\in\mathbb{R}^{d_x\times d_x},\qquad B_t:=\eta_t x_t v_t^\top\in\mathbb{R}^{d_x\times d_v}, \tag{E.2}
$$

so that the recurrence becomes S_t = A_t S_{t−1} + B_t (no-ridge rank-one; λ_t = 0). Eq. (E.2) reveals a rank-one structure A_t = I − u_t u_t<sup>⊤</sup> where u_t := √η_t x_t. Bischof and Van Loan [5] show that the product of such matrices over a block can be written as a single WY transform (or UT transform). For a chunk of size C, the accumulated transition matrix Â = A_{t+C} · · · A_{t+1} is:

$$
\hat{A}=I-UTU^\top, \tag{E.3}
$$

where U ∈ **R**<sup>dₓ×C</sup> collects the update vectors u, and T ∈ **R**<sup>C×C</sup> is a triangular mixing matrix.

### E.2 Chunk-Parallel Forward Pass

Similar to Yang et al. [41], we have the following three-phase parallel algorithm. Phase 1 computes the local operators in parallel. Phase 2 performs a fast recurrence over chunk boundaries. Phase 3 materializes the outputs by combining the propagated state with a local causal attention mechanism.

**Algorithm 6** Parallel DeltaNet Training (Forward, λ_t = 0)

**Require:** Shifted write features x ∈ **R**<sup>L×dₓ</sup> (with x_t := ϕ(k_{t−1})), queries Q ∈ **R**<sup>L×dₓ</sup>, values V ∈ **R**<sup>L×dᵥ</sup>, step sizes η ∈ **R**<sup>L</sup> with η_t ≥ 0 (so √η_t is defined), initial state S_init ∈ **R**<sup>dₓ×dᵥ</sup> (default 0). Chunk size C (assume C | L). ▷ No-ridge rank-one case λ_t = 0.

1. Reshape inputs into M = L/C chunks: U_raw<sup>(k)</sup>, Q<sup>(k)</sup> ∈ **R**<sup>dₓ×C</sup> and V<sup>(k)</sup> ∈ **R**<sup>C×dᵥ</sup>, with η<sup>(k)</sup> ∈ **R**<sup>C</sup>.
2. ▷ Here x_t is the shifted write-feature stream.
3. ▷ Phase 1: Intra-chunk structural pre-computation (Parallel)
4. **for** k = 1 **to** M **in parallel do**
5. U<sup>(k)</sup> ← U_raw<sup>(k)</sup> · diag(√η<sup>(k)</sup>) ▷ Scale key-columns
6. Ṽ<sup>(k)</sup> ← diag(√η<sup>(k)</sup>) V<sup>(k)</sup> ▷ Scale value-rows
7. G<sup>(k)</sup> ← U<sup>(k)⊤</sup> U<sup>(k)</sup> ▷ Gram Matrix
8. L<sup>(k)</sup> ← tril(G<sup>(k)</sup>, −1) + I ▷ Implicit T<sup>−1</sup>
9. **end for**
10. ▷ Phase 2: Inter-chunk Recurrence (Sequential)
11. S_in<sup>(1)</sup> ← S_init
12. **for** k = 1 **to** M **do**
13. P<sup>(k)</sup> ← U<sup>(k)⊤</sup> S_in<sup>(k)</sup>
14. R<sup>(k)</sup> ← Ṽ<sup>(k)</sup> − P<sup>(k)</sup>
15. B<sup>(k)</sup> ← solve_triangular(L<sup>(k)</sup>, R<sup>(k)</sup>) ▷ single residual solve
16. S_in<sup>(k+1)</sup> ← S_in<sup>(k)</sup> + U<sup>(k)</sup> B<sup>(k)</sup>
17. **end for**
18. S_final ← S_in<sup>(M+1)</sup> ▷ Final state after processing length L
19. ▷ Phase 3: Materialize Outputs (Parallel)
20. **for** k = 1 **to** M **in parallel do**
21. H<sup>(k)</sup> ← Q<sup>(k)⊤</sup> S_in<sup>(k)</sup> ▷ C × dᵥ: Query interaction with incoming state
22. Λ<sup>(k)</sup> ← Q<sup>(k)⊤</sup> U<sup>(k)</sup> ▷ C × C: Query-Key interaction matrix
23. M<sup>(k)</sup> ← tril(Λ<sup>(k)</sup>, 0) ▷ Causal scores including diagonal
24. O<sup>(k)</sup> ← H<sup>(k)</sup> + M<sup>(k)</sup> B<sup>(k)</sup>
25. **end for**
26. **return** (O, S_final)

_Single residual solve._ The two-solve decomposition is algebraically unnecessary because the local value path and the projected incoming-state path share the same unit-lower-triangular matrix. Let

$$
P^{(k)}:=U^{(k)\top}S_{\mathrm{in}}^{(k)},\qquad R^{(k)}:=\tilde{V}^{(k)}-P^{(k)},\qquad B^{(k)}:=L^{(k)-1}R^{(k)}.
$$

By linearity,

$$
B^{(k)}=L^{(k)-1}\tilde{V}^{(k)}-L^{(k)-1}P^{(k)},
$$

so B<sup>(k)</sup> is exactly the difference between the older “intra” and “history” solves. Hence

$$
S_{\mathrm{out}}^{(k)}=S_{\mathrm{in}}^{(k)}+U^{(k)}B^{(k)},\qquad O^{(k)}=H^{(k)}+M^{(k)}B^{(k)},
$$

which removes one triangular solve per chunk in the forward pass without changing the recurrence.

### E.3 Chunk-Parallel Backward Pass

**Algorithm 7** Parallel DeltaNet Training (Backward, λ_t = 0)

**Require:** Upstream gradient Ō ∈ **R**<sup>L×dᵥ</sup> and cached forward tensors from Algorithm 6 (no-ridge rank-one, λ_t = 0) for each chunk k ∈ {1, . . . , M}: unscaled keys U_raw<sup>(k)</sup> ∈ **R**<sup>d×C</sup>, queries Q<sup>(k)</sup> ∈ **R**<sup>d×C</sup>, values V<sup>(k)</sup> ∈ **R**<sup>C×dᵥ</sup>, step sizes η<sup>(k)</sup> ∈ **R**<sup>C</sup>, scaled keys U<sup>(k)</sup> = U_raw<sup>(k)</sup> diag(√η<sup>(k)</sup>), scaled values Ṽ<sup>(k)</sup> = diag(√η<sup>(k)</sup>)V<sup>(k)</sup>, L<sup>(k)</sup> ∈ **R**<sup>C×C</sup>, residual solves B<sup>(k)</sup> = solve_triangular(L<sup>(k)</sup>, Ṽ<sup>(k)</sup> − U<sup>(k)⊤</sup>S_in<sup>(k)</sup>), and boundary states S_in<sup>(k)</sup> ∈ **R**<sup>d×dᵥ</sup>.

**Ensure:** Gradients Q̄ ∈ **R**<sup>L×d</sup>, Ū_raw ∈ **R**<sup>L×d</sup>, V̄ ∈ **R**<sup>L×dᵥ</sup>, η̄ ∈ **R**<sup>L</sup>, and S̄_init ∈ **R**<sup>d×dᵥ</sup>.

1. Reshape Ō into chunks Ō<sup>(k)</sup> ∈ **R**<sup>C×dᵥ</sup>, M = L/C.
2. Initialize Q̄<sup>(k)</sup>, Ū<sup>(k)</sup>, Ṽ̄<sup>(k)</sup>, L̄<sup>(k)</sup>, S̄_in<sup>(k)</sup>, B̄<sup>(k)</sup>, P̄<sup>(k)</sup>, R̄<sup>(k)</sup> ← 0 for all k.
3. Set S̄_in<sup>(M+1)</sup> to the upstream gradient on the final chunk-exit state (default 0 if unused by the loss).
4. ▷ Adjoint identity (triangular solve). Let L be unit-lower triangular with fixed diagonal. If X = L<sup>−1</sup>B,
5. ▷ then B̄ = L<sup>−T</sup>X̄ and L̄ −= tril(B̄X<sup>⊤</sup>, −1).
6. ▷ Adjoint identity (Gram). If G = U<sup>⊤</sup>U, then Ū ← Ū + U(Ḡ + Ḡ<sup>⊤</sup>).
7. ▷ Phase 3<sup>⊤</sup>: Backprop through output materialization (Parallel)
8. **for** k = 1 **to** M **in parallel do**
9. ▷ No-ridge rank-one identity: O<sup>(k)</sup> = H<sup>(k)</sup> + M<sup>(k)</sup>B<sup>(k)</sup> with H<sup>(k)</sup> = (Q<sup>(k)</sup>)<sup>⊤</sup>S_in<sup>(k)</sup> and M<sup>(k)</sup> = tril((Q<sup>(k)</sup>)<sup>⊤</sup>U<sup>(k)</sup>, 0).
10. H̄<sup>(k)</sup> ← Ō<sup>(k)</sup>
11. Λ<sup>(k)</sup> ← (Q<sup>(k)</sup>)<sup>⊤</sup>U<sup>(k)</sup>
12. M<sup>(k)</sup> ← tril(Λ<sup>(k)</sup>, 0)
13. M̄<sup>(k)</sup> ← Ō<sup>(k)</sup>(B<sup>(k)</sup>)<sup>⊤</sup>
14. M̄<sup>(k)</sup> ← tril(M̄<sup>(k)</sup>, 0) ▷ M<sup>(k)</sup> is causal (includes diagonal)
15. B̄<sup>(k)</sup> ← B̄<sup>(k)</sup> + (M<sup>(k)</sup>)<sup>⊤</sup>Ō<sup>(k)</sup>
16. ▷ Backprop H<sup>(k)</sup> = (Q<sup>(k)</sup>)<sup>⊤</sup>S_in<sup>(k)</sup>
17. Q̄<sup>(k)</sup> ← Q̄<sup>(k)</sup> + S_in<sup>(k)</sup>(H̄<sup>(k)</sup>)<sup>⊤</sup>
18. S̄_in<sup>(k)</sup> ← S̄_in<sup>(k)</sup> + Q<sup>(k)</sup>H̄<sup>(k)</sup>
19. ▷ Backprop M<sup>(k)</sup> = tril(Λ<sup>(k)</sup>, 0) and Λ<sup>(k)</sup> = (Q<sup>(k)</sup>)<sup>⊤</sup>U<sup>(k)</sup>
20. Λ̄<sup>(k)</sup> ← M̄<sup>(k)</sup>
21. Q̄<sup>(k)</sup> ← Q̄<sup>(k)</sup> + U<sup>(k)</sup>(Λ̄<sup>(k)</sup>)<sup>⊤</sup>
22. Ū<sup>(k)</sup> ← Ū<sup>(k)</sup> + Q<sup>(k)</sup>Λ̄<sup>(k)</sup>
23. **end for**
24. ▷ Phase 2<sup>⊤</sup>: Backprop through inter-chunk recurrence (Sequential reverse)
25. **for** k = M **down to** 1 **do**
26. S̄_next<sup>(k)</sup> ← S̄_in<sup>(k+1)</sup>
27. ▷ State update: S_in<sup>(k+1)</sup> = S_in<sup>(k)</sup> + U<sup>(k)</sup>B<sup>(k)</sup>
28. S̄_in<sup>(k)</sup> ← S̄_in<sup>(k)</sup> + S̄_next<sup>(k)</sup>
29. Ū<sup>(k)</sup> ← Ū<sup>(k)</sup> + S̄_next<sup>(k)</sup>(B<sup>(k)</sup>)<sup>⊤</sup>
30. B̄<sup>(k)</sup> ← B̄<sup>(k)</sup> + (U<sup>(k)</sup>)<sup>⊤</sup>S̄_next<sup>(k)</sup>
31. ▷ Solve: B<sup>(k)</sup> = solve_triangular(L<sup>(k)</sup>, R<sup>(k)</sup>)
32. R̄_solve<sup>(k)</sup> ← solve_triangular(L<sup>(k)⊤</sup>, B̄<sup>(k)</sup>)
33. R̄<sup>(k)</sup> ← R̄<sup>(k)</sup> + R̄_solve<sup>(k)</sup>
34. L̄<sup>(k)</sup> ← L̄<sup>(k)</sup> − tril(R̄_solve<sup>(k)</sup>(B<sup>(k)</sup>)<sup>⊤</sup>, −1)
35. ▷ Residual input: R<sup>(k)</sup> = Ṽ<sup>(k)</sup> − P<sup>(k)</sup>
36. Ṽ̄<sup>(k)</sup> ← Ṽ̄<sup>(k)</sup> + R̄<sup>(k)</sup>
37. P̄<sup>(k)</sup> ← P̄<sup>(k)</sup> − R̄<sup>(k)</sup>
38. ▷ Projected incoming state: P<sup>(k)</sup> = (U<sup>(k)</sup>)<sup>⊤</sup>S_in<sup>(k)</sup>
39. Ū<sup>(k)</sup> ← Ū<sup>(k)</sup> + S_in<sup>(k)</sup>(P̄<sup>(k)</sup>)<sup>⊤</sup>
40. S̄_in<sup>(k)</sup> ← S̄_in<sup>(k)</sup> + U<sup>(k)</sup>P̄<sup>(k)</sup>
41. **end for**
42. S̄_init ← S̄_in<sup>(1)</sup>
43. ▷ Phase 1<sup>⊤</sup>: Backprop through local structure and input scaling (Parallel)
44. **for** k = 1 **to** M **in parallel do**
45. L̄<sup>(k)</sup> ← tril(L̄<sup>(k)</sup>, −1) ▷ diag of L<sup>(k)</sup> is constant (= I)
46. Ḡ<sup>(k)</sup> ← L̄<sup>(k)</sup> ▷ since L<sup>(k)</sup> = tril(G<sup>(k)</sup>, −1) + I
47. Ū<sup>(k)</sup> ← Ū<sup>(k)</sup> + U<sup>(k)</sup>(Ḡ<sup>(k)</sup> + (Ḡ<sup>(k)</sup>)<sup>⊤</sup>) ▷ backprop G<sup>(k)</sup> = (U<sup>(k)</sup>)<sup>⊤</sup>U<sup>(k)</sup>
48. σ<sup>(k)</sup> ← √η<sup>(k)</sup>
49. ▷ Unscale: U<sup>(k)</sup> = U_raw<sup>(k)</sup> diag(σ<sup>(k)</sup>) and Ṽ<sup>(k)</sup> = diag(σ<sup>(k)</sup>)V<sup>(k)</sup>
50. Ū_raw<sup>(k)</sup> ← Ū<sup>(k)</sup> diag(σ<sup>(k)</sup>)
51. V̄<sup>(k)</sup> ← diag(σ<sup>(k)</sup>)Ṽ̄<sup>(k)</sup>
52. ▷ Column/row dot definitions: (col_dot(A, B))_i = ⟨A_{:,i}, B_{:,i}⟩, (row_dot(A, B))_i = ⟨A_{i,:}, B_{i,:}⟩.
53. σ̄<sup>(k)</sup> ← col_dot(U_raw<sup>(k)</sup>, Ū<sup>(k)</sup>) + row_dot(V<sup>(k)</sup>, Ṽ̄<sup>(k)</sup>)
54. m<sup>(k)</sup> ← 𝕀[σ<sup>(k)</sup> > 0] ▷ element-wise mask
55. η̄<sup>(k)</sup> ← m<sup>(k)</sup> ⊙ (σ̄<sup>(k)</sup> / (2σ<sup>(k)</sup>)) ▷ Safe when some η_t = 0 (e.g., boundary x_t = 0): set η̄_t = 0 instead of forming 0/0.
56. **end for**
57. **return** Q̄, Ū_raw, V̄, η̄, S̄_init (reshape chunk grads back to length L).

## F Falcon-2 Parallel Implementation

This appendix details the parallel implementation of **Falcon-2** in the multi-head form used in our experiments and codebase. We write the derivation for a single head, the full multi-head attention (MHA) layer applies the same update independently to each head. Unless explicitly stated otherwise, the symbols d and dᵥ in this appendix therefore denote the per-head key/query feature dimension and value dimension, respectively. Within one head, Falcon-2 introduces column-wise adaptive learning rates η_t. This implies that every value channel j ∈ {1, . . . , dᵥ} follows a unique trajectory in the head-local state space, seemingly preventing the use of shared block-transition matrices.

However, we observe that while the update learning rate varies per column, the geometry of the updates is determined solely by the keys k_t, which are shared across all value channels within the head. By exploiting this structure, we can vectorize the chunk-wise recurrence while retaining per-dimension adaptivity.

### F.1 Per-Channel Dynamics and Shared Geometry

For one head, let S_t ∈ **R**<sup>d×dᵥ</sup> be the head-local state. The Falcon-2 update for the _j_-th column s_{t,j} is:

$$
\mathbf{s}_{t,j}=\mathbf{s}_{t-1,j}+\eta_{t,j}k_{t-1}\left(v_{t,j}-\langle k_{t-1},\mathbf{s}_{t-1,j}\rangle\right)=\left(I-\eta_{t,j}k_{t-1}k_{t-1}^\top\right)\mathbf{s}_{t-1,j}+\eta_{t,j}v_{t,j}k_{t-1}, \tag{F.1}
$$

where we assume η_{t,j} ≥ 0 so that √η_{t,j} is well-defined. This makes explicit that the rank-one update matrix I − η_{t,j}k_{t−1}k_{t−1}<sup>⊤</sup> depends on the per-channel step size η_{t,j}, which determines the chunk-local WY system. To parallelize this over a chunk of size C, we utilize the dual (Gram) formulation.

_No-ridge rank-one form._ For clarity, we present the no-ridge rank-one case (no explicit per-column decay factor). When ridge/weight decay is enabled in the main text, the unclamped _j_-th column update includes a scalar decay γ_{j,t} := 1 − λ_t η_{j,t}:

$$
\mathbf{s}_{t,j}=(\gamma_{t,j}I-\eta_{t,j}k_{t-1}k_{t-1}^\top)\mathbf{s}_{t-1,j}+\eta_{t,j}v_{t,j}k_{t-1},\qquad \gamma_{t,j}:=1-\lambda_t\eta_{t,j}.
$$

The implementation uses the clamped positive-decay version described below whenever this unclamped carry is not guaranteed positive. Since each value channel evolves independently, this decay can be removed by a channel-wise cumulative rescaling (equivalently, right-multiplying S_t by a diagonal matrix of inverse cumulative decays), reducing back to the no-ridge rank-one form; cf. Appendix G for the shared-decay special case.

_Expanded edit decomposition._ Expanding the compact main-text update gives

$$
\mathbf{S}_t=\mathbf{S}_{t-1}\left(\mathbf{I}_{d_v}-\lambda_t\,\mathrm{Diag}(\boldsymbol{\eta}_t)\right)-x_t\left(x_t^\top\mathbf{S}_{t-1}\,\mathrm{Diag}(\boldsymbol{\eta}_t)\right)+x_t(\boldsymbol{\eta}_t\odot\mathbf{y}_t)^\top.
$$

This isolates the per-column right-multiplicative shrinkage from the feature-direction edit, but it is algebraically identical to the compact update in the main text.

_Shared Gram Matrix._ Let K ∈ **R**<sup>d×C</sup> be the matrix of (shifted) write keys in the current chunk. The core correlation structure is given by the Gram matrix G = K<sup>⊤</sup>K ∈ **R**<sup>C×C</sup>. Crucially, G is independent of the value dimension dᵥ and needs to be computed only once per chunk. For channel-wise step sizes, the actual triangular system differs per channel via a simple element-wise modulation of this shared base Gram.

_Batched Triangular Solve._ The variations in per-channel step sizes η_{t,j} modulate this Gram matrix. For each channel j, the implicit system matrix L_j for the WY representation is:

$$
L_j=\mathrm{tril}\left(G\odot(\sqrt{\eta_j}\sqrt{\eta_j}^\top),-1\right)+I_C, \tag{F.2}
$$

where √η_j ∈ **R**<sup>C</sup> is the vector of step-size square-roots for channel j over the chunk, and ⊙ denotes element-wise multiplication (broadcasting). Equivalently, letting U_j := K diag(√η_j), we have

$$
G_j:=U_j^\top U_j=G\odot(\sqrt{\eta_j}\sqrt{\eta_j}^\top),\qquad L_j=\mathrm{tril}(G_j,-1)+I_C.
$$

Because the chunk size C is typically small (e.g., C = 64 or 128), we can efficiently perform a batched triangular solve over the batch dimension dᵥ.

### F.2 Chunk-Parallel Algorithm

Algorithm 1 gives the single-head chunk-wise forward pass in a form directly parallel to the scalar-step-size WY kernel in Appendix E, but batched over value channels and written with the positive-decay renormalization used in the implementation. When λ_t = 0, the decay factors are identically one, and the algorithm reduces to the no-ridge rank-one WY/Gram kernel. The only difference from the shared-step-size case is that the unit-lower-triangular system L_j is channel-dependent (via η_{:,j}), so the single residual solve is carried out in batch over j ∈ {1, . . . , dᵥ}.

**Chunk read/write formulas.** Let S_in ∈ **R**<sup>d×dᵥ</sup> be the incoming state for one head in a chunk, and let K, Q ∈ **R**<sup>d×C</sup> and V ∈ **R**<sup>C×dᵥ</sup> be the chunk keys, queries, and values (with causal read-after-write ordering inside the chunk). Define layout convention: inside a chunk, we use the feature-major (column-major) layout K, Q ∈ **R**<sup>d×C</sup> with tokens along columns. Concretely, if K<sup>(m)</sup>, Q<sup>(m)</sup> ∈ **R**<sup>C×d</sup> are the standard time-major slices for chunk m, then we set K := K<sup>(m)</sup><sup>⊤</sup> and Q := Q<sup>(m)</sup><sup>⊤</sup>. We keep V ∈ **R**<sup>C×dᵥ</sup> time-major, and similarly η ∈ **R**<sup>C×dᵥ</sup> for per-channel step sizes.

$$
G:=K^\top K\in\mathbb{R}^{C\times C},\qquad M:=\mathrm{tril}(Q^\top K,0)\in\mathbb{R}^{C\times C},\qquad H:=Q^\top S_{\mathrm{in}}\in\mathbb{R}^{C\times d_v},
$$

and the projected incoming state P := K<sup>⊤</sup>S_in ∈ **R**<sup>C×dᵥ</sup>. With per-channel step sizes η ∈ **R**<sup>C×dᵥ</sup> and Σ := √η, define for each channel j the unit-lower-triangular

$$
L_j:=I_C+\mathrm{tril}\left(G\odot(\Sigma_{:,j}\Sigma_{:,j}^\top),-1\right).
$$

Throughout we include the diagonal (read-after-write) via tril(·, 0).

_Unscaled scores._ Note that M is intentionally formed with the unscaled keys K. All √η factors are absorbed into the coefficient matrix B below; equivalently, for each channel j, M_{Σ_{:,j}⊙·} = tril(Q<sup>⊤</sup>K diag(Σ_{:,j}), 0)(·).

_One-TriSolve reduction._ A two-path implementation would solve

$$
a_j:=L_j^{-1}\left(\Sigma_{:,j}\odot V_{:,j}\right),\qquad c_j:=L_j^{-1}\left(\Sigma_{:,j}\odot P_{:,j}\right),
$$

and then form B_{:,j} = Σ_{:,j} ⊙ (a_j − c_j). Because both paths share the same L_j, linearity gives the exact merged solve

$$
\tilde{b}_j:=L_j^{-1}\left(\Sigma_{:,j}\odot(V_{:,j}-P_{:,j})\right),\qquad B_{:,j}:=\Sigma_{:,j}\odot\tilde{b}_j.
$$

This is the form used throughout the paper. It is algebraically identical to the older two-solve decomposition, but removes one batched TriSolve per chunk in the forward pass. The chunk outputs and chunk-exit state are then

$$
O=H+MB\in\mathbb{R}^{C\times d_v},\qquad S_{\mathrm{out}}=S_{\mathrm{in}}+KB\in\mathbb{R}^{d\times d_v}.
$$

_Pseudocode._ Algorithm 1 in the main text gives the single consolidated one-TriSolve forward pass; this appendix focuses on the derivation and complexity.

_Efficiency Analysis._ Per chunk, forming the shared Gram and score matrices costs O(dC<sup>2</sup>) for K<sup>⊤</sup>K and Q<sup>⊤</sup>K. Constructing the channel-specific systems {L_j} and performing the single batched residual solve cost O(dᵥC<sup>2</sup>). Materializing the chunk outputs via MB also costs O(dᵥC<sup>2</sup>), and the chunk-exit state update KB costs O(d dᵥ C). Relative to the older two-solve presentation, the asymptotic complexity is unchanged, but the dominant forward triangular-solve count drops from two to one per chunk. Compared to a naive per-channel implementation that would require explicit d × d operators per value dimension, this confines the rate-dependence to small C × C systems. Nevertheless, the O(dᵥC<sup>2</sup>) terms can still be substantial for large dᵥ, motivating the shared-dynamics Falcon variant in Appendix G.

_Including ridge/weight decay (λ_t > 0)._ The main-text Algorithm 1 already includes the λ_t > 0 path. Algebraically, the decayed recurrence is reduced to the no-ridge rank-one WY/Gram kernel by a channel-wise cumulative rescaling. With per-channel step sizes η_{t,j} and scalar ridge λ_t, the _j_-th column evolves as

$$
\mathbf{s}_{t,j}=\left((1-\lambda_t\eta_{t,j})I-\eta_{t,j}k_{t-1}k_{t-1}^\top\right)\mathbf{s}_{t-1,j}+\eta_{t,j}v_{t,j}k_{t-1}.
$$

For the unclamped derivation, define the per-channel decay γ_{t,j} := 1 − λ_t η_{t,j} and cumulative products c_{0,j} := 1, c_{t,j} := ∏*{s=1}<sup>t</sup> γ*{s,j}, and D_t := Diag(c_{t,1}, . . . , c_{t,dᵥ}). In the implemented log-space path, γ_{t,j} is replaced by the clamped positive carry defined in the note below. Then the column-wise rescaled state S̃_t := S_t D_t<sup>−1</sup> satisfies a no-ridge rank-one recurrence:

$$
\tilde{\mathbf{s}}_{t,j}=\left(I-\tilde{\eta}_{t,j}k_{t-1}k_{t-1}^\top\right)\tilde{\mathbf{s}}_{t-1,j}+\tilde{\eta}_{t,j}\tilde{v}_{t,j}k_{t-1},\qquad \tilde{\eta}_{t,j}:=\eta_{t,j}/\gamma_{t,j},\qquad \tilde{v}_{t,j}:=v_{t,j}/c_{t-1,j}.
$$

Equivalently, the chunk kernel runs the no-ridge rank-one WY/Gram equations on the rescaled variables η̃ and Ṽ (working in the S̃ domain), and then recovers the original outputs and state by O_t = Õ_t D_t and S_t = S̃_t D_t (i.e., element-wise multiplication by c_{t,j} on each channel).

**Log-space note.** First form α_{t,j} := λ_t η_{t,j}, clamp α_{t,j} ← min(α_{t,j}, 1 − ε_γ), and then compute log γ_{t,j} = log1p(−α_{t,j}) in fp32 so that γ_{t,j} > 0. In chunk-wise kernels, do not form global products c_{t,j} (or exp(±ζ_{t,j})) over the full sequence; instead, reset the log-prefix at each chunk boundary and use only chunk-local prefixes (Algorithm 1).

**Main-text algorithm.** The consolidated positive-decay pseudocode appears in Algorithm 1; no separate no-ridge rank-one pseudocode is needed because setting λ_t = 0 makes all local decay prefixes equal to one.

## G Falcon with Shared Dynamics

Appendix F derives the full per-channel Falcon-2 parallelization. That formulation is expressive but requires a distinct step-size trajectory for every value channel j ∈ {1, . . . , dᵥ}.

This creates a computational bottleneck: the implicit inverse matrix T (or the Cholesky factor L) depends on the learning rates. Consequently, the full Falcon-2 requires solving dᵥ distinct triangular systems of size C × C for every chunk. Although dᵥ denotes the per-head value dimension in this appendix, the aggregate number of value channels over heads can be large, which prevents the use of a single efficient block solve and leads to high memory bandwidth usage.

In this section, we introduce **Falcon-1**, a hardware-efficient variant that enforces a shared adaptive learning rate across all value channels. This constraint reduces the number of distinct C × C triangular systems that must be constructed from dᵥ to 1, enabling a single multi-right-hand-side triangular solve per chunk while keeping the per-step rank-one dynamics shared across value channels. This shared-dynamics reduction is orthogonal to head factorization: in the practical MHA setting used here, one first applies the per-head factorization and then decides whether the step-size dynamics inside each head are full (per value channel) or shared.

Asymptotically, applying the state update still costs O(d dᵥ C) and solving a triangular system with dᵥ right-hand sides costs O(dᵥC<sup>2</sup>). The primary savings come from eliminating the need to construct and factor dᵥ distinct C × C systems: Falcon-1 uses one shared system per chunk and a single high-throughput solve with many right-hand sides.

### G.1 Scalar versus Vector Step Sizes

In the full Falcon-2, the state update is driven by a vector rate η_t ∈ **R**<sup>dᵥ</sup>. In Falcon-1, we constrain this to a scalar η_t ∈ **R**, derived from the global energy of the write feature x_t:

$$
\eta_t=\frac{\beta_t}{\|\mathbf{x}_t\|_2^2+\lambda_t+\varepsilon},\qquad \beta_t\in(0,2),\ \lambda_t\ge 0,\ \varepsilon\ge 0, \tag{G.1}
$$

where β_t is a learnable scalar NLMS gain, λ_t is the ridge coefficient (default λ_t > 0), and ε is a small stabilizer (cf. Eq. (3.4)). The autoregressive update rule for the state matrix S_t ∈ **R**<sup>d×dᵥ</sup> simplifies to:

$$
\mathbf{S}_t=\underbrace{\left((1-\eta_t\lambda_t)I-\eta_t\mathbf{x}_t\mathbf{x}_t^\top\right)}_{A_t}\mathbf{S}_{t-1}+\eta_t\mathbf{x}_t\mathbf{v}_t^\top,\qquad \gamma_t^{\mathrm{raw}}:=1-\eta_t\lambda_t. \tag{G.2}
$$

Crucially, the transition matrix A_t is now _shared_ across all columns of S_t. This implies that while different features store different contents (values), they share the same dynamics (write/forget speeds).

_Including weight decay._ Falcon-2 uses λ_t > 0 by default, inducing the unclamped shrinkage factor γ_t<sup>raw</sup> := 1 − η_t λ_t. For the log-space reduction below, we require a positive carry γ_t > 0 (equivalently, the realized decay fraction must be < 1). Under our default RMSNorm scaling (so ‖x_t‖<sub>2</sub><sup>2</sup> ≈ d) and λ_t ∈ [0, 1], Eq. (G.1) implies η_t λ_t ≲ β_t/(d + 1) < 1 and therefore γ_t ∈ (0, 1] automatically away from the boundary sentinel. More generally (and in finite precision), we clamp the decay fraction α_t := η_t λ_t as α_t ← min(α_t, 1 − ε_γ), i.e. γ_t ← max(1 − η_t λ_t, ε_γ), so that γ_t ≥ ε_γ > 0. For the identity-feature Falcon setting, one may realize the boundary no-op via k_0 = 0 and hence x_1 = 0; in the general kernelized setting, the mathematically correct convention is imposed directly as x_1 := 0. We take η_1 = 0 and γ_1 = 1 (no write/decay), matching the main-text convention that updates start at t = 2. Because γ_t is a scalar, one can reduce the decayed recurrence to the no-ridge rank-one case by rescaling. Let c_0 := 1 and c_t := ∏_{r=1}<sup>t</sup> γ_r, and define S̃_t := S_t/c_t (so under read-after-write, reads satisfy o_t = c_t õ_t). Then the decayed update is equivalent to running the no-ridge rank-one WY kernels on

$$
\tilde{\eta}_t:=\eta_t/\gamma_t,\qquad \tilde{\mathbf{v}}_t:=\mathbf{v}_t/c_{t-1},
$$

and rescaling outputs by c_t. Algorithms 8-9 implement this reduction explicitly.

_Numerical stability._ The algebraic reduction to the no-ridge rank-one WY kernels rescales targets by the inverse cumulative decay, ṽ_t = v_t/c_{t−1} with c_t = ∏*{r≤t} γ_r. While correct in exact arithmetic, in finite precision c_t may become extremely small when γ_t is noticeably below 1, making c*{t−1}<sup>−1</sup> = exp(−ζ_{t−1}) overflow and yielding ∞× 0 patterns (and NaNs) when rescaling back by exp(ζ_t).

_Stable chunk-local renormalization._ To avoid ever forming exp(±ζ_t) over the full sequence, our implementation performs the same reduction within each WY chunk of length C. For a chunk [a, b] (where b = a + C − 1), define local log-prefix decays u_0 := 0 and u_i := ∑*{r=0}<sup>i−1</sup> log γ*{a+r} for i = 1, . . . , C, with δ_i := exp(u_i). We run the no-ridge rank-one WY kernel on the rescaled values v̂_{a+i−1} := v_{a+i−1} exp(−u_{i−1}) = v_{a+i−1}/δ_{i−1} and step sizes η̂_t := η_t/γ_t (compute log γ_t = log1p(−α_t) in fp32 with α_t := min(η_t λ_t, 1 − ε_γ), then η̂_t = η_t exp(−log γ_t)). Outputs and the chunk-exit state are rescaled back by the forward local decays: o_{a+i−1} = δ_i ô_{a+i−1} and Ŝ_b = δ_C Ŝ_b. This is algebraically equivalent to the global reduction but bounds exponentials by O(C) rather than O(L).

### G.2 Shared-WY Parallelization

Falcon-1 uses a single scalar step size η_t shared across all value channels. Consequently, within each chunk, the WY factors are shared across columns of S: the per-chunk system matrix L<sup>(k)</sup> is identical for all dᵥ columns. This is precisely the setting of Appendix E (no-ridge rank-one, λ_t = 0), where the WY implementation yields one unit-lower-triangular matrix L<sup>(k)</sup> ∈ **R**<sup>C×C</sup> per chunk and, after merging the write and history paths into a single residual right-hand side, one standard multi-RHS triangular solve with dᵥ right-hand sides.

_Forward/backward reuse._ With shared dynamics, the chunk-parallel attention forward pass is exactly Algorithm 6 and the backward pass through the WY machinery is Algorithm 7. The only additional ingredient in Falcon-1 is that the step size η_t is not a free input: it is produced by the NLMS normalization

$$
\eta_t=\frac{\beta_t}{\|\mathbf{x}_t\|_2^2+\lambda_t+\varepsilon},\qquad \mathbf{x}_t:=\phi(k_{t-1})\text{ is the shifted write feature}, \tag{G.3}
$$

and the default λ_t > 0 introduces the additional scalar pathway γ_t = 1 − η_t λ_t. Backpropagation therefore includes chain-rule steps through both η_t and the cumulative decay c_t (Algorithm 9).

### G.3 Forward and Backward Algorithms

_Forward._ Compute (η_t, log γ_t) (with clamping) and run the single-solve no-ridge rank-one WY kernel on chunk-locally renormalized inputs: within each chunk compute local prefixes u_i and δ_i = exp(u_i), use η̂_t = η_t/γ_t and v̂_t = v_t/δ_{i−1} inside that chunk, and rescale outputs/state by δ_i (Algorithm 8).

**Algorithm 8** Falcon-1 (Forward)

**Require:** Shifted write features x ∈ **R**<sup>L×d</sup> (boundary x_1 = 0), queries Q ∈ **R**<sup>L×d</sup>, values V ∈ **R**<sup>L×dᵥ</sup>, gains β ∈ (0, 2)<sup>L</sup>, ridge λ ∈ **R**<sup>L</sup>_{≥0}, stabilizer ε > 0, clamp ε_γ > 0, dummy ε_η > 0, chunk size C (assume C | L), initial state S_init.

**Ensure:** Outputs O for the decayed recurrence with η_t = β_t/(‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε), α_t := min(η_t λ_t, 1 − ε_γ), and γ_t := 1 − α_t > 0. If the clamp is active, the shrinkage path corresponds to the effective coefficient α_t/η_t for η_t > 0.

1. Compute η_1 ← 0, and for t ≥ 2: d_t ← ‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε, η_t ← β_t/d_t (fp32 for norms/ratios).
2. α_t<sup>raw</sup> ← η_t λ_t, α_t ← min(α_t<sup>raw</sup>, 1 − ε_γ) for t ≥ 2.
3. log γ_1 ← 0 and for t ≥ 2: log γ_t ← log1p(−α_t) (fp32), γ_t ← exp(log γ_t).
4. η̂_1 ← ε_η (dummy; no effect since x_1 = 0), and for t ≥ 2: η̂_t ← η_t/γ_t = η_t exp(−log γ_t).
5. Partition into M = L/C chunks [a_k, b_k] = [(k−1)C+1, kC]. Set S_in ← S_init.
6. **for** k = 1, . . . , M **do**
7. a ← a_k, b ← b_k.
8. u_0 ← 0 ▷ Local log-prefix decays inside the chunk
9. **for** i = 1, . . . , C **do**
10. u_i ← u_{i−1} + log γ_{a+i−1}, δ_i ← exp(u_i) ▷ fp32
11. **end for**
12. V̂_{a+i−1} ← V_{a+i−1} exp(−u_{i−1}) for i = 1, . . . , C ▷ v̂ = v/δ_{i−1}
13. Run the single-solve no-ridge rank-one WY kernel on the length-C sequence (x_{a:b}, Q_{a:b}, V̂_{a:b}, η̂_{a:b}) with init S_in (Algorithm 6 with L = C), producing (Ô_{a:b}, Ŝ_out).
14. O_{a+i−1} ← δ_i Ô_{a+i−1} for i = 1, . . . , C.
15. S_in ← δ_C Ŝ_out ▷ Propagate original chunk-exit state
16. **end for**
17. **return** O.

_Backward._ Algorithm 7 provides gradients for the one-solve no-ridge rank-one kernel while treating (x, η) as independent. Falcon additionally backpropagates through the NLMS map η_t = β_t/(‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε) and through the chunk-local log-decay renormalization (the local prefixes u_i and δ_i) used to handle γ_t (Algorithm 9).

**Algorithm 9** Falcon-1 (Backward)

**Require:** Upstream gradient Ō, chunk-local caches from Algorithm 8 for each chunk k: local prefixes {u_i, δ_i}_{i=0}<sup>C</sup>, log γ_{a_k:b_k}, (η, β, λ), clamp mask m_t = 𝕀[η_t λ_t < 1 − ε_γ], and WY caches from running the no-ridge rank-one kernel on (x_{a_k:b_k}, Q_{a_k:b_k}, V̂_{a_k:b_k}, η̂_{a_k:b_k}).

**Ensure:** Gradients (Q̄, x̄, V̄, β̄, λ̄, S̄_init).

1. Initialize all gradients to zero. Set boundary S̄_in<sup>(M+1)</sup> ← 0.
2. **for** k = M, . . . , 1 **do** ▷ reverse over chunks
3. a ← a_k, b ← b_k.
4. Initialize ū_i ← 0 for i = 0, . . . , C, log γ̄_t ← 0 and η̄_t ← 0 for t = a, . . . , b.
5. ▷ Unscale outputs: O_t = δ_i Ô_t
6. **for** t = a, . . . , b **do**
7. i ← t − a + 1
8. Ô̄_t ← δ_i Ō_t
9. ū_i += ⟨Ô̄_t, Ô_t⟩ ▷ ∂δ_i/∂u_i = δ_i
10. **end for**
11. ▷ Boundary: next chunk sees S_in<sup>(k+1)</sup> = δ_C Ŝ_out
12. Ŝ̄_out ← δ_C S̄_in<sup>(k+1)</sup>
13. ū_C += ⟨Ŝ̄_out, Ŝ_out⟩
14. Run the no-ridge rank-one WY backward on this length-C chunk (Algorithm 7 with L = C), using upstream (Ô̄_{a:b}, Ŝ̄_out), to obtain (Q̄_{a:b}, x̄_{a:b}, V̂̄_{a:b}, η̂̄_{a:b}, S̄_in<sup>(k)</sup>).
15. ▷ Unscale values: V̂_t = V_t exp(−u_{i−1})
16. **for** t = a, . . . , b **do**
17. i ← t − a + 1
18. s ← exp(−u_{i−1})
19. V̄_t += s V̂̄_t
20. ū_{i−1} += −⟨s V̂̄_t, V_t⟩
21. **end for**
22. ▷ Unscale step sizes: η̂_t = η_t exp(−log γ_t)
23. **for** t = max(a, 2), . . . , b **do**
24. g<sup>−1</sup> ← exp(−log γ_t)
25. η̄_t += g<sup>−1</sup> η̂̄_t
26. log γ̄_t += −(η_t g<sup>−1</sup>) η̂̄_t
27. **end for**
28. ▷ Backprop local prefix sums: u_i = u_{i−1} + log γ_{a+i−1}
29. **for** i = C **down to** 1 **do**
30. t ← a + i − 1
31. **if** t ≥ 2 **then**
32. log γ̄_t += ū_i
33. **end if**
34. ū_{i−1} += ū_i
35. **end for**
36. ▷ Backprop log γ_t = log1p(−α_t) with α_t = min(η_t λ_t, 1 − ε_γ)
37. **for** t = max(a, 2), . . . , b **do**
38. ᾱ_t ← −exp(−log γ_t) log γ̄_t
39. ᾱ_t ← m_t ᾱ_t ▷ zero gradient when clamped
40. η̄_t += λ_t ᾱ_t
41. λ̄_t += η_t ᾱ_t
42. **end for**
43. ▷ Backprop η_t = β_t/(‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε)
44. **for** t = max(a, 2), . . . , b **do**
45. d_t ← ‖x_t‖<sub>2</sub><sup>2</sup> + λ_t + ε
46. β̄_t += η̄_t/d_t
47. d̄_t ← −β_t η̄_t/d_t<sup>2</sup>
48. x̄_t += 2 d̄_t x_t
49. λ̄_t += d̄_t
50. **end for**
51. ▷ Boundary constants η̂_1 := ε_η and log γ_1 := 0 carry no gradient.
52. **end for**
53. **return** (Q̄, x̄, V̄, β̄, λ̄, S̄_init) with S̄_init = S̄_in<sup>(1)</sup>.

### G.4 Complexity Analysis

Table 4 summarizes the per-chunk costs. The residual formulation removes one forward TriSolve per chunk in both Falcon-2 and Falcon-1 kernels, but Falcon-1 retains the larger practical gain because it also shares the system build across all value channels. Sharing the dynamics therefore eliminates the rate-dependent system construction overhead that scales as O(dᵥC<sup>2</sup>) in the full Falcon-2 (building/factorizing dᵥ distinct C × C triangular systems). The remaining triangular solve still scales as O(dᵥC<sup>2</sup>) because the state has dᵥ columns, but it is a single highly optimized multi-RHS solve, which is substantially more GPU-friendly in practice.

**Table 4** Complexity per Chunk (chunk size C, feature dim d, value dim dᵥ).

| Component                           | Falcon-2 (Full)    | Falcon-1           |
| ----------------------------------- | ------------------ | ------------------ |
| Gram Matrix                         | O(dC<sup>2</sup>)  | O(dC<sup>2</sup>)  |
| **Rate-dependent system build (L)** | O(dᵥC<sup>2</sup>) | O(C<sup>2</sup>)   |
| **Forward residual TriSolve**       | O(dᵥC<sup>2</sup>) | O(dᵥC<sup>2</sup>) |
| State update / output projection    | O(d dᵥ C)          | O(d dᵥ C)          |

Falcon-1 removes the need to construct and factor dᵥ distinct C × C systems by enforcing shared dynamics. After the residual merge, the remaining forward solve is a single high-throughput multi-RHS triangular solve, which is substantially more GPU-friendly in practice.

## H Falcon-3 ParallelFlow Implementation

Falcon-3 uses a sliding regression window of size B, which turns the rank-one DeltaNet-style update into a rank-B affine recurrence. To train this recurrence without materializing dense state-transition matrices or scanning token by token, we use the ParallelFlow framework [8].

This appendix states the chunk map used in the scan, summarizes the low-rank controlled-differential-equation view, and maps the Falcon-3 update to the `tensorInv` solve used in Algorithm 3.

_Mask conventions._ Within `tensorInv`, we use a block-strict-causal mask over (time, rank) pairs, so same-time rank components do not interact, and every residual is evaluated at the pre-update state S_{t−1}. Output materialization then uses an inclusive block-causal mask to implement read-after-write inside each chunk.

### H.1 Affine Chunk Map

To make the scan claim explicit, define for chunk k

$$
M^{(k)}:=\delta_C^{(k)}\left(I_{d_x}+A^{(k)}W^{(k)}\right),\qquad b^{(k)}:=\delta_C^{(k)}A^{(k)}U^{(k)}.
$$

Then the boundary update is the affine map

$$
S_{\mathrm{in}}^{(k+1)}=M^{(k)}S_{\mathrm{in}}^{(k)}+b^{(k)}.
$$

These chunk maps compose associatively,

$$
(M_2,b_2)\circ(M_1,b_1)=(M_2M_1,\ M_2b_1+b_2),
$$

so Phase 2 of Algorithm 3 may be implemented either as the simple sequential loop shown in the main text or as an associative scan over chunk maps.

### H.2 Matrix-Valued CDEs and Low-Rank Drivers

Standard linear recurrences can be viewed as discretizations of a continuous-time process. Let S_t ∈ **R**<sup>d×dᵥ</sup> be the hidden state. We adopt the left-multiplicative convention and model its evolution as a matrix-valued CDE driven by ω and ξ:

$$
dS_t=d\omega_t S_t+d\xi_t, \tag{H.1}
$$

where ω_t ∈ **R**<sup>d×d</sup> and ξ_t ∈ **R**<sup>d×dᵥ</sup> are matrix-valued paths. The solution over an interval [s, t] factors through a linear propagator (flow) P_{t←s}:

$$
S_t=P_{t\leftarrow s}S_s+\int_s^t P_{t\leftarrow r}\,d\xi_r,\qquad\text{where }P_{t\leftarrow s}=I+\int_s^t d\omega_r P_{r\leftarrow s}. \tag{H.2}
$$

This decomposition separates the temporal dynamics (P) from the computation. ParallelFlow parallelizes this by partitioning the sequence into chunks [t_{k−1}, t_k]. The system computes local propagators and accumulated input injections for each chunk in parallel, then links them via a global associative scan.

_Transpose-equivalent form._ ParallelFlow is often written after transposing the state. Defining Ŝ_t := S_t<sup>⊤</sup> ∈ **R**<sup>dᵥ×d</sup>, the same low-rank update becomes the shared-right-factor recurrence

$$
\hat{S}_{t+1}=\hat{S}_t+\hat{S}_tB_tA_t^\top+\tilde{B}_tA_t^\top.
$$

Transposing back yields the shared-left-factor form

$$
S_{t+1}=S_t+A_tB_t^\top S_t+A_t\tilde{B}_t^\top.
$$

We use the shared-left-factor form throughout this appendix because the sliding regression update naturally shares the window matrix of write features.

_Low-Rank Drivers._ The core difficulty lies in computing the propagator P_{s→t}, which is typically an expensive matrix ODE. However, efficient computation is possible if the drivers possess a low-rank structure. We assume rank-R drivers with a shared left factor:

$$
d\omega_t=\vec{A}_t\vec{B}_t^\top dt,\qquad d\xi_t=\vec{A}_t\vec{\tilde{B}}_t^\top dt, \tag{H.3}
$$

with A⃗_t, B⃗_t ∈ **R**<sup>d×R</sup> and B̃⃗_t ∈ **R**<sup>dᵥ×R</sup>. This structure allows for an efficiently computable, compact representation of the flow. For discrete tokens, under a forward-Euler discretization (with the step size absorbed into B⃗, B̃⃗, equivalently ∆t = 1), the update becomes:

$$
S_{t_{k+1}}=S_{t_k}+\vec{A}_{t_k}\vec{B}_{t_k}^\top S_{t_k}+\vec{A}_{t_k}\vec{\tilde{B}}_{t_k}^\top. \tag{H.4}
$$

_The `tensorInv` Algorithm._ Solving this low-rank system over a chunk of length L_c can be reduced to a Triangular Tensor Inversion. Let C ∈ **R**<sup>(L_c×R)×(L_c×R)</sup> be a tensor representing causal interactions between rank-components. For indices s, t ∈ {1, . . . , L_c} and ranks i, j ∈ {1, . . . , R}:

$$
[\mathcal{C}]_{t,i}^{s,j}=\delta_{s,t}\delta_{i,j}-\mathbb{I}(s<t)\left[\vec{B}_t^\top\vec{A}_s\right]_{i,j}. \tag{H.5}
$$

Cirone and Salvi [8] shows that the propagator can be computed by applying the structured inverse tensor D = C<sup>−1</sup> under the tensor-contraction product, thereby avoiding explicit dense dₓ × dₓ chunk propagators. In our setting, the computation is governed by an (L_cR) × (L_cR) structured causal solve together with matrix multiplications involving dₓ and dᵥ; the compressed asymptotic O(L_c<sup>2</sup>R + d) is therefore misleading here because it hides the dominant dimension-dependent terms.

_`tensorInv` outputs (the objects used in Algorithm 3)._ In practice, we do not materialize the full inverse tensor D. Instead, ParallelFlow applies C<sup>−1</sup> to two right-hand sides corresponding to the low-rank drivers. For a chunk of length L_c and rank R, stack (flatten time×rank) the discrete drivers as

$$
\vec{A}\in\mathbb{R}^{d_x\times(L_cR)},\qquad \vec{B}\in\mathbb{R}^{d_x\times(L_cR)},\qquad \vec{\tilde{B}}\in\mathbb{R}^{d_v\times(L_cR)}.
$$

Let M⃗ ∈ {0, 1}<sup>(L_cR)×(L_cR)</sup> denote the strictly-causal block mask that is 1 for interactions from earlier times s < t and 0 otherwise; equivalently, in (t, i) indexing it is exactly the indicator I(s < t) used in the definition of C above. In particular, after flattening time×rank, same-time rank components do not interact inside the triangular solve. Then the chunk-local triangular system can be written compactly as

$$
\mathcal{C}=\mathrm{Id}-\vec{M}\odot(\vec{B}^\top\vec{A}),
$$

and the two solves returned by `tensorInv` are

$$
\vec{W}:=\mathcal{C}^{-1}\vec{B}^\top\in\mathbb{R}^{(L_cR)\times d_x},\qquad \vec{U}:=\mathcal{C}^{-1}\vec{\tilde{B}}^\top\in\mathbb{R}^{(L_cR)\times d_v}. \tag{H.6}
$$

We denote these solutions by

$$
(\vec{W},\vec{U})=\texttt{tensorInv}(\vec{A},\vec{B},\vec{\tilde{B}}).
$$

Given an incoming chunk-boundary state S_in ∈ **R**<sup>dₓ×dᵥ</sup>, define Z⃗ := U⃗ + W⃗S_in ∈ **R**<sup>(L_cR)×dᵥ</sup>. Then the chunk-exit state is

$$
S_{\mathrm{out}}=S_{\mathrm{in}}+\vec{A}\vec{Z}, \tag{H.7}
$$

which is the form used by Algorithm 3 (with the additional scalar decay γ_t handled there via chunk-local renormalization).

### H.3 Mapping Falcon-3 to ParallelFlow

We now explicitly map the **Falcon-3** (Sliding Regression) update rule derived in Section 4 to this low-rank CDE framework.

_The Falcon-3 Recurrence._ Recall the mini-batch update with window size B (ignoring the scalar decay γ_t = 1 − η_t λ_t, which our chunked implementations handle via the same chunk-local log-decay renormalization used throughout):

$$
S_t=\underbrace{\left(I-\eta_t\bar{C}_t^{(B)}\right)}_{\text{Transition Matrix}}S_{t-1}+\underbrace{\eta_t\bar{N}_t^{(B)}}_{\text{Input Injection}}=\left(I-\frac{\eta_t}{B_t}\sum_{j\in I_t}x_jx_j^\top\right)S_{t-1}+\frac{\eta_t}{B_t}\sum_{j\in I_t}x_jv_j^\top, \tag{H.8}
$$

where B_t := |I_t| ≤ B, x_j := ϕ(k_{j−1}) is the shifted write feature, C̄_t<sup>(B)</sup> := C_t<sup>(B)</sup>/B_t, and N̄_t<sup>(B)</sup> := N_t<sup>(B)</sup>/B_t. The unkernelized case has ϕ equal to the identity.

_Identification of Drivers._ To match the fixed-rank `tensorInv` kernel used in Algorithm 3, we zero-pad every active window to width B. Let I_t = {j | max(2, t − B + 1) ≤ j ≤ t}, let B_t := |I_t| ≤ B, and enumerate I_t increasingly as (j_1, . . . , j_{B_t}). Define the padded write-feature and value blocks

$$
\vec{\tilde{X}}_t=\begin{bmatrix}x_{j_1}&x_{j_2}&\ldots&x_{j_{B_t}}&0&\ldots&0\end{bmatrix}\in\mathbb{R}^{d_x\times B}, \tag{H.9}
$$

$$
\vec{\tilde{V}}_t=\begin{bmatrix}v_{j_1}&v_{j_2}&\ldots&v_{j_{B_t}}&0&\ldots&0\end{bmatrix}\in\mathbb{R}^{d_v\times B}, \tag{H.10}
$$

where padded columns are zero. Then, for t ≥ 2,

$$
\bar{C}_t^{(B)}=\frac{1}{B_t}\vec{\tilde{X}}_t\vec{\tilde{X}}_t^\top,\qquad \bar{N}_t^{(B)}=\frac{1}{B_t}\vec{\tilde{X}}_t\vec{\tilde{V}}_t^\top,
$$

since the padded columns vanish identically. Substituting into Eq. (H.8) yields the canonical left-multiplicative low-rank form

$$
S_t=S_{t-1}+\underbrace{\left(\frac{\eta_t}{B_t}\vec{\tilde{X}}_t\right)}_{\vec{A}_t}\underbrace{(-\vec{\tilde{X}}_t^\top)}_{\vec{B}_t^\top}S_{t-1}+\underbrace{\left(\frac{\eta_t}{B_t}\vec{\tilde{X}}_t\right)}_{\vec{A}_t}\underbrace{\vec{\tilde{V}}_t^\top}_{\vec{\tilde{B}}_t^\top},\qquad(t\ge 2). \tag{H.11}
$$

Thus the `tensorInv` kernel always uses the fixed rank parameter R = B after padding: A⃗_t = (η_t/B_t)X̃⃗_t ∈ **R**<sup>dₓ×B</sup>, B⃗_t = −X̃⃗_t ∈ **R**<sup>dₓ×B</sup>, B̃⃗_t = Ṽ⃗_t ∈ **R**<sup>dᵥ×B</sup>.

For the boundary step t = 1, we set A⃗_1 = 0 so the update is a strict no-op. As in the main text, the stacked triangular solve uses the block-strict-causal mask over (time, rank) pairs, so same-time padded-window columns do not interact, and every residual is still evaluated at the pre-update state S_{t−1}. In Algorithm 3, after the positive-decay renormalization of Eq. (4.16), one simply replaces η_t by η̂_t and rescales the entire step-t value block by the common factor (δ_{i−1}<sup>(k)</sup>)<sup>−1</sup> inside chunk k.

_Complexity._ Because the discrete Falcon-3 update is exactly a rank-B low-rank affine recurrence after padding (and may be viewed as a forward-Euler discretization of a corresponding CDE), we can utilize the `tensorInv` algorithm without approximation at the discrete level. For the small sliding windows used in our experiments (e.g., B = 4), the rank-B overhead is modest in practice and remains far cheaper than full O(L<sup>2</sup>) attention while avoiding dense dₓ × dₓ state propagation. This derivation shows that Falcon-3 can use chunk-parallel scan methods while retaining the sliding-window regressor update exactly at the discrete level.
