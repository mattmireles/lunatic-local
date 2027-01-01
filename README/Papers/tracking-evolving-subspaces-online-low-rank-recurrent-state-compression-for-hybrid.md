# Tracking Evolving Subspaces: Online Low-Rank Recurrent State Compression for Hybrid LLMs

> **Paper metadata**
>
> - **Authors:** Byeongho Yu, Juncheol Shin, Eunhyeok Park
> - **Venue/status:** arXiv preprint, under review
> - **Published:** arXiv 2026-12-17
> - **Identifier:** arXiv:2612.27979v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.27979v1)
> - **Ingest source:** `README/Papers/pdfs/tracking-evolving-subspaces-online-low-rank-recurrent-state-compression-for-hybrid-llms.pdf` ([PDF](https://arxiv.org/pdf/2612.27979v1))
> - **Source SHA-256:** `2dcdec365932f02917ec3613348409361d39fe8fcff3a91f8b5ad37f1cf91c95`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving](./sinkstate-on-the-fly-svd-of-recurrent-states-for-efficient-hybrid-llm-serving.md) — Distinguish compressed checkpoint storage from the live state used for updates.
- **Papers:** [DeltaLog: Deferred Materialization of Recurrent States for Linear Attention Decoding](./deltalog-deferred-materialization-of-recurrent-states-for-linear-attention-decoding.md) — cited in references (arXiv:2608.15533)

---

# Tracking Evolving Subspaces: Online Low-Rank Recurrent State Compression for Hybrid LLMs

Byeongho Yu<sup>1</sup> Juncheol Shin<sup>2</sup> Eunhyeok Park<sup>2</sup>

1Department of Computer Science and Engineering

2Graduate School of Artificial Intelligence

Pohang University of Science and Technology (POSTECH)

{bhyu418, jchshin, eh.park}@postech.ac.kr

## Abstract

Hybrid LLMs reduce KV cache memory by replacing many attention layers with recurrent layers. However, their fixed-size recurrent states still occupy substantial memory and incur significant memory traffic from repeated reads and writes during decoding, especially at large batch sizes. Although these states are low-rank at individual steps, we find that their dominant subspaces drift over time, making fixed or periodically refreshed compression bases less accurate. To address this, we propose **ReBasis**, a training-free method that tracks evolving subspaces at every token using only compressed state factors. By exploiting the scalar decay and rank-one structure of recurrent updates, ReBasis operates within at most _r_ +1 directions, computes the current token output before truncation, and restores rank _r_ without reconstructing the full recurrent state. Across five hybrid LLMs and six benchmarks, ReBasis reduces recurrent state memory by 4×–6.2× while largely preserving accuracy, even on long reasoning tasks where existing methods degrade substantially. Its fused GPU implementation accelerates recurrent state kernels by up to 5.7× and decode steps by up to 2.44×.

## 1 Introduction

As context lengths and batch sizes grow, the KV caches of softmax attention (Vaswani et al., 2017) impose an increasing memory burden on large language model (LLM) serving. Recent hybrid LLMs (Qwen Team, 2026c; Blakeman et al., 2025; Zhang et al., 2025) mitigate this cost by replacing many softmax attention layers with recurrent layers (Dao and Gu, 2024; Yang et al., 2025) that summarize past context in fixed-size states. However, these recurrent states can still occupy tens to hundreds of MiB per sequence, making their total memory footprint substantial at large batch sizes. Moreover, they must be read and written at every decoding step, generating memory traffic that can exceed weight traffic and become a major bandwidth bottleneck (Figure 1).

Prior studies have identified low-rank structure in recurrent states (Nazari and Rusch, 2026; Sun et al., 2026), suggesting an opportunity for low-rank compression of recurrent states. However, low rank at individual decoding steps does not guarantee that the same compression basis remains effective over time. We find that the dominant subspaces change little between adjacent tokens but gradually drift apart over longer horizons. As a result, even a fixed basis constructed from the entire trajectory leads to higher loss, while more frequent basis updates consistently reduce it. These findings indicate that per-token basis adaptation is important for accurate low-rank compression.

However, updating the compression basis at every token would be costly, as it required repeatedly reconstructing and decomposing the full recurrent state. We propose ReBasis, a training-free method that avoids this cost by exploiting a simple property of recurrent updates. In Gated DeltaNet (GDN; Yang et al., 2025) and Mamba2 (Dao and Gu, 2024), each update scales the existing state and adds a rank-one write, which can introduce at most one new direction. This means that an update to a rank-_r_ compressed state can be represented exactly using at most _r_ + 1 directions. ReBasis takes advantage of this property by temporarily adding the new direction, computing the current token output, and then retaining the best _r_ directions for the next step. By repeating this process, the compression basis naturally follows the changing state without ever reconstructing the full matrix. We further show that the resulting state approximations remain close to the per-step low-rank oracle despite successive truncations. Because each step operates only on small compressed factors, ReBasis achieves accurate per-token adaptation at low computational cost, reducing memory traffic and accelerating decoding.

We demonstrate that this structural advantage translates into practical gains by evaluating ReBasis on five GDN- and Mamba2-based hybrid LLMs across six reasoning, knowledge, and code benchmarks. ReBasis reduces recurrent state memory by 4×–6.2× while largely preserving accuracy, even on long reasoning tasks where existing compression methods degrade substantially. The reduced memory traffic also accelerates recurrent state kernels by up to 5.7× and decode steps by up to 2.44×.

Figure 1: (a) Memory traffic of the recurrent state per decode step. (b) Decode step time (RTX PRO 6000 Blackwell GPU). Dense: uncompressed FP32 recurrent states. Ours: ReBasis-r15 on Qwen, ReBasis-r7 on Nemotron.

## 2 Background: Recurrent State Updates and Memory Traffic

**Recurrent State Updates** Unlike softmax attention, which stores past keys and values explicitly, recurrent layers summarize past information in a fixed-size state matrix _S<sub>t</sub>_ ∈ ℝ<sup>_d<sub>k</sub>_×_d<sub>v</sub>_</sup> for each head. At each token, a key _k<sub>t</sub>_ ∈ ℝ<sup>_d<sub>k</sub>_</sup> and a value _v<sub>t</sub>_ ∈ ℝ<sup>_d<sub>v</sub>_</sup> update this state, while a query _q<sub>t</sub>_ ∈ ℝ<sup>_d<sub>k</sub>_</sup> reads from it. Although GDN is a linear-attention variant and Mamba2 is a state-space model, both can be expressed through the same recurrent update:

$$
S_t = \alpha_t S_{t-1} + k_t \delta_t^\top, \qquad o_t = S_t^\top q_t, \tag{1}
$$

where _α<sub>t</sub>_ ∈ (0, 1) controls how much of the previous state is retained, and _δ<sub>t</sub>_ ∈ ℝ<sup>_d<sub>v</sub>_</sup> determines the new information written to the state.

For Mamba2, _δ<sub>t</sub>_ = _v<sub>t</sub>_, so each update simply decays the previous state and adds the new key-value outer product. GDN instead uses a delta rule update that corrects the information already associated with the current key:

$$
\delta_t = \beta_t \left( v_t - \alpha_t S_{t-1}^\top k_t \right), \tag{2}
$$

where _β<sub>t</sub>_ controls the strength of the correction. Despite this difference, both architectures share a crucial property: scalar decay preserves the existing key-side subspace, while the rank-one write _k<sub>t</sub>δ<sub>t</sub>_<sup>⊤</sup> can introduce at most one new direction. This structure is central to understanding how recurrent state subspaces evolve and how they can be efficiently compressed.

**Recurrent State Memory Traffic** Although recurrent states have fixed size regardless of context length, they must be accessed at every decoding step. Let _m_<sub>s</sub> denote the recurrent state memory per sequence and _B_ the batch size. Reading and writing each state once per step incurs approximately 2_Bm_<sub>s</sub> of memory traffic, whereas weights can be reused across the batch, requiring approximately _m_<sub>weight</sub> under ideal weight reuse. Thus, recurrent state traffic grows with batch size and can dominate decoding bandwidth (Figure 1(a)).

This cost is substantial in practice. As shown in Figure 1(b), recurrent state kernels account for 42.8% and 68.5% of decoding-step latency in Qwen3.5-4B and Nemotron-Nano-9B-v2, respectively, at _B_ = 256. Compressing recurrent states can therefore reduce both memory usage and memory traffic during decoding. The remaining question is how to achieve this compression without losing the information needed as the recurrent state evolves over time.

## 3 Recurrent States Are Low-Rank but Their Subspaces Move

Recent studies have shown that recurrent states exhibit low-rank structure (Nazari and Rusch, 2026; Sun et al., 2026), suggesting that they can be approximated well using a small number of basis directions. However, this observation leaves an important question unanswered: do the same basis directions remain useful as decoding progresses? Low rank at an individual decoding step does not guarantee that the dominant subspace remains stable over time. If the subspace changes during generation, a basis that accurately represents the state at one token may become increasingly inaccurate at later tokens. To answer this question, we examine how the dominant subspaces of recurrent states evolve during decoding.

### 3.1 Low-Rank Structure at Individual Steps

We begin by establishing the low-rank structure of recurrent states at individual decoding steps. We analyze recurrent states from GDN-based Qwen3.5-4B/9B and Mamba2-based Nemotron-Nano-9B-v2 along AIME 2026 reasoning trajectories. For each state, we measure the fraction of Frobenius-norm energy captured by its top-_r_ singular directions.

As shown in Figure 2(a), recurrent state energy is highly concentrated in a small number of directions. For Qwen models, the top 16 directions capture more than 99.7% of the energy, while the top 8 capture 99.95% for Nemotron. These results confirm that recurrent states admit accurate low-rank representations at individual decoding steps.

### 3.2 Temporal Drift of Dominant Subspaces

Although each recurrent state is strongly low-rank, a basis that represents the state well at one token may become stale as decoding progresses. To see how quickly this happens, we compare the top-16 key-side subspaces of states separated by ∆ tokens. An overlap of 1 indicates identical dominant subspaces, while a lower overlap indicates that the state has rotated toward different directions.

As shown in Figure 2(b), dominant subspaces change little between adjacent tokens (overlap _>_ 0.97) but gradually diverge over longer horizons, falling to around 0.5 after 512 tokens. Accordingly, a single shared subspace must grow substantially to cover states over time: for Qwen3.5-4B/9B, the dimension needed to capture 99.7% of state energy increases from 16 directions at a single step to about 83 over a 4,096-token window (Figure 2(c)). This behavior follows naturally from the recurrent update: repeated decay attenuates older contributions, while each rank-one write can introduce a new direction outside the current subspace, gradually shifting which directions dominate the state. Thus, recurrent states are _low-rank at each step, but not in the same subspace_.

### 3.3 Accurate Compression Requires Per-Token Basis Adaptation

The temporal drift observed above raises a practical question: _how frequently must the compression basis adapt to preserve the quality of a low-rank approximation?_ To test how often the basis must adapt, we fix the rank at 16 and progressively shorten the refresh interval, from no refresh to recomputation at every token. We measure the resulting change in negative log-likelihood (∆NLL) relative to the uncompressed FP32 recurrent state baseline (Dense), using teacher forcing on each model's own dense-generated trajectories.

As shown in Figure 3, ∆NLL decreases consistently with more frequent basis refreshes. An offline basis performs poorly even when it is constructed from the entire trajectory, showing that the limitation cannot be resolved by choosing a better static subspace. Per-token refresh reaches approximately 0.01 nats for both models, while refreshing every two tokens still incurs roughly twice the ∆NLL. Although adjacent states exhibit high dominant-subspace overlap (_>_ 0.97 in Figure 2(b)), these results indicate that even small token-to-token changes can increase prediction loss under a tight rank budget. Per-token basis adaptation is therefore important for accurate low-rank compression.

However, recomputing the basis from the full recurrent state at every step would be costly. This creates a fundamental tension between _adaptivity_ and _efficiency_: the basis must track the evolving state without repeatedly decomposing the full recurrent matrix. In the next section, we show that the structure of recurrent updates, with scalar decay and rank-one writes, resolves this tension.

Figure 2: Low-rank structure and temporal drift of recurrent states on AIME 2026 trajectories. (a) State energy captured by top-_k_ key-side singular directions. (b) Top-16 subspace overlap $\|U_p^\top U_{p+\Delta}\|_F^2/16$, where $U_p$ contains the top-16 key-side singular vectors of $S_p$. (c) Minimum subspace dimension to capture 99.7% of the energy across states in a window of _W_ tokens. Lines: median over all recurrent heads. bands: 25–75%. Details in Appendix D.1.

Figure 3: Basis refresh at rank 16 on Qwen3.5-4B/9B; mean ∆NLL vs. dense. _k_ = 1: Oracle / _k_ = _∞_: Prompt-End Basis / Offline Basis: best fixed basis optimized over the full dense trajectory. Details in Appendix D.2.

## 4 ReBasis: Online Subspace Tracking for Compressed Decoding

We propose ReBasis, a training-free recurrent state compression method that adapts the low-rank basis per token using only compressed state factors. The key insight is that each recurrent update can expand the current subspace by at most one dimension: scalar decay preserves the existing subspace, while a rank-one write can introduce only one new direction. Thus, starting from a rank-_r_ compressed state, we can incorporate each update exactly within a subspace of at most _r_ + 1 dimensions.

Building on this property, ReBasis follows a simple _expand–read–compress_ procedure. At each step, it expands the basis to incorporate the new direction, computes the current token output before truncation, and then retains the best rank-_r_ approximation for the next step. By repeating this process, the compression basis continuously adapts to the evolving state without reconstructing or decomposing the full recurrent matrix.

### 4.1 Recurrent Updates in Factorized Form

After prefill, we initialize the compressed state by computing a rank-_r_ approximation of the dense recurrent state. At decoding step _t_, we maintain a rank-_r_ approximation of the recurrent state carried over from the previous step:

$$
\hat{S}_{t-1} = U_{t-1} M_{t-1}, \tag{3}
$$

where the columns of _U<sub>t−1</sub>_ ∈ ℝ<sup>_d<sub>k</sub>_×_r_</sup> form an orthonormal basis that tracks the dominant key-side subspace, and _M<sub>t−1</sub>_ ∈ ℝ<sup>_r_×_d<sub>v</sub>_</sup> stores the corresponding state coefficients. Intuitively, _U_ defines the directions along which the recurrent state stores information, while _M_ contains the information associated with those directions. A new write may introduce information outside this subspace. Rather than reconstructing the full state to find a new basis, ReBasis temporarily expands the current basis to accommodate the new direction and then compresses it back to rank _r_.

At each decoding step, the recurrent update decays the previous state and adds a rank-one write:

$$
\bar{S}_t = \alpha_t U_{t-1} M_{t-1} + k_t \delta_t^\top, \tag{4}
$$

where _S̄<sub>t</sub>_ denotes the updated state before rank truncation. For Mamba2, _δ<sub>t</sub>_ = _v<sub>t</sub>_. For GDN, although _δ<sub>t</sub>_ depends on the previous state, it can be computed directly from the compressed factors:

$$
\delta_t = \beta_t \left( v_t - \alpha_t M_{t-1}^\top (U_{t-1}^\top k_t) \right). \tag{5}
$$

Thus, the new write can be computed without reconstructing the full recurrent state matrix.

We now show how to represent the above update directly in factorized form, without reconstructing the full state matrix. Since scalar decay preserves the existing subspace, only the new key _k<sub>t</sub>_ can introduce an additional direction. We therefore decompose _k<sub>t</sub>_ into its projection onto the current basis and an orthogonal residual:

$$
k_t = U_{t-1} c_t + \rho_t u_t, \qquad c_t = U_{t-1}^\top k_t, \tag{6}
$$

where _ρ<sub>t</sub>_ = _∥k<sub>t</sub>_ − _U<sub>t−1</sub>c<sub>t</sub>∥_<sub>2</sub> and _u<sub>t</sub>_ is the corresponding unit vector orthogonal to _U<sub>t−1</sub>_ when _ρ<sub>t</sub>_ > 0. Substituting this decomposition into the recurrent update yields

$$
\bar{S}_t = \underbrace{\begin{bmatrix} U_{t-1} & u_t \end{bmatrix}}_{U'} \underbrace{\begin{bmatrix} \alpha_t M_{t-1} + c_t \delta_t^\top \\ \rho_t \delta_t^\top \end{bmatrix}}_{M'}, \tag{7}
$$

where _U′_ ∈ ℝ<sup>_d<sub>k</sub>_×(_r_+1)</sup> and _M′_ ∈ ℝ<sup>(_r_+1)×_d<sub>v</sub>_</sup>. This factorization represents the updated state exactly using at most _r_ + 1 directions, with the additional direction capturing the component of the new write outside the existing subspace. Thus, the recurrent update can be performed entirely on compressed factors without reconstructing the dense state.

### 4.2 Online Subspace Adaptation

The expanded factors _U′_ and _M′_ incorporate the current write exactly, but retaining all _r_ + 1 directions would exceed our fixed rank budget. Importantly, compression is needed only for the state carried to the next token. We can therefore compute the current token output from the expanded state before discarding any direction:

$$
o_t = M'^\top (U'^\top q_t). \tag{8}
$$

This allows the current token to use the full contribution of the newly written information, even if part of it is later discarded. Thus, truncation at step _t_ affects only the state passed to future tokens, not the current readout.

After the read, we must reduce the expanded state back to rank _r_ while preserving as much information as possible. Rather than simply discarding the newly added direction or one of the existing basis vectors, we seek the least-energy direction within their combined subspace. Since _U′_ has orthonormal columns, the energy of the expanded state is captured by the small Gram matrix

$$
\bar{S}_t \bar{S}_t^\top = U' G U'^\top, \qquad G = M' M'^\top. \tag{9}
$$

This reduces the truncation to a small (_r_ + 1) × (_r_ + 1) eigendecomposition, as in classical incremental SVD (Brand, 2006), without accessing the full recurrent state.

Because _U′_ is orthonormal, the state energy associated with any unit direction _w_ in the expanded subspace is _∥M′_<sup>⊤</sup>_w∥_<sup>2</sup><sub>2</sub> = _w_<sup>⊤</sup>_Gw_. Thus, finding the direction whose removal incurs the least error requires only the smallest eigenvector of _G_:

$$
w = \arg\min_{\|x\|_2 = 1} x^\top G x. \tag{10}
$$

Removing this direction gives

$$
\hat{S}_t = U' (I - w w^\top) M', \tag{11}
$$

which is the optimal rank-_r_ approximation of _S̄<sub>t</sub>_ in the Frobenius norm. The squared truncation error is exactly the smallest eigenvalue of _G_.

To maintain the factorized representation, let _Q_ ∈ ℝ<sup>(_r_+1)×_r_</sup> have orthonormal columns spanning the orthogonal complement of _w_. The compressed factors for the next token are then

$$
U_t = U' Q, \qquad M_t = Q^\top M', \tag{12}
$$

where _U<sub>t</sub>_ ∈ ℝ<sup>_d<sub>k</sub>_×_r_</sup> and _M<sub>t</sub>_ ∈ ℝ<sup>_r_×_d<sub>v</sub>_</sup>. Crucially, this operation does not simply keep or discard the incoming direction. The rotation _Q_ can mix the existing basis with the new direction, allowing the retained subspace to shift toward new information. Repeating this process at every token enables the basis to track the evolving dominant subspace.

Together, these operations enable per-token subspace adaptation entirely within the compressed representation, without reconstructing or decomposing the full recurrent state. We also fuse the recurrent update, readout, and basis adaptation into a single kernel for efficient execution. This resolves the tension between adaptivity and efficiency identified in Section 3.

### 4.3 Approximation Quality under Successive Truncation

We next empirically evaluate whether ReBasis maintains accurate low-rank approximations over long decoding trajectories despite repeated truncation. We denote by ReBasis-r _r_ a configuration that retains rank _r_ between decoding steps and temporarily expands to at most rank _r_ + 1. Although each truncation is locally optimal for the expanded compressed state, errors from previous steps may accumulate and cause the tracked subspace to deviate from the true dominant subspace. To assess this, we compare the pre-truncation state _S̄<sub>t</sub>_ of ReBasis-r15 with the per-step rank-16 oracle, defined as the optimal rank-16 approximation of an uncompressed reference state. For each GDN head, the reference follows the same incoming layer inputs, isolating state approximation error from changes in the generation trajectory. We include two fixed-basis alternatives: the prompt-end basis and an offline basis constructed from the entire trajectory.

As shown in Figure 5(a), ReBasis-r15 achieves a median subspace overlap of 0.88 with the oracle subspace on Qwen3.5-4B, substantially higher than the prompt-end basis (0.36) and the offline basis (0.54). This indicates that per-token adaptation closely tracks the evolving dominant subspace, even when the basis is updated solely from the compressed state.

This close alignment is also reflected in state approximation accuracy. We measure the approximation error relative to the oracle as

$$
E_t = \frac{\|\tilde{S}_t - S_t\|_F}{\|S_t - [S_t]_{16}\|_F}, \tag{13}
$$

where _S̃<sub>t</sub>_ denotes the read-time state (_S̄<sub>t</sub>_ for ReBasis) and [_S<sub>t</sub>_]<sub>16</sub> denotes the oracle. As shown in Figure 5(b), the approximation error of ReBasis-r15 is only 1.20× and 1.21× the oracle error for Qwen3.5-4B and 9B, respectively, compared with 6.72× and 6.18× for the offline basis. Moreover, the relative error remains stable throughout long decoding trajectories (Appendix Figure 8). These results demonstrate that ReBasis maintains near-oracle approximation quality over long trajectories despite successive truncations.

Figure 4: Overview of ReBasis. (a) Rank-_r_ initialization after prefill. (b) Decoding via per-token expansion, readout, and truncation using only compressed factors.

Figure 5: Comparison with the per-step rank-16 oracle. (a) Subspace overlap with the oracle on Qwen3.5-4B. (b) State approximation error relative to the oracle error on Qwen3.5-4B/9B. Details in Appendix D.3.

## 5 Results

**Models** We evaluate ReBasis on five hybrid LLMs: GDN-based Qwen3.5-4B/9B (Qwen Team, 2026a) and Qwen3.6-35B-A3B (Qwen Team, 2026b), and Mamba2-based Nemotron-Nano-9B-v2 (Basant et al., 2025) and Nemotron-3.5-Lightning-30B-A3B (NVIDIA, 2026). All models are evaluated in thinking mode using their recommended sampling configurations. Details in Appendix B.3.

**Benchmarks** We evaluate six benchmarks across three categories: MATH-500 (Lightman et al., 2024), AIME 2026 and HMMT February 2026 (Dekoninck et al., 2026) for mathematical reasoning, MMLU-Pro (Wang et al., 2024) and GPQA-Diamond (Rein et al., 2024) for knowledge and scientific reasoning, and LiveCodeBench v6 (Jain et al., 2025) for code generation. All evaluations use four seeds and a maximum generation length of 81,920 tokens. See Appendix B.2 for details.

**Baselines** We use the uncompressed FP32 recurrent state as the dense baseline (**Dense**) and compare against four recurrent state compression methods: (a) **State Reduction** (Nazari and Rusch, 2026), for linear attention including GDN, is applied with the Grad criterion to prune 50% of the key/query channels. (b) **GHOST** (Menezes and Kyrillidis, 2026), for Mamba2, reduces state dimensions through output-aware structured pruning. (c) **DSQ**, introduced in Q-Mamba (Tianqi et al., 2025) for Mamba models, applies INT8 recurrent state quantization with decoupled scales. (d) **DAMP** (Zhang et al., 2026), for GDN, uses decay-aware mixed precision, retaining selected channels in FP16 and quantizing the remainder to INT8. For a broader comparison with quantization methods, we apply DSQ and DAMP to both GDN and Mamba2, leveraging their shared scalar-decay and rank-one update structure without modifying the core quantization mechanisms. Implementation details are in Appendix B.1.

### 5.1 Main Results

Table 1 compares recurrent state memory and downstream accuracy across five hybrid LLMs. Overall, ReBasis substantially reduces state memory while maintaining accuracy close to Dense across both GDN- and Mamba2-based models.

Across all three GDN-based models, ReBasis-r15 reduces recurrent state memory to 25% of Dense (4× compression), from 48 to 12 MiB for Qwen3.5-4B/9B and from 60 to 15 MiB for Qwen3.6-35B-A3B. Despite this reduction, its accuracy remains comparable to Dense on most benchmarks. In contrast, State Reduction and DAMP retain 50% and 31% of the state memory, respectively, while showing substantially larger accuracy degradation. Consistent with the stronger low-rank concentration in Figure 2, ReBasis supports more aggressive compression on the Mamba2-based Nemotron models. ReBasis-r7 reduces recurrent state memory to 16% of Dense (6.2× compression) on Nemotron-Nano-9B-v2 and 19% (5.3×) on Nemotron-3.5-Lightning-30B-A3B, while maintaining accuracy comparable to Dense on most benchmarks. In contrast, GHOST and DSQ retain 50% and 26% of the state memory, respectively, with substantially larger accuracy degradation.

Overall, ReBasis achieves 4×–6.2× recurrent state compression across GDN- and Mamba2-based models while largely preserving accuracy.

| **Model** | **Method** | **State Size (MiB)** | **Rel.** | **MATH-500** | **AIME26** | **HMMT26** | **LCBv6** | **MMLU-Pro** | **GPQA-D** | **Avg.** |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-4B | Dense | 48.0 | 100% | 98.7±0.8 | 83.3±10.1 | 63.6±14.9 | 55.0±7.7 | 80.4±2.2 | 76.9±4.9 | 76.3 |
| Qwen3.5-4B | State Red. | 24.0 | 50% | 92.5±1.9 | 57.5±16.0 | 28.8±13.5 | 30.5±6.9 | 75.5±2.3 | 61.2±5.7 | 57.7 |
| Qwen3.5-4B | DAMP | 14.8 | 31% | 95.0±1.7 | 64.2±14.4 | 45.5±15.6 | 51.3±7.6 | 79.9±2.2 | 69.6±5.6 | 67.6 |
| Qwen3.5-4B | DSQ | 12.4 | 26% | 60.4±4.0 | 1.7±3.3 | 0.0±0.0 | 33.0±7.6 | 69.3±2.3 | 47.2±5.1 | 35.3 |
| Qwen3.5-4B | **Ours (r15)** | 12.0 | **25%** | **98.3±0.9** | **83.3±11.3** | **62.9±15.1** | **55.0±7.7** | **80.4±2.2** | **75.8±5.1** | **76.0** |
| Qwen3.5-9B | Dense | 48.0 | 100% | 99.1±0.7 | 90.0±8.7 | 71.2±13.7 | 65.1±7.2 | 84.3±1.9 | 80.6±4.6 | 81.7 |
| Qwen3.5-9B | State Red. | 24.0 | 50% | 80.9±2.3 | 47.5±15.1 | 19.7±9.9 | 5.3±2.7 | 65.0±2.3 | 55.1±5.3 | 45.6 |
| Qwen3.5-9B | DAMP | 14.8 | 31% | 98.2±1.0 | 75.0±14.3 | 61.4±14.5 | 58.8±7.7 | **84.1±2.0** | 79.4±4.8 | 76.2 |
| Qwen3.5-9B | DSQ | 12.4 | 26% | 69.6±3.7 | 4.2±5.8 | 5.3±6.7 | 35.7±7.7 | 77.3±2.1 | 54.4±5.6 | 41.1 |
| Qwen3.5-9B | **Ours (r15)** | 12.0 | **25%** | **99.0±0.8** | **90.0±8.3** | **71.2±13.7** | **60.7±7.3** | 83.9±2.0 | **80.2±5.0** | **80.8** |
| Qwen3.6-35B-A3B | Dense | 60.0 | 100% | 98.3±0.7 | 90.0±8.7 | 81.1±11.9 | 71.8±6.6 | 86.9±1.8 | 85.7±4.1 | 85.6 |
| Qwen3.6-35B-A3B | State Red. | 30.0 | 50% | 96.0±1.1 | 80.8±12.4 | 65.2±14.1 | 48.1±7.5 | 82.9±1.9 | 76.8±4.8 | 75.0 |
| Qwen3.6-35B-A3B | DAMP | 18.5 | 31% | 96.2±1.2 | 77.5±13.8 | 56.8±14.5 | 60.1±7.5 | 86.1±1.9 | 79.8±4.6 | 76.1 |
| Qwen3.6-35B-A3B | DSQ | 15.5 | 26% | 43.1±3.9 | 0.0±0.0 | 0.0±0.0 | 22.3±6.4 | 66.6±2.4 | 29.7±4.5 | 27.0 |
| Qwen3.6-35B-A3B | **Ours (r15)** | 15.0 | **25%** | **98.1±0.8** | **90.0±8.7** | **79.5±11.2** | **70.0±6.6** | **86.9±1.9** | **84.5±4.1** | **84.8** |
| Nemotron-Nano-9B-v2 | Dense | 135.0 | 100% | 97.9±1.0 | 81.7±11.7 | 52.3±14.8 | 58.4±7.7 | 73.5±2.4 | 62.5±5.5 | 71.1 |
| Nemotron-Nano-9B-v2 | GHOST | 67.5 | 50% | 72.6±3.1 | 8.3±8.3 | 10.6±8.5 | 20.4±6.0 | 51.3±2.6 | 18.9±3.9 | 30.4 |
| Nemotron-Nano-9B-v2 | DAMP | 42.4 | 31% | 71.2±3.0 | 8.3±8.6 | 5.3±4.7 | 7.4±3.6 | 53.4±2.6 | 23.0±4.0 | 28.1 |
| Nemotron-Nano-9B-v2 | DSQ | 35.1 | 26% | 91.2±2.1 | 42.5±15.4 | 25.8±14.1 | 31.9±7.4 | 71.4±2.5 | 47.6±6.0 | 51.7 |
| Nemotron-Nano-9B-v2 | **Ours (r15)** | 43.9 | 33% | **98.0±1.0** | **77.5±12.3** | **54.5±14.1** | **60.5±7.3** | **73.9±2.4** | **62.4±5.5** | **71.1** |
| Nemotron-Nano-9B-v2 | **Ours (r7)** | 21.9 | **16%** | **97.7±1.1** | **78.3±13.2** | **58.3±14.7** | **58.4±7.7** | **73.1±2.4** | **62.5±5.5** | **71.4** |
| Nemotron-3.5-Lightning-30B-A3B | Dense | 46.0 | 100% | 98.0±1.0 | 87.5±9.9 | 71.2±13.3 | 73.3±6.8 | 84.0±2.0 | 76.5±5.0 | 81.8 |
| Nemotron-3.5-Lightning-30B-A3B | GHOST | 23.0 | 50% | 71.5±3.5 | 5.0±6.8 | 7.6±7.5 | 17.7±5.6 | 66.5±2.4 | 46.8±5.5 | 35.9 |
| Nemotron-3.5-Lightning-30B-A3B | DAMP | 14.2 | 31% | 95.5±1.6 | 59.2±16.2 | 38.6±15.4 | 40.3±7.7 | 82.0±2.1 | 68.9±5.6 | 64.1 |
| Nemotron-3.5-Lightning-30B-A3B | DSQ | 12.0 | 26% | 95.5±1.6 | 52.5±16.2 | 33.3±14.7 | 42.2±8.1 | 78.9±2.3 | 55.8±6.4 | 59.7 |
| Nemotron-3.5-Lightning-30B-A3B | **Ours (r15)** | 17.3 | 38% | **98.5±0.9** | **85.8±9.9** | **75.8±13.4** | **73.3±6.8** | **83.9±2.0** | **76.3±5.1** | **82.3** |
| Nemotron-3.5-Lightning-30B-A3B | **Ours (r7)** | 8.6 | **19%** | **98.0±1.0** | **84.2±12.3** | **74.2±13.6** | **69.3±7.1** | **83.6±2.1** | **74.1±5.3** | **80.6** |

Table 1: Benchmark accuracy (%; mean _±_ 95% problem-level confidence interval). Recurrent state size is reported per sequence. Avg.: Macro-average across the six benchmarks.

### 5.2 Kernel and Decoding Speedups

ReBasis accelerates decoding despite adapting the subspace at every token. As shown in Figure 6(a), the state kernels achieve 3.49–3.59× speedups on Qwen3.5-4B (ReBasis-r15) and 5.40–5.69× on Nemotron-Nano-9B-v2 (ReBasis-r7), approaching their 4× and 6.2× state memory reductions. This indicates that online subspace tracking incurs little overhead relative to the savings in state traffic. The benefit grows with batch size as recurrent state traffic accounts for a larger share of decoding cost. At batch size 256, decode-step speedups reach up to 1.61×/1.47× on Qwen 4B/9B (r15), respectively, and 2.44× on Nemotron (r7) (Figure 6(b,c)).

Figure 6: Speed-up of ours over dense on one RTX PRO 6000 Blackwell GPU. (a) Recurrent state kernel per layer (GDN: ReBasis-r15; Mamba2: ReBasis-r7). (b, c) For a batch of _B_ prompts of length _L_, we measure mean decode-step latency over 128 generated tokens per request and report speedups over Dense. Details in Appendix D.4.

### 5.3 Additional Analyses

**Sensitivity to Compression Rank** Table 2 examines the effect of compression rank on HMMT26 accuracy. For Nemotron-Nano, accuracy remains comparable across all ranks, with no statistically significant difference from Dense. In contrast, Qwen maintains Dense-level accuracy at rank 15, but at rank 7, accuracy drops by 17.4 pp relative to Dense (71.2% to 53.8%), while capped generations increase from 13 to 37. These results highlight the importance of considering each model's low-rank structure when selecting the compression rank, as overly aggressive compression can degrade both accuracy and generation stability.

| **Model** | **Rank** | **State** | **HMMT26** | **Caps** |
|---|---|---|---|---|
| Qwen3.5-9B (GDN) | Dense | 100% | 71.2±13.7 | 13 |
| Qwen3.5-9B (GDN) | _r_31 | 50% | 72.0±12.9 | 20 |
| Qwen3.5-9B (GDN) | _r_15 | 25% | 71.2±13.7 | 17 |
| Qwen3.5-9B (GDN) | _r_7 | 12.5% | 53.8±15.4 | 37 |
| Nemotron-Nano 9B-v2 (Mamba2) | Dense | 100% | 52.3±14.8 | 0 |
| Nemotron-Nano 9B-v2 (Mamba2) | _r_31 | 65% | 58.3±14.1 | 0 |
| Nemotron-Nano 9B-v2 (Mamba2) | _r_15 | 33% | 54.5±14.1 | 1 |
| Nemotron-Nano 9B-v2 (Mamba2) | _r_7 | 16% | 58.3±14.7 | 0 |

Table 2: Rank ablation on HMMT26. Four-seed average accuracy with 95% CI. Caps counts generations without an answer within 81,920 tokens.

**What Does the Memory Keep?** To understand what the tracked subspace represents, we examine the first 16,384 tokens of a solution to an AIME 2026 die-and-sticker probability problem. We focus on a long-memory GDN head (Qwen3.5-4B, layer 28, head 13), whose past contributions decay much more slowly than those of most heads (Appendix D.5). Using the full recurrent state, we identify two directions associated with the words "face" and "values" based on their alignment with token keys. We then track how well these directions are captured by ReBasis's retained rank-15 basis throughout decoding, comparing it with the rank-15 oracle subspace of the full state.

Figure 7 shows a clear shift in the directions captured during decoding. While the model reasons about the faces of the die, the "face" direction is almost fully captured. As the solution shifts toward sequences of values, the capture of the "face" direction declines while that of the "values" direction increases. These opposing trends suggest that ReBasis reallocates its fixed rank budget as the dominant directions change. Throughout this transition, ReBasis closely follows the oracle despite updating its compressed state without access to the full state.

Figure 7: Capture of word-associated directions by ReBasis's retained rank-15 basis and the rank-15 oracle subspace of the full state. (Qwen3.5-4B, layer 28 head 13, AIME 2026) Shaded: the part of the solution that uses the word. Details in Appendix D.5

**Appendix** Appendix E analyzes how compression affects accuracy and generation stability across different natural generation lengths. Appendix F provides problem-level paired accuracy comparisons against Dense, with 95% confidence intervals to assess statistical significance. Together, these analyses show that ReBasis preserves accuracy and generation stability more effectively than existing compression baselines.

## 6 Conclusion

We presented ReBasis, a training-free method for online low-rank compression of recurrent states in hybrid LLMs. We found that although recurrent states are low-rank at individual decoding steps, their dominant subspaces drift over time, requiring continuous adaptation. By exploiting scalar decay and rank-one recurrent updates, ReBasis tracks evolving subspaces at every token using only compressed factors, without reconstructing the full state. Across five hybrid LLMs, ReBasis reduces recurrent state memory by 4×–6.2× while maintaining near-baseline accuracy, even on long reasoning tasks, and accelerates decode steps by up to 2.44×.

## 7 Limitations

Although ReBasis maintains near-baseline accuracy in our main experiments, low-rank truncation can discard information that may be useful in later decoding steps. This trade-off becomes more important at aggressive compression ratios, motivating lightweight residual correction mechanisms that could further improve approximation quality.

Our evaluation focuses on low-rank compression without quantization to assess its benefits independently. Since quantization is complementary to our approach, applying it to the compressed factors could yield additional memory savings. Combining these techniques while controlling approximation error and numerical stability offers a promising direction for future work.

## References

- Aarti Basant, Abhijit Khairnar, Abhijit Paithankar, Abhinav Khattar, Adithya Renduchintala, Aditya Malte, Akhiad Bercovich, Akshay Hazare, Alejandra Rico, Aleksander Ficek, et al. 2025. Nvidia nemotron nano 2: An accurate and efficient hybrid mamba-transformer reasoning model. _arXiv preprint arXiv:2508.14444_.

- Aaron Blakeman, Aarti Basant, Abhinav Khattar, Adithya Renduchintala, Akhiad Bercovich, Aleksander Ficek, Alexis Bjorlin, Ali Taghibakhshi, Amala Sanjay Deshmukh, Ameya Sunil Mahabaleshwarkar, et al. 2025. Nemotron-h: A family of accurate and efficient hybrid mamba-transformer models. _arXiv preprint arXiv:2504.03624_.

- Matthew Brand. 2006. Fast low-rank modifications of the thin singular value decomposition. _Linear algebra and its applications_, 415(1):20–30.

- Hung-Yueh Chiang, Chi-Chih Chang, Natalia Frumkin, Kai-Chiang Wu, Mohamed S. Abdelfattah, and Diana Marculescu. 2025. Quamba2: A robust and scalable post-training quantization framework for selective state space models. _Preprint_, arXiv:2503.22879.

- Tri Dao and Albert Gu. 2024. Transformers are ssms: Generalized models and efficient algorithms through structured state space duality. _arXiv preprint arXiv:2405.21060_.

- Jasper Dekoninck, Nikola Jovanović, Tim Gehrunger, Kári Rögnvaldsson, Ivo Petrov, Chenhao Sun, and Martin Vechev. 2026. Beyond benchmarks: Matharena as an evaluation platform for mathematics with llms. _Preprint_, arXiv:2605.00674.

- Leo Gao, Stella Biderman, Sid Black, Laurence Golding, Travis Hoppe, Charles Foster, Jason Phang, Horace He, Anish Thite, Noa Nabeshima, Shawn Presser, and Connor Leahy. 2020. The pile: An 800gb dataset of diverse text for language modeling. _Preprint_, arXiv:2101.00027.

- Albert Gu and Tri Dao. 2024. Mamba: Linear-time sequence modeling with selective state spaces. _Preprint_, arXiv:2312.00752.

- Naman Jain, Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. 2025. Livecodebench: Holistic and contamination free evaluation of large language models for code. In _International Conference on Learning Representations_, volume 2025, pages 58791–58831.

- Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. 2020. Transformers are rnns: Fast autoregressive transformers with linear attention. In _International conference on machine learning_, pages 5156–5165. PMLR.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. _Preprint_, arXiv:2309.06180.

- Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avashalom Manevich, Nir Ratner, Noam Rozen, and 3 others. 2024. Jamba: A hybrid transformer-mamba language model. _Preprint_, arXiv:2403.19887.

- Hunter Lightman, Vineet Kosaraju, Yuri Burda, Harrison Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. 2024. Let's verify step by step. In _International Conference on Learning Representations_, volume 2024, pages 39578–39601.

- Junqing Lin, Jingwei Sun, and Guangzhong Sun. 2026. Deltalog: Deferred materialization of recurrent states for linear attention decoding. _Preprint_, arXiv:2608.15533.

- Ze-Wei Liou and Tri Dao. ReplaySSM: Cache SSM Inputs, Not State [online]. 2026.

- Michael Menezes and Anastasios Kyrillidis. 2026. Ghost: Unmasking phantom states in mamba2 via grouped hidden-state output-aware selection & truncation. _Preprint_, arXiv:2602.11408.

- Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. 2016. Pointer sentinel mixture models. _Preprint_, arXiv:1609.07843.

- Philipp Nazari and T. Konstantin Rusch. 2026. On state reduction in linear attention. _Preprint_, arXiv:2602.04852.

- NVIDIA. 2026. NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.

- Guilherme Penedo, Hynek Kydlíček, Loubna Ben allal, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, and Thomas Wolf. 2024. The fineweb datasets: Decanting the web for the finest text data at scale. _Preprint_, arXiv:2406.17557.

- Qwen Team. 2026a. Qwen3.5: Towards native multimodal agents.

- Qwen Team. 2026b. Qwen3.6-35B-A3B: Agentic coding power, now open to all.

- Qwen Team. 2026c. Qwen3.8-Max: A new bar for coding and cowork.

- David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. 2024. GPQA: A graduate-level google-proof q&a benchmark. In _First Conference on Language Modeling_.

- Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. 2021. Linear transformers are secretly fast weight programmers. In _International conference on machine learning_, pages 9355–9366. PMLR.

- Ao Sun, Hongtao Zhang, Heng Zhou, Yixuan Ma, Yiran Qin, Tongrui Su, Yan Liu, Zhanyu Ma, Jun Xu, Jiuchong Gao, Jinghua Hao, and Renqing He. 2026. State rank dynamics in linear attention llms. _Preprint_, arXiv:2602.02195.

- Chen Tianqi, Yuanteng Chen, Peisong Wang, Weixiang Xu, Zeyu Zhu, and Jian Cheng. 2025. Q-mamba: Towards more efficient mamba models via post-training quantization. In _Findings of the Association for Computational Linguistics: ACL 2025_, pages 10594–10610, Vienna, Austria. Association for Computational Linguistics.

- Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In _Advances in Neural Information Processing Systems_, volume 30. Curran Associates, Inc.

- Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. 2024. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. In _Advances in Neural Information Processing Systems_, volume 37, pages 95266–95290. Curran Associates, Inc.

- Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated delta networks: Improving mamba2 with delta rule. _Preprint_, arXiv:2412.06464.

- Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. 2023. Gated linear attention transformers with hardware-efficient training. _arXiv preprint arXiv:2312.06635_.

- Tao Zhang, Jianchao Tan, Pingwei Sun, Yanqi Yu, Zunhai Su, Zixu Jiang, Yuchen Xie, Xunliang Cai, and Ziqian Zeng. 2026. Damp: Decay-aware mixed-precision recurrent-state quantization. _Preprint_, arXiv:2608.27513.

- Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, and 40 others. 2025. Kimi linear: An expressive, efficient attention architecture. _Preprint_, arXiv:2510.26692.

## A Related Works

**Hybrid LLMs** Hybrid LLMs combine softmax attention (Vaswani et al., 2017) with recurrent layers to reduce the memory burden of KV caches during decoding (Lieber et al., 2024; Blakeman et al., 2025; Qwen Team, 2026a,b,c; Zhang et al., 2025). These recurrent layers summarize past context in fixed-size states, commonly using selective state-space models (Gu and Dao, 2024; Dao and Gu, 2024) or linear attention (Katharopoulos et al., 2020; Yang et al., 2023), including gated variants and delta-rule-based variants (Schlag et al., 2021; Yang et al., 2025). Jamba and Nemotron employ Mamba-based recurrent layers (Lieber et al., 2024; Blakeman et al., 2025), while recent Qwen models use Gated DeltaNet (Qwen Team, 2026b,c) and Kimi Linear uses Kimi Delta Attention (Zhang et al., 2025). Our work focuses on reducing the memory footprint and traffic of recurrent states that are repeatedly accessed during decoding.

**Recurrent State Compression** Several approaches have been proposed to reduce the memory cost of recurrent states, including dimensionality reduction and quantization. For dimensionality reduction, GHOST removes less important Mamba2 state dimensions through output-aware structured pruning (Menezes and Kyrillidis, 2026), while State Reduction exploits the observed low-rank structure of recurrent states to prune key/query channels (Nazari and Rusch, 2026). Quantization-based approaches instead reduce numerical precision: Q-Mamba applies low-bit quantization to recurrent states (Tianqi et al., 2025), while DAMP uses decay-aware mixed-precision quantization for GDN and KDA (Zhang et al., 2026). Quamba2 also develops post-training quantization for Mamba models, including rucurrent state quantization (Chiang et al., 2025). ReBasis instead maintains a low-rank factorization of the recurrent state and updates its basis at every decoding step using only the compressed factors.

Separately, DeltaLog (Lin et al., 2026) and ReplaySSM (Liou and Dao, 2026) reduce recurrent state memory traffic by avoiding frequent full-state write-backs. DeltaLog maintains a dense base state with a log of recent updates, while ReplaySSM retains a dense checkpoint and caches recent inputs. These approaches optimize memory traffic while preserving a full-size dense state representation, whereas our method directly compresses the recurrent state.

## B Experimental Details

### B.1 Baseline Implementation

All baselines are evaluated with vLLM 0.29 using the same per-request seeds, prompts, sampling configurations, and maximum generation lengths as ReBasis. When an official implementation is available, we follow it; otherwise, we reimplement the method following the original paper.

**State Reduction** We implement State Reduction (Nazari and Rusch, 2026) using the Grad criterion from the authors' official implementation. Grad computes first-order Taylor importance, _|W ⊙∇<sub>W</sub> L|_, for the query and key projections and aggregates their scores for each key/query channel. Within each head, we retain the top 64 of 128 channels, corresponding to 50% structured pruning. Following the default setting in run_grad.sh, we compute the scores on 128 sequences of 2,048 tokens constructed by concatenating the first 2,000 documents from FineWeb-Edu (Penedo et al., 2024). We use the pre-RFT setting without recovery fine-tuning. Halving the key dimension reduces the recurrent state size to 50% of the uncompressed state.

**GHOST** For GHOST (Menezes and Kyrillidis, 2026), we follow the authors' official GHOST2 implementation (mamba2_ghost). For each group–state channel in a layer, GHOST computes the saliency score $\sqrt{\sum_t \sum_{k,p} h_t^2 C_t^2}$ from forward-pass statistics. We calibrate using 128 WikiText-2 (Merity et al., 2016) training sequences of 1,024 tokens with seed 42 and prune the lowest-scoring 50% of group–state channels in each layer. Layers are pruned sequentially from shallow to deep, with the inputs to each layer recomputed through the already-pruned preceding layers.

**DAMP** Since no public implementation of DAMP (Zhang et al., 2026) is available, we reimplement it following the original arXiv v1 specification. For each head, DAMP stores 16 of the 128 key rows of the recurrent state _S_ ∈ ℝ<sup>_d<sub>k</sub>_×_d<sub>v</sub>_</sup> in FP16. The remaining 112 rows are transformed along the value dimension using a normalized block-32 Hadamard transform and quantized in groups of 32 values using asymmetric UINT8, with FP16 scale and zero point for each group. At each recurrent update, the quantized state is reconstructed and the recurrence is evaluated in FP32; the low-precision rows are requantized whenever the state is written.

The FP16 rows are selected using the DAMP score _E<sub>u</sub>P<sub>u</sub>_, where _E<sub>u</sub>_ is the INT8 quantization-error energy of row _u_ measured on calibration states and

$$
P_u = \min \left( \sum_{j \ge 0} \bar{a}_u^{2j}, \frac{1}{\tau} \right). \tag{14}
$$

Here, _ā<sub>u</sub>_ = exp(E[log _a<sub>t,u</sub>_]) and _τ_ = 10<sup>−4</sup>. For both GDN and Mamba2, decay is shared within each head, making _P<sub>u</sub>_ constant across rows of a head; the ranking therefore reduces to _E<sub>u</sub>_ within each head. Following DAMP, we calibrate on 32 documents from the Pile validation split (Gao et al., 2020), with eight each from DM Mathematics, PubMed Abstracts, GitHub, and StackExchange. Each document is truncated to 256 tokens, and we sample recurrent states every eight tokens, yielding 1,024 calibration states per recurrent layer.

For Mamba2, which is not considered in the original DAMP implementation, we treat the state dimension _N_ as the key-row dimension and apply the Hadamard transform along the _P_ dimension.

**Q-Mamba (DSQ)** Q-Mamba (Tianqi et al., 2025) introduces Decoupled Scale Quantization (DSQ) for recurrent state quantization. We follow its INT8 recurrent state setting, which stores the state using separate channel and state scales. For a state _h_ ∈ ℝ<sup>_C_×_S_</sup>, DSQ computes these scales as

$$
s_c^c = \sqrt{\frac{1}{S} \sum_s |h_{c,s}|}, \qquad s_s^s = \max_c \frac{|h_{c,s}|}{s_c^c}. \tag{15}
$$

We use symmetric INT8 quantization with step size ∆<sub>_c,s_</sub> = _s<sub>c</sub>_<sup>_c_</sup>_s<sub>s</sub>_<sup>_s_</sup>/127. The scales are stored in FP16 and recomputed from the current state whenever it is written, while recurrent updates operate on the dequantized state. We do not use Efficient Selectivity Reconstruction (ESR), which is used for 4-bit state quantization in the original work. For Mamba2, we set _C_ = _P_ and _S_ = _N_; for GDN, we use the value dimension as _C_ and the key dimension as _S_.

### B.2 Benchmark Details

**Mathematical Reasoning MATH-500** (Lightman et al., 2024) is a 500-problem subset of the MATH test set, uniformly sampled to preserve its subject and difficulty distribution. It spans seven mathematical subjects and five difficulty levels, with answers including integers, fractions, radicals, and symbolic expressions. For both **AIME 2026** and **HMMT February 2026**, we use the datasets released by MathArena (Dekoninck et al., 2026). **AIME 2026** consists of the 30 problems from the 2026 AIME I and II competitions. Each problem has an integer answer between 0 and 999 and typically requires multi-step mathematical reasoning. **HMMT February 2026** contains 33 problems from the February 2026 Harvard–MIT Mathematics Tournament. The problems span algebra, number theory, combinatorics, and geometry and include both integer and non-integer short-form answers. We extract the final boxed answer and use math_verify to determine mathematical equivalence with the reference answer.

**Code Generation LiveCodeBench-v6** (Jain et al., 2025) is a contamination-aware code-generation benchmark constructed from programming contest problems from platforms including LeetCode, AtCoder, and Codeforces. Given a problem statement, the model generates a program that is evaluated against hidden test cases. We use 131 problems from release_v6 corresponding to contests held between February and April 2025, consisting of 31 easy, 39 medium, and 61 hard problems. Generated programs are evaluated with the official lcb_runner, and we report pass@1.

**Knowledge-Based Reasoning MMLU-Pro** (Wang et al., 2024) extends MMLU with more challenging multiple-choice questions across 14 domains, including mathematics, physics, law, and economics. It contains 12,032 questions and increases the number of answer choices from four to up to ten while reducing simpler knowledge-recall questions. To reduce evaluation cost, we use a 1,001-question subset sampled to preserve the domain distribution of the full benchmark. **GPQA-Diamond** (Rein et al., 2024) contains 198 graduate-level, four-choice questions in biology, physics, and chemistry. The questions were written by domain experts and selected such that expert validators perform well while non-expert validators remain challenged even with web access. Answers are graded using the model-specific answer format and corresponding official parser.

### B.3 Model Settings

All benchmark evaluations use vLLM 0.29 (Kwon et al., 2023) with BF16 model weights and FP32 recurrent states, with prefix caching disabled. Each problem is evaluated with per-request seeds 1–4 and a maximum generation length of 81,920 tokens. For a given model and benchmark, all methods use identical prompts, sampling settings, and seeds. We follow the official sampling, prompting, and thinking-mode settings for each model whenever available. For benchmarks without an official model-specific prompt, we use the corresponding Qwen prompt. The sampling configurations are summarized in Table 3.

| Model | Sampling |
|---|---|
| Qwen3.5-4B / 9B | _T_=1.0, top-_p_ 0.95, top-_k_ 20, presence 1.5 |
| Qwen3.6-35B-A3B | _T_=1.0, top-_p_ 0.95, top-_k_ 20, presence 1.5 |
| Nemotron-Nano-9B-v2 | _T_=0.6, top-_p_ 0.95 |
| Nemotron-3.5-Lightning | _T_=1.0, top-_p_ 0.95 |

Table 3: Sampling configurations for each model.

## C Kernel Implementation

**State Representation** For each head, we store the recurrent state in FP32 factors _U_ ∈ ℝ<sup>_d<sub>k</sub>_×_R_</sup> and _M_ ∈ ℝ<sup>_R_×_d<sub>v</sub>_</sup>, where _R_ = _r_ + 1. The first _r_ slots represent the compressed state, while the last serves as temporary workspace and is cleared after each step. We use _r_ = 15 or _r_ = 7.

**Fused Decode Kernel** Each decode step uses a fused Triton kernel with one program per request and head. The kernel performs the recurrent update, readout, and rank truncation directly on the compressed factors without reconstructing the dense state. The new key direction is incorporated into the temporary slot, and the current token output is computed before truncation. To restore rank _r_, we approximate the smallest eigenvector of _G_ = _MM_<sup>⊤</sup> using three inverse iterations with a regularized inverse computed by Gauss–Jordan elimination. A Householder reflection then moves this direction to the temporary slot, which is discarded. All operations use the compressed factors and small _R_ × _R_ matrices, avoiding full-state decomposition.

**Prefill and Mamba2** Prefill uses the original dense kernel, followed by subspace iteration to initialize the compressed factors. For Mamba2, we use the same kernel structure with _B<sub>t</sub>_ as the key and ∆<sub>_t<sub>txt</sub>_</sub> as the value, omitting the GDN delta rule correction.

**Approximate Deflation Accuracy** We evaluate our approximate deflation against a reference that performs exact SVD truncation at every step. On a synthetic 600-step sequence with random keys, our kernel achieves only 1.04× the readout error of the exact-SVD reference. This indicates that inverse iteration and Householder-based deflation introduce little additional error compared with exact truncation.

**Kernel Ablation** Table 4 isolates the effects of factorized computation and kernel fusion on Qwen3.5-4B (r15). Reconstructing and refactorizing the dense state is approximately 7× slower than Dense even with subspace iteration, and 90× slower with exact eigendecomposition. Implementing the factorized algorithm in PyTorch is also 2.5–2.8× slower than Dense, whereas the fused Triton kernel achieves approximately 3.5× speedup. These results demonstrate that both avoiding dense-state reconstruction and kernel fusion are essential for efficient online subspace tracking.

| _µ_s per layer (ReBasis-r15) | _B_ = 64 | _B_ = 128 | _B_ = 256 | vs. Dense |
|---|---|---|---|---|
| Dense (vLLM, FP32 state) | 183.9 | 368.8 | 738.0 | 1.00× |
| ReBasis, fused Triton | **51.3** | **103.6** | **211.8** | 3.48–3.58× |
| ReBasis, unfused PyTorch | 502.0 | 935.7 | 2,092 | 0.35–0.39× |
| Dense round-trip, subspace iteration | 1,228 | 2,560 | 5,205 | 0.14–0.15× |
| Dense round-trip, exact eigh | 16,647 | 33,150 | 66,652 | 0.01× |

Table 4: Kernel ablation on Qwen3.5-4B (ReBasis-r15), reporting per-layer state update latency averaged over three runs. The exact-eigh round-trip is measured without CUDA graphs because cuSOLVER does not support graph capture.

## D Analysis Details

### D.1 Low-Rank Structure and Subspace Drift

**Setup** For Figure 2, we use four AIME 2026 problems (MathArena IDs 9, 11, 13, and 18) and teacher-force the first 16,384 tokens of each model's dense generation. Recurrent states are recomputed in FP32, with SVD and eigendecomposition performed in FP64. We include all recurrent heads and measure at six positions _p_ = 4,096, 6,144, . . . , 14,336. For each head, measurements are averaged over the four problems and six positions, and we report the median and interquartile range across heads.

**Shared Subspace Measurement** For Figure 2(c), we construct a shared subspace from the normalized state Gram matrices within each window:

$$
G_W = \sum_{s=p-W+1}^{p} \frac{S_s S_s^\top}{\|S_s\|_F^2}. \tag{16}
$$

We report the smallest dimension _m_ whose top eigenvalues capture at least 99.7% of tr(_G<sub>W</sub>_), corresponding to 99.7% average normalized state energy across the window.

### D.2 Basis Refresh Analysis

**Setup** For Figure 3, we evaluate basis refresh intervals on Qwen3.5-4B/9B using the first 16,384 tokens of dense-generated AIME 2026 trajectories under teacher forcing. For each recurrent layer, we maintain an uncompressed reference state using the same incoming layer inputs.

**Basis Refresh** Every _k_ tokens, we recompute the top-16 basis _U_ from the reference state and reset the compressed state to _UU_<sup>⊤</sup>_S_. Between refreshes, the compressed state is updated recurrently and projected onto the fixed basis. We compute readouts from the compressed state and report ∆NLL relative to Dense. While _k_ = 1 provides a per-step projection oracle, ReBasis updates its basis at every token without access to the uncompressed reference.

**Offline Basis** For the offline basis, we compute the top-16 eigenvectors of $\sum_{t=1}^{16,384} S_t S_t^\top$ from the dense trajectory for each layer and head. We initialize the compressed state by projecting the prompt-end state onto this basis and keep it fixed throughout decoding.

Figure 8: State error of ReBasis-r15 relative to the per-step rank-16 oracle error, median per 2,048-token window of generated tokens.

### D.3 Oracle Comparison

**Setup** For Figure 5, we use the same four AIME 2026 problems and dense-generated trajectories as in Figure 2, focusing on Qwen3.5-4B/9B. After dense prefill, each compression method runs independently under teacher forcing, allowing approximation errors to propagate across layers. For each run, we maintain an uncompressed reference state using the same incoming layer inputs.

**Sampling** We sample every 128 generated tokens across all 24 GDN layers and 32 heads, yielding 393,216 samples per model and method.

### D.4 Speedup Measurements

**Setup** For Figure 6, all speed measurements are conducted on a single NVIDIA RTX PRO 6000 Blackwell (96 GB) GPU using vLLM 0.29 with CUDA graphs and the same ReBasis configurations as the accuracy experiments.

**Decoding Speed.** For Figure 6(b,c), we submit a batch of _B_ requests with _L_ random prompt tokens each and generate 128 tokens per request. We measure time per output token (TPOT) as the mean decode-step latency and report speedup as the ratio of Dense TPOT to ReBasis TPOT.

**Kernel Latency** For Figure 6(a), we compare the vLLM dense kernel with the ReBasis kernel using the GDN shape (32 heads, 128×128) and Mamba2 shape (128 heads, 80 × 128). We capture 24 GDN or 8 Mamba2 layers with independent state buffers in a single CUDA graph and report the average per-layer latency over repeated replays.

### D.5 Qualitative Subspace Analysis

**Problem** For Figure 7, we use Problem 9 from AIME 2026:

Joanne has a blank fair six-sided die and six stickers each displaying a different integer from 1 to 6. Joanne rolls the die and then places the sticker labeled 1 on the top face of the die. She then rolls the die again, places the sticker labeled 2 on the top face, and continues this process to place the rest of the stickers in order. If the die ever lands with a sticker already on its top face, the new sticker is placed to cover the old sticker.

Let _p_ be the conditional probability that at the end of the process exactly one face has been left blank, given that all the even-numbered stickers are visible on faces of the die. Then _p_ can be written as _m_/_n_, where _m_ and _n_ are relatively prime positive integers. Find _m_ + _n_.

**Setup** We replay the 200-token prompt and the first 16,384 tokens of a solution generated by dense Qwen3.5-4B, using teacher forcing to fix the input sequence. The prompt is processed with dense recurrent states, which are compressed to rank 15 at the start of decoding. We then run ReBasis-r15, passing its outputs normally between layers. In parallel, we maintain an uncompressed reference recurrence for each GDN layer using the same incoming layer inputs. This produces a full recurrent state _S<sub>t</sub>_ ∈ ℝ<sup>128×128</sup> for each head without affecting the model's forward computation.

We focus on layer 28, head 13, a slowly decaying head whose past writes are attenuated to approximately 1/_e_ of their original weight after 1,245 tokens. Among the examined long-memory heads, it yields 15 word-associated directions, the second-highest count after layer 0, head 11 (22 directions).

**Direction Identification** Starting at token 1,024, we examine the full state _S<sub>t</sub>_ every 512 tokens and extract its top 10 left singular vectors, considering both signs of each vector. For each candidate direction, we identify the 30 token keys with the largest projections onto that direction. If at least 10 correspond to the same word, we associate the direction with that word. When a word is identified at multiple steps, we retain the direction with the highest matching fraction.

This procedure identifies "face" at token 4,096 (20 of 30 keys) and "values" at token 11,264 (14 of 30 keys). Each selected direction is held fixed throughout the subsequent analysis.

**Direction Capture** For a selected unit direction _u_ and an orthonormal rank-15 basis _B<sub>t</sub>_, we measure its subspace capture as

$$
C_t(u; B_t) = 100 \left\| B_t^\top u \right\|_2^2. \tag{17}
$$

For ReBasis, _B<sub>t</sub>_ = _U<sub>t</sub>_ is the retained basis, recorded every 64 tokens. For the oracle, _B<sub>t</sub>_ consists of the top 15 left singular vectors of the full reference state _S<sub>t</sub>_, computed every 512 tokens. In Figure 7, black ticks indicate occurrences of the corresponding word in the generated solution. Shaded regions mark the reasoning phases involving die faces (approximately 0–5,500 tokens) and sequences of values (from approximately 5,500 tokens onward).

**Interpretation.** Because each word-associated direction is selected from the dominant singular vectors of the full state, its oracle capture is necessarily near 100% at the selection step. The meaningful comparison is therefore how closely ReBasis follows the oracle as these directions gain or lose prominence over time. This analysis illustrates subspace adaptation in one selected head and trajectory, rather than establishing that individual words are explicitly stored or retrieved.

## E Degradation versus Natural Generation Length

**Setup** We examine how compression affects accuracy and generation behavior as a function of natural generation length. For each problem, we define natural length as the median Dense generation length across four seeds and group requests into four buckets: _<_ 4k, 4–16k, 16–32k, and _>_ 32k tokens. Across benchmarks, we report the paired accuracy difference from Dense (percentage points) and the fraction of generations reaching the 81,920-token cap. Statistical significance is determined using 95% confidence intervals computed over problem-level mean differences across seeds.

**Results** As shown in Table 5, ReBasis maintains accuracy close to Dense across all length buckets, with no statistically significant degradation even beyond 32k tokens. Its generation cap rates also remain largely comparable to Dense. In contrast, DAMP performs well on short generations in GDN models but degrades sharply on longer ones, losing 15.5–26.6 percentage points beyond 32k tokens, accompanied by substantially higher cap rates. State Reduction and GHOST exhibit substantial accuracy losses even on short generations, while DSQ degrades sharply beyond 4k tokens, frequently reaching the generation cap. Overall, these results demonstrate that ReBasis preserves accuracy and generation stability across a wide range of reasoning lengths, unlike existing compression methods.

| Model | Method | <4k | 4–16k | 16–32k | >32k |
|---|---|---|---|---|---|
| Qwen3.5-4B | _requests_ | 2,192 | 3,552 | 1,188 | 640 |
| Qwen3.5-4B | Dense | – / 0.0 | – / 0.0 | – / 0.6 | – / 18.1 |
| Qwen3.5-4B | ReBasis | −0.5 / 0.0 | +0.3 / 0.0 | +0.1 / 0.3 | −2.8 / 13.1 |
| Qwen3.5-4B | DAMP | −0.2 / 0.0 | −0.3 / 0.1 | −**2.8** / 9.6 | −**26.6** / 75.3 |
| Qwen3.5-4B | State Reduction | −**2.4** / 1.2 | −**5.9** / 2.4 | −**16.6** / 14.7 | −**29.7** / 52.5 |
| Qwen3.5-4B | DSQ | −**2.2** / 0.4 | −**21.1** / 26.3 | −**56.1** / 90.7 | −**42.8** / 98.0 |
| Qwen3.5-9B | _requests_ | 2,300 | 3,608 | 1,084 | 580 |
| Qwen3.5-9B | Dense | – / 0.0 | – / 0.0 | – / 0.1 | – / 11.6 |
| Qwen3.5-9B | ReBasis | +0.1 / 0.0 | −0.7 / 0.0 | −1.0 / 0.4 | −2.6 / 19.7 |
| Qwen3.5-9B | DAMP | −0.3 / 0.0 | 0.0 / 0.1 | −0.3 / 3.0 | −**15.5** / 53.1 |
| Qwen3.5-9B | State Reduction | −**15.9** / 4.8 | −**22.5** / 9.5 | −**36.0** / 22.6 | −**35.7** / 39.8 |
| Qwen3.5-9B | DSQ | −**1.6** / 0.3 | −**14.7** / 20.3 | −**54.7** / 89.7 | −**45.3** / 99.1 |
| Qwen3.6-35B-A3B | _requests_ | 3,156 | 2,688 | 1,192 | 536 |
| Qwen3.6-35B-A3B | Dense | – / 0.0 | – / 0.0 | – / 0.1 | – / 10.3 |
| Qwen3.6-35B-A3B | ReBasis | 0.0 / 0.0 | −**1.0** / 0.1 | +0.4 / 0.1 | −0.9 / 11.6 |
| Qwen3.6-35B-A3B | DAMP | −0.4 / 0.0 | −0.9 / 0.0 | −**5.3** / 1.8 | −**24.6** / 40.3 |
| Qwen3.6-35B-A3B | State Reduction | −**2.8** / 0.0 | −**3.9** / 0.3 | −**9.4** / 3.2 | −**24.6** / 25.9 |
| Qwen3.6-35B-A3B | DSQ | −**5.1** / 0.9 | −**53.6** / 14.6 | −**78.8** / 31.4 | −**55.4** / 32.6 |
| Nemotron-Nano-9B-v2 | _requests_ | 4,836 | 1,952 | 620 | 164 |
| Nemotron-Nano-9B-v2 | Dense | – / 0.2 | – / 0.5 | – / 1.1 | – / 2.4 |
| Nemotron-Nano-9B-v2 | ReBasis | −0.2 / 0.1 | +1.3 / 0.5 | +0.8 / 0.5 | +3.7 / 1.8 |
| Nemotron-Nano-9B-v2 | DAMP | −**17.2** / 14.2 | −**48.8** / 48.9 | −**39.4** / 72.3 | −**25.6** / 72.0 |
| Nemotron-Nano-9B-v2 | GHOST | −**18.2** / 11.4 | −**47.7** / 47.6 | −**37.7** / 63.9 | −**23.2** / 59.1 |
| Nemotron-Nano-9B-v2 | DSQ | −**1.3** / 0.6 | −**11.8** / 16.8 | −**36.3** / 83.4 | −**25.0** / 95.7 |
| Nemotron-3.5-Lightning 30B-A3B | _requests_ | 5,244 | 1,156 | 548 | 624 |
| Nemotron-3.5-Lightning 30B-A3B | Dense | – / 0.0 | – / 0.0 | – / 0.2 | – / 3.2 |
| Nemotron-3.5-Lightning 30B-A3B | ReBasis | +0.3 / 0.0 | −1.5 / 0.0 | −0.2 / 0.7 | +0.8 / 1.4 |
| Nemotron-3.5-Lightning 30B-A3B | DAMP | −0.2 / 0.0 | −**8.8** / 3.7 | −**21.5** / 10.9 | −**33.7** / 19.1 |
| Nemotron-3.5-Lightning 30B-A3B | GHOST | −**17.0** / 4.3 | −**46.5** / 20.6 | −**46.7** / 19.9 | −**40.9** / 24.8 |
| Nemotron-3.5-Lightning 30B-A3B | DSQ | −0.2 / 0.2 | −**9.9** / 10.3 | −**44.9** / 62.2 | −**48.6** / 95.7 |

Table 5: Accuracy difference from Dense (percentage points) / generation cap rate (%) by natural generation length. Results are paired by problem and seed. Bold indicates that the problem-clustered 95% confidence interval excludes zero. The _requests_ row reports the number of Dense requests in each bucket.

## F Paired Accuracy Differences

**Setup** We assess accuracy differences between each compression method and Dense using problem-level paired comparisons. For each problem, we compute the accuracy difference across four matched seeds and average these differences to obtain a single problem-level estimate. We report the mean difference (∆, in percentage points) and its 95% confidence interval using a paired _t_-test, treating problems rather than individual generations as independent samples. A confidence interval excluding zero indicates statistical significance at the 5% level.

**Results** Across five models and six benchmarks, ReBasis shows no statistically significant difference from Dense in 40 of 42 benchmark comparisons. In contrast, existing baselines exhibit significant accuracy degradation in 86 of 90 comparisons. Although ReBasis occasionally achieves higher or lower accuracy than Dense, most differences are not statistically distinguishable from zero, whereas existing baselines show widespread degradation.

| Model | Method | MATH-500 | AIME26 | HMMT26 |
|---|---|---|---|---|
| Qwen3.5-4B | ReBasis-r15 | −0.3 [−0.9, +0.2] | 0.0 [−5.5, +5.5] | −0.8 [−6.4, +4.9] |
| Qwen3.5-4B | DAMP | **−3.6 [−5.1, −2.2]** | **−19.2 [−29.2, −9.2]** | **−18.2 [−29.8, −6.6]** |
| Qwen3.5-4B | State Red. | **−6.2 [−7.9, −4.5]** | **−25.8 [−39.4, −12.3]** | **−34.8 [−47.9, −21.7]** |
| Qwen3.5-4B | DSQ | **−38.2 [−42.2, −34.3]** | **−81.7 [−92.3, −71.0]** | **−63.6 [−79.2, −48.1]** |
| Qwen3.5-9B | ReBasis-r15 | −0.1 [−0.5, +0.2] | 0.0 [−4.2, +4.2] | 0.0 [−7.0, +7.0] |
| Qwen3.5-9B | DAMP | **−0.9 [−1.5, −0.3]** | **−15.0 [−24.4, −5.6]** | **−9.8 [−18.4, −1.3]** |
| Qwen3.5-9B | State Red. | **−18.2 [−20.5, −15.9]** | **−42.5 [−56.8, −28.2]** | **−51.5 [−64.2, −38.8]** |
| Qwen3.5-9B | DSQ | **−29.5 [−33.2, −25.8]** | **−85.8 [−96.1, −75.5]** | **−65.9 [−80.4, −51.4]** |
| Qwen3.6-35B-A3B | ReBasis-r15 | −0.2 [−0.9, +0.5] | 0.0 [−3.5, +3.5] | −1.5 [−7.4, +4.3] |
| Qwen3.6-35B-A3B | DAMP | **−2.1 [−3.1, −1.1]** | **−12.5 [−21.9, −3.1]** | **−24.2 [−37.1, −11.4]** |
| Qwen3.6-35B-A3B | State Red. | **−2.4 [−3.3, −1.4]** | **−9.2 [−18.2, −0.2]** | **−15.9 [−24.7, −7.1]** |
| Qwen3.6-35B-A3B | DSQ | **−55.1 [−59.0, −51.3]** | **−90.0 [−99.0, −81.0]** | **−81.1 [−93.4, −68.7]** |
| Nemotron-Nano-9B-v2 | ReBasis-r15 | +0.1 [−0.5, +0.8] | −4.2 [−11.1, +2.8] | +2.3 [−5.2, +9.7] |
| Nemotron-Nano-9B-v2 | ReBasis-r7 | −0.2 [−1.0, +0.6] | −3.3 [−10.6, +3.9] | +6.1 [−1.3, +13.4] |
| Nemotron-Nano-9B-v2 | DAMP | **−26.7 [−29.6, −23.8]** | **−73.3 [−87.0, −59.7]** | **−47.0 [−61.1, −32.8]** |
| Nemotron-Nano-9B-v2 | GHOST | **−25.3 [−28.4, −22.2]** | **−73.3 [−86.7, −59.9]** | **−41.7 [−55.3, −28.1]** |
| Nemotron-Nano-9B-v2 | DSQ | **−6.8 [−8.6, −4.9]** | **−39.2 [−53.2, −25.2]** | **−26.5 [−39.2, −13.8]** |
| Nemotron-3.5-Lightning-30B-A3B | ReBasis-r15 | +0.5 [−0.3, +1.2] | −1.7 [−6.5, +3.2] | +4.5 [−3.0, +12.0] |
| Nemotron-3.5-Lightning-30B-A3B | ReBasis-r7 | 0.0 [−0.8, +0.8] | −3.3 [−8.7, +2.0] | +3.0 [−6.0, +12.1] |
| Nemotron-3.5-Lightning-30B-A3B | DAMP | **−2.5 [−3.8, −1.2]** | **−28.3 [−42.1, −14.5]** | **−32.6 [−45.2, −19.9]** |
| Nemotron-3.5-Lightning-30B-A3B | GHOST | **−26.4 [−29.8, −23.1]** | **−82.5 [−94.3, −70.7]** | **−63.6 [−78.2, −49.1]** |
| Nemotron-3.5-Lightning-30B-A3B | DSQ | **−2.5 [−3.7, −1.2]** | **−35.0 [−49.2, −20.8]** | **−37.9 [−51.4, −24.4]** |

Table 6: Paired accuracy differences on mathematics benchmarks. Values are paired accuracy differences (percentage points) from Dense with 95% confidence intervals; bold indicates intervals excluding zero.

| Model | Method | LCBv6 | MMLU-Pro | GPQA-D |
|---|---|---|---|---|
| Qwen3.5-4B | ReBasis-r15 | 0.0 [−2.7, +2.7] | 0.0 [−1.0, +1.1] | −1.1 [−3.3, +1.0] |
| Qwen3.5-4B | DAMP | **−3.6 [−6.9, −0.3]** | −0.5 [−1.5, +0.5] | **−7.3 [−10.9, −3.8]** |
| Qwen3.5-4B | State Red. | **−24.4 [−29.8, −19.0]** | **−4.9 [−6.3, −3.4]** | **−15.7 [−20.0, −11.3]** |
| Qwen3.5-4B | DSQ | **−21.9 [−27.8, −16.1]** | **−11.0 [−12.7, −9.4]** | **−29.7 [−34.5, −24.8]** |
| Qwen3.5-9B | ReBasis-r15 | **−4.4 [−7.7, −1.1]** | −0.4 [−1.3, +0.4] | −0.4 [−2.4, +1.7] |
| Qwen3.5-9B | DAMP | **−6.3 [−9.9, −2.7]** | −0.2 [−1.1, +0.7] | −1.1 [−3.8, +1.5] |
| Qwen3.5-9B | State Red. | **−59.7 [−66.8, −52.7]** | **−19.4 [−21.3, −17.5]** | **−25.5 [−30.1, −20.9]** |
| Qwen3.5-9B | DSQ | **−29.4 [−35.7, −23.0]** | **−7.0 [−8.4, −5.6]** | **−26.1 [−31.1, −21.1]** |
| Qwen3.6-35B-A3B | ReBasis-r15 | −1.7 [−5.2, +1.8] | 0.0 [−0.8, +0.7] | −1.3 [−3.8, +1.2] |
| Qwen3.6-35B-A3B | DAMP | **−11.6 [−15.9, −7.4]** | −0.8 [−1.8, +0.1] | **−5.9 [−8.7, −3.2]** |
| Qwen3.6-35B-A3B | State Red. | **−23.7 [−29.2, −18.1]** | **−4.1 [−5.3, −2.8]** | **−9.0 [−12.1, −5.9]** |
| Qwen3.6-35B-A3B | DSQ | **−49.4 [−56.6, −42.2]** | **−20.4 [−22.5, −18.3]** | **−56.1 [−61.2, −50.9]** |
| Nemotron-Nano-9B-v2 | ReBasis-r15 | +2.1 [−0.7, +4.9] | +0.4 [−0.6, +1.3] | −0.1 [−2.8, +2.5] |
| Nemotron-Nano-9B-v2 | ReBasis-r7 | 0.0 [−3.4, +3.4] | −0.4 [−1.5, +0.6] | 0.0 [−3.2, +3.2] |
| Nemotron-Nano-9B-v2 | DAMP | **−51.0 [−58.4, −43.5]** | **−20.1 [−22.1, −18.1]** | **−39.5 [−45.3, −33.8]** |
| Nemotron-Nano-9B-v2 | GHOST | **−38.0 [−44.7, −31.2]** | **−22.2 [−24.5, −20.0]** | **−43.6 [−49.4, −37.8]** |
| Nemotron-Nano-9B-v2 | DSQ | **−26.5 [−32.8, −20.2]** | **−2.1 [−3.1, −1.0]** | **−14.9 [−19.1, −10.7]** |
| Nemotron-3.5-Lightning-30B-A3B | ReBasis-r15 | 0.0 [−2.6, +2.6] | −0.2 [−1.0, +0.7] | −0.3 [−3.3, +2.8] |
| Nemotron-3.5-Lightning-30B-A3B | ReBasis-r7 | **−4.0 [−6.9, −1.1]** | −0.4 [−1.3, +0.4] | −2.4 [−5.3, +0.5] |
| Nemotron-3.5-Lightning-30B-A3B | DAMP | **−33.0 [−39.8, −26.2]** | **−2.0 [−3.0, −1.0]** | **−7.6 [−11.5, −3.7]** |
| Nemotron-3.5-Lightning-30B-A3B | GHOST | **−55.5 [−62.6, −48.5]** | **−17.6 [−19.6, −15.5]** | **−29.7 [−34.9, −24.4]** |
| Nemotron-3.5-Lightning-30B-A3B | DSQ | **−31.1 [−38.0, −24.2]** | **−5.1 [−6.4, −3.8]** | **−20.7 [−25.7, −15.7]** |

Table 7: Paired accuracy differences on coding and knowledge benchmarks. Values are paired accuracy differences (percentage points) from Dense with 95% confidence intervals; bold indicates intervals excluding zero.
