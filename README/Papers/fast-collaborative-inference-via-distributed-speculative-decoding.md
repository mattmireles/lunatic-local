# Fast Collaborative Inference via Distributed Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Ce Zheng, Ke Zhang, Chen Sun, Wenqi Zhang, Qiong Liu, Angesom Ataklity Tesfay
> - **Venue/status:** Journal of Information and Intelligence
> - **Published:** 2026-01; arXiv 2025-12-18; revision 2026-01-12
> - **Identifier:** DOI 10.1016/j.jiixd.2025.12.008; arXiv:2512.16273v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2512.16273v2) · [Publication](https://doi.org/10.1016/j.jiixd.2025.12.008)
> - **Ingest source:** `README/Papers/pdfs/fast-collaborative-inference-via-distributed-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2512.16273))
> - **Source SHA-256:** `914bf04c3315403ac42a10add355d3f6be3d63b208508766c8c5c99ad25899c8`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — D · What sampling or numerical contract must verification preserve?
- [Nucleus Speculative Decoding: Plausibility-Aware Verification Beyond Exact Distribution](./nucleus-speculative-decoding-plausibility-aware-verification-beyond-exact.md) — Compare how truncation changes support and rejection probabilities.
- [Qrita: High-performance Top-k and Top-p Algorithm for GPUs using Pivot-based Truncation and Selection](./qrita-high-performance-top-k-and-top-p-algorithm-for-gpus-using-pivot-based.md) — Compare how truncation changes support and rejection probabilities.
- **Papers:** [AsymSpec: Efficient Cloud-Edge Speculative Decoding over Asymmetric Networks](./asymspec-efficient-cloud-edge-speculative-decoding-over-asymmetric-networks.md) — cites this paper (arXiv:2512.16273)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Multi-Draft Speculative Sampling: Canonical Decomposition and Theoretical Limits](./multi-draft-speculative-sampling-canonical-decomposition-and-theoretical-limits.md) — cited in references (arXiv:2410.18234)

---

# Fast Collaborative Inference via Distributed Speculative Decoding

Ce ZHENG<sup>a</sup>, Ke ZHANG<sup>b,∗</sup>, Chen SUN<sup>c,∗∗</sup>, Wenqi ZHANG<sup>c</sup>, Qiong LIU<sup>d</sup> and Angesom Ataklity Tesfay<sup>e</sup>

<sup>a</sup>Department of Network Intelligence, Pengcheng Laboratory, Shenzhen, Guangdong, China

<sup>b</sup>Department of Computer Science and Communications Engineering, Waseda University, Tokyo, Japan

<sup>c</sup>Wireless Netowork Research Department, SONY Research and Development Center, Beijing, China

<sup>d</sup>Sorbonne Université, CNRS, LIP6, Paris, France

<sup>e</sup>Laboratoire Électronique Ondes et Signaux, Université Gustave Eiffel, Lille, France

> ∗Corresponding author
> ∗∗Principal corresponding author
> zhengc@pcl.ac.cn (C. ZHENG); zhangke@moegi.waseda.jp (K. ZHANG); chen.sun@sony.com (C. SUN); wenqi.zhang@sony.com (W. ZHANG); qiong.liu@lip6.fr (Q. LIU); angesom-ataklity.tesfay@univ-eiffel.fr (A.A. Tesfay)
>
> ORCID(s): 0000-0001-7389-6010 (C. ZHENG)

**Keywords:** Collaborative Inference; Speculative Decoding; Truncated Sampling; Multi-Candidate; Token Tree

**A B S T R A C T**

Speculative decoding accelerates large language model (LLM) inference by allowing a small draft model to predict multiple future tokens for verification by a larger target model. In AI-native radio access networks (AI-RAN), this enables device–edge collaborative inference but introduces significant uplink overhead, as existing distributed speculative decoding schemes transmit full vocabulary logits at every step. We propose a sparsify-then-sample strategy, Truncated Sparse Logits Transmission (TSLT), which transmits only the logits and indices of a truncated candidate set. We provide theoretical guarantees showing that the acceptance rate is preserved under TSLT. TSLT is further extended to multi-candidate case, where multiple draft candidates per step increase acceptance probability. Experiments show that TSLT significantly reduces uplink communication while maintaining end-to-end inference latency and model quality, demonstrating its effectiveness for scalable, communication-efficient distributed LLM inference in future AI-RAN systems.

## 1. Introduction

Large language models (LLMs) have reshaped artificial intelligence, powering applications from content generation to intelligent decision support. Meanwhile, AI-native radio access networks (AI-RANs)—which integrate communication and computation within the wireless infrastructure—provide a promising platform for real-time, LLM-enabled intelligence [6]. Nevertheless, realizing efficient LLM inference in such heterogeneous AI-RAN environments remains challenging: devices are constrained by limited memory, energy, and computational capabilities, whereas server-side computation suffers from latency, performance jitter, and mobility-induced disruptions. Meanwhile, the autoregressive nature of large models introduces token-wise dependencies that hinder efficient partitioning across devices and servers, including pipeline and sequence parallelism [3].

These limitations motivate a new **_collaborative inference_** paradigm in which lightweight small language models (SLMs) on devices interact with more capable LLMs hosted at base stations or edge servers [2, 4]. For example, [2] introduces an adaptive routing mechanism that allocates tasks between the SLM and LLM based on computational demand and output fidelity. Similarly, [4] proposes a draft-and-verify scheme where SLM token outputs are filtered through a tunable probability threshold, balancing inference cost and model accuracy. While earlier collaborative schemes improved responsiveness, they often did so at the cost of degraded inference accuracy. Consequently, **_speculative decoding (SD)_** was proposed to accelerate inference by having the SLM generate a sequence of draft tokens autoregressively, which are then verified in parallel by the LLM on the same node, preserving output fidelity [1, 7]. Extending this paradigm, **_distributed speculative decoding (DSD)_** accelerates collaborative inference between SLM and LLM by executing the SLM locally and offloading verification to an edge server [10, 12, 22, 23]. However, DSD entails frequent communication between the SLM and LLM, including transmitting draft token sequences and their probability distributions, which can introduce substantial delays—especially under constrained uplink conditions—and may degrade overall decoding performance.

DSD was first introduced by [22], demonstrating how tuning the number of draft tokens can balance communication overhead and computation, thereby reducing end-to-end latency and energy consumption in wireless scenarios. Building on this idea, [16] conducted a case study on the Vehicles-OpenImage dataset, showing that DSD using a small on-device InternVL2-2B model and a large edge InternVL2-26B model can significantly improve inference speed while maintaining output accuracy. In parallel, [19] explores a complementary collaboration paradigm, proposing HAT, a hybrid U-shaped inference and SD framework that partitions the LLM into three submodels and exchanges hidden states rather than raw tokens. Despite the advantages of DSD, its practical deployment is constrained by substantial communication costs. To tackle this bottleneck, [12] proposes an uncertainty-aware opportunistic hybrid language model (U-HLM) that skips uplink transmission for tokens likely to be accepted, while [11] further extends this work with a Top-$K$ truncated vocabulary compression scheme; however, both methods introduce extra computation and inevitably degrade inference accuracy. Such degradation is particularly problematic for robotic control, where even small errors can propagate through the perception–decision–control pipeline, destabilizing action generation, causing trajectory drift, and potentially leading to unsafe behaviors [13, 14]. Such concerns have spurred growing interest in _lossless_ DSD, with the aim of reducing communication overhead while preserving exact LLM outputs, though research in this direction remains relatively scarce. For instance, [10] introduces _distributed split speculative decoding_ (DSSD), which partitions the verification phase between device and edge, sending a single vocabulary distribution in a downlink instead of multiple distributions in an uplink as in DSD. What is more, existing DSD-based approaches, ranging from lossy methods such as U-HLM to the lossless DSSD, have been limited to single-candidate decoding and have not considered multi-candidate approaches, in which multiple draft token sequences are generated and verified in parallel to improve decoding efficiency and reduce end-to-end latency [5, 8, 9, 20].

To mitigate the excessive vocabulary transmission overhead in DSD, we propose a _sparsify-then-sample_ strategy that performs Top-$K$ or Top-$p$ sampling over the vocabulary. Specifically, transmitting the full probability distribution scales linearly with the vocabulary size; for instance, a 32K vocabulary with FP16 representation generates roughly 500 KB per token. By first truncating the distribution to the Top-$K$ or Top-$p$ entries and then re-normalizing, our method significantly reduces the effective vocabulary size and communication cost while ensuring lossless inference. Unlike the prior work [11], which directly truncates the distribution by retaining only the Top-$K$ entries—thereby distorting the residual probabilities and resulting in lossy inference—our sparsify-then-sample scheme preserves the full probability mass of the truncated distribution, guaranteeing lossless inference. Building on this design, we extend the approach to the multi-candidate (MC) regime, enabling parallel generation and verification of multiple draft sequences. A detailed algorithmic workflow is provided; although the procedure is complex, it is clearly structured and readily understandable. This is accompanied by a comprehensive analysis, with particular emphasis on its impact on the acceptance rate. In the MC regime, the communication overhead scales with the size of the generated token tree, depending on both its depth and breadth. In the experimental evaluation, we first computed the cumulative probability mass of the Top-$k$ entries under different values of $k$, confirming the sparsity of the output distribution and thereby demonstrating the feasibility of our sparsification approach. Next, we reported the acceptance rates corresponding to various $k$ values, which empirically validate our theoretical analysis. Finally, we measured the speedup achieved by our method, showing the performance improvement compared to inference using a single large model.

Therefore, our contributions are: **_1). Sparsify-then-sample for lossless inference_**: a sparsification strategy that truncates and re-normalizes the output distribution, significantly reducing communication overhead while ensuring lossless inference with analysis on robustness of acceptance rate. **_2). Extension to MC regime_**: Generalization to multiple draft sequences, with a clearly structured yet comprehensive algorithm that maintains robust acceptance rates. **_3). Empirical validation_**: Experiments confirm output sparsity, validate acceptance-rate robustness, and demonstrate speedup compared to standalone LLM inference.

The remainder of this paper is organized as follows. Section 2 introduces the system model and problem formulation. Section 3 presents the our Sparsify-then-sample Strategy. Section 4 extends the approach to multi-candidate speculative decoding scenarios. Section 5 details the experimental setup and discusses the results. Finally, Section 6 concludes the paper and outlines potential directions for future work.

## 2. System model

We first consider a single-candidate DSD (SC-DSD) scenario, where a SLM runs locally on the device, while a more powerful LLM resides at the base station (BS) [12, 22]. Both models share the same tokenizer and hence the same vocabulary $\mathcal{V}$. Fig. 1 illustrates the workflow of the DSD process. For simplicity and in line with most prior work, we assume that both models share the same tokenizer and hence the same vocabulary $\mathcal{V}$.

**Remark.** This shared-vocabulary assumption is strong: in practice, the device and server models may have different vocabularies, which could lead to token mapping issues or decoding mismatches. Recent studies have proposed strategies to handle heterogeneous vocabularies in speculative decoding, such as string-level remapping and adaptive drafter mechanisms [15, 17]. Implementing such cross-vocabulary support is left for future work, while our current study focuses on the simpler shared-vocabulary setting for clarity and tractability.

### 2.1. Distributed speculative decoding

As shown in Fig. 1, the SLM produces 𝐿 candidate tokens in an autoregressive manner, while the LLM performs parallel verification, retaining the accepted tokens and regenerating replacements for those that are rejected. The detailed procedure is presented in Algorithm 1, 2, 3. Specifically, _1)._ SLM first generates 𝐿 tokens $𝑥_𝑖 ∼ 𝑄(𝑥)$ as described in Algorithm 2, and then _2)._ sends $𝒳 = [𝑥_1, ⋯, 𝑥_𝐿]$ and $𝒬 = [𝑄_1(𝑥), ⋯, 𝑄_𝐿(𝑥)]$ to BS.<sup>1</sup> _3)._ At the BS, following Algorithm 3, the LLM is first run once to get $𝒫 = [𝑃_1(𝑥), ⋯, 𝑃_{𝐿+1}(𝑥)]$. Then it verifies the received tokens 𝒳 in parallel and outputs the verified token $𝒳_{𝑣𝑒𝑟𝑖} = [𝑥_1, ⋯, 𝑥_𝑗]$. _4)._ The BS sends back $𝑥_𝑗$ together with its index 𝑗 for prefix update at the device.<sup>2</sup> The procedure continues until completion.

> 1To reduce communication overhead, the device transmits only the indices of the drafted tokens within the vocabulary rather than their full string representations. For clarity of presentation, we still depict tokens in Fig. 1 and Alg. 1.

> 2As $\mathcal{X}$ is already stored locally, only $x_j$ and $j$ are transmitted.

**Algorithm 1** Single-Candidate DSD

```text
⊳ Device (Token Sequence Drafting):
Input: Prefix, SLM – M_q, token length – L
X, Q ← TokSeqDraft(Prefix, L)
Output: X = [x_1, ⋯, x_L] and Q = [Q_1(x), ⋯, Q_L(x)]
⊳ Uplink Transmission:
Send tokens X and Q to the BS via uplink transmission
⊳ Edge (Token Sequence Verification):
Input: Prefix, LLM – M_p, X, Q
X_veri, Q ← TokSeqVeri(Prefix, X, Q)
Output: X_veri = [x_1, ⋯, x_j]
⊳ Downlink Transmission & Prefix Update
Send x_j and j back to device
Update Prefix = Prefix ⊕ X_veri for at both device and edge
```

**Algorithm 2** TOKSEQDRAFT

```text
Device: Initialize y = []
Input: Prefix, SLM – M_q, token length – L
⊳ Sample L tokens autoregressively:
for i = 1 to L do
  Q_i(x) ← M_q(prefix ⊕ y)
  Sample x_i ∼ Q_i(x)
  y = y ⊕ x_i
end for
Output: X = [x_1, ⋯, x_L] and Q = [Q_1(x), ⋯, Q_L(x)]
```

**Algorithm 3** TOKSEQVERI

```text
⊳ Verification Process
Edge: Initialize j = 1, Flag = 1
Input: Prefix, LLM – M_p, X, Q
⊳ Run M_p in parallel
P = [P_1(x), ⋯, P_{L+1}(x)] ← M_q(prefix ⊕ X)
while j ≤ L & Flag = 1 do
  Sample r_j ∼ U[0, 1]
  ⊳ Accept
  if r_j < min{1, q_j(x_j)/p_j(x_j)} then
    x_j is accepted
    j = j + 1
  ⊳ Reject and resample
  else
    x'_j ∼ norm(max(0, P_j(x) − Q_j(x)))
    x_j = x'_j
    Flag = 0
  end if
  if j = L + 1 then
    Sample x_{L+1} ∼ P_{L+1}(x)
  end if
end while
Output:
```

**Figure 1:** Single Candidate Distributed Speculative Decoding

### 2.2. Wireless communication

We ignore the downlink transmission latency in our system model, as it is significantly smaller than the uplink latency and does not affect the overall delay analysis.<sup>3</sup> For simplicity, we also assume that the uplink transmission of drafted token indices contributes negligibly to the total communication cost. More importantly, we model the uplink using an _effective data rate_ $R_{up}$, which can be interpreted as the post-HARQ goodput. This abstraction implicitly accounts for practical wireless link behaviors such as retransmissions, packet losses, and coding overhead, and is standard in edge inference and communication-efficient ML literature. Since these factors mainly scale the communication time by a constant factor, omitting an explicit link-layer model does not affect the relative speedup analysis.

> 3The downlink generally achieves higher data rates due to higher transmit power and more favorable propagation conditions. Moreover, in DSD, the downlink only delivers lightweight feedback (e.g., acceptance signals or corrected tokens).

Therefore, the communication time is

$$T_{comm} = \frac{D_{up}}{R_{up}}, \tag{1}$$

where

$$D_{up} = L \cdot D_{\mathcal{V}}, \tag{2}$$

$$D_{\mathcal{V}} = |\mathcal{V}| \cdot (b_{prob} + b_{idx}) \tag{3}$$

with $D_{\mathcal{V}}$ denoting the amount of data for a single vocabulary distribution, $|\cdot|$ the cardinality, $b_{prob}$ the bit-width of each probability value (e.g., $b_{prob} = 32$ for full precision or 16 for half precision), and $b_{idx}$ the bit-width for each token index. Using binary encoding for indices gives $b_{idx} = \lceil \log_2 |\mathcal{V}| \rceil$. Hence, we have

$$T_{comm} = L \cdot |\mathcal{V}| \cdot \frac{b_{prob} + b_{idx}}{R_{up}}. \tag{4}$$

### 2.3. Token throughput

Inference latency consists of three components: the on-device SLM drafting time, the edge-side LLM verification time, and the device–edge communication time. Following [21], we refer to one execution of Algorithm 1 as an “_oracle call_,” whose latency is given by

$$T_{oracle} = L \cdot T_{SLM} + T_{comm} + T_{LLM} \tag{5}$$

where $T_{SLM}$ and $T_{LLM}$ denote the runtime of a single execution of the SLM and LLM, respectively.

We follow [7] to define the acceptance rate as follows.

**Definition 2.1 (Acceptance Rate [7]).** _Given a prefix, the acceptance rate $\beta_i$ of a token $x \sim Q_i$ under speculative decoding is defined as_

$$\beta_i = \Pr[x \text{ is accepted} \mid x \sim Q_i]. \tag{6}$$

_The expected acceptance rate is_

$$\alpha = \mathbb{E}[\beta_i]. \tag{7}$$

Under this definition, the expected number of tokens generated in one oracle call is [7]

$$N_{oracle} = \frac{1 - \alpha^{L+1}}{1 - \alpha}. \tag{8}$$

Therefore, the token througput is

$$\Theta_{DSD} = \frac{N_{oracle}}{T_{oracle}} = \frac{\frac{1 - \alpha^{L+1}}{1 - \alpha}}{L\left(T_{SLM} + |\mathcal{V}|\frac{b_{prob} + b_{idx}}{R_{up}}\right) + T_{LLM}} \tag{9}$$

We introduce the speedup ratio $S_{inf}$ to quantify the performance gain of DSD over a standalone LLM:

**Definition 2.2 (Speedup Ratio).**

$$S_{inf} = \frac{\Theta_{DSD}}{\Theta_{LLM}}, \tag{10}$$

_where_ $\Theta_{LLM} = \frac{1}{T_{LLM}}$ _is the token throughput of standalone LLM._

This metric enables clear comparison with the baseline, eliminates hardware-dependent factors, and is widely used in prior works. It also facilitates bottleneck analysis and helps reveal how key parameters (e.g., $\alpha$ and $|\mathcal{V}|$) affect the achievable acceleration.

### 2.4. Problem formulation

Our objective is to maximize the token throughput achieved by DSD. Equivalently, we aim to maximize the speedup ratio $S_{inf}$, defined in (10). From (9) and (10), the speedup can be expressed as a function of key system parameters:

$$S_{inf} = S_{inf}(|\mathcal{V}|, \alpha, L, b_{prob}, b_{idx}, T_{SLM}, T_{LLM}, R_{up}). \tag{11}$$

Among these parameters, $𝑇_{𝑆𝐿𝑀}$ and $𝑇_{𝐿𝐿𝑀}$ are determined by the model architectures and hardware platform. The index bit-width $\lceil \log_2 |\mathcal{V}| \rceil$ is fixed once the vocabulary size is chosen. The probability quantization bit-width $𝑏_{𝑝𝑟𝑜𝑏}$ and the draft length 𝐿 are treated as predefined hyperparameters. The acceptance rate $α$, in turn, depends on the alignment between the SLM and LLM outputs, and is therefore also influenced by the effective vocabulary over which the logits are normalized.

While the hardware- and model-dependent parameters are fixed, the system performance can still be substantially improved by reducing the communication load per draft step. Notably, the vocabulary size $|\mathcal{V}|$ jointly determines the payload of each transmitted logits vector and the acceptance behavior in speculative decoding. This makes compressing the effective vocabulary—without compromising correctness—a key opportunity for boosting throughput.

Motivated by this observation, the next section introduces a sparsify-then-sample scheme that reduces the effective vocabulary size, lowers communication overhead, and thereby improves the token throughput of DSD.

## 3. Sparsify-then-sample strategy

As shown in (2), token generation involves uploading a distribution whose payload size is proportional to the dimensionality of the vocabulary space. Such excessive uplink transmission leads to prohibitive communication latency, thereby reducing overall inference throughput. To address this, we propose a sparsify-then-sample approach: the logits are first sparsified using truncated sampling to obtain a reduced vocabulary distribution, which is then sampled by the SLM. The resulting sparsified logits are transmitted to the LLM for verification. Based on this design, we term our method the **Truncated Sparse Logits Transmission (TSLT)** scheme, which reduces the transmitted payload while preserving the correctness of generated tokens.

Unlike the naive Top-$K$ truncation method used in [11], which may degrade inference accuracy, our method ensures lossless inference. For completeness, we first review the truncated sampling strategies commonly employed in language generation.

### 3.1. Truncated sampling

In truncated sampling, the candidate space is restricted to a subset of the vocabulary before probabilistic sampling is performed. Formally, given a vocabulary 𝒱 and a probability distribution 𝑄(𝑥) over 𝒱, truncated sampling constructs a subset $\mathcal{V}' \subseteq \mathcal{V}$ and renormalizes the probabilities:

$$\hat{q}(x) = \begin{cases} 0, & x \in \mathcal{V}' \\ \frac{q(x)}{\sum_{v \in \mathcal{V}'} q(v)}, & x \notin \mathcal{V}' \end{cases} \tag{12}$$

Two widely used truncation schemes are **Top-𝐾 sampling** and **Top-𝑝 (nucleus) sampling**. Let {𝑥<sup>[1]</sup> > 𝑥<sup>[2]</sup> > …, 𝑥<sup>[|𝒱|]</sup>} be the tokens sorted in descending order of probability 𝑃(𝑥). We define

- **Top-$K$ sampling**: Select the $K$ tokens with the highest probabilities:

  $$\mathcal{V}_K = \{x^{[1]}, x^{[2]}, \ldots, x^{[K]}\}, \tag{13}$$

- **Top-$\rho$ (nucleus) sampling**<sup>4</sup>: Select the smallest set of tokens $\mathcal{V}_\rho$ such that their cumulative probability exceeds a threshold $p \in (0, 1]$:

  $$\mathcal{V}_\rho = \{x^{[1]}, x^{[2]}, \ldots, x^{[n]}\}, \tag{14}$$

  where $\sum_{i=1}^{n} q(x^{[i]}) < \rho$ and $\sum_{i=1}^{n+1} q(x^{[i]}) \ge \rho$.

> 4Also commonly denoted as "Top-$p$" sampling in the literature; here we use $\rho$ to avoid confusion with probability distributions $p(\cdot)$

By renormalizing over $\mathcal{V}_K$ or $\mathcal{V}_\rho$, truncated sampling eliminates extremely low-probability tokens while retaining sufficient diversity, thus achieving a balance between fluency and variability in generation.

### 3.2. Truncated sparse logits transmission

Leveraging truncated sampling, we propose the Truncated Sparse Logits Transmission (TSLT) scheme to reduce uplink overhead. The underlying intuition is as follows: provided that a draft token undergoes the verification process, SCa-DSD guarantees consistency with a standalone LLM. Specifically, the resulting token probability distribution is theoretically equivalent to that of the original LLM, **irrespective of the specific form or variation of** **_Q_(_x_)**, the output distribution from the SLM. Consequently, **if _Q_(_x_) is sufficiently sparse, the communication cost can be significantly reduced without affecting the probabilistic equivalence with the original LLM**:

**Solution 1 (Truncated Sparse Logits Transmission).** _The SLM first performs truncated sampling directly on the logits, e.g., Top-$K$ or Top-$\rho$ (nucleus) sampling. Only the selected logits and their corresponding token IDs are transmitted to the LLM for verification._

In this scheme, only the selected logits are retained, resulting in a sparse representation. By transmitting this sparse set rather than the full logits, the communication overhead is significantly reduced, while the most probable candidate tokens are preserved for verification by the LLM. Compared with applying truncation on probabilities, where softmax normalization tends to suppress small-probability tokens and amplify rounding errors, logits-based truncation better preserves numerical precision and provides a more stable and faithful representation of the SLM’s output.

In contrast to prior approaches such as [11], which perform sampling and then apply Top-$K$ truncation on the transmitted distribution, this strategy can lead to lossy inference because the truncated set no longer reflects the full token distribution of the standalone LLM. Such methods introduce bias. Our logits-level truncation avoids this problem by retaining the most informative logits before normalization, thereby offering a more coherent trade-off between communication efficiency and fidelity to the original LLM. However, the acceptance rate is modified.

In contrast to prior approaches such as [11], which perform sampling and then apply Top-$K$ truncation on the transmitted distribution, this strategy can lead to lossy inference because the truncated set no longer reflects the full token distribution of the standalone LLM. Such methods introduce distributional bias, as the retained probabilities are distorted by the sampling-and-truncation pipeline. Our logits-level truncation avoids this problem by retaining the most informative logits before normalization, thereby offering a more coherent trade-off between communication efficiency and fidelity to the original LLM. However, the acceptance rate is modified:

**Lemma 1 (Acceptance Rate and TV Distance [7]).** _For the $i$-th decoding iteration, the acceptance rate satisfies_

$$\beta_j = \sum_{x \in \mathcal{V}} \min\{Q_i(x), P_i(x)\} = 1 - TV(Q_i, P_i), \tag{15}$$

_where_ $Q_i$ _and_ $P_i$ _denote the SLM and LLM output distributions, respectively. And_

$$TV(Q_i, P_i) = \frac{1}{2} \sum_{x \in \mathcal{V}} ||Q_i(x) - P_i(x)|| \tag{16}$$

_is the total variation distance between the two distributions._

When truncated sampling method is employed, the acceptance rate becomes

$$\hat{\beta}_i = \sum_x \min\{\hat{q}_i(x), p_i(x)\} = 1 - TV(\hat{Q}_i(x), P_i(x)), \tag{17}$$

where $\hat{Q}_i(x)$ and $\hat{q}_i(x)$ denote the distribution obtained from truncated sampling. The change in $\hat{Q}_i(x)$ relative to $Q_i(x)$ is not deterministic and may either increase or decrease, depending on the relationship between $P_i(x)$ and $Q_i(x)$. Specifically:

- If the selected points of 𝑄(𝑥) (i.e., those with the highest 𝑞(𝑥) values) correspond to high values of 𝑝(𝑥), then $\hat{\alpha}$ may increase because 𝑄(𝑥) concentrates probability mass on points where $\min(p(x), \hat{q}(x))$ is large.

- Conversely, if the selected points of $Q(x)$ correspond to low values of $p(x)$, then $\hat{\beta}_i$ may decrease because $\min(p(x), \hat{q}(x))$ is small despite the concentration of mass.

And

$$\hat{\alpha} = \mathbb{E}[\hat{\beta}_i], \tag{18}$$

### 3.3. Robustness of acceptance rate

According to (10), the transformation from $\beta_i$ to $\hat{\beta}_i$ induced by truncated sampling on $Q(x)$ substantially affects the speedup ratio. For notational simplicity, we omit the argument $x$ and the iteration index $j$, and write $Q$ and $P$ instead of $Q_j(x)$ and $P_j(x)$ when the meaning is clear from context.

To demonstrate the robustness of the acceptance rate, we first state two lemmas that underpin the proof of the theorem presented next.

**Lemma 2.** _Let $P$, $Q$, and $\hat{Q}$ be three probability distributions over the same sample space. Then the total variation distances satisfy_

$$|TV(\hat{Q}, P) - TV(Q, P)| \le TV(\hat{Q}, Q), \tag{19}$$

PROOF. See Appendix A for the full proof.

**Theorem 1.** _Let $\mathcal{V}' = \{x^{[1]}, \ldots, x^{[K]}\} \subset \mathcal{V}$ be the set of Top-$K$ tokens selected from the distribution $Q(x)$ by truncated sampling, with the total probability of the selected and remaining sets being $\rho = \sum_{v \in \mathcal{V}'} q(v)$ and $\sigma = \sum_{v \notin \mathcal{V}'} q(v)$, respectively. Let $\hat{Q}(x)$ denote the resulting distribution after truncation and renormalization over $\mathcal{V}'$. Then, the following inequality holds:_

$$|\hat{\beta} - \beta| \le \sigma, \tag{20}$$

_where $\beta$ and $\hat{\beta}$ are the acceptance rates under the original distribution $Q(x)$ and the truncated distribution $\hat{Q}(x)$, respectively._

_Besides,_

$$TV(\hat{Q}, Q) = \sigma \tag{21}$$

PROOF. See Appendix B for the full proof.

Therefore, the expected acceptance rate is bounded as

$$|\hat{\alpha} - \alpha| \le \mathbb{E}[\sigma_i] \tag{22}$$

where $\sigma_i = \sum_{v \notin \mathcal{V}'_i} q(v)$ denotes the truncated probability mass at the $i$-th step.

This inequality demonstrates the robustness of the acceptance rate $\beta$ under truncated sampling, as the deviation $|\hat{\beta} - \beta|$ is tightly controlled by the expected truncated probability mass $\sigma$. In particular, when the discarded probability mass is small, the acceptance rate remains close to that of the original distribution, indicating that truncated sampling does not substantially compromise inference quality.

## 4. Multi-candidate distributed speculative decoding

In SC-DSD, the draft model generates a single candidate token at each position. We extend this paradigm to a _Multi-Candidate Distributed Speculative Decoding (MC-DSD)_ setting, in which the draft model samples multiple candidate tokens per position. This branching process naturally forms a **token tree**, with each level corresponding to a generation step and each node representing a candidate token. Each path in the token tree corresponds to one candidate sequence, and the tree as a whole compactly encodes all hypotheses produced by the draft model.

### 4.1. Token tree

For simplicity of presentation, we use $x$ to denote both the node in the token tree and the token assigned to it. And its parent node is denoted as $Par(x)$. A _token tree_ is defined as follows:

**Definition 4.1 (Token Tree).** _A token tree $\mathcal{T}$ is a tree structure, where each node $x \in \mathcal{T}$ is associated with a token and its parent node._

_For each node $x$, let $S_x$ denote the token sequence corresponding to the path from the root_<sup>5</sup> _to $x$. Formally, $S_x$ is defined recursively as_

$$S_x = \begin{cases} \{x\}, & \text{if } x \text{ is the root}, \\ S_{Par(x)} \oplus x, & \text{otherwise}, \end{cases}$$

_where $\oplus$ denotes sequence concatenation._

> 5The root is equivalent to prefix.

**Definition 4.2 (Expansion-configured Token Tree).** _A token tree is **expansion-configured** with $\mathcal{K} = \langle k_1, \cdots, k_L \rangle$ if every node at layer $l$ ($0 \le l < L$) has exactly $k_{l+1}$ child nodes. And $\mathcal{K}$ is called **expansion configuration**._

This tree satisfies the following properties: 1). At layer 0, there is only one node, $x_{0,1}$, denoting the prefix. 2). Every node at layer $i$ ($0 \le l < L$) has exactly $k_{l+1}$ child nodes. 3). The total number of nodes at layer $l$ is $n_l = n_{l-1} \cdot k_l, l \ge 1$. 4). The set of child nodes for the $i$-th node at layer $l$, i.e., $x_{l,i}$, is denoted by $C(x_{l,i})$. These nodes are indexed consecutively from $x_{l+1,(i-1)\cdot k_{l+1}+1}$ to $x_{l+1,i \cdot k_{l+1}}$. That is

$$C(x_{l,i}) = \{x_{l+1,j} \mid j = (i-1) \cdot k_{l+1} + 1, \cdots, i \cdot k_{l+1}\} \tag{23}$$

Therefore, we have:

$$\mathcal{T} = \bigcup_{l=0}^{L} \bigcup_{i=1}^{W_l} \{x_{l,i}\} = \{x_{0,1}\} \cup \bigcup_{l=0}^{L-1} \bigcup_{i=1}^{W_l} \mathcal{C}(x_{l,i}) = \{x_{0,1}, x_{1,1}, \cdots, x_{1,W_1}, \cdots, x_{L,1}, \cdots, x_{L,W_L}\} \tag{24}$$

where $W_l = \prod_{j=1}^{l} k_j$ denotes the “width” of layer $l$, i.e., the number of nodes in layer $l$.

**Figure 2:** Multi-Candidate Distributed Speculative Decoding

### 4.2. Multi-candidate distributed speculative decoding

Following [20], in MC-DSD the device’s SLM generates multiple candidates $\{x^{(1)}, \ldots, x^{(k)}\} \sim Q(x)$, which are produced according to Algorithm 4 and verified according to Algorithm 5. This ensures that the resulting probability distribution is identical to that obtained from standalone LLM inference, with proofs provided in [20].

**Algorithm 4** MCSAMPLE

```text
Input: Q(x), k,
for j = 1 to k do
  x^(j) ∼ Q(x)
end for
Output: C = {x^(1), ⋯, x^(k)}
```

**Algorithm 5** MCVERI

> Input: $C = \{x^{(1)}, \cdots, x^{(k)}\}$, $P(x)$, $Q(x)$
> $P^{(1)}(x) = P(x)$
> for $i = 1$ to $k$ do
>   $r \sim U[0, 1]$
>   if $r < \min\{1, p^{(i)}(x^{(i)})/q(x^{(i)})\}$ then
>     $\tilde{x} = x^{(i)}$
>     Output: $\tilde{x}$
>     Terminate algorithm
>   else
>     $$p^{(i+1)}(x) := \frac{\max\{0, p^{(i)}(x) - q(x)\}}{\sum_x \max\{0, p^{(i)}(x) - q(x)\}} \tag{25}$$
>   end if
> end for
> $\tilde{x} \sim P^{(k+1)}(x)$
> Output: $\tilde{x}$

The whole process is fully described in Algorithms 6, 7, and 8: _1)._ The device first generates a token tree – $\mathcal{T}$ sampled from the distribution $\mathcal{Q}$ with the expansion configuration – $\mathcal{K} = \langle k_1, \cdots, k_L \rangle$. _2)._ In the uplink transmission, the device sends $\mathcal{T}$ and $\mathcal{Q}$ to the BS, which dominates most of the communication time. _3)._ At BS, the LLM verifies the tokens and _4)._ sends back the verified token sequence – $\mathbf{S}_{veri}$ for prefix update. In Algorithm. 7, token tree generation is autoregressive across layers, since each layer depends on the tokens from the previous one, whereas nodes within the same layer are conditionally independent and can therefore be expanded in parallel. For each parent node $x_{l,i}$, its child nodes are sampled from $Q_{m,i}(x)$ with replacement. A toy example is illustrated in Figure 2, with the expansion configuration given by $\mathcal{K} = \langle 2, 2, 2 \rangle$.

**Algorithm 6** Multi-Candidate DSD

```text
⊳ Device (Token Tree Drafting):
Input: S_prefix, SLM – M_q, K = <k_1, ⋯, k_L>
T and Q ← TokTreeDraft(S_prefix, K)
Output: T and Q
⊳ Uplink Transmission:
Send T_{no-root} and Q to the BS via uplink transmission^6
⊳ Edge (Token Tree Verification):
Input: S_prefix, LLM – M_p, K, T, Q
S_veri ← TokTreeVeri(S_prefix, T, Q, K)
Output: S_veri
⊳ Downlink Transmission & Prefix Update:
Send S back to device
Update S_prefix = S_prefix || S_veri at both device and edge
```

> 6$\mathcal{T}_{no-root} = \mathcal{T} \setminus \{x_{0,1}\}$ because prefix already exists at BS
> 7$S_{prefix} = S_{x_{0,1}}$

**Algorithm 7** TOKTREEDRAFT

```text
Input: S_prefix, K
for l = 0 to L−1 do
  for i = 1 to W_l (in parallel) do
    Q_{l,i}(x) ← M_q(S_{x_{l,i}})
    C(x_{l,i}) ← MCSample(Q_{l,i}(x), k_l)
  end for
end for
Output: T = {x_{0,1}, x_{1,1}, ⋯, x_{1,W_1}, ⋯, x_{L,1}, ⋯, x_{L,W_L}},
Q = {Q_{0,1}, Q_{1,1}, ⋯, Q_{1,W_1}, ⋯, Q_{L-1,1}, ⋯, Q_{L-1,W_{L-1}}}
```

**Algorithm 8** TOKENTREEVERI

```text
Input: S_prefix, T, Q, K
P ← M_p(S_prefix ⊕ T)
⊳ Verify in parallel:
for l = 0 to L and i = 1 to W_l (in parallel) do
  if l ≠ L then
    x̃_{l+1,i} ← MCVeri(C(x_{l,i}), P_{l,i}(x), Q_{l,i}(x))
  else
    Q_{l,i}(x) ← M_p(S_{x_{l,i}})
    Sample x̃_{l+1,i} ∼ Q_{l,i}(x)
  end if
end for
⊳ New Sequence Searching:
S = S_prefix, l = 0, j = 1
for l to L do
  i = j
  x̂_{l+1} = x̃_{l+1,i}
  S = S ⊕ x̂_{l+1}
  if x̃_{l+1,i} ∈ C(x_{l,i}) then
    j = pos(x̃_{l+1,i} | C(x_{l,i}))^8
    l = l + 1
  else
    Output: S_veri = x̂_1 ⊕ ... ⊕ x̂_{l+1}
    Terminate algorithm
  end if
end for
x̂_{l+1} = x̃_{l+1,j}
Output: S_veri = x̂_1 ⊕ ... ⊕ x̂_{l+1}
```

The oracle time becomes

$$T_{oracle} = L \cdot T_{SLM} + T_{comm} + T_{LLM} = L \cdot T_{SLM} + |\mathcal{Q}| \cdot T_{\mathcal{V}} + T_{LLM} \tag{26}$$

where $L$ is the number of layers for $\mathcal{T}$, and $|\mathcal{Q}|$ is the cardinality of $\mathcal{Q}$:

$$|\mathcal{Q}| = 1 + \sum_{l=1}^{L-1} \prod_{i=1}^{l} k_i \tag{27}$$

And the speedup ratio is

$$S_{inf} = \frac{1}{L \cdot T_{SLM} + \frac{|\mathcal{Q}| \cdot T_{\mathcal{V}}}{(L \cdot \alpha + 1) \cdot T_{LLM} + 1}} \tag{28}$$

While MC-DSD increases the acceptance rate by sampling additional candidates, it also incurs higher communication latency due to the need to generate and transmit a larger number of tokens and probability distributions. Our TSLT solution can also be applied to mitigate the communication overhead in MC-DSD. The following subsection investigates its effect on the acceptance rate.

### 4.3. Acceptance rate in MC-DSD

**Definition 4.3.** _For multi-candidate speculative decoding with $k$ candidates, we define $\beta^{(j)}$ as the acceptance rate of the $j$-th candidate conditioned on that candidates $x^{(1)}, \cdots, x^{(j-1)}$ are rejected:_

$$\beta^{(j)} = Pr[x^{(j)} \text{ accepted} \mid x^{(1)}, \cdots, x^{(j-1)} \text{ rejected}]. \tag{29}$$

Therefore, we have

**Lemma 3.** _The acceptance rate of the $j$-th candidate token is_

$$\beta^{(j)} = \sum_{x \in \mathcal{V}} \min\{q(x), p^{(j)}(x)\} = 1 - TV(Q, P^{(j)}) \tag{30}$$

PROOF. According to Algorithm 5, we have

$$\beta^{(j)} = \sum_{x \in \mathcal{V}} q(x) \min\left\{1, \frac{p^{(j)}(x)}{q(x)}\right\} = \sum_{x \in \mathcal{V}} \min\{q(x), p^{(j)}(x)\} \tag{31}$$

We first establish several useful lemmas and corollary that will be used to prove Theorem 2.

**Lemma 4.** _Let $P$, $Q$, $\hat{P}$ and $\hat{Q}$ be four probability distributions over the same sample space. Then the total variation distances satisfy_

$$|TV(\hat{Q}, \hat{P}) - TV(Q, P)| \le TV(\hat{Q}, Q) + TV(\hat{P}, P), \tag{32}$$

PROOF. See Appendix C for the full proof.

Let $P^{(i)}(x)$ and $Q(x)$ denote the probability distributions in (25) before applying truncated sampling, and let $\hat{P}^{(i)}(x)$ and $\hat{Q}(x)$ denote the corresponding distributions after the TSLT solution Then we have

**Lemma 5.** _The total variance between $P_i(x)$ and $\hat{P}_i(x)$ is bounded by_

$$TV(P^{(i)}, \hat{P}^{(i)}) \le \frac{2}{Z^{(i)}} \left[ TV(P^{(i-1)}, \hat{P}^{(i-1)}) + TV(Q, \hat{Q}) \right], \tag{33}$$

_where $\hat{Z}^{(i)} = TV(P^{(i-1)}, \hat{Q})$._

PROOF. See Appendix D for the full proof.

**Corollary 1.** _For $i = 2$_

$$TV(P^{(2)}, \hat{P}^{(2)}) \le \frac{2}{Z^{(1)}} TV(Q, \hat{Q}). \tag{34}$$

With Lemma 4 and Lemma 5 established, we obtain the following theorem.

**Theorem 2.** _Let $\mathcal{V}' = \{x^{[1]}, \ldots, x^{[K]}\} \subset \mathcal{V}$ be the set of Top-$K$ tokens selected from the distribution $Q(x)$ by truncated sampling, with the total probability of the selected and remaining sets being $\rho = \sum_{v \in \mathcal{V}'} q(v)$ and $\sigma = \sum_{v \notin \mathcal{V}'} q(v)$, respectively. Let $\hat{Q}(x)$ denote the resulting distribution after truncation and renormalization over $\mathcal{V}'$. Then, the following inequality holds:_

$$|\hat{\beta}^{(j)} - \beta^{(j)}| \le \left[ \sum_{k=1}^{j-1} \left( \prod_{s=k+1}^{j} \frac{2}{Z^{(s)}} \right) + 1 \right] \sigma, \tag{35}$$

_where $\beta^{(j)}$ and $\hat{\beta}^{(j)}$ are the acceptance rates under the original distribution $Q(x)$ and the truncated distribution $\hat{Q}(x)$ for the $j$-th candidate, respectively._

PROOF. Combing Lemma 5 and 1, we have

$$TV(P^{(j)}, \hat{P}^{(j)}) \le \sum_{k=1}^{j-1} \left( \prod_{s=k+1}^{j} \frac{2}{Z^{(s)}} \right) \sigma. \tag{36}$$

Then,

$$|\hat{\beta}^{(j)} - \beta^{(j)}| = |TV(\hat{Q}, \hat{P}^{(j)}) - TV(Q, P^{(j)})| \le TV(\hat{Q}, Q) + TV(\hat{P}^{(j)}, P^{(j)}) \le \left[ \sum_{k=1}^{j-1} \left( \prod_{s=k+1}^{j} \frac{2}{Z^{(s)}} \right) + 1 \right] \sigma \tag{37}$$

This inequality demonstrates the robustness of the acceptance rate $\hat{\beta}^{(j)}$ under truncated sampling, as the deviation $|\hat{\beta}^{(j)} - \beta^{(j)}|$ is tightly controlled by the expected truncated probability mass in (37).

Then the expected acceptance rate for the $j$-th candidate is

$$\alpha^{(j)} = \mathbb{E}[\beta^{(j)}] \tag{38}$$

Total acceptance rate is

$$\theta = \beta^{(1)} + \sum_{i=2}^{k} \beta^{(i)} \prod_{j=1}^{i-1} (1 - \beta^{(j)}), \tag{39}$$

And the final acceptance rate is

$$\alpha = \mathbb{E}[\theta] \approx \alpha^{(1)} + \sum_{i=2}^{k} \alpha^{(i)} \prod_{j=1}^{i-1} (1 - \alpha^{(j)}), \tag{40}$$

## 5. Experiment

We deploy two models on separate NVIDIA A800 80GB GPUs: a **68M-Llama** model for draft token generation and a **7B-Llama** model for verification. The vocabulary size is set to 32K [18] with FP16, i.e., $D_{\mathcal{V}} = 0.5$ Mbit. For truncated sampling, we employ a Top-$K$ strategy. The expansion configuration is specified as $\mathcal{K} = \langle 2, 2, 2 \rangle$, indicating that up to two candidate tokens are considered at each speculative decoding step. Table 1 summarizes the experimental setup.

We first compare the acceptance rate and the retained probability mass under different truncated set sizes ($K$). Next, we evaluate the inference latency to quantify the efficiency gains of the Truncated Sparse Logits Transmission (TSLT) scheme. Specifically, we consider the inference latency under varying $K$ and uplink transmission rates.

**Table 1**

Summary of experimental settings.

| **Parameter** | **Value** |
|---|---|
| SLM | 68M-Llama |
| LLM | 7B-Llama |
| GPU | 2 NVIDIA A800 80GB |
| Vocabulary size | 32K [18] |
| Precision | FP16 ($D_{\mathcal{V}} = 0.5$ Mbit) |
| Truncated sampling | Top-$K$ |
| Speculative decoding expansion | $\mathcal{K} = \langle 2, 2, 2 \rangle$ |

The total inference time for distributed speculative decoding (DSD) can be expressed as:

$$T_{DSD} = T_{comp} + N_{oracle} \cdot T_{comm}, \tag{41}$$

where $T_{comp}$ denotes the computation time measured directly on the target hardware, and $N_{oracle}$ is the number of oracle calls for a given task. The communication time per oracle, $T_{comm}$, is estimated via simulation. For Vanilla DSD, $T_{comm} = L \cdot D_{\mathcal{V}} / R_{up}$, while for MC-DSD, $T_{comm} = |\mathcal{Q}| \cdot D_{\mathcal{V}} / R_{up}$, where $D_{\mathcal{V}}$ is the size of the transmitted logits and $R_{up}$ is the uplink transmission rate.

### 5.1. Top-$K$ probability mass

To evaluate how much of the original distribution is preserved under truncated sampling, we first examine the retained probability mass across different truncated set sizes ($K$).

**Figure 3:** Top-$K$ probability mass different $K$

Figure 3 illustrates the retained probability mass under different truncated set sizes ($K$). As observed, when $K = 3,200$ (10% of the vocabulary), the probability mass remains almost unchanged, indicating that the majority of the distribution is captured. Even when $K$ is reduced to 320 (about 1%), the retained probability mass stays relatively high, around 0.85, demonstrating that a small truncated set is sufficient to preserve most of the model’s predictive distribution. This highlights the effectiveness of the Truncated Sparse Logits Transmission (TSLT) scheme in significantly reducing communication overhead while maintaining inference fidelity.

### 5.2. Acceptance rate

In this subsection, we analyze the acceptance rate of different decoding strategies under varying Top-$K$ settings, which serves as a key indicator of the effectiveness and robustness of our proposed TSLT solution.

**Figure 4:** Acceptance rate under different $K$

As shown in Figure 4, we compare the acceptance rates under both SC-DSD and MC-DSD scenarios. As $K$ decreases from $32,000$ to $3,200$, the acceptance rate exhibits only a minor decline, indicating that our proposed TSLT solution is robust: transmitting fewer logits introduces only a small approximation error and does not significantly degrade acceptance performance. Even when only 1% of the logits are transmitted, the performance remains largely unaffected. However, for $K = 32$, the acceptance rate drops noticeably. This behavior corresponds to the top-K mass shown in Figure 3; when $K = 32$, the residual probability (i.e., $1-\text{topK mass}$) becomes significant, leading to a more pronounced decrease in acceptance performance.

Furthermore, when comparing the two approaches, MC-DSD consistently achieves a higher acceptance rate than SC-DSD. This improvement can be attributed to the multi-candidate sampling strategy employed in MC-DSD, where an additional candidate is sampled in each iteration, thereby increasing the likelihood of acceptance. Overall, these results highlight that our TSLT-enhanced MC-DSD framework not only maintains stability with smaller $K$ values but also benefits from enhanced acceptance due to more extensive candidate exploration.

### 5.3. Speedup ratio

To evaluate the efficiency gains of the Truncated Sparse Logits Transmission (TSLT) scheme, we examine the inference speedup achieved under varying uplink transmission rates. This analysis helps quantify how TSLT mitigates communication overhead and accelerates DSD inference.

**Figure 5:** Speedup Ratio under different uplink transmission rates (SC-DSD).

**Figure 6:** Speedup Ratio under different uplink transmission rates (MC-DSD).

Figures 5 and 6 depict the speedup ratio under different uplink rates for SC-DSD and MC-DSD, respectively. As observed, the use of TSLT significantly improves the speedup, demonstrating its effectiveness in mitigating communication bottlenecks and enhancing inference efficiency under constrained network conditions. Furthermore, MC-DSD consistently outperforms SC-DSD, as generating multiple draft candidates per token position allows for greater parallelism and higher overall acceleration.

However, in the extreme compression scenario where $K = 32$ (i.e., 0.1% compression), the speedup ratio decreases. This is due to a lower acceptance rate, which increases the number of calls to the SLM and LLM—leading to longer computation time. This effect is particularly pronounced at higher uplink rates, where the communication bottleneck is less significant and computation dominates the overall latency.

## 6. Conclusion and Future Work

In this work, we investigated speculative decoding for distributed large language model (LLM) inference in AI-native radio access networks (AI-RAN) and proposed the Truncated Sparse Logits Transmission (TSLT) solution to mitigate the high uplink communication cost. We rigorously established the robustness of the acceptance rate under TSLT through a series of theorems and proofs, and further extended it to multi-candidate speculative decoding to verify multiple draft tokens simultaneously. Experimental results validate our theoretical findings, demonstrating that TSLT can significantly reduce communication overhead while preserving inference performance, highlighting its potential for efficient and scalable distributed LLM inference in resource-constrained AI-RAN scenarios.

Our work assumes that the device-based small language model (SLM) and server-based LLM share the same vocabulary, and we focus on communication efficiency without considering computational overhead on either side. Addressing heterogeneous vocabularies—e.g., by integrating strategies from Lossless Speculative Decoding for Heterogeneous Vocabularies or OmniDraft—and optimizing the trade-off between communication and computation are important directions for future work, which can further enhance the practicality and efficiency of distributed LLM inference in AI-RAN.

## Appendix

### A. Proof of Lemma 2

PROOF. Let $a(v) = \hat{q}(v) - p(v)$ and $b(v) = q(v) - p(v)$, we have

$$TV(\hat{Q}, P) = \frac{1}{2} \sum_{v \in \mathcal{V}} |a(v)|, \tag{42}$$

$$TV(Q, P) = \frac{1}{2} \sum_{v \in \mathcal{V}} |b(v)| \tag{43}$$

$$TV(\hat{Q}, Q) = \frac{1}{2} \sum_{v \in \mathcal{V}} |\hat{q}(v) - q(v)| = \frac{1}{2} \sum_{v \in \mathcal{V}} |a(v) - b(v)|, \tag{44}$$

By the reverse triangle inequality,

$$\left| \frac{1}{2} \sum_{v \in \mathcal{V}} |a(v)| - \frac{1}{2} \sum_{v \in \mathcal{V}} |b(v)| \right| \le \frac{1}{2} \sum_{v \in \mathcal{V}} |a(v) - b(v)| \tag{45}$$

Combing this with (42), (43) and (44), we obtain

$$|TV(\hat{Q}, P) - TV(Q, P)| \le TV(\hat{Q}, Q). \tag{46}$$

### B. Proof of Theorem 1

PROOF. Let $\mathcal{V}' = \{x^{[1]}, \cdots, x^{[K]}\}$, and $\sum_{v \in \mathcal{V}'} q(v) = \rho$, the sparsified distribution after truncated sampling is

$$\hat{q}(x) = \begin{cases} 0, & x \notin \mathcal{V}', \\ \frac{q(x)}{\rho}, & x \in \mathcal{V}'. \end{cases} \tag{47}$$

Therefore, we have

$$\sum_{v \in \mathcal{V}} |\hat{q}(v) - q(v)|_1 = \sum_{v \in \mathcal{V}'} |\hat{q}(v) - q(v)|_1 + \sum_{v \notin \mathcal{V}'} |\hat{q}(v) - q(v)|_1 \overset{(a)}{=} \sum_{v \in \mathcal{V}'} \left| \frac{q(v)}{\rho} - q(v) \right|_1 + \sum_{v \notin \mathcal{V}'} q(v) = \frac{1-\rho}{\rho} \sum_{v \in \mathcal{V}'} q(v) + \sigma \overset{(b)}{=} 2\sigma \tag{48}$$

where $(a)$ is from (12), and $(b)$ is from $\rho = \sum_{v \in \mathcal{V}'} q(v)$ and $\sigma = \sum_{v \notin \mathcal{V}'} q(v)$.

The total variance distance (TVD) between $Q(x)$ and $\hat{Q}(x)$ is

$$TV(\hat{Q}(x), Q(x)) = \frac{1}{2} \sum_{v \in \mathcal{V}} |\hat{q}(v) - q(v)|_1 = \sigma \tag{49}$$

And

$$|\hat{\beta} - \beta| \overset{(c)}{=} |TV(\hat{Q}(x), P(x)) - TV(Q(x), P(x))| \le TV(\hat{Q}(x), Q(x)) = \sigma. \tag{50}$$

where $(c)$ follows from the following lemma.

### C. Proof of Lemma 4

PROOF.

$$|q(x) - p(x)| = |[q(x) - \hat{q}(x)] + [\hat{q}(x) - \hat{p}(x)] + [\hat{p}(x) - p(x)]| \le |q(x) - \hat{q}(x)| + |\hat{q}(x) - \hat{p}(x)| + |\hat{p}(x) - p(x)| \tag{51}$$

Therefore, we have

$$TV(Q, P) \le TV(Q, \hat{Q}) + TV(\hat{Q}, \hat{P}) + TV(\hat{P}, P) \tag{52}$$

And

$$TV(Q, P) - TV(\hat{Q}, \hat{P}) \le TV(Q, \hat{Q}) + TV(\hat{P}, P) \tag{53}$$

By symmetry, interchanging $(Q, P)$ and $(\hat{Q}, \hat{P})$ leads to the reverse inequality; combining the two inequalities establishes the desired absolute bound.

### D. Proof of Lemma 5

PROOF. Let

$$r^{(i)}(x) = \max\{0, p^{(i-1)}(x) - q(x)\} \tag{54}$$

$$\hat{r}^{(i)}(x) = \max\{0, \hat{p}^{(i-1)}(x) - \hat{q}(x)\} \tag{55}$$

And

$$p^{(i)}(x) = \frac{r^{(i)}(x)}{Z^{(i)}}, \quad Z^{(i)} = \sum_{x \in \mathcal{V}} r^{(i)}(x) = TV(P^{(i)}, Q) \tag{56}$$

$$\hat{p}^{(i)}(x) = \frac{\hat{r}^{(i)}(x)}{\hat{Z}^{(i)}}, \quad \hat{Z}^{(i)} = \sum_{x \in \mathcal{V}} \hat{r}^{(i)}(x) = TV(\hat{P}^{(i)}, \hat{Q}) \tag{57}$$

Then

$$\sum_{x \in \mathcal{V}} |p^{(i)}(x) - \hat{p}^{(i)}(x)| = \sum_{x \in \mathcal{V}} \left| \frac{r^{(i)}(x)}{Z^{(i)}} - \frac{\hat{r}^{(i)}(x)}{\hat{Z}^{(i)}} \right| = \sum_{x \in \mathcal{V}} \left| \frac{r^{(i)}(x) - \hat{r}^{(i)}(x)}{Z^{(i)}} + \hat{r}^{(i)}(x) \left( \frac{1}{\hat{Z}^{(i)}} - \frac{1}{Z^{(i)}} \right) \right| \overset{(a)}{\le} \sum_{x \in \mathcal{V}} \left| \frac{r^{(i)}(x) - \hat{r}^{(i)}(x)}{Z^{(i)}} \right| + \sum_{x \in \mathcal{V}} \left| \hat{r}^{(i)}(x) \left( \frac{1}{\hat{Z}^{(i)}} - \frac{1}{Z^{(i)}} \right) \right| = \frac{\sum_{x \in \mathcal{V}} |r^{(i)}(x) - \hat{r}^{(i)}(x)|}{Z^{(i)}} + \frac{|Z^{(i)} - \hat{Z}^{(i)}|}{\hat{Z}^{(i)} Z^{(i)}} \sum_{x \in \mathcal{V}} \hat{r}^{(i)}(x) \overset{(b)}{=} \frac{\sum_{x \in \mathcal{V}} |r^{(i)}(x) - \hat{r}^{(i)}(x)|}{Z^{(i)}} + \frac{|Z^{(i)} - \hat{Z}^{(i)}|}{Z^{(i)}} \overset{(c)}{\le} \frac{2}{Z^{(i)}} \sum_{x \in \mathcal{V}} |r^{(i)}(x) - \hat{r}^{(i)}(x)| \overset{(d)}{\le} \frac{2}{Z^{(i)}} \left[ \sum_{x \in \mathcal{V}} |p^{(i-1)}(x) - \hat{p}^{(i-1)}(x)| + \sum_{x \in \mathcal{V}} |\hat{q}(x) - q(x)| \right] \tag{58}$$

where (a) is from triangular inequality, (b) is from (57), and (c) is from the followings:

$$\left| \sum_{x \in \mathcal{V}} r^{(i)}(x) - \sum_{x \in \mathcal{V}} \hat{r}^{(i)}(x) \right| = \left| \sum_{x \in \mathcal{V}} [r^{(i)}(x) - \hat{r}^{(i)}(x)] \right| \overset{(e)}{\le} \sum_{x \in \mathcal{V}} |r^{(i)}(x) - \hat{r}^{(i)}(x)| \tag{59}$$

and (e) is according to the inverse triangular inequality. For (d), As ReLU is 1-Lipschitz, the following holds:

$$|r^{(i)}(x) - \hat{r}^{(i)}(x)| \le |r^{(i)}(x) - \hat{r}^{(i)}(x)| = |[p^{(i-1)}(x) - q(x)] - [\hat{p}^{(i-1)}(x) - \hat{q}(x)]| = |[p^{(i-1)}(x) - \hat{p}^{(i-1)}(x)] + [\hat{q}(x) - q(x)]| \le |p^{(i-1)}(x) - \hat{p}^{(i-1)}(x)| + |\hat{q}(x) - q(x)| \tag{60}$$

Dividing both sides of (58) by two yields (33). Specifically, $TV(P^{(1)}, \hat{P}^{(1)}) = 0$, since $P^{(1)} = \hat{P}^{(1)}$. Hence, (33) holds.

## Declaration of generative AI and AI-assisted technologies in the manuscript preparation process

During the preparation of this work the author(s) used ChatGPT (OpenAI) in order to improve the clarity and readability of the manuscript. After using this tool, the author(s) reviewed and edited the content as needed and take full responsibility for the content of the published article.

## References

- [1] Chen, C., Borgeaud, S., Irving, G., Lespiau, J.B., Sifre, L., Jumper, J., 2023. Accelerating large language model decoding with speculative sampling. arXiv preprint arXiv:2302.01318 .

- [2] Ding, D., Mallick, A., Wang, C., Sim, R., Mukherjee, S., Ruhle, V., Lakshmanan, L.V., Awadallah, A.H., 2024. Hybrid LLM: Cost-efficient and quality-aware query routing. arXiv preprint arXiv:2404.14618 .

- [3] Gao, L., Gao, D., Xia, N., Peng, M., Wang, D., Liu, X., 2025. Towards energy-efficient edge inference in radio cpns: a mixture-of-depths transformer based tri-parallel distributed approach, in: ICC 2025-IEEE International Conference on Communications, IEEE. pp. 1019–1024.

- [4] Hao, Z., Jiang, H., Jiang, S., Ren, J., Cao, T., 2024. Hybrid SLM and LLM for edge-cloud collaborative inference, in: Proceedings of the Workshop on Edge and Mobile Foundation Models, pp. 36–41.

- [5] Khisti, A., Ebrahimi, M.R., Dbouk, H., Behboodi, A., Memisevic, R., Louizos, C., 2024. Multi-draft speculative sampling: Canonical decomposition and theoretical limits. arXiv preprint arXiv:2410.18234 .

- [6] Kundu, L., Lin, X., Gadiyar, R., Lacasse, J.F., Chowdhury, S., 2025. Ai-ran: Transforming ran with ai-driven computing infrastructure. IEEE Communications Magazine , 1–7doi:10.1109/MCOM.001.2500018.

- [7] Leviathan, Y., Kalman, M., Matias, Y., 2023. Fast inference from transformers via speculative decoding, in: International Conference on Machine Learning, PMLR. pp. 19274–19286.

- [8] Lu, X., Zeng, Y., Ma, F., Yu, Z., Levorato, M., 2024. Improving multi-candidate speculative decoding. arXiv preprint arXiv:2409.10644 .

- [9] Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R.Y.Y., Zhu, A., Yang, L., Shi, X., et al., 2024. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification, in: Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3, pp. 932–949.

- [10] NING, J., ZHENG, C., Yang, T., . DSSD: Efficient edge-device deployment and collaborative inference via distributed split speculative decoding, in: ICML 2025 Workshop on Machine Learning for Wireless Communication and Networks (ML4Wireless), pp. –.

- [11] Oh, S., Kim, J., Park, J., Ko, S.W., Choi, J., Quek, T.Q., Kim, S.L., 2025. Communication-efficient hybrid language model via uncertainty-aware opportunistic and compressed transmission. arXiv preprint arXiv:2505.11788 .

- [12] Oh, S., Kim, J., Park, J., Ko, S.W., Quek, T.Q., Kim, S.L., 2024. Uncertainty-aware hybrid inference with on-device small and remote large language models. arXiv preprint arXiv:2412.12687 .

- [13] Park, J., Lim, Y., Oh, S., Park, J., Choi, J., Kim, S.L., 2025. Action deviation-aware inference for low-latency wireless robots. arXiv preprint arXiv:2510.02851 .

- [14] Park, J., Lim, Y., Oh, S., Park, J., Kim, S.L., . Uncertainty-aware opportunistic hybrid language model in wireless robotic systems, in: ICML 2025 Workshop on Machine Learning for Wireless Communication and Networks (ML4Wireless), pp. –.

- [15] Ramakrishnan, R.K., Yuan, Z., Zhuo, S., Feng, C., Lin, Y., Su, C., Zhang, X., 2025. Omnidraft: A cross-vocabulary, online adaptive drafter for on-device speculative decoding. arXiv preprint arXiv:2507.02659 .

- [16] Shao, J., Li, X., 2025. AI flow at the network edge. IEEE Network .

- [17] Timor, N., Mamou, J., Korat, D., Berchansky, M., Jain, G., Pereg, O., Wasserblat, M., Harel, D., 2025. Accelerating llm inference with lossless speculative decoding algorithms for heterogeneous vocabularies. arXiv preprint arXiv:2502.05202 .

- [18] Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., Bashlykov, N., Batra, S., Bhargava, P., Bhosale, S., et al., 2023. Llama 2: Open foundation and fine-tuned chat models. arXiv preprint arXiv:2307.09288 .

- [19] Xie, Z., Xu, Y., Xu, H., Liao, Y., Yao, Z., 2025. A novel hat-shaped device-cloud collaborative inference framework for large language models. arXiv preprint arXiv:2503.18989 .

- [20] Yang, S., Huang, S., Dai, X., Chen, J., 2024. Multi-candidate speculative decoding. arXiv preprint arXiv:2401.06706 .

- [21] Yin, M., Chen, M., Huang, K., Wang, M., 2024. A theoretical perspective for speculative decoding algorithm. Advances in Neural Information Processing Systems 37, 128082–128117.

- [22] Zhao, W., Jing, W., Lu, Z., Wen, X., 2024. Edge and terminal cooperation enabled LLM deployment optimization in wireless network, in: 2024 IEEE/CIC International Conference on Communications in China (ICCC Workshops), IEEE. pp. 220–225.

- [23] Zheng, C., Yang, T., 2025. Communication-efficient collaborative llm inference via distributed speculative decoding. arXiv preprint arXiv:2509.04576 .
