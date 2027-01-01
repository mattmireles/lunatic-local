# Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving

> **Paper metadata**
>
> - **Authors:** Jaeyeong Park, Changjo Lee, Myeonggyun Han
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-18
> - **Identifier:** arXiv:2612.31105v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.31105v1)
> - **Ingest source:** `README/Papers/pdfs/padding-aware-adaptive-speculative-decoding-for-efficient-deterministic-llm-serving.pdf` ([PDF](https://arxiv.org/pdf/2612.31105))
> - **Source SHA-256:** `7f8204c1e99d2b0460f78311098a49e80b267abbfc626c8fba39c81bdc083801`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [CORE-DRAFT: Cost-Reward Modeling for Draft Length Routing in Batched Speculative Decoding](./core-draft-cost-reward-modeling-for-draft-length-routing-in-batched-speculative.md) — Compare speculation depth under changing batch pressure.
- [FASER: Fine-Grained Phase Management for Speculative Decoding in Dynamic LLM Serving](./faser-fine-grained-phase-management-for-speculative-decoding-in-dynamic-llm-serving.md) — Compare speculation depth under changing batch pressure.
- [Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch](./deterministic-inference-across-tensor-parallel-sizes-that-eliminates-training.md) — Identify reductions that change when a batch or parallel layout changes.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference](./2026-chu-margingate-sparse-margin-triggered-verification-batch.md) — cited in references (arXiv:2605.30218)
- **Papers:** [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput](./turbospec-closed-loop-speculation-control-system-for-optimizing-llm-serving-goodput.md) — cited in references (arXiv:2406.14066)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (arXiv:2305.09781)
- **Papers:** [Same Request, Different Answer: Quantization Amplifies Cache-Induced Divergence in LLM Serving](./same-request-different-answer-quantization-amplifies-cache-induced-divergence-in-llm.md) — cited in references (arXiv:2609.04748)
- **Papers:** [The Synergy of Speculative Decoding and Batching in Serving Large Language Models](./the-synergy-of-speculative-decoding-and-batching-in-serving-large-language-models.md) — cited in references (arXiv:2310.18813)
- **Papers:** [CoRun: Padding is Simple and Efficient for Deterministic LLM Inference](./corun-padding-is-simple-and-efficient-for-deterministic-llm-inference.md) — cited in references (arXiv:2608.14376)
- **Papers:** [LLM-42: Enabling Determinism in LLM Inference with Verified Speculation](./llm-42-enabling-determinism-in-llm-inference-with-verified-speculation.md) — cited in references (DOI 10.1145/3830418.3843901)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [BASS: Batched Attention-optimized Speculative Sampling](./bass-batched-attention-optimized-speculative-sampling.md) — cited in references (DOI 10.18653/v1/2024.findings-acl.489)
- **Papers:** [TETRIS: Optimal Draft Token Selection for Batch Speculative Decoding](./tetris-optimal-draft-token-selection-for-batch-speculative-decoding.md) — cited in references (DOI 10.18653/v1/2025.acl-long.1598)

---

# Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving

Jaeyeong Park  
Kyungpook National University  
Daegu, Republic of Korea  
poty9798@knu.ac.kr

Changjo Lee  
Kyungpook National University  
Daegu, Republic of Korea  
changjo3042@knu.ac.kr

Myeonggyun Han  
Kyungpook National University  
Daegu, Republic of Korea  
mhan@knu.ac.kr

## Abstract

Fixed-shape execution enables reproducible large language model (LLM) serving by maintaining consistent target-model execution conditions across varying batches. However, when the active batch is smaller than the fixed execution capacity, reserved token positions are wasted as padding. We present a deterministic LLM serving system that reuses these positions for speculative verification without changing the target execution shape. Our system predicts candidate acceptance and decoding-round cost to jointly select batch-wide drafting depth and per-request verification lengths, balancing expected token progress against speculation overhead. Fixed-shape verification, position-consistent token selection, and committed-prefix state management support reproducible execution across decoding rounds. On an NVIDIA H200 GPU with Qwen3-32B, our system reduces mean end-to-end latency by 37.9–59.6% and mean time per output token by 25.0–47.2% relative to CoRun across 1–5 QPS. In a representative workload, it improves forward-execution decode efficiency by 1.53×. Tests across varying batching and speculation conditions show identical output token sequences and selected-token log probabilities. These results demonstrate that otherwise padded fixed-shape capacity can improve serving efficiency while preserving reproducibility in the evaluated configurations.

## 1 Introduction

Large language models (LLMs) are increasingly deployed in applications that require reproducible inference, including model evaluation, regression testing, and reinforcement learning experiments [7, 10, 27]. In these settings, repeated executions of the same request under identical model, hardware, and inference configurations should produce identical outputs. However, modern LLM serving relies on continuous batching, where requests dynamically enter and leave the batch [14, 34]. Changes in execution shapes and GPU kernel configurations can alter floating-point reduction orders and, consequently, generated outputs even with identical inputs and random seeds [2, 23, 37].

Recent systems address this problem through different approaches. LLM-42 [10] uses verification and recovery to enforce determinism selectively, while CoRun [37] maintains consistent execution conditions through fixed-shape decoding. The latter avoids batch-dependent execution changes but reserves a fixed number of target-model token positions even when fewer requests are active. Unused positions are filled with padding. This inefficiency is particularly relevant to online serving, where active decode concurrency fluctuates with arrivals, completions, and heterogeneous output lengths. Reducing the execution shape to match the current batch may compromise the invariants needed for reproducibility.

We observe that these otherwise padded positions can be used for speculative decoding (SD) [4, 15]. SD generates candidate tokens using a lightweight draft model and verifies them with the target model, potentially advancing multiple tokens per target invocation. In a fixed-shape worker, speculative candidates can replace padding without increasing the prescribed target execution capacity. However, using more positions does not necessarily improve performance. Additional drafting incurs latency, and candidate acceptance varies across requests and speculation depths. Variable-length verification also requires consistent numerical execution, token selection, and request state across decoding rounds.

We present a padding-aware speculative decoding system for fixed-shape deterministic LLM serving. Its acceptance predictor estimates the value of candidate verification, while a round-cost predictor estimates the overhead of alternative plans. A cost-aware controller uses these estimates to jointly select batch-wide drafting depth and per-request verification lengths under the shared padding budget. This approach allocates limited verification positions according to expected benefit rather than filling them indiscriminately. Selected candidates are packed into a fixed-shape target invocation. Numerically consistent verification, position-consistent token selection, and committed-prefix state management support reproducible request continuation.

We implement our system on SGLang and evaluate it with Qwen3-32B on an NVIDIA H200 GPU using mixed online serving workloads. Relative to CoRun [37], our system reduces mean end-to-end latency by 37.9–59.6% and mean time per output token (TPOT) by 25.0–47.2% across 1–5 QPS. At 3–5 QPS, it also achieves lower end-to-end latency than non-deterministic speculative decoding with a fixed speculation depth. Reproducibility tests find identical generated token sequences and selected-token log probabilities across the evaluated batching and speculation configurations.

Our contributions are as follows:

- We characterize the opportunity to reuse padding in fixed-shape deterministic decoding and show why drafting cost must be considered alongside expected token progress.
- We design and implement a system that jointly controls batch-wide drafting depth and per-request verification lengths using acceptance and cost estimates, while retaining fixed-shape verification and reproducible request continuation.
- We evaluate our system under online serving workloads, demonstrating lower latency and TPOT than CoRun across 1–5 QPS and empirically validating reproducibility under varied batching and speculation conditions.

## 2 Background and Motivation

### 2.1 Fixed-Shape Execution for Reproducible LLM Serving

Autoregressive (AR) decoding generates one token per active request in each target-model invocation. Modern LLM serving systems commonly employ continuous batching, where requests dynamically enter and leave the decoding batch [14, 34]. Although continuous batching improves GPU utilization, changes in batch composition can alter the shapes and execution configurations of GPU operations. Due to floating-point non-associativity and variations in parallel reduction orders, identical requests may produce different numerical results depending on concurrent workloads. Such differences can propagate through autoregressive generation, resulting in different output sequences [11, 35].

Recent systems have explored different approaches to reproducible LLM serving. CoRun [37] maintains consistent execution conditions through fixed-shape decoding, whereas LLM-42 [10] uses verification and recovery to enforce determinism. We focus on fixed-shape execution, which aims to avoid batch-dependent numerical variation by maintaining a prescribed execution configuration. Achieving reproducibility in this setting also requires consistent attention computation, sampling randomness, and decoding state across execution rounds.

Consider a fixed-shape decoding worker with a capacity of $M$ token positions per target-model invocation. Let $B \le M$ denote the number of active decoding requests. In autoregressive (AR) decoding, these requests occupy $B$ positions, leaving $M - B$ positions as padding. These padding positions preserve the prescribed execution shape but do not contribute to token generation. Reducing the execution shape to match the active batch size could eliminate this padding but may violate the execution invariants required for reproducibility. Thus, part of the reserved execution capacity is devoted to padding rather than useful token generation.

### 2.2 Speculative Decoding under a Fixed Token Budget

Speculative decoding (SD) uses a lightweight draft model to propose candidate tokens, which are subsequently verified by a target model [4, 15]. When consecutive candidates are accepted, a single target-model invocation can advance generation by multiple tokens.

In a fixed-shape decoding worker, speculative candidates can be verified using token positions that would otherwise be padding. Let $K_r$ denote the number of draft candidates selected for target-model verification for request $r$, excluding its base AR position. Since the $B$ active requests already occupy $B$ positions, the fixed token budget imposes

$$
\sum_{r=1}^{B} K_r \le M - B.
\tag{1}
$$

Thus, speculative verification can reuse padding positions while preserving the fixed target-model execution shape.

**Figure 1:** Token-position occupancy in fixed-shape decoding under the mixed peak workload ($M = 128$).

### 2.3 Padding Remains Substantial in Online Serving

The potential benefit of padding reuse depends on how frequently unused positions arise during serving. In online workloads, active decode concurrency fluctuates as requests arrive and complete. Variations in arrival times and generation lengths can leave part of the fixed execution capacity unused even under substantial traffic.

To characterize this opportunity, we examine a replay combining BurstGPT [31] arrival timestamps with input and output lengths sampled from ShareGPT [28]. We select the peak-arrival window rather than emphasizing lightly loaded periods. The replay contains approximately 33,000 requests. We configure the fixed decoding capacity to $M = 128$.

Figure 1 shows token-position occupancy across executed decoding invocations. Active requests occupy 57.8% of reserved positions, leaving 42.2% as padding. The separately measured worker idle fraction is only 1.9%. These results indicate substantial opportunities to reuse padding positions for speculative verification.

### 2.4 Opportunity and Cost of Padding Reuse

**Fixed-shape execution cost.** Figure 2(a) compares the target-model forward latency of conventional AR decoding and fixed-shape AR decoding (CoRun) across active batch sizes. Conventional AR latency increases with batch size, whereas CoRun maintains nearly constant latency at its fixed execution capacity ($M = 128$). Thus, positions otherwise occupied by padding offer an opportunity for speculative verification without changing the target execution shape.

**Potential gain and drafting cost.** Prior work has examined the interaction between speculative decoding and batching [24, 30]. We estimate the potential gain from padding reuse and the impact of draft-generation latency using a simple uniform allocation. Of the $M - B$ padding positions, each active request receives $k = \lfloor (M - B)/B \rfloor$ draft positions, with one extra position assigned to each of $s = (M - B) \bmod B$ requests. Thus, $K_r = k + 1$ for $s$ requests and $K_r = k$ for the remaining $B - s$ requests.

Assuming a constant conditional acceptance probability $\alpha$, a request verifying $K_r$ candidates commits an expected $\sum_{j=0}^{K_r} \alpha^j$ tokens per invocation, excluding termination effects. Averaging across requests yields

$$
P(B, \alpha) = \frac{s \sum_{j=0}^{k+1} \alpha^j + (B - s) \sum_{j=0}^{k} \alpha^j}{B}.
\tag{2}
$$

**Figure 2:** Opportunity and cost of padding reuse. (a) Target-model forward latency. (b) Analytical normalized gain relative to fixed-shape AR.

The AR baseline has $P = 1$. Let $T_{\mathrm{AR}}$ be fixed-shape AR target-forward latency and $T_d(B)$ the latency of a batched draft step. With $D = \lceil (M - B)/B \rceil$ draft steps and unchanged target-forward latency, the normalized progress-per-time gain is

$$
G_{\mathrm{SD}}(B, \alpha) = \frac{P(B, \alpha)}{1 + D\,T_d(B)/T_{\mathrm{AR}}}.
\tag{3}
$$

For comparison, *Zero-Draft-Cost SD* uses the same allocation but omits draft latency, giving $G_{\mathrm{ZeroDraft}}(B, \alpha) = P(B, \alpha)$. Both gains are analytical estimates that exclude verification and state-management overheads.

Figure 2(b) presents analytical gains using measured target- and draft-model latencies from our experimental setup, with $M = 128$ and $\alpha = 0.5$. At small batches, filling abundant padding requires deeper drafting, whose cost can outweigh the added token progress. This motivates our approach to balance expected progress against speculation cost rather than simply filling all padding positions.

## 3 System Design

Our system improves the useful work performed by a fixed-shape decoding worker by using otherwise padded target-model positions to verify speculative tokens. The challenge is to balance candidate acceptance against drafting latency while keeping the target verification shape fixed. To address this challenge, our system uses acceptance-aware planning to allocate speculative tokens within the available padding budget while preserving deterministic execution. Figure 3 provides an overview.

### 3.1 System Overview

Our system operates on the active decoding requests admitted by the serving scheduler, which continues to manage admission, prefill, and request lifecycles. At each decoding round, the system receives a batch of $B$ requests and a fixed target-model row budget $M$, with $B \le M$. Each request requires one anchor position for autoregressive decoding. The remaining $M - B$ positions can be used to verify draft tokens, as described by Equation 1. As defined in Section 2.2, $K_r$ is the number of draft candidates selected for verification for request $r$.

Our system has four components: (1) an *acceptance predictor* that estimates candidate acceptance, (2) a *cost-aware speculation controller* that selects drafting depth $D$ and per-request verification lengths $K_r$, (3) a *padding-aware verification engine* that packs candidates into a fixed $M$-row target invocation, and (4) a *deterministic commitment manager* that commits verified outputs and aligns continuation states.

Each round may perform multiple draft steps before one target verification. After each step, the controller updates acceptance estimates and reallocates verification positions. Target execution retains the same row count for every plan. Stable attention arithmetic and request-local commitment preserve reproducibility.

### 3.2 Acceptance Predictor

The benefit of speculative verification depends on how many draft tokens are accepted. Since acceptance probabilities vary across requests and draft positions, allocating the same number of candidates to every request may waste the limited padding budget. Our system therefore estimates conditional acceptance probabilities to guide per-request speculation allocation.

For request $r$, let $d_{r,j}$ denote its $j$th draft token, and let $I_{r,j}$ denote the information available when the prediction is made. The predictor estimates

$$
\hat{c}_{r,j} = \Pr\left(d_{r,j} \text{ is accepted} \mid d_{r,1:j-1} \text{ accepted}, I_{r,j}\right).
\tag{4}
$$

Our system predicts acceptance both for candidates already generated by the draft model and for prospective candidates considered before further drafting. For generated candidates, $I_{r,j}$ includes draft-model confidence and request context. For prospective candidates, which are not yet available, it contains the available prefix and request history. Separate lightweight predictors handle these two cases.

Since verification accepts only a contiguous draft prefix, the probability that the first $j$ candidates are all accepted is

$$
\hat{q}_{r,j} = \prod_{\ell=1}^{j} \hat{c}_{r,\ell}.
\tag{5}
$$

Consequently, verifying $K_r$ draft candidates for request $r$ yields an estimated number of accepted draft tokens

$$
\hat{g}_r(K_r) = \sum_{j=1}^{K_r} \hat{q}_{r,j}.
\tag{6}
$$

Since acceptance predictions are used only for speculation allocation, prediction errors affect efficiency rather than correctness. Token commitment is determined by target-model verification.

**Figure 3:** Architecture of our system for cost-aware speculative verification within a fixed target-model row budget.

### 3.3 Cost-Aware Speculation Controller

The controller jointly selects the batch-wide drafting depth $D \in \{1, \ldots, K_{\max}\}$ and per-request verification lengths $\mathrm{K} = (K_1, \ldots, K_B)$, where $0 \le K_r \le D$. Each request occupies one anchor position and $K_r$ verification positions, subject to

$$
\sum_{r=1}^{B} (1 + K_r) \le M.
\tag{7}
$$

While verification lengths can vary across requests, drafting to depth $D$ incurs a batch-wide cost.

*Throughput-oriented objective.* The controller balances expected token progress against decoding-round latency. Let $\hat{G}(\mathrm{K}) = \sum_r \hat{g}_r(K_r)$ denote the expected accepted-draft progress and $\hat{T}(\mathrm{K}, D)$ the predicted round latency, including drafting, verification, commitment, and runtime overheads. Each request commits its accepted draft prefix and one target-selected token, barring termination. The controller therefore uses the following planning objective:

$$
\max_{D, \mathrm{K}} \frac{B + \hat{G}(\mathrm{K})}{\hat{T}(\mathrm{K}, D)}
\tag{8}
$$

subject to Equation 7 and the depth and verification-length bounds defined above. It approximates this objective by allocating verification positions at a given draft depth and then evaluating whether further drafting is worthwhile.

*Acceptance-guided verification allocation.* At a fixed drafting depth $D$, the controller first determines how to use the available verification positions. It considers the prefix-survival estimates $\hat{q}_{r,j}$ for $1 \le j \le D$ and assigns at most $L = M - B$ verification positions to the highest-valued candidates. Because $\hat{q}_{r,j}$ is non-increasing with $j$, selecting a deeper candidate never requires skipping a more valuable preceding candidate from the same request. Ties are resolved in prefix order. For fixed $D$, this greedy allocation maximizes estimated accepted draft tokens under the row budget. It does not optimize the full latency-aware objective.

*Cost-aware draft extension.* The allocation above assumes a fixed drafting depth $D$. Increasing this depth may improve token progress but incurs additional batch-wide drafting cost. Starting from the first draft candidate available at the round boundary ($D = 1$), the controller evaluates whether to extend drafting by one step, up to $K_{\max}$. Before generating additional candidates, it uses the lookahead acceptance estimates described in Section 3.2 to estimate their potential benefit. Specifically, it constructs a prospective allocation $\mathrm{K}'$ at depth $D + 1$ and compares the expected progress gain against the predicted latency increase:

$$
\Delta \hat{G} = \hat{G}(\mathrm{K}') - \hat{G}(\mathrm{K}), \qquad \Delta \hat{T} = \hat{T}(\mathrm{K}', D + 1) - \hat{T}(\mathrm{K}, D).
\tag{9}
$$

The controller extends drafting when the estimated gain exceeds its opportunity cost:

$$
\Delta \hat{G} > \lambda \Delta \hat{T},
\tag{10}
$$

where $\lambda$ is the estimated committed-token throughput, making $\lambda \Delta \hat{T}$ the opportunity cost of additional drafting. If extension is beneficial, the controller generates another batch-wide draft step. It then refreshes predictions and recomputes the allocation. Otherwise, verification proceeds. Across rounds, the controller maintains $\lambda$: It initializes $\lambda$ from predicted no-speculation throughput. After each round, it updates $\lambda$ to the predicted throughput of the selected plan, $(B + \hat{G}(\mathrm{K}))/\hat{T}(\mathrm{K}, D)$, for use in the next round.

*Incremental planning algorithm.* Algorithm 1 gives the round-level procedure. At each depth, the controller updates acceptance estimates and computes a greedy allocation (lines 4–5). GreedyAllocate assigns each available row to the feasible next prefix position with the largest $\hat{q}_{r,K_r+1}$, resolving ties in prefix order. If further drafting is possible, the controller evaluates a one-step extension using Equation 10 (lines 9–13). An accepted extension generates the next draft candidates and increases the depth (lines 16–17). The next iteration refreshes the predictions and allocation. Line 20 returns the selected plan and updated $\lambda$ for the next decoding round.

**Algorithm 1:** Cost-aware speculation planning.

| Line | Statement |
|---|---|
| | **Input:** Requests $R$, capacity $M$, depth $K_{\max}$, rate $\lambda$ |
| | **Output:** Depth $D$, allocation $\mathrm{K}$, updated $\lambda$ |
| 1: | $L \leftarrow M - |R|$ |
| 2: | $D \leftarrow 1$ |
| 3: | **while** true **do** |
| 4: | &nbsp;&nbsp;&nbsp;&nbsp;Update acceptance estimates |
| 5: | &nbsp;&nbsp;&nbsp;&nbsp;$\mathrm{K} \leftarrow \mathrm{GreedyAllocate}(R, D, L)$ |
| 6: | &nbsp;&nbsp;&nbsp;&nbsp;**if** $D \ge K_{\max}$ **then** |
| 7: | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**break** |
| 8: | &nbsp;&nbsp;&nbsp;&nbsp;**end if** |
| 9: | &nbsp;&nbsp;&nbsp;&nbsp;Estimate lookahead at depth $D + 1$ |
| 10: | &nbsp;&nbsp;&nbsp;&nbsp;$\mathrm{K}' \leftarrow \mathrm{GreedyAllocate}(R, D + 1, L)$ |
| 11: | &nbsp;&nbsp;&nbsp;&nbsp;$\Delta \hat{G} \leftarrow \hat{G}(\mathrm{K}') - \hat{G}(\mathrm{K})$ |
| 12: | &nbsp;&nbsp;&nbsp;&nbsp;$\Delta \hat{T} \leftarrow \hat{T}(\mathrm{K}', D + 1) - \hat{T}(\mathrm{K}, D)$ |
| 13: | &nbsp;&nbsp;&nbsp;&nbsp;**if** $\Delta \hat{G} \le \lambda \Delta \hat{T}$ **then** |
| 14: | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;**break** |
| 15: | &nbsp;&nbsp;&nbsp;&nbsp;**end if** |
| 16: | &nbsp;&nbsp;&nbsp;&nbsp;Generate next draft candidates |
| 17: | &nbsp;&nbsp;&nbsp;&nbsp;$D \leftarrow D + 1$ |
| 18: | **end while** |
| 19: | $\lambda \leftarrow (|R| + \hat{G}(\mathrm{K}))/\hat{T}(\mathrm{K}, D)$ |
| 20: | **return** $(D, \mathrm{K}, \lambda)$ |

*Round-cost estimation.* The latency estimate $\hat{T}(\mathrm{K}, D)$ is obtained from a lightweight model fitted to measured decoding-round times. Fixed target-row count does not imply constant round latency. Batch size, context lengths, draft steps, and verification-length heterogeneity can affect execution time. The regression uses these runtime features to compare candidate plans. Fitting details appear in Section 3.6.

### 3.4 Padding-Aware Verification Engine

Once the controller selects $\mathrm{K}$, the verification engine forms one target-model invocation. For request $r$, let $u_r$ be its current anchor token and $d_{r,1:K_r}$ the selected draft prefix. The request contributes

$$
X_r = (u_r, d_{r,1}, \ldots, d_{r,K_r})
\tag{11}
$$

with $1 + K_r$ target input positions. The engine packs all $B$ sequences into the fixed $M$-row representation and pads the remaining $M - \sum_r (1 + K_r)$ positions.

The packed invocation produces target predictions for the selected draft tokens and the next-token position of each request. To preserve numerical consistency, target verification uses fixed-shape execution with position-invariant dense operators [10, 37]. Decode-time Split-KV attention is disabled to avoid partition-dependent reductions [11, 37]. Request-local causal masks isolate each request from other requests, future positions, and padding. The attention kernel preserves the same arithmetic path for equivalent logical prefixes regardless of $K_r$.

### 3.5 Deterministic Commitment Manager

The commitment manager converts verified candidates into committed output and maintains the state needed for subsequent rounds. Let $c_r$ be the number of output tokens already committed for request $r$. The $j$th target prediction in the current round is associated with logical output position $t_{r,j} = c_r + j - 1$, for $1 \le j \le K_r + 1$. Token selection is tied to this logical position rather than to a physical batch slot or the number of speculative candidates examined. For target-token selection, our system uses Gumbel-max sampling [20] with hash-derived noise keyed by the request seed, logical output position, and target token ID. The noise is therefore independent of physical batch position and speculation length. Numerical consistency of the corresponding target predictions is provided by the verification execution path described above.

Let $y_{r,j}$ be the target-selected token at position $t_{r,j}$. Following the target-token matching verification used in EAGLE-style speculative decoding [18], the manager accepts consecutive draft tokens that match the target-selected tokens. The accepted prefix length is

$$
a_r = \max\left\{a \in \{0, \ldots, K_r\} : d_{r,j} = y_{r,j}\ \forall j \le a\right\}.
\tag{12}
$$

The manager then commits the accepted prefix and the next target-selected token:

$$
C_r = (d_{r,1}, \ldots, d_{r,a_r}, y_{r,a_r+1}),
\tag{13}
$$

subject to end-of-sequence and output-length termination.

Our system maintains a one-token-offset continuation representation: the last committed token is the next target input, while the persistent target KV cache contains the preceding committed prefix. If $m_r = |C_r|$ tokens are committed, the manager retains exactly the $m_r$ newly computed input KV entries corresponding to the committed continuation and discards entries for uncommitted candidates. The manager updates the committed-token count and KV length, then synchronizes the draft state with the committed prefix. These updates do not depend on the selected $D$ or $K_r$.

Together, numerically consistent verification, position-keyed token selection, and aligned continuation states preserve request-level reproducibility under the evaluated configuration.

### 3.6 Implementation

We implement our system on SGLang v0.5.21 with an EAGLE3-based [18] draft model that generates candidates sequentially. Prefill is isolated per request to maintain consistent execution conditions [37]. Target verification disables Split-KV attention to preserve a stable arithmetic path. The first draft candidate is prepared in the preceding round.

The acceptance predictor uses lightweight, depth-specific logistic-regression models for generated and lookahead candidates. They estimate conditional token-acceptance probabilities using available draft statistics, request context, and recent acceptance history. The models are trained with binary log-loss on 512 ShareGPT prompts, separate from evaluation requests, and calibrated using Platt scaling.

**Table 1:** Experimental system configuration.

| Component | Description |
|---|---|
| GPU | NVIDIA H200 SXM, 141 GB HBM3e |
| CPU | 2 × Intel Xeon Platinum 8462Y+ |
| System memory | 2 TB |
| Operating system | Ubuntu 24.04.2 LTS |
| Linux kernel | 6.8.0-71-generic |
| NVIDIA driver | 580.126.16 |
| CUDA | 13.0 |
| PyTorch | 2.13.0 (CUDA 13.0 build) |
| Python | 3.12.3 |
| Serving framework | SGLang v0.5.21 |

The round-cost predictor uses regression fitted to measured decoding-round latency. Its features include batch size, aggregate and maximum context lengths, additional draft steps, verification-length variation, and controller overhead. It estimates the cost of prospective plans without executing their target verification. We use a fixed target capacity of $M = 128$. We select $K_{\max} = 3$ through offline calibration and keep it fixed throughout the evaluation. The calibration procedure and evaluation configuration are described in Section 4.1.

## 4 Evaluation

We evaluate our system in terms of online serving latency, throughput across active batch sizes, speculative execution costs, output reproducibility, and the contribution of its adaptive planning policy.

### 4.1 Experimental Setup

**Platform and workload.** Table 1 summarizes the experimental hardware and software environment. We evaluate our SGLang-based implementation [38] using Qwen3-32B [25, 33] in BF16 precision with tensor parallelism of one. The mixed online workload comprises 1,320 requests drawn from HumanEval [5], GSM8K [8], ShareGPT [28], and Blazedit [9]. We vary the offered load from 1 to 5 queries per second (QPS). The fixed target execution capacity is $M = 128$ token positions.

**Maximum speculation depth.** We select a global depth cap using offline calibration on 120 requests (30 per dataset), separate from the evaluation requests. We compare $K_{\max} \in \{2, 3, 4, 5, 7\}$ across 1–5 QPS and select $K_{\max} = 3$ based on mean E2E latency while checking tail-latency regressions. This cap remains fixed throughout evaluation.

**Baselines.** We compare against batch-invariant speculative decoding (BI-SD), CoRun [37] fixed-shape autoregressive decoding, LLM-42 [10] with full verification, and non-deterministic speculative decoding (ND-SD). BI-SD combines speculation with batch-invariant execution, a numerical-invariance approach described by He and Thinking Machines Lab [11]. ND-SD is included as a performance reference rather than a reproducibility-preserving alternative. All SD baselines use a fixed speculation depth of $K = 3$, matching the calibrated $K_{\max} = 3$ of our system. At each QPS, all systems receive the same offered workload.

**Metrics.** We report mean end-to-end (E2E) latency, mean time per output token (TPOT), and aggregate output-token throughput.

**Figure 4:** Normalized mean end-to-end latency.

**Figure 5:** Normalized mean time per output token.

### 4.2 End-to-End Serving Performance

**End-to-end latency.** Figure 4 reports mean E2E latency normalized to BI-SD at each QPS (lower is better). Compared with CoRun, a state-of-the-art deterministic serving baseline, our system reduces latency by 37.9–59.6% across all offered loads. This improvement demonstrates the benefit of using otherwise padded fixed-shape positions for speculative verification while preserving reproducible execution.

Compared with BI-SD, our system has 8.7% higher latency at 1 QPS but achieves 12.7–78.9% lower latency at 2–5 QPS. The largest reduction occurs at 3 QPS (78.9%), followed by 68.2% and 56.3% at 4 and 5 QPS, respectively. BI-SD relies on batch-invariant kernels whose target-forward execution cost is sensitive to active batch size. As concurrency increases, enforcing batch invariance can incur substantial kernel overhead, whereas our system’s fixed-shape target execution has a more gradual cost increase. This difference helps explain why the latency gap is particularly large at moderate and high loads. At 1 QPS, our system also incurs acceptance-prediction and speculation-planning overhead, which contributes to its modest latency disadvantage. At higher loads, the increasing target-forward cost of BI-SD becomes more consequential, helping explain the observed advantage of our system.

Our system also achieves lower latency than LLM-42 across all tested QPS values. Finally, it outperforms ND-SD at 3–5 QPS, although ND-SD is faster at 1–2 QPS. These comparisons show that our system remains competitive even against speculative decoding without the same reproducibility requirement.

**Decoding latency.** Figure 5 reports mean TPOT normalized to BI-SD at each QPS (lower is better). Our system reduces TPOT by 25.0–47.2% relative to CoRun across all offered loads, showing that its E2E latency gains also extend to token generation. Compared with BI-SD, our system incurs 7.8% higher TPOT at 1 QPS but achieves 13.9–48.1% lower TPOT at 2–5 QPS. This trend is consistent with the growing target-forward cost of batch-invariant kernels at higher concurrency, although prediction and planning add overhead to our system at low load. Notably, our system also reduces TPOT by 21.0–33.2% relative to ND-SD at 3–5 QPS. Since ND-SD uses a fixed speculation depth of $K = 3$, this result suggests that adaptive speculation can offset the cost of deterministic execution under higher serving loads.

**Figure 6:** Normalized output-token throughput versus active batch size.

### 4.3 Impact of Active Batch Size on Throughput

Figure 6 shows normalized output-token throughput as a function of active batch size $B$ on ShareGPT at 3 QPS. Throughput is normalized to BI-SD at each batch size (higher is better). Compared with CoRun, our system achieves up to 1.47× throughput at $B = 32$ and remains faster through $B = 96$. The two systems perform similarly at $B = 112$, while CoRun is faster at $B = 128$. These results reflect the diminishing opportunity for speculative verification as the active batch approaches the fixed execution capacity $M = 128$.

In contrast, our system maintains a throughput advantage over BI-SD at moderate and large active batch sizes, reaching 1.70× at $B = 80$ and 1.35× at $B = 128$. This trend is consistent with the greater target-forward cost of batch-invariant kernels at higher concurrency. Together, the results highlight two distinct effects: padding availability governs the gains over fixed-shape autoregressive decoding, while target execution efficiency contributes to the advantage over BI-SD.

### 4.4 Understanding Performance Gains

We examine the trade-off between additional speculative work and token-generation progress at 3 QPS. Forward progress denotes committed tokens per forward iteration, while decode efficiency measures committed tokens per millisecond of forward execution time.

Figure 7 breaks down forward execution time. Compared with CoRun, our system increases total forward execution time by 26.6%, while target-model computation increases by only 5.4%. The additional cost primarily comes from drafting, state management, and other runtime overheads. Thus, exploiting padded verification positions entails extra work despite the fixed target execution capacity. Figure 8 normalizes forward progress and decode efficiency to CoRun. Our system commits approximately 1.94× as many tokens per iteration and achieves 1.53× higher decode efficiency. The smaller gain in efficiency accounts for the additional forward execution time. These results show that the extra token progress outweighs its execution cost, helping explain the latency improvements observed in online serving.

**Figure 7:** Forward execution time breakdown.

**Figure 8:** Forward progress and decode efficiency.

### 4.5 Determinism Validation

We test whether our system reproduces identical outputs as batch composition, prefix lengths, and request-specific speculation lengths vary. With a fixed prompt and sampling seed, we compare generated token IDs and selected-token log probabilities across executions. The tests disable radix caching and chunked prefix caching.

Across batch sizes 1–50, both the single-prompt and mixed-prefix tests produce 1,275 responses each, with no token-ID mismatches. Numerical validation further compares 192 response pairs at 7,278 aligned output positions and finds a maximum absolute selected-token log-probability difference of zero. These results demonstrate output reproducibility across the tested execution conditions, without implying guarantees for untested configurations.

### 4.6 Ablation Study

We compare three policies with the same fixed target capacity and speculation limit $K_{\max} = 3$. *Static-K* uses $K = 3$ whenever sufficient padding is available. *Dynamic-K (Uniform)* distributes available speculative positions uniformly across requests without acceptance prediction or cost-aware planning. Both baselines skip speculation when padding is insufficient for their assigned lengths. Our system instead uses acceptance estimates and drafting-cost predictions to adapt speculation depth and verification lengths.

**Figure 9:** Mean E2E latency across speculation policies.

Figure 9 shows mean E2E latency normalized to Static-K at each QPS. The policies perform similarly at 1–2 QPS, while our system incurs a small overhead. At 3 QPS, both adaptive policies reduce latency by approximately 11% relative to Static-K. At 4–5 QPS, our system reduces latency by 33.9–35.2%, compared with 10.3–14.0% for Dynamic-K (Uniform). As QPS increases, larger active batches generally leave fewer padding positions available, making their allocation more consequential. Unlike uniform allocation, our system prioritizes speculative verification using predicted acceptance and execution cost. The larger gains at 4–5 QPS suggest that allocating limited padding capacity selectively is more effective than distributing it uniformly.

## 5 Related Work

*Reproducible LLM inference.* Dynamic batching and GPU kernel choices can change floating-point reduction orders and lead to different outputs for identical requests [11, 23, 35]. Batch-invariant kernels address this issue by stabilizing numerical execution across batch configurations, but can impose additional execution costs [11, 27]. CoRun [37] instead combines isolated prefill with fixed-shape decoding to maintain consistent execution conditions. When the active batch is smaller than the prescribed shape, its unused positions are padded. Our system retains fixed-shape target execution but uses these positions for speculative verification, improving the useful work performed per invocation.

LLM-42 [10] follows a different approach, using verification and recovery to enforce determinism on selected requests. This flexibility differs from the fixed-shape worker targeted by our system, which improves efficiency when reproducible execution is required for the served requests. These approaches address different tradeoffs between verification overhead, execution invariance, and the scope of determinism.

*Speculative decoding and adaptive speculation.* Early blockwise decoding demonstrated parallel prediction and verification for autoregressive models [29]. Classical speculative decoding uses a lightweight draft model to propose tokens for target-model verification [4, 15]. Medusa [3] introduces multiple decoding heads, and SpecInfer [22] organizes candidates into trees, while EAGLE and EAGLE-3 [17, 18] improve draft generation using target-model features. EAGLE-2 [16] explores dynamic draft trees, and Sequoia [6] studies scalable, robust speculative decoding. These methods focus on generating and verifying useful candidates. Our system instead addresses how many candidates to verify within an existing fixed-shape execution budget.

Speculation depth also affects performance because deeper drafting incurs additional cost and acceptance varies across requests. DISCO [21] adapts speculative lookahead, AdaEDL [1] uses an entropy-based acceptance bound for early draft stopping, and SpecDec++ [12] adapts candidate lengths. Other work explores self-verification [36], closed-loop speculation control [19], and serving-aware adaptation [13]. Our system similarly accounts for acceptance and drafting cost, but couples these estimates with a shared padding budget. It jointly selects batch-wide drafting depth and per-request verification lengths while keeping target execution shape fixed. Its verification follows the target-token matching procedure used in EAGLE-style speculative decoding [18]; its contribution lies in padding-aware allocation and reproducible execution rather than a new acceptance rule.

*Efficient LLM serving.* Systems such as vLLM [14] and SGLang [38] improve serving efficiency through batching, KV-cache management, and runtime optimizations. Prior work examines the interaction between speculation and batching [30]; BASS [24] studies batched speculative sampling, and MagicDec [26] targets the latency–throughput trade-off in long-context generation. TETRIS [32] studies draft-token selection for batch speculative decoding, making it closely related to our per-request verification allocation. Our system combines such allocation with batch-wide draft-depth control under a padding-derived budget and fixed-shape reproducible execution. Our system addresses a complementary inefficiency specific to fixed-shape deterministic serving: verification positions can be drawn from capacity that would otherwise be occupied by padding. Its contribution is the integration of capacity-aware speculation planning with reproducible verification and request continuation, rather than a new draft model or a general-purpose batching mechanism.

## 6 Conclusion

We presented a padding-aware speculative decoding system that reuses otherwise padded positions in fixed-shape deterministic LLM serving. By combining acceptance prediction with round-cost estimation, our system jointly adapts batch-wide drafting depth and per-request verification lengths to balance expected token progress against speculation overhead. It preserves the fixed target execution shape and coordinates verification, token selection, and request state for reproducible continuation. On Qwen3-32B with an NVIDIA H200 GPU, our system reduces mean end-to-end latency by 37.9–59.6% relative to CoRun across 1–5 QPS. Tests also confirm identical token sequences and selected-token log probabilities under the evaluated batching and speculation conditions. These results show that careful allocation of otherwise unused verification capacity can improve deterministic LLM serving without sacrificing reproducibility in the tested configurations.

## References

- [1] Sudhanshu Agrawal, Wonseok Jeon, and Mingu Lee. 2024. AdaEDL: Early Draft Stopping for Speculative Decoding of Large Language Models via an Entropy-based Lower Bound on Token Acceptance Probability. In *Proceedings of The 4th NeurIPS Efficient Natural Language and Speech Processing Workshop (Proceedings of Machine Learning Research, Vol. 262)*. 355–369.
- [2] Berk Atıl, Sarp Aykent, Alexa Chittams, Lisheng Fu, Rebecca J. Passonneau, Evan Radcliffe, Guru Rajan Rajagopal, Adam Sloan, Tomasz Tudrej, Ferhan Ture, Zhe Wu, Lixinyu Xu, and Breck Baldwin. 2025. Non-Determinism of “Deterministic” LLM System Settings in Hosted Environments. In *Proceedings of the 5th Workshop on Evaluation and Comparison of NLP Systems*. Association for Computational Linguistics, 135–148. doi:10.18653/v1/2025.eval4nlp-1.12
- [3] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. MEDUSA: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. In *Proceedings of the International Conference on Machine Learning (ICML)*. Vienna, Austria.
- [4] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating Large Language Model Decoding with Speculative Sampling. *arXiv preprint arXiv:2302.01318* (2023). https://arxiv.org/abs/2302.01318
- [5] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. 2021. Evaluating Large Language Models Trained on Code. *arXiv preprint arXiv:2107.03374* (2021). https://arxiv.org/abs/2107.03374
- [6] Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. 2024. Sequoia: Scalable and Robust Speculative Decoding. In *Advances in Neural Information Processing Systems*, Vol. 37.
- [7] Kexin Chu, Yang Zhou, and Wei Zhang. 2026. MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference. *arXiv preprint arXiv:2605.30218* (2026). https://arxiv.org/abs/2605.30218
- [8] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training Verifiers to Solve Math Word Problems. *arXiv preprint arXiv:2110.14168* (2021). https://arxiv.org/abs/2110.14168
- [9] Vijay Daita, Xinyu Lian, Lingming Zhang, and Jiawei Liu. 2025. Blazing-Fast Code Editing via Multi-Layer Speculation. https://github.com/ise-uiuc/blazedit.
- [10] Raja Gond, Aditya K Kamath, Ramachandran Ramjee, and Ashish Panwar. 2026. LLM-42: Enabling Determinism in LLM Inference with Verified Speculation. In *Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles* (Prague, Czech Republic) *(SOSP ’26)*. Association for Computing Machinery, New York, NY, USA, 916–931. doi:10.1145/3830418.3843901
- [11] Horace He and Thinking Machines Lab. 2025. Defeating Nondeterminism in LLM Inference. *Thinking Machines Lab: Connectionism* (2025). doi:10.64434/tml.20250910
- [12] Kaixuan Huang, Xudong Guo, and Mengdi Wang. 2025. SpecDec++: Boosting Speculative Decoding via Adaptive Candidate Lengths. In *Conference on Language Modeling (COLM)*. arXiv:2405.19715.
- [13] Kaiyu Huang, Hao Wu, Zhubo Shi, Han Zou, Minchen Yu, and Qingjiang Shi. 2025. AdaSpec: Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving. In *Proceedings of the 2025 ACM Symposium on Cloud Computing (SoCC)*. Association for Computing Machinery. doi:10.1145/3772052.3772239
- [14] Woosuk Kwon et al. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. In *Proceedings of the ACM Symposium on Operating Systems Principles (SOSP)*. doi:10.1145/3600006.3613165
- [15] Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast Inference from Transformers via Speculative Decoding. In *Proceedings of the International Conference on Machine Learning (ICML)*. Honolulu, Hawaii, USA.
- [16] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. In *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*. 7421–7432. doi:10.18653/v1/2024.emnlp-main.422
- [17] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. In *Proceedings of the 41st International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 235)*. 28935–28948.
- [18] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. In *Advances in Neural Information Processing Systems*.
- [19] Xiaoxuan Liu, Jongseok Park, Langxiang Hu, Woosuk Kwon, Zhuohan Li, Chen Zhang, Kuntai Du, Xiangxi Mo, Kaichao You, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. 2025. TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput. *arXiv preprint arXiv:2406.14066* (2025). https://arxiv.org/abs/2406.14066v3
- [20] Chris J. Maddison, Daniel Tarlow, and Tom Minka. 2014. A* Sampling. In *Advances in Neural Information Processing Systems*, Vol. 27.
- [21] Jonathan Mamou, Oren Pereg, Daniel Korat, Moshe Berchansky, Nadav Timor, Moshe Wasserblat, and Roy Schwartz. 2024. Dynamic Speculation Lookahead Accelerates Speculative Decoding of Large Language Models. In *Proceedings of the 4th NeurIPS Efficient Natural Language and Speech Processing Workshop (Proceedings of Machine Learning Research, Vol. 262)*. PMLR, 456–467. https://proceedings.mlr.press/v262/mamou24a.html
- [22] Xupeng Miao et al. 2024. SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification. In *Proceedings of the ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*. https://arxiv.org/abs/2305.09781
- [23] Aditi Patodiya. 2026. Same Request, Different Answer: Quantization Amplifies Cache-Induced Divergence in LLM Serving. *arXiv preprint arXiv:2609.04748* (2026). doi:10.48550/arXiv.2609.04748
- [24] Haifeng Qian, Sujan Kumar Gonugondla, Sungsoo Ha, Mingyue Shang, Sanjay Krishna Gouda, Ramesh Nallapati, Sudipta Sengupta, Xiaofei Ma, and Anoop Deoras. 2024. BASS: Batched Attention-optimized Speculative Sampling. In *Findings of the Association for Computational Linguistics: ACL 2024*. Association for Computational Linguistics, 8214–8224. doi:10.18653/v1/2024.findings-acl.489
- [25] Qwen Team. 2025. Qwen3-32B: Model Card. Hugging Face. https://huggingface.co/Qwen/Qwen3-32B
- [26] Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen, Vashisth Tiwari, Ruihang Lai, Jinyuan Shi, Ian En-Hsu Yen, Avner May, Tianqi Chen, and Beidi Chen. 2025. MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding. In *International Conference on Learning Representations (ICLR)*.
- [27] SGLang Team. 2025. Towards Deterministic Inference in SGLang and Reproducible RL Training. LMSYS Org Blog, https://lmsys.org/blog/2025-09-22-sglang-deterministic/.
- [28] ShareGPT. n.d.. ShareGPT. GitHub repository. https://github.com/domeccleston/sharegpt Conversation-sharing project. Accessed October 30, 2026.
- [29] Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. 2018. Blockwise Parallel Decoding for Deep Autoregressive Models. In *Advances in Neural Information Processing Systems*, Vol. 31. https://arxiv.org/abs/1811.03115
- [30] Qidong Su, Christina Giannoula, and Gennady Pekhimenko. 2023. The Synergy of Speculative Decoding and Batching in Serving Large Language Models. *arXiv preprint arXiv:2310.18813* (2023).
- [31] Yuxin Wang, Yuhan Chen, Zeyu Li, Xueze Kang, Yuchu Fang, Yeju Zhou, Yang Zheng, Zhenheng Tang, Xin He, Rui Guo, Xin Wang, Qiang Wang, Amelie Chi Zhou, and Xiaowen Chu. 2025. BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems. In *Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2 (KDD)*. Association for Computing Machinery, 5831–5841. doi:10.1145/3711896.3737413
- [32] Zhaoxuan Wu, Zijian Zhou, Arun Verma, Alok Prakash, Daniela Rus, and Bryan Kian Hsiang Low. 2025. TETRIS: Optimal Draft Token Selection for Batch Speculative Decoding. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*. 33329–33345. doi:10.18653/v1/2025.acl-long.1598
- [33] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, et al. 2025. Qwen3 Technical Report. *arXiv preprint arXiv:2505.09388* (2025).
- [34] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. 2022. Orca: A Distributed Serving System for Transformer-Based Generative Models. In *Proceedings of the 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*. USENIX Association, 521–538. https://www.usenix.org/conference/osdi22/presentation/yu
- [35] Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. 2025. Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference. In *Advances in Neural Information Processing Systems*.
- [36] Ziyin Zhang, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Rui Wang, and Zhaopeng Tu. 2025. Draft Model Knows When to Stop: Self-Verification Speculative Decoding for Long-Form Generation. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP)*. Association for Computational Linguistics, 16685–16697. doi:10.18653/v1/2025.emnlp-main.844
- [37] Shiju Zhao, Jiacheng Yang, Qihang Chen, Junhao Hu, Jiaqi Zheng, Guihai Chen, and Xusheng Chen. 2026. CoRun: Padding is Simple and Efficient for Deterministic LLM Inference. *arXiv preprint arXiv:2608.14376* (2026). https://arxiv.org/abs/2608.14376
- [38] Lianmin Zheng et al. 2024. SGLang: Efficient Execution of Structured Language Model Programs. In *Advances in Neural Information Processing Systems*.
