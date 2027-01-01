# FASER: Fine-Grained Phase Management for Speculative Decoding in Dynamic LLM Serving

> **Paper metadata**
>
> - **Authors:** Wenyan Chen, Chengzhi Lu, Yanying Lin, Dmitrii Ustiugov
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-04-22
> - **Identifier:** arXiv:2604.20503v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2604.20503v1)
> - **Ingest source:** `README/Papers/pdfs/faser-fine-grained-phase-management-for-speculative-decoding-in-dynamic-llm-serving.pdf` ([PDF](https://arxiv.org/pdf/2604.20503))
> - **Source SHA-256:** `d26ccc2cfb51e74e5dea310e5c61cdb7922c4e7023f35903005ddb638ab61c3d`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2604.20503v1) — panel captions for Figures 2, 5, 13, 15, 16; HTML SHA-256 `70e81ca64619dd55fc14526d903f19e829fbb9e1dc0bfb0b749c2d6e9be0089f`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](./padding-aware-adaptive-speculative-decoding-for-efficient-deterministic-llm-serving.md) — Compare speculation depth under changing batch pressure.
- [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput](./turbospec-closed-loop-speculation-control-system-for-optimizing-llm-serving-goodput.md) — Compare speculation depth under changing batch pressure.
- **Papers:** [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — cites this paper (arXiv:2604.20503)

---

# FASER: Fine-Grained Phase Management for Speculative Decoding in Dynamic LLM Serving

Wenyan Chen
NTU Singapore
Singapore

Chengzhi Lu
NTU Singapore
Singapore

Yanying Lin
Shenzhen Institutes of Advanced Technology, CAS; UCAS
China

Dmitrii Ustiugov
NTU Singapore
Singapore

## Abstract

Speculative decoding (SD) is a widely used approach for accelerating decode-heavy LLM inference workloads. While online inference workloads are highly dynamic, existing SD systems are rigid and take a coarse-grained approach to SD management. They typically set the speculative token length for an entire batch and serialize the execution of the draft and verification phases. Consequently, these systems fall short at adapting to volatile online inference traffic. Under low load, they exhibit prolonged latency because the draft phase blocks the verification phase for the entire batch, leaving GPU computing resources underutilized. Conversely, under high load, they waste computation on rejected tokens during the verification phase, overloading GPU resources.

We introduce _FASER_, a novel system that features fine-grained SD phase management. First, FASER minimizes computational waste by dynamically adjusting the speculative length for each request within a continuous batch and by performing early pruning of rejected tokens inside the verification phase. Second, FASER breaks the verification phase into frontiers, or chunks, to overlap them with the draft phase. This overlap is achieved via fine-grained spatial multiplexing with minimal resource interference. Our FASER prototype in vLLM improves throughput by up to 53% and reduces latency by up to 1.92× compared to state-of-the-art systems.

## 1 Introduction

Large Language Model (LLM) inference is fundamentally constrained by autoregressive decoding: each token depends on all previously generated tokens, which forces sequential execution and limits parallelism. As a result, token generation remains a key obstacle to efficient LLM serving. Speculative Decoding (SD) [8, 22] has been proposed to address this bottleneck by decoupling token generation into two stages: a lightweight draft model generates multiple candidate tokens sequentially, and a larger target model verifies these candidates in a single parallel pass, reducing the decode latency compared to a single large model.

While SD can be effective under relatively stable operating conditions, production LLM serving workloads are far more volatile: request arrival rates can fluctuate by up to 35× between peak and valley periods [35, 37, 43]. Such workload variation continuously shifts the effective batch size and the system's runtime bottleneck, making a single SD configuration difficult to sustain. In particular, SD does not degrade gracefully as load changes, because its draft generation and target-side verification are still managed at relatively coarse granularity.

This mismatch manifests in three ways. First, under small batches or low load, the draft phase can become the critical path: the system must wait for the draft model to iteratively produce speculative tokens before verification can proceed, leaving GPU resources underutilized and inflating request latency. Second, as the batch grows, the bottleneck shifts to target-side verification. As shown in § 2.2, the target model verifies all drafted tokens in a single parallel pass, even though some of them are unlikely to be accepted, wasting substantial computation on the inevitably rejected suffix. Third, a higher acceptance rate does not necessarily imply lower latency. We find that although a higher acceptance rate reduces the number of SD iterations, it does not eliminate the computational waste incurred by verifying large batches containing many tokens from rejected suffixes.

Existing SD systems mainly optimize performance through coarse-grained strategies, such as improving draft efficiency, increasing token acceptance, reducing the number of tokens sent for verification, or splitting requests into micro-batches to overlap draft and target execution [31, 55]. While effective in specific scenarios, these approaches remain insufficient for dynamic serving workloads. Specifically, improving acceptance alone cannot resolve the significant verification overhead and resource waste that arise at large batch sizes. Also, although micro-batch parallelism can hide part of the latency, each request still incurs a full draft-verification cycle, making it difficult to provide consistently low latency when batches are small. Together, these results reveal a common limitation of existing SD systems: they manage draft generation and target verification at coarse granularity, even though the bottleneck between the two shifts significantly with workload dynamics.

These limitations point to two opportunities for improving SD under dynamic workloads. First, _verification need not process all drafted tokens equally_: tokens in the rejection suffix can be identified early and skipped to reduce wasted target-side computation. Second, _draft generation and verification need not remain as two monolithic stages_: they can be pipelined at finer granularity so that verification starts earlier and overlaps with ongoing drafting. Realizing these opportunities, however, requires overcoming two challenges. The first is how to identify the rejected suffix accurately with sufficiently low overhead. The second is how to maintain an effective balance between the draft and verification phases when workload conditions, batch composition, and acceptance behavior change over time.

To address these challenges, we present FASER, an SD system that manages the draft and verification phases at _fine granularity_. FASER is built on three key ideas. First, it introduces a lightweight token-wise early-exit mechanism to identify the rejected suffix _during_ verification, thereby reducing computational overhead. Second, FASER introduces _Frontier_, a fine-grained execution abstraction that enables verification to begin before the draft phase completes and to proceed concurrently with ongoing drafting, reducing the decode latency under low load. Third, FASER couples these mechanisms with an online controller that adapts speculative length and draft-target resource partitioning to the current serving condition. Together, these techniques allow FASER to respond to the shifting bottlenecks of SD.

We implement FASER atop vLLM [19] and evaluate it with various models and datasets using production inference traces. Experimental results show that FASER delivers up to 53% higher throughput and 1.92× lower latency than state-of-the-art SD systems, with the greatest benefits observed under dynamic, highly variable request patterns.

## 2 Background

In this section, we first introduce SD and describe how it accelerates token generation in LLMs. We then analyze the limitations of existing SD approaches and highlight the key opportunities and challenges in optimizing SD for multi-request serving scenarios.

### 2.1 Speculative Decoding Basics

In conventional autoregressive LLM serving, generating _k_ output tokens requires _k_ decoding iterations because each token depends on all previously generated tokens. This strict sequential dependency makes decoding slow, especially for large models. Speculative decoding (SD) [8, 22] mitigates this bottleneck by reducing the number of target-model decoding iterations.

**Figure 1.** Speculative decoding iteration for batched requests, with a speculative token length of 5 for drafting.

**Figure 2.** Decode latency breakdown, showing the draft and verification phases' contributions, absolute (a) and relative (b). Draft/target model are Qwen3-0.6B/Qwen3-32B.

(a) Absolute latency

The key idea of SD is that verifying multiple candidate tokens in parallel with the target model is often more efficient than generating them strictly one by one. As shown in Fig. 1, SD first employs a lightweight _draft_ model to produce _k_ candidate tokens conditioned on a prompt prefix. A larger _target_ model then verifies these drafted tokens in parallel to determine whether their logits are consistent with the target model's distribution. Once the target model finishes verifying the entire speculative sequence, the SD system accepts the tokens with matching logits until it encounters the first token with a logit mismatch, discarding the subsequent part of the speculative sequence, which we further refer to as the _rejected suffix_. The system then resamples the first mismatched token using the target model and then resumes the same SD procedure for a new sequence.

The ratio of accepted drafted tokens to the total number of drafted tokens, referred to as the _acceptance rate_, reflects how well the draft model aligns with the target model for each generated token sequence. The decoding process continues with the updated prefix until either the EOS token is generated or the maximum output length is reached. The efficiency of SD, therefore, depends not only on the acceptance rate but also on the costs of draft generation and target-side verification in each iteration.

In production deployments, LLM serving systems deploy instances that process many LLM requests concurrently in continuous batches [19]. State-of-the-art SD-enabled systems [6, 38, 39, 41, 47] apply a similar approach: to fully utilize the resources and maximize throughput, the draft model first generates speculative tokens for all requests in a batch simultaneously, and then the target model verifies all generated tokens in parallel. However, such rigid serialized processing may reduce system throughput under a highly dynamic load, as observed in real-world traces [35, 37, 43].

### 2.2 SD System Efficiency under Dynamic Workload

Real-world LLM serving deployments exhibit highly dynamic workloads [35, 37, 43], where the valley periods show 1.7∼35× lower RPS compared to the peak periods [37]. Moreover, prior work [20] confirms substantial fluctuations in batch size when replaying these traces in a GPU cluster. Hence, we study the decode bottlenecks in SD systems across different batch sizes using the Chat trace from DynamoLLM [37] to model request arrivals, ShareGPT [2] to provide realistic prompts, Qwen3-0.6B as the draft model, and Qwen3-32B as the target model, all evaluated on a 96GB NVIDIA H100 GPU with a fixed speculative length of 6.

**Verification becomes the dominant computational bottleneck of SD under high load.** Fig. 2 shows the inference latency, measured as time per output token, and this latency's breakdown between draft and target latency components in an SD system, when sweeping the batch size from 16 to 256. We observe that overall latency increases significantly with increasing the batch size (Fig. 2a). Fig. 2b further shows that verification consistently contributes more latency than drafting, and this dominance becomes more pronounced with larger batch sizes, with verification accounting for up to 83% of the total latency. The underlying reason is that verification over large batches places much heavier demand on GPU compute resources, saturating them, while draft latency remains comparatively stable because the draft model is substantially smaller and faster.

**Serial execution of the draft and target phases for small request batches substantially increases the latency.** With small batch sizes, the draft phase contributes nearly half of the generation latency, as shown in Fig. 2b. The reason is that most existing speculative decoding systems [16, 26, 31, 34] execute draft generation and target verification strictly sequentially, blocking the verification phase from starting until draft generation for the entire batch completes. This serialized execution results in poor GPU utilization and longer decode times.

**Higher acceptance ratio does not always lead to lower latency.** Unlike prior works that focus solely on maximizing acceptance ratios [46, 52, 54, 57], we observe that the speculative token length creates a fundamental tradeoff between acceptance efficiency and verification overhead.

**Table 1.** Comparison of representative SD systems in addressing problems when serving dynamic loads.

| Method | Static Spec. Length | High-overhead Verification | Serial Execution |
|---|---|---|---|
| SpecInfer [31] | ✗ | ✓ | ✗ |
| AdaSpec [16] | ✓ | ✗ | ✗ |
| Smurfs [42] | ✓ | ✗ | ✓ |
| FASER (Ours) | ✓ | ✓ | ✓ |

As shown in Fig. 3a, increasing token length naturally decreases the acceptance ratio because later speculative tokens are more likely to deviate and be rejected. However, the highest acceptance ratio (achieved at length 1) does not yield the lowest latency; instead, our setup achieves optimal latency at length 3 (Fig. 3b). This is because shorter token lengths require more SD iterations, bottlenecking performance with frequent, unamortized verification rounds. Conversely, longer lengths reduce the number of iterations but waste substantial compute: the target model must verify the entire draft sequence in parallel, wasting heavy computational resources on suffix tokens destined for rejection. Ultimately, the cost of verifying these rejected tokens outstrips the benefits of fewer iterations. SD systems must therefore dynamically navigate this trade-off, adjusting token length based on current load and workload characteristics.

**Figure 3.** Acceptance ratio and decode latency when increasing speculative token length, with the batch size of 32.

### 2.3 Limitations of Existing Systems

Recent work has explored various optimizations to alleviate the verification bottleneck and the acceptance-ratio/latency trade-off induced by speculative token length, as discussed in § 2.2. Nevertheless, under dynamic request arrivals in real-world traces, representative SD serving systems still fall short in addressing several key inefficiencies, including the _static speculative length_, _high-overhead verification_, and _serial execution_, as summarized in Table 1.

**SpecInfer** [38] improves SD mainly by increasing candidate diversity and verifying a token tree in a single target pass. While it partially mitigates the constraints of a _static speculative length_ via tree-based speculation, this design primarily focuses on reducing the total number of verification rounds rather than the latency of each individual round. Moreover, the computational complexity of tree construction, combined with the strictly _serial execution_ of drafting and verification phases, leaves GPU resources underutilized under low load. Under high load, it fails to resolve the _high-overhead verification_ bottleneck, as the target model must process the entire tree structure.

**AdaSpec** [16] addresses the _static speculative length_ through adaptive tuning and confidence-guided token elimination with considering SLO constraints. However, it fails to optimize the _high-overhead verification_ stage because the target model still verifies the entire speculative sequence. Consequently, it cannot avoid wasting substantial computation on tokens in the rejected suffix, which remains a critical path bottleneck. Furthermore, AdaSpec maintains a _serial execution_ workflow, which results in poor GPU utilization and prolonged latency under dynamic, low-load traffic.

**Smurfs** [42] optimizes mixed-task scenarios by leveraging multiple SSMs and adapts speculation length online to balance the accepted tokens against verification cost, thereby addressing the _static speculative length_ issue. It further introduces pipelined execution to overlap SSM speculation with LLM verification across batches which addressed _serial execution_. However, this overlap primarily operates at a coarse granularity and fails to exploit fine-grained spatial multiplexing on a single GPU. Consequently, Smurfs falls short in fundamentally reducing the _high-overhead verification_ work, as the selected speculative tokens are still verified in a round-based manner without the ability to prune the verification critical path mid-execution.

The limitations of these existing approaches, particularly their inability to adapt verification behavior and serial execution of drafting and verification to dynamic loads, motivate a more holistic SD system FASER. By addressing all three key inefficiencies in a unified design, FASER responsively adapts to dynamic workloads through the considering both draft-target interaction and verification behavior.

## 3 Opportunities and Challenges

Based on the above observations, we identify two opportunities and the corresponding challenges for re-designing SD systems to serve highly dynamic LLM inference traffic.

**_Opportunity 1_: Early Exit to Combine Deep Speculation with Low Verification Overhead.** In § 2.2, we show that increasing the acceptance ratio may not always improve performance due to the increasing computational overhead of verifying the tokens from the rejected suffix. For example, with a batch size of 32 and a speculative length of 6, we see, on average, more than half of the tokens are rejected during verification, meaning that around half of the FLOPS spent on inference serving are wasted. This observation creates an opportunity: if the system could predict the boundary between accepted tokens and tokens in the rejected suffix, it could terminate early, skipping the computation for the rejected suffix.

To exploit this opportunity, we explore a token-wise early-exit mechanism inspired by prior early-exit methods for standard autoregressive decoding [13]. As illustrated in Fig. 4, after each verification layer, the system uses the intermediate outputs to estimate whether further verification of the earliest unverified drafted token is worthwhile. If not, we terminate verification early and avoid executing deeper layers for that token and its speculative suffix. Otherwise, we continue verification to the next layer and repeat the same decision process. In this way, the verifier can adaptively skip unnecessary work for low-value speculative continuations while still fully processing promising ones.

The key **challenge (** _C_ 1 **)** to enable efficient early exit is to accurately predict reject suffix with low overhead. Using the same experimental setup as in § 2.2, we find that a simple Top-_K_ (_K_=10) logit-based signal between the draft and target models can predict the beginning of the rejected suffix with high accuracy, reaching up to 95%, at several intermediate layers of the target model, before full verification completes. This signal allows the verifier to bypass a substantial fraction 25% of verification computation and yields up to 19% latency reduction, as shown in Fig. 5a and Fig. 5b. However, SD systems do not directly expose the interaction between the draft and target models, requiring additional instrumentation in the runtime. Moreover, the choice of _K_ directly affects the tradeoff between prediction accuracy and signal-computation overhead. As a result, designing an effective early-exit mechanism requires jointly considering the prediction method and its control parameters, which becomes even more difficult with dynamic workloads (§ 2.2).

**Figure 4.** Example of the token-wise early-exit method. A token marked with × is exited early and does not participate in the remaining layers. True and False in the box indicate whether the early-exit decision agrees with the outcome of full verification without early exit.

**Figure 5.** Accuracy of the rejected suffix predictor, shown as total and false early exit rates at different layers, and the associated latency reduction, measured with the speculative length of 6 and batch size of 32.

(a) Predictor accuracy

(b) Inference latency reduction

**_Opportunity 2:_ Latency Reduction through Fine-grained Draft-Verification Overlap.** In existing SD systems, each decoding iteration is still executed largely as two serialized stages on the same GPU: draft generation followed by target verification. This stage-by-stage execution can unnecessarily increase latency, because neither stage fully utilizes the GPU in isolation. In our experiments with a batch size of 128 and a speculative length of 6, we still observe SM occupancy below 20%, indicating that substantial GPU resources remain idle even under a relatively large batch. Moreover, the draft stage typically exhibits much lower SM occupancy than target-side verification [32]. These results suggest that the two stages need not execute in strict isolation, and that the unused hardware slack can be exploited to overlap them.

This underutilization creates an opportunity for fine-grained pipelining across SD iterations to reduce the latency. As illustrated in Fig. 6, the draft execution of iteration _i_ can overlap with the target verification of iteration _i_ − 1, allowing the system to exploit otherwise idle GPU resources and reduce end-to-end latency.

**Figure 6.** Example of pipeline overlap between draft generation and target verification. _i_ means the _i_-th iteration of draft generation or target verification in SD.

However, realizing this opportunity is non-trivial because draft generation and target verification are strongly coupled in SD. The draft model cannot continue generating arbitrarily far ahead: whether subsequent drafting is valid depends on the verification result of previously drafted tokens. Once verification rejects a token, all later speculative tokens become invalid and must be discarded, so the next drafting step must restart from the verified prefix. As a result, draft generation is gated by verification progress, making overlap fundamentally different from simply co-scheduling two independent GPU tasks. This leads to another key **challenge** (_C_ 2): enabling fine-grained overlap without violating the strict dependency between verification outcomes and subsequent drafting. Under dynamic workloads, changing batch composition and acceptance behavior can continuously shift the valid drafting frontier, making static overlap policies ineffective.

## 4 System Design

Motivated by the opportunities and challenges identified in § 3, we develop FASER, a system that jointly optimizes the draft and verify stages to reduce per-token inference latency and improve overall throughput under dynamic loads.

Fig. 7 illustrates the overall workflow and key design of FASER. At a high level, FASER serves incoming inference requests through a controller that jointly determines (1) how many speculative tokens to draft, (2) how far each drafted token should proceed in verification, and (3) how GPU SM resources should be partitioned between the draft and target models to improve pipeline efficiency.

To support these online decisions, the **_Offline Profiler_** ❶ first profiles the draft-target pair under a range of execution conditions, including different batch sizes, speculative lengths, and SM partition configurations. It records the latency and throughput characteristics of both models, as well as the performance impact of overlapping their execution under different resource splits. These profiling results are then summarized into lightweight performance tables used by the online controller to predict the latency and the benefit of different serving decisions.

Inference requests arrive continuously and are first handled by the **_Adaptive Drafter_** ❷. Based on the current batch size, request load, and offline profiling results, it determines the speculative length for the current verification round. The objective is to select a draft length that provides enough speculative parallelism to improve efficiency, while avoiding overly long drafts that would increase verification overhead and reduce acceptance efficiency.

The drafted tokens are then processed by the **_Token-wise Early Exiter_** ❸ during target-side verification. At each verification layer, FASER evaluates whether each drafted token remains worthwhile to continue verifying based on its Top-_K_ signal and the current system condition. Once a token is judged unlikely to be accepted, FASER terminates verification for that token and discards its speculative suffix, thereby avoiding unnecessary deeper-layer computation and reducing verification time.

To further maximize efficiency, the **_Pipeline Overlapper_** ❹ enables fine-grained overlap between draft generation and target verification, transforming these traditionally serialized stages into a concurrent pipeline. By leveraging GreenContexts [1], FASER explicitly partitions GPU SM resources to co-locate the draft-target pair with minimal resource interference. This hardware-aware spatial multiplexing effectively reduces pipeline bubbles and exploits idle hardware slack, leading to significantly improved GPU utilization and overall serving throughput.

**Figure 7.** FASER architecture overview.

### 4.1 Adaptive Drafting

Being fully compatible with continuous batching [19], FASER chooses speculative length for newly arrived requests at run time while adjusting it for those that are already in a batch. This fine-grained adaptivity allows FASER to tailor to the dynamic workload characteristics in contrast to the prior methods [17, 23, 29, 39, 44], which choose speculative length for all requests in an entire batch despite the growing diversity in decode requests, e.g., coding, conversation, agentic, reasoning, and highly volatile inter-arrival distribution, like in BurstGPT [43].

The **_Adaptive Drafter_** in FASER jointly considers acceptance behavior and runtime latency under the current batch size _b_ and SM allocation _r_, and assigns each request _i_ its own speculative length _s_i_. However, choosing the speculative length for each request is still non-trivial. A larger speculative length may increase the number of committed tokens when the acceptance ratio is high, but it also increases verification latency. Moreover, although the speculative length is selected per request, all requests are still executed under the same batch context and therefore remain coupled through the current batch size _b_ and SM allocation _r_. As a result, the best speculative length for each request should be chosen jointly according to its acceptance behavior and runtime latency under the current (_b_,_r_).

**4.1.1 Optimization Objective.** For each request _i_ and each candidate speculative length _s_ ∈ S, the system maintains two online statistics from recent batches under the current serving context (_b_,_r_): the historical acceptance estimate _â_i_(_s_ ; _b_,_r_) and the observed batch-latency estimate _T̂_(_s_ ; _b_,_r_). We use them to estimate the average latency contribution per committed token:

$$J_i(s; b, r) = \frac{\hat{T}(s; b, r)}{s \cdot \hat{a}_i(s; b, r) + \epsilon}, \tag{1}$$

where S denotes the discrete candidate set of speculative lengths and _ε_ is a small constant for numerical stability. Here, _s_ · _â_i_(_s_ ; _b_,_r_) is the expected number of committed tokens contributed by request _i_ in one speculative verification step under the current context (_b_,_r_). The controller then assigns request _i_ the speculative length

$$s_i^*(b, r) = \arg\min_{s \in \mathcal{C}} J_i(s; b, r). \tag{2}$$

Although latency is observed at batch granularity and therefore shared by requests in the same verification step, we treat _T̂_(_s_ ; _b_,_r_) as a contextual feedback signal under the current (_b_,_r_), while keeping the acceptance term request-specific through _â_i_(_s_ ; _b_,_r_).

This objective is simple but effective. A higher acceptance ratio reduces the cost by increasing useful committed tokens, while a higher latency increases the cost. As a result, the selected _s_ naturally balances the benefit of longer speculation against its additional verification overhead.

**4.1.2 GP-LCB-Based Online Search.** Although S is small, probing all speculative lengths online is still undesirable because each trial affects serving latency and the objective in Eq. 1 is noisy under dynamic loads. We therefore treat _J_(_s_ ; _b_,_r_) as a black-box function and use GP-LCB [11] to search for its minimizer.

At round _n_, the **_Adaptive Drafter_** maintains a Gaussian Process posterior with mean _μ_{n−1}_(_s_ ; _b_,_r_) and standard deviation _σ_{n−1}_(_s_ ; _b_,_r_) for each candidate _s_ ∈ S. The next speculative length is selected as

$$s_n = \arg\min_{s \in \mathcal{S}} \mu_{n-1}(s; b, r) - \sqrt{\beta_n}\,\sigma_{n-1}(s; b, r), \tag{3}$$

where _β_n_ balances exploitation and exploration. After executing the batch with _s_n_, the **_Adaptive Drafter_** records the observed cost

$$\tilde{J}(s_n; b, r) = \frac{T_{\mathrm{obs}}(s_n, b, r)}{s_n \cdot a_{\mathrm{obs}}(s_n, b, r) + \epsilon}, \tag{4}$$

and uses it to update the Gaussian Process posterior.

**Figure 8.** The workflow of adaptive token-wise early exiting. Input includes three requests, each with 3 draft tokens. The output gray blocks represent the token with no logits.

To remain adaptive, the **_Adaptive Drafter_** maintains statistics over a sliding window of recent batches rather than the full history. This design allows it to quickly respond to changes in load, batch size, and available SM resources, while avoiding repeated sweeps over the full candidate set.

### 4.2 Token-wise Early Exiting

When drafted tokens are submitted to the target model for verification, FASER employs a lightweight token-wise early-exit mechanism to avoid unnecessary verification on tokens that would ultimately be rejected, thus reducing the wasted verification work highlighted by challenge _C_ 1 (§ 3).

As shown in Fig. 8, FASER enables token-wise early exit after the first _L_ init layers, where hidden states become sufficiently informative for verification pruning decisions. Starting from layer _ℓ_ ≥ _L_ init, the hidden states of the currently active speculative tokens are forwarded to the estimator asynchronously, while the main verification stream continues without blocking. When the estimator returns an updated mask, the next transformer layer immediately prunes the tokens predicted to belong to the rejected suffix, and only the remaining tokens proceed to subsequent layers. This process repeats iteratively across layers until verification completes. Finally, before logits are produced, FASER restores pruned positions to the original tensor layout to preserve compatibility with the downstream speculative-decoding pipeline.

To improve pruning efficiency while minimizing the redrafting iteration caused by the incorrect pruning, FASER adopts an acceptance-aware pruning policy coordinated with the **_Adaptive Drafter_**. Recall that each request _i_ in the current batch can use its own speculative length _s_i_ under the same serving context (_b_,_r_). For request _i_, the estimator uses the historical acceptance estimate _â_(_s_i_ ; _b_,_r_) to approximate the number of speculative tokens that are likely to fall into the rejected suffix:

$$\hat{k}_{\mathrm{rej},i} = s_i \cdot \left(1 - \hat{a}(s_i; b, r)\right). \tag{5}$$

Aggregating over the current batch B, the estimated number of potentially prunable tokens is

$$\hat{k}_{\mathrm{rej}}(\mathrm{B}; b, r) = \sum_{i \in \mathrm{B}} \hat{k}_{\mathrm{rej},i}. \tag{6}$$

Let _T_t_(_b_,_r_,_s_) denote the measured target-side verification time for _s_ speculative tokens under batch size _b_ and SM allocation _r_, _T_{ee}_(_b_,_r_,_s_) the latency of the early-exit estimation, and _T_{pr}_(_b_,_r_,_s_) the pruning overhead. If the estimator is invoked after layer _ℓ_, the remaining verification depth is _L_r_(_ℓ_) = _L_ − _ℓ_. Because the estimator runs asynchronously, its latency does not directly stall the main stream, but it reduces the remaining layers over which pruning can still save work. We therefore convert estimator latency into an equivalent number of consumed verification layers:

$$\Delta L_{ee}(b, r, s) = L \cdot \frac{T_{ee}(b, r, s)}{T_t(b, r, s)}. \tag{7}$$

The effective remaining depth that can still benefit from pruning is then

$$L'_r(\ell; b, r, s) = \max\left(L_r(\ell) - \Delta L_{ee}(b, r, s), 0\right). \tag{8}$$

which gives the maximum verification time that pruning can still save:

$$T_{\mathrm{save}}(\ell; b, r, s) = \frac{L'_r(\ell; b, r, s)}{L} \cdot T_t(b, r, s). \tag{9}$$

FASER triggers pruning only when the remaining benefit exceeds the pruning overhead under the current serving condition:

$$T_{\mathrm{save}}\left(\ell; b, r, \hat{k}_{\mathrm{rej}}(\mathrm{B}; b, r)\right) > T_{pr}\left(b, r, \hat{k}_{\mathrm{rej}}(\mathrm{B}; b, r)\right). \tag{10}$$

Otherwise, the estimator output is ignored because the residual verification work is too small to amortize the computational cost of pruning.

For the token-level decision, FASER follows the Top-_K_ criterion in [13]: a drafted token that falls outside the current Top-_K_ set of the intermediate logits is marked as unlikely to be accepted and becomes a pruning candidate. To reduce erroneous pruning in shallow layers, FASER uses a depth-dependent threshold _K_ℓ, which is conservative near _L_ init and becomes stricter only at deeper layers when hidden states are more reliable. Regardless of whether pruning is triggered, the current layer output is still forwarded to the estimator for the next asynchronous early-exit evaluation.

### 4.3 Fine-grained Overlap of the SD Phases

FASER aims to transform draft-verification overlap into a practical mechanism for SD, with addressing _C_ 2 highlighted in § 3. The design must satisfy three requirements: expose overlap at fine granularity rather than as two monolithic stages, ensure that the latency hidden by co-execution outweighs the interference it introduces, while preserving the original correctness semantics of speculative decoding.

To this end, FASER organizes speculative tokens as a _frontier_, i.e., the currently verifiable prefix of drafted tokens, and lets the target model verify this frontier incrementally in chunks. Once a frontier chunk is verified, accepted tokens are committed immediately. If a rejection is observed, FASER resets the frontier: it commits the accepted prefix together with the recovery token produced by the target model, discards all remaining speculative tokens beyond the rejection point, and restarts drafting from the newly committed prefix. This reset-and-continue behavior allows FASER to sustain speculative work within the same scheduling step, so that a rejection does not introduce an idle gap before useful drafting resumes. In this way, frontier execution changes when speculative work is exposed and consumed, but not the correctness semantics of speculative decoding.

Based on this frontier abstraction, FASER overlaps drafting and verification at chunk granularity. As shown in Fig. 9, FASER places the draft and target models in separate Green Contexts with controlled SM allocations, allowing them to make progress concurrently with bounded compute-side interference. While the target model verifies the current frontier chunk, the draft model generates the next chunk in parallel using the latest committed prefix, so the system no longer alternates between a full drafting phase and a full verification phase. At each synchronization point, newly drafted tokens are merged into the active verification buffer, and the next verification round begins immediately. This turns speculative decoding into a finer-grained producer-consumer pipeline, in which verification consumes the current frontier chunk while drafting prepares the next one in parallel. The chunk size _s_c_ is chosen to balance draft and verification stages according to their estimated execution times, according to the requirement: _T_q_(_s_c_ ; _b_,_r_) + _s_ / _s_c_ · _T_p_(_s_c_ ; _b_, 1 − _r_) < _T̂_(_s_ ; _b_,_r_), where _T_q_ and _T_p_ are the draft and target latency with given batch size _b_, SM allocations _r_ (1 − _r_), and speculative length _s_.

**Figure 9.** Illustration of overlapping draft and verification phases in FASER. The speculative length is set as 4, and the frontier chunk size is 2.

When a chunk is fully accepted, the pre-drafted next chunk is available, and verification can continue without delay, as illustrated by R2 in Fig. 9. When a chunk is rejected, the frontier is reset: all speculative tokens beyond the rejection point are discarded, including any generated for subsequent chunks, and drafting restarts from the newly committed prefix. Thus, overlap changes only the execution schedule, not the acceptance behavior of speculative decoding.

Together, frontier execution and Green Contexts make overlap practical. Frontier execution defines when speculative work becomes verifiable, when to commit it, and when to discard it after rejection. Green Contexts bound compute-side interference while allowing both models to progress concurrently, though shared HBM bandwidth and cache hierarchy still introduce memory contention. FASER therefore enables overlap selectively, only when the draft latency savings are expected to outweigh co-execution overhead.

### 4.4 Offline Profiling

To support FASER's mechanisms, FASER performs offline profiling of the draft model, target model, and token-wise early-exit verification latency under different batch sizes, token lengths, and SM allocations. The resulting profiles guide dynamic parameter adjustment during online serving. FASER runs all profilers in a daemon that updates their parameters in the background.

**4.4.1 Draft Latency Profiling.** The latency of the draft model is mainly affected by three factors: batch size _b_, token length _s_, and SM allocation _r_. We observe that, for fixed _b_ and _s_, the draft latency varies approximately piecewise linearly with the allocated SMs _r_. Intuitively, increasing _r_ reduces draft latency, but the marginal benefit is not uniform across the full allocation range due to changes in kernel occupancy and resource contention. We therefore approximate the draft latency _T_q_ using the piecewise model:

$$T_q(\star) = \begin{cases} (a_{q,1} - \gamma_{q,1} r) \cdot (\alpha_q b + \beta_q s + c_q), & 0 < r \le R_q, \\ (a_{q,2} - \gamma_{q,2} r) \cdot (\alpha_q b + \beta_q s + c_q), & R_q < r \le 1. \end{cases} \tag{11}$$

Here, _★_ denotes the input tuple (_b_,_s_,_r_), _R_q_ is the SM allocation threshold at which the slope changes, and _a_q_, _γ_{q,1}_, _γ_{q,2}_, _α_q_, _β_q_, and _c_q_ are fitted based on the profiling data. This model captures the piecewise-linear dependence of latency on SM allocation while maintaining a lightweight form for efficient online estimation.

We use this model because prior work [9, 10] has shown that latency often exhibits a piecewise-linear trend with respect to SM allocation. In particular, the latency curve typically has a knee point where the slope changes, reflecting the underlying GPU architecture and the model's resource demands. The model parameters can be efficiently fitted using standard regression techniques over the offline profiling data. We discuss the fitting accuracy in 6.3.1.

**4.4.2 Target Latency Profiling.** Unlike the draft model, the target model has a much larger parameter size, making its inference latency primarily dominated by computational load and memory access overhead. In Transformer-based models, the dominant operations are GEMMs [21], whose total floating-point operations scale with the product of batch size _b_ and token length _s_, i.e., _O_(_b_ · _s_ · _d_), where _d_ is the model dimension. Consequently, the target latency exhibits a near-linear dependence on _b_ · _s_.

However, the increase in latency is not strictly linear with respect to the speculative length. As batch size increases, the target model typically achieves better GPU utilization, which changes how latency grows with _s_. Moreover, under spatial partitioning, if the draft model is allocated with _r_ fraction of SMs, then the target model receives the remaining share of 1 − _r_, which also affects its latency. Similar to draft latency profiling, we observe that, for fixed _b_ and _s_, the target inference latency approximately follows a piecewise linear function with a 1 − _r_ fraction of SMs. We therefore model the target latency _T_p_ as

$$T_p(\star) = \begin{cases} (a_{p,1} - \gamma_{p,1}(1-r))\,((\alpha_p b + \lambda_p)s + c_p), & r \ge 1 - R_p, \\ (a_{p,2} - \gamma_{p,2}(1-r))\,((\alpha_p b + \lambda_p)s + c_p), & r < 1 - R_p. \end{cases} \tag{12}$$

where _r_ is the SMs allocated to the draft model, and _a_p_, _γ_{p,1}_, _γ_{p,2}_, _α_p_, _λ_p_, and _c_p_ are fitted from the profiling data. This model captures the piecewise-linear dependence of target latency on SM allocation while also accounting for the linear scaling with batch size and token length.

**4.4.3 Early-Exit Latency Profiling.** As discussed in § 4.2, the early-exit overhead consists of two parts: the latency of early-exit estimation and the latency of pruning the estimated rejected suffix' tokens. The checking stage converts hidden states into logits and determines the Top-_K_ candidates, while the pruning stage removes tokens rejected by early exit.

Under a fixed model configuration, the latency of both stages grows approximately linearly with the number of processed tokens. Under spatial partitioning, however, the two stages are constrained by different SM allocations: early-exit estimation runs on the target side and is therefore governed by the target-side share, 1 − _r_, whereas pruning operates on drafted tokens and is therefore governed by the draft-side share, _r_. Similar to the draft and target latency models, we represent both costs using a linear term in _b_ · _s_ together with a piecewise-linear factor that captures the effect of SM allocation. Therefore, we model the early-exit checking latency as

$$T_{ee}(\star) = \begin{cases} (a_{ee,1} - \gamma_{ee,1}(1-r)) \cdot (\alpha_{ee} b s + \beta_{ee}), & r \ge 1 - R_{ee}, \\ (a_{ee,2} - \gamma_{ee,2}(1-r)) \cdot (\alpha_{ee} b s + \beta_{ee}), & r < 1 - R_{ee}, \end{cases} \tag{13}$$

and the pruning latency as

$$T_{pr}(\star) = \begin{cases} (a_{pr,1} - \gamma_{pr,1} r) \cdot (\alpha_{pr} b s + \beta_{pr}), & 0 < r \le R_{pr}, \\ (a_{pr,2} - \gamma_{pr,2} r) \cdot (\alpha_{pr} b s + \beta_{pr}), & R_{pr} < r \le 1. \end{cases} \tag{14}$$

Here, _R_{ee}_ and _R_{pr}_ denote SM-allocation thresholds at which slope changes, and all coefficients are fitted from offline profiling data. These two models keep online estimation lightweight while capturing the dependence of early-exit overhead on both token volume and spatial resource allocation.

## 5 Implementation

We implement FASER on top of vLLM [40] v0.15.1 with 5k lines of Python. We leverage PyTorch, numpy, scipy.optimize, and CUDA Green Contexts via cuda-python across our core components: **Profiling & Adaptive Drafting:** FASER profiles draft–target pairs across SM allocations, batch sizes, and speculative lengths to build latency and acceptance models, which are refreshed every two hours in a separate process. Online, the runtime controller dynamically selects the speculative length _k_ and drafter SM allocation using a GP-LCB-based search to maximize predicted end-to-end gain.

**Table 2.** Model pairs and hardware used in the experiments.

| Draft Model | Target Model | Hardware(VRAM) | TP |
|---|---|---|---|
| Qwen3-0.6B | Qwen3-32B | 1×H100 (96GB) | TP=1 |
| Llama3.2-1B | Llama3.3-70B | 2×H100 (192GB) | TP=2 |

**Token-wise Early Exiting:** The early-exit estimator runs asynchronously on a dedicated torch.cuda.Stream. To minimize memory-bandwidth overhead, FASER avoids full Top-_K_ materialization; it merely checks if at least _k_ tokens exceed the drafted token's probability. Pruned tensors are subsequently padded back to their original shapes to maintain downstream sampling compatibility.

**Pipeline Overlapping:** Drafter and verifier executions overlap using separate CUDA streams. To prevent overhead from continuous context creation and destruction, FASER pre-allocates a Green Context pool for SM partitioning and selects configurations dynamically.

## 6 Evaluation

We evaluate the performance of FASER across different models and datasets, to demonstrate its effectiveness in reducing the latency and improving the throughput.

### 6.1 Methodology

**Testbed.** Our experiments run on a server with two NVIDIA H100 GPUs, each with 96 GB of memory, interconnected via PCIe 4.0. The server uses CUDA 13.1 and NVIDIA Driver 590.48.01, and is equipped with a 64-core AMD EPYC Milan CPU and 256 GB of host memory.

**Models and datasets.** We evaluate FASER on two model families, Qwen3 [49] and Llama3 [14], as summarized in Table 2. For the Llama3-70B pair, we deploy the model with tensor parallelism across two GPUs. Following DistServe [56], we use three datasets: ShareGPT [2], LongBench [5], and HumanEval [24]. The average input/output lengths are 755/200 for ShareGPT, 1738/90 for LongBench, and 171/98 for HumanEval.

**Baselines.** We compare FASER against three representative speculative decoding baselines: **SpecInfer** [34], **AdaSpec** [16], and **Smurfs** [42]; see § 2.3 for details. **Request generation.** We generate dynamic request streams and the request arrival pattern is derived from the Azure LLM invocation trace used by DynamoLLM [3, 37]. We run each configuration five times for reliability. Each run lasts 60 seconds, with an average arrival rate of 26 req/s.

### 6.2 End-to-End Performance

**6.2.1 Latency.** We first evaluate the latency of FASER against all baselines. As shown in Fig. 10, FASER consistently achieves the lowest latency across all models and datasets. For Qwen3, FASER reduces latency by up to 48% on LongBench. For Llama3, FASER achieves up to 42% latency reduction on LongBench. The latency improvement comes from shortening the per-token critical path. Specifically, FASER combines early exit with explicit overlap between draft generation and target verification, so each accepted token requires less target-side work while waiting less for the next verification result. This benefit is particularly pronounced on long-context workloads, where verification overhead is higher and long-tail tokens more easily accumulate on the critical path. The baselines are less effective because they leave key sources of per-token delay largely intact. SpecInfer incurs additional tree construction and tree verification overhead, while draft generation and target verification remain serialized. AdaSpec designs dynamic length tuning, but still follows a round-based speculate-then-verify workflow and therefore cannot hide draft latency behind target execution. Smurfs introduces pipeline overlap, but it does not directly shorten the target-side verification path that dominates token latency. In contrast, FASER reduces both verification work and cross-stage waiting on the critical path, leading to consistently lower latency across configurations.

**Figure 10.** Latency performance of FASER.

**6.2.2 Throughput.** Fig. 11 shows the throughput (output tokens per second) of FASER. FASER consistently achieves the highest throughput across all models and datasets. For Qwen3 and Llama3, FASER improves throughput by up to 1.53× and 1.49×, respectively. These throughput gains stem from FASER's ability to sustain productive concurrency under dynamic workloads. By finely overlapping generation with verification and reducing unnecessary verification work through early exit, FASER keeps the GPU more continuously occupied with useful work, rather than stalled at stage boundaries or wasted on unnecessary verification. As a result, FASER converts available GPU cycles into more completed output tokens over time. The baselines achieve lower throughput because their optimizations do not translate into equally effective capacity gains under concurrent serving. SpecInfer and Smurfs still leave verification as a major bottleneck, which limits how efficiently the system can retire tokens at high load. AdaSpec reduces some speculative inefficiency, but the lack of draft-target overlap constrains end-to-end concurrency. In contrast, FASER improves both stage overlap and verification efficiency, allowing it to sustain higher token throughput across a wide range of workloads.

**Figure 11.** Throughput performance of FASER.

**6.2.3 Runtime Behaviors.** We further analyze the runtime behaviors of FASER to understand how it achieves the latency reduction and throughput improvement.

**Early-Exit Tokens.** As shown in Fig. 12, token-wise early exiting prunes a fraction of low-quality draft tokens at different layers, which is a key contributor to the strong latency performance of FASER. For example, on HumanEval, Qwen3 early-exits 8.8% of draft tokens on average, with a maximum of 22.8%. For Llama3 on the same dataset, FASER early-exits 9.1% of draft tokens on average, with a maximum of 19.1%. The early-exit ratio also varies across datasets. On ShareGPT, for instance, the average early-exit ratio is 14.5% for Qwen3 and 12.4% for Llama3. Despite these lower pruning rates, FASER still achieves strong end-to-end performance through its joint optimization of early exit, dynamic drafting, and cross-stage overlap, which together reduce the critical-path overhead even when fewer tokens are pruned. Overall, these results show that the early-exit mechanism can effectively identify and remove low-quality draft tokens, thereby improving the efficiency of FASER.

**Figure 12.** Early exit tokens distribution of FASER.

**Distribution of batch size and token length.** Fig. 13 shows the distributions of batch size and speculative length across different datasets for the Qwen3 model pair. It can be observed that highly dynamic workloads lead to markedly different batch-size distributions across datasets. For example, when serving ShareGPT, over 40% of batches are larger than 128, while about 30% are smaller than 8. This high variability in batch size allows FASER to achieve higher performance than baselines. For speculative length, the early-exit and fine-grained overlap mechanisms enable FASER to select longer speculative lengths with little additional overhead, with values ranging from 5 to 8 for most datasets.

**Figure 13.** Batch size and speculative length distribution of FASER of different datasets with Qwen3 model pair.

(a) Various batch sizes

(b) Various speculative lengths

### 6.3 Detailed Analysis

**6.3.1 Accuracy of Offline Profiling.** Accurate latency profiling is critical to FASER, as it directly guides the selection of speculative length, and token-wise exit depth during inference. We evaluate the fitted latency models over batch sizes {4, 8, ..., 256}, token lengths {2, 4, 6, 8, 10}, and SM allocations {10%, 20%, ..., 100%}. For each configuration, we reserve 20% of the samples as a held-out set and report the mean absolute percentage error (MAPE) for both draft and target latency. Fig. 14 shows the MAPE results for different profiling models across the two model families and three datasets. We find that the MAPE stays below 18% for most cases, indicating that the profiling method remains accurate and robust across different configurations. The largest error arises for both Qwen3 and Llama3 in draft latency estimation, where the MAPE reaches 17.2% and 15.6%, respectively. This is because draft latency is more sensitive to batch size and token length, which can lead to higher variance in measurements and fitting. By contrast, target latency is more stable across configurations, resulting in lower MAPE values of 7.5% for Qwen3 and 6.1% for Llama3. Overall, the profiling error remains bounded and is sufficiently small to support the runtime decisions made by FASER.

**Figure 14.** Offline profiling accuracy of different profilers.

**6.3.2 Effectiveness of Each Component.** To quantify the contribution of each component in FASER, we conduct an ablation study using the Qwen3 model pair. We measure the performance of FASER by incrementally adding components to vanilla speculative decoding with a fixed speculative length of 4 (VSD). Specifically, VSD+AD augments VSD with _Adaptive Drafter_ (AD), while VSD+AD+EE further adds _Token-wise Early Exiter_ (EE). FASER incorporates all optimizations across both the draft and target stages. The results are shown in Fig. 15. We find that both AD and EE contribute substantially to the performance gains of FASER. AD reduces latency by up to 19% and improves throughput by up to 1.35×, while EE reduces latency by 26% and increases throughput by 1.22×. This difference suggests that EE plays a larger role in reducing latency, as it directly cuts the expensive target-side verification overhead. By contrast, AD contributes more to throughput improvement, since it improves draft-side efficiency and increases the effective benefit of speculation. When combined with _Pipeline Overlapper_, the three components reduce total latency by 61% and improve throughput by 1.60×, demonstrating the strong synergy of fine-grained overlapping.

**Figure 15.** Effectiveness of each component in FASER with Qwen3 model pair.

(a) Norm. Latency

(b) Norm. throughput

### 6.4 Generalization of FASER

To evaluate the generality of FASER, we extend it to three representative settings: self-speculative decoding (SSD) with Medusa [7] and EAGLE [25], and MoE-based models. These results demonstrate that FASER is not restricted to a specific SD framework or model architecture.

**6.4.1 Adaptation to SSD.** SSD is a variant of SD in which both draft and target are derived from the same backbone model. EAGLE performs self-drafting using intermediate-layer features, while Medusa uses auxiliary decoding heads to generate draft tokens and relies on the full model for verification. We adapt FASER to both frameworks by replacing the draft stage in FASER with their respective self-drafting mechanisms, while preserving others as FASER. We evaluate FASER on top of these SSD frameworks using Qwen3-32B on the ShareGPT dataset with one H100 GPU. We compare FASER against the original implementations of EAGLE and Medusa, as well as vanilla self-speculative decoding (VSSD) baselines with fixed speculative lengths.

For Medusa, FASER achieves up to 35% lower latency and 1.37× higher throughput than the original implementation, while VSSD-4 and VSSD-8 improve throughput by 1.32× and 1.16× and reduce latency by 6% and 1%, respectively. For EAGLE, FASER achieves up to 50% lower latency and 2.01× higher throughput than the original implementation, while VSSD-4 and VSSD-8 improve throughput by 1.47× and 1.89× and reduce latency by 28% and 48%, respectively. These gains arise because FASER improves the efficiency of self-drafting while reducing low-benefit speculative work during verification. As a result, FASER consistently outperforms both the original SSD implementations and the fixed-length VSSD baselines. The improvements observed for both EAGLE and Medusa suggest that the benefits of FASER generalize across SSD frameworks with different self-drafting mechanisms.

**Figure 16.** Adaption performance of FASER to self-speculative decoding.

(a) Norm. Latency

(b) Norm. throughput

**6.4.2 Adaptation to MoE models.** To evaluate the generalization of FASER to MoE models, we adapt FASER to a MoE pair based on the Qwen2 architecture, where the draft model is Qwen2-0.5B and the target model is Qwen2-57B-A14. We evaluate the latency and throughput performance of FASER against Smurfs using the ShareGPT dataset on 2 H100 GPU. The latency and throughput are normalized to the performance of Smurfs. As shown in Table 3, FASER achieves a 16% latency reduction and a 1.38× throughput improvement over Smurfs on this MoE model pair. These results demonstrate that FASER can effectively adapt to the unique characteristics of MoE models, such as their dynamic expert routing and variable computation patterns, while still delivering strong performance benefits. The improvements are consistent with those observed on dense models, indicating that the core principles of FASER generalize well to different model architectures.

**Table 3.** Performance of FASER on MoE models using ShareGPT with 2 H100 GPU device (TP=2).

| Model Pair | System | Latency | Throughput |
|---|---|---|---|
| Qwen2-0.5B/Qwen2-57B-A14B [50] | Smurfs | 1.0 | 1.0 |
| | FASER | 0.84 | 1.38 |

**Figure 17.** System overhead of FASER.

### 6.5 System Overhead

We evaluate the runtime overhead introduced by _Adaptive Drafter_ (AD) and _Token-wise Early Exiter_ (EE) in FASER. AD incurs overhead when selecting the speculative length, while EE adds cost to determine whether a draft token should exit early. We quantify this overhead as the fraction of total inference time spent in each component. Fig. 17 shows that the overhead remains small across all models and datasets. AD accounts for only 0.5%∼0.9% of total inference time, while EE accounts for 5.0%∼6.3%. EE is more expensive because it performs additional token-level checks during verification at each model layer, but its cost remains bounded. Overall, these results show that the control overhead of FASER is low. The added cost of AD and EE is modest relative to end-to-end execution and is outweighed by the latency and throughput gains of FASER.

## 7 Related Work

**Improving acceptance.** Recent work has extensively studied how to improve the acceptance ratio of speculative decoding [46, 52, 54, 57]. One line of work focuses on better candidate selection. SpecInfer [34], Minions [41], and SpecExec [39] construct and search token trees to select more promising speculative tokens, while BanditSpec [15] adaptively chooses draft models or speculation lengths to increase accepted tokens. Another line of work improves acceptance by augmenting the target model itself, as in Medusa [7] and Amphista [27], which attach predictive heads to generate speculative tokens. In contrast, FASER does not optimize acceptance alone; instead, it jointly considers acceptance behavior and verification latency under dynamic serving conditions.

**Early-exit-based and self-speculative decoding.** A related line of work applies early exiting to reduce verification overhead in speculative decoding. In self-speculative decoding, methods such as LayerSkip [12], Kangaroo [28], and related variants [4, 29, 45, 53, 54] reuse early layers of the target model as an internal draft model and use later layers for verification, thereby avoiding a separate drafter. Beyond self-speculation, HiSpec [18] introduces trained early-exit models as intermediate verifiers to discard low-quality tokens before full verification. SpecEE [48] further accelerates speculative early exiting with lightweight predictors and system-level scheduling, and is orthogonal to FASER. In contrast, FASER performs dynamic system-level token-wise early exiting during verification under the current serving condition, without requiring model-specific early-exit structures or specialized early-exit training.

**Pipeline overlapping.** Recent research [6, 30, 33, 36, 42, 51] increasingly overlaps drafting and verification to reduce mutual waiting. PipeInfer [6] uses asynchronous pipelining, but is mainly designed for single-request distributed inference. PEARL [30] overlaps the two stages through parallel verification and drafting. Smurfs [42] pipelines SSM speculation and LLM verification across batches, but mainly hides SSM-side latency and does not explicitly partition GPU resources between the draft and target models. PipeSpec [33] and SpecPipe [51] extend this direction to hierarchical or pipeline-parallel settings. SpecBranch [36] further reduces serialized dependence between drafting and verification through branch parallelism. Overall, these works show the benefit of draft-target overlap, but they largely focus on coarse-grained pipelining and do not consider dynamic system conditions or fine-grained pipeline overlapping, which is the focus of FASER.

## 8 Conclusion

This paper introduces FASER, a system that replaces rigid, coarse-grained speculative decoding with fine-grained management to handle dynamic LLM workloads. By combining request-level adaptive drafting, early exiting of rejected tokens, and hardware-aware stage overlapping via spatial multiplexing, FASER effectively eliminates serialized bottlenecks and computational waste.

## 9 Acknowledgments

The authors thank the members of the HyScale lab at NTU Singapore for their constructive discussions and feedback on this work. This project is supported by the Ministry of Education, Singapore, under its Academic Research Funds Tier 1 RG110/25.

## References

- [1] 2025. Green Contexts. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html#green-contexts

- [2] Anon8231489123. 2024. ShareGPT dataset. https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered

- [3] Azure. 2024. Azure LLM inference trace 2024. https://github.com/Azure/AzurePublicDataset

- [4] Sangmin Bae, Jongwoo Ko, Hwanjun Song, and Se-Young Yun. 2023. Fast and robust early-exiting framework for autoregressive language models with synchronized parallel decoding. _arXiv preprint arXiv:2310.05424_ (2023).

- [5] Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu, Jiankai Tang, Zhidian Huang, Zhengxiao Du, Xiao Liu, Aohan Zeng, Lei Hou, et al. 2023. Longbench: A bilingual, multitask benchmark for long context understanding. _arXiv preprint arXiv:2308.14508_ (2023).

- [6] Branden Butler, Sixing Yu, Arya Mazaheri, and Ali Jannesari. 2024. Pipeinfer: Accelerating llm inference using asynchronous pipelined speculation. In _SC24: International Conference for High Performance Computing, Networking, Storage and Analysis_. IEEE, 1–19.

- [7] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple llm inference acceleration framework with multiple decoding heads. _arXiv preprint arXiv:2401.10774_ (2024).

- [8] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ (2023).

- [9] Wenyan Chen, Chengzhi Lu, Huanle Xu, Kejiang Ye, and Chengzhong Xu. 2025. Multiplexing Dynamic Deep Learning Workloads with SLO-awareness in GPU Clusters. In _Proceedings of EuroSys_.

- [10] Seungbeom Choi, Sunho Lee, Yeonjae Kim, Jongse Park, Youngjin Kwon, and Jaehyuk Huh. 2022. Serving heterogeneous machine learning models on Multi-GPU servers with Spatio-Temporal sharing. In _Proceedings of ATC_.

- [11] Dennis D Cox and Susan John. 1992. A statistical method for global optimization. In _[Proceedings] 1992 IEEE international conference on systems, man, and cybernetics_. IEEE, 1241–1246.

- [12] Mostafa Elhoushi, Akshat Shrivastava, Diana Liskovich, Basil Hosmer, Bram Wasti, Liangzhen Lai, Anas Mahmoud, Bilge Acun, Saurabh Agarwal, Ahmed Roman, et al. 2024. LayerSkip: Enabling early exit inference and self-speculative decoding. _arXiv preprint arXiv:2404.16710_ (2024).

- [13] Siqi Fan, Xin Jiang, Xiang Li, Xuying Meng, Peng Han, Shuo Shang, Aixin Sun, Yequan Wang, and Zhongyuan Wang. 2024. Not all layers of llms are necessary during inference. _arXiv preprint arXiv:2403.02181_ (2024).

- [14] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. 2024. The llama 3 herd of models. _arXiv preprint arXiv:2407.21783_ (2024).

- [15] Yunlong Hou, Fengzhuo Zhang, Cunxiao Du, Xuan Zhang, Jiachun Pan, Tianyu Pang, Chao Du, Vincent YF Tan, and Zhuoran Yang. 2025. BanditSpec: Adaptive Speculative Decoding via Bandit Algorithms. _arXiv preprint arXiv:2505.15141_ (2025).

- [16] Kaiyu Huang, Hao Wu, Zhubo Shi, Han Zou, Minchen Yu, and Qingjiang Shi. 2025. AdaSpec: Adaptive Speculative Decoding for Fast, SLO-Aware Large Language Model Serving. In _Proceedings of SoCC_.

- [17] Kaiyu Huang, Hao Wu, Zhubo Shi, Han Zou, Minchen Yu, and Qingjiang Shi. 2025. Specserve: Efficient and slo-aware large language model serving with adaptive speculative decoding. _arXiv preprint arXiv:2503.05096_ (2025).

- [18] Avinash Kumar, Sujay Sanghavi, and Poulami Das. 2025. HiSpec: Hierarchical Speculative Decoding for LLMs. _arXiv preprint arXiv:2510.01336_ (2025).

- [19] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. In _Proceedings of SOSP_.

- [20] Ruiqi Lai, Hongrui Liu, Chengzhi Lu, Zonghao Liu, Siyu Cao, Siyang Shao, Yixin Zhang, Luo Mai, and Dmitrii Ustiugov. 2025. TokenScale: Timely and Accurate Autoscaling for Disaggregated LLM Serving with Token Velocity. _arXiv preprint arXiv:2512.03416_ (2025).

- [21] Seonho Lee, Amar Phanishayee, and Divya Mahajan. 2025. Forecasting GPU Performance for Deep Learning Training and Inference. In _Proceedings of ASPLOS_.

- [22] Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In _Proceedings of ICML_.

- [23] Rui Li, Zhaoning Zhang, Libo Zhang, Huaimin Wang, Xiang Fu, and Zhiquan Lai. 2025. Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving. _arXiv preprint arXiv:2512.22420_ (2025).

- [24] X Li, DG Wang, S Wang, S Wang, Y Wang, Y Wang, Y Wang, Y Wang, Z Wang, Z Wang, et al. 2022. Evaluating large language models trained on code. In _Proceedings of EMNLP_.

- [25] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. In _Proceedings of ICML_.

- [26] Zikun Li, Zhuofu Chen, Remi Delacourt, Gabriele Oliaro, Zeyu Wang, Qinghan Chen, Shuhuai Lin, April Yang, Zhihao Zhang, Zhuoming Chen, et al. 2025. AdaServe: Accelerating Multi-SLO LLM Serving with SLO-Customized Speculative Decoding. _arXiv preprint arXiv:2501.12162_ (2025).

- [27] Zeping Li, Xinlong Yang, Ziheng Gao, Ji Liu, Zhuang Liu, Dong Li, Jinzhang Peng, Lu Tian, and Emad Barsoum. 2024. Amphista: Accelerate LLM Inference with Bi-directional Multiple Drafting Heads in a Non-autoregressive Style. _arXiv preprint arXiv:2406.13170_.

- [28] Fangcheng Liu, Yehui Tang, Zhenhua Liu, Yunsheng Ni, Duyu Tang, Kai Han, and Yunhe Wang. 2024. Kangaroo: Lossless self-speculative decoding for accelerating llms via double early exiting. _Advances in Neural Information Processing Systems_ 37 (2024), 11946–11965.

- [29] Jiahao Liu, Qifan Wang, Jingang Wang, and Xunliang Cai. 2024. Speculative decoding via early-exiting for faster llm inference with thompson sampling control mechanism. In _Findings of the Association for Computational Linguistics: ACL 2024_. 3027–3043.

- [30] Tianyu Liu, Yun Li, Qitan Lv, Kai Liu, Jianchen Zhu, Winston Hu, and Xiao Sun. 2025. PEARL: Parallel Speculative Decoding with Adaptive Draft Length. In _The Thirteenth International Conference on Learning Representations_.

- [31] Xiaoxuan Liu, Cade Daniel, Langxiang Hu, Woosuk Kwon, Zhuohan Li, Xiangxi Mo, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. 2024. Optimizing Speculative Decoding for Serving Large Language Models Using Goodput. _arXiv preprint arXiv:2406.14066_.

- [32] Shaoqiang Lu, Yangbo Wei, Junhong Qian, Dongge Qin, Shiji Gao, Yizhi Ding, Qifan Wang, Chen Wu, Xiao Shi, and Lei He. 2026. DFVG: A Heterogeneous Architecture for Speculative Decoding with Draft-on-FPGA and Verify-on-GPU. In _Proceedings of ASPLOS_.

- [33] Bradley McDanel, Sai Qian Zhang, Yunhai Hu, and Zining Liu. 2025. Pipespec: Breaking stage dependencies in hierarchical LLM decoding. In _Findings of the Association for Computational Linguistics: ACL 2025_. 12909–12920.

- [34] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. 2024. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of ASPLOS_.

- [35] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient generative llm inference using phase splitting. In _2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_. IEEE, 118–132.

- [36] Yuhao Shen, Junyi Shen, Quan Kong, Tianyu Liu, Yao Lu, and Cong Wang. 2026. SpecBranch: Speculative Decoding via Hybrid Drafting and Rollback-Aware Branch Parallelism. In _The Fourteenth International Conference on Learning Representations_.

- [37] Jovan Stojkovic, Chaojie Zhang, Íñigo Goiri, Josep Torrellas, and Esha Choukse. 2025. Dynamollm: Designing llm inference clusters for performance and energy efficiency. In _Proceedings of HPCA_. IEEE.

- [38] Ziteng Sun, Ananda Theertha Suresh, Jae Hun Ro, Ahmad Beirami, Himanshu Jain, and Felix Yu. 2024. Spectr: Fast speculative decoding via optimal transport. _Proceedings of NIPS_ 36 (2024).

- [39] Ruslan Svirschevski, Avner May, Zhuoming Chen, Beidi Chen, Zhihao Jia, and Max Ryabinin. 2024. SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices. _arXiv preprint arXiv:2406.02532_ (2024).

- [40] vLLM Team. 2023. vLLM: Easy, fast, and cheap LLM serving for everyone. https://github.com/vllm-project/vllm

- [41] Siqi Wang, Hailong Yang, Xuezhu Wang, Tongxuan Liu, Pengbo Wang, Xuning Liang, Kejie Ma, Tianyu Feng, Xin You, Yongjun Bao, et al. 2024. Minions: Accelerating Large Language Model Inference with Adaptive and Collective Speculative Decoding. _arXiv preprint arXiv:2402.15678_ (2024).

- [42] Siqi Wang, Hailong Yang, Xuezhu Wang, Tongxuan Liu, Pengbo Wang, Yufan Xu, Xuning Liang, Kejie Ma, Tianyu Feng, Xin You, et al. 2025. Towards Efficient LLM Inference via Collective and Adaptive Speculative Decoding. In _Proceedings of SC_.

- [43] Yuxin Wang, Yuhan Chen, Zeyu Li, Xueze Kang, Yuchu Fang, Yeju Zhou, Yang Zheng, Zhenheng Tang, Xin He, Rui Guo, et al. 2025. Burstgpt: A real-world workload dataset to optimize llm serving systems. In _Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 2_. 5831–5841.

- [44] Zhaoxuan Wu, Zijian Zhou, Arun Verma, Alok Prakash, Daniela Rus, and Bryan Kian Hsiang Low. 2025. TETRIS: Optimal draft token selection for batch speculative decoding. In _Proceedings of ACL_.

- [45] Heming Xia, Yongqi Li, Jun Zhang, Cunxiao Du, and Wenjie Li. 2024. Swift: On-the-fly self-speculative decoding for llm inference acceleration. _arXiv preprint arXiv:2410.06916_ (2024).

- [46] Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. 2024. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. _arXiv preprint arXiv:2401.07851_ (2024).

- [47] Zilin Xiao, Hongming Zhang, Tao Ge, Siru Ouyang, Vicente Ordonez, and Dong Yu. 2024. ParallelSpec: Parallel Drafter for Efficient Speculative Decoding. _arXiv preprint arXiv:2410.05589_ (2024).

- [48] Jiaming Xu, Jiayi Pan, Yongkang Zhou, Siming Chen, Jinhao Li, Yaoxiu Lian, Junyi Wu, and Guohao Dai. 2025. Specee: Accelerating large language model inference with speculative early exiting. In _Proceedings of ISCA_.

- [49] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. 2025. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_ (2025).

- [50] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, Guanting Dong, Haoran Wei, Huan Lin, Jialong Tang, Jialin Wang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Ma, Jianxin Yang, Jin Xu, Jingren Zhou, Jinze Bai, Jinzheng He, Junyang Lin, Kai Dang, Keming Lu, Keqin Chen, Kexin Yang, Mei Li, Mingfeng Xue, Na Ni, Pei Zhang, Peng Wang, Ru Peng, Rui Men, Ruize Gao, Runji Lin, Shijie Wang, Shuai Bai, Sinan Tan, Tianhang Zhu, Tianhao Li, Tianyu Liu, Wenbin Ge, Xiaodong Deng, Xiaohuan Zhou, Xingzhang Ren, Xinyu Zhang, Xipin Wei, Xuancheng Ren, Xuejing Liu, Yang Fan, Yang Yao, Yichang Zhang, Yu Wan, Yunfei Chu, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, Zhifang Guo, and Zhihao Fan. 2024. Qwen2 Technical Report. arXiv:2407.10671 [cs.CL] https://arxiv.org/abs/2407.10671

- [51] Haofei Yin, Mengbai Xiao, Tinghong Li, Xiao Zhang, Dongxiao Yu, and Guanghui Zhang. 2025. SpecPipe: Accelerating Pipeline Parallelism-based LLM Inference with Speculative Decoding. _arXiv preprint arXiv:2504.04104_ (2025).

- [52] Chen Zhang, Zhuorui Liu, and Dawei Song. 2024. Beyond the Speculative Game: A Survey of Speculative Execution in Large Language Models. _arXiv preprint arXiv:2404.14897_ (2024).

- [53] Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. 2024. Draft& verify: Lossless large language model acceleration via self-speculative decoding. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_. 11263–11282.

- [54] Ziyin Zhang, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Rui Wang, and Zhaopeng Tu. 2024. Draft Model Knows When to Stop: A Self-Verification Length Policy for Speculative Decoding. _arXiv preprint arXiv:2411.18462_ (2024).

- [55] Ziyin Zhang, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Rui Wang, and Zhaopeng Tu. 2025. Draft Model Knows When to Stop: Self-Verification Speculative Decoding for Long-Form Generation. In _Proceedings of EMNLP_.

- [56] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. 2024. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _Proceedings of OSDI_.

- [57] Matthieu Zimmer, Milan Gritta, Gerasimos Lampouras, Haitham Bou Ammar, and Jun Wang. 2024. Mixture of Attentions For Speculative Decoding. _arXiv preprint arXiv:2410.03804_ (2024).
