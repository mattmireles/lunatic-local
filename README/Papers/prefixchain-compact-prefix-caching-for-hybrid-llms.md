# PrefixChain: Compact Prefix Caching for Hybrid LLMs

> **Paper metadata**
>
> - **Authors:** Genglin Wang, Wangsong Yin, Liekang Zeng, Yeerzhati Abudunuer, Haoxuan Xu, Zhenyu Yan, Guoliang Xing
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-30
> - **Identifier:** arXiv:2611.40264v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.40264v1)
> - **Ingest source:** `README/Papers/pdfs/prefixchain-compact-prefix-caching-for-hybrid-llms.pdf` ([PDF](https://arxiv.org/pdf/2611.40264))
> - **Source SHA-256:** `9d6198b2280c79c7d3471399d6157d1e6e2e2cad51fe5c238b2db45d16268dd2`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Kimi K3: Open Frontier Intelligence](./kimi-k3-open-frontier-intelligence.md) — Relate sparse recurrent checkpoints to the available attention boundaries.
- **Papers:** [Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill](./revisiting-execution-and-persistence-granularity-for-hybrid-llm-prefill.md) — cites this paper (arXiv:2611.40264)

---

# PrefixChain: Compact Prefix Caching for Hybrid LLMs

Genglin Wang<sup>1</sup> Wangsong Yin<sup>2</sup> Liekang Zeng<sup>1</sup> Yeerzhati Abudunuer<sup>1</sup> Haoxuan Xu<sup>3</sup> Zhenyu Yan<sup>1</sup> Guoliang Xing<sup>1</sup>

_1The Chinese University of Hong Kong 2Peking University_

_3The Hong Kong University of Science and Technology_

## Abstract

Hybrid LLMs combine linear attention with full attention to bound memory growth during long-context inference. Each linear-attention layer summarizes token history in a fixed-size recurrent state instead of a growing KV cache. However, this design creates a severe capacity bottleneck for prefix caching. Because recurrent states are overwritten in place, rolling back to prefixes requires saving bulky state checkpoints repeatedly. We introduce PrefixChain, a compact prefix caching system for hybrid LLMs. Our key insight is that recurrent states evolve across tokens with strong inter-state redundancy, as each linear-attention step decays the prior state before applying an incremental update. Inspired by inter-frame video coding, PrefixChain organizes checkpoints into closed-loop chains of anchor I-states and low-rank residual P-states, allocating per-head ranks via offline readout-error profiling. To serve chains efficiently online, PrefixChain pipelines layer-grouped encoding asynchronously off the forward path, reconstructs multi-step chains in a single fused GPU kernel, and coordinates dependency-aware eviction with the KV cache. Across three hybrid LLMs and four workloads, PrefixChain shrinks checkpoints by 31.3× to 55.7× with negligible quality loss and reduces mean TTFT by up to 5.03× over state-of-the-art serving systems, such as SGLang, vLLM, and Marconi, while incurring low online encoding overhead.

## 1 Introduction

Large language models (LLMs) increasingly power multi-turn dialogue, long-document analysis, and autonomous agents [8, 30]. During inference, full-attention layers store past keys and values in a _key-value (KV) cache_. When requests share a prompt prefix, serving engines widely adopt _prefix caching_ as a standard acceleration technique, reusing cached entries to bypass redundant prefill [19, 68]. Because each token’s KV entry depends only on preceding tokens, the cache for any shorter prefix can be retrieved directly by slicing along the sequence dimension.

However, KV caches grow linearly with sequence length and quickly dominate GPU memory during long-context serving [21,34]. To bound this memory growth, recent frontier models adopt _hybrid LLM architectures_, such as Qwen3.8 [37], Kimi Linear [65], and Kimi K3 [29]. These models interleave a small number of full-attention layers with a majority of linear-attention layers. Unlike full attention, linear attention drops nonlinear softmax normalization to fold historical key-value associations into a fixed-size matrix _recurrent state_ [51,55–57]. At every token, each layer updates this state in place, by decaying the prior state and accumulating the new token’s contribution. This keeps both per-token compute and active state memory _O_(1) regardless of context length.

Unfortunately, this memory-saving design creates a severe bottleneck for prefix caching. Because recurrent states update their information in place, a sequence’s final state cannot be retrieved to recover an earlier prefix (Figure 1). Therefore, enabling prefix caching requires repeatedly saving full recurrent-state _checkpoints_ across all linear-attention layers [32, 39, 43]. Meanwhile, modern workloads exhibit highly dynamic prefix hit patterns that require flexible recovery positions. For example, tree-search agents branch from arbitrary intermediate steps [61], and coding agents routinely edit or mask earlier tool outputs [20, 54]. Avoiding recomputation in these workloads requires retaining many checkpoints rather than only the latest state. However, each state is huge, occupying roughly 75 MiB in Qwen3.8-27B and 222 MiB in Kimi K3, which equals thousands of full-attention KV tokens.

To cover dynamic rollback positions, a straightforward and naive approach is periodic checkpointing, which saves a full state at fixed token intervals to improve prefix hit rate. However, dense checkpoints quickly fill the memory headroom left by KV caches. To ease this pressure, production engines such as SGLang [39] save full checkpoints at request endpoints and radix-tree branch nodes under LRU eviction, while Marconi [32] further refines admission and eviction based on estimated compute savings. Even so, these systems share the same fundamental limitation. As contexts lengthen, growing KV caches consume most of the shared GPU memory and compete directly with recurrent states for space. Because each uncompressed checkpoint equals thousands of KV tokens, only a small number can fit under high concurrency, so many are evicted before reuse. As a result, even Marconi still recomputes nearly half of reusable tokens on SWE-agent (§3.1). Cache policies cannot overcome this limitation alone.

Our key insight is that recurrent states along a token sequence evolve much like video frames and exhibit strong inter-state redundancy. By mathematical construction, modern linear-attention mechanisms such as GDN [55] and KDA [65] follow a _decay-then-update_ rule that scales down the prior state before adding a rank-one token update. Consequently, consecutive checkpoints retain largely the same historical context, leaving only a compact, low-rank residual between adjacent states. This residual is far more compressible than a standalone state and closely mirrors inter-frame coding in video codecs [41, 48]. This redundancy allows for extreme checkpoint compression, enabling limited GPU memory to accommodate far more recurrent states and fundamentally overcoming the memory capacity wall.

In this paper, we present PrefixChain, a compact prefix-caching system for hybrid LLMs. Borrowing I-frames and P-frames from video coding, PrefixChain organizes checkpoints into compressed prefix chains of self-contained _I-states_ and predictive _P-states_. Each P-state encodes a quantized low-rank residual in a closed loop against the reconstructed predecessor, preventing errors from accumulating along the chain. Moreover, PrefixChain profiles head sensitivity offline to allocate heterogeneous per-head ranks under a tight memory budget. To serve these chains with low overhead, PrefixChain co-designs its GPU runtime across two online paths. On the _checkpoint build path_, PrefixChain groups adjacent linear-attention layers and batches equal-rank heads across layers to avoid shape fragmentation and launch overhead. Meanwhile, an asynchronous pipeline overlaps background encoding on a separate stream with subsequent model layers. On the _prefix hit path_, a single fused GPU kernel traverses the chain backward and accumulates the target state in on-chip registers, eliminating intermediate memory traffic. To manage chained records on SGLang’s radix tree [68], PrefixChain uses dependency-aware reference counting to safely reclaim cold states without breaking active branches.

We implement PrefixChain atop SGLang [68] and evaluate it across three hybrid LLMs on four multi-turn and agentic workloads. Experimental results show that PrefixChain compresses full checkpoints by 31.3× to 55.7× while matching BF16 accuracy up to 32K context length. Under identical GPU memory budgets, PrefixChain retains up to 12.1× more recovery positions than Marconi and reduces mean TTFT by up to 5.03× over the strongest baseline, with low encoding overhead and minor TPOT impact. In summary, this paper makes three contributions.

- We identify the prefix-caching capacity bottleneck in hybrid LLMs and propose closed-loop I/P-state chains with readout-guided per-head rank allocation.
- We build a GPU serving runtime featuring layer-grouped asynchronous encoding, single-kernel fused chain reconstruction, and dependency-aware checkpoint eviction.
- We evaluate PrefixChain across three hybrid LLMs and four workloads, achieving up to 55.7× checkpoint compression and up to 5.03× lower TTFT with BF16-comparable quality.

Figure 1: KV cache and recurrent state for prefix caching. (a) Token-indexed KV cache allows prefix reuse by slicing. (b) The recurrent state is overwritten in place.

## 2 Background

### 2.1 LLM Serving and Prefix Caching

**LLM Serving and KV Cache.** Decoder-only LLMs serve requests in two phases: _prefill_ processes the prompt and produces the first output token, while _decode_ generates subsequent tokens one at a time. Full-attention layers project tokens into queries (_Q_), keys (_K_), and values (_V_) under a causal mask [42], so each token’s keys and values depend only on its prefix. The KV cache stores these representations during prefill and reuses them during decode [62]. Serving engines use continuous batching to process concurrent requests [1, 19, 63]. Time to first token (TTFT) measures the delay from request submission to the first returned token, including queueing and prefill. Time per output token (TPOT) measures the average interval between subsequent output tokens [69].

**Prefix Caching.** With a token-indexed KV cache, requests sharing a prompt prefix can reuse cached entries to accelerate prefill [10,19,68]. Figure 1(a) illustrates prefix caching, where a subsequent request matching _x_0:6 directly slices and reuses the corresponding KV entries. For example, SGLang’s RadixAttention organizes cached prefixes in a radix tree [68], where a shared path represents common tokens and branches represent different continuations. The engine pins entries used by active requests and evicts eligible leaf entries in least-recently-used (LRU) order.

### 2.2 Recurrent States in Hybrid LLMs

**Hybrid LLMs.** Because full-attention KV caches grow linearly with sequence length, long contexts create substantial memory pressure [21]. Linear attention replaces the KV cache with a fixed-size recurrent state updated at each token [16, 38, 55–57, 65]. However, a fixed-size state can limit accurate recall of historical details [44]. To balance memory efficiency and quality, _hybrid LLMs_ interleave linear-attention layers with fewer full-attention layers. As shown in Figure 2(a), Qwen3.8-27B [37] repeats three GatedDeltaNet (GDN) blocks per full-attention block. Other frontier models, including Kimi K3 [29] and MiniMax-M1-80k [28], adopt similar hybrid designs and demonstrate strong performance on complex agentic and coding tasks.

Figure 2: A hybrid LLM architecture, using Qwen3.8-27B as an example: (a) the layer stack and a GDN decoder block; (b) GDN dataflow. Q/K L2 Norm, Q/K head sharing, intermediate reshaping, and the final RMSNorm are omitted for clarity.

**Recurrent States.** Popular examples include Gated DeltaNet (GDN), used in Qwen3.8, and Kimi Delta Attention (KDA), used in Kimi Linear and Kimi K3 [29]. Unless otherwise stated, we use GDN as the running example throughout this paper. Figure 2(b) illustrates the dataflow of a GDN module. For one GDN head, let _S_t ∈ R<sup>_d_k×_d_v</sup> denote the state after token _t_, where _d_k and _d_v are the key and value dimensions. With query _q_t, key _k_t, value _v_t, scalar decay gate _α_t, and update gate _β_t, the state is updated as follows [55]:

$$
\begin{aligned}
\text{Decay: } & \bar{S}_t = \alpha_t S_{t-1}, \\
\text{Update: } & S_t = \bar{S}_t + \beta_t k_t \left(v_t - \bar{S}_t^\top k_t\right)^\top,
\end{aligned}
\tag{1}
$$

Each token step consists of _Decay_ and _Update_. First, the decay step scales the previous state _S_<sub>_t_−1</sub> by _α_t to obtain _S̄_t. _α_t is a scalar decay factor, controlling how much preceding information is retained. Second, the update step adds a rank-one correction _β_t k_t_ (_v_t_ − _S̄_t^⊤ k_t_)^⊤ based on the value prediction error _v_t_ − _S̄_t^⊤ k_t. This correction adjusts the state’s key-value association using the current token at _t_. Finally, query _q_t reads out the updated state via _y_t_ = _S_t^⊤ q_t. These steps are applied as each token is processed during prefill and decode.

Other linear-attention variants use different decay and update rules. Gated Linear Attention (GLA) applies dimension-wise decay and adds a key-value outer product [56], while KDA combines dimension-wise decay with a delta-rule correction [65]. More generally, all these variants share a _decay-then-update_ structure:

$$
\begin{aligned}
\text{Decay: } & \bar{S}_t = D_t \odot S_{t-1}, \\
\text{Update: } & S_t = \bar{S}_t + k_t u_t^\top.
\end{aligned}
$$

Here _D_t is a scalar decay in GDN or a key-dimension-wise decay in GLA and KDA (broadcast across the value dimension). ⊙ denotes element-wise multiplication. The update vector is _u_t = v_t for GLA and _u_t = β_t_ (_v_t_ − _S̄_t^⊤ k_t_) for GDN and KDA. In all cases, _k_t u_t^⊤_ forms a rank-one update.

Beyond the recurrent state, GDN applies width-_w_ short causal convolutions to projected queries, keys, and values for local context [55] (Figure 2(b)). Each convolution needs the preceding _w_ − 1 projected input rows to process the next token. This history is additional data needed to resume inference. In Qwen3.8-27B (_w_ = 4), state recovery requires the preceding three tokens’ projected QKV inputs.

**Prefix Caching for Hybrid LLMs.** Prefix caching in hybrid LLMs must coordinate token-indexed KV caches for full-attention layers with recurrent states and convolution histories for linear-attention layers. Because recurrent states are overwritten in place (Figure 1(b)), keeping only the final state cannot recover earlier prefixes. Engines such as SGLang and vLLM therefore save _checkpoints_ snapshotting all linear-attention states and convolution histories at selected positions [39, 43], resuming from the nearest checkpoint on a prefix match and recomputing tokens from there onward.

## 3 Motivation

### 3.1 Prefix Caching in Hybrid LLMs

**Problem 1: Dynamic Prefix Hit Patterns.** Useful prefix hit positions vary dynamically across LLM workloads, as illustrated in Figure 3. Multi-turn conversations reuse the previous turn’s endpoint (Figure 3(a)), while shared-document Q&A repeatedly hits the document boundary across queries (Figure 3(b)). Agentic workloads introduce far more complex branching and history revision. Tree-structured search [14, 18, 45,61] explores alternative action sequences and revisits earlier nodes, creating active hit positions across multiple branches (Figure 3(c)). Meanwhile, coding and tool-use agents like SWE-agent and LangChain edit or mask older tool outputs to bound context length [20, 54]. In Figure 3(d), the reusable prefix ends before the first modified token, even if later actions remain unchanged.

Figure 3: Dynamic prefix hit patterns in different LLM workloads, including multi-branch exploration in Tree-of-Thoughts [61] and history revision in SWE-agent [54].

While KV caches support arbitrary rollback positions, keeping only the latest recurrent checkpoint leaves intermediate points uncovered. Across 256 SWE-agent trajectories, each task accumulates 49 distinct recovery positions on average (up to 109), and concurrent serving multiplies this footprint across sessions, requiring many checkpoints to avoid recomputation.

**Problem 2: Huge Recurrent States.** Prefix caching for hybrid LLMs places high demands on GPU memory, because each checkpoint carries a huge recurrent state. For example, one checkpoint occupies approximately 75 MiB for Qwen3.8-27B [37] and 222 MiB for Kimi K3 [29], using BF16 recurrent states and convolution histories. These sizes equal the BF16 KV cache for approximately 1.2K and 8.2K tokens, respectively. Convolution histories occupy a small fraction of each checkpoint, so recurrent states dominate checkpoint storage.

**Problem 3: High Recomputation Under Memory Pressure.** If a matched prefix lacks a nearby checkpoint, the serving engine must recompute all uncovered prefix tokens. This increases the TTFT. Existing systems mitigate memory pressure through cache management. SGLang evicts checkpoints and KV pages under recency [39], while Marconi applies selective admission and FLOP-aware eviction to prioritize high-value checkpoints [32]. These policies improve cache utilization, but only a fraction of useful recovery positions can fit in memory because each checkpoint is still large in size.

Figure 4 evaluates periodic BF16 checkpointing, SGLang, and Marconi on SWE-agent traces from SWE-bench Verified [5]. Naive periodic BF16 checkpointing is impractical because bulky checkpoints trigger rapid eviction, forcing 95.4% token recomputation even at the largest cache budget, so we exclude it from end-to-end serving baselines. Selective policies still leave heavy recomputation. At the same budget, Marconi, the strongest baseline, still recomputes 49.6% of reusable tokens, with P99 recomputation reaching 51.6K tokens. The root cause is capacity contention. Because long-context KV caches consume most of the shared memory, Marconi retains an average of only 86 checkpoints across all 128 active sessions in steady state, forcing most requests to lose their latest recovery position and fall back to earlier ones. Thus, cache policies alone cannot overcome this capacity bottleneck without compact checkpoint representations.

Figure 4: Prefix caching for Qwen3.8-27B on SWE-agent (up to 128 active sessions, BF16 states). (a) Fraction of reusable tokens recomputed. (b) Per-request P99 recomputed tokens.

### 3.2 Compressibility of Inter-State Residual

The problems above call for compact checkpoints. We identify three key opportunities: (1) inter-state residual compressibility, (2) heterogeneous head sensitivity, and (3) asynchronous compression off the inference critical path.

**Observation 1: Inter-State Residual Compressibility.** A naive way to shrink checkpoints is to compress each recurrent state _S_t independently. For example, uniform INT8 quantization reduces state size by only 2×, while higher compression on standalone states discards important history and degrades accuracy. However, successive recurrent states share strong temporal redundancy arising from decay and incremental updates. Recall GDN’s decay-then-update rule in Equation 1. Simplifying its rank-one update by Δ_t, we have

$$
S_t = \alpha_t S_{t-1} + \Delta_t.
$$

Here, Δ_t depends on the decayed preceding state and corrects its key-value associations. This rule describes adjacent tokens, but two checkpoints may be separated by multiple tokens, e.g., 256 tokens at positions _s_ and _t_ = _s_ + 256. Across this interval, the state at _s_ is repeatedly decayed, and each update Δ_i is also decayed by subsequent steps. Writing _γ_a,b_ = ∏<sub>_j = a + 1</sub><sup>_b</sup> _α_j for the accumulated decay, expanding these updates gives

$$
S_t = \gamma_{s,t} S_s + \underbrace{\sum_{i=s+1}^{t} \gamma_{i,t}\Delta_i}_{R_{s,t}}.
\tag{2}
$$

Video codecs such as H.264/265 exploit inter-frame similarity by encoding residuals relative to motion-compensated reference frames [41, 48]. Equation 2 reveals a similar opportunity for residual coding in recurrent states. Given an earlier checkpoint _S_s, instead of compressing _S_t from scratch, we can factor out the decayed reference _γ_s,t S_s and compress only the residual _R_s,t = S_t − γ_s,t S_s, which isolates the incremental updates accumulated over (_s, t_]. The residual is therefore far more compressible than the full state _S_t.

Figure 5 validates this opportunity on NarrativeQA [17]. As shown in Figure 5(a), residual coding reduces readout error (i.e., linear-attention output error on subsequent queries) by 42% to 50% compared to direct state coding across compression ratios. Moreover, just as video codecs encode P-frames against _reconstructed_ references to prevent error drift, computing residuals relative to the decoded predecessor _Ŝ_s rather than the raw state _S_s suppresses multi-step error accumulation by 43% (Figure 5(b)). Exploiting inter-state structure thus substantially lowers the storage cost of chained recovery positions without sacrificing accuracy.

Figure 5: Recurrent-state compressibility on eight NarrativeQA documents with Qwen3.8-27B. (a) Residual coding lowers readout error by up to 50% relative to direct coding. (b) Encoding with decoded states lowers error by 43%.

**Observation 2: Heterogeneous Head Sensitivity.** Compressing every head’s residual under the same storage budget produces highly uneven readout errors. In linear attention, different heads track distinct context features and respond to different queries. Because a query _q_ reads a head’s recurrent state as _q_^⊤ _S, a state error _S_ − _Ŝ shifts the readout by _q_^⊤ (_S_ − _Ŝ). On the same eight NarrativeQA documents, we apply uniform residual compression across all heads and measure the root-mean-square readout error on subsequent queries. Figure 6 shows all 48 heads in the 32nd linear-attention layer of Qwen3.8-27B. The 90th-percentile error is 4.6× the 10th-percentile error, and the largest error reaches 28.3× the smallest. This wide spread shows that uniform compression misallocates memory, spending equal bytes on heads with little readout impact and heads that dominate output error. Allocating storage unevenly according to each head’s readout-error reduction per byte can therefore preserve accuracy under a tighter memory budget.

Figure 6: RMS readout error under uniform residual compression in Qwen3.8-27B (layer 32). Each bar is normalized by the median across all 48 heads.

**Observation 3: Asynchronous Compression Pipeline.** Recurrent states are overwritten in place as inference advances, so preserving an intermediate recurrent state requires copying it during forward computation. Crucially, compression itself does not lie on the current request’s forward path, since the ongoing request immediately continues forward execution using the live uncompressed state. This enables an asynchronous pipeline, in which a background encoder compresses earlier snapshots concurrently with subsequent model layers and tokens as inference advances. Realizing this overlap without stalling inference requires carefully bounding transient snapshot buffers and arbitrating GPU compute/memory contention between model execution and encoding.

## 4 Overview of PrefixChain

Figure 7 shows the architecture of PrefixChain, a prefix-caching system that compresses recurrent-state checkpoints. Inspired by inter-frame video coding in H.264/H.265 [41, 48], PrefixChain views recurrent states along a sequence as video frames and organizes checkpoints into chains of _I-states_ and _P-states_. Like a video keyframe (I-frame), each chain begins with a self-contained I-state anchor to prevent error accumulation, while subsequent P-states act as predictive P-frames that record only compact incremental updates from the preceding reconstructed state, amortizing storage across successive prefix positions. Around the _Model Executor_, PrefixChain operates through an offline stage and two online serving paths:

- **Offline Stage.** Before deployment, PrefixChain calibrates fixed per-head rank tables under a storage budget (§5.2) and selects the layer-group size for the target model and GPU platform (§6).
- **Checkpoint Build Path.** During inference, the model executor captures states at selected boundaries and passes them to the _GPU Encoder_. Using layer-grouped batching and an asynchronous pipeline, the encoder packs states into low-rank residual chains, stores completed records in the _Chain Store_, and links them with _KV Cache_ blocks in the _Radix Prefix Index_.
- **Prefix Hit Path and Cache Management.** For each incoming request, _Prefix Cache Management_ finds the deepest valid match in the radix index. On a hit, the _GPU Decoder_ reconstructs the target state from the chain store so the model executor processes only the remaining suffix. A dependency-aware eviction policy coordinates reclamation across the chain store and KV cache (§6.3).

Figure 7: Overview of PrefixChain.

Figure 8: Overview of Low-Rank Residual Chain. (a) This example stores one I-state followed by 15 residual P-states. (b) Each P-state encodes a residual using the previous reconstructed state as a reference. (c) On a prefix hit position, PrefixChain reconstructs the state at the nearest preceding recovery point and recomputes the remaining tokens.

## 5 Compressed Prefix Chain

### 5.1 Low-Rank Residual Chain

**Chained Checkpoints.** PrefixChain exploits the inter-state compressibility from §3.2 by organizing periodic FP32 checkpoints into a compressed chain (Figure 8(a)). For a given layer and head, let _S_i ∈ R<sup>_d_k×_d_v</sup> denote the exact state at checkpoint _i_ and _Ŝ_i denote its reconstruction. As illustrated in Figure 8(a) with 256-token intervals, an anchor I-state _I_0 independently compresses _S_0, and each subsequent P-state _P_1, . . . , P_15 encodes only the state residual relative to its preceding reconstruction _Ŝ_<sub>_i_−1</sub>. Multiple recovery positions thus share the anchor and earlier P-states. At checkpoint 16 (_t_ + 4096), _I_16 starts a new chain to bound the maximum reconstruction depth.

**Closed-Loop Low-Rank Decomposition.** Figure 8(b) shows how PrefixChain encodes step _i_. In GDN, the accumulated scalar decay _γ_i over the checkpoint interval scales _Ŝ_<sub>_i_−1</sub>, and the encoder subtracts this decayed reference from _S_i to approximate the residual _R_i with a rank-_r_ decomposition

$$
R_i = S_i - \gamma_i \hat{S}_{i-1} \approx A_i B_i^\top,
$$

where _A_i ∈ R<sup>_d_k×_r</sup>, _B_i ∈ R<sup>_d_v×_r</sup>, and _r_ is the head-specific rank (§5.2). Quantizing _A_i and _B_i to INT4 yields the compact record _P_i, which stores _r_(_d_k + d_v_) quantized elements alongside quantization scales and _γ_i instead of _d_k d_v_ entries. For KDA, we store one accumulated decay factor per key dimension and apply the same procedure. I-states apply the same low-rank quantization directly to _S_0.

Inspired by closed-loop video coding [47], PrefixChain locally dequantizes _P_i into _R̂_i = Â_i B̂_i^⊤ to keep encoder and decoder references identical. It then reconstructs the reference for the next step via

$$
\hat{S}_i = \gamma_i \hat{S}_{i-1} + \hat{R}_i.
\tag{3}
$$

An open-loop encoder would instead reference the exact _S_<sub>_i_−1</sub> while the decoder only has _Ŝ_<sub>_i_−1</sub>, which causes prediction drift across steps. Referencing _Ŝ_<sub>_i_−1</sub> absorbs prior approximation errors into the current residual and ensures _S_i − Ŝ_i = R_i − R̂_i. In Figure 5(b), this closed-loop design cuts step-15 readout error by 43% over open-loop coding.

**Decoding and Reconstruction.** Figure 8(c) shows how PrefixChain serves the prefix hit marked by the red triangle after _t_ + 512 in Figure 8(a). To recover the nearest preceding checkpoint _i_, PrefixChain dequantizes and multiplies the stored factors of _I_0 and _P_1, . . . , P_i. This step yields _Ŝ_0 and _R̂_1, . . . , R̂_i. Unrolling Equation 3 gives the target state

$$
\hat{S}_i = \left(\prod_{j=1}^{i}\gamma_j\right)\hat{S}_0 + \sum_{k=1}^{i}\left(\prod_{j=k+1}^{i}\gamma_j\right)\hat{R}_k,
\tag{4}
$$

where an empty product equals 1. In Figure 8(c), checkpoint 2 weights _I_0, _P_1, and _P_2 by _γ_1 γ_2, _γ_2, and 1 to form _Ŝ_2 = _γ_1 γ_2 Ŝ_0 + γ_2 R̂_1 + R̂_2. PrefixChain then resumes inference from _Ŝ_2 and recomputes the remaining shared tokens to obtain the state at the hit position.

### 5.2 Offline Per-Head Rank Allocation

Under uniform compression, readout error varies widely across heads because different heads track distinct context features and respond differently to queries (§3.2, Figure 6). Moreover, since a state error _S_ − _Ŝ perturbs linear-attention outputs by _q_^⊤ (_S_ − _Ŝ), equal-norm state errors can affect readouts very differently across query directions. To preserve accuracy under a fixed byte budget, PrefixChain allocates heterogeneous per-head ranks offline instead of compressing every head uniformly, producing two fixed rank tables across layers and heads for I-states and P-states.

Specifically, PrefixChain profiles I-states on exact states _S_0 and P-states on closed-loop residuals _R_i generated under fixed reference ranks (§5.1) over a calibration corpus. For each head and candidate rank, it measures the mean-squared readout error on calibration queries and averages across samples to build per-head rank-error curves. Building on sensitivity-aware rank allocation [4], a greedy solver then assigns ranks by readout-error reduction per additional byte. For a chain of one I-state and 15 P-states, it weights I-state and P-state error and storage bytes (including quantization scales) by 1/16 and 15/16. Starting from the minimum permitted ranks, the solver iteratively picks the rank increment with the largest error reduction per byte until no feasible increment fits within the budget. The resulting rank tables remain fixed across requests, keeping rank search off the online serving path.

Figure 9: GPU encoding. This example groups two linear-attention layers. Full-attention layers are omitted.

## 6 GPU Encoding and Decoding

### 6.1 Checkpoint Build Path

**Layer-Grouped Batching.** Encoding checkpoints naively suffers from heavy kernel launch overhead and low GPU utilization due to two sources of fragmentation. First, per-head rank allocation splits each layer into small subsets of different rank shapes, preventing heads with different ranks from sharing a single batched decomposition kernel without wasteful padding. Second, encoding one layer at a time launches small workloads across dozens of layers and underutilizes the GPU.

To eliminate both forms of fragmentation, PrefixChain combines layer grouping with rank-based batching. In Figure 9(a), it first groups adjacent linear-attention layers into a layer group, such as G1 spanning Layers 1 and 2, pooling more heads into one encoding unit to reduce per-layer launch overhead. After grouping layers, PrefixChain merges heads with the same assigned rank across those layers into uniform-shape batches. In Figure 9(a), the four rank-1 heads across both layers form one batch, and the four rank-2 heads form another. Rank-specialized kernels then encode each batch in parallel via subspace iteration to produce _P_i, while preserving sequential closed-loop order against _Ŝ_<sub>_i_−1</sub> (§5.1). Before deployment, we profile encoding latency and workspace memory across layer-group sizes (Figure 10). Per-layer latency drops sharply before flattening, while workspace memory grows linearly. Picking defaults at this knee (8 layers for both Qwen models and 4 for Kimi-Linear) captures most of the speedup without inflating memory.

Figure 10: Per-layer encoding time and workspace memory across layer-group sizes on an 80 GiB A800 GPU (TP1 for Qwen3.5-9B and TP4 for Qwen3.8-27B and Kimi-Linear). Stars mark our default group sizes of 8, 8, and 4.

**Asynchronous Pipeline.** Ongoing inference of each layer group advances from its live uncompressed state (§3.2). Capturing a state at fixed token intervals is lightweight in both serving phases. During prefill, serving engines run chunkwise linear-attention kernels derived from Flash Linear Attention (FLA) [58], which process prompts chunk by chunk and already materialize the recurrent state at every chunk boundary. Aligning the checkpoint interval with a multiple of the FLA chunk size lets PrefixChain copy boundary states directly without extra attention passes. During decode, the recurrent state updates in place at each token, so PrefixChain copies the live state immediately upon reaching a checkpoint position.

PrefixChain places these copied states into a preallocated, bounded GPU staging pool and runs the encoder asynchronously on a separate CUDA stream. As illustrated in Figure 9(b), once the forward pass finishes layer group G1, the encoder waits on a capture event and encodes G1 while the model executes the next group G2. Co-scheduling works on the same GPU because forward operators do not uniformly saturate all compute and memory resources, especially during memory-bound decode steps, linear-attention kernels, and inter-kernel gaps. Moreover, grouped encoding takes well under a millisecond per group (Figure 10), which is shorter than the forward pass of the next layer group and its interleaved full-attention layers. The background encoder can therefore absorb idle GPU capacity and keep pace with inference without stalling the forward stream.

**Entropy Coding.** Even after INT4 quantization, the packed factors follow skewed distributions with substantial redundancy. PrefixChain applies lossless GPU asymmetric numeral systems (ANS) coding to each packed record (_Q_(_A_i_), _Q_(_B_i_), FP32 scales, and _γ_i) before storing it, further shrinking cache footprint without adding error. On a prefix hit, parallel GPU ANS decoding unpacks the needed records directly.

### 6.2 Prefix Hit Path

**Fused Chain Reconstruction.** After GPU ANS decoding, reconstructing a target checkpoint may depend on an anchor I-state and up to 15 P-states. Materializing a full state at each chain step would repeatedly write and reread complete matrices in GPU memory. Because Equation 4 expresses _Ŝ_i as a decay-weighted sum of low-rank terms, PrefixChain traverses the chain backward from _P_i to _I_0 in a single fused kernel (Figure 11). It partitions each 128 × 128 head state into 32 × 32 output tiles and launches a 3D GPU grid across all layers, heads, and tiles in parallel. Because every tile program owns a disjoint output block, all 16 tiles per head execute concurrently without cross-block synchronization or atomic updates. Each program for tile (_m, n_) keeps an on-chip FP32 accumulator acc ∈ R<sup>32×32</sup> initialized to zero and a running decay weight _α_ initialized to 1. For _k_ = _i, i_ − 1, . . . , 0, it updates both states as

$$
\begin{aligned}
\text{acc} &\leftarrow \text{acc} + \left(\alpha \hat{A}_k^{(m)}\right)\left(\hat{B}_k^{(n)}\right)^\top, \\
\alpha &\leftarrow \alpha\gamma_k,
\end{aligned}
$$

where _Â_k^(m)_ and _B̂_k^(n)_ are the 32-row slices of _Â_k and _B̂_k for tile (_m, n_). Accumulating record _k_ before multiplying _α_ by _γ_k ensures _γ_k decays only earlier states and avoids rescaling acc across steps. In KDA layers, _α_ and _γ_k extend to 32-element row vectors without changing the grid or loop. On chip, the kernel unpacks only the needed INT4 slices and folds _α_ into the left-factor scale during multiply-accumulate, avoiding intermediate tile buffers. After accumulating _I_0, it writes the finished tile of _Ŝ_i^(ℓ,h)_ once directly into the engine’s active state slot, eliminating intermediate state traffic and per-step kernel launches.

Figure 11: Fused chain reconstruction.

**Short-Convolution History Reconstruction.** Resuming inference also requires restoring each linear layer’s short causal convolution history. For convolution width _w_, PrefixChain saves only the _w_ − 1 shared BF16 hidden vectors entering the Q, K, and V projections at the checkpoint boundary (three vectors per layer in Qwen3.8-27B with _w_ = 4). On recovery, it replays those projections with the model’s existing weights to repopulate the larger Q, K, and V convolution buffers, trading minimal replay compute for smaller persistent storage.

### 6.3 Prefix Cache Management

Serving compressed chains efficiently requires managing state records and short-convolution histories alongside the KV cache. PrefixChain does not reinvent prefix cache management. Instead, it attaches compressed checkpoints directly to SGLang’s radix tree [68] while storing their bytes in a separate GPU chain store (Figure 7). A prefix hit requires three matching pieces at the recovery point, namely the KV cache, the recurrent state, and its short-convolution history. On arrival, a request resumes from the deepest checkpoint where all three are valid and recomputes any remaining suffix.

**Dependency-Aware Eviction.** Uncompressed engines can evict any earlier state while keeping later ones valid, because each state summarizes all prior tokens [39]. In PrefixChain, eviction depends on chain structure across three cases. (1) _Across I/P chains._ Periodic I-states along the same token sequence start independent chains with no cross-chain dependency, so an earlier chain can be evicted freely without affecting later ones. (2) _Within an I/P chain._ Inside a chain (_I_0 → _P_1 → _P_2 → · · · ), PrefixChain adds two-stage reference-counted eviction atop SGLang’s LRU. If _P_1 turns cold while _P_2 remains active, PrefixChain removes _P_1 from matching and immediately frees its short-convolution history, which dominates compressed checkpoint bytes on Qwen (§8.2), because _P_2 only needs its own history. Meanwhile, _P_1’s compressed state record stays resident until downstream checkpoints and active reconstructions release their references, after which reclamation cascades to unreferenced parents. (3) _Branching inside an I/P chain._ When requests diverge from inside a chain on the radix tree, the chain naturally forms a tree where child branches point to shared parent records without copying. Reference counting keeps shared ancestors resident until every child branch releases them, while letting each branch’s own P-states be evicted independently. Finally, eviction between KV blocks and checkpoints on the same tree is asymmetric. Dropping KV blocks invalidates every checkpoint relying on those tokens, whereas evicting a checkpoint leaves KV blocks intact for deeper checkpoints or sibling branches. We use LRU to keep the focus on compression, while value-based policies such as Marconi [32] are orthogonal and can sit atop the same mechanism.

## 7 Implementation

**SGLang Integration and GPU Runtime.** We build PrefixChain on SGLang in roughly 6.4K lines of Python for cache management and 0.5K lines of Triton for GPU codec kernels.<sup>1</sup> The cache manager hooks into SGLang’s radix tree and KV eviction path to enforce asymmetric invalidation without altering the attention scheduler, while storing compressed I/P records and convolution inputs in a separate bounded GPU byte arena. Because offline rank tables fix batch shapes, PrefixChain captures each layer group’s encoding pipeline into reusable buffers and CUDA Graphs, and runs GPU ANS coding on device buffers via NVIDIA nvCOMP. Each active chain-building request holds one temporary FP32 reference state (80 to 192 MiB peak per GPU, §8.5), independent of history length, and releases it once encoding finishes so later extensions rebuild from cache.

**Distributed Inference.** PrefixChain supports tensor-parallel (TP) inference along the model’s head-sharded layout. Each GPU stores rank tables, states, and compressed records for its local heads, running encoding, ANS coding, and fused reconstruction locally without transferring state matrices. To avoid duplicating convolution inputs, each rank stores a feature shard of the saved hidden vectors, all-gathers them on recovery, and replays local QKV projections. At scheduler barriers, ranks exchange small checkpoint IDs and readiness flags to expose checkpoints only after all ranks finish encoding and keep eviction and recovery synchronized with negligible overhead. Because coding and convolution recovery are layer-local, this design extends directly to pipeline parallelism without cross-stage state transfer.

<sup>1</sup> AI use disclosure: AI coding agents assisted with parts of the implementation, evaluation scripts, and writing refinement under author guidance. All designs, insights, and conclusions are by the authors.

Table 1: Serving workloads.

| Workload | Scale | Requests: Cache build | Requests: Timed visits |
|---|---|---|---|
| ShareGPT [2] | 2,048 sessions | 5,976 | 512 |
| ToolMind [53] | 1,024 sessions | 3,933 | 512 |
| LooGLE [22] | 140 docs | 140 | 140 |
| SWE-agent [54] | 128 tasks | 5,915 | 128 |

## 8 Evaluation

### 8.1 Experimental Setup

**Models and Testbed.** We evaluate three hybrid LLMs covering both linear-attention families, namely Qwen3.5-9B [36] and Qwen3.8-27B [37] (GDN) and Kimi-Linear-48B-A3B [65] (KDA). All experiments run on a server with four NVLink-connected NVIDIA A800-SXM4 GPUs (80 GiB each) and two 32-core Intel Xeon Platinum 8378A CPUs, using CUDA 12.6, PyTorch 2.13.0, Triton 3.7.1, and NVIDIA nvCOMP 5.3.0. Qwen3.5-9B runs on one GPU, while Qwen3.8-27B and Kimi-Linear run with four-way tensor parallelism.

**Configurations.** Model weights, KV caches, and active recurrent states stay in BF16. PrefixChain places checkpoints every 256 tokens and anchor I-states every 4,096 tokens, using one fixed offline rank table per model across all benchmarks without per-task tuning. All compared systems share the same GPU allocation and per-GPU memory limit. Offline per-head rank calibration uses eight 8,192-token segments from the WikiText-2 training split, disjoint from the WikiText-2 test split used for PPL evaluation.

**Baselines.** For compression quality, BF16 states serve as the lossless reference alongside uniform INT8 quantization. For serving, we compare PrefixChain against SGLang [68] (v0.5.21), vLLM [19] (v0.31.0), and Marconi [32], all with hybrid prefix caching enabled. We integrate Marconi directly into SGLang to remove cross-engine differences.

**Workloads and Metrics.** We evaluate task quality on LongBench [3] and RULER [13], and Perplexity (PPL) on WikiText-2 [26]. All quality benchmarks execute real prefix-hit recovery in the serving engine, reconstructing compressed checkpoints at the prefix boundary before continuing generation. We evaluate end-to-end serving on four multi-turn and agentic workloads (Table 1). We report TTFT, effective cache capacity, and token reuse ratio for prefix reuse (§8.3), and TTFT, end-to-end latency, and TPOT for encoding overhead (§8.5).

### 8.2 Compression Effectiveness

**Task Quality.** Table 2 compares PrefixChain against BF16 and INT8 across downstream tasks. PrefixChain generalizes across model families and scales, covering scalar-decay GDN (Qwen3.5-9B, Qwen3.8-27B) and vector-decay KDA MoE (Kimi-Linear). Qwen3.8-27B achieves perfect scores on every RULER setting, and the smaller 9B model closely matches BF16, showing accuracy does not rely on overparameterization.

Table 2: Task quality. PrefixChain maintains quality comparable to BF16 at a 31.3–55.7× smaller checkpoint size.

| Benchmark | Task | Metric | Length | Qwen3.5-9B BF16 | Qwen3.5-9B INT8 | Qwen3.5-9B PrefixChain | Qwen3.8-27B BF16 | Qwen3.8-27B INT8 | Qwen3.8-27B PrefixChain | Kimi-Linear BF16 | Kimi-Linear INT8 | Kimi-Linear PrefixChain |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LongBench | NarrativeQA | F1↑ | ≤32K | 30.8 | 30.5 | 30.0 | 34.5 | 34.6 | 34.1 | 33.7 | 32.0 | 32.1 |
| LongBench | Qasper | F1↑ | ≤32K | 51.4 | 51.4 | 50.4 | 48.2 | 48.5 | 49.0 | 47.2 | 47.3 | 46.9 |
| LongBench | HotpotQA | F1↑ | ≤32K | 61.3 | 62.0 | 60.7 | 70.2 | 70.2 | 70.6 | 62.3 | 62.9 | 61.9 |
| LongBench | GovReport | ROUGE-L↑ | ≤32K | 31.2 | 31.1 | 30.8 | 33.2 | 33.0 | 33.1 | 30.9 | 30.9 | 31.1 |
| LongBench | RepoBench-P | Edit similarity↑ | ≤32K | 61.1 | 60.3 | 62.1 | 39.7 | 39.2 | 38.5 | 64.6 | 65.2 | 65.2 |
| RULER | Multi-key retrieval | Match score↑ | 8K | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| RULER | Multi-key retrieval | Match score↑ | 16K | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| RULER | Multi-key retrieval | Match score↑ | 32K | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| RULER | Multi-value retrieval | Match score↑ | 8K | 100.0 | 100.0 | 98.2 | 100.0 | 100.0 | 100.0 | 99.8 | 99.8 | 99.5 |
| RULER | Multi-value retrieval | Match score↑ | 16K | 100.0 | 99.5 | 99.5 | 100.0 | 100.0 | 100.0 | 99.5 | 99.8 | 98.5 |
| RULER | Multi-value retrieval | Match score↑ | 32K | 99.8 | 99.0 | 99.8 | 100.0 | 100.0 | 100.0 | 98.2 | 98.2 | 96.8 |
| RULER | Variable tracking | Match score↑ | 8K | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 | 100.0 | 99.8 |
| RULER | Variable tracking | Match score↑ | 16K | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.8 | 99.8 | 99.8 |
| RULER | Variable tracking | Match score↑ | 32K | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 99.6 | 99.6 | 99.6 |
| RULER | Common words | Match score↑ | 8K | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 97.8 | 96.9 | 96.9 |
| RULER | Common words | Match score↑ | 16K | 99.2 | 99.0 | 100.0 | 100.0 | 100.0 | 100.0 | 98.1 | 97.7 | 97.8 |
| RULER | Common words | Match score↑ | 32K | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 97.3 | 97.0 | 97.2 |

Across task types, PrefixChain preserves fidelity on both synthetic recall and real-world document benchmarks. On RULER, accuracy stays stable from 8K to 32K tokens with only occasional 1 to 2 point dips, confirming that closed-loop coding prevents error accumulation along long chains. On LongBench, 13 of 15 scores stay within one point of BF16, matching or beating INT8 at over an order of magnitude less memory. The two remaining drops are 1.6 points on Kimi-Linear NarrativeQA (still ahead of INT8) and 1.2 points on Qwen3.8-27B RepoBench-P, offset by comparable gains elsewhere.

**Checkpoint Storage.** Figure 12 compares the average per-checkpoint storage of BF16 and PrefixChain. On recurrent states alone, PrefixChain shrinks storage by 237.5× on Qwen3.5-9B, 204.6× on Qwen3.8-27B, and 47.7× on Kimi-Linear. Because recurrent states become so small, short-convolution history replaces them as the dominant component on Qwen, accounting for 74% to 80% of compressed bytes compared with under 7% in BF16. By storing compact pre-projection inputs and re-projecting them upon reconstruction (§6.2), PrefixChain cuts convolution history by 2.8× on both Qwen models and 5.3× on Kimi-Linear with negligible recomputation overhead, bringing overall per-checkpoint compression to 50.5× on 9B, 55.7× on 27B, and 31.3× on Kimi-Linear. In contrast, Kimi-Linear remains state-dominated (61%) because its KDA layers carry a larger recurrent-state share.

Figure 12: Checkpoint storage breakdown. Numbers above bars give average total storage per checkpoint in MiB.

**Quality and Space Trade-off.** Figure 13 shows perplexity deviation from BF16 across per-checkpoint storage budgets, with five PrefixChain points doubling per-head rank budgets from 0.5× to 8×. Because uniform INT8 retains full-rank matrices with uniform precision, it cuts state storage by only 2×. In contrast, PrefixChain exploits inter-state redundancy through chained low-rank residuals, shifting the trade-off curve left by over an order of magnitude across all three models. Beyond the tightest budget, perplexity deviation drops sharply and converges near BF16, achieving lower deviation than INT8 on every model at a fraction of its storage.

Figure 13: PPL deviation versus per-checkpoint state storage.

### 8.3 Serving Performance

**Prefix-Reuse Latency.** Figure 14 compares mean TTFT across all three models and four workloads, with all systems serving from the same populated cache snapshot while PrefixChain runs full state reconstruction on the critical path. PrefixChain achieves the lowest TTFT whenever state capacity or checkpoint coverage limits reuse. On Qwen3.8-27B, PrefixChain outperforms the fastest baseline by up to 1.75× on ShareGPT, 3.30× on LooGLE, 5.03× on ToolMind, and 2.97× on SWE-agent. On Qwen3.5-9B, it similarly leads across all four workloads by up to 2.44× over the fastest baseline. On Kimi-Linear, PrefixChain cuts LooGLE TTFT by up to 3.81× over vLLM while avoiding the queueing overload seen in SGLang and Marconi. On the other three Kimi-Linear workloads, four GPUs already hold the active working set, so PrefixChain matches SGLang’s sub-second latency floor.

Two structural limitations explain why Marconi underperforms across most workloads despite its unified memory pool and FLOP-aware eviction. First, storing uncompressed states caps physical slot count once concurrent working sets exceed GPU memory on ShareGPT, ToolMind, and SWE-agent. Second, to contain memory pressure, Marconi restricts checkpoint admission to request endpoints and already-observed branch points. On two-visit document QA (LooGLE), the first query exposes no branch yet, so Marconi caches only the tail, misses shared document prefixes, and triggers queueing overload. By comparison, vLLM preserves block-aligned checkpoints that recover most shared document prefixes, whereas SGLang’s sparser coverage and per-path state cap miss many documents and still trigger queueing at higher rates. By compressing states, PrefixChain breaks both limits and retains dense checkpoints for near-complete prefix recovery on LooGLE.

Figure 14: Mean TTFT versus request rate across three models and four workloads (log-scale vertical axes).

**Effective Cache Capacity.** Figure 15 shows that these TTFT gains on Qwen3.8-27B stem from higher effective cache capacity under the same memory limit. Across all four workloads, PrefixChain retains 3.6× to 5.4× more recovery positions than SGLang and 3.0× to 12.1× more than Marconi. Whereas uncompressed systems must evict bulky states early or restrict admission, leaving resident KV prefixes without usable states, compact checkpoints let PrefixChain both capture intermediate reuse points beyond request endpoints and fit far more positions in GPU memory. This raises token reuse across every workload, reaching up to 81.8% on ToolMind, and near the queueing threshold cuts relative TTFT even further than token savings alone.

Figure 15: Recovery positions and token reuse across four workloads on Qwen3.8-27B.

**State Budget Sensitivity.** Because long-context KV caches leave only a few GiB for checkpoints, Figure 16 fixes the KV cache at 45 GiB per GPU and sweeps the state and convolution budget from 1.5 to 3.2 GiB on Qwen3.8-27B SWE-agent. At 1.5 GiB, PrefixChain already achieves much higher token reuse than Marconi and SGLang, although remaining misses still cause queueing. At 2.5 GiB, PrefixChain holds 54.8× more recovery positions than both baselines, pushes token reuse to 97.5%, and cuts mean TTFT by 6.9× over Marconi while SGLang remains in queueing overload. Marconi still outperforms SGLang at this budget, confirming that its limit comes from uncompressed state size rather than its cache policy. PrefixChain approaches full trace coverage near 2.9 GiB per GPU (mostly short-convolution history), while uncompressed baselines only match this reuse and latency at 4.5 to 6.5 GiB.

Figure 16: Recurrent state and convolution history budget sweep on Qwen3.8-27B SWE-agent (TP4).

### 8.4 Algorithm Ablation

Figure 17 evaluates the impact of each design choice on WikiText-2 across all three models under the same storage budget. We compare full PrefixChain against three variants. Independent encoding compresses each checkpoint separately, open-loop coding removes closed-loop error feedback while keeping per-head ranks, and uniform ranks give the same rank budget to every head. Every component clearly improves both KL divergence and PPL accuracy across all models. Specifically, full PrefixChain reduces KL divergence by up to 64.0% over independent encoding, 53.9% over open-loop coding, and 38.6% over uniform ranks.

Figure 17: Algorithm ablation. ΔPPL is the absolute relative PPL deviation from BF16. Error bars show one standard error.

### 8.5 Encoding and Decoding Efficiency

**Encoding.** Figure 19 compares synchronous (Sync) and pipelined (Pipeline) encoding against disabled checkpointing (Off) under cold prefill with zero prefix reuse. Compared to Sync, Pipeline sharply lowers both TTFT and end-to-end overhead across all three models, holding mean TTFT overhead within 6.3% on Qwen and mean end-to-end overhead within 5.8% overall. The savings mostly appear on TTFT because prefill creates most checkpoints and Sync directly stalls it. Under continuous batching, Sync’s prefill stalls can also delay running decode steps, whereas Pipeline hides encoding off the forward path and keeps mean TPOT overhead within 2.8% on Qwen and 6.0% overall. Kimi-Linear sees slightly higher relative TTFT because its 3B-active MoE forward pass on four GPUs is much shorter, leaving a narrower window to hide encoding. Because cold prefill encodes every prompt token, these results give an upper bound on online overhead and stay far smaller than the multi-fold TTFT gains from prefix reuse.

Figure 19: Mean TTFT and end-to-end latency overhead of synchronous and pipelined encoding relative to Off.

**Decoding and Reconstruction.** Figure 18 compares sequential and fused reconstruction against a BF16 copy baseline for one I-state and up to 15 P-states. At 15 P-states, fusion speeds up reconstruction by 3.18× on Qwen3.5-9B, 2.86× on Qwen3.8-27B, and 2.54× on Kimi-Linear. Full recovery, including GPU ANS decompression and short-convolution replay (median 2.38 ms on Qwen3.8-27B TP4, including 0.28 ms for TP all-gather), runs on the critical path of all serving experiments (§8.3).

Figure 18: State reconstruction time versus chain depth.

## 9 Discussion

**Residual Definition.** The residual definition is not unique. Equation 1 separates scalar decay from a value-prediction correction. Grouping decay with key-dependent erasure yields an equivalent affine state transition

$$
S_t = \alpha_t\left(I - \beta_t k_t k_t^\top\right)S_{t-1} + \beta_t k_t v_t^\top.
$$

Across an interval, this expands to _S_t = Φ_s,t S_s + R̃_s,t, where _Φ_s,t is the accumulated transition and _R̃_s,t accumulates writes transformed by later steps. Because multiplying the _k_t k_t_^⊤ terms produces a dense _d_k_ × _d_k_ matrix, storing _Φ_s,t directly costs _d_k_^2 values per head, whereas reconstructing it step by step requires retaining intermediate keys and gates. Instead, PrefixChain uses _R_s,t = S_t − γ_s,t S_s, where _γ_s,t tracks only accumulated decay. This choice stores only one decay scalar per head and interval for GDN, or one per key dimension for KDA, and applies uniformly across both direct key-value updates in GLA and value-prediction corrections in GDN and KDA.

**CPU Offloading.** A natural extension is evicting checkpoints from GPU to CPU memory (§6.3) instead of discarding them. Because the radix tree separates metadata from record storage, cold I/P records and convolution histories can move to CPU memory while preserving chain handles, reloading only on a prefix hit. On Kimi-Linear (TP4), transferring a 16K-token KV cache over PCIe takes 10.741 ms, whereas moving an entire 16-checkpoint chain takes only 0.353 ms (under 0.05 ms per checkpoint on average). This transfer latency is negligible, making offloading an orthogonal and promising deployment option for higher prefix hit rates. We keep our current design GPU-resident to stay focused on compression and ensure a clean comparison under equal GPU memory budgets.

**Codec Offload.** Although pipelined encoding keeps online latency overhead low, co-locating compression with inference still consumes GPU SM resources. Offloading state encoding to dedicated GPUs removes contention on serving devices but adds hardware and state-transfer costs. Alternatively, NVIDIA’s NVENC/NVDEC can handle compression and decompression [27,52], while SmartNICs can fetch and decompress KV caches [49], freeing GPU compute for inference. However, these directions remain early, whereas PrefixChain’s GPU kernels run portably on standard datacenter GPUs.

## 10 Related Work

**Linear Attention.** Linear sequence models replace quadratic attention with fixed-size recurrent states to bound long-context cost, spanning kernelized attention, state-space models, gated delta-rule variants, and hybrid LLMs [6, 11, 16, 37, 51, 55–57, 65]. However, prefix caching must still store many bulky checkpoints across sessions and branches, which PrefixChain addresses through chained state compression.

**KV Cache and Recurrent State Compression.** Prior KV compression follows three main directions, including token eviction and selective prefetching [21, 50, 66], low-bit quantization [12, 15, 23, 25, 64, 67], and entropy or codec-based packing for storage and transfer [24, 27, 40, 52]. Recurrent states differ fundamentally because each checkpoint folds an entire prefix into fixed-size matrices rather than token-indexed vectors. Recent methods quantize recurrent states during decoding [33,59]. PrefixChain instead focuses on prefix caching, exploiting cross-checkpoint temporal redundancy through decay-based prediction and head-specific low-rank residuals.

**Prefix Caching.** Serving engines share exact prefixes through GPU paged or radix-tree managers [19, 68], expand capacity across tiered host and distributed memory [9,35], and compose cached KV chunks [46,60]. Hybrid models additionally require a matching recurrent state at every recovery position, which Marconi manages through selective admission and FLOP-aware eviction [32]. Orthogonal to eviction policies [31] and tiering, PrefixChain compresses checkpoint states so far more recovery positions remain GPU-resident.

## 11 Conclusion

We presented PrefixChain, a compact prefix-caching system for hybrid LLMs. PrefixChain organizes recurrent checkpoints into I/P-state chains with per-head rank allocation, paired with asynchronous encoding, fused reconstruction, and dependency-aware eviction. PrefixChain shrinks checkpoints by 31.3× to 55.7× and cuts mean TTFT by up to 5.03× with BF16-comparable quality.

## References

- [1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav Gulavani, Alexey Tumanov, and Ramachandran Ramjee. Taming Throughput-Latency tradeoff in LLM inference with Sarathi-Serve. In _USENIX OSDI_, pages 117–134, Santa Clara, CA, July 2024. USENIX Association.

- [2] anon8231489123. ShareGPT Vicuna Unfiltered. `https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered`. ShareGPT_V3_unfiltered_cleaned_split.json. Accessed November 23, 2026.

- [3] Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu, Jiankai Tang, Zhidian Huang, Zhengxiao Du, Xiao Liu, Aohan Zeng, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. LongBench: A bilingual, multitask benchmark for long context understanding. In _ACL (Long Papers)_, pages 3119–3137. Association for Computational Linguistics, 2024.

- [4] Chi-Chih Chang, Wei-Cheng Lin, Chien-Yu Lin, ChongYan Chen, Yu-Fang Hu, Pei-Shuo Wang, Ning-Chi Huang, Luis Ceze, Mohamed S. Abdelfattah, and Kai-Chiang Wu. Palu: KV-Cache compression with low-rank projection. In _ICLR_, 2025.

- [5] Neil Chowdhury, James Aung, Chan Jun Shern, Oliver Jaffe, Dane Sherburn, Giulio Starace, Evan Mays, Rachel Dias, Marwan Aljubeh, Mia Glaese, Carlos E. Jimenez, John Yang, Leyton Ho, Tejal Patwardhan, Kevin Liu, and Aleksander Madry. Introducing SWE-bench Verified. `https://openai.com/index/introducing-swe-bench-verified/`, August 2024. OpenAI. Published August 13, 2024.

- [6] Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _ICML_, volume 235 of _Proceedings of Machine Learning Research_, pages 10041–10071. PMLR, 2024.

- [7] Yaoyao Ding, Bohan Hou, Xiao Zhang, Allan Lin, Tianqi Chen, Cody Hao Yu, Yida Wang, and Gennady Pekhimenko. Tilus: A tile-level GPGPU programming language for low-precision computation. In _ACM ASPLOS, Volume 1_, pages 281–297. Association for Computing Machinery, 2026.

- [8] Erik S. and Barry Zhang. Building effective agents. `https://www.anthropic.com/research/building-effective-agents`, December 2024. Anthropic. Published December 19, 2024.

- [9] Bin Gao, Zhuomin He, Puru Sharma, Qingxuan Kang, Djordje Jevdjic, Junbo Deng, Xingkun Yang, Zhou Yu, and Pengfei Zuo. Cost-efficient large language model serving for multi-turn conversations with CachedAttention. In _USENIX ATC_, pages 111–126. USENIX Association, 2024.

- [10] In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khandelwal, and Lin Zhong. Prompt Cache: Modular attention reuse for low-latency inference. In _MLSys_, volume 6, 2024.

- [11] Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. In _COLM_, 2024.

- [12] Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. KVQuant: Towards 10 million context length LLM inference with KV cache quantization. In _NeurIPS_, volume 37, pages 1270–1303, 2024.

- [13] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. RULER: What’s the real context size of your long-context language models? In _COLM_, 2024.

- [14] Zhengyao Jiang, Dominik Schmidt, Dhruv Srikanth, Dixing Xu, Ian Kaplan, Deniss Jacenko, and Yuxiang Wu. AIDE: AI-driven exploration in the space of code. _arXiv preprint arXiv:2502.13138_, 2025.

- [15] Hao Kang, Qingru Zhang, Souvik Kundu, Geonhwa Jeong, Zaoxing Liu, Tushar Krishna, and Tuo Zhao. GEAR: An efficient error reduction framework for KV cache compression in LLM inference. In _Proceedings of The 4th NeurIPS Efficient Natural Language and Speech Processing Workshop_, volume 262 of _Proceedings of Machine Learning Research_, pages 305–321. PMLR, 2024.

- [16] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast autoregressive transformers with linear attention. In _ICML_, volume 119 of _Proceedings of Machine Learning Research_, pages 5156–5165. PMLR, 2020.

- [17] Tomáš Kočiský, Jonathan Schwarz, Phil Blunsom, Chris Dyer, Karl Moritz Hermann, Gábor Melis, and Edward Grefenstette. The NarrativeQA reading comprehension challenge. _Transactions of the Association for Computational Linguistics_, 6:317–328, 2018.

- [18] Jing Yu Koh, Stephen McAleer, Daniel Fried, and Ruslan Salakhutdinov. Tree search for language model agents. _Transactions on Machine Learning Research_, 2025.

- [19] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _ACM SOSP_, pages 611–626. Association for Computing Machinery, 2023.

- [20] LangChain Contributors. Context Editing Middleware. `https://reference.langchain.com/python/langchain/agents/middleware/context_editing`. Accessed October 28, 2026.

- [21] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong Sim. InfiniGen: Efficient generative inference of large language models with dynamic KV cache management. In _USENIX OSDI_, pages 155–172, USA, 2024. USENIX Association.

- [22] Jiaqi Li, Mengmeng Wang, Zilong Zheng, and Muhan Zhang. LooGLE: Can long-context language models understand long contexts? In _ACL (Long Papers)_, pages 16304–16333. Association for Computational Linguistics, 2024.

- [23] Lian Liu, Long Cheng, Haimeng Ren, Zhaohui Xu, Yudong Pan, Mengdi Wang, Xiaowei Li, Yinhe Han, and Ying Wang. COMET: Towards practical W4A4KV4 LLMs serving. In _ACM ASPLOS, Volume 2_, pages 131–146. Association for Computing Machinery, 2025.

- [24] Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang, Qizheng Zhang, Kuntai Du, Jiayi Yao, Shan Lu, Ganesh Ananthanarayanan, Michael Maire, Henry Hoffmann, Ari Holtzman, and Junchen Jiang. CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving. In _ACM SIGCOMM_, pages 38–56, 2024.

- [25] Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. KIVI: A tuning-free asymmetric 2bit quantization for KV cache. In _ICML_, volume 235 of _Proceedings of Machine Learning Research_, pages 32332–32344. PMLR, 2024.

- [26] Stephen Merity, Caiming Xiong, James Bradbury, and Richard Socher. Pointer sentinel mixture models. In _ICLR_, 2017.

- [27] Liang Mi, Weijun Wang, Jinghan Chen, Ting Cao, Haipeng Dai, and Yunxin Liu. Efficient Remote KV Cache Reuse with GPU-native Video Codec. _arXiv preprint arXiv:2602.09725_, 2026. Accepted at SIGCOMM 2026.

- [28] MiniMax. MiniMax-M1-80k model card. `https://huggingface.co/MiniMaxAI/MiniMax-M1-80k`. Accessed October 27, 2026.

- [29] Moonshot AI. Kimi K3: Open frontier intelligence, July 2026. Model configuration: `https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json`. Accessed October 27, 2026.

- [30] OpenAI. New tools for building agents. `https://openai.com/index/new-tools-for-building-agents/`, March 2025. Published March 11, 2025.

- [31] Bei Ouyang, Yifan Qiao, and Jiarong Xing. UniCache: Unifying prefix cache eviction for heterogeneous LLM serving workloads. _Proceedings of the ACM on Measurement and Analysis of Computing Systems_, 10(2):54:1–54:27, 2026.

- [32] Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, and Ravi Netravali. Marconi: Prefix caching for the era of hybrid LLMs. In _MLSys_, volume 7, 2025.

- [33] Yi Pan, Haocheng Xi, Kan Zhu, Xingyang Li, Yibo Wu, Mayank Mishra, Hongtao Zhang, William X. Zheng, Baris Kasikci, Song Han, Kurt Keutzer, Rishabh Iyer, and Ion Stoica. LeapQuant: Efficient Linear Attention with Accurate Recurrent State Quantization. _arXiv preprint arXiv:2609.38166_, 2026.

- [34] Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Anselm Levskaya, Jonathan Heek, Kefan Xiao, Shivani Agrawal, and Jeff Dean. Efficiently scaling transformer inference. In _MLSys_, volume 5, 2023.

- [35] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot. In _USENIX FAST_, pages 155–170. USENIX Association, 2025.

- [36] Qwen Team. Qwen3.5-9B. `https://huggingface.co/Qwen/Qwen3.5-9B`. Model card and configuration. Accessed November 23, 2026.

- [37] Qwen Team. Qwen3.8-27B. `https://huggingface.co/Qwen/Qwen3.8-27B`. Model card and configuration (`https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json`). Accessed October 27, 2026.

- [38] Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. Linear transformers are secretly fast weight programmers. In _ICML_, volume 139 of _Proceedings of Machine Learning Research_, pages 9355–9366. PMLR, 2021.

- [39] SGLang Contributors. Unified Radix Cache: Mamba Component. `https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/mem_cache/unified_cache/components/mamba.py`. SGLang v0.5.21. Accessed October 28, 2026.

- [40] Konrad Staniszewski and Adrian Łańcucki. KV cache transform coding for compact storage in LLM inference. In _ICLR_, 2026.

- [41] Gary J. Sullivan, Jens-Rainer Ohm, Woo-Jin Han, and Thomas Wiegand. Overview of the high efficiency video coding (HEVC) standard. _IEEE Transactions on Circuits and Systems for Video Technology_, 22(12):1649–1668, December 2012.

- [42] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In _NeurIPS_, volume 30, 2017.

- [43] vLLM Contributors. Hybrid KV Cache Manager. `https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/`. Accessed October 28, 2026.

- [44] Dustin Wang, Rui-Jie Zhu, Steven Abreu, Yong Shan, Taylor Kergan, Yuqi Pan, Yuhong Chou, Zheng Li, Jibin Wu, Ge Zhang, Wenhao Huang, and Jason Eshraghian. A systematic analysis of hybrid linear attention. arXiv preprint arXiv:2507.06457, 2025.

- [45] Genglin Wang, Kaiwei Liu, Liekang Zeng, Wangsong Yin, Shangcheng Jin, Guoliang Xing, and Zhenyu Yan. EdgeCraft: Automated model crafting for edge IoT. _arXiv preprint arXiv:2609.35167_, 2026.

- [46] Genglin Wang, Wangsong Yin, Yeerzhati Abudunuer, Haoxuan Xu, Guoliang Xing, and Zhenyu Yan. CacheRepair: Learning to repair cross-chunk context in RAG for KV cache fusion. arXiv preprint arXiv:2609.35139, 2026.

- [47] Thomas Wiegand and Heiko Schwarz. Source coding: Part I of fundamentals of source and video coding. _Foundations and Trends in Signal Processing_, 4(1–2):1–222, 2011.

- [48] Thomas Wiegand, Gary J. Sullivan, Gisle Bjøntegaard, and Ajay Luthra. Overview of the H.264/AVC video coding standard. _IEEE Transactions on Circuits and Systems for Video Technology_, 13(7):560–576, July 2003.

- [49] Xingyu Xiang, Raj Joshi, Yuhan Liu, Jiayi Yao, Chenxingyu Zhao, Junchen Jiang, Yang Zhou, Eddie Kohler, and Minlan Yu. ShadowServe: Interference-free KV cache fetching for distributed prefix caching. arXiv preprint arXiv:2509.16857, 2025.

- [50] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient streaming language models with attention sinks. In _ICLR_, 2024.

- [51] Kaicheng Xiao, Haotian Li, Liran Dong, and Guoliang Xing. RAM-Net: Linear-time sequence modeling with sparsely addressable state. arXiv preprint arXiv:2602.11958, 2026.

- [52] Ceyu Xu, Yongji Wu, Xinyu Yang, Beidi Chen, Matthew Lentz, Danyang Zhuo, and Lisa Wu Wills. LLM.265: Video codecs are secretly tensor codecs. In _IEEE/ACM MICRO_, pages 445–460. Association for Computing Machinery, 2025.

- [53] Chen Yang, Ran Le, Yun Xing, Zhenwei An, Zongchao Chen, Wayne Xin Zhao, Yang Song, and Tao Zhang. ToolMind technical report: A large-scale, reasoning-enhanced tool-use dataset. arXiv preprint arXiv:2511.15718, 2025.

- [54] John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In _NeurIPS_, volume 37, 2024.

- [55] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving Mamba2 with delta rule. In _ICLR_, 2025.

- [56] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. In _ICML_, volume 235 of _Proceedings of Machine Learning Research_, pages 56501–56523. PMLR, 2024.

- [57] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. In _NeurIPS_, volume 37, 2024.

- [58] Songlin Yang and Yu Zhang. FLA: A Triton-based library for hardware-efficient implementations of linear attention mechanism. `https://github.com/fla-org/flash-linear-attention`, January 2024.

- [59] Bingchen Yao, Haobo Xu, Haokun Lin, Yichen Wu, Ziyu Guo, Renrui Zhang, Zhichao Lu, Zhenan Sun, and Ying Wei. STEPQuant: When and Where Errors Matter in Delta-Rule Recurrent State Quantization. _arXiv preprint arXiv:2609.38169_, 2026.

- [60] Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, and Junchen Jiang. CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. In _ACM EuroSys_, pages 94–109. Association for Computing Machinery, 2025.

- [61] Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Thomas L. Griffiths, Yuan Cao, and Karthik Narasimhan. Tree of thoughts: Deliberate problem solving with large language models. In _NeurIPS_, volume 36, 2023.

- [62] Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, and Luis Ceze. FlashInfer: Efficient and customizable attention engine for LLM inference serving. In _MLSys_, volume 7. MLSys, 2025.

- [63] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. Orca: A distributed serving system for Transformer-Based generative models. In _USENIX OSDI_, pages 521–538, Carlsbad, CA, July 2022. USENIX Association.

- [64] Yanqi Zhang, Yuwei Hu, Runyuan Zhao, John C. S. Lui, and Haibo Chen. DiffKV: Differentiated memory management for large language models with parallel KV compaction. In _ACM SOSP_. Association for Computing Machinery, 2025.

- [65] Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, Dehao Zhang, Yizhi Zhang, T. Y. Liu, Haiming Wang, Shengjun Fang, Weiran He, Shaowei Liu, Yiwei Li, Jianlin Su, Jiezhong Qiu, Bo Pang, Junjie Yan, Zhejun Jiang, Weixiao Huang, Bohong Yin, Jiacheng You, Chu Wei, Zhengtao Wang, Chao Hong, Yutian Chen, Guanduo Chen, Yucheng Wang, Huabin Zheng, Feng Wang, Yibo Liu, Mengnan Dong, Zheng Zhang, Siyuan Pan, Wenhao Wu, Yuhao Wu, Longyu Guan, Jiawen Tao, Guohong Fu, Xinran Xu, Yuzhi Wang, Guokun Lai, Yuxin Wu, Xinyu Zhou, Zhilin Yang, and Yulun Du. Kimi Linear: An expressive, efficient attention architecture. arXiv preprint arXiv:2510.26692, 2025.

- [66] Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen, Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong Tian, Christopher Ré, Clark Barrett, Zhangyang “Atlas” Wang, and Beidi Chen. H2O: Heavy-hitter oracle for efficient generative inference of large language models. In _NeurIPS_, volume 36, pages 34661–34710, 2023.

- [67] Yilong Zhao, Chien-Yu Lin, Kan Zhu, Zihao Ye, Lequn Chen, Size Zheng, Luis Ceze, Arvind Krishnamurthy, Tianqi Chen, and Baris Kasikci. Atom: Low-bit quantization for efficient and accurate LLM serving. In _MLSys_, volume 6, pages 196–209, 2024.

- [68] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In _NeurIPS_, volume 37, 2024.

- [69] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _USENIX OSDI_, pages 193–210, Santa Clara, CA, July 2024. USENIX Association.
