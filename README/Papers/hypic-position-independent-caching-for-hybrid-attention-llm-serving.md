# HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving

> **Paper metadata**
>
> - **Authors:** Yifei Liu, Juntong Wu, Yang Liu, Junhao Hu, Minghao Li, Xiaoxu Chen, Weihang Chen
> - **Venue/status:** Proceedings of the 2026 ACM SIGOPS Annual Technical Conference
> - **Published:** 2026-11-14; arXiv 2026-07-01; revision 2026-11-04
> - **Identifier:** DOI 10.1145/3828523.3857127; arXiv:2607.01299v3
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2607.01299v3) · [Publication](https://doi.org/10.1145/3828523.3857127)
> - **Ingest source:** `README/Papers/pdfs/hypic-position-independent-caching-for-hybrid-attention-llm-serving.pdf` ([PDF](https://arxiv.org/pdf/2607.01299))
> - **Source SHA-256:** `78e76e0ce13537622952451773e10874b8dec9ec2204c9eec73da64d3949fa25`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [CrossReplay: Prefix Caching Across Hybrid Language Models](./crossreplay-prefix-caching-across-hybrid-language-models.md) — Compare reconstructing a segment with approximating an unavailable earlier state.
- [LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs](./linearkv-one-cached-state-suffices-for-position-independent-caching-in-hybrid-llms.md) — Compare reconstructing a segment with approximating an unavailable earlier state.
- **Papers:** [Hydragen: High-Throughput LLM Inference with Shared Prefixes](./hydragen-high-throughput-llm-inference-with-shared-prefixes.md) — cited in references (arXiv:2402.05099)
- **Papers:** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](./splitwise-efficient-generative-llm-inference-using-phase-splitting.md) — cited in references (arXiv:2024.00019)
- **Papers:** [ChunkAttention: Efficient Self-Attention with Prefix-Aware KV Cache and Two-Phase Partition](./chunkattention-efficient-self-attention-with-prefix-aware-kv-cache-and-two-phase.md) — cited in references (DOI 10.18653/v1/2024.acl-long.623)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (DOI 10.52202/079017-2000)
- **Papers:** [Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs](./just-let-linear-states-forget-the-distant-past-prefix-caching-via-suffix-replay-for.md) — cites this paper (arXiv:2607.01299)
- **Papers:** [SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving](./sinkstate-on-the-fly-svd-of-recurrent-states-for-efficient-hybrid-llm-serving.md) — cites this paper (arXiv:2607.01299)
- **Papers:** [Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs](./tail-replay-escaping-the-curse-of-linear-attention-in-prefix-caching-for-hybrid-llms.md) — cites this paper (arXiv:2607.01299)
- **Papers:** [WEAVE: Compressing State Changes Along Native Evolution in Linear Attention LLMs](./weave-compressing-state-changes-along-native-evolution-in-linear-attention-llms.md) — cites this paper (arXiv:2607.01299)

---

# Hypic: Position-Independent Caching for Hybrid-Attention LLM Serving

Yifei Liu<sup>1,∗</sup> Juntong Wu<sup>2,∗</sup> Yang Liu<sup>3</sup> Junhao Hu<sup>2,†</sup> Minghao Li<sup>1</sup> Xiaoxu Chen<sup>1</sup> Weihang Chen<sup>1</sup>

<sup>1</sup>Xiaohongshu Inc. <sup>2</sup>Peking University <sup>3</sup>Shanghai Jiao Tong University

∗Equal contribution.

†Corresponding author.

## Abstract

In retrieval-augmented generation (RAG) and agentic LLM serving, prompts are assembled from multiple independent segments into long contexts, making prefill dominate the computation cost. To reduce this cost, position-independent caching (PIC) admits KV reuse for non-contiguous segments across requests, while hybrid-attention models reduce computational complexity using linear attention. However, existing PIC methods break down on hybrid-attention models because their per-token KV-cache reuse primitives do not transfer to per-request recurrent states.

In this work, we present Hypic, the first system to accelerate hybrid-attention LLM serving with position-independent caching. For linear-attention layers, we identify the segment-cumulative transition operator as the missing algebraic primitive and cache it for each segment, enabling near-exact and constant-time state composition. For the remaining full-attention layers, we construct a small seam window to propagate hidden states through the linear-attention layers, so that cross-segment attention can be repaired by recomputation. Finally, Hypic introduces segment parallelism, which parallelizes cache-miss prefill across instances, turning long cold requests into an accelerable workload. Evaluated across four hybrid-attention models and five workloads, Hypic reduces time-to-first-token (TTFT) by 3.25× on average and improves QPS by 1.66× over Prefix Cache, while preserving task quality with a 1.71-point gap from Full Recompute.

**CCS Concepts:** • **Computer systems organization** → **Distributed architectures**.

**Keywords:** Large language model serving, Hybrid attention, Position-independent caching

**ACM Reference Format:**

Yifei Liu, Juntong Wu, Yang Liu, Junhao Hu, Minghao Li, Xiaoxu Chen, and Weihang Chen. 2026. Hypic: Position-Independent Caching for Hybrid-Attention LLM Serving. In _The 2026 ACM SIGOPS Annual Technical Conference (SIGOPS ATC 2026), November 15–18, 2026, Hong Kong, China_. ACM, New York, NY, USA, 16 pages. https://doi.org/10.1145/3828523.3857127

This work is licensed under a Creative Commons Attribution 4.0 International License.

_SIGOPS ATC 2026, Hong Kong, China_

© 2026 Copyright held by the owner/author(s). ACM ISBN 979-8-4007-2818-1/2026/11 https://doi.org/10.1145/3828523.3857127

**Figure 1.** Existing PIC methods reuse KV cache in full-attention models via splice and correction (left); on hybrid stacks, both primitives fail because linear-attention layers expose only a per-request recurrent state, with no per-token handle (right).

## 1 Introduction

Large language model (LLM) serving is shifting from single-turn chat toward retrieval-augmented question answering [8, 12, 37, 50], document summarization [2, 7], code-centric editing/migration workflows [18, 23], and long-horizon agents [11]. These workloads pull independent text segments (skills, memory files, codebase files, etc.) from local or remote sources and embed them into a fixed prompt template, assembling contexts of tens to hundreds of thousands of tokens [2, 54]. At these lengths, prefill dominates the per-request compute bill and becomes one of the most prominent serving expenses for providers [39, 40]. Worse, on a cache miss, tail time-to-first-token (TTFT) can reach tens of seconds, directly hurting interactive user experience [1, 29, 30, 57].

To reduce this cost, a growing body of work proposes _position-independent caching_ (PIC) [3, 4, 6, 9, 22, 24–26, 39–41, 43–45, 51, 52, 55, 58]. Unlike strict-prefix KV reuse, PIC caches each semantically independent segment once and allows it to be spliced behind arbitrary prefixes, exactly matching how RAG and agentic prompts are assembled. All existing PIC methods are built on the same two primitives—_splice_ along the token axis and _correction_ to restore cross-segment context—both operating on per-token KV cache (Fig. 1, left).

In parallel, model architectures are also shifting. _Linear attention_ [5, 15, 31, 36, 46–48] cuts the quadratic attention complexity to linear and compresses an unbounded KV history into a fixed-size recurrent state. Rather than replacing attention entirely, recent production models such as MiniMax-M1 [27], Ring-linear-2.0 [21], Qwen3.5 [32], and Kimi-Linear [15] linearize most layers (≥ 75%) while retaining a small fraction of full-attention layers, forming a _hybrid_ stack that is now a mainstream design.

However, these two trends collide: existing PIC operates on per-token KV cache, yet linear-attention layers expose only a per-request recurrent state—leaving no per-token handle for splice or correction (Fig. 1, right). The result is that most layers in a hybrid model lie outside the reach of existing PIC. No system today provides PIC for hybrid-attention LLMs.

We present Hypic, the first serving system to deliver position-independent caching on hybrid-attention models. Hypic rests on three contributions, each addressing a distinct obstacle that hybrid PIC raises and that no prior system solves.

**C1: A near-exact, constant-time state composition for linear-attention layers via cached transitions.** For linear-attention layers, the per-request recurrent state breaks the token-level splice-and-correction primitives that all prior PIC methods rely on, and naive end-state addition of each independent segment incurs non-negligible structural error. We identify the _segment-cumulative transition operator_—a transition matrix that captures how the segment would transform any incoming recurrent state—as the missing algebraic primitive. Caching it alongside each segment’s zero-start end-state allows a near-exact, constant-time composition spanning all advanced linear-attention families. Since the operator depends only on tokens inside the segment, it can be computed once at first prefill and reused under any prefix.

**C2: Boundary-anchored alignment for the remaining full-attention layers via seam windows.** The minority full-attention layers in a hybrid stack still require PIC, but prior per-token corrections cannot transfer directly. As shown in Fig. 1, linear layers break the per-token forward path: they retain only their end-states, blocking any non-final token from passing through the full-attention layers above. The two fallbacks—storing the per-token recurrent state at prohibitive storage cost, or forward-recurring from scratch for an arbitrarily selected token—are both unacceptable. We observe that after KV-cache splicing in hybrid stacks, the largest per-token deviations concentrate sharply at the beginning of each reused segment, while the rest remains largely unaffected. Hypic exploits this locality by constructing a small _seam window_ at segment beginnings, which propagates hidden states through the hybrid stack to enable recomputation where the KV cache deviates most. This design repairs cross-segment attention in hybrid-attention models without incurring high storage or computation cost.

**C3: Cache-miss acceleration for long cold requests via segment parallelism.** Cache misses are unavoidable, and long cold requests dominate tail TTFT. Existing PIC systems still treat each request as monolithic and prefill all cold segments on one instance, yet PIC itself has already made each segment self-contained—each segment can be prefilled from its own tokens independently. We propose _segment parallelism_, an inter-instance scheme that exploits the segment-level self-containment of PIC to parallelize cache-miss prefill across instances. Hypic dispatches cold segments of one request to _scatter workers_ in parallel, and a _combine worker_ then assembles the per-segment outputs into the request’s running state. Hypic schedules segments with a Longest-Processing-Time-first (LPT) policy to balance load across workers, and pipelines each worker’s computation with transfer to minimize the combine worker’s wait. This reduces tail TTFT severalfold, turning long cold requests into an accelerable workload.

We implement Hypic on SGLang [56] and evaluate it across four hybrid-attention models on four public datasets and one production RAG trace. Against prefix caching—the production deployment baseline on hybrid models—Hypic reduces TTFT by 3.25× on average and improves QPS by 1.66× at the same 1 s TTFT SLO, while preserving task quality with an average 1.71-point gap from Full Recompute. On cold-only requests, Hypic delivers a 5.7× TTFT speedup at 8 instances, removing long cold requests as a tail-latency contributor. Hypic’s source code is publicly available at https://github.com/redai-studio/HYPIC.

## 2 Background

### 2.1 Context Caching

To amortize prefill cost on long-context workloads, modern LLM serving systems adopt _context caching_, which reduces TTFT by reusing the attention intermediates of repeated tokens across requests. Existing approaches fall into two categories by reuse pattern: _position-dependent caching (PDC)_ and _position-independent caching (PIC)_.

**Position-dependent caching.** Transformers compute each token’s output using softmax attention over all preceding $(k, v)$ pairs [38], which can be materialized as a _KV cache_ that grows linearly with context length. Modern serving systems [13, 16, 53, 56] reuse this cache across requests via strict-prefix matching: when a new request shares its first $n$ tokens with an earlier one, the first $n$ KV entries can be reused directly. This is position-_dependent_—each $(k, v)$ is jointly determined by token id and absolute position, and strict-prefix matching pins down both at once, so reuse is numerically exact. PDC therefore accelerates fixed system prompts and few-shot prefixes, but provides little benefit for RAG workloads, where the same segment appears at different positions across requests and any prefix mismatch invalidates everything that follows [51].

**Position-independent caching.** A growing body of PIC work [3, 9, 22, 39–41, 43, 44, 51, 58] relaxes the strict-prefix constraint, allowing each semantically independent segment to be reused at arbitrary positions and behind arbitrary prefixes. The challenge is that a cached segment’s KV is bound to its original position and upstream context, so naive concatenation introduces numerical deviation. Most PIC work centers on selecting which tokens to recompute after splicing to suppress this deviation—e.g., CacheBlend [51] and CacheSlide [22] select the most-deviated tokens by KV deviation; ProphetKV [41], KVShare [44], and A<sup>3</sup> [58] locate critical tokens via attention distributions; CacheClip [43] relies on an auxiliary small model to predict recompute tokens. Despite the diversity of selection strategies, these methods all reduce to two sequential primitives: _splice_, which concatenates cached segments directly along the token axis, and _correction_, which adjusts positional encoding and recomputes a small set of tokens to restore cross-segment context.

### 2.2 Linear Attention

**Naive linear attention.** Katharopoulos et al. [14] replace the softmax kernel $\exp(q^\top k / \sqrt{d})$ with a decomposable feature inner product $\phi(q)^\top \phi(k)$, decoupling the historical summation from $q_i$, and obtain the token-level recurrence

$$
S_i = S_{i-1} + \phi(k_i) v_i^\top, \quad z_i = z_{i-1} + \phi(k_i), \quad o_i = \frac{\phi(q_i)^\top S_i}{\phi(q_i)^\top z_i}. \tag{1}
$$

This reduces attention compute complexity from $O(L^2 d)$ to $O(L d^2)$, and simultaneously compresses the cache from a growing per-token KV tensor to two fixed-size states—an associative memory matrix $S \in \mathbb{R}^{d_k \times d_v}$ and a normalizer $z \in \mathbb{R}^{d_k}$.

**Advanced linear attention.** To improve model expressiveness, modern variants [5, 15, 31, 36, 46–48] introduce decay, gating, and delta erasure, dropping both the normalization denominator $z$ and the explicit similarity kernel. Their token-level recurrence admits a unified form

$$
S_i = T_i S_{i-1} + u_i, \quad o_i = q_i^\top S_i, \tag{2}
$$

where $T_i \in \mathbb{R}^{d_k \times d_k}$ is the transition operator and $u_i \in \mathbb{R}^{d_k \times d_v}$ is the write term. Unlike $S_i$, which carries information forward, $T_i$ and $u_i$ are computed at every step from the current input and never persisted. By the form of $T_i$, existing variants fall into three families (Tab. 1): the first keeps $T_i$ a scalar multiple of the identity (RetNet [36], Lightning-2 [31], Mamba2 [5]); the second extends it to a data-dependent diagonal (GLA [47]); the third stacks a low-rank outer-product term $I - \beta_i k_i k_i^\top$ on top, enabling targeted directional erasure (DeltaNet [48], GDN [46], KDA [15]).

| Family | Variant | $T_i$ | $u_i$ |
|---|---|---|---|
| Scalar | RetNet [36] | $\gamma I$ | $k_i v_i^\top$ |
| | Lightning-2 [31] | $\gamma I$ | $k_i v_i^\top$ |
| | Mamba2 [5] | $a_i I$ | $k_i v_i^\top$ |
| Diagonal | GLA [47] | $\operatorname{diag}(g_i)$ | $k_i v_i^\top$ |
| Dense | DeltaNet [48] | $I - \beta_i k_i k_i^\top$ | $\beta_i k_i v_i^\top$ |
| | GDN [46] | $g_i(I - \beta_i k_i k_i^\top)$ | $\beta_i k_i v_i^\top$ |
| | KDA [15] | $(I - \beta_i k_i k_i^\top)\operatorname{diag}(g_i)$ | $\beta_i k_i v_i^\top$ |

**Table 1.** Unified parameterization of advanced linear-attention variants. $k_i \in \mathbb{R}^{d_k}$ and $v_i \in \mathbb{R}^{d_v}$ are the per-token key and value projections. $\gamma$ is a per-head constant decay rate; $a_i \in \mathbb{R}$, $g_i \in \mathbb{R}^{d_k}$, and $\beta_i \in \mathbb{R}$ are data-dependent scalar, diagonal, and scalar gates produced from the input.

The form of Equation (2) has been adopted by several recent production hybrid-attention models (e.g., MiniMax-M1 [27], Jamba [19], Qwen3.5 [32], and Ring-linear-2.0 [21]), which replace most full-attention layers with linear attention to bound per-token cost on long contexts. On Qwen3.5-35B-A3B [32], 30 of 40 layers are linear: each holds a fixed 1 MiB of state per request, against 256 MiB of KV cache for each full-attention layer at 128k context—256× smaller per layer.

## 3 Motivation

Hybrid-attention models are entering production (§2.2), yet all existing PIC systems target pure full-attention stacks (§2.1). Our goal is to build an efficient PIC system for hybrid-attention LLM serving; achieving this, however, is non-trivial: (i) Full-attention PIC primitives operate on per-token KV cache and do not transfer to the per-request recurrent state (§3.1). (ii) Full-attention layers in a hybrid stack cannot be corrected by existing PIC methods directly, which require per-token hidden states that linear layers suppress (§3.2). (iii) Long cold requests dominate tail latency, yet existing PIC systems still treat cache-miss prefill as monolithic, missing the parallelism that segment self-containment enables (§3.3).

### 3.1 Existing PIC primitives do not transfer to linear-attention states

Naive full-attention PIC splices the KV caches of two segments along the token axis. Analogously, the most direct linear-attention counterpart is to sum the end-states $S_{C_1|0}$ and $S_{C_2|0}$ of segments $C_1$ and $C_2$ (each computed from a zero initial state). Under naive linear attention (Equation (1)), this holds exactly. Initializing from $S_{C_1|0}$ and unrolling the recurrence over $C_2$ token-by-token gives

$$
S_{C_1 C_2|0} = S_{C_1|0} + S_{C_2|0}. \tag{3}
$$

Since $S_{C_2|0}$ accumulates only writes from $C_2$, it is independent of the starting state.

However, naive addition does not hold for advanced linear attention. Unrolling Equation (2) from $S_{C_1|0}$ through the end of $C_2$, the true end-state is

$$
S_{C_1 C_2|0} = T_{C_2} S_{C_1|0} + S_{C_2|0}, \tag{4}
$$

where $T_C := \prod_{t \in C} T_t$ is the _segment-cumulative transition operator_ of segment $C$. Naive addition omits $T_{C_2}$, and the error is

$$
\Delta = \left(\prod_{t \in C_2} T_t - I\right) S_{C_1|0}. \tag{5}
$$

This omission is structural rather than incidental. As noted in §2.2, $T_i$ is computed at every step and never persisted, so any cache built on $S_{C|0}$ alone cannot supply $T_C$ at reuse time, leaving naive addition—and the structural error of Equation (5)—as the only recourse. Taking the constant-decay linear attention (RetNet [36], Lightning-2 [31]) as an example, the error is $\lVert\Delta\rVert = (1 - \gamma^{|C_2|}) \lVert S_{C_1|0}\rVert$, jointly determined by decay coefficient $\gamma$ and segment length $|C_2|$. Tab. 2 reports normalized error for RetNet. The slowest-decaying head ($\gamma = 1 - 2^{-10}$) already reaches $\lVert\Delta\rVert = 0.22 \lVert S_{C_1|0}\rVert$ at 256 tokens, and the fastest ($\gamma = 1 - 2^{-5}$) saturates at $\lVert\Delta\rVert = \lVert S_{C_1|0}\rVert$ at every segment length. Both create structural errors that far exceed any acceptable approximation. The gate and delta-rule families share this failure mode, as $T_{C_2}$ does not collapse to the identity for any segment of positive length.

| | $\lvert C_2\rvert=256$ | $\lvert C_2\rvert=512$ | $\lvert C_2\rvert=1024$ |
|---|---|---|---|
| $\gamma=1-2^{-5}$ | 1.000 | 1.000 | 1.000 |
| $\gamma=1-2^{-7}$ | 0.866 | 0.982 | 1.000 |
| $\gamma=1-2^{-10}$ | 0.221 | 0.394 | 0.632 |

**Table 2.** Normalized naive-addition error $\lVert\Delta\rVert/\lVert S_{C_1|0}\rVert$ for RetNet at varying decay $\gamma$ and suffix length $\lvert C_2\rvert$.

This failure, however, exposes an exploitable algebraic structure. Crucially, the _segment-cumulative transition operator $T_{C_2}$_ is fully determined by tokens inside $C_2$ and independent of the prefix state $S_{C_1|0}$—$T_i$ is computed solely from the current token’s decay coefficients, gating values, and other token-local features (Tab. 1), decoupled from the history $S_{<i}$. Likewise, $S_{C_2|0}$—the _zero-start end-state_ of $C_2$—depends only on tokens inside $C_2$. Both quantities are independent of $C_1$—the algebraic basis for linear-attention PIC.

**_Insight 1._** Linear-attention PIC admits a layer-exact and constant-time state composition. Both $T_{C_2}$ and $S_{C_2|0}$ are fully determined by tokens inside $C_2$, independent of the prefix. Left-multiplying $S_{C_1|0}$ by $T_{C_2}$ and adding $S_{C_2|0}$ recovers the exact end-state of $C_1 C_2$, eliminating the structural error of naive addition.

**Figure 2.** Memory-access footprint of correction. (a) Full-attention stack: every token’s prefix state is in the KV cache, so correction can read it directly. (b) Hybrid-attention stack: linear layers retain only the per-request recurrent state, leaving non-final tokens’ prefix states uncached.

### 3.2 Existing PIC correction does not apply to hybrid stacks

In pure full-attention models, the correction primitive of PIC is well-validated: selecting a small number of tokens by deviation or attention weight and recomputing their $(k, v)$ pairs restores full-attention semantics across segments after splice. Full-attention layers are a minority in a hybrid stack (25% of layers in Qwen3.5-35B-A3B) yet carry cross-segment lookback. Porting existing full-attention PIC correction to those layers is therefore the most direct approach.

However, this migration assumes a prerequisite that does not hold in a hybrid stack. As shown in Fig. 2, recomputing $(k_i^{(L)}, v_i^{(L)})$ at full-attention layer $L$ for token $i$ requires a single-token forward pass from layer 1 to $L$, which at each layer depends on the KV cache of the preceding $i - 1$ tokens and token $i$’s own input hidden state. In a pure full-attention model, both are available—the preceding KV is fully cached for any token and the input hidden state is computed online layer-by-layer at negligible cost. In a hybrid stack, linear layers store only the per-request recurrent state, blocking non-final tokens from passing through the full-attention layers above.

Obtaining the non-final recurrent state to continue token $i$’s forward pass leaves only two options: (a) store per-token recurrent states during prefill—each token requires $S_i^{(\ell)} \in \mathbb{R}^{d_k \times d_v}$, which is $d_k d_v / (d_k + d_v)$ times larger than full-attention KV (64× at $d_k = d_v = 128$), not only erasing linear attention’s storage advantage but also inflating total overhead; or (b) forward-recurse from the zero initial state—obtaining $S_{i-1}^{(\ell)}$ requires $i - 1$ recurrence steps from $S_0$, so recomputing a single token degrades to re-running all preceding tokens, eliminating the caching benefit entirely. Neither option is acceptable.

We therefore ask: is the ability to recompute an _arbitrary_ token truly necessary? As a diagnostic, we run Qwen3.5-35B-A3B on a prompt composed of a system prompt, three retrieved segments, and a query, under two conditions: Full Recompute, which sees the complete cross-segment context, and Naive Splice, which splices KV caches from segments prefilled independently. To identify which tokens are most important to recompute, we compare three deviation metrics from prior work: attention scores [41, 58], KV deviations [22, 51], and attention-weighted KV deviations [44]. Fig. 3 shows an example at layer 7, head 0: deviation concentrates heavily at the beginning of each reused segment, while the rest remains largely unaffected. The head-side deviation is due to the intra-segment attention sink, consistent with prior observations in pure full-attention stacks [9, 42], and, as we show, persists in hybrid stacks. The locality shows that the correction scope need not span the entire segment—a small constant window anchored at each segment beginning suffices.

**Figure 3.** Deviations between Full Recompute and Naive Splice for Qwen3.5-35B-A3B layer 7, head 0.

**_Insight 2._** Deviation in full-attention layers concentrates more at segment beginnings than in the rest of the segment. Recomputing only a small window at each beginning therefore suffices—eliminating the need for per-token state storage or full-segment recurrence.

**Figure 4.** (a) Cache-miss prefill under existing systems; (b) Parallel execution enabled by PIC’s segment self-containment.

### 3.3 Existing PIC systems do not exploit segment-level self-containment

In RAG and agentic workloads, cache hits presuppose that a segment has been seen before, yet cache misses are unavoidable in practice—document corpora update continuously, and low-frequency documents are evicted under cache capacity limits. To accelerate long prefills, current serving systems apply _intra-instance_ parallelism as the standard approach: tensor parallelism [34] splits matrix operations across devices, and sequence parallelism [17] distributes tokens within a single forward pass. Yet these strategies offer diminishing returns at scale. On our 8×H20 node (NVLink, 900 GB/s per GPU), prefilling a 100k-token request on Qwen3.5-35B-A3B takes 45.34 s with TP-1 and still 17.74 s with TP-8, far beyond the interactive SLO.

The bottleneck is architectural. For a request containing $n$ cold segments of $|C|$ tokens each, existing prefix caching and PIC systems treat the entire prompt as monolithic and prefill all cold segments on one instance, with TTFT growing as $O(n \cdot |C|)$. Intra-instance parallelism strategies accelerate this pass but cannot scale out efficiently. Long cold requests therefore remain the primary source of tail latency under both existing PDC and PIC systems.

In fact, PIC has already granted each segment self-containment: its prefill result is determined solely by its internal tokens, independent of other segments. This self-containment is precisely what licenses _inter-instance_ parallelism (Fig. 4)—dispatching $n$ cold segments to $m$ instances simultaneously and assembling the results at a combine worker reduces TTFT from $O(n \cdot |C|)$ to $O(\lceil n/m \rceil \cdot |C| + c)$, where $c$ is the bounded combine overhead. Yet no existing PIC system provides such a distributed cold-prefill mechanism.

**_Insight 3._** PIC renders each segment’s prefill self-contained—each segment can be prefilled from its own tokens independently. Cold segments of a single request can therefore be dispatched to separate instances in parallel, turning long cold requests into an accelerable workload.

**Figure 5.** Hypic architecture.

## 4 Hypic Design

### 4.1 Overview

Hypic consists of three core components: the _Hypic Router_, the _Hypic Store_, and the _Hypic Assembler_. Fig. 5 shows the overall architecture and the end-to-end path of a single request. When a request arrives, the Hypic Router splits it into a sequence of segments along application-provided segment boundaries (e.g., document separators in a RAG template, turn boundaries in an agent trace), and queries the Hypic Store to determine each segment’s hit status. The router picks a _combine worker_ among idle inference instances for this request, and dispatches the miss segments to multiple _scatter workers_ for parallel prefill. Each scatter worker computes the linear-attention tuple—the _segment-cumulative transition operator_ and the _zero-start end-state_—and the segment-local full-attention KV, then transfers the cache to the combine worker (§4.4). Once all segments are ready, the Hypic Assembler on the combine worker constructs the request’s running state—composing per-segment states in constant time at linear-attention layers via the cached transitions (§4.2), and recomputing the seam window to repair cross-segment attention at full-attention layers (§4.3).

The Hypic Store is a per-instance cache pool partitioned into a _public pool_ and a _private pool_. The public pool holds segment-granularity linear-attention and full-attention cache, shared across requests and instances. The private pool holds per-request assembled running state, used exclusively by the owning request’s decode phase.

### 4.2 State composition with cached transitions

**Cached transitions and composition law.** As described in §3.1, naive linear-attention PIC fails because it omits the _segment-cumulative transition operator_—a quantity computed as a transient intermediate at every recurrence step yet never persisted by current serving systems. To address this, Hypic caches not only the _zero-start end-state $S_{C|0}$_ of segment $C$, but also the _segment-cumulative transition operator $T_C$_ at first prefill, forming a binary cache tuple $(T_C, S_{C|0})$ per segment. On a cache hit, Hypic recombines cached tuples with an arbitrary prefix state via the composition law: given a prefix end-state $S_S$ and $n$ suffix segments $C_1, \ldots, C_n$, we have

$$
S_{S C_1 \cdots C_n} = \left(\prod_{i=n}^{1} T_{C_i}\right) S_S + \sum_{i=1}^{n} \left(\prod_{j=n}^{i+1} T_{C_j}\right) S_{C_i|0}, \tag{6}
$$

where $\prod_{i=n}^{1} T_{C_i} \triangleq T_{C_n} \cdot \cdots \cdot T_{C_1}$. Fig. 6 illustrates state composition with cached transitions for a two-segment example.

**Figure 6.** Linear-attention state composition with cached transitions. Each segment caches the tuple $(T_C, S_{C|0})$ at first prefill; at reuse time Hypic composes the prefix end-state and the cached tuples via Equation (6).

**Overhead analysis.** We further analyze the storage and compute overhead of storing, accumulating, and applying $T_C$. As noted in §2.2, the transition operator $T_i$ differs across model variants, so the storage compressibility and computational complexity of the segment-cumulative $T_C$ vary accordingly. Tab. 3 lists the stored object and its cost for each variant.

In terms of storage, the scalar family has $T_C = \gamma^{|C|} I$ or $T_C = (\prod_t a_t) I$, so only one scalar needs to be cached. The diagonal family has $T_C = \operatorname{diag}(\prod_t g_t)$ and can be compressed to the diagonal vector $\prod_t g_t \in \mathbb{R}^{d_k}$. The dense family introduces a low-rank outer-product term $I - \beta k k^\top$—the iterated product is no longer low-rank and must be cached as a dense matrix $\in \mathbb{R}^{d_k \times d_k}$. Even for the dense family, $T_C$ stays far below full-attention KV cache (§2.2).

At cache time, accumulating $T_C$ is folded into the first segment prefill: scalar and diagonal families accumulate it online in $O(|C|)$ and $O(|C| d_k)$ time, while dense families exploit the low-rank outer-product form of each $T_i$ to accumulate it in $O(|C| d_k^2)$ time. We quantify this accumulation overhead in §6.3.

| Family | Variant | $T_C$ closed form | Stored as | Storage cost | Accumulate cost | Apply cost |
|---|---|---|---|---|---|---|
| Scalar | RetNet [36] | $\gamma^{|C|} I$ | $\gamma^{|C|}$ | 2 B | $O(\lvert C\rvert)$ | $O(d_k d_v)$ |
| | Lightning-2 [31] | $\gamma^{|C|} I$ | $\gamma^{|C|}$ | 2 B | $O(\lvert C\rvert)$ | $O(d_k d_v)$ |
| | Mamba2 [5] | $\prod_t a_t I$ | $\prod_t a_t$ | 2 B | $O(\lvert C\rvert)$ | $O(d_k d_v)$ |
| Diagonal | GLA [47] | $\operatorname{diag}(\prod_t g_t)$ | $\prod_t g_t \in \mathbb{R}^{d_k}$ | 256 B | $O(\lvert C\rvert d_k)$ | $O(d_k d_v)$ |
| Dense | DeltaNet [48] | $\prod_t (I - \beta_t k_t k_t^\top)$ | $T_C \in \mathbb{R}^{d_k \times d_k}$ | 32 KB | $O(\lvert C\rvert d_k^2)$ | $O(d_k^2 d_v)$ |
| | GDN [46] | $\prod_t g_t \cdot \prod_t (I - \beta_t k_t k_t^\top)$ | $T_C \in \mathbb{R}^{d_k \times d_k}$ | 32 KB | $O(\lvert C\rvert d_k^2)$ | $O(d_k^2 d_v)$ |
| | KDA [15] | $\prod_t \left((I - \beta_t k_t k_t^\top) \operatorname{diag}(g_t)\right)$ | $T_C \in \mathbb{R}^{d_k \times d_k}$ | 32 KB | $O(\lvert C\rvert d_k^2)$ | $O(d_k^2 d_v)$ |

**Table 3.** Per-segment $T_C$ storage and compute cost by variant, at $d_k = d_v = 128$, FP16, per head per layer. Accumulate cost is the complexity of constructing $T_C$ during first segment prefill. Apply cost is the complexity of computing $T_C \cdot S$ at reuse time.

At reuse time, applying $T_C$ to an existing state $S$ costs $O(d_k d_v)$ for scalar and diagonal families, as both reduce to element-wise scaling of $S \in \mathbb{R}^{d_k \times d_v}$. The dense family requires a full matrix–matrix multiply at $O(d_k^2 d_v)$, a modest increase but still independent of segment length $|C|$.

**State cache management.** As shown in Fig. 5, Hypic partitions the cache into two independently managed pools, as the stored objects and their usage patterns differ fundamentally. The public pool stores the per-segment zero-start end-state $S_{C|0}$ and the segment-cumulative transition operator $T_C$, which are both required for state composition and shared across requests. The private pool stores only the per-request _running state_—the fully composed state that incorporates all prefix information and drives the subsequent decode phase—without $T_C$, since composition is complete and decode reads only $S$. Each pool maintains an independent capacity budget and follows a Least-Recently-Used (LRU) eviction policy.

Private cache is exclusively owned by a single request, yet it is not released immediately after decode completes: in multi-turn dialogue and iterative agent calls, successive requests from the same session can reuse it directly via prefix caching. On new requests, Hypic first looks up the private pool for a prefix hit, and then queries the public pool for PIC hits on the remaining segments. This design ensures that position-dependent and position-independent caching coexist as complementary reuse paths, rather than one supplanting the other.

**System-level memory footprint.** For Qwen3.5-35B-A3B, the dense transitions across all 30 linear-attention layers occupy 31.4 MB per segment, the same size as one per-request running state and over 85× smaller than the 2.68 GB of KV across its 10 full-attention layers at 128k context. At 128k split into 32 segments of 4k tokens, dense transitions account for approximately 13.6% of the combined public- and private-pool footprint, and this fraction is substantially smaller for scalar and diagonal transitions. For heavy-concurrency case, $T_C$ lives in the public pool as one copy per unique segment shared across all requests, so concurrent load adds only the private-pool running state and never $T_C$—the 13.6% share above does not grow with concurrency. To limit the memory and network overhead of very short segments, Hypic exposes a configurable admission-length threshold: shorter segments are not stored or scattered (§4.4) but reused via prefix caching or recomputed on demand.

**Causal convolution state warm-up.** Some models (e.g., Qwen3.5 [32]) prepend a causal conv1d to the QKV projection, requiring the preceding $k - 1$ tokens’ hidden states as input. Hypic caches the trailing conv state alongside $(T_C, S_{C|0})$ and excludes each segment’s leading $k - 1$ tokens from the $T_C$ and $S_{C|0}$ accumulation. At reuse time, the leading $k - 1$ tokens of $C_i$ are recomputed with $C_{i-1}$’s trailing tokens as conv input to warm up the conv state, then composed into the running state via Equation (6).

**State RoPE re-rotation.** Some models with a scalar transition operator (e.g., Ring-linear-2.0 [21]) apply Rotary Position Embedding (RoPE) [35] to $K$ inside the linear layer. Because $T_i = \gamma I$ commutes with any rotation matrix, the RoPE property $R(a + b) = R(a) R(b)$ yields, for any two start positions $a$ and $b$, the exact relation

$$
S_{C|b} = R(b - a) S_{C|a}. \tag{7}
$$

At cache time, Hypic stores the zero-start end-state $S_{C|0}$ in the public pool. At reuse time, Hypic replaces each $S_{C_i|0}$ in Equation (6) with $R(p_i) S_{C_i|0}$ before the prefix $T$-products act, where $p_i$ is segment $C_i$’s global start position in the spliced sequence.

**Fidelity analysis.** We measure the fidelity of Hypic’s linear-attention composition on Qwen3.5-35B-A3B [32] and Ring-flash-linear-2.0 [21]. We split a HotpotQA prompt into two 536-token segments and a 24-token query, independently compute each segment’s zero-start end-state $S_{C_i|0}$ and segment-cumulative transition operator $T_{C_i}$ using FP64 GPU arithmetic, then compose the full-prompt running state via Equation (6). Compared against a single-pass full recompute, the composed state matches to 1.55×10<sup>−15</sup> and 1.60×10<sup>−15</sup> in relative $L_2$ error for Qwen and Ring, respectively, at layer 0. Our composition law eliminates the structural error of naive addition, enabling algebraically exact state reuse under the same input hidden state. End-to-end error can still arise in deeper layers because the input hidden states differ from full recompute. We quantify the drift in §6.3.

**Figure 7.** Seam-window recomputation. Hypic excludes the first $w$ tokens of each interior segment from the cached KV and recomputes them under the assembled prefix at reuse time.

### 4.3 Full attention alignment with seam windows

As discussed in §3.2, full-attention PIC does not transfer directly to the hybrid stack, while the concentration of attention deviation at segment beginnings opens an opportunity to restore cross-segment attention without heavy compute or storage. As shown in Fig. 7, for each interior segment, Hypic designates its first $w$ tokens as a recomputation region, which we call the _seam window_.

**Seam-window recomputation at full-attention layers.** At cache time, Hypic runs full attention over every token in each segment but caches only the reusable suffix KV for interior segments—the first $w$ tokens are left uncached, since they are guaranteed to be recomputed at reuse time. At reuse time, the seam window accesses all cached KV through the causal mask, thereby reducing the boundary attention deviation identified in §3.2.

The two boundary segments of a request are handled specially. The leading segment is typically the system prompt, which has no left neighbor and always anchors at position 0, so no cross-segment deviation needs repair and Hypic caches it in full without seam exclusion. The trailing segment is the user query, whose prefix varies per request and which must attend to every preceding token, so Hypic computes it end-to-end rather than caching.

In practice $w$ is small—we use $w = 8$ as the default. Since segment lengths in compositional workloads are typically larger than 512 tokens, the seam covers only a negligible fraction of each segment and the recompute overhead is bounded. We confirm that this width is sufficient to keep task accuracy within an acceptable envelope in §6.4.

**Figure 8.** Seam propagation through linear-attention layers. Hypic recomputes each interior segment’s seam window on the fly, inserting its $T$ and $S$ into the composition law to advance the running state while forwarding per-token outputs to the layer above.

**Seam propagation through linear-attention layers.** Supporting seam-window KV recomputation also requires the linear-attention layers to forward-propagate individual seam tokens, rather than only composing the running state—otherwise the full-attention layers above would have no per-token input hidden state to recompute the seam KV from.

As shown in Fig. 8, Hypic excludes the first $w$ tokens of each interior segment from the $T_C$ and $S_{C|0}$ accumulation at cache time, and at reuse time computes the seam window’s own $T$ and $S$ on the fly, applying the composition law (Equation (6)) to both advance the running state and emit each seam token’s per-layer output for the next layer above. When the model also has a causal convolution (§4.2), $w \ge k - 1$ guarantees the seam recompute itself warms up the boundary conv state—the two mechanisms unify without additional cost.

**RoPE adjustment and KV cache management.** Following prior PIC work [26, 40, 52, 58], Hypic re-rotates cached $K$ at reuse time—$V$ is RoPE-independent, $Q$ is regenerated from the running hidden state, and seam tokens are recomputed rather than retrieved, so only cached $K$ requires re-rotation. By $R(a + b) = R(a) R(b)$, moving a cached key from start $a$ to start $b$ reduces to one left-multiplication:

$$
K_b = R(b - a) K_a. \tag{8}
$$

Cached KV is managed using the same two-pool layout illustrated in §4.2. Each segment caches $K$ under local (0-based) positions and $V$ as-is in the public pool, making both reusable by any hitting request regardless of prefix; on a cache hit, Hypic rotates the 0-based $K$ to the segment’s global position in the current request and writes the result into private slots for subsequent decoding. This per-request duplication of $K$ is necessary rather than wasteful: the same cached segment hit by multiple concurrent requests sits at a different global position in each, so a single rotated copy cannot be shared.

### 4.4 Cache-miss acceleration with segment parallelism

**Two-phase segment parallelism.** As §3.3 established, PIC has already granted each segment self-containment, which licenses _inter-instance_ parallelism on cold prefill—a lever neither PDC nor prior PIC systems have exploited, leaving long cold requests on the $O(n \cdot |C|)$ path. Hypic introduces _segment parallelism_, an inter-instance scheme scoped to the prefill stage that decomposes each cache-miss prefill into a two-phase task—_scatter_ and _combine_ (Fig. 9).

**Figure 9.** Accelerate long cold requests with segment parallelism. The Hypic Router probes hit status for each segment (Seg 1, 3 hit; Seg 2, 4, 5 miss), LPT-dispatches the miss segments across the worker pool (Seg 2 and 4 to Worker 2; Seg 5 to Worker 3), and designates Worker 1 as the combine worker, which streams in cache from peers and assembles the running state.

In the scatter phase, when a PIC request arrives, the router decomposes it, looks up each segment in the global cache index, and dispatches only the cold segments in parallel to multiple scatter workers—each worker prefills its segment from scratch, yielding the linear-attention tuple $(T_C, S_{C|0})$ together with the segment-local full-attention KV. In the combine phase, the combine worker fetches hit-segment caches from peers holding a copy and collects miss-segment outputs from the dispatched workers, then composes the per-segment states into a single running state via the cached transitions (§4.2) and recomputes the seam-window tokens to repair full-attention alignment (§4.3). Once prefill completes, the assembled cache is forwarded to the decode worker along the normal prefill–decode disaggregation path [29, 30, 57]. To prevent replicas from proliferating, Hypic evicts copies transferred from other nodes rather than those produced by local prefill.

Segment parallelism reduces cold-prefill latency from $O(n \cdot |C|)$ to $O(\lceil n/m \rceil \cdot |C| + c)$, but two effects still determine the realized latency: load imbalance across scatter workers and transfer-induced stalls at the combine worker.

**Load-balance policy.** Since segment lengths are uneven, overall prefill latency is bounded by the slowest worker—a classical load-balancing problem over the cold subset. Let $\mathrm{C} = \{C_1, \ldots, C_n\}$ be the cold segments of the request with token counts $|C_i|$, and $\mathrm{W} = \{w_1, \ldots, w_m\}$ the available workers. For an assignment $a : \mathrm{C} \to \mathrm{W}$, Hypic minimizes the heaviest worker’s token load:

$$
\min_{a} \max_{w \in \mathrm{W}} \sum_{C_i : a(C_i) = w} |C_i|. \tag{9}
$$

Hypic solves this with the Longest-Processing-Time-first (LPT) greedy heuristic: traverse $\mathrm{C}$ in descending order of $|C_i|$ and assign each segment to the worker with the smallest accumulated token count.

**Pipelining computation and transfer.** Default serving stacks batch co-located requests to maximize compute utilization, but the same batching habit applied to segment parallelism would have each worker ship its segments only after the last one finishes, leaving the combine worker stalled on a synchronized burst. Hypic instead finalizes one segment at a time and issues its transfer immediately, overlapping it with the next segment’s compute. For sufficiently large segments (≥ 1024 tokens), per-segment dispatch preserves kernel efficiency while flattening the transfer burst.

**Orthogonality to intra-instance parallelism.** _Inter-instance_ parallelism partitions a request across instances with PIC, while _intra-instance_ parallelism accelerates the forward pass within a single instance. The two levers act on disjoint axes and compose without modification: each instance still runs under its intra-instance parallel configuration, and inter-instance parallelism only changes how the router assigns segments across instances. A request therefore enjoys both effects multiplicatively—segment dispatch shortens the segment-level critical path, while intra-instance parallelism reduces per-segment prefill latency. Segment parallelism is most useful when intra-instance parallelism has saturated, enabling the system to scale out further across instances.

## 5 Implementation

We implement Hypic on SGLang [56] with 14k lines of Python and Triton code.

**Serving interfaces.** Following prior work [51], Hypic treats any request containing the PIC_SEPARATOR marker as PIC-enabled and uses the marker to delimit segments. split_and_tokenize(text, separator) splits the prompt and tokenizes each segment independently, and match(req) hashes each segment by its token ids and returns the matched cache entries. To warm up a segment for future requests, applications simply issue it wrapped between two PIC_SEPARATOR markers—the segment is then resident in the serving instance and immediately available for reuse.

**Routing and transfer.** Hypic extends sglang_router with a segment-level hit-status probe and an LPT assigner, and transports both hit-segment caches and miss-segment outputs over NIXL [28]. The combine worker pre-allocates slots for every segment of the request up front and ships the slot handles to the assigned scatter workers. Each scatter worker issues the transfer as a non-blocking, one-sided GPUDirect RDMA write, overlapping the next segment’s computation with the copy.

**State construction.** Hypic derives both $S_{C|0}$ and $T_C$ from the same recurrence $S_i = T_i S_{i-1} + u_i$ by invoking the FLA [49] kernel twice on the miss-segment batch. The first invocation yields $S_{C|0}$ with $S_0 = 0$, while the second yields $T_C$ with $S_0 = I$ and $u_t$ zeroed, since $(\prod_t T_t) I = T_C$.

## 6 Evaluation

### 6.1 Setup

**Hardware.** We run all experiments on a node with 8×NVIDIA H20-3e GPUs, each with 141 GB HBM and fully connected by 18-link NVLink, dual-socket Intel Xeon 6759PC totaling 120 physical cores, 2 TB DDR5 DRAM, and six Mellanox ConnectX RDMA NICs at 200 Gbps HDR and 400 Gbps NDR.

**Models.** We evaluate four production hybrid-attention model configurations spanning both ends of Tab. 3: Ring-mini-linear-2.0 and Ring-flash-linear-2.0 [21], whose linear layers use scalar decay, and Qwen3.5-35B-A3B and Qwen3.5-122B-A10B [32], whose linear layers use a dense matrix transition. Qwen3.5, Ring-mini, and Ring-flash use linear-to-full-attention ratios of 3:1, 4:1, and 7:1, respectively.

**Workloads.** We evaluate Hypic on four public datasets and one production trace: **(W1) HotpotQA** [50] and **(W2) TriviaQA** [12], multi-hop and open-domain QA where each prompt concatenates retrieved evidence passages; **(W3) MultiNews** [7] and **(W4) GovReport** [10], document summarization with long segments and a high per-prompt segment count; and **(W5) Prod-RAG**, a production RAG trace from a major content platform that retrieves user-published notes to answer search queries (mean input 12k tokens, including a ∼2k-token system prompt), with bursty arrivals and heavy-tailed note popularity.

**Methods.** We compare four methods that bracket the design space: (i) **Full Recompute** [56]: no cache reuse; every prompt is prefilled from scratch—the upper bound on accuracy and the lower bound on speed. (ii) **Prefix Cache** [56]: standard PDC; reuses strict prefix matches only—what production systems run today on hybrid models. (iii) **Naive Addition**: the most direct PIC strawman for the hybrid stack; caches per-segment $S_{C|0}$ alone (without $T_C$) and reuses by addition, with no full-attention KV recompute—the structural lower bound on fidelity for any hybrid-attention PIC. (iv) **Hypic**: our full system, which composes cached linear-attention states with the segment-accumulated transition operator and recomputes an 8-token seam window at each segment beginning.

**Metrics.** We use the following metrics to evaluate serving performance and task accuracy. (i) **TTFT** measures the interval from request arrival to the first response token, capturing the user-perceived responsiveness of the service. (ii) **Throughput** is the processed tokens per second per GPU, capturing the aggregate serving capacity of the cluster. (iii) **F1** [33] is the token-level harmonic mean of precision and recall between the predicted and gold answers, used on the QA workloads (W1, W2). It ranges from 0 to 1 and penalizes both missing and spurious tokens. (iv) **ROUGE-L** [20] is the longest-common-subsequence overlap between the model output and the reference, used on the summarization workloads (W3, W4). Higher values indicate more reference content preserved.

### 6.2 End-to-end performance

**Accuracy–TTFT tradeoff.** We first validate that Hypic reduces TTFT with minimal quality loss. Fig. 10 plots task accuracy against p50 TTFT across the four models and four datasets, with every segment pre-warmed. The latency gains are large and consistent: Hypic cuts p50 TTFT by 2.94× (2.97×, 3.79×, 4.67×) over Full Recompute and by 2.77× (2.85×, 3.32×, 4.05×) over Prefix Cache on Ring-mini (Ring-flash, Qwen3.5-35B, Qwen3.5-122B). They cost almost nothing in quality: averaged over all 16 cells, Hypic trails Full Recompute by just 1.71 points. On Qwen3.5 the composition is effectively lossless—Hypic actually edges ahead by 0.47 points on the 35B model and sits only 0.56 points behind on the 122B. The Ring models give up a little more, 3.44 and 3.29 points, but stay close. Naive Addition, by comparison, loses 66.9% of the Full Recompute score, as the composed state drifts too far to be usable without the cached transitions.

The Ring models degrade more, but this does not stem from less accurate state composition: their Lightning state composes even more accurately than Qwen3.5’s GDN state in the BF16 kernel (3.23 × 10<sup>−5</sup> versus 2.57 × 10<sup>−4</sup> relative error). In our experience, under similarly small composition errors, Ring’s MoE routing is more prone to expert flips, whereas Qwen3.5’s remains more stable.

**Figure 10.** Accuracy–TTFT tradeoff across four models and four datasets.

**TTFT and throughput under load.** We next turn to latency and throughput under a realistic load, replaying the Prod-RAG trace and rescaling its arrivals to sweep a range of QPS levels. We warm up the cache for 10 minutes so it reflects steady state, while cold misses still occur from ongoing corpus churn and eviction. Fig. 11 reports p50 TTFT and peak per-GPU token throughput as QPS climbs. On the TTFT–QPS curve, at a common TTFT SLO of 1 s, Hypic raises the sustainable QPS by 1.85× (1.49×, 1.58×, 1.71×) over Prefix Cache and by 2.01× (1.98×, 2.55×, 3.65×) over Full Recompute on Ring-mini (Ring-flash, Qwen3.5-35B, Qwen3.5-122B), respectively. On the throughput–QPS curve, Hypic lifts the peak per-GPU token throughput by 1.50× (1.46×, 1.32×, 1.30×) over Prefix Cache and by 1.87× (1.89×, 1.88×, 1.86×) over Full Recompute on Ring-mini (Ring-flash, Qwen3.5-35B, Qwen3.5-122B), respectively.

**Figure 11.** P50 TTFT and per-GPU token throughput at various QPS on the Prod-RAG trace.

### 6.3 Linear-attention state composition

We further examine Equation (6) in §4.2 along three axes: (i) its scalability with context length and segment count at reuse time, (ii) the one-time overhead of constructing the cached tuple $(T_C, S_{C|0})$ at first prefill, and (iii) its deep-layer fidelity after the composed state propagates through every linear-attention layer.

**Scalability of state composition.** We probe scalability along two axes. First, holding the segment count at 4, we grow per-segment length from 1k to 4k tokens (total prompt ≈4k–16k). Full Recompute scales with the prompt, climbing from 0.141 s to 0.624 s, whereas Hypic barely moves—0.103 s to 0.127 s (Fig. 12(a)). The speedup accordingly widens from 1.37× at 4k tokens to 4.91× at 16k. Second, we hold per-segment length at 1k and grow the segment count $n$ from 4 to 16. Now each extra segment adds just 2.3 ms for Hypic versus 40.7 ms for Full Recompute, reaching a 4.80× speedup at $n = 16$ (Fig. 12(b)). That Hypic stays nearly flat in both sweeps is structural: composition is $O(n)$ in the segment count and independent of per-segment length $|C|$.

**Figure 12.** Linear-attention composition scaling: TTFT against (a) per-segment length at a fixed segment count of 4, and (b) segment count at a fixed per-segment length of 1k tokens.

**Construction overhead.** Composition is cheap at reuse time, but the cache is not free to build: at first prefill each miss segment must additionally accumulate $T_C$ and $S_{C|0}$ (§4.2). On Qwen3.5-35B-A3B—the dense-transition model with the heaviest $O(|C| d_k^2)$ accumulation (Tab. 3)—this construction adds only 5.2–6.7% over the main forward across 256–4k-token segments (Fig. 13), only a small fraction of the per-segment computation. Paid once per segment, it amortizes over every reuse.

**Figure 13.** Per-segment prefill time split into main forward and transition/state construction, across segment lengths on Qwen3.5-35B-A3B.

**Deep-layer fidelity.** Composition is algebraically exact when fed the same input hidden state (§4.2), but the inputs themselves diverge with depth: a segment prefilled in isolation sees a different deep-layer hidden state than it would inside the full prompt. We measure the mean state drift across all linear-attention layers on Qwen3.5-35B-A3B and Ring-flash using a HotpotQA prompt with two 536-token context chunks and a 24-token query. To keep full attention from muddying the picture, we disable every full-attention layer so the hidden state flows through linear layers alone, with everything else unchanged—per-segment end-states and transitions are computed independently, composed via Equation (6), and compared against Full Recompute.

As shown in Tab. 4, the drift remains small: 8.92% relative $L_2$ and 5.11<sup>◦</sup> for Qwen3.5-35B-A3B, and 8.69% and 4.98<sup>◦</sup> for Ring-flash—consistent with the small task-score losses in Fig. 10.

| Model | Relative $L_2$ | Angular error |
|---|---|---|
| Qwen3.5-35B-A3B | 8.92% | 5.11<sup>◦</sup> |
| Ring-flash | 8.69% | 4.98<sup>◦</sup> |

**Table 4.** Mean state drift of Hypic vs. Full Recompute across all linear-attention layers.

This residual is not a flaw in Equation (6), which is exact under identical inputs and already removes the structural error of Naive Addition. Rather, it arises from the inputs themselves: prefilling a segment in isolation discards the cross-segment context that Full Recompute folds into each $C_k$’s hidden state—a limitation every prior PIC system shares [9, 41, 51]. The cached $(T_C, S_{C|0})$ tuple is thus exact at layer 0 and becomes approximate in deeper layers.

### 6.4 Sensitivity of seam window width

We sweep $w \in \{4, 8, 16, 32, 64, 128\}$ across all four models and four datasets to characterize the quality–latency tradeoff and justify the $w = 8$ default from §4.3. As shown in Fig. 14, $w = 8$ achieves the highest mean task score (0.371), compared with 0.358 at $w = 4$ and 0.368 at $w = 16$, averaged across all 16 model–dataset cells. Its mean p50 TTFT is 0.158 s, only 1.3% higher than the fastest width ($w = 4$), whereas $w = 128$ provides no consistent quality gain and increases TTFT by 11.4%. We therefore use $w = 8$ as the default.

**Figure 14.** Seam-window sensitivity across four models and four datasets.

(a) Qwen3.5 models.

(b) Ring models.

### 6.5 Segment parallelism for cache-miss prefill

Finally, we stress the cold-miss path—no retrieved segment is cached—to see how well segment parallelism (SP), its LPT load balancer, and the computation–transfer pipeline hold up.

**Scalability and breakdown of segment parallelism.** We break TTFT into three parts—scatter forward (parallel per-segment prefill), comm (cache transfer), and combine forward (state composition plus seam recompute)—and track each as we scale out. The baseline is Full Recompute on a 32k-token prompt (evenly split into 8 segments) on a single TP-1 instance; Hypic runs the same prompt under segment parallelism with 2 to 8 prefill instances. Against the 2.83 s single-worker baseline, Hypic drops TTFT to 1.34 s, 0.82 s, and 0.49 s at 2, 4, and 8 workers—2.1×, 3.5×, and 5.7× (Fig. 15(a)). Most of the speedup comes from scatter prefill, whose latency falls from 1.21 s to 0.68 s to 0.36 s, yielding near-linear speedup as worker count increases. The other two stages stay flat and cheap: the pipeline holds cache transfer to 12–15 ms instead of a bursty flush, and combine stays near 120 ms, the same fast reuse we saw in §6.3.

**Figure 15.** Segment parallelism TTFT breakdown. (a) Scaling with the number of prefill workers. (b) Round-robin vs. LPT load balancing at four workers.

**Load-balance policy of segment parallelism.** We now isolate the LPT policy. Reusing the setup but splitting the 32k-token prompt into 8 _uneven_ segments, we compare one TP-1 baseline against four TP-1 workers under round-robin and under LPT. As Fig. 15(b) shows, round-robin is hostage to its slowest worker, landing at 1.26 s TTFT (2.4× over the single instance). LPT evens the load out, pulling the scatter forward from 1.10 s down to 0.69 s and total TTFT to 0.84 s—a 3.6× speedup. The comm and combine stages stay small either way, so the win comes purely from a shorter critical path rather than from shifting the bottleneck into transfer or composition.

**Figure 16.** Long-running cluster evaluation on Qwen3.5-35B-A3B under the Prod-RAG trace. (a) Median TTFT as offered load rises. (b) Request-level TTFT CDF at 6 QPS.

**Long-running cluster evaluation.** We next evaluate the complete 7-prefill/1-decode TP-1 service on Qwen3.5-35B-A3B, replaying the Prod-RAG trace at 6–30 QPS without cache warm-up and limiting each request to one output token to isolate prefill performance. We compare four configurations: (i) Prefix Cache with whole-request round-robin; (ii) Hypic w/o SP, also using whole-request round-robin; (iii) Hypic w/ SP-RR, dispatching cold segments using round-robin; (iv) Hypic w/ SP-LPT (the complete Hypic), dispatching cold segments using LPT.

Fig. 16 shows the P50 TTFT at 6–30 QPS and the TTFT CDF at 6 QPS. At 6 QPS, p95 TTFT is 0.89, 0.54, 0.35, and 0.30 s for Prefix Cache, Hypic w/o SP, Hypic w/ SP-RR, and Hypic w/ SP-LPT, respectively. The advantage of Hypic w/ SP-LPT is further amplified as QPS increases: at 30 QPS, the corresponding p50 TTFTs are 58.41, 11.52, 3.24, and 0.84 s. Thus state reuse raises the cache reuse, segment parallelism reduces the latency further, and LPT controls the remaining worker imbalance.

## 7 Conclusion

Hypic is the first serving system to deliver position-independent caching on hybrid-attention LLMs. It caches a segment-cumulative transition operator to compose linear-attention states in constant time, repairs full-attention layers with a small boundary seam window, and parallelizes cold prefill across workers by exploiting segment self-containment. Across four hybrid-attention models and five workloads, Hypic reduces TTFT by 3.25× on average, improves sustainable QPS by 1.66× at the same 1 s TTFT SLO, preserves task quality with an average 1.71-point gap from Full Recompute, and delivers a 5.7× cold-prefill speedup at 8 workers.

## Acknowledgments

This work was partially supported by the National Natural Science Foundation of China under Grant No. 625B2002. We would also like to thank the anonymous reviewers for their insightful comments and suggestions, which help improve the quality of this paper.

## References

- [1] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav Gulavani, Alexey Tumanov, and Ramachandran Ramjee. 2024. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_. USENIX Association, 117–134. https://www.usenix.org/conference/osdi24/presentation/agrawal

- [2] Yushi Bai, Xin Lv, Jiajie Zhang, Hongchang Lyu, Jiankai Tang, Zhidian Huang, Zhengxiao Du, Xiao Liu, Aohan Zeng, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. 2024. LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_. Association for Computational Linguistics, 3119–3137. doi:10.18653/v1/2024.acl-long.172

- [3] Ziyi Cao, Qingyi Si, Jingbin Zhang, and Bingquan Liu. 2026. Sparse Attention Across Multiple-Context KV Cache. _Proceedings of the AAAI Conference on Artificial Intelligence_ 40, 36 (2026), 30165–30173. doi:10.1609/aaai.v40i36.40266

- [4] Chuangtao Chen, Grace Li Zhang, Xunzhao Yin, Cheng Zhuo, Bing Li, and Ulf Schlichtmann. 2026. KV Packet: Recomputation-Free Context-Independent KV Caching for LLMs. _arXiv preprint arXiv:2604.13226_ (2026). https://arxiv.org/abs/2604.13226

- [5] Tri Dao and Albert Gu. 2024. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. In _Proceedings of the 41st International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 235)_. PMLR, 10041–10071. https://proceedings.mlr.press/v235/dao24a.html

- [6] Chuheng Du, Junyi Chen, Hanlin Tang, Kan Liu, Tao Lan, Lin Qu, Chaoyue Niu, Shengzhong Liu, Guihai Chen, and Fan Wu. 2026. C<sup>2</sup>KV: Compressed and Composable KV Cache Reuse for Efficient LLM Inference. In _Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2_. ACM, 991–1002. doi:10.1145/3770855.3817715

- [7] Alexander Fabbri, Irene Li, Tianwei She, Suyi Li, and Dragomir Radev. 2019. Multi-News: A Large-Scale Multi-Document Summarization Dataset and Abstractive Hierarchical Model. In _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics_. Association for Computational Linguistics, 1074–1084. doi:10.18653/v1/P19-1102

- [8] Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara, and Akiko Aizawa. 2020. Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps. In _Proceedings of the 28th International Conference on Computational Linguistics_. International Committee on Computational Linguistics, 6609–6625. doi:10.18653/v1/2020.coling-main.580

- [9] Junhao Hu, Wenrui Huang, Weidong Wang, Haoyi Wang, Tiancheng Hu, Zhang Qin, Hao Feng, Xusheng Chen, Yizhou Shan, and Tao Xie. 2025. EPIC: Efficient Position-Independent Caching for Serving Large Language Models. In _Proceedings of the 42nd International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 267)_. PMLR, 24391–24402. https://proceedings.mlr.press/v267/hu25j.html

- [10] Luyang Huang, Shuyang Cao, Nikolaus Parulian, Heng Ji, and Lu Wang. 2021. Efficient Attentions for Long Document Summarization. In _Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies_. Association for Computational Linguistics, 1419–1436. doi:10.18653/v1/2021.naacl-main.112

- [11] Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. 2024. SWE-bench: Can Language Models Resolve Real-world GitHub Issues?. In _International Conference on Learning Representations_, Vol. 2024. 54107–54157. https://proceedings.iclr.cc/paper_files/paper/2024/hash/edac78c3e300629acfe6cbe9ca88fb84-Abstract-Conference.html

- [12] Mandar Joshi, Eunsol Choi, Daniel Weld, and Luke Zettlemoyer. 2017. TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension. In _Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_. Association for Computational Linguistics, 1601–1611. doi:10.18653/v1/P17-1147

- [13] Jordan Juravsky, Bradley Brown, Ryan Ehrlich, Daniel Y. Fu, Christopher Ré, and Azalia Mirhoseini. 2024. Hydragen: High-Throughput LLM Inference with Shared Prefixes. _arXiv preprint arXiv:2402.05099_ (2024). https://arxiv.org/abs/2402.05099

- [14] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. 2020. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. In _Proceedings of the 37th International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 119)_. PMLR, 5156–5165. https://proceedings.mlr.press/v119/katharopoulos20a.html

- [15] Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, Dehao Zhang, Yizhi Zhang, T. Y. Liu, Haiming Wang, Shengjun Fang, Weiran He, Shaowei Liu, Yiwei Li, Jianlin Su, Jiezhong Qiu, Bo Pang, Junjie Yan, Zhejun Jiang, Weixiao Huang, Bohong Yin, Jiacheng You, Chu Wei, Zhengtao Wang, Chao Hong, Yutian Chen, Guanduo Chen, Yucheng Wang, Huabin Zheng, Feng Wang, Yibo Liu, Mengnan Dong, Zheng Zhang, Siyuan Pan, Wenhao Wu, Yuhao Wu, Longyu Guan, Jiawen Tao, Guohong Fu, Xinran Xu, Yuzhi Wang, Guokun Lai, Yuxin Wu, Xinyu Zhou, Zhilin Yang, and Yulun Du. 2025. Kimi Linear: An Expressive, Efficient Attention Architecture. _arXiv preprint arXiv:2510.26692_ (2025). https://arxiv.org/abs/2510.26692

- [16] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_. ACM, 611–626. doi:10.1145/3600006.3613165

- [17] Shenggui Li, Fuzhao Xue, Chaitanya Baranwal, Yongbin Li, and Yang You. 2023. Sequence Parallelism: Long Sequence Training from System Perspective. In _Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_. Association for Computational Linguistics, 2391–2404. doi:10.18653/v1/2023.acl-long.134

- [18] Qingyuan Liang, Zeyu Sun, Qihao Zhu, Junhao Hu, Yifan Zhao, Yizhou Chen, Mingxuan Zhu, Guoqing Wang, and Lu Zhang. 2025. Directional Diffusion-Style Code Editing Pre-Training. _IEEE Transactions on Software Engineering_ 51, 9 (2025), 2583–2600. doi:10.1109/tse.2025.3592841

- [19] Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avashalom Manevich, Nir Ratner, Noam Rozen, Erez Shwartz, Mor Zusman, and Yoav Shoham. 2024. Jamba: A Hybrid Transformer-Mamba Language Model. _arXiv preprint arXiv:2403.19887_ (2024). https://arxiv.org/abs/2403.19887

- [20] Chin-Yew Lin. 2004. ROUGE: A Package for Automatic Evaluation of Summaries. In _Text Summarization Branches Out_. Association for Computational Linguistics, 74–81. https://aclanthology.org/W04-1013/

- [21] Ling Team, Bin Han, Caizhi Tang, Chen Liang, Donghao Zhang, Fan Yuan, Feng Zhu, Jie Gao, Jingyu Hu, Longfei Li, Meng Li, Mingyang Zhang, Peijie Jiang, Peng Jiao, Qian Zhao, Qingyuan Yang, Wenbo Shen, Xinxing Yang, Yalin Zhang, Yankun Ren, Yao Zhao, Yibo Cao, Yixuan Sun, Yue Zhang, Yuchen Fang, Zibin Lin, Zixuan Cheng, and Jun Zhou. 2025. Every Attention Matters: An Efficient Hybrid Architecture for Long-Context Reasoning. _arXiv preprint arXiv:2510.19338_ (2025). https://arxiv.org/abs/2510.19338

- [22] Yang Liu, Yunfei Gu, Liqiang Zhang, Chentao Wu, Guangtao Xue, Jie Li, Minyi Guo, Junhao Hu, and Jie Meng. 2026. CacheSlide: Unlocking Cross Position-Aware KV Cache Reuse for Accelerating LLM Serving. In _24th USENIX Conference on File and Storage Technologies (FAST 26)_. USENIX Association, 83–99. https://www.usenix.org/conference/fast26/presentation/liu-yang

- [23] Yuchen Liu, Junhao Hu, Yingdi Shan, Ge Li, Yanzhen Zou, Yihong Dong, and Tao Xie. 2025. LLMigrate: Transforming "Lazy" Large Language Models into Efficient Source Code Migrators. _arXiv preprint arXiv:2503.23791_ (2025). https://arxiv.org/abs/2503.23791

- [24] Yang Liu, Zhaokai Luo, Huayi Jin, Zhiyong Wang, Ruozhou He, Boyu Wang, Guanjie Chen, Yifei Liu, Tao Xie, and Junhao Hu. 2026. RedKnot: Efficient Long-Context LLM Serving with Head-Aware KV Reuse and SegPagedAttention. _arXiv preprint arXiv:2606.06256_ (2026). https://arxiv.org/abs/2606.06256

- [25] Songshuo Lu, Hua Wang, Yutian Rong, Zhi Chen, and Yaohua Tang. 2025. TurboRAG: Accelerating Retrieval-Augmented Generation with Precomputed KV Caches for Chunked Text. In _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing_. Association for Computational Linguistics, 6588–6601. doi:10.18653/v1/2025.emnlp-main.334

- [26] Dongyang Ma, Yan Wang, and Tian Lan. 2025. Block-Attention for Efficient Prefilling. In _International Conference on Learning Representations_, Vol. 2025. 63774–63788. https://proceedings.iclr.cc/paper_files/paper/2025/hash/a03037317560b8c5f2fb4b6466d4c439-Abstract-Conference.html

- [27] MiniMax, Aili Chen, Aonian Li, Bangwei Gong, Binyang Jiang, Bo Fei, Bo Yang, Boji Shan, Changqing Yu, Chao Wang, Cheng Zhu, Chengjun Xiao, Chengyu Du, Chi Zhang, Chu Qiao, Chunhao Zhang, Chunhui Du, Congchao Guo, Da Chen, Deming Ding, Dianjun Sun, Dong Li, Enwei Jiao, Haigang Zhou, Haimo Zhang, Han Ding, Haohai Sun, Haoyu Feng, Huaiguang Cai, Haichao Zhu, Jian Sun, Jiaqi Zhuang, Jiaren Cai, Jiayuan Song, Jin Zhu, Jingyang Li, Jinhao Tian, Jinli Liu, Junhao Xu, Junjie Yan, Junteng Liu, Junxian He, Kaiyi Feng, Ke Yang, Kecheng Xiao, Le Han, Leyang Wang, Lianfei Yu, Liheng Feng, Lin Li, Lin Zheng, Linge Du, Lingyu Yang, Lunbin Zeng, Minghui Yu, Mingliang Tao, Mingyuan Chi, Mozhi Zhang, Mujie Lin, Nan Hu, Nongyu Di, Peng Gao, Pengfei Li, Pengyu Zhao, Qibing Ren, Qidi Xu, Qile Li, Qin Wang, Rong Tian, Ruitao Leng, Shaoxiang Chen, Shaoyu Chen, Shengmin Shi, Shitong Weng, Shuchang Guan, Shuqi Yu, Sichen Li, Songquan Zhu, Tengfei Li, Tianchi Cai, Tianrun Liang, Weiyu Cheng, Weize Kong, Wenkai Li, Xiancai Chen, Xiangjun Song, Xiao Luo, Xiao Su, Xiaobo Li, Xiaodong Han, Xinzhu Hou, Xuan Lu, Xun Zou, Xuyang Shen, Yan Gong, Yan Ma, Yang Wang, Yiqi Shi, Yiran Zhong, Yonghong Duan, Yongxiang Fu, Yongyi Hu, Yu Gao, Yuanxiang Fan, Yufeng Yang, Yuhao Li, Yulin Hu, Yunan Huang, Yunji Li, Yunzhi Xu, Yuxin Mao, Yuxuan Shi, Yuze Wenren, Zehan Li, Zelin Li, Zhanxu Tian, Zhengmao Zhu, Zhenhua Fan, Zhenzhen Wu, Zhichao Xu, Zhihang Yu, Zhiheng Lyu, Zhuo Jiang, Zibo Gao, Zijia Wu, Zijian Song, and Zijun Sun. 2025. MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention. _arXiv preprint arXiv:2506.13585_ (2025). https://arxiv.org/abs/2506.13585

- [28] NVIDIA. 2026. NVIDIA Inference Xfer Library (NIXL). Software. https://github.com/ai-dynamo/nixl Accessed: 2026-10-08.

- [29] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient Generative LLM Inference Using Phase Splitting. In _2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_. IEEE, 118–132. doi:10.1109/isca59077.2024.00019

- [30] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. 2025. Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot. In _23rd USENIX Conference on File and Storage Technologies (FAST 25)_. USENIX Association, 155–170. https://www.usenix.org/conference/fast25/presentation/qin

- [31] Zhen Qin, Weigao Sun, Dong Li, Xuyang Shen, Weixuan Sun, and Yiran Zhong. 2024. Lightning Attention-2: A Free Lunch for Handling Unlimited Sequence Lengths in Large Language Models. _arXiv preprint arXiv:2401.04658_ (2024). https://arxiv.org/abs/2401.04658

- [32] Qwen Team. 2026. Qwen3.5: Towards Native Multimodal Agents. Qwen Technical Blog. https://qwen.ai/blog?id=qwen3.5 Accessed: 2026-10-08.

- [33] Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. 2016. SQuAD: 100,000+ Questions for Machine Comprehension of Text. In _Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing_. Association for Computational Linguistics, 2383–2392. doi:10.18653/v1/D16-1264

- [34] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. 2019. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. _arXiv preprint arXiv:1909.08053_ (2019). https://arxiv.org/abs/1909.08053

- [35] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. 2024. RoFormer: Enhanced transformer with Rotary Position Embedding. _Neurocomputing_ 568 (2024), 127063. doi:10.1016/j.neucom.2023.127063

- [36] Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, and Furu Wei. 2023. Retentive Network: A Successor to Transformer for Large Language Models. _arXiv preprint arXiv:2307.08621_ (2023). https://arxiv.org/abs/2307.08621

- [37] Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. 2022. MuSiQue: Multihop Questions via Single-hop Question Composition. _Transactions of the Association for Computational Linguistics_ 10 (2022), 539–554. doi:10.1162/tacl_a_00475

- [38] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is All you Need. In _Advances in Neural Information Processing Systems_, Vol. 30. Curran Associates, Inc. https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

- [39] Jiahao Wang, Weiyu Xie, Mingxing Zhang, Boxin Zhang, Jianwei Dong, Yuening Zhu, Chen Lin, Jingqi Tang, Yaochen Han, Zhiyuan Ai, Xianglin Chen, Yongwei Wu, and Congfeng Jiang. 2026. From Prefix Cache to Fusion RAG Cache: Accelerating LLM Inference in Retrieval-Augmented Generation. _Proceedings of the ACM on Management of Data_ 4, 1 (2026), 1–28. doi:10.1145/3786655

- [40] Qian Wang, Zahra Yousefijamarani, Morgan Lindsay Heisler, Rongzhi Gu, Xiaolong Bai, Yizhou Shan, Wei Zhang, Lan Wang, Ying Xiong, Yong Zhang, and Zhenan Fan. 2025. MEPIC: Memory Efficient Position Independent Caching for LLM Serving. _arXiv preprint arXiv:2512.16822_ (2025). https://arxiv.org/abs/2512.16822

- [41] Shihao Wang, Jiahao Chen, Yanqi Pan, Hao Huang, Yichen Hao, Xiangyu Zou, Wen Xia, Chongyang Qiu, Wentao Zhang, and Pengfei Wang. 2026. ProphetKV: User-Query-Driven Selective Recomputation for Efficient KV Cache Reuse in Retrieval-Augmented Generation. In _Proceedings of the 43rd International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 306)_. PMLR, 125415–125434. https://proceedings.mlr.press/v306/wang26y.html

- [42] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. 2024. Efficient Streaming Language Models with Attention Sinks. In _International Conference on Learning Representations_, Vol. 2024. 21875–21895. https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html

- [43] Bin Yang, Qiuyu Leng, Jun Zeng, and Zhenhua Wu. 2025. CacheClip: Accelerating RAG with Effective KV Cache Reuse. _arXiv preprint arXiv:2510.10129_ (2025). https://arxiv.org/abs/2510.10129

- [44] Huan Yang, Renji Zhang, Mingzhe Huang, Weijun Wang, Yin Tang, Yuanchun Li, Yunxin Liu, and Deyu Zhang. 2025. KVShare: An LLM Service System with Efficient and Effective Multi-Tenant KV Cache Reuse. _arXiv preprint arXiv:2503.16525_ (2025). https://arxiv.org/abs/2503.16525

- [45] Jingbo Yang, Bairu Hou, Wei Wei, Yujia Bao, and Shiyu Chang. 2025. KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse. In _Advances in Neural Information Processing Systems_, Vol. 38. Curran Associates, Inc., 133797–133824. doi:10.52202/085713-4461

- [46] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated Delta Networks: Improving Mamba2 with Delta Rule. In _International Conference on Learning Representations_, Vol. 2025. 29687–29707. https://proceedings.iclr.cc/paper_files/paper/2025/hash/4904fad153f6434a7bcf04465d4be2cc-Abstract-Conference.html

- [47] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. 2024. Gated Linear Attention Transformers with Hardware-Efficient Training. In _Proceedings of the 41st International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 235)_. PMLR, 56501–56523. https://proceedings.mlr.press/v235/yang24ab.html

- [48] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. 2024. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. In _Advances in Neural Information Processing Systems_, Vol. 37. Curran Associates, Inc., 115491–115522. doi:10.52202/079017-3668

- [49] Songlin Yang and Yu Zhang. 2024. FLA: A Triton-Based Library for Hardware-Efficient Implementations of Linear Attention Mechanism. Software. https://github.com/fla-org/flash-linear-attention Accessed: 2026-10-08.

- [50] Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, and Christopher D. Manning. 2018. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing_. Association for Computational Linguistics, 2369–2380. doi:10.18653/v1/D18-1259

- [51] Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, and Junchen Jiang. 2025. CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion. In _Proceedings of the Twentieth European Conference on Computer Systems_. ACM, 94–109. doi:10.1145/3689031.3696098

- [52] Hancheng Ye, Zhengqi Gao, Mingyuan Ma, Qinsi Wang, Yuzhe Fu, Ming-Yu Chung, Yueqian Lin, Zhijian Liu, Jianyi Zhang, Danyang Zhuo, and Yiran Chen. 2025. KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems. In _Advances in Neural Information Processing Systems_, Vol. 38. Curran Associates, Inc., 17882–17928. doi:10.52202/085713-0605

- [53] Lu Ye, Ze Tao, Yong Huang, and Yang Li. 2024. ChunkAttention: Efficient Self-Attention with Prefix-Aware KV Cache and Two-Phase Partition. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_. Association for Computational Linguistics, 11608–11620. doi:10.18653/v1/2024.acl-long.623

- [54] Qingfei Zhao, Ruobing Wang, Yukuo Cen, Daren Zha, Shicheng Tan, Yuxiao Dong, and Jie Tang. 2024. LongRAG: A Dual-Perspective Retrieval-Augmented Generation Paradigm for Long-Context Question Answering. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_. Association for Computational Linguistics, 22600–22632. doi:10.18653/v1/2024.emnlp-main.1259

- [55] Shiju Zhao, Junhao Hu, Jiaqi Zheng, and Guihai Chen. 2026. You Need an Encoder for Native Position-Independent Caching. _arXiv preprint arXiv:2602.01519_ (2026). https://arxiv.org/abs/2602.01519

- [56] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. SGLang: Efficient Execution of Structured Language Model Programs. In _Advances in Neural Information Processing Systems_, Vol. 37. Curran Associates, Inc., 62557–62583. doi:10.52202/079017-2000

- [57] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. 2024. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_. USENIX Association, 193–210. https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin

- [58] Yuechi Zhou, Yi Su, Jianxin Zhang, Juntao Li, Qingrong Xia, Zhefeng Wang, Xinyu Duan, and Baoxing Huai. 2025. _A_<sup>3</sup>: Attention-Aware Accurate KV Cache Fusion for Fast Large Language Model Serving. _arXiv preprint arXiv:2511.17560_ (2025). https://arxiv.org/abs/2511.17560
