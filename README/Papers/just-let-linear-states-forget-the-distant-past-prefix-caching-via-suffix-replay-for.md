# Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs

> **Paper metadata**
>
> - **Authors:** Yirui Liu, Ruoling Qi, Xuaner Wu, Yuxin Jin, Jian Chen, Penghang Liu, Yafei Huang, Jiawei Shao, Xuelong Li
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-09-27; revision 2026-12-15
> - **Identifier:** arXiv:2609.33477v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.33477v2)
> - **Ingest source:** `README/Papers/pdfs/just-let-linear-states-forget-the-distant-past-prefix-caching-via-suffix-replay-for.pdf` ([PDF](https://arxiv.org/pdf/2609.33477v2))
> - **Source SHA-256:** `e3612474d7d785065964783b95be611e3938f94a4586ca55c7a39dfdeb373d42`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

This work shares authors and a replay mechanism with Tail-Replay but has its own identifier and experiments. The reported benchmark scores are not an exact-state guarantee. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs](./tail-replay-escaping-the-curse-of-linear-attention-in-prefix-caching-for-hybrid-llms.md) — Compare reconstructing a segment with approximating an unavailable earlier state.
- [FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models](./frontierreplay-split-free-exact-prefix-caching-for-hybrid-language-models.md) — Compare reconstructing a segment with approximating an unavailable earlier state.
- **Papers:** [Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention](./cost-efficient-large-language-model-serving-for-multi-turn-conversations.md) — cited in references (arXiv:2403.19708)
- **Papers:** [LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs](./linearkv-one-cached-state-suffices-for-position-independent-caching-in-hybrid-llms.md) — cited in references (arXiv:2608.11231)
- **Papers:** [HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving](./hypic-position-independent-caching-for-hybrid-attention-llm-serving.md) — cited in references (arXiv:2607.01299)
- **Papers:** [Marconi: Prefix Caching for the Era of Hybrid LLMs](./marconi-prefix-caching-for-the-era-of-hybrid-llms.md) — cited in references (arXiv:2411.19379)
- **Papers:** [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](./sparse-prefix-caching-for-hybrid-and-recurrent-llm-serving.md) — cited in references (arXiv:2605.05219)
- **Papers:** [Preble: Efficient Distributed Prompt Scheduling for LLM Serving](./preble-efficient-distributed-prompt-scheduling-for-llm-serving.md) — cited in references (arXiv:2407.00023)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (arXiv:2312.07104)
- **Papers:** [Obligo: Serving Hybrid LLM Agents via Recovery Obligations](./obligo-serving-hybrid-llm-agents-via-recovery-obligations.md) — cites this paper (arXiv:2609.33477)
- **Papers:** [SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving](./sinkstate-on-the-fly-svd-of-recurrent-states-for-efficient-hybrid-llm-serving.md) — cites this paper (arXiv:2609.33477)

---

# Just Let Linear States Forget the Distant Past: Prefix Caching via SuffixReplay for Hybrid LLMs

Yirui Liu<sup>∗†</sup> yiruiliu926@gmail.com
Institute of Artificial Intelligence, China Telecom (TeleAI)
China

Ruoling Qi<sup>∗</sup> qiruoling760@sjtu.edu.cn
Shanghai Jiao Tong University, Institute of Artificial Intelligence, China Telecom (TeleAI)
China

Xuaner Wu<sup>∗</sup> xuanerwuu@gmail.com
Institute of Artificial Intelligence, China Telecom (TeleAI)
China

Yuxin Jin yuxinkim1007@gmail.com
Institute of Artificial Intelligence, China Telecom (TeleAI)
China

Jian Chen cjcobalt@icloud.com
Individual Researcher, United States

Penghang Liu penghangliu5365@gmail.com
Individual Researcher, United States

Yafei Huang huangyf24@mails.tsinghua.edu.cn
Tsinghua University, Institute of Artificial Intelligence, China Telecom (TeleAI)
China

Jiawei Shao shaojw2@chinatelecom.cn
Institute of Artificial Intelligence, China Telecom (TeleAI)
China

Xuelong Li<sup>†</sup> xuelong_li@ieee.org
Institute of Artificial Intelligence, China Telecom (TeleAI)
China

## Abstract

Hybrid LLMs interleave full-attention layers with linear-attention layers to reduce long-context inference cost, but this structure complicates prefix caching. Full-attention KV caches are token-addressable, whereas linear-attention layers maintain recurrent states that cannot be rolled back to arbitrary prefix boundaries. Existing systems materialize recurrent-state checkpoints, restricting prefix reuse to checkpoint-aligned positions.

We present SuffixReplay, to our knowledge the first prefix caching system that enables hybrid LLMs to reuse cached prefixes at every cache-supported page boundary without materializing recurrent-state checkpoints. Our key insight, reflected in the title, is to _just let linear states forget the distant past_ . Modern linear-attention mechanisms use recurrent decay and gating to attenuate the influence of sufficiently old inputs. Therefore, instead of storing a recurrent-state checkpoint at every possible prefix boundary, SuffixReplay approximates the state at a matched boundary by replaying only a recent suffix of the layer’s input hidden states, which we retain as anchors. At the algorithmic level, SuffixReplay combines layer-wise and token-wise anchor sparsity with a bounded replay budget to jointly control storage, computation, and quality. At the system level, it uses an independently managed anchor sidecar and a pipelined replay path to overlap anchor movement and state reconstruction with the native serving pipeline. We evaluate SuffixReplay on three hybrid LLMs: OLMo-Hybrid-7B, Qwen3.5-4B, and Qwen3.6-27B-FP8. Across these models, SuffixReplay retains 91.4–100% of full-prefill quality on average across LongBench and RULER, while using only 0.36–0.51× the amortized per-token storage of SGLang’s default 8192-token checkpoint cache. Integrated into SGLang, SuffixReplay reduces median TTFT by 15–70% on branching workloads, sustains 2.3–4.3× SGLang’s throughput when the working set exceeds HBM, and matches SGLang on high-hit continuation traffic.

∗Equal contribution.

†Corresponding authors.

## 1 Introduction

LLM applications have evolved from single-turn instruction-following assistants [19] to richer workloads such as multi-turn dialogue [41], retrieval-augmented generation [10], tool-using agents [39], and multi-agent workflows [5, 35]. These workloads bring longer contexts, repeated invocations, and higher concurrency, making serving efficiency an increasingly important practical concern. To address these pressures, model designers and system designers have pursued complementary solutions in their respective domains. At the model level, hybrid architectures [12, 15, 16, 18, 22–24, 40] combine full-attention (FA) layers with linear-attention layers, reducing the amount of quadratic FA computation required for long-context inference. At the serving level, prefix caching [3, 4, 37, 42] reuses shared prefixes across requests to avoid redundant prefill.



**Figure 1.** Prefix caching for FA-only and hybrid models.

Hybrid models and prefix caching are two complementary techniques. A natural question is whether they can be co-deployed to achieve greater overall serving efficiency. However, the standard prefix-caching abstraction is designed primarily for FA-only models and does not directly extend to hybrid architectures. In an FA model, the reusable state consists of token-indexed key-value (KV) caches, so the KV cache of a processed prefix can be retrieved and reused at the corresponding prefix boundary (Figure 1. a). In contrast, linear-attention layers summarize the processed prefix into recurrent states through in-place updates. Once such a state has advanced to a later position, it cannot be directly rolled back to represent an arbitrary earlier prefix (Figure 1. b). 

Existing approaches, including Marconi [20], Sparse Prefix Caching [26], and SGLang [42], reconcile this mismatch by materializing linear-attention state checkpoints at selected positions (Figure 1c). These approaches make hybrid prefix reuse possible, but fundamentally discretize prefix reuse: a shared token prefix is reusable only when its endpoint aligns with a materialized checkpoint. Increasing checkpoint density can mitigate this limitation. If a checkpoint were stored at every token, hybrid prefix caching would recover the token-level reuse granularity of FA-only models. However, this approach is prohibitively expensive. For example, in Qwen3.5-4B, one linear-attention state checkpoint is approximately 49 MiB, whereas the KV cache for one token is only about 32 KiB, making the checkpoint roughly 1,500× 

larger than a single-token KV entry. Dense checkpoints also increase the amount of state that must be written, transferred, indexed, and managed. The resulting challenge is how to make hybrid prefix caching finer-grained without incurring the substantial storage and management cost of dense recurrent-state checkpoints. 

**_Key Insight._** Our goal is to make prefix reuse in hybrid LLMs as fine-grained as prefix caching in FA-only models: a matched prefix should be reusable at any cache-hit position supported by the cache. Rather than densifying linear-attention state checkpoints, we avoid storing these checkpoints altogether. Instead, we retain the inputs to the recurrent updates and reconstruct the corresponding states on demand at the matched prefix boundary (Figure 1d). Our key insight is twofold, summarized by the paper’s title: _just let linear states forget the distant past_ . 

First, given a sequence of input hidden states _ℎ_ 1 _, . . . ,ℎ𝑛_ to a linear-attention layer, the state corresponding to any prefix position _𝑗_ ∈[1 _,𝑛_ ] is a deterministic function of the inputs consumed by that prefix:

$$ S_j = f(h_1, \ldots, h_j). \tag{1} $$

Thus, although _𝑆𝑛_ cannot be rolled back to _𝑆 𝑗_ algebraically, the state at any prefix position can be reconstructed by replaying the corresponding inputs. However, directly replaying the entire prefix requires O( _𝑗_ ) computation, which grows with the cache-hit position and becomes prohibitive for long contexts. 

Second, modern linear-attention mechanisms progressively attenuate the contribution of distant inputs through recurrent decay and erase gates. Thus, the contribution of earlier hidden states to _𝑆 𝑗_ diminishes with their distance from position _𝑗_ , allowing us to let the reconstructed state forget the distant past and approximate _𝑆 𝑗_ by replaying only a recent suffix:

$$ S_j \approx S'_j = f(h_{j-k+1}, \ldots, h_j). \tag{2} $$

If a relatively short suffix is sufficient to make $S'_j$ a valid proxy for _𝑆 𝑗_ , replay cost depends on the suffix length _𝑘_ rather than on the full prefix length. This observation opens a new design space for fine-grained prefix reuse in hybrid LLMs while leaving the model itself unchanged. 

**_Design Requirements._** Suffix replay opens a new design space with three coupled costs. Storing the hidden states needed for replay incurs additional storage, replaying the suffix incurs computation, and approximating _𝑆 𝑗_ with $S'_j$ may affect end-to-end generation quality. We therefore design our system to satisfy the following three requirements: **R1: Preserving quality.** The reconstructed state $S'_j$ should serve as a sufficiently accurate proxy for the full state _𝑆 𝑗_ to preserve end-to-end generation quality. Across LongBench and RULER, we target at least 90% of the quality achieved by full prefill on average. 

**R2: Bounding additional storage.** Caching the inputs needed for replay should not simply replace the storage cost of linear-state checkpoints with an equivalent hidden-state cache. SGLang’s default hybrid-cache configuration stores one linear-state checkpoint every 8192 tokens. Thus, if _𝐵_ ckpt denotes the size of one checkpoint, its amortized additional storage is _𝐵_ ckpt/8192 per token. We set this value as the upper bound for the additional storage of replay inputs:

$$ B_{\mathrm{anchor}} \le \frac{B_{\mathrm{ckpt}}}{8192}. \tag{3} $$

This is a challenging target because it uses a sparse default checkpoint interval. In practice, supporting finer-grained reuse may require a smaller interval, such as 4096 tokens, which increases the native per-token checkpoint overhead and makes this storage target easier to satisfy. **R3: Maintaining serving performance.** Replay should not offset the benefit of prefix caching. The resulting system should match or outperform SGLang’s native prefix-caching path in TTFT, throughput, and capacity under concurrent requests. 

**_Our approach._** We present SuffixReplay, to the best of our knowledge, the first prefix-caching system that gives hybrid LLMs the same prefix-reuse granularity as FA-only models. Through the co-design of the suffix-replay algorithm and its serving system, SuffixReplay reconstructs linear-attention states at every cache-supported page boundary without materializing recurrent-state checkpoints. At the algorithmic level, SuffixReplay combines suffix replay with layer-wise and token-wise sparse anchors to bound replay computation and additional storage. At the system level, SuffixReplay introduces an independently managed anchor sidecar and a replay-aware serving path that coordinates anchor writes, anchor fetching, replay, KV movement, and forward execution. 

We evaluate SuffixReplay on three hybrid LLMs: OLMo-Hybrid-7B, Qwen3.5-4B, and Qwen3.6-27B-FP8. With calibrated replay budgets, OLMo-Hybrid-7B retains 95.9% of full-prefill quality on LongBench QA and 91.4% on RULER, while Qwen3.5-4B and Qwen3.6-27B-FP8 each exceed 99% on average on both benchmarks. Across the three models, SuffixReplay reduces the additional storage to 0.36–0.51× that of SGLang’s native cache at its default 8192-token checkpoint interval. Integrated into SGLang and evaluated on Qwen3.5-4B and Qwen3.6-27B-FP8, SuffixReplay reduces median TTFT by 15–70% on workloads where requests branch from shared prefixes compared with SGLang’s native hybrid prefix cache, matches SGLang’s native cache on high-hit continuation traffic, and sustains 2.3–4.3× its throughput when the working set exceeds HBM. These results demonstrate that SuffixReplay meets the three requirements above. 

## 2 Background and Motivation

### 2.1 Hybrid LLMs and Linear Attention

Hybrid LLMs combine full-attention (FA) layers with linear-attention layers to reduce the cost of processing long contexts. An FA layer represents a processed prefix with token-indexed key–value (KV) entries, while a linear-attention layer summarizes the prefix in a fixed-size recurrent state. Let _ℎ𝑡_ denote the hidden vector entering a linear-attention layer at token _𝑡_ . The layer maintains a state _𝑆𝑡_ and updates it once per token:

$$ S_t = \mathrm{A}_t(S_{t-1}) + B_t, \quad S_0 = 0. \tag{4} $$

where A _𝑡_ is a linear transformation of the previous state and _𝐵𝑡_ is the write contributed by token _𝑡_ . Both terms are computed from _ℎ𝑡_ : the keys, values, and gates used by the update are projections of the layer input. Different linear-attention mechanisms use different forms of A _𝑡_ . For example, Mamba2 uses a per-head decay, while Gated DeltaNet (GDN) combines decay with a rank-one erase operation [2, 36]. Unrolling Eq. (4) gives the state as a function of the layer inputs:

$$ S_n = f(h_1, \ldots, h_n) = \sum_{i=1}^{n} \Phi_{n,i}(B_i), \quad \Phi_{n,i} = \mathrm{A}_n \circ \cdots \circ \mathrm{A}_{i+1}. \tag{5} $$

The state is therefore a summary of the prefix, updated in place as new tokens arrive. Unlike the KV entries of an FA layer, it does not preserve a separately addressable value for every earlier position. 

### 2.2 Prefix Caching and Reuse Boundaries

Long-context serving workloads repeatedly process shared prefixes in multi-turn conversations, retrieval-augmented generation, and tool-using agents. Prefix caching avoids this redundant prefill work by retaining the representation of a processed prefix and reusing it when a later request shares the same prefix [3, 4, 37, 42]. The reuse boundary is determined by program execution: an agent may branch after a tool call, a program may create several continuations from an intermediate response, and a chat system may regenerate, edit, or retry from an earlier point [17, 33, 35, 38, 39, 41, 42]. The cache must therefore support whichever boundary a future prefix match reaches, rather than only positions selected when the original prefix was processed. 

For an FA-only model, this requirement follows naturally from its representation. If two requests share the first _𝑗_ tokens, the corresponding _𝑗_ KV entries can be reused directly at that boundary. We call this property _continuous prefix caching_ : reuse is available at every matched boundary supported by the cache. In a paged prefix cache, these supported positions are the page boundaries. 

Hybrid models do not inherit this property directly. A token-level match identifies reusable KV entries, but the corresponding linear-attention state may be unavailable because the recurrence does not retain a separately addressable state at every earlier position. Existing systems address this mismatch by storing recurrent-state checkpoints, making a matched prefix reusable only when its boundary coincides with a stored checkpoint. Hybrid prefix caching is therefore continuous for the FA layers but discrete for the linear-attention layers.

## 3 Challenges

Our goal is to provide fine-grained prefix reuse for hybrid LLMs without sacrificing significantly the quality, storage efficiency, or serving performance of the native prefix-caching system. Achieving this goal requires an algorithm–system co-design. The algorithm must balance the additional state and computation introduced by suffix replay, while the serving system must integrate these costs with the existing KV-cache and inference pipeline. 

### 3.1 Algorithm level challenge: Balancing Anchor Storage, Replay Cost, and Quality

Fine-grained prefix reuse requires reconstructing the linear-attention state at many possible cache-hit boundaries. A naive suffix replay algorithm would retain the hidden states needed to reconstruct the linear state at every token position. This provides the desired reuse granularity, but its storage overhead is far beyond the budget of our design requirement **R2** . As shown in Table 1, storing the inputs to all linear-attention layers for every token requires 20–28× more additional storage than SGLang’s native hybrid cache at its default 8192-token checkpoint interval. 

Reducing this storage is not an isolated compression problem. Any reduction in the retained information changes the cost and fidelity of reconstruction. More aggressive compression reduces storage, but may require replaying a longer history to recover a sufficiently accurate linear-attention state. Longer replay increases computation and can add latency on every branching cache hit. 

The algorithmic challenge is therefore to jointly balance three coupled quantities—the storage required by the retained replay information, the computation required to reconstruct a state at a cache hit, and the quality of the resulting generation. Otherwise, the system is forced to compensate for an overly expensive representation by adding more data movement or replay work to the serving critical path, violating design requirements **R1** – **R3** . 

### 3.2 System level challenge: Integrating Replay with the Serving Pipeline

Even with an algorithmic tradeoff that meets the storage and quality targets, suffix replay introduces state and computation that are absent from a conventional prefix-cache hit. A hit now requires the system to obtain the retained hidden states for replay, reconstruct the linear-attention state, 

**Table 1.** Additional storage per token (KiB) on top of the KV cache. Appendix A derives both columns. 

|Model|SGlang@8192|Naive|Ratio|
|---|---|---|---|
|OLMo-7B|6.5|180|27.6×|
|Qwen3.5-4B|6.1|120|19.5×|
|Qwen3.6-27B-FP8|18.4|480|26.2×|



and coordinate that reconstruction with the KV cache and the forward pass that continues the request. These operations interact with the serving system’s existing mechanisms for KV-page placement, transfer, eviction, scheduling, and batched inference. The system challenge is therefore to incorporate replay into the native serving path without allowing its additional storage, data movement, and computation to dominate the benefits of prefix reuse. 

## 4 SuffixReplay: Algorithm Design

The algorithmic challenge is to balance three coupled costs: the storage required for anchors, the computation required to reconstruct a linear-attention state, and the quality of the resulting generation. We address this challenge by designing replay as a bounded, serving-aware approximation rather than storing a complete state checkpoint for every possible cache-hit position. 

Our design exploits two forms of structure. First, hybrid models typically organize linear-attention layers into groups separated by full-attention layers. We exploit this structure to store one layer-entry anchor per group rather than per linear-attention layer. Replay then executes only the linear-attention computation within each group and never replays full-attention layers, so its cost depends on the replay length rather than on the matched context length. Finally, restarting replay from a fresh group-entry anchor bounds approximation-error propagation to within each group, helping preserve reconstruction quality. Second, prefix-caching systems expose cache hits at page boundaries rather than at arbitrary token positions. Aligning anchors with this granularity avoids storing replay inputs for unsupported hit positions while ensuring that every supported hit boundary has a valid reconstruction starting point. 

### 4.1 Layer-wise Sparse Anchors

A naive representation stores the input hidden state of every linear-attention layer at every token position. This provides accurate reconstruction at each layer, but its storage grows with both model depth and sequence length. As shown in Table 1, this requires 20–28× more additional storage than SGLang’s native hybrid cache across our three models. 

We reduce this cost by grouping consecutive linear-attention layers into independent replay blocks, as illustrated in Figure 2. Grouping provides three benefits. First, storing one group-entry anchor instead of one anchor per linear-attention 

**Figure 2.** Layer-wise sparse anchors. SuffixReplay stores the input hidden state at the entry of each group of consecutive linear-attention layers. During replay, each group reconstructs its states independently from its group-entry anchor, without crossing the intervening full-attention layers. 

layer reduces the layer-wise storage overhead from O( _𝐿_ ) to O( _𝐺_ ). Second, replay executes only the linear-attention computation within each group and skips the full-attention layers, so its computation is determined by the replay length rather than by the length of the matched context. Third, each group restarts from its own stored entry state. Although reconstruction errors may propagate through the linear-attention layers within a group, they do not propagate across group boundaries or accumulate through the full model depth. 



**Figure 3.** Uniform (every 16th token) against dense (last four rows of every 64-token page) anchor sampling at the same 𝜌 = 1/16 frequency.

### 4.2 Token-wise Sparse Anchors

Storing a group-entry anchor at every token can still exceed the storage budget. We therefore retain anchors at only a subset of token positions, aligned with the page boundaries exposed by the prefix-cache engine. This reduces the average storage per token while preserving the reuse granularity supported by the serving system. With anchor density _𝜌_ = 1/16, the resulting storage is 0.50×, 0.36×, and 0.51× that of SGLang’s cache at its 8192-token checkpoint interval for OLMo-7B, Qwen3.5-4B, and Qwen3.6-27B-FP8, respectively (Table 2). 

The anchor layout within each page is another design choice. We compare uniform sampling, which places anchors at regular intervals, with dense sampling, which concentrates the retained anchors near the page boundary. Both layouts use the same anchor density. As shown in Figure 3, our calibration experiments find that dense sampling provides more stable reconstruction quality under the same replay budget and performs better on several workloads. We therefore use 

**Figure 4.** Token-wise sparse anchors. No sparsity, uniform sparsity and dense sparsity 

the dense layout for the experiments in the remainder of the paper. 

Because sparse anchors cover different token spans depending on their layout, we measure replay length in retained anchors rather than raw tokens. This lets the algorithm bound replay computation independently of the full prefix length. Every supported page boundary can obtain a valid starting point for reconstruction, as illustrated in Figure 4. 

### 4.3 Replay Length and Algorithm–System Interface

The remaining tradeoff is controlled by the replay budget. A longer suffix generally improves the approximation to the full-prefix state but increases cache-hit computation and latency. A shorter suffix reduces replay work but may degrade generation quality. We calibrate the budget using the

**Table 2.** Additional storage per token (KiB) with anchors at the entry of each group ( _𝐴_ layers) and anchor density _𝜌_ = 1/16 (Ours), against SGLang’s cache at its 8192-token interval and naive replay (Table 1). SuffixReplay stores _𝐴_ · _𝑑_ · 2 _𝜌_ bytes per token; Appendix A gives the derivation. 

|Model|_𝐴_|SGlang|Naive|Ours|Ours/Native|
|---|---|---|---|---|---|
|OLMo-7B|7|6.5|180|3.3|0.50×|
|Qwen3.5-4B|7|6.1|120|2.2|0.36×|
|Qwen3.6-27B-FP8|15|18.4|480|9.4|0.51×|



quality sweep (see Table 3 in section 7 for detail). The table shows that both Qwen models meet the quality target at _𝑘_ = 128, whereas OLMo-Hybrid-7B requires the larger budget _𝑘_ = 512 on average. For a cache hit at prefix length _𝑛_ , the replay length is measured in anchors rather than tokens and follows _𝑘_ = min(0.05 _𝑛,𝑘_ max). The main serving experiments use conservative caps of _𝑘_ max = 512 for Qwen3.5-4B and _𝑘_ max = 256 for Qwen3.6-27B-FP8 to provide additional quality headroom while bounding replay cost. 

The algorithm exports a simple contract to the serving system. For each cached page, it specifies the associated anchors; for each cache hit, it identifies the recent anchors required for reconstruction and the corresponding replay-length bucket. The algorithm therefore determines how much state must be retained and how much replay is sufficient, while the system design in the next section determines how to store, fetch, schedule, and execute this bounded replay alongside the native KV-cache path. 

## 5 SuffixReplay: System Design

The algorithmic design in §4 bounds the anchor storage and replay computation required by each cache hit. It does not, however, determine how anchors should coexist with KV-cache management or when their transfers and reconstruction should execute relative to the serving pipeline. These are the system-level challenges introduced by suffix replay. 

Our system addresses them by decoupling logical association from physical management. Each anchor block is associated with the KV page whose prefix it helps reconstruct and follows the same admission and eviction decisions. Its placement, transfer, and execution path remain independent because anchors are read only during replay, whereas KV pages remain active throughout the continuation. The rest of this section describes the anchor sidecar, the pipelined replay path, and the live-state fast path for multi-turn continuations. 

### 5.1 Anchor Storage and Management

A cache hit needs both the KV pages of the matched prefix and the anchors required to reconstruct its linear-attention state, but the two objects have different access patterns. KV 



**Figure 5.** The anchor sidecar: each anchor block is attached to the same radix-tree node as the KV page and shares its lifecycle, but lives in its own pool with its own placement policy. 



**Figure 6.** Writing anchors: host builds a destination table, CUDA graph writes the hidden states. 

pages are reused throughout the continuation, whereas anchors are read only once during replay. A hit may also fetch a long KV prefix but only a short suffix of anchors. Sharing a physical page would therefore couple the KV path to data that is accessed briefly and sparsely. 

We introduce an anchor sidecar to separate these concerns. As shown in Figure 5, each anchor block is attached to the same radix-tree node as its corresponding KV page and shares its admission and eviction decisions. The two objects, however, use independent pools and placement policies. An anchor may reside in host DRAM while its corresponding KV page remains in GPU HBM, without breaking prefix-cache consistency. In an HBM-only configuration, published anchor blocks remain resident with their corresponding KV pages. With anchor density _𝜌_ = 1/16 and a page size of _𝑝_ = 64, each page contains _𝑝𝜌_ = 4 anchors, so the KV page and its anchor block are completed at the same page boundary and require no additional alignment metadata. 

Because anchors are read only during state reconstruction, a cache hit fetches only the recent _𝑘_ anchors specified by the algorithm, independent of the matched prefix length. The device-side sidecar also serves as a staging area for anchors produced by in-flight requests; sizing it proportionally to the KV pool accounts for these unpublished blocks before they enter the shared cache lifecycle. 

Anchor writes occur during every prefill and decode step, including requests that may never become cache hits. A naive implementation copies selected hidden states from device to host after each step and synchronizes once per request–layer pair. With many concurrent requests, this introduces a large number of host calls on the common serving path. In our initial implementation, this reduced decode throughput by 3.3% at _𝜌_ = 1/8 and 12.1% at _𝜌_ = 1/2. The bottleneck was the number of host interactions rather than the transferred bytes. 

SuffixReplay moves destination selection out of the forward pass and moves the actual writes into the captured CUDA graph, as illustrated in Figure 6. Because the sampling layout is static, the host can precompute a destination table for each step. A sampled token whose page is available receives its final sidecar address; unsampled positions receive a scratch address and are ignored by the sidecar. The table is uploaded asynchronously with the other inputs, and indexed copies in the CUDA graph write the selected hidden states directly into their device-side sidecar locations. 

During prefill, SuffixReplay compacts the sampled tokens before the indexed copy and flushes an anchor block only after all of its anchors have been produced. During decode, the host updates the destination table incrementally per request slot, while the captured graph merges writes from all anchored layers on a side stream. Completed blocks are transferred and published asynchronously at page granularity. On Qwen3.5-4B, a completed 64-token page transfers approximately 140 KB. Publication is ordered after the transfer, so readers wait for a complete block while the publisher never blocks the serving step. 

### 5.2 Pipelined Anchor Fetching and Replay

A cache hit introduces two data dependencies and one execution dependency before the request can continue. The matched KV pages may need to be transferred to the device, the anchors needed for state reconstruction must be fetched, and replay must finish before the corresponding linear-attention group executes. These dependencies have different readiness times, so serializing them would unnecessarily increase hit latency. 

SuffixReplay separates anchor fetching from replay, as shown in Figure 7. As soon as the radix-tree match identifies the cached prefix, the system walks the matched path and locates the anchor blocks covering the replay suffix. Dense sampling places the selected anchors contiguously near the end of each page, so the required anchors are usually covered by a small number of ranges in the host pinned pool. SuffixReplay launches their transfers asynchronously on a dedicated copy stream before KV backfill begins. Anchor fetching therefore overlaps with request scheduling and KV movement, and replay does not wait for the corresponding KV pages because it depends only on the fetched anchors. 

When the request enters an extend batch, SuffixReplay replays the linear-attention groups from the fetched anchors. Replay executes the computation needed to reconstruct each group and writes the resulting recurrent and convolution 



**Figure 7.** Pipelined anchor fetching and replay on cache hit.

states into the request’s preallocated state slots. The forward stream waits only when it reaches the first layer that consumes a group’s reconstructed state; it does not wait at request entry or between unrelated layers. 

**_Layer-wise handoff._** Replay and extend execution are synchronized at group boundaries. Groups are replayed in order on the replay stream, so replay for later groups can remain in flight while the forward stream executes earlier groups. Since replay length is bounded by the algorithmic policy in §4.3, SuffixReplay pre-captures a finite set of replay graphs indexed by replay-length buckets and groups. Runtime execution selects a graph and fills its static input buffers, avoiding graph capture or graph eviction on the hit path. 

**_Batched replay._** Multiple hits may enter the same extend batch with different replay lengths. Running one replay sequence per request would serialize fixed launch and synchronization costs. SuffixReplay therefore packs the replay suffixes of a batch into one variable-length execution and uses device-side boundaries to identify each request’s segment and destination state slot. Padding segments use a sentinel slot identifier, so replay kernels neither read nor write state for those segments. Graphs are bucketed by total packed length, allowing one graph to serve different partitions of the same batch. This removes repeated fixed launch costs while keeping the per-hit replay work linear in the bounded replay length. 

The pipeline is fail-closed. A non-page-aligned hit, missing or unpublished anchors, a full pending queue, or an unavailable replay hook is treated as a cache miss and follows the full-prefill path. A replay length outside the captured buckets falls back to eager replay. In the steady-state hit path, host synchronization matches the native KV-cache path, while continuation hits with a live state bypass replay entirely. 

### 5.3 Multi-turn State at Request Boundaries

A multi-turn continuation provides a special fast path. If the live linear-attention state from the previous turn is still resident, the request can continue without reconstructing it from anchors. This live state is only a best-effort optimization: eviction or capacity pressure must not affect correctness because the same state remains reconstructible from the cached KV pages and anchors. 

Requests therefore do not retain persistent checkpoint states at internal chunk boundaries, which keeps a state pool from constraining concurrency or cache capacity. The replay path remains the correctness path, while a live state at a request boundary is used only when it is already available. 

## 6 Implementation

We implement SuffixReplay on SGLang v0.5.18. The implementation has two parts: a small set of changes inside the engine and a separate package that provides the anchor store, replay path, and request-boundary logic. The package is attached through the engine’s cache-component interface, so stock SGLang runs unchanged when the component is disabled. 

**_Engine-side changes._** The engine-side implementation adds about 1.2K lines across 17 existing files and two new files. The changes cover four parts of the serving path. First, the unified radix cache gains an anchor component, allowing each anchor block to attach to the same tree node as its KV page and follow the node’s admission and eviction. The same component implements the no-buffer strategy for linear states, eliminating the checkpoint pool and the extra per-request buffer slots that SGLang keeps for tracked checkpoints. Second, the pool configurator and assembler allocate the anchor sidecar, including one device block per KV page and a host-pinned pool indexed by the corresponding KV page, and account for both pools in the per-token memory budget. Third, the forward batch carries a per-token anchor-destination table, registered as a CUDA-graph input for both prefill and decode, so the in-graph writes described in §5.1 use the correct destinations on every graph replay. Fourth, the linear-attention operator gains a per-layer wait hook, which reduces to a single pointer comparison when replay is inactive, and the scheduler gains an asynchronous publication point for finished requests. We do not modify any attention or recurrent-state kernel. 

**_Replay graphs._** SuffixReplay captures replay graphs once during initialization, before the engine captures its own prefill and decode graphs. For each model, the replay budget is rounded up to a power of two and capped at _𝐾_ CAP = 512 anchors for Qwen3.5-4B and 256 anchors for Qwen3.6-27B-FP8. Production uses batched replay: graphs are bucketed by the total packed replay length, with _𝑇_ max = 4096 anchors. On Qwen3.5-4B, this produces 48 graphs and approximately 1.1 GB of device memory. All replay graphs share a memory pool because the replay stream executes them in order. Capture proceeds from smaller to larger buckets, and a memory predictor stops capture when the remaining device memory would fall below the 2.5 GB margin; buckets that are not captured fall back to eager replay. Each graph records the base addresses of the state and anchor pools, so a pool reallocation invalidates the graph rather than allowing replay to write through stale pointers. 

## 7 Evaluation

Our evaluation proceeds from replay quality to serving impact. First, does suffix replay preserve end-to-end generation quality across hybrid models? Table 3 answers this question and establishes the replay budgets used below. We then ask whether fine-grained reuse improves serving latency under realistic branching workloads, whether the benefit remains when the cached working set exceeds GPU memory, and whether the high-hit continuation path avoids regressions (Sections 7.3–7.5). Finally, we quantify the remaining replay and checkpoint-placement trade-offs. 

### 7.1 Setup

**_Models and hardware._** We evaluate replay quality on three hybrid models, OLMo-Hybrid-7B, Qwen3.5-4B in BF16, and Qwen3.6-27B-FP8, using a PyTorch reference implementation based on Hugging Face Transformers [34], which supports all three models. We evaluate serving performance on the two Qwen models because the SGLang version used in our experiments does not support OLMo-Hybrid-7B. We abbreviate Qwen3.5-4B and Qwen3.6-27B-FP8 as 4B and 27B, respectively, when the model identity is unambiguous. All experiments use a single NVIDIA H800 GPU with 80 GB of HBM. For each serving-performance cell, SGLang and SuffixReplay run sequentially on the same GPU, with the execution order alternated across repeated runs. 

**_Engine and baseline._** Both systems use the same SGLang checkout and the same scheduler, KV-cache implementation, 8192-token chunked prefill, and CUDA-graph configuration. The baseline is SGLang’s native hybrid prefix cache without modification. Under its default configuration, SGLang stores linear-attention state checkpoints at prefill-chunk boundaries, at the end of a request (aligned down to 256 tokens), and when a cached prefix first serves a branching continuation. These checkpoints are kept in a fixed HBM slot pool and are required to resume a hybrid request at the corresponding boundary. SuffixReplay replaces this checkpoint store with the sparse-anchor sidecar and suffix-replay path described in Sections 4 and 5; all other serving components remain unchanged. 

**_Configuration._** Unless a caption says otherwise, SuffixReplay uses dense anchors with _𝜌_ = 1/16 on 64-token pages, retaining the last four anchor rows of each page. For a cache hit at prefix length _𝑛_ , the replay budget is _𝑘_ = min(0.05 _𝑛,𝑘_ max) anchor rows. The quality experiments sweep _𝑘_ over multiple budgets; Section 7.2 reports the resulting quality curves. The main serving experiments use the conservative caps _𝑘_ max = 512 for Qwen3.5-4B and _𝑘_ max = 256 for 

Qwen3.6-27B-FP8, providing quality headroom while bounding replay cost on the larger model. These caps were fixed before the quality sweep completed; Section 7.6 evaluates the lower-cost alternatives.

**_Memory configuration._** Unless stated otherwise, experiments use an HBM-only configuration: both systems keep their KV cache and linear states on the GPU, and SuffixReplay retains anchors only for KV pages that remain resident. The capacity experiments enable SGLang’s host KV cache for both systems under a fixed 128 GB host-memory budget. SGLang uses approximately 128 GB for host KV pages, whereas SuffixReplay reserves up to 8 GB of pinned host memory for the anchor sidecar: 4.7 GB in the capacity experiment and 8 GB when the anchor pool is sized to the host KV cache in LooGLE. The remaining host memory is used for KV pages. Thus, the two systems have comparable total host-memory budgets, but only SuffixReplay can move replay metadata together with a KV page; SGLang’s linear-state checkpoints remain in its fixed HBM slot pool. 

**_Workloads._** We use _branch point_ to denote the first position at which a new request diverges from a previously cached prefix; the tokens before this position form the matched prefix. We evaluate four workload groups. For branching reuse, we use _ShareGPT_ multi-turn chat sessions [41], whose turns extend the same context; _SWE-rebench_ , OpenHands agent trajectories with long tool-call sessions and short model outputs; and _ToolMind_ , tool-use trajectories that branch from a point inside a previous response. The median ToolMind continuation point is approximately 5K tokens; we also report a long-context variant restricted to continuations beyond 16K tokens. For document question answering, we use _LooGLE_ [11], whose documents contain approximately 40K tokens, and _NarrativeQA_ [8], whose documents are shorter and whose questions in our trace branch at the document boundary. We use _Agent continuation_ , a set of 240 multi-turn agent traces with short outputs and a 98% prefix-hit rate, to evaluate the high-hit regime. Finally, two synthetic workloads stress capacity and checkpoint placement: _𝑁_ sessions repeatedly query independent 64K-token documents, and a shared document prefix is re-queried at shrinking and growing prefix lengths to probe both sides of the native checkpoint grid. 

**_Protocol and metrics._** Serving workloads use either open-loop or closed-loop evaluation. In open-loop runs, requests arrive according to a Poisson process at rate _𝜆_ , measured per session for session traces and per request otherwise. In closed-loop runs, we keep a fixed number _𝑁_ of sessions in flight. Unless a caption states otherwise, output lengths are fixed by the workload and range from 64 to 512 tokens. We report client-observed time to first token (TTFT), time per output token (TPOT), request throughput, and prefix-cache hit rate. We count a request as a hit when the cache returns the prefix through its intended continuation point. 

### 7.2 Quality

We first verify that suffix replay is a valid proxy for full prefill. For each sample, we split the input into a context prompt and a query. We prefill the context once, retain its FA KV cache and sparse anchor inputs, and then emulate a cache hit at the query boundary: suffix replay reconstructs the linear-attention states, the retained FA KV cache is reused, and the query is run through the remaining forward pass. We compare this output with a paired reference that full-prefills the context and query together. Table 3 reports the resulting replay quality for all three hybrid models across LongBench and RULER as the replay budget varies. The models exhibit markedly different sensitivity to replay truncation. OLMo-Hybrid-7B requires a larger budget: at _𝑘_ = 512, its family averages reach 95.9% of full-prefill quality on LongBench QA and 91.4% on RULER. In contrast, the two Qwen models are nearly insensitive to replay truncation. At _𝑘_ = 128, Qwen3.5-4B reaches 100% and 99.7% on QA and RULER, respectively, while Qwen3.6-27B-FP8 reaches 99.1% and 100%. Even at _𝑘_ = 16, the two models remain at 95.6/94.2% and 99.0/99.4%, respectively. Thus, _𝑘_ = 128 provides substantial quality headroom for both Qwen models, whereas OLMo requires the larger replay budget. 

We use each benchmark’s standard scorer: token-level F1 for LongBench QA, ROUGE-L for LongBench summarization, and RULER’s exact string-match metrics (all-reference or any-reference matching according to the task). We report %full = 100 × _𝑠_ replay/ _𝑠_ full, where both scores are computed on the same samples and _𝑠_ full is obtained by the paired full-prefill reference. Thus, the reported ratio isolates the quality effect of reconstructing the linear-attention states. 

### 7.3 Branching prefix reuse

**_Branching workloads across arrival rates._** Figure 8 shows TTFT and TPOT as the offered load increases. On every branching workload, SuffixReplay lowers median TTFT: by 15–20 % on ShareGPT, 20–40 % on ToolMind at approximately 5K context, and 55–70 % on ToolMind beyond 16K. The gain is largest when the branch point falls far beyond SGLang’s latest checkpoint. At high load, SGLang saturates earlier because its tracked linear-state slot pool limits admission: ShareGPT saturates at 4 sessions/s on 4B and 0.5 sessions/s on 27B, while SuffixReplay remains stable at 8 and 1 sessions/s, respectively. TPOT changes little: although every decode step produces anchor states, the CUDA-graph write path places them into the sidecar without host synchronization (§5.1), so anchor writes add negligible decode overhead. 

**_Distance from the checkpoint grid._** The benefit grows with the distance between the branch point and SGLang’s latest checkpoint. Figure 9 varies the continuation context on ToolMind. On 4B, SuffixReplay reduces median TTFT by 41–42 % at 4K–8K context and by 66 % at 16K, where the 

**Table 3.** Anchor replay quality relative to full prefill (%full) for different replay budgets _𝑘_ . Each entry is a paired sample average; entries below 90% are bold. @ denotes context length.

| Cell | OLMo-Hybrid-7B _k_=16 | 32 | 64 | 128 | 256 | 512 | Qwen3.5-4B _k_=16 | 32 | 64 | 128 | Qwen3.6-27B-FP8 _k_=16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| _LongBench QA_ | | | | | | | | | | | | | | |
|NarrativeQA@16K|**85.8**|**88.1**|91.1|92.5|93.6|97.2|97.5|98.5|100|100|98.3|97.2|100|99.3|
|NarrativeQA@32K|**84.2**|91.0|93.3|94.8|95.3|95.4|91.6|91.8|97.4|97.9|100|95.8|99.2|100|
|NarrativeQA@64K|**85.6**|**82.9**|**86.8**|92.8|93.3|96.8|94.1|96.5|100|99.2|95.7|100|97.2|99.7|
|HotpotQA@16K|**86.8**|**89.9**|90.9|95.5|92.5|94.1|99.2|99.5|99.6|100|99.2|98.1|97.5|97.4|
|GovReport@32K|96.7|97.0|97.1|97.0|96.8|97.6|95.0|95.3|96.0|94.8|97.3|96.5|97.4|96.7|
| _RULER_ | | | | | | | | | | | | | | |
|NIAH@8K|**88.7**|90.1|92.3|92.6|91.8|90.9|99.1|99.1|99.4|100|100|100|100|100|
|NIAH@16K|92.0|92.1|**89.9**|90.0|**89.1**|91.5|97.6|97.6|97.9|100|100|100|100|100|
|CWE@8K|**85.0**|**85.9**|**87.0**|**88.2**|91.1|90.1|99.5|99.6|99.7|100|100|100|100|100|
|CWE@16K|**88.1**|**87.5**|**89.4**|**88.8**|90.0|95.2|98.5|100|100|100|100|100|100|100|
|QA-1@8K|**80.0**|**85.4**|**87.5**|93.8|93.1|91.7|95.3|94.2|96.5|99.4|98.3|98.9|99.4|100|
|QA-1@16K|**68.6**|**68.6**|**74.3**|**81.4**|**84.9**|**89.3**|**75.5**|**78.4**|**88.0**|98.2|98.3|99.4|100|100|
|VT@8K|**68.9**|**74.4**|**80.0**|**84.2**|90.1|92.2|100|100|100|100|99.9|99.9|99.9|99.9|
|VT@16K|**38.5**|**48.7**|**60.6**|**71.9**|**82.5**|91.8|100|100|100|100|100|100|100|100|
|VT@32K|**75.8**|**80.5**|**80.9**|**86.4**|**89.0**|91.5|98.3|98.7|99.0|98.7|100|100|100|100|
|VT@64K|**67.2**|**66.8**|**76.3**|**87.5**|**89.9**|96.6|99.0|99.0|99.3|99.3|100|100|100|100|
|VT@128K|**41.1**|**49.8**|**58.9**|**71.1**|**78.2**|**81.7**|90.3|**88.3**|**89.9**|93.3|100|100|100|100|
| _Avg LongBench QA_ |**85.6**|**88.0**|90.5|93.9|93.7|95.9|95.6|96.6|100|100|99.0|98.1|99.1|99.1|
| _Avg RULER_ |**83.7**|**84.9**|**86.7**|**89.2**|**90.0**|91.4|94.2|94.8|96.9|99.7|99.4|99.7|99.9|100|



continuation falls 3–4K tokens beyond a checkpoint. On 27B, the reductions are 69 % at 4K and 31 % at 8K. Shrinking SGLang’s prefill chunk size directly shortens its checkpoint interval and improves reuse granularity. However, more frequent checkpoints increase cold-prefill latency and amortized checkpoint storage. Table 5 quantifies this tradeoff. 

**_Branches between checkpoints._** Figure 10 constructs the case that is unfavorable to SGLang: requests branch from the same long prefix at cut positions between its checkpoints. SGLang then recomputes 0.6–7.7K tokens, producing a sawtooth TTFT from 30 to 175 ms, whereas SuffixReplay serves every cut in about 33 ms from the corresponding page anchors. With eight sessions in flight, SuffixReplay reduces median TTFT from 369 ms to 72–94 ms (3.9–5.1×); even after SGLang’s prefill chunk is reduced to 2048 tokens, thereby shortening its checkpoint interval, SGLang remains 1.5–2× slower. 

Figure 11 provides the opposite, SGLang-favorable case: every branch point coincides with the previous request’s end checkpoint, so SGLang resumes without recomputation while SuffixReplay still replays its suffix. With one session in flight, the 35K-token runs differ by at most 2 ms. Fixed-length outputs make multiple sessions finish and rebranch in lock-step, exposing the synchronized cache-hit 

and request-boundary work: at 35K tokens and eight sessions, the medians are 121 ms for SGLang and 174/152/143 ms for SuffixReplay with _𝑘_ max = 512/256/128; at 17K tokens and 32 sessions, they are 377 ms and 494/413/389 ms, respectively. Assigning varied output lengths from 16–112 tokens breaks this synchrony and removes the gap: the corresponding medians are 45 ms versus 45/43/43 ms at 35K and 65 ms versus 62/54/59 ms at 17K, with a lower p95 for SuffixReplay. We analyze this synchronized case and its overhead in Section 7.7; the paired workloads here show that SuffixReplay removes SGLang’s checkpoint-alignment penalty while remaining close to SGLang’s best case. 

### 7.4 High-hit continuation

Does the anchor path cost anything when SGLang already hits? Agent traces are the adversarial case: 98 % of requests continue the previous turn of their session, exactly where SGLang keeps an end-of-request checkpoint, so the SGLang cache copies a slot and SuffixReplay must not be slower. Table 4 shows it is not: a continuation hit hands the previous turn’s live state over without replay (Section 5), and SuffixReplay matches or slightly exceeds the SGLang throughput at every concurrency, +2.7 to +6.5 % at 8 and 16 sessions and a tie (−1.4 %, within round-to-round noise) at 32 on 4B, with TTFT equal or lower. The small gains come from the 

**Figure 8.** TTFT p50/p95 and mean TPOT versus offered load on the evaluated workloads. All runs use HBM-only serving; session workloads use session arrival rate and other workloads use request arrival rate.

**Figure 9.** Median TTFT of ToolMind continuations versus branch context length. Results use open-loop, HBM-only serving.

**Figure 10.** TTFT for branches from a shared 35K-token prefix at different cut positions. Panel (a) shows p50 TTFT with one session in flight; panel (b) shows p50 with p95 whiskers under eight concurrent sessions. SGLang uses 8192-, 4096-, or 2048-token chunks, while SuffixReplay uses the corresponding replay caps. 



**Figure 11.** TTFT when querying the same prefix at growing lengths. Bars show p50 and whiskers show p95 for Qwen3.5-4B in HBM-only serving; results compare fixed-length and varied-length outputs. 

**Table 4.** High-hit agent continuation with 240 multi-turn traces and a 98% hit rate. Results use closed-loop HBM-only serving; _𝑁_ is the number of concurrent sessions.

| model | _𝑁_ | Throughput SGLang (req/s) | Throughput ours (req/s) | TTFT p50 (ms) SGLang→ours |
|---|---|---|---|---|
|Qwen3.5-4B|8|21.9|23.1 (+5.4 %)|54→47|
||16|26.9|27.6 (+2.7 %)|62→57|
||32|32.7|32.2 (−1_._4 %)|68→65|
|Qwen3.6-27B-FP8|8|8.8|9.3 (+5.6 %)|97→86|
||16|11.4|12.1 (+6.5 %)|119→107|



pages SGLang’s grid misses: an anchor hit also covers turns that resume off the 256-token alignment of the SGLang end checkpoint. 




**Figure 12.** Capacity under _𝑁_ sessions querying independent 64K-token documents with host KV caching. Panels show prefix-cache hit rate, throughput, and median TTFT. 

### 7.5 Capacity

What happens when the cached working set outgrows HBM? SGLang keeps its linear states in a fixed slot pool on the GPU; SuffixReplay’s anchors are ordinary pages that move with the KV cache. Figure 12 drives _𝑁_ sessions that each keep querying their own 64K-token document with the host KV cache enabled. Below the cliff ( _𝑁_ = 24, 1.5M tokens) the two are on par, SuffixReplay 5 % lower in throughput. From _𝑁_ = 32 the documents no longer fit the 983K-token device pool. SGLang still holds every document in its radix tree – on every miss the tree matches the full 64K prefix – but under this pressure it brings a document back from the host for only a small fraction of the requests (87 load-backs against 668 cold prefills in an instrumented run) and recomputes the rest, so its hit rate falls from 0.86 to 0.05 and throughput from 2.6 to 0.6 req/s; SuffixReplay stays at 0.85 and 2.5–2.6 req/s, 2.3–4.3× SGLang’s throughput, with a median TTFT under one second against 16–59 s. SGLang’s slot pool is not the limit (peak occupancy 11 %); the limit is that its states do not page. 

A natural document-QA load, LooGLE, has 4.6M tokens of context and exceeds the device pool several times over. At 0.5–2 req/s SuffixReplay answers a follow-up question in 53–159 ms at the median against 426–1,307 ms, with a hit rate of 0.62 against 0.35; at 4 req/s SGLang saturates and its queue grows for the whole run, while SuffixReplay still serves the offered load. The anchor host pool that makes this possible is one block per host KV page, 8 GB of pinned memory or 7 % of the host KV cache. 

### 7.6 Replay-length sensitivity

**_How much to replay._** The replay budget controls the cost–quality trade-off. Table 3 shows that both Qwen models reach the quality target at _𝑘_ = 128, while OLMo requires a larger budget on average. The main serving experiments nevertheless use the conservative _𝑘_ max = 512 (4B) and 256 (27B) caps, which were fixed before the quality sweep completed; _𝑘_ max = 128 is the recommended lower-cost setting when additional quality headroom is not required.

**Table 5.** Effect of smaller SGLang prefill chunks on cold-prefill TTFT, throughput, and checkpoint storage. Results use Qwen3.5-4B in HBM-only serving.

|SGLang prefill chunk|8192 (stock)|2048|1024|
|---|---|---|---|
|cold prefill TTFT p50 (ms)|677|823 (+22 %)|1,268 (+87 %)|
|throughput (req/s)|13.8|14.1|11.5 (−16 %)|
|state bytes per cached token|6,286|25,144|50,288|

### 7.7 Replay overhead and checkpoint trade-offs

**_What SGLang’s grid would cost._** SGLang can only place checkpoints more often by shrinking its prefill chunk. Table 5 prices that knob: chunks of 2048 tokens raise the cold prefill TTFT by 22 % and quadruple the state bytes per cached token, chunks of 1024 raise it by 87 % and cost 16 % of closed-loop throughput, and even the 2048-token grid is still 1.5–2× slower than SuffixReplay on the shrinking-prefix workload (Figure 10). 

## 8 Related Work

**_Prefix caching for Transformers._** Because a Transformer’s KV cache is indexed by token, any prefix of a cached sequence is reusable, and prefix-caching systems concentrate on where to keep the pages and how to schedule around them: paged allocation and radix-tree matching [9, 42], session-level reuse across turns [3], disaggregated and tiered KV stores [21], and cache-aware request routing [27]. All of them assume that a cached prefix can be cut at any position. Hybrid models break that assumption for their linear layers, which is the gap this paper fills. 

**_Position-independent KV reuse._** To reuse cached KV beyond exact prefixes, PromptCache, CacheBlend, EPIC and ProphetKV [4, 6, 32, 37] accept KV computed in a different context and recompute a small, selected set of tokens to repair the rest; they target Transformers and say so. HyPIC and LinearKV [13, 14] extend position-independent caching to hybrid models. 

**_Prefix caching for hybrid and recurrent models._** Serving engines cache linear-layer states at checkpoints: SGLang keeps one per prefill chunk and per request end [42], and vLLM’s automatic prefix caching for hybrid models is under active discussion [28–31]. Marconi [20] decides which checkpoints to admit and evict, and SparsePrefix [26] thins the set of states kept. All of these store states and therefore inherit the question of where to place them; SuffixReplay stores inputs and reconstructs the state where the hit happens, so the placement question does not arise, and admission policies such as Marconi’s remain useful for deciding which anchor pages to retain. 

**_Linear attention and forgetting._** Mamba-2, Gated DeltaNet and the hybrid models built on them [2, 7, 12, 15, 16, 18, 22– 24, 36] share the decay and erase gates that make a state a contracting function of its distant inputs. That property is what suffix replay relies on (Section 4); recurrences without decay are outside its scope. 

**_AI serving across heterogeneous resources._** Recent work on AI Flow studies how to coordinate heterogeneous computing and communication resources across devices, edge servers, and cloud infrastructure to reduce inference latency and communication overhead [1, 25]. Our work focuses on a complementary intra-engine problem: enabling fine-grained prefix reuse for hybrid LLMs by reconstructing linear-attention states while coordinating anchors, KV caches, and replay within a serving system. 

## 9 Limitations

SuffixReplay relies on linear-attention states progressively forgetting earlier inputs and therefore does not directly apply to recurrences that preserve all past contributions. The required replay budget is also model dependent: the Qwen models meet the quality target with _𝑘_ = 128, whereas OLMo requires a larger budget. Our current implementation calibrates this budget offline for each model. 

Replay can increase TTFT when many cache hits arrive in the same scheduler step, particularly when SGLang already has checkpoints at the matched boundaries. Figure 11 shows this overhead under synchronized, fixed-length requests; varying the output lengths removes the gap. 

## 10 Conclusion

Prefix caching for hybrid LLMs has been discrete because the linear layers’ state is stored at checkpoints and a cached prefix can only be resumed where a checkpoint exists. SuffixReplay removes the checkpoints: it stores a sparse set of the linear layers’ inputs as anchors and rebuilds the state at any 64-token page boundary by replaying a short suffix, relying on the recurrence’s own forgetting to make the distant past irrelevant. Integrated into SGLang, it cuts the median TTFT of continuations branching from shared prefixes by 41–69 % and sustains twice the arrival rate of SGLang’s cache, keeps its hit rate and 2.3–4.3× the throughput when the working set outgrows HBM, ties SGLang’s cache on high-hit continuation traffic, retains at least 94 % of full-recompute quality, and stores 0.36–0.51× the state bytes – all while making every page boundary reusable. 

## References

- [1] Hongjun An, Wenhan Hu, Sida Huang, Siqi Huang, Ruanjun Li, Yuanzhi Liang, Jiawei Shao, Yiliang Song, Zihan Wang, Cheng Yuan, Chi Zhang, Hongyuan Zhang, Wenhao Zhuang, and Xuelong Li. 2026. AI Flow: Perspectives, Scenarios, and Approaches. _Vicinagearth_ 3, 1 (2026), 1. doi:10.1007/s44336-025-00031-y

- [2] Tri Dao and Albert Gu. 2024. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. In _International Conference on Machine Learning (ICML)_ . https://arxiv.org/abs/2405.21060

- [3] Bin Gao, Zhuomin He, Puru Sharma, Qingxuan Kang, Djordje Jevdjic, Junbo Deng, Xingkun Yang, Zhou Yu, and Pengfei Zuo. 2024. Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention. In _USENIX Annual Technical Conference (ATC)_ . https://arxiv.org/abs/2403.19708

- [4] In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khandelwal, and Lin Zhong. 2024. Prompt Cache: Modular Attention Reuse for Low-Latency Inference. In _Proceedings of Machine Learning and Systems (MLSys)_ . https://arxiv.org/abs/2311.04934

- [5] Sirui Hong, Mingchen Zhuge, Jonathan Chen, Xiawu Zheng, Yuheng Cheng, Jinlin Wang, Ceyao Zhang, Zili Wang, Steven Ka Shing Yau, Zijuan Lin, Liyang Zhou, Chenyu Ran, Lingfeng Xiao, Chenglin Wu, and Jürgen Schmidhuber. 2024. MetaGPT: Meta Programming for a Multi-Agent Collaborative Framework. In _International Conference on Learning Representations (ICLR)_ . https://arxiv.org/abs/2308.00352

- [6] Junhao Hu, Wenrui Huang, Weidong Wang, Haoyi Wang, Tiancheng Hu, Qin Zhang, Hao Feng, Xusheng Chen, Yizhou Shan, and Tao Xie. 2025. EPIC: Efficient Position-Independent Caching for Serving Large Language Models. In _International Conference on Machine Learning (ICML)_ . https://arxiv.org/abs/2410.15332

- [7] Kimi Team. 2025. Kimi Linear: An Expressive, Efficient Attention Architecture. arXiv preprint arXiv:2510.26692. arXiv:2510.26692 [cs.CL] https://arxiv.org/abs/2510.26692

- [8] Tomáš Kočiský, Jonathan Schwarz, Phil Blunsom, Chris Dyer, Karl Moritz Hermann, Gábor Melis, and Edward Grefenstette. 2018. The NarrativeQA Reading Comprehension Challenge. _Transactions of the Association for Computational Linguistics_ 6 (2018), 317–328. doi:10.1162/tacl_a_00023

- [9] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _ACM Symposium on Operating Systems Principles (SOSP)_ . https://arxiv.org/abs/2309.06180

- [10] Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. 2020. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. In _Advances in Neural Information Processing Systems (NeurIPS)_ . https://arxiv.org/abs/2005.11401

- [11] Jiaqi Li, Mengmeng Wang, Zilong Zheng, and Muhan Zhang. 2024. LooGLE: Can Long-Context Language Models Understand Long Contexts?. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ . Association for Computational Linguistics, 16304–16333. doi:10.18653/v1/2024.acl-long.859

- [12] Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avashalom Manevich, Nir Ratner, Noam Rozen, Erez Shwartz, Mor Zusman, and Yoav Shoham. 2025. Jamba: Hybrid Transformer-Mamba Language Models. In _International Conference on Learning Representations (ICLR)_ . https://arxiv.org/abs/2403.19887

- [13] Yirui Liu, Ruoling Qi, Longwen Wang, Xuaner Wu, Jian Chen, Yuxin Jin, Jiawei Shao, and Xuelong Li. 2026. LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs. arXiv preprint arXiv:2608.11231. arXiv:2608.11231 [cs.AI] https://arxiv.org/abs/2608.11231

- [14] Yifei Liu, Juntong Wu, Yang Liu, Junhao Hu, Minghao Li, Xiaoxu Chen, and Weihang Chen. 2026. HYPIC: Accelerating Hybrid-Attention LLM Serving with Position-Independent Caching. arXiv preprint arXiv:2607.01299. arXiv:2607.01299 [cs.DC] https://arxiv.org/abs/2607.01299

- [15] William Merrill, Yanhong Li, Tyler Romero, Anej Svete, Caia Costello, Pradeep Dasigi, Dirk Groeneveld, David Heineman, Bailey Kuehl, Nathan Lambert, Chuan Li, Kyle Lo, Saumya Malik, DJ Matusz, Benjamin Minixhofer, Jacob Morrison, Luca Soldaini, Finbarr Timbers, Pete Walsh, Noah A. Smith, Hannaneh Hajishirzi, and Ashish Sabharwal. 2026. Olmo Hybrid: From Theory to Practice and Back. arXiv preprint arXiv:2604.03444. arXiv:2604.03444 [cs.CL] https://arxiv.org/abs/2604.03444

- [16] MiniMax. 2025. MiniMax-01: Scaling Foundation Models with Lightning Attention. arXiv preprint arXiv:2501.08313. arXiv:2501.08313 [cs.CL] https://arxiv.org/abs/2501.08313

- [17] Xuefei Ning, Zinan Lin, Zixuan Zhou, Zifu Wang, Huazhong Yang, and Yu Wang. 2024. Skeleton-of-Thought: Prompting LLMs for Efficient Parallel Generation. In _International Conference on Learning Representations (ICLR)_ . https://arxiv.org/abs/2307.15337

- [18] NVIDIA. 2025. Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models. arXiv preprint arXiv:2504.03624. arXiv:2504.03624 [cs.CL] https://arxiv.org/abs/2504.03624

- [19] Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. 2022. Training Language Models to Follow Instructions with Human Feedback. In _Advances in Neural Information Processing Systems (NeurIPS)_ . https://arxiv.org/abs/2203.02155

- [20] Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, and Ravi Netravali. 2025. Marconi: Prefix Caching for the Era of Hybrid LLMs. In _Proceedings of Machine Learning and Systems (MLSys)_ . https://arxiv.org/abs/2411.19379

- [21] Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. 2025. Mooncake: Trading More Storage for Less Computation—A KVCache-centric Architecture for Serving LLM Chatbot. In _USENIX Conference on File and Storage Technologies (FAST)_ . 155–170. https://www.usenix.org/conference/fast25/presentation/qin arXiv:2407.00079.

- [22] Qwen Team. 2026. Qwen3.5-397B-A17B. Model card, https://huggingface.co/Qwen/Qwen3.5-397B-A17B.

- [23] Qwen Team. 2026. Qwen3.6-27B. Model card, https://huggingface.co/Qwen/Qwen3.6-27B.

- [24] Liliang Ren, Yang Liu, Yadong Lu, Yelong Shen, Chen Liang, and Weizhu Chen. 2025. Samba: Simple Hybrid State Space Models for Efficient Unlimited Context Language Modeling. In _International Conference on Learning Representations (ICLR)_ . https://arxiv.org/abs/2406.07522

- [25] Jiawei Shao and Xuelong Li. 2025. AI Flow at the Network Edge. _IEEE Network_ (2025). doi:10.1109/MNET.2025.3541208

- [26] Mikhail Shirokikh and Sergey Nikolenko. 2026. Sparse Prefix Caching for Hybrid and Recurrent LLM Serving. arXiv preprint arXiv:2605.05219. arXiv:2605.05219 [cs.LG] https://arxiv.org/abs/2605.05219

- [27] Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, and Yiying Zhang. 2025. Preble: Efficient Distributed Prompt Scheduling for LLM Serving. In _International Conference on Learning Representations (ICLR)_ . https://openreview.net/forum?id=meKEKDhdnx arXiv:2407.00023.

- [28] vLLM GitHub issue #40696. 2026. Prefix caching completely ineffective for Mamba-hybrid models (Qwen3.5) when prompt _<_ block_size (528 tokens). https://github.com/vllm-project/vllm/issues/40696. Opened 2026-04-23; accessed 2026-09-20.

- [29] vLLM GitHub issue #45238. 2026. Hybrid-model prefix caching silently drops to 0% when the align-mode Mamba checkpoint lands in request-unique tokens. https://github.com/vllm-project/vllm/issues/45238. Opened 2026-06-11; accessed 2026-09-20.

- [30] vLLM GitHub pull request #46384. 2026. [2/N][Core] Support partial prefix cache hit for hybrid model. https://github.com/vllm-project/vllm/pull/46384. Merged 2026-07-12; accessed 2026-09-20.

- [31] vLLM Team. 2026. Automatic Prefix Caching: Hybrid Mamba Models. https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/. Accessed 2026-09-20.

- [32] Shihao Wang, Jiahao Chen, Yanqi Pan, Hao Huang, Yichen Hao, Xiangyu Zou, Wen Xia, Wentao Zhang, Chongyang Qiu, and Pengfei Wang. 2026. ProphetKV: User-Query-Driven Selective Recomputation for Efficient KV Cache Reuse in Retrieval-Augmented Generation. arXiv preprint arXiv:2602.02579. arXiv:2602.02579 [cs.OS] https://arxiv.org/abs/2602.02579

- [33] Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. 2023. Self-Consistency Improves Chain of Thought Reasoning in Language Models. In _International Conference on Learning Representations (ICLR)_ . https://arxiv.org/abs/2203.11171

- [34] Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Remi Louf, Morgan Funtowicz, and Jamie Brew. 2020. Transformers: State-of-the-Art Natural Language Processing. In _Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations_ . Association for Computational Linguistics, 38–45.

- [35] Qingyun Wu, Gagan Bansal, Jieyu Zhang, Yiran Wu, Beibin Li, Erkang Zhu, Li Jiang, Xiaoyun Zhang, Shaokun Zhang, Jiale Liu, Ahmed Hassan Awadallah, Ryen W. White, Doug Burger, and Chi Wang. 2024. AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversations. In _Conference on Language Modeling (COLM)_ . https://arxiv.org/abs/2308.08155

- [36] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated Delta Networks: Improving Mamba2 with Delta Rule. In _International Conference on Learning Representations (ICLR)_ . https://arxiv.org/abs/2412.06464

- [37] Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, and Junchen Jiang. 2025. CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion. In _European Conference on Computer Systems (EuroSys)_ . https://arxiv.org/abs/2405.16444

- [38] Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Thomas L. Griffiths, Yuan Cao, and Karthik Narasimhan. 2023. Tree of Thoughts: Deliberate Problem Solving with Large Language Models. In _Advances in Neural Information Processing Systems (NeurIPS)_ . https://arxiv.org/abs/2305.10601

- [39] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. 2023. ReAct: Synergizing Reasoning and Acting in Language Models. In _International Conference on Learning Representations (ICLR)_ . https://arxiv.org/abs/2210.03629

- [40] Z.ai. 2026. GLM-5.3-Flash. Model card, https://huggingface.co/zai-org/GLM-5.3-Flash.

- [41] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Tianle Li, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zhuohan Li, Zi Lin, Eric P. Xing, Joseph E. Gonzalez, Ion Stoica, and Hao Zhang. 2024. LMSYS-Chat-1M: A Large-Scale Real-World LLM Conversation Dataset. In _International Conference on Learning Representations (ICLR)_ . https://arxiv.org/abs/2309.11998

- [42] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. SGLang: Efficient Execution of Structured Language Model Programs. In _Advances in Neural Information Processing Systems (NeurIPS)_ . https://arxiv.org/abs/2312.07104

## A Per-token storage accounting

This appendix derives the storage numbers reported in Tables 1 and 2. Both columns count storage _in addition to_ the KV cache of the full-attention layers, which the two designs store identically. All sizes are in bytes; 1 KiB = 1024 bytes.

**_Native cache._** A checkpoint of SGLang’s cache holds, for each of the _𝐿_ lin linear-attention layers, the two pieces of state that the layer carries across tokens. The first is the recurrent state, one _𝑑𝑘_ × _𝑑𝑣_ matrix per value head, kept in FP32:

$$ B_{\mathrm{rec}} = H_v \cdot d_k \cdot d_v \cdot 4. \tag{6} $$

The second is the state of the short causal convolution applied to the query, key and value projections. With kernel width _𝑤_ , the layer keeps the last _𝑤_ − 1 inputs of each of its _𝐶_ = 2 _𝐻𝑘𝑑𝑘_ + _𝐻𝑣𝑑𝑣_ channels, in BF16:

$$ B_{\mathrm{conv}} = C \cdot (w-1) \cdot 2. \tag{7} $$

One checkpoint therefore occupies _𝐵_ ckpt = _𝐿_ lin ( _𝐵_ rec + _𝐵_ conv) bytes. The native cache takes a checkpoint every _𝑇_ tokens, so its amortized cost is

$$ B_{\mathrm{native}}(T) = B_{\mathrm{ckpt}} / T. \tag{8} $$

bytes per token, with _𝑇_ = 8192 by default. The cost is inversely proportional to _𝑇_ : halving the checkpoint interval doubles it.

**_Naive replay._** Storing the input of every linear-attention layer at every token keeps one hidden-state vector of width _𝑑_ per layer per token, in BF16:

$$ B_{\mathrm{naive}} = L_{\mathrm{lin}} \cdot d \cdot 2. \tag{9} $$

This cost does not depend on any interval. Hidden states stay in BF16 even when the weights are quantized, as in Qwen3.6-27B-FP8.

**_SuffixReplay._** SuffixReplay stores the input hidden state only at the entry of each group of linear-attention layers, _𝐴_ layers in total, and retains a fraction _𝜌_ of token positions:

$$ B_{\mathrm{ours}} = A \cdot d \cdot 2\rho. \tag{10} $$

A model with _𝐺_ full-attention layers has _𝐺_ groups and _𝐴_ = _𝐺_ − 1: the input of the first group is the token embedding, which needs no storage, and no linear-attention layer follows the last full-attention layer. This gives _𝐴_ = 7 for OLMo-7B and Qwen3.5-4B and _𝐴_ = 15 for Qwen3.6-27B. With _𝜌_ = 1/16, _𝐵_ ours is 3,360, 2,240 and 9,600 bytes per token respectively, a reduction of ( _𝐿_ lin/ _𝐴_ )/ _𝜌_ ≈ 51–55× over naive replay.

Table 6 lists the parameters and the intermediate sizes. For the two Qwen models, _𝐵_ ckpt equals the per-slot size of the state pool that SGLang allocates at start-up, which we read from its logs. OLMo is not supported by SGLang; we apply the same layout to the state shapes of its reference implementation.

## B Cross-Model Replay-Length and Anchor-Granularity Study

To systematically map how replay quality depends on model architecture, model scale, replay length _𝑘_ , and anchor granularity, we conduct a large-scale controlled evaluation across **six hybrid LLMs** , **four replay schemes** , **seven replay budgets** _𝑘_ ∈{16 _,_ 32 _,_ 64 _,_ 128 _,_ 256 _,_ 512 _,_ 1024}, and **13 long-context benchmark cells** (200 paired full-prefill vs. replay samples per cell, totaling over 430 _,_ 000 paired evaluations). All runs execute on a unified PyTorch/Hugging Face reference runner with shared prefix-store and full-prefill baselines across _𝑘_ (quality_multik), isolating algorithmic reconstruction quality from serving-engine scheduling.

### B.1 Models and Replay Design Space

Table 7 summarizes the six evaluated hybrid models, spanning three distinct recurrent families and diverse full-attention to linear-attention (FA:Lin) ratios:

- **Gated DeltaNet (GDN, 3:1 Lin:FA):** OLMo-Hybrid-7B (32L: 8 FA / 24 Lin), Qwen3.5-4B (32L: 8 / 24), Qwen3.6-27B (64L: 16 / 48), and Qwen3.8-Flash-Next-FP8 (48L: 12 / 36, MoE).

- **Kimi Delta Attention (KDA,** ≈ **3:1 Lin:FA):** Kimi-Linear-48B-A3B-Instruct (27L: 7 FA / 20 Lin, MoE).

- **Mamba-2 SSM (9:1 Lin:FA):** Granite-4.0-H-Tiny (40L: 4 FA / 36 Lin, MoE). 

We evaluate four replay schemes spanning the entire anchor-granularity spectrum, with _𝑘_ always counting the _actual number of replayed rows_ : 

1. **No-Anchor (** _𝑠_ = 1 **):** Zero anchor storage (0 KiB/tok). Replay starts from raw token embeddings over the contiguous _𝑘_ -token suffix and executes through all layers (reusing cached KV in full-attention layers). 

2. **No-Anchor (** _𝑠_ = 8 **):** Zero anchor storage, subsampling every 8th token so that _𝑘_ replayed rows span an 

**Table 6.** Model parameters and the resulting sizes. All three models use convolution kernel width _𝑤_ = 4. 

||OLMo-7B|Qwen3.5-4B|Qwen3.6-27B|
|---|---|---|---|
|_𝐿_lin|24|24|48|
|_𝑑_|3840|2560|5120|
|_𝐻𝑘_/_𝐻𝑣_|30 / 30|16 / 32|16 / 48|
|_𝑑𝑘_/_𝑑𝑣_|96 / 192|128 / 128|128 / 128|
|_𝐶_|11,520|8,192|10,240|
|_𝐵_rec|2,211,840|2,097,152|3,145,728|
|_𝐵_conv|69,120|49,152|61,440|
|_𝐵_ckpt|54,743,040|51,511,296|153,944,064|
|_𝐵_native(8192)|6,682.5|6,288|18,792|
|_𝐵_naive|184,320|122,880|491,520|
|Ratio|27.6×|19.5×|26.2×|



**Table 7.** Architectural layout and per-token anchor storage at stride _𝑠_ = 1 across the six hybrid models evaluated in Appendix B. Group-wise anchors (SuffixReplay) store only the entry hidden state of each non-initial linear group ( _𝐴_ = _𝐺_ − 1 layers), reducing anchor storage by 3.1–8.8× relative to dense layer-wise anchors (which store an independent input anchor for every non-initial linear layer). Applying token-wise sparsity _𝜌_ = 1/16 further divides these figures by 16×. 

|Model|Recurrence|Layers (FA / Lin)|Lin:FA|No-Anchor (KiB/tok)|Group-wise (KiB/tok)|Dense Layer-wise (KiB/tok)|Dense / Group|
|---|---|---|---|---|---|---|---|
|OLMo-Hybrid-7B|GDN|32 (8 / 24)|3:1|0.0|52.5|172.5|3_._29×|
|Qwen3.5-4B|GDN|32 (8 / 24)|3:1|0.0|35.0|115.0|3_._29×|
|Qwen3.6-27B|GDN|64 (16 / 48)|3:1|0.0|150.0|470.0|3_._13×|
|Qwen3.8-Flash-Next|GDN (MoE)|48 (12 / 36)|3:1|0.0|220.0|700.0|3_._18×|
|Kimi-Linear-48B-A3B|KDA (MoE)|27 (7 / 20)|2.9:1|0.0|27.0|85.5|3_._17×|
|Granite-4.0-H-Tiny|Mamba-2 (MoE)|40 (4 / 36)|9:1|0.0|12.0|105.0|8_._75×|



8 _𝑘_ -token temporal window at the same replay compute budget _𝑘_ .

3. **Group-wise Anchor (** _𝑠_ = 1 **, SuffixReplay):** Stores one entry anchor per non-initial linear group ( _𝐴_ = _𝐺_ − 1 layers) and replays each group independently without crossing full-attention layers. 

4. **Dense Layer-wise Anchor (** _𝑠_ = 1 **):** Upper-bound reference storing an independent input anchor for every non-initial linear layer (3.13–8.75× more storage than group-wise). 

**_Comparability and scoring protocol._** Each cell contains 200 paired samples. To guarantee strict cross-method comparability across all six models, we report the aligned **RULER-7** suite (niah8k/16k, vt8k/16k, cwe16k, qa18k/16k; uniformly excluding cwe8k where Granite’s tokenization length differed across runs) and the aligned **QA-3** suite (hotpotqa16k, narrativeqa16k/32k; uniformly excluding narrativeqa64k where 26 repaired Kimi samples had mismatched query lengths). Retention is computed as %full = 100 × ¯ _𝑠_ replay/ _𝑠_ ¯full, where ¯ _𝑠_ replay and ¯ _𝑠_ full are equal-weight cell means over the paired samples. Variable Tracking (vt) retains the standard 30-token generation cap across all arms. Values slightly above 100% reflect finite-sample variance around parity with paired full prefill, not statistically significant superiority. 

### B.2 Results: Quality vs. Replay Length Across Six Models

Figures 13 and 14 plot quality retention across _𝑘_ ∈{16 _.._ 1024} for all six models on RULER-7 and LongBench QA-3; Tables 8 and 9 report the exact numerical matrices. Figure 15 summarizes the storage-versus-quality frontier at _𝑘_ = 16 and _𝑘_ = 256. 

### B.3 Key Findings Across the Design Space

Four structural findings emerge from this 6-model sweep: 

**_1. Cross-model scaling of replay length and viability of anchor-free replay._** Within the GDN family (all using 3:1 Lin:FA), required replay length shrinks monotonically with model scale and generation: Qwen3.8 _<_ Qwen3.6-27B _<_ 

Qwen3.5-4B _<_ OLMo-Hybrid-7B. Remarkably, on Qwen3.8-Flash-Next, **zero-anchor replay** already achieves 92.9% on RULER-7 at _𝑘_ = 16 and 98.1–99.6% at _𝑘_ = 256–1024; Qwen3.6-27B reaches 96.5–99.5% with zero anchors at _𝑘_ ≥ 256. However, zero-anchor replay fails severely on OLMo-Hybrid-7B (35.6–64.2% on RULER-7), Kimi-Linear (63.0–89.2%), and Granite (17.3–50.4%), and still requires running full-attention layers during replay. Thus, anchor-free replay is a high-value optimization for large, newer GDN models, but cannot replace anchored replay as a general mechanism. 

**_2. Group-wise anchors dominate dense layer-wise anchors._** Across the entire Qwen family (4B, 27B, and Qwen3.8), group-wise anchors already saturate at **99.1–100.4%** on RULER-7 and **97.5–99.4%** on QA-3 at _𝑘_ = 16, leaving at most 0.0–0.5 pp of headroom for dense layer-wise anchors despite the latter’s 3.1–3.3× storage overhead. On OLMo-Hybrid-7B, dense anchors help only at tiny budgets ( _𝑘_ = 16: 88.2% vs. 73.9% on RULER-7), with the gap narrowing to 1.1 pp by _𝑘_ = 1024 (97.0% vs. 95.9%). More surprisingly, on **Kimi-Linear** and **Granite** , dense layer-wise anchors _underperform_ group-wise anchors across almost all _𝑘_ ≥ 64 (e.g., at _𝑘_ = 256 on RULER-7: Kimi 90.9% vs. 95.1%; at _𝑘_ = 1024: Granite 34.3% vs. 52.3%). We hypothesize that injecting exact full-pass input activations directly into deeper linear layers while their recurrent states are still warming up from zero creates an input–state distribution mismatch, whereas propagating through the group from a single group-entry anchor allows downstream hidden states to co-adapt smoothly. 

**_3. Strided no-anchor replay trades local density for temporal span._** At equal replay compute ( _𝑘_ rows), strided no-anchor ( _𝑠_ = 8, spanning 8 _𝑘_ tokens) outperforms contiguous no-anchor ( _𝑠_ = 1) on RULER-7 by +3.0–8.6 pp on OLMo, +2.2–6.4 pp on Qwen3.5-4B, and +3.7–7.9 pp on Granite. Covering a wider temporal horizon compensates for the absence of intermediate group-entry anchors, though it still lags anchored group-wise replay by a wide margin. 

**_4. Recurrence family, FA:Lin ratio, and Kimi’s format-vs-content split._** Replayability is strongly stratified by recurrence family and FA:Lin ratio: GDN (3:1) ≫ KDA (2.9:1) ≫ Mamba-2 (9:1). Granite-4.0-H-Tiny (9 linear layers per FA 

**Figure 13.** RULER-7 quality retention (%full) versus replay length _𝑘_ ∈{16 _.._ 1024} across six hybrid models and four replay schemes (200 paired samples per cell). The dashed horizontal line marks 90% retention.

**Figure 14.** LongBench QA-3 quality retention (%full) versus replay length _𝑘_ ∈{16 _.._ 1024} across six hybrid models and four replay schemes.

layer) remains below 58% on RULER-7 even at _𝑘_ = 1024 under every anchor scheme, demonstrating that long Mamba-2 

chains preserve distant information that short suffix replay cannot recover. For Kimi-Linear, group-wise replay achieves 

**Figure 15.** Anchor storage (KiB/token at _𝑠_ = 1, symlog scale) versus RULER-7 quality retention at _𝑘_ = 16 (left) and _𝑘_ = 256 (right). Group-wise anchors (SuffixReplay) occupy the Pareto knee across all GDN and KDA models, whereas dense layer-wise anchors incur 3.1–8.8× more storage with negligible gain on Qwen models and _degraded_ quality on Kimi and Granite.

**Table 8.** RULER-7 quality retention (%full) across all six models, four replay schemes, and seven replay budgets _𝑘_ . Entries below 90% are shown in italics; best per-model scheme at _𝑘_ = 256 is bolded.

|Model|Replay Scheme|_𝑘_=16|_𝑘_=32|_𝑘_=64|_𝑘_=128|_𝑘_=256|_𝑘_=512|_𝑘_=1024|
|---|---|---|---|---|---|---|---|---|
|OLMo-Hybrid-7B|No-Anchor (_𝑠_=1)|_35.6_|_35.9_|_40.3_|_43.3_|_49.2_|_57.8_|_64.2_|
||No-Anchor (_𝑠_=8)|_35.2_|_38.9_|_43.9_|_50.1_|_57.8_|_61.2_|_68.0_|
||Group-wise (_𝑠_=1)|_73.9_|_80.2_|_84.4_|_88.4_|90.9|92.9|95.9|
||Dense Layer-wise (_𝑠_=1)|_88.2_|_89.8_|91.1|93.8|**94.1**|95.0|97.0|
|Qwen3.5-4B|No-Anchor (_𝑠_=1)|_66.5_|_75.3_|_79.5_|_84.2_|_88.8_|93.6|96.4|
||No-Anchor (_𝑠_=8)|_69.1_|_75.3_|_81.7_|90.6|93.5|95.5|96.4|
||Group-wise (_𝑠_=1)|99.1|99.5|99.3|99.2|**99.6**|99.9|99.7|
||Dense Layer-wise (_𝑠_=1)|99.6|99.6|99.7|99.5|**99.6**|99.7|99.8|
|Qwen3.6-27B|No-Anchor (_𝑠_=1)|_77.8_|_87.0_|92.5|95.1|96.5|98.2|99.2|
||No-Anchor (_𝑠_=8)|_79.8_|_87.2_|93.9|96.3|98.2|98.9|99.5|
||Group-wise (_𝑠_=1)|100.0|99.9|100.0|100.1|**100.1**|100.2|100.1|
||Dense Layer-wise (_𝑠_=1)|100.1|100.1|100.0|100.1|**100.1**|100.1|100.1|
|Qwen3.8-Flash-Next|No-Anchor (_𝑠_=1)|92.9|95.1|96.0|97.2|98.1|98.5|99.6|
||No-Anchor (_𝑠_=8)|91.6|94.1|94.1|96.9|98.3|99.1|99.6|
||Group-wise (_𝑠_=1)|100.4|100.4|100.1|100.4|100.2|100.2|100.4|
||Dense Layer-wise (_𝑠_=1)|100.4|100.2|100.4|100.4|**100.3**|100.2|100.4|
|Kimi-Linear-48B-A3B|No-Anchor (_𝑠_=1)|_63.0_|_67.6_|_71.1_|_75.9_|_81.1_|_86.1_|_89.2_|
||No-Anchor (_𝑠_=8)|_60.6_|_63.4_|_68.0_|_74.0_|_81.4_|_86.1_|90.1|
||Group-wise (_𝑠_=1)|_88.2_|90.6|91.6|93.6|**95.1**|95.7|99.1|
||Dense Layer-wise (_𝑠_=1)|_89.7_|90.5|_88.5_|_89.6_|90.9|92.7|97.1|
|Granite-4.0-H-Tiny|No-Anchor (_𝑠_=1)|_17.3_|_20.1_|_21.6_|_26.0_|_30.8_|_40.1_|_50.4_|
||No-Anchor (_𝑠_=8)|_23.0_|_23.8_|_29.2_|_32.1_|**_38.7_**|_47.7_|_57.2_|
||Group-wise (_𝑠_=1)|_21.0_|_23.7_|_24.2_|_24.7_|_30.4_|_38.5_|_52.3_|
||Dense Layer-wise (_𝑠_=1)|_24.7_|_25.6_|_26.6_|_26.1_|_27.7_|_28.5_|_34.3_|



**95.1–99.1%** on RULER-7 but plateaus at 79–84% on QA-3. Token-level inspection reveals that Kimi’s QA loss is _format_ , not _content_ : suffix-only replay drops the opening system instruction ( _“Give only the answer, no explanation”_ , tokens 5–22), causing verbose answers that penalize token-F1 while preserving 97–103% answer recall and 96.2% on 

niah8k/qa18k. Replaying a 64-token prefix header alongside the suffix restores Kimi’s QA F1 (+28–35 pp), but **severely degrades GDN models** (22/30 paired comparisons significantly worse across 4B/OLMo/27B, e.g., −25.7 pp on 4B qa116k and −78.6 pp on OLMo vt16k), because injecting undamped prefix tokens into a zero-initialized GDN state 

**Table 9.** LongBench QA-3 quality retention (%full) across all six models, four replay schemes, and seven replay budgets _𝑘_ .

|Model|Replay Scheme|_𝑘_=16|_𝑘_=32|_𝑘_=64|_𝑘_=128|_𝑘_=256|_𝑘_=512|_𝑘_=1024|
|---|---|---|---|---|---|---|---|---|
|OLMo-Hybrid-7B|No-Anchor (_𝑠_=1)|_67.9_|_68.0_|_67.8_|_72.8_|_76.8_|_78.4_|_83.6_|
||No-Anchor (_𝑠_=8)|_64.6_|_67.2_|_71.0_|_72.8_|_80.0_|_77.7_|_81.7_|
||Group-wise (_𝑠_=1)|_86.6_|_88.5_|92.0|94.0|95.1|97.4|101.7|
||Dense Layer-wise (_𝑠_=1)|95.4|94.7|96.6|94.8|**96.0**|98.0|99.0|
|Qwen3.5-4B|No-Anchor (_𝑠_=1)|_88.0_|93.0|91.9|94.3|96.5|97.7|102.1|
||No-Anchor (_𝑠_=8)|_89.7_|90.9|92.3|93.1|94.9|98.7|101.4|
||Group-wise (_𝑠_=1)|97.5|98.0|98.6|98.1|98.6|100.5|99.2|
||Dense Layer-wise (_𝑠_=1)|99.0|99.6|99.9|100.8|**100.4**|99.6|99.0|
|Qwen3.6-27B|No-Anchor (_𝑠_=1)|95.5|97.2|97.0|97.3|97.0|98.3|98.3|
||No-Anchor (_𝑠_=8)|95.1|97.7|97.1|97.6|98.7|99.6|101.8|
||Group-wise (_𝑠_=1)|99.4|99.0|98.2|99.9|**99.7**|98.4|99.2|
||Dense Layer-wise (_𝑠_=1)|99.1|98.4|99.6|99.1|98.5|99.6|100.8|
|Qwen3.8-Flash-Next|No-Anchor (_𝑠_=1)|93.1|91.4|93.4|93.8|95.5|97.2|98.8|
||No-Anchor (_𝑠_=8)|94.3|92.1|92.3|94.6|95.4|96.5|96.6|
||Group-wise (_𝑠_=1)|97.5|96.4|99.0|98.6|99.2|99.6|99.2|
||Dense Layer-wise (_𝑠_=1)|99.3|98.8|100.9|100.0|**99.8**|99.5|98.9|
|Kimi-Linear-48B-A3B|No-Anchor (_𝑠_=1)|_60.8_|_59.5_|_60.8_|_65.2_|_66.6_|_69.5_|_71.6_|
||No-Anchor (_𝑠_=8)|_60.8_|_62.1_|_62.7_|_64.9_|_66.7_|_73.4_|_72.2_|
||Group-wise (_𝑠_=1)|_78.9_|_80.4_|_79.3_|_80.9_|**_80.4_**|_81.8_|_84.2_|
||Dense Layer-wise (_𝑠_=1)|_77.7_|_77.6_|_76.5_|_77.3_|_77.1_|_80.0_|_82.6_|
|Granite-4.0-H-Tiny|No-Anchor (_𝑠_=1)|_60.7_|_60.9_|_62.6_|_61.0_|_66.5_|_69.2_|_78.4_|
||No-Anchor (_𝑠_=8)|_53.2_|_56.3_|_61.3_|_57.7_|_67.6_|_61.4_|_59.7_|
||Group-wise (_𝑠_=1)|_64.3_|_64.9_|_66.8_|_70.8_|**_78.0_**|_79.6_|_81.6_|
||Dense Layer-wise (_𝑠_=1)|_63.3_|_63.7_|_65.0_|_70.7_|_70.2_|_68.8_|_73.2_|



over-weights early tokens that would have decayed in the full pass. 

**_LongBench Summarization (gov_report32k)._** Across all four arms on OLMo-Hybrid-7B re-scored with a uniform ROUGE-L implementation (eliminating an LCS fallback discrepancy in early runs), gov_report32k retention stays at 94.7–100.2% across every _𝑘_ ∈{16 _.._ 1024} and every scheme (including zero-anchor), confirming that abstractive summarization is far less sensitive to state approximation than exact retrieval or variable tracking. 

## C Deferred Serving Measurements, Ablations, and Memory Budgets

This appendix restores the detailed serving tables and ablations deferred from Section 7 due to space constraints. 

### C.1 LooGLE Document QA with Host KV Caching

Table 10 details the LooGLE document-QA measurements summarized in Section 7.5. The 4.6M-token working set exceeds the 983K-token device KV pool several times over. With an 8 GB pinned host anchor pool (7% of the host KV cache), SuffixReplay sustains a 0.62–0.63 hit rate against SGLang’s 0.34–0.36, cuts median TTFT by 7.2–12.4× at 0.5–2 req/s, and avoids queue saturation at 4 req/s (1.83× higher throughput).

**Table 10.** LooGLE document QA with host KV caching on Qwen3.5-4B under Poisson arrivals. The anchor host pool is sized to the host KV cache (8 GB pinned DRAM).

| Metric | 0.5 req/s SGLang | 0.5 req/s ours | 1 req/s SGLang | 1 req/s ours | 2 req/s SGLang | 2 req/s ours | 4 req/s SGLang | 4 req/s ours |
|---|---|---|---|---|---|---|---|---|
|hit rate|0.34|0.62|0.35|0.62|0.36|0.63|0.36|0.63|
|TTFT p50 (s)|0.43|0.06|0.62|0.05|1.31|0.16|94.2|15.7|
|TTFT p95 (s)|1.43|1.04|1.99|1.22|4.81|2.45|170|26.3|
|throughput (req/s)|0.50|0.50|1.00|1.00|2.01|2.00|2.37|4.33|



### C.2 Synchronized Branching Overhead and Mechanism Ablations

SuffixReplay pays _𝑘_ rows of replay per non-leaf hit, which is most visible when many hits branch at the exact same checkpointed boundary in the same scheduler step. Table 11 constructs this worst case on NarrativeQA with 32 concurrent sessions. With fixed 512-token outputs, all 32 sessions finish and re-branch in lock-step, raising median TTFT to 2.6× SGLang’s at _𝑘_ max = 512 (1.6× at _𝑘_ max = 128). Drawing output lengths from 256–768 tokens breaks this lock-step synchrony and brings median TTFT to parity (48 vs. 46 ms), with throughput virtually identical (9.0–9.1 vs. 9.2 req/s). 

Table 12 isolates the contribution of each serving mechanism. Disabling zero-copy leaf hand-over (LEAF-2) drops continuation throughput by 11%; disabling the asynchronous finish path costs 2%; disabling replay batching increases lockstep NQA median TTFT by 43%; and tightening _𝑘_ max from 512 to 128 cuts lock-step median TTFT from 217 ms to 134 ms while preserving Qwen3.5-4B quality (Table 3). 

**Table 11.** Synchronized (fixed 512-token) vs. varied-length (256–768 tokens) NQA branching with 32 concurrent Qwen3.5-4B sessions in HBM-only serving.

|TTFT (ms)|SGLang|ours _k_ max=512|256|128|
|---|---|---|---|---|
|lock-step, p50|82|217|150|134|
|lock-step, p95|101|261|183|166|
|varied-length outputs, p50|46|48|51|51|
|varied-length outputs, p95|91|238|161|159|
|throughput (req/s)|9.2|9.0|9.1|9.1|



**Table 12.** Ablations of replay and request-boundary mechanisms on Qwen3.5-4B in HBM-only serving.

|mechanism off|workload|on|off|
|---|---|---|---|
|zero-copy hand-over (LEAF-2)|continuation, _𝑁_=32, req/s|32.2|28.7 (−11 %)|
|async finish path|continuation, _𝑁_=32, req/s|33.4|32.7 (−2 %)|
|replay batching|NQA lock-step, TTFT p50 (ms)|217|310 (+43 %)|
|replay cap (_𝑘_ max 512→128)|NQA lock-step, TTFT p50 (ms)|217|134|



**Table 13.** Memory budget on one H800 GPU from server start-up logs. SGLang uses checkpoint storage, while SuffixReplay stores _𝜌_ = 1/16 anchors alongside the KV cache.

| Metric | Qwen3.5-4B SGLang | Qwen3.5-4B ours | Qwen3.6-27B-FP8 SGLang | Qwen3.6-27B-FP8 ours |
|---|---|---|---|---|
|state bytes per cached token|6,286|2,240|18,946|9,600|
|linear-state pool in HBM (GB)|29.9|19.9|16.1|11.9|
|anchor device pool in HBM (GB)|–|4.7|–|4.1|
|anchor host pool, pinned DRAM (GB)|–|4.7|–|19.9|
|KV pool (K tokens)|983|1,180|297|318|



### C.3 Detailed Memory Budget Breakdown

Table 13 reports the start-up HBM and pinned host memory budgets on a single H800 GPU. Because SuffixReplay eliminates long-lived checkpoint retention in HBM, its smaller linear-state pool (19.9 vs. 29.9 GB on 4B; 11.9 vs. 16.1 GB on 27B) more than pays for the GPU anchor device pool (4.7 / 4.1 GB), expanding the resident KV pool from 983K to 1.18M tokens on 4B and from 297K to 318K tokens on 27B. 

## D Extended Post-Submission System and Correctness Evaluations

Following our initial submission, we conducted a comprehensive set of follow-up experiments evaluating multi-turn error stability, cross-engine baselines (vLLM), cache-eviction policies (Marconi), host-memory partitioning, tensor parallelism (TP) and MoE scaling, and predictability of forgetting metrics. 

### D.1 Multi-Turn Chained Replay Stability

A natural concern for approximate state reconstruction is whether errors compound across multi-turn conversations: if turn _𝑡_ starts from a replayed state and writes new KV 

pages and anchors that turn _𝑡_ + 1 subsequently replays, does generation quality drift over time? 

We test this directly on 138 long documents from LooGLE (13K–83K tokens, 4–8 questions per session, 964 requests per arm) on both Qwen3.5-4B and Qwen3.6-27B-FP8 using the live SGLang serving stack. Each session compares four arms against a paired cold full-prefill reference on identical token histories: (i) c_k256 (chained replay, LEAF-2 disabled, worst-case replay every turn at _𝑘_ = 256), (ii) c_k16 (chained stress test at _𝑘_ = 16), (iii) u_k256 (unchained control: flushes and cold-stores the history before each turn so every turn undergoes exactly one replay), and (iv) leaf_k256 (production LEAF-2 continuation path). 

**_Results._** Across both models, **chained replay exhibits no systematic error accumulation** : 

- **Paired first-token KL divergence (c_k256** − **u_k256):** On 4B, turns 2–4 are statistically indistinguishable from zero (t2: −0.006 [−0.017 _,_ +0.006], _𝑛_ = 138; t3: +0.002; t4: +0.008; t5: −0.029). On 27B, 6 of 7 turns include zero in the 95% CI (only t5 shows +0.093 [+0.021 _,_ +0.199], _𝑛_ = 46, without multiple-comparison correction). 

- **Paired task score (LooGLE token-F1, 4000-sample session-clustered bootstrap, turns 2–8):** On 4B (389 pairs, 138 sessions), ΔF1 = +0.0035 (95% CI [−0.0066, +0.0148], or +1.5 [−2.7, +6.0] %full); on 27B (401 pairs, 138 sessions), ΔF1 = −0.0061 ([−0.0217, +0.0070], or −1.8 [−6.6, +2.1] %full). 

- **Production continuation path (leaf_k256):** 952/964 (4B) and 950/964 (27B) turns take exact LEAF-2 handover ( _𝑘_ = 0), maintaining flat per-turn KL of ≈ 0.03–0.06 (slope +0.0017 on 4B, +0.0004 on 27B, both CIs containing zero). 

### D.2 Cross-Engine Comparison with vLLM and Memory-Pool Sizing

We evaluate SuffixReplay against both stock SGLang and vLLM (v0.30.0, hybrid unified-page prefix caching, equal 63.63 GB total cache byte budget on Qwen3.5-4B and matched budgets on Qwen3.6-27B) across 92 workload cells (2 interleaved rounds each, zero errors). 

**_Branching and continuation workloads._** On all branching and continuation workloads, SuffixReplay achieves the lowest latency across all three engines. On 4B, median TTFT (SGLang / vLLM / SuffixReplay) is 191 / 105 / **44 ms** on ToolMind-long ( _𝜆_ = 2), 109 / 80 / **36 ms** at 16K context, 200 / 1201 / **75 ms** on shrinking-prefix 35K ( _𝐶_ = 8, where vLLM’s hit rate drops to 0.13), 1563 / 162 / **55 ms** on ShareGPT ( _𝜆_ = 8), and 4911 / 9260 / **170 ms** on SWE-rebench ( _𝜆_ = 2). On 27B ToolMind-mid ( _𝜆_ = 4), median TTFT is 7505 / 3153 / **274 ms** . On high-hit continuation ( _𝑁_ = 16), throughput is 27.6 / 20.7 / **28.7 req/s** on 4B and 11.3 / 7.7 / **11.8 req/s** on 27B. 

**_HBM-only capacity and the role of unified page pools._** On HBM-only capacity-bound workloads (64K documents _𝑁_ = 24, LooGLE HBM _𝜆_ = 2), vLLM outperforms our original static-partition configuration (pk256): 0.66 s vs. 12.3 s on HCAP _𝑁_ = 24 and 1.52 s vs. 12.8 s on LooGLE _𝜆_ = 2. An equal-token control (limiting vLLM to 983K tokens) reverses this completely (vLLM 36.3 s vs. SGLang 26.7 s vs. SuffixReplay 15.3 s on LooGLE _𝜆_ = 2), proving that vLLM’s capacity advantage comes entirely from its **unified hybrid page pool** —allocating linear states on demand from the same pool as KV pages, yielding ∼ 1.90M effective KV tokens versus our static 1.10M (which also left 3.53 GB unused relative to the 63.63 GB budget). 

To quantify how much static right-sizing recovers within SGLang without rewriting the allocator, Table 14 evaluates two equal-budget (63.63 GB) configurations: pk256R (360 state slots sized to ShareGPT’s 342-slot peak, 1.28M KV tokens) and pk256Rc (243 state slots, 1.45M KV tokens). Rightsizing recovers **48–116%** of the gap to vLLM—beating vLLM by 2.3× on HCAP _𝑁_ = 16 (107 vs. 251 ms) and closing 92–95% of the gap on LooGLE _𝜆_ = 2/4. However, because real-time state-slot demand varies by **5–17** × across workloads (20–64 slots on HCAP/LooGLE vs. 342 slots on ShareGPT _𝜆_ = 8), no single static split is simultaneously optimal for both regimes: pk256Rc increases ShareGPT _𝜆_ = 8 p50 by 15 ms (still 2.4× faster than vLLM’s 163 ms), while still capping static KV at 1.45M below HCAP _𝑁_ = 24’s 1.68M peak. Integrating SuffixReplay onto a unified paged memory pool is therefore orthogonal and directly additive (Appendix E). 

### D.3 Comparison with Marconi Checkpoint Policies

Because Marconi [20] is released as a trace-driven simulator and its branch-point admission is already incorporated in SGLang, we evaluate Marconi’s unmodified upstream simulator on all five of our real serving traces (16,552 total requests, Qwen3.5-4B byte geometry: 32,768 B/tok KV, 51.5 MB checkpoint, 2,240 B/tok anchor) across cache budgets from 2 GB to 128 GB. We compare vLLM+ (every 32 tokens), V1 (request-end + branch-point LRU), V2 (Marconi online FLOP-aware eviction), V3 (oracle _𝛼_ ), V2+pe (adding prefill-end checkpoints), and SuffixReplay (both raw hit rate and effective hit rate after deducting _𝑘_ = 256 replayed tokens per non-leaf hit). 

Table 15 shows that on all three branching traces, SuffixReplay (even after deducting replay tokens) outperforms the best checkpoint policy—including oracle _𝛼_ and prefill-end checkpoints—by **+2.4 to +24.6 pp across every cache size from 2 GB to 128 GB** . On continuation-dominated traces (ShareGPT, SWE-rebench), the two are within 0.1–3 pp at serving scale; Marconi’s FLOP-aware eviction helps only under extreme memory pressure (2–4 GB on ShareGPT, up to 15 pp) and is strictly orthogonal to SuffixReplay: it can be layered directly on top of SuffixReplay’s anchor cache to decide which prefix subtrees to evict. 

### D.4 Host-Pool Partitioning and Tensor-Parallel / MoE Scaling

**_Clarification on SGLang host-pool partitioning._** Post-submission instrumentation of SGLang 0.5.18 clarifies the exact root cause of SGLang’s host-memory capacity cliff in Figure 12: SGLang _does_ offload mamba checkpoints to host DRAM, but splits the 128 GB host budget proportionally to its device pools (64.8 GB KV / 63.2 GB mamba on 4B). At _𝑁_ = 32 64K-token documents, the 64.8 GB host KV partition fills while host mamba is only 26% utilized, evicting entire documents. Manually patching SGLang’s split to KV88/mamba40 recovers throughput at _𝑁_ = 32 (2.60 vs. SuffixReplay’s 2.56 req/s), but at _𝑁_ = 48 **no host split can save native checkpointing** (stock 0.59, KV88 0.72, KV115 0.59 vs. SuffixReplay **2.63 req/s** at 0.851 hit rate), because native checkpointing requires ≈ 2.95 GB/doc (2.29 GB KV + 0.66 GB checkpoints) ×48 ≈ 142 GB _>_ 128 GB, whereas SuffixReplay requires only ≈ 2.45 GB/doc (2.29 GB KV + 0.156 GB anchors) ×48 ≈ 117 GB. 

**_Tensor parallelism (TP) and MoE scaling._** We extended SuffixReplay to multi-GPU tensor parallelism and MoE architectures, validating on **Qwen3.6-27B (TP=2)** and **Qwen3-Next-80B-A3B MoE (TP=4)** . Because residual hidden states are replicated across TP ranks after all-reduce, SuffixReplay **column-shards anchors across ranks** (1/TP bytes per rank: 9 _,_ 600 → 4 _,_ 800 B/tok/rank on 27B TP=2, expanding KV capacity from 810K to 914K tokens; 2 _,_ 816 → 704 B/tok/rank on Qwen3-Next-80B TP=4) and reconstructs them via a single batched all_gather before replay. During TP bring-up, we also identified and fixed a subtle fused-all-reduce hazard: under TP _>_ 1, SGLang fuses the FA MLP all-reduce into the successor layer’s add-RMSNorm for batches ≤ 2048 tokens, so capturing anchors at the FA layer output would record rank-local partial sums; moving anchor capture to the successor layer’s post-prepare_attn residual guarantees exact, rank-consistent anchors. Both 27B TP=2 and Qwen3-Next-80B TP=4 pass full 2,698-request continuation suites with zero errors and zero fallbacks. On the 64K-document host-offload capacity sweep for **27B TP=2** (hit-rate ceiling 0.80), all arms match at _𝑁_ = 24 (1.52 req/s), stock native collapses at _𝑁_ = 32 (0.53 vs. hand-tuned natkv89 1.44 vs. SuffixReplay 1.50 req/s), hand-tuned natkv89 degrades at _𝑁_ = 40 (0.96 vs. 1.37) and collapses at _𝑁_ = 48 (0.075 hit / 0.33 req/s), while SuffixReplay sustains full **0.800 hit rate and 1.47 req/s** (4.7× native, 4.5× hand-tuned) until all systems exceed host DRAM at _𝑁_ = 56. 

### D.5 Forgetting Metrics and Cold-Store Quality Verification

**_Can simple forgetting probes predict cross-model replay quality?_** Across five models (OLMo, 4B, 27B, Granite, Kimi), we measured state truncation error (L2), readout error, query-token logit KL, and static per-head decay distributions 

**Table 14.** Equal-byte-budget (63.63 GB, HBM-only, Qwen3.5-4B) comparison across stock SGLang (nat), SuffixReplay (pk256, right-sized pk256R with 360 state slots / 1.28M KV, and capacity-tuned pk256Rc with 243 slots / 1.45M KV), and vLLM (unified hybrid pool, 1.90M KV-equivalent). Each entry reports TTFT p50 (ms) / throughput (req/s) / token hit rate. 

|Workload|SGLang (nat)|SuffixReplay (pk256)|SuffixReplay (pk256R)|SuffixReplay (pk256Rc)|vLLM (unified)|
|---|---|---|---|---|---|
|HCAP_𝑁_=16 (64K docs)|4256 / 0.97 / 0.48|1170 / 1.99 / 0.90|**107 / 2.91 / 1.00**|**108 / 2.96 / 1.00**|251 / 2.59 / 1.00|
|HCAP_𝑁_=24 (64K docs)|17437 / 0.63 / 0.14|14240 / 0.75 / 0.29|7277 / 0.87 / 0.39|5025 / 0.98 / 0.46|**660 / 2.10 / 0.87**|
|LooGLE HBM_𝜆_=2|23539 / 1.84 / 0.19|12764 / 1.92 / 0.23|4404 / 1.98 / 0.28|2399 / 1.99 / 0.31|**1518 / 1.99 / 0.29**|
|LooGLE HBM_𝜆_=4|148948 / 1.77 / 0.19|138063 / 1.85 / 0.23|122059 / 1.98 / 0.28|106598 / 2.11 / 0.30|**104978 / 2.13 / 0.25**|
|ShareGPT_𝜆_=8|1575 / 21.9 / 0.52|**54 / 24.9 / 0.92**|59 / 24.5 / 0.88|69 / 24.3 / 0.76|163 / 22.7 / 0.67|
|Continuation_𝑁_=32|67 / 33.2 / 0.97|64 / 33.5 / 0.97|**62 / 33.9 / 0.97**|63 / 33.7 / 0.97|181 / 28.5 / 0.97|



**Table 15.** Token hit rate (%) in Marconi’s upstream simulator at serving-scale budget (63.58 GB, Qwen3.5-4B geometry). ours (eff) deducts _𝑘_ = 256 replayed tokens per non-leaf hit.

|Trace|vLLM+|V1|V2|V3|V2+pe|**ours**|**ours (eff)**|
|---|---|---|---|---|---|---|---|
|ToolMind mid|30.8|49.4|49.4|49.4|56.4|**77.3**|**73.2**|
|ToolMind mixed|34.0|57.6|58.5|66.8|60.2|**81.3**|**76.8**|
|ToolMind long|3.3|45.6|46.1|46.4|50.4|**76.0**|**75.0**|
|ShareGPT|92.1|92.2|92.2|92.2|92.2|92.1|92.1|
|SWE-rebench|42.0|89.7|91.1|91.1|89.3|90.5|90.2|



( _𝛼_ ). None of these scalar metrics alone ranks end-to-end replay quality across architectures: at _𝑘_ = 128, median L2 state error ranks Granite (0.31) _<_ 27B (0.66) _<_ 4B (0.70) _<_ OLMo (0.73–0.78) _<_ Kimi (0.87–0.90), nearly inverted from actual task quality; similarly, median static decay _𝛼_ is high (slow decay) on Qwen3.5-4B (0.973) and Qwen3.6-27B (0.980) yet both achieve 99%+ quality at _𝑘_ = 16, whereas Kimi has faster median decay (0.472) yet suffers format-instruction loss. End-to-end task calibration (Appendix B) therefore remains essential when onboarding new hybrid architectures. 

**_Serving-stack cold-store quality verification._** Evaluating SuffixReplay’s quality directly on the live SGLang serving stack (worst-case noleaf mode, strict cold store with cache flushed between samples) confirms per-sample parity with the Hugging Face reference implementation (e.g., 4B qa116k 98.2% on both stacks). Cold-store reconstruction also resolved a warm-store artifact affecting a subset of small- _𝑘_ cells in early serving-stack tests, raising 4B RULER qa116k at _𝑘_ = 16 from 75.5% to 96.4% and confirming ≥ 98.4% RULER retention across both 4B and 27B. 

## E Future Directions and Extended Design Space

The empirical results in Appendices B–D expose a rich algorithmic and systems design space for prefix caching in hybrid LLMs. Below we outline nine concrete research directions that extend SuffixReplay along anchor granularity, sparse-attention hybridization, adaptive budgeting, exact–approximate caching, memory management, scheduling, and model co-design.

**_1. Anchor-Free and Tiered-Granularity Replay._** Appendix B demonstrates that while group-wise anchors are indispensable for smaller or older GDN models (OLMo-Hybrid-7B) and KDA models (Kimi-Linear), newer large-scale GDN models (Qwen3.6-27B, Qwen3.8-Flash-Next) achieve 96.5–99.6% RULER retention with _zero stored anchors_ at _𝑘_ ≥ 256 (and 92.9% at _𝑘_ = 16 on Qwen3.8). A natural extension is **tiered-granularity replay** : dynamically selecting among zero-anchor (contiguous or strided _𝑠 >_ 1), group-wise sparse anchors, and selective per-layer anchors based on model family, available HBM/host capacity, and request SLA. Even within a single model, early groups or cold host-resident prefixes can drop anchors entirely and fall back to strided no-anchor replay, trading a small amount of extra prefill compute for zero anchor storage. 

**_2. Cross-Attention Replay under Sparse-Attention Hybrids._** A primary reason SuffixReplay places an anchor at the entry of every linear-attention group ( _𝐴_ = _𝐺_ − 1) is to avoid crossing full-attention layers during replay: executing a dense full-attention layer over _𝑘_ replayed tokens against a matched prefix of length _𝑛_ incurs O( _𝑘_ · _𝑛_ ) compute and KV-bandwidth cost, breaking context-length independence. However, when the attention layers in a hybrid architecture adopt **sparse attention** (e.g., sliding-window attention with window _𝑊_ , block-sparse/top- _𝐵_ selection, or sink-plus-window attention), each attention layer’s replay cost becomes bounded by O( _𝑘_ · _𝑊_ ) or O( _𝑘_ · _𝐵_ )— _independent of total prefix length 𝑛_ . This fundamentally alters the anchor placement trade-off: replay can now cross sparse-attention layers without incurring O( _𝑛_ ) overhead, enabling **super-group anchor sparsity** (storing one anchor every _𝑀 >_ 1 groups to cut anchor storage by another _𝑀_ × while still bounding depth-wise error propagation) or full **anchor-free replay** ( _𝐴_ = 0) on replay-tolerant models such as Qwen3.6/3.8, while simultaneously bounding the set of cached KV blocks that must be resident in HBM during state reconstruction. 

**_3. Dynamic Per-Request, Per-Layer, and Per-Head Replay Budgets._** Our current system uses a single offline-calibrated cap _𝑘_ max per model. In practice, effective forgetting horizons vary dramatically across layers, attention heads, and input domains (e.g., summarization tolerates _𝑘_ = 16 even on OLMo, whereas variable tracking requires larger _𝑘_ ). Future systems can allocate **heterogeneous budgets** _𝑘ℓ_ **per layer or per head** —guided either by online decay-gate telemetry ($\prod_t \alpha_{\ell,h,t}$ tracked during prefill) or by lightweight convergence checks that stop replaying a group once its state update norm falls below a threshold. Combining layer-adaptive _𝑘ℓ_ with task- or entropy-aware request budgeting can cut average replay FLOPs well below static worst-case caps. 

**_4. Hybrid Checkpoint and SuffixReplay Caching (Dual-Mode Serving)._** Exact checkpointing and approximate suffix replay occupy complementary operating points—and our serving design already combines them at request ends via zero-copy leaf hand-over (LEAF-2). Generalizing this synergy yields a unified **dual-mode hybrid cache** : (i) retaining sparse exact checkpoints at high-reuse structural boundaries (e.g., turn ends or hot branch points) and for slow-decay or high-Lin:FA layers (such as Granite’s 9:1 Mamba-2 chains in Appendix B, which resist short-suffix approximation), while (ii) relying on SuffixReplay’s sparse anchors to serve arbitrary mid-context page boundaries, evicted checkpoints, and fast-decay GDN layers without checkpoint-placement restrictions. Under tight memory budgets, Marconi-style FLOP-aware admission and eviction [20] can govern which checkpoints and anchor subtrees to retain. 

**_5. Anchor Compression, Quantization, and Content-Aware Selection._** Anchors are currently stored in BF16 with uniform or page-tail dense sampling. Because linear-attention replay is already an approximation, anchors are highly amenable to **FP8/INT4 quantization** , low-rank projection, or delta encoding across adjacent rows—potentially shrinking anchor storage by another 2–4× to _<_ 1 KiB/token. Orthogonally, content-aware anchor placement can bias token retention toward high-salience boundaries (e.g., system prompts, tool-call delimiters, or high-entropy tokens). In particular, Appendix B’s Kimi analysis motivates **decay-weighted prefix-header + suffix hybrid replay** : replaying a small prefix header scaled by each head’s cumulative decay factor $\prod_t \alpha_t$ (requiring only one scalar per head per prefix) to preserve opening format instructions on slow-decay KDA channels without over-weighting decayed prefix tokens on GDN layers. 

**_6. Unified Elastic Memory Pools and Disaggregated Multi-Tier Anchor Storage._** Appendix D.2 demonstrates that static partitioning between KV cache, linear states, and anchors leaves substantial capacity on the table because active state-slot demand varies by 5–17× across workloads. Integrating SuffixReplay into a **unified elastic page pool** , 

where KV pages, active linear states/checkpoints, and anchor blocks share a single physical allocator so idle state capacity dynamically serves KV pages, will combine vLLM’s HBM capacity efficiency with SuffixReplay’s branching latency and host-offload advantages. At cluster scale, because anchors are immutable, page-aligned, and 1/TP-shardable (Appendix D.4), they map cleanly onto **disaggregated prefill–decode (PD) serving** and multi-tier distributed KV stores (DRAM/NVMe/RDMA, e.g., Mooncake [21]), enabling zero-checkpoint cross-node prefix migration and asynchronous prefetching of anchors ahead of KV page transfers. 

**_7. Batch-Coalesced, Tree-Aware, and Speculative Replay Scheduling._** Table 11 shows that the sole remaining latency overhead of SuffixReplay occurs under lock-step replay bursts when many concurrent requests hit the same prefix in a single scheduler step. Three scheduling optimizations directly eliminate this bottleneck: (i) **prefix-tree replay coalescing** , which executes a single shared suffix replay for all requests hitting the same node (or overlapping suffix segments) in a batch and broadcasts the resulting state; (ii) **speculative replay overlapped with host KV load-back** , launching anchor fetch and state reconstruction as soon as a radix-tree match succeeds while full-attention KV pages are still transferring over PCIe/RDMA; and (iii) **cross-layer fusion of our state-only group replay path** , further reducing kernel-launch overhead and pacing replay bursts across scheduler steps. 

**_8. Position-Independent and Multi-Branch Context Composition._** SuffixReplay currently targets exact prefix reuse. Extending anchor-based state reconstruction to **position-independent caching (PIC)** [6, 13, 37]—where RAG documents or agent memory chunks are reordered, inserted, or edited mid-context—requires stitching linear states across chunk boundaries. Rather than recomputing an entire composed document from scratch, a serving engine can reuse cached per-chunk KV and anchor blocks and replay only a bounded boundary window around each splice point, naturally unifying SuffixReplay with tree-of-thought [38], MCTS, and multi-agent context sharing. 

**_9. Training-Time and Architectural Co-Design for Replay-Friendly Hybrids._** Finally, Appendix B reveals that replay sensitivity is an emergent property of model architecture and training dynamics: Qwen3.8-Flash-Next is nearly lossless even with zero-anchor _𝑘_ = 16 replay, whereas Granite-4.0-H-Tiny (9:1 Mamba-2) degrades sharply even at _𝑘_ = 1024. Incorporating **replay-friendliness as a training-time objective** —for instance, regularizing effective decay horizons in linear layers, bounding minimum forgetting rates (while delegating ultra-long-range recall to full-attention layers), or training with stochastic state-reset / suffix-replay augmentation—could produce future hybrid LLMs that guarantee lossless state reconstruction at _𝑘_ ≤ 16–32 with minimal or zero anchor storage by design.
