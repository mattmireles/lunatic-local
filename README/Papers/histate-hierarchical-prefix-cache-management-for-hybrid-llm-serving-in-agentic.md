# HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads

> **Paper metadata**
>
> - **Authors:** Zaifeng Pan, Lucas Wang, Xinwei Qiang, Yanbo Zhou, Chang Chen, Zhengding Hu, Yue Guan, Yufei Ding
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-10-30
> - **Identifier:** arXiv:2610.41508v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2610.41508v1)
> - **Ingest source:** `README/Papers/pdfs/histate-hierarchical-prefix-cache-management-for-hybrid-llm-serving-in-agentic-workloads.pdf` ([PDF](https://arxiv.org/pdf/2610.41508))
> - **Source SHA-256:** `9ecd4e1044147f89cc08efc13cd040cae393efa08c6d14dd79bd79b64e742dd9`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Premix: Towards Optimal Caching for Hybrid LLM Serving](./premix-towards-optimal-caching-for-hybrid-llm-serving.md) — Compare the boundary required for an exact recurrent cache hit.
- [Obligo: Serving Hybrid LLM Agents via Recovery Obligations](./obligo-serving-hybrid-llm-agents-via-recovery-obligations.md) — Compare the boundary required for an exact recurrent cache hit.
- **Papers:** [FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models](./frontierreplay-split-free-exact-prefix-caching-for-hybrid-language-models.md) — cites this paper (arXiv:2610.41508)

---

# HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads

**Zaifeng Pan**<sup>* 1</sup> **Lucas Wang**<sup>* 1</sup> **Xinwei Qiang**<sup>1</sup> **Yanbo Zhou**<sup>1</sup> **Chang Chen**<sup>1</sup> **Zhengding Hu**<sup>1</sup> **Yue Guan**<sup>1</sup> **Yufei Ding**<sup>1</sup>

*Equal contribution 1University of California, San Diego, CA, USA. Correspondence to: Zaifeng Pan <zapan@ucsd.edu>.

## ABSTRACT

Hybrid large language models combine full-attention and recurrent linear layers to reduce inference costs. Prefix caching can further reduce redundant computation across requests, but a recurrent checkpoint cannot recover an earlier state corresponding to a shorter prefix. Existing hybrid prefix caching systems retain checkpoints at selected boundaries to support common reuse patterns in conventional conversations. However, agent workloads modify and revisit earlier contexts, exposing reusable prefixes whose checkpoints were never saved or have already been evicted. A straightforward approach is to retain more checkpoints to reduce recomputation, but their cumulative footprint can displace reusable prefixes from other sessions and cause additional cache misses. To address these problems, we present HiState, a prefix cache management system for hybrid models serving agent workloads. Our key observation is that prefix reuse accesses all matching key-value (KV) entries but only one recurrent checkpoint, regardless of how many checkpoints are retained. This asymmetry allows HiState to retain historical checkpoints on SSD while prioritizing fast memory for KV entries: each hit retrieves only one checkpoint whose size is independent of context length. Within this hierarchy, we propose adaptive interval control to balance checkpoint storage against recomputation, and unified eviction to coordinate checkpoint sparsification with reclamation of stale trajectories. We implement HiState on top of vLLM and evaluate it on two public coding-agent trace datasets and controlled microbenchmarks. On real agent traces, HiState achieves up to 5.73× and 5.44× speedups in p99 TTFT over vLLM-Marconi and SGLang-HiCache, respectively.

## 1 INTRODUCTION

Hybrid large language models (LLMs) combine full-attention layers with recurrent layers such as linear attention and state space models (Lieber et al., 2024; Glorioso et al., 2024; Waleffe et al., 2024; Kimi Team et al., 2025; 2026; Qwen Team, 2026). In full-attention layers, the key-value (KV) cache grows with sequence length, and each decoding step accesses the KV tensors of preceding tokens. Recurrent layers instead update a fixed-size state that summarizes the preceding context, reducing the computation and memory required by these layers (Katharopoulos et al., 2020; Gu & Dao, 2023).

Prefix caching (Gao et al., 2024; Yu et al., 2025; Qin et al., 2025; Pan et al., 2025c; Liu et al., 2025) reuses previously computed model states across requests with shared prefixes, avoiding redundant prefill computation and reducing time-to-first-token (TTFT). For full-attention models, systems such as SGLang (Zheng et al., 2024) organize token-level KV entries in a radix tree, enabling reuse at intermediate prefix boundaries subject to cache block granularity. However, a recurrent state represents an entire prefix and cannot be truncated to recover the state of a shorter one (Pan et al., 2025a). Hybrid prefix reuse therefore requires both the attention KV cache and a recurrent-state checkpoint at or before the matching boundary. The system must recompute any intervening tokens from the checkpoint, or the entire prefix if no earlier checkpoint is available.

Existing hybrid caching strategies exploit recurring prefix boundaries to limit checkpoint storage. For example, Marconi (Pan et al., 2025a) saves states at observed branching points and the last decoded token. These choices capture common reuse patterns in question answering and conversations, where requests share a fixed system prompt or append to the preceding context.

However, agent workloads (Yao et al., 2023; Yang et al., 2024; Steinberger & OpenClaw Community, 2026; LangChain, 2026) introduce more diverse prefix reuse patterns through dynamic context construction. During task execution, agent harnesses may edit earlier tool outputs, compact selected context segments, or rewind to a previous context before exploring a different execution branch (Ji, 2025; LangChain, 2025; Curme & Daugherty, 2026; Anthropic, 2025; Pan et al., 2026c). These operations can move the prefix-reuse boundary to an internal position without a saved checkpoint, requiring recomputation even when the matching KV cache remains available. Moreover, reuse at a previously checkpointed boundary may occur only after intervening requests have caused that checkpoint’s eviction. Supporting agent workloads therefore requires deciding both where to save checkpoints and which checkpoints to retain for later reuse.

*Figure 1.* Model architectures and prefix cache reuse. (a) A full-attention model. (b) A hybrid model with linear-attention layers. (c) KV entries support reuse through t5, but the checkpoint S7 at t7 cannot be converted back into S5. Without S5 or an earlier checkpoint, the system must recompute t0–t5.

A straightforward approach is fine-grained checkpointing, which retains recurrent states at small, fixed token intervals (Pan et al., 2025a). With an interval of $I$ tokens, fewer than $I$ tokens need to be recomputed before the matching boundary, as long as the required checkpoints and KV entries remain available. However, a context of length $L$ requires approximately $L/I$ checkpoints, each containing the states of all recurrent layers. For example, checkpointing Qwen3.5-9B (Qwen Team, 2026) every 1,024 tokens over a 32K-token context requires approximately 1.6 GB for FP32 recurrent matrices alone, compared with 1.1 GB for its BF16 KV cache. As concurrent sessions accumulate checkpoints, they compete with reusable KV entries for GPU and host memory. Reducing recomputation at individual reuse positions can therefore introduce cache misses elsewhere.

To address these limitations, we propose HiState, a prefix cache management system for hybrid models serving agent workloads. Our design exploits the different access requirements of KV entries and recurrent checkpoints: resuming from a cached position requires the KV entries of all preceding tokens but only one recurrent checkpoint at that position. Retaining more checkpoints increases the available resume positions without increasing the recurrent-state data accessed by each resumption.

Based on this observation, HiState introduces *asymmetric cache tiering* across GPU HBM, CPU DRAM, and SSD. The policy prioritizes fast-memory capacity for KV entries and retains historical checkpoints on SSD. Unlike KV restoration, checkpoint restoration transfers a fixed amount of data independent of context length and checkpoint density. This placement uses SSD capacity to preserve historical resume positions while reducing competition with reusable KV prefixes in fast memory.

While tiering expands cache capacity, checkpoint density still determines the tradeoff between storage consumption and recomputation. HiState employs *adaptive interval control* to select a checkpoint interval for each newly added context segment according to its length and runtime resource pressure. The controller balances the expected recomputation at internal prefix hits against the storage required to retain checkpoints.

Finally, finite cache capacity requires balancing historical checkpoint retention within a session against the capacity needed by other sessions. Preferentially retaining KV entries should not leave stale prefixes occupying space needed by active sessions. HiState introduces a *unified eviction policy* that ranks KV entries and checkpoints using last-access time, reclaimable storage, and expected additional recomputation. The policy sparsifies low-value intermediate checkpoints while allowing stale KV segments and their terminal checkpoints to be reclaimed for active sessions.

We implement HiState on top of vLLM (Kwon et al., 2023) and evaluate it on Weka (SemiAnalysis, 2026), TraceLab (Zhu et al., 2026), and synthetic microbenchmarks with varying mutation frequencies. On the real traces, HiState achieves up to 5.73× and 5.44× speedups in p99 TTFT over vLLM-Marconi (Kwon et al., 2023; Pan et al., 2025a) and SGLang-HiCache (Zheng et al., 2024; Xie et al., 2026), respectively.

In summary, this paper makes the following contributions:

- We identify the checkpoint placement and retention challenges introduced by context mutation and delayed reuse in agent workloads.

- We design and implement HiState, combining asymmetric cache tiering, adaptive interval control, and unified eviction to jointly manage KV caches and recurrent checkpoints across sessions and the memory hierarchy.

- We evaluate HiState with real agent traces and controlled prefix reuse patterns, showing how checkpoint reuse affects request latency and workload tails.

## 2 BACKGROUND AND MOTIVATION

### 2.1 Prefix Reuse in Hybrid Models

Hybrid LLMs combine full-attention layers with recurrent layers, such as linear attention and state space models (Lieber et al., 2024; Glorioso et al., 2024; Kimi Team et al., 2025; Qwen Team, 2026), as illustrated in Figure 1(a)–(b). A full-attention layer computes each new token’s output by attending to the key-value vectors of preceding tokens. These vectors are retained in a KV cache whose size grows with context length. In contrast, a recurrent layer incorporates each new token into a fixed-size state that summarizes the preceding context (Katharopoulos et al., 2020; Gu & Dao, 2023). Inference updates this state in place, so preserving an earlier state for future reuse requires saving a checkpoint.

Prefix caching extends reuse across requests by retaining the cached representations of previously processed prefixes. For full-attention models, systems such as SGLang (Zheng et al., 2024) organize KV entries in a radix tree and match each incoming request against cached token sequences. The system reuses the KV cache of the matching prefix and performs prefill only for the remaining tokens, subject to cache block granularity (Kwon et al., 2023). Since KV entries are stored for individual tokens, a request can reuse an internal portion of a cached prefix without recomputing those tokens.

Recurrent checkpoints impose an additional constraint on prefix reuse in hybrid models. Each checkpoint summarizes an entire prefix and cannot be truncated to recover the state at an earlier position (Pan et al., 2025a). In Figure 1(c), a new request matches the cached tokens through t5, but the system retains only the checkpoint S7 at t7. Although KV0–KV5 remain reusable, S7 cannot be converted back into S5, forcing the system to recompute t0–t5 to reconstruct the missing recurrent state. More generally, the system must resume from the latest checkpoint at or before the matching position and recompute the intervening tokens. If no such checkpoint is available, it must recompute the entire matching prefix, even when the corresponding KV cache remains available.

### 2.2 Agent Context Mutation Creates Internal Hits

Conventional chat workloads exhibit relatively stable prefix reuse patterns. Within a session, each turn typically appends new messages to the existing conversation, allowing the next request to reuse the preceding turn’s context. Across sessions, requests often share a fixed system prompt. Checkpoints at the system-prompt boundary and the end of the preceding turn can therefore support these reuse patterns without retaining states throughout the context. Existing systems exploit such recurring boundaries to limit checkpoint storage. For example, Marconi (Pan et al., 2025a) retains states at observed branching points and the last decoded token.

Agent workloads introduce more complex context construction as task execution proceeds. Agent harnesses may shorten existing messages to control context growth, while users or harnesses may revisit earlier steps and revise their inputs (Anthropic, 2025; LangChain, 2025; Curme & Daugherty, 2026; Pan et al., 2026c). These operations can move the prefix-reuse boundary inside a previously processed message, where a checkpoint may not have been retained. Figure 2 illustrates two such patterns.

*Figure 2.* Context changes that create internal prefix hits. (a) Truncating a message’s middle preserves a prefix ending near the omission marker. (b) Rewinding and revising an earlier input preserves a prefix ending where the edit begins.

**Context truncation.** Agent harnesses can shorten previously processed messages when constructing later requests. For example, Codex (OpenAI, 2026) can truncate a retained user message that exceeds the remaining compaction budget, preserving its head and tail around an omission marker. Figure 2(a) illustrates this operation on a long message. When the preceding context remains unchanged, the new request shares a prefix with the original request up to the first changed token near the marker. The retained tail does not extend this prefix hit because its preceding context has changed. If no checkpoint was saved at this internal position, the system must recompute the unchanged text between the latest earlier checkpoint and the truncation point.

*Figure 3.* Checkpoint eviction before reuse under LRU. (a) S1 is saved after turn 1 but evicted under memory pressure as the session advances. Forking at that boundary in turn 8 requires recomputation. (b) While C waits for tool results after turn 6, A and B append new turns. Their newer checkpoints can displace C’s latest checkpoint S6 under memory pressure, causing a miss when C appends turn 7. Each row shows a session’s context, with Si denoting the checkpoint after turn i.

**Context rewind and editing.** Users or agent harnesses may rewind execution to an earlier turn and revise its input before continuing. In Figure 2(b), the original input has already produced a result when part of that input is edited and resubmitted. For example, a coding request may retain its source code while changing a requirement at the end. The revised request shares the preceding context and the unchanged portion of the input, so its prefix-reuse boundary falls inside the original message. A checkpoint at the end of the original turn includes the discarded suffix and cannot initialize this revised request. Without a checkpoint at the edit position, the system must restore an earlier checkpoint and recompute the intervening tokens.

Both operations expose reusable prefixes at internal positions that request-end and previously observed branch checkpoints may not cover.

### 2.3 Inefficient Checkpoint Retention

Existing systems can also incur cache misses when prefix reuse occurs at turn boundaries where checkpoints were previously saved. For example, vLLM’s align mode (Kwon et al., 2023) saves recurrent states at scheduler-step endpoints that align with cache blocks. Nevertheless, we observe frequent cache misses when agent requests fork from the end of an earlier turn, even when a checkpoint was originally stored at that position. Such retention failures can affect both historical checkpoints needed for delayed reuse and the latest checkpoint needed to continue a session.

Within a session, an agent may revisit an earlier turn only after many subsequent turns have completed. As the session advances, each request can resume from a recent checkpoint without accessing those at earlier positions. Under least-recently-used (LRU) eviction (vLLM Team, 2026), these earlier checkpoints become increasingly likely to be evicted as new prefix cache entries accumulate, even though the session remains active. When a later request forks from one of these positions, the required checkpoint may already be gone, forcing the system to recompute a prefix that was previously cached, as illustrated in Figure 3(a).

Across sessions, differences in the time between turns can also make a session’s latest checkpoint vulnerable to eviction. In Figure 3(b), session C finishes turn 6 and saves S6, then waits for tool results before issuing its next request. During this interval, sessions A and B append several turns, producing checkpoints with more recent timestamps than S6. Under memory pressure, LRU can evict S6 even though C still needs it to continue. When C issues turn 7, its append-only request incurs a cache miss and requires recomputation to reconstruct the missing state. Thus, a checkpoint can be the latest within its session yet appear old in the shared cache.

A straightforward way to protect historical checkpoints is to refresh the last-access time of both the matched checkpoint and all preceding checkpoints on the same prefix whenever a cache hit occurs. This propagates the session’s recent activity to its historical checkpoints, reducing their risk of eviction before delayed reuse. However, refreshing all historical checkpoints exacerbates cache competition across sessions. Frequent requests keep a growing set of checkpoints recent, regardless of whether those positions will be revisited. Under memory pressure, retaining these checkpoints can displace the latest checkpoints of sessions with longer gaps between turns, causing the append misses illustrated in Figure 3(b). As requests alternate among sessions, repeated eviction and recomputation can lead to cache thrashing. Checkpoint management must therefore balance the retention of historical states for delayed reuse with the capacity needed for other sessions to continue.

## 3 SYSTEM DESIGN

Figure 4 shows the architecture of HiState, which jointly manages KV entries and recurrent checkpoints across GPU HBM, CPU DRAM, and SSD. The system coordinates three decisions: where to retain cached data, how frequently to create checkpoints, and which entries to evict when capacity is exhausted.

*Figure 4.* System overview of HiState.

*Asymmetric cache tiering* prioritizes fast memory for KV entries and stores historical checkpoints on SSD, allowing the system to retain multiple resume positions without occupying the memory needed by reusable KV prefixes. Active KV entries and recurrent states reside on the GPU during inference. For each incoming request, *adaptive interval control* selects checkpoint spacing according to context length and resource pressure, balancing recomputation at internal prefix hits against checkpoint storage and write costs. When space must be reclaimed, *unified eviction* evaluates KV entries and checkpoints using their last access time, footprint, and recomputation cost. It can remove intermediate checkpoints while preserving a session’s KV prefix, or reclaim an older session’s unshared KV entries and remaining states. These mechanisms coordinate retention within individual trajectories and capacity allocation across concurrent sessions.

### 3.1 Asymmetric Cache Tiering

Supporting internal prefix hits and delayed reuse requires retaining checkpoints at multiple positions along a trajectory. However, keeping these checkpoints in GPU or host memory consumes capacity that could otherwise retain reusable KV entries. HiState addresses this competition by placing the two cache types according to their different storage and retrieval requirements.

**Storage and access asymmetry.** KV entries and recurrent checkpoints contribute differently to prefix reuse. Resuming at a cached position requires the attention KV entries of all preceding tokens, but only one recurrent checkpoint at that position. For a context of $L$ tokens and a checkpoint interval of $I$, retaining the prefix requires $Lb$ bytes of KV and approximately $(L/I)S$ bytes of checkpoints, where $b$ is the KV size per token and $S$ is the size of one checkpoint across all recurrent layers. An individual reuse, however, requires only $S$ bytes of recurrent states, independent of both $L$ and $I$. Retaining more checkpoints therefore increases the number of available resume positions without increasing the recurrent-state data required by each resumption.

We quantify this distinction using the *access-to-storage ratio*: the cache bytes required by a resumption divided by the bytes retained for that context. For reuse of the entire retained context at a saved boundary, with $L$ divisible by $I$, the ratios are

$$\rho_{\mathrm{KV}} = \frac{Lb}{Lb} = 1, \qquad \rho_{\mathrm{state}} = \frac{S}{(L/I)S} = \frac{I}{L}. \tag{1}$$

Figure 5(a) shows that KV reuse requires all retained KV bytes, whereas the fraction of checkpoint storage accessed decreases with context length. At 32K tokens, checkpoint intervals of 1,024 and 4,096 tokens yield ratios of 3.1% and 12.5%, respectively, compared with 100% for KV. For such a hit, keeping the KV prefix in fast memory avoids transferring all of its bytes from a slower tier, whereas keeping all checkpoints there avoids transferring only the selected checkpoint. Retaining every checkpoint in fast memory therefore consumes capacity for states unused by that hit and can displace KV entries that must be accessed. This asymmetry motivates prioritizing KV entries in fast memory while retaining historical checkpoints in a larger, slower tier.

**Asymmetric restoration costs.** The cost of retrieving data from a slower tier further supports this placement. For $X$ bytes of cached data, loading from CPU memory requires a host-to-GPU transfer, whereas loading from SSD additionally requires an SSD-to-host transfer:

$$T_{\mathrm{CPU}}(X) = \frac{X}{B_{\mathrm{H2D}}}, \qquad T_{\mathrm{SSD}}(X) = \frac{X}{B_{\mathrm{SSD}}} + \frac{X}{B_{\mathrm{H2D}}}, \tag{2}$$

where $X = Lb$ for the KV prefix and $X = S$ for a checkpoint. $B_{\mathrm{H2D}}$ and $B_{\mathrm{SSD}}$ denote the CPU-to-GPU and SSD-to-CPU bandwidths, respectively. Moving the required cache data from CPU memory to SSD therefore adds $Lb/B_{\mathrm{SSD}}$ to KV restoration but only $S/B_{\mathrm{SSD}}$ to checkpoint restoration. The former grows with context length, while the latter is independent of both context length and checkpoint density.

Figure 5(b) compares these loading costs with full-prefix recomputation for Qwen3.5-9B (Qwen Team, 2026) on a single H100 (TP=1). We estimate loading costs using BF16 KV entries, FP32 recurrent matrices, 64 GB/s CPU-to-GPU bandwidth over PCIe 5.0 x16, and 5 GB/s SSD-to-CPU bandwidth. Loading one checkpoint takes approximately 0.8 ms from CPU memory and 10.9 ms from SSD, an additional cost of 10.1 ms. In contrast, moving a 32K-token KV prefix from CPU memory to SSD increases its loading cost from 16.8 ms to 231.5 ms; at 128K tokens, the cost rises from 67.1 ms to 926.1 ms. Thus, displacing KV entries to SSD incurs a growing restoration penalty, while placing historical checkpoints there adds a small, fixed cost per reuse. For long prefixes, the measured recomputation cost substantially exceeds these loading estimates, motivating hierarchical caching to preserve reusable prefixes beyond fast-memory capacity.

*Figure 5.* Cache access and restoration costs. (a) Bytes accessed per prefix reuse as a percentage of bytes retained for each cache type, evaluated at the end of the cached context. $I$ is the checkpoint interval; 1K denotes 1,024 tokens. (b) Comparison of full-prefix recomputation and KV/checkpoint loading overhead from CPU memory or SSD.

These differences in access requirements and restoration costs guide the placement policy in Figure 4: HiState keeps active KV entries and recurrent states on the GPU, prioritizes CPU DRAM for reusable KV prefixes, and retains historical checkpoints on SSD. Colder KV prefixes can also be offloaded to SSD when fast-memory capacity is exhausted. On a prefix hit, the system restores the required KV entries and the checkpoint at the selected resume position. We next describe how adaptive interval control and unified eviction regulate checkpoint density and reclaim cache capacity.

### 3.2 Adaptive Interval Control

Checkpoint spacing must adapt to context length and resource pressure, even with asymmetric tiering. A short interval consumes more cache capacity, while a long interval increases the recomputation required by an internal prefix hit. HiState selects an interval for each newly added context segment by balancing these two costs. The final state of the segment is always checkpointed to support append reuse, regardless of the selected interval.

**Recomputation cost.** For a segment of $L$ new tokens and a checkpoint interval $I$, the expected recomputation cost is

$$C_{\mathrm{recomp}}(I) = \sum_{t=1}^{L-1} p_t \left(t - I\lfloor t/I \rfloor\right), \tag{3}$$

where $p_t$ is the probability of a prefix hit ending at position $t$, and $I\lfloor t/I\rfloor$ is the nearest checkpoint position at or before $t$. Their distance is the number of tokens to recompute. Without prior knowledge of future reuse positions, we assign $p_t = 1/L$ to each nonterminal position.

**Storage cost under resource pressure.** Let $N_s$ denote the storage occupied by one state checkpoint in token equivalents. An interval of $I$ therefore requires approximately $(L/I)N_s$ token equivalents for the segment. To account for resource pressure, we track $T_{\mathrm{KV}}$, the estimated residence time of KV entries, and $T_{\mathrm{state}}$, the estimated residence time of checkpoints on SSD. Both cache types must remain available for reuse, motivating similar retention horizons. The controller therefore uses their ratio to weight checkpoint storage:

$$C_{\mathrm{mem}}(I) = \frac{T_{\mathrm{KV}}}{T_{\mathrm{state}}} \frac{L}{I} N_s. \tag{4}$$

When $T_{\mathrm{KV}}/T_{\mathrm{state}} > 1$, checkpoints disappear sooner than their KV entries; the higher penalty favors a larger interval to relieve SSD pressure. Conversely, a smaller ratio lowers the penalty and permits denser checkpointing. Both residence times are estimated online using exponential moving averages.

Then, for each new segment, the controller selects

$$I^* = \arg\min_{I \in \mathcal{I}} \left[ C_{\mathrm{mem}}(I) + C_{\mathrm{recomp}}(I) \right], \tag{5}$$

where $\mathcal{I}$ is the set of supported checkpoint intervals for the segment. Under the uniform-access approximation, the continuous solution is

$$I^*_{\mathrm{cont}} = \sqrt{\frac{2 L N_s}{T_{\mathrm{KV}} / T_{\mathrm{state}}}}, \tag{6}$$

which indicates that longer contexts or greater SSD pressure favor larger intervals and thus sparser checkpointing.

### 3.3 Unified Eviction

Eviction must balance checkpoint retention within a trajectory with cache allocation across trajectories. The analysis in Section 3.1 shows that KV entries support more reuse positions than individual checkpoints, motivating preferential retention of KV entries while sparsifying checkpoints. However, always protecting KV entries can leave stale sessions occupying capacity needed by active sessions. HiState therefore ranks both cache types using recency, recomputation cost, and reclaimable storage.

**Eviction units.** An intermediate checkpoint can be evicted individually, leaving its KV entries available for reuse from other retained checkpoints. For each trajectory, we instead group the last KV segment and terminal checkpoint into one eviction unit, since both are needed to resume at that boundary. The candidates at each eviction step are all intermediate checkpoints and these terminal bundles across trajectories, as shown in Figure 6.

*Figure 6.* Eviction units along a trajectory. Intermediate states are individual units; the last KV segment and terminal state form one bundle.

**Staleness- and cost-aware ranking.** Inspired by GreedyDual-Size (Cao & Irani, 1997), we combine recomputation cost per unit of storage with an explicit last-access timestamp:

$$H_x = t_x + \tau \frac{C_x}{M_x}. \tag{7}$$

Here, $t_x$ is the last-access time, $C_x$ is the expected additional recomputation in tokens caused by removing $x$, and $M_x$ is the storage actually reclaimed from the constrained tier in token equivalents. The time scale $\tau$ controls the weight of recomputation cost relative to recency; the candidate with the lowest score is evicted.

We estimate $C_x$ by weighting the additional recomputation at each reuse position by its access probability. We assume equal access probabilities across trajectories, estimate terminal-state access probabilities using exponential moving averages, and distribute the remaining probability uniformly across internal positions. This weighting favors retaining frequently accessed terminal states while sparsifying intermediate checkpoints with low expected recomputation costs. Affected costs are updated after eviction without changing last-access timestamps.

On a checkpoint hit, HiState refreshes the timestamps of that checkpoint and all preceding checkpoints on the matched prefix. This *refresh-all* rule propagates recent activity to historical states that may be reused later, while the cost term still allows low-value intermediate checkpoints to be removed. A stale bundle receives no such refresh and can eventually rank below checkpoints from active sessions. Figure 4 illustrates these two outcomes: sparsifying session B’s checkpoints and reclaiming the cold session D’s KV cache and terminal state.

Figure 7 compares checkpoint sparsification in HiState with LRU and LRU + refresh-all under the same checkpoint capacity. Session B retains historical states S1 and S2 and its terminal state S3, while session C retains its terminal state S6. Each policy must evict one of these four checkpoints. LRU removes B’s historical state S1 because it has not been accessed recently, causing a miss when B later forks at S1. LRU + refresh-all keeps B’s historical states recent but evicts C’s terminal state S6, causing a miss when C appends. These decisions reflect the two retention failures discussed in Section 2.3: losing historical reuse within a session and displacing another session’s latest state.

| | LRU | LRU + refresh-all | HiState |
|---|---|---|---|
| Evict | B.S1 | C.S6 | B.S2 |
| Fork B at S1 | Miss | Hit | Hit |
| Fork B at S2 | Hit | Hit | Hit at S1 |
| Append C at S6 | Hit | Miss | Hit |

*Figure 7.* Checkpoint sparsification in HiState compared with LRU and LRU + refresh-all. Each policy frees one checkpoint slot; reuse queries are evaluated independently. “Hit at S1” requires recomputation from S1 to S2.

HiState evicts B’s intermediate state S2 in this example because it can be reconstructed from the nearby S1 at low cost. This preserves S1, which avoids recomputing B’s long prefix, and S6, which allows C to continue from its latest state. If B instead forks at S2, it resumes from S1 and recomputes only the short gap between them.

## 4 EVALUATION

### 4.1 Experimental Setup

**Implementation and hardware.** We implement HiState on top of vLLM (Kwon et al., 2023) and evaluate Qwen3.5-9B (Qwen Team, 2026) on a single NVIDIA H100 GPU with 80 GB of HBM3. Each system runs alone on the server with 20 Intel Xeon 8468 vCPUs. HiState uses a shared GPU cache pool for KV entries and recurrent states, comprising 2,560 blocks of 576 tokens each and occupying approximately 45 GiB. We allocate 96 GiB of pinned CPU memory and provide 150 GiB of disk space for caching.

**Baselines.** We compare HiState with four baselines. *vLLM-Marconi* uses vLLM (Kwon et al., 2023) v0.27.1 in align mode with the turn-boundary checkpoint strategy of Marconi (Pan et al., 2025a), retaining prefix cache entries on the GPU. vLLM does not yet support cache offloading for hybrid models. We extend its offloading implementation to construct *vLLM-CPU*\*, which offloads to CPU memory, and *vLLM-Disk*\*, which offloads to both CPU memory and disk. The asterisk denotes our extensions to vLLM. Both extensions follow the existing offloading framework, use vLLM’s unified page organization for KV entries and recurrent states (Zhang et al., 2025), and apply write-through caching and LRU eviction. *SGLang-HiCache* uses SGLang (Zheng et al., 2024) v0.5.22 with HiCache (Xie et al., 2026) enabled. Its Unified Radix Cache (Zhang & SGLang Team, 2026) supports offloading both recurrent states and KV entries to CPU memory and disk. We use its default cache partition, which allocates approximately half of the GPU cache capacity to each. All systems use the same model, request streams, session concurrency limit, and GPU cache budget. CPU and SSD budgets are matched across systems that use the corresponding tiers.

**Workloads.** We use two public datasets collected from real users of coding agents: Weka (SemiAnalysis, 2026) (cc-traces-weka-042026) and TraceLab (Zhu et al., 2026). Weka contains multi-turn Claude Code sessions with input and output lengths, request timing, and identifiers for 64-token input blocks. We use the Codex subset of TraceLab, which records per-round token usage, timing, and tool calls, and refer to it as TraceLab below. We replay these traces (Pan et al., 2026b) to evaluate cache reuse under real coding-agent workloads, including repeated prefix accesses and gaps between turns. Besides, to isolate the effect of context mutation on cache reuse, we use microbenchmarks that vary mutation frequency while controlling context growth.

**Evaluation methods.** We set the maximum number of concurrently live sessions on the GPU to 24 to avoid memory thrashing under excessive concurrency (Kang et al., 2026; Chen et al., 2026). Whenever the live-session count falls below this limit, we randomly select another session from the dataset and admit it for replay. We choose the total number of sessions in each workload to target an overall replay duration of approximately three hours. The Weka workload contains 3,784 requests from 125 sessions, and the TraceLab Codex workload contains 4,791 requests from 68 sessions.

**Metrics.** TTFT is measured from request arrival to the first generated token, including queueing, cache restoration, and recomputation. Most requests append to existing context, for which retaining the preceding turn’s terminal state is sufficient. We therefore report p95 and p99 TTFT over all requests to expose the cost of less frequent reuse failures that aggregate latency can obscure. We also report the token-level cache hit rate, defined as the total number of input tokens reused without recomputation divided by the total number of input tokens. A KV prefix match alone does not count as reuse when the corresponding recurrent state must be recomputed.

*Figure 8.* p95 and p99 TTFT speedup relative to vLLM-Marconi on Weka and TraceLab. Higher is better.

### 4.2 Real Agentic Trace Results

**Tail latency.** HiState achieves the lowest p95 and p99 TTFT on both workloads, with speedups of up to 7.40× and 5.73×, respectively, over vLLM-Marconi (Figure 8). Each speedup divides the baseline’s TTFT percentile by the corresponding percentile of the evaluated system. Offloading alone substantially reduces tail latency by retaining prefixes beyond GPU capacity, but HiState provides further gains over vLLM-Disk\*. Additional capacity is therefore only part of the solution: the cache must also retain checkpoints that make returning prefixes reusable. The incremental p99 benefit is smaller on Weka, where the slowest requests are less affected by the reuse improvements, than on TraceLab. Meanwhile, p50 TTFT remains broadly comparable to vLLM-Disk\*, with a modest regression on Weka, indicating that the tail gains do not come with a large change in common-request latency.

HiCache has higher p95 and p99 TTFT than even vLLM-CPU\*, despite also using disk storage. Its static partition reserves capacity for states that cannot be used to relieve KV pressure, allowing KV entries to be evicted before reuse. The frequent KV evictions observed in these runs are consistent with this limitation and motivate sharing capacity across the two cache types.

**Per-request cache reuse.** Figure 9 relates cache reuse to request latency. Unlimited Cache is a reference that retains all previously computed KV entries and recurrent states at every token position without eviction. Its hit rate is computed from reusable historical prefixes, subject to the cache’s block granularity. We focus on *reuse-sensitive requests*: requests whose vLLM-Disk\* hit rate falls at least five percentage points below Unlimited Cache or whose hit rate differs by at least five percentage points between HiState and vLLM-Disk\*. Within each workload, all panels use the same order, sorted by decreasing hit-rate gap between Unlimited Cache and vLLM-Disk\*, with requests whose hit rate decreases under HiState placed in the shaded region on the right. Normalized TTFT divides each request’s latency by its vLLM-Disk\* latency.

*Figure 9.* Cache hit rate, TTFT, and normalized TTFT for specific Weka and TraceLab requests. Unlimited Cache retains historical KV entries and recurrent states at every token position without eviction. Each workload uses the same request order across all panels. Shading marks requests with lower hit rates under HiState than under vLLM-Disk\*.

Higher cache reuse consistently accompanies lower TTFT among the requests that gain reuse. Across these reuse-sensitive requests, mean TTFT decreases from 2.66 to 1.29 seconds on Weka and from 1.77 to 0.96 seconds on TraceLab. Many gains come from recovering prefixes that vLLM-Disk\* misses entirely, avoiding repeated prefill computation. The normalized panels show that this benefit also extends to requests whose absolute latencies are small.

Only a few requests lose reuse under HiState, as shown by the shaded region. These cases reflect the tradeoff made by our eviction policy: reclaiming a tail KV segment together with its states can release more memory at a limited expected recomputation cost. If the reclaimed tail is reused, its reconstruction lowers the hit rate and adds latency. The resulting absolute latency penalties are small relative to the multi-second misses avoided elsewhere, even when the normalized ratios rise visibly. Thus, HiState trades a small amount of reuse on a few requests for more space to retain useful prefixes across sessions.

Across these reuse-sensitive requests, HiState recovers 87.0% and 84.9% of the reusable tokens under Unlimited Cache in Weka and TraceLab, respectively. These ratios sum reused tokens across each cohort before dividing by the total under Unlimited Cache. The remaining gap reflects the difference between indefinite retention and a finite cache budget: HiState must sparsify checkpoints and reclaim inactive trajectories to make room for active sessions. This tradeoff is visible in several requests where both systems miss despite substantial reuse under Unlimited Cache. Those requests return after long idle intervals, as can occur during extended tool execution or waits for user input, by which time retaining their cache entries competes with ongoing work.

*Figure 10.* Ablation results on the same 46 TraceLab reuse-sensitive requests as Figure 9. Variants replace one policy in HiState. Bars show arithmetic means of per-request cache hit rates and TTFT.

**Ablation study.** We examine the contributions of checkpoint admission and disk eviction on the TraceLab reuse-sensitive requests in Figure 9. We replace adaptive interval control with either vLLM’s align checkpoint policy or a fixed interval of 32 blocks, retaining terminal checkpoints. For eviction, we replace the disk eviction policy with vLLM-Disk\*’s file-level LRU policy. Each variant retains the remaining mechanisms and the same cache budgets.

Figure 10 shows that both admission and eviction contribute to reuse and latency improvements. LRU causes the largest loss in average hit rate and increases mean TTFT by 37%, as useful prefixes are reclaimed before longer-gap sessions return. Align checkpoints and fixed intervals leave fewer intermediate checkpoints near internal reuse positions, increasing recomputation and mean TTFT by about 9–10%. The two mechanisms are complementary: admission determines where computation can resume, while eviction preserves those opportunities across session gaps.

### 4.3 Microbenchmarks

**Sensitivity to mutation frequency.** To examine how context mutation frequency affects the benefits of retaining intermediate checkpoints, we compare HiState with vLLM-Disk\* using synthetic microbenchmarks with mutation rates of 0%, 2%, 5%, and 10%. We use the model and cache budgets in Section 4.1. Each workload replays 24 concurrent sessions for 90 minutes. Each session runs for 16 turns, with 8K new input tokens and 256 output tokens per turn, separated by three minutes. Each mutation cuts the preceding prompt at a uniformly sampled internal 256-token boundary and appends the next 8K-token input without restoring the discarded suffix.

Figure 11 reports mean TTFT for mutation requests in panel (a) and overall p99 TTFT in panel (b). HiState reduces mean TTFT for mutation requests by 18–21%. Its cache hierarchy retains checkpoints near internal reuse positions, allowing requests to resume without recomputing from earlier turn boundaries. Cache hit rates for mutation requests improve by 7.6–7.7 percentage points across the nonzero settings. As mutation frequency increases, more requests can benefit from these intermediate checkpoints. The benefits also extend to the workload tail: overall p99 TTFT improves at every setting, with a 7.2% reduction at the highest mutation rate.

*Figure 11.* Mean TTFT of mutation requests after warmup (a) and overall p99 TTFT (b). Lower is better.

## 5 RELATED WORK

**LLM and agent serving.** LLM serving systems improve resource utilization through iteration-level scheduling (Yu et al., 2022), paged KV allocation (Kwon et al., 2023), and prefill-decode disaggregation (Zhong et al., 2024). For agent applications, prior work exploits application dataflow and execution status to schedule requests (Lin et al., 2024; Luo et al., 2025; Kang et al., 2026; Chen et al., 2026), and manages cached contexts across tool interruptions and workflow steps (Abhyankar et al., 2024; Pan et al., 2025c; Li et al., 2025; Pan et al., 2026a; Xia et al., 2026; Pan et al., 2026d). SmoothAgent (Pan et al., 2026c) further overlaps KV preparation for context changes with agent execution. These works do not address recurrent checkpoint management for hybrid models. HiState preserves the states needed to resume from matching KV prefixes, complementing their scheduling and prefetching optimizations.

**Prefix cache management.** Prior systems support prefix reuse through radix-tree indexing (Zheng et al., 2024; Pan et al., 2025b), hierarchical conversation caching (Yu et al., 2025; Gao et al., 2024; Xie et al., 2026), and KV storage and transfer across inference engines (Qin et al., 2025; Liu et al., 2025). Hybrid models additionally require selecting which recurrent states to checkpoint. Marconi (Pan et al., 2025a) combines selective checkpoint admission with eviction based on recency and computation saved per unit of storage, while Sparse Prefix Caching (Shirokikh & Nikolenko, 2026) optimizes checkpoint positions for a given budget and prefix-match distribution. SGLang’s Unified Radix Cache (Zhang & SGLang Team, 2026) supports heterogeneous cache components, hierarchical caching, and session-aware eviction. HiState jointly manages checkpoint placement and retention across tiers and concurrent agent sessions. Asymmetric tiering, adaptive interval control, and unified eviction improve cache reuse under context mutation and delayed access, reducing recomputation and TTFT.

## 6 CONCLUSION

We presented HiState, a prefix cache management system for hybrid LLMs under agent context mutation and delayed reuse. Its design exploits the fact that each prefix hit accesses all matching KV entries but only one recurrent checkpoint. Asymmetric cache tiering prioritizes fast memory for KV prefixes and retains historical checkpoints on SSD, while adaptive interval control and unified eviction regulate checkpoint density and retention under resource pressure. Together, these mechanisms balance checkpoint retention within trajectories with cache allocation across concurrent sessions. Experiments on real agent traces and synthetic workloads demonstrate improved cache reuse and lower tail latency compared with baselines.

## REFERENCES

- Abhyankar, R., He, Z., Srivatsa, V., Zhang, H., and Zhang, Y. InferCept: Efficient Intercept Support for Augmented Large Language Model Inference. _arXiv preprint arXiv:2402.01869_, 2024.

- Anthropic. Effective context engineering for AI agents. https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents, 2025.

- Cao, P. and Irani, S. Cost-Aware WWW Proxy Caching Algorithms. In _USENIX Symposium on Internet Technologies and Systems (USITS 97)_, pp. 193–206. USENIX Association, 1997. URL https://www.usenix.org/conference/usits-97/cost-aware-www-proxy-caching-algorithms.

- Chen, Q., Ye, Z., Tang, T., Sun, P., Tian, B., Wang, G., Li, S., Wen, Y., Han, Z., and Zhang, T. CONCUR: High-throughput agentic batch inference of LLM via congestion-based concurrency control. _arXiv preprint arXiv:2601.22705_, 2026.

- Curme, C. and Daugherty, M. Context Management for Deep Agents. https://blog.langchain.com/context-management-for-deepagents, 2026.

- Gao, B., He, Z., Sharma, P., Kang, Q., Jevdjic, D., Deng, J., Yang, X., Yu, Z., and Zuo, P. Cost-Efficient large language model serving for multi-turn conversations with CachedAttention. In _2024 USENIX Annual Technical Conference (USENIX ATC 24)_, pp. 111–126, 2024.

- Glorioso, P., Anthony, Q., Tokpanov, Y., Whittington, J., Pilault, J., Ibrahim, A., and Millidge, B. Zamba: A compact 7B SSM hybrid model. _arXiv preprint arXiv:2405.16712_, 2024.

- Gu, A. and Dao, T. Mamba: Linear-time sequence modeling with selective state spaces. _arXiv preprint arXiv:2312.00752_, 2023.

- Ji, Y. Context Engineering for AI Agents: Lessons from Building Manus. https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus, 2025.

- Kang, H., Li, Z., Xu, W., Yang, X., Chen, Y., Wang, J., Chen, B., Krishna, T., Xu, C., and Arora, S. ThunderAgent: A simple, fast and program-aware agentic inference system. _arXiv preprint arXiv:2602.13692_, 2026.

- Katharopoulos, A., Vyas, A., Pappas, N., and Fleuret, F. Transformers are RNNs: Fast autoregressive transformers with linear attention. In _International conference on machine learning_, pp. 5156–5165. PMLR, 2020.

- Kimi Team, Zhang, Y., Lin, Z., Yao, X., Hu, J., Meng, F., Liu, C., Men, X., Yang, S., Li, Z., Li, W., Lu, E., Liu, W., Chen, Y., Xu, W., Yu, L., Wang, Y., Fan, Y., Zhong, L., Yuan, E., Zhang, D., Zhang, Y., Liu, T. Y., Wang, H., Fang, S., He, W., Liu, S., Li, Y., Su, J., Qiu, J., Pang, B., Yan, J., Jiang, Z., Huang, W., Yin, B., You, J., Wei, C., Wang, Z., Hong, C., Chen, Y., Chen, G., Wang, Y., Zheng, H., Wang, F., Liu, Y., Dong, M., Zhang, Z., Pan, S., Wu, W., Wu, Y., Guan, L., Tao, J., Fu, G., Xu, X., Wang, Y., Lai, G., Wu, Y., Zhou, X., Yang, Z., and Du, Y. Kimi Linear: An expressive, efficient attention architecture. _arXiv preprint arXiv:2510.26692_, 2025.

- Kimi Team, Bai, T., Bai, Y., Bao, Y., C., M., Cai, J., Cai, X., Cao, P., Cao, Y., Chai, Z., Charles, Y., Che, H. S., Chen, G., Chen, G., Chen, G., Chen, H., Chen, J., Chen, J., Chen, J., Chen, K., Chen, P., Chen, R., Chen, W., Chen, X., Chen, Y., Chen, Y., Chen, Y., Chen, Y., Chen, Y., Chen, Y., Chen, Y., Chen, Z., Cheng, D., Cheng, Y., Cui, J., Cui, J., Dai, A., Deng, J., Ding, H., Ding, R., Ding, S., Dong, M., Dong, M., Dong, Y., Dong, Y., Du, A., Du, C., Du, D., Du, J., Du, Y., Fan, Y., Feng, J., Feng, Q., Feng, Y., Fu, K., Fu, Q., Gao, F., Gao, H., Gao, J., Gao, T., Gao, W., Geng, S., Gong, J., Gong, L., Gong, S., Gong, X., Gu, Q., Gu, Y., Guan, S., Guo, H., Guo, S., Guo, X., Guo, Z., Hao, B., Hao, W., Hao, X., He, D., He, H., He, L., He, Q., He, W., He, X., He, X., He, Y., He, Y., Hong, C., Hong, T., Hu, H., Hu, J., Hu, R., Hu, W., Hu, Y., Hu, Z., Hua, L., Huang, J., Huang, K., Huang, R., Huang, S., Huang, W., Huang, Y., Huang, Z., Huang, Z., Hui, Y., Jia, C., Jiang, Y., Jiang, Z., Jiang, Z., Jin, W., Jin, X., Jing, Y., Kong, H., Lai, G., Li, A., Li, C., Li, C., Li, C., Li, F., Li, G., Li, H., Li, J., Li, J., Li, L., Li, L., Li, L., Li, W., Li, W., Li, X., Li, Y., Li, Y., Li, Y., Li, Y., Li, Z., Li, Z., Li, Z., Li, Z., Li, Z., Lin, J., Lin, X., Lin, Y., Lin, Z., Lin, Z., Liu, B., Liu, B., Liu, C., Liu, L., Liu, S., Liu, S., Liu, S., Liu, T., Liu, W., Liu, Y., Liu, Y., Liu, Y., Liu, Y., Liu, Z., Liu, Z., Lu, E., Lu, H., Lu, L., Lu, T., Lu, Z., Luo, A., Luo, G., Luo, J., Luo, Y., Lyu, B., Lyu, W., Mao, S., Mei, Y., Men, X., Ni, M., Niu, Y., Pan, S., Peng, S., Qi, Z., Qin, R., Qin, Z., Qin, Z., Qiu, H., Qiu, J., Qiu, J., Qu, B., Qu, Y., Shang, Z., Shao, Y., Shen, H., Shi, J., Shi, J., Shi, L., Shi, S., Siu, W., Song, P., Song, X., Su, J., Su, Y., Su, Z., Sui, L., Sun, J., Sun, J., Sun, S., Sun, S., Sun, T., Sun, Y., Tai, Y., Tang, C., Tang, H., Tang, S., Tang, Z., Tian, C., Tian, R., Tian, Y., Tu, W., Wang, C., Wang, C., Wang, C., Wang, D., Wang, F., Wang, H., Wang, H., Wang, H., Wang, H., Wang, H., Wang, H., Wang, J., Wang, J., Wang, J., Wang, J., Wang, L., Wang, S., Wang, S., Wang, S., Wang, S., Wang, S., Wang, T., Wang, W., Wang, X., Wang, X., Wang, X., Wang, X., Wang, Y., Wang, Y., Wang, Y., Wang, Y., Wang, Y., Wang, Y., Wang, Y., Wang, Y., Wang, Z., Wang, Z., Wang, Z., Wang, Z., Wang, Z., Wang, Z., Wei, C., Wei, M., Wei, S., Wen, Z., Wu, F., Wu, H., Wu, R., Wu, W., Wu, X., Wu, Y., Wu, Y., Wu, Y., Wu, Z., Xian, X., Xiang, C., Xiang, Y., Xiao, B., Xiao, C., Xiao, X., Xie, J., Xie, X., Xie, Y., Xie, Z., Xing, B., Xiong, Y., Xu, B., Xu, B., Xu, J., Xu, J., Xu, J., Xu, J., Xu, L. H., Xu, Q., Xu, S., Xu, S., Xu, T., Xu, T., Xu, W., Xu, X., Xu, Y., Xu, Y., Xu, Y., Xu, Z., Xue, H., Yan, J., Yan, Y., Yang, F., Yang, G., Yang, H., Yang, J., Yang, R., Yang, W., Yang, X., Yang, X., Yang, Y., Yang, Y., Yang, Y., Yang, Y., Yang, Z., Yang, Z., Yang, Z., Yang, Z., Yao, H., Ye, D., Ye, H., Ye, W., Ye, Z., Yin, B., Yin, H., Yin, X., Yu, C., Yu, H., Yu, L., Yu, S., Yu, S., Yu, T., Yuan, E., Yuan, M., Yue, T., Yue, W., Yue, Y., Zha, D., Zhan, H., Zhang, B. H., Zhang, D., Zhang, F., Zhang, H., Zhang, H., Zhang, H., Zhang, J., Zhang, J., Zhang, J., Zhang, K., Zhang, M., Zhang, P., Zhang, Q., Zhang, R., Zhang, R., Zhang, S., Zhang, S., Zhang, X., Zhang, X., Zhang, Y., Zhang, Y., Zhang, Y., Zhang, Y., Zhang, Y., Zhang, Y., Zhang, Y., Zhang, Y., Zhang, Y., Zhang, Y., Zhang, Z., Zhang, Z., Zhao, B., Zhao, C., Zhao, F., Zhao, J., Zhao, J., Zhao, S., Zhao, W., Zhao, X., Zhao, X., Zhao, Y., Zhao, Z., Zheng, H., Zheng, H., Zheng, R., Zheng, S., Zheng, T., Zhong, H., Zhong, L., Zhong, L., Zhou, M., Zhou, Q., Zhou, R., Zhou, R., Zhou, X., Zhou, Y., Zhou, Z., Zhu, J., Zhu, L., Zhu, X., Zhu, Y., Zhu, Y., Zhu, Z., Zhuang, C., Zhuang, W., and Zu, X. Kimi K3: Open frontier intelligence. _arXiv preprint arXiv:2607.24653_, 2026.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th symposium on operating systems principles_, pp. 611–626, 2023.

- LangChain. Context Engineering. https://blog.langchain.com/context-engineering-for-agents, 2025.

- LangChain. LangChain: The agent engineering platform. https://www.langchain.com, 2026.

- Li, H., He, R., Mang, Q., Zhang, Q., Mao, H., Chen, X., Zhou, H., Zhang, H., Cheung, A., Gonzalez, J., and Stoica, I. Continuum: Efficient and robust multi-turn LLM agent scheduling with KV cache time-to-live. _arXiv preprint arXiv:2511.02230_, 2025.

- Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., Safahi, E., Meirom, S., Belinkov, Y., Shalev-Shwartz, S., Abend, O., Alon, R., Asida, T., Bergman, A., Glozman, R., Gokhman, M., Manevich, A., Ratner, N., Rozen, N., Shwartz, E., Zusman, M., and Shoham, Y. Jamba: A hybrid Transformer-Mamba language model. _arXiv preprint arXiv:2403.19887_, 2024.

- Lin, C., Han, Z., Zhang, C., Yang, Y., Yang, F., Chen, C., and Qiu, L. Parrot: Efficient Serving of LLM-based Applications with Semantic Variable. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pp. 929–945. USENIX Association, 2024. URL https://www.usenix.org/conference/osdi24/presentation/lin-chaofan.

- Liu, Y., Cheng, Y., Yao, J., An, Y., Chen, X., Feng, S., Huang, Y., Shen, S., Zhang, R., Du, K., and Jiang, J. LMCache: An efficient KV cache layer for enterprise-scale LLM inference. _arXiv preprint arXiv:2510.09665_, 2025.

- Luo, M., Shi, X., Cai, C., Zhang, T., Wong, J., Wang, Y., Wang, C., Huang, Y., Chen, Z., Gonzalez, J. E., and Stoica, I. Autellix: An Efficient Serving Engine for LLM Agents as General Programs. _arXiv preprint arXiv:2502.13965_, 2025.

- OpenAI. Codex: Open-source coding agent. https://github.com/openai/codex, 2026.

- Pan, R., Wang, Z., Jia, Z., Karakus, C., Zancato, L., Dao, T., Wang, Y., and Netravali, R. Marconi: Prefix caching for the era of hybrid LLMs. _Proceedings of Machine Learning and Systems_, 7, 2025a.

- Pan, Z., Ding, Y., Guan, Y., Wang, Z., Yu, Z., Tang, X., Wang, Y., and Ding, Y. FastTree: Optimizing Attention Kernel and Runtime for Tree-Structured LLM Inference. In _Proceedings of Machine Learning and Systems_, volume 7, 2025b.

- Pan, Z., Patel, A., Hu, Z., Shen, Y., Guan, Y., Li, W.-L., Qin, L., Wang, Y., and Ding, Y. KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows. _arXiv preprint arXiv:2507.07400_, 2025c.

- Pan, Z., Shen, Y., Hu, Z., Wang, Z., Manocha, A., Wang, Z., Yu, Z., Guan, Y., and Ding, Y. ScaleSim: Serving Large-Scale Multi-Agent Simulation with Invocation Distance-Based Memory Management. _arXiv preprint arXiv:2601.21473_, 2026a.

- Pan, Z., Wang, M., Wu, C., Hu, Z., Qiang, X., Yu, Z., and Ding, Y. AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking. _arXiv preprint arXiv:2609.32283_, 2026b.

- Pan, Z., Wang, Q., Hu, Z., Chen, C., Guan, Y., Zhou, Y., Swanson, S., and Ding, Y. SmoothAgent: Efficient Long-Horizon LLM-Based Agent Serving with Lookahead Context Engineering. _arXiv preprint arXiv:2607.00151_, 2026c.

- Pan, Z., Wu, C., Hu, Z., Qiang, X., Yu, Z., and Ding, Y. RR-Evict: Fine-Grained Prefix Cache Eviction beyond LRU for Agentic LLM Serving. _arXiv preprint arXiv:2609.32278_, 2026d.

- Qin, R., Li, Z., He, W., Cui, J., Ren, F., Zhang, M., Wu, Y., Zheng, W., and Xu, X. Mooncake: Trading more storage for less computation—a KVCache-centric architecture for serving LLM chatbot. In _23rd USENIX Conference on File and Storage Technologies (FAST 25)_, pp. 155–170, 2025.

- Qwen Team. Qwen3.5: Towards Native Multimodal Agents. https://qwen.ai/blog?id=qwen3.5, February 2026.

- SemiAnalysis. CC Traces: Weka (April 2026). https://huggingface.co/datasets/semianalysisai/cc-traces-weka-042026, 2026. Published by SemiAnalysis.

- Shirokikh, M. and Nikolenko, S. Sparse Prefix Caching for Hybrid and Recurrent LLM Serving. _arXiv preprint arXiv:2605.05219_, 2026.

- Steinberger, P. and OpenClaw Community. OpenClaw: Personal AI Assistant. https://openclaw.ai, 2026.

- vLLM Team. vLLM Automatic Prefix Caching. https://docs.vllm.ai/en/latest/design/prefix_caching/, 2026.

- Waleffe, R., Byeon, W., Riach, D., Norick, B., Korthikanti, V., Dao, T., Gu, A., Hatamizadeh, A., Singh, S., Narayanan, D., Kulshreshtha, G., Singh, V., Casper, J., Kautz, J., Shoeybi, M., and Catanzaro, B. An empirical study of Mamba-based language models. _arXiv preprint arXiv:2406.07887_, 2024.

- Xia, T., Li, H., Li, Z., Chen, X., Kang, H., Qiao, Y., Xu, Y., and Stoica, I. Idleness is Relative: Exploiting Tool-Call Idle Windows for Offloading in Agentic Systems with MORI. _arXiv preprint arXiv:2606.00866_, 2026.

- Xie, Z., Xu, Z., Zhao, M., An, Y., Mailthody, V. S., Mahlke, S., Garland, M., and Kozyrakis, C. Strata: Hierarchical context caching for long context language model serving. In _20th USENIX Symposium on Operating Systems Design and Implementation (OSDI 26)_, pp. 1–16, 2026.

- Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., and Press, O. SWE-agent: Agent-computer interfaces enable automated software engineering. _Advances in Neural Information Processing Systems_, 37:50528–50652, 2024.

- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., and Cao, Y. ReAct: Synergizing reasoning and acting in language models. In _International Conference on Learning Representations (ICLR)_, 2023.

- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.-G. Orca: A Distributed Serving System for Transformer-Based Generative Models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_, pp. 521–538. USENIX Association, 2022. URL https://www.usenix.org/conference/osdi22/presentation/yu.

- Yu, L., Lin, J., and Li, J. Stateful large language model serving with Pensieve. In _Proceedings of the Twentieth European Conference on Computer Systems_, pp. 144–158, 2025.

- Zhang, C., Du, K., Liu, S., Kwon, W., Mo, X., Wang, Y., Liu, X., You, K., Li, Z., Long, M., Zhai, J., Gonzalez, J., and Stoica, I. Jenga: Effective memory management for serving LLM with heterogeneity. In _Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles_, pp. 446–461, 2025.

- Zhang, Y. and SGLang Team. Unified Radix Cache in SGLang: One Tree for Hybrid Model Prefix Caching. https://www.sglang.io/blog/unified-radix-cache, 2026.

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. SGLang: Efficient execution of structured language model programs. _Advances in Neural Information Processing Systems_, 37:62557–62583, 2024.

- Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., and Zhang, H. DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pp. 193–210. USENIX Association, 2024. URL https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin.

- Zhu, K., Jacob, M., Ma, C., Pan, Y., Wang, S., Krishnamurthy, A., and Kasikci, B. TraceLab: Characterizing Coding Agent Workloads for LLM Serving. _arXiv preprint arXiv:2606.30560_, 2026.

## AI USAGE DISCLOSURE

We used OpenAI Codex and ChatGPT to discuss research ideas, assist with manuscript writing, and prepare figures. We used Claude Code to assist with code development and experiments. The authors take full responsibility for the correctness, originality, and integrity of the paper.
