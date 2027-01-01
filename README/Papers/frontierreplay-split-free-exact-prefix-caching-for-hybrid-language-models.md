# FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models

> **Paper metadata**
>
> - **Authors:** Zekun Wang, Yizhuo Wang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-19
> - **Identifier:** arXiv:2611.26020v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.26020v1)
> - **Ingest source:** `README/Papers/pdfs/frontierreplay-split-free-exact-prefix-caching-for-hybrid-language-models.pdf` ([PDF](https://arxiv.org/pdf/2611.26020))
> - **Source SHA-256:** `ae9cc1d279a219942860597b97ec8488a78ff27fd2d030e76e23ba1e8fa73eaa`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Contrast the exact recovery target with work approximating recurrence from a suffix. Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) — Contrast exact prefix resumption with truncated suffix replay.
- [Obligo: Serving Hybrid LLM Agents via Recovery Obligations](./obligo-serving-hybrid-llm-agents-via-recovery-obligations.md) — Compare the boundary required for an exact recurrent cache hit.
- [Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs](./just-let-linear-states-forget-the-distant-past-prefix-caching-via-suffix-replay-for.md) — Compare reconstructing a segment with approximating an unavailable earlier state.
- **Papers:** [Kimi K3: Open Frontier Intelligence](./kimi-k3-open-frontier-intelligence.md) — cited in references (arXiv:2607.24653)
- **Papers:** [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](./sparse-prefix-caching-for-hybrid-and-recurrent-llm-serving.md) — cited in references (arXiv:2605.05219)
- **Papers:** [Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs](./tail-replay-escaping-the-curse-of-linear-attention-in-prefix-caching-for-hybrid-llms.md) — cited in references (arXiv:2608.30310)
- **Papers:** [ReplaySSM: Cache SSM Inputs, Not State](./replayssm-cache-ssm-inputs-not-state.md) — cited in references (arXiv:2610.13778)
- **Papers:** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](./splitwise-efficient-generative-llm-inference-using-phase-splitting.md) — cited in references (arXiv:2024.00019)
- **Papers:** [HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads](./histate-hierarchical-prefix-cache-management-for-hybrid-llm-serving-in-agentic.md) — cited in references (arXiv:2610.41508)
- **Papers:** [DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving](./dasc-decay-aware-state-compression-for-hybrid-linear-attention-serving.md) — cited in references (arXiv:2608.30386)
- **Papers:** [GDNShift: Bitwise Consistency and Performance Trade-offs in Live Migration of Gated DeltaNet Requests](./gdnshift-bitwise-consistency-and-performance-trade-offs-in-live-migration-of-gated.md) — cites this paper (arXiv:2611.26020)

---

# FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models

Zekun Wang Yizhuo Wang<sup>∗</sup>

_School of Computer Science, Beijing Institute of Technology_

\*Corresponding author.

## Abstract

Hybrid language models combine self-attention with recurrent layers whose in-place state updates restrict prefix reuse to exact saved positions. Saving states on a coarse grid wastes reusable prefixes, whereas existing fine-grained exact caches must cut the prefill forward pass at each mid-prompt checkpoint, adding scheduler steps that outweigh the reuse gains under load.

We observe that across multi-turn chat, agent loops, document question answering, and tree search, prefix reuse almost always ends at structural boundaries predictable in advance, such as turn ends and known branch points. We present **FrontierReplay**, a prefix caching system that materializes exact checkpoints at these boundaries _without_ cutting the prefill. While the forward pass runs uncut, FrontierReplay logs a short window of recurrent-layer inputs and invokes a cross-layer, state-only replay kernel to build the target state 6–37× cheaper per token than full recomputation without host synchronization. A frontier-aware retention policy prioritizes active anchors and proven branches while lending dead checkpoint slots to the attention KV cache.

Across diverse hybrid architectures, model scales, and workloads, FrontierReplay delivers clear gains over existing exact caches, lowering median time to first token (TTFT) by 16–89% (up to 8.9×), raising 80% service-level objective (SLO) capacity by up to 1.73×, and improving goodput by up to 4.26× (3.67× at larger scales). Compared with approximate replay methods, FrontierReplay delivers up to 1.54× higher goodput while preserving exact task accuracy, avoiding the up to 17% accuracy drop suffered by approximation on long contexts.

## 1 Introduction

Hybrid language models combine self-attention with recurrent state-space or linear-attention layers. Qwen3.5, Falcon-H1, Nemotron-3, Jamba, Kimi-K3, and GLM-5.3-Flash interleave the two layer types or run them in parallel inside each block, using Mamba-2, Gated DeltaNet (GDN), or Kimi Delta Attention as the recurrent component [1–9]. Their recurrent layers keep a fixed-size state instead of a key-value (KV) entry per token, which is what makes long contexts cheap. The same property makes prefix caching hard. Serving systems avoid recomputing a shared prefix by reusing cached KV pages [10–13], and attention KV can be truncated at any page boundary. A recurrent state cannot: it folds the whole history into one tensor that is overwritten as each token is processed. A cache can reuse it only at the exact positions where a copy was saved.

Figure 1: **Reuse ends at predictable positions that vLLM’s state grid misses.** Measured across each workload trace with an unbounded KV cache. (a) Share of reusable prefix tokens that lie past the last state block boundary of vLLM. (b) Share of reusable prefix tokens by where the prefix ends. A turn boundary is the template stable end or the end of a finished turn. A known branch point is one where two earlier requests have already diverged.

vLLM, a leading open-source serving engine, saves these copies on a coarse grid. With prefix caching enabled, its default _align_ mode cuts each prefill chunk at the next multiple of the recurrent state block (528 tokens for Qwen3.5-9B, 1568 for Falcon-H1-7B) and keeps the state at each grid point [14]. A request that shares a prefix up to some position restores the last grid point before it and recomputes the rest through the full model. Figure 1(a) shows the cost on four public workloads: the grid cannot serve 2–8% of the reusable prefix tokens on Qwen and 6–20% on Falcon, and those tokens are recomputed by every attention, feed-forward (MLP), and recurrent layer. Equally, when the single tail checkpoint of a request in align mode lands in request-unique tokens, or is recycled before the next turn arrives, the next turn misses the whole prompt [14].

Finer-grained exact caches exist. Marconi keeps states at request ends and at branch points of a radix tree [15]; Sparse Prefix Caching (SPC) places a few checkpoints per prompt where a learned overlap distribution says hits will land [16]. Both still face the mechanism behind the grid: a forward pass exposes the recurrent state only where it ends, so a checkpoint in the middle of a prompt requires ending a forward pass there. Each such cut adds a scheduler step and a short trailing chunk to the request. Under load this is not free. With identical checkpoint placement and identical prefill tokens, cutting at each target takes 1.44–1.86× as many prefill steps as our split-free design on chat, agent, and tree-search traces (§3.2), and SPC runs 1.44–1.52× as many prefill steps as vLLM on tree search and chat. Approximate caches such as SuffixReplay [17] and Tail-Replay [18] sidestep the problem by rebuilding an approximate state from the last few hundred tokens at hit time, at the cost of changing the model’s outputs.

Our starting observation is that reuse positions in these workloads are not arbitrary. Figure 1(b) classifies where each reused prefix ends. On every workload and both models, 79–100% of reusable tokens end at an earlier turn’s boundary: the position where the chat template’s generation prompt begins, or the end of a finished turn. Most of the rest ends at a branch point the server has already seen, such as a shared system prompt or a document that earlier questions diverged from. The server can therefore name the position of the next hit before the next request arrives. What it lacks is a cheap way to have an exact state there.

FrontierReplay supplies that state with _split-free checkpointing_. The prefill forward pass for a request runs uncut. While it runs, the runtime logs the recurrent-layer inputs over the short window between the request’s starting state and the target boundary; afterwards a cross-layer, state-only replay kernel recomputes only the recurrent updates over that window and writes an exact checkpoint at the target. Replay skips attention, MLPs, and output projections, so it costs 6–37× less per token than recomputing the span (Table 1) and adds only 1–3 ms of GPU work per checkpoint on an A800 without host synchronization. Unlike concurrent in-kernel side-output export (FlashStates [19]), which modifies native kernels and couples cost to operator chunk tiles, post-forward replay leaves forward kernels untouched and decouples 16-token boundaries from backend tile size (§6.4). Every cache hit is then a plain state copy. Because each checkpoint is large (49–67 MiB) and a cache can hold only a few hundred, FrontierReplay pairs split-free production with a retention policy built around the conversation frontier: checkpoints whose KV is gone are dead, ancestors superseded by a deeper checkpoint on the same path are dropped next, speculative ones follow, while proven branch points and the anchors of running requests are kept. Checkpoint slots that hold only dead state are lent to the attention KV pool.

We build FrontierReplay on vLLM 0.30.0 and evaluate it on Qwen3.5-9B (interleaved GDN) and Falcon-H1-7B (parallel Mamba-2) across ShareGPT conversations, SWE-agent tool sessions, LongBench document questions, and GSM8K tree search, against vLLM, Marconi, SPC, and SuffixReplay at a 32 GiB cache budget. Across all eight operating anchors, FrontierReplay is the best exact cache (1.11–4.26× vLLM goodput), raises 80% SLO capacity by up to 1.73×, and cuts median TTFT by 16–89% (1.1 s to 125 ms on Falcon SWE-agent). On tensor-parallel 27B and 34B models, it cuts median TTFT by 1.4–7.7× across all workloads and delivers up to 3.67× goodput on 34B tree search. Against approximate SuffixReplay, it ties on chat and agent traces and wins by 1.10–1.54× at high load while preserving exact long-context accuracy (where SuffixReplay drops 13–17% at 24K–32K tokens).

In summary, this paper makes four contributions:

- A measurement of where prefix reuse lands in hybrid-model serving and what producing an exact state there costs: reuse ends at predictable positions off the state grid, and cutting the prefill to reach them adds prefill steps that outweigh the reuse under load (§3).

- Split-free checkpointing, which produces exact recurrent checkpoints at 16-token boundaries within a bounded 1024-token replay window—without cutting the forward pass or modifying native kernels—using a short input log and tile-agnostic state-only replay (§4.2–§4.3).

- Frontier-aware checkpoint management and serving integration: a boundary planner that needs no future trace information, tiered retention with long-prefix protection, and lending of dead checkpoint slots to the KV pool (§4.3–§4.6).

- An implementation on vLLM and an evaluation on two hybrid architectures at five model sizes from 4B to 34B, four workloads, and three exact and one approximate baseline, including task-accuracy tests (§5–§6).

## 2 Background

**LLM inference.** A large language model (LLM) generates text autoregressively, and serving a request proceeds in two phases [20–22]. In the _prefill_ phase the engine processes all prompt tokens in parallel and produces the first output token. Prefill is compute-bound, and its duration, together with any time the request waits in queue, determines the _time to first token_ (TTFT). In the _decode_ phase the engine then produces one token per forward pass, each conditioned on everything before it. Decode is bound by memory bandwidth, and its pace determines the _time per output token_ (TPOT). So that decode does not recompute the past at every step, each attention layer keeps the keys and values of earlier tokens in a key-value (KV) cache.

Serving engines batch at iteration granularity: every scheduler step runs one forward pass over a batch that combines decode tokens of running requests with prefill tokens of newly admitted ones [10, 20]. _Chunked prefill_ splits a long prompt into chunks bounded by a per-step token budget, so that a long prefill does not stall the decode of other requests [21]. _Paged attention_ stores the KV cache in fixed-size pages, which avoids fragmentation and lets requests share pages [10], and engines replay each step’s kernels from pre-captured CUDA graphs to keep launch overhead low [10, 11, 23–25].

**Prefix caching.** Many requests repeat a long prefix of an earlier one: the history of a multi-turn conversation, the system prompt and tool outputs of an agent, or the document of a document-question workload. Prefix caching keeps the KV pages of finished requests and indexes 16-token pages by chained content hashes, so a new request reuses the longest cached page prefix and runs prefill only for the rest [10–12, 26]. Each reused token saves prefill computation, which shortens TTFT and leaves more of every batch to other requests. FrontierReplay works in this part of the system: it decides at which positions exact recurrent states are kept while a prompt is prefilled, produces them without changing how the prefill is chunked, and copies them back when a later request hits the cache. The model’s decode kernels are unchanged, and the state at the end of each finished turn is also kept.

**Hybrid models.** Self-attention gives direct access to every earlier token, but its KV cache grows with context length [10, 27]. State-space models (SSMs) and linear-attention layers instead fold the past into a fixed-size state [7, 28–31]. Because a fixed-size state limits exact recall, current model families combine both, either interleaving recurrent and attention layers (Qwen3.5 uses three GDN layers per attention layer) or running recurrent and attention heads in parallel inside each block (Falcon-H1) [1, 2, 32].

**Recurrent state updates.** A recurrent layer reads tokens in order and keeps, for each head, a state matrix. In Mamba-2 the state after token _t_ is

$$S_t = \alpha_t S_{t-1} + v_t k_t^\top, \qquad o_t = S_t q_t \tag{1}$$

where $S_t \in \mathbb{R}^{d_v \times d_k}$ and $d_k$ and $d_v$ are the key and value dimensions of the head. The key $k_t \in \mathbb{R}^{d_k}$, value $v_t \in \mathbb{R}^{d_v}$, and query $q_t \in \mathbb{R}^{d_k}$ are projections of the layer’s input at token _t_ (called $B_t$, $x_t$, and $C_t$ in the Mamba-2 paper [7]); $\alpha_t \in (0, 1)$ is a decay computed from the same input, and $o_t$ is the head’s output at token _t_. GDN adds a delta-rule correction [8, 33],

$$S_t = \alpha_t S_{t-1}\left(I - \beta_t k_t k_t^\top\right) + \beta_t v_t k_t^\top$$

in which $\beta_t \in (0, 1)$ is a per-token write strength and $I$ is the identity matrix: before writing the new key–value association, the layer erases what the state stored along $k_t$. In both architectures a short causal convolution over the last few inputs precedes the recurrence, and its sliding window is part of the layer’s state. Unrolling Eq. (1) over the _h_ tokens that follow position _c_ gives

$$S_{c+h} = \gamma_{1:h} S_c + \sum_{j=1}^{h} \gamma_{j+1:h}\, v_j k_j^\top, \qquad \gamma_{i:j} = \prod_{\ell=i}^{j} \alpha_\ell \tag{2}$$

where _j_ indexes the tokens after _c_ (so $v_j$ belongs to token _c_ + _j_), $\gamma_{i:j}$ is the decay accumulated from the _i_-th through the _j_-th of them, and the empty product $\gamma_{h+1:h}$ equals 1. GDN admits the same form once the product of its $(I - \beta_j k_j k_j^\top)$ factors is resolved chunk by chunk in WY representation, a compact form for products of rank-one updates [8, 34, 35]. The state at any later position is therefore a function of an earlier state and of the recurrent-layer inputs ($\alpha_j$, $\beta_j$, $k_j$, $v_j$) in between; attention, MLPs, and the outputs $o_t$ are not needed to compute it. FrontierReplay relies on this identity to produce states after the fact.

Figure 2: **Granularity mismatch in hybrid prefix caching.** (a) Attention-only models reuse 16-token KV pages up to any reuse boundary _t_. (b) With in-place recurrent state _S_ saved only on a coarse grid $g_1$, cached KV pages in [$g_1$, _t_) cannot be resumed alone, forcing full recomputation over that span.

**Prefix caching for hybrid models.** Attention KV can be reused page by page, but a recurrent layer must resume from its state at exactly the reuse position, so the reusable prefix of a hybrid model ends at the deepest position whose recurrent state was saved (Figure 2). vLLM’s align mode saves states at multiples of a state block, whose size is chosen so that one state occupies as many bytes as the attention pages of that block [14]; an opt-in mode that also saves the state at a shared-prefix junction requires speculative decoding.

## 3 Characterization and Design Opportunities

A fine-grained exact cache has to answer two questions: at which positions should it keep recurrent states, and how does it obtain a state at a position that a forward pass does not end at? We study both on the four workloads of our evaluation (§6.1), starting with where reuse actually ends.

### 3.1 Where does reuse end?

Across each workload trace, Figure 1 records the longest prefix each request shares with any earlier sequence. Two observations follow.

_A coarse grid wastes a visible share of reusable work._ The last grid point before the reuse boundary leaves 2–8% of reusable tokens unserved on Qwen (528-token blocks) and 6–20% on Falcon (1568-token blocks); ShareGPT and tree search lose the most, since much of their reuse is short relative to a block.

_Reuse boundaries are structural._ In a multi-turn conversation, the next turn re-renders the history and the shared prefix stops where the chat template closes the previous turn or begins its generation prompt. Agent sessions behave the same way, and their first calls additionally share a long system prompt. In LongBench, questions about one document diverge where the document ends; in tree search, siblings diverge at step boundaries. Across all eight model–workload pairs, 79–100% of reusable tokens end at an earlier turn’s boundary, and at most 8% end at a branch point that no earlier request has revealed. The position of most future hits is therefore known when the previous request is served. Knowing where to keep a state, however, is only half of the problem; the cache must also obtain that state.

### 3.2 Producing a state there requires cutting the prefill

A prefill forward pass leaves only one recurrent state behind: the state after its last token. To keep a state at a boundary _t_ inside a prompt, an exact cache must end a forward pass at _t_ and run the remaining tokens as a separate, usually short, chunk in the next scheduler step (Figure 3a). vLLM’s align mode does exactly this at grid points, Marconi does it at branch points, and SPC at each placed checkpoint.

Figure 3: **Two ways to obtain the exact state at a reuse boundary** _t_ **.** (a) Ending the forward at _t_ saves the checkpoint in step _k_ and leaves the short suffix [_t_, _n_) for step _k_ + 1. (b) FrontierReplay runs one uncut forward over [_s_, _n_) and logs recurrent-layer inputs for [_s_, _t_). State-only replay then writes the checkpoint at _t_ in the same scheduler step without host synchronization.

The price of a cut is an extra prefill step, not extra tokens. To measure it in isolation, consider two configurations of our system that keep checkpoints at the same boundaries and therefore compute the same prefill tokens, one cutting the forward pass at each boundary and one not. Cutting inflates prefill steps by 1.44–1.86× on ShareGPT, SWE-agent, and ToT, and 1.05–1.09× on LongBench where cuts are sparse (Figure 4a). SPC shows the same effect: on Qwen tree search it computes fewer prefill tokens than vLLM yet runs 1.44× as many prefill steps, and 1.52× as many on Falcon ShareGPT. Every extra step delays the request’s first token and occupies a batch slot that decode steps of other requests could use. Under load, the steps cost more than the extra reuse saves. On Falcon SWE-agent, the cutting configuration reaches 1.92× the goodput of vLLM, while the same checkpoints obtained without cuts reach 3.47× (§6.4). Table 2 summarizes how each design obtains a state at a mid-prompt boundary, and the next subsection shows that a cut is not the only way.

### 3.3 State-only replay is cheap

Equation (2) suggests another option: let the forward pass run uncut from the chunk start _s_, keep the recurrent-layer inputs for the window [_s_, _t_), and recompute only the recurrence afterwards. Figure 4 contrasts the scheduler-step cost of boundary cuts with the GPU cost of state-only replay, and Table 1 gives the fitted model parameters. We fit the GPU time of replaying a span of _L_ tokens through all recurrent layers as _a_ + _b_ · _L_, where the intercept _a_ is the fixed cost of one replay (kernel launches and reading the starting state) and the slope _b_ is the cost per replayed token. Likewise, _c_ denotes the per-token slope of an ordinary prefill over the same span. The intercept _a_ is 1.0–3.8 ms, and _b_ is 5.8–36.9× smaller than _c_ (Figure 4b), because replay executes no attention, MLP, normalization, or output projection. The ratio _c/b_ grows with model size (5.8× for Qwen3.5-4B, 20.7× for 27B, 36.9× for Falcon-H1-34B), since the recurrent state grows more slowly than the rest of the model. Comparing replayed states against those of an uninterrupted prefill over the same tokens, we find them identical bit for bit, so replay can stand in for the forward pass without changing results.

Figure 4: **Scheduler-step penalty of boundary cuts versus GPU efficiency of state-only replay.** (a) Cutting the forward pass at each reuse boundary inflates prefill scheduler steps by 1.05–1.86× relative to split-free execution with identical checkpoints and token counts. (b) Per-token GPU replay latency _b_ versus full prefill slope _c_ across five hybrid models (Table 1); skipping attention and MLPs yields a 5.8–36.9× leverage that widens with model scale.

### 3.4 Checkpoints are large and few

Cheap production raises the next question: how many checkpoints can a cache afford to keep? A checkpoint holds the recurrent and convolution state of every recurrent layer: 49.1 MiB for Qwen3.5-9B (and 4B) and 66.9 MiB for Falcon-H1-7B. Within a 32 GiB cache budget, a checkpoint pool holds only 105–208 of them, while 32 concurrent requests each occupy working states and every turn of every session creates new candidates. Which ones to keep matters more than in a KV cache. A frequency- or recency-based policy keeps a conversation’s older ancestors, which every later turn passes through, and evicts the newest anchor, which is the only one the next turn can use. Speculative checkpoints, such as the end of each prompt or of each finished turn, crowd out branch points that have already proven useful. A good policy must therefore know where each checkpoint stands relative to the sessions that may still reach it.

Table 1: **State-only replay costs 6–37** _×_ **less per token than recomputing the span through the model.** All-layer replay measured in isolation on one A800. The GPU time to replay a span of _L_ tokens is fitted as _a_ + _b_ · _L_, where _a_ is the fixed cost of one replay and _b_ the cost per replayed token; _c_ is the per-token cost of an ordinary prefill over the same span, and leverage is _c/b_. Checkpoint is the size of one all-layer state; log is the per-token size of the recurrent-layer input log.

| Model | Checkpoint (MiB) | Log (KiB/tok) | Replay $a$ (ms) | $b$ (µs/tok) | Prefill $c$ (µs/tok) | Leverage $c/b$ |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 49.1 | 363 | 1.49 | 3.90 | 22.5 | 5.8× |
| Qwen3.5-9B | 49.1 | 363 | 1.48 | 3.89 | 53.7 | 13.8× |
| Qwen3.5-27B | 146.8 | 957 | 3.78 | 9.76 | 202.1 | 20.7× |
| Falcon-H1-7B | 66.9 | 312 | 1.02 | 3.00 | 33.5 | 11.2× |
| Falcon-H1-34B | 146.1 | 729 | 1.97 | 6.53 | 241.3 | 36.9× |

Table 2: **How exact and approximate caches obtain recurrent state at a reuse boundary.**

| Method | State at a mid-prompt boundary | Cut | Exact |
|---|---|---|---|
| vLLM align [14] | forward ends at the block grid | yes | yes |
| Marconi [15] | forward ends at a branch point | yes | yes |
| SPC [16] | forward ends at a planned point | yes | yes |
| SuffixReplay [17] | approximate rebuild at every hit | no | no |
| **FrontierReplay** | **state-only replay after the forward** | **no** | **yes** |

## 4 System Design

### 4.1 Overview

FrontierReplay decouples _when_ checkpoints are materialized from _how_ prefill chunks are scheduled, separating host control from GPU state execution (Figure 5). On the host, the scheduler tracks a radix tree over 16-token chained prefix hashes, each checkpoint’s frontier tier, and the pool mapping between checkpoints and KV blocks. On the GPU, HBM is partitioned into three disjoint regions managed over stable virtual addresses: the paged attention KV cache, a checkpoint pool backed by CUDA virtual memory (VMM), and a bounded staging log of 16-token input pages.

Figure 5: **FrontierReplay architecture.** The host scheduler maintains a prefix index over 16-token pages and manages checkpoint placement, retention, and dead-slot reclaim. ① The index returns the deepest checkpoint _c_ on the cached prefix. ② The worker copies it into the request’s state slot. ③ The uncut prefill over [_c_, _n_) writes KV pages and stages recurrent-layer inputs for [_c_, _t_) in a temporary log. ④ State-only replay starts from the saved state at _c_ and writes the checkpoint at _t_ into a free slot. ⑤ The scheduler publishes the checkpoint after the GPU event completes. Solid arrows show data and execution flow. Dashed arrows show control flow, including the reassignment of dead checkpoint slots to the KV pool.

Each request passes through five stages: (1) _Lookup and restore_: When a request arrives, the radix index locates the longest resident KV prefix [0, _b_) and the deepest resident checkpoint _c_ ≤ _b_. The scheduler leases _c_ so it cannot be evicted while in use and schedules a state copy into the request’s working slot, leaving [_c_, _n_) to run under ordinary chunked prefill. (2) _Boundary planning_ (§4.3): Using only structural cues visible at admission—chat-template ends, finished turns, and known branch junctions—the planner selects mid-chunk targets _t_₁ < ··· < _t_ₘ within a 1024-token replay window (capping wider spans to proactive cuts). (3) _Uncut forward and logging_ (§4.2): The prefill step executes without cuts; entry-point hooks copy each recurrent layer’s inputs over [_s_, _t_ₘ) and precision-rounding bitmasks into request-private log pages. (4) _Asynchronous replay and publication_ (§4.2, §4.6): On the same CUDA stream, a cross-layer replay kernel advances the leased state over the logged inputs to materialize each checkpoint without host synchronization, and the host exposes new checkpoints to lookups and frees the log once the step’s GPU event retires. (5) _Frontier retention and reclaim_ (§4.4, §4.5): A tiered eviction policy preserves running anchors and proven branches, while a periodic controller reassigns excess dead checkpoint pages to expand the KV pool without breaking CUDA graphs.

### 4.2 Split-free checkpointing

When the planner assigns targets _t_₁ < ··· < _t_ₘ inside a prefill chunk that starts at _s_, FrontierReplay keeps the chunk intact and does three things.

**Lease the starting state.** Replay needs the exact state at _s_, and the forward pass overwrites the working state. The scheduler therefore requires a resident checkpoint at _s_: the one the request restored from, the natural checkpoint saved at the end of its previous chunk, or the empty state at position 0. It leases that checkpoint so it cannot be evicted before the replay runs, and reserves a free slot for the output. If no such checkpoint exists, the target falls back to a cut.

**Log the window.** During the forward pass, the inputs of every recurrent layer for positions [_s_, _t_ₘ) are copied into 16-token log pages, storing the per-token projections, gate inputs, and any required page-end convolution state (Table 1). Log pages are private to the request, so concurrent siblings that share a prefix never contend for them, and they are invisible to lookups.

**Replay state-only.** Right after the forward pass, in the same scheduler step, a replay kernel applies Eq. (2) to every recurrent layer, starting from the leased state and running over the logged window; it writes the state at each target into the reserved checkpoint slot. The kernel is designed to be both cheap and exact: (a) it computes only state transitions and never the per-token outputs _o_ₜ; (b) it reaches all recurrent layers through device-side pointer tables, so one replay takes a handful of kernel launches rather than one launch sequence per layer; and (c) it reproduces the numerics of the forward pass that produced the log. Each log page records, as bitmasks, the chunk and decode-step boundaries at which that pass rounded the state to its storage precision, and replay splits the span and rounds at the same positions. Replay is enqueued on the same CUDA stream as the forward pass and as every later reader of the checkpoint, so stream order alone guarantees that the inputs are ready and the result is complete before use; the scheduler never waits for the GPU. The checkpoint is published to the index once the GPU event recorded after the replay completes, and the log pages are then released.

The window is bounded by design. Before dispatch, targets _>_ 1024 tokens past chunk start are capped to a proactive cut; at runtime, prepare degrades safely to an exact cut if no live start anchor or free log page is available. Because the log is staging memory rather than a persistent cache, in-flight windows remain compact (median 96, p90 768 tokens; 99.5% within-window completion at 32 GiB). Compared with in-kernel export (§6.4), post-forward replay trades this bounded staging footprint (412–630 MiB replay workspace plus a 1.14–1.39 GiB VMM input-log slab, totaling 1.76–1.79 GiB within a 2 GiB budget) for zero edits to native kernels or CUDA-graph signatures, dynamic target selection, and latency decoupled from coarse tiles (_C_ =256).

### 4.3 Boundary planner

The planner chooses targets using only information that is available when a request is scheduled.

- _Template stable end._ At startup FrontierReplay renders the model’s chat template on two probe conversations and compares the generation prompt of one turn with how the next turn re-renders that turn. The common prefix defines the model’s trailing template suffix. For every request, the position just before this suffix becomes a target, so the next turn finds an exact anchor at its reuse boundary.

- _End of a finished turn._ When decoding ends, the state at the last 16-token boundary of prompt plus output is copied into a checkpoint; it costs no replay because decode states pass through every page boundary.

- _Branch junction._ If a request’s KV match ends at a radix node that already has two children and no checkpoint, and the node is at least 256 tokens deep, the node becomes a target for this request, so every later sibling restores exactly there. System prompts of agent sessions and documents shared by several questions are found this way.

- _Chunk ends._ Chunked prefill ends every chunk on a 16-token boundary; the state there is available for free and is offered to the pool as a low-priority _natural_ checkpoint.

For Falcon-H1 the planner never places or restores a state below 1568 tokens. Short Mamba-2 states stored in bfloat16 (BF16) are sensitive to rounding before the decay has damped the initial history.

### 4.4 Frontier retention

Every resident checkpoint belongs to one tier, and eviction removes the checkpoint with the lowest tier, breaking ties by least recent use:

- _Dead_ (_−_1): some KV page of its prefix has been evicted, so no lookup can reach it.

- _Superseded_ (0): a deeper resident checkpoint lies on the same path with no branch junction in between, and some other request has already continued past it; or it is a natural checkpoint and a deeper natural checkpoint exists on the same path.

- _Speculative_ (1–2): natural checkpoints (1) and template or finished-turn anchors not yet used (2).

- _Proven_ (3): a branch junction, or a checkpoint that at least two distinct requests have restored from.

- _Running_ (4): the anchor of a request that is still executing; its session’s next turn will need it.

When the pool is full, a new natural checkpoint is admitted only if it would evict a dead or superseded one.

The ordering follows from how sessions move. A conversation’s newest anchor is the only checkpoint its next turn can use, but under a frequency-based utility it looks least valuable, since no request has restored from it yet; evicting it while its producer is still decoding breaks the session’s reuse chain, which is why running anchors rank highest. Branch junctions serve every future sibling, whereas the speculative anchor at a prompt end serves at most one follow-up, so junctions are protected from the stream of speculative anchors that each new prompt brings. Finally, promotion to the proven tier requires two _distinct_ restoring requests: in a multi-turn session every turn restores once from its predecessor, so a single restore would make every anchor of every conversation permanent.

**Retaining long prefixes.** The checkpoint at the end of a document query can include question-specific tokens and lie beyond the prefix shared with later queries. Under eviction pressure, FrontierReplay protects one existing natural checkpoint per long-prefix group: the deepest chunk boundary within one prefill budget (2048 tokens) before the template-stable end and at least two budgets (4096 tokens) from the start. While its KV remains resident and no deeper reachable junction exists, this checkpoint receives the same priority as a proven checkpoint (tier 3). Recent lookups also estimate how many reusable tokens would be lost without each checkpoint; within each tier, eviction removes lower-loss checkpoints first and promotes repeatedly hit checkpoints whose estimated loss reaches one prefill budget.

### 4.5 Dead-checkpoint reclaim

The checkpoint and KV pools have separate budgets, and pressure can be lopsided. Under client-side queueing, a session may wait between calls while other requests churn the KV pool; its prompt-end KV pages are evicted, its anchor becomes dead, and the checkpoint pool fills with dead states while the KV pool is the bottleneck. FrontierReplay therefore runs a controller every 16 requests. It counts checkpoints that died because their KV was evicted; if no checkpoint above tier 0 has been evicted in the last four periods (the checkpoint pool is not binding), it moves up to min(16, 2_d_) slots, where _d_ is the dead count, from the checkpoint pool to the KV pool, evicting only tier _≤_ 0 checkpoints and never shrinking the pool below a floor that covers the working states of running requests. Memory moves at the granularity of CUDA virtual-memory pages [36], so both pools keep stable addresses for CUDA graphs [25, 37]. Its own evictions are not counted as signal, so the controller cannot feed itself.

### 4.6 Serving integration

**Decode.** FrontierReplay tracks 16-token page states during decode for turn-end reuse, and inserts at most one isolated decode step when one-token decodes coincide with pending prefills, leaving decode kernels unchanged.

**Execution.** Replay, copy, and log kernels are compiled and captured during engine warmup, before any request is served. Pages and checkpoints become visible to lookups only after the GPU event of the step that wrote them, so a preempted or failed step never exposes partial state. All decisions above run in the scheduler process at request granularity.

## 5 Implementation

FrontierReplay is built on vLLM 0.30.0 [10, 14]. It replaces vLLM’s prefix cache for hybrid models and keeps the rest of the engine, including model execution, attention kernels, the paged KV cache, and CUDA graphs. It hooks the scheduler where prefill chunks are formed, the recurrent-state block manager, and the prefill and decode entry points of the recurrent layers, and it adds the replay kernels (Triton [38]), the radix index and policy (Python), and a pool manager over CUDA virtual memory [36]. GDN and Mamba-2 need different log formats and replay kernels (§4.2) but share all policy code. The design requires only a hash-indexed paged KV cache, control over prefill chunk ends, and access to recurrent-layer inputs. For comparison we implemented the baselines on the same runtime (§6.1). Marconi’s admission and eviction policy is ported to the serving path and checked against the authors’ reference implementation [15], and SPC follows its paper [16], including the dynamic program that places its checkpoints. The authors of SuffixReplay have not released their source code, so we implemented it independently from the description in their paper [17]. All exact baselines share our runtime, vLLM’s decode path, and the same restore floor, so differences between them come from where and how they keep state.

## 6 Evaluation

Our evaluation answers four questions: (1) Does FrontierReplay improve end-to-end goodput, latency, and SLO capacity over vLLM and existing exact caches (§6.2)? (2) How does it compare against approximate replay in throughput and task accuracy (§6.3)? (3) How much does each design component contribute, how does it behave under tighter cache budgets, and what overhead does it add (§6.4)? (4) How do these gains scale across model sizes (§6.5)?

### 6.1 Setup

**Platform, models, and default scope.** Unless specified otherwise, all runs use one NVIDIA A800 80 GB GPU with vLLM 0.30.0, BF16 weights, chunked prefill (2048-token budget), piecewise CUDA graphs, and a 32 GiB cache budget under a joint SLO of TTFT ≤ 500 ms and mean TPOT ≤ 50 ms. The primary models are Qwen3.5-9B [1] (24 GDN and 8 attention layers, FP32 recurrent state, 528-token block) and Falcon-H1-7B [2] (44 parallel hybrid blocks, BF16 Mamba-2 state, 1568-token block). Qwen3.5-4B, Qwen3.5-27B, and Falcon-H1-34B appear in §6.5; the 27B and 34B models run with two-way tensor parallelism and fixed per-GPU pools.

**Workloads and metrics.** We evaluate four public traces tokenized with each model’s chat template: _ShareGPT_ [39] (4–8-turn windows, final prompt ≥ 4K tokens), _SWE-agent_ [40, 41] (4–8-call tool sessions, initial prompt ≥ 8K tokens), _LongBench_ [42] (32 documents of 8–30K tokens with 195 Zipf(1.1) queries), and _ToT_ [43–45] (eight-branch GSM8K search trees). Sessions arrive as Poisson processes at offered load λ (calls/s) with child calls issued upon parent completion and recorded responses replayed identically across systems. Every point runs in a cold process after untimed warmup; goodput divides SLO-passing calls (within a 180 s timeout) by total wall time. Throughout §6, anchor, ablation, and multi-run 27B/34B points report means over three paired runs with 95% Student-_t_ confidence intervals (shown as error bars or bracketed intervals), while full load/SLO sweeps, capacity budgets below 32 GiB (except 16 GiB Falcon ShareGPT), 4B runs, and single-point follow-ups (marked<sup>†</sup>) use one paired run per operating point.

**Baselines.** _vLLM_ (align mode) uses its native 32 GiB unified KV-and-state cache. The checkpoint-based exact baselines—_Marconi_ (request-end/branch states with FLOP-aware eviction [15]), _SPC_ (four DP-planned checkpoints per prompt [16]), and _Fixed-1024_ (periodic 1024-token cuts)—receive 20 GiB for KV and 12 GiB for states. FrontierReplay partitions the 32 GiB budget into 20 GiB KV, 10 GiB checkpoints, and 2 GiB log/replay workspace; all exact methods share Falcon’s 1568-token restore floor (§4.3). Approximate _SuffixReplay_<sup>∗</sup> [17] caches four hidden-state rows per 64-token page and rebuilds recurrent state from zero over min(5% · hit, 512) rows on interleaved models (Qwen).

### 6.2 End-to-End Goodput, Latency, and Capacity

Figure 6 plots goodput across offered loads, and Table 3 consolidates the anchor comparisons, key tail/median latencies, and 80% SLO capacities. FrontierReplay outperforms every exact cache across all eight model–workload pairs. Gains are largest where structural reuse ends between vLLM’s state grid points and saved recomputation keeps the server out of overload: on Falcon SWE-agent (λ=2), where vLLM recomputes up to 1567 tokens per agent call and stalls into overload, FrontierReplay reaches 4.26× vLLM’s goodput and cuts median TTFT from 1.1 s to 125 ms (eliminating request failures that make vLLM’s p99 latency unbounded). On Qwen ShareGPT and LongBench, FrontierReplay improves anchor goodput by 1.27× and 1.23×, widening to 3.28× at λ=6 on Qwen LongBench as vLLM collapses under load. Marconi and SPC trail vLLM at most anchors because Marconi’s request-end checkpoints trail chat-template boundaries and SPC’s periodic checkpoints cut prefill mid-prompt.

Figure 6: **Goodput versus offered load across both models and all four workloads.** SuffixReplay<sup>∗</sup> (Qwen only) approximates the recurrent state and is evaluated alongside exact baselines under the default 32 GiB budget.

Table 3: **FrontierReplay leads exact caches on goodput, tail latency, and 80% SLO capacity.** SuffixReplay<sup>∗</sup> (SR<sup>∗</sup>) is approximate and targets interleaved models.

| Model | Workload (λ) | Goodput: FrontierReplay | Goodput: SR<sup>∗</sup> | Goodput: Marconi | Goodput: SPC | TTFT p50 (ms) | TPOT p99 (ms) | SLO capacity: vLLM | SLO capacity: FrontierReplay | Gain |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | ShareGPT (λ=4) | 1.27 [1.21, 1.32] | 1.27 | 0.79 | 0.77 | 168→96 | 42→30 | 3.41 | 4.43 | 1.30× |
| Qwen3.5-9B | SWE-agent (λ=2) | 1.11 [1.09, 1.12] | 1.09 | 0.45 | 0.86 | 173→107 | 81→55 | 1.66 | 2.20 | 1.33× |
| Qwen3.5-9B | LongBench (λ=4) | 1.23 [1.22, 1.24] | 1.21 | 0.00 | 0.69 | 114→62 | 181→179 | 2.14 | 2.46 | 1.15× |
| Qwen3.5-9B | ToT (λ=8) | 1.13 [1.07, 1.19] | 0.89 | 0.67 | 0.85 | 80→68 | 75→41 | 10.25 | 12.86 | 1.25× |
| Falcon-H1-7B | ShareGPT (λ=4) | 1.22 [1.17, 1.27] | n/a | 1.15 | 0.77 | 667→246 | 44→36 | 2.72 | 2.86 | 1.05× |
| Falcon-H1-7B | SWE-agent (λ=2) | 4.26 [3.50, 5.01] | n/a | 2.39 | 0.82 | 1.1 s→125 | ∞→100 | 0.69 | 1.11 | 1.60× |
| Falcon-H1-7B | LongBench (λ=2) | 1.13 [1.11, 1.16] | n/a | 0.25 | 0.95 | 154→82 | 215→207 | 1.23 | 1.63 | 1.32× |
| Falcon-H1-7B | ToT (λ=8) | 1.19 [1.15, 1.23] | n/a | 0.66 | 0.77 | 129→98 | 127→48 | 4.40 | 7.60 | 1.73× |

On workloads where vLLM already captures most document or prefix blocks, frontier retention unlocks the remaining bottleneck. On Falcon LongBench (λ=2), protecting one deep natural checkpoint per long-prefix group leaves only 4 requests with ≥ 8192 tokens of resident KV lacking a recoverable state, cuts scheduled prefill tokens by 33.6%, lifts token hit rate from 0.88 to 0.92, and raises anchor goodput to 1.13×; at λ=4, where all other exact methods drop to zero SLO attainment, FrontierReplay still achieves 22.8% SLO attainment (0.92 calls/s, median TTFT 10.45 s). On two-token ToT search steps (λ=8), FrontierReplay keeps Qwen’s TPOT violations at zero (p99 TPOT 41 vs. 75 ms, 481 vs. 427 passing calls, 1.13× goodput, extending to 1.23× at λ=16) while holding median TTFT at 68 ms (below vLLM’s 80 ms). Across all eight anchors, FrontierReplay achieves the lowest median TTFT (reduced by 16–46% on Qwen and 24–89% on Falcon) and the lowest p99 TPOT among exact methods.

Figure 7 varies SLO strictness from 0.25× to 3× the default bounds at the anchor loads. FrontierReplay consistently stays on top, with the widest margins under strict latency targets (e.g., 85% vs. 65% on Qwen ShareGPT and 64% vs. 45% on Qwen SWE-agent at 0.6× SLO). Summarizing the full load sweep via 80% SLO capacity (Table 3, right; using 80% as in prior TPOT-constrained studies [21, 22, 46] since several workloads never reach 90% even at minimum load), FrontierReplay increases sustainable load on all eight pairs by 1.15–1.33× on Qwen and 1.05–1.73× on Falcon (including a paired λ=0.5 sweep for Falcon SWE-agent).

Figure 7: **SLO attainment under scaled latency targets** (scale 1 = 500 ms TTFT, 50 ms TPOT) at the anchor loads.

### 6.3 Exactness vs. Approximate Reuse

SuffixReplay<sup>∗</sup> avoids prefill cuts without checkpoints, making it the closest competitor on Qwen in Figure 6. In side-by-side runs at the highest contested loads (Table 4), FrontierReplay matches SuffixReplay<sup>∗</sup> on ShareGPT and SWE-agent and wins on ToT at λ=16 (1.10×) and LongBench at λ=6 (1.54×): SuffixReplay<sup>∗</sup> re-runs every recurrent block (including MLPs) over up to 512 rows on every hit, whereas FrontierReplay pays a 0.2 ms state copy at hit time and replays once per checkpoint.

Table 4: **Against approximate SuffixReplay**<sup>∗</sup> **, exact FrontierReplay ties on ShareGPT and SWE-agent and wins on LongBench and ToT.** Goodput ratio FrontierReplay / SuffixReplay<sup>∗</sup> at the highest contested loads on Qwen3.5-9B, 32 GiB.

| Workload | Run 1 | Run 2 | Run 3 | Mean [95% CI] | Verdict |
|---|---|---|---|---|---|
| ShareGPT (λ=8) | 0.978 | 1.023 | 0.956 | 0.986 [0.90, 1.07] | tie |
| SWE-agent (λ=4) | 1.020 | 1.012 | 1.006 | 1.013 [1.00, 1.03] | tie |
| SWE-agent (λ=6) | 1.054 | 1.065 | 0.974 | 1.031 [0.91, 1.15] | tie |
| LongBench (λ=6) | 1.550 | 1.551 | 1.513 | 1.538 [1.48, 1.59] | win |
| ToT (λ=16) | 1.091 | 1.130 | 1.082 | 1.101 [1.04, 1.16] | win |

Figure 8: **Exact replay preserves long-context accuracy; approximate reuse degrades at 24K–32K tokens.** RULER variable tracking on Qwen3.5-9B relative to vLLM.

More importantly, approximation alters outputs on long contexts. Over 303 LongBench, needle-in-a-haystack, and RULER variable-tracking (VT) items [42, 47] plus an 800-question VT sweep (Figure 8), greedy generation with FrontierReplay matches vLLM at 100.2–100.3% relative score (_p_ ≥ 0.34 across all lengths, 92% token-identical outputs, with the remaining differences arising solely from near-tie floating-point non-associativity across dynamic concurrent batch shapes—matching the logit deviation of other exact caches with zero non-tie argmax flips). By contrast, SuffixReplay<sup>∗</sup> shifts outputs systematically (only 33% token-identical) and loses 13–17% relative accuracy on VT at 24K and 32K tokens for _k_ =512 (15–18% for _k_ =128; _p_ < 10<sup>−9</sup>).

### 6.4 Mechanism Attribution, Memory Pressure, and Overhead

Figure 9: **Ablation on four representative bottlenecks.** Cumulative components (left to right) versus Fixed-1024 (periodic cuts) and vLLM (dashed line).

**Mechanism attribution.** Following our taxonomy, Figure 9 breaks down four bottlenecks from variant B (cut-based stable anchors). _Split-free checkpointing_ yields the largest gain: removing cuts lifts Qwen ShareGPT (1.56 to 1.71 calls/s), raises Falcon SWE-agent (0.37 to 0.67 vs. 0.19 for vLLM), and cuts Falcon ToT median TPOT from 39 to 33 ms (4.17 to 4.95 calls/s). _Frontier tiers and junction checkpoints_ preserve shared prefixes on Qwen LongBench (2.39 to 2.58 calls/s; median TTFT 113 to 81 ms) and lift Falcon ToT to 5.77 calls/s (and Falcon LongBench from 0.90 to 1.13×). _Dead-checkpoint reclaim_ frees stale slots under queueing, bringing Falcon SWE-agent to 0.74, Falcon ToT to 5.85 (1.19× vLLM), and Qwen ShareGPT to 1.91 calls/s (1.25×). Across all 12 evaluated ablation settings (eight 32 GiB anchors and four 16 GiB Chat/Agent settings), FrontierReplay beats vLLM in goodput on every setting (with 95% CIs strictly above 1.0×) and lowers median TTFT on 11 of 12, while Fixed-1024 trails vLLM everywhere.

Figure 10: **Goodput across tighter cache budgets (16, 24, and 32 GiB).** Evaluates ShareGPT (λ=4) and SWE-agent (λ=2) as available GPU KV and state memory is halved down to 16 GiB.

**Tighter cache budgets.** Figure 10 halves the budget down to 16 GiB on ShareGPT and SWE-agent. FrontierReplay leads all exact baselines at 11 of 12 points: on Qwen SWE-agent at 16 GiB, elastic VMM borrowing preserves 98.7% split-free completion (97 log drops) and 1.37 versus 0.76 calls/s for vLLM (1.81×), while Marconi and SPC collapse to 0.07 and 0.32 calls/s. On Falcon SWE-agent at 16–24 GiB, all systems saturate below 0.21 calls/s as tighter checkpoint slots (66–82)—not log exhaustion (0 drops)—trigger 7.2% fallback to exact cuts.

**System overhead.** Across all eight 32 GiB anchors, restores (≈ 0.2 ms median, < 0.9 ms p99) and replay (1.2–3.1 ms) consume ≤ 1.2% of GPU wall time, and host scheduling adds ≤ 1.2%. The 1.76 GiB (Qwen: 0.62+1.14) and 1.79 GiB (Falcon: 0.40+1.39) allocations are static provisioned workspace-plus-VMM-record slabs; mean active writes are only 68.4 and 23.9 MiB/step (47.0 MiB overall), sustaining 99.5% within-window completion (0.5% runtime fallback across 30 runs) while cutting prefill tokens by 12–77% over vLLM.

Figure 11: **Post-forward replay vs. in-kernel export on Falcon-H1-7B**<sup>†</sup> **.** Off-tile cuts trigger partial-tile scans in Mamba-2 (_C_ tile=256), letting FrontierReplay outperform multi-target export, cutting, and vLLM on SWE-agent and ToT.

**In-kernel state export.**<sup>†</sup> We compare FrontierReplay against multi-target in-kernel state export (_M_ cap=8, inspired by FlashStates [19]) implemented on the same vLLM runtime. In-kernel export patches 3 native kernels (538 LOC) and adds 3 CUDA-graph signatures versus zero for FrontierReplay, yielding a clear tile-width crossover. On fine-chunk GDN (Qwen3.5-9B, _C_ tile=64), export handles _m_ ≤ 8 targets in _O_(1) time (19.7–19.9 vs. 23.2–36.0 ms isolated), edging out FrontierReplay by 1.5–2.5% on ShareGPT and SWE-agent (2.02 vs. 1.97 and 1.40 vs. 1.38 calls/s). On coarse-chunk Mamba-2 (Falcon-H1-7B, _C_ tile=256), off-tile boundaries ($d \bmod 256 \neq 0$) force partial-tile scans (+18.4–26.6 ms over native). Across Falcon workloads, FrontierReplay achieves +17% goodput and 15% lower median TTFT on SWE-agent (Figure 11; 0.78 vs. 0.67 calls/s, 132 vs. 155 ms), +59% goodput and 11% lower TTFT on ToT (5.91 vs. 3.72 calls/s, 95 vs. 107 ms), and +16% goodput with 30% lower TTFT on LongBench (1.56 vs. 1.34 calls/s, 82 vs. 116 ms).

### 6.5 Scaling Across Model Sizes

Figure 12 evaluates Qwen3.5-4B (single GPU) and tensor-parallel Qwen3.5-27B and Falcon-H1-34B (two GPUs, 32 GiB/GPU, calibrated so vLLM median TTFT stays below 1 s). Because per-token staging records scale linearly _O_(_d_) with width (363 to 957 KiB/tok on Qwen; 312 to 729 KiB/tok on Falcon, sharded across TP ranks with 0 log drops) while prefill compute scales quadratically _O_(_d_²), replay leverage rises from 5.8× (4B) to 20.7× (27B) and 36.9× (34B) (Table 1). FrontierReplay cuts median TTFT by 1.42–7.69× on every 27B and 34B workload and raises goodput on seven of eight: on 34B ToT, vLLM drops to 0.58 hit rate and 143 ms TPOT, whereas FrontierReplay holds 0.96 coverage for 3.67× goodput and 7.69× lower median TTFT; on 27B ToT, clearing decode TPOT contention (p99 168 to 67 ms) raises goodput to 1.58×.

Figure 12: **Model scaling across five sizes (4B to 34B).** Loads are calibrated so vLLM stays below 1 s median TTFT.

Two regimes mark the design boundary. On small 4B ToT (λ=12), which already has TPOT slack, eliminating all 18 TPOT misses trades +7 ms of median TTFT (55 to 62 ms) for 0.99× goodput (445 vs. 444 passing calls). On 34B LongBench (λ=0.5), FrontierReplay cuts median TTFT (225 to 135 ms) yet trails vLLM in goodput (0.76×, 0.83 vs. 0.90 hit rate): static tensor-parallel sub-pools (22 GiB KV + 82 state slots/GPU vs. vLLM’s 32 GiB unified cache) underperform a unified pool when workloads are KV-capacity-bound with sparse replay reuse and live tail slots block contiguous reclaim (22 blocked attempts), motivating dynamic cross-pool KV scaling as future work.

## 7 Related Work

**Exact prefix caching for hybrid models.** vLLM caches recurrent states on a block grid by cutting prefill chunks at grid points and, with speculative decoding, at detected junctions [14]. SGLang stores states at step ends in a radix tree with separate LRU lists [11]. Marconi admits states at request ends and branch points, evicting by FLOP efficiency per byte [15]. SPC places fixed checkpoint counts per prompt via dynamic programming over an overlap histogram [16]. All four obtain mid-prompt states by ending a forward pass there. Concurrent work FlashStates [19] avoids cuts via in-kernel single-target export and dependency-aware eviction. FrontierReplay keeps structural checkpoints without touching native kernels (0 vs. 538 modified LOC), outperforming export on coarse-tile Mamba-2 (§6.4), and manages pools via frontier tiers and VMM dead-slot reclaim. HiState [48] offloads checkpoints to SSD and DASC [49] compresses states; both are orthogonal to split-free replay.

**Approximate reuse.** SuffixReplay rebuilds recurrent state from zero over sparse cached hidden states [17], Tail-Replay replays a trailing window [18], and HybridCache reuses quantized or stale states [50]; all avoid cuts but alter long-context outputs.

**Recurrent-state replay within a request.** ReplaySSM buffers recent inputs with a base state to cut decode writes and enable speculative rollback [35]. FrontierReplay instead applies unrolled recurrence across requests to materialize prefix checkpoints rather than serving a single sequence.

**Serving systems.** Orca, vLLM, SGLang, Llumnix, Sarathi-Serve, FlashInfer, FlashAttention-2, DistServe, Splitwise, LoongServe, and Mooncake established modern scheduling, paged KV, fast attention, and disaggregation [10, 11, 20–24, 46, 51–53]; CachedAttention, CacheBlend, PromptCache, and Preble share KV [12, 13, 26, 54], while vAttention manages VMM memory [37]. Our retention adapts GDSF [55] with frontier position.

## 8 Conclusion

Hybrid models reuse prefixes only at exact recurrent states, and cutting prefill costs more than it saves under load. Because reuse ends at predictable template and branch boundaries, FrontierReplay builds exact checkpoints after an uncut forward pass via an input log and state-only replay kernel under frontier-aware retention. Across two architectures and four workloads, it leads every exact cache at all anchors (up to 4.26× vLLM goodput; 3.67× on 34B) while matching approximate speed with exact outputs.

## References

- [1] Qwen Team. Qwen3.5: Towards native multimodal agents, February 2026. https://qwen.ai/blog?id=qwen3.5.

- [2] Jingwei Zuo, Maksim Velikanov, Ilyas Chahed, et al. Falcon-H1: A family of hybrid-head language models redefining efficiency and performance, 2025. arXiv:2507.22448.

- [3] NVIDIA. Nemotron 3 Ultra: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning, 2026. arXiv:2606.15007.

- [4] Barak Lenz, Opher Lieber, Alan Arazi, et al. Jamba: Hybrid Transformer-Mamba language models. In _Proceedings of the International Conference on Learning Representations (ICLR)_, 2025.

- [5] Kimi Team. Kimi K3: Open frontier intelligence, 2026. arXiv:2607.24653.

- [6] Z.ai. GLM-5.3-Flash model card, 2026. https://huggingface.co/zai-org/GLM-5.3-Flash.

- [7] Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_, volume 235 of _Proceedings of Machine Learning Research_, pages 10041–10071, 2024.

- [8] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated Delta Networks: Improving Mamba2 with delta rule. In _Proceedings of the International Conference on Learning Representations (ICLR)_, 2025.

- [9] Kimi Team. Kimi Linear: An expressive, efficient attention architecture, 2025. arXiv:2510.26692.

- [10] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_, pages 611–626, 2023.

- [11] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, et al. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems (NeurIPS)_, volume 37, pages 62557–62583, 2024.

- [12] In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khandelwal, and Lin Zhong. Prompt cache: Modular attention reuse for low-latency inference. In _Proceedings of Machine Learning and Systems (MLSys)_, pages 715–769, 2024.

- [13] Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, and Yiying Zhang. Preble: Efficient distributed prompt scheduling for LLM serving. In _Proceedings of the International Conference on Learning Representations (ICLR)_, 2025.

- [14] vLLM Team. vLLM: A high-throughput and memory-efficient inference and serving engine for LLMs (version 0.30.0), 2026. Git tag v0.30.0, https://github.com/vllm-project/vllm/tree/v0.30.0.

- [15] Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, and Ravi Netravali. Marconi: Prefix caching for the era of hybrid LLMs. In _Proceedings of Machine Learning and Systems (MLSys)_, 2025.

- [16] Mikhail Shirokikh and Sergey Nikolenko. Sparse prefix caching for hybrid and recurrent LLM serving, 2026. arXiv:2605.05219.

- [17] Yirui Liu, Ruoling Qi, Xuaner Wu, Yuxin Jin, Jian Chen, Penghang Liu, Yafei Huang, Jiawei Shao, and Xuelong Li. Just let linear states forget the distant past: Prefix caching via suffix replay for hybrid LLMs, 2026. arXiv:2609.33477.

- [18] Yirui Liu, Ruoling Qi, Xuaner Wu, Penghang Liu, and Jian Chen. Tail-Replay: Escaping the curse of linear attention in prefix caching for hybrid LLMs, 2026. arXiv:2608.30310.

- [19] Chenxi Li, Weili Xu, Tianyi Zhang, Jue Wang, Zhongzhu Zhou, and Chenfeng Xu. FlashStates: Unlocking flexible hybrid state management for agentic LLM inference, November 2026. alphaXiv preprint, https://www.alphaxiv.org/abs/2611.flashstate.

- [20] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. Orca: A distributed serving system for Transformer-based generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_, pages 521–538. USENIX Association, 2022.

- [21] Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pages 117–134. USENIX Association, 2024.

- [22] Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pages 193–210. USENIX Association, 2024.

- [23] Zihao Ye, Lequn Chen, Ruihang Lai, et al. FlashInfer: Efficient and customizable attention engine for LLM inference serving. In _Proceedings of Machine Learning and Systems (MLSys)_, 2025.

- [24] Tri Dao. FlashAttention-2: Faster attention with better parallelism and work partitioning. In _Proceedings of the International Conference on Learning Representations (ICLR)_, 2024.

- [25] Alan Gray. Getting started with CUDA graphs, September 2019. NVIDIA Technical Blog, https://developer.nvidia.com/blog/getting-started-with-cuda-graphs/.

- [26] Bin Gao, Zhuomin He, Puru Sharma, Qingxuan Kang, Djordje Jevdjic, Junbo Deng, Xingkun Yang, Zhou Yu, and Pengfei Zuo. Cost-efficient large language model serving for multi-turn conversations with CachedAttention. In _2024 USENIX Annual Technical Conference (USENIX ATC 24)_, pages 111–126. USENIX Association, July 2024.

- [27] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In _Advances in Neural Information Processing Systems (NIPS)_, volume 30, pages 5998–6008, 2017.

- [28] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast autoregressive transformers with linear attention. In _Proceedings of the 37th International Conference on Machine Learning (ICML)_, volume 119 of _Proceedings of Machine Learning Research_, pages 5156–5165. PMLR, 2020.

- [29] Bo Peng, Eric Alcaide, Quentin Anthony, et al. RWKV: Reinventing RNNs for the transformer era. In _Findings of the Association for Computational Linguistics: EMNLP 2023_, pages 14048–14077. Association for Computational Linguistics, December 2023. doi:10.18653/v1/2023.findings-emnlp.936.

- [30] Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. In _First Conference on Language Modeling (COLM)_, 2024.

- [31] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_, volume 235 of _Proceedings of Machine Learning Research_, pages 56501–56523. PMLR, 2024.

- [32] Roger Waleffe, Wonmin Byeon, Duncan Riach, et al. An empirical study of Mamba-based language models, 2024. arXiv:2406.07887.

- [33] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. In _Advances in Neural Information Processing Systems (NeurIPS)_, volume 37, 2024.

- [34] Christian Bischof and Charles Van Loan. The WY representation for products of Householder matrices. _SIAM Journal on Scientific and Statistical Computing_, 8(1):s2–s13, 1987. doi:10.1137/0908009.

- [35] Ze-Wei Liou, Harris Nover, Amey Naik, Andrii Skliar, Igor Shovkun, Ido Shahaf, and Tri Dao. ReplaySSM: Cache SSM inputs, not state, 2026. arXiv:2610.13778.

- [36] Cory Perry and Nikolay Sakharnykh. Introducing low-level GPU virtual memory management, April 2020. NVIDIA Technical Blog, https://developer.nvidia.com/blog/introducing-low-level-gpu-virtual-memory-management/.

- [37] Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ramachandran Ramjee, and Ashish Panwar. vAttention: Dynamic memory management for serving LLMs without PagedAttention. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_, pages 1133–1150. ACM, 2025. doi:10.1145/3669940.3707256.

- [38] Philippe Tillet, H. T. Kung, and David Cox. Triton: An intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL)_, pages 10–19. ACM, 2019. doi:10.1145/3315508.3329973.

- [39] Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, and Yonghao Zhuang. Vicuna: An open-source chatbot impressing GPT-4 with 90%* ChatGPT quality, March 2023. https://lmsys.org/blog/2023-03-30-vicuna/.

- [40] John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In _Advances in Neural Information Processing Systems (NeurIPS)_, volume 37, pages 50528–50652, 2024.

- [41] John Yang, Kilian Lieret, Carlos E. Jimenez, Alexander Wettig, Kabir Khandpur, Yanzhe Zhang, Binyuan Hui, Ofir Press, Ludwig Schmidt, and Diyi Yang. SWE-smith: Scaling data for software engineering agents. In _Advances in Neural Information Processing Systems (NeurIPS)_, pages 107402–107452, 2025.

- [42] Yushi Bai, Xin Lv, Jiajie Zhang, et al. LongBench: A bilingual, multitask benchmark for long context understanding. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)_, pages 3119–3137, August 2024.

- [43] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, et al. Training verifiers to solve math word problems, 2021. arXiv:2110.14168.

- [44] Shunyu Yao, Dian Yu, Jeffrey Zhao, Izhak Shafran, Tom Griffiths, Yuan Cao, and Karthik Narasimhan. Tree of thoughts: Deliberate problem solving with large language models. In _Advances in Neural Information Processing Systems (NeurIPS)_, volume 36, pages 11809–11822, 2023.

- [45] Peiyi Wang, Lei Li, Zhihong Shao, Runxin Xu, Damai Dai, Yifei Li, Deli Chen, Yu Wu, and Zhifang Sui. MathShepherd: Verify and reinforce LLMs step-by-step without human annotations. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)_, pages 9426–9439, August 2024.

- [46] Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. Splitwise: Efficient generative LLM inference using phase splitting. In _Proceedings of the 51st ACM/IEEE Annual International Symposium on Computer Architecture (ISCA)_, pages 118–132, 2024. doi:10.1109/ISCA59077.2024.00019.

- [47] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. RULER: What’s the real context size of your long-context language models? In _First Conference on Language Modeling (COLM)_, 2024.

- [48] Zaifeng Pan, Lucas Wang, Xinwei Qiang, Yanbo Zhou, Chang Chen, Zhengding Hu, Yue Guan, and Yufei Ding. HiState: Hierarchical prefix cache management for hybrid LLM serving in agentic workloads, 2026. arXiv:2610.41508.

- [49] Yanqi Yu, Pingwei Sun, Jianchao Tan, Tao Zhang, Yuchen Xie, Xunliang Cai, and Yao Liu. DASC: Decay-aware state compression for hybrid linear-attention serving, 2026. arXiv:2608.30386.

- [50] Xin Wang, Hao Yu, Yi Zhang, Jianwei Zhang, Huiqiang Jiang, Bo Zheng, Mi Zhang, and Dayiheng Liu. HybridCache: Enhancing prefix caching for linear–softmax language models. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2026.

- [51] Biao Sun, Ziming Huang, Hanyu Zhao, Wencong Xiao, Xinyi Zhang, Yong Li, and Wei Lin. Llumnix: Dynamic scheduling for large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pages 173–191. USENIX Association, 2024.

- [52] Bingyang Wu, Shengyu Liu, Yinmin Zhong, Peng Sun, Xuanzhe Liu, and Xin Jin. LoongServe: Efficiently serving long-context large language models with elastic sequence parallelism. In _Proceedings of the ACM SIGOPS 30th Symposium on Operating Systems Principles (SOSP)_, pages 640–654, 2024. doi:10.1145/3694715.3695948.

- [53] Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. Mooncake: Trading more storage for less computation — A KVCache-centric architecture for serving LLM chatbot. In _23rd USENIX Conference on File and Storage Technologies (FAST 25)_, pages 155–170, Santa Clara, CA, February 2025. USENIX Association.

- [54] Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, and Junchen Jiang. CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. In _Proceedings of the Twentieth European Conference on Computer Systems (EuroSys)_, pages 94–109. ACM, 2025. doi:10.1145/3689031.3696098.

- [55] Ludmila Cherkasova. Improving WWW proxies performance with greedy-dual-size-frequency caching policy. Technical Report HPL-98-69R1, Hewlett-Packard Laboratories, 1998.
