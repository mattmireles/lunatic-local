# Spool: Low-Latency Streaming Inference for Hybrid Vision-Language Models

> **Paper metadata**
>
> - **Authors:** Rui Ning, Om Chabra, Hari Balakrishnan
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-17
> - **Identifier:** arXiv:2611.23228v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.23228v1)
> - **Ingest source:** `README/Papers/pdfs/spool-low-latency-streaming-inference-for-hybrid-vision-language-models.pdf` ([PDF](https://arxiv.org/pdf/2611.23228))
> - **Source SHA-256:** `0591aeb6db60e8b4cca1cc86f2ad16bad462c9e54746b5855997575bdcd686f2`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2611.23228v1) — rotated and shifted query/key notation in the attention-score derivation; panel captions for Figure 7; HTML SHA-256 `958b13f16ba68a7ca2e94637505a477d7cbb0210734e80e3d1d6542c80529b44`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [ReSink: Why Retaining Recurrent State Breaks Attention Sinks in Hybrid LLM](./resink-why-retaining-recurrent-state-breaks-attention-sinks-in-hybrid-llm.md) — Compare recovery requirements after eviction across different attention windows.
- [AnchorKV: Lossless Key-Value Cache Reconstruction from Layer-Sparse Residual Anchors](./anchorkv-lossless-key-value-cache-reconstruction-from-layer-sparse-residual-anchors.md) — Compare recovery requirements after eviction across different attention windows.
- **Papers:** [GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs](./gatesight-recurrent-memory-anticipates-attention-memory-for-query-agnostic-kv.md) — cited in references (arXiv:2610.14754)
- **Papers:** [ReplaySSM: Cache SSM Inputs, Not State](./replayssm-cache-ssm-inputs-not-state.md) — cited in references (arXiv:2610.13778)
- **Papers:** [Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs](./tail-replay-escaping-the-curse-of-linear-attention-in-prefix-caching-for-hybrid-llms.md) — cited in references (arXiv:2608.30310)
- **Papers:** [Marconi: Prefix Caching for the Era of Hybrid LLMs](./marconi-prefix-caching-for-the-era-of-hybrid-llms.md) — cited in references (arXiv:2411.19379)

---

# Spool: Low-Latency Streaming Inference for Hybrid Vision-Language Models

Rui Ning<sup>1</sup> Om Chabra<sup>1</sup> Hari Balakrishnan<sup>1</sup>

<sup>1</sup>Computer Science and Artificial Intelligence Laboratory, Massachusetts Institute of Technology, Cambridge, MA, USA. Correspondence to: Hari Balakrishnan <hari@csail.mit.edu>.

Preprint. Copyright 2026 by the author(s).

## Abstract

Applications such as visual accessibility agents and robotics require answering questions about recent video content promptly, over a bounded window of past frames (e.g., the last two minutes). Hybrid vision-language models (VLMs), which interleave attention with linear recurrent layers such as Gated DeltaNet (GDN), are attractive for this setting, but maintaining a sliding window is expensive. The reason is that recurrent layers combine all past frames into a shared state, so expiring old frames normally requires re-running the entire window through the model. We observe that the recurrent update is _affine_ in the state with input-dependent coefficients, so the effect of each frame can be captured as a transformation that composes associatively. We present Spool, a training-free framework that caches per-frame state transformations and composes them efficiently as the window advances, removing expired frames from each recurrent layer’s state without replaying frames through the backbone. Removal is exact within each layer; as with key-value eviction in attention, expired frames can retain residual influence through the cached inputs computed by earlier layers. We design a dedicated data structure and GPU kernels to achieve low caching and composition overhead. Across five open-source hybrid VLMs and four video reasoning benchmarks, Spool achieves the lowest p95 time-to-first-token in all 20 model–benchmark tests, reducing it by a geometric mean of 6.6× over the faster of two recent vLLM baselines, while improving accuracy by 2.3 percentage points on average.

## 1 Introduction

In streaming video understanding, a vision-language model (VLM) continuously ingests video frames and answers user prompts in real time. Consider the example where a robot receives a request and reasons through successive actions using its camera. Responses must be fast and accurate because the environment changes rapidly, new frames arrive continually, and poor visual perception leads to inaccurate actions. Other applications include visual accessibility agents (Zhang et al., 2025), medical video understanding (Su et al., 2026), interactive live sports analytics (Chen et al., 2025a; Xu et al., 2026), streaming content moderation (Yew et al., 2026), and industrial and manufacturing applications (Zhuge et al., 2026).

The key challenge is that these models (e.g., Qwen3.5-VL (Qwen Team, 2026), Nemotron 3.5 Super VL (NVIDIA, 2026)) incur computational cost for every new frame and eventually reach the model’s maximum context length. Streaming systems therefore maintain a sliding window: they keep the video’s last _N_ frames and evict older ones (e.g., with _N_ = 60, frame 1 is evicted when frame 61 arrives). Serving engines such as vLLM (Kwon et al., 2023) and SGLang (Zheng et al., 2024) reuse computation across requests through prefix caching. However, prefix caching requires the beginning of the sequence to remain unchanged. Once the window evicts the first frame, the cache is invalidated, forcing recomputation of every remaining frame (e.g., frames 2 through 61).

Attention layers can avoid this recomputation by evicting the key-value (KV) entries of expired frames directly. Hybrid VLMs, however, make the problem more difficult. They interleave two types of layers (Fig. 2): attention layers, which store per-token KV entries for retrieving past information, and linear recurrent layers such as Gated DeltaNet (GDN) (Yang et al., 2025), which mix successive frames into a single fixed-size state. KV entries can be evicted individually, but the recurrent state has no per-frame entries to remove. For queries restricted to the current window, expired frames should no longer affect the answer, yet their influence persists in the recurrent state after the corresponding KV entries are evicted. Removing it normally requires re-running the entire window through the model, a slow process.

To address this problem, we introduce **Spool**. Our key insight is that, with no additional training, _we can cache how each video frame transforms the recurrent state, and reuse these transformations as the window advances_. This lets Spool both incorporate new frames and remove the influence of expired frames without re-running the window.

Spool addresses three challenges.

**Challenge 1: Removing expired frames from recurrent state.** Unlike attention, which keeps a memory entry per token, a recurrent layer keeps a fixed-size state that every new frame updates (Fig. 1). Conventional state checkpointing (i.e., storing the GDN state after every frame) does not help, because each checkpoint already contains information from earlier frames that should expire. Our observation is that _a GDN (or Mamba) update is an affine transformation of the previous state_, _St_ = _St−1At_ + _Bt_, so the updates for all tokens in a frame compose into a single affine transformation. Rather than caching states, Spool caches the multiplicative and additive coefficients (_A, B_) of each frame’s transformation. Composing the coefficients of the frames in the current window and applying the result to the initial state rebuilds each recurrent layer’s state without re-running the backbone. Removal is exact within each layer; expired frames retain residual influence only through the inputs that earlier layers computed while those frames were in context, as with KV eviction in attention. We show in §5 that this residual effect has little impact on accuracy, and that caching the coefficients requires only a modest amount of extra memory (4.8 GiB, or 18%, for a 9B model).

**Challenge 2: Making reconstruction efficient.** Applying the cached transformation of every frame in the window takes _O_(_W_) work per update, where _W_ is the window length in frames. Because affine transformations compose associatively, Spool caches the combined transformations of consecutive frames in a segment tree and reconstructs the state with _O_(log _W_) compositions.

**Challenge 3: Reclaiming attention memory.** Unlike the recurrent state, attention KV entries can be removed individually. However, serving engines store the KV cache in fixed-size pages. Evicting early frames leaves partially occupied pages, and compacting the surviving entries would require copying memory proportional to the retained context. Spool instead fills vacated KV slots with the entries of newly arriving frames. To prevent positional indices from growing indefinitely, Spool periodically rebases cached rotary position embeddings (RoPE), preserving relative-position attention without recomputing visual representations.

We evaluate Spool on six open-source hybrid VLMs, from 0.8B to 122B parameters with GDN and Mamba-2 recurrent layers, and four streaming video benchmarks, against vLLM-Omni with and without its recently added incremental prefill. In online serving, Spool achieves the lowest p95 time-to-first-token in all 20 model–benchmark tests, reducing it by a geometric mean of 6.6× (up to 35.7×) over the faster baseline and 33.8× over vLLM-Omni, keeping p95 under 1 s in 16 of 20 model–benchmark tests compared with 3 for incremental prefill. Because fewer questions are dropped under streaming load, it also improves online accuracy by 2.3 percentage points on average and by up to 18.4 points on Beyond3D. Without timing pressure, Spool stays within −1.6 to +1.8 points of the more accurate baseline in all 24 offline tests. Its caching components reduce per-frame ingestion latency by 7–17% relative to a naive cache, KV filling saves up to 1.8 GiB of peak memory, and after 1024 expired frames, state reconstruction keeps KL divergence from vLLM-Omni about 2.5× lower than without it.

_Figure 1._ **Spool maintains a sliding video window without replaying retained frames.** (a) Shifting the window retains four of five frames. (b) Prefix-cache invalidation forces the retained context to be rebuilt. (c) Spool composes cached recurrent transformations and reclaims key–value slots by moving surviving tail entries into holes left by eviction.

_Figure 2._ **Architecture of the hybrid VLM.** Multiple input frames are converted into visual tokens by a vision encoder and passed alongside text tokens into a unified backbone. This backbone interleaves recurrent layers, which update a fixed-size state for each token, with attention layers, which retain per-token key–value entries.

## 2 Background and Motivation

### 2.1 VLMs for Realtime Video Understanding

VLMs combine visual perception with language understanding, allowing users to ask natural language questions about images and video. For video, they can reason across frames about events and how a scene changes over time.

Streaming applications (§1) impose three requirements. First, answers must arrive promptly and reflect recent observations; second, processing must keep pace with incoming frames; and third, services handling many concurrent streams need high throughput at low cost. These requirements are hard to meet because every frame requires visual encoding and language model computation.

A streaming VLM processes frames incrementally and retains model state to reuse earlier computation. When a question arrives, it generates an answer from the accumulated video context and the question. To operate within finite resources on long-running streams, the system keeps a sliding window of recent frames, in which older frames expire as new ones arrive. This workflow involves three operations: video updates, question answering, and maintaining the state for the active window.

### 2.2 Hybrid VLM Architecture

Figure 2 illustrates the architecture of a hybrid VLM. A vision encoder converts each incoming frame into a sequence of visual tokens, and instructions and questions are embedded as text tokens. The language backbone processes the combined sequence causally and generates answer tokens autoregressively.

The backbone interleaves two types of sequence-mixing layers that differ in how they represent history: attention layers retain separate entries for earlier tokens, while recurrent layers summarize history in a fixed-size state.

**Attention layers.** An attention layer accesses preceding tokens through their key and value vectors, which are retained in a KV cache during inference. New tokens reuse these cached entries to compute attention outputs. The cache preserves separately addressable entries for individual tokens, allowing the model to precisely retrieve specific pieces of past information, though the required memory size increases directly with the length of the context (Kwon et al., 2023).

**Recurrent layers.** Recurrent layers, including Mamba-style state-space layers and Gated DeltaNet (GDN), accumulate history in a fixed-size state. This allows them to process long sequence lengths by completely decoupling memory consumption from the amount of context observed. They help a model maintain a persistent summary of past information (Gu & Dao, 2023; Dao & Gu, 2024; Yang et al., 2025).

For fixed layer inputs, their core updates take the affine form

$$s_t = A_t s_{t-1} + b_t, \tag{1}$$

where _A_<sub>_t_</sub> transforms existing memory and _b_<sub>_t_</sub> incorporates new information. State memory remains independent of sequence length, with earlier inputs combined within the shared state.

### 2.3 KV Cache Management

**Paged storage.** The KV cache grows as new tokens are processed. Paged attention divides its storage into fixed-size chunks of GPU memory, called _pages_, each with space for a fixed number of tokens’ key–value pairs (Kwon et al., 2023). A sequence of tokens/blocks/frame entries can span multiple pages, which need not be adjacent in memory. A _page table_ records which page holds each consecutive group of entries, and the attention computation consults this table to find the keys and values it needs. The cache can therefore grow by allocating additional pages as needed.

Because frames produce variable numbers of tokens, frame boundaries often fall across KV pages. As a simple example, consider a page of four token entries, where the first six tokens belong to expired frames. Evicting these tokens frees the first page (tokens 1–4), but the second page must retain tokens 7–8. This leaves two invalid entries (tokens 5–6) alongside live entries in the same page. These _holes_ cannot be reclaimed by freeing the page and must be excluded from attention.

**Position information.** A token’s logical position identifies where it occurs in the input sequence; its storage location identifies where its KV entry resides in memory. An attention layer compares a new token’s query vector with cached keys to compute weights for a weighted sum of their associated values. Rotary position embeddings (RoPE) encode token positions by rotating query and key vectors according to position indices (Su et al., 2021). The resulting attention scores depend on relative position differences. Since keys are cached after rotation, each stored key already carries position information. Evicting old tokens reduces the number of cached entries, but does not automatically reset the positions assigned to subsequent tokens.

### 2.4 Context Window Maintenance

Streaming VLMs continuously process a live stream of video blocks while answering intermittent user questions. Each block contains multiple contiguous frames, and each frame can produce a different number of visual tokens. To respect the model’s context limit, the system maintains a fixed prefix (e.g., the system prompt) followed by a _sliding window_ of recent video blocks. The window is constrained by both frame and token budgets, with tokens reserved for questions and generated responses.

Consider a window of five blocks (Fig. 1). As frames _F_1 through _F_5 arrive, the model incrementally appends them, using prefix caching to reuse computed states. However, at maximum capacity, the arrival of _F_6 requires evicting _F_1, shifting the window from

$$[F_1, F_2, F_3, F_4, F_5] \longrightarrow [F_2, F_3, F_4, F_5, F_6].$$

Although four blocks remain unchanged, their cached recurrent representations were computed with _F_1 in the context, making its information remain mixed into a shared state. Consequently, evicting _F_1 leaves stale information that can interfere with answers about the active window, particularly when expired and current content conflict (Xiao et al., 2023; Chen et al., 2024; see also §5).

Conventional implementations must therefore recompute the entirety of the retained blocks when inserting a frame (_F_6). This _window rebuild_ repeats computation for existing blocks in the context window (_F_2, . . . , _F_5), despite their substantial overlap with the previous window. When evaluated with a Qwen3.5-9B (NVIDIA A100, 128 frame window), we observe that a full rebuild takes 6.288 s at the median, compared with 0.215 s for a normal block append—a 29.2× increase (Fig. 3). Such latency spikes are particularly costly for real-time video understanding.

Recent approaches like vLLM-Omni’s incremental-prefill strategy (vLLM-Omni Contributors, 2025) work by reducing the rebuild frequency by evicting in batches rather than advancing the window one block at a time. In our evaluated configuration, it discards the oldest half of the window when capacity is reached. This approach has three limitations: (1) full rebuilds still cause tail-latency spikes; (2) batch eviction discards potentially useful context that could otherwise remain within the budget; and (3) reserving capacity for batch eviction prevents continuous use of the full context budget.

This highlights an opportunity to eliminate redundancy by reusing the cached states of retained blocks. The central challenge, however, is reusing these states while effectively removing the influence of blocks no longer in the active context.

_Figure 3._ **Cost of window rebuilding.** Here we plot time for a frame to be processed by Qwen3.5-9B on 1 A100. Every time the window must be rebuilt from scratch, a 29.2x latency cost must be paid.

## 3 Design

Spool is a training-free inference engine that efficiently maintains a bounded video context window for VLMs. Spool centers around using internal state of previously processed processed frames. In particular, Spool has two complementary mechanisms: (1) **recurrent state reconstruction**, which caches transformations of previously processed video blocks to maintain accurate recurrent state, and (2) **attention cache reclamation**, which minimizes data movement for expiring KV entries.

We first describe Spool’s execution model (§3.1), followed by recurrent state reconstruction (§3.1), its efficient implementation (§3.3), and attention cache reclamation (§3.4).

### 3.1 Streaming Execution Model

**Active Window.** Spool represents the active video window as a block range [_a, b_). When admitting a new block that would exceed either budget, the engine solely advances _a_ to evict the oldest blocks. Eviction always occurs at whole-block boundaries, even though individual blocks can contain different numbers of frames and tokens. Once a video is at the set context length budget, all future frames will mantain the same length through eviction.

**Session State.** The engine prefills the fixed system prompt once and saves its recurrent state as an anchor for subsequent reconstruction. The engine then maintains three types of model state: (1) recurrent states, (2) cached recurrent transformations, and (3) attention KV pages. The engine additionally tracks metadata including token identities, block boundaries, and positions to keep the internal data consistent with the main active window.

**Video Block Updates.** When a new video block arrives, the engine first determines which existing blocks must expire. If eviction is necessary, it removes the expired blocks’ KV entries and reconstructs the recurrent state of the retained window using the stored block transitions, as described in §3.2 and §3.4. The engine then prefills the incoming block, records its recurrent transition, and updates the segment tree. If no eviction is required, prefill continues directly from the live state. In either case, the engine updates the context window without reprocessing the retained video tokens, leaving it ready for the next block or question.

### 3.2 Maintaining Windowed Recurrent State

As established in §3.1, failing to remove expired blocks from the recurrent state degrades model accuracy, while reprocessing all retained tokens to rebuild it is prohibitively expensive. Spool solves this problem by caching each video block’s state transformation. As we show below, recurrent layers such as Gated Delta Net (GDN) and State Space Model update their state with an affine map. Each block’s effect is a transition _Fi_(_S_) = _SAi_ + _Bi_ that applies to any incoming state. Spool rebuilds this state by replaying cached blocks’ transitions, without processing any tokens again (_Ai_ or _Bi_).

The rest of this section explains why the recurrent updates follow this form, describes how Spool records and applies these transitions, and discusses the limitations of the approach.

**Recurrent updates are affine.** Consider one head of a recurrent layer, with state _S_ ∈ R<sup>_dv×dk_</sup>. Here we use GDN as the running example, but the same procedure applies independently to multiple recurrent layers and heads. We will first consider the update step for one token _t_ which then expands to one video block _i_.

At token _t_, the layer uses its input _xt_ to compute four quantities: a normalized key _kt_ ∈ R<sup>_dk_</sup>, a value _vt_ ∈ R<sup>_dv_</sup>, a decay gate _αt_, and a write gate _βt_. The update first decays the memory by _αt_. It then erases the entry at _kt_ and writes _vt_ in its place, with strength _βt_:

$$S_t = \alpha_t S_{t-1} + \beta_t \left(v_t - \alpha_t S_{t-1} k_t\right) k_t^T = S_{t-1} A_t + B_t$$

$$A_t = \alpha_t \left(I - \beta_t k_t k_t^T\right) \qquad B_t = \beta_t v_t k_t^T \tag{2}$$

Importantly, the update of _St_ is affine because _kt_, _vt_, _αt_, and _βt_ are computed only from _xt_ and the state _St−1_ is not an input to any of them, with _At_ and _Bt_ depending solely on token _t_.

Now, considering multiple tokens, this form remains preserved, because the composition of two affine maps gives another affine map. Substituting the update for token _t_ into the update for token _t_ + 1 shows this directly:

$$S_{t+1} = \left(S_{t-1} A_t + B_t\right) A_{t+1} + B_{t+1}$$

$$= S_{t-1} \left(A_t A_{t+1}\right) + \left(B_t A_{t+1} + B_{t+1}\right) \tag{3}$$

The result is again a matrix product plus an offset: the matrices multiply together, and the earlier write _Bt_ is carried forward through the next token’s matrix. Repeating this substitution across every token of video block _i_ collapses the block into a single transition:

$$F_i(S) = S A_i + B_i, \qquad A_i \in \mathbb{R}^{d_k \times d_k}, \ B_i \in \mathbb{R}^{d_v \times d_k} \tag{4}$$

Here, _Ai_ is the ordered product of the block’s token matrices, and _Bi_ accumulates the block’s writes. Because neither depends on the state entering the block, Spool can record _Ai_ and _Bi_ once and later apply it to a different incoming state. Other recurrent layers like SSM share this structure, with a scalar or diagonal decay in place of _At_, so the same construction carries over.

**Recording and applying block transitions.** The derivation above guarantees that every block has a transition (_A, B_); the remaining question is how does Spool obtain and use these transitions? As a reminder, Spool maintains a working context window of blocks [_a, b_). As each video block (i.e. _b_) enters the window, Spool caches its transition as a by-product of normal prefill (Figure 4, top). It builds _Ai_ from intermediates that the recurrent kernel already computes (§4). Spool recovers _Bi_ from the states on either side of the block (i.e., by Eq. (4), _Bi_ = _S_ out _− S_ in _Ai_).

During normal streaming, the VLM will compute the default transition matrices, while Spool will cache each block’s transition. The VLLM will continue to use the block’s default output state _S_ out as the live state to prefill the next block.

When a given block expires, Spool will use the stored transitions to reconstruct the state without the expired block. It starts from the anchor state _S_ p, saved after the prefill of the fixed prefix or prompt, and will recompute the expected state using the transitions stored.

As an example, suppose the window holds blocks [_a, b_), so Spool has cached the transitions _Fa, . . . , Fb−1_. When block _b_ arrives, and the window is full, the oldest block _a_ must expire. Spool discards (_Aa, Ba_) and rebuilds the recurrent state of the remaining blocks [_a_ + 1, _b_) by applying their transitions, in chronological order, to a precomputed anchor _S_ p:

$$S \leftarrow S A_j + B_j \qquad \text{for } j = a+1, \ldots, b-1 \tag{5}$$

The final value of _S_ is the reconstructed state $\hat{S}_{a+1,b}$. Block _a_ simply drops out: (_Aa, Ba_) is never applied, and none of the retained blocks’ tokens pass through the backbone again.

**Limitations of this approach** Within each recurrent layer, transition caching and replay are lossless with respect to the recorded state updates. As the inputs to the GDN (the keys, values, and gates in Eq. 2) are held fixed, each cached pair (_Ai, Bi_) exactly represents the updates in block _i_ to any layer’s recurrent state. Replaying the retained transitions from the layer’s prefix anchor _S_ p therefore yields the same state as executing those recorded updates as the default process.

However, this layerwise exactness does not imply equivalence to rerunning the full network. In a multilayer network, the input features to a given recurrent layer are produced by preceding layers and may already reflect blocks that have since expired. Consequently, the recorded coefficients _Ai_ and _Bi_ can depend on the history present when block _i_ was originally processed. Omitting expired transitions therefore removes their direct contributions to a given layer, but does not eliminate their influence already encoded in the retained transitions. As we show in §5 and Appendix C, relative to full-network recomputation, Spool introduces only a small, bounded approximation error that does not accumulate as the window advances.

**Residual summary representation.** To limit the memory overhead of caching block transition matrices, Spool uses bfloat16 by default. However, _A_ is often close to the identity matrix (see Eq. 2), so directly storing it in low precision can round away small changes to its diagonal entries. To mitigate this, Spool instead stores the residual _D_ = _A − I_, explicitly separating the identity component from the small deviations, better preserved in low precision, with the original state transition evaluated as _S_ + _SD_ + _B_.

### 3.3 Maintaining Recurrent State Efficiently

To avoid sequentially applying the transitions for the entire context window each time a block expires, Spool caches combined transformations of consecutive video blocks in a segment tree (Fig. 4). By exploiting the associative property of affine transformations, this reduces recurrent state reconstruction from _O_(_W_) sequential block applications to _O_(log _W_), where _W_ is the window length in blocks.

As we show below, a sequence of block transformations follows the same affine representation as a single transformation. This allows any block-aligned interval to be hierarchically decomposed into tree nodes whose summaries are applied in chronological order.

**Composition of affine summaries.** We first show that consecutive block transformations can be represented by a single affine transformation. For a block interval [_a, b_), let its combined transformation be _Fa,b_(_S_) = _SAa,b_ + _Ba,b_.

For any split point _a_ ≤ _k_ ≤ _b_, applying the transformations of [_a, k_) and [_k, b_) consecutively gives

$$F_{a,b}(S) = F_{k,b}\left(F_{a,k}(S)\right),$$

$$A_{a,b} = A_{a,k} A_{k,b}, \qquad B_{a,b} = B_{a,k} A_{k,b} + B_{k,b}. \tag{6}$$

_Figure 4._ **Efficient recurrent-state reconstruction with cached transformations.** Spool caches each block’s affine state transformation and then replays them without the effect of a given block. A segment tree composes consecutive transformations, enabling reconstruction of the active window in _O_(log _W_) operations. In this example, frames 5–8 occupy cyclic slots 1–3 and 0, with frame 8 wrapping around to slot 0. Spool first applies _F_5, then the combined transformation _F_6_,_7, and finally _F_8 to the prefix state _Sp_. This recovers the window state using only three cached transformations, without reprocessing video tokens or updating the tree during reconstruction.

Thus, composing consecutive affine transformations produces another affine transformation of the same form (Eq. 3). Since function composition is associative, these summaries can be merged hierarchically without changing the represented transformation, provided their chronological order is preserved. Formally, affine summaries form a non-commutative monoid under Equation (6), with identity (_I,_ 0).

Additionally, the residual summary representation introduced above still preserves this associative property. Substituting _A_ = _I_ + _D_ into Equation (6) gives the composition of two consecutive residual summaries:

$$D_{a,b} = D_{a,k} + D_{k,b} + D_{a,k} D_{k,b},$$

$$B_{a,b} = B_{a,k} + B_{a,k} D_{k,b} + B_{k,b}. \tag{7}$$

This allows the segment tree to compose residual summaries directly without changing the underlying interval operations, with proofs provided in Appendix A.

**Segment-tree structure.** We exploit this associative property using a segment tree, where each leaf stores the transformation _Fi_ of a video block, and each internal node stores the composition of its two children. Specifically, a node representing [_a, b_) stores _Fa,b_, obtained by composing _Fa,k_ and _Fk,b_ from its left and right children (Fig. 4).

**Insertion and tree updates.** Spool assigns a given block to _W_ cyclically reused leaf slots. Each computed block’s recorded transformation is stored in the next available leaf slot. It then updates all ancestors of that leaf, composing their children’s summaries bottom-up while maintaining order. Each insertion therefore requires _O_(log _W_) summary compositions. If a video block spans multiple prefill batches, its summaries are composed into a single leaf summary.

**Eviction and state reconstruction.** When eviction is required, the engine first advances the window boundary past all expired blocks and reconstructs the recurrent state from the remaining blocks (often 1 or 2 operations). Since the leaf slots are reused cyclically, the blocks may wrap around the circular layout, occupying at most two contiguous ranges of leaf slots. Expired blocks are excluded from the reconstruction process, and their leaf slots can be overwritten by subsequent insertions.

Fig. 4 illustrates this process with frames 5–8 stored across four cyclic slots. Because the slots are reused cyclically, frame 8 occupies slot 0, while frames 5–7 occupy slots 1–3. To reconstruct the state, the engine processes the slots in chronological order: first frame 5 (slot 1), then the combined summary for frames 6–7 (slots 2–3), and finally frame 8 (slot 0). Each cached transformation updates the state using _S ← SA_ + _B_. Thus, the engine reconstructs the state using just three cached transformations, without reprocessing the frames, updating the tree, or constructing a new summary for the entire window.

**Computational and memory cost.** To mantain the segment tree, Spool requires updating the tree on each append, while the full state reconstruction occurs only upon eviction.

For each recurrent layer and value head, combining two cached transformations requires _O_(_d_<sup>3</sup> _k_ + _dv d_<sup>2</sup> _k_) operations. Since inserting a new block updates _O_(log _W_) ancestor nodes in the segment tree, each insertion costs _O_((_d_<sup>3</sup> _k_ + _dv d_<sup>2</sup> _k_) log _W_). When a block expires, Spool reconstructs the recurrent state by applying the _O_(log _W_) cached transformations covering the retained window to the prefix state, at a total cost of _O_(_dv d_<sup>2</sup> _k_ log _W_).

The segment tree uses additional memory to store cached transformations at each node. For _Lg_ recurrent layers with _Hv_ value heads each, every node stores a transformation (_A, B_) per head, where _A ∈_ R<sup>_dk×dk_</sup> and _B ∈_ R<sup>_dv×dk_</sup>. Assuming uniform head dimensions and _s_ bytes per scalar, a tree padded to _P_ = 2<sup>⌈log2 _W_⌉</sup> leaves requires the following memory in bytes:

$$M_{\text{tree}} = 2 P L_g H_v \left(d_k^2 + d_v d_k\right) s. \tag{8}$$

### 3.4 Maintaining Windowed Attention State

In addition to maintaining the recurrent state, Spool must efficiently update the attention key-value (KV) cache as video blocks expire. Unlike recurrent layers, attention layers store individual token entries in fixed-size memory pages. However, video blocks contain varying numbers of tokens, so expiring a block often leaves partially occupied KV pages that waste GPU memory or require a compaction step that introduces additional latency. A second challenge is that attention assigns each new token a position index, which continues to increase as new video blocks arrive, even after older tokens expire. Over a long-running stream, these indices eventually exceed the model’s precomputed rotary position embedding (RoPE) table, which supports only a fixed range of positions.

Spool addresses these challenges with two mechanisms: (1) **KV tail filling**, which reclaims memory by moving surviving KV entries from the end of the cache into slots left by expired tokens, avoiding copies of the entire retained context; and (2) **RoPE rebasing**, which periodically shifts token positions and rotates cached keys to preserve attention outputs without recomputing retained tokens.

### 3.4.1 KV tail filling

To reclaim expired KV slots without shifting existing tokens, Spool uses tail filling to keep the cache dense. Importantly, existing KV entries do not have to maintain their original order because each key encodes its position. Therefore, assuming the keys and values are moved together, reordering the KV pairs therefore preserves the attention output in exact arithmetic. Spool exploits this property to fill expired slots with surviving KV pairs from the cache tail.

**Filling Expired Slots.** To identify expired tokens after previous relocations, Spool maintains a mapping between tokens and their current KV slots. Suppose the cache contains _n_ tokens (including a fixed prefix) and the window advancement expires _e_ video tokens. The engine keeps the prefix unchanged and compacts the remaining KV entries into the first _n − e_ slots. For each expired slot in this range, it moves a surviving KV pair from the tail into the hole and updates the mapping (Fig. 5, top). Expired entries already in the tail require no movement.

**Copy Cost.** Tail filling copies only the surviving KV pairs needed to fill expired slots. Let _m_ be the number of relocated tokens and _b_ KV the total KV payload per token across attention layers. Each relocation reads and writes one KV pair, giving a total copy cost of 2 _mb_ KV bytes. Since each relocation fills one expired slot, _m ≤ e_. Thus, the copy cost depends on the number of expired tokens rather than the length of the retained window.

**Page Reclamation.** After filling the expired slots, the engine reduces the sequence length to _n − e_ and releases pages entirely beyond this. Any partially filled final page remains allocated for subsequent tokens. The resulting cache is dense and can be used by existing prefill and decode kernels, without modifying the attention kernels.

### 3.4.2 RoPE rebasing

To prevent token positions from exceeding the precomputed RoPE table, Spool periodically shifts the position coordinates of the context window. Although eviction limits the number of cached tokens, the position offset continues to increase as new video blocks arrive. Spool addresses this by subtracting a common offset from token positions and adjusting the cached keys, without reprocessing retained tokens (Fig. 5, bottom).

**Preserving Attention Scores.** RoPE encodes token positions by rotating query and key vectors. Consider a query $q_{i}$ at position $p_{i}$ and a key $k_{j}$ at position $p_{j}$, before applying RoPE. Let $\mathcal{R}(p)$ denote the rotation corresponding to position $p$. RoPE produces the rotated vectors $\widetilde{q}_{i}$ and $\widetilde{k}_{j}$, whose attention score is

$$\tilde{q}_i = R(p_i) q_i \qquad \tilde{k}_j = R(p_j) k_j$$

$$\tilde{q}_i^T \tilde{k}_j = q_i^T R(p_j - p_i) k_j. \tag{9}$$

The final equality follows from the property _R_(_u_)<sup>T</sup> _R_(_v_) = _R_(_v − u_). Importantly, the attention score depends on the relative positions of the query and key, rather than their absolute positions. Therefore, subtracting the same offset ∆ from both positions preserves their attention score.

However, changing the position coordinates alone is insufficient because cached keys have already been rotated using their original positions. To account for the shift, Spool applies an additional rotation _R_(−∆) to each cached key. Since RoPE rotations compose additively, this produces the same key as applying RoPE at the shifted position:

$$p'_j = p_j - \Delta \qquad \tilde{k}'_j = R(-\Delta) \tilde{k}_j = R(p_j - \Delta) k_j. \tag{10}$$

Thus, Spool can update the position encoded in each cached key without recomputing its original representation.

_Figure 5._ **KV tail filling and RoPE rebasing.** Top: surviving tokens 11 and 12 fill holes in slots 1 and 2, releasing the final page; P denotes the fixed prefix. Bottom: filling changes storage slots while preserving position coordinates. A separate rebase shifts all cached positions by a common offset (_−_ 100 here) and rotates cached keys consistently.

New queries use the shifted position $p^{\prime}_{i}=p_{i}-\Delta$, producing $\widetilde{q}^{\prime}_{i}=\mathcal{R}(p_{i}-\Delta)q_{i}$. Because both queries and keys use the same shifted coordinate system, the common offset cancels when computing their attention score:

$$\left(\tilde{q}'_i\right)^T \tilde{k}'_j = q_i^T R\left((p_j - \Delta) - (p_i - \Delta)\right) k_j = q_i^T R(p_j - p_i) k_j = \tilde{q}_i^T \tilde{k}_j. \tag{11}$$

Thus, rebasing preserves attention scores and, with the cached values and attention mask unchanged, also preserves attention outputs in exact arithmetic.

**Rebasing Cached Keys.** Before an incoming block or query would exceed the RoPE table, Spool subtracts ∆ from the stored position coordinates and the next position offset. It then applies _R_(−∆) to all cached keys, including the fixed prefix. For multi-axis RoPE, Spool applies the same shift to the time, height, and width coordinates, with the corresponding rotations applied independently to each rotary subspace. This allows the engine to continue processing new tokens without extending the RoPE table or reprocessing the retained context.

## 4 Implementation

We implement Spool in Python with PyTorch, Triton, and Flash Linear Attention, targeting hybrid VLMs. The runtime loads pretrained checkpoints and uses their Hugging Face processors for frame preparation and prompt construction.

**Recurrent kernels.** We extend Flash Linear Attention’s chunked GDN prefill path to record block summaries from its existing intermediates. Custom Triton kernels construct residual summaries, merge tree nodes, and apply summaries to recurrent states. Merges and reconstruction batch independent layers and heads. Following the vLLM precision defaults, summaries use BF16 storage by default, while the prefix anchor and live recurrent state remain in FP32. State-transition products split the FP32 state into high and low BF16 components and accumulate both products in FP32.

**Attention cache.** The cache stores BF16 keys and values in 256-token pages, using PyTorch’s paged variable-length attention for prefill and Triton kernels for decoding. For tail filling, the host translates the relocation plan through the page table into physical source and destination slots. A single Triton grid copies the selected entries across all attention layers and both keys and values. A separate kernel rebases cached keys using FP32 arithmetic before storing them in BF16.

## 5 Evaluation

### 5.1 Experimental Setup

**Models.** We evaluate Spool on six hybrid VLMs to assess scalability across model sizes and applicability across recurrent architectures.

_Gated Delta Net (GDN)._ We use the Qwen3.5 (Qwen Team, 2026) and Qwen3.6 families, whose hybrid backbones combine GDN with attention layers. We evaluate three dense variants (0.8B, 9B, and 27B) and two mixture-of-experts (MoE) variants (Qwen3.6-35B-A3B and Qwen3.5-122B-A10B) to examine how Spool’s latency benefits and memory overhead vary across model sizes and configurations.

_State Space Model (SSM)._ We use Nemotron-Nano-12B-v2-VL (NVIDIA, 2025), whose hybrid backbone combines attention with Mamba-2 (Dao & Gu, 2024) state-space layers. This model allows us to assess whether Spool’s approach to context window maintenance extends beyond GDN-based architectures.

**Benchmarks.** We evaluate Spool on four complementary benchmarks covering general video understanding, long-context reasoning, rapidly changing scenes, and spatial memory relevant to embodied applications. For online evaluation (§5.2), we use the first five hours of each benchmark. For offline evaluation (§5.3), we use the full benchmarks, except for the 35B and 122B models, which use the first five hours due to limited GPU availability.

- (1) _StreamingBench_ (Lin et al., 2024) evaluates streaming video understanding through multiple-choice questions. We use it to establish whether Spool preserves the backbone model’s video understanding accuracy.
- (2) _PhoStream_ (Lu et al., 2026) extends the evaluation to open-ended question answering over long video streams in mobile scenarios. It assesses whether Spool preserves the contextual information needed for temporal reasoning and free-form answer generation.
- (3) _FastBench_ (Hu et al., 2026) focuses on rapidly changing scenes with brief events that require dense temporal sampling. We use it to evaluate Spool’s latency and answer quality when capturing fine-grained temporal evidence requires frequent frame updates.
- (4) _Beyond3D_ (Ma et al., 2026) evaluates spatiotemporal reasoning in egocentric videos, with questions about objects that have been moved and subsequently left the field of view. It tests whether Spool preserves the evolving spatial context needed for embodied applications such as robotic assistance.

**Baselines.** For each model and benchmark, we compare Spool against two inference paths provided by vLLM-Omni (vLLM-Omni Contributors, 2025), an open-source inference engine for multimodal workloads.

- (1) _vLLM-Omni_: The native per-query inference path, which prefills the video context when a query arrives.
- (2) _vLLM-Omni + Incremental Prefill_ (vLLM-Omni Contributors, 2025): The streaming inference path, which prefills incoming frames ahead of queries and reuses the resulting prefix cache at query time.

**Metrics.** We evaluate Spool in terms of inference efficiency and answer quality. For efficiency, we report time-to-first-token (TTFT), measured from query arrival to the first output token. For answer quality, we report results in both online and offline settings for each model–benchmark pair, using accuracy for multiple-choice tasks and benchmark-specific quality scores for open-ended tasks.

**Hardware.** In the online experiments, we use the smallest GPU available to us for each model. This is an A100 40 GB for Qwen3.5-9B and Nemotron-VL Nano-12B, a GH200 for Qwen3.5-27B, a B200 for Qwen3.6-35B-A3B, and a B300 for Qwen3.5-122B-A10B. The memory ablation (Table 4) runs each model on one A100 40 GB GPU.

### 5.2 Online Serving

In the online setting, benchmark videos stream in real time. A client sends frames at wall-clock speed, with questions arriving at scheduled timestamps while frames continue to buffer. This tests a method’s accuracy and responsiveness under live compute and demand constraints. The server processes one question at a time following the given question time in the benchmark. If the system is currently busy, new questions are dropped rather than queued, penalizing slow methods with lost questions. Incoming frames, however, are never dropped and are buffered.

**Takeaways.** Spool sharply shortens the latency tail (Table 1): it lowers p95 TTFT in all 20 tests by a geometric mean of 6.6× over the faster baseline (up to 35.7×) and 33.8× over vLLM-Omni, keeping p95 under 1 s in 16 of 20 tests versus 3 for incremental prefill. Because slow answers drop questions, this also raises accuracy (Table 2): Spool averages 52.8% versus 50.3% for incremental prefill, gaining up to 18.4 points on Beyond3D. Appendix D reports p50 TTFT (Table 5) and full TTFT CDFs (Figure 10).

| Benchmark | Method | Qwen3.5 9B | Nemotron-VL Nano-12B | Qwen3.5 27B | Qwen3.6 35B-A3B | Qwen3.5 122B-A10B |
|---|---|---|---|---|---|---|
| PhoStream | vLLM-Omni | 31.53 | 5.52 | 12.11 | 8.13 | 5.57 |
| PhoStream | vLLM-Incremental | 12.22 | 2.23 | 5.79 | 2.44 | 2.02 |
| PhoStream | Spool (Ours) | 0.34 (×35.7) | 0.17 (×13.0) | 0.29 (×20.0) | 0.91 (×2.7) | 1.31 (×1.5) |
| StreamingBench | vLLM-Omni | 31.59 | 5.55 | 9.64 | 11.74 | 8.02 |
| StreamingBench | vLLM-Incremental | 11.70 | 2.24 | 4.51 | 1.84 | 1.99 |
| StreamingBench | Spool (Ours) | 0.35 (×33.8) | 0.17 (×13.3) | 0.28 (×16.2) | 0.25 (×7.4) | 0.33 (×6.0) |
| FastBench | vLLM-Omni | 4.00 | 6.00 | 5.23 | 0.88 | 1.04 |
| FastBench | vLLM-Incremental | 0.90 | 4.03 | 2.71 | 0.31 | 0.45 |
| FastBench | Spool (Ours) | 0.13 (×6.8) | 0.14 (×28.2) | 0.23 (×11.9) | 0.15 (×2.1) | 0.21 (×2.1) |
| BEYOND3D | vLLM-Omni | 60.55 | 191.42 | 298.61 | 287.89 | 258.73 |
| BEYOND3D | vLLM-Incremental | 2.33 | 6.96 | 6.17 | 8.03 | 9.09 |
| BEYOND3D | Spool (Ours) | 0.81 (×2.9) | 0.97 (×7.2) | 1.82 (×3.4) | 3.49 (×2.3) | 6.60 (×1.4) |

_Table 1._ **Online p95 TTFT (s,** _↓_ **).** Spool can maintain real-time performance as live video streams in, achieving the lowest tail latency in all 20 model–benchmark tests: a geometric-mean speedup of 6.6× over the faster baseline and 33.8× over vLLM-Omni. Gains are largest on smaller models (0.34 s vs. 12.22 s on PhoStream with Qwen3.5-9B, 35.7×) and remain clear at the largest scale (0.33 s vs. 1.99 s on StreamingBench with Qwen3.5-122B-A10B). (Parentheses are speedup over the faster baseline.)

| Benchmark | Method | Qwen3.5 9B | Nemotron-VL Nano-12B | Qwen3.5 27B | Qwen3.6 35B-A3B | Qwen3.5 122B-A10B |
|---|---|---|---|---|---|---|
| PhoStream | vLLM-Omni | 54.06 | 55.72 | 67.16 | 67.66 | 70.15 |
| PhoStream | vLLM-Incremental | 61.25 | 57.71 | 71.64 | 69.65 | 71.14 |
| PhoStream | Spool (Ours) | 64.27 (+3.0%) | 56.22 (−1.5%) | 69.15 (−2.5%) | 69.15 (−0.5%) | 71.14 (+0.0%) |
| StreamingBench | vLLM-Omni | 78.79 | 72.50 | 80.63 | 80.00 | 85.63 |
| StreamingBench | vLLM-Incremental | 84.24 | 77.50 | 86.88 | 83.75 | 88.13 |
| StreamingBench | Spool (Ours) | 84.24 (+0.0%) | 75.00 (−2.5%) | 86.88 (+0.0%) | 82.50 (−1.3%) | 86.88 (−1.3%) |
| FastBench | vLLM-Omni | 32.35 | 30.39 | 40.20 | 34.31 | 37.91 |
| FastBench | vLLM-Incremental | 31.05 | 29.41 | 39.22 | 35.95 | 35.95 |
| FastBench | Spool (Ours) | 35.95 (+3.6%) | 30.72 (+0.3%) | 41.83 (+1.6%) | 35.29 (−0.7%) | 37.58 (−0.3%) |
| BEYOND3D | vLLM-Omni | 6.78 | 3.44 | 4.21 | 2.54 | 2.64 |
| BEYOND3D | vLLM-Incremental | 22.93 | 11.94 | 24.74 | 12.40 | 10.08 |
| BEYOND3D | Spool (Ours) | 31.41 (+8.5%) | 30.32 (+18.4%) | 35.14 (+10.4%) | 19.04 (+6.6%) | 13.71 (+3.6%) |

_Table 2._ **Online accuracy (%,** _↑_ **).** By answering on time, Spool drops fewer questions under live load and answers more correctly than both baselines where they fall behind. On BEYOND3D, it improves over the more accurate baseline by 3.6–18.4 points (mean 9.5), such as 30.32% vs. 11.94% with Nemotron-VL Nano-12B. On the other benchmarks, it stays within _−_ 2.5 to +3.6 points. Averaged over all tests, Spool reaches 52.8%, compared with 50.3% for vLLM-Incremental and 45.4% for vLLM-Omni. Questions dropped while the server is busy count as incorrect. (Parentheses are percentage points change over the more accurate baseline.)

### 5.3 Offline Answer Quality

In the offline setting, the client sends all frames up to a question’s timestamp as fast as the server can ingest them, then pauses for the server’s answer before continuing. The server applies the same bounded frame window as in the online setting. This removes wall-clock constraints to isolate answer quality from streaming speed, ensuring accuracy differences stem solely from how each policy represents the video.

**Takeaways.** Without timing pressure, Spool matches baseline answer quality (Table 3): it stays within _−_ 1.6 to +1.8 points of the more accurate baseline in each of the 24 tests and has the highest mean accuracy, 54.4% versus 54.1% and 53.7%. Its small offline Beyond3D differences, against large online gains, indicate that the online advantage comes from answering on time.

| Benchmark | Method | Qwen3.5 0.8B | Qwen3.5 9B | Nemotron-VL Nano-12B | Qwen3.5 27B | Qwen3.6 35B-A3B | Qwen3.5 122B-A10B |
|---|---|---|---|---|---|---|---|
| PhoStream | vLLM-Omni | 41.59 | 60.87 | 50.66 | 69.00 | 69.65 | 72.14 |
| PhoStream | vLLM-Incremental | 41.59 | 62.57 | 51.61 | 68.05 | 69.65 | 71.14 |
| PhoStream | Spool (Ours) | 41.97 (+0.4%) | 63.33 (+0.8%) | 51.04 (−0.6%) | 69.94 (+0.9%) | 68.66 (−1.0%) | 71.14 (−1.0%) |
| StreamingBench | vLLM-Omni | 72.32 | 83.64 | 81.41 | 86.06 | 80.63 | 86.88 |
| StreamingBench | vLLM-Incremental | 73.13 | 85.66 | 83.43 | 88.08 | 83.13 | 88.13 |
| StreamingBench | Spool (Ours) | 72.12 (−1.0%) | 85.25 (−0.4%) | 81.82 (−1.6%) | 88.08 (+0.0%) | 82.50 (−0.6%) | 86.88 (−1.3%) |
| FastBench | vLLM-Omni | 25.49 | 33.99 | 30.72 | 39.87 | 36.27 | 41.18 |
| FastBench | vLLM-Incremental | 27.78 | 35.62 | 30.39 | 40.52 | 36.60 | 42.16 |
| FastBench | Spool (Ours) | 27.78 (+0.0%) | 35.62 (+0.0%) | 31.37 (+0.7%) | 41.83 (+1.3%) | 35.95 (−0.7%) | 42.16 (+0.0%) |
| BEYOND3D | vLLM-Omni | 28.76 | 37.90 | 34.58 | 49.14 | 37.97 | 37.77 |
| BEYOND3D | vLLM-Incremental | 25.56 | 38.18 | 34.19 | 49.23 | 36.47 | 36.45 |
| BEYOND3D | Spool (Ours) | 30.58 (+1.8%) | 37.47 (−0.7%) | 34.77 (+0.2%) | 48.04 (−1.2%) | 37.26 (−0.7%) | 38.82 (+1.0%) |

_Table 3._ **Offline accuracy (%,** _↑_ **).** Spool’s windowed state maintenance preserves the backbone’s answer quality: without timing pressure, it stays within _−_ 1.6 to +1.8 points of the more accurate baseline in each of the 24 tests and has the highest mean accuracy, 54.4% vs. 54.1% for vLLM-Incremental and 53.7% for vLLM-Omni. Combined with the large online gains (Table 2), this shows that Spool’s online advantage comes from answering on time, not from changing what the model sees. (Parentheses are percentage points change over the more accurate baseline.)

_Figure 6._ Component ablation: latency per ingested frame (ms, _↓_ ) as caching components are added, from a naive cache to the segment tree cache and KV filling.

### 5.4 Component Ablations

We expect the segment tree to reduce recurrent-state reconstruction work at the cost of extra cached summaries (§3.3), and KV filling to reduce attention-cache reclamation work (§3.4). We compare naive caching, the segment tree cache, and the segment tree with KV filling on Qwen3.5-0.8B, Qwen3.5-9B, and Nemotron-VL Nano-12B, using the same settings as the PhoStream evaluation with Qwen3.5. Figure 6 reports latency per ingested frame; Table 4 reports peak allocated GPU memory during ingestion and question answering, including a no-caching reference.

**Frame ingestion.** Adding the segment tree lowers latency by 4.7–14.8% relative to naive caching, with the largest reduction on Nano-12B, from 93.1 to 79.3 ms per frame. KV filling, added with the segment tree already enabled, lowers it by a further 2.9–5.6%, for a total reduction of 7.4–17.4%.

**Memory cost.** Table 4 shows that compared to naive caching the segment tree adds 2.25–4.37 GiB of peak allocation. Adding KV filling reduces peak allocation by 0.38–1.77 GiB relative to the segment tree alone. Overall, the net overhead remains modest: peak allocation increases by 9.2% on average across the three models relative to naive caching.

| Configuration | Qwen3.5 0.8B | Qwen3.5 9B | Nemotron-VL Nano-12B |
|---|---|---|---|
| No Spool | 5.53 | 27.33 | 27.06 |
| + Naive cache | 8.52 | 30.93 | 31.06 |
| + Segment tree | 10.77 | 33.93 | 35.43 |
| + KV Filling | 9.43 | 32.16 | 35.05 |

_Table 4._ **Peak GPU memory (GiB,** _↓_ **).** Each of Spool’s components has a modest memory cost: the segment tree trades 2.3– 4.4 GiB for 4.7–14.8% lower per-frame latency (Figure 6), and KV filling recovers 0.38–1.77 GiB of it while lowering latency further. Overall, the full system uses 9.2% more memory on average than the naive cache.

_Figure 7._ **Effect of state reconstruction on output fidelity. (a)** Output KL divergence from vLLM-Omni remains near 0.04 through 1024 expired frames with reconstruction, but accumulates without it. **(b)** Accuracy gain (points) from reconstruction on PhoStream’s backward questions, which target earlier video content, grouped by expired frames relative to window size. Both variants perform identically before expiration; reconstruction gains 2.4 points after half a window expires and 3.8–4.7 points beyond two windows.

(a) KL divergence.

### 5.5 Fidelity under Window Expiry

In Figure 7(a), we plot the KL divergence relative to vLLM-Omni. We observe that, without continually updating the GDN state, error continues to accumulate over time. In contrast, with state reconstruction, the KL divergence stays roughly constant at about 0.04 as the window advances, showing that Spool’s approximation error is bounded rather than accumulating over time. We see this constant approximation across a variety of models and benchmarks in Appendix C.

In Figure 7(b), we plot PhoStream’s "backward" questions, which ask about earlier parts of the video. We compare Spool with and without state reconstruction on the same questions. The two give identical answers when no frames have expired, but once old frames start dropping out, Spool’s lead grows to about 4–5 points. This suggests state reconstruction matters most when a question depends on context the window has already discarded. Appendix B shows formally that when expired history hurts the current question, Spool without state reconstruction is strictly less accurate than Spool.

## 6 Related Work

**Reusing model state.** SGLang and Marconi reuse matching prefixes, with Marconi also caching recurrent checkpoints (Zheng et al., 2024; Pan et al., 2024). Tail-Replay approximates matched-prefix state from a short tail of cached attention outputs (Liu et al., 2026), while CacheBlend selectively recomputes tokens to reuse non-prefix KV chunks (Yao et al., 2024). A recurrent checkpoint still incorporates expired blocks when the window’s left boundary advances. Spool instead composes all retained blocks’ cached transformations from the fixed prefix anchor. This preserves the full retained window’s recorded updates without replaying token activations.

**Recurrent composition and window aggregation.** Affine composition underlies efficient Mamba and delta-rule kernels (Gu & Dao, 2023; Dao & Gu, 2024; Yang et al., 2024; 2025). ReplaySSM caches recurrent inputs for decoding and speculative suffix rollback (Liou et al., 2026). HLA-WM also caches affine transformations without training, but recomposes history selected by camera geometry for video generation (Chen et al., 2026). Associative window aggregation is established in stream processing, including Reactive Aggregator’s trees and DABA’s constant-time FIFO operations (Tangwongsan et al., 2015; 2017). Spool instead maintains the recent video window by caching interval compositions in a segment tree as the oldest blocks expire.

**Streaming video inference.** StreamingVLM and InfiniteVL adapt training or attention structure for long inputs (Xu et al., 2026; Tao et al., 2025), while Video DeltaNet targets video generation with hybrid recurrent attention (Xi et al., 2026). Training-free methods compress or retrieve video KV (Zhang et al., 2026a; Di et al., 2025; Chen et al., 2025b); SimpleStream demonstrates competitive recent-frame windows (Shen et al., 2026). KV retention alone leaves recurrent history unchanged. Spool reconstructs recurrent state after expiry on a pretrained hybrid backbone without further training.

**Memory selection and storage.** StreamingLLM, H2O, and SnapKV retain sink, recent, or important KV entries (Xiao et al., 2023; Zhang et al., 2023; Li et al., 2024). DeltaS and GateSight use recurrent-state signals for KV selection (Kwon et al., 2026; Li et al., 2026), while DAMP compresses recurrent states with mixed precision (Zhang et al., 2026b). PagedAttention and OPKV manage allocation and recall (Kwon et al., 2023; Lao et al., 2026). Spool instead reconstructs recurrent state after expiry, excluding expired blocks’ recorded updates from each layer.

## 7 Conclusion

Hybrid VLMs need to expire old frames without replaying retained context. Spool does so without retraining through cached affine transformations, segment tree reconstruction, and KV tail filling. Across five VLMs and four benchmarks, it achieves the lowest p95 TTFT in all 20 model–benchmark tests, with a geometric mean speedup of 6.6×, and an average online accuracy gain of 2.3 percentage points, each against the stronger baseline for that metric.

## Acknowledgements

This work was supported by Quanta Computer, Inc. under the AIR Project and by NSF Award 2616029.

## AI Usage Disclosure

We used ChatGPT and Claude to help polish the manuscript text and assist with scripts used in this work. Our use of these tools was limited to writing and scripting assistance.

## References

- Chen, J., Zeng, Z., Lin, Y., Li, W., Ma, Z., and Shou, M. Z. LiveCC: Learning video LLM with streaming speech transcription at scale. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)_, pp. 29083–29095, 2025a.
- Chen, Y., Zhang, X., Hu, S., Han, X., Liu, Z., and Sun, M. Stuffed mamba: Oversized states lead to the inability to forget. _arXiv preprint arXiv:2410.07145_, 2024.
- Chen, Y., Bai, X., Wang, Z., Bai, C., Dai, Y., Lu, M., and Zhang, S. StreamKV: Streaming Video Question-Answering with Segment-based KV Cache Retrieval and Compression, 2025b. URL https://arxiv.org/abs/2511.07278.
- Chen, Z., Chen, F., Lin, X., Wu, X., He, J., Cai, J., and Zhuang, B. HLA-WM: Hybrid Linear Attention for Long-Horizon Video World Models, 2026. URL https://arxiv.org/abs/2610.05739.
- Dao, T. and Gu, A. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality, 2024. URL https://arxiv.org/abs/2405.21060.
- Dao, T., Fu, D., Ermon, S., Rudra, A., and Ré, C. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. In _Advances in Neural Information Processing Systems_, volume 35, pp. 16344–16359, 2022. doi: 10.52202/068431-1189.
- Di, S., Yu, Z., Zhang, G., Li, H., Zhong, T., Cheng, H., Li, B., He, W., Shu, F., and Jiang, H. Streaming Video Question-Answering with In-context Video KV-Cache Retrieval, 2025. URL https://arxiv.org/abs/2503.00540.
- Gu, A. and Dao, T. Mamba: Linear-Time Sequence Modeling with Selective State Spaces, 2023. URL https://arxiv.org/abs/2312.00752.
- Hu, Y., Shi, W., Bo, Y., Lu, X., Guo, X., Li, S., He, Y., Guan, H., Sun, P., Yang, Y., Li, W., Liu, R., and Li, H. FastBench: Can streaming VLMs perceive high-dynamic real-world streams?, 2026. URL https://arxiv.org/abs/2610.12427.
- Kwon, T., Kim, S., Kim, H., and Kim, M. H. DeltaS: Reading the Gated Linear Attention State for KV Cache Eviction in Streaming Video, 2026. URL https://arxiv.org/abs/2609.27470.
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _SOSP_, 2023.
- Lao, H., Li, X., Xu, R., Chen, L., Zhu, X., and Zhang, J. OPKV: A high-throughput plugin-driven framework for recallable sparsity in paged KV cache systems. In _Proceedings of Machine Learning and Systems_, volume 8, 2026.
- Li, J., Lou, J., and Li, J. GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs, 2026. URL https://arxiv.org/abs/2610.14754.
- Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T., Lewis, P., and Chen, D. SnapKV: LLM Knows What You are Looking for Before Generation, 2024. URL https://arxiv.org/abs/2404.14469.
- Lin, J., Fang, Z., Chen, C., Wan, Z., Luo, F., Li, P., Liu, Y., and Sun, M. StreamingBench: Assessing the Gap for MLLMs to Achieve Streaming Video Understanding, 2024. URL https://arxiv.org/abs/2411.03628.
- Liou, Z.-W., Nover, H., Naik, A., Skliar, A., Shovkun, I., Shahaf, I., and Dao, T. ReplaySSM: Cache SSM Inputs, Not State, 2026. URL https://arxiv.org/abs/2610.13778.
- Liu, Y., Qi, R., Wu, X., Liu, P., and Chen, J. Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs, 2026. URL https://arxiv.org/abs/2608.30310.
- Lu, X., Guan, H., Bo, Y., Chen, J., Guo, X., Li, S., Liu, F., Sun, P., Li, X., Zhang, W., Yang, X., Liu, R., and Li, H. PhoStream: Benchmarking real-world streaming for omnimodal assistants in mobile scenarios, 2026. URL https://arxiv.org/abs/2601.22575.
- Ma, F., Ban, I. A., Homburg, E., Goletto, G., Pautrat, R., Rad, M., Plizzari, C., and Pollefeys, M. Long time no see: Benchmarking VLMs for out-of-sight spatiotemporal reasoning in egocentric videos, 2026. URL https://arxiv.org/abs/2609.34630.
- NVIDIA. NVIDIA Nemotron Nano V2 VL, 2025. URL https://arxiv.org/abs/2511.03929.
- NVIDIA. Nemotron 3.5 Super and Lightning: Open, efficient mixture-of-experts hybrid Mamba-transformer models for agentic AI, 2026. URL https://arxiv.org/abs/2610.38095.
- Pan, R., Wang, Z., Jia, Z., Karakus, C., Zancato, L., Dao, T., Wang, Y., and Netravali, R. Marconi: Prefix Caching for the Era of Hybrid LLMs, 2024. URL https://arxiv.org/abs/2411.19379.
- Qwen Team. Qwen3.5: Towards native multimodal agents. https://qwen.ai/blog?id=qwen3.5, February 2026. Model card and configuration: https://huggingface.co/Qwen/Qwen3.5-9B.
- Shen, Y., Tian, S., Yang, J., and Liu, Z. A Simple Baseline for Streaming Video Understanding, 2026. URL https://arxiv.org/abs/2604.02317.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced Transformer with Rotary Position Embedding, 2021. URL https://arxiv.org/abs/2104.09864.
- Su, Y., Choudhuri, A., Gao, Z., Planche, B., Nguyen, V. N., Zheng, M., Shen, Y., Innanje, A., Chen, T., Elhamifar, E., and Wu, Z. MedGRPO: Multi-Task Reinforcement Learning for Heterogeneous Medical Video Understanding. In _CVPR_, 2026.
- Tangwongsan, K., Hirzel, M., Schneider, S., and Wu, K.-L. General incremental sliding-window aggregation. _Proceedings of the VLDB Endowment_, 8(7):702–713, 2015. doi: 10.14778/2752939.2752940. URL https://doi.org/10.14778/2752939.2752940.
- Tangwongsan, K., Hirzel, M., and Schneider, S. Low-Latency Sliding-Window Aggregation in Worst-Case Constant Time. In _Proceedings of the 11th ACM International Conference on Distributed and Event-based Systems_, pp. 66–77, 2017. doi: 10.1145/3093742.3093925. URL https://doi.org/10.1145/3093742.3093925.
- Tao, H., Liao, B., Chen, S., Yin, H., Zhang, Q., Liu, W., and Wang, X. InfiniteVL: Synergizing Linear and Sparse Attention for Highly-Efficient, Unlimited-Input Vision-Language Models, 2025. URL https://arxiv.org/abs/2512.08829.
- vLLM-Omni Contributors. vLLM-Omni: Easy, fast, and cheap omni-modality model serving. https://github.com/vllm-project/vllm-omni, 2025. Streaming video input API: https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/video_stream_api/.
- Xi, H., Xie, Y., Zhao, H., Zhang, Y., Liu, M., Creavin, T., Keutzer, K., Li, X., Lv, Z., Xu, C., and Feng, H. Video DeltaNet: A Video-Native Hybrid Attention for Livestream Video Generation, 2026. URL https://arxiv.org/abs/2609.20744.
- Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. Efficient Streaming Language Models with Attention Sinks, 2023. URL https://arxiv.org/abs/2309.17453.
- Xu, R., Xiao, G., Chen, Y., He, L., Lu, Y., and Han, S. StreamingVLM: Real-time understanding for infinite video streams. In _International Conference on Learning Representations (ICLR)_, 2026. URL https://arxiv.org/abs/2510.09608.
- Yang, S., Wang, B., Zhang, Y., Shen, Y., and Kim, Y. Parallelizing Linear Transformers with the Delta Rule over Sequence Length, 2024. URL https://arxiv.org/abs/2406.06484.
- Yang, S., Kautz, J., and Hatamizadeh, A. Gated delta networks: Improving Mamba2 with delta rule. In _International Conference on Learning Representations (ICLR)_, 2025. URL https://arxiv.org/abs/2412.06464.
- Yao, J., Li, H., Liu, Y., Ray, S., Cheng, Y., Zhang, Q., Du, K., Lu, S., and Jiang, J. CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion, 2024. URL https://arxiv.org/abs/2405.16444.
- Yew, W. C., Xu, H., Saha, S., Fan, X., Ong, H. H., Wang, D. Y., Sarkar, K., Yang, Z., and Guan, D. Dynamic content moderation in livestreams: Combining supervised classification with MLLM-boosted similarity matching. In _Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)_, 2026. doi: 10.1145/3770854.3783936.
- Zhang, H., Yang, S., Fu, J., Ng, S.-K., and Qiu, X. HERMES: KV Cache as Hierarchical Memory for Efficient Streaming Video Understanding, 2026a. URL https://arxiv.org/abs/2601.14724.
- Zhang, T., Tan, J., Sun, P., Yu, Y., Su, Z., Jiang, Z., Xie, Y., Cai, X., and Zeng, Z. DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization, 2026b. URL https://arxiv.org/abs/2608.27513.
- Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., and Chen, B. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models, 2023. URL https://arxiv.org/abs/2306.14048.
- Zhang, Z., Sun, Z., Zhang, Z., Peng, Z., Zhao, Y., Wang, Z., Luo, Z., Zuo, R., and He, X. “I can see forever!”: Evaluating real-time VideoLLMs for assisting individuals with visual impairments, 2025. URL https://arxiv.org/abs/2505.04488.
- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. SGLang: Efficient Execution of Structured Language Model Programs. In _NeurIPS_, 2024.
- Zhuge, H., Wang, S., Shao, H., Chien, B., and Ghosh, D. Demonstration-based visual anomaly detection in manufacturing factory using vision-language models. In _Annual Conference of the PHM Society_, volume 18, 2026. doi: 10.36001/phmconf.2026.v18i1.4811.

## Appendix

## A Monoid Structure of Recurrent State Summaries

**Theorem A.1** (Monoid of affine summaries). _Affine summaries_ (_A, B_) _form a non-commutative monoid under the merge in Equation_ (6) _, with identity_ (_I,_ 0) _._

_Proof of Theorem A.1._ Fix _dk, dv ≥_ 1 and use exact arithmetic. Let _MA_ = R<sup>_dk×dk_</sup> _×_ R<sup>_dv×dk_</sup> be the space of affine summaries (_A, B_). Denote the merge in Equation (6) by _⋆_. Let _xa,k_ = (_Aa,k, Ba,k_) and _xk,b_ = (_Ak,b, Bk,b_) be arbitrary elements of _MA_, labeled by adjacent half-open block ranges [_a, k_) and [_k, b_) with _a < k < b_. Their chronological merge is

$$x_{a,k} \star x_{k,b} = (A_{a,b}, B_{a,b})$$

$$A_{a,b} = A_{a,k} A_{k,b}$$

$$B_{a,b} = B_{a,k} A_{k,b} + B_{k,b}$$

The product _Aa,kAk,b_ has shape _dk × dk_, and the sum _Ba,kAk,b_ + _Bk,b_ has shape _dv × dk_. Thus _⋆_ is closed on _MA_.

To prove associativity, introduce an arbitrary third summary _xb,c_ = (_Ab,c, Bb,c_) labeled by the next range [_b, c_), with _b < c_. Expanding either parenthesization of _xa,k ⋆xk,b ⋆xb,c_ using distributivity and associativity of matrix multiplication yields the same coordinates:

$$A_{a,c} = A_{a,k} A_{k,b} A_{b,c}$$

$$B_{a,c} = B_{a,k} A_{k,b} A_{b,c} + B_{k,b} A_{b,c} + B_{b,c}$$

Hence _⋆_ is associative. Let _I_ be the _dk × dk_ identity and 0 the _dv × dk_ zero matrix. For any (_A, B_) _∈MA_,

$$(I, 0) \star (A, B) = (IA, 0A + B) = (A, B)$$

$$(A, B) \star (I, 0) = (AI, BI + 0) = (A, B)$$

Therefore (_I,_ 0) is a two-sided identity, and (_MA, ⋆_) is a monoid.

The monoid is not commutative. Choose any nonzero _E ∈_ R<sup>_dv×dk_</sup> and let _x_ = (2 _I,_ 0) and _y_ = (_I, E_). Then

$$x \star y = (2I, E) \neq (2I, 2E) = y \star x$$

**Corollary A.2** (Monoid of residual summaries). _Residual summaries_ (_D, B_) _form a non-commutative monoid under the merge in Equation_ (7) _, with identity_ (0 _,_ 0) _._

_Proof of Corollary A.2._ Let (_MA, ⋆_) be the affine summary monoid of Theorem A.1 and _MD_ = R<sup>_dk×dk_</sup> _×_ R<sup>_dv×dk_</sup> the space of residual summaries (_D, B_). Denote the merge in Equation (7) by _⋄_. The map Φ : _MA →MD_ given by Φ(_A, B_) = (_A − I, B_) is bijective, with inverse Φ<sup>_−_1</sup> (_D, B_) = (_I_ + _D, B_). Take arbitrary affine summaries _xa,k_ = (_Aa,k, Ba,k_) and _xk,b_ = (_Ak,b, Bk,b_) for adjacent ranges [_a, k_) and [_k, b_). Write _Da,k_ = _Aa,k − I_ and _Dk,b_ = _Ak,b − I_. The residual merge is

$$(D_{a,k}, B_{a,k}) \diamond (D_{k,b}, B_{k,b}) = (D_{a,b}, B_{a,b})$$

$$D_{a,b} = D_{a,k} + D_{k,b} + D_{a,k} D_{k,b}$$

$$B_{a,b} = B_{a,k} + B_{a,k} D_{k,b} + B_{k,b}$$

Its coordinates satisfy

$$D_{a,b} = (I + D_{a,k})(I + D_{k,b}) - I = A_{a,k} A_{k,b} - I$$

$$B_{a,b} = B_{a,k}(I + D_{k,b}) + B_{k,b} = B_{a,k} A_{k,b} + B_{k,b}$$

Consequently,

$$\Phi(x_{a,k} \star x_{k,b}) = \Phi(x_{a,k}) \diamond \Phi(x_{k,b})$$

The bijection therefore transports closure and associativity of _⋆_ to _⋄_, and transports the identity to Φ(_I,_ 0) = (0 _,_ 0), where the two zero matrices have shapes _dk ×dk_ and _dv ×dk_. This proves that (_MD, ⋄_) is a monoid and that Φ is an isomorphism. The residual monoid inherits non-commutativity from the affine monoid through this isomorphism.

Finally, for any state _S ∈_ R<sup>_dv×dk_</sup>,

$$SA + B = S + S(A - I) + B$$

Thus Φ preserves the represented state transformation. In either representation, merging the summaries of [_a, k_) and [_k, b_) applies _Fa,k_ first and _Fk,b_ second, as required by chronological composition.

## B Analysis of Spool

In the following analysis, we prove that if the old history has a negative influence on the current question, then Spool without state reconstruction is strictly worse than Spool.

For _ξ_ = (_H, X, q_) with expired history _H_, retained window _X_, and query _q_, let _y_ = _f_(_X, q_) be the target among _K ≥_ 2 candidates and _CT , CF_ the full Spool and Spool without state reconstruction caches before the query.

Write _zξ,j_(_C_) _∈_ R for the full-model candidate score, with argmax prediction and fixed tie-breaking. Set _Dξ_ = _CF − CT_ and _Cξ_(_t_) = _CT_ + _tDξ_, 0 _≤ t ≤_ 1, and define

$$g_{\xi,j}(C) = z_{\xi,y}(C) - z_{\xi,j}(C), \qquad j \neq y,$$

$$h_{\xi,j}(t) = g_{\xi,j}(C_\xi(t)).$$

Assume the scores are _C_<sup>2</sup> near these paths; all bounds below are uniform over an input class _A_.

**Theorem B.1** (Margins and accuracy). _Suppose a > r/_ 2 _≥_ 0 _and, for every ξ ∈A, j̸_ = _y, and t ∈_ [0 _,_ 1] _,_ 

$$h'_{\xi,j}(0) \leq -a, \qquad h''_{\xi,j}(t) \leq r.$$

_Set ∆= a − r/_ 2 _and mF_ (_ξ_) = min _j̸_ = _y gξ,j_ (_CF_ ) _. Then_

$$g_{\xi,j}(C_T) \geq g_{\xi,j}(C_F) + \Delta. \tag{12}$$

_For any distribution supported on A,_

$$\mathrm{Acc}(T) - \mathrm{Acc}(F) \geq \Pr(-\Delta < m_F(\xi) < 0).$$

_Proof._ For _h_ = _hξ,j_, Taylor’s theorem gives

$$h(1) - h(0) \leq h'(0) + r/2 \leq -\Delta.$$

Since min _j̸_ = _y gξ,j_ (_CT_ ) _≥ mF_ + ∆, correctness of Spool without state reconstruction implies correctness of Spool, and only Spool is correct on _−_ ∆ _< mF <_ 0. Take expectations.

**Corollary B.2** (Sampling and perplexity). _For untruncated candidate softmax at temperature τ >_ 0 _, write pA_ = _pA_ ( _y | ξ_ ) _and ℓA_ = _−_ log _pA. Under Theorem B.1, with c_ = _e_<sup>_−_∆</sup> _/τ,_

$$p_T \geq \frac{p_F}{p_F + c(1 - p_F)} > p_F. \tag{13}$$

_If_ 0 _< l ≤ pF ≤ u <_ 1 _, then_

$$p_T - p_F \geq (1 - c) l (1 - u),$$

$$\ell_T - \ell_F \leq \log\left(u + c(1 - u)\right) < 0,$$

$$\frac{\mathrm{PPL}_T}{\mathrm{PPL}_F} \leq u + c(1 - u) < 1,$$

_where_ $\mathrm{PPL}_A = \exp\left[n^{-1} \sum_{i=1}^{n} \ell_A(\xi_i)\right]$ _for n≥1 evalua-_ _tion instances in A. Token perplexity uses the full vocabulary, τ_ = 1 _, and common teacher-forced prefixes._

_Proof._ Equation (12) implies

$$p_T^{-1} - 1 = \sum_{j \neq y} e^{-g_{\xi,j}(C_T)/\tau} \leq c\left(p_F^{-1} - 1\right).$$

Rearranging proves (13). Since _pF_ + _c_ (1 _− pF_ ) _≤_ 1, the probability gap is at least (1 _− c_ ) _pF_ (1 _− pF_ ). Taking logs gives _ℓT − ℓF ≤_ log[ _pF_ + _c_ (1 _− pF_ )]. Apply the probability bounds, then average and exponentiate for perplexity.

**Recurrent layers.** For recurrent updates affine in state at fixed layer inputs, record Spool without state reconstruction’s maps $S_i = S_{i-1} A^F_i + B^F_i$, $i = 1, \ldots, n$. Starting from $S^F_{\mathrm{left}}$ or prefix state $S^P$ gives $S^F$ or $S^{F0}$, respectively. Subtraction yields

$$S^F - S^{F0} = \left(S^F_{\mathrm{left}} - S^P\right) A^F_1 \cdots A^F_n. \tag{14}$$

Form _CF_ 0 by replacing Spool without state reconstruction’s recurrent states with _SF_ 0. Set _D_ 0 = _CF − CF_ 0 and _E_ = _CF_ 0 _− CT_ , so _Dξ_ = _D_ 0 + _E_ . Bounds

$$\nabla g_{\xi,j}(C_T)^\top D_0 \leq -a_0, \qquad \nabla g_{\xi,j}(C_T)^\top E \leq b_0,$$

for every _j̸_ = _y_ give $h'_{\xi,j}(0) \leq -a_0 + b_0$ by linearity. Theorem B.1 applies with _a_ = _a_ 0 _− b_ 0 under the same curvature bound and _a_ 0 _− b_ 0 _> r/_ 2.

## C GDN State Error

We compare Spool with Spool without reconstruction on Beyond3D dataset on Qwen3.5 series. Both methods consume identical encoded visual features and are compared against vLLM for each question.

For method _M_ , we report the mean relative state error

$$\bar{e}_M = \frac{1}{L} \sum_{\ell=1}^{L} \frac{\left\| S^M_{\ell,q} - S^{\mathrm{vLLM}}_{\ell,q} \right\|_F}{\left\| S^{\mathrm{vLLM}}_{\ell,q} \right\|_F}, \tag{15}$$

where _L_ is the number of GDN layers. Figure 8 shows mean relative error in GDN state matrix; horizontal positions are the mean expired-frame counts in each bin.

### C.1 Per-Layer Error in Qwen3.5-9B

Figure 9 reports the relative state error separately for all 24 GDN layers of Qwen3.5-9B under the same evaluation protocol.

_Figure 8._ **Mean GDN state error.** Relative Frobenius error averaged over each model’s GDN layers, comparing Spool with Spool without reconstruction against the vLLM reference. The evaluation uses all 9,000 Beyond3D questions.

_Figure 9._ **Per-layer GDN state error for Qwen3.5-9B.** Relative Frobenius error against the vLLM reference for all 24 GDN layers, averaged over questions within each expired-frame bin. The evaluation uses all 9,000 Beyond3D questions and a 64-frame retained window.

## D Additional Online Latency Results

Table 5 reports online p50 TTFT for the same configurations as Table 1.

| Benchmark | Method | Qwen3.5 9B | Nemotron-VL Nano-12B | Qwen3.5 27B | Qwen3.6 35B-A3B | Qwen3.5 122B-A10B |
|---|---|---|---|---|---|---|
| PhoStream | vLLM-Omni | 27.08 | 5.35 | 12.03 | 6.86 | 4.85 |
| PhoStream | vLLM-Incremental | 1.42 | 0.47 | 0.28 | 0.37 | 0.31 |
| PhoStream | Spool (Ours) | 0.33 (×4.3) | 0.15 (×3.1) | 0.28 (×1.0) | 0.19 (×1.9) | 0.28 (×1.1) |
| StreamingBench | vLLM-Omni | 28.39 | 5.44 | 9.59 | 7.93 | 5.16 |
| StreamingBench | vLLM-Incremental | 0.78 | 0.42 | 0.25 | 0.30 | 0.28 |
| StreamingBench | Spool (Ours) | 0.33 (×2.4) | 0.15 (×2.8) | 0.27 (×0.9) | 0.20 (×1.5) | 0.29 (×1.0) |
| FastBench | vLLM-Omni | 3.36 | 5.46 | 4.90 | 0.60 | 0.75 |
| FastBench | vLLM-Incremental | 0.15 | 2.66 | 0.23 | 0.15 | 0.23 |
| FastBench | Spool (Ours) | 0.12 (×1.3) | 0.14 (×19.6) | 0.20 (×1.1) | 0.12 (×1.3) | 0.19 (×1.2) |
| BEYOND3D | vLLM-Omni | 10.39 | 35.12 | 53.92 | 72.09 | 58.56 |
| BEYOND3D | vLLM-Incremental | 0.87 | 1.87 | 1.17 | 2.07 | 2.64 |
| BEYOND3D | Spool (Ours) | 0.40 (×2.1) | 0.46 (×4.1) | 0.75 (×1.6) | 0.91 (×2.3) | 1.48 (×1.8) |

_Table 5._ **Online p50 TTFT (s,** _↓_ **).** Spool’s latency advantage is concentrated in the tail: vLLM-Incremental answers typical questions quickly but stalls on a minority, which dominates its p95 (Table 1). Spool still has the lowest or tied-lowest p50 in 18 of 20 tests (1.9 _×_ geometric mean over the faster baseline, 32.2 _×_ over vLLM-Omni), with the largest gap on FastBench with Nemotron-VL Nano-12B (0.14 s vs. 2.66 s). vLLM-Incremental is marginally faster on StreamingBench with Qwen3.5-27B and Qwen3.5-122B-A10B, by 0.01– 0.02 s. Parentheses: speedup over the faster baseline.

_Figure 10._ Empirical CDFs of online TTFT. Rows correspond to Qwen3.5-9B, Qwen3.5-122B-A10B, Qwen3.6-35B-A3B, Nemotron-VL Nano-12B, and Qwen3.5-27B. Columns correspond to PhoStream, StreamingBench, FastBench, and BEYOND3D.
