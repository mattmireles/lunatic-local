# StateCake: Compiling Versioned Recurrent State for Branched LLM Inference

> **Paper metadata**
>
> - **Authors:** Feiyang Wu, Zhuohang Bian, Youwei Zhuo
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-09
> - **Identifier:** arXiv:2612.14411v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.14411v1)
> - **Ingest source:** `README/Papers/pdfs/statecake-compiling-versioned-recurrent-state-for-branched-llm-inference.pdf` ([PDF](https://arxiv.org/pdf/2612.14411))
> - **Source SHA-256:** `62abb6c835e256650415acde8b1cc6b032846770a02090de16dea0afa4cee290`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Trees from Marginals: Autoregressive drafting with factorized priors](./trees-from-marginals-autoregressive-drafting-with-factorized-priors.md) — Separate candidate state from committed recurrent updates.
- **Papers:** [Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill](./revisiting-execution-and-persistence-granularity-for-hybrid-llm-prefill.md) — cites this paper (arXiv:2612.14411)
- **Papers:** [Marconi: Prefix Caching for the Era of Hybrid LLMs](./marconi-prefix-caching-for-the-era-of-hybrid-llms.md) — cited in references (arXiv:2411.19379)
- **Papers:** [STree: Speculative Tree Decoding for Hybrid State-Space Models](./stree-speculative-tree-decoding-for-hybrid-state-space-models.md) — cited in references (arXiv:2505.14969)
- **Papers:** [Jenga: Effective Memory Management for Serving LLM with Heterogeneity](./jenga-effective-memory-management-for-serving-llm-with-heterogeneity.md) — cited in references (arXiv:2503.18292)
- **Papers:** [KVBuffer: IO-aware Serving for Linear Attention](./kvbuffer-io-aware-serving-for-linear-attention.md) — cited in references (arXiv:2605.19049)

---

# STATECAKE: Compiling Versioned Recurrent State for Branched LLM Inference

Feiyang Wu Zhuohang Bian Youwei Zhuo _Peking University_

## Abstract

Parallel sampling and beam search generate multiple sequences from a shared prefix. While Transformers can share append-only KV caches across branches, models with fixed-size recurrent state update it in place as they generate tokens. Copying the full state at each fork can exhaust GPU memory. We present STATECAKE, a runtime and compiler that organizes state versions in a tree so branches can share state and keep their updates separate. For sparse updates, branches share inherited rows and copy a shared row before writing to it. For dense updates, STATECAKE logs each update and builds shared checkpoints from common log prefixes. The compiler generates specialized GPU kernels from model update rules, and the planner picks the layout it predicts will run fastest within the GPU memory budget. In beam search with Sparse Delta Memory (SDM), STATECAKE achieves up to a 152 _×_ reduction in peak branch-state memory compared with full copying. In SDM parallel sampling, the reduction is up to 32.5 _×_ compared with single-level copy-on-write.

## 1 Introduction

LLM applications now generate multiple outputs from a single prompt for tasks ranging from document summarization to mathematical reasoning [24,29]. When a prompt spans tens to hundreds of thousands of tokens [35], processing it separately for each output can be expensive. Recent serving systems avoid this repeated work by sharing the state computed for the prefix across branches [11, 42].

In standard Transformers, branches can share the KV cache for a common prefix [4, 5, 8, 11]. But each branch stores keys and values for every new token, so its cache grows linearly with sequence length. To limit memory use on long sequences, some models use layers with fixed-size recurrent states alongside or in place of standard attention. Gated DeltaNet (GDN) [36] and Gated Linear Attention (GLA) [37] update the entire state matrix for each head. Sparse Delta Memory (SDM) [6] and Fast-Weight Product Key Memory (FwPKM) [41] update only a few rows of a memory table per token. In SDM, the recurrent state can occupy several gigabytes per request (§2.1).

Figure 1: Full copying exhausts GPU memory, whereas STATECAKE shares inherited state and stores per-branch updates.

Because these models update a fixed-size recurrent state in place, branches cannot simply share one buffer, as Figure 1 shows. After branches fork from the state computed for a shared prefix (❶), each new token writes to a few rows or an entire matrix in place (❷). If those branches kept writing to one shared buffer, one branch would overwrite values that another branch still needs to read. Systems such as vLLM and llama.cpp [21, 30] avoid this conflict through full copying. Each new branch receives a private copy of the whole state, even when each token modifies only a few rows. In Figure 1’s SDM example, full copying exhausts a 24 GB GPU at 16 branches (❸). On the same GPU, STATECAKE shares inherited state, stores only per-branch updates, and fits 256 branches. Other systems quantize cached checkpoints at a loss of exactness [26], or save sparse snapshots and recompute intervening tokens on reuse [17–19]. Specialized designs target one dense workload [9, 12, 15, 32, 38] or share only a frozen base via single-level copy-on-write (COW) [2], as Table 1 compares.

| System | State Sharing | Branched Inference | Kernel Support |
|---|---|---|---|
| vLLM, llama.cpp [21,30] | None | Full-copy forks | Manual |
| SGLang, Marconi [23,26] | Whole prefix | Prefix only | Manual |
| OneLA, TreeWY [9,38] | Dense only | Beam / verify | Manual |
| Single-level COW [2] | Sparse base | Forks from base | Manual |
| Prefill compiler [1] | None | Single sequence | Prefill only |
| **STATECAKE** | **Sparse + dense** | **Multi-level forks** | **Generated kernels** |

Table 1: State sharing, branching, and kernel support in recurrent inference systems.

Sharing fixed-size recurrent state across multi-level branch trees without losing exactness or slowing generation raises two coupled challenges. First, different models update their state in opposite ways, so no single sharing scheme fits all of them. In dense models such as GDN and GLA, every token overwrites the entire state matrix, so branches cannot share unmodified parts of the state buffer. In sparse models such as SDM and FwPKM, each token modifies only a few scattered rows of a large memory table. Tracking modified rows individually avoids extra copying, yet the per-branch mapping metadata grows as branches multiply. Grouping rows together shrinks that metadata but forces branches to copy mostly untouched data. Second, updating recurrent state per token takes microseconds on a GPU, so each update kernel must locate a branch’s state without waiting on the CPU. Because each model updates state differently and branches vary in how they fork and grow, writing every kernel variant and picking a scheme by hand is impractical.

To overcome these challenges, we propose STATECAKE, a runtime and compiler for exact versioned recurrent state. Its runtime manages multi-level, reference-counted version trees inside preallocated GPU memory pools, so branches fork, update, and release state without CPU-GPU synchronization. For sparse models, STATECAKE versions state spatially by sharing inherited rows and copying a shared row only before writing to it. It locates rows with lock-free page tables for few branches, and for many branches uses delta hash tables that store only modified rows. For dense models, instead of copying full matrices, STATECAKE versions state temporally by recording per-token updates in a transition log and applying them on read. When logs grow long, STATECAKE folds shared log prefixes into checkpoint matrices that sibling branches reuse.

To avoid hand-writing kernel variants, STATECAKE compiles a short model update rule in OperatorIR and a storage layout in VersionSpec into specialized Triton kernels. The compiler supports a variety of sparse and dense models, including SDM, FwPKM, GDN, and GLA. Separating update math from storage layout lets a new model use every layout in a few lines of code. A calibrated planner then combines GPU timing profiles, branch count and length, and row-access patterns to pick the layout it predicts will run fastest within GPU memory.

We implement STATECAKE in Python and Triton and evaluate it across sparse and dense models, real long-context row-access traces, and end-to-end serving of Qwen3.5 and GLA. STATECAKE reduces peak branch-state memory by up to 152 _×_ versus full copying in SDM beam search and 32.5 _×_ versus single-level copy-on-write [2] in SDM parallel sampling. In GDN beam search, it cuts peak state memory by up to 5.8 _×_ versus full copying and OneLA [38]. Across these workloads, STATECAKE preserves exact outputs with near-native or lower serving latency. Our contributions are:

- We design a GPU runtime for multi-level version trees that shares recurrent state across sparse and dense models without CPU-GPU synchronization.
- We build a compiler that generates specialized Triton kernels from short model rules and a calibrated planner that selects a fast layout within GPU memory.
- We evaluate STATECAKE on RTX 4090 and H100 NVL GPUs and show exact outputs, large branch-state memory reductions, and near-native or faster serving.

## 2 Background and Motivation

### 2.1 Sparse and Dense Recurrent States

Standard Transformer attention appends key and value vectors at every token. Its KV-cache memory and decode bandwidth therefore grow linearly with sequence length [11]. Layers with fixed-size recurrent state bound long-context cost by summarizing history in a fixed-size state updated in place at each step. Recent models follow two distinct update patterns.

Sparse layers store a per-head state _M ∈_ R<sup>_N×D_</sup> of _N_ indexed rows initialized from frozen _M_ 0. In SDM [6], per-request state ranges from 1.5 GiB to 4.0 GiB across model scales. FwPKM [41] likewise maintains hundreds of thousands of addressable rows per layer. At each token, product-key routing selects _W_ write rows _W_ and _R_ read rows _R_ . Both families touch under 0.1% of the rows per token and apply an in-place delta update before reading.

$$
\hat{v} = \sum_{j \in W} \tilde{k}_j M[r_j], \qquad M[r_j] \leftarrow \alpha_j M[r_j] + k_j \beta (v - \hat{v}), \qquad y = \sum_{i \in R} q_i M[r'_i]. \tag{1}
$$

Here α _j_ = exp( _g j_ ) is a per-row decay gate. In SDM _k_<sup>˜</sup> _j_ = α _jk j_ , while in FwPKM _k_<sup>˜</sup> _j_ = _k j_ .

Dense layers instead maintain a compact per-head state matrix _St ∈_ R<sup>_Dk×Dv_</sup> . Models such as GDN [36] and GLA [37] keep megabyte-scale matrices per request. Unlike sparse layers that touch a few rows, dense layers update every entry of _St_ before computing _yt_ = _St_<sup>_⊤qt_.</sup>

$$
S_t =
\begin{cases}
\alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top & \text{GDN}, \\
\operatorname{diag}(\alpha_t) S_{t-1} + k_t v_t^\top & \text{GLA}.
\end{cases}
\tag{2}
$$

To use GPU tensor cores during prefill, both model families run chunkwise parallel prefill [1, 6, 36, 37]. Prefill splits prompts into fixed-size chunks, computes intra-chunk updates in parallel, and carries state across chunks as one contiguous tensor.

### 2.2 Branched Generation in Existing Systems

Unbranched inference updates one state buffer in place. By contrast, branched LLM serving forks one prompt state into multiple output sequences [3, 8, 34]. Parallel sampling generates _B_ output sequences from a shared prefix. Beam search expands high-scoring candidates and prunes the rest at every step. Prefix caching reuses shared instructions across requests, while speculative decoding rolls back state for rejected draft tokens. Because Equations (1) and (2) overwrite _M_ [ _r j_ ] and _St_ in place, these branches cannot simply share one state buffer.

Production engines such as vLLM [30], SGLang [26], Marconi [23], and llama.cpp [21] therefore give each branch or cached prefix its own whole state buffer. For 6-layer SDM, full copying duplicates the entire 1.5 GiB state at every fork. At 7B scale, native serving fits only three 4.0 GiB copies on a 24 GB RTX 4090, too few for beam search or sampling. Verifying a single chain of eight draft tokens natively already needs 13.5 GiB. INT8 checkpoints [26] change stored state values, and suffix replay [17–19] recomputes tokens from saved snapshots. Recent dense kernels specialize in one workload, such as beam search [38], prefill decision trees [12], or draft-tree verification [9, 15, 32], and none handles gigabyte-scale sparse states.

Prior single-client work moves sparse state between GPU and host memory and shares only _M_ 0 via single-level copy-on-write [2]. Linear-attention compilers optimize unbranched chunkwise prefill [1].

### 2.3 Challenges of Versioning Recurrent State

Copy-on-write paging lets PagedAttention [11] share KV-cache blocks across branches. Applying it to recurrent state on GPUs exposes two coupled challenges, with the state-memory trade-offs quantified in Figure 2.

First, dense and sparse updates place opposite demands on the storage layout. Dense layers overwrite every matrix entry on each token via Equation (2), so page copy-on-write copies the entire matrix at a branch’s first step. A transition log [38] instead stores each token’s key, value, and gates and applies those records when reading the state. A log saves memory until it holds as many bytes as one full matrix. In Figure 2b, the log reaches one matrix near 63 tokens for GDN heads and 128 tokens for larger GLA heads. Longer logs slow reads because each read visits every record. Folding a long log into a checkpoint matrix bounds read work. Folding the entire log, however, leaves each branch with a private checkpoint and residual records. As the dashed lines in Figure 2b show, this duplicates matrices on diverging beams and pushes peak state above full copying.

Figure 2: RTX 4090 branch-state memory for (a) SDM page sizes and sampling metadata, and (b) dense logs.

Sparse layers instead touch scattered rows, so coarse pages copy untouched data while small pages require larger page tables. On a real Needle-in-a-Haystack (NIAH) trace [6], each SDM head writes a small fraction of rows spread across the state. As Figure 2a shows, grouping 16 rows per page increases per-branch state by 8.3 _×_ on NIAH routes and 10.1 _×_ on synthetic routes. Single-row pages avoid copying untouched rows, yet per-branch page tables add megabytes of metadata that can exceed short-branch row data. Under 256-way NIAH sampling, the page table accounts for most of each branch’s state footprint. Tracking only modified rows instead of a full page table cuts total branch-state memory by 2.5 _×_ . Single-level copy-on-write also duplicates parent-modified rows at deeper forks. If a parent branch modifies row _r_ before forking children, each child copies row _r_ again because children share only _M_ 0.

Second, supporting distinct storage layouts for both update patterns requires specializing GPU kernels without adding host synchronization to decode. Native 6-layer SDM decode finishes in under 80 µs per step inside a CUDA graph. By contrast, PyTorch copy-on-write launches over a hundred small kernels per step, takes roughly 2 ms, and prevents CUDA-graph capture with CPU-GPU synchronization. Page lookups must therefore execute inside each model’s update kernel, which requires a separate kernel for each model and storage layout. Chunkwise prefill also needs contiguous state. Handwriting kernels for every model and layout is impractical. The best layout also depends on the workload. In parallel sampling, branches share only the prompt, so logs can exceed a private matrix.

Figure 3: Overview of STATECAKE. The planner picks layouts, the compiler generates Triton kernels, and the runtime manages state.

These challenges point to one insight. Recurrent state should be versioned along the dimension that changes little per token. A dense update changes every matrix entry yet can be recorded in a few small vectors, so STATECAKE versions it temporally across token updates. A sparse update changes only a few rows per token, so STATECAKE versions it spatially across modified rows. One compiler generates the GPU kernels for both.

## 3 Versioned-State Runtime

Figure 3 summarizes STATECAKE. Section 4 covers offline compilation and planning, and this section describes the runtime.

### 3.1 Version Trees and Ownership Guards

In Figure 3, the runtime exposes five lifecycle operations for sparse and dense models: new, fork, seal, commit, and release. Calling new allocates a branch handle that initially points to the immutable base state _M_ 0. Fork creates child handles such as _v_ 1 and _v_ 2 by sharing existing pages or transition records rather than copying state data. Seal takes a read-only snapshot of a handle while the original keeps decoding. Prefix caching stores such a snapshot of a prompt, and later requests fork from it without copying.

Commit and release retire branch handles and return unreferenced state to preallocated GPU memory pools. Commit moves a child’s state into its parent’s handle. For example, when speculative decoding accepts draft branch _v_ 3, committing _v_ 3 into _v_ 1 gives _v_ 1 the accepted state, frees _v_ 1’s replaced pages, and retires _v_ 3. Beam search uses the same step to promote a surviving beam. Release closes pruned handles such as _v_ 2 or _v_ 4 and returns unreferenced pages or records to free stacks on the GPU. Commits to sealed snapshots are rejected, so cached prefixes never change.

Every GPU write kernel checks ownership so siblings cannot overwrite each other. A kernel writes a row in place only when the writing branch is its sole owner. Otherwise, the copy-on-write step first gives the branch a private copy. When the pool has no free page left, the allocator sets a sticky overflow flag on the device and leaves the row unowned. Write kernels then mask out unowned updates, while fixed-shape helpers redirect masked lanes to a scratch slot that is never read. The host defers polling this flag across steps to avoid per-step synchronization stalls.

Because all stateful layers in a model follow the same branching schedule, they share one logical version tree. STATECAKE therefore separates branch-tree metadata from per-layer state tensors. When layers use dense transition logs, one shared branch table handles forks, folds, and reclamation once per token across the model. Per-layer pools remain independent, so each layer’s CUDA graph replays only its own state reads and writes.

### 3.2 Storage for Sparse Updates

**Lock-free page tables.** In Figure 3, sparse leaves _v_ 3 and _v_ 4 keep only a few modified rows private while reading untouched rows from shared _M_ 0. With per-branch page tables, each branch _v_ stores this mapping in a contiguous GPU array _Tv_ holding one 32-bit entry per _P_ -row virtual page. Each entry stores either a physical pool page or _−_ 1 pointing to _M_ 0, so kernels resolve row addresses on the GPU. A write kernel changes page _p_ in place only when _p ≥_ 0 and its reference count is one. Running allocation, copies, and reference updates as separate PyTorch ops prevents CUDA-graph capture as in Section 2.3.

Figure 4: Page-table copy-on-write from fork to decode. Steps ❷ to ❹ replay in one CUDA graph.

To match native decode speed, STATECAKE launches two Triton kernels for page-table copy-on-write before the generated decode kernel. The kernels run lock-free on the GPU without host waits. They deduplicate requests in registers, claim pages via a batch counter, and mask writes when the overflow flag is set. Separating page claiming and copying into two launches establishes a global barrier and keeps allocation independent of model equations. Figure 4 traces a fork and one decode step at page size _P_ = 1. When child _v_ 2 forks from parent _v_ 1, a fused kernel copies _Tv_ 1 and increments shared reference counts (❶). Page 5 now stores row 1 for both branches, so its reference count rises to two.

Before _v_ 2 writes rows 1 and 4, the first launch takes pages 9 and 8 from the free stack and records them in _Tv_ 2 (❷). Both new pages start with reference count one, and page 5 drops back to one. The second launch then populates those private copies from page 5 and row 4 of _M_ 0 (❸). With pages 9 and 8 exclusively owned, the decode kernel updates rows 1 and 4 in place (❹). With fixed pool sizes and no mid-step host reads, steps ❷ to ❹ replay inside one CUDA graph.

Both launches serve all active branches at once. The first maps written rows to pages and removes repeats within each branch. It uses neighbor comparisons on sorted prefill indices and small register blocks on unsorted decode indices. Each thread block claims its pages from a shared batch counter. If a claim exceeds free capacity, that block leaves its pages unowned and sets the overflow flag, while earlier claims remain valid. Pages whose count reaches zero join a reclaim list, and the second launch returns them to the free stack and resets the counters. Release and commit likewise run as one fused kernel that updates _Tv_ entries and reference counts atomically.

**Two-tier delta hash tables.** At page size _P_ = 1, a per-branch page table reaches megabytes per branch and can exceed modified row data on wide trees. CSR compaction produces variable-length output and prevents CUDA-graph capture. A standalone hash table either overflows once writes exceed capacity or takes 4 _×_ more metadata than a page table across all rows. STATECAKE instead pairs a fixed-capacity open-addressed delta hash table with a shared, reference-counted base page table.

For leaves _v_ 3 and _v_ 4 in Figure 3, STATECAKE shares _v_ 1’s base table and stores each leaf’s modified rows in its delta tier. The root base table holds all _−_ 1 entries and permanently represents read-only _M_ 0. A fork copies the parent’s hash table into the child and shares the parent’s base table. Each hash table is open-addressed with power-of-two capacity _C_ , and each eight-byte entry maps a logical page to a physical page. Open-addressed tables insert entries atomically with a fixed launch shape and bounded linear probing inside CUDA graphs, and set the overflow flag if probing fails. Lookups use Knuth multiplicative hashing with bounded linear probing. Read kernels probe the private hash table first and fall back to the shared base table only on misses.

For each logical page, one fused write kernel chooses among three ownership-based paths. If the key already sits in the branch hash table, the kernel overwrites that slot directly and releases the old physical page. Otherwise, if the branch exclusively owns a nonroot base table with reference count one, it updates that base table directly. When the base table is shared or is the immutable root base table, it inserts the key into the hash table via atomic compare-and-swap. To keep compare-and-swap execution uniform across GPU lanes, idle lanes redirect their atomic probes to a dedicated scratch row cleared after each step. If a branch exhausts the 64-step probe limit, the kernel raises the sticky overflow flag, zeros the claimed page’s reference count, and appends it for reclamation. The copy launch then returns that unused page to the free stack, and the decode kernel skips the unowned write.

An on-device live count triggers compaction during decode or fork so probe chains stay short. When a delta tier exceeds _C/_ 2 during decode, a compaction kernel first copies any shared or root base table into a private one. It then scatters delta entries into the base table in parallel and clears the delta tier. A fork also compacts parents above _C/_ 2 so children share one base table with empty delta tiers.

For an SDM 7B branch with _P_ =1, a hash table takes 256 KiB per leaf instead of an 8 MiB page table, which cuts metadata 32 _×_ . Page tables allocate full metadata upfront for single-lookup reads, whereas hash tables use less metadata at the cost of bounded probing. Section 4.3 describes how the planner selects between them for each workload.

### 3.3 Transition Logs and Prefix Folding

Dense layers overwrite every entry of their _Dk × Dv_ state matrix on each token, so row paging copies the whole matrix after one step. For branches shorter than the crossover in Section 2.3, full copying wastes both memory and copy bandwidth. As Figure 3 shows for _v_ 3 and _v_ 4, STATECAKE pairs a shared reference-counted checkpoint matrix with per-branch chains of IDs referencing shared transition records.

At every step, each branch appends its key, value, decay gate, and update gate to pooled device arrays instead of copying matrices. Forking a dense branch duplicates only the small integer chain array and raises the checkpoint’s reference count. Record _i_ applies _Si_ = _AiSi−_ 1 + _bikiv_<sup>_⊤_</sup> _i_<sup>, with</sup><sup>_Ai_and</sup> _bi_ taken from Equation (2). To read a branch with _L_ records over checkpoint _S_ 0, a kernel scans from newest to oldest and propagates the query backward.

$$
S_L^\top q = S_0^\top \tilde{q}_0 + \sum_{i=1}^{L} b_i v_i k_i^\top \tilde{q}_i, \qquad
\tilde{q}_{i-1} = A_i^\top \tilde{q}_i, \qquad
\tilde{q}_L = q. \tag{3}
$$

Each record adds its own term, and the kernel multiplies the transformed query by the base checkpoint _S_ 0.

Beyond a fold threshold of _M_ records, the runtime folds part of the log into a checkpoint to bound read work. Folding all _M_ records would give every diverging sibling its own private checkpoint, as Section 2.3 showed. STATECAKE uses shared prefix folding instead. When a branch reaches _M_ records, it folds only the oldest half into a new checkpoint and keeps the newest half as records. For example, with _M_ = 8, _v_ 1 appends 4 records and forks _v_ 3 and _v_ 4, which each append 4 more. When _v_ 3 reaches 8 records, it folds its oldest 4, which are _v_ 1’s records. When _v_ 4 reaches 8, its oldest 4 are the same records, so it reuses _v_ 3’s new checkpoint instead of building its own.

STATECAKE finds such shared folds by memoizing each fold’s output under its base checkpoint, the folded record IDs, and each record slot’s generation counter. A counter increments whenever a slot is reused, so a recycled slot never matches an older fold. A branch that exclusively owns its checkpoint folds in place when no other branch can still share that checkpoint, so private branches never hold two matrices.

Computing exact lowest common ancestors across live branches would require host-side tree traversals as beams prune, which would add dispatch overhead and prevent CUDA-graph capture. Folding the oldest half _M/_ 2 depends only on each branch’s local log length, so fold checks keep a fixed shape and reads scan fewer than _M_ records. Whenever surviving siblings share at least _M/_ 2 ancestor tokens, memoization hits automatically and reuses one cached checkpoint. If branches diverge sooner, memoization misses and builds separate checkpoints so every branch gets exact state.

To avoid variable-length atomic updates during graph capture, forks and releases only copy or clear chain-index rows on device without host waits. Before the next append, a GPU pass with a fixed launch shape recounts live references across all chains and rebuilds the free stack. The host reads the free-record count only when it may be running low, so appends and log reads replay inside CUDA graphs.

Figure 5: OperatorIR rules for FwPKM and GDN and a VersionSpec for a hash table.

### 3.4 Chunkwise Prefill via Row Remapping

Sections 3.2 and 3.3 cover decode. For prefill, chunkwise parallel kernels read the state as one contiguous tensor. For dense layers, prefill runs the model’s native chunkwise kernel unchanged, and its final state becomes the shared base checkpoint. For sparse layers, copying a gigabyte-scale state per prompt wastes GPU memory. STATECAKE therefore applies compact row remapping, shown in Figure 3. It copies only the rows a prompt touches into a small contiguous scratch buffer, runs the unchanged native chunkwise kernel on it, and writes the results back. For example, a prompt that touches rows 3, 900, and 70,000 runs on scratch rows 0, 1, and 2.

To avoid variable-length deduplication, STATECAKE runs a fixed-size radix sort per head on a _T_ -token prompt to collect distinct touched rows. Each head’s scratch buffer therefore holds at most min( _N, T_ ( _W_ + _R_ )) rows. The fixed-size buffer is allocated once without zeroing unused rows. Fused copy-on-write first gives the branch private pages for written rows. A gather kernel then packs each head’s touched rows into the scratch buffer in sorted row order. Binary-search kernels remap prompt key and query row indices to scratch slots. Finally, a scatter kernel writes updated rows back only when the overflow flag is clear. With page tables, the full prefill replays inside one CUDA graph without host synchronization.

## 4 Compiler and Planner

Without a compiler, every pair of model and storage layout needs its own hand-written kernel. STATECAKE instead generates these kernels from short model rules, and a planner picks a layout for each workload.

### 4.1 OperatorIR and VersionSpec

In Figure 3, STATECAKE passes an OperatorIR update rule and a VersionSpec layout to the code generator, shown in Figure 5. OperatorIR specifies how a model updates recurrent state without referring to page tables, reference counts, or locks. Each rule targets either a sparse state for SDM and FwPKM or a dense state for GDN and GLA. Across all four families, each specification spans only three to five lines of model code.

For instance, Figure 5 defines FwPKM as a sparse-state rule that retrieves values, writes updates, and reads updated rows. It defines GDN as a dense-matrix rule updating matrix _S_ forward with decay α _t_ and update gate β _t_ . For dense layers, the read rule expresses one backward step of Equation (3). Using propagated query qq for _q_ ˜ _i_ and dot product kq for _ki_<sup>_⊤q_˜</sup><sup>_i_,</sup> it updates acc and computes nq as _q_ ˜ _i−_ 1.

A Python AST validator checks every rule before lowering. Each statement must assign or augment one local variable using whitelisted reductions, exponentials, extrema, or masked selects. It also enforces a fixed symbol contract for each update pattern and verifies that every input is defined and every required output is assigned. For dense models, the rule declares whether decay is scalar or per-dimension and whether an update gate is used so lowering prunes unused arguments. The validator rejects unsupported control flow and side effects before generating Triton code.

VersionSpec selects direct pointers, page size _P_ , hash capacity _C_ , or fold threshold _M_ without changing the model rule. At the bottom of Figure 5, pairing the FwPKM rule with a hash-table VersionSpec generates one specialized kernel.

### 4.2 Lowering Passes and Kernel Fusion

Figure 6 shows how STATECAKE lowers an SDM rule to a page-table layout. SDM’s rule differs from FwPKM’s only by decaying keys before retrieval, as in Equation (1). Before emission, the validator checks that rule variables never shadow loop indices, pointer bases, or ownership masks (❶).

Next, the generator selects the page-table Triton template and wraps SDM’s equations with page lookups and ownership guards (❷). The dashed block loads pages from _Tv_ and checks that the reference count is one and the overflow flag is clear. Writes to unowned pages set k_addr to _−_ 1, so predicated loads and stores skip them. For sparse states, lowering targets four layouts: direct pre-resolved pointers, page tables for _P >_ 1 and _P_ = 1, and hash tables. After updating the rows it owns, each sparse kernel inserts a thread-block barrier before query loads so reads see current writes.

When compile-time parameters such as _P_ = 1 are known, an AST constant-folding pass simplifies the emitted template (❸). It rewrites floor division and modulo by one into direct slot indexing and removes the struck-through terms in Figure 6. Dropping page-size arguments from the signature specializes the _P_ =1 kernel without maintaining a separate template copy. Finally, STATECAKE compiles each specialized module and caches it on disk under a source hash (❹), so repeated runs skip lowering and compilation. During inference, the runtime executes these cached kernels directly over sparse and dense GPU pools.

Figure 6: Generating a Triton kernel from an OperatorIR rule and a VersionSpec.

For dense states, lowering emits four specialized kernels per family: full-copy step updates, log reads, record appends, and single-launch register-level folds. Log reads stream record chains from newest token to oldest in registers without intermediate checkpoints. Copy updates and fold loops use the same step rule, so folding replays the exact arithmetic of a normal step. Specialization also omits unused record pointers such as update-gate scalars in GLA kernels. Fusing appends and register-level folds removes intermediate PyTorch allocations and launch gaps, as Section 6.6 quantifies.

Across all four model families and storage layouts, STATECAKE emits every specialized Triton kernel from one compiler. Because sparse copy-on-write allocation depends only on page indices, allocation kernels stay shared across models. Compiler effort thus grows additively with _F_ families and _K_ layouts instead of _F × K_ kernels, as Section 6.6 quantifies.

Generating separate source modules avoids packing all families and layouts into one Triton kernel with compile-time switches. Because model families differ in gate tensors and storage paths differ in lookup pointers, a single switched kernel would carry unused dummy pointers and branches. Emitting tailored modules declares only the arguments each pair needs, eliminates mode switches before compilation, and leaves generated source inspectable in the cache. Separating dense rules into forward step and backward read equations reuses one forward expression for copy updates and folds and reads logs without materializing a matrix.

### 4.3 Calibrated Layout Planning

Choosing an unsuitable layout wastes GPU memory or slows decoding. In Figure 3, the calibrated planner uses offline runtime profiles and trace statistics to estimate latency for each layout. It configures runtime layouts and passes a lowering plan to the code generator. Given layer shape, branch width _B_ , horizon _T_ , routing traces, and a memory budget, it picks the layout with the lowest predicted latency that fits. For example, with 256 short branches and a tight budget, per-branch page tables exceed the modified rows, so hash tables use less memory. With a few long beams and enough memory, page tables read faster.

For sparse layers, the planner compares full copying, power-of-two page tables, and hash tables across capacities _C_ . Rather than assuming uniform accesses, it counts distinct pages touched by writes over sliding _T_ -token windows of captured per-head routing traces. Each page-table option sums metadata bytes, private-row bytes, copy time, and calibrated decode indirection overhead. Because exceeding half capacity _C/_ 2 compacts a hash table into a private page table, peak memory rises at saturation. To avoid tail compaction, the planner sizes capacity to the 90th percentile of window writes and estimates mean compaction time.

For dense layers, the planner weighs full copying against transition logs across candidate fold thresholds _M_ . Each dense update record stores a key, a value, a decay gate, and one scalar gate, while a matrix holds _DkDv_ values. Logs therefore save memory below the crossover length

$$
M^* = \frac{D_k D_v}{D_k + D_v + A + 1}, \tag{4}
$$

where _A_ denotes gate width, equal to 1 for GDN and _Dk_ for GLA. Beyond threshold _M_ , shared prefix folding bounds state to one checkpoint matrix and up to _M_ live records. Reading a log takes time but avoids copying a matrix at each fork. Beam search forks and prunes branches unpredictably, so the planner replays reference counting at unit state size on a supplied branch tree. Scaling those live counts by layer size yields exact peak state for that tree and estimates peak state for unseen workloads. Memory comes from these byte counts and needs no fitting. Time constants such as copy bandwidth and lookup cost are fitted once per GPU by least squares across eager PyTorch, CUDA-graph, and deferred-polling runs. Given a GPU memory budget, the planner first filters out every candidate whose calculated peak live state and table metadata exceed the budget. When no layout fits, it rejects the configuration before serving begins to avoid runtime out-of-memory failures. From feasible options, it picks the layout with the lowest predicted decode, copy, compaction, and fold latency and emits _P_ , _C_ , or _M_ as a VersionSpec.

## 5 Implementation

**Codebase and model integration.** STATECAKE uses PyTorch and comprises roughly 4,300 lines of Python and Triton. Sparse and dense versioned stores account for 2,680 lines, the compiler and planner for 1,010, and serving drivers for 590. Existing stateful layers integrate by replacing raw state tensors with one uniform versioned store handle. The Qwen3.5 and GLA integration and serving harness adds 720 lines to invoke recurrent kernels inside each model’s generation loop. STATECAKE manages every recurrent state and leaves non-recurrent layers, including Qwen3.5’s attention KV cache, unchanged. Sparse chunkwise prefill runs unmodified native SDM operators over remapped scratch buffers, while generated Triton modules cache on disk by source hash. Across 427 CPU tests using Triton’s CPU interpreter, we verify every state primitive, generated kernel, and static-buffer graph wrapper against full-copy and FP64 references. Coding agents assisted with drafting Triton kernels, compiler templates, tests, and benchmark scripts. The authors specified and verified all designs, invariants, and test checks.

**CUDA-graph and memory optimizations.** To eliminate host launch bottlenecks during fixed-width decoding, drivers capture step execution inside CUDA graphs keyed by branch count over preallocated device buffers. Capturing repeated prompt segments into length-keyed prefill graphs on their second occurrence removes eager PyTorch launch gaps during prefix caching. For dense logs, pending forks and releases queue on the host and upload once per token. The first layer’s graph updates the shared branch table, while later layers replay only appends and reads. Dense serving pools either reserve worst-case capacity for _B_ branches or size to a known tree shape. Graph wrappers accept a callback on each call to prevent Python reference cycles and reclaim freed pools immediately. Page-table decode defers overflow polling across steps, and drivers read device counters on demand to measure peak memory.

**Unified serving drivers and extensibility.** One driver interface supports greedy decoding, parallel sampling, beam search, LRU prefix caching, and speculative decoding with page tables, hash tables, or dense logs. Under batched speculative verification, STATECAKE forks draft chains level by level and executes parallel decode passes. The GPU decides which tokens to accept, and the host reads the result once per round. Extending STATECAKE to another model family that fits OperatorIR requires a three-to-five-line update rule, while runtime pools, graph caches, and serving drivers stay unchanged.

## 6 Evaluation

We evaluate STATECAKE across three questions. First, how many branches fit and how much memory does each layout store (Section 6.2)? Second, how does versioning affect end-to-end latency, memory, and cross-layer metadata sharing across sparse models, dense models, and two GPU generations (Sections 6.3 and 6.4)? Third, what do individual kernels, compiler fusion, and layout planning contribute (Sections 6.5 and 6.6)?

### 6.1 Experimental Setup

Our primary testbed is one 24 GB NVIDIA RTX 4090 using CUDA 12.6, PyTorch 2.13, and Triton 3.7. We warm up all tensor shapes beforehand and observe zero JIT compilation during timed runs. We repeat output checks, memory measurements, and end-to-end runs on one 94 GB NVIDIA H100 NVL with the same software stack.

Table 2 lists the evaluated models. Sparse workloads span 6-layer and 7B SDM models plus a FwPKM layer that touches fewer rows per token [6, 41]. Replaying uniform, captured NIAH, and synthetic routes calibrated to match NIAH hot-row reuse varies write scatter and row reuse. Dense workloads pair a GDN layer with PG-19 traces from Qwen3.5-0.8B and GLA-1.3B [36, 37] that retain real gate distributions under branching. We also serve both models end to end from a 512-token PG-19 prompt, with STATECAKE managing all recurrent state in each generation loop.

Full copying gives each branch a private buffer, while single-level copy-on-write [2] shares only the frozen base _M_ 0. Whole-state checkpoints represent standard prefix caching. OneLA [38], TreeWY [9], ReplaySSM [15], and whole-state snapshots cover specialized dense beam and speculative baselines. Table 2 reports output checks against each model’s reference. SDM matches native kernels bitwise across decode, prefill, planner, and end-to-end runs. FwPKM matches the unversioned generated kernel bitwise, with tiny differences against PyTorch arising only from bf16 rounding. Dense replays and served Qwen3.5 and GLA match FP64 replay within single-precision relative error. On H100 NVL, SDM stays bitwise identical, served outputs meet Table 2’s bounds, and peak state closely matches RTX 4090.

| Model | Shape | State / Copy | Trace | Max Err. |
|---|---|---|---|---|
| 6-layer SDM | 6×2×65,536×1,024 | 1.5 GiB | Synth, NIAH | 0.0 |
| SDM 7B | 8×4×65,536×1,024 | 4.0 GiB | Synth, NIAH | 0.0 |
| FwPKM | 1×1×512²×256 | 128 MiB | Product-key | ≤7.6e-6 |
| Qwen3.5-0.8B | 18×16×128×128 | 18.0 MiB | PG-19 | ≤2.5e-6 |
| GLA-1.3B | 24×4×256×512 | 48.0 MiB | PG-19 | ≤1.4e-6 |

Table 2: Evaluated models by layers _×_ heads _×_ state, per-copy size, traces, and max output error vs. native, PyTorch, or FP64.

### 6.2 Memory Footprint and Capacity

Figure 7a shows how many concurrent branches of one SDM layer fit inside 16 GiB. Full copying allocates a separate state buffer per branch. Larger pages also copy untouched neighbor rows under scattered writes. Single-level copy-on-write shares the frozen base yet duplicates parent-modified rows at deeper forks. Sharing ancestor rows at single-row granularity eliminates both neighbor-row copying and cross-fork duplication and fits 15 _×_ more branches than full copying and 9 _×_ more than single-level copy-on-write.

Figure 7: Branches of one SDM layer fitting in 16 GiB, and peak branch-state memory on calibrated SDM and FwPKM.

Figure 7b isolates peak branch-state memory above _M_ 0 on calibrated SDM workloads and FwPKM. Single-row page tables avoid copying untouched rows, while delta hash tables avoid allocating a full page table per branch. Hash tables cut calibrated sampling memory 32.5 _×_ below single-level copy-on-write, prefix memory 16.6 _×_ below checkpoints, and FwPKM sampling memory 456 _×_ below full copying.

Figure 8 varies beam width and sampling count on captured NIAH routes across 6-layer and 7B SDM models. Full copying runs out of memory on wide 6-layer runs and every 7B width and fits only three 7B copies. Single-level copy-on-write also runs out of memory on wide sampling, whereas delta hash tables fit at every tested width. On NIAH traces, hash tables cut peak branch-state memory up to 152 _×_ below full copying on 6-layer beams and 13.3 _×_ below single-level copy-on-write at 7B scale.

Figure 8: Peak branch-state memory above _M_ 0 on NIAH workloads. Crosses mark out-of-memory (OOM) runs.

### 6.3 End-to-End Serving Performance

Figure 9a compares end-to-end SDM latency against native serving when both sides replay decode and repeated prefill segments as CUDA graphs. Each RTX 4090 bar shows the median of three runs, and black ticks exclude prefill time. Whenever beam pruning or tree verification forces native serving to copy gigabyte-scale states, copying dominates native runtime. Across synthetic beams and batched speculation, STATECAKE cuts end-to-end latency roughly in half. On NIAH beams, where fewer beam forks trigger fewer full-state copies, STATECAKE still finishes faster than native. At 7B scale, native runs out of memory on all tested beam, sampling, and batched-speculation workloads.

Figure 9: End-to-end SDM latency relative to native, FwPKM beam latency, and peak SDM speculative state.

Higher memory bandwidth on H100 NVL accelerates native state copying and narrows the latency gap in Figure 9a. On calibrated routes, STATECAKE takes 0.79 _×_ to 0.93 _×_ native time across beams and batched speculation. With more GPU memory, native also fits 16- and 32-way beams and 16-way sampling, where STATECAKE takes 0.83 _×_ to 0.98 _×_ native time. Without fork copies, prefix caching matches checkpoint latency while running faster than native prefix recomputation, and greedy or narrow sampling stays near native.

When native avoids state copies, overhead stays small. In prefix caching, repeated prompt lengths let both systems replay prefill as CUDA graphs. Graph capture speeds up STATECAKE prefill by a median 2.55 _×_ so it matches checkpoint latency with up to 31.2 _×_ less state on NIAH prefixes. Across three passes, the max-minus-min spread stays at or below 0.12 _×_ native time on batched speculation, prefix caching, and all beam runs except short 4-way NIAH beams. Like greedy and 4-branch sampling, 4-way NIAH beams finish in under half a second, so eager PyTorch prefill jitter widens total-time spread to 0.22 _×_ and 0.09 _×_ without prefill. Excluding prefill keeps greedy and 4-branch sampling medians within 12% of native. Meanwhile, prefix-replay speculation varies prompt length each round and forces eager prefill outside CUDA graphs. Batched verification skips replay, runs in roughly a quarter of replay time, and keeps peak state small on multi-chain trees where full copying already duplicates gigabytes for a single chain (Figure 9c). Because kernel launches already limit decode latency in this SDM setup, neither speculative configuration beats greedy decoding.

Figure 9b evaluates FwPKM beam search across beam widths. As width grows, full copying and unfused PyTorch sparse updates slow steeply because each fork copies or scatters large tables. Page tables avoid state duplication and run over 5.0 _×_ faster than both baselines at wide beams. Delta hash tables sit between page tables and those baselines because probing adds step work to save metadata.

### 6.4 Dense Linear-Attention Workloads

Figure 10a compares dense layouts on wide GDN beam search. Full copying moves an entire state matrix on every fork. OneLA avoids matrix copies with transition records, yet its pool grows because records for pruned branches are never freed. Folding the entire log bounds record length but gives each diverging beam a private checkpoint. Shared prefix folding reuses ancestor folds across surviving beams and cuts state 5.8 _×_ below full copying and OneLA while avoiding per-fork matrix transfers. On H100 NVL, higher bandwidth cuts full-copy GDN beam step time by more than half compared with RTX 4090, yet shared prefix folding still finishes faster with the same 5.8 _×_ memory reduction. On parallel sampling, where branches share only the prompt, batched GPU folds beat OneLA in time and memory, while full copying stays fastest when branches share no generated tokens.

Figures 10b and 10c compare speculative verification latency and state on GDN. Whole-state snapshots copy a full matrix per draft node. ReplaySSM saves state by recomputing rejected chains, which slows longer chains. On the widest tested draft tree, transition logs avoid duplicating matrices per draft node, so they shrink state by over an order of magnitude below snapshots (Figure 10c) and verify 3.44 _×_ faster. TreeWY accelerates a fixed dense tree via Tensor Core triangular solves, whereas STATECAKE’s general log verifier runs within 1.74 _×_ on that wide tree.

Figure 10d evaluates 16-branch Qwen3.5-0.8B and GLA-1.3B serving against each model’s native FP32-state generation loop. Native GLA beam search duplicates every recurrent state during cache reordering. Shared prefix folding avoids those copies and cuts peak GLA memory above weights to 0.67 _×_ native with worst-case pools and 0.23 _×_ with tree-sized pools. Because Qwen3.5’s memory is dominated by attention KV caches, tree-sized pools match native peak memory there. For parallel sampling, where branches share only the prompt, STATECAKE selects tree-sized copy pools instead of logs. Sharing one cross-layer branch table keeps all four configurations faster per token than native, whereas separate per-layer tables raise median per-token latency by 20% relative to the shared table. H100 NVL also beats native per-token latency with similar sized-pool savings.

Figure 10: GDN beam and verification time and state, plus Qwen3.5 and GLA serving. Labels give time vs. native.

### 6.5 Kernel Microbenchmarks

Figures 11a–11c break down decode, deferred-polling, and tree-management latency on one layer of 6-layer SDM. Under CUDA graphs, single-row page tables stay within 3% of native decode latency at low branch counts and add modest overhead at moderate concurrency as lookup traffic grows. Larger pages copy more rows and run out of memory alongside full copying at high concurrency, where single-row paging still fits. Generated decode kernels match hand-written GPU latency closely, while deferring overflow-flag polling removes per-step host synchronization and nearly halves single-row graph latency at long horizons (Figure 11b). Fused GPU fork-and-release keeps latency flat across tested private-state fractions because it copies only the fixed-size table on device as private pages grow, and host forks add dispatch overhead. Hash-table capacity also governs memory and latency. When delta hash tables are undersized relative to window writes, exceeding _C/_ 2 triggers compaction into private page tables and slows execution by 1.48 _×_ compared with a larger capacity. Sizing _C_ above window writes avoids compaction, preserves shared base tables, and cuts latency by 18% to 33%.

Figure 11: SDM decode, deferred polling, fork and release, and prefill microbenchmarks. Crosses mark OOM.

Figure 11d measures total chunkwise parallel prefill time. Eager PyTorch compact row remapping suffers launch overhead on short prompts because sorting, gathering, and scattering launch several small kernels. Capturing the sync-free pipeline into one CUDA graph removes those gaps. Graph replay takes 1.65 _×_ to 2.28 _×_ native prefill time while reusing unmodified chunkwise operators.

### 6.6 Compiler and Planner Analysis

Figures 12a and 12b report compiler code size and dense kernel fusion speedups. Separating model equations from storage templates keeps compiler effort additive. In Figure 12a, 284 lines of validation and generation code plus 17 lines of model rules produce 16 Triton kernels, and adding a family takes only a few lines. Because STATECAKE caches generated modules on disk by source hash, repeated serving runs skip Python lowering and Triton compilation. On dense logs, fusing appends and register-level folds keeps the state matrix in registers instead of reading and writing it in GPU memory on every folded token. Fusion speeds up median GDN steps by 1.29 _×_ and runs with frequent folds up to 4.87 _×_ . On Qwen3.5 and GLA replays, fusion reaches 1.55 _×_ speedup.

Figures 12c and 12d compare planner choices against the oracle layout on held-out workloads across memory budgets. Fixed layouts fail frequently because no single choice fits every branch count and sequence length. Page-table metadata overflows tight budgets on wide trees, hash tables add probe cost on narrow runs, and full copying exhausts memory on deep beams. Profiling trace locality and fitting per-GPU timing costs avoids memory failures in 379 of 380 sparse and all 51 dense scenarios. Mean latency overhead on feasible cases stays at 3.1% and 0.2%. Under deferred polling, slight page-table memory over-prediction on a handful of tight-budget boundary cases triggers hash-table fallbacks. Because deferred polling accelerates page tables more than hash tables, those boundary fallbacks widen mean overhead to 8.3% while typical feasible cases stay near zero. To test cross-model transfer on Qwen3.5 and GLA, we fit the planner to the other model’s replay and supply its beam tree. Across 32 memory-budget cases, STATECAKE matches the oracle layout or correctly reports infeasibility in 24 cases. In 28 cases, it either stays within 5% of oracle latency or correctly reports infeasibility. Three of the four cases outside 5% stem from the other model’s different beam tree, whereas on each model’s own tree STATECAKE predicts measured state exactly.

Figure 12: Compiler code size, dense fusion speedup, and planner accuracy. Labels give mean latency overhead.

## 7 Related Work

**KV-cache virtualization, tiering, and lossy compression.** PagedAttention [11] stores Transformer KV caches in pages for prefix sharing. Jenga [39] allocates blocks for layers with different embedding sizes, and ArborKV [8] uses the branch tree to guide eviction. Strata [35], DirectKV [22], and ECHO [16] optimize tiered caching and offloading on serving traces [34]. Lossy compression reduces KV memory by quantizing entries, as in KIVI [20] and KVQuant [10], or evicting tokens, as in H2O [40] and SnapKV [13]. Unlike append-only KV caches, fixed-size recurrent states overwrite buffers in place. STATECAKE shares state without quantization, and deployments can place sealed snapshots in slower tiers.

**Recurrent prefix caching and state I/O.** Serving engines such as vLLM [30], SGLang [26], and llama.cpp [21] store recurrent state in whole buffers. They copy whole buffers when reusing snapshots or quantize checkpoints to save space. Replay schemes including Tail-Replay [19], SuffixReplay [18], and LinearKV [17] instead save selected checkpoints and recompute intervening tokens. DeltaLog [14] and KVBuffer [43] buffer updates along a single sequence to reduce memory traffic rather than sharing branch trees. Marconi [23] and Sparse Prefix Caching [28] study admission and placement policies for hybrid checkpoints. Those policies can also govern sealed STATECAKE snapshots, which requests fork without prefix replay or full copying.

**Workload-specific branching kernels.** Recent dense kernels specialize in particular branching workloads over compact linear-attention matrices. OneLA [38] appends per-candidate transition logs for beam search, while Flide [12] shares prefill decision trees over whole-state session caches. STree [33], SpecLA [32], TreeWY [9], and ReplaySSM [15] verify speculative draft trees with triangular solves or rollback buffers. STATECAKE adds shared prefix folding to transition logs and manages both sparse row sharing and dense logs under one reference-counted version-tree API.

**State versioning and page overlays.** Hardware page overlays [25] track fine-grained deltas over coarse OS pages. STATECAKE tracks modified rows inside GPU kernels for gigabyte-scale sparse models [6, 41] using lock-free page tables and delta hash tables. Prior single-client state paging [2] migrates sparse states between GPU and host memory using single-level copy-on-write over a frozen base. In contrast, STATECAKE compiles versioned storage kernels and manages multi-level version trees across sparse and dense models with shared prefix folding and sync-free GPU forks.

**Deep learning compilers and kernel generation.** Tensor compilers such as Welder [27], Ladder [31], and MetaAttention [7] automate tile scheduling, layout selection, and attention operator fusion. Unbranched chunkwise prefill compilers [1] similarly optimize chunkwise prefill along a single recurrent sequence. Those compilers optimize operator execution, whereas STATECAKE generates GPU kernels that apply model update rules to each versioned storage layout. Faster intra-chunk schedules could also be used for STATECAKE’s prefill because compact row remapping calls the chunkwise operator on contiguous state.

## 8 Conclusion

We presented STATECAKE, a runtime and compiler for versioned recurrent state in branched LLM inference. Its core design versions state spatially by sharing inherited rows for sparse updates and temporally by logging per-token updates into shared checkpoints for dense updates. Inside preallocated GPU memory pools, STATECAKE manages multi-level version trees without per-step CPU-GPU synchronization and runs unmodified chunkwise prefill via compact row remapping. Its compiler generates specialized Triton kernels from short model update rules, and a calibrated planner picks the layout with the lowest predicted latency that fits GPU memory. On SDM, STATECAKE cuts peak branch-state memory up to 152 _×_ versus full copying in beams and 32.5 _×_ versus single-level copy-on-write in sampling with bitwise-exact outputs. On GDN beams, it cuts state memory up to 5.8 _×_ versus full copying and OneLA. It also serves Qwen3.5 and GLA at or below native per-token latency.

## References

- [1] Anonymous Authors. Compiled chunk-wise WY operators for dense linear-attention recurrences, 2027. Manuscript under review.
- [2] Anonymous Authors. Memory-virtualized state management for long-horizon recurrent language models, 2027. Manuscript under review.
- [3] Zhuohang Bian, Songhan Huang, Zhuoran Li, Feiyang Wu, Chengkai Sheng, Teng Ma, Yun Liang, and Youwei Zhuo. TokenSimV3: Full-stack simulation for agentic LLM serving and hardware-software co-design. _arXiv preprint arXiv:2611.35704_ , 2026.
- [4] Zhuohang Bian, Feiyang Wu, Zhuoran Li, Teng Ma, and Youwei Zhuo. TokenCake: A KV-Cache-centric serving framework for LLM-based multi-agent applications. In _Proceedings of the 22nd European Conference on Computer Systems_ , EuroSys ’27, New York, NY, USA, 2027. Association for Computing Machinery. DOI: 10.1145/3842654.3848547.
- [5] Zhuohang Bian, Feiyang Wu, Chengrui Zhang, Hangcheng Dong, Yun Liang, and Youwei Zhuo. TokenDance: Scaling multi-agent LLM serving via collective KV cache sharing. _arXiv preprint arXiv:2604.03143_ , 2026.
- [6] Loïc Cabannes, Pierre-Emmanuel Mazaré, Ilze Amanda Auzina, Théo Le Pendeven, Gergely Szilvasy, Matthijs Douze, Maria Lomeli, Justin Carpentier, Gabriel Synnaeve, and Hervé Jégou. Sparse delta memory: Scaling the state of linear RNNs through sparsity. _arXiv preprint arXiv:2607.07386_ , 2026.
- [7] Feiyang Chen, Yu Cheng, Lei Wang, Yuqing Xia, Ziming Miao, Lingxiao Ma, Fan Yang, Jilong Xue, Zhi Yang, Mao Yang, Xingda Wei, and Haibo Chen. MetaAttention: A unified and performant attention framework across hardware backends. In _Proceedings of the 31st ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP)_ , 2026. DOI: 10.1145/3774934.3786444.
- [8] Yeqiu Chen, Ziyan Liu, Zhenxin Huang, Runquan Gui, Hong Wang, and Lei Liu. ArborKV: Structure-aware KV cache management for scaling tree-based LLM reasoning. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_ , 2026. arXiv:2605.22106.
- [9] Sneha Murthy Ghantasala. TreeWY: Speculative verification for gated DeltaNet hybrids. _arXiv preprint arXiv:2608.20961_ , 2026.
- [10] Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. KVQuant: Towards 10 million context length LLM inference with KV cache quantization. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.
- [11] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_ , 2023.
- [12] Bobo Li, Jiajia Song, Hao Fei, Wynne Hsu, and Mong Li Lee. Flide: Accelerating decision inference with exact state forking. _arXiv preprint arXiv:2610.42148_ , 2026.
- [13] Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and Deming Chen. SnapKV: LLM knows what you are looking for before generation. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.
- [14] Junqing Lin, Jingwei Sun, and Guangzhong Sun. DeltaLog: Deferred materialization of recurrent states for linear attention decoding. _arXiv preprint arXiv:2608.15533_ , 2026.
- [15] Ze-Wei Liou, Harris Nover, Amey Naik, Andrii Skliar, Igor Shovkun, Ido Shahaf, and Tri Dao. ReplaySSM: Cache SSM inputs, not state. _arXiv preprint arXiv:2610.13778_ , 2026.
- [16] Guangda Liu, Wenhao Chen, Chengwei Li, Zhenyu Ning, Jing Lin, Yiwu Yao, Quan Chen, Shixuan Sun, Jieru Zhao, and Minyi Guo. ECHO: Efficient KV cache offloading with lossless prefetching for serving native sparse attention LLMs. In _Proceedings of the 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2026.
- [17] Yirui Liu, Ruoling Qi, Longwen Wang, Xuaner Wu, Jian Chen, Yuxin Jin, Jiawei Shao, and Xuelong Li. LinearKV: One cached state suffices for position-independent caching in hybrid LLMs. _arXiv preprint arXiv:2608.11231_ , 2026.
- [18] Yirui Liu, Ruoling Qi, Xuaner Wu, Yuxin Jin, Jian Chen, Penghang Liu, Yafei Huang, Jiawei Shao, and Xuelong Li. Just let linear states forget the distant past: Prefix caching via suffix replay for hybrid LLMs. _arXiv preprint arXiv:2609.33477_ , 2026.
- [19] Yirui Liu, Ruoling Qi, Xuaner Wu, Penghang Liu, and Jian Chen. Tail-replay: Escaping the curse of linear attention in prefix caching for hybrid LLMs. _arXiv preprint arXiv:2608.30310_ , 2026.
- [20] Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. KIVI: A tuning-free asymmetric 2bit quantization for KV cache. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , 2024.
- [21] llama.cpp Contributors. llama.cpp recurrent memory management. Release b12683 (commit 4af4bb6d), https://github.com/ggml-org/llama.cpp/blob/b12683/src/llama-memory-recurrent.cpp, 2026.
- [22] Shutian Luo and Haiying Shen. No buffer, no bottleneck: Efficient zero-copy KV cache offloading for long-context LLMs. In _Proceedings of the 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2026.
- [23] Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, and Ravi Netravali. Marconi: Prefix caching for the era of hybrid LLMs. In _Proceedings of Machine Learning and Systems (MLSys)_ , 2025. arXiv:2411.19379.
- [24] Mathieu Ravaut, Shafiq Joty, and Nancy Chen. SummaReranker: A multi-task mixture-of-experts re-ranking framework for abstractive summarization. In _Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (ACL)_ , pages 4504–4524, 2022.
- [25] Vivek Seshadri, Gennady Pekhimenko, Olatunji Ruwase, Onur Mutlu, Phillip B. Gibbons, Michael A. Kozuch, Todd C. Mowry, and Trishul Chilimbi. Page overlays: An enhanced virtual memory framework to enable fine-grained memory management. In _Proceedings of the 42nd International Symposium on Computer Architecture (ISCA)_ , 2015.
- [26] SGLang Contributors. SGLang unified radix cache and Int8 checkpoint store. Release v0.5.23 (commit 297e54fd), https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/unified_radix_cache.py and https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/mem_cache/mamba_checkpoint_pool.py, 2026.
- [27] Yining Shi, Zhi Yang, Jilong Xue, Lingxiao Ma, Yuqing Xia, Ziming Miao, Yuxiao Guo, Fan Yang, and Lidong Zhou. Welder: Scheduling deep learning memory access via tile-graph. In _Proceedings of the 17th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2023.
- [28] Mikhail Shirokikh and Sergey Nikolenko. Sparse prefix caching for hybrid and recurrent LLM serving. _arXiv preprint arXiv:2605.05219_ , 2026.
- [29] Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. Scaling LLM test-time compute optimally can be more effective than scaling parameters for reasoning. In _International Conference on Learning Representations (ICLR)_ , 2025.
- [30] vLLM Contributors. vLLM mamba manager and hybrid block allocator. Release v0.34.0 (commit 62d4bc3c), https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/single_type_kv_cache_manager.py, 2026.
- [31] Lei Wang, Lingxiao Ma, Shijie Cao, Quanlu Zhang, Jilong Xue, Yining Shi, Ningxin Zheng, Ziming Miao, Fan Yang, Ting Cao, Yuqing Yang, and Mao Yang. Ladder: Enabling efficient low-precision deep learning computing through hardware-aware tensor transformation. In _Proceedings of the 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2024.
- [32] Zhibin Wang, Xuying Han, Zhaohua Yang, Fuliang Liu, Xue Li, Rong Gu, Sheng Zhong, and Chen Tian. SpecLA: Efficient speculative decoding for linear-attention models. _arXiv preprint arXiv:2607.16673_ , 2026.
- [33] Yangchao Wu, Zongyue Qin, Alex Wong, and Stefano Soatto. STree: Speculative tree decoding for hybrid state space models. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025. arXiv:2505.14969.
- [34] Yuxing Xiang, Xue Li, Kun Qian, Yan Zhang, Wenyuan Yu, Ennan Zhai, Xin Jin, and Jingren Zhou. ServeGen: Workload characterization and generation of large language model serving in production. In _Proceedings of the 23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI)_ , 2026. arXiv:2505.09999.
- [35] Zhiqiang Xie, Ziyi Xu, Mark Zhao, Yuwei An, Vikram Sharma Mailthody, Scott Mahlke, Michael Garland, and Christos Kozyrakis. Strata: Hierarchical context caching for long context language model serving. In _Proceedings of the 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2026.
- [36] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving Mamba2 with delta rule. In _International Conference on Learning Representations (ICLR)_ , 2025.
- [37] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , 2024.
- [38] Xiangrui Yang, Cheng Peng, Yunfeng Zhao, Liang Zeng, Ao Hu, Jiawei Yang, Shengzhe Wang, Jingshan Lv, Xiao Liang, Chen Yang, Jiaqiang Liu, and Yiming Qiu. OneLA: Scaling linear-attention decoding to large beams in generative recommendation. _arXiv preprint arXiv:2609.12399_ , 2026.
- [39] Chen Zhang, Kuntai Du, Shu Liu, Woosuk Kwon, Xiangxi Mo, Yufeng Wang, Xiaoxuan Liu, Kaichao You, Zhuohan Li, Mingsheng Long, Jidong Zhai, Joseph Gonzalez, and Ion Stoica. Jenga: Effective memory management for serving LLM with heterogeneity. In _Proceedings of the 31st Symposium on Operating Systems Principles (SOSP)_ , 2025. arXiv:2503.18292.
- [40] Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen, Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong Tian, Christopher Ré, Clark W. Barrett, Zhangyang Wang, and Beidi Chen. H2O: Heavy-hitter oracle for efficient generative inference of large language models. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2023.
- [41] Tianyu Zhao and Llion Jones. Fast-weight product key memory. In _Continual Adaptation at Scale: Towards Sustainable AI (CATS), an ICML 2026 workshop_ , 2026. arXiv:2601.00671.
- [42] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems (NeurIPS)_ , volume 37, 2024.
- [43] Longwei Zou and Lin Zhong. KVBuffer: IO-aware serving for linear attention. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2026. arXiv:2605.19049.
