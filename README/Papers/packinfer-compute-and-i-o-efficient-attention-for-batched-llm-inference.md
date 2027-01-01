# PackInfer: Compute- and I/O-Efficient Attention for Batched LLM Inference

> **Paper metadata**
>
> - **Authors:** Rui Ning, Wei Zhang, Fan Lai
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-02-03
> - **Identifier:** arXiv:2602.06072v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2602.06072v1)
> - **Ingest source:** `README/Papers/pdfs/packinfer-compute-and-i-o-efficient-attention-for-batched-llm-inference.pdf` ([PDF](https://arxiv.org/pdf/2602.06072))
> - **Source SHA-256:** `ae9d994282ccfd3657c6497ae1dd72d46d391fc2e8915f84442aac95ef0a0b8f`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2602.06072v1) — panel captions for Figures 5, 6, 7, 8; HTML SHA-256 `d288eb9354ca6a5ca3b8267bd319e033d85648d359b385ed0bb7a43a34882aad`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — Compare prefix locality with readiness, load balance and latency constraints.
- [MemServe: Flexible Mem Pool for Building Disaggregated LLM Serving with Caching](./memserve-flexible-mem-pool-for-building-disaggregated-llm-serving-with-caching.md) — Compare prefix locality with readiness, load balance and latency constraints.
- **Papers:** [Runtime-Certified Bounded-Error Quantized Attention](./2026-calver-runtime-certified-bounded-error-quantized-attention.md) — cites this paper (arXiv:2602.06072)

---

# PackInfer: Compute- and I/O-Efficient Attention for Batched LLM Inference

Rui Ning<sup>1 *</sup>, Wei Zhang<sup>2 *</sup>, Fan Lai<sup>2 †</sup>

*Equal contribution. †Corresponding author. <sup>1</sup>Nanjing University, Nanjing, China <sup>2</sup>Siebel Center for Computer Science, University of Illinois Urbana-Champaign, Urbana, IL, USA. Correspondence to: Fan Lai <fanlai@illinois.edu>.

## Abstract

Attention efficiency is critical to large language model (LLM) inference. While prior advances optimize attention execution for individual requests (e.g., FlashAttention), production LLM serving relies on batching requests with highly heterogeneous sequence lengths for high serving throughput. This mismatch induces severe computation and I/O imbalance, exacerbates stragglers, and underutilizes GPU resources. We present _PackInfer_, a kernel-level attention framework that enables compute- and I/O-aware execution for heterogeneous batched inference. _PackInfer_ orchestrates batched requests into load-balanced execution groups, effectively saturating GPU utilization by packing multiple requests into unified kernel launches. By constructing attention kernels directly over packed query-key regions, _PackInfer_ eliminates redundant computation and balances thread-block execution. It then incorporates I/O-aware grouping that co-locates shared-prefix requests and reorganizes KV caches into group-contiguous layouts, reducing memory fragmentation and redundant data movement as generation evolves. Evaluations on real-world workloads show that _PackInfer_ reduces inference latency by 13.0-20.1%, and improves throughput by 20% compared to the state-of-the-art FlashAttention.

## 1. Introduction

Transformer-based models form the foundation of today’s large language models (LLMs), with the attention layer serving as the backbone for modeling cross-token dependencies (Vaswani et al., 2017; Brown et al., 2020; DeepSeek Team et al., 2025). Improving the computational and memory efficiency of attention has therefore been the key. FlashAttention (Dao et al., 2022) reduces memory footprint by fusing kernels and recomputing intermediate results on the fly. Subsequent work further improves efficiency by exploiting structural properties of attention, including sparsity (Yuan et al., 2025; Xiao et al., 2025) and KV cache sharing mechanisms (Shazeer, 2019; Ainslie et al., 2023). These techniques significantly improve the efficiency of attention execution for individual requests.

However, practical serving systems routinely batch requests to maximize throughput under latency constraints (Kwon et al., 2023; Zheng et al., 2024). In such settings, requests exhibit highly heterogeneous sequence lengths: many interactive queries contain only tens of tokens, while long-context requests coexist within the same batch. To enable batch execution, existing systems pad sequences to block sizes, forming structured inputs for attention kernels (Kwon et al., 2023; Dao et al., 2022). The heterogeneous input lengths naturally lead to imbalanced workloads across thread blocks, wasted computation cycles, and straggler effects that slow down both prefilling and decoding steps.

Existing advances, such as Flash Decoding (Dao et al., 2023) and Chunked-prefill (Agrawal et al.), mitigate stragglers by splitting long requests into fixed-size chunks, enabling schedulers to interleave more uniform units of work. Despite these improvements, they remain fundamentally limited in three respects. First, execution often operates on padded blocks, wasting both computation and I/O bandwidth. Second, sequence partitioning is driven primarily by computation granularity (Zhao et al., 2024), without jointly considering memory access efficiency (e.g., for prefix or KV sharing), which limits overall performance gains. Third, chunking is applied at the granularity of individual requests and fails to exploit batch-level optimization opportunities, particularly under heterogeneous input lengths.

This paper introduces _PackInfer_, a kernel-level optimization that addresses imbalanced computation and memory access arising from batching requests with heterogeneous input lengths. By rebalancing attention execution across both compute and memory dimensions, _PackInfer_ improves GPU utilization and reduces both time-to-first-token (TTFT) and time-between-tokens (TBT) inference latency. _PackInfer_ integrates with existing LLM serving stacks, such as vLLM (Kwon et al., 2023) and FlashAttention (Dao et al., 2022), requiring only a few lines of API-level changes, and generalizes across a wide range of transformer models.

_PackInfer_ addresses the aforementioned limitations through a computation- and I/O-aware packing design. It packs heterogeneous requests into length-balanced groups that enable balanced kernel computation: short requests are grouped together to avoid wasted computation, while long requests are partitioned across multiple groups, with their outputs later merged in a lossless manner consistent with FlashAttention semantics. _PackInfer_ further adaptively determines the number of groups to maximize end-to-end efficiency under varying workload characteristics. This packing strategy balances GPU thread-block execution, mitigating stragglers and improving overall utilization.

Beyond computation, _PackInfer_ jointly orchestrates the physical layout of the KV cache to ensure contiguous memory access, effectively eliminating memory fragmentation. In the presence of KV cache dependencies (e.g., prefix sharing), _PackInfer_ incorporates memory locality into the grouping decisions, thereby preserving data reuse while maintaining balanced execution.

In summary, this paper makes the following contributions:

- We identify execution imbalance as a fundamental inefficiency in batched LLM inference with heterogeneous input lengths, explaining the prevalence of stragglers and poor GPU utilization in practical serving (§2.2).

- We propose _PackInfer_, a novel kernel-level inference framework built on computation- and I/O-aware token packing. _PackInfer_ transforms irregular batches into dense and balanced kernel executions, enabling lossless attention without altering model architectures (§3).

- We evaluate _PackInfer_ on a wide range of real-world inference workloads and models. The results show that _PackInfer_ improves system throughput by 13.0–20.1% and reduces end-to-end latency by 20% compared to the state-of-the-art FlashAttention (§4).

## 2. Background and Motivation

### 2.1. LLM Inference Execution

LLM inference consists of two distinct phases: _prefilling_ and _decoding_. Prefilling processes the entire input prompt to generate the initial KV cache, determining the Time-to-First-Token (TTFT). Since it processes all prompt tokens in parallel, prefilling is often compute-intensive (Yu et al., 2022; Aminabadi et al., 2022). In contrast, decoding generates tokens autoregressively: each step produces a single token while reading the entire accumulated KV cache, dictating the time-between-token (TBT). As a result, decoding exhibits low arithmetic intensity and is inherently memory-bound, making it sensitive to memory bandwidth and access efficiency (Zhong et al., 2024; Kwon et al., 2023).

_Figure 1._ Heterogeneity reduces GPU utilization.

| Metric | Min | Max |
|---|---|---|
| SM Active Cycles | 39,886 | 1,433,315 |
| SMSP Active Cycles | 37,662 | 1,457,540 |
| L1 Active Cycles | 39,886 | 1,433,315 |

_Table 1._ Context length imbalance introduces severe tail effects.

At the hardware level, GPU kernels execute attention by partitioning the workload into thread blocks (CTAs) that perform tiled matrix–vector or matrix–matrix operations. Each CTA is scheduled on a Streaming Multiprocessor (SM) and orchestrates data movement between high-bandwidth memory (HBM) and fast on-chip SRAM (shared memory). To maximize hardware utilization, state-of-the-art attention kernels, most notably the FlashAttention family (Dao et al., 2022; Dao, 2024), employ tiling and selective recomputation to keep intermediate results in SRAM, thereby avoiding the $O(n^2)$ HBM access bottleneck of naive attention.

### 2.2. Motivations

**Batch Execution under Heterogeneity Amplifies Latency.** Batching is the dominant execution mode in production LLM serving to maximize throughput, yet batched requests often exhibit heterogeneous input lengths. Figure 1 reports batch execution results on the Alpaca dataset using the Llama3.1-8B (Grattafiori et al., 2024) model. We compare realistic heterogeneous batches against a hypothetical homogeneous baseline, where all requests have identical lengths, while the total number of input tokens per batch is the same as in the heterogeneous setting. Under heterogeneous batching, we observe a significant increase in prefilling latency; similar trends are also observed for per-step decoding latency. First, fixed-size tiling (e.g., 128 × 128) forces shorter requests to execute full matrix multiplications even when most tile elements are masked. Second, the rigid mapping between CTAs and tiles causes resource stranding. Since each tile, even those containing a single token, occupies an entire CTA, short requests overclaim hardware resources (e.g., register memory).

**Workload Imbalance and Stragglers.** Beyond inefficiencies within individual requests, heterogeneity introduces severe temporal imbalance across GPU SMs. Because CTA allocation scales with sequence length, longer requests generate disproportionately more tiles and dominate kernel execution time. As shown in Table 1, this imbalance leads to a pronounced _straggler effect_: SMs assigned to short-context requests complete early and remain idle, while those processing long-context requests form the critical path. As hardware-level thread-block scheduling is tied to request-aligned tile grids, existing advances lack cross-request flexibility prevents dynamic load redistribution at the kernel level, leaving idle SM resources unable to assist straggling workloads and amplifying tail latency.

_Figure 2. PackInfer_ overview. It adaptively packs requests of heterogeneous input lengths into computation and I/O load-balanced groups.

## 3. _PackInfer_ Design

To enable efficient batch execution under heterogeneous LLM inference workloads, we introduce _PackInfer_, a kernel-level packing framework that selectively groups requests into balanced execution units while preserving lossless attention semantics. _PackInfer_ explicitly accounts for I/O locality and prefix sharing, reducing memory footprint and kernel launch overhead, and applies to both the prefilling and decoding phases of transformer inference. For clarity, the remainder of this paper focuses on the attention layer, which involves both computational and memory inefficiencies.

**Overview.** As illustrated in Figure 2, _PackInfer_ comprises two tightly integrated components: _packed computation_ (§3.1) and _packed I/O_ (§3.2). Upon request arrival, _PackInfer_ analyzes the effective sequence lengths and KV access patterns of concurrent requests and groups them into load-balanced execution units subject to kernel capacity and memory constraints. These grouping decisions are further refined to account for shared KV regions (e.g., prefix sharing), explicitly grouping requests to minimize redundant memory traffic. Given the resulting groups, _PackInfer_ instantiates attention kernels whose execution domains are constructed directly from the union of valid query–key regions across requests, rather than from padded, per-request–aligned tiles. In parallel, _PackInfer_ reorganizes KV caches into group-specific, contiguous memory layouts that align with the packed execution domains, enabling memory coalescing.

Designing these components jointly is non-trivial. First, heterogeneous request lengths induce highly irregular execution loads, complicating the construction of compact yet correct group-level kernel execution domains. Second, inter-request dependencies, such as KV cache sharing in prefix sharing, introduce I/O coupling, making it challenging to maintain contiguous memory layouts without incurring excessive data movement or synchronization overhead. Third, these challenges evolve dynamically as generation progresses and new tokens are produced. We describe how _PackInfer_ addresses these challenges.

### 3.1. Packed Computation

In modern attention kernels (e.g., FlashAttention), the computation space is discretized into fixed-size tiles of dimension $T \times T$ to optimize for SRAM residency and coalesced memory access. Under conventional batching, each request $i$ with effective sequence length $L_i$ is assigned a dedicated computation region aligned to this tile size $T$, resulting in a per-request utilization $\eta_i = \frac{L_i^2}{T^2}$, where the $L_i^2$ term reflects the quadratic complexity of self-attention. In practice, the tile size $T$ is fixed to hardware-aligned thresholds (typically 128 or 256) to ensure efficient memory coalescing and high utilization of GPU tensor cores.

However, real-world inference workloads exhibit highly skewed, long-tailed sequence length distributions. As shown in Figure 3, more than 60% of requests have input lengths shorter than 128 tokens. When $L_i \ll T$, a large fraction of each $T \times T$ tile is occupied by padding or masked elements, leading to wasted memory bandwidth and idle compute cycles.

_Figure 3._ Real-world inference workloads exhibit highly heterogeneous request lengths, with many shorter than 128 tokens.

To maximize hardware occupancy, _PackInfer_ partitions requests in a batch $R$ into $G$ disjoint packed groups $\{S_1, \ldots, S_G\}$, where each group is executed by a single kernel invocation. For a packed group $S_g$, the collective utilization $\eta(S_g)$ is defined as the ratio between the effective computation contributed by all requests in the group and the total tiled capacity:

$$\eta(S_g) = \frac{\sum_{i \in S_g} L_i^2}{T^2} \quad \Rightarrow \quad \eta_{\text{batch}} = \frac{\sum_{i=1}^{N} L_i^2}{G \cdot T^2}. \tag{1}$$

Compared to naive execution, where each request is assigned its own kernel invocation ($G = N$), packing reduces the total tiled capacity $G \cdot T^2$ by co-locating multiple requests within a single kernel of size $T$. Notably, while the aggregate utilization in the formula above is determined by the number of groups $G$, it is invariant to the specific distribution of requests within those groups. To further unlock hardware potential, we must look beyond intra-kernel packing and further address the heterogeneity.

**Inter-group Workload Balancing** While packing maximizes intra-kernel efficiency, GPU execution can suffer from bubbles if the workloads $L(S_g) = \sum_{i \in S_g} L_i$ are highly heterogeneous across groups. Specifically, SMs assigned to groups with smaller aggregate lengths will finish their execution early, but remain idle until the longest group wave reaches its synchronization barrier.

To mitigate such imbalance, we first define a group $S_g$ as feasible if it satisfies the kernel’s capacity and system memory constraints:

$$\Phi(S_g) \triangleq \left( \sum_{i \in S_g} L_i \le C \right) \wedge \left( M(S_g) \le M_{\max} \right) \tag{2}$$

where $C$ denotes the maximum total token length per group, decided by profiling and latency requirements, and $M(S_g)$ accounts for the KV cache and required workspace buffers. Under these constraints, the grouping objective can be formulated as minimizing the discrepancy in total lengths across groups:

$$\min_{\{S_g\}} \left| \max_g L(S_g) - \min_g L(S_g) \right| \quad \text{s.t.} \quad \Phi(S_g) = \text{True}, \forall g \tag{3}$$

The partitioning problem is a variant of the NP-hard bin-packing problem (Zhang et al., 2025c), where finding a global optimum in real-time decoding is computationally prohibitive, especially for online serving deployments.

To solve this problem efficiently at runtime, we employ a lightweight greedy grouping algorithm (Algorithm 1). Given the incoming requests and the group capacity $C$, _PackInfer_ first estimates the target number of groups based on the aggregate request length to encourage balanced workloads across groups (Line 1). The requests are then sorted in descending order of effective length $L_i$ (Line 3). We iteratively assign each request to the group $S_{g^*}$ with the current minimum cumulative length $L(S_{g^*})$, provided that the feasibility constraint $\Phi(S_{g^*} \cup \{i\})$ is satisfied (Lines 5-6). If the constraint is violated, a new group is initialized to accommodate the request (Lines 7-8). This strategy transforms heterogeneous workloads into homogeneous execution groups, synchronizing the completion times of concurrent hardware streams and maximizing the global hardware duty cycle.

```
Algorithm 1 Packed Computation and I/O Scheduling
Input: Set of requests R, Group capacity C from profiling, Paged KV Cache Mpaged
Output: Grouped partitions {Sg}, Contiguous buffers {Bg}, and Offset tables {Og}.

// Part 1: Inter-group Workload Balancing
1  Ltotal ← Σ_{i∈R} Li, G ← ⌈Ltotal/C⌉
2  Initialize G groups {S1, . . . , SG} and their cumulative lengths L(Sg) ← 0
3  Sort R in descending order of effective length Li
4  foreach request i ∈ R do
     // Find the least loaded group
5    g∗ ← arg min_g L(Sg)
     if Φ(Sg∗ ∪ {i}) = True then
6      Sg∗ ← Sg∗ ∪ {i}, L(Sg∗) ← L(Sg∗) + Li
7    else
8      SG+1 ← {i}, G ← G + 1

// Part 2: Packed I/O Layout Preparation
9  foreach group Sg ∈ {S1, . . . , SG} do
     // Identify shared prefixes P and associated suffixes Q
10   {(Pk, {Qi,k})} ← TriePartition(Sg), ∆ ← 0
11   foreach prefix Pk and its suffix set {Qi,k} do
12     Copy(Mpaged[Pk] → Bg)
13     ∆prefix ← ∆, ∆ ← ∆ + LPk
14     foreach suffix Qi ∈ {Qi,k} do
15       Copy(Mpaged[Qi] → Bg)
16       Og[i] ← (∆prefix, LPk, ∆, LQi)
17       ∆ ← ∆ + LQi
18 return {Sg, Bg, Og}
```

**Adaptive Grouping.** The effectiveness of the grouping algorithm depends on the group capacity $C$, defined as the maximum total token length of a group that sustains high hardware efficiency for a given GPU and kernel configuration. Because the computational cost of attention depends only on sequence length rather than request content, $C$ can be determined through lightweight profiling.

We first perform offline profiling over a range of group sequence lengths to identify capacity thresholds that achieve near-peak efficiency. To adapt to workload shifts (e.g., changes in input length distributions), _PackInfer_ further refines $C$ using online profiling driven by lightweight runtime signals such as observed latency and throughput. This online profiling incurs negligible overhead: each decoding step naturally yields one performance sample, allowing the impact of different group capacities to be explored within a few dozen decoding steps and amortized across millions of daily inference requests.

Although the initial greedy assignment minimizes inter-group workload variance, residual imbalance can accumulate as requests generate new tokens during decoding. To prevent workload divergence, _PackInfer_ selectively triggers regrouping based on observed drift. We define the per-step drift as $\Delta L = |\max_g L(S_g) - \min_g L(S_g)|$, and trigger regrouping when the cumulative imbalance over $t$ decoding steps exceeds a fraction of the group capacity:

$$t \cdot \Delta L \ge \frac{C}{2} \tag{4}$$

The threshold $C/2$ balances regrouping overhead against recovered utilization. At this point, the aggregate execution bubbles induced by inter-group imbalance approach half of a full execution unit, equivalent to the bubble degree of creating a new group, and thus making regrouping more beneficial as we will continue generating more tokens. In practice, since the group capacity $C$ (e.g., 8192 tokens) is typically much larger than the per-step token growth of individual requests, this condition is reached only every 20–40 decoding steps, maintaining high hardware efficiency with minimal regrouping overhead (§4.2).

### 3.2. Packed IO

While packed computation enhances compute utilization, the memory often becomes another bottleneck due to fragmented access and redundant data movement, especially for the decoding stage or prefix sharing. To address this, we design a packed I/O strategy, which streamlines memory layouts and leverages data locality.

**Prefix-Aware Grouping and Reuse.** In practical workloads, many requests share common prompt prefixes, such as system prompts or conversational histories. While existing advances (Zheng et al., 2024) enable prefix sharing via physical memory mapping, they treat requests in a batch independently at the kernel level. This means the prefix KV cache must be fetched into registers or Shared Memory multiple times, leading to avoidable memory contention and cache thrashing when multiple warps compete for the same cache lines simultaneously.

We observe that prefix sharing can be naturally integrated into the _PackInfer_ framework by representing the requests within a group $S_g$ as a shared prefix tree $T_g$. By traversing $T_g$, we identify the set of unique common prefixes $\{P_k\}$ and their corresponding suffix sets $\{Q_{i,k}\}$ (Line 10). We then reorganize the physical KV cache into a prefix-first layout, where shared segments are stored once and followed by their respective suffixes (Fig 4). Formally, the total I/O volume $M(S_g)$ for fetching the KV cache is reduced from the naive sum $\sum_{i \in S_g} (L_{P_i} + L_{Q_i})$ to:

$$M(S_g) = \sum_{P_k \in \text{Prefixes}(T_g)} \left( L_{P_k} + \sum_{Q_{i,k} \in \text{Suffixes}(P_k)} L_{Q_{i,k}} \right) \tag{5}$$

Importantly, integrating prefix sharing at the kernel level maintains the integrity of our inter-group balancing strategy. During the partitioning phase, we redefines a request’s effective contribution to a group based on its unique suffix length relative to that group’s existing prefixes, i.e., $\hat{L}_i = L_i - L^{g}_{\text{shared},i}$ if the request is assigned to group $g$, which our greedy grouping algorithm will automatically support in packing (Line 3-Line 8). Additionally, the total workload of a group is no longer a naive sum but is calculated by deducting the redundant prefix lengths, ensuring the group capacity $C$ is utilized only by unique token data.

_Figure 4._ Contiguous Memory Consolidation in _PackInfer_. _PackInfer_ re-aligns scattered KV cache blocks into a unified, high-density buffer to maximize I/O throughput. A pre-allocated headroom is reserved for each request to accommodate future tokens.

**Contiguous Memory Consolidation** Recent advances such as PagedAttention (Kwon et al., 2023) optimize KV cache management by partitioning memory into non-contiguous blocks, effectively reducing external fragmentation and supporting dynamic sequence growth. While effective for standalone requests, this design introduces significant overhead under packed execution. When a single kernel concurrently indexes KV blocks across multiple heterogeneous requests, the fragmented layout induces irregular memory access patterns, leading to poor bandwidth utilization and increased SM overhead due to divergent address translation and pointer chasing across request groups.

To address this inefficiency, _PackInfer_ introduces a contiguous memory consolidation phase prior to kernel invocation. This phase gathers active KV cache entries from disjoint pages and compacts them into a unified, high-density memory buffer aligned with the packed execution domain. Beyond simple data movement, the consolidation process eliminates internal fragmentation by copying only valid token states into the workspace (Lines 12–17). To amortize consolidation cost across decoding steps, we employ a proactive allocation strategy with a suffix headroom parameter $\delta$. For each request $Q_i$, the allocated memory size is $M(Q_i) = L_{Q_i} + \delta$. which reserves space for future token generation and allows multiple decoding iterations to proceed without triggering re-alignment. By transforming sparse, padding-heavy accesses into dense, contiguous memory streams, _PackInfer_ improves memory coalescing, maximizes effective bandwidth utilization, and significantly reduces I/O pressure during packed execution.

## 4. Experiment

### 4.1. Experiment setup

We implement _PackInfer_ as a modular library consisting of approximately 1,000 lines of highly optimized CUDA and C++ kernels. The core is encapsulated within a drop-in replacement for the standard FlashAttention API, ensuring broad applicability and ease of integration. We show this versatility by integrating _PackInfer_ with Nano-vLLM (GeeeekExplorer, 2024), a streamlined version of the vLLM inference engine supporting diverse existing serving frameworks.

**Testbed and Workloads.** We conduct experiments on a single NVIDIA A100 GPU with 40 GB memory by default, and extend to 4 × A100 GPUs for distributed evaluations. We further validate the robustness of _PackInfer_ across different hardware platforms, including NVIDIA H200 and A40 GPUs. We evaluate _PackInfer_ using three representative LLMs, Qwen3-4B (Team, 2025), Mistral-7B (Jiang et al., 2023), and Qwen3-30B-A3B (MoE) variants, under three real-world request traces: Alpaca (instruction-following), LMSYS (realistic ChatGPT workloads), and Text2SQL (query generation). Each workload contains between 7,000 and 200,000 prompts. Requests are scheduled using the default vLLM scheduling policy, first-come-first-served (FCFS), across all settings.

_Figure 5. PackInfer_ improves time-to-last-token (TTLT) latency.

(a) Mistral-7B TTLT latency.

(b) Qwen3-4B TTLT latency.

**Baselines.** We compare _PackInfer_ against state-of-the-art attention execution approaches, including FlashAttention (Dao, 2024), and Prepack (Zhao et al., 2024), a recent KV-cache reordering advance that improves memory layout without modifying the attention kernel.

**Metrics.** We adopt standard LLM serving metrics that capture both user-facing latency and hardware efficiency. Latency metrics include time-to-first-token (TTFT), time-between-token (TBT), and total time-to-last-token (TTLT). We also report GPU utilization metrics such as SM occupancy and memory bandwidth. All metrics are computed over the full trace using identical inference parameters.

Results are averaged over five independent runs.

### 4.2. End-to-End Performance

**_PackInfer_ improves serving latency.** Figure 5 and Figure 6 show that _PackInfer_ achieves substantial latency reductions, improving TBT by 13.0–20.1% and total TTLT by 3.8–20.2%. Table 2 further shows that _PackInfer_ reduces TTFT latency by up to 18.6% compared to the state-of-the-art FlashAttention baseline, without introducing additional overhead in existing deployments. These gains primarily stem from mitigating I/O bottlenecks and packing attention computation to reduce kernel-level stragglers, thereby improving execution balance across GPU SMs. As shown in Figure 7, this efficiency gain persists on MoE-based models, confirming _PackInfer_'s generalized speedups across model architectures and sizes.

_Figure 6. PackInfer_ improves time-between-tokens (TBT) latency.

(a) Mistral-7B TBT latency.

(b) Qwen3-4B TBT latency.

**_PackInfer_ improves serving throughput.** Figure 8 reports that compared to FlashAttention, _PackInfer_ delivers 9.3–24.9% higher token throughput. The advantage of _PackInfer_ scales with the degree of workload heterogeneity, as our design minimizes memory access overheads and maximizes computational occupancy through request packing.

_Figure 7. PackInfer_ improves serving performance for MoE model.

(a) Qwen3-30B-A3B TBT.

(b) Qwen3-30B-A3B Throughput.

_Table 2._ _PackInfer_ achieves better time-to-first-token (TTFT) latency (ms) across datasets and backends.

| Dataset | Backend | Qwen3-4B Avg | Qwen3-4B P99 | Mistral-7B Avg | Mistral-7B P99 |
|---|---|---|---|---|---|
| Alpaca | Prepack | 96.7 | 1158.3 | 94.6 | 1118.7 |
|  | Flash Attn | 75.3 | 506.4 | 93.8 | 535.6 |
|  | PackInfer | 61.4 | 497.3 | 79.9 | 482.1 |
| LMSYS | Prepack | 426.0 | 4834.0 | 397.3 | 3836.3 |
|  | Flash Attn | 252.9 | 761.2 | 327.8 | 823.6 |
|  | PackInfer | 247.1 | 750.8 | 324.5 | 815.2 |
| Text2SQL | Prepack | 125.3 | 1173.3 | 157.7 | 1175.0 |
|  | Flash Attn | 108.9 | 520.2 | 159.9 | 603.4 |
|  | PackInfer | 97.8 | 514.5 | 150.8 | 563.0 |

_Figure 8._ End-to-end throughput on Mistral and Qwen3 workloads, where P99 denotes the upper bound of throughput.

(a) Mistral Throughput.

(b) Qwen3 Throughput.

**_PackInfer_ improves resource utilization.** Table 3 reports low-level hardware utilization metrics. Consistent with our analysis (§3.1), _PackInfer_ improves Tensor Core utilization and SM instruction issue throughput by 8–15%. These results confirm that our packing-based design effectively translates reduced computational and I/O waste into higher sustained hardware efficiency.

_Table 3._ Kernel utilization metrics.

| Backend | Tensor Core Tpt. | SM Inst. Issue Tpt. |
|---|---|---|
| Flash Attn | 18% | 17% |
| PackInfer | 33% | 25% |

### 4.3. Ablation Studies

We next perform ablation studies on Qwen3-4B model by default to show _PackInfer_'s robustness in improvements.

**Performance Breakdown by Components.** To understand the sources of performance gains, we decouple the contributions of _Packed Computation_ and _Packed I/O_. As shown in Figure 9, both components independently improve performance over the FlashAttention baseline. Packed Computation naturally delivers a more pronounced speedup because it reduces kernel invocations overhead and recovers the computational cycles wasted by highly skewed sequence length distributions. Nevertheless, Packed IO provides additional gains by minimizing redundant memory traffic in end-to-end inference, yielding complementary benefits.

_Figure 9._ Performance Breakdown by components.

**Impact of Batch Size and Group Size.** We study the robustness of _PackInfer_ by sweeping both batch size and group size (Figure 10). Across all batch sizes, _PackInfer_ consistently achieves 1.2–1.3× higher throughput than the FlashAttention baseline. Notably, the average throughput of _PackInfer_ even exceeds the P95 throughput of FlashAttention across batch size settings, highlighting its effectiveness.

With respect to group size, _PackInfer_ exhibits a convex performance trend, reaching peak throughput at a group size of 2048. This operating point represents the optimal trade-off between improved hardware utilization from aggressive packing and increased internal fragmentation at larger group sizes, validating the effectiveness of our offline profiling–guided group capacity selection.

**Impact of Hardware.** Using the same workloads, Figure 11 shows that _PackInfer_ reduces TBT latency by 11–19% across H100, A100, and A40 GPUs. These results demonstrate that _PackInfer_ generalizes well across diverse GPU architectures. Moreover, _PackInfer_ integrates seamlessly with existing inference applications and frameworks, requiring only a few lines of API-level changes.

**Support for Distributed Execution.** _PackInfer_ is designed to naturally support multi-GPU distributed inference. Figure 12 reports TTFT under different tensor parallelism (TP) degrees using the Qwen3-32B model. The results show that _PackInfer_ consistently delivers substantial performance improvements in both single-GPU (TP=1) and multi-GPU (TP=4 on 4 × A100) configurations. Importantly, the packing mechanism scales gracefully with increasing TP degree, demonstrating that the efficiency gains achieved on a single device carry over to distributed settings without introducing additional synchronization or communication bottlenecks.

_Figure 10. PackInfer_ consistently outperforms across group size and batch size settings.

_Figure 11. PackInfer_ achieves improvements across hardware.

_Figure 12. PackInfer_ achieves gains in multi-GPU settings.

## 5. Related Work

**Attention Kernel Optimization.** FlashAttention and its successors (Dao et al., 2022; Dao, 2024) improve training and prefilling efficiency by combining block-wise tiling with selective recomputation to avoid materializing the attention matrix. For long-context inference, sparse attention techniques (Xiao et al., 2024; 2025; Zhang et al., 2023; Xi et al., 2025) exploit token-level importance to reduce computation and KV access, while kernel-level quantization approaches such as SageAttention (Zhang et al., 2025b;a) accelerate attention by applying low-bit arithmetic to the $QK^\top$ computation. Architectural variants including Multi-Query and Grouped-Query Attention (Shazeer, 2019; Ainslie et al., 2023) further reduce KV-cache memory traffic during decoding. These approaches primarily optimize individual attention operators under homogeneous execution assumptions, whereas _PackInfer_ addresses the complementary challenge due to heterogeneous batched inference workloads.

**KV Cache Management.** Beyond kernel design, existing advances have focused on system-level inference efficiency, particularly KV cache management across prefilling and decoding (Kwon et al., 2023; Sheng et al., 2023). Token-level techniques reduce memory footprint through selective retention (Ge et al., 2024; Zhang et al., 2023), budgeted allocation (Cai et al., 2025; Feng et al., 2024), or quantization (Sheng et al., 2023; Hooper et al., 2024). At the system level, PagedAttention (Kwon et al., 2023) eliminates external fragmentation by managing KV caches as non-contiguous blocks, while prefix-aware caching (Zheng et al., 2024) reduces redundant computation for shared prompts. These works primarily optimize KV storage, placement, or scheduling, whereas _PackInfer_ jointly reorganizes KV layouts and kernel execution domains.

**Request Batching and Scheduling.** Efficient request batching and scheduling are essential for meeting service-level objectives in LLM inference. Orca (Yu et al., 2022) introduces iteration-level scheduling (continuous batching). Recent length-aware schedulers (Zhang et al., 2025c) mitigate this by predicting generation lengths and approximating Shortest-Job-First (Fu et al.) or Multi-Level Feedback Queue (Wu et al., 2023) policies, often combined with preemption or dynamic partitioning between prefilling and decoding. _PackInfer_ operates at the kernel execution level and facilitates scheduling policies.

## 6. Conclusion

This paper introduces _PackInfer_, a kernel-level packing framework that enables efficient attention execution for batched LLM inference under heterogeneous workloads. _PackInfer_ constructs padding-free attention kernels, balances GPU thread-block utilization across requests, and reorganizes KV cache layouts to improve memory locality while preserving lossless attention semantics. Evaluations on real-world workloads show that _PackInfer_ improves inference latency by 13.0-20.1% and throughput by 20% compared to the state-of-the-art FlashAttention.

## References

- Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B. S., Tumanov, A., and Ramjee, R. Taming throughput-latency tradeoff in llm inference with sarathi-serve. In _Proceedings of the 18th USENIX Conference on Operating Systems Design and Implementation_, OSDI’24.

- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebron, F., and Sanghai, S. GQA: Training generalized multi-query transformer models from multi-head checkpoints. In _The 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, 2023.

- Aminabadi, R. Y., Rajbhandari, S., Awan, A. A., Li, C., Li, D., Zheng, E., Ruwase, O., Smith, S., Zhang, M., Rasley, J., and He, Y. Deepspeed-inference: enabling efficient inference of transformer models at unprecedented scale. SC ’22, 2022.

- Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss, A., Krueger, G., Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J., Winter, C., Hesse, C., Chen, M., Sigler, E., Litwin, M., Gray, S., Chess, B., Clark, J., Berner, C., McCandlish, S., Radford, A., Sutskever, I., and Amodei, D. Language models are few-shot learners. In _Proceedings of the 34th International Conference on Neural Information Processing Systems (NIPS)_, 2020.

- Cai, Z., Zhang, Y., Gao, B., Liu, Y., Li, Y., Liu, T., Lu, K., Xiong, W., Dong, Y., Hu, J., and Xiao, W. Pyramidkv: Dynamic kv cache compression based on pyramidal information funneling, 2025. URL https://arxiv.org/abs/2406.02069.

- Dao, T. FlashAttention-2: Faster attention with better parallelism and work partitioning. In _International Conference on Learning Representations (ICLR)_, 2024.

- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., and Ré, C. Flashattention: fast and memory-efficient exact attention with io-awareness. In _Proceedings of the 36th International Conference on Neural Information Processing Systems (NIPS)_, 2022.

- Dao, T., Haziza, D., Massa, F., and Sizov, G. Flashdecoding for long-context inference. https://crfm.stanford.edu/2023/10/12/flashdecoding, 2023. Online; accessed Oct. 2023.

- De Moura, L. and Bjørner, N. Z3: an efficient smt solver. In _Proceedings of the Theory and Practice of Software, 14th International Conference on Tools and Algorithms for the Construction and Analysis of Systems_, TACAS’08/ETAPS’08, pp. 337–340, Berlin, Heidelberg, 2008. Springer-Verlag. ISBN 3540787992.

- DeepSeek Team, Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., Zhu, Q., Ma, S., Wang, P., Bi, X., et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. _arXiv preprint arXiv:2501.12948_, 2025.

- Feng, Y., Lv, J., Cao, Y., Xie, X., and Zhou, S. K. Adakv: Optimizing kv cache eviction by adaptive budget allocation for efficient llm inference. _arXiv preprint arXiv:2407.11550_, 2024.

- Fu, Y., Zhu, S., Su, R., Qiao, A., Stoica, I., and Zhang, H. Efficient llm scheduling by learning to rank. In _Proceedings of the 38th International Conference on Neural Information Processing Systems_, NIPS ’24.

- Ge, S., Zhang, Y., Liu, L., Zhang, M., Han, J., and Gao, J. Model tells you what to discard: Adaptive kv cache compression for llms, 2024. URL https://arxiv.org/abs/2310.01801.

- GeeeekExplorer. nano-vllm: A streamlined version of vllm for research and optimization. https://github.com/GeeeekExplorer/nano-vllm, 2024.

- Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Vaughan, A., et al. The llama 3 herd of models. _arXiv preprint arXiv:2407.21783_, 2024.

- Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., and Gholami, A. Kvquant: towards 10 million context length llm inference with kv cache quantization. In _Proceedings of the 38th International Conference on Neural Information Processing Systems_, 2024.

- Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., de las Casas, D., Bressand, F., Lengyel, G., Lample, G., Saulnier, L., Lavaud, L. R., Lachaux, M.-A., Stock, P., Scao, T. L., Lavril, T., Wang, T., Lacroix, T., and Sayed, W. E. Mistral 7b, 2023. URL https://arxiv.org/abs/2310.06825.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles (SOSP)_, 2023.

- Shazeer, N. Fast transformer decoding: One write-head is all you need. _arXiv preprint arXiv:1911.02150_, 2019.

- Sheng, Y., Zheng, L., Yuan, B., Li, Z., Ryabinin, M., Chen, B., Liang, P., Ré, C., Stoica, I., and Zhang, C. Flexgen: high-throughput generative inference of large language models with a single gpu. In _Proceedings of the 40th International Conference on Machine Learning_, ICML’23, 2023.

- Team, Q. Qwen3 technical report, 2025. URL https://arxiv.org/abs/2505.09388.

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. Attention is all you need. _Advances in neural information processing systems_, 30, 2017.

- Wu, B., Zhong, Y., Zhang, Z., Huang, G., Liu, X., and Jin, X. Fast distributed inference serving for large language models, 2023.

- Xi, H., Yang, S., Zhao, Y., Xu, C., Li, M., Li, X., Lin, Y., Cai, H., Zhang, J., Li, D., et al. Sparse videogen: Accelerating video diffusion transformers with spatial-temporal sparsity. _arXiv preprint arXiv:2502.01776_, 2025.

- Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. Efficient streaming language models with attention sinks. In _The Twelfth International Conference on Learning Representations_, 2024. URL https://openreview.net/forum?id=NG7sS51zVF.

- Xiao, G., Tang, J., Zuo, J., junxian guo, Yang, S., Tang, H., Fu, Y., and Han, S. Duoattention: Efficient long-context LLM inference with retrieval and streaming heads. In _Proceedings of the 13th International Conference on Learning Representations (ICLR)_, 2025.

- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., and Chun, B.-G. Orca: A distributed serving system for Transformer-Based generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_, 2022. URL https://www.usenix.org/conference/osdi22/presentation/yu.

- Yuan, J., Gao, H., Dai, D., Luo, J., Zhao, L., Zhang, Z., Xie, Z., Wei, Y., Wang, L., et al. Native sparse attention: Hardware-aligned and natively trainable sparse attention. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)_, 2025.

- Zhang, J., Huang, H., Zhang, P., Wei, J., Zhu, J., and Chen, J. Sageattention2: Efficient attention with thorough outlier smoothing and per-thread int4 quantization. In _International Conference on Machine Learning (ICML)_, 2025a.

- Zhang, J., Wei, J., Zhang, P., Zhu, J., and Chen, J. Sageattention: Accurate 8-bit attention for plug-and-play inference acceleration. In _International Conference on Learning Representations (ICLR)_, 2025b.

- Zhang, W., Wu, Z., Mu, Y., Ning, R., Liu, B., Sarda, N., Lee, M., and Lai, F. Jitserve: Slo-aware llm serving with imprecise request information, 2025c. URL https://arxiv.org/abs/2504.20068.

- Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Re, C., Barrett, C., Wang, Z., and Chen, B. H2o: Heavy-hitter oracle for efficient generative inference of large language models. In _Thirty-seventh Conference on Neural Information Processing Systems_, 2023. URL https://openreview.net/forum?id=RkRrPp7GKO.

- Zhao, S., Israel, D., Broeck, G. V. d., and Grover, A. Prepacking: A simple method for fast prefilling and increased throughput in large language models. _arXiv preprint arXiv:2404.09529_, 2024.

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., and Sheng, Y. Sglang: efficient execution of structured language model programs. In _Proceedings of the 38th International Conference on Neural Information Processing Systems (NIPS)_, 2024.

- Zhong, Y., Liu, S., Chen, J., Hu, J., Zhu, Y., Liu, X., Jin, X., and Zhang, H. Distserve: disaggregating prefill and decoding for goodput-optimized large language model serving. In _Proceedings of the 18th USENIX Conference on Operating Systems Design and Implementation_, OSDI’24, 2024.

## A. Notations

Table 4 summarizes the key notations and symbols used in the description of _PackInfer_.

_Table 4._ Summary of core notations used in _PackInfer_.

| Symbol | Definition | Domain / Units |
|---|---|---|
| **Workload & Hardware Parameters** |  |  |
| $R$ | Total set of concurrent inference requests in a batch | Set |
| $N$ | Number of requests in a batch ($N = \lvert R \rvert$) | $Z^+$ |
| $L_i$ | Effective sequence length of request $i$ | tokens |
| $T$ | Fixed tile size of the attention kernel (e.g., 128, 256) | tokens |
| $C$ | Group capacity (max total token length per group) | tokens |
| $\delta$ | Suffix headroom reserved for future token generation | tokens |
| **Grouping & Scheduling** |  |  |
| $G$ | Number of disjoint packed groups | $Z^+$ |
| $S_g$ | The $g$-th packed group (subset of $R$) | Set |
| $L(S_g)$ | Aggregate sequence length of group $S_g$ | tokens |
| $\eta(S_g)$ | Collective hardware utilization of group $S_g$ | [0, 1] |
| $\Phi(S_g)$ | Feasibility constraint function for a group | {True, False} |
| $\Delta L$ | Inter-group workload drift (imbalance) | tokens |
| **Prefix Sharing & I/O** |  |  |
| $T_g$ | Prefix tree representing shared sequences in group $g$ | Tree structure |
| $P_k$ | The $k$-th unique common prefix | Sequence |
| $Q_{i,k}$ | Suffix of request $i$ associated with prefix $P_k$ | Sequence |
| $M(S_g)$ | Total memory I/O volume for fetching KV cache of group $g$ | Bytes / tokens |
| $B_g$ | Contiguous memory buffer for group $g$ | Buffer address |
| $O_g$ | Offset table for mapping request segments to $B_g$ | Table |

## B. Detailed Experimental Settings

To ensure the reproducibility of our results, we provide comprehensive details regarding our hardware, software environment, hyperparameter configurations, and benchmark setups.

### B.1. Hardware and Software Environment

Our testbed uses 2 × Intel Xeon 6330 CPUs with 512 GB RAM and NVIDIA A100 40 GB GPU; in some experiments we replace the GPU with NVIDIA H200 or A40. The software stack includes Debian 12 with Linux kernel 6.1.0-17, Python 3.13, PyTorch 2.8, CUDA Toolkit 12.9, and NVIDIA driver version 12.3.

### B.2. Hyperparameter

Table 5 summarizes the key parameters used in the _PackInfer_ framework during end-to-end experiments.

_Table 5._ Detailed Hyperparameter Settings.

| Parameter | Value | Description |
|---|---|---|
| Batch Size ($N$) | 256 | Range of concurrent requests tested |
| Max Group Capacity ($C$) | 8192 | Threshold for kernel packing efficiency |
| Regrouping Threshold | $C/2$ | Accumulated drift condition to trigger re-balancing |
| Max New Tokens | 32 | Fixed for deterministic latency profiling |
| Paged Size | 128 & 256 | Number of tokens per physical KV block |

## C. Solver Overhead

We measure the grouping solver time and compare against an optimal formulation solved by Z3 theorem prover (De Moura & Bjørner, 2008). Our lightweight heuristic solver is orders of magnitude faster than the Z3-based optimum, making its overhead negligible relative to decoding latency.

It’s worth noting that in the TTFT part, the experiment shows that Prepack can be 3 × worse when compared to _PackInfer_. A large part of the reason Prepack (Zhao et al., 2024) performs poorly is its inefficient ILP solver. Through the heuristic solver in _PackInfer_, we achieve both high performance and low overhead.

_Figure 13._ Solver time comparison
