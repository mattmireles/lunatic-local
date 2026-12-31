# Efficient MoE Serving in the Memory-Bound Regime: Balance Activated Experts, Not Tokens

> **Paper metadata**
>
> - **Authors:** Haiyue Ma, Yanpeng Yu, Krish Agarwal, Nicolai Oswald, Qijing Huang, Hugo Linsenmaier, Chunhui Mei, Ritchie Zhao, Ritika Borkar, Bita Darvish Rouhani, David Nellans, Ronny Krashinsky, Anurag Khandelwal
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2025-12-10; revision 2026-12-28
> - **Identifier:** arXiv:2512.09277v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2512.09277v2)
> - **Ingest source:** `README/Papers/pdfs/efficient-moe-serving-in-the-memory-bound-regime-balance-activated-experts-not-tokens.pdf` ([PDF](https://arxiv.org/pdf/2512.09277))
> - **Source SHA-256:** `1a35b6a7aea2273bc9f6772488862ed8011373945d1eef43aefe6f45aa4dc516`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length](./speculative-decoding-for-mixture-of-experts-models-expert-bytes-kernel-bandwidth.md) — Count the union of activated experts when widening a batch or tree.
- [Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models](./why-speculative-decoding-works-better-than-predicted-on-sparse-moe-models.md) — Count the union of activated experts when widening a batch or tree.

---

# Efficient MoE Serving in the Memory-Bound Regime: Balance Activated Experts, Not Tokens

Haiyue Ma<sup>1,∗</sup> Yanpeng Yu<sup>2,∗</sup> Krish Agarwal<sup>3</sup> Nicolai Oswald<sup>4</sup> Qijing Huang<sup>4</sup> Hugo Linsenmaier<sup>4</sup> Chunhui Mei<sup>4</sup> Ritchie Zhao<sup>4</sup> Ritika Borkar<sup>4</sup> Bita Darvish Rouhani<sup>4</sup> David Nellans<sup>4</sup> Ronny Krashinsky<sup>4</sup> Anurag Khandelwal<sup>2</sup>

<sup>1</sup>Princeton University <sup>2</sup>Yale University <sup>3</sup>Carnegie Mellon University <sup>4</sup>NVIDIA

> <sup>∗</sup>Equal contribution; listed in random order.

> <sup>1</sup>Minimum Expert Token ROuting

*Abstract*—Expert Parallelism (EP) enables Mixture-of-Experts (MoE) models to scale beyond a single GPU. To address load imbalance across GPUs in EP, existing approaches balance the number of tokens each GPU processes. However, we find that this objective *degrades* performance rather than improving it when processing is memory-bound, a common occurrence in MoE serving. Our analysis reveals that balancing the number of tokens processed per GPU increases the number of activated experts, exacerbating memory pressure in the memory-bound regime. As a result, adding expert replicas with the state-of-the-art EP load balancer, EPLB, lowers time-to-first-token (TTFT) but raises time-per-output-token (TPOT).

We propose METRO<sup>1</sup>, a novel token-routing algorithm for high-performance expert-parallel MoE serving in the memory-bound regime that balances the number of activated experts per GPU rather than token counts. METRO achieves near-optimal routing quality with minimal computational and communication overhead by jointly optimizing the routing algorithm and inter-GPU communication, while leveraging the GPU’s parallel processing capabilities. Applying METRO to memory-bound batches and falling back to token-balanced routing for compute-bound ones keeps the TTFT benefit of replication while also lowering TPOT. Experiments on vLLM with Qwen3-30B, ERNIE4.5-21B, and Phi-3.5-MoE over 8 A100 GPUs show that at 1.5× replication METRO lowers mean TTFT and TPOT by up to 30.0% and 19.0%, respectively, relative to EPLB without replication, and mean TTFT and TPOT by up to 16.1% and 21.2% relative to EPLB with the same replication. Under a joint TTFT and TPOT SLO, METRO sustains up to 49% higher request rate than the best EPLB configuration.

## I. INTRODUCTION

Mixture-of-Experts (MoE) models [11], [45] have become the standard architecture for efficient large language models due to their lower computational cost per generated token than denser models. When MoE models’ footprint exceeds a single GPU’s memory capacity, Expert Parallelism (EP) [14], [28], [44] is the de facto choice for scaling MoE models across multiple GPUs. With EP, experts are placed on different GPUs and process tokens in parallel. Because token-to-expert routing happens at runtime, GPUs often experience load imbalance, so EP is often augmented with load-balancing mechanisms across GPUs [7], [21], [24], [30], [35], [42], [47], [50], [51], [53]. This includes creating replicas of popular experts (expert replication), strategically placing these replicas across GPUs (expert placement), and routing tokens across the replicas of an expert (token routing<sup>2</sup>).

> <sup>2</sup>We use token routing to refer to the process of selecting specific expert replica(s) to ‘activate’ to serve a particular token, *not* the process of choosing the top-*k* experts.

The underlying principle of these load-balancing mechanisms is to minimize the runtime of the slowest GPU in the pool, since it determines the end-to-end runtime. Existing EP expert placement/replication and token-routing algorithms try to achieve this by balancing the number of tokens each GPU processes. Such “token-balancing” approaches implicitly assume that the GPU runtime for inference requests scales linearly with the number of tokens processed. However, this is only true when the inference workload is *compute-bound*, i.e., the GPU runtime is bottlenecked by tensor core throughput rather than memory bandwidth (§III-A).

Real-world LLM-serving workloads, however, are increasingly *memory-bound*. LLM inference comprises two phases: a prefill phase followed by a decode phase, conventionally assumed to be compute- and memory-bound, respectively (§II). Several factors make memory-bound execution common in both phases. First, popular MoE models [4], [19], [49] activate only a few billion to tens to hundreds of billions of parameters per token, which means little compute per byte of expert weights loaded. Second, such models fit on a handful of GPUs and are typically served with both phases co-located [2], [15], [16], [25], [34], [59], which requires chunked prefill [2] so that long prompts do not block concurrent requests and can push prefill into the memory-bound regime to meet competitive Service Level Objectives (SLOs). Finally, GPU compute speeds improve faster than memory bandwidth [18]. Indeed, our empirical studies (§III) show that most expert computations (72–87% across three models and three datasets) are memory-bound.

In this regime, runtime is proportional to memory traffic, driven primarily by loading expert weights in MoE models, rather than the number of tokens processed. The memory-bound regime, therefore, requires minimizing the number of expert replicas whose weights must be loaded during execution, i.e., the “activated” expert replicas. Unfortunately, existing EP load-balancing schemes that balance tokens across GPUs inadvertently increase the number of activated expert replicas, *degrading* performance in this regime (§III-B).

These observations motivate our central research question: in a MoE serving system with workloads spanning both compute- and memory-bound regimes, *can we balance EP load so that both prefill and decode latency, i.e., TTFT and TPOT, improve?*

We present METRO, a novel token-routing algorithm for EP load balancing in the memory-bound regime that minimizes GPU runtime by *minimizing the number of activated expert replicas across GPUs*.

Realizing METRO requires addressing three challenges (§IV). First, the optimal solution to the routing problem incurs prohibitive computational overheads, so METRO adopts a GPU-native greedy approximate algorithm that preserves *near-optimal* routing quality at low cost. Second, minimizing activated experts requires each GPU to see the global top-*k* expert selections of all GPUs, so METRO replaces the conventional all-to-all EP dispatch with a low-overhead, overlapped all-to-all token dispatch and top-*k* all-reduce. Third, minimizing activated experts is the right objective only while execution is memory-bound, so METRO derives a closed-form per-expert token threshold from the GPU’s FLOPs/byte ratio and the expert’s weight footprint (§IV-C), routes every memory-bound batch (decode, chunked prefill, or mixed), using token-balanced routing otherwise.

We implement METRO atop vLLM [27] and evaluate it with Qwen3-30B, ERNIE4.5-21B, and Phi-3.5-MoE over 8 NVIDIA A100 GPUs. METRO improves both TTFT and TPOT over EPLB: at 1.5× replication, it lowers mean TTFT and TPOT by up to 30.0% and 19.0%, respectively, relative to EPLB without replication and mean TTFT and TPOT by up to 16.1% and 21.2% relative to EPLB with the same replication (Fig. 1 and Fig. 8). Moreover, it serves up to 49% higher request rate under a joint latency SLO (Fig. 9).

In summary, this paper makes the following contributions:

- We show that most MoE layers are memory-bound, so runtime is dominated by the number of activated expert replicas per GPU, and that existing token-balancing schemes therefore *degrade* performance by increasing it.
- We present METRO, a novel token-routing algorithm for memory-bound EP load balancing that optimizes runtime by minimizing active expert replicas, complemented by a lightweight modification to EPLB’s expert placement.
- We implement and evaluate METRO on vLLM to show that it lowers both TTFT and TPOT relative to EPLB with and without replication, and serves a higher request rate under a latency SLO.

Fig. 1. **METRO 1.5× improves TTFT and TPOT together.** Each arrow goes from EPLB 1.5× to METRO 1.5× on one model and dataset (IC: InstructCoder, SG: ShareGPT, AX: arXiv; label colors give the model); axes are the mean TTFT and TPOT reductions relative to EPLB 1.0× (up and right is better). EPLB 1.5× trades TPOT for TTFT; METRO lands every workload in the upper-right quadrant, lowering both TTFT and TPOT. vLLM on 8 A100 GPUs, Poisson arrivals.

## II. BACKGROUND

### A. Autoregressive LLM Inference

LLM inference consists of a prefill phase followed by a decode phase. In prefill, the LLM processes the entire input prompt in a single forward pass to produce the first output token. Since this phase processes many input tokens at once, it is highly parallelizable and typically compute-bound. Recent approaches, however, argue for processing prefill in small chunks (chunked prefill [2]) to reduce latency for concurrent requests and prevent long prompts from blocking the system, which can often make the prefill phase memory-bound. In the subsequent decode phase, the model processes only one token at a time, which cannot fully saturate the GPU cores even when batching across multiple requests and is typically memory-bound.

Large multi-node deployments may disaggregate prefill and decode [38], [40], [41], [58], but this requires moving KV caches over networks [16], [54] and duplicating weights [54]; small- to moderate-scale deployments within one node (e.g. single NVLink domain) still commonly co-locate the two phases [2], [15], [16], [25], [34], [59]. We focus on this co-located setting, where the execution regime changes between steps. We discuss disaggregation further in Section VIII.

### B. MoE Inference and Expert Parallelism

Fig. 2 shows the expert-parallel inference workflow for an MoE model’s expert layer. Each GPU first computes a top-*k* value for each input token, which determines the set of experts to activate for that token. Then, token routing assigns each token to a physical expert replica. Next, an all-to-all communication dispatches tokens to the GPUs hosting the target expert replica, and the corresponding expert replicas compute the tokens’ output embeddings. Finally, each token’s output embedding is sent back to its original GPU via another all-to-all communication, where it is combined to produce the final output.

Fig. 2. **Expert-parallel MoE inference workflow** with expert placement and replication, as well as token routing.

### C. Existing Replication and Routing Algorithms

Most existing EP expert placement/replication and token-routing algorithms aim to balance token processing across GPUs. DeepSeek’s Expert Parallelism Load Balancer (EPLB) [7], the state-of-the-art expert placement and replication algorithm, balances tokens in two steps. First, it creates replicas for each expert, with the replica count proportional to the number of tokens the expert processed in the last time window. Second, it places these replicas on GPUs to balance the number of tokens they are expected to process in the next time window. EPLB’s replica placement algorithm (i.e., the second step) assumes that the token-routing algorithm distributes each expert’s tokens evenly across its replicas. Most EPLB implementations (e.g., by vLLM [27] and SGLang [57]) follow such a token-routing algorithm.

## III. MOTIVATION

### A. Memory-bound Steps in MoE Serving

Balancing tokens to minimize runtime assumes the inference workload is compute-bound and that the number of tokens processed by a GPU is proportional to its runtime, so balancing tokens across GPUs minimizes end-to-end runtime.

While this compute-bound assumption holds in training and large-batch prefill workloads — settings where existing token-based load balancing algorithms were originally proposed — recent studies [2], [10], [52] show that much of MoE inference, decode in particular, is memory-bound. Several emerging trends include limited inter-token weight reuse compared to dense models due to increasing MoE sparsity [6], the use of smaller batch sizes due to the memory capacity pressure of increasing context lengths [3], [17], [27], and the increasing FLOPs/byte ratio of recent GPU hardware [52], [55].

We validate this observation empirically by measuring how frequently experts in MoE models operate in the memory-bound regime. We profile three MoE models, Qwen3-30B [45], ERNIE4.5-21B [5], and Phi-3.5-MoE [1], served by vLLM on 8 NVIDIA A100 40GB NVLink GPUs under Poisson arrivals, on the InstructCoder [32], ShareGPT [43], and arXiv [8] workloads (see §VI-A for details on the setup, models and workloads). For each MoE layer in each step, we record the number of tokens routed to every expert. Then, following NVIDIA’s roofline model for operational intensity [23], we count an expert as memory-bound if it processes fewer tokens than the A100’s ridge point (about 200 tokens per expert).

Figure 3 shows, for each model, the CDF of the number of tokens an activated expert processes in one MoE call (one layer in one step). Overall, 85%, 87%, and 72% of the expert computations of Qwen3-30B, ERNIE4.5-21B, and Phi-3.5-MoE process fewer tokens than the ridge point, respectively. Grouping calls by *M*, the number of tokens a GPU processes in the step<sup>3</sup>, decode-only steps are memory-bound for essentially every expert (100% at *M ≤* 16 for all three models), and the share falls as the prefill chunk grows: at *M* = 257–512, 62%, 82%, and 40% of the expert computations are still memory-bound. A co-located server therefore alternates between regimes from step to step: decode-only and small mixed steps are memory-bound, whereas steps that carry a large prefill chunk are compute-bound for the hottest experts.

> <sup>3</sup>decode-only steps have *M ≤* 32, and larger *M* means a prefill chunk is in the batch

Fig. 3. Most expert computations are memory-bound. CDF of the number of tokens each activated expert processes in one MoE call; experts left of the A100 ridge point are memory-bound. EPLB 1.0×, averaged over InstructCoder, ShareGPT, and arXiv.

Fig. 4. **Per-GPU expert compute latency for decode at** *B* =32 **tokens/GPU (ERNIE4.5-21B, InstructCoder).** In the memory-bound regime, runtime *is not* proportional to the number of tokens processed (a) but *is* proportional to the number of activated experts (b). Each box spans the 25th–75th percentile with the median marked in orange; whiskers extend to the min/max. Other models show the same trend.

### B. Balancing Tokens Degrades Performance

We find that in the memory-bound regime, a GPU’s MoE layer runtime is not governed by the number of tokens processed, but rather by the number of ‘activated’ expert replicas — the replicas that actually process tokens in a given batch. This is because, in the memory-bound regime, runtime scales with total memory traffic, which is dominated by loading expert weights from GPU memory to tensor cores. Indeed, the token activations’ footprint is much smaller: activation memory traffic is *<* 0.6% of expert-weight memory traffic for a decode batch of 1K tokens, based on the analytical model proposed in recent work [10]. We empirically validate this insight in Fig. 4a, which shows a poor correlation between the number of processed tokens and decode latency, and in Fig. 4b, which shows a strong correlation between the number of activated experts and decode latency (evaluation setup detailed in §VI-A).

Fig. 5. **Example: balancing tokens for token routing doubles the activated experts per GPU and the theoretical runtime in the memory-bound regime, compared to the hypothetical ideal token routing (§III-B).**

Unfortunately, balancing tokens across GPUs increases the number of activated expert replicas, thereby degrading performance in the memory-bound regime. Fig. 5 uses a toy example to compare two token routing schemes under the same expert replication and placement scheme for a batch of size 16. For the token-balanced routing scheme to achieve perfect token balance (i.e., two tokens per GPU), it must evenly distribute tokens across all available replicas. This activates two expert replicas on each GPU. However, as the hypothetical ideal routing scheme shows, all tokens routed to a particular expert should ideally go to a single replica to minimize activated experts per GPU (i.e., one per GPU). Since runtime increases with the number of activated experts rather than the number of tokens per GPU in the memory-bound regime, balancing tokens would double the GPU runtime relative to the ideal in this example!

These observations motivate our central research question: in a MoE serving system with workloads spanning both compute- and memory-bound regimes, can we balance EP load so that both prefill and decode latency, i.e., TTFT and TPOT, improve? To this end, we present METRO, a novel token-routing algorithm for EP load balancing that minimizes expert activation in the memory-bound regime; compute-bound batches fall back to EPLB’s token-balanced routing, so that the workload keeps replication’s prefill speedup without its decode penalty.

## IV. METRO DESIGN

We first formulate token routing for minimizing the number of activated experts as an optimization problem (§IV-A). Unfortunately, while an optimal algorithm exists for the above problem, it incurs prohibitively high computational overhead in practice (§IV-B). To overcome this limitation, we propose METRO, a routing algorithm that achieves *near-optimal* routing quality with *minimal overhead* (§IV-C).

### A. Problem Formulation

We formulate token routing (dubbed MIN-EXP-ROUTING) as an Integer Linear Program (ILP), as detailed next.

**MIN-EXP-ROUTING.** We consider *N* experts across *G* GPUs, with the binary expert–GPU mapping *A ∈* {0, 1}<sup>*N*×*G*</sup> identifying which GPU hosts each expert. We define the number of tokens per expert as *T*[1..*N*] for a given batch, where *T*[*i*] is the number of tokens for expert *i* in that batch. The problem of minimizing the number of activated experts reduces to finding integer variables *x*<sub>*i,g*</sub> *≥* 0 (tokens of expert *i* routed to GPU *g*), binary variables *y*<sub>*i,g*</sub> *∈* {0, 1} (whether expert *i* is activated on GPU *g*), and an integer *λ ≥* 0 (the maximum number of activated experts across all GPUs) that minimize *λ* subject to, for all *g ∈* [*G*] and *i ∈* [*N*],

$$\sum_{i=1}^{N} y_{i,g} \le \lambda, \tag{1}$$

$$\sum_{g=1}^{G} x_{i,g} = T[i], \tag{2}$$

$$x_{i,g} = y_{i,g} = 0 \quad \text{if } A_{i,g} = 0, \tag{3}$$

$$x_{i,g} \le T[i] \cdot y_{i,g}. \tag{4}$$

Constraint (1) bounds the activated experts on each GPU by *λ*, (2) routes all tokens, (3) respects the placement *A*, and (4) routes tokens to GPU *g* only if the expert is activated there.

**Simplifying MIN-EXP-ROUTING.** We find that all feasible solutions to MIN-EXP-ROUTING share a common property that allows us to focus on a simpler variant of MIN-EXP-ROUTING:

**Lemma 1.** *Any feasible solution to* MIN-EXP-ROUTING *either routes tokens to only one replica per expert or can be mapped to a solution that does without increasing the objective value.*

Proof sketch. Consider any feasible solution with *λ* = *λ*<sub>0</sub> in which some expert *i*’s tokens are spread over several GPUs (its replicas). Routing all of expert *i*’s tokens to a single one of those GPUs preserves constraints (2), (3), and (4), and does not increase the number of activated experts on any GPU, so constraint (1) still holds with *λ ≤ λ*<sub>0</sub>. Repeating this for every such expert yields a solution that routes each expert to one replica. If the solution already does, the first half of the lemma holds.

Leveraging Lemma 1, we restrict our focus to the simpler problem of identifying, for each expert (that has tokens to process), one replica to activate, such that the maximum number of activated expert replicas per GPU is minimized. This is because any feasible solution to MIN-EXP-ROUTING reduces to a feasible solution to this simpler problem. We then use MIN-EXP-ROUTING to refer to this simpler variant.

### B. An Optimal Algorithm

We find that MIN-EXP-ROUTING reduces to the classical optimization problem [12], [26], [29] of matching jobs of identical runtime (i.e., experts) to machines (i.e., GPUs) with restriction (i.e., expert-GPU placement matrix *A*) to minimize the maximum runtime across machines (i.e., maximum activated experts across GPUs). Similar to prior approaches for solving such problems [12], [26], [29], our optimal algorithm searches for the minimal feasible objective (i.e., *λ*) via binary search, where each candidate *λ* is tested for feasibility via bipartite matching [22]. Specifically, for a candidate *λ*<sub>0</sub>, we construct a bipartite graph with experts (those processing at least one token in this batch) on the left and GPUs on the right.

Edge (*i, g*) is present iff expert *i* is placed on GPU *g* (i.e., *A*<sub>*i,g*</sub> = 1). Unlike the standard bipartite matching, where each node is matched at most once, our setting requires a variant in which each GPU *g* node can be matched at most *λ*<sub>0</sub> times. This variation reflects that each GPU can activate at most *λ*<sub>0</sub> expert replicas. With this reduction, a feasible bipartite matching in this graph exists iff *λ*<sub>0</sub> is feasible for MIN-EXP-ROUTING.

**Computational overheads.** The binary search adds a logarithmic factor, and each feasibility test via max-flow has a worst-case complexity that is polynomial but high in the number of experts and GPUs. To study this overhead in practice, we measure the state-of-the-art CPU-based (Dinic’s max-flow [13]) and GPU-based (push-relabel [46]) implementations. Fig. 6a shows that they incur runtime overheads of 116.3µs – 128.8µs and 290.0µs – 292.1µs, respectively, across replication ratios, which are prohibitively high overheads of 31.4% – 41.3% and 86.4% – 103.8% relative to the runtime of a single FFN layer of Qwen3-30B on vLLM over 8 A100 GPUs. The GPU-based algorithm is slower than the CPU-based one because the bipartite graph is insufficiently large to fully exploit the GPU’s parallelism. Furthermore, we exclude any CPU-based algorithms because transferring the algorithm inputs (i.e., the top-*k* selection tensors, which reside on the GPU) alone costs 26.5µs – 29.2µs, introducing up to 10.4% overhead relative to the FFN.

Fig. 6. The optimal routing algorithm incurs intractable slowdowns, while METRO’s greedy algorithm is near-optimal at much lower execution overheads. (a) Runtime of CPU-based and GPU-based optimal algorithms vs. one FFN layer of Qwen3-30B on vLLM over 8 A100 GPUs. (b) Maximum number of activated experts per GPU per decode batch (32 tokens per GPU) for EPLB routing, the optimal algorithm, and METRO, replaying real routing traces of Qwen3-30B and ERNIE4.5-21B on ShareGPT with EPLB placement.

### C. METRO’s Approach

To simultaneously achieve low computational overhead while preserving near-optimal routing quality, we propose METRO, a GPU-native approximate algorithm that prioritizes computational efficiency. In addition, METRO introduces a novel fused all-to-all and all-reduce communication scheme that collects the algorithm’s required global top-*k* while achieving low communication latency.

**An approximate greedy algorithm.** Algorithm 1 details METRO’s greedy routing approach. It inputs a problem instance of MIN-EXP-ROUTING, and outputs the assignments for decision variables *y*<sub>*i,g*</sub> that denote whether expert *i* is activated on GPU *g* in the routing decision. We omit other decision variables (i.e., *x*<sub>*i,g*</sub> and *λ*) since Lemma 1 allows us to directly compute them using *y*<sub>*i,g*</sub>: *x*<sub>*i,g*</sub> = *T*[*i*] · *y*<sub>*i,g*</sub> and *λ* = max<sub>*g*</sub> ∑<sub>*i*=1</sub><sup>*N*</sup> *y*<sub>*i,g*</sub>. Algorithm 1 maintains a per-GPU activated expert counter *L*[1..*G*] (line 3). The high-level idea is to greedily assign each expert to the GPU with the fewest activated experts, while ensuring an identical expert activation decision across all ranks. In more detail, METRO first partitions experts into two groups based on their replica counts: experts with exactly one replica and experts with multiple replicas (line 4). In the first pass, we process experts with one replica in parallel (line 5). Since each of these experts has a unique candidate GPU by construction, their activation decisions are inherently deterministic. Each expert directly identifies its only candidate GPU through the expert-GPU placement matrix *A* (line 7) and activates it (line 8). In the second pass, we process experts with multiple replicas sequentially in a fixed global order (line 12). For each expert that has at least one token to process for this batch, METRO identifies its candidate GPUs by looking up *A* (line 14), chooses the GPU *g* with the fewest activated experts *L*[*g*] (line 15), and activates the expert on *g* (line 16). The fixed global order ensures that all ranks produce identical routing decisions. We defer GPU-specific implementation details to §V.

**Algorithm 1** METRO’s greedy approximate algorithm

```
1: Input: N, G, A ∈ {0, 1}^{N×G}, T[1..N], R[1..N]
2: Output: y_{i,g}
3: Initialization: L[g] ← 0, g ∈ {1, ..., G};
   y_{i,g} ← 0, i ∈ {1, ..., N}, g ∈ {1, ..., G}.
4: Partition experts into E_one = {i | R[i] = 1}, E_multi = {i | R[i] > 1}.
5: for each i ∈ E_one do in parallel
6:   if T[i] > 0
7:     G_i ← {g | A_{i,g} = 1}
8:     choose the unique g⋆ ∈ G_i
9:     y_{i,g⋆} ← 1, L[g⋆] ← L[g⋆] + 1
10:   end if
11: end for
12: for each i ∈ E_multi in a global order
13:   if T[i] > 0
14:     G_i ← {g | A_{i,g} = 1}
15:     choose g⋆ ∈ G_i with the smallest L[g]
16:     y_{i,g⋆} ← 1, L[g⋆] ← L[g⋆] + 1
17:   end if
18: end for
```

**Overlapping all-to-all and all-reduce for global top-*k* knowledge.** METRO requires global top-*k* information (*T*[1..*N*]) across all GPUs as input to the routing algorithm. However, under conventional all-to-all dispatch, each GPU observes only the top-*k* results for its local tokens. To obtain the required global top-*k* knowledge without adding network trips beyond token dispatch, we overlap two communication steps after top-*k* selection. Specifically, each GPU first computes top-*k* for its local tokens. Then, as shown in Figure 7, METRO (1) performs an all-to-all dispatch that sends each token to all of its selected expert replicas, so that every replica rank can later decide locally whether to process the token, and (2) in parallel, performs an all-reduce over the per-rank local top-*k* information to construct the global top-*k* knowledge (i.e., *T*[1..*N*]) required by Algorithm 1. After the routing algorithm determines which replicas should process each token, each replica rank independently keeps only the assigned tokens for FFN computation and discards the rest, followed by the standard all-to-all combine.

Fig. 7. **Overlapping all-to-all and all-reduce for global top-** *k* **knowledge** METRO replaces the conventional all-to-all with an all-replica dispatch (i.e., each token is dispatched to all GPUs hosting a replica of its selected experts) and an overlapped all-reduction on top-*k* knowledge.

**Deciding when to apply METRO.** Minimizing activated experts is the correct objective only when execution is memory-bound. To this end, we derive a per-GPU batch-size threshold *B*<sup>*⋆*</sup>: below *B*<sup>*⋆*</sup>, a batch’s expert computation is memory-bound; otherwise, the batch falls back to EPLB’s token-balanced routing (round-robin over each expert’s replicas). We omit activation traffic in our threshold calculations since expert weights dominate the memory traffic (§III-B). An expert with *P* parameters stored at *bw* bytes each performs 2*tP* FLOPs on *t* tokens while loading *bwP* bytes of weights, for an operational intensity of 2*t*/*bw*. Following the roofline model [23], the expert is memory-bound when this falls below the GPU’s FLOPs/byte ratio *β*, i.e., when *t* < *βbw*/2 — independent of the model’s dimensions.

All that remains is to tie *t* to the batch size. Consider a GPU that hosts *E* expert replicas and processes *B* tokens. Under top-*k* routing, its replicas receive *Bk*/*E* token–expert assignments each on average. Routing is skewed in practice, so we introduce an *imbalance factor ρ ≥* 1, the ratio of the busiest replica’s token count to this mean, and conservatively require that even the busiest replica, processing *ρ · B · k*/*E* tokens, remain memory-bound. This yields:

$$B < B^\star = \frac{E \beta b_w}{2 \rho k}. \tag{5}$$

On our A100 setup (*β* = 200.6 FLOPs/byte, *bw* = 2) with *ρ* = 2, Qwen3-30B (*k* =8, *E* =16 replicas per GPU without replication) gives *B*<sup>*⋆*</sup> *≈* 201 tokens per GPU, and ERNIE4.5-21B (*k* =6, *E* =8) gives *B*<sup>*⋆*</sup> *≈* 134; 1.5× replication raises *E* to 24 and 12, and *B*<sup>*⋆*</sup> to 301 and 201, respectively. Phi-3.5-MoE (*k* =2, 16 experts, 3 replicas per GPU at 1.5×) gives the lowest *B*<sup>*⋆*</sup> *≈* 150. In our experiments, METRO uses a single threshold of 64 tokens per GPU, below *B*<sup>*⋆*</sup> for all three models, and routes every step above it with token balancing.

**Expert placement.** METRO keeps EPLB’s replication and balances tokens when placing replicas, but changes where the first copy of each expert lives: under EPLB’s placement, the first copies need not be spread evenly over GPUs, so even the best one-replica-per-expert selection may activate more experts on some GPU than an un-replicated deployment would. METRO instead uses a placement where the first *N*/*G* slots of every GPU hold a load-balanced 1.0× placement of all *N* experts (the base layer), so a selection that activates no more experts per GPU than 1.0× always exists. The extra replicas go to the experts with the highest load per replica as in EPLB, so they still balance tokens in compute-bound steps. This matters most for models with few experts where a poorly spread first copy can make a GPU activate most of its experts.

**Performance overheads.** METRO introduces three sources of overhead, all outweighed by the benefit of fewer activated experts, and we break them down empirically in §VI-D. First, Algorithm 1 runs in *O*(|*A*|) time, since it considers each replica placement exactly once, far below the optimal algorithm’s cost. Second, METRO’s all-reduce over the per-rank top-*k* selection moves an integer tensor much smaller than the token activations and fully overlaps with the token all-to-all dispatch. Lastly, METRO’s all-to-all broadcast increases communication volume by the replication ratio, since each token goes to all replicas of its experts. In the memory-bound regime this is small: with 32 decode tokens per GPU, the *fp*16 data type, and a replication ratio of 1.5×, it adds 128 KB/GPU, or *∼*400 ns at 300 GB/s NVLink, far below the tens-of-*µ*s fixed cost of launching NCCL collectives.

**Near-optimal routing quality.** Fig. 6b replays real routing traces through the three routing schemes. The maximum number of activated experts per GPU per decode batch (32 tokens per GPU) in METRO is within 2.7% of the optimal algorithm in all settings, and is up to 35.9% lower than EPLB’s routing algorithm, which evenly distributes tokens across replicas.

## V. IMPLEMENTATION

**Efficient token routing kernel.** METRO’s routing approach (Algorithm 1) runs inside the dispatch kernel, right after the barrier that completes the global top-*k* exchange. Its first pass is trivially parallel, but the second is a sequential greedy, so we map it to a single warp: lane *g* keeps GPU *g*’s activated-expert counter in a register, and each expert is assigned by one warp-wide minimum reduction over (counter, slot, GPU) keys, which reproduces the serial tie-breaking exactly. The experts to route come from warp ballots in ascending order (no list or sort), the placement-dependent keys are computed before the barrier, and every thread block runs the deterministic routing redundantly in shared memory, avoiding a global publish and cross-block wait. The second pass takes about 7 *µ*s per layer for Qwen3-30B at 1.5× replication on an A100, with decisions identical to a serial reference.

**Low-latency fused communication kernel.** We implement METRO’s communication path as a fused CUDA kernel that overlaps token all-to-all dispatch with the all-reduce that builds the global top-*k*. Each rank uses CUDA IPC over NVLink to write token activations and per-rank expert-count tensors directly into peer GPUs’ pre-registered receive buffers, with relaxed ordering and in a fire-and-forget manner. Before routing begins, a single __threadfence_system() makes all prior remote writes globally visible, and a peer barrier, implemented with remote writes and local polling reads under acquire-release ordering, signals that all remote writes have completed.

**Integration with vLLM.** METRO is built on vLLM [27]’s EP path and its EPLB module, with placement policy described in §IV-C. At each step, the dispatch kernel compares GPU tokens against the threshold in Section IV-C and selects between memory-aware (Algorithm 1) and token-aware routing, so one kernel serves decode, chunked-prefill, and mixed steps.

## VI. EVALUATION

We evaluate METRO’s performance improvements relative to the state-of-the-art EP load balancer, EPLB [7], on our system implementation outlined in §V. We show that METRO improves both TTFT and TPOT over EPLB with and without replication (§VI-B), which translates into a higher request rate under a latency SLO (§VI-C), and why it wins (§VI-D).

### A. Setup

**Models.** We use three MoE models spanning across configurations: Qwen3-30B-A3B [45] (128 experts with top-8 routing), ERNIE4.5-21B-A3B-PT [5] (64 experts, top-6), and Phi-3.5-MoE [1] (16 experts, top-2).

**Workloads and traces.** We use three datasets spanning short- to long-context serving. InstructCoder [32] has short code-editing prompts (mean 150–185 tokens). ShareGPT [43] has mostly short prompts with a long tail (mean 180–205, median *∼*80, P99 above 1K). arXiv summarization [8] has long prompts (the first 6,000 characters of an article; mean 1.3–1.4K tokens), so its steps are dominated by large prefill chunks. Output length is fixed at 64.

Requests arrive as a Poisson process, with 512 requests per rate and 4–6 rates per model, up to saturation. Placement is learned dynamically from observed loads by applying EPLB after serving 1,024 requests from an independent train split of the dataset during warm-up periods.

**Hardware, software, and baselines.** We run vLLM on a server with 8 NVIDIA A100 40GB GPUs interconnected by 600GB/s NVLink. We used data parallelism for the attention layers and EP for the expert FFN. We compare METRO 1.5× against EPLB 1.0× (no replication) and EPLB 1.5×. METRO uses the described placement (Section IV-C) and a threshold of 64 tokens per GPU; steps above 64 tokens per GPU use round-robin routing over replicas, as in EPLB 1.5×.

### B. End-to-end Performance Analysis

**Overall performance.** Fig. 1 and Fig. 8 compare the mean TTFT (latency from request arrival to the first token) and mean TPOT (average latency of the remaining tokens) over all completed requests across datasets and models. EPLB 1.5× trades TPOT for TTFT: relative to 1.0×, it lowers mean TTFT by up to 24.2% but raises mean TPOT by up to 14.2%, because replication balances compute-bound steps but activates more experts in memory-bound ones. METRO improves both. Relative to EPLB 1.0×, it lowers both mean TTFT (3.2–30.0%) and mean TPOT (0.6–19.0%) in all nine workloads; relative to EPLB 1.5×, it lowers mean TPOT by 9.8–21.2% and mean TTFT by 1.7–16.1%. Section VI-D explains the gains by tracing the breakdowns.

The gains grow as the number of experts shrinks: Phi-3.5-MoE (16 experts) gains the most and Qwen3-30B (128) the least. With few experts, each activated expert is a large share of a GPU’s weight traffic, so avoiding one matters more. With many experts, EPLB 1.0× placement already balances tokens well, and most Qwen3-30B steps are memory-bound, where replication can only add activated experts.

Fig. 8. **Mean TTFT and TPOT reduction of METRO** 1.5× relative to EPLB 1.0× and EPLB 1.5× (higher is better) for InstructCoder (IC), ShareGPT (SG), and arXiv (AX). Each bar averages the per-rate reductions over the non-saturated request rates of one workload; error bars are 95% bootstrap confidence intervals over rates.

### C. SLO Capacity

Lower latency matters to an operator mainly through the load at which a service stops meeting its latency targets. We measure *capacity* under a joint SLO on TTFT and TPOT, the two metrics that EPLB trades against each other. We define a joint SLO relative to the median of EPLB 1.0× at the lowest request rate for both TTFT and TPOT. We set the TTFT bound to 5×, which is deliberately loose and only rules out queueing blow-ups. Configurations in TPOT differ more, so we sweep the unloaded decode speed over [1.1, 1.2, 1.3, 1.5, 2.0×]. Capacity is the highest request rate at which at least 90% of requests meet both.

Fig. 9 shows the results for Phi-3.5-MoE. The left column shows capacity across the TPOT sweep, and the right column shows attainment versus request rate at 1.3× TPOT, one representative point chosen for illustration.

METRO raises capacity on all three datasets. On InstructCoder with a 42 ms TPOT SLO (1.3×), METRO sustains 11.4 req/s versus 7.6 for EPLB 1.0× and 6.1 for EPLB 1.5× (+49% over the best EPLB): with short prompts, replication hurts EPLB, and METRO is the only configuration that benefits from it. On ShareGPT with a 46 ms SLO, METRO sustains 10.1 req/s while neither EPLB configuration meets the SLO even at the lowest rate, as ShareGPT’s long-tail prompts make EPLB 1.0× miss the TTFT SLO and EPLB 1.5× the TPOT SLO. On arXiv, prefill-heavy steps keep capacity below 4 req/s; with a 146 ms SLO METRO sustains 3.1 req/s versus 2.3 for both EPLB configurations (+34%), and only METRO meets an 87 ms SLO.

Fig. 9. **SLO attainment and capacity for Phi-3.5-MoE.** Left: highest request rate with *≥* 90% attainment for different TPOT SLOs (multiples of EPLB 1.0×’s unloaded TPOT). Right: share of requests meeting the joint SLO vs. request rate at a 1.3× TPOT SLO (chosen for illustration). Circles mark configurations that never violate the SLO in the swept range (a lower bound).

### D. From a MoE Layer to End-to-end Latency

Fig. 10 shows a MoE layer (routing, dispatch, expert FFN, and combine) of Phi-3.5-MoE through instrumented ShareGPT runs as a function of the tokens per GPU, *M*. METRO follows the better of the two EPLB approaches at every *M*. In memory-bound regimes (*M ≤* 64), EPLB 1.5× is up to 36% slower than 1.0× because it activates more experts, where METRO performs similarly as 1.0×. When compute-bound, EPLB 1.0× suffers from long combine time waiting for the slowest rank, and METRO matches EPLB 1.5× with the same routing.

FFN typically dominates each step, so most of METRO’s gain remains when Attention and gating are added. In co-located serving scenarios, a request’s TPOT is the token-generation duration, and its TTFT includes the wait to be scheduled plus the steps that process its prompt. Both metrics see both memory- and compute-bound steps. For end-to-end performance, the two savings reinforce each other through queueing: lower TPOT reduces the wait time included in TTFT, and lower TTFT speeds up decode requests in the same batch. This is why METRO beats both baselines (Fig. 8).

Fig. 10. **Per-call MoE layer time of Phi-3.5-MoE on ShareGPT.** Left: layer time relative to EPLB 1.0× vs. tokens per GPU *M*. EPLB 1.5× is slower while calls are memory-bound and faster once they are compute-bound; METRO follows the better of the two. Middle and right: layer breakdown of decode calls (*M* = 17–32) and of mixed calls with a large prefill chunk (*M* = 257–512). Means over GPUs and layers.

## VII. RELATED WORK

Expert-parallel training and inference systems address load imbalance by replicating popular experts, placing experts across devices, and routing tokens among replicas [7], [21], [24], [30], [35], [42], [47], [50], [51], [53]. Recent work includes MoETuner [20], which jointly optimizes expert placement and token routing with an ILP over cross-layer routing patterns, and CRAFT [56], which allocates a memory budget for replicas across layers based on estimated benefit. DWDP [33] instead works around imbalance by keeping data-parallel execution and fetching missing experts from peer GPUs on demand to remove inter-rank synchronization. EPLB [7] is the state-of-the-art approach on token load imbalance and is integrated into vLLM [27] and SGLang [57]. These approaches balance tokens per device and track runtime only when expert computation is compute-bound. METRO keeps their replication and changes only how tokens are routed among replicas when a batch is memory-bound. Concurrent work, TEMPO [31], also observes that the two regimes coexist and minimizes per-batch makespan under a calibrated cost model of expert time. METRO is instead mechanistic: it routes each batch on its own global top-*k* inside the dispatch kernel and falls back to token balancing above a threshold derived from the GPU’s ridge point.

Approaches that change which experts a token is routed to can also reduce the number of activated experts, but they alter the model’s computation. OEA [39] keeps each token’s top few experts and lets tokens opportunistically piggyback on experts that other tokens in the batch already load, and SERE [48] re-routes tokens from secondary experts to their most similar primary experts. METRO is lossless and can be combined with such approaches.

## VIII. DISCUSSION AND FUTURE WORK

**Prefill-decode disaggregation.** Disaggregating prefill and decode lets EP load balancing for the compute-bound phase and the memory-bound phase be decoupled. METRO also applies to disaggregated serving [40], [54], [58]. Decode instances run mostly memory-bound steps, but large batches can make them compute-bound; prefill instances can run memory-bound steps for short prompts. Both thus benefit from switching objectives per step.

**Expert placement.** Most of METRO’s gains come from the routing(§IV-C), and the placement constraints provides a lower-bound. To separate placement and routing contributions, we ran EPLB 1.5× with token-balanced routing on METRO’s placement for Phi-3.5-MoE, whose placements differ from purely EPLB-driven placement that does not satisfy the constraints. Compared with EPLB’s placement, it changes mean TPOT by at most 3.1% and mean TTFT by at most 6.7%, in either direction, whereas METRO’s routing on the same placement lowers mean TPOT by a further 12.5–16.5%. This proves that the constraint keeps replication from hurting routing, but the gains come from routing. Tailoring the placement further to decode would disturb the compute-bound regime token balance or require reshuffling weights between phases.

**Other parallelism schemes.** In small-scale clusters (i.e., a single NVLink domain), where prefill and decode are typically co-located, EP is better positioned than data and pipeline parallelism, which struggle with TPOT, and than tensor parallelism, which is limited by communication overhead and matrix fragmentation. EP suffers from load imbalance, which is what METRO addresses.

**Emerging models and hardware.** Larger MoE models with sparser activation [6], [11], [45] and GPUs whose memory bandwidth grows more slowly than compute [9], [10], [36], [37] keep many steps memory-bound, so we expect METRO’s benefits to persist.

**Memory footprint.** We note that expert replicas occupy memory that could otherwise hold KV cache: 1.5× replication reduces the KV-cache capacity per GPU by 16–31% across our models. In all our experiments, peak KV-cache usage stays below 55% of memory capacity and there are no preemptions, so the additional memory footprint from replicas does not affect performance in our evaluated settings. However, longer contexts or larger batches may incur higher overheads; we leave an analysis of replication in memory-constrained settings to future work.

## IX. CONCLUSION

Existing load-balancing approaches for expert-parallel MoE serving that balance tokens across GPUs can *degrade* performance when inference is memory-bound, as increasing the number of activated experts exacerbates memory pressure. We propose METRO, a novel token-routing algorithm for performant expert-parallel MoE serving in the memory-bound regime that minimizes activated experts per GPU rather than balancing tokens. On vLLM with Qwen3-30B, ERNIE4.5-21B, and Phi-3.5-MoE over 8 A100 GPUs, METRO at 1.5× replication lowers mean TTFT by up to 30.0% and mean TPOT by up to 19.0% relative to EPLB without replication, mean TTFT and TPOT by up to 16.1% and 21.2% relative to EPLB with the same replication, and serves up to 49% higher request rate under a joint latency SLO.

## REFERENCES

- [1] M. Abdin et al., “Phi-3 technical report: A highly capable language model locally on your phone,” arXiv preprint arXiv:2404.14219, 2024.
- [2] A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee, “Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve,” in Proc. USENIX OSDI, 2024.
- [3] Anthropic, “Claude sonnet 4 now supports 1M tokens of context,” https://www.anthropic.com/news/1m-context, 2025.
- [4] M. Aubakirova, A. Atallah, C. Clark, J. Summerville, and A. Midha, “State of AI: An empirical 100 trillion token study with OpenRouter,” 2026. [Online]. Available: https://arxiv.org/abs/2601.10088
- [5] Baidu, “Announcing the Open Source Release of the ERNIE 4.5 Series,” https://ernie.baidu.com/blog/posts/ernie4.5/, Jun. 2025.
- [6] W. Cai, J. Jiang, F. Wang, J. Tang, S. Kim, and J. Huang, “A Survey on Mixture of Experts in Large Language Models,” IEEE Transactions on Knowledge & Data Engineering, 2025.
- [7] S. Chen, A-transformer, haosdent, and C. Chen, “EPLB: Expert parallelism load balancer,” https://github.com/deepseek-ai/EPLB, 2025.
- [8] A. Cohan, F. Dernoncourt, D. S. Kim, T. Bui, S. Kim, W. Chang, and N. Goharian, “A Discourse-Aware attention model for abstractive summarization of long documents,” in Proceedings of the 2018 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (NAACL-HLT), 2018.
- [9] D. Community, “GPU memory bandwidth and its impact on performance,” 2023, accessed: 2025-11-12. [Online]. Available: https://www.digitalocean.com/community/tutorials/gpu-memory-bandwidth
- [10] M. Davies, N. Crago, K. Sankaralingam, and C. Kozyrakis, “Efficient LLM inference: Bandwidth, compute, synchronization, and capacity are all you need,” 2025. [Online]. Available: https://arxiv.org/abs/2507.14397
- [11] DeepSeek-AI, A. Liu, B. Feng, B. Xue, B. Wang, B. Wu, C. Lu, C. Zhao, C. Deng, C. Zhang, C. Ruan, D. Dai, D. Guo, D. Yang, D. Chen, D. Ji, E. Li, F. Lin, F. Dai, F. Luo, G. Hao, G. Chen, G. Li, H. Zhang, H. Bao, H. Xu, H. Wang, H. Zhang, H. Ding, H. Xin, H. Gao, H. Li, H. Qu, J. L. Cai, J. Liang, J. Guo, J. Ni, J. Li, J. Wang, J. Chen, J. Chen, J. Yuan, J. Qiu, J. Li, J. Song, K. Dong, K. Hu, K. Gao, K. Guan, K. Huang, K. Yu, L. Wang, L. Zhang, L. Xu, L. Xia, L. Zhao, L. Wang, L. Zhang, M. Li, M. Wang, M. Zhang, M. Zhang, M. Tang, M. Li, N. Tian, P. Huang, P. Wang, P. Zhang, Q. Wang, Q. Zhu, Q. Chen, Q. Du, R. J. Chen, R. L. Jin, R. Ge, R. Zhang, R. Pan, R. Wang, R. Xu, R. Zhang, R. Chen, S. S. Li, S. Lu, S. Zhou, S. Chen, S. Wu, S. Ye, S. Ye, S. Ma, S. Wang, S. Zhou, S. Yu, S. Zhou, S. Pan, T. Wang, T. Yun, T. Pei, T. Sun, W. L. Xiao, W. Zeng, W. Zhao, W. An, W. Liu, W. Liang, W. Gao, W. Yu, W. Zhang, X. Q. Li, X. Jin, X. Wang, X. Bi, X. Liu, X. Wang, X. Shen, X. Chen, X. Zhang, X. Chen, X. Nie, X. Sun, X. Wang, X. Cheng, X. Liu, X. Xie, X. Liu, X. Yu, X. Song, X. Shan, X. Zhou, X. Yang, X. Li, X. Su, X. Lin, Y. K. Li, Y. Q. Wang, Y. X. Wei, Y. X. Zhu, Y. Zhang, Y. Xu, Y. Xu, Y. Huang, Y. Li, Y. Zhao, Y. Sun, Y. Li, Y. Wang, Y. Yu, Y. Zheng, Y. Zhang, Y. Shi, Y. Xiong, Y. He, Y. Tang, Y. Piao, Y. Wang, Y. Tan, Y. Ma, Y. Liu, Y. Guo, Y. Wu, Y. Ou, Y. Zhu, Y. Wang, Y. Gong, Y. Zou, Y. He, Y. Zha, Y. Xiong, Y. Ma, Y. Yan, Y. Luo, Y. You, Y. Liu, Y. Zhou, Z. F. Wu, Z. Z. Ren, Z. Ren, Z. Sha, Z. Fu, Z. Xu, Z. Huang, Z. Zhang, Z. Xie, Z. Zhang, Z. Hao, Z. Gou, Z. Ma, Z. Yan, Z. Shao, Z. Xu, Z. Wu, Z. Zhang, Z. Li, Z. Gu, Z. Zhu, Z. Liu, Z. Li, Z. Xie, Z. Song, Z. Gao, and Z. Pan, “DeepSeek-V3 technical report,” 2025. [Online]. Available: https://arxiv.org/abs/2412.19437
- [12] M. I. Dessouky, B. J. Lageweg, J. K. Lenstra, and S. L. van de Velde, “Scheduling identical jobs on uniform parallel machines,” Statistica Neerlandica, 1990.
- [13] E. A. Dinic, “Algorithm for solution of a problem of maximum flow in networks with power estimation,” in Soviet Math. Doklady, 1970.
- [14] W. Fedus, B. Zoph, and N. Shazeer, “Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity,” 2022. [Online]. Available: https://arxiv.org/abs/2101.03961
- [15] Y. Fu, L. Xue, Y. Huang, A.-O. Brabete, D. Ustiugov, Y. Patel, and L. Mai, “ServerlessLLM: Low-Latency serverless inference for large language models,” in Proc. USENIX OSDI, 2024.
- [16] B. Gao, Z. He, P. Sharma, Q. Kang, D. Jevdjic, J. Deng, X. Yang, Z. Yu, and P. Zuo, “Cost-Efficient large language model serving for multi-turn conversations with CachedAttention,” in Proc. USENIX ATC, 2024.
- [17] Gemini Team, Google, “Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context,” arXiv preprint arXiv:2403.05530, 2024. [Online]. Available: https://arxiv.org/abs/2403.05530
- [18] A. Gholami, Z. Yao, S. Kim, C. Hooper, M. W. Mahoney, and K. Keutzer, “AI and memory wall,” IEEE Micro, vol. 44, no. 3, pp. 33–39, 2024.
- [19] A. Ghosh, L.-A. Kaffee, Y. Jernite, and I. Solaiman, “State of Open Source on Hugging Face: Spring 2026,” https://huggingface.co/blog/huggingface/state-of-os-hf-spring-2026, Mar. 2026, hugging Face blog, accessed 2026-09-12.
- [20] S. Go and D. Mahajan, “MoETuner: Optimized mixture of expert serving with balanced expert placement and token routing,” 2025.
- [21] J. He, J. Zhai, T. Antunes, H. Wang, F. Luo, S. Shi, and Q. Li, “FasterMoE: modeling and optimizing training of large-scale dynamic pre-trained models,” in Proc. ACM PPoPP, 2022.
- [22] J. E. Hopcroft and R. M. Karp, “An $n^{5/2}$ algorithm for maximum matchings in bipartite graphs,” in 12th Annual Symposium on Switching and Automata Theory (swat 1971), 1971.
- [23] Q. Huang, P.-A. Tsai, J. S. Emer, and A. Parashar, “Mind the gap: Attainable data movement and operational intensity bounds for tensor algorithms,” in Proc. ACM/IEEE ISCA, 2025.
- [24] C. Hwang, W. Cui, Y. Xiong, Z. Yang, Z. Liu, H. Hu, Z. Wang, R. Salas, J. Jose, P. Ram et al., “Tutel: Adaptive mixture-of-experts at scale,” in Proc. MLSys, 2023.
- [25] A. K. Kamath, R. Prabhu, J. Mohan, S. Peter, R. Ramjee, and A. Panwar, “POD-Attention: Unlocking full Prefill-Decode overlap for faster LLM inference,” in Proc. ACM ASPLOS, 2025.
- [26] S. G. Kolliopoulos and Y. Moysoglou, “The 2-valued case of makespan minimization with assignment constraints,” 2012. [Online]. Available: https://arxiv.org/abs/1212.1609
- [27] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, “Efficient memory management for large language model inference,” arXiv preprint arXiv:2309.06180, 2023.
- [28] D. Lepikhin, H. Lee, Y. Xu, D. Chen, O. Firat, Y. Huang, M. Krikun, N. Shazeer, and Z. Chen, “GShard: Scaling giant models with conditional computation and automatic sharding,” 2020. [Online]. Available: https://arxiv.org/abs/2006.16668
- [29] C.-L. Li, “Scheduling unit-length jobs with machine eligibility restrictions,” European Journal of Operational Research, 2006.
- [30] J. Li, Y. Jiang, Y. Zhu, C. Wang, and H. Xu, “Accelerating distributed MoE training and inference with lina,” in Proc. USENIX ATC, 2023.
- [31] J. Li, C. Jia, J. Shen, C. Liu, R. Ding, J. Xian, K. He, and C. Song, “TEMPO: Makespan-aware expert-parallel load balancing across memory- and compute-bound regimes,” 2026.
- [32] K. Li, Q. Hu, X. Zhao, H. Chen, Y. Xie, T. Liu, Q. Xie, and J. He, “InstructCoder: Instruction tuning large language models for code editing,” 2024. [Online]. Available: https://arxiv.org/abs/2310.20329
- [33] W. Li, J. Peng, Z. Jing, T. Zhang, Z. Long, X. Qiao, X. Chen, D. Yang, K. Duan, and J. Yang, “DWDP: Distributed weight data parallelism for high-performance LLM inference on NVL72,” 2026.
- [34] X. Miao, G. Oliaro, Z. Zhang, X. Cheng, Z. Wang, Z. Zhang, R. Y. Y. Wong, A. Zhu, L. Yang, X. Shi, C. Shi, Z. Chen, D. Arfeen, R. Abhyankar, and Z. Jia, “SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification,” in Proc. ACM ASPLOS, 2024.
- [35] X. Nie, X. Miao, Z. Wang, Z. Yang, J. Xue, L. Ma, G. Cao, and B. Cui, “FlexMoE: Scaling large-scale sparse pre-trained model training via dynamic device placement,” Proc. ACM Manag. Data, 2023.
- [36] NVIDIA, “NVIDIA H100 Tensor Core GPU Architecture,” https://www.advancedclustering.com/wp-content/uploads/2022/03/gtc22-whitepaper-hopper.pdf, 2022, h100 (Hopper) architecture whitepaper; Accessed: 2025-11-02.
- [37] ——, “NVIDIA Blackwell Architecture Technical Overview,” https://resources.nvidia.com/en-us-blackwell-architecture, 2025, blackwell generation overview including B200; Accessed: 2025-11-02.
- [38] ——, “NVIDIA dynamo: A Low-Latency distributed inference framework for scaling reasoning AI models,” NVIDIA Developer Blog, 2025. [Online]. Available: https://developer.nvidia.com/dynamo
- [39] C.-A. Oncescu, Q. Wu, W. T. Chung, R. Wu, B. Gopal, J. Wang, T. Dao, and B. Athiwaratkun, “Opportunistic Expert Activation: Batch-Aware Expert Routing for Faster Decode Without Retraining,” 2025.
- [40] P. Patel, E. Choukse, C. Zhang, A. Shah, I. n. Goiri, S. Maleki, and R. Bianchini, “Splitwise: Efficient generative LLM inference using phase splitting,” in Proc. ACM/IEEE ISCA, 2025.
- [41] R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, and X. Xu, “Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot,” in Proc. USENIX FAST, 2025.
- [42] S. Rajbhandari, C. Li, Z. Yao, M. Zhang, R. Y. Aminabadi, A. A. Awan, J. Rasley, and Y. He, “DeepSpeed-MoE: Advancing Mixture-of-Experts inference and training to power Next-Generation AI scale,” 2022. [Online]. Available: https://arxiv.org/abs/2201.05596
- [43] ShareGPT, “ShareGPT: Share your wildest ChatGPT conversations with one click,” https://sharegpt.com, 2023.
- [44] N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, and J. Dean, “Outrageously large neural networks: The Sparsely-Gated Mixture-of-Experts layer,” 2017. [Online]. Available: https://arxiv.org/abs/1701.06538
- [45] Q. Team, “Qwen3 technical report,” 2025. [Online]. Available: https://arxiv.org/abs/2505.09388
- [46] A. VanAusdal and M. Burtscher, “An efficient Push-Relabel implementation for Max-Flow computations on GPUs,” in Proc. IEEE International Performance Computing and Communications Conference, 2025.
- [47] W. Wang, Z. Lai, S. Li, W. Liu, K. Ge, Y. Liu, A. Shen, and D. Li, “Prophet: Fine-grained load balancing for parallel training of large-scale MoE models,” in IEEE CLUSTER, 2023.
- [48] J. Wu, J. Cheng, F. Lv, O. Dan, and L. Yuan, “SERE: Similarity-based expert re-routing for efficient batch decoding in MoE models,” in International Conference on Learning Representations (ICLR), 2026.
- [49] A. Yakefu, A. Passos, I. Solaiman et al., “State of Open Models: Summer 2026 Observations,” https://huggingface.co/blog/state-of-open-models-summer-2026, Aug. 2026, hugging Face blog, accessed 2026-09-12.
- [50] J. Yao, Q. Anthony, A. Shafi, H. Subramoni, and D. K. DK Panda, “Exploiting Inter-Layer expert affinity for accelerating Mixture-of-Experts model inference,” in Proc. IEEE IPDPS, 2024.
- [51] D. Yu, L. Shen, H. Hao, W. Gong, H. Wu, J. Bian, L. Dai, and H. Xiong, “MoESys: A distributed and efficient Mixture-of-Experts training and inference system for internet services,” IEEE Transactions on Services Computing, 2024.
- [52] Z. Yuan, Y. Shang, Y. Zhou, Z. Dong, Z. Zhou, C. Xue, B. Wu, Z. Li, Q. Gu, Y. J. Lee, Y. Yan, B. Chen, G. Sun, and K. Keutzer, “LLM inference unveiled: Survey and roofline model insights,” 2024. [Online]. Available: https://arxiv.org/abs/2402.16363
- [53] M. Zhai, J. He, Z. Ma, Z. Zong, R. Zhang, and J. Zhai, “SmartMoE: Efficiently training Sparsely-Activated models through combining offline and online parallelization,” in Proc. USENIX ATC, 2023.
- [54] H. Zhang, P. Patel, A. Ning, and D. Wentzlaff, “SPAD: Specialized prefill and decode hardware for disaggregated LLM inference,” arXiv preprint arXiv:2510.08544, 2025.
- [55] L. Zhang, J. Huang, S. Di, S. Matsuoka, and M. Wahib, “Can tensor cores benefit Memory-Bound kernels? (No!),” 2025. [Online]. Available: https://arxiv.org/abs/2502.16851
- [56] A. Zhao, Z. Cai, Z. Song, L. Yu, H. Fan, J. Wu, Y. Wang, and N. Vijaykumar, “CRAFT: Fine-grained cost-aware expert replication for efficient mixture-of-experts serving,” in Proceedings of Machine Learning and Systems (MLSys), 2026.
- [57] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng, “SGLang: efficient execution of structured language model programs,” in Proc. NeurIPS, 2025.
- [58] Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang, “DistServe: disaggregating prefill and decoding for goodput-optimized large language model serving,” in Proc. USENIX OSDI, 2024.
- [59] K. Zhu, Y. Gao, Y. Zhao, L. Zhao, G. Zuo, Y. Gu, D. Xie, T. Tang, Q. Xu, Z. Ye, K. Kamahori, C.-Y. Lin, Z. Wang, S. Wang, A. Krishnamurthy, and B. Kasikci, “NanoFlow: towards optimal large language model serving throughput,” in Proc. USENIX OSDI, 2025.

## AI USAGE DISCLOSURE

We used generative AI tools (i.e., Claude Code, Cursor, Copilot, Perplexity, and ChatGPT) to write the scripts that generated the plots and correct the paper’s grammar. Claude Code was also used to analyze experiment logs and to suggest edits to the text during revision to improve readability. The authors reviewed all suggested edits and remain responsible for the content.
