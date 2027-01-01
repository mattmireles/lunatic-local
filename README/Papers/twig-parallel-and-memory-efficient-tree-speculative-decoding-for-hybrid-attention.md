# Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs

> **Paper metadata**
>
> - **Authors:** Li Wang, Yi Su, Xiabao Wu, Chiran You, Yongchao Liu, Zhan Qiu, Juelu Zhang, Jiajun Zheng, Fangxin Liu, Jie Zhang, Chen Tian, Chengying Huan
> - **Venue/status:** Accepted at HPCA 2027 (arXiv manuscript)
> - **Published:** arXiv 2026-08-03; revision 2026-11-05
> - **Identifier:** arXiv:2608.01651v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2608.01651v2)
> - **Ingest source:** `README/Papers/pdfs/twig-parallel-and-memory-efficient-tree-speculative-decoding-for-hybrid-attention-llms.pdf` ([PDF](https://arxiv.org/pdf/2608.01651))
> - **Source SHA-256:** `59da2f89216b73c6dfa76d277e69a81836927a5bec099528fe66f26dc30838c5`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) — Verify a proposal tree while reconstructing only the accepted recurrent path.
- [Search brief](../Guides/.briefs/hybrid-inference-serving-find-papers-brief.md) — How does verification cost change with the row count and commit path?
- [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](./treewy-speculative-verification-for-gated-deltanet-hybrids.md) — Compare branch evaluation, state storage and accepted-path publication separately.
- [Trees from Marginals: Autoregressive drafting with factorized priors](./trees-from-marginals-autoregressive-drafting-with-factorized-priors.md) — Compare branch evaluation, state storage and accepted-path publication separately.
- **Papers:** [DASH: Drafting from Activations and State of Hybrids](./dash-drafting-from-activations-and-state-of-hybrids.md) — cites this paper (arXiv:2608.01651)
- **Papers:** [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — cites this paper (arXiv:2608.01651)
- **Papers:** [LumoTree: Path-Parallel Speculative Verification for Hybrid Language Models](./lumotree-path-parallel-speculative-verification-for-hybrid-language-models.md) — cites this paper (arXiv:2608.01651)
- **Papers:** [Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding](./pando-noise-coupled-parallel-draft-trees-for-efficient-edge-speculative-decoding.md) — cites this paper (arXiv:2608.01651)
- **Papers:** [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](./plateautree-hardware-tile-aligned-draft-tree-speculative-decoding-on-ascend-npus.md) — cites this paper (arXiv:2608.01651)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Sequoia: Scalable and Robust Speculative Decoding](./sequoia-scalable-and-robust-speculative-decoding.md) — cited in references (arXiv:2402.12374)
- **Papers:** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](./splitwise-efficient-generative-llm-inference-using-phase-splitting.md) — cited in references (arXiv:2024.00019)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (DOI 10.1145/3620666.3651335)
- **Papers:** [PAT: Accelerating LLM Decoding via Prefix-Aware Attention with Resource Efficient Multi-Tile Kernel](./pat-accelerating-llm-decoding-via-prefix-aware-attention-with-resource-efficient.md) — cited in references (DOI 10.1145/3779212.3790200)

---

# Twig: Parallel and Memory-Efficient Tree Speculative Decoding for Hybrid-Attention LLMs

Li Wang<sup>∗†</sup>, Yi Su<sup>∗</sup>, Xiabao Wu<sup>†</sup>, Chiran You<sup>∗</sup>, Yongchao Liu<sup>†</sup>, Zhan Qiu<sup>†</sup>, Juelu Zhang<sup>†</sup>, Jiajun Zheng<sup>†</sup>, Fangxin Liu<sup>‡</sup>, Jie Zhang<sup>§</sup>, Chen Tian<sup>∗</sup>, and Chengying Huan<sup>∗</sup>

∗ State Key Laboratory for Novel Software Technology, Nanjing University

† Ant Group

‡ Shanghai Jiao Tong University

§ Peking University

{lwang.cs,suyi}@smail.nju.edu.cn, wuxiabao.wxb@antgroup.com, 231840050@smail.nju.edu.cn

{yongchao.ly,qiuzhan.qz,zhangjuelu.zjl}@antgroup.com, zhengjiajun@gmail.com

liufangxin@sjtu.edu.cn, jiez@pku.edu.cn, {tianchen,huanchengying}@nju.edu.cn

**Abstract**—Emerging LLMs increasingly interleave full attention with recurrent linear attention to reduce long-context serving costs. Tree speculative decoding could further accelerate these hybrid models, but recurrent linear-attention layers carry parent-dependent states. Existing engines therefore verify proposal trees sequentially and snapshot the full state per node, causing latency and memory to grow with tree and batch sizes. We present Twig, a kernel–runtime co-design for tree speculative decoding of hybrid LLMs. Twig derives a tree-structured factorization of the linear-attention recurrence and realizes it with a resource-efficient GPU kernel that verifies all nodes in parallel, accelerating linear-attention tree verification by 3.4–7.7×. It losslessly represents speculative state updates as token-level factors and reconstructs only the accepted state, reducing transient state memory by 82–99× and freeing GPU memory for KV caches. We integrate Twig into SGLang, a widely deployed production LLM serving engine, and further optimize its runtime through batch-wide verification budgeting. Across four models, two GPU platforms, and diverse datasets, Twig achieves up to 4.72× the offline decode throughput of autoregressive decoding and up to 2.03× that of the strongest tree-speculative baseline. Under online agent workloads, Twig reduces TTFT and TPOT by up to 67.6% and 49.9%, respectively, over the strongest tree-speculative baseline.

## I. INTRODUCTION

Large language models (LLMs) increasingly serve long-context [50] and agentic workloads [25], [26], where decoding long responses is a major serving cost [1], [60]. Full attention computes against and retains a key–value (KV) pair for every preceding token [37], so its computation, data movement, and memory footprint grow with context length [27], [55]. Models such as Qwen3.5 [38] and Kimi Linear [44] instead interleave full attention with recurrent linear attention [51]. Linear-attention layers summarize the prefix in a fixed-size state [35], while full-attention layers preserve global retrieval. Hybrid attention thereby reduces the per-token serving cost [14], but generation still advances through one target-model invocation per output token.

Speculative decoding [5], [18] reduces these serial invocations by exploiting unused compute capacity during memory-bound decoding [22], [24]. Among speculative decoding methods, tree speculation is particularly effective due to its high average acceptance length: EAGLE-2 reports 4–5.5 accepted tokens per drafting–verification cycle and up to 5× speedup [21]. A lightweight drafter proposes a tree of candidate tokens, and the target model verifies all nodes together in one invocation. For full-attention models, an ancestor mask allows each proposal node to attend to the committed prefix and its own ancestors, so the target model can score the entire tree in one parallel forward [28], [53] before sampling commits an accepted path. Accepted candidates amortize model-weight loading and invocation overheads across multiple tokens while preserving the target model’s output distribution [18].

Corresponding authors: Chengying Huan and Yongchao Liu.

Tree speculation is therefore a promising approach to accelerating hybrid-attention LLMs. However, realizing this potential requires both an efficient GPU kernel for executing proposal trees over recurrent linear attention and a serving runtime that manages speculative recurrent states and tree work across requests. Existing systems provide neither capability for hybrid-attention LLMs. We target this kernel–runtime gap.

**Existing tree-speculation kernels cannot efficiently parallelize modern hybrid-attention verification.** SpecInfer [28] and DeFT [53] flatten a proposal tree into an ancestor-masked sequence and score all nodes in one full-attention forward. These full-attention methods do not transfer directly to recurrent linear attention because its recurrent formulation exposes no attention matrix to mask. Instead, it encodes tree dependencies through parent-to-child state propagation. STree [49] composes diagonal state-space model (SSM) transitions over proposal trees, but this composition does not apply to modern gated delta recurrences [38], [51].

**Existing tree-speculation runtimes inefficiently manage hybrid recurrent states and execution costs.** Existing systems optimize draft policies and tree construction [12], tree-aware serving pipelines [10], [28], and service-level objective (SLO)-aware budgeting [23]. In particular, SGLang [40], [59] provides a production tree-speculation runtime, while AdaServe [23] adapts tree budgets to heterogeneous SLOs. Both are designed around the append-only KV caches of full-attention models. Hybrid runtimes must manage the large, transient recurrent states generated for candidate branches during tree verification [40] and size tree budgets across heterogeneous target operators [14], [23]. Existing systems do neither efficiently.

In practice, these kernel and runtime limitations manifest as three system bottlenecks, quantified in Fig. 1 and detailed in § II-C. **(1) Serial recurrence.** Parent-to-child execution grows with the proposal tree, increasing linear attention’s share of the target forward from 4% to 27% as the tree expands from 8 to 64 nodes. **(2) State explosion.** Full-state snapshots grow with both tree and batch sizes, consuming 36 GiB for eight 32-node requests on Qwen3.5-122B-A10B. This transient storage displaces KV-cache capacity and limits batching, ultimately reducing serving throughput. **(3) Variable verification capacity.** The number of proposal tokens that can be verified efficiently changes with the GPU and the current batch.

Fig. 1. Serial recurrence, snapshot memory overhead, and hardware-dependent capacity motivate hybrid-aware tree verification. Measurements use Qwen3.5-9B on A100 in (a), Qwen3.5-122B-A10B on 4×A100 in (b), and Qwen3.5-9B on A100 and GB10 in (c).

Overcoming these limitations presents three challenges. **(1) Tree-coupled recurrent dependencies.** Each proposal node consumes its parent’s state, imposing a topological critical path that an ancestor mask cannot remove. Parallel execution must eliminate this order while preserving the exact recurrence and mapping efficiently onto the GPU. **(2) State divergence before branch selection.** Candidate branches produce distinct large states before the runtime knows which path will be accepted. Exact recovery thus appears to require materializing a complete state for every node. **(3) Coupled, configuration-dependent cost.** Full-attention, recurrent linear-attention, and dense operators scale with different request and batch properties. Because they share one target forward, their joint efficient operating point depends on the GPU, KV lengths, and tree composition, precluding a fixed per-request capacity. Together, these challenges span the linear-attention algorithm, GPU kernel, and serving runtime.

We present **Twig**, a kernel–runtime co-design that addresses these challenges through three mechanisms. **(1) Parallel tree solver.** A tree-structured factorization separates the committed state from interactions among proposal tokens, yielding a structured linear system that a resource-efficient GPU kernel solves for all nodes in parallel from one pre-tree state. **(2) Factorized state lifecycle.** Twig retains one committed state and represents candidate updates with token-scale factors. After sampling, it reconstructs and commits only the accepted state, while rejected branches require neither full recurrent states nor rollback. **(3) Hardware-aware verification budget.** Twig profiles the efficient verification capacity of each execution configuration and allocates this batch-wide budget across request trees. We implement the complete design in SGLang [59], covering tree construction, target-model execution, sampling, and state commit.

In summary, our work makes the following contributions:

- We derive an exact tree-structured factorization of the linear-attention recurrence and develop a resource-efficient GPU kernel that verifies all proposal nodes in parallel, accelerating linear-attention tree verification by up to 7.7×.
- We develop a factorized state lifecycle that losslessly represents candidate updates with token-scale factors and reconstructs only the accepted state, reducing transient state memory by 82–99×.
- We develop a hardware-aware, batch-wide verification budget and integrate Twig into SGLang to support continuous batching, CUDA Graphs, and GPU-resident state commit.
- Across four models and two GPU platforms, Twig achieves up to 4.72× the offline decode throughput of autoregressive decoding and 2.03× that of the strongest tree-speculative baseline. On online agent workloads, Twig reduces time to first token (TTFT) and time per output token (TPOT) by up to 67.6% and 49.9%, respectively, over the strongest tree-speculative baseline.

## II. BACKGROUND AND MOTIVATION

### A. Hybrid Attention Models and Gated-Delta Linear Attention

Hybrid LLMs interleave full-attention and recurrent linear-attention layers, combining long-range retrieval with a bounded recurrent state [16]. Qwen3.5, for example, repeats three Gated DeltaNet (GDN) layers followed by one gated full-attention layer [38]. Fig. 2 contrasts their history representations: full attention retains a KV pair per prefix token and grows with context length, whereas GDN summarizes the prefix in a fixed-size matrix.

Fig. 2. State representations in hybrid-attention models.

A GDN layer applies a short causal depthwise convolution and input-dependent projections and gates to form its recurrent operands. Its recurrent core has $H$ independent state heads, each maintaining a $d_k \times d_v$ matrix. For one state head, GDN updates [51] $S_t \in \mathbb{R}^{d_k\times d_v}$ as

$$\begin{aligned}
\tilde{S}_t &= \gamma_t S_{t-1}, \\
u_t &= \beta_t (v_t - \tilde{S}_t^\top k_t), \\
S_t &= \tilde{S}_t + k_t u_t^\top, \\
o_t &= S_t^\top q_t,
\end{aligned} \tag{1}$$

where $q_t, k_t \in \mathbb{R}^{d_k}$, $v_t, u_t, o_t \in \mathbb{R}^{d_v}$, and $\gamma_t > 0$ and $\beta_t$ are decay and write gates. The in-place state $S_t$ summarizes the prefix through token $t$. Because $S_t$ depends on $S_{t-1}$, ordinary decoding evaluates the recurrence in token order.

### B. Tree Speculative Decoding

Autoregressive decoding ordinarily invokes the target model once per output token [36]. At small batches, each invocation is memory-bound: model-weight transfers dominate while much of the GPU’s arithmetic throughput remains idle [11]. Tree speculative decoding exploits this headroom with a lightweight drafter, such as multi-token prediction (MTP) [9] or EAGLE [21], that constructs a proposal tree, after which the target scores all nodes together [28], [54]. Reusing each weight load across more token computations makes verification latency grow much more slowly than the number of verified tokens, so extra tokens are nearly free within the hardware’s efficient range [19], [57]. Standard acceptance and correction sampling can then commit multiple tokens without changing the target model’s output distribution [5].

Fig. 3. Tree speculative decoding and accepted-path commit.

Fig. 3 shows one round. Each proposal node is a draft token, each root-to-node path is a candidate continuation, and branches reuse their shared prefix. An *ancestor mask* restricts each node to the committed prefix and its own proposal ancestors, preventing leakage from sibling branches. Sampling commits one accepted path and a target-sampled correction token, then discards the other branches. The accepted-path length determines per-round progress, and we report its mean as mean accepted tokens (MAT).

### C. Limitations of Existing Tree Verification for Hybrid Attention

Existing work cannot efficiently support tree speculative decoding for hybrid-attention models. We next identify three limitations, using Fig. 1 as empirical evidence.

**L1: Linear-attention verification time grows rapidly with tree size.** Each proposal node requires the linear-attention state produced by its parent. Existing engines [40] must therefore traverse a $T$-node tree and apply Eq. (1) one node at a time, creating $T$ sequential recurrent steps even though all proposal tokens are available before the target forward. Fig. 1(a) shows the resulting latency growth: increasing the tree from 8 to 64 nodes raises the linear layers’ share of the target forward from 4% to 27%.

**L2: Per-node state snapshots impose prohibitive memory overhead.** Before sampling, the accepted path is unknown. Existing engines materialize a complete post-update GDN state for every tree node because one in-place state cannot represent diverging branches. Sampling commits only the terminal accepted state and discards every rejected snapshot. Beyond HBM bandwidth, these snapshots displace KV-cache and active-request capacity [17], [43], growing linearly with batch size $B$ and tree size $T$. Fig. 1(b) quantifies this batch-amplified loss when serving Qwen3.5-122B-A10B on four A100-80GB GPUs. With $T = 32$, snapshots consume 36 GiB at $B = 8$ and 72 GiB at $B = 16$, while Twig’s factors remain below 1 GiB in both cases. For one request with a 100-node tree, Table I reports 4.7–14.1 GB for snapshots but only 57–151 MB for Twig’s token-scale factors.

TABLE I

TRANSIENT STATE MEMORY PER REQUEST.

| Model | Linear state | SGLang $T=100$ | SGLang $T=200$ | Twig $T=100$ | Twig $T=200$ |
|---|---|---|---|---|---|
| Qwen3.5-4B | 48 MB | 4.7 GB | 9.4 GB | 57 MB | 113 MB |
| Qwen3.5-9B | 48 MB | 4.7 GB | 9.4 GB | 57 MB | 113 MB |
| Qwen3.5-27B | 144 MB | 14.1 GB | 28.1 GB | 151 MB | 302 MB |
| Qwen3.5-122B-A10B | 144 MB | 14.1 GB | 28.1 GB | 142 MB | 283 MB |

Both representations scale linearly with $T$, but their coefficients differ: Table I shows that Twig reduces the per-node transient footprint by 82–99× relative to full-state snapshots.

**L3: Additional tree tokens are no longer near-free beyond a hardware-dependent threshold.** The roofline model [48], [56] explains this latency threshold. Consider the MLP portion of target-model execution. At small row counts, its GEMMs are weight-bandwidth-bound, so adding verification rows incurs little additional latency. Beyond a hardware-dependent threshold, they become compute-bound and latency grows approximately linearly with row count [20], [58]. Fig. 1(c) places this transition near 128 rows on A100, compared with 256 rows on GB10. This component-level transition illustrates why additional tree tokens are not indefinitely free. For a complete hybrid forward, the efficient capacity further depends on each request’s KV length [15] and tree shape [7], [23]. Fixed per-request or platform-agnostic capacities are unreliable.

**Requirement.** Together, these limitations call for a tree verifier that is parallel, incurs low memory overhead, and automatically controls verification cost. Meeting this requirement raises the three challenges outlined in § I: tree-coupled recurrent dependencies, state divergence before branch selection, and coupled, configuration-dependent cost. These challenges motivate our joint algorithm, kernel, and runtime design, which we describe in the next section.

Fig. 4. Twig architecture and section roadmap.

## III. THE TWIG ARCHITECTURE

Fig. 4 gives an overview of Twig, a kernel–runtime co-design for parallel, memory-efficient tree verification in hybrid models. Its hardware-aware scheduler and target-model execution engine jointly control verification cost, execute the selected request trees, and commit the accepted states.

**Overall workflow.** Twig separates one-time calibration from the recurring serving loop. Before serving, a one-time profiler records a hardware-efficient batch-level verification capacity. In every target iteration, **(1)** the scheduler batches active requests and reads this pre-profiled capacity. **(2)** The drafter generates a candidate tree for each request, and the scheduler prunes these trees so that their total number of selected tokens does not exceed the batch budget. **(3)** The target verifies the selected request trees, using tree masks in full-attention layers and Twig’s parallel path in recurrent linear-attention layers. **(4)** After sampling, the engine retains each request’s accepted KV entries and commits its matching linear-attention state.

**Design 1: Closed-form formulation for parallel tree linear-attention verification and a value-tiled GPU kernel (solves L1).** § IV-A derives Twig’s exactly equivalent all-node closed form for linear attention over a proposal tree. § IV-B maps it to a value-tiled GPU kernel that reuses tree factors across value tiles, keeps finite-Neumann propagation on chip, and fuses output construction. § IV-C integrates the kernel with Gated DeltaNet’s convolutional front end and surrounding data transformations. Together, these designs provide exact parallel tree verification while preserving model outputs.

Fig. 5. From sequential updates to parallel tree verification.

**Design 2: Factorized speculative state (solves L2).** § IV-D keeps one immutable canonical linear-attention state and represents candidate branches with token-scale factors. Once sampling identifies an accepted path, one batched matrix multiplication reconstructs its exact state. Rejected branches use neither state-cache slots nor rollback.

**Design 3: Batch-shared hardware-aware verification budget (solves L3).** § V-A profiles the complete hybrid target forward for each execution configuration and records its batch-level capacity. At runtime, cumulative draft probability ranks candidates across requests within that capacity; score monotonicity keeps every request’s selected tree prefix-connected.

**Production integration.** Twig is integrated into SGLang [59], a widely deployed production LLM serving engine. § V-B materializes selected request trees as a device-resident flat-ragged forest, performs sampling and accepted-path commit on the GPU, and reuses captured CUDA Graphs [32] across tree topologies within each graph capacity.

## IV. PARALLEL TREE VERIFICATION FOR RECURRENT LINEAR ATTENTION

### A. Deriving Twig’s Closed Form for Parallel Verification

Fig. 5 illustrates how Twig exposes parallelism. ① Conventional sequential verification updates each node from its parent’s state, so descendants wait for ancestors. **Lemma 1** factorizes states into ancestor contributions, which **Lemma 2** stacks into ② an ancestor-masked matrix system, preserving tree dependencies while replacing separate updates with joint computation. **Lemma 3** bounds propagation by tree depth, enabling ③ finite-Neumann matrix operations over all node rows in parallel. These steps yield **Theorem 1**. Fig. 6 maps independent value-column tiles to parallel GPU thread blocks (CTAs). Each block processes all tree nodes for its tile and keeps intermediate results on chip. Table II collects the notation.

**Theorem 1** (Twig’s closed-form tree verification). *Sequential tree execution of the gated delta rule produces*

$$O = D_P Q S_{\mathrm{pre}} + C(I + G)^{-1} D_\beta \left(V - D_P K S_{\mathrm{pre}}\right). \tag{2}$$

*This algebraically exact identity replaces sequential traversal and per-node linear-attention states.*

TABLE II

NOTATION FOR CLOSED-FORM TREE VERIFICATION.

| Symbol | Definition |
|---|---|
| $\mathcal{T}, T, \pi(i)$ | Proposal tree, node count, and parent of node $i$. $\pi(i)=0$ for a root child and $S_0 = S_{\mathrm{pre}}$. |
| $A(i), d$ | Strict draft ancestors of $i$ and the maximum number of strict ancestors of any node. |
| $H, d_k, d_v, S_{\mathrm{pre}}$ | Number of independent state heads, per-head key/value dimensions, and the committed per-head pre-tree state $S_{\mathrm{pre}} \in \mathbb{R}^{d_k\times d_v}$. |
| $Q, K, V$ | Stacked token operands in $\mathbb{R}^{T\times d_k}$, $\mathbb{R}^{T\times d_k}$, $\mathbb{R}^{T\times d_v}$, with rows $q_i^\top$, $k_i^\top$, $v_i^\top$. |
| $\beta, \gamma$ | Write and decay gates in $\mathbb{R}^T$, with $\gamma_i > 0$. |
| $\tilde{S}_i, u_i, S_i, o_i$ | Sequential rule: $\tilde{S}_i = \gamma_i S_{\pi(i)}$, $u_i = \beta_i(v_i - \tilde{S}_i^\top k_i)$, $S_i = \tilde{S}_i + k_i u_i^\top$, and $o_i = S_i^\top q_i$. |
| $P_i, P, D_P, D_\beta$ | $P_i = \prod_{r \in A(i)\cup\{i\}} \gamma_r$, $P = (P_1, \ldots, P_T)^\top$, $D_P = \mathrm{diag}(P)$, and $D_\beta = \mathrm{diag}(\beta)$. Both diagonal matrices are in $\mathbb{R}^{T\times T}$. |
| $I, \mathbf{1}[\cdot], \odot$ | Identity matrix $I \in \mathbb{R}^{T\times T}$, indicator function, and element-wise multiplication. |
| $M^-, M^+$ | Ancestor masks in $\{0,1\}^{T\times T}$: $M^-_{ij} = \mathbf{1}[j \in A(i)]$ and $M^+ = M^- + I$. |
| $G, C, R$ | $G, C \in \mathbb{R}^{T\times T}$ and $R \in \mathbb{R}^{T\times d_v}$, where $G = D_\beta D_P [(K K^\top) \odot M^-] D_P^{-1}$, $C = D_P [(Q K^\top) \odot M^+] D_P^{-1}$, and $R = D_\beta(V - D_P K S_{\mathrm{pre}})$. |
| $U, O$ | Stacked correction and output rows in $\mathbb{R}^{T\times d_v}$: row $i$ is $u_i^\top$ or $o_i^\top$. |

Here $D_P Q S_{\mathrm{pre}}$ is the decayed readout of the shared state, $R$ forms the local deltas, $(I + G)^{-1}$ propagates them along ancestors, and $C$ performs all readouts. Because nodes are indexed parent before child and $G_{ij}$ can be nonzero only when $j$ is a strict ancestor of $i$, every nonzero entry lies below the diagonal. Hence $G$ is strictly lower triangular. Meanwhile, $M^+$ adds the local update required by each output. The identity therefore exposes a small tree interaction shared by many value-channel right-hand sides.

**Lemma 1** (Path-factorized state). *For every node $i$, the pre- and post-update states are*

$$\begin{aligned}
\tilde{S}_i &= P_i S_{\mathrm{pre}} + \sum_{j \in A(i)} \frac{P_i}{P_j} k_j u_j^\top, \\
S_i &= P_i S_{\mathrm{pre}} + \sum_{j \in A(i)\cup\{i\}} \frac{P_i}{P_j} k_j u_j^\top.
\end{aligned} \tag{3}$$

*Proof sketch.* Topological induction on $\gamma_i S_{\pi(i)}$ gives the first line with gate products $P_i/P_j$. Adding the local rank-one update gives the second.

Reading the state in **Lemma 1** with $q_i$ gives

$$o_i^\top = P_i q_i^\top S_{\mathrm{pre}} + \sum_{j \in A(i)\cup\{i\}} \frac{P_i}{P_j} (q_i^\top k_j) u_j^\top. \tag{4}$$

The coefficient of $u_j$ is precisely $C_{ij}$. Stacking Eq. (4) yields $O = D_P Q S_{\mathrm{pre}} + C U$.

**Lemma 2** (Ancestor-masked correction system). *Let $U \in \mathbb{R}^{T\times d_v}$ stack the correction vectors $u_i^\top$. Then*

$$(I + G)U = R. \tag{5}$$

*Proof sketch.* Substitution into $u_i$ gives $G_{ij}u_j$ for each strict ancestor, with $G_{ij} = \beta_i (P_i/P_j) k_i^\top k_j$. Stacking yields the system. The mask excludes siblings, descendants, and the local node, preserving exactly the sequential dependencies.

**Lemma 3** (Depth-bounded nilpotency). *With maximum strict-ancestor count $d$, $G$ is depth-bounded nilpotent, meaning a finite power vanishes under parent-before-child ordering.*

$$G^{d+1} = 0, \qquad (I + G)^{-1} = \sum_{m=0}^{d} (-G)^m. \tag{6}$$

*Proof sketch.* A nonzero entry of $G^m$ represents an $m$-edge ancestor path. No such path exceeds $d$. It follows that $G^{d+1} = 0$, and multiplication by $I + G$ makes the series telescope.

*Proof of Theorem 1.* The unit lower-triangular $I + G$ is invertible. Lemma 2 supplies $U = (I + G)^{-1}R$, and Lemma 3 makes the inverse finite. Substitution into the readout following Lemma 1 proves Theorem 1.

The theorem specifies outputs independently of the solver or hardware schedule. Twig’s value-tiled kernel (§ IV-B) evaluates **Lemma 3**’s finite polynomial, with propagation steps fixed by the maximum supported depth before execution.

### B. Value-Tiled Parallel Verification Kernel

§ IV-A transforms the sequential recurrent updates into an execution-order-independent closed form, but leaves its hardware mapping unspecified. We realize this form as a value-tiled GPU kernel that shares the tree-dependent factors $G, C$ across value tiles, assigns each tile to one CTA, and evaluates the finite polynomial with fixed-shape tensor-core operations while retaining transient intermediates on chip. We next describe the tile decomposition, the execution of one CTA, and its operand lifetime.

**Value-domain decomposition.** Mapping all $d_v$ value columns to one CTA per head requires $\Theta(\tilde{T}^2 + \tilde{T}d_v + d_k d_v)$ on-chip storage and limits concurrency, where $\tilde{T}$ is the fixed extent covering all $T$ nodes. Since the tree-dependent $G, C$ factors are independent of value channels, Twig partitions the columns into $N_v = \lceil d_v/b_v \rceil$ sets $J_r$ of at most $b_v$ columns. Let $X^{(r)} = X[:, J_r]$ for $X \in \{S_{\mathrm{pre}}, V, B_0, R, U, O\}$. Restricting Eq. (2) to one value tile gives

$$\begin{aligned}
B_0^{(r)} &= D_P (Q S_{\mathrm{pre}}^{(r)}), \\
R^{(r)} &= D_\beta \left(V^{(r)} - D_P (K S_{\mathrm{pre}}^{(r)})\right), \\
U^{(r)} &= \sum_{m=0}^{d} (-G)^m R^{(r)}, \quad O^{(r)} = B_0^{(r)} + C U^{(r)}.
\end{aligned} \tag{7}$$

Concatenating the tile results reconstructs $U$ and $O$, so the decomposition changes only the hardware schedule. Each CTA processes one value tile while covering the full $\tilde{T}$ node extent. The tree is not partitioned across CTAs.

**One-CTA execution.** Before the value-tile CTAs run, a factor producer forms $K K^\top$ and $Q K^\top$, then applies the ancestor masks, decay ratios, and $\beta$ to construct $G$ and $C$. It writes them once to a layer-local workspace, amortizing the $O(\tilde{T}^2 d_k)$ Gram construction across all $N_v$ CTAs.

Fig. 6. Value-tiled CTA for parallel tree verification ($D_K = d_k$, $B_N = \tilde{T}$, and $B_{DV} = b_v$).

As Fig. 6 shows, one CTA reads $S_{\mathrm{pre}}^{(r)} \in \mathbb{R}^{d_k\times b_v}$ and $V^{(r)} \in \mathbb{R}^{\tilde{T}\times b_v}$, then forms $Q S_{\mathrm{pre}}^{(r)}$ and $K S_{\mathrm{pre}}^{(r)}$. These products are traversed along $d_k$ in chunks of $b_k$ and decomposed into tensor-core matrix multiply-accumulate (MMA) fragments. Although Eq. (7) uses $D_P$ and $D_\beta$, the implementation stores only the length-$T$ vectors $P$ and $\beta$ and applies them row-wise to register tiles. It never materializes either $T \times T$ diagonal matrix.

**On-chip finite-Neumann computation.** The CTA next initializes $Z^{(0)} = R^{(r)}$ and $U^{(r)} = R^{(r)}$, then executes the following fixed sequence on-chip

$$Z^{(m+1)} = -G Z^{(m)}, \qquad U^{(r)} \mathrel{+}= Z^{(m+1)}, \quad 0 \le m < d. \tag{8}$$

Lemma 3 guarantees $U^{(r)} = (I + G)^{-1}R^{(r)}$. Node-dimension MMA fragments process all tree positions in parallel, updating $Z$ in place and accumulating into $U^{(r)}$. All $d$ rounds remain on chip in one CTA, which then micro-tiles $C U^{(r)}$ to form $O^{(r)} = B_0^{(r)} + C U^{(r)}$. This finite polynomial is algebraically exact. Twig matches SGLang-Tree’s BF16 input/output and FP32 recurrent-state and accumulation precision, with FP32 intermediate factors.

**Operand lifetime and on-chip reuse.** The CTA releases $S_{\mathrm{pre}}^{(r)}$ after the two state products and no longer needs $P$ or $\beta$ after forming $B_0^{(r)}$ and $R^{(r)}$. $G$ remains live only during propagation, while $C$ is loaded for the final readout. The register tiles for $B_0^{(r)}$ and $U^{(r)}$ survive until output construction. $B_0^{(r)}$, $R^{(r)}$, and $Z^{(m)}$ are never written to HBM. Only the final $O^{(r)}$ tile and the $U^{(r)}$ tile required by state commit leave the CTA.

**Two-dimensional resource tiling.** The value width $b_v$ balances CTA concurrency against reuse. Wider tiles amortize factor reads and setup but enlarge register and shared-memory footprints. Narrower tiles expose more CTAs but duplicate those costs. The key dimension is traversed in $b_k$-wide chunks with a single-stage pipeline, retaining only the current $Q/K$ chunk and matching $S_{\mathrm{pre}}^{(r)}$ slice. Wider chunks reduce partial accumulations at the cost of more transient storage. Together, the widths bound the CTA working set by $M_{\mathrm{CTA}} = \Theta(\tilde{T}^2 + \tilde{T}b_v + b_k(\tilde{T} + b_v))$, and expose $H N_v$ CTAs per request. Twig selects $(b_k, b_v)$ from compile-time configurations to balance resource use, concurrency, and reuse.

### C. Fused Tree-Verification Pipeline

Sections IV-A–IV-B parallelize the recurrent core in Eq. (1). A complete Gated DeltaNet layer also executes the short causal convolution introduced in § II-A and surrounding gate and layout operations. Twig organizes the complete tree execution into one round-level topology step followed by three per-layer GPU stages: (1) tree-parallel convolution and gate preparation, (2) factor construction, and (3) value-tiled solve and readout.

**Round-level topology preprocessing.** The parent map, $M^-$, $M^+$, and maximum depth depend only on the tree. Twig builds them once per request and round and reuses them across layers and heads. Fixed buffers avoid repeated transitive closure and support captured graphs.

**Stage 1: Tree-parallel convolution and gate preparation.** On a linear sequence, the convolution reads a fixed number of preceding tokens. For a proposal-tree node, these inputs lie on its root-to-node path, not at adjacent positions in the flattened tree. Each (node, channel tile) program follows parent links and fuses convolution, bias, SiLU, and gate preparation. All nodes execute concurrently; the fixed kernel width makes per-node work independent of proposal-tree depth.

**Stage 2: Factor construction.** One producer constructs $G, C$ per layer and head for reuse by all value tiles.

**Stage 3: Value-tiled solve and readout.** Value-tiled CTAs produce $O$ and compact $U$ commit factors. Normalization, path decay, and layout conversion are folded into these stages. Request indices select canonical head-major states. The factor/solve boundary avoids redundant construction of $G, C$ across tiles.

### D. Factorized Linear-State Storage and Commit

Fig. 7. Factorized speculative-state lifecycle.

Fig. 7 follows the state data across verification, sampling, and commit. Unlike an append-only KV cache, a linear-attention state is one large mutable summary. Forking it for every proposal node would require a full $d_k \times d_v$ snapshot per head and branch. Twig instead keeps one committed state per active request and layer in an HBM slot. This $S_{\mathrm{pre}}$ remains immutable throughout verification, so no branch owns a private state or requires rollback. Slots use the serving runtime’s canonical $[H, d_v, d_k]$ layout. Verification reads the existing slot, and commit overwrites it only after the accepted path is known. The verification kernel’s $U$ output directly feeds the state lifecycle shown in Fig. 7.

**Factorized speculative states.** Materializing $T$ candidate states has space complexity $\Theta(T H d_k d_v)$. By Lemma 1, Twig retains only the node factors $P, K, U$ in addition to the single committed state, reducing the speculative-state storage complexity to

$$\underbrace{\Theta(H d_k d_v)}_{\text{committed state}} + \underbrace{\Theta(T H (d_k + d_v + 1))}_{\text{tree factors}}. \tag{9}$$

For grouped key heads, each shared $K$ factor is counted once. When $d_k = d_v = d_s$, a full state costs $\Theta(H d_s^2)$ elements per branch, whereas one factorized node costs only $\Theta(2 H d_s)$. The advantage therefore grows with the state dimension rather than relying on a particular proposal-tree shape.

Canonical states persist with requests, $P, K, U$ until acceptance, and $G, C$ and Neumann workspaces only within a layer. Scratch is reused across layers and rounds. Rejected branches consume no state-cache slots, making state-cache capacity independent of draft-node count.

**Accepted-path commit.** For one head, suppose verification selects terminal node $a$. Let $P(a) = A(a) \cup \{a\}$ be its accepted path, let $K_a \in \mathbb{R}^{|P(a)|\times d_k}$ and $U_a \in \mathbb{R}^{|P(a)|\times d_v}$ stack the path factors in topological order, and define $D_a = \mathrm{diag}(P_a/P_j)_{j \in P(a)}$. Lemma 1 reconstructs the only state that must persist:

$$S_{\mathrm{new}} = P_a S_{\mathrm{pre}} + (D_a K_a)^\top U_a. \tag{10}$$

Twig compacts the accepted path once per round and evaluates the second term as one tensor-core matrix multiplication. The selected path is shared across all linear layers, allowing their commits to be folded into one device launch that writes each layer’s canonical cache slot. The old state remains readable until this launch completes, so no additional state snapshot or copy-on-write slot is needed. If no draft token is accepted, the slot retains $S_{\mathrm{pre}}$ unchanged.

## V. SYSTEM OPTIMIZATION

Beyond parallel tree execution, serving must decide how much work to admit across concurrent requests and map the resulting irregular forest to a graph-captured GPU iteration. Twig combines hardware-aware batch-level scheduling with a device-resident production runtime.

### A. Hardware-Aware Batch-Level Verification Scheduling

**Separating capacity from proposal utility.** Given one candidate tree per request, the scheduler answers two distinct questions: how many nodes the hybrid target can verify in its hardware-efficient regime, and which nodes should consume that capacity. A node count alone is not a stable cost model. For request $i$, let $n_i$, $L_i$, and $d_i$ denote its selected node count, committed KV length, and tree depth; let $N = \sum_i n_i$. The target latency can be viewed as

$$T_{\mathrm{ver}}(n, L, d) = T_{\mathrm{full}}(n, L) + T_{\mathrm{linear}}(n, d) + T_{\mathrm{dense}}(N) + T_{\mathrm{other}}(N). \tag{11}$$

Full-attention layers read the committed prefixes, so their dominant KV work depends on both $n_i$ and $L_i$. Recurrent layers avoid this prefix scan, but their tree interaction and propagation schedules depend on $n_i$ and $d_i$. The shared projections and MLPs batch all $N$ nodes and cross from weight-bandwidth-bound to compute-bound execution at a platform-specific operating point. Our contribution is a hybrid-attention verification budget that calibrates the combined cost of full-attention, recurrent, and dense operators to determine total admitted work across requests.

**Startup calibration of verification capacity.** The serving engine’s standard startup procedure determines the model, GPU, parallelism, and execution settings. Twig uses these settings to calibrate during warmup. For each supported runtime configuration $c$, it measures complete target-forward latency $T_{\mathrm{ver}}(N \mid c)$ over the engine’s default CUDA Graph capacity set $\mathcal{G}$ and ordinary one-token-per-request decode latency $T_{\mathrm{dec}}(c)$. Both include recurrent propagation, full attention, MLPs, and communication under the deployed kernels and CUDA Graphs. Twig selects the batch-wide capacity

$$B_{\mathrm{ver}}(c) = \max \left\{ N \in \mathcal{G} : T_{\mathrm{ver}}(N \mid c) \le (1 + \epsilon) T_{\mathrm{dec}}(c) \right\}, \tag{12}$$

where $\epsilon$ bounds the additional target-forward latency relative to ordinary decoding. We set the default allowance to $\epsilon = 0.05$. Calibration adds at most 2.9% to engine startup time. At runtime, batching metadata selects the calibrated batch-wide capacity $B_{\mathrm{ver}}(c)$.

**Batch-wide utility allocation.** The calibrated capacity fixes the total verification work; Twig then distributes it according to the drafter’s estimate of node utility. For node $v$, let $P(v)$ be its root-to-$v$ path and $\pi(u)$ the parent of node $u$. We score node $v$ as $\rho(v) = \prod_{u \in P(v)} p_{\mathrm{draft}}(u \mid \pi(u))$, the probability assigned by the drafter to reaching $v$ along its complete path. After retaining the root of each active tree, a global selection fills the remaining capacity with the highest-scoring nodes across the batch. Because a descendant’s cumulative probability cannot exceed its parent’s, the selected nodes of each request are prefix-connected without a separate repair pass. A segmented count of the selected nodes produces a variable budget $q_i$ for each request while preserving the fixed batch total. This allocation maximizes the retained cumulative probability mass under the calibrated capacity, shifting work toward the most promising continuations. The selector is implemented with fixed-shape device top-$k$ and scatter operations, allowing allocation to remain inside the captured GPU iteration.

### B. Production-Engine Integration

We integrate Twig into SGLang, one of the most widely deployed production LLM inference engines, with approximately 6.2 kLoC of Python and Triton [45] code. The implementation comprises parallel verification kernels that can be readily ported to other inference engines, together with deep optimizations to SGLang’s speculative-decoding and execution runtime.

**CUDA Graph-native packed-forest execution.** The integration connects Twig’s verifier to SGLang’s GDN backend, EAGLE loop, CUDA Graph runners, and linear-state pool. The serving engine already configures the maximum proposal depth at startup. Twig JIT-compiles its kernel for this depth, accommodating runtime tree variation within it. The allocator’s selected node IDs and per-request budgets feed a device-side materializer, which topologically packs the variable-sized trees into one flat-ragged forest. Request offsets, parent indices, and compact ancestor metadata describe the forest without changing its total capacity. A request-aware block map then emits only verification tiles internal to each request, so compacting the storage also reduces the work presented to the recurrent kernels. The same packed topology drives full-attention layers through SGLang’s tree-attention path and recurrent layers through Twig’s parallel verifier. Consequently, fixed-capacity CUDA Graphs retain fixed addresses and kernel shapes while the node allocation and tree topology vary from round to round.

**Unified cross-layer state commit.** Each recurrent layer writes its compact $P, K, U$ factors directly into a fixed region of a preallocated contiguous GPU buffer. Target sampling produces one accepted path descriptor per request, and device-side compaction maps these paths to the corresponding packed rows. A single batched launch consumes the descriptors across recurrent layers to evaluate Eq. (10), while SGLang commits the matching KV entries for full-attention layers. The buffer is reused by the next round, providing a common data path from verification to both hybrid-model state representations.

**Bubble-free GPU execution.** Selection, forest materialization, target execution, sampling, path compaction, and KV/GDN state commit remain on the GPU as one captured execution flow. This eliminates host-induced synchronization gaps and allows the CPU scheduler to prepare subsequent work while the current target iteration executes. The GPU pipeline therefore remains continuously supplied across speculative rounds, sustaining high utilization.

TABLE IV

MODEL DEPLOYMENT WITH MTP PARAMETERS AND WEIGHT MEMORY.

| Model | MTP params / GB | A100 4×80 GB | GB10 128 GB |
|---|---|---|---|
| Qwen3.5-4B | 120M / 0.241 | TP1 | TP1 |
| Qwen3.5-9B | 243M / 0.487 | TP1 | TP1 |
| Qwen3.5-27B | 425M / 0.849 | TP1 | TP1 |
| Qwen3.5-122B-A10B | 2.52B / 5.05 | TP4 | – |

## VI. EVALUATION

After describing the experimental setup (§ VI-A), we evaluate end-to-end decode throughput (§ VI-B), generality across workloads (§ VI-C), generality across models (§ VI-D), and real-world online agent serving (§ VI-E). We then isolate parallel-verification kernel efficiency (§ VI-F), validate the hardware-aware verification budget through sensitivity analysis (§ VI-H), validate numerical accuracy (§ VI-I), and quantify each design’s contribution through an ablation study (§ VI-J).

### A. Evaluation Setup

**Platforms and models.** We use two platforms with distinct compute-to-memory ratios:

- *A100.* One server with four NVLink-connected NVIDIA A100 80 GB SXM4 GPUs, each with 312 FP16/BF16 TFLOP/s and 2.04 TB/s HBM2e bandwidth.
- *GB10.* One NVIDIA DGX Spark system powered by the GB10 Grace Blackwell Superchip, with 256 FP16/BF16 TFLOP/s and 128 GB of coherent LPDDR5x at 273 GB/s.

Table IV maps four Qwen3.5 [38] models, from 4B to 122B parameters, to these platforms. We use each Qwen3.5 model’s native multi-token-prediction (MTP) head as the drafter, execute unquantized weights, and use NVLink-connected tensor parallelism (TP) [29] only for Qwen3.5-122B-A10B.

**Baselines.** We compare against three baselines in SGLang [40], one of the most widely deployed production LLM serving engines. *SGLang-AR* performs standard autoregressive decoding. *SGLang-Tree* uses SGLang’s native tree-speculative decoding path. *AdaServe* [23] is a state-of-the-art tree-speculative serving system. Because its open-source implementation does not support the evaluated hybrid-attention models, we port and optimize it in SGLang. For Qwen3.5, all tree methods use the same native MTP drafter, model weights, sampling configuration, and total proposal-token budget, while retaining their respective node-selection and pruning policies. We set top-$k = 4$ and the maximum depth to 8.

**Workloads.** Offline experiments span code (MBPP), dialogue (ShareGPT), mathematical reasoning (GSM8K), and summarization (CNN/DailyMail) [3], [8], [39], [42]. For online experiments, we replay a real-world coding-agent workload: OpenHands [47] sessions from NVIDIA Open-SWE-Traces [2].

**Metrics and methodology.** For offline serving, we hold the active batch size fixed and report decode throughput in accepted output tokens per second. For online serving, we report time to first token (TTFT), including queueing and prefill, and time per output token (TPOT) after the first token. All measurements use repeated runs.

### B. End-to-End Decode Throughput

We evaluate end-to-end offline decode throughput on MBPP using all four systems. Figs. 8 and 9 cover all 28 configurations.

Fig. 8. A100 MBPP throughput across Qwen3.5 models and batch sizes.

Fig. 9. GB10 MBPP throughput across models and batch sizes. OOM indicates out of memory.

**Twig consistently improves decode throughput.** Across all configurations, it achieves a geometric-mean speedup of 2.74× over SGLang-AR and 1.26× over the strongest speculative baseline. On A100, its peak speedups over SGLang-AR, SGLang-Tree, and AdaServe are 3.62×, 1.41×, and 1.39×, respectively; on GB10, the corresponding peak speedups reach 4.72×, 2.03×, and 2.06×. Twig delivers the highest throughput across the single-GPU deployments and in the 122B TP4 deployment, demonstrating that its benefits extend to tensor-parallel execution. Table III further shows that our pruning method consistently attains higher MAT than both speculative baselines across all four models.

TABLE III

MEAN ACCEPTED TOKENS (MAT) ON MBPP.

| Model | SGLang-Tree | AdaServe | Twig |
|---|---|---|---|
| Qwen3.5-4B | 6.29 | 6.35 | 6.38 |
| Qwen3.5-9B | 6.76 | 6.82 | 6.88 |
| Qwen3.5-27B | 6.56 | 6.61 | 6.62 |
| Qwen3.5-122B-A10B | 6.31 | 6.39 | 6.40 |

The parallel verification kernel substantially accelerates tree verification. On platforms with a higher compute-to-memory ratio, memory-bound decoding leaves more compute headroom for a larger proposal budget. At these larger budgets, Twig’s parallel verifier delivers even greater speedups by efficiently absorbing the increased verification workload. On GB10, its speedup over the strongest speculative baseline increases from 1.11–1.14× at batch size 1 to 1.70–2.03× at batch size 8.

Factorized state management expands the feasible batching capacity while preserving exact, lossless verification semantics. Table VI reports the additional memory used by tree speculation after subtracting AR and MTP-drafter memory. The results match the transient-state analysis in Table I: Twig reduces this overhead by 74.0–88.5% relative to AdaServe, freeing 6.26–18.58 GiB for serving caches. The 122B row aggregates the four GPUs used for TP4. This additional capacity allows Twig to run Qwen3.5-27B at batch size 8 without OOM on either platform, whereas both speculative baselines OOM.

TABLE VI

MEASURED NON-CACHE SPECULATION OVERHEAD ON A100 AT BATCH SIZE 4 WITH 128 PROPOSAL NODES (GIB). LOWER IS BETTER.

| Model | SGLang-Tree | AdaServe | Twig |
|---|---|---|---|
| Qwen3.5-4B | 8.72 | 7.79 | **1.53** |
| Qwen3.5-9B | 8.74 | 7.81 | **1.55** |
| Qwen3.5-27B | 24.00 | 21.00 | **2.42** |
| Qwen3.5-122B-A10B | 28.04 | 25.04 | **6.52** |

### C. Generality Across Workloads

Following the setup in § VI-B, we evaluate the other three workloads at batch size 4.

The workloads vary substantially in prediction difficulty, yielding MATs from 4.98 on CNN/DailyMail to 7.08 on GSM8K (Fig. 10 and Table V). Relative to SGLang-AR, Twig achieves 1.98×–3.36× speedups on A100 and 2.85×–4.12× on GB10. Relative to the faster speculative baseline, the corresponding speedups are 1.15×–1.20× and 1.38×–1.45×. Overall, Twig accelerates decoding across diverse workloads.

Fig. 10. Qwen3.5-27B throughput across workloads on A100 and GB10 at batch size 4.

TABLE V

MAT ACROSS GENERATION WORKLOADS.

| Dataset | SGLang-Tree | AdaServe | Twig |
|---|---|---|---|
| MBPP | 6.57 | 6.68 | 6.70 |
| GSM8K | 7.07 | 7.08 | 7.08 |
| ShareGPT | 5.31 | 5.50 | 5.51 |
| CNN/DailyMail | 4.71 | 4.95 | 4.98 |

### D. Generality Across Models

We evaluate Twig beyond Qwen3.5 on Kimi Linear [44], Ling-3.0-flash [13], and Nemotron-3.5-Lightning [30]. The first two use Kimi Delta Attention (KDA), and Nemotron uses Mamba-2, covering major hybrid-LLM linear recurrences alongside Qwen3.5’s Gated DeltaNet. Each variant needs approximately ten lines of operator-specific core-kernel adaptation. Kimi Linear uses the block-diffusion drafter DFlash [6], while Ling and Nemotron use native MTP heads.

In Fig. 12a, Twig improves decode throughput over SGLang-Tree by 12.3%, 13.1%, and 7.3% on Kimi Linear, Ling, and Nemotron, respectively. Parallel matrix operations replace node-serial state updates, accelerating recurrent verification by 2.84×, 4.40×, and 3.77× (Fig. 12b).

Fig. 12. Hybrid-model evaluation.

### E. Real-World Online Agent Serving

We replay multi-turn Open-SWE-Traces sessions using the largest model supported by each platform: Qwen3.5-122B-A10B on A100 and Qwen3.5-27B on GB10. Following standard LLM-serving methodology [1], session start times follow a Poisson process, and every system receives the same arrival trace on each platform. Fig. 11 reports mean, p50, and p99 TTFT and TPOT.

Fig. 11. Mean, p50, and p99 online latency on Open-SWE-Traces, using Qwen3.5-122B-A10B on A100 and Qwen3.5-27B on GB10. Lower is better.

Twig reduces mean TTFT and TPOT against every baseline. Compared with SGLang-AR, it lowers mean TTFT by 15.8%–64.3% and mean TPOT by 37.6%–67.6% across the two platforms. Against SGLang-Tree, the corresponding reductions are 63.5%–67.6% and 33.8%–50.3%, while against AdaServe they are 61.3%–73.3% and 28.9%–49.9%.

Twig’s factorized state representation leaves substantially more memory for the KV cache, reducing repeated prefills and thus improving TTFT. Each agent turn extends a long prefix shared with its preceding turns, so evicting a cached prefix forces a repeated prefill and directly increases TTFT. Existing tree systems reserve a recurrent-state snapshot for every proposal, incurring 82–99× the transient-memory footprint of Twig (Table I) and leaving less capacity for reusable prefixes.

By retaining only factorized updates, Twig attains 90.8% and 92.6% prefix-cache hit rates on A100 and GB10. SGLang-Tree reaches 69.7% and 58.3%, while AdaServe reaches 69.3% and 59.8%. Twig thus recovers 21.1 to 34.3 percentage points of cache hits and nearly matches SGLang-AR’s 89.8% and 93.3%, despite verifying a proposal tree.

Under continuous batching, TTFT and TPOT interact through the shared execution stream, and Twig improves both. TTFT consists of queueing and prefill: compared with SGLang-AR, Twig’s lower TPOT releases batch slots sooner and shortens queueing, while its factorized state preserves a comparable prefix-cache hit rate and avoids additional prefills. Conversely, fewer prefills also reduce interference with active decoding, reinforcing the TPOT improvement.

Fig. 13 sweeps Poisson session arrival rates from 0.005 to 0.05 s<sup>−1</sup> on four A100 GPUs using eight fixed 40-turn sessions averaging 19,169 input and 134 output tokens. Turns execute sequentially within sessions, with at most four concurrent requests. Different state footprints leave 79,872 KV-cache tokens for SGLang-Tree and 262,144 for Twig. At the lowest load with lower cache pressure, both achieve 96.01% cache hits, yet Twig reduces mean TTFT/TPOT by 11.1%/6.5%. As load increases, Twig maintains 96.01% hits while Tree falls to 45.32%, with mean TTFT/TPOT reductions reaching 79.0%/33.3%. At the highest load, p50 and p99 TTFT/TPOT fall by 74.8%/12.1% and 67.1%/64.8%, respectively. Across the seven rates, mean and p99 full-request latency, including prefill, decrease by 34.6% and 33.3% over SGLang-Tree. With the joint SLO of TTFT ≤ 2 s and TPOT ≤ 30 ms, highest-load attainment is 75.31% versus Tree’s 35.31%, yielding 4.08× goodput in SLO-compliant requests per second.

Fig. 13. Online load sensitivity on Qwen3.5-122B-A10B/A100.

### F. Parallel Verification Kernel Efficiency

To isolate parallel recurrent verification, we compare the value-tiled verifier from § IV-B with SGLang-Tree’s serial delta-rule verifier on Qwen3.5-9B under the same proposal tree and drafter output. Table VII reports complete-core latency and solve-kernel metrics, both collected using nsys [34] and ncu [33]; $B$ denotes batch size.

TABLE VII

PER-LAYER GATED DELTANET TREE-VERIFICATION EFFICIENCY ON QWEN3.5-9B.

| Plat. | $B$ | Latency (µs) Serial | Latency (µs) Twig | Speedup | Occupancy Serial | Occupancy Twig | L1/shared Serial | L1/shared Twig |
|---|---|---|---|---|---|---|---|---|
| A100 | 1 | 174 | 50.6 | **3.4×** | 1.9% | 15.0% | 14.7% | 60.8% |
| A100 | 16 | 822 | 110 | **7.5×** | 11.4% | 41.4% | 51.3% | 93.5% |
| GB10 | 1 | 333 | 66.6 | **5.0×** | 6.6% | 43.1% | 10.1% | 34.6% |
| GB10 | 16 | 3420 | 443 | **7.7×** | 16.4% | 58.9% | 12.5% | 36.8% |

Across both platforms, Twig accelerates the complete verification core by 3.4×–7.7×. The speedup rises from 3.4× and 5.0× at $B = 1$ to 7.5× and 7.7× at $B = 16$ on A100 and GB10, respectively. This scaling follows from removing the parent-to-child critical path within every proposal tree, which exposes node-level parallelism both within and across requests.

The closed-form solver exposes node-level parallelism, converting proposal nodes into independently schedulable GPU work and increasing achieved occupancy by 3.6×–7.9× across the four settings. By keeping the main verification work on chip rather than materializing full recurrent states in HBM, the factorized, value-tiled path increases L1/shared-memory throughput by 1.8×–4.1×. At $B = 16$, it writes 9.8 MB per layer instead of 824 MB, an 84× reduction. State materialization consumes 38% and 86% of serial verification time on A100 and GB10, respectively, explaining the larger benefit on GB10’s lower-bandwidth unified memory.

Factorization adds one batched commit over only the accepted path. The commit runs once per target-model forward and accounts for less than 0.5% of its latency.

With batch size four on A100, a draft forward averages 1.07 and 0.85 ms for Qwen3.5-4B and 122B-A10B, respectively, compared with 11.46 and 34.82 ms for a target verification forward. Draft-model execution, including accepted-path extension, takes 35.8% and 15.0% of speculative-round time.

Table VIII reports GPU power measured using NVML [31] for the offline experiments in § VI-B at batch size one. Twig reduces energy per token by 22.3% on Qwen3.5-9B and 12.8% on 122B-A10B.

TABLE VIII

GPU ENERGY ESTIMATES AT BATCH SIZE ONE ON A100.

| Model | SGLang-Tree tok/s | W | J/token | Twig tok/s | W | J/token | Saving |
|---|---|---|---|---|---|---|---|
| 9B | 190.10 | 278 | 1.465 | 268.00 | 305 | **1.137** | **22.3%** |
| 122B-A10B | 139.95 | 959 | 6.852 | 179.65 | 1,074 | **5.977** | **12.8%** |

### G. Alternative Parallel Verifiers

Fig. 14 compares alternative parallel verifiers on Qwen3.5-9B/A100. Layer-sync (LS) batches independent nodes at each tree depth. Ancestor-masked verification (AM) adds ancestor masking to Gated DeltaNet’s sequence-parallel prefill kernel [51]. S and R apply Twig’s compact state management and runtime optimizations to both alternatives.

Fig. 14. Parallel tree-verification alternatives. Tree denotes SGLang-Tree, LS denotes layer-sync, and AM denotes ancestor-masked sequence-parallel verification. S and R denote compact state management and runtime optimizations.

Twig accelerates kernel execution by 3.41× over LS+S and 2.69× over AM+S, with decode gains of 17.9% and 12.1% over their S/R variants. Tree already parallelizes across requests, heads, and value tiles. In ncu profiles, LS raises time-weighted occupancy from 6.9% to 10.1%, but issued warps per scheduler per cycle fall from 0.23 to 0.21. Additional level boundaries and state transfers outweigh the extra node parallelism. AM moves intermediates between separate factor-construction, solve, and readout kernels, while Twig fuses propagation and readout in one CTA.

### H. Sensitivity Analysis

Fig. 15 evaluates tree-shape sensitivity on Qwen3.5-9B/A100 at batch size four. With top-$k$ four and total budget 128, increasing depth from four to sixteen modestly raises Twig’s kernel time from 62.6 to 80.1 µs, retaining 3.37–4.46× kernel speedups and 13.1–26.3% higher decode throughput over SGLang-Tree. Beyond depth eight, drafting cost outweighs additional acceptance, reducing both systems’ throughput.

Fig. 15. Tree-shape sensitivity on Qwen3.5-9B/A100.

At depth eight and total budget 64, varying $k = 2, 4, 8$ keeps Twig’s kernel time within 42.4–42.6 µs, with 2.88–3.06× speedups over SGLang-Tree, showing stable verification efficiency across branching settings. Decode throughput peaks at $k = 4$ and improves by 10.5–14.7% over SGLang-Tree across the sweep.

Fig. 16a varies the total node budget from 32 to 256 at batch size four, depth eight, and top-$k$ four, retaining 1.62–4.20× kernel speedups and 7.7–29.8% decode gains over SGLang-Tree. Larger budgets expose more paths until execution cost outweighs acceptance. At batch size eight (Fig. 16b), throughput peaks at 128 total nodes on A100 and 256 on GB10, supporting Fig. 1(c) and validating § V-A’s design. Runtime linear-kernel latency deviates from calibration by at most 11.7%, and selected budgets perform within 1.2% of the mixed-batch oracle end to end.

Fig. 16. Verification-budget sensitivity on Qwen3.5-9B. $B$ denotes batch size.

### I. Numerical Accuracy

Following prior work [41], we measure state and output errors against an FP64 sequential reference. For logits, only linear recurrences use FP64 in the reference forward. Normalized root mean squared error (NRMSE) divides the Euclidean error norm by the reference norm. Table IX reports maxima across sampled tensors. Twig and SGLang-Tree exhibit errors of the same order, with state, output, and logit NRMSE below 5×10<sup>−7</sup>, 2.3×10<sup>−3</sup>, and 1.5×10<sup>−2</sup>, respectively. State and output bounds hold across depths 4–16, gate distributions, and model scales 4B/9B/27B. MBPP code generation and GSM8K mathematical reasoning show comparable accuracy, with relative differences below 0.5% from SGLang-Tree. During 4,096-token generation, paired serial-verification checks find 0.20% top-1 mismatch across 2,048 candidate nodes and identical acceptance decisions in all 64 sampled rounds.

TABLE IX

NUMERICAL ACCURACY AND TASK QUALITY ON QWEN3.5-9B.

| Metric | SGLang-Tree | Twig |
|---|---|---|
| State NRMSE | 1.48×10<sup>−7</sup> | 4.42×10<sup>−7</sup> |
| Output NRMSE | 1.76×10<sup>−3</sup> | 2.24×10<sup>−3</sup> |
| Logit NRMSE | 1.48×10<sup>−2</sup> | 1.49×10<sup>−2</sup> |
| MBPP pass@1 | 68.2% | 68.4% |
| GSM8K accuracy | 95.2% | 95.6% |

### J. Component Ablation

Fig. 17 cumulatively adds Twig’s three designs to SGLang-Tree under the online agent workload. The ablation starts from a fixed total proposal budget of 192, midway between the optimal budgets of 128 on A100 and 256 on GB10.

Fig. 17. Cumulative online ablation of Twig’s three designs over SGLang-Tree.

Hardware-aware budgeting improves throughput by 5.3% on A100 and 10.7% on GB10 while retaining the serial verifier and state representation. It stops batch expansion when additional proposal cost outweighs expected acceptance, isolating the benefit of platform-matched budgets.

Parallel verification raises cumulative gains to 1.21× on A100 and 1.30× on GB10. Removing parent-to-child serialization exposes cross-request and intra-tree parallelism among the budgeted branches, outperforming budgeting alone.

Factorized state management raises cumulative speedups to 1.59× on A100 and 2.23× on GB10. At A100’s 128-token budget, it reduces Qwen3.5-122B-A10B’s transient state from 18.0 to 0.18 GiB, freeing 17.8 GiB for KV cache. GB10 benefits more from its tighter memory capacity and improved cache hits (§ VI-E). Together, the three designs select useful proposals, verify them in parallel, and preserve reusable agent state.

## VII. RELATED WORK

**Tree speculative decoding.** Speculative decoding accelerates autoregressive inference by verifying a sequence of drafted tokens in parallel [5], [9], [18], [19], [24], [46], [57]. Among these methods, tree speculation stands out for longer accepted paths and greater speedups [4], [7], [21], [22]. Medusa [4] and EAGLE-3 [22] generate branches with learned predictors, while Sequoia [7], EAGLE-2 [21], Yggdrasil [10], and GTO [12] optimize static or probability-aware tree topologies. SpecInfer [28] and DeFT [53] reduce target-side verification cost. These works do not transfer to recurrent linear attention, which exposes no attention matrix [28], [53]. AdaServe [23] allocates proposal budgets across requests to meet SLO requirements.

**Hybrid-attention model serving.** vLLM [17], SGLang [59], and related systems optimize batching, caching, and GPU execution [1], [15], [36], [37], [54], [60]. For hybrid models, Marconi [35] caches recurrent prefixes, while HLX [14] and Pimba [16] specialize Transformer–SSM execution. STree [49] composes diagonal SSM transitions over proposal trees, but this algebra does not extend to the token-dependent, non-diagonal recurrence of gated linear attention. DeltaNet [52] and Gated DeltaNet [51] use compact triangular formulations for sequence-parallel computation. Twig differs in three aspects. First, dependencies follow tree ancestry rather than sequence chunks. Second, bounded tree depth enables fused finite-Neumann propagation and readout on GPU value tiles. Third, factorized speculative states share ancestor updates across branches and reconstruct only the accepted state at commit.

## VIII. CONCLUSION

Twig combines closed-form parallel verification, factorized accepted-branch state management, and hardware-aware batch-wide budgeting for hybrid-attention LLMs. Integrated into SGLang, it accelerates linear-attention verification by up to 7.7× and reduces transient state memory by 82–99×. Against the strongest tree-serving baseline, Twig achieves up to 2.03× throughput and online-agent latency reductions reaching 67.6% for TTFT and 49.9% for TPOT.

## ACKNOWLEDGMENTS

This work was supported by Ant Group Research Intern Program.

## REFERENCES

- [1] A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. Gulavani, A. Tumanov, and R. Ramjee, “Taming Throughput-Latency tradeoff in LLM inference with Sarathi-Serve,” in *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)*. Santa Clara, CA: USENIX Association, Jul. 2024, pp. 117–134. [Online]. Available: https://www.usenix.org/conference/osdi24/presentation/agrawal
- [2] W. U. Ahmad, N. Ludwig, S. Majumdar, and B. Ginsburg, “Open-swe-traces: Advancing dual-mode multilingual distillation for software engineering agents,” 2026. [Online]. Available: https://arxiv.org/abs/2606.16038
- [3] J. Austin, A. Odena, M. Nye, M. Bosma, H. Michalewski, D. Dohan, E. Jiang, C. Cai, M. Terry, Q. Le, and C. Sutton, “Program synthesis with large language models,” 2021. [Online]. Available: https://arxiv.org/abs/2108.07732
- [4] T. Cai, Y. Li, Z. Geng, H. Peng, J. D. Lee, D. Chen, and T. Dao, “Medusa: Simple LLM inference acceleration framework with multiple decoding heads,” in *Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024*, ser. Proceedings of Machine Learning Research, R. Salakhutdinov, Z. Kolter, K. A. Heller, A. Weller, N. Oliver, J. Scarlett, and F. Berkenkamp, Eds., vol. 235. PMLR / OpenReview.net, 2024, pp. 5209–5235. [Online]. Available: https://proceedings.mlr.press/v235/cai24b.html
- [5] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper, “Accelerating large language model decoding with speculative sampling,” 2023. [Online]. Available: https://arxiv.org/abs/2302.01318
- [6] J. Chen, Y. Liang, and Z. Liu, “DFlash: Block diffusion for flash speculative decoding,” 2026. [Online]. Available: https://arxiv.org/abs/2602.06036
- [7] Z. Chen, A. May, R. Svirschevski, Y. Huang, M. Ryabinin, Z. Jia, and B. Chen, “Sequoia: Scalable, robust, and hardware-aware speculative decoding,” *arXiv preprint arXiv:2402.12374*, 2024.
- [8] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman, “Training verifiers to solve math word problems,” 2021. [Online]. Available: https://arxiv.org/abs/2110.14168
- [9] F. Gloeckle, B. Youbi Idrissi, B. Roziere, D. Lopez-Paz, and G. Synnaeve, “Better & faster large language models via multi-token prediction,” in *Proceedings of the 41st International Conference on Machine Learning*, ser. Proceedings of Machine Learning Research, R. Salakhutdinov, Z. Kolter, K. Heller, A. Weller, N. Oliver, J. Scarlett, and F. Berkenkamp, Eds., vol. 235. PMLR, 21–27 Jul 2024, pp. 15 706–15 734. [Online]. Available: https://proceedings.mlr.press/v235/gloeckle24a.html
- [10] Y. Guan, C. Yu, S. Fang, W. Hu, Z. Pan, Z. Wang, Z. Liu, Y. Zhou, Y. Ding, M. Guo, and J. Leng, “Yggdrasil: Bridging dynamic speculation and static runtime for latency-optimal tree-based LLM decoding,” in *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025. [Online]. Available: https://openreview.net/forum?id=4E3I17pNEl
- [11] Y. He, H. Mao, C. Giannoula, M. Sadrosadati, J. Gómez-Luna, H. Li, X. Li, Y. Wang, and O. Mutlu, “Papi: Exploiting dynamic parallelism in large language model decoding with a processing-in-memory-enabled computing system,” in *Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2*, ser. ASPLOS ’25. New York, NY, USA: Association for Computing Machinery, 2025, p. 766–782. [Online]. Available: https://doi.org/10.1145/3676641.3716009
- [12] S. Hu, J. Li, Z. Lu, and P. Zhou, “Bridging draft policy misalignment: Group tree optimization for speculative decoding,” in *The Fourteenth International Conference on Learning Representations*, 2026. [Online]. Available: https://openreview.net/forum?id=dwPdYFqVWO
- [13] inclusionAI, “Ling-3.0-flash,” https://huggingface.co/inclusionAI/Ling-3.0-flash, 2026.
- [14] I.-J. Jung, G. Yang, J. Min, and J.-Y. Kim, “Hlx: A unified pipelined architecture for optimized performance of hybrid transformer-mamba language models,” in *Proceedings of the 58th IEEE/ACM International Symposium on Microarchitecture*, ser. MICRO ’25. New York, NY, USA: Association for Computing Machinery, 2025, p. 461–475. [Online]. Available: https://doi.org/10.1145/3725843.3756115
- [15] A. K. Kamath, R. Prabhu, J. Mohan, S. Peter, R. Ramjee, and A. Panwar, “Pod-attention: Unlocking full prefill-decode overlap for faster llm inference,” in *Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2*, ser. ASPLOS ’25. New York, NY, USA: Association for Computing Machinery, 2025, p. 897–912. [Online]. Available: https://doi.org/10.1145/3676641.3715996
- [16] W. Kim, Y. Lee, Y. Kim, J. Hwang, S. Oh, J. Jung, A. Huseynov, W. G. Park, C. H. Park, D. Mahajan, and J. Park, “Pimba: A processing-in-memory acceleration for post-transformer large language model serving,” in *Proceedings of the 58th IEEE/ACM International Symposium on Microarchitecture*, ser. MICRO ’25. New York, NY, USA: Association for Computing Machinery, 2025, p. 292–307. [Online]. Available: https://doi.org/10.1145/3725843.3756121
- [17] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica, “Efficient memory management for large language model serving with pagedattention,” in *Proceedings of the 29th Symposium on Operating Systems Principles*, ser. SOSP ’23. New York, NY, USA: Association for Computing Machinery, 2023, p. 611–626. [Online]. Available: https://doi.org/10.1145/3600006.3613165
- [18] Y. Leviathan, M. Kalman, and Y. Matias, “Fast inference from transformers via speculative decoding,” in *Proceedings of the 40th International Conference on Machine Learning*, ser. Proceedings of Machine Learning Research, A. Krause, E. Brunskill, K. Cho, B. Engelhardt, S. Sabato, and J. Scarlett, Eds., vol. 202. PMLR, 23–29 Jul 2023, pp. 19 274–19 286. [Online]. Available: https://proceedings.mlr.press/v202/leviathan23a.html
- [19] C. Li, Z. Zhou, S. Zheng, J. Zhang, Y. Liang, and G. Sun, “Specpim: Accelerating speculative inference on pim-enabled system via architecture-dataflow co-exploration,” in *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3*, ser. ASPLOS ’24. New York, NY, USA: Association for Computing Machinery, 2024, p. 950–965. [Online]. Available: https://doi.org/10.1145/3620666.3651352
- [20] S. Li, Y. Chen, C. Li, Y. Fu, Z. Wang, Z. Yu, H. You, Z. Ye, W. Zhou, Y. Zhang, and Y. C. Lin, “Orches: Orchestrated test-time-compute-based llm reasoning on collaborative gpu-pim heterogeneous system,” in *Proceedings of the 58th IEEE/ACM International Symposium on Microarchitecture*, ser. MICRO ’25. New York, NY, USA: Association for Computing Machinery, 2025, p. 476–489. [Online]. Available: https://doi.org/10.1145/3725843.3756039
- [21] Y. Li, F. Wei, C. Zhang, and H. Zhang, “EAGLE-2: Faster inference of language models with dynamic draft trees,” in *Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing*, Y. Al-Onaizan, M. Bansal, and Y.-N. Chen, Eds. Miami, Florida, USA: Association for Computational Linguistics, Nov. 2024, pp. 7421–7432. [Online]. Available: https://aclanthology.org/2024.emnlp-main.422/
- [22] Y. Li, F. Wei, C. Zhang, and H. Zhang, “Eagle-3: Scaling up inference acceleration of large language models via training-time test,” in *Advances in Neural Information Processing Systems*, D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen, Eds., vol. 38. Curran Associates, Inc., 2025, pp. 136 737–136 756. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2025/file/c7b5a35ea98b62512a869c19ea7b03cb-Paper-Conference.pdf
- [23] Z. Li, Z. Chen, R. Delacourt, G. Oliaro, Z. Wang, Q. Chen, S. Lin, A. Yang, Z. Zhang, Z. Chen, Y.-H. Lai, X. Cheng, X. Miao, and Z. Jia, “Adaserve: Accelerating multi-slo llm serving with slo-customized speculative decoding,” in *Proceedings of the 21st European Conference on Computer Systems*, ser. EUROSYS ’26. New York, NY, USA: Association for Computing Machinery, 2026, p. 36–54. [Online]. Available: https://doi.org/10.1145/3767295.3769315
- [24] X. Liu, J. Yu, J. Park, I. Stoica, and A. Cheung, “Speculative decoding: Performance or illusion?” in *Ninth Conference on Machine Learning and Systems*, 2026. [Online]. Available: https://openreview.net/forum?id=fzkqtezFEi
- [25] Y. Liu, Y. Gu, L. Zhang, C. Wu, G. Xue, J. Li, M. Guo, J. Hu, and J. Meng, “CacheSlide: Unlocking cross Position-Aware KV cache reuse for accelerating LLM serving,” in *24th USENIX Conference on File and Storage Technologies (FAST 26)*. Santa Clara, CA: USENIX Association, Feb. 2026, pp. 83–99. [Online]. Available: https://www.usenix.org/conference/fast26/presentation/liu-yang
- [26] M. Luo, X. Shi, C. Cai, T. Zhang, J. Wong, Y. Wang, C. Wang, Y. Huang, Z. Chen, J. E. Gonzalez, and I. Stoica, “Agentix: An efficient serving engine for LLM agents as general programs,” in *23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI 26)*. Renton, WA: USENIX Association, May 2026, pp. 2443–2459. [Online]. Available: https://www.usenix.org/conference/nsdi26/presentation/luo
- [27] S. Luo and H. Shen, “No buffer, no bottleneck: Efficient Zero-Copy KV cache offloading for Long-Context LLMs,” in *20th USENIX Symposium on Operating Systems Design and Implementation (OSDI 26)*. Seattle, WA: USENIX Association, Jul. 2026, pp. 39–54. [Online]. Available: https://www.usenix.org/conference/osdi26/presentation/luo
- [28] X. Miao, G. Oliaro, Z. Zhang, X. Cheng, Z. Wang, Z. Zhang, R. Y. Y. Wong, A. Zhu, L. Yang, X. Shi, C. Shi, Z. Chen, D. Arfeen, R. Abhyankar, and Z. Jia, “Specinfer: Accelerating large language model serving with tree-based speculative inference and verification,” in *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3*, ser. ASPLOS ’24. New York, NY, USA: Association for Computing Machinery, 2024, p. 932–949. [Online]. Available: https://doi.org/10.1145/3620666.3651335
- [29] D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley, M. Patwary, V. Korthikanti, D. Vainbrand, P. Kashinkunti, J. Bernauer, B. Catanzaro, A. Phanishayee, and M. Zaharia, “Efficient large-scale language model training on gpu clusters using megatron-lm,” in *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis*, ser. SC ’21. New York, NY, USA: Association for Computing Machinery, 2021. [Online]. Available: https://doi.org/10.1145/3458817.3476209
- [30] NVIDIA, “NVIDIA Nemotron-3.5-Lightning-30B-A3B-BF16,” https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16, 2026.
- [31] NVIDIA Corporation, “NVIDIA Management Library (NVML),” https://developer.nvidia.com/management-library-nvml, [Accessed 10-10-2026].
- [32] NVIDIA Corporation, “CUDA Programming Guide: CUDA Graphs,” https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html, 2026, accessed: July 2026.
- [33] NVIDIA Corporation, “NVIDIA Nsight Compute Documentation,” https://docs.nvidia.com/nsight-compute/NsightCompute/index.html, 2026, [Accessed 29-07-2026].
- [34] NVIDIA Corporation, “NVIDIA Nsight Systems User Guide,” https://docs.nvidia.com/nsight-systems/UserGuide/index.html, 2026, [Accessed 29-07-2026].
- [35] R. Pan, Z. Wang, Z. Jia, C. Karakus, L. Zancato, T. Dao, Y. Wang, and R. Netravali, “Marconi: Prefix caching for the era of hybrid llms,” in *Proceedings of Machine Learning and Systems*, M. Zaharia, G. Joshi, and Y. Lin, Eds., vol. 7. MLSys, 2025. [Online]. Available: https://proceedings.mlsys.org/paper_files/paper/2025/file/7c180af017258d239bac6248d1eb26ac-Paper-Conference.pdf
- [36] P. Patel, E. Choukse, C. Zhang, A. Shah, I. n. Goiri, S. Maleki, and R. Bianchini, “Splitwise: Efficient generative llm inference using phase splitting,” in *Proceedings of the 51st Annual International Symposium on Computer Architecture*, ser. ISCA ’24. IEEE Press, 2025, p. 118–132. [Online]. Available: https://doi.org/10.1109/ISCA59077.2024.00019
- [37] R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, and X. Xu, “Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot,” in *23rd USENIX Conference on File and Storage Technologies (FAST 25)*. Santa Clara, CA: USENIX Association, Feb. 2025, pp. 155–170. [Online]. Available: https://www.usenix.org/conference/fast25/presentation/qin
- [38] Qwen Team, “Qwen3.5: Towards native multimodal agents,” https://qwen.ai/blog?id=qwen3.5, 2026, [Accessed 26-07-2026].
- [39] A. See, P. J. Liu, and C. D. Manning, “Get to the point: Summarization with pointer-generator networks,” in *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, R. Barzilay and M.-Y. Kan, Eds. Vancouver, Canada: Association for Computational Linguistics, Jul. 2017, pp. 1073–1083. [Online]. Available: https://aclanthology.org/P17-1099/
- [40] sglang, “GitHub - sgl-project/sglang at release/v0.5.12 — github.com,” https://github.com/sgl-project/sglang/tree/release/v0.5.12, [Accessed 28-07-2026].
- [41] J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao, “Flashattention-3: Fast and accurate attention with asynchrony and low-precision,” in *Advances in Neural Information Processing Systems*, A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, Eds., vol. 37. Curran Associates, Inc., 2024, pp. 68 658–68 685. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2024/file/7ede97c3e082c6df10a8d6103a2eebd2-Paper-Conference.pdf
- [42] sharegpt, “anon8231489123/ShareGPT Vicuna unfiltered · Datasets at Hugging Face — huggingface.co,” https://huggingface.co/datasets/anon8231489123/ShareGPT Vicuna unfiltered, [Accessed 29-07-2026].
- [43] B. Sun, Z. Huang, H. Zhao, W. Xiao, X. Zhang, Y. Li, and W. Lin, “Llumnix: Dynamic scheduling for large language model serving,” in *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)*. Santa Clara, CA: USENIX Association, Jul. 2024, pp. 173–191. [Online]. Available: https://www.usenix.org/conference/osdi24/presentation/sun-biao
- [44] K. Team, Y. Zhang, Z. Lin, X. Yao, J. Hu, F. Meng, C. Liu, X. Men, S. Yang, Z. Li, W. Li, E. Lu, W. Liu, Y. Chen, W. Xu, L. Yu, Y. Wang, Y. Fan, L. Zhong, E. Yuan, D. Zhang, Y. Zhang, T. Y. Liu, H. Wang, S. Fang, W. He, S. Liu, Y. Li, J. Su, J. Qiu, B. Pang, J. Yan, Z. Jiang, W. Huang, B. Yin, J. You, C. Wei, Z. Wang, C. Hong, Y. Chen, G. Chen, Y. Wang, H. Zheng, F. Wang, Y. Liu, M. Dong, Z. Zhang, S. Pan, W. Wu, Y. Wu, L. Guan, J. Tao, G. Fu, X. Xu, Y. Wang, G. Lai, Y. Wu, X. Zhou, Z. Yang, and Y. Du, “Kimi linear: An expressive, efficient attention architecture,” 2025. [Online]. Available: https://arxiv.org/abs/2510.26692
- [45] P. Tillet, H. T. Kung, and D. Cox, “Triton: an intermediate language and compiler for tiled neural network computations,” in *Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages*, ser. MAPL 2019. New York, NY, USA: Association for Computing Machinery, 2019, p. 10–19. [Online]. Available: https://doi.org/10.1145/3315508.3329973
- [46] R. Wang, Q. Wang, H. Liu, L. Zheng, X. Liao, H. Jin, and J. Xue, “Adaptive draft sequence length: Enhancing speculative decoding throughput on pim-enabled systems,” in *2026 IEEE International Symposium on High Performance Computer Architecture (HPCA)*. IEEE, 2026, pp. 1–15.
- [47] X. Wang, B. Li, Y. Song, F. F. Xu, X. Tang, M. Zhuge, J. Pan, Y. Song, B. Li, J. Singh, H. Tran, F. Li, R. Ma, M. Zheng, B. Qian, D. Shao, N. Muennighoff, Y. Zhang, B. Hui, J. Lin, R. Brennan, H. Peng, H. Ji, and G. Neubig, “Openhands: An open platform for ai software developers as generalist agents,” in *International Conference on Learning Representations*, Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu, Eds., vol. 2025, 2025, pp. 65 882–65 919. [Online]. Available: https://proceedings.iclr.cc/paper_files/paper/2025/file/a4b6ad6b48850c0c331d1259fc66a69c-Paper-Conference.pdf
- [48] S. Williams, A. Waterman, and D. Patterson, “Roofline: an insightful visual performance model for multicore architectures,” *Commun. ACM*, vol. 52, no. 4, p. 65–76, Apr. 2009. [Online]. Available: https://doi.org/10.1145/1498765.1498785
- [49] Y. Wu, Z. Qin, A. Wong, and S. Soatto, “Stree: Speculative tree decoding for hybrid state space models,” in *Advances in Neural Information Processing Systems*, D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen, Eds., vol. 38. Curran Associates, Inc., 2025, pp. 115 588–115 608. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2025/file/a7efd7734bb2e79997f8d1137ece3f09-Paper-Conference.pdf
- [50] Z. Xie, Z. Xu, M. Zhao, Y. An, V. S. Mailthody, S. Mahlke, M. Garland, and C. Kozyrakis, “Strata: Hierarchical context caching for long context language model serving,” in *20th USENIX Symposium on Operating Systems Design and Implementation (OSDI 26)*. Seattle, WA: USENIX Association, Jul. 2026, pp. 1–16. [Online]. Available: https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang
- [51] S. Yang, J. Kautz, and A. Hatamizadeh, “Gated delta networks: Improving mamba2 with delta rule,” in *International Conference on Learning Representations*, vol. 2025, 2025, pp. 29 687–29 707.
- [52] S. Yang, B. Wang, Y. Zhang, Y. Shen, and Y. Kim, “Parallelizing linear transformers with the delta rule over sequence length,” in *Advances in Neural Information Processing Systems*, vol. 37, 2024. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2024/hash/d13a3eae72366e61dfdc7eea82eeb685-Abstract-Conference.html
- [53] J. Yao, K. Chen, K. Zhang, J. You, B. Yuan, Z. Wang, and T. Lin, “Deft: Decoding with flash tree-attention for efficient tree-structured llm inference,” in *The Thirteenth International Conference on Learning Representations*, 2025. [Online]. Available: https://openreview.net/forum?id=2c7pfOqu9k
- [54] Z. Ye, L. Chen, R. Lai, W. Lin, Y. Zhang, S. Wang, T. Chen, B. Kasikci, V. Grover, A. Krishnamurthy, and L. Ceze, “Flashinfer: Efficient and customizable attention engine for llm inference serving,” in *Proceedings of Machine Learning and Systems*, M. Zaharia, G. Joshi, and Y. Lin, Eds., vol. 7. MLSys, 2025. [Online]. Available: https://proceedings.mlsys.org/paper_files/paper/2025/file/dbf02b21d77409a2db30e56866a8ab3a-Paper-Conference.pdf
- [55] J. Yi, Z. Zhao, Y. Hu, K. Yan, W. Sun, H. Wang, L. Zhao, Y. Zhang, W. Li, and K. Li, “Pat: Accelerating llm decoding via prefix-aware attention with resource efficient multi-tile kernel,” in *Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2*, ser. ASPLOS ’26. New York, NY, USA: Association for Computing Machinery, 2026, p. 1396–1412. [Online]. Available: https://doi.org/10.1145/3779212.3790200
- [56] H. Zhang, A. Ning, R. B. Prabhakar, and D. Wentzlaff, “Llmcompass: Enabling efficient hardware design for large language model inference,” in *Proceedings of the 51st Annual International Symposium on Computer Architecture*, ser. ISCA ’24. IEEE Press, 2025, p. 1080–1096. [Online]. Available: https://doi.org/10.1109/ISCA59077.2024.00082
- [57] Z. Zhang, Z. Jiang, C. Jiang, M. Yu, S. Zheng, H. Lin, X. Liu, and H. Hoffmann, “Swiftspec: Disaggregated speculative decoding and fused kernels for low-latency llm inference,” in *Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2*, ser. ASPLOS ’26. New York, NY, USA: Association for Computing Machinery, 2026, p. 2197–2211. [Online]. Available: https://doi.org/10.1145/3779212.3790246
- [58] Y. Zhao, C.-Y. Lin, K. Zhu, Z. Ye, L. Chen, S. Zheng, L. Ceze, A. Krishnamurthy, T. Chen, and B. Kasikci, “Atom: Low-bit quantization for efficient and accurate llm serving,” *Proceedings of Machine Learning and Systems*, vol. 6, pp. 196–209, 2024.
- [59] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng, “Sglang: Efficient execution of structured language model programs,” in *Advances in Neural Information Processing Systems*, A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, Eds., vol. 37. Curran Associates, Inc., 2024, pp. 62 557–62 583. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2024/file/724be4472168f31ba1c9ac630f15dec8-Paper-Conference.pdf
- [60] K. Zhu, Y. Gao, Y. Zhao, L. Zhao, G. Zuo, Y. Gu, D. Xie, Z. Ye, K. Kamahori, C.-Y. Lin, Z. Wang, S. Wang, A. Krishnamurthy, and B. Kasikci, “NanoFlow: Towards optimal large language model serving throughput,” in *19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25)*. Boston, MA: USENIX Association, Jul. 2025, pp. 749–765. [Online]. Available: https://www.usenix.org/conference/osdi25/presentation/zhu-kan
