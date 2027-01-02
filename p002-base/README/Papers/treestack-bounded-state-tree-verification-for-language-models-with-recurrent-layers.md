# TreeStack: Bounded-State Tree Verification for Language Models with Recurrent Layers

> **Paper metadata**
>
> - **Authors:** Ziyu Fei, Zhan Su, Houhong Liang, Mingxiao Ma, Huayi Jin, Zhaokai Luo
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-28
> - **Identifier:** arXiv:2612.44947v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.44947v1)
> - **Ingest source:** `README/Papers/pdfs/treestack-bounded-state-tree-verification-for-language-models-with-recurrent-layers.pdf` ([PDF](https://arxiv.org/pdf/2612.44947))
> - **Source SHA-256:** `cf7a472a59f9d0feaf5684ac65f6ca70f3d9e5c88557128907a82a7dc3aaf48e`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [STree: Speculative Tree Decoding for Hybrid State-Space Models](./stree-speculative-tree-decoding-for-hybrid-state-space-models.md) — Compare branch evaluation, state storage and accepted-path publication separately.
- [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — Separate candidate state from committed recurrent updates.
- [SpecMamba: Accelerating Mamba Inference on FPGA with Speculative Decoding](./specmamba-accelerating-mamba-inference-on-fpga-with-speculative-decoding.md) — Separate candidate state from committed recurrent updates.

---

# TreeStack: Bounded-State Tree Verification for Language Models with Recurrent Layers

Ziyu Fei<sup>1</sup> Zhan Su<sup>1</sup> Houhong Liang<sup>1</sup> Mingxiao Ma<sup>1</sup> Huayi Jin<sup>1</sup> Zhaokai Luo<sup>1</sup>

## Abstract

Tree-structured speculative decoding can improve token acceptance over linear chains by verifying branching continuations in one pass; however, in language models with recurrent layers, in-place state updates overwrite parent states needed by sibling branches, forcing snapshot-based verifiers to clone large per-node states across layers and starve KV and prefix caches. We present TREESTACK, an exact recurrent tree verifier that eliminates per-node state snapshots and supports deterministic cross-request budgeting. For single-pass verification under the single-working-state model, scheduling maximum-demand branches last (ERSHOV-LAST) achieves the tight logarithmic minimum of live auxiliary state slots; TREESTACK shares this stack across all recurrent layers and pairs it with snapshot-free short convolution and fused cross-layer state commit. Under a shared batch budget, Target-Only verification makes expected token gains additive across nodes, and LEXTOPK selects ancestor-closed subtrees deterministically in one GPU block without host synchronization. Implemented in SGLang across four hybrid models spanning Gated DeltaNet, Kimi Delta Attention, and Mamba-2 on code, math, and long-context tasks, TREESTACK cuts per-request recurrent verification memory by 28×–70×, expands KV and prefix-cache capacity, consistently outperforms width-matched per-node snapshot verification across single-turn (up to 2.44×) and multi-turn serving (up to 2.92× throughput), lifts sustained equal-budget throughput by up to 13.0% over uniform allocation via LEXTOPK, and accelerates single-request autoregressive decoding up to 6.30×.

<sup>1</sup>Xiaohongshu Inc. Correspondence to: Ziyu Fei <feiziyu@xiaohongshu.com>, Zhaokai Luo <luozhaokai@xiaohongshu.com>.

## 1. Introduction

A linear draft chain commits its entire speculative budget to one continuation: once a draft token mismatches, every subsequent token is wasted. Tree-structured speculative decoding (via serial draft heads or one-shot parallel drafters) branches multiple continuations from shared prefixes so one target pass verifies an entire candidate tree.

Verifying an _N_ -node candidate tree (e.g., 8–16 tokens) imposes sharply different memory costs on attention and recurrent layers. Full attention appends _N_ compact key–value (KV) vectors with a tree mask, whereas recurrent layers—including Gated DeltaNet (GDN) (Yang et al., 2025), Kimi Delta Attention (KDA) (Kimi Team et al., 2025), and Mamba-2 (Dao & Gu, 2024), in pure recurrent or hybrid models—update fixed-size state matrices in place. Along a linear chain (Liou et al., 2026), one working state advances in place and accepted tokens replay from the initial state; on a tree, evaluating one child overwrites the parent state needed by siblings. Per-node snapshots avoid write hazards but scale state memory with tree size and layer count, starving KV and prefix caches—causing startup out-of-memory (OOM) errors, limiting active batch size on long inputs, or forcing multi-turn cache evictions (e.g., 1.15 GiB/req/GPU—36.7 GiB per GPU at a capacity of 32 requests—for 48 GDN layers on Qwen3.8-27B under 2-way tensor parallelism, TP=2, _N_ =16). Recomputing from the root wastes FLOPs, while parallel factorizations (Wang et al., 2026c; Ghantasala, 2026) alter reduction orders and risk token flips. We instead execute exact step-by-step updates at every node while scheduling traversal to bound live fork states.

Under concurrent serving, verifying every tree at full width scales verification tokens linearly with batch size and saturates compute, whereas uniformly shrinking trees truncates deep hits on high-confidence requests. Under Target-Only verification (Svirschevski et al., 2024; Hu et al., 2026), each retained non-root node contributes its target path probability to the expected batch output length, turning cross-request pruning into ancestor-closed top-_k_ forest selection.

Figure 1 unites two orthogonal mechanisms in TREESTACK. **Bounded-state verification.** TREESTACK replaces per-node snapshots with ERSHOV-LAST traversal (bounding live auxiliary slots to _≤⌊_ log2( _W_ + 1) _⌋−_ 1 without recomputation during verification); all recurrent layers share one stack (independent of _L_ rec), while each layer stores compact 1D replay records, with ancestry-gather short convolution, in-kernel replay staging, and two-launch fused commit across GDN, KDA, and Mamba-2.

_Figure 1._ **Overview of TREESTACK. Left:** Under budget 8 (2 roots + 6 non-root nodes), LEXTOPK ranks candidates across requests in one GPU block without host sync. **Right:** Expanding Request 1 (topological IDs 0–5 from input _h_ 0), each layer updates its working state in registers, gathers short-conv inputs from ancestors (no per-node conv history), saves fork states in a shared stack, and replays the accepted path (0 _,_ 1 _,_ 3 _,_ 5) from _h_ 0 to obtain _h_<sup>_′_</sup> .

**Cross-request tree budgeting (LEXTOPK).** Native trees run ERSHOV-LAST directly; under a batch budget, a single-block packed-integer GPU sort maximizes retained scores without host synchronization, matching a frontier priority queue.

Across code, math, and long-context tasks with MTP (Gloeckle et al., 2024), EAGLE-3 (Li et al., 2025), DFlash, and DFlash-2 (Chen et al., 2026a; Inco AI, 2026) on GDN, KDA, and Mamba-2, TREESTACK cuts recurrent verification memory by 28×–70×, expands startup KV capacity to run minimum-GPU deployments where per-node snapshots fail with OOM, consistently outperforms width-matched per-node snapshot verification in single-turn (up to 2.44×) and multi-turn serving (up to 2.92×), lifts sustained equal-budget throughput by up to 13.0% over uniform allocation, and accelerates single-request decoding up to 6.30×.

## 2. Related Work and Positioning

**Tree verification and drafting.** SpecInfer verifies candidate branches via sequential residual rejection (Miao et al., 2024), while SpecExec (Svirschevski et al., 2024) and Sequoia (Chen et al., 2024) analyze target-driven execution and expected-token tree optimization. Hu et al. (2026) established the sharp fixed-tree lossless coverage ceiling; given the batch’s realized candidate trees and cross-request pruning, Proposition 1 specifies when expected output length remains additive across requests (§A.1). On the drafting side, EAGLE-2, OPT-Tree, DySpec, DDTree, Multi-Future Drafting, DForkTree, and Arbora adapt or score branching topology (Li et al., 2024; Wang et al., 2025; Xiong et al., 2025; Ringel & Romano, 2026; Huang et al., 2026; Zheng et al., 2026; Wang et al., 2026d), Yggdrasil bridges dynamic trees with static graphs (Guan et al., 2025), Weaver builds conditional trees with rollback-free GDN verification in SGLang (Oda et al., 2026), and Li et al. (2026b) condition semi-autoregressive blocks on parent branches.

**Cross-request speculative budgeting.** Twig ranks nodes across requests by draft path probability using device-side top-_k_ and scatter (Wang et al., 2026c), while D3Tree retains all nodes tied at the batch cutoff (Nie et al., 2026). LEXTOPK orders tied nodes by request and topological IDs so every feasible budget yields a deterministic, ancestor-closed selection matching a frontier queue. DSpark ranks linear prefixes by survival probability (Cheng et al., 2026); AdaServe allocates budget under latency SLOs before distributing remaining capacity (Li et al., 2026a), while our floor reserves nodes before global selection (§3.3). Orthogonal work models latency, experts, and acceptance or calibration (Chen et al., 2026b; Liu et al., 2026b; Wang et al., 2026a; Cao et al., 2026; Xie et al., 2026; Pan et al., 2026; Liu et al., 2026a; He et al., 2026; Gandhi & Kozyrakis, 2026; Pan, 2026; Guo et al., 2017).

**Recurrent and hybrid state management.** Early hybrid verifiers targeted chains (Wang et al., 2024; Wu et al., 2024), with ReplaySSM (Liou et al., 2026) enabling rollback via cached inputs and SketchSSM (Kwon et al., 2026) reducing state-read traffic via compact sketches. On branching trees, D3Tree stages states for all non-root nodes and replays the accepted path (Nie et al., 2026), whereas TREESTACK saves only necessary fork states up to the ERSHOV-LAST bound. LumoTree (Ma, 2026), SpecLA (Wang et al., 2026e), STree (Wu et al., 2025), and HybridSpec (Wang et al., 2026b) explore path-parallel verification, compact factors, or hybrid scheduling, while Twig and TreeWY factorize tree recurrences in parallel (Wang et al., 2026c; Ghantasala, 2026). Building on Horton–Strahler numbering (Ershov, 1958; Sethi & Ullman, 1970; Flajolet et al., 1979), TREESTACK unifies exact sequential transitions, an optimal shared stack without verification recomputation, two-launch fused replay, and single-block LEXTOPK across GDN, KDA, and Mamba-2.

## 3. Additive Verification Contracts and LEXTOPK Tree Budgeting

### 3.1. Fixed-Tree Coverage and Additive Subtree Pruning

Following Figure 1, we select budgeted subtrees across _C_ act active requests (§3) before bounded-state verification (§4). Let $T_{i,0}$ be request $i$ ’s rooted candidate tree ($|T_{i,0}| \le W$, root 0), and let _F_ record the realized forest $\{T_{i,0}\}_{i=0}^{C_{\text{act}}-1}$, path scores, selected ancestor-closed subtrees $\{S_i\}_{i=0}^{C_{\text{act}}-1}$ ($0 \in S_i \subseteq T_{i,0}$, $\sum_i |S_i| \le M_{\text{act}}$), and sibling orders fixed before verification draws. Let $P_i(\cdot \mid u)$ denote the target next-token distribution for request $i$ at prefix $u$. A path verifier is _conditionally lossless_ if its accepted non-root nodes form a matching prefix path of the emitted block and that block, extended by target decoding, follows $P_i$ given _F_ .

**Proposition 1** (Fixed-Tree Coverage and Target-Only Additivity). _Fix an ancestor-closed subtree $S_i \ni 0$ with distinct sibling token IDs at each prefix, and let $L(S_i)$ count accepted non-root tokens plus one bonus token. Without EOS or length truncation, every conditionally lossless path verifier satisfies (Svirschevski et al., 2024; Hu et al., 2026)_

$$E[L(S_i) \mid F] \le 1 + \sum_{v \in S_i \setminus \{0\}} \pi_{i,v}, \qquad \pi_{i,v} = \prod_{(u \to x) \in \mathrm{path}(v)} P_i(x \mid u). \tag{1}$$

_Target-Only verification—sampling directly from $P_i(\cdot \mid u)$ at each reached prefix $u$, advancing to the matching retained child if present, and otherwise emitting that token and stopping—is conditionally lossless given $F$ and attains equality in (1) for every such $S_i$ and every sibling order._

Under Target-Only verification, keeping $v$ (given its parent) adds $\pi_{i,v}$ to expected length independently of other branches and requests, so $E[\sum_i L(S_i) \mid F] = C_{\text{act}} + \sum_i \sum_{v \in S_i \setminus \{0\}} \pi_{i,v}$; ideal selection maximizes $\sum_i \sum_{v \in S_i \setminus \{0\}} \pi_{i,v}$ subject to $\sum_i |S_i| \le M_{\text{act}}$ (Appendix A.1).

### 3.2. Cross-Request Path Scoring

Because $\pi_{i,v}$ is unknown before verification, we score paths using drafter edge surrogates $\hat{a}_i(v \mid u) \in [0, 1]$ (Li et al., 2024; 2026a):

$$\hat{Q}_{i,0} = 1, \qquad \hat{Q}_{i,v} = \hat{Q}_{i,u}\,\hat{a}_i(v \mid u), \tag{2}$$

with $u = \text{parent}_i(v)$, where $\hat{a}_i(v \mid u)$ is a serial conditional probability or parallel branch score, giving monotone scores $0 \le \hat{Q}_{i,v} \le \hat{Q}_{i,u} \le 1$ without tuning. LEXTOPK maximizes total selected draft score—which coincides with expected batch output length under Target-Only verification whenever $\hat{Q}_{i,v} = \pi_{i,v}$—and we evaluate its end-to-end throughput impact in §5.3.

### 3.3. Single-Block Packed-Integer Selection (LEXTOPK)

To select ancestor-closed subtrees, frontier queues (Wang et al., 2025) unlock children serially, whereas monotone scores ($\hat{Q}_{i,v} \le \hat{Q}_{i,\text{parent}_i(v)}$) enable parallel top-_k_ (Li et al., 2024; 2026a), but parent–child float32 ties occur (2,481/420,000 DFlash-2 edges, 0.59%): on $r \to p \to q$ with $p, q$ both 0.50 ($p < q$) and one slot after $r$, plain top-1 can pick $q$ without $p$ and thresholding $\ge 0.50$ overshoots, whereas LEXTOPK picks $p$. For $C_{\max}, W \ge 2$, let $b_C = \lceil \log_2 C_{\max} \rceil$, $b_W = \lceil \log_2 W \rceil$, $B = 32 + b_C + b_W$, $\text{valid}_{i,v} = \mathbf{1}[(i, v)\ \text{active non-root}]$ ($V_{\text{valid}}$ total), and define the $(B+1)$-bit unsigned key

$$\mathrm{key}(i, v) = \left(\text{valid}_{i,v} \ll (32 + b_C + b_W)\right) \mid \left(\text{bits32}(+\text{0canon}(\hat{Q}_{i,v})) \ll (b_C + b_W)\right) \mid \left((C_{\max} - 1 - i) \ll b_W\right) \mid (W - 1 - v). \tag{3}$$

**Proposition 2** (Optimal and Deterministic LEXTOPK Selection). _Assume $M_{\text{act}} \ge C_{\text{act}}$, ancestor-closed candidate trees, topological node IDs ($\text{parent}_i(v) < v$), and finite nonnegative float32 scores $0 \le \hat{Q}_{i,v} \le \hat{Q}_{i,\text{parent}_i(v)} \le 1$ ($-0.0f \mapsto +0.0f$). Retaining all $C_{\text{act}}$ active roots and selecting the valid non-root nodes with the $k = \min\{M_{\text{act}} - C_{\text{act}}, V_{\text{valid}}\}$ largest keys in (3) yields an ancestor-closed forest that maximizes $\sum_i \sum_{v \in S_i \setminus \{0\}} \hat{Q}_{i,v}$ under batch budget $M_{\text{act}}$, matching a frontier priority queue extracting the lexicographically smallest tuple $(-\hat{Q}_{i,v}, i, v)$ at every feasible budget (and maximizing expected batch-wide output length under Target-Only verification whenever $\hat{Q}_{i,v} = \pi_{i,v}$ by Proposition 1)._

When $k=0$, only active roots are retained. Single-block in-register bitonic sorting of $C_{\max} W$ keys and thresholding $\text{key}(i, v) \ge \text{sorted\_keys}[k-1]$ yields exact top-_k_ non-root nodes without overshoot or host synchronization (Algorithm 1). Under $M_{\text{act}} \ge \sum_i m_i$ ($m_i = \min\{m_{\min}, |T_{i,0}|\}$), an optional floor $m_{\min} > 1$ sets bit $B+1 = 33 + b_C + b_W$ on each request’s top $t_i = m_i - 1$ valid non-root keys (fitting uint64 for $b_C + b_W \le 30$; Appendix A.2). At $C_{\max}=32$, $W=16$ (512 keys), keys use 43 bits including the floor bit; a single block can sort 1,024 keys for 64 requests with up to 16 nodes each (larger batches sort the same uint64 keys across blocks). At $\bar{m}=W$, native trees bypass packing into ERSHOV-LAST.

## 4. Bounded-State Verification and Fused Cross-Layer Replay

### 4.1. Optimal ERSHOV-LAST Stack Scheduling

For one request and one recurrent layer on a nonempty rooted tree _T_ (root _r_ reading immutable prefix state $h_0$), we consider a single-pass model in which each node’s state is computed once from its parent via $(h(u), y_\ell[u]) = \Phi_\ell(h(\text{parent}(u)); \tilde{X}_\ell[u], g_\ell[u])$ as an indivisible, fixed-size unit retained until its last use (ruling out verification-time recomputation, lossy compression, or algebraic factorization; post-sampling commit replays only the accepted path, §4.3). Beyond one working state (registers), $\text{peakSlots}(\sigma)$ counts live auxiliary full-state slots in $B$ (excluding 1D replay records in (7) and metadata).

Because a fork state stays buffered until its last child starts, sibling order governs peak slots. Node count alone misses fork pressure (a 3-node chain needs 0 auxiliary slots, whereas a 3-node fork needs 1). The recurrence uses the zero-based _Horton–Strahler number_ (Ershov, 1958; Sethi & Ullman, 1970; Flajolet et al., 1979). In a top-down traversal, visiting a maximum-demand child last lets us release the parent’s slot before processing that subtree (ordered deterministically by increasing $(e(c), c)$ in ERSHOV-LAST; Algorithm 2).

### Algorithm 1 Single-Block Packed-Integer LEXTOPK Selection

**Require:** Forest ($C_{\text{act}} \le C_{\max}$, each tree $\le W$ nodes), topological parents, finite, nonnegative, monotone float32 scores $\hat{Q}$, ancestor-closed validity, $M_{\text{act}} \ge \sum_{i=0}^{C_{\text{act}}-1} m_i$ ($m_i = \min\{m_{\min}, |T_{i,0}|\}$; $M_{\text{act}} \ge C_{\text{act}}$ for $m_{\min}=1$)

1. Canonicalize $-0.0f \mapsto +0.0f$; set $\text{valid}_{i,v} = 1$ for valid non-root nodes ($v > 0$) of active requests ($i < C_{\text{act}}$), and 0 otherwise.
2. Pack unsigned integer keys $\text{key}(i, v)$ via (3).
3. **if** floor $m_{\min} > 1$ **then** set bit $B+1$ on each active request’s top $t_i = \min\{m_{\min}, |T_{i,0}|\} - 1$ valid non-root keys.
4. Bitonic-sort keys descending in registers within one GPU block; $k \leftarrow \min\{M_{\text{act}} - C_{\text{act}}, V_{\text{valid}}\}$.
5. Retain all $C_{\text{act}}$ active roots ($v = 0$) and, if $k > 0$, valid non-root nodes with $\text{key}(i, v) \ge \text{sorted\_keys}[k-1]$.
6. Compute per-request counts $n_i = |S_i|$ and cumulative offsets cu on device.
7. **return** selected ancestor-closed subtrees $\{S_i\}$, counts $\{n_i\}$, offsets cu.

**Theorem 1** (Minimum Auxiliary Live-State Storage for Recurrent Tree Verification). _For any nonempty rooted tree $T$ with root $r$, define $e(u)$ recursively bottom-up: for a node $u$ with $d = d(u)$ children, let $c$ be its sole child when $d = 1$ and let $a \ge b$ denote the two largest child demands (counting ties) when $d \ge 2$:_

$$e(u) = \begin{cases} 0, & d = 0, \\ e(c), & d = 1, \\ \max\{a, b + 1\}, & d \ge 2, \end{cases} \tag{4}$$

_and set $e(T) = e(r)$. Under the single-working-state model with no recomputation during verification above, among all valid schedules $\sigma$—including arbitrary non-DFS interleavings of child subtrees—the_ ERSHOV-LAST _schedule attains $\min_\sigma \text{peakSlots}(\sigma) = e(T)$, and for any integer $W \ge 1$ the tight worst-case bound is_

$$S(W) := \max_{1 \le |T| \le W} e(T) = \lfloor \log_2(W + 1) \rfloor - 1. \tag{5}$$

### Algorithm 2 TREESTACK Bounded-State Verification and Fused Replay

**Require:** Trees $\{S_i\}$ ($|S_i| \le W$), per-layer states $h_{0,i,\ell}$ and conv histories $H_{i,\ell}$, cross-layer shared stack $B$ ($S(W) = \lfloor \log_2(W+1) \rfloor - 1$ slots/req) _// 1. Precompute_ ERSHOV-LAST _schedule &_ $(K-1)$ _-ancestor links_

1. **for all** active requests $i$ in parallel **do**
2. Compute $e(u)$ postorder via (4); build preorder ERSHOV-LAST sorting fork children by increasing $(e(c), c)$ (max-demand last), setting $\text{slot}(u)$ ($d \ge 2$) and $\text{reload}(u) \leftarrow \text{slot}(\text{parent}(u))$ on $c_2, \ldots, c_d$ (freeing on $c_d$; $\bot$ else).
3. For each retained $u \in S_i$, precompute $K-1$ indices into $S_i$ or prefix history.
4. **end for** _// 2. Per-layer conv1d (§4.2) & bounded-stack recurrence (§4.1)_
5. **for all** recurrent layers $\ell \in \{1, \ldots, L_{\text{rec}}\}$ **do**
6. For $i \in \{0, \ldots, C_{\text{act}}-1\}$ and $u \in S_i$, project $X_\ell[u]$ and $g_\ell[u]$.
7. For each such pair $(i, u)$, apply the width-$K$ convolution using the precomputed indices (or $H_{i,\ell}$) to form $\tilde{X}_\ell[u]$ and stage $(X_\ell, \tilde{X}_\ell, g_\ell)[u]$.
8. **for all** requests $i$ (heads/tiles) in parallel ($h \leftarrow h_{0,i,\ell}$) **do**
9. **for** $u \in S_i$ in ERSHOV-LAST order **do**
10. **if** $\text{reload}(u) \ne \bot$ **then** $h \leftarrow B[i, \text{reload}(u)]$ **end if**
11. $(h, y_\ell[u]) \leftarrow \Phi_\ell(h; \tilde{X}_\ell[u], g_\ell[u])$
12. **if** $d(u) \ge 2$ **then** $B[i, \text{slot}(u)] \leftarrow h$ **end if**
13. **end for**
14. **end for**
15. **end for** _// 3. Post-sampling accepted-branch replay (§4.3)_
16. Sample on each $S_i$, forming in-tree replay path $A_i$ incl. root 0 (e.g., accepting $a, b$ plus bonus $z$ emits $(a, b, z)$ and sets $A_i = (0, a, b)$; $A_i = \varnothing$ is a no-op for skipped/inactive requests).
17. Launch two kernels total across all layers $\ell$ and nonempty $A_i$: one replays $h_{0,i,\ell} \to h'_{i,\ell}$ via $(\tilde{X}_\ell, g_\ell)$, one updates $H'_{i,\ell}$ via (6).

Proof in Appendix A.3. Thus $W=8$ and $W=16$ need at most $S(8)=2$ and $S(16)=3$ slots ($S(W)=3$ for $15 \le W \le 30$). Since unary edges advance in registers, ERSHOV-LAST also cuts full-state GPU-memory traffic well below the $2W+2$ transfers of per-node snapshots (Appendix A.3).

### 4.2. Snapshot-Free Ancestry-Gather Short Convolution

A width-_K_ causal depthwise short convolution ($K=4$ across GDN, KDA, Mamba-2) depends only on the current token and $K-1$ ancestors. Instead of materializing rolling windows, each node follows $K-1$ parent links (Algorithm 2) to gather pre-convolution channels $X_\ell$ from in-tree ancestors or immutable prefix history $H_i$ (omitting $\ell$ on $H_i, H'_i$); once sampling accepts $A_i$ (no-op if $A_i = \varnothing$), concatenating ($\parallel$) updates history:

$$H'_i = \operatorname{suffix}_{K-1}\left(H_i \parallel X_\ell[A_i]\right). \tag{6}$$

### 4.3. Shared Storage and Cross-Layer Commit

Because verification reads immutable $(h_{0,i,\ell}, H_{i,\ell})$ and frees fork slots per layer, all $L_{\text{rec}}$ layers share one stack $B$, while retaining per-layer compact 1D replay operands $(X_\ell, \tilde{X}_\ell, g_\ell)$ staged in-kernel so commit skips GEMMs and short convolution before writing $(h'_{i,\ell}, H'_{i,\ell})$ once (Algorithm 2, §A.3). Across GDN, KDA, and Mamba-2, persistent 2D states, shared stack slots $B$, and kernel register accumulators use FP32, whereas width-4 convolution histories and staged 1D replay operands use BF16. One GPU pointer table fuses commit across all three families into two parallel launches (state replay and short-convolution update, avoiding $2L_{\text{rec}}$ launches). At $\bar{m}=W$, ERSHOV-LAST runs on native trees (live arrays on Qwen; cached topology on Kimi/Nemotron); for $\bar{m}<W$, LEXTOPK, scheduling, and ancestry run in one CUDA Graph without host synchronization.

For capacity $c$, $L_{\text{rec}}$ recurrent layers, max tree size $W$, per-layer state $B_{\text{state}}$, per-node replay $B_{\text{rec}}$, and metadata $B_{\text{meta}}(c, W, T_{\text{ctx}})$, total workspace is

$$B_{\text{workspace}} = c\,S(W)\,B_{\text{state}} + c\,L_{\text{rec}}\,W\,B_{\text{rec}} + B_{\text{meta}}. \tag{7}$$

In (7), ERSHOV-LAST cuts live slots $W \to S(W)$, cross-layer sharing removes $L_{\text{rec}}$ from full-state memory, and $B_{\text{rec}} \ll B_{\text{state}}$ holds compact 1D replay; GDN, KDA, and Mamba-2 differ only in $\Phi_\ell$ and replay layout (§B.2).

## 5. Experimental Evaluation

### 5.1. Experimental Setup

We evaluate TREESTACK on NVIDIA GPUs with 80 GB of memory each across GDN, KDA, and Mamba-2 (Table 1): TP=2 on Qwen3.8-27B, Qwen3.6-35B-A3B, and Kimi-Linear-48B-A3B, TP=4 on Nemotron-3-Super-120B-FP8 (ModelOpt W8A8 FP8 GEMMs; FP32 states, BF16 conv/KV, LM head, and draft model), and minimum-GPU deployments at TP=1 on Qwen3.8-27B and TP=2 on Nemotron-3-Super-120B-FP8. Drafters span parallel (DFlash (Chen et al., 2026a), DFlash-2 (Inco AI, 2026)) and serial trees (MTP (Gloeckle et al., 2024), EAGLE-3 (Li et al., 2025)), scored via (2) with zero tuning. All runs use SGLang’s default overlap-scheduled runtime; single-turn runs disable prefix caching, while multi-turn runs (§5.2, §B.7) enable SGLang hybrid prefix caching (Pan et al., 2025) (extra_buffer, track_interval=64).

Baselines include autoregressive decoding (AR), width-matched per-node state-snapshot verification (_Static-Tree_ ; Static-16 and Static-8 at $W=16$ and 8), and linear-chain replay verification (_Replay-Chain_ ) (Liou et al., 2026) (kernel controls: §5.4, Tables 3, 4). Here $C$ is client concurrency (cap $C_{\max}=32$; active $C_{\text{act}} \le C$), $W$ max tree size, $N$ draft size, and $m$ per-request budget ($\bar{m} = M_{\text{act}}/C_{\text{act}}$).

Main benchmarks use greedy decoding ($T=0$, 4,096-token cap) on fixed 64-prompt subsets of HumanEval (Chen et al., 2021), GSM8K (Cobbe et al., 2021), MATH-500 (Hendrycks et al., 2021), an 8-domain Open-PerfectBlend subset (OPB; Xu et al., 2024; Labonne, 2024), GovReport (Huang et al., 2021), and MultiNews (Fabbri et al., 2019), giving the 48-row native-width matrix in Table 2 ($\bar{m}=W=16$ on Qwen/Kimi, $W=8$ on Nemotron-3, LEXTOPK off; pruning in §5.3). Every configuration runs in two reversed-order (AB/BA) passes across fresh warmed server boots (§B.1). HotpotQA (Yang et al., 2018) and $T>0$ sampling appear in §5.2–§5.5; throughput is total output tokens divided by wall time, mean acceptance length (AL) counts tokens/step including the bonus token, and commit counts replayed nodes including the root.

### 5.2. End-to-End Serving Performance and Memory Capacity

**Memory Reclamation and KV Capacity.** ERSHOV-LAST scheduling and cross-layer stack sharing (with 1D replay) cut recurrent payload by 28.2×–69.9× vs. Static-Tree across all four targets (Table 1). On Qwen3.8-27B (48 layers, TP=2, $W=16$; Static-16: 1,152.0+22.5=1,174.5 MiB), ERSHOV-LAST cuts per-layer slots 16 → 3 (1,152.0 → 216.0 MiB, 5.3×) and sharing collapses all 48 layers onto one 4.5 MiB stack (256× on 2D state); adding 15.1 MiB replay gives 19.6 MiB (60.0×, vs. 39.1 MiB for a shared 16-slot buffer with replay; Table B.1, §B.2). In single-turn benchmarks, freed GPU memory expands startup KV capacity by 23.1×–33.3× on Qwen3.8-27B and 1.40×–1.99× on the other targets, eliminating Static-Tree startup OOMs—enabling 2-GPU Nemotron-3 serving across all six tasks at 1.02×–1.90× AR (18/18 cells in Table 2), single-GPU Qwen3.8-27B serving at 1.69×–2.15× AR, and memory-capped Kimi serving (Table B.2, §B.2)—and allowing full-batch concurrency on long-context 27B inputs (Figure 2b).

**Multi-Turn Hybrid Prefix Caching.** We also evaluate four-turn OPB and GovReport serving under hybrid prefix caching on Qwen3.8-27B and Qwen3.6-35B-A3B ($C \in \{1, 8, 32\}$, $W=16$, TP=2, DFlash-2; Table B.7, §B.7). When both caches fit the working set (Qwen3.6-35B-A3B OPB, ∼96% follow-up hits), TREESTACK-16 still achieves 1.04×–1.06× Static-16 throughput from lower verification overhead. Under larger working sets (Qwen3.6-35B-A3B GovReport and both Qwen3.8-27B workloads), Static-16 suffers heavy cache evictions and caps Qwen3.8-27B request capacity at 5, whereas TREESTACK-16 sustains 95.9%–99.4% follow-up hits at capacity 32, cutting median time to first token (TTFT) by up to 45.9× and median turn latency by up to 77%. Across all **12/12** settings, TREESTACK-16 outperforms both Static-16 (1.04×–2.92×) and AR (1.42×–3.41×).

_Table 1._ Targets, recurrent layers (_L_ rec), drafters, TP (standard, min-GPU), and _W_ =16 _,_ TP=2 payload (Static: per-node snapshots; TP=1: 2 _,_ 349.0 _→_ 39.1 MiB Qwen3.8; analytical 662.5 _→_ 23.5 MiB Kimi; Nemotron-3 _W_ =8: 649.4 _→_ 10.3 MiB, 63.1 _×_ , TP=2).

|Target Model|Family (L rec)|Tree Drafter(s)|Serving TP|State Payload (W =16, TP=2: Static → TREESTACK)|
|---|---|---|---|---|
|Qwen3.8-27B (Qwen Team, 2026b)|GDN (48)|DFlash-2, MTP|2, 1|1,174.5 → 19.6 MiB (60.0×)|
|Qwen3.6-35B-A3B (Qwen Team, 2026a)|GDN (30)|DFlash-2, MTP, EAGLE-3|2|491.3 → 10.5 MiB (46.7×)|
|Kimi-Linear-48B-A3B (Kimi Team et al., 2025)|KDA (20)|DFlash|2|331.3 → 11.8 MiB (28.2×)|
|Nemotron-3-Super-120B-FP8 (NVIDIA, 2026)|Mamba-2 (40)|DFlash|4, 2|1,298.8 → 18.6 MiB (69.9×)|

_(a)_ Gain over Static-Tree across all 42 standard-TP configs.

_(b)_ Qwen3.8-27B GovReport under KV scarcity.

_Figure 2._ Throughput gain vs. width-matched Static-Tree (per-node snapshots) across concurrency (80 GB NVIDIA GPUs, _C_ max=32; Table 2). Across all 126 standard-TP comparisons (42/42 per _C_ ), TREESTACK wins everywhere, with median gain rising from +5.84% ( _C_ =1) and +6.17% ( _C_ =8) to +12.25% ( _C_ =32). On Qwen3.8-27B GovReport ( _C_ =32), Static-16’s small KV cache (35.6K–42.1K tokens) fits only a few long requests at once and stalls throughput, whereas TREESTACK (23.1 _×_ –33.3 _×_ larger KV cache) cuts median time to first token (TTFT) by 9.0 _×_ –18.4 _×_ and reaches 2.09 _×_ (+109.1%, DFlash-2) and 2.44 _×_ (+144.4%, MTP).

**Speedup Over Width-Matched Static-Tree.** In Table 2, TREESTACK outperforms Static-Tree in all **126/126** standard-TP cells ( **42/42** per $C \in \{1, 8, 32\}$), with median gain rising from +5.84% ($C=1$) and +6.17% ($C=8$) to +12.25% ($C=32$; Figure 2a). Weight streaming dominates at $C=1$, whereas at $C \ge 8$ batching amortizes weights as Static-Tree snapshot traffic and KV scarcity grow, amplifying gains from larger active batches, lower memory traffic, and fused kernels (§5.4). On 27B GovReport ($C=32$), Static-16’s 35.6K–42.1K-token KV cache holds only a few long prompts at once, leaving remaining requests waiting in the queue (median TTFT 30.0–43.4 s vs. 2.4–3.3 s for TREESTACK-16) and yielding +109.1% (2.09×, DFlash-2) and +144.4% (2.44×, MTP; Figure 2b).

**Comparison Against AR Decoding.** Across the 42 standard-TP rows, TREESTACK beats AR in **37/42**, **37/42**, and **36/42** cells at $C=1, 8, 32$ (up to 6.30× on Qwen3.8-27B DFlash-2 MATH-500 and 6.16× on HumanEval), winning 30/30 ($C=1, 8$) and 29/30 ($C=32$; sole near-tie 0.99× on Qwen3.6-35B-A3B EAGLE-3 MultiNews) Qwen cells—including long-context $C=32$ tasks where Static-16 falls below AR in 8/10 cells—and all 18/18 Nemotron-3 TP=4 cells. Cost overtakes or narrows benefit in three regimes: (i) DFlash on 3B-active Kimi misses its post-TTFT $C=1$ break-even of ∼5.2 tokens (5.30 tokens on GSM8K; Table B.6, §B.5) except MATH-500 (AL=5.39, 1.01× at $C=1$, 1.26× at $C=32$); (ii) ∼15K-token HotpotQA prefills dominate ∼5-token answers (0.97×–0.99× AR at $C \ge 8$), while full-context draft/target KV reads narrow MultiNews/GovReport $C=32$ ratios (0.99×–1.24× AR; sliding-window drafters (Sadhukhan et al., 2025; Yang et al., 2026) curb draft KV); and (iii) at $C=32$, verifying up to 512 nodes/step motivates budget pruning (§5.3).

### 5.3. Budget Allocation

**Uniform Width Pruning.** Halving $W$ halves verified nodes per step ($C_{\text{act}} W$) at a modest AL reduction. On Kimi-Linear-48B-A3B at $C=32$ ($W$: 16→8, LEXTOPK off), throughput rises +2.9%–+25.5% across all four tasks (Figure 3, top): GSM8K flips above AR (0.89× → 1.12×, +25.5%, AL 2.87→2.66), MATH-500 reaches 1.30× (+2.9%), HumanEval rises +12.9% (0.71× → 0.80×), and OPB rises +25.0% (0.49×→0.61×, though AL≈2.1 trails AR even at $C=1$, 0.42×).

**Cross-Request LEXTOPK Budgeting.** Unlike uniform pruning, which truncates confident drafts while leaving low-confidence slots underused, LEXTOPK reallocates the batch budget ($\bar{m} C_{\text{act}}$ tokens/step) dynamically by path survival probability so confident requests finish sooner and free concurrency slots earlier. LEXTOPK matches a serial frontier heap in all 421,100 GPU checks (2.24–3.78 µs/block for pack, bitonic sort, threshold, offsets). On 64-request Qwen DFlash-2 runs ($C=32$), LEXTOPK ($\bar{m}=8$, $m_{\min}=4$) lifts 27B OPB by +6.9% over $W=16$ (2,709.9→2,897.1 tok/s) and +10.1% over Uniform-8 (2,632.3), raises MultiNews by +8.7%–+15.9% and GovReport by +5.3%–+5.9% over $W=16$, and lifts 35B OPB by +1.6% over Uniform-8 (AL 3.74→4.02; Figure 3, bottom). On sustained 256-request streams across OPB, 1:1, and four-dataset mixes covering $(\bar{m}, m_{\min}) \in \{(8, 4), (8, 1), (6, 2)\}$, LEXTOPK wins **17/18** equal-budget comparisons over uniform allocation ( **12/12** with $m_{\min} \ge 2$), lifting batch throughput by +0.4%–+13.0% and beating unpruned $W=16$ across all 6/6 1:1 mix runs by up to +9.0%, while raising $m_{\min}$ from 1 to 4 at $\bar{m}=8$ lowers 95th-percentile time per output token (TPOT) in 4/6 settings (Tables B.3–B.4, §B.3).

_Table 2._ 48-row native-width serving throughput (tok/s, 80 GB NVIDIA GPUs, _C_ max=32; TP=2 Qwen/Kimi, TP=4 _,_ 2 Nemotron-3; _m_ ¯ = _W_ =16 rows 1–36, _W_ =8 rows 37–48, LEXTOPK off). TREESTACK beats Static-Tree in 126/126 standard-TP cells and serves 18/18 Nemotron-3 TP=2 OOM cells; last col: _C_ =32 vs. Static (or _×_ AR on OOM); unrounded ratios/medians.

|Model|Drafter|Benchmark|C = 1 AR|C = 1 Static|C = 1 TREESTACK|C = 1 ×AR|C = 8 AR|C = 8 Static|C = 8 TREESTACK|C = 32 AR|C = 32 Static|C = 32 TREESTACK|vs. Static|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Qwen3.8-27B|DFlash-2|HumanEval|86.3|501.8|532.0|6.16×|438.1|1,435.2|1,517.0|659.3|1,631.7|3,227.4|+97.8%|
|||GSM8K|87.1|448.0|475.3|5.46×|521.1|1,554.1|1,679.4|1,188.5|1,923.7|3,520.0|+83.0%|
|||MATH-500|88.8|513.3|559.1|6.30×|525.3|2,062.8|2,246.6|1,074.5|2,544.2|3,854.2|+51.5%|
|||OPB|88.8|310.1|337.7|3.80×|539.2|1,375.6|1,444.0|1,026.1|1,854.7|2,709.9|+46.1%|
|||MultiNews|86.7|226.6|244.7|2.82×|544.7|937.9|1,041.0|1,218.7|995.0|1,496.2|+50.4%|
|||GovReport|83.5|218.8|234.5|2.81×|427.6|456.8|768.1|768.5|456.9|955.3|+109.1%|
||MTP|HumanEval|86.3|220.7|231.7|2.68×|438.1|836.0|921.9|659.3|808.5|1,442.9|+78.5%|
|||GSM8K|87.1|222.5|232.8|2.67×|521.1|937.7|1,036.5|1,188.5|1,104.1|1,736.2|+57.3%|
|||MATH-500|88.8|236.6|248.6|2.80×|525.3|1,100.2|1,233.5|1,074.5|1,366.8|2,002.6|+46.5%|
|||OPB|88.8|205.1|214.1|2.41×|539.2|964.2|1,050.6|1,026.1|1,298.5|1,737.3|+33.8%|
|||MultiNews|86.7|184.4|195.2|2.25×|544.7|745.7|875.3|1,218.7|764.2|1,380.8|+80.7%|
|||GovReport|83.5|182.8|189.6|2.27×|427.6|339.3|657.2|768.5|338.9|828.3|+144.4%|
|Qwen3.6-35B-A3B|DFlash-2|HumanEval|269.1|803.0|834.1|3.10×|984.7|1,892.3|1,952.0|1,338.6|3,908.2|4,316.8|+10.5%|
|||GSM8K|285.9|750.9|835.1|2.92×|1,050.2|2,054.3|2,137.8|1,973.3|5,134.3|5,643.0|+9.9%|
|||MATH-500|303.4|879.3|930.0|3.07×|1,190.5|2,665.8|2,794.8|1,986.1|4,560.5|4,991.0|+9.4%|
|||OPB|301.9|517.3|548.6|1.82×|1,203.6|1,754.9|1,824.7|1,859.8|3,128.6|3,564.6|+13.9%|
|||MultiNews|291.0|411.5|435.5|1.50×|1,157.5|1,365.6|1,462.2|2,198.1|2,300.2|2,628.3|+14.3%|
|||GovReport|281.5|417.8|446.5|1.59×|1,083.6|1,334.0|1,419.0|1,745.6|1,946.8|2,141.2|+10.0%|
||MTP|HumanEval|269.1|390.1|406.1|1.51×|984.7|1,126.1|1,172.0|1,338.6|1,830.5|1,993.8|+8.9%|
|||GSM8K|285.9|398.0|416.7|1.46×|1,050.2|1,210.9|1,239.2|1,973.3|1,942.9|2,150.3|+10.7%|
|||MATH-500|303.4|429.7|460.1|1.52×|1,190.5|1,493.8|1,585.6|1,986.1|2,405.2|2,710.3|+12.7%|
|||OPB|301.9|379.6|403.3|1.34×|1,203.6|1,343.2|1,426.5|1,859.8|2,031.0|2,285.6|+12.5%|
|||MultiNews|291.0|333.4|357.6|1.23×|1,157.5|1,191.2|1,265.1|2,198.1|2,044.7|2,346.7|+14.8%|
|||GovReport|281.5|344.6|367.4|1.30×|1,083.6|1,149.1|1,227.3|1,745.6|1,637.3|1,813.3|+10.7%|
||EAGLE-3|HumanEval|269.1|393.1|412.8|1.53×|984.7|1,186.4|1,241.4|1,338.6|1,806.4|1,972.1|+9.2%|
|||GSM8K|285.9|397.9|431.3|1.51×|1,050.2|1,275.6|1,342.3|1,973.3|2,382.1|2,668.7|+12.0%|
|||MATH-500|303.4|470.5|485.4|1.60×|1,190.5|1,607.5|1,711.4|1,986.1|2,498.5|2,810.0|+12.5%|
|||OPB|301.9|381.4|399.8|1.32×|1,203.6|1,318.5|1,421.5|1,859.8|1,832.7|2,292.4|+25.1%|
|||MultiNews|291.0|306.0|311.2|1.07×|1,157.5|1,106.0|1,177.2|2,198.1|1,888.9|2,173.8|+15.1%|
|||GovReport|281.5|318.3|333.4|1.18×|1,083.6|1,072.5|1,166.2|1,745.6|1,567.5|1,770.8|+13.0%|
|Kimi-Linear-48B-A3B|DFlash|HumanEval|336.2|173.8|186.8|0.56×|933.8|597.1|621.6|1,168.7|799.4|828.7|+3.7%|
|||GSM8K|311.8|168.4|180.1|0.58×|871.0|630.5|661.8|1,569.3|1,340.3|1,398.9|+4.4%|
|||MATH-500|355.9|336.9|361.0|1.01×|1,241.1|1,443.3|1,524.5|2,219.5|2,659.8|2,794.1|+5.0%|
|||OPB|355.1|140.3|150.9|0.42×|1,060.0|484.9|522.7|1,602.0|784.4|786.5|+0.3%|
|||MultiNews|317.6|90.0|96.3|0.30×|898.8|384.2|409.1|1,540.4|766.1|792.3|+3.4%|
|||GovReport|298.7|90.6|97.0|0.32×|830.7|374.1|392.1|1,155.1|599.8|663.7|+10.7%|
|Nemotron-3|DFlash (TP4)|HumanEval|170.5|246.6|250.7|1.47×|763.4|921.7|966.4|1,239.6|1,684.9|1,746.6|+3.7%|
|||GSM8K|162.5|242.0|246.3|1.52×|666.7|763.4|803.8|1,193.6|2,048.2|2,059.0|+0.5%|
|||MATH-500|172.4|261.9|268.7|1.56×|783.3|976.7|990.7|1,370.6|1,851.8|1,938.9|+4.7%|
|||OPB|174.3|210.7|213.5|1.22×|854.1|871.3|899.3|1,643.8|1,905.6|2,012.6|+5.6%|
|||MultiNews|169.7|195.2|196.3|1.16×|793.3|787.4|803.7|1,535.9|1,499.8|1,635.1|+9.0%|
|||GovReport|166.5|203.0|207.6|1.25×|750.7|778.8|797.6|1,237.8|1,345.8|1,358.5|+0.9%|
||DFlash (TP2)|HumanEval|152.0|OOM|213.6|1.40×|572.1|OOM|734.7|903.1|OOM|1,362.9|OOM (1.51×)|
|||GSM8K|144.7|OOM|215.2|1.49×|523.5|OOM|657.9|851.3|OOM|1,615.7|OOM (1.90×)|
|||MATH-500|153.3|OOM|227.9|1.49×|588.9|OOM|792.4|954.6|OOM|1,531.5|OOM (1.60×)|
|||OPB|154.0|OOM|183.6|1.19×|615.6|OOM|685.6|1,119.9|OOM|1,509.2|OOM (1.35×)|
|||MultiNews|150.2|OOM|166.7|1.11×|587.6|OOM|600.5|1,051.8|OOM|1,210.2|OOM (1.15×)|
|||GovReport|145.0|OOM|174.1|1.20×|512.7|OOM|568.2|790.6|OOM|934.6|OOM (1.18×)|

_Figure 3._ High-concurrency ( _C_ =32) budget pruning vs. AR. **Top:** Uniform pruning ( _W_ : 16 _→_ 8, LEXTOPK off) on Kimi-Linear flips GSM8K above AR (0.89 _→_ 1.12 _×_ ), lifts MATH-500 to 1.30 _×_ , and gains +2.9%–+25.5% across all four tasks. **Bottom:** LEXTOPK ( _m_ ¯ =8 _, m_ min=4) on 64 Qwen DFlash-2 prompts lifts 27B OPB +6.9% over _W_ =16 (2 _,_ 709.9 _→_ 2 _,_ 897.1 tok/s), MultiNews +8.7%–+15.9%, GovReport +5.3%–+5.9%, and 35B OPB +1.6% over Uniform-8.

### 5.4. Kernel Performance

**Kernel and Two-Launch Fused Commit Scaling.** Under the $\bar{m}=8$ GDN diagnostic (Table 3), TREESTACK beats Static-16 by 1.86×–2.84× and Pruned-Static by 1.54×–2.55× while matching ReplaySSM Chain (0.933×–1.008×). On unpruned forward+staging ($C \in \{1, 8, 32\}$, 5 shapes/load), TREESTACK wins everywhere (2.33×–2.62× GDN, 1.79×–2.10× KDA, 2.13×–3.59× Mamba-2). Two-launch fusion speeds up CUDA-Graph commit by 6.48×–8.18× on GDN ($C=1$) and 1.47×–7.45× on KDA and Mamba-2 over per-layer launches, at most 1.3% slower than Static-Tree’s direct snapshot copy (AL $\le 4$, $C \le 8$), while the 3-slot stack speeds up $C=32$ verify 1.85×–2.28× vs. Shared16-WE across five Qwen shapes (Table B.5, §B.4).

_Table 3._ Layer-amortized _m_ ¯ =8 GDN diagnostic latency (ms; TP=2; Pruned-Static = _m_ ¯ =8 snapshot; Chain = ReplaySSM).

|Model|C|Static-16|Pruned-Static|Chain|TREESTACK|Static-16/TS↑|TS/Chain↓|
|---|---|---|---|---|---|---|---|
|Qwen3.8-27B|4|5.02|3.97|2.56|2.40|2.09×|0.937×|
||8|6.90|6.30|3.47|3.29|2.10×|0.949×|
||12|11.66|9.17|4.40|4.24|2.75×|0.965×|
||16|13.23|11.26|5.43|5.33|2.48×|0.982×|
||24|20.03|18.00|7.00|7.06|2.84×|1.008×|
||32|23.91|21.81|9.26|9.12|2.62×|0.985×|
|Qwen3.6-35B-A3B|4|2.73|2.25|1.57|1.47|1.86×|0.933×|
||8|3.56|3.01|1.76|1.68|2.11×|0.957×|
||12|4.54|3.59|2.05|1.96|2.31×|0.959×|
||16|5.68|4.86|2.30|2.22|2.56×|0.963×|
||24|8.71|7.75|3.66|3.62|2.41×|0.989×|
||32|10.58|9.51|4.32|4.31|2.45×|0.999×|

**Branching Trees vs. Chains.** At chain parity (Table 3), branching gains over chains depend on side-branch quality and verification width (Figure 4, §B.5). On Qwen DFlash-2 ($W=16$ vs. 16-node Replay-Chain), coherent side branches win **35/36** 64-prompt cells across all six tasks (17/18 on 27B, 1.00× tie on HumanEval $C=8$, $C=32$ median 1.77×, up to 2.44×; 18/18 on 35B, $C=32$ median 1.26×, up to 1.43×) plus +13.4% (1.13×) on 164-prompt 27B HumanEval at $C=16$ (36/37 total). In contrast, DFlash (Chen et al., 2026a) drafts future token positions in parallel in one block pass, so side branches add fewer accepted tokens than deeper chains and trail Replay-Chain (0.49×–0.89× on Kimi at $W=16$; 0.61×–0.87× at $W=8$, $C=32$; 0.58×–0.93× on Nemotron-3 at $W=8$); realizing branching gains with parallel drafters therefore benefits from tree-aware training or branch selection (Inco AI, 2026; Li et al., 2026b; Nie et al., 2026; Wang et al., 2026d). For 4-step MTP/EAGLE-3 on Qwen, 16-node trees verify 3.2× more tokens than 5-node chains, matching or edging chains only at $C=1$ on 27B MTP long-context tasks (1.00×–1.03×, 2/18) while 5-node chains lead under batching (0.62×–0.98×) since ∆AL < 0.9 does not amortize 3.2× tokens.

### 5.5. Numerical Fidelity and Sampling

Against SGLang’s reference, TREESTACK has 0.0 operator error and 0/4K Layer-0 top-1 flips on Qwen (Table 4), with zero flips across all 20 KDA (both TP slices) and 40 Mamba-2 layers (§B.6). Twig-style BF16-TC incurs 0.7%–1.1% Layer-0 flips; across 48 GDN settings at $W=16$, our Twig-style FP32 solver takes 2.4×–17.6× as long as TREESTACK, excluding short convolution and QKV packing (Wang et al., 2026c). In single-request greedy decoding ($C=1$), TREESTACK and Static-Tree produce identical outputs across all 4,800 paired BF16 requests on Qwen and Kimi, while FP8 Nemotron-3 matches mean AL within 0.04 (§B.6); multi-turn outputs likewise match whenever histories remain in cache (§B.7). Under stochastic decoding ($T \in \{0.6, 1.0\}$), prefix and 4-token binned $\chi^2$ checks (0/200 Holm–Bonferroni rejections, $\alpha=0.05$; §B.6) find no significant AR differences; TREESTACK reaches 3.01×–6.12× (27B) and 1.80×–3.05× (35B) HumanEval throughput vs. matched-$T$ AR ($C \in \{1, 8, 32\}$).

_Table 4._ Qwen Layer-0 error vs. SGLang reference (4K nodes) and GDN verify+commit latency ( _C_ =32 _, W_ =16, excl. conv/QKV packing).

|Model|Method|Max out|NRMSE|Max state|Top-1 flips|Lat. (ms)|
|---|---|---|---|---|---|---|
|Qwen3.8-27B|TREESTACK|0|0|0|0/4K (0.00%)|10.37|
||Twig-style FP32|1.22e−4|3.24e−5|4.77e−7|0/4K (0.00%)|101.92|
||Twig-style BF16|9.77e−4|3.21e−3|1.40e−2|45/4K (1.13%)|3.64|
|Qwen3.6-35B-A3B|TREESTACK|0|0|0|0/4K (0.00%)|4.36|
||Twig-style FP32|6.10e−5|3.50e−5|2.38e−7|1/4K (0.03%)|43.90|
||Twig-style BF16|2.44e−4|3.20e−3|5.48e−3|28/4K (0.70%)|1.56|

_Figure 4._ Branching trees (TREESTACK) vs. Replay-Chains across drafters (149 cells; §B.5). Qwen DFlash-2 ( _W_ =16) wins 36/37 cells across all six tasks (1.25 _×_ median, up to 2.44 _×_ ); 4-step MTP/EAGLE-3 16-node trees match 5-node chains only at _C_ =1 on 27B long-context tasks while chains lead under batching; DFlash trails Replay-Chain on Nemotron-3-Super-120B and Kimi-Linear-48B-A3B (58 cells).

## 6. Conclusion and Limitations

TREESTACK achieves provably optimal auxiliary full-state storage for single-pass recurrent tree verification under the single-working-state model, outperforming width-matched per-node snapshot verification across every standard-TP configuration. Pairing cross-layer stack sharing with snapshot-free short convolution and fused state commit cuts state-memory traffic and launch overhead—accelerating recurrent verification kernels by 1.8×–3.6× so serving speeds up even when cache capacity is ample—while reducing recurrent verification memory by 28×–70×. Across GDN, KDA, and Mamba-2, this memory reduction expands KV and prefix-cache capacity, eliminating minimum-GPU OOMs and long-input queuing while achieving 1.04×–2.92× snapshot-verifier throughput in multi-turn serving, and single-block LEXTOPK budgeting lifts sustained equal-budget throughput by up to 13.0% without host synchronization or operator approximation.

**Limitations and Future Work.** Because TREESTACK optimizes target-side verification without altering the drafter, gains still depend on draft quality and attention cost: beating AR requires accepted tokens to outweigh drafting and long-context KV reads, while beating chains requires coherent side branches (§5.2–§5.4). Future work includes sliding-window or branch-selective drafters and tiled shared-memory stack kernels.

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here.

## References

- Cao, H., Li, X., Wang, S., Wang, Z., Zhu, J., and Yang, H. SpecFit: Not all draft tokens cost the same in offloaded MoE inference. _arXiv preprint arXiv:2610.15417_ , 2026.
- Chen, J., Liang, Y., and Liu, Z. DFlash: Block diffusion for flash speculative decoding. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_ , 2026a.
- Chen, M., Tworek, J., Jun, H., Yuan, Q., de Oliveira Pinto, H. P., Kaplan, J., Edwards, H., Burda, Y., Joseph, N., Brockman, G., Ray, A., Puri, R., Krueger, G., Petrov, M., Khlaaf, H., Sastry, G., Mishkin, P., Chan, B., Gray, S., Ryder, N., Pavlov, M., Power, A., Kaiser, L., Bavarian, M., Winter, C., Tillet, P., Such, F. P., Cummings, D., Plappert, M., Chantzis, F., Barnes, E., Herbert-Voss, A., Guss, W. H., Nichol, A., Paino, A., Tezak, N., Tang, J., Babuschkin, I., Balaji, S., Jain, S., Saunders, W., Hesse, C., Carr, A. N., Leike, J., Achiam, J., Misra, V., Morikawa, E., Radford, A., Knight, M., Brundage, M., Murati, M., Mayer, K., Welinder, P., McGrew, B., Amodei, D., McCandlish, S., Sutskever, I., and Zaremba, W. Evaluating large language models trained on code. _arXiv preprint arXiv:2107.03374_ , 2021.
- Chen, R., Xu, M., Fang, Z., Ye, K., and Xu, C. DScale: Scaling block-diffusion speculative decoding with adaptive verification. _arXiv preprint arXiv:2609.37532_ , 2026b.
- Chen, Z., May, A., Svirschevski, R., Huang, Y., Ryabinin, M., Jia, Z., and Chen, B. Sequoia: Scalable, robust, and hardware-aware speculative decoding. In _Advances in Neural Information Processing Systems (NeurIPS)_ , volume 37, 2024.
- Cheng, X., Yu, X., Shao, C., Li, J., Xiong, Y., Qian, Y., Zhu, J., Ma, S., Zhang, X., Ye, J., Chen, Q., Deng, C., Yu, J., Dai, D., Zhang, Z., Wei, Y., Tan, Y., Yang, W., Xu, R., Wu, Y., Xu, Z., Wang, X., Chen, M., Tian, R., Bi, X., Hao, Z., Chen, S., Cao, H., Zhang, W., Xu, A., Zhang, H., Zhao, D., and Liang, W. DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation. _arXiv preprint arXiv:2607.05147_ , 2026.
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training verifiers to solve math word problems. _arXiv preprint arXiv:2110.14168_ , 2021.
- Dao, T. and Gu, A. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 10041–10071, 2024.
- Ershov, A. P. On programming of arithmetic operations. _Communications of the ACM_ , 1(8):3–6, 1958.
- Fabbri, A., Li, I., She, T., Li, S., and Radev, D. Multi-News: A large-scale multi-document summarization dataset and abstractive hierarchical model. In _Proceedings of ACL_ , pp. 1074–1084, 2019.
- Flajolet, P., Raoult, J.-C., and Vuillemin, J. The number of registers required for evaluating arithmetic expressions. _Theoretical Computer Science_ , 9(1):99–125, 1979. doi: 10.1016/0304-3975(79)90009-4.
- Gandhi, S. and Kozyrakis, C. Cadence: Regulating the speculation externality in LLM serving. _arXiv preprint arXiv:2612.04294_ , 2026.
- Ghantasala, S. M. TreeWY: Speculative verification for Gated DeltaNet hybrids. _arXiv preprint arXiv:2608.20961_ , 2026.
- Gloeckle, F., Idrissi, B. Y., Rozière, B., Lopez-Paz, D., and Synnaeve, G. Better & faster large language models via multi-token prediction. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 15706–15734, 2024.
- Guan, Y., Yu, C., Fang, S., Hu, W., Pan, Z., Wang, Z., Liu, Z., Zhou, Y., Ding, Y., Guo, M., and Leng, J. Yggdrasil: Bridging dynamic speculation and static runtime for latency-optimal tree-based LLM decoding. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025.
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. On calibration of modern neural networks. In _Proceedings of the 34th International Conference on Machine Learning (ICML)_ , volume 70 of _Proceedings of Machine Learning Research_ , pp. 1321–1330, 2017.
- He, L., Ma, S., Zhan, Q., Fan, Y., Cao, M., Lan, Q., Kang, Z., and Wang, X. ValuSpec: Plug-and-play candidate valuation before target verification for tree-based speculative decoding. _arXiv preprint arXiv:2610.31338_ , 2026.
- Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. Measuring mathematical problem solving with the MATH dataset. In _NeurIPS Track on Datasets and Benchmarks_ , 2021.
- Hu, S., Ren, X., Lu, Z., and Zhou, P. Where draft trees lose target mass: Exit-guided speculative decoding. _arXiv preprint arXiv:2610.11750_ , 2026.
- Huang, H., Kang, J., Yang, L., Yang, X., and Zhang, B. Multi-future drafting: Mixture block drafters for tree-verified speculative decoding. _arXiv preprint arXiv:2611.13017_ , 2026.
- Huang, L., Cao, S., Parulian, N., Ji, H., and Wang, L. Efficient attentions for long document summarization. In _Proceedings of NAACL-HLT_ , pp. 1419–1436, 2021.
- Inco AI. DFlash 2: Keep Drafting Parallel, 2026. https://inco.ai/blog/dflash2/.
- Kimi Team, Zhang, Y., Lin, Z., Yao, X., Hu, J., Meng, F., Liu, C., Men, X., Yang, S., Li, Z., Li, W., Lu, E., Liu, W., Chen, Y., Xu, W., Yu, L., Wang, Y., Fan, Y., Zhong, L., Yuan, E., Zhang, D., Zhang, Y., Liu, T. Y., Wang, H., Fang, S., He, W., Liu, S., Li, Y., Su, J., Qiu, J., Pang, B., Yan, J., Jiang, Z., Huang, W., Yin, B., You, J., Wei, C., Wang, Z., Hong, C., Chen, Y., Chen, G., Wang, Y., Zheng, H., Wang, F., Liu, Y., Dong, M., Zhang, Z., Pan, S., Wu, W., Wu, Y., Guan, L., Tao, J., Fu, G., Xu, X., Wang, Y., Lai, G., Wu, Y., Zhou, X., Yang, Z., and Du, Y. Kimi Linear: An expressive, efficient attention architecture. _arXiv preprint arXiv:2510.26692_ , 2025.
- Kwon, O., Shin, J., Kim, M., Keutzer, K., Kim, S., and Lee, J. W. SketchSSM: Write to the full state, read from a compact sketch. _arXiv preprint arXiv:2609.33051_ , 2026.
- Labonne, M. Open-PerfectBlend. Hugging Face dataset, https://huggingface.co/datasets/mlabonne/open-perfectblend, 2024.
- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-2: Faster inference of language models with dynamic draft trees. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)_ , 2024.
- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems (NeurIPS)_ , volume 38, 2025.
- Li, Z., Chen, Z., Delacourt, R., Oliaro, G., Wang, Z., Chen, Q., Lin, S., Yang, A., Zhang, Z., Chen, Z., Lai, S., Cheng, X., Miao, X., and Jia, Z. AdaServe: Accelerating Multi-SLO LLM serving with SLO-customized speculative decoding. In _Proceedings of the European Conference on Computer Systems (EuroSys)_ , 2026a.
- Li, Z., Li, T., Xie, C., Song, X., and Lu, H. From chains to trees: Parent-conditioned drafting for semi-autoregressive speculative decoding. _arXiv preprint arXiv:2608.02123_ , 2026b.
- Liou, Z.-W., Nover, H., Naik, A., Skliar, A., Shovkun, I., Shahaf, I., and Dao, T. ReplaySSM: Cache SSM inputs, not state. _arXiv preprint arXiv:2610.13778_ , 2026.
- Liu, L., Zhang, Y., and Xu, B. AdaSpark: Adaptive DSpark with online learning for tree verification and N-gram fill. _arXiv preprint arXiv:2610.05774_ , 2026a.
- Liu, T., Shen, Y., Cen, R., Shi, J., Zhang, J., Qin, G., Liu, H., Liu, S., Yu, G., and Zhu, J. D-cut: Adaptive verification depth pruning for batched speculative decoding. _arXiv preprint arXiv:2607.14647_ , 2026b.
- Ma, Z. LumoTree: Path-parallel speculative verification for hybrid language models. _arXiv preprint arXiv:2609.23900_ , 2026.
- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., Shi, C., Chen, Z., Arfeen, D., Abhyankar, R., and Jia, Z. SpecInfer: Accelerating generative large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_ , 2024.
- Nie, H., Gao, Z., Yu, J., Wang, B., Sun, J., and Liu, S. D3Tree: Learning to prune block-diffusion draft trees for efficient verification. _arXiv preprint arXiv:2611.11371_ , 2026.
- NVIDIA. Nemotron 3 Super: Open, efficient mixture-of-experts hybrid Mamba-Transformer model for agentic reasoning. _arXiv preprint arXiv:2604.12374_ , 2026.
- Oda, Y., Mathieu, R., Knyazhitskiy, R., and Chakhvadze, A. Trees from marginals: Autoregressive drafting with factorized priors. _arXiv preprint arXiv:2607.06763_ , 2026.
- Pan, L., Tao, Z., Wang, X., Zhao, Z., Wang, M., and Zhang, Y. Making every verified token count: Adaptive verification for MoE speculative decoding. _arXiv preprint arXiv:2605.00342_ , 2026.
- Pan, R., Wang, Z., Jia, Z., Karakus, C., Zancato, L., Dao, T., Wang, Y., and Netravali, R. Marconi: Prefix caching for the era of hybrid LLMs. In _Proceedings of Machine Learning and Systems (MLSys)_ , volume 7, 2025.
- Pan, T. The budget decides the drafter: Cross-entropy rates for speculative decoding. _arXiv preprint arXiv:2612.04869_ , 2026.
- Qwen Team. Qwen3.6-35B-A3B model card. Hugging Face model repository, https://huggingface.co/Qwen/Qwen3.6-35B-A3B, 2026a.
- Qwen Team. Qwen3.8-27B model card. Hugging Face model repository, https://huggingface.co/Qwen/Qwen3.8-27B, 2026b.
- Ringel, L. and Romano, Y. Accelerating speculative decoding with block diffusion draft trees. _arXiv preprint arXiv:2604.12989_ , 2026.
- Sadhukhan, R., Chen, J., Chen, Z., Tiwari, V., Lai, R., Shi, J., Yen, I. E.-H., May, A., Chen, T., and Chen, B. MagicDec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. In _International Conference on Learning Representations (ICLR)_ , 2025.
- Sethi, R. and Ullman, J. D. The generation of optimal code for arithmetic expressions. _Journal of the ACM_ , 17(4): 715–728, 1970. doi: 10.1145/321607.321620.
- Svirschevski, R., May, A., Chen, Z., Chen, B., Jia, Z., and Ryabinin, M. SpecExec: Massively parallel speculative decoding for interactive LLM inference on consumer devices. In _Advances in Neural Information Processing Systems (NeurIPS)_ , volume 37, 2024.
- Wang, G., Ma, T., Yang, Z., Wang, Z., Liu, M., Li, J., Huang, L., Xue, H., Hong, H., Xu, Q., and Huang, Q. CurveK: Throughput-curve estimation for batched speculative decoding. _arXiv preprint arXiv:2612.05252_ , 2026a.
- Wang, H., Zhang, S. Q., Liu, Z., and Li, S. HybridSpec: Throughput-aware speculative decoding for hybrid GDN-MoE models. _arXiv preprint arXiv:2611.04055_ , 2026b.
- Wang, J., Paliotta, D., May, A., Rush, A. M., and Dao, T. The Mamba in the Llama: Distilling and accelerating hybrid models. In _Advances in Neural Information Processing Systems (NeurIPS)_ , volume 37, 2024.
- Wang, J., Su, Y., Li, J., Xia, Q., Ye, Z., Duan, X., Wang, Z., and Zhang, M. OPT-Tree: Speculative decoding with adaptive draft tree structure. _Transactions of the Association for Computational Linguistics (TACL)_ , 13: 188–199, 2025.
- Wang, L., Su, Y., Wu, X., You, C., Liu, Y., Qiu, Z., Zhang, J., Zheng, J., Liu, F., Zhang, J., Tian, C., and Huan, C. Twig: Parallel and memory-efficient tree speculative decoding for hybrid-attention LLMs. _arXiv preprint arXiv:2608.01651_ , 2026c.
- Wang, Y., Bie, F., Guo, Y., Chen, Z., Luo, C., Su, Z., Wu, X., Zhang, T., Song, S. L., and Zhou, Z. Arbora: Candidate-aware mixture of speculators for block diffusion drafters. _arXiv preprint arXiv:2611.38735_ , 2026d.
- Wang, Z., Han, X., Yang, Z., Liu, F., Li, X., Gu, R., Zhong, S., and Tian, C. SpecLA: Efficient speculative decoding for linear-attention models. _arXiv preprint arXiv:2607.16673_ , 2026e.
- Wu, Y., Dukler, Y., Trager, M., Achille, A., Xia, W., and Soatto, S. Snakes and ladders: Accelerating state space model inference with speculative decoding. In _NeurIPS Workshop on Efficient Natural Language and Speech Processing (ENLSP-IV)_ , 2024.
- Wu, Y., Qin, Z., Wong, A., and Soatto, S. STree: Speculative tree decoding for hybrid state-space models. In _Advances in Neural Information Processing Systems (NeurIPS)_ , volume 38, 2025.
- Xie, J., Liu, R., Huang, H., Ling, Y., Dai, H., Zheng, Y., and Hu, W. Less experts, faster decoding: Cost-aware speculative decoding for mixture-of-experts. _arXiv preprint arXiv:2607.12696_ , 2026.
- Xiong, Y., Zhang, R., Li, Y., Wu, T., and Zou, L. DySpec: Faster speculative decoding with dynamic token tree structure. _World Wide Web_ , 28(3), 2025.
- Xu, T., Helenowski, E., Sankararaman, K. A., Jin, D., Peng, K., Han, E., Nie, S., Zhu, C., Zhang, H., Zhou, W., Zeng, Z., He, Y., Mandyam, K., Talabzadeh, A., Khabsa, M., Cohen, G., Tian, Y., Ma, H., Wang, S., and Fang, H. The perfect blend: Redefining RLHF with mixture of judges. _arXiv preprint arXiv:2409.20370_ , 2024.
- Yang, P., Du, C., Zhang, F., Wang, H., Pang, T., Du, C., and An, B. LongSpec: Long-context lossless speculative decoding with efficient drafting and verification. In _Proceedings of the Annual Meeting of the Association for Computational Linguistics (ACL)_ , pp. 1826–1844, 2026.
- Yang, S., Kautz, J., and Hatamizadeh, A. Gated Delta Networks: Improving Mamba2 with delta rule. In _International Conference on Learning Representations (ICLR)_ , 2025.
- Yang, Z., Qi, P., Zhang, S., Bengio, Y., Cohen, W., Salakhutdinov, R., and Manning, C. D. HotpotQA: A dataset for diverse, explainable multi-hop question answering. In _Proceedings of EMNLP_ , pp. 2369–2380, 2018.
- Zheng, Z., Zhang, C., Tang, C., and Zhao, T. DForkTree: Accelerating speculative decoding with fork-aware block diffusion draft trees. _arXiv preprint arXiv:2611.12356_ , 2026.

## A. Proofs of Main Theoretical Results

### A.1. Proposition 1: Fixed-Tree Coverage and Target-Only Additivity

**Setup.** Fix _F_ as in §3.1, allowing each $S_i$ to depend on all drafts in the batch. Use fresh i.i.d. verification draws $U_{i,u} \sim$ Uniform(0, 1) independent of _F_ . At each reached prefix $u$, use the exact normalized target distribution $P_i(\cdot \mid u)$ for the full path to $u$. Path-dependent logits processors use that path without modifying shared batch state. Greedy decoding assigns unit mass to the chosen argmax. Assume distinct sibling token IDs and no truncation by EOS or a length cap.

_Proof. Coverage bound._ For any conditionally lossless path verifier, extend request $i$’s block by ordinary target decoding to obtain $X$. For $v \in S_i \setminus \{0\}$, let $Z_{i,v}$ indicate acceptance. Acceptance requires a match to the length-$d_v$ path $\tau_v$, and conditional losslessness determines the match probability:

$$\Pr(Z_{i,v} = 1 \mid F) \le \Pr(X_{1:d_v} = \tau_v \mid F) = \pi_{i,v}.$$

Summing over $v$ and adding one bonus token gives (1), as in Svirschevski et al. (2024) and Hu et al. (2026).

_Conditional losslessness of Target-Only._ At $u$, partition $[0, M)$ into intervals of length $P_i(x \mid u)$, one per retained child $x$, where $M$ is their total probability. If $U_{i,u} < M$, Target-Only follows the child whose interval contains $U_{i,u}$. Otherwise it draws a bonus token from $P_i(\cdot \mid u)$ conditioned on the unretained tokens and stops. For $M < 1$, each unretained token $y$ thus has probability $(1 - M) \cdot P_i(y \mid u)/(1 - M) = P_i(y \mid u)$. For $M = 1$, a miss is impossible. Given _F_ and arrival at $u$, the next token therefore follows $P_i(\cdot \mid u)$, proving conditional losslessness.

_Attaining the bound._ For every retained non-root node $v$, ancestor closure ensures that the entire path to $v$ is retained. Target-Only follows every matching retained child, so it accepts $v$ if and only if $X_{1:d_v} = \tau_v$. Thus $\Pr(Z_{i,v} = 1 \mid F) = \pi_{i,v}$, giving equality in (1). Linearity of conditional expectation gives the batch identity in §3.1 even for dependent selections.

**Pruning and sibling order.** Under Target-Only, sibling order affects neither the target distribution nor expected length. Pruning preserves the distribution but can shorten the block. The same seed can yield different samples across trees. **Reusing an unconditioned stored proposal after pruning.** After deterministic pruning, _F_ fixes the first candidate, so its conditional distribution is a point mass. Reusing the stored proposal $q$ can therefore bias sequential residual rejection (Miao et al., 2024). Starting from $s = p$, accept $x$ with probability $\min\{1, s(x)/q(x)\}$ and normalize $(s - q)^+$ on rejection to update $s$. If all tests fail, draw the bonus from $s$.

Let root $r$ have three leaf children ($a, b, c$) in that order, with $p = (0.1, 0.1, 0.8)$ and $q = (0.2, 0.1, 0.7)$. Write $f(S) = E[L(S) \mid F]$. With $A = \{r, b\}$, the verifier always accepts $b$ despite $p(b) = 0.1$, violating losslessness with $f(A) = 2 > 1.1$. With $B = A \cup \{a\}$, the verifier accepts $a$ with probability 1/2. Rejection leaves $s = (0, 0, 1)$, so $b$ cannot be accepted and $f(B) = 3/2 < f(A)$, violating monotonicity. Adding $c$ gives both sets length 2, violating submodularity because $B$ gains 1/2 while $A$ gains 0. Averaging over sibling permutations changes only the mean for $B$ to $(2 + 3/2)/2 = 7/4$. Both monotonicity and submodularity still fail.

### A.2. Proposition 2: Optimal and Deterministic LEXTOPK Selection

_Proof. Key order._ For the scores in §3.3, unsigned float32 encodings preserve order after mapping -0.0f to +0.0f. In (3), the validity bit ranks valid nodes first, and the reversed ID fields break ties uniquely. Thus descending key order matches ascending lexicographic order of $(-\hat{Q}_{i,v}, i, v)$.

_Closure and optimality._ All active roots are retained. Each non-root parent outranks its children by score or, on a tie, by smaller node ID. Every prefix is therefore ancestor-closed. The next node is always the highest-ranked frontier node, proving agreement with the frontier queue at every budget. The top $k$ nonnegative scores maximize the sum even without ancestry constraints, and their nodes form a feasible set. If $\hat{Q}_{i,v} = \pi_{i,v}$, Proposition 1 also gives optimal expected batch output length under Target-Only.

_Per-request floors._ For fixed feasible counts $n_i = |S_i| \ge m_i$ (§3.3), taking each request’s first $n_i - 1$ non-root nodes in local key order preserves ancestry and maximizes the total score. Since $n_i - 1 \ge t_i$, some optimum contains each request’s first $t_i$ non-root nodes. Taking the top $k - \sum_i t_i$ remaining nodes globally then completes an optimum, since each parent is already retained or ranks ahead of its children.

_Reservation bit._ Setting 0-indexed bit $B+1$ gives reserved nodes priority and requires $B+2 = 34 + b_C + b_W \le 64$ bits (uint64) when $b_C + b_W \le 30$.

### A.3. Theorem 1: Minimum Auxiliary Live-State Storage

We consider a single-pass execution model in which each node’s recurrent state is computed exactly once from its parent’s state. Each state is treated as an indivisible, fixed-size storage unit and must be retained until its last use. In addition to one working state, we minimize the peak number of auxiliary state slots. For one request and one recurrent layer (§4), the last child at a fork can reuse the parent’s slot, explaining why (4) adds one to the second-largest demand.

_Proof. Upper bound._ Induct on tree size. A leaf needs no slots, and a unary root passes its working state to its child. At a fork $r$, let $a \ge b$ be the two largest child demands, counting ties. ERSHOV-LAST saves $h(r)$ once and visits a child of demand $a$ last, starting the first child from the working state and reloading $h(r)$ before each subsequent child. Each earlier subtree needs at most $b$ slots plus one for the parent; the last reload frees that slot, so the peak is at most $\max\{a, b + 1\} = e(r)$. _Lower bound for arbitrary interleavings._ Immediately after a node update, before any reload, count the earlier nodes that still have an unevaluated child. Each needs its own auxiliary slot because the working state holds the newly updated node. We prove by induction that this count reaches at least $e(r)$ in every valid schedule. Restricting the update order to a child subtree preserves its internal count at each of its updates, so leaf and unary cases follow immediately, and at a fork the subtree of demand $a$ alone forces a count of at least $a$. To see why $b + 1$ is also necessary, consider the two subtrees of demands $a$ and $b$: call the one that _finishes first X_ and the other $Y$. By induction, at some update in $X$ its internal count reaches at least $b$, while $Y$ is still unfinished even if the schedule alternates between them. Let $w$ be the first node of $Y$ updated after that instant; its parent lies in $\{r\} \cup Y$, has already been updated (as no update in $Y$ intervenes before $w$), and must retain its state for $w$, forcing one extra slot outside $X$. Thus every schedule needs at least $\max\{a, b + 1\}$ slots. _Tightness._ Let $m(k)$ be the smallest tree size with demand at least $k$. Then $m(0) = 1$. For $k \ge 1$, every child of a smallest such tree has demand below $k$ by minimality, so (4) requires at least two children of demand $k - 1$, giving $m(k) \ge 1 + 2m(k - 1)$. Joining two smallest $(k - 1)$-subtrees attains the bound, so $m(k) = 1 + 2m(k - 1) = 2^{k+1} - 1$ (attained by a perfect binary tree). The worst case is $S(W) = k$ exactly when $m(k) \le W < m(k + 1)$, which gives (5).

**Full-state transfers.** On an $n$-node tree with $F$ forks, $U$ unary nodes ($d=1$), and $L$ leaves ($n = F + U + L$), ERSHOV-LAST uses $F$ saves and $\sum_{u : d(u) > 0} (d(u) - 1) = (n - 1) - (n - L) = L - 1$ reloads. Including the initial read of $h_0$ gives $F + L = n - U$ forward transfers (empty commit), and a nonempty commit rereads $h_0$ and writes $h'$ once for $F + L + 2 = n - U + 2 \le n + 2$ total transfers, compared with $2W + 2$ at $n = W$ for per-node snapshots.

**Replay equivalence.** Fix the path and the initial prefix state. Verification leaves $(h_{0,i,\ell}, H_{i,\ell})$ unchanged; if replay and the sequential reference use identical operands, operations, and rounding at each step, induction along the path gives the same committed state (while (6) updates the short-convolution history). Across GDN, KDA, and Mamba-2, persistent 2D states, shared fork-stack slots, and register accumulators use FP32, while convolution histories and staged 1D replay operands use BF16 (empirical operator coverage in Appendix B.6; under concurrent serving, dynamic batching can still change GEMM and attention reduction orders).

## B. Experimental Protocol and Supporting Results

### B.1. Evaluation Protocol

**Runs and reproducibility.** Experiments ran on SGLang v0.5.20.dev430+gffe98a427 (PyTorch 2.13.0+cu130, Triton 3.7.1, FlashInfer 0.6.18) under SGLang’s default overlap-scheduled runtime with fixed weights, prompts, permutations, and decoding settings (4,096-token cap, $T=0$ unless noted). Fixed 64-prompt subsets (plus 48 HotpotQA prompts; OPB median 77.5, max 805 tokens) use deterministic slices (OPB 0–63; MultiNews and GovReport length/ID-stratified). Each configuration ran in two reversed-order (AB/BA) passes on fresh server boots after an untimed full-concurrency warm-up and cache reset, and we report the two-pass mean throughput (total output tokens divided by wall time on identical 80 GB NVIDIA GPUs and TP degree).

**Pass-to-pass repeatability.** Across all evaluated configurations, the median relative throughput difference between the two reversed passes ($|y_1 - y_2|/\bar{y}$) was 1.1%, with 95.9% of configurations within 10%.

### B.2. Recurrent Memory and KV Capacity

For packed GDN at $W=16$, (7) gives the workspace in bytes below, where $c$ is capacity, $H_v$ counts local value heads, $D_v \times D_k$ is state shape, and $D_{\text{qkv}}$ is local projection width:

$$B_{\text{workspace}} = \underbrace{4c \cdot 3 H_v D_v D_k}_{\text{shared FP32 stack}} + \underbrace{2 L_{\text{rec}} c \cdot 16(2D_{\text{qkv}} + 2H_v)}_{\text{BF16 replay}} + \underbrace{B_{\text{meta}}(c, 16, T_{\text{ctx}})}_{\text{metadata}}.$$

For the replay term on the other recurrent families, KDA stages pre- and post-convolution ($q, k, v$), channelwise decays, and per-head $\beta$, whereas Mamba-2 stages pre- and post-convolution ($x, B, C$) and $\Delta t$. For budgeted packed-GDN ($\bar{m}<W$, $W=16$), $B_{\text{meta}}(c, 16, T_{\text{ctx}}) = c(3,792 + 16T_{\text{ctx}}) + 16$ bytes: $868c+4$ for schedule and ancestry tables, $72c$ for state and path indices, and $c(2,852+16T_{\text{ctx}})+12$ for packed-tree pruning buffers and the $16 \times T_{\text{ctx}}$ 1-byte tree-attention mask, matching all 98 runtime allocations (∼4 MiB/request at $T_{\text{ctx}}=262,144$).

_Table B.1._ Recurrent verification payload per request per GPU (excluding metadata; 1 MiB = 2<sup>20</sup> bytes). **(a)** Qwen3.8-27B (TP=2 _, W_ =16) component and ablation breakdown. **(b)** Cross-architecture payload across target configurations (<sup>_∗_</sup> Kimi-Linear-48B-A3B at TP=1 is an analytical single-GPU estimate).

**(a) Qwen3.8-27B (TP=2, W =16) breakdown**

|Component|Bytes|MiB|
|---|---|---|
|Static state (48 · 16 · 24 · 128<sup>2</sup> · 4)|1,207,959,552|1,152.00|
|Static conv. (48 · 16 · 5,120 · 3 · 2)|23,592,960|22.50|
|**Static-16 total**|**1,231,552,512**|**1,174.50**|
|Three slots per layer, state only|226,492,416|216.00|
|Shared 16-slot buffer plus replay|40,968,192|39.07|
|Shared stack (3 · 24 · 128<sup>2</sup> · 4)|4,718,592|4.50|
|QKV replay (48 · 16 · 2 · 5,120 · 2)|15,728,640|15.00|
|Gate replay (48 · 16 · 2 · 24 · 2)|73,728|0.07|
|**TREESTACK total**|**20,520,960**|**19.57**|

**(b) Cross-architecture payload (bytes)**

|Model|TP, W|Static|TREESTACK|Ratio|
|---|---|---|---|---|
|Qwen3.8-27B|2, 16|1,231,552,512|20,520,960|60.0×|
|Qwen3.6-35B-A3B|2, 16|515,112,960|11,040,768|46.7×|
|Kimi-Linear-48B-A3B|2, 16|347,340,800|12,331,008|28.2×|
|Kimi-Linear-48B-A3B<sup>∗</sup>|1, 16|694,681,600|24,662,016|28.2×|
|Nemotron-3-Super-120B-FP8|2, 16|1,361,838,080|19,480,576|69.9×|
|Nemotron-3-Super-120B-FP8|2, 8|680,919,040|10,788,864|63.1×|

**Payload breakdown.** On Qwen3.8-27B (TP=2, $W=16$; Table B.1a), Static-16 uses 1,174.50 MiB per request (1,152.00 MiB of 2D recurrent state plus 22.50 MiB of convolution snapshots). Without cross-layer sharing, ERSHOV-LAST alone (three slots per layer, §4.1) cuts 2D state by 5.33× (1,152.00→216.00 MiB). Sharing a 16-slot buffer across all 48 layers with 1D replay lowers total payload to 39.07 MiB, and combining cross-layer sharing with ERSHOV-LAST (three slots) halves it to 19.57 MiB—a 60.0× reduction below Static-16 that saves 624 MiB/GPU over the shared 16-slot layout at capacity $c=32$. Across all six target configurations in Table B.1b, TREESTACK cuts per-request payload by 28.2×–69.9×. **Startup KV capacity.** Freed recurrent workspace directly expands the startup KV-cache pool (Table B.2). On long-context Qwen3.8-27B runs ($C=32$), Static-16 leaves only 35.6K–42.1K KV tokens (vs. 971.8K–1.18M for TREESTACK-16, 23.1×–33.3×), fitting only a few active requests at once while queuing the rest; TREESTACK-16 cuts GovReport median TTFT from 30.0–43.4 s to 2.4–3.3 s (Figure 2b). TREESTACK also enables minimum-GPU deployments where Static-Tree fails to start with OOM: single-GPU Qwen3.8-27B (TP=1) reaches 692.1 and 884.1 tok/s on MultiNews at $C=8$ and 16; 2-GPU Nemotron-3 (TP=2, Table 2) fits 1,388,038 KV tokens; and Kimi-Linear (TP=2) under a 57.5 GiB per-GPU memory cap (emulating a single-GPU budget) fits 282,325 KV tokens and reaches 847.8 tok/s at $C=32$.

_Table B.2._ Startup KV-cache capacity (tokens) across standard-TP target–drafter pairs ( _C_ max=32).

|Model|Drafter|TP, W|Static|TREESTACK|Gain|
|---|---|---|---|---|---|
|Qwen3.8-27B|DFlash-2|2, 16|42,105|971,805|23.1×|
||MTP|2, 16|35,568|1,184,021|33.3×|
|Qwen3.6-35B-A3B|DFlash-2|2, 16|924,087|1,662,963|1.80×|
||MTP|2, 16|1.76M|3.24M|1.84×|
||EAGLE-3|2, 16|1.81M|3.29M|1.81×|
|Kimi-Linear-48B-A3B|DFlash|2, 16|359,491|714,851|1.99×|
|Nemotron-3-Super-120B-FP8|DFlash|4, 8|5.95M|8.35M|1.40×|

### B.3. Cross-Request Budget Allocation and Serving

**Sustained streams.** At $C=32$, three 256-request streams build on the 64-prompt subsets: (i) OPB (×4); (ii) 1:1 mix (64 HumanEval + 64 MATH-500 + 64 OPB ×2); and (iii) Four-dataset mix (64 each of HumanEval, MATH-500, OPB, MultiNews). At $\bar{m}=8$, (8, 4) and (8, 1) shared the same Uniform-8 passes paired 1-to-1. Separately, 10 untimed trace runs verified exact budget adherence over 116,909 request-steps.

**Allocation by task.** On the 1:1 mix, LEXTOPK used a mean budget of eight nodes per request and a floor of four (Table B.3). On both models, OPB averaged fewer than eight nodes per active request-step, while HumanEval and MATH-500 each averaged more than eight.

_Table B.3._ Mean allocated nodes per active request-step on the 1:1 mix under LEXTOPK ( _m_ ¯, _m_ min) = (8 _,_ 4) (vs. uniform 8.00 across all tasks; untimed traces).

|Model|OPB|HumanEval|MATH-500|
|---|---|---|---|
|Qwen3.8-27B|6.56|13.08|9.90|
|Qwen3.6-35B-A3B|6.60|12.24|10.16|
|Uniform (8, 8)|8.00|8.00|8.00|

**Serving throughput.** In a separate paired comparison with Uniform-8 on 64 OPB requests at $C=32$, LEXTOPK (8, 4) raised mean accepted length over Uniform-8 by 9.5% on 27B (4.33→4.74) and 7.5% on 35B (3.74→4.02), lifting batch throughput by +10.1% on 27B (2,897.1 vs. 2,632.3 tok/s) and +1.6% on 35B (3,504.8 vs. 3,450.9 tok/s). On 256-request OPB streams, (8, 4) ratios are 1.032× on 27B and 1.035× on 35B (Table B.4). Across all 18 equal-budget comparisons in Table B.4, LEXTOPK wins 17/18 (12/12 with $m_{\min} \ge 2$; sole near-tie 0.997× on 35B OPB (8, 1)), lifting batch throughput by +0.4%–+13.0% and active per-request throughput by +9.8%–+41.2%. Against unpruned $W=16$ trees on the 1:1 mix (3,728.8 tok/s on 27B; 4,534.0 tok/s on 35B), LEXTOPK wins all 6/6 configurations by +0.4%–+9.0% (up to +9.0% on 27B (8, 4) and +7.8% on 35B (8, 1), +7.0% at (6, 2)).

**Tail performance.** Across all 18 comparisons (Table B.4), 95th-percentile time per output token (TPOT) ratios span 0.859×–1.283× (< 1: lower tail latency); at $\bar{m}=8$, raising $m_{\min}$ 1→4 lowered P95 TPOT in 4/6 settings.

_Table B.4._ Qwen DFlash-2 (TP=2 _, C_ =32, 256 req/stream). LEXTOPK ( _m_ ¯, _m_ min) vs. Uniform ( _m_ ¯, _m_ ¯) (tok/s); ratios are LEXTOPK/Uniform. _Pass Range_ : min–max per-pass ratio; _Per req._ : active tok/s; _P95 TPOT_ : 95th-pct. latency ratio ( _↓_ better).

|Model|Stream|m̄, m_min|LEXTOPK|Uniform|Batch|Pass Range|Per req.|AL|P95 TPOT|
|---|---|---|---|---|---|---|---|---|---|
|Qwen3.8-27B|OPB|8, 4|3,629.1|3,516.4|1.032|[1.023, 1.041]|1.137|1.068|1.111|
|||8, 1|3,773.6|3,516.4|1.073|[1.060, 1.086]|1.127|1.083|1.125|
|||6, 2|3,591.0|3,397.2|1.057|[1.057, 1.057]|1.218|1.089|1.183|
||1:1|8, 4|4,066.2|3,805.3|1.069|[1.064, 1.073]|1.198|1.106|1.161|
|||8, 1|3,873.2|3,805.3|1.018|[0.981, 1.055]|1.178|1.086|1.242|
|||6, 2|3,744.0|3,506.4|1.068|[1.058, 1.078]|1.334|1.119|1.245|
||Four|8, 4|3,355.7|3,342.8|1.004|[0.988, 1.019]|1.204|1.087|1.234|
|||8, 1|3,407.7|3,342.8|1.019|[1.017, 1.022]|1.214|1.089|1.142|
|||6, 2|3,237.1|2,889.5|1.120|[1.094, 1.147]|1.412|1.122|1.155|
|Qwen3.6-35B-A3B|OPB|8, 4|4,360.2|4,214.2|1.035|[1.027, 1.042]|1.144|1.061|1.110|
|||8, 1|4,200.1|4,214.2|0.997|[0.995, 0.998]|1.098|1.054|1.216|
|||6, 2|4,352.2|4,210.5|1.034|[1.026, 1.041]|1.177|1.083|1.162|
||1:1|8, 4|4,637.0|4,481.2|1.035|[0.970, 1.104]|1.190|1.093|1.148|
|||8, 1|4,886.3|4,481.2|1.090|[1.059, 1.123]|1.220|1.093|0.865|
|||6, 2|4,853.4|4,295.6|1.130|[1.128, 1.132]|1.310|1.141|1.283|
||Four|8, 4|4,573.6|4,195.6|1.090|[1.068, 1.113]|1.207|1.101|0.859|
|||8, 1|4,376.1|4,195.6|1.043|[1.027, 1.058]|1.199|1.094|1.128|
|||6, 2|4,362.1|4,013.2|1.087|[1.073, 1.101]|1.343|1.117|1.109|

### B.4. Kernel and Fused-Commit Latency

Table B.5 reports commit-only latency (§5.4: forward and staging). SGLang’s native Static-16 commit copies accepted states and short-convolution windows directly across all layers without replaying recurrence (0.474 ms on 27B and 0.223 ms on 35B in CUDA Graph at $C=8$, AL=4); TREESTACK’s two-launch cross-layer fused replay matches that latency (0.480 ms on 27B and 0.219 ms on 35B) despite replaying the accepted path. On branching GDN trees ($C=1$, AL $\in \{1, 4\}$), median fused commit took 0.064–0.083 ms (27B) and 0.028–0.040 ms (35B); at $C=8$, $m=8$ (AL=5.5), cross-layer fusion cut commit latency from 1.128→0.521 ms (27B) and 0.606→0.232 ms (35B).

**Ablation of recurrent state storage.** We timed verify across all 48 (27B) and 30 (35B) layers on five shapes (typical 16-node DFlash-2, mixed, bushy, 16-node chain, pruned 8-node) and $C \in \{1, 4, 8, 16, 32\}$ (50 settings, 100-replay AB/BA medians; fixed ERSHOV-LAST order, FP32 states, BF16 1D operands). On verify alone, the 3-slot stack ($F+L$ transfers/layer) beat Shared16-WE ($n+L$) by 1.08–2.28× and Shared16-RW ($2n$) by 1.09–2.31×, reaching 1.85–2.28× vs. Shared16-WE across all five shapes at $C=32$ (typical DFlash-2: 18.59→8.16 ms [2.28×] 27B, 8.08→3.59 ms [2.25×] 35B; 1.72–2.05× w/ AL=4 commit). The maximum absolute difference was 0.0 for both verification outputs and committed states; per-request payload fell 39.07→19.57 MiB (−49.9%, 27B) and 23.53→10.53 MiB (−55.3%, 35B), cutting analytical full-state verify traffic 37.5%–94.1% vs. Shared16-WE (54.5% on typical DFlash-2 at $C=32$: 50,688→23,040 MiB 27B, 21,120→9,600 MiB 35B). This ablation isolates scratch storage, not full D3Tree.

_Table B.5._ Commit-only latency (ms), per-layer launches vs. two-launch cross-layer fusion (AL counts replayed nodes including the root; “—” indicates configurations not separately profiled). For _C_ =1 GDN (CUDA Graph and eager), entries report means across ( _m,_ AL) _∈{_ (8 _,_ 2) _,_ (16 _,_ 5) _}_ ; for _C_ =1 KDA and Mamba-2, medians across branching trees with AL _∈{_ 1 _,_ 4 _}_ ; for _C_ =8, medians at AL=4 (native cross-layer Static-16 snapshot copy takes 0.474 ms on 27B and 0.223 ms on 35B).

|Model or layer|Graph, C=1 Layer|Graph, C=1 Fused|Graph, C=8, AL=4 Layer|Graph, C=8, AL=4 Fused|Eager GDN Layer|Eager GDN Fused|
|---|---|---|---|---|---|---|
|Qwen3.8-27B|0.431–0.606|0.067–0.087|—|0.480|3.51|0.089|
|Qwen3.6-35B-A3B|0.263–0.375|0.036–0.046|—|0.219|2.16|0.039|
|KDA (20L)|0.142–0.238|0.022–0.032|0.351|0.163|—|—|
|Mamba-2 (40L, TP4)|0.236–0.368|0.039–0.050|0.568|0.274|—|—|

### B.5. End-to-End Decoding Comparisons

**Break-even against AR on Kimi-Linear.** At $C=1$, $W=16$, post-TTFT decode break-even on GSM8K was 5.30 tok/step (14.26/2.69, Table B.6); TREESTACK averaged 2.86 (57.8% of AR), beating AR only on MATH-500 (AL=5.39, 1.014×).

_Table B.6._ Kimi-Linear-48B-A3B ( _C_ =1 _, W_ =16) post-TTFT decode latency: AR ms/tok, TREESTACK ms/step, and Table 2 _×_ AR throughput ratio.

|Task|Tree AL|AR (ms/tok)|TREESTACK (ms/step)|×AR|
|---|---|---|---|---|
|HumanEval|2.83|2.75|14.36|0.556|
|GSM8K|2.86|2.69|14.26|0.578|
|MATH-500|5.39|2.76|14.57|1.014|
|OPB|2.18|2.73|14.25|0.425|
|MultiNews|1.45|2.77|14.39|0.303|
|GovReport|1.46|2.86|14.29|0.325|

**Trees versus chains.** Across 149 matched comparisons (Figure 4), Qwen DFlash-2 trees ($W=16$) beat equal-budget 16-node Replay-Chain in 35/36 64-prompt cells (17/18 on 27B with a 1.00× tie on HumanEval $C=8$; 18/18 on 35B) plus +13.4% (1.13×) on full 164-prompt 27B HumanEval at $C=16$ (36/37 total; median 1.25×, up to 2.44×). With DFlash, trees beat Replay-Chain in 0/18 ($W=16$) and 0/4 ($W=8$, $C=32$) cells on Kimi (0.49×–0.89×) and 0/18 (TP=4) / 0/18 (TP=2) cells on Nemotron-3 (0.58×–0.93×). At 4 MTP/EAGLE-3 steps on Qwen, 16-node trees matched or edged 5-node chains only at $C=1$ on 27B MTP long-context tasks (2/18, 1.00×–1.03×) and beat chains in 0/36 35B MTP/EAGLE-3 cells (0.62×–0.98×).

### B.6. Numerical Fidelity and Sampling Checks

**Operators.** Against SGLang’s reference, TREESTACK had 0.0 error and zero flips in Qwen Layer-0 probes (Table 4: 200 batches, 4,000 nodes, 248,320 vocab), all 20 KDA (200 probes, 2,260 decisions, both TP slices) and 40 Mamba-2 layers (400 probes, 4,480 decisions, TP slices), plus synthetic gates.

**Single-turn greedy decoding.** At $C=1$, TREESTACK matched Static-Tree output hashes across all 38/38 BF16 cells (4,800/4,800 paired requests over two waves: 2,496/2,496 parallel DFlash/DFlash-2 and 2,304/2,304 serial MTP/EAGLE-3 across Qwen and Kimi, 100%), while FP8 Nemotron-3 matched mean AL within 0.04 (mean diff 0.016) across all six tasks.

**Stochastic decoding.** On Qwen, 6,144 prefix tests (4,096 at $T>0$, 20,000 draws each) had zero family $\chi^2$ rejections (max AL diff 0.00144, 24 conditions). On 96,000 four-token GPU trajectories ($T \in \{0.6, 1.0\}$), 0/200 Holm–Bonferroni binned $\chi^2$ tests rejected AR equality ($\alpha=0.05$; median total variation 0.0245), showing no significant deviation across tested bins.

### B.7. Multi-Turn Hybrid Prefix-Caching Evaluation

**Protocol.** Following the two-pass protocol in Appendix B.1, we compared AR, Static-16, and TREESTACK-16 across two Qwen models and two four-turn interleaved workloads with SGLang hybrid prefix caching (Pan et al., 2025) (UnifiedRadixCache, TP=2, DFlash-2 at $W=16$; Table B.7) in reversed three-method order—Pass 1: (TREESTACK-16, Static-16, AR); Pass 2: (AR, Static-16, TREESTACK-16). OPB ($S=48$ dialogues/model) uses each dialogue’s first four user turns; GovReport ($S=32$ shortest documents on 27B; all $S=64$ on 35B) pairs each Turn-1 document with three fixed analytical follow-ups (Turns 2–4). For $t \in \{2, 3, 4\}$, each method appends its own Turn $t-1$ output token IDs (no retokenization) before the Turn-$t$ user turn in round-robin passes over all $S$ sessions. All three methods shared a 49,152-token context limit, 8,192-token chunked prefill, page size 1, a 64-token recurrent state-tracking interval (extra_buffer), and a 0.90 static memory fraction. We report the realized aggregate turn-4 working set (user tokens plus generated assistant turns without prefix deduplication: ∼140K, ∼304K, ∼135K, and ∼859K tokens) and compute speedup ratios from unrounded two-pass means. Follow-up cache hit rate (Hit) is token-weighted across Turns 2–4, and startup recurrent workspace (WS) counts Cap+1 per-request snapshot slots for Static-16 versus Cap=32 shared 3-slot stack and 1D replay buffers for TREESTACK-16.

**Multi-turn $C=1$ repeatability and parity.** At $C=1$, pass-to-pass outputs matched on 100% of turns (768/768) for both AR and TREESTACK-16 (99.7% for Static-16). Between Static-16 and TREESTACK-16, outputs matched on 100% of follow-up turns whenever both caches retained the dialogue history (144/144 follow-up turns on Qwen3.6-35B-A3B OPB and 64/64 turns in an 8-session-per-model in-cache control, plus 191/192 Turn-1 sessions). Output differences arose mainly in the three memory-pressured workloads where Static-16 evicted cached prefixes (0.0%–6.8% hits) and re-prefilled history while TREESTACK-16 reused cached states; once minor numerical differences between cache reuse and re-prefilling alter a single token, subsequent turn prompts also change.

_Table B.7._ Four-turn interleaved Qwen + DFlash-2 serving with SGLang hybrid prefix caching (UnifiedRadixCache, extra_buffer, TP=2 _, W_ =16). **(a)** Startup per-GPU recurrent workspace (WS, 1 MiB=2<sup>20</sup> bytes), KV-cache pool, Mamba state slots, and active request capacity (Cap). **(b)** Four-turn serving throughput (tok/s), mean AL, Turns 2–4 token-weighted prefix-cache hit rate (Hit), median TTFT, median end-to-end turn latency (E2E, including queue wait), and speedups over Static-16 and AR.

**(a) Startup per-GPU recurrent workspace, cache pools, and request capacity**

|Model|Method|WS (MiB)|KV Pool (tokens)|Mamba Slots|Cap|
|---|---|---|---|---|---|
|Qwen3.8-27B|AR|0.0|764,520|291|32|
||Static-16|7,047.0|54,292–55,184|25–26|5|
||TREESTACK-16|626.3|543,722–544,614|271–272|32|
|Qwen3.6-35B-A3B|AR|0.0|2,043,420–2,045,468|583|32|
||Static-16|16,211.3|511,950|320|32|
||TREESTACK-16|337.0|900,699|565|32|

**(b) Four-turn serving throughput, follow-up cache hit rate, and turn latency**

|Workload|C|Method|Tok/s|AL|Hit|TTFT (ms)|E2E (s)|vs. Static-16 Tok/s|vs. Static-16 TTFT|vs. Static-16 E2E|vs. AR Tok/s|vs. AR E2E|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Qwen3.8-27B OPB (S=48) ∼140K tok|1|AR|87.2|1.00|95.8%|129|4.15|0.33×|1.13×|0.32×|1.00×|1.00×|
|||Static-16|266.5|4.89|0.0%|145|1.33|1.00×|1.00×|1.00×|3.05×|3.12×|
|||TREESTACK-16|280.2|4.81|95.9%|137|1.27|1.05×|1.06×|1.05×|3.21×|3.27×|
||8|AR|507.7|1.00|95.8%|138|5.17|0.60×|14.02×|0.71×|1.00×|1.00×|
|||Static-16|839.8|4.76|0.0%|1,936|3.69|1.00×|1.00×|1.00×|1.65×|1.40×|
|||TREESTACK-16|1,207.5|4.80|95.8%|160|1.99|1.44×|12.09×|1.85×|2.38×|2.60×|
||32|AR|1,032.2|1.00|95.8%|300|6.96|1.22×|43.20×|2.31×|1.00×|1.00×|
|||Static-16|845.5|4.82|0.0%|12,978|16.05|1.00×|1.00×|1.00×|0.82×|0.43×|
|||TREESTACK-16|1,986.2|4.93|95.9%|316|3.70|2.35×|41.12×|4.34×|1.92×|1.88×|
|Qwen3.8-27B GovReport (S=32) ∼304K tok|1|AR|87.2|1.00|99.1%|129|9.98|0.34×|4.20×|0.32×|1.00×|1.00×|
|||Static-16|258.4|5.10|0.0%|542|3.15|1.00×|1.00×|1.00×|2.96×|3.17×|
|||TREESTACK-16|297.2|5.10|99.1%|138|2.58|1.15×|3.93×|1.22×|3.41×|3.87×|
||8|AR|522.5|1.00|99.2%|140|11.60|0.72×|30.33×|0.71×|1.00×|1.00×|
|||Static-16|727.5|5.08|0.0%|4,255|8.21|1.00×|1.00×|1.00×|1.39×|1.41×|
|||TREESTACK-16|1,339.1|5.10|99.1%|162|4.10|1.84×|26.33×|2.00×|2.56×|2.83×|
||32|AR|1,230.6|1.00|99.1%|326|14.65|1.69×|51.20×|1.52×|1.00×|1.00×|
|||Static-16|726.5|5.08|0.0%|16,706|22.32|1.00×|1.00×|1.00×|0.59×|0.66×|
|||TREESTACK-16|2,121.0|5.12|99.2%|364|8.79|2.92×|45.95×|2.54×|1.72×|1.67×|
|Qwen3.6-35B-A3B OPB (S=48) ∼135K tok (in-cache ctrl.)|1|AR|287.2|1.00|95.8%|111|1.22|0.62×|1.07×|0.63×|1.00×|1.00×|
|||Static-16|466.0|4.23|95.8%|120|0.77|1.00×|1.00×|1.00×|1.62×|1.58×|
|||TREESTACK-16|485.2|4.23|95.8%|119|0.73|1.04×|1.00×|1.05×|1.69×|1.67×|
||8|AR|1,000.1|1.00|95.7%|115|2.51|0.73×|1.21×|0.75×|1.00×|1.00×|
|||Static-16|1,368.9|4.20|95.8%|139|1.87|1.00×|1.00×|1.00×|1.37×|1.34×|
|||TREESTACK-16|1,422.7|4.21|95.8%|137|1.82|1.04×|1.01×|1.03×|1.42×|1.38×|
||32|AR|1,787.8|1.00|95.9%|258|5.52|0.71×|1.05×|0.59×|1.00×|1.00×|
|||Static-16|2,511.4|4.26|95.5%|271|3.23|1.00×|1.00×|1.00×|1.40×|1.71×|
|||TREESTACK-16|2,654.2|4.26|95.5%|270|2.82|1.06×|1.00×|1.15×|1.48×|1.96×|
|Qwen3.6-35B-A3B GovReport (S=64) ∼859K tok|1|AR|287.3|1.00|99.4%|112|3.05|0.62×|2.20×|0.57×|1.00×|1.00×|
|||Static-16|460.3|4.36|1.0%|246|1.75|1.00×|1.00×|1.00×|1.60×|1.74×|
|||TREESTACK-16|508.9|4.36|99.4%|119|1.60|1.11×|2.07×|1.09×|1.77×|1.91×|
||8|AR|1,175.2|1.00|99.4%|118|5.47|0.85×|2.28×|0.81×|1.00×|1.00×|
|||Static-16|1,375.4|4.37|0.4%|269|4.43|1.00×|1.00×|1.00×|1.17×|1.23×|
|||TREESTACK-16|1,751.0|4.37|99.4%|136|3.60|1.27×|1.98×|1.23×|1.49×|1.52×|
||32|AR|2,223.4|1.00|99.4%|275|10.28|1.12×|5.13×|1.14×|1.00×|1.00×|
|||Static-16|1,979.1|4.39|6.8%|1,412|11.68|1.00×|1.00×|1.00×|0.89×|0.88×|
|||TREESTACK-16|3,266.4|4.36|99.4%|297|6.37|1.65×|4.75×|1.83×|1.47×|1.61×|
