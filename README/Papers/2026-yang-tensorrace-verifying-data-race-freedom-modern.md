# TensorRace: Verifying Data-Race Freedom of Modern GPU Kernels

> **Paper metadata**
>
> - **Authors:** Ganxiang Yang, Yi Rong, Wei Qiang, Ronghui Gu
> - **Published:** 2026-12-02
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.03145v1`
> - **Source URL:** https://arxiv.org/abs/2612.03145v1
> - **Edition:** arxiv:2612.03145v1
> - **Ingest source:** `README/Papers/pdfs/2026-yang-tensorrace-verifying-data-race-freedom-modern.pdf`
> - **PDF SHA-256:** `cc7c7b9f85103eeac104b26b4f96bd30a85f08bb95df998e2dd3f1cb6316a98e`
> - **HTML SHA-256:** `3ae3244cf7abe1e7041c3ca2243f5cd83fc56186a13081efed9419ca593292a4`
> - **Evidence Digest:** `1440c19b33609a7ed5cec09a6bf0b1d53b98d78bc94c4ab2758086b0ae8cd496`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [AccelSync: Verifying Synchronization Across Accelerator Kernel Transformations](./2026-an-accelsync-verifying-synchronization-across-accelerator-kernel.md) — cites this paper (arXiv:2612.03145)
- **Papers:** [TensorLean: Formal Verification of Production GPU Kernels](./2026-qiang-tensorlean-formal-verification-production-gpu-kernels.md) — cites this paper (arXiv:2612.03145)
- **Papers:** [Towards an Accurate GPU Data Race Detector](./2026-nayak-towards-accurate-gpu-data-race-detector.md) — cited in references (arXiv:2604.02106)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

GPU kernels are the computational core of modern AI, yet a single data race can silently violate the integrity of training and inference. Formal verification promises data-race freedom, but no existing automated verifier handles asynchronous operations across general kernel inputs. We present TensorRace, the first automated framework to verify data-race freedom of modern GPU kernels. TensorRace builds a happens-before graph of the kernel to capture both synchronous and asynchronous operations as nodes and their orderings as edges. To build the graph soundly and efficiently, TensorRace proposes five well-formedness conditions for kernels. When a kernel satisfies them, TensorRace can soundly order asynchronous operations by comparing their static _occurrence counts_, without directly reasoning about runtime barrier phases and thread interleavings. TensorRace then proves a kernel race-free by checking with SMT solvers that the happens-before graph orders every pair of conflicting memory operations. We also introduce a series of optimizations for SMT solving precision and efficiency. We mechanize soundness proofs in Rocq and evaluate TensorRace on 345 real-world GPU kernels from four libraries, including components of frontier models such as DeepSeek V4 and Kimi Linear, and common machine learning operators. TensorRace verifies each GPU kernel for NVIDIA Hopper and Blackwell architectures. In verification, we find 12 new harmful races, all confirmed by developers and fixed.

## 1 Introduction

GPU kernels serve as the computational core of modern AI. These programs implement a model’s tensor operators, such as matrix multiplication [84] and attention [89, 24], and perform nearly all the computation for training and inference. A data race in GPU kernels occurs when two unsynchronized memory operations access the same address and at least one is a write. It can silently corrupt output tensors and put months of training at risk [59, 41].

Formal verification can prove data-race freedom over all kernel inputs and thread interleavings, but modern GPU kernels are hard to verify. The complexity stems from the _asynchronous operations_ introduced by modern GPU architectures [3, 2]: a kernel can issue an asynchronous data copy that executes as if by another thread, and threads can observe its completion via barriers [70, 84]. Verification thus requires reasoning about the runtime _barrier phases_ at each asynchronous operation [3]. However, existing automated verifiers either support synchronous barriers only [14, 72, 57, 31, 44] or compute concrete phases on fixed inputs [75, 92], leaving modern kernel verification beyond reach.

We introduce TensorRace, the first automated framework to verify data-race freedom for unmodified, modern GPU kernels. First, to capture the behaviors of both synchronous and asynchronous operations, TensorRace constructs a _happens-before graph_ for each kernel. Each graph node is one execution of a memory or barrier operation, and a directed edge indicates that one node always happens-before the other [54]. A data race thus occurs between two memory nodes if they access the same address, at least one is a write, and no path orders them with happens-before edges in either direction. For every pair of memory nodes, TensorRace checks for a race between them with an SMT solver [27, 10]. If all pairs are race-free, the kernel is race-free.

The major challenge of verifying data-race freedom is to _soundly_ derive the happens-before edges: an edge asserts that one node happens-before another in all interleavings. For two same-thread nodes, TensorRace simply derives edges from the thread’s program order. For two cross-thread nodes, the ordering depends on the barrier phase at each node. A phase is a runtime value that varies with the thread interleaving. Directly deciding an edge for cross-thread nodes requires enumerating interleavings, causing _state-explosion_ [88, 22]. To solve it, we propose five _well-formedness conditions_ for GPU kernels. When a kernel satisfies all five, every node carries a static _occurrence count_, which TensorRace uses as a sound estimate for a barrier’s phase at that node. TensorRace thus derives each cross-thread edge by comparing the two nodes’ static occurrence counts, without enumerating interleavings. We prove all edge derivations sound in Rocq [83].

To scale this sound reasoning to production GPU kernels, TensorRace employs a suite of optimizations. First, it automatically infers each occurrence count as a closed form over the loop variables, thereby verifying kernels built on complicated program patterns such as software pipelining [6, 8, 53] and warp specializations [12, 13, 74] without unrolling large or unbounded loops. Second, proving a pair race-free normally requires searching a happens-before path across the whole graph. TensorRace avoids this expensive search for most pairs with an _alias analysis_: two nodes that access disjoint addresses cannot race, so TensorRace proves them race-free without the search, reducing verification time by orders of magnitude. Third, in real-world kernels, data-race freedom can also depend on functional properties over inputs that cannot be inferred from the kernel body alone. TensorRace allows declaring these _functional constraints_ to rule out spurious races, and checks their validity at runtime.

⬇

1 `__global__``void``matmul``(``half``*``A``,``half``*``B``,``half``*``C``)``{`

2 `__shared__``half``A_smem``[2][``bM``][``bK``];`_// double-buffer_

3 `__shared__``half``B_smem``[2][``bK``][``bN``];`_// double-buffer_

4 `mbarrier_init``(``bar_data``[0..1],``1);`

5 `mbarrier_init``(``bar_free``[0..1],``128);`

6 `mbarrier_init``(``bar_unuse``,``128);`

7 `if``(``threadIdx``.``x``>=``128)``{`

8 `if``(``is_elected``(``threadIdx``.``x``))``{`_// producer_

9 `for``(``int``kp``=``0;``kp``<``K``/``bK``;``++``kp``)``{`

10 `bar_free``[``kp``%2].``wait``(1-(``kp``/2)%2);`

11 `bar_data``[``kp``%2].``expect_tx``((``bM``*``bK``+``bK``*``bN``)*2);`

12 `TMA_LOAD``(``A_smem``[``kp``%2],``A``,``...``bar_data``[``kp``%2]);`

13 `TMA_LOAD``(``B_smem``[``kp``%2],``B``,``...``bar_data``[``kp``%2]);`

14 `bar_data``[``kp``%2].``arrive``();`

15 `}}`

16 `}``else``{`_// consumer_

17 `clear``(``B_smem``[0]);`_// TMA_LOAD in flight, race!_

18 `bar_unuse``.``arrive``();``bar_unuse``.``wait``(0);`

19 `for``(``int``kc``=``0;``kc``<``K``/``bK``;``++``kc``)``{`

20 `bar_data``[``kc``%2].``wait``((``kc``/2)%2);`

21 `WGMMA``(``A_smem``[``kc``%2],``B_smem``[``kc``%2],``acc``);`

22 `bar_free``[``kc``%2].``arrive``();`

23 `}}}`

Figure 1: A (simplified) miscompiled kernel from TileLang issue #666 [94] on NVIDIA H100. The red line marks the racing operations. The yellow line marks the root cause.

We evaluate TensorRace on 345 real-world GPU kernels from four open-source libraries: TileLang [90], TileKernels [91], TileOPs [85], and FlashQLA [103]. Among them, the 126 model-specific kernels implement core components of frontier models, such as Manifold Hyper-Connections [93] in DeepSeek V4 [30] and Gated DeltaNet [96] in Kimi Linear [82]. The remaining 219 general-purpose kernels are common operators that every model builds on, such as Matrix Multiplication and FlashAttention [24]. TensorRace checks that all 345 kernels satisfy all five well-formedness conditions and verifies each as is on NVIDIA Hopper [3] and Blackwell [2] GPUs. In verification, TensorRace finds 12 previously unknown harmful races, nine compiler-introduced and three developer-written, all confirmed and fixed.

## 2 Overview

Figure 2: The happens-before relation of Figure 1’s kernel. Nodes are the producer/consumer operations’ executions. The black arrows mark the happens-before orderings. The red dashed line marks the write–write data race.

Figure 3: TensorRace Overview.

We illustrate the TensorRace workflow with a real data race [94] shown in Figure 1: the TileLang GPU kernel compiler [90] miscompiled a General Matrix Multiplication (GEMM) kernel, introducing a data race that can silently corrupt results when running on an NVIDIA H100 GPU.

**A Race from Miscompilation.** Figure 1 shows the miscompiled GPU kernel that multiplies two input matrices `A` and `B`. For performance, the TileLang compiler splits the kernel’s warpgroups into two roles. The if-branch (producer) elects one thread to asynchronously copy tiles of `A/B` from global to shared memory (`A_smem/B_smem`) via `TMA_LOAD`s (lines 12–13) using the NVIDIA Tensor Memory Accelerator (TMA) [3]. The else-branch (consumer) reads the loaded `A_smem/B_smem` and multiplies them via a `WGMMA` instruction (line 21) using the Tensor Core [1]. Here `A_smem` and `B_smem` are each _double-buffered_ as two pipeline slots (lines 2–3): the producer loads the next tile into one slot while the consumer reads the current tile from the other. To synchronize, the producer and consumer communicate by the `arrive` and `wait` primitives of Hopper _mbarriers_ [3], one mbarrier per slot. Each mbarrier is initialized with an _expected arrival count_ (lines 4–6): its `wait` unblocks only after that many `arrive`s. So a `wait` on `bar_data` (line 20) blocks the consumer until the producer issues `arrive` (line 14) and the `TMA_LOAD`s have delivered as many bytes as `expect_tx` declares (line 11). Symmetrically, a `wait` on `bar_free` (line 10) blocks the producer until all 128 consumers `arrive` (line 22), marking the slot reusable.

Figure 2 explains the data race with the kernel’s _happens-before relation_ [54], the order in which operations take effect. The producer’s `TMA_LOAD` (`kp=0`, line 13) and the consumer’s `clear` (line 17) both write `B_smem[0]` and are unordered, causing a write–write race. They are unordered because the mbarrier and program order only guarantee that `TMA_LOAD` and `clear` happens-before `bar_data[0].wait` (`kc=0`, line 20), yet no edge connects the two writes (`TMA_LOAD` and `clear`). This race can silently corrupt the computation result: if the `TMA_LOAD` completes loading bytes first, the `clear` then overwrites the freshly loaded `B` tile with zeros. The root cause is a compilation bug: the TileLang compiler tries to insert a `bar_unuse` barrier (line 18) to synchronize. But `bar_unuse` is only placed inside the consumer, failing to order the producer’s `TMA_LOAD`.

We now show how TensorRace verifies the kernel and detects races. Figure 3 shows the workflow: TensorRace takes the kernel code as input, constructs a happens-before graph, encodes data-race freedom as a set of SMT queries, and solves each with multiple SMT solvers in parallel.

**Happens-Before Relation.**TensorRace constructs a kernel’s happens-before (`HB`) relation as a directed graph (Figure 2). The edges are derived by a set of _happens-before axioms_ (§3), each encoding one GPU hardware ordering guarantee, such as program order within a single thread or a matching `arrive`/`wait` pair on an mbarrier. We prove all axioms sound under five well-formedness conditions; TensorRace checks each statically and rejects any kernel that violates one (§4).

For the Figure 1 example, one axiom matches `arrive`/`wait` pairs on `bar_data[]`, and derives one edge per loop iteration. Since the producer’s `kp` and the consumer’s `kc` each range over `[0,K/bK)` (lines 9, 19), this yields `K/bK` edges in total as below. Writing `op@k` for operation `op` at iteration `k`:

⬇

_(_ Concrete HB edges on bar_data[] _)_

`HB``(``bar_data``[0].``arrive``@``kp``=0,``bar_data``[0].``wait``@``kc``=0)`

`HB``(``bar_data``[1].``arrive``@``kp``=1,``bar_data``[1].``wait``@``kc``=1)`

`HB``(``bar_data``[0].``arrive``@``kp``=2,``bar_data``[0].``wait``@``kc``=2)`

`HB``(``bar_data``[1].``arrive``@``kp``=3,``bar_data``[1].``wait``@``kc``=3)`

`...`

`HB``(``bar_data``[(``K``/``bK``-1)``%``2].``arrive``@``kp``=``K``/``bK``-1,`

`bar_data``[(``K``/``bK``-1)``%``2].``wait``@``kc``=``K``/``bK``-1)`

Figure 2 shows these edges for the first few iterations (`kp<3, kc<2`). The edges above are the _direct_ happens-before edges produced by TensorRace’s axioms; the full happens-before relation is their _transitive closure_: one node happens-before another whenever a directed path connects them in the graph.

**Closed-Form Occurrence Count.** TensorRace derives happens-before edges by each node’s _occurrence counts_: a node’s count $k$ marks it as its thread’s $k$-th node of its kind, e.g., the $k$-th `bar_data[0].wait`. These counts are used to estimate runtime barrier phases, but inferring them poses two challenges. First, they may depend on runtime interleavings. Second, directly computing them by loop unrolling does not scale to large or non-constant loop bounds. TensorRace addresses them by automatically inferring each occurrence count as a closed-form expression of loop variables (§5). We prove the soundness of this static inference for any well-formed kernel; TensorRace then verifies the correctness of each inferred closed form by induction. For the Figure 1 example, `cnt_*a*(b,k)` counts how many times the producer thread has arrived at `bar_data[b]` by iteration `k`. The consumer’s waits are symmetric, so `cnt_*w*` reuses the same closed form:

⬇

_(_ Inferred closed-form occurrence count _)_

`Definition``$\operatorname{cnt}_{a}$``(``b``:``nat``,``k``:``nat``)``:``nat``:=`

`if``(0``$<$``=``b``$<$``2)``then``(``k``+2-``b``)/2``else``0.`

_(_ TensorRace infers $\operatorname{cnt}_{w}$ same as $\operatorname{cnt}_{a}$ by symmetry _)_

`Definition``$\operatorname{cnt}_{w}$``:=``$\operatorname{cnt}_{a}$``.`

**Symbolic Happens-Before Graph.** The previous `HB` list enumerates one edge per iteration. With closed-form counts, TensorRace collapses them into a _symbolic happens-before graph_ whose edges are universally quantified over the loop variables, so a single SMT query per operation pair covers all iterations. In this example, TensorRace yields a symbolic edge for `bar_data`, covering all `K/bK` concrete edges from the previous listing:

⬇

_(_ Symbolic HB edge: one rule for all K/bK concrete edges _)_

`Definition``HB_bar_data``:=``forall``k_a``k_w``,`

`0``$<$``=``k_a``$<$``K``/``bK``/\``0``$<$``=``k_w``$<$``K``/``bK`

`/\``k_a``%``2``=``k_w``%``2`

`/\``$\operatorname{cnt}_{a}$``(``k_a``%2,``k_a``)``$<$``=``$\operatorname{cnt}_{w}$``(``k_w``%2,``k_w``)`

`=>``HB``(``bar_data``[``k_a``%2].``arrive``@``k_a``,`

`bar_data``[``k_w``%2].``wait``@``k_w``).`

Here `k_a` and `k_w` represent the producer’s and consumer’s loop variables (lines 9, 19). The indices `k_a%2` and `k_w%2` select the double-buffer slot. We prove these edges soundly capture the happens-before order.

**Data-Race Freedom as SMT Encoding.** Provided the symbolic happens-before graph, TensorRace checks data-race freedom (DRF) by the standard definition of a data race [15, 4]: two memory operations race when they access the same address, at least one is a write, and the happens-before relation orders them in neither direction:

⬇

`Definition``Race``(``n1``,``n2``)``:=`

`(``is_write``(``n1``)``\/``is_write``(``n2``))`

`/\``same_addr``(``n1``,``n2``)``/\``$\neg$``HB``(``n1``,``n2``)``/\``$\neg$``HB``(``n2``,``n1``).`

For each pair of memory operations, TensorRace encodes `Race` as an SMT query and solves it by running multiple solvers in parallel (§6.1). A satisfying model is a concrete data race counterexample, providing the racing threads, loop iterations, and input parameter values that trigger the race; an unsatisfiable query proves the pair race-free.

For Figure 1, the race nodes are the producer thread’s `TMA_LOAD(B_smem[0])`, denoted as `n1`; and the consumer threads’ `clear(B_smem[0])`, denoted as `n2`. TensorRace’s axioms derive the following happens-before edges, as in Figure 2:

⬇

_(_ n1 = TMA_LOAD(B_smem[0]) @ kp=0 (line 13) _)_

`HB``(``n1``,``bar_data``[0].``wait``@``kc``=0)`

_(_ n2 = clear(B_smem[0]) (line 17) _)_

`HB``(``n2``,``bar_unuse``.``arrive``)`

`HB``(``bar_unuse``.``arrive``,``bar_unuse``.``wait``)`

`HB``(``bar_unuse``.``wait``,``bar_data``[0].``wait``@``kc``=0)`

Both `n1` and `n2` reach `bar_data[0].wait` through the edges above, but no path connects them in either direction: both write `B_smem[0]` and neither happens-before the other, so TensorRace’s solver finds the `Race` query satisfiable, i.e., the two memory accesses yield a data race (the red edge in Figure 2).

**Alias Analysis.** TensorRace constructs one `Race` query per memory operation pair. Solving a query requires an expensive search over the entire happens-before graph. However, we observe that most pairs access disjoint addresses so never race. TensorRace thus checks address disjointness first and skips the search for every pair proved disjoint (§6.2). In real kernels, the alias analysis alone proves most pairs race-free in orders of magnitude less time. Only pairs that have aliased memory addresses require the full query, such as the race in Figure 1.

**Functional Constraints.** The above occurrence count inference and alias analysis allow TensorRace to scale to real-world kernels, but the solver can still report spurious races, i.e., _false positives_. The root cause is that a kernel’s race freedom can depend on a property of its input parameters that is guaranteed by host-side code and cannot be inferred from the kernel body alone. TensorRace lets developers declare such properties as _functional constraints_. It then adds them as assumptions in SMT queries to rule out these spurious race reports and checks them at every kernel launch (§6.3).

**Scope.** TensorRace verifies data-race freedom within a single GPU kernel over shared and global memory. For synchronization, it currently models only intra-block mechanisms. Cross-block synchronizations, such as grid-wide synchronization [70] and cluster-wide barriers [3], are outside the scope.

Table 1: GPU kernel operations modeled by TensorRace.

| **Type**     | **Operation ( `OpType` )**         | **Completed by (Operation)** |
| ------------ | ---------------------------------- | ---------------------------- |
| Synchronous  | `load` , `store`                   | itself                       |
| Atomic       | `atomicAdd/Max/Min/Load/...`       | itself                       |
| Asynchronous | `TMA_LOAD`                         | `mbarrier.wait`              |
|              | `cp.async` , `TMA_STORE` , `WGMMA` | `wait_group`                 |
| Barrier      | `mbarrier.arrive/wait`             | itself                       |
|              | `commit/wait_group`                |                              |
|              | `__syncthreads`                    |                              |

## 3 Building the Happens-Before Graph

TensorRace builds a happens-before graph over the memory and barrier operations in Table 1. A node is one execution of an operation by one thread, encoded as a `Node` record as follows:

⬇

`Record``Node``:=``{`_(_ an operation instance _)_

`op``:``OpType``;`_(_ read | write | arrive | wait | ... _)_

`addr``:``Addr``;`_(_ accessed memory address _)_

`...`_(_ control-flow constraints, etc. _)_

`}.`

Here, each operation type (`OpType`) corresponds to a family of NVIDIA GPU primitives [70, 68], classified in the Type column.A _synchronous_ operation takes effect at _issue_, i.e., when its thread executes it. An _atomic_ operation is an indivisible read-modify-write that also takes effect at issue. The hardware serializes concurrent atomics to the same address so they never race with each other [68]. An _asynchronous_ operation is issued by a thread but executed as if by another [70]. Its memory effect becomes visible only at a separate _completion_ event, observed by any thread’s `mbarrier.wait` or the same thread’s `wait_group` [68]. A _barrier_ operation signals an event (`arrive`, `commit_group`), or blocks its thread until the event happens (`wait`, `wait_group`, `__syncthreads`) [68].

TensorRace derives the graph’s edges from the axioms below:

**Same-Thread Program Order.** We write $n_{1}\prec_{\mathsf{po}}n_{2}$ when one thread issues node $n_{1}$ before issuing node $n_{2}$. A non-asynchronous $\mathit{n}_{1}$ happens-before every same-thread node $\mathit{n}_{2}$ that follows it in program order:

⬇

`Axiom``Program_Order``:``forall``(``n1``n2``:``Node``),`

`(``n1``$<$``po``n2``/\``n1``.``op``$\notin$``Async``)`

`=>``HB``(``n1``,``n2``).`_(_ a happens-before edge: n1 -> n2 _)_

In the Figure 1 example, this axiom matches across nodes and produces the following happens-before edges (`HB`):

⬇

_(_ consumer threads, 0 <= threadIdx.x < 128 _)_

`HB``(``clear``(``B_smem``[0]),``bar_unuse``.``arrive``)`

`HB``(``bar_unuse``.``arrive``,``bar_unuse``.``wait``)`

`HB``(``bar_unuse``.``wait``,``bar_data``[0].``wait``@``kc``=0)`

_(_ producer thread, threadIdx.x >= 128 /\ is_elected _)_

`HB``(``bar_free``[0].``wait``,``bar_data``[0].``arrive``@``kp``=0)`

The axiom excludes asynchronous nodes: they take effect only at their completion. Such cross-thread ordering comes from the barrier and asynchronous axioms below:

**Cross-Thread Barrier Synchronization.** Modern GPU kernels synchronize threads by mbarriers [3]. Each mbarrier `b` counts down from a constant _expected arrival count_ to zero as participating threads call `b.arrive()`. When the countdown reaches zero, `b` completes its current _phase_ and advances to the next, resetting the countdown. Each `b.wait(p)` blocks the calling thread until `b`’s phase _parity_ differs from `p`.

From the hardware semantics above, we know barrier `b`’s phase increases with time, so any `b.arrive` happens-before any `b.wait` when the `b.arrive`’s phase is strictly less than the `b.wait`’s. However, the barrier phase at each node is a runtime value too complicated to reason about precisely: GPU hardware exposes only phase parity, and real-world kernels launch hundreds of concurrent threads that interleave `arrive`s and `wait`s over control-flows (Figures 1–2).

TensorRace addresses this complexity by estimating the phase of each `b` at each `b.arrive` and `b.wait` with an _occurrence count_: each `b.arrive` carries $\operatorname{cnt}_{a}$, the number of times its thread has arrived on `b` through it, and each `b.wait` carries $\operatorname{cnt}_{w}$ likewise. Writing $n^{\prime}\preceq_{\mathsf{po}}n$ when $n^{\prime}$ precedes $n$ in program order or is $n$ itself:

$$
\operatorname{cnt}_{a}(n)=\sum_{n^{\prime}\preceq_{\mathsf{po}}n}\mathbf{1}[n^{\prime}=\mathsf{b.arrive}];\ \ \operatorname{cnt}_{w}(n)=\sum_{n^{\prime}\preceq_{\mathsf{po}}n}\mathbf{1}[n^{\prime}=\mathsf{b.wait}]
$$

TensorRace thus adds a happens-before edge from a thread’s one `b.arrive` to another’s one `b.wait` by comparing their occurrence counts, up to an offset $\delta_{b}$:

⬇

`Axiom``Barrier_Sync``:``forall``(``b``:``Mbarrier``)``(``n1``n2``:``Node``),`

`n1``.``op``=``b``.``arrive``/\``n2``.``op``=``b``.``wait`

`/\``$\operatorname{cnt}_{a}$``(``n1``)``+``$\delta_{b}$``$<$``=``$\operatorname{cnt}_{w}$``(``n2``)`

`=>``HB``(``n1``,``n2``).`

Intuitively, this axiom orders a thread’s $k$-th `arrive` before another thread’s $(k+\delta_{b})$-th `wait`. Here $\delta_{b}\in\{0,1\}$ is the parity argument of the `wait`-thread’s first `b.wait` that captures mbarrier initialization behavior: a barrier’s initial parity is $0$, so a first `b.wait(0)` blocks until `b`’s phase advances ($\delta_{b}=0$), whereas a first `b.wait(1)` passes, incrementing the occurrence count with no phase advance ($\delta_{b}=1$).

In the Figure 1 example, `bar_data`’s first `wait(0)` blocks, captured by $\delta_{b}=0$. TensorRace therefore orders the producer’s $k$-th arrive before the consumer’s $k$-th wait. `bar_free`’s first `wait(1)` passes, captured by $\delta_{b}=1$. Thus TensorRace orders the consumer’s $k$-th arrive before the producer’s $(k+1)$-th wait. Eventually, TensorRace provides all edges between the cross-thread `arrive`/`wait`s, as below:

⬇

_(_ bar_data (delta=0): k-th arrive -> k-th wait _)_

`HB``(``bar_data``[0].``arrive``@``kp``=0,``bar_data``[0].``wait``@``kc``=0)`

`HB``(``bar_data``[1].``arrive``@``kp``=1,``bar_data``[1].``wait``@``kc``=1)`

`...`

_(_ bar_free (delta=1): k-th arrive -> (k+1)-th wait _)_

`HB``(``bar_free``[0].``arrive``@``kc``=0,``bar_free``[0].``wait``@``kp``=2)`

`HB``(``bar_free``[1].``arrive``@``kc``=1,``bar_free``[1].``wait``@``kp``=3)`

`...`

This axiom also captures the behavior of the `__syncthreads` barrier, the special case where every thread `arrive` once and then `wait` once on the same barrier [68].

**Cross-Thread Asynchronous Completion.** Modern GPU kernels use asynchronous operations to overlap data movement with computation. Each asynchronous operation’s memory effect becomes visible only at its _completion_. On NVIDIA GPUs, the completion is tracked by either the _mbarrier-based_ or the _async-group_ mechanism [68].

For the _mbarrier-based_ mechanism, we model the `TMA_LOAD` operation (Table 1). A `TMA_LOAD` uses an mbarrier `b` to track its completion. In each phase, the mbarrier `b` expects a declared number of _transaction bytes_, as $\mathsf{expect\_tx(b)}$, from its `TMA_LOAD`s. It advances its phase only once both bytes and arrivals meet their expected counts. Therefore, a `TMA_LOAD` completes at the barrier phase when its last byte arrives. Since phases complete in order, each `TMA_LOAD` happens-before any `wait` that observes a later phase than its _last-byte phase_.

As with `arrive`/`wait`s, ordering a `TMA_LOAD` and a `wait` reduces to comparing two runtime phases of the mbarrier `b`: the `TMA_LOAD`’s last-byte phase, and the `wait`’s phase. Recall that a `wait`’s phase is estimated by its occurrence count $\operatorname{cnt}_{w}$. TensorRace estimates the `TMA_LOAD`’s last-byte phase similarly, by a *weighted* occurrence count $\operatorname{cnt}_{tma}$. Each `TMA_LOAD` node is weighted by the bytes it transfers, as a fraction of a phase’s expected bytes, and rounded up to its phase index:

$$
\operatorname{cnt}_{tma}(n)=\left\lceil\sum_{n^{\prime}\,\preceq_{\mathsf{po}}\,n}\mathbf{1}[n^{\prime}=\mathsf{TMA\_LOAD(b)}]\cdot\frac{\mathsf{bytes}(n^{\prime})}{\mathsf{expect\_tx(b)}}\right\rceil
$$

Intuitively, $\operatorname{cnt}_{tma}(n)$ is $n$’s own thread’s view of `b`’s phase: which phase its cumulative transferred bytes belong to. This local $\operatorname{cnt}_{tma}(n)$ soundly estimates the true last-byte phase. TensorRace then adds a happens-before edge from a thread’s one `TMA_LOAD` to another’s one `b.wait` by comparing their counts, up to the same offset $\delta_{b}$:

⬇

`Axiom``TMA_LOAD_Complete``:``forall``(``b``:``Mbarrier``)``(``n1``n2``:``Node``),`

`n1``.``op``=``TMA_LOAD``(``b``)``/\``n2``.``op``=``b``.``wait`

`/\``$\operatorname{cnt}_{tma}$``(``n1``)``+``$\delta_{b}$``$<$``=``$\operatorname{cnt}_{w}$``(``n2``)`

`=>``HB``(``n1``,``n2``).`

In the Figure 1 example, each phase of mbarrier `bar_data[i]` expects the bytes from two operations: one `TMA_LOAD(A_smem)` loading `bM*bK*2` bytes and one `TMA_LOAD(B_smem)` loading `bK*bN*2` bytes (lines 11–13). Thus, the producer’s $k$-th `TMA_LOAD(A_smem)` and `TMA_LOAD(B_smem)` deliver the bytes of `bar_data[i]`’s $k$-th phase. The consumer’s $k$-th `wait` blocks until that phase completes, so TensorRace orders both `TMA_LOAD`s before it ($\delta_{b}=0$):

⬇

_(_ bar_data[0]: phase = 0 _)_

`HB``(``TMA_LOAD``(``A_smem``[0])``@``kp``=0,``bar_data``[0].``wait``@``kc``=0)`

`HB``(``TMA_LOAD``(``B_smem``[0])``@``kp``=0,``bar_data``[0].``wait``@``kc``=0)`

_(_ bar_data[0]: phase = 1 _)_

`HB``(``TMA_LOAD``(``A_smem``[0])``@``kp``=2,``bar_data``[0].``wait``@``kc``=2)`

`HB``(``TMA_LOAD``(``B_smem``[0])``@``kp``=2,``bar_data``[0].``wait``@``kc``=2)`

`...`

**Same-Thread Asynchronous Completion.**Besides the mbarrier-based `TMA_LOAD`, we model asynchronous operations that complete with *async-group*s. As in Table 1, they include `cp.async` that copies from global to shared memory; `TMA_STORE` that copies from shared to global memory via the TMA; and `WGMMA` that multiplies matrices by the Tensor Core.

Under the async-group mechanism, a `commit_group` commits the thread’s prior asynchronous operations into a thread-local _async-group_. A `wait_group(N)` blocks the thread until only $N$ or fewer of its most recent groups are pending [68]. Therefore, an asynchronous operation happens-before a same-thread `wait_group(N)` whenever more than $N$ `commit_group`s lie between them. The async-groups are thread-local, so TensorRace adds these edges by counting `commit_group` alone, without estimating any barrier phase.

**Transitivity.** The axioms above provide only happens-before edges. The happens-before relation is their _transitive closure_:

⬇

`Axiom``Transitivity``:``forall``(``n1``n2``n3``:``Node``),`

`HB``(``n1``,``n2``)``/\``HB``(``n2``,``n3``)``=>``HB``(``n1``,``n3``).`

In Figure 1 example, the transitivity composes the consumer’s program-order and `arrive`–`wait` edges into a path `clear` $\to$ `bar_unuse.arrive` $\to$ `bar_unuse.wait` $\to$ `bar_data[0].wait`. Because no path joins the `clear` and the producer’s `TMA_LOAD`, the two stay unordered and TensorRace reports the race.

## 4 Well-Formedness and Soundness

The five well-formedness conditions serve two distinct roles in TensorRace. First, Write-Independence ensures that each thread issues the same sequence of synchronization operations under every thread interleaving, making each node’s occurrence count interleaving-independent and thus statically inferable. Second, the remaining four conditions constrain how these operations advance and observe mbarrier phases, allowing TensorRace to soundly estimate runtime barrier phases with static occurrence counts. The five conditions are:

1. 1.

Write-Independence: The control-flow and synchronization arguments are independent of the kernel’s writes. 2. 2.

Exact-Arrival-Count: Each barrier’s expected arrival count equals the number of threads that can arrive at it. 3. 3.

Parity-Correctness: Each thread’s successive `wait`s on the same barrier carry alternating parity arguments. 4. 4.

Exact-Copy-Bytes: In every phase, each barrier’s expected transaction bytes equal the total bytes issued by its `TMA_LOAD`(s) during that phase. 5. 5.

Exact-Participation: Each barrier receives exactly one arrival from each participating thread in every phase.

**Write-Independence** requires each branch condition, loop bound, and synchronization argument to be independent of the kernel’s writes. The example kernel below violates Write-Independence because the branch depends on `mask` that is written by the kernel’s thread $0$:

⬇

1 `__shared__``int``mask``;`

2 `if``(``threadIdx``.``x``==``0)`

3 `mask``=``1;`_// a kernel write_

4 `if``(``mask``)`_// branch reads that write_

5 `bar``.``arrive``();`

Write-Independence ensures that each thread’s sequence of synchronization operations is the same across all executions, so each operation’s occurrence count is _interleaving-independent_ and therefore can be statically inferred. In contrast, in the counterexample above, whether issuing an `arrive` depends on whether each thread’s read of `mask` sees thread $0$’s write. So its occurrence count $\operatorname{cnt}_{a}$ depends on interleavings and cannot be statically inferred. Write-Independence allows data-dependent control flow, as long as the data is not written during execution. For example, Figure 1’s kernel satisfies the condition while its branches still depend on `threadIdx.x` (lines 7–8) to achieve warp specialization.

In practice, TensorRace checks Write-Independence with a taint analysis [66]: the sources are the kernel’s writes; the sinks are the branch conditions, loop bounds, and synchronization arguments. Write-Independence holds if and only if no tainted value reaches a branch condition, a loop bound, or a synchronization argument.

**Exact-Arrival-Count** requires each barrier’s _expected arrival count_ to equal the number of threads that reach an `arrive` at it. Recall that the expected arrival count is a constant value set at each barrier’s initialization. The example kernel below violates Exact-Arrival-Count because the barrier expects $64$ arrivals, but only $32$ threads participate:

⬇

1 `mbarrier_init``(``b``,64);`_// expect 64 arrivals per-phase_

2 `for``(``int``k``=``0;``k``<``N``;``++``k``)`

3 `if``(``threadIdx``.``x``<``32)`_// 32 threads participate_

4 `b``.``arrive``();`

In practice, TensorRace checks Exact-Arrival-Count by symbolically traversing the kernel program and resolving the thread-related constraints of each `arrive` node.For the counterexample above, the only `b.arrive` node (line 4) has one thread condition `threadIdx.x<32`, over the unsigned `threadIdx.x`. TensorRace resolves it to $32$ threads while barrier `b` expects $64$ arrivals, thereby detecting the violation.

**Parity-Correctness** requires each thread’s successive `wait`s on the same barrier to carry alternating parity arguments. The example kernel below violates Parity-Correctness because thread $0$ `wait`s on `bar` with parity $0$ every iteration.

⬇

1 `for``(``int``k``=``0;``k``<``K``;``++``k``)`

2 `if``(``threadIdx``.``x``==``0)`

3 `bar``.``wait``(0);`_// parity never flips_

Parity-Correctness ensures each thread’s $(k+\delta_{b})$-th `wait` blocks until the barrier reaches at least phase $k$. Thus, TensorRace estimates the barrier phase of each $k$-th `wait` to be at least $\operatorname{cnt}_{w}-\delta_{b}=k-\delta_{b}$ from its per-thread view. In practice, TensorRace symbolically traverses the kernel to check each `wait`’s parity argument equals $(\operatorname{cnt}_{w}+\delta_{b}-1)\%2$: starting from the initial parity $\delta_{b}$ (§3), the argument flips at each successive `wait`.

**Exact-Copy-Bytes** requires that in every phase, each barrier’s expected transaction bytes equal the total bytes issued by its `TMA_LOAD`(s) during that phase. The kernel below violates Exact-Copy-Bytes because the `TMA_LOAD` transfers $32$ KB while the barrier expects only $16$ KB per phase. The barrier `bar`’s expected arrival count is declared by `mbarrier_init` (line 1) and the expected bytes for phase $0$ are declared by `expect_tx` (line 2):

⬇

1 `mbarrier_init``(``bar``,``1);`_// expect 1 arrival per phase_

2 `bar``.``expect_tx``(16384);`_// expect 16 KB per phase_

3 `TMA_LOAD``(``smem``,``gmem``,``32768,``bar``);`_// transfer 32 KB_

4 `bar``.``arrive``();`

5 `bar``.``wait``(0);`_// phase 0 complete_

Exact-Copy-Bytes ensures that a phase completes only after every byte issued during it has arrived. In the kernel above, the barrier `bar` instead completes phase $0$ when the first $16$ KB arrive. It advances to the next phase $1$ while the remaining half of `smem` ($16$ KB) is still in flight.

The definition above is the _semantic form_ of Exact-Copy-Bytes, stated over runtime phases for clarity. In practice, TensorRace checks its _syntactic form_ on GPU kernel code: on each code path, between two consecutive `wait`s, each barrier’s `expect_tx`s and `TMA_LOAD`s have equal byte-argument sums: We prove the syntactic form implies the semantic form. For example, in Figure 1’s producer code (lines 9–14), between two consecutive `bar_free` `wait`s, the `bar_data[kp%2]`’s `expect_tx` declares `(bM*bK+bK*bN)*2` bytes (line 11), and two `TMA_LOAD`s’ byte arguments are exactly `(bM*bK*2)` and `(bK*bN*2)` (lines 12-13). So the kernel satisfies Exact-Copy-Bytes.

**Exact-Participation** requires each barrier to receive exactly one arrival from each participating thread in each phase. The example kernel below violates Exact-Participation because thread $0$ can arrive twice in phase $0$, and the barrier can complete the phase on thread $0$’s two arrivals alone, before thread $1$ arrives at all:

⬇

1 `mbarrier_init``(``bar``,``2);`_// 2 participating threads_

2 `if``(``threadIdx``.``x``==``0)``{`

3 `bar``.``arrive``();`

4 `bar``.``arrive``();`_// arrives twice in phase 0_

5 `}``else``if``(``threadIdx``.``x``==``1)``{`

6 `bar``.``arrive``();`

7 `}`

8 `bar``.``wait``(0);`_// may return before thread 1 arrives_

Exact-Participation and Exact-Arrival-Count together ensure that each thread’s $k$-th arrival is received in the barrier’s $k$-th phase, never in an earlier or a later phase. Thus, TensorRace estimates the barrier phase of each $k$-th `arrive` to be at most $\operatorname{cnt}_{a}-1=k-1$ from its per-thread view. Similarly, Exact-Participation together with Exact-Copy-Bytes ensures TensorRace can use its weighted occurrence count $\operatorname{cnt}_{tma}$ to estimate the last-byte phase.

Similar to Exact-Copy-Bytes, the above definition of Exact-Participation is also the semantic form, stated over runtime phases for clarity. In practice, TensorRace syntactically checks that each mbarrier’s `arrive`s follow one of two patterns on every code path: (1) the `arrive` strictly alternates with same-barrier `wait`s, starting with an `arrive`:

(2) the `arrive` strictly alternates with another-barrier `wait`s (with $\delta_{b_{0}}+\delta_{b_{1}}\leq 1$), starting with `wait`. This case matches barriers `bar_data` and `bar_free` in Figures 1–2 and barrier `b[1]` below:

We also prove this syntactic form implies the semantic form of Exact-Participation (§7.4).

The above five well-formedness conditions accept most synchronization patterns in modern GPU kernels, including the producer–consumer mbarriers of warp specialization, the multi-stage barriers of software pipelining, block-wide `__syncthreads`, and their combinations. In evaluation, all 345 real-world GPU kernels are proved to be well-formed (§7.1). We discuss limitations of well-formedness conditions in §9.

**Soundness.** We prove that every derived happens-before edge is _sound_, i.e., the happens-before axiom holds in all executions of any well-formed kernel. The program-order and transitivity hold by construction. The barrier and asynchronous axioms are proven sound by Theorems 1–2 below.

###### Theorem 1 .

_For a well-formed GPU kernel, every happens-before edge derived by the barrier synchronization axiom (§3) holds in every execution._

###### Theorem 2 .

_For a well-formed GPU kernel, every happens-before edge derived by the two asynchronous completion axioms (§3) holds in every execution._

We mechanized the full proof in Rocq. Appendix A provides proof sketches.

| (Arrive) | $\operatorname{cnt}_{a}[\mathtt{e.arrive()}]=\mathbf{1}[b=e]$                                                                                                   |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| (Seq)    | $\operatorname{cnt}_{a}[P_{1}\mathbin{;}P_{2}]=\operatorname{cnt}_{a}[P_{1}]+\operatorname{cnt}_{a}[P_{2}]$                                                     |
| (Branch) | $\operatorname{cnt}_{a}[\mathtt{if}~c~\mathtt{then}~P_{1}~\mathtt{else}~P_{2}]=\textsc{Ite}(c,\;\operatorname{cnt}_{a}[P_{1}],\;\operatorname{cnt}_{a}[P_{2}])$ |
| (Loop)   | $\operatorname{cnt}_{a}[\mathtt{for}~k<L\mathbin{:}P]=\displaystyle\sum_{k=0}^{L-1}\operatorname{cnt}_{a}[P]$                                                   |

Figure 4: Definition of the arrive count $\operatorname{cnt}_{a}[P]$ of program fragment $P$ on barrier $b$, by structural recursion.

## 5 Closed-Form Count Inference

Building the happens-before graph requires each operation’s occurrence count to estimate barrier phases (§3). However, the challenge is that for an arbitrary kernel, an operation’s occurrence count per se can depend on thread interleaving, creating a circular dependency: the kernel’s control flow (e.g., loop bounds, branch conditions) may depend on shared memory whose contents vary across thread interleavings.

We first prove that the occurrence count of each node in the kernel is _interleaving-independent_ if the kernel satisfies Write-Independence, thereby breaking this circular formal-reasoning dependency. We mechanize it in Rocq.

###### Theorem 3 .

_For a kernel satisfying Write-Independence, every node’s occurrence count is interleaving-independent._

By Theorem 3, occurrence counts do not depend on thread interleaving and are therefore determined by the kernel’s program structure alone [61, 64]. TensorRace then computes them by structural recursion: Figure 4 computes the arrive count $\operatorname{cnt}_{a}[P]$ of a program fragment $P$ on barrier $b$. Each node’s occurrence count $\operatorname{cnt}_{a}(b,k)$ is the sum of $\operatorname{cnt}_{a}[P]$ over all program fragments $P$ the thread has executed up to that node.

As an example, in the producer loop of Figure 1 (line 14), each iteration arrives on `bar_data[kp%2]`. By Rule Arrive, the loop body produces $\mathbf{1}[b=kp\%2]$ arrives per iteration: $1$ when $b$ equals the target slot, and $0$ otherwise. The occurrence count at iteration $kp$ is:

$$
\operatorname{cnt}_{a}(b,kp)=\sum_{i=0}^{kp}\mathbf{1}[b=i\%2]=\lfloor(kp+2-b)/2\rfloor
$$

which is exactly the `cnt_a` declared in §2. The other rules only propagate counts (Seq adds, Branch selects). This generalizes to $S$-stage buffers with slot $k\%S$, covering every kernel in our evaluation. Lastly, TensorRace verifies each inferred occurrence count by encoding its inductive step as an SMT query and solving it. For this count, the base case is $\operatorname{cnt}_{a}(b,0)=\mathbf{1}[b=0\%2]$ and the inductive step is:

$$
\forall b,k{:}\;\operatorname{cnt}_{a}(b,k{+}1)=\operatorname{cnt}_{a}(b,k)+\mathbf{1}[b=(k+1)\%2]
$$

TensorRace infers the count of `wait` and others likewise.

For asynchronous copies, the count $\operatorname{cnt}_{tma}$ is inferred the same way: TensorRace weights each `TMA_LOAD` on barrier $e$ by $\mathbf{1}[b=e]\cdot\mathsf{bytes}/\mathsf{expect\_tx}(b)$, applies the Seq, Branch, and Loop rules unchanged, and takes the ceiling.

⬇

1 _(_ Node: Sec.3; ts: Per-node Timestamp _)\**(_@\label{line:smt:op-b}@_)_

2 `Definition``ts``:``Node``->``nat``.`_(_@\label{line:smt:ts}@_)_

3 `Definition``HB``(``n1``,``n2``)``:=``ts``(``n1``)``$<$``ts``(``n2``).`_(_@\label{line:smt:hb}@_)_

4

5 _(_ Edge: Inferred from Barrier_Sync (Sec.3) _)_

6 `(``assert``(``forall``b``ka``kw``,`_(_@\label{line:smt:axiom-a}@_)_

7 `$\operatorname{cnt}_{a}$``(``b``,``ka``)``+``$\delta_{b}$``$<$``=``$\operatorname{cnt}_{w}$``(``b``,``kw``)`

8 `=>``HB``(``bar_data``[``b``].``arrive``@``ka``,`

9 `bar_data``[``b``].``wait``@``kw``)))`_(_@\label{line:smt:axiom-b}@_)_

10 _(_ ... Program-Order and other axioms ... _)_

11

12 _(_ Race: same address, $>$= 1 write(s), unordered (Sec.2) _)\**(_@\label{line:race:begin}@_)_

13 `Definition``Race``(``n1``,``n2``)``:=`

14 `(``is_write``(``n1``)``\/``is_write``(``n2``))`

15 `/\``same_addr``(``n1``,``n2``)``/\``$\neg$``HB``(``n1``,``n2``)``/\``$\neg$``HB``(``n2``,``n1``).`_(_@\label{line:race:end}@_)_

16

17 `(``assert``(``Race``(``TMA_LOAD``(``B_smem``[0],``...)``@``kp``=0,`_(_@\label{line:smt:race-a}@_)_

18 `clear``(``B_smem``[0]))))`_(_@\label{line:smt:race-b}@_)_

19 `(``check``-``sat``)`_(_ sat => race; unsat => race-free _)\**(_@\label{line:smt:checksat}@_)_

Figure 5: Encoding Figure 1’s race pair as SMT query.

## 6 Verifying Data-Race Freedom with SMT

This section presents the SMT encoding of the happens-before relation and data-race freedom (§6.1), memory alias analysis for reducing SMT solving cost (§6.2), and functional constraints for reducing spurious races in the SMT model (§6.3).

### 6.1 SMT Encoding

Figure 5 shows how TensorRace encodes the GPU kernel’s symbolic happens-before graph and data-race freedom property to SMT queries, using the write–write race example of Figure 1.

First, to encode the happens-before relation, TensorRace assigns each node an integer timestamp $\mathsf{ts}$ (line , Figure 5). Every happens-before edge $n_{1}\rightarrow n_{2}$ in the graph constrains the node timestamps as $\mathsf{ts}(n_{1})<\mathsf{ts}(n_{2})$ (line ). The key benefit of this integer encoding is that `Transitivity` (§3) comes for free: TensorRace only needs to encode the directly-derived happens-before edges (e.g. `Barrier_Sync` in lines –), and integer ordering implicitly captures the transitive closure.

Second, to verify data-race freedom, TensorRace constructs an SMT query for each pair of memory-access nodes in the graph (lines –). Each query encodes all happens-before constraints and the corresponding `Race` condition (lines –, also §2). A satisfiable query yields a concrete race example. If all such queries are unsatisfiable, the kernel is race-free.

**Harmful and Benign Races.** TensorRace follows the standard race definition to encode SMT queries [15, 4]. In practice, a data race may not corrupt the computation result under any interleaving the memory model permits. Such a race is not considered a _harmful race_ but a _benign race_ [51]. A common benign pattern in GPU kernels is the _same-value write race_. For example, in TileKernels’s `per_token_cast` kernel:

⬇

1 `sf``=``AllReduce``<``Max``>(...)`_// same-value across threads_

2 `out_sf``[``threadIdx``.``x``/8]``=``sf`_// same-value write race_

Threads `0` and `1` both write to `out_sf[0]` with the same value, so the result `out_sf` is the same regardless of write order. TensorRace still reports benign races because it targets data-race freedom. We classify the benign races found in evaluation (§7.2).

### 6.2 Memory Alias Analysis

**Motivation.** The performance bottleneck in SMT solving is that the `Race` encoding fuses `same_addr` and `HB` into a single query (lines –, Figure 5). Here `same_addr` is quantifier-free bit-level arithmetic that a bit-vector solver decides in milliseconds [27, 39]. In contrast, deciding `HB`’s satisfiability requires reasoning about hundreds of symbolic happens-before axioms. The solver will instantiate each axiom’s quantifiers, often triggering an _e-matching explosion_ [26] and a slowdown. When the `same_addr` and `HB` are fused together, the solver cannot isolate the cheap `same_addr`. It decides the fused `Race` query as a whole, so SMT solvers will be trapped in solving `HB`. Each query then costs as much as checking `HB`, even when an unsatisfiable `same_addr` alone would prove the pair race-free orders of magnitude faster.

**Solution.** TensorRace first checks `same_addr` alone as a _memory alias analysis_. This check is quantifier-free, so the SMT solver decides it in milliseconds under the quantifier-free bit-vector theory [39]. If solvers prove `same_addr` to be always unsatisfiable, then it indicates that the two memory operations’ addresses will never conflict. Thus, TensorRace soundly verifies the pair race-free and never builds and proves the entire `Race` query. Only same-address memory operation pairs require solving the entire `Race` query.

### 6.3 Functional Constraints

**Motivation.** TensorRace can still report a spurious race when a kernel relies on a constraint over its input parameters that cannot be inferred from source. For example, DeepSeek’s MoE routing kernel `expand_to_fused` [91] gives each thread block one `token` and writes it to a router-chosen expert `slot[i]`:

⬇

1 `i``=``t2p``[``blockIdx``.``x``];`_// injective t2p mapping_

2 `slot``[``i``]``=``token``[``blockIdx``.``x``];`_// spurious race_

Here, the write index `i` for each block is decided by an input tensor mapping `t2p`, which maps each block index `blockIdx.x` to an expert `slot` index `i`, as shown below:

Without any constraint, `t2p` may map two block indices to the same `i`, causing an inter-block write–write race, as in the figure above. In practice, this race never occurs, because the host-side code builds `t2p` to be _injective_, mapping every `blockIdx.x` to a distinct slot index `i`. This injectivity property holds on input `t2p`, thus cannot be inferred from kernel body code alone. TensorRace models each input parameter as an unconstrained symbol; so the solver can pick a colliding `t2p` and report a spurious race that never happens in real execution.

**Solution.** TensorRace allows declaring _functional constraints_ over input parameters at the top of the kernel body by a `T.assert` primitive. The declarations are used for verification and checking only; they do not affect the kernel’s execution behavior. The above injectivity on `t2p` can be declared as:

⬇

`T``.``assert``(``forall``i``j``,``i``!=``j``=>``t2p``[``i``]``!=``t2p``[``j``])`

TensorRace encodes each declaration as an assertion in every SMT query, thus removing spurious races by ruling out the interpretations that make `t2p` non-injective. TensorRace also checks each assertion against the actual inputs at every kernel launch and rejects launching with any violation.

## 7 Evaluation

We answer the following questions: (1) Does TensorRace scale to modern GPU kernels? (§7.1); (2) Can TensorRace discover real races? (§7.2); (3) How does TensorRace compare to other verifiers? (§7.3); (4) How much manual effort does TensorRace require? (§7.4); (5) How critical are the TensorRace optimization techniques, both individually and in combination? (§7.5)

Figure 6: Implementation Overview.

**Prototype Implementation.** Figure 6 provides an overview of the TensorRace implementation. It uses TVM TIR [20] as input and reports race freedom, a data race counterexample, or a rejection when the kernel is not well-formed. First, an offline effort includes the definitions of the GPU kernel syntax, semantics in 0.6K lines of code (LoC), well-formedness conditions in 1.2K LoC, and soundness proofs of Theorems 1–3 in 10.1K LoC. All proofs are mechanized in Rocq. Second, for compilation-time verification, a 0.4K-LoC TIR-to-Rocq translator converts each kernel’s TIR into a Rocq AST. All well-formedness conditions are syntactically checked on the AST by `vm_compute`, Rocq’s term evaluator [42]. Third, a 4.5K-LoC symbolic verifier constructs the happens-before graph and SMT queries. Lastly, a 5.9K-LoC translator of TileLang [90] emits the CUDA kernel from the same TIR.

**Trusted Computing Base.** First, we trust the NVIDIA GPU memory model documented in the PTX specifications [68], and assume our kernel semantics to be consistent with it. Second, we trust the 0.4K-LoC TIR-to-Rocq translator, 4.5K-LoC verifier, and TileLang’s 5.9K-LoC TIR-to-CUDA translator (Figure 6). Third, we trust the results of Rocq [83], Z3 [27] and cvc5 [10]. All functional constraints are checked to be satisfied at runtime, so outside the trusted computing base.

**Experimental Setup.** All experiments were run on a workstation with a 16-core AMD Ryzen 9 9950X CPU and 128 GB of RAM, running Ubuntu 20.04 with Linux kernel 6.18. We compile all kernels to TVM TIR with TileLang v0.1.12. TensorRace solves each SMT query with Z3 4.15.4 and cvc5 1.3.3 in parallel, under a three-minute per-query timeout.

Table 2: Real-World GPU kernels verified by TensorRace.

| **Library**                   | **Model (# kernels)**   | **Abbr.** | **Impl.** **LoC** | **Verif.** **Time** |          | **Verification** **Result** |                   |
| ----------------------------- | ----------------------- | --------- | ----------------- | ------------------- | -------- | --------------------------- | ----------------- |
| TileLang [90] (107 kernels)   | DeepSeek V4 (5) [30]    | LV4       | 0.4K              | 0                   | m25s     | **1**                       | **Harmful Race**  |
| TileLang [90] (107 kernels)   | DeepSeek V3.2 (13) [29] | LV32      | 1.8K              | 1                   | m59s     | 1                           | Benign Race       |
| TileLang [90] (107 kernels)   | DeepSeek NSA (4) [100]  | LNS       | 0.9K              | 3                   | m03s     |                             | DRF               |
| TileLang [90] (107 kernels)   | DeepSeek V3 (5) [28]    | LV3       | 0.9K              | 32                  | m26s     |                             | DRF               |
| TileLang [90] (107 kernels)   | Qwen3.6 (8) [73]        | LQ        | 1.1K              | 2                   | m31s     |                             | DRF               |
| TileLang [90] (107 kernels)   | Kimi Linear (11) [82]   | LKL       | 1.6K              | 2                   | m39s     | **1**                       | **Harmful Race**  |
| TileLang [90] (107 kernels)   | GPT-OSS (6) [5]         | LGO       | 1.4K              | 0                   | m10s     |                             | DRF               |
| TileLang [90] (107 kernels)   | SeerAttention (1) [40]  | LSA       | 0.1K              | 0                   | m00s     |                             | DRF               |
| TileLang [90] (107 kernels)   | MInference (1) [48]     | LMI       | 0.4K              | 5                   | m23s     |                             | DRF               |
| TileLang [90] (107 kernels)   | Mamba-2 1.3B (2) [25]   | LM2       | 0.2K              | 0                   | m01s     |                             | DRF               |
| TileLang [90] (107 kernels)   | BitNet 1.58B (3) [60]   | LBN       | 0.5K              | 0                   | m00s     |                             | DRF               |
| TileLang [90] (107 kernels)   | RetNet (3) [81]         | LRN       | 0.2K              | 0                   | m07s     |                             | DRF               |
| TileLang [90] (107 kernels)   | General-Purpose (45)    | LGP       | 5.2K              | 1                   | m26s     | 3                           | Benign Races      |
| TileOPs [85] (181 kernels)    | DeepSeek V4 (5)         | TV4       | 0.9K              | 0                   | m04s     | **2**                       | **Harmful Races** |
| TileOPs [85] (181 kernels)    | DeepSeek V3.2 (3)       | TV32      | 0.6K              | 0                   | m13s     |                             | DRF               |
| TileOPs [85] (181 kernels)    | DeepSeek NSA (4)        | TNS       | 0.5K              | 4                   | m59s     | **2**                       | **Harmful Races** |
| TileOPs [85] (181 kernels)    | DeepSeek V3 (1)         | TV3       | 0.7K              | 12                  | m28s     |                             | DRF               |
| TileOPs [85] (181 kernels)    | Qwen3.6 (4)             | TQ        | 3.0K              | 0                   | m10s     | **1**                       | **Harmful Race**  |
| TileOPs [85] (181 kernels)    | Mamba-2 1.3B (7)        | TM2       | 1.0K              | 0                   | m00s     |                             | DRF               |
| TileOPs [85] (181 kernels)    | DeltaNet (3) [98]       | TDN       | 0.7K              | 0                   | m06s     |                             | DRF               |
| TileOPs [85] (181 kernels)    | GLA (3) [97]            | TGL       | 0.8K              | 0                   | m01s     |                             | DRF               |
| TileOPs [85] (181 kernels)    | General-Purpose (151)   | TGP       | 13.9K             | 72                  | m43s     | **1**                       | **Harmful Race**  |
| FlashQLA [103] (9 kernels)    | Qwen3.6 (9)             | FQ        | 2.6K              | 15                  | m58s     | **4**                       | **Harmful Races** |
| TileKernels [91] (48 kernels) | DeepSeek V4 (25)        | KV4       | 1.7K              | 0                   | m17s     | 1                           | Benign Race       |
| TileKernels [91] (48 kernels) | General-Purpose (23)    | KGP       | 2.3K              | 0                   | m21s     | 8                           | Benign Races      |
| **Total (345 kernels)**       |                         |           | **43.4K**         | **157**             | **m38s** | **12**                      | **Harmful Races** |

### 7.1 Verifying Real-World GPU Kernels

We use TensorRace to verify 345 real-world GPU kernels from four open-source libraries: 107 from the TileLang’s kernel library [90], 181 from TileOPs [85], 9 from Qwen FlashQLA [103], and 48 from DeepSeek TileKernels [91].

Table 2 lists all 345 GPU kernels by library and model. The 126 model-specific kernels implement core components of production models, such as Manifold Hyper-Connections in DeepSeek V4 [30] and Kimi Delta Attention in Kimi Linear [82]. Table 2 also includes 219 general-purpose kernels that implement common operators every model builds on, such as General Matrix Multiplication, FlashAttention [24], and Mixture-of-Experts (MoE) [76]. The Impl. LoC column provides the lines of code (LoC) in each kernel’s source, 43.4K in total. The Abbr. column provides abbreviations for each kernel, e.g., FQ-3 denotes FlashQLA’s third kernel.

All kernels are written in TileLang and compiled to TVM TIR for TensorRace to verify. We verify each kernel on the NVIDIA Hopper (`sm_90`) [3] and Blackwell (`sm_120`) [2] architectures it targets. This is because race freedom of the kernel compiled for one architecture does not imply race freedom for others. We reuse the official, default kernel configurations in the upstream library, including model tensor shapes, software pipeline stages, etc. TensorRace verifies each of them, with a total of 4,372 configurations in all 345 kernels.

Table 2 reports TensorRace’s per-model verification time and results for the Blackwell architecture. For each kernel, we report the largest verification time across its configurations. All 345 kernels satisfy TensorRace’s five well-formedness conditions, ensuring the verification results are sound. The verification time ranges from under a second for BitNet (LBN) to over an hour for the 151 general-purpose TileOPs kernels (TGP). As noted in Table 2, TensorRace finds 25 previously unknown data races: 12 harmful and 13 benign. The 12 harmful races span nine kernels and stem from five bugs. TensorRace proves the remaining kernels to be data-race-free, denoted as DRF in Table 2. Next, we discuss the races found.

### 7.2 Finding Data Races and Bugs

As in Table 2, TensorRace uncovers 12 harmful races in verification. Nine are _compiler-introduced_: TileLang miscompiled correct kernels. Three are _developer-written_: the race was in the kernel source. The 12 races are from five root causes:

⬇

1 `__global__``void``kkt_solve``(...)``{`

2 `__shared__``float``A_smem``[16][16];`_// A_i: diag block_

3 `int``tx``=``threadIdx``.``x``;`

4 `...`

5 `A_smem``[..]``=``A_fragment``[..];`_// W1:A_smem[0..15]_

6 `if``(``tx``/64``==``0)``{`_// threads 0..63_

7 `for``(``ks``=1;``ks``<16;``++``ks``)``{`

8 `...`

9 `A_smem``[``ks``]``=``A_sum``;`_// W2:A_smem[1..15]_

10 `}`

11 `}``else``{`_// threads 64..127_

12 _// missing barrier before R1/R2_

13 `for``(``ks``=1;``ks``<16;``++``ks``)``{`

14 `row``=``A_smem``[``ks``];`_// R1:A_smem[1..15]_

15 `for``(``kr``=0;``kr``<``ks``;``++``kr``)`

16 `A_sum``-=``A_smem``[``kr``]*``row``[``kr``];`_// R2:A_smem[0..14]_

17 `}}``...`

Figure 7: Compiler-introduced races in FlashQLA library’s `kkt_solve` kernel, found by TensorRace. We reuse Figure 1’s colors to identify the races and root cause. The buffer names, compiler intrinsics, and address arithmetic are simplified.

**Compiler Bug 1: Unsynchronized Warps.** The FlashQLA library’s `kkt_solve` kernel [103] is correct at the source level, yet TileLang v0.1.7’s TileLang-to-TIR compilation introduces four cross-warp races on a shared-memory buffer.

Figure 7 shows the miscompiled kernel and explains how these four data races occurred and their root cause. The kernel implements the first stage of the Gated DeltaNet forward pass. It computes and inverts a matrix $A_{i}$ (`A_smem[]`, line 2) that is stored in shared memory. To invert $A_{i}$, TileLang splits `kkt_solve`’s $128$-thread consumer warpgroup into an if-branch (`tx/64==0`) and an else-branch, only the if-branch writing its rows back to the shared `A_smem` buffer. Thus, the writes (`W1`, `W2`) (lines 5,9) and the else-branch’s reads (`R1`, `R2`) (lines 14,16) access the same `A_smem[1..14]` buffer from different warps. No barrier orders the accesses from the two branches, causing four cross-warp races `{W1,W2}$\times${R1,R2}`.

The four races share one root cause: the TileLang compiler misrecognizes the whole if-else branch (lines 6–17) as straight-line code that every thread runs from top to bottom. In that view, `W2` and `R1,R2` belong to one thread and never conflict, and `W1` is already ordered before `R1,R2` by an inner-loop barrier (line 8); so TileLang inserted no barrier.

**Compiler Bug 2: Untracked Blackwell Write Instruction.** Five kernels across the TileLang and TileOPs libraries are correct at source, yet TileLang v0.1.12’s TileLang-to-TIR compilation introduces a shared-memory race in each.

We show the representative race inside the Kimi Delta Attention kernel `chunk_intra_token_parallel` from the TileLang library. The remaining kernels share the same root cause. The kernel’s TileLang-level source is race-free:

⬇

1 `...``=``Q_i_shared``[..]`_// Read Q_i_shared_

2 `T``.``clear``(``Sum_Aqk_shared``)`_// Write 0 to Sum_Aqk_shared_

It first reads one logical buffer (`Q_i_shared`) from shared memory, then zeroes another (`Sum_Aqk_shared`). The two operations access distinct logical buffers and thus can never race. The race is introduced in translating TileLang source to TVM TIR. The TileLang compiler first observes that the two logical buffers’ lifetimes are disjoint, so it allocates them to the same shared-memory address `buf_dyn_shmem`:

⬇

1 `Q_i_shared``=``buf_dyn_shmem``+0`_// aliased buffer_

2 `Sum_Aqk_shared``=``buf_dyn_shmem``+0`_// same address_

Next, on Blackwell, TileLang compiles the `T.clear` into a synchronous bulk-store intrinsic `ptx_st_bulk_shared`, which zeroes the whole 1024-byte buffer in one instruction. However, the compiler fails to track `ptx_st_bulk_shared` as a write, so it never orders it against the aliased buffer’s reads, causing a cross-thread read–write race in the translated TIR:

⬇

1 `tx``=``threadIdx``.``x`

2 `...``=``Q_i_shared``[``tx``*4``:``tx``*4+4]`_// Read_

3 `if``tx``==``0:`_// lowered T.clear_

4 `ptx_st_bulk_shared``(``Sum_Aqk_shared``,1024,0)`_// Write_

**Developer-Written Bugs.**The remaining three harmful races are from kernels’ source code, all in the TileOPs library: two DeepSeek V4 components and one general-purpose kernel.

First, `EngramGateConvBwdKernel` in TileOPs’ DeepSeek V4 module has an inter-block read-write race on global memory:

⬇

1 `bid``=``blockIdx``.``x`

2 `for``p``in``range``(4):`

3 `d_vnorm``+=``(...)``*``dvhat_buf``[``bid``+3-``p``]`_// Read_

4 `dvhat_buf``[``bid``]``=``...`_// Write_

Here block `bid` reads `dvhat_buf[bid+1]` (line 3, `p=2`), while block `bid+1` writes the same address (line 4). Nothing synchronizes the two blocks, so whenever the write happens first, block `bid` reads the incorrect, overwritten value of `dvhat_buf`.

Second, `MHCPostKernel` in TileOPs’ DeepSeek V4 module has an intra-block write–write race on shared memory:

⬇

1 `for``i``,``j``in``T``.``Parallel``(4,64):`_// 1 thread per (i,j)_

2 `x_out_shared``[``i``*4+``j``]``=``h_post``[``i``]*(...)`_// Write_

Here, the write index (line 2) uses an incorrect stride of 4 instead of the correct row width of 64. So threads `(i=0,j=8)` and `(i=2,j=0)` concurrently write to `x_out_shared[8]`, with different values `h_post[0]` versus `h_post[2]`.

Third, `BatchNormFwdTrainKernel` in TileOPs introduces an intra-block read–write race on global memory:

⬇

1 `bx``=``blockIdx``.``x`

2 `mean``[``bx``]``=``0.9*``mean``[``bx``]+...`_// read-then-write_

All threads within the block read and write `mean[bx]` concurrently (line 2), and the kernel is expected to update `mean[bx]` exactly once. So whenever a thread finishes its write, a later thread will read the updated `mean[bx]`, thereby incorrectly updating `mean[bx]` twice and silently corrupting the result.

**Security Implications of Harmful Races.** The 12 harmful races silently corrupt model training and inference. In training, two DeepSeek V4 backward kernels in TileLang and TileOPs compute incorrect gradients. In inference, six forward kernels of Qwen 3.6, Kimi Linear, and DeepSeek models produce incorrect outputs. Moreover, the race in TileOPs’ `BatchNormFwdTrainKernel` corrupts the running mean during training, and propagates the corrupted value into inference. All bugs are confirmed by developers and fixed upstream.

**Benign Races.** Besides the 12 harmful races, TensorRace reports 13 same-value write races in the TileLang, TileOPs and TileKernels libraries (Table 2). These same-value write races will not corrupt computation results.

Table 3: Harmful race detection on real-world GPU kernels.

| **Library**                  | **Kernel / Issue**              | **TensorRace** | **TileLang** | **FaialAA** | **GPUVerify** | **Weft** |
| ---------------------------- | ------------------------------- | -------------- | ------------ | ----------- | ------------- | -------- |
| _Compiler-introduced races_  |                                 |                |              |             |               |          |
| TileLang                     | `chunk_intra_token_parallel` ^† | $\bullet$      | $\circ$      | –           | –             | –        |
|                              | `mhc_bwd` ^†                    | $\bullet$      | $\circ$      | –           | –             | –        |
|                              | Issue #96 [36]                  | $\bullet$      | $\circ$      | –           | –             | –        |
|                              | Issue #666 [94]                 | $\bullet$      | $\circ$      | –           | –             | –        |
|                              | Issue #1257 [58]                | $\bullet$      | $\circ$      | $\bullet$   | $\bullet$     | –        |
|                              | Issue #1822 [46]                | $\bullet$      | $\circ$      | –           | –             | –        |
| TileOPs                      | `nsa_mean_pooling` ^†           | $\bullet$      | $\circ$      | –           | –             | –        |
|                              | `nsa_cmp` ^†                    | $\bullet$      | $\circ$      | –           | –             | –        |
|                              | `gdn_prefill` ^†                | $\bullet$      | $\circ$      | –           | –             | –        |
| FlashQLA                     | `kkt_solve` ^†                  | $\bullet$      | $\circ$      | –           | –             | –        |
| TVM                          | Issue #10210 [101]              | $\bullet$      | –            | $\bullet$   | $\bullet$     | –        |
|                              | Issue #17439 [55]               | $\bullet$      | –            | $\bullet$   | $\bullet$     | –        |
| _Developer-introduced races_ |                                 |                |              |             |               |          |
| TileOPs                      | `EngramGateConvBwdKernel` ^†    | $\bullet$      | $\circ$      | –           | –             | –        |
|                              | `MHCPostKernel` ^†              | $\bullet$      | $\bullet$    | –           | –             | –        |
|                              | `BatchNormFwdTrainKernel` ^†    | $\bullet$      | $\circ$      | –           | –             | –        |
| OpenMM                       | `computeRange`  [105]           | $\bullet$      | –            | $\bullet$   | $\bullet$     | –        |
|                              | `reduceValue`  [32]             | $\bullet$      | –            | $\bullet$   | $\circ$       | –        |
|                              | `computeBucketPositions`  [33]  | $\bullet$      | –            | $\bullet$   | $\bullet$     | –        |
| Megatron-LM                  | `cuComputeGradInput`  [17]      | $\bullet$      | –            | $\bullet$   | $\circ$^_∗_   | –        |
|                              | `cuApplyLayerNorm`  [16]        | $\bullet$      | –            | $\bullet$   | $\circ$^_∗_   | –        |
| CUDA SDK                     | `reduceMultiPass`  [43]         | $\bullet$      | –            | $\bullet$   | $\bullet$     | –        |

| $\bullet$: Race detected         | `--`:  Unsupported operations or parse failure          |
| -------------------------------- | ------------------------------------------------------- |
| $\circ$: Race missed             | $\circ$^_∗_: Unsound, claims the buggy kernel race-free |
| ^†: New bugs found by TensorRace |                                                         |

### 7.3 Comparison with State-of-the-Art Verifiers

To compare TensorRace with prior race freedom verifiers, we evaluate them on 24 confirmed, real-world harmful races (Table 3), including the 12 newly found by TensorRace (§7.2) and 12 previously reported ones. The bugs span both classical kernels synchronized by single-stage `__syncthreads`, and modern GPU kernels with asynchronous operations.

**Real-World Race Suite.** Table 3 classifies races by root cause. The compiler-introduced races come from the TileLang [90] and TVM [20] compilers; the developer-written races are from TileOPs [85], OpenMM [34], CUDA SDK [43], and Megatron-LM [78]. We verify the compiled kernels directly on their generated TVM TIRs, and port hand-written CUDA kernels to semantics-preserving TVM TIRs.

**Result.**TensorRace detects all 24 harmful races and proves each upstream-fixed kernel race-free. In comparison, none of the four prior verifiers captures all races. The first race checker is TileLang’s `verify_parallel_loop` pass [90]. It checks only source-level races inside `T.Parallel` loop bodies and runs before barrier insertion and other TileLang-to-CUDA passes. So it misses all TileLang-introduced races. Among the three TileLang-source, developer-introduced races, it captures only the `MHCPostKernel`’s race. FaialAA [57] and GPUVerify [14] take each kernel’s CUDA source as input. They model single-stage `__syncthreads` and atomics but no asynchronous operations, so both fail on every kernel that uses mbarriers or asynchronous copies. GPUVerify is moreover _unsound_, claiming the 2 Megatron-LM harmful races to be race-free. Lastly, Weft [75] takes each kernel’s PTX as input. It models Kepler-era named barriers [69], but lacks support for modern PTX instructions these kernels require.

The root difference between TensorRace and these verifiers is that TensorRace orders asynchronous operations by estimating their runtime barrier phases (§3–5). In contrast, these verifiers either model synchronous barriers only [57, 14], whose phases are determined by the program structure alone; or compute the concrete phases of every node [75], failing to scale to real-world GPU kernels with large or non-constant loop bounds.

### 7.4 Manual Verification Efforts

TensorRace’s manual effort consists of a one-time, offline effort to mechanize soundness proofs in Rocq, and an optional, per-kernel effort to declare functional constraints in source.

**Soundness Proofs** are mechanized in Rocq [83] with 11.9K lines of code. Table 4 breaks the proof into four parts.

Table 4: Line-of-code breakdown of soundness proofs.

| **Type**   | **Component**                                   | **Rocq LoC** |
| ---------- | ----------------------------------------------- | ------------ |
| Definition | GPU kernel syntax and semantics                 | 0.6K         |
|            | Well-formedness conditions (§4)                 | 1.2K         |
| Proof      | Syntactic-to-semantic condition refinement      | 7.8K         |
|            | Soundness of TensorRace’s axioms (Theorems 1–3) | 2.3K         |
| **Total**  |                                                 | **11.9K**    |

Table 5: Line-of-code breakdown of functional constraints.

| **Type**     | **Constraint Form**                         | **#Kernels** | **Total LoC** |
| ------------ | ------------------------------------------- | ------------ | ------------- |
| Injectivity  | `$\forall$``t1``!=t2, map(t1) != map(t2)`   | 11           | 145           |
| Consistency  | `$\forall$``p``,t, pad(p) => (p != row(t))` | 2            | 7             |
| Monotonicity | `$\forall$``i``, seqlen[i] < seqlen[i+1]`   | 3            | 43            |
| **Total**    |                                             | **16**       | **195**       |

First, we define the GPU kernel syntax and semantics, covering the operations in Table 1. The semantics define how a kernel executes: each thread runs its operations in program order, threads are interleaved in arbitrary order, and each asynchronous copy completes at any time after its issue. They model asynchronous operations following the NVIDIA PTX specification [68]. Second, we define each well-formedness condition in two forms: a syntactic form over the kernel’s _program structure_, and a semantic form over its _executions_. The syntactic form is used by the well-formedness checker (Figure 6), and the semantic form is used in the soundness proofs. Third, we prove that every syntactically well-formed kernel is always semantically well-formed. This syntactic-to-semantic refinement takes most of the proof. Lastly, we prove that Theorems 1–3 hold for all semantically well-formed kernels (§4). Therefore, once TensorRace accepts a kernel (i.e., the kernel is syntactically well-formed), every happens-before edge derived from its axioms holds in every execution.

Figure 8: End-to-end verification time of kernels targeting NVIDIA Blackwell, normalized to all-optimizations baseline ($=1.0$).

**Functional constraints** fall into three recurring forms (Table 5). First, **Injectivity** was discussed in §6.3 and requires an input tensor to map distinct indices to distinct values; it occurs in 11 attention, MoE routing, and KV-cache kernels.

Second, **Consistency** requires two input tensors to describe the same mapping. For example, the same kernel in §6.3 writes `slot` in two ways. Each block `bx` writes zero to its self-indexed `slot[bx]` (lines 2–3), and writes its own `token[bx]` to `slot[i]`, the slot mapped by `t2p` (lines 4–5):

⬇

1 `bx``=``blockIdx``.``x``;``i``=``t2p``[``bx``];`

2 `if``(``expert``[``bx``]``<``0)`_// slot[bx] not owned by expert_

3 `slot``[``bx``]``=``0;`_// W1_

4 `if``(``t2p``[``bx``]``>=``0)`

5 `slot``[``i``]``=``token``[``bx``];`_// W2_

An inter-block write–write race can happen when block `2` has `expert[2]<0` and clears `slot[2]` (lines 2–3); and another block `3` is mapped to the same slot by `i=t2p[3]=2`, thus also writes `slot[2]` (line 5). Such `t2p` and `expert` are shown below:

In practice, the race never happens because the host-side code marks `slot[2]` as not owned (`expert[2]<0`) only when `t2p` maps no block to it. In TensorRace, declaring this consistency between `expert` and `t2p` removes the spurious race:

⬇

`T``.``assert``(``forall``bx``bx``’,``expert``[``bx``]``$<$``0``=>``(``t2p``[``bx``’]``!=``bx``))`

Third, **Monotonicity** requires a strictly increasing tensor:

⬇

`T``.``assert``(``forall``i``,``seqlen``[``i``]``$<$``seqlen``[``i``+1])`

In practice, developers define each functional constraint based on knowledge from the race report and host-side source code. When TensorRace reports a race, it provides the concrete input values that trigger the race. Developers then review the host-side code to understand whether such input values can ever be produced at launch time, and declare correct constraints. An incorrect declaration will be rejected at kernel launch and thus cannot violate the soundness. We defined all constraints for the 16 kernels in a few days.

### 7.5 Verification Performance

Table 2 reports the end-to-end data-race freedom verification time with all optimizations enabled, including closed-form count inference (§5), and alias analysis (§6.2). The total time is within three hours across the 345 GPU kernels.

Figure 8 quantifies the contribution of optimizations by disabling them individually and in combination, under the same kernel configurations as Table 2. Each bar reports one kernel group’s total time, normalized to its time with all optimizations enabled, and the x-axis labels each group by its abbreviation. The factor over each group is the speedup of all optimizations over none. Disabling closed-form count inference forces TensorRace to verify kernels with all synchronizing loops unrolled, leaving 78 unverifiable kernels with symbolic or large bounds; their proofs cannot terminate within a one-day timeout. We exclude them from every bar and mark their per-group number in red. Five groups (LV3, LGO, LMI, LM2, TV3) have no kernel remaining so they are omitted in Figure 8.

Overall, enabling all optimizations achieves a total $20\times$ speedup. First, closed-form count inference enables verification over the 78 kernels above and speeds up $5.1\times$ on the remaining 267. Second, alias analysis speeds up $1.6\times$ over all 345 kernels, reducing 87 minutes and 78% of full race queries (23,794 total). It performs best on software-pipelined kernels, whose happens-before order is expensive to reason about, up to seconds per pair. It adds seconds to the total cost when happens-before reasoning is cheap to solve in milliseconds, as reported at TV32, TNS, and KGP groups (Figure 8).

## 8 Related Work

**Static GPU Race Verification.**GPUVerify [14] verifies CUDA and OpenCL kernels in Hoare Logic with Boogie [11]. PUG [56] encodes CUDA kernels into SMT, but unsoundly misses cross-iteration races [23], while ESBMC-GPU [72] applies context-bounded model checking. FaialAA [57] checks race freedom via behavioral memory-access protocols to eliminate false positives. Volta [31] checks ML kernel equivalence and race freedom by symbolic evaluation, and M2K [44] extracts host-side shape constraints to symbolically execute CUDA kernels. All six model synchronous barriers only. Weft [75] verifies kernels with Kepler-era _named barriers_, and SentryWard [92] checks warp-specialized PTX kernels, but both unroll loops to compute concrete barrier phases on fixed inputs. TxVerify [62] proves compiled PTX kernels interactively in Lean with manual per-kernel proofs and hardware axioms [63]. In contrast, TensorRace automatically verifies modern GPU kernels across general inputs by estimating barrier phases with static occurrence counts.

Another line prevents races by defining domain-specific languages (DSLs). Accelerate [18], Futhark [45], and Lift [80] use functional data-parallel languages to reject conflicting memory accesses, while Descend [52] and Exo-GPU [9] enforce safe memory and Tensor Core scheduling via ownership and effect types. Cypress [95] and tile-level DSLs such as TileLang [90] and cuTile [35] delegate synchronization to the DSL compiler, which can cause races per se. In contrast, TensorRace verifies compiled TVM TIR, capturing races caused by both compilers and developers.

**Dynamic GPU Race Detection.** Another line of work detects kernel races by monitoring execution. NVIDIA Compute Sanitizer [67] is the de facto standard. Research tools such as CURD [71], ScoRD [50], iGUARD [49], HiRace [47], SuperCollider [79], and CuFuzz [106] cover more memory spaces and synchronization scopes. These detectors can find real races but cannot prove data-race freedom: a race is reported only when the tested input and interleaving trigger it. In contrast, TensorRace soundly verifies data-race freedom over all legitimate kernel inputs and thread interleavings (§4).

**Ordering by Counting.** Vector clocks decide happens-before by comparing per-thread event counts [37, 38]. The Bulk Synchronous Parallel model orders computation by superstep number [87]. X10 clocks [19] and phasers [77] order each signal before the waits of later phases. All the counts above are runtime state. Static analyses of barrier programs count at compile time [7, 104], but target synchronous barriers only. In contrast, TensorRace is the first to order modern GPU kernels’ asynchronous operations by static occurrence counts (§4).

## 9 Limitations and Future Work

**Limitations.** TensorRace only accepts and verifies well-formed kernels under Table 1’s operations. For operations, Table 1 does not include cross-block synchronizations [70, 3] (§2). So _deterministic backward kernels_ [74, 102] and _mega-kernels_ [21] that rely on cross-block orderings are out of TensorRace’s scope. For well-formedness conditions, they can be violated when the kernel’s control-flow depends on runtime values. So _persistent kernels_ using software- [74, 99] or hardware-based [2] dynamic schedulers are out of TensorRace’s scope. TensorRace is sound but not complete. It can report spurious races because of missing functional constraints or SMT solver timeouts.

**Future Work.** TensorRace’s applicability can be broadened by porting it to other kernel languages [84, 86, 35]. Manual efforts can be reduced by inferring functional constraints from host code [65, 44]. Extending TensorRace to verify functional correctness and other properties is future work.

## References

[1] NVIDIA A100 Tensor Core GPU Architecture. `https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf`.
[2] NVIDIA Blackwell Architecture Technical Overview. `https://resources.nvidia.com/en-us-blackwell-architecture`.
[3] NVIDIA H100 Tensor Core GPU Architecture. `https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c`.
[4] Sarita V. Adve and Mark D. Hill. Weak ordering—a new definition. In _Proceedings of the 17th Annual International Symposium on Computer Architecture_, ISCA ’90, page 2–14, New York, NY, USA, 1990. Association for Computing Machinery.
[5] Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K Arora, Yu Bai, Bowen Baker, Haiming Bao, et al. gpt-oss-120b & gpt-oss-20b model card. _arXiv preprint arXiv:2508.10925_, 2025.
[6] Alfred V. Aho, Monica S. Lam, Ravi Sethi, and Jeffrey D. Ullman. _Compilers: Principles, Techniques, and Tools (2nd Edition)_. Addison-Wesley Longman Publishing Co., Inc., USA, 2006.
[7] Alexander Aiken and David Gay. Barrier inference. In _Proceedings of the 25th ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages_, POPL ’98, page 342–354, New York, NY, USA, 1998. Association for Computing Machinery.
[8] Alexander Aiken and Alexandru Nicolau. Optimal loop parallelization. _ACM SIGPLAN Notices_, 23(7):308–317, 1988.
[9] David Zhao Akeley, Yuka Ikarashi, and Jonathan Ragan-Kelley. Exo-GPU: Safe, Imperative, User-schedulable Programming for Tensor Cores. arXiv preprint arXiv:2609.16389, 2026.
[10] Haniel Barbosa, Clark W. Barrett, Martin Brain, Gereon Kremer, Hanna Lachnitt, Makai Mann, Abdalrhman Mohamed, Mudathir Mohamed, Aina Niemetz, Andres Nötzli, Alex Ozdemir, Mathias Preiner, Andrew Reynolds, Ying Sheng, Cesare Tinelli, and Yoni Zohar. cvc5: A versatile and industrial-strength SMT solver. In Dana Fisman and Grigore Rosu, editors, _Tools and Algorithms for the Construction and Analysis of Systems - 28th International Conference, TACAS 2022, Held as Part of the European Joint Conferences on Theory and Practice of Software, ETAPS 2022, Munich, Germany, April 2-7, 2022, Proceedings, Part I_, volume 13243 of _Lecture Notes in Computer Science_, pages 415–442. Springer, 2022.
[11] Mike Barnett, Bor-Yuh Evan Chang, Robert DeLine, Bart Jacobs, and K Rustan M Leino. Boogie: A modular reusable verifier for object-oriented programs. In _International Symposium on Formal Methods for Components and Objects_, pages 364–387. Springer, 2005.
[12] Michael Bauer, Henry Cook, and Brucek Khailany. Cudadma: optimizing gpu memory bandwidth via warp specialization. In _Proceedings of 2011 international conference for high performance computing, networking, storage and analysis_, pages 1–11, 2011.
[13] Michael Bauer, Sean Treichler, and Alex Aiken. Singe: Leveraging warp specialization for high performance on gpus. In _Proceedings of the 19th ACM SIGPLAN symposium on Principles and practice of parallel programming_, pages 119–130, 2014.
[14] Adam Betts, Nathan Chong, Alastair Donaldson, Shaz Qadeer, and Paul Thomson. Gpuverify: a verifier for gpu kernels. _SIGPLAN Not._, 47(10):113–132, October 2012.
[15] Hans-J Boehm and Sarita V Adve. Foundations of the c++ concurrency memory model. _ACM SIGPLAN Notices_, 43(6):68–78, 2008.
[16] Jared Casper. Merge branch ’eddiey-main-patch-12774’ into ’main’. Megatron-LM commit 1ec6b0e9, `https://github.com/NVIDIA/Megatron-LM/commit/1ec6b0e941b4e324602d3fd6a955f28cd334a383`, 2021.
[17] Jared Casper. Merge branch ’eddiey-main-patch-57472’ into ’main’. Megatron-LM commit 5478d67e, `https://github.com/NVIDIA/Megatron-LM/commit/5478d67ef2048481e651a05053487fba029c3210`, 2021.
[18] Manuel M.T. Chakravarty, Gabriele Keller, Sean Lee, Trevor L. McDonell, and Vinod Grover. Accelerating haskell array codes with multicore gpus. In _Proceedings of the Sixth Workshop on Declarative Aspects of Multicore Programming_, DAMP ’11, page 3–14, New York, NY, USA, 2011. Association for Computing Machinery.
[19] Philippe Charles, Christian Grothoff, Vijay Saraswat, Christopher Donawa, Allan Kielstra, Kemal Ebcioglu, Christoph von Praun, and Vivek Sarkar. X10: an object-oriented approach to non-uniform cluster computing. In _Proceedings of the 20th Annual ACM SIGPLAN Conference on Object-Oriented Programming, Systems, Languages, and Applications_, OOPSLA ’05, page 519–538, New York, NY, USA, 2005. Association for Computing Machinery.
[20] Tianqi Chen, Thierry Moreau, Ziheng Jiang, Lianmin Zheng, Eddie Yan, Meghan Cowan, Haichen Shen, Leyuan Wang, Yuwei Hu, Luis Ceze, Carlos Guestrin, and Arvind Krishnamurthy. Tvm: an automated end-to-end optimizing compiler for deep learning. In _Proceedings of the 13th USENIX Conference on Operating Systems Design and Implementation_, OSDI’18, page 579–594, USA, 2018. USENIX Association.
[21] Xinhao Cheng, Zhihao Zhang, Yu Zhou, Jianan Ji, Jinchen Jiang, Zepeng Zhao, Ziruo Xiao, Zihao Ye, Yingyi Huang, Ruihang Lai, Hongyi Jin, Bohan Hou, Mengdi Wu, Yixin Dong, Anthony Yip, Zihao Ye, Songting Wang, Wenqin Yang, Xupeng Miao, Tianqi Chen, and Zhihao Jia. MPK: A compiler and runtime for Mega-Kernelizing tensor programs. In _20th USENIX Symposium on Operating Systems Design and Implementation (OSDI 26)_, pages 1909–1926, Seattle, WA, July 2026. USENIX Association.
[22] Edmund M Clarke, William Klieber, Miloš Nováček, and Paolo Zuliani. Model checking and the state explosion problem. In _LASER Summer School on Software Engineering_, pages 1–30. Springer, 2011.
[23] Tiago Cogumbreiro, Julien Lange, Dennis Liew Zhen Rong, and Hannah Zicarelli. Checking data-race freedom of gpu kernels, compositionally. In _International Conference on Computer Aided Verification_, pages 403–426. Springer, 2021.
[24] Tri Dao, Daniel Y Fu, Stefano Ermon, Atri Rudra, and Christopher Re. Flashattention: Fast and memory-efficient exact attention with IO-awareness. In Alice H. Oh, Alekh Agarwal, Danielle Belgrave, and Kyunghyun Cho, editors, _Advances in Neural Information Processing Systems_, 2022.
[25] Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _International Conference on Machine Learning (ICML)_, 2024.
[26] Leonardo De Moura and Nikolaj Bjørner. Efficient e-matching for smt solvers. In _International Conference on Automated Deduction_, pages 183–198. Springer, 2007.
[27] Leonardo de Moura and Nikolaj Bjørner. Z3: An efficient smt solver. In C. R. Ramakrishnan and Jakob Rehof, editors, _Tools and Algorithms for the Construction and Analysis of Systems_, pages 337–340, Berlin, Heidelberg, 2008. Springer Berlin Heidelberg.
[28] DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Haowei Zhang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Li, Hui Qu, J. L. Cai, Jian Liang, Jianzhong Guo, Jiaqi Ni, Jiashi Li, Jiawei Wang, Jin Chen, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Xu, Leyi Xia, Liang Zhao, Litong Wang, Liyue Zhang, Meng Li, Miaojun Wang, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingming Li, Ning Tian, Panpan Huang, Peiyi Wang, Peng Zhang, Qiancheng Wang, Qihao Zhu, Qinyu Chen, Qiushi Du, R. J. Chen, R. L. Jin, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runxin Xu, Ruoyu Zhang, Ruyi Chen, S. S. Li, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaoqing Wu, Shengfeng Ye, Shengfeng Ye, Shirong Ma, Shiyu Wang, Shuang Zhou, Shuiping Yu, Shunfeng Zhou, Shuting Pan, T. Wang, Tao Yun, Tian Pei, Tianyu Sun, W. L. Xiao, Wangding Zeng, Wanjia Zhao, Wei An, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, X. Q. Li, Xiangyue Jin, Xianzu Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaojin Shen, Xiaokang Chen, Xiaokang Zhang, Xiaosha Chen, Xiaotao Nie, Xiaowen Sun, Xiaoxiang Wang, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xinnan Song, Xinxia Shan, Xinyi Zhou, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, Y. K. Li, Y. Q. Wang, Y. X. Wei, Y. X. Zhu, Yang Zhang, Yanhong Xu, Yanhong Xu, Yanping Huang, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Li, Yaohui Wang, Yi Yu, Yi Zheng, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Ying Tang, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yu Wu, Yuan Ou, Yuchen Zhu, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yukun Zha, Yunfan Xiong, Yunxian Ma, Yuting Yan, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhen Huang, Zhen Zhang, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhipeng Xu, Zhiyu Wu, Zhongyu Zhang, Zhuoshu Li, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Ziyi Gao, and Zizheng Pan. Deepseek-v3 technical report, 2025.
[29] DeepSeek-AI, Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenhao Xu, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Erhang Li, Fangqi Zhou, Fangyun Lin, Fucong Dai, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Hanwei Xu, Hao Li, Haofen Liang, Haoran Wei, Haowei Zhang, Haowen Luo, Haozhe Ji, Honghui Ding, Hongxuan Tang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, Jialiang Huang, Jiashi Li, Jiaxin Xu, Jiewen Hu, Jingchang Chen, Jingting Xiang, Jingyang Yuan, Jingyuan Cheng, Jinhua Zhu, Jun Ran, Junguang Jiang, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kaige Gao, Kang Guan, Kexin Huang, Kexing Zhou, Kezhao Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Wang, Liang Zhao, Liangsheng Yin, Lihua Guo, Lingxiao Luo, Linwang Ma, Litong Wang, Liyue Zhang, M. S. Di, M. Y Xu, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingxu Zhou, Panpan Huang, Peixin Cong, Peiyi Wang, Qiancheng Wang, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Ruiling Xu, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runqiu Yin, Runxin Xu, Ruomeng Shen, Ruoyu Zhang, S. H. Liu, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoyuan Chen, Shengding Hu, Shengyu Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, Songyang Zhou, Tao Ni, Tao Yun, Tian Pei, Tian Ye, Tianyuan Yue, Wangding Zeng, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjun Gao, Wentao Zhang, Xi Gao, Xiangwen Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xingyou Li, Xinyu Yang, Xinyuan Li, Xu Chen, Xuecheng Su, Xuehai Pan, Xuheng Lin, Xuwei Fu, Y. Q. Wang, Yang Zhang, Yanhong Xu, Yanru Ma, Yao Li, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Qian, Yi Yu, Yichao Zhang, Yifan Ding, Yifan Shi, Yiliang Xiong, Ying He, Ying Zhou, Yinmin Zhong, Yishi Piao, Yisong Wang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyuan Liu, Yonglun Yang, Yongqiang Guo, Yongtong Wu, Yu Wu, Yuan Cheng, Yuan Ou, Yuanfan Xu, Yuduan Wang, Yue Gong, Yuhan Wu, Yuheng Zou, Yukun Li, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehua Zhao, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhixian Huang, Zhiyu Wu, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihui Gu, Zijia Zhu, Zilin Li, Zipeng Zhang, Ziwei Xie, Ziyi Gao, Zizheng Pan, Zongqing Yao, Bei Feng, Hui Li, J. L. Cai, Jiaqi Ni, Lei Xu, Meng Li, Ning Tian, R. J. Chen, R. L. Jin, S. S. Li, Shuang Zhou, Tianyu Sun, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xinnan Song, Xinyi Zhou, Y. X. Zhu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, Dongjie Ji, Jian Liang, Jianzhong Guo, Jin Chen, Leyi Xia, Miaojun Wang, Mingming Li, Peng Zhang, Ruyi Chen, Shangmian Sun, Shaoqing Wu, Shengfeng Ye, T. Wang, W. L. Xiao, Wei An, Xianzu Wang, Xiaowen Sun, Xiaoxiang Wang, Ying Tang, Yukun Zha, Zekai Zhang, Zhe Ju, Zhen Zhang, and Zihua Qu. Deepseek-v3.2: Pushing the frontier of open large language models, 2025.
[30] DeepSeek-AI, Anyi Xu, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, Chenchen Ling, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chengyu Hou, Chenhao Xu, Chenze Shao, Chong Ruan, Conner Sun, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Donghao Li, Dongjie Ji, Erhang Li, Fang Wei, Fangyun Lin, Fangzhou Yuan, Feiyu Xia, Fucong Dai, Guangbo Hao, Guanting Chen, Guoai Cao, Guolai Meng, Guowei Li, Han Yu, Han Zhang, Hanwei Xu, Hao Li, Haofen Liang, Haoling Zhang, Haoming Luo, Haoran Wei, Haotian Yuan, Haowei Zhang, Haowen Luo, Haoyu Chen, Haozhe Ji, Hengqing Zhang, Honghui Ding, Hongxuan Tang, Huanqi Cao, Huazuo Gao, Hui Qu, Hui Zeng, J Yang, JQ Zhu, Jia Luo, Jia Song, Jia Yu, Jialiang Huang, Jialu Cai, Jian Liang, Jiangting Zhou, Jiasheng Ye, Jiashi Li, Jiaxin Xu, Jiewen Hu, Jieyu Yang, Jin Chen, Jin Yan, Jingchang Chen, Jingli Zhou, Jingting Xiang, Jingyang Yuan, Jingyuan Cheng, Jingzi Zhou, Jinhua Zhu, Jiping Yu, Joseph Sun, Jun Ran, Junguang Jiang, Junjie Qiu, Junlong Li, Junmin Zheng, Junxiao Song, Kai Dong, Kaige Gao, Kang Guan, Kexing Zhou, Kezhao Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Wang, Leyi Xia, Li Zhang, Liang Zhao, Lihua Guo, Lingxiao Luo, Linwang Ma, Linyan Zhu, Litong Wang, Liyu Cai, Liyue Zhang, Longhao Chen, MS Di, MY Xu, Max Mei, Miaojun Wang, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingming Li, Mingxu Zhou, Minmin Han, Ning Wang, Panpan Huang, Panpan Wang, Peixin Cong, Peiyi Wang, Peng Zhang, Qiancheng Wang, Qihao Zhu, Qingyang Li, Qinyu Chen, Qiushi Du, Qiwei Jiang, Rui Tian, Ruifan Xu, Ruijie Lu, Ruiling Xu, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runqian Chen, Runqiu Yin, Runxin Xu, Ruomeng Shen, Ruoyu Zhang, Ruyi Chen, SH Liu, Shanghao Lu, Shangmian Sun, Shangyan Zhou, Shanhuang Chen, Shaofei Cai, Shaoheng Nie, Shaoqing Wu, Shaoyuan Chen, Shengding Hu, Shengyu Liu, Shiqiang Hu, Shirong Ma, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, Shuying Yu, Songyang Zhou, Tao Ni, Tao Yun, Tian Jin, Tian Pei, Tian Ye, Tianle Lin, Tianran Ji, Tianyi Cui, Tianyuan Yue, Tingting Yu, Tun Wang, W Zhang, WL Xiao, Wangding Zeng, Wei An, Weilin Zhao, Wen Liu, Wenfeng Liang, Wenjie Pang, Wenjing Luo, Wenjing Yao, Wenjun Gao, Wenkai Yang, Wenlve Huang, Wenqing Hou, Wentao Zhang, Wenting Ma, Xi Gao, Xiang He, Xiangwen Wang, Xianzu Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaokang Zhang, Xiaotao Nie, Xiaowen Sun, Xiaoxiang Wang, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingchen Liu, Xingkai Yu, Xingyou Li, Xinyu Yang, Xinyu Zhang, Xu Chen, Xuanyu Wang, Xuecheng Su, Xueyin Chen, Xuheng Lin, Xuwei Fu, YC Yan, YQ Wang, YW Ma, Yanfeng Luo, Yang Zhang, Yanhong Xu, Yanru Ma, Yanwen Huang, Yao Li, Yao Li, Yao Xu, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Qian, Yi Shao, Yi Yu, Yichao Zhang, Yifan Ding, Yifan Shi, Yijia Wu, Yiliang Xiong, Yiling Ma, Ying He, Ying Tang, Ying Zhou, Yingjia Luo, Yinmin Zhong, Yishi Piao, Yisong Wang, Yixiang Zhang, Yixiao Chen, Yixuan Tan, Yixuan Wei, Yiyang Ma, Yiyuan Liu, Yonglun Yang, Yongqiang Guo, Yongtong Wu, Yu Wu, YuKun Li, Yuan Cheng, Yuan Ou, Yuanfan Xu, Yuanhao Li, Yuduan Wang, Yuehan Yang, Yuer Xu, Yuhan Wu, Yuhao Meng, Yuheng Zou, Yukun Zha, Yunfan Xiong, Yupeng Chen, Yuping Lin, Yuqian Cao, Yuqian Wang, Yushun Zhang, Yuting Yan, Yutong Lin, Yuxian Gu, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuxuan Zhou, Yuyang Zhou, Yuzhen Huang, ZF Wu, Zehao Wang, Zehua Zhao, Zehui Ren, Zekai Zhang, Zhangli Sha, Zhe Fu, Zhe Ju, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zheren Gao, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhixian Huang, Zhixuan Chen, Zhiyu Wu, Zhizhou Ren, Zhongyu Wu, Zhuoshu Li, Zhuping Zhang, Zian Xu, Zihao Wang, Zihua Qu, Zihui Gu, Zijia Zhu, Zilin Li, Zipeng Zhang, Ziwei Xie, Ziyi Gao, Ziyi Wan, Zizheng Pan, and Zongqing Yao. Deepseek-v4: Towards highly efficient million-token context intelligence, 2026.
[31] Benjamin Driscoll, Kshitij Dubey, Anjiang Wei, Neeraj Kayal, Rahul Sharma, and Alex Aiken. Equivalence checking of ML GPU kernels. _Proc. ACM Program. Lang._, 10(OOPSLA2), 2026.
[32] Peter Eastman. Fixed race condition. OpenMM commit de666e30, `https://github.com/openmm/openmm/commit/de666e305b61a1cff0bfc7d7f51c23de5d13ff43`, 2018.
[33] Peter Eastman. Fixed race condition in sorting. OpenMM commit 9abaa587, `https://github.com/openmm/openmm/commit/9abaa587caf25b801b231fdd65bb58d9d662cead`, 2018.
[34] Peter Eastman, Jason Swails, John D. Chodera, Robert T. McGibbon, Yutong Zhao, Kyle A. Beauchamp, Lee-Ping Wang, Andrew C. Simmonett, Matthew P. Harrigan, Chaya D. Stern, Rafal P. Wiewiora, Bernard R. Brooks, and Vijay S. Pande. Openmm 7: Rapid development of high performance algorithms for molecular dynamics. _PLOS Computational Biology_, 13(7):1–17, 07 2017.
[35] Melih Elibol, Jared Roesch, Isaac Gelado, Eric Buehler, and Michael Garland. Fearless concurrency on the gpu, 2026.
[36] falkaer. Race condition in tutorial matmul. TileLang GitHub issue #96, `https://github.com/tile-ai/tilelang/issues/96`, 2025.
[37] C. J. Fidge. Timestamps in message-passing systems that preserve the partial ordering. _Proceedings of the 11th Australian Computer Science Conference_, 10(1):56–66, 1988.
[38] Cormac Flanagan and Stephen N. Freund. Fasttrack: efficient and precise dynamic race detection. In _Proceedings of the 30th ACM SIGPLAN Conference on Programming Language Design and Implementation_, PLDI ’09, page 121–133, New York, NY, USA, 2009. Association for Computing Machinery.
[39] Vijay Ganesh and David L Dill. A decision procedure for bit-vectors and arrays. In _International conference on computer aided verification_, pages 519–531. Springer, 2007.
[40] Yizhao Gao, Zhichen Zeng, Dayou Du, Shijie Cao, Peiyuan Zhou, Jiaxing Qi, Junjie Lai, Hayden Kwok-Hay So, Ting Cao, Fan Yang, et al. Seerattention: Learning intrinsic sparse attention in your llms. _arXiv preprint arXiv:2410.13276_, 2024.
[41] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, Amy Yang, Angela Fan, Anirudh Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, Archie Sravankumar, Artem Korenev, Arthur Hinsvark, Arun Rao, Aston Zhang, Aurelien Rodriguez, Austen Gregerson, Ava Spataru, Baptiste Roziere, Bethany Biron, Binh Tang, Bobbie Chern, Charlotte Caucheteux, Chaya Nayak, Chloe Bi, Chris Marra, Chris McConnell, Christian Keller, Christophe Touret, Chunyang Wu, Corinne Wong, Cristian Canton Ferrer, Cyrus Nikolaidis, Damien Allonsius, Daniel Song, Danielle Pintz, Danny Livshits, Danny Wyatt, David Esiobu, Dhruv Choudhary, Dhruv Mahajan, Diego Garcia-Olano, Diego Perino, Dieuwke Hupkes, Egor Lakomkin, Ehab AlBadawy, Elina Lobanova, Emily Dinan, Eric Michael Smith, Filip Radenovic, Francisco Guzmán, Frank Zhang, Gabriel Synnaeve, Gabrielle Lee, Georgia Lewis Anderson, Govind Thattai, Graeme Nail, Gregoire Mialon, Guan Pang, Guillem Cucurell, Hailey Nguyen, Hannah Korevaar, Hu Xu, Hugo Touvron, Iliyan Zarov, Imanol Arrieta Ibarra, Isabel Kloumann, Ishan Misra, Ivan Evtimov, Jack Zhang, Jade Copet, Jaewon Lee, Jan Geffert, Jana Vranes, Jason Park, Jay Mahadeokar, Jeet Shah, Jelmer van der Linde, Jennifer Billock, Jenny Hong, Jenya Lee, Jeremy Fu, Jianfeng Chi, Jianyu Huang, Jiawen Liu, Jie Wang, Jiecao Yu, Joanna Bitton, Joe Spisak, Jongsoo Park, Joseph Rocca, Joshua Johnstun, Joshua Saxe, Junteng Jia, Kalyan Vasuden Alwala, Karthik Prasad, Kartikeya Upasani, Kate Plawiak, Ke Li, Kenneth Heafield, Kevin Stone, Khalid El-Arini, Krithika Iyer, Kshitiz Malik, Kuenley Chiu, Kunal Bhalla, Kushal Lakhotia, Lauren Rantala-Yeary, Laurens van der Maaten, Lawrence Chen, Liang Tan, Liz Jenkins, Louis Martin, Lovish Madaan, Lubo Malo, Lukas Blecher, Lukas Landzaat, Luke de Oliveira, Madeline Muzzi, Mahesh Pasupuleti, Mannat Singh, Manohar Paluri, Marcin Kardas, Maria Tsimpoukelli, Mathew Oldham, Mathieu Rita, Maya Pavlova, Melanie Kambadur, Mike Lewis, Min Si, Mitesh Kumar Singh, Mona Hassan, Naman Goyal, Narjes Torabi, Nikolay Bashlykov, Nikolay Bogoychev, Niladri Chatterji, Ning Zhang, Olivier Duchenne, Onur Çelebi, Patrick Alrassy, Pengchuan Zhang, Pengwei Li, Petar Vasic, Peter Weng, Prajjwal Bhargava, Pratik Dubal, Praveen Krishnan, Punit Singh Koura, Puxin Xu, Qing He, Qingxiao Dong, Ragavan Srinivasan, Raj Ganapathy, Ramon Calderer, Ricardo Silveira Cabral, Robert Stojnic, Roberta Raileanu, Rohan Maheswari, Rohit Girdhar, Rohit Patel, Romain Sauvestre, Ronnie Polidoro, Roshan Sumbaly, Ross Taylor, Ruan Silva, Rui Hou, Rui Wang, Saghar Hosseini, Sahana Chennabasappa, Sanjay Singh, Sean Bell, Seohyun Sonia Kim, Sergey Edunov, Shaoliang Nie, Sharan Narang, Sharath Raparthy, Sheng Shen, Shengye Wan, Shruti Bhosale, Shun Zhang, Simon Vandenhende, Soumya Batra, Spencer Whitman, Sten Sootla, Stephane Collot, Suchin Gururangan, Sydney Borodinsky, Tamar Herman, Tara Fowler, Tarek Sheasha, Thomas Georgiou, Thomas Scialom, Tobias Speckbacher, Todor Mihaylov, Tong Xiao, Ujjwal Karn, Vedanuj Goswami, Vibhor Gupta, Vignesh Ramanathan, Viktor Kerkez, Vincent Gonguet, Virginie Do, Vish Vogeti, Vítor Albiero, Vladan Petrovic, Weiwei Chu, Wenhan Xiong, Wenyin Fu, Whitney Meers, Xavier Martinet, Xiaodong Wang, Xiaofang Wang, Xiaoqing Ellen Tan, Xide Xia, Xinfeng Xie, Xuchao Jia, Xuewei Wang, Yaelle Goldschlag, Yashesh Gaur, Yasmine Babaei, Yi Wen, Yiwen Song, Yuchen Zhang, Yue Li, Yuning Mao, Zacharie Delpierre Coudert, Zheng Yan, Zhengxing Chen, Zoe Papakipos, Aaditya Singh, Aayushi Srivastava, Abha Jain, Adam Kelsey, Adam Shajnfeld, Adithya Gangidi, Adolfo Victoria, Ahuva Goldstand, Ajay Menon, Ajay Sharma, Alex Boesenberg, Alexei Baevski, Allie Feinstein, Amanda Kallet, Amit Sangani, Amos Teo, Anam Yunus, Andrei Lupu, Andres Alvarado, Andrew Caples, Andrew Gu, Andrew Ho, Andrew Poulton, Andrew Ryan, Ankit Ramchandani, Annie Dong, Annie Franco, Anuj Goyal, Aparajita Saraf, Arkabandhu Chowdhury, Ashley Gabriel, Ashwin Bharambe, Assaf Eisenman, Azadeh Yazdan, Beau James, Ben Maurer, Benjamin Leonhardi, Bernie Huang, Beth Loyd, Beto De Paola, Bhargavi Paranjape, Bing Liu, Bo Wu, Boyu Ni, Braden Hancock, Bram Wasti, Brandon Spence, Brani Stojkovic, Brian Gamido, Britt Montalvo, Carl Parker, Carly Burton, Catalina Mejia, Ce Liu, Changhan Wang, Changkyu Kim, Chao Zhou, Chester Hu, Ching-Hsiang Chu, Chris Cai, Chris Tindal, Christoph Feichtenhofer, Cynthia Gao, Damon Civin, Dana Beaty, Daniel Kreymer, Daniel Li, David Adkins, David Xu, Davide Testuggine, Delia David, Devi Parikh, Diana Liskovich, Didem Foss, Dingkang Wang, Duc Le, Dustin Holland, Edward Dowling, Eissa Jamil, Elaine Montgomery, Eleonora Presani, Emily Hahn, Emily Wood, Eric-Tuan Le, Erik Brinkman, Esteban Arcaute, Evan Dunbar, Evan Smothers, Fei Sun, Felix Kreuk, Feng Tian, Filippos Kokkinos, Firat Ozgenel, Francesco Caggioni, Frank Kanayet, Frank Seide, Gabriela Medina Florez, Gabriella Schwarz, Gada Badeer, Georgia Swee, Gil Halpern, Grant Herman, Grigory Sizov, Guangyi, Zhang, Guna Lakshminarayanan, Hakan Inan, Hamid Shojanazeri, Han Zou, Hannah Wang, Hanwen Zha, Haroun Habeeb, Harrison Rudolph, Helen Suk, Henry Aspegren, Hunter Goldman, Hongyuan Zhan, Ibrahim Damlaj, Igor Molybog, Igor Tufanov, Ilias Leontiadis, Irina-Elena Veliche, Itai Gat, Jake Weissman, James Geboski, James Kohli, Janice Lam, Japhet Asher, Jean-Baptiste Gaya, Jeff Marcus, Jeff Tang, Jennifer Chan, Jenny Zhen, Jeremy Reizenstein, Jeremy Teboul, Jessica Zhong, Jian Jin, Jingyi Yang, Joe Cummings, Jon Carvill, Jon Shepard, Jonathan McPhie, Jonathan Torres, Josh Ginsburg, Junjie Wang, Kai Wu, Kam Hou U, Karan Saxena, Kartikay Khandelwal, Katayoun Zand, Kathy Matosich, Kaushik Veeraraghavan, Kelly Michelena, Keqian Li, Kiran Jagadeesh, Kun Huang, Kunal Chawla, Kyle Huang, Lailin Chen, Lakshya Garg, Lavender A, Leandro Silva, Lee Bell, Lei Zhang, Liangpeng Guo, Licheng Yu, Liron Moshkovich, Luca Wehrstedt, Madian Khabsa, Manav Avalani, Manish Bhatt, Martynas Mankus, Matan Hasson, Matthew Lennie, Matthias Reso, Maxim Groshev, Maxim Naumov, Maya Lathi, Meghan Keneally, Miao Liu, Michael L. Seltzer, Michal Valko, Michelle Restrepo, Mihir Patel, Mik Vyatskov, Mikayel Samvelyan, Mike Clark, Mike Macey, Mike Wang, Miquel Jubert Hermoso, Mo Metanat, Mohammad Rastegari, Munish Bansal, Nandhini Santhanam, Natascha Parks, Natasha White, Navyata Bawa, Nayan Singhal, Nick Egebo, Nicolas Usunier, Nikhil Mehta, Nikolay Pavlovich Laptev, Ning Dong, Norman Cheng, Oleg Chernoguz, Olivia Hart, Omkar Salpekar, Ozlem Kalinli, Parkin Kent, Parth Parekh, Paul Saab, Pavan Balaji, Pedro Rittner, Philip Bontrager, Pierre Roux, Piotr Dollar, Polina Zvyagina, Prashant Ratanchandani, Pritish Yuvraj, Qian Liang, Rachad Alao, Rachel Rodriguez, Rafi Ayub, Raghotham Murthy, Raghu Nayani, Rahul Mitra, Rangaprabhu Parthasarathy, Raymond Li, Rebekkah Hogan, Robin Battey, Rocky Wang, Russ Howes, Ruty Rinott, Sachin Mehta, Sachin Siby, Sai Jayesh Bondu, Samyak Datta, Sara Chugh, Sara Hunt, Sargun Dhillon, Sasha Sidorov, Satadru Pan, Saurabh Mahajan, Saurabh Verma, Seiji Yamamoto, Sharadh Ramaswamy, Shaun Lindsay, Shaun Lindsay, Sheng Feng, Shenghao Lin, Shengxin Cindy Zha, Shishir Patil, Shiva Shankar, Shuqiang Zhang, Shuqiang Zhang, Sinong Wang, Sneha Agarwal, Soji Sajuyigbe, Soumith Chintala, Stephanie Max, Stephen Chen, Steve Kehoe, Steve Satterfield, Sudarshan Govindaprasad, Sumit Gupta, Summer Deng, Sungmin Cho, Sunny Virk, Suraj Subramanian, Sy Choudhury, Sydney Goldman, Tal Remez, Tamar Glaser, Tamara Best, Thilo Koehler, Thomas Robinson, Tianhe Li, Tianjun Zhang, Tim Matthews, Timothy Chou, Tzook Shaked, Varun Vontimitta, Victoria Ajayi, Victoria Montanez, Vijai Mohan, Vinay Satish Kumar, Vishal Mangla, Vlad Ionescu, Vlad Poenaru, Vlad Tiberiu Mihailescu, Vladimir Ivanov, Wei Li, Wenchen Wang, Wenwen Jiang, Wes Bouaziz, Will Constable, Xiaocheng Tang, Xiaojian Wu, Xiaolan Wang, Xilun Wu, Xinbo Gao, Yaniv Kleinman, Yanjun Chen, Ye Hu, Ye Jia, Ye Qi, Yenda Li, Yilin Zhang, Ying Zhang, Yossi Adi, Youngjin Nam, Yu, Wang, Yu Zhao, Yuchen Hao, Yundi Qian, Yunlu Li, Yuzi He, Zach Rait, Zachary DeVito, Zef Rosnbrick, Zhaoduo Wen, Zhenyu Yang, Zhiwei Zhao, and Zhiyu Ma. The llama 3 herd of models, 2024.
[42] Benjamin Grégoire and Xavier Leroy. A compiled implementation of strong reduction. _SIGPLAN Not._, 37(9):235–246, September 2002.
[43] Mark Harris et al. Optimizing parallel reduction in cuda. _Nvidia developer technology_, 2(4):70, 2007.
[44] Mengting He, Shihao Xia, Haomin Jia, Wenfei Wu, and Linhai Song. M2K: Making the Model-Kernel Interface Explicit for Reliable CUDA Kernel Verification. In _Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles_, pages 1091–1106. ACM, September 2026.
[45] Troels Henriksen, Niels G. W. Serup, Martin Elsman, Fritz Henglein, and Cosmin E. Oancea. Futhark: purely functional gpu-programming with nested parallelism and in-place array updates. _SIGPLAN Not._, 52(6):556–571, June 2017.
[46] hyx1999. [BUG] Missing syncthreads in generated kernel. TileLang GitHub issue #1822, `https://github.com/tile-ai/tilelang/issues/1822`, 2026.
[47] John Jacobson, Martin Burtscher, and Ganesh Gopalakrishnan. Hirace: Accurate and fast data race checking for gpu programs. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage, and Analysis_, SC ’24. IEEE Press, 2024.
[48] Huiqiang Jiang, Yucheng Li, Chengruidong Zhang, Qianhui Wu, Xufang Luo, Surin Ahn, Zhenhua Han, Amir H Abdi, Dongsheng Li, Chin-Yew Lin, et al. Minference 1.0: Accelerating pre-filling for long-context llms via dynamic sparse attention. _Advances in Neural Information Processing Systems_, 37:52481–52515, 2024.
[49] Aditya K. Kamath and Arkaprava Basu. iguard: In-gpu advanced race detection. In _Proceedings of the ACM SIGOPS 28th Symposium on Operating Systems Principles_, SOSP ’21, page 49–65, New York, NY, USA, 2021. Association for Computing Machinery.
[50] Aditya K. Kamath, Alvin A. George, and Arkaprava Basu. Scord: a scoped race detector for gpus. In _Proceedings of the ACM/IEEE 47th Annual International Symposium on Computer Architecture_, ISCA ’20, page 1036–1049. IEEE Press, 2020.
[51] Baris Kasikci, Cristian Zamfir, and George Candea. Data races vs. data race bugs: telling the difference with portend. _ACM SIGPLAN Notices_, 47(4):185–198, 2012.
[52] Bastian Köpcke, Sergei Gorlatch, and Michel Steuwer. Descend: A safe gpu systems programming language. _Proc. ACM Program. Lang._, 8(PLDI), June 2024.
[53] Monica Lam. Software pipelining: An effective scheduling technique for vliw machines. In _Proceedings of the ACM SIGPLAN 1988 conference on Programming Language design and Implementation_, pages 318–328, 1988.
[54] Leslie Lamport. Time, clocks, and the ordering of events in a distributed system. _Commun. ACM_, 21(7):558–565, July 1978.
[55] LeiWang1999. [Bug] ThreadStorageSync Pass must be put after MergeSharedMemory Pass. Apache TVM GitHub issue #17439, `https://github.com/apache/tvm/issues/17439`, 2024.
[56] Guodong Li and Ganesh Gopalakrishnan. Scalable smt-based verification of gpu kernel functions. In _Proceedings of the Eighteenth ACM SIGSOFT International Symposium on Foundations of Software Engineering_, FSE ’10, page 187–196, New York, NY, USA, 2010. Association for Computing Machinery.
[57] Dennis Liew, Tiago Cogumbreiro, and Julien Lange. Sound and partially-complete static analysis of data-races in gpu programs. _Proc. ACM Program. Lang._, 8(OOPSLA2), October 2024.
[58] LJC00118. [BUG] Missing __syncthreads() after AtomicAdd in generated CUDA kernel. TileLang GitHub issue #1257, `https://github.com/tile-ai/tilelang/issues/1257`, 2025.
[59] Jeffrey Jian Ma, Hengzhi Pei, Leonard Lausen, and George Karypis. Understanding silent data corruption in llm training. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 20372–20394, 2025.
[60] Shuming Ma, Hongyu Wang, Lingxiao Ma, Lei Wang, Wenhui Wang, Shaohan Huang, Li Dong, Ruiping Wang, Jilong Xue, and Furu Wei. The era of 1-bit llms: All large language models are in 1.58 bits, 2024.
[61] Antoni Mazurkiewicz. Concurrent program schemes and their interpretations. _DAIMI Report Series_, (78), 1977.
[62] MLC-AI. TxVerify: Formal Verification of Compiled Production GPU Kernels in Lean. `https://github.com/mlc-ai/tx-verify`, 2026.
[63] MLC-AI. TxVerify `tcLdDataflowAt` assumption, `Assumption/TcLdDataflow.lean`. `https://github.com/mlc-ai/tx-verify/blob/399dad554150824bb6e3784d8479808ff0c10e7b/Assumption/TcLdDataflow.lean#L148-L157`, November 2026.
[64] Alexandre Moine, Sam Westrick, and Joseph Tassarotti. All for one and one for all: Program logics for exploiting internal determinism in parallel programs. _Proc. ACM Program. Lang._, 10(POPL), January 2026.
[65] Ajay Nayak, Anubhab Ghosh, and Arkaprava Basu. Towards an accurate gpu data race detector. _arXiv preprint arXiv:2604.02106_, 2026.
[66] James Newsome, Dawn Xiaodong Song, et al. Dynamic taint analysis for automatic detection, analysis, and signaturegeneration of exploits on commodity software. In _NDSS_, volume 5, pages 3–4, 2005.
[67] NVIDIA. Compute Sanitizer. `https://docs.nvidia.com/compute-sanitizer/`, 2026.
[68] NVIDIA. Parallel Thread Execution ISA. `https://docs.nvidia.com/cuda/parallel-thread-execution/`, 2026. Version 9.3.
[69] NVIDIA Corporation. NVIDIA’s next generation CUDA compute architecture: Kepler GK110. Whitepaper, 2012.
[70] NVIDIA Corporation. _CUDA C++ Programming Guide_, release 13.1 edition, 2025. `https://docs.nvidia.com/cuda/cuda-c-programming-guide/`.
[71] Yuanfeng Peng, Vinod Grover, and Joseph Devietti. Curd: a dynamic cuda race detector. _SIGPLAN Not._, 53(4):390–403, June 2018.
[72] Phillipe Pereira, Higo Albuquerque, Hendrio Marques, Isabela Silva, Celso Carvalho, Lucas Cordeiro, Vanessa Santos, and Ricardo Ferreira. Verifying cuda programs using smt-based context-bounded model checking. In _Proceedings of the 31st Annual ACM Symposium on Applied Computing_, SAC ’16, page 1648–1653, New York, NY, USA, 2016. Association for Computing Machinery.
[73] Qwen Team. Qwen3.6-27B: Flagship-level coding in a 27B dense model, April 2026.
[74] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. Flashattention-3: fast and accurate attention with asynchrony and low-precision. In _Proceedings of the 38th International Conference on Neural Information Processing Systems_, NIPS ’24, Red Hook, NY, USA, 2024. Curran Associates Inc.
[75] Rahul Sharma, Michael Bauer, and Alex Aiken. Verification of producer-consumer synchronization in gpu programs. _SIGPLAN Not._, 50(6):88–98, June 2015.
[76] Noam Shazeer, *Azalia Mirhoseini, *Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. In _International Conference on Learning Representations_, 2017.
[77] Jun Shirako, David M. Peixotto, Vivek Sarkar, and William N. Scherer. Phasers: a unified deadlock-free construct for collective and point-to-point synchronization. In _Proceedings of the 22nd Annual International Conference on Supercomputing_, ICS ’08, page 277–288, New York, NY, USA, 2008. Association for Computing Machinery.
[78] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. _arXiv preprint arXiv:1909.08053_, 2019.
[79] Mark Stephenson, Sana Damani, Mohamed Tarek Ibn Ziad, Anis Ladram, and Michael Garland. Supercollider: Scalable and effective data race detection for cuda. _Proc. ACM Program. Lang._, 10(PLDI), June 2026.
[80] Michel Steuwer, Toomas Remmelg, and Christophe Dubach. Lift: A functional data-parallel ir for high-performance gpu code generation. In _2017 IEEE/ACM International Symposium on Code Generation and Optimization (CGO)_, pages 74–85, 2017.
[81] Yutao Sun, Li Dong, Shaohan Huang, Shuming Ma, Yuqing Xia, Jilong Xue, Jianyong Wang, and Furu Wei. Retentive network: A successor to transformer for large language models, 2023.
[82] Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, et al. Kimi linear: An expressive, efficient attention architecture, 2025. *https://arxiv.org/abs/2510.26692*.
[83] The Rocq Development Team. The rocq prover, September 2025.
[84] Vijay Thakkar, Pradeep Ramani, Cris Cecka, Aniket Shivam, Honghao Lu, Ethan Yan, Jack Kosaian, Mark Hoemmen, Haicheng Wu, Andrew Kerr, Matt Nicely, Duane Merrill, Dustyn Blasig, Aditya Atluri, Fengqi Qiao, Piotr Majcher, Paul Springer, Markus Hohnerbach, Jin Wang, and Manish Gupta. CUTLASS. `https://github.com/NVIDIA/cutlass`, January 2023. Version 3.0.0.
[85] Tile-AI. TileOPs: High-performance LLM operator library built on TileLang. `https://github.com/tile-ai/TileOPs`, 2026. Accessed: 2026-06-23.
[86] Philippe Tillet, H. T. Kung, and David Cox. Triton: an intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages_, MAPL 2019, page 10–19, New York, NY, USA, 2019. Association for Computing Machinery.
[87] Leslie G. Valiant. A bridging model for parallel computation. _Commun. ACM_, 33(8):103–111, August 1990.
[88] Antti Valmari. The state explosion problem. In _Advanced Course on Petri Nets_, pages 429–528. Springer, 1996.
[89] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. _Advances in neural information processing systems_, 30, 2017.
[90] Lei Wang, Yu Cheng, Yining Shi, Zhiwen Mo, Zhengju Tang, Wenhao Xie, Tong Wu, Lingxiao Ma, Yuqing Xia, Jilong Xue, Fan Yang, and Zhi Yang. Tilelang: Bridge programmability and performance in modern neural kernels. In _The Fourteenth International Conference on Learning Representations_, 2026.
[91] Xiangwen Wang, Chenhao Xu, Huanqi Cao, Rui Tian, Weilin Zhao, Kuai Yu, and Chenggang Zhao. Tilekernels. `https://github.com/deepseek-ai/TileKernels`, 2026.
[92] Mengdi Wu, Sreeram Vennam, Stephen Mell, Ziwei Zhou, Advay Kadam, Xinhao Cheng, Francois Costa, Alex Aiken, Oded Padon, and Zhihao Jia. SentryWard: Formal Verification of Warp-Specialized GPU Kernels. arXiv preprint arXiv:2611.33817, 2026.
[93] Zhenda Xie, Yixuan Wei, Huanqi Cao, Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang, Kuai Yu, et al. mhc: Manifold-constrained hyper-connections. _arXiv preprint arXiv:2512.24880_, 2025.
[94] xxw keju. [Bug] Incorrect Results When Clearing Shared Memory Before Pipelined Loops on NVIDIA H100. TileLang GitHub issue #666, `https://github.com/tile-ai/tilelang/issues/666`, 2025.
[95] Rohan Yadav, Michael Garland, Alex Aiken, and Michael Bauer. Task-based tensor computations on modern gpus. _Proc. ACM Program. Lang._, 9(PLDI), June 2025.
[96] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving mamba2 with delta rule. In _The Thirteenth International Conference on Learning Representations_, 2025.
[97] Songlin Yang, Bailin Wang, Yikang Shen, Rameswar Panda, and Yoon Kim. Gated linear attention transformers with hardware-efficient training. In _Proceedings of the 41st International Conference on Machine Learning_, ICML’24. JMLR.org, 2024.
[98] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. _Advances in neural information processing systems_, 37:115491–115522, 2024.
[99] Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, et al. Flashinfer: Efficient and customizable attention engine for llm inference serving. _Proceedings of Machine Learning and Systems_, 7, 2025.
[100] Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean Wang, Zhiping Xiao, Yuqing Wang, Chong Ruan, Ming Zhang, Wenfeng Liang, and Wangding Zeng. Native sparse attention: Hardware-aligned and natively trainable sparse attention, 2025.
[101] yzh119. [Bug] Tree reduction with shared memory is buggy where there is threadIdx.y. Apache TVM GitHub issue #10210, `https://github.com/apache/tvm/issues/10210`, 2022.
[102] Ted Zadouri, Markus Hoehnerbach, Jay Shah, Vijay Thakkar, and Tri Dao. Flashattention-4: Algorithm and kernel pipelining co-design for asymmetric hardware scaling. _Proceedings of Machine Learning and Systems_, 8:912–926, 2026.
[103] Chengruidong Zhang, Xi Lin, Huiqiang Jiang, Zekun Wang, Xiao Li, Yizhong Cao, Bohan Zhuang, Rui Men, Jianwei Zhang, Bo Zheng, Junyang Lin, Dayiheng Liu, and Jingren Zhou. Flashqla: Flash qwen linear attention. `https://github.com/QwenLM/FlashQLA`, 2026.
[104] Yuan Zhang and Evelyn Duesterwald. Barrier matching for programs with textually unaligned barriers. In _Proceedings of the 12th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming_, PPoPP ’07, page 194–204, New York, NY, USA, 2007. Association for Computing Machinery.
[105] Yutong Zhao. Fixes a race-condition in compute Range. OpenMM commit 65caf22b, `https://github.com/openmm/openmm/commit/65caf22b4413262c1fb76d420c9bc71caeaa3088`, 2013.
[106] Mohamed Tarek Ibn Ziad and Christos Kozyrakis. Hunting cuda bugs at scale with cufuzz. _Proceedings of the ACM on Programming Languages_, 10(OOPSLA1), 4 2026.

## Appendix A The Soundness Proof

**Theorem 1.** _For a well-formed GPU kernel, every happens-before edge derived by the barrier synchronization axiom (§3) holds in every execution._

_Proof Sketch._ Consider a node $n_{1}$ of `b.arrive` and a node $n_{2}$ of `b.wait`. Let $\phi_{a}$ be the phase $n_{1}$’s arrival contributes to and $\phi_{w}$ the phase $n_{2}$’s wait observes. Barrier `b`’s phase increases with time (§3), and phase $\phi_{a}$ completes at phase $\phi_{a}+1$, so $n_{1}$ happens-before $n_{2}$ when $\phi_{a}<\phi_{w}$. Write $c_{a}=\operatorname{cnt}_{a}(n_{1})$ and $c_{w}=\operatorname{cnt}_{w}(n_{2})$ for their occurrence counts. The barrier synchronization axiom derives the edge when $c_{a}+\delta_{b}\leq c_{w}$, so soundness reduces to proving:

$$
c_{a}+\delta_{b}\leq c_{w}\implies\phi_{a}<\phi_{w}
$$

To achieve this, we introduce two lemmas to bound the real hardware phases $\phi_{a}/\phi_{w}$ by the static occurrence counts $c_{a}/c_{w}$ under the well-formedness conditions:

$$
\phi_{a}\leq c_{a}-1\ \ (\textsc{Lemma 1});\ \ \ \phi_{w}\geq c_{w}-\delta_{b}\ \ (\textsc{Lemma 2})
$$

Applying them with the preconditions yields the ordering:

$$
c_{a}+\delta_{b}\leq c_{w} \implies(\phi_{a}+1)+\delta_{b}\leq c_{w}
$$

$$
\implies\phi_{a}<\phi_{w} \tag{∎}
$$

We state and prove the two phase-bound lemmas below and mechanize them in Rocq.

###### Lemma 1 (Arrival Phase Bound).

_When barrier `b` receives an `arrive`, `b`’s phase is less than the `arrive`’s occurrence count, i.e., $\phi\_{a}\leq c\_{a}-1$._

_Proof Sketch._ By the phase definition (§3), when a thread executes a `b.arrive`, barrier `b`’s phase is

$$
\phi_{a}\leq\lfloor N/E\rfloor
$$

where $E$ is `b`’s expected arrival count and $N$ the number of prior arrivals it has received; so it suffices to show $N<c_{a}\cdot E$.

Let $c_{a}^{(t)}$ be the number of prior arrivals `b` has received from each participating thread $t$ just before $n_{1}$; the arriving thread’s own prior count is $c_{a}-1$ by definition (§3). We prove that when the kernel satisfies Exact-Arrival-Count and Exact-Participation, these counts differ by at most one across threads:

$$
\forall t,t^{\prime},\ \ c_{a}^{(t)}\leq c_{a}^{(t^{\prime})}+1
$$

The arriving thread’s own prior count is $c_{a}-1$, so for any other thread $t$, we have $c_{a}^{(t)}\leq c_{a}$. By Exact-Participation, every arrival that `b` receives is issued by one participating thread, so $N=\sum_{t}c_{a}^{(t)}$. Summing over the $E$ participating threads:

$$
N=\sum_{t}c_{a}^{(t)}\leq c_{a}(E-1)+(c_{a}-1)<c_{a}\cdot E
$$

Hence we prove $\phi_{a}\leq c_{a}-1$. _∎_

###### Lemma 2 (Wait Phase Bound).

_When a thread’s `b.wait` on barrier `b` returns, `b`’s phase is at least the `wait`’s occurrence count minus the initial parity $\delta\_{b}$ (§3), i.e., $\phi\_{w}\geq c\_{w}-\delta\_{b}$._

_Proof Sketch._ A `wait` returns once the barrier’s parity differs from the value it requested, and the parity flips each time the barrier completes a phase. Let $p_{j}$ be the phase at which the thread’s $j$-th `wait` on `b` returns. By Parity-Correctness, each successive `wait` requests the opposite parity, which is exactly the parity left when the previous one returned; so it blocks at least until the next flip:

$$
p_{j}\geq p_{j-1}+1
$$

For the base case, the first `wait` requests parity $\delta_{b}$: it blocks for the first flip if $\delta_{b}=0$, returning no earlier than phase $1$; and returns at once if $\delta_{b}=1$, no earlier than phase $0$. Either way $p_{1}\geq 1-\delta_{b}$, and induction yields $p_{j}\geq j-\delta_{b}$. The returning `wait` is its thread’s $c_{w}$-th on `b` by definition (§3), so

$$
\phi_{w}=p_{c_{w}}\geq c_{w}-\delta_{b} \tag{∎}
$$

**Theorem 2.** _For a well-formed GPU kernel, every happens-before edge derived by the two asynchronous completion axioms (§3) holds in every execution._

_Proof Sketch._ The two axioms follow the two completion mechanisms (§3): mbarrier-based and async-group [68]. For the mbarrier-based axiom, consider a node $n_{1}$ of `TMA_LOAD` on mbarrier `b` and a node $n_{2}$ of `b.wait`. Let $\phi_{tma}$ be the _last-byte phase_ at which $n_{1}$’s last byte arrives, and $\phi_{w}$ the phase $n_{2}$’s wait observes. Phases complete in order (§3), so $n_{1}$ happens-before $n_{2}$ when $\phi_{tma}<\phi_{w}$. Write $c_{tma}=\operatorname{cnt}_{tma}(n_{1})$ and $c_{w}=\operatorname{cnt}_{w}(n_{2})$. The axiom derives the edge when $c_{tma}+\delta_{b}\leq c_{w}$, so soundness reduces to proving:

$$
c_{tma}+\delta_{b}\leq c_{w}\implies\phi_{tma}<\phi_{w}
$$

The `wait` side is Lemma 2, unchanged; for the `TMA_LOAD` side, Lemma 3 below bounds the last-byte phase:

$$
\phi_{tma}\leq c_{tma}-1\ \ (\textsc{Lemma 3});\ \ \ \phi_{w}\geq c_{w}-\delta_{b}\ \ (\textsc{Lemma 2})
$$

The two bounds combine as in Theorem 1.

For the async-group axiom, the asynchronous operation and the `wait_group` execute in the same thread. When more than $N$ `commit_group`s lie between them, the operation belongs to a group older than the newest $N$. A `wait_group(N)` returns only after all but its newest $N$ groups complete [68], so the operation has completed before the `wait_group` returns. _∎_

###### Lemma 3 (Last-Byte Phase Bound).

_When a `TMA_LOAD`’s last byte arrives at barrier `b`, `b`’s phase is less than the `TMA_LOAD`’s weighted occurrence count, i.e., $\phi\_{tma}\leq c\_{tma}-1$._

_Proof Sketch._ By the phase definition (§3), `b` advances a phase only once the bytes it receives meet the declared $\mathsf{expect\_tx(b)}$; so just before the last byte arrives,

$$
\phi_{tma}\leq\lfloor B/\mathsf{expect\_tx(b)}\rfloor
$$

where $B$ is the number of prior bytes `b` has received. By Exact-Copy-Bytes and Exact-Participation, the first $c_{tma}$ phases issue at most $c_{tma}\cdot\mathsf{expect\_tx(b)}$ bytes in total before gating (§4). Since this `TMA_LOAD`’s last byte has not yet arrived, $B<c_{tma}\cdot\mathsf{expect\_tx(b)}$, so $\phi_{tma}\leq c_{tma}-1$. _∎_

**Theorem 3.** _For a kernel satisfying Write-Independence, every node’s occurrence count is interleaving-independent._

_Proof Sketch._ A node’s occurrence count is the number of same-kind nodes its thread has issued through it (§3), so it is determined by the thread’s sequence of issued operations. Thread interleaving affects this sequence only through memory: reordering other threads changes only the values the thread reads from kernel-written locations. By Write-Independence, no branch condition, loop bound, or synchronization argument depends on the kernel’s writes. We prove by induction over the thread’s execution that under any two memories agreeing on the kernel’s inputs, the thread takes the same control path and issues the same operation sequence. Hence, every node’s occurrence count is the same in every interleaving. _∎_
