# AccelSync: Verifying Synchronization Across Accelerator Kernel Transformations

> **Paper metadata**
>
> - **Authors:** Hangcheng An, Rui Wang
> - **Published:** 2026-05-08
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2605.07881v2`
> - **Source URL:** https://arxiv.org/abs/2605.07881v2
> - **Edition:** arxiv:2605.07881v2
> - **Ingest source:** `README/Papers/pdfs/2026-an-accelsync-verifying-synchronization-across-accelerator-kernel.pdf`
> - **PDF SHA-256:** `ff23c129dd926e43fba9989b10612bfb5cc4db5a8b750990b2b7e2038e7d4929`
> - **HTML SHA-256:** `a882d7bfb4cb355ad0b98d87af74d028f92206669cf8a9f18c946d24aa6f3506`
> - **Evidence Digest:** `de3b22e7387d3638cee95ddec27f2b09f36a827781785975bf1a2805a28138ef`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [TensorRace: Verifying Data-Race Freedom of Modern GPU Kernels](./2026-yang-tensorrace-verifying-data-race-freedom-modern.md) — cited in references (arXiv:2612.03145)
- **Papers:** [Revolta: A Multi-ISA Framework for Verifying Machine Learning Kernels](./2026-costa-revolta-multi-isa-framework-verifying-machine.md) — cited in references (arXiv:2612.14258)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Accelerator compilers overlap computation and transfers to hide latency, yet must order the last read before a buffer overwrite. Reversing these accesses escapes race detection because both remain ordered. We present AccelSync, a verifier checking synchronization within kernels and conflict directions across rewrites. AccelSync separates direct memory access (DMA) source release from visibility, tracks physical slot reassignment on fixed traces, and encodes required orders in a reusable sparse certificate. For matched events, one fault-free reference run fixes every modeled schedule’s final state when both kernels enforce these orders. In 8 of 14 eligible fusion pairs (5 distinct), both kernels passed single-kernel checks despite a reversed dependence; under automatic synchronization, AccelSync rejected five (3 distinct) and returned unknown for three unmatched pairs. On Ascend 950PR, fusion made all 4,096 reduction outputs insensitive to the third input across 16 paired tests. Across 12 RTX 5090 Tensor Memory Accelerator (TMA) edits, assuming visibility at source release accepted three unsafe edits, whereas requiring visibility before reuse excluded three legal overlaps. Across 178 rewrites, storing one cover per reference cut certificate size from 12.69 to 0.48 MiB and, with sparse covers, cut relative checks on preloaded graphs from 2.33 to 0.96 s.

###### Index Terms:

Accelerator architectures, asynchronous direct memory access (DMA), coordinate cover, formal verification, Lean 4, synchronization verification, translation validation.

## I Introduction

Accelerator compilers overlap computation and data transfers to hide latency [1, 2, 3, 4]. Compilers aim to refill a buffer once its last reader finishes; earlier refills corrupt inputs, whereas waiting for full transfers leaves buffers idle.

Even a race-free rewrite can change what a kernel reads. We compiled a four-input reduction with the PTO Assembler and Optimizer (PTOAS) on Ascend 950PR using full barriers. Raising the third input from 2 to 6 raised the original output from 5 to 7, whereas the fused kernel produced 6 in both cases.

**(a) Order of accesses to one scratchpad tile**

**(b) Device output**

Original $P$

Fused $Q$

$W_{0}$

Load $x_{3}$

$R_{1}$

Read for add

$W_{0}$

Load $x_{3}$

$R_{1}$

Read for add

$R_{0}$

Read $x_{3}$

$W_{1}$

Write $w_{4}x_{4}$

$W_{1}$

Write $w_{4}x_{4}$

$R_{0}$

Read $w_{4}x_{4}$

**Reversed**

Input $x_{3}$

$2$

$6$

Original

$5$

$7$

Fused

$\mathbf{6}$

$\mathbf{6}$

Restored

$5$

$7$

Fig. 1: Fusion reverses a read and an overwrite even with full barriers. (a) Four accesses to one 16 KiB FP32 tile; in $Q$, both $R_{0}$ and $R_{1}$ read the fourth product. (b) On Ascend 950PR, each value applies to all 4,096 BF16 outputs for Section II-A’s inputs; restoring $R_{0}$ before $W_{1}$ recovers the original output.

Both schedules store the fourth product in the 16 KiB tile holding the third input (Fig. 1), but fusion moved the overwrite before the last read. Race checkers such as GPUVerify [5] flag unordered conflicts, so our single-kernel check missed the reversal because both schedules ordered the accesses; restoring the order recovered the dependence. Deleting edges preserves surviving directions, whereas moving operations can reverse them.

We present AccelSync, a verifier for synchronization within kernels and across rewrites that checks whether a candidate preserves required access orders via any valid synchronization paths. Applying dependence preservation [6] to asynchronous kernels poses two challenges.

First, a direct memory access (DMA) transfer can release its source before its destination becomes visible, so a wait enabling source refill may still leave consumers reading stale data. AccelSync models both events separately and tracks physical slot reassignment on fixed issue traces (assuming in-flight wait permutations preserve completions).

Second, checking each rewrite independently repeats reference validation. AccelSync checks required orders once and reuses the certificate across candidates; on 314 PTOAS allocator pairs, minimum certificates encode 97.2 million conflict orders in 484,544 edges.

Across 178 rewrites, storing one cover per reference cut certificate size from 12.69 to 0.48 MiB, and adding sparse covers cut verification on preloaded graphs from 2.33 to 0.96 s (excluding local replay on six unmatched candidates). On RTX 5090, the verified read-wait schedule reached $2.21\times$ at 8 KiB and $1.03$–$1.05\times$ at 16–32 KiB over full waits with two banks (one bank reached $2.09\times$ at lower latency), though compiler-moved L1 invalidation prevents isolating wait savings. On Ascend 910B3, AccelSync certified a hand-scheduled cross-core pipeline reaching $2.53\times$ at fixed allocation (under projection and a separate Lean credit invariant) and $2.29\times$ over a faster single-slot baseline.

This paper makes three contributions.

- •

A model of asynchronous transfers and reusable signals, a Lean 4 [7] preservation theorem, and a criterion for when candidate-only checking suffices (Section III).

- •

A reusable sparse certificate preserving the full conflict order and conditions under which access intervals, transfer stages, and channel order suffice (Section IV).

- •

An evaluation showing fusion reversals on Ascend and how 12 Tensor Memory Accelerator (TMA) edits and store schedules on RTX 5090 separate source release from visibility (Section V).

## II Background and Motivation

Two properties complicate synchronization validation. A rewrite can reverse an ordered conflict or remove its last ordering path. A DMA transfer can release its source before publishing its destination, and slot reuse can obscure which transfer a wait protects. We motivate both on Ascend and Blackwell and set AccelSync’s scope.

### II-A _Reversed and Missing Dependences_

Fusion moves the overwrite of $x_{3}$ ahead of its last read (Fig. 1). The shared 16 KiB tile then supplies $w_{4}x_{4}$ to the multiplication by $w_{3}$, changing the last two terms from $w_{3}x_{3}+w_{4}x_{4}$ to $w_{3}(w_{4}x_{4})+w_{4}x_{4}$. With the first two inputs zero, $x_{4}=8$, and weights near 0.5, the fused expression predicts a BF16 output of 6 regardless of $x_{3}$.

A rewrite can also remove an order. In the Ascend C kernel CopyExpand, either of two barriers orders a scalar read after a DMA load. Only removing both allows an early read, so the compiler must check the complete rewrite.

### II-B _Source Release and Destination Visibility_

A DMA source can become reusable before its destination becomes visible. On Ascend, independent pipelines must coordinate when they read, overwrite, and publish tiles [1]. A scalar controller drives three pipelines where DMA moves tiles between high-bandwidth memory (HBM) and a private Unified Buffer, the matrix core publishes via Fixpipe to shared workspace, and the vector core releases each slot (Fig. 2). Ascend 910B3 uses vector-queue fences, whereas 950PR orders within each pipeline but still needs cross-pipeline synchronization.

**Vector core**

Scalar controller

Load DMA

Vector

Store DMA

Event slot

Event slot

**Unified Buffer** (private scratchpad)

Global memory and shared workspace

**Matrix core** (Fixpipe)

SrcDone

Done

Publish

Release

Fig. 2: Ascend pipeline and synchronization paths. Solid arrows show data flow, dotted arrows show commands, horizontal double arrows mark event slots, and dash-dotted arrows show cross-core credits. Store SrcDone releases the Unified Buffer; Done publishes to global memory.

NVIDIA’s Parallel Thread Execution (PTX) instruction set exposes two completion events for TMA bulk stores. After Issue starts the transfer, a bulk-group read wait on Blackwell with PTX 9.0 guarantees source release (SrcDone). A full wait also guarantees destination visibility (Done) to the waiting thread [2].

The cited Ascend `SetFlag`/`WaitFlag` specification [8] leaves visibility after a source wait unresolved. Without a wait, stale reads occurred at every tested size (Table I), whereas reads gated by a marker after the writer’s source wait saw zero failures. Because the marker may arrive after publication, we assume only SrcDone for this wait. In a separate 950PR sweep, premature reuse at 16 KiB failed in 60/60 trials with 1 intervening vector operation, 2/60 with 4, and 0/60 with 16; at 64 KiB with 16 operations, it failed in 3/60 trials (0/60 protected).

TABLE I: Stale Reads in 64 Trials per Transfer Size on Ascend 910B3 and 950PR

| **Transfer (KiB)** | 1   | 4   | 16  | 32  | 64  | 128 | 160 | 192 |
| ------------------ | --- | --- | --- | --- | --- | --- | --- | --- |
| 910B3, no wait     | 35  | 60  | 64  | 64  | 64  | 64  | 64  | –   |
| 950PR, no wait     | 64  | 64  | 64  | 64  | 64  | 64  | –   | 64  |
| 910B3, gated       | 0   | 0   | 0   | 0   | 0   | 0   | 0   | –   |
| 950PR, gated       | 0   | 0   | 0   | 0   | 0   | 0   | –   | 0   |

We sampled the buffer tail on 910B3 and both ends on 950PR. Gated reads wait for a marker issued after the writer’s source wait. The marker may arrive after publication. Dashes mark untested sizes.

Compilers must also track which notification a wait consumes, as reusing a live slot can overwrite it. Queue operations and explicit flags shared slot 0 on 910B3, whereas the tested 950PR setup used separate mutexes via the Mutex API [9].

### II-C _AccelSync Overview and Validation Scope_

Trusted frontend supplies graphs for $Q$ and optional $P$

Certificate builder

Witness search

Trusted checker

Trusted replay

Aligned

Alignment fails

Missing

order

Graphs & profile

Graphs & profile

Certificate

Witness

safe

unsafe

unknown

Fig. 3: The verifier checks certificates and replays witnesses from untrusted components (dashed boxes) against frontend graphs and assumptions. Without a verified certificate or witness, the verdict is unknown.

For a fixed invocation and layout, the trusted frontend unrolls each kernel into an event graph (Fig. 3) with a _completion profile_ specifying each wait’s guarantee. Soundness assumes accurate profiles, alias sets, and a faithful directed acyclic graph (DAG) bridge, meaning hardware must enforce every graph edge and execute within its topological orders. Ascend `SetFlag`/`WaitFlag` and queue handoffs lower to paired Set/Wait events with pipeline FIFO and matched-signal edges (or projected paths for allocators), encoding blocking waits as requiring a preceding Set. Blackwell PTX 9.0 read waits link from SrcDone, while full waits link from Done to the waiting thread, with barriers and proxy fences propagating visibility across threads. Because Table II serializes counter updates, Theorem 1 checks require totally ordered channels; concurrent multi-credit channels ($\mathit{cap}\geq 2$) use separate Lean invariants or projection.

For one kernel $Q$, AccelSync checks conflict ordering and fault-free drainage. Given a reference $P$, it checks conflict directions between matched events, comparing either full state or outputs independent of uninitialized padding. Only a verified certificate yields safe and only a checked witness in the profiled model yields unsafe; on alignment failure, AccelSync may still replay a well-formed $Q$ outside padding mode (Algorithm 1). Section III formalizes these rules.

## III Synchronization Correctness and Rewrite Preservation

For matched rewrites, we establish when one fault-free reference run determines every legal schedule’s final state via conflict-direction preservation (Lemma 1, Theorem 1), then treat readable padding and signal-slot reuse.

### III-A _Observations and Read Tokens_

Read tokens can reveal changes that final writes hide. Both schedules in Fig. 1 leave the fourth product in the tile, but $R_{0}$ reads from $W_{0}$ in $P$ and $W_{1}$ in $Q$. For this reduction, replay tracks write tokens (_read provenance_) without evaluating floating-point arithmetic, giving the later $w_{3}$ write the same token in both schedules.

Full-state replay compares tokens (by read ID), final memory, protocol metadata, and completion. Read records alone cannot distinguish two DMA writes copying the same token, and an atomic unary Compute records no separate read, so masking writes can yield unknown.

### III-B _Conflict Order Across Rewrites_

Preserving write order and each read’s position among the writes preserves the source of each read, including the initial value. Once $Q$ orders every conflict, a single topological order suffices to check direction.

Legal schedules are topological orders of the DAG, with $i\prec_{P}j$ and $i\prec_{Q}j$ denoting paths.

###### Proposition 1 (Conflict Order Under Rewriting)

_Fix a symmetric conflict relation on the matched events of finite DAGs $P$ and $Q$. Suppose $P$ orders every conflict. Fix any topological order of $Q$. Then $Q$ preserves all reference conflict orders if and only if (a) $Q$ orders every conflict and (b) the chosen topological order places $i$ before $j$ for every reference conflict $i\prec\_{P}j$. If $\mathord{\prec\_{Q}}\subseteq\mathord{\prec\_{P}}$, condition (a) alone suffices._

###### Proof:

Preservation implies both conditions. Conversely, for any reference conflict $i\prec_{P}j$, condition (a) gives a path in $Q$, while a reverse path would place $j$ before $i$ in every topological order of $Q$, contradicting (b). If $\mathord{\prec_{Q}}\subseteq\mathord{\prec_{P}}$, any reverse path also lies in $P$, contradicting acyclicity. ∎

In general, neither condition suffices alone. A topological order breaks ties among unordered events, and Fig. 1’s $Q$ orders every conflict yet reverses $R_{0}$ and $W_{1}$. Requiring a common topological order would reject harmless swaps of independent events.

Deleting edges cannot add paths, but removing signal actions can break alignment. Because later writes may mask a reversal, we still need replay to establish a counterexample.

### III-C _DMA Events and Buffer State_

TABLE II: Event Preconditions, Updates, and State Fields Read and Written

| **Event** | **Guard (Precondition)**                                                                    | **State Update**                                                                                                      | **Reads**                                                              | **Writes**                                  |
| --------- | ------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------- |
| Read      | $\mathit{pw}_{a}=\bot,\;M_{a}\neq\bot$                                                      | Load $M_{a}\to\mathit{reg}_{m}$                                                                                       | $\mathit{gen}_{a},M_{a},\mathit{pw}_{a}$                               | $\mathit{reg}_{m}$                          |
| Write     | $\mathit{free}(a)$                                                                          | Store $\mathit{reg}_{m}$ (or $v_{m}$) $\to M_{a}$                                                                     | $\mathit{gen}_{a},M_{a},A_{a},\mathit{pw}_{a},\mathit{reg}_{m}$        | $M_{a}$                                     |
| Compute   | $\mathit{free}(s),\;\mathit{free}(d),\;M_{s}\neq\bot$                                       | $M_{d}\leftarrow M_{s}+v_{m}$                                                                                         | $\mathit{gen}_{s,d},M_{s},A_{s,d},\mathit{pw}_{s,d}$                   | $M_{d}$                                     |
| Recycle   | $\mathit{free}(a)$                                                                          | Clear $M_{a}$, increment $\mathit{gen}_{a}$                                                                           | $\mathit{gen}_{a},M_{a},A_{a},\mathit{pw}_{a}$                         | $\mathit{gen}_{a},M_{a}$                    |
| Issue     | $\mathit{st}_{t}=\text{fresh}$, $\mathit{pw}_{s}=\bot$, $\mathit{free}(d)$, $M_{s}\neq\bot$ | $A_{s}\leftarrow A_{s}\cup\{t\}$, $\mathit{pw}_{d}\leftarrow t$, $\mathit{st}_{t}\leftarrow\text{issued}$             | $\mathit{gen}_{s,d},M_{s},A_{s,d},\mathit{pw}_{s,d},\mathit{desc}_{t}$ | $A_{s},\mathit{pw}_{d},\mathit{desc}_{t}$   |
| SrcDone   | $\mathit{st}_{t}=\text{issued}$, $t\in A_{s}$                                               | $\mathit{snap}_{t}\leftarrow M_{s}$, $A_{s}\leftarrow A_{s}\setminus\{t\}$, $\mathit{st}_{t}\leftarrow\text{sampled}$ | $\mathit{desc}_{t},\mathit{gen}_{s},M_{s},A_{s}$                       | $A_{s},\mathit{snap}_{t},\mathit{desc}_{t}$ |
| Done      | $\mathit{st}_{t}=\text{sampled}$, $\mathit{pw}_{d}=t$                                       | $M_{d}\leftarrow\mathit{snap}_{t}$, $\mathit{pw}_{d}\leftarrow\bot$, $\mathit{st}_{t}\leftarrow\text{done}$           | $\mathit{desc}_{t},\mathit{snap}_{t},\mathit{gen}_{d},\mathit{pw}_{d}$ | $M_{d},\mathit{pw}_{d},\mathit{desc}_{t}$   |
| Set/Wait  | Flag $b(\rho)=0$ (Set) or $1$ (Wait)                                                        | Set $b(\rho)$ to $1$ or $0$, respectively                                                                             | $b(\rho)$                                                              | $b(\rho)$                                   |
| Inc/Dec   | $c(u)<\mathit{cap}(u)$ (Inc) or $c(u)>0$ (Dec)                                              | Update $c(u)$ by $+1$ or $-1$                                                                                         | $c(u)$                                                                 | $c(u)$                                      |

Buffer $a$ holds value $M_{a}$, DMA readers $A_{a}$, and pending writer $\mathit{pw}_{a}$ ($\bot$ marks absence; $\mathit{free}(a)$ requires $A_{a}=\varnothing,\mathit{pw}_{a}=\bot$). Accesses check expected $\mathit{gen}_{a}$. Event $m$ owns $\mathit{reg}_{m}$ (empty initially in concrete replay; Write stores $\mathit{reg}_{m}$ if initialized in $\sigma_{0}$, else its fixed token $v_{m}$). Read records its token; Compute adds its fixed $v_{m}$ (integers in Lean, $\bmod\,2^{64}$ in Rust). Descriptor $\mathit{desc}_{t}$ holds state $\mathit{st}_{t}$, source $s$, and destination $d$ ($s\neq d$ for Compute/Issue); completion checks the recorded endpoint, and Done needs a defined snapshot. Indices $\rho,u$ name flag/credit channels. For full-state checks, Rust’s $\bmod\,2^{64}$ arithmetic can only weaken witnesses to unknown; optional phase-tagged waits store a channel tag on Set and check equality on Wait, tightening the wait guard while preserving Lemma 1 and Theorem 1. Combined DMA–channel actions step atomically with the unions of both read and write sets; Write/Recycle conservatively list $M_{a}$ in Reads (ignoring its value), and pure anchors access no fields.

For the load supplying $W_{0}$, Issue reserves the destination and registers a reader. SrcDone snapshots and releases the source, but only Done publishes the value for $R_{0}$. A buffer can advance to its next generation once all accesses finish.

We track each buffer’s value, generation, active DMA readers, and pending writer as separate _coordinates_ (Table II; $A_{s,d}$ denotes $A_{s}$ and $A_{d}$). Multi-operand vector/matrix operations lower to per-operand Reads and a result Write (ordered by graph edges), letting Read share a source with DMA (leaving Section IV-D’s exclusion set $X=\varnothing$ on all 314 PTOAS pairs), whereas unary atomic Compute models fused operations requiring both buffers free.

A failed precondition (_guard_) faults. Concrete replay starts with empty registers; in general, Write event $m$ stores $\mathit{reg}_{m}$ if initialized in $\sigma_{0}$, else fixed token $v_{m}$ (without either, replay is inconclusive). A _drained_ state has no unfinished transfers, active readers, pending writers, set flags, or live credits.

### III-D _Conflicts and Commuting Events_

Two distinct events conflict if both access the same field and at least one writes it (Table II). A DMA event may also update a flag or credit counter. Events that access the same flag or counter share a _channel_. We prove in Lean that nonconflicting events commute on successful steps and that neither changes whether the other is enabled.

Two DMA readers of source $s$ update distinct entries in its active reader set $A_{s}$ and commute absent other conflicts.

###### Lemma 1 (Shared-Source Commutation)

_Consider two events from distinct transfers that read the same source. Each event is an Issue or a SrcDone. The two events share no channel. Each Issue targets a buffer other than the source, and two Issue events target distinct buffers. If either order succeeds from a state, both succeed and reach the same state._

###### Proof:

Both events read $M_{s}$ and $\mathit{gen}_{s}$. Only $A_{s}$ is shared and modified. Each changes its own membership, preserving the other’s guard. All other updates are disjoint. ∎

We may omit conflicts covered by Lemma 1. Section IV-B specifies which ones each mode omits. For a fixed mode, $F_{P}$ holds the retained conflicts directed by $P$.

### III-E _Single Kernels and Rewrites With Matching Events_

Ordering retained conflicts lets one successful run determine every legal schedule. Adjacent swaps of unordered events preserve the state, and the same argument carries across graphs that preserve conflict directions. The frontend matches state-changing events by ID, parameters, and effects. An _anchor_ enforces order without accessing state and participates only in path checks. Both graphs share the initial state, event semantics, and channel capacities.

###### Theorem 1 (Relative Lifecycle Preservation)

_Let $P$ and $Q$ be finite DAGs with matching events under fixed semantics and capacities. Both include all three DMA stages. Suppose $P$ orders every retained conflict, $F\_{P}\subseteq{\prec\_{Q}}$, and one schedule of $P$ runs without faults from $\sigma\_{0}$ to $\sigma\_{f}$. Every legal schedule of either graph then reaches $\sigma\_{f}$ without faults. All drain if the given schedule of $P$ drains._

###### Proof:

Restrict the successful schedule of $P$ and any target schedule to the matched state-changing events. Anchors leave the state unchanged. Move events into target order by adjacent swaps [10]. Both schedules respect $F_{P}$, so no swap reverses a retained conflict. By independence or Lemma 1, both steps still succeed with the same joint effect. Induction gives the same final state $\sigma_{f}$. ∎

#### III-E1 Single-Kernel Guarantee

Setting $P=Q$ in Theorem 1 shows that if $Q$ orders every retained conflict and one run drains without faults, every legal schedule reaches that same state and records the same read tokens (which the fused reduction satisfies while consistently reading the fourth product). Lifting guards (which depend on metadata and value presence) to hardware requires ordering operand reads before writes; matching opcodes, operands, and reaching definitions; deterministic arithmetic; and conforming hardware. Induction from equal initial memory then gives equal bits.

#### III-E2 Readable Padding

For address alignment, a store may transfer an uninitialized tail $U$, blocking full-state certification at Issue. Assuming producers and consumers read arbitrary values from $U$ without trapping, zero-filling $U$ gives a representative run. Let $Z$ mark $U$ and any producer memory or DMA snapshots that may depend on it. Lean checks that assignments outside $Z$ (including producer register loads) read only unmarked fields. Because changing padding preserves value presence, guards and drainage are unaffected, and induction gives agreement outside $Z$.

Only selected consumer outputs must agree; other lanes may read padding without trapping or unmodeled side effects. To handle unequal tails, we first vary the padding in $P$, then compare the kernels at fixed padding. For a replay of $P$ with padding $\alpha$, let $M_{\mathrm{final}}$ map each cell to its final value. Lane $i$ computes a total function $f_{i}$ of cells $L_{i}$, and a fixed function $g$ combines selected lanes $J$ into

$$
\mathrm{out}(P,\alpha)=g\bigl((f_{i}(M_{\mathrm{final}}[L_{i}]))_{i\in J}\bigr),
$$

with $\mathrm{out}(Q,\beta)$ analogous. Lean checks that each selected lane exists and $L_{i}$ avoids $Z$. For arbitrary $\alpha,\beta$, agreement outside $Z$ gives $\mathrm{out}(P,\alpha)=\mathrm{out}(P,\beta)$, and Theorem 1 at $\beta$ gives $\mathrm{out}(P,\beta)=\mathrm{out}(Q,\beta)$, even when $\alpha\neq\beta$.

### III-F _Signal Matching Under Slot Reuse_

Matching signals by physical slot alone becomes ambiguous under reuse. If a kernel issues Set$(t_{1},0)$, Wait$(t_{1},0)$, and Set$(t_{2},0)$, the receiver must wait for $t_{1}$ even if $t_{2}$ finishes first.

Freeing a slot before completion requires hardware to retain its logical binding and buffer outstanding waits (hardware assumptions). Table II’s Boolean flag checks only occupancy and drainage. For single-kernel pairing, our allocation model maps each slot to $\bot$ or a producer index, where Set requires $\bot$ and stores its index, while Wait requires and binds that index and resets the slot to $\bot$. A valid allocation enables all logical actions, pairs each signal and wait on one slot, sets only empty slots, and ends empty.

###### Theorem 2 (Reassigning Physical Slots)

_Assume all physical slots start empty. Fix a finite numbered sequence of logical actions. Each Set occurs once per pair and precedes its paired Wait. Any two valid allocations resolve to the same logical actions without aliasing. If completion depends only on the resolved logical indices and is independent of the allocation, both allocations have the same set of logical outcomes, including out-of-order completions and failures._

###### Proof:

By induction on the issued prefix, each occupied slot holds its outstanding signal’s index. A Set fills an empty slot. Its Wait retrieves the index and clears it. Both allocations thus give the completion policy identical actions. ∎

Theorem 2 applies to each fixed logical issue trace. We normalize adjacent waits on distinct channels by producer issue order only when the permutation respects the required DAG dependences. When transfers complete before slot reuse, Lean proves that such waits commute and that valid allocations preserve core state and logical flags. Receiver-local adjacency alone does not justify a DAG rewrite. With transfers in flight, we assume wait permutation preserves completion outcomes.

Changing the number of signal–wait pairs (_handoffs_) falls outside Theorem 2. For PTOAS allocator rewrites, the frontend pairs each signal with its wait, checks issue-order drainage, and replaces each handoff with a path (_projection_), omitting slot updates. We check slot reuse separately (Section V-D). Projection assumes waits observe matched signals, signaling pipelines finish protected work, and slot reuse preserves progress; fusion, Ascend C, and TMA keep explicit signals. Theorem 1 thus reduces multi-schedule checking to conflict orders on one reference run, while Section IV replaces quadratic pairs with equivalent sparse certificates.

## IV Sparse Certificates for Asynchronous Schedules

A path can enforce a required order without a direct edge. In Fig. 4, Fig. 1’s four accesses induce five conflicts; cover $C$ omits $W_{0}\to R_{1}$ (implied via $W_{1}$), and minimum $H$ also drops $W_{0}\to W_{1}$ (ordered via $R_{0}$), while both keep $R_{0}\to W_{1}$. Below, we construct $C$, prove reachability equivalence ($C^{+}=F^{+}$, where $+$ is transitive closure), characterize when intervals suffice, and explain certificate verification and reuse.

(a) Full graph $F$

$W_{0}$

$R_{0}$

$W_{1}$

$R_{1}$

5 edges

(b) Cover $C$

$W_{0}$

$R_{0}$

$W_{1}$

$R_{1}$

4 edges

(c) Minimum $H$

$W_{0}$

$R_{0}$

$W_{1}$

$R_{1}$

3 edges

Fig. 4: All three graphs preserve the same payload order in $P$. Fusion reverses the thick navy edge $R_{0}\to W_{1}$ (Fig. 1); $C$ omits the dashed amber edge and $H$ also omits the dotted teal edge.

Epoch 0

Epoch 1

Write

$E_{\mbox{\scriptsize$1$}}\,(d_{\mbox{\scriptsize$1$}})$

$E_{\mbox{\scriptsize$3$}}\,(d_{\mbox{\scriptsize$1$}})$

$E_{\mbox{\scriptsize$2$}}\,(d_{\mbox{\scriptsize$2$}})$

Recycle

$E_{\mbox{\scriptsize$4$}}\,(d_{\mbox{\scriptsize$2$}})$

Fig. 5: Shared-Source ordering on $s$. $E_{i}(d)$ updates $A_{s}$ for $d$ ($E_{1}$–$E_{3}$ one generation, $E_{4}$ next). $F,C,H$ (shown) use 13/9/6 edges (13 orders); bold navy edges trace the Recycle path (pre-replay fragment).

### IV-A _Coordinate Cover Construction_

For an ordinary field, AccelSync needs only edges between consecutive writes and between each read and its nearest writes on either side. These edges fix every read among all writes without enumerating $\Theta(n_{w}(n_{w}+n_{r}))$ pairs for $n_{w}$ writes and $n_{r}$ reads.

Fix a conflict mode, a SrcDone destination lookup, and an event sequence $\tau$ (a topological order of $P$ when checking a reference). Orienting retained conflicts along $\tau$ yields $F$, and reference path checks confirm $F=F_{P}$. Building $C=\bigcup_{k}C_{k}$ one coordinate at a time gives, for every ordinary field $k$ in Table II,

$$
|C_{k}|\;\leq\;\max(n_{w}-1,0)+2n_{r}. \tag{1}
$$

On flags and credit counters, it chains consecutive accesses.

### IV-B _Concurrent DMA Reads From a Shared Source_

The active reader set requires a different construction. Treating Issue and SrcDone updates to $A_{s}$ as writes serializes concurrent readers. Treating them as reads misses conflicts with operations requiring an empty set.

An _exclusive access_ to $s$ is a Write, Recycle, destination Compute, or destination Issue (Done is covered via $M_{s}$ and $\mathit{pw}_{s}$). Exclusive accesses and Compute reads require an empty reader set. Two Compute reads can commute.

Conservative mode orders all updates to $A_{s}$. Shared-Source mode orders two updates when their generations differ or their destinations match. In Fig. 5, $E_{1}$ and $E_{3}$ target $d_{1}$. Update $E_{2}$ targets $d_{2}$ and can occur on either side of them or in between. Both modes keep all conflicts on other fields and channels.

We look up each SrcDone’s destination by transfer ID; any fixed lookup is sound because Lemma 1 needs distinct destinations only for Issue pairs, which carry explicit targets.

TABLE III: Ordering Accesses to a Shared DMA Source

| **Rule**                          | **Access Pair**                         | **Edges in Reference Order**                                                       |
| --------------------------------- | --------------------------------------- | ---------------------------------------------------------------------------------- |
| 1                                 | Reader update and exclusive access      | Nearest exclusive $e_{\mathrm{prev}}\!\to\!u\!\to\!e_{\mathrm{next}}$ (if present) |
| 2                                 | Reader update and Compute read          | Keep every pair                                                                    |
| 3                                 | Updates in different epochs             | Use the path through Recycle from Rule 1                                           |
| _Reader updates within one epoch_ |                                         |                                                                                    |
| 4a                                | Different generations                   | Keep every such pair                                                               |
| 4b                                | Same generation and destination         | Chain updates within each generation and destination                               |
| 4c                                | Same generation, different destinations | Add no edge for the reader set                                                     |

Rule 4c applies only to the reader set. Conflicts on other fields or shared channels still require ordering.

A Recycle splits reader updates into epochs, replacing cross-epoch conflicts with paths through it (Table III); an _epoch_ starts at initialization or Recycle of $s$, and a _generation_ labels $s$’s expected version (the cover handles inconsistent labels before replay). In Fig. 5, Write and $E_{1}$–$E_{3}$ reach $E_{4}$ via Recycle, saving four edges. Within an epoch, mixed-generation updates or links to Compute reads can stay quadratic; Conservative mode chains all updates and links each exclusive access or Compute read to its nearest updates.

### IV-C _Reachability Equivalence_

To use the cover in place of the full graph, we must show that every omitted edge has a path in the cover and that every cover path follows from the full graph.

###### Theorem 3 (Reachability of Coordinate Cover)

_Fix any event sequence $\tau$, any SrcDone lookup, and either conflict mode. The cover $C$ and full graph $F$ built with these choices have identical reachability,_

$$
C^{+}\;=\;F^{+}. \tag{2}
$$

###### Proof:

Every cover edge belongs to $F$, so $C^{+}\subseteq F^{+}$. For the reverse inclusion, induct on event distance in $\tau$. The cover keeps every conflict between adjacent events. For ordinary fields, an intervening write splits an omitted pair into two shorter conflicts. Consecutive accesses suffice on channels. The ordinary argument also covers Conservative mode. In Shared-Source mode, consider a conflict between an update and an exclusive access. Any two exclusive accesses conflict via $M_{s}$ or $\mathit{pw}_{s}$, so an intervening exclusive access splits the conflict into two shorter ones. Across epochs the path goes through Recycle. Within an epoch Rule 4b chains updates with matching generations and destinations. Rules 2 and 4a keep the remaining pairs directly. ∎

Once a check confirms $Q$ orders all conflicts, checking event order along $C$ in a topological order of $Q$ suffices by Proposition 1 and (2).

###### Corollary 1 (Sparse Relative Certification)

_Let $P$ and $Q$ be finite DAGs with matching events under fixed semantics and capacities. Both include all three DMA stages. Construct $C$ using any topological order of $P$, either conflict mode, and any fixed SrcDone lookup. If $C\subseteq{\prec\_{P}}\cap{\prec\_{Q}}$ and one schedule of $P$ runs without faults to a drained state $\sigma\_{f}$, every legal schedule of $Q$ runs without faults to that same drained state._

Let $|V|$ count events, $N_{\mathrm{acc}}$ field accesses, and $N_{\mathrm{cov}}$ edges emitted before deduplication. With hash tables, building $C$ takes expected $O(|V|+N_{\mathrm{acc}}+N_{\mathrm{cov}}\log N_{\mathrm{cov}})$ time (including edge deduplication). Checking containment uses at most $|C|$ reachability queries per graph, excluding indexing and replay.

### IV-D _From Intervals to a Minimum Graph_

Compilers tracking buffer access intervals can avoid rebuilding certificates field by field. The challenge is identifying which lifecycle rules ordinary intervals miss.

Given a drained, fault-free replay of $P$ in Shared-Source mode, a compiler can build a certificate equivalent to $C$ from access intervals under three conditions.

_(i) Identity._ Use the physical buffer regions and logical channels of $F$. Match each DMA’s three stages by transfer ID and associate each release with the destination of its own transfer. Source and destination differ. Treat Recycle as a write separating generations.

_(ii) Access._ A DMA reads from Issue to SrcDone and writes from Issue to Done. Point accesses have a single endpoint. Each region access lies on its stage path. Readers access the payload at both ends and writers publish at the end. A write overlaps no other access to its region. Atomic Compute also excludes active DMA readers of its source.

_(iii) Coverage._ Stage edges reflect field conflicts; apart from DMA–Compute read pairs in $X$, any remaining field conflict must follow from a stage path or a region access involving Recycle (otherwise the builder uses $C$).

#### IV-D1 Endpoint Orders

The endpoint graph $I$ links each writer to the next writer and intervening reads (including trailing reads), links each reader to the next writer (earlier end to later start), includes both DMA stage edges, and chains consecutive actions on each channel. Because both DMA and atomic Compute read the source yet Compute excludes active DMA readers, let $X$ link earlier end to later start for each such pair with no intervening write. When a DMA and an atomic Compute share only $s$, $I$ allows Compute between Issue and SrcDone while the DMA stays active, failing $\mathit{free}(s)$.

###### Lemma 2 (Interval Sufficiency)

_Under these assumptions, $(I\cup X)^{+}=F^{+}$. Hence $I$ alone has the same reachability as $F$ exactly when $X\subseteq I^{+}$._

###### Proof:

A successful execution separates conflicting intervals. Stage edges connect each start to its end. A writer between two accesses supplies a path through the writer, so only neighboring writers and their intervening readers matter. Updates for different generations pass through Recycle. For transfers to the same destination, the destination writes order the transfers. The stage paths extend this order to both source releases. Different destinations allow sharing by Lemma 1. The remaining DMA–Compute read pairs require $X$. Conversely, each endpoint order follows from a lifecycle conflict or a path through its transfer stages. ∎

#### IV-D2 Local Simplification

As in MSCCLang [11], track the last writer and later readers per region. A read between two writes orders them through the read’s start and release. Drop their direct edge unless another rule requires it (Fig. 4). Applying this rule to $I\cup X$ gives the locally simplified graph $S$. Transitive reduction [12] removes further cross-region redundancies from $S$ or $C$.

###### Theorem 4 (Minimum Order Certificate [12])

_Suppose $S^{+}=F^{+}$. Process each event $j$ in topological order. For each direct predecessor $i$ of $j$ in $S$, emit $i\to j$ exactly when $i$ reaches no other direct predecessor of $j$ through previously emitted edges. The resulting graph $H$ satisfies $H^{+}=F^{+}$ and is contained in every graph on the same events with that closure._

###### Proof:

Induct on the processed prefix. Every alternative path to $j$ passes through another predecessor. By induction, $i$ still reaches that predecessor in the reduced prefix. Keeping the maximal predecessors thus preserves reachability. No intermediate event lies between an emitted pair, so every graph with that closure must contain the edge. ∎

Hence $S=H$ exactly when each direct predecessor set forms an antichain in $S^{+}$. The builder scans predecessors in reverse topological order and marks ancestors of retained predecessors, using linear event indices while possibly revisiting prefixes for different targets. Even $H$ can be quadratic if many releases precede independent exclusive reads.

### IV-E _Certificate Verification and Reuse_

AccelSync accepts a certificate only if it covers every required order and both kernels enforce every certificate edge. The supplied certificate $D$ may be $C$, $S$, $H$, or another graph checked independently of its builder.

The trusted verifier replays $P$, saves $\mathit{obs}_{P}$ (drained final state in full-state mode, or $\mathrm{out}(P,0)$ from Section III-E2), and rebuilds $C$ independently from $P$. For any untrusted external certificate $D$ ($C$, $S$, or $H$), it verifies that $D$ covers $C$ and both graphs enforce $D$, giving

$$
F\;\subseteq\;C^{+}\;\subseteq\;D^{+}\;\subseteq\;{\prec_{P}}\cap{\prec_{Q}}. \tag{3}
$$

This check does not rely on Lemma 2; Theorem 4 minimizes edges for exact closure, while extra orders in $D$ may exclude valid rewrites.

**Algorithm 1** Checking a Schedule Rewrite

0:  $P,Q$, profile, capacities, $\sigma_{0}$, conflict and observation modes. For padding, fix $U,Z,J$ and the consumer $(L_{i},f_{i},g)$ of Section III-E2.

0:  A verified certificate, a checked witness, or unknown

0:   _Step 1. Check alignment._

1:  **if** $P$ or $Q$ is ill-formed, or state-changing events fail to match **then**

2:    **if** padding mode, ill-formed $Q$, or $s=d$ in $P$ **then**

3:    **return** unknown

4:    **else**

5:    **return** unsafe on fault/drain failure in $Q$, else unknown

6:    **end** **if**

7:  **end** **if**

7:   _Step 2. Validate the reference._

8:  For padding, zero $U$ and check $Z$ and lane selection in Lean

9:  Replay a topological order of $P$ and derive its cover $C$

10:  **return** unknown on a failed check, fault, drain failure, or $C\not\subseteq{\prec_{P}}$

11:  Save $\mathit{obs}_{P}$. Choose a certificate $D$ with $C\subseteq D^{+}\subseteq{\prec_{P}}$

11:   _Step 3. Check candidate paths._

12:  $E_{\mathrm{miss}}\leftarrow\{(i,j)\in D\mid i\not\prec_{Q}j\}$

13:  **if** $E_{\mathrm{miss}}=\varnothing$ **then**

14:    Independently check alignment, profile, replay, padding, and (3)

15:    **return** safe$(D,\mathit{obs}_{P})$ if verified, else unknown

16:  **end** **if**

16:   _Step 4. Replay $Q$ targeting $E\_{\mathrm{miss}}$._

17:  **return** unsafe on fault/drain failure or $\mathit{obs}_{P}$ mismatch, else unknown

A graph is ill-formed if it has a cycle, lacks a DMA endpoint, or has $s=d$ (an $s=d$ violation in $P$ fails well-formedness before replay). After alignment failure, local replay searches up to 32 unordered DMA-start ancestor schedules and up to 32 unordered pairs in $Q$ for a checked fault or drain failure. In Step 4, aligned replay checks one topological order and up to 32 pairs in $E_{\mathrm{miss}}$ (channels before DMA and reuse), returning unsafe only on a checked witness (requiring exact integer semantics for padding outputs, else unknown).

_Reference reuse._ When a compiler explores several rewrites, the verifier can reuse the checked graph $D$ and drained state. This requires the same $P$, initial state, completion profile, channel capacities, conflict and observation modes, and complete padding specification from Section III-E2. For each candidate, the verifier still checks alignment, profile, capacities, paths ($D\subseteq{\prec_{Q}}$), and padding obligations.

Barrier pruning checks anchor subsets against one reference.

###### Corollary 2 (Maximal Removal of Ordering Anchors)

_Assume $P$ orders every retained conflict. Under pure anchor deletion, recursive bisection [13] with exact path tests finds an inclusion-maximal set of removable anchors._

###### Proof:

Test each half with accepted deletions; further deletions cannot restore a lost path, keeping rejected singletons infeasible. ∎

The builder uses vector clocks or bitsets. Full Algorithm 1 runs the Rust tool with independent verification and witness search (backward search to each target’s earliest predecessor), plus Lean for readable padding (three standard axioms; assuming correct decoding and partitioning). Section V evaluates this architecture with reference reuse.

## V Evaluation

We compare single-kernel and relative checks, isolate DMA rules on Ascend and Blackwell, measure certificate and reuse costs, and examine optimizations and Lean proofs. Single-kernel (candidate-only) and relative checks accepted the same 233/485 edits, whereas fusion exposed candidate-only limits. Runs used Ascend 910B3 (CANN 8.5/9.1), 950PR (CANN 9.1), RTX 5090 (CUDA 13.0, PTX 9.0), and a 32 GiB i7-11700 host (Rust 1.65, Lean 4.32.1).

TABLE IV: Full-State Decisions by Source of Rewrites

| **Source**                | **Cases** | **Aligned** | **Safe** | **Unsafe** | **Unknown** |
| ------------------------- | --------- | ----------- | -------- | ---------- | ----------- |
| Ascend C                  | 372       | 252         | 147      | 225        | 0           |
| TMA                       | 12        | 12          | 5        | 7          | 0           |
| LLM proposals             | 101       | 93          | 81       | 20         | 0           |
| **All edits**             | **485**   | **357**     | **233**  | **252**    | **0**       |
| _Distinct pairs_          | 279       | 218         | 134      | 145        | 0           |
| PTOAS fusion (Auto)       | 14        | 8           | 1        | 10         | 3           |
| PTOAS allocator (proj.)^∗ | 314       | 314         | 294^∗    | 0          | 20          |

Distinct pairs count each graph pair once across the first three rows. PTOAS fusion’s 14 pairs span 11 distinct event graphs (1 safe, 8 unsafe, 2 unknown); 9 further reordered examples had ambiguous matches. ^∗Allocator projections assume matched handoffs and keep padding; 219 pass both physical slot-reuse checks and 75 pass only under projection (Table X).

### V-A _Kernel Safety and Rewrite Validation_

We first test safety and relative validation on 485 edits and PTOAS fusion (Table IV), covering 319 deletions and 53 wait deferrals in nine Ascend C kernels, 12 handwritten CUTLASS-style TMA edits, and 101 unique valid edits (81 safe, 20 unsafe) from 48 source-only prompts across three strategies (conservative, overlap, deferral) generated by large language models (LLMs) gpt-6.2-sol and kimi-code/k3.

#### V-A1 Individual Kernels

In two-buffer Abs and Relu6 kernels [14], the third load must wait for the first buffer’s release. Both passed with and without prefetching on four eight-float tiles, failed at the first dequeue without an enqueue, and gave unknown at 33 elements (incomplete coverage). At 131,072 elements/kernel, all 16 block certificates (409,600 events) passed under queue handoffs and explicit launch parameters.

#### V-A2 Candidate-Only Checks

Using deterministic lexicographic Kahn order by event name, topological-order comparison alone missed 118 of 124 aligned edits with unordered conflicts; changing tie-breaking flipped 102 verdicts, whereas pairing either order with full conflict coverage matched exact reachability. Across 357 aligned edits, those 124 unordered cases led to 77 faults and 47 read differences, while all 128 unmatched edits faulted or failed to drain. The 252 aligned Ascend C edits and 93 aligned LLM proposals were 85 deferrals and 260 deletions, and all 260 deletions met Proposition 1’s subset condition. Of 33 deferrals without a common topological order, 12 preserved every conflict order.

#### V-A3 Read Provenance

Final tokens can hide changed reads. The 123 quantized normalization edits (from Table IV’s Ascend C and LLM suites) yielded 39 graph pairs; in 25 pairs, signal alternation, DMA lifetime, and initialization checks showed all schedules drained fault-free. Fourteen preserved final tokens across 214 regions, yet 9 of those 14 changed a read token (one swap altered 1 of 1,924 reads).

All 16 edit variants from those nine pairs matched reference bytes on 910B3 at $64\times 2{,}048$ (zero INT8 offset) despite `msSanitizer` [15] race alerts; at $256\times 256$, 11 differed at offset zero and all 16 differed across $\{0,+3,-5\}$.

In 20 controls with surrounding dependences fixed, both checks accepted the original order. Removing the order admitted a schedule with a different read token, and reversing it forced the change. The single-kernel check was inconclusive after removal and accepted all reversals.

#### V-A4 Compiler Fusion

Of the ten fusion pairs marked unsafe in Table IV, five (3 distinct) passed both single-kernel checks; the other five failed at least one. Fusion reversed a dependence in 13 of 14 PTOAS pairs (10 of 11 distinct graphs). Of those 13 reversals, ten (7 distinct) ordered every conflict in both graphs, and eight (5 distinct) passed single-kernel replay per graph without cross-graph signal matching.

TABLE V: Fusion Reversals on Ascend 950PR Where Both Schedules Order Every Conflict

| **Kernel**     | **Sync**  | **Reversed** | **Output** | **Changed** |
| -------------- | --------- | ------------ | ---------- | ----------- |
| Head reduction | Full-bar. | 2/1,420      | BF16       | 4,096/4,096 |
| RoPE query     | Auto      | 7/535        | Index      | 512/512     |
| RoPE tables    | Auto      | 4/1,881      | Index      | 512/1,024   |
| Prefill update | Full-bar. | 6/78         | KV         | 0/64^∗      |

Full-bar. places barriers between operations; Auto uses compiler-inserted synchronization. RoPE denotes rotary position embedding. Reversed counts reversed pairs among retained conflicts; Changed counts differing outputs per call across all 32 ordinary inputs. ^∗A signed-zero test changed 32 key–value (KV) sign bits.

PTOAS reordered 71 of 487 compiled examples. We excluded 41 without concrete launch arguments, 4 with multiple functions, and 3 above the 750-operation limit of the fusion frontend’s unrolled intermediate representation (IR) tracer (unlike Section V-C’s pre-lowered allocator graphs). Nine more had ambiguous matches by opcode, pipe, operands, and addresses (yielding unknown under Algorithm 1, or 12 of 23 with the three unmatched pairs below). Event matching thus limits relative checking when fusion restructures signals or emits ambiguous operations.

Under automatic synchronization (auto-sync), AccelSync aligned and rejected five (3 distinct) of those eight reversals and returned unknown for three (2 distinct) with unmatched signals. The five rejected cases are three identical rotary position embedding (RoPE) query pairs, one RoPE tables pair, and one normalization–RoPE pair; only the last lacked a device run (checked via replay and emitted C++). Table IV’s eight aligned pairs also include two ordered reversals failing single-kernel replay and one safe pair; the remaining three unmatched unordered reversals failed Step 1 local replay (unsafe).

We ran the RoPE query and table kernels on hardware. Full barriers also allowed alignment of the reduction and prefill pairs. Replay found changed reads in all four (Table V).

The reduction lost its dependence on $x_{3}$ as predicted (Section II-A). On 950PR, one block ran 32 inputs per kernel (unfused and fused); unfused outputs matched references bit for bit. Across 16 paired tests (weights $0.5+10^{-6}$), varying $x_{3}$ and its sum of squares changed every unfused output and no fused output, matching the BF16 prediction; restoring multiply order at the same barrier count recovered all outputs.

Moving the conversion back after its producer restored both RoPE outputs; fusion kept the table generator’s final tokens yet shifted its last index from 1,022 to 1,024 (indices depend only on position). In the prefill-update kernel, an early store flipped 32 KV sign bits on a signed-zero input.

Under auto-sync, the three unknown cases are two identical reduction pairs and one prefill pair; the fused reduction failed on all 32 inputs, and Lean proved every schedule drains while a matched read differs.

### V-B _Hardware Constraints on Buffer Reuse_

#### V-B1 Replay and Device Results

An independent Python interpreter re-executed each witness prefix on the same frontend graphs and Table II semantics, confirming all 145 distinct unsafe pairs (witness confirmation, not independent frontend extraction), comprising 57 guard failures, 35 signal overwrites, 23 drain failures, and 30 read-provenance changes.

Recorded 910B3 tests covered the 61 of 138 distinct Ascend unsafe pairs with executable harnesses in our archived Ascend C and LLM suites (77 lacked standalone harnesses and were not run on hardware). In 59 pairs, at least one edit failed natively (including all 30 read-provenance pairs), the sanitizer alone caught one more, and both missed one signal overwrite; device runs cannot identify which schedule executed.

Table VI isolates each rule across the curated 372 Ascend C and 12 handwritten CUTLASS-style TMA edits [16] (excluding LLMs to keep a fixed curated denominator; omitting signal state also accepted 4 of 20 unsafe LLM edits).

TABLE VI: Schedule Edits Accepted Under Each Ordering Rule

|                           | **Ascend (All)**     |                    | **Ascend (Dist.)**   |                    | **TMA**              |                    |
| ------------------------- | -------------------- | ------------------ | -------------------- | ------------------ | -------------------- | ------------------ |
| **Ordering Rule**         | **Uns.$\downarrow$** | **Safe$\uparrow$** | **Uns.$\downarrow$** | **Safe$\uparrow$** | **Uns.$\downarrow$** | **Safe$\uparrow$** |
| _Total inputs_            | 225                  | 147                | 131                  | 106                | 7                    | 5                  |
| **Full lifecycle**        | **0**                | **147**            | **0**                | **106**            | **0**                | **5**              |
| Memory intervals          | 10                   | 147                | 6                    | 106                | 1                    | 5                  |
| Intervals + replay        | 2                    | 147                | 2                    | 106                | 0                    | 5                  |
| Intervals + channel order | 0                    | 147                | 0                    | 106                | 0                    | 5                  |
| Issue only                | 32                   | 147                | 21                   | 106                | 6                    | 5                  |
| Publish at SrcDone        | 0                    | 147                | 0                    | 106                | 3                    | 5                  |
| Reuse only at Done        | 0                    | 147                | 0                    | 106                | 0                    | 2                  |
| Omit signal state         | 10                   | 147                | 6                    | 106                | 1                    | 5                  |
| Serialize shared reads    | 0                    | 72                 | 0                    | 32                 | –                    | –                  |
| Test deletions singly     | 10                   | 147                | 8                    | 106                | –                    | –                  |
| Cross-pipe issue order    | 85                   | 147                | 53                   | 106                | –                    | –                  |
| Per-transfer reader bits  | 0                    | 147                | 0                    | 106                | –                    | –                  |

Below _Total inputs_, Uns. and Safe count accepted unsafe/safe inputs. Distinct counts identical Ascend graph pairs once; all 12 TMA pairs are distinct. Replay and channel order extend intervals independently. Dashes mark Ascend-only rules (not TMA).

#### V-B2 Memory and Signal Order

Memory intervals alone accepted all 152 safe edits and 11 unsafe ones. Whenever two accesses touched overlapping regions with at least one write, the first had to end before the second began in both graphs. One replay per candidate caught eight drain failures and one signal overwrite (11 to 2 edits; cutting distinct missed pairs across 249 from seven to two), where fixing either channel exposed an overwrite on the other. Adding matched channel order to intervals recovered the full model’s acceptance set.

Modeling DMA only at Issue accepted 32 unsafe Ascend and 6 unsafe TMA edits; omitting signal state accepted 11 unsafe edits (10 Ascend and 1 TMA). Checking only cross-pipeline issue order in $Q$ missed 85 unsafe Ascend edits (53 distinct pairs). Giving each transfer a private one-bit membership coordinate in $A_{s}$ (avoiding cross-transfer conflicts) preserved all Ascend verdicts. In one of four Compute placements among DMA stages, intervals missed an exclusive-source violation that $X$ caught across transfers to different destinations.

#### V-B3 Shared Reads and Barriers

Serializing readers excluded all 75 safe CopyExpand edits (74 distinct pairs), while checking deletions singly accepted 10 unsafe CopyExpand combinations (8 pairs). When we varied block 1’s two barriers on 910B3 (15 block 0 deletions, auto-sync off, $2\times 8$ input), keeping either or both preserved all six output arrays and boundary canaries across three runs, whereas removing both failed all three runs at the first output (24 padding and 4 canary bytes changed); CANN 8.5 `msSanitizer` gave zero alerts.

TABLE VII: Detection Across 32 Deletions on Ascend 910B3 and 950PR

| **Hazard Class**  | **Cases** | **AccelSync** | **Sanitizer^∗** | **Native^†** |
| ----------------- | --------- | ------------- | --------------- | ------------ |
| Matrix-output RAW | 9         | 9             | 9               | 9            |
| Input-buffer WAR  | 8         | 8             | 5               | 7            |
| Input-buffer RAW  | 2         | 2             | 2               | 2            |
| Matrix-output WAR | 1         | 1             | 1               | 0            |
| **All faults**    | **20**    | **20**        | 17              | 18           |
| Benign controls   | 12        | 0             | 0               | 0            |

Rows count edits; across 17 distinct faulty binaries, AccelSync found 17 and each dynamic tool 15. ^∗Cross-pipeline alerts only (950PR benign runs had 23 intra-matrix warnings). ^†3 scheduled seeds (early stop on HW error), 32-seed follow-ups on misses.

#### V-B4 Dynamic Checks on Ascend

For 32 signal–wait deletions in seven PTOAS kernels, AccelSync and an independent FIFO byte-interval model found the same 20 faults (Table VII), with 15 hitting both native failures and `msSanitizer` alerts, 3 native only, and 2 sanitizer only. The 3 sanitizer misses involved operand B on 910B3 (a zero-sized trace tile hid L1 reads); native runs corrupted 510–512 elements while instrumented runs matched all 20 faulty-case outputs.

#### V-B5 DMA Completion on Blackwell

Two simplified completion rules made opposite errors on the 12 handwritten RTX 5090 (`sm_120`) TMA edits, providing pattern-level evidence for three-stage DMA even though the 372 Ascend C edits did not separate source release from cross-core visibility and agreed across both rules. Treating release as visibility accepted 3/7 unsafe edits, while requiring visibility before reuse certified only 2/5 legal edits (Table VI). In 64 RTX 5090 launches per size, read waits protected sources yet allowed stale destination reads at 4–48 KiB, eliminated by full waits.

NVIDIA Compute Sanitizer reported no errors in one four-block trial per tool and edit. SentryWard [17] ran after we removed two diagnostic counters and their branches without altering accesses or synchronization; at 1 and 64 blocks it accepted all 5 legal edits and flagged 6/7 faults (missing one single-thread live-tag overwrite).

TABLE VIII: Full and Read Waits in Five Blackwell Store Schedules

|           |         | **Missing Paths** |             | **Latency (ms)** |          |               |
| --------- | ------- | ----------------- | ----------- | ---------------- | -------- | ------------- |
| **Banks** | **KiB** | **Release**       | **Publish** | **Full**         | **Read** | **Speedup**   |
| 2         | 8       | 0                 | 254         | 0.529            | 0.239    | $2.214\times$ |
| 2         | 16      | 0                 | 254         | 0.911            | 0.869    | $1.049\times$ |
| 2         | 32      | 0                 | 254         | 1.778            | 1.734    | $1.025\times$ |
| 1         | 8       | 0                 | 255         | 0.482            | 0.230    | $2.094\times$ |
| 1         | 16      | 0                 | 255         | 0.922            | 0.912    | $1.011\times$ |

In one block per read-wait schedule, we count buffer reuses lacking a path from source release or destination visibility. Latency is the median for 170-block launches on RTX 5090; speedup is the median ratio of round means. L1 invalidation also changes.

#### V-B6 Overlap Across Tiles

Our fused activation block uses barriers, a proxy fence, and 256 stores draining at exit; read waits let producers refill a released bank during a store, and two banks overlap refill with DMA reads. In a 256-store benchmark (Table VIII), AccelSync certified all five read-wait models, whereas requiring visibility blocked all five until paths were added and omitting the first reuse wait caused a replayable overwrite.

All five schedules matched reference outputs on RTX 5090 across 20 rounds bracketing 15 read-wait launches between two batches of 15 full-wait launches. At 8 KiB, two banks gave $2.214\times$ (95% confidence interval $2.211$–$2.217$), while one bank reached $2.094\times$ at lower latency (making a second bank unneeded); because read waits moved L1 invalidation to exit, timings cannot separate wait and invalidation effects (giving $1.01$–$1.05\times$ at 16–32 KiB).

### V-C _Certificate Size and Verification Cost_

#### V-C1 Compiler Inputs

Of 629 DeepSeek and Qwen inputs, 500 passed PTOAS checks. The original and unified allocators share a dependence analysis [4] and differ on 339 inputs. Excluding 25 unsupported communications left 314 pairs.

Graphs had 8–87,294 events under recorded layouts, assuming disjoint global arguments and matched handoffs. A separate Python IR decoder (not importing the frontend) unrolled loops, branches, and views from final IR to confirm accesses, pipeline order, and 110,692 handoffs across 628 graphs.

TABLE IX: Certificate Construction and Checking on 314 PTOAS Pairs

| **Certificate**      | **Edges**  | **Build** | **Peak** | **Verify** | **Total** |
| -------------------- | ---------- | --------- | -------- | ---------- | --------- |
|                      |            | (ms)      | (MiB)    | (s)        | (s)       |
| Full graph $F$       | 97,182,783 | –         | –        | –          | –         |
| Cover $C$            | 958,889    | 139.66    | 12.84    | 3.170      | 3.466     |
| Endpoint orders $I$  | 629,099    | 36.58     | 3.32     | 2.764      | 2.914     |
| Local rule $S$       | 484,608    | 36.30     | 3.32     | 2.561      | 2.699     |
| Online reduction $H$ | 484,544    | 34.75     | 4.32     | 2.565      | 2.702     |

Full graph $F$ counts all conflict pairs without building a certificate; the four timed rows share one verifier, and Peak is extra construction heap. $H$ reduces $S$ online and compresses $F$ by $200.6\times$ (477,704 edges on 294 original, 6,840 on 20 zero-filled pairs). Times sum seven-round pair medians; Total includes queries and assembly.

#### V-C2 Certificate Size

Ordinary accesses left $X=\varnothing$, and endpoint orders covered all required conflicts on all 314 pairs (padding zero-filled in 20 pairs for timing). All four constructions passed the same verifier on all 314 pairs (Table IX), and deleting one edge per $H$ invalidated every certificate. Across all 314 pairs, $H$ matched an independent bitset transitive reduction of $C$ edge for edge, confirming exact closure ($H^{+}=C^{+}=F^{+}$) beyond (3). Under original padding, 294 projections passed (219 passing both slot checks and 75 projection-only; Table X). Local rule $S$ reached the minimum in 313 pairs; in one RoPE kernel, an eight-edge path from source release to a store made 64 region edges redundant.

#### V-C3 Verification Cost

Computing $H$ saved only 64 edges with no measurable net gain; verification dominated $S$ (2.561 of 2.699 s). After warm-up, we rotated Table IX’s four constructions plus three offline-reduction variants through all positions on one i7-11700 thread, timing build, queries, assembly, and verification from indexed graphs and $P$’s replay (excluding serialization and Lean). Five pairs took 63.5% of $S$’s time; without them, $H$ took 0.976 s and $S$ 0.986 s.

In a separate fresh-process run from final IR (three rounds, 314 pairs, excluding startup, build, audits, and Lean), summed medians took 63.14 s for $S$ (60.61 s original, 2.53 s zero-filled) and 63.27 s for $H$; parsing/lowering took 69%, graph checking 3.36 s (5.3%, vs. 2.561 s warm in Table IX). Pair medians were 41.1 ms (p95 411.6 ms; max 8.21/8.16 s for $S/H$, 2.18 GiB peak), so covers mainly cut size and reuse cost.

Fig. 6: Verification time from preloaded event graphs for 178 rewrites (six batch medians over ten rounds, including reference checks). Full enumerates $F$; Cached reuses Cover paths. All five configurations verified witnesses on 63 aligned failures and left six unmatched candidates as unknown during timed relative checks (resolved separately by local replay).

#### V-C4 Reference Reuse

Reuse amortizes validation across rewrites; unlike Table IX (varying $C,I,S,H$), Fig. 6 fixes one stored cover and queries $F$ for Full or $C$ for Cover. On 178 distinct rewrites across six references, reuse cut full-graph time from 2.33 to 1.16 s and certificate size from 12.69 to 0.48 MiB. Combining reuse with $C$ cut queries from 27.99M to 396,306 and time to 0.96 s ($2.43\times$; Cached 0.98 s).

CopyExpand (with 23 safe LLM proposals), RMSNormQuant, and a two-slot copy gave 118, 39, and 9 rewrites, and three TMA batches gave 10, 1, and 1. Timed relative checks (including serialization) reported 109 safe, 63 unsafe, and 6 unknown; separate untimed local fault replay exposed DMA faults in all six unmatched candidates, giving 109/69/0 overall.

Excluding CopyExpand cut speedup from $2.43\times$ to $2.02\times$, and setup more than doubled singleton TMA time; bisection found 19 inclusion-maximal removable CopyExpand barriers in 20 queries (Corollary 2).

### V-D _Schedule Optimizations and Their Guarantees_

TABLE X: Changes in Reachability After Projecting Signal Handoffs

| **Projection**   | **Pairs** | **Safe** | **Unk.** | **Diff.** | **ID Only** | **Joint** |
| ---------------- | --------- | -------- | -------- | --------- | ----------- | --------- |
| Identical graphs | 122       | 122      | 0        | 3         | 71          | 116       |
| Same order       | 131       | 120      | 11       | 12        | 0           | 97        |
| Only gains       | 54        | 45       | 9        | 52        | 0           | 6         |
| Any loss         | 7         | 7        | 0        | 7         | 0           | 0         |
| **All pairs**    | **314**   | **294**  | **20**   | **74**    | **71**      | **219**   |

Identical graphs have the same projected edges; Same order groups distinct graphs with identical reachability. Safe and Unk. refer to projections with original padding. Diff. marks handoff count changes; ID Only marks changes only to physical IDs. Joint counts safe projections passing both slot checks.

#### V-D1 Relaxed Access Order

Seven allocator rewrites relaxed state-change order and changed handoff counts (Table X). All seven preserved projected conflicts and matched 32 seeds each, yet both schedules lacked paths for safe slot reuse.

In Qwen’s query-projection kernel, cutting 535 signals to 519 removed 42 orders and added none, letting extraction precede visibility while source release precedes accumulator reuse.

#### V-D2 Signal Slot Requirements

Fewer signals can require more slots. Per signal ID and direction, we checked if pipeline order, matched signals, or barriers link each wait to its next reuse (two checks agreed on 103,617 reuses).

Both schedules passed in 224/314 pairs (including 219 certified projections), only $Q$ lacked paths in 70, and both lacked paths in 20 (all 20 certified under projection). Missing paths leave reuse unproved under Theorem 2, though runtime timing or wait binding (Section III-F) may avoid loss.

With fixed matches, a Set can reuse an ID only if every earlier wait for it reaches the Set; sender FIFO order then extends reach to later Sets, so greedy IDs match peak live handoffs. Reassigning IDs within $Q$’s budgets passed 13/70 pairs, 20 more fit under $\max(P,Q)$ per-direction budgets, and 37 exceeded both; among the 20 where both lacked paths, 6 of 7 order-relaxing rewrites exceeded both. In one Qwen direction, 8 IDs left 8 checks unresolved in $P$ and 40 in $Q$; path-test minimums are 6 for $P$ and 10 for $Q$, so reassignment satisfies $P$ alone within 8 IDs.

#### V-D3 Handoff Removal

Across 42 single-direction deletions ($7\times 6$), PTOAS’s self-coverage checked its static IR dependence list and missed five loop-carried Fixpipe-to-matrix deletions (37/42 rejected), whereas its reference gate checked reference anchor orderings (42/42). Independently, AccelSync flagged unordered conflicts on all 42/42 (unknown single-kernel), local replay caught 35 guard failures, and relative replay verified 42/42 unsafe witnesses (including seven matrix-to-load read-token changes with equal final tokens).

#### V-D4 Cross-Core Pipelining

Releasing a buffer slot lets a later tile reuse it immediately, overlapping matrix multiply and vector epilogue across 512 tiles of $16\times 16$ elements on 910B3 (four width-16 reductions/tile). The hand-scheduled serial kernel waits after each tile, whereas the pipeline waits just before reusing a slot two tiles later. After serial replay we project extra round trips, match events by tile and effect into serial order $P$, recheck completion and read tokens, and verify $P$’s cover in $Q$ (Corollary 1). Because Table II serializes counters (Section II-C), Lean proved per-slot release-before-reuse, two-credit bounds, and drainage for any trip count.

With auto-sync off, interleaved runs of both serial copies and the pipeline matched. At fixed allocation, speedup reached $2.53\times$ on device and $2.34\times$ on stream ($2.48$–$2.61\times$ and $2.29$–$2.40\times$ across blocks, Table XI), or $2.29\times$ over the unproved single-slot baseline. Replay caught both faults (bank wait changed 5/30 runs; release changed 20/30), and a separate model caught a third signal on a two-credit channel.

TABLE XI: Pipelining Matrix Multiplication and Its Vector Epilogue on Ascend 910B3

|                                       |                         | **Speedup**  |              |
| ------------------------------------- | ----------------------- | ------------ | ------------ |
| **Schedule Comparison**               | **Device Latency (µs)** | **Device**   | **Stream**   |
| **Dual-slot serial $\to$ pipeline^∗** | **890$\to$355**         | $2.53\times$ | $2.34\times$ |
| Single-slot $\to$ dual-bank           | 806$\to$676             | $1.20\times$ | $1.18\times$ |
| Single-slot $\to$ pipeline            | 805$\to$352             | $2.29\times$ | $2.14\times$ |

^∗Checked against projected serial order at fixed allocation; other baselines use one bank and one buffer slot. Latencies are warm medians. Speedup is the geometric mean of $\sqrt{r_{1}r_{2}}/c$ over block medians $r_{1},r_{2}$ (refs.) and $c$ (54 device, 216 stream runs).

TABLE XII: Lean Proof Checking for 27 Kernel Pairs

| **Kernel Family**                                             | **Proved** | **Events**   | **Check (s)** | **Recheck (s)** |
| ------------------------------------------------------------- | ---------- | ------------ | ------------- | --------------- |
| _Consumer-output equality under padding (900 s per instance)_ |            |              |               |                 |
| Padding, 910B3                                                | 5/5        | 83–622       | 5–35          | 158–179         |
| Padding, 950PR                                                | 15/15      | 83–1,071     | 6–63          | 149–201         |
| _Projected full-state preservation (900 s, ^∗300 s)_          |            |              |               |                 |
| Decode proj.                                                  | 3/3        | 1,014        | 49–76         | 167–197         |
| Prefill proj.                                                 | 2/2        | 4,726        | 280–348       | 270–377         |
| Large prefill                                                 | 1/1        | 7,089        | 435           | 337             |
| Output, 950PR^∗                                               | 0/1        | 28,358       | Timeout       | –               |
| **Completed proofs**                                          | **26/27**  | **83–7,089** | **5–435**     | **149–377**     |

Check covers elaboration, reduction, and axioms; Recheck uses a fresh Lean process. Rust and Lean built identical covers on all 27 pairs; separate proofs cover fused reduction (Section V-A), credits (Section V-D4), and DeepSeek V4. ^∗Split single-threaded (39,325 edges, 300 s, 12.2 GiB peak) after unsplit memory limit.

#### V-D5 Proof Coverage and Trust

For the 20/314 projections blocked by padding, Lean proved selected outputs agree for any readable padding (14 skip the tail; 6 discard extra lanes).

Lean 4 universally proved Proposition 1, Lemmas 1 and 2, and Theorems 1–4 (leaving hardware lifting, projection, and in-flight wait swaps as assumptions), while concrete pairs were checked individually (Table XII) and we trust the Rust verifier. The 20 padding proofs took 540 s to check and 3,413 s to recheck, and 6/7 relaxed projections passed (one timed out; Table XII). Lean 4 induction also proved the pipeline invariants above and $I^{+}=C^{+}$ for any DeepSeek V4 output-layer trip count (fixed accesses, control flow, unit signals, $X=\varnothing$); Rust reuse ($C$, Fig. 6) took milliseconds, keeping Lean offline.

Checking relies on frontend accuracy. Injecting 20 specification faults into lowered graphs left verdicts unchanged in 8, gave unknown in 8, and let the producer and verifier accept 4 invalid edits (two hidden aliases, a split flag channel, an inflated credit limit); separate address, signal-site, and capacity audits caught all four. Overall, relative checks catch reversals, three-stage DMA separates source reuse from visibility, and reference reuse cuts batch cost while raising singleton time.

## VI Related Work

Prior work targets single-kernel races, equivalence, translation validation, or sparse orders; AccelSync unifies conflict direction, three-stage DMA, and sparse certificates.

_Race detection and order preservation._ Memory models and pipeline checkers [18, 19] formalize decoupled machines [20], while DMA and GPU checkers [21, 5, 22, 23, 15] flag single-kernel races (e.g., TensorRace [23] checks static GPU races). AccelSync checks dependence preservation [6] across rewrites, separating source release from visibility.

_Functional equivalence._ AccelSync uses the original kernel as its specification; computation changes need separate proofs. Revolta [24] models TMA read waits for math-spec equivalence via canonicalization or Lean, not cross-rewrite conflict order. LePallas [25] separates TPU races from JAX equivalence, SentryWard [17] checks single-kernel PTX lifetimes and optional PyTorch equivalence without rewrite certificates, and Exo-GPU [26] checks parallel against sequential code.

_Translation validation._ AccelSync validates multi-schedule rewrites while letting synchronization paths vary; compilers insert barriers [27, 28], and PTOAS [4] compares allocators on fixed sequences. PolyCheck [29] checks dependences from a reference run on affine loops; AccelSync extends this to asynchronous DMA and reusable signals. Classical validators [30, 31, 32], Alive2 [33] (sequential IR refinement), and satisfiability-based or static-schedule validators [34, 35] omit three-stage DMA; FlowCert [36] checks reconfigurable-array dataflow with fractional permissions, not conflict certificates.

_Sparse orders._ Commutativity [10, 37] justifies swaps, and like replay tracing [38] we omit implied orders; AccelSync extends MSCCLang’s [11] reader–writer tracking to DMA stages, signals, and exclusive reads.

Porting AccelSync to Trainium [3] or TPU semaphores [25] needs a frontend and profile meeting Sections III–IV, excluding implicit coherence and dynamic control.

## VII Conclusion

We presented AccelSync, a verifier for synchronization within kernels and across rewrites. Checking conflict directions exposes race-free reversals; separating DMA source release from visibility distinguishes safe overlap from stale reads; and reusable covers verify matched rewrites.

Two hardware–software lessons follow. Blackwell PTX 9.0 lets producers reuse a source before visibility, and fewer handoffs can raise static nonoverlapping slot minimums (6 to 10 IDs in one Qwen direction). For each DMA wait, the ISA should specify source reusability and which threads see the write. With fixed matches, compilers can size each direction’s ID pool for peak live handoffs. Loop induction and wait binding remain future work; artifacts will be public upon publication.

## References

[1] Huawei Ascend, “Basic architecture,” CANN 8.5.0 Ascend C Operator Development Guide, 2026, Accessed: Dec. 14, 2026. [Online]. Available: `https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html`
[2] NVIDIA, “Parallel Thread Execution ISA version 9.0,” CUDA Toolkit 13.0 Documentation, 2025, Accessed: Dec. 14, 2026. [Online]. Available: `https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html`
[3] Amazon Web Services, “Introduction to direct memory access (DMA) with NKI,” AWS Neuron Documentation v2.31.1, 2026, Accessed: Dec. 14, 2026. [Online]. Available: `https://awsdocs-neuron.readthedocs-hosted.com/en/v2.31.1/nki/get-started/about/nki-dma-overview.html`
[4] PTOAS Contributors, “PTOAS: PTO assembler & optimizer,” Release v0.81, Commit 7f0a26e0, 2026, Accessed: Dec. 14, 2026. [Online]. Available: `https://github.com/hw-native-sys/PTOAS/releases/tag/v0.81`
[5] A. Betts, N. Chong, A. F. Donaldson, S. Qadeer, and P. Thomson, “GPUVerify: A verifier for GPU kernels,” in _Proc. ACM OOPSLA_, 2012, pp. 113–132.
[6] D. F. Bacon, S. L. Graham, and O. J. Sharp, “Compiler transformations for high-performance computing,” _ACM Comput. Surv._, vol. 26, no. 4, pp. 345–420, 1994.
[7] L. de Moura and S. Ullrich, “The Lean 4 theorem prover and programming language,” in _Proc. CADE_, ser. LNCS, vol. 12699, 2021, pp. 625–635.
[8] Huawei Ascend, “SetFlag/WaitFlag(ISASI),” CANN 8.5.0 Ascend C API Documentation, 2026, Accessed: Dec. 14, 2026. [Online]. Available: `https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/850/API/ascendcopapi/atlasascendc_api_07_0270.html`
[9] Huawei Ascend, “Mutex(ISASI),” CANN 9.1.0 Ascend C API Documentation, 2026, Accessed: Dec. 14, 2026. [Online]. Available: `https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/sync_control/intra_core_sync/Mutex_ISASI.md`
[10] A. Mazurkiewicz, “Trace theory,” in _Petri Nets: Applications and Relationships to Other Models of Concurrency_, ser. LNCS. Berlin, Heidelberg: Springer, 1987, vol. 255, pp. 278–324.
[11] M. Cowan, S. Maleki, M. Musuvathi, O. Saarikivi, and Y. Xiong, “MSCCLang: Microsoft collective communication language,” in _Proc. ACM ASPLOS_, vol. 2, 2023, pp. 502–514.
[12] A. V. Aho, M. R. Garey, and J. D. Ullman, “The transitive reduction of a directed graph,” _SIAM J. Comput._, vol. 1, no. 2, pp. 131–137, 1972.
[13] A. Zeller and R. Hildebrandt, “Simplifying and isolating failure-inducing input,” _IEEE Trans. Softw. Eng._, vol. 28, no. 2, pp. 183–200, Feb. 2002.
[14] MultiKernelBench Contributors, “MultiKernelBench: A multi-platform benchmark for kernel generation,” 2025, Accessed: Dec. 14, 2026. [Online]. Available: `https://github.com/wzzll123/MultiKernelBench`
[15] Huawei Technologies Co., Ltd. and Contributors, “MindStudio Sanitizer (msSanitizer): Ascend AI operator exception check tool,” Commit 68678c0, 2026, Accessed: Dec. 14, 2026. [Online]. Available: `https://github.com/Ascend/mssanitizer`
[16] V. Thakkar _et al._, “CUTLASS,” Version 3.0.0, 2023, Accessed: Dec. 14, 2026. [Online]. Available: `https://github.com/NVIDIA/cutlass/tree/v3.0.0`
[17] M. Wu _et al._, “SentryWard: Formal verification of warp-specialized GPU kernels,” arXiv:2611.33817, 2026.
[18] D. Lustig, S. Sahasrabuddhe, and O. Giroux, “A formal analysis of the NVIDIA PTX memory consistency model,” in _Proc. ACM ASPLOS_, 2019, pp. 257–270.
[19] D. Lustig, M. Pellauer, and M. Martonosi, “PipeCheck: Specifying and verifying microarchitectural enforcement of memory consistency models,” in _Proc. IEEE/ACM MICRO_, 2014, pp. 635–646.
[20] J. E. Smith, “Decoupled access/execute computer architectures,” _ACM Trans. Comput. Syst._, vol. 2, no. 4, pp. 289–308, 1984.
[21] A. F. Donaldson, D. Kroening, and P. Rümmer, “Automatic analysis of DMA races using model checking and $k$-induction,” _Formal Methods Syst. Des._, vol. 39, no. 1, pp. 83–113, 2011.
[22] T. Cogumbreiro, J. Lange, D. L. Z. Rong, and H. Zicarelli, “Checking data-race freedom of GPU kernels, compositionally,” in _Proc. CAV, Part I_, ser. LNCS, vol. 12759, 2021, pp. 403–426.
[23] G. Yang, Y. Rong, W. Qiang, and R. Gu, “TensorRace: Verifying data-race freedom of modern GPU kernels,” arXiv:2612.03145, 2026.
[24] F. Costa _et al._, “Revolta: A multi-ISA framework for verifying machine learning kernels,” arXiv:2612.14258, 2026.
[25] T. Liu, Z. Wang, S. Liu, Y. Duan, C. He, and L. Liu, “LePallas: Lean-assisted formal verification of TPU Pallas kernels,” arXiv:2612.14168, 2026.
[26] D. Z. Akeley, Y. Ikarashi, and J. Ragan-Kelley, “Exo-GPU: Safe, imperative, user-schedulable programming for tensor cores,” arXiv:2609.16389, 2026.
[27] A. Darte and R. Schreiber, “A linear-time algorithm for optimal barrier placement,” in _Proc. ACM PPoPP_, 2005, pp. 26–35.
[28] Huawei Ascend, “AscendNPU IR: Auto-Sync,” Commit 550fe198, 2026, Accessed: Dec. 14, 2026. [Online]. Available: `https://github.com/Ascend/AscendNPU-IR`
[29] W. Bao, S. Krishnamoorthy, L.-N. Pouchet, F. Rastello, and P. Sadayappan, “PolyCheck: Dynamic verification of iteration space transformations on affine programs,” in _Proc. ACM POPL_, 2016, pp. 539–554.
[30] A. Pnueli, M. Siegel, and E. Singerman, “Translation validation,” in _Proc. TACAS_, ser. LNCS, vol. 1384, 1998, pp. 151–166.
[31] G. C. Necula, “Translation validation for an optimizing compiler,” in _Proc. ACM PLDI_, 2000, pp. 83–94.
[32] J.-B. Tristan and X. Leroy, “Formal verification of translation validators: A case study on instruction scheduling optimizations,” in _Proc. ACM POPL_, 2008, pp. 17–27.
[33] N. P. Lopes, J. Lee, C.-K. Hur, Z. Liu, and J. Regehr, “Alive2: Bounded translation validation for LLVM,” in _Proc. ACM PLDI_, 2021, pp. 65–79.
[34] S. Bang, S. Nam, I. Chun, H. Y. Jhoo, and J. Lee, “SMT-based translation validation for machine learning compiler,” in _Proc. CAV_, ser. LNCS, vol. 13372, 2022, pp. 386–407.
[35] J. Melchert, C. Terrill, Á. R. Perez-Lopez, C. Barrett, and P. Raina, “Automated translation validation of a compiler for statically scheduled accelerators,” in _Proc. FMCAD_, 2025, pp. 198–208.
[36] Z. Lin, J. Gancher, and B. Parno, “FlowCert: Translation validation for asynchronous dataflow via dynamic fractional permissions,” _Proc. ACM Program. Lang._, vol. 8, no. OOPSLA2, pp. 289:1–289:28, 2024.
[37] R. J. Lipton, “Reduction: A method of proving properties of parallel programs,” _Commun. ACM_, vol. 18, no. 12, pp. 717–721, 1975.
[38] R. H. B. Netzer, “Optimal tracing and replay for debugging shared-memory parallel programs,” in _Proc. ACM/ONR PADD_, 1993, pp. 1–11.

|     | **Hangcheng An** is working toward the Ph.D. degree in computer science and technology at the School of Computer Science and Engineering, Beihang University, Beijing, China. His research interests include operator development and optimization for heterogeneous AI chips, fully homomorphic encryption (FHE) compilation, and formal verification for accelerator systems. |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |

|     | **Rui Wang** (Senior Member, IEEE) is an Associate Professor with the School of Computer Science and Engineering, Beihang University, Beijing, China. His research interests include intelligent chips and system software, deep learning compiler optimization for large models, and operator development and optimization for heterogeneous AI chips. |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
