# Predictive Data Race Detection for GPUs

> **Paper metadata**
>
> - **Authors:** Sagnik Dey, Mayant Mukul, Parth Sharma, Swarnendu Biswas
> - **Published:** 2021-11-24
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2111.12478v1`
> - **Source URL:** https://arxiv.org/abs/2111.12478v1
> - **Edition:** arxiv:2111.12478v1
> - **Ingest source:** `README/Papers/pdfs/2021-dey-predictive-data-race-detection-gpus.pdf`
> - **PDF SHA-256:** `926922b1b431c08879c767d6855489eae72ad895cb77035f9fed4d7743817ed5`
> - **HTML SHA-256:** `b3dfec2b1d1795fdea05f227aa7568b14fee2c14f72a200cb8eee554a0798cd9`
> - **Evidence Digest:** `c2b737c1cbe9f30fee9eb5a08227b24b8a9b36ae9321835ed890168e2291bda3`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

1

Conference: ACM SIGPLAN Conference on Programming Language Design and Implementation; June 20–24, 2022; San Diego, CA, USA

## Abstract.

The high degree of parallelism and relatively complicated synchronization mechanisms in GPUs make writing correct kernels difficult. Data races pose one such concurrency correctness challenge, and therefore, effective methods of detecting as many data races as possible are required.

Predictive partial order relations for CPU programs aim to expose data races that can be hidden during a dynamic execution. Existing predictive partial orders cannot be naïvely applied to analyze GPU kernels because of the differences in programming models. This work proposes _GWCP_, a predictive partial order for data race detection of GPU kernels. GWCP extends a sound and precise relation called weak-causally-precedes (WCP) proposed in the context of multithreaded shared memory CPU programs to GPU kernels. GWCP takes into account the GPU thread hierarchy and different synchronization semantics such as barrier synchronization and scoped atomics and locks.

We implement a tool called PreDataR that tracks the GWCP relation using binary instrumentation. PreDataR includes three optimizations and a novel vector clock compression scheme that are readily applicable to other partial order based analyses. Our evaluation with several microbenchmarks and benchmarks shows that PreDataR has better data race coverage compared to prior techniques at practical run-time overheads.

###### Keywords:

CUDA, concurrency errors, data races, debugging

## 1. Introduction

Recent GPU architectures have evolved from supporting bulk-synchronous applications to allowing fine-grained inter-thread communication (Lustig et al., 2019; Kamath et al., 2020; Kamath and Basu, 2021). Current synchronization mechanisms in CUDA are arguably more varied and complicated to use correctly than synchronization on CPUs. Programmers use involved mechanisms composed of barriers, fences, and atomic operations, augmented with scope qualifiers, to protect concurrent accesses to shared variables (NVIDIA, 2021a). The rapidly evolving GPU architecture and the involved synchronization schemes in GPUs introduce concurrency challenges in writing correct but efficient programs. Concurrency errors, such as data races, give rise to undesired nondeterminism that can lead to incorrect output or program crashes and make debugging difficult (Lu et al., 2008; Godefroid and Nagappan, 2008; Flanagan and Freund, 2010; Kasikci et al., 2012). A _data race_ in a GPU kernel involves concurrent accesses to the same global or shared GPU memory location with incorrect synchronization, such that both the accesses are not atomic (Footnote 1: Atomic operations on shared memory accesses do not guarantee atomicity to regular stores to the same address.), and at least one access is a write. Several techniques have been proposed to detect data races in shared and global GPU memory (Peng et al., 2018; Eizenberg et al., 2017; Zheng et al., 2014; Zheng et al., 2011; Kamath et al., 2020; Li et al., 2017; Li et al., 2014; Holey et al., 2013; Kamath and Basu, 2021).

##### The problem

Data races are hard to reproduce and debug as they may only manifest non-deterministically with specific thread interleavings and inputs. Therefore, it is desirable to detect as many data races as possible by observing only a few (ideally one) executions. However, rapidly evolving GPU architecture and programming models complicate reasoning about potential concurrency bugs, tripping up even state-of-the-art dynamic race detectors (Kamath et al., 2020; Eizenberg et al., 2017; Peng et al., 2018).

There has been a spurt of work on _predictive_ data race detection for CPU programs (Roemer et al., 2018; Roemer et al., 2020; Kini et al., 2017; Smaragdakis et al., 2012; Mathur et al., 2018; Mathur et al., 2021; Genç et al., 2019; Huang et al., 2014; Huang and Rajagopalan, 2016). Predictive techniques observe one dynamic program execution and use partial order relations to reason about valid alternate ordering among accesses to shared variables. A _predictable_ race manifests when the events during the execution of a program can be reordered to make unsynchronized memory accesses to shared data variables happen next to each other. Dynamic predictive techniques are useful because they can scale to large programs and are sound (i.e., reports true data races). Techniques that track the happens-before (HB) relation have limited predictability, since the number of races detected is impacted by spurious ordering among concurrent events. Most existing dynamic data race detectors for GPUs are not predictive (Boyer et al., 2008; Zheng et al., 2011; Zheng et al., 2014; Eizenberg et al., 2017; Peng et al., 2018; Holey et al., 2013; Li et al., 2017; Li et al., 2014; Kamath and Basu, 2021), i.e., they do not reason about data races in other possible interleavings. The ScoRD race detector (Kamath et al., 2020) uses lockset analysis (Savage et al., 1997) and therefore has limited predictive capabilities but misses some classes of predictable data races (Section 3).

##### Our approach

This work explores predictive dynamic race detection for GPUs. Predictive partial order relations for GPU kernels need to encode the programming and execution model semantics, which a direct port of CPU partial orders will fail to do. This paper proposes a predictive partial order relation, _GWCP_, for race detection on GPUs. GWCP is based on a sound (has no false positives) and complete (finds all races given constraints) partial order relation called weak-causally-precedes (WCP) (Kini et al., 2017) proposed for multithreaded CPU programs. GWCP builds on WCP to correctly account for modern GPU capabilities and execution semantics.

We implement _PreDataR_, a dynamic analysis that tracks the GWCP relation using vector clocks for CUDA programs. Using vector clocks for GPU kernels can lead to prohibitive run time and memory overheads (Eizenberg et al., 2017). The proposed version of PreDataR includes several key optimizations to help keep the overheads low in commonly occuring patterns by exploiting redundancies in per-thread vector clocks. PreDataR includes a flexible vector clock compression scheme that is effective in the presence of new scheduling features on NVIDIA GPUs (Corporation, 2017). We evaluate PreDataR against state-of-the-art dynamic data race detectors for GPUs like Barracuda (Eizenberg et al., 2017), ScoRD (Kamath et al., 2020), and iGUARD (Kamath and Basu, 2021). Our evaluation shows that while prior work can both miss data races and raise false alarms, PreDataR provides better data race coverage with no false positives. This work is the first to explore predictive data race detection for GPU programs to the best of our knowledge.

##### Contributions

This paper makes the following contributions.

- •

it explores predictive partial orders for high-coverage data race detection on GPUs

- **–**

we show that existing race detectors either miss or report false data races with several examples;

- **–**

the proposed GWCP relation correctly accounts for the GPU thread hierarchy and different synchronization mechanisms to report true races;

- •

a general vector clock compression scheme for per-thread vector clocks exploiting thread hierarchy redundancies and applicable to all vector clock based analyses

- •

comparison of PreDataR with state-of-the-art techniques to show improved race coverage at practical overheads

- •

an implementation of Barracuda that has been upgraded to deal with modern semantics such as warp-level barriers, intra warp races and scoped atomics

## 2. Background and Related Work

The presentation assumes NVIDIA GPUs and the CUDA programming model. However, the ideas presented should work with other GPU programming models like OpenCL (Stone et al., 2010).

⬇

1 `__global__`**void**`kernel``(`**int**`*``data``)``{`

2 `data``[``threadIdx``.``x``]``=``2;`

3 `data``[1``-``threadIdx``.``x``]``=``1;`

4 `}`

5 **int**`main``(`**void**`)``{`

6 **int**`*``d_data``;`

7 `cudaMalloc``(&``d_data``,``2``*`**sizeof**`(`**int**`));`

8 `kernel``<<<1,2>>>``(``d_data``);`

9 **return**`0;`

10 `}`

Figure 1. A race exposed only with ITS. Lines 2 and 3 do not race with lockstep execution.

### 2.1. CUDA Programming Model

Compute Unified Device Architecture (CUDA) is a parallel programming model to accelerate GPU programs (_kernels_) on NVIDIA GPUs (NVIDIA, 2021a). A CPU (_host_) driver program allocates resources, specifies the hierarchy of threads to be used (_grid_) and launches the kernel on the GPU. A grid consists of a 1/2/3-dimensional collection of _thread blocks_, and a block is a 1/2/3-dimensional collection of CUDA threads. A _warp_ is the unit of execution on NVIDIA GPUs, typically 32 CUDA threads form a warp. All the threads in a warp execute the same program statement in lockstep on the SIMD hardware for pre-Volta architectures. From Volta onward, every thread within a warp has its own Program Counter (PC) and call stacks, relaxing the lockstep rule from older architectures, a feature known as _Independent Thread Scheduling_ (ITS) (Corporation, 2017).

CUDA supports barriers (e.g., `__syncthreads()`), atomic read-modify-write instructions (e.g., `atomicCAS()`), and memory fence instructions (e.g., `__threadfence()`) for synchronization. For atomics and fences, CUDA exposes three scope qualifiers: block, device, and system, to limit data communication to a subset of relevant threads for better performance. CUDA does not provide device-wide barriers and provides no standard method for interblock synchronization. CUDA also does not yet expose lock APIs for synchronization, although there are acquire/release PTX instructions (NVIDIA, 2021a). Therefore, programmers often implement ad-hoc lock operations in CUDA: an atomic compare-and-swap followed by a fence is considered a lock acquire, and an atomic exchange preceded by a fence is considered a lock release.

⬇

1 `__global__`**void**`intrawarp``(`**unsigned**`*``data``)``{`

2 `data``[0]``=``threadIdx``.``x``;`

3 `}`

4 `__global__`**void**`interblk_scope``(`**unsigned**`*``data``)``{`

5 `atomicExch_block``(``data``,``threadIdx``.``x``);`

6 `}`

Figure 2. Kernel `intrawarp` has races with multiple threads per block. Kernel `interblk_scope` has a data race due to insufficient (i.e., only block-level) scope when invoked with a grid of more than one block.

Intrawarp races occur when threads from the same warp write to the same memory location. While lockstep execution implies two instructions executed by a warp cannot race, we consider synchronization-free intrawarp communication as a data race due to ITS (Peng et al., 2018) (e.g., Figure 1). Interwarp races arise when the threads are from different warps. Incorrect usage of scopes with atomics, fences, and locks also lead to data races (Kamath et al., 2020). Figure 2 shows an intrawarp data race and a race due to insufficient scope. We ignore inter-kernel data races in this work.

### 2.2. Dynamic Detection of Data Races

In the following, we discuss state-of-the-art techniques for dynamic data race detection on GPUs.

_Barracuda_ (Eizenberg et al., 2017) checks whether concurrent accesses from different threads are separated by the _happens-before_ (HB) (Lamport, 1978) relation extended with GPU execution semantics. The HB relation is a partial order defined over the events in a dynamic kernel trace $\alpha$. Given two events $a,b\in\alpha$ such that $a$ is before $b$ in the trace (denoted by $a<^{\alpha}_{tr}b$), event $a$ happens before (i.e., is ordered with) event $b$ if (i) $a$ and $b$ are performed by the same thread (intra-thread order), (ii) $a$ is part of a warp that executes before $b$’s warp (interwarp order), (iii) $a$ or $b$ is a barrier, or a barrier separates $a$ and $b$, or (iv) $a$ and $b$ access the same synchronization variable where $a$ is a release and $b$ is an acquire operation, and both operations are either at the block scope within the same thread block or at least one operation is at the global scope (inter-thread synchronization). A data race occurs when $a$ and $b$ access the same location, one of the accesses is a write, the operations are not both atomic, and neither $a$ nor $b$ happen before each other.

We refer to the partial order used in Barracuda as _scoped HB_ in future discussions.

Barracuda pushes operations executed on the GPU to a queue shared with the host, and the host consumes the operations and runs the race detection logic. Barracuda tracks intrawarp races by taking the join of all vector clocks currently active in the warp after every instruction. Barracuda considers scopes in only fence operations and ignores scopes in other synchronization operations such as atomics and locks.

_CURD_ (Peng et al., 2018) speeds up race detection when the synchronization in the kernel only involves barriers. CURD identifies such kernels using static analysis and uses compiler instrumentation to track the read and write accesses in synchronization-free regions (Footnote 2: An SFR is a sequence of non-synchronization instructions executed by a thread, delimited by synchronization operations (e.g., atomics and barriers).). CURD intersects read and write sets _on_ the GPU to check for data races. We focus on Barracuda in this work since CURD does not aim to improve race coverage over Barracuda.

_ScoRD_ (Kamath et al., 2020) uses lockset analysis to identify scoped races induced due to misuse of lock-based critical sections. Lockset-based algorithms assume a consistent locking discipline for accessing shared variables (Savage et al., 1997), a condition difficult to enforce due to ad-hoc lock implementations. Since lockset analysis cannot detect data races in kernels that use only atomics or barriers for synchronization (Zheng et al., 2011; Peng et al., 2018), ScoRD extends the HB mechanism to detect scoped races due to barriers and atomics. ScoRD proposes hardware extensions for efficient race detection. To keep the hardware overhead bounded, ScoRD maintains metadata for every 4 B of global memory and only stores metadata for recent accesses, leading to both missed and false races. Furthermore, ScoRD maintains metadata at the warp granularity and does not detect intrawarp races.

In recent work, _iGUARD_ (Kamath and Basu, 2021) addresses the shortcomings of ScoRD by using binary instrumentation instead of hardware extensions. iGUARD achieves good performance by moving all race detection logic to the GPU and uses Unified Shared Memory for maintaining metadata. Besides supporting ITS, the core analysis in iGUARD is largely similar to ScoRD.

The ITS mechanism necessitates a thread-level analysis rather than a warp-level analysis. Both Barracuda and ScoRD fail to detect the race in Figure 1; Barracuda models lockstep execution within a warp and ScoRD maintains metadata at warp granularity. ITS also makes it challenging to design metadata compression schemes (Eizenberg et al., 2017) which rely on per-thread vector clock entries being the same for _all_ threads in a warp as individual threads can now synchronize with each other.

## 3. Predictive Data Race Detection

**Event**

⬇

`e1`

`e2`

`e3`

`e4`

`e5`

`e6`

`e7`

`e8`

**Thread 1**

⬇

`wr``(``x``)`

`acq``(``l``)`

`wr``(``y``)`

`rel``(``l``)`

**Thread 2**

⬇

`acq``(``l``)`

`wr``(``x``)`

`wr``(``y``)`

`rel``(``l``)`

Figure 3. An example of a predictable race detected by WCP but not by HB (reproduced from the WCP paper (Kini et al., 2017)).

Given the non-deterministic nature of reproducing data races and the high cost in subsequent debugging (Lu et al., 2008; Godefroid and Nagappan, 2008; Kasikci et al., 2012), researchers have explored ways to improve race detection coverage for CPU programs (i.e., detect as many true races as possible). A few techniques randomize the thread scheduler and perturb the execution to explore different valid interleavings to maximize detecting races that can occur across schedules (Burckhardt et al., 2010; Eslamimehr and Palsberg, 2014; Sen, 2008). Predictive race detection techniques observe one dynamic program execution and aim to detect data races that can occur in other _correct_ reorderings of memory accesses. A necessary criterion to ensure correct reorderings of a trace is to maintain write-to-read orders so that the new interleaving explores the same code branches (Roemer et al., 2020; Roemer et al., 2018). Predictive techniques for CPU programs use partial order relations that are weaker than HB to reconstruct valid memory reorderings and have shown promise in detecting more data races in real-world applications (Roemer et al., 2018; Kini et al., 2017; Roemer et al., 2020; Smaragdakis et al., 2012; Huang and Rajagopalan, 2016; Huang et al., 2014; Luo et al., 2018; Pavlogiannis, 2019; Genç et al., 2019; Mathur et al., 2021).

**Event**

⬇

`e1`

`e2`

`e3`

**Thread 1**

⬇

`wr``(``x``)`

`threadfence`

**Thread 2**

⬇

`wr``(``x``)`

Figure 4. The interleaving is not racy if the accesses are from the same block, but indicates a predictable race missed by ScoRD.

### 3.1. Predictive Power of Prior Work

We now discuss the limitations of Barracuda and ScoRD for predictive race detection of CUDA kernels. Consider the interleaving shown in Figure 3, where the composition of synchronization order (via the sequence of release and acquire calls) and per-thread program order (e1$\to$e4$\to$e5$\to$e6) establish an ordering between the events e1 and e6. Techniques like Barracuda that use the HB relation will not report the predictable race between e1 and e6. The dynamic interleaving of instructions during an execution does not impact the race coverage of lockset algorithms. Lockset analysis reports a data race since the lockset at e6 contains the lock l, whereas the lockset at e1 is empty. This allows ScoRD to detect the race successfully. To avoid false positives, ScoRD omits lockset analysis if no locks were held during the previous and current memory accesses, which leads to ScoRD missing predictable races. In Figure 4, both accesses are unprotected. Therefore, ScoRD performs only fence-based analysis, which cannot detect the potential race on x. We verified that on _forcing_ the racy interleaving through delays, ScoRD can detect the race. We have also verified that using a lock to protect one of the accesses but not the other will also allow ScoRD to detect the potential race via locksets.

### 3.2. Predictive Partial Orders

Several partial order relations weaker than HB have been proposed for predictive data race detection on CPUs (e.g., causally-precedes (CP) (Smaragdakis et al., 2012), weak-causally-precedes (WCP) (Kini et al., 2017), schedulable-happens-before (SHB) (Mathur et al., 2018), strong-dependently-precedes (SDP) (Genç et al., 2019), doesn’t-commute (DC) (Roemer et al., 2018), M2 (Pavlogiannis, 2019), weak-doesn’t-commute (WDC) (Roemer et al., 2020)), and sync-preserving races (SyncP) (Mathur et al., 2021). This work uses the WCP relation as the baseline and extends it to the GPU programming model. We ignore other partial order relations like CP and M2 since they are expensive to track (Jake Roemer and Michael D. Bond, 2019). Recent work has shown the SHB relation to be imprecise (Mathur et al., 2021). Even though DC and WDC can potentially find more data races than WCP, the relations can report false positives and require additional “vindication” analysis to prune the false races. Recent work on sync-preserving-races (Mathur et al., 2021) show interleavings where WCP may miss reporting predictable races. However, WCP can re-order critical sections while SyncP cannot and hence miss races, which can be a limitation in GPU kernels with massive parallelism.

##### WCP

The key insight in WCP (Kini et al., 2017) is that release-to-acquire ordering of conflicting critical sections is conservative and can be further relaxed based on the order of events _within_ critical sections. WCP only orders the release of the first critical section to the conflicting event of the second critical section. Given a trace $\alpha$ of events in a multithreaded execution, $<_{\textrm{WCP}}^{\alpha}$ is the smallest relation that satisfies the following conditions.

1. (i)

For a release event $r$ on lock $l$ and a read/write event $e$ on memory location $x$ in a critical section on the same lock with $r<^{\alpha}_{tr}e$ (i.e., $r$ is ordered before $e$ in $\alpha$), if the critical section of $r$ contains an event conflicting with $e$, then $r$ is WCP-ordered with $e$. 2. (ii)

For two release events $r_{1}$ and $r_{2}$ on lock $l$ with $r_{1}<^{\alpha}_{tr}r_{2}$, if the critical sections corresponding to $r_{1}$ and $r_{2}$ contain WCP-ordered events, then $r_{1}$ is ordered before $r_{2}$ via WCP. 3. (iii)

WCP composes with the happens-before (HB) order. That is, $<_{\textrm{WCP}}^{\alpha}=(<_{\textrm{WCP}}^{\alpha}\circ\leq_{\textrm{HB}}^{\alpha})=(\leq_{\textrm{HB}}^{\alpha}\circ<_{\textrm{WCP}}^{\alpha})$.

The relation $\leq^{\alpha}_{\textrm{WCP}}=(<_{\textrm{WCP}}^{\alpha}\cup\leq_{\textrm{TO}}^{\alpha})$, where $\leq_{\textrm{TO}}^{\alpha}$ is the program order, is defined to be the WCP partial order.

Figure 3 shows a predictable race on `x`, via the interleaving e5$\to$e1$\to$e6, that is detected by WCP. However, HB orders releases to acquires on the same lock and composes with program order leading to e1$\leq_{\textrm{TO}}$e4$\leq_{\textrm{HB}}$e5$\leq_{\textrm{TO}}$e6, hiding the race. With WCP, only the release operation e4 is ordered before the conflicting access at e7 by rule (i).

However, the WCP relation always reports true data races (or results in a deadlock), which is a desirable trait not to waste developer time and effort (Marino et al., 2009). Furthermore, WCP can also be efficiently implemented compared to other partial order relations. These properties make WCP an attractive candidate for implementing a predictive race analysis for GPU kernels.

## 4. Extending WCP to GPU Programs

Directly applying predictive partial orders for CPUs, such as WCP, does not work on GPUs. In the following, we discuss the challenges in encoding GPU synchronization semantics in a partial order. We ignore modeling lockstep execution since it is not guaranteed in newer GPU architectures.

##### Barrier synchronization

Kernels may use scoped barriers to synchronize threads (Peng et al., 2018), and memory accesses separated by a barrier can never race. A predictive partial order must explicitly order such accesses to avoid false positives.

##### Scoped atomics

Atomic operations on a CPU do not race, but atomic operations that are insufficiently scoped _can_ race on a GPU. A predictive partial order for GPUs should encode the notion of scopes for atomics and should not order two insufficiently scoped atomic accesses to a memory location.

##### Scoped locks

Scoped atomics or fences constitute _scoped_ locks. Two locks _overlap_ in scope if either one of them is device-scoped or threads from the same block hold both the locks. Mutual exclusion is not guaranteed for non-overlapping critical sections. A predictive partial order for GPUs should not order non-overlapping critical sections, even if they contain conflicting accesses.

###### Definition 0.

_Given a trace $\alpha$, $<\_{\textrm{GWCP }}^{\alpha}$ is the smallest relation that satisfies the following conditions._

1. (i)

_For a release event_$r$_on lock_$l$_and a read/write event_$e$_on memory location_$x$_in a critical section on the same lock with_$r<^{\alpha}_{tr}e$_, if the critical section of_$r$_contains an event conflicting with_$e$_and the scopes in these critical sections overlap, then_$r$_is ordered before_$e$_by GWCP._ 2. (ii)

_For two release events_$r_{1}$_and_$r_{2}$_on lock_$l$_with_$r_{1}<^{\alpha}_{tr}r_{2}$_, if the critical sections corresponding to_$r_{1}$_and_$r_{2}$_contain GWCP-ordered events and the scopes of these releases overlap, then_$r_{1}$_is ordered before_$r_{2}$_by GWCP._ 3. (iii)

_For a scoped barrier_$b$_covering threads_$t_{1}$_and_$t_{2}$_, if_$e_{i}$_and_$e_{i}^{\prime}$_are events on_$t_{i}$_(_$i\in\left[1,2\right]$_) such that_$e_{i}<^{\alpha}_{tr}b<^{\alpha}_{tr}e_{i}^{\prime}$_, then_$e_{1}<_{\textrm{GWCP }}^{\alpha}e_{2}^{\prime}$_and_$e_{2}<_{\textrm{GWCP }}^{\alpha}e_{1}^{\prime}$_._ 4. (iv)

_GWCP composes with scoped HB order:_$<_{\textrm{GWCP }}^{\alpha}=(<_{\textrm{GWCP }}^{\alpha}\circ\leq_{\textrm{HB}}^{\alpha})=(\leq_{\textrm{HB}}^{\alpha}\circ<_{\textrm{GWCP }}^{\alpha})$_._

_The relation $\leq^{\alpha}*{\textrm{GWCP }}=(<*{\textrm{GWCP }}^{\alpha}\cup\leq\_{\textrm{TO}}^{\alpha})$ is defined to be the *weak-causally-precedes for GPU* partial order._

GWCP respects the above requirements for ordering concurrent events on GPUs. A race is GWCP-predictable if it is exposed in a correctly reordered trace with respect to GWCP. PreDataR is sound and precise over GWCP-predictable races.

##### Example

Figure 5 shows a predictable race on e1 and e14 when T2 and T3 are from different blocks. Event e4 is ordered before e6 via rule (i), but note that e10 and e11 will not be ordered by GWCP despite being conflicting since they are of insufficient scope. Therefore, there is no ordering between e1 and e14 and the race is detected by GWCP. Barracuda fails to detect this race because it orders acquires to releases leading to the ordering e1$\to$e4$\to$e5$\to$e10$\to$e11$\to$e14. ScoRD is unable to catch the race because it omits lockset detection for empty locksets. The use of a fence instruction by the acquire at e2 leads ScoRD to not trigger a missing-fence-related race.

**Event**

⬇

`e1`

`e2`

`e3`

`e4`

`e5`

`e6`

`e7`

`e8`

`e9`

`e10`

`e11`

`e12`

`e13`

`e14`

**Blk 1,Thr 1**

⬇

`wr``(``x``)`

`acq``(``m``)`

`wr``(``y``)`

`rel``(``m``)`

**Blk 1,Thr 2**

⬇

`acq``(``m``)`

`wr``(``y``)`

`rel``(``m``)`

`acqblk``(``n``)`

`wr``(``z``)`

`relblk``(``n``)`

**Blk 2,Thr 3**

⬇

`acqblk``(``n``)`

`wr``(``z``)`

`relblk``(``n``)`

`wr``(``x``)`

Figure 5. Predictable race detected by GWCP.

### 4.1. Tracking GWCP

Algorithms 1 and 2 show the rules to track the GWCP relation via an on-the-fly dynamic analysis. We use the same notation used in the WCP work (Kini et al., 2017).

##### Metadata

The analysis maintains the following metadata.

- •

Per-thread local time $\mathbb{N}_{t}$ and vector clocks $\mathbb{P}_{t}$ and $\mathbb{H}_{t}$,

- •

Per-lock vector clocks $\mathbb{P}_{l}$ and $\mathbb{H}_{l}$ and read and write sets $R_{l}$ and $W_{l}$,

- •

Per-location read and write vector clocks $R_{x}$ and $W_{x}$,

- •

Per-thread locksets $L_{t}$,

- •

Acquire and release event queues Acq__l_(t) and Rel__l_(t),

- •

Vector clocks $\mathbb{L}_{\langle l,s\rangle,x}^{r}$ and $\mathbb{L}_{\langle l,s\rangle,x}^{w}$ per combination of $\langle$memory location, lock$\rangle$ pair, where $l$ represents the location and $s$ represents the scope.

$\mathbb{P}_{t}$ refers to the per-thread vector clock (PTVC) corresponding to the relation $<_{\textrm{GWCP }}^{\alpha}$. $\mathbb{P}_{l}$ is the corresponding lock vector clock. $\mathbb{N}_{t}$ is combined with $\mathbb{P}_{t}$ to form $\mathbb{C}_{t}$ which represents the actual logical time used to capture the GWCP relation $\leq^{\alpha}_{\textrm{GWCP }}$. $\mathbb{H}_{t}$ and $\mathbb{H}_{l}$ are per-thread and lock vector clocks for HB ordering. The happens-before ordering rules are similar to that used by Barracuda. $L_{t}$ is the lockset for the thread $t$, and tracks the set of locks currently held by $t$ along with the lock scopes. Acq__l_ and Rel__l_ queues store acquire and release events on lock variables along with the scopes.

$R_{l}$ and $W_{l}$ are read and write sets for critical sections on $l$. $R_{x}$ and $W_{x}$ represent vector clocks to track the last reader/writer thread(s) and the corresponding access times for a memory location $x$. $W_{x}$ is an epoch, which is a pair of the local time of the last accessing thread and its ID (Flanagan and Freund, 2009). $R_{x}$ and $W_{x}$ are used to check for ordering between accesses, and are updated with $\mathbb{C}_{t}$ on each access.

The lock identifier in certain data structures has been expanded from a memory value to a pair to allow GWCP to take scopes into account. The algorithm stores the scope with which a lock has been acquired. We omit the updates to $R_{l}$, $W_{l}$, and $L_{t}$ in the pseudocode to save space. $L_{t}$ is the per thread lockset and is maintained by inserting a lock into the set on aquires and removing it on a release. $R_{l}$ and $W_{l}$ are the read set and write sets for a particular thread respectively. These are updated on reads and writes by checking the current lockset and inserting into the appropriate sets. On a release, $R_{l}$ and $W_{l}$ are reset.

In Procedure `sync`, the parameter `scope` is a set of TIDs that are part of the scope of the current synchronization operation `(__syncthreads() or __syncwarp())`. $t$ is the parameter to specify the calling thread. In the `acquire` and `release` procedures, $l$ parameter is the lock variable accessed and the $s$ parameter is the aforementioned scope that specifies the scope with which the current lock variable was used.

**Algorithm 1** Tracking GWCP for sync operations

1: **procedure** sync($scope$)

2:   $joined\coloneqq joined_{HB}\coloneqq\phi$

3:   **for all** $t\in scope$ **do**

4:    $\mathbb{C}_{t}\coloneqq\mathbb{P}_{t}\{t\coloneqq\mathbb{N}_{t}\}$

5:    $joined\coloneqq joined\sqcup\mathbb{C}_{t}$

6:    $joined_{HB}\coloneqq joined_{HB}\sqcup\mathbb{H}_{t}$

7:   **for all** $t\in scope$ **do**

8:    $\mathbb{P}_{t}\coloneqq joined$

9:    $\mathbb{H}_{t}\coloneqq joined_{HB}$

10:   $\mathbb{N}_{t}\coloneqq\mathbb{N}_{t}$ + 1

11:   $\mathbb{H}_{t}\coloneqq\mathbb{H}_{t}$[$t\coloneqq$ $\mathbb{H}_{t}$($t$) + 1]

12: **procedure** acquire($t$, $l$, $s$)

13:   $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{P}_{\langle l,s\rangle}$

14:   $\mathbb{H}_{t}\coloneqq\mathbb{H}_{t}\sqcup\mathbb{H}_{\langle l,s\rangle}$

15:   **if** $s$ = DEVICE **then** $\triangleright$ Device-level lock

16:    **for all** $blk\in grid$ **do**

17:       $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{P}_{\langle l,\mathtt{blk}\rangle}$ $\triangleright$ $\mathtt{blk}$ is a block-level lock

18:       $\mathbb{H}_{t}\coloneqq\mathbb{H}_{t}\sqcup\mathbb{H}_{\langle l,\mathtt{blk}\rangle}$

19:   **else**

20:    $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{P}_{\langle l,\mathtt{DEVICE}\rangle}$

21:    $\mathbb{H}_{t}\coloneqq\mathbb{H}_{t}\sqcup\mathbb{H}_{\langle l,\mathtt{DEVICE}\rangle}$

22:   **for all** $t^{\prime}\neq t$ **do**

23:    Acq__l_($t^{\prime}$).enque$\left(\langle\mathbb{C}_{t},s\rangle\right)$

24: **procedure** release($t$, $l$, $R$, $W$, $s$)

25:   **while** Acq${}_{l}\left(t\right)$.front() $\sqsubseteq\mathbb{C}_{t}$ **do**

26:    Acq__l_($t$).deque()

27:    $\langle$VC, $scope\rangle$ $\leftarrow$ Rel__l_($t$).deque()

28:    **if** $scope$ = DEVICE **or** $scope$ = $\mathtt{blk}$ **then**

29:       $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup$ $VC$

30:   **for all** $x\in R$ **do**

31:    $\mathbb{L}_{\langle l,s\rangle,x}^{r}\coloneqq\mathbb{L}_{\langle l,s\rangle,x}^{r}\sqcup\mathbb{H}_{t}$

32:   **for all** $x\in W$ **do**

33:    $\mathbb{L}_{\langle l,s\rangle,x}^{w}\coloneqq\mathbb{L}_{\langle l,s\rangle,x}^{w}\sqcup\mathbb{H}_{t}$

34:   $\mathbb{H}_{\langle l,s\rangle}\coloneqq\mathbb{H}_{t}$

35:   $\mathbb{P}_{\langle l,s\rangle}\coloneqq\mathbb{P}_{t}$

36:   **for all** $t^{\prime}\neq t$ **do**

37:    Rel__l_($t^{\prime}$).enque($\langle\mathbb{H}_{t},s\rangle$)

38:   $\mathbb{N}_{t}\coloneqq\mathbb{N}_{t}$ + 1

39:   $\mathbb{H}_{t}\coloneqq\mathbb{H}_{t}$[$t\coloneqq$ $\mathbb{H}_{t}$($t$) + 1]

**Algorithm 2** Tracking GWCP for memory accesses

1: **procedure** read($t$, $x$, $L$)

2:   **for all** $\langle l,s\rangle\in L$ **do**

3:    $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,s\rangle,x}^{w}$

4:    **if** $s$ = DEVICE **then**

5:       **for all** $blk\in grid$ **do**

6:        $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,blk\rangle,x}^{w}$

7:    **else**

8:       $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,\mathtt{DEVICE}\rangle,x}^{w}$

9: **procedure** write($t$, $x$, $L$)

10:   **for all** $\langle l,s\rangle\in L$ **do**

11:    $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,s\rangle,x}^{w}$

12:    $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,s\rangle,x}^{r}$

13:    **if** $s$ = DEVICE **then**

14:       **for all** $blk\in grid$ **do**

15:        $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,blk\rangle,x}^{w}$

16:        $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,blk\rangle,x}^{r}$

17:    **else**

18:       $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,DEVICE\rangle,x}^{w}$

19:       $\mathbb{P}_{t}\coloneqq\mathbb{P}_{t}\sqcup\mathbb{L}_{\langle l,DEVICE\rangle,x}^{r}$

The four major differences in GPU synchronization have been addressed as follows:

##### Shared memory

GPUs have a hierarchy in memory that mimics the hierarchy in threads. This leads to two different kinds of memory we monitor: _shared_ and _global_ memory. While global memory is accessible to the entire GPU device, shared memory by definition, is private to a threadblock and thus, can never be involved in an inter block race. To address this, we promote every memory location to indicate whether it is a global or shared memory and for shared memory we maintain which block it belongs to. This helps us treat shared memory per block as a different memory location.

##### Scoped atomics

We maintain if the last memory access to a location was atomic, along with its scope. Before reporting a race we check whether both accesses are atomics with overlapping scopes, in which case we omit the race report.

##### Scoped locks

Our modification to the WCP algorithm treats differently scoped locks as different locks. On release operations we join PTVCs into the held lock’s clock at the appropriate scope, as shown in lines $25-29$ in Algorithm 1. On acquire operations, PTVCs are joined with block and/or device scoped lock clocks depending on the scope of the lock. For device level locks, we need joins with both device lock clocks and also with every other block’s lock clocks, as shown in lines $16-21$ in Algorithm 1. This allows us to have an edge when at least one of the scopes used is sufficient to cover both events.

##### Barriers

At a barrier, all threads involved synchronize with each other. Thus, we take a join of all PTVCs involved in the barrier. This means every thread in the block for a `__syncthreads()` and for active threads in the warp for a `__syncwarp()` instruction. At this point, the $\mathbb{C}_{t}$ clocks need to be joined and not just $\mathbb{P}_{t}$’s since $\mathbb{C}_{t}$ is the vector clock maintaining actual logical time (line 4 in Algorithm 1).

## 5. Implementation

We implement a prototype tool, PreDataR, to track GWCP. PreDataR uses the NVBit (Footnote 3: `https://github.com/NVlabs/NVBit`) dynamic binary instrumentation framework (Villa et al., 2019) from NVIDIA. The Barracuda (Footnote 4: `https://github.com/upenn-acg/barracuda`) implementation uses a custom binary instrumentation framework developed in-house. The ScoRD artifact (Footnote 5: `https://github.com/csl-iisc/ScoRD`) uses GPGPU-Sim (Khairy et al., 2020), a simulator for NVIDIA GPUs. Therefore, we have also reimplemented Barracuda and ScoRD with NVBit to allow a fair comparison of the techniques. Using binary instrumentation has the advantage of not relying on source code and provides flexibility in place of the closed-source NVIDIA toolchain.

The NVBit tools inspect SASS instructions and register callbacks on memory accesses and synchronization operations. All the implementations instrument the same instructions. The callbacks create event objects and push them to a communication queue shared with the host. The host cores consume the events from the channels and run the race detection analysis. In the following, we discuss optimizations to improve the performance of our implementations.

##### Coalesced event processing

The instrumentation of memory accesses and block and warp synchronization generate only one event per warp. For memory accesses, the event captures the memory accesses of all threads in the warp, and is processed in one invocation of the event handler. Warp synchronization is handled similarly.

For barrier synchronization, a barrier ID is passed with the event on a per-warp basis. Each warp involved in the barrier operation generates an event. A counter keeps track of when the last warp participating in the barrier has generated its event, and the active masks of all the participating warps are stored until this point. On detecting the final warp, the counter is reset, and the accumulated active mask information is used to correctly process the vector clocks for all active threads involved in the barrier operation. The implementations do not coalesce events for lock acquires and releases.

##### Thread exit

The metadata corresponding to a thread is cleared once it exits. This helps control memory overheads when a group of threads finish execution earlier and thus frees up resources. Specifically for PreDataR, this also helps performance as we omit pushing metadata to acquire/release queues corresponding to exited threads.

##### Inactive threads

A major part of the memory overhead of PreDataR is from the acquire and release queues maintained on a per-thread basis. Algorithm 1 shows that an acquire and a release operation pushes data onto queues for every other thread. For threads that are never involved in an acquire or a release, these queues will look identical. Thus, PreDataR maintains only one copy of these queues representing the vector clock for all inactive threads and switches back to maintaining a private copy when needed. A thread that only accesses memory may also be considered inactive since a memory access does not change any per-thread vector clocks when the lockset is empty.

##### Block-level barrier

After a __syncthreads(), the vector clock is identical for every thread in a block except for the entry corresponding to a thread’s local clock. This is because the final step after a __syncthreads() is to do an increment after taking a join with every other thread’s vector clock. This redundancy can be exploited by keeping only one copy of the vector clock for the entire block after a __syncthreads(), ensuring that a read of a thread’s own clock will return an appropriately incremented value. On participating in any other form of synchronization, the implementations revert back to maintaining a private copy of the vector clock. This optimization is expected to improve memory overheads for kernels that synchronize purely with barriers, but we have not included it in the present implementation.

Our implementations currently use a single channel for GPU-to-CPU communication since it is important for the CPU cores to process dependent events in the same order as the GPU execution trace for correctness. PreDataR’s primary goal is to improve data race detection coverage. As a result, we have omitted exploring additional performance optimizations such as supporting multichannel communication between the host and the GPU, and using Unified Shared Memory to track GWCP relations and detect data races (e.g., iGUARD (Kamath and Basu, 2021)).

### 5.1. Improving Barracuda

A small contribution in this work is our extension to Barracuda to support newer (Volta onward) GPU architectures.

##### Scoped atomics

Barracuda supports scoped fences and assigns a scope to each inferred lock based on the scope of the associated fence. Our extension supports the use of scoped atomics. Before reporting a race, our implementation ensures that for two atomic accesses, the lesser of the two scopes does not cover both accesses. An atomic access is reported as a race only if both previous and current accesses are block-level atomics and the accesses are from different blocks.

##### ITS

Barracuda models lockstep-based execution in pre-Volta architectures (rules **EndInsn**, **If**, and **ElseEndif** in Figure 2, (Eizenberg et al., 2017)), which are broken with the introduction of ITS. We omit these rules and instead rely on the `%laneid` PTX register (Corporation, 2021) and per-thread metadata for synchronization.

Barracuda also detects intrawarp races when warps diverge along different branches of an if-else statement. The accesses to `data` are racy because the interleaving order for the branches is not defined. A per-thread analysis covers such races with no extra adjustments. Finally, intrawarp races while executing the same instruction are also detected by our implementation. We iterate over all active threads in the warp at each memory access to check if two threads perform writes to the same memory location.

##### Warp-level barriers

Volta introduces the `__syncwarp()` synchronization primitive, a companion to ITS that forces reconvergence of a warp. We handle this primitive similar to block-level barriers by joining the per-thread vector clocks of each thread involved in the barrier.

We refer to our extension of Barracuda as Barracuda+. We have also _added_ support to detect intrawarp races on the same SASS instruction to our reimplementation of ScoRD.

⬇

1 `__syncwarp``();`

2 **while**`(``wtid``==``0``&&`

3 `atomicCAS_block``(&``lock``,``0,``1)``!=``0);`

4 `__threadfence_block``();`

5 `__syncwarp``();`

Figure 6. Common lock for entire warp.

### 5.2. Vector Clock Compression

Figure 7. Generic vector clock data structure in PreDataR that is amenable for compression.

Figure 8. Re-compression operations post-join.

Figure 9. Illustration of a special join in case of a barrier.

A naïve per-thread vector clock (PTVC) has a memory requirement of $\mathcal{O}\left(n^{2}\right)$, where $n$ is the number of threads. This makes it challenging to implement vector-clock-based race detectors for GPUs since the number of threads can be in millions. Barracuda exploits redundancies in warp-level vector clocks and stores them in a lossless compressed format whenever possible (Eizenberg et al., 2017). Figure 6 shows a lock acquire pattern from the ScoR benchmarks that allows a warp to acquire a single lock for the entire warp while remaining in lockstep, since warp divergence hurts performance. The resultant vector clock will have the same logical time for each thread in a warp but will have different times across different warps. Barracuda’s compression technique specializes to distinct vector clock states and does not exploit such redundancies. Thus, PreDataR implements a more general-purpose PTVC compression logic that uses the GPU thread hierarchy to maintain compressed versions of a PTVC for any partial order.

Figure 7 shows PreDataR’s idea for compression. At the top level, PreDataR maintains an array of block-level vector clocks (denoted by blockVCs). Each blockVC can be in one of two states, compressed and expanded. In the compressed state, a blockVC maintains a common logical clock which is the same for every thread in the block. In the expanded state, blockVC is an array of warp-level vector clocks (warpVCs). Each warpVC can also be in one of two states, compressed and expanded. In the compressed state, a warpVC has a common logical time which is the same for every thread in the warp. In the expanded state, the warpVC is a map from thread ID to the (nonzero) logical clock for that thread. PreDataR implements two ideas to improve compression and reduce memory overheads.

##### Re-compression attempts

At every join, PreDataR checks to see if the vector clocks involved in the join can be compressed post the join. Figure 8 shows an example where post join, the warp-level vector clock (VC) is compressed. If every other VC in the block is also compressed and contains the same value, the entire block is compressed.

##### Forced compression at barriers

PreDataR implements a novel idea to compress vector clocks at barriers. Instead of joining every thread at a barrier, PreDataR sets the vector clock entries involved in the join to the _highest_ clock value among the entries. One can view this as an intrawarp join following the standard join for the block involved in __syncthreads(). The update preserves ordering among threads because a barrier implies every thread involved will restart execution after reaching the barrier. Thus, their logical times for each other can be said to be equal after the barrier completes. For every block not involved in the barrier, PreDataR retains the normal join semantics to maintain correctness. The approach allows for a guaranteed compression of a blockVC for each thread in the block. A similar strategy can be applied for __syncwarp(). Figure 9 shows the sequence of compression opportunities exploited by PreDataR when two threads from the same block synchronize with a barrier.

In summary, PreDataR’s vector clock compression scheme is generic, naturally follows the GPU thread hierarchy, and can eliminate any redundancy found during the execution.

## 6. Evaluation

This section compares the data race coverage and performance of PreDataR with Barracuda+, ScoRD, and iGUARD.

### 6.1. Experimental Setup

##### Benchmarks

We use microbenchmarks from the ScoR suite (Footnote 6: `https://github.com/csl-iisc/ScoR`) as litmus tests for the correctness of our implementations and to evaluate data race coverage. Since these benchmarks are not designed for predictable races, we have also created new microbenchmarks to demonstrate the shortcomings of Barracuda+, ScoRD, and iGUARD, and showcase the predictive power of PreDataR. We use large applications to compare the data race coverage and the run time of the techniques. We use the following three applications from the ScoR suite: 1dconv, reduction, and rule-110, and the following seven applications from the Barracuda benchmark suite (Footnote 7: `https://github.com/upenn-acg/barracuda/benchmarks`): hotspot, kmeans, needle, streamcluster (denoted by strmcls), pathfinder, shocbfs, and threadFenceReduction (denoted by thrfenred). Further, we add a new benchmark, stencil, that showcases predictable races in large applications. We omit benchmarks whose unmodified executables fail to run or hang with NVBit. Finally, we omit benchmarks that take too long to run with our binary instrumentation-based implementation.

We will make our benchmarks and the NVBit-based implementations publicly available.

##### Platform

The experiments execute on an Intel Xeon Silver 4210 system with hyperthreading turned off, 128 GB DDR4 primary memory, running Ubuntu Linux 20.04.3 LTS with kernel version 5.11.0. The GPU is NVIDIA Quadro RTX 5000 with Turing architecture and has 16 GB memory. We use NVIDIA driver version 495.29.05 and CUDA Toolkit version 11.5. All benchmarks have been compiled for sm_70.

### 6.2. Data Race Coverage with Microbenchmarks

|             | **Total** | **BC+** | **SRD** | **IG** | **PD** |
| ----------- | --------- | ------- | ------- | ------ | ------ |
| norace      | 11        | 0       | 0       | 0      | 0      |
| dynamic     | 16        | 16      | 15      | 14     | 16     |
| predictable | 13        | 6       | 7       | 7      | 11     |

Table 1. Comparison of the number of data races detected by the different dynamic analyses with our microbenchmarks.

We classify our microbenchmarks into three categories: norace, dynamic, and predictable. The dynamic benchmarks have races in all interleavings, while the predictable benchmarks have their _non-racy_ interleavings enforced through flags. The use of flags without fences does not guarantee ordering among memory accesses, and thus the microbenchmarks contain true predictable races. Table 1 summarizes our results; BC+ denotes Barracuda+, SRD denotes ScoRD, IG denotes iGUARD, and PD denotes PreDataR. The race detectors do not report any false positives. We investigate cases where the tools miss races from the dynamic category. Barracuda+ and PreDataR catch 16 out of 16 races. There are two examples of intrawarp races: one on the same instruction, and one on different instructions (ITS). By not modeling lockstep execution and maintaining per-thread metadata, our extended Barracuda+ and PreDataR can detect both races. ScoRD catches the first due to our extension (Section 5.1), but misses the second. The ScoRD implementation maintains metadata at warp granularity and performs race detection with warp identifiers, with no emphasis on individual threads. The authors recommend expanding the metadata by 5 bits to maintain thread identifiers to support ITS intrawarp races (Kamath et al., 2020), but such modifications may be prohibitive on hardware platforms. While iGUARD claims to handle ITS-related races, it still fails to detect the two intrawarp races Interestingly, although ScoRD catches the race in Figure 10 in every interleaving, iGUARD fails to detect the race. iGUARD can detect the race only if e7 happens before e1 in a particular run.

**Event**

⬇

`e1`

`e2`

`e3`

`e4`

`e5`

`e6`

`e7`

**Thread 1**

⬇

`acq``(``m``)`

`wr``(``x``)`

`rel``(``m``)`

**Thread 2**

⬇

`acq``(``m``)`

`wr``(``x``)`

`rel``(``m``)`

`wr``(``x``)`

Figure 10. iGUARD fails to find this race

##### Predictable races

The predictable category has 13 races. Barracuda+ can catch 6 races in programs that use just fences to order memory accesses incorrectly or have unprotected memory accesses. It misses detecting races where the enforced interleaving introduces HB edges between the racy memory accesses. ScoRD catches such races owing to its lockset detection. However, ScoRD misses races that are exposed when the execution order of the critical sections is changed. ScoRD also misses races between strong memory accesses separated only by a fence. PreDataR catches 11 out of the 13 races, demonstrating its effectiveness at improving race coverage for GPU programs. It catches races where unprotected accesses overlap on permuting interceding critical sections, a case which neither Barracuda+ nor ScoRD detect. Finally, the two races that PreDataR misses demonstrate GWCP’s limitations: GWCP composes with HB which can hide races (Roemer et al., 2020). Furthermore, it fails if critical sections conflict early (Kini et al., 2017), which interestingly ScoRD catches due to lockset detection. The coverage of iGUARD is identical to ScoRD in our predictable benchmarks, as is expected.

### 6.3. Data Race Coverage with Benchmarks

|            | **Total** | **BC+** | **SRD** | **IG** | **PD** |
| ---------- | --------- | ------- | ------- | ------ | ------ |
| 1dconv     |           | 5       | 5       | 5      | 5      |
| reduction  |           | 19      | 2       | 12     | 19     |
| rule-110   |           | 30      | 24      | 5      | 30     |
| hotspot    |           | 0       | 0       | 0      | 0      |
| kmeans     |           | 0       | 0       | 0      | 0      |
| needle     |           | 0       | 0       | 0      | 0      |
| thrfenred  |           | 31      | 6       | 0      | 34     |
| pathfinder |           | 2       | 2       | 0      | 5      |
| shocbfs    |           | 4       | 3       | 2      | 4      |
| stencil    |           | 1       | 0       | 0      | 2      |

Table 2. Comparison of the number of unique kinds of data races detected by the different dynamic analyses on our benchmarks.

|             | **UM** | **NVB** | **BLK** | **SRD** | **BC+** | **PD** | **BC+-CP** | **PD-CP** | **IG** |
| ----------- | ------ | ------- | ------- | ------- | ------- | ------ | ---------- | --------- | ------ |
| 1dconv      | 0.83   | 0.83    | 1.18    | 6.53    | 10.6    | 14.7   | 11.63      | 47.69     | 7.73   |
| reduction   | 3.18   | 3.18    | 3.42    | 18.01   | 21.93   | 42.42  | 21.24      | 47.75     | 3.59   |
| rule-110    | 0.65   | 0.65    | 1.58    | 26.7    | 24.48   | 48.76  | 44.47      | 103.17    | 1.29   |
| hotspot     | 0.35   | 0.35    | 0.62    | 3.2     | 126.84  | 232.28 | 187.41     | 517.57    | 0.67   |
| kmeans      | 1.71   | 1.75    | 11.82   | 41.03   | 64.46   | 210.48 | 426.09     | 1709.39   | 2.8    |
| needle      | 0.21   | 0.26    | 67.95   | 79.05   | 110.77  | 152.48 | 159.65     | 310.98    | 1.16   |
| pathfinder  | 0.23   | 0.22    | 1.55    | 3.18    | 32.63   | 95.41  | 25.27      | 52.04     | 0.54   |
| strmcls     | 0.28   | 0.31    | 373.74  | 393.74  | 398.93  | 420.52 | 412.91     | 425.85    | 12.17  |
| thrfenred   | 0.22   | 0.24    | 25.99   | 39.41   | 51.37   | 88.74  | 61.73      | 122.07    | 0.99   |
| shocbfs     | 0.18   | 0.21    | 26.08   | 25.77   | 26.85   | 26.34  | 26.4       | 26.14     | 0.7    |
| stencil     | 0.25   | 0.25    | 0.42    | 0.42    | 0.42    | 0.42   | 0.44       | 0.49      | 0.53   |
| **geomean** | 1      | 1.0     | 13.8    | 35.8    | 72.3    | 97.5   | 118.5      | 195.8     | 3.6    |

Table 3. Comparison of the run times (in seconds) of the different dynamic analyses.

|            | **SRD** | **BC+** | **BC+-CP** | **PD** | **PD-CP** |
| ---------- | ------- | ------- | ---------- | ------ | --------- |
| 1dconv     | 494     | 1987    | 742        | 1049   | 1052      |
| reduction  | 5016    | 6822    | 6626       | 10580  | 10218     |
| rule-110   | 1065    | 2069    | 2092       | 3575   | 3570      |
| hotspot    | 505     | 5575    | 861        | 2126   | 1338      |
| kmeans     | 6580    | 6445    | 6360       | 11013  | 11004     |
| needle     | 1747    | 1823    | 1829       | 3057   | 3074      |
| pathfinder | 305     | 495     | 397        | 758    | 546       |
| strmcls    | 138     | 476     | 477        | 469    | 496       |
| thrfenred  | 238     | 327     | 287        | 419    | 378       |
| shocbfs    | 120     | 120     | 120        | 120    | 120       |
| stencil    | 119     | 119     | 119        | 119    | 119       |

Table 4. Comparison of the memory overheads (in MB) of the different dynamic analyses.

⬇

1 `__global__`**void**`kernel``(`**double**`*``dA``)``{`

2 _// Initialize a constant input stencil_

3 **const\****double**`c11``,``c12``,``c13``,``c21``,``c22``,``c23``,``c31``,``c32``,``c33``;`

4

5 _// Keep two values in shared memory_

6 `__shared__`**int**`current``,``lock``;`

7 `__syncthreads``();`

8

9 **for**`(`**int**`row``=``start``;``row``<``end``;``++``row``)``{`

10 _// Leader thread with id 0 initializes shared memory_

11 **if**`(``threadIdx``.``x``==``0)``{``current``=``0;``lock``=``0;``}`

12 `__syncthreads``();`

13

14 _// Update current within a critical section_

15 **while**`(``atomicCAS``(&``lock``,``0,``1)``!=``0)``{}`

16 `__threadfence``();`

17 `current``=``tid``;`

18 `__threadfence``();`

19 `atomicExch``(&``lock``,``0);`

20

21 _// Calculate the output value \sum_i \sum_j c\_{ij} a\_{ij}_

22 **double**`value``=``c11``*``dA``[``output_index``-``N``-``1]``+``...`

23

24 _// Write the output back to A_

25 **while**`(``atomicCAS``(&``lock``,``0,``1)``!=``0)``{}`

26 `__threadfence``();`

27 `dA``[``output_index``]``=``value``;`

28 `__threadfence``();`

29 `atomicExch``(&``lock``,``0);`

30 `__syncthreads``();`

31 `}`

32 `}`

Figure 11. Code for the stencil benchmark

Table 2 summarizes the number of unique data races found by each detector. The stencil benchmark contains predictable races in the interleavings we enforce. A simplified snippet for this benchmark is shown in Figure 11. The benchmark performs a stencil operation in-place. The rows of the output matrix are divided into chunks for each block to process, with each thread processing a column. Each thread also updates a `current` variable with their thread ID before starting work. In an interleaving where threads go one after the other, read-write races on adjacent accesses are hidden by a spurious HB edge between critical sections for updating the output and `current`. Furthermore, in this interleaving, all racy accesses are separated by a fence. Therefore, while Barracuda+ and ScoRD are unable to detect the intra-block races, PreDataR catches all such races.

Across all the benchmarks, Barracuda+ and PreDataR detect races where only a fence separates memory accesses. The benchmark reduction contains such races, along with write-read races on accesses separated by insufficiently-scoped fences or no fences at all. ScoRD only reports the latter two, while Barracuda+ and PreDataR detect all three. Similar fence races exist in rule-110. All four detectors detect races on insufficiently scoped atomics. 1dconv contains a racy usage of a block-scoped atomic add. rule-110 contains access patterns of the form where each thread $t$ updates indices $i_{t-1}$, $i_{t}$, and $i$_$t$+1 on an array using atomics of insufficient scope. The remaining races are on global or shared memory; all three detectors catch them. thrfenred contains global and shared memory races, along with concurrent non-atomic and atomic accesses to the same location. The races on shared memory are ITS intrawarp races, which ScoRD misses. All four tools report the remaining two race types.

### 6.4. Performance Comparison

Table 3 shows the performance of different configurations of our tools. Column _UM_ shows the time taken to run the unmodified program natively. _NVB_ shows the time taken to run the unmodified program through NVBit without instrumentation, and _BLK_ shows the time taken when the application is instrumented _with_ empty callbacks. BC+, SRD, IG, and PD denote Barracuda+, ScoRD, iGUARD, and PreDataR, respectively. The two columns _BC+-CP_ and _PD-CP_, show the run times of Barracuda+ and PreDataR with our compression scheme enabled. Each value is the average of five trials.

Column BLK shows that the instrumentation with NVBit has a comparatively higher overhead for the Barracuda benchmarks compared to the ScoR benchmarks. The overhead is especially high for strmcls because it performs more memory accesses. Barracuda+, ScoRD, and PreDataR incur an overhead of 72.3X, 35.8X, and 97.5X over the native execution. The respective overheads over the BLK configuration are 5.2X, 2.6X, and 7.1X, which are a more fair representation of the analyses overheads. Barracuda+ and PreDataR have overheads of 39.6X and 77.3X over ScoRD in the worst case (for hotspot), which primarily comes from maintaining read and write vector clocks and performing vector clock joins. ScoRD is efficient since it only maintains locksets, and the number of locks used in CUDA programs are relatively less.

BC+-CP and PD-CP show the performance of Barracuda+ and PreDataR with compression. As expected, compression incurs additional overhead on all benchmarks due to the extra computation, excepting pathfinder. BC+-CP and PD-CP have overheads of 1.35X and 1.65X over Barracuda+ and PreDataR respectively. The reasonable overheads of compression compared to the benefits in memory requirements (discussed next) show that the compression schemes can be an effective choice while developing CUDA applications.

IG presents performance of the publicly available iGUARD implementation. iGUARD has very low overhead over the unmodified application since it performs the race detection analysis in parallel on the GPU, and does not incur the overhead of communication between the GPU and the CPU. We emphasize that the PreDataR implementation focuses on race coverage; we include iGUARD results for completeness.

##### Memory overhead

Table 4 shows the peak memory overhead of different configurations of our tools. The two columns, _BC+-CP_ and _PD-CP_, show the memory overheads of Barracuda+ and PreDataR with our compression scheme enabled. Each value is the average of five trials. We estimate the memory overhead by invoking `getrusage()` at the end of the execution. ScoRD has the lowest memory overhead compared to Barracuda+ and PreDataR. BC+-CP has a worst-case memory overhead of less than 4X time that of ScoRD, with the overhead being less than 2X of ScoRD in all other cases. PD has to maintain more metadata to keep track of conflicting critical sections and thus has the highest overheads. However, PD-CP has less than 4X the overhead of ScoRD in the worst case as well. The results show the generality of our compression scheme, which significantly improves memory overheads of both PreDataR (up to 1.59X) and Barracuda+ (up to 6.47X) analyses on the host.

(a) 1dconv

(b) hotspot

(c) kmeans

(d) needle

(e) pathfinder

(f) reduction

(g) rule-110

(h) thrfenred

Figure 12. Scalability results with different number of blocks.

##### Scalability

Figure 12 shows the scalability plots for those benchmarks where the number of thread blocks can be easily configured. Note that PD-CP on kmeans failed with 4096 blocks. hotspot and needle scale well on all tools. In general, PreDataR has poorer scalability than Barracuda+ and ScoRD, because of the additional computation required for predictive race detection.

Given that the expected use case for predictable race detectors is during application development and debugging, our experiments show that PreDataR provides a good data race coverage and performance tradeoff.

## 7. Related Work

In the following, we discuss other related work that has not already been discussed.

### 7.1. Race Detection and Program Analyses on GPUs

Boyer et al. (Boyer et al., 2008) propose a dynamic analysis that instruments kernels and tracks shared memory accesses from different threads to detect data races between reads and writes (ignores write-write races). GRace (Zheng et al., 2011) and GMRace (Zheng et al., 2014) use static analysis to limit instrumentation so that the instrumentation overhead is reduced. These techniques separate intrawarp and interwarp race detection; the intrawarp detection logic runs after each instruction, and heavier interwarp logic runs at barriers or kernel exit. LD (Li et al., 2017; Li et al., 2014) detects data races by comparing the values of updated memory locations and avoids the overhead of synchronized metadata updates via instrumentation. LD can miss data races when the old and the new values are the same. _HaCCRgR_ (Holey et al., 2013) uses hardware support to track cross-thread data dependences but limits tracking of concurrent readers.

Many existing race detectors detect races on shared memory accesses and ignore monitoring global memory accesses for better performance (e.g., (Boyer et al., 2008; Zheng et al., 2011; Zheng et al., 2014; NVIDIA, 2021b)). For example, the Racecheck tool from NVIDIA uses dynamic binary instrumentation to detect data races on shared memory (NVIDIA, 2021b). Furthermore, early work on GPU race detection assume lockstep execution and barrier-based synchronization, and ignore synchronization with atomics or fences (Boyer et al., 2008; Zheng et al., 2011; Zheng et al., 2014; Li et al., 2014; Li et al., 2017).

Program analyses of GPU kernels primarily target automated detection and fixing of synchronization and performance bugs. Data races are correctness problems because of incorrect synchronization, while barrier divergence and redundant barriers hurt performance. PUG (Li and Gopalakrishnan, 2010) symbolically models barrier synchronization in kernels and uses SMT solvers to detect data races. _GPUVerify_ uses SMT solvers to find data races and barrier divergence bugs (Betts et al., 2012). _GKLEE_ generates a trace of the program and uses concolic execution-based verification to identify synchronization bugs (Li et al., 2012). However, symbolic execution methods may not scale well to large input kernels and can report false alarms. _Simulee_ is a dynamic analysis that generates test inputs using evolutionary programming to exercise the buggy regions of code (Wu et al., 2020).

Compared to multithreaded shared-memory programs on CPUs, it is relatively complex to write efficient CUDA programs and utilize the GPU memory hierarchy. Several performance profiling tools help optimize CUDA programs (Shen et al., 2018; Stephenson et al., 2015; NVIDIA Developer, 2021; Chabbi et al., 2013), but these techniques do not help with concurrency correctness.

### 7.2. CPU race detection

Static data race detection techniques can potentially detect all _feasible_ data races across all possible executions (i.e., no false negatives), but usually do not scale to large programs and suffer from false positives (Engler and Ashcraft, 2003; Naik and Aiken, 2007; Naik et al., 2006; Pratikakis et al., 2006; Voung et al., 2007; Blackshear et al., 2018). Dynamic data race detection analyses mostly extend the popular happens-before relation to infer data races (Bond et al., 2010; Kasikci et al., 2013; Wood et al., 2017; Serebryany and Iskhodzhanov, 2009; Serebryany et al., 2012; Pozniansky and Schuster, 2007). Hybrid techniques integrate both HB and lockset analysis (O’Callahan and Choi, 2003; Yu et al., 2005), but continue to suffer from the disadvantages of both techniques. Other techniques sacrifice soundness for performance by sampling memory accesses (Erickson et al., 2010; Biswas et al., 2017; Bond et al., 2010; Marino et al., 2009; Zhang et al., 2017) or require hardware support to speed up the race detection analysis (Devietti et al., 2012; Wood et al., 2014; Peng et al., 2017; Zhang et al., 2016; Zhou et al., 2007). Data race detection analyses have also been proposed for other parallel programming models such as OpenMP (Atzeni et al., 2016; Gu and Mellor-Crummey, 2018; Bora et al., 2020; Swain et al., 2020).

## 8. Conclusion

Designing GPU race detectors with good coverage is challenging, given the sophisticated and evolving synchronization idioms. This work proposes (i) the GWCP predictive partial order relation for sound and precise race detection, (ii) discusses the implementation of a tool, PreDataR, to track GWCP, and (iii) discusses several optimisations to reduce memory and performance overheads in vector clock based approaches. Our evaluation shows that PreDataR provides a good tradeoff between the number of data races detected and the performance overhead compared to prior work.

###### Acknowledgements.

We thank Aditya K. Kamath, Alvin A. George, and Arkaprava Basu for their help with the ScoRD infrastructure. This material is based upon work supported by IITK Initiation Grant and Sponsor Science and Engineering Research Board under Grant Grant #SRG/2019/000384.

## References

- Atzeni et al. (2016) S. Atzeni, G. Gopalakrishnan, Z. Rakamaric, D. H. Ahn, I. Laguna, M. Schulz, G. L. Lee, J. Protze, and M. S. Müller. 2016. ARCHER: Effectively Spotting Data Races in Large OpenMP Applications. In _IPDPS_. 53–62.
- Betts et al. (2012) Adam Betts, Nathan Chong, Alastair Donaldson, Shaz Qadeer, and Paul Thomson. 2012. GPUVerify: A Verifier for GPU Kernels. In _OOPSLA_. 113–132.
- Biswas et al. (2017) Swarnendu Biswas, Man Cao, Minjia Zhang, Michael D. Bond, and Benjamin P. Wood. 2017. Lightweight Data Race Detection for Production Runs. In _CC_. 11–21.
- Blackshear et al. (2018) Sam Blackshear, Nikos Gorogiannis, Peter W. O’Hearn, and Ilya Sergey. 2018. RacerD: Compositional Static Race Detection. _PACMPL_ 2, OOPSLA, Article 144 (Oct. 2018).
- Bond et al. (2010) Michael D. Bond, Katherine E. Coons, and Kathryn S. McKinley. 2010. PACER: Proportional Detection of Data Races. In _PLDI_. 255–268.
- Bora et al. (2020) Utpal Bora, Santanu Das, Pankaj Kukreja, Saurabh Joshi, Ramakrishna Upadrasta, and Sanjay Rajopadhye. 2020. LLOV: A Fast Static Data-Race Checker for OpenMP Programs. _TACO_ 17, 4, Article 35 (Dec. 2020), 26 pages.
- Boyer et al. (2008) Michael Boyer, Kevin Skadron, and Westley Weimer. 2008. Automated Dynamic Analysis of CUDA Programs. In _Workshop on Software Tools for MultiCore Systems_.
- Burckhardt et al. (2010) Sebastian Burckhardt, Pravesh Kothari, Madanlal Musuvathi, and Santosh Nagarakatte. 2010. A Randomized Scheduler with Probabilistic Guarantees of Finding Bugs. In _ASPLOS_. 167–178.
- Chabbi et al. (2013) Milind Chabbi, Karthik Murthy, Michael Fagan, and John Mellor-Crummey. 2013. Effective Sampling-Driven Performance Tools for GPU-Accelerated Supercomputers. In _SC_. Article 43, 12 pages.
- Corporation (2017) NVIDIA Corporation. 2017. NVIDIA Tesla V100 GPU Architecture. Online. `https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf`
- Corporation (2021) NVIDIA Corporation. 2021. Parallel Thread Execution ISA. Online. `https://docs.nvidia.com/cuda/parallel-thread-execution/index.html`
- Devietti et al. (2012) Joseph Devietti, Benjamin P. Wood, Karin Strauss, Luis Ceze, Dan Grossman, and Shaz Qadeer. 2012. RADISH: Always-On Sound and Complete Race Detection in Software and Hardware. In _ISCA_. 201–212.
- Eizenberg et al. (2017) Ariel Eizenberg, Yuanfeng Peng, Toma Pigli, William Mansky, and Joseph Devietti. 2017. BARRACUDA: Binary-level Analysis of Runtime RAces in CUDA Programs. In _PLDI_. 126–140.
- Engler and Ashcraft (2003) Dawson Engler and Ken Ashcraft. 2003. RacerX: Effective, Static Detection of Race Conditions and Deadlocks. In _SOSP_. 237–252.
- Erickson et al. (2010) John Erickson, Madanlal Musuvathi, Sebastian Burckhardt, and Kirk Olynyk. 2010. Effective Data-Race Detection for the Kernel. In _OSDI_. 1–16.
- Eslamimehr and Palsberg (2014) Mahdi Eslamimehr and Jens Palsberg. 2014. Race Directed Scheduling of Concurrent Programs. In _PPoPP_. 301–314.
- Flanagan and Freund (2009) Cormac Flanagan and Stephen N. Freund. 2009. FastTrack: Efficient and Precise Dynamic Race Detection. In _PLDI_. 121–133.
- Flanagan and Freund (2010) Cormac Flanagan and Stephen N. Freund. 2010. Adversarial Memory for Detecting Destructive Races. In _PLDI_. 244–254.
- Genç et al. (2019) Kaan Genç, Jake Roemer, Yufan Xu, and Michael D. Bond. 2019. Dependence-Aware, Unbounded Sound Predictive Race Detection. _PACMPL_ 3, OOPSLA, Article 179 (Oct. 2019), 179:1–179:30 pages.
- Godefroid and Nagappan (2008) P. Godefroid and N. Nagappan. 2008. Concurrency at Microsoft – An Exploratory Survey. In _Workshop on Exploiting Concurrency Efficiently and Correctly_.
- Gu and Mellor-Crummey (2018) Yizi Gu and John Mellor-Crummey. 2018. Dynamic Data Race Detection for OpenMP Programs. In _SC_. Article 61, 12 pages.
- Holey et al. (2013) Anup Holey, Vineeth Mekkat, and Antonia Zhai. 2013. HAccRG: Hardware-Accelerated Data Race Detection in GPUs. In _ICPP_. 60–69.
- Huang et al. (2014) Jeff Huang, Patrick O’Neil Meredith, and Grigore Rosu. 2014. Maximal Sound Predictive Race Detection with Control Flow Abstraction. In _PLDI_. 337–348.
- Huang and Rajagopalan (2016) Jeff Huang and Arun K. Rajagopalan. 2016. Precise and Maximal Race Detection from Incomplete Traces. In _OOPSLA_. 462–476.
- Jake Roemer and Michael D. Bond (2019) Jake Roemer and Michael D. Bond. 2019. Online Set-Based Dynamic Analysis for Sound Predictive Race Detection. _ArXiv e-prints_ (July 2019). arXiv:1907.08337
- Kamath and Basu (2021) Aditya K. Kamath and Arkaprava Basu. 2021. iGUARD: In-GPU Advanced Race Detection. In _SOSP_. 49–65.
- Kamath et al. (2020) Aditya K. Kamath, Alvin A. George, and Arkaprava Basu. 2020. ScoRD: A Scoped Race Detector for GPUs. In _ISCA_. 1036–1049.
- Kasikci et al. (2012) Baris Kasikci, Cristian Zamfir, and George Candea. 2012. Data Races vs. Data Race Bugs: Telling the Difference with Portend. In _ASPLOS_. 185–198.
- Kasikci et al. (2013) Baris Kasikci, Cristian Zamfir, and George Candea. 2013. RaceMob: Crowdsourced Data Race Detection. In _SOSP_. 406–422.
- Khairy et al. (2020) Mahmoud Khairy, Zhesheng Shen, Tor M. Aamodt, and Timothy G. Rogers. 2020. Accel-Sim: An Extensible Simulation Framework for Validated GPU Modeling. In _ISCA_. 473–486.
- Kini et al. (2017) Dileep Kini, Umang Mathur, and Mahesh Viswanathan. 2017. Dynamic Race Prediction in Linear Time. In _PLDI_. 157–170.
- Lamport (1978) Leslie Lamport. 1978. Time, Clocks, and the Ordering of Events in a Distributed System. _CACM_ 21, 7 (1978), 558–565.
- Li and Gopalakrishnan (2010) Guodong Li and Ganesh Gopalakrishnan. 2010. Scalable SMT-Based Verification of GPU Kernel Functions. In _FSE_. 187–196.
- Li et al. (2012) Guodong Li, Peng Li, Geof Sawaya, Ganesh Gopalakrishnan, Indradeep Ghosh, and Sreeranga P. Rajan. 2012. GKLEE: Concolic Verification and Test Generation for GPUs. In _PPoPP_. 215–224.
- Li et al. (2014) P. Li, C. Ding, Xiaoyu Hu, and T. Soyata. 2014. LDetector: A Low Overhead Race Detector For GPU Programs. In _WoDet_.
- Li et al. (2017) Pengcheng Li, Xiaoyu Hu, Dong Chen, Jacob Brock, Hao Luo, Eddy Z. Zhang, and Chen Ding. 2017. LD: Low-Overhead GPU Race Detection Without Access Monitoring. _TACO_ 14, 1, Article 9 (March 2017), 25 pages.
- Lu et al. (2008) Shan Lu, Soyeon Park, Eunsoo Seo, and Yuanyuan Zhou. 2008. Learning from Mistakes: A Comprehensive Study on Real World Concurrency Bug Characteristics. In _ASPLOS_. 329–339.
- Luo et al. (2018) Peng Luo, Deqing Zou, Hai Jin, Yajuan Du, Long Zheng, and Jinan Shen. 2018. DigHR: Precise Dynamic Detection of Hidden Races with Weak Causal Relation Analysis. _Journal of Supercomputing_ 74, 6 (June 2018), 2684–2704.
- Lustig et al. (2019) Daniel Lustig, Sameer Sahasrabuddhe, and Olivier Giroux. 2019. A Formal Analysis of the NVIDIA PTX Memory Consistency Model. In _ASPLOS_. 257–270.
- Marino et al. (2009) Daniel Marino, Madanlal Musuvathi, and Satish Narayanasamy. 2009. LiteRace: Effective Sampling for Lightweight Data-Race Detection. In _PLDI_. 134–143.
- Mathur et al. (2018) Umang Mathur, Dileep Kini, and Mahesh Viswanathan. 2018. What Happens-after the First Race? Enhancing the Predictive Power of Happens-before Based Dynamic Race Detection. _PACMPL_ 2, OOPSLA, Article 145 (Oct. 2018), 29 pages.
- Mathur et al. (2021) Umang Mathur, Andreas Pavlogiannis, and Mahesh Viswanathan. 2021. Optimal Prediction of Synchronization-Preserving Races. _PACMPL_ 5, POPL, Article 36 (Jan. 2021), 29 pages.
- Naik and Aiken (2007) Mayur Naik and Alex Aiken. 2007. Conditional Must Not Aliasing for Static Race Detection. In _POPL_. 327–338.
- Naik et al. (2006) Mayur Naik, Alex Aiken, and John Whaley. 2006. Effective Static Race Detection for Java. In _PLDI_. 308–319.
- NVIDIA (2021a) NVIDIA. 2021a. CUDA C++ Programming Guide. Online. `https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html`
- NVIDIA (2021b) NVIDIA. 2021b. Racecheck Tool. Online. `https://docs.nvidia.com/cuda/cuda-memcheck/index.html#racecheck-tool`
- NVIDIA Developer (2021) NVIDIA Developer. 2021. Profiler: CUDA Toolkit Documentation. Online. `https://docs.nvidia.com/cuda/profiler-users-guide/`
- O’Callahan and Choi (2003) Robert O’Callahan and Jong-Deok Choi. 2003. Hybrid Dynamic Data Race Detection. In _PPoPP_. 167–178.
- Pavlogiannis (2019) Andreas Pavlogiannis. 2019. Fast, Sound, and Effectively Complete Dynamic Race Prediction. _PACMPL_ 4, POPL, Article 17 (2019).
- Peng et al. (2018) Yuanfeng Peng, Vinod Grover, and Joseph Devietti. 2018. CURD: A Dynamic CUDA Race Detector. In _PLDI_. 390–403.
- Peng et al. (2017) Yuanfeng Peng, Benjamin P. Wood, and Joseph Devietti. 2017. PARSNIP: Performant Architecture for Race Safety with No Impact on Precision. In _MICRO_. 490–502.
- Pozniansky and Schuster (2007) Eli Pozniansky and Assaf Schuster. 2007. MultiRace: Efficient On-the-Fly Data Race Detection in Multithreaded C++ Programs. _CCPE_ 19, 3 (2007), 327–340.
- Pratikakis et al. (2006) Polyvios Pratikakis, Jeffrey S. Foster, and Michael Hicks. 2006. LOCKSMITH: Context-Sensitive Correlation Analysis for Race Detection. In _PLDI_. 320–331.
- Roemer et al. (2018) Jake Roemer, Kaan Genç, and Michael D. Bond. 2018. High-coverage, Unbounded Sound Predictive Race Detection. In _PLDI_. 374–389.
- Roemer et al. (2020) Jake Roemer, Kaan Genç, and Michael D. Bond. 2020. SmartTrack: Efficient Predictive Race Detection. In _PLDI_. 747–762.
- Savage et al. (1997) Stefan Savage, Michael Burrows, Greg Nelson, Patrick Sobalvarro, and Thomas Anderson. 1997. Eraser: A Dynamic Data Race Detector for Multi-threaded Programs. In _SOSP_. 27–37.
- Sen (2008) Koushik Sen. 2008. Race Directed Random Testing of Concurrent Programs. In _PLDI_. 11–21.
- Serebryany and Iskhodzhanov (2009) Konstantin Serebryany and Timur Iskhodzhanov. 2009. ThreadSanitizer – data race detection in practice. In _WBIA_. 62–71.
- Serebryany et al. (2012) Konstantin Serebryany, Alexander Potapenko, Timur Iskhodzhanov, and Dmitriy Vyukov. 2012. Dynamic Race Detection with LLVM Compiler. In _RV_. 110–114.
- Shen et al. (2018) Du Shen, Shuaiwen Leon Song, Ang Li, and Xu Liu. 2018. CUDAAdvisor: LLVM-Based Runtime Profiling for Modern GPUs. In _CGO_. 214–227.
- Smaragdakis et al. (2012) Yannis Smaragdakis, Jacob Evans, Caitlin Sadowski, Jaeheon Yi, and Cormac Flanagan. 2012. Sound Predictive Race Detection in Polynomial Time. In _POPL_. 387–400.
- Stephenson et al. (2015) Mark Stephenson, Siva Kumar Sastry Hari, Yunsup Lee, Eiman Ebrahimi, Daniel R. Johnson, David Nellans, Mike O’Connor, and Stephen W. Keckler. 2015. Flexible Software Profiling of GPU Architectures. In _ISCA_. 185–197.
- Stone et al. (2010) J. Stone, D. Gohara, and Guochun Shi. 2010. OpenCL: A Parallel Programming Standard for Heterogeneous Computing Systems. _Computing in Science & Engineering_ 12 (May 2010), 66–72.
- Swain et al. (2020) Bradley Swain, Yanze Li, Peiming Liu, Ignacio Laguna, Giorgis Georgakoudis, and Jeff Huang. 2020. OMPRacer: A Scalable and Precise Static Race Detector for OpenMP Programs. In _SC_. Article 54, 14 pages.
- Villa et al. (2019) Oreste Villa, Mark Stephenson, David Nellans, and Stephen W. Keckler. 2019. NVBit: A Dynamic Binary Instrumentation Framework for NVIDIA GPUs. In _MICRO_. 372–383.
- Voung et al. (2007) Jan Wen Voung, Ranjit Jhala, and Sorin Lerner. 2007. RELAY: Static Race Detection on Millions of Lines of Code. In _ESEC/FSE_. 205–214.
- Wood et al. (2017) Benjamin P. Wood, Man Cao, Michael D. Bond, and Dan Grossman. 2017. Instrumentation Bias for Dynamic Data Race Detection. _PACMPL_ 1, OOPSLA, Article 69 (Oct. 2017), 31 pages.
- Wood et al. (2014) Benjamin P. Wood, Luis Ceze, and Dan Grossman. 2014. Low-Level Detection of Language-Level Data Races with LARD. In _ASPLOS_. 671–686.
- Wu et al. (2020) Mingyuan Wu, Yicheng Ouyang, Husheng Zhou, Lingming Zhang, Cong Liu, and Yuqun Zhang. 2020. Simulee: Detecting CUDA Synchronization Bugs via Memory-Access Modeling. In _ICSE_. 937–948.
- Yu et al. (2005) Yuan Yu, Tom Rodeheffer, and Wei Chen. 2005. RaceTrack: Efficient Detection of Data Race Conditions via Adaptive Tracking. In _SOSP_. 221–234.
- Zhang et al. (2017) Tong Zhang, Changhee Jung, and Dongyoon Lee. 2017. ProRace: Practical Data Race Detection for Production Use. In _ASPLOS_. 149–162.
- Zhang et al. (2016) Tong Zhang, Dongyoon Lee, and Changhee Jung. 2016. TxRace: Efficient Data Race Detection Using Commodity Hardware Transactional Memory. In _ASPLOS_. 159–173.
- Zheng et al. (2011) Mai Zheng, Vignesh T. Ravi, Feng Qin, and Gagan Agrawal. 2011. GRace: A Low-Overhead Mechanism for Detecting Data Races in GPU Programs. In _PPoPP_. 135–146.
- Zheng et al. (2014) Mai Zheng, Vignesh T. Ravi, Feng Qin, and Gagan Agrawal. 2014. GMRace: Detecting Data Races in GPU Programs via a Low-Overhead Scheme. _IEEE TPDS_ 25, 1 (Jan. 2014), 104–115.
- Zhou et al. (2007) Pin Zhou, Radu Teodorescu, and Yuanyuan Zhou. 2007. HARD: Hardware-Assisted Lockset-based Race Detection. In _HPCA_. 121–132.
