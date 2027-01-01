# KCert: A Verified Optimizing Compiler for GPU Kernels

> **Paper metadata**
>
> - **Authors:** Aananth Venkatesh, Saurabh Agarwal, Yoga Sri Varshan Varadharajan, Aditya Akella
> - **Published:** 2026-12-11
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.18795v1`
> - **Source URL:** https://arxiv.org/abs/2612.18795v1
> - **Edition:** arxiv:2612.18795v1
> - **Ingest source:** `README/Papers/pdfs/2026-venkatesh-kcert-verified-optimizing-compiler-gpu-kernels.pdf`
> - **PDF SHA-256:** `c4cbdde90cd972be2b89d992d55cdd98c1d6e49b8ab11881c63266135c3c628e`
> - **HTML SHA-256:** `709e9472ab26b031eca616d34655da9aa61ac86c2c0964e5046f6e4bddf9b017`
> - **Evidence Digest:** `78084dc9eda837827c698c2ee7b5d68b54bd72b629c6b2840bd993a4b4eb5899`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [KernelArmor: End-to-End Agentic System for Establishing Memory and Thread Safety for CUDA](./2026-chatterjee-kernelarmor-end-end-agentic-system-establishing.md) — cited in references (arXiv:2611.18754)
- **Papers:** [Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization](./2025-lange-towards-robust-agentic-cuda-kernel-benchmarking.md) — cited in references (arXiv:2509.14279)
- **Papers:** [KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?](./2026-zhang-kernelbench-verified-do-llm-generated-kernels.md) — cited in references (arXiv:2607.16241)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

AI agents are increasingly used to generate and optimize the GPU kernels on which ML systems depend. The correctness of these kernels is established only through numerical tests on sampled inputs, which incorrect kernels frequently pass, while existing equivalence checkers verify each finished kernel separately and only for fixed problem sizes. We present KCert, a verified MLIR-to-MLIR GPU compiler in which untrusted agents search for high-performance kernels by composing verified passes, each proved once in Rocq against a formal GPU execution model. KCert checks if a pass applies in milliseconds, without compiling or running the kernel. Every accepted kernel is memory-safe and race-free, and it matches its reference bit for bit or within a proved error bound for all inputs that its contract admits. We bootstrap KCert’s pass library with 250 kernels from KernelBench, generating a total of 96 verified passes. We show that, with these passes, we generate verified kernels that achieve geometric mean speedups of up to 2.10$\times$ over PyTorch Eager and 1.42$\times$ over `torch.compile`. Further, extending existing agentic frameworks to search over KCert pass schedules instead of generating CUDA kernels passes held-out correctness checks on all 25 evaluated tasks while reducing LLM API costs by 30–41%.

## 1 Introduction

Modern machine learning workloads spend most of their execution time in GPU kernels [36, 63]. Fully utilizing the GPU often requires specialized, hand-tuned kernels such as FlashAttention [11] and Marlin [21], as ML compilers [1, 9, 60] often fall short of hand-tuned performance. Hand-tuning does not scale to every operator and GPU generation, motivating agentic frameworks that automatically generate and optimize GPU kernels [32, 4, 65, 70].

These frameworks check correctness through numerical tests, which run a kernel on sampled inputs and compare its outputs with a reference within a tolerance. KernelBench [51] and subsequent audits [32, 69, 48] show that incorrect kernels frequently pass such tests. Some contain bugs that manifest only on particular inputs, while others exhibit reward hacking, for example by returning a constant output that falls within the tolerance. Tests also cannot establish numerical error bounds. Distributing a reduction across threads reorders floating-point additions, introducing rounding errors that depend on the values being summed. A passing test shows only that these errors were small on the sampled inputs.

Our goal is to enable agents to search efficiently for high-performance GPU kernels with formal correctness guarantees. This requires supporting the optimizations needed to compete with hand-tuned implementations, guaranteeing safety and bounding numerical error for all valid inputs and problem sizes, and keeping the cost of checking each candidate low enough for iterative search.

One approach is to formally verify each kernel an agent generates. Safety checkers such as SentryWard [67] check for data races and out-of-bounds accesses, while equivalence checkers such as VOLTA [18] and Tatva [58] check whether a kernel computes the same result as its reference. These tools verify kernels _post hoc_, analyzing each finished kernel from scratch without knowledge of the transformations that produced it. Existing approaches have three limitations for agentic search. First, by the time a candidate is rejected, the agent has already spent tokens generating it and may spend additional tokens and GPU time diagnosing and repairing it [4, 65, 70, 23, 68, 61]. Second, verification itself can be expensive. Equivalence checkers fix input sizes and thread counts and unroll loops [18, 58], so proofs hold only for the sizes checked and verification costs rise steeply with size. VOLTA, for example, takes 11 seconds to check a $32\times 32\times 32$ tile and 440 seconds to check a $64\times 64\times 32$ tile [18]. Finally, equivalence checkers that model floating-point values as reals [18, 58] can certify kernels as equivalent even when their outputs differ by an unknown amount.

An alternative is to build correctness guarantees into the language or compiler used to generate kernels. Verified GPU languages [47, 48] still require substantial proof effort per kernel. CompCert [35] and verified tensor compilers [40, 41, 26] avoid this cost by verifying compiler transformations once and reusing their proofs across programs. However, they target sequential CPU code or abstract away GPU threads, shared memory, and Tensor Cores, limiting the optimizations they can verify.

We introduce **KCert**, a verified MLIR-to-MLIR GPU compiler (Figure 4). Our approach builds on the observation that many high-performance GPU kernels can be derived from simple reference implementations through a common set of transformations. We verify each transformation once and compose their guarantees, allowing us to establish correctness as agents optimize a kernel.

Given a reference kernel in structured MLIR [33], a contract specifying valid inputs, a numerical error policy, and a target GPU, an untrusted search agent proposes optimization passes and their parameters from KCert’s library. KCert checks each proposal against the current kernel and either applies the transformation or rejects it. The agent profiles promising candidates and uses the results to guide further optimization. Verifying GPU transformations requires reasoning jointly about concurrency and arithmetic. A warp reduction, for example, changes both which partial sums threads exchange and the order of floating-point additions, affecting rounding. We develop a formal GPU execution model in Rocq [59] that captures thread interleavings, barriers, and shared memory alongside bit-level arithmetic and floating-point rounding. We reuse this model across GPU generations, extending it as new hardware capabilities emerge.

Each pass comprises a rewrite and a validator that checks its preconditions. Against our model, we prove that for every kernel and parameter choice the validator accepts, the rewrite preserves memory safety, race freedom, deadlock freedom, and termination. We also prove that it _refines_ its input, preserving results bit for bit or within a proved numerical error bound. These guarantees compose across passes and hold relative to the original reference for every input and problem size the contract admits. KCert extracts executable validators and rewrites from the verified definitions. During search, validators check symbolic preconditions without invoking a solver, compiling the kernel, or running it on a GPU. For example, validation takes about 3 ms for matrix multiplications ranging from $32\times 32\times 32$ to $4096\times 4096\times 4096$ (Section 5.4).

Making this approach practical requires supporting a wide range of GPU optimizations while keeping the proof effort manageable. Three ideas enable this. _First, untrusted agents can extend the compiler as well as use it._ A fixed pass library limits the optimizations agents can explore as workloads and GPUs evolve. When the search agent identifies a missing optimization, a separate compiler agent writes the rewrite, validator, and correctness proof against our GPU model. KCert fixes the theorems that the proof must establish. Once Rocq checks the proof, the pass becomes available to all subsequent searches. Recent advances in AI theorem proving [50] enabled agents to write KCert’s pass and analysis proofs, concentrating human proof engineering effort on the shared model and specifications. _Second, many GPU optimizations preserve how threads interact._ We exploit this to avoid reestablishing global concurrency properties across all thread interleavings for each pass. Loop parallelization passes establish memory ownership, race freedom, and barrier alignment. The resulting ownership certificates let us verify subsequent local rewrites by reasoning about a single thread and its memory. For cooperative computations such as matrix multiplication, where threads read data written by other threads, we encapsulate data movement and synchronization in reusable templates. This lets us verify transformations one output tile at a time.

_Third, we separately bound the error an optimization introduces and how much subsequent operators amplify it._ Rounding errors in a matrix multiplication, for example, propagate through subsequent activations and normalization. KCert composes local error bounds using amplification bounds we prove for eleven operator families. For partially specified Tensor Core and fast-math instructions, we state hardware error bounds as explicit proof assumptions and test them on GPUs. These tests uncovered two fast-math instructions whose errors exceed NVIDIA’s documented bounds and revealed that TF32 Tensor Cores flush small subnormal inputs to zero.

##### Implementation and results.

We implement KCert with 96 verified passes and hardware profiles for NVIDIA Ampere and Hopper GPUs. 90 out of 91 passes developed for Ampere carry over unchanged to Hopper. Across KernelBench Levels 1–3 on A100 and GH200, KCert achieves geometric mean speedups of up to $2.10\times$ over PyTorch Eager and $1.42\times$ over `torch.compile` under PyTorch defaults. Across five quantized LLM inference formats, KCert outperforms hand-tuned implementations by $1.05$–$1.30\times$, with bit-exact results or proved numerical error bounds.

On 25 KernelBench tasks, adapting AccelOpt [68] and CudaForge [70] to search over verified passes reduced LLM API costs by 30–41% and accelerated search by $1.8$–$2.4\times$. While producing verifiedly correct kernels passing held-out correctness checks on all 25 tasks. Further, the generated kernels from KCert’s passes provide geometric mean speedups over PyTorch Eager remain within 7% and 1% of their respective CUDA counterparts. On one task where KCert lacked an optimization used by the CUDA implementation, a compiler agent developed and verified the missing pass in 76 minutes, improving the resulting kernel’s speedup from $10.49\times$ to $16.68\times$ without changes to the core specification.

## 2 Motivation

In this section, we follow a kernel from its reference form to an optimized implementation, illustrating how each optimization can introduce a distinct class of bugs (Section 2.1). We then examine which bugs existing verification tools catch and which they miss (Section 2.2). In Section 4.4, we revisit the kernel to show how KCert prevents these bugs.

### 2.1 Optimizing a Quantized GPU Kernel

Quantization is a standard technique from LLM inference which lets large models fit in GPU memory and improves inference efficiency by reducing memory traffic. Formats such as AWQ [39] and GPTQ [20] pack eight 4-bit weights into a single 32-bit word of $W_{\text{pack}}$, and share a scale $s$ and a zero-point $z$ across each group of $G$ consecutive weights in a row. Our example kernel multiplies a 4-bit quantized weight matrix $W$ by an activation vector $x$. Each output $y_{m}$ is thus the dot product of row $m$ of the weight matrix with the activation vector, over the $K$ weights in the row:

$$
y_{m}=\sum_{k=0}^{K-1}s_{g}\,(q_{m,k}-z_{g})\,x_{k},
$$

where $q_{m,k}$ is the stored 4-bit weight, and $s_{g}$ and $z_{g}$ are the scale and zero-point of the group $g$ that contains it. Since each 32-bit word packs eight weights, decoding $q_{m,k}$ is a two-step process: a shift that moves its four bits to the bottom of the word, and a mask that clears the bits above them.

In our naive reference implementation, we compute $y_{m}$ sequentially using a single thread that loops over $k$. The code is short and easy to audit, but slow: there is no parallelism and we use only a tiny fraction of the GPU’s resources. Reaching peak throughput requires four kinds of optimization, each of which breaks in its own way (Figure 1).

**(a) THREADS & SHARED MEMORY**

$x$

shared mem

$W$

thread 0

thread 1

thread 2

no row

thread 3

barrier between tiles

**(b) SUB-BYTE UNPACKING**

$q_{2}$

$q_{1}$

$q_{0}$

`w`

`0111`

`1010`

`0011`

`w>>4`

`0000`

`0111`

`1010`

`& 0xF`

`0000`

`0000`

`1010`

$q_{1}=\texttt{1010}=-6$ (signed 4-bit)

**(c) WARP SHUFFLE REDUCTION**

$p_{0}$

$p_{1}$

$p_{2}$

$p_{3}$

$\cdots$

$p_{0}{+}p_{1}$

$p_{2}{+}p_{3}$

$(p_{0}{+}p_{1}){+}(p_{2}{+}p_{3}){+}\cdots$

**(d) PRECISION & TENSOR CORES**

**FP32**

8e

23-bit mantissa

**TF32**

8e

10m

**FP16**

5e

10m

13 dropped

Figure 1: Four classes of GPU optimizations from Section 2.1, each of which leads to its own class of bugs.

**Spreading the work across threads.** A GPU can execute thousands of parallel threads that are grouped into _thread blocks_. Each block is composed of _warps_ which are groups of 32 threads that are scheduled together. Threads within a block share a small, fast _shared memory_ and can be synchronized through _barriers_ that make every thread in the block wait until all of them arrive. The simplest way to parallelize the reference kernel is to give each output row to its own thread and group these threads into blocks. Because every row reads the same activation vector, the kernel can also stage tiles of $x$ in shared memory such that each tile is loaded from global memory once and then reused by every thread in the block.

This step can introduce concurrency bugs. For example, if the last tile of a row is only partly full, out-of-range threads without adequate guards will read or write out of bounds. Even guards need to be implemented carefully: if the skipped code contains a barrier, the threads that reach it will deadlock waiting for threads that never arrive. Finally, shared memory introduces its own hazard: if a fast warp stages the next tile while a slow warp is still reading the current one, the slow warp will read a mix of both tiles.

**Unpacking sub-byte weights.** Packed 4-bit weights take a quarter of the memory traffic of half-precision weights, so the kernel loads $W_{\text{pack}}$ as is and unpacks each weight in registers with a shift and a mask. Integer formats such as BitNet [45] go further: they also quantize the activations to 8 bits and accumulate with `dp4a`, which performs four multiply-adds in one instruction and adds four products of signed 8-bit integers to a 32-bit accumulator.

This step can introduce arithmetic bugs. For example, if a buggy kernel drops the mask and keeps only the shift, the decoded weight will contain the bits of every weight above it in the word. Signed formats also need to be handled separately since their 4-bit weights are sign-extended; the shift-and-mask decode that is correct for unsigned weights will turn $-1$ into $15$. Finally, packed dot products can cause integer overflow: each `dp4a` instruction adds at most $4\cdot 128^{2}=2^{16}$ in magnitude, so a signed 32-bit accumulator can overflow after $2^{15}=32{,}768$ steps in an unchecked accumulation loop. In all these cases, the kernel runs to completion and silently returns the wrong answer.

**Splitting each row across a warp.** The one-thread-per-row mapping leaves much of the memory bandwidth unused. Neighboring threads read words a full row apart, preventing memory coalescing. The next optimization assigns each row to a warp, whose 32 threads read 32 consecutive words at each step. This allows the GPU to coalesce these reads into a single memory transaction. Each thread computes a partial sum. The threads combine these sums pairwise in five ($2^{5}=32$) rounds of _shuffle_ instructions that exchange register values within a warp without accessing memory. This is known as _warp reduction_.

This step can introduce numerical errors. IEEE-754 floating-point addition is not associative because it rounds after each operation. By reordering additions, warp reduction can produce a different result than a sequential sum over the same values. Whether this difference matters depends on the values being summed and requires reasoning about rounding at every step. Larger kernels also require reasoning about how errors propagate across operations.

**Trading precision for speed.** Finally, we can trade precision for speed by accumulating in half precision or using hardware approximations for $2^{x}$ and $1/x$. We can also fuse a multiply and an add into a single instruction. For dense matrix multiplications and convolutions, GPU _Tensor Cores_ offer much higher throughput but can use fewer mantissa bits (TF32 retains 10 of FP32’s 23).

Similar to the previous step, this step also introduces numerical errors. For example, a half-precision accumulator (FP16) only has 11 significant bits, so once its running sum reaches 2048, adding 1 no longer changes it. Tensor Cores and fast-math instructions are a black box that compute within a error bound stated in the hardware documentation. Some of these changes are harmless while others lose most of a result’s accuracy, especially when chained together. None of these errors crash or corrupt memory: the kernel returns a plausible number that is simply less accurate.

### 2.2 Why Existing Tools Miss These Bugs

We broadly categorize existing techniques that are used to validate GPU kernels. Table 1 lists the bugs from Section 2.1 and the techniques that can safeguard against each one.

**Numerical Testing.** Most benchmarks and agentic kernel generation frameworks rely on numerical testing. Tests on a few random inputs often miss concurrency and memory corruption bugs that arise only for particular matrix shapes or warp timings. Fixed tests also enable reward hacking, as agents can learn to pass them without computing the correct result [48]. Hidden test suites reduce reward hacking and catch more incorrect kernels [69], but still cover only a sample of inputs.

**Verified Tensor Compilers.** Verified tensor compilers [40, 41] prove loop transformations correct in Rocq, and scheduling languages such as Exo [26] check user-written schedules. However, their models abstract away the GPU entirely. These tools cannot even express thread-block parallelization or shared-memory staging since they do not model threads, blocks, shared memory, or barriers. They also cannot describe sub-byte unpacking or approximations since they model floats as real numbers and treat each array element as a single scalar. As a result, they leave the concurrency and rounding bugs from Section 2.1 unverified.

**Safety and Invariant Checkers.** Safety checkers such as GPUVerify [6], Faial [10], Descend [30], RESOLVE [22], SentryWard [67], and KernelArmor [8] check for data races, out-of-bounds accesses, and divergent barriers. Similarly, Ave [46] uses an SMT solver to check compile-time data-flow invariants during agentic optimization. Collectively, these tools can catch all three concurrency bugs discussed in Section 2.1. However, they do not capture the full semantics of the kernel and thus miss bugs such as missing sign extension and accumulator overflow that violate no concurrency, memory access, or data-flow constraints.

**Equivalence Checkers.** Recent frameworks such as VOLTA [18] and Tatva [58] bring equivalence checking to GPU kernels, much like translation validators Alive2 [42] and MLIR-TV [3] for CPU compilers. They encode the optimized kernel and its reference as logical formulas and check their equivalence using either an SMT solver such as Z3 [14] (Tatva) or a custom decision procedure (VOLTA). In principle, equivalence checking can catch all classes of bugs and prevent reward hacking. However, these tools face three limitations. First, because their solvers cannot infer loop invariants, they unroll every loop and inline every thread. This works for small kernels with limited parallelism but times out on long reductions and realistic grid sizes. Second, they model floating-point values as exact reals and omit hardware approximations, making reordered sums or overflowing kernels appear equivalent despite large numerical errors (Section 5.3). Finally, each candidate requires a fresh solver run whose cost blows up with tile size (Section 5.4), making verification too slow for iterative search.

**Verified GPU Languages.** Verified GPU programming languages such as Kuiper [47, 48] embed dependent types and separation logic in F*/Pulse so developers or LLM agents can write each kernel together with a proof of memory safety, race freedom, and functional correctness. This rules out the concurrency and bit-level bugs from Section 2.1. However, for reductions and contractions Kuiper relies on an idealized real approximation relation that ignores numerical error and does not prove concrete floating-point bounds. Moreover, these are too slow for automated kernel optimization since their per-kernel proofs need human-reviewed to catch agent reward hacks [48].

Table 1: Bug coverage and search properties by approach. ✓: covered; $\sim$: partial; $\times$: unchecked.

|                        | **Test** | **Tensor** | **Safety** | **Equiv.** | **Lang.** | **KCert** |
| ---------------------- | -------- | ---------- | ---------- | ---------- | --------- | --------- |
| Out-of-bounds access   | $\sim$   | $\times$   | ✓          | $\times$   | ✓         | ✓         |
| Barrier deadlock       | $\sim$   | $\times$   | ✓          | $\times$   | ✓         | ✓         |
| Shared-memory race     | $\sim$   | $\times$   | ✓          | $\times$   | ✓         | ✓         |
| Missing mask           | $\sim$   | $\times$   | $\times$   | ✓          | ✓         | ✓         |
| Missing sign extension | $\sim$   | $\times$   | $\times$   | ✓          | ✓         | ✓         |
| Accumulator overflow   | $\sim$   | $\times$   | $\times$   | ✓          | ✓         | ✓         |
| Reordered sum          | $\sim$   | $\times$   | $\times$   | $\times$   | $\times$  | ✓         |
| Precision loss         | $\sim$   | $\times$   | $\times$   | $\times$   | $\times$  | ✓         |
| Reward hack            | $\sim$   | $\times$   | $\times$   | ✓          | $\sim$    | ✓         |
| Scales to real kernels | ✓        | ✓          | ✓          | $\times$   | ✓         | ✓         |
| Fast enough for search | ✓        | ✓          | ✓          | $\times$   | $\times$  | ✓         |
| Hand-tuned speed       | ✓        | $\times$   | ✓          | $\times$   | $\sim$    | ✓         |

### 2.3 Verifying Optimizations Instead of Kernels

Each bug in Section 2.1 can be traced to a particular optimization. Although the same optimizations recur across kernels, the kernel-level verification approaches in Section 2.2 establish their guarantees separately for each kernel. This repeated effort is expensive during search, where many candidates differ by just one optimization or parameter choice.

Our approach is to _verify each optimization once_ and check its preconditions whenever it is applied. Consider the packed dot product in Section 2.1. We can prove once that replacing scalar operations with `dp4a` preserves the result when the operands and reduction length satisfy bounds that prevent accumulator overflow. Each application then checks these bounds along with the pass’s other preconditions. If the guarantees of individual optimizations compose, we can establish correctness for an entire sequence without verifying the resulting kernel from scratch.

Building on prior work in verified compilation [43, 35], we identify five requirements for extending this approach to high-performance GPU kernels, addressing the gaps in Table 1, and supporting efficient search across GPU targets.

- **R1**

_Prove each pass once; compose guarantees._ For a kernel and parameter choice satisfying its preconditions, a pass must preserve safety and termination and refine its input kernel. The guarantees must hold across all permitted inputs, loop bounds, and launch sizes and compose across passes.

- **R2**

_Model concurrency and arithmetic together._ A single execution model must capture threads, shared memory, and synchronization alongside bit-level arithmetic and floating-point rounding.

- **R3**

_Bound numerical error end to end._ Each floating-point rewrite must preserve results bit for bit or provide a proved error bound. These bounds must account for error amplification by subsequent operators and compose into a bound relative to the original reference.

- **R4**

_Support efficient search over verified optimizations._ The compiler must expose the optimization choices used in hand-tuned kernels, including thread mappings, tile sizes, and reduction strategies. Each proposal from an untrusted agent should be checked without invoking a solver, compiling the kernel, or running it on a GPU.

- **R5**

_Reuse proofs across targets._ Each proof must depend only on the hardware capabilities and instruction behavior its pass requires.

## 3 KCert Design

We describe how KCert establishes the correctness of an optimized kernel by checking each proposed transformation. We first define our GPU execution model (Section 3.1) and what it means for one kernel to safely refine another (Section 3.2). We then describe how we verify individual passes and compose their guarantees across rewrites (Section 3), how we keep these proofs tractable (Section 3.4), and which checks and assumptions underlie our guarantees (Section 3.5).

### 3.1 The Model

To reason about a given code, a proof assistant needs a formal model of the execution. In our context, the model defines _what_ a kernel means, e.g., what values each instruction computes, how they read and write memory, and how threads step and synchronize. Choosing the right abstraction level for this model requires care. Existing works in verified tensor compilers [40, 41] build models which abstract away GPU threads, shared memory, and sub-byte packing, so they cannot verify the low-level optimizations needed for peak GPU speed or catch races and bit-packing bugs. At the other extreme, PTX checkers such as VOLTA [18] work on flat assembly, which forces loop unrolling on fixed shapes and makes verification time blow up with tensor size; furthermore, they treat floats as exact reals, missing overflow and rounding errors.

Following verified-compiler models such as CompCert [35] and Vellvm [71] alongside GPU operational semantics such as GPUVerify [6], KCert breaks down specifying the model in terms of the following components. For each, we make design choices that balance expressivity against proof overhead.

**Programs.** A formal model requires a structured representation of the kernel’s code. Unlike equivalence checkers such as VOLTA [18] that analyze flat PTX assembly, KCert parses kernels from MLIR’s [33] structured control flow dialect (`scf`) into an inductive syntax tree in Rocq (Figure 2).

Using MLIR provides several benefits. First, MLIR’s structure, where loops and conditionals are explicit operations with well-defined bounds, step, and body, allows reasoning directly by induction rather than rediscovering them from flat PTX. Second, MLIR lets us express both sequential references and GPU-specific operations (shared memory, warp shuffles, and Tensor Cores) in one single IR. Finally, given its popularity, MLIR provides established lowering pipelines to generate device code across GPU generations and other accelerators without tying our proofs to one vendor assembly format.

⬇

1 **Inductive**`region``:=`

2 `|`**End**`(``results``:`**list**`value``)`

3 `|``Do``(``i``:``instruction``)``(``rest``:``region``)`

4 **with**`instruction``:=`

5 `|``Load``(``dst``view``:``var``)``(``indices``:`**list**`var``)`

6 `|``Store``(``view``src``:``var``)``(``indices``:`**list**`var``)`

7 `|``Barrier`

8 `|`**If**`(``cond``:``var``)``(``yes``no``:``region``)`

9 `|``For``(``lower``upper``step``iv``:``var``)``(``body``:``region``)`

10 `|``...`

Figure 2: Simplified Rocq inductive definition of structured MLIR regions and instructions in KCert.

We prove safety, termination, and refinement (§3.2) by structural induction on the Rocq syntax tree shown in Figure 2. For each node, the proof reuses the guarantees already established for its nested regions. For a loop, we prove an invariant at entry and show that each iteration preserves it. For example, bounding the partial sum after $k$ iterations proves that a 32-bit accumulator never overflows for any permitted loop bound. A single proof thus covers all such bounds without unrolling the loop (**R1**).

**Memory.** Following CompCert [35], we model buffers as fixed-size byte allocations instead of typed tensors [40, 41]. This lets us represent accesses ranging from packed 4-bit weights to 16-byte vector loads. Further, global allocations are visible to all threads executing a kernel, shared allocations to threads within a block, and private allocations only to the owning thread. For each access, the model checks bounds, alignment, and permissions, including block and thread ownership. A store to a read-only buffer or a load from another block’s shared memory, for example, causes a _fault_. We prove that verified kernels never fault (Section 3.2).

**Threads.** Following standard small-step operational semantics [35, 71], we model a kernel launch as a collection of threads and their memory. Each step executes one instruction of one thread or releases a barrier. A run is any valid sequence of steps from the initial state. We allow threads within a warp to advance independently, consistent with NVIDIA’s scheduling model, and our proofs cover all permitted interleavings (**R2**). To establish that threads write to disjoint memory regions, for example, we reason about two arbitrary distinct thread IDs. This lets a single proof cover all permitted grid sizes without enumerating threads (**R1**).

To model individual thread execution, we use an interpreter that takes the thread’s variables, memory, and a step budget. It returns the final memory, reports a fault, or signals budget exhaustion. The budget ensures that the Rocq interpreter terminates. We prove termination separately (Section 3.2).

**Barriers, races.** A thread waits for all threads in its block to reach the same barrier. If one skips it, the others can deadlock. In our model, two threads race if they access overlapping bytes without an intervening barrier and at least one writes (**R2**). We require race freedom even when a target GPU defines the behavior of a particular conflicting access. This avoids formalizing a GPU’s weak memory consistency model [44], keeping proofs independent of how targets resolve conflicts.

**Values.** We represent values as bit vectors. Fixed-width integers wrap on overflow, and a packed 4-bit weight occupies four bits of a word. To reason about numerical error (**R3**), we model IEEE-754 rounding at each standard floating-point operation using Flocq [7]. For fast-math and Tensor Core instructions whose bit-level behavior is only partially specified, we model the operation they approximate, such as $2^{x}$ or matrix multiplication, and state an explicit error bound as a hardware assumption (Section 3.5).

**Harware Target** Rather than hard-coding one GPU architecture into the model, a target profile describes a GPU’s capabilities, resource limits, and hardware assumptions. Examples include support for 128-bit loads, the shared-memory capacity per block, and Tensor Core error bounds. After each rewrite, KCert checks the kernel against the target’s resource limits. A pass proof carries over to any GPU that provides the capabilities and satisfies the assumptions the proof uses (**R5**). We currently support NVIDIA A100 (`sm_80`) and Hopper H100/GH200 (`sm_90a`) profiles.

### 3.2 Refinement

An optimized GPU kernel rarely executes the same steps as its reference: a rewrite may change how work is split across threads, how shared memory is used, or how arithmetic is ordered. Following standard compiler verification [35, 71, 42], we formalize correctness as _refinement_: on every valid _input_, every _outcome_ of an optimized kernel must be an outcome of the _admitted_ reference, either byte for byte or within a stated _numerical policy_. Refinement also enables us to _compose_ passes. Next, we precisely define these terms.

**Inputs.** A GPU kernel is only safe when its caller (such as PyTorch or an inference engine) passes well-formed buffers. Each kernel therefore comes with a caller contract $C$ specifying buffer sizes, alignment, permitted overlap, and valid input ranges. For example, a matrix-vector multiply may require disjoint input and output buffers sized to the matrix dimensions. Each contract also includes a witness, a concrete input satisfying $C$. The witness rules out contradictory preconditions (such as requiring $n<0$ and $n>0$), which would make any claim about all valid inputs vacuously true. Section 3.5 describes what the runtime checks before launch.

**Outcomes.** An _outcome_ is the caller-visible memory after a run completes, ignoring internal thread state, shared memory, and scratch buffers. Let $\mathcal{O}_{i}(S)$ be the set of possible outcomes of kernel $S$ on input $i$. Under the strict policy, $S^{\prime}$ _refines_ $S$ if every outcome of $S^{\prime}$ matches some outcome of $S$ byte for byte on the same input. Formally,

$$
S^{\prime}\sqsubseteq S\iff\forall i\in C,\quad\mathcal{O}_{i}(S^{\prime})\subseteq\mathcal{O}_{i}(S).
$$

In other words, on every valid input, the optimized kernel never produces a result that the reference could not.

**Numerical policies.** Optimizations such as parallel reductions, Tensor Core operations, and hardware approximations change floating-point rounding and cannot preserve outputs byte for byte. A numerical policy $\Pi$ defines a proved _error bound_ for each pass. Under the policy, each outcome of $S^{\prime}$ must match some outcome of $S$ on the same input, up to the specified error bound (R3), while keeping all other caller-visible bytes equal. That is: $S^{\prime}\sqsubseteq_{\Pi}S$.

**Admission.** Outcome inclusion alone would allow a kernel that always deadlocks to trivially refine any reference, since its outcome set is empty ($\mathcal{O}_{i}(S^{\prime})=\emptyset$). KCert closes this gap by requiring every kernel to be _admitted_: for every input satisfying $C$, there exists at least one terminating, fault-free, race-free execution. We check admission for the reference using a verified static checker and require every subsequent pass to preserve it.

**Composition.** Because KCert optimizes a kernel by applying many passes in sequence, refinement must compose across rewrites. Strict refinement composes naturally: if every outcome of $S_{2}$ is an outcome of $S_{1}$, and every outcome of $S_{1}$ is an outcome of $S_{0}$, then every outcome of $S_{2}$ is also an outcome of $S_{0}$. Bounded numerical refinement composes similarly: if $S_{1}$ stays within $\varepsilon_{1}$ of $S_{0}$ and $S_{2}$ stays within $\varepsilon_{2}$ of $S_{1}$ on the same outputs, the triangle inequality bounds the total error by $\varepsilon_{1}+\varepsilon_{2}$: $S_{1}\sqsubseteq_{\varepsilon_{1}}S_{0},\quad S_{2}\sqsubseteq_{\varepsilon_{2}}S_{1}\ \Longrightarrow\ S_{2}\sqsubseteq_{\varepsilon_{1}+\varepsilon_{2}}S_{0}.$ If a rewrite changes an intermediate value in a multi-stage pipeline, we propagate its error bound through downstream stages using Lipschitz constants proved for eleven operator families. Composing these per-stage error bounds gives a concrete end-to-end error bound on the final outputs, which can be gated against a user-set bound.

### 3.3 Verified Passes

⬇

1 **Record**`proved_pass``:=``{`

2 `pass_check``:``program``$\scriptstyle\rightarrow$``params``$\scriptstyle\rightarrow$`**bool**`;`

3 `pass_rewrite``:``program``$\scriptstyle\rightarrow$``params``$\scriptstyle\rightarrow$`**option**`program``;`

4 `pass_preserves``:``$\scriptstyle\forall$``S``$\scriptstyle\theta$``S``’,`

5 `admitted``S``$\scriptstyle\rightarrow$``pass_check``S``$\scriptstyle\theta$``=`**true**`$\scriptstyle\rightarrow$`

6 `pass_rewrite``S``$\scriptstyle\theta$``=`**Some**`S``’``$\scriptstyle\rightarrow$``admitted``S``’;`

7 `pass_refines``:``$\scriptstyle\forall$``S``$\scriptstyle\theta$``S``’,`

8 `admitted``S``$\scriptstyle\rightarrow$``pass_check``S``$\scriptstyle\theta$``=`**true**`$\scriptstyle\rightarrow$`

9 `pass_rewrite``S``$\scriptstyle\theta$``=`**Some**`S``’``$\scriptstyle\rightarrow$``refines``S``’``S``}.`

Figure 3: A verified KCert pass in Rocq (simplified).

In KCert, each optimization is a _pass_ that rewrites an admitted kernel $S$ into a new kernel $S^{\prime}$. A pass is invoked by the search agent, which supplies parameters $\theta$ that select where the rewrite applies and how it is tuned. Since the agent is untrusted, a request may name a site at which the rewrite would be incorrect. Each pass therefore pairs its rewrite, `pass_rewrite`, with an executable validator, `pass_check`, which decides whether the rewrite may be applied to $(S,\theta)$. Figure 3 shows an example of a pass in Rocq.

The correctness of a pass is stated by two theorems that hold for every admitted kernel and every request that its validator accepts. First, `pass_preserves`, establishes that $S^{\prime}$ is admitted, which is the premise that the next pass requires. Second, `pass_refines`, establishes that $S^{\prime}$ refines $S$ under the pass’s numerical policy (**R1–R3**). The validator may therefore reject a request whose rewrite would have been correct, but it cannot accept one that yields an unsafe or incorrect kernel. The record type fixes the statements of both theorems, so a pass that an agent adds to the library (Section 4.2) must prove exactly what every existing pass proves.

To apply passes during search without invoking Rocq, we extract the admission checker, validators, and rewrites to OCaml and compile them into a standalone binary. This ensures that the functions executed during search are those we verified. Checking each proposal takes milliseconds and requires no solver call, kernel compilation, or GPU runs (**R4**).

### 3.4 Keeping Proofs Tractable

Each pass proof would need to cover every thread interleaving and every shared-memory copy. KCert uses two techniques to keep proofs small, independent, and tractable.

**Prove ownership once.** Most passes are local optimizations that do not change how threads interact. For example, all optimizations applied after parallelization in Section 4.4 only rewrite each thread’s local computation. Rather than re-proving race freedom and barrier alignment in every pass, KCert proves them only in passes that change the threading model (R1). KCert then attaches an _ownership certificate_ to the transformed kernel. Any later local pass only needs a proof showing that its transformation computes the same result inside its owned slice.

**Prove contractions one tile at a time.** Fast matrix multiplication and convolution kernels operate on tiles where threads often read data written by other threads. Rather than proving shared-memory boilerplate in every pass, KCert defines a tile-level model whose interpreter steps once per output tile rather than once per thread. Each tile-level pass only proves that its schedule computes the right output tile (coordinate mappings, boundaries, strides, and accumulation order). Passes select a composite block and never reason about barriers, fences, or printer details. Instead, we model each printer’s shared-memory pipeline (including asynchronous Hopper copies) in a state machine and prove that every composite block is hazard-free and delivers the tiles the tile model expects.

### 3.5 Trust boundaries in KCert

KCert’s guarantee depends on checks and assumptions that lie outside its proofs, which this section makes explicit.

**Proved in Rocq.** Beyond the pass theorems of Section 3 and their composition, we prove that the admission and contract checkers are sound, so a reference that the admission checker accepts is admitted and launch arguments that the contract checker accepts satisfy $C$. KCert introduces no axioms of its own and relies only on Rocq’s standard real-number axioms and on Flocq [7] for its floating-point proofs. An automated merge gate verifies this by running `Print Assumptions` and rejecting any `Admitted` proof, unlisted axiom, or unreviewed edit to protected specification files.

**Launch checks.** Before a kernel is launched, KCert’s launch wrapper or an external caller checks the contract $C$. Buffer sizes, alignment, and non-aliasing are always checked, in constant time for a fixed number of buffers. Some floating-point passes also require finite inputs of bounded magnitude to prevent overflow of the FP32 accumulator, such as $|x|<2^{54}$ for our TF32 Tensor Core GEMM pass. Checking such a range requires an $O(n)$ scan of the input tensors, and the bounds lie far above typical ML weights and activations. KCert therefore makes the scan optional; when it is skipped the range requirement becomes a caller obligation.

**Hardware hypotheses.** Proofs that involve fast-math or Tensor Core instructions are conditional on the error bounds assumed for those instructions (Section 3.1). We test each assumed bound on the target GPU, which can falsify it but cannot establish it for all inputs. On the A100, these tests found that `div.approx.f32` and `lg2.approx.f32` exceed NVIDIA’s documented error bounds, and on both the A100 and the GH200 they found that TF32 Tensor Cores flush small subnormal inputs to zero. We use the measured bounds for the two instructions and model the flushing with an explicit $2^{-126}$ error term.

**Trusted computing base.** We assume that the MLIR printer emits each modeled operation faithfully and that the printed operations behave as the model specifies. We also trust Rocq’s proof checker and extraction, the OCaml compiler, and the MLIR parser, and, downstream of KCert, `mlir-opt`, LLVM, `ptxas`, the CUDA driver, and the GPU hardware. Finally, we also trust the input specification: the reference kernel, $C$, and $\Pi$. Because the reference is plain sequential MLIR, it is easy for humans to inspect.

**Validation.** To check that the model agrees with real GPUs, we compare the extracted Rocq interpreter with execution on the A100 and GH200, run PTX litmus and MLIR round-trip tests, and check emitted shared-memory kernels with `compute-sanitizer` and adversarial tests. Across 13 conformance kernels, over 1,000 edge-case inputs, 71 litmus cases, and all 41 modeled operations, every check passes with zero mismatches or sanitizer errors.

## 4 Optimizing Kernels with KCert

**1. OPTIMIZE ANY KERNEL (FAST AGENTIC SEARCH, NO SOLVER OR PROOF CALLS)**

**2. EXTEND SHARED LIBRARY (LLM + ROCQ, NO HUMAN PROOF REVIEW)**

**3. SPEC (HUMAN REVIEWED)**

**Reference MLIR** Contract & policy

**KCert Compiler** Validate & apply schedule

**Verified MLIR** Refines ref (exact / FP bound)

**Lower & Profile** LLVM/PTX $\to$ GPU

**Optimized** **Kernel**

**Untrusted Search Agent / Autotuner (finds fast schedules of existing verified passes)**

Accept

Lower

Best

Pass

schedule

Reject

Latency & regs

**Shared Pass Library** Extracted OCaml binary (reused across kernels)

**Rocq Proof Checker** Proves safety & refinement once per pass

**Compiler Agent** Writes rewrite, validator & proof

**Formal GPU Model** MLIR, threads, barriers, memory & GPU profiles

Missing pass

(on demand)

Pass + proof

Proof error

Add &

extract

Verified passes

Spec

change

MLIR & GPU semantics, target capabilities

Figure 4: Optimizing a kernel with KCert.

Because every kernel KCert emits is safe and refines its reference (Section 3), an untrusted agent or autotuner can focus on performance. Figure 4 shows the optimization workflow. **(1)** Search begins with a sequential reference MLIR kernel, a caller contract $C$, a target GPU profile, and a numerical policy $\Pi$. **(2)** The search agent proposes a pass schedule, specifying the application site and tuning parameters $\theta$ for each pass. **(3)** KCert checks each pass’s preconditions and returns the rewritten kernel or a rejection reason. **(4)** The agent profiles promising candidates to guide further optimization (Section 4.1). **(5)** If the library lacks an optimization, a compiler agent writes and proves the missing pass for reuse across searches (Section 4.2). We illustrate this workflow in Section 4.4 using the quantized GEMV kernel from Section 2.1.

### 4.1 Agentic Search Over Verified Passes

The proofs make every pass safe, but they do not say which passes to apply or with which parameters. KCert exposes thread mappings, tile sizes, vector widths, reduction strategies, and other optimization choices as parameterized passes that an untrusted search procedure can freely combine (R4). KCert does not define any fixed search algorithm and can work with any search framework, agentic or otherwise, like beam search, MCTS, evolutionary methods, and reinforcement learning. A weak search strategy can only find a slower kernel; it cannot produce an unsound one. To show that KCert can be easily plugged into existing agentic optimization frameworks, we adapt AccelOpt [68] and CudaForge [70] to emit KCert pass schedules instead of raw CUDA in Section 5.3.

Our primary evaluation uses a simple search driver (Figure 4) where an LLM works with beam search. Each search state is an admitted kernel together with its pass sequence. The LLM inspects the current IR, hardware telemetry (latency, registers, and shared memory), and validator rejection messages to propose pass sequences and parameter ranges, while beam search explores competing tile, block, and vectorization schedules in parallel and keeps the top-$k$ candidates at each depth. To avoid wasting GPU time, candidates go through tiered filtering: KCert’s validator checks each proposal for correctness in milliseconds, compilation discards schedules that exceed register or shared-memory limits, and only surviving candidates run on the GPU.

### 4.2 Growing the Pass Library

Table 2: KCert’s verified passes, grouped by role. The first five groups form the strict single-stage catalog (62 passes); the sixth is the numerical single-stage catalog (16 passes); the last covers multi-stage graph and subgraph passes (18 passes).

| **Group**                         | **#** | **What they do**                                               | **Main proof obligation**                        |
| --------------------------------- | ----- | -------------------------------------------------------------- | ------------------------------------------------ |
| Parallel and loop mapping         | 14    | Map loops to threads and blocks; tile; vectorize; unroll       | One owner per output; in-bounds indices          |
| Memory and scheduling             | 12    | Hoist loads; sink stores; read-only cache; narrow indices      | No aliasing; read-only lifetimes; 32-bit indices |
| Sub-byte and SIMD packing         | 7     | Unpack 4-bit weights; pack FP16 pairs; `dp4a` and ternary dots | Bit-extraction identity; no overflow             |
| Warp, block, and grid collectives | 7     | Warp fold trees; row softmax and LayerNorm; persistent RNNs    | Full-mask shuffles; grid barriers; ordered folds |
| Tile-level contractions           | 22    | Ordered FP32 tiles; TF32 `mma` and `wgmma`; fused epilogues    | Exact $k$-order; smem hazards; zeroed edges      |
| Numerical single-stage catalog    | 16    | Widening FMA; parallel FP16/BF16/FP8 reductions                | Exact FMA; Flocq error bounds; ordered carries   |
| Multi-stage graph and subgraphs   | 18    | Stage fusion; layout/split-$K$ expanders; attention; norms     | Dependency preservation; error composition       |

When search over existing passes plateaus below baseline performance, the agent inspects the profiler trace and baseline kernels to identify the missing optimization. Before investing in a proof, it prototypes the MLIR rewrite and times it on the GPU to confirm a speedup. If the rewrite is effective and reusable across problems, the agent submits a pass request to a separate compiler agent that formalizes and proves the pass. The core specification is locked against edits during this step, so once Rocq checks the proofs, the new pass requires no human review. It is extracted into the KCert binary and becomes permanently available to the search agent across all future workloads.

We used KernelBench [51] to bootstrap KCert’s pass library with this loop. On each task, we stopped once search reached a win or parity against the PyTorch baseline, or when closing a remaining gap would have required a narrow, one-off pass rather than a reusable transformation. Table 2 groups the resulting 96 verified passes by optimization family.

### 4.3 Extending the Model

Occasionally, a needed pass is not expressible in the current model because the model lacks an underlying hardware feature. We started with a minimal Rocq model covering structured MLIR loops, byte-level memory, and basic thread launches. We then extended it when a new pass required a missing hardware feature: sub-byte unpacking for quantized decode, Flocq rounding for reductions, tile semantics for Tensor Cores, etc. Unlike adding an ordinary pass in Section 4.2, extending the model modifies the trusted specification and requires a human review to merge. AI coding agents helped draft the Rocq definitions, and we designed and reviewed each extension as it was added.

### 4.4 Case Study: Quantized GEMV

We return to the 4-bit AWQ matrix-vector multiply in Section 2.1. Starting from the single-thread reference kernel, the search agent applies seven passes. The first pass splits each row’s sum into 32 interleaved partial sums and a pairwise reduction tree. The second maps those partial sums to a warp and lowers the tree to warp shuffles. Two mapping passes group four warps per block and assign two rows to each warp. The fifth pass fuses the loops over the two rows. The sixth unpacks two 4-bit weights at a time using packed FP16 arithmetic. The seventh replaces eight scalar FP16 activation loads with a single 16-byte load.

The last pass illustrates what KCert checks during search and what it proves once. For a proposed vector load, the validator checks that the address meets the 16-byte alignment requirement. If it cannot establish alignment, the agent can try a narrower load. The pass proof establishes that whenever the preconditions hold, the wide load is in bounds and returns the same eight values as the scalar loads it replaces.

The first, second, and sixth passes rule out the remaining bugs in Figure 1. The reassociation proof bounds the rounding error that interleaving and pairwise reduction can introduce; parallelization proof establishes that accesses stay in bounds and that no interleaving causes a race or barrier deadlock; unpacking proof establishes that each decoded weight matches the four bits selected by the reference `0xF` mask.

Passes two through seven preserve results bit for bit, so composing the seven passes guarantees that the final kernel stays within the first pass’s proved error bound. Profiling the resulting $4096\times 4096$ kernel on the A100 gives a latency of $10.40\,\mu$s, compared with $12.24\,\mu$s for vLLM’s Marlin kernel.

## 5 Evaluation

Table 3: KCert KernelBench geometric mean speedups on A100 and GH200 under matched TF32 settings. W/P/L counts wins ($>1.0\times$), parity ($\geq 0.95\times$), and losses against the _faster_ of Eager and Compile.

|         |           |            | **PyTorch Default** |               |               | **PyTorch TF32 On** |               |               |
| ------- | --------- | ---------- | ------------------- | ------------- | ------------- | ------------------- | ------------- | ------------- |
| **GPU** | **Level** | **Scored** | **Eager**           | **Compile**   | **W / P / L** | **Eager**           | **Compile**   | **W / P / L** |
| A100    | Level 1   | 100 / 100  | 1.698$\times$       | 1.388$\times$ | 83 / 16 / 1   | 1.703$\times$       | 1.392$\times$ | 89 / 8 / 3    |
| A100    | Level 2   | 100 / 100  | 1.931$\times$       | 1.323$\times$ | 78 / 22 / 0   | 1.965$\times$       | 1.313$\times$ | 67 / 25 / 8   |
| A100    | Level 3   | 50 / 50    | 1.312$\times$       | 1.221$\times$ | 38 / 5 / 7    | 1.195$\times$       | 1.262$\times$ | 20 / 11 / 19  |
| GH200   | Level 1   | 100 / 100  | 1.700$\times$       | 1.421$\times$ | 86 / 10 / 4   | 1.724$\times$       | 1.427$\times$ | 92 / 8 / 0    |
| GH200   | Level 2   | 100 / 100  | 2.097$\times$       | 1.331$\times$ | 58 / 36 / 6   | 2.202$\times$       | 1.347$\times$ | 73 / 25 / 2   |
| GH200   | Level 3   | 50 / 50    | 1.470$\times$       | 1.279$\times$ | 38 / 3 / 9    | 1.227$\times$       | 1.104$\times$ | 18 / 3 / 29   |

We evaluate KCert along four axes:

- •

**RQ1 (Expressivity):** Can formally verified transformations express the optimizations needed to match or beat ML compilers and hand-tuned libraries?

- •

**RQ2 (Agent usability):** Can an agentic framework use KCert’s verified pass interface to optimize kernels? How does it compare to generating raw CUDA in terms of cost, speed, performance, and correctness?

- •

**RQ3 (Verification cost):** How fast is KCert’s validation during search, and how does it scale with kernel length, loop bounds, and GPU grid size?

- •

**RQ4 (Proof effort and generalization):** How much proof effort does a new KCert pass require, how much can AI agents automate, and how well do verified passes generalize across GPU generations?

### 5.1 Performance and Expressivity of KCert

We bootstrapped KCert’s pass library and model on an NVIDIA A100-PCIe-80GB GPU using the workflow described in Sections 4.2 and 4.3, and then extended the sweep to a Hopper GH200-120GB GPU (Section 5.2).

**Performance** Following KernelBench-Verified [69], we evaluate all 250 KernelBench tasks against PyTorch Eager and `torch.compile` (which delegate matrix multiplications and convolutions to cuBLAS, cuDNN, and CUTLASS) under two precision settings: PyTorch defaults, which run matrix multiplications in strict FP32 while allowing TF32 Tensor Cores for convolutions, and full TF32, which enables TF32 Tensor Cores for both. The KCert kernels we compare also obey these rules for each setting. Under each setting, we time every kernel on three random seeds and compare it against the faster of Eager and `torch.compile`: a task counts as a _win_ when KCert achieves $>1.0\times$ speedup on every seed, _parity_ at $\geq 0.95\times$, and a _loss_ otherwise. The reference MLIRs were generated by tracing the Pytorch module into a stage graph followed by a deterministic lowering.

Table 3 summarizes the results. Under PyTorch’s default settings, _KCert kernels achieve geometric mean speedups of 1.31–2.10$\times$ over PyTorch Eager and 1.22–1.42$\times$ over `torch.compile` across the three levels and H1200 and A100 GPUs_. In terms of individual kernels, kernels constructed with verified passes in KCert win or reach parity on 389 of the 400 Level 1 and Level 2 results, which cover 200 tasks on two GPUs, and on 84 of the 100 Level 3 results. Enabling TF32 leaves the outcome on Levels 1 and 2 largely unchanged, with wins or parity on 387 of the 400 results. Across all three levels, the geometric mean speedups with TF32 enabled are 1.20–2.20$\times$ over Eager and 1.10–1.43$\times$ over `torch.compile`.

Most losses occur on Level 3 networks with TF32 enabled, where KCert trails the baseline on 19 of 50 networks on A100 and 29 of 50 on GH200. With TF32 enabled, PyTorch dispatches large matrix multiplications to hand-tuned cuBLAS and CUTLASS Tensor Core kernels specialized for a wide range of tile shapes and fused epilogues. These losses reflect specialized passes we have yet to add due to time and token budgets. Throughout the sweep, we encountered no optimization we could not express in our model or prove correct. Section 5.4 shows how an agent closed one such gap by adding a pass in 76 minutes at an API cost of $45.36.

**Guarantees.** Every KCert kernel in Table 3 is produced by verified passes, so its correctness follows from the pass proofs independently of testing. Each pass establishes bit-exact equivalence or an explicit error bound, subject to the hardware hypotheses in Section 3.5. For most kernels, the proved bound falls below KernelBench’s $10^{-2}$ tolerance (87.5% of 248 certified tasks under TF32; median $1.96\times 10^{-3}$, p95 $0.10$, p99 $0.78$, max $7.72$). Worst-case bounds can exceed $10^{-2}$ across normalizations, which amplify errors by $1/\sqrt{\epsilon}$ near zero variance, and in deep Level 3 networks, even when individual stages have tight bounds. Our TF32 kernels omit runtime value-range checks (Section 3.5).

We also run KernelBench’s correctness check, which compares each kernel’s output against PyTorch Eager on sampled inputs at a tolerance of $10^{-2}$. All but two of the 250 kernels pass. The exceptions are two ill-conditioned Level 3 Mamba2 networks, where PyTorch’s own FP32 output differs from an FP64 evaluation by over $100\times$ the tolerance. Agreement with FP32 is therefore a poor measure of accuracy on these networks. We instead compare both implementations against FP64 and require that KCert’s error not exceed PyTorch’s.

### 5.2 Extending KCert

We discuss how KCert can be extended to express complex hand-tuned algorithms, kernels with different floating-point formats and different hardware.

**Expressing hand-tuned algorithms.** Beyond loop and memory rewrites, we expressed several hand-tuned algorithms as a sequence of verified KCert passes with proved error bounds. These include online softmax [49], Winograd $F(2\times 2,3\times 3)$ convolution [34], persistent RNN, LSTM, and GRU layers [16], and tiled TF32 matrix multiplication. These passes contribute to end-to-end wins on the KernelBench Level 3 tasks. The persistent-layer pass, for example, yields speedups of 1.05–2.61$\times$ in strict FP32 on eight Level 3 LSTM and GRU tasks on GH200.

**Quantization kernels.**

Table 4: Quantized LLM matrix-vector (GEMV) decode latency and speedup over upstream CUDA baselines across 3 seeds on NVIDIA A100-PCIe-80GB ($4096\times 4096$, group size 128 for 4-bit; $2560\times 2560$ for BitNet and Bonsai).

| **Format**     | **Bits** | **Baseline**     | **Guarantee** | **Speedup**  |
| -------------- | -------- | ---------------- | ------------- | ------------ |
| AWQ [39]       | 4b       | Marlin [21]      | Error bound   | 1.22$\times$ |
| GPTQ [20]      | 4b       | Marlin [21]      | Error bound   | 1.05$\times$ |
| QLoRA NF4 [15] | 4b       | `bitsandbytes`   | Error bound   | 1.30$\times$ |
| BitNet [45]    | 1.58b    | Microsoft BitNet | Bit-exact     | 1.23$\times$ |
| Bonsai Q1      | 1b       | `llama.cpp`      | Error bound   | 1.12$\times$ |

§ 2.1 showed quantized LLM decode relies on fragile bit-unpacking logic. Typically, inference engines ship with hand-tuned CUDA libraries for each quantization format. With KCert, we could express Marlin-style decode as a sequence of passes reusable across quantization formats. These include scheduling passes for thread mapping, weight-and-scale load fusion, accumulator splitting, and loop unrolling. Format-specific primitives also generalize: packed 4-bit unpacking transfers directly from AWQ [39] to GPTQ [20], and constant-memory lookup tables transfer from QLoRA NF4 [15] to Bonsai. _KCert outperforms hand-tuned baselines across all five formats by up to $1.3\times$ (Table 4), with proved bit-exact results for BitNet and fixed error bounds for AWQ, GPTQ, NF4, and Bonsai._

**Extending to new targets.** Capability-based target profiles make extending KCert across GPU architectures from Ampere A100 to Hopper GH200 straightforward. As Hopper’s capabilities are a superset of Ampere’s, all 90 of 91 Ampere passes carried over unchanged without requiring new proof effort. Adding Hopper support required 1.7k lines of new specification definitions to review (target profile, `wgmma` instruction, and TMA engine) and $\approx 2$k lines of Hopper MLIR printer support. AI coding agents then wrote and proved 5 new Hopper-only passes and ran schedule search on GH200.

### 5.3 Compatibility with Agentic Search

We study if existing agentic frameworks can optimize kernels through KCert’s pass interface and how the search compares against generating raw CUDA. We integrate with two frameworks, AccelOpt [68] and CudaForge [70], by having each framework emit KCert pass sequences instead of CUDA source. AccelOpt performs beam search (5 iterations, beam width 2, breadth 2, and up to 3 repair attempts per failure), whereas CudaForge runs a sequential Coder/Judge loop for 10 rounds. Both are driven by Claude Sonnet 5.5 (one run per task) and are evaluated on the 25-task KernelBench subset from the CudaForge paper (10 Level 1, 10 Level 2, and 5 Level 3 tasks), on the A100 with TF32 enabled. The raw CUDA and KCert configurations share the same search budget and evaluation harness. To restrict the comparison to custom kernels, we do not allow delegating computation to PyTorch or cuDNN in the CUDA arm (our search prompt reflects this). After the search completes, we run hidden correctness checks (shifted input distributions, reward-hack probes [32, 69]) that are withheld during search.

Table 5: Agentic search performance on 25 KernelBench tasks.

|                               | **AccelOpt**     |              | **CudaForge**    |              |
| ----------------------------- | ---------------- | ------------ | ---------------- | ------------ |
| **Metric**                    | **CUDA**         | **KCert**    | **CUDA**         | **KCert**    |
| Hidden pass (of 25)           | 21               | **25**       | 22               | **25**       |
| $\text{fast}_{1}$ (vs. Eager) | 15               | **20**       | 13               | **21**       |
| Eff. geomean (Eager)          | **1.76$\times$** | 1.63$\times$ | **1.64$\times$** | 1.63$\times$ |
| Eff. geomean (compile)        | **1.47$\times$** | 1.18$\times$ | **1.22$\times$** | 1.17$\times$ |
| Input tok. (uncached)         | 5.6M             | **3.9M**     | 2.9M             | **1.8M**     |
| Input tok. (cached)           | 0                | 81.0M        | 0                | 49.2M        |
| Output tokens                 | 5.2M             | **1.9M**     | 2.3M             | **1.0M**     |
| Total API cost                | $62.72           | **$37.29**   | $29.16           | **$20.27**   |
| Median wall / task            | 41 m             | **17 m**     | 20 m             | **11 m**     |

_KCert kernels pass hidden correctness checks on all 25 tasks in both frameworks (Table 5). Raw CUDA kernels fail on 4 of 25 tasks in AccelOpt and 3 of 25 in CudaForge (`L2_13`, `L1_72`, and `L2_21`), despite passing the tests available during search on the fixed seed._ Table 6 details the hidden checks and AccelOpt’s four CUDA failures: One out-of-bounds access and three floating-point errors.

Table 6: Correctness of AccelOpt kernels on hidden tasks.

| **Hidden Check**          | **CUDA Fails**        | **VOLTA**  | **KCert**  |
| ------------------------- | --------------------- | ---------- | ---------- |
| `fresh_seed ($\times 2$)` | `L3_5`                | Limited    | Proved     |
| `zeros`                   | None                  | Limited    | Proved     |
| `negatives`               | None                  | Limited    | Proved     |
| `scale_1e3`               | `L1_72, L2_21, L2_13` | No (reals) | Proved     |
| `scale_1e-3`              | None                  | No (reals) | Proved     |
| `wide_range`              | `L1_72, L2_21, L2_13` | No (reals) | Proved     |
| Hack probes (5)           | None                  | No         | Impossible |

The table also indicates which of these failures VOLTA’s formal model [18] and KCert can rule out statically. Because VOLTA models floats as real numbers, it cannot detect the three floating-point failures, and it detects out-of-bounds accesses only when tile sizes, branch targets, and memory addresses are statically known for a single thread block. KCert’s verified passes rule out both failure classes.

_KCert also makes search cheaper: LLM API cost decreases by 41% in AccelOpt and by 30% in CudaForge, and median wall time per task decreases by 2.4$\times$ and 1.8$\times$._ This is primarily because KCert’s pass interface produces far fewer broken candidates (8/250 rejected schedules or launch-limit errors in CudaForge, 3.2%, vs. 50/250 failed rounds, 20.0%, for raw CUDA). Further, KCert rejects invalid schedules on the CPU before compiling or running them on the GPU. The prompts for the CUDA arm are uncached as they were shorter than Bedrock’s caching threshold.

Kernels found with KCert are about as fast as the ones written directly in CUDA. _The geometric mean speedup of KCert over Eager, which counts failed tasks as $1.0\times$, is slightly lower than CUDA across both frameworks._ This is because raw CUDA uses optimizations that KCert’s pass library does not yet cover. Adding these passes and rerunning AccelOpt raises the speedup to $1.74\times$ over Eager and $1.25\times$ over `torch.compile` at similar cost and wall time, and Section 5.4 describes one such pass in detail.

Table 7: Agentic search performance on 10 TritonBench tasks.

|                               | **AccelOpt**     |                  | **CudaForge** |                  |
| ----------------------------- | ---------------- | ---------------- | ------------- | ---------------- |
| **Metric**                    | **CUDA**         | **KCert**        | **CUDA**      | **KCert**        |
| Hidden pass (of 10)           | 8                | **10**           | 8             | **10**           |
| $\text{fast}_{1}$ (vs. Eager) | 6                | **7**            | 6             | **7**            |
| Eff. geomean (Eager)          | 2.24$\times$     | **2.43$\times$** | 2.03$\times$  | **2.42$\times$** |
| Eff. geomean (compile)        | **1.48$\times$** | 1.40$\times$     | 1.35$\times$  | **1.39$\times$** |
| Input tok. (uncached)         | 1.6M             | **0.7M**         | 0.9M          | **0.5M**         |
| Input tok. (cached)           | 0                | 36.4M            | 0             | 21.5M            |
| Output tokens                 | 1.2M             | **0.5M**         | 0.5M          | **0.3M**         |
| Total API cost                | $15.56           | **$10.13**       | $6.98         | **$6.53**        |
| Median wall / task            | 34 m             | **11 m**         | 25 m          | **8 m**          |

Since, KCert’s pass library is bootstrapped on KernelBench, we repeat the same experiment on 10 held out TritonBench operators that have zero overlap with KernelBench (such as SwiGLU, GeGLU, RoPE, fused residual-RMSNorm, and Mamba2 chunk-state). As Table 7 shows, KCert passes hidden checks on all 10 tasks in both frameworks, outperforms raw CUDA on effective geometric mean, and optimizes kernels $3.0\times$ to $3.2\times$ without needing new passes.

### 5.4 Proof Generation and Verification Cost

KCert verifies each pass once in Rocq and checks symbolic preconditions during search, so validation cost does not grow with loop bounds or GPU grid size.

**Proof effort.** Verified compilers such as CompCert [35] have historically required years of expert proof engineering. KCert comprises roughly 704k lines of Rocq across 96 passes, shared analyses, proofs, and tests. Excluding roughly 5k lines of MLIR printer code (Section 3.5), human review was limited to 16.5k lines defining GPU semantics, MLIR syntax, numerical error bounds, and target profiles. AI coding agents wrote all remaining proofs autonomously, requiring no human review because Rocq checks each proof against our specification. Developing the entire pass library would have cost roughly $50k in LLM tokens at API prices, though subscription pricing substantially reduced our actual cost.

Table 8: GEMM verification time: VOLTA vs. KCert

| **GEMM Shape**               | **VOLTA** | **KCert** |
| ---------------------------- | --------- | --------- |
| $32\times 32\times 32$       | 11 s      | 2.95 ms   |
| $64\times 32\times 32$       | 63 s      | 2.95 ms   |
| $64\times 64\times 32$       | 440 s     | 2.97 ms   |
| $4096\times 4096\times 4096$ | N/A       | 3.04 ms   |

**Scaling with problem size and grid size.** Post-hoc checkers like VOLTA [18] fix concrete shapes and unroll loops, so verification cost grows sharply with problem size. In Table 8, VOLTA jumps $40\times$ from 11 s to 440 s between $32\times 32\times 32$ and $64\times 64\times 32$, while KCert stays flat at 3.0 ms up to $4096^{3}$. _Cost also stays flat with grid scaling at 4.9 to 5.2 ms from 27,648 threads to 2.2 trillion threads._

Table 9: Median per-candidate evaluation time on AccelOpt tasks.

| **Level**               | **Verify** | **Build**  | **GPU**    | **Total**  |
| ----------------------- | ---------- | ---------- | ---------- | ---------- |
| Level 1 (1 stage)       | 1.19 s     | 0.08 s     | 10.94 s    | 12.9 s     |
| Level 2 (2–6 stages)    | 1.44 s     | 0.18 s     | 6.68 s     | 9.0 s      |
| Level 3 (25–145 stages) | 6.39 s     | 1.25 s     | 34.56 s    | 40.8 s     |
| **All 25 tasks**        | **1.58 s** | **0.23 s** | **9.44 s** | **12.7 s** |

**Compile and verification cost during search.** Table 9 breaks KCert’s per-candidate evaluation time across all 25 AccelOpt tasks (Section 5.3). Across all 578 candidates, KCert takes a median of 12.7 s per candidate: 1.58 s for full verification and replay, 0.23 s for native MLIR-to-cubin compilation, and 9.44 s for GPU timing. Verification and compilation together account for under 15% of per-candidate evaluation time and scale smoothly with pipeline depth, from 1.19 s verification on single-stage Level 1 kernels to 6.39 s on full Level 3 networks spanning up to 145 stages and 208 passes. Zero verified candidates failed GPU accuracy checks. 28 invalid schedules were rejected on the CPU before touching the GPU (median 0.73 s on Level 1 and 1.62 s on Level 3).

**Case study: adding a new pass.** To measure per-pass effort, we closed a gap from our AccelOpt evaluation (Section 5.3). On KernelBench Level 2 Task 13 (a 3D transposed convolution followed by a depth mean), raw CUDA reached $20.58\times$ over TF32 PyTorch while KCert initially only reached $10.49\times$. The CUDA kernel reduced the 3D convolution to a much cheaper 2D one by summing along the depth dimension first. KCert had no algebraic pass to commute a reduction across a convolution like this. We used an AI coding agent (Claude Opus 5.5 running in Claude Code) to add and prove this transformation as a pass. The agent added 3,409 lines of verified code with no changes to our core specification (so no human review was needed). This took 1 hour 16 minutes of API time and cost $45.36 in API prices. When we reran that task with the updated compiler, the AccelOpt agent was able to use the new pass to cut Task 13 from 1.580 ms to 1.037 ms.

## 6 Related Work

**Verification.** KCert extends the verified compilation approach of CompCert [35], Vellvm [71], and CakeML [31] from sequential code to concurrent GPU kernels. Concurrent verified compilers [54, 29] target CPU code. MLIR verification dialects [19] use SMT solvers to check peephole rewrites without modeling GPU concurrency or floating-point error. Gappa [13], Daisy [12], Herbie [52], VCFloat2 [2], and Icing [5] analyze, reduce, or bound rounding errors in scalar programs. KCert uses Flocq [7] to prove per-pass error bounds and compose them across GPU pipelines.

**Kernel generation.** Scheduling languages such as Halide and Exo [53, 9, 57, 24, 27] and ML compilers such as Ansor and TileLang [72, 55, 64, 56, 62, 25] generate kernels without verification. TASO [28] and Mirage [66] verify algebraic rewrites of tensor graphs, abstracting away rounding, bit packing, and thread interactions. KCert complements agentic kernel generation frameworks [37, 4, 65, 70, 23, 68, 17, 38, 61] by allowing them to operate over verified passes instead of CUDA.

## 7 Conclusion

KCert shows that GPU kernels can be formally verified without giving up performance or search speed. It proves 96 reusable MLIR-to-MLIR passes once in Rocq and extracts validators that check each search step in milliseconds, so neither the agent that searches nor the agent that writes new passes has to be trusted. On KernelBench, KCert achieves geometric mean speedups of up to $2.10\times$ over PyTorch Eager and $1.42\times$ over `torch.compile`, and of $1.05\times$ to $1.30\times$ over hand-tuned kernels on five quantized LLM decode formats. Driven by AccelOpt, it passes hidden correctness checks on all 25 tasks, where raw CUDA fails on 4, and completes each search $2.4\times$ faster. Because new passes need no human proof review once Rocq checks them, agents can keep growing KCert’s pass library as new ML workloads emerge, and we plan to extend the core model to newer GPU features and other AI accelerators.

## References

[1] J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, B. Bao, P. Bell, D. Berard, E. Burovski, et al. (2024) PyTorch 2: faster machine learning through dynamic python bytecode transformation and graph compilation. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS), pp. 929–947. External Links:
[2] A. W. Appel and A. E. Kellison (2024) VCFloat2: floating-point error analysis in Coq. In Proceedings of the 13th ACM SIGPLAN International Conference on Certified Programs and Proofs (CPP), pp. 14–29. External Links:
[3] S. Bang, S. Nam, I. Chun, H. Y. Jhoo, and J. Lee (2022) SMT-based translation validation for machine learning compiler. In International Conference on Computer Aided Verification (CAV), LNCS, Vol. 13372, pp. 386–407. External Links:
[4] C. Baronio, P. Marsella, B. Pan, S. Guo, and S. Alberti (2025) Kevin: multi-turn RL for generating CUDA kernels. arXiv preprint arXiv:2507.11948.
[5] H. Becker, E. Darulova, M. O. Myreen, and Z. Tatlock (2019) Icing: supporting fast-math style optimizations in a verified compiler. In International Conference on Computer Aided Verification (CAV), LNCS, Vol. 11562, pp. 155–173. External Links:
[6] A. Betts, N. Chong, A. Donaldson, S. Qadeer, and P. Thomson (2012) GPUVerify: a verifier for GPU kernels. ACM SIGPLAN Notices (OOPSLA) 47 (10), pp. 113–132. External Links:
[7] S. Boldo and G. Melquiond (2011) Flocq: a unified library for proving floating-point algorithms in Coq. In 20th IEEE Symposium on Computer Arithmetic (ARITH), pp. 243–252. External Links:
[8] B. Chatterjee, M. T. Ibn Zaid, S. Damani, S. K. S. Hari, and C. Kozyrakis (2026) KernelArmor: end-to-end agentic system for establishing memory and thread safety for CUDA. arXiv preprint arXiv:2611.18754.
[9] T. Chen, T. Moreau, Z. Jiang, L. Zheng, E. Yan, H. Shen, M. Cowan, L. Wang, Y. Hu, L. Ceze, C. Guestrin, and A. Krishnamurthy (2018) TVM: an automated end-to-end optimizing compiler for deep learning. In 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI), pp. 578–594.
[10] T. Cogumbreiro, J. Lange, D. Z. R. Liew, and H. Zicarelli (2021) Checking data-race freedom of GPU kernels, compositionally. In International Conference on Computer Aided Verification (CAV), LNCS, Vol. 12759, pp. 403–426. External Links:
[11] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré (2022) FlashAttention: fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 35.
[12] E. Darulova, A. Izycheva, F. Nasir, F. Ritter, H. Becker, and R. Bastian (2018) Daisy: framework for analysis and optimization of numerical programs. In Tools and Algorithms for the Construction and Analysis of Systems (TACAS), LNCS, Vol. 10805, pp. 270–287. External Links:
[13] M. Daumas and G. Melquiond (2010) Certification of bounds on expressions involving rounded operators. ACM Transactions on Mathematical Software (TOMS) 37 (1), pp. 2:1–2:20.
[14] L. de Moura and N. Bjørner (2008) Z3: an efficient SMT solver. In Tools and Algorithms for the Construction and Analysis of Systems (TACAS), LNCS, Vol. 4963, pp. 337–340. External Links:
[15] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer (2023) QLoRA: efficient finetuning of quantized LLMs. In Advances in Neural Information Processing Systems (NeurIPS), Vol. 36.
[16] G. Diamos, S. Sengupta, B. Catanzaro, M. Chrzanowski, A. Coates, E. Elsen, J. Engel, A. Hannun, and S. Satheesh (2016) Persistent RNNs: stashing recurrent weights on-chip. In Proceedings of the 33rd International Conference on Machine Learning (ICML), PMLR, Vol. 48, pp. 2024–2033.
[17] J. Dong, Y. Yang, T. Liu, Y. Wang, F. Qi, V. Tarokh, K. Rangadurai, and S. Yang (2025) STARK: strategic team of agents for refining kernels. arXiv preprint arXiv:2510.16996.
[18] B. Driscoll, K. Dubey, A. Wei, N. Kayal, R. Sharma, and A. Aiken (2026) Equivalence checking of ML GPU kernels. Proceedings of the ACM on Programming Languages 10 (OOPSLA2), pp. 338:1–338:28.
[19] M. Fehr, Y. Fan, H. Pompougnac, J. Regehr, and T. Grosser (2025) First-class verification dialects for MLIR. Proceedings of the ACM on Programming Languages 9 (PLDI), pp. 1466–1490. External Links:
[20] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh (2023) GPTQ: accurate post-training quantization for generative pre-trained transformers. In International Conference on Learning Representations (ICLR),
[21] E. Frantar, R. L. Castro, J. Chen, T. Hoefler, and D. Alistarh (2025) MARLIN: mixed-precision auto-regressive parallel inference on large language models. In Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP), pp. 239–251. External Links:
[22] A. V. Gargary, G. Ebner, G. Martínez, A. Jangda, T. Sorensen, S. Burckhardt, and M. Musuvathi (2026) RESOLVE: language-agnostic validation of GPU kernels through testing, reduction, and proof. arXiv preprint arXiv:2610.05683.
[23] P. Guo, C. Zhu, S. Chen, F. Liu, X. Lin, Z. Lu, and Q. Zhang (2025) EvoEngineer: mastering automated CUDA kernel code evolution with large language models. arXiv preprint arXiv:2510.03760.
[24] B. Hagedorn, J. Lenfers, T. Koehler, X. Qin, S. Gorlatch, and M. Steuwer (2020) Achieving high-performance the functional way: a functional pearl on expressing high-performance optimizations as rewrite strategies. Proceedings of the ACM on Programming Languages 4 (ICFP), pp. 92:1–92:29. External Links:
[25] T. Henriksen, N. G. W. Serup, M. Elsman, F. Henglein, and C. E. Oancea (2017) Futhark: purely functional GPU-programming with nested parallelism and in-place array updates. In Proceedings of the 38th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI), pp. 556–571. External Links:
[26] Y. Ikarashi, G. L. Bernstein, A. Reinking, H. Genc, and J. Ragan-Kelley (2022) Exocompilation for productive programming of hardware accelerators. In Proceedings of the 43rd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI), pp. 703–718. External Links:
[27] Y. Ikarashi, K. Qian, S. Droubi, A. Reinking, G. L. Bernstein, and J. Ragan-Kelley (2025) Exo 2: growing a scheduling language. In Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1 (ASPLOS), pp. 426–444. External Links:
[28] Z. Jia, O. Padon, J. Thomas, T. Warszawski, M. Zaharia, and A. Aiken (2019) TASO: optimizing deep learning computation with automatic generation of graph substitutions. In Proceedings of the 27th ACM Symposium on Operating Systems Principles (SOSP), pp. 47–62. External Links:
[29] H. Jiang, H. Liang, S. Xiao, J. Zha, and X. Feng (2019) Towards certified separate compilation for concurrent programs. In Proceedings of the 40th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI), pp. 111–125. External Links:
[30] B. Köpcke, S. Gorlatch, and M. Steuwer (2024) Descend: a safe GPU systems programming language. Proceedings of the ACM on Programming Languages 8 (PLDI), pp. 841–864. External Links:
[31] R. Kumar, M. O. Myreen, M. Norrish, and S. Owens (2014) CakeML: a verified implementation of ML. In Proceedings of the 41st ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages (POPL), pp. 179–191. External Links:
[32] R. T. Lange, Q. Sun, A. Prasad, M. Faldor, Y. Tang, and D. Ha (2025) Towards robust agentic CUDA kernel benchmarking, verification, and optimization. arXiv preprint arXiv:2509.14279.
[33] C. Lattner, M. Amini, U. Bondhugula, A. Cohen, A. Davis, J. Pienaar, R. Riddle, T. Shpeisman, N. Vasilache, and O. Zinenko (2021) MLIR: scaling compiler infrastructure for domain specific computation. In IEEE/ACM International Symposium on Code Generation and Optimization (CGO), pp. 2–14. External Links:
[34] A. Lavin and S. Gray (2016) Fast algorithms for convolutional neural networks. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 4013–4021. External Links:
[35] X. Leroy (2009) Formal verification of a realistic compiler. Communications of the ACM 52 (7), pp. 107–115. External Links:
[36] C. Li, A. Dakkak, J. Xiong, W. Wei, L. Xu, and W. Hwu (2020) XSP: across-stack profiling and analysis of machine learning models on GPUs. In 2020 IEEE International Parallel and Distributed Processing Symposium (IPDPS), External Links:
[37] X. Li, A. Wang, G. Wang, J. Li, and C. Shum (2025) CUDA-L1: improving CUDA optimization via contrastive reinforcement learning. arXiv preprint arXiv:2507.14111.
[38] G. Liao, H. Qin, Y. Wang, A. Golden, M. Kuchnik, Y. Yetim, J. J. Ang, C. Fu, Y. He, S. Hsia, et al. (2025) KernelEvolve: scaling agentic kernel coding for heterogeneous AI accelerators at Meta. arXiv preprint arXiv:2512.23236.
[39] J. Lin, J. Tang, H. Tang, S. Yang, W. Chen, W. Wang, G. Xiao, X. Dang, C. Gan, and S. Han (2024) AWQ: activation-aware weight quantization for on-device LLM compression and acceleration. In Proceedings of Machine Learning and Systems (MLSys), Vol. 6.
[40] A. Liu, G. L. Bernstein, A. Chlipala, and J. Ragan-Kelley (2022) Verified tensor-program optimization via high-level scheduling rewrites. Proceedings of the ACM on Programming Languages 6 (POPL), pp. 55:1–55:28. External Links:
[41] A. Liu, G. L. Bernstein, A. Chlipala, and J. Ragan-Kelley (2024) A verified compiler for a functional tensor language. Proceedings of the ACM on Programming Languages 8 (PLDI), pp. 320–342. External Links:
[42] N. P. Lopes, J. Lee, C. Hur, Z. Liu, and J. Regehr (2021) Alive2: bounded translation validation for LLVM. In Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI), pp. 65–79. External Links:
[43] N. P. Lopes, D. Menendez, S. Nagarakatte, and J. Regehr (2015) Provably correct peephole optimizations with Alive. In Proceedings of the 36th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI), pp. 22–32. External Links:
[44] D. Lustig, S. Sahasrabuddhe, and O. Giroux (2019) A formal analysis of the NVIDIA PTX memory consistency model. In Proceedings of the 24th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), pp. 257–270. External Links:
[45] S. Ma, H. Wang, L. Ma, L. Wang, W. Wang, S. Huang, L. Dong, R. Wang, J. Xue, and F. Wei (2024) The era of 1-bit LLMs: all large language models are in 1.58 bits. arXiv preprint arXiv:2402.17764.
[46] H. Mai, X. Guo, X. Ding, D. Li, Q. Yu, C. Guo, C. Wang, J. Zhao, C. Kozyrakis, and B. Yuan (2026) Ave: guiding agentic GPU optimization using data-flow invariants. In Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles (SOSP), pp. 1055–1069. External Links:
[47] G. Martínez, B. Köpcke, J. Fiala, G. Ebner, T. Ramananandro, M. Steuwer, T. Sorensen, and N. Swamy (2026) Kuiper: correct and efficient GPU programming with dependent types and separation logic. Proceedings of the ACM on Programming Languages 10 (PLDI), pp. 830–854. External Links:
[48] G. Martínez and T. Sorensen (2026) The next frontier for AI-generated kernels: correctness. In Proceedings of the 2026 ACM SIGPLAN International Workshop on Principles of Agentic Engineering (PAgE), pp. 25–37. External Links:
[49] M. Milakov and N. Gimelshein (2018) Online normalizer calculation for softmax. arXiv preprint arXiv:1805.02867.
[50] OpenAI (2026) Sharing AI progress in mathematics. Note: `https://openai.com/index/sharing-ai-progress-in-mathematics/`; results and Lean formalizations at `https://github.com/openai/math`October 6, 2026
[51] A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini (2025) KernelBench: can LLMs write efficient GPU kernels?. In Proceedings of the 42nd International Conference on Machine Learning (ICML), PMLR, Vol. 267, pp. 47356–47415.
[52] P. Panchekha, A. Sanchez-Stern, J. R. Wilcox, and Z. Tatlock (2015) Automatically improving accuracy for floating point expressions. In Proceedings of the 36th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI), pp. 1–11. External Links:
[53] J. Ragan-Kelley, C. Barnes, A. Adams, S. Paris, F. Durand, and S. Amarasinghe (2013) Halide: a language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. In Proceedings of the 34th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI), pp. 519–530.
[54] J. Ševčík, V. Vafeiadis, F. Zappa Nardelli, S. Jagannathan, and P. Sewell (2013) CompCertTSO: a verified compiler for relaxed-memory concurrency. Journal of the ACM 60 (3), pp. 22:1–22:50. External Links:
[55] Y. Shi, Z. Yang, J. Xue, L. Ma, Y. Xia, Z. Miao, Y. Guo, F. Yang, and L. Zhou (2023) Welder: scheduling deep learning memory access via tile-graph. In 17th USENIX Symposium on Operating Systems Design and Implementation (OSDI), pp. 701–718.
[56] B. F. Spector, S. Arora, A. Singhal, A. Parthasarathy, D. Y. Fu, and C. Ré (2025) ThunderKittens: simple, fast, and adorable kernels. In International Conference on Learning Representations (ICLR),
[57] M. Steuwer, C. Fensch, S. Lindley, and C. Dubach (2015) Generating performance portable code using rewrite rules: from high-level functional expressions to high-performance OpenCL code. In Proceedings of the 20th ACM SIGPLAN International Conference on Functional Programming (ICFP), pp. 205–217. External Links:
[58] J. Taneja, T. St. John, and N. Serrino (2026) Tatva: formally verifying AI-generated GPU kernels. In NeurIPS Workshop on Machine Learning for Systems (MLForSys),
[59] The Rocq Development Team (2025) The Rocq prover. Note: Zenodo, `https://doi.org/10.5281/zenodo.15149629`
[60] P. Tillet, H. T. Kung, and D. Cox (2019) Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL), pp. 10–19. External Links:
[61] Y. S. V. Varadharajan, B. Hu, S. Agarwal, and A. Akella (2026) CUCo: an agentic framework for compute and communication co-design. arXiv preprint arXiv:2603.02376.
[62] S. Verdoolaege, J. C. Juega, A. Cohen, J. I. Gómez, C. Tenllado, and F. Catthoor (2013) Polyhedral parallel code generation for CUDA. ACM Transactions on Architecture and Code Optimization (TACO) 9 (4), pp. 54:1–54:23. External Links:
[63] H. Wang, X. Xiao, M. Yan, Z. Zhu, D. Han, D. Wang, W. Li, X. Ye, C. Hu, H. Chen, and G. Sun (2025) A systematic characterization of LLM inference on GPUs. arXiv preprint arXiv:2512.01644.
[64] L. Wang, Y. Cheng, Y. Shi, Z. Tang, Z. Mo, W. Xie, L. Ma, Y. Xia, J. Xue, F. Yang, and Z. Yang (2025) TileLang: a composable tiled programming model for AI systems. arXiv preprint arXiv:2504.17577.
[65] A. Wei, T. Sun, Y. Seenichamy, H. Song, A. Ouyang, A. Mirhoseini, K. Wang, and A. Aiken (2025) Astra: a multi-agent system for GPU kernel performance optimization. arXiv preprint arXiv:2509.07506.
[66] M. Wu, X. Cheng, S. Liu, C. Shi, J. Ji, M. K. Ao, P. Velliengiri, X. Miao, O. Padon, and Z. Jia (2025) Mirage: a multi-level superoptimizer for tensor programs. In 19th USENIX Symposium on Operating Systems Design and Implementation (OSDI), pp. 221–238.
[67] M. Wu, S. Vennam, S. Mell, Z. Zhou, A. Kadam, X. Cheng, F. Costa, A. Aiken, O. Padon, and Z. Jia (2026) SentryWard: formal verification of warp-specialized GPU kernels. arXiv preprint arXiv:2611.33817.
[68] G. Zhang, S. Zhu, A. Wei, Z. Song, A. Nie, Z. Jia, N. Vijaykumar, Y. Wang, and K. Olukotun (2025) AccelOpt: a self-improving LLM agentic system for AI accelerator kernel optimization. arXiv preprint arXiv:2511.15915.
[69] Y. Zhang, P. Yu, J. Wang, M. Fan, J. Reed, A. Mirhoseini, and W. Su (2026) KernelBench-Verified: do LLM-generated kernels actually beat PyTorch?. arXiv preprint arXiv:2607.16241.
[70] Z. Zhang, R. Wang, S. Li, Y. Luo, M. Hong, and C. Ding (2025) CudaForge: an agent framework with hardware feedback for CUDA kernel optimization. arXiv preprint arXiv:2511.01884.
[71] J. Zhao, S. Nagarakatte, M. M. K. Martin, and S. Zdancewic (2012) Formalizing the LLVM intermediate representation for verified program transformations. In Proceedings of the 39th Annual ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages (POPL), pp. 427–440. External Links:
[72] L. Zheng, C. Jia, M. Sun, Z. Wu, C. H. Yu, A. Haj-Ali, Y. Wang, J. Yang, D. Zhuo, K. Sen, J. E. Gonzalez, and I. Stoica (2020) Ansor: generating high-performance tensor programs for deep learning. In 14th USENIX Symposium on Operating Systems Design and Implementation (OSDI), pp. 863–879.
