# Revolta: A Multi-ISA Framework for Verifying Machine Learning Kernels

> **Paper metadata**
>
> - **Authors:** Francois Costa, Mark Chen, Merritt Vassallo, Christos Kozyrakis, Thomas Bourgeat, Alex Aiken, Charly Castes, Azalia Mirhoseini
> - **Published:** 2026-12-09
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.14258v1`
> - **Source URL:** https://arxiv.org/abs/2612.14258v1
> - **Edition:** arxiv:2612.14258v1
> - **Ingest source:** `README/Papers/pdfs/2026-costa-revolta-multi-isa-framework-verifying-machine.pdf`
> - **PDF SHA-256:** `cd9ee2c6ca728b18420f50a4c33b926417beaeb10087e0e07c95b4d09dd4072f`
> - **HTML SHA-256:** `00671fc80a4b840eb2c6c934851313131b73b97094475d5affec8e864e619ec4`
> - **Evidence Digest:** `ba5370d63272b5853234a9e24026e8cb374e23adec715c350e7002c1ac4b39f6`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [AccelSync: Verifying Synchronization Across Accelerator Kernel Transformations](./2026-an-accelsync-verifying-synchronization-across-accelerator-kernel.md) — cites this paper (arXiv:2612.14258)
- **Papers:** [AI as a Compiler: Compiling Triton kernels without the Triton compiler](./2026-costa-ai-compiler-compiling-triton-kernels-without.md) — cited in references (arXiv:2609.36800)
- **Papers:** [TensorLean: Formal Verification of Production GPU Kernels](./2026-qiang-tensorlean-formal-verification-production-gpu-kernels.md) — cited in references (arXiv:2612.05654)
- **Papers:** [KernelBench-Verified: Do LLM-Generated Kernels Actually Beat PyTorch?](./2026-zhang-kernelbench-verified-do-llm-generated-kernels.md) — cited in references (arXiv:2607.16241)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

AI agents have become very effective at generating and optimizing machine learning kernels, enabling the development of highly-specialized kernels at scale across a wide variety of accelerators. Automated kernel verification is the bottleneck of that process, both for quick validation within the agent loop and to enable the safe deployment of optimized kernels. Yet, existing verification tools provide limited support for asynchronous execution, target a single accelerator, and do not support common optimization patterns such as direct bit manipulations and mathematical approximations.

We present Revolta, an accelerator-agnostic kernel verification framework with support for features and optimizations found in production-grade kernels. With Revolta, accelerator-specific frontends emit a shared representation consisting of an event graph and typed expressions. We show how the event graph enables synchronization and race detection checks across accelerator families. For well-synchronized kernels, we recover high-level mathematical intent despite approximations and bit-level manipulation. A fast canonicalization backend checks exact equivalence, while Lean handles harder proofs and error bounds.

We implement support for NVIDIA PTX, AMD assembly, and AWS Trainium’s NKI.ISA, and evaluate Revolta across 841 kernels. Revolta successfully verifies all 72 tested matrix multiplications with fused activations, as well as kernels with bit-level manipulations. We uncover bugs in 111 kernels, with 28 fixes accepted by maintainers so far (Footnote 1: 22 merged, 6 accepted by maintainers, incl. one independent rediscovery.), including in vLLM, CUTLASS, TensorRT-LLM, HipKittens, FlyDSL, AITER, and the NKI Library, spanning all three ISAs.

**Hardware-specific frontends**

**Shared representation**

**Graph checks**

**Functional proofs**

PTX

AMD

assembly

NKI.ISA

Specification

& tolerance

PTX

AMD

NKI.ISA

**Event**

**graph**

**Arithmetic unit**

(shared across frontends)

**Typed**

**expressions**

Barrier check

Race, visibility,

& lifetime checks

Progressive lifting

Canonicalization

Lean

**Verdict** accept / reject / unknown

Figure 1: A shared verification pipeline for multiple ISAs. Hardware-specific frontends share a common arithmetic unit and feed shared graph checks and lifting, separating concurrency and numerical reasoning from instruction decoding.

## 1 Introduction

We envision using large language models (LLMs) to pursue extreme software specialization: generating optimized ML kernels for every combination of model, workload, and hardware. Until now, optimizing kernels has been slow, intricate work done mostly by experts: porting FlashAttention to NVIDIA’s Blackwell GPUs, for example, took about a year [120]. As LLMs rapidly improve at writing kernel code [81, 11, 20, 70], kernel generation is shifting: they now complement or outperform compilers and autotuners [15, 123, 116], domain-specific languages [106, 114, 74, 43], and expert-written libraries [16, 75, 40]. Rapid hardware evolution compounds the challenge. Successive generations within a vendor’s product line introduce new instructions, memory layouts, and asynchronous execution mechanisms [77, 71] to which kernel libraries must adapt [96, 120]. Meanwhile, established vendors [1, 37, 5], new entrants [14, 103], custom-accelerator projects [79, 34, 30, 84], and AI-assisted chip design [90] bring distinct instruction set architectures (ISAs), memory organizations, and synchronization semantics. The resulting volume and diversity of generated code make manual validation impractical. Differential testing enables quick validation, but only covers a fraction of the input space and is susceptible to reward hacking [81, 122]. Deploying generated kernels at scale requires efficient formal validation across accelerators.

A number of systems go beyond testing, and formally check a complete GPU kernel against a reference for every admissible input [28, 20, 36, 112]. These verifiers lift kernel instructions into mathematical expressions over real ($\mathbb{R}$) values, and check for equality with the reference. Today, these verifiers do not support all features and optimizations used in production kernels. We use two kernels for illustration: BitDelta, a quantized matrix multiplication (GEMM) [53], which unpacks one-bit weight differences using shifts and boolean operations; and second, a warp-specialized GEMM fused with $\tanh$-approximated GELU [85], where producers copy tiles asynchronously while consumers multiply them.

**(a) Shift by 16: a `mov`**

$p$

$a\cdot b$

$c+d$

$\mathsf{shr}(p,16)$

$0$

$a\cdot b$

$\checkmark$ recognized as $a\cdot b$

**(b) BitDelta: unpack bit $s$**

$x$

$b_{31}$

$\cdots$

$b_{s}$

$\cdots$

$b_{0}$

$\mathsf{and}(\mathsf{ashr}(x,s),1)$

$0\;\cdots\;0$

$b_{s}$

$\times$ no pattern: unsupported

Figure 2: Two shifts on symbolic words. Current verifiers recognize (a) as a special pattern but treat (b) as unsupported.

Existing verifiers lift instructions directly into untyped real-valued expressions, but fail to recognize bit-level idioms and numerical approximations. They discard bit-level encodings and rely on hardcoded patterns, such as recognizing a 16-bit right shift of two packed FP16 values as a `mov` of the upper float (Figure 2(a)). Whenever no pattern matches, as in BitDelta’s bit-unpacking shift (Figure 2(b)), lifting fails, excluding the broad class of low-precision, quantized, and binarized kernels [35, 42]. Verifiers also compare canonical forms for strict equality, and thus reject mathematical approximations, even when they stay within tolerance for all valid inputs. The commonly used $\tanh$-based GELU approximation of the fused GEMM would be rejected.

Further, current verifiers do not model newer synchronization primitives, such as barriers counting both arriving threads and copied bytes [98, 28]. Accelerators overlap data transfers with computation through asynchronous operations [77, 1, 5]. In the fused GEMM, a synchronization error can lead to a consumer reading a tile before its copy completes, non-deterministically, invalidating the lifted expression.

Finally, verifiers target a single ISA, even though kernels must run across a large variety of accelerators. Supporting $N$ ISAs with $M$ analyses requires $N\times M$ implementations, which cannot keep pace with the rapid proliferation of accelerators.

Building on these observations, we introduce **Revolta**, a multi-ISA verification platform for ML kernels. Revolta verifies assembly, the common denominator to which languages [11], DSLs [113, 94], compiler IRs [15, 119], and assembly-emitting agents [20] all lower, covering both generated code and compiler transformations. Our key insight is that lifting and race checking are orthogonal to the ISA-specific task of defining instruction and synchronization semantics. As in LLVM [45], hardware-specific frontends emit a _shared representation_ on which analysis passes execute: each frontend symbolically executes the kernel into _typed expressions_ for the values it computes and an _event graph_ of program order, asynchronous operations, and synchronization dependencies. We target kernels whose memory addresses and synchronization are determined by the launch configuration and scalar arguments, with barrier arrivals matched to waits independently of the schedule. (Footnote 2: This rules out data-dependent indexing, atomics, and flag-based or timing-dependent synchronization (§3.5).) This class is pervasive across all three platforms, covering GEMM, attention, normalization, activation, and convolution kernels across 22 production libraries (§7.2). Figure 1 shows how Revolta separates hardware-specific frontends from shared proofs and graph checks to address these limitations.

_Lifting._ To lift kernels using bit-level operations and approximations, Revolta combines typed expressions with type-aware _progressive lifting_. Revolta uses operand types and widths to recover the arithmetic operator from bit manipulations, such as BitDelta’s shift. Substitution lifting recognizes approximations of higher-level computations rather than requiring strict equality, such as the fused GEMM’s GELU. Fast canonicalization then checks the lifted expression cheaply, falling back to Lean for harder proofs and error bounds (§3.4).

_Synchronization._ To rule out races, Revolta runs three shared checks on the shared event graph. The barrier check handles warp-specialized kernels like the fused GEMM, ensuring every schedule pairs the same arrivals and waits. The race check rejects conflicting accesses with no path between them, such as a tile’s copy and its read. Reusable custom checks enforce ISA-specific barrier, visibility, and lifetime rules declared by each frontend on the shared event graph.

_Portability._ Each frontend produces only typed expressions and the shared event graph with its declared rules; the _arithmetic unit_, lifting, graph checks, and solvers are shared.

We evaluated Revolta on 841 kernels (§7.2). Within its supported kernel class and numerical semantics (§3.5), it finds bugs affecting 67 of 590 PTX kernels, 38 of 137 AMD assembly kernels, four of 42 kernels in Trainium’s NKI.ISA model, and two of 72 fused GEMMs. Synchronization and race defects are more common on PTX, whereas arithmetic and indexing defects dominate on AMD. Trainium’s high-level NKI.ISA interface hides native instructions and compiler-generated synchronization, exposing only a subset of bugs. We reported all findings, and maintainers have accepted 28 pull requests across the three ecosystems.

This paper makes three core contributions:

- •

**Modular multi-ISA verification via a shared IR.** Lowering assembly into an event graph with custom checks and typed expressions, Revolta decouples ISA instruction semantics from verification (§3, §6). With PTX, AMD assembly, and Trainium NKI.ISA frontends, we verify 841 kernels and find bugs in 111, with 28 upstream fixes accepted (§7).

- •

**Single-trace schedule reduction for asynchronous kernels.** On the shared event graph, Revolta certifies that every valid hardware schedule matches one simulated trace and rules out races by enforcing properties on that graph.

- •

**Progressive lifting over typed expressions.** Over typed expressions, Revolta lifts low-level instructions into mathematical operators in stages, recovering numerical operations from bit-level code and recognizing approximations so backends can verify equivalence within tolerance (§5).

## 2 Background and Motivation

Agents generate specialized machine learning kernels using languages [11], DSLs [113, 94], compiler frameworks [15], and intermediate representations [119], or writing assembly directly [20]. Verifying kernels at the assembly level therefore covers both agent decisions and compiler transformations, independently of the original framework or abstraction.

Verification can be a solution to the rapid increase in hardware specialization and accelerator diversity, but supporting such a variety of ISAs can be challenging. Among established vendors [69, 1, 37, 5], new entrants [14, 103], emerging custom accelerators [79, 34, 30, 84], and AI-assisted chip designs [90], verification must accommodate differences in instructions, synchronization, and numerical formats across hardware families and generations [76, 77, 71].

Verifiers such as Volta [28] _lift_ assembly into a high-level arithmetic expression for comparison with a reference (§1). This leads to two challenges. First, the expression must be unique: races involving asynchronous transfers and computation [77, 1, 5] can make it schedule-dependent. Overwriting a buffer while an asynchronous operation reads it can expose either old or new values. Current verifiers lack a generic mechanism to detect these races across ISAs (§2.1). Second, lifting must recognize bit-level manipulations and bound approximations (§2.2). A bit pattern’s meaning depends on its type: flipping the sign bit negates a floating-point value but not a two’s-complement integer. Similarly, the validity of an analytical approximation, such as a $\tanh$-based GELU [85] implementation, depends on the error tolerance on the input domain. Recovering types and high-level structure from machine code remains difficult, as studies of decompilation and type reconstruction show [27, 55, 68, 99]. This lifting must therefore be decoupled from ISA-specific expression extraction, so improvements can be shared across targets. Figure 1 illustrates this separation: ISA-specific frontends feed shared synchronization checks and expression lifting. Section 3 describes the resulting multi-ISA verifier.

### 2.1 Challenge 1: Verifying Concurrency and Memory Visibility Across Accelerators

Modern high-performance accelerators rely on concurrent and asynchronous execution to overlap data movement with computation. Independent transfer and compute engines allow the kernel to concurrently process a tile and fetch the next one. Pipelining these stages hides memory latency and keeps compute units busy, improving throughput [73, 6]. Yet the very overlap that delivers these speedups makes kernels far harder to reason about, because issuing an operation no longer implies that its memory accesses have completed or become visible. For each architecture, verification must track the mechanisms that order accesses and establish visibility.

On NVIDIA Blackwell SM100 GPUs, synchronization combines thread coordination with the ordering and visibility rules of asynchronous engines [69, 71]. Barriers require consistent participants, scopes, arrival counts, and phases, while accesses that cross memory proxies need fences such as `fence.proxy.async`. Asynchronous copies issued through `cp.async` or the Tensor Memory Accelerator (TMA) can remain in flight while computation proceeds, so their completion must be observed before consuming results or reusing buffers. Tensor Core (`tcgen05`) operations add their own completion waits, fences, and tensor-memory lifetime rules. AMD CDNA4 tracks `vmcnt`/`lgkmcnt` completion through `s_waitcnt`, LDS synchronization through `s_barrier`, active-lane masks, and instruction-specific register hazards [1]. On AWS Trainium, engines run asynchronous, pipelined instruction streams. The guaranteed order is mainly the one that semaphores make explicit: an instruction waits at issue for a counter that others increment at retirement [6, 101]. Concurrent accesses to one address with at least one write race if this partial order leaves them unordered (Appendix D).

More generally, consider an asynchronous operation that reads a buffer element $b$ to compute $y=2b$. The buffer initially contains $b_{0}=1$, and the producer later overwrites it with $b_{1}=3$. Without synchronization, the read can precede or follow the overwrite, resulting in either $y=2$ or $y=6$. Lifting these two schedules yields different algebraic expressions: $y=2\times b_{0}$, and $y=2\times b_{1}$. Merely issuing the computation before the overwrite does not order the asynchronous read. Synchronization that waits for the read to complete before overwriting prevents this hazard. The resulting read $\rightarrow$ sync $\rightarrow$ overwrite order makes every permitted schedule lift to $2b_{0}$.

Existing kernel verifiers specialize their execution and synchronization models to one architecture [28, 20, 117]. A shared verifier must preserve these different ordering and visibility rules while checking the same underlying requirements.

### 2.2 Challenge 2: Verifying Bit-Level Manipulations and Numerical Approximations

The absence of races guarantees that a kernel lifts to a unique arithmetic expression (§2.1). (Footnote 3: Arithmetic expressions may include conditionals to model branching, such as `if` expressions whose conditions depend on input values.) Yet, for optimized kernels, that expression might not obviously correspond to the desired computation. Lifting must handle two subtleties, for which current verifiers offer limited support: bit-level manipulations, whose meaning depends on the type and bit pattern of their operands, and numerical approximations, which make a kernel match its reference only within a bounded error.

**Bit-level manipulations.**  Some kernels implement or approximate numerical operations through sequences of bitwise instructions that act directly on binary representations, avoiding expensive arithmetic and conversion operations. _The challenge is that the same bitwise sequence implements different numerical computations depending on the data type and bit width of its operands._ Lifting a bitwise sequence into a higher-level expression must therefore respect the original bit widths and operand types so that the lifted expression agrees on every valid input. For example, shifting the 8-bit pattern `10000000` right by one bit yields `01000000` under an unsigned logical shift and `11000000` under a signed arithmetic shift, so a verifier must lift them to distinct arithmetic functions.

**(a)**

**Event graph IR**

**Producer**

**TMA unit (async)**

**Consumer**

expect_tx `full`

_(+128B)_

copy to $B[1]$

_(issue)_

write $B[0]\leftarrow x$

_proxy: generic_

arrive `full`

wait `done`

wait-return `done`

$r\leftarrow\mathrm{read}\ Y[0]$

write $B[1]\leftarrow z$

_(effect, proxy: async)_

complete_tx `full`

_(completion, $-$128B)_

wait `full`

wait-return `full`

$p\leftarrow\mathrm{read}\ B[0]$

$w\leftarrow\mathrm{read}\ B[1]$

write $Y[0]\leftarrow y$

write $Y[1]\leftarrow\widetilde{g}(w)$

arrive `done`

Thread continues from _issue_, unordered with _effect_; sync waits on _completion_.

Causal order (${\rightsquigarrow}$)

Barrier sync

Async engine event

**(b)**

**Low-level typed expressions ($\Phi\_{\mathrm{low}}$)**

**1. BitDelta decoding $2b-1$**

$p=x:\mathsf{int}_{32}$, bit index $s$

**2. GELU approximation $\widetilde{g}$**

$z:\mathsf{fp}_{\mathrm{FP32}}$, $w=z$

$Y[0]$ ${:}\,\mathsf{fp}_{\mathrm{FP16}}$ ${=}\;y$

$y$ ${:}\,\mathsf{fp}_{\mathrm{FP16}}$ ${=}\;\mathsf{sub}(d,1)$

$d$ ${:}\,\mathsf{fp}_{\mathrm{FP16}}$ ${=}\;\mathsf{mul}(f,2)$

$f$ ${:}\,\mathsf{fp}_{\mathrm{FP16}}$ ${=}\;\mathsf{cvt}(b)$

$b$ ${:}\,\mathsf{int}_{32}$ ${=}\;\mathsf{and}(r,1)$

$r$ ${:}\,\mathsf{int}_{32}$ ${=}\;\mathsf{ashr}(p,s)$

$Y[1]$ ${:}\,\mathsf{fp}_{\mathrm{FP32}}$ ${=}\;\mathsf{mul}(h,\mathsf{add}(t,1))$

$h$ ${:}\,\mathsf{fp}_{\mathrm{FP32}}$ ${=}\;\mathsf{mul}(z,0.5)$

$t$ ${:}\,\mathsf{fp}_{\mathrm{FP32}}$ ${=}\;\mathtt{tanh.approx.f32}(q)$

$q$ ${:}\,\mathsf{fp}_{\mathrm{FP32}}$ ${=}\;\mathsf{mul}(0.797885,u)$

$u$ ${:}\,\mathsf{fp}_{\mathrm{FP32}}$ ${=}\;\mathsf{fma}(0.044715,z_{3},z)$

$z_{3}$ ${:}\,\mathsf{fp}_{\mathrm{FP32}}$ ${=}\;\mathsf{mul}(z_{2},z)$

$z_{2}$ ${:}\,\mathsf{fp}_{\mathrm{FP32}}$ ${=}\;\mathsf{mul}(z,z)$

Uses (inputs $p$, $z$ omitted)

Figure 3: Event graph (a) and low-level typed expressions $\Phi_{\mathrm{low}}$ (b) for a packed BitDelta word $x$ and a GELU input $z$ [69]. The copy into $B[1]$ is asynchronous: the producer only issues it, and its effect and completion (shaded) run on the TMA unit.

In practice, the optimized BitDelta kernel [53] packs one-bit weight differences into integer words and decodes them into FP16 operands through shifts, masks, and Boolean operations [20]. Lifting such code requires two things. First, it must isolate a generic bit-extraction primitive from the surrounding bit manipulations, rather than hardcoding a kernel-specific rule. Second, every rewrite must preserve exact equivalence under the operands’ types and widths, ensuring the lifted expression yields the same FP16 values, $-1$ for $b=0$ and $+1$ for $b=1$, as the bitwise sequence on all valid bit patterns.

**Numerical approximations.**  Machine learning kernels routinely approximate the mathematical functions in their specifications, computing an expression $\widetilde{g}$ that differs from the reference function $g$. _Verification must recognize which reference function $g$ an expression $\widetilde{g}$ approximates and establish a sound error bound $|\widetilde{g}(x)-g(x)|\leq\varepsilon$ over the valid input domain $D$ for a user-specified tolerance $\varepsilon$._ Checking strict algebraic equality rejects valid kernels whenever $\widetilde{g}\neq g$. A verifier must therefore track piecewise domain guards alongside explicit error bounds, either by discharging $|\widetilde{g}(x)-g(x)|\leq\varepsilon$ directly or by replacing $\widetilde{g}$ with $g$ under a certified error bound. Approximations arise for three reasons.

_Absence of a closed-form solution:_ The function may have no closed form in elementary functions. GELU is defined as $g(x)=x\Phi(x)$, where $\Phi$ is the standard normal cumulative distribution function, defined by an integral that must be evaluated numerically [63]. PyTorch provides an approximation that uses a cubic polynomial and $\tanh$ [85]:

$$
g(x)\approx\widetilde{g}(x)=\tfrac{x}{2}\left[1+\tanh\left(\sqrt{\tfrac{2}{\pi}}(x+0.044715x^{3})\right)\right].
$$

_Performance:_ Approximations improve performance even when an exact elementary formula exists. Kernels replace expensive operations with polynomial evaluations or, for low-precision inputs, with lookup tables: an FP8 GELU kernel stores 256 precomputed FP16 entries, one per input bit pattern [20]. Triton’s backends introduce such polynomials by linking vendor math libraries as LLVM bitcode, OCML on AMD [107] and `libdevice` on NVIDIA [110], often combined with range reduction. OCML’s FP32 `tanh` uses an odd degree-11 polynomial for $|x|<0.625$, $\tanh(x)\approx x+x^{3}P_{4}(x^{2})$, evaluated through nested multiply-adds instead of an exponential [7]. Verification must preserve the guard $|x|<0.625$ and bound the polynomial’s error against $\tanh$ there.

_Numerical stability:_ Compilers and kernels also introduce approximations to prevent overflow or underflow in finite precision. For example, evaluating $e^{x}$ directly in activations such as softmax or sigmoid can overflow or underflow to zero on large inputs, so implementations shift or rescale exponents before exponentiating. For instance, LLVM’s AMDGPU backend rescales intermediates during exponential lowering to avoid subnormal underflow [104]. For sigmoid $\sigma(a)=1/(1+e^{-a})$, sufficiently large positive inputs shift the argument from $-a$ to $64-a$ and scale the result by $c\approx e^{-64}$, replacing $e^{-a}$ with $ce^{64-a}$. Exact scaling would preserve the real-valued expression, but LLVM rounds $c$ to FP32, so verification must retain the branch guard and account for the bounded discrepancy between $ce^{64-a}$ and $e^{-a}$.

## 3 Revolta Design Overview

Revolta verifies a kernel with deterministic semantics against a user-provided mathematical specification for a fixed _launch configuration_, the grid and block dimensions and on-chip memory sizes, and a fixed _input_: concrete scalar arguments, such as shapes, strides, and buffer addresses, with symbolic tensor contents. Its architecture mirrors LLVM’s separation of frontends from shared IR passes [45] in the reverse direction: Revolta _lifts_ NVIDIA PTX, AMD assembly, and Trainium’s NKI.ISA into a common representation for verification.

Figure 1 summarizes the pipeline. Frontends (§3.1) symbolically execute a kernel into an event graph (§3.2) and typed expressions (§3.3). Graph checks (§4) establish that all valid hardware schedules produce the same result. Progressive lifting (§5) recovers higher-level expressions, which solver backends compare against the specification to reach a verdict (§3.4). Figure 3 shows the graph and expressions for a miniature fused GEMM (§1) and BitDelta’s bit decoding.

### 3.1 Frontends and Symbolic Execution

**Frontend requirements.**  Supporting a new ISA requires only a frontend that executes kernels under that ISA’s execution model (§6). Each frontend accepts a kernel at the assembly level or the lowest exposed interface, such as NKI.ISA on Trainium, along with its input values and launch configuration. It implements no verification passes. Instead, it drives the _shared arithmetic unit_ for typed expressions and the shared event-graph API for concurrency and ISA rules (Figure 1).

**Arithmetic expressions.**  Frontends evaluate kernels on symbolic inputs [28] through the shared arithmetic unit to build typed expressions (Figure 1, §3.3). Sharing this unit avoids duplicated arithmetic logic across ISAs and decouples symbolic reasoning in progressive lifting (§5) from ISA decoding. As values flow through registers and memory, it preserves the operations, types, and bit widths needed for lifting. During simulation, frontends report deadlocks when no thread can make progress and enforce a configurable step bound against nonterminating kernels; frontend errors abort verification.

**Event graph.**  Using the shared event-graph API (§3.2), frontends record memory accesses, synchronization, and asynchronous operations as events and declare ISA-specific ordering, visibility, and lifetime obligations checked in §4.

### 3.2 Event Graph

A GPU kernel can execute in exponentially many thread interleavings, yet Revolta verifies all of them from one symbolic simulation by lowering the kernel into a shared directed acyclic _event graph_ of events, causal edges, counting barriers, and check keys. Figure 3(a) illustrates this graph for a producer filling $B[0]$ with a store and $B[1]$ with an asynchronous copy while a consumer waits before reading them.

**Events, causal edges, and barriers.**  Each vertex is an _event_ representing one operation of an executed instruction, such as a memory read or write, a fence, a barrier update or wait, or a resource allocation, recording the memory locations it reads and writes. The graph has two ordering layers. Solid edges record _causal order_ ${\rightsquigarrow}$, collapsing every statically guaranteed order, including program order, asynchronous unit dependencies, hardware FIFO order, and compiler dependencies, into one relation shared across all three ISAs (Appendix A.1). Across threads, because multi-generation barriers cannot be wired into ${\rightsquigarrow}$ before proving generation stability, _counting barriers_ advance through _generations_ of update and wait events so each wait returns once its target generation completes, as when `arrive full` and the copy’s completion release `wait-return full`. When Section 4.1 certifies _well-synchronization_ across schedules (Definition 4), dashed barrier edges and ${\rightsquigarrow}$ fix the second layer, one partial _execution order_ $<_{\mathrm{exec}}$ (Definition 5) for race checks (§4.2).

**Asynchronous instructions.**  This graph naturally models asynchronous instructions, which execute on a separate hardware unit without blocking their issuing thread. The frontend splits each asynchronous instruction into three events ordered by ${\rightsquigarrow}$, as for the TMA copy into $B[1]$ in Figure 3(a), namely its _issue_ by the thread, its _memory effect_ on the unit, and its _completion_. Because the thread’s next event, writing $B[0]$, follows the issue rather than the effect along ${\rightsquigarrow}$, the memory effect stays unordered with subsequent thread operations until a barrier observes the completion, releasing `wait-return full` and the consumer’s read of $B[1]$.

**(a) Barrier early reset (****Prefix****)**

**(b) Shared-memory checks**

**(c) Async rules (****Through****/****Between****)**

**Simulated: $e,a,c$**

**Another schedule: $a$ first**

Initial counter: $(1,0)$

$e$: `expect_tx` 128 bytes: $(1,128)$

$a$: producer arrives $(0,128)$

$c$: async copy done $(0,0)$: reset

consumer reads $B[1]$ after copy

$a$: producer arrives $(0,0)$: early reset

consumer reads $B[1]$ before copy

$e,c$: counted in the next generation

Arrival $a$ is unordered with $e$; prefix $\{a\}$ resets early.

**Consumer warp 0**

**Consumer warp 1**

$a\leftarrow\widetilde{g}(w_{0})$

$b\leftarrow\widetilde{g}(w_{1})$

$W_{1}$: write $Y[1]\leftarrow a$

$W_{2}$: write $Y[1]\leftarrow b$

barrier

read $r\leftarrow Y[1]$

read $r\leftarrow Y[1]$

The barrier orders both writes before both reads. $W_{1}\not<_{\mathrm{exec}}W_{2}$ and $W_{2}\not<_{\mathrm{exec}}W_{1}$

**Write–write race**

**Proxy fence (Through)**

$\mathsf{W}$: generic write $Y[1]\leftarrow\widetilde{g}(w)$

$\mathsf{R}$: async read of $Y[1]$

$<_{\mathrm{exec}}$

No `fence.proxy.async` on this path.

**Ordered, but visibility is not established**

**Async resource lifetime (Between)**

$\mathsf{A}$

$\mathsf{M}$

$\mathsf{D}$

$<_{\mathrm{exec}}$

$\times$

`tcgen05.alloc`

$T$

async `mma`

(effect on $T$)

`tcgen05.dealloc`

$T$

Async effect is unordered with `dealloc` without wait.

**Resource lifetime violated**

Figure 4: Failure examples for the graph checks: (a) early barrier reset caught by Prefix (§4.1, §4.3), (b) write–write race (§4.2), and (c) proxy-fence and resource-lifetime violations caught by Through and Between (§4.3).

**Check-key API.**  Execution order $<_{\mathrm{exec}}$ does not enforce ISA-specific rules such as cross-proxy visibility, resource lifetimes, or non-monotonic barrier protocols (Figure 4(a,c)). Frontends express them through two graph operations.

- •

$\textit{keys}\leftarrow\texttt{add\_check}(\textit{kind},\textit{scope})$ registers a builtin check and returns keys bound to its roles, such as $(k_{\mathrm{start}},k_{\mathrm{eff}},k_{\mathrm{end}})$.

- •

$\texttt{label}(e,k)$ binds emitted event vertex $e$ to key $k$.

Frontends write only these calls and zero verification code, while the shared checker inspects no ISA instructions and enforces each check directly on its bound vertices (§4.3).

### 3.3 Typed Expression IR

Revolta decouples the lifting problem from the ISA through a type-preserving intermediate representation. This is possible because: (1) the graph checks establish the absence of race conditions (§3.2), and (2) nondeterministic behavior is out of scope (§3.5). An expression in this representation is a tree whose leaves are constants and input variables, one per input tensor element, and whose nodes are operations annotated with their operand and result types (Figure 3(b)). Besides usual operations, $\mathsf{merge}$ assembles lanes into one word and $\mathsf{extract}_{i}$ projects lane $i$. Each kernel has two expressions in this representation. The *low-level expression* $\Phi_{\mathrm{low}}$ (Figure 3(b)) is the one that the frontend builds using the arithmetic unit: one expression per kernel output, made of the bit-level operations that the instructions perform. The arithmetic unit takes care of typing and storage for every frontend: it infers each value’s type and width, and records the expression held by each register and memory location, so a load at another width returns typed lanes ($\mathsf{merge}$, $\mathsf{extract}$) rather than raw bits. The _lifted expression_ $\Phi$ describes the same outputs with mathematical operators, obtained by lifting $\Phi_{\mathrm{low}}$ (§5).

### 3.4 Solver Backends and Verdict

The user provides a _specification_ $\Psi$, a mathematical function of the kernel’s inputs such as $\mathrm{GELU}(AB)$ for the fused GEMM, and a _tolerance_ $\varepsilon(x)\geq 0$. Kernel outputs can differ from $\Psi$ due to both floating-point rounding error and mathematical approximations over the reals $\mathbb{R}$ (§2.2). Following prior kernel verifiers [28, 20, 36], Revolta models floating-point operations as exact real arithmetic, omitting rounding error (§3.5). As such, Revolta checks only the mathematical approximation directly against $\varepsilon(x)$, with $\varepsilon=0$ requesting exact equivalence. For every valid input $x$, the solvers must prove the legality guard (§4.4), the lifting conditions (§5), and

$$
\|\Phi(x)-\Psi(x)\|_{\infty}\leq\varepsilon(x)\quad\text{over }\mathbb{R}.
$$

The general obligation adds a lifting error bound $\Delta\geq 0$ to the left side (Appendix A.6). Our implementation treats lifting substitutions as exact, so $\Delta=0$ (§5).

**Solvers.**  A configurable policy invokes either solver directly or in sequence without changing this obligation. By the default policy motivated by the verification costs in §7.3: Revolta first runs Volta’s canonicalization procedure [28] to check exact equivalence via canonical forms. If that is inconclusive, Revolta translates the obligation, including its guards and tolerance, into a Lean theorem for an LLM agent to prove, leaving it unresolved unless Lean accepts it.

**Verdict.**  Verification ends in one of three verdicts. Revolta returns Accept only when every instruction is checked, all graph checks pass, and a solver proves the obligation. Provided the frontend models the ISA faithfully and the lifting rules and solvers are sound, Accept guarantees that on every valid input, every schedule finishes without violating the legality guard and matches $\Psi$ within tolerance $\varepsilon$ over $\mathbb{R}$ (Theorem 4, Appendix A.6). Any remaining soundness gap therefore lies in unchecked modeling assumptions such as idealized reals, exact substitutions, or ISA models (§3.5).

Revolta returns Reject when a graph check fails, or when it finds a valid input violating the legality guard or the tolerance on $\Phi_{\mathrm{low}}$. Only such a counterexample certifies a violation, and even where unchecked assumptions weaken Accept, violations found under the model still expose real bugs. Otherwise, Revolta returns Unknown whenever it cannot decide, such as when an instruction goes unchecked or the solvers cannot resolve the obligation or its lifting conditions. Checkable gaps therefore limit coverage, not soundness.

### 3.5 Limitations

**Checked scope limits.**  Under a fixed launch configuration, the event graph must be static, so instruction instances, memory addresses, and synchronization cannot depend on input values. Input-dependent branches are supported only when both arms compute pure register arithmetic and reconverge into `if` or select expressions without altering the graph. Data-dependent loop bounds and indirect memory accesses are unsupported, and Revolta does not mitigate path explosion across nested symbolic branches. Atomics and nondeterministic instructions are out of scope. Schedule-dependent values may enter only through memory reads checked for races and cannot drive branches or graph construction, ruling out probes and registers such as `%clock`, general `try_wait`/`test_wait` branching, or CLC work-stealing. Benign data races, such as concurrent writes of the same value without synchronization, are conservatively rejected.

**Unchecked modeling assumptions.**  Following Volta [28], idealized-real arithmetic omits IEEE-754 rounding, NaNs, infinities, overflow, and subnormals, so finite-precision guarantees require separate evaluation-error bounds. Extending verification to precision-reducing quantization, such as lowering FP8 to FP4, and rounding-error propagation across conversions remains future work. Each run simulates one execution block, defaulting to CTA 0 in a single-CTA cluster on PTX, one workgroup on AMD, or one core on Trainium. Revolta neither checks cross-block interactions nor verifies that unsimulated blocks produce isomorphic event graphs. Simulating other blocks, such as boundary tiles, and checking conflict-free global accesses extend directly, whereas inter-block and multi-kernel synchronization remain future work. Target-specific modeling assumptions, including PTX-to-native compilation, PTX weak-memory transitivity, and Trainium’s compiler ordering, are detailed in Appendices B–D.

## 4 Graph Checks

Rather than modeling racy weak-memory executions, Revolta takes a data-race-free (DRF) approach [2, 58] and runs three checks on the event graph in order (Figure 4) so one simulated schedule suffices for all executions. Two properties ensure every schedule unfolds to this same graph: simulation checks that emitted events and addresses depend neither on input values nor on schedule-dependent values, which enter only through memory reads (§3.5), and the barrier check (§4.1) proves that every schedule matches the same arrivals to the same waits. On the resulting fixed execution order, the shared-memory check (§4.2) rules out unordered conflicting accesses, and custom checks (§4.3) enforce ISA-specific visibility and lifetime rules. When all three pass, the uniqueness theorem (§4.4) guarantees that every hardware schedule computes the same result as the simulated one.

### 4.1 Barrier Checks

Warp-specialized kernels, such as the fused GEMM of §1, split work between producer and consumer warps and synchronize them through barriers reused across loop iterations, where each reuse is a new generation [98]. The first check establishes that the kernel is _well-synchronized_ (§3.2), meaning every schedule matches the same updates with the same waits in each generation. For example, suppose two producer warps each copy half of a tile and arrive at a barrier expecting two arrivals before a consumer reads the tile. Because barrier arrivals are non-blocking, the first producer can advance to its next iteration and arrive twice before the second arrives once; since the barrier counts arrivals rather than warps, it releases the consumer to read the unwritten half in some schedules only. For countdown barriers, where every arrival decrements one counter, Weft [98] rules this out from one simulation by checking that each barrier’s successive generations stay ordered, which suffices because no proper subset of a generation’s arrivals can complete it.

When a barrier’s updates can both increase and decrease its counter, however, a proper subset of a generation’s updates can complete it early, requiring an extra custom check during barrier checking to fix the execution order (§4.3). Appendix A.3 defines $\textsc{WellSync}(P)$ (Algorithm A.3) and proves it necessary and sufficient (Theorem 1).

###### Theorem 1 (Well-synchronization check).

$P$_is well-synchronized if and only if $\textsc{WellSync}(P)$ returns $\mathsf{true}$._

###### Proof.

Deferred to Appendix A.3 and Appendix A.4. ∎

| Rule                 | Events (check keys)                                      | Scope      | Check   | Requirement                                            |
| -------------------- | -------------------------------------------------------- | ---------- | ------- | ------------------------------------------------------ |
| **Proxy fence**      | generic write $\to$ `fence.proxy.async` $\to$ async read | address    | Through | A fence lies on a path from write to read              |
| **TMEM lifetime**    | `tcgen05.alloc $\to$ access $\to$ tcgen05.dealloc`       | allocation | Between | Accesses stay in a live alloc; no double alloc/free    |
| **TMEM allocation**  | `tcgen05.alloc`                                          | CTA        | Ordered | Allocations are mutually ordered in either direction   |
|                      | `tcgen05.alloc $\to$ relinquish_alloc_permit`            | CTA        | Before  | Every allocation precedes the permit release           |
| **Barrier lifetime** | `mbarrier.init $\to$ use $\to$ mbarrier.inval`           | barrier    | Between | Uses stay between init and inval; no double init/inval |
| **Barrier prefix**   | `mbarrier updates`                                       | generation | Prefix  | No proper prefix reaches $(r,t)=(0,0)$                 |

Table 1: Examples of PTX custom checks and the check keys attached to events (Prefix attaches counter deltas).

### 4.2 Shared-Memory Checks

Once the well-synchronization check succeeds, the barrier edges are the same in every schedule. The next step is to ensure that every pair of conflicting reads and writes is ordered, where two accesses _conflict_ if they target the same location and at least one of them is a write. Revolta computes the transitive closure of the event graph, which is the execution order $<_{\mathrm{exec}}$ (Definition 5), and requires this closure to contain an edge between the two accesses of every conflicting pair. An edge from $a$ to $b$ means that $a$ must happen before $b$ in every schedule, so $a$ is visible to $b$ once visibility rules hold (§4.3).

Figure 4(b) shows two threads that write different values to the same location $x$, meet at a barrier, and then read $x$. The barrier orders both writes before both reads in the closure; in particular, $W_{2}$ is ordered with Thread 0’s read. The closure contains no edge between $W_{1}$ and $W_{2}$ because the barrier does not order the writes, so the check reports a write–write race.

Two conflicting accesses _race_ if two schedules execute them in opposite orders, as the two writes do here.

###### Theorem 2 (Race freedom).

_Let $P$ be well-synchronized. $P$ has no race if and only if every pair of conflicting reads and writes is ordered by $<\_{\mathrm{exec}}$._

###### Proof.

Deferred to Appendix A.5. ∎

### 4.3 Custom Checks

Well-synchronization and conflict ordering do not yet make a kernel valid: each ISA imposes extra ordering obligations of its own. PTX memory proxies are one example. Ordinary loads and stores use the _generic_ proxy, whereas asynchronous engines such as TMA copies and `tcgen05` operations use the _async_ proxy [69]. The two proxies follow separate hardware paths, so ordering a generic write before an async read in $<_{\mathrm{exec}}$ does not guarantee that the engine sees the written data: in Figure 4(c), the write to $Y[1]$ precedes the async read of $Y[1]$, yet the kernel is invalid because no `fence.proxy.async` lies between them. Such obligations differ across ISAs and change with each hardware generation, so Revolta does not build them into its graph checks.

**Builtin checks.**  Frontends invoke `add_check` (§3.2) with five builtin checks over $<_{\mathrm{exec}}$ and barrier updates, scoped to an address range, allocation, barrier, or CTA, binding events to keys via `label`.

- •

Ordered$(k)$ requires $a<_{\mathrm{exec}}b$ or $b<_{\mathrm{exec}}a$ for every distinct pair $(a,b)$ labeled with $k$ in scope.

- •

Before$(k_{1},k_{2})$ requires $a<_{\mathrm{exec}}b$ for every $a$ labeled with $k_{1}$ and $b$ labeled with $k_{2}$ in scope.

- •

Between$(k_{\mathrm{start}},k_{\mathrm{eff}},k_{\mathrm{end}})$ chains Before across a resource lifetime. At most one event $s$ carries $k_{\mathrm{start}}$ and one $d$ carries $k_{\mathrm{end}}$ in scope, requiring $s<_{\mathrm{exec}}e$ for every $k_{\mathrm{eff}}$ event $e$, plus $s<_{\mathrm{exec}}d$ and $e<_{\mathrm{exec}}d$ if $d$ is present.

- •

Through$(k_{1},k_{\mathrm{via}},k_{2})$ requires, whenever $a<_{\mathrm{exec}}b$ for $a$ labeled with $k_{1}$ and $b$ labeled with $k_{2}$ in scope, a path from $a$ to $b$ through $k_{\mathrm{via}}$ events, such as a generic write reaching an async read through a proxy fence.

- •

Prefix$(\Delta r,\Delta t)$ applies to barriers whose updates can both increase and decrease the counter, requiring that no incomplete prefix (Footnote 4: A _prefix_ of a generation is a set of its updates that contains every predecessor of each update it contains.) of a generation’s updates reach zero and fire the barrier before the generation completes. Unlike the four checks above, it runs during barrier checking (§4.1).

Decoupling vertex labels from shared solvers keeps algorithmic complexity out of frontends and ISA logic out of the shared checker. An ISA rule in an existing family needs only `add_check` and `label` calls in the frontend, while a new family adds one reusable solver.

| Frontend declaration               |                       | Checker solver |
| ---------------------------------- | --------------------- | -------------- |
| Update                             | $(\Delta r,\Delta t)$ | Weight $w$     |
| `arrive`                           | $(-1,0)$              | $-\lambda$     |
| `expect_tx of $n$ bytes`           | $(0,+n)$              | $+n$           |
| Completion of an $n$-byte copy     | $(0,-n)$              | $-n$           |
| `arrive.expect_tx of $n$ bytes`    | $(-1,+n)$             | $n-\lambda$    |
| Recycle with $k$ expected arrivals | $(+k,0)$              | $+k\lambda$    |

Table 2: PTX `mbarrier` updates. The frontend declares only counter deltas $(\Delta r,\Delta t)$ and recycle count $k$; the checker translates them to scalar weights $w$ for min-cut.

**(a) Shift is**

**a****mov****operation**

$\mathsf{extract}_{0}$

$\mathsf{shr}$

$\mathsf{merge}$

$16$

$h_{0}$

$h_{1}$

$h_{1}:\mathsf{fp}_{\mathrm{FP16}}$

$h_{1}$

**(b) Shift and mask are**

**a bit extraction**

$\mathsf{and}$

$\mathsf{ashr}$

$1$

$p$

$s$

$p:\mathsf{int}_{32}$

$\mathsf{extract}_{s}$

$p$

**(c) AND operation is**

**a lane-wise absolute value**

$\mathsf{and}$

$\mathsf{merge}$

`0x7fff7fff`

$h_{0}$

$h_{1}$

$h_{i}:\mathsf{fp}_{\mathrm{FP16}}$

$\mathsf{merge}$

$\mathsf{abs}$

$h_{0}$

$\mathsf{abs}$

$h_{1}$

**(d) Substitution example:**

**tanh-based GELU**

$\mathsf{mul}$

$\mathsf{mul}$

$\mathsf{add}$

$z$

$0.5$

$\mathsf{tanh}$

$1$

$\mathsf{mul}$

$\sqrt{2/\pi}$

$\mathsf{fma}$

$0.044715$

$z^{3}$

$z$

$\mathrm{GELU}$

$z$

Figure 5: Four different types of lifting patterns as rewrites of typed expression trees (arrows point from before to after lifting).

**Case study: solving Prefix by min-cut.**  Prefix, whose min-cut reduction we independently discovered alongside SentryWard [117], illustrates how this decoupling keeps complex graph algorithms out of the frontend. A PTX `mbarrier` tracks both expected arrivals $r$ and expected transaction bytes $t$ [69], where `arrive` decrements $r$, `expect_tx` adds a copy’s size to $t$, copy completion subtracts it, and the generation completes at $(r,t)=(0,0)$. Because $t$ rises and falls, a generation can fire early. In Figure 4(a), barrier `full` of Figure 3 starts at $(1,0)$ waiting for arrival $a$ and a 128-byte copy ($e$, then $c$). The simulated schedule $e,a,c$ completes after the copy, but nothing orders $a$ after $e$. Running $a$ first reaches $(0,0)$, releasing the consumer to read $B[1]$ before the copy finishes and shifting $e$ and $c$ to the next generation.

A generation can have exponentially many prefixes, yet the frontend never reasons about them. It supplies only the initial count and each update’s counter delta $(\Delta r,\Delta t)$ (Table 2), while the shared solver compiles those deltas into a weighted DAG and solves it via max-flow/min-cut independently of the ISA. Let $\lambda$ be one more than the total bytes announced in the generation, and weight each update $u$ by $w(u)=\lambda\Delta r(u)+\Delta t(u)$. Then $\lambda r+t=0$ exactly at completion, and a prefix $S$ shifts it by $\sum_{u\in S}w(u)$. Testing whether any proper prefix reaches zero early reduces to minimum-weight closure on the DAG (Lemma 3, Appendix A.4), solved via maximum flow [41] in $O(nm)$ time per cut for $n$ nodes and $m$ edges [80], negligible for small generations. In Figure 4(a), $\lambda=129$, the recycle sets the counter to $129$, and $e$, $a$, and $c$ have weights $+128$, $-129$, and $-128$. The minimum-weight prefix $\{a\}$ reaches zero before $e$ and $c$ run, so the check rejects the kernel. Ordering $e$ before $a$ or fusing them into `arrive.expect_tx` prevents it.

**Checks for PTX.**  Table 1 lists the rules that the PTX frontend declares (Appendix B). The _proxy fence_ and _barrier prefix_ rules are motivated above. _TMEM lifetime:_ Blackwell tensor memory is allocated in column blocks by `tcgen05.alloc` and freed by `tcgen05.dealloc`, and PTX forbids accessing columns outside a live allocation [69], so every access must fall between the two. _TMEM allocation:_ PTX constrains the sequence of allocations in a CTA (their sizes may not increase) and forbids allocating after `relinquish_alloc_permit`, so allocations must be ordered with each other and precede the release. _Barrier lifetime:_ an `mbarrier` is defined only between `mbarrier.init` and `mbarrier.inval`, so every arrival, wait, or tracked copy must fall between them.

AMD and Trainium need no proxy or lifetime rules beyond the shared graph checks; Appendices B, C, and D detail each target’s lowering and assumptions.

### 4.4 Uniqueness Theorem

With the three checks of §4.1–§4.3 in place, no schedule can change which write any instruction reads or violate an ISA rule, so Revolta extracts the kernel’s computation by stepping through the single simulated schedule symbolically. Starting with a symbolic variable for each kernel input, each instruction combines its operand expressions into a typed expression for its result and records any runtime legality condition (such as an in-bounds address check) in the kernel’s _legality guard_ $g_{P}$. Input-independent conditions evaluate to constants during simulation [20]; the remaining input-dependent conditions stay in $g_{P}$ for the solver backends to prove (§3.4). At the end of the trace, the expressions left in the output locations form the kernel’s _low-level output expression_ $\Phi_{\mathrm{low}}$ (§3.3).

###### Theorem 3 (Uniqueness of symbolic expressions).

_Let $P$ be a kernel’s event graph, with output expression $\Phi\_{\mathrm{low}}$ and legality guard $g\_{P}$ extracted from the simulated schedule. If $P$ passes the barrier and shared-memory checks (Theorems 1 and 2), every schedule of $P$ builds the same typed expression tree $\Phi\_{\mathrm{low}}$; on every input $x$, each schedule violates no guard if and only if $g\_{P}(x)$ holds, and outputs $\Phi\_{\mathrm{low}}(x)$._

###### Proof.

Deferred to Appendix A.5. ∎

When $P$ also passes custom checks (§4.3), every hardware execution under our target model (Appendix A.1) follows a schedule of $P$ and computes $\Phi_{\mathrm{low}}(x)$ whenever $g_{P}(x)$ holds.

## 5 Expression Lifting

_Progressive lifting_ reconstructs the mathematical structure hidden by the bit-level manipulations and numerical approximations described in §2.2, making optimized kernels easier to compare with their reference specifications. We organize lifting into _three phases_: _performance lifting_, _type-aware lifting_, and _substitution lifting_. The first phase runs in the ISA-specific frontend (§3.1); the next two are shared passes over the arithmetic unit’s operations. Phase 2 produces the higher-level expression $\Phi$, and Phase 3 applies algebraic substitutions within that same representation. Their transformations are

$$
\text{Kernel}\xrightarrow{1}\Phi_{\mathrm{low}}\xrightarrow{2}\Phi\xrightarrow{3}\Phi[p\mapsto q].
$$

**Phase 1: Performance lifting.**  The frontend builds the low-level output expression $\Phi_{\mathrm{low}}$ from the ISA kernel, removing non-arithmetic performance controls that do not affect the verified computation. For example, PTX’s `.L1::evict_last` hint favors retaining data in cache [69], while AMD CDNA4’s non-temporal (`NT`) bit indicates that data reuse is not expected [1]. These hints disappear from $\Phi_{\mathrm{low}}$ while the underlying loads remain represented in the event graph; identifying them requires ISA-specific checks.

**Phase 2: Type-aware lifting.**  The second phase lifts $\Phi_{\mathrm{low}}$ to a higher-level expression $\Phi$ in the typed numerical IR, using types and encodings to recover the numerical operations behind bitwise instructions. Figure 5 gives concrete rewrites, each possible only because the operand’s underlying type is known, and Appendix A.6 provides a table of type-aware rewrites. Clearing or toggling the top bit is an absolute value or a negation because it is the FP32 sign bit; on an integer it is neither. Masking both halves of a word is a lane-wise absolute value only if the word packs two FP16 lanes; on one FP32 value it clears a mantissa bit. A right shift by the lane width moves the upper lane down unchanged; on an integer it divides by a power of two. A shift and a one-bit mask extract one bit only for shifts below the word’s width.

Revolta contains around 80 such rewrites. All are generic: each is stated over a type, an encoding, or a byte layout, and none names a kernel or an ISA. BitDelta has no rule of its own; its decoding is bit extraction followed by ordinary arithmetic.

**Phase 3: Substitution lifting.**  Phase 3 replaces each matched numerical pattern $p$ in $\Phi$ with a mathematical operator $q$ via $\Phi\leftarrow\Phi[p\mapsto q]$. These algebraic substitutions operate on the numerical meaning recovered in Phase 2, matching patterns over $\mathbb{R}$ independently of machine types and encodings.

For example, the fused GEMM’s $\tanh$-based GELU formula (§2.2) is replaced by a single GELU operator under the chosen approximation model (Figure 5(d)), yielding $\mathrm{GELU}(AB)$. In the figure, $z^{3}$ abbreviates $\mathsf{mul}(\mathsf{mul}(z,z),z)$ and $\mathsf{tanh}$ denotes `tanh.approx.f32`. Because these patterns recur, reusable rewrites avoid a new Lean proof per occurrence (§7.3). Since substitutions are treated as exact (§3.4), the bounds in Table 5 come from direct Lean proofs of its kernels.

## 6 Implementation

**Overview.**  Revolta comprises 41,929 lines of Rust and 63 of Lean, excluding the external crates that parse assembly into a usable representation (31,843 lines) and will be released independently of Revolta. Line counts overstate frontend complexity. The three frontends are 49% of the code, yet each is just a long list of simple, independent instruction cases that is easy to review. PTX (11,414 lines) handles instruction modifiers, tensor operations, and asynchronous transfers; AMD (7,290) tracks physical registers, active lanes, and explicit waits; Trainium (1,723) emulates NKI.ISA tensor operations, excluding native lowering. The rest is shared infrastructure, smaller but denser because it implements the lifting, graph-checking, and solving algorithms. Typed expressions and lifting use 6,283 lines; specifications, 1,872; driver and utilities, 4,447; and the event graph (2,402) and graph checks (1,798) use vector blocks for reachability queries and max-flow/min-cut to validate barrier prefixes across ISAs. All targets share Revolta’s canonicalization solver (2,213 lines), which checks exact equivalence by reducing expressions to canonical forms [28], and a Lean backend (2,487 Rust and 63 Lean lines) [62]. The Lean backend translates candidate and reference expressions into a _challenge_ of one equality or absolute-error proposition per output element, with inputs quantified over the reals and the user’s tolerance $\varepsilon$ fixed in the challenge. Acceptance requires proofs using only permitted axioms (none equates an approximation with the exact function, which would admit wrong kernels), an unchanged challenge, and `leanchecker` replay.

**ISA modeling limitations.**  Blackwell PTX’s weak memory model [58] combines asynchronous transfers, Tensor Core execution, barrier phases, and memory proxies. Beyond §3.5, our PTX model adds transitivity and CLC assumptions and leaves `tcgen05.mma`, `tcgen05.cp`, and `tcgen05` fence ordering out of scope (Appendix B). On Trainium, NKI.ISA hides native synchronization [5], so we assume compiler-inserted ordering (Appendix D).

**AI assistance.**  The research ideas, checks and system design are ours. We used AI coding assistants in implementation.

## 7 Evaluation

Our evaluation answers four questions:

- **Q1**

Does one lifting and solving pipeline verify PTX, AMD, and Trainium library kernels and detect bugs? (§7.2)

- **Q2**

Can Revolta verify approximate kernels under explicit error bounds, and how much do approximation transformations reduce the cost of Lean proofs? (§7.3)

- **Q3**

Does type-aware lifting recover the numerical meaning of bit-level code? (§7.4)

- **Q4**

Does Revolta handle kernel sizes used in production LLMs and other AI workloads? (§7.5)

### 7.1 Experimental Setup

We target NVIDIA PTX, including Blackwell SM100 [69]; AMD CDNA4 assembly for `gfx950` (Instinct MI355X) [1]; and AWS Trainium’s NKI.ISA tensor-instruction interface [5]. We evaluate kernels from widely used libraries [20, 75, 24, 22, 32, 25, 78, 40, 105, 109, 108, 111, 8, 9, 17, 91, 92, 39, 93, 67, 66] using their intended workloads and configurations. Each query pairs a kernel with its specification, launch configuration, and input domain under the verdicts of §3.4, where a _finding_ requires a concrete violation witness. We use Claude Opus 5.5 to generate Lean proofs. Unless otherwise stated, we run Revolta using 16 CPU cores and 64 GB of RAM on a node with two 32-core AMD EPYC 9334 processors.

| Source                           | Tested | Accepted | Benign races | Findings |
| -------------------------------- | ------ | -------- | ------------ | -------- |
| **PTX libraries**                |        |          |              |          |
| AI as a Compiler                 | 77     | 75       | 1            | 2        |
| CUTLASS                          | 28     | 26       | 20           | 2        |
| DeepGEMM                         | 3      | 0        | 0            | 3        |
| FlashAttention                   | 12     | 11       | 0            | 1        |
| FlashInfer                       | 33     | 31       | 3            | 2        |
| FlashMLA                         | 4      | 4        | 0            | 0        |
| TensorRT-LLM                     | 138    | 123      | 0            | 15       |
| ThunderKittens                   | 28     | 20       | 0            | 8        |
| TileLang                         | 10     | 8        | 2            | 2        |
| Triton (TritonBench)             | 53     | 36       | 7            | 17       |
| Triton Gluon                     | 24     | 19       | 1            | 5        |
| vLLM                             | 180    | 170      | 0            | 10       |
| Total                            | 590    | 523      | 34           | 67       |
| **AMD HIP kernels**              |        |          |              |          |
| AITER                            | 20     | 16       | 0            | 4        |
| AKLR                             | 14     | 11       | 0            | 3        |
| CLBlast                          | 5      | 4        | 0            | 1        |
| Composable Kernels               | 30     | 17       | 0            | 13       |
| FlyDSL                           | 28     | 22       | 0            | 6        |
| HipKittens                       | 13     | 5        | 0            | 8        |
| MIOpen                           | 22     | 19       | 0            | 3        |
| Triton AMD                       | 5      | 5        | 0            | 0        |
| Total                            | 137    | 99       | 0            | 38       |
| **AWS Trainium (NKI.ISA model)** |        |          |              |          |
| nki-samples                      | 22     | 22       | 0            | 0        |
| nki-library                      | 20     | 18       | 0            | 4        |
| Total                            | 42     | 40       | 0            | 4        |
| **Fused**                        |        |          |              |          |
| CUTLASS                          | 18     | 18       | 0            | 0        |
| AMD                              | 18     | 18       | 0            | 2        |
| OpenCL                           | 18     | 18       | 0            | 0        |
| Triton                           | 18     | 18       | 0            | 0        |
| Total                            | 72     | 72       | 0            | 2        |

Table 3: Verification coverage for library and fused kernels.

### 7.2 Verification of standard kernels

| ID  | Target  | Library / kernel             | Bug and effect                             | Fix                                          |
| --- | ------- | ---------------------------- | ------------------------------------------ | -------------------------------------------- |
| 1   | PTX     | vLLM fused-A GEMM            | 32 lanes re-initialize live mbarriers.     | Initialize each mbarrier from lane 0.        |
| 2   | PTX     | TensorRT-LLM Kimi-K3 attnRes | Wrong TMEM lane quadrant: early dealloc.   | Per-warp quadrant, wait before dealloc.      |
| 3   | PTX     | TensorRT-LLM MLA merge       | In-place stats store races with loads.     | Sync the token’s lanes before the store.     |
| 4   | PTX     | CUTLASS SM100 cp.async^6     | Missing async-proxy fence after cp.async.  | Fence shared memory after consumer wait.     |
| 5   | AMD     | AITER fused QK RMSNorm       | LDS race between rows’ reductions.         | Barrier before each later row’s reduction.   |
| 6   | AMD     | FlyDSL gfx950 GEMM           | Swizzle crosses rows: wrong outputs.       | Size the LDS swizzle to $\mathit{block\_k}$. |
| 7   | AMD     | HipKittens BF16 GEMM         | LDS tile read before its load lands.       | Read the tile after every wave’s wait.       |
| 8   | NKI.ISA | nki-library conv3d bwd       | 2D path yields incorrect gradients.        | Use 3D when any depth exceeds one.           |
| 9   | NKI.ISA | nki-library gdn_cte_bwd      | Comment that dge_mode.none drops ordering. | Correct the spec, no actual race.            |

Table 4: Case studies of approved and fixed issues.

| **Elementwise Triton activations** |                    |           |                   |       |            |       |                       | **GEMMs fused with activations** |                    |           |                   |       |         |       |              |
| ---------------------------------- | ------------------ | --------- | ----------------- | ----- | ---------- | ----- | --------------------- | -------------------------------- | ------------------ | --------- | ----------------- | ----- | ------- | ----- | ------------ |
| Kernel                             | $\varepsilon$      | With pass | Lean duration (s) |       |            |       | Speedup               | Kernel                           | $\varepsilon$      | With pass | Lean duration (s) |       |         |       | Speedup      |
|                                    |                    | (s)       | Prep.             | Write | Verify     | Total |                       |                                  |                    | (s)       | Prep.             | Write | Verify  | Total |              |
| `tanh`                             | $9{\times}10^{-8}$ | 0.0019    | 37                | 826   | 133 (3)    | 996   | $520{,}000\times$     | CUTLASS GELU (tanh)              | $8{\times}10^{-9}$ | 12.4      | 40                | 872   | 133 (3) | 1,045 | $84.4\times$ |
| `softplus`                         | $2{\times}10^{-6}$ | 0.0022    | 37                | 554   | 253 (4)    | 844   | $390{,}000\times$     | AMD sigmoid                      | $4{\times}10^{-9}$ | 9.72      | 226               | 632   | 587 (2) | 1,444 | $149\times$  |
| `gelu_erf_as`                      | $3{\times}10^{-7}$ | 0.0017    | 13                | 2,384 | 4,439 (18) | 6,836 | $4{,}000{,}000\times$ | OpenCL SiLU                      | $8{\times}10^{-9}$ | 11.5      | 43                | 591   | 518 (1) | 1,152 | $99.9\times$ |
| `gelu_erf`                         | $1{\times}10^{-5}$ | 0.0027    | 148               | 2,934 | 741 (4)    | 3,823 | $1{,}400{,}000\times$ | Triton GELU (tanh)               | $8{\times}10^{-9}$ | 21.2      | 265               | 655   | 294 (3) | 1,214 | $57.4\times$ |

Table 5: Verification times (s); $\varepsilon$ is the tightest proven bound and parentheses count Lean verify calls.

We evaluate 841 kernels: 590 PTX kernels from 12 libraries, 137 AMD kernels from eight, 42 Trainium kernels from two, and 72 fused GEMMs (Table 3). We select common workloads from each library, covering matrix multiplication, FlashAttention, softmax, RMSNorm, activation functions, convolution, and pooling. We opened pull requests for reported bugs; maintainers across all three ISAs accepted 28.

**Error profiles and case studies.**  We find bugs in 111 of 841 tested kernels. Their types differ across the three ISAs, and all 34 benign races are in PTX kernels. Our PTX findings include synchronization, instruction-precondition, and indexing defects. AMD’s simpler ISA exposes fewer opportunities for races. (Footnote 5: For AMD Instinct MI355X; future AMD architectures may differ.) Arithmetic and indexing defects dominate its findings. Table 4 presents nine representative issues across the three ISAs, all found using Revolta.

### 7.3 Lifting with Approximations

For Q2, we evaluate Revolta’s ability to lift kernels with numerical approximations on two manually constructed sets: four standalone Triton activation kernels using polynomial approximations (§2.2), and GEMMs fused with 16 PyTorch activations [87]: ReLU, LeakyReLU, Hardtanh, Hardsigmoid, Hardswish, Softshrink, ELU, CELU, SELU, Sigmoid, SiLU, Tanh, and two forms each of GELU [85] and Softplus [86]. CUTLASS, AMD, OpenCL, and Triton each implement 18 variants, 72 kernels in total (Table 3, Fused). Ten activations branch on input values, which Volta cannot execute as it requires static branch conditions [28]; the rest compile to numerical approximations. Revolta verifies both sets: Lean bounds the error of the four standalone activations (Table 5, left) and, after fixes, Revolta verifies all 72 fused GEMMs against $C=\phi(AB)$. We compare direct Lean proofs with verification through a shared transformation pass of reusable rewrites.

Direct Lean verification is slow: an LLM agent must write a proof for each obligation and Lean must check it [88, 61]. The transformation pass speeds up verification of the four standalone activations by $390{,}000$-$4{,}000{,}000\times$ (Table 5, left). On the four fused GEMM examples (right), it cuts verification time from 1,045-1,444 s to 9.72–21.2 s, a $57.4$–$149\times$ speedup; each kernel produces a $64\times 256$ output tile, and even checking cached Lean proofs takes 95–133 s. Phase 3’s reusable rewrites (§5) let canonicalization resolve each occurrence without a new Lean proof, enabling feedback inside kernel-generation or LLM training loops.

Verification exposed two AMD kernel bugs, both reported and fixed. In CK Tile’s `FastGeluAsm`, inline assembly overwrote a register still needed by the surrounding computation; the other arose when linking a function used by a fused kernel.

### 7.4 Bitwise Functions

For Q3, we test type-aware lifting (§5) on two production binary GEMMs from CUTLASS and AMD, and three BitDelta versions [53]. The binary GEMMs implement signed binary dot products with XNOR and population count [42]. BitDelta decodes packed bits into $\pm 1$ matrix operands; we evaluate Triton-generated PTX and AMD CDNA4 assembly, plus PTX from _AI as a Compiler_ [20]. No existing framework verifies these five kernels against their arithmetic specifications.

### 7.5 Matrix multiplication scaling

For Q4, we scale matrix multiplication along the reduction dimension, as it uses the most verifier memory of our evaluated kernels.

Figure 6 reports verification time and peak memory for one $256\times 64$ output block (16,384 outputs) of multiplying two square $K\times K$ matrices ($K=256$-$8192$, reading $256\times K$ and $K\times 64$ slices) across the three ISAs. The three ISAs show similar timing trends, rising from 12-14 seconds at $K=256$ to 453-558 seconds at $K=8192$. Peak memory increases from 1.21 GiB to 36.94 GiB on PTX, 1.15 GiB to 35.94 GiB on AMD, and 1.05 GiB to 32.88 GiB on NKI.ISA. This demonstrates that Revolta scales to realistic workloads.

Figure 6: Matrix multiplication scaling experiment.

## 8 Related Work

(Footnote 6: footnotetext: Independent discovery.)

**Kernel generation and optimization.**  Compilers separate algorithms from schedules [89] and optimize tensor programs through autotuning [15, 106, 123], hardware tensor primitives [31], composable search [97], and warp-specialized software pipelining [100]. Search over loop-free binaries validates candidates [95]; tensor-program search checks equivalence probabilistically [116]. KPerfIR [38] shares a compiler IR for GPU performance analysis, whereas Revolta uses a shared representation for correctness across ISAs.

**LMs for kernels.**  Models learn tensor-program schedules [121]; benchmarks measure speed and sampled correctness [81]. Generators use reinforcement learning [11, 21, 54], refine CuTe kernels [94], target AMD Triton [113], or check data-flow invariants during agentic optimization [59]. Revolta pairs models with symbolic synthesis [26] to translate across ISAs, and adds reusable validation semantics.

**Kernel equivalence.**  Tools check kernel equivalence [28, 20], including real arithmetic with reduced concurrency [117, 36], detect PTX bugs [112], and bound floating-point error [47]. Other approaches use dependent types and separation logic [60] or check barriers [98]. At the training-system level, TrainVerify [57] verifies distributed training plans and OpGuard [124] compares production executions dynamically. Revolta instead verifies compiled kernels at the accelerator interface. Revolta shares type-aware lifting across ISAs and solvers.

**Concurrency.**  Static [49, 50, 13, 48, 19] and dynamic [29, 82, 44, 72] tools detect races; barrier analyses address synchronization [98] and deadlocks [18]. For CPUs, prior work separates instruction semantics from concurrency: Sail specifies sequential ISA behavior [10], while operational [33] and axiomatic [4] models define allowed concurrent executions. This work does not address functional equivalence. Weak-memory models for GPUs [3, 58] motivate Revolta’s explicit ordering and visibility checks, combined with functional proofs.

**Validation and rewriting.**  Translation validation checks individual compilations [83, 64], including bounded LLVM validation [56]. Equality saturation [102, 115, 118] and verified rewrites [65, 52] reason about expressions. Identity testing for exponentiation circuits [51] establishes guarantees for randomized finite-field checks used in Mirage. Revolta supplies lifted expressions retaining types and bit representations.

## 9 Conclusion

LLMs generate kernels faster than anyone can validate them, and existing verifiers fail where the speedups are: bit-level encodings, numerical approximations, and asynchronous execution. Revolta narrows this gap by running LLVM’s architecture in reverse. Frontends for PTX, AMD assembly, and NKI.ISA turn kernels into typed expressions and an event graph. Graph checks show that each kernel computes one expression in every schedule; shared lifting recovers its meaning despite approximations. A new ISA adds only a frontend. On 841 kernels, Revolta finds bugs in 111 and verifies bit-level and approximate kernels that prior verifiers reject.

## Acknowledgments

We thank Awad Muhammad and Osama Muhammad from AMD for their support and helpful discussions about AMD architectures. We also thank Mengdi Wu for insightful discussions.

## References

[1] Advanced Micro Devices, Inc. (2025) AMD instinct CDNA4 instruction set architecture: reference guide. Advanced Micro Devices, Inc.. Note: `https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf`Accessed November 14, 2026 External Links:
[2] S. V. Adve and M. D. Hill (1990) Weak ordering—a new definition. SIGARCH Comput. Archit. News 18 (2SI), pp. 2–14. External Links:
[3] J. Alglave, M. Batty, A. F. Donaldson, G. Gopalakrishnan, J. Ketema, D. Poetzl, T. Sorensen, and J. Wickerson (2015) GPU concurrency: weak behaviours and programming assumptions. SIGPLAN Not. 50 (4), pp. 577–591. External Links:
[4] J. Alglave, L. Maranget, and M. Tautschnig (2014) Herding cats: modelling, simulation, testing, and data mining for weak memory. ACM Transactions on Programming Languages and Systems (TOPLAS) 36 (2), pp. 1–74.
[5] Amazon Web Services (2026) Neuron kernel interface (NKI) documentation. AWS Neuron SDK 2.32.0 edition, Amazon Web Services. Note: `https://awsdocs-neuron.readthedocs-hosted.com/en/v2.32.0/nki/get-started/about/index.html`Accessed November 13, 2026 External Links:
[6] Amazon Web Services (2026) Trainium/Inferentia2 architecture guide for NKI. AWS Neuron SDK 2.32.0 edition, Amazon Web Services. Note: `https://awsdocs-neuron.readthedocs-hosted.com/en/v2.32.0/nki/guides/architecture/trainium_inferentia2_arch.html`Accessed November 24, 2026 External Links:
[7] AMD tanhF.cl: single-precision tanh in OCML (ROCm device libraries). Note: `https://github.com/ROCm/llvm-project/blob/e2c66c515606fff931494fcbb0472defb3b3aa10/amd/device-libs/ocml/src/tanhF.cl`Commit e2c66c5. Accessed November 24, 2026
[8] AMD (2026) AITER: AI tensor engine for ROCm. Note: `https://github.com/ROCm/aiter`Version 0.1.24.post1. Accessed November 28, 2026
[9] AMD (2026) AKLR: agentic kernel library for ROCm. Note: `https://github.com/AMD-AGI/AKLR`Accessed November 28, 2026
[10] A. Armstrong, T. Bauereiss, B. Campbell, A. Reid, K. E. Gray, R. M. Norton, P. Mundkur, M. Wassell, J. French, C. Pulte, S. Flur, I. Stark, N. Krishnaswami, and P. Sewell (2019) ISA semantics for armv8-a, risc-v, and cheri-mips. Proc. ACM Program. Lang. 3 (POPL). External Links:
[11] C. Baronio, P. Marsella, B. Pan, S. Guo, and S. Alberti (2026) Kevin: multi-turn rl for generating cuda kernels. In International Conference on Learning Representations, Vol. 2026, pp. 83418–83452.
[12] M. Batty, A. F. Donaldson, and J. Wickerson (2016) Overhauling sc atomics in c11 and opencl. In Proceedings of the 43rd Annual ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages, POPL ’16, New York, NY, USA, pp. 634–648. External Links:
[13] A. Betts, N. Chong, A. Donaldson, S. Qadeer, and P. Thomson (2012) GPUVerify: a verifier for gpu kernels. In Proceedings of the ACM International Conference on Object Oriented Programming Systems Languages and Applications, OOPSLA ’12, New York, NY, USA, pp. 113–132. External Links:
[14] Cerebras Systems Cerebras Labs SDK: architecture notes. Note: `https://labs.cerebras.ai/reference/architecture/`Accessed November 22, 2026
[15] T. Chen, T. Moreau, Z. Jiang, L. Zheng, E. Yan, H. Shen, M. Cowan, L. Wang, Y. Hu, L. Ceze, C. Guestrin, and A. Krishnamurthy (2018) TVM: an automated End-to-End optimizing compiler for deep learning. In 13th USENIX symposium on operating systems design and implementation (OSDI 18), pp. 578–594.
[16] S. Chetlur, C. Woolley, P. Vandermersch, J. Cohen, J. Tran, B. Catanzaro, and E. Shelhamer (2014) CuDNN: efficient primitives for deep learning. Vol. abs/1410.0759. Note: `https://arxiv.org/abs/1410.0759` External Links:
[17] CLBlast Contributors CLBlast repository. Note: `https://github.com/CNugteren/CLBlast`Accessed November 28, 2026
[18] T. Cogumbreiro, R. Hu, F. Martins, and N. Yoshida (2018) Dynamic deadlock verification for general barrier synchronisation. ACM Trans. Program. Lang. Syst. 41 (1). External Links:
[19] T. Cogumbreiro, J. Lange, D. L. Z. Rong, and H. Zicarelli (2021) Checking data-race freedom of gpu kernels, compositionally. In Computer Aided Verification: 33rd International Conference, CAV 2021, Virtual Event, July 20–23, 2021, Proceedings, Part I, Berlin, Heidelberg, pp. 403–426. External Links:
[20] F. Costa, C. Castes, T. Bourgeat, and A. Mirhoseini (2026) AI as a compiler: compiling Triton kernels without the Triton compiler. Note: `https://arxiv.org/abs/2609.36800` External Links:
[21] W. Dai, H. Wu, Q. Yu, H. Gao, J. Li, C. Jiang, W. Lou, Y. Song, H. Yu, J. Chen, W. Ma, Y. Zhang, J. Liu, M. Wang, X. Liu, and H. Zhou (2026) CUDA agent: large-scale agentic rl for high-performance cuda kernel generation. Note: `https://arxiv.org/abs/2602.24286` External Links:
[22] Dao AI Lab FlashAttention repository. Note: `https://github.com/Dao-AILab/flash-attention`Accessed November 28, 2026
[23] E. Darulova and V. Kuncak (2017) Towards a compiler for reals. ACM Trans. Program. Lang. Syst. 39 (2). External Links:
[24] DeepSeek-AI DeepGEMM repository. Note: `https://github.com/deepseek-ai/DeepGEMM`Accessed November 28, 2026
[25] DeepSeek-AI FlashMLA repository. Note: `https://github.com/deepseek-ai/FlashMLA`Accessed November 28, 2026
[26] S. Dong, Y. Wen, J. Bi, D. Huang, J. Guo, J. Xu, R. Xu, X. Song, Y. Hao, L. Li, X. Zhou, T. Chen, Q. Guo, and Y. Chen (2025) QiMeng-xpiler: transcompiling tensor programs for deep learning systems with a neural-symbolic approach. In Proceedings of the 19th USENIX Conference on Operating Systems Design and Implementation, OSDI ’25, USA. External Links:
[27] L. Dramko, J. Lacomis, E. J. Schwartz, B. Vasilescu, and C. Le Goues (2024) A taxonomy of c decompiler fidelity issues. In 33rd USENIX Security Symposium (USENIX Security 24), pp. 379–396.
[28] B. Driscoll, K. Dubey, A. Wei, N. Kayal, R. Sharma, and A. Aiken (2026) Equivalence checking of ml gpu kernels. Proc. ACM Program. Lang. 10 (OOPSLA2). External Links:
[29] A. Eizenberg, Y. Peng, T. Pigli, W. Mansky, and J. Devietti (2017) BARRACUDA: binary-level analysis of runtime races in cuda programs. In Proceedings of the 38th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI 2017, New York, NY, USA, pp. 126–140. External Links:
[30] Etched Frontier inference clusters. Note: `https://www.etched.com/`Accessed November 22, 2026
[31] S. Feng, B. Hou, H. Jin, W. Lin, J. Shao, R. Lai, Z. Ye, L. Zheng, C. H. Yu, Y. Yu, and T. Chen (2023) TensorIR: an abstraction for automatic tensorized program optimization. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2, ASPLOS 2023, New York, NY, USA, pp. 804–817. External Links:
[32] FlashInfer Contributors FlashInfer repository. Note: `https://github.com/flashinfer-ai/flashinfer`Accessed November 28, 2026
[33] S. Flur, K. E. Gray, C. Pulte, S. Sarkar, A. Sezgin, L. Maranget, W. Deacon, and P. Sewell (2016) Modelling the armv8 architecture, operationally: concurrency and isa. SIGPLAN Not. 51 (1), pp. 608–621. External Links:
[34] Fractile We are a chip-first frontier AI company. Note: `https://fractile.com/`Accessed November 23, 2026
[35] E. Frantar, R. L. Castro, J. Chen, T. Hoefler, and D. Alistarh (2025) MARLIN: mixed-precision auto-regressive parallel inference on large language models. In Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming, PPoPP ’25, New York, NY, USA, pp. 239–251. External Links:
[36] A. V. Gargary, G. Martínez, S. Burckhardt, G. Ebner, A. Jangda, M. Musuvathi, and T. Sorensen (2026) RESOLVE: language-agnostic validation of gpu kernels through testing, reduction, and proof. Note: `https://arxiv.org/abs/2610.05683` External Links:
[37] Google Cloud TPU architecture. Note: `https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm`Accessed November 22, 2026
[38] Y. Guan, Y. Fang, K. Zhou, C. Robeck, M. Ren, Z. Yu, Y. Ding, and A. Aziz (2025) KPerfIR: towards an open and compiler-centric ecosystem for gpu kernel performance tooling on modern ai workloads. In Proceedings of the 19th USENIX Conference on Operating Systems Design and Implementation, OSDI ’25, USA.
[39] Hazy Research HipKittens: fast and furious AMD kernels. Note: `https://github.com/HazyResearch/HipKittens`Accessed November 15, 2026
[40] Hazy Research ThunderKittens repository. Note: `https://github.com/HazyResearch/ThunderKittens`Accessed November 14, 2026; displayed star count: approximately 3.8k
[41] D. S. Hochbaum (2001) A new—old algorithm for minimum-cut and maximum-flow in closure graphs. Networks: An International Journal 37 (4), pp. 171–193.
[42] I. Hubara, M. Courbariaux, D. Soudry, R. El-Yaniv, and Y. Bengio (2016) Binarized neural networks. In Proceedings of the 30th International Conference on Neural Information Processing Systems, NIPS’16, Red Hook, NY, USA, pp. 4114–4122.
[43] JAX Authors Pallas: a JAX kernel language. Note: `https://docs.jax.dev/en/latest/pallas/index.html`Accessed November 22, 2026
[44] A. K. Kamath and A. Basu (2021) IGUARD: in-gpu advanced race detection. In Proceedings of the ACM SIGOPS 28th Symposium on Operating Systems Principles, SOSP ’21, New York, NY, USA, pp. 49–65. External Links:
[45] C. Lattner and V. Adve (2004) LLVM: a compilation framework for lifelong program analysis & transformation. In International symposium on code generation and optimization, 2004. CGO 2004., pp. 75–86.
[46] W. Lee, R. Sharma, and A. Aiken (2016) Verifying bit-manipulations of floating-point. In Proceedings of the 37th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI ’16, New York, NY, USA, pp. 70–84. External Links:
[47] W. Lee, R. Sharma, and A. Aiken (2017) On automatically proving the correctness of math.h implementations. Proc. ACM Program. Lang. 2 (POPL). External Links:
[48] A. Leung, M. Gupta, Y. Agarwal, R. Gupta, R. Jhala, and S. Lerner (2012) Verifying gpu kernels by test amplification. In Proceedings of the 33rd ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI ’12, New York, NY, USA, pp. 383–394. External Links:
[49] G. Li and G. Gopalakrishnan (2010) Scalable smt-based verification of gpu kernel functions. In Proceedings of the Eighteenth ACM SIGSOFT International Symposium on Foundations of Software Engineering, FSE ’10, New York, NY, USA, pp. 187–196. External Links:
[50] G. Li, P. Li, G. Sawaya, G. Gopalakrishnan, I. Ghosh, and S. P. Rajan (2012) GKLEE: concolic verification and test generation for gpus. SIGPLAN Not. 47 (8), pp. 215–224. External Links:
[51] J. Li and M. Wu (2026) Identity Testing for Circuits with Exponentiation Gates. In 17th Innovations in Theoretical Computer Science Conference (ITCS 2026), S. Saraf (Ed.), Leibniz International Proceedings in Informatics (LIPIcs), Vol. 362, Dagstuhl, Germany, pp. 95:1–95:22. External Links:
[52] A. Liu, G. L. Bernstein, A. Chlipala, and J. Ragan-Kelley (2022) Verified tensor-program optimization via high-level scheduling rewrites. Proc. ACM Program. Lang. 6 (POPL). External Links:
[53] J. Liu, G. Xiao, K. Li, J. Lee, S. Han, T. Dao, and T. Cai (2024) Bitdelta: your fine-tune may only be worth one bit. Advances in Neural Information Processing Systems 37, pp. 13579–13600.
[54] W. Liu, J. Xu, Y. Li, L. Zheng, T. Li, Q. Liu, and J. He (2026) Dr. kernel: reinforcement learning done right for triton kernel generations. Note: `https://arxiv.org/abs/2602.05885` External Links:
[55] Z. Liu and S. Wang (2020) How far we have come: testing decompilation correctness of c decompilers. In Proceedings of the 29th ACM SIGSOFT International Symposium on Software Testing and Analysis, pp. 475–487.
[56] N. P. Lopes, J. Lee, C. Hur, Z. Liu, and J. Regehr (2021) Alive2: bounded translation validation for llvm. In Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation, PLDI 2021, New York, NY, USA, pp. 65–79. External Links:
[57] Y. Lu, Y. Miao, C. Tan, P. Huang, Y. Zhu, X. Zhang, and F. Yang (2025) TrainVerify: equivalence-based verification for distributed llm training. In Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles, SOSP ’25, New York, NY, USA, pp. 237–253. External Links:
[58] D. Lustig, S. Sahasrabuddhe, and O. Giroux (2019) A formal analysis of the nvidia ptx memory consistency model. In Proceedings of the Twenty-Fourth International Conference on Architectural Support for Programming Languages and Operating Systems, ASPLOS ’19, New York, NY, USA, pp. 257–270. External Links:
[59] H. Mai, X. Guo, X. Ding, D. Li, Q. Yu, C. Guo, C. Wang, J. Zhao, C. Kozyrakis, and B. Yuan (2026) Ave: guiding agentic gpu optimization using data-flow invariants. In Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles, pp. 1055–1069.
[60] G. Martínez, B. Köpcke, J. Fiala, G. Ebner, T. Ramananandro, M. Steuwer, T. Sorensen, and N. Swamy (2026) Kuiper: correct and efficient gpu programming with dependent types and separation logic. Proc. ACM Program. Lang. 10 (PLDI). External Links:
[61] MLC Community (2026) What must we trust? how TxVerify uses a core/assumption split to formally verify production GPU kernels at the PTX level. Note: MLC BlogAccessed November 24, 2026 External Links:
[62] L. d. Moura and S. Ullrich (2021) The lean 4 theorem prover and programming language. In Automated Deduction – CADE 28: 28th International Conference on Automated Deduction, Virtual Event, July 12–15, 2021, Proceedings, Berlin, Heidelberg, pp. 625–635. External Links:
[63] National Institute of Standards and Technology Normal distribution. Note: NIST/SEMATECH e-Handbook of Statistical MethodsSection 1.3.6.6.1; accessed November 23, 2026
[64] G. C. Necula (2000) Translation validation for an optimizing compiler. SIGPLAN Not. 35 (5), pp. 83–94. External Links:
[65] J. L. Newcomb, A. Adams, S. Johnson, R. Bodik, and S. Kamil (2020) Verifying and improving halide’s term rewriting system with program synthesis. Proc. ACM Program. Lang. 4 (OOPSLA). External Links:
[66] (2025) Nki-library. GitHub. Note: `https://github.com/aws-neuron/nki-library`
[67] (2025) Nki-samples. GitHub. Note: `https://github.com/aws-neuron/nki-samples`
[68] M. Noonan, A. Loginov, and D. Cok (2016) Polymorphic type inference for machine code. In Proceedings of the 37th ACM SIGPLAN Conference on Programming Language Design and Implementation, pp. 27–41.
[69] NVIDIA Corporation (2026) Parallel thread execution ISA version 9.5. NVIDIA Corporation. Note: `https://docs.nvidia.com/cuda/parallel-thread-execution/`Accessed November 15, 2026 External Links:
[70] NVIDIA Research (2026) KDA: kernel design agents. Note: `https://github.com/NVlabs/kda`Accessed November 22, 2026
[71] NVIDIA Blackwell SM100 GEMMs. Note: CUTLASS 4.8.0 documentationAccessed November 22, 2026
[72] NVIDIA Compute sanitizer. Note: `https://docs.nvidia.com/compute-sanitizer/`
[73] NVIDIA CUDA Programming Guide: asynchronous data copies. Note: `https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html`Accessed November 24, 2026
[74] NVIDIA CuTe DSL: overview. Note: CUTLASS 4.3.1 documentationAccessed November 22, 2026
[75] NVIDIA CUTLASS repository. Note: `https://github.com/NVIDIA/cutlass`Accessed November 14, 2026; displayed star count: approximately 10.7k
[76] NVIDIA NVIDIA Ampere GPU Architecture tuning guide. Note: `https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html`Section 1.4, NVIDIA Ampere GPU Architecture Tuning. Accessed November 23, 2026
[77] NVIDIA NVIDIA Hopper tuning guide. Note: `https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html`Section 1.4, NVIDIA Hopper Tuning. Accessed November 22, 2026
[78] NVIDIA TensorRT-LLM repository. Note: `https://github.com/NVIDIA/TensorRT-LLM`Accessed November 28, 2026
[79] OpenAI (2026) OpenAI and Broadcom unveil LLM-optimized inference chip. Note: OpenAI announcementAccessed November 22, 2026
[80] J. B. Orlin (2013) Max flows in O(nm) time, or better. In Proceedings of the Forty-Fifth Annual ACM Symposium on Theory of Computing, STOC ’13, New York, NY, USA, pp. 765–774. External Links:
[81] A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini (2025) KernelBench: can llms write efficient gpu kernels?. In Proceedings of the 42nd International Conference on Machine Learning, ICML’25.
[82] Y. Peng, V. Grover, and J. Devietti (2018) CURD: a dynamic cuda race detector. In Proceedings of the 39th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI 2018, New York, NY, USA, pp. 390–403. External Links:
[83] A. Pnueli, M. Siegel, and E. Singerman (1998) Translation validation. In Proceedings of the 4th International Conference on Tools and Algorithms for Construction and Analysis of Systems, TACAS ’98, Berlin, Heidelberg, pp. 151–166.
[84] R. Pope (2026) MatX One and our series B. Note: `https://matx.com/research/series_b`February 24, 2026; accessed November 22, 2026
[85] PyTorch Contributors GELU. Note: PyTorch 2.15 documentation
[86] PyTorch Contributors Softplus. Note: PyTorch 2.15 documentation
[87] PyTorch Contributors torch.nn: non-linear activations. Note: PyTorch 2.15 documentationAccessed November 28, 2026
[88] W. Qiang, G. Yang, Y. Rong, and R. Gu (2026) TensorLean: formal verification of production GPU kernels. Note: `https://arxiv.org/abs/2612.05654` External Links:
[89] J. Ragan-Kelley, C. Barnes, A. Adams, S. Paris, F. Durand, and S. Amarasinghe (2013) Halide: a language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. In Proceedings of the 34th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI ’13, New York, NY, USA, pp. 519–530. External Links:
[90] Ricursive Intelligence Recursive self-improvement via AI for chip design and chip design for AI. Note: `https://www.ricursive.com/`Accessed November 22, 2026
[91] ROCm Contributors Composable kernel repository. Note: `https://github.com/ROCm/composable_kernel`Accessed November 14, 2026; displayed star count: 551. Read-only mirror following migration to ROCm/rocm-libraries
[92] ROCm Contributors FlyDSL repository. Note: `https://github.com/ROCm/FlyDSL`Accessed November 28, 2026
[93] ROCm Contributors MIOpen repository. Note: `https://github.com/ROCm/MIOpen`Accessed November 28, 2026
[94] T. Saba, Z. Chen, J. J. Li, A. Ouyang, X. Si, and F. Long (2026) CuTeGen: an llm-based agentic framework for generation and optimization of high-performance gpu kernels using cute. Note: `https://arxiv.org/abs/2604.01489` External Links:
[95] E. Schkufza, R. Sharma, and A. Aiken (2013) Stochastic superoptimization. In Proceedings of the Eighteenth International Conference on Architectural Support for Programming Languages and Operating Systems, ASPLOS ’13, New York, NY, USA, pp. 305–316. External Links:
[96] J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao (2024) FlashAttention-3: fast and accurate attention with asynchrony and low-precision. In Proceedings of the 38th International Conference on Neural Information Processing Systems, NIPS ’24, Red Hook, NY, USA.
[97] J. Shao, X. Zhou, S. Feng, B. Hou, R. Lai, H. Jin, W. Lin, M. Masuda, C. H. Yu, and T. Chen (2022) Tensor program optimization with probabilistic programs. In Proceedings of the 36th International Conference on Neural Information Processing Systems, NIPS ’22, Red Hook, NY, USA.
[98] R. Sharma, M. Bauer, and A. Aiken (2015) Verification of producer-consumer synchronization in gpu programs. In Proceedings of the 36th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI ’15, New York, NY, USA, pp. 88–98. External Links:
[99] M. Sirlanci, C. Yagemann, and Z. Lin (2025) An empirical study of c decompilers: performance metrics and error taxonomy. In Proceedings of the 20th ACM Asia Conference on Computer and Communications Security, pp. 1707–1723.
[100] R. Soi, R. Yadav, F. Kjolstad, A. Aiken, M. M. Dehnavi, M. Garland, and M. Bauer (2026) Optimal software pipelining and warp specialization for tensor core gpus. In Proceedings of the 20th USENIX Conference on Operating Systems Design and Implementation, USA.
[101] C. Sung, N. V. Shyamsunder, H. Zhang, D. Kroening, and J. Choi (2026) A barrier-free synchronization algorithm for multi-engine ai accelerators. Note: `https://arxiv.org/abs/2608.13757` External Links:
[102] R. Tate, M. Stepp, Z. Tatlock, and S. Lerner (2009) Equality saturation: a new approach to optimization. In Proceedings of the 36th Annual ACM SIGPLAN-SIGACT Symposium on Principles of Programming Languages, POPL ’09, New York, NY, USA, pp. 264–276. External Links:
[103] Tenstorrent TT-Metalium: lab 1: single core matrix multiplication. Note: TT-Metalium 0.66.0 documentationSection “Introduction to Tenstorrent Architecture.” Accessed November 22, 2026
[104] The LLVM Project AMDGPUISelLowering.cpp (LLVM AMDGPU backend). Note: `https://github.com/llvm/llvm-project/blob/4699396455c94eecf9ce497d2fa7e1228e79dded/llvm/lib/Target/AMDGPU/AMDGPUISelLowering.cpp`Commit 4699396. Accessed November 24, 2026
[105] TileLang Contributors TileLang repository. Note: `https://github.com/tile-ai/tilelang`Accessed November 28, 2026
[106] P. Tillet, H. T. Kung, and D. Cox (2019) Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, MAPL 2019, New York, NY, USA, pp. 10–19. External Links:
[107] Triton Contributors compiler.py (Triton AMD backend). Note: `https://github.com/triton-lang/triton/blob/c632609f290f089e7e72acf80eb4923cd037f34f/third_party/amd/backend/compiler.py`Commit c632609. Accessed November 24, 2026
[108] Triton Contributors Gluon overview. Note: `https://triton-lang.org/main/gluon/index.html`Accessed November 28, 2026
[109] Triton Contributors Triton repository. Note: `https://github.com/triton-lang/triton`Accessed November 28, 2026
[110] Triton Contributors Triton: development repository for the Triton language and compiler. Note: `https://github.com/triton-lang/triton/tree/c632609f290f089e7e72acf80eb4923cd037f34f`Commit c632609. Accessed November 24, 2026
[111] vLLM Contributors vLLM repository. Note: `https://github.com/vllm-project/vllm`Accessed November 28, 2026
[112] T. T. Vu and C. Tan (2026) Racer: hunting gpu kernel bugs with symbolic equivalence checking. Note: `https://arxiv.org/abs/2610.28429` External Links:
[113] J. Wang, V. Joshi, S. Majumder, X. Chao, B. Ding, Z. Liu, P. P. Brahma, D. Li, Z. Liu, and E. Barsoum (2025) Geak: introducing triton kernel ai agent & evaluation benchmarks. Note: `https://arxiv.org/abs/2507.23194` External Links:
[114] L. Wang, Y. Cheng, Y. Shi, Z. Tang, Z. Mo, W. Xie, L. Ma, Y. Xia, J. Xue, F. Yang, and Z. Yang (2025) TileLang: a composable tiled programming model for AI systems. Note: `https://arxiv.org/abs/2504.17577` External Links:
[115] M. Willsey, C. Nandi, Y. R. Wang, O. Flatt, Z. Tatlock, and P. Panchekha (2021) Egg: fast and extensible equality saturation. Proc. ACM Program. Lang. 5 (POPL). External Links:
[116] M. Wu, X. Cheng, S. Liu, C. Shi, J. Ji, M. K. Ao, P. Velliengiri, X. Miao, O. Padon, and Z. Jia (2025) Mirage: a Multi-Level superoptimizer for tensor programs. In 19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25), pp. 21–38.
[117] M. Wu, S. Vennam, S. Mell, A. Kadam, Z. Zhou, X. Cheng, O. Padon, and Z. Jia (2026) SentryWard: formal verification of warp-specialized GPU kernels. Note: `https://sentryward.io/blog/`Technical article; accessed November 13, 2026
[118] Y. Yang, P. Phothilimthana, Y. Wang, M. Willsey, S. Roy, and J. Pienaar (2021) Equality saturation for tensor graph superoptimization. In Proceedings of Machine Learning and Systems, A. Smola, A. Dimakis, and I. Stoica (Eds.), Vol. 3, pp. 255–268. External Links:
[119] Z. Ye, Y. Huang, H. Jin, B. Hou, J. Shao, Z. Yu, J. Chen, M. Cowan, S. Cao, S. Xing, H. Chen, V. Grover, T. Chen, and L. Ceze (2026) CAKE: compiler-agent co-design for frontier kernel evolution. Note: `https://arxiv.org/abs/2608.12629` External Links:
[120] T. Zadouri, M. Hoehnerbach, J. Shah, T. Liu, V. Thakkar, and T. Dao (2026) FlashAttention-4: algorithm and kernel pipelining co-design for asymmetric hardware scaling. Note: `https://arxiv.org/abs/2603.05451` External Links:
[121] Y. Zhai, S. Yang, K. Pan, R. Zhang, S. Liu, C. Liu, Z. Ye, J. Ji, J. Zhao, Y. Zhang, and Y. Zhang (2024) Enabling tensor language model to assist in generating high-performance tensor programs for deep learning. In Proceedings of the 18th USENIX Conference on Operating Systems Design and Implementation, OSDI’24, USA. External Links:
[122] Y. Zhang, P. Yu, J. Wang, M. (. Fan, J. Reed, A. Mirhoseini, and W. Su (2026) KernelBench-verified: do llm-generated kernels actually beat pytorch?. Note: `https://arxiv.org/abs/2607.16241` External Links:
[123] L. Zheng, C. Jia, M. Sun, Z. Wu, C. H. Yu, A. Haj-Ali, Y. Wang, J. Yang, D. Zhuo, K. Sen, J. E. Gonzalez, and I. Stoica (2020) Ansor: generating high-performance tensor programs for deep learning. In Proceedings of the 14th USENIX Conference on Operating Systems Design and Implementation, OSDI’20, USA.
[124] Z. Zhou, Y. Zhao, H. Zhu, W. Wang, Z. Bai, Y. Zhang, S. Wang, H. Lin, and P. Huang (2026) OpGuard: bitwise alignment for precise and general debugging of production LLM training. In 20th USENIX Symposium on Operating Systems Design and Implementation (OSDI 26), pp. 1385–1406.

## Appendix A Formal Model and Proofs

This appendix formalizes the event graph model and proves the graph-check, symbolic-evaluation, lifting, and end-to-end verification guarantees of Sections 3–5.

### A.1 Event Graph and Execution Semantics

Under a fixed launch configuration, a _statically unfolded_ kernel has memory accesses, resource operations, and synchronization independent of input and schedule-dependent values, with schedule-dependent values entering only through memory reads, as discussed in Section 3.5. Even a racy execution therefore unfolds to the same events, causal edges, and barrier operations; well-synchronization (Definition 4) then ensures every schedule induces the same barrier synchronization edges. Select instructions may still produce conditional arithmetic expressions without altering the event graph. We track memory locations $\mathit{Loc}$, with kernel inputs and outputs $\mathit{Loc}_{\mathrm{in}},\mathit{Loc}_{\mathrm{out}}\subseteq\mathit{Loc}$, each holding a value in $\mathit{Val}$.

###### Definition 1 .

An _event graph_ is a tuple $P=(E,{\rightsquigarrow},B,\mathcal{C})$ consisting of four components.

- •

A finite set of _events_ $E$. Each $e\in E$ has ordered read and distinct-write footprints $R(e),W(e)\subseteq\mathit{Loc}$, a transfer function $f_{e}:\mathit{Val}^{|R(e)|}\to\mathit{Val}^{|W(e)|}$, and a legality guard $g_{e}\subseteq\mathit{Val}^{|R(e)|}$.

- •

A DAG of _causal edges_ ${\rightsquigarrow}\subseteq E\times E$ recording orders guaranteed in every execution, such as program order, asynchronous issue–effect–completion, and hardware FIFO order.

- •

A finite set of _counting barriers_ $B$. Each $b\in B$ has a valid counter set $V_{b}\subseteq\mathbb{Z}^{d}\setminus\{\vec{0}\}$, an initial counter $n_{b}\in V_{b}$, update events $U_{b}\subseteq E$ with step vectors $\ell(u)\in\mathbb{Z}^{d}$, and wait events $Q_{b}\subseteq E$. Each wait $w\in Q_{b}$ has a target-generation map $t_{w}:\mathbb{N}\to\mathbb{N}\cup\{-1\}$ satisfying $t_{w}(p)\leq p$ and a paired wait-return $\mathit{ret}(w)\in E$ with $w\rightsquigarrow\mathit{ret}(w)$.

- •

A finite set of frontend-declared _custom checks_ $\mathcal{C}$, which are predicates over $(E,{<_{\mathrm{exec}}})$ instantiated by the Ordered, Before, Between, and Through checks of Section 4.3.

A wait that starts in generation $p$ waits for generation $t_{w}(p)$ to complete, where $-1$ means it does not wait. Barrier updates, waits, and fences carry empty location footprints $R(e)=W(e)=\emptyset$, and each event performs at most one update or wait on one barrier, so all $U_{b}$ and $Q_{b}$ are pairwise disjoint across $b\in B$.

A state of $P$ is either the error state $\mathit{err}$ or a tuple $\sigma=(D,\beta,\theta)$ consisting of executed events $D\subseteq E$, barrier states $\beta(b)=(p_{b},m_{b})\in\mathbb{N}\times V_{b}$ for each $b\in B$, and recorded wait targets $\theta:D\cap\bigcup_{b\in B}Q_{b}\to\mathbb{N}\cup\{-1\}$. At $\sigma=(D,\beta,\theta)$, an unexecuted event $e\in E\setminus D$ is _enabled_, written $\mathsf{en}(\sigma,e)$, if every $e^{\prime}\rightsquigarrow e$ lies in $D$ and, whenever $e=\mathit{ret}(w)$ for $w\in Q_{b}$, $p_{b}>\theta(w)$.

###### Definition 2 .

Starting from $\sigma_{0}=(\emptyset,\beta_{0},\emptyset)$ with $\beta_{0}(b)=(0,n_{b})$ for each $b\in B$, the _execution semantics_ of $P$ steps enabled events from $\sigma=(D,\beta,\theta)$ (with $\beta(b)=(p_{b},m_{b})$) by the transition relation $\sigma\xrightarrow{e}\sigma^{\prime}$ below, writing $m^{\prime}=m_{b}+\ell(u)$ for updates. An _execution_ of $P$ is a finite sequence $\sigma_{0}\xrightarrow{e_{1}}\cdots\xrightarrow{e_{k}}\sigma_{k}$.

| Rule   | Enabled event and guard                               | Next state $\sigma^{\prime}$                            |
| ------ | ----------------------------------------------------- | ------------------------------------------------------- |
| Event  | $e\notin\bigcup_{b\in B}(U_{b}\cup Q_{b})$            | $(D\cup\{e\},\beta,\theta)$                             |
| Wait   | $w\in Q_{b}$                                          | $(D\cup\{w\},\beta,\theta[w\mapsto t_{w}(p_{b})])$      |
| Update | $u\in U_{b}$, $m^{\prime}\in V_{b}$                   | $(D\cup\{u\},\beta[b\mapsto(p_{b},m^{\prime})],\theta)$ |
| Reset  | $u\in U_{b}$, $m^{\prime}=\vec{0}$                    | $(D\cup\{u\},\beta[b\mapsto(p_{b}+1,n_{b})],\theta)$    |
| Err    | $u\in U_{b}$, $m^{\prime}\notin V_{b}\cup\{\vec{0}\}$ | $\mathit{err}$                                          |

###### Definition 3 .

A _schedule_ $\tau$ of $P$ is the event sequence $e_{1},\dots,e_{k}$ of a maximal execution $\sigma_{0}\xrightarrow{e_{1}}\cdots\xrightarrow{e_{k}}\sigma_{k}$, with status $\mathit{err}$ if $\sigma_{k}=\mathit{err}$, $\mathit{deadlock}$ if $\sigma_{k}\neq\mathit{err}$ and $D_{k}\subsetneq E$, and Done otherwise. Its _generation map_ $\mathrm{Gen}(\tau)$ assigns each update $e_{i}\in U_{b}$ the generation $p_{b}$ in $\sigma_{i-1}$ and each wait $w\in Q_{b}$ the target $\theta(w)$ recorded when $w$ steps. We say $b$ _completes_ generation $k$ if an update of $U_{b}$ steps by Reset from a state with $p_{b}=k$.

Evaluating a schedule $\tau=(e_{1},\dots,e_{k})$ on input $x$ yields stores $\mu_{0},\dots,\mu_{k}:\mathit{Loc}\to\mathit{Val}$. The initial store $\mu_{0}$ holds $x$ on $\mathit{Loc}_{\mathrm{in}}$ and $\bot$ elsewhere, and each $\mu_{i}$ equals $\mu_{i-1}$ except on $W(e_{i})$, where it holds $f_{e_{i}}(\mu_{i-1}(R(e_{i})))$. A guard is violated at $e_{i}$ if its operands $\mu_{i-1}(R(e_{i}))$ lie outside $g_{e_{i}}$, and $\mathit{Out}(\tau,x)$ is $\mu_{k}$ restricted to $\mathit{Loc}_{\mathrm{out}}$ when $\tau$ reaches Done. Throughout this appendix, we write $p_{b}(\sigma)$ for barrier $b$’s generation in $\sigma\neq\mathit{err}$. Because all $U_{b}$ and $Q_{b}$ are disjoint and Update, Reset, and Err partition the values of $m_{b}+\ell(u)$, exactly one rule applies to any enabled event, so an execution’s event sequence determines its states. Moreover, since each step executes a fresh event from finite $E$, every execution extends to a maximal schedule.

### A.2 Execution Order and Schedules

We now formalize well-synchronization, execution order, race freedom, and the correspondence between schedules and linear extensions.

###### Definition 4 .

Event graph $P$ is _well-synchronized_ if every schedule of $P$ reaches Done and any two schedules $\tau$ and $\tau^{\prime}$ share the same generation map, $\mathrm{Gen}(\tau)=\mathrm{Gen}(\tau^{\prime})$. We write $\mathcal{G}$ for this common map and $U_{b}^{k}=\{u\in U_{b}\mid\mathcal{G}(u)=k\}$ for each $k\in\mathbb{N}$, taking $U_{b}^{-1}=\emptyset$.

###### Definition 5 .

For a well-synchronized $P$, the barrier synchronization edges are $B_{\mathrm{exec}}=\{(u,\mathit{ret}(w))\mid b\in B,w\in Q_{b},u\in U_{b}^{\mathcal{G}(w)}\}$, and the _execution order_ is the transitive closure ${<_{\mathrm{exec}}}=({\rightsquigarrow}\cup B_{\mathrm{exec}})^{+}$. Two distinct events $a,b\in E$ _conflict_ on $\ell\in\mathit{Loc}$ if $\ell\in(R(a)\cup W(a))\cap(R(b)\cup W(b))$ and $\ell\in W(a)\cup W(b)$. Graph $P$ is _race-free_ if every conflicting pair $a,b\in E$ satisfies $a<_{\mathrm{exec}}b$ or $b<_{\mathrm{exec}}a$, and _passes the graph checks_ if it is well-synchronized, race-free, and satisfies every custom check in $\mathcal{C}$ on $(E,{<_{\mathrm{exec}}})$.

**DRF-style weak-memory model.**  Rather than modeling racy weak-memory executions, Revolta takes a data-race-free (DRF) approach [2, 12, 58], checking race freedom and visibility on the execution order ${<_{\mathrm{exec}}}$ so accepted kernels reduce to schedules of $P$. Linking ${<_{\mathrm{exec}}}$ to a target’s weak memory model assumes only that its lowered causal edges ${\rightsquigarrow}$ and matched barrier edges $B_{\mathrm{exec}}$ compose transitively into target happens-before once target visibility rules hold. Unlike sequential consistency, ordering two events in ${<_{\mathrm{exec}}}$ alone does not guarantee target-specific memory visibility or hardware resource liveness. Each frontend therefore declares its target’s extra visibility and lifetime obligations as custom checks in $\mathcal{C}$. Appendices B–D state the lowering and transitivity assumptions that connect each target’s weak memory model to $P$. Under those assumptions, passing all three graph checks ensures that every modeled hardware execution follows a schedule of $P$ [2, 12, 58]. In every such schedule, each read observes the latest prior write and no target visibility or lifetime rule is violated. Finally, checking lifetimes on ${<_{\mathrm{exec}}}$ after well-synchronization is non-circular. Because every execution of a well-synchronized graph extends to a linear extension of ${<_{\mathrm{exec}}}$ by Proposition 1, every executed prefix is downward-closed under ${<_{\mathrm{exec}}}$, so no execution can step a use before its setup or after its teardown.

In a well-synchronized graph, a barrier has moved past generation $k$ precisely when generation $k$ completes and all of its updates have executed.

###### Lemma 1 .

_Let $P$ be well-synchronized. For any execution ending in $\sigma=(D,\beta,\theta)$ and any generation $k\in\mathbb{N}$, barrier $b$ has passed generation $k$, meaning $p\_{b}(\sigma)>k$, if and only if $b$ completes generation $k$ (equivalently, in some or every schedule) and $U\_{b}^{k}\subseteq D$._

###### Proof.

Extend the execution to a schedule $\tau^{\prime}$, which reaches Done with $\mathrm{Gen}(\tau^{\prime})=\mathcal{G}$. If $p_{b}(\sigma)>k$, then some step before $\sigma$ exited generation $k$ via Reset, so $b$ completes $k$ in $\tau^{\prime}$. Because $p_{b}$ never decreases, no event after $\sigma$ steps at generation $k$, giving $U_{b}^{k}\subseteq D$. Conversely, if $b$ completes $k$ in some schedule $\tau$, then $U_{b}^{k}$ is non-empty and its updates satisfy $n_{b}+\sum_{u\in U_{b}^{k}}\ell(u)=\vec{0}$. Since $\tau^{\prime}$ reaches Done with $\mathrm{Gen}(\tau^{\prime})=\mathcal{G}$, every update of $U_{b}^{k}$ executes at generation $k$ in $\tau^{\prime}$, so all earlier updates of $U_{b}^{k}$ step via Update and the last sums to $\vec{0}$ and steps via Reset to $k+1$. Thus $b$ completes $k$ in every schedule, and when $U_{b}^{k}\subseteq D$, this reset occurs before $\sigma$, giving $p_{b}(\sigma)>k$. ∎

A _linear extension_ of $(E,{<_{\mathrm{exec}}})$ is a sequence listing every event of $E$ once such that $a$ appears before $b$ whenever $a<_{\mathrm{exec}}b$. Because Lemma 1 fixes when each barrier advances, the schedules of $P$ are exactly the linear extensions of $(E,{<_{\mathrm{exec}}})$.

###### Proposition 1 .

_If $P$ is well-synchronized, then ${<*{\mathrm{exec}}}$ is a strict partial order on $E$, and an event sequence is a schedule of $P$ if and only if it is a linear extension of $(E,{<*{\mathrm{exec}}})$._

###### Proof.

_Schedules are linear extensions._ Any schedule $\tau$ reaches Done and lists every event of $E$ once. Causal edges $a\rightsquigarrow b$ hold in $\tau$ by enabling. For a barrier edge $(u,\mathit{ret}(w))\in B_{\mathrm{exec}}$ with $u\in U_{b}^{k}$ and $\mathcal{G}(w)=k$, enabling $\mathit{ret}(w)$ requires $p_{b}>k$, which by Lemma 1 forces all of $U_{b}^{k}$, and in particular $u$, to execute before $\mathit{ret}(w)$. By transitivity, $\tau$ is a linear extension of $(E,{<_{\mathrm{exec}}})$. Since extending the empty execution yields a schedule in which no event precedes itself, ${<_{\mathrm{exec}}}$ is irreflexive and hence a strict partial order.

_Linear extensions are schedules._ Let $e_{1},\dots,e_{n}$ be a linear extension of $(E,{<_{\mathrm{exec}}})$. We show by induction on $i$ that $e_{1},\dots,e_{i}$ is an execution ending in $\sigma_{i}=(D_{i},\beta_{i},\theta_{i})\neq\mathit{err}$ with $D_{i}=\{e_{1},\dots,e_{i}\}$. The base case $i=0$ is the empty execution. For $i\to i+1$, event $e_{i+1}$ lies outside $D_{i}$, and every $e^{\prime}\rightsquigarrow e_{i+1}$ lies in $D_{i}$ because $e^{\prime}<_{\mathrm{exec}}e_{i+1}$. If $e_{i+1}=\mathit{ret}(w)$ for $w\in Q_{b}$, then $w\rightsquigarrow\mathit{ret}(w)$ places $w\in D_{i}$, and extending the prefix to a schedule $\tau^{_}$ fixes $\theta\_{i}(w)=\mathcal{G}(w)=k$. If $k=-1$, then $p\_{b}(\sigma\_{i})\geq 0>k$ immediately. If $k\geq 0$, then $\mathit{ret}(w)$ steps in $\tau^{_}$ from $p_{b}>k$, so $b$ completes $k$ by Lemma 1. Every $u\in U_{b}^{k}$ satisfies $(u,\mathit{ret}(w))\in B_{\mathrm{exec}}$ and hence $u<_{\mathrm{exec}}e_{i+1}$, so $U_{b}^{k}\subseteq D_{i}$, giving $p_{b}(\sigma_{i})>k$ by Lemma 1. Thus $e_{i+1}$ is enabled. Its step cannot reach $\mathit{err}$ without creating a faulting schedule, and at $i=n$ we have $D_{n}=E$, so the execution is maximal. ∎

### A.3 Characterization of Well-Synchronization

Algorithm A.3 certifies well-synchronization from a single simulated schedule $\tau$. It builds the candidate execution order ${<_{\mathrm{exec}}^{\tau}}=({\rightsquigarrow}\cup B_{\mathrm{exec}}^{\tau})^{+}$ from $\mathrm{Gen}(\tau)$ and checks cross-generation order, wait stability, and prefix validity for each barrier.

Algorithm 1: Single-schedule well-synchronization check $\textsc{WellSync}(P)$.

**Inputs: Event graph $P=(E,\rightsquigarrow,B,\mathcal{C})$ with barriers $b=(n\_{b},V\_{b},U\_{b},Q\_{b})\in B$. 1: Simulate one schedule $\tau$ of $P$ 2: if $\tau$ does not reach Done then return $\mathsf{false}$ 3: ${<_{\mathrm{exec}}^{\tau}}\leftarrow({\rightsquigarrow}\cup B_{\mathrm{exec}}^{\tau})^{+}$ 4: for each barrier $b\in B$ with generation-$k$ updates $U\_{b}^{k}$ in $\tau$ do 5:  check $\forall k<k^{\prime},u\in U\_{b}^{k},u^{\prime}\in U\_{b}^{k^{\prime}},u<_{\mathrm{exec}}^{\tau}u^{\prime}$ 6:  check $\forall w\in Q_{b}$ and $p$ active at $w$ under $<_{\mathrm{exec}}^{\tau}$,    $t_{w}(p)=\mathrm{Gen}(\tau)(w)$ 7:  check $\forall k$ and incomplete $<_{\mathrm{exec}}^{\tau}$-downward-closed $\emptyset\subsetneq S\subseteq U_{b}^{k}$,    $n\_{b}+\sum\_{u\in S}\ell(u)\in V\_{b}$ 8: return $\mathsf{true}$ if all checks pass else $\mathsf{false}$**

###### Definition 6 .

Let $\tau$ reach Done with candidate order ${<_{\mathrm{exec}}^{\tau}}$ and generation-$k$ updates $U_{b}^{k}=\{u\in U_{b}\mid\mathrm{Gen}(\tau)(u)=k\}$.

- •

A generation $p$ that $b$ visits in $\tau$ is _active at $w\in Q\_{b}$_ under ${<_{\mathrm{exec}}^{\tau}}$ when it is both *reachable* and *open* at $w$. Reachable means no earlier update $u\in U_{b}^{k}$ with $k<p$ satisfies $w<_{\mathrm{exec}}^{\tau}u$, and open means that whenever $b$ completes $p$ in $\tau$, some $u\in U_{b}^{p}$ satisfies $u\not<_{\mathrm{exec}}^{\tau}w$.

- •

A _prefix_ of $U_{b}^{k}$ under ${<_{\mathrm{exec}}^{\tau}}$ is a non-empty subset $S\subseteq U_{b}^{k}$ closed under ${<_{\mathrm{exec}}^{\tau}}$-predecessors in $U_{b}^{k}$. It is _incomplete_ if $S\subsetneq U_{b}^{k}$ or $b$ does not complete generation $k$ in $\tau$.

An execution _agrees with_ $\tau$ if every update $u\in U_{b}$ in it steps at $p_{b}=\mathrm{Gen}(\tau)(u)$ and every wait $w\in Q_{b}$ records $\theta(w)=\mathrm{Gen}(\tau)(w)$. Whenever an agreeing execution ends in $\sigma=(D,\beta,\theta)$ with $\beta(b)=(p_{b},m_{b})$, generation $p_{b}$ starts at $n_{b}$ and steps exactly $D\cap U_{b}^{p_{b}}$ via Update, so $m_{b}=n_{b}+\sum_{u\in D\cap U_{b}^{p_{b}}}\ell(u)$. In any agreeing schedule reaching Done, $b$ completes generation $k$ via Reset on the last update of $U_{b}^{k}$ if and only if $n_{b}+\sum_{u\in U_{b}^{k}}\ell(u)=\vec{0}$.

###### Lemma 2 .

_If $\textsc{WellSync}(P)$ returns $\mathsf{true}$ with simulated schedule $\tau$, then $P$ is well-synchronized and every schedule agrees with $\tau$._

###### Proof.

We first prove by induction on execution length that every execution agrees with $\tau$ and ends in $\sigma=(D,\beta,\theta)\neq\mathit{err}$ preserving two properties. _Downward closure_ requires that no event steps before its ordered predecessors, so $D$ is downward-closed under ${<_{\mathrm{exec}}^{\tau}}$. *Generation completion* mirrors Lemma 1, requiring for every $k\in\mathbb{N}$ that $p_{b}(\sigma)>k$ holds if and only if $b$ completes generation $k$ in $\tau$ and $U_{b}^{k}\subseteq D$.

The base case $\sigma_{0}$ holds because $D=\emptyset$, $p_{b}=0$, and every completed generation has non-empty $U_{b}^{k}$. For the inductive step, let $e$ be enabled at $\sigma=(D,\beta,\theta)$. We first verify downward closure of $D\cup\{e\}$. Every $e^{\prime}\rightsquigarrow e$ lies in $D$ by enabling, and any $(u,e)\in B_{\mathrm{exec}}^{\tau}$ has $e=\mathit{ret}(w)$ with $u\in U_{b}^{\theta(w)}$ and $p_{b}(\sigma)>\theta(w)$, so $u\in D$ by generation completion. If $e\notin\bigcup_{b\in B}(U_{b}\cup Q_{b})$, rule Event leaves $\beta$ and $\theta$ unchanged, preserving agreement and generation completion. Otherwise, let $e\in U_{b}\cup Q_{b}$ with $\beta(b)=(p_{b},m_{b})$.

- •

_Wait $e=w\in Q\_{b}$._ Rule Wait preserves $\beta$, hence generation completion and non-faulting. For agreement, wait stability gives $t_{w}(p_{b})=\mathrm{Gen}(\tau)(w)$ once $p_{b}$ is active at $w$ under ${<_{\mathrm{exec}}^{\tau}}$. By generation completion, every $k<p_{b}$ completes in $\tau$, so $b$ visits $p_{b}$ in $\tau$ and $U_{b}^{k}\subseteq D$. Because $w\notin D$ and $D$ is downward-closed, no $u\in U_{b}^{k}$ satisfies $w<_{\mathrm{exec}}^{\tau}u$, so $p_{b}$ is reachable at $w$. Whenever $b$ completes $p_{b}$ in $\tau$, generation completion at $p_{b}\not>p_{b}$ yields $U_{b}^{p_{b}}\not\subseteq D$. Picking any $u\in U_{b}^{p_{b}}\setminus D$, downward closure of $D\cup\{w\}$ implies $u\not<_{\mathrm{exec}}^{\tau}w$, leaving $p_{b}$ open at $w$.

- •

_Update $e=u\in U\_{b}^{k}$._ Because $u\notin D$, generation completion gives $k\geq p_{b}$. If $k>p_{b}$, then $b$ completes $p_{b}$ in $\tau$ and cross-generation order places all of $U_{b}^{p_{b}}$ before $u$. Downward closure of $D\cup\{u\}$ would then force $U_{b}^{p_{b}}\subseteq D$, contradicting generation completion at $p_{b}$. Thus $k=p_{b}=\mathrm{Gen}(\tau)(u)$. By downward closure of $D\cup\{u\}$, $S=(D\cap U_{b}^{p_{b}})\cup\{u\}$ is a prefix of $U_{b}^{p_{b}}$ with new counter $m^{\prime}=n_{b}+\sum_{u^{\prime}\in S}\ell(u^{\prime})$. If $S$ is incomplete, prefix validity gives $m^{\prime}\in V_{b}$, so $u$ steps via Update and preserves generation completion because $S$ remains incomplete at $p_{b}$. Otherwise $S=U_{b}^{p_{b}}$ and $b$ completes $p_{b}$ in $\tau$, so $m^{\prime}=\vec{0}$ and $u$ steps via Reset to $p_{b}+1$. This preserves generation completion at $p_{b}$ since $U_{b}^{p_{b}}\subseteq D\cup\{u\}$, and leaves every $j>p_{b}$ unchanged since $u\notin U_{b}^{j}$.

Finally, no incomplete execution can deadlock. For any execution ending in $\sigma=(D,\beta,\theta)$ with $D\subsetneq E$, let $e$ be the first event of $\tau$ outside $D$. Every causal predecessor of $e$ precedes $e$ in $\tau$ and lies in $D$. If $e=\mathit{ret}(w)$ for $w\in Q_{b}$, then $w\rightsquigarrow e$ places $w\in D$ with $\theta(w)=\mathrm{Gen}(\tau)(w)=k$; if $k=-1$ then $p_{b}(\sigma)\geq 0>k$ immediately, and if $k\geq 0$ then in $\tau$ generation $k$ completes and all of $U_{b}^{k}$ steps before $e$, so $U_{b}^{k}\subseteq D$ and generation completion gives $p_{b}(\sigma)>k=\theta(w)$. Thus $e$ is enabled, so every schedule reaches Done and agrees with $\tau$. ∎

See 1

###### Proof.

Lemma 2 proves the reverse direction. For the forward direction, suppose $P$ is well-synchronized, so $\tau$ reaches Done, every schedule agrees with $\tau$, and ${<_{\mathrm{exec}}^{\tau}}={<_{\mathrm{exec}}}$. We verify all three properties checked by Algorithm A.3 using Lemma 1 and Proposition 1.

- •

_Cross-generation order._ Take $k<k^{\prime}$, $u\in U_{b}^{k}$, and $u^{\prime}\in U_{b}^{k^{\prime}}$. If $u\not<_{\mathrm{exec}}u^{\prime}$, the strict partial order $(E,{<_{\mathrm{exec}}})$ has a linear extension placing $u^{\prime}$ before $u$, which is a schedule by Proposition 1 and contradicts that $p_{b}$ never decreases. Thus $u<_{\mathrm{exec}}u^{\prime}$.

- •

_Wait stability._ Let $p$ be active at $w\in Q_{b}$, and let $D$ be the ${<_{\mathrm{exec}}}$-downward closure of $\{e\mid e<_{\mathrm{exec}}w\}\cup\bigcup_{k<p}U_{b}^{k}$. Because $p$ is reachable at $w$, no update in $\bigcup_{k<p}U_{b}^{k}$ follows $w$, so $w\notin D$ and Proposition 1 yields a schedule executing $D$ followed immediately by $w$. Every $k<p$ completes in $\tau$ with $U_{b}^{k}\subseteq D$. By cross-generation order, any $u\in D\cap U_{b}^{p}$ satisfies $u<_{\mathrm{exec}}w$, and because $p$ is open at $w$, we have $U_{b}^{p}\not\subseteq D$ whenever $b$ completes $p$. Lemma 1 therefore places $b$ in generation $p$ when $w$ steps, giving $t_{w}(p)=\mathrm{Gen}(\tau)(w)$ by agreement.

- •

_Prefix validity._ Let $S$ be an incomplete prefix of $U_{b}^{k}$, and let $D$ be the ${<_{\mathrm{exec}}}$-downward closure of $S$. Then $D\cap U_{b}^{k}=S$, and every $j<k$ completes in $\tau$ with $U_{b}^{j}\subseteq D$ by cross-generation order. Executing $D$ first via Proposition 1 places $b$ in generation $k$ by Lemma 1, because $S$ is incomplete, with valid counter $n_{b}+\sum_{u\in S}\ell(u)\in V_{b}$.

∎

### A.4 Efficient Barrier Counter Checking

Theorem 1 proves Algorithm A.3 correct. Cross-generation order and wait stability reduce to graph reachability, whereas prefix validity must test all incomplete prefixes without enumerating them. For a scalar countdown barrier with $V_{b}=\{1,\dots,n_{b}\}$ and step $-1$, every incomplete prefix has fewer than $n_{b}$ updates and stays positive automatically.

For a split arrival-and-transaction barrier (§4.3), each generation starts at $n_{b}=(r_{0},0)$ with $r_{0}\geq 1$, update steps $\ell(u)=(\Delta r(u),\Delta t(u))$, and valid non-reset states $V_{b}=\{(r,t)\in\mathbb{Z}^{2}\mid r>0\text{ or }(r=0\text{ and }t>0)\}$. Let $\textsc{MaxClosure}(X,\omega)$ denote the maximum of $\sum_{u\in S}\omega(u)$ over all ${<_{\mathrm{exec}}^{\tau}}$-downward-closed subsets $S\subseteq X$, including $\emptyset$, computed by one minimum $s$–$t$ cut [41]. Algorithm A.4 encodes $V_{b}$ with a single scalar weight and excludes the full set $U_{b}^{k}$ in completed generations by omitting each maximal update in turn.

Algorithm 2: Minimum-cut check of the incomplete prefixes of $U_{b}^{k}$.

**Inputs: Generation-$k$ updates $U\_{b}^{k}$ of barrier $b$ in $\tau$, with $n\_{b}=(r\_{0},0)$. 1: $\lambda\leftarrow 1+\max\left(\sum\_{\Delta t(u)>0}\Delta t(u),\sum\_{\Delta t(u)<0}|\Delta t(u)|\right)$ 2: $w(u)\leftarrow\lambda\Delta r(u)+\Delta t(u)$ for each $u\in U\_{b}^{k}$ 3: $\mathcal{X}\leftarrow\{U\_{b}^{k}\setminus\{z\}\mid z\text{ maximal in }U\_{b}^{k}\}$ if $b$ completes    generation $k$ in $\tau$ else $\{U\_{b}^{k}\}$ 4: for each $X\in\mathcal{X}$ do 5:  if $\lambda r\_{0}-\textsc{MaxClosure}(X,-w)<1$ then return $\mathsf{false}$ 6: return $\mathsf{true}$**

###### Lemma 3 .

_Algorithm A.4 returns $\mathsf{true}$ if and only if $n\_{b}+\sum\_{u\in S}\ell(u)\in V\_{b}$ for every incomplete prefix $S$ of $U\_{b}^{k}$ under ${<*{\mathrm{exec}}^{\tau}}$, using at most $\max(1,|U*{b}^{k}|)$ minimum cuts._

###### Proof.

For any subset $S\subseteq U_{b}^{k}$, write $(r(S),t(S))=(r_{0},0)+\sum_{u\in S}(\Delta r(u),\Delta t(u))$. By choice of $\lambda$, every subset satisfies $|t(S)|\leq\lambda-1$. Consequently, if $r(S)\geq 1$ then $\lambda r(S)+t(S)\geq 1$, if $r(S)=0$ then $\lambda r(S)+t(S)=t(S)$, and if $r(S)\leq-1$ then $\lambda r(S)+t(S)\leq-1$. Thus $(r(S),t(S))\in V_{b}$ holds if and only if $\lambda r(S)+t(S)=\lambda r_{0}+\sum_{u\in S}w(u)\geq 1$. When $b$ completes generation $k$, omitting a maximal update preserves downward closure and every proper prefix omits some maximal update. Hence the downward-closed subsets across $X\in\mathcal{X}$ are precisely $\emptyset$, whose value is $\lambda r_{0}\geq 1$, together with every incomplete prefix. ∎

### A.5 Race Freedom and Symbolic Evaluation

For a well-synchronized $P$, Proposition 1 characterizes race freedom directly.

See 2

###### Proof.

If ${<_{\mathrm{exec}}}$ orders every pair of conflicting events, then Proposition 1 ensures that every schedule executes each pair in that same order, so $P$ has no race. Conversely, suppose conflicting events $a,b\in E$ satisfy neither $a<_{\mathrm{exec}}b$ nor $b<_{\mathrm{exec}}a$. Let $D$ be the set of all ${<_{\mathrm{exec}}}$-predecessors of $a$ or $b$. Neither $a$ nor $b$ belongs to $D$ because they are unordered, and $D$ is downward-closed by transitivity. Listing $D$ in ${<_{\mathrm{exec}}}$-order, then $a,b$, and then the remaining events in ${<_{\mathrm{exec}}}$-order yields a linear extension of $(E,{<_{\mathrm{exec}}})$. Swapping the adjacent $a$ and $b$ still respects ${<_{\mathrm{exec}}}$ and yields a second linear extension. By Proposition 1, both sequences are schedules of $P$ executing $a$ and $b$ in opposite orders, so $P$ has a race. ∎

Once ${<_{\mathrm{exec}}}$ orders every conflicting pair, symbolic evaluation extracts the kernel’s computation along one simulated schedule. Fix a distinct symbolic variable for each input location in $\mathit{Loc}_{\mathrm{in}}$, typed expressions for each event’s transfer function $f_{e}$, and a Boolean expression for each guard $g_{e}$, where expression substitution evaluates compositionally so $p(q)(x)=p(q(x))$. Given schedule $\tau=(e_{1},\dots,e_{k})$, $\textsc{SymbolicEval}(P,\tau)$ builds symbolic stores $\hat{\mu}_{0},\dots,\hat{\mu}_{k}$ starting from the input variables on $\mathit{Loc}_{\mathrm{in}}$ and $\bot$ elsewhere, setting $\hat{\mu}_{i}=\hat{\mu}_{i-1}[W(e_{i})\mapsto f_{e_{i}}(\hat{\mu}_{i-1}(R(e_{i})))]$ and returning $(\Phi_{\mathrm{low}}^{\tau},g_{P}^{\tau})$ with $\Phi_{\mathrm{low}}^{\tau}=\hat{\mu}_{k}(\mathit{Loc}_{\mathrm{out}})$ and $g_{P}^{\tau}=\bigwedge_{i=1}^{k}g_{e_{i}}(\hat{\mu}_{i-1}(R(e_{i})))$.

###### Definition 7 .

For a well-synchronized, race-free $P$, let $\tau$ be the schedule simulated by Algorithm A.3. The _low-level output expression_ $\Phi_{\mathrm{low}}$ and _kernel legality guard_ $g_{P}$ are $(\Phi_{\mathrm{low}},g_{P})=\textsc{SymbolicEval}(P,\tau)$.

See 3

###### Proof.

Let $\tau$ be the simulated schedule and $\tau^{\prime}$ any schedule of $P$. For any event $e$ and location $\ell\in R(e)$, let $A=\{d\in E\mid\ell\in W(d)\text{ and }d<_{\mathrm{exec}}e\}$. Every writer $d\neq e$ of $\ell$ outside $A$ conflicts with $e$ and is ordered after $e$ by race freedom. By Proposition 1, the events of $A$ are therefore the exact writers of $\ell$ executing before $e$ in both $\tau$ and $\tau^{\prime}$. Because the writers in $A$ conflict pairwise, ${<_{\mathrm{exec}}}$ orders them totally. Thus $e$ reads either the initial value of $\ell$ when $A=\emptyset$, or the value written by the unique last event $d^{*}\in A$ in both schedules.

By induction along $\tau$, if $e$ reads from $d^{_}$, then $d^{_}$ precedes $e$ in $\tau$ and writes identical symbolic expressions in $\tau$ and $\tau^{\prime}$ by the induction hypothesis. Thus $e$ receives identical operand expressions and produces identical result and guard expressions in both schedules. Applying the same total order to the writers of $\mathit{Loc}_{\mathrm{out}}$ gives $\Phi_{\mathrm{low}}^{\tau^{\prime}}=\Phi_{\mathrm{low}}^{\tau}=\Phi_{\mathrm{low}}$ and the same set of per-event guard conjuncts in $\tau^{\prime}$ and $\tau$.

Finally, let $\mu_{0},\dots,\mu_{k}$ and $\hat{\mu}_{0},\dots,\hat{\mu}_{k}$ be the concrete and symbolic stores along $\tau^{\prime}$ on input $x$. By induction on step $i$ using compositional substitution, $\hat{\mu}_{i}(\ell)(x)=\mu_{i}(\ell)$ for all $\ell\in\mathit{Loc}$. The base case $i=0$ matches on $\mathit{Loc}_{\mathrm{in}}$ and $\bot$, and step $i$ preserves equality on $W(e_{i})$ because $f_{e_{i}}(\hat{\mu}_{i-1}(R(e_{i}))(x))=f_{e_{i}}(\mu_{i-1}(R(e_{i})))$. At $i=k$, we obtain $\mathit{Out}(\tau^{\prime},x)=\mu_{k}(\mathit{Loc}_{\mathrm{out}})=\Phi_{\mathrm{low}}^{\tau^{\prime}}(x)=\Phi_{\mathrm{low}}(x)$, and $\tau^{\prime}$ violates no guard on $x$ if and only if every event’s guard conjunct holds on $x$, which is equivalent to $g_{P}(x)$. ∎

### A.6 Progressive Lifting and Verification Verdict

Theorem 3 yields an exact low-level expression $\Phi_{\mathrm{low}}$, which progressive lifting (§5) rewrites into a higher-level expression $\Phi$ while tracking accumulated approximation error $\Delta$ and domain conditions $g_{\mathrm{lift}}$.

###### Definition 8 .

Typed expression $p$ _lifts to_ $q$ within error $\delta\geq 0$ under condition $g$, written $p\uparrow_{\delta}q$, if for every $o$ satisfying $g(o)$, $p(o)$ and $q(o)$ are finite reals with $\|p(o)-q(o)\|_{\infty}\leq\delta$. A rule set $\mathcal{R}$ of rules $(p\uparrow_{\delta}q,g)$ is _valid_ if $p\uparrow_{\delta}q$ holds under $g$ for every rule in $\mathcal{R}$.

Algorithm 3: Progressive lifting $\textsc{Lift}(\Phi_{\mathrm{low}},\mathcal{R})$.

**Inputs: Low-level expression $\Phi\_{\mathrm{low}}$ and rule set $\mathcal{R}$ of rules $(p\uparrow\_{\delta}q,g)$. 1: $\Phi\leftarrow\Phi\_{\mathrm{low}}$; $\Delta\leftarrow 0$; $g\_{\mathrm{lift}}\leftarrow g\_{0}$ 2: for each rewrite step replacing $p(y)$ with same-typed $q(y)$ in $\Phi$ via $(p\uparrow\_{\delta}q,g)\in\mathcal{R}$   with certified output bound $\delta\_{\Phi}\geq 0$ under guard $g\_{\Phi}$ do 3:  $g\_{\mathrm{lift}}\leftarrow g\_{\mathrm{lift}}\land g\_{\Phi}$; $\Delta\leftarrow\Delta+\delta\_{\Phi}$; $\Phi\leftarrow\Phi[p(y)\mapsto q(y)]$ 4: return $(\Phi,\Delta,g\_{\mathrm{lift}})$**

Here $g_{0}(x)$ asserts that $\Phi_{\mathrm{low}}(x)$ is a finite real. A pair $(\delta_{\Phi},g_{\Phi})$ is certified for step $\Phi_{j-1}\mapsto\Phi_{j}$ if, whenever $\mathcal{R}$ is valid and $g_{\Phi}(x)$ holds, $\Phi_{j-1}(x)$ and $\Phi_{j}(x)$ are finite reals with $\|\Phi_{j-1}(x)-\Phi_{j}(x)\|_{\infty}\leq\delta_{\Phi}$. In particular, $g_{\Phi}(x)$ entails $g(y(x))$ whenever $p(y)$ is evaluated, with $\delta_{\Phi}=0$ for exact rules and $\delta_{\Phi}=L\delta$ in an $L$-Lipschitz context [46, 47, 23].

###### Lemma 4 .

_If $\mathcal{R}$ is valid and $\textsc{Lift}(\Phi\_{\mathrm{low}},\mathcal{R})$ returns $(\Phi,\Delta,g\_{\mathrm{lift}})$, then $\Phi\_{\mathrm{low}}\uparrow\_{\Delta}\Phi$ holds under $g\_{\mathrm{lift}}$._

###### Proof.

Let $\Phi_{0}=\Phi_{\mathrm{low}},\Phi_{1},\dots,\Phi_{m}=\Phi$ be the expressions across the $m\geq 0$ applied rewrites with certified bounds $\delta_{1},\dots,\delta_{m}\geq 0$ and guards $g_{\Phi,1},\dots,g_{\Phi,m}$. When $m=0$, we have $\Phi=\Phi_{\mathrm{low}}$, $\Delta=0$, and $g_{\mathrm{lift}}=g_{0}$, so $\Phi_{\mathrm{low}}(x)=\Phi(x)$ is a finite real with zero difference whenever $g_{\mathrm{lift}}(x)$ holds. For $m\geq 1$, on any input $x$ satisfying $g_{\mathrm{lift}}(x)$, every step guard $g_{\Phi,j}(x)$ holds, so $\Phi_{j-1}(x)$ and $\Phi_{j}(x)$ are finite reals with $\|\Phi_{j-1}(x)-\Phi_{j}(x)\|_{\infty}\leq\delta_{j}$ for each $j$. Summing over $j=1,\dots,m$ by the triangle inequality gives $\|\Phi_{\mathrm{low}}(x)-\Phi(x)\|_{\infty}\leq\sum_{j=1}^{m}\delta_{j}=\Delta$. ∎

Table 6 lists exact rules ($\delta=0$) from the type-aware lifting phase (§5); each applies only because the operand’s type is known.

| Low-level expression                       | Operand type                                      | Lifted expression                                         | Fig. |
| ------------------------------------------ | ------------------------------------------------- | --------------------------------------------------------- | ---- |
| $\mathsf{and}(x,\mathtt{0x7fffffff})$      | $x:\mathsf{fp}_{\mathrm{FP32}}$                   | $\mathsf{abs}(x)$                                         |      |
| $\mathsf{xor}(x,\mathtt{0x80000000})$      | $x:\mathsf{fp}_{\mathrm{FP32}}$                   | $\mathsf{neg}(x)$                                         |      |
| $\mathsf{and}(p,\mathtt{0x7fff7fff})$      | $p:\mathsf{vec}_{2}(\mathsf{fp}_{\mathrm{FP16}})$ | $\mathsf{merge}(\mathsf{abs}(h_{0}),\mathsf{abs}(h_{1}))$ | 5(c) |
| $\mathsf{extract}_{0}(\mathsf{shr}(p,16))$ | $p:\mathsf{vec}_{2}(\mathsf{fp}_{\mathrm{FP16}})$ | $h_{1}$                                                   | 5(a) |
| $\mathsf{and}(\mathsf{ashr}(p,s),1)$       | $p:\mathsf{int}_{32}$                             | $\mathsf{extract}_{s}(p)$                                 | 5(b) |

Table 6: Example type-aware rewrites; $p=\mathsf{merge}(h_{0},h_{1})$ in rows 3-4.

A verification query $(\Psi,\varepsilon)$ fixes a non-empty set of valid inputs, a real-valued specification $\Psi$, and a tolerance $\varepsilon(x)\geq 0$.

###### Definition 9 .

Event graph $P$ _satisfies_ $(\Psi,\varepsilon)$ if $P$ passes the graph checks and, on every valid input $x$, every schedule $\tau$ of $P$ violates no guard and satisfies $\|\mathit{Out}(\tau,x)-\Psi(x)\|_{\infty}\leq\varepsilon(x)$.

Algorithm A.6 gives the end-to-end pipeline $\textsc{Verify}(P,\Psi,\varepsilon,\mathcal{R})$ (§3.4), where Prove checks the lifted expression $\Phi$ with accumulated error $\Delta$, while Refute checks exact counterexamples on $\Phi_{\mathrm{low}}$ and $g_{P}$ so unproved lifting conditions return unknown rather than false rejections.

Algorithm 4: End-to-end verification pipeline $\textsc{Verify}(P,\Psi,\varepsilon,\mathcal{R})$.

**Inputs: Event graph $P$, query $(\Psi,\varepsilon)$ over valid inputs, rule set $\mathcal{R}$, and sound backends Prove and Refute. 1: if not $P$ passes the graph checks (with simulated schedule $\tau$) then return reject 2: $(\Phi\_{\mathrm{low}},g\_{P})\leftarrow\textsc{SymbolicEval}(P,\tau)$ 3: if a constant guard in $g\_{P}$ is false then return reject 4: $(\Phi,\Delta,g\_{\mathrm{lift}})\leftarrow\textsc{Lift}(\Phi\_{\mathrm{low}},\mathcal{R})$ 5: if $\textsc{Prove}(\forall\text{ valid }x,g\_{P}(x)\land g\_{\mathrm{lift}}(x)\land\|\Phi(x)-\Psi(x)\|_{\infty}+\Delta\leq\varepsilon(x))$   then return accept 6: if $\textsc{Refute}(\exists\text{ valid }x,\neg g_{P}(x)\lor\|\Phi\_{\mathrm{low}}(x)-\Psi(x)\|\_{\infty}>\varepsilon(x))$   then return reject 7: return unknown**

###### Theorem 4 (Verification).

_Let $(\Psi,\varepsilon)$ be a query, $\mathcal{R}$ a valid rule set, and Prove and Refute sound. If $\textsc{Verify}(P,\Psi,\varepsilon,\mathcal{R})$ returns accept, then $P$ satisfies $(\Psi,\varepsilon)$. Conversely, when $P$ passes the graph checks, returning reject implies that $P$ does not satisfy $(\Psi,\varepsilon)$._

###### Proof.

Suppose Verify returns accept. Then $P$ passes the graph checks, and soundness of Prove gives $g_{P}(x)$, $g_{\mathrm{lift}}(x)$, and $\|\Phi(x)-\Psi(x)\|_{\infty}+\Delta\leq\varepsilon(x)$ for every valid $x$. For any schedule $\tau$ of $P$, Theorem 3 ensures $\tau$ violates no guard and has $\mathit{Out}(\tau,x)=\Phi_{\mathrm{low}}(x)$, while Lemma 4 gives $\|\Phi_{\mathrm{low}}(x)-\Phi(x)\|_{\infty}\leq\Delta$; by the triangle inequality, $\|\mathit{Out}(\tau,x)-\Psi(x)\|_{\infty}\leq\Delta+(\varepsilon(x)-\Delta)=\varepsilon(x)$.

Conversely, suppose $P$ passes the graph checks and Verify returns reject. Either a false constant guard in $g_{P}$ or soundness of Refute yields a valid input $x$ with $\neg g_{P}(x)$ or $\|\Phi_{\mathrm{low}}(x)-\Psi(x)\|_{\infty}>\varepsilon(x)$. By Theorem 3, on input $x$ the simulated schedule $\tau$ either violates a guard or has $\|\mathit{Out}(\tau,x)-\Psi(x)\|_{\infty}>\varepsilon(x)$, so $P$ does not satisfy $(\Psi,\varepsilon)$. ∎

## Appendix B PTX Modeling and Lowering

| In $P$                   | PTX instructions                           | Representation                                                                   | Key lowering rule                                              |
| ------------------------ | ------------------------------------------ | -------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| $(E,{\rightsquigarrow})$ | `ld, st`                                   | single access                                                                    | Global and shared accesses use the generic proxy               |
|                          | `cp.async, cp.async.bulk, TMA, CLC`        | $\mathit{issue}\rightsquigarrow\mathit{effect}\rightsquigarrow\mathit{complete}$ | Issuing thread continues from $\mathit{issue}$ without waiting |
|                          | `tcgen05.{ld,st}`                          | $\mathit{issue}\rightsquigarrow\mathit{effect}\rightsquigarrow\mathit{complete}$ | Same-warp `ld`/`st` pairs pipeline in issue order              |
|                          | `mbarrier.{test,try}_wait.parity`          | $\mathit{wait}\rightsquigarrow\mathit{wait\text{-}return}$                       | Waits until the barrier parity bit flips                       |
| $B$                      | `bar.{sync,arrive}, bar.warp.sync, wgmma`  | release barrier                                                                  | Orders memory accesses across participating threads            |
|                          | `mbarrier.arrive`                          | two-counter barrier                                                              | Release arrival decrements the arrival count $r$               |
|                          | `cp.async.mbarrier.arrive, tcgen05.commit` | async-tracked                                                                    | Releases only tracked operations of the issuer                 |
|                          | `cp.async.{,bulk.}wait_group{.read}`       | wait group                                                                       | With `.read`, waits only on TMA store reads                    |
|                          | `mbarrier.{expect_tx,complete_tx}`         | relaxed update                                                                   | Updates byte count $t$ without releasing prior accesses        |
|                          | `barrier.cluster.arrive.relaxed`           | relaxed update                                                                   | Prior thread fence releases earlier memory accesses            |
|                          | `shfl.sync, elect.sync, ldmatrix`          | execution-only                                                                   | Synchronizes lane execution without ordering memory            |
| $\mathcal{C}$            | generic/async write $\to$ read             | Through                                                                          | Requires `fence.proxy.async` unless completion implies it      |
|                          | generic write $\to$ tensor-map read        | Through                                                                          | Requires `tensormap::generic.release` then `.acquire`          |
|                          | `tcgen05.{alloc,dealloc}, permit release`  | Between, Ordered, Before                                                         | Accesses stay in live extent and CTA allocs stay ordered       |
|                          | `mbarrier.{init,inval}`                    | Between                                                                          | Uses fall between `init` and `inval` without double init/inval |

Table 7: Instantiation of the shared event graph $P=(E,{\rightsquigarrow},B,\mathcal{C})$ for NVIDIA PTX. Arrows in $(E,{\rightsquigarrow})$ denote causal edges. Bulk, TMA load, and CLC completions already imply a proxy fence and need no extra `fence.proxy.async`.

This appendix instantiates the shared event graph $P=(E,{\rightsquigarrow},B,\mathcal{C})$ of Appendix A for NVIDIA PTX, including Blackwell SM100. The frontend emulates PTX ISA version 9.4. To transfer Appendix A’s guarantees to PTX hardware, we state the weak-memory premise that links PTX causality to $P$, explain the lowering summarized in Table 7, and record our remaining modeling boundaries.

**DRF weak-memory premise.**  Unlike strong-memory verifiers that omit fences and proxy visibility [117], Revolta follows the DRF approach [2, 58] rather than modeling racy PTX executions, encoding PTX fences and proxy visibility in ${<_{\mathrm{exec}}}$ and $\mathcal{C}$ so accepted kernels reduce to schedules of $P$. Specifically, the frontend tracks the `generic`, `async`, and `tensormap` memory proxies alongside release, async-tracked, relaxed, and execution-only synchronization [69]. Within a CTA or single-CTA cluster, we assume that PTX strong synchronization and proxy-fenced causal paths compose transitively into PTX causality order [69, 58]. Under this assumption, passing well-synchronization, conflict ordering on ${<_{\mathrm{exec}}}$, and the PTX rules in $\mathcal{C}$ ensures that every modeled PTX execution follows a schedule of $P$.

**Instantiating $(E,{\rightsquigarrow},B,\mathcal{C})$.**  Table 7 maps each PTX instruction family onto the components of $P$ using three design principles.

- •

_Events and causal order $(E,{\rightsquigarrow})$._ Register computations build typed expressions without emitting events, and local, parameter, and constant memory remain thread-private. Synchronous global and shared accesses emit single events along each thread’s program order. In contrast, asynchronous operations split into $\mathit{issue}\rightsquigarrow\mathit{effect}\rightsquigarrow\mathit{complete}$. Because the issuing thread continues directly from $\mathit{issue}$, the engine’s memory effect stays unordered with later thread instructions until explicit synchronization orders it. Similarly, a barrier polling loop collapses failed probes into one $\mathit{wait}\rightsquigarrow\mathit{wait\text{-}return}$ pair, separating wait entry from barrier release.

- •

_Counting barriers $B$._ PTX synchronization primitives lower to counting barriers in $B$, but they differ in which prior operations they release [69]. Release arrivals order all prior accesses of the arriving thread before the matching wait-return. Async-tracked arrivals order only the asynchronous operations they explicitly track, leaving unrelated earlier thread accesses unordered. Relaxed updates advance barrier counters without releasing prior memory accesses, so `barrier.cluster.arrive.relaxed` relies on a prior thread fence to release earlier writes. Execution-only warp primitives likewise synchronize lane execution without establishing memory order.

- •

_Custom checks $\mathcal{C}$._ PTX obligations beyond execution order ${<_{\mathrm{exec}}}$ instantiate the Through, Ordered, Before, and Between check objects of Section 4.3, extending Table 1. Through checks require an intervening fence along ${<_{\mathrm{exec}}}$ between ordered accesses. This mechanism enforces write-to-read proxy visibility between generic and async accesses in both directions as well as two-step tensor-map release–acquire fences. Between, Ordered, and Before checks bound resource lifetimes and allocation protocols. They keep every `mbarrier` and tensor-memory use inside its live allocation window, order overlapping reallocations, totally order CTA allocations, and keep allocations ahead of permit release. For tensor memory, implicit `tcgen05.ld` and `tcgen05.st` pipelining orders accesses within a warp, but it does not prove completion before deallocation. The Between lifetime check therefore still requires explicit completion before freeing tensor memory.

**Modeling boundary and assumptions.**  Static unfolding fixes the event graph under a fixed launch configuration, and atomics and nondeterministic instructions remain out of scope, as discussed in Section 3.5. Transferring verification results to hardware further assumes faithful PTX-to-native compilation and idealized real arithmetic. Our proxy-fence rules check write-to-read visibility across proxies on a single CTA, leaving cross-proxy write-after-read and write-after-write fences and finer fence scopes outside the checked fragment; those checks are therefore best-effort beyond write-to-read visibility. Tensor-core operation ordering for `tcgen05.mma`, `tcgen05.cp`, and `tcgen05` fences is also out of scope. The frontend skips their memory accesses, so full graph verification returns unknown at best. That said, Revolta still checks every other graph rule and functional equivalence on those kernels; Table 3 rejects any kernel that fails a checked rule and only counts it as accepted when all checked rules and functional equivalence pass. Two additional PTX ISA preconditions govern register reconfiguration and storage validity [69]. Successive `setmaxnreg` instructions require explicit warpgroup synchronization, and barrier or descriptor storage must remain valid through all outstanding asynchronous uses. Finally, our Cluster Launch Control model assumes that cancellation requests do not steal work. Under that assumption, executing `clusterlaunchcontrol.query_cancel.get_first_ctaid` violates its success precondition [69]. This check catches kernels that decode cancellation responses unconditionally, while leaving successful work-stealing schedules outside our verification claim.

## Appendix C AMD Modeling Instructions

**Model scope.**  The AMD frontend interprets the supported assembly for the selected target. Our evaluation uses CDNA4 `gfx950`. Workgroup dimensions and the event structure are fixed by static unfolding (§A.1). The model retains physical register assignments, so compiler-generated register reuse remains visible to verification.

**Instruction effects and active lanes.**  Each supported instruction supplies register and memory reads, writes, and legality conditions. Scalar state is shared within a wavefront; vector state is lane-specific. Vector accesses follow the instruction’s `EXEC`-mask semantics, while scalar operations retain their scalar behavior [1]. Lane activity affecting memory or synchronization must satisfy the same input-independent graph requirement. Operand widths, bitcasts, and buffer-descriptor bounds remain part of the instruction semantics.

**Completion and barriers.**  Revolta models global memory loads and stores as asynchronous primitives: the instruction only issues the access, the wavefront continues while it is in flight, and its completion is a separate event. The relevant `vmcnt`/`lgkmcnt` counters determine what `s_waitcnt` guarantees; different instruction classes may complete out of order. A wait establishes completion for its wavefront, whereas `s_barrier` coordinates participating wavefronts in a workgroup. LDS writes that other wavefronts read must complete before the barrier; `lgkmcnt(0)` provides this completion condition [1]. Revolta does not handle `lgkmcnt` thresholds larger than 0 for this case, and we have not encountered one in any kernel we tested.

**Register hazards and guarantees.**  Instruction-specific hazards require the documented delays, supplied by independent instructions or `s_nop` [1]. These requirements are distinct from the functional effects of register overwrites. Unsupported instructions leave verification unresolved. Floating-point rounding and exceptional values remain subject to §3.5; the model is not a cycle-accurate performance simulation.

## Appendix D Trainium Modeling Assumptions

**Model scope.**  Revolta models NKI.ISA from Neuron SDK 2.33, the lowest-level documented interface, rather than the native instruction stream. A Trainium finding is therefore a counterexample in the model, and we report it separately from defects reproduced on hardware. NKI Python source code does not contain explicit synchronization. Instead, the Neuron compiler inserts it as semaphore waits [101], based on data dependencies that neither that work nor the documentation defines in all cases. Revolta therefore makes assumptions about what the compiler orders.

**Ordering assumptions.**  Revolta assumes that the Neuron compiler orders reads after the writes they depend on, and orders writes after earlier reads of memory (RAW and WAR hazards). Revolta assumes no such ordering across iterations of `affine_range`, which the documentation declares independent. Accumulations by `nc_matmul` and additions by `tensor_tensor` commute across iterations, each applied atomically in some order. For tiles that a kernel places itself, which may overlap, Revolta assumes that hazards are tracked through the bytes the tiles share rather than per tile. Finally, Revolta assumes that there is no ordering between two writes with no read between them, or between DMAs whose descriptors are generated out of band. These assumptions add order, so a compiler that enforced less could exhibit races that Revolta misses. Conversely, Revolta does not assume that two writes with no read between them are ordered (WAW). This choice can only add reported races. Finally, Revolta checks one core running one kernel instance, assumes that kernel arguments are distinct HBM tensors, that each instruction reads all of its operands before writing any, and that the compiler’s own allocation of unplaced tiles is correct.
