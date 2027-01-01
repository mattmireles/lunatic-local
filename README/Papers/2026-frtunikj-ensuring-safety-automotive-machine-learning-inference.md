# Ensuring Safety in Automotive Machine Learning Inference: From Pre-validated Static Kernels to Machine Learning Graph Compilation

> **Paper metadata**
>
> - **Authors:** Jelena Frtunikj, Alex Latz, Ajit Mistry, Matthew Propp, Vasu Singh, Suresh Talapaneni, Amanda Tang, Damien Zufferey
> - **Published:** 2026
> - **Venue:** Lecture Notes in Computer Science; Computer Aided Verification
> - **Identifier:** `DOI 10.1007/978-3-032-32537-2_26`
> - **Source URL:** https://doi.org/10.1007/978-3-032-32537-2_26
> - **Edition:** doi:10.1007/978-3-032-32537-2_26
> - **Ingest source:** `README/Papers/pdfs/2026-frtunikj-ensuring-safety-automotive-machine-learning-inference.pdf`
> - **PDF SHA-256:** `d6fcd8edbc8559cfc0dbe64a26b91d650a0e16bd02f25f908a904f4e202cc470`
> - **Evidence Digest:** `7e9c03daa99f798df6197057f31c2f0b858b99f0146ea2ac8ba40b9cf592bfec`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [$$\textsf{GPUMC}$$: A Stateless Model Checker for GPU Weak Memory Concurrency](./2025-chakraborty-textsf-gpumc-stateless-model-checker-gpu.md) — cited in references (DOI 10.1007/978-3-031-98682-6_17)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Ensuring Safety in Automotive Machine Learning Inference: From Pre-validated Static Kernels to Machine Learning Graph Compilation

Jelena Frtunikj<sup>2(B )</sup>, Alex Latz<sup>1</sup>, Ajit Mistry<sup>3</sup>, Matthew Propp<sup>1</sup>, Vasu Singh<sup>1</sup>, Suresh Talapaneni<sup>1</sup>, Amanda Tang<sup>1</sup>, and Damien Zufferey<sup>3</sup>

<sup>1</sup> NVIDIA, 2788 San Tomas Expressway, Santa Clara, CA 95051, USA
{alatz,mpropp,vasus,stalapaneni,amandat}@nvidia.com

<sup>2</sup> NVIDIA DE GmbH, Einsteinstraße 172, München 81677, Germany
jfrtunikj@nvidia.com

<sup>3</sup> NVIDIA Switzerland AG, Europaallee 39, Zürich 8004, Switzerland
{amistry,dzufferey}@nvidia.com

**Abstract.** Machine Learning (ML) inference is shifting from using predeveloped static, CUDA C++, GPU kernel libraries to using MLIRbased graph compilers that perform advanced optimizations and generate custom kernels. This paradigm shift reimagines how we achieve ML inference in safety-critical domains such as automotive applications. Traditional approaches relied on qualifying static kernel libraries—pre-built for fixed input shapes and parameter ranges—according to the ISO 26262 standard. However, the demanding performance requirements of diverse ML models and rapidly evolving hardware accelerators necessitate generating optimized kernels on the fly, which only ML graph compilers can provide.

This paper presents an industrial experience report on a comprehensive verification framework for ML inference in automotive applications. We describe the transition from static kernels to dynamic ML graph compilation and introduce two complementary verification strategies: (1) formal methods targeting memory safety and concurrency properties in CUDA kernels and MLIR-based compiler; and (2) AI-driven testing for functional correctness. Our experience over multiple years of production use demonstrates that validating ML graph compiler output can satisfy the ISO 26262 ASIL B requirements - without requiring compiler tool qualification - while enabling performance and flexibility benefits. We discuss remaining challenges including scalability of formal verification and adapting to evolving compilers and hardware platforms.

## 1 Introduction

The acceleration of machine learning (ML) models in autonomous driving requires a corresponding paradigm shift in the validation and verification of the underlying software. Automotive systems rely on real-time execution of complex neural networks, and any failure in the deployed code can be catastrophic. The industry is moving away from validating static, pre-compiled code libraries towards verifying code that is dynamically generated and highly customized for the specific ML model and target hardware.

Traditionally, automotive safety followed ISO 26262 by qualifying the compiler itself i.e. ensuring CUDA compilers like NVCC meet rigorous standards. Pre-compiled kernel libraries were then thoroughly validated before deployment in a safety certified runtime. This approach provided deterministic, predictable execution. However, modern neural networks demand increasingly sophisticated operations and optimizations. Generic kernel libraries cannot efficiently support this diversity. Graph compilers—such as TVM [5], MLIR-based stacks [11], and Triton [25]—address this by compiling entire ML graphs into specialized, hardware-tuned kernels per model. They achieve high performance improvements through operation fusion, autotuning, and memory optimization. Yet this dynamic compilation introduces a fundamental safety challenge: we cannot prevalidate all possible generated kernels, nor can we qualify rapidly evolving compilers within traditional certification timelines.

This paper presents an industrial experience report on solving this problem. We describe NVIDIA’s transition from static CUDA C++ kernel libraries to MLIR-based graph compiler across production automotive platforms: from DRIVE Orin (Ampere-class GPUs) to DRIVE Thor (Blackwell-class GPUs). Rather than attempting to qualify the compiler, we validate the output—the generated kernels—through a multi-layer verification framework. Our approach combines two complementary strategies: (1) formal methods for detecting memory safety and concurrency errors via symbolic execution and SMT solving, and (2) AI-driven testing using LLMs to achieve functional correctness and numerical accuracy at scale.

Over the past few years, we have deployed this framework in production automotive ML inference stacks. Our formal verifiers have detected critical bugs— race conditions and synchronization errors—that are difficult to find through testing alone. Our AI-driven testing methodology has reduced kernel qualification time from months to weeks while uncovering previously unknown defects in production CUTLASS kernels [20]. This experience demonstrates that output validation can achieve safety assurance levels comparable to traditional compiler qualification while enabling the performance and flexibility benefits of modern ML graph compilation.

_Paper Structure._ We describe the paradigm shift from static kernel libraries to ML graph compilers, with evaluation across multiple hardware generations in Sect. 3. We present a novel safety framework integrating formal methods and AI-driven testing to validate GPU kernels, and demonstrate how complementary approaches address different safety property classes in Sect. 4. We provide realworld case studies detecting critical safety issues in generated code, including lessons learned and remaining challenges in Sect. 5.

## 2 Background and Related Work

_Software Confidence and Reuse in the Automotive Domain._ Modern cars embed many software components, from basic control units to advanced driver assistance systems (ADAS) and autonomous driving stacks. To guarantee their safety, ISO 26262 defines Automotive Safety Integrity Levels (ranging from ASIL A to D) and prescribes process rigor, verification methods, and coverage metrics, not only for in-vehicle software but also for development tools such as compilers. This has traditionally led to qualifying C/C++ compilers and validating prebuilt libraries.

Formal methods have been successfully applied in the automotive domain, for instance in the Astr´ee static analyzer [3] and the CompCert compiler [12], as well as through deductive verification (e.g., SPARK/Ada [1]) and formal modeling (e.g., TLA+ [9,10]). These tools, however, target stable languages and platforms. In contrast, ML inference is a young and dynamic domain with rapid innovations at the model, compiler, and hardware levels. For instance, algorithms for attention [26] keep improving [6,7,23], and each NVIDIA GPU architecture from Volta onward has introduced new Tensor Core instructions. As a result, we cannot rely solely on existing qualified tools; we need approaches that tolerate evolving compilers and hardware while still complying with the ISO 26262 standard.

_Verification of GPU Kernels._ GPUs are the primary hardware platform for ML inference, and verifying GPU kernels is essential. Early approaches such as GKLEE [13] and GPUVerify [2] demonstrated that automatic analysis of GPU kernels is possible. GKLEE uses concolic execution but does not scale to large kernels. GPUVerify uses sequentialization and a two-thread reduction to verify kernels and scales well, but it relies on a simple SIMT execution model that does not match modern kernels using warp specialization and memory barriers.

Later work began exploiting GPU programming idioms. Weft [24] targets producer-consumer synchronization, a common pattern in ML-style kernels. It scales well, but assumes that synchronization and data are independent. Newer kernels such as persistent kernels [19] violate this assumption. FaialAA [14], based on abstract interpretation, has similar assumptions and limitations.

General approaches are still being developed. GPUMC [4] is a stateless model checker for GPU weak-memory concurrency that uses dynamic partial order reduction to improve scalability. It does not assume specific synchronization patterns or data independence, making it promising for modern workloads. However, it currently lacks support for recent hardware features such as the Tensor Memory Accelerator and Tensor Cores. Runtime verification [18,22] is valuable during development, but does not provide sound guarantees, and subtle concurrency errors can still slip through.

## 3 Paradigm Shift: From Static Kernels to ML Graph Compilation

Modern ML inference is moving from invoking prebuilt “static” kernel libraries to compiling entire ML computation graphs into specialized code per model, shape, and hardware target. Graph compilers take an ML model graph (e.g., ONNX) and apply end-to-end transformations—fusion, layout normalization, memory planning, scheduling/tiling, and vectorization to generate custom kernels tuned to the deployed platform. This shift is driven by rapidly evolving ML models and accelerators where static libraries struggle to keep pace.

ML graph compilers are powerful because they optimize at multiple levels. At the graph level, they normalize layouts, fold constants, canonicalize operators, manage precision (e.g., FP8/16/32), and fuse operations to reduce kernel-launch overhead and improve memory locality. For instance, fusing convolution + bias + activation into a single kernel is standard practice and a key source of performance gains. Through multi-level IR lowering, they preserve structure at appropriate abstractions—from graph IRs to tiled/device IRs (e.g., MLIR linalg/gpu/nvgpu dialects) down to machine code (LLVM/NVVM). This layered approach encodes tiling, memory movement, and parallelization explicitly, enabling targeted optimizations. Finally, specialization and autotuning generate multiple kernel variants (tile sizes, pipeline depths, vector widths) and select the fastest for the target hardware and workload.

_Autotuning and Performance: A Concrete Example._ Autotuning enables the ML graph compiler to automatically explore and select performant kernel configurations. For a convolution operation (implicit GEMM) on NVIDIA’s Ampere architecture, the compiler generates and benchmarks variants with different tile sizes (e.g., 64 _×_ 64 _×_ 8 vs 32 _×_ 128 _×_ 8), warp layouts (e.g., 1 _×_ 4 _×_ 1 vs 1 _×_ 2 _×_ 1), pipeline depths, and memory alignments. The autotuner selects the fastest configuration. Our tests on a real ML inference workload show the kernel latency is halved (from 64 to 30 ms), the throughput is multiplied by 2 _._ 14, and the enqueue overhead reduces from 2 _._ 1 to 1 _._ 2 ms. The performance improvement comes from two sources: 1) fusion eliminates intermediate global memory writes and kernel launches; 2) tuning memory layouts improves the speed of accesses. Public figures line up with this order of magnitude: reported speedups from aggressive kernel fusion range roughly 1.5–3.5 _×_ [8].

_Safety Challenges in ML Graph Compiler._ ML compilers have not yet reached the maturity and stability needed to be qualified. We therefore treat the compiler as untrusted and design the safety methodology to catch both errors in the ML model and those potentially introduced during compilation.

Kernel testing and the usage of a deterministic safety runtime developed according to ISO 26262 are the bases of our safety strategy. Running compiled kernels on the target hardware can reveal defects regardless of origin (model or compiler), and tools such as Compute Sanitizer [18] further strengthen this testing. Despite its comprehensiveness, testing may not capture all errors, particularly those manifesting under rare or specific runtime conditions, for instance, concurrency errors. To address these testing limitations, we complement our testing strategy with formal methods, providing an additional layer of error detection and prevention.

The synergy between testing and formal methods aims to provide exhaustive error detection, although achieving this requires careful consideration of each approach’s strengths and limitations. By developing these approaches independently, we mitigate the risk of joint error oversight. Our safety strategy therefore rests on three complementary layers: static analysis for memory safety and concurrency, AI-driven testing for functional and numerical correctness, and runtime verification with thread and memory sanitizers on target hardware. No single part of our safety strategy needs to be trusted, but the whole approach provides a high degree of confidence. This design also avoids the cumbersome and limiting tool qualification, facilitating the continuous evolution of our compiler, verification, and testing tools.

We check properties ranging from the absence of undefined behaviors to functional correctness. Formal methods focus on undefined behaviors stemming from memory accesses and synchronization. Functional correctness, numerical accuracy, and determinism, on the other hand, are mostly checked through testing.

Finally, our approach is designed to be usable by non-experts. While we build the verification tools ourselves, customers and partners must be able to use the tools without deep expertise in compilers or formal methods. To that end, our approach is automated, with clear interfaces, and reproducible results.

## 4 Toward Output Validation with Automated Verification and Testing

Our verification framework combines two complementary strategies, each targeting different classes of safety properties: 1) **Formal Methods:** Mathematically prove absence of memory safety violations and concurrency errors. Effective for catching rare, hard-to-reproduce bugs, but assumes bounded loops and static shapes, 2) **AI-Driven Testing:** Use LLM orchestration to read kernel source and host code, derive a working specification, and drive results-directed probing and fuzzing that targets functional correctness and numerical accuracy across the parameter space. Scales to thousands of tests per kernel and finds real bugs by reasoning about kernel structure, but provides empirical evidence rather than mathematical proof.

### 4.1 Automated Verification of GPU Kernels

ML graph compilation spans two DRIVE generations, each with its own compilation path and its own analyzer. On DRIVE Orin (Ampere-class GPU), CUDA C++ kernels are compiled by the safety-certified NVCC compiler; because NVCC belongs to the trusted codebase, our C++ analyzer operates at C++ semantics level. On DRIVE Thor (Blackwell-class GPU), an MLIR-based compiler replaces NVCC but is itself not safety-certified; our MLIR analyzer must therefore also catch errors the compiler could introduce, with some checks dropping to the PTX/NVVM ISA level. The two subsubsections below describe these analyzers, and Sect. 5 reports their deployment.

**Verification of CUDA C++ Kernels.** We developed a formal analysis tool that validates CUDA C++ kernels generated by the ML graph compiler. The tool targets failure cases that are difficult to reproduce through testing alone: out-of-bounds memory accesses, data races, barrier divergence, and unprotected NaN-producing operations.

The tool is built on the LLVM framework and uses the Z3 SMT solver [17]. It operates by first parsing the generated CUDA C++ kernel using libClang and extracting the runtime configuration from the compiler’s output. It then applies LLVM IR transformation passes (mem2reg, function inlining, loop unrolling) to simplify the code while preserving semantics. For each potentially unsafe operation, it generates SMT constraints representing the failure conditions and uses Z3 to prove these conditions are unsatisfiable.

The tool assumes bounded loops with statically determinable iteration counts, static memory allocation, and acyclic control flow graphs after unrolling. It uses a two-thread reduction [2] to model concurrent execution, which is valid for kernels following restricted concurrent programming patterns. These assumptions align well with the structured kernels produced by ML graph compilers for safety-critical use. Further verification takes place at runtime on DRIVE Orin hardware using tools such as Compute Sanitizer to confirm the analyzed properties under actual execution.

**Verification in an MLIR-Based Compiler.** To overcome the challenges listed in Sect. 3, we exploit both the compiler’s architecture and the structure of the kernels.

On the compiler side, ML graph compilers have typically richer IRs than traditional compilers. An MLIR-based compiler uses different dialects throughout the compilation process, starting from a high level dialect such as linalg and progressively lowering to lower level IRs such as arith, llvm, and nvvm . OpenXLA’s publicly documented pipeline [21] illustrates this shape, though OpenXLA concentrates most transformations within its HLO dialect, whereas our pipeline performs more between-dialect lowerings. We use this information to check the compiler’s work. For instance, a pointer contains little information in LLVM. Pointers in the memref dialect specify the element type, the number of elements, and the layout. Instead of checking all the properties in a single verifier that works on the final output, we check properties at different stages of the compilation process. The choice of the stage is guided by the properties and which lowering passes affect them.

Consider the following two checks: (1) memory accesses are within bounds and (2) the accesses are free of data races. These two checks are done at different stages. We perform the bound checks after the compiler has tiled the memory to best fit the hardware and before it is lowered to simple memory accesses. At that level, we have precise information about the tensors’ memory layout and accesses. The later lowering is a straightforward translation to simple memory accesses which erases high-level information. The likelihood of a bug being introduced later is therefore lower. We use symbolic execution with Z3 for the memory bound checks. For data races, we wait until a later stage where the compiler has inserted low-level synchronization primitives. Different GPU architectures have different synchronization primitives and memory models. Therefore, the data race check is done at a level close to GPU instructions.

The kernels in ML workloads follow patterns known to produce efficient kernels. These patterns are tied to the hardware designs. While the details change, the fundamental idea remains. As explained in Sect. 2, no existing approach supports all our needs and we have developed our own approach. Producer-consumer synchronization remains the dominant pattern, and our data race check rests on two structural insights. From Weft [24], we keep the observation that one carefully chosen schedule suffices to generalize to all feasible interleavings of such a kernel. The SIMT (single instruction, multiple thread) execution model further lends itself to symmetry reduction: rather than analyzing every thread, it is enough to analyze a representative subset. We extend this reduction to modern PTX features used by Blackwell-class kernels: memory barriers, asynchronous copies, Tensor Core instructions, and data-dependent synchronization. The check remains parametric in the memory-model axioms [15,16], so PTX revisions propagate into the analysis without rewriting the reduction.

Choosing the abstraction level at which each check runs also determines how much churn the analyzer absorbs as dialects evolve. The bound checks sit at a higher, faster-moving level where the checks themselves are simple and cheap to adapt; the concurrency checks sit at the NVVM/PTX level, which only moves with new hardware architectures. Building the analyzer is a collaboration with the compiler team: we scope the dialects to cover, survey the literature for applicable approaches, negotiate safety-motivated restrictions on the optimizations the compiler may apply, and grow the analyzer incrementally around the stable primitives.

## 4.2 AI-Driven Kernel Testing

While formal methods excel at detecting memory and concurrency errors, establishing functional correctness and numerical accuracy across the vast parameter space of ML kernels requires a complementary strategy. Traditional kernel qualification for ISO 26262 ASIL B compliance is labor-intensive due to the combinatorial explosion of tensor shapes, data types, and layouts. We developed an AI-driven kernel testing framework (KARMA) that automates this process using LLM orchestrations while maintaining the rigor required for safety certification.

**Kernel Qualification Process.** Kernel qualification ensures that GPU kernels behave deterministically and correctly across all valid inputs. The process begins with a _kernel specification_ formalizing the mathematical operation, parameters, valid ranges, hardware constraints, and implementability restrictions.

Testing encompasses multiple levels: (1) _feature tests_ validating individual parameters in isolation; (2) _pairwise tests_ covering parameter interactions; (3) _cross-parameter tests_ for multi-parameter combinations; and (4) _negative tests_ ensuring invalid configurations are properly rejected. For positive tests, kernel output must match a reference implementation within = 0 _._ 005 for both relative and maximum errors. This strategy results in thousands of tests per kernel (averaging 30,000 test cases per kernel family in our CASK baseline). Manual generation of these test suites requires 4–8 weeks of effort per kernel family.

**AI-Assisted Qualification.** To overcome scalability limits, KARMA automates the qualification lifecycle through LLM orchestration: (1) _Specification Generation_ extracts formal kernel specifications (mathematical semantics, parameter ranges, hardware constraints) from source code, metadata, and parameter restrictions; (2) _Test Strategy Design_ identifies hardware constraints and formulates test strategies covering boundary conditions and parameter combinations; (3) _Test Execution and Refinement_ uses agentic tools to run tests, iteratively distinguishing LLM misunderstandings from genuine bugs and flagging confirmed issues for human review; (4) _Coverage Amplification_ analyzes uncovered paths, generates boundary value and stress tests, and proposes adversarial inputs that might expose numerical instability.

## 5 Observations and Results

We deployed our verification framework across multiple NVIDIA DRIVE platforms. DRIVE Xavier (Turing-class) and initial DRIVE Orin (Ampere-class) releases used pre-qualified kernels with an ISO 26262-compliant safety runtime; later Orin releases added C++ kernel generation, and DRIVE Thor (Blackwellclass) introduces the MLIR-based compilation path (see Sect. 4). Our production safety runtime is a scoped subset of TensorRT adapted for automotive requirements: static shapes only (all tensor dimensions known at build time), restricted operations, tensor layouts, and data types. Multi-threaded execution uses separate contexts per model instance, while features introducing variability (multi-stream execution, runtime memory allocation, unified memory) are excluded to maintain ISO 26262 determinism. The static kernel library delivers ISO 26262-qualified, CUTLASS-based kernels supporting common automotive ML workloads.

### 5.1 C++ Kernel Verification for DRIVE Orin

We deployed our CUDA C++ analyzer on generated kernels and found multiple _benign_ data races. These occur when all the threads write the same value to the same memory location. This is common to avoid branching which slows the kernel down. While these are technically data races, we confirmed that the hardware behaves correctly and modified our analyzer to ignore these benign races.

To benchmark our analyzer, we selected a random subset of the kernels generated for a collection of ONNX networks, capturing both the kernel C++ code and the runtime parameters such as block size and tensor sizes for each kernel. We ran our analysis on each kernel and runtime configuration to produce the performance data shown in Fig. 1.

**Fig. 1.** C++ analyzer runtime across 50 randomly selected kernels. Most kernels verify in under 10 s; complex kernels take up to 68 min.

For kernels whose analysis exceeds our time budget, we work with the compiler developers to design specialized heuristics tailored to that kernel family. If heuristics do not close the gap, our contingency is to help the customer qualify the kernel through a traditional test suite, as was done before compiler output validation.

## 5.2 MLIR-Analyzer for DRIVE Thor

We developed, and then deployed, our analyzer in steps. First, we developed the analyzer with a dedicated small team and tested it with examples extracted from the compiler. At that point, we did not interfere with the compiler team. When the analyzers were mature enough, we integrated them in the compiler CD/CI pipeline to verify the generated kernels.

During the development phase, we discussed with the compiler team what we needed to support, and what we could exclude. For instance, our concurrency analysis focuses on producer-consumer pipelines and does not support atomic operations such as compare-and-swap.

Here is an example of concurrency bugs, detected by our verifier. The following code snippet (PTX pseudo-code) shows a simplified extract.

```
1 mbarrier . init . shared . b64 [ bar ] , 1;
2 mbarrier . init . shared . b64 [ bar ] , 1;
// BUG 1: Aliasing
3 ...
4 loop :
5 mbarrier . arrive . expect_tx . shared . b64 _ , [ bar ] , 16384;
6 cp . async . bulk . tensor .5 d [ smemA ] , [ tmaA , { k }] , [ bar ];
7 mbarrier . try_wait . parity . shared . b64 p , [ bar ] , k %2;
8 ...
9 tcgen05 . mma [ tmem ] , descA , descB ;
10 // BUG 2: Missing tcgen05 . commit [ bar ] here !
11 ...
12 mbarrier . try_wait . parity . shared . b64 p , [ bar ] , phase ;
13 // Does not block ( aliasing !) , MMA [ k ] races with copy [ k +1]
14 bra loop ;
```

The first bug comes from an aliasing between the two barriers. The simplified code already shows a single barrier. The bug means that two iterations of the loop could execute in parallel. This lead to a data race between the copy (cp.async) and the matrix-multiply-accumulate (tcgen05.mma) that both access the same shared memory. Fixing this bug did reveal a second bug. Tensor Cores operations (tcgen05.* instructions) execute asynchronously and require extra synchronization. The tcgen05.mma instructions requires the executing thread to issue a tcgen05.commit instruction to track its completion. This commit instruction was missing.

Bugs of this kind illustrate what our analyzers help us avoid. On our internal data, concurrency bugs have taken anywhere from one engineer-week to several engineer-months to root-cause due to their subtle, intermittent nature. The downstream cost of fixing, repackaging, and releasing a safety-qualified version compounds this further.

### 5.3 AI-Driven Kernel Testing Deployment

KARMA is deployed today as an intelligent, source code and LLM-driven fuzzer for kernels to uncover issues in the path of ISO 26262 ASIL B qualification. Its primary _probe_ mode reads the kernel source and host code, derives a working specification, and iteratively refines probing and fuzzing tests to uncover kernel issues; a prototype _exhaustive_ mode additionally has KARMA select parameter ranges and spawn a qualification-style sweep over each range. Our reference point for evaluating KARMA is NVIDIA’s manually qualified CASK library (Convolution, Deconvolution, GEMM, Pooling): 500 kernels across 13 families, averaging _∼_ 30,000 hand-authored test cases per kernel, spanning several years of engineering effort to reach ASIL B certification.

Applied to the same CASK kernels, KARMA independently generated test suites whose coverage and structure closely matched the manually-created qualification tests, validating its ability to replicate expert-level test design. KARMA scales to thousands of kernels—the 500+ qualified CASK kernels, the broader CUTLASS library, and many standalone kernels. Probe testing produces _∼_ 200 restriction-probing positive and negative tests in _∼_ 16 min/kernel; the prototype exhaustive mode produces 8,000+ unique generated tests in _∼_ 35 min/kernel.

Table 1 summarizes probe-testing performance across representative kernel families. While KARMA does not yet fully replace manual qualification in total test volume, it serves as an effective triage layer, rapidly identifying problematic kernels and parameter combinations that warrant deeper investigation. Catching these issues during code review, before a kernel enters the multi-week qualification sweep, avoids the downstream cost of resolving the error and re-running qualification once a defect is corrected.

**Table 1.** KARMA test generation performance per kernel.

| Kernel Family | Tests/Kernel | Generation Time | Tokens/Run   |
| ------------- | ------------ | --------------- | ------------ |
| XMMA          | 248          | 20 min          | 14.9 million |
| CUTLASS       | 289          | 12 min          | 11.3 million |
| Standalone    | 140          | 18 min          | 16.8 million |

On novel targets outside its familiar CASK framework, KARMA uncovered previously unknown issues in CUTLASS kernels and their testing harness, demonstrating its effectiveness as a bug-finding system that complements manual testing; all found bugs were fixed in subsequent releases. As an example, the test below exploits a test harness bug, allowing a strided deconv kernel (23 parameters) to launch with a 0 stride for the D dimension, causing a divide-byzero crash in the host code. The following output snippet is a simplified extract.

- 1 ~~operation_name : cutlass3x_sm100_ {...} i m p l i c i t _ g e m m _ s t r i d e d _ d e c o n v~~

- 2 ~~cmd : cask_tester --run --kernel = cutlass3x_sm100_ {...} i m p l i c i t _ g e m m _ s t r i d e d _ d e c o n v ... --stride_D =0 ...~~

- 3 ~~line 344: 555298 Floating point exception(core dumped)~~

This experience validates KARMA’s dual role: it can replicate the rigor of manual qualification testing while also serving as an independent verification layer that uncovers defects in production-grade kernel libraries.

### 5.4 Formal Methods Adoption in Industry

ISO 26262 makes a safety strategy mandatory within the automotive program, so our analyzers sit in the compiler CI/CD; whether they are “adopted” in the usual sense is not the right framing. The more interesting questions are about managing the friction that formal method-based tools introduce, and the interest they attract beyond the automotive safety domain. The friction is structural, not personal: compiler-optimization work is evaluated on kernel performance, and some of the most effective optimizations produce code whose safety properties are hard to establish automatically. The accommodation goes both ways: an optimization may be reshaped so the analyzer can reason about it, paired with a targeted test strategy, or held back from the safety-qualified path; conversely, when an optimization is important enough to keep as-is, we design specialized heuristics so the analyzer can handle it. For instance, the C++ analyzer’s default two-thread reduction is too coarse for some warp-reduction patterns; when such a pattern is detected, the analyzer switches to tracking all threads of the warp.

Beyond the automotive safety domain, engagement with our tooling has been active since development began. Teams focused on compiler verification and on kernel-library QA were the first external users of our tooling: early on they surfaced real bugs that helped us understand the challenges, and more recently they have started adapting the tools to their own settings. Generalizing to those settings requires relaxing the simplifying assumptions that our safety strategy affords us. Syntactically, static tensor shapes let us verify each kernel configuration as a fixed-size instance; removing that restriction reintroduces parametric verification, which is substantially harder. Semantically, the determinism that ISO 26262 requires shrinks the reachable state-space relative to kernels with non-deterministic behavior. How far each of these restrictions can be relaxed while keeping the analysis tractable is a central question for the next phase of this work.

## 6 Conclusion

This paper presented an industrial experience report on ensuring safety in automotive ML inference systems as they transition from pre-validated static kernels to ML graph compilation. We described the evolution of NVIDIA’s DRIVE platform from DRIVE Orin (pre-qualified kernels and C++ kernel generation using qualified NVCC compiler) to DRIVE Thor (MLIR-based graph compilation), documenting the challenges in this transition. Traditional compiler qualification is impractical for rapidly evolving ML graph compilers. Instead, we advocate for compiler output validation, where the generated kernels are verified through a multi-layered approach combining formal methods for memory safety and concurrency complemented with automated testing for functional correctness. Our industrial deployment demonstrates this approach is both practical and effective.

However, the following challenges remain: 1) formal verification scalability limits the complexity of kernels we can analyze—kernels exceeding the time budget fall back to traditional test-suite qualification, and reducing this fallback rate by developing specialized heuristics with the compiler team is ongoing work; 2) the rapid evolution of hardware and the ML compiler ecosystem requires continuous advancement of our verification infrastructure, which we are actively pursuing. Despite these challenges, our experience demonstrates that compiler output validation enables the automotive industry to adopt modern ML graph compilation technologies while maintaining the rigorous safety standards such as ISO 26262.

**Data Availability Statement.** The analyzers described in this paper—the C++ analyzer for DRIVE Orin, the MLIR-based analyzer for DRIVE Thor, and the KARMA testing framework—are proprietary NVIDIA tooling and are not publicly available. The GPU kernels on which they were evaluated—including the CASK library, the CUTLASS kernels, and kernels generated by the DRIVE ML compilation stack—are either internal to NVIDIA or governed by customer agreements, and cannot be redistributed. The publicly available CUTLASS library has its own documentation [20]. No external data repository accompanies this paper.

**Disclosure of Interests.** All authors are employed by NVIDIA or one of its affiliated entities. The work reported in this paper was conducted as part of that employment. The authors have no other competing interests to declare.

## References

1. Barnes, J.: SPARK: The Proven Approach to High Integrity Software. Altran Praxis, London, GBR (2012)

2. Betts, A., Chong, N., Donaldson, A.F., Qadeer, S., Thomson, P.: GPUVerify: a verifier for GPU kernels. In: Leavens, G.T., Dwyer, M.B. (eds.) Proceedings of the 27th Annual ACM SIGPLAN Conference on Object-Oriented Programming, Systems, Languages, and Applications, OOPSLA 2012, part of SPLASH 2012, Tucson, AZ, USA, October 21-25, 2012, pp. 113–132. ACM (2012). https://doi.org/10.1145/2384616.2384625

3. Blanchet, B., Cousot, P., Cousot, R., Feret, J., Mauborgne, L., Min´e, A., Monniaux, D., Rival, X.: A static analyzer for large safety-critical software. In: Cytron, R., Gupta, R. (eds.) Proceedings of the ACM SIGPLAN 2003 Conference on Programming Language Design and Implementation 2003, San Diego, California, USA, June 9-11, 2003, pp. 196–207. ACM (2003). https://doi.org/10.1145/781131.781153

4. Chakraborty, S., Krishna, S., Pavlogiannis, A., Tuppe, O.: GPUMC: a stateless model checker for GPU weak memory concurrency. In: Piskac, R., Rakamaric, Z. (eds.) Computer Aided Verification - 37th International Conference, CAV 2025, Zagreb, Croatia, July 23-25, 2025, Proceedings, Part III. Lecture Notes in Computer Science, vol. 15933, pp. 321–346. Springer (2025). https://doi.org/10.1007/978-3-031-98682-6_17, https://doi.org/10.1007/978-3-031-98682-6_17

5. Chen, T., et al.: TVM: an automated end-to-end optimizing compiler for deep learning. In: Arpaci-Dusseau, A.C., Voelker, G. (eds.) 13th USENIX Symposium on Operating Systems Design and Implementation, OSDI 2018, Carlsbad, CA, USA, October 8-10, 2018, pp. 578–594. USENIX Association (2018). https://www.usenix.org/conference/osdi18/presentation/chen

6. Dao, T.: FlashAttention-2: faster attention with better parallelism and work partitioning. In: The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024. OpenReview.net (2024). https://openreview.net/forum?id=mZn2Xyh9Ec

7. Dao, T., Fu, D.Y., Ermon, S., Rudra, A., R´e, C.: FlashAttention: fast and memory-efficient exact attention with io-awareness. In: Koyejo, S., Mohamed, S., Agarwal, A., Belgrave, D., Cho, K., Oh, A. (eds.) Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022 (2022). http://papers.nips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html

8. Hazy Research: No Bubbles: Eliminating Pipeline Bubbles with Megakernels. Blog post (2025). https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles. Accessed 24 April 2026

9. Kuppe, M.A., Lamport, L., Ricketts, D.: The TLA+ toolbox. In: Monahan, R., Prevosto, V., Proen¸ca, J. (eds.) Proceedings Fifth Workshop on Formal Integrated Development Environment, F-IDE@FM 2019, Porto, Portugal, 7th October 2019. EPTCS, vol. 310, pp. 50–62 (2019). https://doi.org/10.4204/EPTCS.310.6, https://doi.org/10.4204/EPTCS.310.6

10. Lamport, L.: Specifying Systems, The TLA+ Language and Tools for Hardware and Software Engineers. Addison-Wesley (2002). http://research.microsoft.com/users/lamport/tla/book.html

11. Lattner, C., et al.: MLIR: a compiler infrastructure for the end of Moore’s law. CoRR abs/2002.11054 (2020), https://arxiv.org/abs/2002.11054

12. Leroy, X.: Formal verification of a realistic compiler. Commun. ACM **52** (7), 107–115 (2009)

13. Li, G., Li, P., Sawaya, G., Gopalakrishnan, G., Ghosh, I., Rajan, S.P.: GKLEE: concolic verification and test generation for GPUs. In: Ramanujam, J., Sadayappan, P. (eds.) Proceedings of the 17th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming, PPOPP 2012, New Orleans, LA, USA, February 25-29, 2012, pp. 215–224. ACM (2012). https://doi.org/10.1145/2145816.2145844

14. Liew, D., Cogumbreiro, T., Lange, J.: Sound and partially-complete static analysis of data-races in GPU programs. Proc. ACM Program. Lang. **8** (OOPSLA2), 2434–2461 (2024)

15. Lustig, D., Cooksey, S., Giroux, O.: Mixed-proxy extensions for the NVIDIA PTX memory consistency model: industrial product. In: Salapura, V., Zahran, M., Chong, F., Tang, L. (eds.) ISCA ’22: The 49th Annual International Symposium on Computer Architecture, New York, New York, USA, June 18 - 22, 2022, pp. 1058–1070. ACM (2022). https://doi.org/10.1145/3470496.3533045

16. Lustig, D., Sahasrabuddhe, S., Giroux, O.: A formal analysis of the NVIDIA PTX memory consistency model. In: Bahar, I., Herlihy, M., Witchel, E., Lebeck, A.R. (eds.) Proceedings of the Twenty-Fourth International Conference on Architectural Support for Programming Languages and Operating Systems, ASPLOS 2019, Providence, RI, USA, April 13-17, 2019, pp. 257–270. ACM (2019). https://doi.org/10.1145/3297858.3304043

17. de Moura, L.M., Bjørner, N.S.: Z3: an efficient SMT solver. In: Ramakrishnan, C.R., Rehof, J. (eds.) Tools and Algorithms for the Construction and Analysis of Systems, 14th International Conference, TACAS 2008, Held as Part of the Joint European Conferences on Theory and Practice of Software, ETAPS 2008, Budapest, Hungary, March 29-April 6, 2008. Proceedings. Lecture Notes in Computer Science, vol. 4963, pp. 337–340. Springer (2008). https://doi.org/10.1007/978-3-540-78800-3_24

18. NVIDIA Corporation: Compute Sanitizer. https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html. Accessed Oct 2025

19. NVIDIA Corporation: Blackwell Cluster Launch Control (2022). https://docs.nvidia.com/cutlass/media/docs/cpp/blackwell_cluster_launch_control.html. Accessed 23 Oct 2025

20. NVIDIA Corporation: NVIDIA CUTLASS Documentation (2025). https://docs.nvidia.com/cutlass/latest/. Accessed 23 Oct 2025

21. OpenXLA: OpenXLA GPU Architecture Overview (2026). https://openxla.org/xla/gpu_architecture. Accessed 23 April 2026

22. Peng, Y., Grover, V., Devietti, J.: CURD: a dynamic CUDA race detector. In: Foster, J.S., Grossman, D. (eds.) Proceedings of the 39th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI 2018, Philadelphia, PA, USA, June 18-22, 2018, pp. 390–403. ACM (2018). https://doi.org/10.1145/3192366.3192368

23. Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., Dao, T.: FlashAttention-3: fast and accurate attention with asynchrony and low-precision. In: Globersons, A., Mackey, L., Belgrave, D., Fan, A., Paquet, U., Tomczak, J.M., Zhang, C. (eds.) Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024 (2024). http://papers.nips.cc/paper_files/paper/2024/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html

24. Sharma, R., Bauer, M., Aiken, A.: Verification of producer-consumer synchronization in GPU programs. In: Grove, D., Blackburn, S.M. (eds.) Proceedings of the 36th ACM SIGPLAN Conference on Programming Language Design and Implementation, Portland, OR, USA, June 15-17, 2015, pp. 88–98. ACM (2015). https://doi.org/10.1145/2737924.2737962

25. Tillet, P., Kung, H.T., Cox, D.: Triton: an intermediate language and compiler for tiled neural network computations. In: Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, pp. 10–19. MAPL 2019, Association for Computing Machinery, New York, NY, USA (2019). https://doi.org/10.1145/3315508.3329973

26. Vaswani, A., et al.: Attention is all you need. CoRR **abs/1706.03762** (2017). http://arxiv.org/abs/1706.03762

**Open Access** This chapter is licensed under the terms of the Creative Commons Attribution 4.0 International License (http://creativecommons.org/licenses/by/4.0/), which permits use, sharing, adaptation, distribution and reproduction in any medium or format, as long as you give appropriate credit to the original author(s) and the source, provide a link to the Creative Commons license and indicate if changes were made.

The images or other third party material in this chapter are included in the chapter’s Creative Commons license, unless indicated otherwise in a credit line to the material. If material is not included in the chapter’s Creative Commons license and your intended use is not permitted by statutory regulation or exceeds the permitted use, you will need to obtain permission directly from the copyright holder.
