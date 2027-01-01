# KernelArmor: End-to-End Agentic System for Establishing Memory and Thread Safety for CUDA

> **Paper metadata**
>
> - **Authors:** Bodhisatwa Chatterjee, Mohamed Tarek Ibn Ziad, Sana Damani, Siva Kumar Sastry Hari, Christos Kozyrakis
> - **Published:** 2026-11-11
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.18754v2`
> - **Source URL:** https://arxiv.org/abs/2611.18754v2
> - **Edition:** arxiv:2611.18754v2
> - **Ingest source:** `README/Papers/pdfs/2026-chatterjee-kernelarmor-end-end-agentic-system-establishing.pdf`
> - **PDF SHA-256:** `984e49140b08d06fe16ace33eaa2f84c3a6ae1df97b0adfc2f3697cb50e16da5`
> - **Evidence Digest:** `b05463b41e0e7e734a8257d09a39806a375ecc3190c69214d6827d2b8000f33d`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [Proving LLM-Generated GPU Kernels Correct and Safe: Floating-Point Verification in Lean and VerCors](./2026-browne-proving-llm-generated-gpu-kernels-correct.md) — cited in references (arXiv:2610.24548)
- **Papers:** [AI as a Compiler: Compiling Triton kernels without the Triton compiler](./2026-costa-ai-compiler-compiling-triton-kernels-without.md) — cited in references (arXiv:2609.36800)
- **Papers:** [SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits](./2026-lin-sol-execbench-speed-light-benchmarking-real.md) — cited in references (arXiv:2603.19173)
- **Papers:** [KCert: A Verified Optimizing Compiler for GPU Kernels](./2026-venkatesh-kcert-verified-optimizing-compiler-gpu-kernels.md) — cites this paper (arXiv:2611.18754)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# KERNELARMOR: END-TO-END AGENTIC SYSTEM FOR ESTABLISHING MEMORY AND THREAD SAFETY FOR CUDA

**Bodhisatwa Chatterjee**<sup>1</sup> **Mohamed Tarek Ibn Ziad**<sup>1</sup> **Sana Damani**<sup>1</sup> **Siva Kumar Sastry Hari**<sup>1</sup> **Christos Kozyrakis**<sup>1 2</sup>

## ABSTRACT

Optimized CUDA kernels can pass testing while retaining subtle memory and concurrency bugs. We present **KernelArmor** , an agentic framework that combines LLM-generated annotations with an extended SMT verifier to establish memory and thread safety under explicit contracts. KernelArmor can reason about kernels with advanced CUDA features, such as tensor cores, packed accesses, warp synchronization, asynchronous copies, and library calls, returning source-level diagnostics to guide verification and repair. Across 740 instances containing 1,370 production-grade CUDA kernels, it reports potential bugs in 78.6% of instances and establishes safety for 11.4%, outperforming the evaluated state-of-the-art tools in detection coverage, identifying 100% of cuCatch memory-safety bugs and all in-scope cuHadron races. Integrated into an agentic optimization loop, KernelArmor produces verified kernels in all 77 trajectories while retaining 99% of the unconstrained geometric-mean speedup.

## 1 INTRODUCTION

Over the past few years, agentic frameworks (Wang et al., 2026; Geng & Neubig, 2026; Dai et al., 2026; Brodsky et al., 2026) have become ubiquitous in code generation, optimization, and repair, yet establishing trust in their outputs remains challenging because they provide no inherent guarantees of correctness. This challenge is further amplified by the growing volume of agent-generated code, which has shifted the bottleneck from code production to manual review (Chen & Stratton, 2026), necessitating code validation approaches that are scalable, automated, and rigorous.

A practical approach for validating agent-generated code is testing; however, its effectiveness largely depends on test coverage, and programs that pass the available tests may still contain defects (Liu et al., 2023). For instance, widely used tools such as NVIDIA _Compute Sanitizer_ (NVI, 2022) can detect memory access errors and shared-memory races during execution, but their coverage is limited by the inputs exercised and the error classes supported. In general, this reflects a broader limitation of testing approaches based on _dynamic analysis_ : a clean run does not establish the absence of such errors across untested inputs and execution paths (Betts et al., 2012).

Formal verification (Blom et al., 2014) tackles this issue by _proving specified properties_ across all behaviors permitted by a program’s model and assumptions, thereby providing stronger assurances. However, adapting formal verification techniques at scale remains challenging since constructing specifications, generating program invariants, and writing proof annotations often require substantial expertise and manual effort (Poesia et al., 2024). This process can also be error-prone and often requires iterative refinement. This effort is further complicated by proof instability in SMT-based formal verifiers, where small changes can cause substantial slowdowns or verification failures (Zhou et al., 2023).

Recent work (Yang et al., 2025; Tihanyi et al., 2023; Chatterjee et al., 2025; Martínez & Sorensen, 2026; Browne et al., 2026; Costa et al., 2026; Gargary et al., 2026) has extensively explored the use of AI to automate formal verification techniques. These approaches leverage large language models (LLMs) to propose proof artifacts, which are then checked by existing formal verifiers and proof frameworks (Lattuada et al., 2023; Cordeiro et al., 2012; Blom et al., 2017; Martínez et al., 2026; Driscoll et al., 2026). The verifier feedback is then used to guide subsequent revisions, enabling agents to iteratively refine annotations, proofs, or program implementations.

However, applying these techniques to optimized CUDA code raises two challenges. First, existing GPU verifiers (Betts et al., 2012; Li et al., 2012; Monteiro et al., 2018a; Cogumbreiro et al., 2021) support only a small subset of CUDA. Optimized kernels, whether written by experts or by agents, routinely rely on features outside that subset, such as warp-level shuffles, asynchronous memory copies (cp.async), inline PTX, and tensor-core instructions. A verifier that cannot model these features must either reject the fastest kernels or leave them unchecked. Second, placing a verifier inside an agentic optimization loop changes what it must report. A verdict helps the agent only if it points to the failing safety obligation in the source and separates three cases that call for different actions: a likely defect the agent should fix, a proof the verifier could not complete, and a construct outside the verifier’s model. Conflating these cases either lets unsafe code through or steers the agent away from correct optimizations. Addressing both challenges requires agentic verification that covers the CUDA features optimized kernels actually use and returns explicit, checkable guarantees and feedback the agent can act on.

We present _KernelArmor_ , an agentic framework for automated memory and thread-safety verification of optimized CUDA kernels. The framework uses in-context learning and reusable knowledge from successful verification attempts to generate and iteratively refine contracts, invariants, and permission annotations for VerCors, an SMT-based deductive verifier for parallel programs (Blom et al., 2017). We extend VerCors’ CUDA verification infrastructure to reason about advanced constructs, including packed memory accesses, warp-level synchronization, asynchronous copies, and tensor-core operations, while making their modeling assumptions explicit. When verification fails, KernelArmor provides fine-grained, source-grounded feedback on unresolved safety obligations and potential defects, guiding targeted revisions to annotations or implementations within agentic code-generation loops.

We evaluated KernelArmor on three benchmark suites ( _∼_ 1,400 kernels) containing production-grade CUDA kernels, identifying potential safety bugs in **78.6%** of instances, and establishing memory and thread safety for **11.4%** . Compared with state-of-the-art memory and thread safety tools, KernelArmor achieved **100%** detection on the cuCatch memory safety suite (Tarek Ibn Ziad et al., 2023) and all in-scope data races in the cuHadron suite (Stephenson et al., 2026), with no false positives. Finally, integrating KernelArmor into an agentic optimization loop yielded verified kernels in all 77 trajectories while retaining **99%** of the geometric-mean speedup achieved without verification.

Overall, this paper makes the following contributions:

- We present KernelArmor, an end-to-end agentic system that combines reusable verification knowledge, iterative verifier feedback, and an annotation-integrity guard to establish memory and thread safety in production-grade CUDA programs.

- We extend the CUDA frontend, memory model, and synchronization semantics of VerCors (Blom et al., 2017), an SMT-based verifier, to support advanced CUDA features, including asynchronous copies, packed accesses, warp-scoped synchronization, dynamic shared memory, and library calls with explicit safety contracts.

- We outperform state-of-the-art memory and race detectors and enable verified agentic optimization in the loop while retaining 99% of the unconstrained geometric-mean speedup.

## 2 BACKGROUND & MOTIVATION

Modern CUDA kernels can contain subtle memory and concurrency bugs that escape off-the-shelf safety tools. In particular, input-dependent global-memory races and accesses beyond a tensor view’s logical bounds can evade tools whose checks cover only selected memory spaces or allocation-level bounds.

### 2.1 Safety Issues in Modern CUDA Kernels

Listing 1 shows an AI-optimized kernel with a global-memory race when cache_position = [0,0], batch = 1, and seq_len = max_seq_len = 2: corresponding threads in blocks 0 and 1 access the same packed BF16 cache entry. If block 0 reads and clears the entry before block 1 loads it, block 1 receives zeros, producing an incorrect gradient instead of the original cache value that the reference gathers for both sequence positions.

_Listing 1._ Duplicate cache positions causing a global-memory race.

KernelArmor exposes the overlapping addresses by inserting the following checked separation assertion immediately before the first cache load:

```
/*@ assert
\pointer_block_offset(grad_value_cache) + cache_lo
!= \pointer_block_offset(grad_value_cache)
+ (head * max_seq_len
+ cache_position[1 - blockIdx.x])
* kDim + pair;
@*/
```

The left-hand side denotes the current thread’s cache offset; the right-hand side denotes the corresponding thread’s offset in the other block. For thread 0 in either block, both sides evaluate to zero, so VerCors rejects the assertion with assertFailed:false. Together with the subsequent non-atomic stores and the absence of inter-block synchronization, this establishes a _global-memory race_ . These accesses are aligned and in bounds but their global-memory read–write conflict is not currently detected by off-the-shelf tools like Compute Sanitizer.

_Listing 2._ Vectorized bias loads for packed BF16 GELU.

Listing 2 shows an unchecked bias extent in a fused BF16 bias/GELU kernel, where each uint4 load consumes eight BF16 elements. For a one-element bias view, the first load reads seven elements beyond the tensor’s logical extent, allowing unrelated values from the backing allocation to enter the computation. The relevant VerCors annotation, which flags this issue, is:

This assertion requires all eight elements to lie within the view and fails for this input. If the view resides within a larger initialized allocation, the accesses remain within that allocation, so allocation checks performed by most off-the-shelf tools cannot detect the logical overread without additional region metadata.

### 2.2 VerCors Verification Tool

VerCors (Blom et al., 2017) is a deductive verifier for concurrent and parallel programs that can establish memory safety, data-race freedom, and functional correctness. It uses permission-based separation logic to specify program contracts, loop invariants, and memory-access permissions. VerCors translates annotated programs into Viper’s intermediate verification language (Müller et al., 2016) and checks them using Silicon, Viper’s symbolic-execution backend, which relies on the Z3 SMT solver (de Moura & Bjørner, 2008). A program contract consists of _preconditions_ , which state the properties and permissions required at entry, and _postconditions_ , which describe those guaranteed on return when the preconditions hold. For GPU kernels, permissions describe per-thread memory ownership and its transfer at synchronization points. In KernelArmor, VerCors uses the agent’s annotations to prove memory and thread safety under explicit preconditions and the supported CUDA model.

## 3 KERNELARMOR: END-TO-END AGENTIC SYSTEM FOR ESTABLISHING MEMORY & THREAD SAFETY

KernelArmor combines LLM-guided annotation generation with formal verification to assess the memory and thread safety of CUDA programs.

### 3.1 KernelArmor’s Agentic Verification Workflow

KernelArmor accepts CUDA code, along with any available host code, either as a .cu source file or within an agent-generated .json file. The input program is first scanned to ensure that all constructs are supported by KernelArmor, then preprocessed by the workflow’s frontend into a representation compatible with VerCors. KernelArmor then generates safety annotations, after which an _annotation-integrity guard_ ensures that only annotations have been added. The annotated CUDA program is then verified by VerCors, and if required, the annotations are iteratively refined using verifier feedback within a bounded number of attempts. Figure 1 illustrates this workflow. The workflow concludes with one of three outcomes: _verified_ , _potential bug_ , or _inconclusive_ . We will now describe each stage of the agentic workflow in detail.

**Scanning & Preprocessing** : KernelArmor’s deterministic (non-agentic) frontend parser, _cuda2vercors_ , first scans the input for unsupported constructs, then normalizes CUDA syntax and lowers supported operations, such as inline PTX loads and stores, to calls with explicit safety contracts. If any unsupported constructs are detected, the workflow stops and reports the need for additional preprocessing support, giving users the option to extend KernelArmor offline before rerunning verification.

**Knowledge-Guided Annotation Generation** : KernelArmor’s LLM proposes preconditions, postconditions, loop invariants, and synchronization annotations for the preprocessed program. The agent also examines host code (if available) and extracts launch metadata to relate kernel preconditions to caller-side allocations, input dimensions, and launch configurations. These preconditions capture the bounds, alignment, and memory permissions required for safe execution, while postconditions specify the permissions preserved on completion. Loop invariants track access permissions and index bounds across iterations, and synchronization annotations describe permission transfers between threads at barriers.

To support efficient generation of safety annotations, KernelArmor’s annotation agent is equipped with a reusable _CUDA Verification Handbook_ , which distills VerCors specification concepts into practical annotation patterns, examples, and diagnostic repair strategies. The goal here is to reuse established verification strategies rather than derive them from scratch for each program. Handbook material is included in the agent’s prompt to support _in-context learning_ , enabling the agent to adapt these strategies to the program’s memory accesses, thread ownership, and synchronization requirements. The handbook is updated only when a candidate that demonstrates a novel reusable annotation strategy not already in the handbook is successfully verified.

**Integrity Guardrail** : To ensure that LLM annotations leave the program unchanged, KernelArmor performs an integrity check which removes annotation comments from the candidate and preprocessed baseline, then checks that the resulting code is byte-for-byte identical.

**VerCors Verification** : Finally, the annotated program is checked by VerCors for memory and thread safety under the proposed contracts. On failure, the verifier diagnostic is used to guide annotation repair, and each revised proposal passes through the integrity guard before re-verification. This regeneration-verification loop is bounded by up to _K_ turns, and concludes with one of three outcomes: _verified_ if all required checks pass, _potential bug_ if validated safety evidence supports a finding, or _inconclusive_ otherwise.

### 3.2 Extending VerCors’ CUDA Frontend, Memory Model and Synchronization Semantics

We describe KernelArmor’s extensions to VerCors’ frontend, verification encodings, and permission model for optimized CUDA kernels.

**Specializing CUDA constructs**: CUDA kernels often use templates and compile-time constants to parameterize storage sizes and execution paths. KernelArmor first extends VerCors’ CUDA frontend to specialize supported templates and process associated constants, casts, and device helpers. For example, instantiating reduce<128> makes parameter-dependent array bounds and compile-time branch choices explicit before verification. Unsupported constructs are reported as frontend errors.

**Tracking asynchronous-copy completion**: Asynchronous copy (cp.async) transfers data from off-chip global memory to on-chip shared memory without blocking the issuing thread; an explicit wait establishes completion before that thread consumes the copied data. KernelArmor adds a pending-copy resource that holds the required buffer permissions until matching completion. Premature destination access or source modification then fails a permission check. Completing the wrong copy group or buffer pair fails to match the pending resource, preventing an unrelated wait from incorrectly authorizing buffer reuse.

**Checking warp-scoped synchronization**: Warp-scoped synchronization lets selected lanes within the same warp wait for one another before proceeding. KernelArmor extends VerCors with barriers restricted to the lanes selected by __syncwarp(mask) within the caller’s warp. Participating lanes must agree on the mask, and permission transfers remain within that group. An access relying on synchronization with another warp therefore fails its permission check. Supported shuffles similarly check lane participation and legal widths, leaving the exchanged values abstract.

**Modeling shared storage and thread-local state**: Threads within a CUDA block share dynamic shared memory, but each thread receives its own copy of kernel arguments. KernelArmor derives shared-array bounds from the launch-provided byte count and models modified or address-taken arguments as thread-local copies. Thus, 4 _n_ shared bytes provide space for _n_ floats, while input += stride updates only the calling thread’s cursor. Invalid allocation sizes fail size checks, and dereferences still require valid bounds and permissions.

**Preserving pointer arithmetic**: Pointer arithmetic involves advancing a given pointer in units of the pointed-to type. KernelArmor extends VerCors’ cast encoding to preserve the corresponding byte offsets: advancing a BF16 pointer by one moves two bytes, whereas advancing a uint4* by one moves sixteen bytes. Accesses through the cast pointer must still satisfy bounds and permission checks, preventing a change of type from hiding an invalid access to the underlying storage.

**Checking packed accesses**: Packed accesses read or write multiple adjacent elements through a single wider memory operation. KernelArmor lowers supported packed transactions into scalar accesses while retaining their original alignment requirements. For instance, a sixteen-byte uint4 load over BF16 storage requires eight readable elements and a sixteen-byte-aligned address. Insufficient bounds, missing permissions, or misalignment therefore remain proof failures after scalarization.

**Checking block-barrier participation and ownership**: A block barrier lets threads within a block wait for one another before accessing data produced by other threads. KernelArmor extends barrier encodings to check permission transfers and adds bounded convergence checks for supported device-helper expansions. For example, __syncthreads() may redistribute exclusive cell ownership into read shares, but reaching it only when threadIdx.x == 0 cannot establish participation across a multi-thread block. Subsequent accesses fail if the barrier contract does not provide the required permissions.

**Checking library-call requirements**: KernelArmor adds typed safety contracts for supported cuBLAS, cuBLASLt, CUTLASS, WMMA, and PTX operations. These contracts expose buffer extents, layouts, alignment, and access permissions. Undersized buffers, missing permissions, or prohibited output overlap fail the call’s preconditions. In the current version, the contract assumes the correctness of the external library implementation.

**Improving backend permission reasoning**: KernelArmor patches Silicon, Viper’s symbolic-execution verification backend (Müller et al., 2016), to improve permission selection and predicate matching while retaining the required permission checks.

Other extensions preserve supported atomic return values and exclusive slot ownership for unit-increment allocation counters, give bounded proof views for selected cluster accesses without changing block-barrier scopes, and preserve or synthesize quantifier triggers for ownership expressions.

_Figure 1._ **KernelArmor’s memory- and thread-safety verification workflow**. CUDA inputs are preprocessed for LLM-generated annotation insertion, while an integrity guard ensures byte-for-byte preservation of the preprocessed code after removing annotations. VerCors checks the annotated program and guides repair for up to _K_ turns, yielding a verified, potential-bug, or inconclusive outcome.

- **RQ2**: What are the overheads of KernelArmor in terms of runtime, token usage, and estimated inference costs?

- **RQ3**: How does KernelArmor compare with other state-of-the-art tools that detect CUDA memory and thread safety issues?

- **RQ4**: To what extent does the verification handbook improve KernelArmor’s verification success rate?

- **RQ5**: What is the impact of integrating KernelArmor into an agentic code-generation loop?

**Experimental Setup:** We ran KernelArmor on an Ubuntu server equipped with a 16-core Intel Xeon Gold 6444Y processor (32 hardware threads) and 247 GiB of system memory. We used GPT-6 Astra for all of the annotation generation and refinement experiments.

## 4 IMPLEMENTATION

We built our extended VerCors fork from source<sup>1</sup> and used the NeMo Agent Toolkit (NVIDIA, 2026) to orchestrate KernelArmor’s workflow. Our extensions comprise approximately 20.6 KLOC of net implementation changes, excluding tests, supporting CUDA 13.1. The preprocessing frontend and annotation agent are implemented in Python 3.13.12, while the VerCors extensions are primarily implemented in Scala 2.13.12.

## 5 EVALUATION

We evaluate KernelArmor along two dimensions: its ability to reason about memory and thread safety in CUDA code produced by agentic and non-agentic approaches, and the impact of integrating it into an agentic code-generation loop. Our experiments address the following research questions:

- **RQ1**: To what extent can KernelArmor reason about memory and thread safety in CUDA kernels that use advanced language and hardware features? What classes of memory and concurrency bugs can it identify?

> 1https://github.com/utwente-fmt/vercors

### 5.1 Establishing Memory & Thread Safety in Production-Grade CUDA Kernels

We evaluate KernelArmor on three suites totaling 740 instances and 1,370 CUDA kernels. In our experiments, an _instance_ denotes an individual implementation of a benchmark workload, including its associated host code and potentially multiple CUDA kernels.

**Evaluation Suite**. We first evaluate KernelArmor on **SOLExecBench** (Lin et al., 2026), with 64 instances across 46 problems (235 kernels), extracted from production and emerging AI workloads; an **Optimized CUDA Suite**, with 28 production-grade implementations (70 kernels) covering attention, normalization, convolution, and matrix operations; and **KernelBench** (Ouyang et al., 2025), with 648 generated instances across 1,065 kernels. Collectively, these implementations exercise advanced CUDA features including packed vector and alignment-sensitive BF16 accesses, inline PTX, shared-memory tiling and synchronization, warplevel reductions, atomics, template specialization, WMMA Tensor Core operations, and asynchronous global-to-shared transfers (cp.async). Their execution paths also include FP8/NVFP4 processing, CUDA Graphs, thread-block cluster launches, and cuBLAS/cuBLASLt calls.

**Verification Outcomes**. Table 1 illustrates KernelArmor’s

_Figure 2._ **CUDA features represented in our evaluation suites**. Bars count instances containing each feature across all three suites.

verification outcomes across all three evaluation suites. Overall, KernelArmor is able to fully establish memory and thread safety for 84 instances, reports potential findings in 582, and is inconclusive on 74. The high rate of potential bugs highlights the prevalence of safety issues in agent-generated kernels. In each potential bug case, KernelArmor returns a counterexample that triggers the bug. One observation is that these potential bugs also occur in relatively simple workloads (82% in _activation_ workloads). These implementations rely on input-dependent indexing and launch-grid arithmetic, which often lead to overflows and alignment mismatches. Matrix and fused-GEMM workloads account for 75% of KernelBench’s inconclusive outcomes, highlighting some of the library-modeling limitations in KernelArmor.

**Classification of Bugs**. A deeper dive into the 582 potential bug instances identified by KernelArmor reveals that integer overflow (311; 53.4%) and misaligned accesses (175; 30.1%) dominate, together accounting for 83.5% of primary findings (Fig. 3). The remaining findings concern null accesses, invalid pointer formations and memory races. These overflow and alignment issues mostly occur due to unchecked arithmetic such as index calculations, dimension products leading to overflow before division/widening, or insufficient packed-access assumptions whose alignment requirements are not guaranteed by the underlying storage. This highlights a recurring gap between the inputs accepted by wrappers and the assumptions required by optimized implementations in modern agentic code-generation systems.

<mark>1</mark> **<mark>**global** void</mark>** <mark>maxpool2d_kernel(..) { 2</mark> **<mark>const</mark>** <mark>int64_t total = (int64_t)B * C * OH * OW; 3</mark> _<mark>// ...</mark>_

_Table 1._ KernelArmor verification outcomes across 740 instances containing 1,370 CUDA kernel definitions. Verified<sup>_∗_</sup> denotes successful verification under stated kernel/library <u>preconditions.</u>

| Domain                   | Instances | Verified<sup>_∗_</sup> | Potential Bug | Inconclusive |
| ------------------------ | --------- | ---------------------- | ------------- | ------------ |
| L1 (Single Operations)   | 25        | 6                      | 14            | 5            |
| L2 (Fused Operations)    | 20        | 2                      | 14            | 4            |
| Quantization             | 3         | 1                      | 1             | 1            |
| FlashInfer-Bench         | 16        | 2                      | 10            | 4            |
| **Subtotal**             | **64**    | **11**                 | **39**        | **14**       |
| Workload                 | Instances | Verified               | Potential Bug | Inconclusive |
| Attention / transformers | 9         | 9                      | 0             | 0            |
| Norm. / modulation       | 8         | 5                      | 3             | 0            |
| Convolution              | 2         | 2                      | 0             | 0            |
| MLP / MoE                | 4         | 4                      | 0             | 0            |
| State-space models       | 3         | 3                      | 0             | 0            |
| GEMM                     | 1         | 1                      | 0             | 0            |
| Quantum simulation       | 1         | 1                      | 0             | 0            |
| **Subtotal**             | **28**    | **25**                 | **3**         | **0**        |
| Workload                 | Instances | Verified               | Potential Bug | Inconclusive |
| GEMM / GEMV              | 103       | 8                      | 64            | 31           |
| Activations              | 112       | 19                     | 92            | 1            |
| Norm. / softmax          | 167       | 6                      | 151           | 10           |
| Pooling                  | 54        | 0                      | 54            | 0            |
| Reductions / scans       | 108       | 9                      | 95            | 4            |
| Fused GEMM               | 104       | 6                      | 84            | 14           |
| **Subtotal**             | **648**   | **48**                 | **540**       | **60**       |

ration _b_ = 65536, _C_ = 32768, and _c_ = 0, for which the intermediate product exceeds the signed 32-bit range.

_Figure 3._ **KernelArmor bug classification across SOLExecBench, Optimized CUDA, and KernelBench suites**. Each of the 582 instances with potential findings contributes to one primary category.

_Listing 3._ 64-bit cast applied too late: MaxPool2D

### 5.2 KernelArmor’s Overheads & Cost Analysis

For instance, Listing 3 shows a subtle example where a 64-bit cast masks an overflow risk: the pointer-offset expression b * C + c is evaluated in 32-bit arithmetic before conversion, potentially overflowing for large tensor dimensions. For this finding, KernelArmor reports the configu-

**Timing Overheads**. Table 2 breaks down KernelArmor’s analysis overhead, showing that annotation and verification dominate preprocessing. Verification accounts for more than half of their combined time—57% on SOL-ExecBench and 52% on KernelBench. This is expected because each annotation-refinement iteration requires translating the annotated CUDA and its obligations through VerCors.

Note that KernelArmor requires more turns on KernelBench cases than on SOL-ExecBench (5.35 versus 3.92), despite the latter having approximately 4.9 _×_ as many LOC per case. This is largely driven by 60 unproved KernelBench cases that exhaust the 12-turn repair budget.

**Tokens & Estimated Cost**. Table 3 estimates an average model cost of $3.58 per instance and $2.26 per kernel, including recorded annotation and repair requests. This suggests relatively modest inference costs for establishing safety in production-grade kernels.

### 5.3 Comparison with state-of-the-art tools

To evaluate KernelArmor’s effectiveness in detecting memory and thread safety violations, we compare it against state-of-the-art tools on previously published benchmark suites.

**Comparison with State-of-the-art Memory Safety Tools**: Table 4 compares the memory safety coverage provided by KernelArmor against four state-of-the-art GPU dynamic memory safety tools including NVIDIA’s Compute Sanitizer memcheck (NVI, 2022), GMOD (Di et al., 2018), GPUShield (Lee et al., 2022), and cuCatch (Tarek Ibn Ziad et al., 2023) using the cuCatch benchmark suite (Tarek Ibn Ziad et al., 2023). Our experiments show that KernelArmor identified 100% of the memory safety bugs in the benchmark suite compared to 35.7%, 14.3%, 42.9%, and 71.4% for Compute Sanitizer, GMOD, GPUShield, and cuCatch respectively. The lower coverage rates in these tools reflect limitations in detecting different classes of memory errors: Compute Sanitizer missed non-adjacent buffer overflows, while cuCatch, despite addressing some of these cases, still missed intra-allocation out-of-bounds accesses. On the other hand, KernelArmor not only correctly identified all memory safety errors in the benchmark but also identified a bug in the benchmark suite that makes a potential out-of-bounds access unreachable.

**Comparison with State-of-the-art Race Detectors**: We compared KernelArmor’s race detection coverage against state-of-the-art dynamic race detectors for GPUs, including iGUARD (Kamath & Basu, 2021), NVIDIA’s Compute Sanitizer Racecheck (NVI, 2022), and the more recent SuperCollider tool (Stephenson et al., 2026). Table 5 shows the results of our study on cuHadron (Stephenson et al., 2026), a GPU race detection benchmark designed to evaluate the coverage of GPU race detection tools on modern GPU features, including asynchronous memory copies.

Unlike the dynamic detectors, which execute the benchmark programs to observe races, KernelArmor analyzes kernels statically. It detects races in all 14 tests within its kernel-level analysis scope and correctly verifies all four race-free control tests. The remaining nine race tests involve interactions across streams, CPUs and GPUs, or multiple GPUs, which exceed its current analysis scope.<sup>2</sup> Nevertheless, KernelArmor identifies additional potential memory-safety issues: signed integer overflows in three of these tests, demonstrating useful diagnostic coverage even where the intended race cannot be analyzed.

Across all 23 race-positive tests, KernelArmor shows 61% coverage on the entire test suite, as compared to 4%, 39%, and 87% for iGUARD, Compute Sanitizer and SuperCollider respectively, and 100% coverage on in-scope tests with zero false positives. Within its scope, KernelArmor detects all 14 races, including those involving asynchronous memory copies, without executing the benchmark programs, and produces no false positives on the four race-free controls.

**Comparison with other agentic methods**: Finally, we compare KernelArmor with ProofWright (Chatterjee et al., 2025), a closely related agentic formal verification framework that also establishes memory and thread safety for CUDA kernels. We evaluated KernelArmor on the 100 Claude-4-Sonnet legacy implementations of KernelBench Level 1 problems used in ProofWright’s evaluation. These implementations primarily rely on simple CUDA constructs, including shared memory accesses, affine thread and block indexing and block-level synchronization.

Table 6 summarizes the results of our study. On the legacy KernelBench corpus, KernelArmor establishes memory- and thread-safety guarantees for 89% of the kernels, compared with ProofWright’s 74%. Additionally, KernelArmor identifies 10 potential overflow bugs supported by concrete counter-examples. In contrast, none of the 1,370 kernels in KernelArmor’s expanded benchmark corpus is supported by ProofWright, as they rely on advanced CUDA features that fall outside its supported verification scope.

### 5.4 Ablation Study: Impact of KernelArmor’s Verification Handbook

We evaluate the contribution of KernelArmor’s Verification Handbook using six randomly selected cases from our benchmark suites. For each case, we compare a handbook-enabled run against an ablated run that removes the handbook from the model’s reference context. Both conditions use the same source input, model, verifier settings, and budget of 16 model turns.

Table 7 shows that KernelArmor verifies three of six cases with the handbook, compared with two without it. Among cases verified in both conditions, removing the handbook increases model turns from 6 to 12 for Irregular Matmul

> 2This reflects the current implementation’s supported scope, rather than an inherent limitation of the technique.

_Table 2._ Timing analysis of different phases of KernelArmor’s agentic workflow

|               | Avg. preprocessing (sec) |              | Avg. verification (sec) |              | Avg. annotation (sec) |              | Avg. turns (limit = 12) |              |
| ------------- | ------------------------ | ------------ | ----------------------- | ------------ | --------------------- | ------------ | ----------------------- | ------------ |
|               | Per kernel               | Per Instance | Per kernel              | Per Instance | Per kernel            | Per Instance | Per kernel              | Per Instance |
| SOL-ExecBench | 0.78                     | 2.76         | 111.12                  | 393.38       | 82.21                 | 291.01       | 1.11                    | 3.92         |
| KernelBench   | 0.22                     | 0.34         | 456.56                  | 740.16       | 424.81                | 688.68       | 3.30                    | 5.35         |

_Table 3._ KernelArmor’s estimated average token usage and model cost, based on estimated input tokens, recorded output tokens, and GPT-6 Astra Standard API pricing.

| Avg tokens/instance | Avg tokens/kernel | Avg price/instance | Avg price/kernel |
| ------------------- | ----------------- | ------------------ | ---------------- |
| ≈290,114            | ≈183,011          | ≈$3.58             | ≈$2.26           |

and from 7 to 8 for ArgminReduction. These experiments show that the Verification Handbook is essential both for convergence and for correctness of KernelArmor.

### 5.5 Integrating KernelArmor into an Agentic Optimization Loop

**Loop setup**: We place KernelArmor inside an agentic CUDA optimization loop (Figure 4) in which a coding agent (Claude Opus 4.8) replaces a PyTorch operator with a CUDA kernel and improves it over eight rounds. We compare two arms on 11 KernelBench (Ouyang et al., 2025) tasks (Table 8), with seven independent runs (trajectories) per task and arm. Each trajectory starts from scratch, and trajectories differ only through the agent’s sampling. The _unconstrained_ arm keeps the fastest correct kernel. In the _gated_ arm, every correct candidate that would become the new best is first verified by KernelArmor, and only a _verified_ kernel is accepted. The agent receives KernelArmor’s verdict as feedback: the failing obligation and its source location for a potential bug, the fact that no proof was found for an inconclusive result, and the verifier’s explanation when a construct is unsupported. The gated prompt asks for kernels that are safe on every input the host wrapper accepts. Each trajectory has a 6-hour budget. Kernels run on an NVIDIA A40 (48 GB, driver 590.48.01, CUDA 13.1) with clocks locked at 1410 MHz. We select each trajectory’s best kernel by its in-loop time and report its speedup over the PyTorch reference from a separate benchmark run.

**Speed and safety**: Across all 77 trajectories, the gated arm’s geometric-mean speedup is 0.99 _×_ that of the unconstrained arm, and every accepted gated kernel is verified (Table 8). Per task, the gated median is within 7% of the unconstrained median, and the largest gap is MaxPool. The unconstrained arm, by contrast, ends with a verified kernel in only 12 of its 77 trajectories, all on ReLU, GELU, and one Gemm+GroupNorm+Hardtanh trajectory. The findings on its best kernels are signed-integer overflow at sizes near

_Figure 4._ The gated optimization loop. Each round, the agent’s kernel is compiled, checked against the PyTorch reference, and timed. A correct kernel that would become the new best is accepted only if KernelArmor verifies it, and the verdict returns to the agent as feedback. The unconstrained arm accepts it directly.

INT_MAX (for example, N*C in GroupNorm and launch-grid ceiling divisions in MaxPool), float4 misalignment on offset tensor views, missing output-size checks, pointers formed outside their allocation, and an out-of-bounds shared-memory write at batch size 257 in LayerNorm. None of them triggers on the benchmark shapes, so testing on those shapes cannot expose them.

**Post-hoc filtering**: A fair question is whether it suffices to run the unconstrained loop and keep only its verified kernels afterwards. Doing so leaves a kernel in just 31 of 77 trajectories, and these are often slow early-round kernels: 0.16 _×_ for cumsum and 1.74 _×_ for LayerNorm against 8.3 _×_ in the loop. With KernelArmor in the loop, the agent instead fixes the reported defects and keeps optimizing. The fixes we observe, such as 64-bit or bounded ceiling divisions, a scalar fallback for misaligned float4 views, and an overlap check between input and output, cost no measurable speed. For example, KernelArmor rejected a 6.4 _×_ Gemm+GroupNorm+Hardtanh kernel because B * G overflows a signed integer at _B_ = 2<sup>27</sup>. The agent’s next round kept the cuBLAS-based design and was verified. Verification therefore pays off inside the loop, where its feedback steers the search, not after it.

**Verifier capacity**: Gating is not free, however. The gated arm loses speed mainly when KernelArmor cannot decide a fast candidate. In 13 of the 77 trajectories, the gate rejected a candidate more than 1% faster than the kernel the trajectory ended with: in 7 of them the fastest such candidate was inconclusive, in 4 it had a potential bug, and in 2 it used an unsupported library configuration. Verification also costs time: a single KernelArmor run takes a median of 12

_Table 4._ KernelArmor’s memory-safety comparison with state-of-the-art memory safety tools on cuCatch’s benchmark suite. KernelArmor achieved 100% detection rate; * indicates we used these tools’ published numbers (Tarek Ibn Ziad et al., 2023).

| Category              | Description                       | Compute Sanitizer | GMOD∗        | GPUShield∗    | cuCatch       | KernelArmor  |
| --------------------- | --------------------------------- | ----------------- | ------------ | ------------- | ------------- | ------------ |
| Temporal safety       | Lifetime and deallocation errors. | 8/12              | 4/12         | 4/12          | 10/12         | 12/12        |
| Spatial heap          | OOB accesses to heap objects.     | 4/16              | 4/16         | 8/16          | 8/16          | 16/16        |
| Spatial stack         | OOB accesses to stack objects.    | 4/16              | 0/16         | 12/16         | 12/16         | 16/16        |
| Spatial shared memory | OOB accesses to shared objects.   | 4/12              | 0/12         | 0/12          | 10/12         | 12/12        |
| Detection rate        |                                   | 20/56 (35.7%)     | 8/56 (14.3%) | 24/56 (42.9%) | 40/56 (71.4%) | 56/56 (100%) |

_Table 5._ KernelArmor compared with state-of-the-art race detectors on cuHadron suite. _In-scope_ races occur between threads of a single kernel launch, including asynchronous copies issued by that kernel; _out-of-scope_ races involve another kernel, a host-issued copy, another GPU or the CPU. Each cell gives planted races detected out of races in the category. ▲ counts tests where KernelArmor detected a different, non-race, memory safety error (signed integer overflow) in the benchmark. For the false-positive controls, the cell gives race-free tests incorrectly flagged. * indicates we used these tools’ published numbers (Stephenson et al., 2026).

| Scope                                                                   | Category        | Description                      | iGUARD∗ | Compute Sanitizer | SuperCollider | KernelArmor |
| ----------------------------------------------------------------------- | --------------- | -------------------------------- | ------- | ----------------- | ------------- | ----------- |
| In scope                                                                | Inter-subwarp   | Divergent threads within a warp  | 0/2     | 2/2               | 2/2           | 2/2         |
| In scope                                                                | Async memcpy    | cp.async(.bulk) accesses         | 0/9     | 5/9               | 8/9           | 9/9         |
| In scope                                                                | CGA             | Distributed SMEM Accesses        | 0/2     | 2/2               | 2/2           | 2/2         |
| In scope                                                                | Inter-wave      | Thread blocks in different waves | 1/1     | 0/1               | 1/1           | 1/1         |
| In scope                                                                | Subtotal        |                                  | 1/14    | 9/14              | 13/14         | 14/14       |
| Out of scope                                                            | Inter-kernel    | Kernels on different streams     | 0/2     | 0/2               | 2/2           | 0/2         |
| Out of scope                                                            | cudaMemcpyAsync | Async copies vs. kernels         | 0/2     | 0/2               | 1/2           | 0/2 (+1▲)   |
| Out of scope                                                            | Inter-GPU       | Multiple GPUs on unified memory  | 0/2     | 0/2               | 2/2           | 0/2         |
| Out of scope                                                            | CPU–GPU         | CPU and GPU on unified memory    | 0/3     | 0/3               | 2/3           | 0/3 (+2▲)   |
| Out of scope                                                            | Subtotal        |                                  | 0/9     | 0/9               | 7/9           | 0/9 (+3▲)   |
| Total races                                                             |                 |                                  | 1/23    | 9/23              | 20/23         | 14/23 (+3▲) |
| False positives (race-free: threads access different bytes of one word) |                 |                                  | 2/4     | 0/4               | 0/4           | 0/4         |

minutes, and the median gated trajectory spends 1.45 h in KernelArmor across all its rounds (at most 5.3 h). Across the 341 verification runs, 243 ended _verified_, 63 _potential bug_, 28 _inconclusive_, 5 unsupported, and 2 errored. In exchange for 1% of geometric-mean speed, every gated kernel comes with a memory- and thread-safety proof.

**Library contracts**: In our initial experiments on the two GEMM tasks, we noticed that the gated agent incorrectly abandoned cuBLAS, assuming the verifier could not reason about library calls. It reached only 2.2–2.6 _×_, against 19–21 _×_ unconstrained. We therefore added one prompt sentence stating that cuBLAS calls are checked against library contracts (§3). All 14 trajectories then ended with a verified kernel that calls cuBLAS for the GEMM and fuses the epilogue, at 21.5 _×_. Similarly, when the feedback for an unsupported construct named only the blocker class, the agent abandoned a 6.6 _×_ cuBLAS kernel. Once KernelArmor explained the unsupported call, the agent switched to a supported one instead. An in-the-loop verifier must therefore tell the agent what it can check and why it rejects a candidate, not only whether the candidate passed.

## 6 RELATED WORK

**LLM-assisted deductive verification.** AutoVerus and dafny-annotator use language models to supply proof annotations and verifier feedback to guide subsequent attempts (Yang et al., 2025; Poesia et al., 2024). ESBMC-AI uses bounded-model-checking counterexamples to guide repairs to vulnerable C programs (Tihanyi et al., 2023). ProofWright applies this approach to CUDA, using a VerCors knowledge base and an evolving annotation guide for safety proofs, together with Rocq-based reasoning for selected semantic checks (Chatterjee et al., 2025). KernelArmor builds on this agentic verification methodology and addresses the CUDA-modeling limitations that constrain its application to optimized kernels. Its contributions include the extended safety model, annotation-only integrity checks against the preprocessed program, and diagnostics that distinguish validated safety findings from unresolved proofs and unsupported constructs. The annotation guard preserves the proof target; the resulting safety guarantee remains conditional on the stated contracts and modeling assumptions.

_Table 6._ Verification outcomes for ProofWright and KernelArmor on legacy and expanded CUDA benchmark suites.

| Benchmark corpus                             | Tool        | Verified | Potential bug | Inconclusive | Unsupported |
| -------------------------------------------- | ----------- | -------- | ------------- | ------------ | ----------- |
| Legacy KernelBench Problems (100 kernels)    | ProofWright | 74%      | N/A           | 24%          | 2%          |
|                                              | KernelArmor | 89%      | 10%           | 1%           | 0%          |
| SOL-ExecBench + KernelBench + optimized CUDA | ProofWright | 0%       | N/A           | 0%           | 100%        |
| (1,370 kernels)                              | KernelArmor | 11.4%    | 78.6%         | 6.6%         | 3.4%        |

_Table 7._ Verification handbook ablation study for KernelArmor on six randomly selected kernels, with a limit of 16 turns per kernel.

| Task                       | With handbook Outcome | With handbook Turns | Without handbook Outcome | Without handbook Turns |
| -------------------------- | --------------------- | ------------------- | ------------------------ | ---------------------- |
| LatentKV                   | Potential bug         | 3                   | Exhausted                | 16                     |
| SOL RMSNorm H1536          | Potential bug         | 7                   | Potential bug            | 8                      |
| KB Upper Triangular Matmul | Potential bug         | 3                   | Exhausted                | 16                     |
| KB Irregular Matmul        | Verified              | 6                   | Verified                 | 12                     |
| KB MatmulLargeK            | Verified              | 7                   | Potential bug            | 13                     |
| KB ArgminReduction         | Verified              | 7                   | Verified                 | 8                      |
| Verified cases             | 3/6                   |                     | 2/6                      |                        |

**Verified GPU programming and numerical correctness.** Kuiper uses F*/Pulse to construct safe, functionally verified GPU programs (Martínez et al., 2026); KuiperBench applies this approach to agent-written implementations of all 100 KernelBench Level 1 tasks (Martínez & Sorensen, 2026). Browne et al. combine Float32 equivalence proofs in Lean with VerCors safety verification (Browne et al., 2026). KernelArmor focuses on memory and thread safety of existing CUDA implementations under explicit contracts, leaving numerical equivalence as a complementary objective.

_Table 8._ Median best-kernel speedup over PyTorch across seven trajectories per arm. _Ratio_ is the geometric mean of gated over unconstrained speedups. _Safe_ counts unconstrained best kernels that KernelArmor verifies. All gated best kernels are verified.

| Task                    | Unconstr. | Gated    | Ratio | Safe  |
| ----------------------- | --------- | -------- | ----- | ----- |
| ReLU                    | 1.04_×_   | 1.04_×_  | 0.99  | 6/7   |
| LogSoftmax              | 1.28_×_   | 1.27_×_  | 0.90  | 0/7   |
| GroupNorm               | 1.00_×_   | 1.00_×_  | 0.99  | 0/7   |
| LayerNorm               | 8.31_×_   | 8.28_×_  | 0.98  | 0/7   |
| MaxPool 2D              | 2.81_×_   | 2.62_×_  | 0.89  | 0/7   |
| Matrix-vector           | 1.54_×_   | 1.58_×_  | 1.00  | 0/7   |
| Argmax                  | 0.91_×_   | 0.89_×_  | 0.96  | 0/7   |
| GELU                    | 9.30_×_   | 9.30_×_  | 1.00  | 5/7   |
| cumsum                  | 1.18_×_   | 1.17_×_  | 0.99  | 0/7   |
| Gemm+GroupNorm+Hardtanh | 18.86_×_  | 21.50_×_ | 1.13  | 1/7   |
| Gemm+Add+ReLU           | 21.16_×_  | 21.53_×_ | 1.06  | 0/7   |
| All (77 trajectories)   |           |          | 0.99  | 12/77 |

**Static GPU safety analysis.** GPUVerify reduces race- and barrier-divergence checking to sequential verification (Betts et al., 2012); its documented default configuration does not check array bounds (Multicore Programming Group, Imperial College London). Faial infers access-memory protocols for compositional race analysis without user-supplied loop invariants (Cogumbreiro et al., 2021). GKLEE uses concolic execution for verification and test generation (Li et al., 2012), and ESBMC-GPU explores CUDA behaviors through SMT-based context-bounded model checking (Monteiro et al., 2018b). More recently, SCuBA relates host-side allocation to device-side accesses and tracks logical allocation partitions to detect input-dependent and intra-allocation bounds errors (Ghosh et al., 2026). KernelArmor shares the goal of detecting errors beyond the tested input distribution and extends VerCors’ separation-logic approach (Blom et al., 2014; 2017), combining bounds and alignment checks with permission-based concurrency reasoning.

**Dynamic safety checking and fuzzing.** Compute Sanitizer, cuCatch, iGUARD, and SuperCollider detect memory errors or races at runtime (NVI, 2022; Tarek Ibn Ziad et al., 2023; Kamath & Basu, 2021; Stephenson et al., 2026). cuFuzz expands input exploration through host/device coverage, but its coverage signatures do not distinguish thread interleavings (Tarek Ibn Ziad & Kozyrakis, 2026). These tools depend on exercised inputs and schedules; KernelArmor complements them with deductive safety guarantees under explicit contracts and its supported CUDA model.

## 7 CONCLUSION

This paper presents KernelArmor, which combines agent-generated annotations with an extended SMT Verifier to establish memory and thread safety for optimized CUDA kernels under explicit contracts. It outperforms the evaluated state-of-the-art tools on cuCatch and in-scope cuHadron tests. Integrated into an agentic optimization loop, it produces verified kernels in all trajectories while retaining 99% of the unconstrained geometric-mean speedup.

## REFERENCES

- Betts, A., Chong, N., Donaldson, A. F., Qadeer, S., and Thomson, P. GPUVerify: A verifier for GPU kernels. In _Proceedings of the ACM International Conference on Object Oriented Programming Systems Languages and Applications_. ACM, 2012. URL https://www.doc.ic.ac.uk/~afd/papers/2012/OOPSLA.pdf.

- Blom, S., Huisman, M., and Mihelˇci´c, M. Specification and verification of GPGPU programs. _Science of Computer Programming_, 95(Part 3):376–388, 2014. doi: 10.1016/j.scico.2014.03.013.

- Blom, S., Darabi, S., Huisman, M., and Oortwijn, W. The VerCors tool set: Verification of parallel and concurrent software. In _Integrated Formal Methods_, pp. 102–110. Springer, 2017. doi: 10.1007/978-3-319-66845-1_7.

- Brodsky, J., Kumar, D., Kashmira, S., Danatanarayana, J., Mars, J., Flautner, K., and Tang, L. Kernel Forge: An agent harness for LLM-based generation and optimization of CUDA kernels, 2026. URL https://arxiv.org/abs/2607.24762.

- Browne, A., Lee, E., and Salvi, C. Proving LLM-generated GPU kernels correct and safe: Floating-point verification in Lean and VerCors, 2026. URL https://arxiv.org/abs/2610.24548.

- Chatterjee, B., Zagieboylo, D., Damani, S., Hari, S., and Kozyrakis, C. ProofWright: Towards agentic formal verification of CUDA, 2025. URL https://arxiv.org/abs/2511.12294v2. Version 2, revised March 2026.

- Chen, F. and Stratton, J. Artificial intelligence in the firm: Bottlenecks in software production, August 2026. URL https://fion.ac/jellyfish.pdf. Working paper.

- Cogumbreiro, T., Lange, J., Rong, D. L. Z., and Zicarelli, H. Checking data-race freedom of GPU kernels, compositionally. In _Computer Aided Verification_, volume 12759 of _Lecture Notes in Computer Science_, pp. 403–426. Springer, 2021. doi: 10.1007/978-3-030-81685-8_19.

- Cordeiro, L., Fischer, B., and Marques-Silva, J. SMT-based bounded model checking for embedded ANSI-C software. _IEEE Transactions on Software Engineering_, 38(4):957–974, 2012. doi: 10.1109/TSE.2011.59.

- Costa, F., Castes, C., Bourgeat, T., and Mirhoseini, A. AI as a compiler: Compiling Triton kernels without the Triton compiler, 2026. URL https://arxiv.org/abs/2609.36800.

- Dai, W., Wu, H., Yu, Q., Gao, H.-a., Li, J., Jiang, C., Lou, W., Song, Y., Yu, H., Chen, J., Ma, W.-Y., Zhang, Y.-Q., Liu, J., Wang, M., Liu, X., and Zhou, H. CUDA Agent: Large-scale agentic RL for high-performance CUDA kernel generation, 2026. URL https://arxiv.org/abs/2602.24286.

- de Moura, L. and Bjørner, N. Z3: An efficient SMT solver. In _Tools and Algorithms for the Construction and Analysis of Systems (TACAS)_, volume 4963 of _Lecture Notes in Computer Science_, pp. 337–340. Springer, 2008. doi: 10.1007/978-3-540-78800-3_24.

- Di, B., Sun, J., Li, D., Chen, H., and Quan, Z. GMOD: A dynamic GPU memory overflow detector. In _Proceedings of the 27th International Conference on Parallel Architectures and Compilation Techniques_, PACT ’18. ACM, 2018. doi: 10.1145/3243176.3243194. URL https://doi.org/10.1145/3243176.3243194.

- Driscoll, B., Dubey, K., Wei, A., Kayal, N., Sharma, R., and Aiken, A. Equivalence checking of ML GPU kernels, 2026. URL https://arxiv.org/abs/2511.12638v3. Version 3, revised August 2026.

- Gargary, A. V., Martínez, G., Burckhardt, S., Ebner, G., Jangda, A., Musuvathi, M., and Sorensen, T. RESOLVE: Language-agnostic validation of GPU kernels through testing, reduction, and proof, 2026. URL https://arxiv.org/abs/2610.05683.

- Geng, J. and Neubig, G. Effective strategies for asynchronous software engineering agents, 2026. URL https://arxiv.org/abs/2603.21489.

- Ghosh, A., Nayak, A., Shyam, D. R. T., and Basu, A. Chasing elusive memory bugs in GPU programs, 2026. URL https://arxiv.org/abs/2601.21552.

- Kamath, A. K. and Basu, A. iGUARD: In-GPU advanced race detection. In _Proceedings of the ACM SIGOPS 28th Symposium on Operating Systems Principles_, SOSP ’21, pp. 49–65. ACM, 2021. doi: 10.1145/3477132.3483545. URL https://doi.org/10.1145/3477132.3483545.

- Lattuada, A., Hance, T., Cho, C., Brun, M., Subasinghe, I., Zhou, Y., Howell, J., Parno, B., and Hawblitzel, C. Verus: Verifying Rust programs using linear ghost types. _Proceedings of the ACM on Programming Languages_, 7(OOPSLA1), 2023. doi: 10.1145/3586037.

- Lee, J., Kim, Y., Cao, J., Kim, E., Lee, J., and Kim, H. Securing GPU via region-based bounds checking. In _Proceedings of the 49th Annual International Symposium on Computer Architecture_, ISCA ’22, pp. 27–41. ACM, 2022. doi: 10.1145/3470496.3527420. URL https://doi.org/10.1145/3470496.3527420.

- Li, G., Li, P., Sawaya, G., Gopalakrishnan, G., Ghosh, I., and Rajan, S. P. GKLEE: Concolic verification and test generation for GPUs. In _Proceedings of the 17th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming_, pp. 215–224. ACM, 2012. doi: 10.1145/2145816.2145844.

- Lin, E., Modi, S., Hari, S. K. S., Huang, Q., Ye, Z., Qin, N., Zhou, F., Zhang, Y., Wang, J., Damani, S., Peri, D., Xie, O., Kane, A., Maor, M., Behar, M., Cao, T., Mehta, R., Singh, V., Mailthody, V. S., Chen, T., Ye, Z., Chen, H., Chen, T., Grover, V., Chen, W., Liu, W., Chung, E., Ceze, L., Bringmann, R., Zeller, C., Lightstone, M., Kozyrakis, C., and Shi, H. SOL-ExecBench: Speed-of-light benchmarking for real-world GPU kernels against hardware limits, 2026. URL https://arxiv.org/abs/2603.19173.

- Liu, J., Xia, C. S., Wang, Y., and Zhang, L. Is your code generated by ChatGPT really correct? rigorous evaluation of large language models for code generation, 2023. URL https://arxiv.org/abs/2305.01210.

- Martínez, G. and Sorensen, T. The next frontier for AI-generated kernels: Correctness. In _PAgE 2026_. ACM, 2026. doi: 10.1145/3819802.3820580. URL https://doi.org/10.1145/3819802.3820580.

- Martínez, G., Köpcke, B., Fiala, J., Ebner, G., Ramananandro, T., Steuwer, M., Sorensen, T., and Swamy, N. Kuiper: Correct and efficient GPU programming with dependent types and separation logic. _Proceedings of the ACM on Programming Languages_, 10(PLDI), 2026. doi: 10.1145/3808280.

- Monteiro, F. R., Alves, E. H. d. S., Silva, I. S., Ismail, H. I., Cordeiro, L. C., and de Lima Filho, E. B. ESBMC-GPU: A context-bounded model checking tool to verify CUDA programs. _Science of Computer Programming_, 152:63–69, 2018a. doi: 10.1016/j.scico.2017.09.005.

- Monteiro, F. R., da S. Alves, E. H., Silva, I. S., Ismail, H. I., Cordeiro, L. C., and de Lima Filho, E. B. ESBMC-GPU: A context-bounded model checking tool to verify CUDA programs. _Science of Computer Programming_, 152:63–69, 2018b. doi: 10.1016/j.scico.2017.09.005. URL https://ssvlab.github.io/lucasccordeiro/papers/jscp2017.pdf.

- Müller, P., Schwerhoff, M., and Summers, A. J. Viper: A verification infrastructure for permission-based reasoning. In _Verification, Model Checking, and Abstract Interpretation (VMCAI)_, volume 9583 of _Lecture Notes in Computer Science_, pp. 41–62. Springer, 2016. doi: 10.1007/978-3-662-49122-5_2. URL https://pmpub.inf.ethz.ch/publications/MuellerSchwerhoffSummers16.pdf.

- Multicore Programming Group, Imperial College London. Limitations — GPUVerify documentation. URL https://fastpl.doc.ic.ac.uk/tools/GPUVerify/docs/limitations.html. Accessed October 30, 2026.

- _Compute Sanitizer User Manual_. NVIDIA, 2022. URL https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html. Accessed October 25, 2026.

- NVIDIA. Nvidia nemo agent toolkit, 2026. URL https:https://docs.nvidia.com/nemo/agent-toolkit/latest/index.html. Version 1.8; accessed 2026-10-22.

- Ouyang, A., Guo, S., Arora, S., Zhang, A. L., Hu, W., Ré, C., and Mirhoseini, A. KernelBench: Can LLMs write efficient GPU kernels? In _International Conference on Machine Learning (ICML)_, 2025. URL https://arxiv.org/abs/2502.10517.

- Poesia, G., Loughridge, C., and Amin, N. dafny-annotator: AI-assisted verification of Dafny programs, 2024. URL https://arxiv.org/abs/2411.15143.

- Stephenson, M., Damani, S., Tarek Ibn Ziad, M., Ladram, A., and Garland, M. SuperCollider: Scalable and effective data race detection for CUDA. _Proceedings of the ACM on Programming Languages_, 10(PLDI), 2026. doi: 10.1145/3808339. URL https://doi.org/10.1145/3808339.

- Tarek Ibn Ziad, M. and Kozyrakis, C. Hunting CUDA bugs at scale with cuFuzz. _Proceedings of the ACM on Programming Languages_, 10(OOPSLA1), 2026. doi: 10.1145/3798231. URL https://arxiv.org/abs/2603.12485.

- Tarek Ibn Ziad, M., Damani, S., Jaleel, A., Keckler, S. W., and Stephenson, M. cuCatch: A debugging tool for efficiently catching memory safety violations in CUDA applications. _Proceedings of the ACM on Programming Languages_, 7(PLDI), 2023. doi: 10.1145/3591225. URL https://doi.org/10.1145/3591225.

- Tihanyi, N., Jain, R., Charalambous, Y., Ferrag, M. A., Sun, Y., and Cordeiro, L. C. A new era in software security: Towards self-healing software via large language models and formal verification, 2023. URL https://arxiv.org/abs/2305.14752.

- Wang, X., Rosenberg, S., Michelini, J., Smith, C., Tran, H. H., Nyst, E., Malhotra, R., Zhou, X., Chen, V., Brennan, R., and Neubig, G. The OpenHands software agent SDK: A composable and extensible foundation for production agents. In _Proceedings of Machine Learning and Systems_, volume 8, 2026.

- Yang, C., Li, X., Misu, M. R. H., Yao, J., Cui, W., Gong, Y., Hawblitzel, C., Lahiri, S. K., Lorch, J. R., Lu, S., Yang, F., Zhou, Z., and Lu, S. AutoVerus: Automated proof generation for Rust code. _Proceedings of the ACM on Programming Languages_, 9(OOPSLA2), 2025. doi: 10.1145/3763174. URL https://doi.org/10.1145/3763174.

- Zhou, Y., Bosamiya, J., Takashima, Y., Li, J., Heule, M., and Parno, B. Mariposa: Measuring SMT instability in automated program verification. In _2023 Formal Methods in Computer-Aided Design (FMCAD)_, pp. 178–188, 2023. doi: 10.34727/2023/isbn.978-3-85448-060-0_26. URL https://www.contrib.andrew.cmu.edu/~bparno/papers/mariposa.pdf.
