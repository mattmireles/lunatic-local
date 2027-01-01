# AI as a Compiler: Compiling Triton kernels without the Triton compiler

> **Paper metadata**
>
> - **Authors:** François Costa, Charly Castes, Thomas Bourgeat, Azalia Mirhoseini
> - **Published:** 2026-09-29
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2609.36800v1`
> - **Source URL:** https://arxiv.org/abs/2609.36800v1
> - **Edition:** arxiv:2609.36800v1
> - **Ingest source:** `README/Papers/pdfs/2026-costa-ai-compiler-compiling-triton-kernels-without.pdf`
> - **PDF SHA-256:** `9c2b5b3c56eebb2296b3c69796def08767008780ae6ce58517ad26c067ec6f7b`
> - **HTML SHA-256:** `4a3bd2eee5d9fed9fd32a8cb35b4c9754bbfc0b57f7764f8d0e444bd1ca09262`
> - **Evidence Digest:** `998a7a313577918ddb57de1b67abd8cd131ae4312c07907e862195a223dd8b99`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [KernelArmor: End-to-End Agentic System for Establishing Memory and Thread Safety for CUDA](./2026-chatterjee-kernelarmor-end-end-agentic-system-establishing.md) — cites this paper (arXiv:2609.36800)
- **Papers:** [Revolta: A Multi-ISA Framework for Verifying Machine Learning Kernels](./2026-costa-revolta-multi-isa-framework-verifying-machine.md) — cites this paper (arXiv:2609.36800)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Compiler backends are expensive to build and maintain as programming models, workloads, and accelerators evolve. We investigate whether large language models can replace the conventional optimizing and lowering pipeline, a process that we call _AI lowering_. We study AI lowering from Triton to NVIDIA PTX: an LLM agent translates Triton kernels directly into PTX. We build an environment that evaluates candidate PTX, and an agentic harness in which an LLM translates Triton kernels into PTX. Across twelve common kernels on Ada, Hopper, and Blackwell GPUs and ten kernels from recent ML papers, _AI lowering_ achieves $0.83\times$-$3.34\times$ the performance of autotuned Triton. The largest gains come from transformations that Triton’s lowering pipeline does not perform, such as decoding packed binary weights directly into Tensor Core operands (3.34$\times$ on BitDelta), assigning each thread a complete softmax row in tensor memory (1.37$\times$ on FlashAttention), and reusing overlapping convolution windows (up to 2.23$\times$). These results rely on a robust evaluation harness with comprehensive verification support. We build on Volta, an existing PTX verifier, and substantially extend it to support modern GPU architectures by introducing support for Blackwell’s `tcgen05` Tensor Core interface. This requires modeling three architectural features: managed tensor memory, descriptor-based operand layouts, and asynchronous execution coordinated through commits, waits, memory barriers, and proxy fences. We discuss the challenges involved in formalizing them, as well as the current limitations. Our results suggest an emerging future in which AI compilers replace custom-written intermediate representations and checkers, reducing the time and engineering effort required to bring up software for new general-purpose and custom chips.

## 1 Introduction

High-performance GPU kernels require substantial hardware-specific expertise, making them costly to develop, optimize, and maintain as workloads and architectures evolve. Domain-specific languages such as Triton, TileLang, CuTe DSL, ThunderKittens, HipKittens, and ParallelKittens reduce the burden on kernel programmers by exposing tile-oriented or hardware-aware abstractions (Tillet et al., 2019; Wang et al., 2025; NVIDIA Corporation, 2025; Spector et al., 2024; Hu et al., 2025; Sul et al., 2025). However, they largely shift complexity into the compiler: supporting new abstractions and hardware features still requires implementing lowering, scheduling, legality checks, and optimizations. Traditional compiler backends further amplify this burden by relying on multiple intermediate representations (IRs), whose semantics, transformations, and lowering paths must be continuously extended and maintained. Systems such as MLIR aim to reduce duplicated infrastructure, yet large production compilers such as LLVM and XLA still illustrate how difficult it is to maintain extensive optimization and code-generation pipelines without introducing correctness or performance regressions (Lattner et al., 2020; Mannarswamy and Das, 2022; Reifferscheid, 2024).

This problem is becoming more severe as accelerator architectures diversify and evolve rapidly. GPUs, TPUs, Trainium, wafer-scale systems, LPUs, in-memory-compute processors, and custom AI ASICs expose increasingly different execution, memory, and communication models, while even successive generations of the same accelerator family can introduce capabilities that existing IRs cannot naturally express. Consequently, new systems increasingly introduce specialized abstractions and compilation paths, such as Tawa’s asynchronous references for warp specialization or ThunderKittens’ hardware-specific tile and warp abstractions (Chen et al., 2025; Spector et al., 2024). This rapid pace of hardware innovation makes conventional IR-centric compiler development increasingly expensive and difficult to keep aligned with state-of-the-art performance. When existing compiler abstractions cannot expose new hardware efficiently, performance-critical implementations bypass the IR using target-specific intrinsics or assembly, as DeepGEMM does with Hopper-specific PTX instructions (Zhao et al., 2025; NVIDIA Corporation, 2026b).

Figure 1: Traditional compilation, superoptimization, and AI lowering. (a) A traditional compiler applies hand-written lowering and optimization passes across intermediate representations. (b) A superoptimizer uses conventionally lowered target code as a seed, then iteratively mutates and scores candidate programs. (c) AI lowering bypasses the conventional optimizing/lowering backend: an LLM generates PTX directly and revises it using numerical and performance feedback, and optionally symbolic verification. In the search-based approaches, acceptance is guarded by numerical or formal checks.

We show that, for critical GPU kernels, **bypassing the conventional lowering pipeline is not only feasible but beneficial**. We introduce the Triton AI Compiler (TAIC), a direct Triton-to-PTX compiler that realizes AI lowering: an LLM synthesizes candidate PTX implementations directly from the Triton source. This contrasts with conventional compilers, which progressively lower high-level code through multiple hand-designed intermediate representations. We observe that AI lowering effectively optimizes PTX code in non-trivial ways that are inaccessible to the baseline Triton compiler, such as combining Tensor Core instructions with warp-level shuffles, restructuring data movement and computation directly at the PTX level, and selecting target-specific instructions that are not exposed by Triton’s evaluated lowering pipeline. Across Ada, Hopper, and Blackwell GPUs, AI lowering achieves between 0.83$\times$ and 3.34$\times$ the performance of optimized Triton-generated PTX. On B200, it also outperforms widely used optimized Triton kernels, including by 1.37$\times$ on FlashAttention and 1.10$\times$ on a Mamba-2 primitive.

While generation is inherently probabilistic, correctness should not be, yet existing verification tools cover only a fragment of modern GPU execution. Volta (Driscoll et al., 2026), the state of the art for PTX verification, symbolically executes every thread in a CTA and checks races, deadlocks, and output expressions, but primarily supports registers, shared memory, warp primitives, bulk-synchronous barriers, pre-Hopper instructions, and input-independent control flow. Modern kernels exceed this fragment, while AI lowering widens the gap further, using more than 100 PTX instruction variants that do not appear in the original output of the Triton compiler. Restricting AI lowering to the verifier-supported subset erases its performance advantage, so we view this gap between rapidly evolving GPU ISAs and formally specified semantics as the new central challenge for AI kernel generation. In this spirit, we build an extension for Volta supporting Hopper and Blackwell. This includes integrating Blackwell’s `tcgen05` interface, which adds tensor memory, descriptor-based layouts, asynchronous collective issue, `mbarrier` transaction accounting, and proxy fences (NVIDIA Corporation, 2026b), whose symbolic effects and ordering guarantees both need modeling. Finally, we discuss the challenges that remain in proving the soundness of the verifier.

Our contributions are as follows:

- •

We introduce the Triton AI Compiler (TAIC) and the Triton Compiler Environment (TCEnv), combining LLM-based PTX generation with compilation feedback, correctness testing, benchmarking, profiling, and iterative optimization, while preserving the kernel ABI (Footnote 1: Application Binary Interface.), launch configuration, compile-time constants, and target-GPU contract.

- •

We show that generated PTX achieves $0.83\times$-$2.23\times$ Triton performance on our twelve-kernel suite across Ada, Hopper, and Blackwell, uses architecture-specific primitives, and outperforms Triton on recent kernels, including BitDelta ($3.34\times$), FlashAttention ($1.37\times$), and Mamba-2 ($1.10\times$) on B200.

- •

Collectively, our results suggest a future in which AI compilers could replace custom-written intermediate representations with end-to-end, direct translation from high-level source to low-level code, lowering the complexity and time required to bring up software for new chips and architectures. We demonstrate that realizing this vision requires substantially stronger verification and identify the key remaining challenges through our extension of Volta to Blackwell.

## 2 Related Work

##### Tensor compilers, GPU DSLs, and kernel libraries.

TVM and Ansor separate tensor computations from schedules and search over scheduling choices, while Mirage superoptimizes across kernel, thread-block, and thread levels (Chen et al., 2018; Zheng et al., 2020; Wu et al., 2025). Triton and Halide instead compile higher-level programming models, and CUTLASS and ThunderKittens provide expert-designed implementations and abstractions (Tillet et al., 2019; Ragan-Kelley et al., 2013; NVIDIA Corporation, 2026a; Spector et al., 2024). Rather than searching a hand-engineered schedule space or selecting a library implementation, AI lowering synthesizes hardware-specific PTX directly from a fixed Triton kernel.

##### LLM-generated GPU kernels.

KernelBench and TritonBench evaluate CUDA or Triton generation from PyTorch-level tasks (Ouyang et al., 2025a; Li et al., 2025). AI CUDA Engineer adds evolutionary search (Lange et al., 2025), CUDA-L1 uses contrastive reinforcement learning, and Dr. Kernel studies multi-turn reinforcement learning with methods designed to limit reward hacking and biased gradients (Li et al., 2026; Liu et al., 2026). TritonGym provides a benchmark and tool-orchestration framework for agentic Triton generation (Guan et al., 2026), whereas PTXBench generates CUDA augmented with prescribed architecture-specific PTX instructions (Zhang et al., 2026a). Our task instead requires PTX-only output for a fixed, self-contained Triton program and leaves instruction selection unconstrained within the compilation contract.

##### Superoptimization and learned compilation.

STOKE searches loop-free x86 binaries, while SuperCoder uses LLMs and reinforcement learning to optimize larger x86-64 assembly programs (Schkufza et al., 2012; Wei et al., 2026). Other work builds on explicit IRs: MLIR provides multi-level compiler infrastructure, CompilerGym exposes compiler decisions to agents, LLM Compiler learns LLVM IR and assembly representations, and CAKE co-designs an agent-facing GPU IR and compiler harness (Lattner et al., 2020; Cummins et al., 2021; Cummins et al., 2024; Ye et al., 2026b). In contrast, AI lowering starts from Triton rather than target assembly and bypasses the conventional IR stack while jointly performing instruction selection, allocation, and scheduling in PTX.

##### Correctness of generated code.

KernelBench and related systems rely on finite test suites (Ouyang et al., 2025a; Zhang et al., 2026b; Wu et al., 2025). Volta symbolically executes PTX and proves equivalence (Driscoll et al., 2026), but excludes the PTX instructions introduced by Hopper and Blackwell.

## 3 An Alternative Compilation Route

We choose Triton-to-PTX to explore AI lowering because it provides a clean kernel-level compilation boundary. Starting from PyTorch would introduce graph-level optimizations such as fusion, decomposition, and library dispatch, making kernel-level gains harder to isolate. CUDA, conversely, already exposes many low-level choices explicitly. Triton offers a useful middle ground: it specifies the computation and kernel interface while leaving hardware-specific decisions such as instruction selection, thread mapping, data movement, synchronization, and scheduling to the compiler.

### 3.1 Problem Formulation

A Triton kernel is compiled under a fixed contract that determines both its specialization and execution. For each compilation instance, specialization corresponds to fixed values such as tensor dimensions, strides, and `constexpr` parameters (_the compile-time values_). The runtime launch interface (_the runtime interface_) specifies the grid dimensions, number of threads, and argument ABI. Finally, the generated code must target a specific GPU architecture (_the underlying hardware_). AI lowering must preserve this contract while replacing the conventional optimizing and lowering backend with model-generated PTX.

Formally, let $K$ be a Triton kernel and let $(c,I,h)$ denote its execution contract, where $c$ denotes the fixed specialization parameters (_the compile-time values_), $I$ denotes the launch configuration and argument ABI (_the runtime launch interface_), and $h$ denotes the target GPU architecture (_the underlying hardware_). The contract induces a reference input-output semantics $\llbracket K\rrbracket_{c,I,h}$ over the legal runtime inputs $\mathcal{D}$; it does not designate a unique PTX program. A candidate PTX program $P$ is correct when it exposes the required entry point and argument ABI and, under the same contract $(c,I,h)$, satisfies

$$
\llbracket P\rrbracket_{c,I,h}(x)\approx_{\epsilon}\llbracket K\rrbracket_{c,I,h}(x),\qquad\forall x\in\mathcal{D}. \tag{1}
$$

Here $\approx_{\epsilon}$ denotes numerical equivalence within predefined absolute and relative tolerances; it allows small floating-point rounding differences without requiring bitwise identity. When formal verification is available, we additionally check exact equality after abstracting floating-point operations as real arithmetic. This check captures the intended arithmetic semantics rather than a particular sequence of compiler-generated floating-point operations.

AI lowering is an iterative synthesis process rather than a deterministic compilation procedure. At iteration $t$, the harness constructs a prompt $q_{t}=\operatorname{Prompt}(K,c,I,h,\mathcal{F}_{<t})$ using the compilation contract and, when available, feedback from earlier candidates, then queries the language model:

$$
P_{t}\sim p_{\theta}(\,\cdot\mid q_{t}\,), \tag{2}
$$

where $p_{\theta}$ is the model’s conditional distribution.

Let $\mathrm{PTX}$ denote the space of PTX programs. The compilation contract defines the set of all valid lowerings of $K$ for the fixed compile-time values $c$, runtime interface $I$, and target $h$ as

$$
\mathcal{V}(K,c,I,h)=\left\{P\in\mathrm{PTX}\;\middle|\;\begin{subarray}{c}\operatorname{Compiles}(P,h)\\
{}\land\ \operatorname{Safe}(P)\\
{}\land\ \operatorname{ABI}(P)=\operatorname{ABI}(K,I)\\
{}\land\ \forall x\in\mathcal{D}:\ \llbracket P\rrbracket_{c,I,h}(x)\approx_{\epsilon}\llbracket K\rrbracket_{c,I,h}(x)\end{subarray}\right\}, \tag{3}
$$

where $\operatorname{Compiles}(P,h)$ requires $P$ to be a legal PTX program for target $h$, while $\operatorname{Safe}(P)$ requires memory safety and race freedom. Let $\widehat{L}(P;h)$ be the latency estimated by the fixed benchmarking protocol. The objective is $\min_{P\in\mathcal{V}(K,c,I,h)}\widehat{L}(P;h)$.

The remainder of the paper makes this formulation operational. Section 3.2 introduces TCEnv, our environment for evaluating PTX. Section 3.3 describes TAIC, the harness that performs the iterative compilation process and NCU-guided optimization. Section 4.5 discusses verification and the limits of what can currently be verified soundly.

### 3.2 The Triton Compiler Environment: An environment for AI lowering

Figure 2: System overview and detailed AI-compilation loop. Top: conventional compilation and AI lowering start from the same compilation contract, produce an interface-compatible PTX module, and share the NVIDIA execution path. The orange block expands TAIC into the detailed loop below, where TAIC proposes and revises PTX while TCEnv assembles, tests, benchmarks, profiles, and selects candidates.

We build the Triton Compiler Environment (TCEnv), a controlled environment that allows TAIC to focus exclusively on AI lowering. It abstracts away configuration details that are orthogonal to lowering, such as compile-time constants, grid dimensions, threads per block, and the target GPU architecture: these are provided to Triton as fixed inputs during compilation, so they need not be inferred as part of AI lowering. Concretely, TCEnv exposes a dictionary containing the Triton kernel, its hyperparameters, and execution metadata, together with a PTX template that the launcher can invoke without further configuration, with the function signature and arguments preserved in the PTX interface. It also provides the infrastructure required to assemble, launch, validate, and profile generated PTX. TAIC therefore receives a high-level kernel representation and produces a semantically equivalent low-level one, as defined in the previous section; Figure 2 illustrates this path alongside the standard compilation passes.

An artificially weak baseline can make performance gains appear much larger than they are, effectively a form of reward hacking. This matters because semantically equivalent implementations can differ significantly in performance, as the fused softmax example in the Triton tutorial illustrates (OpenAI Triton Team, 2026a). We therefore construct each Triton reference following the optimization best practices of the official tutorials (OpenAI Triton Team, 2026b), and, before TCEnv exposes a reference kernel, autotune it on the target GPU and use the resulting configuration throughout the evaluation.

TCEnv combines randomized differential testing with optional symbolic verification (Section 4.5) to obtain correctness signals. The randomized tester generates inputs that stress overflow, underflow, cancellation, and precision loss, and rejects kernels whose outputs deviate from the reference beyond the prescribed tolerance. The symbolic verifier instead checks that the generated program implements the intended computation.

### 3.3 The Triton AI Compiler: An agent performing AI lowering

We build the Triton AI Compiler (TAIC), a harness that operates through TCEnv (Section 3.2) to realize a direct Triton-to-PTX compilation path that bypasses Triton’s intermediate compiler representations. TAIC is an LLM augmented by three general-purpose skills: interpreting Nsight Compute (NCU) metrics, retrieving PTX ISA documentation, and applying high-level GPU optimization principles. It performs generation and optimization, whereas TCEnv provides the execution and verification infrastructure, a division of responsibilities made explicit in Figure 2.

TAIC first produces an initial PTX implementation, which TCEnv assembles, sanitizes, checks for numerical correctness, and benchmarks. Inspired by verifier-backed inference-time scaling (Brown et al., 2024; Ouyang et al., 2025b), we then refine it: given the current PTX together with assembly and sanitizer outcomes, benchmark results, and selected profiler observations, TAIC diagnoses the dominant bottleneck and formulates an optimization plan, ranging from local instruction-level edits to global changes in thread mapping, data movement, or synchronization. Subagents realize this plan independently as candidate patches, which TCEnv evaluates under the same contract; only candidates that assemble, pass the safety and correctness gates, and improve the measured objective are eligible to seed the next round. The best eligible implementation and its measurement feedback return to TAIC, which repeats this diagnose-plan-branch-evaluate cycle until the search budget is exhausted.

## 4 Evaluation

We use GPT-6 Astra as the compiler LLM. Each kernel is evaluated on three NVIDIA GPU generations: an L40S (Ada Lovelace, `sm_89`), an H100 (Hopper, `sm_90a`), and a B200 (Blackwell, `sm_100a`). Figure 3 summarizes the architecture-specific features present on these targets. Experiments run sequentially on otherwise idle GPUs. Generated code targets PTX ISA 8.7 with a 64-bit address space and is assembled for the corresponding architecture.

|            | **Ada**                 | **used?**    | **Hopper**          | **used?**    | **Blackwell**           | **used?**    |
| ---------- | ----------------------- | ------------ | ------------------- | ------------ | ----------------------- | ------------ |
| **MMA**    | `mma.sync` + `ldmatrix` | $\checkmark$ | `wgmma` + TMA loads | $\checkmark$ | `tcgen05` + TMEM accum. | $\checkmark$ |
| **SMEM**   | XOR bank swizzle        | $\checkmark$ | 128-B XOR swizzle   | $\checkmark$ | 64-B offset swizzle     | $\checkmark$ |
| **Copies** | `cp.async` pipeline     | $\checkmark$ | TMA + `mbarrier`    | $\checkmark$ | TMA 2-D + phase parity  | $\checkmark$ |

Figure 3: Architecture-specific features and their observed use in LLM-generated PTX. A check mark denotes that the generated kernels use the feature on the corresponding microarchitecture. The Hopper and Blackwell entries (`wgmma`, TMA, `mbarrier`, `tcgen05`, TMEM) fall outside Volta’s originally validated semantics; verifying kernels that use them relies on the emulator extension of Section 4.5.

Our baseline uses Triton 3.6.0 and draws its kernels from TritonBench and OpenAI’s official Triton tutorials (Li et al., 2025; OpenAI Triton Team, 2026b). To ensure a competitive baseline, we further optimize these kernels where applicable, including rewriting kernels when faster implementations can be obtained and removing boundary masks when the evaluated dimensions guarantee in-bounds accesses. For each kernel and GPU, we report the fastest correct configuration found through autotuning. To keep the comparison representative of standard Triton programming, the baseline kernels do not use experimental Triton features or manually written inline assembly.

We use GPT-6 Astra throughout our main evaluation because our model comparison shows that competitive AI lowering emerges only with the latest frontier models. Under the same protocol and inference budget on FP16 GEMM, GPT-5.4 reaches $0.73\times$ Triton performance, GPT-5.5 and GPT-5.6 Terra reach $0.87\times$, GPT-5.6 Luna fails to produce an accepted kernel, and GPT-5.6 Sol reaches $0.97\times$, while GPT-6 Astra is the first model to reach parity with Triton at $1.00\times$. Since Triton already provides a highly optimized baseline for this workload, we select GPT-6 Astra as the representative model for our experiments: it is the first model in our comparison for which direct AI lowering is consistently competitive with conventional compilation.

We evaluate kernels spanning four performance-critical LLM workloads: attention, GEMMs, activation functions, and normalization or regularization operations. These stress complementary aspects of GPU optimization, including Tensor Core utilization, reductions and synchronization, memory access, and instruction throughput. We use fixed problem sizes representative of dimensions commonly encountered in LLM workloads.

### 4.1 Architectural Coverage and Source Semantics Understanding

##### Architectural coverage.

Figure 3 shows that the generated PTX uses each generation’s modern mechanisms rather than a lowest-common-denominator instruction set: `mma.sync` with `ldmatrix` and `cp.async` pipelining on Ada, `wgmma` with TMA loads and `mbarrier` synchronization on Hopper, and `tcgen05` with tensor-memory accumulators and two-dimensional TMA transfers on Blackwell; shared-memory layouts likewise progress from XOR bank swizzling to 128-byte XOR and 64-byte offset swizzles. This coverage is also what makes verification difficult: the Hopper and Blackwell mechanisms fall outside the semantics originally validated by Volta, and reaching them requires the emulator extension of Section 4.5.

##### Recovering semantics from source.

Because many of our Triton kernels may have appeared in the model’s training data, we evaluate whether TAIC actually recovers source semantics rather than relying on memorized implementations or familiar high-level cues. We first test randomly generated kernels of roughly 150 lines that implement no recognizable algorithm, operate on integers to avoid floating-point discrepancies, and exercise a broad range of Triton features, including integer and bitwise arithmetic, modulo and hashing-like computations, reductions such as `tl.sum` and `tl.max`, `tl.static_range` loops, `tl.where`, and hints such as `tl.multiple_of` and `tl.max_contiguous`; TAIC produces correct PTX for every one. We then introduce deliberately misleading cues: a matrix multiplication whose accumulation is changed to $c[i,j]\mathrel{-}=a[i,k]\cdot b[k,j]$, a FlashAttention variant with `qk_scale` $=$ `HEAD_DIM${}^{-0.5}+1.4426950408889634$`, and a kernel named `ReLU` whose comments request GELU. In all three cases, the model follows the actual implementation rather than the name, comments, or familiar algorithmic structure, producing semantically equivalent PTX. Finally, when the Triton source requests IEEE-754 semantics, the generated PTX avoids Tensor Core operations, further indicating that the model captures semantic constraints expressed in the source rather than merely reproducing common optimized patterns.

Figure 4: Per-kernel speedup/cost Pareto frontiers relative to Triton for FP16 and FP8 on three GPU architectures. Each point is a validated candidate that improves the best speedup reached at its cumulative API cost; the dashed line marks parity with the corresponding autotuned Triton baseline. Axes are scaled independently across panels.

### 4.2 Results on Common Kernels

Figure 4 shows that the benefit of AI lowering depends strongly on the operator, precision, and target GPU. Sigmoid, ReLU, SiLU, and SwiGLU finish within approximately $1\%$ of Triton, and RMSNorm improves by at most $4\%$. These panels therefore primarily demonstrate recovery of baseline performance; their narrow vertical scales should not be read as large gains. RoPE improves by at most $5\%$, and matrix-vector multiplication ranges from $0.98\times$ to $1.15\times$. Softmax improves by $1.08$-$1.29\times$, whereas convolution reaches $1.17$-$2.23\times$. GEMM is more architecture- and precision-dependent: FP16 reaches parity on B200 and L40S but only $0.83\times$ on H100, while FP8 reaches $1.61\times$ on H100, $1.15\times$ on L40S, and approximately parity on B200. The fused GEMM-SiLU kernel exhibits the same H100 contrast ($0.96\times$ for FP16 versus $1.72\times$ for FP8). The cost axis also distinguishes easy recoveries from substantial searches: elementwise candidates generally cost less than $1.50, while convolution and GEMM candidates require roughly $5-$12. The main grid reports a single run per experiment; Section 4.3 separately repeats four B200 workloads five times. To provide concrete examples of the optimizations discovered by TAIC, we briefly highlight three representative kernels. For reduction sum, the speedup comes from replacing Triton’s generic reduction with architecture-specific Tensor Core or warp-reduction algorithms. For convolution, it comes from reusing inputs across overlapping windows and overlapping packed data movement with Tensor Core execution. For H100 FP8 GEMM, it comes from using larger WGMMA tiles, fewer synchronization points, and a cheaper transposing epilogue. See Appendix A for detailed comparisons with Triton.

### 4.3 Repeatability under a Fixed Search Budget

To measure run-to-run variation, we repeat four representative B200 experiments five times with independent model samples. We configure a maximum API budget of $15 per run for convolution, matrix multiplication, and FlashAttention, and $1 for the simpler elementwise SwiGLU kernel. The budget gate is evaluated before issuing each model request; because a request is atomic, its completion can carry the final recorded cost beyond the configured gate. Table 1 reports the best validated candidate from each run in chronological order. We observe that the Triton AI Compiler matches or outperforms the Triton compiler, although with moderate variance for kernels with significant gains over the baseline.

| **Kernel**                    | **Budget** | **Trial 1**   | **Trial 2**   | **Trial 3**   | **Trial 4**   | **Trial 5**   | **Mean $\pm$ SD** | **Best**      |
| ----------------------------- | ---------- | ------------- | ------------- | ------------- | ------------- | ------------- | ----------------- | ------------- |
| Convolution (FP8)             | $15        | $2.081\times$ | $1.706\times$ | $2.229\times$ | $1.933\times$ | $2.070\times$ | $2.004\pm 0.197$  | $2.229\times$ |
| Matrix multiplication (FP16)  | $15        | $1.002\times$ | $1.026\times$ | $1.032\times$ | $1.029\times$ | $1.024\times$ | $1.023\pm 0.012$  | $1.032\times$ |
| SwiGLU (FP16)                 | $1         | $1.000\times$ | $1.002\times$ | $1.000\times$ | $1.000\times$ | $1.000\times$ | $1.000\pm 0.001$  | $1.002\times$ |
| FlashAttention forward (FP16) | $15        | $1.261\times$ | $1.075\times$ | $1.214\times$ | $1.263\times$ | $1.366\times$ | $1.236\pm 0.106$  | $1.366\times$ |

Table 1: Repeatability on NVIDIA B200 across five independent Triton AI Compiler runs. Values are speedups over the same autotuned Triton baseline. Budget is the configured per-run API-cost gate, checked before each new model request; an in-flight request can finish above it.

### 4.4 Results on Recently Published Kernels

Beyond the twelve-kernel suite of Section 4, we evaluate ten kernels from recent ML papers: four attention variants (FlashAttention (Dao et al., 2022), FlashSinkhorn (Ye et al., 2026a), Forgetting Attention (Lin et al., 2025), and SageAttention (Zhang et al., 2025)), two BitDelta GEMM variants (Liu et al., 2024) (standard and batched matrix multiplication), two memory-bound kernels from Lion (Chen et al., 2023) and Dion (Ahn et al., 2025), and two Mamba-2 primitives (Dao and Gu, 2024). The Mamba-2 kernels differ substantially from attention, propagating compact recurrent state rather than forming pairwise token interactions. We use the authors’ official open-source implementations without modifying their algorithms or optimizations, except for removing unnecessary masks, and autotune relevant parameters to obtain strong Triton baselines. Figure 5 summarizes the results.

Under a $15 budget, AI lowering substantially outperforms Triton on several workloads, most notably the two BitDelta variants ($3.34\times$ and $2.51\times$), FlashSinkhorn ($1.55\times$), SageAttention ($1.41\times$), and FlashAttention ($1.37\times$). Memory-bound and recurrent workloads remain near parity, including Forgetting Attention ($1.01\times$), Lion ($1.00\times$), Dion ($0.97\times$), and Mamba-2 ($1.07\times$ and $1.10\times$). The largest gains therefore arise when generated PTX can reorganize computation and data movement. BitDelta decodes packed binary weights directly into Tensor Core operands; FlashAttention maps complete score rows to threads in the native tensor-memory layout, avoiding cross-lane reductions; and FlashSinkhorn performs independent warp-local log-sum-exp reductions while directly issuing FP16 MMA instructions. Appendix A provides detailed comparisons.

Figure 5: Best numerically validated LLM-generated kernels on NVIDIA B200. Each bar reports the best accepted candidate for one kernel; the dashed line marks parity with Triton.

### 4.5 Formal Verification in the Loop

When we activate the use of Volta (Driscoll et al., 2026) in the compilation loop, a candidate is valid only if it passes the numerical check _and_ Volta proves it equivalent to the Triton reference. When a kernel uses a pattern outside Volta’s support, TCEnv reports the unsupported feature to TAIC, which then revises the candidate. Table 2 shows that the resulting kernels are significantly less competitive: the features that deliver performance on modern GPUs are not yet all supported by Volta.

To enable the use of modern GPU features, we extend Volta with support for the unsupported features that TAIC attempts to use when left to run free (without Volta in the loop), described below and in Appendix B: (i) support for mathematical constants as immediates, (ii) support for more instructions (e.g., `tanh` and `ldmatrix.trans`), (iii) asynchronous copies, (iv) asynchronous Tensor Core instructions and their operand movement (`tcgen05`, `wgmma`, `ldmatrix`), (v) a broader range of barriers, (vi) shuffle-based reductions, and (vii) packed formats, in which several narrow values share one register. This support is not free: Volta’s trusted computing base grows from 42 kLoC to 60 kLoC, and every newly modeled instruction introduces an additional risk of unsoundness. Appendix B gives details.

| **Kernel**     | **Provably** **Verified** | **Numerically** **Verified** |
| -------------- | ------------------------- | ---------------------------- |
| ReLU           | $1.00\times$              | $1.00\times$                 |
| GEMV           | $1.15\times$              | $1.15\times$                 |
| GEMM           | $0.24\times$              | $1.03\times$                 |
| FlashAttention | $0.78\times$              | $1.37\times$                 |
| Convolution 2D | $0.77\times$              | $1.35\times$                 |

Table 2: Performance of the best provably verified and best numerically verified implementations on an NVIDIA B200 in FP16 using the original Volta.

With these features, we can verify the unrestricted PTX output of TAIC (without constraining it with Volta in the loop) for every kernel in the common-kernel suite except the reduction sum and the softmax, and for six of the ten recently published kernels (FlashAttention, Forgetting Attention, SageAttention, Lion, and both Mamba-2 primitives).

Three classes of constructs remain unsupported: atomics, input-dependent control flow, and bit-level value manipulation. Volta abstracts floating-point operations as real arithmetic, so it cannot reason about code that computes a function by operating directly on the bit-level encoding. For example, TAIC can implement floating-point max and min reductions with the integer `redux.sync` min/max instructions, after a sign-aware remapping of the bit patterns that makes integer order agree with floating-point order. The correctness of this reduction follows from the encoding, which the real-valued abstraction does not model. Atomic updates let threads write the same location by design; checking them requires reasoning about all interleavings of the conflicting updates, which lies outside Volta’s execution model. Finally, Volta targets structured-CTA kernels without input-dependent control flow, which excludes, for instance, piecewise implementations that select a different formula depending on the input range.

## 5 Conclusion

We show that large language models can directly lower specialized Triton kernels to competitive PTX that passes randomized differential testing. Although generation can be orders of magnitude more expensive than millisecond-scale Triton compilation, this cost is incurred once and can be amortized over repeated kernel execution. AI lowering may be particularly compelling for new or lightly supported hardware, where synthesis could be substantially cheaper than developing and maintaining a dedicated optimizing compiler backend. More broadly, with sufficiently strong verification, AI lowering points toward a new paradigm for generating performance-critical code on hardware accelerators.

## References

- Ahn et al. (2025) K. Ahn, B. Xu, N. Abreu, Y. Fan, G. Magakyan, P. Sharma, Z. Zhan, and J. Langford Dion: distributed orthonormalized updates. External Links:
- Brown et al. (2024) B. Brown, J. Juravsky, R. Ehrlich, R. Clark, Q. V. Le, C. Ré, and A. Mirhoseini Large language monkeys: scaling inference compute with repeated sampling. External Links:
- Chen et al. (2025) H. Chen, B. Fan, A. Collins, B. Hagedorn, E. Gaburov, M. Masuda, M. Brookhart, C. Sullivan, J. Knight, Z. Zhang, and V. Grover Tawa: automatic warp specialization for modern gpus with asynchronous references. External Links:
- Chen et al. (2018) T. Chen, T. Moreau, Z. Jiang, H. Shen, E. Q. Yan, L. Wang, Y. Hu, L. Ceze, C. Guestrin, and A. Krishnamurthy TVM: end-to-end optimization stack for deep learning. CoRR abs/1802.04799. External Links:
- Chen et al. (2023) X. Chen, C. Liang, D. Huang, E. Real, K. Wang, H. Pham, X. Dong, T. Luong, C. Hsieh, Y. Lu, and Q. V. Le Symbolic discovery of optimization algorithms. In Advances in Neural Information Processing Systems, A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, and S. Levine (Eds.), Vol. 36, pp. 49205–49233. External Links:
- Cummins et al. (2024) C. Cummins, V. Seeker, D. Grubisic, B. Roziere, J. Gehring, G. Synnaeve, and H. Leather Meta large language model compiler: foundation models of compiler optimization. External Links:
- Cummins et al. (2021) C. Cummins, B. Wasti, J. Guo, B. Cui, J. Ansel, S. Gomez, S. Jain, J. Liu, O. Teytaud, B. Steiner, Y. Tian, and H. Leather CompilerGym: robust, performant compiler optimization environments for ai research. External Links:
- Dao et al. (2022) T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré FlashAttention: fast and memory-efficient exact attention with io-awareness. External Links:
- Dao and Gu (2024) T. Dao and A. Gu Transformers are ssms: generalized models and efficient algorithms through structured state space duality. External Links:
- Driscoll et al. (2026) B. Driscoll, K. Dubey, A. Wei, N. Kayal, R. Sharma, and A. Aiken Equivalence checking of ml gpu kernels. External Links:
- Guan et al. (2026) Y. Guan, Y. Lin, X. Zhao, J. Yao, X. Qiang, Z. Yu, P. Viswanath, Y. Ding, and A. Aziz TritonGym: a benchmark for agentic llm workflows in triton gpu code generation. In Proceedings of the 43rd International Conference on Machine Learning (ICML),
- Hu et al. (2025) W. Hu, D. Wadsworth, S. Siddens, S. Winata, D. Y. Fu, R. Swann, M. Osama, C. Ré, and S. Arora HipKittens: fast and furious amd kernels. External Links:
- Lange et al. (2025) R. T. Lange, A. Prasad, Q. Sun, M. Faldor, Y. Tang, and D. Ha The ai cuda engineer: agentic cuda kernel discovery, optimization and composition. Note: Sakana AI technical report External Links:
- Lattner et al. (2020) C. Lattner, J. A. Pienaar, M. Amini, U. Bondhugula, R. Riddle, A. Cohen, T. Shpeisman, A. Davis, N. Vasilache, and O. Zinenko MLIR: A compiler infrastructure for the end of moore’s law. CoRR abs/2002.11054. External Links:
- Li et al. (2025) J. Li, S. Li, Z. Gao, Q. Shi, Y. Li, Z. Wang, J. Huang, H. Wang, J. Wang, X. Han, Z. Liu, and M. Sun TritonBench: benchmarking large language model capabilities for generating triton operators. External Links:
- Li et al. (2026) X. Li, A. Wang, G. Wang, J. Li, and C. Shum CUDA-l1: improving cuda optimization via contrastive reinforcement learning. External Links:
- Lin et al. (2025) Z. Lin, E. Nikishin, X. O. He, and A. Courville Forgetting transformer: softmax attention with a forget gate. External Links:
- Liu et al. (2024) J. Liu, G. Xiao, K. Li, J. D. Lee, S. Han, T. Dao, and T. Cai BitDelta: your fine-tune may only be worth one bit. External Links:
- Liu et al. (2026) W. Liu, J. Xu, Y. Li, L. Zheng, T. Li, Q. Liu, and J. He Dr. kernel: reinforcement learning done right for triton kernel generations. External Links:
- Mannarswamy and Das (2022) S. Mannarswamy and D. Das Learning to combine instructions in llvm compiler. External Links:
- NVIDIA Corporation (2025) NVIDIA Corporation CuTe DSL documentation. External Links:
- NVIDIA Corporation (2026a) NVIDIA Corporation CUTLASS: CUDA templates and Python DSLs for high-performance linear algebra. Note: `https://github.com/NVIDIA/cutlass`
- NVIDIA Corporation (2026b) NVIDIA Corporation Parallel thread execution ISA documentation. Note: `https://docs.nvidia.com/cuda/parallel-thread-execution/`
- OpenAI Triton Team (2026a) OpenAI Triton Team Fused softmax tutorial. Note: Triton Documentation External Links:
- OpenAI Triton Team (2026b) OpenAI Triton Team Triton tutorials. Note: Triton Documentation External Links:
- Ouyang et al. (2025a) A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini KernelBench: can llms write efficient gpu kernels?. External Links:
- Ouyang et al. (2025b) A. Ouyang, A. Mirhoseini, and P. Liang Surprisingly fast AI-generated kernels we didn’t mean to publish (yet). Note: Stanford Center for Research on Foundation Models External Links:
- Ragan-Kelley et al. (2013) J. Ragan-Kelley, C. Barnes, A. Adams, S. Paris, F. Durand, and S. Amarasinghe Halide: a language and compiler for optimizing parallelism, locality, and recomputation in image processing pipelines. In Proceedings of the 34th ACM SIGPLAN Conference on Programming Language Design and Implementation, PLDI ’13, New York, NY, USA, pp. 519–530. External Links:
- Reifferscheid (2024) J. Reifferscheid New emitters for XLA:GPU. Note: OpenXLA Request for Comments External Links:
- Schkufza et al. (2012) E. Schkufza, R. Sharma, and A. Aiken Stochastic superoptimization. External Links:
- Spector et al. (2024) B. F. Spector, S. Arora, A. Singhal, D. Y. Fu, and C. Ré ThunderKittens: simple, fast, and adorable ai kernels. External Links:
- Sul et al. (2025) S. H. Sul, S. Arora, B. F. Spector, and C. Ré ParallelKittens: systematic and practical simplification of multi-gpu ai kernels. External Links:
- Tillet et al. (2019) P. Tillet, H. T. Kung, and D. Cox Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, MAPL 2019, New York, NY, USA, pp. 10–19. External Links:
- Wang et al. (2025) L. Wang, Y. Cheng, Y. Shi, Z. Tang, Z. Mo, W. Xie, L. Ma, Y. Xia, J. Xue, F. Yang, and Z. Yang TileLang: a composable tiled programming model for ai systems. External Links:
- Wei et al. (2026) A. Wei, T. Suresh, H. Tan, Y. Xu, G. Singh, K. Wang, and A. Aiken SuperCoder: assembly program superoptimization with large language models. External Links:
- Wu et al. (2025) M. Wu, X. Cheng, S. Liu, C. Shi, J. Ji, M. K. Ao, P. Velliengiri, X. Miao, O. Padon, and Z. Jia Mirage: a Multi-Level superoptimizer for tensor programs. In 19th USENIX Symposium on Operating Systems Design and Implementation (OSDI 25), Boston, MA, pp. 21–38. External Links:
- Ye et al. (2026a) F. X. -F. Ye, X. Li, A. Yu, M. Chang, L. Chu, and D. Wertheimer FlashSinkhorn: io-aware entropic optimal transport on gpu. External Links:
- Ye et al. (2026b) Z. Ye, Y. Huang, H. Jin, B. Hou, J. Shao, Z. Yu, J. Chen, M. Cowan, S. Cao, S. Xing, H. Chen, V. Grover, T. Chen, and L. Ceze CAKE: compiler-agent co-design for frontier kernel evolution. External Links:
- Zhang et al. (2026a) G. Zhang, Y. Dong, C. Fan, Z. Zeng, Y. Yuan, S. Zhu, and K. Olukotun PTXBench: benchmark and adapt llms for gpu kernel optimization with architecture-specific ptx. External Links:
- Zhang et al. (2025) J. Zhang, J. Wei, H. Huang, P. Zhang, J. Zhu, and J. Chen SageAttention: accurate 8-bit attention for plug-and-play inference acceleration. External Links:
- Zhang et al. (2026b) Y. Zhang, P. Yu, J. Wang, Max, Fan, J. Reed, A. Mirhoseini, and W. Su KernelBench-verified: do llm-generated kernels actually beat pytorch?. External Links:
- Zhao et al. (2025) C. Zhao, Z. Xu, L. Zhao, J. Li, C. Xu, A. Xu, S. Liu, K. Zhou, and K. Yu DeepGEMM: clean and efficient blas kernel library on gpu. GitHub. Note: `https://github.com/deepseek-ai/DeepGEMM`
- Zheng et al. (2020) L. Zheng, C. Jia, M. Sun, Z. Wu, C. H. Yu, A. Haj-Ali, Y. Wang, J. Yang, D. Zhuo, K. Sen, J. E. Gonzalez, and I. Stoica Ansor : generating high-performance tensor programs for deep learning. CoRR abs/2006.06762. External Links:

## Appendix A Representative Optimization Examples

This section examines six representative kernels for which the generated PTX outperforms Triton. The first three examples come from the common-kernel suite; the remaining three come from recently published workloads evaluated on B200.

### A.1 Common Kernels

##### Reduction sum: changing the reduction algorithm.

For a $256\times 4096$ input, Triton lowers `tl.sum` to a conventional reduction: it accumulates values within threads and warps, combines partial results through shared memory, and finally uses atomic updates. The generated PTX instead expresses each row sum as $X\mathbf{1}$ and uses Tensor Cores with packed FP16 or FP8 inputs and FP32 accumulation. On H100 FP16, two $16\times 8\times 16$ `mma.sync` instructions replace scalar conversion and reduction chains; three shuffle-and-add stages then reduce the MMA outputs, with one atomic update per warp and no shared-memory reduction or block barrier. On L40S FP8, a single warp uses one $16\times 8\times 32$ MMA and reaches $1.125\times$ Triton performance. On H100 FP8, the kernel instead scales E4M3 inputs, computes integer-valued partial sums with `redux.sync.add`, and combines four warp sums using one barrier, reaching $1.09\times$.

##### Convolution: reusing overlapping input windows.

The convolution maps a $32\times 64\times 56\times 56$ input and $128\times 64\times 3\times 3$ filters to $32\times 128\times 54\times 54$ outputs. Triton lowers it to a Tensor-Core implicit GEMM with a reduction dimension of 576, but uses scalar loads and shared-memory staging. The generated kernels instead reuse values shared by neighboring $3\times 3$ windows. On H100 FP16, 32-bit loads fetch adjacent pixels, funnel shifts construct neighboring values, and packed shared-memory stores and double buffering overlap operand preparation with WGMMA, yielding a $1.90\times$ speedup. On B200 FP8, byte permutations reuse a small set of 32-bit loads across several filter offsets, while pipelined input and weight buffers feed `tcgen05.mma`, yielding $2.23\times$. On L40S FP8, a circular shared-memory cache provides similar reuse and reaches $1.17\times$. These kernels retain the same Tensor Core computation as Triton but eliminate redundant gathers through input reuse, packed accesses, and deeper pipelining.

##### H100 FP8 GEMM: reducing WGMMA and epilogue overhead.

The generated kernel uses larger `wgmma.mma_async.m64n256k32` operations, whereas Triton uses `m64n64k32`, requiring more WGMMA instructions to cover the same output tile. Explicit double buffering prepares the next A/B tile while the current Tensor Core operations execute, and synchronization occurs only when a shared-memory stage is consumed or reused. The epilogues also differ: Triton repeatedly stores accumulator fragments to shared memory, synchronizes, and reloads them to obtain the required layout, whereas the generated kernel uses a transposing `stmatrix` variant, followed by one synchronization and vectorized global stores. These choices reduce instruction, synchronization, and layout-conversion overhead, explaining the gain on Hopper and its absence on the other architectures.

### A.2 Recently Published Kernels

These examples compare each generated implementation with the Triton PTX from the same run. They show that the benefit comes from jointly reconsidering the instruction sequence, data movement, synchronization, and decomposition at the target level, rather than from emitting PTX directly in isolation.

##### BitDelta: decoding binary weights directly into Tensor Core operands.

For the evaluated $64\times 128$ output tile, Triton unpacks each binary weight, computes $2b-1$ with integer arithmetic, converts the result to FP16, and stages the decoded weights in shared memory. The generated PTX constructs packed FP16 representations of $\pm 1$ directly: a bit permutation aligns the packed weights with FP16 sign positions, after which each `lop3` produces two decoded values by modifying the sign bits of a packed constant. It also transposes the internal matrix product so that decoded weights can be written directly to the tensor-memory operand of `tcgen05.mma`, eliminating a shared-memory store-reload cycle. A four-stage activation pipeline, two alternating weight buffers, and a reduction step increased from 32 to 64 further reduce staging, synchronization, and loop overhead. The resulting kernel reaches $3.34\times$ Triton performance, and the batched variant reaches $2.51\times$ using the same strategy.

##### FlashAttention: aligning softmax ownership with tensor-memory layout.

Both implementations use Blackwell Tensor Cores for $QK^{\mathsf{T}}$ and $PV$, but organize the intervening softmax differently. Triton distributes each score row across two lanes and therefore requires cross-lane reductions. The generated PTX assigns each thread a complete 32-score row in the native tensor-memory layout, making the maximum and sum register-local reductions and eliminating shuffle instructions. It also combines two 64-row query tiles into one 128-row tile, so each key/value tile serves twice as many queries. Packed `f32x2` arithmetic reduces scalar work, while double buffering and overlap between normalization updates and matrix operations reduce block barriers from three to one per loop iteration. Together, these changes yield a $1.37\times$ speedup.

##### FlashSinkhorn: partitioning the reduction across independent warps.

For $n=m=1024$ and coordinate dimension 64, Triton performs 32 sequential log-sum-exp updates, with eight warps cooperating on each $32\times 32$ tile. The generated PTX assigns each warp an independent 128-point slice and keeps separate maximum and sum accumulators. Each warp executes eight iterations without block barriers or shuffles in the loop, and the partial results are combined only once at the end. The fixed coordinate tile remains in registers, and the original FP16 coordinates feed `mma.sync.m16n8k16` directly, replacing Triton’s FP16-to-FP32 conversions and TF32 `m16n8k8` operations. Doubling the reduction extent per MMA also halves the number of matrix instructions per dot product. The resulting kernel passes the evaluation tolerances and reaches $1.55\times$ Triton performance.

## Appendix B Verification and Volta Extensions

The set of features supported by Volta is not sufficient for verifying the correctness of PTX programs optimized for recent GPU architectures (see Table 2). As a proof of concept, we extend Volta to support the most common instructions emitted by AI models. We do not claim our extensions to be sound or complete. We describe the extensions below, but their formalization is left as future work.

The main addition is support for asynchronous operations. Instructions such as asynchronous copies (`cp.async`) introduce a new class of memory hazard, beyond cross-thread data races on synchronous memory accesses. Volta tracks data races at byte granularity by tracking the accesses of reader and writer threads between synchronization barriers. We handle asynchronous data movement by also tracking asynchronous operations at both the source and the destination. An asynchronous operation is considered in flight from its initiating instruction until the execution of an appropriate barrier instruction. Our extended Volta reports a memory hazard if an asynchronous data movement overlaps with either a synchronous or an asynchronous operation.

The next significant addition is support for the long tail of instructions commonly found in generated kernels. Of those, Tensor Core operations, _e.g._, the `tcgen05`, `wgmma`, and `ldmatrix` instruction families, are the most complex due to their large set of configurations and their interaction with asynchronous operations. We further implement missing math operators, such as `tanh` and `exp2`, which we express in terms of exponentials to leverage the existing solver simplification rules. We add support for packed representations, such as 16x2 and 8x4 packed values, as well as arithmetic, conversion, and load/store operations on them.

Finally, we found it necessary to explicitly support common patterns. For instance, in shuffle reductions, all threads may concurrently write the _same_ value to the same memory address. This well-defined data race is common in kernels and semantically harmless, since every thread stores the same value. To handle that, we modify Volta to establish the equality of the values being written at the time it checks for the race, invoking the equivalence checker in the middle of the symbolic execution.

Our extensions are sufficient to generate kernels that match or exceed the Triton compiler, but there remain significant intrinsic limitations. First, Volta does not support data-dependent control flow. Although rare, data-dependent control flow can be found in kernels for patterns such as segmented polynomial approximations or conditional updates during streaming computations. Atomic operations are also out of scope to avoid having to consider all possible thread interleavings. Finally, due to the infinite-precision floating-point representation, kernels that rely on properties of the bit layout of floating-point numbers might be rejected by Volta despite producing the expected result with finite-precision arithmetic.
