# Warpline: Binary-Level Tracing and Unified Evidence for Agentic GPU Kernel Optimization

> **Paper metadata**
>
> - **Authors:** Junyu Yin, Vinod Grover, Keren Zhou
> - **Published:** 2026-11-03
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2611.04331v2`
> - **Source URL:** https://arxiv.org/abs/2611.04331v2
> - **Edition:** arxiv:2611.04331v2
> - **Ingest source:** `README/Papers/pdfs/2026-yin-warpline-binary-level-tracing-unified-evidence.pdf`
> - **PDF SHA-256:** `44433c6445b6525959aade5d2d99ca4fc05d2001674073db081cce70a1ca731a`
> - **HTML SHA-256:** `90cef0ca712ae12c3ea69189c5bf3d56695bb29b039f4d6d0b4176aeca074467`
> - **Evidence Digest:** `f643d3589f9130c2f105decec90167ed501deba732919a7f7f4435bfd1dbf7d3`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits](./2026-lin-sol-execbench-speed-light-benchmarking-real.md) — cited in references (arXiv:2603.19173)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

marginparsep has been altered. topmargin has been altered. marginparwidth has been altered. marginparpush has been altered.

**The page layout violates the ICML style.**

Please do not change the page layout, or include packages like geometry, savetrees, or fullpage, which change it for you.

We’re not able to reliably undo arbitrary changes to the style. Please remove the offending package(s), or layout-changing commands and try again.

Warpline: Binary-Level Tracing and Unified Evidence for Agentic GPU Kernel Optimization

**Junyu Yin** ^1 **Vinod Grover** ^2 **Keren Zhou** ^1

(Footnote †: footnotetext: ^1George Mason University ^2NVIDIA. Correspondence to: Keren Zhou <kzhou6@gmu.edu>. Preprint.)

Figure 1: Warpline versus standard practice on the Llama-3.1-8B MLP up-projection GEMM in Triton. (1) Tracing with Proton changes 75% of the original SASS instructions and adds 111% more, with 13.7% tracing overhead; Warpline changes only 1%, adds 24%, and incurs 1.2% overhead. (2) Hardware profiles, traces, and code expose resource activity, execution timing, and program logic separately; Warpline’s unified timeline shows tensor-core utilization dips coinciding with MMA idling at each CTA switch, and its kernel summary provides an overview. (3) Standard practice can automate profiling but leaves instrumentation to experts; Warpline automates instrumentation as well as profiling, so the agent receives comprehensive evidence in every round.

## Abstract

LLM agents are becoming GPU kernel engineers, but they still tune kernels without seeing where the time goes. Hardware profilers report how busy each unit was, not where each warp’s time went; intra-kernel tracers can show it, but only with hand-placed probes and a recompilation that alters the very kernel being measured. We present Warpline, which gives agents this view automatically while leaving the kernel essentially unchanged. Warpline analyzes the binary to decide which events to record and inserts probes into the binary itself without recompilation or any manual step. It then aligns the trace with hardware profiling data on one unified timeline. Because it needs only the binary, it can regenerate this evidence for every new version of the kernel at whatever level the agent edits it (source, IR, or PTX), closing the optimization loop without human intervention. On NVIDIA B200, across 35 kernels in Triton, CuTe DSL, and CUDA C++, Warpline adds a median overhead of 1.2% and leaves a median 99.9% of executed instructions unchanged, whereas existing tracers have median overheads of 1.6% to 13.2% and leave only 4.6% to 32.7% unchanged. Warpline also traces closed-source kernels, which these tracers cannot. On 10 SOL-ExecBench problems, agents using Warpline spend less time and fewer model requests than a bare coding agent and NVIDIA’s Kernel Design Agents (KDA), yet lead both after every round in geometric mean and reach a 7.69$\times$ geometric-mean speedup, against 6.94$\times$ and 6.13$\times$. Two case studies further demonstrate that Warpline reveals hidden bottlenecks and provides actionable optimization insights.

## 1 Introduction

Developing high-performance tensor-core GPU kernels requires managing increasingly complex execution schedules Soi et al. (2026). Mechanisms such as warp specialization Bauer et al. (2011); Chen et al. (2026), software pipelining Huang et al. (2023), and asynchronous data movement and computation NVIDIA (2026c); Shah et al. (2024) enable greater overlap across warps and hardware units, but require coupled decisions about work partitioning, synchronization, buffering, and resource allocation. Coding agents Anthropic (2026); OpenAI (2025) can help explore this design space Ouyang et al. (2025); NVIDIA (2026j), but need rich performance context and optimization guidance Cheng et al. (2026); Gai et al. (2026). Without them, agents may waste their budget on changes that do not address the bottleneck Ran et al. (2026). Hardware profilers NVIDIA (2026k); NVIDIA (2026l) and intra-kernel tracers Zhou et al. (2026); NVIDIA (2026i); Huang & Wu (2025) provide detailed but isolated views of kernel execution (Figure 1). Using these observations together in an automated optimization loop presents three challenges.

**Low-overhead, high-fidelity intra-kernel tracing.** A useful trace should represent the kernel’s uninstrumented execution. Yet every probe executes extra instructions to read the clock and store a record, and these instructions compete with the kernel for hardware resources. Probes inserted into source code or IR Guan et al. (2025); Triton Developers (2026a) also participate in compilation and can change register allocation and instruction scheduling. The resulting trace may therefore describe an altered implementation rather than the original kernel Huang et al. (2026). Effective intra-kernel tracing must minimize recording overhead while preserving the original kernel’s execution behavior.

**Integrating isolated evidence.** Intra-kernel tracers show which operations each warp executes and when, while hardware profilers report aggregate metrics and hardware activity over time. These measurements come from separate runs, so aligning them on a unified timeline requires comparable execution across runs. Tracing must therefore add little overhead and preserve the original kernel’s behavior. Connecting the two views also requires understanding the program logic to associate hardware activity with specific phases of each warp’s execution. These connections help agents distinguish different causes of low utilization and choose the right optimization target.

**Keeping the optimization loop automatic.** As agents revise kernel implementations, performance evidence must remain both current and accessible. Source-level probes are tied to the implementation’s details, so structural rewrites may require an agent to inspect the new code and reposition probes. The unified timeline contains millions of execution events with hardware activity sampled over time. An image cannot expose this event-level detail, while reading the entire trace table is inefficient. Diagnosing a slowdown requires inspecting specific operations, following their dependencies, and checking hardware activity over the relevant interval. A fully automatic workflow therefore requires both instrumentation that adapts to code changes and queryable access to the resulting evidence.

We present Warpline, a fully automated framework that provides comprehensive performance evidence for agentic optimization of tensor-core GPU kernels. Warpline traces kernels at the binary level. It combines static and dynamic binary analysis to identify semantic events and inserts probes without source annotations or recompilation. The probes keep the original instruction order, and their recording, register use, and scheduling are planned together to limit overhead. Working on the binary also lets it support multiple programming languages and observe compatible closed-source kernels. Warpline then connects the traced events with hardware measurements and program logic in a unified timeline and a kernel summary. Our skill package Agent Skills (2026) guides a coding agent to inspect this evidence and implement optimizations at the source, IR, or PTX NVIDIA (2026n) level. An evaluator checks each candidate for correctness and performance, and every accepted kernel is traced again for the next round.

Figure 2: Overview of Warpline. Each box is numbered by the subsection and grey marks the existing hardware profiler. An accepted candidate becomes the next round’s kernel binary.

We evaluate our tracer on 35 kernels in Triton Tillet et al. (2019), CuTe DSL NVIDIA (2026f), and CUDA C++ NVIDIA (2026d), plus three closed-source kernels, on NVIDIA B200 NVIDIA (2026b). Across the open-source kernels, it incurs 1.2% median tracing overhead and preserves a median 99.9% of the original instructions. On 10 SOL-ExecBench Lin et al. (2026) problems, Warpline maintains a lead throughout optimization at lower cost. Its final kernels are 1.11$\times$ faster than a bare coding agent’s and 1.25$\times$ faster than KDA’s, in geometric mean. It also improves three production kernels by 1.22–1.58$\times$. Case studies show how Warpline uncovers hidden bottlenecks and translates the findings into code changes.

This paper makes three contributions:

- •

An automatic tracer that uses binary analysis to identify semantic events and inserts low-overhead probes while preserving execution behavior, supporting multiple programming frontends and closed-source kernels.

- •

A comprehensive evidence interface that combines intra-kernel events, hardware measurements, and program logic in a unified timeline and kernel summary, with a query API for targeted analysis.

- •

An automated optimization harness that regenerates evidence as kernels evolve and uses a dedicated skill package to guide agents in interpreting evidence, editing source code, IR, or PTX, and evaluating candidates.

## 2 Background

### 2.1 Execution Model of Modern Tensor-Core Kernels

Modern tensor-core kernels coordinate asynchronous data movement and matrix computation across cooperating warps. The _Tensor Memory Accelerator_ (TMA) transfers tiles between global and shared memory asynchronously, offloading address generation and data movement. Matrix multiply–accumulate (MMA) instructions similarly submit computation without waiting for its completion. On GPUs with _tensor memory_ (TMEM), accumulators can reside in dedicated on-chip storage. Warp specialization (WS) assigns data loading, MMA issuance, and epilogue processing to different warp groups. Software pipelining overlaps their work across tiles: a multistage shared-memory ring lets TMA load future operands while tensor cores consume the current stage, and accumulator buffering can overlap an epilogue with the next tile’s computation NVIDIA (2026h). Because issuance does not imply completion, synchronization must establish both data readiness and safe buffer reuse. Consumers wait for input transfers to complete; producers wait until consumers release the storage. An `mbarrier` tracks arrivals and asynchronous transaction completion. Repeated uses advance through phases, each completing once its expected arrivals and transactions have occurred NVIDIA (2026n).

### 2.2 GPU Compilation and Instrumentation

Kernel compilers lower source programs through language-specific intermediate representations (IRs) Lattner et al. (2021) into PTX. The PTX assembler (ptxas) selects instructions, allocates physical registers, and schedules instructions, producing executable SASS code packaged in a `cubin` binary NVIDIA (2026m); NVIDIA (2026a). Compilation can interleave operations from different source regions and introduce synchronization without explicit source statements. Source- and IR-level probes express high-level regions but participate in subsequent compilation. Binary instrumentation Villa et al. (2019) instead targets the final instructions without recompiling. It must explicitly manage resources and instruction dependencies to preserve register values and control flow. Because different programming frontends produce the same executable format, the binary provides a common instrumentation interface. It also enables observation of closed-source kernels whose source and compiler IR are unavailable.

## 3 Warpline

### 3.1 Overview

Warpline is a fully automated framework that provides comprehensive performance evidence to help coding agents optimize tensor-core kernels more effectively (Figure 2). It works on the kernel binary, so it accepts kernels from any language that compiles to it. From the captured binary, AutoTracer (§3.2) automatically generates its intra-kernel trace by binary analysis, while the Hardware Profiler collects hardware performance measurements. The Evidence Integrator (§3.3) then combines the trace, hardware measurements, and recovered program logic into comprehensive evidence as a unified timeline and a kernel summary. We develop query APIs and a skill package for the Agentic Optimizer (§3.4). The skills guide coding agents in querying and interpreting evidence and using it to optimize kernels through edits at the source, IR, or PTX level.

### 3.2 AutoTracer

#### 3.2.1 Program Cartographer

Conventional SIMT kernels assign the same computation to all warps, whereas WS kernels divide work among distinct warp groups. Planning probes therefore requires identifying which groups execute which code and how they interact with each other. We call these two aspects _program logic_. We recover this logic through abstract evaluation of SASS under the launch configuration. **Warp groups and work loops** are identified by following each warp’s control flow and grouping warps by reachable loops. **Barrier topology** connects these groups. The evaluation tracks barrier initialization and operands to relate waits to contributions from arrivals, copies, and commits.

We do not model all kernel behavior statically: static analysis has inherent limits, and modeling shared memory and inter-warp communication is complicated. Instead, we use an instrumented run to capture the shared-memory values used for warp dispatch and the register operands of synchronization instructions. To preserve soundness, these observations are reused only when static checks prove that they depend solely on the kernel and launch configuration. The run also records execution counts and lane participation, which guide the following Probe Graftor (§3.2.3) to reduce tracing overhead.

#### 3.2.2 Probe Plan

The Probe Plan associates semantic events with their SASS instructions and the PCs at which probes record them. We provide two recording levels here. _Lifetime_ records each warp’s start and end to reveal work distribution, execution overlap, and completion tails. _Pipeline_ adds work loops and events for data movement, tensor-core operations, and synchronization. These events show how cooperating warps progress through the pipeline. Events are recorded per warp as _spans_ or _instants_. A span brackets a region with start and end timestamps, such as a warp waiting at a barrier for its input data. An instant records the time just after an instruction. For issue and commit instructions, this timestamp marks submission rather than completion of asynchronous work.

Figure 3: AutoTracer on the Llama-3.1-8B Grattafiori et al. (2024) MLP up-projection GEMM kernel in Triton. **Top**: binary analysis yields the program logic, and the Probe Plan maps SASS instructions to semantic events. **Bottom**: one iteration of the MMA loop as instrumented by our Probe Graftor, against conventional per-event recording. Its five records take only 13 probe instructions, including 2 stores, instead of 25 including 5.

#### 3.2.3 Probe Graftor

Given the Probe Plan, the Probe Graftor inserts probes directly into the kernel binary without recompilation to preserve the original instructions and their order. The full plan and binary analysis let us coordinate recording, register use, and scheduling across probes. The following four optimizations exploit this information to reduce tracing overhead.

##### O1: Record compaction.

Beyond reading the clock, a probe requires additional SASS instructions to reserve buffer space, write an identifier, and advance the pointer. Our analysis groups probe points that a converged warp always executes into a _segment_, performing these instructions only once per segment. Each probe then records only its timestamp, with its identity determined statically by its position within the segment. When two events share a boundary, their clock reads are also merged.

##### O2: Instruction selection and scheduling.

Probes compete with the kernel for issue slots, execution pipelines, and scoreboards Huerta et al. (2025). We pack each segment’s records into wide stores of up to 16 bytes, reducing the number of store instructions issued. Because stores need not coincide with event boundaries, each may move to a later point within its segment where the uninstrumented kernel’s stall samples indicate low memory pressure or existing warp stalls. Every inserted instruction takes the smallest stall count its dependencies allow, and each store is tracked on a scoreboard the kernel never uses, or on the one it waits on least often.

##### O3: Register selection.

The Probe Graftor first uses registers unused by the kernel, then raises the declared count without reducing occupancy, and finally reuses registers proved dead by liveness analysis Huang et al. (2026). If none are available, it borrows live registers, saving their values to local memory and restoring them after recording. Per-warp recording allows buffer addresses and offsets to use uniform registers, avoiding additional general-purpose register pressure.

##### O4: Trace-buffer sizing.

Recording demand varies across warps, so uniformly sized buffers can waste global memory or wrap around and overwrite earlier events. Here we estimate an upper bound on per-warp demand from the dynamic run to retain all events without excessive allocation.

#### 3.2.4 A Running GEMM Example

Figure 3 illustrates AutoTracer on the Triton GEMM for Llama-3.1-8B’s MLP up projection. Static analysis splits the 12 warps into 2 groups. Warps 0–7 branch on their warp index to the epilogue, under a 240-register limit. Warps 8–11, under a 24-register limit, reach an indirect jump (`BRX`) whose index comes from shared memory. The dynamic run further captures the target each warp takes: warps 8–9 the load loop, warp 10 the MMA loop, and warp 11 code with no work loop. Static analysis also recovers the three-stage shared-memory ring between Load and MMA. TMA completion signals `full[s]` for MMA, while MMA’s committed arrival signals `empty[s]` for Load. The dynamic run here captures each wait’s stage and parity. The Probe Plan selects 22 events automatically. For example, the `TRYWAIT` at `0x1a90` and its retry branch form a span where MMA waits on `full[s]` for input tiles, while the `UTMALDG` at `0x2040` marks a TMA-issue instant. The bottom shows one iteration of the MMA loop instrumented by the Probe Graftor. The iteration is cut into two segments: the wait, with its begin and end, and the MMA issue with its commit. Each segment uses `UIADD3`, `MOV`, and `ULOP3` once for reservation, identification, and address advancement, respectively. Each event boundary records only its time, with one `CS2R.32`. A single 16-byte `STG.E.128` store is used once enough data have accumulated. Probes use dead registers `R8`–`R15` under the 24-register limit and unused uniform registers `UR76` and `UR78`.

### 3.3 Evidence Integrator

##### Hardware performance.

We use Nsight Compute (NCU) to collect hardware performance metrics, including 19 performance-monitor (PM) sampling time series. They can be divided into four groups. _Compute & Scheduler_ (4 series) covers tensor-core activity, issue activity, and the active and eligible warps per SM. _Memory System_ (6 series) covers tensor-memory activity, TMA request activity, shared-memory wavefronts and bank conflicts, and L2 and DRAM throughput. _Warp Stalls_ (6 series) counts the warps stalled on long and short scoreboards, on the local/global and MIO queue throttles, at barriers, and at memory barriers. _Runtime Resources_ (3 series) tracks the registers, shared memory, and tensor memory allocated per SM.

##### Unified timeline.

Each warp group is assigned a role based on the operations within its recorded work loops. Dependencies are recovered per barrier slot: each wait is paired with the arrivals, copies, and commits that complete the phase it observed. We keep a pairing only where the arrivals counted in the trace prove which phase that was.

Hardware measurements come from a separate run and so require alignment with the trace. We fit an affine mapping to align warp lifetime in the trace with the profiler’s active-warp series, then apply it to remaining hardware series. Because the traced run executes nearly the same instructions at nearly the same speed, the aligned series describe the traced execution.

##### Kernel summary.

The kernel summary combines program logic, hardware measurements, and trace analysis to provide an overview of the execution. The analysis shows where each role spends time and whether work is balanced across SMs. Using the recovered barrier topology, it also provides blame-shifting analysis Zhou et al. (2021a). For example, a hotspot analysis may flag a long MMA wait, while blame shifting reveals a late TMA submission by Load.

##### Query API.

Agents cannot easily extract detailed execution information from the timeline. Our query API provides access to the underlying events and hardware measurements, allowing agents to ask questions like how hardware activity changes during a particular phase. An agent can thus start from a finding in the summary and check it against the events behind it.

### 3.4 Agentic Optimizer

##### Skill-guided optimization.

Our skill package guides the agent from interpreting evidence to implementing and evaluating optimizations. The skills explain how to read the kernel summary, investigate execution details through the query API, and use hardware knowledge to form testable hypotheses. They also provide concrete instructions for turning optimization ideas into edits to source code, compiler IR, or PTX and using our evaluator to assess the results.

##### Validation and timing.

The evaluator checks kernel correctness on multiple inputs and measures latency using Hardware Event System through CUPTI NVIDIA (2026e). Parent and candidate measurements use ABBA ordering, with each round starting with warm-up and collecting medians from repeated kernel invocations, each preceded by an L2 flush. We compare geometric means of batch medians. A correct candidate is accepted only if its relative improvement exceeds the parent’s half-band, which is half the parent’s latency range divided by its median.

## 4 Evaluation

### 4.1 Experimental Setup

##### Environment and kernels.

We evaluate Warpline on kernels written in Triton Triton Developers (2026b), CuTe DSL NVIDIA (2026g), and CUDA C++, using NVIDIA B200 GPUs (148 SMs, `sm_100a`). Table 1 lists the software, the profilers compared, the agent models, and each study’s kernels by source and language.

Table 1: Experimental environment and kernels. The 10 SOL-ExecBench problems Lin et al. (2026) cover convolution, recurrence and scan, attention, quantized and dense GEMM, two each. The production and tutorial kernels come from the Triton repository. The cuBLAS and cuDNN kernels are closed source.

| Component             | Configuration                      |          |          |
| --------------------- | ---------------------------------- | -------- | -------- |
| GPU / target          | NVIDIA B200 / `sm_100a`            |          |          |
| CUDA driver / toolkit | 595.58.03 / 13.2                   |          |          |
| Nsight Compute        | 2026.1.1                           |          |          |
| CUPTI                 | 13.0.85                            |          |          |
| Triton / CuTe DSL     | 3.8.0 / 4.6.1                      |          |          |
| Proton / IKET         | with Triton 3.8.0 / CuTe DSL 4.6.1 |          |          |
| FlashInfer / Neutrino | `9c68e44` / `4a82cd2`              |          |          |
| Agent model           | Claude Sonnet 5.5, effort `xhigh`  |          |          |
| KDA reviewer          | GPT-6.1-sol, effort `xhigh`        |          |          |
| Kernel source         | Triton                             | CuTe DSL | CUDA C++ |
| _Profiling_           |                                    |          |          |
| SOL-ExecBench         | 10                                 | 10       | 10       |
| Production kernels    | 3                                  | –        | –        |
| Tutorial kernels      | 2                                  | –        | –        |
| cuBLAS                | nvJet GEMM                         |          |          |
| cuDNN                 | Flash-attention forward (SDPA)     |          |          |
| cuDNN                 | Implicit-GEMM convolution          |          |          |
| _Optimization_        |                                    |          |          |
| SOL-ExecBench         | 10                                 | 3        | 3        |
| Production kernels    | 3                                  | –        | –        |

### 4.2 Tracing Overhead and Fidelity

Figure 4: Tracing the 35 open-source kernels at the Pipeline level with AutoTracer, each language’s own tracer, and Neutrino. **Rows, top to bottom**: runtime overhead against the uninstrumented binary; instruction preservation ratio; the number of trace records per launch; and AutoTracer’s analysis and instrumentation time. Grey bands: noise across repeated runs of the uninstrumented binary.

AutoTracer operates on kernel binaries and is therefore independent of source language. We evaluate its overhead and fidelity against Proton Zhou et al. (2026) for Triton, IKET NVIDIA (2026i) for CuTe DSL, FlashInfer’s profiler Ye et al. (2025) for CUDA C++, and Neutrino Huang & Wu (2025), a PTX-level tracer supporting all three. The evaluation covers the 38 kernels in Table 1: 35 written in these languages and three closed-source library kernels, with comparisons restricted to each tracer’s supported kernels.

For the four baselines, we manually place probes at the Pipeline-level events of §3.2.2 wherever supported. Figure 4 (third row) reports record counts per launch. AutoTracer records 0.4–2.0 times as many events as the corresponding baseline, with per-tracer median ratios of 0.8–1.3, and records more events in 41 of 70 comparisons. These results support two observations: (1) automatic planning provides coverage comparable to manual instrumentation and (2) its overhead and fidelity advantages cannot be explained by systematically recording fewer events.

Figure 5: Kernel optimization over six rounds. (a) SOL efficiency on ten SOL-ExecBench problems implemented in Triton, with the geometric mean across problems shown first. (b) SOL efficiency of Warpline across Triton, CuTe DSL, and CUDA C++ implementations of three problems. (c) Speedup over the original implementation for three expert-written production kernels.

##### Overhead.

We time each kernel’s uninstrumented and instrumented binaries with the evaluator’s high-precision timer (§3.4). For uninstrumented latency $T_{0}$ and instrumented latency $T_{1}$, overhead is $(T_{1}-T_{0})/T_{0}\times 100\%$. IKET holds the CUPTI interface required by this timer, so we obtain its instrumented latency from the kernel duration in its trace. We report medians and ranges, because the other tracers’ overheads have outliers in both directions. AutoTracer’s overhead is low on every kernel (Figure 4, top): it ranges from $-$2.1% to 5.4%, with a median of 1.2%. The other tracers cost more and vary widely. Proton’s overhead ranges from $-$13.8% to 15.7% (median 4.8%), IKET’s from $-$40.5% to 19.0% (median 1.6%), FlashInfer’s from $-$45.0% to 368% (median 13.2%), and Neutrino’s from $-$41.6% to 228% (median 10.3%). AutoTracer’s overhead is $-2.1\%$ on Triton’s Mamba2 kernel, whose execution time fluctuates substantially: repeated uninstrumented runs vary from $-10\%$ to $+14\%$ around their mean. The other tracers also show several negative overheads, but these arise from changes to the program, as shown below.

##### Fidelity.

An original instruction counts as unchanged if the instrumented binary keeps its encoding and its order among the other original instructions. Branches whose targets shift only because code was inserted also count as unchanged. Instruction preservation is the fraction of unchanged instructions weighted by how often each one executes in the uninstrumented kernel (Figure 4, second row). Proton’s preservation ranges from 1.3% to 61.1% (median 9.9%), IKET’s from 8.4% to 88.7% (median 32.7%), FlashInfer’s from 2.1% to 42.0% (median 5.4%), and Neutrino’s from 0.6% to 71.7% (median 4.6%). One Proton build (the persistent GEMM) spills registers where the uninstrumented kernel does not. These tracers therefore trace a different program from the one they are meant to measure. Some of their builds even run more than 10% faster than the uninstrumented kernel with a preservation below 27%. AutoTracer inserts its probes into the compiled binary and leaves almost all original instructions untouched. Its preservation ranges from 99.4% to 100% with a median of 99.9%.

##### Closed-source kernels.

AutoTracer also traces closed-source kernels. Overhead is 0.21% for cuBLAS nvJet GEMM, 3.07% for cuDNN SDPA, and 0.32% for cuDNN convolution, with instruction preservation 99.85–99.99%. The compared tracers require source code or PTX and therefore cannot trace them.

##### Offline analysis cost.

To get an instrumented kernel, AutoTracer analyzes the binary and inserts probes automatically. This takes 13 to 77 s per kernel (median 30 s; Figure 4, bottom): the analysis takes 11 to 62 s (median 26 s) and the instrumentation 2 to 40 s (median 4 s). The median is under 1% of a 60-minute optimization round, and no one has to read the code or place probes.

Table 2: Optimization outcomes and agent activity on the ten problems. Speedup and SOL efficiency are geometric means across problems. Differences within 3% of Bare are counted as ties. KDA calls are shown as coding-agent calls plus reviewer calls.

|                           | Warpline         | Bare         | KDA          |
| ------------------------- | ---------------- | ------------ | ------------ |
| Speedup                   | **7.69$\times$** | 6.94$\times$ | 6.13$\times$ |
| SOL efficiency (%)        | **18.1**         | 16.3         | 14.5         |
| Wins/ties/losses vs. Bare | 6/4/0            | –            | 1/1/8        |
| Agent minutes / round     | **30.7**         | 33.5         | 59.9         |
| Model requests / round    | **44**           | 54           | 69 + 39      |
| Summary reads / round     | 7.0              | –            | –            |
| Trace queries / round     | 2.2              | –            | –            |
| NCU runs / round          | 0.22             | 0.75         | 2.57         |

### 4.3 Optimization Quality and Efficiency

We compare Warpline with a bare agent and KDA NVIDIA (2026j) on ten SOL-ExecBench problems implemented in Triton to evaluate whether it improves optimization quality and efficiency under a fixed budget. All three use the same prompt template and six rounds of up to 60 minutes each, with each round’s candidate evaluated by the same evaluator. The coding agent is Claude Sonnet 5.5 (`xhigh`); KDA additionally uses GPT-6.1-sol (`xhigh`) for review. Each SOL-ExecBench problem contains multiple workloads, and we use their geometric-mean latency as the problem’s latency. Because starting kernels differ across problems, we report _SOL efficiency_, defined as $\operatorname{GM}_{w}(T_{\mathrm{SOL},w}/T_{w})$, where $T_{w}$ is the measured latency for workload $w$ and $T_{\mathrm{SOL},w}$ is the benchmark’s speed-of-light latency bound on B200.

##### Optimization quality and progress.

Warpline achieves a 7.69$\times$ speedup over the starting kernels and 18.1% SOL efficiency, compared with 6.94$\times$ and 16.3% for Bare and 6.13$\times$ and 14.5% for KDA (Table 2). The advantage also appears earlier (Figure 5a): after two rounds, Warpline surpasses KDA’s six-round result; after four rounds, it surpasses Bare’s six-round result. Figure 5a also details each problem’s progress: Warpline finishes with six wins and four ties against Bare and ten wins against KDA, maintaining its lead over both from round 1 onward on most problems.

##### Agent cost and evidence use.

Warpline also achieves lower agent cost (Table 2). It averages 30.7 minutes and 44 model requests per round, compared with 33.5 minutes and 54 requests for Bare, and 59.9 minutes and 108 requests for KDA. The agent uses the supplied evidence, reading the kernel summary 7.0 times and querying the trace 2.2 times per round.

##### Other languages and production kernels.

Warpline improves SOL efficiency across the CuTe DSL and CUDA C++ implementations of all three problems, extending the gains observed in Triton (Figure 5b). For the expert-written production kernels in Triton, Figure 5c reports speedups over the original implementations: 1.22$\times$ on causal attention, 1.34$\times$ on MXFP8 GEMM, and 1.58$\times$ on SDXL convolution. Warpline thus works across languages and still finds speedups in kernels that experts have tuned.

### 4.4 Case Study 1: Bunched Epilogue Stores

Figure 6: Unified timelines of SDXL convolution before and after round 3. Hardware tracks show tensor-core utilization and L2 throughput from the uninstrumented kernel’s PM samples, aligned to the trace. Trace tracks show one CTA’s MMA and epilogue warps and the number of CTAs in epilogue. (1) Utilization drops and L2 throughput rises every 17 µs. (2) Within one CTA, the MMA warp issues few MMAs during each epilogue. (3) The drops coincide with nearly all 148 CTAs executing their epilogues. After the change, each epilogue spreads stores over about 11 µs.

This case comes from the third optimization round of SDXL convolution, an expert-written production kernel in Triton (Figure 5c). Looking only at the hardware profile, we observe 86% average tensor-core utilization, with dips to 55–75% lasting about 2 µs every 17 µs. These dips coincide with increased L2 throughput (Figure 6, marker 1). This pattern suggests operand starvation, motivating a deeper operand ring or a tile order with better L2 reuse. Yet the agent had already tested both in the previous round: a ninth ring stage left latency unchanged, and a different tile order changed it by less than 0.4%. The hardware profile thus points toward changes that fail to address the bottleneck. The trace alone shows that the epilogue slows the MMA warp, but not why. In each CTA, a tile’s epilogue takes about 2.4 µs and overlaps the MMA warp’s next tile. During it, the MMA warp issues about one MMA per microsecond instead of six (marker 2), although it waits neither for the epilogue (0.2% of its life) nor for its operands. Read alone, the trace shows no wait that explains the slowdown.

With Warpline, the agent diagnoses the drops by reading the hardware samples and the trace together. On the trace’s time axis, every drop falls where most CTAs are in their epilogue (marker 3). The CTAs run nearly in lockstep, so every MMA warp slows at once, and the whole GPU writes its output tiles in one burst, which is when L2 throughput rises. The agent therefore attributes the drops to the bunched epilogue stores, not to the operand loads, which the MMA warp does not wait for. The agent changed the epilogue to read the accumulator from tensor memory into registers, release it at once, and spread its four sub-tile stores over about 11 µs with short sleeps (After). The MMA warp then issues as fast during an epilogue as outside it, utilization stays at or above 88%, and the kernel runs in 151.6 µs instead of 154.6 µs.

### 4.5 Case Study 2: Compiler-Inserted Cluster Barriers

This case comes from round 6 of the same SDXL convolution, which runs in 146.4 µs with 91% average tensor-core utilization. Existing tools, even used together, cannot locate the cost left at the kernel’s end. A hardware profiler sees fence-stalled warps rising from 0.08 to about 2 per SM as the kernel completes (Figure 7, marker 1). But none of the stalled instructions ranks among the hottest, and the line table maps them to the kernel’s definition line, so the profile names no code to blame. A source-level tracer cannot see these microseconds at all. Its probes reach no further than the epilogue’s own code, which ends with the loop and the barrier invalidations after it. The CTA exits 3.6 µs after the loop ends (marker 2), but nothing after those invalidations has a statement to probe, so the tracer’s timeline stops there.

Warpline sees these microseconds because AutoTracer probes the final binary, not the source. About 1.2 µs after the last loop, all eight warps of both CTAs in the cluster run four rounds of cluster arrive and wait, about 0.7 µs each (marker 3). Triton’s 2-CTA lowering inserts these rounds into the PTX when the warp-specialized partitions end, and ptxas compiles each non-relaxed `barrier.cluster.arrive` into a GPU-wide memory fence (`MEMBAR.ALL.GPU`) followed by the cluster barrier. On the unified timeline, the profiler’s fence stalls track the number of CTAs in these rounds, which peaks at 80 of the 148 (marker 4). Apart from the barrier invalidations at its start, the code in this interval exists in neither the source nor the Triton IR, so only a PTX edit can change it. Guided by our trace and skills, the agent edits the PTX: it deletes three of the four rounds, relaxes the remaining one, and removes the barrier invalidations before exit. The time from the last loop to exit falls from 3.6 µs to 0.46 µs, and the kernel runs in 144.2 µs instead of 146.4 µs.

Figure 7: The SDXL convolution’s last microseconds before and after round 6: fence-stalled warps (hardware), CTAs in barrier rounds, and one CTA’s warps (trace). (1) Fence stalls at the kernel’s end. (2) 3.6 µs from the last loop (dashed) to exit. (3) Four compiler-inserted cluster-barrier rounds, each after a GPU-wide fence. (4) The fence stalls track the CTAs in these rounds. After the PTX edit, one relaxed round remains.

## 5 Related Work

### 5.1 GPU Performance Analysis

Performance models Williams et al. (2009); Yang et al. (2020) and hardware profilers NVIDIA (2026k) characterize resource efficiency by relating computation, data movement, and measured utilization to hardware limits. Application-level and context-sensitive profilers NVIDIA (2026l); Zhou et al. (2021a); Zhou et al. (2022a) associate execution costs with program regions and calling contexts, exposing expensive code paths. Diagnostic analyses Zhou et al. (2021b); Xia & Mellor-Crummey (2026); Zhou et al. (2022b) combine measurements with instruction dependencies or value patterns to identify stall sources and specific inefficiencies. Warpline complements these tools by correlating intra-kernel events, hardware-counter time series, and program logic through a unified timeline and a kernel summary, relating hardware utilization changes to the progress and dependencies of cooperating warps.

### 5.2 Intra-Kernel Tracing and Instrumentation

Source- and IR-level methods aikitoria (2026); Shen et al. (2018); Braun & Fröning (2019); Guan et al. (2025); Huang & Wu (2025); Zhou et al. (2026) insert probes during compilation, potentially altering compiler optimizations and kernel execution behavior. IKET NVIDIA (2026i) reserves resources and placeholders during compilation and replaces the placeholders with probes afterward. At the SASS level, SASSI and NVBit Stephenson et al. (2015); Villa et al. (2019) inject calls to probe routines, CUTracer CUTracer Contributors (2026) builds instruction analyses on NVBit, and Xtrace Huang et al. (2026) directly splices probes into compiled kernels to reduce tracing overhead. Warpline automatically identifies semantic events and inserts low-overhead probes into kernel binaries without source annotations or recompilation.

### 5.3 Automated GPU Kernel Optimization

Compiler-based approaches Chen et al. (2018); Zheng et al. (2020); Wu et al. (2025); Wu et al. (2026) search tensor programs and schedules using structured representations, cost models, and symbolic reasoning. Specialized compilers Huang et al. (2023); Chen et al. (2026); Soi et al. (2026) automate software pipelining and warp specialization to overlap computation and data movement. Learning-based approaches Baronio et al. (2026); Li et al. (2026); Dai et al. (2026) train code-generation models with correctness and performance feedback to improve iterative kernel optimization. Agentic workflows NVIDIA (2026j); Sun et al. (2026); Ran et al. (2026); Cheng et al. (2026); Davis et al. (2026); Li et al. (2025); Gai et al. (2026) combine reusable knowledge, search strategies, and profiling-based explanations to guide kernel generation. Warpline automatically regenerates comprehensive performance evidence as kernels evolve and exposes it through queries and skills to guide coding agents in a fully automated optimization loop.

## 6 Conclusion

We presented Warpline, which automatically gives coding agents comprehensive evidence of how tensor-core kernels execute, relating the progress of each warp to the activity of the hardware over time. On the kernels we evaluated, its tracing adds a median overhead of 1.2% and leaves at least 99.4% of executed instructions unchanged. On ten SOL-ExecBench problems, agents using Warpline produce final kernels 1.11$\times$ and 1.25$\times$ faster than a bare coding agent and KDA, in geometric mean. Extending AutoTracer beyond `sm_100a` is future work.

## References

- Agent Skills (2026) Agent Skills. Agent skills overview, 2026. URL `https://agentskills.io/home`. Accessed October 29, 2026.
- aikitoria (2026) aikitoria. Nanotrace: Unified tracing profiler and visualizer, 2026. URL `https://github.com/aikitoria/nanotrace`. Revision c4c6af9.
- Anthropic (2026) Anthropic. Claude Code: Overview, 2026. URL `https://code.claude.com/docs/en/overview`. Accessed October 29, 2026.
- Baronio et al. (2026) Baronio, C., Marsella, P., Pan, B., Guo, S., and Alberti, S. Kevin: Multi-turn RL for generating CUDA kernels. In _International Conference on Learning Representations_, pp. 83418–83452, 2026. URL `https://proceedings.iclr.cc/paper_files/paper/2026/hash/86ba836d4c5dd859d795a172911745e2-Abstract-Conference.html`.
- Bauer et al. (2011) Bauer, M., Cook, H., and Khailany, B. CudaDMA: Optimizing GPU memory bandwidth via warp specialization. In _Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis_, pp. 1–11. Association for Computing Machinery, 2011. doi: 10.1145/2063384.2063400. URL `https://dl.acm.org/doi/10.1145/2063384.2063400`.
- Braun & Fröning (2019) Braun, L. and Fröning, H. CUDA Flux: A lightweight instruction profiler for CUDA applications. In _Proceedings of the IEEE/ACM Performance Modeling, Benchmarking and Simulation of High Performance Computer Systems_, pp. 73–81, 2019. doi: 10.1109/PMBS49563.2019.00014. URL `https://ieeexplore.ieee.org/document/9059260/`.
- Chen et al. (2026) Chen, H., Fan, B., Collins, A., Hagedorn, B., Gaburov, E., Masuda, M., Brookhart, M., Sullivan, C., Knight, J., Zhang, Z., and Grover, V. Tawa: Automatic warp specialization for modern GPUs with asynchronous references. In _Proceedings of the IEEE/ACM International Symposium on Code Generation and Optimization_, pp. 255–267, 2026. doi: 10.1109/CGO68049.2026.11394849. URL `https://ieeexplore.ieee.org/document/11394849/`.
- Chen et al. (2018) Chen, T., Moreau, T., Jiang, Z., Zheng, L., Yan, E., Shen, H., Cowan, M., Wang, L., Hu, Y., Ceze, L., Guestrin, C., and Krishnamurthy, A. TVM: An automated end-to-end optimizing compiler for deep learning. In _13th USENIX Symposium on Operating Systems Design and Implementation_, pp. 578–594. USENIX Association, 2018. URL `https://www.usenix.org/conference/osdi18/presentation/chen`.
- Cheng et al. (2026) Cheng, K., Wang, L., Khuu, J., Saroufim, M., Chi, W., Wang, J., and Isaacson, J. KernelAgent: Hardware-guided GPU kernel optimization via multi-agent orchestration. PyTorch Blog, 2026. URL `https://pytorch.org/blog/kernelagent-hardware-guided-gpu-kernel-optimization-via-multi-agent-orchestration/`.
- CUTracer Contributors (2026) CUTracer Contributors. CUTracer, 2026. URL `https://github.com/facebookexperimental/CUTracer`. Revision 997d87a.
- Dai et al. (2026) Dai, W., Wu, H., Yu, Q., Gao, H.-a., Li, J., Jiang, C., Lou, W., Song, Y., Yu, H., Chen, J., Ma, W.-Y., Zhang, Y.-Q., Liu, J., Wang, M., Liu, X., and Zhou, H. CUDA Agent: Large-scale agentic RL for high-performance CUDA kernel generation. _arXiv preprint arXiv:2602.24286_, 2026. URL `https://arxiv.org/abs/2602.24286`.
- Davis et al. (2026) Davis, J. H., Rydzy, K., Ramesh, S., Nilay, A., Nichols, D., Raj, S., Jain, N., and Bhatele, A. KEET: Explaining performance of GPU kernels using LLM agents. _arXiv preprint arXiv:2605.04467_, 2026. URL `https://arxiv.org/abs/2605.04467`.
- Gai et al. (2026) Gai, J., Zhang, S., Bostrom, K., Huang, J., Patil, V., Fang, H., Wang, B., Rangwala, H., and Karypis, G. Optimizing CUDA like a human: Micro-profiling tools as expert surrogates for LLM-based GPU kernel optimization. _arXiv preprint arXiv:2606.26453_, 2026. URL `https://arxiv.org/abs/2606.26453`.
- Grattafiori et al. (2024) Grattafiori, A., Dubey, A., Jauhri, A., et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_, 2024. URL `https://arxiv.org/abs/2407.21783`.
- Guan et al. (2025) Guan, Y., Fang, Y., Zhou, K., Robeck, C., Ren, M., Yu, Z., Ding, Y., and Aziz, A. KPerfIR: Towards a open and compiler-centric ecosystem for GPU kernel performance tooling on modern AI workloads. In _19th USENIX Symposium on Operating Systems Design and Implementation_, pp. 205–220. USENIX Association, 2025. URL `https://www.usenix.org/conference/osdi25/presentation/guan`.
- Huang et al. (2023) Huang, G., Bai, Y., Liu, L., Wang, Y., Yu, B., Ding, Y., and Xie, Y. ALCOP: Automatic load-compute pipelining in deep learning compiler for AI-GPUs. In _Proceedings of Machine Learning and Systems_, volume 5, pp. 680–694, 2023. URL `https://proceedings.mlsys.org/paper_files/paper/2023/hash/d6cde2c1b161daa31be560d062cf2251-Abstract-mlsys2023.html`.
- Huang & Wu (2025) Huang, S. and Wu, C. Neutrino: Fine-grained GPU kernel profiling via programmable probing. In _19th USENIX Symposium on Operating Systems Design and Implementation_, pp. 331–355. USENIX Association, 2025. URL `https://www.usenix.org/conference/osdi25/presentation/huang-songlin`.
- Huang et al. (2026) Huang, Z., Zhang, K., Cui, W., Tan, H., Luo, L., Dewan, C., Li, S., and He, B. Xtrace: High-fidelity GPU intra-kernel tracing via binary-level instruction splicing. _arXiv preprint arXiv:2609.28769_, 2026. URL `https://arxiv.org/abs/2609.28769`.
- Huerta et al. (2025) Huerta, R., Shoushtary, M. A., Cruz, J.-L., and González, A. Dissecting and modeling the architecture of modern GPU cores. In _Proceedings of the 58th IEEE/ACM International Symposium on Microarchitecture_, pp. 369–384, 2025. doi: 10.1145/3725843.3756041. URL `https://dl.acm.org/doi/10.1145/3725843.3756041`.
- Lattner et al. (2021) Lattner, C., Amini, M., Bondhugula, U., Cohen, A., Davis, A., Pienaar, J., Riddle, R., Shpeisman, T., Vasilache, N., and Zinenko, O. MLIR: Scaling compiler infrastructure for domain specific computation. In _Proceedings of the IEEE/ACM International Symposium on Code Generation and Optimization_, pp. 2–14, 2021. doi: 10.1109/CGO51591.2021.9370308. URL `https://ieeexplore.ieee.org/document/9370308/`.
- Li et al. (2025) Li, H., Man, K., Kanuparthy, P., Chen, H., Sun, W., Tallam, S., Zhu, C., Zhu, K., and Qian, Z. TritonForge: Profiling-guided framework for automated Triton kernel optimization. _arXiv preprint arXiv:2512.09196_, 2025. URL `https://arxiv.org/abs/2512.09196`. Presented at the LLM4Code 2026 workshop.
- Li et al. (2026) Li, X., Sun, X., Wang, A., Li, J., and Shum, C. CUDA-L1: Improving CUDA optimization via contrastive reinforcement learning. In _International Conference on Learning Representations_, pp. 123922–123957, 2026. URL `https://proceedings.iclr.cc/paper_files/paper/2026/hash/c94bbbef466ab1b2cfa100e41413b3a8-Abstract-Conference.html`.
- Lin et al. (2026) Lin, E., Modi, S., Hari, S. K. S., Huang, Q., Ye, Z., Qin, N., Zhou, F., Zhang, Y., Wang, J., Damani, S., Peri, D., Xie, O., Kane, A., Maor, M., Behar, M., Cao, T., Mehta, R., Singh, V., Mailthody, V. S., Chen, T., Ye, Z., Chen, H., Chen, T., Grover, V., Chen, W., Liu, W., Chung, E., Ceze, L., Bringmann, R., Zeller, C., Lightstone, M., Kozyrakis, C., and Shi, H. SOL-ExecBench: Speed-of-light benchmarking for real-world GPU kernels against hardware limits. _arXiv preprint arXiv:2603.19173_, 2026. URL `https://arxiv.org/abs/2603.19173`.
- NVIDIA (2026a) NVIDIA. CUDA Binary Utilities, 2026a. URL `https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html`. Accessed October 29, 2026.
- NVIDIA (2026b) NVIDIA. NVIDIA Blackwell Tuning Guide, 2026b. URL `https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html`. Accessed October 29, 2026.
- NVIDIA (2026c) NVIDIA. CUDA programming guide: Asynchronous data copies, 2026c. URL `https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html`. Accessed October 29, 2026.
- NVIDIA (2026d) NVIDIA. CUDA Programming Guide, 2026d. URL `https://docs.nvidia.com/cuda/cuda-programming-guide/index.html`. Accessed October 29, 2026.
- NVIDIA (2026e) NVIDIA. CUDA Profiling Tools Interface (CUPTI), 2026e. URL `https://docs.nvidia.com/cupti/index.html`. Accessed October 29, 2026.
- NVIDIA (2026f) NVIDIA. CuTe DSL: Overview, 2026f. URL `https://docs.nvidia.com/cutlass/4.6.1/media/docs/pythonDSL/overview.html`. Version 4.6.1.
- NVIDIA (2026g) NVIDIA. CuTe DSL: Introduction, 2026g. URL `https://docs.nvidia.com/cutlass/4.6.1/media/docs/pythonDSL/cute_dsl_general/dsl_introduction.html`. Version 4.6.1.
- NVIDIA (2026h) NVIDIA. Efficient GEMM in CUDA, 2026h. URL `https://docs.nvidia.com/cutlass/4.6.1/media/docs/cpp/efficient_gemm.html`. Version 4.6.1.
- NVIDIA (2026i) NVIDIA. IKET profiling (in-kernel event tracing), 2026i. URL `https://docs.nvidia.com/cutlass/4.6.1/media/docs/pythonDSL/cute_dsl_general/iket_profiling.html`. Version 4.6.1.
- NVIDIA (2026j) NVIDIA. Kernel Design Agents (KDA), 2026j. URL `https://github.com/NVlabs/kda`. Revision acdd793.
- NVIDIA (2026k) NVIDIA. Nsight Compute: Profiling guide, 2026k. URL `https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html`. Accessed October 29, 2026.
- NVIDIA (2026l) NVIDIA. Nsight Systems: User guide, 2026l. URL `https://docs.nvidia.com/nsight-systems/UserGuide/index.html`. Accessed October 29, 2026.
- NVIDIA (2026m) NVIDIA. NVIDIA CUDA Compiler Driver NVCC, 2026m. URL `https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html`. Accessed October 29, 2026.
- NVIDIA (2026n) NVIDIA. Parallel Thread Execution ISA, 2026n. URL `https://docs.nvidia.com/cuda/parallel-thread-execution/index.html`. Accessed October 29, 2026.
- OpenAI (2025) OpenAI. Introducing Codex, 2025. URL `https://openai.com/index/introducing-codex/`.
- Ouyang et al. (2025) Ouyang, A., Guo, S., Arora, S., Zhang, A. L., Hu, W., Ré, C., and Mirhoseini, A. KernelBench: Can LLMs write efficient GPU kernels? In _Proceedings of the 42nd International Conference on Machine Learning_, volume 267 of _Proceedings of Machine Learning Research_, pp. 47356–47415. PMLR, 2025. URL `https://proceedings.mlr.press/v267/ouyang25a.html`.
- Perfetto Contributors (2026) Perfetto Contributors. Perfetto documentation, 2026. URL `https://github.com/google/perfetto/tree/v59.1/docs`. Version 59.1.
- Ran et al. (2026) Ran, D., Xie, S., Ji, M., Liu, A., Wu, M., Cao, Y., Guo, Y., Yu, H., Li, L., Hu, Y., Yang, W., and Xie, T. KernelBand: Steering LLM-based kernel optimization via hardware-aware multi-armed bandits. In _Proceedings of the 43rd International Conference on Machine Learning_, volume 306 of _Proceedings of Machine Learning Research_, pp. 103717–103738. PMLR, 2026. URL `https://proceedings.mlr.press/v306/ran26b.html`.
- Shah et al. (2024) Shah, J., Bikshandi, G., Zhang, Y., Thakkar, V., Ramani, P., and Dao, T. FlashAttention-3: Fast and accurate attention with asynchrony and low-precision. In _Advances in Neural Information Processing Systems_, volume 37, pp. 68658–68685, 2024. doi: 10.52202/079017-2193. URL `https://proceedings.neurips.cc/paper/2024/hash/7ede97c3e082c6df10a8d6103a2eebd2-Abstract-Conference.html`.
- Shen et al. (2018) Shen, D., Song, S. L., Li, A., and Liu, X. CUDAAdvisor: LLVM-based runtime profiling for modern GPUs. In _Proceedings of the International Symposium on Code Generation and Optimization_, pp. 214–227, 2018. doi: 10.1145/3168831.
- Soi et al. (2026) Soi, R., Yadav, R., Kjolstad, F., Aiken, A., Dehnavi, M. M., Garland, M., and Bauer, M. Optimal software pipelining and warp specialization for tensor core GPUs. In _20th USENIX Symposium on Operating Systems Design and Implementation_, pp. 1875–1890. USENIX Association, 2026. URL `https://www.usenix.org/conference/osdi26/presentation/soi`.
- Spector et al. (2025) Spector, B. F., Arora, S., Singhal, A., Parthasarathy, A., Fu, D. Y., and Ré, C. ThunderKittens: Simple, fast, and adorable kernels. In _International Conference on Learning Representations_, pp. 2097–2130, 2025. URL `https://proceedings.iclr.cc/paper_files/paper/2025/hash/05dc08730e32441edff52b0fa6caab5f-Abstract-Conference.html`.
- Stephenson et al. (2015) Stephenson, M., Hari, S. K. S., Lee, Y., Ebrahimi, E., Johnson, D. R., Nellans, D., O’Connor, M., and Keckler, S. W. Flexible software profiling of GPU architectures. In _Proceedings of the 42nd Annual International Symposium on Computer Architecture_, pp. 185–197, 2015. doi: 10.1145/2749469.2750375. URL `https://dl.acm.org/doi/10.1145/2749469.2750375`.
- Sun et al. (2026) Sun, Q., Han, J., Li, T., Tang, Z., Chen, S., Yang, F., Liu, A., Liu, X., and Liu, Y. KernelClaw: A multi-agent framework for GPU kernel optimization with dual-memory mechanisms. _arXiv preprint arXiv:2603.10085_, 2026. URL `https://arxiv.org/abs/2603.10085`.
- Tillet et al. (2019) Tillet, P., Kung, H. T., and Cox, D. Triton: An intermediate language and compiler for tiled neural network computations. In _Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages_, pp. 10–19, 2019. doi: 10.1145/3315508.3329973. URL `https://dl.acm.org/doi/10.1145/3315508.3329973`.
- Triton Developers (2026a) Triton Developers. Proton intra-kernel profiling, 2026a. URL `https://github.com/triton-lang/triton/blob/v3.8.0/third_party/proton/docs/intra-kernel.md`. Triton 3.8.0.
- Triton Developers (2026b) Triton Developers. Triton. GitHub repository, 2026b. URL `https://github.com/triton-lang/triton/releases/tag/v3.8.0`. Version 3.8.0; Accessed October 29, 2026.
- Villa et al. (2019) Villa, O., Stephenson, M., Nellans, D., and Keckler, S. W. NVBit: A dynamic binary instrumentation framework for NVIDIA GPUs. In _Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture_, pp. 372–383, 2019. doi: 10.1145/3352460.3358307. URL `https://dl.acm.org/doi/10.1145/3352460.3358307`.
- Williams et al. (2009) Williams, S., Waterman, A., and Patterson, D. Roofline: An insightful visual performance model for multicore architectures. _Communications of the ACM_, 52(4):65–76, 2009. doi: 10.1145/1498765.1498785.
- Wu et al. (2025) Wu, M., Cheng, X., Liu, S., Shi, C., Ji, J., Ao, M. K., Velliengiri, P., Miao, X., Padon, O., and Jia, Z. Mirage: A multi-level superoptimizer for tensor programs. In _19th USENIX Symposium on Operating Systems Design and Implementation_, pp. 21–38. USENIX Association, 2025. URL `https://www.usenix.org/conference/osdi25/presentation/wu-mengdi`.
- Wu et al. (2026) Wu, M., Jiang, X., Padon, O., and Jia, Z. Prism: Symbolic superoptimization of tensor programs. _arXiv preprint arXiv:2604.15272_, 2026. URL `https://arxiv.org/abs/2604.15272`.
- Xia & Mellor-Crummey (2026) Xia, Y. and Mellor-Crummey, J. LEO: Tracing GPU stall root causes via cross-vendor backward slicing. _arXiv preprint arXiv:2604.20032_, 2026. URL `https://arxiv.org/abs/2604.20032`. Accepted at SC 2026.
- Yang et al. (2020) Yang, C., Kurth, T., and Williams, S. Hierarchical Roofline analysis for GPUs: Accelerating performance optimization for the NERSC-9 Perlmutter system. _Concurrency and Computation: Practice and Experience_, 32(20):e5547, 2020. doi: 10.1002/cpe.5547.
- Ye et al. (2025) Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., and Ceze, L. FlashInfer: Efficient and customizable attention engine for LLM inference serving. In _Proceedings of Machine Learning and Systems_, volume 7, 2025. URL `https://proceedings.mlsys.org/paper_files/paper/2025/hash/dbf02b21d77409a2db30e56866a8ab3a-Abstract-Conference.html`.
- Zadouri et al. (2026) Zadouri, T., Hoehnerbach, M., Shah, J., Thakkar, V., and Dao, T. FlashAttention-4: Algorithm and kernel pipelining co-design for asymmetric hardware scaling. In _Proceedings of Machine Learning and Systems_, volume 8, pp. 912–926, 2026. URL `https://proceedings.mlsys.org/paper_files/paper/2026/hash/ae8b0b5838ba510daff1198474e7b984-Abstract-Conference.html`.
- Zheng et al. (2020) Zheng, L., Jia, C., Sun, M., Wu, Z., Yu, C. H., Haj-Ali, A., Wang, Y., Yang, J., Zhuo, D., Sen, K., Gonzalez, J. E., and Stoica, I. Ansor: Generating high-performance tensor programs for deep learning. In _14th USENIX Symposium on Operating Systems Design and Implementation_, pp. 863–879. USENIX Association, 2020. URL `https://www.usenix.org/conference/osdi20/presentation/zheng`.
- Zhou et al. (2021a) Zhou, K., Adhianto, L., Anderson, J., Cherian, A., Grubisic, D., Krentel, M., Liu, Y., Meng, X., and Mellor-Crummey, J. Measurement and analysis of GPU-accelerated applications with HPCToolkit. _Parallel Computing_, 108:102837, 2021a. doi: 10.1016/j.parco.2021.102837.
- Zhou et al. (2021b) Zhou, K., Meng, X., Sai, R., and Mellor-Crummey, J. GPA: A GPU performance advisor based on instruction sampling. In _Proceedings of the IEEE/ACM International Symposium on Code Generation and Optimization_, pp. 115–125, 2021b. doi: 10.1109/CGO51591.2021.9370339. URL `https://ieeexplore.ieee.org/document/9370339/`.
- Zhou et al. (2022a) Zhou, K., Anderson, J., Meng, X., and Mellor-Crummey, J. Low overhead and context sensitive profiling of GPU-accelerated applications. In _Proceedings of the 36th ACM International Conference on Supercomputing_, pp. 1:1–1:13, 2022a. doi: 10.1145/3524059.3532388. URL `https://dl.acm.org/doi/10.1145/3524059.3532388`.
- Zhou et al. (2022b) Zhou, K., Hao, Y., Mellor-Crummey, J., Meng, X., and Liu, X. ValueExpert: Exploring value patterns in GPU-accelerated applications. In _Proceedings of the 27th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_, pp. 171–185, 2022b. doi: 10.1145/3503222.3507708. URL `https://dl.acm.org/doi/10.1145/3503222.3507708`.
- Zhou et al. (2026) Zhou, K., Zhong, T., Wu, H., Lee, J., Guan, Y., Ding, Y., Robeck, C., Fang, Y., Niu, J., and Tillet, P. Proton: Towards multi-level, adaptive profiling for Triton. In _Proceedings of the IEEE/ACM International Symposium on Code Generation and Optimization_, pp. 493–506, 2026. doi: 10.1109/CGO68049.2026.11395207. URL `https://ieeexplore.ieee.org/document/11395207/`.

## AI Usage Disclosure

We used AI tools, including Claude Code and ChatGPT, during the development of Warpline and preparation of this manuscript. The authors determined the research questions, system design, and experimental protocol, and reviewed and validated all AI-assisted work. Kernels produced by the LLM agents evaluated in our optimization study were checked by our deterministic evaluator. The authors take full responsibility for the content of this paper.

## Appendix A Reading the Unified Timeline

Each figure in this section is a screenshot of a Warpline trace in the Perfetto UI Perfetto Contributors (2026), cropped to the tracks we discuss, with a legend of the instant events added.

##### Layout.

Hardware tracks come first. They are the PM series of §3.3 (Appendix B.5). Figure A.1 shows all 19. The other figures pin some of them above the warps. The trace follows as a tree of kernel, SM, CTA slot, role, and warp. A slot is one place for a CTA on an SM, so the CTAs that run on an SM one after another share a slot. A role track carries its name, its warps, and its register limit, for example `load:warps 8-9, MAXREG 24`. A warp’s spans nest: its lifetime (`warp`), its work loops, and the events inside them. An instant has no duration and appears as a chevron.

##### Names.

Each name says whose event it is, so a producer’s name matches the waits it ends. A `TMA load` completes a `wait TMA`, an `MMA commit` completes a `wait MMA`, and a `softmax2 arrive` completes a `wait softmax2`.

##### Arrows and arguments.

Selecting a slice shows its arguments (Table A.1) in the details panel and draws its dependency arrows. An arrow starts at a contribution (a copy, a commit, or an arrival) and ends where the wait it completed returned.

##### The last nanosecond of a wait.

An arrow into a wait should end where the wait completes, but Perfetto attaches it to the start of the slice. We therefore split the last nanosecond off each such wait as a separate slice with the same name and arguments, and end the arrow on it. Figure A shows one such wait.

Figure 8: The epilogue’s `wait MMA` of Figure A.1. Left: the selected `MMA commit` and its arrow, which ends where the wait returns. Right: 20 ns around that point; the wait’s last nanosecond (selected) is a slice of its own, and the arrow ends on it.

### A.1 Example Timelines

##### The whole kernel.

Figure A.1 shows the GEMM of §3.2.4 at full length. This view shows whether the hardware stays busy, how the kernel starts and drains, and how many CTAs each SM runs. All 19 PM series are pinned at the top in their four groups. Below them, SM 0 runs one CTA after another in its single slot. Warps 0–7 are the epilogue, warps 8–9 load, and warp 10 issues the MMAs. Warp 11 does no work: its branch only sets its register limit and waits at two CTA barriers.

Figure 9: The whole Triton GEMM of §3.2.4. Top: the 19 PM series. Bottom: SM 0’s slot and its four role groups, collapsed.

##### One buffer stage between load and MMA.

Figure A.1 zooms into the same GEMM and follows one stage of the three-stage shared-memory buffer of Figure 3 through two uses. Warp 8 loads the stage’s A and B tiles with two `TMA load`s, while warp 9, the other load warp, only waits with it. When both copies have landed, `full[0]` completes and ends the MMA warp’s `wait TMA`, and the arrow starts at the later load. The MMA warp then issues its MMAs on the stage and commits. The `MMA commit` completes `empty[0]` and ends the `wait MMA` of both load warps, after which warp 8 loads the stage again.

Figure 10: Two uses of stage 0 of the shared-memory buffer in the Triton GEMM: load warps 8–9 and MMA warp 10 of one CTA on SM 0.

##### Reading one dependency.

Figure A.1 zooms into the production MXFP8 GEMM in Triton, which keeps two accumulators in tensor memory so that the epilogue of one tile overlaps the MMAs of the next. The selected slice is the last nanosecond of the epilogue’s `wait MMA`, and its arrow comes from the `MMA commit` that ends the MMA warp’s tile. After the wait the epilogue drains that accumulator with CTA barriers and TMA stores, while the MMA warp works on the next tile in the other accumulator. Below the timeline are the wait’s arguments, explained in Table A.1: `stage` says which accumulator it waited for, and `from warp` names the MMA warp ($6\times 8+6$). Warps 4–5 do no work, like warp 11 in Figure A.1.

Table 3: Arguments of a trace slice. A probe reads the clock after its instruction, not at it, so the trace bounds when an arrow’s source issued instead of giving one time.

| Argument      | Meaning                                               |
| ------------- | ----------------------------------------------------- |
| `cta`         | the CTA’s index in the grid                           |
| `sm`          | the SM the CTA ran on                                 |
| `global_warp` | CTA index $\times$ warps per CTA $+$ warp index       |
| `role`        | the role’s index; its track gives the name            |
| `category`    | the event (Table 4)                                   |
| `begin_pc`    | the SASS address whose probe records the start        |
| `end_pc`      | the SASS address whose probe records the end          |
| `source`      | the file and line, from the binary’s line table       |
| `waits for`   | what completes the wait’s barriers (Appendix B.3)     |
| `status`      | `proved`, `observed`, or `unknown` (Appendix B.3)     |
| `barrier`     | the barriers it waits on, completes, or arrives on    |
| `stage`       | which barrier of a ring this instance used            |
| `generation`  | the phase it observed or counts toward (Appendix B.4) |
| `from warp`   | the global warp of the arrow’s source                 |
| `from_t0_ns`  | the start of the arrow’s source                       |
| `from_lo_ns`  | the earliest time the source can have issued          |
| `from_hi_ns`  | the latest time the source can have issued            |

Figure 11: The production MXFP8 GEMM in Triton: 2 µs of CTA 6 on SM 0 at the boundary of two tiles, one warp per role. The last nanosecond of the epilogue’s `wait MMA` is selected; bottom left, its arguments.

##### A closed-source kernel.

Figure A.1 shows cuDNN’s flash-attention forward kernel (SDPA), which ships without source. From its binary Warpline recovers the roles and their register limits: two softmax warpgroups, a correction warpgroup, and one warp each for MMA, load, epilogue, and scheduling. The names outline the pipeline. The correction warp waits on softmax1 and softmax2 in turn, the epilogue warp waits on correction, and the scheduler warp waits on a ring that all six other roles arrive on. The selected `MMA commit` holds commits to two barriers, and its arrows end the `wait MMA` of softmax2 and of correction.

Figure 12: cuDNN’s flash-attention forward (SDPA), closed source: 4 µs of CTA 6 on SM 0, one warp of each of its seven roles, an `MMA commit` selected.

##### CuTe DSL.

Figure A.1 shows CUTLASS’s FMHA, written in CuTe DSL and compiled by a different compiler than Triton. Its roles resemble cuDNN’s: two softmax warpgroups, correction, MMA, load, and epilogue. Warp 15 runs no work loop and no classified instruction, so its role is `idle`. The selected `softmax1 arrive` completes phases that softmax2 and the MMA warp wait on, and its arrows end their `wait softmax1`. The correction warp’s `wait mma+softmax2` is on a barrier that both of these roles arrive on.

Figure 13: CUTLASS’s FMHA in CuTe DSL: 3 µs of CTA 3 on SM 0, one warp per role, a `softmax1 arrive` selected.

##### CUDA C++.

Figure A.1 shows an NVFP4 GEMM in CUDA C++ that the agent wrote during optimization. Besides its load, MMA, and epilogue warps it has a `transform` role of four warps that read shared memory and write shared or tensor memory. The kernel sets no per-role register limit, so no label shows `MAXREG`. The epilogue warps alternate between long waits for the MMAs and bursts of TMA stores. CTA 7 on SM 1 goes through the same phases at nearly the same times.

Figure 14: An NVFP4 GEMM in CUDA C++ written by the agent: 7 µs of CTA 6 on SM 0 and CTA 7 on SM 1, one warp per role.

##### Two CTAs of a cluster.

Figure A.1 shows a Triton GEMM whose MMAs span the two CTAs of a cluster. One CTA of the pair issues each MMA for both, so the MMA warp of CTA 7 runs no MMA loop. Both epilogues wait for the MMAs and then drain at the same time. Here the PM series follow the tile boundary: Tensor Core Activity drops in the sample that holds the MMA warp’s pause between its two tile loops, and TMA activity peaks in the sample before it.

Figure 15: A Triton GEMM with 2-CTA MMAs: CTA 6 on SM 0 and CTA 7 on SM 1 of one cluster across a tile boundary, the epilogue, load, and MMA roles.

## Appendix B How the Evidence Is Derived

### B.1 Events

Table 4 lists the events the Probe Plan finds in SASS. The Lifetime level records only the warp span, and the Pipeline level records every row. Consecutive instructions of one event in a basic block become one slice, an instant for a single instruction and a span otherwise. They are split wherever an instruction between them may wait. A warp span runs from the function’s first instruction to its last `EXIT`, a loop span from the loop’s entry to its exit, and a wait span from the first attempt of `SYNCS.PHASECHK` to the point where success is proved.

Table 4: SASS instructions and the events they become.

| Category          | Slice name         | SASS                                                                                     | Kind            |
| ----------------- | ------------------ | ---------------------------------------------------------------------------------------- | --------------- |
| _Lifetime level_  |                    |                                                                                          |                 |
| `WARP`            | `warp`             | the function’s first instruction; every `EXIT`                                           | span            |
| _Pipeline level_  |                    |                                                                                          |                 |
| `LOOP`            | `loop` $n$         | a natural loop with a back edge that is not a retry edge                                 | span            |
| `WAIT_PHASE`      | `wait` $X$         | `SYNCS.PHASECHK` (try-wait, test-wait) and the back edges taken when it fails            | span            |
| `WAIT_CHECK`      | `check` $X$        | an in-place `SYNCS.PHASECHK` on another barrier than its retry region’s                  | span            |
| `TMEM_ALLOC`      | `tmem alloc`       | `UTCATOMSWS.FIND_AND_SET`                                                                | span            |
| `TMA_ISSUE`       | `TMA load`         | `UTMALDG`; `UBLKCP` and `UBLKRED` into shared memory                                     | instant or span |
| `MMA_ISSUE`       | `MMA`              | `UTCHMMA`, `UTCIMMA`, `UTCQMMA`, `UTCOMMA`, `UTCMXQMMA`                                  | instant or span |
| `TMEM_COPY_ISSUE` | `tmem copy`        | `UTCCP`, `UTCSHIFT`                                                                      | instant or span |
| `COMMIT`          | `MMA commit`       | `UTCBAR`                                                                                 | instant or span |
| `STORE_ISSUE`     | `TMA store`        | `UTMASTG`, `UTMAREDG`; `UBLKCP` and `UBLKRED` into global memory                         | instant or span |
| `STORE_COMMIT`    | `TMA store commit` | `UTMACMDFLUSH` that a store issue reaches                                                | instant or span |
| `STORE_COMPLETE`  | `TMA store wait`   | `DEPBAR.LE SB0, $N$` that a store commit reaches                                         | span            |
| `COPY_ISSUE`      | `cp.async`         | `LDGSTS`                                                                                 | instant or span |
| `COPY_COMMIT`     | `cp.async commit`  | `LDGDEPBAR`                                                                              | instant or span |
| `COPY_COMPLETE`   | `cp.async wait`    | `DEPBAR.LE SB0, $N$` that a cp.async commit reaches                                      | span            |
| `MMA_SYNC`        | `mma.sync`         | `HMMA`, `IMMA`, `DMMA` (issue only)                                                      | instant or span |
| `ARRIVE`          | $R$ `arrive`       | `SYNCS.ARRIVE.TRANS64[.RED].A1T0`                                                        | instant or span |
| `CP_ASYNC_ARRIVE` | `cp.async arrive`  | `ARRIVES`; `SYNCS.ARRIVE.TRANS64.RED.A0T1`; a site the cubin lists as a cp.async arrival | instant or span |
| `CLC_QUERY`       | `CLC query`        | `UGETNEXTWORKID`                                                                         | instant or span |
| `CLUSTER_ARRIVE`  | `cluster arrive`   | `UCGABAR_ARV`                                                                            | instant or span |
| `CLUSTER_WAIT`    | `cluster wait`     | `UCGABAR_WAIT`                                                                           | span            |
| `CTA_BARRIER`     | `CTA barrier`      | `BAR.SYNC`, `BAR.RED`                                                                    | span            |

$X$: what completes the barrier (Appendix B.3). $R$: the roles whose warps run the arrival.

### B.2 Warp Roles

Table 5: Role naming. Top: instruction classes. Bottom: the ordered rules over the classes $C$ of a role’s own code and $C_{L}$ of its part inside work loops, with the work such a role usually does. The first rule that holds names the role.

| Class      | SASS                                                        | Class          | SASS                         |
| ---------- | ----------------------------------------------------------- | -------------- | ---------------------------- |
| `mma`      | `UTCHMMA`, `UTCIMMA`, `UTCQMMA`, `UTCOMMA`, `UTCMXQMMA`     | `max`          | `FMNMX`, `FMNMX3`            |
| `load`     | `UTMALDG`; `UBLKCP`, `UBLKRED` into shared memory; `LDGSTS` | `ldtm`, `sttm` | `LDTM`, `STTM`               |
| `reduce`   | `UTMAREDG`                                                  | `ldg`          | `LDG`                        |
| `store`    | `UTMASTG`; `UBLKCP`, `UBLKRED` into global memory; `STG`    | `lds`, `sts`   | `LDS`, `LDSM`; `STS`, `STSM` |
| `mma_sync` | `HMMA`, `IMMA`, `DMMA`                                      | `clc`          | `UGETNEXTWORKID`             |
| `ex2`      | `MUFU.EX2`                                                  |                |                              |

|     | Name         | Rule                                                                   | Usual work                                                          |
| --- | ------------ | ---------------------------------------------------------------------- | ------------------------------------------------------------------- |
| 1   | `mma`        | $\texttt{mma}\in C$                                                    | issues the tensor-core MMAs and commits them to barriers            |
| 2   | `compute`    | $\texttt{mma\_sync}\in C$                                              | multiplies with `mma.sync` and accumulates in registers             |
| 3   | `softmax`    | $\texttt{ldtm},\texttt{ex2},\texttt{max}\in C$                         | computes the softmax of attention scores held in tensor memory      |
| 4   | `load`       | $\texttt{load}\in C\lor(\texttt{ldg}\in C\land\texttt{store}\notin C)$ | copies operands to shared memory, or loads indices or page tables   |
| 5   | `reduce`     | $\texttt{reduce}\in C\land\texttt{store}\notin C$                      | reduces into global memory by TMA (dQ in attention backward)        |
| 6   | `correction` | $\texttt{ldtm},\texttt{sttm}\in C_{L}$                                 | rescales the output in tensor memory when a row maximum grows       |
| 7   | `epilogue`   | $\texttt{store}\in C\lor\texttt{ldtm}\in C$                            | moves the result from tensor memory to global memory                |
| 8   | `scheduler`  | $\texttt{clc}\in C$                                                    | asks cluster launch control for the next tile                       |
| 9   | `transform`  | $\texttt{lds}\in C\land(\texttt{sts}\in C\lor\texttt{sttm}\in C)$      | rewrites data from shared memory, e.g. to dequantize it             |
| 10  | `other`      | none above, but a work loop or a class                                 | work no rule identifies, e.g. a static scheduler or a barrier relay |
| 11  | `idle`       | no work loop and no class                                              | no work                                                             |

_Profiles._ The static analysis groups warp positions (the CTA’s rank in its cluster and the warp’s index in the CTA) by the set of work loops they run. A loop that only repeats a wait or a retry is not a work loop. A profile is split further at a branch that sends its warps to different work loops, and where its warps wait on different barriers.

_Assignment._ In the timed run, each warp takes the profile whose work loops and events match what it recorded. If several match, the role is undecided and named by their names joined with `|`; a warp that recorded only its warp span is then idle.

_Naming._ A role is named from the code only its warps run, by the first rule of Table 5 that holds. The names are the ones that warp-specialized kernels such as CUTLASS NVIDIA (2026g), FlashAttention Shah et al. (2024); Zadouri et al. (2026), and ThunderKittens Spector et al. (2025) give their warps. Roles of one name in a CTA are numbered from 1 (`softmax1`, `softmax2`), and a kernel with one role names it `all`. The track label adds the role’s warps and its `USETMAXREG` limit where the static analysis determines it.

### B.3 Barriers

The static analysis finds each mbarrier object, a shared-memory offset in a CTA, at its initialization. A _barrier_ is the set of objects that one wait instruction may wait on, merged across all waits; objects the dynamic run observed at an unresolved wait are merged the same way. A barrier with objects at several offsets is a ring and gets the id `R$n$`, one at a single offset gets `B$n$`, and the cluster barrier is `cluster`. What completes a barrier names it: `TMA` for a copy, `MMA` for a tensor-core commit, `CLC` for a cluster launch control query, `cp.async` for a cp.async arrival, and the arriving roles for a software arrival. The `status` argument is `proved` if the static analysis names every barrier, `observed` if the dynamic run supplied some, and `unknown` if none is named.

```
0a60  SYNCS.EXCH.64 URZ, [UR7+0x240a0], UR4  init s=0
0a70  SYNCS.EXCH.64 URZ, [UR7+0x240a8], UR4  init s=1
0a80  SYNCS.EXCH.64 URZ, [UR7+0x240b0], UR4  init s=2
      ...                                   MMA loop
19f0  UIADD3 UR5, UR5, 0x1                  s+1
1a10  UISETP.NE.U32.AND UP0, UR5, 0x3
1a40  USEL UR5, UR5, URZ, UP0               wrap at 3
1a60  ULEA UR15, UR5, UR7, 0x3              UR7+8s
1a90  SYNCS.PHASECHK.TRANS64.TRYWAIT P0,
          [UR15+0x240a0], R3                wait full[s]
      ...
1c20  UIADD3 UR6, UR15, 0x24080             empty[s]
1ca0  UTCBAR [UR6], URZ                     commit
```

Figure 16: SASS of ring `R4` in the GEMM of §3.2.4, abridged: guards and unused operands are dropped and comments added. The register `R3` holds the parity the wait tests and is unrelated to ring `R3`.

Figure 16 shows ring `R4` of the GEMM of §3.2.4. Three initializations set up objects 8 bytes apart. In the MMA loop `UR5` counts the stage $s$ and wraps at 3, and the wait at `0x1a90` reads `UR7$+8s$`, so it may wait on any of the three objects and they form one ring. The load warp’s copies complete it, so the wait is named `wait TMA`. The commit at `0x1ca0` arrives on the matching object of a second ring, `R3`, which the load warp waits on as `wait MMA`. The object each execution of the wait names becomes the slice’s `stage`.

### B.4 Dependencies

A _slot_ is one mbarrier of one CTA. It is reused many times, and each use is a _phase_. Copies, commits and arrivals complete a phase, and waits wait for it. A wait only checks whether the phase number is even or odd. So to draw an arrow the trace must find out which phase a wait saw and what completed that phase. We draw an arrow only where both answers are certain.

_Which phase a wait saw._ Phases are numbered $0,1,2,\ldots$, and a slot completes one after $N$ arrivals. A warp’s waits on one slot see later and later phases, so its $k$-th wait (from $k=0$) saw at least phase $g=g_{0}+k$, its _generation_. Here $g_{0}=-1$ if the slot starts free and $g_{0}=0$ otherwise, and the parity each wait checks must match $g$. Since a wait checks only parity, it may instead have seen phase $g+2$ or later. Phase $g+2$ is complete only after $(g+3)N$ arrivals. So if fewer arrivals can have issued by the time the wait ended, the wait saw phase $g$.

_What completed a phase._ All records of one SM share one clock, so the arrivals on a slot can be put in order. The first $N$ belong to phase 0, the next $N$ to phase 1, and so on. A copy belongs to the phase of the last expect-tx arrival its warp made before it. We trust the line between phases $k$ and $k+1$ only if a wait that saw phase $k$ ended before anything in phase $k+1$ can have issued. A phase keeps its contributions only if both of its lines are trusted.

_Admission._ The counting above is only right if no arrival is missed or put on the wrong slot. So a slot is used only if its arrivals per phase are known, its arrivals add up to whole phases, every instruction that uses it computes its address from values fixed by the code path (such as a loop counter) and not from loaded data, and every warp that uses it records each use.

### B.5 PM Series and Their Alignment

Table 6 lists the 19 PM series of §3.3. Nsight Compute NVIDIA (2026k) samples them on the uninstrumented binary. We normalize every series to the SM level for easier reading.

Table 6: The 19 PM series by group: the track name, the unit after normalization, what Nsight Compute reports (a mean over SMSPs, TPCs, or SMs, or a GPU total), and the base metric, requested as `pmsampling:` with the suffix of its unit.

| Series                              | Unit             | Reported as | Base metric                                                                 |
| ----------------------------------- | ---------------- | ----------- | --------------------------------------------------------------------------- |
| _Compute & Scheduler_               |                  |             |                                                                             |
| Tensor Core Activity                | % of peak        | –           | `sm__pipe_tensor_cycles_active_realtime`                                    |
| Issue Activity                      | % of peak        | –           | `smsp__issue_active`                                                        |
| Active Warps / SM                   | warps            | SMSP mean   | `smsp__warps_active`                                                        |
| Eligible Warps / SM                 | warps            | SMSP mean   | `smsp__warps_eligible`                                                      |
| _Memory System_                     |                  |             |                                                                             |
| TMEM Activity                       | % of peak        | –           | `sm__mem_tensor_cycles_active_realtime`                                     |
| TMA L1TEX$\rightarrow$XBAR Activity | % of peak        | –           | `l1tex__m_l1tex2xbar_req_cycles_active_op_tma`                              |
| Shared Memory Wavefronts / SM       | wavefronts/cycle | GPU total   | `l1tex__data_pipe_lsu_wavefronts_mem_shared`                                |
| Shared Memory Bank Conflicts / SM   | conflicts/cycle  | GPU total   | `l1tex__data_bank_conflicts_pipe_lsu_mem_shared`                            |
| L2 Throughput                       | % of peak        | –           | `lts__throughput_realtime`                                                  |
| DRAM Throughput                     | % of peak        | –           | `dram__throughput`                                                          |
| _Warp Stalls_                       |                  |             |                                                                             |
| Long Scoreboard Warps / SM          | warps            | SMSP mean   | `smsp__warps_issue_stalled_long_scoreboard`                                 |
| Short Scoreboard Warps / SM         | warps            | SMSP mean   | `smsp__warps_issue_stalled_short_scoreboard`                                |
| LG Throttle Warps / SM              | warps            | SMSP mean   | `smsp__warps_issue_stalled_lg_throttle`                                     |
| MIO Throttle Warps / SM             | warps            | SMSP mean   | `smsp__warps_issue_stalled_mio_throttle`                                    |
| Barrier Warps / SM                  | warps            | SMSP mean   | `smsp__warps_issue_stalled_barrier`                                         |
| Membar Warps / SM                   | warps            | SMSP mean   | `smsp__warps_issue_stalled_membar`                                          |
| _Runtime Resources_                 |                  |             |                                                                             |
| Registers Allocated                 | % of SM capacity | TPC mean    | `tpc__sm_rf_registers_allocated_shader_cs_realtime`                         |
| Shared Memory Allocated             | % of SM capacity | TPC mean    | `tpc__l1tex_sram_bytes_mem_untagged_data_shared_allocated_compute_realtime` |
| TMEM Allocated                      | % of SM capacity | SM mean     | `sm__mem_tensor_bytes_allocated_realtime`                                   |

##### Time alignment.

The series and the trace come from different runs, so their times must be aligned. Both runs show how many warps are running per SM over time. The profiler samples this as Active Warps / SM. The trace gives it by counting the warps running at each moment and dividing by the number of SMs. We place every series on the trace with one map $t_{\mathrm{trace}}=a+b\,t_{\mathrm{profile}}$ and fit $a$ and $b$ by least squares so that the two curves agree. Here $t_{\mathrm{profile}}$ is a sample’s time since the kernel started in its replay pass and $t_{\mathrm{trace}}$ is time since the first warp started.

## Appendix C Optimization Prompts

Every round of every arm receives one prompt rendered from one template. The arms differ in one sentence, and the rounds differ only in the round number and the round’s paths. Below is round 1 of the gated-delta-rule problem, with paths abbreviated as $\langle\cdot\rangle$.

> Optimize `sol_gated_delta_rule_suite` for every workload of the problem on an NVIDIA B200. Achieve the lowest GPU execution time you can under the provided evaluation conditions while preserving correctness.
>
> This is round 1 of 6 of the optimization loop, and it has 60 minutes from when you start. When you finish, or when its time is up, the candidate you left in the workspace is evaluated against the current best implementation. Spend this round on one promising candidate. Leave the strongest correct version you found as your candidate, and write what you learned and what remains open into the notes for the next round.
>
> _[arm sentence]_
>
> Inputs
>
> - •
>
> Kernel (yours to change): $\langle$round$\rangle$/ws/cand/kernels/sol_gated_delta_rule.py
>
> - •
>
> Problem (fixed: workloads, inputs, reference, tolerance): the file $\langle$problem file$\rangle$, its arguments `--all-workloads` (every workload it lists is judged)
>
> - •
>
> Evaluate: $\langle$round$\rangle$/ws/evaluate – checks and times the kernel the way this round’s evaluation does; every call is recorded in the history
>
> - •
>
> History: $\langle$round$\rangle$/inputs/history.md; every earlier round under $\langle$session$\rangle$/rounds
>
> - •
>
> Notes for the next round: $\langle$round$\rangle$/ws/notes.md

The arm sentence is empty for Bare. For Warpline it is “Use the `warpline-optimize` skill.”, and the message starts with the skill’s command `/warpline-optimize`, which loads the skill before the model reads the prompt. For KDA the sentence is:

> Use the KernelWiki and ncu-report-skill skills and the humanize plugin: this round is one humanize RLCR loop – write a draft to `docs/draft.md`, turn it into `docs/plan.md` with `/humanize:gen-plan --input docs/draft.md --output docs/plan.md --direct`, and implement the plan with `/humanize:start-rlcr-loop docs/plan.md --yolo`, in which Codex reviews every iteration; the round ends when the loop ends or its time is up.

The framework renders the history file the same way for all arms. It holds a table of every round (parent, edited level, verdict, speedup over the parent and over the baseline, diff size, number of evaluations, minutes), the chain of accepted rounds that leads to the current best, the gate’s measurements for the most recent rounds with every evaluation the agent ran in them, and the previous round’s notes.
