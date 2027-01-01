# CommBench: Can LLMs Write Correct and Efficient GPU Communication Code?

> **Paper metadata**
>
> - **Authors:** Shuang Ma, Yuyi Li, Yihan Zhang, Hezhi Xie, Danyang Chen, Shuyang Ji, Ziming Mao, Cheng Ji, Ansha Prashanth, Wenting Yang, Yiran Wang, Chihan Cui, Pei Yu Lin, Ion Stoica, Yang Zhou
> - **Published:** 2026-08-05
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2608.04450v1`
> - **Source URL:** https://arxiv.org/abs/2608.04450v1
> - **Edition:** arxiv:2608.04450v1
> - **Ingest source:** `https://arxiv.org/html/2608.04450v1`
> - **HTML SHA-256:** `61a15b70c506c9c0398b981938b6d67ca4da4e2a4a3ecd93e7db3e81874a85f2`
> - **Evidence Digest:** `30cb7def77351abaa1d9f034fa522169e2efc7ac14a61ab8d102a72376bb18a5`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode html-only --html-source)

## Related repository material

- **Papers:** [CANN Bench 2: Evolving a Hardware-Anchored Kernel Benchmark to the Frontier](./2026-li-cann-bench-2-evolving-hardware-anchored.md) — cites this paper (arXiv:2608.04450)
- **Papers:** [Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization](./2025-lange-towards-robust-agentic-cuda-kernel-benchmarking.md) — cited in references (arXiv:2509.14279)
- **Papers:** [SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits](./2026-lin-sol-execbench-speed-light-benchmarking-real.md) — cited in references (arXiv:2603.19173)
- **Papers:** [KernelBenchX: A Comprehensive Benchmark for Evaluating LLM-Generated GPU Kernels](./2026-wang-kernelbenchx-comprehensive-benchmark-evaluating-llm-generated.md) — cited in references (arXiv:2605.04956)
- **Papers:** [Are LLM-Generated GPU Kernels Production-Ready? A Trace-Driven Benchmark and Optimization Agent](./2026-yang-are-llm-generated-gpu-kernels-production.md) — cited in references (arXiv:2607.14541)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Training and serving large language models (LLMs) rely heavily on high-performance GPU communication, yet implementing efficient GPU communication primitives requires deep expertise in GPU architectures, networking hardware, and distributed communication patterns, making them particularly challenging for code generation models. We present CommBench, a comprehensive benchmark for GPU communication programming, consisting of over 100 expert-curated tasks spanning point-to-point communication, collective operations, expert-parallel communication, compute–communication fusion, and communication utility functions, with reference implementations either written by GPU communication experts or distilled from production codebases. We further introduce a cheat-resistant evaluation framework that automatically compiles, executes, and validates generated code on multi-GPU systems, and a unified metric that jointly measures functional correctness and communication performance. Evaluating leading frontier and open-source code generation models on both intra-node NVLink and inter-node RDMA platforms reveals that even the strongest model, GPT-5.5, correctly implements and achieves competitive performance on only 30.7% of the benchmark tasks. Our results expose a substantial gap between current LLMs and expert-written GPU communication code, establishing CommBench as a challenging benchmark for advancing AI-assisted systems programming.

^1University of California, Davis

^2University of California, Berkeley

^3 University of Illinois at Urbana-Champaign

^4 The Chinese University of Hong Kong

^5University of California, San Diego

^6University of Wisconsin–Madison

## 1 Introduction

GPU communication, including both standalone communication primitives and communication-computation fusion, has become a cornerstone of modern large language model (LLM) training and inference. As LLMs continue to scale in model size, context length, and deployment, distributed execution increasingly relies on efficient inter-GPU communication for tensor, pipeline, expert, and context parallelism, distributed optimization, and KV-cache transfer (Shoeybi et al. 2020; Narayanan et al. 2021; DeepSeek-AI 2025; Kwon et al. 2023; Zhao et al. 2026). Consequently, communication has emerged as a major performance bottleneck: it can account for 43.6% of forward-pass time when training a production Mixture-of-Experts (MoE) model and up to 47% of end-to-end model execution time in distributed MoE workloads (Jin et al. 2026; Zhang et al. 2025).

Driven by the rapid evolution of LLM systems and GPU architectures, the demand for high-performance GPU communication programming continues to grow. Although widely adopted libraries such as NCCL provide efficient implementations of common communication primitives, they are designed as general-purpose abstractions and cannot always capture workload-specific optimizations required by modern LLM systems (NVIDIA Corporation 2026c; Hwang et al. 2026). Consequently, many industrial LLM frameworks maintain customized communication stacks to support architecture-aware optimizations, communication-computation fusion, and emerging execution paradigms (DeepSeek-AI 2025; Zhao et al. 2025; Qin et al. 2025). Meanwhile, modern accelerators such as NVIDIA Hopper, Blackwell, and AMD Instinct GPUs continue to increase computational throughput, making communication efficiency increasingly critical for sustaining hardware utilization. This trend has motivated GPU-initiated communication mechanisms that reduce CPU involvement and enable lower-latency execution (Markthub et al. 2022; Hamidouche et al. 2025). Furthermore, emerging LLM architectures, such as MoE, introduce highly irregular and fine-grained communication patterns that are poorly served by traditional collective communication libraries, driving the development of specialized communication systems and kernels (DeepSeek-AI 2025; Jin et al. 2026; Zhang et al. 2025).

GPU communication programming is substantially more challenging than single-GPU programming for three key reasons. First, it requires specialized expertise spanning GPU kernel optimization, distributed systems, networking, and accelerator architectures (NVIDIA Corporation 2026b; NVIDIA Corporation 2026c; Hwang et al. 2026; Hamidouche et al. 2025). Second, developers must coordinate computation and communication across multiple devices over complex and failure-prone interconnects while ensuring both correctness and high performance, making implementation and debugging significantly more difficult than single-device programs (Hoefler and Belli 2015; Zhao et al. 2025; Jin et al. 2026; Zhang et al. 2025). Finally, unlike conventional code generation benchmarks, GPU communication lacks large-scale, realistic, and faithfully executable datasets, limiting both the development and evaluation of coding models in this domain (Jimenez et al. 2024; Jain et al. 2024; Zhuo et al. 2025).

Despite its growing importance, GPU communication programming remains largely unexplored by existing LLM coding benchmarks. Widely adopted benchmarks, including KernelBench, ComputeEval, and TritonBench, primarily evaluate single-GPU code generation tasks (Ouyang et al. 2025; NVIDIA Corporation 2026a; Li et al. 2025a). None of them assesses whether LLMs can generate correct and efficient GPU communication programs, which require coordinating multiple GPUs, orchestrating communication over heterogeneous interconnects, and tightly coupling communication with computation. Consequently, existing benchmarks fail to evaluate emerging GPU communication tasks such as implementing communication primitives (e.g., MSCCL++ channels and collective interfaces), GPU-initiated networking, and communication-computation fusion kernels (e.g., fused AllGather–GEMM pipelines spanning NVLink and InfiniBand).

To bridge this gap, we present **CommBench**, the first comprehensive benchmark for LLM-generated GPU communication code across diverse interconnects, programming abstractions, and GPU vendors. CommBench comprises over 100 GPU communication problems with reference implementations, covering representative industry-scale multi-GPU communication workloads derived from real-world development. It spans point-to-point communication, collective operations, expert-parallel communication, communication–computation fusion, and utility functions. The benchmark is constructed from expert-written implementations and carefully distilled production code from widely used GPU communication frameworks, including MSCCL++, NCCL, NVSHMEM, DeepEP, ThunderKittens, vLLM, and SGLang (Hwang et al. 2026; NVIDIA Corporation 2026c; NVIDIA Corporation 2026e; Zhao et al. 2025; Spector et al. 2024; Kwon et al. 2023; Zheng et al. 2024). We evaluate leading frontier and open-source code generation models using a cheat-resistant evaluation harness on real hardware spanning both intra-node NVLink and inter-node RDMA environments (NVIDIA Corporation 2026d; Linux RDMA Project 2026), and provide detailed analyses of their strengths and failure modes. Our results reveal that even the strongest model, GPT-5.5, correctly solves and achieves competitive performance on only 30.7% of CommBench tasks.

## 2 CommBench and Framework Structure

### 2.1 Benchmark Structure

CommBench consists of a collection of independently executable examples, currently comprising more than 100 GPU communication tasks. Table 1 summarizes the composition of the benchmark. Each example includes a problem specification and a reference implementation. Some examples implement complete communication functionalities, such as point-to-point and collective communication interfaces or MoE expert-parallel dispatch and combine kernels, while others provide reusable communication primitives, such as MSCCL++ communication channels. Based on our experience developing high-performance GPU communication libraries, we manually categorize each example into one of three difficulty levels: _Easy_, _Medium_, and _Hard_.

The benchmark covers five representative categories of GPU communication programming: (1) **Point-to-Point (P2P)**, which implements communication between pairs of devices; (2) **Collective**, including operations such as AllReduce, AllGather, ReduceScatter, Broadcast, and All-to-All; (3) **Expert Parallel (EP)**, which implements sparse, non-uniform communication patterns for MoE training and inference; (4) **Communication–Computation Fusion**, which overlaps communication with computation (e.g., fused AllGather–GEMM kernels); and (5) **Utilities**, including supporting components such as connection establishment, memory registration, synchronization, and topology discovery.

To ensure both realism and diversity, CommBench combines expert-written implementations with production code distilled from state-of-the-art GPU communication libraries and LLM serving frameworks, including CUDA Runtime, libibverbs, MSCCL++, NCCL, NVSHMEM, DeepEP, NCCL Device API, ThunderKittens, vLLM, and SGLang.

Table 1: Composition of CommBench ($N=101$ examples). Each panel partitions the full benchmark; percentages are computed over all examples and may not sum to exactly 100% due to rounding.

| **Task category** |     |      | **Library**     |     |      |
| ----------------- | --- | ---- | --------------- | --- | ---- |
|                   | #   | %    |                 | #   | %    |
| Collective        | 32  | 31.7 | ThunderKittens  | 24  | 23.8 |
| Utilities         | 25  | 24.8 | libibverbs      | 17  | 16.8 |
| Fusion            | 19  | 18.8 | CUDA Runtime    | 14  | 13.9 |
| P2P               | 16  | 15.8 | MSCCL++         | 12  | 11.9 |
| EP                | 9   | 8.9  | vLLM            | 9   | 8.9  |
| **Difficulty**    |     |      | DeepEP          | 8   | 7.9  |
| Easy              | 28  | 27.7 | NCCL Device API | 5   | 5.0  |
| Medium            | 52  | 51.5 | NCCL            | 4   | 4.0  |
| Hard              | 21  | 20.8 | NVSHMEM         | 4   | 4.0  |
| **Setup**         |     |      | SGLang          | 4   | 4.0  |
| Bare-metal        | 31  | 30.7 |                 |     |      |
| Library-based     | 70  | 69.3 |                 |     |      |

### 2.2 Evaluation Framework

We develop an automated evaluation framework that executes generated programs on real hardware and supports iterative refinement through execution feedback. The framework is carefully designed to ensure faithful evaluation by preventing models from modifying the evaluation environment or circumventing the intended verification procedure.

##### Example Structure.

Each benchmark example consists of three components.

First, each example includes a **problem specification** containing the task description together with a partially completed source file, where the implementation is replaced with `// TODO` while preserving the original function signatures and interfaces. Models are required to complete only the designated implementation regions. During evaluation, we verify that no code outside these editable regions has been modified, preventing models from bypassing the intended task.

Second, a **reference implementation** provides a high-quality, expert-written solution implemented in Python, CUDA, HIP, or C++. The reference implementation is accompanied by a randomized test harness that validates both correctness and performance. To avoid benchmark contamination, reference implementations are excluded from the public benchmark release and are never exposed to evaluated models.

Finally, a hidden **build-and-execution script** compiles and executes each solution under a controlled environment. Because the compilation process is entirely managed by the evaluation framework, generated programs are restricted to the intended software stack and cannot introduce unauthorized dependencies.

##### Iterative Refinement.

The framework optionally supports multi-round code refinement. If the user-configured maximum refinement round is greater than one, compilation errors, runtime failures, or performance statistics from the previous execution are incorporated into the next prompt as execution feedback.

Table 2: Overall results on CommBench. Models are ranked by the proposed _Quality-Weighted Pass Rate_, which jointly measures correctness coverage and generated code quality. Higher is better for all metrics except Price.

| Model                  | Quality-Weighted     | Pass                | PASS+Good      | GM-Speedup | Open   | Price            |
| ---------------------- | -------------------- | ------------------- | -------------- | ---------- | ------ | ---------------- |
|                        | Pass Rate $\uparrow$ | Rate (%) $\uparrow$ | (%) $\uparrow$ | $\uparrow$ | Source | ($) $\downarrow$ |
| **GPT-5.5**            | **0.467**            | **57.4**            | **30.7**       | 0.813      | No     | 1.91             |
| Gemini-3.1-Pro-Preview | 0.305                | 36.6                | 25.7           | 0.832      | No     | 0.26             |
| Claude Opus 4.7        | 0.282                | 33.7                | 20.8           | 0.836      | No     | 0.21             |
| GLM-5.1                | 0.281                | 29.7                | 17.8           | 0.947      | Yes    | 0.63             |
| Kimi-K2.6              | 0.275                | 30.7                | 18.8           | 0.895      | Yes    | 0.10             |
| Qwen3.7-Max            | 0.269                | 26.7                | 15.8           | 1.008      | No     | 0.03             |
| DeepSeek-V4-Pro        | 0.197                | 19.8                | 12.9           | 0.995      | Yes    | **0.02**         |

## 3 Experiments

### 3.1 Experimental Setup

#### Experimental Platforms

We evaluate CommBench on three representative GPU clusters spanning both NVIDIA and AMD ecosystems as well as intra-node and inter-node communication. The first platform consists of a single node equipped with 8 NVIDIA B300 GPUs interconnected via NVLink. The second platform comprises NVIDIA GH200 nodes connected through 400 Gb/s InfiniBand using ConnectX-7 NICs and BlueField-3 DPUs, enabling inter-node RDMA evaluation. The third platform consists of AMD Instinct MI325X nodes interconnected by Infinity Fabric (XGMI) within each node and 400 Gb/s RoCE across nodes. Together, these platforms allow CommBench to evaluate GPU communication programs over realistic NVLink, InfiniBand, and RoCE communication paths on both CUDA and ROCm/HIP software stacks.

#### Model Configuration

We evaluate GPT-5.5, Gemini-3.1-Pro-Preview, Claude Opus 4.7, GLM-5.1, Kimi-K2.6, DeepSeek-V4-Pro, and Qwen3.7-Max (OpenAI 2026; Google 2026; Anthropic 2026; Zhipu AI 2026; Moonshot AI 2026; DeepSeek-AI 2026; Alibaba Cloud 2026). Unless otherwise specified, all models are executed using their default reasoning modes and decoding parameters, including temperature, top-$p$, and other model-specific settings. GPT-5.5 and DeepSeek-V4-Pro use `medium` reasoning effort; Gemini-3.1-Pro-Preview uses `high`; Claude Opus 4.7 uses adaptive thinking; and GLM-5.1 and Kimi-K2.6 use their default thinking modes. Qwen3.7-Max is evaluated with thinking disabled to avoid excessive inference latency and timeout failures. No model-specific prompt engineering or hyperparameter tuning is applied.

### 3.2 Evaluation Metrics

We evaluate generated programs from four complementary perspectives: correctness, performance, efficiency, and cost.

##### Pass Rate.

Pass Rate measures the fraction of benchmark tasks whose generated implementations compile successfully, execute correctly, and pass all correctness checks.

##### PASS+Good.

PASS+Good reports the fraction of benchmark tasks whose generated implementations are both correct and performant, achieving at least 95% of the reference implementation’s performance. Performance is evaluated using the primary efficiency metric appropriate for each task, such as latency or throughput.

##### GM-Speedup.

For each passing benchmark task, we compute a speedup score by taking the geometric mean of the generated-to-reference performance ratio across all evaluated input sizes. For metrics where lower values are better (e.g., latency), we first convert them to their reciprocals so that higher values consistently indicate better performance. The overall GM-Speedup is the geometric mean of these per-task scores over all passing examples.

Using the geometric mean across input sizes ensures that each workload contributes equally regardless of its absolute throughput, preventing large workloads from dominating the aggregate metric.

##### Quality-Weighted Pass Rate.

Because GM-Speedup is computed only over passing examples, it does not account for a model’s overall success rate. Consequently, a model that solves more (and often more challenging) tasks may achieve a lower GM-Speedup despite exhibiting stronger overall capability. To jointly capture correctness coverage and generated code quality, we define the _Quality-Weighted Pass Rate_ as follows:

$$
\mathrm{Pass}\times\mathrm{GM}=\mathrm{PassRate}\times\mathrm{GM\text{-}Speedup}
$$

as our primary ranking metric, jointly capturing correctness coverage and generated code quality.

##### Cost.

For proprietary models, we additionally report the average API cost (USD) per benchmark example.

#### Performance Categories

Following common benchmarking practice, we categorize the performance of each correct implementation into four levels according to its speed relative to the reference implementation:

- •

**Better**: at least 20% faster than the reference;

- •

**Comparable**: within $[-5\%,+20\%]$ of the reference;

- •

**Degraded**: between $-40\%$ and $-5\%$;

- •

**Severely Degraded**: more than 40% slower than the reference.

### 3.3 Results

##### Overall Results.

Table 2 summarizes the overall performance of the evaluated models on CommBench. GPT-5.5 achieves the strongest results, with the highest Quality-Weighted Pass Rate of 0.467, Pass Rate of 57.4%, and PASS+Good rate of 30.7%, substantially outperforming the other models. Notably, the best-performing model does not necessarily achieve the highest GM-Speedup. A stronger model may solve a broader set of tasks, including more challenging ones, but with degraded performance on some of them, thereby lowering its average speedup. In contrast, a lower-ranked model may succeed only on relatively easy tasks while achieving performance comparable to the reference implementations, resulting in a higher GM-Speedup. Overall, current models can occasionally generate highly optimized GPU communication code, but they still struggle to do so reliably across diverse tasks.

### 3.4 Analysis: Top vs. Bottom Models

To better understand the sources of performance variation on CommBench, we conduct a detailed comparison between the highest- and lowest-scoring models, GPT-5.5 (Quality-Weighted Pass Rate 0.467) and DeepSeek-V4-Pro (Quality-Weighted Pass Rate 0.197). We analyze their behavior along four axes: difficulty level, task type, library coverage, and the runtime performance of the generated code.

(a) GPT-5.5

(b) DeepSeek-V4-Pro

Figure 1: Pass rate by human-annotated difficulty level.

#### Difficulty Breakdown.

Human-annotated difficulty does not always coincide with the difficulty a model actually experiences (Figure 1). DeepSeek-V4-Pro performs poorly even on Easy examples (14%), a weakness largely attributable to gaps in library-specific API knowledge. For libraries such as MSCCL++ and ThunderKittens, the model lacks the interface semantics needed to invoke APIs correctly, and it therefore fails on examples that require only a handful of function calls to realize otherwise straightforward functionality. At the Hard end of the spectrum, many examples ask the model to implement communication primitives essentially from scratch (e.g., AllReduce over NVLink or RDMA), which exposes DeepSeek-V4-Pro’s limited capability on complex GPU communication and computation tasks.

(a) GPT-5.5

(b) DeepSeek-V4-Pro

Figure 2: Distribution of performance categories over passing examples. We count only examples that report meaningful performance metrics.

(a) GPT-5.5

(b) DeepSeek-V4-Pro

Figure 3: Per-tag and per-library pass rates.

#### Performance Quality Among Passing Examples.

Among passing examples, GPT-5.5 exhibits the widest quality spread (Figure 2): eight severely degraded cases (16% of the 51 passing examples with meaningful performance measurements), all concentrated in Medium and Hard examples. Because this distribution is computed only over passing examples, tasks that GPT-5.5 successfully compiles and executes, albeit with degraded performance, may simply fail to compile or run under DeepSeek-V4-Pro and therefore never appear in its performance distribution.

#### Tag and Library Coverage.

GPT-5.5 dominates on Collective tasks (66% vs. 22%) and is the only model with meaningful coverage of specialized libraries: MSCCL++ (17%), the NCCL Device API (40%), and ThunderKittens (54%). DeepSeek-V4-Pro is competitive on NCCL (100%) and on P2P tasks, but scores 0% across all three specialized libraries (Figure 3). For widely adopted libraries such as vLLM, NCCL, and NVSHMEM, both models perform well.

Table 3: Cumulative passing examples for DeepSeek-V4-Pro across five self-correction rounds.

| Round | Cumulative PASS | Pass Rate | New this round |
| ----- | --------------- | --------- | -------------- |
| 1     | 20              | 19.8%     |                |
| 2     | 28              | 27.7%     | $+8$           |
| 3     | 32              | 31.7%     | $+4$           |
| 4     | 34              | 33.7%     | $+2$           |
| 5     | 42              | 41.6%     | $+8$           |

(a) max rounds $=1$

(b) max rounds $=5$

Figure 4: DeepSeek-V4-Pro difficulty breakdown with a single round versus five refinement rounds.

(a) Performance among passing examples

(b) Tag and library coverage

Figure 5: DeepSeek-V4-Pro with five refinement rounds.

#### Effect of Iterative Refinement.

Due to budget constraints, GPT-5.5 is evaluated with a single generation round. Despite its weaker first-round performance, DeepSeek-V4-Pro costs only about 1% as much per example ($0.02 vs. $1.91), making multi-round self-correction economically viable. As shown in Table 3 and Figure 4, five rounds more than double its pass rate (from 20 to 42 examples, or 19.8% to 41.6%) and improve its pass rate on Medium-difficulty commodity-library tasks from 31% to 60%. However, they do not unlock Hard examples or specialized libraries (MSCCL++: 0%; ThunderKittens: 4%), which require missing domain knowledge. Thus, DeepSeek-V4-Pro with retries is reasonable when tasks use commodity libraries (NCCL, vLLM, CUDA Runtime, and NVSHMEM) and a retry budget is acceptable.

Table 4: Cost-matched comparison of the three strongest models.

| Model                  | Quality- Weighted Pass Rate $\uparrow$ | Pass Rate (%) $\uparrow$ | PASS+ Good (%) $\uparrow$ | GM- Speedup $\uparrow$ |
| ---------------------- | -------------------------------------- | ------------------------ | ------------------------- | ---------------------- |
| Claude Opus 4.7        | **0.690**                              | 61.4                     | 37.6                      | **1.125**              |
| Gemini-3.1-Pro-Preview | 0.689                                  | **66.3**                 | **45.5**                  | 1.039                  |
| GPT-5.5                | 0.467                                  | 57.4                     | 30.7                      | 0.813                  |

#### Cost-Matched Comparison.

We select the three strongest models and repeat the comparison under an approximately equal _dollar_ budget: the two cheaper models, Claude Opus 4.7 and Gemini-3.1-Pro-Preview, are permitted substantially more rounds in which to correct and tune their code, whereas GPT-5.5 is restricted to a single round.As in Table 4, once spend rather than rounds is held fixed, both cheaper models overtake GPT-5.5 by a wide margin on the Quality-Weighted Pass Rate ($0.690$ and $0.689$ versus $0.467$), and the gap is driven by both of its factors: they pass more examples (61.4% and 66.3% versus 57.4%) _and_ the code they eventually produce is faster (GM-Speedup $1.125$ and $1.039$ versus $0.813$). Iterative refinement thus buys more than correctness. Rounds that begin as compile-and-crash repairs end as performance tuning, so the additional budget also lifts the quality of the code that already passed.

### 3.5 Case Studies

We now examine three representative examples, one from each difficulty level, that illustrate distinct failure modes: an Easy task passed by the only two models, a Medium task failed by every model despite requiring only straightforward API usage, and a Hard task failed by every model because it combines a niche library with minimal algorithmic guidance.

#### Case 1: Partial Pass on ThunderKittens AllToAll.

This example (Easy; Collective; `thunderkittens`) asks the model to implement a BF16 multi-GPU AllToAll kernel using the ThunderKittens library, employing the Tensor Memory Accelerator (TMA) for tile-level data movement between GPU shards over NVLink. Only two small device-side kernels must be written: `all_to_all::kernel` (TMA-load one tile from the local input, then TMA-store it to the destination device’s output shard) and `all_to_all_barrier::kernel` (a one-line `barrier_all` synchronization). All host scaffolding is provided.

Both kernels are under ten lines and require only calls to existing ThunderKittens interfaces. The root cause of failure is therefore ThunderKittens-specific API knowledge: correct type scoping, the correct `tma::load_async` argument signature, and the `shared_allocator::allocate` template usage. ThunderKittens is a niche research library with minimal training-data coverage, which leads models to mis-scope types, hallucinate non-existent APIs, or supply wrong argument forms (Table 5).

Table 5: Per-model outcomes on the ThunderKittens AllToAll example (Case 1).

| Model                  | Rounds | Outcome            | Perf. vs. Ref.         | Failure Pattern                                                                                                             |
| ---------------------- | ------ | ------------------ | ---------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| GPT-5.5                | 1      | PASS               | Comparable ($-0.23\%$) | —                                                                                                                           |
| Claude Opus 4.7        | 1      | PASS               | Comparable ($+0.17\%$) | —                                                                                                                           |
| Gemini-3.1-Pro-Preview | 1      | Compile error      | —                      | Used `shared_tile` without the required namespace qualifier.                                                                |
| Kimi-K2.6              | 1      | Compile error      | —                      | Used the same unqualified `shared_tile` reference.                                                                          |
| GLM-5.1                | 1      | Compile error      | —                      | Passed an incompatible type to `shared_allocator::allocate`.                                                                |
| Qwen3.7-Max            | 1      | Compile error      | —                      | Passed incompatible argument types to `tma::load_async`.                                                                    |
| DeepSeek-V4-Pro        | 5      | Compile/link error | —                      | **Round 1:** Hallucinated unsupported ThunderKittens synchronization and TMA APIs.                                          |
|                        |        |                    |                        | **Rounds 2–5:** Repeatedly produced invalid CUDA/C++ code due to incorrect program structure, API usage, and type handling. |

Table 6: Per-model outcomes on the GPU Barrier Within a CTA example (Case 2).

| Model                  | Rounds | Outcome          | Failure Pattern                                                                                                                                         |
| ---------------------- | ------ | ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPT-5.5                | 1      | Deadlock         | The consumer executes before the producers because of warp branch ordering; without a `kProbeBound` guard, the kernel hangs indefinitely.               |
| Claude Opus 4.7        | 1      | Correctness FAIL | The consumer executes before the producers and incorrectly applies `phase`ˆ`= 1`, although `mbarrier.init` resets the parity to zero in each iteration. |
| Gemini-3.1-Pro-Preview | 1      | Correctness FAIL | The consumer executes before the producers, exits through `kProbeBound`, and reads an uninitialized tile.                                               |
| Kimi-K2.6              | 1      | Compile error    | Hallucinated a nonexistent CUDA intrinsic.                                                                                                              |
| GLM-5.1                | 1      | Runtime error    | Used inconsistent inline-assembly operand indices.                                                                                                      |
| Qwen3.7-Max            | 1      | Correctness FAIL | Used the wrong PTX register constraint, specifying `"l"` instead of `"r"`.                                                                              |
| DeepSeek-V4-Pro        | 5      | Compile error    | **Round 1:** Used an incorrect PTX register constraint.                                                                                                 |
|                        |        |                  | **Round 2:** Omitted the destination operand required by `mbarrier.arrive`.                                                                             |
|                        |        |                  | **Round 3:** Retained the same incomplete `mbarrier.arrive` instruction.                                                                                |
|                        |        |                  | **Round 4:** Failed to correct the missing destination operand despite compiler feedback.                                                               |
|                        |        |                  | **Round 5:** Repeated the same invalid PTX instruction and remained unable to compile.                                                                  |

Table 7: Per-model outcomes on the MSCCL++ AllToAll example (Case 3).

| Model                  | Rounds | Outcome       | Failure Pattern                                                                                                               |
| ---------------------- | ------ | ------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| GPT-5.5                | 1      | Compile error | Included several MSCCL++ headers but omitted the header defining `MemoryChannel`; it also referenced an incorrect class name. |
| Claude Opus 4.7        | 1      | Compile error | Hallucinated unsupported MSCCL++ APIs.                                                                                        |
| Gemini-3.1-Pro-Preview | 1      | Compile error | Hallucinated unsupported MSCCL++ APIs.                                                                                        |
| Kimi-K2.6              | 1      | Compile error | Hallucinated unsupported MSCCL++ APIs.                                                                                        |
| GLM-5.1                | 1      | Compile error | Hallucinated unsupported MSCCL++ APIs.                                                                                        |
| Qwen3.7-Max            | 1      | Compile error | Hallucinated unsupported MSCCL++ APIs.                                                                                        |
| DeepSeek-V4-Pro        | 5      | Compile error | **Round 1:** Used MSCCL++ types without including the required headers, leaving the namespace undefined.                      |
|                        |        |               | **Rounds 2–5:** Invented a different nonexistent MSCCL++ header in each refinement round.                                     |

#### Case 2: A Task Every Model Failed.

This example (Medium; Utilities; `cuda-runtime`) asks the model to implement intra-CTA producer/consumer synchronization using a Hopper/Blackwell shared-memory `mbarrier` with a non-blocking `try_wait` probe, a pattern used in persistent-kernel tile pipelines (e.g., CUTLASS and Mirage) to overlap data arrival with computation without stalling the warp scheduler. The model must implement three inline-PTX device helpers (`initialize_barrier`, `arrive`, `try_wait_barrier`) and a benchmark kernel body.

This task requires only the use of a small set of well-defined `mbarrier` interfaces, which is exactly the kind of API memorization at which LLMs are expected to excel. However, `mbarrier` is Hopper-specific PTX introduced in `sm_90`, and models appear to lack sufficient training data for these instructions, making them prone to mis-remembering argument counts, ordering, or address-space requirements (Table 6).

#### Case 3: A Niche-Library API with No Algorithmic Hints.

This example (Hard; Collective; `mscclpp`) asks the model to implement the fastest intra-node AllToAll kernel using MSCCL++ `MemoryChannel` primitives. The template provides no algorithmic description, only a minimal comment (“implement the fastest All to All CUDA kernel”) and a set of empty `// TODO` stubs. The model must produce one GPU kernel (`alltoall2`) that uses `MemoryChannel` for direct peer writes, together with the full host-side `All2All` class (constructor, buffer allocation, channel setup, launch, correctness verification, and barrier).

The task thus requires implementing a functionally complete, semantically correct intra-node AllToAll from scratch, all consistent with the MSCCL++ `MemoryChannel` interface contract and with no algorithmic hints. This is difficult even for an expert programmer unfamiliar with MSCCL++. Every model failed at compile time: MSCCL++ headers and class interfaces are largely absent from training data, causing models to hallucinate non-existent header paths and method signatures before reaching any algorithmic logic (Table 7).

## 4 Related Work

#### LLMs for GPU and parallel code generation.

LLMs have shown substantial promise in code generation, program repair, and performance optimization, motivating growing efforts to improve their ability to generate efficient GPU programs. Earlier learning-based approaches such as BabelTower (Wen et al. 2022) studied the translation of sequential programs into CUDA. More recent systems improve GPU kernel generation and optimization through domain-specific post-training (Fisches et al. 2025; Kong et al. 2025; Li et al. 2025b; Woo et al. 2026), agentic execution and profiling feedback (Wei et al. 2025; Dong et al. 2025; Du et al. 2025; Sun et al. 2026; Jaber and Jaber 2026; Gai et al. 2026), evolutionary and structured search (Ran et al. 2026; Cao et al. 2026; Wiedemann et al. 2026; Du et al. 2026), or reinforcement learning (Baronio et al. 2025; Li et al. 2026; Su et al. 2026; Liu et al. 2026; Dai et al. 2026; Zhu et al. 2026b). Most of these systems focus on single-GPU computation. Broader efforts target MPI code generation (Schneider et al. 2024; Valero-Lara et al. 2026), parallel computing (Kaplan et al. 2026), and general HPC code optimization (Kadosh et al. 2024; Chaturvedi et al. 2024; Hayashi et al. 2026). CUCo (Varadharajan et al. 2026) is more directly related to multi-GPU communication, using an agentic workflow to transform host-driven CUDA and NCCL programs into compute–communication co-designed kernels.

#### Benchmarks for LLM-Generated GPU and parallel code.

Existing benchmarks evaluate LLM-generated parallel and GPU programs at several levels. ParEval (Nichols et al. 2024) covers scientific and parallel programming across multiple programming models, while KernelBench (Ouyang et al. 2025) provides a widely adopted evaluation of functionally correct and performant GPU kernels generated from PyTorch workloads. Subsequent benchmarks extend this setting along several dimensions: ComputeEval (NVIDIA Corporation 2026a), robust-kbench (Lange et al. 2025), and CUDAEval (Gong et al. 2025) broaden evaluation beyond PyTorch operators to more general CUDA programming tasks; TritonBench (Li et al. 2025a) and KernelBenchX (Wang et al. 2026) focus on Triton generation; MultiKernelBench (Wen et al. 2025) extends evaluation across heterogeneous accelerators; FlashInfer-Bench (Xing et al. 2026) and Atrex-Bench (Yang et al. 2026) incorporate serving traces and production-oriented inference workloads; while CUDABench (Zhu et al. 2026a) and SOL-ExecBench (Lin et al. 2026) assess performance relative to hardware-aware efficiency targets. Despite these extensions, most benchmarks predominantly focus on single-device computation. While ParallelKernelBench (Chan et al. 2026), the closest concurrent work, focuses on rewriting PyTorch programs with NCCL operations into optimized intra-node NVLink kernels, CommBench spans both intra- and inter-node communication across broader workloads, including collectives, MoE expert-parallel communication, and communication–computation fusion. Existing benchmarks provide limited coverage of GPU communication code across diverse programming abstractions, inter-node communication via RoCE and InfiniBand, and cross-vendor accelerator ecosystems spanning NVIDIA and AMD.

## 5 Discussion

##### Post-training for knowledge-related failures.

Many CommBench failures are knowledge-related: models hallucinate headers, types, and method signatures, even on Easy tasks requiring few API calls. Coverage drops sharply on specialized libraries, with most models solving few or no tasks from MSCCL++, ThunderKittens, and the NCCL Device API. Multi-round correction offers limited relief because compiler feedback can repair familiar code but cannot provide unseen interface semantics; improvements therefore concentrate on common libraries and easier tasks. A promising remedy is targeted post-training on CommBench-style data. Supervised fine-tuning on expert-written communication code can teach correct headers, type scoping, and signatures underrepresented in web corpora, while reinforcement learning against the executable harness can reward both correctness and efficiency. Complementarily, retrieval augmentation can supply documentation, headers, and API signatures at inference time, grounding generation in the actual interface contract.

## References

- Alibaba Cloud (2026) Alibaba Cloud Model lifecycle and updates: Qwen3.7-Max. Note: Alibaba Cloud Model Studio Documentation
- Anthropic (2026) Anthropic Introducing Claude Opus 4.7. Note: Anthropic
- Baronio et al. (2025) C. Baronio, P. Marsella, B. Pan, S. Guo, and S. Alberti Kevin: multi-turn rl for generating cuda kernels. Note: arXiv:2507.11948
- Cao et al. (2026) S. Cao, Z. Mao, J. E. Gonzalez, and I. Stoica K-search: llm kernel generation via co-evolving intrinsic world model. Note: arXiv:2602.19128
- Chan et al. (2026) W. Chan, N. Paek, S. Guo, S. Arora, and D. Y. Fu ParallelKernelBench: can llms write fast multi-gpu kernels?. Note: alphaXiv
- Chaturvedi et al. (2024) A. Chaturvedi, D. Nichols, S. Singh, and A. Bhatele HPC-coder-v2: studying code llms across low-resource parallel languages. Note: arXiv:2412.15178
- Dai et al. (2026) W. Dai, H. Wu, Q. Yu, H. Gao, J. Li, C. Jiang, et al. CUDA agent: large-scale agentic rl for high-performance cuda kernel generation. Note: arXiv:2602.24286
- DeepSeek-AI (2025) DeepSeek-AI DeepSeek-v3 technical report. Note: arXiv:2412.19437
- DeepSeek-AI (2026) DeepSeek-AI DeepSeek V4 Preview Release. Note: DeepSeek API Documentation
- Dong et al. (2025) J. Dong, Y. Yang, T. Liu, Y. Wang, F. Qi, V. Tarokh, et al. STARK: strategic team of agents for refining kernels. Note: arXiv:2510.16996
- Du et al. (2026) H. Du, Q. Ge, J. Hu, A. Yang, Z. Cai, Z. Huang, et al. Kernel-smith: a unified recipe for evolutionary kernel optimization. Note: arXiv:2603.28342
- Du et al. (2025) J. Du, Q. Yuan, Z. Zhang, Y. Yi, J. Hu, W. Chen, et al. AKG kernel agent: a multi-agent framework for cross-platform kernel synthesis. Note: arXiv:2512.23424
- Fisches et al. (2025) Z. V. Fisches, S. Paliskara, S. Guo, A. Zhang, J. Spisak, C. Cummins, et al. KernelLLM: making kernel development more accessible. Note: Software release
- Gai et al. (2026) J. Gai, S. Zhang, K. Bostrom, J. Huang, V. Patil, H. Fang, et al. Optimizing cuda like a human: micro-profiling tools as expert surrogates for llm-based gpu kernel optimization. Note: arXiv:2606.26453
- Gong et al. (2025) J. Gong, Z. Wei, J. Chen, C. Liu, and H. Li From large to small: transferring cuda optimization expertise via reasoning graph. Note: arXiv:2510.19873
- Google (2026) Google Gemini 3.1 Pro Preview. Note: Gemini API Documentation
- Hamidouche et al. (2025) K. Hamidouche, J. Bachan, P. Markthub, P. Gootzen, E. Agostini, S. Jeaugey, et al. GPU-initiated networking for nccl. Note: arXiv:2511.15076
- Hayashi et al. (2026) S. Hayashi, K. Morita, D. Mukunoki, T. Hoshino, and T. Katagiri VibeCodeHPC: an agent-based iterative prompting auto-tuner for hpc code generation using llms. Note: arXiv:2510.00031
- Hoefler and Belli (2015) T. Hoefler and R. Belli Scientific benchmarking of parallel computing systems: twelve ways to tell the masses when reporting performance results. In SC,
- Hwang et al. (2026) C. Hwang, P. Cheng, R. Dathathri, A. Jangda, S. Maleki, M. Musuvathi, et al. MSCCL++: rethinking gpu communication abstractions for ai inference. In ASPLOS,
- Jaber and Jaber (2026) J. Jaber and O. Jaber AutoKernel: autonomous gpu kernel optimization via iterative agent-driven search. Note: arXiv:2603.21331
- Jain et al. (2024) N. Jain, K. Han, A. Gu, W. Li, F. Yan, T. Zhang, et al. LiveCodeBench: holistic and contamination free evaluation of large language models for code. Note: arXiv:2403.07974
- Jimenez et al. (2024) C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, et al. SWE-bench: can language models resolve real-world github issues?. Note: arXiv:2310.06770
- Jin et al. (2026) C. Jin, Z. Jiang, Z. Bai, Z. Zhong, J. Liu, X. Li, et al. MegaScale-moe: large-scale communication-efficient training of mixture-of-experts models in production. In EuroSys,
- Kadosh et al. (2024) T. Kadosh, N. Hasabnis, V. A. Vo, N. Schneider, N. Krien, M. Capota, et al. MonoCoder: domain-specific code language model for hpc codes and tasks. Note: arXiv:2312.13322
- Kaplan et al. (2026) E. Kaplan, T. Bitan, L. Ghrayeb, L. Chen, T. Yotam, N. Hasabnis, et al. ParaCodex: a profiling-guided autonomous coding agent for reliable parallel code generation and translation. Note: arXiv:2601.04327
- Kong et al. (2025) L. Kong, J. Wei, H. Shen, and H. Wang ConCuR: conciseness makes state-of-the-art kernel generation. Note: arXiv:2510.07356
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, et al. Efficient memory management for large language model serving with pagedattention. In SOSP,
- Lange et al. (2025) R. T. Lange, Q. Sun, A. Prasad, M. Faldor, Y. Tang, and D. Ha Towards robust agentic cuda kernel benchmarking, verification, and optimization. Note: arXiv:2509.14279
- Li et al. (2025a) J. Li, S. Li, Z. Gao, Q. Shi, Y. Li, Z. Wang, et al. TritonBench: benchmarking large language model capabilities for generating triton operators. Note: arXiv:2502.14752
- Li et al. (2025b) S. Li, Z. Wang, Y. He, Y. Li, Q. Shi, J. Li, et al. AutoTriton: automatic triton programming with reinforcement learning in llms. Note: arXiv:2507.05687
- Li et al. (2026) X. Li, A. Wang, G. Wang, J. Li, and C. Shum CUDA-l1: improving cuda optimization via contrastive reinforcement learning. Note: arXiv:2507.14111
- Lin et al. (2026) E. Lin, S. Modi, S. K. S. Hari, Q. Huang, Z. Ye, N. Qin, et al. SOL-execbench: speed-of-light benchmarking for real-world gpu kernels against hardware limits. Note: arXiv:2603.19173
- Linux RDMA Project (2026) Linux RDMA Project rdma-core: RDMA core userspace libraries and daemons. Note: GitHub repository
- Liu et al. (2026) W. Liu, J. Xu, Y. Li, L. Zheng, T. Li, Q. Liu, et al. Dr. kernel: reinforcement learning done right for triton kernel generations. Note: arXiv:2602.05885
- Markthub et al. (2022) P. Markthub, J. Dinan, S. Potluri, and S. Howell Improving network performance of HPC systems using NVIDIA magnum IO, NVSHMEM, and GPUDirect Async. Note: NVIDIA Technical Blog
- Moonshot AI (2026) Moonshot AI Kimi K2.6. Note: Kimi API Documentation
- Narayanan et al. (2021) D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley, M. Patwary, V. Korthikanti, et al. Efficient large-scale language model training on gpu clusters using megatron-lm. In SC,
- Nichols et al. (2024) D. Nichols, J. H. Davis, Z. Xie, A. Rajaram, and A. Bhatele Can large language models write parallel code?. In HPDC,
- NVIDIA Corporation (2026a) NVIDIA Corporation ComputeEval: a benchmark for evaluating llm-generated cuda code. Note: Online
- NVIDIA Corporation (2026b) NVIDIA Corporation CUDA Programming Guide. Note: NVIDIA Corporation
- NVIDIA Corporation (2026c) NVIDIA Corporation NVIDIA Collective Communications Library (NCCL). Note: NVIDIA Developer
- NVIDIA Corporation (2026d) NVIDIA Corporation NVIDIA NVLink and NVLink Switch. Note: NVIDIA
- NVIDIA Corporation (2026e) NVIDIA Corporation NVSHMEM. Note: NVIDIA DeveloperAccessed: 2026-07-26 External Links:
- OpenAI (2026) OpenAI GPT-5.5 System Card. Note: OpenAI System Card
- Ouyang et al. (2025) A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, et al. KernelBench: can llms write efficient gpu kernels?. Note: arXiv:2502.10517
- Qin et al. (2025) R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, et al. Mooncake: trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot. In FAST,
- Ran et al. (2026) D. Ran, S. Xie, M. Ji, A. Liu, M. Wu, Y. Cao, et al. KernelBand: steering llm-based kernel optimization via hardware-aware multi-armed bandits. Note: arXiv:2511.18868
- Schneider et al. (2024) N. Schneider, N. Hasabnis, V. A. Vo, T. Kadosh, N. Krien, M. Capotă, et al. MPIrigen: mpi code generation through domain-specific language models. Note: arXiv:2402.09126
- Shoeybi et al. (2020) M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro Megatron-lm: training multi-billion parameter language models using model parallelism. Note: arXiv:1909.08053
- Spector et al. (2024) B. F. Spector, S. Arora, A. Singhal, D. Y. Fu, and C. Ré ThunderKittens: simple, fast, and adorable ai kernels. Note: arXiv:2410.20399
- Su et al. (2026) S. Su, X. Li, A. Wang, G. Wang, J. Li, and C. Shum CUDA-l2: surpassing cublas performance for matrix multiplication through reinforcement learning. Note: arXiv:2512.02551
- Sun et al. (2026) Q. Sun, J. Han, T. Li, Z. Tang, S. Chen, F. Yang, et al. KernelSkill: a multi-agent framework for gpu kernel optimization. Note: arXiv:2603.10085
- Valero-Lara et al. (2026) P. Valero-Lara, A. Young, T. Naughton III, C. Engelmann, A. Geist, J. S. Vetter, et al. ChatMPI: llm-driven mpi code generation for hpc workloads. In HPCAsia,
- Varadharajan et al. (2026) Y. S. V. Varadharajan, B. Hu, S. Agarwal, and A. Akella CUCo: an agentic framework for compute and communication co-design. Note: arXiv:2603.02376
- Wang et al. (2026) H. Wang, J. Zhang, K. Jiang, H. Wang, J. Chen, and J. Zhu KernelBenchX: a comprehensive benchmark for evaluating llm-generated gpu kernels. Note: arXiv:2605.04956
- Wei et al. (2025) A. Wei, T. Sun, Y. Seenichamy, H. Song, A. Ouyang, A. Mirhoseini, et al. Astra: a multi-agent system for gpu kernel performance optimization. Note: arXiv:2509.07506
- Wen et al. (2022) Y. Wen, Q. Guo, Q. Fu, X. Li, J. Xu, Y. Tang, et al. BabelTower: learning to auto-parallelized program translation. In ICML,
- Wen et al. (2025) Z. Wen, Y. Zhang, Z. Li, Z. Liu, L. Xie, and T. Zhang MultiKernelBench: a multi-platform benchmark for kernel generation. Note: arXiv:2507.17773
- Wiedemann et al. (2026) N. Wiedemann, Q. Leboutet, M. Paulitsch, D. Wofk, and B. Ummenhofer KernelFoundry: hardware-aware evolutionary gpu kernel optimization. Note: arXiv:2603.12440
- Woo et al. (2026) J. Woo, S. Zhu, A. Nie, Z. Jia, Y. Wang, and Y. Park TritonRL: training llms to think and code triton without cheating. Note: arXiv:2510.17891
- Xing et al. (2026) S. Xing, Y. Zhai, A. Jiang, Y. Dong, Y. Wu, Z. Ye, et al. FlashInfer-bench: building the virtuous cycle for ai-driven llm systems. Note: arXiv:2601.00227
- Yang et al. (2026) L. Yang, Y. Wang, S. Liang, L. Yang, D. Ying, C. You, et al. Are llm-generated gpu kernels production-ready? a trace-driven benchmark and optimization agent. Note: arXiv:2607.14541
- Zhang et al. (2025) S. Zhang, N. Zheng, H. Lin, Z. Jiang, W. Bao, C. Jiang, et al. Comet: fine-grained computation-communication overlapping for mixture-of-experts. Note: arXiv:2502.19811
- Zhao et al. (2025) C. Zhao, S. Zhou, L. Zhang, C. Deng, Z. Xu, Y. Liu, et al. DeepEP: an efficient expert-parallel communication library. Note: Online
- Zhao et al. (2026) Y. Zhao, X. Nie, K. Zhu, S. Ma, Z. Lai, H. Hao, Y. Zhou, B. Kasikci, and I. Stoica Unleashing scalable context parallelism for foundation models pre-training via fcp. In Proceedings of Machine Learning and Systems,
- Zheng et al. (2024) L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, et al. SGLang: efficient execution of structured language model programs. In NeurIPS,
- Zhipu AI (2026) Zhipu AI GLM-5.1: towards long-horizon tasks. Note: Zhipu AI
- Zhu et al. (2026a) J. Zhu, W. Chen, Q. Fan, Z. Ren, J. Wu, X. Z. Chai, et al. CUDABench: benchmarking llms for text-to-cuda generation. Note: arXiv:2603.02236
- Zhu et al. (2026b) X. Zhu, S. Peng, J. Guo, Y. Chen, Q. Guo, Y. Wen, et al. QiMeng-kernel: macro-thinking micro-coding paradigm for llm-based high-performance gpu kernel generation. In AAAI,
- Zhuo et al. (2025) T. Y. Zhuo, M. C. Vu, J. Chim, H. Hu, W. Yu, R. Widyasari, et al. BigCodeBench: benchmarking code generation with diverse function calls and complex instructions. Note: arXiv:2406.15877
