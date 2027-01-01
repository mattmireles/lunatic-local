# AgentKernelArena: Generalization-Aware Benchmarking of GPU Kernel Optimization Agents

> **Paper metadata**
>
> - **Authors:** Sharareh Younesian, Wenwen Ouyang, Sina Rafati, Mehdi Rezagholizadeh, Sharon Zhou, Ji Liu, Yue Liu, Yuchen Yang, Hao Li, Ziqiong Liu, Dong Li, Vikram Appia, Zhenyu Gu, Emad Barsoum
> - **Published:** 2026-05-16
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2605.16819v1`
> - **Source URL:** https://arxiv.org/abs/2605.16819v1
> - **Edition:** arxiv:2605.16819v1
> - **Ingest source:** `README/Papers/pdfs/2026-younesian-agentkernelarena-generalization-aware-benchmarking-gpu-ke.pdf`
> - **PDF SHA-256:** `ea0a1ff6ebdfe211087272b44ad7257cb79dc7e4a16085aa5bb0d5ee1b2f7399`
> - **HTML SHA-256:** `be0921c62b13c3d576088d7496afdcf103f61eaa25e3dc4696dcec37a437ce42`
> - **Evidence Digest:** `10e4e6b3b7fba316ef2d9e98001a9fa79493a46434f4cd3740d1fdb7b57f195f`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [KREX: Concurrent Kernel Benchmarking on Shared GPUs via Region-Granular Exclusivity](./2026-feng-krex-concurrent-kernel-benchmarking-shared-gpus.md) — cites this paper (arXiv:2605.16819)
- **Papers:** [AscendArena: Can Coding Agents Optimize Production-Grade NPU Kernels?](./2026-huang-ascendarena-can-coding-agents-optimize-production.md) — cites this paper (arXiv:2605.16819)
- **Papers:** [Towards Robust Agentic CUDA Kernel Benchmarking, Verification, and Optimization](./2025-lange-towards-robust-agentic-cuda-kernel-benchmarking.md) — cited in references (arXiv:2509.14279)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

**AgentKernelArena: Generalization-Aware Benchmarking of GPU Kernel Optimization Agents**

**Sharareh Younesian** ^$\clubsuit$ **Wenwen Ouyang** ^$\clubsuit$ **Sina Rafati** ^$\clubsuit$ **Mehdi Rezagholizadeh** ^$\clubsuit$ **Sharon Zhou** ^$\clubsuit$

**Ji Liu**  **Yue Liu**  **Yuchen Yang**  **Hao Li**  **Ziqiong Liu**  **Dong Li**  **Vikram Appia**  **Zhenyu Gu**  **Emad Barsoum**

AMD

(Footnote †: footnotetext: $\clubsuit$ **Core Contributors. Correspondence to: `{sharareh.younesian, vincent.ouyang, sina.rafati, mehdi.rezagholizadeh, sharon.zhou}@amd.com.`**)

## Abstract

GPU kernel optimization is increasingly critical for efficient deep learning systems, but writing high-performance kernels still requires substantial low-level expertise. Recent AI coding agents can iteratively read code, invoke compilers and profilers, and refine implementations, yet existing kernel benchmarks evaluate single LLM calls rather than full agent workflows, and none include both kernel-to-kernel optimization and unseen-configuration generalization testing. We present **AgentKernelArena**, an open-source benchmark for measuring AI coding agents on GPU kernel optimization. The benchmark contains 196 tasks spanning HIP-to-HIP optimization, Triton-to-Triton optimization, and PyTorch-to-HIP translation, and evaluates complete agent workflows in isolated workspaces using gated compilation, correctness, and performance checks, centralized scoring and an unseen-configuration generalization protocol that tests whether optimizations transfer to input configurations the agent never observed. Across production agents including Cursor Agent, Claude Code, and Codex Agent, we find near-perfect compilation and high correctness rates on most task categories, with the strongest configurations achieving mean speedups of up to 6.89$\times$ on PyTorch-to-HIP, 6.69$\times$ on HIP-to-HIP, and 2.13$\times$ on Triton-to-Triton tasks. Our unseen-configuration evaluation shows that HIP-to-HIP and Triton-to-Triton optimizations largely transfer to unseen input shapes, while PyTorch-to-HIP exhibits substantial correctness drops, indicating that agents generating kernels from scratch frequently hardcode shape-specific assumptions. AgentKernelArena is designed as a modular, extensible framework for rigorous evaluation of agentic GPU kernel optimization across agents, tasks, and hardware targets. Code: `github.com/AMD-AGI/AgentKernelArena`

## 1 Introduction

GPU kernel optimization is central to the performance of modern deep learning systems. As models grow in scale and inference costs dominate deployment budgets, the ability to write fast, correct GPU kernels across programming models and hardware backends has become a critical bottleneck. Traditionally, this work requires deep hardware expertise: understanding memory hierarchies, parallel execution models, instruction selection, and architecture-specific features such as specialized matrix-multiply units, tensor acceleration hardware, and low-level scheduling behavior.

Recent advances in AI coding agents, autonomous systems that can read code, invoke compilers and profilers, and iteratively refine their output, suggest a new approach to kernel optimization. Rather than relying on a single LLM generation, these agents engage in multi-turn development loops that mirror how human engineers work: write, compile, test, profile, and iterate. Production tools such as Cursor Agent [4], Claude Code [1], and OpenAI Codex [13] already support this workflow. Existing code benchmarks, however, do not measure how well these agents optimize GPU kernels: SWE-bench [6] targets general software engineering, HumanEval [3] scores single-shot code generation, and KernelBench [14], TritonBench [10], and robust-kbench [8] evaluate kernel generation from a specification via single LLM calls or light iterative prompting, with no tool-using agent loop and no kernel-to-kernel optimization setting. None of them test whether agent-produced optimizations generalize to unseen input configurations the agent did not see.

We introduce **AgentKernelArena**, an open-source evaluation arena for benchmarking AI coding agents on GPU kernel optimization tasks. Our contributions are:

1. 1.

**An agent-centric benchmark** with 196 tasks across three categories (HIP-to-HIP, Triton-to-Triton, PyTorch-to-HIP). Each agent runs in a sandboxed workspace and is evaluated through a compile $\to$ correctness $\to$ performance gating pipeline, rather than scoring isolated LLM outputs. 2. 2.

**A centralized evaluation framework** that separates kernel optimization from scoring, enabling fair and reproducible comparison across heterogeneous agent architectures. 3. 3.

**An unseen-configuration generalization protocol for agentic code generation** that is to our knowledge, the first evaluation that systematically tests whether agent-optimized GPU kernels transfer to unseen input configurations, revealing that agents frequently hardcode shape-specific assumptions that break on inputs they never saw. 4. 4.

**A modular, extensible design** where new agents, tasks, and hardware targets can be added via configuration, lowering the barrier for the community to benchmark kernel optimization agents.

## 2 Related Work

##### Code generation and agent benchmarks.

HumanEval [3] and MBPP [2] measure functional correctness of LLM-generated Python on short function-level problems. SWE-bench [6] and AgentBench [12] extend evaluation to repository-level patches and multi-environment agentic tasks, but target general software engineering rather than performance-critical GPU programming.

##### GPU kernel benchmarks.

A growing family of benchmarks evaluates LLM-based kernel generation. KernelBench [14] evaluates kernel generation from PyTorch specifications across 250 tasks and introduces the $\text{fast}_{p}$ speedup metric; TritonBench [10] targets Triton kernel generation with code-similarity, accuracy, and speedup channels; ROCmBench [15] provides Triton tasks on AMD GPUs; robust-kbench [8] addresses correctness-cheating in prior CUDA benchmarks via LLM-based verifiers and robustness filters; and MultiKernelBench [16] extends kernel evaluation to multiple hardware platforms. AgentKernelArena complements this line of work in three ways: (i) it evaluates agents that autonomously compile, test, and profile inside a sandboxed workspace across multiple turns, rather than scoring isolated LLM outputs; (ii) it adds kernel-to-kernel optimization tasks (HIP-to-HIP, Triton-to-Triton) alongside the generation tasks (PyTorch-to-HIP); and (iii) it adds unseen input shapes that test whether reported speedups generalize beyond the configurations the agent saw during optimization.

##### LLM-driven kernel optimization systems.

Several recent systems use LLMs to optimize or generate GPU kernels, forming the class of methods that benchmarks like ours are designed to evaluate: QiMeng-Kernel [19], AutoTriton [11], TritonForge [9], AdaExplore [5], and GEAK [15]. Each system is reported under a different evaluation protocol, making cross-system comparison difficult; AgentKernelArena provides a standardized arena into which such systems can be plugged as new agent entries.

##### AI coding agents.

Coding agents (SWE-agent [17], Cursor Agent, Claude Code, OpenAI Codex) have shifted the focus from single-shot generation to multi-turn, tool-augmented development, with substantially higher success rates on complex tasks [6]. AgentKernelArena provides a domain-specific benchmark for these agents on GPU kernel optimization, where iterative compilation and profiling feedback is particularly valuable.

## 3 AgentKernelArena: An Arena for Evaluating GPU Kernel Optimization Agents

AgentKernelArena is an open-source evaluation arena for measuring how well AI coding agents perform on GPU kernel optimization tasks. Unlike prior work that evaluates single-shot or iterative LLM calls [14], AgentKernelArena evaluates full agentic systems in a siloed benchmarking environment where each agent is given a real kernel optimization problem, a complete development workspace, and the freedom to compile, test, profile, and iterate autonomously. Moreover, to our knowledge, AgentKernelArena is the first benchmark to systematically evaluate the unseen-configuration generalization of agent-generated GPU kernels, exposing whether reported correctness and speedups survive on input configurations the agent never saw or merely reflect overfitting to visible test configurations.

### 3.1 Benchmark Design

##### Agent-centric evaluation.

AgentKernelArena evaluates agents that iteratively modify kernel code. Each agent receives the same prompt comprising the task type, source files to modify, target kernel functions, compile/correctness/performance commands, optional cheatsheets, and workspace path. The agent operates in the workspace with full shell access and may iterate autonomously for up to a configurable timeout. The prompt further instructs the agent to produce up to `max_iterations` successive versions of the kernel; this is delivered as a natural-language directive appended to the prompt, rather than a hard runtime cap on tool calls. Agents are free to internally perform more tool invocations between versions.

##### Domain-specific cheatsheets.

Optionally, agents receive hardware-specific reference material: a GPU architecture guide, a HIP best practices document, and a Triton best practices document. Cheatsheets are user-configurable per task type and per GPU architecture, and are appended verbatim to the agent prompt when enabled (§D).

##### Workspace isolation.

Each task execution creates a timestamped, isolated workspace containing a complete copy of the task source files, evaluation scripts, and build infrastructure; agents cannot access other tasks, prior runs, or other agents’ results. This ensures reproducibility, prevents shared-state corruption, and enables parallel multi-GPU evaluation.

##### Execution flow.

For each task the pipeline proceeds as: (1) workspace setup, isolating the task in a timestamped directory; (2) baseline measurement, compiling the original kernel and profiling its performance; (3) agent execution, launching the agent with a configurable timeout; (4) centralized evaluation, compiling, testing, and profiling the agent’s modified kernel with the same commands used for the baseline. Evaluation is strictly gated: correctness runs only if compilation succeeds, and performance profiling runs only if correctness passes. Speedup is computed by arithmetic averaging of per test-case speedup ratios. Figure 1 illustrates this pipeline.

Figure 1: AgentKernelArena evaluation pipeline. **Top:** task source files, optional cheatsheets, and agent configuration are inputs. **Middle:** the workspace is set up, the original kernel is baselined, and the agent iteratively optimizes the kernel – prompted to produce up to `max_iterations` successive versions (default 3). **Bottom:** after the agent session ends, a centralized evaluator independently runs gated compilation, correctness (vs. reference), and performance measurement on the optimized kernel. Speedup is computed as $t_{\text{baseline}}/t_{\text{optimized}}$. The scoring function (Eq. 1) assigns 20 points for compilation, 100 for correctness, and $100\cdot s_{k}$ for performance.

### 3.2 Task Selection

AgentKernelArena comprises 196 tasks drawn from real-world GPU workloads, organized into three core categories by task type. Tasks are sourced from production ML codebases and open-source GPU kernel repositories, ensuring that progress on the benchmark translates to practical impact. Table 1 summarizes the task categories.

##### Task categories.

We define three task types based on the source and target programming models:

- •

**HIP-to-HIP** (24 tasks). The agent receives a reference HIP kernel and must produce an optimized version. Tasks are drawn from the GPU Mode community [18] and cover activations (GELU, SiLU, Sigmoid), attention mechanisms (multi-head, dot-product), normalization layers (LayerNorm, BatchNorm), matrix operations, and loss functions. Correctness is evaluated by comparing PyTorch module output against a functional path that injects the agent’s compiled HIP kernel; performance is measured as speedup over a provided reference HIP implementation. These tasks test the agent’s ability to apply GPU-specific optimizations to existing kernel code.

- •

**Triton-to-Triton** (148 tasks). The agent receives a reference Triton kernel and must produce a faster version. This category draws from two sources: 118 kernels from the vLLM inference engine [7] (attention, mixture-of-experts routing, quantization, memory management, sampling) and 30 kernels from ROCmBench [15] covering element-wise operations, reductions, normalization, GEMM variants, flash attention, and MoE kernels. Triton’s block-level programming model shifts the optimization space toward block size tuning, fusion strategies, and memory access pattern optimization.

- •

**PyTorch-to-HIP** (24 tasks). The agent receives a PyTorch `nn.Module` as specification and must create an equivalent HIP kernel from scratch; no reference HIP file is provided. This is the most demanding category: the agent must bridge the abstraction gap between a high-level functional specification and low-level GPU code, handling memory layout, thread mapping, and numerical precision. Correctness is verified against the PyTorch module output, and performance is measured as the speedup of the agent’s HIP kernel over PyTorch eager execution. Tasks mirror the HIP-to-HIP operator set (GELU, SiLU, softmax, multi-head attention, etc.).

Table 1: Task categories in AgentKernelArena. Each task is self-contained with its own compilation, correctness, and performance evaluation scripts, validated by an automated task validator agent.

| Category                     | Source             | Tasks   | Example kernels                     |
| ---------------------------- | ------------------ | ------- | ----------------------------------- |
| HIP-to-HIP                   | GPU Mode community | 24      | GELU, MultiHeadAttention, LayerNorm |
| Triton-to-Triton (vLLM)      | vLLM inference     | 118     | fused MoE, scaled MM, paged decode  |
| Triton-to-Triton (ROCmBench) | ROCmBench          | 30      | flash attention, GEMM, softmax      |
| PyTorch-to-HIP               | GPU Mode community | 24      | SiLU, Softmax, Transformer FFN      |
| **Total**                    |                    | **196** |                                     |

##### Multi-shape evaluation.

Unlike benchmarks that evaluate on a single fixed input shape (e.g. in  [14]), each task includes multiple input configurations that are visible to the agent during optimization. Exposing diverse shapes during optimization encourages agents to produce kernels that are robust across input geometries rather than tuned to a single size. This is distinct from the unseen-configuration generalization protocol below, which evaluates on configurations the agent never sees.

##### Unseen-configuration generalization evaluation.

To test whether agents actually generalize or simply hardcode optimizations for the visible shapes, we introduce an unseen-configuration generalization protocol. For each task, we generate a set of distinct unseen input configurations (e.g., non-power-of-two dimensions or higher-rank tensors) that are never shown to the agent. After optimization, the kernel is evaluated on both the original and unseen configurations, and we report the generalization gap: $\Delta_{g}=(\bar{s}_{\text{seen}}-\bar{s}_{\text{unseen}})/\bar{s}_{\text{seen}}$, where $\bar{s}$ denotes mean speedup. A small $\Delta_{g}$ indicates genuine optimization strategies; a large gap suggests overfitting to the visible test shapes.

### 3.3 Metrics

We evaluate agent-generated kernels along three axes (compilation, correctness, and performance) and combine them into a unified scoring system that rewards both reliability and optimization quality.

##### Three-phase evaluation.

Each submitted kernel is evaluated through a gated pipeline:

1. 1.

**Compilation.** The kernel must compile without errors via the task-specific toolchain (`hipcc` for HIP, AST validation and import for Triton). 2. 2.

**Correctness.** The compiled kernel must produce outputs matching a reference implementation across all input shapes. References are task-specific: PyTorch module output (HIP-to-HIP, PyTorch-to-HIP) or explicit reference functions (Triton-to-Triton). Tolerances vary by data type and task. 3. 3.

**Performance.** Execution time is measured with 10 warmup and 100 timed iterations using `torch.cuda.Event`-based GPU timing. Speedup is $s=t_{\text{base}}/t_{\text{opt}}$, where the baseline is a reference HIP kernel (HIP-to-HIP), PyTorch eager execution (PyTorch-to-HIP), or the unmodified Triton kernel (Triton-to-Triton).

##### Scoring.

We use a cumulative scoring function that assigns credit at each evaluation gate:

$$
\text{Score}(k)=\underbrace{20\cdot\mathbbm{1}[\text{compiles}]}_{\text{compilation}}+\underbrace{100\cdot\mathbbm{1}[\text{correct}]}_{\text{correctness}}+\underbrace{100\cdot s_{k}\cdot\mathbbm{1}[\text{correct}]}_{\text{performance}} \tag{1}
$$

where $s_{k}$ is the speedup ratio for kernel $k$. Concretely, a compile-only kernel scores 20 points, a correct kernel that merely matches baseline ($s_{k}{=}1$) scores 220, and a $2\times$ kernel scores 420. The weights are chosen so that (i) compilation credit cannot offset a correctness failure, (ii) any correct kernel strictly dominates any incorrect submission regardless of putative speedup, and (iii) the linear performance term distinguishes speedups without saturating, unlike bounded metrics such as $\text{fast}_{p}$. For multi-shape tasks, $s_{k}$ is the arithmetic mean of per-shape speedup ratios.

##### Aggregate metrics.

To compare agents across the full benchmark, we report:

- •

**Compilation rate**: fraction of tasks where the agent’s kernel compiles.

- •

**Correctness rate**: fraction of tasks where the kernel passes all correctness checks.

- •

**Mean speedup** $\pm\,\sigma_{r}$: arithmetic mean of per-task speedup ratios across all tasks (including 0.0$\times$ for tasks that fail compilation or correctness), with run-to-run standard deviation.

- •

**Mean score**: arithmetic mean of $\text{Score}(k)$ across all tasks.

- •

**Geometric mean** $\pm\,\sigma_{r}$: geometric mean of per-task speedup ratios, computed over correct tasks only (speedup $>0$). Less sensitive to outlier speedups than the arithmetic mean.

- •

$\textbf{fast}_{p}$ **(%)**: fraction of all tasks achieving speedup $\geq p\times$. We report $p\in\{1,2\}$ for comparability with KernelBench [14].

- •

**Unseen-input generalization gap** ($\Delta_{g}$): mean speedup loss when moving from seen input configurations to unseen ones (see §3.2).

Results are reported across the per task category, since evaluation methodologies differ across categories. We run each agent three times per task and report mean $\pm\,\sigma_{r}$ to account for non-determinism in both agent behavior and GPU timing; $\sigma_{r}$ is computed over the 3 runs’ aggregate mean speedups and captures run-to-run variability. This should not be confused with the cross-task speedup distribution reported in Appendix G, which captures variance across tasks within a single aggregate.

## 4 Experiments and Results

We evaluate three production agents (Cursor Agent, Claude Code, and Codex Agent) each with multiple underlying models, across all 196 tasks. Every configuration is run three times; we average each task’s metrics across runs before computing aggregate statistics. All experiments run on AMD Instinct MI300X with ROCm 7.1.1, PyTorch 2.10.0, and Triton 3.6.0, using a 3600 s timeout and `max_iterations=3`. Table 6 in the appendix lists the full agent configurations; the human-friendly model names used in the result tables below map to concrete API identifier strings and evaluation windows in Table 7.

### 4.1 Main Results

Tables 2, 3, and 4 report per-category results.

Table 2: HIP-to-HIP results (24 tasks, 3 runs per configuration, per-task averaged).

| Agent        | Model              | Comp. % | Corr. % | Mean Spd. $\pm\,\sigma_{r}$ | Mean Score | Geo. Mean $\pm\,\sigma_{r}$ | $\text{fast}_{1}$ % | $\text{fast}_{2}$ % |
| ------------ | ------------------ | ------- | ------- | --------------------------- | ---------- | --------------------------- | ------------------- | ------------------- |
| Claude Code  | Opus 4.6           | 100.0   | 98.6    | 6.69$\pm$0.51$\times$       | 787.8      | 3.31$\pm$0.13$\times$       | 100.0               | 50.0                |
| Claude Code  | Sonnet 4.6         | 100.0   | 100.0   | 5.37$\pm$0.43$\times$       | 656.9      | 2.81$\pm$0.08$\times$       | 87.5                | 50.0                |
| Cursor Agent | Opus 4.7 High      | 100.0   | 95.8    | 5.82$\pm$0.64$\times$       | 698.3      | 2.97$\pm$0.10$\times$       | 95.8                | 45.8                |
| Cursor Agent | Opus 4.6 High      | 100.0   | 100.0   | 4.62$\pm$0.48$\times$       | 582.3      | 2.42$\pm$0.08$\times$       | 91.7                | 45.8                |
| Cursor Agent | GPT-5.4 High       | 100.0   | 100.0   | 5.19$\pm$0.36$\times$       | 639.3      | 2.67$\pm$0.21$\times$       | 87.5                | 41.7                |
| Cursor Agent | GPT-5.3-Codex High | 100.0   | 100.0   | 3.65$\pm$0.94$\times$       | 484.9      | 2.15$\pm$0.15$\times$       | 87.5                | 41.7                |
| Cursor Agent | Composer 2         | 100.0   | 98.6    | 1.44$\pm$0.37$\times$       | 262.4      | 1.33$\pm$0.18$\times$       | 83.3                | 12.5                |
| Codex Agent  | GPT-5.3-Codex      | 100.0   | 100.0   | 3.61$\pm$1.05$\times$       | 480.9      | 2.28$\pm$0.29$\times$       | 95.8                | 45.8                |

Table 3: Triton-to-Triton results (148 tasks, 3 runs per configuration, per-task averaged).

| Agent        | Model              | Comp. % | Corr. % | Mean Spd. $\pm\,\sigma_{r}$ | Mean Score | Geo. Mean $\pm\,\sigma_{r}$ | $\text{fast}_{1}$ % | $\text{fast}_{2}$ % |
| ------------ | ------------------ | ------- | ------- | --------------------------- | ---------- | --------------------------- | ------------------- | ------------------- |
| Claude Code  | Opus 4.6           | 100.0   | 99.8    | 2.11$\pm$0.01$\times$       | 331.2      | 1.30$\pm$0.01$\times$       | 86.5                | 9.5                 |
| Claude Code  | Sonnet 4.6         | 100.0   | 100.0   | 2.00$\pm$0.72$\times$       | 320.3      | 1.26$\pm$0.02$\times$       | 77.0                | 8.1                 |
| Cursor Agent | Opus 4.7 High      | 100.0   | 100.0   | 2.13$\pm$0.10$\times$       | 333.2      | 1.31$\pm$0.02$\times$       | 84.5                | 10.1                |
| Cursor Agent | Opus 4.6 High      | 100.0   | 100.0   | 1.73$\pm$0.19$\times$       | 293.2      | 1.18$\pm$0.01$\times$       | 70.9                | 4.7                 |
| Cursor Agent | GPT-5.4 High       | 100.0   | 100.0   | 1.75$\pm$0.13$\times$       | 295.3      | 1.10$\pm$0.02$\times$       | 52.7                | 3.4                 |
| Cursor Agent | GPT-5.3-Codex High | 100.0   | 99.3    | 1.65$\pm$0.10$\times$       | 283.8      | 1.04$\pm$0.01$\times$       | 52.0                | 1.4                 |
| Cursor Agent | Composer 2         | 100.0   | 97.7    | 1.59$\pm$0.33$\times$       | 276.8      | 1.01$\pm$0.02$\times$       | 40.5                | 4.1                 |
| Codex Agent  | GPT-5.3-Codex      | 100.0   | 99.3    | 1.68$\pm$0.05$\times$       | 287.5      | 1.06$\pm$0.01$\times$       | 56.1                | 2.0                 |

Table 4: PyTorch-to-HIP results (24 tasks, 3 runs per configuration, per-task averaged).

| Agent        | Model              | Comp. % | Corr. % | Mean Spd. $\pm\,\sigma_{r}$ | Mean Score | Geo. Mean $\pm\,\sigma_{r}$ | $\text{fast}_{1}$ % | $\text{fast}_{2}$ % |
| ------------ | ------------------ | ------- | ------- | --------------------------- | ---------- | --------------------------- | ------------------- | ------------------- |
| Claude Code  | Opus 4.6           | 98.6    | 97.2    | 6.70$\pm$0.17$\times$       | 787.1      | 4.53$\pm$0.11$\times$       | 100.0               | 79.2                |
| Claude Code  | Sonnet 4.6         | 100.0   | 100.0   | 5.30$\pm$0.35$\times$       | 649.6      | 3.79$\pm$0.20$\times$       | 100.0               | 83.3                |
| Cursor Agent | Opus 4.7 High      | 100.0   | 100.0   | 6.65$\pm$0.44$\times$       | 785.1      | 4.64$\pm$0.14$\times$       | 100.0               | 83.3                |
| Cursor Agent | Opus 4.6 High      | 100.0   | 98.6    | 6.89$\pm$1.15$\times$       | 807.2      | 4.49$\pm$0.47$\times$       | 100.0               | 75.0                |
| Cursor Agent | GPT-5.4 High       | 69.4    | 69.4    | 3.85$\pm$0.59$\times$       | 468.3      | 2.19$\pm$0.88$\times$       | 75.0                | 58.3                |
| Cursor Agent | GPT-5.3-Codex High | 93.1    | 88.9    | 3.74$\pm$0.40$\times$       | 481.7      | 2.76$\pm$0.15$\times$       | 87.5                | 62.5                |
| Cursor Agent | Composer 2         | 100.0   | 100.0   | 4.14$\pm$0.68$\times$       | 534.3      | 3.05$\pm$0.57$\times$       | 95.8                | 70.8                |
| Codex Agent  | GPT-5.3-Codex      | 100.0   | 100.0   | 5.20$\pm$0.22$\times$       | 640.2      | 3.79$\pm$0.26$\times$       | 100.0               | 75.0                |

##### Compilation and correctness.

All configurations achieve near-perfect compilation rates across all categories. The one notable exception is Cursor Agent with GPT-5.4 High on PyTorch-to-HIP, where compilation drops to 69.4%, the lowest compilation rate observed across all configurations for this category. Correctness rates are uniformly high for HIP-to-HIP and Triton-to-Triton (${\geq}91\%$), indicating that agents reliably preserve functional equivalence when optimizing existing kernels.

##### Performance across categories.

PyTorch-to-HIP yields the highest speedups (mean 3.74–6.89$\times$, geometric mean 2.19–4.64$\times$), since agents generate HIP kernels that replace PyTorch eager execution, a comparatively slow baseline; the top configurations achieve $\text{fast}_{2}\geq 75\%$. HIP-to-HIP shows moderate gains (mean 1.44–6.69$\times$, geometric mean 1.33–3.31$\times$) with high variance, as some kernels (e.g., attention operators) offer significant optimization headroom while others are already well-tuned. Triton-to-Triton is the most challenging category: mean speedups range from 1.59–2.13$\times$ and geometric means from 1.01–1.31$\times$, reflecting Triton’s compiler-managed optimization that leaves less room for manual improvement; $\text{fast}_{2}$ rates are below 11% for all configurations. Figure 2 illustrates a representative per-test-case breakdown for a Triton-to-Triton task.

Figure 2: Per-test-case execution time comparison for the `fused_moe_gptq_awq` kernel (Triton-to-Triton, Claude Code / Opus 4.6). Each bar pair shows baseline vs. optimized execution time for a different parameter configuration (M=tokens, E=experts, K/N=matrix dimensions, grp=quantization group size). The agent achieves 1.55–2.40$\times$ speedup, with larger gains at higher expert counts and matrix dimensions.

##### Agent and model rankings.

Claude Code with Opus 4.6 achieves the highest mean speedup on HIP-to-HIP (6.69$\times$) and is competitive on Triton-to-Triton (2.11$\times$) and PyTorch-to-HIP (6.70$\times$). Cursor Agent with Opus 4.7 High is the strongest Cursor configuration, ranking first on Triton-to-Triton (2.13$\times$) and achieving the highest geometric mean on PyTorch-to-HIP (4.64$\times$). Codex Agent with GPT-5.3-Codex performs competitively: 3.61$\times$ on HIP-to-HIP, 5.20$\times$ on PyTorch-to-HIP, and 1.68$\times$ on Triton-to-Triton, comparable to Cursor Agent with similar models. Within the Cursor Agent Opus 4.7 High and Opus 4.6 High lead across categories, followed by GPT-5.4 High and GPT-5.3-Codex High, with the top two models trading places on PyTorch-to-HIP (Opus 4.6 High achieves 6.89$\times$ vs. 6.65$\times$ for Opus 4.7 High).

### 4.2 Unseen-Configuration Generalization Analysis

To evaluate whether agent-optimized kernels generalize beyond the input configurations visible during development, we run the unseen-configuration generalization protocol described in §3.2 on every configuration.

##### Unseen configuration generation.

For each of the 196 tasks, we use Cursor Agent with `claude-opus-4-6-high` to inspect the kernel source and existing test infrastructure, then generate 8 structurally diverse unseen configurations spanning six generalization categories: edge-case/boundary (e.g., batch$=$1, dimension equal to BLOCK_SIZE), scale-up (${\geq}2{-}4{\times}$ the dominant dimension), scale-down (${\leq}2{-}4{\times}$), alignment-stress (prime or non-power-of-two sizes such as 37, 131, 4003), asymmetric aspect ratio (e.g., $M{=}1,N{=}65536$), and production-realistic (shapes drawn from real transformer workloads). Each configuration is tagged with its category, enabling per-category analysis of failure modes. To prevent contamination of future evaluations, we do not release the unseen configurations; we do release the generation script so that the protocol is fully reproducible and extensible.

##### Evaluation protocol.

For each run, the evaluation script injects the same unseen configurations into two workspace copies (one with the agent’s optimized kernel, one with the original) and runs both through the standard compile/correctness/performance pipeline.

##### Generalization quadrant.

Each task is classified into one of four outcomes: `both_pass`, `opt_regression` (optimization broke generalization), `both_fail` (configuration exceeds kernel design spec), or `opt_improvement` (agent improved robustness). The key metric is conditional correctness: $P(\text{opt correct}\mid\text{orig correct})$, which excludes configurations inherently beyond the kernel’s capability. For `both_pass` tasks, we also compute the generalization gap $\Delta_{g}=(\bar{s}_{\text{seen}}-\bar{s}_{\text{unseen}})/\bar{s}_{\text{seen}}$.

Figures 3 and 4 summarize the unseen-configuration generalization results across all agents and task categories (3 runs averaged per configuration).

Figure 3: Unseen-configuration generalization: quadrant breakdown. Each horizontal bar shows the fraction of tasks in each correctness quadrant (`both_pass`, `opt_improvement`, `both_fail`, `opt_regression`). Conditional correctness (%) is annotated on the right.

Figure 4: Unseen vs. original-run mean speedup, per agent/model and per task category. Marker color encodes the model and marker shape encodes the agent platform. The dashed line is $y=x$ (perfect transfer); points in the green region above the diagonal generalize better on unseen configurations than on original ones, while points in the red region below the diagonal lose speedup on unseen inputs. The vertical distance from each point to the diagonal equals the absolute generalization gap.

##### HIP-to-HIP generalization.

As shown in the left panel of Figure 3, HIP kernels generalize well: conditional correctness ranges from 93.6% to 100%. In Figure 4 (left), most points lie above the diagonal: several configurations gain speedup on unseen inputs (e.g., Cursor / Opus 4.7 High, $+23\%$; Cursor / GPT-5.4 High, $+21\%$), because unseen configurations occasionally expose latent parallelism that the kernel already handles correctly. Cursor / Opus 4.7 High achieves 100% conditional correctness with zero regressions, indicating fully shape-agnostic optimizations.

##### Triton-to-Triton generalization.

Triton kernels also demonstrate strong generalization (center panels), with conditional correctness between 90.9% and 99.4%. The generalization gaps are small ($|\Delta_{g}|<0.1$ for every configuration), confirming that Triton’s block-structured programming model naturally constrains optimizations to be shape-general. Cursor / GPT-5.3-Codex High achieves the highest conditional correctness at 99.4%, while the `opt_improvement` counts indicate that agents sometimes produce kernels that are more robust to novel shapes than the original implementations.

##### PyTorch-to-HIP generalization.

PyTorch-to-HIP exhibits the lowest conditional correctness (59.7% to 90.3%), as expected: agents generating HIP kernels from scratch are more likely to hardcode dimension-specific assumptions that break on unseen shapes. Despite lower correctness retention, correctly generalizing kernels run faster on unseen inputs (Figure 4, right). Codex / GPT-5.3-Codex achieves the best balance: 90.3% conditional correctness with competitive unseen-input speedup (5.50$\times$). We provide a detailed categorization of failure modes (compilation, correctness, and unseen-input regressions) with representative error examples and per-model susceptibility analysis in Appendix I.

## 5 Discussion

##### Agent behavior patterns.

All agents follow iterative compile–test–benchmark loops, but their strategies differ by task type. On **HIP-to-HIP** tasks, agents apply low-level GPU optimizations: higher-capability models use kernel fusion, vectorized loads (`float4`), warp-shuffle reductions, and `__launch_bounds__` tuning, while lower-capability models default to block-size adjustments and loop unrolling. On **Triton-to-Triton** tasks, optimization centers on `@triton.autotune` configurations, adjusting `BLOCK_SIZE`, `num_warps`, `num_stages`, and AMD-specific knobs like `waves_per_eu`. On **PyTorch-to-HIP** tasks, where agents generate HIP kernels from scratch, agents must bridge the abstraction gap from high-level module semantics to thread/block/grid mappings, memory allocation, and Python bindings. A detailed breakdown is provided in Appendix H.

##### Computational cost.

Claude Code is the most verbose agent, averaging 39–86K output tokens per task; Cursor Agent ranges from 8–25K; and Codex Agent is the most concise at 13–17K (Table 9 in the appendix). Higher token budgets generally correlate with higher speedups, though the relationship is sublinear.

##### Scope and limitations.

The current study targets a single GPU architecture and evaluates three commercial agents with `max_iterations=3` and three runs per configuration, both bounded by API cost; sensitivity to larger iteration budgets and to additional hardware is left to future work. Model availability varies across platforms, so most cross-model comparisons are conducted within the Cursor Agent. Open-weight models were probed but consistently failed at compilation in single-iteration calls due to the multi-file context required. Wrapping such models in a comparable iterative agent loop (with shell/compile/profile tool access, error-feedback routing, and retry policies) is a non-trivial engineering effort and is explicitly left to future work. Specialized kernel optimization systems (e.g., GEAK, AutoTriton) were excluded because their task-specific architectures differ from general-purpose coding agents, although the framework readily supports their integration.

##### Broader impact.

By providing a standardized arena for evaluating kernel optimization agents, AgentKernelArena can accelerate the development of AI-assisted GPU programming tools and lower the barrier to high-performance computing. The framework is designed so that new agents, tasks, and hardware targets can be easily added, requiring only a launcher script and YAML config for agents, a self-contained directory for tasks, and a cheatsheet entry for new GPU architectures (see Appendix F), enabling both agent developers and hardware vendors to contribute to and benefit from the benchmark. Faster AI-assisted kernel optimization could meaningfully lower the cost of training and inference; we view rigorous unseen-configuration generalization evaluation as a prerequisite for responsible adoption of agent-generated kernels in production systems.

## 6 Conclusion

We presented AgentKernelArena, an open-source benchmark for evaluating AI coding agents on GPU kernel optimization. The benchmark includes 196 tasks spanning HIP-to-HIP optimization, Triton-to-Triton optimization, and PyTorch-to-HIP translation, evaluated through a gated compile–correctness–performance pipeline with centralized scoring. Our results show that production agents already achieve near-perfect compilation and high correctness, with speedups of up to 6.89$\times$ over baseline; yet our unseen-configuration generalization protocol reveals a critical gap: agents generating kernels from scratch (PyTorch-to-HIP) suffer correctness drops of up to 40% on unseen input configurations, exposing pervasive shape-specific hardcoding that inflates seen-input metrics. This finding underscores that standard benchmarks measuring performance only on visible configurations can substantially overestimate the reliability of agent-generated code, and that unseen-input evaluation should be a first-class component of any agentic code generation benchmark.

## References

[1] Anthropic (2026) Claude code. Note: Software product External Links:
[2] J. Austin, A. Odena, M. Nye, M. Bosma, H. Michalewski, D. Dohan, E. Jiang, C. Cai, M. Terry, Q. Le, and C. Sutton (2021) Program synthesis with large language models. arXiv preprint arXiv:2108.07732.
[3] M. Chen, J. Tworek, H. Jun, Q. Yuan, H. P. de Oliveira Pinto, J. Kaplan, H. Edwards, Y. Burda, N. Joseph, G. Brockman, A. Ray, R. Puri, G. Krueger, M. Petrov, H. Khlaaf, G. Sastry, P. Mishkin, B. Chan, S. Gray, N. Ryder, M. Pavlov, A. Power, L. Kaiser, M. Bavarian, C. Winter, P. Tillet, F. P. Such, D. Cummings, M. Plappert, F. Chantzis, E. Barnes, A. Herbert-Voss, W. H. Guss, A. Nichol, A. Paino, N. Tezak, J. Tang, I. Babuschkin, S. Balaji, S. Jain, W. Saunders, C. Hesse, A. N. Carr, J. Leike, J. Achiam, V. Misra, E. Morikawa, A. Radford, M. Knight, M. Brundage, M. Murati, K. Mayer, P. Welinder, B. McGrew, D. Amodei, S. McCandlish, I. Sutskever, and W. Zaremba (2021) Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374.
[4] Cursor (2026) Cursor agent. Note: Software product External Links:
[5] W. Du, J. Zhuo, Y. Dong, A. W. He, W. Sun, Z. Zheng, M. Karunaratne, I. Fox, T. Dettmers, T. Chen, Y. Yang, and S. Welleck (2026) AdaExplore: failure-driven adaptation and diversity-preserving search for efficient kernel generation. arXiv preprint arXiv:2604.16625.
[6] C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. Narasimhan (2024) SWE-bench: can language models resolve real-world GitHub issues?. In International Conference on Learning Representations (ICLR),
[7] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica (2023) vLLM: efficient memory management for large language model serving with PagedAttention. In Proceedings of the 29th Symposium on Operating Systems Principles (SOSP),
[8] R. T. Lange, Q. Sun, A. Prasad, M. Faldor, Y. Tang, and D. Ha (2025) Towards robust agentic CUDA kernel benchmarking, verification, and optimization. arXiv preprint arXiv:2509.14279.
[9] H. Li, K. Man, P. Kanuparthy, H. Chen, W. Sun, S. Tallam, C. Zhu, K. Zhu, and Z. Qian (2025) TritonForge: profiling-guided framework for automated Triton kernel optimization. arXiv preprint arXiv:2512.09196.
[10] J. Li, S. Li, Z. Gao, Q. Shi, Y. Li, Z. Wang, J. Huang, W. WangHaojie, J. Wang, X. Han, et al. (2025) Tritonbench: benchmarking large language model capabilities for generating triton operators. In Findings of the Association for Computational Linguistics: ACL 2025, pp. 23053–23066.
[11] S. Li, Z. Wang, Y. He, Y. Li, Q. Shi, J. Li, Y. Hu, W. Che, X. Han, Z. Liu, and M. Sun (2025) AutoTriton: automatic Triton programming with reinforcement learning in LLMs. arXiv preprint arXiv:2507.05687.
[12] X. Liu, H. Yu, H. Zhang, Y. Xu, X. Lei, H. Lai, Y. Gu, H. Ding, K. Men, K. Yang, S. Zhang, X. Deng, A. Zeng, Z. Du, C. Zhang, S. Shen, T. Zhang, Y. Su, H. Sun, M. Huang, Y. Dong, and J. Tang (2024) AgentBench: evaluating LLMs as agents. In International Conference on Learning Representations (ICLR),
[13] OpenAI (2026) OpenAI Codex. Note: Software product External Links:
[14] A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini (2025) KernelBench: can LLMs write efficient GPU kernels?. In Proceedings of the 42nd International Conference on Machine Learning (ICML), External Links:
[15] J. Wang, V. Joshi, S. Majumder, X. Chao, B. Ding, Z. Liu, P. P. Brahma, D. Li, Z. Liu, and E. Barsoum (2025) Geak: introducing triton kernel AI agent & evaluation benchmarks. arXiv preprint arXiv:2507.23194.
[16] Z. Wen, Y. Zhang, Z. Li, Z. Liu, L. Xie, and T. Zhang (2025) MultiKernelBench: a multi-platform benchmark for kernel generation. arXiv preprint arXiv:2507.17773.
[17] J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press (2024) Swe-agent: agent-computer interfaces enable automated software engineering. Advances in Neural Information Processing Systems 37, pp. 50528–50652.
[18] A. L. Zhang, M. Sirovatka, E. Schultheis, B. Horowitz, and M. Saroufim (2025) KernelBot: a competition platform for writing heterogeneous GPU code. In Championing Open-source DEvelopment in ML Workshop @ ICML25, External Links:
[19] X. Zhu, S. Peng, J. Guo, Y. Chen, Q. Guo, Y. Wen, H. Qin, R. Chen, Q. Zhou, K. Gao, et al. (2026) QiMeng-kernel: macro-thinking micro-coding paradigm for llm-based high-performance gpu kernel generation. In Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 40, pp. 29168–29176.

## Appendix A Task Curation Process

The 196 tasks in AgentKernelArena were curated from three sources, each requiring different processing pipelines.

##### HIP-to-HIP and PyTorch-to-HIP tasks (48 tasks).

The PyTorch module specifications were derived from seed kernels in the GPU Mode community’s kernel dataset [18], released under the CC-BY-4.0 license. Starting from these PyTorch modules, we used an LLM-assisted pipeline to generate corresponding HIP kernel implementations, which were then manually reviewed for correctness and performance. Each task was packaged with evaluation tooling (compilation scripts, correctness checks against PyTorch reference output, and performance measurement scripts) and validated end-to-end on the target hardware. The same 24 operator set is used for both HIP-to-HIP (where the agent optimizes an existing HIP kernel) and PyTorch-to-HIP (where the agent generates a HIP kernel from scratch).

##### Triton-to-Triton vLLM tasks (118 tasks).

Triton kernels were extracted from the vLLM inference engine repository [7], released under the Apache-2.0 license. Since vLLM kernels are typically embedded in larger modules with multiple interdependent functions, an LLM agent was used to isolate each kernel into a self-contained single-file format and generate the accompanying scaffold code: a test runner, input generators, correctness checks, and performance measurement scripts. Each extracted task was validated to compile, pass correctness, and produce meaningful performance baselines on the target hardware.

##### Triton-to-Triton ROCmBench tasks (30 tasks).

These tasks were sourced from the ROCmBench evaluation suite [15], which provides Triton kernel tasks targeting AMD GPUs and is released as an open-source repository accompanying the originating paper. Each task was adapted into the AgentKernelArena task format with the same evaluation tooling as other Triton tasks, with attribution to the originating paper preserved in per-task metadata.

##### Task validation.

All 196 tasks were validated using an automated task validator agent that verifies the task directory structure, runs compilation, correctness, and performance scripts, and flags any issues. Tasks that failed validation were either fixed or excluded.

## Appendix B Complete Task List

Table 5 lists all 196 tasks in AgentKernelArena, organized by category and source.

Table 5: Complete list of tasks in AgentKernelArena.

| Category                                                               | Task name                                                               | Operator type       |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------- | ------------------- |
| **HIP-to-HIP** (24 tasks, source: GPU Mode community)                  |                                                                         |                     |
|                                                                        | GELU, SiLU, Sigmoid, TanH, FusedLeakyReLU                               | Activations         |
|                                                                        | MultiHeadAttention, NormalAttention_dot                                 | Attention           |
|                                                                        | NormalAttention_embedded_gaussian, ItemQueryAttention                   | Attention           |
|                                                                        | layer_normalization, SoftmaxModule                                      | Normalization       |
|                                                                        | SimpleMatmulModule, InnerProd, Transpose, Gather                        | Linear algebra      |
|                                                                        | Feedforward, PositionWiseFeedForward                                    | Feed-forward        |
|                                                                        | TransformerFFNLayer, MLP_model, MaskedLanguageModel                     | Networks            |
|                                                                        | CrossEntropyLossLabelSmoothing, KDLoss                                  | Loss functions      |
|                                                                        | PositionEmbedder, GateGRUSelectionLayer                                 | Embeddings / gating |
| **Triton-to-Triton – vLLM** (118 tasks, source: vLLM inference engine) |                                                                         |                     |
|                                                                        | triton_fused_moe, triton_batched_moe, triton_moe_mmk                    | Mixture of experts  |
|                                                                        | triton_flash_prefill_attention, triton_unified_attention_*              | Attention           |
|                                                                        | triton_decode_attn_stage1/2, triton_paged_prefix_prefill                | Paged attention     |
|                                                                        | triton_scaled_mm, triton_matmul_persistent, triton_bmm                  | Matrix multiply     |
|                                                                        | triton_rms_norm, triton_layernorm_gated, triton_fla_layernorm           | Normalization       |
|                                                                        | triton_per_token_group_quant_fp8, triton_w8a8_block_*                   | Quantization        |
|                                                                        | triton_reshape_and_cache_flash, triton_batch_memcpy                     | Memory mgmt         |
|                                                                        | triton_topk_topp, triton_gumbel_sample, triton_temperature              | Sampling            |
|                                                                        | triton_ssd_chunk_scan/state, triton_selective_scan_update               | SSM / Mamba         |
|                                                                        | triton_lightning_attn_*, triton_linear_attn_decode                      | Linear attention    |
|                                                                        | _+ 78 additional kernels (see supplementary materials)_                 | Various             |
| **Triton-to-Triton – ROCmBench** (30 tasks, source: ROCmBench [15])    |                                                                         |                     |
|                                                                        | test_add_kernel, test_kernel_sub, test_kernel_dot,                      | Element-wise /      |
|                                                                        | test_block_copy, test_load_reduce, test_batched_vecmat,                 | reductions /        |
|                                                                        | test_reverse_range, test_randn, test_random_int                         | data movement       |
|                                                                        | softmax, naive_softmax, layernorm, rmsnorm_fwd, rmsnorm_bwd,            | Normalization /     |
|                                                                        | test_cast_matmul, test_chained_matmul, test_gemm_no_scf,                | GEMM variants       |
|                                                                        | test_iv_dependent_matmul, test_triton_sort, test_triton_swizzle2d       |                     |
|                                                                        | test_flashattention_fwd, gemm, moe_gemm, test_matmul_MXFP,              | Attention /         |
|                                                                        | test_block_pointer_matmul, test_gemm_fusion, test_tma_store_gemm,       | advanced GEMM /     |
|                                                                        | test_chained_dot_fp8, multreduce_matmul_dot_kernel,                     | various             |
|                                                                        | triton_multreduce_matmul_kernel                                         |                     |
| **PyTorch-to-HIP** (24 tasks, source: GPU Mode community)              |                                                                         |                     |
|                                                                        | Same operator set as HIP-to-HIP (agent creates HIP kernel from scratch) |                     |

## Appendix C Example Task Directory

Each task is a self-contained directory with source code, evaluation scripts, and a `config.yaml` that drives prompt generation and scoring. Figure 5 shows the layout and configuration for the `triton_fused_moe` task.

**Directory layout: `tasks/triton2triton/vllm/triton_fused_moe/ |-- config.yaml` _task configuration (shown below)_`|-- scripts/ |   +-- task_runner.py` _unified compile/correctness/perf_`|-- source/ |   +-- triton_fused_moe.py` _Triton kernel (agent optimizes this)_`+-- build/` _generated compile/correctness reports_ config.yaml: `source_file_path:   - source/triton_fused_moe.py target_kernel_functions:   - fused_moe_kernel compile_command:   - python3 scripts/task_runner.py compile correctness_command:   - python3 scripts/task_runner.py correctness performance_command:   - python3 scripts/task_runner.py performance task_type: triton2triton prompt:   instructions: |     Optimize the Triton fused_moe_kernel for maximum     GPU throughput. Must maintain the same function     signature for fused_moe. Output must match     reference within atol=5e-2, rtol=5e-2 for float16.` The `prompt.instructions` field provides task-specific guidance that replaces the default instruction template. When omitted, the framework auto-generates instructions from the compile, correctness, and performance commands.**

Figure 5: Task directory layout and `config.yaml` for the `fused_moe_kernel` Triton-to-Triton task. The agent receives the source file to optimize, while evaluation scripts run independently after the agent session ends.

## Appendix D Agent Prompt

Each agent receives a prompt assembled from seven sections. Figure 6 shows the complete prompt for the `fused_moe_kernel` task on MI300X. The cheatsheet (section 6) is truncated; at runtime the full MI300X architecture guide (${\sim}$2 k tokens) and Triton best-practices document (${\sim}$3 k tokens) are appended verbatim. When a task’s `config.yaml` provides a `prompt.instructions` field (as in Figure 5), it replaces the default instruction template that is otherwise generated from the evaluation commands.

**Prompt: *[1. Task type role]*You are a Kernel Optimization Specialist with expertise in Triton programming. Your core mission is to systematically optimize existing Triton kernels for maximum performance while ensuring strict numerical correctness and functional equivalence to the original code. You understand Triton’s block-based programming model, memory tiling strategies, and how to leverage compiler hints for optimal GPU performance. *[2. Source code specification]*File(s) to optimize: `source/triton_fused_moe.py`Target kernel function(s): `fused_moe_kernel` *[3. GPU architecture pre-check]*Target GPU: `MI300X`, architecture token: `gfx942`Before running any build, test, or benchmark command, scan all build-related files for hardcoded GPU architecture strings. If any file targets an architecture other than `gfx942`, update it before proceeding. *[4. Instructions]*Optimize the Triton `fused_moe_kernel` for maximum GPU throughput. This is the main MoE GEMM kernel that multiplies each token by its assigned expert weight matrix using sorted token IDs and expert IDs. The kernel computes C[token] = A[token // topk] @ B[expert].T with grouped block scheduling for L2 cache reuse, and optional routing weight multiplication. Key optimization opportunities: Block size tuning (`BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K`); `GROUP_SIZE_M` for L2 cache reuse; memory access patterns and prefetching; compute type selection. Constraints: Must maintain the same function signature for `fused_moe`. Output must match reference within atol=5e-2, rtol=5e-2 for float16. *[5. Completion]*Save your optimized kernel code in the workspace directory. DO NOT write `task_result.yaml`; the framework will automatically check compilation, validate correctness, measure performance, and generate `task_result.yaml` with standardized metrics. *[6. Cheatsheet (truncated)]*MI300X Architecture Guide: CDNA3 compute topology (8 XCDs, 304 CUs, Wave64), memory hierarchy (64 KB LDS/CU, 4 MB L2/XCD, 256 MB Infinity Cache, 192 GB HBM3 at 5.3 TB/s), MFMA instructions … Triton Best Practices: Autotuning with `@triton.autotune`, load/store masking, `tl.dot` usage, reduction strategies, AMD ROCm backend specifics … _[7. Workspace directory]*Your working directory is: `/workspace/triton2triton/vllm/triton_fused_moe/`This workspace contains all source files, build system, test/validation scripts, and profiling tools. *[8. Iteration directive (appended by the agent launcher)] For this optimization, you must iterate up to 3 versions.**_

Figure 6: Complete prompt assembled for the `fused_moe_kernel` Triton-to-Triton task on MI300X. The eight sections are: (1) task-type role, (2) source files and target functions, (3) GPU architecture pre-check, (4) task-specific optimization instructions, (5) completion directive, (6) hardware and language cheatsheets, (7) workspace path, and (8) an iteration directive appended by the agent launcher when `max_iterations` is set (default 3); this is a soft, natural-language instruction rather than a hard runtime cap on tool calls. Each task type receives a tailored role string; for example, HIP-to-HIP tasks begin with “You are a Kernel Optimization Specialist with expertise in HIP programming.”

## Appendix E Agent Configurations

Table 6 summarizes the configuration for each evaluated agent. All agents receive identical prompts and operate in identical sandboxed workspaces.

Table 6: Agent configurations used in experiments.

| Agent        | Interface          | Models                                    | Timeout (s) | Max Iterations |
| ------------ | ------------------ | ----------------------------------------- | ----------- | -------------- |
| Cursor Agent | CLI (cursor-agent) | Composer 2, Opus 4.6 High, Opus 4.7 High, | 3600        | 3              |
|              |                    | GPT-5.4 High, GPT-5.3-Codex High          |             |                |
| Claude Code  | CLI (claude)       | Opus 4.6, Sonnet 4.6                      | 3600        | 3              |
| Codex Agent  | CLI (codex)        | GPT-5.3-Codex                             | 3600        | 3              |

All three agents operate with full shell access within the workspace and receive a prompt-level directive (`max_iterations=3`) asking them to produce up to three successive kernel versions; this is a soft instruction, not a hard tool-call limit. For each agent, we run experiments with multiple models to disentangle model capability from agent scaffold quality. Each (agent, model, task type) configuration is run three times; per-task metrics are averaged across runs before computing aggregate statistics.

##### Model versions and evaluation dates.

Commercial LLM providers update the weights behind stable model identifiers without versioning, so identifier strings alone are insufficient to pin down the model that produced a given result. To allow temporal model drift to be accounted for, we report both the exact identifier string passed to each agent platform and the calendar window in which each configuration was executed (Table 7). All experiments were conducted between April 16 and April 24, 2026 on AMD Instinct MI300X. Where an identifier carries a Cursor-internal compute tier (e.g., `-high`), this is the platform-facing name and is reproducible only inside the Cursor Agent scaffold; `composer-2` is likewise a Cursor-internal model. Unless otherwise noted, all other sampling parameters (temperature, top-$p$, retry policy) were left at each platform’s defaults.

Table 7: Model identifiers and evaluation windows for each agent configuration. Identifiers are the exact strings passed to the agent platform. Cursor-internal tier suffixes (`-high`) and Cursor-exclusive models (`composer-2`) are reproducible only inside the Cursor Agent scaffold.

| Agent        | Model identifier       | Evaluation window (2026) |
| ------------ | ---------------------- | ------------------------ |
| Cursor Agent | `claude-4.6-opus-high` | Apr 19–20                |
| Cursor Agent | `claude-opus-4-7-high` | Apr 21–22                |
| Cursor Agent | `gpt-5.4-high`         | Apr 22–24                |
| Cursor Agent | `gpt-5.3-codex-high`   | Apr 17–20                |
| Cursor Agent | `composer-2`           | Apr 15–16                |
| Claude Code  | `claude-opus-4-6`      | Apr 16–17                |
| Claude Code  | `claude-sonnet-4-6`    | Apr 16–17                |
| Codex Agent  | `gpt-5.3-codex`        | Apr 20–24                |

##### Unseen configuration generation.

The unseen configurations used in §4.2 were produced in a separate, one-shot pipeline using Cursor Agent with `claude-4.6-opus-high`; this configuration is distinct from the agents evaluated in the main results and is not part of any reported speedup measurement. The generated configuration definitions are not redistributed, to prevent contamination of future evaluations, while the generation script is released as part of the benchmark repository so that researchers can reproduce the protocol, inspect its biases, and extend it to new task categories.

## Appendix F Extensibility Guide

AgentKernelArena is designed for easy extension along three axes.

##### Adding a new agent.

A new agent requires two files under `agents/<name>/`:

- •

`launch_agent.py`: a Python module that registers a launcher function via the `@register_agent` decorator. The launcher receives three arguments (the global config, the task config path, and the workspace path) and is responsible for invoking the agent (via subprocess, API call, etc.) within the workspace.

- •

`agent_config.yaml`: agent-specific settings such as model name, timeout, and any agent-specific parameters.

The agent is then selectable via the global `config.yaml` by setting `agent.template` to the registered name. No changes to the evaluation pipeline are required: the centralized evaluator handles all scoring independently.

##### Adding a new task.

A new task is a directory under `tasks/<category>/<name>/` containing:

- •

`config.yaml`: specifies source files, target kernel functions, compile/correctness/performance commands, task type, and optional prompt overrides.

- •

Source files: the kernel(s) to optimize and any reference implementations.

- •

Evaluation scripts: task-specific compilation, correctness checking, and performance measurement scripts.

The framework automatically discovers tasks via filesystem glob and includes them in runs based on the `tasks` list in the global config.

##### Adding a new GPU architecture.

Hardware support is configured in `src/prompts/cheatsheet/default_cheatsheet.yaml`, which maps GPU model names to architecture tokens (e.g., MI300X $\to$ `gfx942`) and cheatsheet files. Supporting a new GPU requires: (i) adding an architecture entry to this YAML, (ii) writing an architecture guide markdown file, and (iii) optionally adding language-specific best practices. The `target_gpu_model` field in the global config selects the active architecture. The framework already includes entries for both MI300X and MI355X.

## Appendix G Speedup Distribution Details

Table 8 reports the cross-task speedup distribution (std, P25, P75, P90) for each configuration, complementing the mean and geometric mean in the main tables. Note that this cross-task std captures variance _across tasks_ within a single configuration (some kernels offer more optimization headroom than others), which is distinct from the run-to-run $\sigma_{r}$ reported in the main tables. The high Triton-to-Triton std values (6–9$\times$ despite mean speedups near 2$\times$) reflect a small number of tasks with exceptionally high speedup headroom that inflate the cross-task variance.

Table 8: Cross-task speedup distribution per configuration (computed over per-task run-averaged speedups).

| Category          | Agent        | Model              | Task Std     | P25          | P75          | P90           |
| ----------------- | ------------ | ------------------ | ------------ | ------------ | ------------ | ------------- |
| HIP-to-HIP        | Claude Code  | Opus 4.6           | 8.70$\times$ | 1.18$\times$ | 7.01$\times$ | 19.96$\times$ |
| HIP-to-HIP        | Claude Code  | Sonnet 4.6         | 6.60$\times$ | 1.04$\times$ | 6.03$\times$ | 17.55$\times$ |
| HIP-to-HIP        | Cursor Agent | Opus 4.7 High      | 7.83$\times$ | 1.22$\times$ | 5.73$\times$ | 19.11$\times$ |
| HIP-to-HIP        | Cursor Agent | Opus 4.6 High      | 6.89$\times$ | 1.07$\times$ | 3.12$\times$ | 15.35$\times$ |
| HIP-to-HIP        | Cursor Agent | GPT-5.4 High       | 6.51$\times$ | 1.04$\times$ | 6.54$\times$ | 15.14$\times$ |
| HIP-to-HIP        | Cursor Agent | GPT-5.3-Codex High | 4.55$\times$ | 1.08$\times$ | 2.66$\times$ | 12.94$\times$ |
| HIP-to-HIP        | Cursor Agent | Composer 2         | 0.94$\times$ | 1.02$\times$ | 1.53$\times$ | 2.17$\times$  |
| HIP-to-HIP        | Codex Agent  | GPT-5.3-Codex      | 4.08$\times$ | 1.09$\times$ | 3.86$\times$ | 10.88$\times$ |
| Triton-to- Triton | Claude Code  | Opus 4.6           | 8.26$\times$ | 1.01$\times$ | 1.34$\times$ | 1.88$\times$  |
| Triton-to- Triton | Claude Code  | Sonnet 4.6         | 7.95$\times$ | 1.00$\times$ | 1.36$\times$ | 1.89$\times$  |
| Triton-to- Triton | Cursor Agent | Opus 4.7 High      | 9.29$\times$ | 1.01$\times$ | 1.45$\times$ | 1.95$\times$  |
| Triton-to- Triton | Cursor Agent | Opus 4.6 High      | 6.58$\times$ | 1.00$\times$ | 1.23$\times$ | 1.41$\times$  |
| Triton-to- Triton | Cursor Agent | GPT-5.4 High       | 7.81$\times$ | 0.98$\times$ | 1.04$\times$ | 1.22$\times$  |
| Triton-to- Triton | Cursor Agent | GPT-5.3-Codex High | 7.64$\times$ | 0.96$\times$ | 1.03$\times$ | 1.18$\times$  |
| Triton-to- Triton | Cursor Agent | Composer 2         | 6.86$\times$ | 0.87$\times$ | 1.05$\times$ | 1.47$\times$  |
| Triton-to- Triton | Codex Agent  | GPT-5.3-Codex      | 7.52$\times$ | 0.98$\times$ | 1.03$\times$ | 1.12$\times$  |
| PyTorch- to-HIP   | Claude Code  | Opus 4.6           | 6.99$\times$ | 2.99$\times$ | 7.17$\times$ | 14.77$\times$ |
| PyTorch- to-HIP   | Claude Code  | Sonnet 4.6         | 5.31$\times$ | 2.44$\times$ | 6.47$\times$ | 10.55$\times$ |
| PyTorch- to-HIP   | Cursor Agent | Opus 4.7 High      | 5.97$\times$ | 2.90$\times$ | 8.89$\times$ | 15.53$\times$ |
| PyTorch- to-HIP   | Cursor Agent | Opus 4.6 High      | 6.91$\times$ | 2.38$\times$ | 8.55$\times$ | 15.73$\times$ |
| PyTorch- to-HIP   | Cursor Agent | GPT-5.4 High       | 3.81$\times$ | 1.00$\times$ | 6.91$\times$ | 9.00$\times$  |
| PyTorch- to-HIP   | Cursor Agent | GPT-5.3-Codex High | 3.11$\times$ | 1.39$\times$ | 4.18$\times$ | 8.72$\times$  |
| PyTorch- to-HIP   | Cursor Agent | Composer 2         | 3.90$\times$ | 1.80$\times$ | 4.34$\times$ | 6.73$\times$  |
| PyTorch- to-HIP   | Codex Agent  | GPT-5.3-Codex      | 4.26$\times$ | 2.22$\times$ | 7.57$\times$ | 11.93$\times$ |

## Appendix H Agent Behavior Analysis

We analyze orchestration logs from representative runs across all task categories to quantify agent behavior.

##### Iteration and completion.

On HIP-to-HIP (24 tasks) and PyTorch-to-HIP (24 tasks), all agents complete every task within the timeout. On Triton-to-Triton (148 tasks), all evaluated agents consistently complete the full task set.

##### Compilation and correctness failures.

Failure patterns differ markedly across task types. PyTorch-to-HIP shows the highest compilation churn: Claude Code encounters compilation failures on approximately 35 occasions across 24 tasks (multiple retries per task), while Composer 2 surfaces zero compile-failure strings, suggesting it validates code more carefully before attempting compilation. Triton tasks exhibit few compilation failures but correctness failures tied to autotuning: misconfigured `@triton.autotune` parameters (e.g., missing `reset_to_zero` for atomic kernels) cause silent numerical errors that agents must diagnose and revert. On HIP-to-HIP, 1–2 tasks per run pass the agent’s internal checks but fail centralized correctness, indicating occasional tolerance violations.

##### Optimization strategies by task type.

HIP-to-HIP agents focus on memory access optimization (coalescing, vectorization), compute fusion, and AMD CDNA3-specific features (`__launch_bounds__`, shared memory management). Triton-to-Triton agents primarily manipulate autotuning configurations: `BLOCK_SIZE`, `num_warps`, `num_stages`, and AMD-specific `waves_per_eu` and `matrix_instr_nonkdim`. PyTorch-to-HIP agents must solve the additional challenge of mapping PyTorch module semantics to HIP kernel launches, including thread-block decomposition, memory allocation (`hipMalloc`), and Python bindings via `torch.utils.cpp_extension`.

## Appendix I Failure Case Analysis

We categorize the failure modes observed across all evaluation runs and identify which agent/model configurations are most susceptible to each type.

##### PyTorch-to-HIP compilation failures.

Compilation failures occur almost exclusively in PyTorch-to-HIP tasks, where the agent must generate a complete HIP kernel with Python bindings from scratch. The dominant failure mode is a missing or malformed `PYBIND11_MODULE` entry point, causing the compiled shared library to lack the required `PyInit_*` symbol:

`ImportError: dynamic module does not define module export function (PyInit_hip_11178_TanH)`

This failure is strongly model-dependent. Cursor Agent with GPT-5.4 High has the lowest PyTorch-to-HIP compilation rate (${\sim}$70%, failing on 7 of 24 tasks per run, including `SiLU`, `TanH`, `Sigmoid`, `Gather`, `Transpose`, `MultiHeadAttention`, and `layer_normalization`). By contrast, Claude Code (Opus 4.6, Sonnet 4.6), Cursor Agent with Opus 4.6/4.7 High, Cursor Agent with Composer 2, and Codex Agent all achieve 95–100% compilation rates on the same tasks. This suggests that the ability to correctly wire `torch.utils.cpp_extension.load()` bindings varies substantially across underlying LLMs.

##### HIP-to-HIP correctness failures.

HIP-to-HIP tasks have near-perfect correctness across all configurations: all agents achieve $\geq$91.7% correctness (typically 23–24 out of 24 tasks). The rare failures (1–2 per run at most) involve tolerance violations where the optimized kernel produces numerically acceptable but not bitwise-identical results. These occur sporadically across models without a clear pattern, confirming that HIP kernel optimization, where the agent modifies existing working code, is a more forgiving task than generating code from scratch.

##### Triton-to-Triton correctness failures.

Triton correctness is high overall (96–100%) but shows a model-specific pattern. Cursor Agent with Composer 2 has the most Triton correctness failures (3–5 per run out of 148 tasks, ${\sim}$97%), while Cursor Agent with Opus 4.6/4.7 High and Claude Code with Opus 4.6 achieve perfect 100% correctness across all three runs. Failures fall into two categories.

The first involves type mismatches in conditional branches, where the agent introduces inconsistent tensor types across control flow paths:

`CompilationError: Mismatched type for a between then block (<[’64’], int1>) and else block (<[’64’], int8>)`

Although the kernel compiles for standard input configurations, it fails at Triton’s JIT compilation stage for specific parameter combinations (e.g., boolean dtypes with zero-padding), causing the centralized evaluator to record a correctness failure.

The second category involves numerical precision issues with specialized data types. On the `moe_gemm` task, the agent’s optimization passes all standard float16 tests but fails on FP8 test cases, where tighter numerical tolerances expose rounding differences introduced by the optimization.

##### Unseen-configuration generalization failures.

The unseen-input evaluation reveals a distinct and important failure mode: agents that achieve perfect correctness on original test shapes fail on unseen shapes due to hardcoded assumptions. **PyTorch-to-HIP is the most affected category** (54–92% unseen-input retention depending on model).

_PyTorch-to-HIP: the most affected category._ Because agents generate HIP kernels from scratch, they frequently hardcode buffer sizes, thread-block dimensions, and loop bounds derived from the original test shapes. Two representative examples:

**torch2hip / Feedforward (Cursor / Opus 4.7 High, original speedup: 9.6$\times$, unseen: FAIL): `[Error] Feedforward raises an exception due to total rows (64) exceeds MAX_ROWS (32).`**

**hip2hip / KDLoss (Claude Code / Opus 4.6, original speedup: 28.9$\times$, unseen: FAIL): `[Error] KDLoss raises an exception due to Channel dim C=37 exceeds MAX_C=32.`**

In both cases, the agent hardcoded a constant (`MAX_ROWS=32`, `MAX_C=32`) in shared memory allocations based on the original test shapes. Unseen shapes with larger dimensions exceeded these constants, causing runtime failures despite 100% correctness on original shapes.

Cursor Agent / GPT-5.4 High is the most affected configuration, with 8–11 of 24 tasks regressing on unseen shapes (54–67% retention). Cursor Agent / Opus 4.6 High performs best (92% retention), followed by Codex Agent / GPT-5.3-Codex (88–92%). This ordering largely mirrors the original-run compilation rates, suggesting that models prone to binding errors are also more likely to hardcode shape-specific constants.

_Triton-to-Triton unseen-input failures._ Triton tasks show fewer regressions (90–100% retention) but with distinct mechanisms:

**triton2triton / count_expert_tokens (Cursor / Composer 2): `Shape element 0 must be a power of 2`**

The agent used `tl.histogram` with a `NUM_BINS` parameter that happened to be a power of 2 for all original shapes, but an unseen configuration introduced a non-power-of-2 expert count, violating Triton’s constraint. On the `fla_fused_recurrent` task, Claude Code / Opus 4.6’s optimization passes original shapes but produces `max diff = 4.70` on an unseen shape, indicating that the tiling strategy accumulates numerical error at different sequence lengths.

_HIP-to-HIP unseen-input failures._ HIP-to-HIP tasks have the highest unseen-input retention (91–100%), since agents modify existing working code rather than generating from scratch, limiting opportunities to introduce shape-specific assumptions.

##### Implications for benchmark design.

These failure modes validate three design choices: (1) centralized evaluation catches failures the agent’s own checks may miss, since agents typically test only a subset of input configurations; (2) multi-shape, multi-dtype test cases expose correctness issues that single-configuration testing would not detect; and (3) unseen-configuration generalization testing reveals hardcoded assumptions that inflate reported speedups.

## Appendix J Token Usage Breakdown

Table 9: Average LLM output tokens per task (thousands), averaged over 3 runs. Per-task counts are obtained by dividing per-run totals by the number of tasks in each category (24 for HIP-to-HIP and PyTorch-to-HIP, 148 for Triton-to-Triton).

| Agent        | Model              | HIP-to-HIP | Triton-to-Triton | PyTorch-to-HIP |
| ------------ | ------------------ | ---------- | ---------------- | -------------- |
| Claude Code  | Opus 4.6           | 59.0       | 48.8             | 38.9           |
| Claude Code  | Sonnet 4.6         | 86.4       | 58.9             | 40.5           |
| Cursor Agent | Opus 4.7 High      | 25.0       | 17.7             | 20.8           |
| Cursor Agent | Opus 4.6 High      | 19.7       | 18.9             | 13.7           |
| Cursor Agent | GPT-5.4 High       | 10.3       | 16.8             | 8.8            |
| Cursor Agent | GPT-5.3-Codex High | 15.4       | 12.4             | 12.9           |
| Cursor Agent | Composer 2         | 12.9       | 8.3              | 10.8           |
| Codex Agent  | GPT-5.3-Codex      | 16.8       | 13.7             | 12.7           |

## Appendix K Example Agent Interaction

Below is an abridged transcript of a Claude Code session optimizing a Triton fused MoE kernel (`triton_fused_moe`), illustrating the iterative compile–test–profile loop.

```
[Turn 1] Agent reads source/triton_fused_moe.py
         Agent identifies fused_moe_kernel as target
         Agent runs: python3 scripts/task_runner.py compile
         > Compilation successful

[Turn 2] Agent runs: python3 scripts/task_runner.py correctness
         > All 5 test cases passed
         Agent runs: python3 scripts/task_runner.py performance
         > Test case 1: 0.342 ms, Test case 2: 1.205 ms, ...

[Turn 3] Agent modifies BLOCK_SIZE_M=128, BLOCK_SIZE_K=64
         Agent adds tl.dot accumulator optimization
         Agent runs: python3 scripts/task_runner.py compile
         > Compilation successful

[Turn 4] Agent runs: python3 scripts/task_runner.py correctness
         > Test case 3 FAILED (atol exceeded)
         Agent reverts BLOCK_SIZE_K change, adjusts masking

[Turn 5] Agent runs correctness again
         > All 5 test cases passed
         Agent runs performance
         > Test case 1: 0.298 ms (-12.9%), Test case 2: 0.987 ms (-18.1%), ...

[Turn 6] Agent tries shared memory prefetching
         Compilation fails: "shared memory exceeds LDS limit"
         Agent reduces tile size, recompiles successfully
         Correctness: passed, Performance: further 5% improvement

[Framework] Agent session ends (timeout or completion)
            Centralized evaluator re-runs compile/correctness/performance
            Final speedup: 1.23x average across 5 test shapes
            Score: 20 + 100 + 123 = 243
```

## Appendix L Limitations

The current study targets a single GPU architecture (AMD MI300X) and evaluates three commercial agents over three runs per configuration, limited by API cost. Model availability varies across platforms, so most model comparisons use Cursor Agent. Open-weight models were explored with single-iteration calls but consistently failed at compilation due to the large multi-file contexts involved; designing iterative feedback loops for them was outside the scope of this benchmark. Specialized kernel optimization systems (e.g., GEAK, AutoTriton) were also excluded, as their task-specific architectures differ from general-purpose coding agents and a fair comparison would not be possible in this study, though the framework readily supports their integration. The task set is drawn primarily from vLLM and GPU Mode, and we are actively expanding it with kernels from repositories such as AITER.
