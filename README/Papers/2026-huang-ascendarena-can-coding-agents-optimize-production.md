# AscendArena: Can Coding Agents Optimize Production-Grade NPU Kernels?

> **Paper metadata**
>
> - **Authors:** Zixiao Huang, Jiehao Wu, Chuyun Shen, Wenhao Li, Huiting Shen, Junjie Sheng, Congliang Chen, Tian Ding, Ruoyu Sun, Xiangfeng Wang
> - **Published:** 2026-10-15
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.25206v1`
> - **Source URL:** https://arxiv.org/abs/2612.25206v1
> - **Edition:** arxiv:2612.25206v1
> - **Ingest source:** `README/Papers/pdfs/2026-huang-ascendarena-can-coding-agents-optimize-production.pdf`
> - **PDF SHA-256:** `291bbd3eddcf26bd48834787a5082922a42c01752b659dcb667c2764c48eb9a8`
> - **HTML SHA-256:** `17996c1e0069bb7d48083ea5cd7cdc25c7faf277285de4219da0943757b6424a`
> - **Evidence Digest:** `cf9a510659567c2c8055898bdff9876fa980bb52ab1b3347a4422a1408b3cff0`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [SOL-ExecBench: Speed-of-Light Benchmarking for Real-World GPU Kernels Against Hardware Limits](./2026-lin-sol-execbench-speed-light-benchmarking-real.md) — cited in references (arXiv:2603.19173)
- **Papers:** [FastKernels: Benchmarking GPU Kernel Generation in Production](./2026-oliaro-fastkernels-benchmarking-gpu-kernel-generation-production.md) — cited in references (arXiv:2605.23215)
- **Papers:** [The Correctness Illusion in LLM-Generated GPU Kernels](./2026-sarkar-correctness-illusion-llm-generated-gpu-kernels.md) — cited in references (arXiv:2606.20128)
- **Papers:** [AgentKernelArena: Generalization-Aware Benchmarking of GPU Kernel Optimization Agents](./2026-younesian-agentkernelarena-generalization-aware-benchmarking-gpu-ke.md) — cited in references (arXiv:2605.16819)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Production kernel optimization aims to improve an existing implementation while preserving its interfaces and tested behavior and controlling performance regressions across workloads. Evaluating coding agents in this setting requires a shared starting implementation and a case-aware acceptance rule. We introduce **AscendArena**, a repository-level optimization benchmark of 101 vendor-maintained AscendC operators from the official CANN libraries, spanning eight categories. Agents edit implementation and necessary build files; frozen references, bindings, and cases support staged correctness checks and profiling on Ascend 910B hardware. A patch that passes the correctness checks achieves _robust success_ when aggregate speedup exceeds $1.05$ and every profiled case has speedup at least $0.95$. Across six model–harness configurations, robust successes range from 12 to 50 operators. Their combined coverage is 59, with five operators succeeding under all six configurations. The higher-scoring harness differs between the two shared models. Of 191 aggregate-gain results, 16 breach the per-case regression floor. AscendArena connects repository-level code changes to correctness, aggregate speedup, and per-case performance, providing a common evaluation resource for NPU optimization agents.

Overview of AscendArena.

> _Can a coding agent turn a working NPU operator into a better implementation without sacrificing its tested behavior or shifting excessive cost onto another workload? AscendArena makes this a repository-level evaluation question: every episode begins with maintained source, receives real-device feedback, and is judged by both aggregate improvement and case-level regressions._

## 1 Introduction

Accelerator kernels are device-side programs that implement tensor operations such as matrix multiplication, normalization, reduction, and activation on GPUs and NPUs. These operations recur throughout vision, recommendation, and language models, making their execution efficiency central to accelerator performance. Kernels on the critical path are invoked repeatedly during model execution, so improving a bottleneck can yield gains in throughput and latency; FlashInfer demonstrates this opportunity in LLM serving (Ye et al., 2025).

Developing fast and correct kernels remains challenging. Many production operators already have tested implementations maintained by the platform vendor. In AscendC, optimizing them requires coordinating host-side tiling, core allocation, explicit data movement, and device computation while preserving established interfaces and tested behavior (Wu et al., 2026). A change that benefits one tensor shape or data type can affect other execution paths differently, making performance across workloads a central concern.

These challenges have motivated efforts to automate kernel development through program search, language models, and hardware-guided agents (Zheng et al., 2020; Jaber and Jaber, 2026; Wen et al., 2026; Wu et al., 2026). These approaches search over CUDA, Triton, and AscendC implementations using compilation, correctness, and performance feedback. Recent coding agents (Yang et al., 2024), including OpenAI Codex and Anthropic Claude Code (OpenAI, 2025; Anthropic, n.d.), extend this workflow beyond isolated code generation: they can inspect repository context, modify multiple source files, invoke validation tools, and iteratively refine candidate implementations. These capabilities make maintained-operator optimization a practical setting for studying the complete edit–validate loop.

Figure 1: AscendArena task construction and evaluation. (a) The benchmark selects 101 operators from the official CANN repositories across eight categories. A construction agent supplies a reference, binding, and three case suites; retained instances pass baseline–reference agreement checks on Ascend hardware. Evaluation assets are frozen and implementation files remain editable. (b) A model–harness configuration iterates over source inspection, editing, and validation on Ascend 910B. (c) The schematic illustrates acceptance by aggregate and case-level speedup after correctness validation. A returned patch qualifies as a robust success when aggregate speedup exceeds $1.05$ and every profiled case has speedup at least $0.95$.

Comparing optimization agents requires specifying the starting implementation, correctness contract, and hardware. KernelBench, TritonBench, and MultiKernelBench establish correctness and performance evaluation for kernel generation (Ouyang et al., 2025; Li et al., 2025a; Wen et al., 2025). Production baselines, hardware targets, and agent workflows further extend this evaluation (Oliaro et al., 2026; Lin et al., 2026; Younesian et al., 2026); CANN Bench studies generation on Ascend (Gao et al., 2026). AgentKernelArena and AscendOptimizer evaluate existing-kernel optimization on GPUs and Ascend NPUs, respectively (Younesian et al., 2026; Wu et al., 2026). Evaluating agents in this setting calls for linking repository-level edits to both aggregate improvement and performance across individual workloads. AscendArena provides maintained AscendC implementations, staged validation, and per-case measurements through a common task interface.

We introduce AscendArena, a repository-level benchmark for optimizing production-grade operators on Ascend NPUs. It covers 101 maintained AscendC operators in eight categories, drawn from the official CANN operator libraries. Each episode starts from a working operator; the agent may edit its implementation and necessary build files and receives correctness and latency feedback from Ascend 910B hardware (Figure 1). The headline metric, _robust success_, requires aggregate speedup above $1.05$ and speedup of at least $0.95$ on every profiled case. This rule combines an overall improvement with an explicit bound on case-level regression.

Across six model–harness configurations, robust successes range from 12 to 50 of 101 operators, with combined coverage of 59. Combining their success sets covers nine additional operators beyond the strongest individual configuration, while 16 of the 191 aggregate-gain results breach the per-case regression floor. These observations highlight complementary optimization outcomes and the importance of evaluating performance across workloads.

**Contributions.**

1. 1.

**A production-operator optimization benchmark.** AscendArena defines 101 tasks across eight categories, starting from vendor-maintained AscendC implementations and allowing coordinated host, device, and build changes in repository context. 2. 2.

**A case-aware measurement protocol.** References, bindings, and cases are frozen before optimization. Staged correctness and real-device profiling support nested outcomes that distinguish aggregate improvement from gains satisfying a per-case regression floor. 3. 3.

**A configuration-level empirical study.** Evaluation of six model–harness configurations reveals complementary operator coverage and workload regressions hidden by aggregate gains, with selected source-linked trajectories explaining how individual optimizations develop.

## 2 Related Work

### 2.1 From Kernel Generation to Maintained-Source Optimization

Kernel development systems differ in their starting implementation and editable scope. Ansor searches tensor-program implementations (Zheng et al., 2020); language-model and reinforcement-learning approaches generate or refine accelerator code with execution feedback (Jaber and Jaber, 2026; Chen et al., 2025; Li et al., 2025b). AscendKernelGen and AscendCraft extend generation to AscendC (Cao et al., 2026; Wen et al., 2026). AscendOptimizer studies refinement of working AscendC implementations (Wu et al., 2026). AscendArena adopts this maintained-source setting and makes the existing operator, its repository context, and the permitted edit surface common task assets. The resulting question concerns the agent’s ability to improve that shared starting implementation.

### 2.2 Benchmark Tasks and Acceptance Contracts

KernelBench, TritonBench, and MultiKernelBench provide task sets for kernel generation (Ouyang et al., 2025; Li et al., 2025a; Wen et al., 2025). FastKernels evaluates generation against production software baselines (Oliaro et al., 2026), SOL-ExecBench grounds performance targets in hardware limits (Lin et al., 2026), and correctness-oracle analysis examines risks in accepting generated kernels (Sarkar, 2026). AgentKernelArena evaluates full agent workflows, including optimization of existing GPU kernels (Younesian et al., 2026). AscendKernelGen’s NPUKernelBench and CANN Bench supply Ascend generation tasks (Cao et al., 2026; Gao et al., 2026).

AscendArena turns maintained-source optimization into a fixed task resource: 101 initial implementations, an edit boundary that admits coupled host, device, and build changes, and frozen assets that fix the tested behavior. Case-level timing then records the workload tradeoffs of each returned patch. This task-and-outcome pairing profiles complete agent configurations on maintained operators and connects accepted gains to the underlying source changes.

### 2.3 Attributing Outcomes to Agent Configurations

Repository-scale software benchmarks evaluate executable changes in project context (Jimenez et al., 2024). Zhang et al. argue that agent comparisons should disclose the harness (Zhang et al., 2026); Harness-Bench measures how outcomes vary across model–harness combinations (Yao et al., 2026). AscendArena evaluates the model and harness together: the harness supplies repository access, editing tools, and validation feedback, while the model selects and implements changes. Shared-model comparisons across Codex and Claude Code reveal how the resulting optimization profiles vary.

## 3 The AscendArena Benchmark

An AscendArena task asks an agent to optimize a vendor-maintained AscendC operator in its repository context. The production-grade setting comprises maintained source, established interfaces, host-side tiling, device computation, and build integration. The evaluated agent combines a model and a harness to inspect the source, edit the implementation, and produce a patch through iterative validation.

All configurations receive the same task assets and use the same compiler setup and Ascend 910B hardware type. Baseline and patched measurements within each episode are pinned to one device. We first define the task pool and validation workflow, then specify how the resulting measurements determine a patch’s outcome.

### 3.1 Tasks and Operator Coverage

**Task and episode.** A _kernel task_ contains the operator’s host-side tiling, one or more device kernels, required build specializations, frozen evaluation assets, and one validation command. One agent run on one task is an _episode_. The edit boundary includes implementation and necessary build files, so the agent can coordinate host and device changes while preserving the evaluation interface.

**Collection and taxonomy.** The 101 operators come from three official repositories of expert AscendC implementations (Footnote 1: `https://gitcode.com/cann/`): ops-nn, ops-math, and ops-transformer. We organize the operators into eight functional workload families and select operators to fill each to a target size. Every operator receives one primary category, with 10–16 operators per category (Table 1). The resulting task pool balances coverage across these eight categories. Appendix Table 6 provides the complete operator list with full category names and their short labels.

Across categories, the pool spans compute pattern, memory access, precision path, computation direction (forward, backward, and state update), shape regime, execution mode (primitive, fused, and multi-tensor), and workload domain (general tensor, vision, transformer, MoE, and training). The categories emphasize different demands, including vector throughput, reduction stability, irregular gather/scatter, Cube–Vector coordination, attention-cache traffic, and MoE routing. Category-level reporting preserves this structure when aggregate success counts differ.

| Operator category                       | Count |
| --------------------------------------- | ----- |
| Elementwise and multi-tensor            | 15    |
| Normalization and aggregation           | 13    |
| Indexing, selection, and layout         | 16    |
| Quantization and mixed precision        | 11    |
| Matrix and spatial operators            | 11    |
| Sequence attention, cache, and position | 13    |
| Mixture-of-experts gating and routing   | 12    |
| Losses and state updates                | 10    |
| Total                                   | 101   |

Table 1: AscendArena operator categories. Each operator has one primary category.

### 3.2 Evaluation Assets and Workflow

**Constructing a common interface.** CANN operators are integrated into a software stack and differ in build procedures, invocation interfaces, and available validation assets. To evaluate them through one workflow, a task-construction agent generates a reference implementation, a binding that compiles and invokes the actual AscendC kernel, and test cases from the original source, API specification, and documentation. The generated assets are frozen before optimization; the maintained implementation remains the editable starting point.

The cases serve three purposes. _Smoke_ cases use a few inexpensive shapes for early integration and functional checks. _Complete_ cases cover supported data types, representative shapes, value ranges, attributes, and boundary conditions. _Profile_ cases supply the workloads whose durations determine the performance outcome. Their shapes are derived from published model specifications, execution-trace benchmarks such as SOL-ExecBench (Lin et al., 2026), and real model executions, then mapped to each operator’s parameter axes.

We compile the unmodified operator through the generated binding and compare it with the reference on every case. Instances that pass on Ascend hardware are screened for invalid or uninformative cases, including trivial reference outputs that could admit a stub implementation. The retained instances provide a working starting implementation and baseline–reference agreement for every case used in evaluation.

**Freezing the contract.** Each episode resets the editable source and starts a clean Docker container. The agent may change `op_host`, `op_kernel`, and necessary build files. References, bindings, and cases are mounted read-only. Before search, the unmodified operator is evaluated through the full pipeline, and its per-case durations, correctness results, and profiling feedback are placed in the container. The agent can inspect the evaluation assets and baseline feedback while the mounts preserve their contents throughout the episode.

**Gating performance measurement.** The validation command runs build, smoke correctness, complete correctness, profile correctness, and profile latency in that order. Compilation and inexpensive tests expose early failures before broader checks. Profile correctness then checks the exact workloads used for timing. A patch must pass all three correctness suites to qualify for a gain level. This staged interface also gives the agent feedback for choosing its next edit.

### 3.3 Evaluation Metrics

**Case-level and aggregate speedup.** For operator $o$ and profile case $i$, let $b_{o,i}$ and $k_{o,i}$ be the baseline and patched durations. Each duration aggregates profiled `task_duration_us` values using the procedure in the appendix. With case speedup $r_{o,i}=b_{o,i}/k_{o,i}$, aggregate speedup is

$$
W_{o}=\frac{\sum_{i}b_{o,i}}{\sum_{i}k_{o,i}}=\left(\sum_{i}w_{o,i}\,r_{o,i}^{-1}\right)^{-1},\quad w_{o,i}=\frac{b_{o,i}}{\sum_{j}b_{o,j}}.
$$

Thus $W_{o}$ is a baseline-duration-weighted harmonic mean of case speedups. Its weights are determined by baseline device-task durations on the fixed profile suite.

**Eligibility and nested outcomes.** A gain requires valid positive baseline and final durations on the same case set, staged correctness checks, and an implementation change. The source-change requirement associates a gain with an implemented patch. Eligible results are classified using a fixed speedup-space tolerance $\epsilon=0.05$. A _local gain_ requires $\max_{i}r_{o,i}>1+\epsilon$, and an _overall gain_ requires $W_{o}>1+\epsilon$. A _robust success_ requires both $W_{o}>1+\epsilon$ and $\min_{i}r_{o,i}\geq 1-\epsilon$. The resulting sets are nested: robust success $\subseteq$ overall gain $\subseteq$ local gain.

The aggregate condition asks whether the suite’s duration sum improves. The case floor asks whether that gain respects the specified regression tolerance throughout the suite. Figure 2 shows why both are needed: the two patches clear the aggregate threshold, but one has a case speedup of $0.57$ and therefore fails robust success.

(a) `heaviside`

(b) `embedding_bag`

Figure 2: Per-case speedup $r_{o,i}$ for two Claude Code–GLM-5.2 episodes that both satisfy $W_{o}>1{+}\epsilon$. Bars are profile cases sorted by speedup; dashed blue marks $W_{o}$ and dashed red the floor $1{-}\epsilon$. (a) Every case improves, $W_{o}{=}1.53$: a robust success. (b) $W_{o}{=}1.07$ is carried by the faster cases while one case has speedup $0.57$ (red), below the acceptance floor. Aggregate speedup alone credits both.

**Configuration summaries.** We report the robust-success count and the equal-category macro rate. For $C=8$ categories, let $n_{c}$ be category size and $\ell_{c}$ its robust-success count under a given configuration. Then

$$
\rho_{\mathrm{macro}}=\textstyle{\frac{1}{C}\sum_{c=1}^{C}\frac{\ell_{c}}{n_{c}}}. \tag{1}
$$

Each category receives equal weight, preserving its contribution despite different sizes. We also report $\bar{W}$, the geometric mean of aggregate speedups within the configuration’s robust-success set; its formula appears in the appendix. The pair of success count and $\bar{W}$ describes the coverage and magnitude of each configuration’s successful optimizations.

## 4 Benchmarking Experiments

### 4.1 Evaluation Setup

**Tasks and measurement.** The study comprises 101 operators and six configurations, with one episode per operator–configuration pair. Experiments use eight Ascend 910B NPUs; baseline and patched measurements within an episode use one device. Inputs have fixed random seeds. Each reported case duration averages 20 timed repetitions after five warmups. Section 3.3 defines aggregation and acceptance. All 101 tasks remain in each configuration’s denominator; a cell without a usable retained duration pair contributes no qualified gain.

**Configurations and search.** We evaluate Codex with DeepSeek, GPT-5.5, and GLM-5.2, and Claude Code with DeepSeek, Sonnet-5, and GLM-5.2. DeepSeek and GLM-5.2 permit shared-model comparisons across harnesses. The agent inspects the supplied source and baseline, edits permitted files, and uses validation feedback to choose subsequent changes. Its instructions target a $5\%$ duration reduction and require further directions after an unsuccessful first attempt. Returned patches are scored by the robust-success contract in Section 3.3. The appendix records the instructions and runtime settings.

Search budgets vary across episodes; token, time, and validation records describe their actual consumption. Harness versions and API routes are listed in Table 3. We report the resulting success sets first, then examine category coverage, successful-search consumption, and individual trajectories.

### 4.2 Optimization Outcomes

| Harness     | Model    | Robust | Overall | Local | Macro (%) | $\bar{W}$ |
| ----------- | -------- | ------ | ------- | ----- | --------- | --------- |
| Codex       | DeepSeek | 50     | 56      | 79    | 49.87     | 1.52      |
| Codex       | GPT-5.5  | 12     | 12      | 23    | 12.37     | 1.29      |
| Codex       | GLM-5.2  | 21     | 23      | 51    | 21.28     | 1.13      |
| Claude Code | DeepSeek | 38     | 44      | 73    | 38.12     | 1.44      |
| Claude Code | Sonnet-5 | 27     | 27      | 51    | 26.40     | 1.29      |
| Claude Code | GLM-5.2  | 27     | 29      | 51    | 27.10     | 1.19      |

Table 2: Outcomes on the fixed pool of 101 tasks. Robust, overall, and local are nested gain counts after the source-change filter. Macro averages category robust-success rates equally; $\bar{W}$ is the geometric mean of aggregate speedups among robust successes. DeepSeek denotes the deepseek-flash model identifier.

**Configuration-level outcomes.** Codex with DeepSeek records 50 robust successes out of 101 tasks, followed by Claude Code with DeepSeek at 38. Claude Code with Sonnet-5 records 27, matching its GLM-5.2 configuration; Codex with GLM-5.2 and GPT-5.5 records 21 and 12. For the shared models, Codex exceeds Claude Code by 12 tasks with DeepSeek, while Claude Code exceeds Codex by six with GLM-5.2. The higher-scoring harness therefore changes with the shared model in these comparisons.

**The regression floor changes the accepted set.** Across configurations, 16 of the 191 overall-gain cells fall outside robust success: six under each DeepSeek configuration and two under each GLM-5.2 configuration. These cells improve the aggregate while breaching the case floor on at least one profiled workload. The nested counts therefore reveal a distinction that an aggregate-only score would hide, as illustrated by Figure 2.

**Gain magnitude is conditional on success.** Across configurations, $\bar{W}$ ranges from $1.13$ to $1.52$. Codex with DeepSeek has both the largest robust-success count and the highest conditional geometric mean ($1.52$), followed in magnitude by Claude Code with DeepSeek ($1.44$). Each geometric mean summarizes its configuration’s robust-success set.

### 4.3 Category Coverage and Complementarity

The radar profiles in Figure 3 show how robust-success rates vary across categories. Each axis uses the category’s own task count as its denominator. Codex with DeepSeek records 12 of 16 indexing successes, eight of 11 quantization successes, and seven of ten training successes. The DeepSeek configurations tie in reduction and dense tasks. Attention and MoE coverage is lower: the largest attention count is two of 13, under Claude Code with GLM-5.2, while only one MoE task succeeds under any configuration. The category profiles concentrate the observed gains in indexing, quantization, reduction, and training, with fewer successful patches in attention and MoE.

Figure 3: Category-level robust-success rates for (a) Codex, (b) Claude Code, and (c) all six configurations. Each spoke is a category; all panels use the same 0–80% radial scale. Solid lines denote Codex and dashed lines Claude Code. Colors and marker shapes identify models. Legend percentages are equal-category macro rates. Exact category counts, the operator list, and the full outcome matrix appear in the appendix.

Across all six configurations, 59 operators achieve at least one robust success and 42 achieve none. Only five succeed under all six, while 16 succeed under exactly one. Combining their success sets adds nine tasks beyond the best single configuration’s 50. The union reveals complementary successful patches across the evaluated configurations. Figure 6 and Table 5 give the full operator matrix and exact category counts.

### 4.4 Consumption of Successful Episodes

Consumption helps characterize how a recorded success was obtained. Figure 4 gives empirical distributions within each robust-success set. Token totals sum uncached input, cached input, and output tokens. We count one _recorded optimization attempt_ per retained validation record, including outcomes without timing. This count measures how many candidate states were submitted for validation.

Figure 4: Consumption distributions conditional on robust success. At each horizontal value, the vertical axis gives the percentage of the configuration’s successful episodes with consumption at or below it. Left: tokens including cached inputs, on a logarithmic axis. Right: recorded optimization attempts, one per retained validation record, including untimed outcomes. Legend sizes give the number of episodes; cost records cover every reported robust success. Solid lines denote Codex and dashed lines Claude Code.

Among robust successes, median token consumption is $21.72$ million for Codex with DeepSeek and $23.29$ million for Claude Code with DeepSeek; their median optimization-attempt counts are $9$ and $8.5$, respectively. The GLM-5.2 configurations both have a median of three attempts, with median token consumption of $0.265$ million under Codex and $4.09$ million under Claude Code. Equal median attempt counts can therefore accompany different token consumption, so the two panels describe separate aspects of successful search.

### 4.5 Search Trajectories and Final Patches

The baseline `cross_entropy_loss` kernel computes the row maximum and exponential sum in separate scans, loading each row twice to form its log-sum-exp normalizer. Figure 5 traces how Codex–DeepSeek first removes this repeated scan and then pipelines the remaining chunk transfers with computation.

At attempt 1, the patch computes both statistics while each chunk is resident in local memory. A running maximum sets the reference for the exponential sum; when a chunk increases that maximum, the accumulated sum is rescaled to the new reference before the chunk’s contribution is added. The update uses FP32 statistics and obtains both quantities in one input scan. This removes one full row read and, for FP16/BF16 inputs, its accompanying conversion to FP32. The candidate reaches $W_{o}=1.088$, with case speedups ranging from $1.025$ to $1.444$.

At attempt 3, the final patch reorganizes the FP16/BF16 path into receive, prefetch, and accumulate operations. It receives and converts the current chunk into an FP32 working buffer, issues the next chunk’s transfer, and then reduces the current chunk. The next transfer can thus progress while vector arithmetic uses the current working data, reducing serialization between data movement and computation. The final implementation reaches $W_{o}=1.146$; all ten profile cases are faster than baseline, with speedups ranging from $1.038$ to $1.377$. Both timed candidates pass the smoke, complete, and profile correctness suites. Attempt 2 has no retained timing measurement.

Figure 5: Cross-entropy optimization under Codex–DeepSeek. Attempt 1 merges the row-maximum and exponential-sum input scans; attempt 3 adds copy–compute overlap on the FP16/BF16 path. B denotes the baseline. Circles show $W_{o}$ and triangles the minimum case speedup. Vertical bands span the speedup range over the same ten profile cases, with extrema labelled. The grey cross denotes untimed attempt 2, and dotted segments join timed checkpoints. Horizontal thresholds are $1.05$ for $W_{o}$ and $0.95$ for the case minimum. Right: baseline-to-final excerpts show the merged normalizer and the receive–prefetch–accumulate sequence. Removed statements are red and added statements green; ellipses mark intervening source.

Table 7 adds six Claude Code–Sonnet-5 episodes spanning rapid improvements and longer searches. `apply_rotary_pos_emb` ends at $W_{o}=0.849$ after ten attempts; `rms_norm` ends at $1.004$ after eight, with minimum case speedup $0.890$. The successful `cross_entropy_loss` and `max_pool3d_with_argmax_v2` episodes use one and fifteen attempts, respectively. Listings and give their final source changes.

## 5 Discussion

### 5.1 Complementary Optimization Profiles

The reversed shared-model ordering makes model–harness identity informative at the operator level. In the full matrix, jointly solved tasks offer alternative patches, while single-configuration successes identify complementary candidates. These outcomes motivate testing task-dependent configuration selection with a predefined routing rule and accounting for the cost of every attempted configuration.

Category profiles provide a second view of this complementarity. Indexing, quantization, reduction, and training contain many of the successful patches, while attention and MoE remain challenging for the evaluated configurations. Source-level analysis can connect these profiles to workload structure, host-side tiling, data movement, and available implementation headroom.

### 5.2 Workload-Aware Acceptance

The case floor excludes 16 of the 191 aggregate-gain cells. A patch’s acceptance therefore depends on both its total duration reduction and its behavior across individual workloads. This distinction connects the benchmark objective to the multi-path structure of maintained operators: changes to tiling, kernel selection, or memory movement can affect different shapes in different ways.

The staged test suites and frozen evaluation assets give these changes a common behavioral contract. Further benchmark development can extend that contract with independent reference implementations, defect-detection tests, and additional shapes and attributes. Tuned comparison implementations and application-level timing would connect operator coverage to implementation headroom and model execution.

### 5.3 Search and Measurement Records

The selected traces illustrate the value of pairing each validation outcome with its candidate source. Timed attempts locate changes in aggregate and case-level performance, while untimed states preserve compilation or correctness feedback along the search path. Together with their source snapshots, these records support inspection of search decisions, reversions, and final patches.

Repeated episodes under common resource budgets would characterize the stability of these optimization profiles. Independent clean-build measurements, bound to source, case, and device identifiers, would extend the measurement record; collecting token and wall-clock consumption for every episode would support a complete resource comparison.

## 6 Conclusion

AscendArena defines a repository-level optimization benchmark for 101 vendor-maintained AscendC operators. Common starting implementations, frozen evaluation assets, staged correctness checks, and a per-case regression floor connect returned patches to measurable outcomes. Across six model–harness configurations, robust successes range from 12 to 50 operators, with combined coverage of 59. The results reveal complementary operator coverage and show that aggregate gains can conceal regressions on individual workloads. Source-linked trajectories illustrate how individual optimizations develop through concrete implementation changes. The benchmark provides a common task and measurement interface for studying coding agents on maintained NPU implementations.

## References

- Anthropic (n.d.) Anthropic. Claude Code, n.d. URL `https://claude.com/product/claude-code`. Accessed: 2026-07-29.
- Cao et al. (2026) Xinzi Cao, Jianyang Zhai, Pengfei Li, Zhiheng Hu, Cen Yan, Bingxu Mu, Guanghuan Fang, Bin She, Jiayu Li, Yihan Su, et al. AscendKernelGen: A systematic study of LLM-based kernel generation for neural processing units. _arXiv preprint arXiv:2601.07160_, 2026. URL `https://arxiv.org/abs/2601.07160`.
- Chen et al. (2025) Wentao Chen, Jiace Zhu, Qi Fan, Yehan Ma, and An Zou. CUDA-LLM: LLMs can write efficient CUDA kernels. _arXiv preprint arXiv:2506.09092_, 2025. URL `https://arxiv.org/abs/2506.09092`.
- Gao et al. (2026) Xue-Jian Gao, Deng Pan, Yueming Su, Jiasheng Li, Bin Du, Fengming Zhu, Chengdi Ma, Junyi Fan, Qichen Liao, Chengqiu Hu, et al. CANN Bench: Benchmarking agent generated kernels against real NPU and algorithmic limits. _arXiv preprint arXiv:2607.20518_, 2026. URL `https://arxiv.org/abs/2607.20518`.
- Jaber and Jaber (2026) Jaber Jaber and Osama Jaber. AutoKernel: Autonomous GPU kernel optimization via iterative agent-driven search. _arXiv preprint arXiv:2603.21331_, 2026. URL `https://arxiv.org/abs/2603.21331`.
- Jimenez et al. (2024) Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. SWE-bench: Can language models resolve real-world GitHub issues? In _International Conference on Learning Representations_, 2024. URL `https://arxiv.org/abs/2310.06770`.
- Li et al. (2025a) Jianling Li, Shangzhan Li, Zhenye Gao, Qi Shi, Yuxuan Li, Zefan Wang, Jiacheng Huang, Haojie Wang, Jianrong Wang, Xu Han, et al. TritonBench: Benchmarking large language model capabilities for generating Triton operators. In _Findings of the Association for Computational Linguistics: ACL 2025_, pages 23053–23066, 2025a. URL `https://aclanthology.org/2025.findings-acl.1183/`.
- Li et al. (2025b) Shangzhan Li, Zefan Wang, Ye He, Yuxuan Li, Qi Shi, Jianling Li, Yonggang Hu, Wanxiang Che, Xu Han, Zhiyuan Liu, et al. AutoTriton: Automatic Triton programming with reinforcement learning in LLMs. _arXiv preprint arXiv:2507.05687_, 2025b. URL `https://arxiv.org/abs/2507.05687`.
- Lin et al. (2026) Edward Lin, Sahil Modi, Siva Kumar Sastry Hari, Qijing Huang, Zhifan Ye, Nestor Qin, Fengzhe Zhou, Yuan Zhang, Jingquan Wang, Sana Damani, et al. SOL-ExecBench: Speed-of-light benchmarking for real-world GPU kernels against hardware limits. _arXiv preprint arXiv:2603.19173_, 2026. URL `https://arxiv.org/abs/2603.19173`.
- Oliaro et al. (2026) Gabriele Oliaro, Jaeseong Lee, Yichao Fu, Zhaoyuan Su, Owen Lu, Sreeram Vennam, May Jiang, Junli Wang, Hao Zhang, Zhihao Jia, et al. FastKernels: Benchmarking GPU kernel generation in production. _arXiv preprint arXiv:2605.23215_, 2026. URL `https://arxiv.org/abs/2605.23215`.
- OpenAI (2025) OpenAI. Introducing Codex, May 2025. URL `https://openai.com/index/introducing-codex/`. Accessed: 2026-07-29.
- Ouyang et al. (2025) Anne Ouyang, Simon Guo, Simran Arora, Alex L Zhang, William Hu, Christopher Re, and Azalia Mirhoseini. KernelBench: Can LLMs write efficient GPU kernels? In _International Conference on Machine Learning_, pages 47356–47415. PMLR, 2025. URL `https://proceedings.mlr.press/v267/ouyang25a.html`.
- Sarkar (2026) Dipankar Sarkar. The correctness illusion in LLM-generated GPU kernels. _arXiv preprint arXiv:2606.20128_, 2026. URL `https://arxiv.org/abs/2606.20128`.
- Wen et al. (2025) Zhongzhen Wen, Yinghui Zhang, Zhong Li, Zhongxin Liu, Linna Xie, and Tian Zhang. MultiKernelBench: A multi-platform benchmark for kernel generation. _arXiv preprint arXiv:2507.17773_, 2025. URL `https://arxiv.org/abs/2507.17773`.
- Wen et al. (2026) Zhongzhen Wen, Shudi Shao, Zhong Li, Yu Ge, Tongtong Xu, Yuanyi Lin, and Tian Zhang. AscendCraft: Automatic Ascend NPU kernel generation via DSL-guided transcompilation. _arXiv preprint arXiv:2601.22760_, 2026. URL `https://arxiv.org/abs/2601.22760`.
- Wu et al. (2026) Jiehao Wu, Zixiao Huang, Wenhao Li, Chuyun Shen, Junjie Sheng, and Xiangfeng Wang. AscendOptimizer: Episodic agent for Ascend NPU operator optimization. _arXiv preprint arXiv:2603.23566_, 2026. URL `https://arxiv.org/abs/2603.23566`.
- Yang et al. (2024) John Yang, Carlos E Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_, 2024. URL `https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html`.
- Yao et al. (2026) Yilun Yao, Xinyu Tan, Chao-Hsuan Liu, Yaoming Li, Zhengyang Wang, Wenhan Yu, Zhewen Tan, Yuxuan Tian, Guangxiang Zhao, Lin Sun, et al. Harness-Bench: Measuring harness effects across models in realistic agent workflows. _arXiv preprint arXiv:2605.27922_, 2026. URL `https://arxiv.org/abs/2605.27922`.
- Ye et al. (2025) Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, et al. FlashInfer: Efficient and customizable attention engine for LLM inference serving. _Proceedings of Machine Learning and Systems_, 7, 2025. URL `https://proceedings.mlsys.org/paper_files/paper/2025/hash/dbf02b21d77409a2db30e56866a8ab3a-Abstract-Conference.html`.
- Younesian et al. (2026) Sharareh Younesian, Wenwen Ouyang, Sina Rafati, Mehdi Rezagholizadeh, Sharon Zhou, Ji Liu, Yue Liu, Yuchen Yang, Hao Li, Ziqiong Liu, et al. AgentKernelArena: Generalization-aware benchmarking of GPU kernel optimization agents. _arXiv preprint arXiv:2605.16819_, 2026. URL `https://arxiv.org/abs/2605.16819`.
- Zhang et al. (2026) Yunbei Zhang, Janet Wang, Yingqiang Ge, Weijie Xu, Jihun Hamm, and Chandan K Reddy. Stop comparing LLM agents without disclosing the harness. _arXiv preprint arXiv:2605.23950_, 2026. URL `https://arxiv.org/abs/2605.23950`.
- Zheng et al. (2020) Lianmin Zheng, Chengfan Jia, Minmin Sun, Zhao Wu, Cody Hao Yu, Ameer Haj-Ali, Yida Wang, Jun Yang, Danyang Zhuo, Koushik Sen, et al. Ansor: Generating High-Performance tensor programs for deep learning. In _14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20)_, pages 863–879, 2020. URL `https://www.usenix.org/conference/osdi20/presentation/zheng`.

## Appendix

_The supplement specifies runtime conditions, the executable scoring contract, complete outcomes, and source-linked episode evidence. Archived instructions describe the information and constraints supplied to the agents._

## Appendix A Experimental Environment and Agent Configuration

##### Evaluated configurations.

Table 3 lists the six evaluated harness–model pairs. Each operator–configuration pair has one outer episode (`max_steps=1`), within which the agent can iterate over edits and validations. All six configurations use high reasoning effort.

| Harness     | Model identifier  | Harness versions | API route                      |
| ----------- | ----------------- | ---------------- | ------------------------------ |
| Claude Code | `claude-sonnet-5` | 2.1.197          | Claude-compatible              |
| Claude Code | `deepseek-flash`  | 2.1.197          | Claude-compatible              |
| Claude Code | `glm-5.2`         | 2.1.197          | Claude-compatible              |
| Codex       | `deepseek-flash`  | 0.154.0          | custom Responses endpoint      |
| Codex       | `glm-5.2`         | 0.142.5          | MoonBridge to Chat Completions |
| Codex       | `gpt-5.5`         | 0.142.5          | custom Responses endpoint      |

Table 3: Six evaluated harness–model pairs. Harness versions are those archived for each experiment.

The Claude Code routes call their configured Claude-compatible endpoints directly. Codex uses custom Responses endpoints for DeepSeek and GPT-5.5. Its GLM-5.2 route exposes a Chat Completions interface and launches a local MoonBridge (Footnote 2: `https://github.com/ZhiYi-R/moon-bridge`) process to translate requests.

| Component       | Archived or pinned setting                                |
| --------------- | --------------------------------------------------------- |
| NPU target      | `ascend910b4`; paired measurements use one service device |
| Benchmark host  | AArch64; Linux 5.15.0-91-generic                          |
| CANN            | 9.0.0-beta.2                                              |
| `torch_npu`     | 2.8.0                                                     |
| PyTorch         | 2.8.0 repository dependency pin                           |
| Agent container | Ubuntu 24.04 base; mutable image tag                      |
| Profiling       | `torch-profiler`; 5 warmups, 20 timed repeats             |
| Correctness     | staged smoke, complete, and profile suites                |

Table 4: Execution environment from archived run records and repository dependency pins.

##### Hardware and software.

Table 4 lists the execution environment; each value is either recorded in the archived run logs or pinned in the repository’s dependency files. Baseline and patched measurements for an episode use the same service device.

##### Budget and episode controls.

One outer episode is run per operator–configuration pair; the agent may perform repeated edit–validate cycles inside it. No uniform token cap, wall-clock timeout, or maximum number of validation attempts is enforced across episodes; reported token usage records each episode’s actual consumption. The search summaries count one recorded optimization attempt per retained validation record, including evaluations without timing. The figures and episode table use this recorded-attempt definition.

## Appendix B Task Contract, Metrics, and Audit Gates

### Task Contract

Each episode receives a generated `AGENTS.md` whose contract is materially identical across all 606 operator–configuration pairs:

- •

**Editable surface.** Only the target operator’s `op_host/`, `op_kernel/`, and necessary `CMakeLists.txt` files may be changed. Documentation, examples, tests, reference implementation, bindings, and cases are frozen. `init_results/` is read-only and `results/` is writable.

- •

**Tools and access.** The agent may inspect files, edit the allowed source, and invoke `./validate.sh`. Web tools are disabled, and the task contract prohibits external network use and access outside the task root.

- •

**Feedback.** Validation reports compilation, smoke, complete, and profile correctness before case-level timing. The prompt asks the agent to inspect the baseline, rank three likely directions, and use validation feedback to choose subsequent edits.

- •

**Instruction target.** The prompt asks for at least 5% lower total duration without a material per-case regression. A failed or regressing first direction must be followed by another; absent success, at least five distinct viable directions must be attempted. Validation is incomplete until the command exits and `results/result.json` is written. Returned patches receive the outcome defined in Section 3.3.

### Metrics and Aggregation

For case $i$ of operator $o$, the baseline and optimized durations $b_{o,i}$ and $k_{o,i}$ are extracted by recursively traversing its result tree. A mapping with a `task_duration_us` value contributes that value once; its descendants are not summed again. Other mappings and lists contribute the sum of their children. The resulting quantity is a sum of device-task event durations. We define

$$
r_{o,i}=\frac{b_{o,i}}{k_{o,i}},\qquad W_{o}=\frac{\sum_{i}b_{o,i}}{\sum_{i}k_{o,i}}. \tag{2}
$$

$W_{o}$ is the ratio of total baseline to total optimized time, equivalently a baseline-duration–weighted harmonic mean of the case speedups. It summarizes device-task durations on the fixed profile suite. With speedup-space tolerance $\epsilon=0.05$, the nested metrics are

$$
:\quad W_{o}>1+\epsilon\ \land\ \min_{i}r_{o,i}\geq 1-\epsilon, \tag{3}
$$

$$
:\quad W_{o}>1+\epsilon, \tag{4}
$$

$$
:\quad\max_{i}r_{o,i}>1+\epsilon. \tag{5}
$$

An operator with no qualifying local gain is scored as no gain; a missing, empty, or invalid `results/result.json` is likewise no gain.

The paper’s magnitude summary is

$$
\bar{W}=\exp\!\left(\frac{1}{|R|}\sum_{o\in R}\log W_{o}\right), \tag{6}
$$

where $R$ is the reported robust-success set for one configuration. Since unsuccessful operators are excluded and $R$ varies across configurations, this quantity describes conditional gain magnitude. The success count and category rates supply the complementary coverage information.

##### Correctness and source-integrity gates.

Smoke, complete, and profile checks form the behavioral acceptance contract for a final patch. The threshold $W_{o}>1.05$ requires a suite-duration reduction greater than approximately $4.76\%$; the floor $\min_{i}r_{o,i}\geq 0.95$ allows a per-case duration increase of at most approximately $5.26\%$. The statistics script requires a valid baseline, a nonempty final result with the same case set, positive durations, and a source change before an apparent gain can qualify as local gain, overall gain, or robust success.

### Eight-Category Taxonomy

All 101 operators map exactly once to the eight-category taxonomy. Category sizes are Elementwise 15, Reduction 13, Indexing 16, Quantization 11, Dense 11, Attention 13, MoE 12, and Training 10. Table 5 reports robust counts alongside their category denominators.

|                   | Codex    |         |         | Claude Code |          |         |
| ----------------- | -------- | ------- | ------- | ----------- | -------- | ------- |
| Category (size)   | DeepSeek | GPT-5.5 | GLM-5.2 | DeepSeek    | Sonnet-5 | GLM-5.2 |
| Elementwise (15)  | 6        | 1       | 3       | 4           | 3        | 4       |
| Reduction (13)    | 8        | 2       | 2       | 8           | 4        | 4       |
| Indexing (16)     | 12       | 3       | 5       | 8           | 8        | 5       |
| Quantization (11) | 8        | 0       | 3       | 5           | 4        | 4       |
| Dense (11)        | 7        | 2       | 4       | 7           | 4        | 4       |
| Attention (13)    | 1        | 0       | 0       | 1           | 1        | 2       |
| MoE (12)          | 1        | 0       | 0       | 0           | 0        | 0       |
| Training (10)     | 7        | 4       | 4       | 5           | 3        | 4       |
| Macro (%)         | 49.87    | 12.37   | 21.28   | 38.12       | 26.40    | 27.10   |

Table 5: Recorded robust successes by category and configuration. Category sizes are the rate denominators. DeepSeek denotes the deepseek-flash model identifier.

### Operator List

Table 6 lists all 101 operators by primary category. Each category is shown as its full name followed by the short label used in the figures.

| Category                                            | Operator names                                                                                                                                                                                                                                                                                                                                   |
| --------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Elementwise and multi-tensor (Elementwise)          | `angle_v2`, `pows`, `ge_glu_v2`, `ge_glu_grad_v2`, `swi_glu`, `swi_glu_grad`, `heaviside`, `logit`, `logit_grad`, `foreach_add_scalar_list`, `foreach_addcmul_scalar_list`, `foreach_exp`, `foreach_pow_scalar_and_tensor`, `foreach_non_finite_check_and_unscale`, `foreach_copy`                                                               |
| Normalization and aggregation (Reduction)           | `ada_layer_norm`, `ada_layer_norm_grad`, `layer_norm_v4`, `layer_norm_grad_v3`, `rms_norm`, `batch_norm_v3`, `group_norm_silu`, `group_norm_grad`, `gemma_rms_norm`, `add_layer_norm`, `add_rms_norm`, `foreach_norm`, `histogram_v2`                                                                                                            |
| Indexing, selection, and layout (Indexing)          | `transpose_v2`, `circular_pad`, `circular_pad_grad`, `masked_select_v3`, `gather_elements_v2`, `scatter_add_with_sorted`, `inplace_scatter_add`, `repeat_interleave_grad`, `coalesce_sparse`, `top_k_top_p_sample`, `embedding_bag`, `embedding_dense_grad_v2`, `expand_into_jagged_permute`, `pad_v4_grad`, `scatter_list`, `unfold_grad`       |
| Quantization and mixed precision (Quantization)     | `ascend_quant_v2`, `dynamic_quant`, `dynamic_quant_v2`, `fake_quant_affine_cachemask`, `group_quant`, `dequant_bias`, `dequant_swiglu_quant`, `swi_glu_quant`, `add_rms_norm_dynamic_quant`, `group_norm_silu_quant`, `trans_quant_param_v2`                                                                                                     |
| Matrix and spatial operators (Dense)                | `mat_mul_v3`, `deformable_conv2d`, `adaptive_avg_pool3d`, `adaptive_avg_pool3d_grad`, `adaptive_max_pool3d`, `adaptive_max_pool3d_grad`, `avg_pool3_d`, `max_pool3d_with_argmax_v2`, `max_pool3d_grad_with_argmax`, `multi_scale_deformable_attn_function`, `multi_scale_deformable_attention_grad`                                              |
| Sequence attention, cache, and position (Attention) | `attention_update`, `lightning_indexer`, `nsa_compress`, `nsa_compress_grad`, `nsa_compress_with_cache`, `gather_pa_kv_cache`, `recurrent_gated_delta_rule`, `apply_rotary_pos_emb`, `rotary_position_embedding_grad`, `qkv_rms_norm_rope_cache`, `masked_softmax_with_rel_pos_bias`, `dequant_rope_quant_kvcache`, `transform_bias_rescale_qkv` |
| Mixture-of-experts gating and routing (MoE)         | `moe_gating_top_k_softmax_v2`, `moe_compute_expert_tokens`, `moe_init_routing_quant_v2`, `moe_init_routing_v2`, `moe_init_routing_v2_grad`, `moe_init_routing_v3`, `moe_re_routing`, `moe_token_permute`, `moe_token_permute_grad`, `moe_token_permute_with_ep`, `moe_token_permute_with_ep_grad`, `moe_token_unpermute_grad`                    |
| Losses and state updates (Training)                 | `cross_entropy_loss`, `cross_entropy_loss_grad`, `ctc_loss_v3`, `ctc_loss_v3_grad`, `mse_loss_v2`, `mse_loss_grad_v2`, `chamfer_distance_grad`, `apply_adam_w_v2`, `apply_fused_ema_adam`, `thnn_fused_lstm_cell`                                                                                                                                |

Table 6: Complete operator list by primary category. Full category names are followed by the short labels used in the figures. Each of the 101 operators appears exactly once.

## Appendix C Per-Operator Outcomes and Selected Episodes

The complete matrix preserves the operator-level overlap underlying the coverage summary. The selected-episode table then pairs final outcomes with retained search length; its examples link the process discussion to individual optimization results.

Figure 6: Complete operator outcome matrix. Each column is an operator, ordered by the number of configurations with robust success. Group headings give the number of successful configurations and, in parentheses, the number of operators. Distinct shades identify the exclusive outcome levels; no qualified gain includes unavailable timing. The accompanying `plot_data/operator_order.csv` maps every column to its operator and outcome.

| Group  | Operator                       | Attempts | $W_{o}$ | Min.  | Max.  | Outcome |
| ------ | ------------------------------ | -------- | ------- | ----- | ----- | ------- |
| Single | `ada_layer_norm_grad`          | 1        | 1.138   | 1.128 | 1.145 | Robust  |
| Single | `adaptive_avg_pool3d`          | 1        | 1.301   | 0.994 | 1.920 | Robust  |
| Single | `cross_entropy_loss`           | 1        | 1.071   | 0.970 | 1.205 | Robust  |
| Multi  | `max_pool3d_with` `_argmax_v2` | 15       | 1.091   | 1.017 | 1.259 | Robust  |
| Multi  | `apply_rotary_pos_emb`         | 10       | 0.849   | 0.642 | 1.008 | No gain |
| Multi  | `rms_norm`                     | 8        | 1.004   | 0.890 | 1.037 | No gain |

Table 7: Selected Sonnet-5 episodes. Optimization attempts count retained validation records, including untimed outcomes. Metrics and outcome refer to the final result; Min. and Max. are case-level speedup extrema.

## Appendix D Optimization Mechanisms

### Technique taxonomy

Table 8 defines a vocabulary for describing patch mechanisms. A patch can combine several changes; its dominant label identifies the main source-level transformation.

| Label                       | Operational definition                                                      |
| --------------------------- | --------------------------------------------------------------------------- |
| Tiling/inter-core balance   | Change work splits, tail policy, or shape-dependent tiling.                 |
| Setup and dispatch overhead | Reduce setup, workspace, tiling-data, or kernel-type overhead.              |
| Pipeline orchestration      | Change queue depth, double buffering, or copy/compute overlap.              |
| Memory access               | Remove/coalesce transfers, improve locality, or reuse on-chip buffers.      |
| Vector computation          | Replace scalar work or fuse vector operations in the unified buffer.        |
| Cube computation            | Change Cube residency, accumulation, or Cube–Vector coordination.           |
| Algorithmic simplification  | Remove work, cache derived values, specialize shapes, or change algorithms. |

Table 8: Patch-level optimization taxonomy: six hardware techniques plus one separate algorithmic category.

The source-linked Claude Code–Sonnet-5 examples below cover vector computation, memory-pass fusion, and algorithmic/tiling restructuring. They illustrate three concrete classes of implementation change. Table 7 reports the outcomes for `cross_entropy_loss` and `max_pool3d_with_argmax_v2`.

##### Vector computation: `histogram_v2`.

The baseline float path counts bin membership element by element using scalar `GetValue`/`SetValue` operations. The patch introduces `ComputeStaticArrayVec`, which replaces them with vector arithmetic, casts, and `ReduceSum`, and reduces double buffering to free space for scratch tensors. After four reported optimization attempts, the patch achieves $W_{o}=14.260$, with case-level speedups ranging from $0.955$ to $25.489$.

##### Memory-pass fusion: `cross_entropy_loss`.

The original implementation scans a row once for its maximum and again for the exponential sum. The patch replaces `GetRowMax` and `GetExpSum` with `GetRowMaxAndSum`, maintaining a running maximum and rescaling the partial sum when it changes, sharing one streaming read. The fused pass is evaluated on ten profile cases. Table 7 gives its aggregate gain and case extrema, linking the implementation change to its recorded performance outcome.

##### Algorithmic and tiling restructuring: `max_pool3d_with_argmax_v2`.

The final diff advances pooling-window offsets with a mixed-radix counter instead of repeated division/modulo and hoists invariant index-template work out of the inner loop. Host tiling sends large-window, small-batch cases to an output-parallel template. These changes jointly define the final patch; Table 7 reports its measured outcome.

### Source-Level Diff Evidence

The preceding descriptions are grounded in the final source snapshots. The following listings show selected unified-diff hunks between each operator’s read-only `init_results` source and the retained final `results` source; ellipses mark omitted unchanged hunks. The listings document the code transformations in each retained patch.

`histogram_v2`: vectorized float bin counting and scratch-buffer allocation.

⬇

1 `---``init_results``/``histogram_v2``/``op_kernel``/``histogram_v2_scalar``.``h`

2 `+++``results``/``histogram_v2``/``op_kernel``/``histogram_v2_scalar``.``h`

3 `@@``-17,21``+17,31``@@`

4 `#``include``"``kernel_tiling``/``kernel_tiling``.``h``"`

5 `#``include``"``kernel_operator``.``h``"`

6 `+#``include``<``type_traits``>`

7 `...`

8 `namespace``HistogramV2NS``{`

9 `using``namespace``AscendC``;`

10 `constexpr``int32_t``BLOCK_NUM``=``32;`

11 `-``constexpr``int32_t``DOUBLE_BUFFER``=``2;`

12 `#``if``defined``(``__CCE_AICORE__``)``&&``__CCE_AICORE__``<``220`

13 `constexpr``int32_t``STATIC_ARRAY_LENGTH``=``2560;`

14 `#``else`

15 `constexpr``int32_t``STATIC_ARRAY_LENGTH``=``5120;`

16 `#``endif`

17 `constexpr``int32_t``ALIGNED_NUM``=``8;`

18 `+``constexpr``int32_t``VEC_CHUNK``=``2048;`

19 `@@`

20 `class``HistogramV2Scalar``{`

21 `public``:`

22 `+``static``constexpr``int32_t``DOUBLE_BUFFER``=`

23 `+``std``::``is_same``<``COMPUTE_T``,``float``>::``value``?``1``:``2;`

24 `@@`

25 `__aicore__``inline``void``ComputeStaticArray``(`

26 `int32_t``computeLength``,``int32_t``outStaticArray``[])`

27 `{`

28 `auto``xLocal``=``this``->``xQue``.``template``DeQue``<``MTE_T``>();`

29 `auto``dataLocal``=``xLocal``.``template``ReinterpretCast``<``CAST_T``>();`

30 `+``if``constexpr``(``std``::``is_same``<``COMPUTE_T``,``float``>::``value``)``{`

31 `+``if``(``this``->``maxValue``>``this``->``minValue``)``{`

32 `+``ComputeStaticArrayVec``(``dataLocal``,``computeLength``,``outStaticArray``);`

33 `+``this``->``xQue``.``template``FreeTensor``<``MTE_T``>(``xLocal``);`

34 `+``return``;`

35 `+``}`

36 `+``}`

37 `COMPUTE_T``minMaxLength``=``this``->``maxValue``-``this``->``minValue``;`

38 `@@`

39 `+``__aicore__``inline``void``ComputeStaticArrayVec``(`

40 `+``LocalTensor``<``CAST_T``>&``dataLocal``,``int32_t``computeLength``,`

41 `+``int32_t``outStaticArray``[])`

42 `+``{`

43 `+``constexpr``float``BIG_SCALE``=``1``e8f``;`

44 `+``float``minValueF``=``static_cast``<``float``>(``this``->``minValue``);`

45 `+``float``maxValueF``=``static_cast``<``float``>(``this``->``maxValue``);`

46 `+``float``minMaxLengthF``=``maxValueF``-``minValueF``;`

47 `+``float``binsF``=``static_cast``<``float``>(``this``->``bins``);`

48 `+`

49 `+``auto``valueBuf``=``this``->``vecValueBuf``.``template``Get``<``float``>();`

50 `+``auto``idxBuf``=``this``->``vecIdxBuf``.``template``Get``<``float``>();`

51 `+``auto``idxIntBuf``=``this``->``vecIdxIntBuf``.``template``Get``<``int32_t``>();`

52 `+``auto``workBuf``=``this``->``vecWorkBuf``.``template``Get``<``float``>();`

53 `+``auto``tmpBuf``=``this``->``vecTmpBuf``.``template``Get``<``float``>();`

54 `+``auto``reduceOutBuf``=``this``->``vecReduceBuf``.``template``Get``<``float``>();`

55

56 `+``for``(``int32_t``offset``=``0;``offset``<``computeLength``;``offset``+=``VEC_CHUNK``)``{`

57 `+``int32_t``len``=``computeLength``-``offset``;`

58 `+``if``(``len``>``VEC_CHUNK``)``{`

59 `+``len``=``VEC_CHUNK``;`

60 `+``}`

61 `+``if``constexpr``(``std``::``is_same``<``CAST_T``,``float``>::``value``)``{`

62 `+``Adds``(``valueBuf``,``dataLocal``[``offset``],``0.0``f``,``len``);`

63 `+``}``else``{`

64 `+``Cast``(``valueBuf``,``dataLocal``[``offset``],``RoundMode``::``CAST_NONE``,``len``);`

65 `+``}`

66 `+``Adds``(``idxBuf``,``valueBuf``,``-``minValueF``,``len``);`

67 `+``Muls``(``idxBuf``,``idxBuf``,``binsF``,``len``);`

68 `+``Duplicate``(``tmpBuf``,``minMaxLengthF``,``len``);`

69 `+``Div``(``idxBuf``,``idxBuf``,``tmpBuf``,``len``);`

70 `+``Cast``(``idxIntBuf``,``idxBuf``,``RoundMode``::``CAST_FLOOR``,``len``);`

71 `+``Cast``(``idxBuf``,``idxIntBuf``,``RoundMode``::``CAST_NONE``,``len``);`

72 `+``for``(``int32_t``b``=``0;``b``<``this``->``bins``;``b``++)``{`

73 `+``ComputeEqualIndicator``(``workBuf``,``idxBuf``,``tmpBuf``,`

74 `+``static_cast``<``float``>(``b``),``len``);`

75 `+``ReduceSum``(``reduceOutBuf``,``workBuf``,``tmpBuf``,``len``);`

76 `+``outStaticArray``[``b``]``+=`

77 `+``static_cast``<``int32_t``>(``reduceOutBuf``.``GetValue``(0)``+``0.5``f``);`

78 `+``}`

79 `+``}`

80 `+``}`

`cross_entropy_loss`: fusion of row-maximum and exponential-sum passes into an online-softmax scan.

⬇

1 `---``init_results``/``cross_entropy_loss``/``op_kernel``/``cross_entropy_loss``.``h`

2 `+++``results``/``cross_entropy_loss``/``op_kernel``/``cross_entropy_loss``.``h`

3 `@@``-32,9``+32,8``@@`

4 `-``__aicore__``inline``void``GetRowMax``(``const``LocalTensor``<``float``>&``inputBuf``,`

5 `-``uint64_t``offset``);`

6 `-``__aicore__``inline``void``GetExpSum``(``const``LocalTensor``<``float``>&``inputBuf``,`

7 `-``uint64_t``offset``,``float``&``batchSum``,`

8 `-``const``float``&``rowMax``);`

9 `+``__aicore__``inline``void``GetRowMaxAndSum``(``const``LocalTensor``<``float``>&``inputBuf``,`

10 `+``uint64_t``offset``,``float``&``batchSum``,`

11 `+``float``&``rowMax``);`

12 `@@``-76,8``+75,8``@@`

13 `this``->``reduceRes``.``SetValue``(0,``MIN_FLT``);`

14 `-``GetRowMax``(``this``->``castTmpBuf``,``offset``);`

15 `-``rowMax``=``this``->``reduceRes``(0);`

16 `+``batchSum``=``0;`

17 `+``GetRowMaxAndSum``(``this``->``castTmpBuf``,``offset``,``batchSum``,``rowMax``);`

18 `@@`

19 `-``batchSum``=``0;`

20 `-``GetExpSum``(``this``->``castTmpBuf``,``offset``,``batchSum``,``rowMax``);`

21 `this``->``reduceCalc``.``SetValue``(0,``batchSum``);`

22 `@@``-169,19``+166,23``@@`

23 `-``__aicore__``inline``void``CrossEntropyLoss``<``OriT``>::``GetRowMax``(`

24 `-``const``LocalTensor``<``float``>&``inputBuf``,``uint64_t``offset``)`

25 `+``__aicore__``inline``void``CrossEntropyLoss``<``OriT``>::``GetRowMaxAndSum``(`

26 `+``const``LocalTensor``<``float``>&``inputBuf``,``uint64_t``offset``,`

27 `+``float``&``batchSum``,``float``&``rowMax``)`

28 `{`

29 `...`

30 `for``(``size_t``i``=``0;``i``<``this``->``ubLoopNum``;``++``i``)``{`

31 `this``->``CopyIn``(``inputBuf``,``offset``,``uint32_t``(``this``->``inputUbSize``));`

32 `-``offset``+=``this``->``inputUbSize``;`

33 `+``float``oldMax``=``this``->``reduceRes``(0);`

34 `@@`

35 `if``(``this``->``vecTailNum``!=``0)``{`

36 `this``->``GetReduceMax``(``inputBuf``[``castOffset``],``workLocal``,`

37 `this``->``reduceRes``,``this``->``reduceCalc``,`

38 `this``->``vecTailNum``);`

39 `}`

40 `+``float``newMax``=``this``->``reduceRes``(0);`

41 `+``this``->``reduceCalc``.``SetValue``(0,``oldMax``-``newMax``);`

42 `+``AscendC``::``Exp``(``this``->``reduceCalc``,``this``->``reduceCalc``,``1);`

43 `+``batchSum``*=``this``->``reduceCalc``(0);`

44 `+``AscendC``::``Adds``(``inputBuf``,``inputBuf``,``-``newMax``,``this``->``inputUbSize``);`

45 `+``PipeBarrier``<``PIPE_V``>();`

46 `+``AscendC``::``Exp``(``inputBuf``,``inputBuf``,``this``->``inputUbSize``);`

47 `+``PipeBarrier``<``PIPE_V``>();`

48 `+``uint32_t``ubOffset``=``0;`

49 `+``for``(``size_t``j``=``0;``j``<``this``->``vecLoopNum``;``++``j``)``{`

50 `+``this``->``GetReduceSum``(``inputBuf``[``ubOffset``],``workLocal``,``this``->``reduceCalc``,`

51 `+``FP32_128_REPEAT``);`

52 `+``batchSum``+=``this``->``reduceCalc``(0);`

53 `+``ubOffset``+=``FP32_128_REPEAT``;`

54 `+``}`

55 `@@`

56 `+``rowMax``=``this``->``reduceRes``(0);`

57 `}`

`max_pool3d_with_argmax_v2`: large-window fallback, mixed-radix offset updates, and deferred invariant index addition.

⬇

1 `---``init_results``/``max_pool3d_with_argmax_v2``/``op_host``/``max_pool3d_with_argmax_v2_no_expand_indices_tiling``.``cpp`

2 `+++``results``/``max_pool3d_with_argmax_v2``/``op_host``/``max_pool3d_with_argmax_v2_no_expand_indices_tiling``.``cpp`

3 `@@``-38,6``+38,8``@@`

4 `static``constexpr``uint64_t``NO_PADDING_TILING_KEY``=``300001;`

5 `static``constexpr``uint64_t``PADDING_TILING_KEY``=``300002;`

6 `+``static``constexpr``uint64_t``LARGE_WINDOW_NC_FALLBACK_THRESHOLD``=``64;`

7 `@@``-145,6``+147,10``@@`

8 `bufferData``.``ncMaxFactor``=``bufferData``.``blockDataNum``*``BLOCK_COUNT``;`

9 `+``uint64_t``windowSize``=``inputData``.``kernelSize``[``D_DIM``]`

10 `+``*``inputData``.``kernelSize``[``H_DIM``]``*``inputData``.``kernelSize``[``W_DIM``];`

11 `+``if``(``windowSize``>``LARGE_WINDOW_NC_FALLBACK_THRESHOLD`

12 `+``&&``inputData``.``batches``<``bufferData``.``ncMaxFactor``)``{`

13 `+``return``false``;`

14 `+``}`

15 `splitData``.``ncFactor``=``std``::``min``(``inputData``.``batches``,``bufferData``.``ncMaxFactor``);`

16 `---``init_results``/``max_pool3d_with_argmax_v2``/``op_kernel``/``max_pool3d_with_argmax_v2_no_expand_indices``.``h`

17 `+++``results``/``max_pool3d_with_argmax_v2``/``op_kernel``/``max_pool3d_with_argmax_v2_no_expand_indices``.``h`

18 `@@``-942,7``+942,6``@@`

19 `-``int32_t``kdOffset``;`

20 `@@``-994,14``+993,12``@@`

21 `-``Add``(``indicesLocal``[``indicesDhVecOffset``],``indicesLocal``[``indicesDhVecOffset``],`

22 `-``indicesTemplateLocal``,``mask``,``vecRepeatTimes``*``INT32_DIV_T2_SIZE``,`

23 `-``indicesRepeatStride``);`

24 `@@`

25 `-``kdOffset``=``k``/``(``kh_``*``kw_``);`

26 `-``khOffset``=``k``%``(``kh_``*``kw_``)``/``kw_``;`

27 `-``kwOffset``=``k``%``kw_``;`

28 `-``uint64_t``inputKenelOffset``=`

29 `-``inputDhVecOffset``+``kdOffset``*``curHxFactor`

30 `-``*``curWxFactorAlign``*``curNcFactorAlign`

31 `-``+``khOffset``*``curWxFactorAlign``*``curNcFactorAlign`

32 `-``+``kwOffset``*``curNcFactorAlign``;`

33 `+``kwOffset``++;`

34 `+``inputKenelOffset``+=``inputKStep``;`

35 `+``indicesKernelOffset``+=``indicesKStep``;`

36 `+``if``(``static_cast``<``uint64_t``>(``kwOffset``)``==``kw``)``{`

37 `+``kwOffset``=``0;`

38 `+``inputKenelOffset``+=``inputHStep``-``kw``*``inputKStep``;`

39 `+``indicesKernelOffset``+=``indicesHStep`

40 `+``-``static_cast``<``int32_t``>(``kw``)``*``indicesKStep``;`

41 `+``khOffset``++;`

42 `+``if``(``static_cast``<``uint64_t``>(``khOffset``)``==``kh_``)``{`

43 `+``khOffset``=``0;`

44 `+``inputKenelOffset``+=``inputDStep``-``kh_``*``inputHStep``;`

45 `+``indicesKernelOffset``+=``indicesDStep`

46 `+``-``static_cast``<``int32_t``>(``kh_``)``*``indicesHStep``;`

47 `+``}`

48 `+``}`

49 `@@`

50 `+``Add``(``indicesLocal``[``indicesDhVecOffset``],``indicesLocal``[``indicesDhVecOffset``],`

51 `+``indicesTemplateLocal``,``mask``,``vecRepeatTimes``*``INT32_DIV_T2_SIZE``,`

52 `+``indicesRepeatStride``);`

## Appendix E Search Process Evidence

Figure 5 traces the Codex–DeepSeek cross-entropy episode through streaming normalization and copy–compute overlap. Table 7 summarizes six Claude Code–Sonnet-5 episodes. The episode log for `max_pool3d_with_argmax_v2` provides additional source-level context: it first maps profiled shapes to the active `NoExpandIndices` implementation, then tests alternative update forms. Intermediate variants fail correctness or compilation and are reverted. Later attempts isolate the active branch and hoist invariant index work out of the loop. Listing records the retained source changes. This account links archived search states to the final implementation.

## Appendix F `AGENTS.md` Template

The following is the task-instruction template used by the episodes. Concrete operator names and directories are replaced by placeholders; the artifact retains the instantiated files for each episode. The archived instruction asks for at least a $5\%$ duration reduction, whereas final scoring uses $W_{o}>1.05$ and a per-case speedup floor of $0.95$. These are distinct stopping and scoring rules. For final scoring, the baseline is the task’s initial implementation; the template’s reference to previous-round results concerns its general multi-step workflow, while the reported experiments use one outer step.

Template for the generated `AGENTS.md`; angle-bracket fields are instantiated per task.

⬇

1 `#``Operator``Optimization``Task`

2

3 `##``Task``Context`

4 `-``Operator``:``‘<``OPERATOR_NAME``>‘`

5 `-``Repository``:``‘<``REPOSITORY``>‘`

6 `-``Family``:``‘<``FAMILY``>‘`

7 `-``Level``:``‘<``LEVEL``>‘`

8 `-``Step``:``‘<``STEP``>‘``/``‘<``TOTAL_STEPS``>‘`

9 `-``Task``root``:``‘<``TASK_ROOT``>‘`

10

11 `##``Directory``Structure`

12 `-``‘<``OPERATOR_DIR``>/‘``-``Editable``operator``source``.``Make``your``optimizations``here``.`

13 `-``‘<``RESULTS_DIR``>/‘``-``Writable``.``Benchmark``outputs``go``here``.`

14 `-``‘<``INIT_RESULTS_DIR``>/‘``-``Read``-``only``.``Baseline``benchmark``results``for``comparison``.`

15

16 `##``Rules`

17 `-``Only``modify``files``under``‘<``OPERATOR_DIR``>/‘``(``specifically``:``op_host``/,``op_kernel``/,``CMakeLists``.``txt``).`

18 `-``Do``not``delete``or``modify``docs``/,``examples``/,``op_graph``/,``tests``/``or``other``non``-``essential``directories``.`

19 `-``Do``not``access``files``outside``this``task``root``.`

20 `-``Do``not``use``network``or``web``search``.`

21 `-``Benchmark``assets``(``api_desc``.``md``,``reference``.``py``,``binding``/,``cases``/)``are``read``-``only``.`

22

23 `##``User``Request`

24 `Please``first``analyze``the``operator``code``and``the``performance``corresponding``to`

25 `each``initial``metric``in``‘<``INIT_RESULTS_DIR``>‘,``then``provide``the``three``most``likely`

26 `optimization``directions``,``and``try``them``in``turn``until``the``termination``condition`

27 `is``reached``.`

28

29 `##``Autonomy``Policy`

30 `-``Do``not``ask``the``human``to``choose``between``optimization``directions``.`

31 `-``Pick``the``most``promising``optimization``direction``yourself``based``on``baseline`

32 `results``,``source``inspection``,``expected``speedup``,``implementation``risk``,``and`

33 `correctness``risk``.`

34 `-``If``several``directions``look``viable``,``briefly``record``your``ranking``,``then``execute`

35 `the``top``-``ranked``direction``immediately``.`

36 `-``If``one``direction``fails``(``regression``or``correctness``failure``),``revert``and``try``the`

37 `next``-``ranked``direction``.``Do``not``give``up``after``a``single``failure``.`

38 `-``Only``stop``for``human``input``when``a``real``blocker``prevents``progress``,``such``as`

39 `missing``required``files``,``contradictory``task``rules``,``or``an``action``outside``the`

40 `allowed``editable``source``directory``.`

41

42 `##``Benchmark``Command`

43 `‘‘‘``bash`

44 `./``validate``.``sh`

45 `‘‘‘`

46

47 `Run``this``after``meaningful``changes``to``measure``performance``.`

48

49 `###``validate``.``sh``usage`

50

51 `‘``validate``.``sh``‘``supports``environment``variables``for``evaluation``parameters``.`

52

53 `**``Basic``usage``**:`

54 `‘‘‘``bash`

55 `./``validate``.``sh``#``Use``the``default``configuration`

56 `./``validate``.``sh``<``RESULTS_DIR``>``#``Select``an``output``directory`

57 `‘‘‘`

58

59 `**``Environment``variables``**:`

60 `-``‘``BENCHMARK_PROFILER``‘:``‘``torch``-``profiler``‘``(``default``),``‘``msprof``‘,``or``‘``msprof``-``op``‘.`

61 `-``‘``BENCHMARK_STAGES``‘:``stages``such``as``‘``generate``‘,``‘``build``‘,``or``‘``profile``‘.`

62 `-``‘``BENCHMARK_DEVICE_ID``‘:``NPU``device``ID``.`

63 `-``‘``BENCHMARK_GOLDEN_CACHE_DIR``‘:``golden``-``cache``directory``.`

64 `-``‘``BENCHMARK_DISABLE_GOLDEN_CACHE``‘:``set``to``‘1‘,``‘``true``‘,``‘``yes``‘,``or``‘``on``‘``to``disable``it``.`

65 `-``‘``BENCHMARK_ISOLATED_BUILD``‘:``set``to``‘1‘/‘``true``‘``or``‘0‘/‘``false``‘.`

66

67 `**``Examples``**:`

68 `‘‘‘``bash`

69 `BENCHMARK_PROFILER``=``msprof``./``validate``.``sh`

70 `BENCHMARK_PROFILER``=``msprof``-``op``./``validate``.``sh`

71 `BENCHMARK_STAGES``=``profile``./``validate``.``sh`

72 `BENCHMARK_DEVICE_ID``=0``./``validate``.``sh`

73 `‘‘‘`

74

75 `**``Performance``data``**:`

76 `-``Results``are``written``to``‘<``RESULTS_DIR``>/‘.`

77 `-``Profile``data``is``written``to``‘<``RESULTS_DIR``>/``profile``/‘.`

78 `-``With``‘``msprof``‘,``CSV``files``are``under``the``corresponding``profile``directory``.`

79

80 `**``Completion``requirement``**:`

81 `-``Evaluation``can``be``long``-``running``;``wait``for``the``command``to``exit``.`

82 `-``A``round``is``complete``only``after``‘<``RESULTS_DIR``>/``result``.``json``‘``is``written``.`

83 `-``Do``not``stop``early``when``only``one``case``remains``.`

84

85 `##``Workflow`

86 `1.``Read``this``document``and``explore``the``task``directory``.`

87 `2.``Review``‘<``INIT_RESULTS_DIR``>/‘``to``understand``baseline``performance``.`

88 `3.``Inspect``the``operator``source``and``benchmark``description``.`

89 `4.``Make``optimization``changes``only``in``‘<``OPERATOR_DIR``>/‘.`

90 `5.``Run``‘./``validate``.``sh``‘``and``check``‘<``RESULTS_DIR``>/‘.`

91 `6.``If``the``speedup``is``less``than``5%``in``some``cases``,``try``a``different``direction``.`

92 `7.``Repeat``steps``4-6``until``the``success``criterion``is``met``or``viable``directions``are``exhausted``.`

93

94 `##``Success``Criteria`

95 `-``Correctness``:``all``smoke``,``complete``,``and``profile``cases``must``pass``.`

96 `-``Performance``:``reduce``total``‘``task_duration_us``‘``by``at``least``5%``compared``with`

97 `‘<``INIT_RESULTS_DIR``>/‘.`

98 `-``‘<``INIT_RESULTS_DIR``>/‘``contains``the``previous``round``’``s``benchmark``output``,``not`

99 `necessarily``the``original``benchmark``baseline``.`

100 `-``A``valid``optimization``should``speed``up``every``case``when``possible``;``do``not`

101 `trade``a``single``-``case``speedup``for``regressions``in``other``cases``.`

102 `-``Only``stop``when``either``(``a``)``the``5%``target``is``reached``while``correctness``holds``,`

103 `or``(``b``)``at``least``five``distinct``optimization``directions``have``been``tried``and`

104 `none``succeeds``.`
