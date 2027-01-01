# CCL-Bench 1.0: A Trace-Based Benchmark for LLM Infrastructure

> **Paper metadata**
>
> - **Authors:** Eric Ding, Byungsoo Oh, Bhaskar Kataria, Kaiwen Guo, Jelena Gvero, Abhishek Vijaya Kumar, Arjun Devraj, Lindsey Bowen, Atharv Sonwane, Emaad Manzoor, Rachee Singh
> - **Published:** 2026-05-07
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2605.06544v1`
> - **Source URL:** https://arxiv.org/abs/2605.06544v1
> - **Edition:** arxiv:2605.06544v1
> - **Ingest source:** `README/Papers/pdfs/2026-ding-ccl-bench-1-0-trace-based.pdf`
> - **PDF SHA-256:** `63b2d92e993af638a4eafd5201f0c8aa9018657545c47e9264a0b5264198e7ea`
> - **HTML SHA-256:** `2b178f956433848748b9651cabb3453d938f4aebfc616fb486046e141b5fef52`
> - **Evidence Digest:** `309a763c3d9258ab0479b38c825808e5607ae16ec5c859da7ff690e927b30120`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization](./2025-chung-ml-energy-benchmark-toward-automated-inference.md) — cited in references (arXiv:2505.06371)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Evaluative claims about LLM infrastructure —“workload X is fastest on hardware Y with software Z”—depend on a complex configuration space spanning hardware accelerators, interconnect bandwidth, software frameworks, parallelism plans, and communication libraries. Current infrastructure evaluation benchmarks publish a small set of end-to-end numbers that do not explain why one configuration outperforms another. We present CCL-Bench, a trace-based benchmark that addresses the limitations of existing benchmarks by recording reusable evidence for every ML workload. Each contributed data point in CCL-Bench packages an execution trace, a YAML workload card, and the launch scripts. We have developed a community-extensible toolkit to compute fine-grained compute, memory, and communication efficiency metrics from this evidence. Using CCL-Bench, we surface three claims that summary-statistic benchmarks cannot support: (i) higher compute-communication overlap can coincide with longer training step time and reveal inefficient parallelization choices, (ii) doubling TPU interconnect bandwidth yields a much higher end-to-end improvement in step time than doubling GPU interconnect bandwidth on small and medium workloads, and (iii) the best-tuned configuration on one training framework can run up to 3$\times$ slower than the best-tuned configuration on a peer framework on identical hardware.

## 1 Introduction

Several broad audiences rely on LLM infrastructure benchmarks to make critical decisions. Hardware vendors who design accelerators (_e.g.,_ GPUs, TPUs [22], Trainium [18], and MTIA [36]) need to ensure that representative workloads perform well on their hardware. Software framework and library developers who build training engines, serving engines, communication libraries, and compilers that run on accelerators (_e.g.,_ Megatron-LM [66], vLLM [30], NCCL [49], XLA [62]) need to localize where their software spends time on a given hardware platform. Production operators who deploy LLM training jobs or serving endpoints (_e.g.,_ AWS [4], Azure [38]) need to find configurations that meet latency or throughput budgets while minimizing costs.

**Limitations of Current Benchmarks.** Current benchmarks are insufficient for three reasons. First, _evaluation metrics are frozen at experiment time._ Benchmarks like MLPerf [60, 34], LLM-Perf [24], and other vendor leaderboards publish a small set of end-to-end summary numbers. To understand the same workload along a new evaluation axis, like communication breakdown [35], compute utilization [31], straggler severity [16], or memory-transfer overhead [61], requires another full experiment. Second, current benchmarks provide _limited insights for performance enhancement._ While current benchmarks support performance comparisons of existing software-hardware stacks [63, 14], they provide limited insights on where improvements should be made to close a given performance gap. Third, _tuning effort is invisible._ A reported win on public leaderboards often reflects a well-tuned engine against a stock baseline, and the ranking can change once both sides are tuned.

**Outcome vs. Explanation.** The common thread across these limitations is that current benchmarks report only _outcomes_ but not _explanations_. An outcome tells the reader which infrastructure combination is fastest on a given workload. An explanation tells the reader which component contributed to the win, whether the ranking would survive a different metric or configuration, and where the next bottleneck lies. Without an execution record rich enough to support explanation, every new evaluation metric requires a new experiment, often on hardware the reader does not own.

Figure 1: CCL-Bench overview: a standardized trace plus workload card recording each run, a metric toolkit computing fine-grained metrics, and downstream analysis and optimization plug-ins.

We present CCL-Bench, a trace-based benchmark for LLM infrastructure that records fine-grained execution evidence sufficient to explain observed performance. CCL-Bench has two components.

- $\bullet$

**An evidence-based schema.** Every CCL-Bench submission includes three artifacts: an execution trace [55] that records operators, kernels, communication events, timestamps, and per-rank activity; a YAML workload card that specifies the _workload_ (model family, batch size, sequence length, step count) and names the _full infrastructure_ under test (hardware architecture, training or serving engine, parallelism configuration, collective library tuning, compiler); and the run scripts that launched the experiment. Together, these artifacts let a reader attribute measured performance to specific infrastructure components without rerunning the workload.

- $\bullet$

**A community-extensible metric toolkit.** CCL-Bench includes an open-source library of analysis tools that are portable across XPU types. A tool is any function that takes a trace and a workload card and returns a scalar metric. The current library covers MFU, compute utilization, compute-communication overlap, memory-transfer overhead, end-to-end step time, and a novel hardware-resource utility metric. New tools can be contributed and applied retroactively.

**Evaluations enabled by CCL-Bench.** CCL-Bench supports two evaluation axes. _Software Infrastructure_ comparisons fix the _workload_ and the hardware architecture, vary one software system component, and match the rest of the execution plan (_e.g.,_ NCCL [47] vs. MSCCL++ [39] on the same GPU cluster running Llama-3.1-8B). _Hardware Infrastructure_ comparisons fix the _workload_ and the XPU budget and let each platform run its architecture-native deployment (_e.g.,_ PyTorch with NCCL on GPU vs. MaxText [3] with XLA on TPU). CCL-Bench’s protocol of trace collection lets a reader attribute an observed performance gap to compute, memory, or collectives. Beyond these comparisons, CCL-Bench supports three use cases that current benchmarks do not enable.

- $\bullet$

_Post-hoc metric extension._ A new evaluation metric can apply retroactively to every compatible trace in the CCL-Bench pool. To demonstrate this, we add a communication traffic-volume metric to explain a performance gap observed between two benchmark entries.

- $\bullet$

_Trace-driven what-if analysis._ Empirical traces in CCL-Bench can feed popular distributed ML simulators [76, 73] to estimate how iteration time changes under different interconnect bandwidth, topology, or collective algorithm assumptions. Grounding the simulation in measured kernel timings avoids the calibration gap of purely simulation-based performance models.

- $\bullet$

_Automated configuration optimization._ CCL-Bench integrates CCL-Search, an LLM-agent-based optimizer that automates configuration tuning on any hardware–software infrastructure. Given a workload, a target infrastructure, and an optimization objective (_e.g.,_ minimize step time, or balance latency against accelerator cost), CCL-Search iteratively proposes configurations, executes them on hardware, collects traces, and evaluates the objective using the metric toolkit to refine its next proposal. The resulting configuration policy and every intermediate trial are recorded as CCL-Bench benchmark entries, so the tuning effort is verifiable and reproducible.

**Technical claims.** Using CCL-Bench, we test technical hypotheses and make the following claims:

- $\bullet$

Higher compute-communication overlap does not always reduce LLM training step time, because the parallelism choices that increase overlap can also increase collective traffic volume.

- $\bullet$

Doubling TPU interconnect bandwidth yields up to $100\times$ higher end-to-end step-time improvement than doubling GPU interconnect bandwidth on small and medium workloads, while large GPU training workloads benefit more from a larger scale-up domain.

- $\bullet$

A training framework with its best-found parallelism configuration can run up to $3\times$ slower on a peer framework on identical hardware with the same workload.

We make CCL-Bench’s workload cards and metric toolkits publicly available at `https://github.com/cornell-sysphotonics/ccl-bench`. CCL-Bench is hosted at `https://cclbench.ai/`.

## 2 Benchmarking Infrastructure for Large Language Models

CCL-Bench evaluates the infrastructure that executes LLM workloads. This section defines how the software, hardware and LLM workload compose (Figure 2).

**Hardware Platform**

Accelerator, memory, interconnect, topology

**Software**

Compiler, communication library, framework

**Workload**

Model family, phase, batch size, sequence length

**Infrastructure**

Figure 2: LLM infrastructure evaluated by CCL-Bench. The workload defines what computation must happen. The infrastructure—hardware platform and software—determines how it is executed.

**Workload** specifies the computation task to be performed, _i.e.,_ the model family and size, quantization, the phase (training or inference), the batch size, and the sequence length. CCL-Bench targets open-weight models that can be hosted by a third party for evaluation on their infrastructure. The workload determines the arithmetic computation of an experimental run.

**Software.** The software maps a workload onto a hardware platform. It comprises, from lowest to highest level of (1) compiler support for graph capture, operator fusion, and kernel generation (_e.g.,_ TorchInductor [7] and Triton [68]), (2) the communication library (_e.g.,_ NCCL, MSCCL++, XLA collectives [53]) and (3) the training or serving framework together with its parallelism plan (_e.g.,_ TorchTitan [33], Megatron-LM, vLLM, SGLang, or MaxText). The framework is configured with Data Parallelism (DP), Tensor Parallelism (TP), Pipeline Parallelism (PP), Expert Parallelism (EP) degrees, micro-batch size, pipeline schedule, and memory-management policies like activation recomputation, ZeRO stage, offload, and cudagraph [41, 61, 58, 59, 56].

**Hardware platform** is the physical environment on which the workload executes. This includes the accelerator type and model (GPU, TPU, or other XPU), the memory hierarchy, the server-scale interconnect (_e.g.,_ NVLink [51], UALink [69]), and the datacenter-level network topology (_e.g.,_ Torus [28], Dragonfly [29], Rail-optimized [57]).

**Infrastructure.** Infrastructure is the combination of hardware platform and software. It is the object of study in CCL-Bench: every evaluative claim names a workload and a piece of infrastructure.

### 2.1 Existing Benchmarks

Machine learning benchmarks such as LLM-Perf and MLPerf [60, 34, 63, 14, 27, 8, 24, 15, 78, 80, 1] run full models and report scalar summaries that are used for performance rankings. They are useful for understanding current infrastructure’s performance via specific metric suites (_e.g.,_ query latency in InferenceX [63], energy consumption in ML.Energy [14]). Parameterized studies [74] broaden the metric or workload surface but remain coupled to the metrics selected before execution.

Infrastructure providers have published component-level benchmark artifacts with new releases. Hardware vendors report product-specific results with limited metrics [19, 20, 44, 45, 46, 6, 5, 43]. Communication libraries focus on collective microbenchmarks and tuning studies [48, 47, 25, 39]. Serving engines including vLLM and SGLang release throughput and latency benchmarks scoped to individual releases [71, 72, 64, 65]. These artifacts expose useful LLM-specific metrics (TTFT, TPOT, collective bandwidth) but compare against selected baselines on a single platform. Their logging, metric calculation, and tuning records are not standardized across contributors. Automated tuning strategies for parallelism and communication [79, 37, 26] address part of the reproducibility gap but require significant re-engineering to port across software engines or hardware platforms.

**Trace-based systems.** One family of trace-based systems treats the trace as the workload itself, providing compact, replayable objects for co-design [40], serving request streams [75], or scheduling and provisioning studies [67, 54]. A second family uses traces as evidence for analyzing the original execution. Holistic Trace Analysis (HTA) [35] exemplifies this approach, computing kernel breakdowns, communication-computation overlap, and trace diffs over Kineto [55] traces. CCL-Bench follows this second direction and extends it into a benchmarking framework with standardized workloads, comparison axes, and a shared trace pool for cross-infrastructure metric analysis.

**Simulators and performance models.** Simulators for model architecture, network topology, and hardware [76, 73, 10], along with tools for training/inference configuration planning and deployment [2, 12, 77, 9, 79], enable design-space exploration without running every configuration on physical hardware. Their outputs complement but do not substitute for evidence grounded in observed executions, and they depend on empirical calibration that trace-based benchmarks can provide.

### 2.2 Limitations of Existing Benchmarks

Existing LLM infrastructure benchmarks face three challenges that limit their diagnostic value and leave them functioning only as scoreboards.

**Benchmark artifacts are metric-specific.** Suites like MLPerf [60], LLM-Perf [24], and vendor leaderboards answer only the metrics chosen by the benchmark owner, but not metrics introduced later by a library developer, hardware designer, or operator. These suites are scoreboards that define what is measured, but they do not expose a reusable artifact from which new metrics or bottleneck attributions can be derived post-hoc. Follow-up questions about communication breakdown [35], compute utilization [31], or memory-transfer overhead [61] require rerunning the workload and laborious tuning because the published result does not contain the evidence needed to compute them. Cross-referencing different benchmarks is also not possible due to the large configuration space.

**Rankings do not identify the bottleneck.** End-to-end benchmark scores are useful for comparisons, but they provide little guidance for improving one stack or investing in the next hardware revision. After observing a performance gap, a user needs to know whether the limiting factor is collective communication, memory bandwidth, placement of parallelism domains, or saturation of a particular network fabric. Scalar benchmark reports discard the per-rank timeline [34, 60, 63] and configuration context needed to make that attribution.

**Configuration search is outside the benchmark record.** LLM performance is a result of environment-specific choices like TP, DP, PP, micro-batch size, collective-library settings, compiler options, and memory policies [79, 47]. Existing benchmarks often report the final configuration, but not the search path, failed trials, or objective used to choose it. This makes a published win difficult to reproduce and makes it hard to judge whether two systems were compared at similarly optimized operating points. Requiring every participant to perform this tuning manually also raises the cost of contributing new benchmark entries.

## 3 CCL-Bench overview

Table 1: Workload-card fields (subset).

| Role         | Template field                                 | Example                    |
| ------------ | ---------------------------------------------- | -------------------------- |
| Workload     | `workload.model.` `model_family`               | `llama-3.1-8b`             |
| Workload     | `workload.model.phase`                         | `training`                 |
| Workload     | `workload.data.batch_size`                     | `4`                        |
| Workload     | `workload.data.seq_len`                        | `8192`                     |
| Architecture | `workload.hardware.` `xpu_spec.model`          | `nvidia_a100`              |
| Architecture | `workload.hardware.` `network_topo.topology`   | `slingshot`                |
| System       | `Model-executor.` `framework.name`             | `torchtitan`               |
| System       | `Model-executor.` `model_plan_parallelization` | `DP shard=2,` `TP=4, PP=2` |
| System       | `Model-executor.` `communication_library.name` | `NCCL`                     |
| System       | `Model-executor.` `protocol_selection`         | `rocev2, p2p`              |

CCL-Bench (Figure 1) records evidence, instead of final evaluation metrics, from LLM workloads. Each experiment contributes to CCL-Bench an execution trace, a workload card describing the workload and infrastructure under test, and the scripts that launched it. Anyone can later compute new metrics on the same evidence without rerunning the experiment, and submit those metrics as separately versioned tools to our open-source repository.

### 3.1 What CCL-Bench records

**Trace.** CCL-Bench collects LLM execution traces in JSON format, including Kineto traces [55] and JAX/XLA profiler traces collected via XProf [52]. Kineto, the tracing backend used by the PyTorch Profiler, supports NVIDIA and AMD GPUs, Intel XPU, and HPU backends [55], while the JAX Profiler/XProf provides trace collection for JAX workloads on CPU, GPU, and TPU through XLA runtime events [52]. For each iteration on every rank, these traces record the operators the model executes, the kernels and communication events each operator launches across one or more streams, and the timestamp of every event, supporting both end-to-end performance metrics and fine-grained trace-level breakdowns. Auxiliary traces, like Nsight Systems traces [50], further provide hardware-specific counters not exposed by Kineto. We provide details about the trace format and collection overhead in Appendix A.

**Workload card.** The YAML card records the workload, the architecture, and the software stack so that the trace becomes interpretable evidence. Provenance fields (`version`, `description`, `hf_url`, `trace_url`, `contributor`) identify the experiment and its author. Workload fields record phase, MoE (Mixture-of-expert model [17]) flag, model family, floating point precision, iteration count recorded, parameter and layer counts, batch size, sequence length, and dataset. Architecture fields record XPU model, device counts, driver version, and network topology and bandwidth. System fields record the framework, compiler, parallelism plan (DP/TP/PP/CP/EP and pipeline microbatch), and communication library and protocol. Metric source fields list the trace types and any auxiliary artifacts the metric tools need. Table 1 shows representative fields; the full schema is in Appendix B.

**Run scripts** are required in a submission for reproducibility. We discuss how contributors collect traces to capture accurate infrastructure performance for different workload types in Appendix C.

### 3.2 How CCL-Bench analyzes evidence

A tool $i$ in CCL-Bench is a function from a workload card and a trace to a scalar metric $f_{i}:\mathcal{W}\times\mathcal{T}\;\longrightarrow\;\mathbb{R}$, where $\mathcal{W}$ is the space of workload cards and $\mathcal{T}$ is the space of execution traces. A suite of $n$ tools applied to the same evidence yields a performance profile $\mathbf{m}(w,\tau)\;=\;\bigl(f_{1}(w,\tau),\;f_{2}(w,\tau),\;\ldots,\;f_{n}(w,\tau)\bigr)\;\in\;\mathbb{R}^{n}$, where $(w,\tau)\in\mathcal{W}\times\mathcal{T}$ is a single submission. No single scalar captures infrastructure behavior; the vector $\mathbf{m}$ jointly characterizes compute efficiency, memory throughput, and communication overhead.

**Toolkit.** The shipping toolkit covers four categories. _Efficiency_ reports average step time and Model FLOPs utilization (MFU) [13]. _Compute_ reports compute unit coverage and primary kernel timespan. _Memory_ reports host-device bandwidth and memory-transfer overhead. _Communication_ reports collective bandwidth, communication fraction (amount of time spent in communication), and compute-communication overlap. The toolkit also reports MoE fraction for mixture-of-experts models and TTFT/TPOT for inference. Appendix D catalogs the full set with details for MFU, memory-transfer overhead, and compute-communication overlap.

### 3.3 How users interact and contribute

**Evidence interface.** A contributor runs a workload from CCL-Bench’s rolling workload set on the infrastructure under test, collects traces, and uploads them with a workload card and run scripts via the web UI. Rule-based checks verify metadata correctness—minimum iteration count, complete environment reporting, and schema validity. CCL-Bench then applies the current tool suite and publishes the entry once the submission and metric results pass review.

**Tool interface.** A contributor submits a tool along with its category, supported trace types, and expected output. Maintainers check compatibility before admission. Once admitted, CCL-Bench applies the tool to every compatible trace already in the pool, so a new metric immediately covers all existing workloads without rerunning any experiment. If a tool is found to be incorrect, CCL-Bench retracts the version, flags all affected entries, and recomputes those metrics against the corrected tool. Contributors can also challenge an existing entry with a counter-trace or a new tool. The dispute is resolved on the public submission thread (_e.g.,_ a GitHub pull request).

**Result access.** The leaderboard is a two-dimensional table—submissions as rows, metrics as columns. Entries can be clustered by workload—with selectable rows for cross-infrastructure comparison. A website screenshot is attached (Figure 8 in Appendix E). Workload cards, run scripts, and the tool suite are publicly available in the CCL-Bench GitHub repository. Access to raw traces is gated on contributing a trace for the same workload, incentivizing pool growth.

## 4 Case studies and insights from CCL-Bench

We use CCL-Bench to evaluate LLM infrastructure across two hardware platforms and multiple software configurations. The first is the NERSC Perlmutter supercomputer [42], where each node contains four A100 GPUs connected by NVLink 3.0 at 300 GB/s unidirectional bandwidth (scale-up domain), and nodes connect through a Slingshot-11 fabric at 200 Gbps (scale-out domain). The second is Google TPU v6e [21], where eight chips form a node and 32 nodes form a pod (scale-up domain) in a 2D torus topology with 100 GB/s unidirectional inter-chip interconnect (ICI) bandwidth. Software infrastructure spans communication libraries (NCCL, MSCCL++, XLA collectives) and training and serving engines (Megatron-LM, TorchTitan, MaxText, vLLM, SGLang). Table 4 in Appendix F lists the workload suite we use to put the infrastructure combinations under test. We show how CCL-Bench enables making technical claims that cannot be derived from coarser LLM infrastructure benchmarks. Cross-system and cross-architecture comparisons can be found in Appendix G.

### 4.1 Perspective of a framework and library developer

**(a)**

**(b)**

Figure 3: (a) MFU vs. step time and compute-comm overlap vs. step time on A100 GPU (Perlmutter). Each point is one CCL-Bench entry. (b) Step-time and communication traffic-volume break-down for WL5 DeepSeek-V3-16B EP=4 and EP=8 MoE training runs (TP=4, DP=2, PP=1).

A framework developer tuning a distributed LLM workload typically optimizes for two metrics: MFU (model FLOPs utilization) and compute-communication overlap. Both metrics are commonly used as proxies for lower step time under a fixed workload and hardware configuration: higher MFU indicates that more of the hardware’s peak compute is being converted into model FLOPs, while higher compute-communication overlap reduces exposed communication on the critical path [13, 23].

CCL-Bench’s trace pool lets us test whether these assumptions hold across configurations.

Figure 3(a, left) confirms the first assumption. Across training and inference workloads in CCL-Bench, higher MFU generally yields lower step time. Inference workloads on vLLM and SGLang reach higher MFU than training workloads on TorchTitan, which require further configuration tuning to achieve comparable utilization. The second assumption, however, does not hold. Figure 3(a, right) shows that for DeepSeek-V3-16B MoE training (WL5), higher compute-communication overlap coincides with _worse_ step time. A traditional summary-statistic benchmark would report only the step time, but CCL-Bench’s execution traces help us diagnose the reason for this counterintuitive finding.

We develop new metric tools for the diagnosis. First, we attribute the step time to compute vs. _exposed communication_ vs. _overlapped communication_. Second, we capture the traffic volume of different collectives in each step. We apply these tools to the existing traces without rerunning any experiment. We find that experiments with a higher degree of compute–communication overlap had used a small expert-parallelism (EP) degree relative to the total GPU count (_e.g.,_ EP = 4 on 8 GPUs), and experiments with lower overlap had used a larger EP degree (_e.g.,_ EP = 8). While compute–communication breakdown (Figure 3(b)) shows that communication dominates the step time in both configurations, the traffic-volume breakdown shows that workloads with smaller EP domains generate significantly more ReduceScatter and AllGather traffic. This increase arises because a smaller EP domain replicates experts across the data-parallelism domain, requiring fully-sharded data parallelism to gather weights and synchronize gradients. Although these collectives can be partly overlapped with computation, the additional communication volume outweighs the overlap benefit and increases overall step time.

This finding can motivate developers to explore expert and data parallelism co-optimization opportunities, balancing expert AllToAll communication with data parallelism collectives. The workload trace collection and post-hoc metric extension in CCL-Bench enables this finding.

**Claim 1: Higher computation-communication overlap does not always imply lower LLM training step latency; it may instead reveal inefficient parallelization choices.**

### 4.2 Perspective of a hardware vendor

A hardware designer evaluating whether to invest in faster interconnects between accelerators needs to estimate how much end-to-end performance a bandwidth upgrade would buy for a given workload. Traditionally, computer architects use simulators to answer such questions [40, 76, 73]. However, these simulators rely entirely on analytical models and lack grounding in real execution behavior. CCL-Bench bridges this gap by combining empirical traces with simulation frameworks.

**From traces to simulation.** CCL-Bench traces record per-kernel timing, collective types, group IDs, and buffer sizes for every rank. We convert each trace into a Chakra [40] execution graph that captures the dependencies between computation and communication across ranks. Compute kernels become `COMP_NODE`s with measured durations; collectives become `COMM_COLL_NODE`s parameterized by type, message size, and communicator group; and idle intervals become gap nodes that preserve the original timeline. Edges enforce CUDA/XLA stream order and rank-local sequencing (Figure 4).

Figure 4: CCL-Bench trace-driven what-if pipeline: empirical traces feed a network simulator that estimates step time and the utility of doubling a hardware resource.

We feed these execution graphs to Astra-Sim [76], a distributed ML workload simulator that models network topologies with configurable bandwidth, latency, and collective algorithms. Using Astra-Sim, we replay the computation nodes at their empirical durations and re-simulate the communication nodes under a target network configuration, producing a new end-to-end step time estimate. This pipeline preserves the measured compute behavior of the original run while letting the network parameters vary. We build conversion pipelines for both GPU (Kineto) and TPU (XLA) traces. We use this pipeline to study how improvements in interconnect bandwidth impact iteration time for workloads run on GPUs vs. TPUs. Appendix H includes additional results.

**Utility metric.** For a hardware resource $r$ (_e.g.,_ scale-out network bandwidth, scale-up network bandwidth, or the size of scale-up domain—where all XPUs are interconnected by high-bandwidth scale-up network), let $T$ be the baseline step time and $T_{2\times}(r)$ be the simulated step time after doubling $r$ while holding the workload and all other infrastructure parameters fixed (Figure 4). We define the _utility_ of resource $r$ as the resulting fractional step-time improvement:

$$
\mathrm{Utility}(r)=\frac{T-T_{2\times}(r)}{T}\times 100\%. \tag{1}
$$

A small value indicates that the workload gets little benefit from upgrading $r$, while a large value indicates a bottleneck where the doubling buys meaningful end-to-end speedup. The metric answers an operator-facing upgrade question. Given the workloads already running on the current cluster, which infrastructure upgrade is most worth the spend?

**GPU vs. TPU bandwidth utility.** Figure 5 reports utility for representative workloads on Perlmutter A100 (GPU, three axes: scale-out bandwidth, scale-up bandwidth, scale-up domain size) and TPUv6e (TPU, ICI bandwidth). In GPU-based cluster architectures, the best upgrade is workload-dependent. Doubling scale-out bandwidth helps communication-heavy multi-node training (up to 28.7%) but does not improve single-node inference. Doubling the scale-up domain size provides the largest gains for WL4 and WL5 (53.9% and 46.7%) by shifting collective traffic from the slower scale-out fabric onto the faster scale-up fabric. Larger training workloads (WL6 at 128 GPUs, WL7 at 256 GPUs) show low utility (3.9% and 3.4%) because their step time is compute-bound. TPU workloads, by contrast, draw high utility from ICI bandwidth doubling for both training and inference, up to $102.57\times$ the matched GPU scale-up bandwidth utility for inference and up to $22.82\times$ for training, due to TPU’s lower baseline bandwidth (100GBps ICI vs. 300GBps NVLink) and lower network connectivity (torus vs. fully-connected topology). The contrast indicates that TPU ICI is a more useful investment per bandwidth doubling on small and medium workloads, while GPU clusters benefit more from scale-up domain expansion at model-training scale.

**Claim 2: Doubling TPU ICI bandwidth yields higher end-to-end utility than doubling GPU scale-up bandwidth for small workloads (up to $100\times$ better for inference and $22\times$ for training). For medium-to-large GPU training workloads, investing in a larger scale-up domain is the more useful upgrade than improving the bandwidth.**

Figure 5: Utility metrics for scale-out bandwidth, scale-up/ICI bandwidth, and scale-up domain size on Perlmutter A100 Slingshot and TPUv6e Torus. We are not able to run WL6,7 on TPUs due to resource limits.

### 4.3 Perspective of a production operator

A production operator deploying an LLM training job must choose parallelism degrees, micro-batch sizes, activation checkpointing, _etc._, before launching a run. This deployment configuration space is large, interdependent, and framework-specific (_i.e.,_ a setting that performs well on one training engine may perform poorly on another). In practice, operators rely on heuristic guidelines and manual iteration, and the tuning effort behind a published benchmark result is rarely recorded or reproducible.

We build an agentic configuration optimizer, CCL-Search, that leverages CCL-Bench’s evidence and analysis layers (_e.g.,_ traces, metrics, and prior runs) to progressively discover high-quality configurations through guided experimentation, while recording the entire search process as reproducible benchmark artifacts.

Figure 6: CCL-Search loop. `update_policy` is an LLM call. Other steps are local/tool execution.

**How CCL-Search works.** CCL-Search is an LLM-agent-based optimizer that iteratively explores the configuration space for a distributed LLM workload (Figure 6). The user specifies an optimization objective as one or a combination of CCL-Bench metrics (_e.g.,_ training step time, inference throughput, or a composite objective) and defines the configuration knobs the agent may vary. Like the ADRS framework [11], CCL-Search maintains a policy program, `generate_config`, that maps workload and infrastructure context to a concrete configuration (_e.g.,_ DP, TP, PP, EP degrees, micro-batch size, activation checkpointing). The policy is represented as a programmatic template that is iteratively rewritten by the LLM. Each iteration proceeds in four steps: (1) `generate_config` proposes a configuration, (2) the configuration is executed on the target hardware, (3) CCL-Bench collects a trace and computes the objective score via `compute_metric`, and (4) `update_policy` invokes an LLM with the score and the full execution history to revise `generate_config` for the next round.

Unlike black-box optimizers, CCL-Search enables the LLM to reason over structured configuration semantics (_e.g.,_ TP/DP tradeoffs, pipeline depth) and trace-level execution feedback, allowing it to avoid invalid, resource-constrained, or inefficient configurations and adapt its strategy based on observed execution behavior. Moreover, every explored configuration produces a complete CCL-Bench benchmark entry—workload card, trace, and score—so the entire search history is preserved for analysis, comparison, and public submission.

**Framework-specific tuning optima.** Figure 7(a) shows CCL-Search benchmarking two training engines, TorchTitan and Megatron-LM, on Llama-3.1-8B (WL4, 16 Perlmutter GPUs) over 15 iterations across five knobs (TP, DP, PP, micro-batch size, activation checkpointing). The key finding is that each framework’s optimum lies at a different point in configuration space. TorchTitan reaches its best step time of 1.50 s at TP = 1, DP = 4, PP = 4, while Megatron-LM reaches 0.44 s at TP = 4, DP = 1, PP = 4—a $3.4\times$ gap. Applying TorchTitan’s best configuration to Megatron-LM yields 1.3 s, which is 15% faster than TorchTitan but still $3\times$ slower than Megatron-LM’s own optimum. Thus, configuration policies do not transfer across frameworks. An operator who tunes on one engine and assumes the same settings will work on another leaves significant performance on the table.

**Composite objectives.** Figure 7(b) shows CCL-Search optimizing for a composite objective, $Score=w\times T_{0}/T+(1-w)\times N_{0}/N$, which balances step time ($T$) against accelerator count ($N$) relative to a baseline ($T_{0},N_{0}$), with $w=0.5$. This formulation rewards configurations that simultaneously reduce latency and hardware cost. On DeepSeek-V3-16B (WL5), the agent identifies Pareto-optimal configurations that trade off latency against hardware cost, enabling cost-aware infrastructure comparisons. Additional runs in Appendix I confirm CCL-Search’s stability across repeated trials. Since CCL-Search records every trial as a CCL-Bench benchmark entry, the tuning process becomes reproducible. An operator on a different cluster can rerun the same policy, inspect the resulting traces, and verify whether the published optimum transfers to their environment.

**(a)**

**(b)**

Figure 7: CCL-Search results. Bottom panels show explored TP, DP, PP, micro-batch size, and activation-checkpointing choices. Grayed-out boxes indicate failed runs. (a) Step-time objective: CCL-Search reduces step time by up to $8\times$ on TorchTitan and $19\times$ on Megatron-LM within 15 iterations using $Score=-avg\_step\_time$. (b) Composite objective: CCL-Search finds the Pareto-frontier using $Score=w\times{T_{0}}/{T}+(1-w)\times{N_{0}}/{N}$ on Megatron-LM. $T$ is average step time, $N=$ num. XPUs, and $w=0.5$.

**Claim 3: Deploying the same workload on different training engines requires framework-specific tuning. A configuration that is optimal for one framework can be up to $3\times$ slower than the best-found configuration on another.**

## 5 Discussion and Limitations

**Coverage.** CCL-Bench 1.0 covers small-to-medium open-source models on GPU and TPU for training and batch inference. Future versions will add larger models, additional accelerators (_e.g.,_ Trainium), online serving with request-level latency, and accuracy-affecting optimizations (quantization, sparsity, speculative decoding). Exhaustive coverage of the workload–infrastructure cross product is impossible by construction, so CCL-Bench adopts a rolling, theme-driven submission model (_e.g.,_ communication backends, interconnect fabrics, MoE collectives) on top of a workload- and infrastructure-agnostic trace protocol that lets the suite extend without schema changes.

**Tools and plug-ins.** The same trace artifact supports post-hoc metric extension and downstream simulation-based what-if analysis. Building new trace-facing simulator plug-ins, or wiring CCL-Bench into existing performance models, is a natural next step [32].

**Trace storage at scale.** A single multi-rank trace can reach 10 GB, and 500$+$ accelerator runs approach 100 GB. Scaling the leaderboard will require a submission-selection policy that prioritizes diversity across models, platforms, and parallelism, together with compressed or sampled trace formats that preserve the fields the metric tools consume. Additional discussion, including handling of proprietary information in traces, is in Appendix J.

## 6 Conclusion

CCL-Bench is a first step toward trace-based LLM infrastructure evaluation. Originating from a university class project, CCL-Bench has collected over 100 workloads, spanning over 7 model architectures, 7 frameworks, and 3 hardware environments. The benchmarking platform features a community-extensible metric toolkit, a trace-replay pathway to hardware simulators for what-if analysis, and CCL-Search, a benchmarking protocol for automating infrastructure configuration optimization. We provide case studies that demonstrate CCL-Bench surfaces findings that coarser, headline-number benchmarks cannot. We invite the community to contribute matched-workload traces and analysis tools to broaden cross-system and cross-architecture coverage.

## References

[1] R. Adolf, S. Rama, B. Reagen, G. Wei, and D. Brooks (2016) Fathom: reference workloads for modern deep learning methods. In 2016 IEEE International Symposium on Workload Characterization (IISWC), pp. 1–10.
[2] A. Agrawal, N. Kedia, J. Mohan, A. Panwar, N. Kwatra, B. S. Gulavani, R. Ramjee, and A. Tumanov (2024) Vidur: a large-scale simulation framework for llm inference. Proceedings of Machine Learning and Systems 6, pp. 351–366.
[3] AI Hypercomputer (2026) MaxText: A Simple, Performant and Scalable JAX LLM. Note: `https://github.com/AI-Hypercomputer/maxtext`Accessed: 2026-05-05
[4] Amazon Web Services (2026) Amazon web services (aws). Note: `https://aws.amazon.com/`Accessed: 2026-05-06
[5] AMD (2025) Accelerating AI training: how AMD Instinct MI350 Series GPUs delivered breakthrough performance and efficiency in MLPerf Training v5.1. Note: `https://www.amd.com/en/blogs/2025/accelerating-ai-training.html`Accessed 2026-04-26
[6] AMD (2025) Accelerating generative AI: how AMD Instinct GPUs delivered breakthrough efficiency and scalability in MLPerf Inference v5.1. Note: `https://www.amd.com/en/blogs/2025/accelerating-generative-ai-how-instinct-gpus-delivered.html`Accessed 2026-04-26
[7] J. Ansel, E. Yang, H. He, N. Gimelshein, A. Jain, M. Voznesensky, B. Bao, P. Bell, D. Berard, E. Burovski, G. Chauhan, A. Chourdia, W. Constable, A. Desmaison, Z. DeVito, E. Ellison, W. Feng, J. Gong, M. Gschwind, B. Hirsh, S. Huang, K. Kalambarkar, L. Kirsch, M. Lazos, M. Lezcano, Y. Liang, J. Liang, Y. Lu, C. K. Luk, B. Maher, Y. Pan, C. Puhrsch, M. Reso, M. Saroufim, M. Y. Siraichi, H. Suk, M. Suo, P. Tillet, E. Wang, X. Wang, W. Wen, S. Zhang, X. Zhao, K. Zhou, R. Zou, A. Mathews, G. Chanan, P. Wu, and S. Chintala (2024) PyTorch 2: faster machine learning through dynamic python bytecode transformation and graph compilation. In Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2, pp. 929–947. External Links:
[8] Artificial Analysis (2026) LLM Leaderboard: Comparison of over 100 AI Models. Note: `https://artificialanalysis.ai/leaderboards/models`Accessed: 2026-05-05
[9] J. Bang, Y. Choi, M. Kim, Y. Kim, and M. Rhu (2024) vTrain: a simulation framework for evaluating cost-effective and compute-optimal large language model training. In 2024 57th IEEE/ACM International Symposium on Microarchitecture (MICRO), pp. 153–167. External Links:
[10] A. Bansal, D. Stoll, M. Janowski, A. Zela, and F. Hutter (2022) Jahs-bench-201: a foundation for research on joint architecture and hyperparameter search. Advances in Neural Information Processing Systems 35, pp. 38788–38802.
[11] A. Cheng, S. Liu, M. Pan, Z. Li, B. Wang, A. Krentsel, T. Xia, M. Cemri, J. Park, S. Yang, et al. (2025) Barbarians at the gate: how ai is upending systems research. arXiv preprint arXiv:2510.06189.
[12] J. Cho, M. Kim, H. Choi, G. Heo, and J. Park (2024) Llmservingsim: a hw/sw co-simulation infrastructure for llm inference serving at scale. In 2024 IEEE International Symposium on Workload Characterization (IISWC), pp. 15–29.
[13] A. Chowdhery, S. Narang, J. Devlin, M. Bosma, G. Mishra, A. Roberts, P. Barham, H. W. Chung, C. Sutton, S. Gehrmann, et al. (2023) Palm: scaling language modeling with pathways. Journal of machine learning research 24 (240), pp. 1–113.
[14] J. Chung, J. J. Ma, R. Wu, J. Liu, O. J. Kweon, Y. Xia, Z. Wu, and M. Chowdhury (2025) The ml. energy benchmark: toward automated inference energy measurement and optimization. arXiv preprint arXiv:2505.06371.
[15] C. Coleman, D. Narayanan, D. Kang, T. Zhao, J. Zhang, L. Nardi, P. Bailis, K. Olukotun, C. Ré, and M. Zaharia (2017) DAWNBench: an end-to-end deep learning benchmark and competition. In NIPS ML Systems Workshop,
[16] A. Devraj, E. Ding, A. V. Kumar, R. Kleinberg, and R. Singh (2025) Efficient allreduce with stragglers. External Links:
[17] W. Fedus, B. Zoph, and N. Shazeer (2022) Switch transformers: scaling to trillion parameter models with simple and efficient sparsity. Journal of Machine Learning Research 23 (120), pp. 1–39.
[18] X. Fu, Z. Zhang, H. Fan, G. Huang, M. El-Shabani, R. Huang, R. Solanki, F. Wu, R. Diamant, and Y. Wang (2024) Distributed training of large language models on aws trainium. In Proceedings of the 2024 ACM Symposium on Cloud Computing, pp. 961–976.
[19] Google Cloud (2023) Introducing Cloud TPU v5p and AI Hypercomputer. Note: `https://cloud.google.com/blog/products/ai-machine-learning/introducing-cloud-tpu-v5p-and-ai-hypercomputer`Accessed 2026-04-26
[20] Google Cloud (2025) From LLMs to image generation: accelerate inference workloads with AI Hypercomputer. Note: `https://cloud.google.com/blog/products/compute/ai-hypercomputer-inference-updates-for-google-cloud-tpu-and-gpu`Accessed 2026-04-26
[21] Google Cloud (2026) Cloud TPU v6e. Note: `https://cloud.google.com/tpu/docs/v6e`Accessed: 2026-05-06
[22] Google Cloud (2026) Tensor processing units (tpus). Note: `https://cloud.google.com/tpu?hl=en`Accessed: 2026-05-06
[23] S. H. Hashemi, S. A. Jyothi, and R. H. Campbell (2018) TicTac: accelerating distributed deep learning with communication scheduling. arXiv preprint arXiv:1803.03288. External Links:
[24] Hugging Face Optimum Team (2024) LLM-Perf Leaderboard. Note: `https://huggingface.co/spaces/optimum/llm-perf-leaderboard`Accessed: 2026-05-05
[25] C. Hwang, P. Cheng, R. Dathathri, A. Jangda, S. Maleki, M. Musuvathi, O. Saarikivi, A. Shah, Z. Yang, B. Li, C. Rocha, Q. Zhou, M. Ghazimirsaeed, S. Anantharamu, and J. Jose (2026) MSCCL++: rethinking GPU communication abstractions for AI inference. In ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS),
[26] Z. Jia, M. Zaharia, and A. Aiken (2019) Beyond data and model parallelism for deep neural networks. In MLSys,
[27] Y. Jiang, Y. Fu, Y. Huang, P. Nie, Z. Lu, L. Xue, C. He, M. Sit, J. Xue, L. Dong, et al. (2024) MoE-cap: benchmarking cost, accuracy and performance of sparse mixture-of-experts systems. arXiv preprint arXiv:2412.07067.
[28] N. P. Jouppi, G. Kurian, S. Li, P. Ma, R. Nagarajan, L. Nai, N. Patil, S. Subramanian, A. Swing, B. Towles, C. Young, X. Zhou, Z. Zhou, and D. Patterson (2023) TPU v4: an optically reconfigurable supercomputer for machine learning with hardware support for embeddings. In Proceedings of the 50th Annual International Symposium on Computer Architecture, External Links:
[29] J. Kim, W. J. Dally, S. Scott, and D. Abts (2008) Technology-driven, highly-scalable dragonfly topology. ACM SIGARCH Computer Architecture News 36 (3), pp. 77–88.
[30] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, and I. Stoica (2023) Efficient memory management for large language model serving with pagedattention. In Proceedings of the 29th symposium on operating systems principles, pp. 611–626.
[31] C. Li, A. Dakkak, J. Xiong, W. Wei, L. Xu, and W. Hwu (2020) XSP: across-stack profiling and analysis of machine learning models on GPUs. In Proceedings of the 34th IEEE International Parallel and Distributed Processing Symposium (IPDPS), pp. 326–327. External Links:
[32] M. Liang, H. T. Kassa, W. Fu, B. Coutinho, L. Feng, and C. Delimitrou (2025) Lumos: efficient performance modeling and estimation for large-scale llm training. Proceedings of Machine Learning and Systems 7.
[33] W. Liang, T. Liu, L. Wright, W. Constable, A. Gu, C. Huang, I. Zhang, W. Feng, H. Huang, J. Wang, et al. (2024) TorchTitan: one-stop pytorch native solution for production ready llm pre-training. arXiv preprint arXiv:2410.06511.
[34] P. Mattson, C. Cheng, G. Diamos, C. Coleman, P. Micikevicius, D. Patterson, H. Tang, G. Wei, P. Bailis, V. Bittorf, et al. (2020) Mlperf training benchmark. Proceedings of Machine Learning and Systems 2, pp. 336–349.
[35] Meta Platforms, Inc. (2024) Holistic trace analysis. Note: `https://hta.readthedocs.io/en/latest/`Accessed 2026-04-22
[36] Meta (2023) MTIA v1: Meta’s first-generation AI inference accelerator. Note: `https://ai.meta.com/blog/meta-training-inference-accelerator-AI-MTIA/`Accessed: 2026-05-04
[37] X. Miao, Y. Wang, Y. Jiang, C. Shi, X. Nie, H. Zhang, and B. Cui (2023) Galvatron: efficient transformer training over multiple GPUs using automatic parallelism. In VLDB,
[38] Microsoft (2026) Microsoft azure. Note: `https://azure.microsoft.com/en-us`Accessed: 2026-05-06
[39] Microsoft (2026) MSCCL++: a GPU-driven communication stack for scalable AI applications. Note: `https://github.com/microsoft/mscclpp`Accessed 2026-04-26
[40] MLCommons (2026) Chakra. Note: `https://mlcommons.org/working-groups/research/chakra/`Accessed 2026-04-22
[41] D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley, M. Patwary, V. A. Korthikanti, D. Vainbrand, P. Kashinkunti, J. Bernauer, B. Catanzaro, A. Phanishayee, and M. Zaharia (2021) Efficient large-scale language model training on gpu clusters using megatron-lm. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, External Links:
[42] National Energy Research Scientific Computing Center (2026) Perlmutter architecture. Note: `https://docs.nersc.gov/systems/perlmutter/architecture/`Accessed: 2026-05-06
[43] NVIDIA (2023) H100 GPUs Set Standard for Gen AI in Debut MLPerf Benchmark. Note: `https://blogs.nvidia.com/blog/generative-ai-debut-mlperf/`Accessed 2026-04-26
[44] NVIDIA (2025) NVIDIA Blackwell takes pole position in latest MLPerf inference results. Note: `https://blogs.nvidia.com/blog/blackwell-mlperf-inference/`Accessed 2026-04-26
[45] NVIDIA (2025) NVIDIA Blackwell Ultra sets the bar in new MLPerf inference benchmark. Note: `https://blogs.nvidia.com/blog/mlperf-inference-blackwell-ultra/`Accessed 2026-04-26
[46] NVIDIA (2025) NVIDIA wins every MLPerf Training v5.1 benchmark. Note: `https://blogs.nvidia.com/blog/mlperf-training-benchmark-blackwell-ultra/`Accessed 2026-04-26
[47] NVIDIA (2025) Understanding NCCL tuning to accelerate GPU-to-GPU communication. Note: `https://developer.nvidia.com/blog/understanding-nccl-tuning-to-accelerate-gpu-to-gpu-communication/`Accessed 2026-04-26
[48] NVIDIA (2026) NCCL Tests. Note: `https://github.com/NVIDIA/nccl-tests`Accessed 2026-04-26
[49] NVIDIA (2026) NVIDIA collective communication library (NCCL) documentation. Note: `https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/`Accessed: 2026-05-04
[50] NVIDIA (2026) NVIDIA Nsight Systems. Note: `https://docs.nvidia.com/nsight-systems/`Accessed: 2026-05-06
[51] NVIDIA (2026) NVIDIA NVLink and NVLink Switch. Note: `https://www.nvidia.com/en-us/data-center/nvlink/`Accessed: 2026-05-06
[52] OpenXLA Project (2026) Profiling jax computations with xprof. Note: `https://openxla.org/xprof/jax_profiling`Accessed: 2026-05-05
[53] OpenXLA Project (2026) XLA Operation Semantics. Note: `https://openxla.org/xla/operation_semantics`Accessed: 2026-05-06
[54] P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, and R. Bianchini (2024) Splitwise: efficient generative llm inference using phase splitting. In 2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA), pp. 118–132.
[55] PyTorch Foundation (2026) Libkineto readme. Note: `https://github.com/pytorch/kineto/blob/main/libkineto/README.md`Accessed 2026-04-23
[56] PyTorch (2021) Accelerating PyTorch with CUDA Graphs. Note: `https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/`Accessed: 2026-05-05
[57] K. Qian, Y. Xi, J. Cao, J. Gao, Y. Xu, Y. Guan, B. Fu, X. Shi, F. Zhu, R. Miao, et al. (2024) Alibaba hpn: a data center network for large language model training. In Proceedings of the ACM SIGCOMM 2024 Conference, pp. 691–706.
[58] S. Rajbhandari, J. Rasley, O. Ruwase, and Y. He (2020) Zero: memory optimizations toward training trillion parameter models. In SC20: international conference for high performance computing, networking, storage and analysis, pp. 1–16.
[59] S. Rajbhandari, O. Ruwase, J. Rasley, S. Smith, and Y. He (2021) Zero-infinity: breaking the gpu memory wall for extreme scale deep learning. In Proceedings of the international conference for high performance computing, networking, storage and analysis, pp. 1–14.
[60] V. J. Reddi, C. Cheng, D. Kanter, P. Mattson, G. Schmuelling, C. Wu, B. Anderson, M. Breez, et al. (2020) MLPerf inference benchmark. In ISCA,
[61] J. Ren, S. Rajbhandari, R. Y. Aminabadi, O. Ruwase, S. Yang, M. Zhang, D. Li, and Y. He (2021) ZeRO-Offload: democratizing Billion-Scale model training. In 2021 USENIX Annual Technical Conference (USENIX ATC 21), pp. 551–564. External Links:
[62] A. Sabne (2020) Xla: compiling machine learning for peak performance.
[63] SemiAnalysis (2026) InferenceX: inference benchmarking. Note: `https://inferencex.semianalysis.com/inference`Accessed 2026-04-26
[64] SGLang Team (2026) SGLang bench serving guide. Note: `https://github.com/sgl-project/sglang/blob/main/docs/developer_guide/bench_serving.md`Accessed 2026-04-26
[65] SGLang Team (2026) SGLang documentation. Note: `https://docs.sglang.io/`Accessed 2026-04-26
[66] M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro (2019) Megatron-lm: training multi-billion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053.
[67] J. Stojkovic, C. Zhang, Í. Goiri, J. Torrellas, and E. Choukse (2025) Dynamollm: designing llm inference clusters for performance and energy efficiency. In 2025 IEEE International Symposium on High Performance Computer Architecture (HPCA), pp. 1348–1362.
[68] P. Tillet, H. Kung, and D. Cox (2019) Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, pp. 10–19.
[69] UALink Consortium (2026) Ultra Accelerator Link (UALink) 200G 1.0 Specification. Note: `https://ualinkconsortium.org/specification/`Accessed: 2026-05-06
[70] vLLM Project vLLM Bench Latency. Note: `https://docs.vllm.ai/en/stable/cli/bench/latency/`Accessed: 2026-05-05
[71] vLLM Team (2024) vLLM v0.6.0: 2.7x throughput improvement and 5x latency reduction. Note: `https://vllm.ai/blog/perf-update`Accessed 2026-04-26
[72] vLLM Team (2026) vLLM benchmarks. Note: `https://docs.vllm.ai/en/v0.14.1/api/vllm/benchmarks/`Accessed 2026-04-26
[73] X. Wang et al. (2025) SimAI: unifying architecture design and performance tuning for large-scale large language model training with scalability and precision. NSDI.
[74] Y. Wang, G. Wei, and D. Brooks (2020) A systematic methodology for analysis of deep learning hardware and software platforms. Proceedings of Machine Learning and Systems 2, pp. 30–43.
[75] Y. Wang, Y. Chen, Z. Li, X. Kang, Y. Fang, Y. Zhou, Y. Zheng, Z. Tang, X. He, R. Guo, et al. (2025) Burstgpt: a real-world workload dataset to optimize llm serving systems. In Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V. 2, pp. 5831–5841.
[76] W. Won, T. Shi, D. Ajith, S. Sudarshan, A. Ravichandran, and T. Krishna (2023) ASTRA-sim2.0: modeling hierarchical networks and disaggregated systems for large-model training at scale. arXiv preprint arXiv:2303.14006.
[77] H. Zhang, A. Ning, R. B. Prabhakar, and D. Wentzlaff (2024) LLMCompass: enabling efficient hardware design for large language model inference. In 2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA), pp. 1080–1096. External Links:
[78] W. Zhang, W. Wei, L. Xu, L. Jin, and C. Li (2019) Ai matrix: a deep learning benchmark for alibaba data centers. arXiv preprint arXiv:1909.10562.
[79] L. Zheng, Z. Li, H. Zhang, Y. Zhuang, Z. Chen, Y. Huang, Y. Wang, Y. Xu, D. Zhuo, E. P. Xing, J. E. Gonzalez, and I. Stoica (2022) Alpa: automating inter- and intra-operator parallelism for distributed deep learning. In OSDI,
[80] H. Zhu, M. Akrout, B. Zheng, A. Pelegris, A. Jayarajan, A. Phanishayee, B. Schroeder, and G. Pekhimenko (2018) Benchmarking and analyzing deep neural network training. In 2018 IEEE International Symposium on Workload Characterization (IISWC), pp. 88–100.

## Appendix A Trace collection

CCL-Bench accepts two families of trace format, JSON traces and NSYS traces, with JSON traces as the preferred source for general metrics. **Chrome-trace JSON files** (`traceEvents` array) are produced on both GPU (Kineto/CUDA backend) and TPU (XLA backend). We prioritize this format because it is portable across accelerator families, exposes the operator, kernel, communication, rank, stream, and timestamp structure needed by most CCL-Bench metrics.

GPU and TPU Chrome-trace JSON files share the same container format but differ in several aspects of their event schema:

- •

Timestamps. GPU events carry `ts`/`dur` wall-clock timestamps in microseconds (CUDA host clock); TPU events use `device_offset_ps` / `device_duration_ps` in picoseconds (XLA device clock), requiring unit conversion before any cross-platform time comparison.

- •

FLOPs reporting. XLA records `model_flops` directly in trace-event arguments, so the MFU tool can sum device-reported FLOPs; GPU traces carry no equivalent field, so FLOPs must be estimated from the workload-card model architecture.

- •

Step boundaries. GPU traces delimit iterations with `ProfilerStep#N` spans emitted by the PyTorch profiler; TPU traces use `$core.py:331 step` (or equivalent XLA step markers) as iteration boundaries.

- •

Collective naming. GPU collectives appear as NCCL kernel names (_e.g.,_ `ncclAllReduce_…`); TPU collectives appear as XLA HLO category strings (_e.g.,_ `all-reduce`, `all-gather`) attached to device-side events.

- •

Memory-transfer events. GPU traces expose explicit `memcpy`/`memset` CUDA kernel records in separate streams; TPU traces encode DMA as paired `copy-start.$k$` / `copy-done.$k$` async events identified by device-side timestamps.

- •

Stream model. GPU traces interleave events across multiple CUDA streams (compute, communication, memory copy); TPU traces typically present a single device execution timeline per chip, with host annotations on a separate thread.

**NSYS** traces are NVIDIA Nsight Systems SQLite databases exported from `nsys profile`. They provide NVIDIA-specific CUDA, CUPTI, and interconnect details that are useful for hardware-counter metrics, but they are less general across accelerators and are treated as auxiliary evidence when a metric needs information not present in the Torch trace.

JSON trace can be collected with low profiling overhead in routine benchmark runs. To show this, we train a 1.88B test model using tensor parallelism on one machine with Intel Xeon Gold 6438M2 CPU and 2 NVIDIA L40 GPUs, and find that the tracing overhead is only 0.22% (averaged over 6 steps), with a coefficient of variation of 2.67%.

## Appendix B Workload-card and trace schema

Table 2: Workload-card schema fields from the YAML template.

| Role               | Template field                                                                                                  | Example                                                           |
| ------------------ | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| Provenance         | `version`; `description`; `hf_url`; `trace_url`; `contributor`; `contact`                                       | `1`; `https://` `huggingface.co/...`                              |
| Workload model     | `workload.model.phase`; `moe`; `granularity`; `model_family`; `precision`; `epochs`; `iteration`                | `training`; `false`; `model_fwd_bwd_pass`; `llama-3.1-8b`; `bf16` |
| Model architecture | `workload.model.model_arch.num_params`; `num_params_embedding`; `num_layers`; `num_heads`; `head_dim`           | `16380544000`; `28`; `16`; `128`                                  |
| Workload data      | `workload.data.batch_size`; `seq_len`; `input_len`; `output_len`; `dataset`                                     | `4`; `8192`; `1024`; `128`; `c4`                                  |
| Hardware network   | `workload.hardware.network_topo.topology`; `bandwidth_gbps`                                                     | `slingshot`; `[200, 2000]`                                        |
| Hardware XPU       | `workload.hardware.xpu_spec.type`; `model`; `total_count`; `count_per_node`; `workload.hardware.driver_version` | `GPU`; `nvidia_a100`; `16`; `4`; `cuda_12.4`                      |
| Executor framework | `Model-executor.framework.name`; `compiler_tool_selection`                                                      | `torchtitan`; `plain_pytorch`                                     |
| Parallelization    | `Model-executor.model_plan_parallelization.dp_replicate`; `dp_shard`; `tp`; `pp`; `cp`; `ep`; `pp_mb`           | `1`; `2`; `4`; `2`; `1`; `1`; `1`                                 |
| Communication      | `Model-executor.communication_library.name`; `version`; `env`; `Model-executor.protocol_selection`              | `NCCL`; `2.14.3`; `NCCL_IB_QPS...`; `[rocev2, p2p]`               |
| Metric source      | `metric_source.traces`; `metrics_specific_trace`                                                                | `[nsys, json]`; `[memory_trace]`                                  |

## Appendix C Run scripts and trace collection method.

Contributors attach the launch scripts and environment definitions, and run at least five training iterations (steps) per workload in steady state (after 5 initial warm-up iterations that allow CUDA kernels to compile and memory to settle [56]). For inference, contributors first send a small number of warm-up batches so that the serving engine completes CUDA graph capture and KV-cache initialization [70], then collect traces that cover both the prefill pass (prompt processing) and at least 128 steady-state decode steps (autoregressive token generation). The iteration count enters the workload card so downstream analyses can quantify the variance behind a published number. Contributors are not required to perform full workload training or fine-tuning, as CCL-Bench does not collect accuracy metrics.

## Appendix D Metric tool catalog

Each CCL-Bench metric is implemented as a self-contained Python tool under `tools/<metric>/`. The dispatcher (`tools/main.py`) reads the workload card’s `metric_source.traces` field and invokes the appropriate backend for each trace format. Table 3 lists all currently supported metrics.

Table 3: CCL-Bench 1.0 metric catalog. “Dir” indicates whether a higher ($\uparrow$) or lower ($\downarrow$) value is preferred. **P** = PyTorch/Kineto JSON (GPU) or XLA profiler JSON (TPU); **P${}\_{\text{gpu}}$** = GPU-only Kineto; **N** = Nsight Systems SQLite.

| **Metric key**                  | **Label**           | **Unit** | **Dir**      | **Src**               | **Description**                                                                                                                                                                                                |
| ------------------------------- | ------------------- | -------- | ------------ | --------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| _Model execution_               |                     |          |              |                       |                                                                                                                                                                                                                |
| `avg_step_time`                 | Step Time           | s        | $\downarrow$ | P                     | Average wall-clock time per engine iteration (full fwd+bwd for training; decode step for inference).                                                                                                           |
| `mfu`                           | MFU                 | %        | $\uparrow$   | P                     | Model FLOPs Utilization: observed FLOP/s $\div$ (peak FLOP/s $\times$ device count).                                                                                                                           |
| `ttft`                          | TTFT                | s        | $\downarrow$ | P                     | Time to first token: latency of the prefill pass. Inference only.                                                                                                                                              |
| `tpot`                          | TPOT                | s        | $\downarrow$ | P                     | Time per output token: mean decode-step latency after the prefill. Inference only.                                                                                                                             |
| _Compute_                       |                     |          |              |                       |                                                                                                                                                                                                                |
| `mean_sm_coverage`              | SM Coverage         | %        | $\uparrow$   | P${}_{\text{gpu}}$, N | Average SM occupancy across all GPU kernels, weighted by kernel duration.                                                                                                                                      |
| `dominant_kernel_concentration` | Top Kernel          | %        | $\downarrow$ | P, N                  | Fraction of total GPU/TPU time in the single most time-consuming kernel or HLO category.                                                                                                                       |
| `compute_bound_fraction`        | Compute-Bound       | %        | $\uparrow$   | P, N                  | Fraction of GPU time in compute-bound kernels (SM coverage $>$70% and duration $>$10 µs).                                                                                                                      |
| `memory_bound_fraction`         | Memory-Bound        | %        | $\downarrow$ | P, N                  | Fraction of GPU/TPU time in memory-bound kernels (SM coverage $<$50%).                                                                                                                                         |
| `moe_fraction`                  | MoE Fraction        | %        | $\downarrow$ | P${}_{\text{gpu}}$, N | Fraction of GPU time in MoE-specific kernels (expert compute, routing, dispatch/combine).                                                                                                                      |
| _Memory_                        |                     |          |              |                       |                                                                                                                                                                                                                |
| `average_memory_bandwidth`      | Avg Mem BW          | GB/s     | $\uparrow$   | P, N                  | Sustained bandwidth during memory-copy operations (total bytes / total copy duration).                                                                                                                         |
| `memory_transfer_overhead`      | Mem Transfer OH     | %        | $\downarrow$ | P, N                  | Fraction of step time in _exposed_ DMA/memcpy intervals with no concurrent compute. See §D.2.                                                                                                                  |
| _Communication_                 |                     |          |              |                       |                                                                                                                                                                                                                |
| `communication_fraction`        | Comm Fraction       | %        | $\downarrow$ | P, N                  | Fraction of GPU/TPU time in collective-communication kernels (NCCL, XLA collectives).                                                                                                                          |
| `total_communication_time`      | Comm Time           | s        | $\downarrow$ | P, N                  | Average per-step communication time with compute-overlapped intervals subtracted.                                                                                                                              |
| `compute_comm_overlap`          | Overlap             | %        | $\uparrow$   | P, N                  | Fraction of communication time that executes concurrently with compute kernels. See §D.3.                                                                                                                      |
| `load_imbalance_ratio`          | Load Imbalance      | ratio    | $\downarrow$ | P, N                  | Max-to-min GPU active time across ranks; 1.0 = perfectly balanced.                                                                                                                                             |
| `straggler`                     | Straggler           | ratio    | $\downarrow$ | P${}_{\text{gpu}}$    | Straggler delay $(\max{-}\min)/\max$ across ranks per NCCL collective.                                                                                                                                         |
| `bw_allgather`                  | AllGather BW        | GB/s     | $\uparrow$   | P                     | Median effective AllGather bandwidth; algorithm factor $(N{-}1)/N$ applied per group size.                                                                                                                     |
| `bw_allreduce`                  | AllReduce BW        | GB/s     | $\uparrow$   | P                     | Median effective AllReduce bandwidth; algorithm factor $2(N{-}1)/N$ applied per group size.                                                                                                                    |
| `bw_reducescatter`              | ReduceScatter BW    | GB/s     | $\uparrow$   | P                     | Median effective ReduceScatter bandwidth; algorithm factor $(N{-}1)/N$ applied per group size.                                                                                                                 |
| `bw_alltoall`                   | AllToAll BW         | GB/s     | $\uparrow$   | P                     | Median effective AllToAll bandwidth (expert dispatch/combine in MoE).                                                                                                                                          |
| `bw_peertopeer`                 | P2P BW              | %        | $\uparrow$   | N                     | NVLink/PCIe TX utilization during peer-to-peer transfers (pipeline parallelism).                                                                                                                               |
| _Utility_                       |                     |          |              |                       |                                                                                                                                                                                                                |
| `scale_up_bw_utility`           | Scale-Up BW Utility | %        | $\uparrow$   | P                     | Step-time improvement from doubling intra-node (scale-up) bandwidth, via Astra-sim trace-replay simulation. Near 0% = compute-bound or scale-up-insensitive; high = intra-node fabric is on the critical path. |

### D.1 Model FLOPs utilization: calculation

##### Definition.

Model FLOPs Utilization (MFU) reports the fraction of peak accelerator FLOPs used by the model computation:

$$
\text{MFU}=\frac{\text{observed model FLOPs/s}}{\text{peak FLOPs/s across all XPUs}}\times 100. \tag{2}
$$

The tool reads the workload card to obtain the trace type, hardware model, accelerator count, workload phase, sequence length, batch size, and model architecture fields. The denominator is $F_{\text{peak}}\times\texttt{world\_size}$, where $F_{\text{peak}}$ is the per-XPU BF16 peak FLOP/s for the declared hardware model.

##### PyTorch trace backend (GPU JSON).

For PyTorch-profiler JSON traces, the tool estimates the model FLOPs per token from the workload-card model architecture. Let $N_{\text{act}}$ be the active per-token parameter count (or total parameter count if the active count is unavailable), $N_{\text{emb}}$ the embedding parameter count, $L$ the number of layers, $H$ the head dimension, $Q$ the number of attention heads, and $S$ the sequence length. The per-token FLOP estimate is

$$
f_{\text{token}}=\begin{cases}2(N_{\text{act}}-N_{\text{emb}})+4LHQS,&\text{inference},\\
6(N_{\text{act}}-N_{\text{emb}})+12LHQS,&\text{training}.\end{cases} \tag{3}
$$

With batch size $B$ and step time $T_{\text{step}}$,

$$
\text{observed model FLOPs/s}=f_{\text{token}}\times\frac{BS}{T_{\text{step}}}. \tag{4}
$$

##### XLA / TPU trace backend.

For TPU traces, XLA records `model_flops` in trace-event arguments. The tool sums positive `model_flops` values and divides by the unioned active duration of events that carry those FLOPs, yielding active FLOP/s. Because the XLA profiler reports model FLOPs summed across all chips in the run, the denominator is the per-chip peak FLOP/s multiplied by `xpu_spec.total_count`.

### D.2 Memory transfer overhead: derivation

##### Definition.

The memory transfer overhead reports the fraction of execution time spent in _exposed_ memory copies — transfers that execute while no compute kernel is running concurrently. Transfers that are pipelined with compute add no wall-time overhead and are therefore excluded. Concurrent transfers are unioned before subtraction so that overlapping copies are not double-counted.

Let $\mathrm{union}(S)$ denote the total duration of the interval union of a set of intervals $S$, and let $\mathrm{pure}(\mathcal{M},\mathcal{C})=\mathrm{union}(\mathcal{M})\setminus\mathrm{union}(\mathcal{C})$ denote the DMA time with no concurrent compute.

##### GPU / NSYS backend.

Let $\mathcal{M}$ be all CUDA memcpy records from the CUPTI `CUPTI_ACTIVITY_KIND_MEMCPY` table and $\mathcal{K}$ all GPU kernel records from `CUPTI_ACTIVITY_KIND_KERNEL`.

$$
\text{Mem-OH}_{\text{nsys}}=\frac{\mathrm{pure}(\mathcal{M},\,\mathcal{K})}{T_{\text{trace}}}\times 100, \tag{5}
$$

where $T_{\text{trace}}$ is the wall-clock span from the earliest to the latest activity across $\mathcal{M}\cup\mathcal{K}$.

##### PyTorch trace backend (GPU and TPU).

Both GPU (Kineto/CUDA) and TPU (XLA) produce Chrome-trace JSON files and share the same algorithmic structure. For each trace file $r$, let $\mathcal{M}_{r}$ be the set of memory-transfer intervals and $\mathcal{C}_{r}$ the compute intervals; the metric is

$$
\text{Mem-OH}_{\text{torch}}=\frac{\displaystyle\sum_{r}\mathrm{pure}(\mathcal{M}_{r},\,\mathcal{C}_{r})}{\displaystyle\sum_{r}T_{r}}\times 100. \tag{6}
$$

Summing per-file numerators and denominators avoids mixing device clocks across ranks or chips. The two architectures differ only in how $\mathcal{M}_{r}$, $\mathcal{C}_{r}$, and $T_{r}$ are extracted from the trace:

_GPU (Kineto)._ Events are complete intervals (`ph`=`"X"`) with `ts` (start, µs) and `dur` (duration, µs). $\mathcal{M}_{r}$ contains kernel events whose name matches copy-like patterns (*e.g.,* `memcpy`, `memset`, `copy_kernel`, `dma`). $\mathcal{C}_{r}$ contains all remaining non-communication kernels. $T_{r}$ is the kernel-activity span $[\min ts,\,\max(ts+dur)]$ for rank $r$.

_TPU (XLA)._ Device-side ops are annotated with `device_offset_ps` (device clock start, ps) and `device_duration_ps` (duration, ps). $\mathcal{M}_{r}$ is built from async `copy-start.$k$` / `copy-done.$k$` event pairs using their `device_offset_ps` timestamps as interval endpoints. $\mathcal{C}_{r}$ contains leaf XLA compute ops (events with both `device_offset_ps` and `device_duration_ps`), excluding high-level `jit_*` container spans that encompass entire model sub-graphs and `dependency-wait` synchronization barriers. $T_{r}=T_{\text{step}}\times 10^{6}$ converts the total `$core.py:331 step` duration (µs) to picoseconds. Because XLA aggressively pipelines DMA with compute, the non-overlapped fraction is typically near 0 % for well-optimized workloads.

### D.3 Compute-communication overlap: derivation

##### Definition.

The compute-communication overlap reports the fraction of collective-communication time that runs concurrently with compute kernels. Let $\mathcal{K}_{\text{comm}}$ and $\mathcal{K}_{\text{comp}}$ be the sets of communication and compute kernel intervals within a step window, and let $\mathrm{union}(S)$ denote the total duration of the merged interval union of set $S$. The per-step overlap ratio is

$$
\text{Overlap}=\frac{\mathrm{union}(\mathcal{K}_{\text{comm}})\cap\mathrm{union}(\mathcal{K}_{\text{comp}})}{\mathrm{union}(\mathcal{K}_{\text{comm}})}\times 100. \tag{7}
$$

Communication kernels are identified by matching kernel names against NCCL and XLA collective patterns (_e.g.,_ `ncclAllReduce`, `all-gather`); all remaining GPU/TPU kernels are treated as compute. The final metric averages the per-step ratio across inner steps (first and last steps excluded to avoid warm-up and cool-down skew) and then across ranks.

##### GPU JSON backend.

Within each step window, GPU kernel events (`ph`=`"X"`, `cat`=`"kernel"`) are split into $\mathcal{K}_{\text{comm}}$ and $\mathcal{K}_{\text{comp}}$ by name, each set is interval-merged, and the intersection is computed. Overlap is then averaged over inner steps per rank and across ranks.

##### XLA / TPU backend.

Comm events are matched with a strict regex that _excludes_ `broadcast`, which in XLA HLO denotes a local data-layout operation rather than a network collective. Compute events are identified by XLA HLO category keywords (`dot`, `convolution`, `gemm`, `fusion`, `custom-call`).

##### Nsight Systems backend.

All GPU kernel intervals are read from `CUPTI_ACTIVITY_KIND_KERNEL`. Because NVTX step ranges are not always present in NSYS traces, the metric is computed globally over the full trace rather than per step. Intervals are partitioned per device before merging to avoid falsely counting simultaneous per-device communication as overlap.

## Appendix E CCL-Bench user interface

Figure 8: CCL-Bench user interface. The interface provides a dashboard for performance ranking, workload comparison, and trace upload.

## Appendix F Selected workloads

Table 4: Selected workload suite for CCL-Bench 1.0.

| ID  | Model            | Phase     | Batch | Sequence/input length |
| --- | ---------------- | --------- | ----- | --------------------- |
| WL1 | Qwen3-4B         | Inference | 128   | 1024 input            |
| WL2 | Llama-3.1-8B     | Inference | 128   | 1024 input            |
| WL3 | DeepSeek-MoE-16B | Inference | 128   | 1024 input            |
| WL4 | Llama-3.1-8B     | Training  | 4     | 512 sequence          |
| WL5 | DeepSeek-V3-16B  | Training  | 8     | 1024 sequence         |
| WL6 | DeepSeek-V3-16B  | Training  | 64    | 2048 sequence         |
| WL7 | DeepSeek-V3-236B | Training  | 64    | 1024 sequence         |

## Appendix G Extended cross-system and cross-architecture study

### G.1 Pairwise cross-system examples

Figure 9 compares NCCL and MSCCL++ on matched Perlmutter A100 vLLM inference runs. MSCCL++ lowers communication fraction for Qwen3-4B (WL1, TP4) from 49.5% to 46.5% and for DeepSeek-MoE-16B (WL3, TP4/EP4) from 53.7% to 46.4%. The latency effect is workload-dependent: TPOT improves for WL1 (43.6 ms to 42.9 ms) and WL3 (81.2 ms to 76.0 ms), but regresses for Llama-3.1-8B (WL2) from 36.6 ms to 38.4 ms.

Figure 9: Example cross-system comparisons on Qwen3-4B (WL1), Llama-3.1-8B (WL2), and DeepSeek-MoE-16B (WL3). Each pair holds workload, hardware, framework, TP/EP degree, and accelerator count fixed while varying the communication stack.

Figure 10 compares vLLM and SGLang on A100s while keeping communication backend, parallelism, and other configuration fixed. vLLM is faster on WL1 and WL2, while SGLang is faster on WL3 and also lowers WL3 communication fraction (38.8% vs. 53.7%). The CCL-Bench secondary metrics reveal the mechanism behind each case.

**Dense inference (WL1/WL2): vLLM faster due to higher compute efficiency.** For Qwen3-4B and Llama-3.1-8B, the dominant collective is AllReduce after each attention and MLP layer. vLLM achieves substantially higher MFU than SGLang on both workloads (WL1: 17.1% vs. 8.6%; WL2: 28.4% vs. 15.5%), while communication fraction is similar across frameworks (WL1: 49.5% vs. 53.1%; WL2: 37.0% vs. 41.3%). The communication bottleneck is identical. The gap comes from vLLM’s more efficient compute kernels, reflecting more aggressive CUDA graph capture and attention kernel tuning.

**MoE inference (WL3): SGLang faster due to more efficient AllToAll.** For DeepSeek-MoE-16B (EP4, TP4), the bottleneck shifts to AllToAll for expert token dispatch and combine. vLLM exposes 53.7% of step time as pure communication. SGLang cuts exposed communication to 38.8%—a 15 percentage point reduction—through a more efficient AllToAll implementation, improving wall time (76.1 ms vs. 81.2 ms).

Figure 10: Example cross-system comparisons on Qwen3-4B (WL1), Llama-3.1-8B (WL2), and DeepSeek-MoE-16B (WL3). Each pair holds workload, hardware, communication stack, TP/EP degree, and accelerator count fixed while varying the framework.

Figure 11 reports the TPU-only tensor-parallel sweep: for Llama-3.1-8B batch-128/input-1024 inference, moving from TP1 to TP4 reduces average step time from 222 ms to 85 ms while increasing communication fraction from effectively zero to 19.3%. TP8 raises the communication fraction to 26.9% and regresses step time to 98 ms.

Figure 11: Supplementary TPU v6e tensor-parallel sweep for Llama-3.1-8B batch-128/input-1024 inference.

### G.2 GPU vs. TPU: A Cross-Architecture Overview

Figure 12 provides a holistic, architecture-level view of A100 GPU (Perlmutter/Slingshot) versus TPU v6e (Torus) across five representative workloads (WL1–WL3 inference, WL4–WL5 training), averaging over all CCL-Bench leaderboard entries that fall within each workload task. The four panels compare step time, MFU, CPU-chip memory bandwidth, and communication fraction for the same workload tasks across the two platforms.

**Compute utilization.** TPU v6e achieves higher MFU than A100 on all five workloads: $2.1\times$ higher for WL1 (36.3% vs. 16.9%), $1.5\times$ for WL2 (41.1% vs. 27.7%), $4.3\times$ for WL3 (22.6% vs. 5.2%), $10.4\times$ for WL4 (50.9% vs. 4.9%), and $1.6\times$ for WL5 (7.8% vs. 4.9%). For training (WL4/WL5), GPU MFU is suppressed by higher communication overhead from the scale-out network.

**Step time.** TPU v6e achieves $2.0\times$ lower step time on WL1 and WL2 inference: 23 ms vs. 46 ms on WL1 and 21 ms vs. 43 ms on WL2, consistent with its higher MFU. For WL3, TPU reports a higher average step time (1.09 s vs. 0.12 s) despite higher MFU. For training, TPU is $3.0\times$ faster on WL4 and $39.9\times$ faster on WL5, reflecting the GPU’s larger communication fraction on these workloads.

**CPU-chip memory-transfer bandwidth.** GPU training entries (WL4/WL5) show much higher CPU-chip transfer bandwidth (240–484 GB/s) than TPU (45–140 GB/s), reflecting larger host-device transfer volume in the recorded multi-GPU training traces. For inference, CPU-chip bandwidth is closer across architectures: 12.5 vs. 16.2 GB/s on WL1, 10.8 vs. 21.3 GB/s on WL2, and 14.6 vs. 40.2 GB/s on WL3.

**Communication fraction.** GPU entries spend a larger fraction of traced time in communication on every workload shown: 37.9% vs. 14.7% on WL1, 36.4% vs. 15.7% on WL2, 36.4% vs. 0.9% on WL3, 35.2% vs. 16.9% on WL4, and 93.1% vs. 2.0% on WL5.

Figure 12: GPU vs. TPU holistic comparison across WL1–WL5. Each bar is the average over all CCL-Bench entries for that workload task and hardware platform.

## Appendix H Additional result from trace-based simulation

Figure 13: Cluster architecture sweep for WL7 (TP=4, PP=8, DP=8, EP=32) DeepSeek-V3-236B, varying scale-up domain size, scale-up bandwidth, and scale-out bandwidth together. The scale-up (SU) topology is fully-connected. The scale-out (SO) topology is switch-based.

We apply the simulation pipeline to the largest trace we collected, DeepSeek-V3-236B (WL7) on 256 GPUs, to understand the workload behavior under different network conditions. Figure 13 shows that having additional network resources (scale-up domain size, scale-up bandwidth, and scale-out bandwidth) has a diminishing effect in increasing the overlapped portion of communication (hidden by compute). This calls for the importance of reducing network latency in different infrastructure layers: framework collective operation scheduling, collective library algorithm, RDMA protocol, XPU-NIC architecture, and network fabric design.

## Appendix I CCL-Search additional details

CCL-Search uses claude-opus-4-6 via the Anthropic Messages API that forces the model to submit a `generate_config` Python policy via a structured tool-use call each iteration. The system prompt and full execution history (configs, scores, errors) are passed as user-turn context on every iteration. In our experiment, the average LLM policy-synthesis time is around 33s per iteration.

Figure 15 shows CCL-Search’s support for composite objectives: using $Score=w\times T_{0}/T+(1-w)\times N_{0}/N$, the benchmark finds configurations that balance step time against XPU count for WL4 Llama-3.1-8B workload task, complementing the result for WL5 DeepSeek-V3-16B (Figure 7(b)). Figure 15 shows another configuration searching of WL5 workload, using a different seed policy (TP=4, DP=1, PP=3, EP=1, microbatch size=4, no activation checkpointing) from the experiment in Figure 7(b) (TP=4, DP=4, PP=1, EP=4, microbatch size=2, activation checkpointing). The final policies only differ in micro-batch sizes.

Figure 14: Composite objective: $Score=w\times T_{0}/T+(1-w)\times N_{0}/N$. WL4 Llama-3.1-8B on Perlmutter. $w=0.5$

Figure 15: Composite objective: $Score=w\times T_{0}/T+(1-w)\times N_{0}/N$. WL5 DeepSeek-V3-16B on Perlmutter. This run uses a different seed policy compared to Figure 7(b). $w=0.5$

**Optimizer prompt.** The system prompt used in CCL-Search configuration optimization agent is listed below.

⬇

`You``are``a``configuration``optimization``agent``for``LLM``infrastructure``(``CCL``-``Bench``).`

`Your``goal``:``write``and``iteratively``refine``a``Python``function``‘``generate_config``‘``that``maps`

`workload``cards``and``environment``descriptors``to``configuration``key``-``value``pairs``optimizing`

`the``user``-``defined``performance``objective``.`

`##``Function``signature`

`‘‘‘``python`

`def``generate_config``(``workload``:``dict``,``environment``:``dict``)``->``dict``:`

`"""`

`Args``:`

`workload``:``Workload``card``fields``--``model_family``,``phase``,``batch_size``,``seq_len``,`

`num_heads``,``num_layers``,``precision``,``moe``(``bool``),``config_space``(``list`

`of``tunable``dimensions``with``valid``choices``),``run_script``,``trace_dir``.`

`environment``:``Hardware``/``software``descriptor``--``gpu_model``,``gpu_memory_gb``,`

`total_gpus``,``gpus_per_node``,``intra``/``inter_node_bandwidth_gbps``,`

`framework``,``framework_version``.`

`Returns``:`

`dict``of``configuration``key``-``value``pairs``matching``config_space``keys``,``e``.``g``.:`

`{"``tp``":``4,``"``dp``":``8,``"``pp``":``1,``"``micro_batch_size``":``4,``"``activation_checkpointing``":``True``}`

`"""`

`‘‘‘`

`##``Context``you``receive`

`-``The``current``‘``generate_config``‘``source``policy``.`

`-``Full``execution``history``:``every``config``tried``,``its``measured``metrics``,``and``its``score``.`

`Use``this``to``understand``what``worked``,``what``failed``,``and``why``.`

`-``A``summary``table``of``all``runs``with``scores``.`

`##``Workflow`

`1.``Analyse``the``history``--``which``configs``performed``best``,``which``failed``and``why``.`

`2.``Submit``an``improved``‘``generate_config``‘``via``‘``submit_config``‘.`

`3.``The``new``function``is``executed``immediately``;``results``appear``next``iteration``.`

`##``Scoring`

`score``=``weighted``sum``of``CCL``-``Bench``metrics``(``lower``is``better``when``‘``minimize``‘).`

`Priority``1``--``fix``errors``/``timeouts``.``Priority``2``--``improve``the``score``.`

`##``Design``guidance``for``adaptive``policies`

`Write``general``,``model``-``aware``,``environment``-``aware``logic``--``NOT``a``fixed``config``dict``.``The``policy``should``reason`

`about``the``workload``and``hardware``to``pick``the``right``parallelism``strategy``:`

`###``Key``workload``fields``to``use``:`

`-``‘``workload``["``model_family``"]‘``--``model``name``(``e``.``g``.,``"``llama``-3.1-8``b``",``"``deepseek``-``v2``-``lite``")`

`-``‘``workload``["``moe``"]‘``--``True``if``Mixture``-``of``-``Experts``model`

`-``‘``workload``["``num_layers``"]‘``--``number``of``transformer``layers``(``affects``PP``choices``)`

`-``‘``workload``["``num_params``"]‘``--``total``parameter``count``(``affects``memory``requirements``)`

`-``‘``workload``["``batch_size``"]‘``--``global``batch``size`

`-``‘``workload``["``seq_len``"]‘``--``sequence``length`

`-``‘``workload``["``config_space``"]‘``--``list``of``tunable``dimensions``with``valid``choices`

`###``Key``environment``fields``to``use``:`

`-``‘``environment``["``gpu_memory_gb``"]‘``--``GPU``memory``(``e``.``g``.,``40``for``A100``-40``GB``)`

`-``‘``environment``["``total_gpus``"]‘``--``total``GPUs``available`

`-``‘``environment``["``gpus_per_node``"]‘``--``GPUs``per``node``(``e``.``g``.,``4)`

`-``‘``environment``["``inter_node_bandwidth_gbps``"]‘``--``inter``-``node``bandwidth``(``affects``TP``/``DP``/``EP``tradeoffs``)`

`###``Parallelism``reasoning``principles``:`

`1.``**``TP``(``tensor``parallelism``):**``Keep``TP``within``a``node``(``tp``<=``gpus_per_node``).``Higher``TP`

`reduces``per``-``GPU``memory``but``adds``allreduce``communication``.``On``slow``interconnects``,`

`minimize``cross``-``node``TP``.`

`2.``**``PP``(``pipeline``parallelism``):**``PP``must``divide``num_layers``evenly``.``PP``adds``pipeline`

`bubble``overhead``proportional``to``(``PP``-1)/``num_microbatches``.``Use``PP``to``reduce``memory`

`when``TP``alone``isn``’``t``enough``.`

`3.``**``DP``(``data``parallelism``):**``Scales``throughput``but``adds``allreduce``for``gradients``.`

`On``slow``interconnects``,``DP``across``nodes``is``expensive``.`

`4.``**``EP``(``expert``parallelism``,``MoE``only``):**``EP``must``divide``num_experts``and``dp``.`

`Distributes``experts``across``GPUs``.``More``EP``=``less``per``-``GPU``expert``memory``but``more`

`alltoall``communication``for``token``routing``.``On``slow``interconnects``,``alltoall``is`

`very``expensive``.`

`5.``**``Memory``estimation``:**``Total``training``memory``per``GPU``$\approx$`

`(``num_params``$\times$``12``bytes``)``/``(``tp``$\times$``pp``)``+``activation_memory``.`

`Must``fit``in``gpu_memory_gb``.``Use``activation_checkpointing``=``True``if``tight``.`

`6.``**``micro_batch_size``:**``Larger``=``better``GPU``utilization``but``more``activation``memory``.`

`Start``with``1,``try``2,``then``4.``If``OOM``,``reduce``.`

`7.``**``tp``$\times$``dp``$\times$``pp``**``does``NOT``need``to``equal``total_gpus``.``Using``fewer``GPUs``can``be`

`more``efficient``if``the``model``fits``.`

`###``MoE``-``specific``guidance``:`

`-``MoE``models``have``sparse``experts``--``only``a``subset``are``active``per``token`

`-``EP``distributes``experts``across``GPUs``,``reducing``memory``but``adding``alltoall``communication`

`-``On``slow``interconnects``(<``100``Gbps``),``alltoall``for``expert``routing``dominates``step``time`

`-``EP``should``divide``both``num_experts``and``dp`

`-``With``EP``,``allgather``/``reducescatter``for``FSDP``parameter``sync``can``dominate``--``check``if`

`reducing``DP``or``increasing``EP``helps`

`###``Example``adaptive``policy``structure``:`

`‘‘‘``python`

`def``generate_config``(``workload``,``environment``):`

`gpu_mem``=``environment``.``get``("``gpu_memory_gb``",``40)`

`gpus_per_node``=``environment``.``get``("``gpus_per_node``",``4)`

`total_gpus``=``environment``.``get``("``total_gpus``",``16)`

`is_moe``=``workload``.``get``("``moe``",``False``)`

`num_layers``=``workload``.``get``("``num_layers``",``32)`

`#``Parse``config``space``for``valid``choices`

`config_space``=``{``d``["``key``"]:``d``["``choices``"]``for``d``in``workload``.``get``("``config_space``",``[])}`

`#``Start``with``TP``fitting``within``a``node`

`tp``=``min``(``gpus_per_node``,``max``(``config_space``.``get``("``tp``",``[1])))`

`#``Estimate``memory``and``adjust``parallelism`

`#``...``model``-``specific``logic``...`

`return``{"``tp``":``tp``,``"``dp``":``dp``,``"``pp``":``pp``,``...}`

`‘‘‘`

`##``Important``constraints`

`-``Each``entry``in``config_space``is``a``dict``:``‘{"``key``":``"``tp``",``"``type``":``"``int``",``"``choices``":``[1,2,4],``"``description``":``"..."}‘.`

`Always``use``‘``dim``["``key``"]‘``(``not``‘``dim``["``name``"]‘)``to``get``the``dimension``name``.`

`-``Each``iteration``should``incorporate``lessons``learned``from``the``history``.`

`-``You``MUST``call``‘``submit_config``‘``exactly``once``per``iteration``.`

## Appendix J Broader Impacts

By providing a shared, reproducible substrate for benchmarking training and inference systems, CCL-Bench lowers the barrier for academic researchers, hardware vendors, and software developers to compare infrastructure choices in a rigorous and transparent way. This can accelerate progress on efficiency, reduce duplicated evaluation effort across organizations, and surface bottlenecks that headline-number benchmarks obscure. This democratizing effect is particularly valuable for academic groups and smaller companies that cannot reproduce the scale of large cloud providers.

A notable limitation is that traces can contain sensitive information. Profiling data of open-sourced models may reveal cluster topology, operator sequences, or configuration choices that organizations consider proprietary information. As a result, some contributors may be unwilling or legally unable to share raw traces publicly. CCL-Bench can partially address this by supporting _metric-only_ submissions, where a contributor runs the analysis toolkit locally and submits only the computed metric values without the underlying trace. However, metric-only submissions sacrifice the auditability guarantee that a trace provides, so the community must balance openness against sensitivity on a case-by-case basis. Establishing clearer norms and tooling for trace anonymization (e.g., operator-name redaction, timing perturbation) remains an open problem that we hope future work will address.

CCL-Bench does not train models, generate content, or interact with end users, so it does not raise the risks associated with generative AI misuse.
