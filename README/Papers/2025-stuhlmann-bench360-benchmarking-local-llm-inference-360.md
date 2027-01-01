# Bench360: Benchmarking Local LLM Inference from 360 Degrees

> **Paper metadata**
>
> - **Authors:** Linus Stuhlmann, Mauricio Fadel Argerich, Jonathan Fürst
> - **Published:** 2025-11-12
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2511.16682v2`
> - **Source URL:** https://arxiv.org/abs/2511.16682v2
> - **Edition:** arxiv:2511.16682v2
> - **Ingest source:** `README/Papers/pdfs/2025-stuhlmann-bench360-benchmarking-local-llm-inference-360.pdf`
> - **PDF SHA-256:** `9142f215328ad8b3a4a054f9de4ca4869b6eafed6f42963a794541534b44cdef`
> - **HTML SHA-256:** `8df423a0f3e5220ab4662cd960a6efa3c31aab7bec3d3e53b65f34d98fab2c7e`
> - **Evidence Digest:** `8c94f710f1d0b35cc790ea674a3aab9f076b79d7da61ad36e669518023c70bc7`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization](./2025-chung-ml-energy-benchmark-toward-automated-inference.md) — cited in references (arXiv:2505.06371)
- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [MLPerf Inference Benchmark](./2020-reddi-mlperf-inference-benchmark.md) — cited in references (arXiv:1911.02549)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (arXiv:2312.07104)
- **Papers:** [Reproducible LLM Inference Benchmarking: A Sequential Isolation Protocol for Regression Testing](./2026-olympio-reproducible-llm-inference-benchmarking-sequential-isolatio.md) — cites this paper (arXiv:2511.16682)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Running LLMs locally has become increasingly common, but users face a complex design space across models, quantization levels, inference engines, and serving scenarios. Existing inference benchmarks are fragmented and focus on isolated goals, offering little guidance for practical deployments. We present Bench360, a framework for evaluating local LLM inference across tasks, usage patterns, and system metrics in one place. Bench360 supports custom tasks, integrates multiple inference engines and quantization formats, and reports both task quality and system behavior (latency, throughput, energy, startup time). We demonstrate it on four NLP tasks across three GPUs and four engines, showing how design choices shape efficiency and output quality. Results confirm that tradeoffs are substantial and configuration choices depend on specific workloads and constraints. There is no universal best option, underscoring the need for comprehensive, deployment-oriented benchmarks.

## 1 Introduction

Recent advances in quantization techniques (e.g., BitsAndBytes Dettmers et al. 2022; Dettmers et al. 2023 AutoAWQ Lin et al. 2023, GPTQ Frantar et al. 2022), lightweight model architectures (e.g., Llama Touvron et al. 2023, Gemma Team et al. 2024, Qwen Yang et al. 2024a and Mistral Jiang et al. 2023), and inference frameworks (e.g., `HuggingFace TGI Face 2025, vLLM Kwon et al. 2023a, SGLang Zheng et al. 2024b, LMDeploy Contributors 2023; Zhang et al. 2025`) have made local LLM deployments feasible for _various tasks_ across _different deployment scenarios_. Besides task-specific functional quality metrics (e.g., accuracy, F1), local LLM deployments have varied non-functional requirements related to system performance (e.g., latency/throughput) and resource usage (e.g. energy). All this constitutes a complex _LLM inference design space_ in which users deploying local models face a critical question: _Which combination of model, quantization, and inference framework offers the best trade-off between computing cost, energy consumption, and output quality for my specific task and deployment scenario?_

While users can manually implement specific configurations and iteratively find a working solution through trial and error, this requires considerable time and effort and can still miss the best configuration. Users need to monitor relevant system performance and resource metrics alongside task-specific metrics like accuracy. What is missing is a benchmarking framework that allows them to: (1) select a set of potentially promising LLMs; (2) define the task with relevant task-specific metrics; (3) define their specific workload scenario; and (4) choose inference engines to evaluate. This framework should provide standardized evaluation across configurations and deliver comprehensive performance data to help users identify suitable configurations for their specific requirements. This is exactly what we propose with _Bench360—Benchmarking Local LLM Inference from 360°_: `https://github.com/slinusc/bench360`. Our framework systematically evaluates configurations across models, inference engines, quantization schemes, and deployment scenarios, providing users with actionable insights to make informed deployment decisions rather than relying on costly trial-and-error approaches.

While many benchmarks have been presented to evaluate large language models—such as MLPerf Inference Reddi et al. 2019, Holistic Evaluation of Language Models (HELM) Liang et al. 2023, and the HuggingFace Open LLM Leaderboard Beeching et al. 2023—most of them focus on cloud-scale deployment, model accuracy, or leaderboard-style comparison. They often lack support for key deployment metrics such as energy efficiency, cold start and latency—all of which are critical for realistic on-premise deployment in constrained environments. Furthermore, many existing benchmarks are tightly coupled to specific APIs or evaluation scenarios, limiting their adaptability (see Section 2 for a detailed discussion).

In contrast, Bench360 is tailored to the underexplored but increasingly important setting of local LLM deployment for specific tasks, emphasizing supporting practical deployment issues. Overall, Bench360 provides the following key features:

- •

**System and Task Metrics.** Bench360 combines system and task-specific metrics in one single framework. We integrate not only common efficiency metrics, including latency, throughput, memory usage, cold-start behavior, concurrency resilience and energy consumption, but also task-specific quality metrics (e.g., accuracy, F1, ROUGE) that users can define freely. _This enables the selection of a configuration based on individual trade-offs._

- •

**Multiple Inference Frameworks and Quantizations.** Bench360 supports multiple LLM model families, quantization schemes, and inference frameworks, enabling a direct comparison across popular frameworks such as `HuggingFace TGI, vLLM, SGLang, or LMDeploy`. _This enables users to find the best combination of model architecture, quantization and inference framework._

- •

**Custom Task and Inference Scenario Definition.** Bench360 comes with plug-and-play support for new tasks and model configurations, designed to enable reproducible experiments and continuous benchmarking. _This allows users to run Bench360 not only for pre-defined tasks, but lets them easily define and benchmark their own._

## 2 Related Work

Table 1: Overview of core capabilities in LLM benchmarks compared to Bench360

| **Benchmark**                                  | **Local** | **Supported System Metrics**          |                                              |                                                     | **Custom Benchmark Definition** |                  |               |
| ---------------------------------------------- | --------- | ------------------------------------- | -------------------------------------------- | --------------------------------------------------- | ------------------------------- | ---------------- | ------------- |
|                                                |           | **Performance**                       | **Resources**                                | **Deployment**                                      | **Tasks**                       | **Quantization** | **Scenarios** |
| Open LLM Lead. Beeching et al. 2023            | ✗         | ✗                                     | CO2 emissions                                | ✗                                                   | ✗                               | ✗                | ✗             |
| Edge LLM Lead. Arnav Chavan 2024               | ✓         | Latency                               | Model size                                   | ✗                                                   | ✗                               | ✗                | ✗             |
| LLMPerf Contributors 2024                      | ✗         | Latency                               | Energy                                       | ✗                                                   | ✗                               | ✗                | ✗             |
| Vidur-Bench Agrawal et al. 2024                | ✓         | Latency, TPS, Memory usage            | MFU, KV Cache Util.                          | ✗                                                   | ✗                               | ✓                | ✗             |
| MLPerf Inference Tschand et al. 2024           | ✓         | Latency, TPS                          | Energy                                       | ✗                                                   | ✗                               | ✓                | ✓             |
| LLM-Inference-Bench Chitty-Venkata et al. 2024 | ✓         | Latency                               | Energy                                       | ✗                                                   | ✓                               | ✓                | ✗             |
| ML.ENERGY Chung et al. 2025                    | ✓         | Latency                               | Energy                                       | ✗                                                   | ✗                               | ✗                | ✗             |
| **Bench360 (ours)**                            | ✓         | Latency, Peak Memory usage, GPU util. | Energy, Cost per query, Model size, Overhead | Cold start time, OOM resil., Multi-user-concurrency | ✓                               | ✓                | ✓             |

The widespread adoption of LLMs has led to a growing interest in benchmarking their inference performance. LLMeBench Dalvi et al. 2023 enables the evaluation of the accuracy of LLMs on different NLP tasks, but does not provide any efficiency metrics. The Open LLM Leaderboard Beeching et al. 2023 by Hugging Face focuses on evaluating the task-specific accuracy of models, but only reports the estimated carbon emissions during their evaluation. The Edge LLM Leaderboard Arnav Chavan 2024 further includes system metrics such as time-to-first-token (TTFT) and inter-token-latency. LLMPerf Contributors 2024 evaluates the output quality via correctness and system metrics via a load test, but does not evaluate local deployments, only LLM APIs. Vidur-Bench Agrawal et al. 2024 is an LLM benchmark for evaluating the performance of LLMs through workload patterns (tasks), scheduling, batching, and routing policies, and serving frameworks. Vidur-Bench is part of an LLM simulation framework, and new models require several steps that make it not easy to evaluate and compare multiple LLMs. _Notably, all above benchmarks do not measure the energy consumption of LLMs._ MLPerf Mattson et al. 2020, a joint effort between academia and industry, develops a benchmark suite to evaluate the training and inference efficiency, as well as the quality, safety and energy of ML systems. MLPerf includes various benchmarks for training and inference in different domains (e.g, language, computer vision, and recommender systems). Reference implementations are provided for multiple models in four different scenarios (single stream, multiple stream, server, and offline). Unlike the previous benchmarks, MLPerf considers energy consumption through the MLPerf Power workgroup that measures energy consumption while running the MLPerf benchmarks through the use of a physical power meter—currently, software measurements are not accepted for submission Tschand et al. 2024. LLM-Inference-Bench Chitty-Venkata et al. 2024 is designed to evaluate the inference performance of LLMs in the Llama family and derivatives, such as Gemma, and Qwen, across multiple frameworks and hardware. However, LLM-Inference-Bench is task-agnostic, using only perplexity to evaluate the quality of LLMs, which is not a sufficient metric to approximate task-specific metrics Nimah et al. 2023. Last, ML.ENERGY Chung et al. 2025 addresses the automated energy optimization for large-scale LLM inference, focusing on Pareto-frontier-based configuration tuning for high-end data center GPUs. In contrast to these system-oriented benchmarks, Bench360 streamlines the evaluation of LLMs across tasks and scenarios on a given deployment environment. Table 1 summarizes the differences of Bench360 compared to existing works. _Compared to all existing works we cover the entire local deployment stack including a wide range of system metrics and customizability of task, quantization and scenario._

## 3 Bench360—Benchmarking Local LLMs from 360°

Bench360 comprises four components: (1) a **task engine** that standardizes input/output for tasks such as summarization, QA, and Text-to-SQL; (2) a **workload controller** that simulates usage scenarios (single-stream, batch, server) with configurable query patterns; (3) a **backend abstraction layer** for executing models via different inference engines (currently, HuggingFace TGI, vLLM, SGLang and LMDeploy); and (4) a **metrics collector** that captures system metrics such as latency, throughput, memory usage, energy consumption, and task-specific metrics.

Figure 1: **Bench360.** Datasets plus a prompt template yield task-specific prompts that enter the _Task-Engine_ (1) and pass to the _Workload Controller_ (2), which simulates single, batch, or server traffic before handing the workload to the _Backend Abstraction_ (3). The backend loads a quantized LLM and executes inference on the selected engines (4); generated text and runtime traces stream into the _Metrics Collector_ (5), which aggregates system and task metrics into a final benchmark report (6).

Bench360 provides a command-line interface and configuration-based workflow. Here, users configure the benchmark via a YAML configuration file (Table 5 in Appendix) without modifying code. This file specifies the task type, dataset, evaluation metrics, model configuration, backend engine, and quantization format. For advanced use, developers can extend the framework by implementing new tasks, inference engines, or workload generators using the modular API defined in the benchmark core. Models can be retrieved directly from the Hugging Face Hub in the required format, including quantized variants, provided that the chosen inference engine supports them.

### 3.1 Task Engine

The task engine operates through a standardized plugin architecture where each task is linked to a dataset via a path or identifier (e.g., `mmlu`, `squad_v2`, `cnn_dailymail`, or custom local files). Each task implements the `BaseTask` interface with two core methods: `generate_prompts()` which creates test prompts and extracts reference answers from the dataset, and `quality_metrics()` which computes task-specific evaluation scores by comparing generated outputs with reference answers. The benchmark automatically handles input formatting and output parsing for each task type. Tasks are dynamically loaded and instantiated based on configuration parameters, allowing the system to seamlessly switch between different evaluation scenarios. The task engine abstracts away dataset-specific preprocessing and metric computation, providing a unified interface that integrates with the broader benchmarking framework’s inference engines and deployment scenarios.

### 3.2 Workload Controller

Inspired by MLPerf Mattson et al. 2020, the controller emulates three serving scenarios—_single-stream_, _batch_, and _server_—each implemented by a unified event loop that advances in fixed time steps. **Single-stream.** Exactly one prompt is kept ready at all times. Whenever the backend becomes idle, that prompt is sent, the loop blocks until the answer is returned, and the next prompt is loaded. No queue is formed. **Batch.** All prompts are available before the timer starts. The controller accumulates a batch of size $b$ and submits it in one call. This repeats until all samples are processed. **Server.** The server scenario simulates concurrent users making requests to the inference backend. Each user generates requests independently following a Poisson process with a predefined rate of queries per minute. The benchmark uses a thread pool to dispatch requests immediately to the backend as they arrive, there is no artificial queuing or request batching imposed by the benchmark itself. Any request queuing, batching, or scheduling behavior observed during execution is entirely determined by the backend’s internal implementation and capacity constraints.

### 3.3 Backend Abstraction

The **Backend Abstraction** layer provides a unified interface for multiple inference engines including Hugging Face TGI, vLLM, SGLang and LMDeploy. Each backend is containerized using Docker to ensure consistent deployment and isolation. At startup, the system launches the appropriate container with the requested model, loading from local storage or automatically downloading from Hugging Face Hub. The abstraction layer translates unified configuration parameters into each engine’s native API format and dispatches requests through standardized OpenAI-compatible endpoints. This design allows seamless comparison between engines and quantization schemes without configuration changes, while new runtimes can be integrated by implementing the common backend interface.

### 3.4 System Metrics Collector

We categorize system metrics into _Performance_, _Resource_, and _Deployment_ (Table 2). **Performance.** We adopt the full NVIDIA NIM metrics suite NVIDIA Corporation 2025: We measure latency at different granularities including time-to-first-token (TTFT), time per output token (TPOT), and generation latency (GL). Throughput is tracked in tokens per second (TPS) and sentences per second (SPS). These metrics are recorded during generation using consistent timing hooks across all backends. **Resources.** We track GPU utilization, memory footprint, CPU utilization, and RAM usage of the inference process using NVML and psutil telemetry. We focus on the GPU’s energy consumption since it dominates LLM inference Argerich and Patiño-Martínez 2024 and measure it via NVML, shown to have errors below $5\%$ Yang et al. 2024b and being well-suited for comparisons across deployments. Model size and memory overhead are computed from disk footprint and runtime memory deltas. Energy efficiency is measured as energy per token and energy per sentence.

**Deployment.** We evaluate comprehensive deployment metrics including container startup time, model loading time, and cold-start latency. For server scenarios, we additionally measure queue time (request submission to processing delay), wait time (scheduling overhead), and end-to-end latency to capture real-world deployment behavior under concurrent load.

Table 2: System Evaluation Metrics Overview

| **Category**    | **Aspect**        | **Metric**                                | **Measurement Details**   |
| --------------- | ----------------- | ----------------------------------------- | ------------------------- |
| **Performance** | Latency           | TTFT, TPOT, GL                            | Timing hooks              |
|                 | Throughput        | TPS, SPS                                  | Tokens/sentences/second   |
|                 | Server Latency    | Queue time, wait time, E2E latency        | Thread pool               |
| **Resources**   | GPU Memory        | Peak/average GPU memory (MB)              | NVML memory monitoring    |
|                 | GPU Utilization   | Peak/average GPU utilization (%)          | NVML utilization rates    |
|                 | CPU/RAM Usage     | Peak/average CPU utilization, RAM (MB)    | psutil process monitoring |
|                 | Power             | Peak/average power (W), total energy (Wh) | NVML power telemetry      |
|                 | Energy Efficiency | Energy per token/sentence (J)             | Power × generation time   |
|                 | Memory Overhead   | Runtime memory beyond model size          | GPU memory delta          |
| **Deployment**  | Cold Start        | Container startup, TTFT, total coldstart  | Launch to first token     |
|                 | Model Size        | Disk footprint (MB)                       | Checkpoint file size      |

## 4 Experimental Evaluation

While Bench360 is a general-purpose LLM inference benchmark, we rely on a set of research questions to guide us in our investigation and to show the unique benefits of our framework. Specifically, for different LLM model sizes/families, for different hardware platforms and four tasks, we investigate the following questions.

##### RQ1: Memory-Constrained Deployment:

Given a strict 24GB VRAM budget (typical of mid-tier GPUs), how should memory be allocated most effectively? Is it better to run a smaller full-precision model (e.g., 7B FP16) or a larger quantized counterpart (e.g., 14B INT8, 24–32B INT4) in terms of overall effectiveness (quality) and efficiency (latency, energy per token)?

##### RQ2: Scenario-Focused Serving:

Across the three serving scenarios (single-stream responsiveness, offline batch throughput, and multi-user concurrency) which inference engine (vLLM, SGLang, LMDeploy, TGI) offers the best performance on a given GPU platform?

##### RQ3: System Efficiency:

Do inference engines differ in their energy consumption, and which engine–GPU combinations achieve the best efficiency relative to GPU utilization?

### 4.1 Experimental Setup

**Tasks, datasets, and metrics.** We evaluate four tasks that reflect common LLM applications. First, Multitask Language Understanding covers reasoning, knowledge retrieval, and comprehension using the MMLU benchmark dataset Hendrycks et al. 2020, which is evaluated using accuracy. Second, Extractive Question Answering through SQuAD2.0 Rajpurkar et al. 2018, where we measure F1 score. Third, we evaluate Summarization capabilities on the CNN/DailyMail dataset See et al. 2017, with ROUGE-L as the main metric. Fourth, we evaluate Text-to-SQL with the Spider dataset Yu et al. 2018, using Execution Accuracy (EA) as the primary metric Fürst et al. 2025; Sivasubramaniam et al. 2024; Yu et al. 2018.

**LLMs, inference engines, and hardware.** We evaluate four open-weight LLM families (LLaMA-3, Gemma-2, Mistral, Qwen2.5) all within a 24GB VRAM constraint to reflect realistic local deployments. For _memory-constrained deployment_, we compare smaller FP16 models against larger GPTQ-quantized Frantar et al. 2023 variants from the same families: Gemma-2 (9B FP16 vs. 27B INT4), Mistral (7B FP16 vs. 24B INT4), and Qwen2.5 (7B FP16, 14B INT8, 32B INT4) using vLLM across L4, A10, and A30 GPUs. For _scenario-focused serving_, we benchmark three representative mid-size models (Mistral-7B-Instruct-v0.3, Qwen2.5-7B-Instruct, LLaMA-3.1-8B-Instruct) across four inference engines (vLLM, SGLang, TGI, LMDeploy) on all GPU tiers. For _system efficiency_, we use the same three models and four engines across all three GPUs to isolate performance differences (Tables 8 and 7).

### 4.2 Memory-Constrained Deployment

A core deployment question is how to allocate a fixed GPU memory budget. Quantization provides a solution, as it enables larger models to fit into limited memory, but it typically comes at the cost of quality degradation Li et al. 2024. An important, under-investigated aspect for practical deployments is whether a larger quantized model can outperform a smaller FP16 counterpart under the same memory constraints. To answer this, we compare, for each model family, the largest FP16 model that fits within 24 GB against the largest quantized (INT8/INT4) variant. Our evaluation spans tasks in general knowledge and reasoning (MMLU), extractive QA (SQuAD v2), summarization (CNN/DailyMail), and Text-to-SQL (Spider).

Figure 2: Latency–quality and energy–quality Pareto frontiers under a 24 GB VRAM budget. Gemma-2 variants dominate both frontiers, while Qwen2.5 achieves the highest task quality at disproportionate system cost.

|                       |       | **Performance** | **Latency** | **Efficiency** |
| --------------------- | ----- | --------------- | ----------- | -------------- |
| **Model**             | **Q** | **Score**       | **ms**      | **J/Tok**      |
| _MMLU (Accuracy)_     |       |                 |             |                |
| Gemma-2-9B            | FP16  | 0.714           | **47.6**    | **4.65**       |
| Gemma-2-27B           | INT4  | 0.742           | 125.5       | 12.71          |
| Mistral-7B            | FP16  | 0.574           | 89.6        | 9.03           |
| Mistral-24B           | INT4  | 0.574           | 110.5       | 10.44          |
| Qwen2.5-7B            | FP16  | 0.688           | 189.7       | 17.86          |
| Qwen2.5-14B           | INT8  | 0.769           | 266.2       | 26.14          |
| Qwen2.5-32B           | INT4  | **0.794**       | 336.9       | 32.93          |
| _Squad v2 (F1 Score)_ |       |                 |             |                |
| Gemma-2-9B            | FP16  | 0.903           | 36.5        | **4.12**       |
| Gemma-2-27B           | INT4  | 0.907           | 78.1        | 9.03           |
| Mistral-7B            | FP16  | 0.847           | **35.4**    | 4.23           |
| Mistral-24B           | INT4  | **0.916**       | 58.8        | 6.82           |
| Qwen2.5-7B            | FP16  | 0.871           | 57.4        | 6.32           |
| Qwen2.5-14B           | INT8  | 0.885           | 98.5        | 11.24          |
| Qwen2.5-32B           | INT4  | 0.889           | 128.2       | 14.34          |
| _CNN/DM (ROUGE-L)_    |       |                 |             |                |
| Gemma-2-9B            | FP16  | 0.380           | 16.3        | 1.75           |
| Gemma-2-27B           | INT4  | 0.395           | 18.2        | 2.09           |
| Mistral-7B            | FP16  | 0.384           | **7.0**     | **0.81**       |
| Mistral-24B           | INT4  | **0.396**       | 14.9        | 1.75           |
| Qwen2.5-7B            | FP16  | 0.231           | 7.2         | 0.82           |
| Qwen2.5-14B           | INT8  | 0.370           | 11.7        | 1.35           |
| Qwen2.5-32B           | INT4  | 0.378           | 32.5        | 3.68           |
| _Spider (Exec. Acc.)_ |       |                 |             |                |
| Gemma-2-9B            | FP16  | 0.616           | 14.0        | 1.61           |
| Gemma-2-27B           | INT4  | 0.657           | 20.0        | 2.30           |
| Mistral-7B            | FP16  | 0.335           | 22.8        | 2.78           |
| Mistral-24B           | INT4  | 0.528           | 26.2        | 3.02           |
| Qwen2.5-7B            | FP16  | 0.565           | **8.7**     | **0.96**       |
| Qwen2.5-14B           | INT8  | 0.550           | 21.1        | 2.38           |
| Qwen2.5-32B           | INT4  | **0.681**       | 24.4        | 2.75           |

Table 3: Performance, latency, and energy efficiency across tasks. **Performance** refers to the specific metric listed in each section header. **Latency** = TPOT (ms). **Efficiency** = Joules/Token.

Table 3 and Fig. 2 reveal three consistent patterns across tasks. (i) Quantization enables the use of large models but the higher number of operations per token still requires more computing. INT8/INT4 allows 2–4$\times$ larger models within a 24GB budget and often yields higher scores, yet TPOT and energy can rise by more than $+350\%$, especially for Qwen2.5-32B INT4, impacted by the higher number of operations needed. The roofline model shows that memory and computation are the two main bottlenecks in LLM inference Yuan et al. 2024; while quantization has been shown to help in reducing memory and bandwidth bottlenecks in LLM inference Argerich and Patiño-Martínez 2024, computation is not affected by quantization, thus its benefit is limited. Other techniques such as pruning could help to reduce the computation bottleneck Chitty-Venkata et al. 2023; Park et al. 2024. (ii) Efficiency is family-dependent. Gemma-2 achieves the most balanced trade-off: its 9B FP16 baseline already sits near the Pareto frontiers, and the 27B INT4 variant improves accuracy with moderate overheads. In contrast, Mistral-24B INT4 achieves large quality gains (up to $+57.8\%$ in SQL) but with notable latency and energy penalties, while Qwen2.5 maximizes accuracy at the steepest cost in both TPOT and J/Token. (iii) System cost depends more on architecture than on size alone. Smaller FP16 baselines like Gemma-9B and Mistral-7B remain more energy-efficient than their quantized large-family counterparts, indicating that activation compute and memory bottlenecks dominate runtime, even with compressed weights and activations. Only the Gemma-2 series consistently appears on both the latency–quality and energy–quality Pareto frontiers, showing that architectural design is as critical as model scale.

##### Answering RQ1

Quantized large models can outperform smaller FP16 baselines within a fixed VRAM budget, but the trade-offs vary by family. Gemma-9B FP16 is best for latency-sensitive deployments, combining strong accuracy with the lowest TPOT and J/Token in its block. Gemma-27B INT4 provides the most balanced upgrade path, lifting accuracy without catastrophic overheads. Mistral-24B INT4 and Qwen2.5-32B INT4 achieve the highest task quality improvements (Table 3) but at the steepest system cost, making them suitable for batch-serving or offline workloads where throughput matters more than latency. Overall, optimal deployment depends on jointly considering quantization level, architecture, and task requirements; _choosing which family to scale often matters more than simply scaling further_.

### 4.3 Scenario–Focused Serving

A core serving question is how to provision an inference stack for a fixed GPU type and inference scenario. We study whether inference frameworks deliver the responsiveness, throughput, and energy efficiency required by the three dominant deployment regimes—_single-stream_, _offline batch_, and _multi-user concurrency_—and how these trade-offs vary across hardware.

#### 4.3.1 Single-Stream Latency

Figure 3 summarises startup time, TTFT, and TPOT under single-stream conditions. LMDeploy exhibits the strongest end-to-end responsiveness overall: it starts fastest, produces the first token earliest, and sustains the lowest TPOT across devices. On A10 and L4, startup completes in roughly 15 s and 40 s, respectively, while A30 also benefits from markedly shorter cold-start delays than competing engines. By contrast, TGI shows protracted and highly variable startup, exceeding 260 s on A30 with wide confidence intervals, which undermines interactive use. vLLM and SGLang start more quickly than TGI but do not match LMDeploy’s cold-start profile.

First-token experience follows a similar pattern. LMDeploy and TGI obtain the lowest TTFT on all three GPUs, with LMDeploy reaching about 45ms on A30 and maintaining tight run-to-run variability. vLLM and SGLang produce competitive but consistently higher TTFTs, especially on L4 where SGLang peaks near 160ms. Once generation is underway, TPOT is lowest on A30 for all engines due to higher memory bandwidth. LMDeploy again leads, recording $\sim$0.09 s/token on L4 and $\sim$0.095 s/token on A30, with vLLM and SGLang following closely and TGI lagging at both higher TPOT and higher variance.

Figure 3: **Single-stream responsiveness.** Startup time, TTFT, and TPOT averaged over all tasks/models on L4, A10, and A30. Error bars indicate 95% confidence intervals.

#### 4.3.2 Batch Throughput

We scale the throughput evaluation under increasing batch sizes $B\in\{16,32,64,128\}$. Table 4 reports offline throughput scaling as batch size increases. All engines benefit from larger batches, but the winner depends on the GPU tier. On mid-range hardware (L4, A10), **SGLang** delivers the highest TPS across all batch sizes, reaching 648.5 TPS on A10 at $B{=}128$ and consistently outpacing vLLM, LMDeploy, and TGI. This suggests that SGLang’s batching and kernel execution are particularly effective under bandwidth and compute constraints. On the high-end A30, **vLLM** takes the lead, peaking at 964.4 TPS for $B{=}128$, which points to runtime optimisations that better exploit tensor cores and high-bandwidth memory. LMDeploy and TGI scale less efficiently, especially on L4 and A10 where their TPS often remains below 200 at the largest batch sizes. Since all experiments use FP16 variants of Qwen2.5-7B, LLaMA-3.1-8B, and Mistral-7B, the observed differences chiefly reflect engine-level scheduling and execution efficiency rather than numerical compression.

| **GPU** | **Batch Size** | **vLLM**         | **SGLang**       | **LMDeploy** | **TGI**     |
| ------- | -------------- | ---------------- | ---------------- | ------------ | ----------- |
| **L4**  | 16             | 133.0 ± 5.6      | **140.7 ± 6.1**  | 100.4 ± 4.1  | 92.1 ± 3.5  |
| **L4**  | 32             | 190.6 ± 8.8      | **228.4 ± 11.1** | 137.4 ± 6.1  | 116.5 ± 4.8 |
| **L4**  | 64             | 304.8 ± 15.2     | **364.3 ± 19.8** | 162.5 ± 8.0  | 135.3 ± 5.9 |
| **L4**  | 128            | 401.9 ± 21.0     | **513.2 ± 29.4** | 198.6 ± 11.5 | 166.5 ± 8.8 |
| **A10** | 16             | 155.3 ± 7.2      | **173.9 ± 8.6**  | 112.3 ± 4.7  | 96.2 ± 3.7  |
| **A10** | 32             | 253.1 ± 12.9     | **296.2 ± 16.3** | 142.8 ± 6.2  | 120.5 ± 4.7 |
| **A10** | 64             | 377.8 ± 21.4     | **463.0 ± 28.2** | 162.3 ± 7.6  | 139.6 ± 5.6 |
| **A10** | 128            | 497.8 ± 29.6     | **648.5 ± 41.4** | 176.5 ± 8.6  | 149.0 ± 6.1 |
| **A30** | 16             | **318.6 ± 12.7** | 218.5 ± 6.7      | 238.6 ± 9.5  | 173.2 ± 6.0 |
| **A30** | 32             | **442.6 ± 19.5** | 362.0 ± 12.2     | 312.2 ± 13.6 | 228.2 ± 8.4 |
| **A30** | 64             | **733.3 ± 34.8** | 574.4 ± 23.4     | 353.0 ± 16.6 | 246.1 ± 9.0 |
| **A30** | 128            | **964.4 ± 47.9** | 917.6 ± 43.6     | 378.2 ± 18.6 | 263.0 ± 9.8 |

Table 4: **Offline batch throughput** (tokens/s ± 95% CI) across batch sizes and GPUs.

#### 4.3.3 Server Concurrency

We now turn to multi-user serving with short-to-medium prompts and outputs (320 tokens prompts and outputs 32 tokens output in average). For concurrency we use $C\!\in\!\{8,16,32,64\}$ simulated threads at 12 rpm with Poisson arrivals and QoS (Quality of Service) thresholds of 2 s (TTFT) and 6 s (E2E). Throughput increases with concurrency until each engine-GPU pair reaches its saturation point, at which latency grows rapidly. Figure 5 shows vLLM continues to scale up to $C{=}64$ on A30, while keeping TTFT and E2E close to their targets, whereas on A10 and L4, saturation typically occurs between $C{=}16$ and $C{=}32$ due to tighter budgets. Across devices, vLLM exhibits the most robust queueing and scheduling behaviour: it consistently satisfies QoS up to $C{=}32$ and remains usable at $C{=}64$ without severe tail latencies. SGLang performs well at light to moderate concurrency but breaches the TTFT threshold earlier on L4 as load increases. LMDeploy and TGI saturate sooner, with rising TTFT and E2E beyond $C{=}16$ in many settings, indicating less effective request interleaving and cache management. For chat backends and shared APIs where predictable latency under load is essential, our results favour vLLM.

##### Answering RQ2

These results underline that _the optimal inference engine strongly depends on the serving scenario_. LMDeploy’s short startup and low TTFT make it the most suitable choice when single-request responsiveness and frequent cold starts dominate the user experience, such as in CLI tools, on-demand inference, debugging loops, and serverless or edge deployments. SGLang shows clear advantages in offline batch settings on mid-tier GPUs (L4, A10), whereas vLLM dominates on upper-mid hardware (A30), where its runtime optimizations fully exploit memory bandwidth and tensor-core throughput. In multi-user concurrency, vLLM emerges as the most robust engine, consistently maintaining QoS under high load, while SGLang remains a solid second choice. By contrast, LMDeploy and TGI saturate early, making them less suitable for shared backends. Taken together, these findings imply that engine choice should be aligned with the intended deployment pattern: LMDeploy for cold-start responsiveness, SGLang for batch workloads on constrained devices, and vLLM for scalable multi-user serving, especially on high-bandwidth GPUs.

### 4.4 System Efficiency

Figure 4 aggregates two central efficiency metrics, energy consumption and GPU utilization, across inference engines and GPUs. Results are averaged over three representative models, four tasks, and all three serving regimes to minimise model, task or serving-specific variance.

The results show pronounced efficiency differences between engines. Energy per token and GPU utilization are not strongly correlated. vLLM consistently stands out as the most energy-efficient engine across GPUs, even though its average utilization is not always the highest. This suggests that its batching and scheduling strategies keep the GPU active only as long as necessary, thereby reducing wasted energy. In contrast, other engines may drive higher utilization but with less effective scheduling, leading to longer active periods and greater energy consumption. Hardware characteristics further amplify these effects: the A30, with its larger memory bandwidth and compute capacity, consistently reduces energy per token compared to the L4 and A10, widening the gap between efficient and less efficient engines.

Figure 4: System-level runtime metrics across inference engines and GPUs (L4, A10, A30). Bars show GPU utilization and energy consumption per token, with 95% confidence intervals.

##### Answering RQ3

_Efficiency depends as much on engine scheduling as on hardware_. High GPU utilization does not guarantee low energy cost: engines may keep devices busy without using resources effectively. vLLM shows that careful batching and scheduling can deliver the best energy efficiency even at moderate utilization. For practitioners, this means engine choice should consider how well GPU activity is converted into useful work. Hardware upgrades (e.g., L4 to A30) further reduce energy per token, but only when paired with engines that exploit the extra bandwidth and compute. Overall, vLLM provides the most balanced trade-off between energy efficiency and utilization.

## 5 Conclusion

We introduced Bench360, a novel framework for evaluating local LLM deployments by integrating task-specific quality with system metrics like latency, throughput, and energy consumption. Our work addresses the critical need for a holistic, user-focused benchmark for local inference.

Our results reveal that the optimal configuration is a complex trade-off. We found that while quantization enables larger, more accurate models on memory-constrained hardware, it often incurs significant latency and energy costs. Furthermore, the best-performing inference engine is highly scenario-dependent: LMDeploy excels at single-request responsiveness, SGLang and vLLM lead in batch throughput on different hardware tiers, and vLLM is the most robust and energy-efficient for multi-user serving.

Ultimately, our findings demonstrate there is no single best setup for local inference. The ideal choice demands a data-driven evaluation of the model, quantization, and engine against specific deployment requirements. Bench360 provides the NLP community with a vital tool to navigate this complex decision space and optimize deployments for their unique needs.

## Limitations

While Bench360 enables a practical and deployment-oriented evaluation of local LLM inference, our study has several limitations that also point to directions for future work.

_Quantization techniques._ Our experiments focus primarily on GPTQ-based quantization. Although Bench360 is designed to support additional quantization methods, broader coverage is currently constrained by inference-engine support. Extending the evaluation to alternative techniques (e.g., activation-aware or mixed-precision methods) would provide a more comprehensive view as ecosystem support matures.

_Model scale and hardware diversity._ We evaluate models that fit within a 24 GB VRAM budget on mid-tier GPUs, reflecting common local deployment environments in smaller labs, organizations, and individual settings. While this choice ensures practical relevance, it limits conclusions about very large models and high-end accelerators. Future work will extend Bench360 to larger models and a wider range of hardware configurations.

_Inference engine coverage._ Our comparison includes four inference engines, vLLM, SGLang, TGI, and LMDeploy, that support compatible model formats, Hugging Face Hub integration, and standardized APIs. Other popular runtimes (e.g., llama.cpp/Ollama, ExLlamaV2, TensorRT-LLM) rely on specialized model formats or hardware-specific optimizations that hinder controlled comparison. Bench360’s modular design allows such engines to be integrated once standardized interfaces or comparable execution paths become available.

_Single-GPU focus._ We restrict our evaluation to single-GPU deployments, reflecting common design choices for low-latency local inference where models are selected to fit entirely in device memory. Multi-GPU inference and CPU offloading are not explored in this study, but are supported by the Bench360 architecture and represent important directions for future investigation.

## Ethical considerations

We do not recognize any ethical issues and conflicts with the ACL Code of Ethics. In fact, by making the trade-offs in local LLM inference more transparent, we are supporting the broader availability of local inference.

##### Energy and Carbon Footprint.

The use of our benchmark may lead to a temporary increase in energy consumption for the evaluation of different LLMs and their deployment configuration. However, we believe this short-term cost is outweighted by the long-term benefits: Bench360 enables researchers and industry practitioners to make informed decisions about the LLMs to use in production environments, enabling them to find efficient solutions that reduce the energy consumption and its correlated CO2 emissions. The energy source for running our experiments has been based entirely on a 100% renewable energy mix.

##### Responsible Deployment and Dual Use.

Beyond environmental impact, local LLM inference fundamentally alters the data privacy landscape. By keeping inference on-premise, organizations can process sensitive data (e.g., healthcare or legal records) without exposing it to third-party APIs, significantly enhancing privacy and data sovereignty. However, this decentralization introduces dual-use risks, as local deployments may lack the real-time safety filters and content moderation present in centralized API services. While Bench360 does not enforce safety guardrails, it contributes to risk mitigation by promoting transparency and auditability. By standardizing the evaluation of system metrics alongside task quality, our framework enables practitioners to design efficient, auditable local setups. This helps researchers better understand the trade-offs between a model’s efficiency and its safety capabilities, fostering a more informed and responsible approach to open-weight deployment.

##### Use of Large Language Models (LLMs).

We have used LLMs to improve writing of this paper by drafting paragraphs of text, pasting them into cloud-based LLMs (Gemini, ChatGPT) for revision.

## References

- Agrawal et al. (2024) Amey Agrawal, Nitin Kedia, Jayashree Mohan, Ashish Panwar, Nipun Kwatra, Bhargav S Gulavani, Ramachandran Ramjee, and Alexey Tumanov. 2024. Vidur: A large-scale simulation framework for llm inference. _Proceedings of Machine Learning and Systems_, 6:351–366.
- Argerich and Patiño-Martínez (2024) Mauricio Fadel Argerich and Marta Patiño-Martínez. 2024. Measuring and improving the energy efficiency of large language models inference. _IEEE Access_.
- Arnav Chavan (2024) Ishan Pandey Arnav Chavan, Deepak Gupta. 2024. Edge llm leaderboard. `https://huggingface.co/spaces/nyunai/edge-llm-leaderboard`.
- Beeching et al. (2023) Edward Beeching, Clémentine Fourrier, Nathan Habib, Sheon Han, Nathan Lambert, Nazneen Rajani, Omar Sanseviero, Lewis Tunstall, and Thomas Wolf. 2023. Open llm leaderboard. `https://huggingface.co/spaces/HuggingFaceH4/open_llm_leaderboard`.
- Chitty-Venkata et al. (2023) Krishna Teja Chitty-Venkata, Sparsh Mittal, Murali Emani, Venkatram Vishwanath, and Arun K Somani. 2023. A survey of techniques for optimizing transformer inference. _Journal of Systems Architecture_, 144:102990.
- Chitty-Venkata et al. (2024) Krishna Teja Chitty-Venkata, Siddhisanket Raskar, Bharat Kale, Farah Ferdaus, Aditya Tanikanti, Ken Raffenetti, Valerie Taylor, Murali Emani, and Venkatram Vishwanath. 2024. Llm-inference-bench: Inference benchmarking of large language models on ai accelerators. In _SC24-W: Workshops of the International Conference for High Performance Computing, Networking, Storage and Analysis_, pages 1362–1379. IEEE.
- Chung et al. (2025) Jae-Won Chung, Jiachen Liu, Jeff J Ma, Ruofan Wu, Oh Jun Kweon, Yuxuan Xia, Zhiyu Wu, and Mosharaf Chowdhury. 2025. The ml. energy benchmark: Toward automated inference energy measurement and optimization. _arXiv preprint arXiv:2505.06371_.
- Contributors (2023) LMDeploy Contributors. 2023. Lmdeploy: A toolkit for compressing, deploying, and serving llm. `https://github.com/InternLM/lmdeploy`.
- Contributors (2024) Ray Project Contributors. 2024. Llmperf: Scalable and reproducible llm inference benchmarking. `https://github.com/ray-project/llmperf`. Accessed: 2025-05-04.
- Dalvi et al. (2023) Fahim Dalvi, Maram Hasanain, Sabri Boughorbel, Basel Mousi, Samir Abdaljalil, Nizi Nazar, Ahmed Abdelali, Shammur Absar Chowdhury, Hamdy Mubarak, Ahmed Ali, and 1 others. 2023. Llmebench: A flexible framework for accelerating llms benchmarking. _arXiv preprint arXiv:2308.04945_.
- Dettmers et al. (2022) Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. 2022. Llm.int8(): 8-bit matrix multiplication for transformers at scale. _arXiv preprint arXiv:2208.07339_.
- Dettmers et al. (2023) Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, and Luke Zettlemoyer. 2023. Qlora: Efficient finetuning of quantized llms. _Advances in neural information processing systems_, 36:10088–10115.
- Face (2025) Hugging Face. 2025. Text generation inference (v3.0). `https://github.com/huggingface/text-generation-inference`.
- Frantar et al. (2022) Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. 2022. Gptq: Accurate post-training quantization for generative pre-trained transformers. _arXiv preprint arXiv:2210.17323_.
- Frantar et al. (2023) Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. 2023. Gptq: Accurate post-training quantization for generative pre-trained transformers. _Preprint_, arXiv:2210.17323.
- Fürst et al. (2025) Jonathan Fürst, Catherine Kosten, Farhard Nooralahzadeh, Yi Zhang, and Kurt Stockinger. 2025. Evaluating the data model robustness of text-to-sql systems based on real user queries. _Proceedings 28th International Conference on Extending Database Technology, EDBT 2025, Barcelona, Spain_.
- Hendrycks et al. (2020) Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2020. Measuring massive multitask language understanding. _arXiv preprint arXiv:2009.03300_.
- Hugging Face (2025) Hugging Face. 2025. Text Generation Inference v3 Overview: Chunked KV Caching. `https://huggingface.co/docs/text-generation-inference/en/conceptual/chunking`. Accessed 21 Jul 2025.
- InternLM Team (2024) InternLM Team. 2024. LMDeploy Documentation: INT4/INT8 KV Cache. `https://lmdeploy.readthedocs.io/en/latest/quantization/kv_quant.html`. Accessed 21 Jul 2025.
- Jiang et al. (2023) Albert Q. Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, Lélio Renard Lavaud, Marie-Anne Lachaux, Pierre Stock, Teven Le Scao, Thibaut Lavril, Thomas Wang, Timothée Lacroix, and William El Sayed. 2023. Mistral 7b. _Preprint_, arXiv:2310.06825.
- Kwon et al. (2023a) Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023a. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles_.
- Kwon et al. (2023b) Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023b. Efficient memory management for large language model serving with pagedattention. _arXiv preprint arXiv:2309.06180_. SOSP’23 paper.
- Li et al. (2024) Shiyao Li, Xuefei Ning, Luning Wang, Tengxuan Liu, Xiangsheng Shi, Shengen Yan, Guohao Dai, Huazhong Yang, and Yu Wang. 2024. Evaluating quantized large language models. _Preprint_, arXiv:2402.18158.
- Liang et al. (2023) Percy Liang, Rishi Bommasani, Tony Lee, Dimitris Tsipras, Dilara Soylu, Michihiro Yasunaga, Yian Zhang, Deepak Narayanan, Yuhuai Wu, Ananya Kumar, Benjamin Newman, Binhang Yuan, Bobby Yan, Ce Zhang, Christian Alexander Cosgrove, Christopher D Manning, Christopher Re, Diana Acosta-Navas, Drew Arad Hudson, and 31 others. 2023. Holistic evaluation of language models. _Transactions on Machine Learning Research_. Featured Certification, Expert Certification.
- Lin et al. (2023) Ji Lin, Jiaming Tang, Haotian Tang, Shang Yang, Xingyu Dang, and Song Han. 2023. Awq: Activation-aware weight quantization for llm compression and acceleration. _arXiv_.
- Mattson et al. (2020) Peter Mattson, Vijay Janapa Reddi, Christine Cheng, Cody Coleman, Greg Diamos, David Kanter, Paulius Micikevicius, David Patterson, Guenther Schmuelling, Hanlin Tang, and 1 others. 2020. Mlperf: An industry standard benchmark suite for machine learning performance. _IEEE Micro_, 40(2):8–16.
- Nimah et al. (2023) Iftitahu Nimah, Meng Fang, Vlado Menkovski, and Mykola Pechenizkiy. 2023. Nlg evaluation metrics beyond correlation analysis: An empirical metric preference checklist. In _The 61st Annual Meeting Of The Association For Computational Linguistics_.
- NVIDIA (2020) NVIDIA. 2020. NVIDIA A10 Tensor Core GPU Datasheet. `https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a10/pdf/a10-datasheet.pdf`. Accessed on July 9, 2025. Peak performance figures for INT4 are explicitly given with and without sparsity.
- NVIDIA (2021) NVIDIA. 2021. NVIDIA A30 Tensor Core GPU. `https://www.nvidia.com/en-us/data-center/products/a30-gpu/`. Accessed on July 9, 2025. Specifications often listed with sparsity, but widely understood that non-sparse performance is half.
- NVIDIA (2023) NVIDIA. 2023. NVIDIA L4 Tensor Core GPU. `https://www.nvidia.com/en-us/data-center/l4/`. Accessed on July 9, 2025. Specifications often listed with sparsity, but widely understood that non-sparse performance is half.
- NVIDIA Corporation (2025) NVIDIA Corporation. 2025. Metrics — nvidia nim llms benchmarking. `https://docs.nvidia.com/nim/benchmarking/llm/latest/metrics.html`. Accessed: 2025-09-23.
- Park et al. (2024) Youngsuk Park, Kailash Budhathoki, Liangfu Chen, Jonas M Kübler, Jiaji Huang, Matthäus Kleindessner, Jun Huan, Volkan Cevher, Yida Wang, and George Karypis. 2024. Inference optimization of foundation models on ai accelerators. In _Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_, pages 6605–6615.
- Rajpurkar et al. (2018) Pranav Rajpurkar, Robin Jia, and Percy Liang. 2018. Know what you don’t know: Unanswerable questions for squad. _arXiv preprint arXiv:1806.03822_.
- Reddi et al. (2019) Vijay Janapa Reddi, Christine Cheng, David Kanter, Peter Mattson, Guenther Schmuelling, Carole-Jean Wu, Brian Anderson, Maximilien Breughe, Mark Charlebois, William Chou, Ramesh Chukka, Cody Coleman, Sam Davis, Pan Deng, Greg Diamos, Jared Duke, Dave Fick, J. Scott Gardner, Itay Hubara, and 28 others. 2019. Mlperf inference benchmark. _Preprint_, arXiv:1911.02549.
- See et al. (2017) Abigail See, Peter J. Liu, and Christopher D. Manning. 2017. Get to the point: Summarization with pointer-generator networks. In _Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 1073–1083, Vancouver, Canada. Association for Computational Linguistics.
- Sivasubramaniam et al. (2024) Sithursan Sivasubramaniam, Cedric E Osei-Akoto, Yi Zhang, Kurt Stockinger, and Jonathan Fürst. 2024. Sm3-text-to-query: Synthetic multi-model medical text-to-query benchmark. _Advances in Neural Information Processing Systems_, 37:88627–88663.
- Team et al. (2024) Gemma Team, Morgane Riviere, Shreya Pathak, Pier Giuseppe Sessa, Cassidy Hardin, Surya Bhupatiraju, Léonard Hussenot, Thomas Mesnard, Bobak Shahriari, Alexandre Ramé, and 1 others. 2024. Gemma 2: Improving open language models at a practical size. _arXiv preprint arXiv:2408.00118_.
- Touvron et al. (2023) Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, and 1 others. 2023. Llama 2: Open foundation and fine-tuned chat models. _arXiv preprint arXiv:2307.09288_.
- Tschand et al. (2024) Arya Tschand, Arun Tejusve Raghunath Rajan, Sachin Idgunji, Anirban Ghosh, Jeremy Holleman, Csaba Kiraly, Pawan Ambalkar, Ritika Borkar, Ramesh Chukka, Trevor Cockrell, and 1 others. 2024. Mlperf power: Benchmarking the energy efficiency of machine learning systems from microwatts to megawatts for sustainable ai. _arXiv preprint arXiv:2410.12032_.
- Yang et al. (2024a) An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, and 1 others. 2024a. Qwen2. 5 technical report. _arXiv preprint arXiv:2412.15115_.
- Yang et al. (2024b) Zeyu Yang, Karel Adamek, and Wesley Armour. 2024b. Accurate and convenient energy measurements for gpus: A detailed study of nvidia gpu’s built-in power sensor. In _SC24: International Conference for High Performance Computing, Networking, Storage and Analysis_, pages 1–17. IEEE.
- Yu et al. (2018) Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, Dongxu Wang, Zifan Li, James Ma, Irene Li, Qingning Yao, Shanelle Roman, and 1 others. 2018. Spider: A large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-sql task. In _Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing_, pages 3911–3921.
- Yuan et al. (2024) Zhihang Yuan, Yuzhang Shang, Yang Zhou, Zhen Dong, Zhe Zhou, Chenhao Xue, Bingzhe Wu, Zhikai Li, Qingyi Gu, Yong Jae Lee, and 1 others. 2024. Llm inference unveiled: Survey and roofline model insights. _arXiv preprint arXiv:2402.16363_.
- Zhang et al. (2025) Li Zhang, Youhe Jiang, Guoliang He, Xin Chen, Han Lv, Qian Yao, Fangcheng Fu, and Kai Chen. 2025. Efficient mixed-precision large language model inference with turbomind. _arXiv preprint arXiv:2508.15601_.
- Zheng et al. (2024a) Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024a. Sglang: Efficient execution of structured language model programs. _arXiv preprint arXiv:2312.07104_. V2, last revised 6 Jun 2024.
- Zheng et al. (2024b) Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Livia Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E Gonzalez, and 1 others. 2024b. Sglang: Efficient execution of structured language model programs. _Advances in neural information processing systems_, 37:62557–62583.

## Appendix A Bench360 Framework Details

Table 5 contains the configuration options of Bench360 with possible values that can be simply set by the user through a YAML configuration file.

Table 5: YAML configuration fields with descriptions and possible values.

| **Field**                   | **Description**                                  | **Possible Values**              |
| --------------------------- | ------------------------------------------------ | -------------------------------- |
| `hf_model`                  | Hugging Face model identifier or path to the LLM | `[google/gemma-2-9b-it, ...]`    |
| `backend`                   | Inference engine for model execution             | `[tgi, vllm, sglang, lmdeploy]`  |
| `quantization`              | Precision format for model weights               | `[fp16, int8, 4bit, awq, gptq]`  |
| `task`                      | Evaluation task type                             | `[mmlu, summarization, qa, sql]` |
| `scenario`                  | Execution mode for inference workload            | `[single, batch, server]`        |
| `samples`                   | Number of examples for batch/single scenarios    | `[64, 128, 256, ...]`            |
| `batch_size`                | Batch size for batch processing scenario         | `[8, 16, 32, ...]`               |
| `run_time_s`                | Duration in seconds for server scenario          | `[300, 600, 1200, ...]`          |
| `concurrent_users`          | Number of simultaneous users for server scenario | `[1, 8, 16, 32, ...]`            |
| `requests_per_user_per_min` | Request rate per user for server scenario        | `[8, 16, 32, ...]`               |

## Appendix B System Performance Metrics

Here we provide a more detailed and formal definition of the system performance metrics introduced in Table 2.

### B.1 Latency

We define three related latency measurements: $\mathrm{TTFT}$ (time-to-first-token) is the delay between issuing a request at time $t_{\mathrm{request}}$ and receiving the first token at $t_{\mathrm{first\,token}}$; $\mathrm{TPOT}$ (time per output token) is the total generation time $T_{\mathrm{gen}}$ divided by the number of tokens $N_{t}$; and $\mathrm{GL}$ (generation latency) multiplies $\mathrm{TPOT}$ by $N_{t}$, which recovers the full $T_{\mathrm{gen}}$:

$$
\mathrm{TTFT} =t_{\mathrm{first\,token}}-t_{\mathrm{request}} \tag{1}
$$

$$
\mathrm{TPOT} =\frac{T_{\mathrm{gen}}}{N_{t}} \tag{2}
$$

$$
\mathrm{GL} =\mathrm{TPOT}\times N_{t}=T_{\mathrm{gen}} \tag{3}
$$

### B.2 Throughput

We quantify generation speed in terms of tokens per second (TPS) and sentences per second (SPS). Here, $N_{t}$ is the total number of tokens generated, $N_{s}$ is the total number of sentences generated, and $T_{\mathrm{gen}}$ is the generation time in seconds:

$$
\mathrm{TPS} =\frac{N_{t}}{T_{\mathrm{gen}}} \tag{4}
$$

$$
\mathrm{SPS} =\frac{N_{s}}{T_{\mathrm{gen}}} \tag{5}
$$

### B.3 GPU Memory Usage

We capture both average ($\overline{m}$) and peak ($m_{\max}$) GPU memory consumption over the measurement period. Here, $m_{i}$ is the memory usage (MB) at sample $i$, and $n$ is the total number of samples:

$$
\overline{m} =\frac{1}{n}\sum_{i=1}^{n}m_{i} \tag{6}
$$

$$
m_{\max} =\max_{1\leq i\leq n}m_{i} \tag{7}
$$

### B.4 GPU Utilization

We capture both average ($\overline{u}$) and peak ($u_{\max}$) GPU utilization over the measurement period. Here, $u_{i}$ is the GPU utilization percentage at sample $i$, and $n$ is the total number of samples:

$$
\overline{u} =\frac{1}{n}\sum_{i=1}^{n}u_{i} \tag{8}
$$

$$
u_{\max} =\max_{1\leq i\leq n}u_{i} \tag{9}
$$

## Appendix C System Cost & Resource Metrics

Here we provide a more detailed and formal definition of the system cost and resource metrics introduced in Table 2.

### C.1 Power & Energy

This set of metrics defines average and peak power and derives energy consumption. Here, $p_{i}$ is the power reading (W) at sample $i$, $n$ is the total number of samples, $T_{\mathrm{gen}}$ is the generation time in seconds, $N_{t}$ is the number of tokens generated, and $N_{s}$ is the number of sentences generated:

$$
\overline{p} =\frac{1}{n}\sum_{i=1}^{n}p_{i} \tag{10}
$$

$$
p_{\max} =\max_{1\leq i\leq n}p_{i} \tag{11}
$$

$$
E_{\mathrm{Wh}} =\frac{\overline{p}\times T_{\mathrm{gen}}}{3600} \tag{12}
$$

$$
E_{\mathrm{J}} =E_{\mathrm{Wh}}\times 3600=\overline{p}\times T_{\mathrm{gen}} \tag{13}
$$

$$
E_{\mathrm{token}} =\frac{E_{\mathrm{J}}}{N_{t}} \tag{14}
$$

$$
E_{\mathrm{sentence}} =\frac{E_{\mathrm{J}}}{N_{s}} \tag{15}
$$

### C.2 Model Size & Overhead

$\mathrm{Overhead}$ captures the additional GPU memory consumed at runtime beyond the model’s static file size. Here, $M_{\mathrm{size}}$ denotes the total size of the model’s weight files on disk (in MB), and $\overline{m}$ is the average GPU memory footprint (in MB) measured during inference:

$$
\mathrm{Overhead} =\max\bigl(\overline{m}-M_{\mathrm{size}},\,0\bigr) \tag{16}
$$

## Appendix D System Deployment & Infrastructure Metrics

Here we provide a more detailed and formal definition of the system deployment and infrastructure metrics introduced in Table 2.

### D.1 Cold Start Time

$T_{\mathrm{cold}}$ measures the total latency of a fresh inference invocation. Here, $T_{\mathrm{startup}}$ denotes the time to initialize the inference framework, $T_{\mathrm{load}}$ is the time to load the model weights into memory, and $\mathrm{TTFT}$ (time-to-first-token) is the latency from request issuance to receiving the first token:

$$
T_{\mathrm{cold}} =T_{\mathrm{startup}}+T_{\mathrm{load}}+\mathrm{TTFT} \tag{17}
$$

## Appendix E Additional Experimental Details and Results

### E.1 Decoding Parameters, Prompts and Reproducibility Details

##### Decoding Parameters.

All experiments use fixed decoding parameters to ensure comparability across models, inference engines, and hardware platforms. Unless stated otherwise, text generation is performed with temperature $=0.1$ and top-$p=0.9$. We set the maximum number of generated tokens to 64 for all tasks, except for summarization, where we set it to 128 output tokens to accommodate larger generation outputs.

##### Prompts.

All tasks are evaluated using _few-shot prompting_. Task-specific prompt templates prepend a fixed set of demonstration examples before the evaluation input. These demonstrations are statically defined per task and remain identical across all models, inference engines, hardware configurations, and runs.

##### Reproducibility.

To ensure reproducibility, all sources of randomness are seeded with a fixed global seed. Specifically, we set `seed = 42` for Python’s `random` module, NumPy, and PyTorch. Prompt templates, preprocessing logic, and task definitions are fully specified in the public repository (`https://github.com/slinusc/bench360`) accompanying this paper. They can be inspected in the `benchmark/tasks/` folder seperately for each task, e.g., `benchmark/tasks/mmlu.py` contains the specification and prompt template for the MMLU task. For each task, evaluation samples are drawn uniformly without replacement, with sample counts controlled via the benchmark configuration and reported in the main text.

### E.2 Hardware Setup and Inference Frameworks

Experiments were performed on three Kernel-based Virtual Machines (KVMs) running Ubuntu Linux. Table 6 summarizes the host system configurations, Table 7 reports the architectural characteristics of the evaluated GPUs, and Table 8 compares the inference frameworks used in our study.

| **Component** | **Machine 1**                 | **Machine 2**                  | **Machine 3**                  |
| ------------- | ----------------------------- | ------------------------------ | ------------------------------ |
| CPU           | AMD EPYC-Milan (1×16 cores)   | Intel Broadwell (1×16 cores)   | Intel Ice Lake (30 vCPUs)      |
| Memory        | 47 GiB                        | 31 GiB                         | 200 GiB                        |
| Storage       | 500 GB NVMe                   | 812 GB NVMe                    | 1.4 TB SSD                     |
| GPU           | NVIDIA L4, 24 GiB (CUDA 12.8) | NVIDIA A30, 24 GiB (CUDA 12.9) | NVIDIA A10, 24 GiB (CUDA 12.9) |
| OS & Kernel   | Ubuntu 6.8.0-58-generic       | Ubuntu 5.15.0-139-generic      | Ubuntu 6.8.0-58-generic        |

Table 6: Hardware specifications of the three machines used in our experiments.

| **Spec**           | **L4**             | **A10**            | **A30**           |
| ------------------ | ------------------ | ------------------ | ----------------- |
| GPU Architecture   | Ada Lovelace       | Ampere             | Ampere            |
| CUDA Cores         | 7,424              | 9,216              | 10,752            |
| Memory             | 24 GB GDDR6        | 24 GB GDDR6        | 24 GB HBM2        |
| Memory Bandwidth   | $\sim$300 GB/s     | $\sim$600 GB/s     | $\sim$933 GB/s    |
| FP16 Tensor TFLOPs | 242 TFLOPs*        | 125 / 250 TFLOPs*  | 165 / 330 TFLOPs* |
| INT8 Tensor TOPS   | 485 TOPS*          | 250 / 500 TOPS*    | 330 / 661 TOPS*   |
| TDP                | 72 W               | 150 W              | 165 W             |
| BF16 Support       | Yes                | Yes                | Yes               |
| INT4 GPTQ Support  | Yes                | Yes                | Yes               |
| Form Factor        | Low-profile (PCIe) | Full-height (PCIe) | Dual-slot (PCIe)  |

Table 7: Comparison of L4 NVIDIA 2023, A10 NVIDIA 2020, and A30 NVIDIA 2021 GPUs for LLM inference. Values marked with * include structured sparsity (2:4).

| **Feature**  | **vLLM**        | **SGLang**     | **LMDeploy**   | **TGI**        |
| ------------ | --------------- | -------------- | -------------- | -------------- |
| Maintainer   | UC Berkeley     | LMSYS          | OpenMMLab      | Hugging Face   |
| License      | Apache 2.0      | Apache 2.0     | Apache 2.0     | Apache 2.0     |
| Quantization | FP16, GPTQ, AWQ | FP16, INT4     | GPTQ, AWQ      | FP16, INT8     |
| KV Cache     | PagedAttn       | Fine-grained   | Prefill-optim. | CUDA-based     |
| Streaming    | Yes             | Yes            | Yes            | Yes            |
| Multi-Model  | No              | Yes            | Yes            | Yes            |
| Batching     | Token-level     | Static         | Token-level    | Token-level    |
| API          | OpenAI-comp.    | OpenAI-comp.   | OpenAI-comp.   | OpenAI-comp.   |
| Docker       | Official image  | Official image | Official image | Official image |

Table 8: Comparison of local LLM inference engines used in our study: vLLM Kwon et al. 2023b, SGLang Zheng et al. 2024a, LMDeploy InternLM Team 2024, and TGI Hugging Face 2025.

(a) L4

(b) A10

(c) A30

Figure 5: **Server-side concurrency across GPUs.** Rows in each panel show E2E (top, log scale) and TTFT (bottom) vs. concurrency. Red dashed lines indicate QoS thresholds: 2 s TTFT and 6 s E2E.
