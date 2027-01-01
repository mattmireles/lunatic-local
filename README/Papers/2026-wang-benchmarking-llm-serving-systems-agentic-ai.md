# Benchmarking LLM Serving Systems for Agentic AI Workloads with XPerf

> **Paper metadata**
>
> - **Authors:** Michael Wang, Yikang Yue, Shaobo Li, Yirui Eric Zhou, Chen Wang, Jian Huang
> - **Published:** 2026-06-19
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2608.20370v1`
> - **Source URL:** https://arxiv.org/abs/2608.20370v1
> - **Edition:** arxiv:2608.20370v1
> - **Ingest source:** `README/Papers/pdfs/2026-wang-benchmarking-llm-serving-systems-agentic-ai.pdf`
> - **PDF SHA-256:** `478804426740fd3de5e69ee83b62bd883a773f9617696578907809880d761256`
> - **HTML SHA-256:** `28e6101658f0ad71b429a977a68e81f62e5f169a14829fb3fd5cb03dbc07bfc9`
> - **Evidence Digest:** `30572aa729b242f5cb8271a2964942f90019c594a7ffb56acf1fc2eb01dd13c3`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Validation-driven Deployment of LLM Inference Platforms for Agentic Workloads](./2026-gretz-validation-driven-deployment-llm-inference-platforms.md) — cites this paper (arXiv:2608.20370)
- **Papers:** [AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking](./2026-pan-agentreplay-token-wise-trace-replay-is.md) — cites this paper (arXiv:2608.20370)
- **Papers:** [When Does a Cheaper LLM Serving Benchmark Pick the Wrong Deployment? A Preregistered Test Across Models and Engines](./2026-pathak-when-does-cheaper-llm-serving-benchmark.md) — cites this paper (arXiv:2608.20370)
- **Papers:** [MLPerf Inference Benchmark](./2020-reddi-mlperf-inference-benchmark.md) — cited in references (arXiv:1911.02549)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract.

We present XPerf, a benchmarking framework that load-tests LLM serving systems with diverse agentic AI workloads. It provides detailed profiling of the serving system and hardware, enabling users to identify performance bottlenecks introduced by agentic workloads. Benchmarking LLM serving systems under agentic workloads is challenging – agentic applications rely on nondeterministic LLM outputs to guide their control flow; therefore, workload patterns vary unpredictably from run to run. XPerf minimizes this workload variation with a fine-grained trace replay approach: it enables users to easily collect traces from real agentic applications, synthesize new workloads with various patterns if needed, and reproducibly replay them on different LLM serving systems. XPerf includes eight agentic applications across diverse use cases (e.g., coding, deep research, and Q&A) by default. Our empirical study using these workloads shows that XPerf accurately replays agentic workloads, provides detailed performance breakdowns, scales to larger serving systems, and assists in serving system debugging. We will open-source XPerf on GitHub.

## 1. Introduction

With the advancement in large language models (LLMs), agentic AI applications are becoming pervasive. LLM agents can be deployed to make decisions and take actions to solve complex tasks (Liang and Tong, 2025). Solving a task can usually require more than a single LLM call: an agent issues many LLM calls to plan (Zhou et al., 2023), reason (Wei et al., 2022), reflect (Yu et al., 2025), act on external environments via tools (Yao et al., 2023), and coordinate with other agents (Wu et al., 2024). Their superior capabilities have driven their widespread deployment across a growing number of use cases (Pan et al., 2026a), including coding (Anthropic, 2025), enhanced web search (LangChain, 2025), data center management (Erickson, 2024), and scientific research (Ghareeb et al., 2026; Schmidgall and Moor, 2025).

As agentic applications are increasingly deployed, understanding the performance of their backend LLM serving systems becomes essential. To rigorously evaluate LLM serving system performance, a benchmark should support diverse agentic AI workloads and enable detailed profiling of system metrics to help users identify performance bottlenecks.

Unfortunately, existing frameworks fail to achieve these goals (see Table 1). Agent evaluation harnesses (Laude Institute and Stanford, 2025; Kapoor et al., 2025) focus on evaluating how well different agents complete tasks, rather than how the underlying serving system performs. Although they include diverse agentic applications, they do not offer configurable load generation and cannot report system performance metrics such as latency, throughput, or hardware utilization. Most LLM serving system performance benchmarks (Kadous et al., 2023; Reddi et al., 2019; NVIDIA, 2026; SemiAnalysis, 2026) issue independent LLM calls or multi-turn conversations to the serving system, they cannot represent the typical workload patterns of agentic applications. AA-AgentPerf (Artificial Analysis, 2026), a recent step toward benchmarking serving systems with agentic workloads, uses only proprietary coding-agent traces. In addition, neither its benchmark nor traces are publicly available.

Furthermore, it is not easy to study the serving-system performance under agentic workloads, due to the lack of reproducibility in existing benchmarks. Specifically, even for the same user request, the execution graph (i.e., the sequence of LLM calls, tool calls, and their dependencies) that an agentic application produces can differ drastically across runs, presenting the serving engine with a different number of LLM calls, each with different input and output token counts.

The variance occurs because agents decide their next action (e.g., which tool to call or whether to stop) based on the nondeterministic decoding output of LLMs. Small deviations in these outputs accumulate over execution, ultimately producing different execution graphs. We demonstrate this by running mini-SWE-agent (Yang et al., 2024) with gpt-oss-120b (OpenAI, 2025) twice on identical user requests under a fixed random seed: on average, the number of LLM calls produced by the same request varies by 70% between two runs (Figure 3). Therefore, to obtain reliable performance evaluations, system developers need a benchmarking framework that can measure serving system performance using reproducible agentic workloads.

To this end, we develop XPerf, an open-source, extensible benchmarking framework that can provide detailed profiling of serving system and GPU performance metrics under various agentic workloads. XPerf enables users to: **(1)** collect workload traces from diverse agentic applications via a generic tracing module; **(2)** construct their execution graphs; **(3)** synthesize new workloads from collected traces to model different serving scenarios; **(4)** reproducibly replay these workloads against a target serving system; and **(5)** capture detailed serving system and GPU metrics. Specifically, XPerf offers the following features.

First, XPerf supports application-agnostic tracing of diver- se agentic workloads (§3.3) to accurately construct the execu- tion graphs (§3.4). It automatically instruments and collects traces from agentic applications developed with popular frameworks such as LangChain (LangChain, 2023) and LangGraph (AI, 2024) without code modifications, and requires only single-line annotations for agentic applications built from scratch. With the traces, XPerf efficiently constructs execution graphs using a time-span-tree-based analysis to capture the dependencies among LLM and tool calls.

Second, XPerf can synthesize new workloads from collect- ed traces to model diverse serving scenarios (§3.5). It can synthesize diverse serving system workloads such as online serving, offline batch inference, and fixed-concurrency workloads by varying the request arrival pattern over the constructed execution graphs. This enables users to benchmark a target LLM serving system under a wide range of realistic agentic workloads.

Third, XPerf can reproducibly replay traced agentic work- loads to benchmark a target serving system (§3.6). For each LLM call, XPerf submits the exact recorded input token IDs to preserve prefix-cache hit behavior, and can force the serving engine to decode the recorded output tokens, for ensuring the replay accuracy. It issues these calls in the dependency order specified by each execution graph, taking the tool call duration into consideration, such that the replayed workload remains realistic even when the serving engine under test differs from the one used during tracing. This enables serving system developers to fairly and reproducibly compare different serving systems and optimizations.

Finally, XPerf can profile the serving system and under- lying hardware to obtain detailed metrics (§3.7). It reports key serving-system metrics, including KV cache usage, prefix cache hit rate, and token throughput. At the hardware level, it exposes GPU metrics such as tensor core and memory bandwidth utilization. Together, these metrics provide a solid foundation for understanding how serving systems behave under agentic workloads. XPerf collects them with a lightweight profiler which adds negligible overhead.

To demonstrate the capabilities of XPerf, we use eight popular agentic applications that include deep research, coding, Q&A, and general-purpose assistance (Table 2). They serve as ready-to-use workloads in XPerf. XPerf faithfully replays agentic workloads, with a mean absolute percentage error in end-to-end request latency below 3% for both isolated and concurrent requests (§5.3).

With our accurate replay, we study the end-to-end performance of agentic applications, showing that XPerf can break down end-to-end latency (§5.4) while providing detailed serving-system and hardware metrics (§5.5). With this detailed profiling, XPerf surfaces inefficiencies such as prompt designs that fail to exploit prefix caching. It helps users diagnose, from both software and hardware perspectives, serving-system performance issues such as KV cache thrashing—where concurrent requests repeatedly evict one another’s cached prefixes, incurring frequent recomputation. We further demonstrate that XPerf can model diverse serving scenarios (§5.6) and scale to benchmarking multi-engine serving systems, quantifying how LLM call routing policies affect scale-out throughput (§5.7). Additionally, XPerf assists in serving-system debugging: by minimizing agentic workload variation, it makes the effects of even small serving-system changes clearly visible (§5.8). Finally, we show that XPerf incurs minimal overhead during both trace collection and replay (§5.9). We will open-source XPerf for public use.

## 2. Background and Motivation

### 2.1. Agentic AI Applications

At the core of agentic applications are LLM agents, which are autonomous programs that leverage LLMs to drive their decision-making and execution. Agents can decompose and plan complex tasks (Zhou et al., 2023), reflect on prior experience (Yu et al., 2025), collaborate with one another (Wu et al., 2024), and explore external environments using tools (Yao et al., 2023). These capabilities power applications such as personal coding agents (Anthropic, 2025), autonomous data center managers (Erickson, 2024), and scientific research agents (Schmidgall and Moor, 2025; Ghareeb et al., 2026).

Compared to conventional chatbots, agentic applications exhibit two major differences. First, a user request to an agentic application spawns an _execution graph_ of multiple dependent LLM and tool calls, rather than a single LLM call. For example, as shown in Figure 1, mini-SWE-agent (Yang et al., 2024) issues chains of alternating LLM and tool calls (i.e., ReAct (Yao et al., 2023) iterations), while Open Deep Research (LangChain, 2025) may produce many parallel LLM calls to summarize tool call results. Second, agentic applications are significantly more dynamic, because their execution graphs are influenced by the nondeterministic decoding output of LLM calls, which can determine which tool to call, which agent to invoke next, and whether to stop execution. Thus, the execution graph structure (e.g., the number of ReAct iterations and the number of parallel LLM calls) can vary significantly even for identical user requests (see detailed discussion in §2.3).

Figure 1. Example execution graphs of mini-SWE-agent and Open Deep Research. The graph structure is influenced by the decoding output of LLM calls.

### 2.2. System Infrastructure for Agentic Applications

Figure 2. System infrastructure for agentic applications.

From a system perspective, agentic applications execute atop a well-abstracted LLM serving layer, as shown in  Figure 2.

**Agentic Application Layer.** An agentic application is a program that defines tools, LLM agents, and a workflow that controls how they interact. Its logic runs primarily on CPUs, with LLM calls dispatched to a separate serving system. Each tool is a function call (e.g., querying a database, calling a web API, or executing code) and is exposed to an LLM through a dedicated prompt that lists each tool’s purpose and the arguments it accepts. Each agent is a piece of code that assembles such prompts for an LLM call interface (e.g., the OpenAI API  (OpenAI, 2024)): it sets a system prompt defining the agent’s role, includes the descriptions of the tools, and prior context such as earlier tool outputs. The workflow, implemented either from scratch or on agentic frameworks (LangChain, 2023; AI, 2024; Wu et al., 2024), forms a control flow graph over agents and tools: it specifies which agent/tool to execute next and how prior outputs are passed to later ones. As the agent-specific complexity (i.e., prompt construction and output parsing) resides at the application layer, LLM serving system sees only standard LLM calls.

**LLM Serving Layer.** An LLM serving system contains one or more serving engines, each of which holds the model weights and KV cache. Serving engines efficiently execute LLM calls on the underlying hardware like GPUs. When an engine receives LLM calls but lacks sufficient KV cache entries to run them all, its scheduler queues the extra calls and admits them as long as enough KV cache entries become available. Systems with multiple serving engines employ a router (e.g., vLLM-Router (vLLM Project, 2025)) to determine which engine should serve an LLM call based on factors such as each serving engine’s load and prefix cache locality (Srivatsa et al., 2025; vLLM Project, 2025; SGLang Team, 2024; llm-d Community, 2025; NVIDIA, 2025).

### 2.3. Benchmarking LLM Serving for Agentic AI

Table 1. Comparison with existing benchmarks for LLM agents and LLM serving systems.

| **Category**               | **Benchmark**                               | **Diverse Agentic** | **Configurable**   | **System**  | **Reproducibility** |                  |                   |
| -------------------------- | ------------------------------------------- | ------------------- | ------------------ | ----------- | ------------------- | ---------------- | ----------------- |
| **Category**               |                                             | **Applications**    | **Load Generator** | **Metrics** | **Exec. Graph**     | **Input Tokens** | **Output Tokens** |
| Agent Evaluation           | Harbor (Laude Institute and Stanford, 2025) |                     |                    |             |                     |                  |                   |
| Agent Evaluation           | HAL (Kapoor et al., 2025)                   |                     |                    |             |                     |                  |                   |
| Serving System Performance | InferenceX (SemiAnalysis, 2026)             |                     |                    |             |                     |                  |                   |
| Serving System Performance | LLMPerf (Kadous et al., 2023)               |                     |                    |             |                     |                  |                   |
| Serving System Performance | MLPerf (Reddi et al., 2019)                 |                     |                    |             |                     |                  |                   |
| Serving System Performance | AIPerf (NVIDIA, 2026)                       |                     |                    |             |                     |                  |                   |
| Serving System Performance | AA-AgentPerf (Artificial Analysis, 2026)    |                     |                    |             |                     |                  |                   |
| Serving System Performance | **XPerf (Ours)**                            |                     |                    |             |                     |                  |                   |

Today’s mainstream serving systems, such as vLLM (Kwon et al., 2023), are designed primarily for independent LLM calls. Consequently, they suffer from suboptimal LLM call scheduling (Luo et al., 2026; Chen et al., 2025) and KV cache management (agserve2025; Li et al., 2025) when serving agentic workloads. To understand and mitigate these inefficiencies, it is essential to benchmark serving systems under realistic agentic workloads, allowing developers to accurately identify system bottlenecks and test proposed optimizations.

(a) LLM calls per request. Each dot represents two runs of the same request.

(b) Running and queued LLM calls in the serving system across two runs over the same two-hour time window.

Figure 3. Run-to-run variance of agentic applications, illustrated with mini-SWE-agent. Results are profiled on SWE-bench, served by gpt-oss-120b online at 4.5 requests/minute.

Conducting such benchmarks requires reproducibly stress-testing the serving system with diverse agentic applications. However, the agentic applications have dynamic execution graphs, making reproducible benchmarking fundamentally challenging. Specifically, even when identical user requests are executed with a fixed random seed, the resulting execution graphs differ substantially across runs.

For example, as shown in Figure 3(a), when running mini-SWE-agent (Yang et al., 2024) on SWE-bench (Jimenez et al., 2024), the total number of LLM calls triggered by identical user requests varied by an average of 12.9 calls between two runs (76% of the average number of LLM calls per request). Thus, even with identical user requests, arrival times, and random seeds (Footnote 1: Even with a fixed random seed, decoding output may diverge across executions because batched inference can introduce minute floating-point differences (Yuan et al., 2026). Although employing batch-invariant kernels can remove this source of nondeterminism, it typically incurs substantial overhead (He and Lab, 2025).), accumulated request-level variance significantly alters the actual workload during benchmarking. Figure 3(b) shows the overall trend in queued LLM calls diverging significantly across two runs within a two-hour window after warm-up. This divergence yields significantly different benchmarking outcomes. Within the two-hour observation window, run 2 exhibits 65% less cumulative queuing delay across all LLM calls than run 1. Correspondingly, run 2’s average end-to-end request latency is 25% lower, while the 95th percentile (P95) latency is 30% lower. It is hard to isolate the effect of system optimizations from the variance of workload patterns.

Unfortunately, no existing benchmark addresses the above challenge (see Table 1). Agent evaluation benchmarks (Kapoor et al., 2025; Laude Institute and Stanford, 2025) focus on evaluating the ability of agents to complete tasks rather than the performance of the underlying serving system. They include a variety of agentic applications, but offer no configurable load generator for stress-testing the serving system, expose no system-level performance metrics, and cannot reproduce a consistent workload across runs.

LLM serving benchmarks (Kadous et al., 2023; Reddi et al., 2019; NVIDIA, 2026; SemiAnalysis, 2026) offer users with configurable load generators and system profiling, but their input prompts are sampled from datasets or synthesized from user-specified distributions. Such independently drawn prompts cannot replicate the unique behavior of agentic workloads – a single request expands into many interdependent LLM calls whose prompts are assembled from earlier outputs and tool results. AA-AgentPerf (Artificial Analysis, 2026) worked toward performance benchmarking for agentic serving systems, but it is a closed ranking service. Developers can only submit a system to the service provider and receive a published ranking, it prevents developers from reproducing results, adding new applications, and identifying system bottlenecks. Moreover, its fixed workloads may not reflect what developers deploy in their own infrastructure.

These limitations motivate us to build an open-source and extensible benchmarking framework for agentic serving.

## 3. Design and Implementation

Figure 4. System overview of XPerf.

### 3.1. Goals of XPerf

We develop XPerf with the following goals:

- •

**Reproducible execution.** XPerf should benchmark serving systems with reproducible agentic workloads, isolating serving system performance from the run-to-run variance of agentic applications.

- •

**Workload diversity.** XPerf should support a wide range of agentic applications and diverse serving scenarios such as online serving and offline batch inference.

- •

**System metric collection.** XPerf should provide a set of lightweight profiling tools to collect detailed system metrics across the full stack, from the agentic application to the serving system to the underlying hardware, such as end-to-end user request latency, prefix cache hit rate, GPU hardware utilization, and others.

- •

**Portability.** XPerf should be compatible with agent development frameworks, allowing users to easily extend it with new applications. It should also be able to evaluate diverse serving systems, as well as larger-scale deployments with multiple serving engines.

- •

**Ease of Use.** XPerf should minimize developer burden throughout the end-to-end benchmarking workflow, from integrating a new agentic application to generating new workload patterns and profiling system performance.

### 3.2. System Overview

XPerf achieves these goals via a trace replay approach, as shown in Figure 4. To collect agentic workload traces, a user first instruments the target application with XPerf. The user then runs the application while XPerf traces its LLM calls and tool calls (§3.3). Based on the trace, XPerf first constructs the execution graph for each user request (§3.4). It then generates new workload patterns (if needed) by deciding when to replay each graph, either following user-specified request arrival patterns or replaying the exact arrival times observed during tracing (§3.5). During trace replay, XPerf load-tests the target LLM serving system by replaying these execution graphs. It traverses each graph to issue LLM calls in dependency order, such that the replayed graph reproduces the behavior of the original request (§3.6). Meanwhile, the system profiler (§3.7) monitors execution and collects system performance metrics.

### 3.3. Workload Tracing

Figure 5. Example trace collected by XPerf.

XPerf employs a tracing submodule to collect the information needed for workload replay. However, real-world agentic applications are developed with different frameworks or even built from scratch, they lack a common interface to collect application traces. The XPerf tracing module generalizes across diverse applications while requiring minimal changes to their code. It decomposes the agentic application’s execution into two operation types, LLM calls and tool calls, and traces each separately:

**LLM calls.** Agentic applications typically make LLM calls through standardized interfaces such as OpenAI APIs (OpenAI, 2024) and Anthropic SDKs (Anthropic, 2026). XPerf traces all LLM calls issued through these interfaces via library interposition (Jones, 1993). Specifically, XPerf wraps the LLM call interface in the shared client library, so every LLM call will first enter the XPerf wrapper function. Once the call returns, XPerf records the input and output token IDs the serving engine returns for each LLM call. It also employs OpenTelemetry (The OpenTelemetry Authors, 2026) to record the start and end time of each call, as well as the user request it belongs to. Because the interposition occurs within shared client libraries, it requires no changes to the application code.

**Tool calls.** In contrast to LLM call interfaces, tool calls lack a standardized interface. A tool call can be a bash command (Yang et al., 2024), a web search API (LangChain, 2025), or a custom code segment through which an agent makes a decision (Zhou et al., 2023). To support tracing different kinds of tool calls, for tool calls defined under popular agentic frameworks such as LangChain (LangChain, 2023) and LangGraph (AI, 2024), XPerf uses the same library interposition technique, wrapping the tool calls with XPerf tracing functions without any application changes. For applications developed from scratch in Python, XPerf provides a single-line annotation API that allows users to manually wrap each tool call. With these annotations, XPerf likewise traces the start and end time of each tool call as well as the user request it belongs to via OpenTelemetry. As a safeguard against missed annotations, whenever a new LLM or tool call is made, XPerf also checks whether any other call completed within the preceding window (20 ms by default). If none did, XPerf reports the gap as a likely unannotated region. This increases observability of the application by highlighting unnoticed overhead.

In addition to LLM and tool calls, we also introduce _orchestrator functions_ to trace how these calls are nested, facilitating more accurate execution graph construction. We define orchestrator functions as functions that compose LLM calls, tool calls, or smaller orchestrator functions into more complex logic. They are common in applications built with agentic frameworks. For example, LangChain (LangChain, 2023) and LangGraph (AI, 2024) wrap each LLM call and tool call in a `Runnable` and compose these into a chain or graph. These chains or graphs itself is also a `Runnable` class. Because these frameworks expose all orchestrator functions through a common class such as `Runnable`, XPerf interposes on that class to trace the start and end time of every orchestrator function once it detects one of these frameworks.

XPerf also records the call hierarchy. For each LLM call, tool call, and orchestrator function, XPerf uses OpenTelemetry to record the parent orchestrator function that encloses it. For each agentic application run, XPerf logs all information to a JSONL file, as illustrated in Figure 5. The trace records the start and end time and the parent ID of every user request, LLM call, tool call, and orchestrator function. For LLM calls, we also record the input and output token IDs. This tracing incurs negligible latency overhead, which we quantify in §5.9.

(a) Timeseries of spans.

(b) Time-span tree.

(c) Execution graph.

Figure 6. Execution graph construction.

### 3.4. Execution Graph Construction

**Algorithm 1** Execution graph construction

**Input :** Root span $s$ of a time-span tree; each span $c$ exposes start time $c.\mathit{start}$, end time $c.\mathit{end}$, and children $c.\mathit{children}$

**Output :** Execution graph $G=(V,E)$

**1** **Function** _DependentSpans(_$S$_)_**:**

**2** $P\leftarrow\{\,(s_{1},s_{2})\in S\times S:s_{1}.\mathit{end}\leq s_{2}.\mathit{start}\,\}$;

// drop $(a,b)$ when $a$ reaches $b$ transitively

**3** **return** `TransitiveReduction(*$P$*)`;

**4** end

**5** **Function** _InterGraphEdges(_$G_{1},\,G_{2}$_)_**:**

**6** $T\leftarrow\{\,u\in G_{1}.V:\deg^{+}_{G_{1}}(u)=0\,\}$ ;// sinks of $G_{1}$

**7** $R\leftarrow\{\,v\in G_{2}.V:\deg^{-}_{G_{2}}(v)=0\,\}$ ;// sources of $G_{2}$

**8** **return** $\{\,(u,v):u\in T,\ v\in R\,\}$;

**9** end

**10** **Function** _BuildGraph(_$s$_)_**:**

**11** $\textnormal{{if}}\ s.\mathit{children}=\emptyset\ \textnormal{{then}}\ \textnormal{{return}}\ (\{s\},\,\emptyset)$ ;// LLM/tool call

**12** $\mathcal{G}\leftarrow\emptyset$; $V\leftarrow\emptyset$; $E\leftarrow\emptyset$;

**13** **foreach** $c\in s.\mathit{children}$ **do**

**14** $\mathcal{G}[c]\leftarrow{}$ `BuildGraph(*$c$*)`;

**15** $V\leftarrow V\cup\mathcal{G}[c].V$; $E\leftarrow E\cup\mathcal{G}[c].E$;

**16** end foreach

**17** **foreach** $(c_{1},c_{2})\in{}$ `DependentSpans(*$s.\mathit{children}$*)` **do**

**18** $E\leftarrow E\cup{}$ `InterGraphEdges(*$\mathcal{G}[c_{1}],\,\mathcal{G}[c_{2}]$*)`;

**19** end foreach

**20** **return** $(V,E)$;

**21** end

Obtaining the traces shown in §3.3 itself is insufficient. If we naively replay a workload trace by issuing each LLM call with its recorded token IDs at its recorded time, it fails to reflect the dependencies among LLM calls. Whenever the serving system or the underlying hardware differs from the setup used during tracing, the replayed workload becomes unrealistic. For example, an improved engine that decodes tokens faster finishes each LLM call sooner, so the calls that depend on it should also be issued earlier. To accurately reproduce the behavior of agentic applications, it is essential to construct the dependencies between the LLM and tool calls triggered by each user request.

XPerf models the execution of each user request as a directed acyclic graph (DAG), in which each node is an LLM call or a tool call. A directed edge $a\rightarrow b$ indicates that call $b$ depends on the result of call $a$ and thus can execute only after $a$ completes. To build the DAG of each user request, XPerf must infer the dependencies between calls.

Fortunately, the trace already records every operation’s time span with its parent span. XPerf links each span to its parent to build a _time-span tree_ that recovers the application’s structure. Figure 6(a) shows example spans traced from Open Deep Research, and Figure 6(b) shows the tree built from them. LLM call and tool call spans form the leaf nodes, since they perform the actual work and invoke no further calls. Their parent spans, which are orchestrator functions (§3.3), form the internal nodes, and the root node is the span of the entire user request.

With the time-span tree, XPerf further builds the execution graph of the application request. We show the graph construction algorithm in Algorithm 1. Specifically, for each leaf node, which is either the time span of an LLM or a tool call, it produces a single-node DAG (line 11). For each non-leaf node, it first builds subgraphs for its children (line 13) and identifies dependencies between them (line 16). XPerf treats two spans as dependent when one finishes before the other starts (line 2), and keeps only direct dependencies (line 3). For each pair of dependent spans, XPerf connects their subgraphs by adding edges (line 17) from every call in the earlier span that has no successor (line 6) to every call in the later span that has no predecessor (line 7). Overall, XPerf gradually connects the subgraphs of the child subtrees into larger graphs, ultimately producing the entire execution graph for each user request. Figure 6(c) shows the execution graph constructed from Figure 6(b).

Using the time-span tree information is important to avoid constructing false dependencies. For example, LATS (Zhou et al., 2023) launches multiple independent parallel tasks, each containing one LLM call followed by a tool call. Thus, inferring dependencies without consulting the time-span tree (i.e., applying `DependentSpans` directly to all calls) introduces false dependencies: when two LLM calls in different tasks finish at nearly the same time, the tool call in one task can mistakenly treat an LLM call in another task as its predecessor. XPerf avoids this issue because the calls from different tasks will be assigned as leaf nodes under different internal nodes (e.g., different orchestrator functions) in the time-span tree. It can correctly construct the execution graph of all applications used in our evaluation.

XPerf efficiently constructs DAGs for diverse agentic applications. The traces we collected in our evaluation contain no more than 1000 LLM/tool calls per user request. Each DAG can be constructed in less than 200 ms using a single thread on an AMD EPYC 9334 32-core CPU.

### 3.5. New Workload Synthesis

By default, XPerf replays each request at the exact arrival time observed during tracing. However, users often need to benchmark a serving system under serving scenarios beyond the traced one, such as online serving at a higher request rate or offline batch inference. Rather than collecting a new trace for each scenario, XPerf allows the synthesis of new workloads by varying the request arrival pattern across the same set of DAGs.

First, XPerf can generate online serving workloads at a target request rate by sampling arrival times from a Poisson process. Second, XPerf can generate an offline batch inference (Sheng et al., 2023) workload by dispatching a specified number of requests at the start of execution. Third, XPerf supports maintaining a fixed number of concurrent requests (i.e., fixed-concurrency serving) to synthesize a workload in which multiple users share one serving system (Artificial Analysis, 2026). Finally, XPerf supports custom request arrival patterns, specified by a user-provided configuration file that lists each request ID and its arrival time.

By default, XPerf treats tool-call durations as independent of serving system load, since tool calls typically execute on a separate machine. However, XPerf lets users configure tool call durations to study their impact on serving system behavior and end-to-end request performance.

### 3.6. Replaying Traces

We now describe how XPerf replays the traced workload bottom-up: first, how XPerf replays individual LLM calls, then how it replays each execution graph, and finally, how it replays the entire workload.

**Replaying an LLM call.** With the collected input/output token IDs, XPerf supports two LLM call replay modes. In the first mode, XPerf sends the recorded input token IDs to the serving engine to preserve the prefix-cache-hitting behavior and instructs it to ignore the `EOS` token (e.g., set `ignore_eos` for vLLM). The engine therefore decodes until it reaches `max_tokens`, which XPerf sets to the recorded output sequence length. This ensures the engine decodes the same number of tokens recorded in the trace. The second mode further forces the serving engine to generate exactly the recorded output token sequence. This benefits benchmarking when serving LLMs with mixture-of-experts (Lepikhin et al., 2021) or native sparse attention (Yuan et al., 2025), as the generated token IDs influence expert routing and attention sparsity. The first mode does not require any modification to the serving engine, while the second requires minor changes. We detail our implementation of output token ID enforcement in §4.

**Replaying an execution graph.** Execution graph replay follows DAG semantics: a node executes as soon as all its predecessors finish. The trace replayer therefore launches each node as an asynchronous task that suspends until all its predecessor calls complete. When awoken, an LLM call node replays its LLM call and waits for the call to finish, while a tool call node further sleeps for the traced tool call duration to reproduce its latency.

**Replaying the entire workload.** XPerf replays the entire workload by replaying each execution graph at the time specified by the workload synthesizer, running multiple in-flight execution graphs via multiprocessing. For workloads with many requests, holding all execution graphs in memory is costly, so XPerf loads them on the fly: a fixed-size buffer prefetches execution graphs for upcoming requests and frees memory for finished ones. Its memory footprint therefore depends only on the number of concurrent requests, not the total workload size.

### 3.7. System Profiling

XPerf integrates a system profiler to collect serving-system and hardware metrics. For serving-system metrics, it polls the HTTP `/metrics` endpoint exposed by most popular serving systems, capturing (1) the number of running and queued LLM calls, (2) KV cache capacity and prefix cache hit rate, and (3) input and output token throughput. For GPU metrics, the profiler uses NVIDIA’s CUDA Profiling Tools Interface (NVIDIA Corporation, 2026) (CUPTI). It measures utilization of (4) tensor cores, (5) streaming multiprocessors and (6) memory bandwidth. The metric sampling interval is set as 1 second for the serving system and 20 ms for the GPU and is configurable. We show the profiler has low overhead in §5.9.

## 4. Implementation Details

XPerf provides eight containerized, instrumented agentic applications to reduce environment setup burden (see §5.2). It is implemented in Python as four modules: application tracing, execution graph construction, workload synthesis, and trace replay. The tracing module configures the OpenTelemetry SDK (The OpenTelemetry Authors, 2026) with automatic instrumentation to generate spans, which are exported over OTLP (OpenTelemetry Authors, 2026)/gRPC (gRPC Authors, 2026) to Jaeger (Jaeger Authors, 2026), an OpenTelemetry-compatible tracing backend. The system profiler runs as a background process, periodically sampling serving-system metrics from each engine’s HTTP endpoint and GPU metrics via CUPTI (NVIDIA Corporation, 2026). For multi-node deployments, XPerf can deploy the profiler to each node via Ansible (Ansible Project Contributors, 2026) to report per-GPU metrics.

We prototype output token ID enforcement in vLLM (Kwon et al., 2023). In the messages XPerf sends to vLLM for each LLM call, XPerf appends an extra message that carries the output token IDs and assigns it a special role `replayer`, distinguishing it from the normal `system`, `user`, and `assistant` roles. vLLM moves this special message into the per-call sampling parameters and drops it from the message list. After each decoding iteration, vLLM overrides the sampled tokens with the supplied token IDs. To support speculative decoding (Leviathan et al., 2023), XPerf instructs the serving engine to report the number of tokens drafted successfully in each decoding iteration during trace collection. To replay, XPerf sends the per-iteration accepted-token counts through the same special message, and vLLM accepts tokens accordingly. We find no measurable overhead from output token ID enforcement.

## 5. Evaluation

Our evaluation shows that XPerf can (1) accurately replay the serving system workload produced by diverse agentic applications (§5.3); (2) collect end-to-end performance metrics for each user request and provide a detailed breakdown (§5.4); (3) profile detailed serving system metrics and hardware utilization metrics (§5.5); (4) synthesize workloads for diverse serving scenarios (§5.6); and (5) scale to multi-engine serving systems (§5.7). We also demonstrate how XPerf’s reproducible trace replay helps developers debug serving systems for agentic applications (§5.8). Finally, we show that XPerf incurs minimal overhead during both trace collection and replay (§5.9).

Table 2. Agentic workloads used in our evaluation. LLM-call counts are per user request and profiled using gpt-oss-120b.

| **Application**                      | **Framework** | **Category**  | **Tools**                | **Dataset**                              | **LLM Calls** |         |
| ------------------------------------ | ------------- | ------------- | ------------------------ | ---------------------------------------- | ------------- | ------- |
| **Application**                      |               |               |                          |                                          | **Avg.**      | **P95** |
| Open Deep Research (LangChain, 2025) | LangGraph     | Deep Research | Web search API           | ResearchyQuestions (Rosset et al., 2024) | 69.6          | 143.8   |
| DeerFlow (ByteDance et al., 2025)    | LangGraph     | Deep Research | Web search API           | ResearchyQuestions (Rosset et al., 2024) | 14.7          | 19.0    |
| mini-SWE-agent (Yang et al., 2024)   | Custom        | Coding        | Terminal                 | SWE-Bench (Jimenez et al., 2024)         | 17.0          | 39.0    |
| LATS (Zhou et al., 2023)             | LangGraph     | Q&A           | Web search API           | HotpotQA (Yang et al., 2018)             | 10.6          | 26.0    |
| LLMCompiler (Kim et al., 2024)       | LangChain     | Q&A           | Web search API, Terminal | ParallelQA (Kim et al., 2024)            | 2.4           | 6.0     |
| Tau-Bench (Yao et al., 2024)         | Custom        | General       | Database                 | Airline, Retail (Yao et al., 2024)       | 14.9          | 26.0    |
| CUGA (Marreed et al., 2025)          | LangGraph     | General       | Web search API, Terminal | AssistantBench (Yoran et al., 2024)      | 7.3           | 17.0    |
| MagenticOne (Fourney et al., 2024)   | AutoGen       | General       | Web browser, Terminal    | AssistantBench (Yoran et al., 2024)      | 43.7          | 54.1    |

(a) Individual LLM call latency.

(b) End-to-end user request latency.

(c) Online serving.

Figure 7. Validation of replay fidelity.

### 5.1. Experimental Setup

**LLM.** We use gpt-oss-120b (OpenAI, 2025) and Qwen3.6-35B-A3B (Qwen Team, 2026) as the LLM backbones for our agentic applications. Both are state-of-the-art mixture-of-experts models explicitly post-trained for tool usage. By default, we use gpt-oss-120b.

**Serving System.** We use vLLM v0.19.0 (Kwon et al., 2023) as the serving engine and vLLM Router (vLLM Project, 2025) to route LLM calls to different engines in multi-engine deployments. We apply minor modifications to vLLM to enable CPU prefix caching for Qwen3.6-35B-A3B and output token ID enforcement.

**Testbed.** Our testbed is a server with dual AMD EPYC 9334 32-core CPUs with 1.5TB of DDR5 memory. The server has two NVIDIA H100 NVL 94GB GPUs, each attached to the host through a PCIe Gen5 x16 link. We use two such servers connected by a 100Gbps InfiniBand switch for scalability experiments in §5.7.

### 5.2. Agentic Applications

Our evaluation uses diverse agentic workloads covering a variety of popular use cases, as shown in Table 2.

**Deep Research.** Deep research applications conduct large-scale web searches to answer complex user queries in detail. LLM calls are used to produce search queries and summarize search results. Open Deep Research (ODR) launches multiple web searches in parallel, each followed by an LLM call that summarizes its results; on average, 20.1 such search-and-summarize operations run concurrently. DeerFlow instead makes sequential LLM calls, using each call to summarize multiple search results. Compared to ODR, it produces fewer LLM calls, each with significantly longer prompts.

**Coding.** We use mini-SWE-agent as a representative coding agent. It follows the ReAct paradigm, alternating between LLM calls and terminal commands to resolve GitHub issues from popular open-source repositories. Its LLM calls expose substantial opportunities for prefix-cache sharing: the prompt for each LLM call concatenates the inputs and outputs of all preceding LLM and tool calls.

**Q&A.** We select two representative Q&A applications, LATS and LLMCompiler. LATS issues relatively more LLM calls, as it explores and evaluates many candidate answers in parallel before settling on a final one, while LLMCompiler issues fewer: a single LLM call plans a graph of downstream calls, which are then executed without further planning.

**General.** We also include three general-purpose applications. Tau-Bench uses a single ReAct agent for customer service, with tools to query and update customer records in a database. CUGA builds a generalist ReAct agent with code execution and web search tools. MagenticOne coordinates multiple agents, raising its LLM-call count substantially.

Figure 8. CDF of end-to-end latency per user request.

Figure 9. Latency breakdown per output token.

### 5.3. Replay Fidelity

We first check that XPerf traces and replays individual LLM calls accurately by replaying each user request in isolation. As shown in Figure 7(a), the replayed per-LLM-call latencies closely match the original across all eight applications. The only visible gap is in ODR, where 4.6% of calls exceed a 3% relative error. This is because ODR issues multiple LLM calls in parallel. The serving engine cannot process all parallel calls at once, and the exact set of queued calls during replay differs from the set during trace collection. However, this per-call gap does not affect replay fidelity because the serving workload is determined by the dependencies among LLM calls. We further confirm this by comparing the end-to-end user request latencies in Figure 7(b). For all applications, the replayed request latency has a mean absolute percentage error below 3%, including ODR. This demonstrates that XPerf replays LLM calls with accurate timing by correctly reconstructing the execution graph of each user request.

We further verified that XPerf can reproduce serving-system behaviors when multiple requests are served concurrently. Recall from Figure 3(b) that two independent runs of the same workload diverge significantly. We replay the first run with XPerf for 2 hours after warmup and show the comparison in Figure 7(c). With XPerf’s replay, the serving system states matched closely throughout this observation window. Specifically, the mean absolute error in the number of running and waiting calls (sampled every second) is 1.4 and 1.6, respectively, while the cumulative LLM call queuing time differs by only 2.9%. The mean absolute percentage error of replayed requests’ latency is 1.9%. Together, these results confirm that XPerf can faithfully reproduce the original application’s serving-system workload, both for individual and concurrent requests, providing a reliable foundation for evaluating system performance.

Figure 10. Serving system metrics.

Figure 11. GPU resource utilization under different request rates.

### 5.4. End-to-end Performance

XPerf supports profiling the end-to-end latency of each user request and provides a detailed breakdown. We demonstrate this by replaying collected traces and synthesizing online-serving workloads at varying request rates.

Figure 8 shows the distribution of end-to-end request latency for each application, with the request rate set below the serving system’s saturation point. The average latency varies widely across applications, as they perform different types of tasks with different difficulties. Beyond average latency, request latency is long-tailed for most applications, with the p95 latency reaching up to 6.60$\times$ the p50 latency. This long-tail distribution is primarily caused by agents that fail to make progress yet keep issuing LLM and tool calls instead of stopping. DeerFlow and MagenticOne are notable exceptions, since DeerFlow enforces a strict limit on search iterations, while MagenticOne has an orchestrator agent that monitors other agents’ progress and proactively terminates the workflow upon detecting a stall.

The two deep-research applications show a high minimum latency. Only 17% of ODR requests complete within 175 seconds, and only 6% of DeerFlow requests complete within 100 seconds. This is because a large fraction of the requests are issued by these applications as a research task, and they must complete at least one research pass and generate a long final report on the critical path.

Figure 9 provides a detailed breakdown of the end-to-end latency per output token at different request rates. Each measurement runs for two hours. For applications with parallel LLM calls, we count the output tokens on the critical path. The end-to-end latency is dominated by decoding when the serving system is not saturated, accounting for 60%-98% across the studied applications. The per-token decode latency increases with the request rate up to saturation, then stabilizes. In contrast, prefill accounts for only a small fraction of end-to-end latency: less than 23% for DeerFlow and 4% on average for the remaining applications. Prefill is most significant for DeerFlow, which has the longest LLM call input prompts among the studied applications (38.8k tokens on average). As the request rate increases, queuing delay takes a growing share of end-to-end latency, since the average queue length grows. Under heavy overloaded scenarios, queuing dominates up to 69% of the end-to-end latency at the highest request rate we tested.

• XPerf enables end-to-end tracing for each user request across diverse agentic applications and provides a detailed latency breakdown. • Request latency in many agentic applications is long-tailed. These tail requests arise when the agent fails to converge on a solution and issues repeated LLM calls. • At low request rates, decoding is the performance bottleneck for agentic applications. Queuing delay can become another significant source of overhead as load increases.

### 5.5. Serving System Performance Characterization

A key capability of XPerf is profiling detailed metrics across the serving system and underlying hardware. Together, these metrics enable us to determine when the system saturates, its throughput at a given load level, and which resources are the limiting factors. To demonstrate this, we profile the workloads from §5.4 under different request rates, reporting serving system metrics in Figure 10 and hardware utilization in Figure 11.

**Request concurrency.** The numbers of running and queued LLM calls together indicate when the serving system saturates. As the request rate increases, the number of running calls increases until the system reaches its concurrency limit, after which this number stabilizes and any additional requests wait in the queue. Therefore, the saturation point is the highest request rate the system can sustain while keeping the queue from growing without bound. For instance, with mini-SWE-agent, the number of running calls stabilizes at 24 on average, while the queue begins to grow once the request rate reaches 4.5 requests per minute.

**KV cache usage.** At saturation, the KV cache is nearly full for most applications, making cache capacity a key factor that limits further scaling. DeerFlow saturates at a lower usage of around 75%, since its LLM calls have an average of 40k context tokens while our tested serving system has $\sim$213k token capacity. At this coarse granularity, once only a small amount of cache is free, the remaining space cannot admit another call, so utilization stays low. Also, under the pressure of increasing request rates, the prefix-cache hit rate drops, which can reduce both prefill and decode throughput.

**Prefix-cache hit rate.** At low request rates, most applications achieve substantial prefix-cache sharing, with hit rates between 41% and 91%. Deep research applications have low prefix cache sharing. Specifically, ODR has a hit rate of 14%, since its LLM call inputs mostly consist of unrelated search results. DeerFlow stays below 1% at all request rates, since it places a timestamp at the start of its system prompt, which changes the prefix of every LLM call and eliminates nearly all prefix-cache reuse. Removing the timestamp raises the hit rate to around 30% at low request rates.

For the remaining applications, the hit rate drops sharply once the request rate passes a threshold and then stabilizes at a lower value as the rate increases further. The drop reflects prefix-cache thrashing, where the serving system treats each LLM call as independent and evicts a request’s accumulated context while no call is using it under KV cache pressure, even though a later call will reuse it. For example, in mini-SWE-agent, each call reuses this context as its prefix, reaching 91% at low rates but falling below 4% as the rate rises. The stabilized hit rate tracks the system prompt’s share of input tokens, which stays cached across requests, settling near 88% for LLMCompiler and 61% for Tau-Bench.

**Token throughput.** Input and output token throughput both increase with request rate at first, then stabilize at higher rates as KV cache capacity saturates. Added load can even reduce input-token throughput by causing prefix cache thrashing, since the serving system must recompute the evicted prefixes instead of reusing them, lowering it by up to 12% for mini-SWE-agent. This recomputation also interferes with decode, so output-token throughput no longer scales with the number of running LLM calls. For instance, when mini-SWE-agent’s request rate rises from 3.38 to 4.5 req/min, the number of running calls grows by 83% while output-token throughput increases by only 11%.

**GPU resource utilization.** The prefix-cache thrashing is further evidenced by the GPU resource utilization. As shown in Figure 11, for applications that experience sharp drops in prefix-cache hit rate, GPU HBM bandwidth utilization decreases as the request rate approaches saturation. For example, increasing the request rate for CUGA from 14.4 to 16.8 requests per minute causes tensor core utilization to increase by 55%, while memory bandwidth utilization drops by 16%. During these periods, memory bandwidth utilization is lower than when the engine runs a full decode batch. Although tensor core utilization can continue to grow at request rates beyond the saturation point, this does not indicate improved serving efficiency; rather, it reflects wasted computation due to recomputation caused by prefix-cache thrashing.

• XPerf collects detailed metrics from the serving system and underlying hardware, enabling users to understand how their system behaves under diverse agentic workloads at different load levels. • Agent prompts should be designed with prefix-cache sharing in mind, as prompt structure significantly affects serving performance. • Under KV cache pressure, an agent’s prefix cache may be evicted during tool calls, causing prefix-cache thrashing and reducing the hit rate. This incurs significant recomputation costs.

### 5.6. Support for Different Serving Scenarios

Figure 12. Offline batch inference.

Figure 13. Fixed-concurrency serving.

We have already demonstrated that XPerf can synthesize online serving workloads with different request rates. We now show that XPerf can evaluate serving system performance under two additional serving scenarios. For these experiments, we use Qwen3.6-35B-A3B.

**Offline batch inference.** In offline batch inference setups, throughput and total processing time (i.e., makespan) are the key performance metrics. As shown in Figure 12, mini-SWE-agent’s throughput decreases by 38% as total requests increase from 25 to 200, primarily due to prefix-cache thrashing. DeerFlow shows the opposite trend: increasing throughput by 35% from 10 to 80 total requests. This increase has two causes. First, DeerFlow exposes almost no prefix-cache sharing and thus does not suffer from thrashing. Second, a larger request count spends proportionally less time in the final drain phase where only a few long requests remain, keeping the system at high concurrency for longer.

**Fixed-concurrency serving.** In fixed-concurrency setups, we maintain a fixed number of in-flight user requests for each application. We break down per-request latency to study the tradeoff between concurrency and serving quality. As shown in Figure 13, request latency is dominated by decoding at low concurrency, but the bottleneck shifts to queuing delay as concurrency rises. For throughput, mini-SWE-agent degrades by 35% as concurrency increases from 10 to 50, since higher concurrency causes prefix-cache thrashing. DeerFlow shows the opposite trend, with throughput rising from 0.64 to 0.95 req/min as concurrency increases from 4 to 36, since more concurrent requests increase the decode batch size and there is no prefix-cache to thrash.

### 5.7. Scalability to Multiple Serving Engines

Figure 14. Decoding throughput as the number of serving engines scales, under different routing policies.

XPerf can also benchmark serving systems with multiple engines across multiple nodes. To demonstrate this, we use Qwen3.6-35B-A3B with mini-SWE-agent to synthesize fixed-concurrency workloads. We scale the serving system from 1 to 4 engines, each holding one copy of the LLM, distributed across two of our testbed server machines. We compare the default round-robin and cache-aware routing policies provided by vLLM-Router. As shown in Figure 14, the serving system with round-robin policy scales poorly as we increase the number of serving engines, reaching only 1.41$\times$ and 2.26$\times$ the single-engine peak output token throughput at 2 and 4 engines, respectively. This is because with round-robin, the serving system cycles LLM calls for the same request across different engines, destroying prefix-cache locality. In contrast, the serving system with prefix-cache-aware policy reaches 1.88$\times$ and 3.61$\times$ improvements on output token throughput at the same engine count. The policy routes almost all LLM calls from the same request to a single engine, preserving cache reuse as the system grows. It scales decoding throughput more efficiently.

• XPerf can scale to multi-engine serving systems to help users evaluate distributed LLM inference systems under agentic workloads. • Realizing scale-out throughput gains depends critically on the LLM call routing policy, which must balance load across engines while exploiting prefix cache locality.

### 5.8. Debugging Serving Systems

Figure 15. Average end-to-end latency of requests under various scheduling policies from replaying traces captured during different runs with the same random number seed.

To demonstrate how XPerf’s trace replay help developers evaluate and debug serving system optimizations, we perform a case study on LLM call scheduling policies. We compare two scheduling policies, the call-level First-Come-First-Serve (FCFS) used by mainstream serving engines and the recently proposed request-level FCFS (Abhyankar et al., 2024; Li et al., 2025), which prioritizes all LLM calls belonging to an earlier user request.

We collect three traces from different runs of the mini-SWE-agent under the same fixed random seed and replay each trace under both policies. As shown in Figure 15, with all three traces, request-level FCFS performs comparably to or slightly better (<8%) than call-level FCFS. However, the results vary substantially across three traces. Both scheduling policies achieve lower end-to-end latency (by 720 to 910 seconds under 100 concurrent requests) on trace 2 compared to traces 1 and 3. This is because trace 2 contains fewer long requests with only 4.5% of requests exceeding 40K total output tokens, versus 12% and 13.5% for traces 1 and 3.

Without XPerf, developers may be misled due to this run-to-run variation. If a developer happens to test call-level FCFS on the run producing trace 1 and request-level FCFS on the run producing trace 2, they would significantly overestimate the benefit of the request-level policy on this typical application. Even if they measured the call-level FCFS policy on trace 1 and the request-level FCFS policy on trace 3, the calculated benefit would be 12%. In contrast, XPerf’s replay mechanism offers a fair comparison across different policies with the same trace, isolating the performance impact. They can also replay problematic runs multiple times to investigate the reason and debug the policy.

### 5.9. Overhead Analysis

We evaluate XPerf’s overhead by measuring its resource consumption and its interference with running workloads. During trace recording, the OpenTelemetry tracer adds only 0.1% to end-to-end request latency and generates 5 KB/s of network traffic to export each request’s traces over its lifetime. The tracing backend that aggregates these traces is configured with a 1 GB buffer for incoming traces and consumes, on average, under 5% of a CPU core and 2 GB of memory, writing 80 KB/s to disk. Logging input and output token IDs adds a further 250  KB/s. The trace size is 4.6 MB per request on average, with the largest requests from DeerFlow and ODR occupying up to 27.46 and 12.3 MB, respectively.

During replay, XPerf profiles detailed system and hardware metrics. We show the overhead by comparing the average decoding iteration time with and without profiling: interference is negligible, increasing per-iteration time by <0.1%. Since we must fetch the metrics from the GPU and persist them to disk, keeping this traffic small is essential to avoid contending with KV cache offloading. Even at a 20 ms sampling interval, the monitor uses only 16 KB/s of PCIe bandwidth, negligible relative to the link speed of 64 GB/s.

## 6. Discussion and Future Work

XPerf conducts benchmarking and performance profiling of LLM serving systems under agentic workloads. The host, which runs the application control logic and tool calls, falls outside this scope by design. The tools of different agentic applications vary in their interfaces and execution environments. Faithfully reproducing their execution is a distinct problem from benchmarking the serving system.

Replay remains important when the host is the object of study. Tool calls’ arguments, duration, and execution environment vary across runs, and this variance propagates into any host-side measurement taken without a fixed reference trace. By enabling workload tracing, execution-graph construction, and faithful replay, XPerf lays the foundation that both serving-engine and host benchmarking require.

For future work, a natural extension is to capture tool-call arguments for tools with well-defined interfaces, such as RPC calls and shell commands dispatched to Docker, where the interface boundary is explicit and the arguments are cleanly serializable. Recording these arguments allow XPerf to replay tool calls with their original inputs, extending faithful reproduction from the serving engine outward to the host that runs the application.

## 7. Related Work

**Performance Benchmarking for LLM Serving Systems.** Existing works (Kadous et al., 2023; Reddi et al., 2019; NVIDIA, 2024; NVIDIA, 2026) evaluate LLM serving systems on independent LLM calls or multi-turn conversations, reporting metrics such as TTFT, TPOT, and decoding throughput. More recently, AA-AgentPerf (Artificial Analysis, 2026) measures serving performance with ReAct-style coding agent traces under varying numbers of concurrent sessions. In contrast, XPerf evaluates serving systems with diverse agentic applications, configurable load generation, detailed system-level metrics, and fully reproducible workloads.

**System Optimization for Agentic Applications.** Many studies have been conducted to optimize serving system performance for agentic applications. Parrot (Lin et al., 2024), Ayo (NetX-lab and others, 2025), Kairos (Chen et al., 2025), and Agentix (Luo et al., 2026) optimize schedule policy to reduce user request latency. Regarding KV cache management, InferCept (Abhyankar et al., 2024), Continuum (Li et al., 2025), CONCUR (Chen et al., 2026), and ThunderAgent (Kang et al., 2026) reduce recomputation overhead by preventing unnecessary cache evictions during tool calls, whereas KVFlow (Pan et al., 2025), PBKV (Zheng et al., 2026), and ScaleSim (Pan et al., 2026b) proactively swap the cache to CPU memory based on predicted execution in multi-agent workflows. Pie (Gim et al., 2025) and AIOS (Mei et al., 2025) ease the deployment of such optimizations by making the serving system more programmable. XPerf enables reproducible benchmarking of these optimizations.

**Framework for Developing Agentic Applications.** Early frameworks such as LangChain (LangChain, 2023), LangGraph (AI, 2024), AutoGen (Wu et al., 2024), and MetaGPT (Hong et al., 2024) expose APIs for building agentic workflows, but require developers to hardcode the workflow structure. Recent frameworks (Zhang et al., 2025; Li et al., 2024; Wang et al., 2025; crewAI, Inc., 2023) go further by automating the generation of the agentic workflow. The diversity of these frameworks makes it time-consuming to collect agentic applications for benchmarking. XPerf addresses this with a unified execution graph abstraction for collecting benchmarking traces, requiring only minor code annotations to the application.

## 8. Conclusion

We develop XPerf, a benchmarking framework that can evaluate LLM serving systems under diverse agentic workloads. XPerf provides an end-to-end pipeline to collect, synthesize, and replay agentic workloads with minimal effort required from users. Our experiments demonstrate that XPerf can accurately replay agentic workloads while capturing detailed system metrics at low overhead.

## References

- Abhyankar et al. (2024) R. Abhyankar, Z. He, V. Srivatsa, H. Zhang, and Y. Zhang INFERCEPT: efficient intercept support for augmented large language model inference. In Proceedings of the 41st International Conference on Machine Learning, ICML’24.
- AI (2024) LangGraph: a low-level orchestration framework for building stateful agents Note: Accessed: 2026-05-24 External Links:
- Ansible Project Contributors (2026) Ansible Project Contributors Introduction to Ansible. Note: `https://docs.ansible.com/projects/ansible/latest/getting_started/introduction.html`Accessed: 2026-06-09
- Anthropic (2025) Anthropic Claude code. Note: `https://www.claude.com/product/claude-code`Accessed: 2025-10-19
- Anthropic (2026) Anthropic Python SDK. Note: `https://platform.claude.com/docs/en/api/sdks/python`Claude API Documentation. Accessed: 2026-06-05
- Artificial Analysis (2026) Artificial Analysis AA-AgentPerf Methodology. Note: `https://artificialanalysis.ai/methodology/agentperf`Accessed: 26 May 2026
- ByteDance et al. (2025) ByteDance, D. Walnut, and H. Li DeerFlow: Deep Exploration and Efficient Research Flow. Note: `https://github.com/bytedance/deer-flow`Open-source long-horizon super agent harness. Accessed: 2026-05-28
- Chen et al. (2025) J. Chen, J. Shi, Q. Chen, and M. Guo Kairos: low-latency multi-agent serving with shared llms and excessive loads in the public cloud. External Links:
- Chen et al. (2026) Q. Chen, Z. Ye, T. Tang, P. Sun, B. Tian, G. Wang, S. Li, Y. Wen, Z. Han, and T. Zhang CONCUR: high-throughput agentic batch inference of llm via congestion-based concurrency control. External Links:
- crewAI, Inc. (2023) crewAI, Inc. crewAI: framework for orchestrating role-playing, autonomous AI agents. Note: `https://github.com/crewAIInc/crewAI`Accessed: 2026-06-02
- Erickson (2024) A. Erickson Optimizing data center performance with AI agents and the OODA loop strategy. Note: NVIDIA Technical BlogAccessed: 2026-05-23 External Links:
- Fourney et al. (2024) A. Fourney, G. Bansal, H. Mozannar, C. Tan, E. Salinas, Erkang, Zhu, F. Niedtner, G. Proebsting, G. Bassman, J. Gerrits, J. Alber, P. Chang, R. Loynd, R. West, V. Dibia, A. Awadallah, E. Kamar, R. Hosn, and S. Amershi Magentic-one: a generalist multi-agent system for solving complex tasks. External Links:
- Ghareeb et al. (2026) A. E. Ghareeb, B. Chang, L. Mitchener, A. Yiu, C. J. Szostkiewicz, D. Shved, G. J. Gyimesi, J. M. Laurent, S. M. Wright, M. T. Razzak, et al. A multi-agent system for automating scientific discovery. Nature, pp. 1–3.
- Gim et al. (2025) I. Gim, Z. Ma, S. Lee, and L. Zhong Pie: a programmable serving system for emerging llm applications. In Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles, SOSP ’25, New York, NY, USA, pp. 415–430. External Links:
- gRPC Authors (2026) gRPC Authors gRPC. Note: `https://grpc.io/`Accessed: 2026-06-09
- He and Lab (2025) H. He and T. M. Lab Defeating nondeterminism in llm inference. Thinking Machines Lab: Connectionism. Note: https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ External Links:
- Hong et al. (2024) S. Hong, M. Zhuge, J. Chen, X. Zheng, Y. Cheng, J. Wang, C. Zhang, S. Yau, Z. Lin, L. Zhou, et al. MetaGPT: meta programming for a multi-agent collaborative framework. In International Conference on Learning Representations, Vol. 2024, pp. 23247–23275.
- Jaeger Authors (2026) Jaeger Authors Jaeger: Open Source, Distributed Tracing Platform. Note: `https://www.jaegertracing.io/`Accessed: 2026-06-09
- Jimenez et al. (2024) C. E. Jimenez, J. Yang, A. Wettig, S. Yao, K. Pei, O. Press, and K. R. Narasimhan SWE-bench: can language models resolve real-world github issues?. In The Twelfth International Conference on Learning Representations, External Links:
- Jones (1993) M. B. Jones Interposition agents: transparently interposing user code at the system interface. In Proceedings of the Fourteenth ACM Symposium on Operating Systems Principles, SOSP ’93, New York, NY, USA, pp. 80–93. External Links:
- Kadous et al. (2023) W. Kadous, K. Huang, W. Ding, L. Xie, A. Narayan, and R. Xu Reproducible Performance Metrics for LLM inference. Anyscale Blog. Note: Accessed: 2025-10-20 External Links:
- Kang et al. (2026) H. Kang, Z. Li, X. Yang, W. Xu, Y. Chen, J. Wang, B. Chen, T. Krishna, C. Xu, and S. Arora ThunderAgent: a simple, fast and program-aware agentic inference system. External Links:
- Kapoor et al. (2025) S. Kapoor, B. Stroebl, P. Kirgis, N. Nadgir, Z. S. Siegel, B. Wei, T. Xue, Z. Chen, et al. Holistic agent leaderboard: the missing infrastructure for ai agent evaluation. arXiv preprint arXiv:2510.11977.
- Kim et al. (2024) S. Kim, S. Moon, R. Tabrizi, N. Lee, M. Mahoney, K. Keutzer, and A. Gholami An llm compiler for parallel function calling. In Forty-First International Conference on Machine Learning, External Links:
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica Efficient memory management for large language model serving with pagedattention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles,
- LangChain (2023) LangChain LangChain classic api reference: sequentialchain. Note: `https://reference.langchain.com/python/langchain-classic/chains/sequential/SequentialChain`Accessed: 2026-04-15
- LangChain (2025) Open deep research External Links:
- Laude Institute and Stanford (2025) Laude Institute and Stanford Harbor: a framework for running agent evaluations and rl environments. Note: `https://github.com/harbor-framework/harbor`Accessed: 2026-05-25
- Lepikhin et al. (2021) D. Lepikhin, H. Lee, Y. Xu, D. Chen, O. Firat, Y. Huang, M. Krikun, N. Shazeer, and Z. Chen {GS}hard: scaling giant models with conditional computation and automatic sharding. In International Conference on Learning Representations, External Links:
- Leviathan et al. (2023) Y. Leviathan, M. Kalman, and Y. Matias Fast inference from transformers via speculative decoding. In International Conference on Machine Learning, pp. 19274–19286.
- Li et al. (2025) H. Li, Q. Mang, R. He, Q. Zhang, H. Mao, X. Chen, H. Zhou, A. Cheung, J. Gonzalez, and I. Stoica Efficient and robust multi-turn llm agent scheduling with kv cache time-to-live. arXiv preprint arXiv:2511.02230.
- Li et al. (2024) Z. Li, S. Xu, K. Mei, W. Hua, B. Rama, O. Raheja, H. Wang, H. Zhu, and Y. Zhang Autoflow: automated workflow generation for large language model agents. arXiv preprint arXiv:2407.12821.
- Liang and Tong (2025) G. Liang and Q. Tong LLM-powered ai agent systems and their applications in industry. External Links:
- Lin et al. (2024) C. Lin, Z. Han, C. Zhang, Y. Yang, F. Yang, C. Chen, and L. Qiu Parrot: efficient serving of LLM-based applications with semantic variable. In 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24), Santa Clara, CA, pp. 929–945. External Links:
- llm-d Community (2025) llm-d Community llm-d: kubernetes-native distributed inference at scale. Note: `https://github.com/llm-d/llm-d`Accessed: 2026-05-25
- Luo et al. (2026) M. Luo, X. Shi, C. Cai, T. Zhang, J. Wong, Y. Wang, C. Wang, Y. Huang, Z. Chen, J. E. Gonzalez, and I. Stoica Agentix: an efficient serving engine for LLM agents as general programs. In 23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI 26), Renton, WA, pp. 2443–2459. External Links:
- Marreed et al. (2025) S. Marreed, A. Oved, A. Yaeli, S. Shlomov, I. Levy, O. Akrabi, A. Sela, A. Adi, and N. Mashkif Towards enterprise-ready computer using generalist agent. External Links:
- Mei et al. (2025) K. Mei, X. Zhu, W. Xu, M. Jin, W. Hua, Z. Li, S. Xu, R. Ye, Y. Ge, and Y. Zhang AIOS: LLM agent operating system. In Second Conference on Language Modeling, External Links:
- NetX-lab et al. (2025) NetX-lab et al. Towards end-to-end optimization of llm-based applications with ayo. In Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS),
- NVIDIA Corporation (2026) NVIDIA Corporation CUPTI Documentation. Note: `https://docs.nvidia.com/cupti/`Accessed: 2026-06-09
- NVIDIA (2024) NVIDIA GenAI-Perf. NVIDIA. Note: `https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/README.html`Accessed: 2025-10-20
- NVIDIA (2025) NVIDIA Dynamo: a datacenter scale distributed inference serving framework. Note: `https://github.com/ai-dynamo/dynamo`Accessed: 2026-05-25
- NVIDIA (2026) NVIDIA AIPerf: a comprehensive benchmarking tool that measures the performance of generative ai models. GitHub. Note: `https://github.com/ai-dynamo/aiperf`GitHub repository
- OpenAI (2024) OpenAI OpenAI api. Note: Accessed: 2024-05-25 External Links:
- OpenAI (2025) OpenAI Gpt-oss-120b & gpt-oss-20b model card. External Links:
- OpenTelemetry Authors (2026) OpenTelemetry Authors OpenTelemetry Protocol Specification. Note: `https://opentelemetry.io/docs/specs/otlp/`Accessed: 2026-06-09
- Pan et al. (2026a) M. Z. Pan, N. Arabzadeh, R. Cogo, Y. Zhu, A. Xiong, L. A. Agrawal, H. Mao, E. Shen, S. Pallerla, L. Patel, S. Liu, T. Shi, X. Liu, J. Q. Davis, E. Lacavalla, A. Basile, S. Yang, P. Castro, D. Kang, J. E. Gonzalez, K. Sen, D. Song, I. Stoica, M. Zaharia, and M. Ellis Measuring agents in production. External Links:
- Pan et al. (2025) Z. Pan, A. Patel, Y. Shen, Z. Hu, Y. Guan, W. Li, L. Qin, Y. Wang, and Y. Ding KVFlow: efficient prefix caching for accelerating LLM-based multi-agent workflows. In Advances in Neural Information Processing Systems, External Links:
- Pan et al. (2026b) Z. Pan, Y. Shen, Z. Hu, Z. Wang, A. Manocha, Z. Wang, Z. Yu, Y. Guan, and Y. Ding ScaleSim: serving large-scale multi-agent simulation with invocation distance-based memory management. arXiv preprint arXiv:2601.21473.
- Qwen Team (2026) Qwen Team Qwen3.6-35B-A3B: agentic coding power, now open to all. External Links:
- Reddi et al. (2019) V. J. Reddi, C. Cheng, D. Kanter, P. Mattson, et al. MLPerf inference benchmark. arXiv preprint arXiv:1911.02549.
- Rosset et al. (2024) C. Rosset, H. Chung, G. Qin, E. C. Chau, Z. Feng, A. Awadallah, J. Neville, and N. Rao Researchy questions: a dataset of multi-perspective, decompositional questions for llm web agents. External Links:
- Schmidgall and Moor (2025) S. Schmidgall and M. Moor AgentRxiv: towards collaborative autonomous research. External Links:
- SemiAnalysis (2026) SemiAnalysis InferenceX by SemiAnalysis: Open Source AI Inference Benchmark. Note: `https://inferencex.semianalysis.com/`Accessed: 26 May 2026
- SGLang Team (2024) SGLang Team SGLang router (model gateway): rust-based data-parallel routing for SGLang. Note: `https://github.com/sgl-project/sglang/tree/main/sgl-router`Accessed: 2026-05-25
- Sheng et al. (2023) Y. Sheng, L. Zheng, B. Yuan, Z. Li, M. Ryabinin, B. Chen, P. Liang, C. Ré, I. Stoica, and C. Zhang Flexgen: high-throughput generative inference of large language models with a single gpu. In International Conference on Machine Learning, pp. 31094–31116.
- Srivatsa et al. (2025) V. Srivatsa, Z. He, R. Abhyankar, D. Li, and Y. Zhang Preble: efficient distributed prompt scheduling for LLM serving. In The Thirteenth International Conference on Learning Representations,
- The OpenTelemetry Authors (2026) The OpenTelemetry Authors OpenTelemetry. Note: `https://opentelemetry.io`Accessed: 2026-06-04
- vLLM Project (2025) vLLM Project vLLM router: a high-performance and light-weight router for vLLM large-scale deployment. Note: `https://github.com/vllm-project/router`Accessed: 2026-05-25
- Wang et al. (2025) Y. Wang, Z. Xu, Y. Huang, X. Wang, Z. Song, L. Gao, C. Wang, X. Tang, Y. Zhao, A. Cohan, et al. DyFlow: dynamic workflow framework for agentic reasoning. In Advances in Neural Information Processing Systems,
- Wei et al. (2022) J. Wei, X. Wang, D. Schuurmans, M. Bosma, B. Ichter, F. Xia, E. H. Chi, Q. V. Le, and D. Zhou Chain-of-thought prompting elicits reasoning in large language models. In Proceedings of the 36th International Conference on Neural Information Processing Systems, NIPS ’22, Red Hook, NY, USA. External Links:
- Wu et al. (2024) Q. Wu, G. Bansal, J. Zhang, Y. Wu, B. Li, E. Zhu, L. Jiang, X. Zhang, S. Zhang, J. Liu, A. H. Awadallah, R. W. White, D. Burger, and C. Wang AutoGen: enabling next-gen LLM applications via multi-agent conversation framework. In COLM,
- Yang et al. (2024) J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. R. Narasimhan, and O. Press SWE-agent: agent-computer interfaces enable automated software engineering. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, External Links:
- Yang et al. (2018) Z. Yang, P. Qi, S. Zhang, Y. Bengio, W. Cohen, R. Salakhutdinov, and C. D. Manning HotpotQA: a dataset for diverse, explainable multi-hop question answering. In Proceedings of the 2018 conference on empirical methods in natural language processing, pp. 2369–2380.
- Yao et al. (2024) S. Yao, N. Shinn, P. Razavi, and K. Narasimhan $\tau$-Bench: a benchmark for tool-agent-user interaction in real-world domains. External Links:
- Yao et al. (2023) S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao ReAct: synergizing reasoning and acting in language models. In International Conference on Learning Representations (ICLR),
- Yoran et al. (2024) O. Yoran, S. J. Amouyal, C. Malaviya, B. Bogin, O. Press, and J. Berant AssistantBench: can web agents solve realistic and time-consuming tasks?. External Links:
- Yu et al. (2025) X. Yu, B. Peng, V. Vajipey, H. Cheng, M. Galley, J. Gao, and Z. Yu Exact: teaching ai agents to explore with reflective-mcts and exploratory learning. In International Conference on Learning Representations, Vol. 2025, pp. 65157–65184.
- Yuan et al. (2026) J. Yuan, H. Li, X. Ding, W. Xie, Y. Li, W. Zhao, K. Wan, J. Shi, X. Hu, and Z. Liu Understanding and mitigating numerical sources of nondeterminism in llm inference. Advances in Neural Information Processing Systems 38, pp. 169819–169851.
- Yuan et al. (2025) J. Yuan, H. Gao, D. Dai, J. Luo, L. Zhao, Z. Zhang, Z. Xie, Y. Wei, L. Wang, Z. Xiao, et al. Native sparse attention: hardware-aligned and natively trainable sparse attention. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 23078–23097.
- Zhang et al. (2025) J. Zhang, J. Xiang, Z. Yu, F. Teng, X. Chen, J. Chen, M. Zhuge, X. Cheng, S. Hong, J. Wang, et al. Aflow: automating agentic workflow generation. In International Conference on Learning Representations, Vol. 2025, pp. 34040–34077.
- Zheng et al. (2026) H. Zheng, F. Fu, J. Wu, B. Yuan, Y. Zhang, H. Wang, Y. Zhu, X. Yan, and J. Jiang Efficient serving for dynamic agent workflows with prediction-based kv-cache management. arXiv preprint arXiv:2605.06472.
- Zhou et al. (2023) A. Zhou, K. Yan, M. Shlapentokh-Rothman, H. Wang, and Y. Wang Language agent tree search unifies reasoning acting and planning in language models. arXiv preprint arXiv:2310.04406.
