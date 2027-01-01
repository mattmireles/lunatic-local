# KREX: Concurrent Kernel Benchmarking on Shared GPUs via Region-Granular Exclusivity

> **Paper metadata**
>
> - **Authors:** Tianyu Feng, Haoxuan Yu, Tianyuan Wu, Lingyun Yang, Daocheng Ying, Yuxiao Wang, Ruibo Fan, Yinghao Yu, Guodong Yang, Liping Zhang, Wei Wang
> - **Published:** 2026-09-24
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2609.30057v1`
> - **Source URL:** https://arxiv.org/abs/2609.30057v1
> - **Edition:** arxiv:2609.30057v1
> - **Ingest source:** `README/Papers/pdfs/2026-feng-krex-concurrent-kernel-benchmarking-shared-gpus.pdf`
> - **PDF SHA-256:** `bd76ce92bf3c88ce48b5cd3bb38fcc303120efbf24660760fe660dfdc01aefd1`
> - **HTML SHA-256:** `f2621e792c913fe8d89258773c71a0f83eb85b28301abd0c7369222a379350d5`
> - **Evidence Digest:** `4e04a6ad1879e4848bbab3d25150c6091b606e4fe86eb05d5681f9056a94259b`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [FastKernels: Benchmarking GPU Kernel Generation in Production](./2026-oliaro-fastkernels-benchmarking-gpu-kernel-generation-production.md) — cited in references (arXiv:2605.23215)
- **Papers:** [Are LLM-Generated GPU Kernels Production-Ready? A Trace-Driven Benchmark and Optimization Agent](./2026-yang-are-llm-generated-gpu-kernels-production.md) — cited in references (arXiv:2607.14541)
- **Papers:** [AgentKernelArena: Generalization-Aware Benchmarking of GPU Kernel Optimization Agents](./2026-younesian-agentkernelarena-generalization-aware-benchmarking-gpu-ke.md) — cited in references (arXiv:2605.16819)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract.

LLM agents automate GPU kernel optimization by repeatedly composing candidates and measuring their duration on real GPUs. Existing systems preserve measurement fidelity by reserving a GPU for an entire agent session or benchmarking command. However, this results in poor utilization because only a small fraction of command execution requires exclusive GPU access. Sharing GPUs could recover this idle capacity, but introduces contention that compromises measurement fidelity and misdirects the agent’s search.

We present KREX, a runtime for concurrent kernel agent benchmarking with _region-granular exclusivity_. KREX lets agents mark _critical regions_ involving timing-sensitive operations within a benchmarking command. The runtime then enforces exclusivity within marked regions and allows concurrent execution outside them, achieving high throughput while preserving measurement fidelity. To enforce _in-region exclusivity_, KREX blocks new competing GPU submissions and drains outstanding work before freezing sibling processes and isolating CPU cores, protecting both GPU execution and the host threads that drive measurements. To maximize _off-region concurrency_, KREX reuses GPU contexts in persistent context processes to avoid repeated, node-wide serialized context creation. We evaluate KREX on NVIDIA and AMD GPUs. Compared with command-granular exclusivity baselines, KREX delivers up to $3.4\times$ the benchmarking throughput with a negligible p95 timing inflation of $0.30\%$, $1.58\%$, and $3.90\%$ for kernels longer than 10 ms, 1 ms, and 0.1 ms, respectively.

(Footnote 1: footnotetext: Tianyu Feng and Haoxuan Yu contributed equally to this work.)

## 1. Introduction

Optimizing GPU kernels can significantly reduce the end-to-end computational cost of modern AI workloads (Dao et al., 2022; Kwon et al., 2023; Ivanov et al., 2021), but it requires extensive expert knowledge and repeated cycles of profiling and search, and the effort recurs with every hardware generation (Shah et al., 2024; Adams et al., 2019). Kernel agents automate this loop, generating implementations that rival, or even surpass, hand-written kernels (Novikov et al., 2025; Dai et al., 2026; Su et al., 2025). Industry now trains, benchmarks, and deploys kernel agents at scale (Oliaro et al., 2026; Sastry Hari et al., 2026), as reported by Meta (Liao et al., 2025), Google (Novikov et al., 2025), and public leaderboards (Zhang et al., 2025a). An agent improves a kernel by measuring it, so training, validating, and using these agents all reduce to running candidate kernels on real GPUs. In our production environment, users submit over 300,000 of these _kernel benchmarking_ jobs daily across six GPU models from three vendors, making kernel benchmarking a significant and growing GPU workload.

To measure the performance of a candidate kernel, a benchmarking command is launched to produce a timing result. Under the hood, it imports the frameworks the kernel needs, compiles the kernel, generates inputs and checks the result against a reference, and only then _times_ the kernel in a timing loop. These phases make different demands on the device. Imports and compilation do not touch the GPU, and input generation and correctness checking produce a value rather than a timing. Only the timing loop produces a measured kernel duration, which is the agent’s optimization objective. To ensure the measurement is faithful, kernel benchmarking systems run candidates on GPUs they reserve _exclusively_, without any interference from other workloads.

Figure 1. Granularity determines what exclusivity costs. **(a)** Execution time breakdown of a GEMM kernel benchmarking command. Only the timed loop needs the GPU exclusively. **(b)** E2: whole candidate kernels hold the device. **(c)** E3 (KREX): only timed regions hold it exclusively.

However, exclusive device reservation results in low utilization. In our production platform, queued kernel benchmarking requests alone demand 4.8$\times$ the online GPU capacity during peak hours, yet the GPUs that are allocated remain idle for the majority of their allocation time. Existing systems grant benchmarking exclusivity at two granularities, both far coarser than the timing loop. **E1**: _session-granular exclusivity_ reserves a GPU for the entire duration of an agent’s session. We profiled a representative kernel agent (Yang et al., 2026; Alibaba Group, 2026a) over a complete session and measured a GPU utilization rate of just 3.4%. GPU commands occupy only 19.3% of the session’s total wall-clock time, and even within those commands, GPU activities are sparse, accounting for only 17.4% of the execution time on average; the rest of the session is LLM reasoning and other activities that use no GPU. **E2**: _command-granular exclusivity_ reserves the GPU only while a command is running, so multiple agent sessions share a GPU on demand. Public leaderboards and internal deployments work this way (Zhang et al., 2025a; Liao et al., 2025). While it results in better utilization than **E1**, the reservation remains much coarser than the work it serves. In a run of eight agents contending for one GPU, the device was held for 82% of a nine-second window but spent only 7% of that window executing the timed regions (Figure 1b), because the timed loop accounts for just 8.5% of a command’s total duration (Figure 1a).

One remedy for the low utilization is to let multiple commands share a GPU. However, existing GPU-sharing mechanisms such as MPS, MIG, and time-slicing (NVIDIA Corporation, 2024a; NVIDIA Corporation, 2024b) cannot be adopted directly. These mechanisms are designed for throughput and isolation, but not for performance fidelity, as they either perturb the timing loop’s measurements or, in the case of MIG, alter the hardware under test (§2.2).

We argue that the conflict between utilization and fidelity is an artifact of granularity. A command’s reported kernel duration is sensitive to contention only within small, identifiable _regions_, which in practice correspond to its timing loop; the rest of the command needs no exclusive access. This motivates a finer level of exclusivity, **E3**: _region-granular exclusivity_, which makes the device exclusive inside a critical region and shared elsewhere (Figure 1c), achieving high utilization while preserving measurement fidelity.

In this paper, we present KREX, a runtime for concurrent kernel benchmarking with region-granular exclusivity. KREX exposes a simple client API that lets the agent mark a critical region with a single line of code, while leaving the kernel code and benchmarking scaffold unchanged. It then uses two mechanisms to achieve measurement fidelity and high utilization:

**In-region exclusivity.**  Once the region is identified by an agent, in-region exclusivity must be enforced despite other tenants’ ongoing work, including asynchronous GPU tasks already queued on the device. Not only must this in-flight GPU work be excluded, but so must the tenants’ host threads: for multi-kernel implementations, the CPU operations feeding the GPU can themselves sit on the critical path, making host-side contention an equally potent source of interference. A critical region therefore has to own two resources at once, the device and the host side that drives it. To achieve this, KREX employs a series of cooperative GPU- and CPU-side exclusivity mechanisms. Upon entering a region, KREX drains the in-flight GPU work with a protocol that leaves nothing submitted on the device, freezes other tenants’ host-side process trees, and then executes the candidate kernel, along with its GPU context, on cores reserved within that GPU’s _CPU slice_, a fixed partition of the host’s cores.

**Off-region concurrency.**  Work outside a critical region has no exclusivity requirement and should run at the highest possible concurrency to maximize throughput. In practice, however, that concurrency is limited by GPU initialization and context creation, which acquire a driver-level lock that blocks concurrent operations on _all_ GPUs in the node; in our testbed these operations take hundreds of milliseconds for each command. To eliminate this recurring cost, KREX maintains a pool of pre-allocated, persistent contexts, each held by a long-lived _context process_, and reuses them instead of creating one per command. KREX interposes on the driver API and forwards a command’s calls to its assigned context process. These calls are submitted asynchronously, overlapping call forwarding with GPU execution to hide the added IPC overhead. Per-command cleanup and fault recovery maintain isolation between commands.

We evaluate KREX by replaying over 20,000 benchmarking commands collected from three kernel agents running on three benchmark suites, using a four-node testbed with 16 NVIDIA H20 and 16 AMD MI308X GPUs. Compared with command-granular exclusivity, KREX delivers $3.4\times$ and $2.6\times$ the benchmarking throughput on H20 and MI308X, respectively, while keeping p95 timing inflation at $0.30\%$, $1.58\%$, and $3.90\%$ for kernels longer than 10, 1, and 0.1 ms, respectively. A candidate-ranking experiment on H20 shows that KREX keeps ranking-flip rates within three percentage points of an uncontended repeat, preserving the relative performance signals that guide the agent’s search.

## 2. Background and Motivation

### 2.1. Kernel Agent and Benchmarking

**Kernel agent.**  Kernel agents generate candidate kernels and evaluate them based on measured kernel duration, which guides their search for better-performing implementations. These kernels are often benchmarked in Python environments, such as PyTorch, where the reference implementation and input tensors already reside (Ouyang et al., 2025; Zhang et al., 2025a). A typical benchmarking command imports the required frameworks, compiles the candidate kernel, generates inputs and checks correctness against the reference, and finally times the kernel. Timing follows standard practices: benchmarking harnesses execute warm-up launches, followed by repeated timed launches, and summarize the results with a statistic such as the median, often flushing the L2 cache between iterations.

**Benchmarking command.**  The phases of a benchmarking command differ in whether they need the device at all, and in whether they need it to themselves. Framework imports and kernel compilation do not involve the GPU. Input generation and correctness checks utilize the GPU but do not require exclusive access: colocated workloads may delay their completions, but do not change the tensors they generate or the verdict they return. Only the timing phase requires _exclusive hardware access_, as its output directly determines the kernel-duration metric the agent optimizes.

Compared to other phases, the timing phase is often a small fraction of the command that contains it. In a representative kernel agent workload on our testbed, start-up and compilation account for 81% of a command’s median duration, the correctness check for 10%, and the timed loop for only 8.5%, or 0.22 s out of a 2.6 s command (Figure 1a).

### 2.2. Why Current Approaches Fail

**Reservation harms utilization.**  Existing systems protect measurement fidelity by reserving each GPU at one of two granularities. **E1**: _session-granular exclusivity_ holds a GPU for an agent’s entire session. In one profiled session of a representative kernel agent (Alibaba Group, 2026a), GPU commands occupy 19.3% of wall-clock time, and the device is active for only 17.4% of that interval, yielding 3.4% utilization. LLM reasoning and other non-GPU work fill the remainder. **E2**: _command-granular exclusivity_ holds the GPU only while each benchmarking command runs, as public leaderboards and internal deployments do (Zhang et al., 2025a; Liao et al., 2025). This removes the session-wide reservation but still holds the device for the entire command, although only the timing phase requires exclusivity, which accounts for a small fraction of the command time (§2.1).

Command-granular exclusivity also results in a recurring GPU setup cost upon command start. Each command runs in a fresh process, initializes the GPU and creates its own context inside the reservation. These operations acquire a driver-level lock that blocks operations on every GPU in the node, so only one command can perform them at a time; each costs hundreds of milliseconds. In our experiments, creating 64 CUDA contexts on one server takes more than 30 seconds even when the requests are issued concurrently across different GPUs. Command admission therefore serializes node-wide; as commands shorten, waiting to start consumes a larger share of each reservation (Figure 2c).

**Sharing compromises fidelity.**  One way to improve GPU utilization is to time-multiplex commands (NVIDIA Corporation, 2024a), but unprotected sharing compromises measurement fidelity. Concurrent agents interleave kernels on the same GPU, so contention makes measured kernel duration depend on colocated workloads rather than the kernel alone. Figure 2a shows the effect: replaying the same benchmark commands with eight per GPU and no protection inflates their reported kernel durations to $1.5\times$–$3.2\times$ those measured alone. As such load-dependent distortion introduced by contention tends to inflate measured kernel duration, repeating measurements under contention does not by itself recover uncontended kernel duration. Moreover, since the distortion varies with colocated workloads, it cannot be reliably canceled in candidate comparisons.

Figure 2. **(a)** GPU sharing inflates measurements. **(b)** Contention distorts ranks. **(c)** Node-wide serialization caused by context creation.

Kernel agents are especially vulnerable because they rank candidates by relative performance. In one trajectory, an agent optimizing an MoE token-alignment kernel produced several candidates within a few percent of one another (Figure 2b). Without contention, its best candidate took 49.0 $\mu$s, 2.6% less time than its closest rival at 50.3 $\mu$s. Under unprotected sharing with 64 agents, their ranking reversed: the best candidate measured 53.9 $\mu$s versus the rival’s 49.3 $\mu$s, so an agent reading those numbers keeps the slower kernel. As shown in Figure 2b, sharing reversed six of the ten pairwise rankings among these candidates, whereas a second uncontended run reproduced the original ordering.

### 2.3. Region-Granular Exclusivity

Figure 3. Overview of KREX, shown with eight GPUs and four concurrent commands per GPU for illustration.

**Region-granular exclusivity.**  Existing approaches make exclusivity all-or-nothing at command granularity: reserve the whole command or share all of it. Yet only the timing phase of a command is sensitive to contention (§2.1). Confining exclusivity to the timing phase is therefore _sufficient_ for fidelity, since the reported kernel duration depends on nothing that happens outside it. Doing so is also _cheap_, as the timing phase usually occupies only a small fraction of a command (§2.1). Formally, we call the marked span of a command that must run alone a _critical region_, and enforcing exclusivity over that span _region-granular exclusivity_ (**E3**). **E3** preserves the protected measurement interval of **E1** and **E2** while leaving the rest of the command available to concurrent execution (off-region concurrency).

**Efficiency challenge.**  To fully exploit off-region concurrency, the system must ensure that enough kernel candidates become GPU resident quickly. Under the existing per-command process model, however, each command first initializes the GPU and creates a context. These operations acquire a driver-level lock shared across every GPU in the node, so commands initialize one at a time even when they target different GPUs: while one command creates its context, the others wait on assigned but idle GPUs (Figure 2c). Command admission therefore remains serialized, significantly limiting off-region concurrency.

**Requirements.**  Building an efficient system that implements region-granular exclusivity for concurrent and faithful kernel benchmarking has four requirements:

- •

**R1 (boundary).** The system should provide a simple interface for the agent or scaffold author to mark the complete region without modifying the kernel under test, and enforce the supplied boundary throughout the command.

- •

**R2 (fidelity).** The system should keep reported timings close to uncontended runs and limit distortion of candidate rankings.

- •

**R3 (throughput).** The service must keep multiple commands resident per GPU and overlap their off-region work without allowing node-wide GPU initialization and context creation to serialize admission.

- •

**R4 (heterogeneity).** The same region interface and isolation contract must hold on diverse hardware, specifically NVIDIA and AMD GPUs, even when their enforcement mechanisms differ.

## 3. System Overview

KREX is a multi-tenant runtime for concurrent kernel agent benchmarking that provides region-granular exclusivity. It accepts commands whose programs contain explicitly marked critical regions. During these regions, the runtime protects GPU execution and CPU cores from competing tenants. When no command on a GPU is executing a marked region, the runtime allows commands on that GPU to execute concurrently. Users only mark the code that needs exclusivity while the runtime manages resource allocation and coordinates exclusive access.

**Workflow.**  Figure 3 follows a command from region marking to execution. Regions are marked before command submission in one of two ways (Figure 3a). In the _agent-marked_ case, the agent writes the complete program, including the benchmarking script, and marks its regions. In the _scaffold-marked_ case, the agent supplies only the kernel; the scaffold author marks the regions in a fixed benchmarking script that the agent cannot modify.

Each command runs in a _client process_, and the _dispatcher_ pairs it with an available _context process_ from the pool. The client executes the candidate program and forwards its GPU calls to the context process, which holds the GPU context and submits those calls to the driver. The context process persists across commands, allowing its GPU context to be _reused_ rather than recreated for each command.

When a command enters a region, KREX first blocks new GPU submissions from other tenants on that GPU, then drains their outstanding GPU work, and finally freezes their process trees (Figure 3b). Physical CPU cores are partitioned into _disjoint per-GPU slices_ throughout execution, preventing tenants on different GPUs from competing for the same cores. Within a slice, the measuring command’s submitting threads are pinned to reserved cores before timing. On region exit, the runtime thaws the other tenants and reopens submissions, allowing them to resume execution. Concurrent execution is allowed when no command on a GPU is in a region (Figure 3c). Context reuse sustains this concurrency by avoiding repeated, serialized GPU context creation (§2.2).

These mechanisms address the requirements in §2.3 as follows. **R1 (boundary):** _Region marking_ lets agents and scaffold authors express measurement boundaries through a one-line API (§4.1). **R2 (fidelity):** _In-region exclusivity_ excludes competing GPU work and protects the CPU threads that submit the measurement’s GPU calls (§4.2). **R3 (throughput):** _Off-region concurrency_ overlaps commands outside regions, while the persistent context pool pays context creation costs at startup or recovery rather than on every command (§4.3). **R4 (heterogeneity):** Vendor-specific adaptations implement the shared region protocol on NVIDIA and AMD (§5).

## 4. Design Mechanisms

In this section, we describe the design mechanisms in detail, following the roadmap given in §3.

### 4.1. Region Marking

In KREX, critical regions must be marked before command submission. This is done with a simple context manager, `region.critical()`. KREX then establishes exclusivity for the enclosed code at runtime (§4.2).

**Why boundaries cannot be inferred.**  A region should hold all measurement code and nothing more: too broad, it reserves the GPU for work that tolerates sharing and costs concurrency; too narrow, it leaves measurement code exposed to contention and reports a distorted duration. Where that boundary falls differs across commands. Marking only the code between timing calls excludes the warm-up loop, which precedes the timed loop to complete hidden initializations and stabilize cache state; marking every loop to capture the warm-up pulls in correctness checks. Region sizes span orders of magnitude, from a loop that relaunches a single kernel to an entire MoE forward pass of many kernels. Some measurements are implicit in the calling code, as when an autotuner profiles internally, and never appear as a timed loop. The boundary follows the intended measurement, which the code does not state.

**Why authors supply them.**  We therefore require explicit region marking given by the code author, rather than infer regions automatically from code that may not capture the author’s measurement intent. Region marks are supplied in two ways (Figure 3a). When an agent writes the complete program, including both the kernel and the benchmarking script, it also marks the regions. When a fixed benchmarking scaffold is used to prevent the agent from modifying the evaluation procedure, the agent submits only the generated kernel, and the scaffold author marks the regions in advance. Letting code declare what a lower layer cannot infer is established practice: Linux’s `madvise` (Linux man-pages project, 2026a) and `posix_fadvise` (Linux man-pages project, 2026b) pass down access patterns, and applications have long disclosed I/O intent to guide prefetching and caching decisions a file system cannot make on its own (Patterson et al., 1995; Cao et al., 1994).

Letting agents mark regions also keeps a wrong boundary where it can be repaired. As the boundary reflects the agent’s intended measurement, if the results contradict what the agent expected, it may revise the mark, just as it repairs a kernel it wrote. By contrast, a boundary derived by an external tool is invisible to the agent, which charges the resulting measurement error to its composed kernel and has no mark to correct. In the absence of a reliable analytical method for identifying region boundaries, KREX therefore relies on the author’s marks in this setting.

### 4.2. In-Region Exclusivity

When a tenant enters a region, other tenants may still have GPU work executing or queued, and may continue submitting more. The region must exclude both previously submitted work and new submissions. Moreover, device exclusivity alone is insufficient as _contention on the CPU_ can delay the threads that submit successive GPU operations and kernels, increasing the measured kernel duration as well. Therefore, KREX combines GPU exclusivity with CPU protection for the threads that drive the measurement. Figure 4 walks through this protocol in eight steps, which we reference by circled number for the remainder of this subsection. For simplicity, we refer to the tenant granted region admission as the _holder_, while other tenants on the same GPU are its _siblings_. The client process runs the candidate program submitted for benchmarking; on NVIDIA, a driver shim forwards its GPU calls to a context process that owns the GPU context (§4.3). We describe the GPU protocol in terms of these context processes; on AMD, a runtime-loaded hook executes the same protocol directly in the client process (§5).

Figure 4. Region entry and exit on one GPU.

**GPU exclusivity.**  A region requires that no other tenant on the same GPU submit work while it runs and that all work those tenants submitted earlier has completed before it starts. To enter a region, the tenant’s context process acquires a region lock from its GPU’s _coordinator_, which admits one tenant at a time

**1**

. The holder’s context process then atomically claims a shared-memory _gate_, recording the holder’s identity and a unique _epoch_ for this entry

**2**

. Each context process registers before initializing or submitting GPU work so the holder can identify all processes to drain. Registration is serialized with gate closure: processes admitted before closure are included in the drain, while later arrivals must wait for the gate to reopen before using the GPU. The registration entries for the processes being drained cannot be reassigned to replacement processes until the region ends.

To facilitate draining, each context process maintains an _in-flight counter_ for GPU operations in the host submission path. Before issuing an operation that may leave work on the GPU (e.g., a kernel launch or async `memcpy`), the submitting thread increments the counter and checks the gate. If another tenant is holding the gate, it retracts the increment and parks until the gate state changes, issuing nothing and consuming no CPU while blocked. Otherwise, it issues the call and decrements the counter on return, including error returns. With ordered atomic accesses, incrementing before checking the gate ensures that a racing submission is either covered by the drain or blocked before reaching the driver. Context creation and cleanup follow the same _counter-and-gate_ protocol: the counter makes the drainer wait for admitted context changes to finish, while the gate prevents siblings from creating or cleaning up contexts during the region.

After closing the gate, the holder’s context process wakes a background drainer thread in each sibling context process, independently of client activity

**3**

. Each drainer captures the epoch and waits for its process’s counter to reach zero. A zero counter only indicates that host submission has finished while asynchronously submitted GPU work may still be queued or executing. The drainer therefore synchronizes all contexts owned by its process, including candidate-created secondary contexts, keeping their handles valid until synchronization returns. After all context synchronizations succeed, the drainer acknowledges completion by publishing the captured epoch in shared memory. The holder’s context process polls these acknowledgements and the in-flight counters, proceeding only when every sibling has acknowledged the current epoch and has a zero counter. Matching epochs prevents a previous region’s confirmation from being mistaken for completion of newly submitted work.

**CPU exclusivity.**  Blocking GPU submissions alone does not stop siblings from importing frameworks, compiling kernels, or generating inputs on the CPU. However, these activities can interfere with in-region measurement by preempting the holder’s GPU-submitting threads, delaying GPU submissions. KREX therefore freezes sibling process trees once their GPU work has drained

**4**

. The drain must finish before siblings are frozen so their threads can complete outstanding driver calls and context synchronization. Specifically, each candidate is placed in a per-tenant freezer `cgroup` at process creation, allowing KREX to pause the client and its subprocesses without waiting for client-side registration. For example, a client may execute `import` `torch` before registering with the coordinator. The `cgroup` allows KREX to pause the client during this import, whereas a scheme that freezes only registered clients would leave it running.

Tenants assigned to other GPUs must also be kept from competing for the holder’s cores without freezing their process trees. Therefore, in KREX, each GPU is assigned a _disjoint slice_ of physical CPU cores local to its NUMA node, and all of its tenants are confined to that slice. Within each slice, dedicated cores are reserved for the threads that submit GPU work when any tenant is in-region. This fixed partition prevents a tenant with high CPU demands from running on idle cores assigned to another GPU and interfering with its in-region measurement. The slice size determines the CPU capacity available to tenants of each GPU and is configured at deployment. §5 describes how these CPU boundaries are enforced.

**Region entry and exit.**  After completing the GPU and CPU isolation steps above, KREX performs the final preparation for measurement

**5**

. It flushes L2 cache with a `memset` over an L2-sized buffer and pins the holder’s submitting threads to the cores reserved within its GPU’s CPU slice. The flush removes cache state left by siblings, while pinning protects the submission threads from CPU contention that could inflate the measured kernel duration. If synchronization fails, the entry request is canceled or times out, gate ownership is lost, or a participant dies during entry, the request fails without starting measurement. Otherwise, the holder proceeds to execute the timed code

**6**

.

Normal region exit begins when the timed code finishes. The holder’s context process first waits for all GPU calls during the region to finish host-side submission. After that, it thaws its siblings

**7**

. Only after thawing is complete does it reopen the gate and release the region lock

**8**

. If the lock were released before thawing finished, the next holder could acquire it and freeze the same sibling processes. The previous holder’s delayed thaw could then undo the new holder’s freeze, allowing those processes to compete for CPU time during the new holder’s measurement.

If the holder dies before completing this exit sequence, the _dispatcher_ (Figure 3) takes over cleanup. It first confirms that the holder’s admitted GPU work has ended, then thaws the siblings frozen by that holder before reclaiming the gate. To prevent recovery from racing with normal exit, KREX serializes the two paths for each context process so they cannot modify the gate and freeze state concurrently. It also binds cleanup to the original holder and entry epoch, preventing delayed recovery from reopening a later entry’s gate or undoing its CPU freeze. After a failed entry or a holder’s death, reclaiming the gate alone does not make the GPU ready for a new measurement. KREX must first finish cleanup and restore the affected GPU resources to a usable state. If a context becomes unusable, KREX retires and replaces it as part of recovery (§4.3).

### 4.3. Off-Region Concurrency

Region-granular exclusivity allows the work outside one candidate’s regions to concurrently execute with work from other candidates on the same GPU. However, a command that creates its own GPU context pays for GPU initialization and context creation, which acquire a driver-level lock shared across the node. These operations take hundreds of milliseconds per command, and the shared lock serializes them even across different GPUs (§2.2). Simply running more commands concurrently therefore does not remove this bottleneck if each command creates its own context.

**Context pool.**  To eliminate this recurring initialization tax, KREX reuses GPU contexts across commands by separating their lifetime from that of candidate programs. Each candidate still runs in its own client process. Each GPU context is held by a dedicated _context process_ that remains alive across commands and serves candidates sequentially. KREX creates a fixed pool of these contexts and their owning processes for each GPU at startup instead of creating a new context for every command. The client process can exit independently of the persistent context process, allowing the context to be reused after the candidate exits.

For each incoming command, the dispatcher pairs its client process with a free context process on the least-loaded GPU. Pairing occurs only at candidate boundaries and requires a control-plane round trip rather than context creation. Once the pair is connected, GPU calls do not pass through the dispatcher. If the pool is full, the dispatcher parks the client server-side rather than requiring repeated acquisition requests. This avoids the excessive acquisition requests that halved region throughput in an early deployment.

A shim in the client process interposes on the driver API, including dynamically resolved driver entry points, and forwards calls to the paired context process through shared-memory remote procedure calls (RPCs). This interposition preserves compatibility with unmodified candidate code. Unsupported calls fail explicitly rather than bypassing the pool. The context process also enforces GPU exclusivity for that candidate, as described in §4.2. This separation removes repeated context creation from the normal command path. However, context reuse introduces two challenges: RPC overhead can perturb measurements, and retained device state requires cleanup and fault recovery between commands.

Figure 5. One timed loop under native execution (top) and KREX with asynchronous forwarding (bottom).

**Preserving measurement fidelity.**  RPC overhead can delay GPU submissions and introduce gaps between kernels inside the timed loop. KREX reduces this overhead through three mechanisms:

_1) Minimal shared-memory transport._ The client and context process communicate through two single-producer, single-consumer shared-memory ring buffers. A kernel launch requires one fixed-layout ring entry, while bulk data moves through registered shared-memory areas accessible to both processes.

_2) Asynchronous forwarding._ KREX reduces RPC overhead by using one-way forwarding for calls that do not require a synchronous reply. For example, kernel launches use fire-and-forget requests: the client submits the request without waiting for a reply, allowing forwarding to overlap with GPU execution (Figure 5). Timing events and synchronization operations instead use request–reply communication. Asynchronous forwarding may still add transport delay to the measured interval, but this delay is typically negligible relative to the interval.

_3) Spin–park waiting policy._ Under this policy, threads spin briefly for a ring entry and park on a `futex` only if no entry arrives within the spinning interval. An entry that arrives during the spinning interval can be consumed immediately without a thread wake-up that costs several microseconds. Blocking on every wait would add percent-level measurement overhead to a launch-dense timed iteration due to frequent wake-ups. If the wait persists over a given time threshold, the thread parks to yield CPU resources.

**Context cleanup and fault recovery.**  Context reuse carries device state across command boundaries, and the context process must explicitly clean up that state upon command exit. After a candidate finishes, its context process releases all of the candidate’s allocated resources such as memory allocations, host registrations and loaded modules. KREX retains the GPU context and a content-addressed library cache, and then synchronizes the device to check whether the context remains usable. If this health check fails because of an unhandled error such as a sticky launch error or an unfinished graph capture, the dispatcher retires and replaces the context process rather than assigning it another candidate. A background check also detects clients that terminate unexpectedly or exceed their execution time limit, in which case it applies the same recovery rule to the context processes they paired with. If a candidate completes normally and cleanup finishes without errors, the context process will be reused to serve the next candidate. Therefore, a candidate failure is confined only to that run and can be recovered by a simple context-process respawn.

## 5. Implementation

KREX supports NVIDIA and AMD GPUs with about 20,000 lines of C++ for GPU-call interception and dispatch. The dispatcher, per-GPU coordinators, and kernel-evaluation service use 4,800 lines of Python outside the GPU-call path. Another 41,000 lines of C++ CUDA and NVML forwarding stubs are machine generated from annotated headers to avoid hand-written marshalling for new entry points.

The NVIDIA and AMD implementations follow the same region protocol in §4.2 but differ in interception, draining, and freezing. On NVIDIA, the gate is implemented in the context process’s RPC dispatch loop. On AMD, the gate can be implemented either in the same pooled path or in a tools library loaded by ROCm at startup inside the tenant process. The library patches the runtime dispatch table to intercept each queue’s kernel launches. KREX provides both implementations and exposes them as configuration options. Unlike NVIDIA’s host-submission counter, AMD’s counter tracks device completion: the counter is incremented on entry to each operation and decremented by a polling thread when the operation’s completion signal fires. The holder waits for sibling counters to reach zero without sibling-side context synchronization or dedicated drainer threads. On AMD, tenants are added to freezer cgroups only after initialization because freezing during initial memory registration causes failures on the evaluated system.

## 6. Evaluation

Our evaluation answers five questions: **(Q1)** how long benchmarking commands run and what fraction of their execution time is spent in critical regions (§6.2); **(Q2)** how much throughput KREX gains over command-granular exclusivity (§6.3); **(Q3)** how closely its timings and candidate rankings match uncontended execution (§6.4); **(Q4)** how individual components and configuration choices affect the throughput–fidelity trade-off (§6.5); and **(Q5)** how GPU-call forwarding affects measured kernel duration (§6.6).

### 6.1. Experimental Setup

**Testbed.**  We evaluate KREX on two testbed platforms each containing two 8-GPU nodes, for a total of 16 NVIDIA H20 and 16 AMD MI308X GPUs.

**Workloads.**  We evaluate KREX by replaying more than 20k benchmarking commands (16k on NVIDIA and 4k on AMD) collected from real kernel-agent runs. To collect these traces, we integrate KREX with Atrex Kernel Agent (Yang et al., 2026; Alibaba Group, 2026a) and kernel-design-agents (NVlabs, 2026) on NVIDIA, and GEAK (AMD-AGI, 2025) on AMD. We run these agents on tasks from three kernel benchmarks: KernelBench (KB) (Ouyang et al., 2025), Atrex-Bench (AB) (Yang et al., 2026; Alibaba Group, 2026b), and FlashInfer-Trace (FT) (FlashInfer Team, 2026), and record every benchmarking command together with its associated source code for replay.

**Baselines.**  We compare four baselines. The _native_ baseline provides command-granular exclusivity by running one command per GPU without KREX. _KREX-serial_ runs one command per GPU through KREX to assess the runtime’s effect without concurrent sharing. The full _KREX_ configuration runs concurrent commands with region-granular exclusivity. The _ungated_ configuration runs concurrent commands without region protection to evaluate throughput and measurement fidelity under unprotected sharing. We define _command concurrency_ as the number of concurrent commands per GPU. Unless otherwise specified, KREX and _ungated_ use a command concurrency of 16 on H20 and 4 on MI308X, with MPS (NVIDIA Corporation, 2024a) enabled for KREX on H20.

### 6.2. Workload Characterization

Figure 6. Distributions of workloads. **(a)** Command durations on two GPU models (log x-axis); **(b)** critical-region percentages of commands sampled on H20.

Figure 6a shows the distribution of command durations in the recorded agent sessions, with medians of 10.2 s on NVIDIA and 17.7 s on AMD. These durations reflect how long each command reserves the GPU under command-granular exclusivity. To quantify the fraction of execution time spent in critical regions, we also analyze 1069 commands from one hour of KREX-serial execution on H20. For each command, we sum the time spent in all of its critical regions. Figure 6b shows that the median region fraction is only $12\%$, and $73\%$ of commands spend less than $25\%$ of their execution time in regions. Median fractions vary across suites but remain below $25\%$: $4.4\%$ for KernelBench, $18.2\%$ for FlashInfer-Trace, and $22.7\%$ for Atrex-Bench. These results indicate substantial off-region work that KREX can overlap across commands.

### 6.3. Throughput

Figure 7. Benchmarking throughput.

To measure benchmarking capacity, we conduct one-hour saturated replays with all baselines receiving the same command stream within each platform. This replay excludes variability from agent reasoning and LLM response latency, allowing us to measure the benchmarking system’s throughput in isolation. We report throughput per 8-GPU node.

On H20 (Figure 7a), KREX delivers 54.8 commands/min (cmds/min). This is $3.4\times$ the throughput of native at 16.0 cmds/min and $3.1\times$ that of KREX-serial at 17.5 cmds/min. Note that KREX-serial outperforms native by about $9\%$ because context reuse removes repeated context-creation overhead. KREX additionally overlaps commands outside their marked regions, where context reuse becomes more important at higher concurrency, as creating more GPU contexts exacerbates the context-creation bottleneck. Unexpectedly, ungated GPU sharing achieves only 41.9 cmds/min at the same command concurrency, below KREX’s throughput despite running without protection. This is because KREX uses MPS to further improve off-region concurrency. We discuss the effect of MPS in detail in §6.5.

On MI308X (Figure 7b), KREX delivers 50.4 cmds/min. This is $2.6\times$ the throughput of native, which settles at 19.4 cmds/min. KREX-serial achieves nearly the same throughput as native because we disable context pooling on MI308X, forgoing its throughput benefits to avoid the greater fidelity loss it causes compared with H20. Ungated achieves a higher throughput of 74.4 cmds/min ($3.8\times$ native), but at the cost of substantially worse measurement fidelity, rendering its measurements unreliable for kernel optimization.

### 6.4. Measurement Fidelity

Figure 8. CDFs of timing ratios to native for commands with native kernel duration $>1$ ms. Main plots use log x-axes; insets show x=0.97–1.15 on linear axes.

High throughput is useful only if measurements remain faithful for kernel optimization. We evaluate measurement fidelity by comparing reported kernel durations and candidate rankings against native execution. For kernel durations, we measure how much reported timings exceed their native references using the p95 timing inflation, denoted by $P$, where

$$
P=\mathrm{p95}(r)-1,\qquad r=\frac{t_{\mathrm{measured}}}{t_{\mathrm{native}}}. \tag{1}
$$

Here, $t_{\mathrm{measured}}$ and $t_{\mathrm{native}}$ are each command’s reported kernel duration and native reference duration, respectively. We report $P$ as a percentage; values closer to zero indicate less timing inflation at the 95th percentile, capturing the upper tail rather than only the typical shift. Because native measurements also vary across runs, we use a second native run as a control to distinguish sharing-induced distortion from run-to-run variation. We restrict the comparison in Figure 8 to commands with native kernel duration $>1$ ms to reduce the influence of measurement noise, since even native execution exhibits substantial run-to-run variation for shorter kernels. We separately analyze measurement fidelity across kernel durations in Figure 9.

With the throughput configurations of Figure 7, KREX achieves $P=2.5\%$ on H20 and $2.4\%$ on MI308X, compared with $154\%$ and $150\%$ for ungated, respectively (Figure 8). For comparison, native and KREX-serial have $P=0.9\%$ and $1.2\%$ on H20, and $3.2\%$ and $1.6\%$ on MI308X, respectively. Thus, KREX combines the throughput gains in the preceding section with p95 timing inflation close to that of native execution, whereas ungated sharing substantially inflates measured durations.

KREX preserves typical timings as well as limiting upper-tail inflation. Median timing ratios for native, KREX-serial, and KREX span 0.997–1.000 on H20 and 0.993–0.997 on MI308X, compared with 1.331 and 1.032 for ungated, respectively. Across the same three configurations, $93.6$–$97.1\%$ of timing ratios on H20 and $93.3$–$94.5\%$ on MI308X fall within $5\%$ of the native reference, compared with $11.0\%$ and $53.8\%$ for ungated, respectively.

Figure 9. Timing ratios by kernel duration (log y-axes); boxes: p25–p75; whiskers: p05–p95; ticks: medians.

**Fidelity across kernel durations.**  Figure 9 groups timing ratios by kernel duration under native execution on H20 and MI308X. For the two duration bands at 1 ms and above, KREX’s $P$ ranges from $1.2$–$3.0\%$ on H20 and $0.8$–$2.5\%$ on MI308X, while ungated exceeds $100\%$ in every band on both platforms. Shorter kernels require separate consideration: below 0.1 ms, even the native repeat has $P=12.1\%$ on H20 and $7.6\%$ on MI308X, so distortion at this scale cannot be attributed solely to sharing. §6.6 separately examines how RPC forwarding affects measured duration.

**Candidate rankings.**  Beyond individual timing accuracy, we assess whether measurements preserve candidate rankings within an agent trajectory, comprising all candidates during an agent’s complete session for a single kernel task. We replay each trajectory under native, KREX, and ungated on H20 and rank its candidates by their measured kernel durations. We use the first native replay as the reference for all comparisons, and compare a second native replay, KREX, and ungated against it. The second native replay (native repeat) captures run-to-run variation. Figure 10 reports these comparisons at the pairwise and trajectory levels. For each candidate pair within a trajectory, we compute its native kernel-duration gap from the first native replay: the absolute difference between the two candidates’ durations divided by the smaller one. For example, a pair with durations of 1.0 and 1.1 ms in the first native replay has a $10\%$ gap. Figure 10a groups all such pairs by this gap and reports the fraction of pairs whose ordering differs from the reference ordering. Grouping by gap distinguishes near-tied pairs, whose orderings are noise-sensitive, from pairs with larger gaps. KREX’s flip rate stays within three percentage points of the native repeat in every group. Figure 10b plots the CDF of per-trajectory Kendall’s $\tau_{b}$ (Kendall, 1938; Kendall, 1945) between measured and reference candidate rankings. Values closer to 1 indicate stronger agreement. Median $\tau_{b}$ is 0.857 for KREX, 0.820 for the native repeat, and 0.432 for ungated. Together, these results show that KREX achieves pairwise and trajectory-level ranking agreement close to that of the native repeat.

Figure 10. **(a)** Pairwise ordering-flip rates grouped by relative kernel-duration gap in the first native replay. **(b)** CDFs of per-trajectory Kendall’s $\tau_{b}$; ticks: medians. Both panels use the first native replay as the reference.

### 6.5. Ablation and Sensitivity Study

To separate the effects of GPU protection, CPU protection, MPS, and command concurrency, Figure 11 compares the throughput and $P$ of ungated, gate-on-GPU, and KREX at varying command concurrency levels on H20 and MI308X. Ungated provides no region protection; gate-on-GPU protects GPU regions only; and KREX additionally freezes sibling processes to protect host-side execution (§4.2). We also compare configurations with and without MPS on H20.

Figure 11. Throughput versus $P$ (log x-axes). Lines connect command concurrency 1, 2, 4, 8, and 16 in order; hollow markers indicate MPS on. Stars mark native and KREX.

On H20 at a command concurrency of 16 with MPS on, the measured $P$ is $23.87\%$ for ungated, $4.63\%$ for gate-on-GPU, and $2.45\%$ for KREX, at 60.7, 50.5, and 54.8 cmds/min, respectively. GPU protection provides most of the fidelity improvement; adding CPU protection further reduces timing inflation while also increasing throughput in this configuration. The same fidelity improvement is also observed on MI308X at a command concurrency of 8, with measured $P$ of $495.3\%$, $8.6\%$, and $7.6\%$, respectively. At a command concurrency of 2 or more, both protected configurations have lower timing inflation than ungated on both platforms.

MPS increases KREX’s throughput with little change in timing inflation. On H20 at a command concurrency of 16, enabling MPS raises throughput from 44.2 to 54.8 cmds/min, a $24\%$ gain, while $P$ rises from $2.23\%$ to $2.45\%$.

Command concurrency determines how much throughput KREX gains and how much measurement fidelity it sacrifices. On H20 with MPS on, increasing command concurrency from 1 to 16 raises throughput from 17.3 to 54.8 cmds/min; $P$ is $1.44$–$2.21\%$ at a command concurrency of up to 8 and reaches $2.45\%$ at 16. A command concurrency of 16 with MPS yields the highest measured KREX throughput on H20. On MI308X, command concurrency levels of 4, 8, and 16 yield 50.4, 60.1, and 52.2 cmds/min, with mean $P$ of $2.15\%$, $7.61\%$, and $77.65\%$, respectively. A command concurrency of 8 increases throughput at higher distortion, while 16 worsens both metrics relative to 8. We therefore choose a command concurrency of 16 with MPS on H20 and the lower-distortion setting of 4 on MI308X.

### 6.6. Impact of GPU-Call Forwarding

Figure 12. Kernel-duration shifts relative to native’s median. Ticks: medians; boxes: p25–p75; whiskers: p05–p95.

We measure forwarding’s net effect on reported kernel duration, rather than individual RPC execution costs. Figure 12 compares duration shifts relative to native’s median, using 896 measurements of the same candidate under each configuration: native, KREX-serial, gate-on-GPU, and KREX, with single-shot (left) and median-of-ten (right) timing. The KREX-serial median is $64\,\mu$s below native under single-shot timing and $56\,\mu$s below under median-of-ten. These small negative shifts may reflect run-to-run variation rather than a reduction in kernel execution time. Under single-shot timing, gate-on-GPU and KREX shift the median by $62\,\mu$s ($0.2\%$) and $28\,\mu$s ($0.1\%$), respectively. Adding CPU protection lowers the median shift under both protocols and reduces the p95 shift from $840$ to $296\,\mu$s under single-shot timing and from $264\,\mu$s to $238\,\mu$s under median-of-ten.

## 7. Discussion and Limitations

**Trust and region boundaries.**  KREX assumes cooperative candidates. The pool’s timeouts and reclamation limit abuse but do not prevent it. Regions are marked by the benchmarking code’s author, whether an agent generating the script or a developer providing a fixed benchmarking scaffold. KREX enforces exclusivity within the marked boundaries but does not validate their correctness. Even with correct marks, timing fidelity is supported by empirical measurements without a theoretical worst-case error bound.

**Device-wide control.**  Some operations require control beyond regions. Clock settings, for example, affect all tenants and must be managed at deployment level. When a command requires device-wide control, KREX conservatively grants it a whole-device lease, suspending pooled work on that GPU while the command runs natively without the shim.

**Resource scheduling and failure recovery.**  KREX uses slot-based admission and provides no region-access fairness guarantee. Future work includes scheduling by GPU memory and CPU core demands, and fair region admission to prevent starvation when commands monopolize critical regions. Recovery handles individual candidate failures, but dispatcher failure interrupts service and requires restarting the pool and resubmitting in-flight evaluations, motivating potential fail-over mechanisms.

**Generalization.**  Beyond kernel-agent benchmarking, region-granular exclusivity could support other GPU-based self-improvement workflows that select generated implementations using performance measurements, provided measurement boundaries can be marked explicitly and the surrounding work tolerates sharing. We also plan to extend KREX to multi-GPU candidates and multi-node pools.

## 8. Related Work

**GPU sharing and remoting.**  GPUs are shared at three levels. _Time-sharing_ alternates whole contexts on a device, at hypervisor-chosen quanta in NVIDIA’s time-sliced vGPU (NVIDIA Corporation, 2026) or with faster, finer-grained switching in software (Bai et al., 2020; Wu et al., 2023). _Spatial sharing_ runs tenants concurrently: MPS merges processes into one context and MIG partitions a device into isolated instances (NVIDIA Corporation, 2024a; NVIDIA Corporation, 2024b), and a line of systems builds on these to schedule, preempt, or right-size kernels for co-located inference (Han et al., 2022; Ng et al., 2023; Strati et al., 2024; Chow et al., 2023; Zhang et al., 2025b; Yu et al., 2025). _Cluster schedulers_ place and pack jobs across shared GPUs (Xiao et al., 2018; Xiao et al., 2020; Gu et al., 2019; Narayanan et al., 2020; Hu et al., 2023). _API remoting_ forwards GPU calls across processes, VMs, or machines for remote access or consolidation (Duato et al., 2010; Shi et al., 2009; Giunta et al., 2010; Eiling et al., 2022; Yu et al., 2020).

**Kernel agents.**  AlphaEvolve (Novikov et al., 2025), CUDA Agent (Dai et al., 2026), CUDA-L2 (Su et al., 2025), and GEAK (Wang et al., 2025) generate and optimize GPU kernels, while vendor work studies how to guide kernel agents (Sastry Hari et al., 2026). Tensor compilers such as TVM (Chen et al., 2018a) and Tensor Comprehensions (Vasilache et al., 2018) automate kernel optimization, and autotuners likewise search kernel spaces through measurement (Chen et al., 2018b; Zheng et al., 2020). These approaches choose which candidates to evaluate; KREX addresses how to execute their benchmarking concurrently while preserving measurement fidelity, rather than proposing another search strategy.

**Kernel benchmarking and measurement.**  KernelBench evaluates generated kernels on exclusive GPUs (Ouyang et al., 2025), competition platforms use dedicated runners (Zhang et al., 2025a), agent benchmarks isolate task workspaces (Younesian et al., 2026), and industrial systems profile in isolated environments (Liao et al., 2025). FastKernels (Oliaro et al., 2026) evaluates generated kernels under production serving conditions; its focus on compatibility with serving interfaces differs from our focus on measurement fidelity under GPU sharing. Timing routines such as Triton’s `do_bench` (Tillet et al., 2019) address measurement within a benchmarking harness. Work on environmental bias (Mytkowicz et al., 2009) and layout randomization (Curtsinger and Berger, 2013) further highlights the importance of measurement conditions. Statistical benchmarking methods address experimental design and uncertainty (Hoefler and Belli, 2015; Kalibera and Jones, 2013). KREX complements these methods by excluding competing work during marked regions while allowing concurrency elsewhere.

## 9. Conclusion

In this paper, we showed that kernel agent benchmarking need not trade GPU utilization for measurement fidelity: only critical regions must run alone. We presented KREX, a runtime system for concurrent kernel agent benchmarking that realizes this insight with region-granular exclusivity. KREX drains competing GPU work and freezes sibling host processes inside regions while overlapping commands and reusing persistent GPU contexts outside them to avoid repeated, serialized initialization. Evaluations showed that KREX delivers up to $3.4\times$ the throughput of command-granular exclusivity at a negligible timing inflation, preserving the relative performance signals that guide the agent’s search.

## Acknowledgments

The authors used an AI assistant for prose editing. All technical content was authored and verified by the human authors.

## References

- Adams et al. (2019) A. Adams, K. Ma, L. Anderson, R. Baghdadi, T. Li, M. Gharbi, B. Steiner, S. Johnson, K. Fatahalian, F. Durand, and J. Ragan-Kelley Learning to optimize Halide with tree search and random programs. ACM Transactions on Graphics 38 (4), pp. 1–12. External Links:
- Alibaba Group (2026a) Alibaba Group AKA: atrex kernel agent. Note: `https://github.com/alibaba/atrex-kernel-agent`
- Alibaba Group (2026b) Alibaba Group Atrex-bench: end-to-end operator generation benchmark for multiple DSLs. Note: `https://github.com/alibaba/atrex-bench`
- AMD-AGI (2025) AMD-AGI GEAK: generating efficient AI-centric kernels. Note: `https://github.com/AMD-AGI/GEAK`
- Bai et al. (2020) Z. Bai, Z. Zhang, Y. Zhu, and X. Jin PipeSwitch: fast pipelined context switching for deep learning applications. In 14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20), pp. 499–514. External Links:
- Cao et al. (1994) P. Cao, E. W. Felten, and K. Li Implementation and performance of application-controlled file caching. In Proceedings of the 1st USENIX Symposium on Operating Systems Design and Implementation (OSDI), External Links:
- Chen et al. (2018a) T. Chen, T. Moreau, Z. Jiang, L. Zheng, E. Yan, H. Shen, M. Cowan, L. Wang, Y. Hu, L. Ceze, C. Guestrin, and A. Krishnamurthy TVM: an automated end-to-end optimizing compiler for deep learning. In 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18), pp. 578–594. External Links:
- Chen et al. (2018b) T. Chen, L. Zheng, E. Yan, Z. Jiang, T. Moreau, L. Ceze, C. Guestrin, and A. Krishnamurthy Learning to optimize tensor programs. In Advances in Neural Information Processing Systems (NeurIPS), External Links:
- Chow et al. (2023) M. Chow, A. Jahanshahi, and D. Wong KRISP: enabling kernel-wise RIght-sizing for spatial partitioned GPU inference servers. In 2023 IEEE International Symposium on High-Performance Computer Architecture (HPCA), External Links:
- Curtsinger and Berger (2013) C. Curtsinger and E. D. Berger Stabilizer: statistically sound performance evaluation. In Proceedings of the 18th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), External Links:
- Dai et al. (2026) W. Dai, H. Wu, Q. Yu, H. Gao, J. Li, C. Jiang, W. Lou, Y. Song, H. Yu, J. Chen, W. Ma, Y. Zhang, J. Liu, M. Wang, X. Liu, and H. Zhou CUDA agent: large-scale agentic RL for high-performance CUDA kernel generation. Note: arXiv preprint arXiv:2602.24286 External Links:
- Dao et al. (2022) T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré FlashAttention: fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems (NeurIPS), External Links:
- Duato et al. (2010) J. Duato, A. J. Peña, F. Silla, R. Mayo, and E. S. Quintana-Ortí RCUDA: reducing the number of GPU-based accelerators in high performance clusters. In International Conference on High Performance Computing & Simulation (HPCS), External Links:
- Eiling et al. (2022) N. Eiling, J. Baude, S. Lankes, and A. Monti Cricket: a virtualization layer for distributed execution of CUDA applications with checkpoint/restart support. Concurrency and Computation: Practice and Experience 34 (14). External Links:
- FlashInfer Team (2026) FlashInfer Team FlashInfer-trace. Note: `https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace`
- Giunta et al. (2010) G. Giunta, R. Montella, G. Agrillo, and G. Coviello A GPGPU transparent virtualization component for high performance computing clouds. In Euro-Par 2010 – Parallel Processing, External Links:
- Gu et al. (2019) J. Gu, M. Chowdhury, K. G. Shin, Y. Zhu, M. Jeon, J. Qian, H. Liu, and C. Guo Tiresias: a GPU cluster manager for distributed deep learning. In 16th USENIX Symposium on Networked Systems Design and Implementation (NSDI 19), pp. 485–500. External Links:
- Han et al. (2022) M. Han, H. Zhang, R. Chen, and H. Chen Microsecond-scale preemption for concurrent GPU-accelerated DNN inferences. In 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22), pp. 539–558. External Links:
- Hoefler and Belli (2015) T. Hoefler and R. Belli Scientific benchmarking of parallel computing systems: twelve ways to tell the masses when reporting performance results. In Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis (SC), pp. 73:1–73:12. External Links:
- Hu et al. (2023) Q. Hu, M. Zhang, P. Sun, Y. Wen, and T. Zhang Lucid: a non-intrusive, scalable and interpretable scheduler for deep learning training jobs. In Proceedings of the 28th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), External Links:
- Ivanov et al. (2021) A. Ivanov, N. Dryden, T. Ben-Nun, S. Li, and T. Hoefler Data movement is all you need: a case study on optimizing transformers. In Proceedings of Machine Learning and Systems (MLSys), External Links:
- Kalibera and Jones (2013) T. Kalibera and R. E. Jones Rigorous benchmarking in reasonable time. In Proceedings of the 2013 International Symposium on Memory Management (ISMM), External Links:
- Kendall (1938) M. G. Kendall A new measure of rank correlation. Biometrika 30 (1–2), pp. 81–93. External Links:
- Kendall (1945) M. G. Kendall The treatment of ties in ranking problems. Biometrika 33 (3), pp. 239–251. External Links:
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica Efficient memory management for large language model serving with PagedAttention. In Proceedings of the 29th Symposium on Operating Systems Principles (SOSP), External Links:
- Liao et al. (2025) G. Liao, H. Qin, Y. Wang, A. Golden, M. Kuchnik, Y. Yetim, J. J. Ang, C. Fu, Y. He, S. Hsia, Z. Jiang, D. Li, U. Pashkevich, V. Puvvada, F. Shi, M. Steiner, R. Xiao, L. Li, N. Yan, X. Yu, Z. Fang, R. Levenstein, K. Ho, H. Zhu, A. Hammond, R. Li, A. Mathews, K. Gondkar, A. Zainul-Abedin, K. Singh, H. Yu, W. Chi, B. Huang, S. Zhang, N. Weller, Z. Marine, W. Cook, C. Wu, and G. Liu KernelEvolve: scaling agentic kernel coding for heterogeneous ai accelerators at meta. Note: arXiv preprint arXiv:2512.23236 External Links:
- Linux man-pages project (2026a) Linux man-pages project madvise(2): give advice about use of memory. Note: Linux man-pages 6.19Accessed 2026-09 External Links:
- Linux man-pages project (2026b) Linux man-pages project posix_fadvise(2): predeclare an access pattern for file data. Note: Linux man-pages 6.19Accessed 2026-09 External Links:
- Mytkowicz et al. (2009) T. Mytkowicz, A. Diwan, M. Hauswirth, and P. F. Sweeney Producing wrong data without doing anything obviously wrong!. In Proceedings of the 14th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), External Links:
- Narayanan et al. (2020) D. Narayanan, K. Santhanam, F. Kazhamiaka, A. Phanishayee, and M. Zaharia Heterogeneity-aware cluster scheduling policies for deep learning workloads. In 14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20), pp. 481–498. External Links:
- Ng et al. (2023) K. K. W. Ng, H. M. Demoulin, and V. Liu Paella: low-latency model serving with software-defined GPU scheduling. In Proceedings of the 29th Symposium on Operating Systems Principles (SOSP), External Links:
- Novikov et al. (2025) A. Novikov, N. Vũ, M. Eisenberger, E. Dupont, P. Huang, A. Z. Wagner, S. Shirobokov, B. Kozlovskii, F. J. R. Ruiz, A. Mehrabian, M. P. Kumar, A. See, S. Chaudhuri, G. Holland, A. Davies, S. Nowozin, P. Kohli, and M. Balog AlphaEvolve: a coding agent for scientific and algorithmic discovery. Note: arXiv preprint arXiv:2506.13131 External Links:
- NVIDIA Corporation (2024a) NVIDIA Corporation Multi-process service (MPS). Note: Accessed 2026-08 External Links:
- NVIDIA Corporation (2024b) NVIDIA Corporation NVIDIA multi-instance GPU (MIG) user guide. Note: Accessed 2026-08 External Links:
- NVIDIA Corporation (2026) NVIDIA Corporation NVIDIA virtual GPU software user guide: changing scheduling behavior for time-sliced vGPUs and MIG-backed, time-sliced vGPUs. Note: `https://docs.nvidia.com/vgpu/latest/grid-vgpu-user-guide/`Accessed 2026-09
- NVlabs (2026) NVlabs Kernel design agents (kda). Note: `https://github.com/NVlabs/kda`
- Oliaro et al. (2026) G. Oliaro, Y. Fu, M. Jiang, O. Lu, J. Wang, Z. Jia, H. Zhang, and S. Rajbhandari FastKernels: benchmarking GPU kernel generation in production. Note: arXiv preprint arXiv:2605.23215 External Links:
- Ouyang et al. (2025) A. Ouyang, S. Guo, S. Arora, A. L. Zhang, W. Hu, C. Ré, and A. Mirhoseini KernelBench: can LLMs write efficient GPU kernels?. Note: arXiv:2502.10517 External Links:
- Patterson et al. (1995) R. H. Patterson, G. A. Gibson, E. Ginting, D. Stodolsky, and J. Zelenka Informed prefetching and caching. In Proceedings of the 15th ACM Symposium on Operating Systems Principles (SOSP), pp. 79–95. External Links:
- Sastry Hari et al. (2026) S. K. Sastry Hari, V. Balaji, S. Damani, Q. Huang, and C. Kozyrakis Improving efficiency of GPU kernel optimization agents using a domain-specific language and speed-of-light guidance. Note: arXiv preprint arXiv:2603.29010 External Links:
- Shah et al. (2024) J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao FlashAttention-3: fast and accurate attention with asynchrony and low-precision. In Advances in Neural Information Processing Systems (NeurIPS), External Links:
- Shi et al. (2009) L. Shi, H. Chen, and J. Sun VCUDA: GPU accelerated high performance computing in virtual machines. In IEEE International Symposium on Parallel & Distributed Processing (IPDPS), External Links:
- Strati et al. (2024) F. Strati, X. Ma, and A. Klimovic Orion: interference-aware, fine-grained GPU sharing for ML applications. In Proceedings of the Nineteenth European Conference on Computer Systems (EuroSys), pp. 1075–1092. External Links:
- Su et al. (2025) S. Su, X. Li, A. Wang, G. Wang, J. Li, and C. Shum CUDA-L2: surpassing cuBLAS performance for matrix multiplication through reinforcement learning. Note: arXiv preprint arXiv:2512.02551 External Links:
- Tillet et al. (2019) P. Tillet, H. T. Kung, and D. Cox Triton: an intermediate language and compiler for tiled neural network computations. In Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages (MAPL), External Links:
- Vasilache et al. (2018) N. Vasilache, O. Zinenko, T. Theodoridis, P. Goyal, Z. DeVito, W. S. Moses, S. Verdoolaege, A. Adams, and A. Cohen Tensor comprehensions: framework-agnostic high-performance machine learning abstractions. Note: arXiv preprint arXiv:1802.04730 External Links:
- Wang et al. (2025) J. Wang, V. Joshi, S. Majumder, X. Chao, B. Ding, Z. Liu, P. P. Brahma, D. Li, Z. Liu, and E. Barsoum GEAK: introducing triton kernel AI agent & evaluation benchmarks. Note: arXiv preprint arXiv:2507.23194 External Links:
- Wu et al. (2023) B. Wu, Z. Zhang, Z. Bai, X. Liu, and X. Jin Transparent GPU sharing in container clouds for deep learning workloads. In 20th USENIX Symposium on Networked Systems Design and Implementation (NSDI 23), External Links:
- Xiao et al. (2018) W. Xiao, R. Bhardwaj, R. Ramjee, M. Sivathanu, N. Kwatra, Z. Han, P. Patel, X. Peng, H. Zhao, Q. Zhang, F. Yang, and L. Zhou Gandiva: introspective cluster scheduling for deep learning. In 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18), External Links:
- Xiao et al. (2020) W. Xiao, S. Ren, Y. Li, Y. Zhang, P. Hou, Z. Li, Y. Feng, W. Lin, and Y. Jia AntMan: dynamic scaling on GPU clusters for deep learning. In 14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20), External Links:
- Yang et al. (2026) L. Yang, Y. Wang, S. Liang, L. Yang, D. Ying, C. You, R. Zhang, L. Wang, Y. Yu, G. Yang, and L. Zhang Are LLM-generated GPU kernels production-ready? a trace-driven benchmark and optimization agent. Note: arXiv preprint arXiv:2607.14541 External Links:
- Younesian et al. (2026) S. Younesian, W. Ouyang, S. Rafati, M. Rezagholizadeh, S. Zhou, J. Liu, Y. Liu, Y. Yang, H. Li, Z. Liu, D. Li, V. Appia, Z. Gu, and E. Barsoum AgentKernelArena: generalization-aware benchmarking of gpu kernel optimization agents. Note: arXiv preprint arXiv:2605.16819 External Links:
- Yu et al. (2020) H. Yu, A. M. Peters, A. Akshintala, and C. J. Rossbach AvA: accelerated virtualization of accelerators. In Proceedings of the 25th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS), External Links:
- Yu et al. (2025) H. Yu, S. Yao, and W. Wang ZipBatch: multi-tenant GPU batching with dual-resource regulation. In Proceedings of the 2025 ACM Symposium on Cloud Computing (SoCC), pp. 240–254. External Links:
- Zhang et al. (2025a) A. L. Zhang, M. Sirovatka, E. Schultheis, B. Horowitz, and M. Saroufim KernelBot: a competition platform for writing heterogeneous gpu code. In Championing Open-source Development in ML Workshop @ ICML, External Links:
- Zhang et al. (2025b) Y. Zhang, H. Yu, C. Han, C. Wang, B. Lu, Y. Li, Z. Jiang, Y. Li, X. Chu, and H. Li SGDRC: software-defined dynamic resource control for concurrent DNN inference on NVIDIA GPUs. In Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming (PPoPP), External Links:
- Zheng et al. (2020) L. Zheng, C. Jia, M. Sun, Z. Wu, C. H. Yu, A. Haj-Ali, Y. Wang, J. Yang, D. Zhuo, K. Sen, J. E. Gonzalez, and I. Stoica Ansor: generating high-performance tensor programs for deep learning. In 14th USENIX Symposium on Operating Systems Design and Implementation (OSDI 20), External Links:
