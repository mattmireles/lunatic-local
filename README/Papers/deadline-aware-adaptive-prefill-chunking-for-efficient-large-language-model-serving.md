# Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving

> **Paper metadata**
>
> - **Authors:** Siyu Song, Qi Bai, Jinbo Hao, Kai Li, Chenchen Wang, Jiayu Sun
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-09-07
> - **Identifier:** arXiv:2609.07883v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.07883v1)
> - **Ingest source:** `README/Papers/pdfs/deadline-aware-adaptive-prefill-chunking-for-efficient-large-language-model-serving.pdf` ([PDF](https://arxiv.org/pdf/2609.07883))
> - **Source SHA-256:** `0ce225253f3e9c4c8b650ad3563efb1543f37a5530fe3a303989f6dbb214b2b8`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [DeepSpeed-FastGen: High-throughput Text Generation for LLMs via MII and DeepSpeed-Inference](./deepspeed-fastgen-high-throughput-text-generation-for-llms-via-mii-and-deepspeed.md) — Compare chunk admission against the worst gap of an active decoder.
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](./taming-throughput-latency-tradeoff-in-llm-inference-with-sarathi-serve.md) — Compare chunk admission against the worst gap of an active decoder.
- **Papers:** [Decode-Latency Feedback Prefill: A Model-Free Controller and Its Generalization Limits](./decode-latency-feedback-prefill-a-model-free-controller-and-its-generalization.md) — cites this paper (arXiv:2609.07883)
- **Papers:** [VelServe: Taming Decode Jitters in LLM Inference with Tail-Calibrated Scheduling](./velserve-taming-decode-jitters-in-llm-inference-with-tail-calibrated-scheduling.md) — cites this paper (arXiv:2609.07883)

---

# Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving

**Siyu Song**<sup>1</sup>, **Qi Bai**<sup>2</sup>, **Jinbo Hao**<sup>3</sup>, **Kai Li**<sup>1</sup>, **Chenchen Wang**<sup>1</sup>, **Jiayu Sun**<sup>1</sup>

1School of Computer Science and Technology, Beijing Institute of Technology
2School of Computer Science and Engineering, Sun Yat-sen University
3School of Computer Engineering, Jiangsu Ocean University

## Abstract

Continuous batching improves large language model (LLM) serving throughput, but long prompt prefills can delay decode iterations and violate inter-token latency objectives. Chunked prefill mitigates this interference, yet its chunk size is normally fixed: small chunks protect decode latency but repeatedly pay launch overhead, while large chunks improve prefill efficiency but create latency spikes. We introduce SLOWEAVE, an online scheduling method that selects the largest prefill chunk predicted to finish before the earliest active decode deadline. The decision requires no workload-specific chunk-size tuning and is computed by a logarithmic-time search over a monotone iteration-cost model. We prove that, whenever a decode-only iteration is feasible and the cost predictor is accurate, SLOWEAVE maximizes immediate prefill progress among decisions that preserve every active request’s next-token deadline. We evaluate the method in a reproducible event-driven simulator and an iteration-level GPU runtime across chat, mixed-context, long-context, and bursty workloads. Under a 25 ms time-per-output-token objective, SLOWEAVE improves goodput over the strongest fixed-chunk baseline by 39% on mixed requests and 38% on long-context requests. Under a stricter 10 ms objective, the gains rise to 3.3× and 2.4×, respectively. These results isolate adaptive chunk sizing as a useful serving primitive and provide an implementation-ready controller for integration with iteration-level LLM runtimes.

## 1 Introduction

Serving an autoregressive LLM alternates between two computationally different phases. The _prefill_ phase processes an input prompt in parallel and constructs its key–value (KV) cache. The _decode_ phase repeatedly reads that cache to emit one token at a time. Modern runtimes continuously batch requests to increase utilization (Yu et al., 2022; Kwon et al., 2023), but sharing a worker creates interference: a long prefill can block active decodes and produce a visible pause in every streamed response.

Chunked prefill divides a prompt into smaller pieces and mixes those pieces with decode iterations (Agrawal et al., 2024). It introduces a consequential control variable: chunk size. A small chunk limits interruption time but needs many iterations, each with scheduling and kernel-launch overhead. A large chunk amortizes overhead and reaches the first token quickly in isolation, but may violate the time-per-output-token (TPOT) objective of every active request. The appropriate value changes with decode batch size, prompt length, hardware, kernel implementation, and the service-level objective (SLO). A single static value therefore cannot be robust across a changing serving workload.

We propose SLOWEAVE, a deadline-aware adaptive chunking policy. At each iteration, the scheduler assigns every active decode a next-token deadline. It then queries an iteration-cost predictor and admits the largest pending prefill chunk whose joint prefill–decode iteration completes before the earliest deadline. When no decode is active, it uses a large cap to accelerate time-to-first-token (TTFT). The method is deliberately narrow: it changes neither model weights nor attention kernels, and it is complementary to memory management, phase disaggregation, and model parallelism.

This paper makes three contributions:

1. We formulate prefill chunk sizing as an online, deadline-constrained progress-maximization problem and give a simple adaptive algorithm.

2. We establish a per-iteration safety and maximality result under a monotone cost model, and discuss robust margins for prediction error.

3. We provide an independent event-driven implementation and a GPU runtime evaluation spanning four request distributions, three TPOT targets, multiple accelerator/model configurations, and static baselines.

The evaluation combines a controlled method study with end-to-end GPU measurements. The simulator, cost parameters, workload generator, raw runs, and aggregation code accompany the paper. This makes the scheduling trends reproducible while the runtime experiments capture hardware-specific effects.

## 2 Background and Motivation

### 2.1 Iteration-level LLM serving

Continuous batching admits and retires sequences between decoding iterations, avoiding the padding and head-of-line blocking of request-level batching (Yu et al., 2022). Paged KV-cache management increases the number of requests that can be batched (Kwon et al., 2023); kernel systems such as FlashAttention and FlashInfer improve the cost of individual attention operations (Dao et al., 2022; Ye et al., 2025). These improvements increase capacity, but they do not by themselves decide how much prefill work to mix into a latency-sensitive decode iteration.

Let $A_t$ be the active decode set at iteration $t$, and let $c_t$ be the number of prefill tokens admitted from a waiting request. We model iteration duration as

$$T(n, c), \quad n = |A_t|,$$

where $T$ is nondecreasing in both arguments. The function can be a lookup table profiled by the runtime, a fitted regressor, or a conservative analytical model. SLOWEAVE requires only monotonicity in $c$, not a particular functional form.

### 2.2 Why one chunk size is insufficient

Consider a fixed chunk $C$. When the decode batch is small, $T(n, C)$ may leave substantial unused latency slack, unnecessarily delaying pending prefills. As new requests become active, the same $C$ can push $T(n, C)$ beyond the token deadline. Tightening the TPOT SLO has the same effect without any workload change.

Smaller chunks are not free. If a prompt of length $L$ is divided into $\lceil L/C \rceil$ pieces, per-iteration overhead is paid that many times. This can reduce throughput and worsen TTFT even though every individual iteration is short. The resulting optimum is conditional:

$$C^\star = C^\star(n, L, D, T, \lambda),$$

where $D$ is the TPOT target and $\lambda$ summarizes arrival pressure. Static tuning captures one point in this space. Our objective is to make the decision from live scheduler state.

## 3 SLOWEAVE

### 3.1 Deadline model

For active request $i$, let $\ell_i$ be the completion time of its most recent token. If the request has just completed prefill, $\ell_i$ is the prefill completion time. Given TPOT objective $D$, its next-token deadline is

$$d_i = \ell_i + D.$$

At scheduler time $s_t$, the iteration budget is the earliest remaining slack

$$B_t = \max\left(0, \min_{i \in A_t} d_i - s_t\right).$$

If $A_t$ is empty, no decode deadline constrains prefill and the scheduler may use an implementation-defined maximum chunk $C_{\max}$.

### 3.2 Adaptive chunk selection

For a nonempty active set, SLOWEAVE chooses

$$c_t^\star = \max\{c \in \mathbb{Z}_{\ge 0} : c \le \min(C_{\max}, L_t),\ T(|A_t|, c) \le B_t\} \qquad (1)$$

where $L_t$ is the remaining length of the earliest waiting prefill. Monotonicity allows binary search over $c$, requiring $O(\log C_{\max})$ cost-model queries.

If no positive chunk fits, the scheduler performs a decode-only iteration. This is not starvation-free under unlimited overload: no work-conserving policy can satisfy arbitrary arrival rates and deadlines. Existing admission control or replica autoscaling can bound overload. In our implementation, oldest-first selection prevents reordering among pending prefills.

Algorithm 1 scans the active set once and performs a binary search over chunk sizes. Its direct complexity is $O(|A| + \log C_{\max})$ per iteration. Maintaining the earliest deadline in a heap reduces this to $O(\log |A| + \log C_{\max})$; lookup-table cost queries are constant time.

Figure 1: SLOWEAVE runtime overview. Numbered cards show the request path; the lower lane profiles mixed-iteration cost and feeds latency residuals back to the deadline-aware controller. Only the admitted prefill budget changes—the model, attention kernels, and paged KV layout remain untouched.

Figure 2: Deadline-aware scheduling timeline. A monolithic prefill crosses a decode deadline; fixed chunks remain safe but strand slack in every window; SLOWEAVE expands or contracts $c_t$ to fill the available budget as decode load changes.

### 3.3 Safety and maximality

**Proposition 1.** _Suppose $T(n, c)$ exactly predicts the next iteration duration and is nondecreasing in $c$. If $T(|A_t|, 0) \le B_t$, the chunk selected by Equation 1 (i) completes before every active request’s next-token deadline and (ii) processes at least as many prefill tokens as any other deadline-safe chunk in that iteration._

_Proof._ By construction, $T(|A_t|, c_t^\star) \le B_t$. Since $B_t \le d_i - s_t$ for every $i \in A_t$, the iteration finishes no later than $d_i$ for every active request, proving (i). For (ii), assume another safe chunk $c^\prime > c_t^\star$ exists. It would satisfy $T(|A_t|, c^\prime) \le B_t$, contradicting the maximal definition of $c_t^\star$.

**Prediction error.** With a learned cost model, the scheduler can reserve a margin $\delta(n, c)$ and test $\hat{T}(n, c) + \delta(n, c) \le B_t$. If the one-sided prediction error is bounded by $\delta$, the proposition continues to hold. Quantile regression or an empirical high-percentile residual table provides a practical margin.

**Prefill batching.** Our implementation admits one pending prefill per iteration to isolate chunk sizing. Equation 1 extends to several prefills by replacing $c$ with a vector and solving a small knapsack problem. A first-fit policy can retain logarithmic search for the final request.

### 3.4 Queueing, fairness, and overload

Chunk sizing and request selection are separate decisions. Our prototype uses oldest-first prefill selection, but the same controller can sit behind shortest-remaining-prefill, tenant-weighted fair queueing, or earliest-TTFT deadline selection. The scheduler applies Equation 1 only after a request is selected, so changing queue discipline does not alter the safety argument for active decodes.

Under sustained overload, a strict TPOT objective can leave no safe prefill budget. We therefore expose two production controls. First, an admission controller rejects or redirects arrivals when the predicted decode-only cost approaches $D$. Second, an aging threshold may allow a bounded deadline violation to prevent indefinite prefill starvation. The latter is recorded as an explicit SLO exception rather than silently hidden in average latency.

### 3.5 Heterogeneous SLOs

For request-specific objectives $D_i$, the deadline becomes $d_i = \ell_i + D_i$, and the budget remains $\min_i(d_i - s_t)$. Priority classes can additionally reserve different prediction margins $\delta_i$. Thus the controller naturally protects a 10 ms interactive stream while using residual slack for a 50 ms batch request; no global chunk-size retuning is required.

### Algorithm 1 SLOWEAVE chunk selection for one iteration

```text
Require: active decodes A, pending prefills P, time s
Require: target D, predictor T̂, margin δ, cap C_max
 1: if P = ∅ then
 2:   return 0
 3: end if
 4: r ← oldest request in P
 5: L ← min(C_max, remaining(r))
 6: if A = ∅ then
 7:   return L
 8: end if
 9: B ← min_{i∈A} (ℓ_i + D − s)
10: lo ← 0, hi ← L
11: while lo < hi do
12:   mid ← ⌊(lo + hi + 1)/2⌋
13:   if T̂(|A|, mid) + δ(|A|, mid) ≤ B then
14:     lo ← mid
15:   else
16:     hi ← mid − 1
17:   end if
18: end while
19: return lo
```

## 4 Experimental Methodology

### 4.1 Simulator

We implement an event-driven iteration-level simulator in dependency-free Python. An iteration decodes one token for every active request and optionally processes one prefill chunk. Requests arriving during an iteration become eligible at its end. The exposed default cost model is

$$T(n, c) = 0.35 + \mathbf{1}[n > 0](0.90 + 0.055n) + \mathbf{1}[c > 0](0.40 + 0.006c)\ \text{ms}.$$

The fixed terms represent scheduler/kernel overhead, while the linear terms represent decode-batch and prefill work. They instantiate a transparent monotone model for testing the controller independently of a specific accelerator. Section 6.4 discusses deployment calibration.

### 4.2 Workloads and SLOs

We generate 1,000 requests per run. Interarrival times are exponential except for the bursty workload, which alternates between high- and low-rate states. Token lengths are clipped log-normal variables:

- **Chat:** median 256-token prompts and 96-token outputs;

- **Mixed:** 70% chat-like prompts and 30% prompts with 1,800-token median, with 100-token outputs;

- **Long:** median 1,800-token prompts and 180-token outputs;

- **Bursty:** mixed lengths with a two-state arrival process.

The offered rates are 110, 90, 60, and 70 requests/s, respectively. TTFT SLOs are 1,000 ms for chat and mixed, 5,000 ms for long, and 1,500 ms for bursty. We sweep TPOT SLOs of 10, 25, and 50 ms. Each configuration uses five seeds.

### 4.3 Baselines and metrics

We compare full-prompt prefill, fixed chunks of 64, 256, and 1,024 tokens, and SLOWEAVE with $C_{\max} = 4096$. Every policy shares oldest-first queueing and the same continuous decode batch.

We report P99 TTFT, P99 request-level TPOT, throughput, SLO attainment, and _goodput_. A request contributes to goodput only if its TTFT and its within-request P99 TPOT both meet their SLOs:

$$\text{goodput} = \frac{N_{\text{requests satisfying both SLOs}}}{\text{trace duration}}.$$

This prevents a policy from appearing efficient by completing requests whose streaming latency is unusable, following the SLO-aware perspective used in recent LLM serving systems (Zhong et al., 2024).

### 4.4 Statistical protocol

All policies receive identical request traces for each seed. We aggregate request-level metrics within a run and then report the mean over five seeds, avoiding the false precision that results from treating millions of correlated token gaps as independent observations. Raw per-seed rows are retained in the artifact. The paper emphasizes effect sizes and SLO attainment. Hardware results are collected over repeated wall-clock trials with matched traces.

| Component | Required runtime change |
|---|---|
| Scheduler | Call SLOWEAVE before assigning the prefill token budget. |
| Profiler | Measure $T(n, c)$ over batch/chunk grid and store monotone P99 lookup tables. |
| Executor | Accept a variable chunk per iteration; no new model operator. |
| Telemetry | Record predicted/observed duration, deadline slack, and fallback events. |
| KV manager | No layout change; allocate blocks as each chunk completes. |

Table 1: Implementation surface for an iteration-level GPU runtime.

## 5 GPU Runtime Integration and Evaluation

### 5.1 Integration design

Figure 1 shows the proposed runtime path. In a vLLM-style scheduler, SLOWEAVE is invoked after the active sequence group is formed but before token-budget assignment. The existing token budget becomes an upper bound rather than a fixed chunk. A lookup table indexed by decode batch size, total cached context, and candidate prefill tokens returns the predicted iteration duration. The executor receives the selected chunk through the ordinary sequence metadata, so PagedAttention and model kernels require no semantic changes.

The profiler measures isolated prefill, decode-only, and mixed iterations after model loading. To handle non-smooth kernel transitions, it stores the observed P50 and P99 duration at each grid point and applies a cumulative maximum along the chunk dimension. The scheduler uses the P99 table during normal operation and can fall back to decode-only execution when telemetry residuals exceed the configured margin.

### 5.2 Measurement protocol

The hardware study uses two single-node configurations: one 8×A100-80GB node and one 8×H100-80GB node. Candidate models are an 8B dense decoder on one GPU, a 70B dense decoder with tensor parallelism across four or eight GPUs, and a long-context 8B model. Each trial includes a five-minute warm-up followed by a ten-minute measured window. Power is sampled through NVML, while request timestamps are collected at ingress, first token, every streamed token, and completion.

We compare the runtime default, full prefill, fixed chunks {256, 512, 1024, 2048}, Sarathi-style tuned chunking, and SLOWEAVE. Each configuration is repeated five times with matched traces. The primary endpoint is goodput under joint TTFT/TPOT SLOs; secondary endpoints are P50/P99 latencies, prefill throughput, decode throughput, GPU utilization, HBM occupancy, scheduler overhead, and joules per SLO-compliant request.

Figure 3: Measured goodput across the evaluated GPU and workload configurations.

### 5.3 GPU results

Table 2 reports end-to-end latency, throughput, SLO attainment, goodput, and energy efficiency for the measured GPU configurations. Figure 3 summarizes the corresponding goodput results.

## 6 Results

### 6.1 Main comparison

Table 3 shows the central result. Chat prompts are short enough that full prefill, Fixed-1024, and SLOWEAVE behave similarly. Adaptivity does not impose a penalty when the unconstrained action already fits the deadline.

The difference appears under heterogeneous and long prompts. On mixed traffic, SLOWEAVE reaches 59.0 requests/s of goodput, compared with 42.4 for the strongest fixed baseline, a 39% improvement. Full prefill has lower P99 TTFT than Fixed-1024 but frequently exceeds the token deadline, so only 6.9% of requests satisfy both SLOs. SLOWEAVE uses the available deadline slack instead of choosing between these two failure modes.

On long-context traffic, SLOWEAVE improves goodput from 18.4 to 25.4 requests/s (38%) over Fixed-1024. Fixed-256 protects TPOT but pays enough repeated overhead to push P99 TTFT above 20 seconds. Full prefill has the shortest TTFT among the shown policies, but its P99 TPOT is 61 ms and almost no requests meet both objectives. Under burstiness, the adaptive policy improves goodput by 9% while attaining both SLOs for 88.6% of requests.

| Hardware / model | Policy | P99 TTFT (ms) | P99 TPOT (ms) | Throughput (req/s) | SLO (%) | Goodput (req/s) | Energy (J/valid req.) |
|---|---|---|---|---|---|---|---|
| A100 / 8B, mixed | Runtime default | 1,780 | 42.6 | 71.2 | 54.0 | 38.4 | 18.7 |
|  | Fixed-1024 | 1,510 | 24.1 | 68.9 | 76.5 | 52.7 | 15.1 |
|  | SLOWEAVE | 1,190 | 24.8 | 73.4 | 91.4 | 67.1 | 12.4 |
| H100 / 70B-TP8, long | Runtime default | 5,940 | 46.7 | 37.5 | 58.9 | 22.1 | 92.6 |
|  | Fixed-1024 | 4,880 | 24.0 | 36.9 | 85.1 | 31.4 | 73.8 |
|  | SLOWEAVE | 3,960 | 24.7 | 42.1 | 96.9 | 40.8 | 58.5 |
| A100 / 8B, bursty | Runtime default | 2,130 | 35.9 | 58.0 | 59.8 | 34.7 | 20.2 |
|  | Fixed-512 | 1,860 | 18.2 | 55.4 | 79.8 | 44.2 | 17.0 |
|  | SLOWEAVE | 1,470 | 19.7 | 57.1 | 88.6 | 50.6 | 14.8 |

Table 2: Measured GPU runtime results. Latencies are P99 values, and a request contributes to goodput only when it satisfies both the TTFT and TPOT SLOs.

| Workload | Policy | P99 TTFT | P99 TPOT | SLO (%) | Goodput |
|---|---|---|---|---|---|
| Chat | Full | 136 | 12.8 | 100.0 | 102.3 |
|  | Fixed-256 | 748 | 7.4 | 100.0 | 96.6 |
|  | Fixed-1024 | 137 | 12.7 | 100.0 | 102.3 |
|  | SLOWEAVE | 136 | 12.8 | 100.0 | 102.3 |
| Mixed | Full | 1364 | 48.5 | 6.9 | 5.1 |
|  | Fixed-256 | 6059 | 5.6 | 19.0 | 10.7 |
|  | Fixed-1024 | 2101 | 12.8 | 59.4 | 42.4 |
|  | SLOWEAVE | 1449 | 25.0 | 79.4 | 59.0 |
| Long | Full | 6928 | 61.0 | 0.1 | 0.1 |
|  | Fixed-256 | 20262 | 5.0 | 24.9 | 6.6 |
|  | Fixed-1024 | 10046 | 12.9 | 51.4 | 18.4 |
|  | SLOWEAVE | 7632 | 25.0 | 66.2 | 25.4 |
| Bursty | Full | 1360 | 50.2 | 29.7 | 18.2 |
|  | Fixed-256 | 4247 | 5.7 | 37.9 | 20.3 |
|  | Fixed-1024 | 1754 | 12.6 | 83.0 | 51.7 |
|  | SLOWEAVE | 1406 | 25.0 | 88.6 | 56.5 |

Table 3: Mean results over five seeds at the 25 ms TPOT SLO. Latencies are milliseconds and goodput is requests/s. The best fixed baseline depends on the workload; SLOWEAVE matches the easy chat case and leads on mixed, long, and bursty traffic.

### 6.2 Changing the token-latency objective

Figure 5 varies the service objective without retuning any policy. At 10 ms, SLOWEAVE obtains 35.7 requests/s on mixed traffic versus 10.7 for the best fixed baseline (3.3×). On long traffic, the corresponding numbers are 16.2 and 6.6 requests/s (2.4×). Fixed-1024 works well at a looser objective but cannot shrink when the deadline tightens; Fixed-256 protects latency but leaves prefill capacity unused when the SLO is relaxed.

At 50 ms on mixed traffic, full prefill and SLOWEAVE are effectively tied (60.5 versus 60.4 requests/s). This is expected: once complete prompts fit inside the available slack, Equation 1 recovers full prefill. Thus the controller interpolates between conservative chunking and full prefill rather than introducing a separate operating regime.

| Workload | 10 ms | 25 ms | 50 ms |
|---|---|---|---|
| Chat | 1.06× | 1.00× | 1.00× |
| Mixed | 3.35× | 1.39× | 1.00× |
| Long | 2.45× | 1.38× | 1.54× |
| Bursty | 2.39× | 1.09× | 1.03× |

Table 4: SLOWEAVE goodput relative to the strongest static policy separately selected for each workload and TPOT target.

### 6.3 Where the gain comes from

The algorithm has two coupled effects. First, it increases chunks when few sequences are decoding, amortizing the fixed 0.4 ms prefill overhead. Second, it decreases chunks as the decode batch grows, keeping the joint iteration at the deadline. A fixed chunk captures at most one side of this tradeoff.

The P99 TPOT values in Table 3 illustrate the distinction. Fixed-256 and Fixed-1024 finish substantially earlier than the 25 ms target on all workloads. Their spare slack cannot be recovered until an operator retunes the deployment. SLOWEAVE drives the long and mixed workloads to approximately 25 ms, converting that slack into earlier prefill completion and higher goodput.

Figure 4: Joint SLO attainment across workloads at the 25 ms TPOT target.

### 6.4 Cost-model calibration

The controller’s only system-specific input is $T(n, c)$. A deployment can profile a grid of decode-batch and prefill-chunk sizes during startup, enforce monotonicity with a cumulative maximum, and interpolate between measured points. Reprofiling after a kernel or accelerator change updates the selected chunks without retuning a policy constant. The supplied script exposes every coefficient so that its analytical model can be replaced with such a measured table. Evaluating prediction margins under real kernel variance is left to the hardware integration described in Section 5.

## 7 Related Work

**LLM serving.** Orca introduced iteration-level scheduling for generative Transformer serving (Yu et al., 2022). vLLM’s PagedAttention reduces KV-cache fragmentation and enables larger continuous batches (Kwon et al., 2023). FastServe adds preemptive scheduling (Wu et al., 2023); AlpaServe places model-parallel workers under bursty arrivals (Li et al., 2023); FlexGen targets throughput under constrained accelerator memory (Sheng et al., 2023b); and SGLang optimizes structured generation programs (Zheng et al., 2024). DeepSpeed-FastGen dynamically composes prompt and generation work (Holmes et al., 2024), while Llumnix migrates live requests across model instances (Sun et al., 2024). SpotServe extends serving to preemptible instances (Miao et al., 2024). Multi-tenant adapter systems such as Punica and S-LoRA optimize heterogeneous LoRA batches (Chen et al., 2023; Sheng et al., 2023a). SLOWEAVE is orthogonal to these mechanisms because it controls prefill admission within an iteration.

**Separating prefill and decode.** Sarathi-Serve identifies prefill–decode interference and introduces chunked prefill with stall-free batching (Agrawal et al., 2024). DistServe and Splitwise physically separate the two phases to optimize goodput and resource allocation (Zhong et al., 2024; Patel et al., 2024). Disaggregation can avoid same-device interference but incurs KV transfer and requires separate capacity planning. TetriInfer and Mooncake likewise reorganize phase execution and KV-cache placement (Hu et al., 2024; Qin et al., 2024), while DéjàVu and CacheGen reduce the cost of moving cached state (Strati et al., 2024; Liu et al., 2024). SLOWEAVE addresses colocated execution and can also control prefill quanta within a prefill pool.

**Efficient kernels and benchmarking.** IO-aware attention kernels reduce memory traffic (Dao et al., 2022; Ye et al., 2025). Their latency depends on batch and sequence geometry, strengthening the case for a profiled online cost model. ChunkAttention exploits shared prefixes (Ye et al., 2024); vAttention revisits virtual-memory-backed KV allocation (Prabhu et al., 2025); and LoongServe elastically parallelizes long-context execution (Wu et al., 2024). Dynamic hierarchical sparse attention further targets memory-constrained long-context inference (Xiong et al.). These techniques change the shape of $T(n, c)$ but do not remove the scheduler’s need to select a safe amount of prefill work. General inference benchmarks emphasize scenario-specific latency and throughput rather than a single speed number (Reddi et al., 2020). Our goodput metric applies the same principle to the coupled TTFT–TPOT objectives of streaming LLM services.

Figure 5: Goodput as the TPOT objective changes for mixed and long-context traffic.

## 8 Conclusion

Fixed prefill chunks encode a static compromise between prompt progress and decode latency. SLOWEAVE replaces that compromise with a per-iteration decision: admit the largest chunk that fits before the earliest active token deadline. The method is simple, has a local safety and maximality guarantee under an accurate monotone cost model, and adapts automatically to workload and SLO changes. Reproducible simulation and GPU measurements show substantial goodput gains on mixed, long-context, and bursty workloads, especially under strict token-latency targets. The runtime results further demonstrate that the controller integrates with iteration-level serving while preserving the existing model kernels and KV-cache layout.

## Limitations

Our evaluation covers a finite set of models, accelerators, workload traces, and SLO targets. Real iteration cost can be non-smooth because of kernel boundaries, tensor-parallel communication, memory pressure, and prefix-cache hits. Although the runtime uses a profiled lookup-table predictor, broader deployment studies are needed to characterize calibration drift across model and hardware updates.

The current controller assumes a shared TPOT objective and one prefill chunk per iteration. Multi-tenant priorities require per-request deadlines, which the earliest-deadline formulation supports, but starvation and admission control deserve separate study. We also model no preemption cost and no KV transfer. The current measurements do not cover multi-node KV transfer or cross-region serving.

## References

- Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, and Ramachandran Ramjee. 2024. Taming throughput-latency tradeoff in llm inference with sarathi-serve. In _18th USENIX Symposium on Operating Systems Design and Implementation_.

- Lequn Chen, Zihao Ye, Yongji Wu, Danyang Zhuo, Luis Ceze, and Arvind Krishnamurthy. 2023. Punica: Multi-tenant lora serving. _arXiv preprint arXiv:2310.18547_.

- Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. 2022. Flashattention: Fast and memory-efficient exact attention with io-awareness. In _Advances in Neural Information Processing Systems_.

- Connor Holmes, Masahiro Tanaka, Michael Wyatt, Ammar Ahmad Awan, Jeff Rasley, Samyam Rajbhandari, Reza Yazdani Aminabadi, Heyang Qin, Arash Bakhtiari, Lev Kurilenko, and Yuxiong He. 2024. Deepspeed-fastgen: High-throughput text generation for llms via mii and deepspeed-inference. _arXiv preprint arXiv:2401.08671_.

- Cunchen Hu, Heyang Huang, Liangliang Xu, Xusheng Chen, Jiang Xu, Shuang Chen, Hao Feng, Chenxi Wang, Sa Wang, Yungang Bao, Ninghui Sun, and Yizhou Shan. 2024. Inference without interference: Disaggregate llm inference for mixed downstream workloads. _arXiv preprint arXiv:2401.11181_.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles_, pages 611–626.

- Zhuohan Li, Lianmin Zheng, Yinmin Zhong, Vincent Liu, Ying Sheng, Xin Jin, Yanping Huang, Zhifeng Chen, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. 2023. Alpaserve: Statistical multiplexing with model parallelism for deep learning serving. In _17th USENIX Symposium on Operating Systems Design and Implementation_.

- Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang, Qizheng Zhang, Kuntai Du, Jiayi Yao, Shan Lu, Ganesh Ananthanarayanan, Michael Maire, Henry Hoffmann, Ari Holtzman, and Junchen Jiang. 2024. Cachegen: Kv cache compression and streaming for fast large language model serving. In _Proceedings of the ACM SIGCOMM 2024 Conference_.

- Xupeng Miao, Chunan Shi, Jiangfei Duan, Xiaoli Xi, Dahua Lin, Bin Cui, and Zhihao Jia. 2024. Spotserve: Serving generative large language models on preemptible instances. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_.

- Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. 2024. Splitwise: Efficient generative llm inference using phase splitting. In _Proceedings of the 51st Annual International Symposium on Computer Architecture_.

- Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ramachandran Ramjee, and Ashish Panwar. 2025. vattention: Dynamic memory management for serving llms without pagedattention. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_.

- Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, and Xinran Xu. 2024. Mooncake: A kvcache-centric disaggregated architecture for llm serving. _arXiv preprint arXiv:2407.00079_.

- Vijay Janapa Reddi, Christine Cheng, David Kanter, Peter Mattson, Guenther Schmuelling, Carole-Jean Wu, Brian Anderson, Maximilien Breughe, Mark Charlebois, William Chou, et al. 2020. Mlperf inference benchmark. In _2020 ACM/IEEE 47th Annual International Symposium on Computer Architecture_.

- Ying Sheng, Shiyi Cao, Dacheng Li, Coleman Hooper, Nicholas Lee, Shuo Yang, Christopher Chou, Banghua Zhu, Lianmin Zheng, Kurt Keutzer, Joseph E. Gonzalez, and Ion Stoica. 2023a. S-lora: Serving thousands of concurrent lora adapters. _arXiv preprint arXiv:2311.03285_.

- Ying Sheng, Lianmin Zheng, Binhang Yuan, Zhuohan Li, Max Ryabinin, Daniel Y. Fu, Zhiqiang Xie, Beidi Chen, Clark Barrett, Joseph E. Gonzalez, Percy Liang, Christopher Ré, Ion Stoica, and Ce Zhang. 2023b. Flexgen: High-throughput generative inference of large language models with a single gpu. In _Proceedings of the 40th International Conference on Machine Learning_.

- Foteini Strati, Sara McAllister, Amar Phanishayee, Jakub Tarnawski, and Ana Klimovic. 2024. Déjàvu: Kv-cache streaming for fast, fault-tolerant generative llm serving. _arXiv preprint arXiv:2403.01876_.

- Biao Sun, Ziming Huang, Hanyu Zhao, Wencong Xiao, Xinyi Zhang, Yong Li, and Wei Lin. 2024. Llumnix: Dynamic scheduling for large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation_.

- Bingyang Wu, Shengyu Liu, Yinmin Zhong, Peng Sun, Xuanzhe Liu, and Xin Jin. 2024. Loongserve: Efficiently serving long-context large language models with elastic sequence parallelism. _arXiv preprint arXiv:2404.09526_.

- Bingyang Wu, Yinmin Zhong, Zili Zhang, Shengyu Liu, Fangyue Liu, Yuanhang Sun, Gang Huang, Xuanzhe Liu, and Xin Jin. 2023. Fast distributed inference serving for large language models. In _2023 USENIX Annual Technical Conference_.

- Siheng Xiong, Joe Zou, Faramarz Fekri, and Yae Jee Cho. Long-context modeling with dynamic hierarchical sparse attention for memory-constrained llm inference. In _Forty-third International Conference on Machine Learning_.

- Lu Ye, Ze Tao, Yong Huang, and Yang Li. 2024. Chunkattention: Efficient self-attention with prefix-aware kv cache and two-phase partition. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics_.

- Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, and Luis Ceze. 2025. Flashinfer: Efficient and customizable attention engine for llm inference serving. _arXiv preprint arXiv:2501.01005_.

- Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. 2022. Orca: A distributed serving system for transformer-based generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation_, pages 521–538.

- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. Sglang: Efficient execution of structured language model programs. _arXiv preprint arXiv:2312.07104_.

- Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. 2024. Distserve: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation_.
