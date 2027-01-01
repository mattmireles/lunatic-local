# What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU

> **Paper metadata**
>
> - **Authors:** Yichen Li, Zhenyu Qi, Jiajie Wang, Haotang Li, Xudong Yu, Zhihao Deng, Yutong Zhao, Sen He
> - **Published:** 2026-12-17
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.28002v1`
> - **Source URL:** https://arxiv.org/abs/2612.28002v1
> - **Edition:** arxiv:2612.28002v1
> - **Ingest source:** `README/Papers/pdfs/2026-li-what-tokens-per-second-hides-load.pdf`
> - **PDF SHA-256:** `2b06d850fab45cde21002681d1c9b1a3d9a42983bc4f821653eb1ca8a3738881`
> - **Evidence Digest:** `37c4fa3bc4435e09dfb16eba9f3b80be7275ee169748f9330bf882a8d6aa3796`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# What Tokens per Second Hides: Load, Energy, and Goodput in LLM Serving on a Consumer GPU

Yichen Li
_University of Pennsylvania_
lexieli@seas.upenn.edu

Zhenyu Qi
_University of Arizona_
qzydustin@arizona.edu

Jiajie Wang
_University of Arizona_
jiajiewang@arizona.edu

Haotang Li
_University of Arizona_
haotangl@arizona.edu

Xudong Yu
_Google LLC_
yuxudong199@gmail.com

Zhihao Deng
_AMAZON.COM SERVICES LLC_
dengzhihao2024@gmail.com

Yutong Zhao
_California State University, Long Beach_
Yutong.Zhao@csulb.edu

Sen He
_The University of Arizona_
senhe@arizona.edu
(corresponding author)

**_Abstract_ —Benchmarks of self-hosted large language model (LLM) serving commonly report output throughput and energy per token, which do not show whether requests meet latency requirements or how client settings affect the measurements. We examine both issues in 57 runs on a single NVIDIA RTX 4090, serving Qwen2.5 models with vLLM and llama.cpp across loads, quantization formats, model sizes, and HTTP connection settings. Two synthetic workloads with random-token prompts provide controlled measurements: short (512 input and 128 output tokens) and long (2,048 input and 256 output tokens). Energy per token is lowest under overload, where requests fail a latency service-level objective (SLO) of 1 s to first token and 10 s end to end. Among the tested loads, meeting the SLO costs 2.34 times the minimum energy per token for the long workload and 5.6% more for the short workload, a value from one run near the feasibility boundary; none of 20 tested latency threshold pairs makes the minimum-energy load feasible. In one measurement session, the comparison of vLLM (AWQ quantization) and llama.cpp (GGUF quantization) also differed between HTTP connection settings: with one request at a time, llama.cpp delivered 2.35 times the throughput of vLLM under connection reuse, and the two were nearly tied when each request opened a new connection. Whether this effect recurs, and its cause, remain open. These findings motivate reporting SLO attainment, energy per SLO-compliant token (total energy divided by the output tokens of compliant requests), and HTTP connection handling alongside conventional metrics.**

**_Index Terms_ —LLM serving, performance benchmarking, energy efficiency, goodput, service-level objectives, measurement validity**

## I. INTRODUCTION

Many large language models (LLMs) with publicly available weights can now be served on a single consumer GPU, so small teams can run them on their own hardware instead of relying on hosted APIs [1], [2]. Choosing a model, a serving stack (the software that loads a model and handles inference requests), and a quantization format (which stores weights with fewer bits) requires comparing their performance and energy use. Benchmarks typically report output throughput in tokens per second and, increasingly, energy per token [3]–[5].

Neither metric shows whether a server meets latency requirements, which interactive LLM serving expresses as service-level objectives (SLOs); goodput measures the rate of requests that satisfy them [6], [7]. Tokens of requests that miss the SLO still count toward throughput and energy per token. Batching at higher request rates can improve GPU efficiency, but under overload requests wait longer and may miss their deadlines while energy per token stays low.

Benchmark results also depend on the client. Open-loop load generators, which send requests at a set average rate, and closed-loop generators, which keep a fixed number of requests in flight, can produce different measurements [8]. Whether the client reuses HTTP connections or opens one per request is another implementation detail that can affect performance comparisons [9], [10].

We investigate these issues in 57 runs on a single NVIDIA RTX 4090, serving Qwen2.5 models [11] with vLLM [12] and llama.cpp [13]. We record per-request latency and GPU power while varying load (the request arrival rate in requests per second, req/s), quantization, model size, and HTTP connection handling. We address four research questions:

- RQ1 Does the load with the lowest energy per token meet a latency SLO?

- RQ2 Does the answer change with the SLO thresholds?

- RQ3 Does the client’s HTTP connection handling change the measured comparison of two serving stacks and their quantization formats?

- RQ4 Do the conclusions about quantization and model size depend on the load?

Two synthetic workloads serve as controlled probes rather than models of applications: a short workload (512 input and 128 output tokens) and a long workload (2,048 input and 256 output tokens). We report three findings. First, energy per token is lowest at overloaded rates where requests queue and fail the SLO, so goodput at the minimum-energy load is zero (Fig. 1); the most efficient feasible load costs 2.34 times the minimum for the long workload and 5.6% more, in one run near the boundary, for the short workload. Second, in one session, both SLO attainment and the comparison of two stacks differed between the client’s HTTP connection settings:

Fig. 1. Load sweep of Qwen2.5-7B (BF16) with vLLM for the short and long workloads. Top: output throughput, overall and for SLO-compliant requests. Bottom: GPU energy per output token and per SLO-compliant token. Shading marks growing queues; load rates are evenly spaced, not to scale. Energy per SLO-compliant token is undefined at zero attainment; the long-workload value at 3 req/s (44.9 J) is off-scale.

with one request at a time, llama.cpp (GGUF) delivered 2.35 times the throughput of vLLM (AWQ) under connection reuse but was nearly tied with it when each request opened a new connection. Whether this recurs, and why, remains open. Third, the energy saving of 4-bit quantization shrinks with load and coexists with near-zero attainment at saturation.

## II. BACKGROUND AND RELATED WORK

### A. LLM Serving and Its Latency Metrics

A serving stack batches the token-generation steps of concurrent requests. vLLM uses continuous batching, in which requests join and leave the running batch at token granularity, and keeps the attention key-value (KV) cache of all running requests in one shared pool [12]; when the pool fills, it preempts requests and recomputes them later. llama.cpp instead divides its context among a fixed number of slots and defers a request that finds no free slot [13]. The latency of a streamed request is described by the time to first token (TTFT), the inter-token latency (ITL), and the end-to-end latency (E2E). DistServe defines goodput as the highest request rate a system sustains while a target share of requests meets the latency SLO [6], Wang et al. refine the SLO and goodput definitions for LLM serving [7], and MLPerf Inference bounds latency in its server scenario [14]. We instead measure goodput as the observed rate of SLO-compliant requests in each run (Section III-C).

### B. Energy of LLM Inference

Energy studies of LLM inference range from per-model and per-task measurements [3], [15] to the automated ML.ENERGY benchmark [4]. Fernandez et al. report that efficiency optimizations can reduce inference energy by up to 73% [16], and Delavande et al. find on H100 GPUs that batching improves energy efficiency while lower-precision formats save energy only in compute-bound regimes [5]. Other studies vary multi-request workflows [17] and vLLM configuration options [18]. On consumer GPUs, Knoop and Holtmann benchmark three Blackwell cards and derive breakeven volumes against hosted APIs [1], and Pronk and Zhao measure vLLM’s energy on RTX 3090 cards at several concurrency levels [19].

Two of these studies relate efficiency to a latency constraint. The ML.ENERGY benchmark recommends the minimum-energy configuration that satisfies a latency bound [4], and Patil compares the cost per token at the highest latency-compliant arrival rate on H100 GPUs with the minimum cost at saturation [2]. Serving systems go further and control energy under an SLO by scaling instances and GPU frequency [20], [21]. We call the extra cost per token of meeting the SLO, relative to the minimum, the premium. Patil reports it in dollars; we measure it in joules, on a consumer card.

## C. Validity of Performance Measurements

Performance research has long documented that an apparently neutral setup choice can bias a result [10] and that run-to-run variation must be quantified before two systems are compared [22]. For LLM serving, single-process benchmark clients inflate TTFT at high request rates [9], and warm-up handling and workload calibration change capacity estimates in industrial load tests [23]. For energy, nvidia-smi samples power during only part of the runtime on many GPUs [24], and GPU-only telemetry missed 41% to 45% of system energy on one testbed [25]. Our RQ3 measurements (Section VI) point, in one session, to another client-side factor: HTTP connection handling.

TABLE I

HARDWARE AND SOFTWARE CONFIGURATION.

| GPU     | NVIDIA GeForce RTX 4090, 24 GB, 450 W limit     |
| ------- | ----------------------------------------------- |
| CPU     | Intel Core i9-14900KF                           |
| Host OS | Windows with WSL2                               |
| Guest   | Ubuntu 26.04, kernel 6.6.114, 31 GiB RAM        |
| Driver  | 595.95 (Aug. 2026); 610.60 (Oct. 2026)          |
| Stacks  | vLLM 0.26.0 (PyTorch 2.11.0); llama.cpp 6b4344e |
| Models  | Qwen2.5-Instruct (1.5B, 3B, 7B, 14B, 32B)       |
| Formats | BF16; AWQ int4; GPTQ int4; GGUF Q4_K_M          |
| Client  | vllm bench serve; streaming; temperature 0      |

## III. STUDY DESIGN

### A. Testbed

We run all experiments on a Windows desktop with an NVIDIA RTX 4090, serving models under WSL2 (Table I). WSL2 does not allow us to adjust the GPU power limit, so we keep the default 450 W limit reported by nvidia-smi and record it with every power sample. vLLM 0.26.0 does not start with its default model runner here, so we use the V1 runner.

### B. Workloads and Load Generation

We use two fixed-length synthetic workloads: a short workload with 512 input and 128 output tokens and a long workload with 2,048 input and 256 output tokens. Chat exchanges and retrieval-augmented prompts motivated these configurations, but neither workload includes retrieval, retrieved documents, or application logic. Prompts are random token sequences, and the server ignores the end-of-sequence token so that completed requests generate the specified number of output tokens.

This design trades realism for control. Fixed lengths give every request of a workload the same number of prefill and decode tokens, so differences between runs reflect load and serving configuration rather than prompt or response length, and the workload is simple to reproduce. The study therefore measures serving latency, throughput, and GPU energy, not response quality. We disable prefix caching in all vLLM runs so that results are cache-free by construction; every request performs its full prefill, and the results exclude the savings that caching gives prompts with shared prefixes. Real workloads also differ in token distributions and length variation, and GPU power can depend on input values [26]. Because the two workloads differ in both input and output length, comparing them isolates neither length, prefill, nor decoding.

Open-loop experiments draw arrivals from a Poisson process with a fixed seed and a fixed average rate between 0.5 and 32 req/s. Inter-arrival times vary, but the expected rate is constant; non-stationary traffic with changing rates, sustained peaks, or bursts is outside this design. Closed-loop experiments keep 1, 8, or 32 requests in flight and submit a new request whenever one completes.

Before each measured run, we warm up the server at the same load for up to 30 s and 600 requests, let them finish, and pause for 5 s, so measurement begins with an empty queue. Open-loop arrivals span 200 s at most rates, 150, 100, and 75 s at 16, 24, and 32 req/s, where a cap of 2,400 requests applies, and up to 400 s at 1 req/s or below; these runs last at least 190 s. Closed-loop runs issue 200–1,600 requests and last 116–417 s. vLLM uses 90% GPU memory utilization, at most 256 concurrent sequences (512 in one batch-limit control), and a 4,096-token context (1,024 for the 32B model).

## C. Metrics

The client records TTFT and E2E for each request; these cover the serving stage only, not retrieval or other application steps. A request is SLO-compliant if its TTFT is at most 1 s and its E2E is at most 10 s. We apply these thresholds to both workloads as a common criterion for comparison, not as the requirement of any application; requirements differ by application [6], and Section V varies them. SLO attainment is the fraction of issued requests that are compliant, with failed requests counted as non-compliant. Goodput is the number of compliant requests per second of the client-reported run duration [27]. A load or configuration is SLO-feasible when its attainment reaches at least 95%.

GPU power (power.draw) is sampled by nvidia-smi approximately every 0.5 s under WSL2, and we integrate the timestamped samples with the trapezoidal rule to obtain GPU energy $E$. Energy per output token is $E/N$, where $N$ is the number of output tokens counted by the client’s throughput metric, including tokens from completed requests that miss the SLO. We also report energy per SLO-compliant token:

$$E_c = \frac{E}{\sum_{i \in C} n_i}, \tag{1}$$

where $C$ is the set of SLO-compliant requests and $n_i$ is the number of output tokens generated for request $i$. This metric assigns the entire run’s energy to compliant output tokens and is undefined when no request complies. For fixed-length runs in which all requests complete, $E_c$ equals energy per token divided by SLO attainment, and it corresponds to the per-token reciprocal of NVIDIA’s goodput-per-watt metric [27]. We select the SLO-feasible load with the lowest energy per output token rather than minimizing $E_c$.

Throughput and latency use the client-reported duration $T$, from the first request to the last completion, including queue draining. The energy window starts just before the load generator, after warm-up, and ends when it exits, so it also covers the client’s start-up, when the GPU draws only 21–57 W; in the load sweep it exceeds $T$ by 6–17 s, which adds an estimated 0.2%–0.7% to $E$. Run-normalized power is $W = E/T$, not the mean of the power samples. All energy values are gross GPU energy; idle power (19–28 W across sessions) is recorded before each series. Ratios and percentages use unrounded values.

## D. Variation and Run Checks

We define a session as consecutive runs sharing one idle-power baseline. Three repeats of the reference configuration (7B, BF16, short workload, 4 req/s) within one session gave coefficients of variation (CVs) of 0.16% for energy per token and for run-normalized power, 0.48% for TTFT p95, and 0.41% for E2E p95. Three repeats at 16 req/s, where the server is saturated, yielded CVs of 1.2% for throughput, 1.1% for energy per token, and 5.8% for TTFT p95. Between two sessions one hour apart, the reference configuration’s TTFT p95 differed by 2.0% and all other metrics by less than 1%.

Between-session variation was larger near and beyond saturation. Across three sessions, five runs at 16 req/s delivered 1,535–1,614 tokens per second (CV 2.3%) at 0.277–0.292 J per token, and three runs at 8 req/s yielded 0.375–0.399 J per token with E2E p95 values of 4.6–10.6 s (Table IV). We judge comparisons within a session against the within-session CVs and comparisons across sessions against these ranges. The load sweep ran in a single session, in order of increasing rate.

Each run records the driver, serving stack, and model versions, the resolved configuration, and the GPU clock, temperature, and power limit of every power sample. The harness flags thermal throttling, power-limit changes, and missing power samples; none of the reported runs triggered these flags. For repeated load-sweep and configuration points, we use the latest successful measurement and retain earlier ones in the released data; serving-stack comparisons instead use matched runs from the same session.

One BF16 run at 16 req/s delivered 1,262 tokens per second, about 20% below the mean of five other runs, with the power limit active in 56% of its samples against 93%–95% in the others. It passed the automated checks, and the cause remains unknown. We then added the saturated-load repeats and remeasured BF16 and AWQ at 16 req/s: the original pair showed a 21.8% throughput advantage and a 17.0% energy-per-token reduction for AWQ, the later pair 0.1% and 3.1%. We report the later pair in RQ4 and retain both in the artifact; the latest-record rule predates the anomalous run, but its result prompted the remeasurement.

## E. Experiment Groups

Table II summarizes the 57 experimental runs. The load sweeps address RQ1 and RQ2, the serving-stack comparisons RQ3, and the quantization and model-size experiments RQ4; the remaining runs assess measurement variation and sources of bias. The October group, measured after a GPU driver update, consists of one drift-check run and a repeat of the six connection-close configurations of RQ3; neither enters the matched comparison of RQ3 (Section VI-C). These runs, made between August 10 and October 7, 2026, form the reported dataset. Seventeen runs made on November 12 with a newer harness revision are excluded: an author reported a machine problem in that session, which the run records neither confirm nor rule out. Sections IV and VI-C note two of their results.

## IV. RQ1: ENERGY PER TOKEN AND THE SLO

Energy per token falls sharply as the offered load increases. For the short workload, it drops from 3.67 J at 0.5 req/s to 0.277 J at 24 req/s, a 13.3-fold reduction. Batching accounts for much of this improvement: between 0.5 and 16 req/s, token throughput increases by a factor of 25, while run-normalized GPU power rises by only a factor of 1.9. Similar load-dependent improvements have been reported on datacenter GPUs [5], [25] and consumer cards [19].

TABLE II

EXPERIMENT GROUPS. UNLESS STATED, RUNS USE QWEN2.5-7B AND THE SHORT WORKLOAD.

| Group             | Configuration                             | Runs |
| ----------------- | ----------------------------------------- | ---- |
| Variation         | 3 repeats at 4 and 16 req/s               | 6    |
| Load sweep        | 9 short and 7 long rates; open loop       | 16   |
| Stacks            | 2 stacks × 3 concurrencies × reuse/close  | 12   |
| Stack controls    | Open-loop connection close; batch limit   | 2    |
| Host activity     | Quiet and background download at 8 req/s  | 2    |
| October follow-up | 6 connection-close runs; 1 drift check    | 7    |
| Quantization      | BF16 and AWQ at 2, 8, 16 req/s; GPTQ at 8 | 7    |
| Model size        | 1.5B–32B, AWQ int4, 4 req/s               | 5    |

The lowest energy per token, however, occurs after the server is overloaded. Short-workload throughput levels off above 12 req/s, reaching 1,591–1,619 tokens per second at 16–32 req/s, and energy per token differs by only 1.9% across these three loads, even though incoming requests continue to accumulate. At 16 req/s, the running batch averages 170 requests, the KV cache is 87% full, vLLM preempts 239 requests, median TTFT reaches 18.7 s, and no request meets the SLO. The long workload shows the same pattern from 3 req/s onward: throughput stays at 708–746 tokens per second, energy per token falls to 0.572 J at 8 req/s, and at most 1.3% of requests meet the SLO.

GPU power helps explain this behavior. For the short workload, run-normalized power rises from 234 W at 0.5 req/s to 444 W at 12 req/s and then stays at 448–449 W, with the 450 W limit active in 89%–95% of samples and the median core clock falling from 2,655 to 2,445–2,475 MHz. With power nearly constant, further reductions in energy per token depend mainly on throughput. Long-workload power levels off at 424–427 W, with the limit active in 68%–70% of samples.

The lowest-energy load is not SLO-feasible. For the short workload, the most efficient feasible load on our rate grid is 12 req/s, with 96.0% attainment, 11.4 req/s goodput, and 0.293 J per token, 5.6% above the minimum. At higher loads, energy per token is lower, but goodput falls to zero. Energy per SLO-compliant token is 0.305 J at the feasible load and undefined at the overloaded loads, and all five runs at 16 req/s in Table IV stay below the 0.293 J measured at 12 req/s. That feasible run has little latency margin: its E2E p95 is 9.77 s, all 96 non-compliant requests exceed the E2E bound, and across 8 consecutive 25 s windows attainment falls as low as 74.4%, despite reaching 100% in 5 windows. Feasibility at 12 req/s thus rests on one run with one arrival sequence; in the November runs, it again reached about 96% with the original arrival sequence but missed the 95% target with two other seeds. The 5.6% premium therefore describes this run, not an established optimum; at 8 req/s, energy per token is 1.44 times the minimum (Table V).

TABLE III

LOAD SWEEP OF QWEN2.5-7B (BF16, VLLM) IN ONE SESSION. RATES ARE IN REQ/S; TTFT IS P95 (S); ATT. IS SLO ATTAINMENT (%); W IS RUN-NORMALIZED GPU POWER; CAP IS THE PERCENTAGE OF SAMPLES AT THE POWER LIMIT; J/TOK AND Ec ARE ENERGY PER OUTPUT TOKEN AND PER SLO-COMPLIANT TOKEN.

|      |       | Short workload (512 in / 128 out) |       |     |     |       |       |      | Long workload (2,048 in / 256 out) |      |       |     |     |       |       |     |
| ---- | ----- | --------------------------------- | ----- | --- | --- | ----- | ----- | ---- | ---------------------------------- | ---- | ----- | --- | --- | ----- | ----- | --- |
| Rate | tok/s | TTFT                              | Att.  | W   | Cap | J/tok | Ec    | Rate | tok/s                              | TTFT | Att.  | W   | Cap | J/tok | Ec    |
| 0.5  | 64    | 0.29                              | 100.0 | 234 | 3   | 3.675 | 3.675 | 0.5  | 127                                | 0.42 | 100.0 | 294 | 9   | 2.327 | 2.327 |
| 1    | 127   | 0.12                              | 100.0 | 290 | 5   | 2.282 | 2.282 | 1    | 250                                | 0.43 | 100.0 | 335 | 18  | 1.341 | 1.341 |
| 2    | 253   | 0.13                              | 100.0 | 325 | 10  | 1.282 | 1.282 | 2    | 499                                | 0.72 | 72.0  | 385 | 36  | 0.772 | 1.073 |
| 4    | 507   | 0.16                              | 100.0 | 356 | 26  | 0.702 | 0.702 | 3    | 708                                | 14   | 1.3   | 424 | 68  | 0.599 | 44.9  |
| 8    | 1,012 | 0.25                              | 99.9  | 404 | 51  | 0.399 | 0.399 | 4    | 720                                | 75   | 0.0   | 426 | 68  | 0.591 | –     |
| 12   | 1,515 | 0.43                              | 96.0  | 444 | 89  | 0.293 | 0.305 | 6    | 729                                | 207  | 0.0   | 427 | 70  | 0.586 | –     |
| 16   | 1,614 | 35                                | 0.0   | 448 | 95  | 0.277 | –     | 8    | 746                                | 327  | 0.0   | 427 | 69  | 0.572 | –     |
| 24   | 1,619 | 81                                | 0.0   | 449 | 95  | 0.277 | –     |      |                                    |      |       |     |     |       |       |
| 32   | 1,591 | 107                               | 0.0   | 449 | 95  | 0.283 | –     |      |                                    |      |       |     |     |       |       |

TABLE IV

REPEATED SHORT-WORKLOAD RUNS AT 8, 12, AND 16 REQ/S (QWEN2.5-7B, BF16, VLLM). E2E IS P95 (S); OTHER COLUMNS FOLLOW TABLE III.

| Rate | Start (2026)   | tok/s | Att.  | E2E  | W   | Cap | J/tok |
| ---- | -------------- | ----- | ----- | ---- | --- | --- | ----- |
| 8    | 10 Aug., 01:45 | 1,012 | 99.9  | 4.6  | 404 | 51  | 0.399 |
|      | 10 Aug., 13:25 | 1,001 | 94.4  | 10.6 | 375 | 37  | 0.375 |
|      | 10 Aug., 14:02 | 1,011 | 100.0 | 7.4  | 387 | 37  | 0.383 |
| 12   | 10 Aug., 01:49 | 1,515 | 96.0  | 9.8  | 444 | 89  | 0.293 |
| 16   | 10 Aug., 01:54 | 1,614 | 0.0   | 46.6 | 448 | 95  | 0.277 |
|      | 10 Aug., 15:03 | 1,535 | 0.0   | 56.2 | 448 | 95  | 0.292 |
|      | 10 Aug., 15:08 | 1,569 | 0.0   | 51.9 | 448 | 94  | 0.286 |
|      | 10 Aug., 15:12 | 1,538 | 0.0   | 56.5 | 445 | 93  | 0.290 |
|      | 13 Aug., 10:50 | 1,606 | 0.0   | 47.5 | 449 | 94  | 0.279 |

Fig. 2. Median TTFT in 5 s arrival windows for short-workload runs at 12 and 16 req/s. The queue grows at 16 req/s but remains stable at 12 req/s.

For the long workload, the most efficient SLO-feasible load is 1 req/s, where all requests comply and energy per token is 1.34 J; at 2 req/s, attainment falls to 72.0%. The feasible load therefore costs 2.34 times the minimum energy per token among the tested rates. We did not test loads between 1 and 2 req/s, so the precise feasible optimum remains unresolved.

The latency traces show why the feasible load needs spare capacity. At 12 req/s, median TTFT remains between 0.15 and 0.36 s over the first 150 s (Fig. 2); at 16 req/s, it exceeds 1 s within 10 s and reaches 38 s by the end of the plotted interval. The feasible short-workload load delivers 94% of peak throughput, leaving some capacity to absorb incoming requests. The long workload has less room under the same E2E bound: at 2 req/s, its mean running batch is 16 requests and E2E p95 reaches 13.0 s. Under constant-rate arrivals, this margin may not survive traffic peaks above the feasible rate.

Energy per token can also improve when service worsens for another reason. In a host-activity control at 8 req/s, a background download that saturated the host’s network link left throughput unchanged but cut attainment from 94.4% to 48.9%. Run-normalized power dropped from 375 to 353 W, so energy per token fell by 6.9% (0.375 to 0.349 J), while energy per SLO-compliant token rose from 0.397 to 0.714 J.

**Answer to RQ1.** Energy per token is lowest at overloaded, SLO-infeasible loads. Meeting the SLO costs 2.34 times the minimum for the long workload and 5.6% more for the short workload, a value from one run near the feasibility boundary.

## V. RQ2: SENSITIVITY TO THE SLO THRESHOLDS

The SLO thresholds determine which loads are feasible but not their energy per token. We recompute attainment for the load-sweep runs under 20 pairs of TTFT bounds (0.25, 0.5, 1, 2, 5 s) and E2E bounds (5, 10, 20, 30 s) (Table V).

None of the 20 threshold pairs makes the minimum-energy load SLO-feasible. Even with the loosest bounds (5 s TTFT and 30 s E2E), attainment reaches only 8.6% for the short workload and 3.4% for the long workload, because the queues in Fig. 2 keep growing. Under these bounds, all 207 compliant requests at 24 req/s arrive within the first 8.1 s of a 100 s arrival window. In the short-workload run, attainment falls from 100% over the first 5 s of arrivals to 34% over 25 s and 8.6% over the full run, so attainment under sustained overload also depends on the measurement duration.

Although the minimum-energy load remains infeasible, the cost of meeting the SLO changes with the thresholds. For the short workload, the most efficient feasible load is 12 req/s under the default and looser bounds, at 1.06 times the minimum energy per token; tighter bounds reduce it to 8 or 4 req/s and raise the ratio to 1.44 or 2.53. For the long workload, the default ratio of 2.34 falls to 1.35 with a 20 s E2E bound and a TTFT bound of at least 1 s, and no tested rate is feasible under 8 of the 20 pairs, because even at low load its requests take about 5 s to generate 256 tokens.

TABLE V

MOST ENERGY-EFFICIENT SLO-FEASIBLE LOAD (REQ/S) BY LATENCY BOUNDS, WITH ITS RATIO TO THE SWEEP’S MINIMUM ENERGY PER TOKEN IN PARENTHESES. “NONE”: NO LOAD REACHES 95% ATTAINMENT.

| E2E (s)        | 0.25     | 0.5       | 1         | 2         | 5         |
| -------------- | -------- | --------- | --------- | --------- | --------- |
| Short workload |          |           |           |           |           |
| 5              | 4 (2.53) | 8 (1.44)  | 8 (1.44)  | 8 (1.44)  | 8 (1.44)  |
| 10             | 8 (1.44) | 8 (1.44)  | 12 (1.06) | 12 (1.06) | 12 (1.06) |
| 20             | 8 (1.44) | 12 (1.06) | 12 (1.06) | 12 (1.06) | 12 (1.06) |
| 30             | 8 (1.44) | 12 (1.06) | 12 (1.06) | 12 (1.06) | 12 (1.06) |
| Long workload  |          |           |           |           |           |
| 5              | none     | none      | none      | none      | none      |
| 10             | none     | 1 (2.34)  | 1 (2.34)  | 1 (2.34)  | 1 (2.34)  |
| 20             | none     | 1 (2.34)  | 2 (1.35)  | 2 (1.35)  | 2 (1.35)  |
| 30             | none     | 1 (2.34)  | 2 (1.35)  | 2 (1.35)  | 2 (1.35)  |

TABLE VI

MOST EFFICIENT FEASIBLE LOAD (REQ/S) AND ENERGY RATIO UNDER ALTERNATIVE SLO DEFINITIONS. TPOT BOUNDS USE TTFT ≤ 1 S AND 95% ATTAINMENT; ATTAINMENT TARGETS USE THE DEFAULT BOUNDS.

|       | TPOT bound (ms) |          |          |           |           | Att. target |          |
| ----- | --------------- | -------- | -------- | --------- | --------- | ----------- | -------- |
|       | 25              | 40       | 50       | 75        | 100       | 90%         | 99%      |
| Short | 4 (2.53)        | 8 (1.44) | 8 (1.44) | 12 (1.06) | 12 (1.06) | 12 (1.06)   | 8 (1.44) |
| Long  | 0.5 (4.07)      | 1 (2.34) | 2 (1.35) | 2 (1.35)  | 2 (1.35)  | 1 (2.34)    | 1 (2.34) |

Because the long workload generates twice as many output tokens, an absolute E2E bound constrains the two workloads differently, so we also repeat the analysis with a bound on time per output token (TPOT), measured after the first token [2], [6]. Across the five TPOT bounds (Table VI), the ratios range from 1.06 to 2.53 for the short workload and from 1.35 to 4.07 for the long workload, and the minimum-energy load remains infeasible in every case. Raising the attainment target from 95% to 99% moves the short-workload optimum from 12 to 8 req/s and its ratio from 1.06 to 1.44; lowering it to 90% changes neither workload’s selection.

**Answer to RQ2.** No tested latency bound makes the minimum-energy load feasible. The feasible optimum costs 1.06–2.53 times the minimum for the short workload and 1.35–4.07 times for the long workload.

## VI. RQ3: THE CLIENT’S HTTP CONNECTION HANDLING

## A. Setup

We compare vLLM and llama.cpp serving Qwen2.5-7B short-workload requests in a closed loop at 1, 8, and 32 concurrent requests. vLLM uses AWQ int4 and llama.cpp GGUF Q4_K_M, so the comparison is between two stack-and-format pairs and does not separate the serving stack from the quantization format. Both use the same load generator, tokenizer, and session. We measure each pair under both settings of the client’s HTTP connection handling: _connection reuse_, the client’s default, which keeps a pool of connections, and _connection close_, in which the Connection: close

TABLE VII

CLOSED-LOOP RUNS OF VLLM AND LLAMA.CPP BY CONNECTION SETTING (CONN.), AUGUST 15, 2026. _c_: CONCURRENCY; DONE: COMPLETED/ISSUED REQUESTS; TOK/S COUNTS OUTPUT TOKENS OF COMPLETED REQUESTS; TTFT, ITL: MEDIAN (MS); W: RUN-NORMALIZED GPU POWER; ATT.: SLO ATTAINMENT (%).

| Stack     | _c_ Conn. | Done      | tok/s  | TTFT | ITL  | W   | J/tok | Att.  |
| --------- | --------- | --------- | ------ | ---- | ---- | --- | ----- | ----- |
| vLLM      | 1 reuse   | 200/200   | 61.4   | 187  | 12.4 | 188 | 3.060 | 94.0  |
|           | close     | 200/200   | 148.9  | 58   | 6.0  | 310 | 2.083 | 100.0 |
|           | 8 reuse   | 800/800   | 517.4  | 683  | 8.8  | 254 | 0.491 | 99.5  |
|           | close     | 800/800   | 820.2  | 355  | 6.3  | 344 | 0.419 | 100.0 |
|           | 32 reuse  | 1600/1600 | 862.1  | 932  | 13.3 | 269 | 0.312 | 86.1  |
|           | close     | 1600/1600 | 1542.4 | 469  | 8.2  | 405 | 0.262 | 98.6  |
| llama.cpp | 1 reuse   | 200/200   | 144.3  | 70   | 6.2  | 344 | 2.385 | 100.0 |
|           | close     | 200/200   | 145.6  | 66   | 6.2  | 347 | 2.383 | 100.0 |
|           | 8 reuse   | 713/800   | 471.3  | 307  | 12.7 | 377 | 0.799 | 89.1  |
|           | close     | 800/800   | 482.8  | 307  | 12.5 | 382 | 0.791 | 100.0 |
|           | 32 reuse  | 1421/1600 | 745.1  | 221  | 25.2 | 254 | 0.341 | 86.8  |
|           | close     | 1600/1600 | 755.6  | 222  | 24.7 | 256 | 0.339 | 98.0  |

Fig. 3. Output throughput of vLLM (AWQ int4) and llama.cpp (GGUF Q4_K_M) by HTTP connection setting and closed-loop concurrency.

header makes every request open a new connection. All twelve runs were measured on August 15, 2026, once per configuration and setting, with the six reuse runs preceding the six close runs. llama.cpp uses as many processing slots as concurrent requests, each with 4,096 tokens of context.

## B. Results

In this session, the two connection settings gave different results for the two pairs (Table VII and Fig. 3). Compared with connection close, vLLM lost 59%, 37%, and 44% of its throughput at 1, 8, and 32 concurrent requests, respectively. llama.cpp lost at most 2.4% of its throughput, but 87 of 800 requests failed at concurrency 8 and 179 of 1600 at concurrency 32. The client reported these failures as server disconnects. At one concurrent request, vLLM’s run-normalized power with reuse was lower (188 versus 310 W) but its total energy 47% higher (78.3 versus 53.3 kJ).

The measured comparison at one concurrent request also differed by connection setting. With reuse, llama.cpp delivered 2.35 times the throughput of vLLM and used less energy per token (2.39 versus 3.06 J). With close, the gap became a near tie: vLLM’s throughput was 2.3% higher and its energy per token lower (2.08 versus 2.38 J). Each value comes from one run, the reuse runs came first, and the October repeat under another driver measured a 7.9% lead (Section VI-C), so the small lead is a numerical reversal in this configuration, not evidence that vLLM is intrinsically faster. At 8 and 32 concurrent requests, vLLM led under both settings, by 10% and 16% with reuse and by 70% and 104% with close. Because the pairs serve different weight formats, we also compared their accuracy on 200 GSM8K items [28]: vLLM answers 182 correctly and llama.cpp 180, with no statistically detectable difference (paired McNemar test, _p_ = 0.80).

SLO attainment also differed by connection setting; the per-request records give it for every run under the default SLO (Table VII). With reuse, four of the six configurations missed the 95% target: llama.cpp at 8 and 32 concurrent requests, because about 11% of its requests failed, and vLLM at 1 and 32 concurrent requests, whose TTFT p95 exceeded 1 s (1,084 and 1,231 ms). With close, all six reached at least 98.0%. The vLLM run at one concurrent request with reuse shows why medians are not enough: its median TTFT is 187 ms, far below the bound, yet 6% of its requests miss the SLO. These single runs do not establish that either setting generally serves requests better; they show that, in this session, SLO feasibility differed between connection settings and could not be read from throughput or medians.

## C. What the Measurements Do Not Establish

The August runs give the size of the connection-handling effect in that session but not its cause. llama.cpp’s HTTP server uses a 5 s keep-alive timeout and a limit of 100 requests per connection, so it may close connections that the client still holds in its pool; this fits the reported disconnects, but we did not test it. For vLLM at one concurrent request, median TTFT was 187 ms with reuse against 58 ms with close and median ITL 12.4 against 6.0 ms, while GPU power was lower, which suggests that the GPU waited longer during request processing. Because all latencies are measured at the client, the runs cannot separate delays in the client’s connection pool, HTTP transport, response streaming, the server’s HTTP handling, and inference scheduling, and they do not rule out a contribution from the benchmark harness.

Two controls narrow the explanation without settling it. An open-loop run of the short workload at 4 req/s (BF16) with connection close, five days after the original reuse run, changed throughput by 0.05% and energy per token by 1.4%, kept attainment at 100%, and moved median ITL from 16.8 to 17.4 ms and TTFT p95 from 158 to 170 ms, within the variation between sessions. Because this control also differs in weight format, load, and session, it does not isolate the load generator, and we did not repeat it at higher loads. Raising vLLM’s batch limit from 256 to 512 sequences changes its throughput at 32 concurrent requests by only 0.2%.

On October 7, before other measurements, we reran one configuration, vLLM at 8 concurrent requests with connection close, as a drift check against August. With the GPU driver (610.60 instead of 595.95) as the one recorded change, its throughput was 7.1% higher and its TTFT p95 11% lower. We therefore remeasured all six connection-close configurations later that day as one session. Relative to August, vLLM’s throughput rose by 6.1%, 7.3%, and 7.9% at 1, 8, and 32 concurrent requests and llama.cpp’s by 0.6%, 1.4%, and 0.7%, so vLLM’s lead at one concurrent request grew from 2.3% to 7.9%. One pair of sessions cannot establish the driver as the cause. Because the shift differed by stack and reuse runs exist only for August, pooling sessions would bias each comparison by a different amount, so Table VII contains only the matched August runs. The drift-check run is superseded by the follow-up’s own 8-request run.

The excluded November runs (Section III-E) did not reproduce the vLLM slowdown: in four interleaved pairs at one concurrent request, reuse and close gave nearly equal throughput, close to the August close value. We could not determine whether the harness revision, the machine state, or another factor explains the difference. The RQ3 results therefore describe the August 15 session only.

**Answer to RQ3.** In the August 15 session, with reuse rather than close, vLLM’s throughput was 37%–59% lower, about 11% of llama.cpp requests failed at concurrency 8 and 32, and four of six configurations fell below 95% attainment (none with close). At one concurrent request, llama.cpp was 2.35 times faster with reuse and nearly tied with close. Later runs outside the dataset did not reproduce the vLLM slowdown, and its cause is unknown.

## VII. RQ4: QUANTIZATION AND MODEL SIZE

The energy benefit of quantization varies with the offered load. We compare BF16 and AWQ int4 [29] for the 7B model at 2, 8, and 16 req/s, measuring both formats within the same session at each rate (Table VIII). At 2 req/s, AWQ reduces energy per token by 15.6% and median ITL from 16.7 to 6.5 ms. At 8 req/s, the saving falls to 2.2%, smaller than the variation across BF16 sessions at this rate (Table IV). A GPTQ checkpoint [30] performs similarly at 8 req/s (0.369 J per token; median ITL 6.98 versus 6.89 ms for AWQ). In a 50-item GSM8K check, BF16 answers 48 items correctly and AWQ 46 (paired McNemar test, _p_ = 0 _._ 62), which detects no significant difference but cannot establish equivalence.

At 16 req/s, both formats are overloaded. AWQ’s energy per token is 3.1% lower (0.271 versus 0.279 J), yet its SLO attainment is 0.8%, against 0.0% for BF16, so the energy gain does not make either configuration SLO-feasible. Throughput is nearly identical (1,606 and 1,607 tokens per second), and quantization still reduces memory pressure: the KV cache is 47% full with AWQ versus 87% with BF16, and AWQ avoids the 239 preemptions observed with BF16. This is the later of the two pairs in Section III-D; the earlier pair showed a much larger AWQ advantage, so the near-parity at saturation is sensitive to run selection.

Model size shows the same limitation under memory pressure. Among five AWQ int4 models at 4 req/s (Table VIII,

TABLE VIII

QUANTIZATION AND MODEL SIZE (OPEN LOOP, SHORT WORKLOAD). TOP: 7B BF16 VERSUS AWQ INT4. BOTTOM: AWQ INT4 MODELS AT 4 REQ/S. ITL IS P50 AND TTFT P95 (MS); ATT. IS SLO ATTAINMENT (%); W IS RUN-NORMALIZED GPU POWER.<sup>_†_</sup> CONTEXT: 1,024 TOKENS.

| Rate | tok/s BF16 | tok/s AWQ | ITL BF16 | ITL AWQ | Att. BF16 | Att. AWQ | J/tok BF16 | J/tok AWQ |
| ---- | ---------- | --------- | -------- | ------- | --------- | -------- | ---------- | --------- |
| 2    | 253        | 255       | 16.7     | 6.5     | 100.0     | 100.0    | 1.275      | 1.077     |
| 8    | 1,011      | 1,019     | 23.1     | 6.9     | 100.0     | 100.0    | 0.383      | 0.374     |
| 16   | 1,606      | 1,607     | 96.7     | 172.3   | 0.0       | 0.8      | 0.279      | 0.271     |

| Model             | tok/s | TTFT    | Att.  | W   | J/tok |
| ----------------- | ----- | ------- | ----- | --- | ----- |
| 1.5B              | 511   | 43      | 100.0 | 190 | 0.371 |
| 3B                | 511   | 59      | 100.0 | 235 | 0.461 |
| 7B                | 510   | 111     | 100.0 | 332 | 0.650 |
| 14B               | 508   | 368     | 100.0 | 382 | 0.752 |
| 32B<sup>_†_</sup> | 110   | 693,006 | 0.5   | 373 | 3.398 |

bottom), energy per token increases from 0.371 J for 1.5B to 0.752 J for 14B and TTFT p95 from 43 to 368 ms, while every request meets the SLO. The 32B weights leave only 0.58 GiB for the KV cache, preventing the server from starting with a 4,096-token context. Even after reducing the context to 1,024 tokens, throughput reaches only 110 of the 512 offered tokens per second, the server preempts 388 requests, and SLO attainment is 0.5%. Energy per token is 4.5 times that of the 14B model, and energy per SLO-compliant token reaches 680 J, so almost none of this energy serves a request on time. Because this run also uses a shorter context, it reflects a memory-constrained configuration, not model size alone.

**Answer to RQ4.** AWQ saves 15.6% energy per token at 2 req/s but 2.2% at 8 req/s; at 16 req/s its gain coexists with 0.8% attainment and depends on run selection. The memory-constrained 32B configuration fails the SLO.

## VIII. IMPLICATIONS FOR BENCHMARK REPORTS

Alongside throughput and energy per token, LLM serving benchmark reports should state the latency SLO and the fraction of requests that meet it, identify the measured SLO-feasible load with the lowest energy per token, and report energy per SLO-compliant token. These metrics separate configurations that serve requests on time from those that reach low energy per token through overload (RQ1) or improve efficiency while attainment stays near zero (RQ4), and per-request records let readers apply other thresholds (RQ2).

Reports should also describe the client: open-loop or closed-loop load, the arrival process, and HTTP connection handling. Serving stacks should be compared under identical connection settings, with a control experiment that isolates their effect, because in one of our sessions the measured comparison differed between connection settings (RQ3). Reports should also count failed requests, which throughput omits.

Finally, comparisons should account for measurement variation: compare configurations within one session when possible, repeat a key comparison in another session before generalizing it, report repeated-run variation, the GPU power limit, and the energy window, and remeasure a reference configuration after a driver or software update. These recommendations follow from how the metrics are defined and may apply beyond our testbed; the effect sizes we report do not.

## IX. THREATS TO VALIDITY

_Construct validity._ Energy covers the GPU board, not the whole system, and sampling at about 0.5 s intervals may miss short transients [24]. The synthetic workloads trade realism for control (Section III-B), and attainment depends on the thresholds and the measurement duration (Section V).

_Internal validity._ Most configurations were measured once, and the load sweep used fixed arrival sequences in order of increasing rate, so host activity, session drift, and arrival patterns may affect individual points. In RQ3, reuse runs preceded close runs, so time-order effects cannot be excluded.

_External validity._ We tested one RTX 4090 under Windows with WSL2, one model family, two synthetic workloads, one version and quantization format per serving stack, and one benchmark client. Arrivals are stationary Poisson processes, so the results do not establish behavior under bursty or time-varying traffic, and we measure the serving stage, not retrieval or complete applications.

_Conclusion validity._ Most comparisons lack repetitions for statistical inference. The 5.6% short-workload premium comes from a single run near the feasibility boundary, the 2.34-fold long-workload premium depends on the workload, the thresholds, and the rate grid, and the connection-handling effect is a single-session observation with an unknown mechanism.

## X. CONCLUSION

Throughput and energy per token alone do not show whether a self-hosted LLM serving configuration provides acceptable latency-constrained service. Future work will examine loads near the SLO-feasibility boundary, independently varied input and output lengths, bursty and time-varying arrivals, other GPU power limits, whether and why connection reuse slows a serving stack, and other hardware, model families, clients, production workloads, and complete RAG pipelines.

## DATA AVAILABILITY

The replication artifact (harness, configurations, raw per-request and GPU power records, and the analysis scripts that reproduce the results) is available at https://doi.org/10.6084/m9.figshare.35009725.

## ACKNOWLEDGMENT

This work was supported in part by the U.S. National Science Foundation under NSF Award No. 2544013. Any opinions, findings, and conclusions or recommendations expressed in this material are those of the authors and do not necessarily reflect the views of the National Science Foundation.

## REFERENCES

- [1] J. Knoop and H. Holtmann, “Private LLM inference on consumer Blackwell GPUs: A practical guide for cost-effective local deployment in SMEs,” _arXiv preprint arXiv:2601.09527_ , 2026.

- [2] C. Patil, “Beyond per-token pricing: A concurrency-aware methodology for LLM infrastructure cost estimation,” _arXiv preprint arXiv:2606.11690_ , 2026.

- [3] S. Samsi, D. Zhao, J. McDonald, B. Li, A. Michaleas, M. Jones, W. Bergeron, J. Kepner, D. Tiwari, and V. Gadepally, “From words to watts: Benchmarking the energy costs of large language model inference,” in _Proc. IEEE High Performance Extreme Computing Conference (HPEC)_ , 2023.

- [4] J.-W. Chung, J. J. Ma, R. Wu, J. Liu, O. J. Kweon, Y. Xia, Z. Wu, and M. Chowdhury, “The ML.ENERGY benchmark: Toward automated inference energy measurement and optimization,” in _Advances in Neural Information Processing Systems 38 (NeurIPS)_ , 2025, pp. 121 191–121 219.

- [5] J. Delavande, R. Pierrard, and S. Luccioni, “Understanding efficiency: Quantization, batching, and serving strategies in LLM energy use,” _arXiv preprint arXiv:2601.22362_ , 2026.

- [6] Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang, “DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving,” in _Proc. 18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)_ , 2024.

- [7] Z. Wang, S. Li, Y. Zhou, X. Li, Z. Zhang, N. Cam-Tu, R. Gu, C. Tian, G. Chen, and S. Zhong, “Revisiting service level objectives and system level metrics in large language model serving,” _arXiv preprint arXiv:2410.14257_ , 2024.

- [8] B. Schroeder, A. Wierman, and M. Harchol-Balter, “Open versus closed: A cautionary tale,” in _Proc. 3rd USENIX Symposium on Networked Systems Design and Implementation (NSDI)_ , 2006.

- [9] A. Chandrasekar and J. Kramberger, “Identifying and mitigating systemic measurement bias in production LLM inference benchmarks,” _arXiv preprint arXiv:2605.24217_ , 2026.

- [10] T. Mytkowicz, A. Diwan, M. Hauswirth, and P. F. Sweeney, “Producing wrong data without doing anything obviously wrong!” in _Proc. 14th International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_ , 2009.

- [11] Qwen Team, “Qwen2.5 technical report,” _arXiv preprint arXiv:2412.15115_ , 2024.

- [12] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, “Efficient memory management for large language model serving with PagedAttention,” in _Proc. 29th ACM Symposium on Operating Systems Principles (SOSP)_ , 2023.

- [13] The ggml authors, “llama.cpp: LLM inference in C/C++,” https://github.com/ggml-org/llama.cpp, commit 6b4344e, accessed Aug. 2026.

- [14] V. J. Reddi, C. Cheng, D. Kanter, P. Mattson, G. Schmuelling, C.-J. Wu, B. Anderson, M. Breughe, M. Charlebois, W. Chou _et al._ , “MLPerf inference benchmark,” in _Proc. ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA)_ , 2020.

- [15] A. S. Luccioni, Y. Jernite, and E. Strubell, “Power hungry processing: Watts driving the cost of AI deployment?” in _Proc. ACM Conference on Fairness, Accountability, and Transparency (FAccT)_ , 2024.

- [16] J. Fernandez, C. Na, V. Tiwari, Y. Bisk, S. Luccioni, and E. Strubell, “Energy considerations of large language model inference and efficiency optimizations,” in _Proc. 63rd Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2025, pp. 32 556–32 569.

- [17] M. M. A. Ifath and I. Haque, “Characterizing performance-energy tradeoffs of large language models in multi-request workflows,” _Proceedings of the ACM on Measurement and Analysis of Computing Systems_ , vol. 10, no. 1, pp. 1–26, 2026.

- [18] N. Zine, T. Coignion, V. Stoico, C. Quinton, I. Malavolta, R. Rouvoy, and P. Lago, “Attention to detail: Evaluating energy, performance, and accuracy trade-offs across vLLM configurations,” _arXiv preprint arXiv:2607.09172_ , 2026.

- [19] K. Pronk and Q. Zhao, “Benchmarking energy efficiency of large language models using vLLM,” _arXiv preprint arXiv:2509.08867_ , 2025.

- [20] J. Stojkovic, C. Zhang, Í. Goiri, J. Torrellas, and E. Choukse, “DynamoLLM: Designing LLM inference clusters for performance and energy efficiency,” in _Proc. IEEE International Symposium on High Performance Computer Architecture (HPCA)_ , 2025, pp. 1348–1362.

- [21] A. K. Kakolyris, D. Masouros, P. Vavaroutsos, S. Xydis, and D. Soudris, “throttLL’eM: Predictive GPU throttling for energy efficient LLM inference serving,” _arXiv preprint arXiv:2408.05235_ , 2024.

- [22] A. Georges, D. Buytaert, and L. Eeckhout, “Statistically rigorous Java performance evaluation,” in _Proc. 22nd ACM SIGPLAN Conference on Object-Oriented Programming, Systems, Languages, and Applications (OOPSLA)_ , 2007.

- [23] A. S. Abdelfattah, N. Tirumalai, I. Mohanan, X. Li, P. Wang, D. Dhurjati, and E. Sung, “Load testing for machine learning model serving systems at scale,” _arXiv preprint arXiv:2606.22013_ , 2026.

- [24] Z. Yang, K. Adamek, and W. Armour, “Accurate and convenient energy measurements for GPUs: A detailed study of NVIDIA GPU’s built-in power sensor,” in _Proc. International Conference for High Performance Computing, Networking, Storage, and Analysis (SC)_ , 2024.

- [25] Q. Luo, K. Li, Z. Wang, and Y. Chen, “Where does the energy go? profiling LLM agent inference on Blackwell GPUs,” _arXiv preprint arXiv:2609.29707_ , 2026.

- [26] T. Gregersen, P. Patel, and E. Choukse, “Input-dependent power usage in GPUs,” _arXiv preprint arXiv:2409.18324_ , 2024.

- [27] NVIDIA, “AIPerf metrics reference,” https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference, version 0.13.0, accessed Nov. 2026.

- [28] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman, “Training verifiers to solve math word problems,” _arXiv preprint arXiv:2110.14168_ , 2021.

- [29] J. Lin, J. Tang, H. Tang, S. Yang, W.-M. Chen, W.-C. Wang, G. Xiao, X. Dang, C. Gan, and S. Han, “AWQ: Activation-aware weight quantization for LLM compression and acceleration,” in _Proc. Machine Learning and Systems (MLSys)_ , 2024.

- [30] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, “GPTQ: Accurate post-training quantization for generative pre-trained transformers,” in _Proc. International Conference on Learning Representations (ICLR)_ , 2023.
