# BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching

> **Paper metadata**
>
> - **Authors:** Nengneng Yu, Peiqing Chen, Yuchen You, Sixian Xiong, Yibo Zhao, Lin Yang, Zaoxing Liu
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-14; revision 2026-12-18
> - **Identifier:** arXiv:2612.22935v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.22935v2)
> - **Ingest source:** `README/Papers/pdfs/bigrabbit-concurrent-local-moe-serving-with-dynamic-right-sized-batching.pdf` ([PDF](https://arxiv.org/pdf/2612.22935))
> - **Source SHA-256:** `46380b248030855401450cdef4129ea39fe9bd48a018472a5f619091fd8a6ec5`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [XShare: Collaborative in-Batch Expert Sharing for Faster MoE Inference](./xshare-collaborative-in-batch-expert-sharing-for-faster-moe-inference.md) — Separate unchanged routing from expert-selection changes when amortizing reads.
- [Accelerating Offloading-Based MoE Inference by Interleaving Concurrent Requests](./accelerating-offloading-based-moe-inference-by-interleaving-concurrent-requests.md) — Separate unchanged routing from expert-selection changes when amortizing reads.

---

December 2026 

**BIGRABBIT TECHNICAL REPORT** 

# BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching 

**Nengneng Yu**<sup>1,∗</sup>, **Peiqing Chen**<sup>1,∗</sup>, **Yuchen You**<sup>1</sup>, **Sixian Xiong**<sup>1</sup>, **Yibo Zhao**<sup>1</sup>, **Lin Yang**<sup>2</sup>, **Zaoxing Liu**<sup>1</sup> 

<sup>1</sup>University of Maryland, College Park <sup>2</sup>University of California, Los Angeles 

Code: https://github.com/ProjectDMX/BigRabbit 

## Abstract 

Self-hosted mixture-of-experts (MoE) models on consumer GPUs increasingly serve concurrent users and parallel agents. Because their weights exceed GPU memory, local engines keep only an expert cache on the GPU, where it competes with request state for memory. Decode throughput therefore peaks at an interior batch size that shrinks as contexts grow, and existing engines miss it: serial execution forfeits up to 6.35× decode throughput, and datacenter-style continuous batching loses up to 1.86×. We present BigRabbit, an offloaded MoE serving engine that keeps the batch right-sized throughout serving. BigRabbit rests on three ideas: (1) a performance model that predicts expert misses from only two workload parameters and provably has a unique optimal batch size; (2) an online learner that tracks this optimum, which we prove approximates an offline clairvoyant schedule without knowing future arrivals or output lengths; and (3) a CUDA virtual-memory pool that moves GPU memory between request state and the expert cache without copying, with surplus requests paused to host memory instead of recomputed. Across three consumer GPUs and MoE models from 35B to 320B parameters, BigRabbit averages 1.4% more decode time than an offline schedule that knows request lengths in advance, delivers up to 1.75× the decode throughput of Strata, the fastest open-source baseline, and completes a multi-agent build 1.13× faster than tuned Strata and up to 6.58× faster than other local engines. 

## 1 Introduction 

Growing privacy requirements and the need for frontier-level capabilities are driving organizations and developers to deploy large, open-weight mixture-of-experts (MoE) models locally on consumer- and workstation-grade hardware. Locally deployed agents perform complex, multi-step workflows, such as navigating proprietary codebases, running automated test suites, and processing sensitive client documents, which demand strong reasoning while keeping data on-premise. These deployments increasingly serve concurrent agentic workloads: small teams share local workstations, while coding agents spawn parallel subagents for concurrent tasks [3, 21, 38]. 

In this paper, we focus on serving these concurrent workloads on a workstation with consumer GPUs (e.g., NVIDIA RTX 4090/5090 and Pro series GPUs): as request contexts grow during decoding, the engine must decide how many requests to run together to maximize aggregate decode throughput. At first glance, this may seem like a solved problem. In the cloud, high-end GPUs keep all model weights resident, and load spikes are absorbed by scaling out across replicas [44, 58]. Since weights occupy a fixed footprint, the remaining GPU memory is free for request state, and continuous batching [27, 56] maximizes throughput by admitting waiting requests at each decode step whenever memory is available. 

Unfortunately, this playbook does not carry over to a local workstation for three reasons: (1) **Model weights do not fit.** When MoE weights exceed consumer GPU memory, local engines resort to expert offloading: complete weights reside in host memory, while the GPU caches only frequently reused experts (i.e., _expert cache_ ) [49, 59]. (2) **Batching becomes a trade-off.** Every running request’s KV cache now competes with the expert cache for the same GPU memory. Admitting one more request amortizes shared per-step work over more tokens, but shrinks the expert cache and induces more expert misses, each served by a far slower PCIe transfer or CPU execution. Decode throughput therefore peaks at an interior batch size (Figure 1). (3) **There is no scale-out escape hatch.** A workstation has no elastic pool of replicas to shed load to, so the engine must resolve this contention in place.









**Figure 1. Expert offloading breaks MoE batching.** (a) Throughput rises with batch size; (b) KV caches evict experts, lowering throughput at large batches. 

**Figure 2. BigRabbit completes a multi-agent build faster than existing local engines** (RTX 5090, Qwen3.8-Flash-Next): build progress (top) and built scene (bottom). 

 

In essence, this revives the classic operating-systems problem of right-sizing the degree of multiprogramming to prevent thrashing [5]: the engine must dynamically balance GPU memory between request state and the expert cache. This balance point moves as contexts grow and requests arrive and finish. Ideally, a local serving engine can approach optimal performance<sup>1</sup> by always running a _right-sized_ batch: the batch size that maximizes decode throughput given the GPU memory that running requests currently hold. 

State-of-the-art serving engines lack a principled method to choose the batch size [35, 62]. Popular local engines such as Strata [35], llama.cpp [32], and Ollama [37] default to serial execution, forfeiting 1.88–6.35× decode throughput (§8.3). No static setting suffices: the optimal batch size ranges from 19 to 40 on the same hardware, leaving a fixed batch size 1.32× slower (§8.3). Datacenter continuous batching, as in vLLM [27], fares no better: it treats the expert cache as free memory, so each admission evicts experts and overshoots the optimum, losing up to 1.86× in throughput. 

The root cause is the lack of a _performance model for expert offloading_ . Prior LLM scheduling models [4, 17, 25, 39] formulate batching under KV-cache budgets, but assume GPU-resident weights and omit weight-transfer costs. Conversely, cost models for MoE offloading either search batch sizes offline without modeling expert misses [8, 52], or treat concurrency as a fixed input [59] and adjust GPU memory between experts and request state based on heuristics [16, 26]. 

We present BigRabbit, an offloaded MoE serving engine for concurrent workloads on consumer GPUs. Rather than fixing a batch size or filling GPU memory greedily, BigRabbit keeps the running batch right-sized throughout serving: it admits, pauses, and resumes requests to hold GPU memory at the throughput-maximizing balance between request state and the expert cache. Realizing BigRabbit requires answering three key questions: 

**Q1: Where does the optimal batch size lie?** We answer this question with a performance model of decode step time as a function of batch size, to our knowledge the first for serving in which request state competes with the expert cache. It needs no routing prediction: two workload parameters, expert popularity skew and within-request expert reuse, suffice to model expert misses. Two insights follow. First, adding a request amortizes the shared cost of a decode step over more tokens but takes GPU memory from the expert cache; we prove that per-token decode time therefore has a unique optimal batch size, which shrinks as contexts grow. Second, and more surprisingly, the total memory that requests hold across all decoded tokens is the same under any schedule, so simply tracking the current optimum, without knowing future arrivals or output lengths, provably approximates an offline clairvoyant schedule.

> 1We focus on decode throughput: prefill activates nearly every expert regardless of cache size and thus faces no such trade-off (§6.2); §9 discusses other objectives. 





**Figure 3. Expert offloading creates a moving interior peak.** Across models and GPUs under (a, b) combined CPU–PCIe and (c, d) PCIe-only execution, optimal batch size spans 2–48, drops 2–4× at 30K context, and penalizes under- or over-batching by up to 6.3× and 3.0×. 

 

**Q2: How can the optimal batch size be tracked online?** Our model reduces tracking a moving optimum to learning just two workload parameters that are insensitive to context length. BigRabbit fits them from execution feedback while serving normally, then recomputes the optimal batch size directly from the model whenever request memory shifts. 

**Q3: How can the batch be changed at runtime with low cost?** BigRabbit does so with two mechanisms. A unified GPU memory pool brings OS-style virtual memory to GPU tensors via CUDA VMM: it remaps physical blocks between request state and the expert cache under fixed virtual addresses, without copying data, rewriting kernels, or recapturing CUDA graphs (§6.1). A lightweight scheduler pauses surplus requests into a host state tier instead of recomputing them; since admission order does not affect near-optimality, pausing the newest requests suffices (§6.2). 

We evaluate BigRabbit on the 125B-parameter Qwen3.8-Flash-Next [41] across three consumer GPUs and three quantization levels, and test generality on models from 35B (Qwen3.6-35B-A3B) to 320B parameters (GLM-5.3-Flash). Its online schedule averages only 1.4% more decode time than an offline LP schedule that knows request lengths in advance, and it delivers up to 1.75× the decode throughput of Strata [35], a highly optimized open-source baseline, on coding-agent and long-reasoning workloads. On a multi-agent 3D-scene build (Figure 2), it finishes in 15.9 min, against 18.0 min for tuned Strata and 46–104 min (up to 6.58× slower) for FreeToken [19], llama.cpp [32], and Ollama [37]. 

In summary, we contribute (1) a principled performance model of offloaded MoE serving with a provably unique optimum that greedy tracking nearly attains (§4); (2) an online learning algorithm that tracks this optimum (§5); and (3) the design and implementation of BigRabbit (§6, §7). 

## 2 Background and Motivation 

### 2.1 GPU Memory in LLM Serving 

LLM inference stores model weights and per-request state in device memory for higher serving throughput, alongside temporary activations and execution buffers. Model weights are shared across requests and occupy a fixed memory footprint for a given model and quantization. Per-request state consists primarily of the KV cache, which retains prior tokens’ key and value projections for reuse during decoding. Under full attention, the KV cache footprint grows linearly with both the number of active requests and their context lengths. Recent hybrid architectures also include recurrent layers such as Gated DeltaNet [54], whose per-request state has a fixed size independent of context length. When all weights fit in GPU memory, they consume a fixed share of capacity, and the remaining space bounds how much request state the GPU can hold. Datacenter engines therefore batch as many concurrent requests as this remaining memory allows, amortizing shared step costs to maximize GPU utilization [27, 56]. In local serving, however, frontier models often exceed device memory altogether and must be served by offloading weights to host memory.



 

### 2.2 MoE Serving and Expert Offloading 

Mixture-of-experts models make such local offloading practical by replacing dense feed-forward layers with sparse expert networks, where a router activates only a small subset of experts per token. For example, Qwen3.8-Flash-Next has 48 MoE layers with 512 experts per layer, routing each token to 10 experts and activating only 6B of its 125B parameters [41]. Because each token touches only a small fraction of the weights, local MoE serving engines keep full expert weights in host memory or storage and maintain an on-GPU expert cache rather than streaming entire layers [32, 53, 55, 60]. Cached experts execute directly on the GPU; on a cache miss, the engine either fetches the missing expert over PCIe [32, 53] or executes it on the CPU [10, 48, 53]. Because PCIe and CPU memory bandwidth are far lower than GPU memory bandwidth, serving misses dominates decode step time, making expert-cache capacity the primary determinant of decode throughput. 

### 2.3 Why Offloading Breaks LLM Batching 

_Offloading changes what spare GPU memory means._ In datacenter serving, memory left over after request state sits idle, so filling it with more requests is almost always the right call. Under expert offloading, that same memory holds cached experts, and admitting a request is no longer free. **The request in fact costs twice** : its tokens activate additional experts, while its state takes away the very memory that would cache them (Figure 1b). Since batching still amortizes shared per-step work, throughput first rises with batch size and then falls. 

Our measurements on real testbeds bear this out (Figure 3). Decode throughput **peaks at an interior batch size** , anywhere from 2 to 48 depending on the model and GPU. **Missing the peak is costly in either direction** : under-batching loses up to 6.3× to underutilization, and over-batching loses up to 3.0× to cache thrashing. Nor does the peak stay put: as contexts lengthen from 1K to 30K tokens, growing request state squeezes the expert cache and cuts the optimal batch size by 2–4×. 

Local serving workloads easily exceed this moving peak. When a small team shares one workstation [1, 7, 46] and coding sessions fan out parallel subagents [3, 21, 38], the number of requests ready at once is well above the optimal batch size. Yet existing local engines have no principled runtime policy for how many of them to admit. Strata defaults to serial serving after observing an 11%–24% throughput drop under parallel execution [35], while the concurrent modes of other engines rely on static slot limits with max-context reservation [19, 32, 37]. Recent offloading systems recognize that memory allocation must adapt as contexts grow [16, 53] and that shared GPU memory needs admission control [49], but none determines the optimal runtime concurrency. 

**Takeaway.** _Running too few requests underutilizes the GPU, running too many thrashes the expert cache, and any static batch setting breaks as contexts grow._ 

## 3 BigRabbit Overview 

BigRabbit maximizes the decode throughput of offloaded MoE serving by keeping the running batch right-sized as the memory held by active requests changes. It does so with a closed control loop of three components (Figure 4): a _concurrency learner_ that sets the target batch size, a _scheduler_ that enforces it, and a _worker_ that executes each batch and manages memory. 

**Workflow.** Requests wait in a queue. _⃝_ 1 Once per round of decode steps, the learner uses the performance model (§4) and the worker’s reports to update the target batch size. _⃝_ 2 Before each decode step, the scheduler compares the running batch with this target. If the batch is too small, it resumes paused requests and then admits queued ones; if it is too large, it pauses the most recently admitted requests. _⃝_ 3 The worker executes the step and reports its batch size, cache capacity, and miss count. It keeps all expert weights in host memory and shares one GPU memory pool between request state and the expert cache: a missing expert is fetched over PCIe or run on the CPU, and a paused request’s state moves to a host state tier, freeing its GPU memory for the expert cache.







**Figure 4. BigRabbit architecture.** In this example, the target batch size falls from four to three: the scheduler pauses Request 4, and its GPU memory is lent to the expert cache. 

 

This loop is only as good as the target it computes and the cost of enforcing that target. Realizing it therefore raises three challenges, which the next three sections address in turn. 

**Challenge 1: Finding an optimum that depends on unpredictable routing.** An offline sweep cannot find the best batch size: it depends on which experts future tokens activate and moves as contexts grow. Our insight is that the engine need not predict routing: two workload parameters, expert popularity skew and within-request reuse, determine expected misses and yield a step-time model with a unique optimal batch size (§4). 

**Challenge 2: Tracking the optimal batch size online without sacrificing throughput.** The optimal batch size is unknown beforehand and shifts as contexts grow. We recognize that these shifts follow observable request memory, while the two unknown workload parameters are insensitive to context length. Refining them online with cheap probing of adjacent batch sizes keeps BigRabbit near peak throughput at negligible overhead (§5). 

**Challenge 3: Changing the batch without paying for it.** Each batch change moves GPU memory between request state and the expert cache. Static partitions strand memory, and evicting a request discards its context. BigRabbit instead remaps physical GPU blocks under fixed virtual addresses and parks paused requests in host memory (§6). 

## 4 Performance Model and Optimal Batch Size 

**Goal.** We seek the batch size that maximizes decode throughput when request state and the expert cache share GPU memory. Modeling the decode step time as a function of the batch size _𝑘_ yields three results: 

- **Two parameters predict misses (§4.1–§4.2).** Routing is unpredictable, but expert popularity skew ( _𝛼_ ) and within-request reuse ( _𝛽_ ) determine the expected misses of an LRU expert cache.



 

- **The optimum is unique and moves predictably (§4.3, Theorem 1).** A larger batch amortizes the shared step cost but shrinks the expert cache, so per-token decode time has a single minimum, the _concurrency peak_ , which falls as contexts grow. 

- **Following the peak needs no lookahead (§4.4, Theorem 2).** Total request memory across all decoded tokens is the same under every schedule, so for long jobs, keeping each step at its peak stays within a mixing gap of 0.06–0.90% of an offline schedule that knows all request lengths. 

Online control thus reduces to learning ( _𝛼, 𝛽_ ) (§5). 

Throughout, we call the batch size _𝑘_ the _concurrency_ , the number of requests that decode one token each in a step, and memory is counted in slots, one slot holding one expert. Our formal derivations and proofs are in Appendices A–C. 

### 4.1 The Step Time Model 

Our first goal is to express the time of one decode step as a function of the batch size. In each decode step, _𝑘_ running requests advance by one token through every layer: running attention and dense projections, routing tokens to experts, serving uncached experts from host memory, and executing the experts. Following prior MoE performance models [8, 61, 63], we decompose one step’s time _𝑇_ step into three stages, each scaling with batch size _𝑘_ as follows: 

- _Non-expert work_ ( _𝑇_ non-expert) combines a fixed per-step cost (kernel launches and shared dense weights) with a per-request cost linear in _𝑘_ (request-state reads and token sampling) [8, 63]. 

- _Expert execution_ ( _𝑇_ expert _,_ exec) runs the step’s experts from GPU memory. We assume that, at the small batches of local serving, GPU expert execution is memory-bandwidth bound [61], so reading an expert’s weights takes roughly a fixed time _𝑑_ shared by all tokens routed to it. This stage therefore contributes a cost _𝑑𝐷_ proportional to the number of _distinct_ activated experts _𝐷_ , counted across all layers, plus small fixed launch and per-request overheads. 

- _Cache-miss overhead_ ( _𝑇_ miss) is the extra step time spent serving, from host memory, the _𝑋_ activated experts that are missing from the GPU cache, also counted across all layers. Across layers, it adds a fixed per-layer dispatch overhead plus a _miss penalty 𝜋_ per missed expert. 

Each stage contributes a fixed per-step overhead, and the first two contribute linear per-request costs. Grouping like terms across stages, summing all fixed overheads into _𝑡_ 0 and all per-request costs into _𝑐𝑘_ , gives

$$T_{\mathrm{step}} = \underbrace{t_0}_{\text{fixed}} + \underbrace{ck}_{\text{per request}} + \underbrace{d\,D(k)}_{\text{per expert}} + \underbrace{\pi\,X(k,C)}_{\text{misses}}. \tag{1}$$



Here _𝐶_ is the expert-cache capacity. Both _𝐷_ and _𝑋_ grow with the batch size _𝑘_ , and _𝑋_ also grows as _𝐶_ shrinks (§4.2). The term _𝑡_ 0 + _𝑑𝐷_ is the _shared step cost_ : requests in the batch share both fixed launches and the weights of experts they activate in common, so per decoded token this cost falls as the batch grows, whereas the per-token miss cost _𝜋𝑋_ / _𝑘_ rises. §4.3 resolves this trade-off. 

**Miss penalty.** The machine constants _𝑡_ 0, _𝑐_ , _𝑑_ , and _𝜋_ can be calibrated once per hardware platform. The miss penalty _𝜋_ depends on how misses are served. Under _pure PCIe_ , every missed expert is fetched over PCIe at _𝑡_ P per expert, so _𝜋_ = _𝑡_ P. Under _combined CPU–PCIe execution_ , missed experts are split between CPU compute (at _𝑡_ C per expert) and PCIe transfer so that both finish together, and their service rates add:

$$\frac{1}{\pi} = \frac{1}{t_{\mathrm{P}}} + \frac{1}{t_{\mathrm{C}}}. \tag{2}$$



With the hardware constants calibrated, predicting _𝑇_ step from Eq. (1) reduces to determining the two remaining unknowns: the distinct expert count _𝐷_ and the cache-miss count _𝑋_ , which depend on token-to-expert routing and, for _𝑋_ , the GPU cache capacity _𝐶_ .



 

### 4.2 The Expert Cache Miss Model 

Our goal here is to predict the two unknowns left by §4.1, the distinct experts _𝐷_ and the misses _𝑋_ of a decode step, without knowing which experts future tokens will use. 

**Default expert cache policy.** We assume that the expert cache evicts in least-recently-used (LRU) order, the policy that the latest serving engines, such as FreeToken and llama.cpp, implement, and that the cache is in a steady state, having settled after the last batch change. Only _𝑋_ depends on this policy; another would need its own miss law in place of Eq. (4). 

Under LRU, a known sequence of expert accesses would determine _𝐷_ and _𝑋_ exactly, but each token’s experts are selected on the fly by learned gating networks, so future routing cannot be predicted. As previewed, the model does not need the sequence, only its statistics: how unevenly experts are used, and how much a request reuses its own experts. Given these, an LRU cache behaves like a sliding window over the most recent decode steps, and a step misses exactly the experts it activates outside that window. 

We formalize this in four steps. **(1)** MoE experts are not equally popular [23, 30]: as in the independent reference model [2, 14], each of the model’s _𝑊_ experts (over all layers) has its own activation rate per token, with mean _𝜌_ , approximately the fraction of experts that a token activates. **(2)** We approximate these rates with a Gamma distribution of shape _𝛼 >_ 0 [13, 18]; a smaller _𝛼_ means more skew. **(3)** Consecutive tokens of one request reuse experts more than tokens of different requests. Following the working-set model [12], _𝑇_ consecutive steps of one request act like _𝑇_<sup>_𝛽_</sup> independent tokens ( _𝛽_ ∈(0 _,_ 1)); a smaller _𝛽_ means stronger reuse. **(4)** Following Che’s approximation [9], the LRU cache holds the experts used in the most recent steps, and a step misses any activated expert beyond them. 

Steps (1)–(3) give the _working set_ $U(k,T) = W\left[1 - (1 + \rho k T^{\beta}/\alpha)^{-\alpha}\right]$, the expected number of distinct experts that $k$ requests activate in $T$ consecutive decode steps (Appendix A.1). Under light load, nearly every activation hits a new expert and $U$ grows as $\rho W k T^{\beta}$; under heavy load, it saturates at $W$. Only $\alpha$ and $\beta$ depend on the workload and are fitted online (§5); more skew or stronger reuse increases overlap across tokens and shrinks $U$. 

**Model 1** (Expert misses) **.** Under steps (1)–(4), an LRU cache of _𝐶_ slots holds the experts activated during the most recent _𝑇𝐶_ steps, where the _cache window 𝑇𝐶_ satisfies

$$U(k,T_C) = C. \tag{3}$$



A decode step activates _𝐷_ ( _𝑘_ ) = _𝑈_ ( _𝑘,_ 1) distinct experts in expectation and misses those outside the window, giving expected misses

$$X(k,C) = U(k,T_C + 1) - C. \tag{4}$$



Here _𝑈_ ( _𝑘,𝑇𝐶_ + 1) counts the distinct experts touched over the last _𝑇𝐶_ steps and the current step; subtracting the _𝐶_ cached experts leaves those the current step must serve from host memory. A larger batch _𝑘_ or a smaller cache _𝐶_ shortens the window _𝑇𝐶_ and thus raises misses. Across eight recorded-route workloads spanning Qwen3.8-Flash-Next and Qwen3-Next (chat and coding-agent traces), fitting the two parameters on half of each workload’s requests yields a cross-validated error of 5.6–11.7% (mean 7.5%) in predicted misses against per-step LRU replay. With _𝐷_ and _𝑋_ in hand, Eq. (1) gives the step time for any batch size and cache capacity, which §4.3 now optimizes. 

### 4.3 The Concurrency Peak 

Our goal is to find the batch size that maximizes decode throughput and to show that it is unique. Since each decode step yields one token per running request, this is the batch size _𝑘_ that minimizes the expected decode time per token. Let _𝑀_ be the GPU memory shared by request state and the expert cache, and _𝑥_ ¯ the mean memory held per running request, which grows with context length; the expert cache is then left with _𝐶_ = _𝑀_ − _𝑘𝑥_ ¯ slots.





**Figure 5. Time per decoded token vs. batch size.** (a) The model of Theorem 1: the total is the sum of the shared step time per token, which falls as the batch grows, and the cache-miss time per token, which rises; its minimum is the concurrency peak. (b)–(c) Measured on a real machine (RTX 5090, UD-IQ2_XS), the time per token follows the model. 

 

**Model 2** (Per-token decode time) **.** Substituting _𝐷_ ( _𝑘_ ) and _𝑋_ ( _𝑘,𝐶_ ) from Model 1 into Eq. (1) with _𝐶_ = _𝑀_ − _𝑘𝑥_ ¯ gives the expected decode time per token _𝑔_ ( _𝑘_ ; ¯ _𝑥_ ) = _𝑇_ step( _𝑘, 𝑀_ − _𝑘𝑥_ ¯)/ _𝑘_ :

$$g(k;\bar{x}) = \underbrace{\frac{t_0 + d\,D(k)}{k}}_{\text{shared step cost per request (decreasing)}} + c + \underbrace{\frac{\pi\,X(k,M-k\bar{x})}{k}}_{\text{cache-miss cost (increasing)}}. \tag{5}$$



The batch size we seek minimizes _𝑔_ ( _𝑘_ ; ¯ _𝑥_ ) (Figure 5a). 

**Intuition:** These opposing trends yield a single minimum whenever the fixed step overhead _𝑡_ 0 is large enough. The condition is needed because the two parts of the shared step cost fall differently. The expert part, _𝑑𝐷_ ( _𝑘_ )/ _𝑘_ , falls slowly at small batches, where requests rarely share an expert, and can fall more slowly than the cache-miss cost rises; if it dominated, _𝑔_ could rise at small batches and fall again once requests share more, giving more than one trough. The fixed part, _𝑡_ 0/ _𝑘_ , falls steeply at small batches, so a large enough _𝑡_ 0 keeps _𝑔_ decreasing there until misses outweigh the savings for good. We state this requirement as _𝑡_ 0 ≥ _𝑑𝐷_ min, where the threshold _𝐷_ min is a number of expert reads that depends only on the model size and the two workload parameters. 

For the analysis, we treat _𝑘_ as continuous and use the continuum form of Model 1 (Appendix B); the best integer batch size is adjacent to the continuous minimum. 

**Theorem 1** (Existence and uniqueness of the concurrency peak) **.** _Under Model 2 with the continuum form of Model 1, if 𝑡_ 0 ≥ _𝑑𝐷_ min _, the per-token decode time 𝑔_ ( _𝑘_ ; ¯ _𝑥_ ) _is strictly unimodal in 𝑘 on_ (0 _, 𝑀_ / _𝑥_ ¯) _with a unique minimum 𝑘_<sup>_★_</sup> ( ¯ _𝑥_ ) _, the_ concurrency peak _, at which decode throughput is highest. Moreover, 𝑘_<sup>_★_</sup> ( ¯ _𝑥_ ) _strictly decreases as 𝑥_ ¯ _grows._ 

On our recorded workloads on the RTX A6000, the measured _𝑡_ 0 is at least 10 times _𝑑𝐷_ min (at most 1.1 ms vs. _𝑡_ 0 = 11.3 ms). The closed form of _𝐷_ min and the full proof of Theorem 1 are in Appendix B. 

Because _𝑘_<sup>_★_</sup> ( ¯ _𝑥_ ) strictly decreases as _𝑥_ ¯ grows, the peak shifts during serving: it rises when a request with less memory than the batch mean enters and falls as running contexts lengthen (Figure 5b–c). 

### 4.4 Following the Concurrency Peak 

Theorem 1 gives the best batch size for a single decode step. Our goal here is to show that this is all a scheduler needs: holding every step at its peak, with no planning ahead, is near-optimal for the whole workload. Consider a long job of _𝑁_ bounded-length requests. Let _𝑇_ peak be the total decode time of any schedule that keeps every step at its peak, and _𝑇_ opt that of the best offline schedule, which knows all request lengths in advance (but not expert routing) and may admit, pause, and resume requests in any order. Let _𝑔_<sup>_★_</sup> ( ¯ _𝑥_ ) = min _𝑘 𝑔_ ( _𝑘_ ; ¯ _𝑥_ ) be the per-token cost at the peak.



 

**Theorem 2** (Near-optimality of peak following) **.** _For any 𝛿 >_ 0 _and 𝑁 sufficiently large,_

$$\frac{T_{\mathrm{peak}}}{T_{\mathrm{opt}}} \le 1 + \varepsilon_{\mathrm{mix}} + \delta, \qquad \varepsilon_{\mathrm{mix}} = \frac{\overline{g}(\langle x\rangle)}{\underline{g}(\langle x\rangle)} - 1, \tag{6}$$



_where_ $\langle x \rangle$ _is the token-weighted mean request memory across the job’s_ $N_{\mathrm{tok}}$ _decoded tokens, and_ $\underline{g}$ _and_ $\overline{g}$ _are the lower convex and upper concave envelopes of_ $g^\star$ _on the job’s request-memory range_ $[x_{\min}, x_{\max}]$._ 

The intuition is a conservation law: each decoded token holds its request’s memory whichever step decodes it, so the total request memory over all decoded tokens is the same for every schedule, and a schedule can only choose which requests decode together. If _𝑔_<sup>_★_</sup> were linear, every peak-following schedule would therefore take the same time, and none could finish faster. An offline schedule can gain only from the curvature of _𝑔_<sup>_★_</sup> , which the _mixing gap 𝜀_ mix measures; it is at most _𝑔_<sup>_★_</sup> ( _𝑥_ max)/ _𝑔_<sup>_★_</sup> ( _𝑥_ min) − 1. Across our workloads and hardware setups, _𝜀_ mix ranges from 0.06% to 0.90%, and online peak following averages only 1.4% more total decoding time than the offline routing-unknown LP schedule (§8.3). 

Following the peak is thus near-optimal regardless of admission order, even for a first-come, first-served scheduler with no knowledge of future arrivals or output lengths. BigRabbit’s concurrency learner (§5) therefore needs only to learn the two workload parameters and track _𝑘_<sup>_★_</sup> ( ¯ _𝑥_ ). 

## 5 Online Concurrency Control Algorithm 

Theorem 2 shows that keeping each decode step at its current peak _𝑘_<sup>_★_</sup> ( ¯ _𝑥_ ) suffices for near-optimal whole-job throughput, without knowing future arrivals or output lengths. In practice, however, _𝑘_<sup>_★_</sup> ( ¯ _𝑥_ ) shifts continuously as running contexts grow or finish. Our performance model (§4) reduces tracking this moving peak to learning just two parameters. Hardware constants ( _𝑡_ 0 _,𝑐,𝑑, 𝜋_ ) are calibrated once per platform, and the running requests’ mean memory _𝑥_ ¯ (hence cache capacity _𝐶_ = _𝑀_ − _𝑘𝑥_ ¯) is observed at every step. Only the two workload parameters ( _𝛼, 𝛽_ ) of Model 1 must be learned online, and they are insensitive to context length. Once the concurrency learner fits ( _𝛼, 𝛽_ ) from execution feedback, it recomputes the target batch size directly from Eq. (5) each round as _𝑥_ ¯ shifts, without re-learning or re-searching from scratch. 

**Round-based observations.** After each decode step, the worker reports the batch size _𝑘_ , cache capacity _𝐶_ , and miss count _𝑋_ . The learner updates the target concurrency _𝑘_<sup>ˆ</sup> only after each _round_ of _𝑆_ steady decode steps ( _𝑆_ = 128 by default), excluding initial cache warm-up and decode steps right after a batch change when the cache is not yet steady. Updating once per round instead of every step averages out per-step routing noise, avoids frequent pauses and resumes, and keeps parameter fitting off the decode path. At round end, the learner averages the round’s cache capacity _𝐶_<sup>¯</sup> and misses _𝑋_<sup>¯</sup> into a round summary ( _𝑘, 𝐶,_<sup>¯</sup> _𝑋_<sup>¯</sup> ) and merges it into one step-weighted summary per measured batch size. 

**Initialize and follow.** The learner runs in two phases (Algorithm 1, where shaded lines compute the target analytically). 

In _Phase 1 (Initialization)_ , the learner serves the first _𝑚_ ≥ 2 steady rounds at well-separated feasible batch sizes that leave room for the expert cache. For example, they can be chosen via simple geometric or arithmetic spacing (Appendix D.1). 

In _Phase 2 (Follow)_ , after each steady round the learner updates the summary for _𝑘_ and refits ( ˆ _𝛼, 𝛽_<sup>ˆ</sup> ) by minimizing the step-weighted squared log-error between Model 1 and observed mean misses. Using the current mean request memory _𝑥_ ¯, it evaluates _𝑔_ ˆ via Eq. (5) and selects the optimal feasible batch size _𝑘_<sup>ˆ</sup> , lowering concurrency as contexts grow (Theorem 1). Two safeguards keep the fit accurate. _Bounded stepping_ restricts _𝑘_<sup>ˆ</sup> to at most one batch size outside the measured range [ _𝑘_ min _,𝑘_ max] to prevent uncalibrated extrapolation. _𝜀-probing_ runs an adjacent batch size _𝑘_<sup>ˆ</sup> ± 1 with probability _𝜀_ , keeping observations on both sides of the peak instead of piling every round onto a single batch size.



#### Algorithm 1: Online concurrency learner. 

**Parameters:** constants ( _𝑡_ 0 _,𝑐,𝑑, 𝜋_ ); pool _𝑀_ ; round length _𝑆_ ; init rounds _𝑚_ ; probe rate _𝜀_ . **Input:** after each steady round, batch size _𝑘_ , mean cache capacity _𝐶_<sup>¯</sup> , mean misses _𝑋_<sup>¯</sup> , and running mean request memory _𝑥_ ¯. **Output:** target batch size _𝑘_<sup>ˆ</sup> for the next round. 

```text
1: procedure Initialize                                  ▷ targets of first m rounds
2:   Choose m well-separated feasible batches (k_1, ..., k_m)
3:   return (k_1, ..., k_m)                               ▷ details in App. D.1
4: procedure Follow(k, C̄, X̄, x̄)                          ▷ from the m-th round on
5:   Update summary for k with (C̄, X̄)
6:   Fit (α̂, β̂) to summaries                            ▷ Model 1, log-miss fit
7:   k̂ ← arg min_{k′} ĝ(k′; x̄) in [k_min − 1, k_max + 1]  ▷ Eq. (5)
8:   with probability ε: k̂ ← feasible neighbor in {k̂ − 1, k̂ + 1}
9:   return k̂
```



 

**Why the learner tracks the peak at low cost.** Three properties from §4 make this lightweight learner effective (Appendix D.1). First, it estimates only two workload parameters, which stay fixed while the workload distribution is stationary, and observations accumulate across rounds. Second, because the fitted cost _𝑔_ ˆ( _𝑘_ ; ¯ _𝑥_ ) is unimodal (Theorem 1), its minimum is the only batch size where the learner can settle, matching the true peak _𝑘_<sup>_★_</sup> ( ¯ _𝑥_ ) to the extent that the fit is accurate. Third, like any smooth curve near its minimum, _𝑔_ ( _𝑘_ ; ¯ _𝑥_ ) has a _flat trough_ : batch sizes next to _𝑘_<sup>_★_</sup> ( ¯ _𝑥_ ) incur almost the same per-token cost, keeping both ±1 probes and minor fitting errors cheap. Probing at _𝑘_<sup>_★_</sup> ± 1 with probability _𝜀_ adds only _𝜀_ times the mean excess cost of those two neighbors; on the RTX A6000, measured per-token times from _𝑘_<sup>_★_</sup> − 1 to _𝑘_<sup>_★_</sup> + 2 stay within 1.7% of the optimum, so _𝜀_ = 0.2 adds at most 0.34% overhead on average. 

## 6 Unified Memory Management and Request Scheduling 

The learner (§5) sets a target batch size _𝑘_<sup>ˆ</sup> , but that target yields throughput only if two things hold: the expert cache receives all the memory that requests do not use, as §4 assumes, and changing the batch is cheap. A unified GPU memory pool provides the first (§6.1), and a scheduler backed by a host state tier provides the second (§6.2). 

### 6.1 Unified GPU Memory Pool 

BigRabbit manages the expert cache and request state inside a single GPU memory pool, in which running requests occupy only the memory their current contexts need and the rest is lent to the expert cache. Built on CUDA virtual memory management (VMM) [36], BigRabbit applies the OS virtual-memory abstraction to GPU tensors: it keeps each tensor’s virtual address and layout fixed while dynamically reassigning the underlying physical memory between the expert cache and request state. 

**Structure.** BigRabbit organizes GPU memory management into three layers: engine index tables, per-tensor virtual address ranges, and shared physical blocks (Figure 6). 

At initialization, BigRabbit allocates the pool’s entire GPU memory budget as equal-sized physical blocks matching the device’s minimum VMM allocation granularity (e.g., 2 MiB on the RTX A6000; Figure 6c), so blocks can be redistributed during serving without driver-level allocations or frees. In parallel, each tensor reserves a separate contiguous virtual address range sized for its maximum capacity (Figure 6b). Because address reservation consumes no physical memory, components do not need to split the GPU memory budget in advance. 

Above the virtual address ranges, engine index tables locate the logical units accessed by GPU kernels (Figure 6a): an expert table maps each expert to its cache slot (holding one expert’s weights) or marks it absent, while each request’s KV page table lists the fixed-token pages holding its keys and values, as in PagedAttention [27]. Recurrent layers such as Gated DeltaNet [54] follow the same layout, pairing reserved state-tensor address ranges with a request-to-slot table for each request’s fixed-size state.







**Figure 6. Unified memory pool.** (a) Index tables locate slots and KV pages; (b) fixed virtual ranges map dynamically to (c) shared physical blocks. 

 

To coordinate sharing across tensors, the pool tracks which physical block backs each block-sized virtual region and counts how many logical units occupy it. Because a unit may span multiple blocks or share a block with other units, a block becomes free for reassignment once all units mapped to it are released. Transferring capacity from the expert cache to the KV cache then requires only unmapping a reclaimed block from an expert tensor and mapping it into a KV tensor, changing physical backing without copying data or altering either tensor’s address. 

**Lending and reclamation.** _Lending:_ The expert cache always retains a floor equal to one layer’s experts so that all experts activated by a layer can coexist during execution; all slots above this floor are borrowed and reclaimable. After each batch transition (admission, pause, resume, or completion), the pool lends any remaining free physical blocks to the expert cache, which manages residency with LRU replacement (§4) and populates newly lent slots on demand as experts are loaded. To avoid repeated expert eviction and remapping on the decoding path, BigRabbit keeps one free physical block per running request as headroom for near-term KV-cache growth. 

_Reclamation:_ When request state grows, the pool allocates first from available free blocks (including per-request headroom and recently released blocks not yet lent to the cache). Only when free blocks are exhausted does it reclaim borrowed expert slots, taking just enough to satisfy the allocation so warm cached experts are preserved. Reclaiming an expert slot requires no writeback, because host memory holds complete copies of all expert weights. 

**Compatibility and cost.** Fixed virtual address ranges let BigRabbit change physical memory placement while preserving the contiguous tensor layouts expected by GPU kernels. A common approach manages shared pages through a software page table, forcing kernels to chase page indices and requiring custom paged implementations [16, 27]. BigRabbit instead pushes physical remapping below the kernel interface, so existing expert kernels keep their native address calculations across all quantization formats without needing paged rewrites. 

Keeping tensor addresses fixed also preserves CUDA graph replay. The engine captures decoding graphs with fixed tensor pointers and layouts, then replays them across subsequent steps. Because resizing the expert cache or KV cache only maps or unmaps physical blocks within reserved address ranges outside graph replay, dynamic memory reallocation never requires updating or recapturing CUDA graphs. 

This virtual-memory indirection incurs minimal overhead: across an 8.69 s decoding window on the RTX A6000, host-side mapping management (including synchronization with prior GPU accesses) takes 125 ms (1.4%), and block-granularity rounding leaves only 0.04% of the pool unused.



 

### 6.2 Scheduler 

Before each decode step, BigRabbit’s scheduler enforces the target concurrency _𝑘_<sup>ˆ</sup> by pausing, resuming, or admitting requests and assembling the next batch for the worker. To keep batch changes cheap and protect the steady-state expert cache, it pairs a host-memory state tier with isolated prefill waves. 

**Pausing and the host state tier.** When the number of running requests exceeds _𝑘_<sup>ˆ</sup> , the scheduler pauses the most recently admitted requests (e.g., Request 4 in Figure 4). This simple rule suffices because Theorem 2 (§4.4) shows that following the per-step peak approximates the offline optimum regardless of admission order, removing any need for global request reordering. To avoid recomputing paused contexts, the worker offloads a paused request’s state to a host state tier and lends the released GPU blocks to the expert cache; a paused state is discarded and recomputed upon resumption only if host memory is exhausted. On the RTX A6000, a pause–resume pair costs a fixed 67–70 ms plus about 4.4–5.7 ms per thousand tokens of context, with most resume latency coming from reclaiming blocks from the expert cache instead of copying request state. Across full runs, pauses and resumes account for only 0.1–1.7% of total runtime. 

**Admission and resumption.** When running concurrency falls below _𝑘_<sup>ˆ</sup> , the scheduler prioritizes requests that have already begun decoding, then admits waiting requests in arrival order. Before resuming or admitting a candidate, it verifies that the combined request state fits in GPU memory without encroaching on the expert cache’s one-layer floor. For any request whose state already resides in the host state tier, the worker restores it to GPU memory and begins decoding immediately; otherwise, it enters the prefill path. 

**Prefill.** To minimize prefill’s disruption to decoding, BigRabbit isolates long prompts so they avoid stalling running requests and limit perturbation to the steady-state expert cache (§4, §5). Unlike decode steps, which touch only a small subset of experts per layer, long prompts activate nearly every expert regardless of cache capacity. They therefore face no trade-off between concurrency and cache size: streaming each layer’s full expert set once and amortizing the transfer over batched prompt tokens is faster, whereas mixing long prompts into decode steps would flush hot cached experts. BigRabbit confines long prompts to separate prefill _waves_ , loading each layer’s experts once to process the batched prompts alongside one piggybacked decode token per running request, so decoding avoids stalls and pure decode steps between waves see minimal cache perturbation. When GPU execution memory and the host state tier permit, a wave also prefills queued requests ahead of admission and buffers their state in host memory until the scheduler admits them. 

Short prompts, such as an agent turn with only a few uncached tokens after a prefix-cache hit, resemble decode steps in expert demand and are processed inline with decoding using on-demand expert loading. Specifically, prefilling _𝑛_ tokens with _𝑞_ experts selected per token in a layer of _𝐸_ experts makes _𝑛𝑞_ routing selections; under uniform random routing, _𝐸_ ln(2 _𝐸_ ) selections leave fewer than one expert unselected (0.5 in expectation), marking the point where full-layer wave loading wastes little. The scheduler therefore takes the on-demand path whenever _𝑛𝑞 < 𝐸_ ln(2 _𝐸_ ) to fetch only missed experts and avoid unnecessary full-layer transfers. 

## 7 Implementation 

BigRabbit builds on FreeToken [53] (which draws on mini-SGLang [34], SGLang, and vLLM). Our three components comprise roughly 12,900 lines of code (10,100 new or modified, 2,700 retained): 730 lines of Python in the concurrency learner, 2,900 in the scheduler, and 9,200 lines of Python, CUDA, and C++ in the worker. The learner and scheduler run in the engine’s process and thread without RPC. 

**Memory safety.** Because CUDA VMM mappings are not stream-ordered and unmapped accesses fault, safe dynamic remapping alongside CUDA graphs and asynchronous prefetching requires two pool invariants. _Map before use:_ before launching a decode step, the pool acquires and maps all required blocks all-or-nothing and routes padding rows in captured CUDA graphs to permanently mapped sentinel pages and slots. _Reclaim after use:_ released blocks remain mapped until expert-table entries are invalidated and CUDA events confirm that all prior GPU accesses and ordered prefetches have finished.



| GPU | | | CPU (cores) | PCIe (GB/s) | | Expert weights in GPU memory | | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | VRAM (GB) | BW (GB/s) | | Link | H2D | UD-IQ2_XS | UD-IQ3_XXS | UD-IQ4_XS |
| RTX 4090 | 24 | 1,008 | i9-14900KF (8P+16E) | Gen4, 31.5 | 18.4 | 34.2% | 29.8% | 24.6% |
| RTX 5090 | 32 | 1,792 | 2× EPYC 9135 (2×16) | Gen5, 63.0 | 57.1 | 56.1% | 47.9% | 39.1% |
| RTX A6000 | 48 | 768 | 2× EPYC 7313 (2×16) | Gen4, 31.5 | 26.7 | 95.5% | 81.0% | 66.7% |



**Table 1. Testbed.** Nominal GPU VRAM/bandwidth, PCIe link/measured H2D bandwidth, and initial GPU expert-weight share. 

 

**Overhead.** The concurrency learner takes 20–25 _𝜇_ s of CPU time per decode step and 4–15 ms to refit per round, totaling about 0.04% of decoding time. 

## 8 Evaluation 

We evaluate BigRabbit extensively and show that: 

- **Faster end to end** (§8.2). With 64 concurrent sessions, BigRabbit delivers up to 1.75× the decode throughput of the strongest baseline and up to 2.9× lower P95 completion time, and it finishes a multi-agent build 1.14–6.58× faster than the baselines. 

- **Near-optimal scheduling** (§8.3). Without knowing request lengths or expert routes, BigRabbit averages only 1.4% more total decode time than an offline schedule that knows all lengths in advance, as Theorem 2 predicts. 

- **Each mechanism contributes** (§8.4). The unified memory pool, online scheduling, and wave prefill add 1.47×, 1.33×, and 1.15×, for 2.25× higher decode throughput together. 

### 8.1 Experimental Setup 

**Models and hardware.** We use Qwen3.8-Flash-Next (125B parameters) at three GGUF quantizations on an RTX 4090, an RTX 5090, and an RTX A6000 (Table 1). These nine settings span the offloading regimes: with no requests running, GPU memory holds 24.6% (RTX 4090, UD-IQ4_XS) to 95.5% (RTX A6000, UD-IQ2_XS) of the expert weights. For generality, we also evaluate GLM-5.3-Flash (UD-IQ2_XXS) and Qwen3.6-35B-A3B (FP8). 

**Workloads.** (1) _Coding-agent trajectories_ from SWE-rebench [6], with growing context across sequential calls; (2) _AIME long reasoning_ , comprising AIME 2025 solutions averaging 16.3K output tokens with a 70.8K maximum; (3) _WorldBuild Bench_ [51], with eight parallel agents; and (4) _ShareGPT_ [42] for short chat. We keep requests queued under sustained load, which tests batching control rather than single-request speed. 

**Baselines.** We compare BigRabbit end-to-end against four local engines: **Strata** 0.2.11 [35], a highly optimized open-source local MoE engine with over 450 contributors and the best-performing baseline; **FreeToken** 0.2.2 [19, 53]; **llama.cpp** build b12590 [32]; and **Ollama** 0.40 [37]. All engines run the same checkpoints without speculative decoding; unless noted, BigRabbit uses combined CPU–PCIe execution (§4.1). 

To isolate scheduling effects (§8.3), we implement three existing policies inside BigRabbit. _One at a time_ serves requests serially, the default in Strata, llama.cpp, and Ollama. _Max-context reservation_ fixes concurrency and preallocates the maximum context per slot, as all four engines do. _Memory-greedy_ follows **vLLM** ’s continuous batching [27], admitting requests until the expert cache reaches its minimum floor. We also evaluate two offline LP schedules (Appendix D.2) computed with known request lengths and executed on real hardware: _Best (routing unknown)_ uses the fitted miss model, while _Best (routing known)_ also uses recorded expert routes. 





**Figure 7. End-to-end engine comparison:** Coding-agent (top) and AIME (bottom) decode throughput (↑) and completion time (↓). Bars overlay default (solid) and tuned (dashed) runs (hatched); labels show BigRabbit speedup over best baseline. 

### 8.2 End-to-End Comparison 

**Concurrent sessions on a shared machine.** We verify that the full BigRabbit engine serves many concurrent sessions on one machine faster than existing local engines without sacrificing request latency. We run 64 closed-loop sessions with a 131,072-token limit on the coding-agent and AIME workloads, measuring steady-state decode throughput alongside mean and P95 request completion time, which includes admission delay. For AIME, we sample a mid-run window to capture long-context decoding. We evaluate each baseline twice, with its default concurrency and a tuned value: the power of two that yields the highest decode throughput in 3 min trials, each with 1 min of warm-up and 2 min of measurement. 

BigRabbit achieves higher decode throughput than every baseline in all but one setting, and on coding agents it also lowers mean (Figure 7) and P95 completion time. Strata fixes concurrency and reserves a full context per slot, whereas BigRabbit sizes the batch to the memory footprint of active requests and lends the remaining capacity to the expert cache. On coding agents (Figure 7, top), BigRabbit improves decode throughput over Strata, the strongest baseline, by 1.39× on average and up to 1.75×, while reducing mean completion time by 1.16–1.83×. Its P95 completion time is 1.2–2.9× lower than that of FreeToken, the best baseline at P95, and 1.4–3.1× lower than Strata’s, so BigRabbit keeps its lead at the tail despite pausing requests. Speedups are largest on RTX A6000, the GPU with the most memory, where BigRabbit sustains more than 20 concurrent requests, compared with about 8 on RTX 4090 and 10–13 on RTX 5090. On AIME (bottom), long contexts lower optimal concurrency and reduce the speedup to 1.27× on average and up to 1.60× over the best baseline. The one loss is AIME on RTX 5090 at UD-IQ4_XS, where initial residency is 39.1% and batching headroom is limited: the gain from batching does not outweigh Strata’s faster base execution, and BigRabbit reaches 0.93× Strata’s decode throughput. 

Manually tuning baseline concurrency does not close this gap and is unreliable (Figure 7). Tuning improves Strata’s coding-agent throughput by 10%–18%, yet degrades llama.cpp in every setup because the concurrency chosen in short trials is no longer optimal over a full run. Tuning decode throughput alone can also hurt latency. On RTX 5090 at UD-IQ2_XS, running Ollama with four slots raises decode throughput from 60.1 to 212.1 tokens/s, but cuts prefill throughput from 1,078 to 568 tokens/s and increases mean coding-request completion time from 554 to 873 s. 

**Multi-agent task completion.** We replay a WorldBuild Bench 3D-scene build on RTX 5090 (UD-IQ2_XS): eight parallel agents issue 953 requests over 48 steps, with 24K-token median prompts and 60-token median outputs. Baselines are serial Strata, four-slot tuned Strata and FreeToken, and six-slot tuned llama.cpp and Ollama. 

BigRabbit finishes the build first, in 15.9 min (Figure 2), against 18.0 min for tuned Strata (1.14×), 22.8 min for serial Strata (1.44×), and 46–104 min for FreeToken, llama.cpp, and Ollama (2.88–6.58×). Strata loses its time outside decoding: its four-slot mode decodes each request faster (3.9 vs. 6.7 s) but spends 4.6 s in queueing and prefill (vs. 0.7 s), while its serial mode leaves up to seven agents idle.





**Figure 8. Batching policy comparison:** Requests decoding over time under each policy; time-axis markers indicate completion. 

 

### 8.3 Scheduling Quality 

We now isolate the scheduler from the rest of the engine, first on steady workloads and then on a shifting one. 

**Steady workloads: online versus offline optimal.** We empirically test Theorem 2, which shows that following the peak at every step keeps total decode time close to that of an offline schedule that knows every request length. Holding all else fixed, we vary BigRabbit’s batching policy across three GPUs; RTX 4090 and RTX A6000 use UD-IQ3_XXS quantization, and RTX 5090 uses UD-IQ2_XS. Each GPU runs two workloads: 128 simultaneous ShareGPT requests and 512 coding-agent requests in 64 trajectories of eight sequential calls. In these six settings, BigRabbit closely tracks the offline schedules without knowing request lengths or expert routes; Figure 8 plots requests decoding over time under each policy. BigRabbit averages 1.4% higher total decode time than Best (routing unknown) and keeps decode throughput within 14.8% of Best (routing known). The remaining gap arises from initialization and from newly admitted prefills briefly perturbing the expert cache beyond the steady-state model. 

While staying close to the offline schedules, BigRabbit outperforms all three existing policies in every setting because each underuses the GPU or thrashes the expert cache. One at a time decodes one request per step, underusing the GPU; BigRabbit outperforms it by 1.88–6.35× in decode throughput. Max-context reservation strands KV memory in preallocated slots, starving the expert cache and capping concurrency at 2–5; BigRabbit outperforms it by 1.56–3.00×. Memory-greedy errs the other way. On RTX 4090 and RTX 5090, it admits 30–64 requests versus BigRabbit’s 5–17, thrashing the expert cache; BigRabbit achieves 1.47–1.86× higher throughput. On RTX A6000, where initial residency is 81.0% and thrashing is limited, BigRabbit remains 3%–8% faster. 

**Online adaptation.** To show BigRabbit follows the peak as request memory shifts, we alternate short ShareGPT ( _<_ 2.2K tokens) with long AIME and coding-agent requests (∼50K tokens) on RTX A6000 (UD-IQ3_XXS). We compare against a fixed batch size of 40 (initially optimal) and _traditional load control_ , which combines TCP slow start [24] and database adaptive load control [22]: every _𝑆_ = 128-step round, it doubles the batch size until throughput drops, reverts to the best, and steps by one, reversing on drops. It still relies on our analysis: Theorem 1 guarantees a unique optimum and Theorem 2 ensures peak tracking suffices. 

Because BigRabbit predicts the peak from request memory, it finishes first (Figure 9a), taking 39 min compared with 46 min for load control (1.16×) and 52 min for fixed-40 (1.32×). It drops below 20 requests during long phases and climbs above 33 within 2 min when short requests return. Fixed-40 cannot adapt: in long phases its batch is too large, so request state shrinks the expert cache, causing 2.7× more misses and lower decode throughput than BigRabbit. Load control must re-search after each shift: early doubling admits the arriving long requests together, so it stalls above 40 requests for 8.4 min and decode throughput drops. 

**Unified memory pool.** The pool keeps GPU memory utilized as request state and the expert cache rebalance (Figure 9b). In this run, at most 0.10 GiB of the 38.5 GiB budget goes unallocated. As load alternates between about 35 short and 19 long requests, request state spans 8.9–11.8 GiB while the cache adjusts to fill the remaining budget, reaching 37.7 GiB during drain; host memory buffers up to 4.3 GiB of paused state. Statically reserving the 11.8 GiB maximum would cap the cache at 26.7 GiB, 1.2 GiB below the pool’s mean and 11 GiB below drain.





**Figure 9. Component analysis on mixed workload:** (a) BigRabbit vs. fixed-40 and load control; (b) GPU experts/state (top), paused host state (bottom). 



**Figure 10. Ablation study:** (a) Decode throughput and (b) mean completion speedup over the static split. 

 

### 8.4 Ablation Study 

Each mechanism contributes to the gains (Figure 10). On coding agents (RTX 5090, UD-IQ2_XS), we start from a static partition reserving the model’s native 262K-token context per slot at concurrency four and add one mechanism at a time. The unified memory pool reclaims unused KV space and raises decode throughput by 1.47× at the same concurrency. Online scheduling tracks the peak (§8.3) and adds a further 1.33×; wave prefill piggybacks decode onto prefill batches for another 1.15×. Together, they yield 2.25× higher decode throughput. 

### 8.5 Generality Across Models 

We evaluate Qwen3.6-35B-A3B on RTX 5090 and GLM-5.3-Flash on RTX A6000. The batch sweeps of Qwen3.6-35B-A3B in Figure 3(c) and GLM-5.3-Flash (PCIe-only) in Figure 3(d) match the performance model’s two predictions. Each shows a single throughput peak that shifts to smaller batch sizes as context grows from 1K to 30K: from 16 to 4 on Qwen3.6-35B-A3B and from 4 to 2 on GLM-5.3-Flash. GLM-5.3-Flash’s peak shifts less because top- _𝑘_ sparse attention bounds compute and multi-head latent attention (MLA) compresses KV state, limiting request memory growth to 2.1× versus 5.2× on Qwen3.6-35B-A3B. Its time-per-token trough is also flat (§5), leaving the best batch size only 11% faster than One at a time. We then evaluate both models online on a mixed coding-agent and AIME workload.





**Figure 11. Batching policy comparison on other models.** 

 

Online gains depend on how far the peak shifts (Figure 11). On Qwen3.6-35B-A3B, where the peak shifts from 16 to 4, BigRabbit reaches 582 tokens/s in decode throughput. This is 1.10–1.17× that of fixed-16 and load control, and 2.65–6.79× that of the three existing policies: One at a time, Memory-greedy, and Max-context reservation. On GLM-5.3-Flash, combined CPU–PCIe execution places the flat trough near 8 with minimal shift. Consistent with our flat-trough analysis, both unimodality-based controllers match fixed-8 within 4%, reaching 41.0 tokens/s for BigRabbit and 42.6 tokens/s for load control compared with 42.5 tokens/s for fixed-8. Without manual tuning, BigRabbit still outperforms One at a time, Memory-greedy, and Max-context reservation by 1.22–1.83× in decode throughput. 

## 9 Discussion 

**Modeling objective and routing approximation.** First, our formulation targets only aggregate decode throughput via _𝑔_ ( _𝑘_ ; ¯ _𝑥_ ) rather than latency objectives such as TPOT SLOs. Yet Theorem 2 holds for any admission order, so a fairness or deadline policy can choose which requests to pause at little throughput cost, and the same model can bound TPOT by minimizing _𝑔_ under a step-time limit. Second, predicting future token-to-expert routes online is difficult, so we approximate inter-request expert overlap statistically through _𝑈_ ( _𝑘,𝑇_ ). The batch choice is robust to this error because _𝑔_ is flat near its minimum (§5). Since this approximation omits per-request routing, the scheduler cannot group batches by shared experts, leaving the gap between _Best (routing unknown)_ and _Best (routing known)_ in §8.3; closing it requires lightweight online estimates of expert affinity. 

**Serving and deployment scope.** Three practical boundaries remain as future work. First, BigRabbit targets autoregressive decoding; speculative decoding [29] verifies multiple draft tokens per step, altering the step’s expert working set and requiring an extended model of drafting, verification, and acceptance rates. Second, active requests keep their KV caches on GPU; combining sparse attention [45] with KV offloading [28] would require accounting for KV misses alongside expert misses in the shared pool. Third, our learner aggregates historical summaries without decay and targets a single GPU; handling abrupt workload-distribution shifts calls for exponential decay, while multi-GPU deployments need cross-GPU coordination. 

## 10 Related Work 

**MoE offloading and shared GPU memory.** Prior MoE offloading systems optimize placement or memory partitioning rather than online concurrency. Offline cost models search batch sizes and tensor placement for batch 



jobs [8, 15, 43, 50, 57], while online engines partition GPU memory for a fixed concurrency or split misses between CPU and PCIe [53, 59]. To share GPU memory dynamically, prior engines use page-table-aware kernels [16] or CUDA virtual memory under fixed addresses, as pioneered for KV caches [40] and extended to experts under allocation or batch pressure [26, 31]. BigRabbit reuses such remapping as an enabling mechanism; its contribution is a performance model that determines how many requests to run. 

**Concurrency control and scheduling theory.** Prior LLM concurrency controllers regulate active sessions around KV-cache pressure using AIMD or predicted context budgets [11, 33]. Similarly, theoretical scheduling models derive latency bounds, admission thresholds, or batching policies under a KV-cache budget [4, 17, 25, 39], but assume GPU-resident weights and omit weight-transfer costs. Under expert offloading, adding requests shrinks the expert cache and creates an interior throughput peak; BigRabbit incorporates this expert-miss cost into step time and proves that tracking the per-step peak stays within 1 + _𝜀_ mix + _𝛿_ of an offline schedule. 

## 11 Conclusion 

Under expert offloading, continuous batching until GPU memory fills no longer maximizes throughput because request state displaces cached experts. We prove that per-token decode time has a unique, shifting concurrency peak, and that following it approximates an offline clairvoyant schedule. Guided by this model, BigRabbit fits two workload parameters online and adjusts batches at low overhead via a CUDA-VMM unified memory pool, host-backed pausing, and wave prefill. BigRabbit averages within 1.4% of an offline LP schedule and reaches up to 1.75× Strata’s decode throughput. 

## References 

- [1] Abelsoft Co., Ltd. Building an overnight automated processing platform with OpenClaw and a local LLM. Case study. https://www.abelsoft.co.jp/case-studies/openclaw-local-llm-night-batch. In Japanese. Publication date not stated. Accessed December 1, 2026. 

- [2] Alfred V. Aho, Peter J. Denning, and Jeffrey D. Ullman. Principles of optimal page replacement. _Journal of the ACM_ , 18(1):80–93, 1971. 

- [3] Anthropic. Claude Code: Run agents in parallel. https://code.claude.com/docs/en/agents. Documentation. Accessed December 8, 2026. 

- [4] Ruicheng Ao, Gan Luo, David Simchi-Levi, and Xinshang Wang. Optimizing LLM inference: Fluid-guided online scheduling with memory constraints. _arXiv preprint arXiv:2504.11320_ , 2025. 

- [5] Remzi H. Arpaci-Dusseau and Andrea C. Arpaci-Dusseau. _Operating Systems: Three Easy Pieces_ . Arpaci-Dusseau Books, November 2023. Version 1.10. https://pages.cs.wisc.edu/~remzi/OSTEP/. 

- [6] Ibragim Badertdinov, Alexander Golubev, Maksim Nekrashevich, Anton Shevtsov, Simon Karasik, Andrei Andriushchenko, Maria Trofimova, Daria Litvintseva, and Boris Yangel. SWE-rebench: An automated pipeline for task collection and decontaminated evaluation of software engineering agents. In _Advances in Neural Information Processing Systems_ , volume 38. Curran Associates, Inc., 2025. doi: 10.52202/085713-0788. URL https://proceedings.neurips.cc/paper_files/paper/2025/hash/21bec6ace947b1b58967b945c8ac0f10-Abstract-Datasets_and_Benchmarks_Track.html. 

- [7] Akshay Bhide. We built our own ChatGPT style inference on a single desktop GPU. Whileone Techsoft. https://www.whileone.in/post/we-built-our-own-chatgpt-style-inference-on-a-single-desktop-gpu, October 2026. Published October 21, 2026. Accessed December 1, 2026. 

- [8] Shiyi Cao, Shu Liu, Tyler Griggs, Peter Schafhalter, Xiaoxuan Liu, Ying Sheng, Joseph E. Gonzalez, Matei Zaharia, and Ion Stoica. MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1_ , pages 715–730. ACM, 2025. doi: 10.1145/3669940.3707267. URL https://doi.org/10.1145/3669940.3707267.




- [9] Hao Che, Ye Tung, and Zhijun Wang. Hierarchical Web caching systems: Modeling, design and experimental results. _IEEE Journal on Selected Areas in Communications_ , 20(7):1305–1314, 2002. doi: 10.1109/JSAC.2002.801752. 

- [10] Hongtao Chen, Weiyu Xie, Boxin Zhang, Jingqi Tang, Jiahao Wang, Jianwei Dong, Shaoyuan Chen, Ziwei Yuan, Chen Lin, Chengyu Qiu, Yuening Zhu, Qingliang Ou, Jiaqi Liao, Xianglin Chen, Zhiyuan Ai, Yongwei Wu, and Mingxing Zhang. KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models. In _Proceedings of the ACM SIGOPS 31st Symposium on Operating Systems Principles_ , pages 1014–1029. ACM, 2025. doi: 10.1145/3731569.3764843. URL https://doi.org/10.1145/3731569.3764843. 

- [11] Qiaoling Chen, Zhisheng Ye, Tian Tang, Peng Sun, Boyu Tian, Guoteng Wang, Shenggui Li, Yonggang Wen, Zhenhua Han, and Tianwei Zhang. CONCUR: High-throughput agentic batch inference of LLM via congestion-based concurrency control. In _Proceedings of the 43rd International Conference on Machine Learning_ , volume 306 of _Proceedings of Machine Learning Research_ , pages 17881–17891. PMLR, 2026. URL https://proceedings.mlr.press/v306/chen26fs.html. 

- [12] Peter J. Denning and Stuart C. Schwartz. Properties of the working-set model. _Communications of the ACM_ , 15 (3):191–198, 1972. doi: 10.1145/361268.361281. 

- [13] Bradley Efron and Ronald Thisted. Estimating the number of unseen species: How many words did Shakespeare know? _Biometrika_ , 63(3):435–447, 1976. doi: 10.1093/biomet/63.3.435. 

- [14] Ronald Fagin. Asymptotic miss ratios over independent references. _Journal of Computer and System Sciences_ , 14(2):222–250, 1977. 

- [15] Zhiyuan Fang, Yuegui Huang, Zicong Hong, Yufeng Lyu, Wuhui Chen, Yue Yu, Fan Yu, and Zibin Zheng. Klotski: Efficient Mixture-of-Expert Inference via Expert-Aware Multi-Batch Pipeline. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2_ , pages 574–588. ACM, 2025. doi: 10.1145/3676641.3716261. URL https://doi.org/10.1145/3676641.3716261. 

- [16] Zhiyuan Fang, Dingyang Li, Jianfeng Zhong, Bin Wang, Weixi Zhu, Cunshu Ni, Zicong Hong, Wuhui Chen, and Zibin Zheng. Rimuru: Unified memory management for modern LLM serving via elastic expert offloading. _arXiv preprint arXiv:2610.40305_ , 2026. 

- [17] Yiding Feng, Zonghan Yang, and Yuhao Zhang. Competitive non-clairvoyant KV-cache scheduling for LLM inference. _arXiv preprint arXiv:2601.22996_ , 2026. Accepted at WINE 2026. 

- [18] Ronald A. Fisher, A. Steven Corbet, and Carrington B. Williams. The relation between the number of species and the number of individuals in a random sample of an animal population. _Journal of Animal Ecology_ , 12(1): 42–58, 1943. doi: 10.2307/1411. 

- [19] FlashML. FreeToken. GitHub repository, https://github.com/FlashML-org/FreeToken/tree/v0.2.2, 2026. Version 0.2.2. Accessed December 3, 2026. 

- [20] Christine Fricker, Philippe Robert, and James Roberts. A versatile and accurate approximation for LRU cache performance. In _Proceedings of the 24th International Teletraffic Congress (ITC 24)_ , pages 1–8, 2012. 

- [21] Jiayi Geng and Graham Neubig. Effective Strategies for Asynchronous Software Engineering Agents. In _Third Conference on Language Modeling_ , 2026. URL https://openreview.net/forum?id=hzLHgYQkNU. 

- [22] Hans-Ulrich Heiß and Roger Wagner. Adaptive Load Control in Transaction Processing Systems. In _Proceedings of the 17th International Conference on Very Large Data Bases (VLDB ’91)_ , pages 47–54. Morgan Kaufmann, 1991. 



- [23] Haiyang Huang, Newsha Ardalani, Anna Sun, Liu Ke, Hsien-Hsin S. Lee, Shruti Bhosale, Carole-Jean Wu, and Benjamin Lee. Toward efficient inference for mixture of experts. In _Advances in Neural Information Processing Systems_ , volume 37, 2024. 

- [24] Van Jacobson. Congestion Avoidance and Control. In _Symposium Proceedings on Communications Architectures and Protocols (SIGCOMM ’88)_ , pages 314–329. ACM, 1988. doi: 10.1145/52324.52356. 

- [25] Patrick Jaillet, Jiashuo Jiang, Konstantina Mellou, Marco Molinaro, Chara Podimata, and Zijie Zhou. Online scheduling for LLM inference with KV cache constraints. _arXiv preprint arXiv:2502.07115_ , 2025. 

- [26] Jinpyo Kim, Mingi Kwon, Younghoon Min, Jongryool Kim, and Jishen Zhao. Dynamic HBM repartitioning for multi-turn MoE serving. _arXiv preprint arXiv:2609.13537_ , 2026. 

- [27] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_ , pages 611–626, 2023. 

- [28] Wonbeom Lee, Jungi Lee, Junghwan Seo, and Jaewoong Sim. InfiniGen: Efficient Generative Inference of Large Language Models with Dynamic KV Cache Management. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_ , pages 155–172. USENIX Association, 2024. URL https://www.usenix.org/conference/osdi24/presentation/lee. 

- [29] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast Inference from Transformers via Speculative Decoding. In _Proceedings of the 40th International Conference on Machine Learning_ , volume 202 of _Proceedings of Machine Learning Research_ , pages 19274–19286. PMLR, 2023. URL https://proceedings.mlr.press/v202/leviathan23a.html. 

- [30] Jiamin Li, Yimin Jiang, Yibo Zhu, Cong Wang, and Hong Xu. Accelerating distributed MoE training and inference with Lina. In _2023 USENIX Annual Technical Conference (USENIX ATC 23)_ , pages 945–959. USENIX Association, 2023. 

- [31] Qingxiu Liu, Yongchao He, Runhan Jiang, Zion Wang, Bohan Zhao, Mi Zhang, and Patrick P. C. Lee. FluxMoE: Decoupling expert residency for high-performance MoE serving. _arXiv preprint arXiv:2604.02715_ , 2026. 

- [32] llama.cpp Contributors. llama.cpp: LLM inference in C/C++. GitHub repository, https://github.com/ggml-org/llama.cpp/tree/b12590, 2026. Release b12590. Accessed December 3, 2026. 

- [33] Chengzhi Lu, Boxi Zhou, Yanying Lin, and Dmitrii Ustiugov. When cache pressure becomes a trap: Metastability in agent serving. _arXiv preprint arXiv:2611.02543_ , 2026. 

- [34] Mini-SGLang Contributors. Mini-SGLang. GitHub repository, https://github.com/sgl-project/mini-sglang. Accessed December 1, 2026. 

- [35] Niko1221 and Strata Contributors. Strata. GitHub repository, https://github.com/Niko1221/Strata/tree/v0.2.11, 2026. Version 0.2.11. Accessed December 3, 2026. 

- [36] NVIDIA. CUDA Programming Guide: Virtual memory management. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/virtual-memory-management.html. Accessed November 19, 2026. 

- [37] Ollama. Ollama. GitHub repository, https://github.com/ollama/ollama/tree/v0.40.16, 2026. Version 0.40.16. Official FAQ: https://docs.ollama.com/faq. Accessed December 3, 2026. 

- [38] OpenAI. Codex: Subagents. https://developers.openai.com/codex/subagents. Documentation. Accessed December 8, 2026. 

- [39] Bowen Pang, Kai Li, and Feifan Wang. Optimizing LLM inference throughput via memory-aware and SLA-constrained dynamic batching. _arXiv preprint arXiv:2503.05248_ , 2025. 



- [40] Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ramachandran Ramjee, and Ashish Panwar. vAttention: Dynamic memory management for serving LLMs without PagedAttention. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS ’25)_ , pages 1133–1150. ACM, 2025. 

- [41] Qwen. Qwen3.8-Flash-Next. Model card, https://huggingface.co/Qwen/Qwen3.8-Flash-Next. Accessed November 30, 2026. 

- [42] ShareGPT Contributors. ShareGPT. GitHub repository, https://github.com/domeccleston/sharegpt. Accessed December 1, 2026. 

- [43] Ying Sheng, Lianmin Zheng, Binhang Yuan, Zhuohan Li, Max Ryabinin, Beidi Chen, Percy Liang, Christopher Ré, Ion Stoica, and Ce Zhang. FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU. In _Proceedings of the 40th International Conference on Machine Learning_ , volume 202 of _Proceedings of Machine Learning Research_ , pages 31094–31116. PMLR, 2023. URL https://proceedings.mlr.press/v202/sheng23a.html. 

- [44] Biao Sun, Ziming Huang, Hanyu Zhao, Wencong Xiao, Xinyi Zhang, Yong Li, and Wei Lin. Llumnix: Dynamic scheduling for large language model serving. In _18th USENIX symposium on operating systems design and implementation (OSDI 24)_ , pages 173–191, 2024. 

- [45] Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, and Song Han. QUEST: Query-Aware Sparsity for Efficient Long-Context LLM Inference. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pages 47901–47911. PMLR, 2024. URL https://proceedings.mlr.press/v235/tang24l.html. 

- [46] Radu Ulea. A local AI agent on ClickUp: The 5 tasks Hermes does for us, and the 3 we keep human. AR Digital. https://www.ardigital.eu/en/local-ai-agent-clickup-hermes/, September 2026. Published September 11, 2026. Accessed December 1, 2026. 

- [47] Meixuan Wang, Yinyu Ye, and Zijie Zhou. LLM serving optimization with variable prefill and decode lengths. _arXiv preprint arXiv:2508.06133_ , 2025. 

- [48] Wenxin Wang, Yule Hou, Yu Ji, Peng Qu, and Youhui Zhang. Achieving Cloud-Grade SLOs for local Mixture-of-Experts inference through CPU–GPU hybrid design. In _20th USENIX Symposium on Operating Systems Design and Implementation (OSDI 26)_ , pages 1089–1106, 2026. 

- [49] Yifei Wang, Tsun-yu Yang, Yechen Xu, Hancheng Ye, Qinsi Wang, Baijun Zhou, Tingjun Chen, Hai Li, Danyang Zhuo, and Yiran Chen. Tideway: Phase-aware tiered memory management for MoE inference on consumer devices. _arXiv preprint arXiv:2611.14848_ , 2026. 

- [50] Zhibin Wang, Zhonghui Zhang, Yuhang Zhou, Zibo Wang, Mo Zhou, Peng Jiang, Weilin Cai, Chengying Huan, Rong Gu, Sheng Zhong, and Chen Tian. Accelerating Mixture-of-Experts Inference by Hiding Offloading Latency with Speculative Decoding. _arXiv preprint arXiv:2508.21706_ , 2025. 

- [51] WorldBuild Bench Contributors. WorldBuild Bench. GitHub repository, https://github.com/sebnado/worldbuild-bench. Accessed December 1, 2026. 

- [52] Tairan Xu, Leyang Xue, Zhan Lu, Adrian Jackson, and Luo Mai. MoE-Gen: High-Throughput MoE Inference on a Single GPU with Module-Based Batching. _arXiv preprint arXiv:2503.09716_ , 2025. 

- [53] Shuo Yang, Xiaoze Fan, Melissa Pan, Haocheng Xi, Zhe Wang, Shanlin Sun, Kurt Keutzer, Song Han, Matei Zaharia, Chenfeng Xu, and Ion Stoica. FreeToken: Efficient edge-native MoE serving with bandwidth-adaptive execution. _arXiv preprint arXiv:2608.16157_ , 2026. 

- [54] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated Delta Networks: Improving Mamba2 with Delta Rule. In _International Conference on Learning Representations_ , volume 2025, pages 29687–29707, 2025. URL https://proceedings.iclr.cc/paper_files/paper/2025/file/4904fad153f6434a7bcf04465d4be2cc-Paper-Conference.pdf.





- [55] Yuchen Yang, Yaru Zhao, Pu Yang, Shaowei Wang, and Zhi-Hua Zhou. ZipMoE: Efficient On-Device MoE Serving via Lossless Compression and Cache-Affinity Scheduling. In _Proceedings of the 43rd International Conference on Machine Learning_ , volume 306 of _Proceedings of Machine Learning Research_ , pages 147261–147284. PMLR, 2026. URL https://proceedings.mlr.press/v306/yang26ds.html. 

- [56] Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. Orca: A distributed serving system for Transformer-Based generative models. In _16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22)_ , pages 521–538, Carlsbad, CA, July 2022. USENIX Association. ISBN 978-1-939133-28-1. URL https://www.usenix.org/conference/osdi22/presentation/yu. 

- [57] Yichao Yuan, Lin Ma, and Nishil Talati. MoE-Lens: Towards the Hardware Limit of High-Throughput MoE LLM Serving Under Resource Constraints. In _Proceedings of the 35th International Symposium on High-Performance Parallel and Distributed Computing_ , pages 415–429. ACM, 2026. doi: 10.1145/3806645.3807594. URL https://doi.org/10.1145/3806645.3807594. 

- [58] Dingyan Zhang, Yang Liu, Haotian Wang, Xingda Wei, Yizhou Shan, Rong Chen, and Haibo Chen. BlitzScale: Fast and live large model autoscaling with O(1) host caching. _ACM Transactions on Computer Systems_ , May 2026. ISSN 1557-7333. doi: 10.1145/3807606. URL http://dx.doi.org/10.1145/3807606. 

- [59] Jiamu Zhang, Liang Wu, Mayank Darbari, and Liangjie Hong. WiSP: A Working-Set View of Mixture-of-Experts Serving on Extremely Low-Resource Hardware. _arXiv preprint arXiv:2606.21868_ , 2026. 

- [60] Rui Zhang, Boxuan Yang, Rongji Wang, Xuemei Peng, and Zeyi Wen. Efficient MoE Inference on Single Consumer-grade GPU with Dynamic Expert Caching. In _2026 IEEE International Parallel and Distributed Processing Symposium (IPDPS)_ , pages 1219–1232. IEEE, 2026. doi: 10.1109/IPDPS65963.2026.00101. 

- [61] Zhexiang Zhang, Ye Wang, Yumiao Zhao, Jiayu Xiao, Qianjing Yang, Xiangyu Wang, Jingzhe Jiang, Qizhen Weng, Ruichuan Chen, Shaohuai Shi, Yin Chen, and Minchen Yu. Janus: Disaggregating Attention and Experts for Scalable MoE Inference. _arXiv preprint arXiv:2512.13525_ , 2025. 

- [62] William X. Zheng, Zhongjie Chen, Shuo Yang, Ziming Mao, Xiaoze Fan, Yi Pan, Kunjun Li, Hanfei Yu, Chenfeng Xu, Yang Zhou, Rishabh Iyer, and Ion Stoica. Multi-GPU MoE inference with adaptive expert offloading. _arXiv preprint arXiv:2611.10219_ , 2026. 

- [63] Ruidong Zhu, Ziheng Jiang, Chao Jin, Peng Wu, Cesar A. Stuardo, Dongyang Wang, Xinlei Zhang, Huaping Zhou, Haoran Wei, Yang Cheng, Jianzhe Xiao, Xinyi Zhang, Lingjun Liu, Haibin Lin, Li-Wen Chang, Jianxi Ye, Xiao Yu, Xuanzhe Liu, Xin Jin, and Xin Liu. MegaScale-Infer: Efficient Mixture-of-Experts Model Serving with Disaggregated Expert Parallelism. In _Proceedings of the ACM SIGCOMM 2025 Conference (SIGCOMM ’25)_ , pages 592–608. ACM, 2025. 



## A Miss Model Derivation and Hybrid Penalty 

For brevity throughout the appendix, we write _𝜏_ ( _𝑘,𝐶_ ) for the decode step time _𝑇_ step ( _𝑘,𝐶_ ) in Eq. (1). Let _𝐽_ be the number of MoE layers, _𝐸_ the experts per layer, and _𝑞_ the experts activated per token per layer, so _𝑊_ = _𝐽𝐸_ is the total number of experts and _𝑟_ = _𝐽𝑞_ is the number of experts a token activates in one step. 

### A.1 Working-Set and LRU Miss Law 

We formalize the four steps of §4.2 that yield Model 1: 

1. _Expert popularity._ Each expert $𝑖 ∈ {1, …, 𝑊}$ has an activation rate $λ_𝑖$ per token. Under the independent reference model, $𝑛$ independent tokens leave expert $𝑖$ untouched with probability $𝑒^{-𝑛λ_𝑖}$ (approximating $(1-𝑝_𝑖)^𝑛$ for small $𝑝_𝑖 ≈ 𝑞/𝐸$). By linearity of expectation (which holds even though the $𝑞$ experts selected by one token within a layer are mutually distinct), $𝑛$ tokens touch $W\left(1 - \mathbb{E}[e^{-n\lambda}]\right)$ distinct experts in expectation, where $λ$ is drawn uniformly from ${λ_𝑖}$. 

2. _Skewed popularity ($α$)._ Modeling $λ$ with a Gamma distribution of shape $α > 0$ and scale $θ > 0$ gives the Laplace transform $\mathbb{E}[e^{-nλ}] = (1+θ n)^{-α}$ [13, 18], hence

$$\Phi(n) = W\left[1 - (1 + \theta n)^{-\alpha}\right].$$



Matching a single token’s expected activation count $Φ(1) = 𝑟 = 𝐽𝑞$ yields (1+θ)<sup>-α</sup> = 1 - 𝑟/𝑊 = 1 - 𝑞/𝐸, fixing θ = (1 - 𝑞/𝐸)<sup>-1/α</sup> - 1 > 0. Writing the mean popularity as $ρ = αθ$ (with $ρ ≈ 𝑞/𝐸$ for small $𝑞/𝐸$) recovers the parameterization Φ(𝑛) = 𝑊[1 - (1 + ρ 𝑛/α)<sup>-α</sup>] used in §4.2. As $α → ∞$, (1+θ 𝑛)<sup>-α</sup> → (1 - 𝑞/𝐸)<sup>𝑛</sup>, recovering uniform routing. 

3. _Within-request reuse ($β$)._ Following the working-set model [12], $k$ requests decoding for $T$ consecutive steps act as $n = kT^{β}$ effective independent tokens with $β ∈ (0, 1]$, yielding the working-set curve

$$U(k,T) = \Phi(kT^{\beta}) = W\left[1 - (1 + \theta\,kT^{\beta})^{-\alpha}\right]. \tag{7}$$



with $D(k) = U(k,1) = \Phi(k)$. Clearly $U(k,0) = 0$, $U \to W$ as $T \to \infty$, and $\partial_T U = W\alpha\theta\beta\,kT^{\beta-1}(1 + \theta\,kT^{\beta})^{-\alpha-1} > 0$ is non-increasing in $T$ for $0 < \beta \le 1$, so $U$ is increasing and concave in $T$. 

4. _LRU window identity._ Under Che’s approximation [9, 20] in steady state, an LRU cache of $C$ slots holds the experts touched in the most recent $T_C$ steps, where $U(k,T_C) = C$. A decode step misses those experts it activates outside that window:

$$X(k,C) = \begin{cases} U_1 - C(2U_1 - U_2)/U_1, & 0 \le C < U_1, \\ U(k,T_C+1) - C, & U_1 \le C < W, \\ 0, & C \ge W, \end{cases} \tag{8}$$



where $U_1 = U(k,1) = D(k)$ and $U_2 = U(k,2)$. The linear segment for $C < U_1$ extends the miss law continuously when the cache holds less than one step’s working set. 

**Lemma 1** (Monotonicity and convexity of $X$). _For any $α > 0$, $0 < β ≤ 1$, and $k > 0$, the map $C \mapsto X(k,C)$ in Eq. (8) is continuous, non-increasing, and convex on $[0, ∞)$. Consequently, for any $π(k) ≥ 0$, $τ(k,C)$ is non-increasing and convex in $C$, and $g(k;\bar{x})$ is non-decreasing and convex in $\bar{x}$._ 

_Proof._ Write u(T) = U(k,T) = Φ(kT<sup>β</sup>), which is increasing and concave on $[0, ∞)$ with $u(0) = 0$. 

_Middle segment ($U_1 \le C < W$)._ Here $X = u(T_C+1) - u(T_C)$ with $T_C = u^{-1}(C) \ge 1$ increasing in $C$. Because $u$ is concave, $u(T+1) - u(T)$ is non-increasing in $T$, so $X$ is non-increasing in $C$, with derivative

$$\frac{dX}{dC} = \frac{u'(T_C+1) - u'(T_C)}{u'(T_C)} = \frac{u'(T_C+1)}{u'(T_C)} - 1.$$



 



Setting $y = θ k$, $\log u'(T) = \mathrm{const} + (β - 1)\log T - (α + 1)\log(1 + yT^{β})$. Differentiating twice gives (1 - β)/T<sup>2</sup> ≥ 0 for the first term, and

$$\frac{d^2}{dT^2}\log(1 + yT^{\beta}) = \frac{y\beta\,T^{\beta-2}\left[(\beta-1) - yT^{\beta}\right]}{(1 + yT^{\beta})^2} < 0,$$ 



which becomes positive after multiplying by $-(\alpha + 1)$. Hence $\log u'$ is convex, $u'(T+1)/u'(T)$ is non-decreasing in $T$, and $dX/dC$ is non-decreasing in $C$; thus $X$ is convex on $[U_1, W)$. 

_Low segment ($0 \le C < U_1$) and junction ($C = U_1$)._ The low segment has slope $-(2U_1 - U_2)/U_1 \le 0$ since $U_2 = \Phi(k2^{\beta}) \le \Phi(2k) \le 2\Phi(k) = 2U_1$. Both segments evaluate to $U_2 - U_1$ at $C = U_1$, giving continuity. The left slope is $(U_2 - U_1)/U_1 - 1$ and the right slope is $r_0 - 1$ with $r_0 = u'(2)/u'(1)$. By convexity of $\log u'$, $u'(T+1) \le r_0\,u'(T)$ for $T \in (0, 1]$; integrating over $(0, 1]$ gives $U_2 - U_1 \le r_0 U_1$, so the left slope does not exceed the right slope, preserving convexity across $C = U_1$. 

_Upper end and consequences._ As $C \to W^{-}$, $T_C \to \infty$, $X \to 0^{+}$, and $dX/dC \to 0^{-}$, joining $X = 0$ for $C \ge W$ smoothly. Since $\tau(k,C)$ is affine in $X(k,C)$ with slope $\pi(k) \ge 0$, $\tau(k, \cdot)$ is non-increasing and convex; $g(k;\bar{x}) = \tau(k, M - k\bar{x})/k$ composes it with a decreasing affine map. □ 

### A.2 Step-Time Model and Hybrid Miss Penalty 

Let $t_{\mathrm{f}}$ denote the fixed per-step GPU overhead without misses, and let $c_{\mathrm{P}}$ and $c_{\mathrm{C}}$ ($c_{\mathrm{C}} \le c_{\mathrm{P}}$) denote the per-layer fixed launch overheads when using the PCIe transfer lane and the CPU compute lane, respectively. 

**Lemma 2** (Step time under pure PCIe and hybrid execution). _Assume layers execute sequentially and each layer’s miss-handling time adds to its GPU time. Under pure PCIe execution (all misses fetched at $t_{\mathrm{P}}$ per expert) or combined CPU–PCIe execution (misses split across PCIe at $t_{\mathrm{P}}$ and CPU at $t_{\mathrm{C}}$ per expert), whenever every layer incurs sufficient misses to use its active lanes,_

$$\tau(k,C) = t_0 + ck + d\,D(k) + \pi\,X(k,C), \tag{9}$$

where:

- _Pure PCIe:_ $\pi = t_{\mathrm{P}}$ and $t_0 = t_{\mathrm{f}} + J\,c_{\mathrm{P}}$;
- _Combined CPU–PCIe:_ $\pi = \frac{t_{\mathrm{P}}t_{\mathrm{C}}}{t_{\mathrm{P}} + t_{\mathrm{C}}}$ (Eq. (2)) and $t_0 = t_{\mathrm{f}} + J\,\frac{c_{\mathrm{P}}t_{\mathrm{C}} + c_{\mathrm{C}}t_{\mathrm{P}}}{t_{\mathrm{P}} + t_{\mathrm{C}}}$.









_Proof._ Fix a layer with $m$ misses. Under pure PCIe, all $m$ misses are fetched at cost $c_{\mathrm{P}} + m t_{\mathrm{P}}$ for $m \ge 1$ (and 0 for $m = 0$), giving $\pi = t_{\mathrm{P}}$ and $t_0 = t_{\mathrm{f}} + J c_{\mathrm{P}}$ upon summing over the $J$ layers. 

Under combined CPU–PCIe execution with a real split $F \in [0, m]$ fetched over PCIe and $m - F$ computed on the CPU, running both lanes takes $h(F) = \max(c_{\mathrm{P}} + F t_{\mathrm{P}},\, c_{\mathrm{C}} + (m - F)t_{\mathrm{C}})$. This is minimized where the two lines cross at $F^\star = (c_{\mathrm{C}} - c_{\mathrm{P}} + m t_{\mathrm{C}})/(t_{\mathrm{P}} + t_{\mathrm{C}}) = t_{\mathrm{C}}(m - m_0)/(t_{\mathrm{P}} + t_{\mathrm{C}})$, where $m_0 = (c_{\mathrm{P}} - c_{\mathrm{C}})/t_{\mathrm{C}} \ge 0$, yielding

$$h(F^\star) = b + \pi m, \qquad b = \frac{c_{\mathrm{P}}t_{\mathrm{C}} + c_{\mathrm{C}}t_{\mathrm{P}}}{t_{\mathrm{P}} + t_{\mathrm{C}}}, \qquad \pi = \frac{t_{\mathrm{P}}t_{\mathrm{C}}}{t_{\mathrm{P}} + t_{\mathrm{C}}}.$$



Because $c_{\mathrm{C}} \le c_{\mathrm{P}}$, we have $F^\star \le m$ always and $F^\star \ge 0$ whenever $m \ge m_0$. Comparing against single-lane execution shows that $h(F^\star)$ is optimal whenever $m \ge \max(1, m_0)$; for $0 \le m < \max(1, m_0)$, CPU-only execution (or zero cost at $m = 0$) costs strictly less than $b + \pi m$. Summing over all $J$ layers and taking expectations with $\mathbb{E}[\sum_{\ell=1}^{J} m_\ell] = X(k,C)$ yields Eq. (9) (and an upper bound when some layers have fewer than $\max(1, m_0)$ misses). Rounding $F^\star$ to an integer split increases a layer’s miss time by at most $\min(u t_{\mathrm{C}}, (1-u)t_{\mathrm{P}}) \le \pi$ (where $u = F^\star - \lfloor F^\star \rfloor$), adding at most $J\pi$ across all layers. □ 



## B Proof of Theorem 1 

Throughout this section, let $α > 0$, $0 < β < 1$, $0 < M < W$, $\bar{x} > 0$, $t_0 > 0$, and $c, d ≥ 0$. Define $γ = \frac{1}{β} - 1 > 0$, $n_C = Φ^{-1}(C)$, $T_C(k) = (n_C/k)^{1/β}$, and $Q(k) = D(k) - kD'(k)$. Because $D(k) = Φ(k)$ satisfies $Φ'(n) = Wαθ(1 + θ n)^{-α-1} > 0$, $Φ'' < 0$, and $Φ''' > 0$ with $Φ(0) = 0$, we have $0 < Q(k) < D(k) < W$ and $Q'(k) = -kD''(k) > 0$ for all $k > 0$. 

**Continuum form and conditions.** Replacing the one-step difference $U(k,T_C+1) - U(k,T_C)$ in Model 1 by the derivative $\partial_T U(k,T)\big|_{T=T_C}$ gives the continuum miss law:

$$X_c(k,C) = \beta\,k^{1/\beta}\,\Psi(C), \qquad \Psi(C) = \Phi'(n_C)\,n_C^{-\gamma},$$ 



since $\partial_T U(k,T) = \beta k T^{\beta-1}\Phi'(kT^{\beta})$ and $kT_C^{\beta} = n_C$. Along the memory line $C = M - k\bar{x}$, the per-token cost under $X_c$ is

$$g_c(k;\bar{x}) = c + \frac{t_0 + d\,D(k)}{k} + \pi(k)\,\mu_c(k;\bar{x}),$$ 



where $\mu_c(k;\bar{x}) = X_c(k, M - k\bar{x})/k = \beta\,k^{\gamma}\,\Psi(M - k\bar{x})$. 

We prove Theorem 1 for any continuously differentiable miss penalty $\pi(k) > 0$ that is non-decreasing with $k\pi'(k)$ non-decreasing on $(0, M/\bar{x})$ (condition (Π), which includes all constant penalties of Lemma 2 as well as affine and convex non-decreasing penalties). The threshold in Theorem 1 is $D_{\min} = W S(\alpha,\beta)$, where $S(\alpha,\beta) = 0$ for $\beta \le \frac{1}{2}$ and, for $\beta > \frac{1}{2}$,

$$S(\alpha,\beta) = \beta\alpha(\alpha+1)\frac{y_\ast^2}{(1+y_\ast)^{\alpha+2}} - \left[1 - (1+y_\ast)^{-\alpha} - \frac{\alpha y_\ast}{(1+y_\ast)^{\alpha+1}}\right], \qquad y_\ast = \frac{2\beta-1}{1+\alpha\beta}. \tag{10}$$ 



**Lemma 3** (Shape of $Ψ$). _On $(0,W)$, $Ψ$ is positive, strictly decreasing, and strictly convex, with $\lim_{C → 0^{+}} Ψ(C) = ∞$. Moreover,_

$$-\Psi'(C) = n^{-\gamma}\left[\frac{(\alpha+1)\theta}{1+\theta n} + \frac{\gamma}{n}\right]_{n=n_C}, \qquad \lambda(C) := -\frac{\Psi'(C)}{\Psi(C)} = \frac{1}{\Phi'(n_C)}\left[\frac{(\alpha+1)\theta}{1+\theta n_C} + \frac{\gamma}{n_C}\right].$$ 



_Proof._ Since $dn_C/dC = 1/\Phi'(n_C)$ and $\Phi''(n)/\Phi'(n) = -(\alpha+1)\theta/(1+\theta n)$, applying the chain rule to $\Psi(C) = \Phi'(n_C)\,n_C^{-\gamma}$ gives

$$\Psi'(C) = n_C^{-\gamma}\left[\frac{\Phi''(n_C)}{\Phi'(n_C)} - \frac{\gamma}{n_C}\right] = -n_C^{-\gamma}\left[\frac{(\alpha+1)\theta}{1+\theta n_C} + \frac{\gamma}{n_C}\right].$$ 



Every factor in $-\Psi'(C)$ is positive and strictly decreasing in $n_C$, and $n_C = \Phi^{-1}(C)$ is strictly increasing in $C$; hence $-\Psi'(C)$ is positive and strictly decreasing in $C$, so $\Psi$ is strictly decreasing and strictly convex. As $C \to 0^{+}$, $n_C \to 0^{+}$, $\Phi'(n_C) \to W\alpha\theta > 0$, and $n_C^{-\gamma} \to \infty$, so $\Psi(C) \to \infty$. □ 

**Lemma 4** (Closed form of $D_{\min}$). _Let $N(k) = -k^2 D''(k)$. Then $\sup_{k>0}\left[\beta N(k) - Q(k)\right] = W S(\alpha,\beta) = D_{\min}$._ 

_Proof._ Setting $y = \theta k$, we have $[\beta N(k) - Q(k)]/W = f(y)$, where

$$f(y) = \beta\alpha(\alpha+1)y^2(1+y)^{-\alpha-2} - \left[1 - (1+y)^{-\alpha} - \alpha y(1+y)^{-\alpha-1}\right].$$ 



Differentiating gives

$$f'(y) = \alpha(\alpha+1)\,y(1+y)^{-\alpha-3}\left[(2\beta-1) - (1+\alpha\beta)y\right]$$



with $f(0) = 0$. If $\beta \le \frac{1}{2}$, then $f'(y) \le 0$ for all $y > 0$, so $\sup_{y>0} f(y) = 0$. If $\beta > \frac{1}{2}$, $f$ strictly increases on $(0,y_\ast)$ and strictly decreases on $(y_\ast, \infty)$, attaining its supremum $S(\alpha,\beta)$ at $y_\ast = (2\beta-1)/(1+\alpha\beta)$. □ 



**Lemma 5** (Scaled balance and single crossing). _Along $C = M - k\bar{x}$, define the marginal sharing saving $L(k) = t_0 + d Q(k)$ and the marginal miss penalty $R(k) = k^2 \frac{d}{dk}\left[\pi(k)\mu_c(k;\bar{x})\right]$. Under condition (Π) and $t_0 \ge d D_{\min}$:_ 

- _(i) $k^2 g_c'(k;\bar{x}) = R(k) - L(k)$;_

_(ii) $R(k)/k^{1/\beta}$ strictly increases from $\beta\gamma\pi(0^{+})\Psi(M)$ to $\infty$ as $k$ runs from $0$ to $M/\bar{x}$, with $R(k) \to 0$ as $k \to 0^{+}$; (iii) $L(k)/k^{1/\beta}$ is positive and non-increasing on $(0, \infty)$, with $t_0 \le L(k) \le t_0 + dW$._ 

_Consequently, $R(k)/L(k)$ strictly increases from $0$ to $\infty$ on $(0, M/\bar{x})$, crossing $1$ at a unique point $k_c(\bar{x})$ with $g_c' < 0$ on $(0, k_c)$ and $g_c' > 0$ on $(k_c, M/\bar{x})$._ 

_Proof._ (i) Writing $A(k) = [t_0 + d D(k)]/k$, we have $A'(k) = -[t_0 + d(D(k) - kD'(k))]/k^2 = -L(k)/k^2$, while $c$ has derivative 0; thus $k^2 g_c' = R - L$. 

(ii) Differentiating $\pi\mu_c = \beta\pi k^{\gamma}\Psi(M - k\bar{x})$ along $C = M - k\bar{x}$ and multiplying by $k^{2-1/\beta} = k^{1-\gamma}$ gives

$$\frac{R(k)}{k^{1/\beta}} = \beta\left\{k\pi'(k)\,\Psi(C) + \pi(k)\left[\gamma\Psi(C) + \bar{x}k(-\Psi'(C))\right]\right\}. \tag{11}$$



By (Π), $\pi > 0$ and $k\pi' \ge 0$ are non-decreasing. As $k$ grows, $C = M - k\bar{x}$ shrinks, so $\Psi(C)$ and $-\Psi'(C)$ strictly increase by Lemma 3. Thus every term in Eq. (11) is non-decreasing and $\pi\gamma\Psi$ strictly increases. As $k \to 0^{+}$, $\pi$ has a finite limit $\pi(0^{+})$ and $k\pi'(k) \to 0$ (otherwise $\int_0^{\epsilon} \pi'$ would diverge), while $C \to M \in (0,W)$, so $R(k)/k^{1/\beta} \to \beta\gamma\pi(0^{+})\Psi(M)$ and $R(k) \to 0$. As $k \to (M/\bar{x})^{-}$, $C \to 0^{+}$ and $\Psi(C) \to \infty$, so both $R/k^{1/\beta}$ and $R$ diverge to $\infty$. 

(iii) Since $0 < Q < W$, $t_0 \le L \le t_0 + dW$. Using $kL' = dkQ' = d(-k^2 D'') = dN$,

$$\frac{d}{dk}\left(\frac{L(k)}{k^{1/\beta}}\right) = \frac{\beta k L'(k) - L(k)}{\beta\,k^{1/\beta+1}} = \frac{d\left[\beta N(k) - Q(k)\right] - t_0}{\beta\,k^{1/\beta+1}}.$$



By Lemma 4, the numerator is non-positive for all $k > 0$ if and only if $t_0 \ge d W S(\alpha,\beta) = d D_{\min}$. 

Combining (ii) and (iii), $R/L = (R/k^{1/\beta})/(L/k^{1/\beta})$ is continuous, strictly increasing, tends to $0$ as $k \to 0^{+}$ (since $R \to 0$ and $L \ge t_0 > 0$), and tends to $\infty$ as $k \to (M/\bar{x})^{-}$ (since $R \to \infty$ and $L \le t_0 + dW$). It therefore crosses $1$ at a unique $k_c(\bar{x})$, and (i) gives the signs of $g_c'$ on either side. □ 

_Proof of Theorem 1._ Unimodality and existence of the unique minimizer $k^\star(\bar{x}) = k_c(\bar{x})$ follow directly from Lemma 5. Setting $R = L$ for constant $\pi$ yields the balance condition

$$t_0 + d\left[D(k) - kD'(k)\right] = \pi X_c(k, M - k\bar{x})\left[\frac{1}{\beta} - 1 + k\bar{x}\,\lambda(M - k\bar{x})\right].$$



To show that $k_c(\bar{x})$ strictly decreases in $\bar{x}$, take $\bar{x}_2 > \bar{x}_1 > 0$ and let $k_2 = k_c(\bar{x}_2) \in (0, M/\bar{x}_2) \subset (0, M/\bar{x}_1)$. Increasing $\bar{x}$ at fixed $k = k_2$ decreases $C = M - k\bar{x}$, strictly raising $\Psi(C)$ and $-\Psi'(C)$ (Lemma 3) and hence strictly raising $R(k_2;\bar{x})$ via Eq. (11), while $L(k_2)$ does not depend on $\bar{x}$. Therefore $R(k_2;\bar{x}_1) < R(k_2;\bar{x}_2) = L(k_2)$, so $g_c'(k_2;\bar{x}_1) < 0$. By Lemma 5, $k_2 < k_c(\bar{x}_1)$. Over integer batch sizes $1 \le k \le K_{\mathrm{cap}}$, strict unimodality implies that $g_c$ is minimized at $1$ if $k_c \le 1$, at $K_{\mathrm{cap}}$ if $k_c \ge K_{\mathrm{cap}}$, and in $\{\lfloor k_c \rfloor, \lceil k_c \rceil\}$ otherwise. □ 

## C Proof of Theorem 2 

Consider a job of $N$ requests with prompt and output lengths $(P_i, Y_i)_{i=1}^{N}$, where $1 \le Y_i \le Y_{\max}$. While decoding its $j$-th token ($0 \le j < Y_i$), request $i$ occupies $x_{ij} = s + \kappa(P_i + j)$ memory slots, where $s$ is its fixed per-request state and $\kappa$ is the KV-cache size per token. Let $N_{\mathrm{tok}} = \sum_{i=1}^{N} Y_i$, $\langle x \rangle = \frac{1}{N_{\mathrm{tok}}}\sum_{i,j} x_{ij}$, and $\mathrm{X} = [x_{\min}, x_{\max}]$ be the range of $x_{ij}$. 

Let $\mathrm{S}$ be the set of all feasible schedules (with arbitrary admission, batching, preemption, and lookahead): in step $t$, a schedule $\Gamma \in \mathrm{S}$ decodes one token from each request in a set $B_t$ of size $k_t = |B_t| \in [1, K_{\mathrm{cap}}]$, whose requests hold total memory $\sigma_t = \sum_{(i,j) \in B_t} x_{ij}$ and mean memory $\bar{x}_t = \sigma_t/k_t$, while allocating cache capacity $C_t \in [C_{\min}, M - \sigma_t]$. Every token is decoded once in request order, and the job’s model decode time is $T(\Gamma) = \sum_t \tau(k_t, C_t)$.



 

The proof relies only on three properties: $\tau(k,C)$ is non-increasing in $C$ (Lemma 1), every step takes at least $t_0 > 0$, and the largest request fits alone ($x_{\max} \le M - C_{\min}$). For $x \in \mathrm{X}$, define the feasible integer batch sizes $\mathrm{K}(x) = \{k \in \mathbb{N} : 1 \le k \le K_{\mathrm{cap}},\, M - kx \ge C_{\min}\}$ and the peak per-token cost $g^\star(x) = \min_{k \in \mathrm{K}(x)} g(k;x)$, with smallest minimizer $k^\star(x)$. Because $t_0/K_{\mathrm{cap}} \le g^\star(x) \le g(1;x_{\max})$ on $\mathrm{X}$, the largest convex function $\underline{g}$ below $g^\star$ and the smallest concave function $\overline{g}$ above $g^\star$ exist on $\mathrm{X}$, with $\underline{g} \ge t_0/K_{\mathrm{cap}} > 0$. Define the offline optimum $T_{\mathrm{opt}} = \inf_{\Gamma \in \mathrm{S}} T(\Gamma)$, the _time at the peak_ $P(\Gamma) = \sum_t k_t g^\star(\bar{x}_t)$, and the _off-peak loss_ $\Delta(\Gamma) = T(\Gamma) - P(\Gamma)$. 

A schedule _follows the peak_ (taking total time $T_{\mathrm{peak}}$) if it lends all free GPU memory to the expert cache ($C_t = M - \sigma_t$) and runs at a minimizer $k_t \in \arg\min_{k \in \mathrm{K}(\bar{x}_t)} g(k;\bar{x}_t)$ whenever at least $k^\star(\bar{x}_t)$ unfinished requests remain, and otherwise runs all remaining unfinished requests together. 

**Lemma 6** (Request-memory conservation). _For every schedule $\Gamma \in \mathrm{S}$, $\sum_t k_t = N_{\mathrm{tok}}$ and $\sum_t k_t \bar{x}_t = N_{\mathrm{tok}}\langle x \rangle$._ 

_Proof._ Each token $(i, j)$ is decoded in exactly one step, so $\sum_t k_t = N_{\mathrm{tok}}$. Its memory footprint $x_{ij}$ depends only on $(i, j)$ and not on the schedule, so $\sum_t k_t \bar{x}_t = \sum_t \sigma_t = \sum_{i,j} x_{ij} = N_{\mathrm{tok}}\langle x\rangle$. □ 

**Proposition 1** (Whole-job envelope bound). _For every schedule $\Gamma \in \mathrm{S}$:_

_(a) $\Delta(\Gamma) \ge 0$. If $C_t = M - \sigma_t$ in every step, then $\Delta(\Gamma) = \sum_t k_t\left[g(k_t;\bar{x}_t) - g^\star(\bar{x}_t)\right]$;_

_(b) $N_{\mathrm{tok}}\,\underline{g}(\langle x\rangle) \le P(\Gamma) \le N_{\mathrm{tok}}\,\overline{g}(\langle x\rangle)$;_ 





_(c) $T_{\mathrm{opt}} \ge N_{\mathrm{tok}}\,\underline{g}(\langle x\rangle)$ and $T(\Gamma) \le (1 + \varepsilon_{\mathrm{mix}})T_{\mathrm{opt}} + \Delta(\Gamma)$, where $\varepsilon_{\mathrm{mix}} = \overline{g}(\langle x\rangle)/\underline{g}(\langle x\rangle) - 1 \le g^\star(x_{\max})/g^\star(x_{\min}) - 1$._ 

_Proof. (a)_ In step $t$, $\bar{x}_t \in \mathrm{X}$ and $k_t \in \mathrm{K}(\bar{x}_t)$. Since $\tau(k_t, \cdot)$ is non-increasing,

$$\tau(k_t,C_t) \ge \tau(k_t, M - \sigma_t) = k_t\,g(k_t;\bar{x}_t) \ge k_t\,g^\star(\bar{x}_t).$$



Summing over $t$ gives $T(\Gamma) \ge P(\Gamma)$, i.e., $\Delta(\Gamma) \ge 0$, with equality in the first step whenever $C_t = M - \sigma_t$. _(b)_ Set $w_t = k_t/N_{\mathrm{tok}}$. By Lemma 6, $\sum_t w_t = 1$ and $\sum_t w_t \bar{x}_t = \langle x\rangle$. Because $\underline{g} \le g^\star \le \overline{g}$ with $\underline{g}$ convex and $\overline{g}$ concave on $\mathrm{X}$, Jensen’s inequality gives

$$\underline{g}(\langle x\rangle) \le \sum_t w_t g(\bar{x}_t) \le \sum_t w_t g^\star(\bar{x}_t) \le \sum_t w_t \overline{g}(\bar{x}_t) \le \overline{g}(\langle x\rangle).$$ 



Multiplying by _𝑁_ tok yields (b). 

_(c)_ From (a) and (b), $T(\Gamma) \ge P(\Gamma) \ge N_{\mathrm{tok}}\,\underline{g}(\langle x\rangle)$ for every $\Gamma \in \mathrm{S}$, so $T_{\mathrm{opt}} \ge N_{\mathrm{tok}}\,\underline{g}(\langle x\rangle)$. Hence

$$T(\Gamma) = P(\Gamma) + \Delta(\Gamma) \le N_{\mathrm{tok}}\,\overline{g}(\langle x\rangle) + \Delta(\Gamma) = (1 + \varepsilon_{\mathrm{mix}})\,N_{\mathrm{tok}}\,\underline{g}(\langle x\rangle) + \Delta(\Gamma) \le (1 + \varepsilon_{\mathrm{mix}})\,T_{\mathrm{opt}} + \Delta(\Gamma).$$ 



Finally, $g^\star(x)$ is non-decreasing in $x$ (each $g(k; \cdot)$ is non-decreasing by Lemma 1 and $\mathrm{K}(x)$ shrinks as $x$ grows), so the constants $g^\star(x_{\min}) \le \underline{g}(\langle x\rangle)$ and $g^\star(x_{\max}) \ge \overline{g}(\langle x\rangle)$ bound $\varepsilon_{\mathrm{mix}} \le g^\star(x_{\max})/g^\star(x_{\min}) - 1$. □ 

_Proof of Theorem 2._ For a peak-following schedule, Proposition 1(a) implies that only steps with fewer unfinished requests than $k^\star(\bar{x}_t)$ contribute to $\Delta$. Each such tail step runs fewer than $K_{\mathrm{cap}}$ requests with cache at least $C_{\min}$, taking at most $\bar{\tau} = \max_{k<K_{\mathrm{cap}}} \tau(k,C_{\min})$, and decodes one token from every unfinished request, reducing the maximum remaining output length by 1. There are therefore at most $Y_{\max}$ such steps, giving $\Delta \le Y_{\max}\,\bar{\tau}$ independently of $N$. 



Since every step decodes at most $K_{\mathrm{cap}}$ tokens and takes at least $t_0$, and $N_{\mathrm{tok}} \ge N$, we have $T_{\mathrm{opt}} \ge N t_0 / K_{\mathrm{cap}}$. Applying Proposition 1(c) and dividing by $T_{\mathrm{opt}}$ gives

$$\frac{T_{\mathrm{peak}}}{T_{\mathrm{opt}}} \le 1 + \varepsilon_{\mathrm{mix}} + \frac{Y_{\max}\,\bar{\tau}\,K_{\mathrm{cap}}}{N\,t_0} \le 1 + \varepsilon_{\mathrm{mix}} + \delta$$



whenever $N \ge Y_{\max}\,\bar{\tau}\,K_{\mathrm{cap}}/(\delta t_0)$. When requests arrive over time, Proposition 1(c) still applies (with any underfilled steps counted in $\Delta(\Gamma)$), and the bound $1 + \varepsilon_{\mathrm{mix}} + \delta$ holds whenever requests stay queued until the final drain. □ 

Across the six scheduling-evaluation settings in §8.3 (UD-IQ3_XXS on RTX 4090 and RTX A6000; UD-IQ2_XS on RTX 5090), the model’s mixing gap _𝜀_ mix is small: 

| | RTX 4090 | RTX 5090 | RTX A6000 |
| --- | --- | --- | --- |
| ShareGPT | 0.302% | 0.056% | 0.272% |
| Coding agent | 0.075% | 0.899% | 0.251% |



## D Online Learner Details and Offline LP 

### D.1 Online Concurrency Learner 

In all runs of Algorithm 1, each steady round counts $S = 128$ decode steps (excluding initial cache warm-up and steps in which the running batch differs from the target), the probe rate is $\varepsilon = 0.2$, and Phase 1 runs $m = 2$ initialization rounds. Let $x(P_1)$ be the memory of the first queued request. The first initialization round sets $k_1 = \lfloor M/(2r + x(P_1))\rfloor$ (clamped to $[2, K_{\mathrm{cap}}]$ and to memory feasibility), leaving at least $2r$ cache slots per request; the second round runs $k_2 = \max(1, \lfloor k_1/2\rfloor)$. 

For each batch size $k$, the learner accumulates total counted steps, sum of cache capacities, and sum of misses across rounds into one step-weighted summary point $(k, \bar{C}, \bar{X})$. Parameters $(\hat{α}, \hat{β})$ are fitted within bounded ranges by minimizing the step-weighted squared log-error between predicted misses (Model 1) and observed mean misses over all measured batches (those with at least $S$ counted steps). In Phase 2, the target $\hat{k}$ minimizes $\hat{g}(·; \bar{x})$ over feasible batch sizes within $[k_{\min}-1, k_{\max}+1]$, where $[k_{\min}, k_{\max}]$ spans the measured batches; with probability $ε$, a probe round instead runs a feasible neighbor in $\{\hat{k}-1, \hat{k}+1\}$. Whenever the running batch is below target, the scheduler resumes paused requests before admitting queued requests, subject to the cache floor $C_{\min}$. 

**Proposition 2** (Convergence and probing overhead). _Under the conditions of Theorem 1, suppose the fitted miss model matches the true law, running requests have constant mean memory $\bar{x}$ with room for $k^\star(\bar{x}) + 1$ requests, and the queue is non-empty, where $k^\star$ is the best integer batch size. After the two initialization rounds and at most $|k^\star - k_1| + 1$ non-probe rounds, every non-probe round targets $k^\star$, and the steady-state expected per-token cost per round is_

$$g(k^\star) + \frac{\varepsilon}{2}\left[g(k^\star-1) + g(k^\star+1) - 2g(k^\star)\right].$$ 



_Proof._ With an exact fit, $\hat{g} = g$ is unimodal (Theorem 1), so on any contiguous integer interval its minimizer is the point nearest to $k^\star$. The two initialization rounds measure $\lfloor k_1/2\rfloor$ and $k_1$. While $k^\star$ lies outside the measured interval $[k_{\min}, k_{\max}]$, bounded stepping selects the endpoint one step closer to $k^\star$, extending the measured interval by 1 on each non-probe round (and probe rounds never shrink it). Since the initial distance from $[\lfloor k_1/2\rfloor, k_1]$ to $k^\star$ is at most $|k^\star - k_1|$, the target reaches $k^\star$ within at most $|k^\star - k_1| + 1$ non-probe rounds. Thereafter, each round runs $k^\star$ with probability $1 - \varepsilon$ and $k^\star \pm 1$ with probability $\varepsilon/2$ each, giving the stated expected cost. □ 

### D.2 Offline Whole-Job Scheduling LP 

The two offline baselines in §8.3 solve 0–1 integer linear programs (ILPs) using Gurobi over the full job with known prompt and output lengths $(P_i, Y_i)_{i=1}^{N}$. Even without expert-cache contention, scheduling variable-length LLM requests under a KV-cache budget is NP-hard [47]. 



For _Best (routing known)_, let $\mathrm{W}_{ij}$ be the set of $r$ experts activated by token $(i, j)$, and index steps $t = 1, \ldots, N_{\mathrm{tok}}$. Introduce binary variables $a_{ijt}$ (token $(i, j)$ decodes in step $t$), $u_{wt}$ (step $t$ uses expert $w$), $z_{wt}$ (expert $w$ is cached at the start of step $t$), $f_{wt}$ (step $t$ misses expert $w$), and $b_t$ (step $t$ is active). Minimizing total step time Eq. (9) over all steps gives:

$$\begin{aligned}
\min\quad & \sum_t \Bigl[ t_0\,b_t + c \sum_{i,j} a_{ijt} + d \sum_w u_{wt} + \pi \sum_w f_{wt} \Bigr] \\
\text{s.t.}\quad & \sum_t a_{ijt} = 1 && \text{(a)} \\
& \sum_t t\,a_{i,j+1,t} \ge \sum_t t\,a_{ijt} + 1 && \text{(b)} \\
& u_{wt} \ge a_{ijt} \quad (w \in \mathrm{W}_{ij}) && \text{(c)} \\
& f_{wt} \ge u_{wt} - z_{wt} && \text{(d)} \\
& z_{w,t+1} \le z_{wt} + u_{wt},\quad z_{w1} = 0 && \text{(e)} \\
& \sum_w z_{wt} + \sum_{i,j} x_{ij}\,a_{ijt} \le M && \text{(f)} \\
& \sum_{i,j} x_{ij}\,a_{ijt} \le M - C_{\min} && \text{(g)} \\
& \sum_{i,j} a_{ijt} \le K_{\mathrm{cap}}\,b_t && \text{(h)}
\end{aligned} \tag{12}$$ 



for all $(i, j)$, $w$, and $t$ (with $j + 1 < Y_i$ in (b)). Constraints (a)–(b) decode each token once in request order; (c)–(e) track active, missed, and cached experts; (f)–(h) enforce shared GPU memory, the cache floor $C_{\min}$, and the batch cap $K_{\mathrm{cap}}$. Whereas Eq. (12) also optimizes cache residency via $z_{wt}$, _Best (routing known)_ in §8.3 fixes cache replacement to the engine’s LRU policy on recorded routes and solves only for request admission, while _Best (routing unknown)_ prices misses with Model 1 under each workload’s fitted $(\alpha, \beta)$; both schedules are verified by replay and executed on real hardware.
