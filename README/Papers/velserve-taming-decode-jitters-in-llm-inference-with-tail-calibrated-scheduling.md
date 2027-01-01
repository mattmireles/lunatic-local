# VelServe: Taming Decode Jitters in LLM Inference with Tail-Calibrated Scheduling

> **Paper metadata**
>
> - **Authors:** Ishaan Datta, Alind Khare, Koushik Kumar Dey, Ratnesh Jamidar, Anand Kumar Singh
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-13
> - **Identifier:** arXiv:2611.18392v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.18392v1)
> - **Ingest source:** `README/Papers/pdfs/velserve-taming-decode-jitters-in-llm-inference-with-tail-calibrated-scheduling.pdf` ([PDF](https://arxiv.org/pdf/2611.18392))
> - **Source SHA-256:** `d923164cbbf4d5a8cc323e0f4a274407c87be3ac07275730a3fc5779aa24fbc7`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [Plan 001](../Plans/001-inference-throughput-and-latency-plan.md) — Calibrate prefill work against tail decode latency.
- [Decode-Latency Feedback Prefill: A Model-Free Controller and Its Generalization Limits](./decode-latency-feedback-prefill-a-model-free-controller-and-its-generalization.md) — Compare chunk admission against the worst gap of an active decoder.
- [Tokens in the Bank: Cumulative Deadlines and Slack Reserves for Chunked-Prefill LLM Serving](./tokens-in-the-bank-cumulative-deadlines-and-slack-reserves-for-chunked-prefill-llm.md) — Compare chunk admission against the worst gap of an active decoder.
- **Papers:** [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](./sarathi-efficient-llm-inference-by-piggybacking-decodes-with-chunked-prefills.md) — cited in references (arXiv:2308.16369)
- **Papers:** [Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving](./deadline-aware-adaptive-prefill-chunking-for-efficient-large-language-model-serving.md) — cited in references (arXiv:2609.07883)

---

# VelServe: Taming Decode Jitters in LLM Inference with Tail-Calibrated Scheduling

Ishaan Datta<sup>†</sup> Alind Khare<sup>‡</sup> Koushik Kumar Dey<sup>†</sup> Ratnesh Jamidar<sup>†</sup> Anand Kumar Singh<sup>†</sup> †Sprinklr ‡Microsoft

**Abstract**—Interactive LLM services must meet latency service-level objectives (SLOs) for the time to first token (TTFT) and the time between tokens (TBT), as streaming and soft real-time applications require predictable token delivery. We identify decode jitters in both aggregated and disaggregated serving. A jitter delays every request in the batch, and long responses span hundreds of steps, so even rare overruns cause many SLO violations. In aggregated serving, SLO-aware schedulers set each step’s prefill budget until its predicted latency just meets the TBT target, leaving no room for mispredictions or host stalls. Disaggregation meets average TBT targets at a cost in capacity, yet the steps that admit new requests still run late. We present VELSERVE, a scheduler that calibrates how much prefill work each decode step carries using the measured tail of its own iteration latency. The SLO determines how rare a late step must be, and VELSERVE leaves enough headroom in each iteration to prevent overruns and meet the target decode latency. This headroom slows prefill, so VELSERVE serves the shortest waiting prompt first. When TTFT deadlines grow with prompt length, the long prompts it delays have the most time to spare. Under disaggregation, it spaces admissions so that no request waits on more slow admission steps than its P99 target allows. On three attention families and varying workloads, VELSERVE sustains 2.4–2.9× the SLO goodput of the strongest baseline on Qwen3-8B and DeepSeek-V4-Flash, and at least 4.4× on DeepSeek-V2-Lite. With prefill and decode disaggregated on eight GPUs, VELSERVE meets the SLO for more than twice as many requests as state-of-the-art baselines.

## I. INTRODUCTION

LLMs now power interactive applications such as chat and coding assistants, voice agents and multi-step agents. Agent histories and documents push prompts to 10<sup>5</sup> tokens, and reasoning models produce long outputs, while short conversational requests remain most of the traffic. Providers serve these requests on shared GPUs, because a separate pool for each service would sit partly idle [1], [17]. A serving system must therefore keep expensive GPUs busy while meeting each request’s latency service-level objective (SLO).

An SLO bounds the time to first token (TTFT), set mainly by prefill, and the time between tokens (TBT), set by decode [2], [40]. Providers size a deployment by its *SLO goodput*: the highest request rate at which most requests still meet their SLO [40]. This rate depends on the latency tail rather than the mean [23]. In streaming speech generation, for example, playback continues only if each audio chunk arrives before the previous one finishes playing [19]. Such applications are judged by their slowest gaps, which a per-request mean such as the time per output token (TPOT) averages away [35]. We therefore bound the 99th percentile of each request’s own TBTs (§II-B).

Fig. 1: Decode jitters persist despite chunked prefill and disaggregation (DeepSeek-V4-Flash, replayed Mooncake trace). Each step of a staircase is one iteration, which gives every decoding request one token. (a) A Sarathi iteration that carries a prefill chunk runs past *S*<sub>D</sub>, so every decoding request receives a late token at once. (b) With prefill and decode disaggregated, the iteration that admits a newly prefilled request also runs past *S*<sub>D</sub>. Shaded: time past *S*<sub>D</sub>.

Prefill and decode interfere when they share a GPU, because a long prefill stalls every decoding request. Chunked prefill removes these generation stalls by mixing prompt chunks with decodes under a token budget [2], [22]. Prefill/decode disaggregation runs the phases on separate GPUs [27], [28], [40], at a cost in capacity [16]. In both designs, an iteration-level scheduler decides what each iteration contains.

The scheduler makes two decisions in each iteration. The *order* decides which waiting requests are served first. Under first-come-first-served (FCFS) order, as in vLLM and Sarathi-Serve [2], [22], short requests wait behind long prefills, which is *head-of-line blocking*. The *token budget* caps the prefill work in each iteration. Every running request receives one token per iteration [37], so each iteration is a decode step for the whole batch. We call a decode step that runs longer than the TBT target a *decode jitter*. A token budget bounds the work in each step, not its latency, so jitters persist under chunked prefill and disaggregation alike (Figure 1). One jitter gives every decoding request a late token at once, and a request that decodes hundreds of tokens lives through hundreds of steps. As in the tail at scale [11], jitters that are rare per step therefore become common per request.

Decode jitters come from how prefill work is admitted into decode steps. SLO-aware schedulers avoid head-of-line blocking, but they fill each step with prefill until a latency model predicts that it will just meet the TBT target [4], [9], [17]. The step then jitters whenever the model underestimates its latency or the host stalls. Under disaggregation, the step that admits newly prefilled requests jitters in the deployment we measure (§II-G).

This paper asks how a scheduler can bound decode jitters for every request without giving up TTFT. We present VELSERVE, which bounds decode jitters in both colocated and disaggregated serving. It leaves each step a margin calibrated from the measured tail of its own iteration latency, and under disaggregation it limits how many admission steps each request waits on (§III).

Across three attention families, VELSERVE sustains 2.4–2.9× the SLO goodput of the strongest baseline in aggregated serving under a 150-ms per-request P99 TBT target, and at least 4.4× on DeepSeek-V2-Lite. With prefill and decode disaggregated on eight GPUs, it meets the SLO for more than twice as many requests as vLLM and Niyama.

In summary, we make three contributions:

- We identify decode jitters as the system-side cause of tail TBT in both aggregated and disaggregated serving. We trace them to how prefill is admitted into decode steps, and derive the jitter rate each TBT target tolerates (§II).
- We present VELSERVE, which turns the SLO into a tail-calibrated token budget and, under disaggregation, into an admission period (§III). Added to Medha, its margin removes Medha’s TBT misses.
- We evaluate VELSERVE across three attention families, five workloads, six schedulers, TBT targets from 100 to 500 ms, and a disaggregated deployment on eight GPUs (§IV).

## II. BACKGROUND AND MOTIVATION

### A. LLM Inference and Iteration-Level Scheduling

An LLM serves a request in two phases. *Prefill* processes the whole prompt in one compute-bound pass and produces the first token. *Decode* then produces one token per pass and is memory-bound, so engines batch the decodes of many requests together [2], [3]. We call a decoding request a *stream*. Modern engines schedule one *iteration*, a forward pass over a changing batch, at a time [22], [37]. Sarathi-Serve [2] splits prompts into chunks, so a long prefill does not stall decoding. Each iteration then holds one decode token for every running request, plus prompt chunks up to a *token budget N*, as in vLLM and SGLang [22], [39]. In every iteration, the scheduler makes two decisions. The budget size trades decode latency against prefill progress, while the ordering decides who waits.

### B. Latency SLOs

The TTFT runs from a request’s arrival to its first token. The TBT is the gap between two consecutive tokens. A request has one TTFT but hundreds of TBTs, so a TBT SLO must specify how to aggregate them. Most prior SLOs aggregate TBTs in ways that hide long tails. DistServe bounds each request’s mean time per output token (TPOT) [40], and a mean spreads one long pause over hundreds of short gaps [35]. Niyama gives every token a cumulative deadline [17], which bounds a stream’s average token rate and hides pauses in the same way. In our runs, such pauses last up to a second (Appendix F). Sarathi-Serve and Medha bound the 99th percentile over the tokens of all requests [2], [4]. This pooled percentile lets many smooth streams hide the few that stall, just as one cluster-wide SLO number can hide the request classes that fail [1]. We therefore bound each request’s own P99 TBT, which exceeds the target as soon as a request has more than a few long gaps.

TABLE I: The two decisions of each scheduler we study. Adaptive budgets add prefill until the predicted iteration latency reaches the limit shown.

| System | Token budget | Prompt order |
|---|---|---|
| vLLM | fixed (8192 tokens) | FCFS |
| Sarathi | fixed, profiled for the SLO | FCFS |
| SPF | fixed | shortest prompt first |
| Medha | up to *S*<sub>D</sub>, no margin | least slack |
| Niyama | up to slack, p99 margin<sup>†</sup> | deadline + work left |
| VELSERVE | up to *S*<sub>D</sub> minus measured tail | shortest left<sup>‡</sup> |

> †Our addition (Appendix L-B). ‡Likely misses go last.

**SLO.** A request with prompt length *P meets the SLO* if its first token arrives within max(*SF*<sub>0</sub>, *κ t*<sub>solo</sub>(*P*)) and its P99 TBT is at most *S*<sub>D</sub>. Here *t*<sub>solo</sub>(*P*) is the time to prefill *P* tokens on an idle engine, and *κ* is the *TTFT SLO scale*. *SLO attainment* is the fraction of requests that meet the SLO. *SLO goodput* is the highest request rate at which attainment is at least 90%.

The TTFT deadline scales with the prompt [9], [17], because no fixed deadline fits both a short request and a prefill of many seconds. With a TTFT SLO scale of 3, a request may wait up to twice its own prefill time, a bound on its slowdown [7], [18]. The floor is *SF*<sub>0</sub> = 1 s. We set *S*<sub>D</sub> = 150 ms, faster than adults read [8]. A person reading buffered text may not notice a single late gap [24], [35], and the P99 target tolerates a few. A speech synthesizer or a downstream pipeline stage is delayed by every late gap, so we also report a stricter *worst-gap* variant, in which every gap must be at most *S*<sub>D</sub>.

### C. Scheduling Policies

The order is a classical scheduling problem. First-come-first-served (FCFS) lets a long job block every short one behind it. Shortest-remaining-processing-time (SRPT) minimizes mean response time [29], [31], and under overload, moving jobs that will miss anyway to the back protects the others [26]. LLM schedulers pair one of these orders with a budget rule (Table I). vLLM, Sarathi-Serve and SGLang’s shortest-prefill-first (SPF) [30] fix the budget. The SLO-aware schedulers, Medha [4] and Niyama [17], fill each iteration up to a predicted latency, which describes the typical iteration better than the slow ones. Reordering cannot fix a slow iteration, because every stream in the batch waits for it.

### D. Iteration Cost

Both decisions need to know what work costs. The budget must predict how long an iteration will take, and the order must know how much work each request has left. We model an iteration with *b* decodes and *p* prefill tokens as

$$t = a + c_p p + c_d b + g \sum_i C_i k_i + \epsilon, \qquad (1)$$

Fig. 2: With compressed attention, a decode costs about one prefill token (a) and context barely matters (b).

with a fixed cost *a*, per-token costs *c*<sub>p</sub> and *c*<sub>d</sub>, a context term *g* for each chunk of *C*<sub>i</sub> tokens at offset *k*<sub>i</sub>, and a residual *ϵ* that the model does not explain, including host stalls. The context term is what separates attention architectures. Under GQA [5] and MLA [12], every token attends to its request’s whole history. A chunk late in a long prompt, or a decode deep into a long answer, therefore costs far more than the same work early on (Figure 2b). Compressed attention, as in DeepSeek-V4 [13], attends to a bounded set of pooled entries instead. Its cost barely grows with context, and a decode costs about as much as one prefill token (Figure 2a).

### Takeaway 1

On compressed attention, token counts predict iteration latency well, because cost barely grows with context. Under GQA and MLA, a cost estimate must also account for each token’s context.

### E. Failure Mode 1: Head-of-Line Blocking

FCFS engines face a dilemma when long and short prompts share a GPU. With a large budget, an iteration that carries a chunk of a long prompt lasts close to a second, and every stream in the batch waits for it. A static budget sized for the TBT target, as in Sarathi-Serve, removes these long iterations. But each long prefill now spans many more iterations, and a short request that arrives behind it still waits for all of them. Short requests then spend most of their TTFT waiting behind other prefills (Appendix Figure D.3). A smaller budget only moves the delay from decode tokens to first tokens.

### Takeaway 2

Tuning the token budget cannot remove head-of-line blocking. Removing it requires serving short prompts ahead of long ones.

### F. Failure Mode 2: Decode Jitters

Each iteration is a decode step for every running stream, so its latency is a TBT for each of them. We call an iteration that runs longer than *S*<sub>D</sub> a *decode jitter*. Jitters come from the interplay between prefill and decode. A decode step that carries prefill runs long when the scheduler admits more prefill than the step can absorb, whether by plan, by misprediction or because the host stalls. One jitter is amplified in two directions. Across the batch, it gives every stream a late token at once. Across time, a stream waits on every decode step it lives through, often hundreds. This is the tail at scale [11]: delays that are rare in each component become common for a request that depends on many components. Even if jitters were independent and occurred in 1% of steps, 95% of 300-token answers would meet at least one (Appendix A). Real jitters are also correlated, because a host stall delays a whole batch and stalls arrive in bursts. One burst can give a request more late gaps than its P99 target allows. Figure 3 shows this amplification under two SLO-aware schedulers (DeepSeek-V2-Lite, Mixed, 1.25 req/s), plotting each request’s P90 and P99 TBT. Only a few percent of their tokens wait on a jitter, and VELSERVE keeps every request within *S*<sub>D</sub>. At a 150-ms bound, 89–98% of requests meet the bound at P90, but only 62–74% meet it at P99. The bound is the same in both panels. Jitters are rare enough to stay out of each request’s P90 but common enough to reach its P99.

Fig. 3: Decode jitters stay out of each request’s P90 TBT (a) but reach its P99 (b), so far fewer requests meet *S*<sub>D</sub>.

TABLE II: Iterations (%) planned / measured to run past *S*<sub>D</sub> (Mooncake-shaped lengths). Medha plans none, yet still jitters.

| System | Qwen3-8B | DS-V2-Lite | DS-V4-Flash |
|---|---|---|---|
| Niyama | 1.71 / 2.15 | 1.00 / 1.11 | 8.37 / 12.40 |
| Medha | 0.00 / 1.36 | 0.00 / 1.60 | 0.00 / 3.97 |
| VELSERVE | 0.00 / 0.00 | 0.00 / 0.01 | 0.00 / 0.02 |

**Steps filled to a predicted latency often jitter.** A scheduler that fills each decode step until its predicted latency reaches *S*<sub>D</sub> leaves no time for errors. A *margin*, time left unused in each planned step, can absorb them. Medha keeps no margin, and 1.4–4% of its iterations jitter, more than a P99 target tolerates (Table II). A margin helps only if it matches the iterations being run. The prediction error depends on what each iteration contains, and the budget decides that. Our Niyama implementation measures its margin on static-budget runs, so its margin describes the wrong iterations. Cumulative token deadlines cause a separate problem, because they bound a stream’s average token rate rather than each gap. A stream that runs ahead banks slack, and Niyama spends it on decode steps longer than *S*<sub>D</sub>, some lasting a second (Appendix F). Niyama plans 1–8% of its iterations as jitters (Table II). No error margin prevents these jitters, because they are planned.

### Takeaway 3

Schedulers that fill each decode step to its predicted latency cause decode jitters. Each jitter delays every stream in the batch at once, so even rare jitters break strict TBT targets.

### G. Decode Jitters under Disaggregation

Disaggregation removes prompt chunks from decode steps [27], [40], so disaggregated systems meet average TPOT targets. The interplay between prefill and decode remains, because each prefilled request must still enter the decode instance. We call the decode step that admits newly prefilled requests a *join*. In the expert-parallel deployment we study (§IV-E), a join takes 170–185 ms however many requests it admits, so every join is a decode jitter. Expert-parallel ranks advance in lockstep [33], so a join on any rank delays the next token of every stream on every rank. A stream that decodes for many seconds also waits through many joins. Under vLLM, every request meets a 150-ms mean TPOT target, yet most requests miss the P99 TBT target (Figure 11a). A mean TPOT target cannot see the joins, but a per-request P99 target counts them.

### Takeaway 4

In our disaggregated deployment, the decode step that admits new requests is a decode jitter that no token budget can shorten. The scheduler can instead control how often each request experiences such a jitter.

## III. VELSERVE

### A. Overview

VELSERVE is a vLLM scheduler, configured by the SLO and an attainment target *α*, that addresses Takeaways 1–3. It has a fast path, run every iteration, and a slow path, run in the background (Figure 4). In every iteration, the planner ① orders waiting prompts, shortest first (§III-D), and ② fills the token budget *N*<sup>⋆</sup> with one token per running request, plus prefill chunks in that order. vLLM runs the batch and logs its time and contents. Every 500 iterations, the calibrator ③ refits the cost model of Eq. (1) to that log. It ④ sizes *N*<sup>⋆</sup> with a margin for the tail (§III-C) and ⑤ decides whether to estimate cost from token counts or from a context-aware time model (§III-E). Under disaggregation, the same principle decides when the decode instance admits newly prefilled requests (Takeaway 4, §III-F).

Fig. 4: Overview of VELSERVE. The planner ①–② runs every iteration, and the calibrator ③–⑤ runs in the background.

### B. An Illustrative Example

In Figure 5, a short request S arrives behind a long prompt L that is partway through its prefill, and all three schedulers face one host stall. **(a)** FCFS keeps every iteration within its static budget, but S waits behind L’s remaining chunks and misses its TTFT deadline. **(b)** SLO-aware schedulers start S at once, but they fill each iteration to its predicted latency, so the iteration that meets the stall becomes a decode jitter. **(c)** VELSERVE plans each iteration to *S*<sub>D</sub> − *Q*, where *Q* is its margin, so the stall fits within the margin. The margin slows prefill, so VELSERVE spends L’s slack: S preempts L at a chunk boundary, and L still meets its later, prompt-scaled deadline.

Fig. 5: How a short request S and a host stall fare under FCFS, SLO-aware scheduling and VELSERVE (schematic, one box per iteration).

### C. Tail-Sized Budget

**Problem.** A request decodes hundreds of tokens, and each decode step it lives through can be a decode jitter (§II-F). The budget must therefore guard against the far tail of iteration times. The tail comes from mispredicted prefill-heavy iterations and from host stalls.

**Key insight.** The SLO determines how rare an overrun must be. The scheduler’s own iterations determine how large a margin keeps overruns that rare, because the budget decides what those iterations contain. VELSERVE therefore sizes the margin from running statistics of its own residuals, as recent work does for request order [23].

**Mechanism.** VELSERVE treats both sources as the residual *ϵ* of Eq. (1). Let *t̂*(*N*) be the predicted time of a full iteration with budget *N* at a heavy reference load. Let *Q* be a margin that the residual exceeds in a share *η* of iterations. VELSERVE chooses

$$N^\star = \max\{N : \hat{t}(N) + Q \le S_D - \delta\},$$
$$\eta = \beta(1 - \alpha)(k + 1)/\bar{o}, \qquad (2)$$

where *δ* covers token delivery, *ō* is the mean output length, *k* is the number of late gaps a request may have and still meet its TBT target, and *β* = 0.5 is the share of the miss budget given to TBT. The budget is thus the largest one whose predicted latency plus the margin fits the TBT target. With overrun rate *η*, a request has *ōη* late gaps on average. By Markov’s inequality, it has more than *k* of them with probability at most *ōη*/(*k* + 1), which we set to *β*(1 − *α*) (Appendix A). The bound needs no independence between iterations, but it requires that the iterations a request experiences overrun at rate at most *η*, within the reference load. Every colocated run uses *k* = 0, the worst-gap depth, so one margin covers both SLOs. The attainment target *α* = 0.99 is a calibration target, distinct from the 90% that defines SLO goodput.

Fig. 6: Margin rules on DeepSeek-V4-Flash. (a) Each rule overruns less often than its target (triangles: no overrun observed). (b) A p99 margin meets the P99 SLO, but the worst-gap bound needs VELSERVE’s deeper margin.

**Algorithm 1** Margin and budget calibration, run in the background every 500 iterations (full version: Appendix Algorithm B.1).

**Require:** iteration log; SLO *S*<sub>D</sub>; attainment target *α*; late gaps allowed per request *k*

1. fit the cost model *t̂* of Eq. (1) to recent iterations
2. *ϵ*<sub>s</sub> ← *t*<sub>s</sub> − *t̂*(*s*) for each recent iteration *s* {residuals}
3. *η* ← *β*(1 − *α*)(*k* + 1)/*ō* {Eq. (2)}
4. *f*<sub>min</sub> ← share of residuals that would break *S*<sub>D</sub> even at the smallest budget
5. *Q* ← the residual exceeded by a share *η* + *f*<sub>min</sub> of recent iterations
6. *N*<sup>⋆</sup> ← max{*N* : *t̂*(*N*) + *Q* ≤ *S*<sub>D</sub> − *δ*} at the reference load
7. **if** *N*<sup>⋆</sup> reaches its minimum, flag the TBT SLO as infeasible

Figure 6 shows what the margin’s *depth*, the quantile of the residuals at which it is set, contributes. Every rule overruns less often than its target (a). Under the P99 target, a measured margin suffices in the tested setting, whereas no margin, as in Medha, does not (b). Under the worst-gap bound, greater depth decides compliance.

**Estimating the margin.** Calibration forms a feedback loop. The margin sets the budget, the budget sets what each iteration contains, and those contents set the residuals from which the next margin is computed. Algorithm 1 therefore computes *Q* from VELSERVE’s own recent iterations. *Q* is a rank statistic (line 5), because the tail is a light bulk plus rare clusters of host stalls that a fitted distribution misses. Stalls that would break *S*<sub>D</sub> even at the smallest budget count toward the rank (line 4) rather than raising *Q*, because no budget can absorb them. On Qwen3-8B, VELSERVE’s own iterations under load raise the margin from its starting value of 2.3 ms to about 50 ms (§IV-D).

### D. Shortest-First Order

**Problem.** The margin slows prefill, and therefore raises TTFT.

**Key insight.** Under a length-normalized deadline, a request’s slack grows with its own prefill time. A short request waiting behind a long one can lose its whole deadline, while a long prompt delayed by a short one loses a small fraction of its own.

**Mechanism.** After the decodes, the planner fills the budget with chunks of the prompts that have the fewest remaining tokens (or the least predicted remaining time, §III-E). A shorter arrival preempts a running prefill at a chunk boundary. Its KV cache stays on the GPU, so preemption only adds delay. Chunked prefill thus behaves like a preemptive single server. For such a server, serving the shortest remaining job first minimizes the sum of response times [29], [31]. The result carries over to the sum of TTFTs if iteration cost is linear in tokens and independent of context, and if decode batch sizes are held fixed (Appendix A, Proposition 2). In a real schedule, the order also changes when prefills start decoding, so we test the full system by experiment. When even an idle engine could no longer meet a request’s deadline, VELSERVE moves the request behind the others. It is still served, as in the Moore–Hodgson rule [26]. Neither policy is new [17], [36].

**Prompt-scaled deadlines limit the cost of shortest-first order.** Shortest-first order can starve the largest jobs [23], and size-based LLM schedulers fail long requests far more often than short ones [1]. Two properties limit this cost in VELSERVE. First, prompt lengths are known at arrival, so the order needs no length prediction. Second, the TTFT deadline grows with the prompt, so a long prompt’s slack grows with the work that can overtake it. Under SRPT, a long prompt still meets its deadline while shorter work uses at most about 1 − 1/*κ* of the prefill capacity, two thirds at *κ* = 3 (Appendix A). Above that load, the deadline-aware baselines also time out on long prompts (§IV-C).

### E. Cost from Token Counts

**Problem.** Both the budget and the order need the cost of an iteration and of a request’s remaining work. SLO-aware schedulers estimate it with context-aware latency predictors [4], [17].

**Key insight.** Under compressed attention, iteration latency is nearly linear in token counts and independent of context (§II-D). An iteration with *b* decodes can then carry *N*<sup>⋆</sup> − *w b* prefill tokens, with a fixed decode weight *w* = *c*<sub>d</sub>/*c*<sub>p</sub>, and remaining prompt tokens order requests nearly as well as remaining time (Appendix A). On DeepSeek-V4-Flash, token counts track cost up to about 170–220k tokens of context.

**Mechanism.** VELSERVE fits Eq. (1) online by a Huber regression on the last 8k iterations, regularized toward an offline fit, and tests the two conditions above: whether costs are context-free, and whether a decode weighs about one prefill token. If both hold, it uses a plain token budget and sizes requests in tokens. Otherwise it budgets each iteration and sizes each request with the fitted time model. On DeepSeek-V4-Flash, costs are context-free but a decode weighs more than one prefill token, so the model reduces to a weighted token budget. On DeepSeek-V2-Lite, token counts would misjudge iterations deep in long contexts and lower attainment at 0.75 req/s from 99% to 84% (Appendix G). With prefix caching, a follow-up turn recomputes only its new tokens, so VELSERVE sizes each waiting request by its uncached suffix (Appendix B). On multi-turn sessions, this keeps follow-up turns within a P99 TTFT of 1.5 s up to saturation (Appendix J).

**Implementation.** VELSERVE is a plugin for vLLM 0.30’s V1 scheduler of about 1k lines of Python. It reorders vLLM’s queues and caps each request’s chunk, so batching, KV allocation, CUDA graphs and asynchronous scheduling are unchanged. Planning takes 0.01 ms per iteration at the median, against a median iteration time of 10.6 ms on DeepSeek-V4-Flash.

### F. Disaggregated Serving

**Problem.** Under disaggregation, joins cause the decode jitters (§II-G), so a request meets its P99 TBT target only if it waits through few of them.

**Key insight.** A join cannot be made shorter, but the scheduler decides when joins happen. The P99 target tolerates a few late gaps per request (Eq. (2)). A request with *n* output tokens may have *k*(*n*) = (*n* − 2) − ⌊0.99(*n* − 2)⌋ gaps above *S*<sub>D</sub>, which is six for a 600-token answer. At decode step time *t*<sub>d</sub>, the stream decodes for *n t*<sub>d</sub> seconds, so it can absorb one stall every *n t*<sub>d</sub>/*k*(*n*) seconds. In colocated serving, VELSERVE limits how long each iteration runs (§III-C). Under disaggregation, it instead limits how often each stream is stalled by a join. Two classical ideas keep streams within this rate. First, a join costs the same however many requests it admits, so admitting waiting requests together amortizes it, as group commit amortizes one log write over many transactions [14]. Second, ranks in lockstep share every stall. Admitting on all ranks at once therefore merges their joins into one stall, as coordinated garbage collection merges pauses across nodes [25]. vLLM already aligns prefill admission across expert-parallel ranks at a fixed interval [34], and VELSERVE derives this interval from the SLO.

**Mechanism.** Each decode rank holds requests whose KV cache has arrived until the next *epoch*, a wall-clock boundary shared by all ranks. The epoch period *T* is the median of *n t*<sub>d</sub>/*k*(*n*) over recently completed requests, so no output length is predicted. It is rounded up on a power-of-two grid, which keeps ranks aligned even when their estimates differ slightly. If a join fits within *S*<sub>D</sub>, the gate stays open, and VELSERVE admits requests as vLLM does.

**TTFT deadlines.** The first token reaches the client from the decode instance, so holding a request spends its TTFT slack, as the margin does in colocated serving. As there (§III-D), the order absorbs this cost. The prefill instance keeps shortest-first order and forwards each request’s TTFT deadline with its KV cache. The decode stage then schedules against the request’s end-to-end deadline, as each stage of a distributed real-time task does [21]. A request that cannot wait for the next epoch opens an earlier window, and ready requests on other ranks join the same stall (Appendix K). These windows spend part of the TBT allowance on first tokens, so the bound of Eq. (2) does not carry over.

## IV. EVALUATION

### A. Setup

**Scope.** We evaluate two deployments, and every system runs in the same vLLM build. Aggregated serving runs each model on an H100 GPU, and disaggregated serving uses a node of eight RTX PRO 6000 GPUs (§IV-E). Three models cover the three attention families of §II-D: Qwen3-8B (GQA), DeepSeek-V2-Lite (MLA) and DeepSeek-V4-Flash (compressed attention). Aggregated DeepSeek-V4-Flash runs use one 4-way expert-parallel shard, whose per-token compute and weight traffic match a shard of a full deployment (Appendix C). The main workload, *Mixed*, has Poisson arrivals. Of its prompts, 75% have 128–2k tokens, 20% have 8k–32k and 5% have 64k–120k, and outputs have 64–512 tokens. We also use prompt lengths drawn from the Mooncake trace [28], a replay of that trace, and multi-turn sessions over a shared long context (Appendix C). Each rate runs one 120-s arrival window after a 90-s warm-up. Requests of two seeds are pooled, and three on DeepSeek-V4-Flash.

**SLOs.** The headline SLO is that of §II-B, with a TTFT SLO scale of 3 and a P99 TBT of at most 150 ms. We also score the same runs under three others: the worst-gap variant, the end-to-end deadlines of Niyama and JITServe [17], [38], and TTFT alone. SLO goodput is interpolated between measured rates, and “at least” marks a system that stays above 90% at our highest rate.

Fig. 7: SLO attainment vs. load (TTFT deadline and per-request P99 TBT ≤ 150 ms). (a–c) Mixed; (d) replayed Mooncake trace, four slices pooled. Error bars: 95% Wilson interval over pooled requests.

**Baselines.** vLLM [22] and Sarathi-Serve (*Sarathi*) [2] represent first-come-first-served engines, SGLang’s shortest-prefill-first (SPF) [30] a size-based order, and Medha [4] and Niyama [17] SLO-aware scheduling. Each is configured for our SLO (Appendix L). The official Sarathi-Serve and Niyama code attain less than our versions (Appendix L-D).

### B. SLO Goodput under the P99 TBT SLO

**VELSERVE sustains the highest SLO goodput on every model.** On Mixed, the strongest baseline is Medha (Figure 7). VELSERVE sustains 2.4–2.9× its SLO goodput on Qwen3-8B and DeepSeek-V4-Flash, and at least 4.4× on DeepSeek-V2-Lite, where it stays above 90% up to our highest rate. On the replayed Mooncake trace, it sustains 2.7×. The result holds over long runs: in 100 minutes on Qwen3-8B, 95% of requests met the SLO, and no completed request missed its P99 TBT target.

The baselines fail through the mechanisms of §II. FCFS engines and SPF lose first tokens to head-of-line blocking, and Medha and Niyama lose TBT to decode jitters (Table II). On DeepSeek-V4-Flash, Medha’s iteration target also leaves little room for prefill, so it loses first tokens as well.

### C. Robustness to the SLO and Prompt Lengths

**The lead holds across every part of the SLO.** Figure 8 re-scores the same runs while tightening or relaxing each part of the SLO. VELSERVE leads under both TBT bounds down to 150 ms, including the stricter worst-gap bound (Appendix Table D.1). Below that, DeepSeek-V2-Lite reaches a limit set by host stalls of up to about 100 ms, which no budget can absorb. Looser bounds help the baselines little, because Medha’s iteration target limits its prefill and Niyama’s longest iterations break even 300 ms. Configured for 300 ms (stars), the baselines fill their iterations to the new limit and stay behind. End-to-end deadlines [17], [38] forgive pauses for which a stream has banked time, so Niyama’s long iterations pass, yet VELSERVE still leads on all six model–workload pairs (third row, Appendix E). It also leads on first tokens alone (fourth row), so shortest-first order recovers the prefill time that the margin takes. Only at much tighter TTFT deadlines does Niyama’s deadline order serve long prompts sooner (Appendix D).

Fig. 8: SLO goodput when each part of the SLO is tightened or relaxed, re-scoring the same runs (configured for 150 ms and a TTFT SLO scale of 3). Rows: (1) per-request P99 TBT bound; (2) worst-gap bound; (3) end-to-end deadline, with the TPOT SLO swept; (4) TTFT only, with the TTFT SLO scale *κ* swept. VELSERVE leads under both TBT bounds down to 150 ms, and rows 3–4 show that its margin costs no end-to-end or first-token goodput. Labels give VELSERVE’s SLO goodput over the best baseline’s, and stars mark runs configured for 300 ms. In (d), the trace is dotted, and Niyama ran from 0.4 req/s.

**Prompt lengths change VELSERVE’s SLO goodput, but not its lead.** Mooncake-shaped lengths have far fewer short prompts than Mixed. VELSERVE still sustains 2.6–4.0× the strongest baseline, but on DeepSeek-V4-Flash its SLO goodput falls to less than half its value on Mixed. Its losses are first-token losses of the many medium and long prompts, and promoting prompts near their deadline does not recover them (Appendix I). With these lengths, the prefill room that the margin leaves limits VELSERVE more than the order does. Shortest-first order still does not starve long prompts (§III-D). Figure 10 breaks a 40-minute run on Qwen3-8B at 1.0 req/s down by prompt-length class. On first tokens alone, VELSERVE and Niyama perform similarly in every class (Figure 10a). On the full SLO, only VELSERVE serves most requests in every class, long prompts included, while the baselines fail most requests in every class (Figure 10b). At this load, no order serves every long prompt: the SLO-aware schedulers each time out on some of the longest (hatched bars), and vLLM avoids timeouts only by making every class wait (Appendix Table I.2).

Fig. 10: Only VELSERVE meets the full SLO (b) in every class.

### D. Ablation

**Both remedies are needed.** Figure 9 adds VELSERVE’s order and budget to vLLM, separately and together. Shortest-first order alone (A1) barely helps, because vLLM’s large iterations still break the TBT target. VELSERVE’s budget alone (A2) meets the TBT target, but short prompts still wait behind long ones. Neither alone serves two-thirds of requests at any load. Only together (A3) do they keep attainment above 90%, up to the highest load we ran.

Fig. 9: Ablation on Qwen3-8B (P99 TBT SLO, two seeds, error bars: seed range). Neither the order (A1) nor the budget (A2) alone exceeds 66%, and only both together (A3) stay above 90%.

**The margin must be measured on the live workload.** Live calibration avoids the failures of frozen margins, whether they are measured offline or carried over from another workload (Table III). Moved into Medha, the live margin removes Medha’s TBT misses but leaves its first-token losses. On DeepSeek-V4-Flash, a hand-tuned fixed margin matches VELSERVE, whose contribution is to select the margin automatically (Appendix H).

TABLE III: SLO attainment (%) when the margin is measured online, frozen, or moved into Medha (Qwen3-8B, Mixed, P99 TBT SLO, seeds 0–1). Frozen margins keep VELSERVE’s budget rule and order. “Other workload”: the value measured with Mooncake-shaped lengths.

| Rate (req/s) | Scheduler | Margin | 0.6 | 1.0 | 1.4 |
|---|---|---|---|---|---|
| | VELSERVE | online (≈ 48 ms) | 99.3 | 99.6 | 96.4 |
| | | frozen offline (9.4 ms) | 66.4 | 47.6 | 35.6 |
| | | frozen, other workload (29.3 ms) | 99.3 | 83.1 | 91.8 |
| | Medha | none | 100.0 | 57.6 | 25.7 |
| | | 29.3 ms, other workload | 100.0 | 87.4 | 51.7 |
| | | 48 ms, VELSERVE’s value | 100.0 | 92.2 | 59.2 |

### E. Disaggregated Serving

**Setup.** We serve the full DeepSeek-V4-Flash on one node, with four GPUs for prefill and four for decode, each with data-parallel, expert-parallel ranks (Appendix K). vLLM, Niyama and VELSERVE share the same prefill configuration and serve the same requests of the Mooncake trace, under the SLO of §II-B. Joins keep every system below 90% attainment at this load, so we compare attainment instead.

**VELSERVE meets the SLO for more than twice as many requests** as either baseline (35%, against 15–16%). The gain is in TBT: VELSERVE moves many requests from the join step just above *S*<sub>D</sub> to the fast mode (Figure 11a). Its TTFT attainment stays level with vLLM’s and close to Niyama’s.

Fig. 11: (a) The step just above *S*<sub>D</sub> is the join, which VELSERVE avoids for more requests. (b) The decode gate alone explains this.

**The decode gate accounts for the gain.** We toggle only the gate, on the same servers and requests, in a separate window (Figure 11b). With the gate off, VELSERVE performs like the baselines. With it on, requests gain TBT compliance and none lose it, at a small cost in TTFT. The gate does not shorten joins but makes them rarer, as a P99 target rewards.

### F. Scope and Limitations

Calibration tracks shifts in the stall distribution with a lag, and under sustained load some of the longest prompts still time out (Appendix B). The decode gate helps only for TBT bounds shorter than a join, and we evaluated one P/D allocation on one node and engine (Appendix K).

## V. RELATED WORK

**Iteration-level serving.** Orca introduced iteration-level scheduling [37], on which vLLM and SGLang build [22], [39]. Sarathi-Serve chunks prefills under a static token budget profiled offline [2]. VELSERVE keeps this structure but sizes the budget from measured tail latency. Disaggregation [27], [28], [40] and multiplexing [16], [20], [41] separate or overlap the two phases. They move prefill, but a scheduler still decides what each decode step carries and when new requests join. vLLM aligns admission across expert-parallel ranks at a fixed interval [34], which VELSERVE derives from the SLO.

**SLO-aware scheduling.** Medha, Niyama and SLOWeave size each iteration’s prefill to a predicted latency or decode deadline [4], [17], [32]. Planning to a prediction leaves little room for mispredictions and host stalls, which VELSERVE absorbs with a measured margin. Li et al. [23] make the same argument for request order and replace predicted output lengths with running statistics. VELSERVE pairs its budget with a well-established size-based order [15], [30], [36]. Cascade bounds the TTFT tail with per-request latency budgets [1], and VELSERVE bounds the TBT tail.

**Attention architecture and cost.** GQA, MLA and compressed attention shrink attention cost [5], [12], [13]. Analytical schedulers assume token-linear [10] or KV-load costs [6], whereas VELSERVE tests online which model fits.

## VI. CONCLUSION

Decode jitters, decode steps that run past the TBT target, arise from how prefill is admitted into decode and delay every stream in the batch. VELSERVE sizes each iteration against the measured tail of its own latency, recovers the TTFT cost with shortest-first order, and paces admissions under disaggregation by the same principle. It meets strict tail TBT targets for far more requests than prior work.

## REFERENCES

- [1] M. Adnan, R. Mahapatra, P. J. Nair, D. Berger, P. Zardoshti, R. Fonseca, and E. Choukse, “Cascade: Exploiting SLO-aware latency budget for fair and high goodput LLM inference serving,” *arXiv preprint arXiv:2608.06557*, 2026.
- [2] A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee, “Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve,” in *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 2024, pp. 117–134.
- [3] A. Agrawal, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, and R. Ramjee, “SARATHI: Efficient LLM inference by piggybacking decodes with chunked prefills,” *arXiv preprint arXiv:2308.16369*, 2023.
- [4] A. Agrawal, H. Qiu, J. Chen, Í. Goiri, C. Zhang, R. Shahid, R. Ramjee, A. Tumanov, and E. Choukse, “No request left behind: Tackling heterogeneity in long-context LLM inference with Medha,” *arXiv preprint arXiv:2409.17264*, 2024.
- [5] J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, and S. Sanghai, “GQA: Training generalized multi-query transformer models from multi-head checkpoints,” in *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2023.
- [6] R. Ao, G. Luo, D. Simchi-Levi, and X. Wang, “Optimizing LLM inference: Fluid-guided online scheduling with memory constraints,” *arXiv preprint arXiv:2504.11320*, 2025.
- [7] M. A. Bender, S. Chakrabarti, and S. Muthukrishnan, “Flow and stretch metrics for scheduling continuous job streams,” in *Proceedings of the ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 1998, pp. 270–279.
- [8] M. Brysbaert, “How many words do we read per minute? A review and meta-analysis of reading rate,” *Journal of Memory and Language*, vol. 109, p. 104047, 2019.
- [9] S. Chen, Z. Jia, S. Khan, A. Krishnamurthy, and P. B. Gibbons, “SLOs-Serve: Optimized serving of multi-SLO LLMs,” *arXiv preprint arXiv:2504.08784*, 2025.
- [10] J. G. Dai, T. Deng, Y. Li, and T. Peng, “Throughput-optimal scheduling algorithms for LLM inference and AI agents,” *arXiv preprint arXiv:2504.07347*, 2025.
- [11] J. Dean and L. A. Barroso, “The tail at scale,” *Communications of the ACM*, vol. 56, no. 2, pp. 74–80, 2013.
- [12] DeepSeek-AI, “DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model,” *arXiv preprint arXiv:2405.04434*, 2024.
- [13] DeepSeek-AI, “DeepSeek-V4: Towards highly efficient million-token context intelligence,” *arXiv preprint arXiv:2606.19348*, 2026.
- [14] D. J. DeWitt, R. H. Katz, F. Olken, L. D. Shapiro, M. R. Stonebraker, and D. A. Wood, “Implementation techniques for main memory database systems,” in *Proceedings of the 1984 ACM SIGMOD International Conference on Management of Data*, 1984, pp. 1–8.
- [15] Y. Fu, S. Zhu, R. Su, A. Qiao, I. Stoica, and H. Zhang, “Efficient LLM scheduling by learning to rank,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.
- [16] L. Gao, C. Jiang, H. Entezari Zarch, D. Wong, M. D. Hill, and M. Annavaram, “DuetServe: Harmonizing prefill and decode for LLM serving via adaptive GPU multiplexing,” in *Proceedings of the 43rd International Conference on Machine Learning (ICML)*, ser. Proceedings of Machine Learning Research, vol. 306, 2026, pp. 33 270–33 284, arXiv:2511.04791. [Online]. Available: https://proceedings.mlr.press/v306/gao26m.html
- [17] K. Goel, J. Mohan, N. Kwatra, R. S. Anupindi, and R. Ramjee, “QoServe: Breaking the silos of LLM inference serving,” in *Proceedings of the 31st ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, 2026, preprint as *Niyama: Breaking the Silos of LLM Inference Serving*, arXiv:2503.22562.
- [18] M. Harchol-Balter, K. Sigman, and A. Wierman, “Asymptotic convergence of scheduling policies with respect to slowdown,” *Performance Evaluation*, vol. 49, no. 1–4, pp. 241–256, 2002.
- [19] K. Kamahori, W.-T. Lee, A. Jha, R. Kadekodi, S. Wang, A. Krishnamurthy, and B. Kasikci, “VoxServe: Streaming-centric serving system for speech language models,” *arXiv preprint arXiv:2602.00269*, 2026.
- [20] A. K. Kamath, R. Prabhu, J. Mohan, S. Peter, R. Ramjee, and A. Panwar, “POD-Attention: Unlocking full prefill-decode overlap for faster LLM inference,” in *Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, 2025.
- [21] B. Kao and H. Garcia-Molina, “Deadline assignment in a distributed soft real-time system,” *IEEE Transactions on Parallel and Distributed Systems*, vol. 8, no. 12, pp. 1268–1274, 1997.
- [22] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, “Efficient memory management for large language model serving with PagedAttention,” in *Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)*, 2023, pp. 611–626.
- [23] Y. Li, Y. Chen, J. Chen, E. Choukse, H. Qiu, G. E. Suh, R. Fonseca, Z. Scully, and U. Gupta, “Beyond prediction: Tail-aware scheduling for LLM inference,” in *Proceedings of the 43rd International Conference on Machine Learning (ICML)*, ser. Proceedings of Machine Learning Research, vol. 306, 2026, arXiv:2606.18431.
- [24] J. Liu, J.-W. Chung, Z. Wu, F. Lai, M. Lee, and M. Chowdhury, “Andes: Defining and enhancing quality-of-experience in LLM-based text streaming services,” *arXiv preprint arXiv:2404.16283*, 2024.
- [25] M. Maas, T. Harris, K. Asanovi´c, and J. Kubiatowicz, “Trash day: Coordinating garbage collection in distributed systems,” in *15th Workshop on Hot Topics in Operating Systems (HotOS XV)*, 2015.
- [26] J. M. Moore, “An n job, one machine sequencing algorithm for minimizing the number of tardy jobs,” *Management Science*, vol. 15, no. 1, pp. 102–109, 1968.
- [27] P. Patel, E. Choukse, C. Zhang, A. Shah, Í. Goiri, S. Maleki, and R. Bianchini, “Splitwise: Efficient generative LLM inference using phase splitting,” in *51st ACM/IEEE International Symposium on Computer Architecture (ISCA)*, 2024, pp. 118–132.
- [28] R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, and X. Xu, “Mooncake: Trading more storage for less computation — a KVCache-centric architecture for serving LLM chatbot,” in *23rd USENIX Conference on File and Storage Technologies (FAST)*, 2025, pp. 155–170, arXiv:2407.00079. [Online]. Available: https://www.usenix.org/conference/fast25/presentation/qin
- [29] L. Schrage, “A proof of the optimality of the shortest remaining processing time discipline,” *Operations Research*, vol. 16, no. 3, pp. 687–690, 1968.
- [30] SGLang Contributors, “[scheduler] add shortest-prefill-first scheduling (pull request #40024, merged 2026-09-18),” https://github.com/sgl-project/sglang/pull/40024, 2026.
- [31] D. R. Smith, “A new proof of the optimality of the shortest remaining processing time discipline,” *Operations Research*, vol. 26, no. 1, pp. 197–199, 1978.
- [32] S. Song, Q. Bai, J. Hao, K. Li, C. Wang, and J. Sun, “Deadline-aware adaptive prefill chunking for efficient large language model serving,” *arXiv preprint arXiv:2609.07883*, 2026.
- [33] vLLM Team, “Data parallel deployment,” https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/, 2026, accessed October 2026.
- [34] vLLM Team, “vLLM x AgentX: Optimizing for real-world agentic serving,” https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-09-08-vllm-agentx.md, 2026, blog post, September 8, 2026; section “Align DEP prefill schedule cadence”.
- [35] Z. Wang, S. Li, Y. Zhou, X. Li, Z. Zhang, N. Cam-Tu, R. Gu, C. Tian, G. Chen, and S. Zhong, “Revisiting service level objectives and system level metrics in large language model serving,” *arXiv preprint arXiv:2410.14257*, 2024.
- [36] B. Wu, Y. Zhong, Z. Zhang, S. Liu, F. Liu, Y. Sun, G. Huang, X. Liu, and X. Jin, “FastServe: Iteration-level preemptive scheduling for large language model inference,” in *23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI)*, 2026, pp. 57–74, preprint: arXiv:2305.05920.
- [37] G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim, and B.-G. Chun, “Orca: A distributed serving system for transformer-based generative models,” in *16th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 2022, pp. 521–538.
- [38] W. Zhang, Z. Wu, Y. Mu, R. Ning, B. Liu, N. Sarda, M. Lee, and F. Lai, “JITServe: SLO-aware LLM serving with imprecise request information,” in *23rd USENIX Symposium on Networked Systems Design and Implementation (NSDI)*, 2026, pp. 825–848.
- [39] L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng, “SGLang: Efficient execution of structured language model programs,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.
- [40] Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang, “DistServe: Disaggregating prefill and decoding for goodput-optimized large language model serving,” in *18th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 2024, pp. 193–210.
- [41] K. Zhu, Y. Gao, Y. Zhao, L. Zhao, G. Zuo, Y. Gu, D. Xie, T. Tang, Q. Xu, Z. Ye, K. Kamahori, C.-Y. Lin, Z. Wang, S. Wang, A. Krishnamurthy, and B. Kasikci, “NanoFlow: Towards optimal large language model serving throughput,” in *19th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 2025.

Section, figure, table and equation numbers without a letter refer to the main paper. Unless stated otherwise, results use the headline SLO: the TTFT deadline and a per-request P99 TBT of at most 150 ms.

## APPENDIX A SUPPORTING ANALYSIS

This section proves the claims of §III under a simple model of an iteration. The scheduling arguments are classical. What matters is the condition on iteration cost under which each one holds.

**Proposition 1** (Tail-sized budget). *Suppose a request meets its TBT target if at most k of its gaps exceed S*<sub>D</sub> *− δ. Suppose an iteration at budget N*<sup>⋆</sup>, *with decode count and contexts within the reference load, lasts at most t̂(N*<sup>⋆</sup>*) + ϵ, and ϵ has a stationary marginal distribution. With η = β(1 − α)(k + 1)/ō, the expected fraction of requests that violate the TBT target is at most β(1 − α).*

**Proposition 2** (Shortest remaining first). *Under a linear, context-free iteration cost and a given decode trajectory (b*<sub>s</sub>*), prefill is a single preemptive server that offers N*<sup>⋆</sup> *− w b*<sub>s</sub> *tokens in iteration s. Filling each iteration in order of fewest remaining prompt tokens maximizes the number of completed prefills at every iteration boundary and minimizes the sum of TTFTs among policies that respect the budget, for any constant decode weight w.*

**Proposition 3** (Weighted token budget). *If iteration time is linear and context-free (g = 0, constant c*<sub>p</sub>, *c*<sub>d</sub>*), the largest prefill an iteration with b decodes can carry within S*<sub>D</sub> *− δ is N*<sup>⋆</sup> *− w b, with w = c*<sub>d</sub>*/c*<sub>p</sub> *and N*<sup>⋆</sup> *= (S*<sub>D</sub> *− δ − a)/c*<sub>p</sub>, *independent of load, request mix and context. A plain token budget, which counts a decode as one token, matches it for every b iff w = 1. If g > 0, no context-blind budget does.*

**Proposition 4** (Context-dependent cost). *If a prefill token at offset k costs c*<sub>p</sub>(1 + *γk*), *ordering by remaining tokens has total completion time at most ν = 1 + γk*<sub>max</sub> *times the optimum (common release).*

**Model.** Iteration *s* carries *b*<sub>s</sub> decodes and *p*<sub>s</sub> prefill tokens, of which *x*<sub>r,s</sub> belong to request *r*. It lasts *t*<sub>s</sub> = *a* + *c*<sub>d</sub>*b*<sub>s</sub> + *c*<sub>p</sub>*p*<sub>s</sub> + *g* ∑<sub>i</sub> *C*<sub>i</sub>*k*<sub>i</sub> + *ϵ*<sub>s</sub> (Eq. 1), where *ϵ*<sub>s</sub> is the part of its time that the model does not explain. Every running decode receives one token per iteration, and the TBT SLO asks for *t*<sub>s</sub> ≤ *S*<sub>D</sub> − *δ*.

**Proof of Proposition 1.** An iteration runs past *S*<sub>D</sub> − *δ* only if *ϵ*<sub>s</sub> exceeds the margin *Q*, which happens with probability *η*. Let *N* count the late iterations that a request waits on. A request with *o* output tokens waits on *o* iterations, so E[*N*] ≤ *oη* by linearity of expectation, with no independence assumption. Markov’s inequality gives Pr[*N* > *k*] ≤ E[*N*]/(*k* + 1), and averaging over requests gives Eq. (2).

One caveat applies. Here *η* is the rate that requests see, so an iteration with *b* decodes counts *b* times. The calibrator measures the rate over iterations, and requests see a higher rate when overruns fall on large batches (Figure 6a). The bound therefore holds only if the calibrated *Q* achieves *η* in this per-token sense. Our runs are consistent with it.

**A P99 target tolerates any mix of output lengths.** With *k* = 0, the bound is the union bound, which gives the worst-gap rule. A per-request P99 target over *n* gaps allows *k* = *n* − 1 − ⌊0.99(*n* − 1)⌋ late gaps, so its allowance grows with the response. Since *n*/(*k* + 1) < 100 for every *n*, a rate *η* ≤ *β*(1 − *α*)/100 meets the P99 target whatever the output lengths. A bound on every gap has no such property, because its tolerable rate falls as 1/*n*.

**Rare jitters reach most long answers.** If each step were late independently with probability *q*, a request with *o* tokens would avoid every late step with probability (1 − *q*)<sup>*o*</sup>. At *q* = 1%, a 300-token answer meets at least one late step with probability 1 − 0.99<sup>300</sup> ≈ 0.95. A margin at the 99th percentile of iteration time is therefore far too loose for long answers. For *α* = 0.99, *β* = 0.5, *ō* = 300 and *k* = 0, as in all our runs, Eq. (2) asks for *η* ≈ 1.7 × 10<sup>−5</sup>.

**Proof of Proposition 2.** The budget limits how many prefill tokens an iteration carries, not whose they are. Every policy that fills the budget while prompts wait therefore has the same remaining work, and the same iteration lengths, at every boundary. The classical exchange argument for shortest-remaining-processing-time (SRPT) scheduling [29], [31] then applies. Serving a token of the request with less work left never delays the earlier of two completions, so shortest-first completes the most prefills by every boundary. The sum of TTFTs adds up the unfinished requests over iterations, so it is minimal too. The decode weight *w* changes how much prefill fits, not how two prefills compare. The result is conditional on the decode trajectory, which a different order changes, so we also evaluate the order by experiment.

**Proof of Proposition 3.** The TBT limit *a* + *c*<sub>d</sub>*b* + *c*<sub>p</sub>*p* ≤ *S*<sub>D</sub> − *δ* is the same as *p* + *wb* ≤ *N*<sup>⋆</sup>, and carrying less prefill delays first tokens without shortening any TBT. A plain budget *N* allows *N* − *b* prefill tokens, which differs from the safe amount by (*N*<sup>⋆</sup> − *N*) + (1 − *w*)*b*. This is zero for every *b* only if *w* = 1 and *N* = *N*<sup>⋆</sup>. Otherwise a plain budget must be sized for the worst batch and leaves prefill room unused in all others. If cost depends on context (*g* > 0), so does the safe amount, and no context-blind budget is exact.

**Proof of Proposition 4.** With context-dependent cost, a request with *R* tokens left needs between *c*<sub>p</sub>*R* and *νc*<sub>p</sub>*R* of time. Token order is optimal when work is counted in tokens. Since each request’s time is within a factor *ν* of its token count, token order is at most *ν* times worse than the best order counted in time.

**How large is *ν*?** On compressed attention, a token’s cost barely grows with its offset, and *ν* stays near 1 up to 128k-token contexts. Under MLA and GQA, it reaches about 6 at 128k. VELSERVE checks two conditions online (§III-E). The first is *ν* ≤ 1.25 at the 95th-percentile context. The second is |*c*<sub>d</sub> − *c*<sub>p</sub>| *b*<sub>90</sub> ≤ 0.05 *S*<sub>D</sub>, where *b*<sub>90</sub> is the 90th-percentile decode count, which keeps a plain token budget accurate. On DeepSeek-V4-Flash, the first always holds, but the second fails in about half of the calibrations, so VELSERVE uses the weighted budget. On MLA and GQA, the first always fails, so VELSERVE sizes by time.

**How long do long prompts wait?** Let *µ* be the prefill rate when the budget is full, and let requests shorter than *x* bring at most *σ* + *ρ*<sub><*x*</sub>*µτ* tokens of work in any window of length *τ*. Under SRPT, a request of size *x* is served whenever no shorter work waits. If *V* tokens of shorter work are queued at its arrival, it finishes within (*V* + *x* + *σ*)/(*µ*(1 − *ρ*<sub><*x*</sub>)). Its deadline is about *κx*/*µ*<sub>solo</sub>, so for large *x* it is met only if shorter requests use at most about 1 − 1/*κ* of the prefill capacity, two thirds at *κ* = 3. Beyond that load, no order helps much. For the largest requests, every policy that never idles has a slowdown near 1/(1 − *ρ*) [18]. This is why medium and long prompts wait long with Mooncake-shaped lengths (§IV-C).

**Why late requests move to the back.** If all requests arrive together, their deadlines grow with prompt length, so earliest-deadline order is shortest-first order. The Moore–Hodgson algorithm [26] then maximizes the number of on-time requests, and in this order it reduces to one rule: serve the shortest first, and skip any request that would be late. When requests arrive over time and can be paused, no algorithm is guaranteed to stay within a constant factor of the best, so we evaluate this rule by experiment.

## APPENDIX B DESIGN DETAILS

Algorithm B.1 gives the calibration that runs every 500 iterations, and Algorithm B.2 plans one iteration.

**Algorithm B.1** Budget calibration (every 500 iterations)

**Require:** iteration log; SLO *S*<sub>D</sub>; target *α*; floor *Q*<sub>0</sub>

| Line | Statement |
|---|---|
| 1 | fit *θ* = (*a*, *c*<sub>p</sub>, *c*<sub>d</sub>, *g*) of Eq. (1) on the last 8k iterations (Huber loss, offline fit as prior) |
| 2 | *ϵ*<sub>s</sub> ← *t*<sub>s</sub> − *t̂*<sub>*θ*</sub>(*s*) for the last 200k iterations with decodes |
| 3 | *η* ← *β*(1 − *α*)(*k* + 1)/*ō* {*ō*: mean output length; *k* = 0 in all runs} |
| 4 | *x*<sub>min</sub> ← *S*<sub>D</sub> − *δ* − *t̂*<sub>*θ*</sub>(*N*<sub>min</sub>; decaying reference); *f*<sub>min</sub> ← share of *ϵ* > *x*<sub>min</sub> {stalls no budget absorbs} |
| 5 | *Q* ← rank statistic: *ϵ* exceeded by a share *η* + *f*<sub>min</sub> of the window |
| 6 | **if** window < 3/*η* samples **then** |
| 7 | *Q* ← max(*Q*, *Q*<sub>0</sub>) |
| 8 | **end if** |
| 9 | reference load (*b*<sub>ref</sub>, *k*<sub>ref</sub>) ← max of its old value and the 90th-pct. decode count, 95th-pct. chunk context |
| 10 | decaying reference ← max of the same quantiles and its old value × 2<sup>−500/32k</sup> |
| 11 | mode ← TOKEN if *ν*(*k*<sub>ref</sub>) ≤ 1.25 and \|*c*<sub>d</sub> − *c*<sub>p</sub>\| *b*<sub>ref</sub> ≤ 0.05 *S*<sub>D</sub>, else TIME |
| 12 | *N* ← max{*N* : *t̂*<sub>*θ*</sub>(*N*; *b*<sub>ref</sub>, *k*<sub>ref</sub>) + *Q* ≤ *S*<sub>D</sub> − *δ*} |
| 13 | **if** *N* < *N*<sup>⋆</sup> **or** *N* > 1.05 *N*<sup>⋆</sup> in two consecutive calls **then** |
| 14 | *N*<sup>⋆</sup> ← *N* |
| 15 | **end if** |

**Algorithm B.2** Planning one iteration

**Require:** running decodes *B* (*b* = |*B*|); prompts *W* with deadlines *D*<sub>r</sub>; *θ*, *Q*, *N*<sup>⋆</sup>, mode

| Line | Statement |
|---|---|
| 1 | **for all** *r* ∈ *W* **do** |
| 2 | *R*<sub>r</sub> ← remaining uncached prompt tokens (TOKEN) or their predicted time *t̂*<sub>*θ*</sub> (TIME) |
| 3 | mark *r* late if, served alone from now, it would finish after *D*<sub>r</sub> |
| 4 | **end for** |
| 5 | order ← feasible prompts by *R*<sub>r</sub> ascending, then late prompts by arrival |
| 6 | **if** *b* = 0 **then** |
| 7 | *U* ← vLLM’s maximum {no TBT to protect} |
| 8 | **else if** mode = TOKEN **then** |
| 9 | *U* ← *N*<sup>⋆</sup> − *b* |
| 10 | **else** |
| 11 | *U* ← max{*P* : *t̂*<sub>*θ*</sub>(*B*, order<sub>≤*P*</sub>) + *Q* ≤ *S*<sub>D</sub> − *δ*} {bisection; order<sub>≤*P*</sub>: first *P* tokens} |
| 12 | **end if** |
| 13 | walk the order, giving each prompt min(remaining, left of *U*) tokens (at most 6 chunks) |
| 14 | **return** queue order and per-request chunk caps to vLLM |

**The margin comes from VELSERVE’s own iterations.** The prediction error depends on what each iteration contains, and the budget decides that. A margin measured under another policy therefore describes iterations that the scheduler no longer runs (Appendix F). VELSERVE refits its cost model on its recent iterations and takes *Q* from their residuals, including those of iterations near the budget, where the bound binds.

**The margin is a rank statistic.** The residuals form a light bulk plus rare clusters of host stalls, which a fitted distribution would miss. *Q* is therefore a high-ranked residual over the last 200k iterations. Some stalls would break *S*<sub>D</sub> even in the smallest iteration, so no budget can absorb them. VELSERVE sets these aside and counts their share in the rank, so *Q* sits just below them. Until the window holds enough residuals, a starting margin *Q*<sub>0</sub>, measured offline, serves as a floor. It rarely binds in our runs.

**Calibration adapts with a lag.** The budget drops at once but rises only after two consecutive proposals. Its reference load keeps the heaviest load seen, so a quiet period never inflates it. The cut-off for irreducible stalls uses a separate reference that decays over time, so one burst of heavy load cannot hold it down for the rest of a run. A sudden burst of deeper stalls can still cost some attainment before *Q* catches up. If the budget reaches its minimum, VELSERVE flags the TBT SLO as infeasible instead of silently missing it.

**Cache-aware sizing.** With prefix caching, vLLM applies a waiting request’s cache hit only when it admits the request. A follow-up turn with a long cached prefix would therefore be sized as a full prompt. VELSERVE looks up each waiting request’s cached prefix with the engine’s own block-hash lookup and sizes the request by its uncached work. The TTFT deadline stays defined on the full prompt.

**Implementation.** VELSERVE is a plugin for vLLM’s V1 scheduler, with about 1k lines of Python. It reorders the queues by its plan and caps each request’s chunk through an existing vLLM hook. Batching, KV allocation, CUDA graphs and asynchronous scheduling are unchanged, and a planning error falls back to the stock scheduler. Planning takes under a millisecond per iteration even at the 99th percentile, and asynchronous scheduling overlaps it with the GPU. Refits run in a background thread.

## APPENDIX C SETUP, METRICS AND BASELINES

Table C.1 gives the setup of the colocated experiments. The full DeepSeek-V4-Flash checkpoint does not fit on one GPU. We therefore keep the experts that one GPU holds under 4-way expert parallelism and slice the router to them. Per-token compute, weight traffic, power draw and routing skew then match the real model. The generated text does not, so output lengths are fixed per request.

TABLE C.1: Setup of the colocated experiments. Appendix K describes the disaggregated deployment.

| Setting | Value |
|---|---|
| GPU | 1× NVIDIA H100 NVL (94 GB HBM3, 132 SMs, 400 W cap) |
| Software | vLLM 0.30.0 (V1), CUDA 13.0, PyTorch 2.13; CUDA graphs up to 2304-token iterations, asynchronous scheduling, ≤256 running requests, 90% of memory for weights and KV |
| **Models** (attention; layers; weights; KV per token) | |
| GQA | Qwen3-8B; 36; real weights, YaRN-extended to 128k; ≈144 KB |
| MLA | DeepSeek-V2-Lite; 27; real weights; ≈30 KB |
| CSA/HCA | DeepSeek-V4-Flash; 43; real weights of routed experts 0–63 of 256 per layer, router sliced to them (the per-GPU expert footprint of a 4-way expert-parallel shard); ≈10 KB |
| Workloads | *Mixed*: Poisson arrivals; prompts 128–2k tokens (75%), 8k–32k (20%) and 64k–120k (5%); outputs 64–512 tokens. *Mooncake-shaped*: Poisson arrivals; prompt and output lengths drawn from the Mooncake conversation trace [28]. *Mooncake trace* (CSA only): 150 consecutive requests of the same trace, replayed and time-scaled. *Multi-turn*: sessions of 3–6 turns over a 16k–96k-token document, plus short background requests. *Agent trace* (CSA): Mooncake tool-agent requests with the prefixes they share. Prefix caching is on for the last two only |
| Protocol | One server per system and model; 90-s warm-up at the highest rate, then one 120-s arrival window per rate (trace: 150 s), in ascending order. Two seeds by default, three for the main DeepSeek-V4-Flash comparisons; four slices of the trace |

**Metrics.** An open-loop client records each request’s arrival and the time of every output token. A request meets the SLO if its first token arrives within max(1 s, 3 *t*<sub>solo</sub>(*P*)) and the 99th percentile of its own gaps is at most *S*<sub>D</sub>. Tokens delivered together count as one gap followed by zero gaps. The *worst-gap* variant requires every gap to be at most *S*<sub>D</sub>, and Appendix E defines the end-to-end variant.

**Scoring.** Every request that arrives in the window counts, and a request that fails or times out after 300 s is a miss. Attainment pools the requests of all seeds. SLO goodput is the rate at which attainment first falls below 90%, interpolated between rates. If a system stays above 90% at our highest rate, its SLO goodput is a lower bound. A system that falls below 50% at two consecutive rates is not run at higher rates, which count as zero. Every alternative SLO re-scores the same stored per-token logs. The MLA and GQA grids first ran with a low-load warm-up. We re-ran the 13 cells whose misses fell into at most two shared stalls, a rule fixed in advance, and 3 of them changed.

TABLE D.1: SLO goodput in req/s at ≥ 90% attainment under the P99 TBT SLO and the worst-gap variant, both 150 ms (Mixed; last rows: Mooncake trace); same runs as Figure 7. “*<r*”: below 90% already at the lowest rate *r*; “*≥r*”: never below 90%; ratios against such bounds are bounds.

| Model | TBT SLO | vLLM | Sarathi | SPF | Niyama | Medha | VELSERVE | ×best |
|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | P99 TBT | <0.1 | <0.1 | 0.10 | <0.1 | 0.65 | 1.54 | 2.4× |
| (GQA) | Worst gap | <0.1 | <0.1 | 0.10 | <0.1 | 0.18 | 1.50 | 8.4× |
| DeepSeek-V2-Lite | P99 TBT | <0.125 | 0.14 | 0.19 | <0.125 | 0.67 | ≥3.00 | ≥4.4× |
| (MLA) | Worst gap | <0.125 | 0.14 | 0.19 | <0.125 | 0.22 | 0.48 | 2.2× |
| DeepSeek-V4-Flash | P99 TBT | <0.1 | <0.1 | <0.1 | 0.13 | 0.44 | 1.29 | 2.9× |
| (CSA/HCA) | Worst gap | <0.1 | <0.1 | <0.1 | <0.1 | 0.44 | 1.29 | 2.9× |
| Mooncake trace | P99 TBT | <0.15 | <0.15 | <0.15 | <0.15 | 0.17 | 0.45 | 2.7× |
| (V4-Flash) | Worst gap | <0.15 | <0.15 | <0.15 | <0.15 | 0.15 | 0.45 | 2.9× |

**Baselines.** All systems run on the same vLLM build and flags, and each is configured for the SLO it is scored against (Appendix L). (1) *vLLM*: first-come-first-served chunked prefill with its default 8192-token budget. (2) *Sarathi*: vLLM with a static budget sized for the SLO, as in Sarathi-Serve [2]. (3) *SPF*: SGLang’s shortest-prefill-first [30] at the static budget. (4) *Niyama*: our reimplementation of Niyama [17], with an automatically measured margin. (5) *Medha*: our implementation of Medha’s single-replica scheduler [4], with no margin. (6) VELSERVE, configured by the SLO, *α* = 0.99 and a starting margin *Q*<sub>0</sub>. The DeepSeek-V4-Flash runs predate the decaying cut-off reference of Algorithm B.1. A check run with it settled at the same margin.

**Measurement notes.** Two pitfalls affect DeepSeek-V4-Flash on this hardware, and our numbers avoid both. First, random weights understate iteration costs by 20–35%, because real expert weights run longer and hold the GPU at its power limit. The power limit is also why we do not overlap prefill and decode on one GPU, since both compete for the same power. Second, in vLLM 0.30 an import-order bug silently disables DeepSeek-V4’s CUDA-graph breaks when the engine runs in the caller’s process. We use the fixed path (VLLM_USE_BREAKABLE_CUDAGRAPH=1).

**Release.** We will release the scheduler, the baselines, the client, all configurations and the data of every run.

## APPENDIX D DETAILED RESULTS

**SLO goodput.** Table D.1 lists every system’s SLO goodput at 150 ms. Medha is the strongest baseline on every model. Niyama and vLLM fall below 90% at or near our lowest rate, and Sarathi and SPF stay low because they lose first tokens.

**TBT bound.** Figure D.1 sweeps the P99 bound for all six model–workload pairs, two more than Figure 8 shows. VELSERVE leads every baseline from 500 down to 150 ms on every pair. Below 150 ms, the bound approaches the length of host stalls themselves. VELSERVE still leads on three pairs at 125 ms, and at 100 ms it reports the SLO as infeasible (Appendix B).

Fig. D.1: SLO goodput as the per-request P99 TBT bound tightens, for every model and workload (TTFT SLO scale 3). Top: Mixed (labelled Chat+Doc mix). Bottom: Mooncake-shaped lengths, with the replayed trace dotted on DeepSeek-V4-Flash. Shading: VELSERVE ahead of the best baseline, with the ratio. Stars: configured for 300 ms.

**TTFT deadline.** Figure D.2 repeats the worst-gap sweep with the TTFT SLO scale tightened to 2 and relaxed to 5. A tighter scale costs VELSERVE most where long prompts are common, because their slack pays for its margin. In a few such cells a baseline draws level or ahead. On Mixed, VELSERVE’s lead holds at every scale from 10 down to 2. Only at a scale of 1.2 does Niyama’s deadline order serve long prompts sooner, and it then leads on DeepSeek-V4-Flash.

Fig. D.2: Sensitivity to the TTFT target under the worst-gap bound. The TTFT SLO scale is 2 (top two rows) or 5 (bottom two rows). Layout as in Figure D.1.

**Sarathi and SPF need very loose first-token deadlines.** They keep every TBT short, but short requests wait behind long prefills. Raising the TTFT scale does not help them, because a short prompt’s deadline stays at a few seconds while a long document ahead of it prefills for tens of seconds. Table D.2 instead raises the 1-s floor of the deadline. Sarathi and SPF recover only once a short request may wait 10–30 s for its first token.

TABLE D.2: SLO goodput in req/s at ≥ 90% attainment (Mixed, worst gap ≤ 150 ms, TTFT SLO scale 3) when the minimum TTFT deadline *SF*<sub>0</sub> is raised from 1 s (the SLO) to 30 s. Same runs and notation as Table D.1.

| Model | System | 1 s | 2 s | 5 s | 10 s | 30 s |
|---|---|---|---|---|---|---|
| Qwen3-8B | vLLM | <0.1 | <0.1 | <0.1 | 0.10 | 0.10 |
| | Sarathi | <0.1 | 0.10 | 0.10 | 0.16 | 0.80 |
| | SPF | 0.10 | 0.15 | 0.48 | 1.02 | 1.03 |
| | Niyama | <0.1 | <0.1 | <0.1 | <0.1 | <0.1 |
| | Medha | 0.18 | 0.18 | 0.18 | 0.18 | 0.18 |
| | VelServe | 1.08 | 1.08 | 1.08 | 1.08 | 1.08 |
| DeepSeek-V2-Lite | vLLM | <0.125 | <0.125 | 0.17 | 0.17 | 0.17 |
| | Sarathi | 0.14 | 0.15 | 0.15 | 0.16 | 1.05 |
| | SPF | 0.19 | 0.23 | 0.59 | 0.66 | 0.72 |
| | Niyama | <0.125 | <0.125 | <0.125 | <0.125 | <0.125 |
| | Medha | 0.22 | 0.22 | 0.22 | 0.22 | 0.22 |
| | VelServe | 1.89 | 1.89 | 1.89 | 1.89 | 1.90 |
| DeepSeek-V4-Flash | vLLM | <0.1 | <0.1 | <0.1 | <0.1 | <0.1 |
| | Sarathi | <0.1 | <0.1 | 0.10 | 0.10 | 0.51 |
| | SPF | <0.1 | 0.10 | 0.15 | 0.60 | 0.69 |
| | Niyama | <0.1 | <0.1 | <0.1 | <0.1 | <0.1 |
| | Medha | 0.44 | 0.44 | 0.44 | 0.44 | 0.44 |
| | VelServe | 1.29 | 1.30 | 1.30 | 1.30 | 1.32 |

**The baselines miss for the reasons of §II.** Figure D.3 shows head-of-line blocking under FCFS: short requests spend most of their TTFT waiting behind other prefills. Figure D.4 splits every request by how it missed, and the two failure modes separate cleanly. Sarathi and SPF lose first tokens. Niyama and Medha lose TBT, because Niyama plans long iterations and Medha keeps no margin. vLLM loses both.

Fig. D.3: Head-of-line blocking under FCFS (§II-E; DeepSeek-V4-Flash, Mixed). (a) Prefill throughput by prompt class, and the TTFT of each short request against its 1-s deadline. (b) Mean TTFT of short requests, split into their own prefill, waiting behind other prefills, and other delays.

**VELSERVE’s own misses are mostly first tokens.** Past its SLO goodput, VELSERVE mainly misses the first tokens of long prompts, so its attainment degrades gradually. Its few early misses on DeepSeek-V4-Flash come from iterations with no running decodes. These use vLLM’s full budget, and a short prompt that arrives meanwhile can wait up to 1.5 s.

Fig. D.4: Outcome of every request under the worst-gap SLO (150 ms) at three loads per workload. Panel titles give the load relative to VELSERVE’s SLO goodput (“cap.”). Numbers: % of requests that met the SLO. Hatched: seeds stopped early below this load, counted as misses.

**Standard serving metrics.** Figure D.5 reports the same runs without any SLO. Throughput follows the offered load and is nearly the same for every system. VELSERVE keeps its P99 inter-token latency below the bound under load, while the baselines reach 150 ms to over a second. Its costs show in two places. Its median inter-token latency is higher than vLLM’s at moderate load, because it runs smaller iterations. Its P99 first-token latency is not lower than the baselines’, because shortest-first order makes the longest prompts wait.

Fig. D.5: Standard serving metrics on Mixed, with no SLO: percentiles of first-token latency (TTFT) and inter-token latency (ITL) on a log scale, and output tokens per second, against arrival rate. A line ends where the system was stopped early.

**Ablation (§IV-D).** The arms run Qwen3-8B on Mixed at four rates with two seeds. With vLLM’s 8192-token budget, many requests miss their P99 TBT target whatever the order. With VELSERVE’s budget every request meets it, so first-come-first-served order (A2) loses only first tokens. The arms other than VELSERVE ran in later sessions, so vLLM’s numbers differ slightly from Figure 7a.

## APPENDIX E END-TO-END DEADLINES

A request with *n* output tokens meets the end-to-end deadline if its first token arrives within the TTFT deadline *D* and its last within *D* + (*n* − 1)*S*<sub>D</sub>. This is Niyama’s cumulative token deadline applied to the first and the last token. It forgives any pause for which a stream has banked time, so it is looser than a bound on each gap. Table E.1 re-scores the runs of the main evaluation this way, with every scheduler configured as in the paper.

TABLE E.1: SLO goodput in req/s when the runs of Figures 7 and 8 are scored by an end-to-end deadline: first token within the TTFT deadline, last token within it plus (*n* − 1) × a TPOT SLO of 150 ms. Same configurations and notation as Table D.1.

| Workload | Model | vLLM | Sarathi | SPF | Niyama | Medha | VELSERVE | ×best |
|---|---|---|---|---|---|---|---|---|
| Mixed | Qwen3-8B | 0.10 | <0.1 | 0.10 | 0.83 | 1.06 | ≥2.00 | ≥1.8× |
| | V2-Lite | 0.50 | 0.14 | 0.19 | 1.54 | 1.15 | ≥3.00 | ≥1.9× |
| | V4-Flash | <0.1 | <0.1 | <0.1 | 0.40 | 0.46 | 1.29 | 2.8× |
| Mooncake-sh. | Qwen3-8B | 0.44 | 0.41 | 0.43 | 0.64 | 0.71 | 1.12 | 1.6× |
| | V2-Lite | ≥0.75 | 0.41 | 0.41 | 2.05 | 1.33 | 3.09 | 1.5× |
| | V4-Flash | 0.14 | 0.14 | 0.14 | 0.50 | 0.17 | 0.57 | 1.1× |

Niyama and Medha gain the most, because most of their TBT misses disappear. Head-of-line blocking still limits vLLM, Sarathi and SPF. VELSERVE’s misses were already first-token misses, so its SLO goodput does not drop, and it stays ahead on all six pairs. Table E.2 shows what VELSERVE’s smaller iterations cost: a longer but steady stream. Its median latency is close to Medha’s and somewhat above Niyama’s, which finishes sooner by running the long iterations that break the TBT bound.

TABLE E.2: End-to-end request latency, arrival to last token, in seconds: median / P99 over completed requests (mean over seeds), and in parentheses the share of all requests (%) that meet the end-to-end deadline of Table E.1. Same runs as Figures 7 and 8; –: not run at this rate.

| Workload | Model | req/s | vLLM | Sarathi | SPF | Niyama | Medha | VELSERVE |
|---|---|---|---|---|---|---|---|---|
| Mixed | Qwen3-8B | 0.4 | 3.2 / 21 (85) | 3.6 / 22 (76) | 3.3 / 22 (80) | 3.2 / 20 (99) | 3.3 / 21 (100) | 3.3 / 21 (100) |
| Mixed | Qwen3-8B | 0.8 | 12.3 / 35 (55) | 20.4 / 39 (27) | 11.3 / 42 (51) | 11.3 / 35 (97) | 13.5 / 39 (96) | 13.0 / 38 (98) |
| Mixed | V2-Lite | 0.5 | 1.9 / 10 (90) | 5.8 / 23 (71) | 4.7 / 23 (82) | 1.9 / 11 (100) | 3.1 / 20 (100) | 2.2 / 13 (100) |
| Mixed | V2-Lite | 1 | 2.5 / 12 (89) | 10.6 / 28 (47) | 8.4 / 27 (68) | 2.9 / 16 (100) | 4.8 / 22 (97) | 3.7 / 19 (100) |
| Mixed | V4-Flash | 0.2 | 6.1 / 24 (75) | 10.9 / 31 (67) | 9.2 / 30 (78) | 4.0 / 8 (93) | 4.7 / 10 (100) | 4.6 / 9 (100) |
| Mixed | V4-Flash | 0.4 | 4.7 / 15 (80) | 12.2 / 35 (62) | 8.9 / 35 (73) | 6.3 / 31 (90) | 8.5 / 35 (100) | 7.9 / 36 (95) |
| Mooncake-sh. | Qwen3-8B | 0.4 | 3.4 / 14 (91) | 3.6 / 15 (91) | 3.7 / 15 (91) | 4.2 / 18 (97) | 4.3 / 19 (98) | 5.1 / 24 (100) |
| Mooncake-sh. | V2-Lite | 1 | – | – | – | 3.8 / 17 (99) | 4.7 / 22 (97) | 4.1 / 19 (99) |
| Mooncake-sh. | V4-Flash | 0.4 | 9.1 / 43 (78) | 12.2 / 55 (64) | 12.2 / 54 (76) | 13.3 / 42 (97) | 16.6 / 48 (76) | 17.8 / 51 (94) |

## APPENDIX F ITERATION OVERRUNS

Table F.1 extends Table II with the prediction error, or residual, of iterations that carry a prefill chunk. Niyama plans iterations longer than *S*<sub>D</sub> by design. Its cumulative deadlines let a stream that runs ahead bank slack, and Niyama spends that slack on iterations that last up to about a second. Medha never plans an overrun, but with no margin its prediction errors alone push a few percent of its iterations past *S*<sub>D</sub>. VELSERVE’s residuals stay centered near zero, and it almost never overruns. Its refit is not perfect, since rare long-context chunks remain under-predicted, but the margin absorbs them.

TABLE F.1: Iteration overruns on the same workload (Mooncake-shaped lengths, seed 0, *S*<sub>D</sub> = 150 ms). Planned: % of iterations whose predicted time exceeds *S*<sub>D</sub>. Over: % whose measured time exceeds *S*<sub>D</sub>. Residual: measured minus predicted time of iterations that carry a prefill chunk, median and P99.

| Model | System | Planned > *S*<sub>D</sub> (%) | Over *S*<sub>D</sub> (%) | Residual median | (ms) p99 |
|---|---|---|---|---|---|
| Qwen3-8B | Niyama | 1.71 | 2.15 | +1.1 | 16 |
| | Medha | 0.00 | 1.36 | +4.9 | 20 |
| | VELSERVE | 0.00 | 0.00 | +1.0 | 16 |
| V2-Lite | Niyama | 1.00 | 1.11 | +2.4 | 125 |
| | Medha | 0.00 | 1.60 | -1.2 | 25 |
| | VELSERVE | 0.00 | 0.01 | -3.2 | 16 |
| V4-Flash | Niyama | 8.37 | 12.40 | -4.5 | 5 |
| | Medha | 0.00 | 3.97 | +0.1 | 9 |
| | VELSERVE | 0.00 | 0.02 | +0.2 | 5 |

## APPENDIX G DESIGN SPACE

Figure G.1 replaces one of VELSERVE’s decisions at a time with the alternatives of Table I.

Fig. G.1: Design space: one decision varied around VELSERVE, the others held at VELSERVE’s choice (Mixed, worst-gap bound at 150 ms, two seeds pooled). (a) Margin of the token budget (§III-C, DeepSeek-V4-Flash); none and p99 are Medha’s and Niyama’s rules applied inside VELSERVE. (b) Prompt order (§III-D, DeepSeek-V4-Flash). (c) Cost estimate (§III-E): token counts or the context-aware time model; bold: VELSERVE’s choice. Bars: attainment; ticks: attainment if every TBT were 5 ms longer.

**The margin must reach past the bulk of the residuals (a).** With no margin (Medha’s rule) or the 99th percentile of the residuals (Niyama’s rule), attainment drops, while VELSERVE’s margin keeps it high at every load. A fixed margin of about twice VELSERVE’s does equally well on this model, so attainment is flat once the margin is deep enough. The difference is that VELSERVE finds such a margin from measurements, whereas a fixed value must be tuned per model and SLO. The ticks show how close each variant runs to the bound. Adding 5 ms to every TBT hurts the shallow margins badly and leaves VELSERVE unchanged.

**Long runs expose rare stalls.** Two-minute windows see few host stalls, so we also ran 10-minute runs at 0.8 req/s. With no margin, about two thirds of requests miss on TBT, and with the p99 margin about a third. VELSERVE’s misses (7.6%) all come from a single host stall that was longer than any budget could absorb, which its calibration had flagged as irreducible. This exceeds VELSERVE’s own miss target. Its deeper margin also costs a little TTFT attainment.

**Any preemptive order that knows sizes or deadlines works (b).** With VELSERVE’s budget, first-come-first-served order fails. Earliest-deadline-first, Niyama’s priority and shortest-first all do well once late requests move to the back. The order only has to keep short prompts from waiting behind long ones. The budget is what separates VELSERVE from Niyama and Medha.

**The time model matters where cost grows with context (c).** On DeepSeek-V4-Flash, token counts and the time model perform the same. On DeepSeek-V2-Lite, where a token’s cost grows with its context, token counts lower attainment at 0.75 req/s from 99% to 84% under the P99 SLO. On Qwen3-8B, they lose little at our loads.

**A measured budget beats a hand-set one.** On DeepSeek-V4-Flash, VELSERVE’s online budget settles slightly below the offline-calibrated static budget. With the offline budget, one seed loses requests to two slow iterations, while VELSERVE keeps every TBT within the bound.

## APPENDIX H MEASURED VERSUS FROZEN MARGINS

Table H.1 extends Table III with more rates and with DeepSeek-V4-Flash. On DeepSeek-V4-Flash, a frozen margin and an offline static budget both match VELSERVE. On Qwen3-8B, a frozen margin fails on TBT, whether it is set offline or carried over from another workload, because stalls under load run deeper than the offline run saw. Moved into Medha, a carried-over margin removes only part of Medha’s TBT misses, while VELSERVE’s live value removes all of them. Medha then falls behind on first tokens, through its order. The margin is thus a part that other SLO-aware schedulers can adopt, as long as it is measured on the workload being served.

TABLE H.1: SLO attainment (%, P99 TBT SLO, Mixed, seeds 0–1) with VELSERVE’s margin frozen, or moved into Medha. Table III shows the Qwen3-8B rows at three rates. “–”: not run.

| Rate (req/s) | 0.6 | 0.8 | 1.0 | 1.2 | 1.4 | 1.6 |
|---|---|---|---|---|---|---|
| *Qwen3-8B* | | | | | | |
| VELSERVE | 99.3 | 98.4 | 99.6 | 97.5 | 96.4 | 87.3 |
| margin frozen offline (9.4 ms) | 66.4 | – | 47.6 | – | 35.6 | – |
| margin frozen, from Mooncake-shaped lengths (29.3 ms) | 99.3 | – | 83.1 | – | 91.8 | – |
| Medha | 100.0 | – | 57.6 | – | 25.7 | – |
| + 29.3 ms margin (from Mooncake-shaped lengths) | 100.0 | – | 87.4 | – | 51.7 | – |
| + 48 ms margin (VELSERVE’s value on Mixed) | 100.0 | – | 92.2 | – | 59.2 | – |
| *DeepSeek-V4-Flash* | | | | | | |
| VELSERVE | 97.8 | 96.2 | 92.6 | 91.4 | 87.9 | 85.8 |
| fixed 60 ms margin | 97.8 | 96.2 | – | – | 87.0 | – |
| static budget set offline | 98.5 | 96.2 | – | – | 87.6 | – |

## APPENDIX I MOONCAKE-SHAPED LENGTHS AND THE TRACE

**Shortest-first leaves medium and long prompts late.** With Mooncake-shaped lengths on DeepSeek-V4-Flash, nearly all of VELSERVE’s misses are first tokens of medium and long prompts, which shortest-first order delays past their deadlines. Another order does not recover them. With Niyama’s priority or earliest-deadline-first in place of shortest-first, attainment stays about the same.

**Deadline promotion does not help either.** Promotion keeps shortest-first order, but first reserves, in deadline order, the smallest share of each iteration that keeps at-risk prompts on time. It matches or slightly trails VELSERVE (Table I.1) and serves no more medium or long prompts on time. Up to 1.0 req/s, every request of both versions meets its P99 TBT target, so all misses are first tokens. The margin limits how much prefill each iteration carries, and no order changes that.

TABLE I.1: DeepSeek-V4-Flash with Mooncake-shaped lengths: SLO attainment (%) pooled over three seeds.

| Rate (req/s) | 0.4 | 0.6 | 0.8 | 1.0 | 1.4 | 1.8 |
|---|---|---|---|---|---|---|
| VELSERVE | 93.7 | 89.4 | 79.8 | 76.1 | 68.0 | 60.2 |
| VELSERVE + promotion | 94.5 | 85.1 | 79.5 | 72.8 | 64.8 | 57.1 |

**Trace.** The replayed Mooncake trace (Figure 7d) pools four slices of 150 consecutive requests, chosen before any run. One of them is the slice with the longest prompts. Each slice is time-scaled to mean rates of 0.15–0.75 req/s. VELSERVE’s few TBT misses on the trace come from three shared stalls, whereas most of Niyama’s misses are TBT misses.

TABLE I.2: Per-class latency over one 40-minute window (Qwen3-8B, Mixed, 1.0 req/s, identical arrivals). TTFT percentiles count a request with no first token within the 300-s timeout as > 300 s. Slowdown: TTFT divided by the prompt’s prefill time on an idle engine. TBT p99: over all gaps of the class. SLO met: TTFT deadline and own P99 TBT ≤ 150 ms.

| Class | System | TTFT p50 | (s) p99 | Slowdown p50 | Timed out (%) | TTFT met (%) | TBT p99 (ms) | SLO met (%) |
|---|---|---|---|---|---|---|---|---|
| | vLLM | 30.6 | 107 | 706.6 | 0.0 | 19.8 | 1200 | 14.3 |
| Short (<8k) | Niyama | 0.3 | 1.2 | 7.1 | 0.0 | 97.0 | 454 | 11.8 |
| | VELSERVE | 0.2 | 0.4 | 5.3 | 0.0 | 99.8 | 126 | 99.8 |
| | vLLM | 38.2 | 115 | 34.3 | 0.0 | 17.6 | 1216 | 10.5 |
| Medium (8–32k) | Niyama | 1.8 | 214 | 1.7 | 0.4 | 90.5 | 459 | 8.8 |
| | VELSERVE | 1.7 | >300 | 1.6 | 2.9 | 91.0 | 121 | 91.0 |
| | vLLM | 39.9 | 111 | 3.7 | 0.0 | 44.5 | 1202 | 7.3 |
| Long (64k+) | Niyama | 26.6 | >300 | 2.6 | 20.0 | 61.8 | 466 | 9.1 |
| | VELSERVE | 23.3 | >300 | 2.4 | 19.1 | 66.4 | 127 | 66.4 |
| | vLLM | 33.1 | 110 | 288.8 | 0.0 | 20.5 | 1202 | 13.3 |
| All | Niyama | 0.4 | 263 | 5.9 | 1.0 | 94.2 | 456 | 11.1 |
| | VELSERVE | 0.3 | >300 | 4.6 | 1.4 | 96.6 | 125 | 96.6 |

**Per-class latency.** Table I.2 gives the numbers behind Figure 10. Under VELSERVE, short prompts wait least. Long prompts wait about as long as under Niyama, with a similar share timing out. vLLM avoids timeouts only by making every class wait over 100 s at the tail.

## APPENDIX J MULTI-TURN SERVING AND THE AGENT TRACE

This section uses the worst-gap bound. With prefix caching, a follow-up turn in a long-document session recomputes only its new tokens. A cache-blind size ranks it by its full prompt, so it waits behind fresh documents. We run the Multi-turn workload with prefix caching on for every system. We add SGLang-CA, SGLang’s shortest-prefill-first by uncached tokens [30], ported to the same vLLM build. All systems reuse a similar share of tokens from the cache. They differ in *when* they schedule the uncached work (Figure J.1).

**Cache-aware sizes keep follow-up turns fast.** Until well into overload, cache-aware VELSERVE keeps the follow-up turns’ P99 TTFT within about 1.5 s on every model. With cache-blind sizes, these turns wait behind fresh documents, and under the baselines they wait up to minutes. Cache-aware VELSERVE’s SLO goodput is 1.8–3.3× that of the strongest baseline, Medha (Table J.1). Niyama again loses on TBT, through the long iterations that its banked slack allows. On MLA, the size must be estimated in time, and forced token sizes lower attainment.

**The agent trace confirms the effect.** The Multi-turn sessions are synthetic, so we also replay the Mooncake tool-agent trace on DeepSeek-V4-Flash, whose requests share prefixes as recorded (Figure J.1, right). Cache-aware VELSERVE sustains 4.2× the SLO goodput of SGLang-CA, and Niyama and Medha are below 90% at our lowest rate. The shared prefixes here are mostly short system and tool prompts, so cache-aware sizes matter less than for long documents.

Fig. J.1: Prefix caching. Left three columns: Multi-turn sessions over a long document, mean of two seeds. Right: DeepSeek-V4-Flash replaying the Mooncake agent trace. Top: attainment under the worst-gap bound (150 ms), with 95% Wilson intervals. Bottom: P99 TTFT of follow-up turns (log scale); right: share of prefix-reusing requests that meet their TTFT deadline.

TABLE J.1: SLO goodput with prefix caching at ≥ 90% attainment (Multi-turn: sessions/s; agent trace, last two rows: req/s), and cache-aware VELSERVE’s ratio over the strongest baseline (vLLM, Niyama, Medha, SGLang-CA = SGL-CA). Strict: the worst-gap bound of 150 ms used in the text; Relaxed: a looser TBT bound. n/a: not run.

| Model | SLO | vLLM | Niyama | Medha | SGL-CA | blind | CA | CA-tok. | ×best |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | Strict | 0.036 | 0.036 | 0.055 | 0.047 | 0.060 | 0.184 | 0.161 | 3.3× |
| (GQA) | Relaxed | 0.036 | 0.037 | 0.084 | 0.047 | 0.093 | 0.184 | 0.161 | 2.2× |
| V2-Lite | Strict | 0.051 | <0.048 | 0.105 | 0.053 | 0.093 | 0.276 | 0.070 | 2.6× |
| (MLA) | Relaxed | 0.052 | 0.051 | 0.111 | 0.053 | 0.150 | 0.382 | 0.070 | 3.4× |
| V4-Flash | Strict | <0.03 | <0.03 | 0.062 | 0.037 | ≥0.130 | 0.112 | n/a | 1.8× |
| (CSA/HCA) | Relaxed | <0.03 | 0.031 | 0.079 | 0.037 | ≥0.130 | ≥0.130 | n/a | ≥1.6× |
| V4-Flash | Strict | n/a | <0.3 | <0.3 | 0.307 | 0.821 | 1.295 | n/a | 4.2× |
| (agent) | Relaxed | n/a | <0.3 | 0.524 | 0.307 | 1.182 | 1.295 | n/a | 2.5× |

## APPENDIX K DISAGGREGATED SERVING

**Setup.** One node has eight RTX PRO 6000 GPUs connected over PCIe. Prefill and decode each run on four of them, as data-parallel ranks with expert parallelism, following vLLM’s single-node P/D recipe for DeepSeek-V4-Flash. KV caches move over NIXL, and a router assigns requests round-robin. Every scheduler gets the same prefill step limit (Table K.2). Each system starts on fresh servers, warms up on other rows of the trace, and then serves the same 1,200 consecutive Mooncake requests over 20 minutes, at a mean of 1 req/s. Niyama is our version (Appendix L-B), which attained slightly more than a port of the authors’ code in an offline replay.

**Why a join stalls every rank.** A joining request arrives with its prompt’s KV cache, but its last prompt token must still be processed. The join step therefore mixes a prompt token with the decodes, and it cannot replay the decode-only CUDA graph. It launches about 60 times as many kernels, so the host’s launch rate sets its length, whatever the batch size and however many requests join. Expert parallelism then spreads the stall. The ranks agree on one execution mode per step so that their collectives match, and the collectives in every MoE layer hold each rank to the slowest one. A join on one rank therefore slows all four. The gate does not depend on this profile, because it measures the join cost online.

**The epoch period follows from the SLO.** Each opening of the gate stalls every stream once. A request with *n* output tokens may have *k*(*n*) late gaps under its P99 target, and it decodes for about *n t*<sub>d</sub> seconds. It therefore meets its target if it sees at most one opening every *n t*<sub>d</sub>/*k*(*n*) seconds. VELSERVE sets the epoch period *T* to the median of this value over recent requests, so no output length is predicted. It rounds the median up on a grid of powers of two, which keeps ranks aligned even when their estimates differ. Rounding up errs toward fewer stalls, at the cost of a longer wait for the first token. The gate stays off whenever a join fits within *S*<sub>D</sub>.

**Urgent openings protect first tokens.** Holding a request spends its TTFT slack, so each request carries its TTFT deadline from the prefill instance to the decode ranks. When a rank’s most urgent ready request cannot wait for the next epoch, the rank opens early. Every rank with ready requests joins that opening, since all ranks pay the stall anyway. About half of all stalls come from such openings, which trade TBT for first tokens.

**The prefill instance keeps shortest-first order.** No decode shares the prefill GPUs, so there is no TBT to protect there and no reason to shrink prefill steps. The prefill instance serves the shortest prompt first and moves requests that will miss anyway to the back, as in colocated serving. The same plugin runs on both instances.

**The gate explains the gain.** After the main run, we replayed the first 300 requests twice on the same servers, with the gate off and then on. With the gate off, VELSERVE performs like vLLM and Niyama on the same requests, so its prefill order contributes little (Table K.1, ablation rows). This is a single pair of windows, so it gives no run-to-run variance.

**Sensitivity.** VELSERVE’s lead holds while the TBT bound is shorter than a join, up to about 165 ms. Once the bound exceeds every join, attainment equals TTFT attainment, and the gate should be off. VELSERVE also leads under the worst-gap bound and at TTFT SLO scales from 2 to 4, and trails vLLM slightly at 1.5. Answers of every length gain, and long answers see about half as many stalls as under the baselines. The TTFT cost falls on short prompts, which meet their deadline somewhat less often.

**Scope.** These results come from one node, one split of four prefill and four decode GPUs, one model, one engine and one trace.

TABLE K.1: Disaggregated serving of DeepSeek-V4-Flash (§IV-E). Attainment: share of requests that meet the SLO, the P99 TBT target (≤ 150 ms) and the TTFT deadline. Latency percentiles are over requests; TPOT is a request’s mean time per output token after the first. Gaps: share of all token gaps longer than *S*<sub>D</sub>. Italic rows give the change relative to the row named, 100(*x*/*x*<sub>ref</sub> − 1): higher is better for attainment, lower for latency and gaps. The ablation ran in a separate window, so compare its rows only with each other.

| System | SLO | TBT | TTFT | TTFT P50 | TTFT P90 | TTFT P99 | TTLT P50 | TTLT P90 | TTLT P99 | TPOT P50 | TPOT P90 | TPOT P99 | Gaps > *S*<sub>D</sub> (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| *20 minutes, 1,200 requests* | | | | | | | | | | | | | |
| vLLM | 15.6 | 19.6 | 74.6 | 2.38 | 7.35 | 17.57 | 14.6 | 25.5 | 44.4 | 33.7 | 40.7 | 60.9 | 3.25 |
| Niyama | 14.8 | 18.6 | 78.9 | 2.30 | 5.62 | 18.57 | 14.6 | 25.5 | 43.7 | 34.2 | 41.5 | 64.4 | 3.36 |
| VELSERVE | 35.1 | 45.3 | 75.1 | 3.25 | 7.10 | 19.83 | 14.2 | 24.2 | 42.4 | 30.4 | 36.1 | 40.5 | 1.57 |
| *vs. vLLM* | *+125%* | *+131%* | *+1%* | *+37%* | *−3%* | *+13%* | *−2%* | *−5%* | *−5%* | *−10%* | *−11%* | *−34%* | *−52%* |
| *vs. Niyama* | *+137%* | *+144%* | *−5%* | *+41%* | *+26%* | *+7%* | *−2%* | *−5%* | *−3%* | *−11%* | *−13%* | *−37%* | *−53%* |
| *Gate ablation, 300 requests on warm VELSERVE servers* | | | | | | | | | | | | | |
| gate off | 14.7 | 20.0 | 75.3 | 2.57 | 5.84 | 21.55 | 14.4 | 24.5 | 44.0 | 32.5 | 39.8 | 51.0 | 3.15 |
| gate on | 44.7 | 59.7 | 71.7 | 3.64 | 7.34 | 18.44 | 14.1 | 24.0 | 45.1 | 28.7 | 36.0 | 38.4 | 1.33 |
| *on vs. off* | *+205%* | *+198%* | *−5%* | *+42%* | *+26%* | *−14%* | *−2%* | *−2%* | *+3%* | *−12%* | *−10%* | *−25%* | *−58%* |

TABLE K.2: Parameters of the disaggregated extension and how each is set.

| Parameter | Value here | Set by |
|---|---|---|
| Epoch period *T* | 4 s | median of *n t*<sub>d</sub>/max(*k*(*n*), 1) (2.15 s), rounded up on a 0.5 · 2<sup>*j*</sup> s grid |
| Cap on *T* | 4 s | hand; did not bind |
| Gate off | join ≤ *S*<sub>D</sub> − 2 ms | join cost measured online (181–183 ms) |
| Opening window | 0.15 s | fixed |
| Urgent sub-epoch | 0.5 s | fixed |
| Urgent slack | 0.25 s (rescue: 0.05 s) | fixed |
| Prefill step | 8 sequences, 6,144 tokens | hand; same for every scheduler |

## APPENDIX L BASELINES

All systems run on the same vLLM build and flags, and all capture CUDA graphs for iterations of up to 2304 tokens. vLLM’s default captures only up to 512 tokens, which would leave larger iterations without a graph and distort any comparison of budgets. For Sarathi-Serve and Niyama, we also ran the authors’ code. It attained less than our versions under our SLO (Appendix L-D), so the paper compares against ours.

### A. Sarathi-Serve

Sarathi-Serve [2], [3] fills each iteration with every running decode plus prefill chunks, oldest request first, up to a fixed token budget profiled offline. vLLM’s chunked prefill already works this way, so our Sarathi is vLLM with a static budget sized from our cost measurements. We pick the largest budget that keeps a full iteration at the longest context within 150 ms, including the measured tail of host delays. This gives 640 tokens on DeepSeek-V4-Flash and 336 on Qwen3-8B. On DeepSeek-V2-Lite, no budget meets 150 ms at 123k-token contexts, so it gets the 200-ms budget of 592 tokens. Sarathi-Serve’s own profiling rule gives a larger budget on Qwen3-8B, which attains about the same. Larger budgets do not rescue Sarathi either, because it serves prompts oldest first.

**Authors’ code.** We ran the official repository on Qwen3-8B with the same budget and target. We added Qwen3 through its Llama code path and upgraded FlashInfer, whose pinned version no longer installs. It fails the same way as our version, on first tokens with no TBT over 150 ms. Its engine is slower per iteration, though, so more first tokens are late (Table L.1). The policy is reproduced, and the paper runs it on the faster engine.

### B. Niyama

Niyama [17] schedules to deadlines instead of a fixed budget. It sizes each iteration’s prefill to the slack of the most urgent running decode, and orders prompts by a mix of earliest deadline and least remaining work. It moves requests that will miss anyway to the back, and preempts prefills at chunk boundaries. Its decode deadlines are cumulative: token *n* is due at the TTFT plus *n* TBTs. This sets a token rate rather than bounding each gap.

Our version is a vLLM plugin that keeps all four parts. It differs from the paper as follows.

- It splits each iteration’s prefill budget across several prompts instead of one, which leaves less of the budget unused.
- It predicts iteration time with a context-aware linear model fit on the same hardware, instead of a random forest trained on simulator profiles.
- It subtracts a margin, the 99th percentile of its prediction error measured on static-budget runs. The paper states no margin, and Table I marks it as our addition.
- It moves a request to the back as soon as its deadline becomes unreachable, and it does not check whether a preempted prefill can still meet its own deadline.

A small sweep of the priority weight showed no effect, so we use 1.

**Authors’ code.** We ran Niyama’s release on Qwen3-8B with our SLO in place of theirs and every request in its interactive class. We also re-fitted its latency predictor on this engine with the release’s own tool. The release misses mainly on TBT, with worst gaps of hundreds of milliseconds, and the re-fitted predictor changes nothing. The cause is the cumulative deadlines. Its decodes run far ahead of one token per 150 ms and bank slack. When a chunk is sized, the most urgent decode usually has far more than *S*<sub>D</sub> of slack, so Niyama plans iterations past *S*<sub>D</sub> by design, and no predictor can fix this. Our version keeps the same deadlines and attains more than the release (Table L.1).

### C. Medha

Medha [4] orders prefills by least relative slack, the time left before a request’s deadline divided by its remaining work, and preempts them at chunk boundaries. Each iteration takes every decode and adds prefill chunks while the predicted iteration time stays below a target. Long prefills leave part of the target to short ones. We implemented its single-replica scheduler ourselves and set the choices that the paper leaves open as follows.

- The iteration-time target is *S*<sub>D</sub>, with no margin, and the deadline is our TTFT deadline.
- A prompt is long above 8k tokens, and a long prefill gives up at most 40% of the iteration, following the paper’s examples.
- Only long prefills give up part of the iteration. Applied to every prefill, the rule would cap nearly every iteration at 60% of the target under our deadlines.
- The predictor is our most accurate offline cost model, which errs by a few milliseconds at the 150-ms target.

We enforce each planned chunk exactly through vLLM’s per-request chunk limit.

### D. Comparison with the Official Artifacts

Table L.1 compares the authors’ Sarathi-Serve and Niyama with our versions on Qwen3-8B under the worst-gap bound. Our versions attain more at both loads. This is a limited check, with one seed and no iteration-by-iteration comparison of scheduling decisions.

TABLE L.1: Official artifacts versus our versions: Qwen3-8B, Mixed, seed 0. Attainment under the worst-gap bound at 150/200/300 ms; misses at 150 ms split into TTFT only, TBT only and both.

| req/s | System | 150 | 200 | 300 | Misses | worst | TBT p99 (ms) |
|---|---|---|---|---|---|---|---|
| 0.2 | Sarathi-Serve, official | 0.96 | 0.96 | 0.96 | 1/0/0 | | 40 |
| | Sarathi, ours | 1.00 | 1.00 | 1.00 | 0/0/0 | | 31 |
| | Niyama, official (tuned) | 0.69 | 0.88 | 1.00 | 0/8/0 | | 273 |
| | Niyama, ours | 0.81 | 0.81 | 0.85 | 0/5/0 | | 494 |
| 0.6 | Sarathi-Serve, official | 0.56 | 0.56 | 0.56 | 27/0/0 | | 144 |
| | Sarathi, ours | 0.77 | 0.77 | 0.77 | 14/0/0 | | 85 |
| | Niyama, official (tuned) | 0.35 | 0.39 | 0.73 | 0/40/0 | | 652 |
| | Niyama, ours | 0.61 | 0.68 | 0.73 | 1/20/3 | | 739 |
