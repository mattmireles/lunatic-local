# Utility-Driven Speculative Decoding for Mixture-of-Experts

> **Paper metadata**
>
> - **Authors:** Anish Saxena, Po-An Tsai, Hritvik Taneja, Aamer Jaleel, Moinuddin Qureshi
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2025-06-17
> - **Identifier:** arXiv:2506.20675v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2506.20675v1)
> - **Ingest source:** `README/Papers/pdfs/utility-driven-speculative-decoding-for-mixture-of-experts.pdf` ([PDF](https://arxiv.org/pdf/2506.20675))
> - **Source SHA-256:** `b203b1712c384193e43a78f448b878e1150283fad4021e1b693679090bf85f4a`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [Routing the Speculation: Expert-Activation Footprint as a Missing Dimension in MoE Speculative Decoding](./routing-the-speculation-expert-activation-footprint-as-a-missing-dimension-in-moe.md) — Count the union of activated experts when widening a batch or tree.
- [MoE-Spec: Expert Budgeting for Efficient Speculative Decoding](./moe-spec-expert-budgeting-for-efficient-speculative-decoding.md) — Count the union of activated experts when widening a batch or tree.
- **Papers:** [AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding](./acceptmoe-commitment-weighted-self-sizing-verifier-expert-sets-for-efficient-moe.md) — cites this paper (arXiv:2506.20675)
- **Papers:** [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — cites this paper (arXiv:2506.20675)
- **Papers:** [Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding](./making-every-verified-token-count-adaptive-verification-for-moe-speculative-decoding.md) — cites this paper (arXiv:2506.20675)
- **Papers:** [Speculative Decoding for Mixture-of-Experts Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length](./speculative-decoding-for-mixture-of-experts-models-expert-bytes-kernel-bandwidth.md) — cites this paper (arXiv:2506.20675)
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Recurrent Drafter for Fast Speculative Decoding in Large Language Models](./recurrent-drafter-for-fast-speculative-decoding-in-large-language-models.md) — cited in references (arXiv:2403.09919)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (arXiv:2406.16858)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput](./turbospec-closed-loop-speculation-control-system-for-optimizing-llm-serving-goodput.md) — cited in references (arXiv:2406.14066)

---

# Utility-Driven Speculative Decoding for Mixture-of-Experts

Anish Saxena  
asaxena317@gatech.edu  
Georgia Tech, USA

Po-An Tsai  
poant@nvidia.com  
NVIDIA Research, USA

Hritvik Taneja  
htaneja3@gatech.edu  
Georgia Tech, USA

Aamer Jaleel  
ajaleel@nvidia.com  
NVIDIA Research, USA

Moinuddin Qureshi  
moin@gatech.edu  
Georgia Tech, USA

## ABSTRACT

The GPU memory bandwidth is the primary bottleneck in low-latency Large Language Model (LLM) inference. Speculative decoding leverages the underused GPU compute by employing a lightweight *drafter* to propose $K$ tokens, which the LLM *verifies* in parallel, increasing the token throughput. Conventional *dense* LLMs fetch *all* model weights on each iteration, so there is no latency overhead due to speculation. The emerging Mixture of Experts (MoE) architecture activates only a subset of weights per token, significantly reducing data movement. However, we show that speculation is ineffective for MoEs: draft tokens collectively activate more weights, increasing data movement and verification time by 2–3x. When token throughput gains fail to offset verification overhead, speculation causes severe slowdowns–up to 1.5x–rendering it infeasible. Even when beneficial, the optimal length $K$ depends on both the task and the model, and can vary dynamically between requests and iterations. Consequently, despite widespread adoption in dense LLMs, speculation remains unusable in leading MoEs.

We present Cascade, a utility-driven framework that selectively enables speculation to prevent slowdown and dynamically tunes $K$ to accelerate MoE serving. It uses a lightweight metric–*speculation utility*–defined as the ratio of token gains to verification cost. We observe utility exhibits iteration-level locality, allowing periodic decisions through brief *test* and prolonged *set* phases. For each request, Cascade disables speculation if utility falls below one during testing. When the utility exceeds one, Cascade tests several $K$-values and selects the utility-maximizing $K$ for the set phase. We implement Cascade in vLLM and evaluate it on five popular MoEs with code, math, extraction, and mixed workloads representative of real-world serving. Cascade limits slowdown to 5% (compared to 1.5x) and improves throughput by 7–14% compared to static $K$-values, making speculative decoding practical for MoEs.

## 1 INTRODUCTION

Large language model (LLM) inference and training dominate compute cycles, and reducing compute and data-movement overheads without sacrificing quality is a key challenge. Mixture-of-Experts (MoE) [39], a state-of-the-art LLM architecture, reduces data movement by sparsely activating a subset of parameters per token, enabling high-quality outputs at a fraction of the cost compared to dense models. Moreover, only the *active* subset of model parameters are fetched for a token Therefore, MoEs are suitable for low-latency serving where GPU memory bandwidth is the primary bottleneck. Leading LLMs, including Llama-4[35], GPT-4 [2, 3], Gemini-1.5 [18], and DeepSeek R1 [20], leverage MoE architectures to scale effectively while maintaining state-of-the-art performance.

LLM inference for a request comprises a *prefill* phase to process input tokens and *decode* phase to generate output tokens *autoregressively*. The compute intensity of prefill phase is high as all prompt tokens of the request are processed in parallel. In contrast, each decoding step requires fetching the billions of *active* model parameters to process the next output token. As the typical output length is hundreds of tokens, decoding time dominates the end-to-end latency of inference. Moreover, in single-batch serving, which is the focus of this work, the compute units are underutilized, and the execution time of each decoding step is governed by data movement to fetch the model parameters. As a result, LLM inference is highly memory bandwidth bound owing to high data-movement costs.

Speculative decoding [8, 27] accelerates LLM serving by leveraging underutilized GPU compute to emit multiple tokens per decoding step. A lightweight *drafter* generates $K$ draft tokens before each iteration of the *target* model, which verifies the tokens in parallel. With accurate drafts, the effect token rate (ETR) increases. Drafters run 50x–100x faster than the target model and incur minimal overhead. The memory bandwidth bottlenecks verification latency, which remains unchanged in *dense* LLMs that load all model weights every iteration. As Figure 1-(a) shows, speculation [6, 27, 29] increases ETR *without increasing memory pressure*, improving performance. In our evaluations with LLaMA-3-8B [19], speculation [38] provides consistent speedup of 1.4-1.8x.

In this work, we show that speculation is *not* a feasible solution for MoEs. Speculation is effective because the time to verify draft tokens remains unchanged compared to decoding a single token, making even marginal improvements in ETR beneficial. However, in MoEs, each token independently selects a subset of experts, leading to higher data movement due to speculation. For example, in Mixtral [25], a single token activates only 2 out of 8 experts for each layer. With three draft tokens, up to 6 experts may be activated, leading to a 3x increase in data movement to fetch the experts. Speculation will not be beneficial unless ETR improves by more than 3x. As Figure 1-(b) illustrates, we find that the verification overhead is often greater than the improvement in ETR.

Consider Figure 1-(c), where we show the performance of Mixtral [25] MoE across speculation lengths $K \in 1, 2, 3$ on tasks such as code, math, natural language extraction, and mixed workloads that reflect the heterogeneity of real-world serving. We find that *every* workload experiences slowdown for at least one $K$, and three (math, extract, math+extract) suffer slowdown across *all* $K$-values. Notably, a $K$-value that performs well for one task can induce severe degradation on others–up to 1.5x in our evaluation. These results underscore a key limitation: profiling an optimal static-$K$ per task is ineffective under realistic, mixed-request serving scenarios.

**Figure 1:** (a) Speculation in dense LLMs incurs no added memory traffic (b) Speculation in MoEs increases data-movement during verification by 2x-3x (c) Performance of static-$K$ N-gram speculation in Mixtral (up to 1.5x slowdown) (d) Cascade: (1) continuous monitoring via test-and-set, (2) adaptive backs off to minimize test cost, and (3) hill-climbing to find utility-maximizing $K$.

*The Problem:* Speculation–a latency-reducing technique–is typically *always-on* due to low overheads, but doing so incurs unacceptable slowdown with MoEs, rendering it unusable for leading LLMs.

Ideally, when speculation is detrimental, we want to predict the *no-speculation* state to disable it dynamically. Prior schemes tune $K$ for dense models [4, 32, 34, 48] by leveraging the drafter's probability distribution. However, these schemes maximize ETR without being cost-aware, requiring the generation and verification of at least one draft token. Thus, such schemes cannot turn off speculation altogether. As Figure 1 illustrates, even a conservative $K=1$ can incur a performance loss exceeding 25% (for the math task), limiting their appeal. Moreover, the drafter's ETR is variable due to inherent token prediction difficulty. The verification costs also fluctuate, partly from changing temporal affinity between successive tokens and experts [22, 24]. Consequently, the optimal $K$ depends on the task, model architecture, and varies even between requests and iterations within the same task [34].

*Our Goal:* We want to develop a lightweight scheme that adaptively disables speculation if necessary and when it is beneficial, tunes $K$ dynamically to maximize speculation efficacy for MoEs.

In this paper, we present Cascade, a utility-driven speculative decoding framework, which selectively applies speculation to accelerate MoE serving. We introduce a simple heuristic, the *utility of speculation*, defined as the ratio of benefits of speculation–improvement in ETR–to its costs–the verification overhead. For example, if speculation improves the ETR by 1.5x but increases verification time by 2x, the utility is 0.75. We show that utility robustly predicts speculation performance and provides a simple knob to turn-off speculation (when utility is less than one). Moreover, we prove that maximizing utility directly minimizes the average time per output token (TPOT), a key performance metric. For each request, Cascade tracks recent speculation costs and benefits, computes runtime utility, and selects utility-maximizing $K$ (including $K=0$) to improve future utility of speculation. As Figure 1-(d) shows, our utility analysis provides three key insights guiding our design.

*Test-and-Set to Maximize Utility.* We observe that utility, though dynamic, exhibits temporal locality across short iteration intervals. Therefore, we employ a *test-and-set* policy to monitor utility and tune $K$ periodically. In the test phase, we evaluate up to four distinct $K$-values for four iterations each and measure their utility. The test phase is sized to explore multiple $K$-values while efficiently obtaining reliable utility estimates. Next, we select the $K$ value that maximizes utility for the subsequent set phase, which spans 16 iterations. When the test-phase utility is below one, even at the minimal $K=1$, we disable speculation during the set phase to prevent performance degradation. Our test-and-set interval is short (32 iterations), allowing rapid adaptation to changes in utility.

*Adaptive Back-off to Minimize Testing Cost.* We observe that requests experience phases of high and low utility, with some initially exhibiting low utility that improves later in the generation process. Thus, periodic testing is essential to avoid making decisions on speculation for the request's lifetime. However, even when speculation is disabled during the set phase, testing costs can be substantial. For example, if the current utility is 0.5 (or 2x slowdown), using 4 out of 20 iterations for testing would incur a 20% slowdown. To mitigate this overhead, we amortize testing costs by doubling the set-phase duration whenever we switch to the $K=0$ state. During subsequent test phases, we continue exploring various $K$ values to capture opportunities to speculate effectively. Adaptively backing off reduces Cascade's worst-case slowdown from 14% to just 5%.

*Hill-Climbing to Find Utility-Maximizing $K$.* We must carefully select the $K$-values during the testing phase, since suboptimal choices can degrade performance or even induce slowdown. We observe that the *direction* of change in utility provides clues to choosing the utility-maximizing $K$ (or best-$K$). For instance, if utility decreases by increasing $K$, the costs of verifying more tokens likely dominate the benefits of improved ETR, and we should backtrack to a lower $K$. Therefore, we employ a hill-climbing scheme that uses recent $K$ and utility trends to guide $K$ selection during testing, and adopts the best-$K$ found for the subsequent set phase. While profiling static-$K$ for each task is impractical owing to mixed request streams, Cascade matches or exceeds the best static-$K$ across all evaluated tasks, achieving up to 14% average performance gain for Mixtral.

We implement Cascade on the vLLM serving framework [26] and evaluate on 5 popular MoEs and 7 tasks, including mixed requests. Cascade provides performance improvement of 20% on average (compared to a non-speculative baseline) when speculation is beneficial, and incurs minimal slowdown of at-most 5% if speculation is ineffective, thereby making speculation practical for MoEs.

In summary, this paper makes the following contributions:

- We show that unlike dense models, speculation is not practical for MoEs due to higher data-movement in verification.

- We find that speculation utility is a robust predictor of speculation performance, and an effective guiding metric.

- We present, Cascade, a utility-driven speculation framework to dynamically disable speculation if it is detrimental.

- We limit worst-case slowdown of speculation to just 5%, compared to prohibitive 54% loss in static-K schemes.

- We propose a hill-climbing search to find utility-maximizing $K$ adaptively, outperforming static-$K$ schemes by 7-14%.

## 2 BACKGROUND AND MOTIVATION

### 2.1 LLM Architectures: Dense versus MoE

Large Language Models (LLMs) [5] excel in a wide range of tasks, including math, code, and even multi-model queries [2]. An LLM consists of multiple transformer blocks [45], each composed of self-attention and feedforward layers that dominate execution time. Inference proceeds in two phases: prefill, which processes input tokens in parallel to generate the first output token, and decode, which generates output tokens autoregressively. Decode often requires hundreds of steps for long outputs and dominates latency. Each decode step fetches billions of active parameters from GPU memory, making it memory bandwidth-bound. In conventional dense LLMs, even a single token activates *all* model weights (Figure 2-left). As model size grows, this data movement imposes severe bandwidth and capacity bottlenecks on low-latency serving.

**Figure 2:** Unlike dense models, MoEs activate only a subset of the model, significantly reducing the data-movement.

**Mixture-of-Experts.** The sparse Mixture-of-Experts (MoE) architecture improves compute efficiency during both training and serving by activating only a small portion of the model per token. Each transformer block includes multiple feedforward *experts*, and a lightweight *router*—a small gating network—selects a few experts to process each token. Recent publicly available MoE models match or exceed dense model quality, and commercial LLMs such as GPT-4, LLaMA-4, DeepSeek R1, and Gemini 1.5 use MoE architectures [3, 13, 16, 25, 35, 42–44]. MoEs reduce data movement significantly by fetching only the selected experts. For example, in Figure 2-right, the router activates only 2 out of 8 experts.

### 2.2 Speculative Decoding

**Speculative Decoding.** Speculative decoding[27] improves LLM inference throughput by emitting multiple tokens per decoding step, significantly reducing time per output token (TPOT), a key performance metric. A lightweight *drafter*–10x–100x faster than the target model–generates $K$ draft tokens. The main *target* model then *verifies* the next-token prediction from the previous decoding step and the draft tokens in a single step. Finally, a rejection sampler accepts or rejects the draft tokens. Although verification requires additional compute, its latency remains unchanged due to the memory-bound nature of LLM inference. Speculation yields up to $K$+1 tokens per iteration, since the system always emits at least one token. Drafters span a wide spectrum, from n-gram matching methods[38] to learned models like EAGLE [29], which autoregressively predict future hidden states.

**Figure 3:** Speculation improves TPOT without increasing memory pressure in dense models. In MoEs, speculation incurs additional data-movement as more experts are activated.

Speculative decoding exploits underutilized compute during decoding *without increasing memory bandwidth pressure*. This strategy works well for dense models, which fetch all model parameters at each iteration regardless of the number of tokens processed. In MoEs, each token only activates a subset of experts. However, during verification, speculative tokens may trigger different expert subsets, collectively activating a larger fraction of the model. As a result, speculation increases data movement in MoEs, as shown in Figure 3. Since execution latency is governed by the time to fetch active parameters from GPU memory, the increased activation increases memory bandwidth pressure. If the resulting gains in output tokens fail to offset the added cost, speculation degrades performance–a behavior we analyze next.

### 2.3 The Effectiveness of Speculation

The primary benefit of speculation is a higher effective token rate (ETR)—the average number of tokens the target model emits per iteration, which improves TPOT (time per output token). Figure 4-top shows ETR and TPOT improvements for n-gram speculation on the dense LLaMA-3-8B model (green), with speculation lengths $K \in [1, 7]$ (evaluation details in Section 3). As $K$ increases, ETR rises by 1.5x-2x, yielding a TPOT speedup of 1.4x–1.8x at $K=7$. The *cost* of speculation is three-fold:

- (1) Drafting-overhead: the time required to generate speculative tokens by the draft model.

- (2) Verification-overhead: the additional time to verify the speculative tokens by the target model.

- (3) Rejection sampling-overhead: the time required to accept or reject the speculative tokens.

A central premise of speculative decoding is that its overheads remain low. Fig. 4-bottom breaks down iteration time into its major components. Across all configurations, speculation adds only 5%–10% overhead, primarily from rejection sampling and drafting. The verification overhead is negligible (maximum of 3%) since dense models fetch all weights regardless of token count, keeping execution time unchanged. Because speculation incurs minimal cost, even modest ETR gains yield performance benefits. Consequently, systems typically keep speculation *always-on*.

**Figure 4:** Top: TPOT and ETR speedup with n-gram speculation on dense LLAMA-3 (left, green) and Mixtral MoE (right, red) models. Bottom: Speculation iteration time breakdown. In dense model, speculation overhead is low at 5-10%. However, speculation imposes significant overheads of 1.5x-3x for MoE, and several scenarios exhibit drastic TPOT slowdown of upto 2x.

**Speculation with MoEs.** Fig. 4-top (red) shows the TPOT and ETR improvements from n-gram speculation on the Mixtral 8x7B MoE [25]. Like dense models, Mixtral achieves substantial ETR gains of 1.6x–3.2x at $K$=7 across tasks. However, TPOT speedup often fails to track ETR improvement. For example, despite a 3.2x increase in ETR for code, the TPOT speedup is only 1.4x. This mismatch makes speculative performance in MoEs unpredictable. More concerning, two tasks–math and extraction–suffer slowdowns for *all* speculation lengths. Unlike dense models, where speculation consistently improves latency (Fig. 4-green), MoEs can experience severe performance degradation under speculation.

Fig. 4-bottom shows the iteration time breakdown for Mixtral under speculation. Rejection sampling and drafting remain inexpensive, incurring only 1–2% overhead. However, verification incurs a much higher cost in MoEs. As speculation length increases, verification overhead increases due to greater data movement. Unlike dense models, this overhead is not constant and varies by task, reaching 3x for math, 2.3x for code, and 2.6x for extraction at $K$=7.

**Takeaway:** *MoEs break the key assumption in speculative decoding that the verification overhead–the cost of verifying speculative tokens compared to decoding a single token–is negligible.*

### 2.4 The Increase in Activated Experts

During verification, attention accounts for only 8% of baseline latency, and its cost remains stable across speculation lengths. In contrast, expert-layer latency grows with $K$-value as the router activates more experts. For example, at $K$=7, Mixtral processes eight tokens per step and selects two experts per token. Assuming uniform random selection of experts by the router, this leads to over seven unique expert activations, on average, a 3.5x increase in data movement, based on a bucket-and-balls analysis. In practice, the increase is lower due to *expert affinity* [22, 24]; consecutive tokens often reuse experts, improving reuse beyond random chance. For instance, the math task in Fig. 4 shows only a 3x overhead at $K$=7. Although verification cost varies across tasks and depends on affinity, reducing $K$ consistently lowers overhead.

### 2.5 Speculation Dependence on Model and Task

Effective speculation in MoEs is challenging because the costs and benefits of speculation and the resulting TPOT speedup vary with model architecture and request stream. To illustrate, Fig. 5 shows TPOT improvements for $K \in 1, 2, 3$ across five popular MoE models and diverse workloads. We note that higher $K$ values do not appreciably improve performance due to rising verification costs. In addition to standard tasks like code and math, we evaluate mixed workloads, where a single model concurrently serves heterogeneous requests (e.g., code+math), a common scenario in real-world deployments. Evaluation methodology details are available in §3.

We make two key observations. **First**, no speculation length improves performance across all tasks for any model we evaluated. For example, Mixtral at $K$=3 delivers a 39% speedup on code but incurs a 54% slowdown on math. When serving a mixed workload (50% math, 50% code), the performance gain drops to 13%. This variability renders static-$K$ profiling ineffective in real-world serving scenarios with heterogeneous requests. **Second**, disabling speculation ($K$=0) is optimal for some model–task pairs. Phi MoE [1], for instance, incurs 10% slowdown on math at $K$=1. Although extraction tasks benefit from up to 20% speedup at $K$=3, a math+extraction mix sees no improvement at any static $K$. As a result, even adaptive-$K$ schemes must include no speculation as a viable choice.

### 2.6 Limitations of Prior Works

To maximize speculation efficacy and avoid slowdown, systems must adapt the $K$-value based on incoming requests. Prior work on dense models [4, 34, 48] improves TPOT by dynamically tuning $K$, using the drafter's output probabilities to guide their decisions. However, these approaches are incompatible with model-free drafters like n-gram speculation, which lack the drafter's probability distribution. More critically, such schemes maximize ETR and cannot anticipate when *no speculation* ($K$=0) is optimal. Even if they decide to stop speculating after one draft token, we would not know whether to verify the generated draft token. In MoEs, even a conservative ($K$=1) can introduce unacceptable overheads; for example, Mixtral incurs a 25% slowdown on the math task (Fig. 5). Thus, current dynamic-$K$ policies are infeasible for MoEs.

**Figure 5:** TPOT improvement across popular MoE models for different same-request and mixed-request tasks at varying speculation lengths. For a given model, the same $K$-value provides speedup in some tasks while incurring performance loss in others, making selection of $K$ difficult. Overall, speculation largely remains ineffective for most MoEs.

### 2.7 Variation of ETR and Speculation Cost

To navigate the cost-benefit tradeoff of speculation at runtime, we observe that both ETR and speculation cost, while variable across tasks, requests, and iterations, exhibit temporal locality over short iteration intervals. To illustrate, Fig. 6 plots ETR and cost variation (averaged over 16 iterations) for five extraction queries served by the Phi MoE at static $K$=3. Despite occasional phase shifts, recent ETR and cost information reliably predict near-future trends. For example, beyond the 10th window on the yellow curve, the ETR gain exceeds the cost, making speculation effective.

Our design exploits the temporal locality of ETR and speculation cost to adjust $K$ dynamically at the iteration level. We introduce a unified metric, the *utility* of speculation, that captures both the cost and the benefit of speculation. We show in §4 that utility reliably predicts speculation performance, and maximizing it directly minimizes TPOT, making it suitable to guide $K$-value selection.

**Figure 6:** Iteration-level variation of ETR and speculation cost for Phi MoE serving extraction requests (23% TPOT speedup).

### 2.8 Goal of the Paper

The goal of this work is to maximize the efficacy of speculation for low-latency MoE inference in real-world serving scenarios. To do so, the solution must adapt to heterogeneous request streams and generalize across speculation techniques, MoE architectures, and hardware platforms. To this end, we introduce a utility-driven speculation management framework that dynamically tunes $K$ and disables speculation when it is detrimental, making speculation both practical and effective for MoE serving.

## 3 EXPERIMENTAL SETUP

**Serving Framework.** We evaluate on the vLLM serving framework and implement our solution using Python and PyTorch operators.

**Table 1:** MoE models evaluated in this work.

| MoE Model | Hidden, Layers | Active/ Total P | Total Exps. | Top-K Exps. | Shared Exps. |
|---|---|---|---|---|---|
| Mixtral FP8 | 4K, 32 | 13B/ 47B | 8 | 2 | 0 |
| Phi-3.5 FP8 | 4K, 32 | 6.6B/ 42B | 16 | 2 | 0 |
| OLMoE FP8 | 2K, 16 | 1B/ 7B | 64 | 8 | 0 |
| DeepSeekV1 FP16 | 2K, 28 | 2.8B/ 16.4B | 66 | 6 | 2 |
| Qwen-1.5 FP16 | 2K, 24 | 2.7B/ 14B | 64 | 4 | 4 |

**Models.** We evaluate five popular MoEs: Mixtral, DeepSeek-v1, Qwen-1.5, Phi-3.5, and OLMoE [1, 12, 25, 36, 44]. We note that our models cover a variety of MoE architectures, including shared-experts employed in DeepSeek and Qwen, as well as quantized models (FP8). The details of the models are provided in Table 1

**Workloads.** We evaluate on popular decode-heavy tasks: mathematical reasoning, code generation, and multi-turn conversation using GSM8K, HumanEval, and MT-Bench datasets [9, 11, 51], respectively. For MT-Bench, we use the natural language "extraction" task. We also develop four mixed workloads that comprise request streams from 2 or 3 tasks with equal sharing of requests. For instance, the code+math task has 50% share of code and math requests each, while the All-3 task has 33% requests from code, math, and extraction. All mixed workloads run for 10 minutes (comparable to same-request tasks) and generate at least 20,000 tokens.

**Speculative Decoding Techniques.** We evaluate all MoE models with n-gram speculation [17, 38]. We also evaluate the state-of-the-art draft-model based EAGLE [29] technique on Mixtral, as pretrained drafters for EAGLE are not available for other MoEs. We use a maximum $K$ of 3 for all our static-K schemes as increasing K further yields, at-best, marginal benefits.

**Hardware.** We conduct experiments on a workstation employing an RTX 6000 Ada GPU with 48GB memory and a 24-core (32-thread) Intel i9-14900K CPU with 64GB memory.

**Baselines.** For each model and speculation technique, we provide results for static speculation-lengths between 1 and 3. In our graphs, no-speculation is implicitly plotted as the y=1 line.

**Figures of Merit.** We measure the output token generation throughput (toks/sec), which is the inverse of the time per output token (TPOT) in our single-batch serving setup. We also measure the effective-token rate and overheads of speculation techniques.

**Figure 7:** Utility variation for different requests, averaged for window of 16 iterations, for selected model, task, and speculation length combinations. Each plot-line is a request, and the dotted black line is the moving harmonic mean utility across requests. Utility varies from request to request, and also across iterations for the same request.

## 4 SPECULATION UTILITY

Maximizing speculation efficacy requires balancing its costs and benefits when tuning the $K$-value. To this end, we develop a simple heuristic—*speculation utility*—that guides our speculation management policy. We define the speculation utility below.

*Definition 4.1 (Speculation Utility).* The ratio of the benefit of speculation (ETR improvement) to its cost (speculation overheads).

**Figure 8:** Speedup as a function of measured utility for 5 MoEs, 3 tasks, and 8 static speculation-length combinations. Utility reliably predicts performance ($R^2 = 99.4\%$).

To illustrate the effectiveness of utility, Fig. 8 plots average utility values across 120 datapoints, spanning 5 MoE model architectures, 3 tasks (code, math, and extraction), and 8 static speculation settings ($K \in [0, 7]$) using n-gram speculation. In our setup, $K=0$ denotes no speculation. We compute speculation cost as the ratio of the average iteration time under speculation, including drafting, verification, and rejection sampling, to the baseline iteration time without speculation. This analysis yields three key insights. **First**, unlike ETR, *utility robustly predicts speculation performance* by accounting for both cost and benefit. **Second**, when utility falls below one, speculation no longer yields net gains, making utility an effective criterion for dynamically disabling speculation at runtime. **Third**, maximizing utility directly maximizes TPOT speedup. We formalize this relationship in the following theorem.

*Theorem 4.2.* If, on average, the time per output time (TPOT) of a non-speculative baseline is $t_{base}$, and the TPOT of speculation with utility of $U_{spec}$ is $t_{spec}$, then $t_{spec} = t_{base}/U_{spec}$.

**Proof.** TPOT (time per output token) is defined as the inverse of tokens per second (TPS) throughput:

$$TPOT = \frac{1}{TPS}, \qquad TPS = \frac{toks}{iter} \cdot \frac{iters}{sec} = \frac{ETR}{t_{iter}} \tag{1}$$

Here, $ETR$ is the effective token rate, and $t_{iter}$ is iteration execution time. For the baseline (no speculation), $ETR_{base} = 1$. We defined speculation's *cost* as the ratio of speculative to baseline iteration times, and its *benefit* as the speculative ETR:

$$cost = \frac{t_{iter,spec}}{t_{iter,base}}, \qquad benefit = ETR_{spec} \tag{2}$$

Utility ($U_{spec}$) thus becomes:

$$U_{spec} = \frac{ETR_{spec}}{t_{iter,spec}/t_{iter,base}} \tag{3}$$

Noting $t_{base} = t_{iter,base}$ and $t_{spec} = t_{iter,spec}/ETR_{spec}$, the ratio of baseline to speculative time simplifies to:

$$\frac{t_{base}}{t_{spec}} = \frac{ETR_{spec}}{t_{iter,spec}/t_{iter,base}} = U_{spec} \tag{4}$$

Rearranging yields $t_{spec} = t_{base}/U_{spec}$.

Therefore, by maximizing iteration-level utility, we can minimize end-to-end TPOT with speculation, as desired. However, like TPOT improvement, utility is not trivial to predict, due to variation between models and tasks, and even across requests and iterations.

### 4.1 Speculation Utility Characterization

Fig. 5 shows significant variation in TPOT speedup (and by extension, utility) across MoE architectures, tasks, and speculation lengths. Static profiling to select optimal $k$-values cannot capture dynamic request patterns. Therefore, we must compute utility at runtime at request-level and iteration-level granularity.

In Fig. 7, we show that utility varies significantly across requests, even within the same task. The figure plots utility averaged over sliding windows of 16 iterations for various model–task–$K$ combinations. Some combinations exhibit higher utility later in generation (e.g., Phi with extraction), while others maintain consistently low utility (e.g., Mixtral with math). Individual requests also exhibit phases of high and low utility, such as OLMoE with extraction. Despite these variations, utility remains relatively stable over short sequences of intervals, reflecting the *temporal locality* of ETR and speculation cost trends (§2.7). Declining utility often signals the need to reduce $K$ to avoid overheads. Conversely, requests with low initial utility may become more favorable deeper into generation. To capture the dynamic behavior and maximize speculation benefits, we monitor utility at iteration-level granularity.

**Takeaway:** *Despite utility variation in a request's lifetime, we observe temporal locality within short intervals, and we use recent utility information to make reliable predictions for the near future.*

## 5 UTILITY-DRIVEN SPECULATIVE DECODING

### 5.1 Design Overview

To manage speculation trade-offs in MoEs, we propose Cascade, a cost-aware speculative decoding framework that dynamically adjusts the speculation length ($K$) based on the current *utility*, which is the ratio of speculation's benefit (ETR) to its cost (verification overheads). Beyond being a robust predictor of speculation performance, utility enables Cascade to operate independently of model architecture, task, hardware, or speculation method. Fig. 9 illustrates Cascade's design, which consists of two components: a *speculation manager* that controls speculation settings (e.g., enabling/disabling speculation and tuning $K$), and a *utility analyzer* that tracks costs and benefits to compute utility information at runtime.

**Figure 9:** Overview of utility-driven speculation. The speculation manager decides whether to enable speculation, and if so, the spec-length $k$. The utility analyzer keeps track of recent costs and benefits of speculation to aid the manager.

Decisions in Cascade are utility-driven. If predicted utility falls below 1, the speculation manager disables speculation to avoid slowdown. When utility exceeds 1, the manager chooses the speculation length that maximizes utility. For simplicity, we denote disabled speculation as $k=0$, and positive $k$ values imply speculation is enabled and indicate the speculation length.

### 5.2 Design Considerations

In subsequent sections, we address the following key questions that inform our design choices in Cascade.

- (1) **Preventing Slowdown.** How to quickly determine if speculation is beneficial? It utility is below 1, testing a $k$-value greater than 0 may incur significant overheads.

- (2) **Speculation Tuning Granularity.** How often should the speculation manager decide the $k$-value? It can range from deciding every iteration to setting $k$-value for the duration of a request, or even across requests.

- (3) **Utility Information Granularity.** What utility information should the utility analyzer provide to the manager? The utility information can be provided at varying granularity, such as offline profiled per-task utility, or utility measured online, as often as every iteration.

- (4) **Maximizing Utility.** How would the speculation manager arrive at the $k$-value that maximizes utility?

**Figure 10:** Test-and-Set Policy: Periodically, the speculation manager perform trials of different K-values in the test phase, and uses the best-performing $K$ for the set phase.

### 5.3 Leveraging Utility: Test-and-Set Policy

Our utility characterization shows that while utility varies dynamically, it exhibits locality over short *intervals* of iterations. Therefore, we make speculation decisions periodically, rather than at every iteration. At the end of each interval, we compute the utility of recent iterations and use it to select the $K$-value for the next interval. However, committing to a $K$-value without verification risks high overhead if the prediction is inaccurate. To address this, we propose a *test-and-set* policy: the speculation manager briefly tests different $K$-values over a few iterations, measures their utility, and then sets the $K$-value for the upcoming interval based on their utility. Our policy adapts to utility variation rapidly and selects $K$ efficiently by exploring multiple values in quick succession.

Fig. 10 illustrates our test-and-set policy. During the *test* phase, the speculation manager evaluates different $K$-values over short *trial* periods of $t$ iterations each (e.g., $t=4$). To bound testing overhead, we limit the number of trials to a small value, $M$ (e.g., $M=4$), particularly when speculation is unprofitable. We describe our method for selecting the utility-maximizing $K$ in §5.6. After at most $T = M \cdot t$ test iterations, the manager selects the best-performing $K$ and enters the *set* phase, where it uses this value for the next $S$ iterations. The first trial uses a starting value, $K_{\text{start}}$, which the manager chooses dynamically by scanning recent history and selecting the non-zero $K$ that previously yielded the highest utility. To compute speculation cost, the utility analyzer normalizes iteration time to a no-speculation baseline. We obtain the baseline iteration time efficiently by running the first few decode iterations without speculation (e.g., 4) and refreshing the no-speculation measurement infrequently (e.g., every 100 iterations).

### 5.4 Preventing Slowdown: Disable Speculation

Speculation in MoEs can incur prohibitive overhead when costs outweigh benefits. To avoid slowdowns, we compute utility at the end of each trial phase and disable speculation by setting $K$=0 for the next set phase if utility falls below one. If the current $K$ is already 1, we exit the test phase early to avoid further unnecessary overhead. In speculative decoding, rejection sampler accepts tokens *causally*—i.e., the acceptance of later tokens depends on the acceptance of earlier ones. As a result, $K$=1 represents the most conservative speculative state, with the lowest possible overhead. We continue monitoring utility by restarting the test phase after every $t + S$ iterations, beginning each cycle with $K$=1. This approach allows the framework to detect utility changes during longer sequences and re-enable speculation if it becomes beneficial.

### 5.5 Minimizing Test Cost: Adaptive Back-Off

As discussed in §4.1, some requests benefit from speculation later in generation—often because the drafter produces more accurate tokens with additional context. To capture such delayed benefits, we re-evaluate utility every $t + S$ iterations, as detailed in §5.4. However, for requests where speculation consistently underperforms (i.e., utility remains below 1), repeated testing can introduce significant overhead. Consider $t$=4 and $S$=16. In models like Mixtral and Phi, speculative decoding can incur up to 3x the cost of no-speculation, especially when testing begins with a high $K_{\text{start}}$. Even at 2x overhead and zero benefit (ETR = 1), the test phase alone takes 8 time units, and the full 20-iteration trial+set interval consumes 24 units, 20% more than the no-speculation baseline. This overhead occurs despite disabling speculation in the set phase.

**Figure 11:** Adaptive Back-Off: If utility at $K=1$ is persistently below 1, test less frequently to minimize cost.

To remain practical, Cascade must impose minimal overhead even when speculation consistently fails to provide benefits. To achieve this, we implement an *adaptive back-off* strategy. Since $K_{\text{start}}$ is always non-zero, we treat any transition to $K=0$ during a sequence as an indicator to reduce testing frequency. Specifically, we double the set phase length $S$ whenever $K$ drops to 0. Fig. 11 provides an overview of this optimization. Adaptive back-off minimizes the cost of repeated testing by reducing its frequency exponentially. In the earlier example, over 250 iterations, Cascade would run speculative trials for only 18 iterations compared to nearly 50 without back-off. As a result, the worst-case slowdown in scenarios where speculation is harmful (e.g., Mixtral + math) is just 5%, versus 14% without adaptive back-off, as we evaluate in §7.4.

### 5.6 Maximizing Utility: Hill-Climbing Search

Since utility exhibits temporal locality across iteration intervals, its *direction of change* provides clues for identifying the best $K$. Cascade leverages this by performing a hill-climbing search during the test phase to select the optimal $K$ for the subsequent set phase. Fig. 12 illustrates the search procedure. The inputs to the search are the utility values and corresponding $K$-values from the current and previous trials (denoted as curr-K and prev-K in the figure). By comparing these values, the speculation manager infers the direction in which utility increases to determine next-K. The manager continues searching for $M$ trials to converge on a utility-maximizing $K$. The intuition behind this search is based on our observation that utility varies directionally with $K$. As $K$ increases, utility improves up to a point, beyond which costs begin to outweigh benefits.

**Figure 12:** Hill climbing search: Leverage the directionality of utility with respect to K to find best-K.

For example, if the previous $K$ is lower than the current $K$, and utility increases, then further increasing $K$ may improve utility. Conversely, if utility decreases with a higher $K$, the cost of verifying additional tokens likely outweighs the ETR gains, and the manager should backtrack to a lower $K$. Since the utility landscape is not known *a priori*, Cascade tracks the $K$-value that yields the highest utility during the test phase. At the end of testing, the manager selects this best-performing $K$ (denoted best-K) for the set phase. To reduce unnecessary trials, we exit the test phase early under three conditions: (1) utility consistently decreases across successive trials, indicating a local maximum has been passed; (2) the current $K$ reaches 0, signaling speculation is no longer beneficial; or (3) utility values across successive $K$-values converge within 10%, suggesting diminishing returns and proximity to the optimum.

### 5.7 Generalizability of Cascade

Cascade is a utility-driven framework that computes utility as a simple ratio of benefit (ETR) to cost (iteration time overhead) under speculation. Its principled design makes it broadly applicable across speculation techniques, model architectures, heterogeneous tasks, and hardware platforms. To demonstrate its versatility, we present case studies using EAGLE drafter-based speculation in §7.3. Unlike prior speculation systems, Cascade requires no offline profiling or detailed performance modeling to guide decisions. Additionally, unlike drafter-centric dynamic speculation techniques that rely on trained neural networks to predict $K$, our hill-climbing search is lightweight, intuitive, and agnostic to both task and model. Improved $K$-search strategies can be seamlessly integrated, and techniques that reduce MoE-specific speculation overheads complement Cascade. We discuss several such optimizations in §8. Finally, although we implement Cascade in the vLLM framework, the design is readily portable to other production systems such as NVIDIA's TensorRT-LLM [37] and HuggingFace's TGI [15].

## 6 CASCADE IMPLEMENTATION

We implement Cascade on vLLM serving framework (v0.6.6), using approximately 500 LoC (Python/ PyTorch). The vLLM runtime manages KV-cache states through a memory manager and handles incoming request scheduling using a lookahead scheduler, which reserves speculative generated token KV-states. The running requests are dispatched to the *spec-decode worker*, which is responsible for coordinating the speculation workflow. As illustrated in Fig. 14, we integrate our modifications into the speculation-decode worker, which runs on the CPU. This worker calls the draft and target models and performs rejection sampling at every decoding iteration.

**Figure 13:** TPOT improvement of Cascade and static-K schemes on 5 MoE and 7 tasks with n-gram speculation. Cascade outperforms static-K schemes for all models except OLMoE (3% average slowdown compared to static K=3). On average, Cascade improves performance over static-K schemes by 7-15%, and by up-to 1.6x compared to a non-speculative baseline.

**Figure 14:** System architecture of speculation in vLLM. We modify the spec-decode worker class to implement Cascade.

To implement Cascade, we make the following key changes:

- **Dynamic Speculation Support:** vLLM does not support re-enabling speculation once it is disabled for a request. We implemented dynamic speculation-disable by maintaining consistent KV-cache states by executing the drafter even when speculation is off, incurring a modest overhead of 2–3% on average. While n-gram does not have KV-cache states, our changes target model-based speculation techniques, such as EAGLE, which we also evaluate.

- **Utility Analysis Telemetry:** vLLM already tracks iteration-level scoring, drafting, and proposal times. We implemented lightweight utility computation kernels that run on the CPU, and incur negligible runtime relative to an MoE iteration of between 6ms (OLMoE) and 28ms (Mixtral).

- **Speculation Manager:** We modified the speculation decode worker's execute-model functionality to handle no-speculation and adaptive speculation length dynamically. This management logic, consisting of simple conditional statements and arithmetic operations, and runs on the CPU.

**Hyperparameters.** Cascade does not rely on model, task, or hardware-specific hyperparameters, contributing to its generalizability across diverse deployment settings. The only required parameters pertain to the test-and-set policy: $t$ (trial phase duration), $T$ (maximum test phase length), and $S$ (set phase duration). To minimize overhead, the set phase should be significantly longer than the test phase, while keeping the test phase short allows rapid iteration over candidate $K$-values. In our evaluations, we find that $t=4$, $T=16$ (up to 4 trials), and $S=16$ provide a practical balance between responsiveness to changing utility and efficient testing. We analyze the sensitivity of our choices in §7.5.

## 7 EVALUATION RESULTS

Fig. 13 presents the performance of Cascade across five MoE models and seven tasks, compared to static-$K$ baselines with $K \in 1, 2, 3$ ($y$=1 denotes no speculation). Static schemes suffer from high worst-case slowdowns of up to 26%, 38%, and 54% for $K=1, 2$, and 3, respectively. In contrast, Cascade limits worst-case slowdown to just 5% and improves average performance across all MoEs except DeepSeek, which sees a marginal 1% gain. On average, static schemes provide marginal benefit, except for OLMoE, where $K=2$ and 3 yield 31% and 33% speedups, respectively, compared to 29% with Cascade. This small drop is due to testing phases, where temporarily lower $K$ values slightly reduce performance. OLMoE's higher speculation gains arise from strong expert-to-token affinity [36], which lowers verification cost and amplifies ETR benefits.

Among the evaluated models, Mixtral exhibits low expert-to-token affinity [36], which increases the cost of speculation as more experts are activated. Thus, runtime adaptivity is critical for maintaining performance. Cascade achieves substantial gains on Mixtral, improving TPOT by 18% over the best-performing static $K$=2 baseline, showing the effectiveness of dynamic speculation management. Beyond preventing slowdowns (e.g., in the math task), dynamically tuning $K$ also improves performance in favorable scenarios. For instance, in the code task, Cascade achieves a 57% speedup, compared to 39% with a static $K$=3 policy. These results show that adaptivity benefits both cost-sensitive and speculation-friendly workloads.

### 7.1 Case Study: Iteration-Level Utility Variation

A key feature of our design is the ability to disable speculation when utility falls below 1. However, many real-world deployments enforce strict service-level objectives (SLOs), requiring tight latency bounds per request and even on average TPOT. Fig. 15 shows utility variation across iterations for four randomly selected requests, along with the task-level average (measured as the harmonic mean). Static-$K$ schemes not only underperform but also exhibit high variability within requests, including instances with up to 2x slowdown. In contrast, Cascade maintains tighter TPOT bounds throughout generation, entering regions of high performance loss only rarely, most notably during test phases. Among the sampled requests, the maximum loss was 33% and occurred only in 3 instances. Overall, Cascade effectively limits degradation when utility is low, while preserving performance consistency across requests and tasks.

**Figure 15:** Utility variation in math+Mixtral using static K=3 and Cascade. Our scheme limits slowdown to 5%.

### 7.2 Case Study: Task-Level Utility Variation

For practical adoption, Cascade must maximize speculation efficacy across diverse requests. Fig. 16 shows runtime utility variation for the ALL-3 task using Mixtral, where the request stream consists of an even mix (33% each) of code, math, and extraction queries. When speculation is not beneficial, Cascade minimizes slowdown by keeping utility near 1. When speculation is useful, it dynamically increases $K$ to maximize gains. Overall, Cascade consistently maximizes utility across heterogeneous request streams.

**Figure 16:** Utility variation for math+code+extraction mixed task with Mixtral over a 10-minute run with Cascade, which effectively adapts to request-level utility changes.

### 7.3 Cascade with EAGLE Speculation

Cascade is a general-purpose framework compatible with any speculation strategy. We evaluate it using EAGLE, a state-of-the-art method that employs a feature-level autoregressive drafter to predict future token hidden states.[^1] As EAGLE provides a pre-trained drafter only for Mixtral, we conduct all evaluations on that model. Figure 17 compares Cascade to static-$K$ baselines. On Mixtral, static-$K$ avoids slowdowns common with n-gram speculation due to EAGLE's higher speculation accuracy (e.g., ETR of 1.7 vs. 1.3 on math at $K$=1). However, drafting overheads grow by 5% per unit increase in $K$, making $K=1$ the best-performing static setting. While Cascade yields only modest gains over static $K$=1, it consistently matches the best-performing static-$K$ across all evaluated tasks.

[^1]: We ported Cascade to vLLM v0.8.2 due to EAGLE-related bugs in v0.6.6.

**Figure 17:** The performance of Cascade with EAGLE speculation. Our scheme performs comparably to static-K schemes.

### 7.4 Impact of Cascade Optimizations

Cascade incorporates three key optimizations: dynamic speculation disabling, adaptive back-off, and hill-climbing search. We isolate and incrementally enable each optimization and measure the resulting performance, as shown in Figure 18. Without any optimizations, Cascade defaults to a static $K$=3 configuration (our chosen $k_{\text{start}}$). Dynamic speculation disabling mitigates severe slowdowns when speculation offers little benefit. It also improves performance for tasks that benefit from speculation on average but include low-utility phases (e.g., code). Adaptive back-off further reduces overhead on tasks that respond poorly to speculation (e.g., math). Hill-climbing maximizes utility by adjusting $K$ based on observed trends, yielding gains across all workloads. Overall, each of our optimizations meaningfully contribute to Cascade' effectiveness.

**Figure 18:** Impact of different optimizations of Cascade on performance of Mixtral. Our optimizations are additive.

### 7.5 Hyperparameter Sensitivity

Cascade exposes three hyperparameters that govern its test-and-set policy: trial ($t$), test ($T$), and set ($S$) phase durations. To support effective hill-climbing, we set $T = 4t$, enabling up to four trials per test phase. We vary $t \in 2, 4, 8$ and set $S \in 8, 16, 32$ accordingly, evaluating performance across all seven Mixtral tasks. The small $t$-value of 2 yields noisy utility estimates due to high iteration-level variability, resulting in only a 13% average gain over the no-speculation baseline. Conversely, large $S$-value of 32 misses fine-grained utility shifts and delays adaptation, limiting gains to 4%. These trends confirm that utility varies over time, yet exhibits short-term locality. Our chosen configuration ($t$=4, $S$=16) balances responsiveness and reliability, achieving a 20% average improvement.

## 8 RELATED WORKS

### 8.1 Speculative Decoding Techniques

Cascade is compatible with existing speculative decoding techniques. Lookahead Decoding [17] employs the Jacobi iteration method to parallelize autoregressive decoding without a draft model, generating $G$ multiple n-grams (each of length $K$) simultaneously. This would significantly increase the in-flight tokens (by $G$) for MoEs, and our evaluations reveal that even vanilla n-gram decoding ($G$=1) incurs high costs. Medusa [6] integrates multiple decoding heads that predict several future tokens concurrently, with tree-based attention in target model to verify these predictions in parallel. Medusa also hurts MoE performance, as it increases the in-flight tokens by 50-100x and would activate all experts every iteration, for a cost increase of 4x-8x depending on the MoE sparsity, while the ETR increase rarely justifies the cost. The SoTA speculation technique, EAGLE, its successors [28, 30], and other drafter techniques [10, 46, 49], are compatible with Cascade as they all improve ETR over simple approach (e.g., Lookahead Decoding).

### 8.2 Dynamic Speculation Length Selection

Recent work has also explored adaptive speculation length. Dynamic Depth Decoding (DDD) [4] optimizes EAGLE-2 by adjusting draft tree depth based on model confidence. SVIP [48] introduces a self-verification policy that estimates draft length from a theoretical acceptance rate bound, while DISCO [34] uses a classifier to adapt speculation length per iteration. PEARL [32] adds pre-verify and post-verify stages for parallel drafting and verification, adaptively adjusting draft lengths to reduce idle time. However, unlike Cascade, none of these techniques focus on the data movement cost due to speculation. They require access to output probability distributions and are incompatible with approaches like n-gram speculation. Also, they rely on aggressive drafting, assuming very low over-speculation penalties (1–2% per unit increase in K), and must draft/verify at least one token to estimate benefits. Moreover, such schemes introduce CPU to GPU communication between drafter iterations on the GPU, to apply policy heuristics. Consequently, stopping criteria are used infrequently–e.g., DDD defers until the 5th drafter iteration—making these methods too costly for MoEs.

### 8.3 SLO-oriented Speculative Decoding

Since for dense models, speculative decoding increases computation, not data movement, prior work in adaptive speculative decoding methods focus on reducing the excessive compute operations that hurt service level objectives (SLOs) in speculative decoding systems. AdaServe [31] customizes SLOs through fine-grained speculative decoding, leveraging draft model logits to select K-value to meet individual SLO constraints while optimizing throughput. Staged Speculative Decoding [41] restructures speculative batches into a tree format and introduces multiple speculation stages. SmartSpec [33] profiles model and hardware pairs to build analytical model of execution and tune speculation-length to maximize "goodput" (which depends on ETR) to speculate more aggressively under low system load. Similarly, SpecServe [23] adaptively controls the number of tokens speculated based on a theoretical efficiency model to ensure that the system operates within the desired SLOs.

These SLO-oriented speculation techniques have two key problems: (i) they are designed for non-latency critical scenario of batch sizes that make decoding closer to compute intensive "knee" of the GPU, and (ii) they employ analytical modeling to predict model execution time, as they cater to dense models. Single-batch MoE serving is highly memory bound, rendering OI-centric heuristics uneffective. Moreover, analytically modeling MoE execution time would not work, as the verification time varies depending from request-to-request and even across iterations.

### 8.4 MoE Decoding Latency Reduction

To reduce latency, prior work has explored pruning and quantization for MoE models. Pruning removes under-utilized experts to reduce model size and data movement. For instance, MoE-Pruner [47] employs one-shot pruning that eliminates less critical experts and utilizes knowledge distillation to recover quality loss. Quantization reduces the precision of model weights and activations, leading to smaller model sizes and faster computation. MiLo [21] introduces a mixture of low-rank compensators to augment highly quantized MoEs, effectively recovering accuracy loss from extreme quantization. Similarly, Atom [50] utilizes 4-bit weight-activation quantization. Both pruning and quantization are orthogonal to Cascade, as the utility analysis remains applicable. Also, Cascade works with quantized models, as shown in our evaluations.

### 8.5 Model Offloading and Expert Caching

MoE models also stresses memory capacity requirement in modern GPUs, so prior work has proposed expert offloading and caching to address the issue. Cache-Conditional Experts [40] enhances on-device inference by introducing a cache-aware routing strategy that prioritizes the reuse of recently accessed experts. Similarly, MoE-Lightning [7] proposes a CPU-GPU-I/O pipelining schedule, CGOPipe, which optimizes resource utilization. SiDA-MoE [14] exploits the sparsity in expert activation by dynamically offloading inactive experts to the system's main memory. These proposals are orthogonal to Cascade as one would like to disable speculation if the costs outweigh the benefits, even if all activated experts are present in the GPU-memory cache of experts.

## 9 CONCLUSION

MoEs reduce computation and memory costs by activating only a subset of parameters per token. However, speculative decoding, which is effective in dense models, performs poorly on MoEs. Verifying multiple speculative tokens activates more experts, increasing parameter movement and raising verification latency by 2-3x, which often negates the effective token rate (ETR) improvements. In our evaluation across 35 model–task pairs (5 architectures, 7 workloads), speculation degrades MoE performance in 18 cases, with slowdowns of up to 1.5x. We find that speculation utility, the ratio of benefit to cost, predicts performance reliably. With this insight, we propose Cascade, a utility-aware speculation framework that: (1) disables speculation when utility falls below 1, (2) backs off adaptively to avoid slowdown, and (3) employs hill-climbing to maximize utility. Cascade limits worst-case slowdown to 5% and achieves 7–14% average speedup over static-$K$ schemes, enabling practical and efficient speculation for MoEs.

## REFERENCES

- [1] Marah Abdin, Jyoti Aneja, Hany Awadalla, Ahmed Awadallah, Ammar Ahmad Awan, Nguyen Bach, Amit Bahree, Arash Bakhtiari, Jianmin Bao, Harkirat Behl, et al. 2024. Phi-3 technical report: A highly capable language model locally on your phone. arXiv preprint arXiv:2404.14219.

- [2] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. 2023. GPT-4 Technical Report. arXiv preprint arXiv:2303.08774.

- [3] Sean Betts. 2023. Peering inside GPT-4: Understanding its mixture of experts (MOE) architecture. https://medium.com/@seanbetts/peering-inside-gpt-4-understanding-its-mixture-of-experts-moe-architecture-2a42eb8bdcb3

- [4] Oscar Brown, Zhengjie Wang, Andrea Do, Nikhil Mathew, and Cheng Yu. 2024. Dynamic Depth Decoding: Faster Speculative Decoding for LLMs. arXiv preprint arXiv:2409.00142.

- [5] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. 2020. Language Models are Few-shot Learners. *Advances in neural information processing systems* 33 (2020), 1877–1901.

- [6] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. arXiv preprint arXiv:2401.10774.

- [7] Shiyi Cao, Shu Liu, Tyler Griggs, Peter Schafhalter, Xiaoxuan Liu, Ying Sheng, Joseph E Gonzalez, Matei Zaharia, and Ion Stoica. 2025. MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs. In *Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 1*. 715–730.

- [8] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. arXiv preprint arXiv:2302.01318.

- [9] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. 2021. Evaluating Large Language Models Trained on Code. arXiv preprint arXiv:2107.03374.

- [10] Yunfei Cheng, Aonan Zhang, Xuanyu Zhang, Chong Wang, and Yi Wang. 2024. Recurrent Drafter for Fast Speculative Decoding in Large Language Models. arXiv preprint arXiv:2403.09919.

- [11] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. 2021. Training Verifiers to Solve Math Word Problems. arXiv preprint arXiv:2110.14168.

- [12] Damai Dai, Chengqi Deng, Chenggang Zhao, RX Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, Xingkai Yu, Yu Wu, et al. 2024. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. arXiv preprint arXiv:2401.06066.

- [13] Databricks. 2024. Introducing DBRX: A New State-of-the-Art Open LLM. https://www.databricks.com/blog/introducing-dbrx-new-state-art-open-llm

- [14] Zhixu Du, Shiyu Li, Yuhao Wu, Xiangyu Jiang, Jingwei Sun, Qilin Zheng, Yongkai Wu, Ang Li, Hai Li, and Yiran Chen. 2024. SiDA-MoE: Sparsity-Inspired Data-Aware Serving for Efficient and Scalable Large Mixture-of-Experts Models. *Proceedings of Machine Learning and Systems* 6 (2024), 224–238.

- [15] Hugging Face. 2025. Large Language Model Text Generation Inference. https://github.com/huggingface/text-generation-inference

- [16] William Fedus, Barret Zoph, and Noam Shazeer. 2022. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *Journal of Machine Learning Research* 23, 120 (2022), 1–39. http://jmlr.org/papers/v23/210998.html

- [17] Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang. 2023. Breaking the Sequential Dependency of LLM Inference Using Lookahead Decoding. https://lmsys.org/blog/2023-11-21-lookahead-decoding/

- [18] Google. 2024. Our next-generation model: Gemini 1.5. https://blog.google/technology/ai/google-gemini-next-generation-model-february-2024/#sundar-note

- [19] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. 2024. The llama 3 herd of models. arXiv preprint arXiv:2407.21783.

- [20] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. 2025. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948.

- [21] Beichen Huang, Yueming Yuan, Zelei Shao, and Minjia Zhang. 2025. MiLo: Efficient Quantized MoE Inference with Mixture of Low-Rank Compensators. arXiv preprint arXiv:2504.02658.

- [22] Haiyang Huang, Newsha Ardalani, Anna Sun, Liu Ke, Hsien-Hsin S Lee, Anjali Sridhar, Shruti Bhosale, Carole-Jean Wu, and Benjamin Lee. 2023. Towards moe deployment: Mitigating inefficiencies in mixture-of-expert (moe) inference. arXiv preprint arXiv:2303.06182.

- [23] Kaiyu Huang, Hao Wu, Zhubo Shi, Han Zou, Minchen Yu, and Qingjiang Shi. 2025. SpecServe: Efficient and SLO-Aware Large Language Model Serving with Adaptive Speculative Decoding. arXiv preprint arXiv:2503.05096.

- [24] Ranggi Hwang, Jianyu Wei, Shijie Cao, Changho Hwang, Xiaohu Tang, Ting Cao, and Mao Yang. 2024. Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference. arXiv:2308.12066 [cs.LG]

- [25] Albert Q Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. 2024. Mixtral of experts. arXiv preprint arXiv:2401.04088.

- [26] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the 29th Symposium on Operating Systems Principles*. 611–626.

- [27] Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast Inference from Transformers via Speculative Decoding. In *Proceedings of the 40th International Conference on Machine Learning (Proceedings of Machine Learning Research, Vol. 202)*. PMLR, 19274–19286.

- [28] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. arXiv preprint arXiv:2406.16858.

- [29] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. arXiv preprint arXiv:2401.15077.

- [30] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. arXiv preprint arXiv:2503.01840.

- [31] Zikun Li, Zhuofu Chen, Remi Delacourt, Gabriele Oliaro, Zeyu Wang, Qinghan Chen, Shuhuai Lin, April Yang, Zhihao Zhang, Zhuoming Chen, et al. 2025. AdaServe: SLO-Customized LLM Serving with Fine-Grained Speculative Decoding. arXiv preprint arXiv:2501.12162.

- [32] Tianyu Liu, Yun Li, Qitan Lv, Kai Liu, Jianchen Zhu, and Winston Hu. 2024. PEARL: Parallel Speculative Decoding with Adaptive Draft Length. arXiv preprint arXiv:2408.11850.

- [33] Xiaoxuan Liu, Cade Daniel, Langxiang Hu, Woosuk Kwon, Zhuohan Li, Xiangxi Mo, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. 2024. Optimizing Speculative Decoding for Serving Large Language Models Using Goodput. arXiv preprint arXiv:2406.14066.

- [34] Jonathan Mamou, Oren Pereg, Daniel Korat, Moshe Berchansky, Nadav Timor, Moshe Wasserblat, and Roy Schwartz. 2024. Dynamic speculation lookahead accelerates speculative decoding of large language models. arXiv preprint arXiv:2405.04304.

- [35] Meta. 2025. The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation. https://ai.meta.com/blog/llama-4-multimodal-intelligence/

- [36] Niklas Muennighoff, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Jacob Morrison, Sewon Min, Weijia Shi, Pete Walsh, Oyvind Tafjord, Nathan Lambert, et al. 2024. OLMoE: Open Mixture-of-Experts Language Models. arXiv preprint arXiv:2409.02060.

- [37] Nvidia. 2025. TensorRT-LLM: A TensorRT Toolbox for Optimized Large Language Model Inference. https://github.com/NVIDIA/TensorRT-LLM

- [38] Apoorv Saxena. 2023. Prompt Lookup Decoding. https://github.com/apoorvumang/prompt-lookup-decoding/

- [39] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. 2017. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv preprint arXiv:1701.06538.

- [40] Andrii Skliar, Ties van Rozendaal, Romain Lepert, Todor Boinovski, Mart van Baalen, Markus Nagel, Paul Whatmough, and Babak Ehteshami Bejnordi. 2024. Mixture of cache-conditional experts for efficient mobile device inference. arXiv preprint arXiv:2412.00099.

- [41] Benjamin Spector and Chris Re. 2023. Accelerating LLM Inference with Staged Speculative Decoding. arXiv preprint arXiv:2308.04623.

- [42] Snowflake Staff. 2024. Snowflake Arctic - LLM for enterprise AI. https://www.snowflake.com/blog/arctic-open-efficient-foundation-language-models-snowflake/

- [43] NLLB Team, Marta R. Costa-jussà, James Cross, Onur Çelebi, Maha Elbayad, Kenneth Heafield, Kevin Heffernan, Elahe Kalbassi, Janice Lam, Daniel Licht, Jean Maillard, Anna Sun, Skyler Wang, Guillaume Wenzek, Al Youngblood, Bapi Akula, Loic Barrault, Gabriel Mejia Gonzalez, Prangthip Hansanti, John Hoffman, Semarley Jarrett, Kaushik Ram Sadagopan, Dirk Rowe, Shannon Spruit, Chau Tran, Pierre Andrews, Necip Fazil Ayan, Shruti Bhosale, Sergey Edunov, Angela Fan, Cynthia Gao, Vedanuj Goswami, Francisco Guzmán, Philipp Koehn, Alexandre Mourachko, Christophe Ropers, Safiyyah Saleem, Holger Schwenk, and Jeff Wang. 2022. No Language Left Behind: Scaling Human-Centered Machine Translation. arXiv:2207.04672 [cs.CL]

- [44] Qwen Team. 2024. QWEN1.5-Moe: Matching 7B model performance with 1/3 activated parameters. https://qwenlm.github.io/blog/qwen-moe/

- [45] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. Advances in neural information processing systems.

- [46] Zhuofan Wen, Shangtong Gui, and Yang Feng. 2024. Speculative Decoding with CTC-based Draft Model for LLM Inference Acceleration. *Advances in Neural Information Processing Systems* 37 (2024), 92082–92100.

- [47] Yanyue Xie, Zhi Zhang, Ding Zhou, Cong Xie, Ziang Song, Xin Liu, Yanzhi Wang, Xue Lin, and An Xu. 2024. MoE-Pruner: Pruning Mixture-of-Experts Large Language Model using the Hints from Its Router. arXiv preprint arXiv:2410.12013.

- [48] Ziyin Zhang, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Rui Wang, and Zhaopeng Tu. 2024. Draft Model Knows When to Stop: A Self-Verification Length Policy for Speculative Decoding. arXiv preprint arXiv:2411.18462.

- [49] Weilin Zhao, Yuxiang Huang, Xu Han, Wang Xu, Chaojun Xiao, Xinrong Zhang, Yewei Fang, Kaihuo Zhang, Zhiyuan Liu, and Maosong Sun. 2024. Ouroboros: Generating Longer Drafts Phrase by Phrase for Faster Speculative Decoding. arXiv preprint arXiv:2402.13720.

- [50] Yilong Zhao, Chien-Yu Lin, Kan Zhu, Zihao Ye, Lequn Chen, Size Zheng, Luis Ceze, Arvind Krishnamurthy, Tianqi Chen, and Baris Kasikci. 2024. Atom: Low-bit Quantization for Efficient and Accurate LLM Serving. *Proceedings of Machine Learning and Systems* 6 (2024), 196–209.

- [51] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric Xing, et al. 2023. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems* 36 (2023), 46595–46623.
