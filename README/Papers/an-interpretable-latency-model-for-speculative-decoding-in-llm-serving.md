# An Interpretable Latency Model for Speculative Decoding in LLM Serving

> **Paper metadata**
>
> - **Authors:** Linghao Kong, Megan Flynn, Michael Peng, Nir Shavit, Mark Kurtz, Alexandre Marques
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-05-14
> - **Identifier:** arXiv:2605.15051v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2605.15051v1)
> - **Ingest source:** `README/Papers/pdfs/an-interpretable-latency-model-for-speculative-decoding-in-llm-serving.pdf` ([PDF](https://arxiv.org/pdf/2605.15051))
> - **Source SHA-256:** `0931a308060bcd4ae8b125df515995cd3d2269edce8ff4170907ce5ae35c033e`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Decoding Speculative Decoding](./decoding-speculative-decoding.md) — Check whether more accepted tokens produce a wall-clock benefit under the same load.
- [Speculative Decoding: Performance or Illusion?](./speculative-decoding-performance-or-illusion.md) — Check whether more accepted tokens produce a wall-clock benefit under the same load.
- **Papers:** [Stacking LLM Inference Optimizations: When Individual Speedups Fail to Combine](./2026-billah-stacking-llm-inference-optimizations-when-individual.md) — cites this paper (arXiv:2605.15051)
- **Papers:** [Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding](./pando-noise-coupled-parallel-draft-trees-for-efficient-edge-speculative-decoding.md) — cites this paper (arXiv:2605.15051)

---

# An Interpretable Latency Model for Speculative Decoding in LLM Serving

| **Linghao Kong**<sup>∗</sup> | **Megan Flynn** | **Michael Peng** |
|---|---|---|
| MIT | Red Hat AI | MIT |
| `linghao@mit.edu` | `mflynn@redhat.com` | `mpeng19@mit.edu` |
| **Nir Shavit** | **Mark Kurtz** | **Alexandre Marques** |
| MIT, Red Hat AI | Red Hat AI | Red Hat AI |
| `shanir@mit.edu` | `mkurtz@redhat.com` | `almarque@redhat.com` |

_∗_ Part of this work was completed during an internship at Red Hat AI.

## Abstract

Speculative decoding (SD) accelerates large language model (LLM) inference by using a smaller draft model to propose multiple tokens that are verified by a larger target model in parallel. While prior work demonstrates substantial speedups in isolated or fixed-batch settings, the behavior of SD in production serving systems remains poorly understood: request load varies over time, and effective batch size emerges from the serving system rather than being directly controlled or observed. In this work, we develop a simple and interpretable latency model for SD in LLM serving. We infer effective batch size from request rate using Little’s Law and decompose per-request demand into load-independent and load-dependent components for prefill, drafting, and verification. We validate our model using extensive measurements from vLLM across verifier and drafter model sizes, prefill and decode lengths, request rates, draft lengths, and acceptance probabilities. The model accurately describes observed latency, explains why speedups often diminish as server load increases, and characterizes how draft length, acceptance rate, and verifier-drafter size shape latency across serving conditions, with implications for configuring SD in deployed systems. We further show how the framework extends to mixture of experts models, where sparse expert activation changes the effective service costs across load regimes. Together, our results provide a structured framework for understanding SD in real LLM serving systems.

## 1 Introduction

Modern large language models (LLMs) have achieved remarkable performance across a wide range of natural language understanding and generation tasks [Grattafiori et al., 2024, Yang et al., 2025]. However, inference costs remain an obstacle for practical deployment. As models scale to trillions of parameters, decoding becomes increasingly expensive: standard autoregressive generation requires sequential token-by-token computation, limiting throughput and increasing latency.

A large body of work aims to accelerate decoding without sacrificing model quality. One prominent approach is speculative decoding (SD), which uses an auxiliary, inexpensive draft model to propose multiple tokens, then validating them in parallel with a larger verifier model [Leviathan et al., 2023, Chen et al., 2023]. SD has since been improved via better draft models and verification strategies (e.g. PARD [An et al., 2025] and EAGLE [Li et al., 2024a,b, 2025]) and via complementary directions such as dynamic lookahead [Mamou et al., 2024]. In parallel, other acceleration methods seek to generate multiple tokens per forward pass through architectural changes (e.g. Medusa [Cai et al., 2024]) or via model-free parallel decoding strategies (e.g. Lookahead Decoding [Fu et al., 2024]).

Despite this progress, most SD evaluations are performed in simplified single-request or synchronous settings (batch size = 1) and do not reflect end-to-end behavior in realistic multi-user serving. At scale, SD interacts with system constraints that dominate practical performance.

For example, serving systems such as vLLM [Kwon et al., 2023] rely on techniques such as continuous batching and chunked prefill to improve GPU utilization. In such systems, however, batch size is not an experimentally tunable parameter. Rather it emerges dynamically from the request stream and scheduler, changing the critical path that determines end-to-end latency, which can substantially reduce the benefit of speculation or even make SD slower than vanilla decoding. Recent work has started to quantify these effects using metrics such as serving “goodput” [Liu et al., 2024], but a simple interpretable model for how SD scales with workload remains lacking.

Figure 1: Universal latency scaling across models and configurations. Measured end-to-end request latency $L$, normalized by $C_1$, plotted against normalized load $\mathrm{RPS} \times C_2$, for multiple models and multiple combinations of prefill/decode configurations. Despite differing absolute scales, all measurements collapse onto the expected curve $y = \frac{1}{1-x}$, validating the latency model (eq. (1), section 4.1).

In this paper, we study SD under realistic server load by sweeping request rate in an actual vLLM serving stack, where effective batch size is scheduler-dependent rather than directly exposed. We develop scaling trends for SD performance, focusing on how request rate, model size, acceptance rate $\alpha$, draft length $k$, and sequence length jointly shape latency across models. Concretely, our contributions are:

**Speculation-aware serving model** We derive an interpretable latency model for modern, feature-rich LLM servers and extend it to SD via a prefill/verify/draft cost decomposition. This makes explicit how $\alpha$ and $k$ affect the fixed and load-dependent costs that determine latency under load.

**Load-dependent speedup trends** We derive a closed-form expression for SD speedup as a function of server load, separating the low-load benefit of speculation from the load-dependent terms that dominate near saturation. This explains when speedup improves, erodes, or reverses under realistic serving load, and yields scaling trends across verifier size, drafter size, and sequence length.

**Extension across architectures** We show that the same framework generalizes beyond dense models by introducing a mixture of experts (MoE) aware correction based on expert coverage. This extension explains why sparse models deviate from dense latency scaling at low load and how increasing request rate or $k$ changes their SD behavior.

## 2 Related Work

**Speculative decoding** Speculative decoding accelerates autoregressive generation by using a lightweight draft model to propose multiple tokens that are then verified by a larger target model in parallel, reducing the number of expensive target-model decoding steps when draft tokens are accepted [Leviathan et al., 2023, Chen et al., 2023]. A growing line of work improves SD by training or adapting draft models and by designing better verification policies to increase acceptance rates and reduce verification overheads [Li et al., 2024a,b, 2025, An et al., 2025, Mamou et al., 2024]. In parallel, other approaches pursue multi-token generation per step via architectural changes (e.g., multiple decoding heads) [Cai et al., 2024] or via algorithmic decoding strategies that weaken sequential dependence without an explicit draft model [Fu et al., 2024]. Our work is complementary to these algorithmic advances. Rather than introducing a new SD variant, we model it as a serving-time system component and study how its latency and speedup change under load.

**LLM serving systems** Modern serving stacks rely on continuous batching, chunked prefill, and careful KV-cache management to increase GPU utilization and improve throughput. vLLM introduced PagedAttention as an efficient KV-cache management mechanism and is representative of state-of-the-art open serving systems [Kwon et al., 2023]. More broadly, recent systems work highlights that LLM inference performance depends strongly on how prefill and decode are scheduled, how memory is managed, and how concurrency is controlled under load [Agrawal et al., 2024]. Other work addresses scaling and disaggregation across hardware resources [Patel et al., 2024, Zhong et al., 2024]. SD has also been evaluated from a serving perspective. For example, Liu et al. [2024] optimize SD configurations with a system-level “goodput” objective and show that the best SD parameters depend on utilization and workload characteristics. Our analysis is aligned with this systems view, but aims to provide an interpretable descriptive model that explains when and why SD gains diminish or occasionally improve as a function of load, acceptance rate, draft length, and verifier-drafter pairing, without having to explicitly model the granular internals of modern LLM serving stacks.

**Queueing-based and systems-aware modeling** We build on classical queueing insights that relate average concurrency to arrival rate and latency via Little’s Law [Little et al., 1961]. In continuous-batching LLM servers, batch size is not directly controlled, but instead emerges from the interaction between request arrivals, scheduler decisions, and per-request service costs. Little’s Law provides a way to infer this effective batch size from measurable quantities, yielding a closed-form relationship between request rate and latency. Rather than assuming a particular hardware bottleneck, we model the stable pre-saturation operating regime of the server: from synchronous execution up to the onset of saturation, which we identify by preemption. This provides the foundation for our speculation-aware model, which connects SD algorithmic parameters to load-dependent end-to-end serving behavior.

## 3 Methodology

We use GuideLLM version 0.5.2 [Neural Magic, 2024] to drive a vLLM version 0.13.0 [Kwon et al., 2023] inference server under controlled load and collect end-to-end server-side latency measurements. For each configuration, GuideLLM first measures a synchronous baseline, issuing one request at a time. It then estimates the highest stable request rate before preemption using a throughput benchmark with many concurrent in-flight requests. Finally, it runs a series of eight evenly spaced constant RPS benchmarks between these two endpoints. In practice, we discard the final throughput ceiling, where latency becomes unstable as the server approaches saturation and begins to preempt requests. This produces a systematic sweep of nine total request rates, from synchronous execution to high-utilization, while excluding the unstable saturation boundary.

We sweep prefill and decode lengths over $\{256, 512, 768, 1024\}$ tokens, yielding 16 prefill–decode combinations, using simulated token inputs from Jane Austen’s _Pride and Prejudice_ [Austen, 1813]. For SD, we sweep verifier acceptance rates from 50% to 100% and draft lengths from 1 to 10 tokens, enforcing acceptance rates by overriding vLLM’s rejection sampling strategy. We evaluate Llama-3.1-8B-Instruct, Llama-3.1-70B-Instruct [Grattafiori et al., 2024], gpt-oss-20b [Agarwal et al., 2025], and the Qwen3 family [Yang et al., 2025]. Except for Llama-3.1-70B-Instruct, SD uses an EAGLE-3-style lightweight drafter [Li et al., 2025]. The MoE models gpt-oss-20b, Qwen3-30B-A3B, and Qwen3-235B-A22B are included to evaluate extensions to expert-routed architectures.

To demonstrate the generality of the formulation described here, we also analyzed vanilla SD, where an independent model is used to draft tokens. Specifically, we considered using a Llama-3.1-8B-Instruct drafter for Llama-3.1-70B-Instruct, and a Qwen3-1.7B drafter for Qwen3-14B. Since we focus on the more efficient EAGLE-3 SD, we analyze only 1024 tokens for both the prefill and decode length. At the time of writing, these two types of SD are the most stably supported in vLLM.

All experiments are conducted on a single NVIDIA A100 SXM GPU, except for Llama-3.1-70B-Instruct, which uses 4 NVIDIA A100 SXM GPUs, and Qwen3-235B-A22B, which uses 8 NVIDIA A100 SXM GPUs. To assess hardware robustness, we also evaluate the dense Qwen3 models on a single NVIDIA H100 GPU. We fit all latency models using SciPy `curve_fit` [Virtanen et al., 2020].

## 4 Analysis

### 4.1 Steady Server State Formulation of Latency

We first motivate our analysis with a simple latency model for realistic LLM inference servers under load. As stated earlier, in production-style systems such as vLLM, batch size is usually not an explicit control variable. Instead, requests are continuously admitted and scheduled, and the number of concurrently active sequences emerges from the interaction between arrival rate, service latency, KV-cache pressure, and scheduler decisions. Although these mechanisms are complex at the implementation level, we find that their average effect in the stable pre-saturation regime is well captured by a low-dimensional steady-state model.

Our model is inspired by roofline-style cost decompositions [Williams et al., 2009], separating latency into load-independent and concurrency-dependent costs. For example, a linear layer incurs fixed costs from preparing weights and batch-dependent costs from applying them to multiple activations. We apply this abstraction to end-to-end request latency: $L = C_1 + B \times C_2$, where $C_1$ is load-independent and $C_2$ is the marginal cost per effective batch element. These coefficients should be interpreted as effective system-level quantities: they absorb the average effects of scheduling, batching, and model execution rather than describing any single kernel or serving mechanism in isolation.

Although $B$ is not directly revealed, Little’s Law [Little et al., 1961] relates it to measurable quantities. In a stable system, the long-term average number of active requests equals the request arrival rate multiplied by the average time each request spends in the system: $B = \mathrm{RPS} \times L$. Substituting this into the latency model yields a closed-form expression for latency as a function of request rate:

$$
L = C_1 + \mathrm{RPS} \times L \times C_2 \;\Rightarrow\; L = \frac{C_1}{1 - \mathrm{RPS} \times C_2}
\tag{1}
$$

This formulation is not intended to describe the saturation boundary, where preemption and scheduler effects can cause latency to vary sharply. Instead, we fit and evaluate it from synchronous execution up to the onset of saturation. Within this stable pre-saturation regime, the model accurately captures the average end-to-end request latency behavior of non-speculative serving across model sizes, architectures, and sequence lengths (fig. 1). This empirical convergence provides the foundation for our subsequent analysis of SD. MoE models exhibit a systematic deviation at low load, with lower than predicted synchronous latency; we return to and explain this behavior in section 4.6.

### 4.2 Speculative Decoding Follows Little’s Law

We now fit the steady-state latency formulation from eq. (1) to SD. Here, we fit one separate model per acceptance rate and draft length configuration, in addition to the previous combinations of prefill and draft length. Across all models, prefill–decode combinations, and SD settings, the normalized latencies once again collapse onto the same steady-state curve (with MoEs again showing deviation that is analyzed in section 4.6) indicating that SD preserves the underlying serving dynamics (fig. 2a).

Figure 2: Configuration-dependent latency and speedup behavior under SD. (a) Per-configuration fits collapse onto the Little’s-Law form in eq. (1), suggesting that SD rescales effective service parameters without changing the underlying load–latency relationship. “70B+8B” and “14B+1.7B” denote vanilla SD with independent drafters; all other models use EAGLE-3 SD. (b) For Qwen3-8B at 1024 prefill and decode tokens, $C_{1,R} < 1$ across settings, while $C_{2,R} > 1$ except at very high acceptance rates, explaining why speedup often erodes under load.

### 4.3 Modeling Speedup via Speculative Decoding

Because both autoregressive models and models augmented with SD are well described by the same closed-form structure, we can express the expected speedup as the ratio of their modeled latencies. Let $L_D = \frac{C_{1,D}}{1 - \mathrm{RPS} \times C_{2,D}}$ be the end-to-end request latency of serving a dense model and let $L_{SD} = \frac{C_{1,SD}}{1 - \mathrm{RPS} \times C_{2,SD}}$ be the latency of serving a model with SD. The speedup attainable with SD is therefore described by the following equation, with the full derivation in section A.1:

$$
\begin{aligned}
\mathrm{Speedup} = \frac{L_D}{L_{SD}} &= \frac{1}{C_{1,R}} \times \left(1 + (1 - C_{2,R}) \times \frac{r}{1 - r}\right) \\
C_{1,R} = \frac{C_{1,SD}}{C_{1,D}}, \quad C_{2,R} &= \frac{C_{2,SD}}{C_{2,D}}, \quad r = \mathrm{RPS} \times C_{2,D}
\end{aligned}
\tag{2}
$$

This decomposition makes the roles of the parameters explicit. $C_{1,R}$ acts as a multiplicative modulator of speedup, setting the zero-load limit to $1/C_{1,R}$, which reflects the cost of fixed latency components under SD relative to dense decoding. Load dependence enters through the hyperbolic factor $\frac{r}{1-r}$, capturing the rapid growth of latency effects toward saturation. The sign of the load effect is controlled only by $1 - C_{2,R}$, as $\frac{r}{1-r}$ is nonnegative. Consequently, speedup increases with load when $C_{2,R} < 1$, indicating that SD reduces load-dependent service demand, and decreases with load when $C_{2,R} > 1$, matching the common observation that SD benefits erode at high utilization.

Examining the dependence of $C_{1,R}$ and $C_{2,R}$ for a fixed prefill-decode configuration (fig. 2), we find that $C_{1,R}$ is always below 1, consistent with observations that SD performs well in the synchronous regime: several load-independent costs (e.g., weight loading) are amortized across fewer verifier steps. $C_{2,R}$ behavior is more nuanced. For (often unrealistically) high acceptance rates, we observe $C_{2,R} < 1$, implying that speedup increases with load. However, for many acceptance-rate and draft-length settings, $C_{2,R} > 1$, indicating that speedup diminishes with utilization. Increasing draft length also generally increases $C_{2,R}$, exacerbating this erosion of speedup at high load.

Figure 3: The minimum possible fixed and load-variable cost ratios across prefill and decode configurations. For $\alpha \in \{50\%, 70\%, 90\%\}$, we show the minimum values of $C_{1,R}$ and $C_{2,R}$, and also inscribe which draft length yielded that minimum value. Other $\alpha$ shown in fig. 10.

Next, we consider all prefill-decode settings simultaneously. For each setting and acceptance rate, we compute the minimum values of $C_{1,R}$ and $C_{2,R}$ over all draft lengths. This again shows that $C_{1,R}$ remains consistently below 1, whereas $C_{2,R}$ typically exceeds 1 even in its most favorable configuration for a given acceptance rate. Thus, speedup generally decreases with load, with the exception of the highest-$\alpha$ regimes, where $C_{2,R}$ can fall below 1 (fig. 3).

The draft length that minimizes $C_{1,R}$ is also consistently much larger than the draft length that minimizes $C_{2,R}$. This reflects an inherent trade-off in SD. At low load, latency is dominated by the batch-independent term, so larger $k$ can be beneficial by amortizing verifier overhead over more accepted tokens, improving $C_{1,R}$. In contrast, under load the batch-amplified term becomes dominant, and a large $k$ worsens $C_{2,R}$, causing speedup to erode more rapidly with load. Thus, draft lengths optimized for batch size = 1 performance are generally suboptimal for high throughput, emphasizing the need for a model that can describe performance across both load and SD configurations.

### 4.4 Latency Model of Speculative Decoding Across Configurations

To move beyond speedup trends and toward a model of speedup, we first ask whether the same closed-form latency model (eq. (1)) can be fit across all acceptance rates and draft lengths for a fixed system configuration. In this setting, the model fails to capture the observed behavior, suggesting that SD parameters change the effective serving relationship (fig. 4a).

Figure 4: Speculative decoding induces configuration-dependent latency costs which a single speculation-aware cost model effectively captures. (a) Forcing all acceptance rates and draft lengths to share a single $(C_1, C_2)$ yields poor fits, indicating that SD alters effective service demand. (b) Fitted parameters for Qwen3-8B vary systematically with acceptance rate $\alpha$ and draft length $k$, motivating a speculation-aware cost model. This was modeled at 1024 prefill and 1024 decode tokens. (c) A single speculation-aware cost model describes effective latency parameters across all acceptance rate and draft length combinations using $C_{1,\mathrm{EFF}}$ and $C_{2,\mathrm{EFF}}$. (d) $C_{1,\mathrm{EFF}}$ and $C_{2,\mathrm{EFF}}$ closely match the $C_1$ and $C_2$ parameters for a latency model following eq. (1) fitted per $\alpha$ and $k$ combination.

However, as shown before, when fit a separate model for each acceptance rate and draft length, the fit improves substantially, indicating that the underlying model remains valid but with parameters that depend on speculation behavior (fig. 2a). In particular, distinct trends emerge within each configuration: higher $\alpha$ consistently reduces the effective $C_1$ and $C_2$ costs, whereas the impact of $k$ exhibits a more nuanced dependence (fig. 4b). This observation motivates a refined model that explicitly accounts for how the mechanisms of SD affect per-request service demand.

We begin with a per-cycle view of SD. Conceptually, we split latency into prefill ($c_p$), verification ($c_v$), and drafting ($c_d$) components. After the prefill stage, each decoding cycle consists of two phases: a draft phase, in which the drafter model generates $k$ candidate tokens sequentially, and a verify phase, in which the verifier model evaluates these candidates in parallel. The latency of a single SD cycle can therefore be expressed as $c_v + k \times c_d$, where $c_v$ denotes the verifier latency and $c_d$ the latency of the drafter. For an expected acceptance length of $E$, each decode step is amortized over the $E$ tokens. Therefore, the total number of SD cycles required, on average, is $\frac{1}{E}$ cycles.

Under this decomposition, the effective load-independent cost can be written as $C_{1,\mathrm{EFF}} = c_{1,p} + \frac{1}{E}(c_{1,v} + k \times c_{1,d})$, where $c_{1,p}$, $c_{1,v}$, and $c_{1,d}$ denote the fixed prefill, verification, and drafting costs, respectively. Similarly, the effective load-dependent cost is $C_{2,\mathrm{EFF}} = c_{2,p} + \frac{1}{E}(c_{2,v} + k \times c_{2,d})$, where $c_{2,p}$, $c_{2,v}$, and $c_{2,d}$ capture the corresponding load-dependent service demands. We model the acceptance process by assuming a constant, per-token acceptance probability $\alpha$, independent of previously accepted tokens [Leviathan et al., 2023, Li et al., 2024a, An et al., 2025, Chen et al., 2023]. The expected number of accepted tokens $E$ per SD cycle is then $E = \frac{1-\alpha^{k+1}}{1-\alpha}$.

Although each verification step evaluates $k$ candidate tokens, our measurements do not show a strong linear dependence of the load-dependent verification coefficient on $k$. Instead, the effect of increasing draft length is better captured by the explicit drafting term $kc_{2,d}$, while the verifier contribution remains approximately constant across draft lengths. We therefore treat $c_{2,v}$ as independent of $k$ in the load-dependent cost model.

Substituting these effective costs into the closed-form latency expression yields:

$$
L = \frac{c_{1,p} + \frac{1}{E}(c_{1,v} + k \times c_{1,d})}{1 - \mathrm{RPS} \times \left(c_{2,p} + \frac{1}{E}(c_{2,v} + k \times c_{2,d})\right)}
\tag{3}
$$

This formulation makes explicit how SD reshapes the fixed and load-dependent components of latency through $E$. In particular, speculation reduces the effective number of verifier decode steps while introducing additional draft computation, resulting in a tradeoff governed jointly by $k$ and $E$.

When incorporating SD parameters into the end-to-end request latency model, the unified serving relationship is recovered across all acceptance rates and draft lengths: configurations no longer diverge when expressed in terms of the effective fixed and load-dependent costs (fig. 4c). To quantify this agreement, we compare the effective fixed-cost and batch-dependent coefficients $C_{1,\mathrm{EFF}}$ and $C_{2,\mathrm{EFF}}$ against the values of $C_1$ and $C_2$ obtained by fitting the basic request latency model separately for each configuration. We find close agreement between the two across all settings, indicating that the proposed reparameterization accurately captures how SD reshapes per-request costs (fig. 4d).

This also suggests a direct deployment use case of the model: because $k$ is a small bounded integer, a serving system can inexpensively estimate the current $\alpha$ and $\mathrm{RPS}$, predict latency for each feasible $k$, and choose the best value as load or acceptance behavior changes. We further show that the model fits H100 measurements (section A.6) and remains a good approximation for p95 latency and for p99 latency, especially on larger models (section A.5), leaving full distributional modeling to future work.

### 4.5 Scaling of Latency Coefficients

We fit eq. (3) to the Qwen3 model family, using a separate latency model for each prefill/decode configuration and pooling measurements across acceptance rates and draft lengths. For Qwen3-8B and Qwen3-14B, we also construct two-, three-, and four-layer drafters in addition to the standard single-layer EAGLE-3 drafter [Li et al., 2025]. This lets us study how $c_{1,p}$, $c_{1,v}$, $c_{1,d}$, $c_{2,p}$, $c_{2,v}$, and $c_{2,d}$ scale with verifier size, drafter size, and sequence lengths.

Figure 5: Scaling of SD latency costs with verifier and drafter sizes. A speculation-aware latency model following eq. (3) is fit for each model in the Qwen3 family per prefill and decode combination, but across all $\alpha$ and $k$.

**Fixed-cost coefficients** The prefill fixed-cost coefficient $c_{1,p}$ scales roughly linearly with verifier size. It exhibits higher variance and mild non-monotonicity for smaller models, likely because it absorbs batch-size–independent effects such as kernel selection, parallelism choices, and measurement noise. Nevertheless, the dominant trend is linear, especially for medium and large models.

The verifier fixed-cost coefficient $c_{1,v}$ is nearly perfectly linear in verifier parameter count and is largely invariant across prefill/decode configurations. This is expected because $c_{1,v}$ captures per-request overheads dominated by model-size–dependent work, such as weight movement and kernel setup, rather than token-length effects.

The drafter fixed-cost coefficient $c_{1,d}$ similarly scales approximately linearly with drafter parameter count. Deviations are largest when paired with Qwen3-32B, likely due to GPU memory constraints. Increasing drafter depth for Qwen3-8B and Qwen3-14B avoids this bottleneck and confirms the near-linear scaling with drafter size, which is more apparent with Qwen3-32B omitted (fig. 9).

**Load-dependent coefficients** The prefill load-dependent coefficient $c_{2,p}$ forms approximately linear trends in verifier size, with slopes increasing for longer prefill lengths. Thus, prefill length mainly rescales the load-dependent cost while preserving linear dependence on model size, suggesting a separable structure further modeled in fig. 6.

The verifier load-dependent coefficient $c_{2,v}$ also scales roughly linearly with verifier size, but depends on both prefill and decode lengths. For fixed prefill length, longer decode lengths increase the slope without changing the linear dependence on model size. Thus, sequence lengths modulate the magnitude of the cost, while model-size scaling remains linear.

The drafter load-dependent coefficient $c_{2,d}$ scales approximately linearly with drafter parameter count. As with $c_{1,d}$, the main deviations occur for drafters paired with Qwen3-32B due to memory constraints. Larger drafters paired with smaller verifiers maintain near-linear scaling, indicating that the trend is intrinsic to drafter size (fig. 9).

**Length dependence and generalizability** For each Qwen model, $c_{2,p}$ is approximately linear in prefill length, with model-specific slopes (fig. 6). Thus, longer prompts primarily increase the magnitude of the load-dependent prefill cost without changing its scaling form.

For $c_{2,v}$, decode attention cost grows with context length. At decode step $i$, attention scales with prefill length $+ i$, so the average per-token decode cost scales as: prefill length $+ \frac{1}{2}$ decode length. This effective token count yields near-linear scaling across model sizes and provides a compact model for verifier load-dependent cost (fig. 6). As shown in fig. 14, the same qualitative scaling trends hold on an NVIDIA H100, suggesting that the structure of the coefficient model is robust across GPU architectures even though the fitted values change.

Figure 6: Scaling of SD latency costs with prefill and decode lengths. Same latency models were used as in fig. 5.

| $n$ | 0.6B | 1.7B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| $c_{2,p}$ | | | | | |
| 1 | 0.414 | 0.644 | 0.988 | 0.998 | 0.978 |
| 2 | 0.407 | 0.639 | 0.988 | 0.998 | 0.977 |
| 4 | 0.384 | 0.625 | 0.987 | 0.998 | 0.977 |
| $c_{2,v}$ | | | | | |
| 1 | 0.625 | 0.774 | 0.971 | 0.993 | 0.985 |
| 2 | 0.621 | 0.771 | 0.971 | 0.993 | 0.985 |
| 4 | 0.610 | 0.763 | 0.970 | 0.993 | 0.985 |

Figure 7: Leave-$n$-out analysis for Qwen3.

To assess predictive generalization, we perform a leave-$n$-out analysis over the 16 prefill/decode configurations for the key load-dependent terms $c_{2,p}$ and $c_{2,v}$. For each verifier, we hold out all subsets of $n \in \{1, 2, 4\}$ configurations, fit the coefficient scaling trends on the remaining configurations, and use them to predict the held-out coefficients. The held-out predictive $R^2$ remains close to the full-data fit, especially for larger models (fig. 7). These results suggest that the observed coefficient trends are not merely descriptive fits to measured settings, but retain predictive accuracy for unseen sequence-length configurations.

### 4.6 A Mixture of Experts Aware Latency Model

When fitting MoE models with the same latency model, we find consistently lower latency than predicted for synchronous non-speculative serving. This is expected for sparse experts: at low effective batch size, only a small fraction of experts is activated and loaded, reducing compute and memory traffic relative to dense models. As load increases, more distinct experts are activated, and these savings diminish. Thus, coefficients that are batch-size independent for dense models become load-dependent for MoEs. This gives low latency at light load but rapidly increasing cost under high concurrency, consistent with prior observations on MoE serving difficulty [Huang et al., 2023].

We capture this effect with an expert-coverage factor $\phi \in [0, 1]$, the expected fraction of experts activated in a step $\phi(T) = 1 - \left(1 - \frac{m}{M}\right)^T$, where $m$ is the number of experts selected per token, $M$ is the total number of experts, and $T$ is the effective routed-token count. This formulation comes from the fact that under independent uniform routing, an expert is never selected with probability $\left(1 - \frac{m}{M}\right)^T$. In the non-speculative setting, we approximate $T \approx B = \mathrm{RPS} \times L$. We decompose $C_1$ and $C_2$ into low-coverage costs $C_{1,u}, C_{2,u}$ and saturation increments $C_{1,s}, C_{2,s}$. The MoE-aware latency model is

$$
L = \frac{C_{1,u} + \phi C_{1,s}}{1 - \mathrm{RPS}\,(C_{2,u} + \phi C_{2,s})}
\tag{4}
$$

This substantially improves MoE fit, especially at low load where sparse activation is strongest. On the lower-load half of the RPS sweep, $R^2$ improves from $0.902$ to $0.997$ for gpt-oss-20b, from $0.830$ to $0.976$ for Qwen3-30B-A3B, and from $0.906$ to $0.989$ for Qwen3-235B-A22B.

The same effect appears under SD. With short drafts, the verifier processes few tokens per speculative step and activates fewer experts, yielding lower latency than dense scaling predicts. As draft length grows, verifier work and expert coverage increase, making MoE latency closer to dense-model scaling. This interaction explains both the initial deviation and its reduction at larger draft lengths, and may also help explain why MoE speculative speedup underperforms at batch size 1 [Li et al., 2024a].

For SD, we apply the same correction to the verifier terms in Equation 3. Since verifier expert coverage depends on verifier work per speculative step, we use $T \approx \mathrm{RPS} \times L \times k$, yielding $\phi(T) = 1 - \left(1 - \frac{m}{M}\right)^{\mathrm{RPS} \times L \times k}$.

Substituting this into the verifier coefficients gives

$$
L = \frac{c_{1,p} + \frac{1}{E}(c_{1,v,u} + \phi c_{1,v,s} + kc_{1,d})}{1 - \mathrm{RPS}\left(c_{2,p} + \frac{1}{E}(c_{2,v,u} + \phi c_{2,v,s} + kc_{2,d})\right)}
\tag{5}
$$

This again improves the fit over the original model, with the largest gains at low utilization (fig. 8).

Figure 8: MoE-aware SD latency model improves fit. Compared to the original speculation-aware model, the MoE-aware extension that accounts for load-dependent expert coverage better captures the observed latency behavior, with the largest improvements at low request rates and short draft lengths where sparse expert activation reduces effective verifier cost.

## 5 Conclusion and Limitations

We present an interpretable framework for modeling speculative decoding under continuous-batching LLM serving. By sweeping request rate in a live serving system and using Little’s Law to infer effective concurrency, we model latency in the stable pre-saturation regime without treating batch size as an exposed control. SD is incorporated through a prefill/verify/draft cost decomposition, which explains how acceptance rate and draft length reshape fixed and load-dependent latency costs. The model explains a central empirical pattern: SD often provides its largest gains at low load, but speedup erodes as request rate increases unless acceptance rate is sufficiently high. This occurs because speculation typically reduces fixed costs while increasing load-dependent costs, making draft lengths that perform well at batch size one suboptimal under realistic serving load. The fitted coefficients also exhibit structured scaling with model size and sequence length, and the framework extends to MoE models by accounting for sparse expert coverage.

Our study focuses on SD as implemented in current vLLM serving pipelines. Because the model abstracts speculation through the draft-verify cycle, we expect it to extend to other SD variants, though mechanisms such as adaptive drafting or tree verification may introduce additional cost terms. The fitted coefficients are also system-dependent, and different GPUs, parallelism strategies, schedulers, or serving engines may change their numerical values. We therefore view the model as a lightweight profiling framework rather than a universal set of constants: users can measure a small number of configurations on their own stack and assess how SD speedups change with load. Finally, the model targets the stable pre-saturation regime and mean latency. We exclude the saturation boundary, where preemption makes latency unstable. Future work should extend the framework to latency distributions, preemption dynamics, bursty workloads, and broader serving stacks.

Overall, our results suggest that SD should be evaluated and tuned under request-rate load, not only in isolated or fixed-batch settings. The proposed model provides a lightweight framework for assessing when speculation helps, diagnosing when speedup erodes, and reasoning about verifier, drafter, draft length, and architecture choices in deployed serving systems.

## Acknowledgments

The authors would like to thank Dan Alistarh, Michael Goin, Eldar Kurtic, Dipika Sikka, and Keisuke Kamahori for their helpful discussions and valuable feedback.

This project was supported by an MIT-IBM Watson AI Lab grant.

## References

- Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K Arora, Yu Bai, Bowen Baker, Haiming Bao, et al. gpt-oss-120b & gpt-oss-20b model card. _arXiv preprint arXiv:2508.10925_, 2025.
- Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav Gulavani, Alexey Tumanov, and Ramachandran Ramjee. Taming {Throughput-Latency} tradeoff in {LLM} inference with {Sarathi-Serve}. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pages 117–134, 2024.
- Zihao An, Huajun Bai, Ziqiong Liu, Dong Li, and Emad Barsoum. Pard: Accelerating llm inference with low-cost parallel draft model adaptation. _arXiv preprint arXiv:2504.18583_, 2025.
- Jane Austen. _Pride and Prejudice_. 1813.
- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads. _arXiv preprint arXiv:2401.10774_, 2024.
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_, 2023.
- Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang. Break the sequential dependency of llm inference using lookahead decoding. _arXiv preprint arXiv:2402.02057_, 2024.
- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The llama 3 herd of models. _arXiv preprint arXiv:2407.21783_, 2024.
- Haiyang Huang, Newsha Ardalani, Anna Sun, Liu Ke, Hsien-Hsin S Lee, Anjali Sridhar, Shruti Bhosale, Carole-Jean Wu, and Benjamin Lee. Towards moe deployment: Mitigating inefficiencies in mixture-of-expert (moe) inference. _arXiv preprint arXiv:2303.06182_, 2023.
- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the 29th Symposium on Operating Systems Principles_, pages 611–626, 2023.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning_, pages 19274–19286. PMLR, 2023.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle: Speculative sampling requires rethinking feature uncertainty. _arXiv preprint arXiv:2401.15077_, 2024a.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle-2: Faster inference of language models with dynamic draft trees. _arXiv preprint arXiv:2406.16858_, 2024b.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle-3: Scaling up inference acceleration of large language models via training-time test. _arXiv preprint arXiv:2503.01840_, 2025.
- John DC Little et al. A proof for the queuing formula. _Operations research_, 9(3):383–387, 1961.
- Xiaoxuan Liu, Jongseok Park, Langxiang Hu, Woosuk Kwon, Zhuohan Li, Chen Zhang, Kuntai Du, Xiangxi Mo, Kaichao You, Alvin Cheung, et al. Turbospec: Closed-loop speculation control system for optimizing llm serving goodput. _arXiv preprint arXiv:2406.14066_, 2024.
- Jonathan Mamou, Oren Pereg, Daniel Korat, Moshe Berchansky, Nadav Timor, Moshe Wasserblat, and Roy Schwartz. Dynamic speculation lookahead accelerates speculative decoding of large language models. _arXiv preprint arXiv:2405.04304_, 2024.
- Inc. Neural Magic. Guidellm: Scalable inference and optimization for large language models. https://github.com/neuralmagic/guidellm, 2024.
- Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, and Ricardo Bianchini. Splitwise: Efficient generative llm inference using phase splitting. In _2024 ACM/IEEE 51st Annual International Symposium on Computer Architecture (ISCA)_, pages 118–132. IEEE, 2024.
- Pauli Virtanen, Ralf Gommers, Travis E. Oliphant, Matt Haberland, Tyler Reddy, David Cournapeau, Evgeni Burovski, Pearu Peterson, Warren Weckesser, Jonathan Bright, Stéfan J. van der Walt, Matthew Brett, Joshua Wilson, K. Jarrod Millman, Nikolay Mayorov, Andrew R. J. Nelson, Eric Jones, Robert Kern, Eric Larson, C J Carey, ˙Ilhan Polat, Yu Feng, Eric W. Moore, Jake VanderPlas, Denis Laxalde, Josef Perktold, Robert Cimrman, Ian Henriksen, E. A. Quintero, Charles R. Harris, Anne M. Archibald, Antônio H. Ribeiro, Fabian Pedregosa, Paul van Mulbregt, and SciPy 1.0 Contributors. SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. _Nature Methods_, 17:261–272, 2020. doi: 10.1038/s41592-019-0686-2.
- Samuel Williams, Andrew Waterman, and David Patterson. Roofline: an insightful visual performance model for multicore architectures. _Communications of the ACM_, 52(4):65–76, 2009.
- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_, 2025.
- Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. {DistServe}: Disaggregating prefill and decoding for goodput-optimized large language model serving. In _18th USENIX Symposium on Operating Systems Design and Implementation (OSDI 24)_, pages 193–210, 2024.

## A Appendix

### A.1 Derivation of speedup under speculative decoding

Let $L_D = \frac{C_{1,D}}{1 - \mathrm{RPS} \times C_{2,D}}$ be the latency of serving a dense model, along with its associated costs, and let $L_{SD} = \frac{C_{1,SD}}{1 - \mathrm{RPS} \times C_{2,SD}}$ be the latency of serving a model with speculative decoding. The speedup attainable with speculative decoding is therefore described by:

$$
\begin{aligned}
\mathrm{Speedup} &= \frac{L_D}{L_{SD}} \\
&= \frac{C_{1,D}}{1 - \mathrm{RPS} \times C_{2,D}} \times \frac{1 - \mathrm{RPS} \times C_{2,SD}}{C_{1,SD}} \\
&= \frac{C_{1,D}}{C_{1,SD}} \times \frac{1 - \mathrm{RPS} \times C_{2,SD}}{1 - \mathrm{RPS} \times C_{2,D}} \\
&= \frac{C_{1,D}}{C_{1,SD}} \times \frac{1 - \mathrm{RPS} \times C_{2,D} + \mathrm{RPS} \times (C_{2,D} - C_{2,SD})}{1 - \mathrm{RPS} \times C_{2,D}} \\
&= \frac{C_{1,D}}{C_{1,SD}} \times \left(\frac{\mathrm{RPS} \times (C_{2,D} - C_{2,SD})}{1 - \mathrm{RPS} \times C_{2,D}} + 1\right) \\
&= \frac{C_{1,D}}{C_{1,SD}} \times \left(\frac{C_{2,D} \times \mathrm{RPS} \times (C_{2,D} - C_{2,SD})}{C_{2,D} \times (1 - \mathrm{RPS} \times C_{2,D})} + 1\right) \\
&= \frac{C_{1,D}}{C_{1,SD}} \times \left(\frac{C_{2,D} - C_{2,SD}}{C_{2,D}} \times \frac{\mathrm{RPS} \times C_{2,D}}{1 - \mathrm{RPS} \times C_{2,D}} + 1\right) \\
&= \frac{C_{1,D}}{C_{1,SD}} \times \left(1 + \left(1 - \frac{C_{2,SD}}{C_{2,D}}\right) \times \frac{\mathrm{RPS} \times C_{2,D}}{1 - \mathrm{RPS} \times C_{2,D}}\right) \\
\mathrm{Speedup} &= \frac{1}{C_{1,R}} \times \left(1 + (1 - C_{2,R}) \times \frac{r}{1 - r}\right)
\end{aligned}
\tag{6}
$$

$$
C_{1,R} = \frac{C_{1,SD}}{C_{1,D}}, \quad C_{2,R} = \frac{C_{2,SD}}{C_{2,D}}, \quad r = \mathrm{RPS} \times C_{2,D}
$$

### A.2 Scaling speculative decoding without Qwen3-32B

We fit eq. (3) to all models as before but exclude Qwen3-32B to better visualize the scaling trends of $c_{1,d}$ and $c_{2,d}$, as discussed previously (section 4.5). $c_{1,d}$ and $c_{2,d}$ conform much more closely to a linear relationship with drafter parameter count.

Figure 9: Scaling of speculative decoding latency costs with verifier and drafter sizes.

### A.3 Additional minimum cost ratios

We show the minimum $C_{1,R}$ and $C_{2,R}$ values attainable for Qwen3 8B for more $\alpha$ values, extending fig. 3.

Figure 10: The minimum possible fixed and load-variable cost ratios across prefill and decode configurations. For acceptance rates from 50% to 90%, we show the minimum values of $C_{1,R}$ and $C_{2,R}$, and also inscribe which draft length yielded that minimum value.

### A.4 Additional parameter variation for the simple latency model

We show additional systematic variation of $C_1$ and $C_2$ after each individual speculative decoding configuration is fit by eq. (1) for Qwen3 14B and Qwen3 32B.

Figure 11: Speculative decoding induces configuration-dependent latency costs. (a) Forcing all acceptance rates and draft lengths to share a single $(C_1, C_2)$ yields poor fits, indicating that speculative decoding alters effective service demand, while allowing configuration-specific parameters restores the steady-state latency relationship. Fitted parameters for Qwen3-8B (b), Qwen3-14B (c), and Qwen3-32B (d) vary systematically with acceptance rate $\alpha$ and draft length $k$, motivating a speculation-aware cost model. (b-d) were modeled at 1024 prefill and 1024 decode tokens.

### A.5 Model robustness for tail latency

Our model in eq. (3) is designed for mean latency, since it uses an equilibrium assumption with effective load independent and dependent costs. To assess if this applies to the tail, we refit the model using p95 and p99 end-to-end request latency in place of mean latency and measure the $R^2$ agreement between modeled and observed latency.

Figure 12: Speculation-aware latency model using p95 latency rather than mean latency.

Figure 13: Speculation-aware latency model using p99 latency rather than mean latency.

These results suggest that the same steady-state structure remains a good approximation for p95 latency, and for p99 in larger models. We thus view our model as robust to moderate tails. Extending the framework to explicitly model latency distributions is an important direction for future work.

### A.6 Model robustness in different hardware

We repeated our experiments on an NVIDIA H100 to test whether the same serving structure holds across GPU architectures. To keep this additional study lightweight, we used a subset of the original prefill/decode settings, about half of the 16 combinations in the main paper. This serves both as a cross-hardware check and as a test of whether the model remains accurate when fit with less data.

We first fit the H100 measurements with eq. (3) and evaluate goodness of fit on the Qwen3 family of models. Even with this subset, the fit remains strong:

| | 0.6B | 1.7B | 8B | 14B | 32B |
|---|---|---|---|---|---|
| $R^2$ | 0.998 | 0.996 | 0.992 | 0.997 | 0.998 |

Table 1: Speculation-aware latency model performance for Qwen3 family on an H100.

These results suggest that the same speculation-aware latency model continues to describe the data accurately on an H100.

We also repeated the coefficient scaling experiment on an H100, focusing on the key load-dependent terms $c_{2,p}$ and $c_{2,v}$. The predictive fit $R^2$ is again strong, particularly for the larger models, matching the qualitative trend observed on the A100.

Figure 14: Speculation-aware latency model scaling behavior for Qwen3 family on an H100.

Overall, these H100 results support the same conclusion as in the main paper. While changing hardware alters the fitted coefficient values, the underlying load-latency relationship and scaling structure remain the same.
