# CORE-DRAFT: Cost-Reward Modeling for Draft Length Routing in Batched Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Zezhen Ding, Zean Han, Ruihan Lin, Jiheng Zhang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-05
> - **Identifier:** arXiv:2612.06332v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.06332v1)
> - **Ingest source:** `README/Papers/pdfs/core-draft-cost-reward-modeling-for-draft-length-routing-in-batched-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2612.06332))
> - **Source SHA-256:** `afe1c339bdb3501969906d46c6f9d9ba0cf3308b945c30e6310067b65c7cd516`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving](./nightjar-dynamic-adaptive-speculative-decoding-for-large-language-models-serving.md) — Compare speculation depth under changing batch pressure.
- [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](./padding-aware-adaptive-speculative-decoding-for-efficient-deterministic-llm-serving.md) — Compare speculation depth under changing batch pressure.
- [TETRIS: Optimal Draft Token Selection for Batch Speculative Decoding](./tetris-optimal-draft-token-selection-for-batch-speculative-decoding.md) — Contrast per-request proposal budgets with a shared draft length.

---

# CORE-DRAFT: Cost-Reward Modeling for Draft Length Routing in Batched Speculative Decoding

Zezhen Ding*, Zean Han*, Ruihan Lin†, Jiheng Zhang

The Hong Kong University of Science and Technology

zdingah@connect.ust.hk, zhanax@connect.ust.hk, rlinah@connect.ust.hk, jiheng@ust.hk

## Abstract

Autoregressive large language model decoding advances one token per target-model step, leaving little parallel work within each request. Speculative decoding improves utilization by drafting multiple future tokens and verifying them together. However, the situation changes in large batches. Vanilla decoding already provides substantial parallelism across requests. Longer drafts then add work to the shared verification pass, while their marginal benefit becomes smaller. This makes draft-length selection a batch-level cost-reward tradeoff rather than an independent per-request choice. This work introduces CORE-DRAFT, a cost-reward framework for draft length routing in batched speculative decoding. At each verification iteration, CORE-DRAFT estimates the latency of each candidate batch action from workload features, and estimates each request’s expected token progress from the draft model’s token probabilities. It then solves a fractional optimization problem that chooses draft lengths for all active requests, jointly deciding both the size of the verification workload and its allocation across the batch. End-to-end evaluations across multiple target models and diverse datasets show that CORE-DRAFT improves over a fixed 16-token draft-length policy on average for all target models at batch size 32, with 12.2%–44.6% throughput gains.

## 1 Introduction

Speculative decoding accelerates autoregressive generation by using a draft model to propose candidate tokens and a target model to verify them in parallel. The method can reduce the number of expensive target-model iterations, but its performance depends heavily on the draft length. A larger draft length lets the target model verify more drafted tokens per iteration, but it also increases verification workload and can waste work when the draft prefix is rejected early.

*Equal contribution. † Corresponding author.

This tradeoff becomes sharper in batched serving. With a single request, a longer draft can expose otherwise unused parallelism by verifying multiple candidate tokens in one target pass. With many concurrent requests, vanilla batched decoding already exposes substantial parallelism across requests. The extra benefit from adding more draft tokens is therefore smaller, while the verification pass remains shared because longer drafts increase the target workload paid by the whole batch. A draft length that is beneficial in isolation can therefore be suboptimal under high concurrency.

This work asks whether a serving system should choose draft lengths dynamically for each verification iteration. In a batched system, each request may have different local predictability. Some requests can benefit from longer draft lengths, while others may be better served by shorter drafts or normal decoding. At the same time, all requests in the batch share one target verification pass. This leads to a resource allocation problem. Figure 1 illustrates this batch-level routing view. The router chooses one draft length per request while accounting for the iteration latency induced by the shared verification workload, with the goal of maximizing expected output tokens per unit verification time.

Recent adaptive speculative decoding methods route among drafters, speculation lengths, or tree configurations based on online feedback (Hou et al., 2025; Wu et al., 2025a; Wang and Zhou, 2026; Hu et al., 2026). These methods show the value of system-aware adaptation, but they often make per-request decisions or assume that the system has already fixed a verification-work budget. Batched serving requires a different decision. The router must decide not only which requests deserve more speculation, but also how large the shared verification workload should be in the first place.

We take a deliberately local view of this problem. Rather than attempting to optimize the entire lifetime of a serving queue, CORE-DRAFT optimizes one target-model verification iteration at a time. At the beginning of an iteration, the batch membership is fixed and each request has a routing context derived from its recent decoding state. The router chooses a draft length for each request. These choices determine a shared verification workload and a request-specific distribution over accepted tokens. The objective is therefore the expected single-iteration throughput, defined as useful generated tokens divided by the latency of that verification iteration.

Figure 1: Overview of CORE-DRAFT batch-level draft-length routing.

Our main contributions and findings are:

- We formulate CORE-DRAFT as a cost-reward optimization problem for draft-length selection in batched speculative decoding, where the router trades off latency of the verification pass against the expected number of output tokens each request produces in that pass.

- We derive an efficient online routing algorithm for the resulting optimization problem that can be called at each verification iteration inside the serving loop.

- We show that, across eight datasets at batch size 32, CORE-DRAFT improves over a fixed 16-token policy for all four target models, with 12.2%–44.6% average gains, and stays above fixed policies in the batch-size sweep.

## 2 Related Work

**Speculative decoding and draft mechanisms.** Speculative decoding accelerates autoregressive generation by using a cheaper draft mechanism to propose candidate tokens that are verified by the target model in parallel (Leviathan et al., 2023; Chen et al., 2023); see Xia et al. (2024) for a survey. Later work improves the draft stage through trained drafters (Zhou et al., 2024), auxiliary draft heads (Cai et al., 2024; Ankner et al., 2024; Li et al., 2024b,a, 2026), multi-token prediction (Gloeckle et al., 2024), retrieval or model-free drafting (He et al., 2024; Fu et al., 2024), and block diffusion drafting with DFlash or DDTree (Chen et al., 2026a; Ringel and Romano, 2026). Diffusion language model decoding itself is related but distinct (Chen et al., 2026b). DFlash is the draft-model family used in our experiments; CORE-DRAFT is orthogonal to how draft tokens are generated and instead decides how many draft tokens to verify for each request in a batch. It does not change the target-model verification rule, so the same formulation can be used with any draft mechanism that exposes a controllable draft length.

**Adaptive drafter and configuration selection.** Several recent systems adapt speculative decoding choices online. BanditSpec casts speculative-decoding configuration selection as a multi-armed bandit over candidate settings such as draft methods, tree structures, or speculation lengths (Hou et al., 2025). Related work selects among drafters or model chains (Kim et al., 2026; Liu et al., 2025; Wu et al., 2025a), adapts tasks or draft depth (Ge et al., 2025; Zhang et al., 2026), updates or ensembles drafters online (Liu et al., 2024b; Qian et al., 2026), and controls draft length or token selection directly (Liu et al., 2024a; Wu et al., 2025b; Liu et al., 2024c; Huang et al., 2025; Tang et al., 2026). These systems typically optimize per-request choices, allocate candidates under a preselected budget, or target serving-level goodput. We fix the draft backend and optimize one batched verification iteration, balancing per-request reward against the latency of the shared verification workload. This distinction is important in continuous batching: increasing the draft length of one request may change the target-verification cost paid by the whole batch, so the best action cannot be selected from a request’s draft confidence alone.

**System-aware speculative decoding and serving models.** Speculative decoding speedups depend strongly on serving load, batching, and hardware efficiency. SpecInfer and Sequoia are early examples of hardware-aware or tree-based speculative serving systems (Miao et al., 2023; Chen et al., 2024), and latency modeling explains why speedups shrink under realistic load (Kong et al., 2026). Dynamic depth and adaptive-tree methods adjust depth, topology, or marginal expansion costs online (Brown et al., 2024; Wang et al., 2025; Liu et al., 2026; Hong et al., 2025; Wang and Zhou, 2026). ECHO treats high-concurrency speculative decoding as batch-level budgeted scheduling over a super-tree (Hu et al., 2026), primarily reallocating a fixed verification-token budget. CORE-DRAFT instead uses draft length as the routing action and predicts the latency of each batch action, so it can choose both the verification workload size and its allocation across requests.

## 3 Problem Formulation

We now formalize the batch-level draft-length routing problem. At the start of a target-model verification iteration, the batch is fixed. The router observes each request’s decoding state and chooses a draft length for each request before the next shared target-model pass. These choices jointly determine the expected number of output tokens and the verification latency paid by the batch.

**Batched draft-length routing.** Let $B$ be the number of active requests in the batch. For request $i \in \{1, \ldots, B\}$, let $n_i$ be its current KV-cache length, and let $u_i$ denote other observable state before routing, such as recent acceptance history, request metadata, or router features. We write

$$z_i = (n_i, u_i), \qquad Z = (z_1, \ldots, z_B)$$

for the per-request state and the full batch state.

The draft mechanism exposes a candidate continuation $d_i = (d_{i,1}, \ldots, d_{i,x_{\max}})$ up to a maximum supported draft length $x_{\max}$. With a DFlash-family draft model (Chen et al., 2026a), the drafter first produces this full candidate block. CORE-DRAFT then adds a routing step that chooses the prefix submitted to target verification, as abstracted in Figure 1. This generate-then-select workflow is practical because the diffusion-based drafter has nearly length-insensitive latency with respect to the selected prefix length, while drafting is substantially cheaper than target verification. Prior high-concurrency studies likewise identify verification compute as the dominant bottleneck in speculative serving (Hu et al., 2026).

After the drafter produces $d_i$, the router observes draft-side evidence $\Phi_i$ associated with the full candidate block, such as token-level probabilities assigned to the drafted tokens. This evidence is available before routing because the full block has already been generated. If a draft mechanism has non-negligible length-dependent latency, that latency can be included in the cost model.

The router chooses one scalar draft-length action per request,

$$x_i \in \mathcal{X}, \qquad x_i \le x_{\max},$$

where $\mathcal{X} \subseteq \{0, \ldots, x_{\max}\}$ is the set of supported draft lengths. The action $x_i$ is the number of draft tokens selected, so the submitted draft prefix contains the first $x_i$ tokens of $d_i$. The case $x_i = 0$ denotes normal decoding without draft tokens. The batch action vector is

$$\mathbf{x} = (x_1, \ldots, x_B).$$

**Shared verification cost.** Given action $x_i$, the target pass evaluates one next-token position and the selected draft-token positions. We denote the resulting per-request verification length by

$$v_i = x_i + 1, \qquad \mathbf{v}(\mathbf{x}) = (v_1, \ldots, v_B).$$

Thus $v_i = 1$ for normal decoding. For $x_i > 0$, the verifier scores the $x_i$ selected draft positions plus one next-token position.

Given model and hardware setting $m$, the shared verification cost is the iteration latency induced by this workload,

$$T_m(Z, \mathbf{v}(\mathbf{x})).$$

This latency cost couples all routing decisions through the batch action vector $\mathbf{x}$. At high concurrency, vanilla batching already exposes substantial parallelism across requests, so longer drafts mainly add verification workload. The router must therefore decide not only which requests merit longer drafts, but also how large the shared verification workload should be.

**Request reward.** For request $i$, choosing length $x_i$ yields useful output progress. The target pass produces the next token and may additionally accept a prefix of the draft proposal. We write the expected progress as

$$R_i(x_i \mid z_i, \Phi_i).$$

This reward is request-specific, since two requests in the same batch may have different expected rewards for the same draft length because their contexts and draft proposals differ.

**Single-iteration throughput objective.** The routing goal is to maximize expected output progress per unit verification time in the current iteration,

$$\mathbf{x}^\star = \arg\max_{\mathbf{x} \in \mathcal{X}^B} \frac{\sum_{i=1}^B R_i(x_i \mid z_i, \Phi_i)}{T_m(Z, \mathbf{v}(\mathbf{x}))}. \tag{1}$$

Here, the numerator counts how many output tokens the batch is expected to append in this iteration, and the denominator is the time spent on the corresponding target-model verification pass.

## 4 Cost and Reward Estimation

The optimization in Eq. 1 requires numerical estimates of two quantities: the iteration latency $T_m$ induced by shared verification workload and the request-specific output-progress reward $R_i$. This section gives the concrete estimators used by CORE-DRAFT. The empirical sections report the corresponding fits and validation plots.

### 4.1 Cost Estimation

For a batch action vector $\mathbf{x}$, write $\mathbf{v}(\mathbf{x}) = (v_1, \ldots, v_B)$, where $v_i = x_i + 1$ is the number of target positions evaluated for request $i$. We use the KV-cache lengths $n_i$ from the batch state and construct the following workload features:

$$K(Z) = \sum_{i=1}^B n_i, \quad V(\mathbf{v}) = \sum_{i=1}^B v_i, \quad C(Z, \mathbf{v}) = \sum_{i=1}^B n_i v_i, \quad Q(\mathbf{v}) = \sum_{i=1}^B v_i^2.$$

Here $K$ is the total existing KV length, $V$ is the number of verification-token slots, $C$ captures the per-request KV–verify attention interaction, and $Q$ captures nonlinear growth with per-request verification length.

These features are motivated by the structure of a batched Transformer verification pass. The $V(\mathbf{v})$ term corresponds to per-new-token dense computation such as projections, MLPs, normalization, and output logits. The $C(Z, \mathbf{v})$ term captures attention from the $v_i$ new query positions of request $i$ to its $n_i$ cached KV positions. The $Q(\mathbf{v})$ term captures causal attention among the newly verified positions themselves, whose triangular work grows quadratically with $v_i$. Finally, $K(Z)$ is a system-level KV-cache traffic term: in modern GPU serving, cached keys and values reside in HBM, so iteration latency can be affected by memory movement, paged-attention indexing, and, in distributed settings, KV-related communication or synchronization overhead.

The model is therefore not intended as an exact FLOP accounting model. It is an interpretable latency regression whose features correspond to the main computational and memory-traffic components of batched verification.

Our default cost model is a per-model linear estimator over these workload features:

$$\hat{T}_m(Z, \mathbf{v}) = \alpha_m + \beta_m^K K(Z) + \beta_m^V V(\mathbf{v}) + \beta_m^C C(Z, \mathbf{v}) + \beta_m^Q Q(\mathbf{v}). \tag{2}$$

The intercept $\alpha_m$ captures fixed per-iteration overhead. The remaining coefficients capture the marginal effects of total KV length, verification-token slots, their per-request interaction, and the quadratic verification term for model/hardware setting $m$.

Let $\mathcal{D}_T$ contain latency measurements $(Z^{(r)}, \mathbf{v}^{(r)}, t^{(r)})$ for $r = 1, \ldots, N$. Define

$$\eta(Z, \mathbf{v}) = [1, K(Z), V(\mathbf{v}), C(Z, \mathbf{v}), Q(\mathbf{v})]^\top.$$

We fit $\theta_m = (\alpha_m, \beta_m^K, \beta_m^V, \beta_m^C, \beta_m^Q)$ by ridge regression with a small $L_2$ penalty $\lambda_T$:

$$\hat{\theta}_m = \arg\min_{\theta} \sum_{r=1}^N \left( t^{(r)} - \theta^\top \eta(Z^{(r)}, \mathbf{v}^{(r)}) \right)^2 + \lambda_T \|\theta\|_2^2. \tag{3}$$

We set $\lambda_T = 10^{-6}$ in all experiments. The router uses the full feature vector in Eq. 2. Because the linear ridge model does not constrain predictions to be positive, candidate-action latencies are floored at a small positive constant $\epsilon_T$ below any observed latency; below, $\hat{T}_m$ denotes this calibrated positive predictor.

### 4.2 Reward Estimation

For request $i$, let $h_i$ be the number of draft tokens accepted from the full candidate block made available by the drafter in one verification iteration. If the router chooses a shorter draft length $x$, only the first $x$ draft tokens are submitted, so the useful draft-token progress is clipped at $x$:

$$h_i^{(x)} = \min(h_i, x).$$

Rather than train a separate regressor for each draft length, we estimate the survival curve of the draft prefix from data. The reward needs the probability

$$s_{i,k} = P[h_i \ge k \mid z_i, \Phi_i]$$

that the draft prefix survives through position $k$. We estimate this survival curve through position-wise step-survival factors

$$q_{i,k} = P[h_i \ge k \mid h_i \ge k-1, z_i, \Phi_i],$$

where token $k$ is considered only after the first $k-1$ draft tokens have survived. By the chain rule,

$$s_{i,k} = \prod_{j=1}^k q_{i,j}. \tag{4}$$

Using $E[\min(h_i, x)] = \sum_{k=1}^x P[h_i \ge k]$, the expected number of accepted draft tokens under action $x$ is

$$\hat{H}_i(x) = E[h_i^{(x)} \mid z_i, \Phi_i] = \sum_{k=1}^x \hat{s}_{i,k}. \tag{5}$$

Here $\hat{s}_{i,k}$ is obtained by replacing each $q_{i,j}$ in Eq. 4 with its fitted estimate.

**Draft-confidence features.** Suppose the draft mechanism proposes up to $x_{\max}$ tokens and exposes the top-1 probability $p_{i,k}$ assigned to the selected draft token at position $k$. Probabilities are clipped to $[\epsilon_p, 1 - \epsilon_p]$ before logs are taken. We construct a fixed feature vector $\psi_i$ from six feature families:

$$p_{i,k}, \quad \log p_{i,k}, \quad \log(1 - p_{i,k}), \quad \sum_{j=1}^k \log p_{i,j}, \quad \frac{1}{k}\sum_{j=1}^k p_{i,j}, \quad \min_{1 \le j \le k} p_{i,j},$$

for $k = 1, \ldots, x_{\max}$. For $x_{\max} = 16$, this gives $16 \times 6 = 96$ features. The vector $\psi_i$ is the concrete representation of the draft-side evidence $\Phi_i$ used by the reward estimator.

**Step-survival model.** For each position $k$, we fit a logistic model

$$\hat{q}_{i,k} = \sigma(w_k^\top \psi_i + b_k), \tag{6}$$

where $\sigma(\cdot)$ is the sigmoid function. In this prediction equation, $i$ denotes the served request. For fitting, let $a$ index training examples and $y_{a,k} = \mathbf{1}\{h_a \ge k\}$. The model for position $k$ is trained only on examples where $h_a \ge k - 1$, using binary cross entropy $\mathrm{BCE}(y, q) = -y \log q - (1 - y) \log(1 - q)$ and a reward-model $L_2$ penalty $\lambda_R$:

$$L_k = \sum_{a:\, h_a \ge k-1} \mathrm{BCE}(y_{a,k}, \hat{q}_{a,k}) + \lambda_R \|w_k\|_2^2, \qquad (\hat{w}_k, \hat{b}_k) = \arg\min_{w_k, b_k} L_k. \tag{7}$$

**Reward used by routing.** The accepted draft-token count $h_i^{(x)}$ differs from request progress by one token: the target verification pass produces the next target token even when no draft token is accepted. We therefore estimate the number of useful output tokens produced by one iteration as

$$\hat{R}_i(x \mid z_i, \Phi_i) = 1 + \hat{H}_i(x) = 1 + \sum_{k=1}^x \hat{s}_{i,k}. \tag{8}$$

This definition treats normal decoding as the same routing action: when $x = 0$, the summation is empty and $\hat{R}_i(0) = 1$.

### 4.3 Routing with Estimated Models

At serving time, the router replaces the unknown cost and reward in Eq. 1 with the fitted estimators. For compactness, write

$$\hat{R}_i(x) = \hat{R}_i(x \mid z_i, \Phi_i), \qquad \hat{T}(\mathbf{x}) = \hat{T}_m(Z, \mathbf{v}(\mathbf{x})).$$

The online decision is

$$\hat{\mathbf{x}} = \arg\max_{\mathbf{x} \in \mathcal{X}^B} \frac{\sum_{i=1}^B \hat{R}_i(x_i)}{\hat{T}(\mathbf{x})}. \tag{9}$$

We solve this discrete fractional program with Dinkelbach’s method (Dinkelbach, 1967). For a current throughput estimate $\rho$, define the transformed objective

$$F_\rho(\mathbf{x}) = \sum_{i=1}^B \hat{R}_i(x_i) - \rho \hat{T}(\mathbf{x}). \tag{10}$$

**Algorithm 1** CORE-DRAFT online draft-length routing

**Require:** Batch state $Z = (z_1, \ldots, z_B)$ with $z_i = (n_i, u_i)$, draft evidence $\{\Phi_i\}_{i=1}^B$, action set $\mathcal{X}$, estimators $\hat{T}_m, \hat{R}_i$ with latency coefficients $\beta_m^V, \beta_m^C, \beta_m^Q$, tolerance $\epsilon_{\mathrm{opt}}$

**Ensure:** Draft-length action $\mathbf{x} = (x_1, \ldots, x_B)$

1: Initialize $\rho \leftarrow 0$
2: **repeat**
3: &emsp;**for** $i = 1, \ldots, B$ **do**
4: &emsp;&emsp;**for** $x \in \mathcal{X}$ **do**
5: &emsp;&emsp;&emsp;$r_i(x) \leftarrow \hat{R}_i(x \mid z_i, \Phi_i)$
6: &emsp;&emsp;&emsp;$\gamma_i(x) \leftarrow \beta_m^V (x + 1) + \beta_m^C n_i (x + 1) + \beta_m^Q (x + 1)^2$
7: &emsp;&emsp;**end for**
8: &emsp;&emsp;$x_i \leftarrow \arg\max_{x \in \mathcal{X}} [r_i(x) - \rho \gamma_i(x)]$
9: &emsp;**end for**
10: &emsp;$\mathbf{x} \leftarrow (x_1, \ldots, x_B)$
11: &emsp;$G \leftarrow \sum_{i=1}^B r_i(x_i) - \rho \hat{T}_m(Z, \mathbf{v}(\mathbf{x}))$
12: &emsp;$\rho \leftarrow \dfrac{\sum_{i=1}^B r_i(x_i)}{\hat{T}_m(Z, \mathbf{v}(\mathbf{x}))}$
13: **until** $G \le \epsilon_{\mathrm{opt}}$
14: **return** $\mathbf{x}$

With the cost model in Eq. 2, the Dinkelbach subproblem separates across requests. Terms independent of $\mathbf{x}$, such as $\alpha_m + \beta_m^K K(Z)$, do not affect the maximizing action. Therefore each request only needs the action-dependent cost

$$\gamma_i(x) = \beta_m^V (x + 1) + \beta_m^C n_i (x + 1) + \beta_m^Q (x + 1)^2.$$

Algorithm 1 summarizes the online routing procedure. It assumes the cost model decomposes into a constant plus the per-request terms $\gamma_i(x)$. If a different latency model contains cross-request action terms, the Dinkelbach outer loop is unchanged, but the inner maximization in Eq. 10 must be solved by a batch-level search or dynamic program rather than by independent per-request choices. For a fixed $\rho$, each request chooses

$$x_i(\rho) = \arg\max_{x \in \mathcal{X}} \left[ \hat{R}_i(x) - \rho \gamma_i(x) \right]. \tag{11}$$

The ratio estimate is then updated to the throughput of the selected batch action. The iteration stops when the Dinkelbach residual $G$ is below $\epsilon_{\mathrm{opt}} = 10^{-6}$. This gives an online decision cost of $O(IB|\mathcal{X}|)$, where $I$ is the number of Dinkelbach iterations (2–4 in our serving traces, median 3).

## 5 Experiments

To evaluate CORE-DRAFT, we conduct experiments across eight datasets, four target models, and multiple batch sizes, comparing the online router with normal decoding and fixed draft-length policies. The experiments examine both the fitted cost/reward estimators and the end-to-end serving performance. They aim to answer four questions:

- **RQ1:** How accurately do compact workload features predict shared verification latency?

- **RQ2:** Can draft-token probabilities predict the accepted prefix length before verification?

- **RQ3:** Does online draft-length routing improve end-to-end throughput over fixed draft-length policies?

- **RQ4:** Do routing gains persist across batch sizes?

### 5.1 Experimental Setup

**Datasets, models, and traces.** We evaluate on reasoning datasets GSM8K (Cobbe et al., 2021) and MATH500 (Hendrycks et al., 2021; Lightman et al., 2024), coding datasets HumanEval (Chen et al., 2021) and MBPP (Austin et al., 2021), and instruction/chat datasets Alpaca (Taori et al., 2023), Dolly (Conover et al., 2023), OASST1 (Kopf et al., 2023), and MT-Bench (Zheng et al., 2023). The target models are Llama3.1-8B, Qwen3-4B, Qwen3-8B, and Qwen3-Coder-30B-A3B-AWQ4. The non-MoE target models use FP16 weights, while Qwen3-Coder-30B-A3B-AWQ4 uses AWQ4 quantization. All experiments use DFlash-family draft models, which propose a draft block in one pass (Chen et al., 2026a). We collect iteration-level latency and reward traces from the same serving pipeline as the end-to-end runs, implemented with vLLM. The computing infrastructure is summarized in Table 6. Latency traces record batch state and measured verification time; reward traces record draft confidence and the accepted draft prefix under deterministic seed-0 decoding. Each training example corresponds to one verification iteration, rather than a whole request, which matches the decision point of the router.

**Policies and metrics.** Decode uses no draft tokens and defines normalized throughput 1.00. A fixed draft-length policy Draft-$L$ uses one maximum draft length at every iteration; the main batch-32 comparison uses Draft-16 for all target models. The batch-size sweep includes $L \in \{1, 2, 4, 8, 16\}$.

| Target model | Method | GSM8K | MATH500 | HumanEval | MBPP | Alpaca | Dolly | OASST1 | MT-Bench | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|
| Llama3.1-8B | Draft-16 | 1.19 | 1.16 | 1.43 | 1.58 | 1.01 | 1.13 | 0.99 | 1.29 | 1.22 |
| Llama3.1-8B | CORE-DRAFT | **1.61** ↑34.4% | **1.63** ↑40.7% | **1.92** ↑34.3% | **2.10** ↑33.5% | **1.48** ↑46.8% | **1.54** ↑36.0% | **1.37** ↑38.1% | **1.75** ↑35.1% | **1.67** ↑36.9% |
| Qwen3-4B | Draft-16 | 1.71 | 1.85 | 1.49 | 1.59 | 1.37 | 1.20 | 1.17 | 1.41 | 1.47 |
| Qwen3-4B | CORE-DRAFT | **2.03** ↑18.5% | **2.13** ↑15.0% | **1.83** ↑23.0% | **1.89** ↑18.8% | **1.55** ↑12.7% | **1.46** ↑22.3% | **1.38** ↑18.2% | **1.81** ↑28.1% | **1.76** ↑19.6% |
| Qwen3-8B | Draft-16 | 1.05 | 1.20 | 0.96 | 1.00 | 1.14 | 0.98 | 0.72 | 1.01 | 1.01 |
| Qwen3-8B | CORE-DRAFT | **1.56** ↑49.0% | **1.72** ↑43.6% | **1.40** ↑45.1% | **1.48** ↑48.5% | **1.48** ↑29.3% | **1.38** ↑40.9% | **1.14** ↑57.4% | **1.45** ↑42.8% | **1.45** ↑44.6% |
| Qwen3-Coder-30B-A3B-AWQ4 | Draft-16 | 2.69 | **3.37** | 4.05 | 4.41 | 1.82 | 1.76 | 1.29 | 2.34 | 2.72 |
| Qwen3-Coder-30B-A3B-AWQ4 | CORE-DRAFT | **3.28** ↑22.1% | 3.34 ↓0.9% | **4.31** ↑6.3% | **4.80** ↑8.9% | **2.27** ↑24.7% | **2.02** ↑15.2% | **1.44** ↑11.7% | **2.55** ↑9.2% | **3.00** ↑12.2% |

Table 1: Main batch-32 comparison. Values are throughput normalized by Decode. Arrows show the relative change of CORE-DRAFT over fixed Draft-$L$; bold marks the better row for each target model and dataset.

CORE-DRAFT chooses per-request draft lengths online using the fitted latency and reward estimators from Section 4. The online router does not observe oracle accepted lengths; it only uses pre-verification batch state and draft-side confidence features. We report latency MAE, output-progress prediction $R^2$ and correlation, and end-to-end throughput normalized by Decode. Absolute throughput is generated output tokens per second, and the normalized value is the policy throughput divided by Decode throughput under the same model, dataset, and batch size. We use static batches. For throughput evaluation, prompts are sampled from each dataset’s official evaluation split when available; for instruction/chat datasets without a held-out evaluation split, we sample from the released prompt pool. Each speculative policy is run for ten trials per setting, using a fixed random order with seed 0; each trial takes the next full batch of prompts at the target batch size. Generation does not stop on stop tokens and is capped at 2048 new tokens. Throughput is computed only while the batch remains full. Latency and reward estimators are trained and evaluated on disjoint iteration-level trace splits. All policies are evaluated in the same serving pipeline with the same target model, draft model, and decoding setting; only the draft-length selection rule changes.

### 5.2 Main Results

**Main end-to-end comparison (RQ3).** Table 1 is the end-to-end test of whether online iteration-level routing beats a strong fixed draft length under the same serving implementation and draft model. At batch size 32, CORE-DRAFT improves over fixed Draft-16 for all four target models, with average gains ranging from 12.2% to 44.6%. This pattern matches the cost-reward view. Fixed Draft-16 can overpay verification on requests whose drafted prefixes are unlikely to survive, while CORE-DRAFT assigns long drafts only when the predicted acceptance justifies the shared cost. The gains tend to be larger when the Draft-16 baseline is weaker, suggesting avoidable verification work.

Figure 2: Iteration latency fit for Qwen3-Coder-30B-A3B-AWQ4 on GSM8K at batch size 32, with MAE 1.10 ms.

| Model | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---|---|---|---|---|---|---|
| Llama3.1-8B | 0.256 | 0.393 | 0.527 | 0.526 | 0.319 | 1.019 |
| Qwen3-4B | 0.596 | 0.629 | 0.632 | 0.484 | 0.475 | 0.584 |
| Qwen3-8B | 0.547 | 0.475 | 0.454 | 0.476 | 0.476 | 0.822 |
| Qwen3-Coder-30B-A3B-AWQ4 | 0.760 | 0.894 | 0.905 | 0.887 | 0.895 | 1.099 |

Table 2: Mean absolute error (ms) of iteration-latency prediction across models and batch sizes.

**Iteration latency modeling (RQ1).** We test whether compact batch-state and workload features predict the latency of one shared verification iteration. The MAE remains below 1.1 ms across models and batch sizes (Table 2), and Figure 2 gives a representative batch-32 fit for the largest model. Accurate latency estimates are important because they determine the denominator of the routing objective and whether longer drafts are worth their shared verification cost.

Figure 3: Predicted draft-prefix survival curves for Qwen3-Coder-30B-A3B-AWQ4 Draft-16 traces. Lines group test rounds by true accepted length $h$; annotated curves show $h = 0$ and $h = 16$.

| Target model | Test R² | Test corr. |
|---|---|---|
| Llama3.1-8B | 0.648 | 0.805 |
| Qwen3-4B | 0.742 | 0.862 |
| Qwen3-8B | 0.760 | 0.872 |
| Qwen3-Coder-30B-A3B-AWQ4 | 0.780 | 0.883 |

Table 3: DFlash-family accepted-prefix prediction quality for the main target models.

**Accepted-prefix prediction (RQ2).** For per-request output progress, we train a position-wise survival estimator from draft-token probabilities and accepted-prefix traces. Table 3 reports the four main target-model settings, all with test correlation above 0.80. Figure 3 shows that predicted survival curves separate by true accepted length, supporting their use as output-progress estimates. Full results appear in Table 5. Thus the estimator provides a usable pre-verification ranking signal for deciding which requests can productively use longer prefixes.

**Batch-size sensitivity (RQ4).** We also test whether routing remains effective as batch size changes. Figure 4 shows that CORE-DRAFT outperforms the best fixed policy at every evaluated batch size, with gains of 5.1%–29.9% on GSM8K and 10.5%–15.8% on Alpaca. The best fixed length changes with dataset and batch size, while CORE-DRAFT remains above fixed policies by adapting the draft length to each batch.

Figure 4: End-to-end throughput normalized by Decode across batch sizes on GSM8K and Alpaca, using Qwen3-Coder-30B-A3B-AWQ4 with a DFlash-family drafter. $D_L$ denotes the fixed draft-length policy Draft-$L$.

## 6 Conclusion

We introduced CORE-DRAFT, a draft-length routing framework for batched speculative decoding. The central observation is that draft-length decisions in a batch are not independent. The expected tokens produced by each request must be balanced against the latency of the shared target-verification pass. CORE-DRAFT captures this tradeoff with a cost-reward objective, estimates iteration latency from compact workload features and accepted-prefix length from draft-token probabilities, and solves the resulting fractional program with an efficient online routing rule.

Experiments show that this iteration-level routing converts the fitted cost and reward signals into throughput gains over fixed draft lengths across datasets, target models, and batch sizes. The results suggest that batched speculative decoding benefits from choosing both how much verification work to perform and how to allocate that work across requests, rather than relying on a fixed draft length.

## 7 Limitations

Our evaluation covers several target models, datasets, and batch sizes, but it does not exhaust the range of modern serving workloads. A broader study should include more target-model families, more draft mechanisms, and more deployment settings, especially when batching policy, hardware, or memory pressure changes.

The implementation is built on vLLM and assumes that the main cost of increasing draft length is the additional target-verification work. This assumption can be less clean for target models with Mamba or other state-space layers, such as Qwen3.5 or Qwen3.6. In such models, each speculative token may reserve a large amount of memory beyond the standard KV cache. Fixed short draft lengths can therefore leave more memory for serving larger batches, making comparisons with longer or adaptive draft lengths less direct. Future evaluations should account for this memory effect explicitly.

CORE-DRAFT currently relies on offline-fitted latency and reward estimators before deployment. This is useful for controlled evaluation, but it limits plug-and-play use on a user’s local serving stack. An online learning version that updates the estimators from live serving traces would make the router easier to deploy across models and hardware without a separate profiling stage. Finally, the current objective optimizes one verification iteration at a time and does not model longer-horizon queueing effects such as admission control, request preemption, or fairness across clients.

## References

- Zachary Ankner, Rishab Parthasarathy, Aniruddha Nrusimha, Christopher Rinard, Jonathan Ragan-Kelley, and William Brandon. 2024. Hydra: Sequentially-dependent draft heads for Medusa decoding.

- Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, and Quoc Le. 2021. Program synthesis with large language models.

- Oscar Brown, Zhengjie Wang, Andrea Do, Nikhil Mathew, and Cheng Yu. 2024. Dynamic depth decoding: Faster speculative decoding for LLMs.

- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM inference acceleration framework with multiple decoding heads.

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling.

- Jian Chen, Yesheng Liang, and Zhijian Liu. 2026a. DFlash: Block diffusion for flash speculative decoding.

- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, and Greg Brockman. 2021. Evaluating large language models trained on code.

- Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. 2024. Sequoia: Scalable, robust, and hardware-aware speculative decoding.

- Zigeng Chen, Gongfan Fang, Xinyin Ma, Ruonan Yu, and Xinchao Wang. 2026b. DMax: Aggressive parallel decoding for dLLMs.

- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, and Reiichiro Nakano. 2021. Training verifiers to solve math word problems.

- Mike Conover, Matt Hayes, Ankit Mathur, Jianwei Xie, Jun Wan, Sam Shah, Ali Ghodsi, Patrick Wendell, Matei Zaharia, and Reynold Xin. 2023. Free Dolly: Introducing the world’s first truly open instruction-tuned LLM.

- Werner Dinkelbach. 1967. On nonlinear fractional programming. *Management Science*, 13(7):492–498.

- Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang. 2024. Break the sequential dependency of LLM inference using lookahead decoding.

- Danying Ge, Jianhua Gao, Qizhi Jiang, Yifei Feng, and Weixing Ji. 2025. Automatic task detection and heterogeneous LLM speculative decoding.

- Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. 2024. Better & faster large language models via multi-token prediction. In *International Conference on Machine Learning*, volume 235 of *Proceedings of Machine Learning Research*, pages 15706–15734.

- Zhenyu He, Zexuan Zhong, Tianle Cai, Jason Lee, and Di He. 2024. REST: Retrieval-based speculative decoding. In *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 1582–1595.

- Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. 2021. Measuring mathematical problem solving with the MATH dataset.

- Yinrong Hong, Zhiquan Tan, and Kai Hu. 2025. Inference-cost-aware dynamic tree construction for efficient inference in large language models.

- Yunlong Hou, Fengzhuo Zhang, Cunxiao Du, Xuan Zhang, Jiachun Pan, Tianyu Pang, Chao Du, Vincent Tan, and Zhuoran Yang. 2025. BanditSpec: Adaptive speculative decoding via bandit algorithms. In *International Conference on Machine Learning*, pages 24045–24079. PMLR.

- Xinyi Hu, Yuhao Shen, Baolin Zhang, Hengxin Zhang, Jun Dai, Shuang Ge, Lei Chen, Yue Li, and Mingcheng Wan. 2026. ECHO: Elastic speculative decoding with sparse gating for high-concurrency scenarios.

- Kaiyu Huang, Hao Wu, Zhubo Shi, Han Zou, Minchen Yu, and Qingjiang Shi. 2025. AdaSpec: Adaptive speculative decoding for fast, SLO-aware large language model serving. In *Proceedings of the 2025 ACM Symposium on Cloud Computing*, pages 361–374.

- Taehyeon Kim, Hojung Jung, and Se-Young Yun. 2026. Multi-drafter speculative decoding with alignment feedback.

- Linghao Kong, Megan Flynn, Michael Peng, Nir Shavit, Mark Kurtz, and Alexandre Marques. 2026. An interpretable latency model for speculative decoding in LLM serving.

- Andreas Kopf, Yannic Kilcher, Dimitri Von Rutte, Sotiris Anagnostidis, Zhi Rui Tam, Keith Stevens, Abdullah Barhoum, Duc Nguyen, Oliver Stanley, and Richard Nagyfi. 2023. OpenAssistant conversations: Democratizing large language model alignment.

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, pages 19274–19286. PMLR.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024a. EAGLE-2: Faster inference of language models with dynamic draft trees.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024b. EAGLE: Speculative sampling requires rethinking feature uncertainty.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2026. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. *Advances in Neural Information Processing Systems*, 38:136737–136756.

- Hunter Lightman, Vineet Kosaraju, Yuri Burda, Harrison Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. 2024. Let’s verify step by step. In *International Conference on Learning Representations*, volume 2024, pages 39578–39601.

- Hongyi Liu, Jiaji Huang, Zhen Jia, Youngsuk Park, and Yu-Xiang Wang. 2025. Not-a-Bandit: Provably no-regret drafter selection in speculative decoding for LLMs.

- Tianyu Liu, Yun Li, Qitan Lv, Kai Liu, Jianchen Zhu, and Winston Hu. 2024a. Parallel speculative decoding with adaptive draft length.

- Tianyu Liu, Qitan Lv, Yuhao Shen, Xiao Sun, and Xiaoyan Sun. 2026. TALON: Confidence-aware speculative decoding with adaptive token trees.

- Xiaoxuan Liu, Lanxiang Hu, Peter Bailis, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. 2024b. Online speculative decoding.

- Xiaoxuan Liu, Jongseok Park, Langxiang Hu, Woosuk Kwon, Zhuohan Li, Chen Zhang, Kuntai Du, Xiangxi Mo, Kaichao You, and Alvin Cheung. 2024c. TurboSpec: Closed-loop speculation control system for optimizing LLM serving goodput.

- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, and Xiaoxiang Shi. 2023. SpecInfer: Accelerating generative large language model serving with tree-based speculative inference and verification.

- Yu-Yang Qian, Hao-Cong Wu, Yichao Fu, Hao Zhang, and Peng Zhao. 2026. When drafts evolve: Speculative decoding meets online learning.

- Liran Ringel and Yaniv Romano. 2026. Accelerating speculative decoding with block diffusion draft trees.

- Zengzipeng Tang, Yuxuan Sun, Wei Chen, Jianwen Ding, and Bo Ai. 2026. GELATO: Generative entropy- and Lyapunov-based adaptive token offloading for device-edge speculative LLM inference.

- Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. 2023. Alpaca: A strong, replicable instruction-following model.

- Jikai Wang, Yi Su, Juntao Li, Qingrong Xia, Zi Ye, Xinyu Duan, Zhefeng Wang, and Min Zhang. 2025. OPT-Tree: Speculative decoding with adaptive draft tree structure. *Transactions of the Association for Computational Linguistics*, 13:188–199.

- Lifu Wang and Pan Zhou. 2026. SMART: When is it actually worth expanding a speculative tree?

- Hang Wu, Jianian Zhu, Yinghui Li, Haojie Wang, Biao Hou, and Jidong Zhai. 2025a. SpecRouter: Adaptive routing for multi-level speculative decoding in large language models.

- Zhaoxuan Wu, Zijian Zhou, Arun Verma, Alok Prakash, Daniela Rus, and Bryan Kian Hsiang Low. 2025b. TETRIS: Optimal draft token selection for batch speculative decoding.

- Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. 2024. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding.

- Jiebin Zhang, Zhenghan Yu, Liang Wang, Nan Yang, Eugene J Yu, Zheng Li, Yifan Song, Dawei Zhu, Xingxing Zhang, and Furu Wei. 2026. Learning to draft: Adaptive speculative decoding with reinforcement learning.

- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, and Eric Xing. 2023. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *Advances in neural information processing systems*, 36:46595–46623.

- Yongchao Zhou, Kaifeng Lyu, Ankit Singh Rawat, Aditya Krishna Menon, Afshin Rostamizadeh, Sanjiv Kumar, Jean-François Kagy, and Rishabh Agarwal. 2024. Distillspec: Improving speculative decoding via knowledge distillation.

## A Additional Details

### A.1 Notation

Table 4 summarizes the main notation used in the formulation and routing algorithm.

| Symbol | Meaning |
|---|---|
| $B$ | Number of active requests in the current batch. |
| $i$ | Request index within a batch. |
| $n_i$ | Current KV-cache length of request $i$. |
| $u_i$ | Other observable routing state for request $i$, such as recent acceptance history. |
| $z_i = (n_i, u_i)$, $Z = (z_1, \ldots, z_B)$ | Per-request state and full batch state. |
| $x_{\max}$ | Maximum draft length proposed by the drafter. |
| $d_i = (d_{i,1}, \ldots, d_{i,x_{\max}})$ | Candidate draft block for request $i$. |
| $\mathcal{X}$ | Supported draft-length action set, including 0 for normal decoding. |
| $x_i$, $\mathbf{x}$ | Draft length selected for request $i$, and the batch action vector $(x_1, \ldots, x_B)$. |
| $v_i = x_i + 1$, $\mathbf{v}(\mathbf{x})$ | Number of target positions evaluated for request $i$, and the corresponding batch verification-length vector. |
| $m$ | Target-model and hardware setting. |
| $T_m(Z, \mathbf{v})$, $\hat{T}_m(Z, \mathbf{v})$ | True iteration latency and its calibrated positive estimate. |
| $K(Z), V(\mathbf{v}), C(Z, \mathbf{v}), Q(\mathbf{v})$ | Workload features used by the latency model: total KV length, verification slots, KV–verify interaction, and quadratic verification length. |
| $\Phi_i$, $\psi_i$ | Draft evidence for request $i$, such as draft-token probabilities; $\psi_i$ is the concrete feature vector used by the reward estimator. |
| $p_{i,k}$ | Draft-side top-1 probability assigned to the proposed token at position $k$. |
| $h_i$, $h_i^{(x)}$ | Number of accepted draft tokens, and the accepted count clipped at action length $x$. |
| $q_{i,k}$, $s_{i,k}$ | Step-survival probability and prefix-survival probability through draft position $k$. |
| $H_i(x)$, $R_i(x)$ | Expected accepted draft tokens and expected output progress under draft length $x$, with $R_i(x) = 1 + H_i(x)$. |
| $\hat{H}_i(x)$, $\hat{R}_i(x)$ | Fitted estimates of $H_i(x)$ and $R_i(x)$ used by the online router. |
| $\rho$ | Current throughput estimate in Dinkelbach’s method. |
| $\gamma_i(x)$ | Action-dependent contribution of request $i$ to the fitted latency model. |
| $\lambda_T$, $\lambda_R$ | $L_2$ regularization weights for latency and reward fitting. |
| $\epsilon_p$, $\epsilon_T$, $\epsilon_{\mathrm{opt}}$ | Probability-clipping constant, latency floor, and Dinkelbach stopping tolerance. |

Table 4: Notation used by CORE-DRAFT.

### A.2 Reward-Prediction Results

Table 5 reports additional DFlash draft-prefix output-progress fits, including the four target-model settings used in the main end-to-end evaluation.

### A.3 Correctness of the Dinkelbach Solver

We show that Algorithm 1 solves the estimated single-iteration routing objective in Eq. 9, assuming the inner maximization is solved exactly and

| Target model | Test R² | Test corr. |
|---|---|---|
| Llama3.1-8B | 0.648 | 0.805 |
| Qwen3-4B | 0.742 | 0.862 |
| Qwen3-8B | 0.760 | 0.872 |
| Qwen3-Coder-30B-A3B-AWQ4 | 0.780 | 0.883 |
| Qwen3.5-4B | 0.662 | 0.813 |
| Qwen3.5-9B | 0.712 | 0.844 |
| Qwen3.5-35B-A3B GPTQ4 | 0.618 | 0.786 |
| Qwen3.6-35B-A3B GPTQ4 | 0.588 | 0.767 |

Table 5: Full DFlash draft-prefix output-progress prediction results.

$\hat{T}_m(Z, \mathbf{v}(\mathbf{x})) > 0$ for all $\mathbf{x} \in \mathcal{X}^B$. For compactness, define the finite action set $\mathcal{A} = \mathcal{X}^B$,

$$N(\mathbf{x}) = \sum_{i=1}^B \hat{R}_i(x_i), \qquad D(\mathbf{x}) = \hat{T}_m(Z, \mathbf{v}(\mathbf{x})).$$

The positivity condition is enforced by the latency floor $\epsilon_T$ described in Section 4. The optimal estimated throughput is

$$\rho^\star = \max_{\mathbf{x} \in \mathcal{A}} \frac{N(\mathbf{x})}{D(\mathbf{x})}.$$

For any scalar $\rho$, let

$$g(\rho) = \max_{\mathbf{x} \in \mathcal{A}} [N(\mathbf{x}) - \rho D(\mathbf{x})].$$

Then $g(\rho^\star) = 0$. Indeed, by the definition of $\rho^\star$, $N(\mathbf{x})/D(\mathbf{x}) \le \rho^\star$ for every action, so $N(\mathbf{x}) - \rho^\star D(\mathbf{x}) \le 0$. An optimal action $\mathbf{x}^\star$ attains equality, giving $g(\rho^\star) = 0$. Conversely, if $g(\rho) = 0$, then $N(\mathbf{x}) - \rho D(\mathbf{x}) \le 0$ for all actions and equality holds for some maximizing action, so $\rho$ equals the best ratio. Thus the zero of $g$ is exactly the optimizer of Eq. 9. The same argument also gives the sign test: $g(\rho) > 0$ iff $\rho < \rho^\star$, and $g(\rho) < 0$ iff $\rho > \rho^\star$.

Dinkelbach’s update chooses

$$\mathbf{x}^{(t)} \in \arg\max_{\mathbf{x} \in \mathcal{A}} \left[ N(\mathbf{x}) - \rho^{(t)} D(\mathbf{x}) \right].$$

With $N_t = N(\mathbf{x}^{(t)})$ and $D_t = D(\mathbf{x}^{(t)})$, it then sets $\rho^{(t+1)} = N_t/D_t$. If $g(\rho^{(t)}) = 0$, the preceding paragraph shows that $\mathbf{x}^{(t)}$ is ratio-optimal. Otherwise, for the usual initialization $\rho^{(0)} = 0$, the residual is positive and

$$\rho^{(t+1)} - \rho^{(t)} = \frac{N_t - \rho^{(t)} D_t}{D_t} = \frac{g(\rho^{(t)})}{D_t} > 0.$$

The sequence of ratio estimates is therefore monotone increasing and bounded above by $\rho^\star$. Since $\mathcal{A}$ is finite, the sequence can visit only finitely many distinct ratios; hence exact inner maximization reaches the zero residual in finitely many iterations. With tolerance $\epsilon_{\mathrm{opt}}$, Algorithm 1 returns an action whose Dinkelbach residual is at most $\epsilon_{\mathrm{opt}}$, which certifies the transformed objective within the chosen tolerance.

It remains to justify the per-request maximization used in Algorithm 1. Under the fitted latency model in Eq. 2,

$$D(\mathbf{x}) = c(Z) + \sum_{i=1}^B \gamma_i(x_i),$$

where $c(Z)$ is independent of $\mathbf{x}$. Therefore

$$N(\mathbf{x}) - \rho D(\mathbf{x}) = -\rho c(Z) + \sum_{i=1}^B \left[ \hat{R}_i(x_i) - \rho \gamma_i(x_i) \right].$$

The constant term does not affect the maximizing action, and the remaining objective separates across requests. Thus choosing each $x_i$ by Eq. 11 is exactly equivalent to solving the batch-level Dinkelbach subproblem in Eq. 10.

### A.4 Computing Infrastructure

Table 6 summarizes the hardware used for the latency and end-to-end throughput measurements, together with the main serving software versions.

### A.5 End-to-End Repetition Statistics

Table 7 reports the absolute throughput mean and standard deviation for ten full-batch trials under the same seed-0 prompt order, omitting Decode. The table compares fixed Draft-16 with CORE-DRAFT for all target models.

| Component | Specification |
|---|---|
| CPU | AMD EPYC 7H12 64-Core Processor |
| CPU configuration | 2 sockets × 64 cores × 2 threads |
| Total CPU threads | 256 threads |
| CPU frequency | 1.5 GHz–2.6 GHz |
| Cache | L1d: 4 MiB (128×); L1i: 4 MiB (128×); L2: 64 MiB (128×); L3: 512 MiB (32×) |
| GPU | 1× NVIDIA A100-SXM4-40GB |
| GPU memory | 40GB |
| System memory | 1.0 TiB RAM |
| Swap | 8.0 GiB |
| Python | 3.12.13 |
| Serving backend | vLLM 0.20.1 |

Table 6: Computing infrastructure used for the main experiments.

| Dataset | Draft-16 | CORE-DRAFT |
|---|---|---|
| **Llama3.1-8B** | | |
| GSM8K | 1783.4 ± 319.5 | 2396.2 ± 298.3 |
| MATH500 | 1727.1 ± 198.6 | 2430.7 ± 315.8 |
| HumanEval | 2132.0 ± 317.9 | 2864.0 ± 356.8 |
| MBPP | 2353.8 ± 296.2 | 3141.6 ± 350.3 |
| Alpaca | 1500.4 ± 519.6 | 2202.8 ± 666.2 |
| Dolly | 1693.7 ± 253.2 | 2302.6 ± 339.1 |
| OASST1 | 1481.7 ± 212.3 | 2046.0 ± 244.2 |
| MT-Bench | 1930.1 ± 481.5 | 2607.5 ± 558.2 |
| **Qwen3-4B** | | |
| GSM8K | 2426.5 ± 243.0 | 2875.8 ± 237.8 |
| MATH500 | 2623.9 ± 252.5 | 3016.5 ± 286.0 |
| HumanEval | 2111.4 ± 85.1 | 2597.7 ± 142.3 |
| MBPP | 2259.1 ± 203.2 | 2683.2 ± 209.8 |
| Alpaca | 1948.3 ± 730.6 | 2195.7 ± 685.8 |
| Dolly | 1696.6 ± 543.4 | 2074.6 ± 682.0 |
| OASST1 | 1663.0 ± 309.6 | 1965.6 ± 210.5 |
| MT-Bench | 2005.3 ± 326.0 | 2569.2 ± 347.4 |
| **Qwen3-8B** | | |
| GSM8K | 1515.2 ± 196.4 | 2257.1 ± 247.4 |
| MATH500 | 1732.2 ± 264.4 | 2488.3 ± 359.7 |
| HumanEval | 1391.7 ± 83.6 | 2019.4 ± 114.5 |
| MBPP | 1438.5 ± 162.0 | 2136.5 ± 158.8 |
| Alpaca | 1654.2 ± 642.4 | 2138.5 ± 531.0 |
| Dolly | 1418.4 ± 535.3 | 1998.0 ± 576.2 |
| OASST1 | 1045.7 ± 139.6 | 1645.5 ± 321.0 |
| MT-Bench | 1463.3 ± 468.9 | 2089.6 ± 493.6 |
| **Qwen3-Coder-30B-A3B-AWQ4** | | |
| GSM8K | 1869.2 ± 419.9 | 2282.7 ± 370.7 |
| MATH500 | 2345.0 ± 430.8 | 2324.8 ± 365.3 |
| HumanEval | 2817.1 ± 434.6 | 2995.0 ± 481.1 |
| MBPP | 3064.9 ± 397.8 | 3338.8 ± 325.7 |
| Alpaca | 1266.6 ± 409.6 | 1579.4 ± 622.4 |
| Dolly | 1222.2 ± 399.8 | 1408.3 ± 391.4 |
| OASST1 | 898.1 ± 201.7 | 1003.2 ± 178.0 |
| MT-Bench | 1627.3 ± 629.5 | 1777.2 ± 664.7 |

Table 7: Absolute generated-token throughput mean ± standard deviation over ten randomly sampled full-batch trials for the batch-32 comparison between fixed Draft-16 and CORE-DRAFT. Decode throughput is omitted because it is only used as the normalization denominator in the main table.
