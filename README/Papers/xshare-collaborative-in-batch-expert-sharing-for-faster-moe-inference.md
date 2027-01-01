# XShare: Collaborative in-Batch Expert Sharing for Faster MoE Inference

> **Paper metadata**
>
> - **Authors:** Daniil Vankov, Nikita Ivkin, Kyle Ulrich, Xiang Song, Ashish Khetan, George Karypis
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-02-06
> - **Identifier:** arXiv:2602.07265v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2602.07265v1)
> - **Ingest source:** `README/Papers/pdfs/xshare-collaborative-in-batch-expert-sharing-for-faster-moe-inference.pdf` ([PDF](https://arxiv.org/pdf/2602.07265v1))
> - **Source SHA-256:** `ee620f3f350c4a6d4b2858b754a61983ab0e43e5bdbbefea99f4904b0821aa61`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [Opportunistic Expert Activation: Batch-Aware Expert Routing for Faster Decode Without Retraining](./opportunistic-expert-activation-batch-aware-expert-routing-for-faster-decode-without.md) — Separate unchanged routing from expert-selection changes when amortizing reads.
- [BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching](./bigrabbit-concurrent-local-moe-serving-with-dynamic-right-sized-batching.md) — Separate unchanged routing from expert-selection changes when amortizing reads.
- **Papers:** [AcceptMoE: Commitment-Weighted Self-Sizing Verifier Expert Sets for Efficient MoE Speculative Decoding](./acceptmoe-commitment-weighted-self-sizing-verifier-expert-sets-for-efficient-moe.md) — cites this paper (arXiv:2602.07265)

---

# XShare: Collaborative in-Batch Expert Sharing for Faster MoE Inference

Daniil Vankov<sup>1</sup><sup>∗</sup> Nikita Ivkin<sup>2</sup> Kyle Ulrich<sup>2</sup> Xiang Song<sup>2</sup> Ashish Khetan<sup>2</sup> George Karypis<sup>2</sup>

1ASU. 2Amazon Web Services `dvankov@asu.edu`, `{ivkin,urlichkr,xiangsx, khetan, gkarypis}@amazon.com`

> ∗ Work is done during an internship at Amazon.

## Abstract

Mixture-of-Experts (MoE) architectures are increasingly used to efficiently scale large language models. However, in production inference, request batching and speculative decoding significantly amplify expert activation, eroding these efficiency benefits. We address this issue by modeling batch-aware expert selection as a modular optimization problem and designing efficient greedy algorithms for different deployment settings. The proposed method, namely XShare, requires no retraining and dynamically adapts to each batch by maximizing the total gating score of selected experts. It reduces expert activation by up to 30% under standard batching, cuts peak GPU load by up to 3x in expert-parallel deployments, and achieves up to 14% throughput gains in speculative decoding via hierarchical, correlation-aware expert selection even if requests in a batch drawn from heterogeneous datasets.

## 1 Introduction

Mixture-of-Experts (MoE) architectures have emerged as a powerful paradigm for scaling neural networks to unprecedented sizes while maintaining computational efficiency during training. The key insight, introduced by Shazeer et al. [2017], is to replace feed-forward layers with a collection of fully connected networks, where only a sparse subset is activated for each input token. This conditional computation approach fundamentally changes the scaling characteristics of neural networks: by decoupling total model capacity (parameters) from per-token computation (FLOPs), MoE models achieve dramatically better performance-to-FLOPs ratios compared to dense models. Recent work on scaling laws for MoE models [Abnar et al., 2025] demonstrates that for a fixed computational budget, sparse MoE models with 10-100× more parameters than their dense counterparts can achieve superior accuracy while maintaining similar training costs. For instance, Switch Transformers [Fedus et al., 2022] scale to trillion-parameter models while requiring only a fraction of the FLOPs needed to train equivalent-quality dense models. This favorable parameter-to-FLOPs trade-off during training has made MoE the architecture of choice for state-of-the-art large language models, with architectures like GShard [Lepikhin et al., 2020] successfully demonstrating that sparse expert activation enables efficient training of models at unprecedented scales.

However, the training-time efficiency gains of MoE architectures do not directly translate to inference-time efficiency in production serving systems. Production LLM serving systems can be categorized by their optimization objective: _latency-optimized_ systems minimize per-request latency (typically using batch size 1), _throughput-optimized_ systems maximize requests per second, and _goodput-optimized_ systems maximize throughput subject to service level objectives for latency. Our work primarily targets goodput-optimized deployments, which must balance batching for hardware efficiency against latency constraints. These systems introduce two key challenges that make MoE inference inefficient. First, to maximize hardware utilization and amortize the cost of memory transfers, serving systems batch multiple requests together. While each individual token activates only _k_ experts (typically from _k_ = 1, _k_ = 4, or _k_ = 8), the union of experts activated across all tokens in a batch grows substantially with batch size. Second, virtually all modern serving systems employ speculative decoding to improve throughput, where a small draft model generates candidate tokens that are verified in parallel by the target model. For a speculative length of _s_, each request effectively multiplies the batch size by (_s_ + 1): a batch of _B_ requests becomes _B_(_s_ + 1) tokens that must be processed simultaneously. The combination of request batching and speculative decoding results in expert activation patterns, where, for moderate batch sizes, the majority of experts must be loaded into memory, and for large batches, nearly all experts are activated. To quantify this effect, the expected number of activated experts in a batch follows

$$E[N_a] = N\left(1 - (1 - k/N)^B\right),$$

where _N_ is the total number of experts, _k_ is the top-_k_ routing, and _B_ is the effective batch size (including speculative tokens). For DeepSeek-R1 (_N_ = 256, _k_ = 8), this predicts that at batch size 8, approximately 57 experts are activated, and at batch size 32, approximately 163 experts—closely matching our empirical observations. With speculative decoding of length _s_, the effective batch becomes _B_(_s_ + 1), further accelerating expert activation growth. While a sparse MoE model remains computationally more efficient than a dense model with equivalent parameters (only activated experts consume FLOPs), the memory bandwidth bottleneck dominates during the autoregressive decode phase: all activated experts must be loaded from memory regardless of their utilization, making inference memory-IO-bound rather than compute-bound.

Figure 1: Average number of activated experts

Recent interpretability work on MoE models [Ying et al., 2025] demonstrates that stronger models achieve better performance with lower neuron utilization — suggesting that efficient sparse activation is a hallmark of model quality rather than a compromise. However, these insights have not been translated into practical inference optimization strategies that can dynamically adapt expert selection to batch characteristics.

**Related works.** Traditional network pruning techniques such as MetaPruning [Liu et al., 2019] and BilevelPruning [Gao et al., 2024] have been adapted to MoE architectures. More recently, Liu et al. [2024] demonstrates that not all experts contribute equally to model accuracy, enabling aggressive static pruning of less important experts. DiEP [Bai et al., 2025] advances this direction by learning non-uniform pruning ratios across layers. Xie et al. [2024] proposes MoE-Pruner, which uses router-weighted pruning metrics for one-shot weight-level pruning on calibration data, but produces static pruning decisions dependent on the calibration datasets and requires knowledge distillation to recover from moderate accuracy degradation. While these methods reduce the total parameter count, they require retraining or fine-tuning and produce fixed, static pruning decisions that cannot adapt to different workload characteristics or speculative decoding patterns.

Most closely related to our work, Lu et al. [2024] proposes Dynamic Skipping method, which operates at the token level, skipping expert _e_<sub>1</sub> if _w_<sub>_e_<sub>1</sub></sub> < _βw_<sub>_e_<sub>0</sub></sub>, where _β_ is calibrated per-layer. Intuitively, an expert is skipped when there is a large diminishing return, reflected by a sharp drop in gating scores between consecutively ranked experts. However, it processes each token independently and does not account for batch composition, so the batch-level expert explosion problem in production remains unresolved.

In contrast, Lynx [Gupta et al., 2024] was the first to recognize the batch-level expert explosion problem and to propose a batch-aware expert selection policy, LYNX-Lat. LYNX-Lat aggregates per-token expert preferences across a batch to identify the least-used experts, then drops a fixed, pre-selected number of them. The number of experts dropped is determined offline by tuning the accuracy–performance tradeoff. However, dropping the least frequently used experts ignores how important those experts were when they were selected (e.g., their rank for the tokens that used them). As a result, it can remove highly ranked experts for some tokens and severely hurt accuracy. Authors describe this policy at a conceptual level, without providing precise algorithms or pseudocode, making the approach difficult to reproduce or directly compare against.

During the preparation of this manuscript, we became aware of concurrent work by Oncescu et al. [2025] where authors propose building a shared pool of candidate experts by taking the top-_k_<sup>_′_</sup> experts (with _k_<sup>_′_</sup> < _k_) for each token, then filling the remaining (_k_ − _k_<sup>_′_</sup>) slots by reusing experts from that pool — i.e. piggybacking on experts already selected by other tokens in the batch. The idea of creating a shared pool of top _k_<sup>_′_</sup> is similar to Warm-up routine which we implemented in Algorithm 2. However, Oncescu et al. [2025] selected the experts for the shared pool based on individual token preferences, so its usefulness for other tokens is often limited, thus can hurt the accuracy.

**Core idea.** Our method is motivated by the observation that expert selection should be optimized for the batch as a whole rather than on a per-token basis. We first aggregate gating scores across all tokens and select the top-_K_ experts according to this batch-level utility. This selected subset then constrains per-token routing, from which each token chooses its own top-_k_ experts as it depicted on the Figure 2. Our approach further extends to production-critical settings: expert-parallel deployments across GPUs and speculative decoding, which existing methods do not address.

Figure 2: Batch utility expert pruning

**Our Contributions.** In this paper, we mathematically formulate the batch-aware expert selection problem, reduce it to a modular optimization problem, and propose efficient inference-time pruning methods tailored to different deployment scenarios:

1. We formulate expert selection as maximizing a modular proxy objective (sum of gating scores) under cardinality constraints, enabling efficient greedy optimization with theoretical guarantees.

2. We develop a practical three-step algorithm (warm-up, greedy optimization, refinement) that requires no retraining and adapts dynamically to each batch. It reduces number of activated experts by up to 30% and improves end-to-end OTPS by up to 13%, while maintaining accuracy within 1% drop.

3. In speculative decoding scenarios, we demonstrate and exploit strong expert-preference correlation among speculative tokens via novel hierarchical expert selection approach, providing speedups up to 14%. We show that our method remains robust under mixed-dataset evaluation, where requests originate from different datasets.

4. For expert parallel (EP) deployments, we propose an EP-aware greedy algorithm that minimizes the maximum per-GPU load. It reduces peak GPU load from 25.6 to 8.6 experts (3× improvement) while preserving the accuracy.

## 2 Preliminaries

We consider a pre-trained Large Language Model (LLM) incorporating Mixture-of-Experts (MoE) layers. This section formalizes the MoE layer operation during the inference phase, assuming all model parameters are fixed.

### 2.1 MoE Layer Definition

Let _x_ ∈ R<sup>_d_</sup> denote the input hidden state corresponding to a specific token, where _d_ is the model dimension. An MoE layer consists of a set of _N_ routing expert networks {_E_<sub>_i_</sub>}<sup>_N_</sup><sub>_i_=1</sub> and _N_<sub>_s_</sub> shared expert networks {_E_<sub>_i_</sub><sup>_s_</sup>(_x_)}<sup>_N_<sub>_s_</sub></sup><sub>_i_=1</sub>, where each expert _E_<sub>_i_</sub>: R<sup>_d_</sup>→R<sup>_d_</sup> is typically a feed-forward neural network (FFN).

The output of an MoE layer, _y_ ∈ R<sup>_d_</sup>, is a weighted sum of outputs of experts, mediated by a gating network. Formally, the output is defined as:

$$y = \sum_{i=1}^{N} g_i(x) \cdot E_i(x) + \sum_{j=1}^{N_s} E_j^s(x)$$

where _g_(_x_) ∈ R<sup>_N_</sup> is the output of the gating function, and _g_<sub>_i_</sub>(_x_) represents the scalar gating value (or confidence score) assigned to expert _i_ for input _x_.

### 2.2 Gating and Routing Mechanism

The gating network determines the routing strategy, i.e. which experts are activated and how their outputs are weighted. In modern sparse MoE architectures (e.g., GShard, Switch Transformer, Mixtral), a Top-_k_ routing mechanism is employed to enforce sparsity.

Let _W_<sub>_g_</sub> ∈ R<sup>_N_×_d_</sup> be the trainable weight matrix of the router. It first computes the raw routing logits _h_(_x_) = _W_<sub>_g_</sub>_x_. To ensure sparse activation, it selects the top _k_ indices with the highest logits, denoted by the set _T_. The gating values _g_(_x_) are computed as follows:

$$g_i(x) = \begin{cases} \bar{g}_i(x) & \text{if } g_i(x) \in \mathrm{Top}_k(g(x)) \\ 0 & \text{otherwise} \end{cases}, \qquad \bar{g}_i(x) = \frac{\exp(h_i(x))}{\sum_{j \in T} \exp(h_j(x))}.$$

Here, _k_ ≪ _N_ (typically from _k_ = 1, _k_ = 4, or _k_ = 8), ensuring that the majority of _g_<sub>_i_</sub>(_x_) are zeros. During inference, this sparsity allows the model to bypass the computation of _E_<sub>_i_</sub>(_x_) for all _i_ ∉ _T_, significantly reducing Floating Point Operations (FLOPs) while maintaining high model capacity.

### 2.3 Inference Setting

In the inference setting, we assume the parameters of the experts {_E_<sub>_i_</sub>} and the gating weights _W_<sub>_g_</sub> are frozen. The problem of efficient MoE inference reduces to identifying the set _T_ and _retrieving the specific expert weights for computation_.

**Decoding Phase Focus.** Our methods target the autoregressive _decoding phase_ of LLM inference, where the model generates output tokens one at a time. During this phase, the model operates in a memory-bandwidth-bound regime, making expert activation patterns particularly critical. In contrast, the prefill (prompt processing) phase typically processes a single long sequence and already exhibits high expert activation due to the diversity of tokens in the prompt. The decoding phase, however, processes multiple independent sequences in a batch, each generating one token at a time, which is where batching and speculative decoding dramatically increase expert activation and where our optimization provides the most benefit.

## 3 Problem Formulation

In this section, we formalize the _batch-aware expert selection problem_ and develop an efficient algorithm with theoretical guarantees.

### 3.1 Batch-Level Expert Activation

Consider a batch _B_ = {_x_<sub>1</sub>, . . . , _x_<sub>_n_</sub>} of _n_ tokens arriving at the model during the decode phase. At each MoE layer _l_ ∈ {1, . . . , _L_}, for each token _x_<sub>_i_</sub>, the router produces scores _G_<sub>_i_</sub><sup>(_l_)</sup> = (_g_<sub>_i_,1</sub><sup>(_l_)</sup>, . . . , _g_<sub>_i_,_N_</sub><sup>(_l_)</sup>) over the _N_ experts, where _g_<sub>_i_,_j_</sub><sup>(_l_)</sup> = _g_<sub>_j_</sub><sup>(_l_)</sup>(_x_<sub>_i_</sub>) denotes the gating score for expert _j_ at layer _l_. Under standard top-_k_ token routing, each token activates its _k_ highest-scoring experts per layer. However, across the batch, the _union_ of activated experts can be much larger than _k_:

$$\bigcup_{i=1}^{n} \mathrm{Top}_K(G_i^{(l)}) \gg k \quad \text{for moderate } n.$$

As shown in Section 1, this union grows to 62% and 95% of all experts for batch sizes 32 and 64, respectively.

Although the model remains computationally sparse (each token still activates only _k_ experts), the large fraction of activated experts must be loaded into memory, creating a memory-IO bottleneck that dominates inference latency during the decode phase.

### 3.2 Optimization Objective

Our goal is to select small subsets of experts _S_<sub>_l_</sub> ⊆ _E_ for each layer _l_ such that routing each token to its top-_k_ experts _within S_<sub>_l_</sub> preserves model accuracy, while keeping the total number of activated experts across all layers small. Formally, given a batch _B_, we seek:

$$\max_{S_1,\ldots,S_L \subseteq E} f(S_1,\ldots,S_L; B) \quad \text{s.t.} \quad \sum_{l=1}^{L}|S_l| \le K, \tag{1}$$

where _f_(_S_<sub>1</sub>, . . . , _S_<sub>_L_</sub>; _B_) denotes the model output when layer _l_ is restricted to expert set _S_<sub>_l_</sub>, and _K_ ≪ _L_ · _N_ is the global expert budget across all layers.

Problem (1) is intractable for two reasons: (i) the search space is combinatorial with 2<sup>_N_·_L_</sup> possible configurations, and (ii) evaluating accuracy requires a complete forward pass through the model, which is infeasible during inference. We therefore develop a proxy objective that can be optimized efficiently.

**Assumption 3.1 (Router Score Reliability)** _The router’s gating scores G_<sub>_i_</sub><sup>(_l_)</sup> _accurately reflects expert importance for token x_<sub>_i_</sub> _at layer l. That is, experts with higher gating scores contribute more to the model’s output quality._

This assumption is well-supported by prior work. The router is trained end-to-end to select experts that maximize model performance, so high gating scores indicate experts the model deems most relevant. Empirically, Gupta et al. [2024] demonstrates that top-ranked experts contribute the majority of accuracy, while lower-ranked experts provide diminishing returns.

Note that MoE layer was trained in assumption to activate uniform number of experts on each layer, thus we can consider each layer in isolation and following the Assumption 3.1 we can rewrite the optimization problem (1) as its per-layer proxy:

$$\max_{S_l \subseteq E} f_l(S_l; G^{(l)}) = \sum_{j \in S_l}\sum_{i=1}^{n} g_{i,j}^{(l)} \quad \text{s.t.} \quad |S_l| \le m_l. \tag{2}$$

In practice, we use a uniform budget allocation _m_<sub>_l_</sub> = _K_/_L_ (described in Section 3.4), instead of a threshold-based approach that adaptively determines |_S_<sub>_l_</sub>| based on the total sum of gating scores at each layer.

### 3.3 Modularity and Optimal Greedy Solution

A key property of the per-layer proxy objective enables efficient optimization:

**Proposition 3.2 (Modularity of _f_<sub>_l_</sub>)** _For each layer l, the function f_<sub>_l_</sub>(_S_<sub>_l_</sub>; _G_<sup>(_l_)</sup>) _is modular. That is, for any subset of experts S ⊆ E and expert e ∈ E \ S:_

$$f_l(S \cup \{e\}; G^{(l)}) - f_l(S; G^{(l)}) = f_l(\{e\}; G^{(l)}) = \sum_{i=1}^{n} g_{i,e}^{(l)},$$

_independent of S._

By definition, _f_<sub>_l_</sub>(_S_; _G_<sup>(_l_)</sup>) = ∑<sub>_j_∈_S_</sub> ∑<sub>_i_=1</sub><sup>_n_</sup> _g_<sub>_i_,_j_</sub><sup>(_l_)</sup>, thus adding expert _e_ contributes exactly ∑<sub>_i_=1</sub><sup>_n_</sup> _g_<sub>_i_,_e_</sub><sup>(_l_)</sup>, regardless of which other experts are in _S_.

Modularity implies that the marginal gain from adding any expert is independent of the set of experts that are already included. Consequently, the greedy algorithm, which iteratively adds the expert with maximum marginal gain, produces an _optimal_ solution to each per-layer subproblem (2).

**Corollary 3.3** _At each layer l, sorting experts by their total sum of gating scores_ ∑<sub>_i_=1</sub><sup>_n_</sup> _g_<sub>_i_,_j_</sub><sup>(_l_)</sup> _and selecting the top m_<sub>_l_</sub> _yields an optimal solution to_ (2)_._

Since the main objective (1) decomposes across layers and each per-layer subproblem can be solved optimally, the combination of per-layer solutions is optimal for the global proxy problem (given a fixed per-layer budget allocation). Our algorithm requires one additional top-_k_ call, which is negligible in a memory-bound regime.

### 3.4 Practical Algorithm

Now we introduce a practical implementation of the greedy method which is applied to each layer _l_ independently during inference.

While Corollary 3.3 provides an optimal solution to the proxy problem, we find that a variant of Algorithm 1 with a fixed per-layer budget and warm-up initialization performs better in practice.

**Warm-up initialization.** We initialize _S_<sub>0</sub> with the top-1 (or top-_k_<sub>0</sub>) experts for each token, ensuring that every token’s highest-confidence expert is always included. This guarantees a baseline level of per-token quality before optimizing for batch-level efficiency.

**Refinement step.** After selecting the expert subset _S_<sub>_l_</sub> at layer _l_, we route each token to its top-_k_ experts _within S_<sub>_l_</sub>. This refinement ensures that the final routing respects the original top-_k_ constraint while restricting choices to the optimized subset.

During inference, Algorithm 2 is applied at each MoE layer _l_ ∈ {1, . . . , _L_} as the batch propagates through the network.

**Algorithm 1** Greedy Expert Selection (Per-Layer)

**Require:** Experts _E_, router scores _G_<sup>(_l_)</sup> for layer _l_, threshold _τ_, initial set _S_<sub>0</sub>

```
S ← S0
## Precompute expert scores for entire batch B
scores[j] ← Σ_{i=1}^{n} g_{i,j}^{(l)} for all j ∈ E
while f_l(S; P^{(l)}) < τ · f_l(E; g^{(l)}) do
    e* ← arg max_{e ∈ E \ S} scores[e]
    S ← S ∪ {e*}
end while
return S
```

**Algorithm 2** Batch-Aware Expert Selection (Per-Layer)

**Require:** Experts _E_, batch _B_, router scores _G_<sup>(_l_)</sup>, budget _m_<sub>_l_</sub>, warm-up _k_<sub>0</sub>

```
## Warm-up: include top-k0 experts per token
S0 ← ⋃_{i=1}^{n} Top_{k0}(G_i^{(l)}, E)
S_l ← GREEDYSELECT(E, G^{(l)}, m_l, S0)  # Algorithm 1
for each token x_i ∈ B do
    ## Refinement: top-k within selected set
    Route x_i to Top_k(G_i^{(l)}, S_l)
end for
```

## 4 Speculative Decoding Aware Pruning

Speculative decoding has become a standard technique in modern LLM serving systems to improve throughput. In this approach, a small draft model generates multiple candidate tokens (typically 3–5) that are verified in parallel by the target model. While speculative decoding significantly improves token generation rate, it also worsens the expert activation problem: for a batch of _b_ requests with speculative length _L_<sub>_s_</sub>, the effective batch size becomes _b_ × (1 + _L_<sub>_s_</sub>). For instance, with 8 requests and 3 speculative tokens, the model must process 32 tokens simultaneously, dramatically increasing the number of activated experts.

However, speculative decoding also presents an opportunity: speculative tokens from the same request exhibit strong correlation in their expert preferences, as they represent consecutive steps in the same generation sequence. This correlation can be exploited to further reduce expert activation. We demonstrate this via the following experiment: we measure the size of the overlap between the top-_k_ selected experts (|_E_<sub>_i_</sub> ∩ _E_<sub>_j_</sub>|) on Figure 3. As observed, the overlap in expert selection between consecutive speculative tokens is often 2–3× larger than that between two independent tokens drawn from the same dataset.

**Assumption 4.1 (Intra-Request Correlation)** _Tokens within the same request exhibit correlated expert preferences: if expert e has high gating scores for token x_<sub>_r_</sub><sup>(0)</sup>, _it is likely to have high scores for x_<sub>_r_</sub><sup>(1)</sup>, . . . , _x_<sub>_r_</sub><sup>(_L_<sub>_s_</sub>)</sup> _as well._

### 4.1 Hierarchical Proxy for Speculative Decoding

Consider a batch _B_ = {_r_<sub>1</sub>, . . . , _r_<sub>_b_</sub>} of _b_ requests, where each request _r_ contains (1 + _L_<sub>_s_</sub>) tokens: _L_<sub>_s_</sub> speculative tokens and one generating token. Let _T_<sub>_r_</sub> = {_x_<sub>_r_</sub><sup>(0)</sup>, _x_<sub>_r_</sub><sup>(1)</sup>, . . . , _x_<sub>_r_</sub><sup>(_L_<sub>_s_</sub>)</sup>} denote the set of tokens belonging to request _r_. The total number of tokens is _n_ = _b_ · (1 + _L_<sub>_s_</sub>). Similar to Section 3 we aim to solve optimization problem 1, given that expert preferences within same request have higher correlation than between requests.

Figure 3: Overlap between the top-_k_ (_k_ = 5, 10, 15, 30) experts (|_E_<sub>_i_</sub> ∩ _E_<sub>_j_</sub>|) for (1) two speculative tokens; (2) two tokens from the same dataset; and (3) two tokens from different datasets.

**Algorithm 3** Per-Request Expert Greedy Selection

**Require:** Request _r_ with tokens _T_<sub>_r_</sub>, router scores _G_<sup>(_l_)</sup>, per-request budget _m_<sub>_r_</sub>, warm-up _k_<sub>0</sub>

```
## Warm-up: top-k0 per token
S0 ← ⋃_{x ∈ T_r} Top_{k0}(G_x^{(l)})
## Aggregate scores across request
scores[j] ← Σ_{x ∈ T_r} g_{x,j}^{(l)} for all j ∈ E
## Add top experts to reach per-request budget
S_r ← S0 ∪ Top_{m_r}(scores, E \ S0)
return S_r
```

We propose a hierarchical proxy that exploits the correlation structure within requests. For a subset _S_ at layer _l_ and request _r_, define the per-request proxy:

$$f_l(S; G^{(l)}; r) = \sum_{x \in T_r}\sum_{j \in S} g_{x,j}^{(l)}, \tag{3}$$

which measures the total gating score captured by _S_ for all tokens in request _r_. Then, the batch-level proxy decomposes as:

$$f_{\mathrm{spec}}(S; G^{(l)}) = \sum_{r \in B} f_l(S; G^{(l)}, r) = \sum_{r \in B}\sum_{x \in T_r}\sum_{j \in S} g_{x,j}^{(l)}. \tag{4}$$

Under Assumption 4.1, optimizing _f_<sub>_l_</sub>(_S_; _G_<sup>(_l_)</sup>; _r_) for each request separately before combining results is more efficient than direct batch-level optimization, as it exploits the shared structure among speculative tokens. Based on these observations, we propose Algorithm 3 which performs per-request expert greedy selection and Algorithm 4 which combines per-request greedy selection with batch-level aggregation.

The hierarchical approach efficiently exploits the correlation among speculative tokens: since tokens from the same request share context, their expert preferences overlap significantly, allowing a small per-request budget _m_<sub>_r_</sub> (typically 4–5 experts) to capture most of the gating mass.

Our experiments in Section 6 show that this approach achieves up to 14% throughput improvement on GPT-OSS 120B with speculative length 3, while maintaining accuracy within statistical noise of the baseline.

**Algorithm 4** Speculative Decoding Aware Expert Selection

**Require:** Batch _B_, router scores _G_<sup>(_l_)</sup>, batch budget _m_, per-request budget _m_<sub>_r_</sub>, warm-up _k_<sub>0</sub>

```
for each request r ∈ B do
    ## Calling Algorithm 3
    S_r ← PERREQUESTSELECT(r, G^{(l)}, m_r, k0)
end for
## Aggregate per-request selections
S_batch ← ⋃_{r ∈ B} S_r
## Calling Algorithm 1
S_batch ← GREEDYSELECT(E, G^{(l)}, m_l, S_batch)
for each token x_i ∈ B do
    ## Refinement: top-k within selected set
    Route x_i to Top_k(G_i^{(l)}, S_batch)
end for
return S_batch
```

**Algorithm 5** GPU-Aware Greedy Expert Selection

**Require:** Experts per GPU _E_<sub>1</sub>, . . . , _E_<sub>_G_</sub>, router scores _G_<sup>(_l_)</sup>, per-GPU budget _m_<sub>_g_</sub>, initial subset _S_<sub>0</sub>

```
S ← S0
while |S| < m_g · G do
    for g ∈ 1, . . . , G do
        ## Best expert on GPU g
        e* ← arg max_{E_g \ S}[f(S ∪ {e}; G^{(l)}) − f(S; G^{(l)})]
        S ← S ∪ {e*}
    end for
end while
return S
```

## 5 Experts Selection for Multi-GPU Inference

Expert parallelism (EP) is another promissing technique to scale MoE model training across multiple GPUs. Recently, LLM serving systems such as vLLM and SGLang integrated EP into thier platform to accelerate inference on multiple GPUs. In this approach, experts are partitioned across _G_ GPU groups, with each group _g_ hosting a subset of experts _E_<sub>_g_</sub> ⊆ _E_. While expert parallelism enables serving large MoE models that exceed single-GPU memory, it introduces a load balancing challenge: the inference latency for each layer is determined by the GPU with the largest number of activated experts, as all GPUs must synchronize after processing.

However, expert parallelism also presents an optimization opportunity: by considering the GPU placement of experts during selection, we can balance the load across GPUs while maintaining model quality. This is particularly important for production deployments where consistent latency is critical.

### 5.1 GPU-Aware Proxy Function

Consider a system with _G_ GPU groups, where GPU group _g_ hosts experts _E_<sub>_g_</sub>. The experts form a partition: _E_ = ⋃<sub>_g_=1</sub><sup>_G_</sup> _E_<sub>_g_</sub> with _E_<sub>_g_</sub> ∩ _E_<sub>_g_′_</sub> = ∅ for _g_ ≠ _g_′. For a batch _B_ with router scores _G_<sup>(_l_)</sup> at layer _l_, we define the per-GPU load for subset _S_: Load<sub>_g_</sub>(_S_) = |_S_ ∩ _E_<sub>_g_</sub>|, which counts the number of selected experts on GPU _g_. The bottleneck load is: MaxLoad(_S_) = max<sub>_g_∈{1,...,_G_}</sub> Load<sub>_g_</sub>(_S_).

We maximize our proxy _f_(_S_; _G_<sup>(_l_)</sup>) while minimizing the bottleneck load, thus GPU-aware optimization problem is:

$$\max_{S \subseteq E} f(S; G^{(l)}) \quad \text{s.t.} \quad \mathrm{MaxLoad}(S) \le m_{\mathrm{gpu}}, \tag{5}$$

**Algorithm 6** Expert Parallelism Aware Selection

**Require:** Experts per GPU _E_<sub>1</sub>, . . . , _E_<sub>_G_</sub>, router scores _G_<sup>(_l_)</sup>, batch _B_, per-GPU budget _m_<sub>_g_</sub>, warm-up _k_<sub>0</sub>

```
## Warm-up: top-k0 per token
S0 ← ⋃_{x ∈ B} Top_{k0}(G_x^{(l)})
## Calling Algorithm 5
S ← GPUAWAREGREEDY(E1, . . . , EG, G^{(l)}, m_g, S0)
for each token x_i ∈ B do
    ## Refinement: top-k within selected set
    Route x_i to Top_k(G_i^{(l)}, S)
end for
return S
```

where _m_<sub>gpu</sub> is the per-GPU budget.

Standard greedy selection (Algorithm 1) can overload a few GPUs with high-scoring experts, while GPU-aware selection trades off gating score to achieve balanced load and lower latency. We modify our greedy approach to select experts per GPU. At each iteration, instead of selecting the globally best expert, we select the best expert for each GPU group in turn. This ensures that no single GPU accumulates disproportionately many experts. Based on this insight, we propose Algorithm 5 which performs GPU-balanced greedy selection and Algorithm 6 which combines warm-up initialization with GPU-aware optimization.

Algorithm 5 enforces balanced load by design: after _G_ iterations, each GPU has at most one more expert than any other GPU, ensuring MaxLoad(_S_) ≤ ⌈|_S_|/_G_⌉. As previously, it still prioritizes high-scoring experts within each GPU, thus maintaining quality.

## 6 Experiments

We evaluate all our methods across multiple models (DSR1, GPT-OSS 120B), datasets (AIME2025, GPQA, MMLU-Pro, IFEval, AA-LCR), and deployment scenarios (minimal, speculative decoding, expert parallelism). For details on experimental setup and baselines refer to Appendix A.

Figure 4: Trade-off between OTPS improvement and accuracy degradation across three datatsets for GPT-OSS 120B (BS=16, speculations off). Each datapoint is accompanied with the pair of parameters defining the algorithm settings (budget _m_<sub>_l_</sub>, warm-up _k_<sub>0</sub>).

### 6.1 Minimal Settings - Single GPU, No Speculation

We first present experiments in the simplest setting, where the model is hosted on a single GPU and speculative decoding is disabled. We evaluate GPT-OSS-120B using a moderate batch size of 16, which provides a favorable trade-off between latency and cost. Figure 4 shows the trade-off between OTPS improvement and accuracy degradation across three reasoning benchmarks. Two configurations of Algorithm 2 consistently achieve throughput gains while keeping accuracy within the 1% tolerance threshold across all datasets: (_m_<sub>_l_</sub> = 24, _k_<sub>0</sub> = 1) delivers 7 -13% OTPS improvement, and (12, 2) provides 6 - 7% improvement while actually improving accuracy on all three benchmarks. Looking at the Pareto frontier, four configurations (0, 2), (0, 1), (12, 1), and (12, 2) consistently represent optimal trade-off points between throughput and accuracy across datasets.

The most aggressive setting (0, 1) relies solely on the warm-up set, achieves the best speedup of 50%, however it comes with a drastic accuracy loss (−10.83% on AIME2025) . This suggests that warm-up-only expert selection fails to capture the expert utilization patterns required for complex reasoning. Selecting experts that maximize total gating score recovers much of the accuracy loss while retaining meaningful throughput gains. In practice, users should select configurations based on their accuracy tolerance. For full tables with experiments and number of activated experts refer to Appendix B.

Figure 5: Trade-off between OTPS improvement and accuracy degradation across three datatsets for GPT-OSS 120B (BS=4, speculation length 3). Each datapoint has a set of parameters defining the algorithm settings (warm-up _k_<sub>0</sub>, batch budget _m_<sub>_l_</sub>, per-request budget _m_<sub>_r_</sub>).

### 6.2 Speculative Decoding Settings

In Figure 5 we observe that Algorithm 4, which incorporates speculative decoding-aware expert selection, consistently outperforms Algorithm 2, which does not leverage this structure. Algorithm 4 configurations (_k_<sub>0</sub> = 1, _m_ = 0, _m_<sub>_r_</sub> = 4) and (_k_<sub>0</sub> = 1, _m_ = 0, _m_<sub>_r_</sub> = 5) are Pareto optimal across all three datasets, boosting OTPS by 13–14% and 8–10% respectively while maintaining competitive accuracy. Notably, two configurations consistently preserve accuracy: (_k_<sub>0</sub> = 1, _m_ = 0, _m_<sub>_r_</sub> = 5) achieves +1.67%, +2.80%, and -0.36% on AIME2025, GPQA, and AALCR respectively, while (_k_<sub>0</sub> = 2, _m_ = 0, _m_<sub>_r_</sub> = 4) achieves +0.84%, +2.42%, and -0.36% on the same benchmarks.

The configuration (_k_<sub>0</sub> = 0, _m_ = 16, _m_<sub>_r_</sub> = 4), is missing warm-up selection and achieves moderate throughput gains (3 −10% OTPS) but suffers severe accuracy degradation across all datasets : −20.83% (AIME2025), −3.89% (GPQA), −19.61% (AALCR). This indicates that incorporating even a single token from the warm-up phase is crucial for maintaining accuracy in speculative decoding settings. In contrast, _k_<sub>0</sub> ≥ 1 consistently achieves both throughput gains and accuracy preservation. The full tables for this experiments as well as ablation on batch size are provided in Appendix B.

### 6.3 Heterogeneous Requests

In practical deployment, user requests often originate from heterogeneous domains. To reflect this setting in our evaluation, we construct mixed batches consisting of four requests drawn from distinct benchmarks: _r_<sub>1</sub> from GPQA, _r_<sub>2</sub>, from AIME2025, _r_<sub>3</sub>, from MMLU-Pro, and _r_<sub>4</sub> from AA-LCR. During the verification stage of speculative decoding, each request contributes four tokens, resulting in a batch where requests span diverse datasets, while the speculative tokens within each request remain domain-consistent. We show that this structure enables our method to improve output tokens per second (OTPS) without degrading model quality, even when batches contain requests from multiple, heterogeneous datasets. The main results are reported in Figure 6 and Table 1.

Figure 6: Trade-off between OTPS improvement and accuracy degradation across four datatsets for GPT-OSS 120B (BS=4, speculation length 3) for **batch with mixed requests**. Each datapoint has a set of parameters defining the algorithm settings (warm-up _k_<sub>0</sub>, batch budget _m_<sub>_l_</sub>, per-request budget _m_<sub>_r_</sub>).

| | Baseline | (0,4,16) | (1,0,4) | (1,0,5) | (2,0,4) | (1,24,0) | (1,32,0) | (2,10,0) | (0,0,8) |
|---|---|---|---|---|---|---|---|---|---|
| **OTPS** | | | | | | | | | |
| AIME2025 | 165.39 | 180.81 (+9.3%) | **186.50 (+12.8%)** | 176.95 (+7.0%) | 183.96 (+11.2%) | 168.25 (+1.7%) | 168.36 (+1.8%) | 174.60 (+5.6%) | 178.12 (+7.7%) |
| GPQA | 154.65 | 171.55 (+10.9%) | **180.31 (+16.6%)** | 172.80 (+11.7%) | 172.58 (+11.6%) | 165.54 (+7.0%) | 158.55 (+2.5%) | 159.30 (+3.0%) | 170.01 (+9.9%) |
| **Accuracy** | | | | | | | | | |
| AIME2025 | 87.50 | 63.33 | 90.00 | 90.00 | 86.67 | **93.33** | 86.67 | **93.33** | 86.67 |
| Drop | | -24.17 | +2.50 | +2.50 | -0.83 | **+5.83** | -0.83 | **+5.83** | -0.83 |
| GPQA | 76.26 | 70.71 | 74.75 | 77.27 | 77.27 | 73.23 | **78.79** | 78.28 | 76.77 |
| Drop | | -5.55 | -1.51 | +1.01 | +1.01 | -3.03 | **+2.53** | +2.02 | +0.51 |

Table 1: Trade-off between OTPS improvement and accuracy degradation across four datatsets for GPT-OSS 120B (BS=4, speculation length 3) for **batch with mixed requests**. Each datapoint is defined by the algorithm settings ( warm-up _k_<sub>0</sub>, batch budget _m_<sub>_l_</sub>, request budget _m_<sub>_r_</sub>). For related info refer to Section 6.2.

### 6.4 Expert Parallelism Settings

In Table 2 our EP-aware algorithm (Algorithm 6 with (_k_<sub>0</sub> = 1, _m_<sub>_g_</sub> = 5)) for DeepSeek-R1 achieves a 73% drop in total activate experts while maintaining accuracy within 1% of baseline. It effectively reduces the peak GPU load by 3× (25.6 → 8.6 experts), directly translating to improved memory efficiency and reduced communication overhead.

| Method | Accuracy | # Experts | Max/GPU |
|---|---|---|---|
| **GSM-8K (Batch Size 8)** | | | |
| Original | 0.956 | 50.7 | 11.3 |
| Algorithm 6 (1, 5) | 0.946 | 33.2 | 5.94 |
| **IFeval (Batch Size 16)** | | | |
| Original | 0.697 | 160.4 | 25.6 |
| Algorithm 6 (1, 5) | 0.696 | 43.4 | 8.64 |

Table 2: DS-R1 accuracy and per-GPU load (batch size 8 and 16).

## 7 Conclusion

We address expert activation explosion in batched MoE inference, where batching and speculative decoding activate 60–95% of experts despite each token using only _k_. We introduce the first formal framework for batch-aware expert selection, where maximizing gating mass yields a modular objective with optimal greedy solutions.

We developed 3 algorithms tailored to 3 deployment scenarios: standard serving (batch-aware selection with warm-start initialization), speculative decoding (hierarchical intra-request approach), expert-parallelism (peak GPU load minimizing selection). All algorithms operate at inference time without model retraining and can easily added to existing serving frameworks like vLLM.

We practically demonstrate consistent end-to-end throughput improvements measured in output tokens per second, not merely expert sparsity reductions. Algorithm 4 with (_k_<sub>0</sub>=1, _m_=0, _m_<sub>_r_</sub>=4) achieves 13–14% OTPS improvement across several datasets while maintaining competitive accuracy (GPT-OSS 120B). On DeepSeek-R1 with EP, we cut the number of active experts by 73% and cut peak GPU load 3x while preserving the accuracy.

These results establish that (sub-) modular optimization can achieve practical efficiency gains in production MoE serving without compromising model quality.

## References

- S. Abnar, H. Shah, D. Busbridge, A. M. E. Ali, J. Susskind, and V. Thilak. Parameters vs flops: Scaling laws for optimal sparsity for mixture-of-experts language models. _arXiv preprint arXiv:2501.12370_, 2025.

- Artificial Analysis Team. Artificial analysis long context reasoning benchmark(LCR), 2025.

- S. Bai, H. Li, J. Zhang, Z. Hong, and S. Guo. Diep: Adaptive mixture-of-experts compression through differentiable expert pruning. _arXiv preprint arXiv:2509.16105_, 2025.

- DeepSeek-AI. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning, 2025. URL `https://arxiv.org/abs/2501.12948`.

- W. Fedus, B. Zoph, and N. Shazeer. Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. _Journal of Machine Learning Research_, 23(120):1–39, 2022.

- S. Gao, Y. Zhang, F. Huang, and H. Huang. Bilevelpruning: Unified dynamic and static channel pruning for convolutional neural networks. In _Proceedings of the IEEE/CVF conference on computer vision and pattern recognition_, pages 16090–16100, 2024.

- V. Gupta, K. Sinha, A. Gavrilovska, and A. P. Iyer. Lynx: Enabling efficient moe inference through dynamic batch-aware expert selection. _arXiv preprint arXiv:2411.08982_, 2024.

- W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles_, 2023.

- D. Lepikhin, H. Lee, Y. Xu, D. Chen, O. Firat, Y. Huang, M. Krikun, N. Shazeer, and Z. Chen. Gshard: Scaling giant models with conditional computation and automatic sharding. _arXiv preprint arXiv:2006.16668_, 2020.

- Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Annual Conference on Neural Information Processing Systems_, 2025.

- E. Liu, J. Zhu, Z. Lin, X. Ning, M. B. Blaschko, S. Yan, G. Dai, H. Yang, and Y. Wang. Efficient expert pruning for sparse mixture-of-experts language models: Enhancing performance and reducing inference costs. _arXiv preprint arXiv:2407.00945_, 2024.

- Z. Liu, H. Mu, X. Zhang, Z. Guo, X. Yang, K.-T. Cheng, and J. Sun. Metapruning: Meta learning for automatic neural network channel pruning. In _Proceedings of the IEEE/CVF international conference on computer vision_, pages 3296–3305, 2019.

- X. Lu, Q. Liu, Y. Xu, A. Zhou, S. Huang, B. Zhang, J. Yan, and H. Li. Not all experts are equal: Efficient expert pruning and skipping for mixture-of-experts large language models. _arXiv preprint arXiv:2402.14800_, 2024.

- C.-A. Oncescu, Q. Wu, W. T. Chung, R. Wu, B. Gopal, J. Wang, T. Dao, and B. Athiwaratkun. Opportunistic expert activation: Batch-aware expert routing for faster decode without retraining, 2025. URL `https://arxiv.org/abs/2511.02237`.

- OpenAI. gpt-oss-120b & gpt-oss-20b model card, 2025. URL `https://arxiv.org/abs/2508.10925`.

- D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y. Pang, J. Dirani, J. Michael, and S. R. Bowman. GPQA: A graduate-level google-proof q&a benchmark. In _First Conference on Language Modeling_, 2024. URL `https://openreview.net/forum?id=Ti67584b98`.

- N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, and J. Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. _arXiv preprint arXiv:1701.06538_, 2017.

- Y. Wang, X. Ma, G. Zhang, Y. Ni, A. Chandra, S. Guo, W. Ren, A. Arulraj, X. He, Z. Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. _arXiv preprint arXiv:2406.01574_, 2024.

- Y. Xie, Z. Zhang, D. Zhou, C. Xie, Z. Song, X. Liu, Y. Wang, X. Lin, and A. Xu. Moe-pruner: Pruning mixture-of-experts large language model using the hints from its router. _arXiv preprint arXiv:2410.12013_, 2024.

- J. Ying, M. Lin, Q. Sun, and Y. Cao. Beyond benchmarks: Understanding mixture-of-experts models through internal mechanisms. _arXiv preprint arXiv:2509.23933_, 2025.

- Y. Zhang and M.-A. Team. American invitational mathematics examination (aime) 2025. `https://huggingface.co/datasets/math-ai/aime25`, 2025. Dataset of the 2025 AIME competition problems.

- J. Zhou, T. Lu, S. Mishra, S. Brahma, S. Basu, Y. Luan, D. Zhou, and L. Hou. Instruction-following evaluation for large language models, 2023. URL `https://arxiv.org/abs/2311.07911`.

## A Experimental setup details

**Models:** We evaluate on two state-of-the-art MoE models: (i) DeepSeek-R1 with 1 shared expert, and 256 routing experts of which 8 are activated per token (DeepSeek-AI [2025]), and (ii) GPT-OSS 120B with 128 routing experts of which 4 are activated. (OpenAI [2025]) Both models represent production-scale architectures with different numbers of experts and routing strategies.

**Hardware and frameworks:** All inference experiments were conducted on a single p5en.48xlarge EC2 instance equipped with NVIDIA H100 GPUs. We used the vLLM inference engine for all models (Kwon et al. [2023]). For GPT-OSS-120B, we ran tensor parallelism with _TP_ = 1, while for DeepSeek-R1 we used _TP_ = 8. DeepSeek-R1 was evaluated without speculative decoding. For GPT-OSS-120B, when speculative decoding is reported, we used the EAGLE-3 head with speculation length 3 (Li et al. [2025]).

**Datasets:** We evaluate on a diverse suite of established benchmarks spanning complementary LLM capabilities. AIME2025 (Zhang and Team [2025]) measures advanced mathematical reasoning via competition-style problems requiring multi-step symbolic derivations. GPQA (Rein et al. [2024]) evaluates graduate-level scientific knowledge across physics, chemistry, and biology, with questions designed to be resistant to surface-level pattern matching and to require expert-level reasoning. MMLU-Pro (Wang et al. [2024]) tests broad language understanding across a large collection of multilingual and domain-diverse tasks, emphasizing robust generalization beyond narrow benchmarks. IFEval (Zhou et al. [2023]) assesses instruction-following fidelity by verifying whether model outputs satisfy explicit natural language constraints. AA-LCR (Artificial Analysis Team [2025]) targets long-context reasoning, requiring models to integrate and retrieve information across extended inputs with complex dependency structures.

**Baselines:** We use the original top-_k_ routing of GPT-OSS 120B and DSR1 as baselines. For GPT-OSS 120B, we compare with the baseline on standard batching (Algorithm 2) and speculative decoding scenarios (Algorithm 4). For DeepSeek-R1, we compare baseline with GPU-aware expert selection (Algortihm 6), since DSR1 has to be served on multiple GPUs.

## B Additional experiments artifacts

### B.1 Minimal Settings - Single GPU, No Speculation

- For all the data points used in Section 6.1 refer to table 3.

- For tradeoff on activated experts vs. OTTPS refer to table Figure 7

Figure 7: Trade-off between OTPS and # of activated experts for GPT-OSS 120B (BS=16, speculations off). Each datapoint is defined by the algorithm settings (batch budget _m_<sub>_l_</sub>, request budget _m_<sub>_r_</sub>, warmup _k_<sub>0</sub>). For related info refer to Section 6.1

### B.2 Speculative Decoding Settings

- For all the data points used in Section 6.2 refer to table 4.

| | Baseline | (0,1) | (12,1) | (16,1) | (24,1) | (32,1) | (0,2) | (12,2) | (24,0) |
|---|---|---|---|---|---|---|---|---|---|
| **OTPS** | | | | | | | | | |
| AIME2025 | 85.83 | **128.72 (+50.0%)** | 102.35 (+19.2%) | 96.85 (+12.8%) | 91.97 (+7.1%) | 89.23 (+4.0%) | 106.49 (+24.1%) | 91.04 (+6.1%) | 107.09 (+24.8%) |
| GPQA | 75.48 | **114.65 (+51.9%)** | 92.81 (+23.0%) | 87.70 (+16.2%) | 85.05 (+12.7%) | 81.60 (+8.1%) | 92.71 (+22.8%) | 80.36 (+6.5%) | 102.49 (+35.8%) |
| MMLUPro | 81.40 | **120.49 (+48.0%)** | 98.03 (+20.4%) | 93.21 (+14.5%) | 88.33 (+8.5%) | 85.53 (+5.1%) | 99.88 (+22.7%) | 87.37 (+7.3%) | 104.84 (+28.8%) |
| **Accuracy** | | | | | | | | | |
| AIME2025 | 87.50 | 76.67 | 83.33 | 83.33 | 86.67 | 83.33 | 83.33 | **90.00** | - |
| Drop | | -10.83 | -4.17 | -4.17 | -0.83 | -4.17 | -4.17 | **+2.50** | - |
| GPQA | 76.26 | 75.25 | 77.27 | 72.22 | 75.25 | 76.77 | 76.77 | **77.78** | - |
| Drop | | -1.01 | +1.01 | -4.04 | -1.01 | +0.51 | +0.51 | **+1.52** | - |
| MMLUPro | 80.69 | 79.15 | 79.76 | 79.87 | 80.12 | 80.01 | 80.00 | **80.80** | - |
| Drop | | -1.54 | -0.93 | -0.82 | -0.57 | -0.68 | -0.69 | **+0.11** | - |

Table 3: Trade-off between OTPS improvement and accuracy degradation across three datatsets for GPT-OSS 120B (BS=16, speculations off). Each datapoint is defined by the algorithm settings (budget ml, warm-up k0). For related info refer to Section 6.1

• For tradeoff on activated experts vs. OTTPS refer to table Figure 8

| | Baseline | (0,16,4) | (1,0,4) | (1,0,5) | (2,0,4) | (1,24,0) | (1,32,0) | (2,10,0) | (0,0,8) |
|---|---|---|---|---|---|---|---|---|---|
| **OTPS** | | | | | | | | | |
| AIME2025 | 173.07 | 185.38 (+7.1%) | **197.78 (+14.3%)** | 191.23 (+10.5%) | 181.35 (+4.8%) | 177.41 (+2.5%) | 175.28 (+1.3%) | 181.10 (+4.6%) | 186.06 (+7.5%) |
| IFBench | 163.82 | 180.60 (+10.2%) | **191.51 (+16.9%)** | 178.91 (+9.2%) | 171.15 (+4.5%) | 172.67 (+5.4%) | 170.21 (+3.9%) | 170.32 (+4.0%) | 178.04 (+8.7%) |
| LCBench | 174.01 | 179.23 (+3.0%) | **197.19 (+13.3%)** | 188.96 (+8.6%) | 184.75 (+6.2%) | 181.80 (+4.5%) | 175.37 (+0.8%) | 177.97 (+2.3%) | 176.72 (+1.6%) |
| MMLUPro | 170.07 | 182.06 (+7.1%) | **195.34 (+14.9%)** | 188.03 (+10.6%) | 177.05 (+4.1%) | 177.59 (+4.4%) | 174.40 (+2.5%) | 183.73 (+8.0%) | 177.05 (+4.1%) |
| GPQA | 159.52 | 175.06 (+9.7%) | **180.91 (+13.4%)** | 173.20 (+8.6%) | 165.44 (+3.7%) | 168.50 (+5.6%) | 161.47 (+1.2%) | 167.24 (+4.8%) | 174.48 (+9.3%) |
| **Accuracy** | | | | | | | | | |
| AIME2025 | 87.50 | 65.00 | **91.67** | 87.50 | 86.67 | 85.00 | 89.17 | 89.17 | 87.50 |
| Drop | | -22.50 | **+4.17** | 0.00 | -0.83 | -2.50 | +1.67 | +1.67 | 0.00 |
| GPQA | 76.26 | 71.59 | 76.77 | **78.28** | 77.90 | 74.37 | 74.75 | 76.89 | 76.64 |
| Drop | | -4.67 | +0.51 | **+2.02** | +1.64 | -1.89 | -1.51 | +0.63 | +0.38 |
| AALCR | 48.86 | 29.25 | 43.25 | **48.50** | **48.50** | 41.25 | 38.00 | 45.50 | 44.75 |
| Drop | | -19.61 | -5.61 | **-0.36** | **-0.36** | -7.61 | -10.86 | -3.36 | -4.11 |

Table 4: Trade-off between OTPS improvement and accuracy degradation across three datatsets for GPT-OSS 120B (BS=4, speculation length 3). Each datapoint is defined by the algorithm settings ( warm-up _k_<sub>0</sub>, batch budget _m_<sub>_l_</sub>, request budget _m_<sub>_r_</sub>). For related info refer to Section 6.2.

Figure 8: Trade-off between OTPS and # of activated experts for GPT-OSS 120B (BS=4, speculation length 3). Each datapoint is defined by the algorithm settings (warm-up _k_<sub>0</sub>, batch budget _m_<sub>_l_</sub>, request budget _m_<sub>_r_</sub>). For related info refer to Section 6.2
