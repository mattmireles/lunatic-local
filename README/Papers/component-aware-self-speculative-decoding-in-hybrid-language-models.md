# Component-Aware Self-Speculative Decoding in Hybrid Language Models

> **Paper metadata**
>
> - **Authors:** Hector Borobia, Elies Seguí-Mas, Guillermina Tormo-Carbó
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-05-01
> - **Identifier:** arXiv:2605.01106v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2605.01106v1)
> - **Ingest source:** `README/Papers/pdfs/component-aware-self-speculative-decoding-in-hybrid-language-models.pdf` ([PDF](https://arxiv.org/pdf/2605.01106))
> - **Source SHA-256:** `e97a64500bc64121fc3b9c254e6dcd2cb22f72152c87494690991922663f2b09`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models](./ready-recurrent-states-as-dynamic-context-for-speculative-drafting-in-hybrid-linear.md) — Identify which target state the proposer reads and which it must not change.
- [DASH: Drafting from Activations and State of Hybrids](./dash-drafting-from-activations-and-state-of-hybrids.md) — Identify which target state the proposer reads and which it must not change.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [STree: Speculative Tree Decoding for Hybrid State-Space Models](./stree-speculative-tree-decoding-for-hybrid-state-space-models.md) — cited in references (arXiv:2505.14969)
- **Papers:** [DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation](./dspine2-scaling-speculative-decoding-with-hybrid-linear-sparse-context-and-layer.md) — cites this paper (arXiv:2605.01106)
- **Papers:** [LumoTree: Path-Parallel Speculative Verification for Hybrid Language Models](./lumotree-path-parallel-speculative-verification-for-hybrid-language-models.md) — cites this paper (arXiv:2605.01106)

---

# Component-Aware Self-Speculative Decoding in Hybrid Language Models

Hector Borobia<sup>a,1</sup> , Elies Seguí-Mas<sup>b</sup> , Guillermina Tormo-Carbó<sup>c</sup>

> _aVRAIN – Valencian Research Institute for Artificial Intelligence, Universitat Politècnica de València, Valencia, Spain_

> _bDepartment of Economics and Social Sciences, Universitat Politècnica de València, Valencia, Spain_

> _cDepartment of Business Organisation, Universitat Politècnica de València, Valencia, Spain_

> _Email addresses:_ `hecboar@doctor.upv.es` (Hector Borobia), `eseguim@upvnet.upv.es` (Elies Seguí-Mas), `gtormo@omp.upv.es` (Guillermina Tormo-Carbó)

> 1Corresponding author.

## Abstract

Speculative decoding accelerates autoregressive inference by drafting candidate tokens with a fast model and verifying them in parallel with the target. Self-speculative methods avoid the need for an external drafter but have been studied exclusively in homogeneous Transformer architectures. We introduce _component-aware self-speculative decoding_ , the first method to exploit the internal architectural heterogeneity of hybrid language models, isolating the SSM/linear-attention subgraph as a zero-cost internal draft. We evaluate this on two architecturally distinct hybrid families: Falcon-H1 (parallel: Mamba-2 + attention per layer) and Qwen3.5 (sequential: interleaved linear and attention layers), with a pure Transformer control (Qwen2.5). Parallel hybrids achieve acceptance rates of _α_ = 0.68 at draft length _k_ = 2 under greedy decoding, while sequential hybrids yield only _α_ = 0.038—an 18 _×_ gap attributable to how each architecture integrates its components. The property is scale-invariant: Falcon-H1 at 3B reproduces the rates observed at 0.5B. We further show that perplexity degradation from a companion ablation study predicts speculative viability without running speculative decoding: a 3.15 _×_ ratio (Falcon) maps to _α_ = 0.37 at _k_ = 4, while 81.96 _×_ (Qwen) maps to _α_ = 0.019. For sequential hybrids, generic LayerSkip achieves 12 _×_ higher acceptance rates than the component-aware strategy. The composition pattern of hybrid models—not merely the presence of alternative components— determines whether component-level self-speculation is viable.

_Keywords:_ Speculative Decoding, Hybrid Language Models, State Space Models, Inference Efficiency, Self-Speculative Decoding, Architectural Analysis

## 1. Introduction

Autoregressive decoding remains the primary bottleneck for inference latency in large language models (LLMs). Each token generation requires a full forward pass through the model, making generation time proportional to sequence length regardless of hardware parallelism. Speculative decoding [1, 2] addresses this by using a fast _draft model_ to propose multiple candidate tokens, which the target model then verifies in a single parallel forward pass. When draft tokens are accepted, multiple tokens are produced per step, yielding wall-clock speedups of 1.5–3 _×_ while preserving the target model’s output distribution exactly [1].

A key practical challenge is obtaining a suitable draft model. External drafters require separate model storage and careful alignment with the target [6], while self-speculative methods—which derive the drafter from the target model itself—avoid this overhead entirely. LayerSkip [3] constructs an internal draft by exiting early; CLaSp [4] dynamically selects layers to skip via dynamic programming; SWIFT [5] adaptively identifies skippable layers on the fly. All three achieve 1.3–2.2 _×_ speedups on homogeneous Transformer architectures by exploiting layer-level redundancy.

A parallel development in model architecture has been the emergence of _hybrid language models_ that combine softmax attention with alternative sequence-processing components: state space models (SSMs) such as Mamba-2 [9] or linear attention mechanisms like Gated DeltaNet [10]. The Falcon-H1 family [11] employs a _parallel_ design where each block processes its input through both an SSM and an attention head simultaneously, summing their outputs. Qwen3.5 [12] adopts a _sequential_ design, interleaving dedicated linear attention layers with full softmax attention layers. Other notable hybrids include Jamba [13], which combines Transformer and Mamba layers with mixture-of-experts.

These hybrid architectures present a unique opportunity for self-speculative decoding that existing methods cannot exploit. Rather than skipping layers (which treats the model as a homogeneous stack), one can _isolate the alternative component subgraph_ —running only the SSM or linear attention pathway and suppressing attention—to produce a computationally cheaper draft. The SSM pathway operates in _O_ (1) memory per token (via recurrent state, with no KV cache), providing a natural computational advantage for drafting.

However, whether this _component-aware self-speculation_ is viable depends on how close the SSM-only output distribution is to the full hybrid model’s distribution. If the attention pathway contributes only refinements, the SSM subgraph should produce good draft tokens. If attention is essential for core language modeling, the SSM-only distribution will diverge catastrophically, and most draft tokens will be rejected.

In this paper, we investigate this question systematically. We introduce component-aware self-speculative decoding for hybrid LLMs and evaluate it across two fundamentally different hybrid architectures. Our contributions are:

1. We propose _component-aware self-speculative decoding_ , the first self-speculation method that exploits architectural heterogeneity in hybrid models by isolating the SSM/linear-attention subgraph as a zero-cost internal draft model (Section 3).

2. We demonstrate a stark _architectural determinism_ : parallel hybrids (Falcon-H1) achieve acceptance rates of _α_ = 0.68 at _k_ = 2, while sequential hybrids (Qwen3.5) yield only _α_ = 0.038, establishing that the component integration pattern—not merely the presence of alternative components—determines speculative viability (Section 5.2).

3. We show this property is _scale-invariant_ : Falcon-H1 at 3B parameters reproduces the acceptance rates observed at 0.5B, ruling out model size as a confound (Section 5.3).

4. We establish that _functional component ablation predicts speculative viability_ : the perplexity degradation ratio from a companion study [19] exhibits a perfect inverse correlation with acceptance rate, providing a cheap diagnostic for whether component-aware self-speculation will work on a given architecture (Section 5.4).

5. We provide a _strategy comparison_ showing that for sequential hybrids where component-aware self-speculation fails, generic LayerSkip achieves 12 _×_ higher acceptance rates, while for parallel hybrids, component-aware self-speculation remains the best available strategy (Section 5.6).

## 2. Background and Related Work

### 2.1. Speculative Decoding

Speculative decoding was independently proposed by Leviathan et al. [1] and Chen et al. [2]. The core idea is a draft-then-verify paradigm: a small, fast model generates _k_ candidate tokens autoregressively, and the target model verifies all _k_ tokens in a single forward pass. Accepted tokens are guaranteed to follow the target model’s distribution exactly through a rejection sampling scheme. When the draft model closely approximates the target, multiple tokens are accepted per verification step, yielding wall-clock speedups proportional to the expected number of accepted tokens.

The theoretical speedup depends on two factors: the acceptance rate _α_ (the probability that a draft token matches the target distribution sufficiently to be accepted) and the computational cost ratio between drafting and verification. Formally, for _k_ draft tokens with per-token acceptance probability _α_ , the expected number of tokens generated per round is (1 _− α_<sup>_k_+1</sup> ) _/_ (1 _− α_ ), and the speedup is approximately:

$$S \approx \frac{(1-\alpha^{k+1})/(1-\alpha)}{1 + k \cdot c_{\text{draft}}/c_{\text{verify}}} \tag{1}$$

where _c_ draft _/c_ verify is the FLOP ratio of the draft model to the target model.

### 2.2. Self-Speculative Decoding

Self-speculative methods eliminate the need for a separate draft model by deriving the drafter from the target itself. LayerSkip [3] trains with progressive layer dropout and shared early exits, enabling self-speculative decoding where early layers draft tokens and remaining layers verify. It achieves speedups of up to 2.16 _×_ on LLaMA models. CLaSp [4] introduces a plug-and-play layer-skipping strategy using dynamic programming to optimize which layers to skip, achieving 1.3–1.7 _×_ speedups on LLaMA-3 without additional training. SWIFT [5] adaptively selects layers to skip based on input-dependent layer sparsity, reaching 1.3–1.6 _×_ speedups across diverse tasks. More recently, ConfLayers [17] uses confidence-based layer selection, and KnapSpec [18] formulates draft model selection as a knapsack problem to optimize throughput.

All existing self-speculative methods share a common assumption: the model is a homogeneous stack of similar layers, and the drafting strategy consists of skipping or shortcutting some of these layers. This assumption breaks down in hybrid architectures, where layers contain fundamentally different computational components.

### 2.3. Hybrid Architectures

Hybrid language models combine softmax attention with alternative sequence-processing mechanisms to achieve better efficiency–performance trade-offs. Two integration paradigms have emerged:

_Parallel hybrids._ process each input through both components simultaneously within the same layer. Falcon-H1 [11] computes both a Mamba-2 SSM output and an attention output for each token, summing them: _hℓ_ = _fℓ_<sup>(ssm)</sup> ( _hℓ−_ 1) + _fℓ_<sup>(attn)</sup> ( _hℓ−_ 1). This design allows each component to contribute additively at every layer.

_Sequential hybrids._ dedicate entire layers to one component type. Qwen3.5 [12] interleaves 18 Gated DeltaNet linear attention layers with 6 full softmax attention layers across its 24-layer stack. Information flows through both component types in sequence, with each layer processing the output of the previous one regardless of type.

Other hybrid designs include Jamba [13], which interleaves Transformer and Mamba layers with mixture-of-experts, and Samba [14], which combines Mamba with sliding-window attention. Wang et al. [15] conducted a systematic analysis of 72 hybrid models, finding that optimal linear-to-attention ratios lie between 3:1 and 6:1.

### 2.4. SSM-Based Drafting

The use of SSMs for speculative drafting has been explored with _external_ drafters. Mamba Drafters [6] trains a separate Mamba model to draft for a Transformer target, leveraging the SSM’s linear-time complexity for faster drafting. STree [7] extends tree-based speculative decoding to SSM and hybrid architectures but still uses external draft models. RAD [8] uses self-speculative decoding as a diagnostic tool to identify redundant attention layers in hybrid models, which are then replaced with SSM components via distillation.

Critically, none of these works proposes using the _internal_ SSM/linear-attention branch of a hybrid model as its own draft model. Our work fills this gap by asking: given a hybrid model already trained with both component types, can its SSM-only subgraph serve as a zero-cost self-speculative drafter?

## 3. Method: Component-Aware Self-Speculation

### 3.1. Hybrid Model Formalization

Let _MH_ be a hybrid language model with _L_ layers, where each layer _ℓ_ contains an alternative component _fℓ_<sup>(alt)</sup> (SSM or linear attention) and an attention component _fℓ_<sup>(attn)</sup> (softmax attention), combined by a composition function _gℓ_ .

For a **parallel hybrid** (e.g., Falcon-H1), both components process the same input and their outputs are summed:

$$h_\ell = f_\ell^{(\text{ssm})}(h_{\ell-1}) + f_\ell^{(\text{attn})}(h_{\ell-1}) \tag{2}$$

For a **sequential hybrid** (e.g., Qwen3.5), layers are partitioned into disjoint sets _L_ lin and _L_ attn:

$$h_\ell = \begin{cases} f_\ell^{(\text{lin})}(h_{\ell-1}) & \text{if } \ell \in \mathcal{L}_{\text{lin}} \\ f_\ell^{(\text{attn})}(h_{\ell-1}) & \text{if } \ell \in \mathcal{L}_{\text{attn}} \end{cases} \tag{3}$$

where _L_ lin _∪L_ attn = _{_ 1 _, . . . , L}_ and _L_ lin _∩L_ attn = _∅_ .

### 3.2. Extracting the Component Subgraph

We define the _draft model MS_ as the subgraph obtained by suppressing all attention contributions:

_Parallel (Falcon-H1)._ Zero the attention output at every layer:

$$h_\ell^{(S)} = f_\ell^{(\text{ssm})}(h_{\ell-1}^{(S)}) \tag{4}$$

_Sequential (Qwen3.5)._ Apply identity pass-through for attention layers:

$$h_\ell^{(S)} = \begin{cases} f_\ell^{(\text{lin})}(h_{\ell-1}^{(S)}) & \text{if } \ell \in \mathcal{L}_{\text{lin}} \\ h_{\ell-1}^{(S)} & \text{if } \ell \in \mathcal{L}_{\text{attn}} \end{cases} \tag{5}$$

Both variants produce an output distribution _PS_ ( _· | x_ 1: _t_ ) over the vocabulary. The draft model requires no additional parameters, no training, and no external model—it is extracted from the target model at inference time by modifying the forward pass.

Implementation is straightforward: we register forward hooks that either zero out the attention output (parallel) or skip the attention computation entirely (sequential), leaving the remaining components, layer norms, and the language model head unchanged.

### 3.3. Draft Generation and Verification Protocol

Given a prefix _x_ 1: _t_ , the speculative decoding round proceeds as follows:

_Draft phase. MS_ generates _k_ tokens _x_ ˜ _t_ +1 _, . . . ,_ ˜ _xt_ + _k_ autoregressively, recording the draft probabilities _PS_ (˜ _xt_ + _i | x_ 1: _t_ + _i−_ 1) for each position _i ∈{_ 1 _, . . . , k}_ .

_Verification phase. MH_ processes the concatenated sequence [ _x_ 1: _t,_ ˜ _xt_ +1: _t_ + _k_ ] in a single forward pass, computing _PH_ ( _· | x_ 1: _t_ + _i−_ 1) for all _i_ simultaneously.

_Acceptance._ For each position _i_ from 1 to _k_ , we apply the standard rejection sampling rule [1]:

$$\text{Accept } \tilde{x}_{t+i} \text{ with probability } \min\left(1, \frac{P_H(\tilde{x}_{t+i} \mid x_{1:t+i-1})}{P_S(\tilde{x}_{t+i} \mid x_{1:t+i-1})}\right) \tag{6}$$

All tokens up to the first rejection are accepted. At the rejection point, a correction token is sampled from the residual distribution _P_ res( _x_ ) = norm(max(0 _, PH_ ( _x_ ) _− PS_ ( _x_ ))). This guarantees that the final output distribution is exactly _PH_ , making the procedure lossless.

Under greedy decoding ( _T_ = 0), the acceptance criterion simplifies: token _x_ ˜ _t_ + _i_ is accepted if and only if arg max _PS_ ( _·_ ) = arg max _PH_ ( _·_ ) at position _i_ . The _all-token acceptance rate_ for a sequence of _k_ draft tokens is:

$$\alpha(k) = \prod_{i=1}^{k} P\left[\arg\max P_S(\cdot \mid x_{1:t+i-1}) = \arg\max P_H(\cdot \mid x_{1:t+i-1})\right] \tag{7}$$

### 3.4. Theoretical Speedup Analysis

The computational advantage of the SSM-only draft arises from eliminating the attention computation. For a model with hidden dimension _d_ , the per-token decode cost of the full model includes both SSM and attention computations; the draft model eliminates the latter.

We estimate the FLOP ratio _c_ draft _/c_ verify by counting the parameters used in each mode. For Falcon-H1-0.5B, the SSM-only pathway uses approximately 78.4% of the full model’s FLOPs. For Qwen3.5-0.8B, the linear-only pathway (skipping 6 of 24 layers) uses approximately 77.3%.

Combining the FLOP ratio with the empirically measured acceptance rates via Equation 1, we obtain theoretical speedup estimates. Crucially, the SSM pathway has _O_ (1) sequence-length cost (maintaining only a fixed-size recurrent state), whereas attention requires _O_ ( _n_ ) memory access for the KV cache at sequence length _n_ . This advantage grows with context length but is not captured by the FLOP ratio alone.

Table 1: Models evaluated. All models are base (pre-trained, not instruction-tuned) variants.

|**Model**|**Params**|**Architecture**|**Draft Strategy**|
|---|---|---|---|
|Qwen3.5-0.8B-Base|752M|Sequential hybrid (18 lin + 6 attn)|Linear-only|
|Falcon-H1-0.5B-Base|521M|Parallel hybrid (36 SSM + 36 attn)|SSM-only|
|Qwen2.5-0.5B|494M|Pure Transformer (24 attn layers)|LayerSkip 33%|
|Falcon-H1-3B-Base|3.15B|Parallel hybrid (32 SSM + 32 attn)|SSM-only|

## 4. Experimental Setup

### 4.1. Models

We evaluate four models spanning two hybrid architectures and a pure Transformer control (Table 1).

**Falcon-H1-0.5B-Base** and **Falcon-H1-3B-Base** are parallel hybrids from the Falcon-H1 family [11], where every layer contains both a Mamba-2 SSM branch and a multi-head attention branch operating in parallel. The 0.5B model has 36 layers; the 3B model has 32 layers.

**Qwen3.5-0.8B-Base** is a sequential hybrid from the Qwen3 family [12], interleaving 18 Gated DeltaNet linear attention layers with 6 softmax attention layers across a 24-layer stack (ratio 3:1).

**Qwen2.5-0.5B** is a pure Transformer control [20] with 24 standard attention layers, on which we apply LayerSkip (skipping 33% of layers) as a baseline self-speculative strategy.

### 4.2. Draft Strategies

For the hybrid models, the component-aware strategy suppresses the attention pathway as described in Section 3.2. For Qwen3.5, we additionally evaluate LayerSkip (skipping 33% of layers, selected uniformly) and early-exit (using only the first 50% of layers) as alternative self-speculative strategies.

### 4.3. Evaluation Protocol

All experiments use WikiText-2 [21] validation split as the primary evaluation corpus, with 200 prompts per condition (truncated to 512 tokens). We evaluate at draft lengths _k ∈{_ 2 _,_ 4 _,_ 8 _}_ and temperatures _T ∈{_ 0.0 _,_ 0.6 _}_ . Task-specific evaluation uses MMLU [22], GSM8K [23], and Alpaca-format instruction prompts.

The primary metric is the _all-token acceptance rate α_ ( _k_ ): the fraction of _k_ -token draft sequences where all _k_ tokens are accepted. We report 95% bootstrap confidence intervals computed over 10,000 resamples.

### 4.4. Infrastructure

All experiments run on a single NVIDIA L4 24GB GPU (RunPod) using PyTorch 2.x and HuggingFace Transformers. Wall-clock timing uses `torch.cuda.Event` for precise GPU-side measurement.

## 5. Results

### 5.1. Draft Quality: Distribution Divergence

We first measure how much the draft distribution _PS_ diverges from the full model distribution _PH_ by computing the total variation distance _D_ TV( _PS, PH_ ) over the top-100 logits at each position (Table 2).

Table 2: Total variation distance between the draft and full model output distributions, averaged over 100 prompts. Lower values indicate better draft quality.

|**Model**|_D_**TV (mean)**|**Top-1 Agreement**|
|---|---|---|
|Qwen3.5-0.8B|0.803|0.203|
|Falcon-H1-0.5B|0.302|0.658|
|Qwen2.5-0.5B (LayerSkip)|0.473|0.496|
|Falcon-H1-3B|0.307|0.671|

The divergence immediately reveals the architectural contrast. Falcon-H1-0.5B achieves _D_ TV = 0.302, indicating that the SSM-only subgraph produces distributions reasonably close to the full model. Qwen3.5-0.8B shows _D_ TV = 0.803, meaning the linear-only subgraph diverges substantially from the full model. The pure Transformer with LayerSkip falls between the two at _D_ TV = 0.473. Falcon-H1-3B achieves the lowest divergence at _D_ TV = 0.307, with top-1 agreement of 67.1%.

### 5.2. Acceptance Rates: Parallel vs Sequential

Table 3 presents the core result: all-token acceptance rates under greedy decoding across draft lengths.

The results demonstrate an unambiguous architectural effect (Figure 1). Falcon-H1-0.5B (parallel hybrid) achieves _α_ = 0.680 at _k_ = 2, meaning that 68% of two-token draft sequences from the SSM-only subgraph match the full model’s greedy output exactly. This rate exceeds even the pure Transformer control with LayerSkip ( _α_ = 0.520).

Table 3: All-token acceptance rate _α_ ( _k_ ) under greedy decoding ( _T_ = 0.0). Values in brackets are 95% bootstrap confidence intervals.

|**Model**|_k_ = 2|_k_ = 4|_k_ = 8|
|---|---|---|---|
|Qwen3.5-0.8B|0.038<br>[0.018, 0.060]|0.019<br>[0.009, 0.030]|0.009<br>[0.004, 0.015]|
|Falcon-H1-0.5B|0.680<br>[0.620, 0.738]|0.370<br>[0.335, 0.405]|0.186<br>[0.168, 0.203]|
|Qwen2.5-0.5B|0.520<br>[0.468, 0.573]|0.326<br>[0.285, 0.370]|0.179<br>[0.153, 0.206]|
|Falcon-H1-3B|0.590<br>[0.528, 0.650]|0.351<br>[0.310, 0.395]|0.186<br>[0.161, 0.212]|

Qwen3.5-0.8B (sequential hybrid) achieves only _α_ = 0.038 at _k_ = 2—an 18 _×_ gap. Fewer than 4% of two-token drafts from the linear-only subgraph match the full model. This is consistent with the high _D_ TV = 0.803 measured in Section 5.1.

The acceptance rates under temperature sampling ( _T_ = 0.6) follow the same pattern (Table 4). Falcon-H1-0.5B maintains _α_ = 0.560 at _k_ = 2, while Qwen3.5-0.8B reaches only _α_ = 0.073. Temperature sampling slightly relaxes the acceptance criterion (since the stochastic verification rule can accept approximate matches), but the fundamental architectural gap persists.

### 5.3. Scale Invariance

A potential objection is that the acceptance rates might improve with model scale—perhaps larger sequential hybrids develop better SSM-only language modeling. Falcon-H1-3B provides evidence against this. At _k_ = 4, Falcon-H1-3B achieves _α_ = 0.351 under greedy decoding, compared to _α_ = 0.370 for Falcon-H1-0.5B. The rates are statistically indistinguishable, with overlapping 95% bootstrap confidence intervals. At _k_ = 8, both achieve _α_ = 0.186 identically.

Table 4: Acceptance rate _α_ ( _k_ ) under temperature sampling ( _T_ = 0.6).

|**Model**|_k_ = 2|_k_ = 4|_k_ = 8|
|---|---|---|---|
|Qwen3.5-0.8B|0.073|0.040|0.009|
|Falcon-H1-0.5B|0.560|0.388|0.224|
|Qwen2.5-0.5B|0.428|0.306|0.191|
|Falcon-H1-3B|0.495|0.374|0.218|

This scale invariance suggests that the acceptance rate is determined by the architectural integration pattern (parallel vs. sequential), not by model capacity. The parallel architecture’s additive composition (Eq. 2) inherently ensures that the SSM branch produces outputs close to the full model, regardless of scale.

### 5.4. Task Dependence and Ablation Correlation

Acceptance rates vary across tasks (Table 5). For Falcon-H1-0.5B, mathematical reasoning (GSM8K: _α_ = 0.495) benefits most from component-aware self-speculation, while factual recall (MMLU: _α_ = 0.208) benefits least—consistent with the hypothesis that attention is more critical for factual retrieval tasks [16].

Figure 1: Self-speculative decoding acceptance under greedy decoding. (a) Per-token acceptance rate _α_ as a function of draft length _k_ , with 95% bootstrap confidence intervals (shaded). The 18 _×_ gap between Falcon-H1 ( _α ≈_ 0.68 at _k_ = 2) and Qwen3.5 ( _α ≈_ 0.038) is the central finding. Falcon-H1-3B closely tracks Falcon-H1-0.5B, demonstrating scale invariance. (b) Mean accepted tokens per speculation round (¯ _τ_ ).

_Connection to ablation data._ Our companion paper [19] performed systematic functional component ablation on the same models, measuring perplexity when attention components were removed. Table 6 shows the correlation between ablation-measured perplexity degradation and speculative acceptance rates.

The correlation is striking: Falcon-H1, whose perplexity increases only 3.15 _×_ when attention is removed, achieves _α_ = 0.370 at _k_ = 4. Qwen3.5, whose perplexity increases 81.96 _×_ —indicating catastrophic dependence on attention—achieves only _α_ = 0.019. This is a perfect inverse relationship: the more a model relies on its attention pathway, the less viable component-aware self-speculation becomes.

Table 5: Task-dependent acceptance rates ( _k_ = 4, _T_ = 0.0).

|**Model**|**MMLU**|**GSM8K**|**Alpaca**|
|---|---|---|---|
|Qwen3.5-0.8B|0.013|0.001|0.011|
|Falcon-H1-0.5B|0.208|0.495|0.300|
|Qwen2.5-0.5B|0.268|0.106|0.126|

Table 6: Correlation between functional ablation (companion study) and speculative acceptance rate. PPL ratio = perplexity with attention removed / baseline perplexity.

|**Model**|**PPL base**|**PPL no-attn**|**PPL ratio**|_α_(_k_=4)|
|---|---|---|---|---|
|Qwen3.5-0.8B|7.624|624.843|_×_81.96|0.019|
|Falcon-H1-0.5B|5.621|17.725|_×_3.15|0.370|

This connection is practically significant. Running the functional ablation from [19] requires only a single perplexity evaluation (minutes of compute), whereas measuring acceptance rates requires implementing the full speculative decoding pipeline and running hundreds of generations. Ablation data can thus serve as a cheap, reliable predictor of speculative viability for new hybrid architectures.

### 5.5. Implementation Overhead Analysis

Table 7 reports wall-clock speedup measurements. All values are below 1.0 _×_ , indicating that our Python-level implementation does not achieve practical speedup over standard autoregressive decoding.

This overhead is entirely attributable to the research implementation, which uses Python-level forward hooks for mode switching, separate sequential forward passes for draft and verification, and no KV cache sharing between draft and verify phases. Production speculative decoding systems (e.g., those in vLLM [24] or TensorRT-LLM) use fused CUDA kernels, batched verification, and shared KV caches that eliminate these overheads.

Table 7: Wall-clock speedup relative to autoregressive decoding. Values _<_ 1.0 _×_ indicate slowdown due to implementation overhead.

|**Model**|_k_ = 2|_k_ = 4|_k_ = 8|
|---|---|---|---|
|Qwen3.5-0.8B|0.026×|0.016×|0.009×|
|Falcon-H1-0.5B|0.342×|0.311×|0.245×|
|Qwen2.5-0.5B|0.496×|0.356×|0.195×|
|Falcon-H1-3B|0.148×|0.161×|0.141×|

To quantify the gap, we compare theoretical and empirical speedups. For Falcon-H1-0.5B at _k_ = 2: with _α_ = 0.680 and _c_ draft _/c_ verify = 0.784, Equation 1 predicts _S_ theory = 0.92 _×_ . The empirical _S_ wall = 0.342 _×_ is 2.7 _×_ lower, consistent with the known overhead of Python-level speculative decoding. For comparison, LayerSkip reports that its CUDA-optimized implementation recovers 85–95% of the theoretical speedup [3].

The theoretical speedup for Falcon-H1-0.5B (0.92 _×_ ) being below 1.0 _×_ reflects the high FLOP ratio ( _c_ draft _/c_ verify = 0.784): since the SSM-only draft uses 78.4% of the full model’s FLOPs, the drafting cost is substantial. With optimized implementations that exploit the SSM’s _O_ (1) sequence-length cost and KV cache elimination, the effective cost ratio would decrease, particularly for longer sequences.

Table 8: Comparison of self-speculation strategies on Qwen3.5-0.8B ( _k_ = 4, _T_ = 0.0).

|**Strategy**|**Acceptance Rate**|
|---|---|
|Linear-only (component-aware)|0.019|
|LayerSkip 33% (generic)|0.233|
|Early-exit 50%|0.000|

### 5.6. Component-Aware vs Generic Self-Speculation Strategies

For Qwen3.5-0.8B, where component-aware self-speculation fails, we compare alternative strategies (Table 8).

LayerSkip achieves _α_ = 0.233, which is 12.3 _×_ higher than the component-aware strategy ( _α_ = 0.019). This demonstrates that for sequential hybrids, the generic strategy of skipping layers—which preserves the interleaving of component types—works far better than isolating a single component type. The early-exit strategy (using only the first 12 layers) achieves _α_ = 0.000, indicating that the bottom half of the model alone produces no useful draft tokens.

This result has a clear architectural explanation. In Qwen3.5’s sequential design, removing all attention layers breaks the information flow: the model was trained with alternating linear and attention layers, and attention layers provide global context that linear layers rely on. Skipping individual layers preserves the alternating pattern. In contrast, Falcon-H1’s parallel design means removing attention at each layer still leaves a complete, coherent SSM pathway.

Table 9: Output match rate between speculative and autoregressive decoding (greedy, 100 prompts).

|**Model**|**Match Rate**|
|---|---|
|Qwen3.5-0.8B|96%|
|Falcon-H1-0.5B|96%|
|Qwen2.5-0.5B|90%|

### 5.7. Output Quality Verification

To confirm that our implementation preserves the lossless property of speculative decoding, we compare outputs generated with and without speculation (Table 9).

Match rates are 90–96% rather than 100% due to floating-point nondeterminism in `bfloat16` inference: when the top-1 and top-2 logits differ by less than the bf16 precision threshold ( _≈_ 10<sup>_−2</sup> ), the argmax can flip between runs. This is a known artifact [3] and does not indicate a violation of the lossless guarantee, which holds in exact arithmetic. Falcon-H1-3B is omitted from this table; it uses the identical `ssm_only` draft path as Falcon-H1-0.5B and inherits the same lossless guarantee, which follows from the rejection sampling rule (Eq. 6) regardless of model scale.

## 6. Discussion

### 6.1. Why Parallel Hybrids Succeed and Sequential Hybrids Fail

The 18 _×_ gap in acceptance rates between Falcon-H1 and Qwen3.5 is not a matter of degree but of kind, traceable to the fundamental difference in how each architecture integrates its components.

In a parallel hybrid, the SSM and attention branches are _additive contributors_ to a shared representation. Removing attention reduces the quality of each layer’s output but does not break the information flow—every layer still receives a coherent hidden state from the previous layer’s SSM computation. The SSM branch can be thought of as the “backbone” that carries the primary signal, with attention providing supplementary context. Our companion study [19] confirmed this: removing attention from Falcon-H1 increases perplexity by only 3.15 _×_ , indicating that the SSM branch alone is a competent (if imperfect) language model.

In a sequential hybrid, attention layers are _serial processing stages_ in the information pipeline. Removing them creates discontinuities in the forward pass: the 18 linear attention layers were trained expecting input processed by alternating attention layers. When attention layers are replaced by identity functions, the linear layers receive representations that differ significantly from their training distribution. The 81.96 _×_ perplexity increase confirms catastrophic failure of the linear-only subgraph.

### 6.2. Practical Guidelines

Based on our findings, we propose the following guidelines for practitioners:

_For parallel hybrids._ (Falcon-H1, and architectures with per-layer component parallelism): Component-aware self-speculation is viable and should be preferred over generic LayerSkip, as it achieves higher acceptance rates ( _α_ = 0.680 vs. the 0.520 of LayerSkip on the Transformer control at _k_ = 2) while exploiting the SSM’s _O_ (1) sequence-length advantage.

_For sequential hybrids._ (Qwen3.5, Jamba, and architectures with interleaved layer types): Component-aware self-speculation is not viable. Generic LayerSkip or CLaSp should be used instead, as they preserve the alternating component structure. Our data show LayerSkip achieving 12 _×_ higher acceptance rates than the component-aware strategy on Qwen3.5.

_For new hybrid architectures._ Before implementing speculative decoding, run the functional component ablation from [19]. If removing the attention pathway increases perplexity by less than _∼_ 5 _×_ , component-aware self-speculation is likely viable. If the increase exceeds _∼_ 20 _×_ , it is not.

### 6.3. Ablation as a Predictor of Speculative Viability

The connection between functional ablation and speculative acceptance rates is, to our knowledge, novel. It converts the ablation framework from a purely interpretive tool (understanding component roles) into a _predictive_ one (forecasting whether a given inference acceleration strategy will work). This has immediate practical value: as new hybrid architectures are proposed, a single perplexity evaluation under component ablation can predict whether they are suitable for component-aware self-speculation, without the engineering cost of building a full speculative decoding system.

### 6.4. Relationship to Concurrent Work

RAD [8] independently uses self-speculative decoding as a diagnostic for hybrid models, but with a different goal: identifying redundant attention layers for replacement with SSM components via distillation. Our work is complementary—RAD modifies the model, while we use the model as-is for inference acceleration. The diagnostic insight is shared: both works find that the divergence between SSM-only and full-model distributions is informative about the model’s internal structure.

## 7. Limitations and Future Work

_Scale._ Our experiments cover models up to 3B parameters. While the scale-invariance observed between 0.5B and 3B is encouraging, we cannot confirm whether the same architectural determinism holds at 7B+ scales, where the relative contribution of attention may shift. Extending to larger models (e.g., Falcon-H1-7B) is a priority for future work.

_Implementation._ Wall-clock speedups remain below 1.0 _×_ due to our research-grade Python implementation. An optimized implementation with fused CUDA kernels, batched verification, and proper KV cache sharing is needed to realize the theoretical gains. We provide the theoretical analysis (Section 5.5) to estimate the expected speedup under optimized conditions.

_Architecture coverage._ We evaluate two hybrid architectures (Falcon-H1 and Qwen3.5). Other hybrid designs—such as Jamba’s Transformer-Mamba-MoE blocks or Samba’s sliding-window attention—may exhibit different component integration patterns. Our framework and ablation-based predictor generalize straightforwardly to these architectures.

_Optimal draft length._ Our theoretical analysis suggests _k_<sup>_∗_</sup> = 2 as the optimal draft length for all models given the high FLOP ratios. With reduced effective cost ratios (e.g., through KV cache elimination at long contexts), larger _k_ values may become optimal. Adaptive draft length selection, as in SWIFT [5], could further improve practical performance.

_Tree-based verification._ We evaluate standard linear verification (accept all tokens up to the first rejection). Tree-based methods such as STree [7] could increase the effective acceptance rate by exploring multiple continuation paths. Combining component-aware drafting with tree verification is a promising direction.

## 8. Conclusion

We introduced component-aware self-speculative decoding, the first method to exploit the internal architectural heterogeneity of hybrid language models for inference acceleration. By isolating the SSM/linear-attention subgraph and suppressing the attention pathway, we construct a zero-cost internal draft model that requires no external model, no additional parameters, and no training.

Our experiments across four models and two hybrid architectures establish a clear architectural determinism. Parallel hybrids, where SSM and attention operate as additive contributors within each layer, produce SSM-only drafts close enough to the full model to achieve acceptance rates of 68% at _k_ = 2 (Falcon-H1-0.5B). Sequential hybrids, where linear and attention layers alternate as serial stages, produce linear-only drafts that diverge catastrophically, yielding acceptance rates below 4% (Qwen3.5-0.8B). This is a structural property: it holds across model scales (0.5B to 3B), decoding temperatures (greedy and sampling), and task types (factual, mathematical, instruction-following).

We further demonstrated that functional component ablation data— specifically, the perplexity degradation when attention is removed—serve as a reliable predictor of speculative viability, establishing a practical diagnostic that avoids the engineering cost of implementing and benchmarking the full speculative system. For sequential hybrids where component-aware self-speculation fails, generic layer-skipping methods remain effective, achieving 12 _×_ higher acceptance rates.

These findings carry direct implications for the design of efficient hybrid inference systems: architects who wish to enable component-aware self-speculation should favor parallel integration of SSM and attention components within each layer, ensuring that the SSM pathway alone constitutes a competent draft model.

## Code and Data Availability

The complete experimental pipeline—including the Jupyter notebook reproducing all results, intermediate experiment checkpoints, raw acceptance rate and divergence CSVs, ablation correlation data, and all publication figures—is available at `https://github.com/hecboar/hybrid-speculative-decoding` . The pipeline is checkpoint-safe (completed experiments auto-skip on re-run) and runs on a single NVIDIA L4 24GB GPU.

## Acknowledgments

We thank the Falcon-H1 and Qwen development teams for releasing their model weights.

## References

- [1] Y. Leviathan, M. Kalman, Y. Matias, Fast inference from transformers via speculative decoding, in: Proceedings of the International Conference on Machine Learning (ICML), 2023.

- [2] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper, Accelerating large language model decoding with speculative sampling, arXiv preprint arXiv:2302.01318, 2023.

- [3] M. Elhoushi, A. Shrivastava, D. Liskovich, B. Hosmer, B. Wasti, L. Lai, A. Mahmoud, B. Acun, S. Agarwal, A. Roman, A. A. Aly, B. Chen, C.-J. Wu, LayerSkip: Enabling early exit inference and self-speculative decoding, arXiv preprint arXiv:2404.16710, 2024.

- [4] L. Chen, R. Shan, H. Wang, L. Wang, Z. Liu, R. Luo, J. Wang, H. Alinejad-Rokny, M. Yang, CLaSp: In-context layer skip for self-speculative decoding, arXiv preprint arXiv:2505.24196, 2025.

- [5] H. Xia, Y. Li, J. Zhang, C. Du, W. Li, SWIFT: On-the-fly self-speculative decoding for LLM inference acceleration, arXiv preprint arXiv:2410.06916, 2024.

- [6] D. Choi, S. Oh, S. Dingliwal, J. Tack, K. Kim, W. Song, S. Kim, I. Han, J. Shin, A. Galstyan, S. Katiyar, S. B. Bodapati, Mamba drafters for speculative decoding, arXiv preprint arXiv:2506.01206, 2025.

- [7] Y. Wu, Z. Qin, A. Wong, S. Soatto, STree: Speculative tree decoding for hybrid state-space models, arXiv preprint arXiv:2505.14969, 2025.

- [8] Y. Hoshino, H. Tachibana, M. Inahara, H. Takegawa, RAD: Redundancy-aware distillation for hybrid models via self-speculative decoding, arXiv preprint arXiv:2505.22135, 2025.

- [9] T. Dao, A. Gu, Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality, in: Proceedings of the International Conference on Machine Learning (ICML), 2024.

- [10] S. Yang, B. Wang, Y. Shen, R. Panda, Y. Kim, Gated linear attention transformers with hardware-efficient training, in: Proceedings of the International Conference on Machine Learning (ICML), 2024.

- [11] J. Zuo, M. Velikanov, I. Chahed, Y. Belkada, D. E. Rhayem, G. Kunsch, H. Hacid, et al., Falcon-H1: A family of hybrid-head language models redefining efficiency and performance, arXiv preprint arXiv:2507.22448, 2025.

- [12] Qwen Team, Qwen3.5: Towards native multimodal agents, `https://qwen.ai/blog?id=qwen3.5` , 2026.

- [13] O. Lieber, B. Lenz, H. Bata, G. Cohen, J. Osin, I. Dalmedigos, E. Safahi, et al., Jamba: A hybrid Transformer-Mamba language model, arXiv preprint arXiv:2403.19887, 2024.

- [14] L. Ren, Y. Liu, Y. Lu, Y. Shen, C. Liang, P. Abbeel, Samba: Simple hybrid state space models for efficient unlimited context language modeling, arXiv preprint arXiv:2406.07522, 2024.

- [15] D. Wang, R.-J. Zhu, S. Abreu, Y. Shan, T. Kergan, Y. Pan, Y. Chou, et al., A systematic analysis of hybrid linear attention, arXiv preprint arXiv:2507.06457, 2025.

- [16] R. Ren, Z. Li, Y. Liu, Exploring the limitations of Mamba in COPY and CoT reasoning, arXiv preprint arXiv:2410.03810, 2024.

- [17] W. Amer, U. Das, F. Kurdahi, ConfLayers: Adaptive confidence-based layer skipping for self-speculative decoding, arXiv preprint arXiv:2604.14612, 2026.

- [18] S. Cha, G. Kim, D. Han, T. Yang, I. Han, KnapSpec: Self-speculative decoding via adaptive layer selection as a knapsack problem, arXiv preprint arXiv:2602.20217, 2026.

- [19] H. Borobia, E. Seguí-Mas, G. Tormo-Carbó, Functional component ablation reveals specialization patterns in hybrid language model architectures, arXiv preprint arXiv:2603.22473, 2026. `https://arxiv.org/abs/2603.22473`

- [20] Qwen Team, Qwen2.5: A party of foundation models, `https://qwenlm.github.io/blog/qwen2.5/` , 2024.

- [21] S. Merity, C. Xiong, J. Bradbury, R. Socher, Pointer sentinel mixture models, in: Proceedings of the International Conference on Learning Representations (ICLR), 2017.

- [22] D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, J. Steinhardt, Measuring massive multitask language understanding, in: Proceedings of the International Conference on Learning Representations (ICLR), 2021.

- [23] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, J. Schulman, Training verifiers to solve math word problems, arXiv preprint arXiv:2110.14168, 2021.

- [24] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. Gonzalez, H. Zhang, I. Stoica, Efficient memory management for large language model serving with PagedAttention, in: Proceedings of the Symposium on Operating Systems Principles (SOSP), 2023.
