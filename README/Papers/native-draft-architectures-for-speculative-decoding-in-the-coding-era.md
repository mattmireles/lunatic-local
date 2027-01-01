# Native Draft Architectures for Speculative Decoding in the Coding Era

> **Paper metadata**
>
> - **Authors:** Haoyang Su, Weiran Huang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-03
> - **Identifier:** arXiv:2612.05048v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.05048v1)
> - **Ingest source:** `README/Papers/pdfs/native-draft-architectures-for-speculative-decoding-in-the-coding-era.pdf` ([PDF](https://arxiv.org/pdf/2612.05048))
> - **Source SHA-256:** `fad07e92059b7fba2e9c5d02a3424b80225c94e403624d6163d73bb6753c3289`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2612.05048v1) — Algorithms 1–2, including all 89 numbered steps. Figures 1–15 retain text in PDF extraction order, not the original positioning or colors.; HTML SHA-256 `65ed7a26be533588d395b1e88f55d1efc191235dd3fba2bd408b15652ab95ed5`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Accepted Prefixes Are Not All You Need: A Negative Result on PEFT-Based Block-Diffusion Drafting](./accepted-prefixes-are-not-all-you-need-a-negative-result-on-peft-based-block.md) — Compare proposal quality with total verification work.
- [Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs](./grammar-as-a-drafter-more-tokens-per-speculative-decoding-step-on-grammar.md) — Compare proposal quality with total verification work.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models](./ready-recurrent-states-as-dynamic-context-for-speculative-drafting-in-hybrid-linear.md) — cited in references (arXiv:2610.20503)

---

# Native Draft Architectures for Speculative Decoding in the Coding Era

Haoyang Su<sup>1,2</sup> Weiran Huang<sup>2,3</sup>

1Fudan University 2Shanghai Innovation Institute 3Shanghai Jiao Tong University



````text
(a) Across 17 Target Models (Averaged over 18 Benchmarks) (b) Across 18 Benchmarks (Averaged over 17 Target Models)
11 Spancast Zero-Shot Transfer (4.35×, τ=9.17)Yi-1.5-9B Gemma-3-27B(4.84×, τ=10.31) τ = 2.0  Sτ  = 1.5wall  S wall 13 Spancast achieves highest τ and speedup τ  = 2.0  S wall CanItEdit(7.0×, τ=12.7) τ  = 1.5  S wall Panel (a): 1 point = 1 model Target-Agnostic Spancast (98.6M)
9 (2.92×, τ=7.81)(3.12×, τ=8.17)Phi-4-mini SmolLM3-3B (3.86×, τ=8.30)Falcon3-7B GLM-4-32B(4.53×, τ=7.83) StarCoder2-15B (5.02×, τ=9.02) 119 ID-Edits ClassEval MBPP+ HumanEval+ (6.8×, τ=11.8) MultiPL-E Java TLI (500M)Autoregressive Training-Free SuffixTreeSAM DecodingPrompt LookupLookahead
7 (3.47×, τ=6.98) Qwen3-8B Qwen2.5-32B(4.27×, τ=6.88) MultiPL-E C++ REST Target-Coupled (Qwen3-8B)
SPS (600M) TLI (500M) EAGLE-2 (252M) (3.35×, τ=6.20)InternLM3-8B DFlash (1.05B) 7 ID-Synth LiveCodeBench DFlash (1.05B), EAGLE-2 (252M),EAGLE-3 (400M), Medusa (3.20B),SPS (600M)
5 ID-Agent MultiPL-E Bash Panel (b): 1 point = 1 benchmark
Training-Free Upper Envelope 5 TLI Inf i Bench Spancast by Category Coding Core (5 benchmarks)MultiPL-E (6 benchmarks)
In-Domain (4 benchmarks)
3 Drafter Parameters (Bubble Area) 3 MT-Bench Training-Free Upper Envelope General QA (3 benchmarks)Spancast upper envelope Universal Baselines
TLI & upper envelope
Medusa (3.20B) EAGLE-3 (400M) Training-Free (5 methods)(SuffixTree, SAM Decoding,
1 Autoregressive 98.6M 500M 1.05B 3.20B 1 Autoregressive Prompt Lookup, Lookahead, REST)Training-Free upper envelope
0.6× 1× 1.5× 2× 3× 4× 5× 6× 0.8× 1× 1.5× 2× 3× 4× 6× 8×
Wall-Clock Speedup over Autoregressive (log scale) Wall-Clock Speedup over Autoregressive (log scale)
Mean Accepted Length τ
````

_Figure 1._ Mean accepted length _τ_ versus wall-clock speedup _S_ wall across 17 target models in 15 families and 18 benchmarks, with dotted lines at _τ_ = 2.0 _S_ wall and _τ_ = 1.5 _S_ wall. (a) 18-benchmark mean per model across eight target-agnostic methods and five target-coupled baselines on Qwen3-8B, with bubble area scaled by drafter size. (b) 17-model mean per benchmark across the eight target-agnostic methods.

## Abstract

Modern AI increasingly relies on language model agents that solve tasks by iteratively generating and editing code. Repeatedly producing long code blocks makes token-by-token decoding a major latency bottleneck. Speculative decoding accelerates generation while preserving model outputs by combining a fast draft model with parallel target verification. Unlike natural language, executable code consists largely of predictable syntax and repeated identifiers broken by occasional branching points. However, existing speculative decoding methods fail to exploit the distinct structure of code. Learned drafters rely on stateless Transformer blocks designed for single-step text prediction, while retrieval methods stop at exact substring copies. We introduce **Spancast**, a native non-Transformer draft architecture with Masked Parallel Tree Decoding. Spancast replaces Transformer layers with Grouped State Channel for stateful recurrence across tokens and Null-Key Attention to skip the prefix via a zero-value key. Masked Parallel Tree Decoding drafts spans in parallel and expands likely branches in constant steps. Spancast surpasses existing learned and retrieval baselines in average acceptance length, lowers inter-token latency across target models, and transfers zero-shot to unseen target models. Code is available at https://github.com/Hoyant-Su/Spancast.

## 1. Introduction

Executable code has become the primary medium through which agents built on large language models (LLMs) solve tasks across domains. In practice, completing real tasks requires many turns of writing programs and revising code from execution feedback (Wang et al., 2024; Yang et al., 2025b; Pan et al., 2025; Su & Wen, 2026), generating long token sequences. Autoregressive LLMs generate only one token per forward pass, making latency scale linearly with sequence length. To break linear scaling while preserving model outputs, speculative decoding (Leviathan et al., 2023; Chen et al., 2023) uses a fast draft model to propose candidate token trees that the target model verifies in parallel (Miao et al., 2024; Chen et al., 2024; Svirschevski et al., 2024; Wang et al., 2025). 

Practical speedup from speculative decoding on coding agents depends on how many drafted tokens a target model accepts per verification step. In natural language, many words remain plausible at almost every position and accepted spans stay short. In contrast, executable code in agentic workflows follows strict grammar and reuses local identifiers across existing files to form long predictable stretches broken only by occasional branching points. Predictable code spans offer speculative decoding far higher potential speedup on coding agents than open-ended text, provided the draft model can track evolving context across long horizons and cover sparse branching points accurately. 

However, existing speculative decoding methods struggle to satisfy both conditions. Learned drafters (Leviathan et al., 2023; Cai et al., 2024; Li et al., 2024c; Chen et al., 2026) almost uniformly adopt Transformer blocks (Vaswani et al., 2017; Shazeer, 2020), whose stateless feed-forward networks (FFNs) drop sequential state and whose softmax attention suffers from attention sinks on unseen tokens (Xiao et al., 2024). At decoding time, learned drafters either expand candidate sequences step by step (Chen et al., 2023; Li et al., 2025; Timor et al., 2025) or predict flat parallel spans that cannot adapt suffixes to alternative branches (Cai et al., 2024; Chen et al., 2026; An et al., 2026a). Moreover, recent parallel tree extensions (Zhao et al., 2026; Lee & Eo, 2026; Zheng et al., 2026) remain tied to target hidden features and Transformer blocks. By contrast, retrieval and training-free methods (Fu et al., 2024; He et al., 2024; Hu et al., 2025b; Oliaro et al., 2025) rely on exact context matching or n-gram lookup, lacking neural draft states and halting whenever new code appears. Overall, achieving long accepted spans on coding agents requires a native draft architecture and a constant-depth tree decoder built directly for code.

To align speculative drafting with the structure of code, we introduce **Spancast**, a native draft architecture with Masked Parallel Tree Decoding. Our contributions are as follows. First, Spancast replaces Transformer blocks with Grouped State Channel (GSC) and Null-Key Attention. GSC replaces stateless FFNs with a grouped recurrent state whose hidden vector stays at unit norm while gated outputs remain free in scale. Null-Key Attention adds a zero-value key with continuous phase shifts, letting attention heads skip the prefix on unseen tokens while preserving exact copying. Second, Masked Parallel Tree Decoding builds verification trees in constant depth. A causal pass scores an initial parallel span to rank likely branches by path probability, and masked parallel passes predict the continuation for each selected branch without sequential rollout. Third, across 18 benchmarks and 17 target models in 15 families, Spancast achieves state-of-the-art acceptance lengths over learned and retrieval baselines and the lowest average inter-token latency (ITL) in zero-shot plain-text transfer, as summarized in Figure 1.

## 2. Related Work

### 2.1. Speculative Decoding

Lossless speculative decoding accelerates autoregressive generation by verifying multiple proposed tokens in one target forward pass while keeping the target distribution exact (Leviathan et al., 2023; Chen et al., 2023). Sequential neural drafters generate candidate tokens step by step using smaller text-based language models, progressing from linear chains to tree attention verification in SpecInfer (Miao et al., 2024), adaptive draft trees (Chen et al., 2024; Svirschevski et al., 2024; Wang et al., 2025), and pipelined draft-verify overlap (Liu et al., 2025b), while cross-vocabulary mapping removes shared tokenizer constraints (Timor et al., 2025; Hu et al., 2025a; Xiao et al., 2026). To raise acceptance rates further, feature-based sequential drafters ingest internal target hidden states, advancing from next-feature regression in EAGLE (Li et al., 2024b) to dynamic confidence trees in EAGLE-2 (Li et al., 2024c), multi-layer feature fusion in EAGLE-3 (Li et al., 2025), and related feature-coupled or early-exit self-speculative drafters (Ankner et al., 2024; Du et al., 2024a; Zhang et al., 2025b; Elhoushi et al., 2024; Liu et al., 2024; Xia et al., 2025). Text-based autoregressive drafters incur drafting latency linear in span length, whereas feature-coupled drafters bind every trained model to a single target architecture while keeping sequential rollout depth. 

To remove sequential draft loops, parallel neural drafters predict multiple future tokens in a single forward pass. Medusa (Cai et al., 2024) appends independent projection heads atop target hidden states, and DFlash (Chen et al., 2026) applies block diffusion over target features to generate a flat candidate span in one pass, alongside related target-coupled or target-finetuned parallel drafters (An et al., 2026b; Liu et al., 2025a; Hu et al., 2026; Huang et al., 2026; Cheng et al., 2026; Zhang et al., 2026). Target-agnostic parallel and diffusion drafters avoid hidden-state coupling (Christopher et al., 2025; An et al., 2026a; Li et al., 2026), while recent block-diffusion extensions introduce tree decoding or iterative refinement (Zhao et al., 2026; Lee & Eo, 2026; Zheng et al., 2026; Nguyen & Huang, 2026; Moradi et al., 2026). Across both flat and tree-based parallel designs, existing approaches either remain tied to target weights and features or build on Transformer blocks that cannot adapt suffixes across branches in constant depth. 

Training-free and retrieval methods avoid auxiliary draft weights altogether by reusing tokens from ongoing generation or indexed corpora. Lookahead Decoding (Fu et al., 2024) and related phrase or token reuse schemes (Zhao et al., 2024; Luo et al., 2025) extract parallel n-gram trajectories directly from target decoding, yet extra per-step 

target compute and short n-gram windows cap acceptance length and wall-clock speedup. Non-parametric retrieval methods instead match exact continuations from indexed suffix datastores in REST (He et al., 2024), static and dynamic suffix automata in SAM Decoding (Hu et al., 2025b), or suffix trees built for agentic workflows (Oliaro et al., 2025; Lee et al., 2026). Lacking neural context representations, retrieval drafters stall whenever generation shifts from verbatim repetition to new code.

### 2.2. Draft Architectures and Sequence Modeling

Across learned speculative decoding methods, draft backbones almost uniformly rely on the Transformer block (Vaswani et al., 2017), with isolated exceptions exploring recurrent or Mamba draft heads tied to target hidden states (Zhang et al., 2025a; Choi et al., 2025; Sun et al., 2026). Conventional layers combine gated pointwise FFNs such as SwiGLU (Shazeer, 2020) with rotary position embeddings (RoPE) (Su et al., 2024) and softmax self-attention. Pointwise FFN layers discard sequential state between adjacent positions and force prefix attention to absorb all cross-token memory. Meanwhile, softmax normalization constrains weights over visible prefix keys to sum to one. When a query encounters unseen syntax with no useful prefix match, residual probability mass concentrates on early tokens as attention sinks (Xiao et al., 2024) and degrades draft representations across abrupt transitions between copying and new generation. 

Two broader lines of sequence modeling inform both draft-architecture bottlenecks, yet neither directly solves parallel code drafting. Linear recurrent and state space models retain cross-token memory through recurrence or selective state updates, including RWKV (Peng et al., 2023), RetNet (Sun et al., 2023), Gated Linear Attention (GLA) (Yang et al., 2024), and Mamba (Gu & Dao, 2024), yet target single-step language modeling and do not separate unit-norm state stability from unconstrained output scale. Separately, pointer-generator heads (See et al., 2017) blend vocabulary prediction with copying, while zero-output attention heads (Bondarenko et al., 2023) and static attention bias slots (Sun et al., 2024) curb softmax outliers in autoregressive Transformers but lack query-dependent prefix skipping for parallel draft decoding. Spancast brings both mechanisms directly into speculative decoding by combining GSC and Null-Key Attention with constant-depth Masked Parallel Tree Decoding over plain text. 

## 3. Method

Given a frozen target LLM _M_ tgt with prefix _x_ 1:<sup>tgt</sup> _c_ over vocabulary _V_ tgt, lossless speculative verification evaluates a candidate tree _T_ of at most _N_ tree nodes in parallel and accepts the longest root-to-node path matching greedy decoding of _M_ tgt (Leviathan et al., 2023; Miao et al., 2024). Spancast operates over an independent draft vocabulary _Vd_ and communicates with _M_ tgt through plain text, decoupling draft modeling from target representations. 

### 3.1. Spancast Backbone

As illustrated in Figure 2, both the _L_ pref -layer prefix encoder and the parallel draft decoder share the same two-sublayer residual block design composed of GSC and Null-Key Attention, with causal self-attention in the prefix encoder and joint attention over shared prefix memory and observed draft positions in the parallel draft decoder,

$$
u^{(\ell)} = h^{(\ell-1)} + \mathrm{GROUPEDSTATE}^{(\ell)}\!\left(h^{(\ell-1)}, s^{(\ell)}_0\right),
\quad
h^{(\ell)} = u^{(\ell)} + W_o^{(\ell)}\mathrm{NULLKEYATTN}^{(\ell)}\!\left(u^{(\ell)}\right),
\tag{1}
$$

where **s**<sup>(</sup> 0<sup>_ℓ_)</sup> denotes the initial recurrent state, set to zero in the prefix encoder and seeded through a state bridge from the prefix boundary in the parallel draft decoder. 

#### 3.1.1. Grouped State Channel

Tracking syntax and local identifiers across long prefixes and draft windows requires propagating sequential state across positions. However, unconstrained linear recurrences can drift exponentially in norm over long sequences, while directly normalizing the output residual vector compresses selective channel amplitudes. 

GSC resolves the norm-selectivity tension by partitioning channel state width _ds_ = _G · dg_ into _G_ parallel groups of dimension _dg_ and decoupling spherical state updates from unconstrained gated outputs. Taking layer input **x** _t_ = **h**<sup>(ℓ−1)_t_</sup>, learnable-scale RMS normalization (Zhang & Sennrich, 2019) yields **x**ˆ _t_ = RMSNorm(**x** _t_), and a linear projection produces per-group token evidence **e** _t_ ∈ R<sup>_G×dg_</sup> and per-group scalar gate logits **_ρ_** _t_ ∈ R<sup>_G_</sup>. For every step _t_ and group _g_ ∈ {1, ..., G} in parallel,

$$
\alpha^{(g)}_t = \sigma\!\left(W^{(g)}_a s^{(g)}_{t-1} + \rho^{(g)}_t \mathbf{1}_{d_g} + b^{(g)}_a\right),
\tag{2}
$$

$$
v^{(g)}_t = \mathrm{RMSNorm0}\!\left(\alpha^{(g)}_t \odot s^{(g)}_{t-1} + (1-\alpha^{(g)}_t)\odot e^{(g)}_t\right),
\tag{3}
$$

$$
u^{(g)}_{1,t} = W^{(g)}_1 v^{(g)}_t, \quad u^{(g)}_{2,t} = W^{(g)}_2 v^{(g)}_t, \quad v^{(g)}_{\mathrm{rot},t} = W^{(g)}_s v^{(g)}_t,
\tag{4}
$$

$$
z^{(g)}_t = \mathrm{SiLU}(u^{(g)}_{1,t}) \odot u^{(g)}_{2,t},
\tag{5}
$$

$$
s^{(g)}_t = \mathrm{RMSNorm0}\!\left(v^{(g)}_{\mathrm{rot},t} + \kappa_s \tanh(u^{(g)}_{1,t}) \odot u^{(g)}_{2,t}\right),
\tag{6}
$$

where _W_ 1<sup>(g)</sup>, _W_ 2<sup>(g)</sup>, _Wa_<sup>(g)</sup>, _W_ _s_<sup>(g)</sup> ∈ R<sup>_dg×dg_</sup> are per-group projection matrices, **b** _a_<sup>(g)</sup> ∈ R<sup>_dg_</sup> denotes per-channel retention biases, _κs >_ 0 scales the nonlinear state increment, and

````text
LM HeadRMSNorm candidate draft tree Target VerificationSpeculative verification Free-Scale Feature OutputGrouped State-Feature Split Free-Scale Feature Output
Parallel Draft Decoder ×R shared layers Parallel tree verificationTarget LLM SiLU +1
Prefix + Observed SlotsNull-Key Attention Verified output Out −01 ±1 bound
RMSNorm Refine return sorted ( arr ) MRS Expand & Grp RMSState Mix Unit-RMS State Cross Unit-RMS State sparse signed peaks
Mix
if not rejected
Shared
PrefixMem Coupled StateState Channel Masked Parallel Tree Decoding RMSGrp
RMSNorm Masked branch prediction in parallel
Stage 2: Branch Completion Prefix + Slots RMS-normalized state per group
Draft Slots + Pos Emb return sorted ( arr previous state
Prefix-to-Draft Interface if not arr tree
All-LayerMix Shared Prefix MemorySingle K, V Bank BridgeState Stage 1: Causal Scoring 3-Way Retrieval Match
Stage 0: Initial Span + Shared Prefix Joint [Prefix | Observed | Null],
Prefix Encoder prefix layers return sorted ( arr
parallel span seeded from state Head-RMS Phase RoPE 0.86 0.02
Null-Key def ( arr return sorted
Null-Key Self-AttentionRMSNorm Shared Prefix RepresentationAll encoder layers mix into shared memory MRS Proj Head-RMS Phase RoPE Softmax ProjOut Novel TokenUnmatched query routes toPrefix Observed Null
State Channel Layer Lpref Prefix MemoryShared Prefix Memory + Observed Slots
Unit-RMS State def ( arr return sorted
RMSNorm Layer 2 State Bridge
Layer 1
Token Embedding Encoded once per decoding cycle State Channel Null-Key Attention Bridge & Null Gate Linear projection
def sort ( arr ) : Data flow State flow Feedback loop Element-wise addition Element-wise product
Prefix Tokens
append accepted tokens to prefix
````

_Figure 2._ Overview of the Spancast architecture and decoding workflow. (a) An _L_ pref -layer prefix encoder feeds a shared _R_ -layer parallel draft decoder via an all-layer memory bank and state bridge for Masked Parallel Tree Decoding and lossless verification. (b) Grouped State Channel maintains _G_ parallel unit root mean square (RMS) states while leaving gated residual outputs unconstrained. (c) Null-Key Attention adds a learned zero-value null key ∅ and continuous phase RoPE to skip the prefix on novel tokens.

RMSNorm0(**a**) = **a** / √<sup>D−1</sup>∥**a**∥<sub>2</sub><sup>2</sup> + ε denotes parameter-free RMS normalization for any **a** ∈ R<sup>D</sup>, while RMSNorm applies trainable channel scales for input pre-normalization and query-key normalization. 

Equations (5) and (6) enforce two complementary invariants. For all _t_ ≥ 1, Equation (6) restricts the recurrent state norm to ∥**s**<sup>(g)_t_</sup>∥<sub>RMS</sub> ≤ 1, approaching unity up to _ε_. State propagation remains stable over long prefixes while allowing smooth nonlinear transitions around **v**<sup>(g)</sup><sub>rot,t</sub>. In contrast, Equation (5) leaves the gated residual output **z**<sup>(g)_t_</sup> free in scale and sign to keep active channels sharp while inactive channels vanish. A cross-group bilinear residual couples representations across groups before projecting back to model width _d_,

$$
\tilde{z}_t = z_t + \mathrm{RMSNorm0}(z_t \odot (W_{\mathrm{mix}} z_t)) \odot \zeta_{\mathrm{mix}}, \quad
\Delta h_t = W_o^{\mathrm{ch}} \mathrm{vec}(\tilde{z}_t),
\tag{7}
$$

where RMSNorm0 acts row-wise over each group dimension _dg_, _W_ mix ∈ R<sup>_G×G_</sup> is a mixing matrix, and **_ζ_** mix ∈ R<sup>_G×dg_</sup> are channel scales.

#### 3.1.2. Null-Key Attention

Code drafting alternates constantly between copying prefix spans verbatim and predicting new tokens with no prior occurrence. Under softmax attention enforcing ∑<sub>j∈M(i)</sub> _p_<sub>ij</sub> = 1, queries on unseen tokens must place leftover weight on visible prefix positions, empirically position zero (Xiao et al., 2024), and mix sink values into the residual stream.

Null-Key Attention relaxes the sum-to-one constraint over prefix keys by augmenting valid key set _M_(i) for every head _h_ with a query-dependent null key ∅ carrying zero value vector **v**<sub>∅</sub> ≡ **0**. From **u**ˆ<sub>_t_</sub> = RMSNorm(**u**<sub>_t_</sub>), each head with per-head dimension _dk_ projects query **q**<sub>_t,h_</sub>, key **k**<sub>_t,h_</sub>, value **v**<sub>_t,h_</sub>, scalar phase shift _ϕ_<sub>_t,h_</sub>, and null logit _ψ_<sub>_t,h_</sub> = _ψ_˜<sub>_t,h_</sub> + _ψ_<sub>bias,_h_</sub> combining a linear query projection _ψ_˜<sub>_t,h_</sub> with a per-head bias _ψ_<sub>bias,_h_</sub>. Normalized projections (**q**ˆ<sub>_t,h_</sub>, **k**ˆ<sub>_t,h_</sub>) = (RMSNorm(**q**<sub>_t,h_</sub>), RMSNorm(**k**<sub>_t,h_</sub>)) receive RoPE (Su et al., 2024) evaluated at continuous phase _t_˜<sub>_h_</sub>(_t_) = _t_ + _κϕ_ tanh(_ϕ_<sub>_t,h_</sub>) with headwise frequencies **_ω_**<sub>_h_</sub> ∈ R<sup>_d_<sub>_k_</sub>/2</sup><sub>>0</sub> and phase scale _κϕ_ > 0, producing (**q**˜<sub>_t,h_</sub>, **k**˜<sub>_t,h_</sub>). Over _M_(i) ∪ {∅} with trainable inverse temperatures _γh_ > 0, Null-Key Attention computes

$$
Z_{i,h} = e^{\psi_{i,h}} + \sum_{j\in M(i)} e^{\frac{\gamma_h}{\sqrt{d_k}}\langle \tilde{q}_{i,h}, \tilde{k}_{j,h}\rangle},\quad
p_{\emptyset}(i,h) = \frac{e^{\psi_{i,h}}}{Z_{i,h}},\quad
p_{ij,h} = \frac{e^{\frac{\gamma_h}{\sqrt{d_k}}\langle \tilde{q}_{i,h}, \tilde{k}_{j,h}\rangle}}{Z_{i,h}},
$$

$$
o_{i,h} = \sum_{j\in M(i)} p_{ij,h} v_{j,h}.
\tag{8}
$$

From Equation (8), prefix weights satisfy ∑<sub>j∈M(i)</sub> _p_<sub>ij,h</sub> = 1 − _p_<sub>∅</sub>(_i,h_) ∈ (0, 1). On novel tokens, increasing _ψ_<sub>_i,h_</sub> concentrates probability mass on ∅ and drives **o**<sub>_i,h_</sub> → **0**, whereas on copied spans _p_<sub>∅</sub>(_i,h_) drops toward zero and attention sharpens onto matching prefix keys.

### 3.2. Masked Parallel Tree Decoding

Let _y_ 1:_K_ denote a _K_-token draft continuation following draft prefix _x_ 1:_c_, with horizon _K_ train during training and _K_ infer during decoding. Optimal tree pruning ranks every candidate path _y_ 1:_k_ by exact joint reach probability _P_(_y_ 1:_k_ | _x_ 1:_c_) = ∏<sup>_k_</sup><sub>_j_=1</sub> _P_(_y_ _j_ | _x_ 1:_c_, _y_ 1:_j_−1). Flat parallel predictors estimate only marginals _P_(_y_ _k_ | _x_ 1:_c_), whereas autoregressive tree drafters evaluate exact next-token distributions at linear depth _O_(_K_). Masked Parallel Tree Decoding executes three shared-decoder passes of depths _R_ ∈ {_R_ 0, _R_ path, _R_ 1}, cycling _N_ cells parameter-shared decoder cells with per-layer depth embeddings **e**<sup>(depth^r)</sup> and residual scales (_η_ ch<sup>(r)</sup>, _η_ att<sup>(r)</sup>), yielding constant total depth _R_ 0 + _R_ path + 2 _R_ 1 independent of _K_.

**Shared prefix memory and state bridge.** All stages of the parallel draft decoder attend to one shared prefix representation _C_ mem = (**K** mem, **V** mem, **s** bnd) formed from convex layer mixtures,

$$
h_{\mathrm{lex}} = \sum_{\ell=1}^{L_{\mathrm{pref}}} w_{\mathrm{lex},\ell} h^{(\ell)}, \quad
h_{\mathrm{ctx}} = \sum_{\ell=1}^{L_{\mathrm{pref}}} w_{\mathrm{ctx},\ell} h^{(\ell)}.
\tag{9}
$$

Normalized linear projections map (**h** lex, **h** ctx) into shared prefix keys and values (**K** mem, **V** mem), while the state bridge projects the final encoder state at position _c_ via **s** bnd,_c_ = _W_ bnd RMSNorm(vec(**s**<sup>(L_pref)_c_</sup>)) and applies group-wise RMSNorm0 to form **s** 0 seeding all decoder layers.

**Initial span and causal path scoring.** Starting from masked horizon queries, Stage 0 applies _R_ 0 layers of the parallel draft decoder to produce initial span states _H_ blk ∈ R<sup>_K×d_</sup> and greedy primary path **y**<sup>(0)</sup>. Stage 1 fuses projected primary-path embeddings _E_ in = RMSNorm(Emb(**y**<sup>(0)</sup>))_W_ in<sup>⊤</sup> ∈ R<sup>_K×d_</sup> with _H_ blk through gated residual mapping

$$
\Phi(E_{\mathrm{in}}, H_{\mathrm{blk}}) = E_{\mathrm{in}} + \sigma\!\left(\mathrm{RMSNorm}(E_{\mathrm{in}})(W^{\Phi}_1)^{\top} + \mathrm{RMSNorm}(H_{\mathrm{blk}})(W^{\Phi}_2)^{\top} + \mathbf{1}_K b^{\top}_{\Phi}\right) \odot H_{\mathrm{blk}}(W^{\Phi}_3)^{\top},
\tag{10}
$$

with projections _W_ 1<sup>Φ</sup>, _W_ 2<sup>Φ</sup>, _W_ 3<sup>Φ</sup> ∈ R<sup>_d×d_</sup> and bias **b** Φ ∈ R<sup>_d_</sup>, and runs _R_ path causally masked layers to compute causal token probabilities _q_ _k_(_y_) = _P_ θ(_y_ | _x_ 1:_c_, _y_ 1:<sup>(0)</sup>_k_−1) and cumulative reach probabilities _π_ _k_ = ∏<sup>_k_</sup>_j_=1 _q_ _j_(_y_ _j_<sup>(0)</sup>) with _π_ 0 = 1.

**Two-level masked branch completion.** Stage 2 selects top-_B_ branch alternatives (_a_<sup>(1)</sup>_b_, _y_˜<sup>(1)</sup>_b_) maximizing _π_ _a_−1 · _q_ _a_( _y_˜) over _y_˜ ≠ _y_ _a_<sup>(0)</sup>, masks suffix positions _k_ > _a_<sup>(1)</sup>_b_, and runs _R_ 1 decoder layers via Equation (10) to predict _P_ θ(_y_ _k_ | _x_ 1:_c_, _y_ 1:<sup>(0)</sup>_a_<sup>(1)</sup>_b_−1, _y_˜<sup>(1)</sup>_b_) across all suffix positions in parallel. Applying one additional top-_B_ expansion forms verification tree _T_ mapped to target text, with complete decoding procedures detailed in Algorithm 2.

### 3.3. Composite Masked Training Objective

To copy local identifiers accurately while generating new tokens, output distributions MixDist(_H_, _C_ mem) at every predicting state use a gated pointer-generator head (See et al., 2017) mixing a tied vocabulary softmax with direct copying attention over prefix positions _t_ ≤ _c_, with corresponding negative log-likelihood (NLL) MixNLL. Given a draft-tokenized sequence _x_ 1:_T_+1, Spancast optimizes all four prediction objectives jointly over sampled prefix positions _c_ ∈ P_,

$$
L(\theta) = \lambda_{\mathrm{pref}} L_{\mathrm{pref}} + \lambda_{\mathrm{blk}} L_{\mathrm{blk}} + \lambda_{\mathrm{path}} L_{\mathrm{path}} + \lambda_{\mathrm{branch}} L_{\mathrm{branch}}.
\tag{11}
$$

Here _L_ pref is prefix next-token negative log-likelihood, _L_ blk applies decaying horizon weights _µ_ _k_ across span offsets, _L_ path supervises causal path scoring from _H_ blk, and _L_ branch computes masked branch continuation loss with position weights _µ_<sup>branch</sup>_k_ over _k_ > _a_ for _a_ ∼ U{1, ..., _K_ − 1}, jointly optimizing all stages end-to-end as summarized in Algorithm 1.

## 4. Results

### 4.1. Dataset Usage and Construction

Spancast trains over an independent byte-pair encoding vocabulary (Sennrich et al., 2016) on a public code and question answering (QA) corpus partitioned into 90% training, 9.9% validation, and 0.1% test splits. The corpus combines source code and code edits from The Stack (Kocetkov et al., 2023) and CommitPackFT (Muennighoff et al., 2024) with code synthesis, execution feedback, coding agents, and general QA from OpenCoder (Huang et al., 2025), OpenCodeInterpreter (Zheng et al., 2024), SWE-smith (Yang et al., 2025b), SWE-Gym (Pan et al., 2025), CodeAct (Wang et al., 2024), and UltraChat (Ding et al., 2023). 

Evaluation spans 18 benchmarks, starting with four in-domain sets, Edits, Synth, Agent, and QA, drawn from the 0.1% test partition. External coding benchmarks include CanItEdit (Cassano et al., 2024), ClassEval (Du et al., 2024b), HumanEval+ (Liu et al., 2023), MBPP+ (Liu et al., 2023), LiveCodeBench (Jain et al., 2025), and six languages from MultiPL-E (Cassano et al., 2023), while InfiBench (Li et al., 2024a), StackEval (Shah et al., 2024), and MT-Bench (Zheng et al., 2023) evaluate QA. Further data preparation details appear in Appendix B.

_Table 1._ Main benchmark comparison on Qwen3-8B, reporting mean accepted tokens per step (_τ_, higher is better) and ITL (ms/tok, lower is better) in parentheses. Params lists drafter size and Target-Agnostic indicates zero-shot cross-model portability. Bold marks best _τ_, underline marks second best, and MultiPL-E aggregates six languages (Table 13).

| Method | Params | Target-Agnostic | Edits | Synth | Agent | QA | CanItEdit | ClassEval | HumanEval+ | MBPP+ | LiveCode | MultiPL-E | InfiBench | StackEval | MT-Bench |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | **In-Domain** | | | | **Coding** | | | | | | **General QA** | | |
| Autoregressive | – | – | 1.00 (6.56) | 1.00 (6.65) | 1.00 (7.13) | 1.00 (6.66) | 1.00 (6.83) | 1.00 (6.86) | 1.00 (6.51) | 1.00 (6.45) | 1.00 (6.87) | 1.00 (6.48) | 1.00 (6.57) | 1.00 (6.56) | 1.00 (6.38) |
| _Pretrained Checkpoints_ | | | | | | | | | | | | | | | |
| SPS | 600M | _×_ | 3.98 (4.37) | 4.19 (4.17) | 3.91 (4.79) | 3.34 (5.45) | 5.40 (3.04) | 4.84 (3.47) | 4.90 (3.62) | 4.64 (3.63) | 4.49 (3.81) | 4.99 (3.41) | 3.56 (5.00) | 3.29 (5.04) | 3.51 (5.24) |
| TLI | 500M | ✓ | 3.80 (4.07) | 3.92 (4.03) | 3.56 (4.36) | 3.07 (5.00) | 5.41 (2.75) | 4.66 (3.29) | 4.79 (3.29) | 4.52 (3.39) | 4.09 (3.76) | 4.94 (3.12) | 3.36 (4.90) | 3.02 (5.27) | 3.09 (5.23) |
| DFlash | 1.05B | _×_ | 4.94 (1.79) | 5.27 (1.66) | **4.77** (1.94) | 3.58 (2.60) | 9.72 (0.83) | 7.67 (1.14) | 9.12 (1.00) | 6.68 (1.26) | **6.92** (1.21) | 7.82 (1.14) | 4.22 (2.21) | 3.74 (2.33) | **4.17** (2.56) |
| EAGLE-3 | 400M | _×_ | 2.30 (3.83) | 2.34 (3.73) | 2.34 (4.05) | 2.01 (4.68) | 2.89 (3.09) | 2.73 (3.25) | 2.74 (3.07) | 2.42 (3.45) | 2.34 (3.37) | 2.52 (3.43) | 2.16 (4.19) | 2.07 (4.36) | 2.11 (4.11) |
| _Training-Free_ | | | | | | | | | | | | | | | |
| SuffixTree | 0 | ✓ | 3.17 (3.28) | 2.18 (4.35) | 2.32 (4.48) | 1.77 (5.22) | 6.93 (1.34) | 3.43 (2.76) | 3.80 (2.72) | 2.53 (3.58) | 2.27 (3.77) | 3.17 (2.98) | 2.25 (4.71) | 1.92 (4.71) | 1.60 (5.73) |
| SAM Decoding | 0 | ✓ | 2.92 (3.49) | 2.12 (4.38) | 2.21 (4.77) | 1.67 (5.55) | 5.84 (1.55) | 3.19 (2.91) | 3.56 (2.76) | 2.48 (3.61) | 2.31 (3.58) | 3.00 (3.17) | 2.03 (5.02) | 1.78 (5.16) | 1.51 (6.02) |
| Prompt Lookup | 0 | ✓ | 2.26 (3.94) | 1.43 (5.51) | 1.59 (5.74) | 1.31 (6.19) | 4.36 (1.84) | 2.34 (3.52) | 2.03 (4.07) | 1.39 (5.49) | 1.53 (4.38) | 2.07 (4.02) | 1.63 (5.63) | 1.44 (5.54) | 1.19 (6.42) |
| Lookahead | 0 | ✓ | 2.45 (4.10) | 2.10 (4.74) | 2.19 (4.99) | 1.92 (5.25) | 3.32 (2.99) | 2.72 (3.79) | 2.38 (4.17) | 1.98 (4.94) | 1.87 (4.88) | 2.48 (4.10) | 2.06 (5.00) | 2.08 (4.95) | 1.78 (5.44) |
| REST | 0 | ✓ | 1.46 (6.46) | 1.78 (5.55) | 1.75 (6.15) | 1.36 (7.02) | 1.64 (6.10) | 1.55 (6.19) | 2.00 (4.78) | 2.12 (4.33) | 2.02 (5.45) | 1.56 (5.95) | 1.39 (6.56) | 1.32 (7.16) | 1.33 (6.91) |
| _Trained Drafters_ | | | | | | | | | | | | | | | |
| Medusa | 3.20B | _×_ | 2.35 (5.33) | 3.01 (4.34) | 2.74 (4.96) | 2.12 (6.09) | 2.95 (4.44) | 2.89 (4.35) | 3.33 (3.78) | 3.52 (3.53) | 3.14 (4.22) | 2.76 (4.48) | 2.24 (5.64) | 2.10 (5.96) | 2.08 (6.34) |
| EAGLE-2 | 252M | _×_ | 4.57 (3.51) | 5.01 (3.31) | 4.43 (3.94) | **3.77** (4.34) | 5.29 (3.13) | 5.26 (3.10) | 5.40 (3.01) | 5.39 (2.96) | 4.94 (3.35) | 5.15 (3.12) | 4.23 (3.95) | **4.03** (4.05) | 3.63 (4.60) |
| **Spancast** | 98.6M | ✓ | **6.06** (1.85) | **6.02** (1.93) | 4.04 (3.65) | 3.23 (3.58) | **12.31** (1.01) | **8.46** (1.20) | **10.17** (1.13) | **7.78** (1.37) | 6.29 (1.61) | **8.42** (1.28) | **4.30** (2.90) | 3.54 (2.89) | 3.01 (3.42) |

_Table 2._ Zero-shot generalization across 17 target models, reporting mean _τ_ and ITL (ms/tok) in parentheses. Bold marks best _τ_ and underline marks second best, with per-benchmark results in Tables 13 to 29.

| Target Model | Autoregressive | TLI | SuffixTree | SAM Decoding | Prompt Lookup | Lookahead | REST | Spancast |
|---|---|---|---|---|---|---|---|---|
| | | **Pretrained** | **Training-Free** | | | | | **Trained** |
| _3B–9B Target Models_ | | | | | | | | |
| SmolLM3-3B | 1.00 (3.36) | 4.50 (2.84) | 3.40 (1.92) | 3.11 (2.06) | 2.15 (2.47) | 2.38 (3.03) | 1.66 (3.69) | **8.17** (1.08) |
| Phi-4-mini | 1.00 (3.80) | 4.19 (3.38) | 3.24 (2.48) | 2.93 (2.62) | 2.04 (2.93) | 2.35 (3.40) | 1.67 (4.32) | **7.81** (1.30) |
| Falcon3-7B | 1.00 (5.79) | 2.87 (5.21) | 3.15 (3.08) | 2.97 (3.16) | 1.91 (4.32) | 2.28 (4.37) | 2.05 (4.47) | **8.30** (1.50) |
| OLMo-2-7B | 1.00 (6.03) | 4.03 (3.92) | 2.72 (3.51) | 2.52 (3.69) | 1.77 (4.66) | 2.23 (4.41) | 1.62 (5.38) | **6.79** (1.80) |
| EXAONE-3.5-7.8B | 1.00 (6.26) | 2.66 (5.70) | 2.69 (3.43) | 2.55 (3.56) | 1.71 (4.65) | 2.28 (4.39) | 1.87 (4.89) | **6.59** (1.79) |
| Qwen3-8B | 1.00 (6.61) | 4.28 (3.78) | 2.96 (3.59) | 2.76 (3.77) | 1.94 (4.58) | 2.32 (4.44) | 1.62 (6.02) | **6.98** (1.90) |
| Llama-3.1-8B | 1.00 (6.16) | 4.34 (3.52) | 2.98 (3.22) | 2.75 (3.36) | 1.91 (4.31) | 2.30 (4.42) | 1.68 (5.40) | **7.49** (1.64) |
| OpenCoder-8B | 1.00 (6.02) | 2.77 (5.42) | 3.53 (2.87) | 3.25 (3.01) | 2.30 (3.78) | 2.49 (3.97) | 1.68 (5.43) | **8.15** (1.52) |
| Granite-3.3-8B | 1.00 (6.94) | 3.03 (5.40) | 3.04 (3.77) | 2.83 (3.94) | 1.92 (5.09) | 2.32 (5.00) | 1.79 (5.79) | **8.12** (1.88) |
| InternLM3-8B | 1.00 (7.28) | 2.26 (7.30) | 3.11 (3.65) | 2.91 (3.79) | 1.91 (5.15) | 2.35 (4.87) | 1.90 (5.61) | **6.20** (2.17) |
| Yi-1.5-9B | 1.00 (7.62) | 2.65 (6.32) | 3.72 (3.45) | 3.41 (3.62) | 2.25 (4.90) | 2.46 (4.90) | 1.96 (5.76) | **9.17** (1.75) |
| _14B–32B Target Models_ | | | | | | | | |
| Qwen3-14B | 1.00 (11.03) | 4.34 (4.96) | 3.07 (5.56) | 2.83 (5.90) | 2.00 (7.35) | 2.32 (6.88) | 1.61 (9.23) | **7.17** (2.93) |
| StarCoder2-15B | 1.00 (12.11) | 3.04 (7.12) | 3.34 (5.30) | 3.07 (5.59) | 2.04 (7.47) | 2.26 (7.46) | 1.94 (8.82) | **9.02** (2.41) |
| Gemma-3-27B | 1.00 (21.06) | 2.63 (13.07) | 3.91 (8.97) | 3.60 (9.33) | 2.38 (11.73) | 2.58 (11.26) | 1.79 (15.38) | **10.31** (4.35) |
| Muse-Glimmer | 1.00 (21.16) | 3.80 (9.40) | 3.52 (10.19) | 3.18 (10.83) | 2.31 (13.04) | 2.31 (12.81) | 1.53 (17.66) | **7.61** (5.80) |
| Qwen2.5-32B | 1.00 (24.26) | 4.47 (7.65) | 2.82 (11.61) | 2.61 (12.21) | 1.81 (16.23) | 2.18 (14.37) | 1.68 (17.51) | **6.88** (5.68) |
| GLM-4-32B | 1.00 (24.14) | 4.30 (8.35) | 3.27 (10.55) | 3.01 (11.13) | 2.11 (14.47) | 2.35 (13.10) | 1.60 (18.33) | **7.83** (5.33) |

### 4.2. Experimental Configuration

All experiments run on one NVIDIA H100 GPU in bfloat16 using vLLM (Kwon et al., 2023) under greedy decoding at batch size 1 and maximum length 8,192, reporting mean acceptance length _τ_ and ITL in milliseconds per token. Zero-shot evaluation spans 17 target LLMs across 15 families (Yang et al., 2025a; Grattafiori et al., 2024; Qwen et al., 2024; Team GLM et al., 2024; Gemma Team et al., 2025; Abtahizadeh et al., 2026; Lozhkov et al., 2024; Team OLMo et al., 2025; 01.AI et al., 2024; An et al., 2024; Huang et al., 2025; Microsoft et al., 2025; Bakouch et al., 2025; Falcon-LLM Team, 2024; IBM Granite Team, 2025; Shanghai AI Laboratory, 2025), with Qwen3-8B serving as the primary benchmark target for trained baselines and parameter-matched ablations.

Besides autoregressive decoding, speculative baselines span three families. Pretrained drafters include Speculative Sampling (SPS) (Leviathan et al., 2023; Chen et al., 2023) with Qwen3-0.6B (Yang et al., 2025a), Token-Level Intersection (TLI) (Timor et al., 2025) with Qwen2.5-0.5B (Qwen et al., 2024), DFlash (Chen et al., 2026), and EAGLE-3 (Li et al., 2025). Training-free retrieval methods comprise SuffixTree (Oliaro et al., 2025), SAM Decoding (Hu et al., 2025b), Prompt Lookup (Saxena, 2023), Lookahead Decoding (Fu et al., 2024), and REST (He et al., 2024). Target-coupled drafters Medusa (Cai et al., 2024) and EAGLE-2 (Li et al., 2024c) train alongside Spancast for one epoch with AdamW (Loshchilov & Hutter, 2019) under the hyperparameters in Table 6.

### 4.3. Main Results

Spancast achieves the longest accepted spans on eight of the thirteen Qwen3-8B benchmark groups in Table 1 despite using only 98.6M parameters, peaking at 12.31 tokens per step on CanItEdit and 10.17 on HumanEval+ while cutting ITL by nearly 6 to 7 times over autoregressive decoding. Training-free retrieval drops sharply whenever exact prompt overlap is sparse, whereas target-coupled 1.05B DFlash uses more than ten times as many parameters yet trails Spancast on nearly every code editing and synthesis suite. Conversely, on low-reuse, high-entropy open tasks such as Agent, QA, LiveCodeBench, StackEval, and MT-Bench, target-coupled DFlash and EAGLE-2 retain an acceptance advantage by reading hidden states directly from the target model, whereas Spancast relies solely on plain-text context. Lossless verification and token-level decoding traces are documented in Appendices F and G.

_Table 3._ Zero-shot ablation study averaged over all 17 target models under matched drafter parameters, reporting mean _τ_ and ITL (ms/tok) in parentheses. Removing Spancast blocks replaces all blocks with Transformer layers. Bold marks best _τ_ and underline marks second best, with per-model and per-domain breakdowns in Tables 30 to 33.

| Variant | In-Domain (4) | Coding Core (5) | MultiPL-E (6) | General QA (3) | 3B–9B (11) | 14B–32B (6) | 17-Model Mean |
|---|---|---|---|---|---|---|---|
| | **By Domain (17-Model Mean)** | | | | **By Target Scale (18 Benchmarks)** | | **Overall** |
| **Spancast (_B_ = 16)** | **6.19** (3.53) | **10.14** (1.82) | **8.72** (1.87) | **4.20** (4.34) | **7.62** (1.67) | **8.14** (4.42) | **7.80** (2.64) |
| _Architecture Ablations_ | | | | | | | |
| w/o Grouped State Channel | 5.82 (3.80) | 9.44 (2.07) | 8.15 (1.93) | 4.03 (4.38) | 7.11 (1.79) | 7.67 (4.64) | 7.31 (2.79) |
| w/o State Recurrence | 5.66 (3.87) | 9.15 (2.10) | 7.82 (2.03) | 3.93 (4.51) | 6.87 (1.85) | 7.41 (4.76) | 7.06 (2.87) |
| w/o Cross-Group Mix | 6.16 (3.47) | 10.13 (1.80) | 8.67 (1.84) | 4.18 (4.29) | 7.58 (1.66) | 8.12 (4.33) | 7.77 (2.60) |
| w/o Null-Key Attention | 6.11 (3.30) | 9.97 (1.82) | 8.50 (1.91) | 4.14 (4.34) | 7.48 (1.66) | 7.96 (4.33) | 7.65 (2.60) |
| w/o Spancast Blocks | 5.97 (3.58) | 9.70 (1.90) | 8.33 (1.92) | 4.11 (4.34) | 7.30 (1.69) | 7.82 (4.52) | 7.48 (2.68) |
| _Masked Parallel Tree Decoding Ablations_ | | | | | | | |
| Stage-0 Only (Flat Span) | 3.60 (5.57) | 5.87 (3.12) | 4.84 (3.24) | 2.40 (6.93) | 4.29 (2.74) | 4.72 (7.28) | 4.45 (4.34) |
| w/o Stage-1 Causal Scoring | 5.56 (3.69) | 8.96 (1.99) | 7.67 (2.06) | 3.83 (4.53) | 6.73 (1.79) | 7.25 (4.69) | 6.92 (2.81) |
| Level-1 Branching Only | 5.68 (3.67) | 9.33 (1.93) | 7.90 (2.00) | 3.85 (4.52) | 6.95 (1.75) | 7.46 (4.64) | 7.13 (2.77) |
| Branch Width (_B_ = 4) | 5.43 (3.98) | 9.15 (2.04) | 7.70 (2.09) | 3.58 (4.97) | 6.73 (1.88) | 7.24 (4.99) | 6.91 (2.97) |
| Branch Width (_B_ = 8) | 5.87 (3.67) | 9.79 (1.88) | 8.34 (1.93) | 3.92 (4.56) | 7.27 (1.73) | 7.79 (4.59) | 7.46 (2.74) |

_Table 4._ Controlled 100M-parameter backbone comparison with a shared decoding head after 72,000 steps, reporting validation prefix NLL (_↓_) and expected accepted chain and tree lengths (_↑_). Bold marks best and underline marks second best.

| Backbone Architecture | Params | NLL_↓_ | Chain_↑_ | Tree_↑_ |
|---|---|---|---|---|
| Transformer (Vaswani et al., 2017) | 99.8M | 1.29 | 6.42 | 8.30 |
| RetNet (Sun et al., 2023) | 99.1M | 1.40 | 5.40 | 7.60 |
| GLA (Yang et al., 2024) | 98.8M | 1.36 | 5.24 | 7.82 |
| Mamba-2 (Dao & Gu, 2024) | 99.1M | **1.28** | 6.69 | 8.36 |
| RWKV-7 (Peng et al., 2025) | 99.3M | **1.28** | 6.46 | 8.56 |
| **Spancast** | 98.6M | 1.30 | **7.04** | **8.70** |




Operating on plain text, one Spancast drafter traces the upper latency-acceptance frontier in Figure 1 and beats every training-free baseline and TLI across all 17 target models in Table 2, with mean acceptance spanning 6.20 to 10.31 tokens per step. Long accepted spans pair with low drafting overhead to cut decoding latency substantially across both 3B–9B and 14B–32B targets, with full per-benchmark heatmaps and sample distributions in Figures 9 and 10. 

### 4.4. Ablations

Full Spancast leads every domain and target scale tier in Table 3, averaging 7.80 tokens per step across all 17 models. Removing GSC or disabling state recurrence causes the largest architectural losses, while removing Null-Key Attention or reverting to Transformer layers degrades acceptance consistently across small and large targets. On the decoding side, Masked Parallel Tree Decoding raises average acceptance from 4.45 on flat Stage-0 spans to 7.80 while cutting mean ITL by nearly 40%, with steady gains from causal path scoring, two-level branching, and wider branch budgets. 

Strong next-token perplexity alone does not maximize parallel span drafting. Under a matched 100M budget in Table 4, Mamba-2 and RWKV-7 achieve slightly lower single-step prefix NLL, yet Spancast delivers the longest accepted chains and verification trees, a ranking that carries over to downstream tree decoding in Table 12 and multi-scale scaling in Figure 8. Pure recurrent and state space backbones compress prefix history into fixed-size states that blur exact token alignment on long edits, whereas stateless Transformers lack continuous local state tracking. 

### 4.5. Mechanistic Analysis

Null-Key Attention and GSC address distinct bottlenecks inside the draft backbone, as quantified in Figure 3 and detailed in Appendices D.1 and D.2. Without a null key, softmax normalization concentrates over 40% of draft-decoder attention mass onto position zero during novel generation, whereas Null-Key Attention eliminates this sink almost completely. Specialized prefix copy heads drop null-key weight on repeated spans and amplify output norms to retrieve matching tokens, while GSC slows survival decay across multi-token horizons from step four onward and raises expected chain length on both copied and general spans. 

Workloads separate cleanly by context reuse in Figure 4, with roofline profiling and optimal drafter sizing in Appendices D.4 and D.5. Coding tasks cluster at high reuse while General QA sits near novel generation. Spancast matches neural baselines on novel text, overtakes target-coupled DFlash once moderate reuse appears, and approaches 16.5 median accepted tokens on edit-heavy spans. Expanding the draft horizon eightfold from 4 to 32 tokens keeps full-tree latency nearly flat near 2 ms while sequential drafters scale linearly, allowing constant drafting overhead to amortize across target scales and bringing 32B step-time ratios close to non-parametric SuffixTree.

````text
(a) Null-Key Sink Elimination (b) Dynamic Null-Key Retrieval Switching (c) Long-Horizon Prefix Survival
100 Attentionsink Without null key Transformer Spancast 1.0 Size  ∝‖ Copy retrievalContext switchStatic head o ‖ copy /‖ o ‖ novel 0.8 Copy spans 1.2 w/o Recurrence w/o GSC SpancastAll spans:  S ( k )/ S Transf. ( k ) +21.4%
0.8
10 1.1
0.6
0.6 1.0
1 Transformer = 1.0
7.4k× Copy-activated 1 8 16 24 32
(30% match, Spancast (  [ L ] = 15.94 )
0.1 0.4 2.9× norm) 0.4
10 −2 0.2
Context switch 0.2 Transformer (14.60)
Always-on copy (5.9× norm) All spans Spancast (  [ L ] = 8.19 )
10 −3 0.0 (80% match) Copy-activated
(62% match, 3.3× norm) Transformer (7.58)
1 2 3 4 5 6 Dec. 0.0 0.2 0.4 0.6 0.8 1.0 1 4 8 12 16 24 32
Layer Depth Null-Key Weight on Novel Tokens ( ℓ match = 0) Draft Horizon Offset  k  (tokens)
````

_Figure 3._ Internal architectural mechanisms of Spancast on Qwen3-8B. (a) Novel-token position-0 attention mass per head with layer medians (bars), showing Null-Key Attention eliminates the decoder attention sink. (b) Prefix-head null-key weights on novel tokens (_ℓ_ match=0) versus long copies (_ℓ_ match ≥ 6) by prefix match length _ℓ_ match. (c) Prefix survival over a 32-token horizon, with slower decay and longer expected chains than a matched Transformer.

````text
(a) Accepted Length vs. Context Reuse (b) Constant-Time Horizon Scaling & Step-Time Amortization
General QA Coding 100 SPS (52 ms) TLI (38 ms)
EAGLE-2 (31.3 ms)
10 14 ×
22 Window medians ( f copy ∈[0.95, 1.0]) Spancast (tree, 2.25 ms)
Spancast (16.5) 1 O (1)  parallel
Spancast IQR (25th–75th) Spancast (span, 0.78 ms)
18 DFlash (11.9)
SuffixTree (11.0) 4 8 12 16 24 32
TLI (5.8)
14 EAGLE-2 (5.4) Draft Horizon  K  (tokens)
Spancast (all samples)
Overtakes DFlash
10 ( f copy ≈0.29) 4× Hyperbola fit  δ 0 +  δ 1/ t AR
TLI (1.37× at 32B)
3× Spancast (1.24× at 32B)
SuffixTree (1.15× at 32B)
6
2×
2 1× SmolLM3-3B (2.01×) Qwen3-8B Qwen3-14B Gemma-3-27B
0.0 0.2 0.4 0.6 0.8 1.0 4 8 12 16 20 24
Context Reuse Fraction  f copy Target Autoregressive Step Time  t AR (ms)
O ( K )  sequential
No shift (y  =  x)
Prefix Survival  k () S
Position-0 Attention Mass (%)
ℓ  ≥6Null-Key Weight on Long Copies ()match
Density Draft Latency (ms)
Accepted Length  τ
Step Time /  t AR
````

_Figure 4._ Context reuse, parallel horizon scaling, and target-scale amortization. (a) Accepted length _τ_ versus context reuse fraction _f_ copy across Qwen3-8B samples alongside Coding and General QA densities (bucket averages in Table 9). (b) Top, isolated full-step drafting latency over horizon _K_, contrasting constant-depth Spancast with linear sequential drafters. Bottom, normalized decoding step time across 17 target models from 3B to 32B parameters.

## 5. Conclusion 

Spancast introduces a native neural draft architecture for speculative decoding in agentic coding. Pairing Grouped State Channels with Null-Key Attention supports unit-norm state tracking and selective prefix copying across coding trajectories, while Masked Parallel Tree Decoding builds verification trees in constant parallel depth. Across 18 benchmarks and 17 target models in 15 families, a single plain-text drafter delivers long accepted spans, low decoding latency, and zero-shot acceleration across diverse unseen LLMs without per-target retraining. 

**Limitations.** Prompts beyond the 2,048-token training window trigger rotary extrapolation and degrade acceptance, plain-text portability trails larger target-coupled drafters on low-reuse open QA, and our evaluation focuses on single-stream greedy decoding (batch size 1, temperature 0). Extending native parallel drafters to longer contexts, stochastic sampling (Leviathan et al., 2023; Chen et al., 2023), batched serving (Chen et al., 2024; Svirschevski et al., 2024), and larger targets remains future work.

## AI Use Statement

Large language models were used to assist with literature organization, LaTeX formatting, and editing for clarity during manuscript preparation. All experimental designs, implementations, mathematical formulations, and reported results were independently verified by the authors. 

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here. 

## References

- 01.AI, Young, A., Chen, B., Li, C., Huang, C., Zhang, G., Zhang, G., Wang, G., Li, H., Zhu, J., Chen, J., Chang, J., Yu, K., Liu, P., Liu, Q., Yue, S., Yang, S., Yang, S., Xie, W., Huang, W., Hu, X., Ren, X., Niu, X., Nie, P., Li, Y., Xu, Y., Liu, Y., Wang, Y., Cai, Y., Gu, Z., Liu, Z., and Dai, Z. Yi: Open foundation models by 01.AI. arXiv preprint arXiv:2403.04652, 2024. 

- Abtahizadeh, A. E., Aghamelu, M., Ahmed, A., et al. Muse Glimmer 30B: An on-device agentic model. arXiv preprint arXiv:2610.24628, 2026. 

- An, S., Bae, K., Choi, E., Choi, K., Choi, S. J., Hong, S., Hwang, J., Jeon, H., Jo, G. J., Jo, H., Jung, J., Jung, Y., Kim, H., Kim, J., Kim, S., Kim, S., Kim, S., Kim, Y., Kim, Y., Kim, Y., Lee, E. H., Lee, H., Lee, H., Lee, J., Lee, K., Lim, W., Park, S., Park, S., Park, Y., Yang, S., Yeen, H., and Yun, H. EXAONE 3.5: Series of large language models for real-world use cases. arXiv preprint arXiv:2412.04862, 2024. 

- An, Z., Bai, H., Liu, Z., Li, D., and Barsoum, E. PARD: Accelerating LLM inference with low-cost PARallel draft model adaptation. In _International Conference on Learning Representations_ , 2026a. 

- An, Z., Liu, T., Liu, Z., Li, D., Liu, R., and Barsoum, E. PARD-2: Target-aligned parallel draft model for dual-mode speculative decoding. arXiv preprint arXiv:2605.08632, 2026b. 

- Ankner, Z., Parthasarathy, R., Nrusimha, A., Rinard, C., Ragan-Kelley, J., and Brandon, W. Hydra: Sequentiallydependent draft heads for Medusa decoding. In _First Conference on Language Modeling_ , 2024. 

- Bakouch, E., Ben Allal, L., Lozhkov, A., Tazi, N., Tunstall, L., Patino, C. M., Beeching, E., Roucher, A., Reedi, A. J.,˜ 

Gallouedec, Q., Rasul, K., Habib, N., Fourrier, C., Ky-´ dlicek, H., Penedo, G., Larcher, H., Morlon, M., Srivastav, V., Lochner, J., Nguyen, X.-S., Raffel, C., von Werra, L., and Wolf, T. SmolLM3: Smol, multilingual, long-context reasoner. Hugging Face Blog, 2025. 

- Bondarenko, Y., Nagel, M., and Blankevoort, T. Quantizable Transformers: Removing outliers by helping attention heads do nothing. In _Advances in Neural Information Processing Systems 36_ , NeurIPS 2023, pp. 75067–75096. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2023. 

- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 5209–5235. PMLR, 2024. 

- Cassano, F., Gouwar, J., Nguyen, D., Nguyen, S., PhippsCostin, L., Pinckney, D., Yee, M.-H., Zi, Y., Anderson, C. J., Feldman, M. Q., Guha, A., Greenberg, M., and Jangda, A. MultiPL-E: A scalable and polyglot approach to benchmarking neural code generation. _IEEE Transactions on Software Engineering_ , 49(7):3675–3691, 2023. 

- Cassano, F., Li, L., Sethi, A., Shinn, N., Brennan-Jones, A., Ginesin, J., Berman, E., Chakhnashvili, G., Lozhkov, A., Anderson, C. J., and Guha, A. Can it edit? evaluating the ability of large language models to follow code editing instructions. In _First Conference on Language Modeling_ , 2024. 

- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating large language model decoding with speculative sampling. arXiv preprint arXiv:2302.01318, 2023. 

- Chen, J., Liang, Y., and Liu, Z. DFlash: Block diffusion for flash speculative decoding. In _Proceedings of the 43rd International Conference on Machine Learning_ , volume 306 of _Proceedings of Machine Learning Research_ , pp. 15343–15355. PMLR, 2026. 

- Chen, Z., May, A., Svirschevski, R., Huang, Y., Ryabinin, M., Jia, Z., and Chen, B. Sequoia: Scalable and robust speculative decoding. In _Advances in Neural Information Processing Systems 37_ , NeurIPS 2024, pp. 129531– 129563. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2024. 

- Cheng, X., Yu, X., Shao, C., Li, J., Xiong, Y., Qian, Y., Zhu, J., Ma, S., Zhang, X., Ye, J., Chen, Q., Deng, C., Yu, J., Dai, D., Zhang, Z., Wei, Y., Tan, Y., Yang, W., Xu, R., Wu, Y., Xu, Z., Wang, X., Chen, M., Tian, R., Bi, X., Hao, Z., Chen, S., Cao, H., Zhang, W., Xu, A., 


Zhang, H., Zhao, D., and Liang, W. DSpark: Confidencescheduled speculative decoding with semi-autoregressive generation. arXiv preprint arXiv:2607.05147, 2026. 

- Choi, D., Oh, S., Dingliwal, S., Tack, J., Kim, K., Song, W., Kim, S., Han, I., Shin, J., Galstyan, A., Katiyar, S., and Bodapati, S. B. Mamba drafters for speculative decoding. In _Findings of the Association for Computational Linguistics: EMNLP 2025_ , pp. 21404–21418. Association for Computational Linguistics, 2025. 

- Christopher, J. K., Bartoldson, B. R., Ben-Nun, T., Cardei, M., Kailkhura, B., and Fioretto, F. Speculative diffusion decoding: Accelerating language generation through diffusion. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_ , pp. 12042–12059. Association for Computational Linguistics, 2025. 

- Dao, T. and Gu, A. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 10041– 10071. PMLR, 2024. 

- Ding, N., Chen, Y., Xu, B., Qin, Y., Hu, S., Liu, Z., Sun, M., and Zhou, B. Enhancing chat language models by scaling high-quality instructional conversations. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ , pp. 3029–3051. Association for Computational Linguistics, 2023. 

- Du, C., Jiang, J., Xu, Y., Wu, J., Yu, S., Li, Y., Li, S., Xu, K., Nie, L., Tu, Z., and You, Y. GliDe with a CaPE: A low-hassle method to accelerate speculative decoding. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 11704–11720. PMLR, 2024a. 

- Du, X., Liu, M., Wang, K., Wang, H., Liu, J., Chen, Y., Feng, J., Sha, C., Peng, X., and Lou, Y. Evaluating large language models in class-level code generation. In _Proceedings of the IEEE/ACM 46th International Conference on Software Engineering_ , pp. 1–13. ACM, 2024b. 

- Elhoushi, M., Shrivastava, A., Liskovich, D., Hosmer, B., Wasti, B., Lai, L., Mahmoud, A., Acun, B., Agarwal, S., Roman, A., Aly, A., Chen, B., and Wu, C.-J. LayerSkip: Enabling early exit inference and self-speculative decoding. In _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pp. 12622–12642. Association for Computational Linguistics, 2024. 

- Falcon-LLM Team. The Falcon 3 family of open models. Technology Innovation Institute, December 2024. 

- Fu, Y., Bailis, P., Stoica, I., and Zhang, H. Break the sequential dependency of LLM inference using lookahead decoding. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 14060–14079. PMLR, 2024. 

- Gemma Team, Kamath, A., Ferret, J., Pathak, S., Vieillard, N., Merhej, R., Perrin, S., Matejovicova, T., Rame,´ A., Riviere, M., Rouillard, L., Mesnard, T., Cideron, G.,` bastien Grill, J., Ramos, S., Yvinec, E., Casbon, M., Pot, E., Penchev, I., Liu, G., Visin, F., Kenealy, K., Beyer, L., Zhai, X., Tsitsulin, A., Busa-Fekete, R., Feng, A., Sachdeva, N., Coleman, B., Gao, Y., Mustafa, B., Barr, I., Parisotto, E., Tian, D., Eyal, M., Cherry, C., Peter, J.-T., Sinopalnikov, D., Bhupatiraju, S., Agarwal, R., Kazemi, M., Malkin, D., Kumar, R., Vilar, D., Brusilovsky, I., Luo, J., Steiner, A., Friesen, A., Sharma, A., Sharma, A., Gilady, A. M., Goedeckemeyer, A., Saade, A., Feng, A., Kolesnikov, A., Bendebury, A., Abdagic, A., Vadi, A., Gyorgy, A., Pinto, A. S., Das, A., Bapna, A., Miech,¨ A., Yang, A., Paterson, A., Shenoy, A., Chakrabarti, A., Piot, B., Wu, B., Shahriari, B., Petrini, B., Chen, C., Lan, C. L., Choquette-Choo, C. A., Carey, C., Brick, C., Deutsch, D., Eisenbud, D., Cattle, D., Cheng, D., Paparas, D., Sreepathihalli, D. S., Reid, D., Tran, D., Zelle, D., Noland, E., Huizenga, E., Kharitonov, E., Liu, F., Amirkhanyan, G., Cameron, G., Hashemi, H., KlimczakPlucinska, H., Singh, H., Mehta, H., Lehri, H. T., Haz-´ imeh, H., Ballantyne, I., Szpektor, I., Nardini, I., PougetAbadie, J., Chan, J., Stanton, J., Wieting, J., Lai, J., Orbay, J., Fernandez, J., Newlan, J., yeong Ji, J., Singh, J., Black, K., Yu, K., Hui, K., Vodrahalli, K., Greff, K., Qiu, L., Valentine, M., Coelho, M., Ritter, M., Hoffman, M., Watson, M., Chaturvedi, M., Moynihan, M., Ma, M., Babar, N., Noy, N., Byrd, N., Roy, N., Momchev, N., Chauhan, N., Sachdeva, N., Bunyan, O., Botarda, P., Caron, P., Rubenstein, P. K., Culliton, P., Schmid, P., Sessa, P. G., Xu, P., Stanczyk, P., Tafti, P., Shivanna, R., Wu, R., Pan, R., Rokni, R., Willoughby, R., Vallu, R., Mullins, R., Jerome, S., Smoot, S., Girgin, S., Iqbal, S., Reddy, S., Sheth, S., Poder, S., Bhatnagar, S., Panyam,˜ S. R., Eiger, S., Zhang, S., Liu, T., Yacovone, T., Liechty, T., Kalra, U., Evci, U., Misra, V., Roseberry, V., Feinberg, V., Kolesnikov, V., Han, W., Kwon, W., Chen, X., Chow, Y., Zhu, Y., Wei, Z., Egyed, Z., Cotruta, V., Giang, M., Kirk, P., Rao, A., Black, K., Babar, N., Lo, J., Moreira, E., Martins, L. G., Sanseviero, O., Gonzalez, L., Gleicher, Z., Warkentin, T., Mirrokni, V., Senter, E., Collins, E., Barral, J., Ghahramani, Z., Hadsell, R., Matias, Y., Sculley, D., Petrov, S., Fiedel, N., Shazeer, N., Vinyals, O., Dean, J., Hassabis, D., Kavukcuoglu, K., Farabet, C., Buchatskaya, E., Alayrac, J.-B., Anil, R., Dmitry, Lepikhin, Borgeaud, S., Bachem, O., Joulin, A., Andreev, 


  A., Hardin, C., Dadashi, R., and Hussenot, L. Gemma 3 technical report. arXiv preprint arXiv:2503.19786, 2025.

- Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Vaughan, A., Yang, A., Fan, A., Goyal, A., Hartshorn, A., Yang, A., Mitra, A., Sravankumar, A., Korenev, A., Hinsvark, A., Rao, A., Zhang, A., Rodriguez, A., Gregerson, A., Spataru, A., Roziere, B., Biron, B., Tang, B., Chern, B., Caucheteux, C., Nayak, C., Bi, C., Marra, C., McConnell, C., Keller, C., Touret, C., Wu, C., Wong, C., Ferrer, C. C., Nikolaidis, C., Allonsius, D., Song, D., Pintz, D., Livshits, D., Wyatt, D., Esiobu, D., Choudhary, D., Mahajan, D., Garcia-Olano, D., Perino, D., Hupkes, D., Lakomkin, E., AlBadawy, E., Lobanova, E., Dinan, E., Smith, E. M., Radenovic, F., Guzman, F., Zhang, F.,´ Synnaeve, G., Lee, G., Anderson, G. L., Thattai, G., Nail, G., Mialon, G., Pang, G., Cucurell, G., Nguyen, H., Korevaar, H., Xu, H., Touvron, H., Zarov, I., Ibarra, I. A., Kloumann, I., Misra, I., Evtimov, I., Zhang, J., Copet, J., Lee, J., Geffert, J., Vranes, J., Park, J., Mahadeokar, J., Shah, J., van der Linde, J., Billock, J., Hong, J., Lee, J., Fu, J., Chi, J., Huang, J., Liu, J., Wang, J., Yu, J., Bitton, J., Spisak, J., Park, J., Rocca, J., Johnstun, J., Saxe, J., Jia, J., Alwala, K. V., Prasad, K., Upasani, K., Plawiak, K., Li, K., Heafield, K., Stone, K., El-Arini, K., Iyer, K., Malik, K., Chiu, K., Bhalla, K., Lakhotia, K., Rantala-Yeary, L., van der Maaten, L., Chen, L., Tan, L., Jenkins, L., Martin, L., Madaan, L., Malo, L., Blecher, L., Landzaat, L., de Oliveira, L., Muzzi, M., Pasupuleti, M., Singh, M., Paluri, M., Kardas, M., Tsimpoukelli, M., Oldham, M., Rita, M., Pavlova, M., Kambadur, M., Lewis, M., Si, M., Singh, M. K., Hassan, M., Goyal, N., Torabi, N., Bashlykov, N., Bogoychev, N., Chatterji, N., Zhang, N., Duchenne, O., C¸ elebi, O., Alrassy, P., Zhang, P., Li, P., Vasic, P., Weng, P., Bhargava, P., Dubal, P., Krishnan, P., Koura, P. S., Xu, P., He, Q., Dong, Q., Srinivasan, R., Ganapathy, R., Calderer, R., Cabral, R. S., Stojnic, R., Raileanu, R., Maheswari, R., Girdhar, R., Patel, R., Sauvestre, R., Polidoro, R., Sumbaly, R., Taylor, R., Silva, R., Hou, R., Wang, R., Hosseini, S., Chennabasappa, S., Singh, S., Bell, S., Kim, S. S., Edunov, S., Nie, S., Narang, S., Raparthy, S., Shen, S., Wan, S., Bhosale, S., Zhang, S., Vandenhende, S., Batra, S., Whitman, S., Sootla, S., Collot, S., Gururangan, S., Borodinsky, S., Herman, T., Fowler, T., Sheasha, T., Georgiou, T., Scialom, T., Speckbacher, T., Mihaylov, T., Xiao, T., Karn, U., Goswami, V., Gupta, V., Ramanathan, V., Kerkez, V., Gonguet, V., Do, V., Vogeti, V., Albiero, V., Petrovic, V., Chu, W., Xiong, W., Fu, W., Meers, W., Martinet, X., Wang, X., Wang, X., Tan, X. E., Xia, X., Xie, X., Jia, X., Wang, X., Goldschlag, Y., Gaur, Y., Babaei, Y., Wen, Y., Song, Y., Zhang, Y., Li, Y., Mao, Y., Coudert, Z. D., Yan, Z., Chen, Z., Papakipos, Z., Singh, A., Srivastava, A., Jain, A., Kelsey, 

A., Shajnfeld, A., Gangidi, A., Victoria, A., Goldstand, A., Menon, A., Sharma, A., Boesenberg, A., Baevski, A., Feinstein, A., Kallet, A., Sangani, A., Teo, A., Yunus, A., Lupu, A., Alvarado, A., Caples, A., Gu, A., Ho, A., Poulton, A., Ryan, A., Ramchandani, A., Dong, A., Franco, A., Goyal, A., Saraf, A., Chowdhury, A., Gabriel, A., Bharambe, A., Eisenman, A., Yazdan, A., James, B., Maurer, B., Leonhardi, B., Huang, B., Loyd, B., Paola, B. D., Paranjape, B., Liu, B., Wu, B., Ni, B., Hancock, B., Wasti, B., Spence, B., Stojkovic, B., Gamido, B., Montalvo, B., Parker, C., Burton, C., Mejia, C., Liu, C., Wang, C., Kim, C., Zhou, C., Hu, C., Chu, C.-H., Cai, C., Tindal, C., Feichtenhofer, C., Gao, C., Civin, D., Beaty, D., Kreymer, D., Li, D., Adkins, D., Xu, D., Testuggine, D., David, D., Parikh, D., Liskovich, D., Foss, D., Wang, D., Le, D., Holland, D., Dowling, E., Jamil, E., Montgomery, E., Presani, E., Hahn, E., Wood, E., Le, E.-T., Brinkman, E., Arcaute, E., Dunbar, E., Smothers, E., Sun, F., Kreuk, F., Tian, F., Kokkinos, F., Ozgenel, F., Caggioni, F., Kanayet, F., Seide, F., Florez, G. M., Schwarz, G., Badeer, G., Swee, G., Halpern, G., Herman, G., Sizov, G., Guangyi, Zhang, Lakshminarayanan, G., Inan, H., Shojanazeri, H., Zou, H., Wang, H., Zha, H., Habeeb, H., Rudolph, H., Suk, H., Aspegren, H., Goldman, H., Zhan, H., Damlaj, I., Molybog, I., Tufanov, I., Leontiadis, I., Veliche, I.-E., Gat, I., Weissman, J., Geboski, J., Kohli, J., Lam, J., Asher, J., Gaya, J.-B., Marcus, J., Tang, J., Chan, J., Zhen, J., Reizenstein, J., Teboul, J., Zhong, J., Jin, J., Yang, J., Cummings, J., Carvill, J., Shepard, J., McPhie, J., Torres, J., Ginsburg, J., Wang, J., Wu, K., U, K. H., Saxena, K., Khandelwal, K., Zand, K., Matosich, K., Veeraraghavan, K., Michelena, K., Li, K., Jagadeesh, K., Huang, K., Chawla, K., Huang, K., Chen, L., Garg, L., A, L., Silva, L., Bell, L., Zhang, L., Guo, L., Yu, L., Moshkovich, L., Wehrstedt, L., Khabsa, M., Avalani, M., Bhatt, M., Mankus, M., Hasson, M., Lennie, M., Reso, M., Groshev, M., Naumov, M., Lathi, M., Keneally, M., Liu, M., Seltzer, M. L., Valko, M., Restrepo, M., Patel, M., Vyatskov, M., Samvelyan, M., Clark, M., Macey, M., Wang, M., Hermoso, M. J., Metanat, M., Rastegari, M., Bansal, M., Santhanam, N., Parks, N., White, N., Bawa, N., Singhal, N., Egebo, N., Usunier, N., Mehta, N., Laptev, N. P., Dong, N., Cheng, N., Chernoguz, O., Hart, O., Salpekar, O., Kalinli, O., Kent, P., Parekh, P., Saab, P., Balaji, P., Rittner, P., Bontrager, P., Roux, P., Dollar, P., Zvyagina, P., Ratanchandani, P., Yuvraj, P., Liang, Q., Alao, R., Rodriguez, R., Ayub, R., Murthy, R., Nayani, R., Mitra, R., Parthasarathy, R., Li, R., Hogan, R., Battey, R., Wang, R., Howes, R., Rinott, R., Mehta, S., Siby, S., Bondu, S. J., Datta, S., Chugh, S., Hunt, S., Dhillon, S., Sidorov, S., Pan, S., Mahajan, S., Verma, S., Yamamoto, S., Ramaswamy, S., Lindsay, S., Lindsay, S., Feng, S., Lin, S., Zha, S. C., Patil, S., Shankar, S., Zhang, S., Zhang, S., Wang, S., Agarwal, S., Sajuyigbe, 


  S., Chintala, S., Max, S., Chen, S., Kehoe, S., Satterfield, S., Govindaprasad, S., Gupta, S., Deng, S., Cho, S., Virk, S., Subramanian, S., Choudhury, S., Goldman, S., Remez, T., Glaser, T., Best, T., Koehler, T., Robinson, T., Li, T., Zhang, T., Matthews, T., Chou, T., Shaked, T., Vontimitta, V., Ajayi, V., Montanez, V., Mohan, V., Kumar, V. S., Mangla, V., Ionescu, V., Poenaru, V., Mihailescu, V. T., Ivanov, V., Li, W., Wang, W., Jiang, W., Bouaziz, W., Constable, W., Tang, X., Wu, X., Wang, X., Wu, X., Gao, X., Kleinman, Y., Chen, Y., Hu, Y., Jia, Y., Qi, Y., Li, Y., Zhang, Y., Zhang, Y., Adi, Y., Nam, Y., Yu, Wang, Zhao, Y., Hao, Y., Qian, Y., Li, Y., He, Y., Rait, Z., DeVito, Z., Rosnbrick, Z., Wen, Z., Yang, Z., Zhao, Z., and Ma, Z. The Llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

- Gu, A. and Dao, T. Mamba: Linear-time sequence modeling with selective state spaces. In _First Conference on Language Modeling_ , 2024. 

- He, Z., Zhong, Z., Cai, T., Lee, J., and He, D. REST: Retrieval-based speculative decoding. In _Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_ , pp. 1582–1595. Association for Computational Linguistics, 2024. 

- Hu, L., Kou, S., Fu, Y., Rajbhandari, S., Rosing, T., He, Y., Deng, Z., and Zhang, H. Fast and accurate causal parallel decoding using Jacobi forcing. In _Proceedings of the 43rd International Conference on Machine Learning_ , Proceedings of Machine Learning Research. PMLR, 2026. 

- Hu, S., Li, J., Xie, X., Lu, Z., Toh, K.-C., and Zhou, P. GRIFFIN: Effective token alignment for faster speculative decoding. In _Advances in Neural Information Processing Systems 38_ , NeurIPS 2025, pp. 139314–139339. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2025a. 

- Hu, Y., Wang, K., Zhang, X., Zhang, F., Li, C., Chen, H., and Zhang, J. SAM decoding: Speculative decoding via suffix automaton. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pp. 12187–12204. Association for Computational Linguistics, 2025b. 

- Huang, J., Zhang, Y., Zhang, Q., Lin, H., Xu, H., and Zhang, L. Domino: Decoupling causal modeling from autoregressive drafting in speculative decoding. In _Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing_ , pp. 23346–23356. Association for Computational Linguistics, 2026. 

- Huang, S., Cheng, T., Liu, J. K., Xu, W., Hao, J., Song, L., Xu, Y., Yang, J., Liu, J., Zhang, C., Chai, L., Yuan, R., Luo, X., Wang, Q., Fan, Y., Zhu, Q., Zhang, Z., Gao, Y., Fu, J., Liu, Q., Li, H., Zhang, G., Qi, Y., Xu, Y., Chu, W., and Wang, Z. OpenCoder: The open cookbook for top-tier code large language models. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pp. 33167– 33193. Association for Computational Linguistics, 2025. 

- IBM Granite Team. Granite 3.3 language models. Technical report, IBM, 2025. 

- Jain, N., Han, K., Gu, A., Li, W.-D., Yan, F., Zhang, T., Wang, S., Solar-Lezama, A., Sen, K., and Stoica, I. LiveCodeBench: Holistic and contamination free evaluation of large language models for code. In _International Conference on Learning Representations_ , 2025. 

- Kocetkov, D., Li, R., Ben Allal, L., Li, J., Mou, C., Munoz Ferrandis, C., Jernite, Y., Mitchell, M., Hughes,˜ S., Wolf, T., Bahdanau, D., von Werra, L., and de Vries, H. The stack: 3 TB of permissively licensed source code. _Transactions on Machine Learning Research_ , 2023. 

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_ , SOSP ’23, pp. 611–626. ACM, 2023. 

- Lee, J. and Eo, S. CAST: Cost-aware speculative trees from one-pass block drafters. arXiv preprint arXiv:2610.00321, 2026. 

- Lee, S., Cho, S., Lim, S., and Kwon, Y. AgSpec: Pushing the limits of retrieval-based speculative decoding in coding agent pipelines. arXiv preprint arXiv:2610.01108, 2026. 

- Leviathan, Y., Kalman, M., and Matias, Y. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_ , volume 202 of _Proceedings of Machine Learning Research_ , pp. 19274–19286. PMLR, 2023. 

- Li, G., Fu, Z., Fang, M., Zhao, Q., Tang, M., Yuan, C., and Wang, J. DiffuSpec: Unlocking diffusion language models for speculative decoding. In _Findings of the Association for Computational Linguistics: ACL 2026_ , pp. 20896–20910. Association for Computational Linguistics, 2026. 

- Li, L., Geng, S., Li, Z., He, Y., Yu, H., Hua, Z., Ning, G., Wang, S., Xie, T., and Yang, H. InfiBench: Evaluating the question-answering capabilities of code large language models. In _Advances in Neural Information Processing Systems 37_ , NeurIPS 2024, pp. 128668–128698. 


  Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2024a.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 28935–28948. PMLR, 2024b. 

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-2: Faster inference of language models with dynamic draft trees. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_ , pp. 7421–7432. Association for Computational Linguistics, 2024c. 

- Li, Y., Wei, F., Zhang, C., and Zhang, H. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems 38_ , NeurIPS 2025, pp. 151568–151587. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2025. 

- Liu, F., Tang, Y., Liu, Z., Ni, Y., Tang, D., Han, K., and Wang, Y. Kangaroo: Lossless self-speculative decoding for accelerating LLMs via double early exiting. In _Advances in Neural Information Processing Systems 37_ , NeurIPS 2024, pp. 11946–11965. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2024. 

- Liu, J., Xia, C. S., Wang, Y., and Zhang, L. Is your code generated by ChatGPT really correct? rigorous evaluation of large language models for code generation. In _Advances in Neural Information Processing Systems 36_ , NeurIPS 2023, pp. 21558–21572. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2023. 

- Liu, J., Dong, X., Ye, Z., Mehta, R., Fu, Y., Singh, V., Kautz, J., Zhang, C., and Molchanov, P. TiDAR: Think in diffusion, talk in autoregression. arXiv preprint arXiv:2511.08923, 2025a. 

- Liu, T., Li, Y., Lv, Q., Liu, K., Zhu, J., Hu, W., and Sun, X. PEARL: Parallel speculative decoding with adaptive draft length. In _International Conference on Learning Representations_ , 2025b. 

- Loshchilov, I. and Hutter, F. Decoupled weight decay regularization. In _International Conference on Learning Representations_ , 2019. 

- Lozhkov, A., Li, R., Allal, L. B., Cassano, F., Lamy-Poirier, J., Tazi, N., Tang, A., Pykhtar, D., Liu, J., Wei, Y., Liu, T., Tian, M., Kocetkov, D., Zucker, A., Belkada, Y., Wang, Z., Liu, Q., Abulkhanov, D., Paul, I., Li, Z., Li, W.-D., Risdal, M., Li, J., Zhu, J., Zhuo, T. Y., Zheltonozhskii, E., Dade, N. O. O., Yu, W., Krauß, L., Jain, N., Su, Y., He, X., Dey, M., Abati, E., Chai, Y., Muennighoff, N., Tang, X., 

Oblokulov, M., Akiki, C., Marone, M., Mou, C., Mishra, M., Gu, A., Hui, B., Dao, T., Zebaze, A., Dehaene, O., Patry, N., Xu, C., McAuley, J., Hu, H., Scholak, T., Paquet, S., Robinson, J., Anderson, C. J., Chapados, N., Patwary, M., Tajbakhsh, N., Jernite, Y., Ferrandis, C. M., Zhang, L., Hughes, S., Wolf, T., Guha, A., von Werra, L., and de Vries, H. StarCoder 2 and The Stack v2: The next generation. arXiv preprint arXiv:2402.19173, 2024. 

- Luo, X., Wang, Y., Zhu, Q., Zhang, Z., Zhang, X., Yang, Q., and Xu, D. Turning trash into treasure: Accelerating inference of large language models with token recycling. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pp. 6816–6831. Association for Computational Linguistics, 2025. 

- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., Shi, C., Chen, Z., Arfeen, D., Abhyankar, R., and Jia, Z. SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification. In _International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_ , ASPLOS ’24, pp. 932–949. ACM, Apr 2024. 

- Microsoft, Abouelenin, A., Ashfaq, A., Atkinson, A., Awadalla, H., Bach, N., Bao, J., Benhaim, A., Cai, M., Chaudhary, V., Chen, C., Chen, D., Chen, D., Chen, J., Chen, W., Chen, Y.-C., ling Chen, Y., Dai, Q., Dai, X., Fan, R., Gao, M., Gao, M., Garg, A., Goswami, A., Hao, J., Hendy, A., Hu, Y., Jin, X., Khademi, M., Kim, D., Kim, Y. J., Lee, G., Li, J., Li, Y., Liang, C., Lin, X., Lin, Z., Liu, M., Liu, Y., Lopez, G., Luo, C., Madan, P., Mazalov, V., Mitra, A., Mousavi, A., Nguyen, A., Pan, J., Perez-Becker, D., Platin, J., Portet, T., Qiu, K., Ren, B., Ren, L., Roy, S., Shang, N., Shen, Y., Singhal, S., Som, S., Song, X., Sych, T., Vaddamanu, P., Wang, S., Wang, Y., Wang, Z., Wu, H., Xu, H., Xu, W., Yang, Y., Yang, Z., Yu, D., Zabir, I., Zhang, J., Zhang, L. L., Zhang, Y., and Zhou, X. Phi-4-Mini technical report: Compact yet powerful multimodal language models via Mixture-of-LoRAs. arXiv preprint arXiv:2503.01743, 2025. 

- Moradi, M. M., Pourranjbar, A., Wang, Z., Zhu, M., Feng, B., and Chen, B. Look back, draft ahead: Corrective prefix attention for parallel speculative decoding. arXiv preprint arXiv:2611.31112, 2026. 

- Muennighoff, N., Liu, Q., Zebaze, A., Zheng, Q., Hui, B., Zhuo, T. Y., Singh, S., Tang, X., von Werra, L., and Longpre, S. OctoPack: Instruction tuning code large language models. In _International Conference on Learning Representations_ , 2024. 


- Nguyen, H. H. and Huang, X. Wavefront: Low-rank drafting with parallel causal refinement for speculative decoding. arXiv preprint arXiv:2611.31638, 2026. 

- Oliaro, G., Jia, Z., Campos, D., and Qiao, A. SuffixDecoding: Extreme speculative decoding for emerging AI applications. In _Advances in Neural Information Processing Systems 38_ , NeurIPS 2025, pp. 139992–140020. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2025. 

- Pan, J., Wang, X., Neubig, G., Jaitly, N., Ji, H., Suhr, A., and Zhang, Y. Training software engineering agents and verifiers with SWE-gym. In _Proceedings of the 42nd International Conference on Machine Learning_ , volume 267 of _Proceedings of Machine Learning Research_ , pp. 47717–47737. PMLR, 2025. 

- Peng, B., Alcaide, E., Anthony, Q., Albalak, A., Arcadinho, S., Biderman, S., Cao, H., Cheng, X., Chung, M., Derczynski, L., Du, X., Grella, M., Gv, K., He, X., Hou, H., Kazienko, P., Kocon, J., Kong, J., Koptyra, B., Lau, H., Lin, J., Mantri, K. S. I., Mom, F., Saito, A., Song, G., Tang, X., Wind, J., Wozniak, S., Zhang, Z., Zhou, Q.,´ Zhu, J., and Zhu, R.-J. RWKV: Reinventing RNNs for the Transformer era. In _Findings of the Association for Computational Linguistics: EMNLP 2023_ , pp. 14048–14077. Association for Computational Linguistics, 2023. 

- Peng, B., Zhang, R., Goldstein, D., Alcaide, E., Du, X., Hou, H., Lin, J., Liu, J., Lu, J., Merrill, W., Song, G., Tan, K., Utpala, S., Wilce, N., Wind, J. S., Wu, T., Wuttke, D., and Zhou-Zheng, C. RWKV-7 “Goose” with expressive dynamic state evolution. In _Second Conference on Language Modeling_ , 2025. 

- Qwen, Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., Lu, K., Bao, K., Yang, K., Yu, L., Li, M., Xue, M., Zhang, P., Zhu, Q., Men, R., Lin, R., Li, T., Tang, T., Xia, T., Ren, X., Ren, X., Fan, Y., Su, Y., Zhang, Y., Wan, Y., Liu, Y., Cui, Z., Zhang, Z., and Qiu, Z. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115, 2024. 

- Saxena, A. Prompt lookup decoding. GitHub repository, November 2023. 

- See, A., Liu, P. J., and Manning, C. D. Get to the point: Summarization with pointer-generator networks. In _Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pp. 1073–1083. Association for Computational Linguistics, 2017. 

- Sennrich, R., Haddow, B., and Birch, A. Neural machine translation of rare words with subword units. In _Proceedings of the 54th Annual Meeting of the Association for_ 

  _Computational Linguistics (Volume 1: Long Papers)_ , pp. 1715–1725. Association for Computational Linguistics, 2016.

- Shah, N., Genc, Z., and Araci, D. StackEval: Benchmarking LLMs in coding assistance. In _Advances in Neural Information Processing Systems 37_ , NeurIPS 2024, pp. 36976–36994. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2024. 

- Shanghai AI Laboratory. InternLM3: Open-source 8B LLM for advanced reasoning and general-purpose usage. Technical report, Shanghai AI Laboratory, 2025. 

- Shazeer, N. GLU variants improve Transformer. arXiv preprint arXiv:2002.05202, 2020. 

- Su, H. and Wen, Y. Learning CLI agents with structured action credit under selective observation. arXiv preprint arXiv:2605.08013, 2026. 

- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. _Neurocomputing_ , 568:127063, Feb 2024. 

- Sun, B., Su, Z., Zhuang, X., Li, J., Wong, N., and Kuo, C.-W. ReaDy: Recurrent states as dynamic context for speculative drafting in hybrid linear attention large language models. arXiv preprint arXiv:2610.20503, 2026. 

- Sun, M., Chen, X., Kolter, J. Z., and Liu, Z. Massive activations in large language models. In _First Conference on Language Modeling_ , 2024. 

- Sun, Y., Dong, L., Huang, S., Ma, S., Xia, Y., Xue, J., Wang, J., and Wei, F. Retentive network: A successor to Transformer for large language models. arXiv preprint arXiv:2307.08621, 2023. 

- Svirschevski, R., May, A., Chen, Z., Chen, B., Jia, Z., and Ryabinin, M. SpecExec: Massively parallel speculative decoding for interactive LLM inference on consumer devices. In _Advances in Neural Information Processing Systems 37_ , NeurIPS 2024, pp. 16342–16368. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2024. 

- Team GLM, Zeng, A., Xu, B., Wang, B., Zhang, C., Yin, D., Zhang, D., Rojas, D., Feng, G., Zhao, H., Lai, H., Yu, H., Wang, H., Sun, J., Zhang, J., Cheng, J., Gui, J., Tang, J., Zhang, J., Sun, J., Li, J., Zhao, L., Wu, L., Zhong, L., Liu, M., Huang, M., Zhang, P., Zheng, Q., Lu, R., Duan, S., Zhang, S., Cao, S., Yang, S., Tam, W. L., Zhao, W., Liu, X., Xia, X., Zhang, X., Gu, X., Lv, X., Liu, X., Liu, X., Yang, X., Song, X., Zhang, X., An, Y., Xu, Y., Niu, Y., Yang, Y., Li, Y., Bai, Y., Dong, Y., Qi, Z., Wang, Z., Yang, Z., Du, Z., Hou, Z., and Wang, Z. ChatGLM: A family of large language models from GLM-130B to GLM-4 all tools. arXiv preprint arXiv:2406.12793, 2024. 


- Team OLMo, Walsh, P., Soldaini, L., Groeneveld, D., Lo, K., Arora, S., Bhagia, A., Gu, Y., Huang, S., Jordan, M., Lambert, N., Schwenk, D., Tafjord, O., Anderson, T., Atkinson, D., Brahman, F., Clark, C., Dasigi, P., Dziri, N., Ettinger, A., Guerquin, M., Heineman, D., Ivison, H., Koh, P. W., Liu, J., Malik, S., Merrill, W., Miranda, L. J. V., Morrison, J., Murray, T., Nam, C., Poznanski, J., Pyatkin, V., Rangapur, A., Schmitz, M., Skjonsberg, S., Wadden, D., Wilhelm, C., Wilson, M., Zettlemoyer, L., Farhadi, A., Smith, N. A., and Hajishirzi, H. 2 OLMo 2 furious (COLM’s version). In _Second Conference on Language Modeling_ , 2025. 

- Timor, N., Mamou, J., Korat, D., Berchansky, M., Jain, G., Pereg, O., Wasserblat, M., and Harel, D. Accelerating LLM inference with lossless speculative decoding algorithms for heterogeneous vocabularies. In _Proceedings of the 42nd International Conference on Machine Learning_ , volume 267 of _Proceedings of Machine Learning Research_ , pp. 59598–59620. PMLR, 2025. 

- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. Attention is all you need. In _Advances in Neural Information Processing Systems_ , volume 30, pp. 5998–6008, 2017. 

- Wang, J., Su, Y., Li, J., Xia, Q., Ye, Z., Duan, X., Wang, Z., and Zhang, M. OPT-Tree: Speculative decoding with adaptive draft tree structure. _Transactions of the Association for Computational Linguistics_ , 13:188–199, 2025. 

- Wang, X., Chen, Y., Yuan, L., Zhang, Y., Li, Y., Peng, H., and Ji, H. Executable code actions elicit better LLM agents. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 50208–50232. PMLR, 2024. 

- Xia, H., Li, Y., Zhang, J., Du, C., and Li, W. SWIFT: On-the-fly self-speculative decoding for LLM inference acceleration. In _International Conference on Learning Representations_ , 2025. 

- Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. Efficient streaming language models with attention sinks. In _International Conference on Learning Representations_ , 2024. 

- Xiao, S., Fu, J., Xie, Z., and Shou, L. TokenTiming: A dynamic alignment method for universal speculative decoding model pairs. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pp. 42798–42812. Association for Computational Linguistics, 2026. 

- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., Zheng, C., Liu, D., Zhou, F., Huang, F., Hu, F., Ge, H., Wei, H., Lin, H., Tang, J., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Zhou, J., Lin, J., Dang, K., Bao, K., Yang, K., Yu, L., Deng, L., Li, M., Xue, M., Li, M., Zhang, P., Wang, P., Zhu, Q., Men, R., Gao, R., Liu, S., Luo, S., Li, T., Tang, T., Yin, W., Ren, X., Wang, X., Zhang, X., Ren, X., Fan, Y., Su, Y., Zhang, Y., Zhang, Y., Wan, Y., Liu, Y., Wang, Z., Cui, Z., Zhang, Z., Zhou, Z., and Qiu, Z. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025a. 

- Yang, J., Lieret, K., Jimenez, C., Wettig, A., Khandpur, K., Zhang, Y., Hui, B., Press, O., Schmidt, L., and Yang, D. SWE-smith: Scaling data for software engineering agents. In _Advances in Neural Information Processing Systems 38_ , NeurIPS 2025, pp. 107402–107452. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2025b. 

- Yang, S., Wang, B., Shen, Y., Panda, R., and Kim, Y. Gated linear attention transformers with hardware-efficient training. In _Proceedings of the 41st International Conference on Machine Learning_ , volume 235 of _Proceedings of Machine Learning Research_ , pp. 56501–56523. PMLR, 2024. 

- Zhang, A., Wang, C., Wang, Y., Zhang, X., and Cheng, Y. Recurrent drafter for fast speculative decoding in large language models. In _International Conference on Learning Representations_ , 2025a. 

- Zhang, B. and Sennrich, R. Root mean square layer normalization. In _Advances in Neural Information Processing Systems_ , volume 32, pp. 12360–12371, 2019. 

- Zhang, L., Wang, X., Huang, Y., and Xu, R. Learning harmonized representations for speculative sampling. In _International Conference on Learning Representations_ , 2025b. 

- Zhang, Y., Zhang, L., Cui, B., and Miao, X. DFlow: Enabling verifier information flow in block diffusion speculative decoding. arXiv preprint arXiv:2609.06498, 2026. 

- Zhao, J., Jiang, Q., Zu, S., Li, P., Fang, G., Feng, B., Qin, B., Wang, Z., and Yang, B. TreeSpark: Learning to draft the trees you verify for speculative decoding. arXiv preprint arXiv:2610.20175, 2026. 

- Zhao, W., Huang, Y., Han, X., Xu, W., Xiao, C., Zhang, X., Fang, Y., Zhang, K., Liu, Z., and Sun, M. Ouroboros: Generating longer drafts phrase by phrase for faster speculative decoding. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_ , pp. 13378–13393. Association for Computational Linguistics, 2024. 


- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E., Zhang, H., Gonzalez, J., and Stoica, I. Judging LLM-as-a-judge with MT-Bench and chatbot arena. In _Advances in Neural Information Processing Systems 36_ , NeurIPS 2023, pp. 46595–46623. Neural Information Processing Systems Foundation, Inc. (NeurIPS), 2023. 

- Zheng, T., Zhang, G., Shen, T., Liu, X., Lin, B. Y., Fu, J., Chen, W., and Yue, X. OpenCodeInterpreter: Integrating code generation with execution and refinement. In _Findings of the Association for Computational Linguistics: ACL 2024_ , pp. 12834–12859. Association for Computational Linguistics, 2024. 

- Zheng, Z., Zhang, C., Tang, C., and Zhao, T. DForkTree: Accelerating speculative decoding with fork-aware block diffusion draft trees. arXiv preprint arXiv:2611.12356, 2026. 


## Contents of the Appendix

| Section | Page |
|---|---|
| **A** Training and Inference Algorithms | **18** |
| **B** Data Preparation Details | **20** |
| **C** Implementation and Hyperparameter Details | **20** |
| **D** Mechanistic Analysis and Architectural Evidence | **20** |
| D.1 Null-Key Attention Allocation | 20 |
| D.2 Grouped State Channel Geometry and Horizon Survival | 21 |
| D.3 Performance by Prefix Length and Copy Coverage | 21 |
| D.4 Drafter Latency Scaling and Step-Time Amortization | 22 |
| D.5 Optimal Drafter Scale for Frozen Target Models | 23 |
| D.6 Downstream Tree Decoding Across Sequence Backbones | 24 |
| **E** Per-Benchmark Evaluation Results | **26** |
| **F** Output Verification | **36** |
| **G** Qualitative Case Studies | **37** |




## A. Training and Inference Algorithms

**Algorithm 1** Spancast Training Procedure

**1:** Input: Draft token sequence $x_{1:T+1}$, prefix positions $\mathcal{P}\subset\{1,\dots,T-K_{\mathrm{train}}\}$, horizon $K=K_{\mathrm{train}}$, depths $(R_{0},R_{\mathrm{path}},R_{1})$, loss weights $(\lambda_{\mathrm{pref}},\lambda_{\mathrm{blk}},\lambda_{\mathrm{path}},\lambda_{\mathrm{branch}})$

**2:** Output: Updated drafter parameters $\theta$

**3:** function GroupedState($X,\mathbf{s}_{0},E_{\mathrm{obs}}=\mathbf{0}$) {$X\in\mathbb{R}^{n\times d}$}

**4:** $(\mathbf{e},\boldsymbol{\rho})\leftarrow\mathrm{RMSNorm}(X)\,W_{eb}^{\top}+[E_{\mathrm{obs}}W_{\mathrm{obs}}^{\top},\,\mathbf{0}]$ {$\mathbf{e}\in\mathbb{R}^{n\times G\times d_{g}},\;\boldsymbol{\rho}\in\mathbb{R}^{n\times G}$}

**5:** for $t=1\dots n$ and $g=1\dots G$ in parallel over $g$ do

**6:**

$$
\boldsymbol{\alpha}_{t}^{(g)}\leftarrow\sigma\!\left(W_{a}^{(g)}\mathbf{s}_{t-1}^{(g)}+\rho_{t}^{(g)}\mathbf{1}_{d_{g}}+\mathbf{b}_{a}^{(g)}\right)
$$

**7:**

$$
\mathbf{v}_{t}^{(g)}\leftarrow\mathrm{RMSNorm}_{0}\!\left(\boldsymbol{\alpha}_{t}^{(g)}\odot\mathbf{s}_{t-1}^{(g)}+(1-\boldsymbol{\alpha}_{t}^{(g)})\odot\mathbf{e}_{t}^{(g)}\right)
$$

**8:**

$$
\mathbf{u}_{1,t}^{(g)}\leftarrow W_{1}^{(g)}\mathbf{v}_{t}^{(g)},\quad\mathbf{u}_{2,t}^{(g)}\leftarrow W_{2}^{(g)}\mathbf{v}_{t}^{(g)},\quad\mathbf{v}_{\mathrm{rot},t}^{(g)}\leftarrow W_{s}^{(g)}\mathbf{v}_{t}^{(g)}
$$

**9:**

$$
\mathbf{z}_{t}^{(g)}\leftarrow\mathrm{SiLU}(\mathbf{u}_{1,t}^{(g)})\odot\mathbf{u}_{2,t}^{(g)}
$$

**10:**

$$
\mathbf{s}_{t}^{(g)}\leftarrow\mathrm{RMSNorm}_{0}\!\left(\mathbf{v}_{\mathrm{rot},t}^{(g)}+\kappa_{s}\tanh(\mathbf{u}_{1,t}^{(g)})\odot\mathbf{u}_{2,t}^{(g)}\right)
$$

**11:** end for

**12:**

$$
\tilde{\mathbf{z}}\leftarrow\mathbf{z}+\mathrm{RMSNorm}_{0}\!\left(\mathbf{z}\odot(W_{\mathrm{mix}}\mathbf{z})\right)\odot\boldsymbol{\zeta}_{\mathrm{mix}}
$$

**13:** return $\mathrm{vec}(\tilde{\mathbf{z}})\,(W_{o}^{\mathrm{ch}})^{\top},\;\mathbf{s}$

**14:** end function

**15:** function NullKeyAttn($\tilde{\mathbf{Q}},\tilde{\mathbf{K}},\mathbf{V},\psi,\gamma,\mathcal{M}$) {applied per head $h$}

**16:** $A_{ij,h}\leftarrow\frac{\gamma_{h}}{\sqrt{d_{k}}}\langle\tilde{\mathbf{Q}}_{i,h},\tilde{\mathbf{K}}_{j,h}\rangle$ for $j\in\mathcal{M}(i)$

**17:** $Z_{i,h}\leftarrow e^{\psi_{i,h}}+\sum_{j\in\mathcal{M}(i)}e^{A_{ij,h}}$

**18:** return $\mathrm{Concat}_{h}\!\left(\sum_{j\in\mathcal{M}(i)}\frac{e^{A_{ij,h}}}{Z_{i,h}}\mathbf{V}_{j,h}\right)$

**19:** end function

**20:** Prefix Encoding and Shared Representation Aggregation

**21:** $\mathbf{h}^{(0)}\leftarrow\mathrm{Emb}(x_{1:T})$

**22:** for $\ell=1\dots L_{\mathrm{pref}}$ do

**23:**

$$
(\Delta\mathbf{h},\mathbf{s}^{(\ell)})\leftarrow\mathrm{GroupedState}\!\left(\mathbf{h}^{(\ell-1)},\,\mathbf{0}\right)
$$

**24:** $\mathbf{u}^{(\ell)}\leftarrow\mathbf{h}^{(\ell-1)}+\Delta\mathbf{h}$

**25:**

$$
(\mathbf{Q},\mathbf{K},\mathbf{V},\phi,\psi)\leftarrow\mathrm{Proj}_{qkv\phi\psi}\!\left(\mathrm{RMSNorm}(\mathbf{u}^{(\ell)})\right)
$$

**26:**

$$
(\tilde{\mathbf{Q}},\tilde{\mathbf{K}})\leftarrow\mathrm{RoPE}_{\tilde{t}_{h}(t)=t+\kappa_{\phi}\tanh(\phi_{t,h})}\!\left(\mathrm{RMSNorm}(\mathbf{Q}),\,\mathrm{RMSNorm}(\mathbf{K})\right)
$$

**27:**

$$
\mathbf{h}^{(\ell)}\leftarrow\mathbf{u}^{(\ell)}+\mathrm{NullKeyAttn}\!\left(\tilde{\mathbf{Q}},\tilde{\mathbf{K}},\mathbf{V},\psi,\gamma^{(\ell)},\mathcal{M}_{\mathrm{causal}}\right)(W_{o}^{(\ell)})^{\top}
$$

**28:** end for

**29:** $\bar{\mathbf{h}}\leftarrow\mathrm{RMSNorm}(\mathbf{h}^{(L_{\mathrm{pref}})})$

**30:** $\mathbf{h}_{\mathrm{lex}}\leftarrow\sum_{\ell=1}^{L_{\mathrm{pref}}}w_{\mathrm{lex},\ell}\,\mathbf{h}^{(\ell)}$, $\mathbf{h}_{\mathrm{ctx}}\leftarrow\sum_{\ell=1}^{L_{\mathrm{pref}}}w_{\mathrm{ctx},\ell}\,\mathbf{h}^{(\ell)}$

**31:**

$$
(\mathbf{K}_{\mathrm{mem}},\mathbf{V}_{\mathrm{mem}})\leftarrow\mathrm{Proj}_{kv\phi}(\mathrm{RMSNorm}(\mathbf{h}_{\mathrm{lex}}),\mathrm{RMSNorm}(\mathbf{h}_{\mathrm{ctx}}))
$$

**32:** $\mathbf{s}_{\mathrm{bnd}}\leftarrow\mathrm{RMSNorm}(\mathrm{vec}(\mathbf{s}^{(L_{\mathrm{pref}})}))\,W_{\mathrm{bnd}}^{\top}$, $\mathcal{C}_{\mathrm{mem}}\leftarrow(\mathbf{K}_{\mathrm{mem}},\mathbf{V}_{\mathrm{mem}},\mathbf{s}_{\mathrm{bnd}})$

**33:** Masked Parallel Tree Stages (in parallel over positions $c\in\mathcal{P}$; $\mathrm{In}(Z)\triangleq\mathrm{RMSNorm}(Z)W_{\mathrm{in}}^{\top}$)

**34:** $\mathbf{y}_{c}\leftarrow x_{c+1:c+K}$, $\mathbf{s}_{0}^{(g)}\leftarrow\mathrm{RMSNorm}_{0}(\mathbf{s}_{\mathrm{bnd},c}^{(g)})$

**35:**

$$
H_{\mathrm{blk}}\leftarrow\mathrm{DecodeLayers}\!\left(\mathrm{In}(\mathbf{1}_{K}\mathbf{e}_{\mathrm{mask}}^{\top}+E_{\mathrm{pos}}),\,\mathbf{0},\,\mathbf{0}_{K},\,\mathbf{s}_{0},\,\mathcal{C}_{\mathrm{mem}},\,R_{0}\right)
$$

**36:**

$$
H_{\mathrm{path}}\leftarrow\mathrm{DecodeLayers}\!\left(\Phi(\mathrm{In}(\mathrm{Emb}(\mathbf{y}_{c})),H_{\mathrm{blk}}),\,\mathrm{Emb}(\mathbf{y}_{c}),\,\mathbf{1}_{K},\,\mathbf{s}_{0},\,\mathcal{C}_{\mathrm{mem}},\,R_{\mathrm{path}}\right)
$$

**37:** Sample $a\sim\mathcal{U}\{1,\dots,K-1\}$, $M_{k}\leftarrow\mathbb{I}[k>a]$, $E_{\mathrm{obs}}\leftarrow(\mathbf{1}_{K}-M)\odot\mathrm{Emb}(\mathbf{y}_{c})$

**38:**

$$
H_{\mathrm{branch}}\leftarrow\mathrm{DecodeLayers}\!\left(\Phi(\mathrm{In}(\mathrm{Mask}(\mathbf{y}_{c},M)),H_{\mathrm{blk}}),\,E_{\mathrm{obs}},\,\mathbf{1}_{K}-M,\,\mathbf{s}_{0},\,\mathcal{C}_{\mathrm{mem}},\,R_{1}\right)
$$

**39:** Composite Masked Objective and Parameter Update

**40:** $\mathcal{L}_{\mathrm{pref}}\leftarrow\mathrm{MixNLL}(\bar{\mathbf{h}},x_{2:T+1})$

**41:**

$$
\mathcal{L}_{\mathrm{blk}}\leftarrow\sum_{k=1}^{K}\mu_{k}\,\mathrm{MixNLL}(H_{\mathrm{blk},k},y_{c,k})
$$

**42:**

$$
\mathcal{L}_{\mathrm{path}}\leftarrow\frac{1}{K-1}\sum_{k=1}^{K-1}\mathrm{MixNLL}(H_{\mathrm{path},k},y_{c,k+1})
$$

**43:**

$$
\mathcal{L}_{\mathrm{branch}}\leftarrow\sum_{k=1}^{K}\mu^{\mathrm{branch}}_{k}M_{k}\,\mathrm{MixNLL}(H_{\mathrm{branch},k},y_{c,k})
$$

**44:**

$$
\theta\leftarrow\mathrm{AdamW}\!\left(\theta,\,\nabla_{\theta}(\lambda_{\mathrm{pref}}\mathcal{L}_{\mathrm{pref}}+\lambda_{\mathrm{blk}}\mathcal{L}_{\mathrm{blk}}+\lambda_{\mathrm{path}}\mathcal{L}_{\mathrm{path}}+\lambda_{\mathrm{branch}}\mathcal{L}_{\mathrm{branch}})\right)
$$


**Algorithm 2** Spancast Inference with Masked Parallel Tree Decoding

**1:** Input: Target LLM $\mathcal{M}_{\mathrm{tgt}}$, trained Spancast drafter $\theta$, prompt $x_{1:n_{0}}$, horizon $K=K_{\mathrm{infer}}$, branch width $B$, depths $(R_{0},R_{\mathrm{path}},R_{1})$

**2:** Output: Generated token sequence $x$

**3:** Initialize $x\leftarrow x_{1:n_{0}}$, $\mathcal{C}_{\mathrm{pref}}\leftarrow\emptyset$, $\mathcal{C}_{\mathrm{mem}}\leftarrow\emptyset$, $n\leftarrow 0$, $\Delta x\leftarrow x_{1:n_{0}}$

**4:** function DecodeLayers($H,E_{\mathrm{obs}},M_{\mathrm{obs}},\mathbf{s}_{0},\mathcal{C}_{\mathrm{mem}},R$)

**5:**

$$
(\mathbf{K}_{\mathrm{mem}},\mathbf{V}_{\mathrm{mem}},\mathbf{s}_{\mathrm{bnd}})\leftarrow\mathcal{C}_{\mathrm{mem}}
$$

**6:** for $r=1\dots R$ do

**7:** $j\leftarrow(r-1)\bmod N_{\mathrm{cells}}$

**8:**

$$
(\Delta H,\cdot)\leftarrow\mathrm{GroupedState}_{j}\!\left(H+\mathbf{1}_{K}(\mathbf{e}_{\mathrm{depth}}^{(r)})^{\top},\,\mathbf{s}_{0},\,E_{\mathrm{obs}}\right)
$$

**9:** $U\leftarrow H+\Delta H\odot\eta_{\mathrm{ch}}^{(r)}$

**10:** if $M_{\mathrm{obs}}\neq\mathbf{0}_{K}$ then

**11:**

$$
(\mathbf{K}_{\mathrm{obs}},\mathbf{V}_{\mathrm{obs}})\leftarrow\mathrm{Proj}^{\mathrm{obs}}_{kv\phi}\!\left(\mathrm{RMSNorm}(M_{\mathrm{obs}}\odot U)\right)
$$

**12:** else

**13:** $(\mathbf{K}_{\mathrm{obs}},\mathbf{V}_{\mathrm{obs}})\leftarrow(\emptyset,\emptyset)$

**14:** end if

**15:** $(\tilde{\mathbf{Q}},\psi)\leftarrow\mathrm{Proj}_{q\phi\psi,j}(\mathrm{RMSNorm}(U))$

**16:** $O\leftarrow\mathrm{NullKeyAttn}\!\left(\tilde{\mathbf{Q}},\,[\mathbf{K}_{\mathrm{mem}},\,\mathbf{K}_{\mathrm{obs}}],\,[\mathbf{V}_{\mathrm{mem}},\,\mathbf{V}_{\mathrm{obs}}],\,\psi,\,\gamma_{j},\,\mathcal{M}_{\mathrm{obs}}\right)$ {prefix $\cup$ causal observed}

**17:** $H\leftarrow U+(OW_{o,j}^{\top})\odot\eta_{\mathrm{att}}^{(r)}$

**18:** end for

**19:** return $\mathrm{RMSNorm}(H)$

**20:** end function

**21:** while $\mathrm{EOS}\notin\Delta x$ do

**22:**

$$
(\bar{\mathbf{h}},\mathcal{C}_{\mathrm{pref}},\mathcal{C}_{\mathrm{mem}})\leftarrow\mathrm{EncodePrefix}(\Delta x,n;\,\mathcal{C}_{\mathrm{pref}},\mathcal{C}_{\mathrm{mem}})
$$

**23:**

$$
(\mathbf{K}_{\mathrm{mem}},\mathbf{V}_{\mathrm{mem}},\mathbf{s}_{\mathrm{bnd}})\leftarrow\mathcal{C}_{\mathrm{mem}}
$$

**24:** $c\leftarrow n+|\Delta x|$, $\mathbf{s}_{0}^{(g)}\leftarrow\mathrm{RMSNorm}_{0}(\mathbf{s}_{\mathrm{bnd},c}^{(g)})$

**25:** Stage 0: Initial parallel span prediction

**26:**

$$
H_{\mathrm{blk}}\leftarrow\mathrm{DecodeLayers}\!\left(\mathrm{In}(\mathbf{1}_{K}\mathbf{e}_{\mathrm{mask}}^{\top}+E_{\mathrm{pos}}),\,\mathbf{0},\,\mathbf{0}_{K},\,\mathbf{s}_{0},\,\mathcal{C}_{\mathrm{mem}},\,R_{0}\right)
$$

**27:** $q^{(0)}\leftarrow\mathrm{MixDist}(H_{\mathrm{blk}},\mathcal{C}_{\mathrm{mem}})$, $\mathbf{y}^{(0)}\leftarrow\arg\max q^{(0)}$

**28:** Stage 1: Causal path probability scoring

**29:**

$$
H_{\mathrm{path}}\leftarrow\mathrm{DecodeLayers}\!\left(\Phi(\mathrm{In}(\mathrm{Emb}(\mathbf{y}^{(0)})),H_{\mathrm{blk}}),\,\mathrm{Emb}(\mathbf{y}^{(0)}),\,\mathbf{1}_{K},\,\mathbf{s}_{0},\,\mathcal{C}_{\mathrm{mem}},\,R_{\mathrm{path}}\right)
$$

**30:** $q\leftarrow\big[q^{(0)}_{1};\;\mathrm{MixDist}(H_{\mathrm{path},1:K-1},\mathcal{C}_{\mathrm{mem}})\big]$, $\pi_{0}\leftarrow 1$, $\pi_{k}\leftarrow\prod_{j=1}^{k}q_{j}(y^{(0)}_{j})$

**31:** Stage 2: Two-level masked branch suffix completion

**32:**

$$
\{(a^{(1)}_{b},\tilde{y}^{(1)}_{b})\}_{b=1}^{B}\leftarrow\mathrm{TopB}\!\left(\pi_{a-1}\cdot q_{a}(\tilde{y})\;:\;\tilde{y}\neq y^{(0)}_{a}\right)
$$

**33:** $Y^{(1)}_{b}\leftarrow\mathbf{y}^{(0)}[a^{(1)}_{b}\leftarrow\tilde{y}^{(1)}_{b}]$, $M^{(1)}_{b,k}\leftarrow\mathbb{I}[k>a^{(1)}_{b}]$

**34:** $E_{\mathrm{obs}}^{(1)}\leftarrow(\mathbf{1}_{K}-M^{(1)})\odot\mathrm{Emb}(Y^{(1)})$

**35:**

$$
H^{(1)}\leftarrow\mathrm{DecodeLayers}\!\left(\Phi(\mathrm{In}(\mathrm{Mask}(Y^{(1)},M^{(1)})),H_{\mathrm{blk}}),\,E_{\mathrm{obs}}^{(1)},\,\mathbf{1}_{K}-M^{(1)},\,\mathbf{s}_{0},\,\mathcal{C}_{\mathrm{mem}},\,R_{1}\right)
$$

**36:**

$$
(p^{(1)},i^{(1)},p^{(2)})\leftarrow\mathrm{Top2}\!\left(\mathrm{MixDist}(H^{(1)},\mathcal{C}_{\mathrm{mem}})\right)
$$

**37:** $\hat{Y}^{(1)}_{b,k}\leftarrow M^{(1)}_{b,k}i^{(1)}_{b,k}+(1-M^{(1)}_{b,k})Y^{(1)}_{b,k}$, $\pi^{(1)}_{b,k}\leftarrow\pi_{a^{(1)}_{b}-1}q_{a^{(1)}_{b}}(\tilde{y}^{(1)}_{b})\prod_{j=a^{(1)}_{b}+1}^{k}p^{(1)}_{b,j}$

**38:** Expand Level-2 branches $Y^{(2)}\to H^{(2)}\to\hat{Y}^{(2)}$ via $\mathrm{TopB}\!\left(\pi^{(1)}_{b,a-1}\cdot p^{(2)}_{b,a}\right)$

**39:** $\mathcal{T}\leftarrow\mathrm{BuildTree}(\mathbf{y}^{(0)},\hat{Y}^{(1)},\hat{Y}^{(2)})$

**40:** Target Verification

**41:**

$$
P_{\mathrm{tgt}}\leftarrow\mathcal{M}_{\mathrm{tgt}}(\mathcal{T}\mid x_{1:c}^{\mathrm{tgt}})
$$

**42:** $\Delta x\leftarrow\mathrm{VerifyTree}(\mathcal{T},P_{\mathrm{tgt}})$

**43:** $x\leftarrow[x;\,\Delta x]$, $n\leftarrow c$

**44:** end while

**45:** return $x$


## B. Data Preparation Details

**Filtering and decontamination.** Raw documents undergo length filtering, repetition screening, and exact 13-gram benchmark decontamination prior to tokenization, using the thresholds listed in Table 5. Repetition screening removes degenerate loop trajectories, and decontamination excludes overlaps with all 14 external evaluation benchmarks (Cassano et al., 2024; Du et al., 2024b; Liu et al., 2023; Jain et al., 2025; Cassano et al., 2023; Li et al., 2024a; Shah et al., 2024; Zheng et al., 2023) as well as synthetic outputs originating from evaluated target families. 

**Partitioning, packing, and in-domain test construction.** Each cleaned source is grouped into shuffled document blocks, partitioned deterministically into training, validation, and test splits, and packed into fixed-length byte-pair encoding (Sennrich et al., 2016) training windows separated by document boundaries, with all split ratios and length limits collected in Table 5. All 18 evaluation benchmarks are formatted using each target model’s native chat template with chain-of-thought reasoning disabled. For in-domain evaluation, Edits draws multi-language file-editing tasks from CommitPackFT (Muennighoff et al., 2024), Synth draws synthesis tasks from OpenCoder (Huang et al., 2025), Agent draws multi-turn tool-use trajectories from SWE-smith (Yang et al., 2025b), CodeAct (Wang et al., 2024), and OpenCodeInterpreter (Zheng et al., 2024), and QA draws developer and general turns from OpenCoder, UltraChat (Ding et al., 2023), and CodeAct. 

_Table 5._ Corpus filtering, decontamination, and splitting configuration used to prepare the Spancast training, validation, and in-domain test data.

| Preprocessing Parameter | Value | Partitioning Parameter | Value |
|---|---|---|---|
| Character length bounds | 64 to 131,072 | Split ratio (train / val / test) | 90% / 9.9% / 0.1% |
| Maximum document length | 32,768 tokens | Partition random seed | 42 |
| Decontamination overlap window | 13-gram exact match | Records per block | 200 |
| Decontaminated external benchmarks | 14 benchmarks | Minimum blocks per source | 20 |
| Loop-detection window | 8-gram | In-domain test prompt cap | 7,040 tokens |
| Max repeated 8-gram fraction (code / agent) | 0.35 / 0.55 | Training window length | 2,048 tokens |



## C. Implementation and Hyperparameter Details

All trained drafters, architectural ablations, and 100M sequence-backbone comparisons share the same one-epoch training budget and optimization schedule summarized in Table 6. Training the 98.6M Spancast drafter for 72,000 steps takes 2.8 hours on four H100 GPUs (11.2 GPU-hours), and its bfloat16 weights occupy 197 MB in memory. During evaluation on targets with native 4,096-token context limits, OLMo-2-7B and Yi-1.5-9B use uniform rotary position extension to 12,288 tokens shared identically across all compared decoding methods. 

_Table 6._ Architectural dimensions, optimization schedule, and inference hyperparameters of the Spancast drafter.

| Architecture Parameter | Value | Training & Inference Parameter | Value |
|---|---|---|---|
| Total parameters | 98.6M (73.4M backbone, 25.2M tied) | Optimizer | AdamW (_β_1 = 0.9, _β_2 = 0.95) |
| Draft vocabulary size \|_Vd_\| | 32,768 | Weight decay / gradient clip | 0.1 / 1.0 |
| Model width _d_ | 768 | Training steps / epochs | 72,000 (1 epoch, 2.36B tokens) |
| Prefix encoder layers _L_ pref | 6 | Learning rate schedule | Cosine (6 × 10<sup>−4</sup> → 6 × 10<sup>−5</sup>) |
| Attention heads (prefix / decoder), _dk_ | 12 / 16, _dk_ = 64 | Warmup steps | 400 |
| RoPE base frequency | 65,536 | Global batch size / sequence length | 16 / 2,048 |
| Group width _dg_ | 32 | Prefix positions per sequence \|_P_\| | 64 |
| Prefix / decoder groups _G_ | 96 / 64 | Loss weights (_λ_ pref, _λ_ blk, _λ_ path, _λ_ branch) | (1.0, 1.0, 1.0, 1.0) |
| Shared decoder cells _N_ cells | 2 | Branch expansion width _B_ | 16 |
| Decoding depths (_R_ 0, _R_ path, _R_ 1) | (4, 2, 2) | Verification tree budget _N_ tree | 127 |
| Span horizon _K_ (train / inference) | 33 / 32 | Decoding temperature / batch size | 0 (greedy) / 1 |
| Normalization _ε_ / precision | 10<sup>−6</sup> / bfloat16 | Random seed | 42 |



## D. Mechanistic Analysis and Architectural Evidence

### D.1. Null-Key Attention Allocation

Without a zero-value null key, standard softmax concentrates over 40% of parallel-decoder attention onto position zero on novel tokens and collapses prefix entropy, as quantified in Table 7. Spancast eliminates this sink almost completely, holding 


position-zero weight below 0.001 and routing roughly three quarters of novel-token mass to the null key. Removing the sink sharpens verbatim retrieval on long copies, lifting peak per-head copy weight to roughly 0.80 well above both the no-null-key ablation and a matched Transformer. In Panel C, dedicated copy heads such as Layer 5 Head 1 drop null-key weight on repeated spans and amplify output norms onto matching prefix positions, confirming that the query-dependent null logit _ψi,h_ in Equation (8) keeps attention outputs quiet on novel tokens and focused during copying. 

_Table 7._ Null-Key Attention probe on Qwen3-8B within the 2,048-token window. Panel A groups prefix encoder tokens by predictive prefix match length _ℓ_ match, Panel B evaluates Stage-0 decoder cross-attention across future token classes, and Panel C lists the six prefix heads with the largest null-key drop ∆ _p_ ∅ between novel and long-copy tokens.

**Panel A: Prefix Encoder Attention by Predictive Prefix Match Length (_ℓ_ match)**

| Model | Match Length | Tokens | Mean _p_ ∅ | Mean _p_ pos0 | Max-Head _p_ pos0 | First-4 Weight | Output ∥**o**∥ | Max Copy Attn |
|---|---|---|---|---|---|---|---|---|
| Spancast | _ℓ_ match=0 (Novel) | 1,254,659 | 0.7366 | 0.0007 | 0.0157 | 0.0017 | 0.745 | – |
| | _ℓ_ match=1 | 359,705 | 0.6948 | 0.0007 | 0.0160 | 0.0018 | 0.868 | – |
| | _ℓ_ match=2 | 221,526 | 0.6823 | 0.0007 | 0.0168 | 0.0019 | 0.923 | 0.412 |
| | _ℓ_ match=3–5 | 313,534 | 0.6880 | 0.0007 | 0.0169 | 0.0018 | 0.935 | 0.500 |
| | _ℓ_ match≥6 (Long Copy) | 661,024 | 0.6693 | 0.0007 | 0.0160 | 0.0017 | 1.064 | 0.799 |
| w/o Null-Key | _ℓ_ match=0 (Novel) | 1,254,659 | 0.0000 | 0.2403 | 0.6646 | 0.2443 | 1.082 | – |
| | _ℓ_ match=1 | 359,705 | 0.0000 | 0.1996 | 0.6262 | 0.2030 | 1.180 | – |
| | _ℓ_ match=2 | 221,526 | 0.0000 | 0.1846 | 0.5935 | 0.1879 | 1.224 | 0.420 |
| | _ℓ_ match=3–5 | 313,534 | 0.0000 | 0.1838 | 0.5758 | 0.1870 | 1.238 | 0.494 |
| | _ℓ_ match≥6 (Long Copy) | 661,024 | 0.0000 | 0.1594 | 0.6321 | 0.1625 | 1.391 | 0.598 |
| Transformer | _ℓ_ match=0 (Novel) | 1,254,659 | 0.0000 | 0.0357 | 0.4111 | 0.0378 | 3.480 | – |
| | _ℓ_ match=1 | 359,705 | 0.0000 | 0.0224 | 0.1884 | 0.0241 | 3.602 | – |
| | _ℓ_ match=2 | 221,526 | 0.0000 | 0.0176 | 0.1260 | 0.0191 | 3.707 | 0.428 |
| | _ℓ_ match=3–5 | 313,534 | 0.0000 | 0.0151 | 0.1214 | 0.0165 | 3.834 | 0.532 |
| | _ℓ_ match≥6 (Long Copy) | 661,024 | 0.0000 | 0.0141 | 0.1241 | 0.0155 | 4.182 | 0.738 |

**Panel B: Decoder Stage-0 Cross-Attention Across Future Token Classes (_R_ 0 = 4 Layers)**

| Model | Future Class | Positions | Mean _p_ ∅ | Mean _p_ pos0 | Max-Head _p_ pos0 | First-4 Weight | Output ∥**o**∥ | Prefix Entropy |
|---|---|---|---|---|---|---|---|---|
| Spancast | Novel (_ℓ_ match=0) | 270,964 | 0.6761 | 0.0002 | 0.0014 | 0.0009 | 1.629 | 3.886 |
| | Short Copy (_ℓ_ match=1–2) | 105,272 | 0.6611 | 0.0002 | 0.0013 | 0.0007 | 1.718 | 4.005 |
| | Span Copy (_ℓ_ match≥3) | 198,132 | 0.6769 | 0.0002 | 0.0014 | 0.0006 | 1.790 | 3.887 |
| w/o Null-Key | Novel (_ℓ_ match=0) | 270,964 | 0.0000 | 0.4148 | 0.8615 | 0.4180 | 2.372 | 2.912 |
| | Short Copy (_ℓ_ match=1–2) | 105,272 | 0.0000 | 0.4003 | 0.8658 | 0.4028 | 2.448 | 3.026 |
| | Span Copy (_ℓ_ match≥3) | 198,132 | 0.0000 | 0.4266 | 0.8701 | 0.4289 | 2.540 | 2.774 |

**Panel C: Top-6 Spancast Prefix Heads Ranked by Null-Key Drop (_p_ ∅(Novel) − _p_ ∅(_ℓ_ match≥6))**

| Layer | Head | _p_ ∅ (Novel) | _p_ ∅ (_ℓ_ match≥6) | ∆_p_ ∅ | _p_ pos0 (Novel) | ∥**o**∥ (Novel) | ∥**o**∥ (_ℓ_ match≥6) | Copy Attn (_ℓ_ match≥6) |
|---|---|---|---|---|---|---|---|---|
| L6 | H9 | 0.7790 | 0.2180 | +0.5610 | 0.0043 | 0.459 | 2.689 | 0.0009 |
| L5 | H1 | 0.6423 | 0.0865 | +0.5559 | 0.0002 | 1.974 | 6.544 | 0.6228 |
| L5 | H11 | 0.6003 | 0.1415 | +0.4588 | 0.0001 | 1.000 | 2.748 | 0.0815 |
| L3 | H2 | 0.7570 | 0.3729 | +0.3841 | 0.0001 | 1.082 | 3.148 | 0.2984 |
| L6 | H5 | 0.5963 | 0.3028 | +0.2936 | 0.0002 | 1.188 | 2.683 | 0.0021 |
| L6 | H3 | 0.4385 | 0.1549 | +0.2836 | 0.0001 | 2.326 | 4.074 | 0.0032 |



### D.2. Grouped State Channel Geometry and Horizon Survival

Over continuous 4,096-token streams in Table 8, GSC maintains unit state RMS norm without drift while keeping the gated output **z** _t_ sparse and selective across all six layers. Learned retention gates operate on local syntactic timescales of 1 to 3.5 tokens and retain more state on repeated 3-grams than on novel tokens, complementing long-range attention. For Stage-1 prefix survival _S_ ( _k_ ) = _P_ (ˆ _y_ 1: _k_ = _y_ 1: _k_ ) in Panel B, Spancast slows decay from step four onward and widens expected chain length across both general and copy-heavy spans relative to a matched Transformer, whereas replacing GSC with SwiGLU or disabling recurrence removes most of this gain. Decoupling unit-norm state transitions in Equation (6) from unconstrained outputs in Equation (5) lets the boundary state preserve local context over long horizons without compressing channel selectivity. 

### D.3. Performance by Prefix Length and Copy Coverage

Inside the 2,048-token training horizon in Table 9 and Figure 5, the gain of GSC over the zero-recurrence ablation grows with prefix length, reaching +0.95 tokens per step between 1,024 and 2,048 tokens. Beyond 2,048 tokens, all fixed-window drafters degrade under rotary position extrapolation, whereas long-context TLI and non-parametric SuffixTree remain stable. Across copy-coverage buckets in Panels B1 and B2, Spancast surpasses Transformer and retrieval baselines everywhere, with Null-Key Attention gains widening steadily as edit reuse increases. On Qwen3-8B, target-coupled DFlash and EAGLE-2 


_Table 8._ GSC geometry and Stage-1 horizon survival on Qwen3-8B. Panel A reports per-layer retention gates **_α_**<sup>(g)_t_</sup>, gated output coordinate magnitudes _|zt,m|_, and Cross-Group Mix (Cross-Grp) relative residual ∥**z**˜_t_ − **z**_t_∥/∥**z**_t_∥, while Panel B compares Stage-1 prefix survival _S_(_k_) and expected chain length E[_L_] across five matched ablation models. Bold marks best and underline marks second best per column in Panel B.

**Panel A: Per-Layer Retention Gate _α_<sup>(g)_t_</sup>, Output Selectivity _|zt,m|_, and Cross-Group Mix Ratio**

| Layer | _α_ Min | _α_ Med. | _α_ Max | Half-Life (Max) | _α_ (Copy) | _α_ (Novel) | _|zt,m|_ Med. | _|zt,m|_ q0.99/q0.50 | _|zt,m|_ < 0.05 | Cross-Grp ∥**z**˜_t_−**z**_t_∥/∥**z**_t_∥ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 | 0.26 | 0.35 | 0.51 | 1.0 tok | 0.379 | 0.354 | 0.011 | 14.6× | 88.4% | 0.149 |
| L2 | 0.28 | 0.38 | 0.82 | 3.5 tok | 0.446 | 0.403 | 0.012 | 11.1× | 90.0% | 0.185 |
| L3 | 0.18 | 0.35 | 0.64 | 1.6 tok | 0.401 | 0.359 | 0.015 | 10.8× | 85.9% | 0.127 |
| L4 | 0.19 | 0.31 | 0.78 | 2.8 tok | 0.391 | 0.324 | 0.018 | 10.6× | 80.8% | 0.119 |
| L5 | 0.18 | 0.37 | 0.76 | 2.6 tok | 0.428 | 0.365 | 0.022 | 10.2× | 75.3% | 0.086 |
| L6 | 0.11 | 0.23 | 0.69 | 1.9 tok | 0.317 | 0.247 | 0.043 | 12.4× | 54.3% | 0.121 |

**Panel B: Stage-1 Per-Offset Prefix Survival _S_(_k_) and Expected Chain Length E[_L_] by Span Class**

| Model | _S_(1) | _S_(4) | _S_(8) | _S_(16) | _S_(24) | _S_(32) | Overall | Novel | Copy | Long (≥1,024) |
|---|---|---|---|---|---|---|---|---|---|---|
| Spancast | 0.695 | **0.387** | **0.257** | **0.179** | **0.145** | **0.113** | **8.19** | **2.61** | **15.94** | 6.31 |
| w/o Cross-Group Mix | 0.691 | 0.385 | 0.254 | 0.177 | 0.143 | 0.112 | 8.14 | 2.60 | 15.85 | **6.34** |
| w/o GSC (SwiGLU) | 0.688 | 0.375 | 0.243 | 0.168 | 0.130 | 0.100 | 7.77 | 2.53 | 15.10 | 5.98 |
| w/o State Recurrence (_α_=0) | 0.677 | 0.370 | 0.235 | 0.168 | 0.130 | 0.103 | 7.72 | 2.42 | 15.12 | 5.96 |
| Transformer | **0.699** | 0.371 | 0.233 | 0.161 | 0.121 | 0.093 | 7.58 | 2.56 | 14.60 | 5.71 |



edge out Spancast slightly on purely novel text, whereas Spancast pulls ahead once light reuse appears and opens a wide margin on copy-rich code. 

_Table 9._ Acceptance length _τ_ by prefix length and prompt 3-gram copy coverage. Panels A and B1 pool seven representative target models from 8B to 32B parameters, while Panel B2 compares Qwen3-8B against published baselines. Bold marks best and underline marks second best per row.

**Panel A: Acceptance Length by Prefix Length Pooled Across Seven Representative Target Models (Mean _τ_)**

| Prefix Tokens | Samples | Spancast | w/o Cross-Grp | w/o Null-Key | Transformer | w/o GSC | w/o Recurrence | SuffixTree | TLI | ∆(vs _α_=0) |
|---|---|---|---|---|---|---|---|---|---|---|
| <256 | 19,550 | **6.35** | **6.35** | 6.22 | 6.17 | 6.04 | 5.82 | 2.60 | 3.68 | +0.53 |
| 256–512 | 9,241 | **7.03** | 7.02 | 6.89 | 6.81 | 6.71 | 6.51 | 3.16 | 3.72 | +0.52 |
| 512–1,024 | 3,790 | **6.67** | 6.61 | 6.51 | 6.38 | 6.33 | 6.13 | 3.01 | 3.51 | +0.54 |
| 1,024–2,048 | 986 | **5.46** | 5.40 | **5.46** | 5.13 | 4.45 | 4.51 | 3.27 | 3.31 | +0.95 |
| 2,048–4,096 | 142 | 1.48 | 1.49 | 2.24 | 1.40 | 1.15 | 1.13 | 2.12 | **2.93** | +0.36 |
| ≥4,096 | 94 | 1.15 | 1.16 | 1.79 | 1.10 | 1.11 | 1.10 | 2.66 | **3.13** | +0.05 |

**Panel B1: Prompt 3-Gram Copy Coverage Pooled Across Seven Representative Target Models (Mean _τ_)**

| 3-Gram Coverage | Samples | Spancast | w/o Cross-Grp | w/o Null-Key | Transformer | w/o GSC | w/o Recurrence | SuffixTree | TLI | ∆(vs Null) |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0–0.2 (Novel) | 13,008 | **4.05** | 4.03 | 3.98 | 3.98 | 3.89 | 3.75 | 1.81 | 3.02 | +0.07 |
| 0.2–0.5 (Mixed) | 11,899 | **5.80** | 5.79 | 5.69 | 5.61 | 5.49 | 5.28 | 2.32 | 3.72 | +0.11 |
| 0.5–0.8 (Copy-Rich) | 6,503 | **9.79** | 9.76 | 9.57 | 9.41 | 9.23 | 8.89 | 3.85 | 4.40 | +0.22 |
| 0.8–1.0 (Edit-Heavy) | 2,393 | 14.51 | **14.54** | 14.19 | 13.99 | 13.70 | 13.56 | 7.93 | 4.85 | +0.31 |

**Panel B2: Qwen3-8B Prompt 3-Gram Copy Coverage Against Published Baselines (Mean _τ_)**

| 3-Gram Coverage | Samples | Spancast | w/o Null-Key | Transformer | DFlash | EAGLE-2 | EAGLE-3 | SPS | TLI | SuffixTree |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0–0.2 (Novel) | 1,844 | 3.90 | 3.84 | 3.81 | **4.14** | **4.14** | 2.07 | 3.49 | 3.23 | 1.86 |
| 0.2–0.5 (Mixed) | 1,848 | **5.59** | 5.52 | 5.49 | 5.46 | 4.69 | 2.29 | 4.09 | 3.90 | 2.32 |
| 0.5–0.8 (Copy-Rich) | 892 | **8.86** | 8.71 | 8.64 | 7.76 | 5.14 | 2.62 | 4.89 | 4.79 | 3.60 |
| 0.8–1.0 (Edit-Heavy) | 245 | **13.24** | 12.92 | 12.96 | 9.82 | 5.25 | 2.96 | 5.42 | 5.37 | 7.40 |



### D.4. Drafter Latency Scaling and Step-Time Amortization

Constant-depth drafting keeps full-tree Spancast latency nearly flat near 2 ms as the horizon expands eightfold from _K_ = 4 to _K_ = 32, whereas sequential drafters scale linearly and run more than an order of magnitude slower at _K_ = 32 in Table 10. Under CUDA Graph execution, launch overhead drops by more than four-fifths relative to eager mode, leaving Stage-2 tree branching as the main remaining cost while wider branch budgets and longer prefixes each add under a millisecond. As target model size grows in Panel C, target verification dominates end-to-end step time and amortizes this near-constant drafting overhead across all 17 targets in Figure 4. 

Figure 6 explains why parallel-tree drafting and 127-node verification stay inexpensive. Under kernel profiling at prefix length 1,024, parallel-tree Spancast runs in 2.34 ms, matching a parameter-matched Transformer while running nearly twice as fast as an 8-step serial drafter with fewer than half as many kernel launches. On the target model, memory bandwidth dominates up to 127 candidate tokens, allowing over a hundredfold increase in compute at 1.10 times isolated forward latency.




````text
(a) GSC Retention Gates & Output Selectivity Across Depth (b) Accepted Length Across Input Prefix Length
Max group  α  (half-life) Copy tokens (3-gram match) Novel tokens Beyond 2,048-token
1.00 3.5 tok 2.8 tok 2.6 tok 7 training window
0.75 1.6 tok 1.9 tok
1.0 tok 6
0.50
+0.95
0.25
5
0.00
1 2 3 4 5 6
4
Selectivity ( q 0.99/ q 0.50, left) Near-zero | zt ,  m | < 0.05 (right)
100% 3
15×
14.6 × 80% Spancast
10× 11.1 × 10.8 × 10.6 × 10.2 × 12.4 × 60% 2 w/o Null-Key Attention Transformer
w/o State Recurrence ( α  = 0)
5× TLI (long-context pretrained)
40% 1 Suf fi xTree (training-free)
0×
1 2 3 4 5 6 <256 256–512 512–1k 1k–2k 2k–4k ≥4k
Prefix Encoder Layer Depth Input Prefix Length (target tokens)
Retention Gate  α t
Mean Accepted Length  τ
| < 0.05Coords | zt m ,
Selectivity (/) q 0.500.99
````

_Figure 5._ Layerwise GSC state geometry and prefix-length scaling. (a) Top, retention gate **_α_** _t_ on copied versus novel tokens with per-layer retention half-lives. Bottom, output peak selectivity and near-zero sparsity across prefix layers. (b) Mean accepted length _τ_ over input prefix lengths on seven representative target models, marking the 2,048-token drafter training window.

_Table 10._ Drafter latency scaling, stage breakdown, and end-to-end step-time amortization. Panel A compares full-step median latency under CUDA Graph (CG) execution over horizon _K_. Panel B reports full-step stage latency alongside branch-width (_B_) and prefix-length (_c_) sweeps. Panel C reports sample-pooled end-to-end decoding step time relative to Autoregressive (AR) decoding for seven representative targets from 8B to 32B.

**Panel A: Full-Step Constant-Depth _O_(1) vs. Autoregressive _O_(_K_) Drafter Latency at _c_=1,024 (Median ms / Step)**

| Draft Horizon _K_ | Spancast Stage-0 CG | Spancast _B_=4 CG | Spancast _B_= min(16, _K_) CG | EAGLE-2 (252M) | TLI (500M CG) | SPS (600M CG) |
|---|---|---|---|---|---|---|
| _K_ = 4 | **0.715** | 1.829 | 1.827 | 4.212 | 5.613 | 7.447 |
| _K_ = 8 | **0.722** | 1.851 | 1.875 | 8.089 | 10.863 | 13.213 |
| _K_ = 12 | **0.731** | 1.886 | 1.962 | 11.954 | 16.123 | 19.691 |
| _K_ = 16 | **0.667** | 1.914 | 2.027 | 15.814 | 21.381 | 28.791 |
| _K_ = 24 | **0.767** | 1.994 | 2.156 | 23.534 | 31.890 | 43.020 |
| _K_ = 32 | **0.781** | 2.038 | 2.252 | 31.266 | 38.263 | 52.050 |

**Panel B: Full-Step Stage Breakdown (_K_=32, _B_=16, _c_=1,024), Branch Width Scaling (_B_), and Prefix Scaling (_c_)**

| Stage (CUDA Graph) | Median (ms) | Share | Branch Width (Full Step) | Median (ms) | Prefix Len (Full Step) | Median (ms) |
|---|---|---|---|---|---|---|
| Prefix Update (∆_c_=6) | 0.427 | 18.9% | Stage-0 (_B_=0) | 0.785 | _c_= 256 | 2.191 |
| Stage-0 Flat Span (_R_ 0 = 4) | 0.354 | 15.6% | _B_ = 4 | 2.038 | _c_= 512 | 2.195 |
| Stage-1 Causal Scoring (_R_ path = 2) | 0.265 | 11.7% | _B_ = 8 | 2.096 | _c_= 1,024 | 2.250 |
| Stage-2 Tree (_B_=16, two-level) | 1.218 | 53.8% | _B_ = 16 | 2.253 | _c_= 2,048 | 2.449 |
| Full Step (Standard / CG) | 12.61 / **2.253** | 100.0% | CG Speedup over Standard | **5.60**× | _c_= 4,096 | 2.630 |

**Panel C: End-to-End Target-Scale Step-Time Amortization (ms / Decode Step)**

| Target Model (Params) | AR (ms) | SuffixTree (ms) | Spancast (ms) | TLI (ms) | Spancast / AR | Net vs. SuffixTree |
|---|---|---|---|---|---|---|
| Qwen3-8B (8B) | 6.60 | 8.90 | 9.91 | 15.43 | 1.50× | +1.01 ms |
| Llama-3.1-8B (8B) | 6.12 | 8.51 | 9.82 | 14.84 | 1.60× | +1.31 ms |
| Qwen3-14B (14B) | 11.08 | 13.82 | 15.20 | 19.98 | 1.37× | +1.38 ms |
| Gemma-3-27B (27B) | 21.10 | 25.59 | 27.52 | 31.26 | 1.30× | +1.93 ms |
| Qwen2.5-32B (32B) | 24.26 | 27.47 | 30.25 | 32.44 | 1.25× | +2.78 ms |
| GLM-4-32B (32B) | 24.08 | 27.62 | 29.68 | 33.17 | 1.23× | +2.06 ms |
| Muse-Glimmer (30B) | 21.17 | 25.26 | 27.61 | 31.24 | 1.30× | +2.35 ms |



Over a 4,096-token stream, GSC holds recurrent state RMS norm at unity without drift while preserving sparse selective peaks.

### D.5. Optimal Drafter Scale for Frozen Target Models

Choosing the parameter count _Nd_ of a speculative drafter for a frozen target LLM of size _Nt_ balances acceptance length _τ_(_Nd_) against drafting latency _t_ draft(_Nd_) relative to the target verification step time _t_ verify(_Nt_). Expected inter-token latency obeys

$$
\mathrm{ITL}(N_d; N_t) = \frac{t_{\mathrm{verify}}(N_t) + t_{\mathrm{draft}}(N_d)}{\tau(N_d)}.
\tag{12}
$$






````text
(a) Drafting Kernel Attribution ( c  = 1,024 ) (b) Tree-Verification Roofline Plateau (c) State Stability and Output Sparsity
GSC State Warp FlashAttn Norm / Softmax Latency ( c  = 1,024) Achieved BF16 TFLOP/s
Null-Key / Phase GEMM / Linear Other Ops Latency ( c  = 4,096) State ‖ s t ‖RMS ≡1 Peak | zt ,  m | q 0.99 Mean ‖ z t ‖RMS
Memory-bandwidth plateau 1.0
38
Parallel TreeSpancast 774 μ s 1137 μ s 2.34 ms(600 kernels) 250 0.5
36 N 64 TFLOP/s (115 tree = 127 : 32.7 ms (1.10 ×  compute) × ) 200
Parallel TreeTransformer 619 μ s 1110 μ s 2.16 ms(616 kernels) 34 150 0.0 0 1k Stream Position (tokens)2k 3k 4k
100 10 | zt ,  m | = 0.05
32 Unconstrained
8-Step Seq.Serial AR 786 μ s 1620 μ s 1861 μ s 4.38 ms(1520 kernels) 50 5 peaks (  > 1 )
30
0 0
0 1 2 3 4 5 1 4 16 64 127 256 512 10 −3 10 −2 10 −1 1 4
Drafting Step Time (ms) Candidate Tree Budget  N tree (tokens) Gated Output Magnitude | zt ,  m | (log scale)
Magnitude / Norm
Qwen3-8B Eager Latency (ms)
Achieved Compute (BF16 TFLOP/s)
Share (%)
````

_Figure 6._ Kernel attribution, target tree-verification roofline, and recurrent state stability. (a) Drafting step breakdown by kernel family at prefix length _c_ = 1 _,_ 024. (b) Qwen3-8B eager forward latency and achieved compute across tree budgets _N_ tree from 1 to 512, illustrating the memory-bandwidth plateau up to 127 candidate nodes. (c) Recurrent state RMS norm and selective output peaks over a 4,096-token stream (top) alongside the log-scale distribution of output coordinate magnitudes _|zt,m|_ (bottom).

Differentiating ln ITL(_Nd_; _Nt_) with respect to ln _Nd_ and setting the derivative to zero gives the exact first-order optimality condition for the latency-minimizing drafter scale _N_<sup>*</sup>_d_(_Nt_),

$$
\frac{\partial \ln \tau(N_d)}{\partial \ln N_d} = \frac{t_{\mathrm{draft}}(N_d)}{t_{\mathrm{verify}}(N_t) + t_{\mathrm{draft}}(N_d)} \cdot \frac{\partial \ln t_{\mathrm{draft}}(N_d)}{\partial \ln N_d}.
\tag{13}
$$



In Equation (13), the optimal drafter scale occurs where the marginal elasticity of acceptance length equals the latency share of the drafter times the latency elasticity of the drafter. As the frozen target model grows larger, _t_ verify( _Nt_ ) increases and lowers the drafter latency share, shifting _Nd_<sup>_∗_(</sup><sup>_Nt_) smoothly upward.</sup> 

To ground Equation (13) empirically, drafting latency across seven Spancast scales from 14M to 687M parameters follows an affine launch-overhead plus memory-bandwidth law,

$$
t_{\mathrm{draft}}(N_d) = t_0 + c_1 N_d, \quad t_0 = 1.963\ \mathrm{ms}, \quad c_1 = 3.225\ \mu\mathrm{s/M}, \quad R^2 = 0.972.
\tag{14}
$$



Shrinking the drafter below 50M parameters hits the fixed roughly 2 ms launch floor, saving negligible time while surrendering acceptance length. Across compute-optimal Spancast checkpoints from 15M to 100M parameters, acceptance length follows the saturating power law _τ_ ( _Nd_ ) = _τ∞ − Aτ Nd_<sup>_−βτ_</sup> fitted in Table 11, where plain-text cross-family drafting imposes a finite agreement ceiling _τ∞_ with sensitivity bounds plotted in Figure 7. 

Every target scale exhibits a wide, shallow ITL basin around _Nd_<sup>_∗_(</sup><sup>_Nt_) in Table 11 and Figure 7.One 98.6M drafter stays near</sup> the single-stream optimum across the 3B–32B evaluation range at a fraction of the training compute of larger drafters, while dedicated drafters above 500M parameters pay off primarily on dense 70B–235B targets with much heavier verification steps. 

_Table 11._ Derived latency-optimal Spancast drafter scale _Nd_<sup>_∗_versus frozen target size</sup><sup>_Nt_, combining Equation (14) with Chinchilla 20:1</sup> acceptance scaling ( _βτ_ = 0.386, _τ∞_ = 9.5). The final column reports the quadratic training compute multiplier ( _Nd_<sup>_∗/_98</sup><sup>_._6)2relative to</sup> the 98.6M drafter. 

| Frozen Target _Nt_ | Verification Source | _t_ verify (ms) | Optimal _N_<sup>*</sup>_d_ | +2% ITL Band | Optimal ITL | 98.6M Gap | 500M Gap | Train FLOPs vs. 98.6M |
|---|---|---|---|---|---|---|---|---|
| 3B | Measured (SmolLM3-3B) | 4.8 | 157M | 81M to 289M | 0.90 ms | **+1.0%** | +8.2% | 2.5× |
| 8B | Measured (Qwen3-8B) | 8.9 | 216M | 106M to 415M | 1.41 ms | **+2.4%** | +3.5% | 4.8× |
| 14B | Measured (Qwen3-14B) | 13.8 | 279M | 130M to 553M | 2.00 ms | +3.7% | +1.4% | 8.0× |
| 32B | Measured (Qwen2.5-32B) | 27.5 | 428M | 184M to 901M | 3.62 ms | +5.9% | +0.1% | 18.8× |
| 70B | Bandwidth-scaled (70B dense) | 58.0 | 700M | 272M to 1.58B | 7.16 ms | +8.4% | +0.3% | 50.3× |
| 235B | Bandwidth-scaled (235B dense) | 180.0 | 1.52B | 494M to 2.60B | 21.01 ms | +11.8% | +2.0% | 238× |



### D.6. Downstream Tree Decoding Across Sequence Backbones

Spancast ranks first on all 18 downstream tree-decoding benchmarks in Table 12, widening its lead over recurrent backbones on edit-heavy suites such as CanItEdit and ClassEval while preserving its margin over the matched Transformer in end-to-end decoding.




````text
(a) Measured Drafter Latency Law (b) End-to-End ITL Sensitivity by Target Scale (c) Optimal Drafter Size vs. Target Scale
17.5 3B tar8B target (get ( tt verifyverify = 8.9= 4.8 ms ms)) 2B Within +2% of optimal ITLCeiling sensitivity ( τ ∞ ∈[9.0, 11.5])
4.0 Launch-boundfloor (<50M) 15.0 14B target ( 32B target ( t t verify verify  = 13.8  = 27.5  ms)  ms) 1B Optimal Optimal  NNdd ** (( NNtt )) (measured targets)(Bandwidth-scaled)
70B dense ( t verify = 58 ms)
3.5 12.5 235B dense ( t verify = 180 ms) 500M
3.0 10.0 250M
7.5
2.5 100M Deployed Spancast (98.6M)
5.0
2.01.5 Deployed 98.6M(2.30 ms) t Spancast CG (Spancast CG (Spancast CG (0 +  c 1 N d : 1.963 + 3.225 BBB  = 16 = 8 = 4)) )  μ s/M ⋅ N d  ( R 2 = 0.972) 2.50.0 Spancast 98.6M (Pareto knee)+1.0% to +2.4% on 3B–8B(beats 500M at 25.7× less compute) 50M25M Evaluated 3B–32B 17-model range
0 100 200 300 400 500 600 700 15M 49M 100M 250M 500M 1B 3B 8B 14B 32B 70B 235B 405B
Drafter Total Parameters  Nd  (M) Drafter Total Parameters  Nd  (log scale) Frozen Target LLM Parameters  Nt  (log scale)
 (%) d  (log scale) d
CUDA Graph Latency  (ms) t draft *ITL Overhead vs. Optimal  N *Optimal Drafter Scale  N
````

_Figure 7._ Optimal Spancast drafter scale versus frozen target size. (a) Drafting step latency across seven drafter scales and the affine fit in Equation (14). (b) Relative ITL overhead across target sizes from 3B to 235B parameters under compute-optimal acceptance scaling, showing that one 98.6M drafter stays near the single-stream optimum through 32B targets. (c) Continuous optimal drafter scale _Nd_<sup>_∗_(</sup><sup>_Nt_)</sup> up to 405B parameters with ceiling sensitivity and the +2% ITL band.

_Table 12._ Downstream tree decoding acceptance length _τ_ on Qwen3-8B across the six matched backbones from Table 4. Panel A pairs validation metrics with downstream domain and end-to-end averages, and Panel B reports per-benchmark _τ_. Bold marks best and underline marks second best per column in Panel A or per row in Panel B.

**Panel A: Validation Metrics (Table 4) vs. Downstream Tree Decoding _τ_**

| Backbone | Params | Val NLL ↓ | Val Tree ↑ | In-Domain (4) | Coding (11) | General QA (3) | 18-Bench Mean _τ_ ↑ | End-to-End _τ_ |
|---|---|---|---|---|---|---|---|---|
| Spancast | 98.6M | 1.30 | **8.70** | **4.96** | **8.55** | **3.55** | **6.92** | 6.98 |
| Transformer | 99.8M | 1.29 | 8.30 | 4.86 | 8.32 | 3.49 | 6.75 | 6.81 |
| RWKV-7 | 99.3M | **1.28** | 8.56 | 4.75 | 8.18 | 3.44 | 6.63 | – |
| Mamba-2 | 99.1M | **1.28** | 8.36 | 4.57 | 7.61 | 3.31 | 6.22 | – |
| GLA | 98.8M | 1.36 | 7.82 | 4.46 | 7.49 | 3.25 | 6.11 | – |
| RetNet | 99.1M | 1.40 | 7.60 | 4.29 | 7.06 | 3.13 | 5.79 | – |

**Panel B: Per-Benchmark Downstream Acceptance Length _τ_ (Qwen3-8B)**

| Domain | Benchmark | Samples | Spancast | Transformer | RWKV-7 | Mamba-2 | GLA | RetNet |
|---|---|---|---|---|---|---|---|---|
| In-Domain | Edits | 311 | **5.91** | 5.90 | 5.75 | 5.58 | 5.44 | 5.18 |
| In-Domain | Synth | 260 | **5.90** | 5.65 | 5.61 | 5.31 | 5.22 | 4.99 |
| In-Domain | Agent | 85 | **4.78** | 4.70 | 4.47 | 4.33 | 4.19 | 4.12 |
| In-Domain | QA | 467 | **3.25** | 3.21 | 3.18 | 3.07 | 2.99 | 2.89 |
| Coding | CanItEdit | 210 | **12.05** | 11.84 | 11.21 | 10.96 | 10.37 | 9.73 |
| Coding | ClassEval | 100 | **8.35** | 8.00 | 7.68 | 7.40 | 7.12 | 6.67 |
| Coding | HumanEval+ | 164 | **9.46** | 9.42 | 8.78 | 8.43 | 8.38 | 7.41 |
| Coding | MBPP+ | 378 | **7.61** | 7.39 | 7.51 | 6.89 | 6.78 | 6.35 |
| Coding | LiveCode | 175 | **6.46** | 6.42 | 6.33 | 5.91 | 5.78 | 5.55 |
| Coding | MultiPL-E C++ | 161 | **7.50** | 7.00 | 7.08 | 6.41 | 6.34 | 5.98 |
| Coding | MultiPL-E Rust | 156 | **9.64** | 9.37 | 9.15 | 8.43 | 8.52 | 8.28 |
| Coding | MultiPL-E Java | 158 | **9.25** | 8.82 | 8.75 | 7.99 | 7.86 | 7.55 |
| Coding | MultiPL-E Go | 154 | **7.71** | 7.56 | 7.65 | 6.96 | 6.91 | 6.55 |
| Coding | MultiPL-E TS | 159 | **9.14** | 8.99 | 9.01 | 8.22 | 8.10 | 7.76 |
| Coding | MultiPL-E Bash | 158 | **6.90** | 6.70 | 6.86 | 6.14 | 6.20 | 5.87 |
| Coding | InfiBench | 234 | **4.16** | 4.05 | 3.97 | 3.81 | 3.73 | 3.61 |
| General QA | StackEval | 1,419 | **3.55** | 3.50 | 3.45 | 3.34 | 3.29 | 3.17 |
| General QA | MT-Bench | 80 | **2.94** | 2.91 | 2.91 | 2.78 | 2.73 | 2.63 |




Fixed-size recurrent states blur exact long-range prefix alignment across edits, while stateless Transformers lack local recurrent continuity. Combining GSC with Null-Key Attention resolves both limitations across every dataset.

Spancast leads every competing backbone on both all-domain and non-edit accepted tree length across all three parameter tiers in Figure 8. The architectural advantage is especially pronounced in the compact regime, where 15M Spancast opens a 1.40-token lead over every matched baseline and surpasses 49M GLA at under a third of the parameters, while 49M Spancast surpasses both 100M GLA and 100M RetNet at half the scale. Scaling to 100M preserves a consistent margin across every validation curve. 



````text
Spancast Transformer RWKV-7 Mamba-2 GLA RetNet
(a) 15M Scale (10k Steps, 20:1) (b) 49M Scale (30k Steps, 20:1) (c) 100M Scale (72k Steps, 24:1)
8
6 8
5 6
6
4
4
3 Spancast (6.55) Spancast (7.86) 4 Spancast (8.70)
Transformer (5.15) Transformer (7.42) Transformer (8.30)
2 RWKV-7 (5.01) RWKV-7 (7.64) RWKV-7 (8.56)
Mamba-2 (5.09)GLA (3.71) 2 Mamba-2 GLA (6.48)(7.49) 2 Mamba-2 (8.36) GLA (7.82)
1 RetNet (4.94) RetNet (6.77) RetNet (7.60)
0 2k 4k 6k 8k 10k 0 5k 10k 15k 20k 25k 30k 0 18k 36k 54k 72k
5
6
4 5 6
3 4
4
Spancast (5.20) 3 Spancast (6.65) Spancast (7.61)
2 Transformer (4.29) Transformer (6.17) Transformer (7.13)
RWKV-7 (4.19) RWKV-7 (6.30) RWKV-7 (7.34)
Mamba-2 (4.24)GLA (3.29) 2 Mamba-2 (6.12) GLA (5.44) 2 MambaGLA (6.60)-2 (7.13)
1 RetNet (3.68) 1 RetNet (5.44) RetNet (6.38)
0 2k 4k 6k 8k 10k 0 5k 10k 15k 20k 25k 30k 0 18k 36k 54k 72k
6.00 Spancast (4.52) Spancast (4.16) Spancast (3.95)
Transformer (4.71) Transformer (4.19) Transformer (3.99)
5.75 RWKV-7 (4.72) Mamba-2 (4.68) 5.5 RWKV-7 (4.18) Mamba-2 (4.15) 5.5 RWKV-7 (3.95) Mamba-2 (3.91)
GLA (4.92) GLA (4.37) GLA (4.11)
5.50 RetNet (4.79) RetNet (4.33) RetNet (4.13)
5.0
5.25 5.0
5.00 4.5
4.5
4.75
4.0
4.50
0 2k 4k 6k 8k 10k 0 5k 10k 15k 20k 25k 30k 0 18k 36k 54k 72k
Training Step Training Step Training Step
All-Domain Expected Tree Length () ↑
Non-Edit Expected Tree Length () ↑
Stage-0 Block NLL () ↓
````

_Figure 8._ Controlled multi-scale architecture scaling across 15M, 49M, and 100M parameter budgets trained for 10k, 30k, and 72k steps under identical data, single-cosine schedules, and shared parallel decoding heads. Rows compare all-domain expected accepted tree length, non-edit expected accepted tree length, and Stage-0 parallel block NLL across Spancast, Transformer, RWKV-7, Mamba-2, GLA, and RetNet.

## E. Per-Benchmark Evaluation Results

Figure 9 summarizes zero-shot Spancast acceptance lengths across all 17 target models and 18 benchmarks, followed by per-model baseline comparisons in Tables 13 to 29 and ablation matrices in Tables 30 to 33. Throughout Tables 13 to 33, every cell reports mean accepted tokens per step _τ_ with ITL in ms/tok in parentheses, bold marks the best _τ_ per row, and underline marks second best where shown. 

Spancast sustains a heavy upper acceptance tail on the 11 coding benchmarks in Figure 10, reaching a median of 8.0 and a 90th percentile of 12.8 while accelerating over half of all samples by at least threefold over autoregressive decoding. 




````text
Zero-Shot Spancast Accepted Length  τ  Across All 17 Target Models (15 Families) and 18 Benchmarks
In-Domain (4) Coding Core (5) MultiPL-E (6) General QA (3) All 18
SmolLM3-3B 9.0 7.9 6.6 4.5 12.7 10.7 12.3 9.4 6.7 7.1 10.5 10.4 7.4 9.7 7.0 5.9 5.4 3.8 8.2
Phi-4-mini 9.2 6.8 5.7 4.1 12.7 10.5 13.8 10.3 6.2 7.2 9.4 11.0 6.9 7.8 5.9 5.1 4.6 3.4 7.8 16
Falcon3-7B 9.0 8.3 5.3 4.1 16.0 11.0 13.1 10.8 7.8 9.4 8.1 10.4 8.0 8.8 5.6 5.3 4.5 3.8 8.3
OLMo-2-7B 5.2 6.2 4.5 3.5 10.9 8.8 10.1 8.2 5.4 6.7 10.5 8.3 8.1 9.3 5.4 4.2 3.6 3.3 6.8 14
EXAONE-3.5-7.8B 5.2 6.4 5.1 3.5 11.0 8.8 8.6 7.6 6.2 6.3 8.2 7.9 6.4 8.9 6.4 4.7 4.0 3.5 6.6
Qwen3-8B 6.1 6.0 4.0 3.2 12.3 8.5 10.2 7.8 6.3 7.4 9.7 9.3 7.8 9.3 7.0 4.3 3.5 3.0 7.0
12
Llama-3.1-8B 7.9 7.8 5.8 4.4 11.8 10.3 9.7 9.1 6.5 7.2 9.9 9.3 7.2 7.7 6.5 5.3 4.8 3.7 7.5
OpenCoder-8B 10.8 7.6 6.6 5.0 6.5 10.5 13.1 8.4 9.0 9.8 10.6 11.4 7.5 8.9 7.5 4.7 4.2 4.5 8.1
Granite-3.3-8B 7.6 7.4 5.3 4.0 16.4 11.6 11.7 9.3 7.5 7.4 11.3 11.2 7.4 10.4 5.3 4.8 4.0 3.6 8.1 10
InternLM3-8B 4.6 6.3 5.7 3.6 10.1 7.3 8.6 7.4 7.3 5.9 7.6 7.4 6.3 6.9 5.1 4.5 3.8 3.3 6.2
Yi-1.5-9B 11.3 8.5 6.9 4.3 15.8 12.0 14.8 10.8 7.8 11.4 8.5 13.3 10.1 8.7 7.9 5.0 4.3 3.7 9.2
8
Qwen3-14B 7.3 6.0 4.1 3.1 12.7 8.6 11.2 7.5 6.0 7.9 9.6 9.8 8.7 9.0 6.7 4.4 3.4 3.1 7.2
StarCoder2-15B 11.3 9.4 6.5 6.5 11.9 14.9 14.2 10.1 7.8 9.0 8.5 10.5 9.2 8.3 5.2 6.6 6.2 6.2 9.0
6
Gemma-3-27B 8.0 8.5 5.1 3.4 16.1 15.2 16.4 10.9 13.8 14.7 12.5 15.6 12.6 13.6 7.9 4.6 3.5 3.2 10.3
Muse-Glimmer 12.9 4.6 7.1 3.6 13.4 8.4 11.1 6.0 3.5 9.9 9.9 12.3 9.9 8.9 6.5 3.7 2.7 2.7 7.6
Qwen2.5-32B 6.4 6.1 5.4 3.6 13.1 8.9 9.6 7.2 6.4 6.5 8.4 9.8 6.0 7.8 6.5 4.7 4.1 3.3 6.9 4
GLM-4-32B 6.7 5.7 5.1 3.6 12.5 10.4 12.6 7.8 5.8 12.0 10.5 12.5 6.9 10.0 7.1 4.6 4.0 3.1 7.8
17-Model Mean 8.1 7.0 5.6 4.0 12.7 10.4 11.8 8.7 7.0 8.6 9.6 10.6 8.0 9.1 6.4 4.9 4.2 3.6 7.8
Edits Synth Agent QA CanItEdit ClassEvalHumanEv+ MBPP+ LiveCode C++ Rust Java Go TS Bash InfiBench StackEv MT-Bench Mean
Mean Accepted Tokens per Step () τ
````

_Figure 9._ Zero-shot acceptance length _τ_ of Spancast across all 17 target models and 18 benchmarks. Horizontal rules separate 3B to 9B targets, 14B to 32B targets, and the 17-model mean, while vertical rules group In-Domain, Coding, MultiPL-E, General QA, and the benchmark mean.



````text
Spancast (98.6M) EAGLE-2 (252M)* SuffixTree (0) SAM Decoding (0)
DFlash (1.05B)* TLI (500M) EAGLE-3 (400M)* Lookahead (0) (c) End-to-End Latency CDF (18 Benchmarks)
(a) Coding Tail Survival (11 Benchmarks) (b) Domain-Stratified Distributions 6× 4× 3× Speedup over Qwen3-8B AR2× 1×
100 Cod P50/P90 (QA P50) 100
80 84% Spancast (98.6M) DFlash (1.05B)* 8.0 / 12.8 (3.4) 7.6 / 10.8 (3.6) 80 ≥3 ×  fasterzone
EAGLE-2 (252M)* 5.2 / 5.6 (4.0)
60 60
50% TLI (500M) 4.8 / 5.5 (3.0)
53%
40 SuffixTree (0) 2.9 / 5.4 (1.9) 40
EAGLE-3 (400M)* 2.5 / 3.1 (2.0)
20 13% SAM Decoding (0) 2.8 / 4.9 (1.7) 20 AR P50
6.54 ms
Lookahead (0) 2.3 / 3.1 (2.0)
0 0
1 4 6 8 12 16 2 6 10 14 1 2 3 4 5 6 7
Sample Accepted Length  τ  (tokens/step) Accepted Length  τ  (IQR bar, median, P90) End-to-End Latency (ms/token)
Coding (11) In-Domain (4) General QA (3)
*Target-coupled methods require target hidden states or per-model training.
Coding Samples with  (%)≥ τ
All-18 Samples Faster Than Latency (%)
````

_Figure 10._ Sample-level acceptance and latency distributions across eight speculative decoders on Qwen3-8B. (a) Coding tail survival complementary cumulative distribution function (CCDF) showing the fraction of samples exceeding acceptance length _τ_. (b) Domain-stratified interquartile bars, medians, and 90th percentiles across Coding, In-Domain, and General QA suites. (c) End-to-end decoding latency cumulative distribution function (CDF) and speedup relative to median autoregressive latency.


_Table 13._ Per-benchmark results on Qwen3-8B. 

|**Category**|**Benchmark**|**Autoregressive**|**SPS**|**TLI**|**DFlash**|**EAGLE-3**|**SuffixTree**|**SAM**|**Lookup**|**Lookahead**|**REST**|**Medusa**|**EAGLE-2**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (6.56)|3.98 (4.37)|3.80 (4.07)|4.94 (1.79)|2.30 (3.83)|3.17 (3.28)|2.92 (3.49)|2.26 (3.94)|2.45 (4.10)|1.46 (6.46)|2.35 (5.33)|4.57 (3.51)|**6.06**(1.85)|
|In-Domain|Synth|1.00 (6.65)|4.19 (4.17)|3.92 (4.03)|5.27 (1.66)|2.34 (3.73)|2.18 (4.35)|2.12 (4.38)|1.43 (5.51)|2.10 (4.74)|1.78 (5.55)|3.01 (4.34)|5.01 (3.31)|**6.02**(1.93)|
||Agent|1.00 (7.13)|3.91 (4.79)|3.56 (4.36)|**4.77**(1.94)|2.34 (4.05)|2.32 (4.48)|2.21 (4.77)|1.59 (5.74)|2.19 (4.99)|1.75 (6.15)|2.74 (4.96)|4.43 (3.94)|4.04 (3.65)|
||QA|1.00 (6.66)|3.34 (5.45)|3.07 (5.00)|3.58 (2.60)|2.01 (4.68)|1.77 (5.22)|1.67 (5.55)|1.31 (6.19)|1.92 (5.25)|1.36 (7.02)|2.12 (6.09)|**3.77**(4.34)|3.23 (3.58)|
||CanItEdit|1.00 (6.83)|5.40 (3.04)|5.41 (2.75)|9.72 (0.83)|2.89 (3.09)|6.93 (1.34)|5.84 (1.55)|4.36 (1.84)|3.32 (2.99)|1.64 (6.10)|2.95 (4.44)|5.29 (3.13)|**12.31**(1.01)|
||ClassEval|1.00 (6.86)|4.84 (3.47)|4.66 (3.29)|7.67 (1.14)|2.73 (3.25)|3.43 (2.76)|3.19 (2.91)|2.34 (3.52)|2.72 (3.79)|1.55 (6.19)|2.89 (4.35)|5.26 (3.10)|**8.46**(1.20)|
||HumanEval+|1.00 (6.51)|4.90 (3.62)|4.79 (3.29)|9.12 (1.00)|2.74 (3.07)|3.80 (2.72)|3.56 (2.76)|2.03 (4.07)|2.38 (4.17)|2.00 (4.78)|3.33 (3.78)|5.40 (3.01)|**10.17**(1.13)|
||MBPP+|1.00 (6.45)|4.64 (3.63)|4.52 (3.39)|6.68 (1.26)|2.42 (3.45)|2.53 (3.58)|2.48 (3.61)|1.39 (5.49)|1.98 (4.94)|2.12 (4.33)|3.52 (3.53)|5.39 (2.96)|**7.78**(1.37)|
||LiveCode|1.00 (6.87)|4.49 (3.81)|4.09 (3.76)|**6.92**(1.21)|2.34 (3.37)|2.27 (3.77)|2.31 (3.58)|1.53 (4.38)|1.87 (4.88)|2.02 (5.45)|3.14 (4.22)|4.94 (3.35)|6.29 (1.61)|
|Coding|MultiPL-E C++|1.00 (6.44)|4.81 (3.53)|4.68 (3.47)|7.16 (1.21)|2.47 (3.40)|2.69 (3.34)|2.58 (3.64)|1.66 (4.72)|2.22 (4.55)|1.66 (5.64)|2.91 (4.26)|5.08 (3.17)|**7.43**(1.36)|
||MultiPL-E Rust|1.00 (6.40)|5.18 (3.30)|5.08 (3.07)|8.54 (1.01)|2.49 (3.48)|3.69 (2.68)|3.51 (2.72)|2.46 (3.46)|2.61 (3.97)|1.57 (5.99)|2.69 (4.57)|5.23 (3.06)|**9.72**(1.12)|
||MultiPL-E Java|1.00 (6.59)|5.12 (3.24)|5.05 (2.93)|8.80 (0.98)|2.55 (3.40)|3.53 (2.52)|3.29 (2.79)|2.18 (3.79)|2.64 (3.92)|1.52 (6.03)|2.70 (4.59)|5.42 (3.01)|**9.29**(1.09)|
||MultiPL-E Go|1.00 (6.45)|4.97 (3.49)|5.04 (3.01)|6.92 (1.28)|2.42 (3.55)|2.77 (3.44)|2.63 (3.62)|1.90 (4.29)|2.43 (4.09)|1.56 (6.05)|2.80 (4.39)|5.08 (3.15)|**7.84**(1.41)|
||MultiPL-E TS|1.00 (6.48)|5.07 (3.47)|4.88 (3.20)|**9.26**(0.98)|2.87 (3.03)|3.39 (2.79)|3.17 (2.97)|2.13 (4.00)|2.48 (4.10)|1.61 (5.62)|2.90 (4.24)|5.25 (3.05)|**9.26**(1.21)|
||MultiPL-E Bash|1.00 (6.53)|4.77 (3.46)|4.94 (3.05)|6.21 (1.37)|2.34 (3.73)|2.98 (3.12)|2.82 (3.30)|2.09 (3.90)|2.49 (3.97)|1.44 (6.35)|2.57 (4.83)|4.85 (3.31)|**6.96**(1.51)|
||InfiBench|1.00 (6.57)|3.56 (5.00)|3.36 (4.90)|4.22 (2.21)|2.16 (4.19)|2.25 (4.71)|2.03 (5.02)|1.63 (5.63)|2.06 (5.00)|1.39 (6.56)|2.24 (5.64)|4.23 (3.95)|**4.30**(2.90)|
|General QA|StackEval|1.00 (6.56)|3.29 (5.04)|3.02 (5.27)|3.74 (2.33)|2.07 (4.36)|1.92 (4.71)|1.78 (5.16)|1.44 (5.54)|2.08 (4.95)|1.32 (7.16)|2.10 (5.96)|**4.03**(4.05)|3.54 (2.89)|
||MT-Bench|1.00 (6.38)|3.51 (5.24)|3.09 (5.23)|**4.17**(2.56)|2.11 (4.11)|1.60 (5.73)|1.51 (6.02)|1.19 (6.42)|1.78 (5.44)|1.33 (6.91)|2.08 (6.34)|3.63 (4.60)|3.01 (3.42)|



_Table 14._ Per-benchmark results on Llama-3.1-8B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (6.19)|4.18 (3.52)|3.97 (2.47)|3.54 (2.69)|2.69 (3.13)|2.65 (3.82)|1.51 (5.96)|**7.87**(1.38)|
|In-Domain|Synth|1.00 (6.20)|4.25 (3.50)|2.48 (3.52)|2.35 (3.67)|1.55 (4.80)|2.16 (4.63)|1.82 (5.11)|**7.75**(1.37)|
||Agent|1.00 (6.26)|4.13 (3.46)|3.14 (2.93)|2.85 (3.16)|2.05 (3.93)|2.40 (4.24)|1.80 (5.14)|**5.81**(3.06)|
||QA|1.00 (6.08)|3.33 (4.53)|2.14 (4.60)|2.00 (4.26)|1.48 (5.14)|2.01 (4.84)|1.47 (5.94)|**4.37**(2.57)|
||CanItEdit|1.00 (6.11)|5.16 (2.86)|6.19 (1.46)|5.16 (1.72)|3.89 (2.00)|3.23 (3.11)|1.66 (5.70)|**11.82**(1.07)|
||ClassEval|1.00 (6.15)|4.93 (3.09)|4.08 (2.15)|3.70 (2.34)|2.66 (2.79)|2.90 (3.50)|1.55 (5.81)|**10.26**(1.14)|
||HumanEval+|1.00 (6.09)|4.66 (3.28)|3.16 (3.01)|2.92 (3.08)|1.73 (4.75)|2.19 (4.62)|2.08 (4.46)|**9.72**(1.20)|
||MBPP+|1.00 (6.16)|4.40 (3.41)|2.64 (3.44)|2.58 (3.30)|1.39 (5.35)|1.97 (5.02)|2.14 (4.13)|**9.07**(1.20)|
||LiveCode|1.00 (6.22)|4.27 (3.56)|2.29 (3.68)|2.32 (3.55)|1.36 (4.99)|1.85 (5.13)|2.16 (4.19)|**6.51**(1.54)|
|Coding|MultiPL-E C++|1.00 (6.04)|4.60 (3.23)|2.40 (3.51)|2.30 (3.66)|1.47 (4.96)|2.10 (4.59)|1.83 (4.77)|**7.20**(1.38)|
||MultiPL-E Rust|1.00 (6.06)|4.86 (3.24)|3.63 (2.35)|3.38 (2.54)|2.33 (3.21)|2.58 (3.74)|1.59 (5.44)|**9.88**(1.04)|
||MultiPL-E Java|1.00 (6.19)|4.99 (3.04)|3.36 (2.54)|3.12 (2.76)|2.02 (3.67)|2.48 (4.68)|1.57 (5.61)|**9.26**(1.12)|
||MultiPL-E Go|1.00 (6.19)|4.81 (3.15)|2.52 (3.34)|2.37 (3.51)|1.76 (4.15)|2.34 (4.19)|1.54 (5.65)|**7.24**(1.36)|
||MultiPL-E TS|1.00 (6.18)|4.53 (3.37)|2.51 (3.42)|2.36 (3.66)|1.62 (4.70)|2.19 (4.49)|1.69 (5.15)|**7.74**(1.34)|
||MultiPL-E Bash|1.00 (6.19)|4.56 (3.30)|2.65 (3.15)|2.46 (3.40)|1.81 (4.94)|2.31 (4.19)|1.43 (5.94)|**6.55**(1.51)|
||InfiBench|1.00 (6.24)|3.75 (3.90)|2.50 (3.88)|2.28 (3.98)|1.71 (4.75)|2.11 (4.77)|1.50 (6.02)|**5.29**(2.14)|
|General QA|StackEval|1.00 (6.07)|3.53 (4.16)|2.28 (3.74)|2.10 (4.06)|1.59 (4.68)|2.11 (4.68)|1.45 (5.95)|**4.78**(2.14)|
||MT-Bench|1.00 (6.19)|3.28 (4.69)|1.79 (4.83)|1.66 (5.15)|1.29 (5.72)|1.84 (5.29)|1.40 (6.25)|**3.72**(2.98)|



_Table 15._ Per-benchmark results on Qwen3-14B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (10.93)|4.05 (4.96)|3.94 (4.84)|3.49 (5.07)|2.70 (5.80)|2.60 (6.23)|1.50 (9.92)|**7.28**(2.58)|
|In-Domain|Synth|1.00 (11.05)|3.97 (5.16)|2.17 (6.60)|2.10 (7.21)|1.42 (8.94)|2.09 (7.62)|1.79 (8.61)|**6.02**(2.81)|
||Agent|1.00 (11.60)|3.53 (5.81)|2.24 (7.58)|2.13 (7.56)|1.55 (9.34)|2.11 (7.85)|1.74 (9.44)|**4.07**(4.95)|
||QA|1.00 (11.17)|3.02 (6.65)|1.71 (8.37)|1.62 (9.08)|1.26 (10.90)|1.85 (8.70)|1.36 (11.21)|**3.14**(5.55)|
||CanItEdit|1.00 (11.35)|5.48 (3.72)|7.28 (2.05)|6.08 (2.38)|4.53 (2.91)|3.37 (4.52)|1.66 (9.22)|**12.65**(1.54)|
||ClassEval|1.00 (11.34)|4.71 (4.32)|3.36 (4.24)|3.09 (4.70)|2.31 (5.59)|2.69 (5.79)|1.57 (9.16)|**8.62**(1.95)|
||HumanEval+|1.00 (10.95)|5.01 (4.20)|4.30 (3.69)|4.01 (3.80)|2.39 (5.63)|2.54 (6.03)|1.97 (7.79)|**11.24**(1.63)|
||MBPP+|1.00 (10.64)|4.55 (4.48)|2.56 (5.49)|2.53 (5.88)|1.38 (9.09)|1.96 (7.67)|2.16 (6.64)|**7.50**(2.21)|
||LiveCode|1.00 (11.19)|4.06 (5.18)|2.20 (6.32)|2.22 (5.84)|1.37 (8.80)|1.87 (8.02)|1.95 (8.31)|**5.97**(2.70)|
|Coding|MultiPL-E C++|1.00 (10.82)|4.81 (4.26)|2.80 (5.17)|2.66 (5.48)|1.73 (7.31)|2.22 (6.75)|1.64 (8.72)|**7.86**(2.17)|
||MultiPL-E Rust|1.00 (10.90)|5.22 (4.10)|3.76 (3.86)|3.52 (4.28)|2.50 (5.40)|2.61 (5.80)|1.56 (8.92)|**9.64**(1.69)|
||MultiPL-E Java|1.00 (10.99)|5.16 (4.05)|3.67 (3.74)|3.38 (4.06)|2.25 (5.47)|2.65 (5.64)|1.51 (9.28)|**9.75**(1.63)|
||MultiPL-E Go|1.00 (10.82)|5.16 (4.01)|3.09 (4.87)|2.96 (5.14)|2.11 (6.27)|2.51 (6.82)|1.54 (8.98)|**8.69**(2.04)|
||MultiPL-E TS|1.00 (10.87)|5.05 (3.88)|3.31 (4.49)|3.10 (4.80)|2.13 (6.15)|2.41 (6.23)|1.59 (8.73)|**8.97**(1.86)|
||MultiPL-E Bash|1.00 (10.90)|4.90 (4.19)|2.97 (4.84)|2.73 (5.32)|2.04 (6.16)|2.42 (6.22)|1.43 (9.70)|**6.74**(2.46)|
||InfiBench|1.00 (11.18)|3.42 (6.41)|2.40 (7.59)|2.13 (7.97)|1.70 (9.10)|2.08 (7.83)|1.38 (10.09)|**4.44**(4.81)|
|General QA|StackEval|1.00 (11.07)|2.94 (6.98)|1.84 (7.56)|1.70 (8.21)|1.37 (9.34)|2.01 (7.58)|1.33 (10.65)|**3.38**(4.61)|
||MT-Bench|1.00 (10.82)|**3.14**(6.97)|1.64 (8.77)|1.52 (9.32)|1.21 (10.18)|1.76 (8.56)|1.34 (10.80)|3.07 (5.44)|




_Table 16._ Per-benchmark results on Qwen2.5-32B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (24.01)|3.97 (8.49)|3.11 (10.18)|2.85 (10.87)|2.16 (13.47)|2.44 (12.55)|1.48 (19.21)|**6.42**(5.47)|
|In-Domain|Synth|1.00 (24.08)|4.05 (8.07)|2.17 (13.00)|2.10 (13.63)|1.39 (18.58)|2.01 (14.85)|1.81 (16.06)|**6.11**(5.37)|
||Agent|1.00 (25.66)|4.21 (8.06)|2.76 (11.70)|2.55 (12.20)|1.88 (15.25)|2.32 (13.59)|1.78 (17.59)|**5.41**(10.46)|
||QA|1.00 (24.26)|3.38 (9.76)|1.81 (15.78)|1.72 (16.57)|1.29 (20.36)|1.83 (16.36)|1.45 (19.69)|**3.64**(9.54)|
||CanItEdit|1.00 (26.38)|5.49 (5.91)|7.28 (4.01)|5.87 (4.81)|4.62 (5.69)|3.39 (8.74)|1.65 (18.29)|**13.06**(2.70)|
||ClassEval|1.00 (24.51)|4.88 (7.01)|3.30 (8.90)|3.07 (9.50)|2.23 (12.14)|2.64 (11.44)|1.59 (17.99)|**8.92**(3.59)|
||HumanEval+|1.00 (23.53)|4.90 (6.89)|3.57 (9.13)|3.34 (9.60)|1.85 (14.78)|2.23 (13.49)|2.05 (16.79)|**9.60**(3.68)|
||MBPP+|1.00 (23.77)|4.52 (7.33)|2.30 (12.07)|2.26 (12.31)|1.34 (18.46)|1.70 (17.25)|2.04 (13.82)|**7.16**(4.57)|
||LiveCode|1.00 (24.32)|4.27 (8.13)|2.13 (13.17)|2.15 (12.98)|1.24 (22.04)|1.69 (17.66)|2.08 (13.93)|**6.37**(5.07)|
|Coding|MultiPL-E C++|1.00 (24.01)|4.84 (6.76)|2.36 (11.93)|2.27 (12.24)|1.46 (18.54)|2.07 (14.38)|1.71 (16.39)|**6.55**(4.79)|
||MultiPL-E Rust|1.00 (23.94)|5.07 (6.37)|3.03 (9.74)|2.86 (10.28)|1.91 (13.67)|2.25 (13.33)|1.71 (16.35)|**8.35**(3.84)|
||MultiPL-E Java|1.00 (24.02)|5.24 (6.16)|3.77 (7.88)|3.50 (8.37)|2.23 (12.09)|2.59 (12.36)|1.55 (18.22)|**9.80**(3.27)|
||MultiPL-E Go|1.00 (23.96)|5.01 (6.57)|2.10 (13.12)|1.99 (13.95)|1.47 (17.00)|2.05 (15.47)|1.69 (16.43)|**6.01**(5.14)|
||MultiPL-E TS|1.00 (23.96)|4.94 (6.70)|2.49 (11.56)|2.34 (12.72)|1.54 (16.89)|2.01 (14.74)|1.79 (15.97)|**7.81**(4.24)|
||MultiPL-E Bash|1.00 (24.17)|5.03 (6.77)|2.72 (10.69)|2.60 (11.19)|1.90 (14.08)|2.26 (13.31)|1.46 (19.00)|**6.51**(5.08)|
||InfiBench|1.00 (24.12)|3.72 (9.15)|2.27 (14.48)|2.07 (15.32)|1.57 (19.10)|2.03 (15.40)|1.48 (18.98)|**4.74**(7.48)|
|General QA|StackEval|1.00 (24.19)|3.44 (9.50)|1.92 (14.62)|1.82 (15.28)|1.36 (18.88)|1.98 (15.18)|1.45 (19.34)|**4.11**(7.76)|
||MT-Bench|1.00 (23.86)|**3.49**(10.05)|1.69 (17.07)|1.59 (17.94)|1.21 (21.04)|1.73 (18.49)|1.40 (21.13)|3.32 (10.20)|



_Table 17._ Per-benchmark results on GLM-4-32B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (24.20)|3.83 (8.85)|3.47 (9.12)|3.19 (9.93)|2.41 (12.22)|2.50 (12.86)|1.48 (20.70)|**6.71**(5.09)|
|In-Domain|Synth|1.00 (24.06)|3.69 (9.32)|2.08 (14.49)|2.02 (14.32)|1.35 (19.19)|2.06 (14.41)|1.79 (16.51)|**5.72**(5.59)|
||Agent|1.00 (24.00)|3.69 (9.01)|2.74 (11.71)|2.53 (12.45)|1.81 (16.42)|2.23 (13.81)|1.79 (16.70)|**5.13**(8.18)|
||QA|1.00 (24.04)|2.94 (12.24)|1.79 (16.33)|1.70 (17.18)|1.29 (20.28)|1.82 (16.50)|1.42 (20.45)|**3.57**(10.30)|
||CanItEdit|1.00 (24.06)|5.38 (6.20)|7.12 (4.12)|5.77 (4.87)|4.51 (5.91)|3.38 (8.65)|1.67 (18.28)|**12.51**(2.81)|
||ClassEval|1.00 (24.23)|4.95 (6.76)|4.11 (6.95)|3.83 (7.56)|2.75 (9.70)|2.90 (10.32)|1.54 (18.14)|**10.40**(3.13)|
||HumanEval+|1.00 (24.18)|5.07 (6.71)|4.49 (6.94)|4.22 (7.23)|2.43 (11.24)|2.58 (11.46)|1.94 (15.69)|**12.65**(2.65)|
||MBPP+|1.00 (24.10)|4.29 (8.07)|2.55 (11.25)|2.48 (11.54)|1.40 (18.47)|1.93 (15.23)|2.07 (14.66)|**7.80**(4.11)|
||LiveCode|1.00 (24.12)|3.86 (9.19)|2.32 (10.92)|2.22 (11.53)|1.51 (14.71)|1.93 (13.54)|1.84 (17.24)|**5.77**(5.81)|
|Coding|MultiPL-E C++|1.00 (24.21)|5.20 (6.53)|4.54 (6.52)|4.22 (7.00)|2.72 (9.95)|2.82 (10.49)|1.46 (19.39)|**11.99**(2.77)|
||MultiPL-E Rust|1.00 (24.18)|5.14 (6.61)|4.06 (7.48)|3.78 (7.97)|2.74 (10.49)|2.68 (11.01)|1.53 (18.15)|**10.50**(3.16)|
||MultiPL-E Java|1.00 (24.21)|5.35 (6.29)|4.88 (6.12)|4.51 (6.59)|2.91 (9.56)|2.90 (10.26)|1.46 (19.37)|**12.46**(2.59)|
||MultiPL-E Go|1.00 (24.20)|4.84 (6.88)|2.44 (11.41)|2.31 (11.92)|1.72 (14.89)|2.30 (12.74)|1.54 (18.15)|**6.88**(4.44)|
||MultiPL-E TS|1.00 (24.19)|4.90 (6.95)|3.50 (9.07)|3.32 (9.50)|2.21 (14.36)|2.30 (12.99)|1.63 (17.22)|**10.05**(3.48)|
||MultiPL-E Bash|1.00 (24.20)|4.80 (7.04)|2.99 (9.53)|2.82 (10.21)|2.10 (12.62)|2.39 (12.29)|1.43 (19.57)|**7.11**(4.56)|
||InfiBench|1.00 (24.19)|3.45 (10.43)|2.28 (15.06)|2.05 (15.79)|1.62 (19.65)|1.99 (16.00)|1.45 (19.11)|**4.56**(7.80)|
|General QA|StackEval|1.00 (23.99)|3.23 (10.53)|1.88 (15.13)|1.78 (15.91)|1.33 (19.43)|1.90 (15.70)|1.44 (19.59)|**3.96**(8.05)|
||MT-Bench|1.00 (24.20)|2.88 (12.63)|1.60 (17.66)|1.51 (18.81)|1.20 (21.38)|1.70 (17.50)|1.37 (21.01)|**3.11**(11.37)|



_Table 18._ Per-benchmark results on Gemma-3-27B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (21.08)|2.58 (12.86)|4.25 (9.92)|3.75 (9.78)|2.91 (11.42)|2.59 (11.88)|1.57 (16.77)|**7.96**(5.32)|
|In-Domain|Synth|1.00 (20.98)|2.38 (13.26)|2.75 (10.45)|2.63 (10.93)|1.61 (15.46)|2.25 (12.85)|2.08 (13.50)|**8.52**(4.40)|
||Agent|1.00 (21.62)|2.47 (14.33)|2.60 (11.51)|2.49 (11.88)|1.75 (14.71)|2.17 (13.60)|1.90 (15.01)|**5.13**(7.52)|
||QA|1.00 (20.64)|1.88 (17.51)|1.77 (14.85)|1.68 (15.63)|1.30 (17.87)|1.87 (14.88)|1.40 (18.61)|**3.44**(9.15)|
||CanItEdit|1.00 (21.46)|2.98 (10.26)|8.53 (3.23)|6.96 (3.82)|4.97 (4.83)|3.53 (7.99)|2.00 (14.65)|**16.15**(2.09)|
||ClassEval|1.00 (21.66)|2.91 (11.37)|6.16 (4.46)|5.57 (4.96)|3.72 (6.53)|3.42 (8.49)|1.76 (15.53)|**15.17**(2.17)|
||HumanEval+|1.00 (21.19)|2.81 (10.68)|5.84 (4.67)|5.40 (4.97)|2.98 (8.17)|3.02 (9.22)|2.08 (12.95)|**16.37**(1.87)|
||MBPP+|1.00 (20.41)|2.44 (12.33)|3.41 (8.12)|3.17 (8.09)|1.74 (13.34)|2.24 (12.20)|2.25 (11.31)|**10.86**(2.73)|
||LiveCode|1.00 (21.31)|1.92 (25.63)|2.33 (12.23)|2.38 (12.14)|1.62 (11.09)|2.37 (9.12)|2.77 (10.55)|**13.79**(1.75)|
|Coding|MultiPL-E C++|1.00 (21.06)|3.41 (9.23)|5.17 (5.08)|4.82 (5.44)|2.93 (7.97)|3.05 (8.92)|1.71 (15.12)|**14.71**(1.99)|
||MultiPL-E Rust|1.00 (20.99)|3.08 (10.26)|4.33 (6.66)|4.11 (6.41)|2.65 (8.91)|2.90 (9.39)|1.76 (14.50)|**12.49**(2.42)|
||MultiPL-E Java|1.00 (20.99)|3.03 (10.26)|5.65 (4.78)|5.30 (5.08)|3.11 (7.47)|3.10 (8.90)|1.70 (15.37)|**15.62**(1.91)|
||MultiPL-E Go|1.00 (20.80)|2.97 (10.79)|4.15 (6.81)|3.93 (7.25)|2.54 (9.89)|2.88 (9.95)|1.77 (14.41)|**12.59**(2.59)|
||MultiPL-E TS|1.00 (20.73)|3.22 (9.43)|4.48 (5.87)|4.27 (6.16)|2.54 (9.44)|2.77 (9.77)|1.77 (14.41)|**13.55**(2.18)|
||MultiPL-E Bash|1.00 (20.76)|2.83 (10.77)|3.27 (7.90)|3.03 (8.51)|2.27 (10.32)|2.62 (10.44)|1.48 (17.01)|**7.89**(3.74)|
||InfiBench|1.00 (21.44)|2.18 (15.45)|2.23 (14.28)|2.04 (14.89)|1.57 (17.47)|2.02 (14.78)|1.51 (18.00)|**4.62**(8.33)|
|General QA|StackEval|1.00 (21.18)|2.07 (15.26)|1.79 (14.62)|1.72 (15.24)|1.32 (17.64)|1.92 (14.67)|1.42 (18.41)|**3.53**(8.16)|
||MT-Bench|1.00 (20.84)|2.12 (15.55)|1.71 (15.97)|1.60 (16.70)|1.25 (18.57)|1.79 (15.72)|1.37 (20.68)|**3.19**(10.05)|




_Table 19._ Per-benchmark results on Muse-Glimmer. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (21.22)|4.35 (7.09)|8.11 (4.15)|6.56 (4.84)|5.18 (5.50)|3.40 (8.12)|1.53 (19.02)|**12.87**(2.63)|
|In-Domain|Synth|1.00 (21.18)|3.01 (10.35)|1.93 (13.72)|1.85 (14.31)|1.33 (17.55)|1.92 (14.54)|1.59 (16.90)|**4.58**(6.64)|
||Agent|1.00 (21.91)|3.77 (8.70)|4.21 (9.18)|3.76 (9.86)|2.66 (11.80)|2.49 (12.26)|1.79 (16.63)|**7.14**(7.48)|
||QA|1.00 (21.30)|2.67 (14.13)|2.05 (14.72)|1.87 (15.42)|1.51 (17.29)|1.82 (15.46)|1.35 (19.19)|**3.60**(9.43)|
||CanItEdit|1.00 (21.07)|5.23 (6.21)|7.81 (3.84)|6.43 (4.46)|4.89 (5.19)|3.45 (8.30)|1.64 (17.38)|**13.39**(2.66)|
||ClassEval|1.00 (21.14)|4.27 (7.76)|3.62 (7.56)|3.36 (8.21)|2.51 (9.39)|2.73 (10.64)|1.51 (17.88)|**8.37**(3.59)|
||HumanEval+|1.00 (20.66)|4.57 (7.10)|4.39 (7.26)|4.09 (8.16)|2.45 (10.61)|2.49 (11.24)|1.90 (14.54)|**11.13**(3.21)|
||MBPP+|1.00 (20.79)|3.58 (8.95)|2.04 (12.51)|2.03 (12.74)|1.16 (20.76)|1.59 (17.67)|2.01 (12.98)|**6.01**(5.23)|
||LiveCode|1.00 (21.61)|2.53 (15.50)|1.72 (16.28)|1.64 (17.54)|1.22 (18.76)|1.75 (15.82)|1.49 (20.54)|**3.53**(10.84)|
|Coding|MultiPL-E C++|1.00 (21.22)|4.65 (6.44)|4.00 (6.87)|3.70 (7.28)|2.50 (9.89)|2.45 (11.02)|1.48 (17.44)|**9.92**(3.04)|
||MultiPL-E Rust|1.00 (21.18)|4.68 (6.44)|3.79 (7.25)|3.60 (7.59)|2.64 (9.54)|2.54 (10.83)|1.54 (16.24)|**9.85**(3.20)|
||MultiPL-E Java|1.00 (21.29)|5.08 (5.96)|4.78 (5.61)|4.46 (5.92)|2.84 (8.35)|2.80 (9.83)|1.48 (17.47)|**12.34**(2.42)|
||MultiPL-E Go|1.00 (21.20)|4.49 (7.00)|3.40 (8.08)|3.24 (8.74)|2.30 (10.61)|2.51 (11.06)|1.54 (16.37)|**9.86**(3.33)|
||MultiPL-E TS|1.00 (21.15)|4.29 (7.37)|3.39 (8.21)|3.15 (8.64)|2.26 (11.23)|2.22 (13.10)|1.56 (16.02)|**8.87**(3.47)|
||MultiPL-E Bash|1.00 (20.97)|4.36 (6.97)|2.98 (8.75)|2.80 (9.26)|2.16 (10.78)|2.30 (11.79)|1.37 (18.08)|**6.48**(4.56)|
||InfiBench|1.00 (20.76)|2.56 (13.84)|2.11 (15.63)|1.87 (16.53)|1.55 (18.33)|1.89 (15.65)|1.29 (19.91)|**3.73**(9.88)|
|General QA|StackEval|1.00 (21.12)|2.07 (15.12)|1.57 (16.60)|1.48 (17.40)|1.24 (18.87)|1.74 (15.90)|1.23 (21.30)|**2.67**(10.92)|
||MT-Bench|1.00 (21.16)|2.30 (14.34)|1.51 (17.18)|1.41 (18.09)|1.15 (20.25)|1.58 (17.38)|1.27 (19.94)|**2.68**(11.84)|



_Table 20._ Per-benchmark results on Phi-4-mini. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (3.77)|3.96 (3.63)|5.08 (2.02)|4.17 (2.21)|3.33 (2.46)|2.79 (3.02)|1.52 (4.43)|**9.24**(1.17)|
|In-Domain|Synth|1.00 (3.74)|3.89 (3.53)|2.32 (2.94)|2.23 (3.16)|1.47 (3.50)|2.12 (3.71)|1.84 (3.99)|**6.84**(1.20)|
||Agent|1.00 (3.76)|3.84 (4.09)|3.28 (3.22)|3.01 (3.28)|2.12 (2.92)|2.39 (4.18)|1.79 (5.38)|**5.72**(2.96)|
||QA|1.00 (3.70)|3.11 (4.27)|2.11 (3.30)|1.97 (3.49)|1.50 (3.60)|2.01 (3.89)|1.46 (4.90)|**4.13**(2.09)|
||CanItEdit|1.00 (3.85)|5.20 (2.81)|6.61 (1.06)|5.50 (1.25)|4.17 (1.23)|3.24 (2.51)|1.65 (4.87)|**12.65**(0.79)|
||ClassEval|1.00 (3.85)|4.87 (3.05)|4.38 (1.79)|3.97 (1.95)|2.78 (1.88)|2.92 (3.04)|1.56 (5.14)|**10.46**(0.92)|
||HumanEval+|1.00 (3.82)|5.10 (2.69)|5.01 (1.41)|4.53 (1.47)|2.60 (2.06)|2.64 (2.74)|1.97 (3.62)|**13.82**(0.58)|
||MBPP+|1.00 (3.82)|4.19 (3.23)|3.81 (1.56)|3.44 (1.75)|2.17 (2.23)|2.53 (2.67)|2.11 (3.23)|**10.30**(0.68)|
||LiveCode|1.00 (3.82)|3.95 (3.52)|2.10 (3.37)|2.07 (3.35)|1.26 (4.22)|1.81 (4.43)|1.99 (3.71)|**6.15**(1.35)|
|Coding|MultiPL-E C++|1.00 (3.84)|4.51 (2.83)|2.67 (2.29)|2.48 (2.46)|1.55 (3.16)|2.18 (3.33)|1.87 (3.57)|**7.19**(1.04)|
||MultiPL-E Rust|1.00 (3.81)|4.68 (2.93)|3.34 (1.94)|3.06 (2.10)|2.15 (2.49)|2.48 (2.99)|1.62 (3.96)|**9.42**(0.83)|
||MultiPL-E Java|1.00 (3.83)|5.03 (2.66)|4.00 (1.65)|3.71 (1.85)|2.34 (2.25)|2.72 (2.83)|1.54 (4.46)|**11.01**(0.73)|
||MultiPL-E Go|1.00 (3.83)|4.45 (2.90)|2.45 (2.58)|2.28 (2.70)|1.70 (2.95)|2.30 (3.22)|1.57 (4.23)|**6.87**(1.07)|
||MultiPL-E TS|1.00 (3.80)|4.45 (2.95)|2.46 (2.62)|2.33 (2.65)|1.54 (3.33)|1.98 (3.62)|1.72 (3.71)|**7.84**(0.95)|
||MultiPL-E Bash|1.00 (3.81)|4.36 (3.12)|2.38 (2.63)|2.23 (2.83)|1.65 (3.13)|2.23 (3.29)|1.45 (4.46)|**5.92**(1.23)|
||InfiBench|1.00 (3.84)|3.50 (4.17)|2.43 (3.17)|2.16 (3.31)|1.62 (3.57)|2.08 (3.79)|1.49 (4.58)|**5.07**(1.75)|
|General QA|StackEval|1.00 (3.70)|3.32 (3.95)|2.11 (3.25)|1.98 (3.46)|1.47 (3.47)|2.08 (3.86)|1.47 (4.77)|**4.58**(1.76)|
||MT-Bench|1.00 (3.77)|3.01 (4.47)|1.70 (3.82)|1.60 (3.93)|1.22 (4.34)|1.80 (4.08)|1.41 (4.68)|**3.43**(2.32)|



_Table 21._ Per-benchmark results on Falcon3-7B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (5.83)|3.23 (4.83)|4.62 (2.53)|3.98 (2.61)|2.99 (3.22)|2.65 (3.82)|1.73 (5.11)|**8.99**(1.32)|
|In-Domain|Synth|1.00 (5.72)|2.83 (4.95)|2.62 (3.18)|2.57 (3.25)|1.57 (4.54)|2.22 (4.33)|2.22 (4.21)|**8.31**(1.21)|
||Agent|1.00 (5.80)|2.95 (5.38)|3.05 (3.14)|2.94 (3.16)|2.01 (4.11)|2.37 (4.29)|2.01 (4.53)|**5.30**(2.71)|
||QA|1.00 (5.71)|2.39 (6.40)|2.08 (3.93)|2.00 (4.04)|1.35 (5.27)|1.95 (4.82)|1.74 (5.02)|**4.08**(2.59)|
||CanItEdit|1.00 (5.82)|3.82 (3.77)|7.45 (1.18)|6.15 (1.37)|4.41 (1.70)|3.29 (2.98)|2.11 (4.52)|**16.01**(0.67)|
||ClassEval|1.00 (5.86)|3.47 (4.10)|3.83 (2.24)|3.71 (2.29)|2.52 (2.94)|2.81 (3.45)|1.88 (4.77)|**10.96**(0.93)|
||HumanEval+|1.00 (5.78)|3.21 (4.78)|4.24 (2.17)|4.11 (2.21)|2.22 (3.73)|2.45 (3.94)|2.49 (3.77)|**13.15**(0.85)|
||MBPP+|1.00 (5.70)|2.90 (4.81)|3.26 (2.63)|3.17 (2.68)|1.61 (4.60)|2.03 (4.70)|2.57 (3.46)|**10.78**(0.97)|
||LiveCode|1.00 (5.85)|2.72 (5.46)|2.72 (3.38)|2.85 (3.27)|1.48 (5.28)|1.97 (4.97)|2.56 (3.54)|**7.82**(1.22)|
|Coding|MultiPL-E C++|1.00 (5.83)|2.86 (5.09)|3.10 (2.64)|3.02 (2.74)|1.73 (4.18)|2.42 (3.92)|2.40 (3.72)|**9.42**(1.08)|
||MultiPL-E Rust|1.00 (5.71)|2.64 (5.49)|2.58 (3.22)|2.55 (3.27)|1.60 (4.56)|2.09 (4.51)|2.15 (4.12)|**8.09**(1.21)|
||MultiPL-E Java|1.00 (5.83)|2.88 (5.16)|3.43 (2.53)|3.32 (2.60)|1.91 (3.91)|2.48 (3.93)|2.23 (4.10)|**10.45**(0.97)|
||MultiPL-E Go|1.00 (5.71)|2.72 (5.36)|2.41 (3.41)|2.31 (3.55)|1.62 (4.46)|2.29 (4.29)|1.95 (4.45)|**7.99**(1.21)|
||MultiPL-E TS|1.00 (5.69)|2.58 (5.57)|2.70 (3.17)|2.63 (3.23)|1.50 (4.84)|2.02 (4.76)|2.19 (4.08)|**8.81**(1.18)|
||MultiPL-E Bash|1.00 (5.82)|2.91 (4.83)|2.20 (3.80)|2.11 (3.90)|1.48 (4.88)|2.08 (4.62)|1.75 (5.17)|**5.65**(1.72)|
||InfiBench|1.00 (5.84)|2.61 (5.47)|2.40 (3.83)|2.28 (3.92)|1.62 (4.92)|2.11 (5.37)|1.71 (5.09)|**5.31**(2.02)|
|General QA|StackEval|1.00 (5.83)|2.47 (6.30)|2.10 (4.03)|2.02 (4.17)|1.45 (5.05)|2.06 (4.79)|1.63 (5.24)|**4.53**(2.43)|
||MT-Bench|1.00 (5.82)|2.50 (5.95)|1.95 (4.49)|1.83 (4.64)|1.40 (5.66)|1.85 (5.11)|1.53 (5.53)|**3.85**(2.67)|




_Table 22._ Per-benchmark results on OLMo-2-7B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (5.93)|3.44 (4.50)|2.62 (3.61)|2.38 (3.75)|1.85 (4.42)|2.23 (4.37)|1.42 (5.91)|**5.23**(1.94)|
|In-Domain|Synth|1.00 (5.95)|3.92 (3.77)|2.13 (3.94)|2.03 (4.13)|1.35 (5.42)|2.02 (4.69)|1.78 (5.02)|**6.17**(1.62)|
||Agent|1.00 (6.26)|3.80 (4.16)|2.64 (3.56)|2.43 (3.84)|1.86 (4.47)|2.48 (4.08)|1.65 (5.74)|**4.53**(3.16)|
||QA|1.00 (5.99)|2.87 (5.28)|1.79 (4.62)|1.70 (4.91)|1.24 (5.83)|1.86 (5.06)|1.47 (5.70)|**3.48**(2.97)|
||CanItEdit|1.00 (6.00)|4.98 (3.15)|5.75 (1.70)|4.75 (1.94)|3.61 (2.29)|3.06 (3.18)|1.67 (5.50)|**10.88**(1.05)|
||ClassEval|1.00 (6.19)|4.53 (3.40)|3.53 (2.44)|3.21 (2.65)|2.32 (3.22)|2.68 (3.63)|1.56 (5.48)|**8.83**(1.16)|
||HumanEval+|1.00 (5.90)|4.79 (3.24)|3.26 (2.78)|3.07 (2.91)|1.79 (4.24)|2.16 (4.27)|1.98 (4.46)|**10.06**(1.13)|
||MBPP+|1.00 (6.08)|4.14 (3.69)|2.51 (3.37)|2.43 (3.47)|1.38 (5.37)|1.93 (4.95)|2.05 (4.22)|**8.17**(1.28)|
||LiveCode|1.00 (6.03)|3.59 (4.31)|1.87 (4.34)|1.89 (4.35)|1.22 (5.93)|1.83 (5.22)|1.83 (4.71)|**5.41**(1.75)|
|Coding|MultiPL-E C++|1.00 (5.92)|4.36 (3.32)|2.37 (3.53)|2.30 (3.64)|1.49 (5.04)|2.11 (4.58)|1.70 (5.08)|**6.69**(1.48)|
||MultiPL-E Rust|1.00 (6.13)|4.92 (3.14)|3.83 (2.33)|3.62 (2.46)|2.52 (3.13)|2.68 (3.58)|1.55 (5.42)|**10.53**(0.97)|
||MultiPL-E Java|1.00 (6.01)|4.67 (3.20)|2.99 (2.82)|2.78 (3.04)|1.86 (3.98)|2.40 (4.03)|1.56 (5.41)|**8.25**(1.20)|
||MultiPL-E Go|1.00 (5.96)|4.52 (3.35)|2.87 (2.94)|2.65 (3.22)|1.93 (3.73)|2.46 (3.90)|1.58 (5.42)|**8.10**(1.22)|
||MultiPL-E TS|1.00 (6.11)|4.60 (3.32)|3.24 (2.73)|3.04 (2.95)|2.02 (3.97)|2.47 (3.88)|1.61 (5.26)|**9.28**(1.14)|
||MultiPL-E Bash|1.00 (6.10)|3.91 (3.85)|2.21 (3.89)|2.10 (3.99)|1.53 (4.82)|2.15 (4.50)|1.46 (5.76)|**5.43**(1.80)|
||InfiBench|1.00 (6.04)|3.26 (4.85)|1.93 (4.71)|1.78 (4.94)|1.37 (6.31)|1.90 (5.16)|1.45 (5.82)|**4.18**(2.57)|
|General QA|StackEval|1.00 (6.00)|2.97 (5.04)|1.71 (4.83)|1.63 (4.98)|1.25 (5.74)|1.87 (5.12)|1.40 (5.91)|**3.55**(2.78)|
||MT-Bench|1.00 (5.96)|3.24 (5.03)|1.65 (5.03)|1.56 (5.22)|1.19 (5.97)|1.81 (5.18)|1.40 (6.07)|**3.35**(3.16)|



_Table 23._ Per-benchmark results on SmolLM3-3B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (3.28)|4.44 (2.71)|4.75 (1.44)|4.21 (1.56)|3.16 (1.68)|2.80 (2.58)|1.51 (4.03)|**9.04**(0.83)|
|In-Domain|Synth|1.00 (3.43)|4.40 (3.17)|2.67 (2.20)|2.54 (2.31)|1.62 (3.00)|2.16 (3.26)|1.87 (3.37)|**7.88**(0.93)|
||Agent|1.00 (3.35)|4.34 (2.89)|3.73 (1.86)|3.37 (1.92)|2.37 (2.32)|2.60 (2.89)|1.80 (3.57)|**6.57**(2.05)|
||QA|1.00 (3.29)|3.51 (3.78)|2.21 (2.63)|2.06 (2.79)|1.53 (3.10)|2.05 (3.38)|1.49 (4.05)|**4.53**(1.73)|
||CanItEdit|1.00 (3.39)|5.37 (2.31)|7.14 (0.81)|5.84 (1.02)|4.47 (1.10)|3.29 (2.11)|1.65 (3.84)|**12.74**(0.70)|
||ClassEval|1.00 (3.48)|5.01 (2.51)|4.23 (1.34)|3.91 (1.46)|2.77 (1.71)|2.90 (2.45)|1.57 (3.83)|**10.73**(0.70)|
||HumanEval+|1.00 (3.33)|4.97 (2.53)|4.25 (1.53)|4.00 (1.59)|2.38 (2.40)|2.50 (3.37)|1.93 (3.23)|**12.30**(0.74)|
||MBPP+|1.00 (3.35)|4.38 (2.83)|2.79 (2.03)|2.69 (2.13)|1.46 (3.13)|2.00 (3.47)|2.15 (2.90)|**9.42**(0.78)|
||LiveCode|1.00 (3.31)|4.26 (2.88)|2.94 (1.63)|2.72 (1.81)|1.85 (2.16)|2.03 (2.90)|1.98 (3.34)|**6.66**(1.16)|
|Coding|MultiPL-E C++|1.00 (3.46)|4.55 (2.76)|2.40 (2.32)|2.29 (2.46)|1.45 (3.14)|2.01 (3.47)|1.76 (3.31)|**7.09**(0.98)|
||MultiPL-E Rust|1.00 (3.28)|5.05 (2.34)|3.85 (1.54)|3.66 (1.58)|2.52 (1.95)|2.59 (2.72)|1.57 (3.64)|**10.53**(0.70)|
||MultiPL-E Java|1.00 (3.46)|5.10 (2.72)|3.91 (1.66)|3.66 (1.78)|2.35 (2.19)|2.58 (2.74)|1.54 (3.88)|**10.36**(0.73)|
||MultiPL-E Go|1.00 (3.30)|4.73 (2.63)|2.64 (2.09)|2.48 (2.28)|1.77 (2.54)|2.32 (3.03)|1.58 (3.79)|**7.44**(0.93)|
||MultiPL-E TS|1.00 (3.44)|4.84 (2.64)|3.37 (1.89)|3.21 (1.99)|2.14 (2.46)|2.35 (3.05)|1.63 (3.61)|**9.72**(0.79)|
||MultiPL-E Bash|1.00 (3.28)|4.73 (2.66)|2.92 (2.05)|2.75 (2.21)|2.00 (2.43)|2.35 (3.03)|1.45 (4.01)|**6.99**(1.05)|
||InfiBench|1.00 (3.48)|3.93 (3.12)|2.92 (2.24)|2.53 (2.45)|1.91 (2.77)|2.22 (3.17)|1.52 (3.91)|**5.94**(1.32)|
|General QA|StackEval|1.00 (3.29)|3.72 (3.12)|2.53 (2.30)|2.35 (2.42)|1.73 (2.75)|2.20 (3.14)|1.47 (3.96)|**5.38**(1.32)|
||MT-Bench|1.00 (3.30)|3.59 (3.60)|1.86 (3.09)|1.72 (3.37)|1.30 (3.65)|1.84 (3.76)|1.44 (4.19)|**3.82**(1.96)|



_Table 24._ Per-benchmark results on OpenCoder-8B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (5.95)|3.06 (4.71)|6.59 (1.92)|5.56 (2.11)|4.22 (2.49)|3.07 (3.31)|1.59 (5.87)|**10.85**(1.10)|
|In-Domain|Synth|1.00 (6.07)|2.47 (5.66)|2.51 (3.43)|2.42 (3.64)|1.50 (5.01)|2.13 (4.47)|1.97 (4.87)|**7.59**(1.39)|
||Agent|1.00 (6.07)|3.12 (5.11)|4.66 (2.18)|4.16 (2.35)|3.18 (2.84)|2.83 (3.37)|1.82 (5.03)|**6.62**(3.71)|
||QA|1.00 (5.97)|2.68 (5.86)|2.50 (3.51)|2.28 (3.74)|1.79 (4.32)|2.13 (4.29)|1.54 (5.88)|**4.99**(2.05)|
||CanItEdit|1.00 (6.02)|3.30 (5.20)|5.96 (2.24)|5.30 (2.22)|4.39 (1.95)|4.04 (2.56)|1.37 (7.45)|**6.50**(1.73)|
||ClassEval|1.00 (6.02)|2.72 (5.45)|4.38 (2.00)|3.94 (2.19)|2.81 (2.73)|2.91 (3.28)|1.58 (5.52)|**10.46**(0.95)|
||HumanEval+|1.00 (6.12)|2.63 (5.64)|4.56 (2.16)|4.09 (2.30)|2.48 (3.34)|2.54 (3.82)|2.04 (4.66)|**13.06**(0.83)|
||MBPP+|1.00 (6.00)|2.69 (5.70)|3.04 (2.82)|2.84 (2.95)|1.61 (4.54)|2.13 (4.50)|2.02 (4.32)|**8.43**(1.14)|
||LiveCode|1.00 (6.04)|2.34 (5.15)|3.24 (1.94)|3.32 (1.87)|2.34 (2.68)|2.20 (3.27)|2.32 (3.76)|**8.99**(0.80)|
|Coding|MultiPL-E C++|1.00 (6.09)|2.92 (5.00)|3.49 (2.66)|3.34 (2.86)|2.05 (3.95)|2.50 (3.96)|1.60 (5.44)|**9.76**(1.11)|
||MultiPL-E Rust|1.00 (6.03)|2.98 (5.03)|3.93 (2.28)|3.65 (2.43)|2.54 (3.10)|2.67 (3.66)|1.58 (5.36)|**10.65**(0.96)|
||MultiPL-E Java|1.00 (5.98)|2.78 (5.40)|4.11 (2.28)|3.90 (2.38)|2.44 (3.21)|2.69 (3.74)|1.57 (5.58)|**11.43**(0.89)|
||MultiPL-E Go|1.00 (5.97)|2.48 (5.74)|2.56 (3.21)|2.41 (3.43)|1.80 (4.02)|2.41 (3.98)|1.55 (5.56)|**7.55**(1.28)|
||MultiPL-E TS|1.00 (6.04)|2.59 (6.18)|2.82 (3.47)|2.61 (3.58)|1.72 (4.97)|2.02 (4.88)|1.75 (4.92)|**8.85**(1.26)|
||MultiPL-E Bash|1.00 (5.98)|2.87 (5.17)|3.24 (2.65)|3.01 (2.81)|2.24 (3.32)|2.61 (3.74)|1.42 (6.05)|**7.51**(1.34)|
||InfiBench|1.00 (6.01)|2.65 (5.69)|2.13 (4.19)|2.01 (4.34)|1.49 (5.22)|2.00 (4.92)|1.54 (5.59)|**4.67**(2.20)|
|General QA|StackEval|1.00 (5.96)|2.65 (5.38)|2.00 (4.32)|1.89 (4.45)|1.42 (5.18)|1.98 (4.89)|1.48 (5.81)|**4.24**(2.31)|
||MT-Bench|1.00 (6.10)|2.84 (5.54)|1.89 (4.49)|1.82 (4.48)|1.39 (5.17)|1.95 (4.79)|1.52 (6.12)|**4.47**(2.29)|




_Table 25._ Per-benchmark results on Granite-3.3-8B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (6.86)|3.09 (5.43)|3.63 (3.35)|3.26 (3.55)|2.51 (4.21)|2.54 (4.63)|1.59 (6.27)|**7.58**(1.79)|
|In-Domain|Synth|1.00 (6.91)|2.80 (5.76)|2.32 (4.09)|2.25 (4.25)|1.45 (5.64)|2.17 (5.04)|2.03 (5.09)|**7.41**(1.60)|
||Agent|1.00 (7.13)|2.96 (5.56)|2.79 (3.88)|2.68 (3.94)|1.89 (5.10)|2.30 (5.00)|1.92 (5.50)|**5.26**(3.41)|
||QA|1.00 (6.93)|2.38 (6.84)|1.94 (4.99)|1.84 (5.26)|1.33 (6.78)|1.95 (5.59)|1.59 (6.22)|**3.98**(3.28)|
||CanItEdit|1.00 (6.88)|3.84 (4.25)|8.01 (1.25)|6.44 (1.48)|4.71 (1.96)|3.41 (3.24)|1.86 (5.70)|**16.43**(0.93)|
||ClassEval|1.00 (6.80)|3.57 (4.43)|4.15 (2.30)|3.88 (2.71)|2.73 (3.12)|2.92 (4.01)|1.66 (6.00)|**11.61**(1.03)|
||HumanEval+|1.00 (6.92)|3.33 (4.77)|3.68 (2.77)|3.60 (2.86)|2.11 (4.35)|2.47 (4.55)|2.07 (4.94)|**11.75**(1.07)|
||MBPP+|1.00 (6.96)|3.05 (5.06)|2.68 (3.55)|2.60 (4.02)|1.49 (5.50)|2.07 (5.31)|2.20 (4.83)|**9.33**(1.30)|
||LiveCode|1.00 (6.94)|2.68 (5.85)|2.30 (4.54)|2.36 (4.03)|1.34 (6.10)|1.95 (5.61)|2.22 (4.75)|**7.53**(1.50)|
|Coding|MultiPL-E C++|1.00 (6.95)|2.97 (5.38)|2.42 (3.83)|2.33 (4.28)|1.46 (5.59)|2.13 (5.11)|1.98 (5.20)|**7.36**(1.54)|
||MultiPL-E Rust|1.00 (6.99)|3.64 (4.16)|3.86 (2.51)|3.56 (2.72)|2.45 (3.49)|2.75 (4.04)|1.74 (6.09)|**11.29**(1.03)|
||MultiPL-E Java|1.00 (6.92)|3.44 (4.47)|3.63 (2.77)|3.41 (2.92)|2.09 (4.37)|2.60 (4.24)|1.74 (5.68)|**11.17**(1.11)|
||MultiPL-E Go|1.00 (7.05)|2.94 (5.56)|2.40 (4.10)|2.24 (4.31)|1.60 (5.77)|2.25 (5.00)|1.75 (6.09)|**7.40**(1.59)|
||MultiPL-E TS|1.00 (7.04)|3.49 (4.61)|3.25 (3.06)|3.07 (3.30)|1.96 (4.41)|2.37 (5.02)|1.82 (5.45)|**10.36**(1.22)|
||MultiPL-E Bash|1.00 (6.92)|2.80 (5.59)|2.04 (4.67)|1.93 (4.93)|1.43 (6.05)|1.99 (5.69)|1.50 (6.47)|**5.28**(2.24)|
||InfiBench|1.00 (6.94)|2.60 (6.36)|2.11 (5.33)|1.98 (5.09)|1.46 (6.08)|2.00 (5.85)|1.56 (6.62)|**4.77**(2.62)|
|General QA|StackEval|1.00 (6.80)|2.47 (6.17)|1.87 (5.12)|1.80 (5.28)|1.33 (6.22)|1.95 (5.64)|1.50 (6.41)|**4.05**(2.86)|
||MT-Bench|1.00 (6.90)|2.51 (6.90)|1.74 (5.73)|1.65 (5.92)|1.24 (6.97)|1.86 (6.42)|1.48 (6.82)|**3.56**(3.78)|



### _Table 26._ Per-benchmark results on Yi-1.5-9B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (7.45)|2.93 (5.68)|5.89 (2.31)|4.93 (2.42)|3.68 (3.01)|2.91 (4.05)|1.73 (6.47)|**11.35**(1.21)|
|In-Domain|Synth|1.00 (7.61)|2.55 (6.29)|2.88 (3.74)|2.80 (4.00)|1.68 (7.98)|2.28 (5.25)|2.23 (5.18)|**8.50**(1.52)|
||Agent|1.00 (7.96)|2.86 (6.23)|3.93 (3.51)|3.61 (3.55)|2.53 (4.56)|2.60 (4.76)|2.18 (5.34)|**6.92**(2.91)|
||QA|1.00 (7.54)|2.31 (7.90)|2.10 (5.17)|1.97 (5.31)|1.43 (6.44)|1.99 (5.86)|1.59 (6.78)|**4.26**(3.16)|
||CanItEdit|1.00 (7.59)|2.95 (5.63)|8.35 (1.32)|6.75 (1.58)|4.83 (1.93)|3.40 (3.39)|2.07 (5.55)|**15.75**(0.88)|
||ClassEval|1.00 (7.76)|2.89 (5.59)|4.78 (2.24)|4.39 (2.42)|2.98 (3.09)|3.03 (4.04)|1.88 (6.89)|**12.03**(1.01)|
||HumanEval+|1.00 (7.48)|2.62 (6.27)|5.04 (2.34)|4.63 (2.44)|2.60 (4.17)|2.66 (4.76)|2.39 (4.89)|**14.76**(0.94)|
||MBPP+|1.00 (7.61)|2.52 (6.16)|3.43 (3.13)|3.32 (3.22)|1.79 (5.25)|2.04 (5.58)|2.39 (4.66)|**10.83**(1.22)|
||LiveCode|1.00 (7.79)|2.43 (5.90)|2.79 (3.22)|2.70 (3.48)|1.68 (4.43)|2.15 (4.74)|2.42 (4.37)|**7.76**(1.63)|
|Coding|MultiPL-E C++|1.00 (7.58)|3.00 (5.52)|4.03 (2.67)|3.76 (2.85)|2.31 (3.98)|2.74 (4.19)|1.93 (5.68)|**11.36**(1.08)|
||MultiPL-E Rust|1.00 (7.57)|2.39 (7.04)|2.91 (3.79)|2.84 (3.96)|1.81 (5.38)|2.21 (5.21)|2.04 (5.18)|**8.51**(1.52)|
||MultiPL-E Java|1.00 (7.47)|3.04 (5.54)|5.00 (2.19)|4.60 (2.40)|2.83 (3.49)|2.96 (3.97)|2.01 (5.54)|**13.33**(0.96)|
||MultiPL-E Go|1.00 (7.48)|2.60 (6.41)|3.33 (3.31)|3.16 (3.54)|2.12 (4.43)|2.58 (4.50)|1.86 (5.71)|**10.06**(1.27)|
||MultiPL-E TS|1.00 (7.62)|2.44 (6.82)|2.67 (4.08)|2.60 (4.14)|1.47 (6.52)|1.98 (5.73)|2.14 (4.94)|**8.67**(1.51)|
||MultiPL-E Bash|1.00 (7.59)|2.78 (5.97)|3.51 (3.06)|3.36 (3.19)|2.41 (3.76)|2.68 (4.32)|1.63 (6.41)|**7.91**(1.52)|
||InfiBench|1.00 (7.64)|2.48 (6.95)|2.35 (4.88)|2.20 (5.12)|1.60 (6.33)|2.08 (5.69)|1.68 (6.27)|**5.00**(2.69)|
|General QA|StackEval|1.00 (7.80)|2.38 (6.75)|2.09 (4.96)|1.97 (5.24)|1.45 (6.29)|2.02 (5.87)|1.60 (6.52)|**4.34**(2.73)|
||MT-Bench|1.00 (7.68)|2.57 (7.00)|1.88 (6.17)|1.78 (6.31)|1.32 (7.19)|1.89 (6.37)|1.53 (7.35)|**3.66**(3.80)|



_Table 27._ Per-benchmark results on StarCoder2-15B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (12.13)|3.30 (6.38)|5.19 (3.73)|4.46 (3.91)|3.23 (4.89)|2.78 (5.93)|1.67 (9.52)|**11.28**(1.67)|
|In-Domain|Synth|1.00 (12.00)|2.78 (7.67)|2.64 (6.12)|2.61 (6.21)|1.47 (8.92)|2.03 (7.94)|2.29 (7.83)|**9.42**(2.08)|
||Agent|1.00 (12.19)|3.50 (7.23)|5.81 (4.99)|4.94 (5.43)|3.67 (5.57)|2.75 (7.47)|2.24 (9.88)|**6.49**(6.33)|
||QA|1.00 (12.12)|2.94 (7.15)|3.20 (5.23)|2.89 (5.61)|2.02 (6.72)|2.19 (7.33)|1.88 (10.41)|**6.49**(3.60)|
||CanItEdit|1.00 (12.15)|3.48 (6.41)|4.77 (3.53)|4.17 (3.88)|2.90 (4.80)|2.79 (6.07)|1.84 (9.32)|**11.90**(1.53)|
||ClassEval|1.00 (12.16)|3.65 (6.33)|5.08 (3.36)|4.63 (3.65)|3.24 (4.25)|3.16 (5.64)|1.70 (10.10)|**14.91**(1.25)|
||HumanEval+|1.00 (12.12)|3.43 (6.08)|4.59 (3.42)|4.21 (3.69)|2.46 (5.74)|2.55 (6.31)|2.19 (7.77)|**14.16**(1.21)|
||MBPP+|1.00 (12.13)|2.96 (7.00)|2.95 (4.97)|2.81 (5.21)|1.58 (8.71)|1.86 (8.43)|2.32 (6.65)|**10.12**(1.68)|
||LiveCode|1.00 (12.24)|2.60 (8.27)|2.41 (6.20)|2.51 (6.11)|1.31 (9.27)|1.80 (8.91)|2.34 (7.73)|**7.81**(2.37)|
|Coding|MultiPL-E C++|1.00 (12.13)|3.08 (7.00)|2.69 (5.44)|2.56 (5.76)|1.58 (8.33)|2.28 (7.09)|2.12 (7.56)|**9.03**(1.92)|
||MultiPL-E Rust|1.00 (12.13)|2.88 (7.51)|2.50 (6.21)|2.40 (6.48)|1.63 (8.81)|1.93 (8.41)|1.86 (8.14)|**8.55**(2.05)|
||MultiPL-E Java|1.00 (11.99)|3.09 (7.24)|3.19 (4.99)|3.05 (5.23)|1.93 (7.37)|2.31 (7.22)|2.04 (7.71)|**10.46**(1.67)|
||MultiPL-E Go|1.00 (11.97)|3.00 (7.20)|2.68 (5.50)|2.52 (5.86)|1.69 (7.79)|2.40 (6.77)|1.95 (7.90)|**9.24**(1.77)|
||MultiPL-E TS|1.00 (11.96)|2.95 (7.26)|2.29 (6.50)|2.21 (6.68)|1.35 (10.09)|1.77 (9.09)|1.92 (7.96)|**8.33**(1.99)|
||MultiPL-E Bash|1.00 (12.14)|2.58 (8.06)|1.86 (7.79)|1.77 (8.10)|1.39 (9.55)|1.71 (9.06)|1.54 (9.89)|**5.17**(3.10)|
||InfiBench|1.00 (12.14)|2.77 (7.26)|2.70 (5.99)|2.48 (6.49)|1.68 (8.14)|2.08 (7.73)|1.70 (9.75)|**6.64**(2.93)|
|General QA|StackEval|1.00 (12.14)|2.85 (7.24)|2.71 (6.11)|2.50 (6.40)|1.76 (7.95)|2.14 (7.63)|1.61 (10.71)|**6.21**(3.24)|
||MT-Bench|1.00 (12.13)|2.93 (6.96)|2.79 (5.30)|2.49 (5.94)|1.80 (7.48)|2.09 (7.29)|1.66 (9.94)|**6.16**(3.03)|




_Table 28._ Per-benchmark results on InternLM3-8B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (7.33)|2.37 (6.78)|2.92 (3.65)|2.73 (3.79)|1.98 (4.77)|2.38 (4.81)|1.62 (6.37)|**4.59**(2.47)|
|In-Domain|Synth|1.00 (7.36)|2.26 (6.97)|2.55 (3.88)|2.46 (4.09)|1.54 (5.79)|2.24 (4.94)|2.11 (5.15)|**6.31**(1.83)|
||Agent|1.00 (7.43)|2.56 (6.92)|3.76 (3.37)|3.45 (3.40)|2.42 (4.51)|2.45 (4.68)|2.08 (5.25)|**5.68**(3.38)|
||QA|1.00 (7.49)|2.05 (8.65)|2.10 (5.08)|1.99 (5.09)|1.43 (6.39)|2.04 (5.54)|1.61 (6.63)|**3.62**(3.50)|
||CanItEdit|1.00 (7.22)|2.29 (7.13)|6.88 (1.48)|5.81 (1.75)|4.04 (2.18)|3.31 (3.32)|2.08 (5.44)|**10.12**(1.29)|
||ClassEval|1.00 (7.39)|2.33 (7.06)|4.00 (2.54)|3.77 (2.69)|2.48 (3.59)|2.80 (4.02)|1.85 (5.61)|**7.27**(1.60)|
||HumanEval+|1.00 (7.35)|2.20 (7.55)|3.73 (2.91)|3.60 (3.00)|2.02 (4.81)|2.46 (4.58)|2.21 (4.83)|**8.55**(1.48)|
||MBPP+|1.00 (7.26)|2.06 (7.85)|2.73 (3.65)|2.71 (3.68)|1.45 (6.05)|1.99 (5.47)|2.35 (4.49)|**7.36**(1.62)|
||LiveCode|1.00 (7.37)|1.86 (8.79)|2.66 (3.72)|2.75 (3.55)|1.51 (5.78)|1.96 (5.53)|2.55 (4.14)|**7.26**(1.54)|
|Coding|MultiPL-E C++|1.00 (7.19)|2.26 (6.94)|2.50 (3.93)|2.42 (4.03)|1.50 (5.78)|2.22 (4.99)|2.01 (5.16)|**5.92**(1.87)|
||MultiPL-E Rust|1.00 (7.17)|2.65 (6.27)|3.54 (2.85)|3.31 (2.98)|2.23 (4.04)|2.64 (4.19)|1.81 (5.56)|**7.63**(1.52)|
||MultiPL-E Java|1.00 (7.15)|2.52 (6.44)|4.06 (2.54)|3.77 (2.73)|2.33 (3.86)|2.75 (4.08)|1.80 (5.71)|**7.44**(1.61)|
||MultiPL-E Go|1.00 (7.15)|2.10 (7.49)|2.61 (3.86)|2.47 (4.07)|1.69 (5.29)|2.37 (4.75)|1.85 (5.67)|**6.35**(1.79)|
||MultiPL-E TS|1.00 (7.35)|2.43 (6.69)|2.78 (3.74)|2.61 (3.88)|1.66 (5.49)|2.22 (5.04)|1.93 (5.19)|**6.87**(1.74)|
||MultiPL-E Bash|1.00 (7.15)|2.21 (7.58)|2.61 (3.89)|2.50 (4.03)|1.75 (5.19)|2.29 (4.95)|1.63 (6.29)|**5.08**(2.29)|
||InfiBench|1.00 (7.24)|2.28 (7.47)|2.52 (4.42)|2.32 (4.63)|1.70 (5.87)|2.16 (5.33)|1.66 (6.12)|**4.50**(2.67)|
|General QA|StackEval|1.00 (7.20)|2.22 (7.20)|2.13 (4.62)|2.01 (4.96)|1.44 (6.04)|2.02 (5.60)|1.56 (6.42)|**3.84**(3.01)|
||MT-Bench|1.00 (7.32)|2.11 (7.66)|1.87 (5.48)|1.75 (5.85)|1.29 (7.21)|1.94 (5.83)|1.52 (6.92)|**3.25**(3.89)|



_Table 29._ Per-benchmark results on EXAONE-3.5-7.8B. 

|**Category**|**Benchmark**|**Autoregressive**|**TLI**|**SuffixTree**|**SAM Decoding**|**Prompt Lookup**|**Lookahead**|**REST**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
||Edits|1.00 (6.10)|2.59 (5.66)|2.64 (3.45)|2.47 (3.73)|1.81 (4.50)|2.30 (4.43)|1.60 (5.63)|**5.19**(2.02)|
|In-Domain|Synth|1.00 (6.29)|2.52 (5.75)|2.32 (3.65)|2.27 (3.75)|1.44 (5.13)|2.18 (4.49)|2.05 (4.33)|**6.38**(1.60)|
||Agent|1.00 (6.20)|2.63 (5.88)|2.49 (3.58)|2.42 (3.63)|1.65 (4.68)|2.31 (4.40)|1.94 (4.73)|**5.10**(3.04)|
||QA|1.00 (6.02)|2.18 (7.12)|1.97 (4.26)|1.89 (4.42)|1.31 (5.64)|1.99 (4.91)|1.65 (5.40)|**3.51**(2.95)|
||CanItEdit|1.00 (6.12)|3.23 (4.63)|5.19 (1.78)|4.53 (1.99)|3.26 (2.43)|3.00 (3.28)|1.97 (4.81)|**11.01**(1.00)|
||ClassEval|1.00 (7.46)|2.92 (4.95)|3.39 (2.54)|3.20 (2.71)|2.15 (3.50)|2.69 (3.70)|1.84 (4.90)|**8.75**(1.15)|
||HumanEval+|1.00 (5.99)|2.64 (5.73)|3.13 (2.91)|3.04 (2.97)|1.70 (4.53)|2.34 (4.23)|2.28 (4.01)|**8.56**(1.23)|
||MBPP+|1.00 (5.98)|2.41 (6.10)|2.53 (3.38)|2.51 (3.43)|1.38 (5.24)|2.03 (4.78)|2.32 (3.96)|**7.63**(1.34)|
||LiveCode|1.00 (6.04)|2.34 (6.45)|2.19 (3.85)|2.22 (3.77)|1.31 (5.60)|2.03 (4.87)|2.16 (4.24)|**6.19**(1.62)|
|Coding|MultiPL-E C++|1.00 (6.10)|2.80 (5.35)|2.44 (3.51)|2.33 (3.56)|1.53 (4.85)|2.24 (4.41)|1.95 (4.53)|**6.33**(1.55)|
||MultiPL-E Rust|1.00 (6.11)|2.93 (4.90)|3.11 (2.77)|2.92 (2.93)|1.93 (3.87)|2.46 (3.98)|1.98 (4.51)|**8.19**(1.24)|
||MultiPL-E Java|1.00 (6.11)|2.89 (5.21)|3.05 (2.90)|2.88 (2.99)|1.89 (3.96)|2.50 (4.03)|1.87 (4.80)|**7.89**(1.31)|
||MultiPL-E Go|1.00 (6.08)|2.73 (5.49)|2.34 (3.63)|2.20 (3.87)|1.52 (4.87)|2.24 (4.43)|1.87 (4.70)|**6.37**(1.51)|
||MultiPL-E TS|1.00 (6.11)|3.03 (5.20)|2.98 (2.98)|2.82 (3.12)|1.83 (4.17)|2.38 (4.17)|1.91 (4.69)|**8.87**(1.19)|
||MultiPL-E Bash|1.00 (7.55)|2.86 (5.28)|2.69 (3.13)|2.57 (3.32)|1.84 (4.05)|2.40 (4.09)|1.62 (5.40)|**6.44**(1.53)|
||InfiBench|1.00 (6.11)|2.43 (6.34)|2.23 (4.11)|2.08 (4.28)|1.50 (5.39)|2.08 (4.77)|1.62 (5.44)|**4.71**(2.26)|
|General QA|StackEval|1.00 (6.10)|2.34 (6.30)|1.97 (4.31)|1.88 (4.47)|1.39 (5.32)|2.07 (4.77)|1.55 (5.74)|**4.05**(2.43)|
||MT-Bench|1.00 (6.28)|2.39 (6.22)|1.77 (4.96)|1.71 (5.15)|1.28 (5.94)|1.88 (5.28)|1.45 (6.18)|**3.49**(3.28)|



_Table 30._ Zero-shot ablation matrix across all 17 target models.

| Target Model | Spancast | w/o GSC | w/o Rec. | w/o Cross-Grp | w/o Null-Key | w/o Spancast | Stage-0 | w/o Stage-1 | Level-1 | _B_=4 | _B_=8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| _3B to 9B Target Models_ | | | | | | | | | | | |
| SmolLM3-3B | 8.17 (1.08) | 7.58 (1.15) | 7.36 (1.20) | **8.18** (1.05) | 8.02 (1.06) | 7.82 (1.06) | 4.61 (1.75) | 7.23 (1.16) | 7.41 (1.13) | 7.23 (1.20) | 7.79 (1.12) |
| Phi-4-mini | **7.81** (1.30) | 7.27 (1.41) | 7.01 (1.43) | 7.76 (1.28) | 7.65 (1.29) | 7.45 (1.30) | 4.39 (2.12) | 6.88 (1.40) | 7.11 (1.36) | 6.96 (1.45) | 7.51 (1.33) |
| Falcon3-7B | **8.30** (1.50) | 7.84 (1.56) | 7.48 (1.62) | 8.27 (1.49) | 8.09 (1.51) | 7.95 (1.51) | 4.59 (2.53) | 7.32 (1.62) | 7.59 (1.57) | 7.38 (1.69) | 7.96 (1.56) |
| OLMo-2-7B | **6.79** (1.80) | 6.36 (1.89) | 6.16 (1.98) | 6.76 (1.80) | 6.62 (1.80) | 6.51 (1.81) | 3.75 (3.05) | 6.01 (1.94) | 6.13 (1.91) | 5.96 (2.07) | 6.43 (1.90) |
| EXAONE-3.5-7.8B | **6.59** (1.79) | 6.18 (1.87) | 6.00 (1.94) | 6.56 (1.78) | 6.45 (1.81) | 6.41 (1.78) | 3.65 (2.96) | 5.81 (1.94) | 6.05 (1.87) | 5.75 (2.03) | 6.25 (1.88) |
| Qwen3-8B | 6.98 (1.90) | 6.60 (2.13) | 6.36 (2.14) | **7.00** (1.90) | 6.86 (1.92) | 6.81 (1.95) | 3.95 (3.08) | 6.29 (2.02) | 6.36 (1.98) | 6.10 (2.15) | 6.60 (1.98) |
| Llama-3.1-8B | **7.49** (1.64) | 6.96 (1.70) | 6.74 (1.84) | 7.45 (1.61) | 7.30 (1.63) | 7.12 (1.67) | 4.08 (2.68) | 6.57 (1.73) | 6.74 (1.70) | 6.57 (1.78) | 7.13 (1.65) |
| OpenCoder-8B | 8.15 (1.52) | 7.32 (1.79) | 7.06 (1.85) | 8.03 (1.53) | **8.22** (1.47) | 7.62 (1.57) | 4.67 (2.54) | 7.17 (1.65) | 7.41 (1.63) | 7.27 (1.75) | 7.82 (1.61) |
| Granite-3.3-8B | **8.12** (1.88) | 7.62 (2.01) | 7.38 (2.01) | 8.07 (1.86) | 7.94 (1.86) | 7.81 (1.92) | 4.52 (3.10) | 7.15 (2.02) | 7.41 (1.96) | 7.11 (2.11) | 7.70 (1.94) |
| InternLM3-8B | 6.20 (2.17) | 5.92 (2.29) | 5.67 (2.37) | **6.21** (2.17) | 6.15 (2.15) | 6.02 (2.21) | 3.63 (3.45) | 5.57 (2.33) | 5.78 (2.30) | 5.51 (2.43) | 5.93 (2.27) |
| Yi-1.5-9B | **9.17** (1.75) | 8.56 (1.86) | 8.32 (1.91) | 9.09 (1.75) | 8.99 (1.74) | 8.76 (1.76) | 5.39 (2.84) | 8.07 (1.89) | 8.50 (1.82) | 8.22 (1.97) | 8.87 (1.79) |
| _14B to 32B Target Models_ | | | | | | | | | | | |
| Qwen3-14B | 7.17 (2.93) | 6.80 (3.03) | 6.58 (3.10) | **7.25** (2.83) | 7.06 (2.87) | 7.01 (2.98) | 4.14 (4.70) | 6.50 (3.05) | 6.56 (3.02) | 6.30 (3.27) | 6.79 (3.00) |
| StarCoder2-15B | **9.02** (2.41) | 8.40 (2.66) | 8.12 (2.71) | 9.00 (2.38) | 8.81 (2.32) | 8.56 (2.46) | 4.96 (4.20) | 7.90 (2.66) | 8.15 (2.59) | 8.00 (2.78) | 8.65 (2.55) |
| Gemma-3-27B | **10.31** (4.35) | 9.71 (4.49) | 9.27 (4.65) | 10.19 (4.25) | 10.04 (4.30) | 9.82 (4.52) | 6.21 (7.01) | 9.09 (4.58) | 9.56 (4.52) | 9.37 (4.84) | 10.02 (4.46) |
| Muse-Glimmer | **7.61** (5.80) | 7.17 (6.07) | 7.06 (6.15) | **7.61** (5.67) | 7.45 (5.62) | 7.38 (5.87) | 4.71 (9.11) | 6.92 (6.08) | 7.08 (6.05) | 6.82 (6.60) | 7.30 (6.07) |
| Qwen2.5-32B | **6.88** (5.68) | 6.48 (5.95) | 6.26 (6.19) | 6.86 (5.61) | 6.72 (5.60) | 6.61 (5.85) | 3.82 (9.73) | 6.13 (6.09) | 6.26 (6.03) | 6.03 (6.41) | 6.52 (5.90) |
| GLM-4-32B | **7.83** (5.33) | 7.44 (5.63) | 7.18 (5.73) | 7.80 (5.25) | 7.66 (5.25) | 7.56 (5.42) | 4.51 (8.90) | 6.99 (5.69) | 7.14 (5.64) | 6.93 (6.04) | 7.47 (5.56) |
| **17-Model Mean** | **7.80** (2.64) | 7.31 (2.79) | 7.06 (2.87) | 7.77 (2.60) | 7.65 (2.60) | 7.48 (2.68) | 4.45 (4.34) | 6.92 (2.81) | 7.13 (2.77) | 6.91 (2.97) | 7.46 (2.74) |




_Table 31._ In-Domain architectural ablation breakdown across all 17 target models.

| Target Model | Spancast | w/o GSC | w/o Recurrence | w/o Cross-Grp | w/o Null-Key | w/o Spancast Blocks |
|---|---|---|---|---|---|---|
| _3B to 9B Target Models_ | | | | | | |
| SmolLM3-3B | **7.00** (1.38) | 6.48 (1.49) | 6.34 (1.53) | 6.95 (1.37) | 6.93 (1.29) | 6.65 (1.36) |
| Phi-4-mini | **6.48** (1.86) | 6.12 (2.10) | 5.92 (2.01) | 6.46 (1.80) | 6.45 (1.76) | 6.28 (1.85) |
| Falcon3-7B | 6.67 (1.95) | 6.34 (2.17) | 6.18 (2.17) | **6.71** (1.98) | 6.60 (1.90) | 6.50 (2.01) |
| OLMo-2-7B | 4.85 (2.42) | 4.59 (2.64) | 4.43 (2.81) | **4.89** (2.46) | 4.80 (2.35) | 4.68 (2.45) |
| EXAONE-3.5-7.8B | **5.05** (2.40) | 4.80 (2.57) | 4.66 (2.63) | **5.05** (2.38) | 5.03 (2.31) | 4.95 (2.40) |
| Qwen3-8B | **4.84** (2.75) | 4.62 (3.03) | 4.47 (3.03) | 4.81 (2.72) | **4.84** (2.60) | 4.75 (2.84) |
| Llama-3.1-8B | **6.45** (2.09) | 5.99 (2.27) | 5.82 (2.38) | 6.34 (2.10) | 6.34 (1.93) | 6.16 (2.10) |
| OpenCoder-8B | **7.51** (2.06) | 7.14 (2.27) | 6.90 (2.33) | 7.43 (1.98) | 7.46 (1.77) | 7.28 (1.99) |
| Granite-3.3-8B | **6.06** (2.52) | 5.70 (2.83) | 5.53 (2.72) | 6.01 (2.48) | 5.94 (2.35) | 5.89 (2.64) |
| InternLM3-8B | **5.05** (2.79) | 4.79 (2.97) | 4.63 (3.11) | 4.99 (2.77) | 4.95 (2.65) | 4.86 (2.79) |
| Yi-1.5-9B | **7.76** (2.20) | 7.24 (2.44) | 7.07 (2.45) | 7.67 (2.19) | 7.70 (2.03) | 7.48 (2.16) |
| _14B to 32B Target Models_ | | | | | | |
| Qwen3-14B | **5.13** (3.97) | 4.82 (4.17) | 4.68 (4.32) | 5.11 (3.87) | 5.04 (3.78) | 4.98 (4.10) |
| StarCoder2-15B | 8.42 (3.42) | 8.05 (3.90) | 7.79 (3.86) | **8.54** (3.24) | 8.24 (2.83) | 7.99 (3.44) |
| Gemma-3-27B | **6.26** (6.60) | 5.85 (6.88) | 5.61 (7.00) | 6.21 (6.39) | 6.20 (6.33) | 6.00 (6.71) |
| Muse-Glimmer | **7.05** (6.54) | 6.45 (6.99) | 6.50 (7.11) | 6.89 (6.43) | 6.77 (6.13) | 6.70 (6.69) |
| Qwen2.5-32B | **5.39** (7.71) | 5.06 (8.21) | 4.88 (8.56) | 5.37 (7.60) | 5.33 (7.15) | 5.20 (7.96) |
| GLM-4-32B | **5.28** (7.29) | 5.00 (7.68) | 4.87 (7.80) | 5.25 (7.16) | 5.24 (7.01) | 5.14 (7.28) |
| **17-Model Mean** | **6.19** (3.53) | 5.82 (3.80) | 5.66 (3.87) | 6.16 (3.47) | 6.11 (3.30) | 5.97 (3.58) |



_Table 32._ Coding architectural ablation breakdown across all 17 target models.

| Target Model | Spancast | w/o GSC | w/o Recurrence | w/o Cross-Grp | w/o Null-Key | w/o Spancast Blocks |
|---|---|---|---|---|---|---|
| _3B to 9B Target Models_ | | | | | | |
| SmolLM3-3B | 9.45 (0.84) | 8.73 (0.93) | 8.45 (0.96) | **9.47** (0.81) | 9.24 (0.84) | 9.03 (0.83) |
| Phi-4-mini | **9.24** (0.92) | 8.53 (1.00) | 8.22 (1.04) | 9.17 (0.91) | 9.01 (0.94) | 8.74 (0.93) |
| Falcon3-7B | **9.92** (1.09) | 9.31 (1.14) | 8.81 (1.21) | 9.85 (1.09) | 9.61 (1.15) | 9.43 (1.12) |
| OLMo-2-7B | **8.33** (1.29) | 7.78 (1.35) | 7.53 (1.42) | 8.28 (1.28) | 8.10 (1.32) | 7.96 (1.30) |
| EXAONE-3.5-7.8B | **7.84** (1.33) | 7.30 (1.40) | 7.09 (1.46) | 7.79 (1.32) | 7.63 (1.38) | 7.58 (1.35) |
| Qwen3-8B | 8.68 (1.27) | 8.17 (1.47) | 7.84 (1.49) | **8.73** (1.28) | 8.49 (1.33) | 8.46 (1.31) |
| Llama-3.1-8B | **8.66** (1.26) | 8.03 (1.31) | 7.75 (1.44) | 8.64 (1.21) | 8.42 (1.29) | 8.21 (1.30) |
| OpenCoder-8B | 9.38 (1.12) | 8.23 (1.46) | 7.91 (1.50) | 9.25 (1.13) | **9.57** (1.11) | 8.66 (1.21) |
| Granite-3.3-8B | **9.95** (1.32) | 9.31 (1.40) | 9.00 (1.44) | 9.90 (1.30) | 9.72 (1.34) | 9.53 (1.34) |
| InternLM3-8B | 7.26 (1.67) | 6.93 (1.77) | 6.59 (1.85) | **7.28** (1.67) | 7.21 (1.69) | 7.04 (1.72) |
| Yi-1.5-9B | **11.00** (1.23) | 10.22 (1.32) | 9.94 (1.36) | 10.91 (1.22) | 10.74 (1.25) | 10.46 (1.27) |
| _14B to 32B Target Models_ | | | | | | |
| Qwen3-14B | 8.88 (1.99) | 8.42 (2.09) | 8.13 (2.13) | **9.01** (1.88) | 8.74 (1.97) | 8.69 (2.02) |
| StarCoder2-15B | **9.97** (1.87) | 9.22 (2.06) | 8.89 (2.13) | 9.92 (1.88) | 9.73 (1.92) | 9.43 (1.94) |
| Gemma-3-27B | **13.56** (2.31) | 12.76 (2.46) | 12.16 (2.58) | 13.38 (2.28) | 13.15 (2.33) | 12.86 (2.55) |
| Muse-Glimmer | 9.07 (4.14) | 8.58 (4.46) | 8.41 (4.48) | **9.12** (4.06) | 8.91 (4.09) | 8.83 (4.22) |
| Qwen2.5-32B | **8.19** (4.18) | 7.70 (4.38) | 7.44 (4.59) | 8.18 (4.11) | 7.98 (4.26) | 7.84 (4.35) |
| GLM-4-32B | **9.83** (3.59) | 9.33 (3.93) | 8.99 (3.98) | 9.80 (3.54) | 9.59 (3.59) | 9.47 (3.72) |
| **17-Model Mean** | **9.37** (1.85) | 8.74 (2.00) | 8.42 (2.06) | 9.33 (1.82) | 9.17 (1.87) | 8.95 (1.91) |




_Table 33._ General QA architectural ablation breakdown across all 17 target models.

| Target Model | Spancast | w/o GSC | w/o Recurrence | w/o Cross-Grp | w/o Null-Key | w/o Spancast Blocks |
|---|---|---|---|---|---|---|
| _3B to 9B Target Models_ | | | | | | |
| SmolLM3-3B | 5.05 (1.53) | 4.82 (1.55) | 4.74 (1.64) | **5.08** (1.52) | 4.99 (1.57) | 4.94 (1.52) |
| Phi-4-mini | **4.36** (1.94) | 4.17 (2.00) | 4.02 (2.08) | 4.32 (1.96) | 4.29 (1.96) | 4.29 (1.94) |
| Falcon3-7B | 4.56 (2.37) | 4.44 (2.30) | 4.30 (2.41) | **4.58** (2.27) | 4.51 (2.32) | 4.49 (2.25) |
| OLMo-2-7B | **3.69** (2.84) | 3.54 (2.83) | 3.46 (2.94) | 3.67 (2.80) | 3.62 (2.86) | 3.64 (2.80) |
| EXAONE-3.5-7.8B | **4.08** (2.65) | 3.93 (2.64) | 3.82 (2.77) | 4.05 (2.63) | 4.04 (2.72) | 4.04 (2.57) |
| Qwen3-8B | **3.62** (3.07) | 3.48 (3.35) | 3.41 (3.32) | 3.59 (3.06) | 3.58 (3.18) | 3.53 (3.10) |
| Llama-3.1-8B | **4.60** (2.42) | 4.36 (2.41) | 4.24 (2.62) | 4.57 (2.40) | 4.48 (2.48) | 4.42 (2.44) |
| OpenCoder-8B | **4.46** (2.26) | 4.25 (2.39) | 4.13 (2.46) | 4.34 (2.36) | 4.31 (2.37) | 4.27 (2.35) |
| Granite-3.3-8B | **4.13** (3.09) | 3.97 (3.16) | 3.88 (3.18) | 4.09 (3.09) | 4.08 (3.10) | 4.04 (3.10) |
| InternLM3-8B | 3.86 (3.19) | 3.73 (3.30) | 3.66 (3.30) | **3.91** (3.21) | 3.86 (3.19) | 3.80 (3.23) |
| Yi-1.5-9B | 4.33 (3.07) | 4.25 (3.10) | 4.07 (3.22) | **4.34** (3.10) | 4.29 (3.13) | 4.26 (3.03) |
| _14B to 32B Target Models_ | | | | | | |
| Qwen3-14B | 3.63 (4.95) | 3.50 (4.94) | 3.43 (5.02) | **3.64** (4.91) | 3.61 (4.99) | 3.54 (4.99) |
| StarCoder2-15B | **6.34** (3.07) | 5.89 (3.19) | 5.77 (3.30) | 6.24 (3.05) | 6.18 (3.10) | 6.12 (3.06) |
| Gemma-3-27B | **3.78** (8.85) | 3.66 (8.78) | 3.55 (9.12) | **3.78** (8.65) | 3.76 (8.81) | 3.74 (8.85) |
| Muse-Glimmer | **3.03** (10.88) | 2.94 (10.75) | 2.89 (10.96) | 3.01 (10.58) | 3.02 (10.58) | 2.99 (10.82) |
| Qwen2.5-32B | **4.06** (8.48) | 3.90 (8.71) | 3.76 (8.94) | 4.02 (8.45) | 4.00 (8.44) | 3.97 (8.53) |
| GLM-4-32B | **3.88** (9.07) | 3.74 (9.12) | 3.62 (9.40) | 3.87 (8.96) | 3.81 (9.00) | 3.78 (9.15) |
| **17-Model Mean** | **4.20** (4.34) | 4.03 (4.38) | 3.93 (4.51) | 4.18 (4.29) | 4.14 (4.34) | 4.11 (4.34) |




## F. Output Verification

Under bfloat16 precision, batched tree verification differs in floating-point accumulation order from single-token decoding, which can flip argmax selections on near-tied logits over long sequences. Scoring every generated sequence through a teacher-forced pass of the target model quantifies output agreement across all targets and benchmarks in Tables 34 to 36. 

Across more than 35M generated tokens spanning 17 target models, Spancast averages 99.76% top-1 agreement and stays within 0.02 percentage points of unaccelerated Autoregressive decoding on every target, with matching tail logprobability gaps across every Qwen3-8B benchmark and identical baseline bfloat16 variation shared across Autoregressive and speculative decoding. 

_Table 34._ Output verification on Qwen3-8B. Each generated sequence is scored through a teacher-forced forward pass of Qwen3-8B. 

|**Method**|**Total Tokens**|**Top-1 Match (%)**|**Gap**_>_**0.25 (%)**|**Gap**_>_**0.50 (%)**|**Max Gap**|**Seq Match (%)**|
|---|---|---|---|---|---|---|
|Autoregressive|2,622,878|99.770|0.0032|0.0007|1.75|100.0|
|SPS|2,545,524|99.764|0.0033|0.0004|1.25|35.1|
|TLI|2,542,934|99.765|0.0040|0.0007|2.50|35.0|
|DFlash|2,607,907|99.767|0.0037|0.0008|2.25|85.5|
|EAGLE-3|2,605,544|99.769|0.0033|0.0007|1.75|89.7|
|SuffixTree|2,536,954|99.764|0.0037|0.0007|2.25|34.4|
|SAM Decoding|2,545,605|99.768|0.0037|0.0007|2.50|34.6|
|Prompt Lookup|2,601,862|99.767|0.0034|0.0005|1.75|81.1|
|Lookahead|2,542,085|99.766|0.0033|0.0006|2.25|35.0|
|REST|2,546,461|99.762|0.0033|0.0004|1.25|34.8|
|Medusa|2,536,455|99.768|0.0034|0.0005|1.50|35.3|
|EAGLE-2|2,542,260|99.763|0.0041|0.0007|2.50|35.0|
|Transformer|2,541,718|99.768|0.0032|0.0005|2.25|35.4|
|**Spancast**|2,544,641|99.764|0.0035|0.0005|2.25|34.6|



_Table 35._ Per-benchmark token-level top-1 agreement (%) on Qwen3-8B. 

|**Category**|**Benchmark**|**AR**|**SPS**|**TLI**|**DFlash**|**EAGLE-3**|**SuffixTree**|**SAM**|**Lookup**|**Lookahead**|**REST**|**Medusa**|**EAGLE-2**|**Transformer**|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
||Edits|99.81|99.82|99.81|99.81|99.81|99.80|99.80|99.81|99.81|99.80|99.81|99.80|99.81|99.82|
||Synth|99.83|99.82|99.82|99.81|99.83|99.82|99.82|99.83|99.84|99.82|99.83|99.84|99.83|99.83|
|In-Domain|Agent|99.81|99.79|99.79|99.83|99.81|99.80|99.79|99.81|99.79|99.77|99.81|99.80|99.80|99.82|
||QA|99.71|99.69|99.71|99.70|99.70|99.70|99.71|99.69|99.68|99.70|99.69|99.70|99.70|99.70|
||CanItEdit|99.97|99.98|99.98|99.97|99.97|99.97|99.98|99.98|99.98|99.98|99.97|99.98|99.98|99.98|
||ClassEval|99.91|99.91|99.92|99.91|99.91|99.91|99.91|99.91|99.91|99.91|99.91|99.92|99.92|99.93|
||HumanEval+|99.93|99.92|99.93|99.94|99.94|99.91|99.89|99.94|99.92|99.90|99.90|99.91|99.89|99.89|
||MBPP+|99.86|99.87|99.86|99.86|99.86|99.87|99.87|99.86|99.87|99.88|99.88|99.88|99.87|99.88|
||LiveCode|99.90|99.86|99.87|99.90|99.90|99.89|99.88|99.90|99.87|99.89|99.89|99.87|99.87|99.89|
|Coding|MultiPL-E C++|99.94|99.93|99.95|99.94|99.93|99.92|99.94|99.94|99.93|99.93|99.92|99.94|99.95|99.93|
||MultiPL-E Rust|99.94|99.96|99.96|99.95|99.95|99.93|99.94|99.95|99.94|99.95|99.95|99.95|99.95|99.92|
||MultiPL-E Java|99.95|99.94|99.94|99.93|99.95|99.92|99.92|99.92|99.93|99.94|99.94|99.93|99.93|99.92|
||MultiPL-E Go|99.94|99.93|99.93|99.94|99.94|99.94|99.94|99.94|99.94|99.94|99.93|99.92|99.93|99.93|
||MultiPL-E TS|99.95|99.94|99.96|99.95|99.95|99.94|99.96|99.95|99.95|99.96|99.95|99.96|99.94|99.95|
||MultiPL-E Bash|99.91|99.92|99.90|99.90|99.90|99.91|99.92|99.90|99.91|99.91|99.93|99.93|99.91|99.92|
||InfiBench|99.73|99.71|99.73|99.72|99.73|99.71|99.73|99.73|99.73|99.72|99.73|99.71|99.72|99.71|
|General QA|StackEval|99.70|99.69|99.69|99.69|99.69|99.69|99.70|99.69|99.69|99.68|99.69|99.69|99.70|99.69|
||MT-Bench|99.73|99.69|99.65|99.73|99.73|99.66|99.68|99.73|99.71|99.63|99.74|99.71|99.74|99.71|




_Table 36._ Cross-family output verification across all 17 target models. Each cell reports token-level top-1 agreement (%) with the percentage of tokens whose log-probability gap exceeds 0.50 nats in parentheses. 

|**Target Model**|Autoregressive|TLI|SuffixTree|SAM Decoding|Prompt Lookup|Lookahead|REST|Transformer|**Spancast**|
|---|---|---|---|---|---|---|---|---|---|
|_3B–9B Target Models_||||||||||
|SmolLM3-3B|99.77% (0.0002)|99.76% (0.0001)|99.76% (0.0001)|99.77% (0.0000)|99.77% (0.0000)|99.76% (0.0001)|99.76% (0.0001)|99.77% (0.0001)|99.76% (0.0002)|
|Phi-4-mini|99.53% (0.0374)|99.53% (0.0373)|99.52% (0.0375)|99.53% (0.0345)|99.53% (0.0382)|99.53% (0.0383)|99.52% (0.0373)|99.53% (0.0388)|99.52% (0.0384)|
|Falcon3-7B|99.85% (0.0000)|99.85% (0.0000)|99.85% (0.0001)|99.85% (0.0001)|99.85% (0.0000)|99.84% (0.0000)|99.84% (0.0000)|99.85% (0.0001)|99.85% (0.0000)|
|OLMo-2-7B|99.76% (0.0000)|99.76% (0.0002)|99.76% (0.0001)|99.76% (0.0001)|99.76% (0.0001)|99.75% (0.0001)|99.76% (0.0001)|99.75% (0.0001)|99.75% (0.0002)|
|EXAONE-3.5-7.8B|99.55% (0.1826)|99.57% (0.1764)|99.56% (0.1774)|99.56% (0.1784)|99.56% (0.1818)|99.56% (0.1762)|99.56% (0.1784)|99.56% (0.1799)|99.56% (0.1781)|
|Qwen3-8B|99.77% (0.0007)|99.77% (0.0007)|99.76% (0.0007)|99.77% (0.0007)|99.77% (0.0005)|99.77% (0.0006)|99.76% (0.0004)|99.77% (0.0005)|99.76% (0.0005)|
|Llama-3.1-8B|99.83% (0.0000)|99.83% (0.0001)|99.84% (0.0001)|99.83% (0.0001)|99.83% (0.0000)|99.83% (0.0001)|99.83% (0.0001)|99.84% (0.0001)|99.83% (0.0002)|
|OpenCoder-8B|99.87% (0.0000)|99.87% (0.0000)|99.87% (0.0000)|99.86% (0.0000)|99.87% (0.0000)|99.86% (0.0000)|99.87% (0.0000)|99.86% (0.0000)|99.87% (0.0000)|
|Granite-3.3-8B|99.75% (0.0009)|99.78% (0.0007)|99.77% (0.0004)|99.77% (0.0005)|99.76% (0.0008)|99.77% (0.0004)|99.77% (0.0005)|99.78% (0.0006)|99.77% (0.0008)|
|InternLM3-8B|99.84% (0.0000)|99.83% (0.0001)|99.83% (0.0000)|99.84% (0.0001)|99.84% (0.0000)|99.83% (0.0000)|99.84% (0.0000)|99.83% (0.0002)|99.84% (0.0000)|
|Yi-1.5-9B|99.74% (0.0015)|99.73% (0.0027)|99.73% (0.0019)|99.73% (0.0022)|99.73% (0.0019)|99.73% (0.0024)|99.72% (0.0016)|99.73% (0.0020)|99.73% (0.0021)|
|_14B–32B Target Models_||||||||||
|Qwen3-14B|99.76% (0.0003)|99.76% (0.0001)|99.76% (0.0003)|99.75% (0.0004)|99.88% (0.0001)|99.76% (0.0005)|99.75% (0.0004)|99.76% (0.0005)|99.76% (0.0003)|
|StarCoder2-15B|99.91% (0.0000)|99.91% (0.0001)|99.91% (0.0000)|99.91% (0.0000)|99.91% (0.0000)|99.91% (0.0000)|99.91% (0.0000)|99.91% (0.0000)|99.91% (0.0000)|
|Gemma-3-27B|99.80% (0.0009)|99.80% (0.0007)|99.81% (0.0008)|99.81% (0.0011)|99.80% (0.0009)|99.80% (0.0008)|99.81% (0.0008)|99.81% (0.0007)|99.80% (0.0007)|
|Muse-Glimmer|99.63% (0.0180)|99.64% (0.0198)|99.64% (0.0178)|99.64% (0.0165)|99.65% (0.0177)|99.64% (0.0187)|99.63% (0.0182)|99.63% (0.0186)|99.63% (0.0192)|
|Qwen2.5-32B|99.79% (0.0002)|99.78% (0.0003)|99.78% (0.0002)|99.79% (0.0001)|99.88% (0.0003)|99.79% (0.0004)|99.79% (0.0003)|99.79% (0.0001)|99.79% (0.0002)|
|GLM-4-32B|99.81% (0.0003)|99.81% (0.0005)|99.81% (0.0003)|99.81% (0.0004)|99.82% (0.0006)|99.81% (0.0005)|99.82% (0.0004)|99.81% (0.0005)|99.82% (0.0004)|
|**17-Model Mean**|99.76% (0.0143)|99.76% (0.0141)|99.76% (0.0140)|99.76% (0.0138)|99.78% (0.0143)|99.76% (0.0141)|99.76% (0.0140)|99.76% (0.0143)|99.76% (0.0142)|



## G. Qualitative Case Studies

Aggregate acceptance metrics summarize average speedups across suites, yet individual decoding traces reveal why architectural families diverge in practice. Table 37 and Figures 11 to 15 examine five complementary Qwen3-8B regimes spanning high-reuse code refactoring, low-reuse algorithmic synthesis, statically typed systems code, mixed prose-to-code switching, and out-of-window context extrapolation. Across Figures 11 to 15, (a) shows the full Spancast output with alternating shading and vertical dividers separating consecutive verification steps and _⋆_ marking Stage-2 branch rescues, while (b) aligns verification-step timelines across all methods with dark borders marking steps of at least ten accepted tokens and asterisks marking target-coupled baselines. 

_Table 37._ Quantitative summary for all methods across the five Qwen3-8B case studies in Figures 11 to 15, reporting _τ_ with ITL (ms/tok) in parentheses. Column headers list input length, output length, and prompt 3-gram overlap. Bold marks best and underline marks second best _τ_ per case, and asterisks mark target-coupled baselines.

| Method | CanItEdit Figure 11 (421 / 264 / 0.81) | LiveCodeBench Figure 12 (532 / 175 / 0.12) | MultiPL-E Rust Figure 13 (142 / 172 / 0.56) | InfiBench Figure 14 (451 / 136 / 0.86) | Agent Boundary Figure 15 (5,592 / 277 / 0.48) |
|---|---|---|---|---|---|
| **Spancast (98.6M)** | **14.61** (0.70) | **8.00** (1.27) | **9.61** (0.92) | **12.36** (0.84) | 1.12 (10.96) |
| DFlash (1.05B)* | 9.14 (0.89) | 6.77 (1.26) | 8.95 (0.92) | 6.85 (1.22) | **3.61** (3.11) |
| Transformer (100M) | 11.95 (0.82) | 6.56 (1.51) | 8.24 (1.26) | 9.07 (1.08) | 1.05 (12.91) |
| EAGLE-2 (252M)* | 5.41 (3.02) | 5.53 (3.01) | 4.89 (3.31) | 5.07 (3.20) | 3.23 (5.87) |
| Medusa (3.20B)* | 2.56 (4.78) | 3.78 (3.20) | 2.58 (4.76) | 2.29 (5.36) | 2.56 (5.72) |
| EAGLE-3 (400M)* | 2.66 (3.19) | 2.52 (3.35) | 2.12 (4.02) | 3.29 (2.61) | 2.17 (5.45) |
| SPS (600M) | 5.62 (2.93) | 4.76 (3.53) | 5.03 (3.57) | 5.44 (3.05) | 3.58 (6.02) |
| TLI (500M) | 5.35 (2.76) | 4.83 (3.09) | 5.00 (3.13) | 4.86 (3.27) | 3.22 (5.46) |
| SuffixTree (0) | 5.60 (1.55) | 2.20 (4.05) | 3.04 (3.04) | 6.80 (1.31) | 2.72 (4.20) |
| SAM Decoding (0) | 4.70 (1.86) | 2.23 (3.99) | 3.00 (2.87) | 5.67 (1.58) | 2.52 (4.61) |
| Prompt Lookup (0) | 3.81 (2.02) | 1.33 (5.93) | 2.04 (3.81) | 4.66 (1.66) | 1.83 (5.75) |
| Lookahead (0) | 3.76 (2.71) | 1.67 (6.02) | 2.31 (4.47) | 3.32 (3.02) | 2.52 (5.00) |
| REST (0) | 1.49 (6.00) | 2.35 (3.83) | 1.39 (6.52) | 1.64 (5.30) | 2.01 (5.73) |
| Autoregressive | 1.00 (6.63) | 1.00 (6.47) | 1.00 (6.28) | 1.00 (6.60) | 1.00 (9.12) |



**Structural horizon ceilings in high-reuse code refactoring.** Figure 11 contrasts all methods on a high-reuse Python class refactoring from CanItEdit. Stage-2 branch rescues in (a) bridge copied class definitions and newly edited method signatures inside single verification steps, whereas (b) exposes the horizon ceiling of every competing family. Target-coupled DFlash hits the 16-token block cap and splits Spancast’s longest spans into shorter blocks, sequential drafters saturate at shallow depths and produce dense grids, and retrieval baselines match verbatim class headers before fragmenting into single-token stripes at every refactored signature. 


**Branch rescues under low-reuse algorithmic synthesis.** Figure 12 examines the opposite regime on a low-reuse dynamic-programming solution from LiveCodeBench. Once retrieval baselines copy the short opening signature, SuffixTree, SAM Decoding, and Prompt Lookup collapse into near-single-token decoding across the remaining body. In (a), Stage-2 branch rescues cluster on high-entropy algorithmic decisions inside the recurrence body, including table initialization, index offsets, subscripts, and control keywords. Resolving local disagreements inside the masked parallel tree sustains multi-token spans across novel code, finishing ahead of both DFlash and the matched Transformer. 

**Cross-language systems code and mixed prose-to-code switching.** Figures 13 and 14 test whether long parallel horizons persist outside Python and across natural-language transitions. On the statically typed Rust solution in Figure 13, Spancast absorbs full docstring spans and transitions into the novel iterator and pattern-matching body through Stage-2 rescues on loop binders and match arms, whereas retrieval baselines stall at function entry. On the InfiBench answer in Figure 14, which alternates between prose headings and React Native JSX snippets, Spancast maintains multi-token spans across both modalities and outpaces every neural and retrieval baseline in Table 37. 

**Explicit out-of-window context boundary.** Figure 15 isolates the primary failure mode on a coding-agent example whose input context exceeds the 2,048-token drafter training window by 2.7 times. Both Spancast and the matched Transformer degrade uniformly toward single-token verification throughout the generated patch, confirming that the breakdown originates in out-of-window rotary position extrapolation rather than recurrent state tracking. On the same input, long-context neural drafters and context-agnostic retrieval baselines continue matching long spans across the structured patch body, suggesting extended-context training or rotary frequency scaling as a natural direction for future work. 



````text
(a) Spancast Step-by-Step Decoding Trace (CanItEdit)
18 steps (τ = 14.61)
``` py \n from  typing  import  List ,  Union \n\n class  Manager
:\n      def  __ init __( self ,  name :  str ,
 direct _reports :  List [ Union [" Manager ",  " IC "]
]):\n          self .name  =  name \n          self .team  =  direct
_reports \n    \n      def  find _manager _n (self ,  name :  str
,  n :  int )  ->  List [str ]:\n          all _man
agers _names  =  []\n          for  direct _report  in  self .team :\n
             if  isinstance (d irect _report ,  Manager ):\n                  all _man
agers _names .extend (d irect _report .find _manager _n _help (name ,
 n ,  [ self .name ]))\n          return  sorted (list (set (all
_man agers _names )))\n     \n      def  find _manager _n _help (self
,  name :  str ,  n :  int ,  path :  List
[str ])  ->  List [str ]:\n          managers _names  =  []\n
 if  self .name  ==  name  and  len (path )  >=  n :\n
             managers _names .append (path [- n ])\n          for  direct _report
 in  self .team :\n              if  isinstance (d irect _report ,  Manager
):\n                  managers _names .extend (d irect _report .find _manager _n _help
(name ,  n ,  path  +  [ self .name ]))\n              elif
 direct _report .name  ==  name  and  len (path )  >=   1
:\n                  managers _names .append (path [- 1 ])\n          return  managers
_names \n    \n class  IC :\n      def  __ init __( self ,
 name :  str ):\n          self .name  =  name \n ``` <|im_end|>
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆

(b) Verification-Step Timelines Across All Decoders
Spancast (98.6M)     18 steps (τ=14.61)
DFlash (1.05B)*      28 steps (τ=9.14)
Transformer (100M)   22 steps (τ=11.95)
EAGLE-2 (252M)*      49 steps (τ=5.41)
Medusa (3.20B)*      103 steps (τ=2.56)
EAGLE-3 (400M)*      98 steps (τ=2.66)
SPS (600M)           47 steps (τ=5.62)
TLI (500M)           49 steps (τ=5.35)
SuffixTree (0)       47 steps (τ=5.60)
SAM Decoding (0)     56 steps (τ=4.70)
Prompt Lookup (0)    69 steps (τ=3.81)
Lookahead (0)        71 steps (τ=3.76)
REST (0)             174 steps (τ=1.49)
Autoregressive       264 steps (τ=1.00)

14 31 15 28 25 15 16 26 16 25 20 16 10 16 12 14 10 11 15 10 16 16
11 16 31 22 14 14 13 14 10 11 21 13 24 11 20 17 17 17 17 12 11 10
17 12 17 17 13 13 13 13 13 11 12 13 12 13 13 11 11 11 11 11 11 10
10 11 11 11 11 11
````

_Figure 11._ Full 264-token Python class refactoring trace from CanItEdit.




````text
(a) Spancast Step-by-Step Decoding Trace (LiveCodeBench)
22 steps (τ = 8.00)
``` python \n class  Solution :\n      def  min Cost (self ,
 nums :  List [int ])  ->  int :\n          nums .sort ()\n
         n  =  len (nums )\n          dp  =  [[ 0 ]
 *  ( n  +   1 )  for  _  in  range (n
)]\n\n          for  i  in  range (n  -   1 ,  -
1 ,  - 1 ):\n              for  j  in  range (i ,
 n ):\n                  if  j  ==  i :\n                      dp [i ][
j ]  =  nums [j ]\n                  elif  j  ==  i  +
  1 :\n                      dp [i ][ j ]  =  max (nums
[i ],  nums [j ])\n                  else :\n                      option 1  =
 dp [i ][ j  -   1 ]  +  nums [j ]\n
                     option 2  =  dp [i  +   1 ][ j ]
 +  nums [j ]\n                      dp [i ][ j ]  =  min
(option 1 ,  option 2 )\n          return  dp [ 0 ][
n  -   1 ]\n ``` <|im_end|> ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆

(b) Verification-Step Timelines Across All Decoders
Spancast (98.6M)     22 steps (τ=8.00)
DFlash (1.05B)*      25 steps (τ=6.77)
Transformer (100M)   27 steps (τ=6.56)
EAGLE-2 (252M)*      32 steps (τ=5.53)
Medusa (3.20B)*      46 steps (τ=3.78)
EAGLE-3 (400M)*      68 steps (τ=2.52)
SPS (600M)           37 steps (τ=4.76)
TLI (500M)           36 steps (τ=4.83)
SuffixTree (0)       79 steps (τ=2.20)
SAM Decoding (0)     78 steps (τ=2.23)
Prompt Lookup (0)    131 steps (τ=1.33)
Lookahead (0)        104 steps (τ=1.67)
REST (0)             74 steps (τ=2.35)
Autoregressive       175 steps (τ=1.00)

21 10 13 11 13 10 15 11 13 11 12 13 11 11 14 12 16 21 11 10 12 10
17 13 11 11
````

_Figure 12._ Full 175-token competitive programming trace from LiveCodeBench.



````text
(a) Spancast Step-by-Step Decoding Trace (MultiPL-E Rust)
18 steps (τ = 9.61)
///  brackets  is  a  string  of  "("  and  ")" .\n ///  return
 true  if  every  opening  bracket  has  a  corresponding  closing  bracket .\n ///
 >>>  correct _br acket ing (String :: from ("(" ))\n ///  false
\n ///  >>>  correct _br acket ing (String :: from (" ()
"))\n ///  true \n ///  >>>  correct _br acket ing (String ::
from (" (() ()) "))\n ///  true \n ///  >>>  correct _br
acket ing (String :: from (" )( () "))\n ///  false \n
fn  correct _br acket ing (br ackets :  String )  ->  bool
 {\n      let  mut  balance  =   0 ;\n      for  c
 in  brackets .chars ()  {\n          match  c  {\n              '('  =>
 balance  +=   1 ,\n              ')'  =>  {\n                  if  balance
 ==   0  {\n                      return  false ;\n                  }\n                  balance
 -=   1 ;\n              }\n              _  =>  {}  //  ignore
 other  characters \n          }\n      }\n      balance  ==   0
\n }\n `` `\n\n ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆

(b) Verification-Step Timelines Across All Decoders
Spancast (98.6M)     18 steps (τ=9.61)
DFlash (1.05B)*      19 steps (τ=8.95)
Transformer (100M)   21 steps (τ=8.24)
EAGLE-2 (252M)*      35 steps (τ=4.89)
Medusa (3.20B)*      66 steps (τ=2.58)
EAGLE-3 (400M)*      80 steps (τ=2.12)
SPS (600M)           35 steps (τ=5.03)
TLI (500M)           35 steps (τ=5.00)
SuffixTree (0)       57 steps (τ=3.04)
SAM Decoding (0)     57 steps (τ=3.00)
Prompt Lookup (0)    84 steps (τ=2.04)
Lookahead (0)        74 steps (τ=2.31)
REST (0)             125 steps (τ=1.39)
Autoregressive       172 steps (τ=1.00)

30 28 30 12 10 13 16 14 16 16 16 11 11 30 28 30 12 10 17 17 17 17
17 12 13 13 13 13 13 13 13 11 11 11 11 11 11 11
````

_Figure 13._ Full 172-token statically typed Rust trace from MultiPL-E Rust.




````text
(a) Spancast Step-by-Step Decoding Trace (InfiBench)
11 steps (τ = 12.36)
First  way :\n\n ``` javascript \n export  default  function  App ()  {\n
   return  (\n      < Navigation Container >\n        < Tab .Navigator
>\n          < Tab .Screen  name =" Home "  component ={ Profile
Stack Screen }  />\n          < Tab .Screen  options ={{  tabBar Visible
:  false  }}  name =" Settings "  component ={ Settings Stack Screen
}  />\n        </ Tab .Navigator >\n      </ Navigation Container >\n
   );\n }\n `` `\n\n Second  way :\n\n ``` javascript \n function
 Settings Stack Screen ({  navigation  })  {\n      navigation .set Options ({
 tabBar Visible :  false  });\n      return  (\n          < Settings Stack
.Navigator >\n              < Settings Stack .Screen  name =" Settings "  component
={ Settings Screen }  />\n          </ Settings Stack .Navigator >\n
 )\n }\n ``` <|im_end|> ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆

(b) Verification-Step Timelines Across All Decoders
Spancast (98.6M)     11 steps (τ=12.36)
DFlash (1.05B)*      19 steps (τ=6.85)
Transformer (100M)   15 steps (τ=9.07)
EAGLE-2 (252M)*      27 steps (τ=5.07)
Medusa (3.20B)*      59 steps (τ=2.29)
EAGLE-3 (400M)*      40 steps (τ=3.29)
SPS (600M)           25 steps (τ=5.44)
TLI (500M)           28 steps (τ=4.86)
SuffixTree (0)       20 steps (τ=6.80)
SAM Decoding (0)     24 steps (τ=5.67)
Prompt Lookup (0)    29 steps (τ=4.66)
Lookahead (0)        41 steps (τ=3.32)
REST (0)             83 steps (τ=1.64)
Autoregressive       136 steps (τ=1.00)

28 17 26 13 16 22 16 11 10 16 12 14 16 12 19 22 19 14 14 20 17 17
11 17 17 17 16 13 13 13 13 13 13 13 13 11 11 11 11 11 11 11 11 11
11 11
````

_Figure 14._ Full 136-token mixed prose and JSX trace from InfiBench.



````text
(a) Spancast Step-by-Step Decoding Trace (Agent Long-Context Boundary)
244 steps (τ = 1.12)
The  script  confirms  the  issue :\n -  When  ` full _document =True
`  ( the  default ),  the  function  allows  multiple  roots  or  no
 roots ,  which  is  invalid  XML \n -  When  ` full _document
=False `,  multiple  roots  or  no  roots  are  acceptable \n\n ##  Step
  3 :  Edit  the  source  code  to  resolve  the  issue \n\n
Looking  at  the  `_ emit `  function ,  we  see  this  line
:\n ``` python \n if  full _document  and  depth  ==   0
 and  index  >   0 :\n      raise  ValueError (' document  with
 multiple  roots ')\n `` `\n This  check  is  already  in  place ,
 but  it  only  raises  an  error  when  there  are  multiple  roots  (
index  >   0 ).  It  doesn 't  handle  the  case  where
 there  are  zero  roots  ( empty  dictionary ).\n\n Let 's  modify  the
 code  to  also  check  for  zero  roots  when  ` full _document =True
` :\n\n < function =str _replace _editor >\n < parameter = command
> str _replace </ parameter >\n < parameter =path >/ test bed
/xml tod ict .py </ parameter >\n < parameter = old _str
>\n if  full _document  and  depth  ==   0  and  index  >
  0 :\n      raise  ValueError (' document  with  multiple  roots ')\n
</ parameter >\n < parameter =new _str >\n if  full _document  and
 depth  ==   0 :\n      if  index  >   0 :\n
         raise  ValueError (' document  with  multiple  roots ')\n      elif  index
 ==   0  and  not  value :\n          raise  ValueError (' document
 must  have  exactly  one  root ')\n </ parameter >\n </ function >
<|im_end|>

(b) Verification-Step Timelines Across All Decoders
Spancast (98.6M)     244 steps (τ=1.12)
DFlash (1.05B)*      74 steps (τ=3.61)
Transformer (100M)   260 steps (τ=1.05)
EAGLE-2 (252M)*      84 steps (τ=3.23)
Medusa (3.20B)*      106 steps (τ=2.56)
EAGLE-3 (400M)*      124 steps (τ=2.17)
SPS (600M)           75 steps (τ=3.58)
TLI (500M)           84 steps (τ=3.22)
SuffixTree (0)       100 steps (τ=2.72)
SAM Decoding (0)     108 steps (τ=2.52)
Prompt Lookup (0)    149 steps (τ=1.83)
Lookahead (0)        108 steps (τ=2.52)
REST (0)             135 steps (τ=2.01)
Autoregressive       277 steps (τ=1.00)

13 11 11 15 14 10 11 17 15 17 13 11 13 10 13 11 11 11 11 11 11 11
11 11
````

_Figure 15._ Full 277-token coding-agent trace with a 5,592-token input context beyond the 2,048-token drafter training window.
