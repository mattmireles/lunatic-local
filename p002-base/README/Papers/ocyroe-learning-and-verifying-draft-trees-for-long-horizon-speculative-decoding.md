# Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Hui Zeng, Xinran Wei, Wenxuan Hou, Zixiang Wei, Xuwen Xiang, Hui Li, Tianyang Zheng, Fusong Ju, Huanhuan Xia, Pengfei Yang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-16
> - **Identifier:** arXiv:2612.26162v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.26162v1)
> - **Ingest source:** `README/Papers/pdfs/ocyroe-learning-and-verifying-draft-trees-for-long-horizon-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2612.26162v1))
> - **Source SHA-256:** `1d6c2eab775f6a463fb238cd02e3360402fc4a867e3db58ef84eb57b570d3064`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Cost-Aware Diffusion Draft Trees for Speculative Decoding](./cost-aware-diffusion-draft-trees-for-speculative-decoding.md) — Charge each extra branch to a fixed proposal and verification budget.

---

# Ocyroe: Learning and Verifying Draft Trees for Long-Horizon Speculative Decoding

**Hui Zeng**<sup>1 2</sup> **Xinran Wei**<sup>2 3</sup> **Wenxuan Hou**<sup>1</sup> **Zixiang Wei**<sup>1</sup> **Xuwen Xiang**<sup>4 2</sup> **Hui Li**<sup>1</sup> **Tianyang Zheng**<sup>1</sup> **Fusong Ju**<sup>2</sup> **Huanhuan Xia**<sup>3</sup> **Pengfei Yang**<sup>1 5</sup>

## Abstract

Tree-based speculative decoding accelerates autoregressive large language models by verifying branching multi-token continuations in parallel. However, in long-horizon generation with large contexts and extended outputs, draft trees lose speedup to two bottlenecks: uncalibrated drafts discard likely continuations under finite tree budgets, while unified masked verification inflates latency with context length and concurrency. In this paper, we introduce **Ocyroe**, a framework that addresses both bottlenecks across draft-tree training and verification. For training, Ocyroe distills draft-tree models from soft target distributions over full trajectories, supervising both candidate token selection and path-conditional branch scoring so draft probabilities stay calibrated throughout long generations. For verification, Ocyroe decomposes tree attention into an unmasked prefix pass and a masked suffix pass combined via log-sum-exp merging, confining the tree mask to the compact draft tree rather than the full context. Across Qwen3-4B, 8B, and 14B on reasoning, coding, and agent benchmarks in thinking mode, Ocyroe consistently achieves the highest acceptance length and delivers up to 4.19× lossless speedup over autoregressive decoding, with strong gains in long-context and concurrent serving.

**Code:** https://github.com/hzeng2000/Ocyroe

> 1Xidian University, Xi’an, China 2Zhongguancun Academy, Beijing, China<sup>3</sup> Zhongguancun Institute of Artificial Intelligence, Beijing, China<sup>4</sup> Fudan University, Shanghai, China<sup>5</sup> National Key Laboratory of Advanced Communication Networks, Shijiazhuang, China. Correspondence to: Xinran Wei <weixinran@zgci.ac.cn>, Pengfei Yang <pfyang@xidian.edu.cn>.

_Preprint. December 17, 2026._

_Figure 1._ Speedup over AR on Qwen3-4B MATH-500 (temperature 1.0) in non-thinking vs. thinking mode. Parallel block and tree drafters lose 32%–48% of their speedup under thinking mode, whereas Ocyroe maintains strong acceleration in both modes.

## 1. Introduction

Long-horizon workloads—from extended chain-of-thought reasoning to multi-turn coding agents—place far heavier demands on LLM inference than short-form chat (Wei et al., 2022; Jimenez et al., 2024). Frontier models across the GPT, Gemini, and DeepSeek families now support million-token context windows and output budgets exceeding 100K tokens for multi-step reasoning and interactive tool use (Singh et al., 2025; Comanici et al., 2025; Xu et al., 2026). For example, enabling thinking mode on Qwen3-4B expands mean MATH-500 outputs by 5.75× to over 4,100 tokens. Because autoregressive (AR) decoding produces one token per step and is limited by memory bandwidth over weights and the KV cache, end-to-end latency grows with both output length and context size.

Speculative decoding accelerates AR inference without changing the output distribution by using a lightweight drafter to propose candidate tokens and verifying them in parallel with the target model (Stern et al., 2018; Leviathan et al., 2023; Chen et al., 2023; Kim et al., 2023). To reduce drafting cost and accept more tokens per step, recent methods predict multi-token blocks in one forward pass (Chen et al., 2026; Huang et al., 2026; Cheng et al., 2026) and expand them into branching draft trees (Lin & Jang, 2026; Ringel & Romano, 2026). On short non-thinking responses, these block and tree drafters achieve 3×–4× speedups over AR decoding. On long-horizon workloads, however, these gains erode: under extended thinking mode, their speedups drop by 32%–48% (Figure 1), and on long-context coding agent replays, some draft-tree decoders even become slower than standard autoregressive decoding.

This slowdown reflects two distinct challenges in draft-tree speculative decoding, which we analyze quantitatively in Section 2. On the **learning side**, tree-based drafters operate under a finite verification budget and must shortlist and rank candidate continuations before verification. Existing drafters are typically trained on short completions or with one-hot targets and decaying auxiliary weights, so their probability estimates drift over long reasoning traces and prune likely target continuations before the target model ever sees them. On the **execution side**, standard serving implementations verify draft trees by concatenating the cached prefix and the candidate tree into a single masked attention kernel. When the context prefix is much longer than the compact draft tree—or when multiple requests run concurrently—applying custom tree masks across the full prefix prevents the main KV-cache scan from using fast unmasked attention kernels. Because throughput scales with accepted tokens per unit round time, addressing only draft quality or only verification latency leaves much of the speedup unrealized.

We propose **Ocyroe**, a speculative decoding framework that improves both draft-tree training and tree verification (Figure 3). For **training** (Section 3.2), Ocyroe distills draft-tree models from the target model’s soft token distributions sampled uniformly across full generated trajectories, keeping supervision active on both candidate token selection and path-conditional branch scoring throughout training. Preserving soft probability information across late reasoning steps keeps both token pruning and tree pruning calibrated under a fixed verification budget. For **verification** (Section 3.3), Ocyroe builds on LongSpec’s hybrid tree attention (Yang et al., 2026). Every candidate node can attend to the entire committed prefix, so only the tree suffix requires an ancestry mask. Hybrid tree attention combines the outputs of unmasked FlashAttention on the prefix and masked attention on the suffix via log-sum-exp merging. For concurrent requests with paged KV caches, Ocyroe reuses the fixed-shape suffix plan across rounds, updating only page indices and mask bits.

We evaluate Ocyroe on Qwen3-4B, 8B, and 14B across seven reasoning, coding, agent, and general benchmarks, together with long-context agent replay, concurrent serving, ablations that apply our verifier to other tree decoders, and thinking vs. non-thinking comparisons (Section 4). In thinking mode, Ocyroe attains the highest mean accepted length _τ_ on every benchmark and translates it into the highest speedup in nearly all settings, preserving acceleration in long-context and concurrent serving where existing draft-tree methods degrade. Our main contributions are summarized as follows:

1. **Analysis of long-horizon bottlenecks.** We identify and quantify two key sources of slowdown for draft trees on long-horizon workloads: two-stage pruning loss over long trajectories and prefix-dominated verification overhead under long contexts and concurrency.

2. **Dual-head distillation and decomposed verification.** We introduce full-trajectory dual-head soft distillation to calibrate tree pruning and extend hybrid tree attention to paged, concurrent serving through reusable suffix plans.

3. **Evaluation across scales and serving settings.** In thinking mode across Qwen3-4B, 8B, and 14B, Ocyroe attains the highest accepted length on every benchmark and up to 4.19× speedup over AR. On 32K–40K-token agent contexts, where several baselines fall below AR, it remains 1.97× faster than AR, and its verifier accelerates existing tree decoders without retraining.

## 2. Background and Motivation

### 2.1. Draft Trees and Target Verification

Autoregressive decoding generates one token per forward pass and is bound by memory bandwidth. Speculative decoding amortizes this cost by proposing multiple draft tokens and verifying them in parallel with the target model, accepting a valid draft prefix plus a bonus token (yielding mean accepted length _τ ≥_ 1 tokens per round) while preserving the target distribution (Leviathan et al., 2023; Chen et al., 2023). Tree-based methods organize draft candidates into a branching tree _T_ of _N_ tokens rooted at the last committed token _r_, verifying the entire tree in one pass (Miao et al., 2024; Chen et al., 2024; Wang et al., 2025). Because decode speed scales as _τ/t_ round, fast tree speculation requires both high acceptance _τ_ and low round latency _t_ round.

To avoid sequential drafting latency, parallel block drafters predict _B_ future positions in one pass from target context features (Chen et al., 2026; Huang et al., 2026; Cheng et al., 2026). Tree extensions such as DominoTree (Lin & Jang, 2026) pair a parallel backbone with two heads. The _base head_, which shares the target’s frozen LM head, scores candidate tokens at each depth independently; a lightweight GRU _conditional head_ then refines these scores using the preceding tokens on each branch. Under a tree budget of _N_ tokens, building _T_ involves two pruning stages (Figure 2a): (i) **Token pruning** keeps a compact shortlist of top-scoring tokens per depth under the base head; and (ii) **Tree pruning** expands candidate branches via beam search and keeps the highest-scoring nodes within the budget by cumulative conditional path probability.

Each target attention layer then evaluates all _N_ tree queries over the _L_-token cached prefix and _N_-token suffix under a tree ancestry mask where each node attends only to the prefix, its ancestors, and itself.

_Figure 2._ Learning and execution bottlenecks of draft trees on long-horizon workloads (Qwen3-4B, thinking, temperature 1.0). **(a)** Two-stage pruning under a finite budget: token pruning shortlists candidates by per-step token probability, while tree pruning ranks surviving branches by cumulative path probability. Both stages can drop likely target continuations. **(b)** DominoTree pruning rates across 1,024 validation anchors for top-1 shortlist misses (left) and target paths by probability bin (right). **(c)** Despite higher _τ_, unified tree verification leaves DominoTree with lower speedup than chain and block baselines under long contexts and concurrent serving.

### 2.2. Learning Bottleneck: Two-Stage Pruning Loss

In long reasoning traces, draft quality degrades because existing drafters are typically trained on short responses, using hard one-hot targets and base-head loss weights that anneal toward zero (Huang et al., 2026). As a result, the probability estimates of both heads drift over extended thinking trajectories and misrank likely continuations before verification. Analyzing DominoTree on Qwen3-4B validation thinking trajectories (Figure 2b) reveals substantial losses at _both_ pruning stages:

- **Token pruning misses likely continuations.** One in five (20.1%) target top-1 tokens falls outside the base head’s shortlist; once eliminated here, downstream reranking cannot recover them.

- **Tree pruning discards high-probability branches.** Even among surviving candidates, the conditional head drops 8.8%–35.6% of likely target paths (Figure 2b), cutting expected acceptance by nearly a full token (4.72 vs. 5.66 for an oracle subset).

### 2.3. Execution Bottleneck: Prefix-Dominated Verification

Even with a well-calibrated drafter, target verification can dominate round latency _t_ round. In paged serving engines such as SGLang with FlashInfer (Zheng et al., 2024; Ye et al., 2025), tree verification concatenates the _L_-token prefix and _N_-token tree suffix into a single custom-masked _N ×_ (_L_ + _N_) attention call. Yet when _L ≫ N_—on long agent histories the prefix holds over 99% of KV entries—tree ancestry constraints apply only inside the compact suffix, and every tree node attends uniformly to the entire committed prefix. Forcing the prefix through this unified masked call prevents the long KV-cache scan from using fast unmasked FlashAttention; it instead runs a slower custom-masked kernel whose overhead grows with prefix length and concurrency.

Figure 2c illustrates the resulting speedup inversion on Qwen3-4B. As SWE-bench contexts grow to 32K–40K tokens, AR step latency increases by +26% from KV bandwidth alone, whereas DominoTree’s round latency jumps by +74%—pushing throughput below AR (0.87×) despite a higher _τ_ than chain and block baselines. A similar inversion appears under concurrent serving on MATH-500 (Figure 2c), where DominoTree again attains the highest _τ_ yet trails simpler drafters as the cost of masked verification accumulates across requests. Effective long-horizon draft trees therefore require tackling both bottlenecks jointly: calibrating dual-head pruning over full trajectories while decoupling prefix attention from the tree mask.

Addressing this bottleneck requires calibrated soft supervision on _both_ heads across full trajectories: token pruning depends on base-head recall, and tree pruning on conditional path ranking.

_Figure 3._ Overview of Ocyroe illustrated on an example tree (_r → a →{c, d}_, _r → b_). **(a)** Dual-head draft-tree distillation: full trajectories provide context features _F_ and top-_K_ soft target distributions _p_; the base head and the path-conditional GRU head are jointly distilled with a fixed auxiliary weight _λ_ so that both token pruning and tree pruning remain calibrated. **(b)** Prefix–suffix decomposed tree verification: tree queries _Q_ attend to the cached prefix _KP, VP_ via unmasked FlashAttention and to the tree tokens’ own keys and values _KT, VT_ via masked tree attention under ancestry mask _MT_, then combine via LSE merging to verify and commit the accepted path.

## 3. Ocyroe

### 3.1. Method Overview

Ocyroe keeps the parallel draft-tree pipeline of Section 2.1—a block backbone that drafts _B_ positions in one pass, a base head for token pruning, and a path-conditional head for tree pruning—and changes how the drafter is trained and how the target verifies its trees (Figure 3). _Dual-head draft-tree distillation_ (Section 3.2) supervises both heads with soft target distributions over complete trajectories, so that both pruning stages stay calibrated late into long generations. _Prefix–suffix decomposed tree verification_ (Section 3.3) splits each tree-attention call into an unmasked pass over the cached prefix and a fixed-shape masked pass over the draft tree, merged exactly through log-sum-exp (LSE) states. The verifier also applies to other tree decoders without retraining.

### 3.2. Dual-Head Draft-Tree Distillation

**Full-trajectory anchor sampling.** Each target model builds its own training corpus in the generation mode it will serve: prompts from math, code, and dialogue datasets (Nemotron post-training data, CodeAlpaca, ShareGPT, and UltraChat (Ding et al., 2023)), filtered for overlap with the evaluation benchmarks, are completed by the target to EOS, yielding about 50K training trajectories per target. Training contexts thus follow the distribution the drafter encounters at inference. A long thinking trace moves through problem setup, multi-step derivation, self-verification, and final synthesis, and the target’s entropy and branching patterns shift across these phases. Rather than truncating rollouts to early windows, we sample training anchors uniformly over each complete trajectory, so late reasoning receives supervision in proportion to its share of decoding steps. Teacher context features _F_ and top-_K_ distributions are computed on the fly during training, avoiding logit storage for long trajectories.

**Dual-head soft distillation.** At each anchor, the backbone drafts the next _B_ positions in one pass, conditioned on the context features _F_. At each depth _k_, the base head gives a distribution _q_ base _,k_ that does not depend on the tokens drafted before depth _k_, and the conditional head, run along the reference continuation, refines it into a path-conditional distribution _q_ cond _,k_ (identical at _k_ =1). Both heads are distilled toward the target distribution _pk_, restricted to its top-_K_ tokens. With _L_ base _,k_ and _L_ cond _,k_ denoting the soft cross-entropy from _pk_ to each head, we minimize

$$
\mathcal{L} = \frac{1}{Z}\sum_{k=1}^{B}\gamma^{k-1}\frac{\mathcal{L}_{\mathrm{cond},k}+\lambda\mathcal{L}_{\mathrm{base},k}}{1+\lambda}, \tag{1}
$$

where _γ_ is a geometric depth decay, $Z=\sum_k \gamma^{k-1}$ normalizes the depth weights, and _λ_ is a _fixed_ auxiliary weight; _L_ is averaged over training anchors. Soft targets preserve the target’s relative preference among competing tokens, which is exactly what ranking sibling branches requires; a one-hot label keeps only the single sampled token. Domino anneals the base-head weight to zero; we keep _λ_ fixed because both heads matter at inference (Section 2.2): the base head decides which tokens survive token pruning, and the conditional head ranks paths for tree pruning. For backbones without a conditional head, we attach a GRU head with a zero-initialized output layer, so training starts from the base distribution. We select checkpoints by mean reference-path advance on validation trajectories.

### 3.3. Prefix–Suffix Decomposed Tree Verification

**Attention decomposition.** Let $Q \in \mathbb{R}^{N\times d}$ denote the $N$ tree queries evaluated against cached prefix keys and values $K_P, V_P \in \mathbb{R}^{L\times d}$ (positions $1, \ldots, L$) and the keys and values of the $N$ tree tokens $K_T, V_T \in \mathbb{R}^{N\times d}$ under binary ancestry mask $M_T \in \{0, 1\}^{N\times N}$. Although LLM decoding is globally causal, _every_ candidate node in _T_ occupies a sequence position after all _L_ committed prefix tokens. The full visibility mask therefore partitions into $[\mathbf{1}_{N\times L} \mid M_T]$: all query–prefix pairs are visible, and all tree ancestry constraints reside inside the $N\times N$ suffix. This partition separates softmax attention into an unmasked prefix pass and a masked suffix pass returning partial outputs and row-wise log-sum-exp normalizers $\ell_P, \ell_T \in \mathbb{R}^{N}$:

$$
(\mathbf{O}_P,\ell_P)=\mathrm{Attn}(\mathbf{Q},\mathbf{K}_P,\mathbf{V}_P),\qquad
(\mathbf{O}_T,\ell_T)=\mathrm{Attn}_{M_T}(\mathbf{Q},\mathbf{K}_T,\mathbf{V}_T). \tag{2}
$$

With _m_ = max(_ℓP, ℓT_) elementwise, the full-sequence attention output is recovered without approximation via row-wise LSE state merging, as in shared-prefix and hybrid tree attention (Dao et al., 2022; Dao, 2024; Juravsky et al., 2024; Ye et al., 2025; Yang et al., 2026):

$$
\mathbf{O}=\frac{e^{\ell_P-m}\mathbf{O}_P+e^{\ell_T-m}\mathbf{O}_T}{e^{\ell_P-m}+e^{\ell_T-m}}. \tag{3}
$$

Since _L ≫ N_ in long-horizon decoding, nearly all KV traffic now goes through a standard unmasked FlashAttention kernel, and the custom mask touches only the _N_ suffix keys; the merge itself is a single elementwise pass over the _N_ output rows. The decomposition changes only how attention is computed, not what is accepted: against unified masked tree attention on randomized tree masks and prefix lengths, its outputs are bitwise identical.

**Paged serving with suffix plan reuse.** Deploying this split in a paged serving engine with CUDA graphs and concurrent batching requires avoiding per-round kernel replanning. With single-token KV paging (Kwon et al., 2023), however, the suffix pass has query and KV width _N_ for every request, independent of the prefix length. Ocyroe therefore plans the masked suffix kernel $\Pi_T$ once at CUDA-graph capture and reuses it across rounds, updating only suffix page indices and packed $N\times N$ masks in place, while the prefix pass $\Pi_P$ is planned from host-side prefix lengths like an ordinary decoding step (Algorithm 1). Per-round host work

**Algorithm 1** Prefix–Suffix Decomposed Tree Verification

- **Require:** Batch of _C_ requests, host prefix lengths $\{L_c\}_{c=1}^{C}$, paged KV ($K_P$, $V_P$), cached suffix plan $\Pi_T$ (width $N$)

1. Draft tree $T_c$ of $N$ tokens and mask $M_{T,c}$ per request
2. Update suffix page indices and packed $\{M_{T,c}\}$ in place; plan prefix wrapper $\Pi_P$ from host $\{L_c\}$
3. **for** each target transformer layer **do**
4. Project $Q, K_T, V_T$ ($C\cdot N$ slots); write ($K_T, V_T$) to KV pages
5. $(O_P, \ell_P) \leftarrow \mathrm{FlashAttn}(Q, K_P, V_P; \Pi_P)$
6. $(O_T, \ell_T) \leftarrow \mathrm{TreeAttn}_{M_T}(Q, K_T, V_T; \Pi_T)$
7. $O \leftarrow \mathrm{MergeLSE}(O_P, \ell_P, O_T, \ell_T)$ via Equation (3)
8. **end for**
9. Verify tree logits, commit accepted KV pages, advance $\{L_c\}$

thus stays at the level of unified verification, and round time grows with _L_ only through the unmasked KV scan, as in AR decoding, while the masked suffix costs $O(N^2)$ regardless of _L_. The decomposition operates only on $(Q, K, V, M_T)$ inside the attention backend, so it requires no change to the drafter.

## 4. Experiments

### 4.1. Experimental Setup

**Models and benchmarks.** We use Qwen3-4B, 8B, and 14B (Yang et al., 2025) as target models and evaluate them in thinking mode at temperature 1.0, generating until EOS or the context limit. The benchmarks cover math reasoning (MATH-500 (Hendrycks et al., 2021), AIME 2024 and 2025), scientific question answering (GPQA-Diamond (Rein et al., 2023)), code generation (LiveCodeBench-v6 (Jain et al., 2025)), agentic coding (SWE-bench Verified (Jimenez et al., 2024), replayed from official agent histories), and six Spec-Bench categories (Xia et al., 2024), including MT-Bench (Zheng et al., 2023). We additionally evaluate Qwen3-4B in non-thinking mode.

**Baselines and implementation.** We compare against AR decoding and six speculative decoders with official checkpoints: EAGLE-3 (Li et al., 2025), DFlash (Chen et al., 2026), Domino (Huang et al., 2026), DominoTree (Lin & Jang, 2026), DDTree (Ringel & Romano, 2026), and DSpark (Cheng et al., 2026). All methods run in SGLang on a single H100 GPU in BF16 with common sampling settings. Following DominoTree, Ocyroe drafts blocks of _B_ =16 tokens and verifies 32-node trees. Drafters train with top-128 soft targets, initialized from Domino on 4B/8B and from DFlash on 14B, where no Domino checkpoint exists.

**Metrics.** We report decode speedup over AR and mean accepted length _τ_, together with request latency, time to first token (TTFT), and task accuracy. For concurrent serving, we keep _C_ requests in flight and report steady-state system throughput over a 300-second window. Full training and runtime configurations, the setup of the pruning analysis and the exactness test, and extended per-benchmark tables are provided in Sections A and B.

_Table 1._ Speedup over autoregressive decoding (AR) and mean accepted length _τ_ in thinking mode. AR rows report absolute decode throughput (tok/s); bold marks the best value per column. GPQA: GPQA-Diamond; LCB: LiveCodeBench-v6; SWE: SWE-bench Verified.

| Method | MATH-500 Spd. | MATH-500 τ | AIME 24 Spd. | AIME 24 τ | AIME 25 Spd. | AIME 25 τ | GPQA Spd. | GPQA τ | LCB Spd. | LCB τ | SWE Spd. | SWE τ | MT-B. Spd. | MT-B. τ | Trans. Spd. | Trans. τ | Sum. Spd. | Sum. τ | QA Spd. | QA τ | Math Spd. | Math τ | RAG Spd. | RAG τ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-4B** | | | | | | | | | | | | | | | | | | | | | | | | |
| AR | 222.6 | | 208.2 | | 204.1 | | 219.8 | | 212.4 | | 199.5 | | 229.6 | | 235.4 | | 233.2 | | 234.3 | | 231.5 | | 232.2 | |
| EAGLE-3 | 1.57× | 2.71 | 1.55× | 2.71 | 1.55× | 2.69 | 1.51× | 2.58 | 1.54× | 2.67 | 1.42× | 2.62 | 1.56× | 2.66 | 1.38× | 2.38 | 1.41× | 2.41 | 1.49× | 2.55 | 1.62× | 2.81 | 1.54× | 2.64 |
| DFlash | 2.05× | 3.21 | 1.75× | 2.66 | 1.61× | 2.45 | 1.67× | 2.55 | 1.57× | 2.43 | 1.39× | 2.11 | 1.80× | 2.77 | 1.83× | 2.83 | 1.45× | 2.24 | 1.55× | 2.43 | 2.01× | 3.16 | 1.71× | 2.66 |
| Domino | 1.91× | 3.52 | 1.76× | 3.14 | 1.69× | 3.04 | 1.54× | 2.79 | 1.70× | 2.98 | 1.66× | 2.85 | 1.71× | 3.04 | 1.69× | 3.02 | 1.40× | 2.50 | 1.50× | 2.68 | 2.03× | 3.61 | 1.69× | 3.01 |
| DominoTree | 2.09× | 4.94 | 1.67× | 4.47 | 1.68× | 4.44 | 1.71× | 4.02 | 1.67× | 4.29 | 1.45× | 4.06 | 1.95× | 4.62 | 1.90× | 4.25 | 1.62× | 3.59 | 1.76× | 3.95 | 2.21× | 4.99 | 1.94× | 4.29 |
| DDTree | 1.81× | 4.44 | 1.37× | 3.78 | 1.29× | 3.60 | 1.51× | 3.68 | 1.36× | 3.58 | 1.06× | 3.05 | 1.70× | 3.87 | 1.75× | 3.92 | 1.41× | 3.15 | 1.49× | 3.43 | 1.86× | 4.36 | 1.64× | 3.77 |
| DSpark | 2.43× | 3.88 | 2.24× | 3.55 | 2.29× | 3.55 | 2.08× | 3.31 | 2.12× | 3.37 | 1.29× | 3.01 | 2.11× | 3.42 | 2.02× | 3.30 | 1.72× | 2.81 | **2.27×** | 3.78 | 2.40× | 3.90 | **2.10×** | 3.42 |
| Ocyroe | **2.89×** | **6.41** | **2.71×** | **6.08** | **2.75×** | **6.15** | **2.09×** | **4.73** | **2.53×** | **5.69** | **2.18×** | **4.88** | **2.18×** | **4.96** | **2.14×** | **4.92** | **1.76×** | **4.04** | 1.88× | **4.31** | **2.69×** | **6.15** | 2.09× | **4.76** |
| **Qwen3-8B** | | | | | | | | | | | | | | | | | | | | | | | | |
| AR | 146.4 | | 113.4 | | 117.4 | | 141.5 | | 142.6 | | 137.0 | | 150.3 | | 152.6 | | 151.7 | | 151.6 | | 150.7 | | 151.4 | |
| EAGLE-3 | 1.77× | 2.68 | 2.15× | 2.64 | 2.07× | 2.67 | 1.76× | 2.56 | 1.76× | 2.69 | 1.66× | 2.57 | 1.73× | 2.59 | 1.59× | 2.38 | 1.60× | 2.40 | 1.62× | 2.42 | 1.83× | 2.74 | 1.75× | 2.62 |
| DFlash | 2.19× | 3.16 | 2.17× | 2.52 | 1.97× | 2.40 | 1.80× | 2.51 | 1.56× | 2.26 | 1.47× | 2.11 | 1.87× | 2.68 | 1.90× | 2.74 | 1.55× | 2.23 | 1.64× | 2.36 | 2.17× | 3.13 | 1.78× | 2.56 |
| Domino | 1.96× | 3.62 | 2.53× | 3.27 | 2.49× | 3.31 | 1.88× | 2.88 | 1.85× | 2.93 | 1.79× | 2.87 | 1.87× | 2.98 | 1.89× | 3.02 | 1.61× | 2.58 | 1.65× | 2.63 | 2.27× | 3.62 | 1.88× | 3.00 |
| DominoTree | 2.53× | 5.00 | 2.77× | 4.65 | 2.48× | 4.73 | 2.16× | 4.14 | 2.00× | 4.21 | 1.76× | 4.06 | 2.24× | 4.27 | 2.25× | 4.20 | 1.94× | 3.62 | 2.01× | 3.74 | 2.63× | 4.98 | 2.27× | 4.25 |
| DDTree | 2.00× | 4.46 | 2.11× | 3.73 | 1.86× | 3.59 | 1.82× | 3.60 | 1.54× | 3.36 | 1.32× | 3.08 | 2.01× | 3.81 | 2.06× | 3.83 | 1.72× | 3.19 | 1.77× | 3.27 | 2.35× | 4.39 | 1.97× | 3.66 |
| DSpark | 2.72× | 3.94 | 2.98× | 3.68 | 3.01× | 3.73 | 2.41× | 3.36 | 2.38× | 3.43 | 2.13× | 3.07 | 2.33× | 3.39 | 2.20× | 3.26 | 1.94× | 2.83 | 2.11× | 3.06 | 2.68× | 3.95 | 2.30× | 3.40 |
| Ocyroe | **3.58×** | **6.46** | **4.19×** | **6.14** | **3.96×** | **6.10** | **2.78×** | **4.84** | **2.97×** | **5.39** | **2.63×** | **4.86** | **2.68×** | **4.84** | **2.73×** | **4.93** | **2.26×** | **4.08** | **2.30×** | **4.13** | **3.33×** | **6.03** | **2.57×** | **4.64** |
| **Qwen3-14B** | | | | | | | | | | | | | | | | | | | | | | | | |
| AR | 87.7 | | 85.1 | | 84.5 | | 87.5 | | 85.8 | | 85.2 | | 88.4 | | 86.5 | | 89.1 | | 89.7 | | 89.4 | | 88.8 | |
| EAGLE-3 | 1.92× | 2.64 | 1.85× | 2.57 | 1.85× | 2.60 | 1.74× | 2.35 | 1.78× | 2.46 | 1.69× | 2.49 | 1.76× | 2.34 | 1.70× | 2.20 | 1.50× | 2.01 | 1.58× | 2.13 | 1.90× | 2.55 | 1.64× | 2.20 |
| DFlash | 2.56× | 3.31 | 2.46× | 3.16 | 2.51× | 3.24 | 2.04× | 2.64 | 2.18× | 2.80 | 2.14× | 2.78 | 2.12× | 2.72 | 2.21× | 2.76 | 1.86× | 2.39 | 1.90× | 2.46 | 2.48× | 3.21 | 2.09× | 2.68 |
| DDTree | 2.72× | 4.35 | 2.46× | 4.24 | 2.46× | 4.32 | 2.27× | 3.62 | 2.31× | 3.88 | 2.16× | 3.83 | 2.43× | 3.74 | 2.53× | 3.72 | 2.14× | 3.27 | 2.21× | 3.39 | 2.71× | 4.19 | 2.38× | 3.64 |
| DSpark | 2.95× | 3.96 | 2.86× | 3.78 | 2.89× | 3.80 | 2.47× | 3.26 | 2.63× | 3.46 | 2.42× | 3.24 | 2.54× | 3.34 | 2.57× | 3.27 | 2.21× | 2.91 | 2.30× | 3.05 | 2.95× | 3.91 | 2.53× | 3.33 |
| Ocyroe | **4.12×** | **6.48** | **3.81×** | **5.96** | **3.93×** | **6.15** | **2.91×** | **4.52** | **3.44×** | **5.38** | **3.00×** | **4.77** | **3.08×** | **4.76** | **3.25×** | **4.86** | **2.57×** | **3.98** | **2.67×** | **4.16** | **3.80×** | **5.92** | **2.91×** | **4.50** |

### 4.2. Main Results

Table 1 compares all methods in thinking mode. Ocyroe attains the highest _τ_ in all 36 model–benchmark settings and the highest speedup in 34 of them. Averaged over the 12 benchmarks (geometric mean), it is 2.30×, 2.94×, and 3.25× faster than AR on Qwen3-4B, 8B, and 14B, and 1.11×, 1.22×, and 1.25× faster than DSpark, the baseline with the highest average speedup.

**Comparison with tree drafters.** Existing draft trees accept more tokens per round than chain and block drafters but do not decode faster. DominoTree and DDTree exceed DSpark’s _τ_ on nearly every benchmark, yet DominoTree is slower than DSpark in 22 of its 24 settings and DDTree in all 36. Both verify 32-node trees through a unified masked kernel, whereas DSpark verifies only 8 slots, so their extra acceptance does not pay for the longer rounds. Ocyroe keeps DominoTree’s architecture and tree budget, isolating our two components: on 4B and 8B, it raises _τ_ over DominoTree by about 20% and speed by 28%–32% (geometric mean); speed grows more than _τ_ because decomposed verification also shortens each round.

**Effect of model scale.** The margin over DSpark grows with model size: on MATH-500, it rises from 1.19× on 4B to 1.32× on 8B and 1.40× on 14B. Factoring decode speed into _τ_ and per-round time explains this trend: Ocyroe accepts about 1.64× more tokens per round than DSpark at every scale, but each round costs more because it drafts and verifies a 32-node tree instead of an 8-token chain. This round-time premium shrinks from 1.39× on 4B to 1.25× on 8B and 1.17× on 14B, because the target forward pass increasingly dominates each round and makes the extra tree tokens relatively cheap. This also explains the two exceptions, Spec-Bench QA and RAG on 4B, where Ocyroe’s acceptance edge over DSpark (1.14×, 1.39×) does not offset the 4B round-time premium.

**Effect of task type.** Speedups are largest on math reasoning (2.7×–4.2× AR), where Ocyroe accepts about six tokens per round. They are smallest on Spec-Bench summarization and QA (1.8×–2.7×), where _τ_ drops to about four for Ocyroe and below four for every baseline. Long math derivations are regular, whereas open-ended answers admit more plausible continuations at each step, which lowers acceptance for all drafters.

_Table 2._ Ablations on Qwen3-4B MATH-500. **(a)** Removing draft distillation, decomposed verification, or both (which recovers DominoTree). **(b)** Training data and objective, all evaluated with decomposed verification; “1 ep” denotes one training epoch.

**(a) Component ablation**

| Configuration | _τ_ | Rd (ms) | Tok/s |
|---|---|---|---|
| Ocyroe | 6.41 | 9.95 | **644.3** |
| w/o draft distillation | 4.95 | 9.81 | 504.4 |
| w/o decomposed verification | 6.44 | 10.65 | 604.8 |
| w/o both (DominoTree) | 4.94 | 10.61 | 465.2 |

**(b) Training ablation**

| Training setup | Val. KL | Val. adv. | _τ_ | Tok/s |
|---|---|---|---|---|
| Domino (step 0) | 1.820 | 4.92 | 4.95 | 504.4 |
| One-hot, annealed _λ_ (1 ep) | 1.369 | 5.70 | 6.03 | 602.9 |
| Soft KD, fixed _λ_ (1 ep) | 1.350 | 5.73 | 6.06 | 615.5 |
| Soft KD, fixed _λ_ (Ocyroe) | **1.222** | **6.01** | **6.41** | **644.3** |

_Table 3._ Mean TTFT, end-to-end request latency (E2E), and solved problems (/500) on MATH-500 (thinking, _T_ = 1.0).

| Target | Method | TTFT (ms) | E2E (s) | Solved |
|---|---|---|---|---|
| Qwen3-4B | AR | 14.1 | 18.59 | 479 |
| | DSpark | 17.9 | 7.78 | 478 |
| | Ocyroe | 16.6 | **6.58** | 478 |
| Qwen3-8B | AR | 14.0 | 32.54 | 483 |
| | DSpark | 19.1 | 11.91 | 488 |
| | Ocyroe | 14.8 | **8.98** | 482 |
| Qwen3-14B | AR | 22.3 | 45.95 | 488 |
| | DSpark | 29.6 | 15.23 | 487 |
| | Ocyroe | 22.1 | **11.22** | 488 |

**Latency and accuracy.** Faster decoding carries over to request latency (Table 3): on MATH-500, Ocyroe reduces mean end-to-end latency by 65%–76% relative to AR and by 15%–26% relative to DSpark, while TTFT stays close to AR. Solved counts remain within sampling variance of AR, as expected from lossless verification, with no repetitions and no extra truncations beyond AR on MATH-500.

### 4.3. Ablation Studies

**Component ablation.** Table 2a removes each component on Qwen3-4B MATH-500. The two components improve different factors of decode speed: distillation raises _τ_ from 4.95 to 6.41 at nearly unchanged round time, whereas decomposed verification leaves _τ_ unchanged and shortens each round. Their gains therefore compound, reaching +38.5% throughput over DominoTree. On these _∼_ 4K-token contexts, verification contributes the smaller share; its share grows with context length and concurrency (Section 4.4).

**Training ablation.** Table 2b separates the effect of training data from that of the objective. Training on full thinking trajectories brings the largest improvement, and replacing one-hot targets and an annealed _λ_ with soft targets and a fixed _λ_ improves validation KL, validation advance, and throughput further. Repeating the pruning analysis of Section 2.2 with the converged draft confirms the mechanism: the top-1 shortlist miss rate drops from 20.1% to 14.9%, the fraction of paths with target probability _≥_ 0.8 discarded by tree pruning falls from 8.8% to 5.1%, and the expected acceptance of the pruned tree rises from 4.72 to 5.79.

**Decomposed verification for tree baselines.** Because the verifier is independent of the drafter, it can replace the unified verifier of tree baselines without retraining (Figure 4c). On MATH-500, it speeds up DominoTree by 8.4% and DDTree by 6.3%, while EAGLE-3 (tree) gains 0.8%. Both 32-node single-pass drafters gain substantially because wide trees amplify prefix-masking cost, whereas EAGLE-3’s 16-slot tree and three sequential draft steps leave prefix attention a small share of round time.

### 4.4. Long-Context and Concurrent Serving

**Long-context scaling.** Figure 4a groups SWE-bench replay calls by context length. At 32K–40K tokens, DominoTree, DDTree, and DSpark fall below AR, whereas Ocyroe remains 1.97× faster than AR and 1.48× faster than the fastest baseline in this bucket, EAGLE-3. Both components contribute: distillation keeps _τ_ above 4.4 in the longest bucket, where DominoTree drops to 3.1. Decomposed verification limits round-time growth from the shortest to the longest bucket to 28%, close to the 26% that AR incurs from KV bandwidth alone, whereas unified verification grows by 74%. On a 1,089-call SWE-bench subset with the Ocyroe draft held fixed (Section B.4), its gain over unified verification rises with context length, from 18% below 16K to 42% at 16K–32K and 65% at 32K–40K.

**Concurrent serving.** Figure 4b reports steady-state throughput on MATH-500 as concurrency grows from 1 to 8. Batching amplifies the overhead of unified verification, and DominoTree and DDTree fall to about AR throughput at _C_ =8. From _C_ =1 to 8, DominoTree and Ocyroe both keep _τ_ nearly constant, yet DominoTree’s throughput grows only 3.2× against 4.5× for Ocyroe, so the gap comes from round time. Ocyroe leads at every concurrency across its tree budgets: the default 32-node tree leads at _C_ =1–2 and matches the 16-node tree at _C_ =4, while at _C_ =8 (where verification becomes compute-bound) switching to 16 nodes reaches 3,094 tok/s (10% above DSpark and 2.4× DominoTree).

### 4.5. Thinking vs. Non-Thinking Mode

Non-thinking responses are much shorter, narrowing the long-output regime where Ocyroe gains most. With a draft trained on non-thinking trajectories, Ocyroe still matches or exceeds all baselines on 11 of 12 benchmarks for Qwen3-4B, though its geometric-mean margin over DominoTree narrows from 28% in thinking mode to 11%. Table 4 swaps the two drafts across modes on MATH-500. Transfer is asymmetric: in non-thinking mode, the thinking draft retains 96% of the dedicated draft’s speedup, whereas in thinking mode, the non-thinking draft loses 17%. Thinking trajectories cover short-response patterns (but not vice versa), so one thinking draft serves mixed traffic.

_Figure 4._ Scaling and generalization on Qwen3-4B. **(a)** SWE-bench replay throughput by input context length. **(b)** Steady-state throughput on MATH-500 as concurrency _C_ grows. **(c)** Tree baselines with their unified verifier replaced by Ocyroe’s decomposed verifier, without retraining.

_Table 4._ Thinking and non-thinking drafts evaluated in both inference modes on Qwen3-4B MATH-500. Cells report speedup over AR in each mode, _τ_, and solved problems out of 500.

| Inference mode | Thinking draft | Non-thinking draft |
|---|---|---|
| Thinking | **2.89×** (**6.41**, 478) | 2.39× (5.30, 475) |
| Non-thinking | 3.77× (8.31, 399) | **3.92×** (**8.67**, 403) |

## 5. Related Work

**Draft distillation and feature-conditioned speculation.** DistillSpec (Zhou et al., 2024) distills standalone drafters from soft target logits, on-policy distillation (Agarwal et al., 2024; Gu et al., 2024) trains on model-generated rollouts to reduce exposure bias, and online speculative decoding (Liu et al., 2023) adapts drafters to live traffic. Feature-conditioned methods attach lightweight draft layers to target states: EAGLE/EAGLE-2/EAGLE-3 (Li et al., 2024a;b; 2025) predict next-step or multi-layer features, HASS (Zhang et al., 2025) aligns training and inference draft states, and GliDe (Du et al., 2024) reuses target KV caches. Ocyroe brings full-trajectory soft distillation to parallel draft trees and supervises both of their heads.

**Tree-based and parallel drafting.** SpecInfer (Miao et al., 2024) and Medusa (Cai et al., 2024) verify branching candidate trees in parallel via tree attention masks; Hydra (Ankner et al., 2024) adds sequential dependence across draft heads; and Sequoia (Chen et al., 2024) and OPT-Tree (Wang et al., 2025) optimize tree topology under hardware budgets. Recently, block-diffusion and parallel block drafters—DFlash (Chen et al., 2026), Domino (Huang et al., 2026), DominoTree (Lin & Jang, 2026), DDTree (Ringel & Romano, 2026), and confidence-scheduled DSpark (Cheng et al., 2026)—predict multi-token blocks in one pass and optionally expand them into draft trees. Ocyroe builds on DominoTree’s dual-head tree parameterization and addresses both its pruning loss over long trajectories and its verification slowdown on long contexts.

**Shared-prefix and long-context attention.** Paged KV management (Kwon et al., 2023; Zheng et al., 2024) and associative online-softmax LSE merging (Dao et al., 2022; Dao, 2024) enable prefix-sharing kernels such as Hydragen (Juravsky et al., 2024), DeFT (Yao et al., 2025), and FlashInfer (Ye et al., 2025). For long-context speculative decoding, TriForce (Sun et al., 2024) and MagicDec (Sadhukhan et al., 2025) use sparse or hierarchical draft KV caches, while LongSpec (Yang et al., 2026) pairs windowed drafting with LSE-merged hybrid tree attention. Building on this split, Ocyroe enables paged, CUDA-graphed concurrent verification via reusable suffix plans.

## 6. Conclusion

Tree-based speculative decoding loses much of its advantage in long-horizon serving for two reasons: draft probabilities drift over long trajectories, so finite-budget pruning discards likely continuations, and unified masked verification makes round latency grow with context length and concurrency. Ocyroe addresses the first by distilling both draft-tree heads with soft targets over complete trajectories, and the second by splitting tree attention into an unmasked prefix pass and a fixed-shape masked suffix pass. In thinking mode across Qwen3-4B, 8B, and 14B, Ocyroe attains the highest accepted length on every benchmark and up to 4.19× speedup over AR, and it remains nearly 2× faster than AR on 32K–40K-token agent contexts, where several baselines fall below AR. Our evaluation covers single-GPU dense models; extending Ocyroe to MoE targets and tensor-parallel serving is left to future work.

## Acknowledgments

This work was supported by the Zhongguancun Academy (Grant No. C20250501). This work was also supported in part by the Shaanxi Key Technology R&D Program under Grant 2024GX-ZDCYL-02-15, in part by the Natural Science Funds for Distinguished Young Scholar of Shaanxi under Grant 2025JC-JCQN-079. This work was also supported by the National Key Laboratory of Advanced Communication Networks (Grant No. HHX26641X006).

## AI Disclosure Statement

We used generative AI tools to assist with implementing and debugging experimental and plotting code, literature exploration, and drafting and editing portions of the manuscript. All research directions, experimental designs, and conclusions were determined by the authors. All AI-assisted outputs were independently reviewed and verified by the authors—including all code, mathematical claims, experimental results, and citations—who take full responsibility for the content of the paper.

## Impact Statement

This paper presents work whose goal is to advance the inference efficiency of large language models via distribution-preserving speculative decoding. Lowering per-token latency and compute overhead can reduce the energy and hardware footprint of long-horizon LLM serving without altering underlying model capabilities or safety properties.

## References

- Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Ramos Garea, S., Geist, M., and Bachem, O. On-policy distillation of language models: Learning from self-generated mistakes. In _International Conference on Learning Representations_, volume 2024, pp. 21246–21263, 2024.

- Ankner, Z., Parthasarathy, R., Nrusimha, A., Rinard, C., Ragan-Kelley, J., and Brandon, W. Hydra: Sequentially-dependent draft heads for medusa decoding. _arXiv preprint arXiv:2402.05109_, 2024.

- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., and Dao, T. Medusa: Simple llm inference acceleration framework with multiple decoding heads. _arXiv preprint arXiv:2401.10774_, 2024.

- Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., and Jumper, J. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_, 2023.

- Chen, J., Liang, Y., and Liu, Z. Dflash: Block diffusion for flash speculative decoding. _arXiv preprint arXiv:2602.06036_, 2026.

- Chen, Z., May, A., Svirschevski, R., Huang, Y., Ryabinin, M., Jia, Z., and Chen, B. Sequoia: Scalable, robust, and hardware-aware speculative decoding. _arXiv preprint arXiv:2402.12374_, 2024.

- Cheng, X., Yu, X., Shao, C., Li, J., Xiong, Y., Qian, Y., Zhu, J., Ma, S., Zhang, X., Ye, J., et al. Dspark: Confidence-scheduled speculative decoding with semi-autoregressive generation. _arXiv preprint arXiv:2607.05147_, 2026.

- Comanici, G., Bieber, E., Schaekermann, M., Pasupat, I., Sachdeva, N., Dhillon, I., Blistein, M., Ram, O., Zhang, D., Rosen, E., et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. _arXiv preprint arXiv:2507.06261_, 2025.

- Dao, T. Flashattention-2: Faster attention with better parallelism and work partitioning. In _International Conference on Learning Representations_, volume 2024, pp. 35549–35562, 2024.

- Dao, T., Fu, D., Ermon, S., Rudra, A., and Ré, C. Flashattention: Fast and memory-efficient exact attention with io-awareness. _Advances in neural information processing systems_, 35:16344–16359, 2022.

- Ding, N., Chen, Y., Xu, B., Qin, Y., Hu, S., Liu, Z., Sun, M., and Zhou, B. Enhancing chat language models by scaling high-quality instructional conversations. In _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_, pp. 3029–3051, 2023.

- Du, C., Jiang, J., Yuanchen, X., Wu, J., Yu, S., Li, Y., Li, S., Xu, K., Nie, L., Tu, Z., et al. Glide with a cape: A low-hassle method to accelerate speculative decoding. _arXiv preprint arXiv:2402.02082_, 2024.

- Gu, Y., Dong, L., Wei, F., and Huang, M. Minillm: Knowledge distillation of large language models. In _International Conference on Learning Representations_, volume 2024, pp. 32694–32717, 2024.

- Hendrycks, D., Burns, C., Kadavath, S., Arora, A., Basart, S., Tang, E., Song, D., and Steinhardt, J. Measuring mathematical problem solving with the math dataset. _arXiv preprint arXiv:2103.03874_, 2021.

- Huang, J., Zhang, Y., Zhang, Q., Lin, H., Zhang, L., et al. Domino: Decoupling causal modeling from autoregressive drafting in speculative decoding. In _Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing_, pp. 23346–23356, 2026.

- Jain, N., Gu, A., Li, W.-D., Yan, F., Zhang, T., Wang, S., Solar-Lezama, A., Sen, K., and Stoica, I. Livecodebench: Holistic and contamination free evaluation of large language models for code. In _International Conference on Learning Representations_, volume 2025, pp. 58791–58831, 2025.

- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., and Narasimhan, K. Swe-bench: Can language models resolve real-world github issues? In _International Conference on Learning Representations_, volume 2024, pp. 54107–54157, 2024.

- Juravsky, J., Brown, B., Ehrlich, R., Fu, D. Y., Ré, C., and Mirhoseini, A. Hydragen: High-throughput llm inference with shared prefixes. _arXiv preprint arXiv:2402.05099_, 2024.

- Kim, S., Mangalam, K., Moon, S., Malik, J., Mahoney, M., Gholami, A., and Keutzer, K. Speculative decoding with big little decoder. _Advances in neural information processing systems_, 36:39236–39256, 2023.

- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J., Zhang, H., and Stoica, I. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the 29th symposium on operating systems principles_, pp. 611–626, 2023.

- Leviathan, Y., Kalman, M., and Matias, Y. Fast inference from transformers via speculative decoding. In _International conference on machine learning_, pp. 19274–19286. PMLR, 2023.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. Eagle: Speculative sampling requires rethinking feature uncertainty. _arXiv preprint arXiv:2401.15077_, 2024a.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. Eagle-2: Faster inference of language models with dynamic draft trees. In _Proceedings of the 2024 conference on empirical methods in natural language processing_, pp. 7421–7432, 2024b.

- Li, Y., Wei, F., Zhang, C., and Zhang, H. Eagle-3: Scaling up inference acceleration of large language models via training-time test. _Advances in Neural Information Processing Systems_, 38:136737–136756, 2025.

- Lin, S. S. and Jang, J.-S. R. Dominotree: Conditional tree-structured drafting with domino for speculative decoding. _arXiv preprint arXiv:2607.08642_, 2026.

- Liu, X., Hu, L., Bailis, P., Cheung, A., Deng, Z., Stoica, I., and Zhang, H. Online speculative decoding. _arXiv preprint arXiv:2310.07177_, 2023.

- Miao, X., Oliaro, G., Zhang, Z., Cheng, X., Wang, Z., Zhang, Z., Wong, R. Y. Y., Zhu, A., Yang, L., Shi, X., et al. Specinfer: Accelerating large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 3_, pp. 932–949, 2024.

- Rein, D., Hou, B. L., Stickland, A. C., Petty, J., Pang, R. Y., Dirani, J., Michael, J., and Bowman, S. R. Gpqa: A graduate-level google-proof q&a benchmark. _arXiv preprint arXiv:2311.12022_, 2023.

- Ringel, L. and Romano, Y. Accelerating speculative decoding with block diffusion draft trees. _arXiv preprint arXiv:2604.12989_, 2026.

- Sadhukhan, R., Chen, J., Chen, Z., Tiwari, V., Lai, R., Shi, J., Yen, I., May, A., Chen, T., and Chen, B. Magicdec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. In _International Conference on Learning Representations_, volume 2025, pp. 6835–6850, 2025.

- Singh, A., Fry, A., Perelman, A., Tart, A., Ganesh, A., El-Kishky, A., McLaughlin, A., Low, A., Ostrow, A., Ananthram, A., et al. Openai gpt-5 system card. _arXiv preprint arXiv:2601.03267_, 2025.

- Stern, M., Shazeer, N., and Uszkoreit, J. Blockwise parallel decoding for deep autoregressive models. _Advances in Neural Information Processing Systems_, 31, 2018.

- Sun, H., Chen, Z., Yang, X., Tian, Y., and Chen, B. Triforce: Lossless acceleration of long sequence generation with hierarchical speculative decoding. _arXiv preprint arXiv:2404.11912_, 2024.

- Wang, J., Su, Y., Li, J., Xia, Q., Ye, Z., Duan, X., Wang, Z., and Zhang, M. Opt-tree: Speculative decoding with adaptive draft tree structure. _Transactions of the Association for Computational Linguistics_, 13:188–199, 2025.

- Wei, J., Wang, X., Schuurmans, D., Bosma, M., Xia, F., Chi, E., Le, Q. V., Zhou, D., et al. Chain-of-thought prompting elicits reasoning in large language models. _Advances in neural information processing systems_, 35:24824–24837, 2022.

- Xia, H., Yang, Z., Dong, Q., Wang, P., Li, Y., Ge, T., Liu, T., Li, W., and Sui, Z. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. _Findings of the Association for Computational Linguistics: ACL 2024_, pp. 7655–7671, 2024.

- Xu, A., Lin, B., Xue, B., Wang, B., Xu, B., Wu, B., Zhang, B., Lin, C., Dong, C., Ling, C., et al. Deepseek-v4: Towards highly efficient million-token context intelligence. _arXiv preprint arXiv:2606.19348_, 2026.

- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., et al. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_, 2025.

- Yang, P., Du, C., Zhang, F., Wang, H., Pang, T., Du, C., and An, B. Longspec: Long-context lossless speculative decoding with efficient drafting and verification. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pp. 1826–1844, 2026.

- Yao, J., Chen, K., Zhang, K., You, J., Yuan, B., Wang, Z., and Lin, T. Deft: Decoding with flash tree-attention for efficient tree-structured llm inference. In _International Conference on Learning Representations_, volume 2025, pp. 66657–66688, 2025.

- Ye, Z., Chen, L., Lai, R., Lin, W., Zhang, Y., Wang, S., Chen, T., Kasikci, B., Grover, V., Krishnamurthy, A., et al. Flashinfer: Efficient and customizable attention engine for llm inference serving. _Proceedings of Machine Learning and Systems_, 7, 2025.

- Zhang, L., Wang, X., Huang, Y., and Xu, R. Learning harmonized representations for speculative sampling. In _International Conference on Learning Representations_, volume 2025, pp. 35367–35388, 2025.

- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E., et al. Judging llm-as-a-judge with mt-bench and chatbot arena. _Advances in neural information processing systems_, 36: 46595–46623, 2023.

- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., et al. Sglang: Efficient execution of structured language model programs. _Advances in neural information processing systems_, 37:62557–62583, 2024.

- Zhou, Y., Lyu, K., Rawat, A. S., Menon, A. K., Rostamizadeh, A., Kumar, S., Kagy, J.-F., and Agarwal, R. Distillspec: Improving speculative decoding via knowledge distillation. In _International Conference on Learning Representations_, volume 2024, pp. 32011–32050, 2024.

## A. Experimental Configuration

**Runtime and baseline setup.** All evaluations run in BF16 on 1× NVIDIA H100 80 GB using SGLang revision c757c4bb7c55 and DominoTree revision 6f5a2bfec7bb. Official baseline checkpoints are evaluated under common sampling settings (temperature 1.0, top-_p_ =1.0, no top-_k_ filtering, seed 42, 40,960-token context window with 128 tokens reserved when computing the output cap). For Qwen3-4B and Qwen3-8B, DFlash, Domino, DominoTree, and Ocyroe use block width _B_ =16, with a 32-node candidate tree (_N_ =33 verification slots including the committed root) for DominoTree and Ocyroe. EAGLE-3 uses 3 drafting steps, top-_k_ =4, and 16 verification slots; DSpark uses 7 draft positions and 8 verification slots. For Qwen3-14B, DFlash uses 7 draft positions with the DeepSpec block executor; DDTree constructs 32-node trees from the DFlash draft (width 16 for 4B/8B, width 7 for 14B) verified by SGLang tree verification. Correctness is scored on the final answer extracted after the thinking trace; Ocyroe disables split-KV for the short suffix pass.

**Training recipe.** Training prompts are drawn from Puzzle-KD-Nemotron-Post-Training-Dataset-v2, CodeAlpaca, ShareGPT, and UltraChat (Ding et al., 2023) with benchmark overlap filtering; each target generates trajectories until EOS or the context limit (Table 5). Each optimizer step accumulates 8 trajectories with up to 256 uniform anchors each. Teacher context features and top-128 probabilities are computed on-the-fly with bounded buffering and renormalized over the top-128 support. We train with fixed base auxiliary weight _λ_ =0.25, depth decay _γ_ =0.95, learning rate 4 × 10<sup>−5</sup>, and 4% linear warmup for up to 6 epochs, validating every 250 steps on up to 64 anchors per trajectory with the 32-node tree builder and early-stopping after 6 non-improving checks past epoch 1. The drafter is initialized from Domino on Qwen3-4B/8B and, on Qwen3-14B, from DFlash with an added GRU head whose final residual projection is zero-initialized.

**Pruning analysis and exactness test.** We sample 8 anchors from each of 128 validation Qwen3-4B thinking trajectories (1,024 roots). Token pruning is evaluated at positions 2–16 with a top-64 shortlist under the base head; tree pruning expands 8 children per parent with beam width 32 (256-node pool) and retains 32 nodes. Ground-truth target probabilities come from causal forwards along reference continuations (token pruning) and tree-masked forwards over the 256-node pool (tree pruning). For verification equivalence, we compare Ocyroe’s decomposed attention (Equations (2) and (3)) against unified masked tree attention across 40 randomized dynamic-shape and 40 CUDA-graph cases spanning irregular tree masks and heterogeneous prefix lengths; outputs are bitwise identical in all 40/40 cases in both modes.

_Table 5._ Training corpora, selected checkpoints, and validation 32-node reference path advance.

| Target model | Mode | Train trajectories | Val. trajectories | Block / Tree budget | Selected step | Val. 32-node advance |
|---|---|---|---|---|---|---|
| Qwen3-4B | Thinking | 49,960 | 1,995 | 16 / 32 nodes | 31,250 | 6.012 |
| Qwen3-4B | Non-thinking | 49,833 | 1,995 | 16 / 32 nodes | 18,500 | 7.604 |
| Qwen3-8B | Thinking | 49,950 | 1,998 | 16 / 32 nodes | 35,250 | 6.084 |
| Qwen3-14B | Thinking | 49,965 | 1,999 | 16 / 32 nodes | 31,000 | 5.988 |

## B. Complete Benchmark Results

### B.1. Non-Thinking Evaluation

Table 6 reports the complete 12-column Qwen3-4B non-thinking evaluation at temperature 1.0.

_Table 6._ Decoding speedup over AR and accepted length _τ_ for Qwen3-4B in non-thinking mode (_T_ = 1.0). AR reports decode throughput (tok/s); bold marks the best value per column.

| Method | MATH-500 Spd. | MATH-500 τ | AIME 24 Spd. | AIME 24 τ | AIME 25 Spd. | AIME 25 τ | GPQA Spd. | GPQA τ | LCB Spd. | LCB τ | SWE Spd. | SWE τ | MT-B. Spd. | MT-B. τ | Trans. Spd. | Trans. τ | Sum Spd. | Sum τ | QA Spd. | QA τ | Math Spd. | Math τ | RAG Spd. | RAG τ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-4B (Non-thinking)** | | | | | | | | | | | | | | | | | | | | | | | | |
| AR | 232.0 | | 226.0 | | 225.8 | | 230.0 | | 228.0 | | 185.4 | | 222.1 | | 236.8 | | 230.2 | | 233.0 | | 232.8 | | 229.7 | |
| EAGLE-3 | 1.69× | 2.92 | 1.68× | 2.85 | 1.67× | 2.80 | 1.59× | 2.68 | 1.60× | 2.71 | 1.43× | 2.54 | 1.65× | 2.75 | 1.27× | 2.25 | 1.49× | 2.54 | 1.50× | 2.54 | 1.81× | 3.09 | 1.55× | 2.73 |
| DFlash | **3.92×** | 6.10 | 3.03× | 4.71 | 3.10× | 4.81 | 2.44× | 3.79 | 3.11× | 5.00 | 1.81× | 2.71 | 2.06× | 3.09 | **1.62×** | 2.67 | 1.65× | 2.57 | 1.64× | 2.54 | 3.53× | 5.53 | 1.86× | 2.89 |
| Domino | 3.29× | 6.10 | 2.44× | 4.71 | 2.34× | 4.52 | 1.97× | 3.78 | 2.92× | 5.62 | 2.22× | 3.76 | 1.95× | 3.49 | 1.34× | 2.97 | 1.61× | 2.93 | 1.57× | 3.03 | 4.36× | 8.33 | 1.85× | 3.28 |
| DominoTree | 3.67× | 8.02 | 2.74× | 6.15 | 2.83× | 6.32 | 2.30× | 5.13 | 2.99× | 6.87 | 1.78× | 5.01 | 2.29× | 4.92 | 1.56× | 3.97 | 1.86× | 4.17 | 1.94× | **4.30** | 4.48× | 9.96 | 2.08× | 4.63 |
| DDTree | 3.37× | 7.73 | 2.68× | 6.18 | 2.62× | 6.09 | 2.29× | 5.22 | 2.66× | 6.70 | 1.29× | 3.71 | 1.92× | 4.23 | 1.35× | 3.53 | 1.54× | 3.54 | 1.54× | 3.50 | 3.18× | 7.26 | 1.76× | 4.01 |
| DSpark | 3.54× | 5.75 | 2.56× | 4.96 | 3.13× | 5.15 | 2.02× | 4.05 | 1.69× | 5.12 | 1.73× | 3.60 | 1.70× | 3.71 | 1.48× | 3.11 | 1.22× | 3.08 | 1.01× | 3.28 | 1.64× | 6.30 | 1.13× | 3.52 |
| Ocyroe | **3.92×** | **8.67** | **3.20×** | **6.82** | **3.21×** | **6.84** | **2.52×** | **5.63** | **3.28×** | **7.06** | **2.74×** | **5.89** | **2.40×** | **4.97** | 1.56× | **4.04** | **1.96×** | **4.29** | **1.96×** | 4.24 | **5.08×** | **11.09** | **2.21×** | **4.75** |

### B.2. Absolute Decoding Speeds

Table 7 reports absolute decode throughputs (tokens/s) corresponding to the relative speedups in Table 1 across all three target sizes.

_Table 7._ Absolute decode throughput (tok/s) in thinking mode (_T_ = 1.0) corresponding to Table 1; bold marks the best value per column. GPQA: GPQA-Diamond; LCB: LiveCodeBench-v6; SWE: SWE-bench Verified.

| Method | MATH-500 | AIME 24 | AIME 25 | GPQA | LCB | SWE | MT-B. | Trans. | Sum. | QA | Math | RAG |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Qwen3-4B** | | | | | | | | | | | | |
| AR | 222.6 | 208.2 | 204.1 | 219.8 | 212.4 | 199.5 | 229.6 | 235.4 | 233.2 | 234.3 | 231.5 | 232.2 |
| EAGLE-3 | 349.3 | 322.6 | 317.0 | 332.3 | 326.9 | 284.3 | 357.6 | 325.6 | 328.6 | 348.2 | 373.9 | 358.1 |
| DFlash | 456.2 | 364.8 | 329.1 | 366.1 | 333.8 | 278.1 | 413.4 | 430.3 | 338.3 | 363.2 | 464.8 | 398.1 |
| Domino | 425.2 | 366.3 | 344.0 | 337.7 | 360.9 | 331.1 | 392.1 | 398.2 | 326.9 | 350.6 | 469.0 | 392.6 |
| DominoTree | 465.2 | 346.7 | 343.3 | 375.3 | 354.6 | 288.8 | 447.5 | 448.1 | 378.1 | 412.8 | 511.0 | 451.4 |
| DDTree | 403.8 | 285.4 | 263.8 | 331.9 | 289.5 | 212.1 | 389.3 | 411.8 | 329.3 | 349.4 | 430.0 | 381.7 |
| DSpark | 540.1 | 466.1 | 466.3 | 458.0 | 451.1 | 257.4 | 483.6 | 475.0 | 400.2 | **532.0** | 555.0 | **487.4** |
| Ocyroe | **644.3** | **564.4** | **560.6** | **460.3** | **536.3** | **435.3** | **500.1** | **505.0** | **411.5** | 439.7 | **622.8** | 484.2 |
| **Qwen3-8B** | | | | | | | | | | | | |
| AR | 146.4 | 113.4 | 117.4 | 141.5 | 142.6 | 137.0 | 150.3 | 152.6 | 151.7 | 151.6 | 150.7 | 151.4 |
| EAGLE-3 | 259.1 | 243.7 | 243.1 | 249.7 | 251.2 | 227.1 | 260.5 | 242.6 | 243.2 | 246.3 | 275.9 | 265.4 |
| DFlash | 320.4 | 246.5 | 231.7 | 255.1 | 223.1 | 201.0 | 280.4 | 290.1 | 235.0 | 249.1 | 327.7 | 269.7 |
| Domino | 286.6 | 286.4 | 292.4 | 266.1 | 264.4 | 244.9 | 280.5 | 288.3 | 244.9 | 249.7 | 341.6 | 284.9 |
| DominoTree | 370.1 | 314.3 | 291.0 | 306.1 | 285.0 | 240.7 | 336.3 | 343.7 | 294.3 | 305.2 | 397.1 | 344.0 |
| DDTree | 293.1 | 239.7 | 217.9 | 257.4 | 219.0 | 181.3 | 301.7 | 315.1 | 260.7 | 268.1 | 353.6 | 298.4 |
| DSpark | 398.4 | 337.7 | 353.0 | 341.1 | 339.7 | 292.2 | 349.6 | 336.5 | 294.6 | 320.2 | 403.2 | 347.6 |
| Ocyroe | **524.0** | **475.0** | **464.9** | **392.7** | **423.0** | **360.8** | **402.3** | **417.2** | **343.3** | **348.8** | **502.6** | **389.7** |
| **Qwen3-14B** | | | | | | | | | | | | |
| AR | 87.7 | 85.1 | 84.5 | 87.5 | 85.8 | 85.2 | 88.4 | 86.5 | 89.1 | 89.7 | 89.4 | 88.8 |
| EAGLE-3 | 168.7 | 157.6 | 156.2 | 152.4 | 153.0 | 144.2 | 155.2 | 147.3 | 133.4 | 141.8 | 169.6 | 145.3 |
| DFlash | 224.5 | 209.7 | 212.3 | 178.8 | 186.9 | 182.4 | 187.3 | 191.2 | 165.5 | 170.4 | 221.5 | 185.3 |
| DDTree | 238.4 | 209.7 | 208.2 | 199.0 | 198.2 | 184.3 | 214.7 | 218.6 | 191.0 | 197.8 | 242.3 | 211.8 |
| DSpark | 258.9 | 243.8 | 244.0 | 216.1 | 225.7 | 206.0 | 224.9 | 222.1 | 196.5 | 206.7 | 264.1 | 225.1 |
| Ocyroe | **361.5** | **324.3** | **331.9** | **254.5** | **295.1** | **255.6** | **272.6** | **281.0** | **229.2** | **239.8** | **340.0** | **258.8** |

### B.3. Task Correctness and Request Latency

Table 8 reports solved-problem counts across all five scored reasoning and coding benchmarks, confirming distribution-preserving speculative verification. Table 9 summarizes mean TTFT, mean request end-to-end latency, accepted length _τ_, and repetition/truncation counts on MATH-500.

_Table 8._ Task correctness (number of solved problems with one sampled completion per prompt, _T_ = 1.0). All speculative methods are distribution-preserving; small differences reflect sampling variance.

| Target | Mode | Method | MATH-500 (/500) | AIME 24 (/30) | AIME 25 (/30) | GPQA (/198) | LCB (/1055) |
|---|---|---|---|---|---|---|---|
| Qwen3-4B | Thinking | AR | 479 | 21 | 21 | 99 | 749 |
| | | EAGLE-3 | 477 | 20 | 19 | 107 | 761 |
| | | DFlash | 475 | 22 | 22 | 108 | 761 |
| | | Domino | 476 | 23 | 19 | 106 | 755 |
| | | DominoTree | 475 | 23 | 21 | 101 | 750 |
| | | DDTree | 471 | 23 | 19 | 112 | 754 |
| | | DSpark | 478 | 20 | 22 | 106 | 766 |
| | | Ocyroe | 478 | 22 | 22 | 100 | 757 |
| Qwen3-8B | Thinking | AR | 483 | 24 | 22 | 116 | 779 |
| | | EAGLE-3 | 488 | 24 | 23 | 122 | 772 |
| | | DFlash | 484 | 23 | 22 | 115 | 772 |
| | | Domino | 483 | 23 | 20 | 119 | 776 |
| | | DominoTree | 491 | 25 | 19 | 116 | 782 |
| | | DDTree | 489 | 24 | 21 | 117 | 778 |
| | | DSpark | 488 | 21 | 21 | 123 | 779 |
| | | Ocyroe | 482 | 21 | 21 | 123 | 787 |
| Qwen3-14B | Thinking | AR | 488 | 24 | 24 | 119 | 813 |
| | | EAGLE-3 | 486 | 20 | 21 | 127 | 816 |
| | | DFlash | 485 | 24 | 19 | 121 | 809 |
| | | DDTree | 485 | 22 | 24 | 121 | 812 |
| | | DSpark | 487 | 25 | 23 | 122 | 819 |
| | | Ocyroe | 488 | 25 | 24 | 120 | 813 |
| Qwen3-4B | Non-thinking | AR | 408 | 8 | 5 | 76 | 392 |
| | | EAGLE-3 | 397 | 7 | 5 | 79 | 389 |
| | | DFlash | 395 | 9 | 5 | 83 | 379 |
| | | Domino | 404 | 6 | 6 | 92 | 387 |
| | | DominoTree | 406 | 6 | 6 | 91 | 397 |
| | | DDTree | 400 | 5 | 6 | 78 | 382 |
| | | DSpark | 405 | 8 | 6 | 91 | 398 |
| | | Ocyroe | 403 | 6 | 4 | 86 | 385 |

_Table 9._ Mean time-to-first-token (TTFT), request end-to-end latency (E2E), accepted length _τ_, and output usability (repetitions and truncations across all 500 prompts) on MATH-500 in thinking mode (_T_ = 1.0).

| Target | Method | TTFT (ms) | Mean E2E (s) | Accepted length _τ_ | Repeated | Truncated |
|---|---|---|---|---|---|---|
| Qwen3-4B | AR | 14.07 | 18.59 | 1.00 | 0 | 0 |
| | EAGLE-3 | 22.50 | 11.99 | 2.71 | 0 | 0 |
| | DFlash | 18.71 | 8.95 | 3.21 | 0 | 0 |
| | Domino | 12.16 | 9.69 | 3.52 | 0 | 0 |
| | DominoTree | 14.47 | 8.82 | 4.94 | 0 | 0 |
| | DDTree | 13.64 | 10.06 | 4.44 | 0 | 0 |
| | DSpark | 17.88 | 7.78 | 3.88 | 0 | 0 |
| | Ocyroe | 16.61 | **6.58** | **6.41** | 0 | 0 |
| Qwen3-8B | AR | 13.99 | 32.54 | 1.00 | 0 | 0 |
| | EAGLE-3 | 22.53 | 18.01 | 2.68 | 0 | 0 |
| | DFlash | 18.60 | 14.86 | 3.16 | 0 | 0 |
| | Domino | 16.51 | 16.80 | 3.62 | 0 | 0 |
| | DominoTree | 15.47 | 12.50 | 5.00 | 0 | 0 |
| | DDTree | 18.78 | 15.67 | 4.46 | 0 | 0 |
| | DSpark | 19.07 | 11.91 | 3.94 | 0 | 0 |
| | Ocyroe | 14.80 | **8.98** | **6.46** | 0 | 0 |
| Qwen3-14B | AR | 22.28 | 45.95 | 1.00 | 0 | 1 |
| | EAGLE-3 | 35.21 | 22.90 | 2.64 | 0 | 0 |
| | DFlash | 23.60 | 17.18 | 3.31 | 0 | 0 |
| | DDTree | 19.02 | 16.06 | 4.35 | 0 | 0 |
| | DSpark | 29.55 | 15.23 | 3.96 | 0 | 0 |
| | Ocyroe | 22.13 | **11.22** | **6.48** | 0 | 1 |

### B.4. Long-Context SWE-bench and Steady-State Concurrency Details

Table 10 details SWE-bench Verified replay performance across the three input-context buckets (29,319 total requests, with prefix caching enabled within each episode and cleared between episodes). Holding the Ocyroe 4B draft fixed across 1,089 SWE-bench calls spanning the three buckets, decomposed verification raises throughput from 403.1 → 474.2 tok/s (+17.6%, under 16K), 254.9 → 362.7 tok/s (+42.3%, 16K–32K), and 200.0 → 330.8 tok/s (+65.4%, 21.47 → 13.44 ms/round at 32K–40K). Table 11 reports closed-loop concurrent serving: each cell keeps _C_ requests in flight, refilling from the MATH-500 prompts as requests finish, and counts tokens generated in a 300-second window after a 20-second warmup. The server admits up to 16 running requests, so no request ever waits in its queue; we verify this from the scheduler logs.

_Table 10._ SWE-bench replay decode throughput (tok/s), accepted length _τ_, and mean speculative round time (ms) grouped by input context length on Qwen3-4B (thinking, _T_ = 1.0). Prefix cache is enabled within each episode history and cleared between episodes.

| Method | < 16K (18,013 reqs) Tok/s | < 16K τ | < 16K ms/rd | 16K–32K (9,232 reqs) Tok/s | 16K–32K τ | 16K–32K ms/rd | 32K–40K (2,074 reqs) Tok/s | 32K–40K τ | 32K–40K ms/rd |
|---|---|---|---|---|---|---|---|---|---|
| AR | 207.6 | 1.00 | 4.82 | 182.8 | 1.00 | 5.47 | 164.4 | 1.00 | 6.08 |
| EAGLE-3 | 301.4 | 2.64 | 8.75 | 252.0 | 2.56 | 10.17 | 218.6 | 2.54 | 11.62 |
| DFlash | 318.5 | 2.33 | 7.29 | 213.0 | 1.72 | 8.08 | 173.6 | 1.52 | 8.77 |
| Domino | 366.2 | 3.04 | 8.30 | 270.5 | 2.47 | 9.12 | 217.4 | 2.14 | 9.82 |
| DominoTree | 350.0 | 4.32 | 12.33 | 209.1 | 3.58 | 17.11 | 143.8 | 3.09 | 21.48 |
| DDTree | 267.0 | 3.36 | 12.58 | 143.5 | 2.48 | 17.25 | 100.8 | 2.18 | 21.56 |
| DSpark | 283.1 | 3.21 | 11.34 | 216.9 | 2.63 | 12.13 | 160.3 | 2.28 | 14.19 |
| Ocyroe | **467.3** | **5.01** | 10.70 | **375.0** | **4.59** | 12.22 | **323.7** | **4.43** | 13.66 |

_Table 11._ Steady-state system throughput (tok/s) and accepted length _τ_ under closed-loop concurrent serving on MATH-500 (Qwen3-4B, thinking, _T_ = 1.0). Each cell keeps _C_ requests in flight for a 300-second window after a 20-second warmup; the server never queues requests. Both Ocyroe rows use one draft checkpoint with different tree budgets.

| Method | Steady-state throughput (tok/s) _C_ = 1 | _C_ = 2 | _C_ = 4 | _C_ = 8 | Accepted length _τ_ _C_ = 1 | _C_ = 2 | _C_ = 4 | _C_ = 8 |
|---|---|---|---|---|---|---|---|---|
| AR | 218 | 393 | 737 | 1,220 | 1.00 | 1.00 | 1.00 | 1.00 |
| EAGLE-3 | 344 | 585 | 1,045 | 1,529 | 2.72 | 2.71 | 2.71 | 2.71 |
| DFlash | 404 | 760 | 1,481 | 2,401 | 2.98 | 3.08 | 3.20 | 3.16 |
| Domino | 391 | 695 | 1,363 | 2,268 | 3.31 | 3.34 | 3.51 | 3.48 |
| DSpark | 530 | 1,009 | 1,810 | 2,809 | 3.77 | 3.85 | 3.85 | 3.81 |
| DominoTree | 399 | 760 | 1,154 | 1,280 | 4.63 | 4.92 | 4.92 | 4.94 |
| DDTree | 349 | 574 | 922 | 1,174 | 4.10 | 4.16 | 4.42 | 4.53 |
| Ocyroe (32-node tree) | **625** | **1,134** | 1,984 | 2,782 | 6.24 | 6.29 | 6.27 | 6.36 |
| Ocyroe (16-node tree) | 571 | 1,127 | **1,987** | **3,094** | 5.41 | 5.68 | 5.57 | 5.61 |
