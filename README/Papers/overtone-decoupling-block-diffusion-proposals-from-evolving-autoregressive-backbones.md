# OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones

> **Paper metadata**
>
> - **Authors:** Fanzhe Wei, Chenyu Wang, Li Liu
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-16; revision 2026-12-20
> - **Identifier:** arXiv:2612.25785v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.25785v2)
> - **Ingest source:** `README/Papers/pdfs/overtone-decoupling-block-diffusion-proposals-from-evolving-autoregressive-backbones.pdf` ([PDF](https://arxiv.org/pdf/2612.25785))
> - **Source SHA-256:** `e9d843bd38e1411ed349483cdeecac4129caf177e1a2cd67759b8b295a7320bc`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2612.25785v2) — Renewal boundaries, single-chain recurrence, transactional state and compressed-page commit in Appendix B; HTML SHA-256 `e8cd3062d7e1be38afc888ed4486e8e689fa9e60970465a6b1757191af9077f9`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [DASH: Drafting from Activations and State of Hybrids](./dash-drafting-from-activations-and-state-of-hybrids.md) — Identify which target state the proposer reads and which it must not change.
- [DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation](./dspine2-scaling-speculative-decoding-with-hybrid-linear-sparse-context-and-layer.md) — Identify which target state the proposer reads and which it must not change.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)

---

# OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones

Fanzhe Wei, Chenyu Wang, Li Liu

Metask Lab

```
{fanzhe.wei,rain,muriel.liu}@metask.ai
```

## Abstract

Full-weight block-diffusion conversion rewrites each new autoregressive (AR) backbone, entangling its target distribution, tokens per round, and cost per round. We introduce Overtone, a block-diffusion proposal stream adding under 0.3% parameters to a frozen AR parent (0.51% in our rank-128 long-context variant at identical resident shadow memory): a full-depth bidirectional adapter reads committed state without writing to it, while a lightweight recurrent sampler couples tokens within each block. The parent verifies every drafted token—preserving its target distribution in exact arithmetic—and doubles as teacher, so training needs only prompts and takes hours. Holding each parent’s distribution fixed across consecutive 35B backbones isolates intra-block coupling from rejection-induced boundary shifts and reveals a simple rule: *training buys tokens per round; the backbone sets their break-even price*. On Qwen3.6 that price is high, and both Overtone and full retraining trail AR; on Qwen4 it falls, and Overtone reaches 2.0×–2.95× AR decode speed across 4K–512K (1.1×–1.9× end-to-end), transferring to vision and 4-bit quantization without retraining.

## 1 Introduction

**The co-evolution bottleneck.** Autoregressive (AR) foundation models evolve rapidly across generations, acquiring linear-time recurrent memories, compressed sparse attention, million-token contexts, and native multimodal encoders. Dual-stream block-diffusion models such as Clover-35B [6] promise parallel multi-token generation over these hybrid backbones, yet full-weight post-training welds the diffusion stream to a single 70 GB checkpoint and shifts three quantities at once: the *target distribution*, *accepted progress per round*, and *execution cost per round*. When Clover-35B rewrites every parameter of Qwen3.6—gaining on logic and formatting while dropping 7–8 pp on frontier math and knowledge—no measurement on that checkpoint alone separates target drift from proposal quality or two-pass backbone cost.

**Decoupling proposals from a frozen parent.** Exact speculative verification [4, 10] provides an experimental clamp: generators verified against the same causal policy emit the *same distribution of language* while traversing different *distributions of computation* (§2). Overtone realizes this factorization on full-depth stateful sparse MoE backbones while adding under 0.3% trained parameters (96.0M on 35B parents) and mutating zero base bytes (Figure 1). A 40-layer bidirectional adapter reads committed Gated-DeltaNet (GDN), sparse-attention, and MoE states without writing back (§3.1), while a lightweight recurrent sampler couples intra-block tokens along a single chain without extra backbone passes or tree-ancestry masks (§3.2). Unlike external shallow drafters requiring multi-layer verifier hidden states and dedicated KV caches [5, 13]—or one-layer MTP heads capped to four-token sparse windows—Overtone retains all 40 bidirectional layers in situ so block-diffusion co-evolves directly with each new hybrid AR parent (§6).

**Coupling, endogenous renewal, and backbone pricing.** Clamping the parent’s target law separates two drivers of block progress. First, from a fixed prefix, coupling tokens across a 16-token block slightly trades first-slot greedy match (93% → 91%) to multiply fifteenth-slot survival sevenfold, earning over half of its gain in the back half of the block (§5.2). Second, because rejections end rounds early, live renewal concentrates block starts on difficult spans, lowering realized progress ∼19% below fixed stride-16 grids while enabling hours-scale adaptation directly from raw prompts via one linear-time interleaved scan with 0 GB rollout storage (§4). Applying this identical recipe across Qwen3.6-35B-A3B and Qwen4-35B-A3B exposes the governing rule (§5.3): on memory-light Qwen3.6, a 16-token round costs nearly six AR steps and rewriting 360× more weights in Clover-35B buys < 0.5 extra exact tokens, leaving both below fused single-GPU AR; on memory-heavier sparse Qwen4, per-step AR traffic halves the break-even bar, turning 4–9 kept tokens/round into 2.0×–2.95× pure-decode speedup across 4K–512K contexts (1.1×–1.9× end-to-end, where doubling pre-merged adapter rank adds zero resident HBM) with zero-retrain transfer to vision and 4-bit parents (§5.4).

**Contributions. (1)** A read-only 40-layer bidirectional adapter and single-chain recurrent sampler over stateful GDN, QSA, and MoE backbones with transactional rollback and 1.35 GiB FP8 shadows (§3); **(2)** analytical and controlled separation of deep-slot coupling from rejection-induced boundary concentration, enabling 0 GB prompt-only co-evolution (§4); and **(3)** seven-suite ±2.5 pp macro equivalence (14,772 paired evals) across Qwen3.6 and Qwen4, same-stack pricing against Clover-35B, skipped-layer and Top-8 routing controls, and zero-retrain VLM and W4A16 transfer (§5).

**Figure 1: Read committed state without writing to it. (a)** The 40-layer Overtone proposal stream reads committed state of frozen parent *W*₀ under an identity transition on recurrent and sparse-attention memory; causal verification and transactional rollback restore hybrid state through the last accepted token (TV = 0 in exact arithmetic). **(b)** Rejection or full acceptance advances *b*ₘ₊₁ = *b*ₘ + *K*ₘ(θ) + 1; one interleaved causal scan recovers committed teacher targets with 0 GB rollout storage, updating 96.0M parameters (< 0.3% of 35B).

## 2 Fixed-Target Block Generation

Any draft-and-verify block generator is governed by three quantities: the *target* distribution it preserves, expected *progress* committed per round, and relative round *cost* (Figure 2). Target preservation is a correctness constraint; progress and cost determine speedup once that constraint holds.

**Renewal trajectory and exactness.** Let $W_{0}$ denote the frozen parent (or $W_{s}$ with a committed target gate). Prefilling prompt $q=x_{0:P-1}$ initializes causal hybrid state and emits $x_{P}$ at boundary $b_{0}=P$. At round $m$, proposal $\theta$ drafts $S=B-1$ tokens from committed prefix $x_{\leq b_{m}}$, and one causal pass evaluates target conditionals across all $B$ slots. If $K_{m}\in\{0,\dots,B-1\}$ consecutive candidates pass, appending a residual correction upon first rejection or a bonus token upon full acceptance advances $\kappa_{m}=K_{m}+1$ tokens:

$$
b_{m+1} = b_m + K_m(\theta) + 1, \qquad b_0 = P. \tag{1}
$$

On stateful hybrid models, exactness requires that drafting never mutate recurrent memory and rejection roll back all speculative state transitions cleanly.

**Proposition 1** (Exactness under transactional hybrid rollback). *Suppose drafting leaves committed causal state unchanged, verification evaluates causal target conditionals $p_j$ on the proposed prefix under $W_s$ while advancing token-frequency penalty masks slot by slot, and rejection rolls back recurrent, convolutional, and sparse-attention state through $t' = b_m + K_m$. Then in exact arithmetic, deterministic greedy verification ($T = 0$) and Top-$K_d$ maximal-coupling verification ($T > 0$, accepting $\hat{y}_j \sim r_j$ with probability $\min\{1, p_j(\hat{y}_j)/r_j(\hat{y}_j)\}$ and resampling from $[p_j - r_j]_+ / \sum_u [p_j(u) - r_j(u)]_+$ upon rejection) emit sequences distributed identically to sequential causal decoding, $P^{\mathrm{emit}}_{W_s,\theta}(\cdot \mid q) = P_{W_s}(\cdot \mid q)$.*

At each reached slot, min(*p*ⱼ, *r*ⱼ) + [*p*ⱼ − *r*ⱼ]₊ = *p*ⱼ identically even when *r*ⱼ uses a sparse top-*K*_d shortlist or reduced precision, while rollback restores the exact causal state invariant at *b*ₘ₊₁ (inductive proof, FP8 precision-asymmetry corollary, and Markov fault enumeration in Appendix B.1).

**Progress, cost, and break-even.** With the target law clamped by Proposition 1, proposals vary only computation through two observables: **(1) Committed progress** κ̄_θ = 𝔼_{z∼µ_θ}[m_θ(z)], averaging local expected progress m_θ(b) = 1 + ∑_{j=1}^{B−1} Pr_θ(K ≥ j | b) over prefix regimes z_m = ψ(x_{≤b_m}) visited under the stationary law µ_θ of (1); and **(2) Normalized round cost** ρ_dec = t_round/t_AR relative to one native AR decode step (with workload-level implied break-even ρ_eff := κ̄_θ/S_E2E including prefill and scheduling):

$$
S_{\mathrm{dec}} = \frac{\bar{\kappa}_\theta}{\rho_{\mathrm{dec}}} > 1 \iff \bar{\kappa}_\theta > \rho_{\mathrm{dec}}. \tag{2}
$$

Sections 3–4 analyze how architecture and boundary renewal govern κ̄_θ and ρ_dec; §5 prices both across backbones.

**Figure 2: Parameter cost, throughput, and target preservation. (a)** Single-H200 throughput vs. updated parameter share (Overtone: 96M trained, 1.35 GiB FP8 shadow; Qwen3.6 MC40 and Qwen4 4K-60 slices are plotted for *within-backbone* comparison only, with matched workloads in Table 4); filled markers denote exact verification (TV = 0), open markers threshold decoding. **(b)** Full-weight Clover-35B shifts Qwen3.6 target scores [6], motivating fixed-target pairing (§5.1).

**Table 1: Proposal stream anatomy on a 35B hybrid MoE (*B* = 16).** All 256 routed experts (91.9% of Qwen4 weights) stay frozen and shared; 35B/300B scaling projections in Appendix D.

| Proposal Component | Trained Params | Resident HBM | Step Overhead |
|---|---|---|---|
| 40L Bidirectional Adapter | 83.40M (0.238%) | 1.35 GiB (FP8)† | 0.00 ms inline |
| Recurrent Block Sampler | 12.63M (0.036%) | 0.02 GiB (BF16) | 0.95 ms graph |
| Draft KV / GDN Writes | 0 | 0.00 GiB | 0.00 ms |
| **Total Proposal Stream** | **96.03M (0.274%)** | **1.37 GiB** | **0.95 ms + 1 pass** |

> † Pre-merging 330 rank-64 adapters into 240 per-channel FP8 projections (1.31 GiB + 40.2 MiB BF16 router gates + < 2.5 MiB scales; vs. 2.66 GiB BF16) eliminates inline LoRA GEMMs; doubling rank to *r* = 128 (178.6M total, 0.51%) occupies the identical 1.35 GiB shadow HBM.

## 3 OVERTONE: One Backbone, Two Streams

Overtone enforces one state contract: *read every committed state, write none* (Table 1). At boundary *b*ₘ, causal state covers 0 . . . *b*ₘ − 1; slot 0 holds anchor *x*_{b_m} followed by *S* = *B* − 1 = 15 learned mask embeddings. One 40-layer *bidirectional adapter* pass extracts block features, and a *recurrent sampler* couples draws across all 15 slots before one causal pass verifies all *B* = 16 positions.

### 3.1 Reading Without Writing: The Bidirectional Adapter

**Identity transition on GDN layers.** In the 30 GDN layers of Qwen3.6 and Qwen4, each head updates fast-weight matrix *S*ₜ ∈ ℝ^{d_v×d_k} [31] via width-four causal convolutions producing (*q*ₜ, *k*ₜ, *v*ₜ), decay αₜ = exp(γₜ), and write gate βₜ:

$$
S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top, \qquad o_t = \sigma(z_t) \odot \mathrm{RMSNorm}(S_t q_t). \tag{3}
$$

Across all *B* draft slots, clamping (*k*, *v*, γ, β) = (0, 0, 0, 0) inside the transition sets α = 1 and *S*_post-draft = *S*_{b_m−1}. Each slot *j* queries pre-anchor memory *S*_{b_m−1}*q*ⱼ while running local convolutions in private buffers; per-head mixing scales fuse this readout with intra-block bidirectional attention and a right-looking conv residual without mutating *S*_{b_m−1}.

**Sparse attention, VLM coordinates, and coreset routing.** In the 10 attention layers (full attention on Qwen3.6; 4:1 page-compressed QSA up to 1M context on Qwen4), draft queries attend jointly to committed history and all *B* slots while writing zero KV entries. On Qwen4-VL (27-layer vision encoder frozen), applying 3D M-RoPE offsets only to draft query/key coordinates preserves cross-modal phase continuity under linear cache indexing. Rank-64 adapters attach only to shared attention, GDN, router-gate, and shared-expert matrices, leaving all 256 routed experts frozen; cumulative-probability coreset pruning (τ = 0.92, min 12 experts/block) trims tail draft expert dispatches while keeping verification routing exact (Appendix E).

### 3.2 Coupling Within a Block: The Recurrent Sampler

**Why exact parallel marginals collapse.** Parallel marginals q_s^marg(· | x_{≤b_m}) propose independent draws ∏_{s=1}^{S} q_s^marg( d̂_s | x_{≤b_m}). On two equiprobable branches P(A^S | x_{≤b_m}) = P(B^S | x_{≤b_m}) = ½ (A ≠ B) verified at T > 0, even *exact* marginals (q_s^marg(A) = q_s^marg(B) = ½) diverge at S = 15: *(i) Independent sampling (T_d = T)* passes slot 1 onto d̂₁ ∈ {A, B} then halves survival each slot (Pr(K ≥ k) = 2^{−(k−1)}, E[K] = 2(1 − 2^{−S}) ≈ 2.0); *(ii) Uncoupled cooling (T_d → 0, e.g. AS)* passes slot 1 with probability ½ and matches remaining slots (E[K] = S/2 = 7.5); *(iii) Coupled sampling (T_d = T)* draws d̂₁ ∼ Unif{A, B} and locks d̂_s = d̂₁ for s ≥ 2, reaching E[K] = S = 15.0. Uncoupled drafters must therefore cool toward greedy decoding, whereas token conditioning multiplies deep-slot survival and unlocks T_d > 0 sampling (§5.2).

**Single-chain pre-projected recurrence.** To factorize proposals into $r_{\theta,\psi}(\hat{d}_{1:S}\mid x_{\leq b_{m}})=\prod_{s=1}^{S}r_{s}(\hat{d}_{s}\mid x_{\leq b_{m}},\hat{d}_{<s})$ without a second backbone pass, the sampler scores each slot’s top-$K$ shortlist $\mathcal{C}_{s}=(c_{s,1},\dots,c_{s,K})$ from adapter state $h_{s}$∈ℝ<sup>H</sup>, logits $ℓ_{s,1:K}$, and 4D uncertainty summary $ϕ_{s}$. Writing $\mathrm{RN}$ for $\mathrm{RMSNorm}$, one parallel pre-pass projects slot features and attention-pools initial state $g_{0}$∈ℝ<sup>d</sup>:

$$
u_s = W_h \mathrm{RN}(h_s) + W_{\mathrm{stat}}\phi_s + b_{\mathrm{stat}} + e^{\mathrm{slot}}_s, \qquad g_0 = \tanh\left(\mathrm{RN}\left(\sum_{s=1}^{S} \mathrm{softmax}_s(w_{\mathrm{pool}}^\top u_s)\, u_s\right)\right). \tag{4}
$$

Seeded with d̂₀ = x_{b_m}, a one-layer GRU (d = 1024) unrolls S = 15 steps in one static CUDA Graph (0.95 ms/round, zero host sync), embedding d̂_{s−1} via frozen table E:

$$
x_s = \mathrm{SiLU}\left(\mathrm{RN}\left(W_e \mathrm{RN}(E[\hat{d}_{s-1}]) + u_s\right)\right), \quad g_s = \mathrm{GRUCell}(x_s, g_{s-1}), \quad \Delta h_s = W_{\mathrm{out}} \mathrm{RN}(g_s),
$$
$$
\tilde{\ell}_{s,k} = \ell_{s,k} + \langle \Delta h_s, W_{\mathrm{head}}[c_{s,k}]\rangle \quad (1 \le k \le K). \tag{5}
$$

Zero-initializing W_out matches the uncoupled adapter at step 0; single-chain output verifies across B = 16 causal slots without tree masks and narrows zero-shot to B(c) ∈ {16, 8, 4} under concurrency.

### 3.3 Precision-Asymmetric Shadows and Rollback

Because causal verification alone fixes the target law (Proposition 1), rank-64 adapters are pre-merged into dense draft projections and quantized per channel to FP8 (E4M3):

$$
W^{\mathrm{fp8}}_{\mathrm{draft}, s} = Q_{\mathrm{E4M3}}\left(W^{\mathrm{fp32}}_0 + s\, B^{\mathrm{fp32}}_{\mathrm{lora}} A^{\mathrm{fp32}}_{\mathrm{lora}}\right), \tag{6}
$$

halving shadow HBM from 2.66 to 1.35 GiB while keeping BF16 verification untouched—and making resident shadow memory and inline draft latency invariant to adapter rank r (§5.3). Verification stages B causal steps from $\mathcal{S}(x_{0:b_m-1})$; after $K_m$ acceptances, commit retains state through t<sup>′</sup> = $b_m + K_m$—restoring GDN matrix S<sub>t′</sub> and width-four conv window, and rolling QSA back to ⌊(t<sup>′</sup> + 1)/4⌋ finalized pages plus the (t<sup>′</sup> + 1) mod 4 ring buffer (Appendix B.1). Optional threshold δ ∈ (0, 1] accepts non-control tokens with $p_j(d̂_j) ≥ θ_j(δ)$, interpolating between exact greedy (δ = 0) and 0.6 exp($−H_j$) (δ = 0.6).

## 4 Learning at Endogenous Block Boundaries

Coupling governs how far a block survives from a fixed prefix; verification governs which prefix the next block visits. Because a stride-B grid steps uniformly by B—even where live rejection advances by one token—optimizing κ̄_θ = 𝔼_{z∼µ_θ}[m_θ(z)] requires modeling both local survival m_θ and boundary occupancy µ_θ.

### 4.1 Prefix Survival and Two-Stage Objectives

At slot j ∈ {1, . . . , B − 1} from boundary b and accepted prefix y_{1:j−1}, let p_j and q_j have TV_j = ½‖p_j − q_j‖₁ and overlap α_j = 1 − TV_j.

**Proposition 2** (Block acceptance identity and survival sensitivity). *Under maximal slotwise coupling with overlap α_j = 1 − TV_j and overlap transition law p̄_j(v) = min(p_j(v), q_j(v))/α_j, expected accepted length K = m_θ(b) − 1 satisfies*

$$
\mathbb{E}[K] = \sum_{j=1}^{B-1} \mathbb{E}_{\bar{p}}\left[\prod_{i=1}^{j}(1 - \mathrm{TV}_i)\right] \ge \sum_{j=1}^{B-1} \max\left(0, 1 - \sum_{i=1}^{j} \mathbb{E}_{\bar{p}}[\mathrm{TV}_i]\right). \tag{7}
$$

*For fixed overlaps α_{1:B−1}, the sensitivity of g(α_{1:B−1}) = ∑_{k=1}^{B−1} ∏_{i=1}^{k} α_i to slot j factors into upstream survival S_{j−1} = ∏_{i=1}^{j−1} α_i and downstream unlock potential 1 + R_{j+1} = 1 + ∑_{k=j+1}^{B−1} ∏_{i=j+1}^{k} α_i:*

$$
\frac{\partial g(\alpha_{1:B-1})}{\partial(1-\mathrm{TV}_j)} = S_{j-1}\left(1 + R_{j+1}\right), \qquad S_0 = 1,\ R_B = 0. \tag{8}
$$

**Two-stage objectives.** By (8) (Appendix B.2), slot j pays off only when earlier slots survive (S_{j−1}) and unlocks 1 + R_{j+1} tokens. Stage 1 trains the adapter via *survival-weighted distribution matching* (with delimiter calibration ℓ_C):

$$
\mathcal{L}_{\mathrm{stage1}}(\theta) = \mathbb{E}_{b,j}\left[w_{b,j}\left(\|p_j - q^\theta_j\|_1 + \lambda_{\mathrm{KL}}\mathrm{KL}(p_j\|q^\theta_j) + \lambda_{\mathrm{CE}}\mathrm{CE}(y^\star_j, q^\theta_j) + \lambda_{\mathrm{ctrl}}\ell_C(j)\right)\right]. \tag{9}
$$

Stage 2 freezes h_{1:B−1} and trains the recurrent sampler over top-K shortlists via division-free *prefix-survival optimization*, a likelihood surrogate for cumulative survival along teacher paths y⋆ (p⋆_{ψ,s} = r_ψ(y⋆_s | h_{1:B−1}, y⋆_{1:s−1})):

$$
\mathcal{L}_{\mathrm{stage2}}(\psi) = \mathcal{L}_{\mathrm{CE}}(\psi) - \lambda_{\mathrm{surv}}\sum_{m=1}^{B-1}\exp\left(\sum_{s=1}^{m}\log p^\star_{\psi,s}\right), \tag{10}
$$

while logged teacher-path ratios a_j(y) = min{1, r_j(y_j | y_{<j})/p_T(y_j | y_{<j})} calibrate per-slot draft temperatures T_d(1 . . . S) without sampling variance via (14) (Appendix B.2).

**Figure 3: Marginal slot agreement vs. endogenous renewal boundaries. (a)** Per-slot agreement rises across deep slots during Stage 1 on Qwen4, yet marginal agreement overstates prefix survival under independent errors (Proposition 2). **(b)** Moving from stride-16 grids (kept/blk) to live self-renewal (kept/rd) lowers progress by 12.8%–18.8% across Qwen3.6 and Qwen4 as rejections concentrate starts on hard spans (Proposition 3).

### 4.2 Endogenous Boundary Concentration

Let $z_{m}=\psi(x_{\leq b_{m}})\in\mathcal{Z}$ denote a finite prefix-regime state along (1), and partition a long response into piecewise-homogeneous spans $\{I_{s}\}$ of length $|I_{s}|\gg B$, token share $\pi_{s}$, and span-constant local mean progress $m_{\theta}(b)\equiv m_{s}\in[1,B]$ for $b\in I_{s}$, compared against a random-phase stride-$B$ grid ($b_{0}$<sup>grid</sup> $=P+U$, $U\sim\mathrm{Unif}\{0,\dots,B-1\}$).

**Proposition 3** (Renewal boundary concentration). *If the embedded regime chain {z_m}_{m≥0} on finite Z is ergodic with stationary law µ_θ and local expected progress m_θ(z), empirical round progress converges almost surely to κ̄_θ = 𝔼_{z∼µ_θ}[m_θ(z)]. Across piecewise-homogeneous spans {I_s} with m_θ(b) ≡ m_s on I_s, live renewal visits boundaries at per-token intensity ρ_θ(I_s) = 1/m_s + O(B/|I_s|) versus ρ_grid(I_s) = 1/B on the random-phase stride-B grid; hence as min_s |I_s|/B → ∞ (up to an O(∑_s π_s B/|I_s|) cross-span boundary remainder), boundary visits concentrate on hard spans by factor B/m_s and realized progress obeys*

$$
\frac{\rho_\theta(I_s)}{\rho_{\mathrm{grid}}(I_s)} = \frac{B}{m_s} \in [1, B], \qquad \mathbb{E}_{\mathrm{renewal}}[\kappa] = \left(\sum_s \frac{\pi_s}{m_s}\right)^{-1} \le \sum_s \pi_s m_s = \mathbb{E}_{\mathrm{grid}}[\kappa], \tag{11}
$$

*with strict inequality whenever m_s varies across positive-weight spans.*

Proposition 3 (Appendix B.3) explains why fixed grids overstate live progress (Figure 3b): a K = 0 stall span receives up to B× (16× at B = 16) higher boundary density.

### 4.3 Interleaved Packing and Zero-Disk Co-Evolution

Overlapping B-token renewal windows (K_m < B − 1) cost O(M′C) to recompute separately over length C, while reusing post-rejection verifier logits conditions targets beyond K_m + 1 on discarded draft tokens [16]. Overtone recovers exact committed teacher targets in one O(C + M′B) *interleaved scan*: causal tokens advance state to S(x_{0:b_m−1}) while zero-write noisy blocks branch from S(x_{0:b_m−1}). With the frozen parent co-resident on GPU, *zero-disk prompt-only co-evolution* generates teacher rollouts in host RAM from raw prompts and updates online at stop-gradient renewal boundaries (Appendix C).

## 5 Experimental Evaluation

**Protocol and observables.** Every experiment reports: (i) *offline grid progress* m_θ (*kept/blk*) on stride-16 teacher anchors; (ii) *online renewal progress* κ̄_θ (*kept/rd*) along live trajectories; and (iii) *matched-stack throughput* S_E2E (*tok/s* and speedup vs. native AR on the identical single-H200 SGLang 1.0.0 server [34], tp = 1, radix cache off, CUDA Graphs captured), distinguished from pure-decode speedup S_dec = κ̄_θ/ρ_dec (short 512-token caps amortize prompt prefill over fewer rounds than 4K decoding). Target fidelity is tested across seven suites: AIME26, ZebraLogic [14], GPQA-D [24], IFBench [23], SciCode [28], LiveCodeBench-v6 [8], and BFCL-v4 [21] (T = 0 on BFCL-v4; otherwise T = 0.6 with release penalties; 17-suite ledger including MMLU-Pro [29], HLE [22], τ³-Bench [32], and SWE-bench [9] in Appendix Table 11), gated via prespecified seven-suite paired cluster-bootstrap TOST (α = 0.05, ±2.5 pp).

### 5.1 Target Preservation Across Generations

Full-weight post-training in Clover-35B shifts generative policy relative to Qwen3.6 (+17.2 pp ZebraLogic, +11.0 pp IFBench, −7.1 pp AIME26; Appendix Table 9), whereas exact verification holds Overtone to each frozen parent across 14,772 paired evaluations (Table 2). On Qwen3.6 (κ̄_θ = 3.74 kept/rd), all seven paired 95% CIs span zero, passing ±2.5 pp TOST on pooled micro (−0.03 pp, p < 0.001) and equal-suite macro (−0.16 pp, [−1.33, +0.98], p < 0.001; n = 1,000 ZebraLogic p = 0.003). On Qwen4 (κ̄_θ = 4.52 kept/rd), all six contemporaneous non-BFCL 95% CIs span zero (exact 31.94% SciCode tie) and equal-suite macro reaches +0.42 pp ([−0.94, +1.73], TOST p = 0.001; −0.24 pp across six contemporaneous suites, p = 0.002), while pooled micro +4.20 pp reflects pairing live BFCL-v4 against an archived zero-penalty AR baseline (Appendix Table 10). A 100-prompt BF16 tie-margin audit confirms batched greedy divergence hazard matches native AR (0.0268 vs. 0.0293, p = 0.271).

**Table 2: Target distribution preservation across two consecutive 35B hybrid generations under exact verification.**

| Generation / Generator | AIME26 | GPQA-D | IFBench | SciCode | ZebraLogic | LCB-v6 | BFCL-v4 | Kept/rd |
|---|---|---|---|---|---|---|---|---|
| **A. Qwen3.6-35B-A3B** (7,386 paired evaluations, 1×H200 SGLang 1.0.0, T=0.6 [0.0 on BFCL-v4], 0 B base writes) | | | | | | | | |
| Frozen Parent AR | 92.92 | 84.34 | 60.00 / 66.33 | 27.78 | 96.90 | 76.65 | 62.16 | – |
| + Overtone (96.0M, 0.28%, TV=0) | 93.33 | 85.35 | 58.00 / 64.00 | 26.74 | 96.20 | 77.31 | 62.69 | 3.74 |
| Paired ∆(95% CI, pp) | +0.42 [-2.08,+2.92] | +1.01 [-2.53,+4.55] | -2.00 [-6.33,+2.33] | -1.04 [-4.69,+2.76] | -0.70 [-1.90,+0.50] | +0.66 [-2.64,+3.96] | +0.54 [-0.96,+2.07] | – |
| *Pooled 7-suite equivalence:* | micro -0.03 [-0.64,+0.58] (TOST p <0.001), equal-suite macro -0.16 [-1.33,+0.98] (TOST p <0.001) | | | | | | | |
| **B. Qwen4-35B-A3B** (7,386 paired evaluations, 1×H200 SGLang 1.0.0, T=0.6 [0.0 on BFCL-v4], 0 B base writes) | | | | | | | | |
| Frozen Parent AR | 91.25 | 86.36^arch | 44.00 / 53.67^arch | 31.94 | 91.00 | 68.94^arch | 57.62^arch | – |
| + Overtone (96.0M, 0.27%, TV=0) | 90.42 | 85.86 | 45.33 / 52.67 | 31.94 | 90.20 | 68.28 | 62.00 | 4.52 |
| Paired ∆(95% CI, pp) | -0.83 [-3.75,+2.08] | -0.51 [-4.55,+3.54] | +1.33 [-3.33,+6.00] | +0.00 [-4.32,+4.27] | -0.80 [-3.20,+1.60] | -0.66 [-4.63,+3.30] | +4.38 [+2.57,+6.17] | – |
| *Pooled 7-suite equivalence:* | micro +4.20 [+3.23,+5.12] (TOST p 1.000), equal-suite macro +0.42 [-0.94,+1.73] (TOST p 0.001) | | | | | | | |

Scores are percentages (n=240 AIME26 avg@8, 198 GPQA-D, 300 IFBench strict/loose, 288 SciCode subproblems, 1,000 ZebraLogic, 454 LiveCodeBench-v6, 4,706 BFCL-v4). Paired differences use strict IFBench and the BFCL composite (raw BFCL for micro pooling).^arch marks archived zero-penalty AR. Full per-suite TOST p-values, truncation rates, official Clover-35B references, cross-host AR retests, and 100-prompt 1-ULP audits appear in Appendix Tables 9 and 10.

### 5.2 Intra-Block Coupling and Endogenous Renewal

**Four-rung coupling attribution (m_θ).** Table 3 separates capacity and Stage 2 loss recalibration from token conditioning on identical Qwen4 Stage 1 shards. Over the uncoupled adapter (5.189 kept/blk on open validation), an equal-capacity 12.59M *token-blind* MLP (d̂_{s−1} ≡ 0) adds +0.596 on open validation, +0.098 on reasoning, and −0.010 on dialogue. Restoring immediate predecessor d̂_{s−1} in the identical 12.59M MLP jumps +1.138 (z = +28.22) on open validation and +0.981 on reasoning, and full recurrence g_{s−1} in the 12.63M GRU adds +0.298 (7.220 kept/blk, z = +16.66). Token conditioning thus drives 70.7% of Stage 2 gain on open validation, 92.4% on reasoning, and 100% on dialogue. On Qwen3.6 (Appendix Table 13), coupling trades slight slot-1 greedy match (92.71% → 91.00%) to multiply slot-15 survival 7.01× (1.63% → 11.42%, 56.3% of its +2.21 gain in slots 8–15) and reverses draft-temperature warming (T_d: 0 → 0.6) across five folds from −0.055 ± 0.031 (uncoupled) to +0.097 ± 0.046 (interaction +0.152 ± 0.053, positive in 5/5 folds).

**Boundary occupancy and 0 GB co-evolution (κ̄_θ).** On Stage 1 Qwen4 (n = 320, Figure 4a), periodic stride-16 (5.168 kept/blk) and uniform off-lattice boundaries (5.170) match closely, whereas 156,477 live renewal rounds raise hard-round share (κ ≤ 2: 23.9% → 31.7%) and lower realized progress −18.6% to κ̄_θ = 4.209 kept/rd, confirming Proposition 3. Prompt-only RAM co-evolution (0 GB disk, Figure 4b) cold-starts Stage 1 in 3.12 GPU-h (Qwen3.6) and 5.06 GPU-h (4K Qwen4), reaching 7.138 ± 0.204 kept/blk at 1M context in 13.75 wall-hours versus 7.220 offline.

**Table 3: Four-rung causal decomposition of intra-block proposal coupling on Qwen4-35B-A3B.**

| Proposal Rung (Qwen4, *B*=16) | Added Params | Intra-Block Conditioning & Objective | Open Val (*n*=320) | Reasoning (*n*=64) | Dialogue (*n*=64) | Step ∆(Open / Reas.) |
|---|---|---|---|---|---|---|
| 0. Uncoupled Bidirectional Adapter | 0 | Parallel slot marginals (Stage 1) | 5.189 ± 0.126 | 4.718 ± 0.158 | 2.724 ± 0.055 | – |
| 1. Equal-Capacity Token-Blind MLP | 12.59M | d̂_{s−1} ≡ 0, prefix-survival opt. (capacity + obj.) | 5.784 ± 0.160 | 4.816 ± 0.167 | 2.715 ± 0.057 | +0.596 (*z*= +15.42) / +0.098 (*z*= +3.47) |
| 2. First-Order Token-Conditioned MLP | 12.59M | d̂_{s−1} conditioned, prefix-survival opt. | 6.922 ± 0.198 | 5.797 ± 0.220 | 3.032 ± 0.078 | +1.138 (*z*= +28.22) / +0.981 (*z*= +13.40) |
| 3. Full-Prefix Recurrent Sampler | 12.63M | Recurrent g_{s−1} prefix, prefix-survival opt. | 7.220 ± 0.210 | 5.996 ± 0.240 | 3.032 ± 0.077 | +0.298 (*z*= +16.66) / +0.199 (*z*= +4.31) |

All four rungs share the frozen Qwen4-35B-A3B backbone and identical Stage-1 adapter features (2,223,736 cached training blocks, 6 epochs, EMA 0.995). Entries report committed tokens per block (m_θ, kept/blk ± cluster SE). Clamping d̂_{s−1} ≡ 0 isolates pure capacity and Stage-2 objective recalibration; restoring intra-block token conditioning accounts for 70.7% of the +2.031 open-validation gain (92.4% on reasoning and 100% on dialogue). Five-fold draft-temperature cross-validation and Qwen3.6 package comparisons appear in Appendix Table 13.

**Figure 4: Renewal boundary shift and zero-disk prompt-only co-evolution. (a)** Paired 320-prompt Qwen4 evaluation across periodic stride-16 grids, uniform off-lattice starts, and live self-renewal (Proposition 3). **(b)** Stride-16 validation progress (kept/blk) for offline vs. 0 GB prompt-only training: Qwen3.6 cold-starts 1.03 → 4.23 in 3.121 GPU-h, and 1M Qwen4 reaches 5.51 (Stage 1) and 7.14 ± 0.20 (Stage 2), matching offline 7.22 kept/blk.

### 5.3 The Backbone Sets the Break-Even Price

**High break-even on Qwen3.6 vs. Stock Clover-35B.** On memory-light Qwen3.6 (221.3 → 2,245.8 tok/s Base AR, Table 4C), E2E break-even demands ρ_eff ≈ 6.51 tokens/rd on Overtone and 5.87 on Stock Clover-35B (Appendix E). Exact Overtone (κ̄_θ = 3.43) and exact Clover (κ̄_θ = 3.87) therefore both run at 0.48×–0.67× AR (and lossy Clover δ = 0.6, κ̄_θ = 5.21 stops at 0.76×–0.91×). Zero-retrain narrowing B(c) ∈ {16, 8, 4} plus 1.35 GiB FP8 shadows lift exact Overtone to 1,472.2 tok/s at c = 32, matching exact Clover-35B (1,438.4 tok/s; ratio 1.02, 95% CI [0.99, 1.06]): rewriting 360× more weights buys +0.44 exact tokens against a break-even bar near six.

**Crossover on sparse Qwen4 and structural controls.** Qwen4’s 38.15 GiB n-gram PLE, 4:1 QSA, and four-stream hyper-connections raise per-token AR memory traffic, cutting c = 1 break-even to ρ_eff ≈ 2.21–3.45. Exact Overtone (κ̄_θ = 4.27) reaches 1.93× AR at c = 1 and 912.3 tok/s at c = 8 (985.4 threshold) before 1L-MTP overtakes at c ≥ 16 (Table 4A, Figure 5a); 0 GB prompt-only training retains 95.5%–96.4% of offline throughput at c = 8, 16 (1.14× and 1.27× matched c = 1 AR, Table 4B). On continuous pure decode (Figure 5b), exact rank-64 Overtone hits 386.9 vs. 189.8 tok/s at 4K (2.04× AR; 424.4 tok/s, 2.24× threshold) and 2.36 × /2.28 × /2.37× AR at 128K/256K/512K while saving 209,408 draft KV slots at 1M. Exploiting the rank invariance of (6), doubling adapter capacity to r = 128 (178.6M total, 0.51%; 0 GB prompt-only wide-horizon Stage 1+2 reaching 7.50 kept/rd on B = 16 validation and 346.2 vs. 341.8 tok/s on 4K exact non-formatting decode, 58/60 tie) adds 0.00 GiB resident shadow HBM and 0.00 ms inline latency while lifting 256K/512K hybrid acceptance from 6.83/6.47 to 9.42/8.79 kept/rd and pure decode to 411.4/366.0 tok/s (2.95 × /2.80× AR; +40.6%/ + 24.7% over 1L-MTP), raising the 128K–950K mean from 275.0 to 317.9 tok/s (2.49× AR, 1.15× 1L-MTP, 12/12 recall; released default checkpoint). In Table 4D’s controlled fixed-B = 16 ablation (n = 120, short 512-token cap with adaptive B(c) narrowing disabled to hold block width constant across arms), skipping layers 0–35 via an in-backbone top-4L graft (21.0M, no external hidden injection) cuts ρ_dec (1.00 → 0.31) but collapses κ̄_θ (3.80 → 2.30, 0.88×–0.90× 40L, all 95% CIs < 1). Meanwhile, block-shared anchor Top-8 routing [18] confirms (2): on cost-bound Qwen3.6 it cuts ρ_dec 13%–21% to lift throughput +6.6%–7.7% to 1,569.0 tok/s (> 1,438.4 Clover-35B), whereas on sparse Qwen4 its κ̄_θ loss (3.80 → 3.56) outweighs dispatch savings (0.93×–0.98× Coreset).

**Figure 5: Single-H200 serving regimes on Qwen4-35B-A3B.** Filled: Exact (TV = 0); open: Threshold (δ = 0.6). **(a)** 60-prompt math/code E2E envelope: Threshold Overtone leads across c = 1 . . . 8 (381.8 → 985.4 tok/s) and Exact Overtone leads at c = 1, 8 (357.7, 912.3 tok/s; nearly tying 1L-MTP at c = 2, 4), while 4-token 1L-MTP overtakes once 16-slot MoE tiles saturate at c ≥ 16. **(b)** Pure-decode throughput across 4K–950K (n = 60 at 4K, n = 3 at ≥ 128K, 12/12 needle recall; hybrid curves route < 768K to Overtone and ≥ 768K to 1L-MTP, showing zero-HBM pre-merged rank scaling r: 64 → 128 up to 411.4 tok/s at 256K).

### 5.4 Zero-Retrain Transfer and Verification Cliff

Mounting the unchanged proposal stream onto Qwen4-VL (333 vision tensors frozen) with draft-only 3D M-RoPE lifts visual acceptance +15.2% (4.57 → 5.26 kept/rd) and reaches 189.1 tok/s (1.48× VLM AR); mounting onto group-128 W4A16 Qwen4 shrinks static backbone memory from 65.26 to 18.97 GiB while retaining 91.5%–94.2% of BF16 progress across 13,814 blocks. Sweeping threshold δ ∈ {0.0, 0.3, 0.6, 0.9} (n = 60, c = 16, T = 0) trades exactness for 719.8 → 1,168.4 tok/s (76.7%–83.3% accuracy), whereas bypassing verification at δ = 1.0 collapses accuracy to 3.3% (96.7% truncated; Appendix E). Finally, bitwise post-`</think>` gating (0.000 ULP pre-gate invariance, 4.29 → 4.40 kept/rd; Appendix F) lifts strict formatting by +1.25 pp vs. our +8.00 pp gate, confirming Overtone accelerates a fixed target law rather than reshaping it.

## 6 Related Work

**Speculative decoding, coupled heads, and online adaptation.** Speculative sampling preserves target laws for any normalized proposal [4, 10]; we extend this guarantee via transactional hybrid rollback across recurrent GDN and compressed sparse-attention states. External drafters and shallow heads—Medusa, Hydra, EAGLE-1/2/3, and DFlash [1, 3, 5, 11–13]—achieve low draft cost ρ_dec on pure-attention models by feeding multi-layer verifier hidden states into dedicated attention-KV draft networks, whereas stateful hybrid backbones impose three constraints: (i) 30/40 layers (75%) in Qwen3.6/Qwen4 hold fast-weight GDN matrices and conv windows with no token KV cache (and Qwen4’s 10 attention layers use 4:1 QSA plus 38.15 GiB PLE), preventing standard KV side networks from reading committed state across 75% of the model; (ii) even a single-layer native draft head (1L-MTP, Table 4) adds 845M parameters on Qwen3.6, caps its sparse window at W = 4, and consumes 209,408 gross KV slots at 1M context on Qwen4 (1,674,624 → 1,465,216 usable server slots), whereas Overtone allocates 0 extra draft KV slots; and (iii) skipping lower layers inside the hybrid backbone (Top-4L graft, Table 4D) collapses deep-slot survival below 40-layer Overtone. Unlike OSD [16], one O(C + M′B) interleaved hybrid scan [30, 31] recovers exact committed teacher targets without post-rejection draft contamination.

**Block, dual-stream, and self-speculative diffusion.** Discrete and block diffusion models (SEDD, MDLM, LLaDA, Dream, BD3-LMs [2, 17, 20, 25, 33]) and dual-stream backbones (TiDAR, NLD, Clover-35B [6, 7, 15]) couple parallel denoising with causal context, but full-weight post-training shifts target capabilities alongside proposals. Frozen-backbone self-speculators include Orthrus (16% weights on ≤ 8B dense) [19], Uno (349M LoRA over 14.7B tokens on 8B) [26], and concurrent SoloSpec [18] (offline rank-512 SVD-LoRA, block-shared Top-8 routing, and 2-gram tree verification on single-request GB300 workloads; 260M Qwen3.6 weights unreleased and Qwen4 PLE/QSA uncovered at submission). Testing block-shared Top-8 on our matched H200 verifier (§5.3) shows complementary regimes: Top-8 boosts cost-bound Qwen3.6 +6.6%–7.7%, while Overtone’s single chain, coreset pruning, and 0 GB renewal avoid tree masks, preserve Qwen4 progress, scale via B(c) to c = 32, and transfer zero-shot to VLM and W4A16 parents.

## 7 Scope, Research Agenda, and Conclusion

**Scope and boundaries.** Exact verification gives TV = 0 in exact arithmetic, while BF16 batch ties are audited empirically and δ > 0 offers no distributional bound (δ = 0.9 → 1.0 drops accuracy 83.3% → 3.3%, confirming Overtone is a verified proposer rather than a standalone generator). Qwen4’s four-rung control isolates token conditioning from equal-capacity recalibration, while Qwen3.6’s +2.21 reflects the full sampler; Clover-35B shifts target law alongside weights; matched Top-8 isolates SoloSpec’s routing rather than its unreleased 260M tree drafter; cross-generation contrasts remain observational; renewal uses stop-gradient boundaries; and c ≥ 2 agent serving plus live Qwen4 BFCL retests remain future work.

**Conclusion.** A block-diffusion stream need not rewrite a foundation model. Clamped to a frozen parent by exact verification, the target law stays fixed while mechanisms are priced in kept tokens versus AR steps: a 12.6M recurrent chain buys ∼2 tokens/block in 0.95 ms (vs. +0.35 for a second 40L pass; Appendix E), renewal reshapes supervision boundaries, and backbone cost governs speedup—letting block-diffusion co-evolve with each AR parent.

**Table 4: Matched-horizon serving throughput by client concurrency.**

| System / Serving Arm | Kept/rd | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 |
|---|---|---|---|---|---|---|---|
| **A. Archived Qwen4-35B-A3B concurrency envelope (Math+Code E2E tok/s [speedup vs. AR], T=0, 1×H200)** | | | | | | | |
| Base AR | – | 184.9 | 334.6 | 510.7 | 576.8 | 581.6 | 570.6 |
| Native MTP-3 | 2.47 | 342.7 [1.85×] | 536.1 [1.60×] | 761.9 [1.49×] | 859.8 [1.49×] | 918.7 [1.58×] | 919.6 [1.61×] |
| Overtone Exact | 4.27 | 357.7 [1.93×] | 519.8 [1.55×] | 747.4 [1.46×] | 912.3 [1.58×] | 800.2 [1.38×] | 789.9 [1.38×] |
| Overtone Threshold | 4.85 | 381.8 [2.06×] | 550.8 [1.65×] | 787.0 [1.54×] | 985.4 [1.71×] | 790.3 [1.36×] | 712.9 [1.25×] |
| **B. Upgraded Qwen4-35B-A3B paired two-stage paradigm A/B (n=64, 512-token cap, c ∈{1, 8, 16}, T=0.6, TV=0)** | | | | | | | |
| Offline 2-Stage | 4.20 | 218.3 | – | – | 726.6 | 979.0 | – |
| Prompt-Only 2-Stage (0 GB disk) | 3.85 | 177.5 | – | – | 693.7 | 943.3 | – |
| **C. Upgraded Qwen3.6 / Clover-35B matched-horizon speed benchmark (120 prompts, 2,048-token cap, 1×H200)** | | | | | | | |
| Qwen3.6 Base AR | – | 221.3 | 416.5 | 681.2 | 1042.4 | 1554.6 | 2245.8 |
| Qwen3.6 + Overtone (BF16, fixed B=16) | 3.43 | 116.6 [0.53×] [0.52,0.54] | 201.8 [0.48×] [0.47,0.50] | 336.8 [0.49×] [0.48,0.51] | 551.9 [0.53×] [0.52,0.54] | 784.8 [0.50×] [0.49,0.52] | 1098.5 [0.49×] [0.47,0.51] |
| + Adaptive B(c) ∈{16, 8, 4} | 3.43 | 116.6 [0.53×] [0.52,0.54] | 201.8 [0.48×] [0.47,0.50] | 336.8 [0.49×] [0.48,0.51] | 632.4 [0.61×] [0.59,0.62] | 966.3 [0.62×] [0.60,0.64] | 1412.2 [0.63×] [0.61,0.65] |
| + FP8 Dense-Shadow (1.35 GiB, BF16 verify) | 3.43 | 126.4 [0.57×] [0.56,0.58] | 214.6 [0.52×] [0.50,0.53] | 359.4 [0.53×] [0.51,0.54] | 673.4 [0.65×] [0.63,0.66] | 1017.4 [0.65×] [0.63,0.68] | 1472.2 [0.66×] [0.64,0.67] |
| Stock Clover-35B (100% backbone, fixed B=16, TVself=0) | 3.87 | 146.0 [0.66×] [0.64,0.68] | 250.9 [0.60×] [0.59,0.62] | 406.2 [0.60×] [0.58,0.62] | 641.4 [0.62×] [0.59,0.64] | 930.7 [0.60×] [0.58,0.62] | 1295.9 [0.58×] [0.56,0.60] |
| + Adaptive B(c) ∈{16, 8, 4} (TVself=0) | 3.87 | 146.0 [0.66×] [0.64,0.68] | 250.9 [0.60×] [0.59,0.62] | 406.2 [0.60×] [0.58,0.62] | 700.7 [0.67×] [0.65,0.69] | 1045.6 [0.67×] [0.64,0.71] | 1438.4 [0.64×] [0.61,0.67] |
| Stock Clover-35B (adaptive B(c), δ=0.6, T=0.6)‡ | 5.23 | 200.6 [0.91×] [0.88,0.93] | 334.4 [0.80×] [0.78,0.82] | 557.2 [0.82×] [0.80,0.84] | 908.3 [0.87×] [0.85,0.90] | 1349.1 [0.87×] [0.83,0.90] | 1699.9 [0.76×] [0.73,0.78] |
| Stock Clover-35B (adaptive B(c), δ=0.6, T=0 official)‡ | 5.21 | 201.8 [0.91×] [0.89,0.93] | 338.5 [0.81×] [0.79,0.83] | 559.0 [0.82×] [0.80,0.84] | 908.7 [0.87×] [0.85,0.90] | 1366.4 [0.88×] [0.84,0.92] | 1697.8 [0.76×] [0.73,0.78] |
| **D. In-backbone skipped-layer grafting and block-shared Top-8 routing controls (120 prompts, T=0.6, TV=0, 1×H200)** | | | | | | | |
| Qwen4 Base AR (512-token cap) | – | 171.2 | – | – | 869.7 | 1326.3 | – |
| Qwen4 + Overtone 40L (Coreset 0.92/12, 96.0M) | 3.80 (ρdec=1.00) | 198.9 [1.16×] [1.10,1.24] | – | – | 709.6 [0.82×] [0.79,0.85] | 926.7 [0.70×] [0.67,0.73] | – |
| Qwen4 + Overtone 40L (Block-Shared Top-8, 96.0M) | 3.56 (ρdec=1.03) | 185.1 [1.08×] [1.02,1.15] | – | – | 681.1 [0.78×] [0.76,0.81] | 906.8 [0.68×] [0.65,0.72] | – |
| Qwen4 + In-Backbone Top-4L Graft + GRU (21.0M, skip L0–35) | 2.30 (ρdec=0.31) | 179.6 [1.05×] [0.99,1.11] | – | – | 627.3 [0.72×] [0.70,0.74] | 835.5 [0.63×] [0.61,0.66] | – |
| Qwen3.6 + Overtone (Block-Shared Top-8, fixed B=16) | 3.27 (ρdec=1.59) | 123.8 [0.56×] [0.55,0.57] | – | – | 574.5 [0.55×] [0.54,0.56] | 821.9 [0.53×] [0.51,0.55] | 1113.2 [0.50×] [0.48,0.52] |
| + Adaptive B(c) + FP8 Shadow (Block-Shared Top-8) | 3.26 (ρdec=1.30) | 135.9 [0.61×] [0.60,0.63] | – | – | 725.5 [0.70×] [0.68,0.71] | 1089.6 [0.70×] [0.68,0.72] | 1569.0 [0.70×] [0.68,0.72] |

Panel A averages repeats on the archived stack (r = 2 at c=2, 4; r = 1 at c=1, 8, 16, 32) with CUDA Graphs through c=32 (c=1 E2E 1.93×–2.06× vs. 4K–512K pure decode 2.04×–2.64×). Kept/rd uses c = 1 online renewal across Panels A–D. Panel C reports tok/s (T =0.6, TV=0 unless noted); brackets show speedup ratios vs. Qwen3.6 Base AR and paired 95% bootstrap intervals. Adaptive B(c) uses B(1, 2, 4)=16, B(8, 16)=8, and B(32)=4 without retraining. FP8 dense draft shadows allocate 1.35 GiB (1.31 GiB FP8 projections, 40.2 MiB BF16 router gates, 2.5 MiB scales) with exact BF16 verification. Panel D trains an in-backbone top-4L LoRA graft (layers 36–39, 8.34M Stage-1 + 12.63M GRU, skipping lower backbone layers 0–35 without external verifier hidden injection; offline open-validation grid 2.69 Stage-1 → 3.96 Stage-2 kept/blk) and evaluates block-shared anchor Top-8 MoE draft routing [18] on the identical 120-prompt exact verifier. ‡ Heuristic Clover Eq. 17 entropy-threshold acceptance (p(d) ≥ 0.6 exp(−H), TVself > 0; fixed-B=16 reaches 200.6 → 1,677.1 tok/s at T =0.6 and 201.8 → 1,700.1 tok/s at T =0); Stock Clover-35B runs on the identical fused SGLang 1.0.0 stack and ships without MTP fallback weights.

## References

- [1] Zachary Ankner, Rishab Parthasarathy, Aniruddha Nrusimha, Christopher Rinard, Jonathan Ragan-Kelley, and William Brandon. Hydra: Sequentially-dependent draft heads for Medusa decoding. *arXiv preprint arXiv:2402.05109*, 2024.
- [2] Marianne Arriola, Aaron Gokaslan, Justin T. Chiu, Zhihan Yang, Zhixuan Qi, Jiaqi Han, Subham Sekhar Sahoo, and Volodymyr Kuleshov. Block diffusion: Interpolating between autoregressive and diffusion language models. In *International Conference on Learning Representations (ICLR)*, 2025.
- [3] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In *International Conference on Machine Learning (ICML)*, 2024.
- [4] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. *arXiv preprint arXiv:2302.01318*, 2023.
- [5] Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block diffusion for flash speculative decoding. *arXiv preprint arXiv:2602.06036*, 2026.
- [6] DiffuSpace Technical Team. Clover-35B-A3B-preview technical report. *arXiv preprint arXiv:2611.24636*, 2026.
- [7] Yonggan Fu, Lexington Whalen, Abhinav Garg, Chengyue Wu, Maksim Khadkevich, Nicolai Oswald, Enze Xie, Daniel Egert, Sharath Turuvekere Sreenivas, Shizhe Diao, et al. Nemotron-Labs-Diffusion: A tri-mode language model unifying autoregressive, diffusion, and self-speculation decoding. *arXiv preprint arXiv:2607.05722*, 2026.
- [8] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. LiveCodeBench: Holistic and contamination free evaluation of large language models for code. In *International Conference on Learning Representations (ICLR)*, 2025.
- [9] Carlos E. Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. SWE-bench: Can language models resolve real-world GitHub issues? In *International Conference on Learning Representations (ICLR)*, 2024.
- [10] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning (ICML)*, 2023.
- [11] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In *International Conference on Machine Learning (ICML)*, 2024.
- [12] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In *Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2024.
- [13] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. *arXiv preprint arXiv:2503.01840*, 2025.
- [14] Bill Yuchen Lin, Ronan Le Bras, Kyle Richardson, Ashish Sabharwal, Radha Poovendran, Peter Clark, and Yejin Choi. ZebraLogic: On the scaling limits of LLMs for logical reasoning. In *International Conference on Machine Learning (ICML)*, 2025.
- [15] Jingyu Liu, Xin Dong, Zhifan Ye, Rishabh Mehta, Yonggan Fu, Vartika Singh, Jan Kautz, Ce Zhang, and Pavlo Molchanov. TiDAR: Think in diffusion, talk in autoregression. *arXiv preprint arXiv:2511.08923*, 2025.
- [16] Xiaoxuan Liu, Lanxiang Hu, Peter Bailis, Alvin Cheung, Zhijie Deng, Ion Stoica, and Hao Zhang. Online speculative decoding. In *International Conference on Machine Learning (ICML)*, 2024.
- [17] Aaron Lou, Chenlin Meng, and Stefano Ermon. Discrete diffusion modeling by estimating the ratios of the data distribution. In *International Conference on Machine Learning (ICML)*, 2024.
- [18] Pavlo Molchanov, Ali Taghibakhshi, Gongfan Fang, Yonggan Fu, Shih-Yang Liu, Jindong Jiang, Lexington Whalen, Ruisi Cai, Marianne Arriola, Pin-Jui Ku, Hao Guo, Chenhan Yu, Nicolai Oswald, Andrii Skliar, and Jan Kautz. SoloSpec: Turning any LLM into its own diffusion drafter. NVIDIA Deep Learning and Efficiency Research, `https://nvlabs.github.io/SoloSpec/`, December 2026. Released December 6, 2026.
- [19] Chien Van Nguyen, Chaitra Hegde, Van Cuong Pham, Ryan A. Rossi, Franck Dernoncourt, and Thien Huu Nguyen. Orthrus: Memory-efficient parallel token generation via dual-view diffusion. *arXiv preprint arXiv:2605.12825*, 2026.
- [20] Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, and Chongxuan Li. Large language diffusion models. *arXiv preprint arXiv:2502.09992*, 2025.
- [21] Shishir G. Patil, Huanzhi Mao, Fanjia Yan, Charlie Cheng-Jie Ji, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez. The Berkeley function calling leaderboard (BFCL): From tool use to agentic evaluation of large language models. In *International Conference on Machine Learning (ICML)*, 2025.
- [22] Long Phan, Alice Gatti, Ziwen Han, Nathaniel Li, Josephina Hu, Hugh Zhang, Mantas Mazeika, Dan Hendrycks, et al. Humanity’s last exam. *arXiv preprint arXiv:2501.14249*, 2025.
- [23] Valentina Pyatkin, Saumya Malik, Victoria Graf, Hamish Ivison, Shengyi Huang, Pradeep Dasigi, Nathan Lambert, and Hannaneh Hajishirzi. Generalizing verifiable instruction following. *arXiv preprint arXiv:2507.02833*, 2025.
- [24] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A graduate-level google-proof Q&A benchmark. In *Conference on Language Modeling (COLM)*, 2024.
- [25] Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T. Chiu, Alexander Rush, and Volodymyr Kuleshov. Simple and effective masked diffusion language models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.
- [26] Subham Sekhar Sahoo, Lingjie Chen, Khiem Pham, Jonathan Geuter, Chaitanya Dwivedi, Varad Pimpalkhute, Yash Akhauri, Alexander Moreno, Mikhail Yurochkin, Zhenting Wang, et al. Unlocking lossless speedups in LLMs via discrete diffusion. *arXiv preprint arXiv:2609.04010*, 2026.
- [27] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. *arXiv preprint arXiv:2402.03300*, 2024.
- [28] Minyang Tian, Luyu Gao, Shizhuo Dylan Zhang, Xinan Chen, Cunwei Fan, Xuefei Guo, Roland Haas, Pan Ji, Kittithat Krongchon, Yao Li, et al. SciCode: A research coding benchmark curated by scientists. In *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*, 2024.
- [29] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. MMLU-Pro: A more robust and challenging multi-task language understanding benchmark. In *Advances in Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*, 2024.
- [30] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.
- [31] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated delta networks: Improving Mamba2 with delta rule. In *International Conference on Learning Representations (ICLR)*, 2025.
- [32] Shunyu Yao, Noah Shinn, Pedram Razavi, and Karthik Narasimhan. τ-bench: A benchmark for tool-agent-user interaction in real-world domains. *arXiv preprint arXiv:2406.12045*, 2024.
- [33] Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, and Lingpeng Kong. Dream 7B: Diffusion large language models. *arXiv preprint arXiv:2508.15487*, 2025.
- [34] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

## A Controlled Interventions Index and Module Identifier Map

To keep the main manuscript free of internal engineering tags while maintaining an unambiguous bridge to our released weights, verification harnesses, and archived evaluation tables, Table 5 maps the descriptive terminology used in §1–§7 to the module and experiment identifiers appearing in our codebase and appendix ledgers. Table 6 indexes the seven controlled experimental interventions across fixed-target preservation, intra-block coupling, endogenous renewal, backbone cost pricing, and zero-retrain transfer.

**Table 5: Terminology and artifact identifier map.** Main-body sections refer to each mechanism by its functional role; released weight shards and archived appendix tables retain the corresponding module identifiers.

| Main-Body Scientific Term | Artifact / Appendix Tag | Role and Parameter Footprint (35B MoE) |
|---|---|---|
| 40L bidirectional adapter | `OVERTONE-M1` (`M1`) | Read-only rank-64 dual-stream graft (83.40M; 1.35 GiB FP8 shadow) |
| Recurrent block sampler | `OVERTONE-M2` (`M2`) | Single-chain d=1024 GRU over top-K candidates (12.63M; 0.95 ms) |
| Post-reasoning target gate | `OVERTONE-M3` (`M3`) | Exploratory rank-16 post-`</think>` target adapter (0.000 ULP pre-gate) |
| Survival-weighted distribution matching | `LoopD-TVD` | Stage 1 prefix-survival-weighted L1 + KL + CE adapter objective |
| Prefix-survival optimization | `cd1-ELPO` | Stage 2 division-free cumulative log-survival sampler objective |
| Local evaluation arms | `Local Arm 1 / Arm 3` | Native frozen parent AR (*W*₀) vs. exact verified Overtone (TV = 0) |

**Table 6: Index of the seven controlled interventions across consecutive 35B hybrid backbones.**

| Controlled Intervention | Clamped Variable(s) | Varied Mechanism | Primary Section & Headline Outcome |
|---|---|---|---|
| 1. Cross-generation target preservation | Frozen *W*₀, exact verifier | Qwen3.6 & Qwen4 + Overtone vs. AR | §5.1, Table 2: ±2.5 pp macro TOST (*p* ≤ 0.001) |
| 2. Four-rung coupling attribution | Frozen Qwen4 Stage 1 shards | 0 → token-blind → 1st-order → GRU | §5.2, Table 3: 70.7%–100% from token conditioning |
| 3. Endogenous renewal vs. stride grid | Identical proposal checkpoint | Stride-16 grid vs. live rejection renewal | §4.2, §5.2, Fig. 4a: −18.6% live progress shift |
| 4. Zero-disk prompt-only co-evolution | Frozen parent, 0 GB rollouts | Online RAM renewal vs. offline corpus | §4.3, §5.2, Fig. 4b: 7.14 vs. 7.22 kept/blk |
| 5. Backbone cost & routing pricing | Identical 1×H200 SGLang 1.0 | Qwen3.6/Clover vs. Qwen4; Top-4L; Top-8 | §5.3, Table 4: 2.04× Qwen4 decode; Top-8 crossover |
| 6. Multimodal & 4-bit parent transfer | Zero proposal retraining | Qwen4-VL 3D M-RoPE; W4A16 parent | §5.4: 1.48× VLM AR; 91.5%–94.2% W4A16 retention |
| 7. Verification cliff & target gating | Same 96M proposal weights | δ ∈[0, 1] tolerance; post-`</think>` gate | §5.4, App. F: δ=1 3.3% cliff; +1.25 pp gate |

## B Mathematical Proofs and Precision-Asymmetric Exactness

### B.1 Proof of Proposition 1 and Precision-Asymmetric Exactness

*Proof of Proposition 1.* Fix prompt *q* = *x*_{0:P−1} (*P* ≥ 1) and effective frozen backbone parameters *W*ₛ. For each layer ℓ ∈ {0, . . . , *L*_layers − 1}, let the causal Clean-Stream prefix state after processing committed tokens *x*_{0:t} be the deterministic tuple

$$
S(x_{0:t}) = \left(\{S^{(\ell)}_t, C^{(\ell)}_t\}_{\ell\in\mathcal{L}_{\mathrm{GDN}}}, \{KV^{(\ell)}_t, \mathrm{Comp}^{(\ell)}_t, \mathrm{Ring}^{(\ell)}_t\}_{\ell\in\mathcal{L}_{\mathrm{Attn}}}, \Pi_t, s_t\right), \tag{12}
$$

where $S_{t}^{(\ell)}\in\mathbb{R}^{H\times d_{v}\times d_{k}}$ obeys the Gated-DeltaNet recurrence (3), $C_{t}^{(\ell)}=(u_{t-w+1}^{(\ell)},\dots,u_{t}^{(\ell)})$ stores the exact last $w=4$ causal pre-convolution inputs (zero-padded for indices $<0$), KV<sub>t</sub><sup>(ℓ)</sup> stores uncompressed KV entries $0\dots t$ (covering full-attention layers on Qwen3.6 and QSA layers on Qwen4), $\mathrm{Comp}_{t}^{(\ell)}$ and $\mathrm{Ring}_{t}^{(\ell)}$ (empty on full-attention Qwen3.6) store $\lfloor(t+1)/r_{c}\rfloor$ finalized $r_{c}{:}1$ ($r_{c}=4$) QSA compressed keys covering tokens $0\dots r_{c}\lfloor(t+1)/r_{c}\rfloor-1$ and the $(t+1)\bmod r_{c}$ uncompressed sub-page tail layer inputs $x^{(\ell)}_{r_{c}\lfloor(t+1)/r_{c}\rfloor:t}$ with their rotary coordinates, $\Pi_{t}$ records token-frequency counts for presence/repetition penalties, and $s_{t}\in\{0,1\}$ is the committed M3 post-`</think>` latch.

We proceed by induction on verification round *m* ≥ 0 anchored at renewal boundary *b*ₘ ≥ *P* (with *x*_{0:b_m} committed and resident pre-anchor state equal to *S*(*x*_{0:b_m−1})). *Base case (m = 0):* Prefilling *x*_{0:P−1} executes the pure Clean Stream with zero noisy tokens, producing *S*(*x*_{0:P−1}) and emitting first response anchor *x*_P from *P*(· | *x*_{0:P−1}; *W*ₛ), establishing the invariant at *b*₀ = *P*.

*Inductive step (m → m + 1):* Assume at the start of round *m* that committed tokens *x*_{0:b_m} follow the Clean-AR law and resident pre-anchor state equals *S*(*x*_{0:b_m−1}).

1. *Zero-Writeback Draft Phase & Packed vs. Live Reconciliation:* In both standalone live drafting and interleaved renewal packing under the interleaved schedule, Clean history up to *b*ₘ − 1 provides state *S*(*x*_{0:b_m−1}), while noisy slot 0 carries the committed anchor token *x*_{b_m} and noisy slots 1 . . . *B* − 1 carry mask/self-draft tokens. Because all *B* slots of the noisy block carry GDN write gates (*k*^noisy_j, *v*^noisy_j, γ^noisy_j, β^noisy_j) = (0, 0, 0, 0) (while intra-block attention and the right-looking convolution propagate anchor *x*_{b_m} across slots 1 . . . *B* − 1), substituting (*k*, *v*, γ, β) = (0, 0, 0, 0) into (3) yields

$$
S^{(\ell)}_{\mathrm{post\text{-}noisy}} = e_0 S^{(\ell)}_{b_m-1}\left(I - 0\cdot 0\cdot 0^\top\right) + 0\cdot 0\cdot 0^\top = S^{(\ell)}_{b_m-1}, \tag{13}
$$

noisy convolutions read $C_{b_m-1}$<sup>(ℓ)</sup> into private transient buffers without writing back, and noisy keys are never written into KV<sup>(ℓ)</sup>, Comp<sup>(ℓ)</sup>, or Ring<sup>(ℓ)</sup>. Moreover, the pre-merged shadows occupy disjoint HBM storage with no runtime hooks, leaving $W_{s}$ and $\mathcal{S}(x_{0:b_{m}-1})$ untouched.

2. *Causal Clean Verification Phase:* Given draft proposal ŷ_{1:B−1}, the Clean Stream evaluates the *B*-token sequence (*x*_{b_m}, ŷ₁, . . . , ŷ_{B−1}) from *S*(*x*_{0:b_m−1}) under strict causal masking, staging intermediate GDN matrices S̃^{(\ell)}_{b_m+j}, conv windows C̃^{(\ell)}_{b_m+j}, and QSA entries for *j* ∈ {0, . . . , *B* − 1}. By causality, at every offset *j*, S̃_{b_m+j} = *S*(*x*_{0:b_m}, ŷ_{1:j}) and *p*_clean,j+1 = *P*(· | *x*_{0:b_m}, ŷ_{1:j}; *W*ₛ).

3. *Greedy Parity (δ = 0):* Let *K*_m ∈ {0, . . . , *B* − 1} be the longest prefix where ŷ_i = arg max_v *P*(*v* | *x*_{0:b_m}, ŷ_{1:i−1}; *W*ₛ) under deterministic tie-breaking (smallest token ID). Inductively, ŷ_i = *x*^AR_{b_m+i} for 1 ≤ *i* ≤ *K*_m, and the Clean-AR selection *x*_{b_m+K_m+1} at offset *K*_m equals *x*^AR_{b_m+K_m+1}.

4. *Top-K_d sparse-proposal Leviathan–Chen maximal coupling.* Conditional on reaching slot *j* with committed prefix *x*_{0:b_m+j−1}, let *p*_j be the full target conditional with the current penalty history and *r*_j the actual normalized top-*K*_d draft conditional on that prefix. Write *Z*_j = 1 − ∑_u min(*p*_j(*u*), *r*_j(*u*)) = ∑_u [*p*_j(*u*) − *r*_j(*u*)]₊. The accepted contribution is zero wherever *r*_j(*v*) = 0, so no division by zero is needed. For *Z*_j > 0 the output satisfies

$$
\Pr(X_{b_m+j} = v \mid x_{0:b_m+j-1}, \text{slot reached}) = r_j(v)\min\left(1, \frac{p_j(v)}{r_j(v)}\right) + Z_j\frac{[p_j(v) - r_j(v)]_+}{\sum_u [p_j(u) - r_j(u)]_+}
$$
$$
= \min(p_j(v), r_j(v)) + [p_j(v) - r_j(v)]_+ = p_j(v).
$$

If *Z*_j = 0, the two conditionals coincide and every proposal passes. For *r*_j(*v*) = I[*v* = *d*_j] (obtained in the *T*_d → 0 limit whenever the draft mode is unique or broken by a fixed tie-order), acceptance has probability *p*_j(*d*_j) and any rejection draws from *p*_j conditioned on *v* ≠ *d*_j. After *B* − 1 acceptances the bonus is drawn from *p*_B. If an EOS token or horizon cap *L*_max occurs within the committed step, decoding halts immediately at that first terminal position, matching sequential Clean-AR stopping. Each possible round history therefore gives the same next-token law at a given committed prefix. Marginalizing over histories and applying the chain rule proves equality of sequence laws.

5. *Transactional Hybrid State Commit (Including QSA Page-Boundary Crossings):* Let $t^{\prime}=b_{m}+K_{m}$. Because all accepted tokens satisfy $\hat{y}_{1:K_{m}}=x_{b_{m}+1:t^{\prime}}$, committing staged GDN state $\tilde{S}_{t^{\prime}}^{(\ell)}$, width-$4$ conv window $\tilde{C}_{t^{\prime}}^{(\ell)}=(u_{t^{\prime}-3}^{(\ell)},\dots,u_{t^{\prime}}^{(\ell)})$, penalty counts $\tilde{\Pi}_{t^{\prime}}$, and post-`</think>` latch $\tilde{s}_{t^{\prime}}$ recovers $(S_{t^{\prime}}^{(\ell)},C_{t^{\prime}}^{(\ell)},\Pi_{t^{\prime}},s_{t^{\prime}})$ exactly. For QSA ($r_{c}=4$), even if the $B$-token speculative verify pass crossed one or more $4$-token page boundaries beyond t<sup>′</sup>, rolling back the finalized compressed page counter to $N_{\text{pages}}^{\prime}=\lfloor(t′+1)/4\rfloor$ retains strictly fully committed pages 0… $N_{\mathrm{pages}}$<sup>′</sup>-1, while restoring the sub-page ring buffer Ring<sub>t′</sub><sup>(ℓ)</sup> of length (t<sup>′</sup> + 1) mod 4 from staged causal layer inputs at committed indices $4N_{\mathrm{pages}}$<sup>′</sup>… t<sup>′</sup> and truncating KV<sup>(ℓ)</sup> to 0… t<sup>′</sup> recovers ($\mathrm{KV}_{t′}$<sup>(ℓ)</sup>,$\mathrm{Comp}_{t′}$<sup>(ℓ)</sup>,Ring<sub>t′</sub><sup>(ℓ)</sup>) identically. Thus the committed state equals $\mathcal{S}(x_{0:b_{m+1}-1})$ for $b_{m+1}=t^{\prime}+1=b_{m}+K_{m}+1$. ∎

**Corollary 1** (Precision-asymmetric proposal exactness). *Suppose the proposal stream executes pre-merged per-channel FP8 (E4M3) dense shadows (6) and cumulative-probability MoE coreset pruning while the causal verification stream evaluates $p_j$ in native BF16 over $W_s$ under the zero-writeback and transactional rollback invariants of Proposition 1. So long as each slot proposal conditional $r_j(\cdot \mid x_{0:b_m+j-1})$ used in the acceptance ratio $\min\{1, p_j(v)/r_j(v)\}$ and residual draw $[p_j - r_j]_+$ is the normalized distribution from which $\hat{y}_j$ was drawn, reduced proposal precision and draft expert pruning alter $\bar{\kappa}_\theta$ and $\rho_{\mathrm{dec}}$ without altering the emitted sequence law in exact arithmetic ($\mathrm{TV}(P_{\mathrm{emit}}, P_{W_s}) = 0$).*

*Proof.* Step (4) of the proof of Proposition 1 holds for any normalized conditional probability vector *r*_j measurable with respect to committed prefix *x*_{0:b_m} and accepted intra-block tokens ŷ_{1:j−1}. Quantizing the disjoint draft shadow matrices *W*^fp8_draft or pruning draft-slot expert dispatches modifies only the mapping (*x*_{0:b_m}, ŷ_{1:j−1}) ↦ *r*_j while leaving *W*ₛ, *S*(*x*_{0:b_m−1}), and *p*_j untouched.

**Finite-state Markov enumeration and isolated sampler numerical audit.** We verified the sparse top-*K*_d maximal-coupling kernel by exhaustive trajectory enumeration on a synthetic seven-symbol context-dependent Markov target (*B* = 4, *K*_d = 3, multi-round horizon): the deployed acceptance-and-residual kernel achieved peak sequence total variation 8.67 × 10⁻¹⁹ (IEEE-754 FP64 machine precision) while catching 4/4 planted acceptance, penalty-advance, and residual-normalization faults (TV ≥ 1.4 × 10⁻²). Independently, auditing the CUDA-Graph-captured recurrent block sampler (5) against a reference FP64 PyTorch unroll confirmed worst-case pre-softmax logit deviation ≤ 0.7293 ULP across all 15 coupled slots.

### B.2 Proof of Proposition 2 and Logged Teacher-Path Identity

On logged teacher trajectories *y*_{1:B−1} ∼ *p*_T(· | *x*_{≤b_m}), expected single-round verifier progress satisfies the variance-free importance identity

$$
\mathbb{E}[\kappa \mid x_{\le b_m}] = 1 + \mathbb{E}_{y\sim p_T}\left[\sum_{k=1}^{B-1}\prod_{j=1}^{k}\min\left(1, \frac{r_j(y_j \mid y_{<j})}{p_T(y_j \mid y_{<j})}\right)\right]. \tag{14}
$$

*Proof of Proposition 2 and Identity (14).* Fix committed prefix *x*_{≤b_m}. Consider sequential speculative verification over slots *j* ∈ {1, . . . , *B* − 1} where at slot *j*, conditioned on accepted prefix *y*_{1:j−1} (which determines target conditional *p*_j(·) = *P*(· | *x*_{≤b_m}, *y*_{1:j−1}; *W*ₛ) and draft proposal *q*_j(·) = *Q*_θ(· | *x*_{≤b_m}, *y*_{1:j−1}; *W*ₛ)), a candidate Ŷ_j ∼ *q*_j is accepted (event *A*_j = 1) with probability min(1, *p*_j(Ŷ_j)/*q*_j(Ŷ_j)). Summing over Ŷ_j = *v* ∈ *V* gives the joint probability of survival and emitting *v* at slot *j*:

$$
\Pr(A_j = 1, Y_j = v \mid x_{\le b_m}, y_{1:j-1}, A_{1:j-1} = 1) = q_j(v)\min\left(1, \frac{p_j(v)}{q_j(v)}\right) = \min(p_j(v), q_j(v)), \tag{15}
$$

with the convention *q*_j(*v*) min(1, *p*_j(*v*)/*q*_j(*v*)) := 0 = min(*p*_j(*v*), *q*_j(*v*)) whenever *q*_j(*v*) = 0. Summing over *v* ∈ *V* yields the conditional slot acceptance probability α_j(y_{1:j−1}) = ∑_v min(p_j(v), q_j(v)) = 1 − ½‖p_j − q_j‖₁ = 1 − TV_j ∈ [0, 1]. Define the normalized overlap transition kernel p̄_i(v | y_{1:i−1}) = min(p_i(v), q_i(v))/α_i(y_{1:i−1}) whenever α_i(y_{1:i−1}) > 0, and an arbitrary probability vector (e.g., uniform over V) whenever α_i(y_{1:i−1}) = 0. Note that in both cases (α_i > 0 and α_i = 0), min(p_i(v), q_i(v)) = α_i(y_{1:i−1}) p̄_i(v | y_{1:i−1}) holds identically for every v ∈ V (since α_i = 0 ⇒ min(p_i(v), q_i(v)) = 0 for all v). Therefore, for every j ∈ {1, . . . , B − 1}:

$$
\Pr(K \ge j \mid x_{\le b_m}) = \sum_{y_1\in V}\cdots\sum_{y_j\in V}\prod_{i=1}^{j}\min(p_i(y_i), q_i(y_i))
$$
$$
= \sum_{y_1\in V}\cdots\sum_{y_j\in V}\left(\prod_{i=1}^{j}\alpha_i(y_{1:i-1})\right)\prod_{i=1}^{j}\bar{p}_i(y_i \mid y_{1:i-1}) = \mathbb{E}_{\bar{p}}\left[\prod_{i=1}^{j}(1 - \mathrm{TV}_i)\right]. \tag{16}
$$

For the deployed sparse proposal set *q*_j = *r*_j and write *p*_j = *p*_T(· | *y*_{<j}), suppressing the fixed boundary. For each *k*,

$$
\Pr(K \ge k) = \sum_{y_{1:k}}\prod_{j=1}^{k}\min\{p_j(y_j), r_j(y_j)\} = \sum_{y_{1:k}:p_T(y_{1:k})>0} p_T(y_{1:k})\prod_{j=1}^{k}\min\left(1, \frac{r_j(y_j)}{p_j(y_j)}\right)
$$
$$
= \mathbb{E}_{y\sim p_T}\left[\prod_{j=1}^{k}\min\left(1, \frac{r_j(y_j \mid y_{<j})}{p_T(y_j \mid y_{<j})}\right)\right].
$$

Paths of zero target probability contribute zero overlap. Summing over *k* and adding one proves (14). Summing over *j* = 1, . . . , *B* − 1 via E[K] = ∑_{j=1}^{B−1} P(K ≥ j) proves the exact identity in (7). By induction on *j*, ∏_{i=1}^{j}(1 − u_i) ≥ max(0, 1 − ∑_{i=1}^{j} u_i) for all u_i ∈ [0, 1]; taking E_p̄ and applying convexity of z ↦ max(0, z) yields the lower bound in (7).

For the survival sensitivity (8), differentiating g(α_{1:B−1}) = ∑_{k=1}^{B−1} ∏_{i=1}^{k} α_i with respect to α_j annihilates terms k < j and factors S_{j−1} = ∏_{i=1}^{j−1} α_i from terms k ≥ j:

$$
\frac{\partial g(\alpha_{1:B-1})}{\partial\alpha_j} = \left(\prod_{i=1}^{j-1}\alpha_i\right)\left(1 + \sum_{k=j+1}^{B-1}\prod_{i=j+1}^{k}\alpha_i\right) = S_{j-1}(1 + R_{j+1}), \tag{17}
$$

with O(B) backward recurrence R_j = α_j(1 + R_{j+1}).

*Bridge to Deterministic Point Proposals:* When the deployed runtime emits deterministic point proposal d_j = arg max_v q_j(v) instead of sampling from q_j, let y⋆_j = arg max_v p_j(v) and let y^{(2)}_j denote a second-largest probability token under p_j. Because q_j(d_j) ≥ q_j(y⋆_j), we have

$$
p_j(y^\star_j) - p_j(d_j) = (p_j(y^\star_j) - q_j(y^\star_j)) + (q_j(y^\star_j) - q_j(d_j)) + (q_j(d_j) - p_j(d_j))
$$
$$
\le |p_j(y^\star_j) - q_j(y^\star_j)| + |q_j(d_j) - p_j(d_j)| \le \|p_j - q_j\|_1 = 2\,\mathrm{TV}_j, \tag{18}
$$

where the inequality |a − b| + |c − d| ≤ ‖p_j − q_j‖₁ holds whenever d_j ≠ y⋆_j (and p_j(y⋆_j) − p_j(d_j) = 0 ≤ 2 TV_j trivially when d_j = y⋆_j). Hence positive-temperature point-proposal acceptance satisfies p_j(d_j) ≥ p_j(y⋆_j) − 2 TV_j, and whenever 2 TV_j < p_j(y⋆_j) − p_j(y^{(2)}_j), we must have p_j(d_j) > p_j(y^{(2)}_j) and therefore d_j = y⋆_j (exact T=0 greedy match).

### B.3 Cohort Law Invariance, Proof of Proposition 3, and Online Stability Controls

**Lemma 1** (Cohort-order law invariance under online adaptive drafting). *Suppose prompts $q_{u,a} \stackrel{\mathrm{i.i.d.}}{\sim} \mathcal{D}_{\mathrm{prompt}}$ enter cohorts $u \ge 0$ of size $C_{\mathrm{coh}}$ without informative cancellation or truncation, each trajectory is generated via exact verification against frozen $W_s$ while proposal weights $\Theta_{u,a,\le m}$ update predictably from prior rounds and completed cohorts, and completed cohorts commit strictly in cohort order $C_0, C_1, \ldots$ into a FIFO ring buffer of capacity $N_{\mathrm{ring}} = K_{\mathrm{coh}} C_{\mathrm{coh}}$. Then at every cohort-commit barrier $r \ge 0$, the buffered prompt–trajectory pairs are mutually i.i.d. with exact marginal law $\mathcal{D}_{\mathrm{prompt}} \otimes P_{\mathrm{Clean\text{-}AR}}(\cdot; W_s)$, eliminating length-biased straggler selection and drift in the teacher target distribution.*

*Proof of Lemma 1.* Order incoming requests (*u*, *a*) lexicographically by cohort *u* ≥ 0 and slot 0 ≤ *a* < *C*_coh (with no informative cancellation or eviction), and let the pre-request σ-field *F*_{u,a} = σ({(*q*_{u′,a′}, *X*_{u′,a′}, *H*_{u′,a′})}_{(u′,a′)<(u,a)}, Ξ_{u,a}) be generated strictly by completed earlier items and exogenous pre-request optimizer state Ξ_{u,a}, excluding all randomness of item (*u*, *a*) and any draft updates occurring after item (*u*, *a*) begins. Draw prompt *q*_{u,a} ∼ D_prompt independently of *F*_{u,a}, and prefill *q*_{u,a} on the Clean Stream to emit initial response anchor *X*_{u,a,P} ∼ P_Clean-AR(· | *q*_{u,a}; *W*ₛ) at *b*₀ = *P*. Within item (*u*, *a*), let *G*_{u,a,m} = σ(*F*_{u,a}, *q*_{u,a}, *X*_{u,a,P}, *R*_{u,a,<m}, Θ_{u,a,≤m}) denote the round-level filtration at the start of verification round *m* ≥ 0, generated by *F*_{u,a}, *q*_{u,a}, *X*_{u,a,P}, round outcomes *R*_{u,a,<m} prior to round *m* (determining the stopped/active boundary *b*ₘ and committed prefix *X*_{u,a,0:b_m}), and predictable adaptive draft parameter updates Θ_{u,a,≤m} up to the start of round *m* (with Θ_{u,a,≤0} ⊂ *F*_{u,a} and Θ_{u,a,m+1} measurable w.r.t. *G*_{u,a,m}, round-*m* outcomes, and exogenous background events independent of future uniforms of item (*u*, *a*)). Round *m* executes proposal, acceptance, and residual/bonus draws using fresh uniforms *U*_{u,a,m} independent of *G*_{u,a,m}.

Fix any bounded test function *h* on terminated response trajectories, and for every prefix *x*_{0:b} (*P* ≤ *b* ≤ *P* + *L*_max − 1) define the Clean-AR continuation value *V*(*x*_{0:b}) := E_{Z∼P_Clean-AR(·|x_{0:b};W_s)}[*h*(*x*_{0:b}, *Z*)] (with *V*(*x*_{0:b}) = *h*(*x*_{0:b}) if *x*_{0:b} already contains EOS or *b* = *P* + *L*_max − 1). We prove by backward induction on remaining token budget *R* = *P* + *L*_max − 1 − *b* ∈ {0, . . . , *L*_max − 1} that for every *m* ≥ 0, E[*h*(*X*_{u,a}) | *G*_{u,a,m}] = *V*(*X*_{u,a,0:b_m}) a.s. on {*b*ₘ = *b*}. The base case *R* = 0 (or EOS already present in *X*_{u,a,0:b}) holds trivially since no further tokens are emitted and *X*_{u,a} = *X*_{u,a,0:b}. For *R* ≥ 1 on {*b*ₘ = *b*, unterminated}, let *J* = min(*B*, *R*) ≥ 1 be the maximum tokens round *m* can commit before hitting *P* + *L*_max − 1, and define *G*^{(j)}_{u,a,m} (1 ≤ *j* ≤ *J*) as *G*_{u,a,m} augmented by slots 1, . . . , *j* − 1 of round *m*. On the event that round *m* reaches slot *j* with prefix *x*_{0:b+j−1}, let (*A*_j, *Y*_j) denote the slot-*j* indicator of continuing inside round *m* (*A*_j = 1 only if *j* < *J*, slot-*j* proposal passes, and *Y*_j ≠ EOS; otherwise *A*_j = 0, ending round *m* at *b*_{m+1} = *b* + *j* > *b*) and the committed slot-*j* token *Y*_j. By backward induction over *j* = *J*, . . . , 1:

1. On {*A*_j = 0, *Y*_j = *v*}, round *m* terminates at *b*_{m+1} = *b* + *j* > *b* (strictly smaller remaining budget *R*′ = *R* − *j* < *R*), and exogenous updates forming Θ_{u,a,≤m+1} are independent of future round uniforms *U*_{u,a,≥m+1}, so conditioning through *G*_{u,a,m+1} and applying the outer induction hypothesis yields conditional expectation *V*(*x*_{0:b+j−1}, *v*).
2. On {*A*_j = 1, *Y*_j = *v*} (possible only when *j* < *J* and *v* ≠ EOS), round *m* proceeds to slot *j* + 1 with prefix (*x*_{0:b+j−1}, *v*), so the inner induction hypothesis at slot *j* + 1 likewise gives conditional expectation *V*(*x*_{0:b+j−1}, *v*).

Because both {*A*_j = 0, *Y*_j = *v*} and {*A*_j = 1, *Y*_j = *v*} share the identical continuation value *V*(*x*_{0:b+j−1}, *v*) independent of *A*_j, summing over *A*_j ∈ {0, 1} and applying Proposition 1(4) conditionally on *G*^{(j)}_{u,a,m} (P(*A*_j = 1, *Y*_j = *v* | *G*^{(j)}_{u,a,m}) + P(*A*_j = 0, *Y*_j = *v* | *G*^{(j)}_{u,a,m}) = *p*_j(*v*) = P_Clean-AR(*v* | *x*_{0:b+j−1}; *W*ₛ), including *p*_B(*v*) at bonus slot *j* = *B*) yields

$$
\mathbb{E}\left[h(X_{u,a}) \mid G^{(j)}_{u,a,m}\right] = \sum_{v\in V} P_{\mathrm{Clean\text{-}AR}}(v \mid x_{0:b+j-1}; W_s)\, V(x_{0:b+j-1}, v) = V(x_{0:b+j-1}), \tag{19}
$$

completing the inner step to *j* = 1 (*G*^{(1)}_{u,a,m} = *G*_{u,a,m}) and the outer induction on *R*. Taking *m* = 0 gives E[*h*(*X*_{u,a}) | *G*_{u,a,0}] = *V*(*q*_{u,a}, *X*_{u,a,P}); integrating over *X*_{u,a,P} ∼ P_Clean-AR(· | *q*_{u,a}; *W*ₛ) and *q*_{u,a} ∼ D_prompt (with Θ_{u,a,≤0} ⊂ *F*_{u,a} and (*q*_{u,a}, *X*_{u,a,P}) ⊥ *F*_{u,a}) yields E[*h*(*q*_{u,a}, *X*_{u,a}) | *F*_{u,a}] = ∫ D_prompt(dq) ∫ P_Clean-AR(dx | q; *W*ₛ) *h*(*q*, *x*). By induction over lexicographic order (*u*, *a*), {(*q*_{u,a}, *X*_{u,a})}_{(u,a)} are mutually i.i.d. with law D_prompt ⊗ P_Clean-AR(·; *W*ₛ). At cohort-commit barrier *r* ≥ 0, where cohorts *C*₀, . . . , *C*_r have finished and entered the capacity-*N*_ring (*N*_ring = *K*_coh *C*_coh) FIFO ring without eviction, the retained index set *I*_r = {(*u*, *a*) : max(0, *r* − *K*_coh + 1) ≤ *u* ≤ *r*, 0 ≤ *a* < *C*_coh} is deterministic, so every buffered entry at epoch *r* has marginal (and joint i.i.d.) law D_prompt ⊗ P_Clean-AR(·; *W*ₛ).

*Proof of Proposition 3.* Given a response of *L* ≥ 2 tokens (*x*_P emitted at prefill, leaving *L* − 1 post-prefill transitions from *P* to *P* + *L* − 1), the verification chain visits *P* = *b*₀ < *b*₁ < · · · < *b*_{M(θ)−1} < *P* + *L* − 1 with increments Δ_m(θ) = min(*K*_{b_m}(θ) + 1, *P* + *L* − 1 − *b*ₘ) ∈ {1, . . . , *B*}. Telescoping gives ∑_{m=0}^{M(θ)−1} Δ_m(θ) = *L* − 1, so (*L* − 1)/*M*(θ) = (1/*M*(θ))∑_{m=0}^{M(θ)−1} Δ_m(θ) exactly, with at most one truncated terminal increment bounded by *B*/*M*(θ) → 0. Assuming the embedded finite prefix-regime chain *z*ₘ = *Z*_{b_m} = ψ(*x*_{≤b_m}) ∈ *Z* is finite-state aperiodic irreducible (ergodic) with unique stationary distribution µ_θ and conditional expected step *m*_θ(*z*ₘ) = E[*K*_{b_m}(θ) + 1 | *z*ₘ], the Ergodic Theorem yields (*L* − 1)/*M*(θ) → E_{z∼µ_θ}[*m*_θ(*z*)] a.s.

Now partition a long trajectory (or corpus) of total post-prefill length *N* ≫ *SB* (min_s |*I*_s|/*B* → ∞) into piecewise-stationary spans {*I*_s}_{s=1}^{S} of lengths |*I*_s| = π_s *N* (π_s > 0, ∑_{s=1}^{S} π_s = 1) within each of which periodic stride-B grid starts and renewal starts share the common local mean verifier progress *m*_s = K̄_{I_s}(θ) + 1 ∈ [1, *B*] (up to O(B/|*I*_s|) per-span entry/exit overshoot terms, since each jump across a span boundary overshoots by at most *B* − 1 tokens):

1. Under randomized periodic stride-*B* lattice placement b^grid_m = *P* + *U* + *mB* (*U* ∼ Unif{0, . . . , *B* − 1}), each token position carries indicator probability 1/*B* of hosting a grid start, so the expected number of block starts falling in span *I*_s is exactly |*I*_s|/*B*, giving uniform per-token start intensity ρ_grid(*I*_s) = 1/*B* and expected single-round verifier progress across grid starts

$$
\mathbb{E}_{\mathrm{grid}}[\Delta] = \frac{\sum_{s=1}^{S}(\pi_s N/B)\,m_s}{\sum_{s=1}^{S}(\pi_s N/B)} = \sum_{s=1}^{S}\pi_s m_s. \tag{20}
$$

2. Under self-induced renewal decoding, traversing span *I*_s of length |*I*_s| ≫ *B* with bounded step increments in {1, . . . , *B*} satisfies *M*_s/|*I*_s| = 1/*m*_s + O(*B*/|*I*_s|) by elementary renewal bounds, giving per-token boundary visitation intensity ρ_θ(*I*_s) = 1/*m*_s + O(*B*/|*I*_s|). Taking the ratio of per-token visitation intensities as min_s |*I*_s|/*B* → ∞ yields ρ_θ(*I*_s)/ρ_grid(*I*_s) → *B*/*m*_s = *B*/(K̄_{I_s}(θ) + 1) ∈ [1, *B*], and up to an O(∑_{s=1}^{S} π_s B/|*I*_s|) cross-span boundary remainder, renewal mean step size equals the token-weighted harmonic mean:

$$
\mathbb{E}_{\mathrm{renewal}}[\Delta] = \frac{\sum_{s=1}^{S} M_s m_s}{\sum_{s=1}^{S} M_s} = \frac{\sum_{s=1}^{S}\pi_s N}{\sum_{s=1}^{S}\pi_s N/m_s} = \frac{1}{\sum_{s=1}^{S}\pi_s m^{-1}_s}. \tag{21}
$$

Applying the Cauchy–Schwarz inequality to vectors u_s = √(π_s m_s) and v_s = √(π_s/m_s) gives

$$
\left(\sum_{s=1}^{S}\pi_s m_s\right)\left(\sum_{s=1}^{S}\pi_s m^{-1}_s\right) \ge \left(\sum_{s=1}^{S}\pi_s\right)^2 = 1 \implies \mathbb{E}_{\mathrm{renewal}}[\Delta] \le \mathbb{E}_{\mathrm{grid}}[\Delta], \tag{22}
$$

with strict inequality whenever m_s is non-constant across spans with π_s > 0; indeed, expanding Lagrange’s identity for (u_s, v_s) yields the exact relative gap E_grid[Δ]/E_renewal[Δ] − 1 = (∑_{s=1}^{S} π_s m_s)(∑_{t=1}^{S} π_t m_t^{−1}) − 1 = ½ ∑_{s=1}^{S} ∑_{t=1}^{S} π_s π_t (m_s − m_t)²/(m_s m_t).

**Remark 1** (Stop-gradient renewal updates and online systems controls). *Differentiating κ̄_θ = E_{b∼µ_θ}[m_θ(b)] directly through the discrete boundary occupancy ∇_θ µ_θ introduces high-variance score-function terms over long trajectories. Prompt-only co-evolution therefore performs semi-gradient optimization E_{b∼sg(µ_{θ_t})}[∇_θ L_stage1(θ; b)] at the current renewal distribution µ_{θ_t}, stabilized by four systems controls: (i) capping K = 0 single-token stall starts to at most 4 of M′ = 16 sampled boundaries per packed sequence so early cold-start training maintains coverage across smooth continuation spans; (ii) evaluating Stage 1 L1 + KL over the top-64 teacher support plus an exact FP64 residual complement bucket (0.99999988 gradient cosine vs. materializing 1.37 GiB full-vocabulary logits across V = 248,320); (iii) batched zero-sync teacher refill in host RAM (548.4 tok/s, occupying 8.1%–8.7% of training wall time); and (iv) QR / FP64-SVD orthogonal subspace damping across all 330 rank-64 adapter pairs to prevent singular-value blowup under shifting online boundary distributions.*

## C Exactness, Formal Verification, and Per-Generation Paired Ledgers

Table 7 reports the seven PyTorch exactness tests, and Table 8 summarizes the Lean 4 theorem-proving modules, TLA+/TLC model checks, and 1,185-tensor base-weight SHA-256 immutability checks. Across all frozen-parent runs, every one of the 1,185 parent backbone tensors matched its pre-run SHA-256 digest bit-for-bit (0 bytes mutated). Tables 9 and 10 provide the full per-generation seven-suite ledgers underlying Table 2, including official published Clover-35B reference contrasts, per-suite TOST *p*-values, truncation rates, cross-host AR test–retest intervals, and the 100-prompt BF16 1-ULP tie-margin and length/reasoning equivalence audits.

**Table 7: 7-Gate Exactness Verification of the Qwen4 dual-stream architecture (GDN + QSA + PLE + MoE).** Executed on synthetic and production-configured hybrid layers (all checks passed); FP32 CPU dynamic-row expert packing exhibits ≤ 8.34 × 10⁻⁷ MKL AVX-512 microkernel rounding (∼3–7 FP32 ULPs) vs. > 10⁻² shift under planted 1-token leaks.

| Gate ID & Verification Target | Measured Invariant / Metric | Result |
|---|---|---|
| 1. Write isolation | Blocks 5/5 forbidden system/model paths | Passed |
| 2. Cohort admission order | Out-of-order completion → strict cohort commit + age eviction | Passed |
| 3. Renewal sampling and bootstrap | Uniform-in-*m* + configurable *K*=0 cap (test 3/8, default 4/16) + 95% CI | Passed |
| 4. Bitwise grid parity | Renewal plan vs. legacy stride-*B* plan (∆noisy, ∆clean) | 0.0, 0.0 |
| 5. Overlapping blocks and *K* = 0 stalls | Starts [5, 6, 9, 17, 18]: ∆AR / standalone / future leak | 0.0 / 8.34e-7 / 3.57e-7 |
| 6. Prompt-only AR equivalence | Deterministic CPU test, exact-arithmetic reference | Bit-identical test outputs |
| 7. Adapter gradients and skill restoration | 79/79 finite adapter gradients, 0 *W*₀ gradients, 1,185-tensor SHA-256 | 100% SHA restored |

**Table 8: Formal Theorem Proving (Lean 4) and Exhaustive Model Checking (TLA+/TLC) Ledger.**

| Verification Tool & Specification | Checked Invariant Scope | Archived Outcome |
|---|---|---|
| Lean 4 (13 modules, Qwen4 decoding) | Margin-gated reasoning boundary lock, zero-sync hysteresis, UAF keep-alive, 1M QSA | 0 unproved claims, 0 custom axioms |
| TLA+/TLC (automatic routing) | Multi-gear routing, lazy MTP catchup debt = 0, commit safety | 27,601 gen / 7,109 distinct, 0 err |
| TLA+/TLC (block diffusion) | Pure block-diffusion rollback & CUDA Graph #3 state transitions | 41,461 distinct states, 0 err |
| TLA+/TLC (page management + asynchronous serving) | Speculative serving page boundaries & async dual-gear overlap | 536,272 + 2,432 states, 0 err |
| TLA+/TLC (lifecycle and online buffer) | Ring, GDN, cleanroom, restore, timing, batch cap, gate | 25,340 distinct states, 0 deadlocks, 5/5 single-fault mutants detected |
| Operator & State-Machine Mutation Suite | Planted off-by-one, penalty-mask, page-boundary, and rollback bugs | 186/186 caught (0 missed faults) |

**Finite-state lifecycle model and training schedule parameters.** The finite lifecycle TLA+ specification models two cohorts, two ring entries, and a captured batch limit of two (eight or sixteen in the serving harness), injecting five single-switch faults covering admission and stream isolation, cleanroom checks and shadow restoration, timing persistence, batch capacity, and the post-reasoning latch (25,340 distinct states, 0 deadlocks, 5/5 mutants caught). Stage 1 adapter training uses AdamW (peak learning rate 2 × 10⁻⁴, cosine decay, EMA 0.999, rank 64, scaling *s* = 2.0, λ_KL = 0.25, λ_CE = 0.10, λ_ctrl = 0.20) for 1,500–2,000 packed renewal steps (69.6 GiB peak HBM on one H200); Stage 2 freezes adapter features and trains the *d* = 1024 recurrent sampler for 6 epochs (26,124 steps on 2,223,736 cached blocks, or 650 online steps under prompt-only co-evolution, EMA 0.995, λ_surv = 0.35, *K*_train = 16).

**Table 9:** Official references and paired local Qwen3.6 evaluation. Arm 1 ran at *c* = 48 and Arm 3 at *c* = 16. Arm 3 retained natural-EOS rollouts shorter than 32,752 tokens for 166/300 IFBench items (1/300 redrawn) and 168/240 AIME26 items. See Table 4 for serving speeds.

| Arm / Comparison Block | Base writes / Params | AIME26 | GPQA-D | IFBench (str./lse.) | SciCode | Zebra | LCB-v6 | BFCL-v4 | Trunc. % | Kept/rd |
|---|---|---|---|---|---|---|---|---|---|---|
| **Block I — Official Published Reference: Full-Backbone Post-Training [6]** (external vendor harness; standalone 70 GB dLLM checkpoint) | | | | | | | | | | |
| Qwen3.6-35B Base AR [Off.] | 0 B / 0 | 90.4 | 83.3 | 61.3 | 31.3 | 78.6 | 71.4 | 63.4 | – | – |
| Clover-35B (Full 35B dLLM) [Off.] | 70 GB / 34.66B (100%) | 83.3 | 83.8 | 72.3 | 30.9 | 95.8 | 72.6 | 67.9 | – | 5.91^rep |
| Official Full-dLLM ∆(Clover − Qwen3.6 [Off.]) | full 35B post-train | -7.1 | +0.5 | +11.0 | -0.4 | +17.2 | +1.2 | +4.5 | – | – |
| **Block II — Local Same-Harness Modular Grafting (TV = 0)** (1×H200 SGLang 1.0.0, matched prompts and scorer, *T* = 0.6 [0.0 on BFCL-v4], pp = 0.9, rp = 1.05) | | | | | | | | | | |
| Local Arm 1: Qwen3.6 Base AR | 0 B / 0 | 92.92 | 84.34 | 60.00 / 66.33 | 27.78 | 96.90 | 76.65 | 62.16 | 1.14 | – |
| Local Arm 3: Qwen3.6 + Overtone (*B*=16, TV = 0) | 0 B / 96.03M (0.277%) | 93.33 | 85.35 | 58.00 / 64.00 | 26.74 | 96.20 | 77.31 | 62.69 | 1.11 | 3.74 |
| In-Harness Paired ∆(Arm 3 − Arm 1, 95% CI) | – | +0.42 [-2.08,+2.92] | +1.01 [-2.53,+4.55] | -2.00 [-6.33,+2.33] | -1.04 [-4.69,+2.76] | -0.70 [-1.90,+0.50] | +0.66 [-2.64,+3.96] | +0.54 [-0.96,+2.07] | – | – |
| TOST *p* (±2.5 pp) | – | 0.068 | 0.233 | 0.411 | 0.215 | 0.003 | 0.138 | 0.007 | – | – |
| **Pooled 7-Suite Primary Contrast (Micro / Macro)** | micro -0.03 [-0.64,+0.58] (TOST *p* <0.001), equal-suite macro -0.16 [-1.33,+0.98] (TOST *p* <0.001) | | | | | | | | | |

Scores are percentages. Local IFBench shows strict / loose. Paired changes in pp use strict IFBench and the BFCL composite (raw BFCL for micro pooling).^rep Local Clover-35B reproduction (*B* = 32, threshold 0.95, *n* = 20 × 384 tok; published Fig. 4 reports 5.915 on agent replay). Run-level Trunc. % covers each arm’s completed suites. Kept/rd divides total emitted tokens by total verification rounds across evaluated suites.

**Table 10:** Paired Qwen4 Step-1 results across seven suites.

| Benchmark | Qwen4 Base AR (*W*₀) | Qwen4 + Overtone (TV = 0) | Paired ∆(95% CI) | TOST *p* (±2.5 pp) | Trunc. % (AR / Overtone) | Kept/rd |
|---|---|---|---|---|---|---|
| IFBench (*n* = 300, str./lse.) | 44.00 / 53.67^arch | 45.33 / 52.67 | +1.33 [-3.33,+6.00] | 0.307 | 2.33 / 2.33 | 4.29 |
| GPQA Diamond (*n* = 198) | 86.36^arch | 85.86 | -0.51 [-4.55,+3.54] | 0.182 | 4.55 / 4.04 | 3.92 |
| SciCode (*n* = 288 subproblems, 65 problems) | 31.94 | 31.94 | +0.00 [-4.32,+4.27] | 0.129 | 6.60 / 7.29 | 4.41 |
| AIME 2026 (avg@8, *n* = 240) | 91.25 | 90.42 | -0.83 [-3.75,+2.08] | 0.157 | 7.92 / 7.92 | 4.96 |
| ZebraLogic (*n* = 1,000) | 91.00 | 90.20 | -0.80 [-3.20,+1.60] | 0.086 | 0.10 / 0.20 | 4.71 |
| LiveCodeBench v6 (*n* = 454) | 68.94^arch | 68.28 | -0.66 [-4.63,+3.30] | 0.176 | 16.08 / 16.96 | 4.45 |
| BFCL-v4 (*T* = 0.0) | 57.62^arch | 62.00 | +4.38 [+2.57,+6.17] | 0.979 | 0.00 / 0.00 | 4.88 |
| (a) Pooled 7-Suite Micro / Equal-Suite Macro | micro +4.20 [+3.23,+5.12] (TOST *p* 1.000), equal-suite macro +0.42 [-0.94,+1.73] (TOST *p* 0.001) | | | | | |
| (b) IFBench @ *T*=1.0 Strict Parity (out-of-pool) | -2.28 [-7.98,+3.04] (*n* = 263) | | | | | |
| (c) Cross-Host Base AR Test-Retest (4-suite overlap) | SciCode -1.04 [-6.17,+4.29] | AIME26 -0.42 [-2.92,+1.67] | Zebra +1.50 [-0.90,+3.90] | IFBench *T*=1 +1.14 [-4.18,+6.08] | | |
| (d) 100-prompt 1-ULP audit | Match 0.0600, hazard 0.0268 vs. AR 0.0293, div. median 0.25 vs. AR 0.25 (MW *p* = 0.271; control 6.19), 0/94 outside top-5. *T*=0.6 length +1.03 [-1.75,+4.06] / reasoning +1.72 [-5.05,+8.77] tok (95% CI), both TOST equivalent, within-prompt top-20 TV 0.0550 (pooled 0.0068) | | | | | |

^arch marks archived zero-penalty AR. Retest differences subtract the second host from the first. IFBench reports strict / loose. Paired changes in pp use strict IFBench and the BFCL composite (raw BFCL for micro pooling). Live *W*₀ AR runs at *c* = 48 and Overtone at *c* = 16 (*T* = 1.0 parity uses the contiguous *n* = 263 prompt prefix), with matched-concurrency speedups in Table 4.

**Table 11:** Clover-17 cross-generation panorama (17/17).

| Domain | Benchmark | Clover-35B [Off.] | Qwen3.6 AR [Off.] | Qwen4 Overtone V1.0 automatic routing (*bs*≥2: Native 1L-MTP-*k*3) | Throughput (*c*=32–64 / agent) |
|---|---|---|---|---|---|
| Knowledge | GPQA Diamond (*n* = 198) | 83.8 | 83.3 | 84.85 | 1,609.0 |
| Knowledge | HLE Text-Only | 12.8 | 21.2 | 23.40 | 1,841.7 |
| Knowledge | MMLU-Pro (*n* = 12,032) | 84.8 | 84.7 | 85.65 | 1,674.9 |
| Math | MATH-500 (*n* = 500) | 96.2 | 96.2 | 98.20 | 1,446.0 |
| Math | AIME 2026 (avg@8, *n* = 240) | 83.3 | 90.4 | 93.75 | 1,684.6 |
| Code | LiveCodeBench v6 (*n* = 454) | 72.6 | 71.4 | 68.06 | 1,868.1 |
| Code | SciCode (*n* = 288 subproblems, 65 problems) | 30.9 | 31.3 | 29.86 | 1,141.0 |
| Reasoning | ZebraLogic (*n* = 1,000) | 95.8 | 78.6 | 90.10 | 1,898.5 |
| Inst. Follow | IFBench (*n* = 300, str./lse.) | 72.3 | 61.3 | 42.67 / 51.00 | 1,705.7 |
| Long Context | AA-LCR (128K vs. 1M, *n* = 100) | 72.0 | 66.0 | 77.00 | 122.2 |
| Tool Agent | τ³-Bench Overall (*n* = 375) | 65.3 | 60.9 | 67.45 | 604.7‡ |
| Tool Agent | BFCL-v4 | 67.9 | 63.4 | 57.62 | 604.7‡ |
| Work Agent | GDPval-AA v2 (Elo, *n* = 220) | 1091 | 1049 | 1137.0 (68.8% win) | 604.7‡ |
| Coding Agent | Terminal-Bench 2.1 (avg@3) | 51.7 | 43.1 | 50.23 (raw 40.82) | 637.9‡ |
| Coding Agent | Terminal-Hard (avg@3) | 38.1 | 31.8 | 32.30 | 637.9‡ |
| Coding Agent | SWE-bench Verified (avg@3) | 73.6 | 65.8 | 62.30 | 604.7‡ |
| Coding Agent | SWE-Pro (avg@3) | 46.5 | 42.7 | 48.29 (raw 41.77) | 604.7‡ |

[Off.] denotes published scores [6]. Qwen4 V1.0 batch scores use the archived automatic routing sweep. IFBench is strict / loose. Separate zero-penalty *T* = 0.6 calibration yielded 44.00 / 53.67 on IFBench and 68.94 on LCB-v6. AA-LCR used 1M context at *bs* = 1 and was prefill-dominated (122.2 tok/s). ‡ Multi-turn agent bridge decode rates are shared estimates (604.7 mean, 637.9 over the latest 200 batches). Terminal and SWE show environment-ready avg@3 with raw avg@3 in parentheses. IFBench compares Qwen3.6 AR [Off.] (61.3%) with local Qwen4 (42.67% / 44.00% strict) across different evaluation harnesses, so the gap cannot isolate model quality. Within the published reference harness, full-backbone post-training (Clover-35B) shifts the capability profile relative to Qwen3.6 AR—for example, higher scores on IFBench (72.3% vs. 61.3%), Coding Agents, and ZebraLogic (95.8% vs. 78.6%) alongside lower scores on AIME26 (83.3% vs. 90.4%) and HLE (12.8% vs. 21.2%). Air-gapped container image limits and minimal single-scaffold agent harnesses can explain gaps to external leaderboards on SWE-bench Verified, Terminal-Hard and BFCL-v4 (4,906 evaluated tasks excluding 200 skipped web-search items requiring external SerpAPI), which do not establish speculative decoding drift.

## D Complete 17-Suite Panorama and 300B Sparse Scaling Accounting

Table 11 places the seven paired suites of Table 2 and Table 10 in the full archived 17-suite evaluation. The Qwen4 Overtone V1.0 sweep included all 2,158 HLE Text-Only items, 375 τ³-Bench tasks, and multi-turn Terminal-Bench and SWE-bench runs; because its automatic router dispatched batches of *bs* ≥ 2 to native one-layer MTP rather than pure 40-layer Overtone, these multi-turn rows characterize multi-gear deployment rather than standalone pure-Overtone multi-turn agent acceleration. Only matched same-parent observations enter the paired equivalence contrasts. The full-weight Clover-35B scores come from the published external evaluation [6].

**Measured 35B resource footprint and illustrative 300B sparse MoE projection.** Qwen3.6 and Qwen4 store 34.66B and 35.04B GPU parameters; the 96.03M proposal graft (`M1` + `M2`) adds 0.277% and 0.274% (excluding host-pinned PLE), independent of routed expert count (Table 12). On Qwen4, 256 routed experts per layer occupy 60 of 65.26 GiB on GPU (91.9%; 94.9% combining GPU weights and the 38.15 GiB host-pinned PLE table). For an illustrative *L* = 64-layer sparse architecture of width *d* = 4096 (*M* = 62 routed layers with *E* = 256 experts, two dense layers, three-projection gated blocks of width *f* = 1536, MQA width *h* = 128, tied vocabulary *V* = 65,536), total parameter count is *N* = 3*df*(*ME* + *L* − *M*) + *MdE* + 2*Ld*(*d* + *h*) + *Vd* ≈ 302.16B (∼99.1% routed experts; normalized to 300B in Table 12). At 16–18 B per trainable parameter (BF16 weights/gradients plus FP32 master/Adam moments) and rank-*r* cost *r*(*m* + *n*) independent of *E*, we project 200–350M draft parameters, ≤ 6.3 GB optimizer/gradient state alongside the 600 GB frozen BF16 parent on one 8×H200 node, and ∼7.5–11 GB FP8 dense attention/router shadows (analytical byte accounting only; distributed communication, activation workspaces, and step latency remain untested at 300B).

**Table 12: Measured 35B hardware/storage accounting and illustrative 300B sparse MoE byte projection.** We measured 35B Overtone on one H200; the analytical column normalizes the 302.16B geometry above to 300B. Static state excludes runtime KV pools, GDN rollback snapshots, activations, and Qwen4’s 38.15 GiB host-pinned PLE table.

| Resource | 35B: Full-backbone retraining | 35B: Overtone | 300B: Full-backbone retraining | 300B: Overtone |
|---|---|---|---|---|
| Trainable parameters | 34.66B / 35.04B | 96.03M (0.274% of 35.04B) | 300B (100%) | ∼200–350M (< 0.12%) |
| Routed experts updated | All | 0 copied or updated | All | 0 copied or updated |
| Training state | 555–631 GB | 65.3 GiB frozen BF16 + < 1.8 GB draft | 4.8–5.4 TB | 600 GB frozen BF16 + 3.2–6.3 GB draft |
| Hardware footprint | Multi-GPU cluster | 1×H200 (69.6 GiB Stage-2 peak) | 64–128 H200s† | One 8×H200 node (1,128 GB HBM) |
| Serving shadows | — | 2.6564 GiB (1.3282 GiB FP8) | — | ∼15–22 GB (∼7.5–11 GB FP8) |
| Stored rollout corpus‡ | Multi-B-token CPT + rollouts | 0 GB (prompt-only online) | Multi-B-token CPT + rollouts | 0 GB (prompt-only online) |
| Artifact per variant | 70 GB | 183.4 MiB (> 350×) | 600 GB | ≤ 700 MB (∼850–1,500×) |
| Target distribution | Shifted *P*_dLLM | Exact parent (TV = 0) | Shifted *P*_dLLM | Exact parent (TV = 0) |
| Base mutation | Full | 0 B | Full | 0 B |

† Illustrative cluster size: static parameter/optimizer state alone requires ≥ 35–39 H200 devices (141 GB each) before activations and sharding workspaces. ‡ Full-training volumes illustrate typical continued pretraining and offline distillation; 0 GB applies to prompt-only online renewal (archived offline Qwen4 stages used 47,192 cached rollouts).

**Table 13:** Four-rung intra-block coupling attribution and draft temperature calibration.

**A. Four-rung Stage-2 causal ladder on identical Qwen4 feature shards (2,223,736 train blocks, 6 epochs, EMA 0.995)**

| Stage-2 Rung (Qwen4, *B*=16) | Added Params | Conditioning / Objective | Open Val (*n*=320) | Reasoning (*n*=64) | Dialogue (*n*=64) | Incremental ∆(Open / Reas.) |
|---|---|---|---|---|---|---|
| 0. Stage-1 `M1` Uncoupled | 0 | Parallel slot marginals | 5.189 ± 0.126 | 4.718 ± 0.158 | 2.724 ± 0.055 | – |
| 1. Token-Blind MLP | 12.59M | d̂_{s−1} ≡ 0, cd1-ELPO (capacity + obj.) | 5.784 ± 0.160 | 4.816 ± 0.167 | 2.715 ± 0.057 | +0.596 (*z*= +15.42) / +0.098 (*z*= +3.47) |
| 2. First-Order Causal MLP | 12.59M | d̂_{s−1} conditioned, cd1-ELPO (1st-order) | 6.922 ± 0.198 | 5.797 ± 0.220 | 3.032 ± 0.078 | +1.138 (*z*= +28.22) / +0.981 (*z*= +13.40) |
| 3. Full-Prefix GRU (`M2`) | 12.63M | Recurrent g_{s−1} prefix, cd1-ELPO | 7.220 ± 0.210 | 5.996 ± 0.240 | 3.032 ± 0.077 | +0.298 (*z*= +16.66) / +0.199 (*z*= +4.31) |

**B. Draft temperature calibration and cross-backbone coupling (*T*=0.6, TV=0)**

| Backbone | Proposal Coupling | T_d=0 CV | T_d=0.6 CV | Calib. CV E[κ] (Grid) | Holdout E[κ] | T_d(1)→T_d(15) | Live kept/rd | Live tok/s |
|---|---|---|---|---|---|---|---|---|
| Qwen3.6 | Uncoupled marginal | 4.6529 | 4.5981 | 4.7240 (4.76) | 4.7857 | 0.567 → 0.007 | 3.44 | 240.6 |
| Qwen3.6 | Coupled GRU (*B*=16) | 6.7489 | 6.8459 | 6.8481 (6.96) | 6.6900 | 0.450 → 0.450 | 4.68 | 707.0 |
| Qwen4 | Uncoupled marginal | – | – | – (5.19) | – | – | – | – |
| Qwen4 | Coupled GRU (*B*=16) | 6.5490 | 6.7097 | 6.7245 (7.22) | 5.5621 | 0.851 → 0.463 | 4.25 | 445.1 |

Panel A isolates capacity and objective from intra-block token conditioning on the 320-prompt open-validation grid (41,246 blocks) by clamping d̂_{s−1} ≡ 0 in an equal-capacity 12,591,104-parameter MLP under identical cd1-ELPO training: conditioning accounts for 70.7% of the +2.031 open-validation gain (92.4% on reasoning and 100% on dialogue) (on the 128-prompt open subset, 7,973 blocks: 3.768 → 3.885 → 4.552 → 4.801). Here E[κ] = 1 + ∑_{k=1}^{15} ∏_{j=1}^{k} α_j ∈ [1, 16] evaluates expected committed tokens per verification round from aggregate conditional slot survival α_j (including the anchor/bonus token); parentheses show offline *B* = 16 grid kept/blk where measured. CV differences use paired SEs across five folds of 44 calibration prompts (12-prompt holdout). At *K*_d = 20, raising constant T_d from zero to 0.6 changes CV E[κ] by −0.055 ± 0.031 on uncoupled Qwen3.6, whereas adding the 12.63M-parameter coupled GRU (*B*=16) lifts Qwen3.6 offline anchor validation from 4.76 ± 0.07 to 6.96 ± 0.13 (∆ = +2.21 ± 0.09, *z* = +23.89, *n* = 114 prompt clusters, 18,843 blocks) and shifts optimal T_d(*j*) to block-wide warmth (0.450, CV 6.8481, holdout 6.6900; cross-backbone additive interaction −0.17 ± 0.13, 95% CI [−0.42, +0.07]). On Qwen4 with the coupled GRU (*B*=16), the selected schedule gains +0.015 ± 0.010 over constant 0.6 and +0.234 ± 0.040 over *K*_d = 16, T_d = 0 (6.4907). Live columns report the 16-prompt *c* = 8 validation slice (*n* = 16, cap 512, *T* = 0.6, TV = 0; Appendix E); an en dash denotes offline-grid-only measurement.

## E Mechanistic Decompositions, Secondary Pilots, and Break-Even Audit

**Sub-layer bidirectional adapter geometry and expert routing details (§3.1).** Within the 83,399,528-parameter (83.40M) 40-layer bidirectional adapter on Qwen4, 330 rank-64 LoRA pairs cover shared attention, GDN, router-gate, and shared-expert projections, complemented by 2,880 per-head GDN historical/bidirectional mixing scales, 737,280 right-looking depthwise convolutional parameters propagating intra-block anchor context, and 81 four-stream hyper-connection stream-mixing scalars. Although routed MoE experts remain 100% frozen, adapting the draft router gates is critical: freezing draft router gates to causal routing drops 89% of the adapter’s progress gain, whereas top-16 noisy-route selection recovers 70.50% of unpruned top-256 quality. In deployment, cumulative-probability coreset pruning (τ = 0.92, floor 12 experts per block) trims mean active draft experts per layer from 20.23 to 15.58 (−0.237 ms/round) without verification drift. On Qwen4-VL multimodal requests, shifting draft query/key 3D M-RoPE coordinates by the prompt’s visual-token offset (e.g., −736 positions on standard multi-image grids) while keeping physical KV cache slots linear eliminates phase discontinuity across vision–text boundaries.

**Deep-prefix survival decomposition (§3.2, §5.2).** On Qwen3.6 offline greedy validation (*B* = 16, *S* = 15 proposal slots, *n* = 114 prompt clusters, 18,843 blocks), expected committed progress decomposes over stored prefix-survival probabilities *s*_j = Pr(*K* ≥ *j*) via κ̄ = 1 + ∑_{j=1}^{15} *s*_j. Adding the recurrent sampler (`M2`) changes slot-1 survival from 92.71% (0.927082) to 91.00% (0.910046, −1.70 pp), slot-2 from 75.84% to 79.39%, slot-3 from 58.07% to 68.56%, and slot-15 from 1.63% (0.016293) to 11.42% (0.114207, 7.01×), lifting κ̄ from 4.7567 to 6.9627 (∆κ̄ = +2.2061 ± 0.0923). Summing ∑_{j=8}^{15}(s^GRU_j − s^marg_j) = +1.2415 accounts for 56.28% of ∆κ̄ (descriptive aggregate decomposition; Qwen4 open validation records an aggregate gain of +2.0313 ± 0.0869 across 320 prompt clusters and 41,246 blocks).

**Four-rung Stage 2 causal attribution and head architecture controls (§3.2, §5.2).** On Qwen3.6, where no token-blind Stage 2 head was trained, the `M1`→`M1`+`M2` contrast (∆m_θ = +2.21) measures the combined coupled sampler package (intra-block token conditioning, +12.63M parameters, and Stage 2 prefix-survival optimization). On Qwen4 (Table 13A), we decompose this package across four strictly nested rungs trained on the identical sharded feature cache (2,223,736 blocks from 40,079 filtered rollouts), step budget (6 epochs, 26,124 steps, EMA 0.995), and `cd1-ELPO` objective (λ_surv = 0.35, *K*_train = 16, *S* = 15, zero-initialized output projection verified for step-0 argmax parity and zero clean-stream diff): (0) uncoupled Stage 1 `M1` (0 added parameters); (1) a stateless token-blind MLP (12,591,104 parameters, width 2,048) clamping d̂_{s−1} ≡ 0 so ∆h_s = W_out SiLU(W_h RMSNorm(h_s) + b_h), isolating pure +12.59M parameter capacity and Stage 2 slot recalibration; (2) an identical 12,591,104-parameter stateless first-order causal MLP restoring W_e RMSNorm(E[d̂_{s−1}]) inside SiLU(·) (dev-selected EMA epoch 2); and (3) the 12,634,112-parameter (+0.34% parameters, *d* = 1,024, dev-selected EMA epoch 4) full-prefix GRU (`M2`). Across all four held-out evaluation grids, token-blind capacity/objective recalibration accounts for only a minority of the gain, whereas intra-block token conditioning drives the majority:

- *Open validation (n = 320 clusters, 41,246 blocks):* 5.1886 ± 0.1256 → 5.7844 ± 0.1602 (token-blind, +0.5958 ± 0.0386, *z* = +15.42, 29.3%) → 6.9223 ± 0.1983 (first-order MLP, +1.1379 ± 0.0403 over token-blind, *z* = +28.22) → 7.2199 ± 0.2101 (GRU, +0.2976 ± 0.0179 over first-order MLP, *z* = +16.67), attributing 70.7% (+1.4355 ± 0.0522, *z* = +27.50) to token conditioning.
- *Open validation 128-prompt subset (n = 128 clusters, 7,973 blocks):* 3.7685 ± 0.0685 → 3.8852 ± 0.0786 (+0.1168, 11.3%) → 4.5520 ± 0.1019 (+0.6668 over token-blind) → 4.8012 ± 0.1239 (+0.2492 over first-order MLP; 88.7% from token conditioning).
- *Reasoning/math/code holdout (n = 64 clusters, 2,291 blocks):* 4.7180 ± 0.1584 → 4.8158 ± 0.1670 (+0.0978 ± 0.0282, *z* = +3.47, 7.6%) → 5.7970 ± 0.2202 (+0.9812 ± 0.0732 over token-blind, *z* = +13.40) → 5.9961 ± 0.2397 (+0.1990 ± 0.0462 over first-order MLP, *z* = +4.31), attributing 92.4% (+1.1803 ± 0.0893, *z* = +13.22) to token conditioning.
- *Multi-turn dialogue validation (n = 64 clusters, 3,550 blocks):* 2.7242 ± 0.0548 → 2.7147 ± 0.0565 (−0.0096 ± 0.0147, *z* = −0.65, 0% without conditioning) → 3.0324 ± 0.0779 (+0.3178 ± 0.0293 over token-blind, *z* = +10.86) → 3.0321 ± 0.0770 (−0.0003 ± 0.0172, *z* = −0.02), attributing 100% of the gain to first-order token coupling on short accepted chains (κ̄ ≈ 3.03).

An earlier Qwen3.6 *B* = 16 pilot (898,654 blocks, 10,572 steps under prefix-weighted CE, 12.62M GRU prior to adding φ_s) compared a two-layer cross-attention head (13.39M parameters, 60 KiB draft KV): while cross-attention edged the GRU offline on *n* = 62 reasoning chains (5.861 vs. 5.747 penalized kept/blk, +0.114 ± 0.039), its 13.04 ms/rd pre-CUDA-Graph latency versus 4.63 ms/rd on the GRU (2.57 ms/rd on first-order MLP; 0.945 ms/rd in the production SGLang cuBLAS CUDA Graph runtime) lowered live 20-prompt throughput (32.59 vs. 34.54 tok/s at 6.382 vs. 6.481 kept/rd), motivating the pre-projected GRU.

**Paired five-fold temperature interaction (§5.2).** Across the 44 temperature-calibration prompts (*T* = 0.6, *K*_d = 20, five deterministic folds across uncoupled `M1` and coupled `M1` + `M2` on Qwen3.6, plus 12 holdout prompts; Table 13B), raising constant T_d from 0 to 0.6 yields fold-level changes (−0.0267, −0.1542, −0.1002, +0.0053, +0.0017) on uncoupled `M1` (mean −0.0548 ± 0.0313) versus (+0.0697, +0.1568, −0.0077, +0.2442, +0.0217) on coupled `M1` + `M2` (mean +0.0969 ± 0.0462). The paired difference-in-differences (+0.0964, +0.3110, +0.0925, +0.2389, +0.0200) is positive in all five folds with mean +0.1518 ± 0.0533 tokens/round (12-prompt holdout: −0.1564 uncoupled vs. +0.0211 coupled).

**Secondary horizon, iterative refinement, latent recurrence, and tolerance-continuum pilots (§5.4, §7).** Four auxiliary pilots price alternative non-autoregressive design axes on the same fixed-target testbed:

1. *Multi-scale block-horizon conditioning:* Mixing *B* ∈ {16, 32} block windows during Stage 1 training cuts cross-horizon deployment mismatch by 96.2% on *n* = 62 reasoning chains, supporting zero-retrain runtime block narrowing *B*(*c*) ∈ {16, 8, 4}.
2. *Two-pass B = 32 iterative denoising vs. single-chain recurrence:* Running a second full 40-layer bidirectional denoising pass over unaccepted tail slots at *B* = 32 (*n* = 128 blocks) improves slot negative log-likelihood by −0.0285 and adds +0.35 greedy prefix tokens per round, but doubles draft backbone execution cost—an unfavorable trade-off relative to +2.03 tokens in 0.95 ms from the single-chain recurrent sampler.
3. *20-layer latent recurrence:* Looping middle hybrid layers across a 20-layer latent recurrence block (*n* = 180 reasoning items) shortens emitted reasoning traces by 6.6%–10.9% at 1.89×–2.00× per-pass compute cost, illustrating why trace compression requires policy modification rather than exact fixed-target speculation.
4. *Five-point verification tolerance sweep:* Across 60 math, coding, and strict instruction-following prompts on Qwen4 (*c* = 16, *T* = 0), sweeping *δ* ∈ {0.0, 0.3, 0.6, 0.9, 1.0} yields accuracy, realized progress, and active throughput of (78.3%, 3.92 kept/rd, 719.8 tok/s) at *δ* = 0.0, (76.7%, 4.62, 829.3) at *δ* = 0.3, (81.7%, 5.29, 938.2) at *δ* = 0.6, (83.3%, 6.84, 1,168.4) at *δ* = 0.9, and (3.3%, 16.00, 2,520.9; 96.7% truncated) when causal verification is bypassed at *δ* = 1.0.

**Kernel-sum vs. E2E active break-even and protocol notes (§5.3).** On matched Qwen3.6 *c* = 1 serving (*n* = 120, cap 2,048, Base AR active throughput 221.30 tok/s), decode-round component sums (13.36 + 8.25 + 2.20 = 23.81 ms on Overtone; 14.34 + 8.53 + 2.22 = 25.09 ms on Stock Clover-35B; Split-*V* Triton holds commit/rollback to 2.20–3.42 ms) correspond to 5.27 and 5.55 active-AR token times, whereas workload-level E2E active ratios (116.63/221.30 = 0.527× at κ̄ = 3.427 for BF16 Overtone; 146.0/221.3 = 0.660× at κ̄ = 3.87 for exact Clover) imply effective E2E break-even thresholds ρ_eff = κ̄/S_E2E of 6.50 (6.51 from rounded table entries) and 5.86 (5.87 from rounded table entries) tokens/round because active server throughput includes prefill and request-scheduling costs outside the three decode kernels. On Qwen4 *c* = 1, archived math/code E2E (357.7/184.9 = 1.935× at κ̄ = 4.27; finite-queue Table 4A AR plateaus at 570.6–581.6 tok/s for *c* ≥ 8 due to straggler drain, vs. 1,461.7 and 2,166.7 tok/s on saturated 2,048-token windows at *c* = 16, 32) implies ρ_eff ≈ 2.21, whereas upgraded-stack 512-token matched-AR retests (1.140× at in-run κ̄ = 3.935 for Prompt-Only; 1.271× at in-run κ̄ = 4.029 for Offline) imply ρ_eff ≈ 3.45 and 3.17. Note also that Table 13B’s 16-prompt *c* = 8 live validation slice predates Split-V commit fusion (reporting 445.1 tok/s on Qwen4 vs. 726.6 tok/s on the upgraded Table 4B stack). In Table 4D’s 120-prompt controls, Qwen4 in-backbone top-four-layer LoRA retraining (skipping layers 0–35 without external target hidden-state conditioning) lowers *c* = 1 draft backbone execution to ρ_dec = 0.3085 (0.1981 at *c* = 8, 0.1724 at *c* = 16) while Stage 1-only top-4L grafting commits 2.002 kept/rd (178.1 tok/s at *c* = 1, 0.896× 40L Coreset) and Stage 1+GRU commits 2.297 kept/rd (179.6/627.3/835.5 tok/s; 0.903 × /0.884 × /0.902× 40L Coreset). On Qwen3.6, block-shared anchor Top-8 reduces *c* = 1 draft backbone latency from 13.36 to 10.37 ms (ρ_dec ratio 0.789–0.866 vs. Coreset under Adaptive B(c) + FP8 shadows, back-to-back Coreset *c* = 8 repeat ratio 1.000× [0.983, 1.018]), lifting throughput +6.6%–7.7% (135.9/725.5/1,089.6/1,569.0 tok/s, paired 95% CIs vs. Coreset [1.060, 1.091] through [1.051, 1.080]), whereas on Qwen4 (ρ_dec = 1.026/0.775/0.741 vs. Coreset 1.000/0.784/0.772) its 3.803 → 3.559 kept/rd reduction yields 0.931× ([0.910, 0.951]), 0.960× ([0.938, 0.983]), and 0.979× ([0.948, 1.009]) of Coreset.

**Table 14: Complete bootstrap confidence intervals for matched-horizon serving throughput** (companion ledger to main-text Table 4, Panels C and D; 95% paired bootstrap speedup ratio intervals vs. Base AR shown beneath each cell).

| System / Serving Arm | Kept/rd | c=1 | c=2 | c=4 | c=8 | c=16 | c=32 |
|---|---|---|---|---|---|---|---|
| **C. Upgraded Qwen3.6 / Clover-35B matched-horizon speed benchmark (120 prompts, 2,048-token cap, 1×H200)** | | | | | | | |
| Qwen3.6 Base AR | – | 221.3 | 416.5 | 681.2 | 1042.4 | 1554.6 | 2245.8 |
| Qwen3.6 + Overtone (BF16, fixed B=16) | 3.43 | 116.6 [0.53×] [0.52,0.54] | 201.8 [0.48×] [0.47,0.50] | 336.8 [0.49×] [0.48,0.51] | 551.9 [0.53×] [0.52,0.54] | 784.8 [0.50×] [0.49,0.52] | 1098.5 [0.49×] [0.47,0.51] |
| + Adaptive B(c) ∈{16, 8, 4} | 3.43 | 116.6 [0.53×] [0.52,0.54] | 201.8 [0.48×] [0.47,0.50] | 336.8 [0.49×] [0.48,0.51] | 632.4 [0.61×] [0.59,0.62] | 966.3 [0.62×] [0.60,0.64] | 1412.2 [0.63×] [0.61,0.65] |
| + FP8 Dense-Shadow (1.35 GiB, BF16 verify) | 3.43 | 126.4 [0.57×] [0.56,0.58] | 214.6 [0.52×] [0.50,0.53] | 359.4 [0.53×] [0.51,0.54] | 673.4 [0.65×] [0.63,0.66] | 1017.4 [0.65×] [0.63,0.68] | 1472.2 [0.66×] [0.64,0.67] |
| Stock Clover-35B (100% backbone, fixed B=16, TVself=0) | 3.87 | 146.0 [0.66×] [0.64,0.68] | 250.9 [0.60×] [0.59,0.62] | 406.2 [0.60×] [0.58,0.62] | 641.4 [0.62×] [0.59,0.64] | 930.7 [0.60×] [0.58,0.62] | 1295.9 [0.58×] [0.56,0.60] |
| + Adaptive B(c) ∈{16, 8, 4} (TVself=0) | 3.87 | 146.0 [0.66×] [0.64,0.68] | 250.9 [0.60×] [0.59,0.62] | 406.2 [0.60×] [0.58,0.62] | 700.7 [0.67×] [0.65,0.69] | 1045.6 [0.67×] [0.64,0.71] | 1438.4 [0.64×] [0.61,0.67] |
| Stock Clover-35B (adaptive B(c), δ=0.6, T=0.6)‡ | 5.23 | 200.6 [0.91×] [0.88,0.93] | 334.4 [0.80×] [0.78,0.82] | 557.2 [0.82×] [0.80,0.84] | 908.3 [0.87×] [0.85,0.90] | 1349.1 [0.87×] [0.83,0.90] | 1699.9 [0.76×] [0.73,0.78] |
| Stock Clover-35B (adaptive B(c), δ=0.6, T=0 official)‡ | 5.21 | 201.8 [0.91×] [0.89,0.93] | 338.5 [0.81×] [0.79,0.83] | 559.0 [0.82×] [0.80,0.84] | 908.7 [0.87×] [0.85,0.90] | 1366.4 [0.88×] [0.84,0.92] | 1697.8 [0.76×] [0.73,0.78] |
| **D. In-backbone skipped-layer grafting and block-shared Top-8 routing controls (120 prompts, T=0.6, TV=0, 1×H200)** | | | | | | | |
| Qwen4 Base AR (512-token cap) | – | 171.2 | – | – | 869.7 | 1326.3 | – |
| Qwen4 + Overtone 40L (Coreset 0.92/12, 96.0M) | 3.80 (ρdec=1.00) | 198.9 [1.16×] [1.10,1.24] | – | – | 709.6 [0.82×] [0.79,0.85] | 926.7 [0.70×] [0.67,0.73] | – |
| Qwen4 + Overtone 40L (Block-Shared Top-8, 96.0M) | 3.56 (ρdec=1.03) | 185.1 [1.08×] [1.02,1.15] | – | – | 681.1 [0.78×] [0.76,0.81] | 906.8 [0.68×] [0.65,0.72] | – |
| Qwen4 + In-Backbone Top-4L Graft + GRU (21.0M, skip L0–35) | 2.30 (ρdec=0.31) | 179.6 [1.05×] [0.99,1.11] | – | – | 627.3 [0.72×] [0.70,0.74] | 835.5 [0.63×] [0.61,0.66] | – |
| Qwen3.6 + Overtone (Block-Shared Top-8, fixed B=16) | 3.27 (ρdec=1.59) | 123.8 [0.56×] [0.55,0.57] | – | – | 574.5 [0.55×] [0.54,0.56] | 821.9 [0.53×] [0.51,0.55] | 1113.2 [0.50×] [0.48,0.52] |
| + Adaptive B(c) + FP8 Shadow (Block-Shared Top-8) | 3.26 (ρdec=1.30) | 135.9 [0.61×] [0.60,0.63] | – | – | 725.5 [0.70×] [0.68,0.71] | 1089.6 [0.70×] [0.68,0.72] | 1569.0 [0.70×] [0.68,0.72] |

## F Exploratory Post-Reasoning Target Gate Diagnostics

While §5.1–§5.3 clamp the parent target distribution *W*₀, target–proposal factorization also permits shifting the target distribution deliberately on answer spans (*W*₀ → *W*ₛ) via a phase-gated post-reasoning adapter (`M3`) while reusing frozen `M1` + `M2` proposal weights without retraining (§5.4). Applying a uniform rank-32 formatting adapter across all positions perturbs reasoning alongside formatting: in a 300-prompt Qwen4 IFBench prefix-splicing factorial (*T* = 0.6; Table 16A), uniform adaptation shortened `<think>` traces by 804 tokens (6,610 → 5,806, −12.2%) and yielded a −4.00 pp strict diagonal contrast (30:18 discordant pairs favoring base, McNemar *p* = 0.111; −2.17 pp reasoning main effect vs. −1.83 pp answer main effect).

**Bitwise positional `</think>` latch and zero-retrain proposal reuse.** To isolate answer formatting from chain-of-thought reasoning, `M3` mounts a rank-16 residual inside the CUDA Graph gated by a 1-byte per-slot latch *s*_{i,t} ∈ {0, 1}. Seeded from committed *s*_{i,b_m−1} at boundary *b*ₘ, an inclusive block scan sets *s*_{i,t} = 1 upon reading `</think>` (*t* ≥ *t*_c) and resets *s*_{i,t} = 0 on `<think>` or turn delimiters (padding clamped to 0):

$$
g^{\mathrm{in}}_{i,t} = s_{i,t} = \mathbb{I}[t \ge t_c], \qquad y'_{i,t} = \mathrm{where}\left(g^{\mathrm{in}}_{i,t},\ W_0 h_{i,t} + \Delta W_{\mathrm{skill}} h_{i,t},\ W_0 h_{i,t}\right). \tag{23}
$$

Bitwise conditional selection avoids 0.0 · ∆*W*_skill *h* signed-zero or FMA drift, guaranteeing 0.000 ULP first-turn `<think>` invariance ($g_{i,t}$<sup>in</sup> = 0) under matched GEMM shapes (Table 16B). On rejection after *K*ₘ proposals, rollback truncates to *t*′ = *b*ₘ + *K*ₘ, discarding any rejected mid-block `</think>` (*j* > *K*ₘ) while latching *s*_{i,t′+1} = 1 if the correction token is `</think>`, verified across all 25,340 TLA+ states (Table 15). Conditioned on the committed prefix, $g_{i,t}$<sup>in</sup> fixes $W_s$(*t* + 1) and preserves TV = 0 relative to $W_s$ (Proposition 1) while reusing `M1` + `M2` parameters unchanged. Trained via Answer-Only GRPO [27] on frozen `<think>` prefixes disjoint from all 58 IFBench rules [23] and 17 Clover suites, `M3` passed 5/5 safety invariants on the 80-prompt held-out gate (320 trials; Table 15), cut constraint violations from 38.75% to 24.38%, and preserved frozen-draft renewal (4.29 → 4.40 kept/rd, 95% CI [−0.09, +0.32]), but lifted held-out strict compliance by +1.25 pp (49.38% → 50.62%) versus our prespecified +8.00 pp promotion threshold. Table 17 archives the complete SFT/renewal history (Panel A), 80-prompt gate (Panel B), and exploratory 2 × 2 target-by-decoding matrix (Panel C; finite-sample differences between AR and exact Overtone cells at fixed $W_s$ reflect *T* = 0.6 sampling variability rather than drafting drift).

**Table 15:** Phase-gated target adaptation (`M3`) invariants and held-out validation gate on Qwen4 (full diagnostics and exploratory 2 × 2 matrix in Appendix F).

| Invariant or Held-Out Validation Metric | Measured Outcome |
|---|---|
| Pre-gate reasoning drift (*g*^in_t = 0) | 0.000 ULP |
| Rollback latch model check (TLA+) | 25,340 states, 0 err., 5/5 mutants |
| Parent writes / STEM no-op (*n*=32) | 0 B / 100.0% (*n*=32, ∆= 0.00 pp) |
| Frozen `M1`+`M2` live progress | 4.29 → 4.40 kept/rd (0 retrain) |
| Held-out IF violations (*n*=80) | 38.75% → 24.38% |
| Held-out IF strict pass (*W*₀ → *W*ₛ) | 49.38% → 50.62% (+1.25 pp) |
| Prespecified +8.00 pp promotion gate | Miss (< +8.00 pp; exploratory) |

**Table 16:** IFBench prefix splicing and gated skill adaptation.

**A. Paired IFBench 2 × 2 reasoning-vs-answer prefix-splicing factorial, n = 300, Qwen4**

| Reasoning Source | Answer Policy | Mean Reasoning Tokens | IFBench Strict (%) | IFBench Loose (%) | Loose-Pass / Strict-Fail |
|---|---|---|---|---|---|
| Base | Base | 6,610 | 42.33 | 51.00 | 26 |
| Base | Old LoRA | 6,610 | 41.00 | 50.00 | 27 |
| Old LoRA | Base | 5,806 | 40.67 | 51.00 | 31 |
| Old LoRA | Old LoRA | 5,806 | 38.33 | 48.33 | 30 |

All four cells share identical re-prefilled *T* = 0.6 continuation decoding. The total diagonal contrast of −4.00 pp (McNemar discordant pairs 30:18, *p* = 0.111) decomposes algebraically into a reasoning main effect of −2.17 pp (54.2%) (CoT compressed from 6,610 to 5,806 tokens) and an answer main effect of −1.83 pp (45.8%).

**B. Post-reasoning Hard Input Gate *g*_t (*g*^in_t = I[*t* ≥ *t*_c]) & Answer-Only Strict-GRPO**

| Backbone | Max. reasoning difference | Strict (%) | Loose (%) | ∆Reasoning Tokens | No-op KL | Rank | β_noop |
|---|---|---|---|---|---|---|---|
| Qwen3.6 | 0.000 | 65.62 | 73.44 | +0 | 0.0015 | 16 | 1.50 |
| Qwen4 | 0.000 | 62.50 | 79.69 | +0 | 0.0134 | 16 | 1.50 |

Part B reports cleanroom held-out validation gate metrics (*n* = 64 constrained, *n* = 24 unconstrained no-op; Qwen3.6 strict 62.50% → 65.62%, Qwen4 strict 56.25% → 62.50%, loose 76.56% → 79.69%, 0 B *W*_base mutated).

**Table 17:** Qwen4 Skill-LoRA data efficiency, Overtone training and orthogonal composition.

**A. Skill-LoRA data efficiency and two-stage OVERTONE training**

| SFT run | Rows | Steps | Response tokens | Validation CE | Pillar A | Pillars CD |
|---|---|---|---|---|---|---|
| Stratified 1K Coreset (17/17 Cleanroom) | 1,008 | 252 | 2.77M | 0.2503 → 0.1930 | 0.2648 | 0.1082 |
| Matched-Epoch 2K SFT | 2,114 | 529 | 2.14M | 0.2519 → 0.1839 | 0.2647 | 0.1000 |
| Matched-Epoch 4K SFT | 4,854 | 1,214 | 4.86M | 0.2519 → 0.1796 | 0.2621 | 0.0959 |

The coreset passed 17/17 cleanroom checks. The matched-epoch runs predate these checks. Relative to 4K it used 79.2% fewer steps and 43.0% fewer tokens. Validation CE fell 22.9% (Pillar A: verifiable formatting; Pillars CD: logic, code & tools). Offline Stage 2 progress (± SE, 40,079 filtered from 47,192 source rollouts) from baseline to GRU on validation (*n* = 320 prompt clusters) 5.189 → 7.220 ± 0.210 (∆= +2.031, *z* = +23.32) and holdout (*n* = 64 prompt clusters) 4.718 → 5.996 ± 0.240 (∆= +1.278, *z* = +12.50).

| Training paradigm | Disk rollouts | Stage 1 kept/blk (step 0 → end) | Stage 2 coupled GRU (*B*=16) kept/blk |
|---|---|---|---|
| Qwen4 + Overtone (Offline 2-Stage) | 47,192 | 4.537 → 5.165 | 7.220 |
| Qwen4 + Overtone (Prompt-Only 2-Stage) | 0 GB | 1.006 → 5.512 | 7.138 |

**B. Step-2 post-reasoning IF-domain GRPO & held-out validation gate (n=80 IF, n=32 STEM)**

| Effective steps | On-policy / contrastive | Frontier strict pass (%) | Val strict (%) *W*₀ → *W*ₛ (∆) | Wrapper error / violation rate (%) | Safety invariants | Reasoning ∆ / STEM drop / writes | Pre-registered +8.00 pp gate |
|---|---|---|---|---|---|---|---|
| 140 | 119 (85.0%) / 21 (15.0%) | 17.50 → 63.12 | 49.38 → 50.62 (+1.25 pp) | 5.00 → 2.50; 38.75 → 24.38 | 5/5 | 0.000 / 0.00 pp / 0 B | Miss (exploratory) |

**C. Post-hoc exploratory 2 × 2 orthogonal composition matrix on Qwen4**

| 2 × 2 Cell | Target / Draft Configuration | IFBench (*n*=300, strict / loose) | GPQA-D (*n*=198) | Paired ∆IFBench | Trunc. % | Kept/rd |
|---|---|---|---|---|---|---|
| (No Draft, No LoRA) | Qwen4 Native AR (*W*₀) | 42.33 / 51.33 | 86.36 | – | 2.33 / 4.55 | – |
| (+Overtone, No LoRA) | Step-1 lossless on *W*₀ (TV = 0) | 45.33 / 52.67 | 85.86 | +3.00 pp (*p* = 0.272) | 2.33 / 4.04 | 4.29 |
| (No Draft, +IF-Domain LoRA) | Post-reasoning Hard-Gated *W*ₛ | 43.67 / 52.33 | 86.36 | +1.33 pp (*p* = 0.683) | 3.33 / 5.56 | – |
| (+Overtone, +IF-Domain LoRA) | Zero-retrain orthogonal composition (TV = 0 w.r.t. *W*ₛ) | 49.00 / 55.67 | 84.34 | +6.67 pp (*p* = 0.015) | 3.00 / 6.57 | 4.40 |

Panel C reports strict / loose IFBench, paired strict changes relative to *W*₀ AR and IFBench / GPQA-D truncation. Strict IFBench effects in pp are +2.50 for LoRA, +4.17 for Overtone and +2.33 for their interaction.
