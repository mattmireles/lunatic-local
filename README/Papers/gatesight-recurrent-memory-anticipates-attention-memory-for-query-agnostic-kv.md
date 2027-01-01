# GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs

> **Paper metadata**
>
> - **Authors:** Junjie Li, Jiong Lou, Jie Li
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-10-10; revision 2026-12-02
> - **Identifier:** arXiv:2610.14754v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2610.14754v2)
> - **Ingest source:** `README/Papers/pdfs/gatesight-recurrent-memory-anticipates-attention-memory-for-query-agnostic-kv-eviction-in-hybrid-llm.pdf` ([PDF](https://arxiv.org/pdf/2610.14754))
> - **Source SHA-256:** `27726a52e193b84bf9939c8479e4af076113ce5bbcc93b57447d1d095236659e`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [AnchorKV: Lossless Key-Value Cache Reconstruction from Layer-Sparse Residual Anchors](./anchorkv-lossless-key-value-cache-reconstruction-from-layer-sparse-residual-anchors.md) — Compare recovery requirements after eviction across different attention windows.
- **Papers:** [Spool: Low-Latency Streaming Inference for Hybrid Vision-Language Models](./spool-low-latency-streaming-inference-for-hybrid-vision-language-models.md) — cites this paper (arXiv:2610.14754)

---

# GATESIGHT: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs

Junjie Li, Jiong Lou, Jie Li — Shanghai Jiao Tong University

## Abstract

While hybrid language models improve efficiency by replacing most attention layers with fixed-state Gated DeltaNet (GDN) blocks, their remaining attention key–value (KV) cache still grows linearly, bottlenecking long-context serving. Evicting unimportant KV entries mitigates this bottleneck, yet shared-prefix reuse and long-chain reasoning require estimating importance before future queries or reasoning steps arrive. Designed for full-attention models, existing query-agnostic methods score attention layers in isolation and overlook recurrent GDN signals: training-free heuristics lose semantic salience, while prompt-reconstruction methods incur high overhead and underweight reasoning context. Analyzing leave-one-out continuation utility, we find that recurrent memory anticipates attention needs: native GDN write, decay, and value-norm signals nonlinearly predict future KV utility without positional features. We propose GATESIGHT, which scores KV entries in linear time solely from preceding GDN signals via lightweight, position-free MLPs trained once on generic text. Across 27B and 125B Qwen3.8 hybrids on 262K prefill and 32K reasoning benchmarks, GATESIGHT retains up to 98.8% of full-cache semantic accuracy at a 10% budget, outperforms reconstruction baselines by 6.7–21.8 points on multi-turn QA and math reasoning (reaching 90.6% on AIME24/25), and boosts 260K decoding throughput by 5.2×–12.2× at under 1.4% scoring latency.

## 1 Introduction

Extending the context length of large language models (LLMs) is critical for long-document comprehension (Hsieh et al., 2024), shared-context interaction (Li et al., 2025), and extended chain-of-thought reasoning (Cai et al., 2025a), yet key–value (KV) caches grow linearly with sequence length and bottleneck serving (Kwon et al., 2023). Recent hybrid LLMs alleviate much of this cost by replacing most attention layers with Gated DeltaNet (GDN) blocks or variants that compress history into fixed-size matrix states (Yang et al., 2025; Qiu et al., 2026; Kimi Team et al., 2025; Gu et al., 2025; Merrill et al., 2026), while retaining a minority of attention layers whose KV cache still scales linearly. In Qwen3.8-27B (Qwen Team, 2026a), all 48 GDN states occupy a fixed 144 MB in FP32, whereas the BF16 KV cache of the 16 full-attention layers consumes 16 GB at 256K tokens (114× all GDN states) and 64 GB at 1M, capping a 141 GB H200 GPU at four concurrent 260K requests.

Figure 1: Query-agnostic KV eviction paradigms in hybrid LLMs (framed cell: the entry a later query needs). **(a)** Heuristics read only attention keys or the prompt tail. **(b)** Reconstruction supervises prompt self-copying with an extra scoring pass or a wide MLP. **(c)** GATESIGHT predicts future utility $\hat{U}$ from native GDN signals.

KV eviction mitigates this bottleneck by pruning low-importance entries; whereas standard policies rely on observed query attention (Zhang et al., 2023; Liu et al., 2023), shared-prefix reuse (Li et al., 2025; Kim et al., 2025) and long-chain reasoning (Cai et al., 2025a) require query-agnostic scoring before future queries or reasoning steps arrive. Applying full-attention rules to each hybrid attention layer in isolation creates an architectural mismatch (Figure 1a,b): GDN blocks already absorb local context into recurrent states while emitting rich write and decay dynamics across depth, leaving the few attention layers to retrieve exact long-range entities and premises. Blind to this division of labor and preceding GDN signals, training-free heuristics probe only short prompt tails (Li et al., 2024) or static intra-layer Q/K statistics (Devoto et al., 2024; Park et al., 2025; Mao et al., 2026), losing semantic salience under tight budgets. Meanwhile, prompt-reconstruction methods supervise verbatim self-copying via a costly second pass in KVzip (Kim et al., 2025)—inapplicable to online decoding—or its hidden-state MLP distillation KVzap (Jégou and Jeblick, 2026), incurring high scoring overhead while misallocating scarce KV budget to literal repetition rather than continuation context where fixed-size GDN states are lossy.

We instead ask whether a hybrid model's recurrent memory already anticipates which KV entries its attention memory will later need (Figure 1c). Our central hypothesis is that as preceding GDN layers process the shared residual stream, they modulate write gates, decay gates, and write magnitudes when salient entities, premises, or state transitions arrive, flagging the exact tokens full attention must later retrieve once fixed-size states suffer interference. Measuring exact per-entry KV leave-one-out (LOO) output perturbations over query-free continuations on Qwen3.8-27B establishes three findings (§3): (1) GDN head half-lives span orders of magnitude and remain anchored by learned parameters across documents (§3.1); (2) native prefill write, decay, and value-norm signals anticipate future KV utility across domains and lengths, with slow-head writes more than doubling correlation over all-head averaging (§3.2); and (3) this signal reduces neither to a single oracle head nor to positional bias, but is instead distributed across the preceding GDN layers and nonlinear in the high-utility tail (§3.3).

Guided by these three findings, we propose GATESIGHT, a query-agnostic KV eviction framework driven by cross-memory GDN signals (§4). GATESIGHT trains lightweight, position-free per-head MLPs once on 1K-token generic excerpts against self-supervised LOO continuation utility, scoring entries in $O(n)$ time solely from preceding GDN signals without materializing attention matrices (§4.1). It pairs these scores with hyperparameter-free bounded gate-proportional layer budgets derived from offline attention output gates (§4.2), enforcing a minimum per-layer floor while keeping per-layer head counts uniform for kernel-free page reclamation in vLLM PagedAttention (Kwon et al., 2023) (§4.3).

Evaluated on dense-GQA Qwen3.8-27B and 125B sparse-MoE Qwen3.8-Flash-Next[^1] across 262K prefill suites (SCBench, SQuAD, GSM8K) and on 32K reasoning decoding (AIME24/25), GATESIGHT consistently outperforms heuristics, KVzap, and two-pass KVzip: it retains 96.1%–98.8% of FullKV accuracy on SCBench semantic tasks at $p = 0.1$, improves QA and math means by 6.7–21.8 points over reconstruction baselines, and reaches 90.6% on AIME24/25 (+10.0 over KVzap at a 2K cap), while scoring 256K tokens in 0.200–0.254 s and boosting 260K H200 throughput by 5.2×–12.2×. Our contributions are:

- We show that under parameter-anchored head timescales, native prefill GDN signals nonlinearly anticipate LOO continuation utility without positional bias (§3).
- We propose GATESIGHT, which pairs position-free per-head GDN utility MLPs with bounded gate-proportional layer budgets aligned to PagedAttention block tables (§4).
- We demonstrate across 27B and 125B hybrids that GATESIGHT outperforms heuristics and two-pass or distilled reconstruction baselines in accuracy, scoring latency, and decoding throughput (§5).

## 2 Preliminaries and Utility Formulation

**Hybrid GDN–Attention Architecture and Native Signals.** Qwen3.8-27B interleaves 48 GDN layers (3:1) with $L_{\mathrm{att}} = 16$ full-attention layers across 64 layers (Qwen Team, 2026a), while sparse-MoE Qwen3.8-Flash-Next pairs 36 GDN with $L_{\mathrm{att}} = 12$ sparse-attention layers across 48 layers (Appendix J). Each attention layer applies a sigmoid output gate before its output projection (Qiu et al., 2025, 2026). Each GDN layer maintains 48 matrix states $S_t \in \mathbb{R}^{128\times 128}$ (three value heads per key head), updated per value head via the gated delta rule (Schlag et al., 2021; Yang et al., 2024, 2025) as follows:

$$S_t = \alpha_t (I - \beta_t k_t k_t^\top) S_{t-1} + \beta_t k_t v_t^\top, \tag{1}$$

with $\alpha_t = \exp(g_t)$, write gate $\beta_t \in (0, 1)$, log-decay $g_t \le 0$, unit-norm key $k_t \in \mathbb{R}^{128}$ ($\|k_t\| = 1$, $\ell_2$ norm), and value $v_t \in \mathbb{R}^{128}$. Because prefill already materializes $\beta_t$, $g_t$, and $v_t$ while $\|k_t\| = 1$ fixes key scale, extracting $(\beta_t, g_t, \|v_t\|)$ requires only a lightweight vector norm with no extra model forward pass.

**KV Cache and Two-Axis Eviction.** Each full-attention layer $\ell$ of Qwen3.8-27B uses grouped-query attention (Ainslie et al., 2023) with $H_q = 24$ query heads and $H_{\mathrm{kv}} = 4$ KV heads ($d = 256$; 4 KiB/token per layer, 64 KiB/token model-wide in BF16), storing $C_{\ell,h} = \{(k_{\ell,h,i}, v_{\ell,h,i})\}_{i=1}^{n}$. Evicting $(k_{\ell,h,i}, v_{\ell,h,i})$ removes position $i$ from all six query heads in group $Q(h)$ while leaving GDN states intact. Given kept fraction $p$ and protected prefix $n_{\mathrm{prot}} \le 256$, prefill eviction selects $I_{\ell,h} \subseteq \{n_{\mathrm{prot}} + 1, \ldots, n\}$ under $\sum_{\ell,h} |I_{\ell,h}| \le B = L_{\mathrm{att}} H_{\mathrm{kv}} \operatorname{round}(p(n - n_{\mathrm{prot}}))$; online decoding periodically enforces a fixed cap (§5.4), decomposing both regimes into two complementary axes: within-layer entry selection (§4.1) and cross-layer budget allocation (§4.2).

**Query-Free Continuation Utility.** To define offline entry importance before user queries arrive (never computed at serving time), we sample $M = 4$ self-continuations of up to 128 tokens (steps indexed by $t \in T$), providing a self-supervised proxy for discourse and reasoning retrieval rather than verbatim copying (§5). Fixing $(\ell, h)$ (subscripts omitted) and holding continuation queries and remaining entries fixed, deleting entry $i$ shifts the ungated projected output of the attention layer at each continuation step $t \in T$, which we obtain in closed form:

$$\Delta r(t, i) = \sum_{j \in Q(h)} \frac{a_j(t, i)}{1 - a_j(t, i)} W_O^{(j)} \bigl(v_i - o_j(t)\bigr), \qquad U(i) = \max_{t \in T} \|\Delta r(t, i)\|, \tag{2}$$

where $a_j(t, i)$ is the attention weight, $o_j(t)$ the head output, $W_O^{(j)}(v_i - o_j(t))$ discounts high-attention entries near $o_j(t)$, and $\max_{t \in T}$ retains sparse retrieval peaks. Omitting the output gate preserves within-head rankings ($\rho = 0.995$; Appendix D) and enables single-pass evaluation matching explicit deletion within $1.4 \times 10^{-5}$; as a first-order proxy, $U(i)$ matches multi-entry Shapley selection (Shapley, 1953) under joint eviction (Appendix B).

Figure 2: GDN timescales and cross-memory correlation on Qwen3.8-27B. **(a)** Head half-lives per GDN layer (line: median; bands: 25–75th and 10–90th percentiles; dots: slow heads, $\ge 10^3$ tokens). **(b)** Spearman $\rho$ between native signals and future utility $U$ per attention layer (band: range over the nine domains).

## 3 Motivating Analysis: Recurrent Memory Anticipates Attention

To test whether recurrent memory anticipates attention needs, we instrument Qwen3.8-27B across 2,428 documents (750–1,250 tokens) from nine Nemotron subsets (NVIDIA, 2025b) spanning web text, QA, math, and code (Appendix C), recording prefill GDN signals $(\beta, g, \|v\|)$ alongside the offline utility $U(i)$ of every KV entry across all 16 attention layers ($\ell \in \{3, 7, \ldots, 63\}$; Figure 2, Table 1).

### 3.1 Observation 1: GDN Head Timescales Are Structured and Parameter-Anchored

GDN heads form a multi-timescale hierarchy anchored by model parameters rather than input text. Measuring each head's retention horizon by its document-mean half-life $\ln 2 / (-\bar{g})$ ($\bar{g} < 0$), every GDN layer spans fast ($< 5$ tokens) through slow ($\ge 10^3$ tokens) heads around a 24-token median (Figure 2a). Across random pairs of 240 documents, half-life rankings over all 2,304 value heads agree at Spearman $\rho = 0.990$–$0.997$ (10th–90th percentiles), and the zero-input decay parameters of the checkpoint alone predict empirical half-lives at $\rho = 0.942$ (Figure 6; Appendix C). Single-step write magnitude $\beta\|v\|$ ($= \|\beta k v^\top\|_F$ under $\|k\| = 1$) is similarly structured: head identity explains 71.7% of the variance in $\log(\beta\|v\|)$ versus 10.2% for token identity, and slow heads write far more selectively than fast heads (within-layer $\rho = -0.66$ between half-life and mean $\beta\|v\|$), allowing a learned estimator to assign fixed weights to individual heads, independent of the document being processed.

| Predictor | $\rho$ ($\uparrow$) | Ov@10 | Cov@10 |
|---|---|---|---|
| *Untrained signals* | | | |
| Random | +0.000 | 10.0 | 19.0 |
| Age (older first) | +0.071 | 19.2 | 31.2 |
| Slow-head $\beta\|v\|$ | +0.229 | 18.2 | 30.6 |
| Single-head oracle$^*$ | +0.232 | 22.6 | 36.0 |
| *Learned predictors (LOCO)* | | | |
| Age MLP (3 feat.) | +0.149 | 17.9 | 29.6 |
| Ridge (864 GDN) | **+0.527** | 36.4 | 52.6 |
| GATESIGHT MLP (864 GDN) | +0.523 | **38.1** | **54.6** |

Table 1: Predicting utility $U$ on Qwen3.8-27B (2,428 documents, 16 attention layers). $\rho$: Spearman; Ov@10/Cov@10: top-10% index overlap and utility-mass coverage (%); $^*$: selected in-sample. In all tables, **bold** marks the best result and shading marks ours.

### 3.2 Observation 2: Native GDN Write and Decay Signals Anticipate Future KV Utility

Averaged over up to six preceding GDN layers (§4.1), every native signal ($\beta$, $-g$, $\|v\|$, $\beta\|v\|$) correlates positively with $U$ across all nine domains (Appendix C). Restricting window-averaged $\beta\|v\|$ to slow heads (from the 293 global heads with median half-life $\ge 10^3$ tokens) more than doubles mean correlation over all-head $\beta\|v\|$ (+0.10 → +0.23), sustaining $\rho = +0.19$–$+0.33$ from $\ell = 11$ onward once recurrent context accumulates. Decay magnitude $-g$ likewise correlates positively across all 16 layers ($\rho = +0.06$–$+0.19$; Figure 2b), showing that high-utility KV entries arrive where GDN heads clear prior state and write salient updates. This fixed slow-head set transfers zero-shot to 2K–8K documents and RULER-8K (Hsieh et al., 2024) ($\rho = +0.30$–$+0.34$; Table 7).

### 3.3 Observation 3: Cross-Memory Signal Is Distributed, Distinct, and Tail-Nonlinear

Individual signals and single heads remain too weak for tight budgets: across the up to $6 \times 48 = 288$ (GDN layer, head) cells in the preceding window (144 at $\ell = 3$), 40%–70% exceed $|\rho| > 0.1$ for $\beta\|v\|$ yet none exceeds 0.39, and the top layers shift with depth (Figures 8–9). Untrained signals thus recover at most 19.2% of true top-10% entries (Ov@10), and even an in-sample single-head oracle reaches only 22.6% (Table 1; Table 5).

Concatenating $(\beta, g, \|v\|)$ across this window (§4.1) under 9-subset leave-one-corpus-out (LOCO) evaluation establishes two further properties (Table 1; Appendix C). First, predictive power comes from cross-memory GDN dynamics rather than positional shortcuts or generic MLP capacity: the position-free GDN MLP reaches 38.1% Ov@10 and captures 54.6% of oracle top-10% utility mass (Cov@10; 64.0% Cov@20 under heavy-tailed $U$), versus 17.9% and 29.6% for a matched MLP on three position/age features alone (+20.2 Ov@10), and beats matched position-free MLPs on TriAttention (28.8% Ov@10, $\rho = 0.389$) or KeyDiff (18.1%, $\rho = 0.213$) in 240-document LOCO (38.2% Ov@10, $\rho = 0.516$; Table 6). Second, despite similar global $\rho$ to ridge regression (+0.523 vs. +0.527), the nonlinear MLP outperforms ridge in every attention layer (38.1% vs. 36.4% Ov@10; 54.6% vs. 52.6% Cov@10; Figure 10), better resolving the high-utility tail governing tight budgets.

## 4 GATESIGHT: Native Gate-Guided KV Eviction

GATESIGHT (Figure 3) co-designs query-agnostic eviction around native signal complementarity and serving-engine alignment. On the modeling side, GDN signals vary richly across tokens to rank within-layer utility (§4.1), whereas attention output gates span over 20× across layers to set cross-layer budgets (§4.2); on the systems side, pairing head-specific rankings with head-uniform layer counts $K_\ell$ packs retained caches into contiguous PagedAttention pages without head padding (§4.3).

### 4.1 Within-Layer Utility Estimator

For attention layer $\ell$ and KV head $h$, GATESIGHT scores entry $i \in \{1, \ldots, n\}$ from all $H_g = 48$ GDN value heads across a local window $W(\ell)$ of up to six preceding GDN layers, with zero positional features:

$$x_i^{(\ell)} = \left\{ \beta_{i,m}^{(j)}, g_{i,m}^{(j)}, \|v_{i,m}^{(j)}\| \right\}_{j \in W(\ell),\, m \le H_g}. \tag{3}$$

On both backbones, $d_\ell = 432$ at the first attention layer ($|W(\ell)| = 3$) and $d_\ell = 864$ thereafter ($|W(\ell)| = 6$). After training-set standardization, an independent $d_\ell \to 64 \to 1$ GELU–sigmoid MLP $f_\theta^{(\ell,h)}$ per $(\ell, h)$ predicts $\hat{U}_i^{(\ell,h)} = f_\theta^{(\ell,h)}(x_i^{(\ell)}) \in (0, 1)$ in $O(n)$ time without attention matrices, totaling 3.4M parameters across 64 MLPs on Qwen3.8-27B and 1.3M across 24 MLPs on Flash-Next. Even when the best single GDN layer precedes $W(\ell)$, the best in-window layer trails by $< 0.07$ in $\rho$ (Figure 8), and sweeping 3–12 layers confirms $|W(\ell)| = 6$ as the accuracy–size knee (Table 14; Appendix G).

Figure 3: GATESIGHT overview. **(1)** Prefill emits native GDN signals $(\beta, g, \|v\|)$. **(2)** Position-free MLPs estimate per-head utility $\hat{U}_i^{(\ell,h)}$. **(3)** Offline output-gate means $w_\ell$ set bounded layer budgets $K_\ell$. **(4)** Kept entries pack into leading vLLM pages ($q$: later tokens); freed pages return to the block pool.

**Self-Supervised Training and Length Scaling.** Each $f_\theta^{(\ell,h)}$ is trained with binary cross-entropy against $U_i^{(\ell,h)}$ (Eq. 2, max-normalized over $i$ per document and KV head) at 500 random positions per document across the 2,428 Nemotron 1K documents (AdamW, lr $= 2 \times 10^{-3}$, 12 epochs; Appendix I), using no queries or task labels. Reading purely local recurrent updates under parameter-anchored timescales (§3.1), the unchanged estimator transfers to unseen 2K–8K documents ($\rho = 0.56$–$0.58$) and RULER-8K ($\rho = 0.39$; Table 7), as well as 262K prefill and 32K decoding (§5).

### 4.2 Cross-Layer Allocation from Output Gates

Summing all $H_q = 24$ query-head outputs into the residual stream scales each layer's effective throughput by the offline query-head gate mean $w_\ell = \frac{1}{H_q} \sum_{j=1}^{H_q} E[\sigma(z_{\ell,j})]$ over calibration prefill logits $z_{\ell,j}$. Across layers, $w_\ell$ spans 0.022–0.459 (21.2×) on Qwen3.8-27B and 0.177–0.418 (2.4×) on Flash-Next (Appendix D); zeroing shallow layers 3, 7, and 11 leaves RULER-8K at 96.2%, whereas also zeroing layer 23 collapses it to 39.1%. Given kept fraction $p$ and allocatable budget $B$ (§2), GATESIGHT sets per-layer per-head counts $K_\ell$ via bounded gate-proportional allocation:

$$K_\ell - n_{\mathrm{prot}} = \operatorname{clip}(\lambda w_\ell, k_{\min}, n - n_{\mathrm{prot}}), \tag{4}$$

solving for $\lambda$ (largest-remainder rounding; Appendix I) so $H_{\mathrm{kv}} \sum_\ell (K_\ell - n_{\mathrm{prot}}) = B$ with floor $k_{\min} = 4$ and no temperature hyperparameter, guaranteeing a per-layer floor absent from global top-$B$ selection in KVzip (Kim et al., 2025) and KVzap (Jégou and Jeblick, 2026) while preserving the shared per-layer block tables of the serving engine (Appendix D).

### 4.3 Inference-Engine Compaction: Dense, Sparse, and Decoding

**Dense-GQA Prefill.** Implemented as a drop-in vLLM 0.28 (Kwon et al., 2023) plugin with no custom CUDA kernels, GATESIGHT retains $n_{\mathrm{prot}}$ plus the top-$(K_\ell - n_{\mathrm{prot}})$ post-RoPE entries per KV head at prefill end, packs all $K_\ell$ entries in sequence order into leading pages, and returns freed tail blocks to the pool while preserving GDN states for multi-turn reuse.

**Sparse-QSA Prefill.** On Flash-Next, QSA (Qiu et al., 2026) indexes native 4-token blocks shared by both KV heads; GATESIGHT pools scores via a two-head max and 4-token block average, rounds $K_\ell$ to multiples of four, and copies retained KV blocks alongside compressed-key summaries, reclaiming $(1 - p)$ of pages and shrinking QSA indexer scans from $n/4$ to $pn/4$ blocks (details in Appendix J).

**Online Decoding.** Because $\hat{U}_t^{(\ell,h)}$ is static once token $t$ is emitted, decoding buffers only the latest 128-step $(\beta_t, g_t, \|v_t\|)$ chunk for batched scoring and keeps one scalar score per retained entry at periodic compaction, while unpruned GDN states preserve full recurrent history (§5.4).

## 5 Experiments

### 5.1 Experimental Setup

**Models and Benchmarks.** Using the Nemotron-trained estimators of §4.1, we evaluate dense-GQA Qwen3.8-27B (§2) and 125B sparse-MoE Qwen3.8-Flash-Next (Qiu et al., 2026) (6B active, FP8, 12 QSA layers; Appendix J). For prefill eviction ($p \in \{0.9, \ldots, 0.1\}$), we evaluate 12-task SCBench (Li et al., 2025) up to 262K tokens (official metrics with two uniform parser fixes; Appendix A), split into 7 semantic comprehension and 5 verbatim lookup tasks, alongside multi-turn SQuAD v1.1 (Rajpurkar et al., 2016) (100 passages, 800 QAs) and zero-shot CoT GSM8K (Cobbe et al., 2021) (100 setup prefixes $\ge 72$ tokens compressed prior to the question) adapted from KVzip (Kim et al., 2025), plus RULER-4096 (Hsieh et al., 2024) in Appendix F. For online decoding eviction, we evaluate all 60 AIME24/25 problems on Qwen3.8-27B (Flash-Next QSA natively caps attention at 2,048 tokens), compacting 32K \<think\> trajectories ($T = 0.6$, top-$p = 0.95$, 2K answer reserve) every 128 steps to a mean per-head cap of 4,096, 3,072, or 2,048 cached entries (Cai et al., 2025a; Mao et al., 2026).

**Baselines.** We compare against training-free heuristics—SnapKV (Li et al., 2024) (32-token tail), TriAttention (Mao et al., 2026), KeyDiff (Park et al., 2025), and StreamingLLM (Xiao et al., 2024) (decoding)—and reconstruction baselines: two-pass KVzip (Kim et al., 2025) and single-pass KVzap (Jégou and Jeblick, 2026), trained on the same 2,428 Nemotron documents against $\log \mathrm{KVzip}_+$ (52.5M params, validation $R^2 = 0.784$ on 27B; 15.7M on Flash-Next). All prefill methods run in our shared vLLM fork_session engine with verified physical page release under paper-faithful layer budgets (flat for heuristics, global top-$B$ for KVzip and KVzap, and bounded gate-proportional allocation for GATESIGHT; Appendices A and I).

### 5.2 Prefill: Continuation vs. Reconstruction

Figure 4 plots nine-budget prefill trajectories across both hybrids (Appendix E), comparing GATESIGHT against heuristic and prompt-reconstruction baselines.

Figure 4: Prefill eviction accuracy (%) vs. kept fraction $p$ on Qwen3.8-27B (top) and Qwen3.8-Flash-Next (bottom). Dashed: FullKV; shaded: $p \le 0.2$.

**Comprehension, QA, and Reasoning.** Across all comprehension, QA, and reasoning suites, GATESIGHT outperforms every heuristic, KVzap, and two-pass KVzip, with widest margins at $p \le 0.3$ and under sparse QSA. On 262K SCBench Semantic (7 tasks; Figure 4a,e), GATESIGHT tracks FullKV down to $p = 0.1$, retaining 96.1% on 27B (44.6% vs. 46.4%) and 98.8% on Flash-Next (47.8% vs. 48.4%), whereas KVzap and KVzip drop to 33.9%/29.5% on 27B and 23.1%/24.5% on Flash-Next (up to +55.6 points on summary_with_needles). On SQuAD v1.1 (Figure 4c,g), GATESIGHT attains an 88.9% mean on 27B versus 82.2% (KVzap) and 81.2% (KVzip; 54.4% vs. 18.5% and 18.0% at $p = 0.1$), and 73.4% on Flash-Next versus 52.8% and 51.6% (+20.6 and +21.8 points), where reconstruction degrades sharply by $p = 0.5$. On GSM8K (Figure 4d,h), GATESIGHT reaches 82.3% on 27B versus 72.1% and 72.0% (43.0% vs. 6.0% and 5.0% at $p = 0.1$), and 56.6% on Flash-Next versus 38.3% and 41.8% (+18.2 and +14.8 points; +39.0 and +35.0 at $p = 0.5$, before $p \le 0.2$ leaves only 2–5 four-token blocks on $\sim 100$-token setups).

**Verbatim Lookup and Tight-Budget Collapse.** On the five verbatim tasks of SCBench (Figure 4b,f), KVzip and KVzap lead at moderate budgets by supervising literal self-copying (86.1% and 82.8% vs. 73.4% at $p = 0.5$ on 27B), lifting 27B 12-task means to 56.2% and 55.2% versus 53.9% for GATESIGHT, whereas on Flash-Next GATESIGHT surpasses KVzap overall (49.5% vs. 47.8%); retraining matched GDN MLPs on reconstruction attention instead of continuation utility recovers part of this verbatim gap on mixed code–key retrieval but not on random-UUID lookup (Table 13, Appendix G). At $p = 0.1$, however, both native reconstruction baselines drop sharply even on verbatim lookup: on 27B and Flash-Next, GATESIGHT matches or beats KVzap on 11/12 SCBench tasks (+9.9 and +16.9 overall; +8.9 and +5.8 verbatim) and KVzip on 10/12 (+9.2 and +15.3 overall). RULER-4096 follows the same pattern (Appendix F), with GATESIGHT ranking first on 27B (92.3% vs. 88.6% KVzap and 83.4% KVzip; +37.7 and +47.1 at $p = 0.1$) and surpassing both reconstruction baselines on Flash-Next (79.4% vs. 62.4% and 74.0%, and within 0.5 points of KeyDiff).

### 5.3 Efficiency, Allocation, and 260K Serving

**Scoring Efficiency.** Across the three 27B prefill suites (Figure 5a; Appendices G–H), GATESIGHT leads the Pareto frontier at a 75.0% mean (+5.2 over KVzap and KVzip at 69.8%). In post-prefill scorer latency (unfused hook overhead in Appendix H), GATESIGHT scores 256K tokens in 0.254 s on 27B (0.55% of 46.3 s prefill)—4.2× faster than KVzap (1.073 s, 15.3× larger) and 390× faster than KVzip (99.2 s)—and 0.200 s on Flash-Next (1.4% of 13.9 s prefill, vs. 0.247 s and 52.8 s).

Figure 5: Scoring latency and decoding throughput. **(a)** Mean accuracy over SCBench, SQuAD, and GSM8K vs. 256K scorer latency on Qwen3.8-27B (line: Pareto frontier). **(b)** 260K H200 decoding throughput at $p = 1.0$, $0.7$ (27B) or $0.9$ (Flash-Next), and $0.1$.

| Benchmark | Flat | Gate-Prop. | $\Delta$ |
|---|---|---|---|
| 27B SCBench-3 | 53.7 | **60.6** | +6.9 |
| 27B SQuAD v1.1 | 85.9 | **88.9** | +2.9 |
| 27B GSM8K | 78.2 | **82.3** | +4.1 |
| 27B AIME24/25 | 84.4 | **90.6** | +6.1 |
| Flash-Next SQuAD | 69.5 | **73.4** | +3.8 |
| Flash-Next GSM8K | 49.9 | **56.6** | +6.7 |

Table 2: Budget-mean accuracy (%) under flat vs. gate-proportional allocation with fixed GATESIGHT scores ($\Delta$: gain before rounding; details in Table 12).

**Layer Allocation.** With GATESIGHT scores fixed (Tables 2, 12), uniform flat budgets beat all flat heuristics plus native KVzap/KVzip on SQuAD and GSM8K (46.2% vs. 24.0% TriAttention and 18.5% KVzap on 27B SQuAD at $p = 0.1$) and 2K AIME (81.7% vs. 71.7% and 76.7%), so gains do not hinge on gate budgets, while gate allocation adds +2.9–6.9 points across all six suites (beating PyramidKV).

**260K Serving.** Physical vLLM page reclamation at 260K context (Figure 5b; Table 17) raises H200 decoding throughput on 27B by 1.7×–1.9× at $p = 0.7$ and by 10.2× (350.4 tok/s, eager) to 12.2× (418.5 tok/s, CUDA graphs) at $p = 0.1$ ($B_{\max}: 4 \to 41$), and by 5.2× on Flash-Next ($B_{\max}: 9 \to 86$, 388.2 tok/s), avoiding the +10.6%–29.5% TPOT penalty of ragged per-head paging (Appendix I).

### 5.4 32K Reasoning Decoding Transfer

Trained solely on 1K-token generic excerpts ($\le 128$-token rollouts, zero positional features), GATESIGHT transfers unchanged to online 32K \<think\> decoding on AIME24/25 (Table 3, where two-pass KVzip cannot run every 128 steps), with all methods protecting 4 sink and 128 recent tokens (32 for SnapKV). GATESIGHT matches or leads every baseline at all three caps (93.3%, 91.7%, and 86.7% at 4K, 3K, and 2K; 90.6% mean vs. 95.0% FullKV), outperforming KVzap (86.1% mean; +10.0 across all 60 problems and +16.7 on AIME25 at 2K), TriAttention (81.7%), and the remaining training-free heuristics, which average 54.4%–62.8%.

| Method | AIME24 4,096 | AIME24 3,072 | AIME24 2,048 | AIME25 4,096 | AIME25 3,072 | AIME25 2,048 | 60-Problem 4,096 | 60-Problem 3,072 | 60-Problem 2,048 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| FullKV | 96.7 | | | 93.3 | | | 95.0 | | | |
| StreamingLLM | 66.7 | 60.0 | 53.3 | 53.3 | 50.0 | 43.3 | 60.0 | 55.0 | 48.3 | 54.4 |
| SnapKV | 76.7 | 60.0 | 43.3 | 56.7 | 46.7 | 43.3 | 66.7 | 53.3 | 43.3 | 54.4 |
| KeyDiff | 76.7 | 63.3 | 50.0 | 66.7 | 60.0 | 60.0 | 71.7 | 61.7 | 55.0 | 62.8 |
| TriAttention | 90.0 | 90.0 | 76.7 | 86.7 | 80.0 | 66.7 | 88.3 | 85.0 | 71.7 | 81.7 |
| KVzap | **96.7** | 86.7 | 86.7 | **90.0** | **90.0** | 66.7 | **93.3** | 88.3 | 76.7 | 86.1 |
| GATESIGHT | **96.7** | **96.7** | **90.0** | **90.0** | 86.7 | **83.3** | **93.3** | **91.7** | **86.7** | **90.6** |

Table 3: Decoding eviction accuracy (%) on AIME24/25 with Qwen3.8-27B; columns: mean cache cap (entries per head). Underlined: second best.

## 6 Related Work

**KV Importance Scoring.** Query-aware policies accumulate observed attention via heavy hitters in H2O (Zhang et al., 2023), persistence in Scissorhands (Liu et al., 2023), head profiling in FastGen (Ge et al., 2024), prompt tails in SnapKV (Li et al., 2024), or token redundancy in R-KV (Cai et al., 2025a), alongside sink-and-window retention in StreamingLLM (Xiao et al., 2024). Query-agnostic heuristics (Li et al., 2025) score key $L_2$ norms (Devoto et al., 2024), mean-key dissimilarity in KeyDiff (Park et al., 2025), or calibrated RoPE statistics in TriAttention (Mao et al., 2026), whereas learned methods probe prefill importance via lookahead tokens and LoRA in LookaheadKV (Ahn et al., 2026) or supervise prompt copying in two-pass KVzip (Kim et al., 2025) and KVzap (Jégou and Jeblick, 2026). GATESIGHT instead predicts continuation utility from native cross-memory recurrent signals, using one estimator across both prefill and online decoding eviction.

**Cross-Layer and Cross-Head Allocation.** Decaying schedules in PyramidKV (Cai et al., 2025b) overlook gate heterogeneity, while unbounded global selection in KVzip and KVzap imposes no per-layer floor. Head-wise quotas in DuoAttention (Xiao et al., 2025), AdaKV (Feng et al., 2025), and HeadKV (Fu et al., 2025) create ragged head lengths incompatible with per-layer PagedAttention block tables (Kwon et al., 2023); GATESIGHT derives bounded gate-proportional layer budgets with head-uniform entry counts within each layer.

**Hybrid Recurrent–Attention LLMs.** Modern hybrids interleave selective SSMs (Gu and Dao, 2024; Dao and Gu, 2024), RG-LRU (De et al., 2024), or gated delta recurrences (Schlag et al., 2021; Yang et al., 2024, 2025) with a few attention layers in Mamba (Lieber et al., 2024; Ren et al., 2025; NVIDIA, 2025a) and linear/GDN families (MiniMax et al., 2025; Gu et al., 2025; Kimi Team et al., 2025; Merrill et al., 2026; Qwen Team, 2026b,a; Qiu et al., 2026). Prior work targets training-time layer pruning (NVIDIA, 2025a; Gu et al., 2025), whereas GATESIGHT couples recurrent and attention memory at inference time.

## 7 Conclusion

We introduce GATESIGHT, a query-agnostic KV cache eviction framework for hybrid LLMs that predicts attention token utility directly from native recurrent signals without extra forward passes. Keeping the backbone frozen, GATESIGHT pairs lightweight, position-free per-head MLPs over preceding GDN signals with bounded gate-proportional layer budgets aligned to PagedAttention block tables. Trained once on short generic excerpts to match leave-one-out continuation utility, GATESIGHT outperforms training-free heuristics and costly prompt-reconstruction methods across both prefill and online decoding, especially in low-budget regimes, while substantially increasing long-context decoding throughput. It introduces less than 0.02% additional parameters and incurs marginal scoring latency ($\le 1.4\%$ of prefill). Extending cross-memory eviction to broader hybrid families remains an interesting direction for future work.

## Limitations

GATESIGHT targets hybrid architectures that interleave Gated DeltaNet (GDN) layers with attention layers and reads the native write, decay, and value-norm signals $(\beta, g, \|v\|)$ of the recurrent layers; pure full-attention Transformers emit no such signals and are outside its scope. As analyzed in §5.2, leave-one-out continuation utility aligns with semantic comprehension, question answering, and multi-step reasoning rather than verbatim copying of random strings, and reconstruction-based methods retain higher recall on the verbatim lookup tasks at moderate budgets.

## Ethical Considerations

This work studies inference-time memory efficiency for publicly released language models on standard public benchmarks (SCBench, SQuAD, GSM8K, AIME24, AIME25, RULER, and Nemotron pretraining excerpts) and introduces no human-subject data or safety-sensitive corpora. Because aggressive KV eviction ($p = 0.1$) reduces exact verbatim string recall (§5.2), deployments in high-stakes factual lookup settings should validate retention budgets against domain fidelity requirements. AI assistants were used solely for code and prose assistance; all experimental designs, measurements, and claims were verified by the authors.

## References

- Jinwoo Ahn, Ingyu Seong, Akhil Kedia, Junhan Kim, Hyemi Jang, Kangwook Lee, and Yongkweon Jeon. 2026. LookaheadKV: Fast and accurate KV cache eviction by glimpsing into the future without generation. In *International Conference on Learning Representations (ICLR)*. arXiv:2603.10899.

- Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. 2023. GQA: Training generalized multi-query transformer models from multi-head checkpoints. In *Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 4895–4901. arXiv:2305.13245.

- Zefan Cai, Wen Xiao, Hanshi Sun, Cheng Luo, Yikai Zhang, Ke Wan, Yucheng Li, Yeyang Zhou, Li-Wen Chang, Jiuxiang Gu, Zhen Dong, Anima Anandkumar, Abedelkadir Asi, and Junjie Hu. 2025a. R-KV: Redundancy-aware KV cache compression for reasoning models. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 38, pages 60980–61005. arXiv:2505.24133.

- Zefan Cai, Yichi Zhang, Bofei Gao, Yuliang Liu, Yucheng Li, Tianyu Liu, Keming Lu, Wayne Xiong, Yue Dong, Junjie Hu, and Wen Xiao. 2025b. PyramidKV: Dynamic KV cache compression based on pyramidal information funneling. In *Conference on Language Modeling (COLM)*. arXiv:2406.02069.

- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*.

- Tri Dao and Albert Gu. 2024. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In *International Conference on Machine Learning (ICML)*, volume 235 of *PMLR*, pages 10041–10071. arXiv:2405.21060.

- Soham De, Samuel L. Smith, Anushan Fernando, Aleksandar Botev, George Cristian-Muraru, Albert Gu, et al. 2024. Griffin: Mixing gated linear recurrences with local attention for efficient language models. *arXiv preprint arXiv:2402.19427*.

- Alessio Devoto, Yu Zhao, Simone Scardapane, and Pasquale Minervini. 2024. A simple and effective $L_2$ norm-based strategy for KV cache compression. In *Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 18476–18499. arXiv:2406.11430.

- Yuan Feng, Junlin Lv, Yukun Cao, Xike Xie, and S. Kevin Zhou. 2025. Ada-KV: Optimizing KV cache eviction by adaptive budget allocation for efficient LLM inference. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 38, pages 113152–113188. arXiv:2407.11550.

- Yu Fu, Zefan Cai, Abedelkadir Asi, Wayne Xiong, Yue Dong, and Wen Xiao. 2025. Not all heads matter: A head-level KV cache compression method with integrated retrieval and reasoning. In *International Conference on Learning Representations (ICLR)*. arXiv:2410.19258.

- Suyu Ge, Yunan Zhang, Liyuan Liu, Minjia Zhang, Jiawei Han, and Jianfeng Gao. 2024. Model tells you what to discard: Adaptive KV cache compression for LLMs. In *International Conference on Learning Representations (ICLR)*. arXiv:2310.01801.

- Albert Gu and Tri Dao. 2024. Mamba: Linear-time sequence modeling with selective state spaces. In *Conference on Language Modeling (COLM)*. arXiv:2312.00752.

- Yuxian Gu, Qinghao Hu, Haocheng Xi, Junyu Chen, Shang Yang, Song Han, and Han Cai. 2025. JetNemotron: Efficient language model with post neural architecture search. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 38, pages 47191–47218. arXiv:2508.15884.

- Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, and Boris Ginsburg. 2024. RULER: What's the real context size of your long-context language models? In *Conference on Language Modeling (COLM)*. arXiv:2404.06654.

- Simon Jégou and Maximilian Jeblick. 2026. KVzap: Fast, adaptive, and faithful KV cache pruning. *arXiv preprint arXiv:2601.07891*.

- Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W. Lee, Sangdoo Yun, and Hyun Oh Song. 2025. KVzip: Query-agnostic KV cache compression with context reconstruction. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 38, pages 167563–167591. arXiv:2505.23416.

- Kimi Team, Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, et al. 2025. Kimi Linear: An expressive, efficient attention architecture. *arXiv preprint arXiv:2510.26692*.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with PagedAttention. In *ACM SIGOPS Symposium on Operating Systems Principles (SOSP)*, pages 611–626. arXiv:2309.06180.

- Yucheng Li, Huiqiang Jiang, Qianhui Wu, Xufang Luo, Surin Ahn, Chengruidong Zhang, Amir H. Abdi, Dongsheng Li, Jianfeng Gao, Yuqing Yang, and Lili Qiu. 2025. SCBench: A KV cache-centric analysis of long-context methods. In *International Conference on Learning Representations (ICLR)*. arXiv:2412.10319.

- Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and Deming Chen. 2024. SnapKV: LLM knows what you are looking for before generation. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 37, pages 22947–22970. arXiv:2404.14469.

- Opher Lieber, Barak Lenz, Hofit Bata, Gal Cohen, Jhonathan Osin, Itay Dalmedigos, Erez Safahi, Shaked Meirom, Yonatan Belinkov, Shai Shalev-Shwartz, Omri Abend, Raz Alon, Tomer Asida, Amir Bergman, Roman Glozman, Michael Gokhman, Avashalom Manevich, Nir Ratner, Noam Rozen, and 3 others. 2024. Jamba: A hybrid Transformer-Mamba language model. *arXiv preprint arXiv:2403.19887*.

- Zichang Liu, Aditya Desai, Fangshuo Liao, Weitao Wang, Victor Xie, Zhaozhuo Xu, Anastasios Kyrillidis, and Anshumali Shrivastava. 2023. Scissorhands: Exploiting the persistence of importance hypothesis for LLM KV cache compression at test time. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 36, pages 52342–52364. arXiv:2305.17118.

- Weian Mao, Xi Lin, Wei Huang, Yuxin Xie, Tianfu Fu, Bohan Zhuang, Song Han, and Yukang Chen. 2026. TriAttention: Efficient long reasoning with trigonometric KV compression. In *International Conference on Machine Learning (ICML)*, volume 306 of *PMLR*, pages 86458–86477. arXiv:2604.04921.

- William Merrill, Yanhong Li, Tyler Romero, et al. 2026. Olmo Hybrid: From theory to practice and back. In *Conference on Language Modeling (COLM)*. arXiv:2604.03444.

- MiniMax, Aonian Li, Bangwei Gong, Bo Yang, Boji Shan, Chang Liu, et al. 2025. MiniMax-01: Scaling foundation models with lightning attention. *arXiv preprint arXiv:2501.08313*.

- NVIDIA. 2025a. Nemotron-H: A family of accurate and efficient hybrid Mamba-Transformer models. *arXiv preprint arXiv:2504.03624*.

- NVIDIA. 2025b. Nemotron-Pretraining-Dataset-sample. Hugging Face dataset.

- Junyoung Park, Dalton Jones, Matthew J. Morse, Raghavv Goel, Mingu Lee, and Christopher Lott. 2025. KeyDiff: Key similarity-based KV cache eviction for long-context LLM inference in resource-constrained environments. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 38, pages 5983–6019. arXiv:2504.15364.

- Zihan Qiu, Zekun Wang, Xiao Li, et al. 2026. On the design of Qwen3.8-Next architecture: Evaluation, efficiency, and training stability. *arXiv preprint arXiv:2608.30320*.

- Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu, Fei Huang, Suozhi Huang, Dayiheng Liu, Jingren Zhou, and Junyang Lin. 2025. Gated attention for large language models: Non-linearity, sparsity, and attention-sink-free. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 38, pages 110931–110957. arXiv:2505.06708.

- Qwen Team. 2026a. Qwen3.8-27B. Model card and configuration.

- Qwen Team. 2026b. Qwen3.8-Max: A new bar for coding and cowork. Blog post.

- Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang. 2016. SQuAD: 100,000+ questions for machine comprehension of text. In *Proceedings of the 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 2383–2392.

- Liliang Ren, Yang Liu, Yadong Lu, Yelong Shen, Chen Liang, and Weizhu Chen. 2025. Samba: Simple hybrid state space models for efficient unlimited context language modeling. In *International Conference on Learning Representations (ICLR)*. arXiv:2406.07522.

- Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. 2021. Linear transformers are secretly fast weight programmers. In *International Conference on Machine Learning (ICML)*, volume 139 of *PMLR*, pages 9355–9366. arXiv:2102.11174.

- Lloyd S. Shapley. 1953. A value for $n$-person games. In Harold W. Kuhn and Albert W. Tucker, editors, *Contributions to the Theory of Games, Volume II*, volume 28 of *Annals of Mathematics Studies*, pages 307–317. Princeton University Press.

- Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo, Shang Yang, Haotian Tang, Yao Fu, and Song Han. 2025. DuoAttention: Efficient long-context LLM inference with retrieval and streaming heads. In *International Conference on Learning Representations (ICLR)*. arXiv:2410.10819.

- Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. 2024. Efficient streaming language models with attention sinks. In *International Conference on Learning Representations (ICLR)*. arXiv:2309.17453.

- Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated delta networks: Improving Mamba2 with delta rule. In *International Conference on Learning Representations (ICLR)*. arXiv:2412.06464.

- Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. 2024. Parallelizing linear transformers with the delta rule over sequence length. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 37, pages 115491–115522. arXiv:2406.06484.

- Zhenyu Zhang, Ying Sheng, Tianyi Zhou, Tianlong Chen, Lianmin Zheng, Ruisi Cai, Zhao Song, Yuandong Tian, Christopher Ré, Clark Barrett, Zhangyang Wang, and Beidi Chen. 2023. H2O: Heavy-hitter oracle for efficient generative inference of large language models. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 36, pages 34661–34710. arXiv:2306.14048.

## A Evaluation Protocol

All prefill eviction methods share one deployment protocol (baseline scoring details in Appendix I; QSA block pooling in Appendix J): (1) Prefill the complete shared prefix once into an unpruned parent session (middle-truncating above 262K per SCBench), setting $n_{\mathrm{prot}} \le 256$ to the chat/instruction header before the context (4-token-aligned on QSA). (2) Compute each method's query-agnostic prefix scores on that parent. (3) Create one physically compacted child session at a time via fork_session, verifying physical page release. (4) Reuse the child cache across all follow-up queries of that context (restoring recurrent states and scheduling only query tokens, token-identical to a fresh run). Prefix caching is disabled, max_num_seqs=1, and SHA-256 over token IDs rejects mismatched or preempted sessions.

**Benchmark and Scoring Rules.** On SCBench, the composite tasks summary_with_needles and repoqa_and_kv enter the 12-task mean via the unweighted mean of their two sub-tasks. RULER-4096 uses 100 official items per task (seed 42) across eight needle-in-a-haystack variants, variable tracking, word extraction, and two QA tasks. Dataset files for SQuAD and GSM8K are pinned by SHA-256, with protocols adapted from KVzip (Kim et al., 2025): (1) SQuAD v1.1 uses the first 100 unique passages of train-v1.1.json (max_new_tokens=64), scored by KVzip normalized answer-inclusion match (lowercased; punctuation, articles, and whitespace stripped; zero–nine mapped to digits). (2) GSM8K uses the first 100 test items whose setup sentences contain $\ge 72$ lexical tokens (max_new_tokens=1,024), scored by exact numeric match parsing The answer is . . . (#### and \boxed{} fallback). (3) AIME24/25 sample one trajectory per problem (seed + index, enable_thinking=True, max_length=32,768); if \</think\> has not appeared by step 30,720, a forced \</think\> prompt elicits the final answer, scored by exact integer match in post-\</think\> \boxed{} (official AIME I/II problems).

**SCBench Parser Fixes.** Applied identically across all methods, budgets, and models (fixed prior to inspecting rankings): (1) qa_chn: the official script iterates over characters of a single reference string rather than a reference list; we normalize predictions and full references and take max character-level $F_1$ (+5.6 points across 8,694 rows on 27B; +6.0 on FullKV). (2) choice_eng: the official script reads the first output character as the option letter, mis-scoring Based on . . . as B; we accept only explicit option formats (B, B. Beta, (B), Option B, Answer: B), lowering the mean by $-12.3$ points ($-11.4$ on FullKV). With the unmodified scorer, the 27B 12-task mean shifts by +0.3–1.4 points with zero ranking change.

| Score vs. $\phi_{\mathrm{mean}}$ | $\rho$ | Ov@10 | Cov@10 |
|---|---|---|---|
| $U_{\max}$ (deployed label) | +0.901 | 69.2 | 88.2 |
| $U_{\mathrm{mean}}$ | +0.950 | 83.8 | 95.5 |
| Attention max | +0.909 | 70.3 | 89.1 |
| Attention mean | +0.948 | 82.2 | 95.2 |
| Value norm $\|v\|$ | +0.202 | 20.4 | 32.6 |
| GATESIGHT MLP | +0.487 | 38.5 | 57.2 |
| Random | $-0.003$ | 9.8 | 18.5 |

Table 4: Agreement with multi-entry Shapley values $\phi_{\mathrm{mean}}$ over 768 head games on Qwen3.8-27B (Ov@10/Cov@10 in %).

## B Utility Label and Shapley Validation

Each training document is prefilled once, and its $M = 4$ continuations (§2) are sampled at $T = 1.0$, top-$p = 0.95$, and top-$k = 20$. Causal attention from continuation tokens over the context is recomputed in FP32, and Eq. 2 is evaluated in closed form via cross-head inner products $W_O^{(j)\top} W_O^{(j')}$ ($j, j' \in Q(h)$). Because $v_i^\top W_O^{(j)\top} W_O^{(j')} v_i$ depends on entry $i$ alone once the output gate is omitted, perturbations run in one pass per entry (verified on every document against native forward outputs and brute-force key deletion).

**Batch-Eviction Identity and Shapley Validation.** Writing $\Delta r_j(t, i) = [a_j(t, i)/(1 - a_j(t, i))] W_O^{(j)}(v_i - o_j(t))$, simultaneously evicting $E = \{1, \ldots, n\} \setminus S$ with head mass $A_j(t, E) = \sum_{i \in E} a_j(t, i) < 1$ gives exact softmax-renormalized shift

$$\Delta r(t, E) = \sum_{j \in Q(h)} \frac{1}{1 - A_j(t, E)} \times \sum_{i \in E} (1 - a_j(t, i))\,\Delta r_j(t, i).$$

Entrywise $a_j(t, i) \ll 1$ alone does not bound $\|\Delta r(t, E)\|$ via $\sum_{i \in E} U(i)$: $A_j(t, E)$ may still approach 1, and the head-specific factor $1/(1 - A_j(t, E))$ breaks cross-head cancellations in $\Delta r(t, i) = \sum_j \Delta r_j(t, i)$. An upper bound requires $A_j(t, E) \le \alpha < 1$ and per-head norms,

$$\|\Delta r(t, E)\| \le \frac{1}{1-\alpha} \sum_{i \in E, j} (1 - a_j(t, i))\,\|\Delta r_j(t, i)\|;$$

for $A_j(t, E) \ll 1$, $(1 - a_j(t, i))/(1 - A_j(t, E)) = 1 + O(A_j(t, E))$ makes $\sum_{i \in E} \Delta r(t, i)$ a local first-order proxy. To test multi-entry interactions directly, Table 4 evaluates sampled Shapley values (Shapley, 1953) on 12 Nemotron 512-token documents on Qwen3.8-27B (768 head games, 2,048 permutations/head; split-half $\rho$ median 0.9995, min 0.9921) for $v_t(S) = -\|r_t(S) - r_t(N)\|_2$ averaged over continuation steps ($\phi_{\mathrm{mean}}$). Step-mean scores ($U_{\mathrm{mean}}$, Attention mean) align more closely with $\phi_{\mathrm{mean}}$ (95.5%, 95.2% Cov@10), whereas against $\max_{t \in T} \phi_t(i)$, $U_{\max}$ and Attention max reach $\rho = +0.946/+0.949$ and 95.4%/95.5% Cov@10 (vs. 86.7% for $U_{\mathrm{mean}}$). This short-context check tests coalition interactions rather than ranking $U_{\max}$ above continuation attention: under joint top-$p$ eviction ($p \in \{0.5, 0.3, 0.1\}$), $U_{\max}$ (0.036, 0.081, 0.215) and Attention max (0.036, 0.081, 0.213) match $\phi_{\mathrm{mean}}$ (0.039, 0.080, 0.204), while GATESIGHT MLPs cut random error by 27%–50% (0.095, 0.167, 0.312 vs. 0.190, 0.278, 0.427).

Figure 6: Cross-document stability of GDN head half-lives on Qwen3.8-27B. **(a)** Spearman $\rho$ of head half-lives across random document pairs (dot and bar: median and 10–90th percentiles). **(b)** Jaccard overlap of per-document slow-head sets with the global set (box: quartiles; whiskers: 5–95th percentiles).

Figure 7: Token-level alignment of slow-head $\beta\|v\|$ and future utility $U$ at attention layer 55 on a median-correlation document (▼: tokens in the top 10% of both).

Figure 8: Most predictive preceding GDN layer per attention layer vs. the six-layer window $W(\ell)$.

## C Details Behind the Empirical Observations

**Corpus and Static Dynamics.** The corpus of §3 (benchmark names excluded) draws on nine Nemotron subsets: Nemotron-CC (high quality, synthetic, diverse QA, translated QA, math), synthetic code, and SFT (code, general, math). Static zero-input half-lives in §3.1 (analyzed on 240 documents, every tenth) are read directly from checkpoint parameters as $\ln 2 / \exp(A_{\log})\,\mathrm{softplus}(\mathrm{dt\_bias})$ (Figure 6). Pairwise head orderings by mean write $\beta\|v\|$ agree at Spearman 0.96–0.99; at the 1,000-token threshold, 173 of 2,304 heads are slow in $\ge 95\%$ of documents and 1,878 in $\le 5\%$. Retention $\exp(g)$ correlates with $U$ at $-0.12$, mirroring forgetting $-g$, and Figure 7 shows a representative document trace.

| Predictor | $\rho$ ($\uparrow$) | Ov@5 | Ov@10 | Ov@20 | Cov@5 | Cov@10 | Cov@20 |
|---|---|---|---|---|---|---|---|
| *Untrained signals* | | | | | | | |
| Random | +0.000 | 5.0 | 10.0 | 19.9 | 14.1 | 19.0 | 27.8 |
| Age (older first) | +0.071 | 11.6 | 19.2 | 29.4 | 24.4 | 31.2 | 40.0 |
| $\|v\|$, preceding GDN layer | +0.121 | 7.9 | 13.9 | 24.8 | 19.5 | 24.8 | 34.1 |
| $\beta$, window mean | +0.107 | 8.9 | 14.9 | 25.4 | 21.2 | 26.0 | 34.6 |
| $-g$, window mean | +0.106 | 6.9 | 12.9 | 24.2 | 18.7 | 23.6 | 32.7 |
| Retention $\exp(g)$, window mean | $-0.116$ | 3.7 | 7.9 | 16.9 | 11.5 | 16.0 | 24.0 |
| $\beta\|v\|$, window mean | +0.103 | 8.5 | 14.4 | 24.7 | 20.4 | 25.2 | 33.9 |
| $\|v\|$ into slow heads | +0.126 | 9.0 | 15.3 | 25.8 | 21.1 | 26.4 | 35.3 |
| Slow-head $\beta\|v\|$ | +0.229 | 10.6 | 18.2 | 30.3 | 24.3 | 30.6 | 40.9 |
| Best single GDN head (oracle$^*$) | +0.232 | 15.2 | 22.6 | 33.1 | 30.2 | 36.0 | 45.4 |
| *Learned predictors (leave-one-corpus-out)* | | | | | | | |
| Per-head MLP, 3 age features (control) | +0.149 | 11.1 | 17.9 | 27.9 | 23.6 | 29.6 | 38.1 |
| Ridge regression, 864 GDN features | **+0.527** | 27.0 | 36.4 | 47.9 | 46.1 | 52.6 | 62.3 |
| Per-head MLP, 864 GDN features (GATESIGHT) | +0.523 | **29.8** | **38.1** | **48.4** | **48.5** | **54.6** | **64.0** |

Table 5: Full version of Table 1: Ov@$k$/Cov@$k$ (%) at $k \in \{5, 10, 20\}$ for all predictors ($^*$: selected in-sample).

Figure 9: Spearman $\rho$ between $\beta\|v\|$ and $U$ for every (GDN layer, head) cell in the six-layer windows $W(\ell)$ of four attention layers.

| Signal input | $\rho$ | Ov@10 | Cov@10 | Cov@20 |
|---|---|---|---|---|
| KeyDiff | +0.213 | 18.1 | 30.3 | 40.3 |
| TriAttention | +0.389 | 28.8 | 44.0 | 54.2 |
| GDN (GATESIGHT) | **+0.516** | **38.2** | **55.5** | **64.4** |

Table 6: Width-64 MLPs trained on intra-attention vs. GDN inputs to predict $U$ (LOCO, 240 documents; Ov/Cov in %).

**Predictor Metrics and Signal Isolation.** Predicted scores over $n$ context entries are evaluated against raw $U$ via Spearman $\rho$, top-$k$% index overlap Ov@$k$ ($m_k = \max(4, \lfloor \frac{k}{100} n \rfloor)$), and utility-mass coverage Cov@$k$ (sum of $U$ on predicted top-$m_k$ divided by true top-$m_k$ sum), averaged across KV heads, documents, and 16 attention layers. Untrained signals run on all 2,428 documents; learned predictors use 9-subset LOCO cross-validation, while the single-head oracle picks the (GDN layer, head) cell maximizing in-sample Ov@10 (Table 5; Figures 8–10). The 864-feature MLP beats ridge on Ov@10 in 8/9 subsets (widest on SFT code: 44.1% vs. 35.5%). Table 6 isolates input signals by training matched width-64 BCE MLPs under the 240-document LOCO protocol on probe-free intra-layer key inputs, namely TriAttention (calibrated excluding held-out documents) and KeyDiff, without positional features.

**Length and Task Transfer.** Table 7 evaluates the unchanged 1K-trained estimator on Nemotron documents truncated to 2K–8K tokens and on RULER-8K contexts (12 items each of niah_single_1, niah_multikey_3, qa_1, cwe, vt; 7.6K–11.1K tokens), with the largest gains over slow-head $\beta\|v\|$ on cwe (36.1% vs. 26.3% Ov@10), qa_1 (31.6% vs. 23.4%), and niah_multikey_3 (37.7% vs. 30.3%). Longer contexts are evaluated end to end on the downstream benchmarks of §5.

| Evaluation set | Random $\rho$ | Random Ov@10 | Age $\rho$ | Age Ov@10 | $\beta\|v\|$, window $\rho$ | $\beta\|v\|$, window Ov@10 | Slow-head $\beta\|v\|$ $\rho$ | Slow-head $\beta\|v\|$ Ov@10 | GATESIGHT $\rho$ | GATESIGHT Ov@10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Nemotron, 1K (240 docs) | +0.00 | 9.9 | +0.09 | 19.3 | +0.11 | 14.5 | +0.23 | 18.3 | **+0.59** | **45.3** |
| Nemotron, 2K (40) | +0.00 | 10.0 | +0.19 | 29.8 | +0.18 | 19.0 | +0.34 | 26.3 | **+0.58** | **43.8** |
| Nemotron, 4K (40) | +0.00 | 10.0 | +0.10 | 24.4 | +0.16 | 18.0 | +0.34 | 27.2 | **+0.56** | **40.3** |
| Nemotron, 8K (19) | +0.00 | 9.9 | +0.23 | 31.9 | +0.13 | 17.9 | +0.33 | 27.8 | **+0.56** | **40.7** |
| RULER-8K (60 contexts) | $-0.00$ | 10.0 | +0.12 | 24.3 | +0.21 | 25.3 | +0.30 | 33.2 | **+0.39** | **39.4** |

Table 7: Zero-shot length and task transfer of the 1K-trained estimator on Qwen3.8-27B (Ov@10 in %; only the 1K row is in-sample).

## D Output-Gate Ablation

Supplementing §4.2 ($w_\ell$ is calibrated on 2,048 wiki prefill tokens on 27B and aggregated directly from prefill gates recorded over the 2,428 Nemotron training documents on Flash-Next; document-level $w_\ell$ rankings match the global profile at median $\rho = 0.969$ and per-prompt recomputation shifts $\approx 1\%$ of block budgets, making $w_\ell$ insensitive to the calibration corpus), three diagnostics on Qwen3.8-27B validate gate-proportional per-layer budgets: (1) Cross-head hierarchy: zeroing the 48 lowest-gate query heads (of 384) incurs 2–4× smaller next-token accuracy loss on wiki, code, and math text than zeroing 48 random heads, while within-head gate rescaling leaves eviction accuracy unchanged. (2) Per-layer vs. per-head splits: on five-task RULER-8K at $p \in \{0.05, 0.1, 0.2, 0.5\}$, per-layer gate budgets achieve (65.7, 71.0, 80.0, 95.0)% vs. (65.9, 71.0, 74.0, 92.0)% for per-head splits and (63.1, 68.9, 74.0, 87.0)% for flat budgets. (3) Exponent sweep: on solvable RULER-8K tasks at $p = 0.05$, unit proportionality $K_\ell \propto w_\ell^{1.0}$ (61.5%) outperforms $w_\ell^{0.5}$ (59.2%), $w_\ell^{1.5}$ (60.8%), and flat (53.8%).

Figure 10: Per-attention-layer **(a)** Spearman $\rho$ and **(b)** Ov@10 of the predictors in Table 5 (shaded: MLP gain over ridge; $^*$: selected in-sample).

## E Per-Task and Per-Budget Results

Tables 8–10 report nine-budget means and Figures 11–12 plot each task. Per-task curves show that KVzip and KVzap gain their mid-budget verbatim edge primarily on unstructured string and code copying (kv, prefix_suffix, repoqa, repoqa_and_kv), whereas on multi-hop variable tracking (vt) GATESIGHT leads KVzap across $p \le 0.5$ by up to +30.7 points (89.6% vs. 78.2% mean on 27B), with Flash-Next semantic gains reaching +52.3 points on mf and +34.2 on qa_eng at $p = 0.1$.

Figure 11: Per-task accuracy (%) vs. kept fraction $p$ on Qwen3.8-27B: SCBench, SQuAD v1.1, and GSM8K (dashed: FullKV).

Figure 12: Per-task accuracy (%) vs. kept fraction $p$ on Qwen3.8-Flash-Next: SCBench, SQuAD v1.1, and GSM8K (dashed: FullKV).

| Model | Method | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | FullKV | | | | | | | | | | 65.0 |
| | SnapKV | 60.0 | 55.3 | 51.4 | 47.5 | 43.6 | 40.8 | 37.3 | 34.2 | 30.4 | 44.5 |
| | TriAttention | 62.7 | 59.9 | 56.4 | 52.6 | 48.8 | 45.6 | 42.4 | 38.6 | 32.5 | 48.8 |
| | KeyDiff | 62.4 | 57.4 | 52.1 | 47.6 | 43.7 | 41.4 | 39.2 | 36.9 | 33.3 | 46.0 |
| | KVzap | **64.8** | 64.5 | 63.8 | 63.5 | 61.5 | 58.5 | 51.6 | 41.7 | 27.2 | 55.2 |
| | KVzip$^\dagger$ | **64.8** | **64.7** | **64.5** | **64.1** | **62.6** | **60.4** | **55.1** | **41.9** | 27.9 | **56.2** |
| | GATESIGHT | 64.5 | 64.1 | 62.8 | 60.2 | 57.4 | 52.8 | 45.0 | 40.9 | **37.1** | 53.9 |
| Qwen3.8-Flash-Next | FullKV | | | | | | | | | | 64.9 |
| | SnapKV | 57.9 | 53.3 | 48.9 | 45.6 | 41.1 | 37.6 | 33.7 | 29.0 | 23.3 | 41.2 |
| | TriAttention | 63.4 | 59.2 | 54.3 | 49.4 | 45.8 | 43.0 | 40.3 | 37.7 | 33.2 | 47.4 |
| | KeyDiff | 58.8 | 54.9 | 50.9 | 47.7 | 45.5 | 43.1 | 40.7 | 37.4 | 33.9 | 45.9 |
| | KVzap | **64.7** | 64.2 | 62.8 | 59.9 | 55.8 | 46.2 | 31.3 | 23.8 | 21.6 | 47.8 |
| | KVzip$^\dagger$ | 64.6 | **65.2** | **64.4** | **64.1** | **62.6** | **59.0** | **49.2** | 30.8 | 23.2 | **53.7** |
| | GATESIGHT | 63.0 | 60.5 | 58.2 | 50.8 | 47.0 | 44.6 | 42.5 | **40.7** | **38.4** | 49.5 |

Table 8: SCBench 12-task mean accuracy (%) vs. kept fraction $p$ ($^\dagger$: two-pass).

| Model | Method | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | FullKV | | | | | | | | | | 97.2 |
| | SnapKV | 93.2 | 83.4 | 75.8 | 66.0 | 56.5 | 45.9 | 36.5 | 27.0 | 16.4 | 55.6 |
| | TriAttention | **97.6** | 97.0 | 95.1 | 92.4 | 84.6 | 77.2 | 65.8 | 44.5 | 24.0 | 75.4 |
| | KeyDiff | 96.5 | 93.0 | 88.1 | 80.5 | 68.9 | 57.1 | 44.4 | 28.4 | 13.1 | 63.3 |
| | KVzap | 97.5 | 97.5 | **97.5** | **97.4** | 95.6 | 92.5 | 81.5 | 61.5 | 18.5 | 82.2 |
| | KVzip$^\dagger$ | 97.1 | **97.6** | **97.5** | 96.9 | 95.6 | 92.4 | 82.1 | 53.4 | 18.0 | 81.2 |
| | GATESIGHT | 97.4 | 97.4 | **97.5** | 97.2 | **96.4** | **93.9** | **88.2** | **77.5** | **54.4** | **88.9** |
| Qwen3.8-Flash-Next | FullKV | | | | | | | | | | 96.5 |
| | SnapKV | 90.8 | 83.5 | 75.2 | 66.4 | 57.0 | 47.8 | 38.9 | 29.1 | 17.5 | 56.2 |
| | TriAttention | 91.5 | 84.6 | 77.9 | 67.6 | 61.4 | 51.1 | 42.1 | 31.8 | 18.9 | 58.5 |
| | KeyDiff | 92.2 | 84.8 | 75.2 | 69.0 | 57.2 | 47.6 | 37.2 | 23.9 | 14.2 | 55.7 |
| | KVzap | 96.8 | 95.1 | 89.4 | 75.2 | 48.8 | 28.9 | 16.4 | 13.4 | 10.9 | 52.8 |
| | KVzip$^\dagger$ | **97.0** | **96.2** | 91.4 | 70.9 | 42.0 | 25.8 | 17.8 | 13.1 | 9.9 | 51.6 |
| | GATESIGHT | 96.0 | 95.8 | **93.8** | **87.8** | **79.9** | **71.0** | **59.0** | **47.9** | **29.5** | **73.4** |

Table 9: SQuAD v1.1 accuracy (%) vs. kept fraction $p$ ($^\dagger$: two-pass).

| Model | Method | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | FullKV | | | | | | | | | | 90.0 |
| | SnapKV | 88.0 | 66.0 | 50.0 | 30.0 | 16.0 | 7.0 | 4.0 | 1.0 | 3.0 | 29.4 |
| | TriAttention | 90.0 | **93.0** | **92.0** | 89.0 | 83.0 | 69.0 | 47.0 | 22.0 | 6.0 | 65.7 |
| | KeyDiff | **92.0** | 89.0 | 88.0 | 81.0 | 61.0 | 37.0 | 24.0 | 8.0 | 4.0 | 53.8 |
| | KVzap | 90.0 | 90.0 | **92.0** | 90.0 | 87.0 | 85.0 | 67.0 | 42.0 | 6.0 | 72.1 |
| | KVzip$^\dagger$ | 88.0 | 88.0 | 91.0 | **91.0** | **92.0** | **91.0** | 75.0 | 27.0 | 5.0 | 72.0 |
| | GATESIGHT | 90.0 | 90.0 | **92.0** | 87.0 | **92.0** | 90.0 | **85.0** | **72.0** | **43.0** | **82.3** |
| Qwen3.8-Flash-Next | FullKV | | | | | | | | | | 93.0 |
| | SnapKV | 81.0 | 62.0 | 46.0 | 28.0 | 14.0 | 8.0 | 3.0 | 5.0 | 3.0 | 27.8 |
| | TriAttention | 78.0 | 61.0 | 45.0 | 39.0 | 17.0 | 5.0 | 5.0 | 6.0 | 2.0 | 28.7 |
| | KeyDiff | 89.0 | 72.0 | 49.0 | 32.0 | 21.0 | 15.0 | 10.0 | 3.0 | 1.0 | 32.4 |
| | KVzap | **94.0** | 89.0 | 77.0 | 51.0 | 23.0 | 5.0 | 2.0 | 2.0 | 2.0 | 38.3 |
| | KVzip$^\dagger$ | **94.0** | **95.0** | 87.0 | 56.0 | 27.0 | 8.0 | 1.0 | 6.0 | 2.0 | 41.8 |
| | GATESIGHT | 93.0 | 92.0 | **94.0** | **84.0** | **62.0** | **44.0** | **27.0** | **9.0** | **4.0** | **56.6** |

Table 10: GSM8K accuracy (%) vs. kept fraction $p$ ($^\dagger$: two-pass).

## F RULER-4096 Diagnostic Results

Table 11 and Figures 13–14 report all 13 synthetic RULER-4096 tasks. On Qwen3.8-27B at $p = 0.1$, GATESIGHT holds 98.2%–100.0% across seven needle and variable-tracking tasks, on five of which KVzap and KVzip drop to 0%–22% under their native configurations. On Qwen3.8-Flash-Next, GATESIGHT leads KeyDiff at all $p \ge 0.5$; the lead of KeyDiff at $p \le 0.4$ (nine-budget mean 79.9% vs. 79.4%) stems primarily from four repetitive-essay needle tasks where rare needle keys stand out from the mean key.

Figure 13: Per-task RULER-4096 accuracy (%) vs. kept fraction $p$ on Qwen3.8-27B (dashed: FullKV).

Figure 14: Per-task RULER-4096 accuracy (%) vs. kept fraction $p$ on Qwen3.8-Flash-Next (dashed: FullKV).

| Model | Method | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | FullKV | | | | | | | | | | 97.5 |
| | SnapKV | 75.3 | 69.5 | 64.8 | 61.2 | 56.5 | 52.9 | 49.0 | 43.0 | 35.4 | 56.4 |
| | TriAttention | 97.3 | 96.6 | 94.1 | 90.4 | 85.6 | 76.6 | 63.1 | 48.9 | 36.4 | 76.6 |
| | KeyDiff | 96.8 | 93.6 | 91.5 | 87.9 | 84.3 | 78.9 | 73.2 | 68.0 | 56.3 | 81.2 |
| | KVzap | 97.5 | **97.6** | 97.6 | 97.3 | **97.4** | **96.7** | **93.9** | 80.6 | 38.8 | 88.6 |
| | KVzip$^\dagger$ | 97.4 | **97.6** | **97.7** | **97.5** | **97.4** | 95.5 | 83.8 | 54.2 | 29.4 | 83.4 |
| | GATESIGHT | **97.6** | 97.5 | 97.4 | 97.4 | 97.0 | 95.2 | 89.9 | **82.6** | **76.5** | **92.3** |
| Qwen3.8-Flash-Next | FullKV | | | | | | | | | | 96.8 |
| | SnapKV | 76.2 | 68.4 | 62.6 | 57.8 | 54.0 | 50.3 | 44.7 | 37.2 | 27.1 | 53.1 |
| | TriAttention | 92.1 | 82.0 | 72.5 | 63.3 | 54.2 | 47.4 | 41.2 | 36.9 | 26.7 | 57.4 |
| | KeyDiff | 95.1 | 92.7 | 90.6 | 86.6 | 82.5 | 77.3 | **71.5** | **65.2** | **57.3** | **79.9** |
| | KVzap | 95.9 | 94.2 | 91.2 | 84.2 | 69.7 | 49.4 | 32.7 | 23.4 | 21.1 | 62.4 |
| | KVzip$^\dagger$ | **97.0** | **96.7** | **96.7** | **95.4** | **91.4** | **79.6** | 57.9 | 31.2 | 20.5 | 74.0 |
| | GATESIGHT | 96.5 | **96.7** | 95.8 | 90.1 | 83.0 | 76.2 | 69.0 | 60.2 | 47.5 | 79.4 |

Table 11: RULER-4096 13-task mean accuracy (%) vs. kept fraction $p$ ($^\dagger$: two-pass).

## G Ablations and Diagnostic Analyses

**Cross-Layer Allocation.** Forking equal-budget caches from identical GATESIGHT scores (Table 12, Figure 15), bounded gate-proportional allocation exceeds flat budgets in mean accuracy on all seven suites and PyramidKV (Cai et al., 2025b) (schedule hyperparameter 20, floor of 4 entries) on both suites where it is run, with the largest nine-budget gains on kv (+20.7 points over flat and +47.8 over PyramidKV).

**Supervision Target vs. Allocation on Verbatim Tasks.** To diagnose the mid-budget verbatim gap (§5.2), we evaluate Qwen3.8-Flash-Next across the first 50 contexts of kv (250 queries), prefix_suffix (250), and repoqa_and_kv (400) at $p = 0.4$ (Table 13), training identical GDN MLPs under flat budgets on two disjoint 1,090-document Nemotron cohorts (A/B, shared 248-doc validation) against self-continuation utility (SU) or teacher-forced reconstruction attention (RA). In both cohorts, RA raises mixed code+key retrieval (repoqa_and_kv) and lowers random-UUID lookup (kv, prefix_suffix). With the deployed scorer fixed, gate-proportional budgets beat flat budgets on all three tasks, while two-pass KVzip reaches 98.0%, 78.1%, and 82.9% under identical 4-token QSA repacking, locating the verbatim deficit in entry scoring rather than QSA repacking or gate allocation.

Figure 15: Cross-layer allocation ablation per task on Qwen3.8-27B with fixed GATESIGHT scores (accuracy vs. kept fraction $p$).

| Allocation | $p = 0.7$ | 0.4 | 0.1 | Mean |
|---|---|---|---|---|
| *SCBench (27B: kv, qa_eng, many_shot)* | | | | |
| Gate-proportional (ours) | **72.4** | **57.6** | **39.2** | **60.6** |
| Flat (uniform) | 61.2 | 48.4 | 38.6 | 53.7 |
| PyramidKV | 43.8 | 38.7 | 37.8 | 44.3 |
| *RULER-4096 (27B: cwe, multiquery, multivalue)* | | | | |
| Gate-proportional (ours) | **100.0** | **100.0** | **98.6** | **99.8** |
| Flat (uniform) | **100.0** | **100.0** | 95.5 | 99.4 |
| PyramidKV | 99.9 | 97.2 | 52.1 | 90.4 |
| *SQuAD v1.1 (Qwen3.8-27B)* | | | | |
| Gate-proportional (ours) | **97.5** | **93.9** | **54.4** | **88.9** |
| Flat (uniform) | 97.0 | 89.6 | 46.2 | 85.9 |
| *SQuAD v1.1 (Qwen3.8-Flash-Next)* | | | | |
| Gate-proportional (ours) | **93.8** | **71.0** | **29.5** | **73.4** |
| Flat (uniform) | 87.8 | 66.2 | 27.0 | 69.5 |
| *GSM8K (Qwen3.8-27B)* | | | | |
| Gate-proportional (ours) | **92.0** | 90.0 | **43.0** | **82.3** |
| Flat (uniform) | 90.0 | **91.0** | 30.0 | 78.2 |
| *GSM8K (Qwen3.8-Flash-Next)* | | | | |
| Gate-proportional (ours) | **94.0** | **44.0** | 4.0 | **56.6** |
| Flat (uniform) | 76.0 | 36.0 | **5.0** | 49.9 |
| *AIME24/25 (27B)* | 4,096 | 3,072 | 2,048 | Mean |
| Gate-proportional (ours) | **93.3** | **91.7** | **86.7** | **90.6** |
| Flat (uniform) | 90.0 | 81.7 | 81.7 | 84.4 |

Table 12: Cross-layer allocation ablation with fixed GATESIGHT scores (accuracy, %). Columns: kept fraction $p$ or AIME cache cap; Mean: over all nine $p$ or the three caps.

| SCBench task | Cohort A SU | Cohort A RA | Cohort B SU | Cohort B RA | Flat | Gate |
|---|---|---|---|---|---|---|
| kv | **21.2** | 2.0 | **28.8** | 0.8 | 14.4 | **20.8** |
| prefix_suffix | **9.6** | 2.4 | **4.0** | 0.8 | 4.8 | **7.2** |
| repoqa_and_kv | 33.8 | **57.5** | 30.8 | **47.3** | 29.0 | **31.3** |

Table 13: Supervision target (SU: self-continuation utility; RA: reconstruction attention) and allocation (flat vs. gate-proportional) on Qwen3.8-Flash-Next at $p = 0.4$ (accuracy, %).

| $W$ | Inputs | Params | $\rho$ | Ov@5 | Ov@10 | Cov@10 |
|---|---|---|---|---|---|---|
| 3 | 432 | 1.8M | +0.515 | 29.3 | 37.7 | 54.1 |
| 6 | 864 | 3.4M | +0.523 | 29.8 | 38.1 | 54.6 |
| 9 | 1,296 | 5.0M | +0.524 | 29.9 | 38.2 | 54.7 |
| 12 | 1,728 | 6.4M | +0.524 | 29.9 | 38.1 | 54.7 |

Table 14: Window sweep on Qwen3.8-27B under identical hyperparameters ($W$: preceding GDN layers read; LOCO means over 16 attention layers; Ov/Cov in %; shaded: deployed).

## H Scoring Latency and Throughput

Tables 15–16 isolate post-prefill scorer latency across 4K–256K tokens (plain 256K prefill: 46.26 s on 27B and 13.94 s on Flash-Next); unfused Python prefill hooks on 27B separately add 3.67 s (7.9%) for GDN scalars vs. 4.95 s (10.7%) for SnapKV/KVzap tensors, both eliminable via runner/kernel fusion. Table 17 measures decoding throughput (Peak $B$/TPOT) over 128 generated tokens after 260,096-token prefill (shared initial GDN snapshot, independent forked KV pages). Beyond the batch-capacity gains in §5.3, single-request TPOT on 27B drops at $p = 0.1$ from 112.3 → 67.2 ms/tok (eager) and 111.6 → 35.1 ms/tok (CUDA graphs), whereas the constant-window 2,048-token QSA of Flash-Next realizes its throughput gain via batch expansion.

| Method | 4K | 16K | 64K | 256K |
|---|---|---|---|---|
| GATESIGHT | 0.004 | 0.018 | 0.067 | 0.254 |
| TriAttention | 0.013 | 0.016 | 0.034 | 0.108 |
| KeyDiff | 0.003 | 0.007 | 0.023 | 0.084 |
| SnapKV | 0.006 | 0.016 | 0.058 | 0.285 |
| KVzap | 0.016 | 0.065 | 0.268 | 1.073 |
| KVzip$^\dagger$ | 0.741 | 2.769 | 13.487 | 99.222 |

Table 15: vLLM scoring latency (s) on Qwen3.8-27B (1×H200, median of 3 runs; $^\dagger$: two-pass).

| Method | 4K | 16K | 64K | 256K |
|---|---|---|---|---|
| GATESIGHT | 0.004 | 0.013 | 0.049 | 0.200 |
| TriAttention | 0.010 | 0.011 | 0.012 | 0.037 |
| KeyDiff | 0.004 | 0.004 | 0.006 | 0.030 |
| SnapKV | 0.006 | 0.006 | 0.011 | 0.053 |
| KVzap | 0.005 | 0.015 | 0.059 | 0.247 |
| KVzip$^\dagger$ | 0.557 | 1.882 | 8.186 | 52.811 |

Table 16: vLLM scoring latency (s) on Qwen3.8-Flash-Next (2×H200, TP=2, median of 3 runs; $^\dagger$: two-pass).

| Model / mode | $p$ | $B_{\max}$ | Peak $B$ | TPOT | tok/s |
|---|---|---|---|---|---|
| 27B / eager | 1.0 | 4 | 4 | 117.0 | 34.2 |
| 27B / eager | 0.7 | 6 | 6 | 102.8 | 58.4 |
| 27B / eager | 0.1 | 41 | 41 | 117.0 | **350.4** |
| 27B / graphs | 1.0 | 4 | 4 | 116.2 | 34.4 |
| 27B / graphs | 0.7 | 6 | 6 | 93.9 | 63.9 |
| 27B / graphs | 0.1 | 41 | 32 | 76.5 | **418.5** |
| Flash / eager | 1.0 | 9 | 9 | 121.5 | 74.1 |
| Flash / eager | 0.9 | 10 | 10 | 126.4 | 79.1 |
| Flash / eager | 0.1 | 86 | 86 | 221.6 | **388.2** |

Table 17: 260K H200 serving: largest batch $B_{\max}$, batch at peak throughput (Peak $B$), TPOT (ms/tok), and peak decoding throughput (tok/s) over 128 generated tokens (shaded: $p = 0.1$).

## I Implementation Details

**Training, Allocation, and Compute.** Supplementing §4.1–§4.2, MLPs use AdamW weight decay $10^{-2}$, gradient clip 1.0, and seed 0 (max-normalizing 1K-doc $U_i^{(\ell,h)}$ onto $[0, 1]$ stabilizes heavy-tailed BCE training while leaving inference top-$K_\ell$ rankings scale-invariant); Eq. 4 uses largest-remainder rounding to sum to $B$. Labeling/training use transformers 5.15.1 (one RTX PRO 6000 Blackwell 96 GB for 27B labeling; one H200 141 GB for Flash-Next training and 27B serving; 2×H200 TP=2 for Flash-Next SCBench on vLLM 0.28 / PyTorch 2.13).

**Baseline Configurations.** Under vLLM's per-layer block tables: SnapKV uses a 32-token tail window with kernel-7 max pooling and flat budgets; TriAttention calibrates pre-RoPE query statistics on 32K Nemotron tokens (rotary factor 0.25, 64/256 rotated dims, GQA max aggregation, flat budgets); KeyDiff uses cosine dissimilarity to the unnormalized post-RoPE head mean under flat budgets; KVzap (Jégou and Jeblick, 2026) trains two-layer GELU MLPs on post-input-norm hidden states (5120 → 640 → 4 on 27B; 2560 → 512 → 2 on Flash-Next; 15 epochs, AdamW lr $= 5 \times 10^{-3}$ cosine decay, MSE on $\log \max(\mathrm{KVzip}_+, 10^{-6})$ with $\mathrm{KVzip}_+ = \max_{j,h} a_{j,i}^{(h)} \|W_O^{(h)} v_i\|_2 / \|h_j\|_2$) and allocates per-layer totals via global top-$B$ sorting (the fixed-budget counterpart of its global score threshold) split evenly across KV heads; KVzip accumulates two-pass reconstruction attention under the same global top-$B$ rule; StreamingLLM (decoding) keeps 4 sink plus budget $- 4$ recent tokens.

**Per-Head Ragged Paging Overhead.** Replacing per-layer block tables on Qwen3.8-27B with a custom ragged per-head block pool increases decoding TPOT by +9.4%–11.7% at 4K (42 configs) and by +10.6%, +22.7%, and +29.5% at $p = 0.1, 0.3, 0.5$ on 260K contexts (single request: 69.7 → 77.1, 71.7 → 88.0, 77.8 → 100.7 ms/tok), while per-layer GATESIGHT still beats ragged per-head KVzip on RULER-4096 by +32.5, +11.4, and +1.5 points at $p = 0.1, 0.2, 0.3$.

## J Qwen3.8-Flash-Next Details

Qwen3.8-Flash-Next (Qwen4ExpForConditionalGeneration, vLLM commit c5d840ff6 with CPU PLE offload) uses 4-token QSA sparse attention in its 12 attention layers (24 query, 2 KV heads) alongside a short-convolution state (FP8 routed experts, BF16 elsewhere, 262K max context). Its estimators (§4.1) are supervised via Eq. 2 over QSA-selected token sets using dequantized FP8 $W_O$ (relative $L_2$ check $\le 5\%$). Because both KV heads in a QSA layer share one 4-token block list, the block pooling of §4.3 is applied to all methods. On RULER-4096, gate-proportional budgets outperform flat budgets at every kept fraction by 0.3–2.7 points.

[^1]: https://github.com/hideinsewer/GateSight (code, vLLM plugins, and trained estimators).
