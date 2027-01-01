# FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Taehyun An, Dongkun Shin
> - **Venue/status:** Accepted at ICLR 2027
> - **Published:** arXiv 2026-12-29
> - **Identifier:** arXiv:2612.46042v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.46042v1)
> - **Ingest source:** `README/Papers/pdfs/flashlight-preserving-accepted-prefixes-in-low-bit-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2612.46042v1))
> - **Source SHA-256:** `8852c2e3943e7f41cfdf153259bef588a0196f8198120b11f5ccfc3c0ea9fba1`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2612.46042v1) — panel captions for Figure 2; HTML SHA-256 `bae5a9806b6c7b9c9c992e366b2f0a7a082d7c792e1d75a041c6454364d0d6de`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Windowed-MTP: Removing the Full-Context Draft-KV Tax at Million-Token Context](./windowed-mtp-removing-the-full-context-draft-kv-tax-at-million-token-context.md) — Compare the cost and accuracy of compressed or bounded draft caches.
- [Grammar-as-a-Drafter: More Tokens per Speculative Decoding Step on Grammar-Constrained Structured Outputs](./grammar-as-a-drafter-more-tokens-per-speculative-decoding-step-on-grammar.md) — Compare proposal quality with total verification work.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design](./speculative-decoding-meets-quantization-compatibility-evaluation-and-hierarchical.md) — cited in references (arXiv:2505.22179)
- **Papers:** [MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models](./marlin-mixed-precision-auto-regressive-parallel-inference-on-large-language-models.md) — cited in references (DOI 10.1145/3710848.3710871)

---

# FLASHLIGHT: PRESERVING ACCEPTED PREFIXES IN LOW-BIT SPECULATIVE DECODING

**Taehyun An, Dongkun Shin**<sup>_∗_</sup>

Department of Electrical and Computer Engineering, Sungkyunkwan University taehyun.sys@gmail.com, dongkun@skku.edu

## ABSTRACT

Target quantization accelerates speculative verification, making draft execution cost increasingly important. W4A4 drafting reduces this cost, but lower verifier agreement can offset the gain. On DFlash and DSpark, the conditional-acceptance gap to a 16-bit draft widens toward later positions even under basis-consistent rotation-based PTQ (Aligned PTQ). We call this phenomenon quantization-induced suffix decay. We propose **FLASHLight**, which reframes W4A4 draft quantization as selecting a low-bit representation for the deployed verifier rather than relying solely on reconstruction of the high-precision draft. With target and draft weights frozen, FLASHLight calibrates the quantization-sensitive interface, then selects an independent draft basis using verifier guidance and a prefix-coupled overlap objective for accepted-prefix preservation. Across six datasets on DFlash and DSpark, FLASHLight reaches 99.0–100.2% of the greedy-decoding acceptance length (AL) of the 16-bit draft paired with the same W4A4 target, improving average AL over Aligned PTQ by 16.1–23.8%. Under greedy decoding, measurements on a single RTX 4090 show 36.2–36.7% higher mean end-to-end throughput at batch size 1 than that reference. Under _T_ = 1 stochastic sampling, FLASHLight improves average AL over Aligned PTQ by 7.7–14.6% and achieves 2.9–28.4% higher end-to-end throughput than W4A16 drafts across batch sizes 1–16.

## 1 INTRODUCTION

Post-training quantization (PTQ) and speculative decoding reduce complementary costs in autoregressive (AR) decoding of large language models (LLMs). PTQ lowers the _cost per target call_ through low-bit execution (Frantar et al., 2023), while speculative decoding reduces the _number of target calls_ per output token by verifying multiple candidates proposed by a lightweight draft in a single pass (Leviathan et al., 2023; Chen et al., 2023). When these techniques are combined but only the target uses low-bit precision, the draft accounts for a larger share of execution cost. With a W4A4 target, the 16-bit drafts of EAGLE-3 (Li et al., 2025) and DFlash (Chen et al., 2026) account for 43.9% and 37.3% of the draft–verification core latency, respectively (Figure 2a).

However, the time per output token is approximately the cycle time divided by the effective acceptance length (AL). AL is the average number of output tokens committed per speculative cycle. Draft quantization yields acceleration only when the relative reduction in cycle time exceeds the relative reduction in AL (Section 2.1). A quantized draft should therefore be evaluated by verifier-facing decoding efficiency, which depends critically on the prefixes accepted by the deployed verifier—the target that decides candidate acceptance—rather than by tensor reconstruction error alone.

Feature-sharing drafts such as DFlash and DSpark reuse hidden states from multiple target layers. A projection maps these features into the draft input, forming the target–draft interface. Prior work combines quantization with speculative decoding in several ways, but separate feature-sharing drafts are often kept at higher precision or quantized only in weights (Section 5). Here we focus on W4A4 draft execution, where activation quantization makes preserving verifier-accepted prefixes substantially harder.

> _∗_ Corresponding author.

Our measurements show that this acceptance loss is position dependent. For DFlash (Chen et al., 2026) and DSpark (Cheng et al., 2026), our measured conditional-acceptance gap to a 16-bit draft under the same W4A4 target grows from 1.5 to 18.0 and from 6.1 to 13.3 percentage points, respectively, even under basis-consistent rotation-based quantization (Aligned PTQ) (Figure 1). Aligned PTQ accounts for the target’s feature rotation in the draft projection. We call this widening quantization penalty—rather than a generic decline in later-position acceptance—_quantization-induced suffix decay_. A DFlash same-prefix probe evaluates all configurations on identical target features and input text prefixes; the late-position loss remains under this control. Because long accepted prefixes require consecutive acceptance, this degradation limits their survival (Section 2.2). We therefore formulate low-bit draft quantization as accepted-prefix preservation under a fixed deployed verifier. Our goal is not to rely on reconstruction alone, but to optimize the low-bit draft representation for that verifier while retaining the shared W4A4 target–draft interface.

Two choices affect acceptance in these feature-sharing drafts. First, features from different target layers share a four-bit activation range: a large-range source can leave smaller-range sources poorly resolved. Second, the draft’s channel rotation changes its quantization error and therefore its agreement with the verifier. We optimize the interface range and the draft rotation separately while preserving the underlying full-precision computation (Section 2.3).

Figure 1: Conditional acceptance across draft positions under greedy decoding for (a) DFlash (Llama-3.1-8B-Instruct, _K_ = 9) and (b) DSpark (Qwen3-4B, _K_ = 7).

We address these constraints with **FLASHLight**, a range-first, verifier-guided W4A4 quantization method for pretrained feature-sharing drafts. FLASHLight first calibrates source scaling and activation clipping using a tensor-level reconstruction objective. Source scaling rescales the target-layer features before they share the four-bit activation range; we call this calibration-only configuration _Range-only_. With these calibrated scales and clipping settings fixed, it then optimizes an independent draft rotation using W4A4 forward passes. We use the quantization-induced suffix decay (QSD) loss, which combines position-wise draft–verifier distribution overlaps through prefix products, as a soft surrogate for accepted-prefix preservation. The deployed verifier’s distributions provide the learning signal. The original target and draft weights remain frozen, and the optimized transformations are fused into existing weights and quantization kernels for deployment without a separate basis-conversion operator.

Across six datasets, FLASHLight reaches 99.0–100.2% of the greedy-decoding AL of the 16-bit draft paired with the same W4A4 target on DFlash and DSpark, improving average AL over Aligned PTQ by 16.1–23.8% (Table 1). With the optimized native INT4 backend, mean end-to-end throughput at batch size 1 is 36.2–36.7% higher than that reference on a single RTX 4090 (Figure 6). To further test accepted-prefix preservation, we also evaluate standard stochastic verification, where single-token acceptance depends directly on distribution overlap. Position-wise total variation (TV) therefore provides an acceptance-aligned baseline for testing QSD’s prefix coupling (Leviathan et al., 2023; Zhou et al., 2024). Matched comparisons and W4A16 deployment baselines are reported in Section 4.4 and Appendix C.3.

Our contributions are as follows.

- **Quantization-induced suffix decay.** We identify a widening conditional-acceptance gap in feature-sharing W4A4 drafts and use same-prefix and interface analyses to diagnose the loss.

- **Verifier-aware low-bit representation optimization.** After range-first interface calibration, we select among full-precision-equivalent draft bases using verifier guidance to better preserve verifier-accepted predictions, with pretrained weights frozen and transformations fused for deployment. QSD guides this selection with a prefix-coupled overlap surrogate.

- **Acceptance recovery and acceleration.** We evaluate DFlash and DSpark across six datasets and multiple batch sizes, with controlled comparisons examining the roles of range calibration and verifier supervision. Additional matched comparisons test prefix coupling under greedy and stochastic decoding.

## 2 BACKGROUND AND MOTIVATION

### 2.1 DRAFT QUANTIZATION MUST PRESERVE ACCEPTANCE

Speculative decoding alternates between draft proposal and target verification. We refer to the target in its role of deciding candidate acceptance as the verifier. We use effective acceptance length (AL) to denote the average number of output tokens committed per speculative cycle, including accepted draft tokens and any correction or bonus token actually emitted. Including drafting, verification, and other overheads, the time per output token is approximated by

$$T_{\text{token}} \approx \frac{T_{\text{cycle}}}{\text{AL}} = \frac{T_{\text{draft}} + T_{\text{verification}} + T_{\text{other}}}{\text{AL}}. \tag{1}$$

Draft quantization therefore yields acceleration only when the relative reduction in cycle time exceeds the relative reduction in AL (Appendix H.1).

With a W4A4 target, the 16-bit draft accounts for 43.9% and 37.3% of the draft–verification core latency in EAGLE-3 and DFlash, respectively (Figure 2a). We use _Aligned PTQ_ to denote a rotation-based W4A4 draft configuration that consistently accounts for the target-feature basis transformations in its computation (Section 2.3). Aligned PTQ reduces draft execution cost but falls short of Ideal PTQ, which combines that same execution cost with the 16-bit draft’s AL (Figure 2b). Under this fixed-cost comparison, the throughput gap reflects the AL lost to draft quantization.

Weight-only quantization primarily reduces weight traffic, whereas W4A4 can also exploit the compute throughput of low-bit GEMMs. Reusing weights across multiple candidates increases arithmetic intensity in drafting and verification, potentially making 16-bit compute throughput a limiting factor (Figure 3). This hardware opportunity comes with a larger acceptance loss: in a separate DFlash precision-decomposition run, the AL reductions relative to that run’s 16-bit draft are 1.4% for W4A16 and 15.1% for W4A4 (Appendix D.3). Further acceleration therefore requires preserving accepted prefixes while retaining low draft execution cost.

Figure 3: Theoretical roofline for DFlash (Llama-3.1-8B-Instruct) on an RTX 4090 (batch size 16, prompt length 512, verification budget 10; Appendix H.4).

### 2.2 ALIGNED PTQ STILL EXHIBITS QUANTIZATION-INDUCED SUFFIX DECAY

Conditional acceptance _Ak_ is the acceptance rate at position _k_ among cycles that accept the preceding _k −_ 1 draft tokens and verify position _k_. With the W4A4 target fixed, we define

$$\Delta A_k = A_k^{16\text{-bit draft}} - A_k^{\text{W4A4 draft}}. \tag{2}$$

Quantization-induced suffix decay refers to the growth of the quantization-induced gap ∆_Ak_ toward later positions; it does not require the raw conditional acceptance _A_<sup>W4A4</sup> _k_<sup>draft</sup> itself to decrease monotonically. The widening gap in Figure 1 persists under Aligned PTQ. Because _Ak_ also depends on the prefixes reaching each position, we use additional controls to interpret this trend.

Target-only quantization does not show the same additional suffix-biased loss, whereas pairing the Aligned PTQ draft with a 16-bit target still yields a widening gap (Appendix D).

**Controlling prefix selection.** We give all DFlash configurations identical W4A4 target features and prefixes from the target’s fixed greedy continuations (up to 512 tokens). All nine draft slots are evaluated without conditioning on earlier proposals or acceptance. Figure 2c reports top-1 agreement and sign flips at the first and final draft positions. Prompt selection, anchor construction, and sign-flip definitions are given in Appendix D.6. Thus, greater late-position degradation persists without rollout survivor selection in this controlled DFlash probe. A controlled precision-site intervention further shows that Range-only nearly matches the counterfactual with a 16-bit interface in final-position sign flips (Appendix D.7).

Figure 2: **Draft cost, throughput potential, and controlled acceptance loss.** (a) Core latency and 16-bit draft share across target precisions. (b) Batch-1 throughput; Ideal PTQ is an estimate that combines W4A4 draft execution cost with the 16-bit draft’s AL. T/D denote target/draft precision (4 means W4A4); AR/SD denote autoregressive/speculative decoding, and TPS denotes output tokens/s. Panel (b) uses a different workload from Table 4 (Appendix B.1). (c) DFlash predictions on identical W4A4 target features and prefixes (24,799 anchors), without rollout survivor selection. Agreement is with the target’s greedy token; sign flip is Pr(_mX <_ 0 _| m_ 16-bit draft _>_ 0), with _mX_ its draft-logit margin over the strongest competitor. Values are dataset-macro means; FLASHLight also averages three training seeds. The same-prefix protocol is detailed in Appendix D.6.

(a) Core latency and draft share.

Long accepted prefixes require consecutive acceptance. Among DFlash cycles with an untruncated verification horizon, the dataset-average fraction accepting all nine draft tokens falls from 10.30% with the 16-bit draft to 3.49% with Aligned PTQ (Table 14). Recovering first-position accuracy or average tensor fidelity alone therefore does not ensure prefix survival. We next examine the interface range and draft-basis choices available to address this loss.

### 2.3 TWO INTERFACE CONSTRAINTS: RANGE AND BASIS

EAGLE-3, DFlash, and DSpark concatenate hidden features from multiple target layers, referred to as sources, to form the draft input. DFlash and DSpark predict a block of candidate tokens in parallel for verification by the target, while EAGLE-3 extends a proposal tree. Let **H** = [ **H** 1 _| · · · |_ **H** _m_ ] denote the concatenated features from _m_ sources and _Wc_ the original feature projection. Let _RT_ be the block-diagonal matrix containing the W4A4 target’s per-source orthogonal rotations. The draft receives **H**<sup>˜︁</sup> = **H** _RT_. We refer to the path that quantizes these features to A4 and passes them through the feature projection as the _target–draft interface_ (Appendix E).

**Shared range.** Heterogeneous sources (Figure 4) share one per-token A4 grid (Appendix F.2); a large-range source can reduce smaller-range sources’ effective resolution. Draft rotation follows input quantization and cannot change this grid or directly recover discarded information. Weight retraining can absorb basis changes but leaves the shared grid unchanged (Appendix J). Range calibration alone reduces the final-position sign-flip rate from 0.467 to 0.291 in the DFlash same-prefix probe (Figure 2c). Group-wise quantization and fine-grained mixed precision require scale- or precision-aware execution (Lin et al., 2025; Liu et al., 2025a). FLASHLight instead retains per-token A4 and per-output-channel W4 (Appendix H.7).

Figure 4: Per-source range differences in the concatenated target features of (a) DFlash/Llama-3.1-8B-Instruct and (b) DSpark/Qwen3-4B. The number following H identifies the target layer from which the feature is extracted.

**Independent draft basis.** For an orthogonal _R_, rotation-based PTQ exploits _xW_ = ( _xR_ )( _R_<sup>_⊤_</sup> _W_ ) to redistribute activations concentrated in individual channels while preserving the pre-quantization computation (Ashkboos et al., 2024; Liu et al., 2025b). Draft activations also contain outliers (Appendix F.1), motivating the use of rotations for W4A4 draft quantization. When the target uses $R_T$ rotation, its inverse must be incorporated into the projection weight so that $\tilde{\mathbf{H}} R_T^\top W_c = \mathbf{H} W_c$.

Figure 5: **FLASHLight implementation for DFlash.** (a.1) Aligned PTQ and (a.2) FLASHLight at the target–draft interface; (b) fused transformations within draft attention. The figure uses _WF C_ = _Wc_ and _R_ 1 _D_ = _RD_; _R_ 2 _D_ is the attention-head V/O rotation included in _RD_. _RT_ contains one block of the target rotation _R_ 1 _T_ per source. Orthogonality gives _R_<sup>_−_1</sup> = _R_<sup>_⊤_</sup>.

This is the basis alignment required by Aligned PTQ. However, incorporating an independent draft rotation _RD_ gives

$$W_c' = R_T^\top W_c R_D, \tag{3}$$

which satisfies **H**<sup>˜︁</sup> _Wc_<sup>_′_=</sup><sup>**H**</sup><sup>_WcRD_.Withcorrespondingtransformationsappliedtotheremaining</sup> draft paths, this permits a draft basis independent of the target without changing the projection shape or GEMM count (Appendix E).

**Design requirements.** Bases representing the same full-precision computation can yield different predictions after quantization (Appendix E.4). Aligned PTQ’s initial draft basis is not selected according to verifier acceptance (Table 2); related rotation-based PTQ methods are discussed in Section 5. Two design requirements follow. First, draft-basis selection cannot substitute for interface range calibration; we calibrate the range-control parameters separately and fix them before basis optimization to match the input conditions used during training and deployment. Second, among full-precision-equivalent draft bases, we select a basis using verifier guidance toward the accepted-prefix preservation objective.

## 3 FLASHLIGHT

The two constraints require different remedies: range calibration reduces shared-grid resolution loss, then verifier guidance selects among full-precision-equivalent draft bases (Figure 5). The deployed verifier and original target and draft weights remain fixed, and the resulting transformations are fused for deployment.

### 3.1 LOW-BIT INTERFACE REPARAMETERIZATION

Let _X_ = **H**<sup>˜︁</sup>. The source scale _S_ = blkdiag( _α_ 1 _Id_ 1 _, . . . , αmIdm_ ), where _αi >_ 0 and _di_ is the dimension of source _i_, and the clipping ratio _c_ are determined during calibration and then fixed. Only the set of orthogonal draft rotations _RD_ = _{Rr}r∈I_, including the residual draft rotation _RD_ and architecture-specific additional rotations, is optimized. Let _Q_<sup>(</sup> _A_<sup>_c_)and</sup><sup>_QW_denote the activation</sup> and weight quantize–dequantize operators, respectively. The FLASHLight feature projection is

$$\hat{Y}(R_D, S, c) = Q_A^{(c)}(XS)\, Q_W\!\left(S^{-1} R_T^\top W_c R_D\right). \tag{4}$$

_⊤_ Here, _S_ controls how the shared A4 range is allocated across sources, _RT_<sup>accounts for the target-</sup> side basis rotation in the feature projection, and _RD_ selects the draft basis. Before quantization, _⊤_ ( _XS_ )( _S_<sup>_−_1</sup> _RT_<sup>_WcRD_)=</sup><sup>**H**</sup><sup>_WcRD_.Applying the corresponding transformations to the remaining</sup> draft paths (Appendix E) therefore preserves the full-precision function for any choice of _S_ and _RD_, while different choices generally produce different low-bit representations. FLASHLight exploits this representation space by determining the range-control parameters ( _S, c_ ) and the draft basis _RD_ in two separate stages.

### 3.2 RANGE-FIRST INTERFACE CALIBRATION

The range parameters affect both the features received by the draft and the operations that consume them, such as the context K/V path in DFlash. FLASHLight therefore calibrates these parameters at the initial Aligned-PTQ draft rotation _RD,_ 0 and keeps them fixed throughout subsequent rotation optimization and deployment. Source scaling applies equivalent activation/weight scaling (Xiao et al., 2023; Sun et al., 2025) at the source-block level, while the range parameters are calibrated without verifier supervision by minimizing a tensor-level reconstruction error. With _Wb,_ 0 = _RT_<sup>_WcRD,_0,</sup> the objective for DFlash and DSpark is

$$J_{\text{proj}}(S, c \mid R_{D,0}) = \frac{\left\| Q_A^{(c)}(XS)\,Q_W\!\left(S^{-1} W_{b,0}\right) - X W_{b,0} \right\|_F^2}{\left\| X W_{b,0} \right\|_F^2 + \epsilon_{\text{cal}}}. \tag{5}$$

We first select _S_<sup>_⋆_</sup> = arg min _S J_ proj( _S,_ 1 _| RD,_ 0) with _c_ = 1, and then select _c_<sup>_⋆_</sup> = arg min _c J_ proj( _S_<sup>_⋆_</sup> _, c | RD,_ 0). The search spaces and architecture-specific settings—EAGLE-3 uses a different tensor-level objective—are detailed in Appendices F.3, F.7, and I.

We exclude the initial attention-sink positions from these calibration diagnostics: positions 0–1 for DFlash and position 0 for DSpark (zero-based). These few positions can dominate reconstruction error; the sink-excluded criterion instead reflects the remaining feature positions (Appendix F.5). On DFlash’s sink-excluded calibration inputs, source scaling achieves reconstruction error comparable to SmoothQuant-style per-channel scaling while using 5 rather than 20,480 scalars; this comparison does not measure acceptance (Appendix F.4). At fixed source scales, initial draft basis, and W4 weights, clipping fewer than 1% of interface activation values produces more uniform A4 code usage and lowers activation-induced projection NMSE on sink-excluded diagnostic inputs (Appendices F.8–F.10).

### 3.3 VERIFIER-GUIDED DRAFT-BASIS OPTIMIZATION

With the calibrated interface parameters _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> fixed, the remaining task is to select a draft basis that preserves prefixes accepted by the deployed verifier. We search among full-precision-equivalent bases using the quantized verifier’s distributions as supervision. An _anchor_ is a context-token position at which a draft prediction block begins. Let _i_ index prediction blocks anchored at context-token positions, and _d_ the position within each block. Let _pi,d_ be the frozen quantized-verifier distribution and _qi,d_ ( _·_ ; _RD_ ) the W4A4 draft distribution. Their overlap over the shared vocabulary _V_ is

$$a_{i,d} = \sum_{v \in \mathcal{V}} \min\left(p_{i,d}(v), q_{i,d}(v)\right) = 1 - \mathrm{TV}(p_{i,d}, q_{i,d}), \tag{6}$$

where TV denotes total variation distance. We use this verifier–draft overlap as a position-wise signal for selecting among full-precision-equivalent draft bases. At a common context, normalized verifier and actual proposal distributions satisfy Pr(accept) =<sup>∑︁</sup> _v_<sup>_q_(</sup><sup>_v_) min(1</sup><sup>_, p_(</sup><sup>_v_)</sup><sup>_/q_(</sup><sup>_v_))=1</sup><sup>_−_</sup> TV( _p, q_ ) under standard speculative sampling (Leviathan et al., 2023; Zhou et al., 2024). Position-wise TV therefore directly targets single-token sampling acceptance; QSD couples the same signal across prefixes.

A later draft token extends the accepted prefix only if preceding tokens are accepted. To couple these position-wise signals across prefixes, we combine the overlaps through prefix products. The valid positions for each anchor form a contiguous prefix of length _Ki_. Let _I_ + denote the set of anchors with _Ki >_ 0 and _N_ = _|I_ + _|_. The QSD loss is

$$L_{\text{QSD}} = -\frac{1}{N} \sum_{i \in I_+} \frac{1}{K_i} \sum_{k=1}^{K_i} \prod_{d=1}^{k} a_{i,d}. \tag{7}$$

The QSD loss neither estimates the position-wise quantization gap nor assigns uniformly larger weights to later positions. Instead, an improvement at a later position is rewarded together with the overlap of the prefix required to reach that position.

The prefix-product form follows prior acceptance-aware objectives; our distinction is its use for verifier-guided basis optimization with frozen pretrained weights (Section 5; Appendix G.3). Because training overlaps are evaluated at training contexts, their products are a _prefix-survival surrogate_, not an unbiased estimator of decoding AL (Appendix G.3). Appendix C.3 defines the matched position-wise TV baseline. Tables 10 and 11 report the matched AL values and five-training-seed confidence intervals, respectively. We maintain orthogonality through a Cayley parameterization (Wen & Yin, 2013) and backpropagate through quantization using a straight-through estimator (Bengio et al., 2013). Implementation details are provided in Appendix G and Algorithm 1.

### 3.4 FUSED DEPLOYMENT

We form $W_c^{\mathrm{FL}} = (S^\star)^{-1} R_T^\top W_c R_D^\star$ by offline fusion and apply activation-side scaling and clipping within the existing A4 quantization kernel, without a separate basis-conversion operator. DFlash and EAGLE-3 retain the same kernel-launch counts as Aligned PTQ (Appendix E.8).

## 4 EXPERIMENTS

### 4.1 EXPERIMENTAL SETUP

We evaluate DFlash with Llama-3.1-8B-Instruct (Chen et al., 2026; Grattafiori et al., 2024) and DSpark with Qwen3-4B (Cheng et al., 2026; Yang et al., 2025). Both targets use W4A4 quantization with SpinQuant rotations (Liu et al., 2025b). DFlash proposes _K_ = 9 tokens; DSpark proposes _K_ = 7, with threshold 0 and no pruning.

**Evaluation suites and decoding.** Our acceptance overview covers MT-Bench, GSM8K, ShareGPT, HumanEval, MATH-500 (Lightman et al., 2023), and MBPP (Austin et al., 2021) under greedy ( _T_ = 0) and stochastic ( _T_ = 1) decoding. A proposed token _x ∼ q_ is accepted with probability min(1 _, p_ ( _x_ ) _/q_ ( _x_ )) under standard speculative sampling. Throughput comparisons cover the same six datasets and both modes at batch sizes _B ∈{_ 1 _,_ 2 _,_ 4 _,_ 8 _,_ 16 _}_, with methods matched within each condition. The six-dataset evaluation and the separate diagnostic controls are specified in Appendix A.

**Matched methods and metrics.** We compare a 16-bit draft, Aligned PTQ, Range-only, W4A16 GPTQ (Marlin) (Frantar et al., 2025), FLASHLight-TV, and FLASHLight-QSD. FLASHLight-TV and FLASHLight-QSD use verifier-guided rotation learning with position-wise TV and QSD, respectively. All methods within an architecture share the W4A4 verifier and proposal configuration. TV and QSD share range calibration, trainable rotations, training data and budget, and the inference backend. AL counts emitted tokens per speculative cycle (Section 2.1); TPS measures end-to-end throughput. The matched objective comparison increases replication from three to five training seeds per objective and evaluates both decoding modes. TV and QSD are paired by training seed. Uncertainty is reported for their relative AL gain at batch size one with up to 1024 new tokens; absolute TPS is reported at all five batch sizes (Appendix C.3).

### 4.2 ACCEPTANCE RECOVERY ACROSS WORKLOADS

FLASHLight improves AL over both Aligned PTQ and Range-only in all 24 architecture–dataset–decoding-mode conditions (Table 1). Under greedy decoding, its six-dataset mean AL reaches 100.2% and 99.0% of the 16-bit draft for DFlash and DSpark. The 16-bit draft is a reference configuration, not an upper bound on AL: optimizing a low-bit draft for the deployed verifier can improve their agreement. Under stochastic decoding, mean AL improves over Aligned PTQ by 7.7% and 14.6%, and over Range-only by 5.7% and 8.6%, respectively. The additional recovery after range calibration shows the value of learning the low-bit draft basis for the deployed verifier.

### 4.3 END-TO-END PERFORMANCE

We measure end-to-end throughput on an RTX 4090. The native INT4 backend uses split-K optimization; all W4A4 variants use the same optimized backend, and Marlin receives the common target-side optimization. The W4A16 comparison evaluates complete deployment configurations; comparisons among W4A4 variants isolate acceptance-side gains under a common backend.

Table 1: AL@1024 at batch size one. MTB: MT-Bench; GSM: GSM8K; HE: HumanEval; SG: ShareGPT; M500: MATH-500; MBPP: Mostly Basic Python Problems. Avg. is the unweighted six-dataset mean. The 16-bit draft reference uses the same W4A4 target; bold marks the best W4A4 draft result shown. Paired relative AL gains and 95% intervals across five training seeds appear in Table 11.

|Method|MTB|GSM|HE|SG|M500|MBPP|Avg.|
|---|---|---|---|---|---|---|---|
|**DFlash — Greedy (_T_ = 0)**||||||||
|16-bit draft|3.86|4.19|5.06|3.91|4.66|4.83|4.42|
|Aligned PTQ|3.42|3.67|4.29|3.48|3.80|4.23|3.81|
|Range-only|3.62|3.93|4.71|3.68|4.34|4.53|4.14|
|FLASHLight-TV|3.83|4.26|4.96|3.85|4.64|4.82|4.39|
|**FLASHLight-QSD**|**3.85**|**4.31**|**5.00**|**3.89**|**4.68**|**4.84**|**4.43**|
|**DFlash — Stochastic sampling (_T_ = 1)**||||||||
|16-bit draft|1.80|2.03|2.55|1.72|2.00|2.46|2.09|
|Aligned PTQ|1.69|1.89|2.42|1.61|1.84|2.30|1.96|
|Range-only|1.70|1.93|2.46|1.63|1.89|2.37|2.00|
|FLASHLight-TV|1.72|1.98|2.61|1.66|1.90|2.44|2.05|
|**FLASHLight-QSD**|**1.75**|**2.03**|**2.74**|**1.68**|**1.96**|**2.49**|**2.11**|
|**DSpark — Greedy (_T_ = 0)**||||||||
|16-bit draft|4.87|5.04|4.81|4.64|5.12|4.63|4.85|
|Aligned PTQ|3.84|4.11|3.82|3.61|4.18|3.72|3.88|
|Range-only|4.53|4.70|4.49|4.31|4.80|4.23|4.51|
|FLASHLight-TV|4.76|5.01|4.74|4.55|5.08|4.53|4.78|
|**FLASHLight-QSD**|**4.76**|**5.06**|**4.78**|**4.56**|**5.11**|**4.55**|**4.80**|
|**DSpark — Stochastic sampling (_T_ = 1)**||||||||
|16-bit draft|1.84|2.27|2.57|1.71|2.32|2.28|2.16|
|Aligned PTQ|1.67|2.05|2.21|1.52|2.11|2.05|1.94|
|Range-only|1.73|2.18|2.40|1.62|2.22|2.11|2.04|
|FLASHLight-TV|1.82|2.26|2.49|1.67|2.29|2.29|2.14|
|**FLASHLight-QSD**|**1.86**|**2.33**|**2.57**|**1.73**|**2.35**|**2.48**|**2.22**|

Across the six workloads, FLASHLight-QSD reaches 1.09–1.40 _×_ the 16-bit draft throughput and exceeds W4A16 GPTQ (Marlin) in both decoding modes at every evaluated batch size (Figure 6). Under stochastic sampling, the gain over W4A16 is 2.9–28.4%, including 3.3–7.4% at B1. Building on range calibration, FLASHLight-QSD further improves stochastic-sampling throughput by 4.3–12.3% over Range-only, showing the additional end-to-end benefit of verifier-guided draft optimization.

DFlash’s Marlin throughput at B16 ranges from 0.93 to 1.00 _×_ that of the 16-bit draft after rounding. This pattern is consistent with the roofline accounting: weight-only execution reduces weight traffic but retains higher-precision arithmetic, whereas lower-precision computation can become more useful at larger batches (Appendix H.4). W4A4 and W4A16 both store four-bit weights. In the DFlash comparison, peak allocated memory differs by only 0.03–0.04 GiB across B1–B16 (Table 34); the measured advantage is higher throughput at essentially the same peak memory. Target verification and other pipeline work limit the end-to-end benefit of faster draft kernels. Appendix B reports absolute TPS, and Appendix H.3 isolates the split-K optimization.

### 4.4 UNDERSTANDING FLASHLIGHT

Matched DFlash controls show that supervising draft rotations with the deployed W4A4 verifier and calibrating the interface before rotation learning improve acceptance (Tables 13 and 16); same-prefix agreement can improve even when 16-bit-draft reconstruction worsens (Figure 2c).

Figure 6: End-to-end throughput relative to the 16-bit draft paired with the same W4A4 target. The left and right column pairs show DFlash and DSpark, respectively. Each two-row block covers two datasets, with greedy ( _T_ = 0) above stochastic sampling ( _T_ = 1). Each panel uses the matching 16-bit draft throughput at each batch size. Absolute TPS is reported in Appendix B.

**QSD beyond position-wise acceptance.** Stochastic speculative sampling directly tests the additional value of prefix coupling: at a shared context, 1 _−_ TV( _p, q_ ) is exactly the expected single-token acceptance probability (Leviathan et al., 2023; Zhou et al., 2024). Matched TV is therefore an acceptance-aligned comparator. We use the matched setup and five training seeds per objective specified in Section 4.1.

QSD’s mean AL gain over TV is positive in all 12 settings under each decoding mode: 0.05–1.21% for greedy and 1.44–8.21% for sampling. Sampling gains include +3.44% [+0.40 _,_ +6.48] on DFlash/MATH-500 and +8.21% [+4.12 _,_ +12.30] on DSpark/MBPP (B1 AL@1024; five-training-seed 95% CIs). Table 11 reports every dataset-level interval. Sampling gains are larger in every matched setting. This is consistent with the acceptance rules: distribution-overlap improvements can raise stochastic acceptance without changing the top token tested by greedy verification. QSD couples these overlaps across prefixes, aligning rotation learning with consecutive acceptance. FLASHLight-QSD achieves the highest reported TPS in all 120 conditions, including two greedy ties with TV. Under sampling, TPS increases over TV in all 60 conditions by 1.0–5.8% (Appendix B). Longer accepted prefixes amortize verification over more emitted tokens, connecting the acceptance improvement to practical speedup.

## 5 RELATED WORK

**Draft quantization.** QSpec uses W4A4 self-drafting with shared model weights, but retains an FP16 EAGLE draft after observing substantial acceptance degradation from GPTQ draft quantization (Zhao et al., 2025). SpecMQuant also uses a 16-bit EAGLE draft (Zhang et al., 2025). Other studies examine INT4 draft feed-forward weights or quantization-aware draft training followed by weight-only GPTQ (Tang et al., 2025; Kim et al., 2026). FLASHLight instead targets pretrained feature-sharing W4A4 drafts and optimizes them for the deployed verifier with frozen weights.

**Low-bit representations.** SmoothQuant and FlatQuant reshape ranges by equivalent scaling (Xiao et al., 2023; Sun et al., 2025), while QuaRot, SpinQuant, and OSTQuant use fixed or learned rotations (Ashkboos et al., 2024; Liu et al., 2025b; Hu et al., 2025). Fine-grained grouping or mixed precision is another design point; QServe, MixLLM, and COMET provide scale- or precision-aware execution (Lin et al., 2025; Zheng et al., 2026; Liu et al., 2025a). FLASHLight instead reparameterizes the interface while retaining per-token A4 and per-output-channel W4.

**Verifier-aware objectives.** DistillSpec connects TV to speculative acceptance and finds that the preferred distillation divergence depends on the task and decoding regime (Zhou et al., 2024). LK losses and end-to-end TV optimize draft or prediction-head weights toward acceptance (Samarin et al., 2026; Li et al., 2026). These findings motivate evaluating an acceptance-oriented objective under its deployment acceptance rule, alongside greedy agreement. FLASHLight instead freezes pretrained weights and uses the deployed quantized verifier to select a function-preserving low-bit basis; verifier agreement can improve even when 16-bit-draft reconstruction worsens (Section 4.4). Matched TV isolates the practical contribution of prefix coupling within this quantization design (Appendix C.3).

## 6 LIMITATIONS AND FUTURE WORK

Our evaluation covers two target checkpoints and three draft architectures on RTX 4090 GPUs; EAGLE-3 has only greedy results, including updated optimized-backend throughput. QSD gains vary with acceptance rule and workload and need not increase with batch size or training budget. Broader target–draft pairs, temperatures, proposal strategies, and accelerators require evaluation.

Training-context overlap products approximate accepted-prefix preservation. For EAGLE-3, neither QSD over LK nor range-first ordering has an established advantage; the greedy-chain training/tree-verification mismatch motivates tree-aware objectives. FLASHLight is limited to source scaling, clipping, and rotations, while gains over W4A16 GPTQ depend on batch size and backend. Future work includes richer fusible transformations and hardware-aware precision selection.

## 7 CONCLUSION

Quantization-induced suffix decay in DFlash and DSpark motivates treating low-bit draft quantization as accepted-prefix preservation under the deployed verifier. FLASHLight combines range-first interface calibration with verifier-guided basis optimization while keeping the original target and draft weights frozen. Across six datasets, FLASHLight improves AL over Aligned PTQ under both greedy and stochastic decoding. Under stochastic acceptance, QSD also improves AL and throughput beyond matched position-wise TV. These results support verifier-aware low-bit representation selection over full-precision reconstruction alone.

## AI USE STATEMENT

Generative AI tools were used to assist with manuscript drafting and revision, literature retrieval and discovery, mathematical reasoning and exposition, code development, experiment planning and methodology feedback, and result interpretation. All AI-assisted outputs, including technical claims, mathematical derivations, implementations, experimental configurations, and reported results, were independently reviewed and verified by the authors. The authors take full responsibility for the final content of this work.

## REPRODUCIBILITY STATEMENT

Algorithm 1 specifies range calibration followed by QSD rotation learning; Equations 7 and 8 define QSD and its matched TV baseline. Table 1 presents the acceptance overview, and Figure 6 compares greedy and stochastic throughput. Appendix B provides the absolute TPS summary and per-dataset TPS at B1–B16, together with B1 AL@1024. The matched comparison uses five training seeds for each objective under both greedy and stochastic decoding, with TV and QSD paired by training seed. Table 11 reports paired relative AL gains and their training-seed 95% intervals at batch size one, with up to 1024 new tokens. Appendix A specifies aggregation, while Appendix C.4 provides the matched AL comparison and intervals; Appendix B.2 provides the complete batch-size results. Appendix C.7 adds matched comparisons with FlatQuant-quantized drafts under two W4A4 verifier policies.

For the original four-dataset greedy suite, Table 19 reports macro AL with FLASHLight averaged over training seeds 0, 1, and 2 at the final step-400 checkpoints. The expanded six-dataset throughput measurements use the optimized native INT4 backend (Appendix B); the matched backend optimization control is in Appendix H.3. The AL summaries across five training seeds use the paired-gain aggregation defined in Appendix A.1. Checkpoint and optimization details for the original studies are retained in Tables 2 and 3. The original component, teacher, objective, and ordering comparisons remain in Appendix C; same-prefix, precision-site, and position diagnostics are retained in Appendix D. EAGLE-3 results remain in Appendix I. Native INT4 execution and the additional split-K optimization are described in Appendices H.2 and H.3.

## ACKNOWLEDGMENTS

This work was supported by Samsung Research Funding & Incubation Center of Samsung Electronics under Project Number SRFC-IT2402-15.

This work was supported by the Institute of Information & Communications Technology Planning & Evaluation(IITP) grant funded by the Korea government(MSIT) (RS-2026-25519622).

## REFERENCES

- Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, and James Hensman. QuaRot: Outlier-free 4-bit inference in rotated LLMs. In _Advances in Neural Information Processing Systems_, volume 37, 2024. URL https://proceedings.neurips.cc/paper_files/paper/2024/hash/b5b939436789f76f08b9d0da5e81af7c-Abstract-Conference.html.

- Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. Program synthesis with large language models. _arXiv preprint arXiv:2108.07732_, 2021. URL https://arxiv.org/abs/2108.07732.

- Yoshua Bengio, Nicholas L´eonard, and Aaron Courville. Estimating or propagating gradients through stochastic neurons for conditional computation. _arXiv preprint arXiv:1308.3432_, 2013. URL https://arxiv.org/abs/1308.3432.

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_, 2023. URL https://arxiv.org/abs/2302.01318.

- Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block diffusion for flash speculative decoding. In _Proceedings of the 43rd International Conference on Machine Learning_, 2026. URL https://arxiv.org/abs/2602.06036.

- Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, Yunfan Xiong, Yi Qian, Jiaqi Zhu, Shirong Ma, Xiaokang Zhang, Jiasheng Ye, Qinyu Chen, Chengqi Deng, Jiping Yu, Damai Dai, Zhengyan Zhang, Yixuan Wei, Yixuan Tan, Wenkai Yang, Runxin Xu, Yu Wu, Zhean Xu, Xuanyu Wang, Muyang Chen, Rui Tian, Xiao Bi, Zhewen Hao, Shaoyuan Chen, Huanqi Cao, Wentao Zhang, Anyi Xu, Huishuai Zhang, Dongyan Zhao, and Wenfeng Liang. DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation. _arXiv preprint arXiv:2607.05147_, 2026. URL https://arxiv.org/abs/2607.05147.

- Tri Dao. FlashAttention-2: Faster attention with better parallelism and work partitioning. In _The Twelfth International Conference on Learning Representations_, 2024. URL https://openreview.net/forum?id=mZn2Xyh9Ec.

- Elias Frantar, Saleh Ashkboos, Torsten Hoefler, and Dan Alistarh. GPTQ: Accurate post-training quantization for generative pre-trained transformers. In _The Eleventh International Conference on Learning Representations_, 2023. URL https://arxiv.org/abs/2210.17323.

- Elias Frantar, Roberto L. Castro, Jiale Chen, Torsten Hoefler, and Dan Alistarh. MARLIN: Mixed-precision auto-regressive parallel inference on large language models. In _Proceedings of the 30th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming_, pp. 239–251. Association for Computing Machinery, 2025. doi: 10.1145/3710848.3710871. URL https://doi.org/10.1145/3710848.3710871.

- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The Llama 3 herd of models. _arXiv preprint arXiv:2407.21783_, 2024. URL https://arxiv.org/abs/2407.21783.

- Xing Hu, Yuan Cheng, Zhixuan Chen, Dawei Yang, Jiangyong Yu, Chen Xu, Zhihang Yuan, Zhe Jiang, and Sifan Zhou. OSTQuant: Refining large language model quantization with orthogonal and scaling transformations for better distribution fitting. In _The Thirteenth International Conference on Learning Representations_, 2025. URL https://proceedings.iclr.cc/paper_files/paper/2025/hash/5cebc89b113920dbff7c79854ba765a3-Abstract-Conference.html.

- Huawei. msModelSlim: Adapt rotation. msModelSlim Documentation, 2026. URL https://www.hiascend.com/document/detail/en/mindstudio/2610/TITools/msModelSlim/docs/en/user_guide/quantization_algorithms/outlier_suppression_algorithms/adapt_rotation.md. Accessed 2026-09-26.

- Jaeyeon Kim, Jewon Lee, and Bo-Kyeong Kim. Quantize the target, quantize the drafter: Efficient inference with Qwen3.5-4B, 2026. URL https://arxiv.org/abs/2607.04244.

- Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization. In _The Third International Conference on Learning Representations_, 2015. URL https://arxiv.org/abs/1412.6980.

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_, volume 202 of _Proceedings of Machine Learning Research_, pp. 19274–19286. PMLR, 2023. URL https://proceedings.mlr.press/v202/leviathan23a.html.

- Yucheng Li, Huiqiang Jiang, Yang Xu, Jianxin Yang, Yi Zhang, Yizhong Cao, Yuhao Shen, Fan Zhou, Rui Men, Jianwei Zhang, An Yang, Bowen Yu, Bo Zheng, Fei Huang, Junyang Lin, Dayiheng Liu, and Jingren Zhou. Breaking entropy bounds: Accelerating RL training via MTP with rejection sampling, 2026. URL https://arxiv.org/abs/2606.12370.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems_, volume 38, 2025. URL https://proceedings.neurips.cc/paper_files/paper/2025/hash/c7b5a35ea98b62512a869c19ea7b03cb-Abstract-Conference.html.

- Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s verify step by step. _arXiv preprint arXiv:2305.20050_, 2023. URL https://arxiv.org/abs/2305.20050.

- Yujun Lin, Haotian Tang, Shang Yang, Zhekai Zhang, Guangxuan Xiao, Chuang Gan, and Song Han. QServe: W4A8KV4 quantization and system co-design for efficient LLM serving. In _Proceedings of Machine Learning and Systems_, volume 7, 2025. URL https://proceedings.mlsys.org/paper_files/paper/2025/hash/fbe2b2f74a2ece8070d8fb073717bda6-Abstract-Conference.html.

- Lian Liu, Long Cheng, Haimeng Ren, Zhaohui Xu, Yudong Pan, Mengdi Wang, Xiaowei Li, Yinhe Han, and Ying Wang. COMET: Towards practical W4A4KV4 LLMs serving. In _Proceedings of the 30th ACM International Conference on Architectural Support for Programming Languages and Operating Systems_. Association for Computing Machinery, 2025a. doi: 10.1145/3676641.3716252. URL https://doi.org/10.1145/3676641.3716252.

- Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, and Tijmen Blankevoort. SpinQuant: LLM quantization with learned rotations. In _The Thirteenth International Conference on Learning Representations_, 2025b. URL https://openreview.net/forum?id=ogO6DGE6FZ.

- Alexander Samarin, Sergei Krutikov, Anton Shevtsov, Sergei Skvortsov, Filipp Fisin, and Alexander Golubev. LK losses: Direct acceptance rate optimization for speculative decoding. In _Proceedings of the 43rd International Conference on Machine Learning_, 2026. URL https://arxiv.org/abs/2602.23881.

- Claude E. Shannon. A mathematical theory of communication. _The Bell System Technical Journal_, 27(3):379–423, 1948. doi: 10.1002/j.1538-7305.1948.tb01338.x. URL https://doi.org/10.1002/j.1538-7305.1948.tb01338.x.

- Yuxuan Sun, Ruikang Liu, Haoli Bai, Han Bao, Kang Zhao, Yuening Li, Jiaxin Hu, Xianzhi Yu, Lu Hou, Chun Yuan, Xin Jiang, Wulong Liu, and Jun Yao. FlatQuant: Flatness matters for LLM quantization. In _Proceedings of the 42nd International Conference on Machine Learning_, volume 267 of _Proceedings of Machine Learning Research_, pp. 57587–57613. PMLR, 2025. URL https://proceedings.mlr.press/v267/sun25l.html.

- Bangsheng Tang, Carl Chengyan Fu, Fei Kou, Grigory Sizov, Haoci Zhang, Jason Park, Jiawen Liu, Jie You, Qirui Yang, Sachin Mehta, Shengyong Cai, Xiaodong Wang, Xingyu Liu, Yunlu Li, Yanjun Zhou, Wei Wei, Zhiwei Zhao, Zixi Qi, Adolfo Victoria, Aya Ibrahim, Bram Wasti, Changkyu Kim, Daniel Haziza, Fei Sun, Giancarlo Delfin, Emily Guo, Jialin Ouyang, Jaewon Lee, Jianyu Huang, Jeremy Reizenstein, Lu Fang, Quinn Zhu, Ria Verma, Vlad Mihailescu, Xingwen Guo, Yan Cui, Ye Hu, and Yejin Lee. Efficient speculative decoding for Llama at scale: Challenges and solutions, 2025. URL https://arxiv.org/abs/2508.08192.

- Zaiwen Wen and Wotao Yin. A feasible method for optimization with orthogonality constraints. _Mathematical Programming_, 142(1–2):397–434, 2013. doi: 10.1007/s10107-012-0584-1. URL https://doi.org/10.1007/s10107-012-0584-1.

- Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, and Song Han. SmoothQuant: Accurate and efficient post-training quantization for large language models. In _Proceedings of the 40th International Conference on Machine Learning_, volume 202 of _Proceedings of Machine Learning Research_, pp. 38087–38099. PMLR, 2023. URL https://proceedings.mlr.press/v202/xiao23c.html.

- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_, 2025. URL https://arxiv.org/abs/2505.09388.

- Biao Zhang and Rico Sennrich. Root mean square layer normalization. In _Advances in Neural Information Processing Systems_, volume 32, 2019. URL https://arxiv.org/abs/1910.07467.

- Yudi Zhang, Weilin Zhao, Xu Han, Tiejun Zhao, Wang Xu, Hailong Cao, and Conghui Zhu. Speculative decoding meets quantization: Compatibility evaluation and hierarchical framework design. _arXiv preprint arXiv:2505.22179_, 2025. URL https://arxiv.org/abs/2505.22179.

- Juntao Zhao, Wenhao Lu, Sheng Wang, Lingpeng Kong, and Chuan Wu. QSpec: Speculative decoding with complementary quantization schemes. In _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing_, pp. 4779–4795. Association for Computational Linguistics, 2025. doi: 10.18653/v1/2025.emnlp-main.240. URL https://aclanthology.org/2025.emnlp-main.240/.

- Zhen Zheng, Xiaonan Song, and Chuanjie Liu. MixLLM: LLM quantization with global mixed-precision between output-features and highly-efficient system design. In _Proceedings of Machine Learning and Systems_, volume 8, 2026. URL https://proceedings.mlsys.org/paper_files/paper/2026/hash/a66caa1703fe34705a4368c3014c1966-Abstract-Conference.html.

- Yongchao Zhou, Kaifeng Lyu, Ankit Singh Rawat, Aditya Krishna Menon, Afshin Rostamizadeh, Sanjiv Kumar, Jean-Franc¸ois Kagy, and Rishabh Agarwal. DistillSpec: Improving speculative decoding via knowledge distillation. In _The Twelfth International Conference on Learning Representations_, 2024. URL https://proceedings.iclr.cc/paper_files/paper/2024/file/8766fbc68e1ed1cdef712ce273e0a363-Paper-Conference.pdf.

**Guide to the appendix.** Appendix A documents the experimental protocols and Appendix B gives the complete AL and TPS measurements. Appendix C examines the method’s components, learning objectives, and compatibility with FlatQuant W4A4 drafts under FlatQuant and SpinQuant verifiers. Appendix D analyzes accepted prefixes; the remaining appendices cover fusion, range calibration, rotation learning, runtime, updated EAGLE-3 throughput, and retraining alternatives.

## A EXPERIMENTAL SETUP AND REPORTING CONVENTIONS

This appendix specifies how the comparisons are constructed and how their uncertainty is reported. We distinguish the five-training-seed six-dataset evaluation from the separate three-training-seed diagnostic controls before describing models, data, optimization, and runtime settings.

### A.1 PROTOCOL AND INTERPRETATION

The expanded evaluation covers DFlash and DSpark on MT-Bench, GSM8K, ShareGPT, HumanEval, MATH-500, and MBPP under greedy ( _T_ = 0) and stochastic ( _T_ = 1) decoding. It retains the four established benchmarks and adds mathematical reasoning and code-generation workloads, rather than selecting a different suite for sampling. MBPP evaluation uses the held-out test split; MBPP examples used for calibration, rotation training, and validation come exclusively from MBPP-train. AL is evaluated at B1 with a maximum of 1024 new tokens. The stochastic arm uses standard speculative sampling: a token _x ∼ q_ is accepted with probability min(1 _, p_ ( _x_ ) _/q_ ( _x_ )). Within each matched TV–QSD comparison, verifier supervision, range calibration, trainable rotations, training data and budget, proposal configuration, and backend are held fixed. All W4A4 arms use the same split-K-optimized native INT4 path; W4A16 GPTQ (Marlin) also receives the common target-side optimization.

**Training seeds and AL uncertainty.** Replication is increased from three to five training seeds per objective, yielding five independently trained rotation checkpoints for TV and five for QSD. TV and QSD are paired by training seed within each architecture–dataset–decoding-mode comparison. For training seed _s_, the relative AL gain is _gs_ = 100(ALQSD _,s/_ ALTV _,s −_ 1). Table 11 reports the mean of the five paired gains and a 95% confidence interval across training seeds, separately for each architecture, dataset, and decoding mode. The independent replication unit is the training seed; prompts, tokens, or generation repetitions within a checkpoint do not increase that sample size. These are individual intervals, not simultaneous confidence bounds across all benchmarks. The mean of seed-wise relative gains can differ from the ratio of aggregate AL values in Table 10.

**Throughput and aggregation.** Throughput is reported in tokens/s for B1, B2, B4, B8, and B16. Speedups divide each method’s reported TPS by the baseline TPS in the same architecture, dataset, mode, and batch-size condition. Six-dataset averages give each benchmark equal weight and are computed before rounding. The intervals in Table 11 describe B1 AL, not TPS; no throughput confidence interval is inferred from them. The three-seed controls below are separate diagnostic experiments; their estimates are not pooled with the expanded five-seed comparison.

### A.2 FOUR-DATASET REPORTING CONVENTIONS

The settings in this section describe the original MT-Bench, GSM8K, ShareGPT, and HumanEval experiments and their supporting diagnostics. The expanded six-dataset evaluation is specified separately in Appendix A.1. Unless otherwise stated within these original studies, FLASHLight refers to the range-first QSD configuration, with _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> selected at the initial draft basis _RD,_ 0 and then fixed. FLASHLight AL is averaged over evaluations of the final step-400 checkpoints from training seeds 0, 1, and 2, whereas throughput, latency, and memory are measured using the seed-0 checkpoint. All rotation-optimization runs, including those for comparison objectives and calibration-order ablations, are evaluated at the final checkpoint after 400 updates. Held-out validation loss is recorded only to monitor training progress, not to select checkpoints or seeds. Neither range calibration nor rotation optimization uses test data.

For each architecture, AL is the macro average of the four dataset-level AL values, evaluated with the same W4A4 target on the same 604-turn test split. Single-seed results are marked as screening results. AL values in Tables 19 and 35 are displayed to two decimal places. Recovery is computed from unrounded aggregates, whereas relative AL improvements are computed from the displayed means. ShareGPT evaluation uses revision 8b0048a of https://huggingface.co/datasets/Aeala/ShareGPT_Vicuna_unfiltered.

### A.3 MODELS, CHECKPOINTS, AND EXECUTION SETTINGS

Table 2 summarizes the model, quantization, data, and execution settings for the original three-architecture studies.

Table 2: Model, quantization, data, and execution settings for the original studies. Layer indices follow each implementation.

|Item|DFlash|EAGLE-3|DSpark|
|---|---|---|---|
|Target model|Llama-3.1-8B-Instruct @0e9e39f|Llama-3.1-8B-Instruct @0e9e39f|Qwen3-4B|
|Draft checkpoint / decoding code|z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat @d3af30d; DFlash @94e4abc + local FLASHLight modifications|yuhuili/EAGLE3-LLaMA3.1-Instruct-8B @ada412b; official EAGLE code @cb7e084|deepseek-ai/dspark_qwen3_4b_block7 @3457dff; DeepSpec @005e03b|
|Proposal configuration|Block size 10 (_K_ = 9)|Tree depth 5, top-_k_ 10, verification budget 60|_K_ = 7; Vanilla Markov head (rank 256) + confidence head; threshold 0, no pruning|
|Target feature layer indices|{1, 8, 15, 22, 29} (5×4096 into Wc)|{2, 16, 29} (3×4096 into Wc)|{1, 9, 17, 25, 33} of 36 (5×2560 into Wc)|
|Target quantization|W4A4 SpinQuant, 224 linear operators; asymmetric per-token A4; online Hadamard at the down-projection input|W4A4 SpinQuant, 224 linear operators; asymmetric per-token A4; online Hadamard at the down-projection input|W4A4 SpinQuant, 252 linear operators; symmetric per-token A4|
|Initial draft basis _RD,_0 (= Aligned PTQ)|SpinQuant-style draft rotation learned with a draft-local objective|Random Hadamard _RD_; fixed Hadamard _R_ 2/_R_ 4|Adapt Rotation (msModelSlim (Huawei, 2026)), 820 calibration texts (BF16 target)|
|Draft quantizer (W4 / A4)|Symmetric per-output-channel W4 (MSE scale) / asymmetric per-token A4 (codes 0, . . . , 15); 46 sites|Symmetric per-output-channel W4 (MSE scale) / asymmetric per-token A4 (codes 0, . . . , 15); 8 sites|Symmetric per-output-channel W4 (MSE scale) / symmetric per-token A4 (codes −8, . . . , 7); 46 sites|
|16-bit components in the AL evaluation|Embedding and LM head (shared target weights, bf16); KV cache|Embedding and LM head (fp16); RMSNorm gains; KV cache|bf16: embeddings, LM head, Markov/confidence heads, RMSNorm (gains folded), q/k-norm, RoPE, SDPA, SiLU, residuals, KV cache|
|Range calibration data|_S_: 96 prompts (2<sup>_ν/_4 </sup>lattice search); _S_ re-check and _c_: 178 prompts (GSM8K-train, ShareGPT, MBPP-train)|112-row corpus (GSM8K-train 48, ShareGPT 64): _α_ on 97 rows, _c_ on 40 of them|96 prompts|
|Rotation training / validation data|192 / 88 prompts (GSM8K-train, ShareGPT, MBPP-train) with W4A4-target greedy continuations (max. 512 new tokens)|97 / 15 rows of the 112-row corpus|192 / 88 prompts (GSM8K-train, ShareGPT, MBPP-train) with W4A4-target greedy continuations (max. 512 new tokens)|
|Original test suite (all architectures)|MT-Bench 80×2, GSM8K 200, ShareGPT 80, HumanEval 164 (604 turns); greedy (_T_ = 0), max. 1024 new tokens|||
|AL evaluation backend|Triton W4A4 kernels (target and draft), static-KV/CUDA-graph runtime; bf16|PyTorch fake-quant W4A4 (target and draft); fp16|HF Transformers 4.57.3 + official DeepSpec loop, SDPA, exact INT4 GEMM (int32 acc., fp32 epilogue); bf16|
|Runtime backend (optimized results in Appendices B and I)|native INT4 custom backend|native INT4 custom backend|static-KV + CUDA-graph runtime, native INT4 custom backend (W4A4), FlashAttention 2.8.3 (Dao, 2024)|

For DFlash, the draft-model implementation matches DFlash @94e4abc; the speculative-decoding loop and W4A4 runtime use local FLASHLight modifications. The trainable rotations and calibration settings are summarized in Table 3 of Appendix A.5.

Table 3: QSD rotation-optimization and range-calibration settings for FLASHLight. Source scaling and clipping are selected at the initial draft basis and then fixed while draft rotations are optimized using the quantized verifier’s predictions. _R_ 2 is a per-layer rotation over the attention-head dimension, _R_ 4 is the fixed online Hadamard transform at the down-projection input, and _RC_ is folded into the output side of _Wc_.

|Item|DFlash|EAGLE-3|DSpark|
|---|---|---|---|
|Range during rotation learning|_S_<sup>_⋆_</sup>_, c_<sup>_⋆_</sup> selected at _RD,_0 (fixed)|_α_<sup>_⋆_</sup>_, c_<sup>_⋆_</sup> selected at _RD,_0 (fixed)|_S_<sup>_⋆_</sup>_, c_<sup>_⋆_</sup> selected at _RD,_0 (fixed)|
|Final objective / trainable rotations|QSD vs. W4A4 target; _RD_ (4096<sup>2</sup>) + 5×_R_ 2 (128<sup>2</sup>); _RC_:=_RD_|QSD on draft-chain/W4A4 verifier distributions (target softmax probabilities restricted to the draft vocabulary, without renormalization); _RD_ (4096<sup>2</sup>), embedding blkdiag(_RD, RD_); fixed Hadamard _R_ 2/_R_ 4|QSD vs. W4A4 SpinQuant target; _RD_ (2560<sup>2</sup>) + 5×_R_ 2 (128<sup>2</sup>); _RC_:=_RD_|
|Optimizer / learning rate / update steps|Adam, 2×10<sup>_−_3 </sup>(constant), 400 steps, grad-norm clip 1.0|Adam, 2×10<sup>_−_3 </sup>(constant), 400 steps, grad-norm clip 1.0|Adam, 2×10<sup>_−_3 </sup>(constant), 400 steps, grad-norm clip 1.0|
|Depth horizon / rotation parameterization|_d_=1_.._9 (block 10, slot 0 dropped), Cayley _R_=_RD,_0_D_, _D_=Cay(_A_); _A_=0 (_D_=_I_) init|_d_=1_.._6 (greedy top-1 chain), Cayley _R_=_RD,_0_D_ (_RD,_0: random Hadamard), _D_=Cay(_A_); _A_=0 (_D_=_I_) init|_d_=1_.._7 (block 7), Cayley _R_=_RD,_0_D_, _D_=Cay(_A_); _A_=0 (_D_=_I_) init; fp64 polar at export|
|Rollout / anchors / data split|Teacher-forced; 1 row×32 anchors/step; 192 train / 88 val prompts (×12 anchors); _S_ on 96 prompts, _S_ re-check and _c_ on 178 prompts|Self-rollout of the current quantized draft (greedy chain, target tree logits); 1 row×6 anchors/step; 97 train / 15 val rows (×3 anchors); _α_ on 97 rows, _c_ on 40 rows|Teacher-forced (incl. Markov input); 1 row×32 anchors/step; 192 train / 88 val prompts (×12 anchors); _S, c_ on 96 prompts|
|Checkpoint / seeds|Final step 400 (val. loss logged every 100 steps, not used for selection); seeds 0, 1, 2|Final step 400 (val. loss logged every 100 steps, not used for selection); seeds 0, 1, 2|Final step 400 (val. loss logged every 25 steps, not used for selection); seeds 0, 1, 2|
|Range objective / search budget|_J_ proj of _Wc_ at _RD,_0 (pos_≥_2); _S_: 2<sup>_ν/_4 </sup>coordinate descent from _S_=_I_, 2 passes (81 evals, 36,521 rows), re-checked over 160 fixed _S_ candidates (fp64 ref., 68,990 rows); 10-pt _c_ grid (1.00–0.60)|At _RD,_0: _α_ by RMS-normalized _Wc_-output NMSE (Adam 5×10<sup>_−_3</sup>, 300 steps, <sup>∏︁</sup>_α_=1); _c_ by final hidden-state NMSE vs. 16-bit draft, 11-pt grid (0.50–1.00)|_J_ proj of _Wc_ at _RD,_0 (39,754 rows, pos-0 excluded); 2<sup>_ν/_4</sup> coordinate descent, 2 passes (81 evals) + 10-pt _c_ grid (1.00–0.60)|
|Final scales / clipping / site list|_S_<sup>_⋆_</sup>=(4_,_4_,_2_._83_,_1_._41_,_0_._84); _c_=0_._70 on _Wc_ input only (other 45 sites _c_=1)|_α_<sup>_⋆_</sup>=(1_._52_,_1_._12_,_0_._59); _c_=0_._70 on all 8 A4 sites|_S_<sup>_⋆_</sup>=(9_._51_,_6_._73_,_3_._36_,_2_._83_,_1_._00); _c_=0_._60 on _Wc_ input only (other 45 sites _c_=1)|

### A.4 DISJOINT DATA

For the original DFlash and DSpark four-dataset evaluation, the prompt pools for range calibration, rotation optimization, validation, and evaluation are disjoint at the text level. The two architectures share the same rotation-training and validation prompt pools and the same evaluation file. DSpark calibrates the range on 96 prompts. DFlash uses the same 96-prompt pool for the lattice search over _S_, then re-checks _S_ and selects _c_ on a separate, disjoint set of 178 prompts. Rotation optimization uses 192 prompts; validation for monitoring learning curves uses 88 prompts; evaluation uses 604 turns. For the original-study pools described above, no overlap is detected in any of the 2,928 checks across predefined pool pairs and matching levels. The checks cover exact text, normalized text, source IDs, 64-token prefixes, and containment; token-level checks use the Llama tokenizer.

EAGLE-3 uses 97 rows of a 112-row corpus for both range calibration and rotation optimization, with the remaining 15 rows held out for validation. This corpus does not overlap with the evaluation prompts at the prompt or normalized-text-hash level.

For the additional MBPP evaluation, the test split is disjoint from MBPP-train, which supplies the MBPP examples used for range calibration, rotation training, and validation.

### A.5 FLASHLIGHT OPTIMIZATION SETTINGS

Table 3 summarizes QSD rotation optimization and range calibration for each architecture. Settings for matched comparisons that vary only the objective and for calibration-order ablations are given in the corresponding tables and subsections of Appendix C.

### A.6 CONTROLLED BACKEND EVALUATION PROTOCOL

The controlled split-K experiment in Appendix H.3 uses the earlier four-dataset runtime workload (MT-Bench, GSM8K, ShareGPT, and HumanEval, comprising 604 requests including second turns of MT-Bench) with up to 256 new tokens per request. It compares backend implementations at a fixed checkpoint and uses repeated timing blocks with output-equivalence checks. The six-dataset optimized-backend throughput evaluations are reported separately in Appendix B and Table 36.

## B COMPLETE AL AND THROUGHPUT RESULTS

The main-text speedup figure emphasizes the effect of preserving acceptance during draft quantization. This appendix supplies its absolute measurements: a compact throughput summary followed by the complete per-dataset AL and TPS tables. The matched-objective inference is examined separately in Appendix C.3; backend changes are isolated in Appendix H.3.

### B.1 THROUGHPUT SUMMARY

Table 4 averages the six dataset-level throughputs with equal weight within each architecture, decoding mode, and batch size. These are arithmetic means, not pooled token counts divided by pooled elapsed time.

Table 4: Macro-average throughput (tokens/s) over MT-Bench, GSM8K, HumanEval, ShareGPT, MATH-500, and MBPP. Each cell is the unweighted arithmetic mean of the six dataset rates at the indicated batch size. W4A16 GPTQ uses Marlin.

|Method|B1|B2|B4|B8|B16|
|---|---|---|---|---|---|
|**DFlash — Greedy (_T_ = 0)**||||||
|16-bit draft|401.0|745.7|1281.5|2043.0|2846.0|
|Aligned PTQ|476.0|882.5|1443.8|2158.3|2898.8|
|Range-only|509.2|942.0|1534.2|2285.5|3056.7|
|W4A16 GPTQ|522.8|936.3|1483.3|2110.7|2745.8|
|FLASHLight-TV|542.5|1000.5|1627.5|2423.7|3245.7|
|**FLASHLight-QSD**|546.3|1009.7|1640.7|2448.7|3271.3|
|**DFlash — Stochastic sampling (_T_ = 1)**||||||
|16-bit draft|228.2|419.8|730.8|1157.3|1564.8|
|Aligned PTQ|280.2|509.8|849.7|1265.3|1633.0|
|Range-only|288.8|524.5|867.8|1296.2|1664.7|
|W4A16 GPTQ|293.8|519.0|839.3|1200.5|1496.2|
|FLASHLight-TV|302.0|546.2|904.2|1352.5|1746.8|
|**FLASHLight-QSD**|309.3|563.8|932.8|1399.3|1802.8|
|**DSpark — Greedy (_T_ = 0)**||||||
|16-bit draft|596.3|1164.5|2072.7|3289.0|4793.7|
|Aligned PTQ|670.2|1250.3|2230.8|3342.8|4538.3|
|Range-only|762.8|1423.0|2513.3|3777.5|5129.5|
|W4A16 GPTQ|798.0|1477.3|2523.0|3687.7|4827.3|
|FLASHLight-TV|811.7|1511.7|2669.2|3981.7|5372.3|
|**FLASHLight-QSD**|815.3|1519.3|2686.5|4014.3|5427.0|
|**DSpark — Stochastic sampling (_T_ = 1)**||||||
|16-bit draft|390.2|554.2|1019.0|1716.8|2590.2|
|Aligned PTQ|450.7|585.5|1081.2|1755.2|2520.3|
|Range-only|489.3|635.0|1173.0|1889.8|2686.0|
|W4A16 GPTQ|509.7|664.0|1192.8|1883.3|2638.3|
|FLASHLight-TV|514.8|669.2|1234.0|1993.3|2836.8|
|**FLASHLight-QSD**|531.2|690.8|1275.3|2059.5|2939.2|

### B.2 PER-DATASET MEASUREMENTS

The following tables give all six methods for every architecture, decoding mode, and dataset. AL is evaluated at B1 with up to 1024 new tokens; TPS is reported at all five batch sizes. The 16-bit draft reference uses the same W4A4 target, W4A16 GPTQ uses Marlin, and the W4A4 arms share the optimized native INT4 backend. This presentation separates absolute measurements from the paired five-training-seed AL intervals in Table 11.

Table 5: DFlash, Greedy ( _T_ = 0). AL@1024 is reported at batch size one; B1–B16 report throughput in tokens/s. W4A16 GPTQ uses Marlin.

|Dataset|Method|AL<br>@1024|B1|B2|B4|B8|B16|
|---|---|---|---|---|---|---|---|
||16-bit draft|3.861|350.0|644.0|1086.0|1722.0|2306.0|
||Aligned PTQ|3.423|425.0|780.0|1248.0|1863.0|2380.0|
|MT-Bench|Range-only|3.624|447.0|819.0|1299.0|1956.0|2500.0|
||W4A16 GPTQ|3.793|454.0|807.0|1252.0|1783.0|2221.0|
||FLASHLight-TV|3.832|468.0|855.0|1370.0|2040.0|2582.0|
||**FLASHLight-QSD**|3.845|470.0|860.0|1375.0|2049.0|2596.0|
||16-bit draft|4.187|401.0|758.0|1311.0|2133.0|3041.0|
||Aligned PTQ|3.669|480.0|902.0|1481.0|2266.0|3129.0|
|GSM8K|Range-only|3.931|509.0|959.0|1573.0|2393.0|3297.0|
||W4A16 GPTQ|4.142|526.0|953.0|1518.0|2213.0|2951.0|
||FLASHLight-TV|4.256|556.0|1039.0|1696.0|2581.0|3550.0|
||**FLASHLight-QSD**|4.308|563.0|1051.0|1714.0|2607.0|3570.0|
||16-bit draft|5.061|487.0|876.0|1485.0|2311.0|3137.0|
||Aligned PTQ|4.286|558.0|1002.0|1621.0|2356.0|3098.0|
|HumanEval|Range-only|4.708|608.0|1088.0|1751.0|2532.0|3284.0|
||W4A16 GPTQ|5.012|631.0|1097.0|1714.0|2380.0|3019.0|
||FLASHLight-TV|4.962|644.0|1149.0|1841.0|2669.0|3474.0|
||**FLASHLight-QSD**|5.001|651.0|1160.0|1856.0|2694.0|3503.0|
||16-bit draft|3.906|340.0|632.0|1094.0|1718.0|2367.0|
||Aligned PTQ|3.475|417.0|771.0|1273.0|1862.0|2481.0|
|ShareGPT|Range-only|3.683|437.0|808.0|1329.0|1947.0|2566.0|
||W4A16 GPTQ|3.850|444.0|800.0|1278.0|1771.0|2274.0|
||FLASHLight-TV|3.854|459.0|848.0|1389.0|2039.0|2694.0|
||**FLASHLight-QSD**|3.886|459.0|854.0|1400.0|2055.0|2713.0|
||16-bit draft|4.657|367.0|695.0|1197.0|1986.0|2809.0|
||Aligned PTQ|3.797|427.0|803.0|1318.0|2029.0|2783.0|
||Range-only|4.338|470.0|881.0|1439.0|2231.0|3074.0|
|MATH-500|W4A16 GPTQ|4.587|478.0|869.0|1388.0|2052.0|2718.0|
||FLASHLight-TV|4.637|503.0|944.0|1544.0|2384.0|3265.0|
||**FLASHLight-QSD**|4.679|505.0|948.0|1546.0|2399.0|3298.0|
||16-bit draft|4.831|461.0|869.0|1516.0|2388.0|3416.0|
||Aligned PTQ|4.234|549.0|1037.0|1722.0|2574.0|3522.0|
|MBPP|Range-only|4.534|584.0|1097.0|1814.0|2654.0|3619.0|
||W4A16 GPTQ|4.777|604.0|1092.0|1750.0|2465.0|3292.0|
||FLASHLight-TV|4.820|625.0|1168.0|1925.0|2829.0|3909.0|
||**FLASHLight-QSD**|4.844|630.0|1185.0|1953.0|2888.0|3948.0|

Table 6: DFlash, Stochastic sampling ( _T_ = 1). AL@1024 is reported at batch size one; B1–B16 report throughput in tokens/s. W4A16 GPTQ uses Marlin.

|Dataset|Method|AL<br>@1024|B1|B2|B4|B8|B16|
|---|---|---|---|---|---|---|---|
||16-bit draft|1.797|199.0|359.0|611.0|951.0|1308.0|
||Aligned PTQ|1.691|247.0|441.0|725.0|1052.0|1339.0|
||Range-only|1.700|250.0|445.0|728.0|1079.0|1348.0|
|MT-Bench|W4A16 GPTQ|1.799|251.0|442.0|706.0|991.0|1211.0|
||FLASHLight-TV|1.722|257.0|457.0|750.0|1104.0|1392.0|
||**FLASHLight-QSD**|1.747|261.0|469.0|767.0|1147.0|1426.0|
||16-bit draft|2.028|219.0|402.0|711.0|1140.0|1571.0|
||Aligned PTQ|1.892|269.0|493.0|824.0|1266.0|1690.0|
|GSM8K|Range-only|1.929|279.0|509.0|851.0|1293.0|1727.0|
||W4A16 GPTQ|2.015|280.0|496.0|809.0|1174.0|1541.0|
||FLASHLight-TV|1.978|288.0|522.0|876.0|1343.0|1788.0|
||**FLASHLight-QSD**|2.033|291.0|533.0|893.0|1373.0|1812.0|
||16-bit draft|2.545|283.0|524.0|902.0|1407.0|1852.0|
||Aligned PTQ|2.422|342.0|619.0|1026.0|1500.0|1933.0|
|HumanEval|Range-only|2.456|359.0|640.0|1053.0|1536.0|1946.0|
||W4A16 GPTQ|2.540|366.0|640.0|1033.0|1467.0|1843.0|
||FLASHLight-TV|2.610|382.0|681.0|1120.0|1625.0|2067.0|
||**FLASHLight-QSD**|2.740|391.0|711.0|1167.0|1708.0|2186.0|
||16-bit draft|1.721|188.0|351.0|605.0|966.0|1293.0|
||Aligned PTQ|1.614|238.0|437.0|727.0|1083.0|1402.0|
|ShareGPT|Range-only|1.633|241.0|439.0|726.0|1082.0|1411.0|
||W4A16 GPTQ|1.717|246.0|433.0|698.0|999.0|1231.0|
||FLASHLight-TV|1.657|246.0|450.0|744.0|1115.0|1448.0|
||**FLASHLight-QSD**|1.682|255.0|463.0|766.0|1140.0|1480.0|
||16-bit draft|2.003|210.0|387.0|680.0|1082.0|1505.0|
||Aligned PTQ|1.835|257.0|468.0|786.0|1195.0|1578.0|
|MATH-500|Range-only|1.889|264.0|486.0|814.0|1208.0|1571.0|
||W4A16 GPTQ|1.958|270.0|475.0|774.0|1106.0|1427.0|
||FLASHLight-TV|1.899|274.0|502.0|838.0|1278.0|1643.0|
||**FLASHLight-QSD**|1.962|283.0|516.0|860.0|1311.0|1700.0|
||16-bit draft|2.457|270.0|496.0|876.0|1398.0|1860.0|
||Aligned PTQ|2.301|328.0|601.0|1010.0|1496.0|1856.0|
||Range-only|2.371|340.0|628.0|1035.0|1579.0|1985.0|
|MBPP|W4A16 GPTQ|2.479|350.0|628.0|1016.0|1466.0|1724.0|
||FLASHLight-TV|2.441|365.0|665.0|1097.0|1650.0|2143.0|
||**FLASHLight-QSD**|2.492|375.0|691.0|1144.0|1717.0|2213.0|

Table 7: DSpark, Greedy ( _T_ = 0). AL@1024 is reported at batch size one; B1–B16 report throughput in tokens/s. W4A16 GPTQ uses Marlin.

|Dataset|Method|AL<br>@1024|B1|B2|B4|B8|B16|
|---|---|---|---|---|---|---|---|
||16-bit draft|4.866|512.0|991.0|1717.0|2703.0|3827.0|
||Aligned PTQ|3.836|562.0|1035.0|1830.0|2687.0|3533.0|
|MT-Bench|Range-only|4.525|650.0|1201.0|2039.0|3069.0|4037.0|
||W4A16 GPTQ|4.824|680.0|1239.0|2085.0|3009.0|3853.0|
||FLASHLight-TV|4.757|689.0|1262.0|2187.0|3226.0|4309.0|
||**FLASHLight-QSD**|4.760|691.0|1267.0|2191.0|3235.0|4310.0|
||16-bit draft|5.041|674.0|1322.0|2378.0|3798.0|5678.0|
||Aligned PTQ|4.106|770.0|1440.0|2585.0|3931.0|5505.0|
|GSM8K|Range-only|4.704|873.0|1629.0|2909.0|4403.0|6137.0|
||W4A16 GPTQ|5.014|905.0|1678.0|2895.0|4270.0|5756.0|
||FLASHLight-TV|5.011|930.0|1735.0|3091.0|4665.0|6469.0|
||**FLASHLight-QSD**|5.055|939.0|1752.0|3118.0|4695.0|6507.0|
||16-bit draft|4.813|636.0|1244.0|2226.0|3485.0|5147.0|
||Aligned PTQ|3.817|685.0|1280.0|2297.0|3408.0|4750.0|
|HumanEval|Range-only|4.486|806.0|1505.0|2674.0|3964.0|5467.0|
||W4A16 GPTQ|4.778|845.0|1566.0|2692.0|3891.0|5190.0|
||FLASHLight-TV|4.736|854.0|1592.0|2824.0|4172.0|5739.0|
||**FLASHLight-QSD**|4.777|856.0|1594.0|2836.0|4185.0|5750.0|
||16-bit draft|4.635|470.0|920.0|1652.0|2627.0|3879.0|
||Aligned PTQ|3.610|519.0|972.0|1739.0|2615.0|3636.0|
|ShareGPT|Range-only|4.311|599.0|1120.0|1993.0|2997.0|4107.0|
||W4A16 GPTQ|4.598|631.0|1172.0|2015.0|2954.0|3924.0|
||FLASHLight-TV|4.545|638.0|1193.0|2118.0|3198.0|4384.0|
||**FLASHLight-QSD**|4.563|639.0|1194.0|2120.0|3205.0|4384.0|
||16-bit draft|5.115|633.0|1231.0|2209.0|3517.0|5139.0|
||Aligned PTQ|4.181|745.0|1382.0|2494.0|3735.0|5088.0|
|MATH-500|Range-only|4.797|815.0|1519.0|2713.0|4038.0|5490.0|
||W4A16 GPTQ|5.086|849.0|1573.0|2703.0|3946.0|5195.0|
||FLASHLight-TV|5.081|869.0|1619.0|2899.0|4300.0|5777.0|
||**FLASHLight-QSD**|5.109|874.0|1630.0|2915.0|4368.0|5886.0|
||16-bit draft|4.626|653.0|1279.0|2254.0|3604.0|5092.0|
||Aligned PTQ|3.724|740.0|1393.0|2440.0|3681.0|4718.0|
|MBPP|Range-only|4.233|834.0|1564.0|2752.0|4194.0|5539.0|
||W4A16 GPTQ|4.575|878.0|1636.0|2748.0|4056.0|5046.0|
||FLASHLight-TV|4.533|890.0|1669.0|2896.0|4329.0|5556.0|
||**FLASHLight-QSD**|4.550|893.0|1679.0|2939.0|4398.0|5725.0|

Table 8: DSpark, Stochastic sampling ( _T_ = 1). AL@1024 is reported at batch size one; B1–B16 report throughput in tokens/s. W4A16 GPTQ uses Marlin.

|Dataset|Method|AL<br>@1024|B1|B2|B4|B8|B16|
|---|---|---|---|---|---|---|---|
||16-bit draft|1.843|299.0|422.0|768.0|1279.0|1857.0|
||Aligned PTQ|1.670|353.0|458.0|835.0|1334.0|1865.0|
||Range-only|1.729|370.0|480.0|874.0|1393.0|1936.0|
|MT-Bench|W4A16 GPTQ|1.848|381.0|497.0|886.0|1381.0|1840.0|
||FLASHLight-TV|1.817|391.0|507.0|923.0|1466.0|2038.0|
||**FLASHLight-QSD**|1.864|400.0|520.0|950.0|1506.0|2094.0|
||16-bit draft|2.269|433.0|617.0|1121.0|1950.0|2933.0|
||Aligned PTQ|2.045|498.0|647.0|1203.0|1984.0|2918.0|
|GSM8K|Range-only|2.181|546.0|709.0|1317.0|2159.0|3167.0|
||W4A16 GPTQ|2.298|573.0|746.0|1318.0|2104.0|3049.0|
||FLASHLight-TV|2.262|576.0|747.0|1382.0|2265.0|3295.0|
||**FLASHLight-QSD**|2.334|595.0|773.0|1434.0|2349.0|3443.0|
||16-bit draft|2.565|446.0|637.0|1180.0|1944.0|3022.0|
||Aligned PTQ|2.213|496.0|649.0|1204.0|1934.0|2811.0|
|HumanEval|Range-only|2.396|551.0|721.0|1335.0|2142.0|3066.0|
||W4A16 GPTQ|2.537|583.0|765.0|1379.0|2165.0|3046.0|
||FLASHLight-TV|2.493|585.0|764.0|1417.0|2271.0|3292.0|
||**FLASHLight-QSD**|2.567|602.0|787.0|1457.0|2337.0|3382.0|
||16-bit draft|1.705|270.0|384.0|711.0|1199.0|1861.0|
||Aligned PTQ|1.524|328.0|426.0|785.0|1286.0|1851.0|
|ShareGPT|Range-only|1.616|344.0|447.0|824.0|1337.0|1941.0|
||W4A16 GPTQ|1.691|352.0|458.0|839.0|1326.0|1892.0|
||FLASHLight-TV|1.667|367.0|478.0|884.0|1428.0|2049.0|
||**FLASHLight-QSD**|1.731|378.0|491.0|911.0|1474.0|2123.0|
||16-bit draft|2.321|437.0|621.0|1144.0|1931.0|2932.0|
||Aligned PTQ|2.114|514.0|670.0|1243.0|2022.0|2950.0|
|MATH-500|Range-only|2.224|551.0|716.0|1329.0|2152.0|3122.0|
||W4A16 GPTQ|2.312|573.0|747.0|1350.0|2150.0|3079.0|
||FLASHLight-TV|2.290|577.0|752.0|1391.0|2265.0|3283.0|
||**FLASHLight-QSD**|2.346|594.0|773.0|1430.0|2319.0|3355.0|
||16-bit draft|2.284|456.0|644.0|1190.0|1998.0|2936.0|
||Aligned PTQ|2.054|515.0|663.0|1217.0|1971.0|2727.0|
||Range-only|2.112|574.0|737.0|1359.0|2156.0|2884.0|
|MBPP|W4A16 GPTQ|2.297|596.0|771.0|1385.0|2174.0|2924.0|
||FLASHLight-TV|2.288|593.0|767.0|1407.0|2265.0|3064.0|
||**FLASHLight-QSD**|2.476|618.0|801.0|1470.0|2372.0|3238.0|

## C ABLATIONS AND LEARNING-SIGNAL CONTROLS

We first separate the effects of range calibration and rotation learning, then examine verifier supervision and the objective, and finally test calibration order. This sequence distinguishes the value of the full method from QSD’s additional contribution over matched TV. The three-training-seed four-dataset controls follow the data splits, checkpoints, and reporting conventions in Appendix A. Evaluation uncertainty is reported as 95% intervals from a paired prompt-cluster bootstrap (10,000 resamples), with conversations as clusters for MT-Bench and prompt stems for ShareGPT. Their training-seed variability is reported separately using _t_ intervals with 2 degrees of freedom over paired differences across the three seeds. The five-training-seed objective comparison follows Appendix A.1.

### C.1 COMPONENT ABLATION

Table 9 reports the effects of applying source scaling, clipping, and rotation optimization to Aligned PTQ, individually or in combination. Scaling and clipping use FLASHLight’s _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> for each architecture. DFlash and DSpark clip only the feature-projection input ( _c_<sup>_⋆_</sup> = 0.7 and 0.6, respectively), whereas EAGLE-3 applies a shared _c_<sup>_⋆_</sup> = 0.7 to 8 A4 sites. Range-only applies _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> at the initial draft basis _RD,_ 0 without further rotation optimization. QSD rotation-only optimizes rotations with QSD at _S_ = _I, c_ = 1 and evaluates them under the same conditions, corresponding to the training stage of rotation-first. It is therefore a component ablation, not a FLASHLight checkpoint with its range calibration removed. Re-evaluating DFlash Aligned PTQ in the same harness reproduces the outputs, cycle counts, and accepted prefixes of all 604 turns from the run in Table 19.

Table 9: Component ablation: Avg. AL (recovery relative to the 16-bit draft reference, %). Within each architecture, all rows use the same W4A4 target and evaluation prompts as Tables 19 and 35. _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> are the FLASHLight range settings for that architecture.<sup>_a_</sup> Mean over three training seeds; _b_ exploratory screening with seed 0 only. The bottom two rows report per-seed Avg. AL differences for FLASHLight _−_ Range-only and their mean with the seed _t_ interval (2 degrees of freedom). Bold marks the highest value among W4A4 draft configurations for each architecture.

|Configuration|_S_|_c_|Rotation learning|DFlash|EAGLE-3|DSpark|
|---|---|---|---|---|---|---|
|W4A4 target / 16-bit draft|–|–|–|4.257 (100.0)|5.206 (100.0)|4.878 (100.0)|
|Aligned PTQ|_I_|1|–|3.720 (87.4)|4.342 (83.4)|3.859 (79.1)|
|Scaling only|_S_<sup>_⋆_</sup>|1|–|3.974 (93.4)|4.540 (87.2)|4.571 (93.7)|
|Clipping only|_I_|_c_<sup>_⋆_</sup>|–|3.813 (89.6)|4.512 (86.7)|4.266 (87.5)|
|Range-only|_S_<sup>_⋆_</sup>|_c_<sup>_⋆_</sup>|–|4.004 (94.1)|4.862 (93.4)|4.609 (94.5)|
|QSD rotation-only|_I_|1|QSD at _S_=_I, c_=1|3.861 (90.7)<sup>_a_</sup>|4.728 (90.8)<sup>_b_</sup>|4.156 (85.2)<sup>_b_</sup>|
|FLASHLight (range-first QSD)|_S_<sup>_⋆_</sup>|_c_<sup>_⋆_</sup>|QSD at _S_<sup>_⋆_</sup>_, c_<sup>_⋆_</sup>|**4.158 (97.7)**<sup>_a_</sup>|**5.019 (96.4)**<sup>_a_</sup>|**4.742 (97.2)**<sup>_a_</sup>|
|FLASHLight_−_Range-only, seed 0/1/2||||+0_._142/+0_._161/+0_._160|+0_._191/+0_._145/+0_._137|+0_._141/+0_._125/+0_._133|
|Mean [seed _t_ interval]||||+0_._154 [+0_._127_,_ +0_._181]|+0_._158 [+0_._086_,_ +0_._229]|+0_._133 [+0_._114_,_ +0_._153]|

For all three architectures, AL point estimates increase from QSD rotation-only to Range-only to FLASHLight. Range-only closes 53%, 60%, and 74% of the AL gap between Aligned PTQ and the 16-bit draft reference on DFlash, EAGLE-3, and DSpark, respectively, where the fraction closed is (AL _−_ ALPTQ) _/_ (ALREF _−_ ALPTQ). Optimizing rotations with QSD under the same calibrated range parameters increases these fractions to 82%, 78%, and 87%.

With the calibrated range parameters fixed, rotation optimization adds +0.154 AL on DFlash, +0.158 on EAGLE-3, and +0.133 on DSpark. The increment is positive for every seed in all three architectures, and each seed _t_ interval excludes zero. For DSpark, the 95% paired prompt-cluster bootstrap interval (10,000 resamples) for this increment is [+0.120 _,_ +0.146]. FLASHLight’s per-seed Avg. AL values are 4.750, 4.734, and 4.742 (mean 4.742, across-seed standard deviation 0.008). For DFlash and DSpark, scaling alone yields most of the AL increase achieved by Range-only (scaling only: 3.974 and 4.571; Range-only: 4.004 and 4.609). For EAGLE-3, scaling and clipping yield similar improvements when applied individually (4.540 and 4.512), while their combination reaches 4.862.

### C.2 GREEDY TEACHER AND REPRESENTATION CONTROLS

**Why verifier guidance matters.** Under matched training conditions with a TV objective, replacing the 16-bit-draft teacher with the deployed W4A4 verifier increases DFlash Avg. AL from 4.085 to 4.135 (paired difference +0.050; Table 13). Only the teacher changes; the initial rotation, range, training prompts, anchor normalization, and update budget are held fixed. The corresponding teacher advantage is not observed with KL (Appendix C.5).

**What the learned representation preserves.** In the controlled DFlash probe (Section 2.2), FLASHLight improves verifier agreement despite moving farther from the 16-bit draft outputs. For mean-centered logits **u** of the 16-bit draft and **w** of each W4A4 configuration, logit distance is _∥_ **w** _−_ **u** _∥_ 2 _/∥_ **u** _∥_ 2. Relative to Range-only, this distance, averaged over nine positions and then equally across datasets, increases from 0.302 to 0.314. At _d_ = 9, however, soft overlap over the full vocabulary (Equation 6) increases from 0.174 to 0.198, top-1 agreement from 0.222 to 0.235, and the sign-flip rate falls from 0.291 to 0.254 (Figure 2c). These controls show that reconstructing the 16-bit draft is not the right optimization target: verifier agreement can improve even as reconstruction worsens.

**Other controls.** With the same QSD objective, range-first yields a DFlash AL gain of +0.045 over rotation-first, which optimizes rotations at _S_ = _I, c_ = 1 before calibrating the range (Table 16). DSpark shows the same direction, but the difference is not established. In matched DFlash comparisons, QSD also achieves higher AL than the matched anchor-normalized LK, KL, and CE objectives, as well as TV/KL objectives that use the 16-bit draft rather than the verifier as the teacher (Samarin et al., 2026). Table 12 reports the complete matched-objective greedy control, including its smaller QSD–TV difference. The stochastic comparison in Appendix C.3 evaluates the same objective distinction under full-distribution acceptance and shows additional AL and TPS gains. Tables 13 and 16 report the teacher and ordering controls separately.

### C.3 QSD VERSUS MATCHED POSITION-WISE TV

The matched position-wise baseline is

$$L_{\text{TVan}} = \frac{1}{N} \sum_{i \in I_+} \frac{1}{K_i} \sum_{d=1}^{K_i} (1 - a_{i,d}). \tag{8}$$

Here “an” denotes anchor normalization. The baseline shares QSD’s verifier, anchors, normalization, range calibration, trainable rotations, and training budget, so the comparison isolates the objective’s prefix coupling.

**Why compare both acceptance rules?** Standard stochastic speculative sampling has expected single-token acceptance 1 _−_ TV( _p, q_ ) at a common context (Leviathan et al., 2023; Zhou et al., 2024). Matched TV therefore directly optimizes this local acceptance signal; the QSD comparison tests the added value of coupling these signals over prefixes. Greedy verification tests top-1 agreement instead, so probability changes can affect the two criteria differently. Mode-dependent benefits of acceptance-oriented training are also reported by Samarin et al. (2026); that work compares its hybrid acceptance objective with KL, whereas our control directly compares QSD with position-wise TV in the same W4A4 rotation-learning setup.

**Acceptance and throughput.** The comparison covers both decoding modes on all six datasets, with five training seeds per objective. Mean QSD–TV AL improvements are positive in all 12 settings under each mode. Sampling gains range from 1.44 to 8.21%, compared with 0.05–1.21% under greedy decoding, and are larger in all 12 matched architecture–dataset settings (Table 11). The individual intervals quantify uncertainty in each setting: DFlash/MATH-500 sampling gives +3.44% [+0.40 _,_ +6.48], whereas DFlash/MT-Bench gives +1.44% [ _−_ 0.85 _,_ +3.73]. All dataset-level means and intervals are reported together below. This result identifies where prefix coupling contributes most clearly beyond position-wise acceptance optimization. The reported TPS improves by 1.0–5.8% in all 60 sampling architecture–dataset–batch conditions (Appendix B).

### C.4 MATCHED AL VALUES AND TRAINING-SEED INTERVALS

Table 10 reports the aggregate AL values for both objectives. Table 11 reports mean paired relative gains and uncertainty across the five training seeds. The two summaries are distinct: a mean of ratios need not equal a ratio of means, and no confidence interval is reconstructed from rounded AL.

Figure 7: Relative AL improvement of FLASHLight-QSD over matched FLASHLight-TV at B1 with up to 1024 new tokens. Points show the mean paired relative gain across five training seeds; bars show individual 95% confidence intervals. Greedy and stochastic results are paired by architecture and dataset; these are AL, not TPS, intervals.

Table 10: Matched FLASHLight-TV and FLASHLight-QSD accepted length (AL@1024, batch size one) across six datasets. TV and QSD denote objectives within the same FLASHLight setup. The corresponding seed-level relative-gain intervals are reported separately in Table 11.

|Dataset|Greedy (_T_ = 0)||Sampling (_T_ = 1)||
|---|---|---|---|---|
||TV|QSD|TV|QSD|
|**DFlash**|||||
|MT-Bench|3.832|3.845|1.722|1.747|
|GSM8K|4.256|4.308|1.978|2.033|
|HumanEval|4.962|5.001|2.610|2.740|
|ShareGPT|3.854|3.886|1.657|1.682|
|MATH-500|4.637|4.679|1.899|1.962|
|MBPP|4.820|4.844|2.441|2.492|
|**DSpark**|||||
|MT-Bench|4.757|4.760|1.817|1.864|
|GSM8K|5.011|5.055|2.262|2.334|
|HumanEval|4.736|4.777|2.493|2.567|
|ShareGPT|4.545|4.563|1.667|1.731|
|MATH-500|5.081|5.109|2.290|2.346|
|MBPP|4.533|4.550|2.288|2.476|

Table 11: Mean paired relative AL gain of FLASHLight-QSD over FLASHLight-TV (100(ALQSD _/_ ALTV _−_ 1), in %) and individual 95% confidence intervals over five training seeds. This table concerns AL@1024 at batch size one (B1), not TPS. Seed-level relative-gain means need not equal the ratios of rounded aggregate AL values in Table 10.

|Dataset|Greedy (_T_ = 0)|Sampling (_T_ = 1)|
|---|---|---|
|**DFlash**|||
|MT-Bench|+0_._32 [ _−_ 0_._04_,_ +0_._68]|+1_._44 [ _−_ 0_._85_,_ +3_._73]|
|GSM8K|+1_._21 [+0_._94_,_ +1_._48]|+2_._81 [+0_._42_,_ +5_._20]|
|HumanEval|+0_._80 [+0_._41_,_ +1_._19]|+5_._52 [ _−_ 1_._20_,_ +12_._24]|
|ShareGPT|+0_._81 [+0_._66_,_ +0_._96]|+1_._50 [+0_._25_,_ +2_._75]|
|MATH-500|+0_._91 [ _−_ 0_._12_,_ +1_._94]|+3_._44 [+0_._40_,_ +6_._48]|
|MBPP|+0_._50 [+0_._18_,_ +0_._82]|+2_._40 [ _−_ 0_._95_,_ +5_._75]|
|**DSpark**|||
|MT-Bench|+0_._05 [ _−_ 0_._15_,_ +0_._25]|+2_._59 [+0_._58_,_ +4_._60]|
|GSM8K|+0_._86 [+0_._68_,_ +1_._04]|+3_._24 [ _−_ 0_._50_,_ +6_._98]|
|HumanEval|+0_._85 [+0_._48_,_ +1_._22]|+3_._00 [+0_._25_,_ +5_._75]|
|ShareGPT|+0_._39 [+0_._23_,_ +0_._55]|+3_._85 [+1_._84_,_ +5_._86]|
|MATH-500|+0_._57 [ _−_ 0_._08_,_ +1_._22]|+2_._47 [+0_._78_,_ +4_._16]|
|MBPP|+0_._38 [+0_._11_,_ +0_._65]|+8_._21 [+4_._12_,_ +12_._30]|

### C.5 EFFECT OF THE ROTATION LEARNING SIGNAL

To compare learning signals without changing the range or training conditions, we fix the range-first setup on DFlash and vary only the rotation-learning objective. All configurations use the same initial basis _RD,_ 0, source scales _S_<sup>_⋆_</sup> , feature-projection clipping _c_<sup>_⋆_</sup> = 0.7, training rows and anchors within each seed, and 400 Adam updates at a learning rate of 2 _×_ 10<sup>_−_3</sup> . The matched objectives are normalized per anchor, giving valid anchors equal weight as in QSD. LKan ( _γ_ = 0.8, 1), TVan, KLan, and CEan, together with DTVan and DKLan, which use the 16-bit draft distribution _q_<sup>16</sup> as teacher, are defined in Equation 45 of Appendix G.5. Overlap and KL are computed over the full vocabulary without renormalization. TVan uses the same anchor weighting and position-wise overlaps as QSD, but without prefix coupling. DTVan and DKLan use the draft distribution, rather than verifier distributions or greedy-token labels, as their supervision target. Pooled LK ( _γ_ = 0.8) from Equation 44, which lacks per-anchor normalization, is included as a reference row. LK objectives are used only for comparison, not as FLASHLight’s training objective.

Table 12: Matched objective comparison on DFlash (range-first). The teacher is the W4A4 verifier distribution ( _p_ ), the verifier’s greedy token ( _y_ ), or the 16-bit draft distribution ( _q_<sup>16</sup> ). ∆ is the three-seed mean of the paired Avg. AL difference (comparison objective minus QSD); intervals are seed _t_ intervals (2 degrees of freedom), and _n>_ counts seeds with higher AL than QSD. _S_ 9 is the fraction of cycles accepting all 9 draft tokens among those whose verification horizon is not truncated by EOS or the generation limit; _A_<sup>¯</sup> 7:9 is the mean of _A_<sup>ˆ︁</sup> 7– _A_<sup>ˆ︁</sup> 9. Both are three-seed means of dataset-macro averages. Train reports mean training time per run on a single RTX 4090. Pooled LK is a reference row with different anchor normalization. Bold marks the maximum in the Mean, Recovery, _S_ 9, and _A_<sup>¯</sup> 7:9 columns.

|Objective|Teacher|Seed 0|Seed 1|Seed 2|Mean|Recovery (%)|∆ vs. QSD|Seed _t_ interval|_n>_|_S_ 9|_A_<sup>¯</sup> 7:9|Train (min)|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|QSD|_p_|4.146|4.165|4.164|**4.158**|**97.7**|–|–|–|**.089**|.731|37.4|
|TVan|_p_|4.132|4.127|4.147|4.135|97.1|_−_ 0_._ 023|[ _−_ 0_._ 055_,_ +0_._ 009]|0/3|.088|**.733**|37.4|
|LKan, _γ_ = 1|_p_|4.100|4.125|4.096|4.107|96.5|_−_ 0_._ 051|[ _−_ 0_._ 088_, −_ 0_._ 014]|0/3|.083|.722|37.4|
|LKan, _γ_ = 0_._ 8|_p_|4.099|4.117|4.088|4.101|96.3|_−_ 0_._ 057|[ _−_ 0_._ 099_, −_ 0_._ 016]|0/3|.082|.722|37.6|
|KLan|_p_|4.074|4.083|4.069|4.075|95.7|_−_ 0_._ 083|[ _−_ 0_._ 111_, −_ 0_._ 055]|0/3|.080|.717|37.4|
|CEan|_y_|3.991|4.065|4.085|4.047|95.1|_−_ 0_._ 111|[ _−_ 0_._ 208_, −_ 0_._ 014]|0/3|.076|.712|37.4|
|DTVan|_q_<sup>16</sup>|4.090|4.082|4.082|4.085|96.0|_−_ 0_._ 073|[ _−_ 0_._ 112_, −_ 0_._ 035]|0/3|.081|.719|40.1|
|DKLan|_q_<sup>16</sup>|4.086|4.063|4.065|4.071|95.6|_−_ 0_._ 087|[ _−_ 0_._ 146_, −_ 0_._ 028]|0/3|.079|.715|40.2|
|Pooled LK, _γ_ = 0_._ 8 (reference)|_p_|4.119|4.121|4.068|4.102|96.4|_−_ 0_._ 056|[ _−_ 0_._ 145_,_ +0_._ 033]|0/3|.080|.717|37.4|

QSD achieves the highest mean AL in the matched comparison (Table 12). LKan ( _γ_ = 0.8, 1), KLan, CEan, and both 16-bit-draft-teacher objectives yield lower AL than QSD in all three seeds, with seed _t_ intervals excluding zero. TVan, which averages individual overlaps without prefix coupling, also yields lower AL in every seed, but its difference from QSD ( _−_ 0.023) is not statistically resolved (Table 12).

The TVan minus LKan ( _γ_ = 0.8) difference of +0.034 ([ _−_ 0.026 _,_ +0.095]) is likewise not resolved with three seeds. At the level of point estimates, this contrast accounts for about 60% of the difference between QSD and LKan. These greedy controls and the stochastic comparison in Appendix C.3 evaluate different acceptance rules. The latter isolates prefix coupling under full-distribution verification: QSD improves AL and throughput over TV with the same verifier supervision and inference backend.

On DFlash, the observed difference due to anchor normalization is small: LKan ( _γ_ = 0.8) minus pooled LK is _−_ 0.002 (bootstrap interval [ _−_ 0.010 _,_ +0.008]; seed _t_ interval [ _−_ 0.051 _,_ +0.048]). The additional teacher forward pass in the 16-bit-draft-teacher configurations increases per-step training time by a factor of about 1.15 (3.08 s vs. 2.67 s). The remaining matched configurations have nearly identical per-run training times (37.4–37.6 min) and peak memory allocations (15.1–15.3 GiB).

**Verifier teacher versus 16-bit-draft teacher.** Table 13 presents a 2 _×_ 2 comparison of teacher (the W4A4 verifier distribution _p_ or the 16-bit draft distribution _q_<sup>16</sup> ) and divergence (TV or KL). Within each seed, the four configurations share training rows, anchors, and initialization, allowing paired teacher comparisons. Under TV, the verifier teacher improves Avg. AL by +0.050 over the 16-bit-draft teacher; the difference is positive in all three seeds and its seed _t_ interval excludes zero. Under KL, the teacher-difference estimate is +0.004, which is not statistically resolved. The difference between the two teacher effects, +0.046, is also not statistically resolved (Table 13). With the verifier teacher, TV exceeds KL by +0.060; with the 16-bit-draft teacher, the difference between divergences is not resolved. These comparisons support a benefit from verifier supervision under the overlap-based objective, but do not establish such a benefit under KL.

Table 13: Teacher _×_ divergence comparison on DFlash (range-first, three-seed mean Avg. AL). Differences are means of within-seed paired differences; brackets give seed _t_ intervals (2 degrees of freedom), and parentheses give the number of seeds with a positive difference.

|Divergence|Verifier teacher _p_|16-bit-draft teacher _q_<sup>16</sup>|Verifier _−_ 16-bit draft|
|---|---|---|---|
|TV|4.135|4.085|+0_._050 [+0_._018_,_ +0_._082] (3/3)|
|KL|4.075|4.071|+0_._004 [ _−_ 0_._036_,_ +0_._044] (2/3)|
|TV _−_ KL|+0_._060 [+0_._019_,_ +0_._101] (3/3)|+0_._014 [ _−_ 0_._007_,_ +0_._034] (3/3)|+0_._046 [ _−_ 0_._001_,_ +0_._093] (3/3)|

**DSpark and EAGLE-3.** Table 16 reports the three-seed range-first QSD versus LK contrasts for these architectures. On DSpark, QSD exceeds pooled LK in all three seeds (+0.035), but the seed _t_ interval includes zero. For EAGLE-3, the comparison uses chain LK, which takes a _γ_ = 0.8-weighted mean over the 6 positions of each anchor and is therefore equivalent to LKan ( _γ_ = 0.8). The three-seed QSD-minus-LK difference is _−_ 0.004, with no observed QSD advantage. The structural difference between EAGLE-3 training and evaluation is discussed in Appendix I.

**Position-wise analysis.** Table 14 reports first-rejection positions and later-position conditional acceptance from the matched evaluation. First-rejection distributions use only cycles whose verification horizon is not truncated by EOS or the generation-length limit. Conditional acceptance _A_<sup>ˆ︁</sup> _k_ is aggregated over actually verified positions according to Equation 11. At every position, the first-rejection probability differs by less than 0.6 percentage points between QSD and each comparison objective. Among the matched objectives, QSD has the highest fraction of cycles accepting all 9 draft tokens, at 8.88% (TVan: 8.79%; LKan, _γ_ = 0.8: 8.19%), between Range-only (7.53%) and the 16-bit draft reference (10.30%). QSD’s _A_<sup>¯</sup> 7:9 exceeds that of LKan ( _γ_ = 0.8) by +0.0097 (bootstrap interval [+0.0049 _,_ +0.0145]), but its difference from TVan, _−_ 0.0017 ([ _−_ 0.0061 _,_ +0.0026]), is not statistically resolved. These values are macro averages of per-dataset ratios and are not directly comparable to the cycle-pooled values in Figure 1 and Table 21.

### C.6 EFFECT OF RANGE CALIBRATION ORDER

Table 15 crosses calibration order with rotation objective. Range-first selects and fixes _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> at the initial draft basis before optimizing rotations. Rotation-first optimizes rotations at _S_ = _I, c_ = 1, then performs the same tensor-level range search at the learned basis. The DFlash and DSpark LK configurations use pooled LK ( _γ_ = 0.8) as defined in Appendix G.5; EAGLE-3 uses anchor-normalized chain LK. Rotation-first results here serve only as calibration-order ablations. Table 16 reports paired differences within each seed.

Table 14: First-rejection position distribution (%) and later-position conditional acceptance for the DFlash matched objectives. Column _k_ gives the fraction of cycles with an untruncated verification horizon whose first rejection occurs at the _k_-th draft token; “None” gives the fraction accepting all 9 draft tokens. These are macro averages of per-dataset ratios. _A_<sup>¯</sup> 7:9 is the mean of _A_<sup>ˆ︁</sup> 7 _, A_<sup>ˆ︁</sup> 8 _, A_<sup>ˆ︁</sup> 9. The top three rows are single evaluations; the remaining rows are means over three training seeds.

|Configuration|_k_=1|2|3|4|5|6|7|8|9|None|_A_<sup>¯</sup> 7:9|_A_<sup>ˆ︁</sup> 9|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|W4A4 target / 16-bit draft|18.30|17.84|14.85|10.99|8.33|6.53|5.06|4.30|3.50|10.30|.751|.732|
|Aligned PTQ|20.05|19.19|16.72|12.48|9.31|7.16|5.13|3.82|2.64|3.49|.601|.557|
|Range-only|19.71|18.58|15.64|11.38|8.32|6.70|4.89|3.94|3.30|7.53|.712|.684|
|QSD|18.56|18.35|15.10|10.96|8.65|6.65|5.17|4.11|3.57|8.88|.731|.705|
|TVan|18.78|18.41|15.23|11.04|8.38|6.65|5.09|4.16|3.46|8.79|.733|.712|
|LKan, _γ_ = 1|18.72|18.48|15.51|11.23|8.40|6.57|5.03|4.23|3.51|8.33|.722|.695|
|LKan, _γ_ = 0_._ 8|18.68|18.56|15.41|11.17|8.49|6.79|5.16|4.17|3.39|8.19|.722|.700|
|KLan|18.91|18.67|15.37|11.24|8.56|6.65|5.14|4.16|3.35|7.96|.717|.694|
|CEan|18.96|18.74|15.62|11.19|8.49|6.84|5.17|4.07|3.28|7.65|.712|.692|
|DTVan|18.93|18.46|15.54|11.14|8.46|6.64|5.25|4.11|3.39|8.08|.719|.696|
|DKLan|18.99|18.58|15.42|11.27|8.35|6.83|5.13|4.09|3.42|7.92|.715|.688|
|Pooled LK, _γ_ = 0_._ 8 (reference)|18.57|18.41|15.50|11.25|8.54|6.83|5.20|4.29|3.37|8.03|.717|.695|

Table 15: Calibration-order and rotation-objective ablation: mean Avg. AL over three training seeds (recovery). Range-first uses scaling–clipping–rotation; rotation-first uses rotation–scaling–clipping. LK denotes pooled LK ( _γ_ = 0.8) for DFlash and DSpark and anchor-normalized chain LK for EAGLE-3. Bold marks the per-architecture maximum at the displayed precision.

||Rotation-first|Rotation-first|Range-first|Range-first|
|---|---|---|---|---|
|Architecture|LK|QSD|LK|QSD|
|DFlash|4.086 (96.0%)|4.113 (96.6%)|4.102 (96.4%)|**4.158 (97.7%)**|
|DSpark|4.685 (96.0%)|4.683 (96.0%)|4.708 (96.5%)|**4.742 (97.2%)**|
|EAGLE-3|4.985 (95.7%)|5.021 (96.4%)|**5.023 (96.5%)**|5.019 (96.4%)|

Table 16: Per-seed paired contrasts of calibration order and objective (Avg. AL differences). Intervals are seed _t_ intervals for the mean over three seeds (2 degrees of freedom); _n>_ 0 counts seeds with a positive difference.

|Architecture|Contrast|Seed 0|Seed 1|Seed 2|Mean|Seed _t_ interval|_n>_ 0|
|---|---|---|---|---|---|---|---|
|DFlash|QSD: range-first_−_rotation-first|+0_._029|+0_._045|+0_._061|+0_._045|[+0_._005_,_ +0_._086]|3/3|
||LK: range-first_−_rotation-first|+0_._032|+0_._026|_−_ 0_._010|+0_._016|[ _−_ 0_._039_,_ +0_._071]|2/3|
||Range-first: QSD_−_LK|+0_._027|+0_._044|+0_._096|+0_._056|[ _−_ 0_._033_,_ +0_._145]|3/3|
||Rotation-first: QSD_−_LK|+0_._030|+0_._025|+0_._025|+0_._027|[+0_._019_,_ +0_._034]|3/3|
|DSpark|QSD: range-first_−_rotation-first|+0_._085|+0_._035|+0_._059|+0_._060|[ _−_ 0_._003_,_ +0_._122]|3/3|
||LK: range-first_−_rotation-first|+0_._008|+0_._040|+0_._021|+0_._023|[ _−_ 0_._016_,_ +0_._062]|3/3|
||Range-first: QSD_−_LK|+0_._054|+0_._009|+0_._041|+0_._035|[ _−_ 0_._023_,_ +0_._092]|3/3|
||Rotation-first: QSD_−_LK|_−_ 0_._023|+0_._014|+0_._004|_−_ 0_._002|[ _−_ 0_._049_,_ +0_._045]|2/3|
|EAGLE-3|QSD: range-first_−_rotation-first|_−_ 0_._008|+0_._041|_−_ 0_._039|_−_ 0_._002|[ _−_ 0_._103_,_ +0_._099]|1/3|
||LK: range-first_−_rotation-first|+0_._014|+0_._019|+0_._082|+0_._038|[ _−_ 0_._057_,_ +0_._134]|3/3|
||Range-first: QSD_−_LK|_−_ 0_._026|+0_._052|_−_ 0_._037|_−_ 0_._004|[ _−_ 0_._124_,_ +0_._117]|1/3|
||Rotation-first: QSD_−_LK|_−_ 0_._004|+0_._029|+0_._084|+0_._037|[ _−_ 0_._075_,_ +0_._148]|2/3|

With QSD, range-first increases DFlash AL by +0.045 over rotation-first. The difference is positive in all three training seeds and is statistically resolved (Table 16). DSpark also improves in all three training seeds (+0.060), but the mean difference is not statistically resolved. No QSD ordering advantage is established for EAGLE-3 ( _−_ 0.002; positive in 1/3 seeds). With LK, the ordering contrast has a positive point estimate for every architecture, but all _t_ intervals include zero.

Under range-first, QSD exceeds pooled LK in every seed for DFlash and DSpark (+0.056 and +0.035), but both _t_ intervals include zero. For EAGLE-3, range-first LK has a higher mean than QSD (5.023 vs. 5.019). The wide DFlash interval reflects the variability of the paired differences (+0.027, +0.044, +0.096). By contrast, in the matched comparison that includes these runs (Table 12), QSD’s contrasts with anchor-normalized LK have seed _t_ intervals excluding zero. Range-first QSD has the highest mean AL among the four configurations on DFlash and DSpark, whereas differences among range-first LK, range-first QSD, and rotation-first QSD on EAGLE-3 are not resolved by the current seed comparisons.

The EAGLE-3 rotation-first runs reselect _α_<sup>_⋆_</sup> and _c_<sup>_⋆_</sup> (0.65–0.75) for each seed. For DSpark, rotation-first selects the same range as range-first in 4 of 6 runs. The ordering contrasts for these architectures therefore also include differences in the final range. For DFlash, however, rotation-first reselects the same _S_<sup>_⋆_</sup> and _c_<sup>_⋆_</sup> = 0.7 as range-first for all 16 rotations examined. In this DFlash comparison, the ordering contrast concerns whether the calibrated range is present during rotation optimization, rather than a difference in the final selected range. This is consistent with the interpretation in Section 3.2 that optimizing rotations using features and K/V constructed under the deployment range is beneficial, but does not isolate the causal contribution of individual error sources.

### C.7 COMPATIBILITY WITH ESTABLISHED W4A4 PTQ: FLATQUANT

We evaluate whether FLASHLight provides additional verifier-facing benefits when the draft is quantized using FlatQuant (Sun et al., 2025), a peer-reviewed W4A4 post-training quantization method. Unlike a comparison that changes the verifier between competing draft configurations, each matched comparison below keeps the same pretrained draft checkpoint, W4A4 target, proposal configuration, datasets, and evaluation setup. We consider two target quantization policies: (i) a FlatQuant W4A4 target with a FlatQuant W4A4 draft and (ii) the original SpinQuant W4A4 target with a FlatQuant W4A4 draft. The latter retains the deployed verifier used in our main experiments. In both settings, FlatQuant is applied to the _draft_; FLASHLight adds interface range calibration and verifier-guided QSD optimization to that FlatQuant-quantized draft, without updating the pretrained target or draft weights. The additional stochastic-sampling ( _T_ = 1) evaluation covers MT-Bench, GSM8K, ShareGPT, HumanEval, MATH-500, and MBPP. The AL summary is aggregated across five training seeds. Results are reported as AL@1024 at batch size one and end-to-end TPS@256 for batch sizes B ∈ {1, 2, 4, 8, 16}.

Table 17: FlatQuant-quantized drafts under _T_ = 1 stochastic sampling: matched AL@1024 across two target quantization policies. Each target policy uses its own fixed verifier across the draft configurations. FLASHLight’s improvement is calculated relative to the FlatQuant Aligned PTQ draft in the same architecture and target setting.

|W4A4 target|Architecture|16-bit draft|FlatQuant Aligned PTQ|FlatQuant + FLASHLight-QSD|Gain (%)|
|---|---|---|---|---|---|
|FlatQuant|DFlash|2.854|2.777|**2.883**|+3.82|
|FlatQuant|DSpark|4.773|4.666|**4.726**|+1.29|
|SpinQuant|DFlash|2.097|2.043|**2.129**|+4.21|
|SpinQuant|DSpark|2.150|2.122|**2.205**|+3.91|

**Additional value beyond FlatQuant.** Across all four matched architecture–target-policy settings, adding FLASHLight to a FlatQuant W4A4 draft increases stochastic-sampling AL by 1.29–4.21% (Table 17). The gains also translate into higher end-to-end throughput in all 20 batch-size settings: 1.37–3.78% with FlatQuant targets and 1.50–3.79% with the original SpinQuant targets (Table 18). Thus, **FLASHLight complements rather than replaces FlatQuant**: interface calibration and verifier-guided QSD provide additional accepted length and deployment throughput on top of an established W4A4 draft quantization method, including under the original SpinQuant verifier.

Table 18: End-to-end throughput (tokens/s) of FlatQuant-quantized drafts under _T_ = 1 stochastic sampling, measured with up to 256 generated tokens. Within each target-policy/architecture group, all methods share the same W4A4 verifier and evaluation settings. Gains compare FlatQuant + FLASHLight-QSD against FlatQuant Aligned PTQ using the displayed TPS values.

|W4A4 target|Architecture|Batch|16-bit draft|FlatQuant Aligned PTQ|FlatQuant + FLASHLight-QSD|Gain (%)|
|---|---|---|---|---|---|---|
|FlatQuant|DFlash|1|275|344|**357**|+3.78|
|||2|506|613|**635**|+3.59|
|||4|877|1029|**1065**|+3.50|
|||8|1405|1562|**1598**|+2.30|
|||16|1935|2076|**2121**|+2.17|
|FlatQuant|DSpark|1|552|684|**696**|+1.75|
|||2|798|922|**939**|+1.84|
|||4|1439|1647|**1673**|+1.58|
|||8|2408|2666|**2715**|+1.84|
|||16|3635|3796|**3848**|+1.37|
|SpinQuant|DFlash|1|232|290|**301**|+3.79|
|||2|425|524|**543**|+3.63|
|||4|737|874|**903**|+3.32|
|||8|1154|1302|**1346**|+3.38|
|||16|1520|1688|**1715**|+1.60|
|SpinQuant|DSpark|1|359|464|**474**|+2.16|
|||2|521|623|**637**|+2.25|
|||4|979|1149|**1175**|+2.26|
|||8|1664|1897|**1942**|+2.37|
|||16|2333|2530|**2568**|+1.50|

## D ACCEPTANCE DIAGNOSTICS

For DFlash and DSpark, the conditional-acceptance gap between the 16-bit draft and Aligned PTQ under the same W4A4 target grows from 1.5 to 18.0 and from 6.1 to 13.3 percentage points, respectively (Figure 1).

This section reports per-dataset acceptance and diagnoses W4A4 draft acceptance loss through precision decomposition, position-wise measurements, controlled precision-site interventions, and proposal-length sensitivity.

### D.1 FOUR-DATASET ACCEPTANCE AND PREFIX RECOVERY

These greedy results use the four-dataset protocol in Appendix A. The full AL values are already reported in Table 19; here we interpret the recovery by stage and draft position.

FLASHLight reaches Avg. AL 4.16 and 4.74 on DFlash and DSpark versus 3.72 and 3.86 for Aligned PTQ, corresponding to 11.8% and 22.8% improvements and **97.68%** and **97.21%** recovery (Table 19). It exceeds Aligned PTQ on every dataset; draft variants are compared under the same W4A4 verifier because target quantization shifts AL differently by dataset (Appendix D.2).

**Range calibration and verifier-guided basis optimization.** The stages address distinct portions of the W4A4 loss: Range-only closes 53% and 74% of the gap to the 16-bit draft on DFlash and DSpark, while, with that interface fixed, verifier guidance adds 0.154 and 0.133 AL, respectively, with positive gains for all three seeds. Thus, range calibration recovers a large portion of the W4A4 acceptance loss, while verifier guidance further reduces residual disagreement (Appendix C.1).

**Recovery at late draft positions.** FLASHLight also recovers conditional acceptance at the later positions most affected by suffix decay (Figure 1). At the final position, conditional acceptance increases from 0.561 to 0.712 on DFlash and from 0.758 to 0.873 on DSpark, closing 84% and 87% of the respective gaps to the 16-bit draft reference (0.741 and 0.891). Across positions, the remaining ∆ _Ak_ ranges from 0.2–2.8 percentage points on DFlash and 0.6–1.7 percentage points on DSpark, with the largest gap still at the final position in both architectures (based on unrounded pooled values). In a separate dataset-macro aggregation over DFlash cycles with an untruncated verification horizon, the fraction accepting all nine draft tokens increases from 3.49% for Aligned PTQ to 8.88%, approaching the 16-bit draft reference of 10.30% (Table 14). Most of this late-position recovery comes from range calibration: Range-only closes 74% and 83% of the final-position gap on DFlash and DSpark, respectively. On DSpark, the additional improvement from rotation optimization is not concentrated at later positions (Appendix D.5). A seed-0 _K_-sweep preserves FLASHLight _>_ Range-only _>_ Aligned PTQ across all tested proposal lengths (Appendix D.8).

### D.2 PER-DATASET ACCEPTANCE

Table 19 reports per-dataset acceptance with target and draft precision distinguished. Target quantization affects AL differently across datasets: for DSpark, AL increases from 3.95 to 4.90 on MT-Bench but decreases from 6.34 to 5.09 on GSM8K. FLASHLight achieves higher AL than Aligned PTQ on every dataset for both architectures.

Table 19: Per-dataset greedy ( _T_ = 0) acceptance. Range-only applies FLASHLight’s _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> at the initial Aligned PTQ draft basis _RD,_ 0 without further rotation optimization. Avg. AL is the equally weighted mean of the four dataset-level AL values; recovery is the AL ratio relative to the 16-bit draft paired with the same W4A4 target, expressed as a percentage. Bold marks FLASHLight’s Avg. AL and recovery.

|Method|MT-Bench|GSM8K|ShareGPT|HumanEval|Avg. AL|Recovery (%)|
|---|---|---|---|---|---|---|
|**Llama-3.1-8B-Instruct + DFlash**|||||||
|16-bit target / 16-bit draft|3.92|4.24|3.82|4.89|4.22|–|
|W4A4 target / 16-bit draft|3.97|4.01|3.79|5.26|4.26|100.0|
|Aligned PTQ|3.53|3.52|3.40|4.43|3.72|87.4|
|Range-only W4A4|3.73|3.79|3.57|4.93|4.00|94.1|
|FLASHLight|3.85|3.96|3.70|5.12|**4.16**|**97.7**|
|**Qwen3-4B + DSpark**|||||||
|16-bit target / 16-bit draft|3.95|6.34|3.97|5.62|4.97|–|
|W4A4 target / 16-bit draft|4.90|5.09|4.75|4.77|4.88|100.0|
|Aligned PTQ|3.88|4.10|3.69|3.76|3.86|79.1|
|Range-only W4A4|4.65|4.83|4.48|4.48|4.61|94.5|
|FLASHLight|4.76|5.02|4.60|4.59|**4.74**|**97.2**|

### D.3 WEIGHT AND ACTIVATION PRECISION IN THE QUANTIZED DRAFT

We vary draft weight and activation precision separately while pairing the basis-aligned DFlash draft with the same W4A4 target. Table 20 reports acceptance and feature-projection NMSE. This experiment diagnoses quantization degradation; it is not a throughput comparison with native hardware kernels at every precision. Its W16A16 reference AL is 4.1435, distinct from the reference in the main acceptance experiment.

Table 20: Precision decomposition of basis-aligned DFlash. The target is fixed at W4A4.

|Draft precision|Avg. AL|Recovery (%)|Projection NMSE|
|---|---|---|---|
|W16A16|4.1435|100.0|0|
|W4A16|4.0845|98.58|1_._18_×_10<sup>_−_2</sup>|
|W16A4|3.6017|86.93|1_._67_×_10<sup>_−_2</sup>|
|W4A8|4.0808|98.49|1_._18_×_10<sup>_−_2</sup>|
|W8A8|4.1405|99.93|1_._47_×_10<sup>_−_4</sup>|
|W4A4|3.5182|84.91|2_._83_×_10<sup>_−_2</sup>|

Let _Aw,a_ denote AL at each precision setting in this experiment. Define the activation-only and weight-only reductions as _δA_ = _A_ 16 _,_ 16 _− A_ 16 _,_ 4 and _δW_ = _A_ 16 _,_ 16 _− A_ 4 _,_ 16, respectively, and the full W4A4 reduction as _δW A_ = _A_ 16 _,_ 16 _− A_ 4 _,_ 4. We compare these reductions using

$$r_A = \frac{\delta_A}{\delta_{WA}}, \qquad r_{A/W} = \frac{\delta_A}{\delta_W}. \tag{9}$$

The relative AL reduction is 1.42% for weight-only W4 and 13.07% for activation-only A4. The ratio _rA_ is 86.6% (95% CI: [84.2%, 89.0%]), and _rA/W_ is 9.19 (95% CI: [7.56, 11.75]). These ratios compare AL reductions; they do not provide an additive attribution satisfying _δA_ + _δW_ = _δW A_. The comparisons with W4A16 and W4A8 associate A4 with the main residual loss, but do not localize that loss to the feature projection alone or to a specific draft position.

### D.4 CONDITIONAL-ACCEPTANCE MEASUREMENT AND AGGREGATION

**Definition.** For a fixed-horizon chain, let _Ed_ denote acceptance of the _d_-th proposal and _Cd−_ 1 = _E_ 1 _∩ · · · ∩ Ed−_ 1 acceptance of all preceding proposals. The event _C_ 0 includes all cycles. The population conditional acceptance at each position and its sample estimator are

$$A_d = \Pr(E_d \mid C_{d-1}), \qquad \hat{A}_d = \frac{\sum_r \mathbf{1}[C_{r,d-1} \cap E_{r,d}]}{\sum_r \mathbf{1}[C_{r,d-1}]}, \tag{10}$$

where _r_ indexes evaluation cycles. The estimator is undefined at positions with a zero denominator. For tree drafts, acceptance is aggregated by depth along the same accepted path. Dataset aggregation and EOS/output-limit handling follow the rules below.

**Measurement and aggregation.** The following tables and figures use _k_ to index draft positions. With EOS/output-limit censoring, the count-based form of the estimator in Equation 10 is

$$\hat{A}_k = \frac{N_k^{\text{accept}}}{N_k^{\text{eligible}}}, \tag{11}$$

where _Nk_<sup>eligible</sup> counts cycles in which all preceding positions are accepted and the _k_-th token is actually verified. The numerator counts eligible cycles in which that token is also accepted. For an uncensored, fixed-length verification horizon, the denominator equals the number of prefixes surviving through length _k −_ 1. The position-wise tables (Appendix D.5) and Figure 1 pool _Nk_<sup>accept</sup> and _Nk_<sup>eligible</sup> across all cycles from the 604 test turns, without separating datasets. Positions after a committed EOS or beyond the maximum generation length are excluded from both counts because they cannot contribute to the output. An EOS correction token is counted as an observed rejection. For FLASHLight, we first compute pooled _A_<sup>ˆ︁</sup> _k_ separately for each seed, then average the resulting rates over the three seeds.

Under the fixed-horizon chain definition above, let _L_ denote the accepted draft-prefix length and _K_ the horizon. Since _{L ≥ j}_ = _Cj_, the _Aj_ in Equation 10 equals Pr( _L ≥ j | L ≥ j −_ 1), giving

$$\Pr(L \ge k) = \prod_{j=1}^{k} A_j, \qquad \mathbb{E}[L] = \sum_{k=1}^{K} \prod_{j=1}^{k} A_j. \tag{12}$$

These identities follow from the chain rule of conditional probability and the tail-sum identity, without assuming independence across positions. The length _L_ excludes correction and bonus tokens. If the scheduler shortens verification, unverified positions are not counted as rejections, and Equation 12 must also account for each position’s probability of being verified. The main-text DSpark configuration uses fixed-length proposals with _K_ = 7, threshold 0, and no pruning (Table 2).

The pooled position-wise rates and the main-text Avg. AL use different dataset weightings: Avg. AL first computes AL within each dataset and then averages the four values equally. For example, for DFlash with W4A4 target / 16-bit draft, 1 +<sup>∑︁</sup> _k_ ∏︁ _j≤k_<sup>_A_ˆ︁</sup><sup>_j_is 4.12, whereas Table 19 reports an</sup> Avg. AL of 4.26. The difference arises mainly because pooled counts give greater weight to datasets with more cycles. We therefore report AL from cycle-level aggregates rather than reconstructing it from rounded position-wise ratios. The correspondence between E[ _L_ ] + 1 and emitted-token AL also depends on consistent treatment of correction/bonus token emission and termination.

### D.5 RECOVERY ACROSS DRAFT POSITIONS

The FLASHLight curves in Figure 1 show recovery of the later-position loss identified in the motivation. For DFlash, _A_ 9 increases from 0.561 under Aligned PTQ to 0.712, approaching the 16-bit draft reference of 0.741 (Figure 1(a); per-seed values: 0.712, 0.704, and 0.721). The final-position improvement of 15.1 percentage points exceeds the first-position improvement of 1.3 percentage points and closes 84% of the final-position gap between Aligned PTQ and the reference. The remaining reference gap ranges from 0.2–2.8 percentage points across positions and is largest at the final position. For DSpark, _A_ 7 similarly increases from 0.758 to 0.873, approaching the reference of 0.891 (per-seed values: 0.875, 0.873, and 0.872) and closing 87% of the final-position gap. The remaining gaps range from 0.6–1.7 percentage points across positions (Figure 1(b)). These improvements extend beyond the first token to the later predictions needed to sustain long accepted prefixes.

Range calibration accounts for most of this late-position recovery. Range-only applies _S_<sup>_⋆_</sup> and _c_<sup>_⋆_</sup> without further rotation optimization and closes 74% and 83% of the final-position gap on DFlash and DSpark, respectively. With the calibrated range parameters fixed, QSD-trained rotations further increase _Ak_ over Range-only by 0.5–2.4 percentage points on DFlash and 0.5–1.3 percentage points on DSpark. The increment is positive at every position for all three seeds. For DFlash, the mean increment over the final three positions is 1.8 percentage points, compared with 1.0 over the first three. For DSpark, the final-position increment is 0.5 percentage points, so the rotation benefit is not concentrated at later positions. Because rollout _Ak_ is evaluated on different reached-prefix sets across configurations, the main-text control in Section 2.2 and Figure 2c compares proposal distributions under identical prefixes. Objective and calibration-order comparisons are provided in Appendix C.

Tables 21 and 22 include the configurations in Figure 1 and the range-calibration stages before rotation optimization. The Source scaling row applies _S_<sup>_⋆_</sup> at the initial draft basis _RD,_ 0 with _c_ = 1. The Clipping row additionally applies _c_<sup>_⋆_</sup> , yielding Range-only: the same calibrated range parameters as FLASHLight, without further rotation optimization. The targets follow Table 19; DSpark’s W4A4 target uses SpinQuant. The 16-bit target / W4A4 draft row is measured in a separate harness that rotates BF16 target features into the target-rotation basis before feeding them to the same Aligned PTQ draft. As a control, position-wise acceptance measured with a 16-bit draft in this harness differs from the reported 16-bit target / 16-bit draft row by at most 0.13 percentage points for DFlash and 0.09 for DSpark. Relative to the 16-bit draft measured in the same harness, the 16-bit target / W4A4 draft (Aligned PTQ) has first- and final-position gaps of 1.6 and 12.8 percentage points for DFlash, and 7.4 and 11.2 for DSpark. The quantization-induced gap therefore widens toward later positions even with a 16-bit target (Section 2.2). DFlash’s QSD training and calibration settings are given in Table 3.

Table 21: Conditional acceptance of DFlash / Llama-3.1-8B-Instruct ( _K_ = 9, _T_ = 0). Values are pooled _A_<sup>ˆ︁</sup> _k_ computed from counts over all cycles of the 604 test turns. All rows from Aligned PTQ downward use the same W4A4 target, with drafts evaluated at W4A4. The Source scaling and Clipping rows cumulatively apply range calibration without further rotation optimization. Position-wise gaps and recovery ratios in the main text and appendix are computed from unrounded values and may therefore differ slightly from values recomputed using the displayed three-decimal values (by at most 0.1 percentage point for position-wise gaps).

|Configuration|_A_1|_A_2|_A_3|_A_4|_A_5|_A_6|_A_7|_A_8|_A_9|
|---|---|---|---|---|---|---|---|---|---|
|16-bit target / 16-bit draft|.831|.777|.758|.760|.757|.756|.743|.739|.720|
|W4A4 target / 16-bit draft|.802|.768|.759|.765|.771|.774|.777|.756|.741|
|16-bit target / W4A4 draft (Aligned PTQ)|.815|.756|.725|.716|.695|.668|.639|.610|.593|
|Aligned PTQ|.787|.747|.718|.710|.699|.672|.655|.610|.561|
|+ Source scaling (_S_<sup>_⋆_</sup>,_c_ = 1)|.789|.751|.736|.743|.744|.742|.733|.697|.685|
|+ Clipping (_c_<sup>_⋆_</sup>; Range-only)|.788|.755|.738|.741|.751|.739|.748|.723|.694|
|FLASHLight (range-first QSD, 3 seeds)|.799|.760|.751|.761|.758|.759|.758|.747|.712|

Table 22: Conditional acceptance of DSpark / Qwen3-4B ( _K_ = 7, _T_ = 0). W4A4-target rows use SpinQuant. Aggregation, row definitions, and rounding follow Table 21.

|Configuration|_A_1|_A_2|_A_3|_A_4|_A_5|_A_6|_A_7|
|---|---|---|---|---|---|---|---|
|16-bit target / 16-bit draft|.845|.835|.840|.851|.859|.863|.862|
|W4A4 target / 16-bit draft|.831|.842|.855|.872|.885|.887|.891|
|16-bit target / W4A4 draft (Aligned PTQ)|.771|.753|.757|.760|.764|.756|.750|
|Aligned PTQ|.771|.775|.778|.782|.782|.767|.758|
|+ Source scaling (_S_<sup>_⋆_</sup>,_c_= 1)|.814|.820|.838|.851|.860|.859|.858|
|+ Clipping (_c_<sup>_⋆_</sup>; Range-only)|.815|.824|.839|.856|.865|.864|.869|
|FLASHLight (range-first QSD, 3 seeds)|.822|.833|.849|.862|.874|.876|.873|

### D.6 SAME-PREFIX PROBE PROTOCOL

We give all DFlash configurations identical W4A4 target features and prefixes from the target’s fixed greedy continuations (up to 512 tokens). Using prompts 0–31 from each of the original four datasets (MT-Bench, GSM8K, ShareGPT, and HumanEval), taking first turns and excluding three continuations shorter than 10 tokens leaves 125 prompts. Every generated position except the final nine serves as an anchor, yielding 24,799 shared anchors; all nine draft slots are evaluated without conditioning on earlier proposals or acceptance. Figure 2c reports top-1 agreement over all shared anchors. Sign flips are measured among strictly positive-margin 16-bit-reference predictions, with exact ties excluded from flips.

Table 23: Selected DFlash same-prefix diagnostics. The sign-flip rate increases toward later positions under Aligned PTQ; all configurations receive identical target features and prefixes.

|Metric / configuration|Position _d_ = 1|Position _d_ = 9|
|---|---|---|
|Sign-flip rate / Aligned PTQ|0.048|0.467|
|Sign-flip rate / Range-only|—|0.291|
|Top-1 agreement / Aligned PTQ|—|0.170|
|Top-1 agreement / 16-bit draft|—|0.254|

### D.7 CONTROLLED PRECISION-SITE ANALYSIS OF SUFFIX DECAY

The same-prefix probe in Section 2.2 shows that Aligned PTQ suffers substantially more top-1 flips at later draft positions even when every configuration is evaluated on identical target features and prefixes. We further use controlled precision-site interventions on DFlash to narrow down the source of this position-dependent degradation. For the 16-bit draft reference, the probability of a positive target-token margin falls from 0.82 at _d_ = 1 to 0.24 at _d_ = 9, indicating that later predictions are already less separated from their strongest competitors before draft quantization. However, the magnitude of the W4A4 representation error does not increase toward the suffix: final hidden-state and mean-centered logit errors remain approximately flat across positions, and the ratio of final hidden-state error to interface error changes from 1.76 at _d_ = 1 to 1.69 at _d_ = 9. Thus, the observed suffix degradation is not explained by a larger representation-error norm or stronger downstream error amplification at later positions.

We next intervene on the two draft quantization sites while keeping the same target features, prefixes, and evaluation anchors. “FP interface + W4A4 internal” restores only the target–draft feature-projection interface to 16-bit while retaining W4A4 quantization inside the draft. Conversely, “W4A4 interface + FP internal” keeps the quantized interface while restoring the remaining draft-internal quantized operations to 16-bit. Table 24 reports the resulting sign-flip rates, defined as in Figure 2c. At _d_ = 9, Aligned PTQ has a sign-flip rate of 0.472, whereas restoring only the interface to 16-bit reduces it to 0.268. Quantizing only the interface yields 0.286. Range-only, which preserves the W4A4 execution structure and changes only the calibrated interface range, also reaches 0.286.

Table 24: Controlled DFlash precision-site intervention in the same-prefix probe. Sign flip is Pr(_mX <_ 0 _| m_ 16-bit draft _>_ 0), with all configurations evaluated on identical target features and prefixes. The table reports the final draft position _d_ = 9. These rates pool shared anchors, whereas Figure 2c reports dataset-macro means, accounting for the small numerical differences from the main-text probe.

|Configuration|Sign flip at _d_= 9|
|---|---|
|Aligned PTQ|0.472|
|FP interface + W4A4 internal|0.268|
|W4A4 interface + FP internal|0.286|
|Range-only|0.286|

Relative to Aligned PTQ, the 16-bit-interface intervention improves the _d_ = 9 flip rate by 0.472 _−_ 0.268 = 0.204. Range-only recovers (0.472 _−_ 0.286) _/_ (0.472 _−_ 0.268) _≈_ 91% of this intervention gap while retaining the W4A4 interface. Thus, range calibration recovers most of the final-position improvement obtained by restoring the interface to 16-bit. The comparable single-site counterfactual rates do not support attributing the degradation to the interface alone. The two precision-site interventions should not be interpreted as an additive attribution of suffix decay: sign-flip probability is nonlinear, and quantizing the interface alone and the draft internals alone each produces substantially less degradation than quantizing both simultaneously.

### D.8 SENSITIVITY TO PROPOSAL LENGTH

We test whether the acceptance recovery above is specific to the proposal length used during calibration and rotation optimization. We reuse the same frozen range parameters and the same seed-0 FLASHLight checkpoint at every _K_, without recalibration or rotation retraining. DFlash is evaluated on all 604 test turns at _K ∈{_ 2 _,_ 4 _,_ 6 _,_ 9 _}_, where _K_ = 9 is the training horizon. DSpark is evaluated on a fixed 160-turn subset at _K ∈{_ 2 _,_ 4 _,_ 6 _,_ 7 _}_, where _K_ = 7 is the training horizon. These are single-checkpoint sensitivity results; the bootstrap intervals below quantify evaluation uncertainty only and do not include training-seed variability.

For this analysis, _L_ is the number of consecutively accepted draft proposals in a cycle and excludes correction and bonus tokens (Appendix D.4). We report the equally weighted macro average of E[ _L_ ] over the four datasets. All confidence intervals are 95% paired prompt-cluster bootstrap intervals from 10,000 resamples.

Table 25: Proposal-length sensitivity of expected accepted draft-prefix length E[ _L_ ]. PTQ denotes Aligned PTQ, and Range is Range-only. The same W4A4 target and the same frozen range and seed-0 FLASHLight rotation are used at every _K_. DFlash uses all 604 test turns; DSpark uses the fixed 160-turn subset. Brackets give 95% paired prompt-cluster bootstrap intervals (10,000 resamples).

|Architecture|_K_|16-bit draft|PTQ|Range|FLASHLight|FLASHLight _−_ PTQ|FLASHLight _−_ Range|FL/16-bit draft (%)|
|---|---|---|---|---|---|---|---|---|
|DFlash|2|1.523|1.452|1.487|1.504|+0_._053 [0_._047_,_ 0_._058]|+0_._017 [0_._012_,_ 0_._022]|98.8|
|DFlash|4|2.415|2.192|2.307|2.362|+0_._170 [0_._158_,_ 0_._182]|+0_._055 [0_._045_,_ 0_._066]|97.8|
|DFlash|6|2.903|2.536|2.725|2.806|+0_._270 [0_._250_,_ 0_._290]|+0_._080 [0_._065_,_ 0_._096]|96.7|
|DFlash|9|3.241|2.706|2.989|3.130|+0_._424 [0_._396_,_ 0_._455]|+0_._141 [0_._124_,_ 0_._159]|96.6|
|DSpark|2|1.595|1.325|1.527|1.562|+0_._237 [0_._195_,_ 0_._294]|+0_._035 [0_._027_,_ 0_._044]|97.9|
|DSpark|4|2.779|2.207|2.634|2.697|+0_._490 [0_._397_,_ 0_._614]|+0_._064 [0_._047_,_ 0_._080]|97.1|
|DSpark|6|3.620|2.720|3.417|3.527|+0_._807 [0_._675_,_ 0_._984]|+0_._110 [0_._086_,_ 0_._134]|97.4|
|DSpark|7|3.894|2.816|3.612|3.770|+0_._954 [0_._802_,_ 1_._149]|+0_._159 [0_._134_,_ 0_._183]|96.8|

At every tested _K_, FLASHLight has higher E[ _L_ ] than both Aligned PTQ and Range-only, and the paired intervals for both differences exclude zero. As _K_ increases from 2 to the native training horizon, Aligned PTQ’s retention relative to the 16-bit draft falls from 95.3% to 83.5% on DFlash and from 83.1% to 72.3% on DSpark. FLASHLight remains at 98.8–96.6% and 97.9–96.8%, respectively. Equivalently, FLASHLight recovers 73.5–79.3% of the PTQ loss in E[ _L_ ] across the DFlash sweep and 85.7–89.7% across the DSpark sweep. The absolute FLASHLight gains over both PTQ and Range-only also increase monotonically over the tested horizons for this seed-0 checkpoint. This _K_-sweep evaluates proposal-length robustness of the fixed learned representation; it does not isolate prefix coupling or establish the throughput-optimal horizon. The matched-TV sampling comparison in Appendix C.3 assesses the objective’s additional practical value separately.

Table 26: Probability of accepting all _K_ draft proposals in the proposal-length sweep. Population and uncertainty follow Table 25.

|Architecture|_K_|16-bit draft|PTQ|Range|FLASHLight|FLASHLight _−_ PTQ|FLASHLight _−_ Range|
|---|---|---|---|---|---|---|---|
|DFlash|2|.679|.632|.657|.668|+_._036 [_._032_,_ ._039]|+_._011 [_._008_,_ ._014]|
|DFlash|4|.407|.320|.368|.387|+_._067 [_._062_,_ ._073]|+_._019 [_._015_,_ ._022]|
|DFlash|6|.238|.144|.200|.217|+_._073 [_._066_,_ ._081]|+_._017 [_._014_,_ ._020]|
|DFlash|9|.101|.034|.074|.087|+_._053 [_._044_,_ ._062]|+_._013 [_._010_,_ ._016]|
|DSpark|2|.742|.581|.702|.721|+_._140 [_._118_,_ ._168]|+_._019 [_._014_,_ ._024]|
|DSpark|4|.566|.375|.516|.538|+_._162 [_._139_,_ ._190]|+_._022 [_._017_,_ ._027]|
|DSpark|6|.435|.226|.388|.412|+_._185 [_._162_,_ ._212]|+_._024 [_._019_,_ ._029]|
|DSpark|7|.373|.167|.322|.348|+_._181 [_._156_,_ ._209]|+_._027 [_._022_,_ ._031]|

The complete-prefix statistic shows the same pattern. At the native horizon, FLASHLight raises the probability of accepting the entire proposal block from 0.034 to 0.087 on DFlash ( _K_ = 9), compared with 0.101 for the 16-bit draft and 0.074 for Range-only. On the DSpark subset at _K_ = 7, it raises the probability from 0.167 to 0.348, compared with 0.373 for the 16-bit draft and 0.322 for Range-only. Thus, the gain in E[ _L_ ] is accompanied by a substantially higher probability of preserving the longest available accepted prefix.

## E FULL-PRECISION EQUIVALENCE AND FUSION

This section derives the full-precision equivalence of the basis transformations in Section 3.1, accounting for RMSNorm affine scales and weight fusion along each feature path. We then describe the architecture-specific fusion paths and report numerical checks.

### E.1 WHY UNALIGNED PTQ FAILS

Unaligned PTQ applies the original projection _Wc_ directly to the target-provided feature **H**<sup>˜︁</sup> = **H** _RT_. The resulting error relative to the original projection output is

$$\tilde{H}W_c - HW_c = H(R_T - I)W_c \tag{13}$$

which is generally nonzero even in full precision. Unaligned PTQ therefore does not isolate rounding error. When target features and recurrent draft features use different bases, each path must incorporate its corresponding transformation. The derivations below apply to Aligned PTQ, which satisfies this condition.

### E.2 RMSNORM AFFINE-SCALE REPARAMETERIZATION

Let **x** be the _d_-dimensional row-vector output of the projection. We write RMSNorm (Zhang & Sennrich, 2019) as

$$\mathrm{RMSNorm}(x) = N(x)\Gamma, \qquad \Gamma = \mathrm{diag}(\gamma_{\text{rms}}), \qquad N(x) = \frac{x}{\sqrt{\|x\|_2^2/d + \epsilon_{\text{rms}}}}. \tag{14}$$

Because Γ _RD̸_ = _RD_ Γ in general, we handle the affine scale separately. Let _W_ next be the downstream weight applied to the rotated feature _N_ ( **x** )Γ _RD_. The following reparameterization preserves the downstream output:

$$W_{\text{next}}^{\Gamma} = R_D^\top \Gamma R_D W_{\text{next}}, \qquad \left(N(x)\Gamma R_D\right)\left(R_D^\top \Gamma R_D W_{\text{next}}\right) = \left(N(x)R_D\right)\left(R_D^\top \Gamma W_{\text{next}}\right). \tag{15}$$

Let _W_ next<sup>0denotetheoriginalweightappliedtotheinputinitsoriginalbasis.Since</sup><sup>_W_next=</sup> _RD_<sup>_⊤W_0</sup> next<sup>,Equation15canalsobewrittenas</sup><sup>_W_Γ</sup> next<sup>=</sup><sup>_R_</sup> _D_<sup>_⊤_Γ</sup><sup>_W_0</sup> next<sup>.Thus,theaffinescaleis</sup> absorbed into the downstream weight.

In DFlash, the hidden RMSNorm affine scale is absorbed into the context-side weights of the K/V projections. When an original weight is shared with the draft-token path, we construct the equivalent weight required by each path. The interface sources, fusion locations, and corresponding weight blocks for EAGLE-3 are specified in Appendix E.6.

### E.3 EXCHANGING RMS NORMALIZATION AND ROTATION

After the affine scale is absorbed into downstream weights, orthogonality gives _∥_ **x** _RD∥_ 2 = _∥_ **x** _∥_ 2, so

$$\frac{x R_D}{\sqrt{\|x R_D\|_2^2/d + \epsilon_{\text{rms}}}} = N(x R_D) = N(x) R_D, \tag{16}$$

Thus, _RD_ can be moved before the affine-free normalization and fused into the preceding projection as _WcRD_.

### E.4 FUSING INDEPENDENT DRAFT ROTATION INTO EXISTING PROJECTIONS

Consider the _reparameterized full-precision graph_ with affine scales absorbed into downstream weights. Let **Z** run and **Z** fuse denote the interface outputs of the explicit runtime-rotation and fused paths, respectively. The concatenated input dimension is _d_ in =<sup>∑︁</sup> _i_<sup>_di_,andthedraftresidualdi-</sup> mension is _dD_. The block-diagonal matrix of per-source target rotations is _RT ∈_ R<sup>_d_in</sup><sup>_×d_in</sup>, with _~~⊤~~ Wc ∈_ R<sup>_d_in</sup><sup>_×dD_</sup> and _RD ∈_ R<sup>_dD×dD_</sup>. Writing the weight in Equation 3 as _Wc_<sup>base</sup> = _RT_<sup>_WcRD_, we</sup> obtain

$$\begin{aligned} Z_{\text{run}} &= N\!\left(\tilde{H}R_T\right)W_c R_D^\top \\ &= N\!\left(\tilde{H}R_T\right)W_c R_D \\ &= N\!\left(\tilde{H}W_c^{\text{base}}\right) = Z_{\text{fuse}}. \end{aligned} \tag{17}$$

Combined with Equation 15, this fusion also preserves the original downstream output with the affine scale included. Source scaling is incorporated through cancellation between _S_ applied to activations and _S_<sup>_−_1</sup> applied to weights. These transformations fuse the input and output basis changes into the existing projection; RMS normalization, activation quantization, and architecture-specific online Hadamard transforms remain in the execution path. The equivalence holds before clipping and quantization. After quantization, in general,

$$Q_A(xR)\,Q_W(R^\top W) \neq Q_A(x)\,Q_W(W). \tag{18}$$

The derivation establishes the equivalence of the reparameterized full-precision computations, not identical low-bit predictions.

### E.5 BASIS CONSISTENCY UNDER SPINQUANT

The basis mismatch in Equation 13 changes the projection output even before quantization. All W4A4 draft configurations in this paper therefore start from Aligned PTQ, which incorporates the target rotation into the feature projection weight. Table 9 in Appendix C.1 reports ablations of source scaling, clipping, and rotation optimization for the remaining acceptance gap. These evaluations use the same prompts as Tables 19 and 35.

### E.6 ARCHITECTURE-SPECIFIC FUSION: EAGLE-3

This subsection and the next describe fusion along the feature paths and prediction heads of EAGLE-3 and DSpark. Table 2 lists the checkpoints, quantizers, data, and execution settings for all three architectures.

EAGLE-3 concatenates hidden features from three target layers and projects them to the draft hidden dimension. The projected target feature and the token embedding are separately normalized with RMSNorm, then concatenated and passed directly to the Q/K/V projections. Let _Wf_ denote the target feature projection, corresponding to _Wc_ in the main text:

$$H_E = [h_{\ell_1}, h_{\ell_2}, h_{\ell_3}],\qquad f_T = H_E W_f,\qquad u = [\mathrm{RMSNorm}_e(e), \mathrm{RMSNorm}_h(f)]. \tag{19}$$

The first forward pass uses the target feature, **f** = **f** _T_; recurrent passes instead use the hidden feature from the preceding draft forward pass. The projection _Wf_ that combines the three target features is distinct from the Q/K/V projections that consume the concatenated embedding and hidden feature. Our configuration extracts target features at _h_ 2 _, h_ 16 _, h_ 29.

Let _RT_ = blkdiag( _RT , RT , RT_ ) denote the block-diagonal rotation of the concatenated target features, and let _SE_ = blkdiag( _α_ 1 _I, α_ 2 _I, α_ 3 _I_ ) denote their block-diagonal source scaling. Writing **H** ˜︁ _E_ = **H** _ERT_, we apply

$$W_f^{\text{FL}} = S_E^{-1} R_T^\top W_f R_D, \qquad \left(\tilde{H}_E S_E\right) W_f^{\text{FL}} = f_T R_D \tag{20}$$

to the target feature projection. The source scales act on this projection’s three feature blocks. The QSD configuration in Table 3 uses _α_<sup>_⋆_</sup> = (1.5162 _,_ 1.1204 _,_ 0.5887) (<sup>∏︁</sup> _j_<sup>_α_</sup> _j_<sup>_⋆_=1),selectedatthe</sup> initial Hadamard basis _RD,_ 0. A shared clipping ratio _c_<sup>_⋆_</sup> = 0.70 is applied to the 8 A4 sites: the feature projection, Q/K/V, O, and gate/up/down. At the same basis, this grid value minimizes final hidden-state NMSE relative to the 16-bit draft. The source scales and clipping ratio are fixed before rotation optimization and are not reselected afterward.

The embedding and recurrent hidden feature share the draft residual rotation _RD_. Let **u** 0 = [ _Ne_ ( **e** ) _, Nh_ ( **f** )] denote their concatenation without affine scales, and define _BD_ = blkdiag( _RD, RD_ ) and Γ _eh_ = blkdiag(Γ _e,_ Γ _h_ ). The Q/K/V _input-basis transformation_ is

$$\tilde{u} = u_0 B_D, \qquad W_j^{\text{in-fuse}} = B_D \Gamma_{eh} W_j, \quad j \in \{Q, K, V\}, \qquad \tilde{u} W_j^{\text{in-fuse}} = u_0 \Gamma_{eh} W_j \tag{21}$$

and is combined with _R_ 2 on V/O and a fixed Hadamard transform at the MLP down-projection input. The learned residual rotation _RD_ is incorporated consistently into the target feature projection, embedding, first and recurrent paths, and draft-side weights.

### E.7 ARCHITECTURE-SPECIFIC FUSION: DSPARK

**Architecture and prediction heads.** Our DSpark configuration uses Qwen3-4B as the target, with W4A4 quantization and SpinQuant rotations (Liu et al., 2025b). The draft basis is initialized with Adapt Rotation (msModelSlim; Huawei, 2026). DSpark combines a parallel backbone that consumes target hidden features with a lightweight sequential head (Cheng et al., 2026). With the Markov head, the draft distribution is

$$q_k(v \mid x_{k-1}, H) = \mathrm{softmax}_v\!\left(U_k + B(x_{k-1}, \cdot)\right), \quad B(x_{k-1}, \cdot) = W_1[x_{k-1}] W_2, \tag{22}$$

where _Uk_ denotes the backbone’s base logits, _H_ the target hidden feature, _W_ 1 and _W_ 2 the two factors of the rank-256 Markov head, and _x_ 0 the target-provided anchor. The confidence head estimates an acceptance score from the backbone hidden state and the previous token’s Markov embedding (Cheng et al., 2026). This score is distinct from both the QSD distribution overlap _ai,d_ and the empirical conditional acceptance _Ak_ in Table 22. Our main comparison uses fixed-length proposals with threshold 0 and no confidence-based pruning.

**Consistent rotation across draft prediction paths.** We apply the input and output basis transformations from Section 3.1 to the target feature projection. Any additional consumer of the hidden state must account for the same basis change. For example, if the confidence score is _sk_ = _σ_ ( _hkwh_ + _ek−_ 1 _we_ ) and the backbone hidden state is represented as _h_<sup>_′_</sup> _k_<sup>=</sup><sup>_hkRD_,then</sup>

_wh_<sup>_′_=</sup><sup>_R_</sup> _D_<sup>_⊤wh_preservestheoriginalscore.Thehidden-spacerotationisnotapplieddirectlyto</sup> the vocabulary-space transition bias. Numerical checks of the target-rotation fold, interface feature projection, and context K/V fusion for DSpark are reported in Appendix E.8.

### E.8 NUMERICAL FUSION AUDIT

Folding the DSpark target rotation in fp32 yields a logit relative error of 4.7 _×_ 10<sup>_−_6</sup> , top-1 agreement of 1.000, and matching greedy generations in 8/8 tested cases. For the interface feature projection and context K/V, fp64 comparisons that include the initial draft basis _RD,_ 0 yield a relative error of at most 3.7 _×_ 10<sup>_−_14</sup> . These checks assess numerical parity between explicit transformations and fused weights.

For DSpark, rotations, the reciprocal scale 1 _/S_ , and norm gains are folded offline, and fusion reduces the draft GEMM count from 46 to 26. The existing online O/down Hadamard transforms are integrated into the A4 quantization kernel.

For DFlash and EAGLE-3, we fold the seed-0, step-400 rotations learned with range-first QSD and audit them on CPU. DFlash stores _RD_ and its five _R_ 2 matrices in fp32. The orthogonality error max _|R_<sup>_⊤_</sup> _R − I|_ is 1.1 _×_ 10<sup>_−_6</sup> for _RD_ and at most 1.8 _×_ 10<sup>_−_6</sup> for the _R_ 2 matrices. Folding _RC_ = _RD_ into the output side of _Wc_ agrees with explicitly applying the rotation after the projection, with an fp64 relative error of 1.0 _×_ 10<sup>_−_15</sup> . Using the deployment fp32 fold yields an output difference of 2.2 _×_ 10<sup>_−_7</sup> . Deviations from the original computation due to folding are limited by the rotation’s orthogonality error; across the 45 folds in _Wc_ , the context K/V views, and the draft layers, the fp64 relative error is at most 1.5 _×_ 10<sup>_−_6</sup> .

For EAGLE-3, _RD_ has max _|R_<sup>_⊤_</sup> _R − I|_ = 1.4 _×_ 10<sup>_−_6</sup> . The feature-projection fold has an fp64 identity error of 8.9 _×_ 10<sup>_−_16</sup> and an output error of 2.3 _×_ 10<sup>_−_4</sup> under the deployment order of fp64 folding followed by fp16 storage. Across the 11 folds in Q/K/V (embedding and hidden halves), O, gate/up/down, and the LM head, the fp16 storage error is at most 2.1 _×_ 10<sup>_−_4</sup> , and the fp64 difference from the original computation is at most 1.6 _×_ 10<sup>_−_6</sup> .

These checks validate the numerical consistency of the reported full-precision transformations and their offline weight fusion.

For both architectures, rotations are folded offline, while activation-side source scaling and clipping are handled within the existing A4 quantization kernel. No kernel launches are added relative to Aligned PTQ: for speculative cycles with the same workload, the Aligned PTQ/FLASHLight counts are 632/632 for DFlash and 1005/1005 for EAGLE-3. These counts were measured on an earlier checkpoint. Rotation and range values are folded into weights or passed as kernel arguments, so launch counts are determined by the execution graph; the reported counts also apply to the range-first checkpoint. The DFlash draft’s 46 W4A4 linear operators execute as 26 GEMM launches per draft step. Unlike in DSpark, the online _R_ 4 Hadamard transform remains in separate launches, with the same launch count as in Aligned PTQ.

## F INTERFACE RANGE CALIBRATION

This section first examines draft activation outliers before rotation, motivating draft rotation while highlighting the effects of large-norm tokens that rotation alone may not resolve. We then describe the shared A4 grid of the concatenated interface and the calibration procedures, selected values, and diagnostics for source scaling and clipping. FLASHLight selects these range parameters at the initial draft basis and fixes them before rotation optimization.

### F.1 ACTIVATION OUTLIERS IN THE QUANTIZED DRAFT

Like target LLMs, drafts exhibit channel-wise outliers and very large activations (massive activations) (Figure 8). These values can widen the quantization range and reduce the resolution available for the remaining values. Rotation mitigates this effect by redistributing activations concentrated in individual channels (Ashkboos et al., 2024; Liu et al., 2025b). However, rotation preserves token norms, so the effects of large-norm tokens may persist even after channel concentration is reduced.

Figure 8: Draft activation distributions before rotation. (a) Q/K/V- and down-projection inputs in layer 2 of the DFlash draft (Llama-3.1-8B-Instruct). (b) The corresponding inputs in layer 2 of the DSpark draft (Qwen3-4B). Both drafts exhibit channel-wise outliers and massive activations, highlighting the need to address activation distributions for low-bit quantization.

### F.2 SHARED A4 GRID OF THE CONCATENATED INTERFACE

Features from different target layers have heterogeneous ranges, but per-token A4 quantization assigns the concatenated sources a shared scale and, for asymmetric quantization, a shared zero point. For a token _t_ with quantization range [ _ℓt, ut_ ], asymmetric A4 has grid spacing

$$\Delta_t = \frac{u_t - \ell_t}{2^4 - 1} \tag{23}$$

whereas DSpark’s symmetric A4 uses ∆ _t_ = max _j |xt,j|/_ (2<sup>3</sup> _−_ 1), with _xt,j_ denoting the elements of token _t_. In both cases, all sources for a token share the same grid. When a large-range source or a few extreme values determine the overall range, smaller-range sources occupy only a few quantization levels (Figure 4).

### F.3 SOURCE SCALING: CALIBRATION AND SELECTED SCALES

We select one positive scalar _αi_ per source, shared across all tokens. Table 27 lists the selected _S_<sup>_⋆_</sup> and the reconstruction objective values recorded for each architecture. The scales are selected at the initial draft basis _RD,_ 0 with _c_ = 1 and fixed during rotation optimization and deployment. For DFlash and DSpark, _S_<sup>_⋆_</sup> lies on the 2<sup>_ν/_4</sup> lattice, with _ν_ = (8 _,_ 8 _,_ 6 _,_ 2 _, −_ 1) and (13 _,_ 11 _,_ 7 _,_ 6 _,_ 0), respectively. On the DSpark range-calibration data, per-source RMS values at the feature projection input span 0.25–9.97, indicating substantial differences across sources.

Table 27: Source scales selected by FLASHLight at the initial basis _RD,_ 0 and the corresponding reconstruction objectives. For DFlash and DSpark, _J_ proj in Equation 24 is evaluated on calibration rows excluding attention-sink positions: positions 0 and 1 for DFlash and position 0 for DSpark (68,990 rows from 178 prompts and 39,754 rows from 96 prompts, respectively). EAGLE-3 reports feature-projection output NMSE after per-token RMS normalization and application of the hidden-norm gain, evaluated on 15 validation rows (1,882 tokens). The last column holds _S_<sup>_⋆_</sup> fixed and applies the deployment clipping ratio _c_<sup>_⋆_</sup> ; it is not reported for EAGLE-3, whose _c_<sup>_⋆_</sup> is selected using final hidden-state NMSE.

|Architecture|Scaling factors _S_<sup>_⋆_</sup> (_α_<sup>_⋆_</sup>)|_S_ =_I_ (_α_= 1)|_S_<sup>_⋆_</sup>(_α_<sup>_⋆_</sup>)|_S_<sup>_⋆_</sup>_, c_<sup>_⋆_</sup>|
|---|---|---|---|---|
|DFlash|(4_._0000_,_ 4_._0000_,_ 2_._8284_,_ 1_._4142_,_ 0_._8409)|0.0524|0.0162|0.0122|
|EAGLE-3|(1_._5162_,_ 1_._1204_,_ 0_._5887)|0.0927|0.0388|–|
|DSpark|(9_._5137_,_ 6_._7272_,_ 3_._3636_,_ 2_._8284_,_ 1_._0000)|0.1803|0.0554|0.0365|

_⊤_ Let _X_ denote the calibration activation matrix and _Wb,_ 0 = _RT_<sup>_WcRD,_0the projection weight at the</sup> initial basis. The scaling objective is

$$J_{\text{proj}}(S) = \frac{\left\| Q_A^{(1)}(XS)\,Q_W\!\left(S^{-1} W_{b,0}\right) - X W_{b,0} \right\|_F^2}{\left\| X W_{b,0} \right\|_F^2 + \epsilon_{\text{cal}}}. \tag{24}$$

The reference _XWb,_ 0 is independent of the candidate, and the objective jointly captures activation and weight quantization errors. For candidates evaluated on the same tensor, normalization by the fixed reference norm leaves the minimizer unchanged relative to tensor-level MSE. DSpark searches this objective using coordinate descent (2 passes) on the 2<sup>_ν/_4</sup> lattice, starting from _S_ = _I_. For DFlash, we re-evaluate 160 fixed _S_ candidates on 178 prompts. These candidates include the result of the same coordinate-descent procedure on a separate 96-prompt pool and half-octave lattice points. The deployment choice _S_<sup>_⋆_</sup> has the lowest evaluated objective in both searches. EAGLE-3 uses Adam to minimize feature-projection output NMSE after per-token RMS normalization and application of the hidden-norm gain, subject to<sup>∏︁</sup> _i_<sup>_αi_= 1.</sup>

Inputs for distribution analysis and calibration are collected at the corresponding fusion and quantization sites. For EAGLE-3, _α_ is calibrated using up to 128 tokens from each of 97 rows in the 112-row corpus (12,330 tokens) and validated on the remaining 15 rows (1,882 tokens). The distribution figures use all 112 rows.

### F.4 SOURCE SCALING VERSUS PER-CHANNEL CALIBRATION

At DFlash’s initial draft basis _RD,_ 0, we compare 5-block source scaling with SmoothQuant-style per-channel scaling (Xiao et al., 2023). For feature-projection input channel _j_, the per-channel scale is _sj_ = max _t |Xtj|_<sup>_λ_</sup> _/_ max _o |_ ( _Wb,_ 0) _jo|_<sup>1</sup><sup>_−λ_</sup> , where _t_ ranges over tokens at position 2 or later and _λ_ denotes the SmoothQuant migration strength. We multiply activation channel _j_ by 1 _/sj_ and row _j_ of _Wb,_ 0 by _sj_. Table 28 reports _J_ proj at _c_ = 1 on the 96-prompt calibration pool, which is disjoint from the 178-prompt range-search pool.

Table 28: _J_ proj by scaling parameterization at the initial draft basis _RD,_ 0 with _c_ = 1. “Sink excluded” uses 36,521 tokens after excluding positions 0 and 1; “All tokens” uses all 36,713 tokens. The SmoothQuant-style rows do not benchmark the official SmoothQuant implementation.

|Scaling configuration|Scalars|Sink excluded|All tokens|
|---|---|---|---|
|None (_S_ =_I_)|–|0.0521|0.0330|
|SmoothQuant-style per-channel, _λ_= 0_._50|20,480|0.0160|0.1092|
|SmoothQuant-style per-channel, _λ_= 0_._75|20,480|0.0154|0.1794|
|SmoothQuant-style per-channel, _λ_= 0_._85|20,480|0.0158|0.2333|
|Source scaling (5-block, _S_<sup>_⋆_</sup>)|5|0.0162|0.0454|

On the sink-excluded selection population, per-channel scaling achieves an objective 1.1–4.9% lower than that of _S_<sup>_⋆_</sup> ; source scaling therefore does not outperform it on this objective. Both reduce the objective by 69–70% relative to _S_ = _I_, with the 5-block parameterization achieving this reduction using only 5 scalars. When attention-sink tokens are included, however, the per-channel objective is 2.4–5.1 times that of _S_<sup>_⋆_</sup> ; both procedures select scales using sink-excluded tokens. Because unconstrained per-channel scaling can represent block scaling, this comparison concerns the transformations selected by the respective procedures, not the superiority of either parameter space. We do not measure acceptance for per-channel scaling and therefore draw no conclusion about the end-to-end superiority of either parameterization or the effect of verifier-guided rotation from this comparison.

### F.5 BEFORE AND AFTER SCALING

To assess source-wise range allocation, we fix the initial draft basis _RD,_ 0 and compare _S_ = _I_ with the deployment choice _S_<sup>_⋆_</sup> . Both conditions use the same activation samples and start from the same projection weight, without clipping ( _c_ = 1). Figures 9 (DFlash) and 10 (EAGLE-3) show both the activation distributions and the weight distributions after reciprocal scaling.

On the data used in these figures, with attention-sink positions (positions 0 and 1) excluded, source scaling reduces the W4A4-versus-FP projection NMSE from 0.0521 to 0.0162 for DFlash (36,521 tokens) and from 0.0881 to 0.0365 for EAGLE-3 (13,988 tokens). Including sink positions reverses this trend: the all-token NMSE increases from 0.0330 to 0.0454 for DFlash and slightly from 0.0109 to 0.0111 for EAGLE-3. These all-token values are dominated by sink tokens, which account for less than 2% of tokens and incur greater error after source scaling. DFlash and DSpark exclude sink positions from the range-search objective, so projection errors on sink tokens do not influence the selection of _S_<sup>_⋆_</sup> .

Figure 9: Activation and weight magnitudes at the DFlash feature projection (Llama-3.1-8B-Instruct), before ( _S_ = _I_ ) and after ( _S_<sup>_⋆_</sup> ) source scaling at the initial draft basis _RD,_ 0. Activations are from positions 2 and later in the 96-prompt calibration pool; weights are the full-precision inputs to the W4 quantizer. Source scaling preserves the full-precision projection output while adjusting range allocation on the low-bit grid shared by heterogeneous sources.

Figure 10: Distributions at the EAGLE-3 feature projection before ( _α_ = 1) and after ( _α_<sup>_⋆_</sup> ) source scaling at the initial Hadamard draft basis. Activation magnitudes for the three feature blocks are shown alongside weights after reciprocal scaling. Because the block-wise magnitude ordering is reversed between activations and weights, _α_<sup>_⋆_</sup> reduces the imbalance across blocks on both sides.

### F.6 CLIPPING: PER-TOKEN ACTIVATION QUANTIZATION

Let **x** = ( _x_ 1 _, . . . , xN_ ) denote an activation row and _c ∈_ (0 _,_ 1] the clipping ratio. We set the token’s lower and upper bounds to

$$\ell = c\min\!\left(\min_i x_i, 0\right), \qquad u = c\max\!\left(\max_i x_i, 0\right) \tag{25}$$

The choice _c_ = 1 retains the original range, whereas _c <_ 1 moves both bounds toward the origin. A single clipping ratio does not impose _ℓ_ = _−u_ ; the quantizer remains asymmetric.

DFlash and EAGLE-3 use 16 unsigned 4-bit codes, 0 _, . . . ,_ 15. For a row with _u > ℓ_, quantization and reconstruction are computed as

$$\Delta = \frac{u - \ell}{15}, \qquad z = \mathrm{round}\!\left(-\frac{\ell}{\Delta}\right), \qquad q_i = \mathrm{clip}\!\left(\mathrm{round}\!\left(\frac{x_i}{\Delta}\right) + z,\, 0,\, 15\right), \qquad \hat{x}_i = \Delta(q_i - z). \tag{26}$$

All channels in a row share ∆ _, z_. For an all-zero row, the implementation’s zero-range guard returns reconstructed values of 0. Rounding the zero point gives actual reconstruction endpoints of _−_ ∆ _z_ and ∆(15 _−z_ ). Thus, for DFlash and EAGLE-3, _Q_<sup>(</sup> _A_<sup>_c_)in the main text includes the integer saturation</sup> and dequantization in Equation 26.

DSpark uses symmetric per-token quantization for both its W4A4 target and draft. With row scale _s_ = _c_ max _i |xi|/_ 7, it computes _qi_ = clip(round( _xi/s_ ) _, −_ 8 _,_ 7) and ˆ︁ _xi_ = _sqi_ using 16 signed codes. Here too, the clipping ratio scales the range by _c_.

### F.7 CLIPPING CALIBRATION AND DEPLOYMENT SCOPE

Table 29 lists the clipping settings selected at the initial draft basis and fixed for rotation optimization and deployment. The subsequent diagnostics use the same settings, and the remaining QSD training settings follow Table 3. For each architecture, the target clipping settings remain unchanged whether or not draft clipping is applied. Projections sharing an activation, such as Q/K/V, reuse the same quantized activation.

Table 29: Draft clipping settings for FLASHLight. Sites are counted by logical linear-operator inputs.

|Architecture|_c_<sup>_⋆_</sup>|Clipped draft inputs|
|---|---|---|
|DFlash|0.70|Feature projection input only (the other 45 draft sites use _c_= 1)|
|EAGLE-3|0.70|8 sites: feature projection, Q/K/V, O, and gate/up/down|
|DSpark|0.60|Feature projection input only (the other 45 draft sites use _c_= 1)|

With _S_<sup>_⋆_</sup> fixed, DFlash and DSpark select the feature-projection input ratio _c_ that minimizes _J_ proj over a 10-point grid (1.00–0.60). For DFlash, _J_ proj decreases from 0.0162 at _c_ = 1 to 0.0122 at _c_ = 0.70, then increases to 0.0124 at _c_ = 0.65. For DSpark, the best tested value, _c_ = 0.60 (0.0365), is the grid’s lower bound; smaller values of _c_ were not explored.

EAGLE-3 selects the clipping ratio shared across its 8 sites using the full draft’s final hidden-state NMSE relative to the 16-bit draft. On the 11-point grid (0.50–1.00), the NMSE values at _c_ = 0.65 _,_ 0.70 _,_ 0.75 are 0.22183 _,_ 0.20368 _,_ 0.20616 on the calibration rows and 0.21804 _,_ 0.20008 _,_ 0.20239 on the validation rows. Both sets attain their lowest NMSE at _c_ = 0.70, which is used during range-first rotation optimization and deployment. Clipping is selected by reconstruction error, not by maximizing the code entropy _H_ ( _Q_ ) or efficiency _η_ defined in Appendix F.8.

### F.8 CODE OCCUPANCY, ENTROPY, AND EFFICIENCY

We compute the code histogram by quantizing each token with its own ∆ _, z_ (scale _s_ for DSpark), then pooling the codes of the analyzed activation elements. For DSpark, signed codes are reindexed as _k_ = _q_ +8, mapping _q_ = _−_ 8 _, . . . ,_ 7 to _k_ = 0 _, . . . ,_ 15. Let _N_ all denote the total number of elements and _nk_ the count for code _k_. Then

$$p_k = \frac{n_k}{N_{\text{all}}} = \frac{1}{N_{\text{all}}} \sum_i \mathbf{1}[q_i = k], \qquad \sum_{k=0}^{15} p_k = 1. \tag{27}$$

Each bar in Figure 11 represents _pk_.

The Shannon entropy (Shannon, 1948) of the code-occupancy distribution and its normalized efficiency are

$$H(Q) = -\sum_{k=0}^{15} p_k \log_2 p_k, \quad 0 \le H(Q) \le 4, \qquad \eta = \frac{H(Q)}{\log_2 16} = \frac{H(Q)}{4}, \qquad \eta(\%) = 100 \frac{H(Q)}{4}. \tag{28}$$

We use 0 log2 0 = 0. If all activations map to one code, _H_ = 0; uniform use of all 16 codes gives _H_ = 4 and _η_ = 1. For a general _b_-bit quantizer, _η_ = _H/b_.

The _effective number of codes_, corresponding to a uniform distribution with the same entropy, is

$$N_{\text{eff}} = 2^{H(Q)} \tag{29}$$

This differs from the number of nonempty codes. For the uniform distribution _Uk_ = 1 _/_ 16, we also have

$$D_{\text{KL}}^{(2)}(p \parallel U) = 4 - H(Q), \qquad \eta = 1 - \frac{D_{\text{KL}}^{(2)}(p \parallel U)}{4}, \tag{30}$$

where _D_ KL<sup>(2)uses base-2 logarithms.A higher</sup><sup>_η_indicates more uniform code usage.Because quan-</sup> tization parameters vary across rows (∆ _, z_ for the asymmetric quantizer), pooled entropy is not interpreted as the amount of preserved feature information.

### F.9 OBSERVED CODE-UTILIZATION CHANGES

Table 30 reports the effect of changing only the clipping ratio from _c_ = 1 to its deployment value _c_<sup>_⋆_</sup> . The initial draft basis _RD,_ 0, deployment scales _S_<sup>_⋆_</sup> , input samples, and W4 weights are fixed. Figure 11 shows the corresponding proportions of the 16 codes. For each architecture, we collect 8,192 feature-projection input rows (2,048 per dataset) from the first 40 prompts of each of the four evaluation datasets, pooling prompt-ingestion and decode events. These captures are used only for diagnostics, not for range calibration. Attention-sink rows are excluded: positions 0 and 1 of each prompt-turn for DFlash, the first row of each prompt-turn for EAGLE-3, and position 0 for DSpark (74, 35, and 36 rows, respectively). Sites and ratios are specified in Appendix F.7.

Table 30: Code utilization before and after clipping on identical activation samples. Arrows indicate changes from _c_ = 1 to the listed deployment ratio _c_<sup>_⋆_</sup> ; attention-sink rows are excluded.

|Projection|_c_<sup>_⋆_</sup>|_H_(_Q_)(bits)|_η_(%)|_N_eff|
|---|---|---|---|---|
|DFlash interface|0.70|2_._8009_→_3_._2511|70_._0_→_81_._3|6_._97_→_9_._52|
|EAGLE-3 interface|0.70|2_._5437_→_2_._9492|63_._6_→_73_._7|5_._83_→_7_._72|
|DSpark interface|0.60|2_._3310_→_3_._0202|58_._3_→_75_._5|5_._03_→_8_._11|

Normalized efficiency increases by 11.3, 10.1, and 17.2 percentage points for DFlash, EAGLE-3, and DSpark, respectively. Entropy increases by approximately 0.41–0.45 bits for DFlash and EAGLE-3 and by 0.69 bits for DSpark. Only 0.42%, 0.48%, and 0.89% of activations are clipped in DFlash, EAGLE-3, and DSpark, respectively, all below 1%. These observations are consistent with allowing saturation in a small fraction of the tails to improve resolution in the central region.

Figure 11: Pooled code occupancy under controlled clipping. Each panel compares the 16-code proportions obtained from identical activation samples with _c_ = 1 (gray) and the deployment ratio _c_<sup>_⋆_</sup> (blue), at the initial draft basis and deployment source scales ( _S_<sup>_⋆_</sup> ; _α_<sup>_⋆_</sup> for EAGLE-3). Attention-sink rows are excluded. DFlash and EAGLE-3 show asymmetric per-token codes 0 _, . . . ,_ 15; DSpark shows symmetric per-token codes _−_ 8 _, . . . ,_ 7.

### F.10 RECONSTRUCTION QUALITY UNDER CONTROLLED CLIPPING

The clipping rate is _N_ all<sup>_−_1</sup> ∑︁ _i_<sup>**1**[</sup><sup>_xi<ℓi_or</sup><sup>_xi>ui_],whereastheboundary-coderateis</sup><sup>_p_0+</sup><sup>_p_15</sup> (the combined proportion of codes _−_ 8 and 7 for DSpark). Both are distinct from entropy. Stronger clipping can improve code utilization while increasing tail saturation error, so reconstruction error and AL are evaluated separately. To isolate clipping’s effect on the projection output, we fix the deployment scales _S_<sup>_⋆_</sup> and initial draft basis _RD,_ 0. Within this subsection, let _X_ = **H**<sup>˜︁</sup> _S_<sup>_⋆_</sup> denote the scaled input and _Wc_<sup>range</sup> _⊤_ ( _S_<sup>_⋆_</sup> )<sup>_−_1</sup> _RT_<sup>_WcRD,_0thecorrespondingweight.Holding</sup> _W_ = _QW_ ( _Wc_<sup>range</sup> ) fixed in both conditions, we compute

$$\mathrm{NMSE}_A(c) = \frac{\left\| Q_A^{(c)}(X) - X \right\|_F^2}{\|X\|_F^2 + \epsilon_{\text{cal}}}, \qquad \mathrm{NMSE}_{\text{proj}|W_4}(c) = \frac{\left\| Q_A^{(c)}(X)W - XW \right\|_F^2}{\|XW\|_F^2 + \epsilon_{\text{cal}}}. \tag{31}$$

The second metric uses full-precision activations passed through the same W4 weight as its reference, isolating the effect of activation quantization with the quantized weight fixed. By contrast, the reference for the full W4A4 error is _XWc_<sup>range</sup> .

Table 31: Activation and projection NMSE before and after clipping (Equation 31). All three rows are clip-only comparisons with the initial draft basis and deployment scales _S_<sup>_⋆_</sup> fixed; only _c_ changes from 1 to _c_<sup>_⋆_</sup> . Attention-sink rows are excluded. Reduction denotes the relative decrease in NMSEproj _|W_ 4.

|Projection|_c_<sup>_⋆_</sup>|NMSE_A_|NMSEproj_|W_4|Reduction (%)|
|---|---|---|---|---|
|DFlash interface|0.70|0_._03182_→_0_._01709|0_._009559_→_0_._005355|44.0|
|EAGLE-3 interface|0.70|0_._03702_→_0_._02203|0_._032345_→_0_._017188|46.9|
|DSpark interface|0.60|0_._04673_→_0_._02041|0_._034523_→_0_._016791|51.4|

All three rows vary only clipping. Including attention-sink rows substantially changes the absolute values of NMSEproj _|W_ 4 (DFlash 0.030695 _→_ 0.017090, EAGLE-3 0.009077 _→_ 0.005067, and DSpark 0.131448 _→_ 0.048726), but the relative reductions remain in the same direction at 44.3%, 44.2%, and 62.9%, respectively. Because the prompt/decode mix and sample population differ across rows, we do not directly compare their absolute NMSE values.

## G VERIFIER-GUIDED ROTATION OPTIMIZATION

This section specifies the distributions, gradients, and implementation of the quantization-induced suffix decay (QSD) loss. Matched comparisons that vary only the objective under the same range-first conditions are reported in Appendix C; calibration-order ablations are reported in Table 15.

### G.1 TRAINABLE PARAMETERS AND QUANTIZED FORWARD

Let Θ _T_ and _RT_ denote the original target weights and rotation, and Θ _D_ the original draft weights. Range-first calibration selects source scaling and clipping at the initial draft rotation. With _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> and Θ _T , RT ,_ Θ _D_ fixed, we optimize only the orthogonal draft rotations _RD_ = _{Rr}r∈I_. The residual rotation _RD_ is parameterized as

$$R_D = R_{D,0} D, \qquad D = \mathrm{Cayley}(A), \qquad A = -A^\top \tag{32}$$

Depending on the architecture, we also optimize _R_ 2 over the attention-head dimension. Writing the rotation-dependent effective weight as

$$W_{\text{eff}}(R_D) = \mathrm{Fuse}\!\left(\Theta_D, R_T, S^\star, R_D\right) \tag{33}$$

we quantize both the current effective weight and the activations using the deployment quantization rules in every forward pass, then compute the draft distribution. The range parameters remain fixed, but the W4 weight errors and the A4 errors of draft-internal activations can change as the rotations are updated.

We also apply _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> along the path from target features to the draft context or K/V, so that rotation optimization accounts for the prediction effects of residual input error after calibration. Frozen target features and logits can be cached for their corresponding prefixes. In contrast, draft context and K/V depend on the rotations being optimized and must be computed using the current rotations. Reusing draft K/V from a fixed earlier rotation would not implement the same forward computation.

### G.2 TARGET–DRAFT DISTRIBUTIONS AT ANCHOR POSITIONS

Let _i_ index the prediction block and _d_ the draft position within it. Multiple anchors may be selected from a single dataset row. DFlash uses the token at sequence position _ai_ as the anchor in slot 0 and predicts _K_ = 9 mask slots; slot 0 is excluded from the loss. Let **l** _T,i,d_ and **l** _D,i,d_ ( _RD_ ) denote the verifier and draft logits at the compared position. Then

$$p_{i,d} = \mathrm{sg}\!\left[\mathrm{softmax}(l_{T,i,d})\right], \qquad q_{i,d}(R_D) = \mathrm{softmax}\!\left(l_{D,i,d}(R_D)\right) \tag{34}$$

where sg denotes stop-gradient and the teacher is the deployed quantized verifier. Cached features and logits correspond to the prefixes used to generate them.

For DFlash, we obtain _pi,d_ in Equation 34 by teacher-forcing the target’s greedy continuation. The draft computes _qi,d_ in parallel from the anchor, mask block, and target features; preceding draft proposals are not provided as token inputs. When using an autoregressive draft’s own proposal path, we compare against the distributions assigned by the verifier along that path. In our EAGLE-3 setup, the current quantized draft generates a 6-node greedy chain at each update using the current rotation and _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> . At each node, the teacher is the W4A4 verifier distribution conditioned on that path.

The overlap and TV over the common vocabulary are

$$a_{i,d} = \sum_{v \in \mathcal{V}} \min\!\left(p_{i,d}(v), q_{i,d}(v)\right), \qquad \mathrm{TV}(p_{i,d}, q_{i,d}) = \frac{1}{2}\sum_{v \in \mathcal{V}} \left|p_{i,d}(v) - q_{i,d}(v)\right| = 1 - a_{i,d} \tag{35}$$

For a reduced draft vocabulary, we map token IDs to the target vocabulary and assign zero draft probability to unsupported tokens. This zero extension differs from renormalizing the verifier distribution within the draft subset. Zero-support tokens can make full-vocabulary KL( _p∥q_ ) diverge, so KL-based comparisons must specify how support is handled.

### G.3 QSD LOSS: PREFIX PRODUCTS AND SHARED GRADIENTS

At each anchor, the QSD loss in Equation 7 sums the prefix products _Pi,k_ =<sup>∏︁</sup><sup>_k_</sup> _d_ =1<sup>_ai,d_andnor-</sup> malizes by the valid length _Ki_ . The same overlap prefix-product structure is used in end-to-end TV loss (Li et al., 2026). When all anchors have the same valid length _K_, QSD and end-to-end TV loss normalized by draft length differ only by a rotation-independent constant. We use this objective to optimize rotations of a quantized draft while keeping its original weights frozen. Products are computed within each anchor and then averaged, without a fixed per-position discount.

**Numerical computation and masks.** Each anchor’s valid mask _mi,d_ forms a contiguous prefix. Anchor/seed slots, padding, and positions outside the valid continuation are excluded. Let _I_ + denote the anchors with _Ki_ =<sup>∑︁</sup> _d_<sup>_mi,d>_0,and let</sup><sup>_N_=</sup><sup>_|I_+</sup><sup>_|_.Verifier and draft probabilities and their</sup> overlaps are computed in fp32. To reduce underflow, we compute prefix products as

$$P_{i,k} = \exp\!\left(\sum_{d=1}^{k} \log \max(a_{i,d}, 10^{-30})\right) \tag{36}$$

and aggregate only terms with _k ≤ Ki_ . A greedy mismatch does not trigger hard masking of subsequent positions: the objective operates on soft overlaps. Anchors of length 0 are excluded, and every remaining anchor has weight 1 _/N_ , regardless of its length.

**Dependence on the preceding prefix.** For positive overlaps, let _ℓi,d_ = _−_ log _ai,d_ and consider the regime in which the numerical clamp is inactive. The derivative of QSD with respect to the negative log-overlap is

$$\frac{\partial L_{\text{QSD}}}{\partial \ell_{i,d}} = \frac{1}{N K_i} \sum_{k=d}^{K_i} P_{i,k} = b_{i,d} \tag{37}$$

An overlap contributes to every prefix term containing its position, so _bi,d_ depends on both the position and the overlap profile within the anchor. The derivative with respect to the overlap itself is

$$\frac{\partial L_{\text{QSD}}}{\partial a_{i,d}} = \frac{1}{N K_i} \left(\prod_{j<d} a_{i,j}\right) \left(1 + \sum_{k=d+1}^{K_i} \prod_{j=d+1}^{k} a_{i,j}\right) \tag{38}$$

where an empty product equals 1. Small preceding overlaps reduce the reward for the same improvement in a later overlap. This differs from assigning independent, fixed weights to later-position losses.

Collecting all rotation generators into _θ_ , we obtain

$$\nabla_\theta L_{\text{QSD}} = \sum_{i \in I_+} \sum_{d=1}^{K_i} b_{i,d} \nabla_\theta \ell_{i,d} \tag{39}$$

Gradients from different anchors and positions update the same rotation set. For positive overlaps, _bi,d_ is nonincreasing in _d_. These coefficients therefore do not uniformly upweight later-position negative-log-overlap terms. Instead, QSD couples improvement at a later position to the overlaps along the preceding prefix. This derivative characterizes the weighting structure; its practical effect is assessed under both greedy and stochastic acceptance rules in Appendix C.3. QSD yields its clearest additional AL and TPS gains under full-distribution sampling on the evaluated workloads. TVan omits prefix coupling while retaining the same anchor normalization (Appendix G.5).

**Relation to measured acceptance.** The identity between 1 _−_ TV( _p, q_ ) and expected single-token acceptance requires _p, q_ to be the verifier and actual proposal distributions conditioned on the same prefix, with acceptance rule min(1 _, p_ ( _v_ ) _/q_ ( _v_ )). The teacher-forced overlap _ai,d_ used here does not generally equal the overlap along such stochastic proposal paths or the empirical conditional acceptance _Ad_ measured by greedy argmax agreement (Equation 10 in Appendix D). QSD is therefore used as a training surrogate for prefix acceptance. We do not use the mean or product of overlaps as measured AL or as an unbiased estimator of it. We assess later-position acceptance recovery and overall performance through actual decoding.

### G.4 LK OBJECTIVES AS COMPARISON BASELINES

We use LK Losses (Samarin et al., 2026) as objective baselines. Matched comparisons with QSD use LKan, which is normalized per anchor as in QSD (Appendix G.5). Pooled LK, which lacks per-anchor normalization (Equation 44), is included as a reference row in the matched comparison and is used by the DFlash and DSpark LK arms of the calibration-order ablation. At a single position, LK- _α_ and the KL/TV family are

$$L_\alpha = -\log(a_d + \epsilon), \qquad L_\lambda = \lambda\,\mathrm{KL}(p_d \parallel q_d) + (1 - \lambda)\,\mathrm{TV}(p_d, q_d) \tag{40}$$

The LK- _α_ comparison uses

$$L_\alpha^{(i,d)} = -\log(a_{i,d} + \epsilon), \qquad \epsilon = 10^{-6} \tag{41}$$

For fixed _p_ , the gradient is

$$\nabla_\theta L_\alpha = \frac{1}{a + \epsilon} \nabla_\theta \mathrm{TV}(p, q_\theta) \tag{42}$$

Thus, LK- _α_ follows the TV gradient direction while increasing the weight of gradients at positions with smaller overlap. At points where _q_ ( _v_ ) _̸_ = _p_ ( _v_ ), let _U_ = _{v_ : _q_ ( _v_ ) _< p_ ( _v_ )_}_ and _sU_ = ∑︁ _v∈U_<sup>_q_(</sup><sup>_v_).Then</sup>

$$\frac{\partial L_\alpha}{\partial l_D(v)} = -\frac{q(v)}{a + \epsilon}\left(\mathbf{1}[v \in U] - s_U\right) \tag{43}$$

At _q_ ( _v_ ) = _p_ ( _v_ ), we use the subgradient selected by automatic differentiation.

### G.5 POOLED AND ANCHOR-NORMALIZED COMPARISON OBJECTIVES

The DFlash and DSpark LK arms of the calibration-order ablation use the pooled normalization

$$L_{\text{LK}}^{\text{pool}} = \frac{\sum_i \sum_{d=1}^{K} m_{i,d} \gamma^{d-1} L_\alpha^{(i,d)}}{\sum_i \sum_{d=1}^{K} m_{i,d} \gamma^{d-1}} \tag{44}$$

with _γ_ = 0.8, where _L_<sup>(</sup><sup>_i,d_)</sup> is the LK- _α_ loss in Equation 41. Each anchor’s total weight is proportional to the sum of its valid depth weights. QSD instead normalizes by _Ki_ within each anchor, so comparisons with pooled LK differ in both prefix coupling and anchor normalization.

To control for anchor weighting, all matched comparison objectives give valid anchors equal weight, as QSD does. For a generic per-position loss _ℓi,d_ , the anchor-normalized objective is

$$L_{\text{an}}[\ell; \gamma] = \frac{1}{N} \sum_{i \in I_+} \frac{\sum_{d=1}^{K_i} \gamma^{d-1} \ell_{i,d}}{\sum_{d=1}^{K_i} \gamma^{d-1}} \tag{45}$$

This computes a weighted mean over each anchor’s valid positions and then an equally weighted mean over valid anchors. The set _I_ + and count _N_ are defined as in Equation 7. LKan uses _ℓi,d_ = _−_ log( _ai,d_ + _ϵ_ ) with _γ_ = 0.8 or _γ_ = 1. The remaining objectives use _γ_ = 1: TVan uses _ℓi,d_ = 1 _− ai,d_ , KLan uses _ℓi,d_ = KL( _pi,d∥qi,d_ ) over the full vocabulary, and CEan uses _ℓi,d_ = _−_ log _qi,d_ ( _yi,d_ ) for the W4A4 target’s greedy token _yi,d_. DTVan and DKLan replace the teacher _p_ with sg( _q_<sup>16</sup> ), the 16-bit distribution of the same draft with quantizers and feature-projection clipping disabled.

Up to an additive constant, TVan is obtained by replacing QSD’s prefix products with individual overlaps. The QSD–TVan comparison therefore targets prefix coupling, whereas TVan versus LKan ( _γ_ = 1) compares linear and logarithmic overlap losses. The EAGLE-3 LK comparison is normalized per anchor and is identical to LKan ( _γ_ = 0.8). All anchor-normalized comparisons use the same initial rotation, range, rows, anchors, 400 updates, and final step-400 checkpoint as QSD. QSD itself does not use _γ_ .

### G.6 CAYLEY PARAMETERIZATION AND QUANTIZATION GRADIENTS

For each trainable rotation _Rr_ , we introduce an unconstrained matrix _Br_ and parameterize

$$\begin{aligned} L_r &= \mathrm{tril}(B_r, -1), \qquad A_r = L_r - L_r^\top, \\ D_r &= \left(I - \frac{1}{2}A_r\right)^{-1}\left(I + \frac{1}{2}A_r\right), \qquad R_r = R_{r,0} D_r, \end{aligned} \tag{46}$$

Since _A_<sup>_⊤_</sup> _r_<sup>=</sup><sup>_−Ar_,we have</sup><sup>_D_</sup> _r_<sup>_⊤Dr_=</sup><sup>_I_;</sup><sup>_Rr_is therefore orthogonal whenever</sup><sup>_Rr,_0is orthogonal.</sup> Setting _Br_ = 0 gives _Dr_ = _I_ , so the step-0 rotation matches the initial Aligned PTQ rotation. The Cayley map can be implemented with a linear solve rather than an explicit inverse. With _Pr_ = _I − Ar/_ 2, its differential is

$$dD_r = P_r^{-1}(dA_r)(D_r + I) = \frac{1}{2} P_r^{-1}(dA_r) P_r^{-1} \tag{47}$$

Gradients propagate through _Rr, Dr, Ar_ to _Br_ . Adam (Kingma & Ba, 2015) updates the generators, while the Cayley map maintains orthogonality in each forward pass.

We use the straight-through estimator (STE) for forward passes involving low-bit rounding. For a quantize–dequantize operator _Q_ , the STE

$$Q_{\text{STE}}(X) = X + \mathrm{sg}\!\left[Q(X) - X\right] \tag{48}$$

uses quantized values in the forward pass and the identity gradient in the backward pass. W4 scales are computed from the current rotated weights using the run’s quantization rules, but scale/zero-point search and integer rounding are not differentiated.

**Algorithm 1** Range-first FLASHLight with QSD rotation optimization

**Require:** Frozen Θ _T ,_ Θ _D, RT_ ; initial draft rotations _RD,_ 0 **Require:** Range-calibration data _D_ cal and rotation-training data _D_ rot, disjoint from test data; valid horizon _K_ , update budget _T_ upd, learning rate _η_ **Require:** Deployment quantizer _Q_ dep **Ensure:** Packed draft Θ<sup>ˆ︁</sup> _D_ and range _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> 1: _B ←_ 0 2: _S_<sup>_⋆_</sup> _←_ SEARCHSCALINGMSE( _RD,_ 0 _, c_ = 1 _, D_ cal) 3: _c_<sup>_⋆_</sup> _←_ SEARCHCLIPPINGMSE( _RD,_ 0 _, S_<sup>_⋆_</sup> _, D_ cal) 4: Freeze _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> throughout rotation learning 5: **for** _t_ = 1 _, . . . , T_ upd **do** 6: _RD ←_ CAYLEYROTATIONS( _B, RD,_ 0) 7: ( _X , m_ ) _←_ SAMPLEPREFIXES( _D_ rot _, K_ ; _RD, S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> ) _▷_ EAGLE-3: self-rollout 8: ( _p, H_ ) _←_ sg( _FT_ ( _X_ ; Θ _T , RT_ )) 9: _W_ eff _←_ FUSE(Θ _D, RT , S_<sup>_⋆_</sup> _, RD_ ) 10: _q ← FD_<sup>STE</sup> ( _X , H_ ; _W_ eff _, S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> ) 11: _L ←_ QSDLOSS( _p, q, m_ ) _▷_ Eq. 7 12: _B ←_ ADAMUPDATE( _B, ∇BL, η_ ) 13: **end for** 14: _R_<sup>_⋆_</sup> _D_<sup>_←_CAYLEYROTATIONS(</sup><sup>_B, RD,_0); freeze</sup><sup>_R_</sup> _D_<sup>_⋆_</sup> _▷_ final step- _T_ upd checkpoint 15: Θ<sup>ˆ︁</sup> _D ←_ FUSEANDQUANTIZE(Θ _D, RT , RD_<sup>_⋆, S⋆, c⋆, Q_dep)</sup> 16: **return** (Θ<sup>ˆ︁</sup> _D, S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> )

### G.7 RANGE-FIRST OPTIMIZATION PROCEDURE

Algorithm 1 performs tensor-level MSE-based range search followed by QSD rotation optimization.

The function SamplePrefixes returns architecture-specific token prefixes _X_ and valid mask _m_ . DFlash and DSpark use teacher forcing on W4A4-target greedy continuations, so their prefixes do not depend on the rotations. EAGLE-3 instead uses greedy chains generated by the quantized draft under the current _RD_ and _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> ; its prefixes therefore depend on the rotations and are regenerated at each update. Discrete proposal selection is not differentiated.

_FT_ returns quantized target distributions and features for the given prefixes. CayleyRotations and _FD_<sup>STE</sup> use Equations 46 and 48, respectively. Fuse incorporates the rotations into the weights through differentiable operations. _FD_<sup>STE</sup> includes the draft context/K/V path with the calibrated range, and draft tensors that depend on the current rotations are recomputed in that forward pass.

Both range searches use tensor-level reconstruction error at the initial rotation _RD,_ 0, selecting source scales before evaluating clipping candidates. DFlash and DSpark use coordinate descent (2 passes) on the 2<sup>_ν/_4</sup> lattice, starting from _S_ = _I_ . DFlash additionally re-evaluates 160 fixed candidates, including the coordinate-descent result, on a separate set of 178 prompts; the same _S_<sup>_⋆_</sup> has the lowest objective among these candidates. EAGLE-3 selects _α_ by minimizing RMS-normalized feature-projection output NMSE with Adam. Effective weights are re-quantized for every candidate and rotation update, but _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> are not recalibrated after rotation optimization. For the four-dataset controls in Table 3, we evaluate the final checkpoint after update _T_ upd = 400.

## H SYSTEM IMPLEMENTATION AND RUNTIME ANALYSIS

This section describes draft cost, acceptance, native INT4 execution, roofline accounting, and optimized deployment throughput. Expanded six-dataset measurements appear in Appendix B, and the fixed-checkpoint split-K A/B follows the controlled protocol in Appendix A.6. The earlier DFlash peak-memory comparison is retained in Table 34.

### H.1 DRAFT COST, ACCEPTANCE, AND ACCELERATION LIMITS

**Measured phase shares and throughput opportunity.** The core latencies in Figure 2a are measured on an RTX 4090 with the Llama-3.1-8B-Instruct target in 16-bit, W8A8 SmoothQuant (Xiao et al., 2023), or W4A4 SpinQuant, while keeping the draft in 16-bit. Each phase share is computed relative to the sum of the drafting and verification latencies. Figure 2b reports decode-phase throughput at batch size 1, aggregated over repeated measurements on 352 requests: both turns of the 80 MT-Bench questions and 64 prompts each from GSM8K, ShareGPT, and HumanEval, with at most 128 generated tokens per request. DFlash and EAGLE-3 use Llama-3.1-8B-Instruct as the target, whereas DSpark uses Qwen3-4B. This workload and aggregation differ from the six-dataset TPS evaluation in Table 4. Ideal PTQ (T-4, D-4) is an estimate that combines the Aligned PTQ execution cost with the 16-bit draft’s AL from the same measurement setting. It represents retaining the 16-bit draft’s AL at W4A4 draft execution cost under the same W4A4 target.

**Latency model.** We derive upper bounds on further acceleration from the W4A4-target, 16-bit-draft configuration in Figure 2a. The workload and speculative configuration are fixed, and draft generation and target verification are assumed to execute sequentially. Let _TD_ and _TV_ denote their respective mean latencies per cycle. The core latency and the draft’s share of it are

$$T_{\text{core}} = T_D + T_V, \qquad \rho_D = \frac{T_D}{T_D + T_V} \tag{49}$$

The measured ( _TD, TV_ ) are (5.92 _,_ 7.58) ms for EAGLE-3 and (3.85 _,_ 6.46) ms for DFlash, giving _ρD_ of approximately 43.9% and 37.3%, respectively. These workload-specific phase shares also reflect differences in verification budget (60 and 10) and drafting strategy (sequential autoregressive versus parallel diffusion). We first derive bounds with AL held fixed.

**Target-only acceleration.** If only target verification is accelerated by a factor of _sT ≥_ 1, with draft cost and AL fixed, the core-latency speedup is

$$S_T(s_T) = \frac{T_D + T_V}{T_D + T_V / s_T} = \frac{1}{\rho_D + (1 - \rho_D)/s_T}, \qquad S_T^{\max} = \lim_{s_T \to \infty} S_T(s_T) = \frac{1}{\rho_D}. \tag{50}$$

The remaining draft cost determines the target-only acceleration limit.

**Draft optimization opportunity.** Keeping the same W4A4 target and accelerating draft generation by a factor of _sD ≥_ 1 gives

$$S_D(s_D) = \frac{T_D + T_V}{T_D / s_D + T_V} = \frac{1}{\rho_D / s_D + (1 - \rho_D)}, \qquad S_D^{\max} = \lim_{s_D \to \infty} S_D(s_D) = \frac{1}{1 - \rho_D}. \tag{51}$$

Here, _sD_ is the speedup of the entire draft-generation phase. Table 32 reports both limits and an illustrative case with _sD_ = 2.

Table 32: Theoretical headroom for further acceleration from the current W4A4-target, 16-bit-draft configuration, with AL fixed and only drafting and verification latency included. _SD_ (2) assumes a twofold acceleration of draft generation; it is not a measured quantization speedup.

|Architecture|_ρD_|_S_<sup>max</sup><br>_T_|_SD_(2)|_S_<sup>max</sup><br>_D_|
|---|---|---|---|---|
|EAGLE-3|43_._9%|2_._28_×_|1_._28_×_|1_._78_×_|
|DFlash|37_._3%|2_._68_×_|1_._23_×_|1_._60_×_|

**Break-even condition.** For the same target, let _r_ denote the 16-bit-draft configuration and _q_ the quantized-draft configuration. Define _ρ_ = AL _q/_ AL _r_ and _τ_ = _T_ cycle _,q/T_ cycle _,r_ , and let TPS denote output tokens per second. Under the cycle-cost approximation,

$$\frac{\mathrm{TPS}_q}{\mathrm{TPS}_r} \approx \frac{\rho}{\tau}, \qquad \mathrm{TPS}_q > \mathrm{TPS}_r \iff \rho > \tau \tag{52}$$

Draft quantization therefore accelerates decoding only when the relative reduction in cycle cost exceeds the relative reduction in output tokens per cycle. This relation applies at batch size 1 when each configuration’s cycle time and AL are aggregated from the same run over the same set of cycles.

**Acceptance and remaining overhead.** Let _r_ AL = AL _q/_ AL16 denote the quantized-draft AL relative to the 16-bit draft, equal to _ρ_ in Equation 52. Let _TO ≥_ 0 be the remaining cycle latency, neither included in nor overlapping with drafting and verification, and let _fD_ = _TD/_ ( _TD_ + _TV_ + _TO_ ) denote the draft’s share of the full cycle. Assuming verification latency and _TO_ remain unchanged, the throughput ratio in terms of output tokens per cycle (AL) is

$$S_{\text{decode}} = \frac{\mathrm{AL}_q / (T_D / s_D + T_V + T_O)}{\mathrm{AL}_{16} / (T_D + T_V + T_O)} = \frac{r_{\text{AL}}}{f_D / s_D + (1 - f_D)}. \tag{53}$$

The break-even condition is therefore

$$\frac{r_{\text{AL}}}{s_D} > \frac{f_D}{s_D} + (1 - f_D) \tag{54}$$

If _TO >_ 0, then _fD < ρD_ , reducing the acceleration headroom relative to the core-latency-only model. AL and cycle latency must be aggregated from the same runtime workload. If changes in proposal count, sequence length, or scheduling alter _TV_ and _TO_ , the comparison must use the actual cycle latency rather than assume fixed costs.

**Hardware opportunity depends on phase and batch.** Phase-level arithmetic intensity is the ratio of total operations to total logical bytes. The corresponding roofline is an upper-bound analysis that depends on GEMM shape and batch size, not a measurement incorporating actual memory traffic, kernel launches, attention, or normalization costs. For native INT4 GEMMs, the analysis uses the corresponding backend’s INT4 Tensor Core compute roof.

### H.2 NATIVE INT4 CUSTOM BACKEND

DFlash, EAGLE-3, and DSpark use a native INT4 custom backend for W4A4 execution. This subsection describes how asymmetric A4 operations are executed with signed-INT4 GEMMs and how operands are packed. The numerical parity, kernel-tuning, and SASS results reported here come from backend audits for DFlash and EAGLE-3. DSpark execution settings are listed in Table 2, and the runtime measurement protocol for all three architectures is provided in Appendix A.6.

DFlash and EAGLE-3 use asymmetric unsigned A4 activation quantization with per-token scales and integer zero points, whereas the deployed Tensor Core GEMM accepts signed s4 operands. Rather than replace the quantizer with a symmetric one, the backend uses integer recentering and zero-point correction to compute the same quantized linear operation. DSpark uses symmetric per-token A4, stored as unsigned 4-bit codes with zero point 8, and therefore uses the same kernel path. With zero point 8, the correction term in Equation 55 vanishes. The underlying integer dot-product identity is

$$\sum_k (q_k - z) w_k = \sum_k (q_k - 8) w_k + (8 - z)\sum_k w_k. \tag{55}$$

Here, _qk_ is an unsigned activation code, _z_ the zero point, and _wk_ a signed weight code. Multi-row GEMMs use CUTLASS-based native s4 _×_ s4 MMA with INT32 accumulation, while the single-row path retains specialized GEMV/dp4a dispatch.

**Exact unsigned-to-signed recentering.** Let _qik ∈{_ 0 _, . . . ,_ 15 _}_ denote the codes in activation row _i_ , with zero point _zi_ and scale _sa,i_ . Let _wjk_ denote output-major weight codes, _sw,j, bj_ the scale and bias for output channel _j_ , and _K_ in the input dimension. The original asymmetric integer dot product is

$$a_{ij} = \sum_{k=1}^{K_{\text{in}}} (q_{ik} - z_i) w_{jk} \tag{56}$$

Using signed codes _qik_<sup>_s_=</sup><sup>_qik −_8</sup><sup>_∈{−_8</sup><sup>_, . . . ,_7</sup><sup>_}_gives</sup>

$$t_{ij} = \sum_{k=1}^{K_{\text{in}}} q_{ik}^s w_{jk}, \qquad r_j = \sum_{k=1}^{K_{\text{in}}} w_{jk}, \qquad a_{ij} = t_{ij} + (8 - z_i) r_j. \tag{57}$$

This identity is exact in the integer domain. Native s4 MMA computes _tij_ , while _rj_ is precomputed and stored as row-sum metadata associated with the packed weights. Including scales and bias, the multi-row output is

$$y_{ij} = \left(t_{ij} + (8 - z_i) r_j\right) s_{w,j} s_{a,i} + b_j. \tag{58}$$

Thus, the unsigned A4 zero point is accounted for exactly rather than removed or approximated. Within the verified input-dimension range, neither integer accumulation nor correction overflows, and the relevant integer terms converted to FP32 in the epilogue are exactly representable. The floating-point scale order is preserved separately to maintain parity.

**Packing and fused conversion.** The existing INT4 weight packing is compatible with the packed operand layout of the CUTLASS/NVIDIA m16n8k64.s4 MMA fragment used here. Each uint32 stores 8 consecutive nibbles along the _k_ dimension, with lower-order nibbles corresponding to smaller _k_ . The backend therefore requires no separate weight repacking.

Flipping the sign bit of a 4-bit pattern and interpreting the result as a two’s-complement signed value gives

$$s4(q \oplus 8) = q - 8. \tag{59}$$

The XOR result is a bit pattern; s4 specifies its signed 4-bit interpretation. For a byte containing two nibbles, the operation is XOR with 0x88. We fuse this conversion into the signed output path of the RMSNorm/quantization kernel, producing signed activations without an additional conversion kernel or launch. Activation-side scaling and clipping are also applied on the fly in the same quantization kernel, without separate scaling/clipping launches or intermediate activation materialization. Buffer pools are separated by signedness to prevent aliasing between unsigned and signed execution paths.

**Bit-exact scale order.** The reference kernel applies the two FP32 scales in different orders for GEMM and GEMV. Letting _a_ denote the accumulator after integer correction,

$$y_{\text{GEMM}} = \left((a s_w) s_a\right) + b, \qquad y_{\text{GEMV}} = \left((a s_a) s_w\right) + b. \tag{60}$$

These orders are equivalent in real arithmetic but can differ after FP32 rounding. Let _M_ denote the number of activation rows. Using only the GEMM order in the initial CUTLASS epilogue produced a 1-ULP BF16 difference from the _M_ = 1 reference, leading to mismatches in 6 of 27 speculative-decoding output comparisons. The final implementation selects the reference scale-multiplication order according to _M_ and the execution path, restoring bit-exactness in those parity checks. These checks concern replacement kernels for the same quantized computation, not output identity between 16-bit and quantized drafts.

**Kernel tuning.** Kernel selection depends on GEMM shape and batch size. Candidates must pass the output-equivalence checks before performance selection. The deployment results in Section 4.3 use the split-K-optimized native INT4 backend. The controlled DSpark end-to-end comparison appears in Appendix H.3.

**Native INT4 scope.** The multi-row GEMM path uses native signed-INT4 MMA (IMMA.16864.S4.S4.SAT). Specialized single-row GEMV, 16-bit operators, attention, and other pipeline components need not execute on INT4 Tensor Cores.

### H.3 ADDITIONAL SPLIT-K OPTIMIZATION

We measure the effect of split-K optimization on the native INT4 backend. A separate DSpark A/B on the original four-dataset workload keeps the checkpoint fixed and passes output-equivalence checks. The values below describe this implementation comparison, rather than the expanded six-dataset sampling experiments. Each arm is measured in five timing blocks. This fixed-checkpoint kernel A/B is separate from the six-dataset end-to-end performance results in Appendix B.

### H.4 ROOFLINE ACCOUNTING

Let _Gϕ_ denote the GEMMs in phase _ϕ_ . For each GEMM, let _Fg_ be its operation count and _Bg_ its logical bytes, calculated from tensor sizes and precision. The phase-level arithmetic intensity and theoretical roofline are

$$I_\phi = \frac{\sum_{g \in G_\phi} F_g}{\sum_{g \in G_\phi} B_g}. \tag{61}$$

$$P_\phi^{\text{roof}} = \min\!\left(P_{\text{peak}}, \mathrm{BW}_{\text{peak}} I_\phi\right). \tag{62}$$

The roofline estimates an upper bound as the smaller of the compute peak at the relevant precision and the throughput permitted by peak memory bandwidth at the modeled arithmetic intensity. The logical bytes _Bg_ in Equation 61 are computed from each GEMM’s operand and output sizes. This accounting does not measure cache reuse, device-memory transactions, or inter-kernel traffic, and excludes attention, quantization, launch, and synchronization costs.

Figure 3 uses DFlash / Llama-3.1-8B-Instruct on an RTX 4090 at batch size 16, prompt length 512, and verification budget 10. Native INT4 GEMMs and 16-bit operations use their respective compute roofs. In this modeled configuration, W4A16 drafting and verification are limited by the FP16/BF16 compute ceiling, indicating an opportunity to exploit low-bit arithmetic in addition to reducing weight traffic. This logical-byte roofline does not represent measured traffic or latency; actual speedup also depends on GEMM shape, batch size, backend, and non-GEMM costs.

Table 33: Controlled DSpark throughput before and after the additional optimization (tokens/s). Marlin receives the common target-side change.

||B1||B16||
|---|---|---|---|---|
|Configuration|Before|After|Before|After|
|W4A16 GPTQ Marlin|710.0|772.8|4439.0|4770.0|
|FLASHLight-QSD|697.0|781.8|4735.0|5341.0|

### H.5 BATCH SCALING AND RUNTIME INTERPRETATION

**Cycle cost and accepted output.** Let _nj_ denote the number of tokens actually emitted in cycle _j_ of a sequence. The mean time per output token over the same evaluation interval is

$$T_{\text{token}} = \frac{\sum_j (T_{\text{draft},j} + T_{\text{verification},j} + T_{\text{other},j})}{\sum_j n_j} = \frac{T_{\text{cycle}}}{\mathrm{AL}}, \qquad \mathrm{AL} = \frac{\sum_j n_j}{C}. \tag{63}$$

Here, _C_ is the number of cycles in that interval; this is the aggregated form of Equation 1. In batched execution, emitted tokens and wall time are aggregated over all active sequences. Per-sequence AL therefore cannot be substituted directly into a formula using batch wall time.

**Optimized backend results.** The six-dataset DFlash and DSpark results in Appendix B use the optimized native INT4 backend. The updated EAGLE-3 results in Table 36 extend this coverage to a tree-based drafter: FLASHLight exceeds W4A16 GPTQ (Marlin) by 2.6–7.8% over batch sizes 1–16 under the same SpinQuant W4A4 verifier. These measurements replace the EAGLE-3 throughput comparison from the earlier backend, without changing its greedy acceptance evaluation (Table 35).

### H.6 PEAK MEMORY IN THE ORIGINAL DFLASH DEPLOYMENT STUDY

Table 34 retains the DFlash peak allocated memory results from the original four-dataset study. FLASHLight W4A4 and W4A16 GPTQ differ by only 0.03–0.04 GiB across batch sizes 1–16 (0.15–0.26% of W4A16 peak memory). These earlier memory measurements are provided for deployment context and should not be interpreted as memory measurements from the revised six-dataset TPS experiment.

Table 34: DFlash peak allocated memory (GiB) for W4A16 and W4A4 drafting in the original four-dataset deployment study. This is a historical memory comparison, not a new optimized-backend TPS measurement.

|Draft|B1|B2|B4|B8|B16|
|---|---|---|---|---|---|
|W4A16 GPTQ|15.22|15.52|16.12|17.34|19.76|
|W4A4 FLASHLight|15.18|15.48|16.09|17.31|19.73|

### H.7 QUANTIZATION GRANULARITY AND MIXED-PRECISION ALTERNATIVES

**Group-wise scales.** Independent source or group scales can mitigate shared-range errors, but change scale handling along the GEMM reduction dimension. Omitting zero points and bias, per-token activation and per-output-channel weight scales can be applied after integer accumulation, whereas independent group scales generally remain inside the group reduction:

$$\hat{y}_{t,o}^{\text{token}} = s_t^A s_o^W \sum_j q_{t,j}^A q_{j,o}^W, \qquad \hat{y}_{t,o}^{\text{group}} = \sum_g s_{t,g}^A s_{g,o}^W \sum_{j \in G_g} q_{t,j}^A q_{j,o}^W.$$

Here, _t, o, j_ index tokens, output channels, and input channels, and _Gg_ is a group of input channels. QServe identifies CUDA-core partial-sum dequantization in the GEMM main loop as a bottleneck in the group-wise W4A4 implementations it analyzes (Lin et al., 2025). This does not preclude efficient group-wise kernels or imply a universal slowdown.

**Fine-grained mixed precision.** Assigning different precisions within a projection likewise entails precision-aware execution. MixLLM uses two-step dequantization and software pipelining (Zheng et al., 2026), while COMET develops mixed-precision layouts, W4Ax kernels, and SM scheduling (Liu et al., 2025a). These systems demonstrate that efficient mixed precision is possible through algorithm–system co-design.

**FLASHLight’s design scope.** Our source scales are fixed across tokens, with reciprocal scaling folded into the weights, rather than independent runtime quantization scales for each source. Equation 4 therefore retains per-token A4 and per-output-channel W4 without group-dependent partial-sum scaling or mixed-precision partitioning of the projection. The usual scale and zero-point corrections remain (Appendix H.2). Keeping the entire projection at INT8 or 16-bit is a distinct operator-level alternative; it does not inherently require fine-grained mixed-precision kernels. Our contribution is acceptance recovery within the specified W4A4 execution structure, not universal performance superiority over other granularities or precisions.

## I RESULTS FOR TREE-BASED DRAFTING: EAGLE-3

The main text focuses on DFlash and DSpark, which use fixed-horizon block proposals. Here, we evaluate FLASHLight on EAGLE-3 (Li et al., 2025), a tree-based autoregressive drafting architecture. We retain the range-first procedure but use architecture-specific range calibration and QSD rollouts, as described below. The target is the same Llama-3.1-8B-Instruct checkpoint used for DFlash, quantized with the same W4A4 SpinQuant settings. Verification uses a tree depth of 5, top- _k_ of 10, and a verification budget of 60. Draft activations use asymmetric per-token A4 quantization with a zero point.

At the initial Hadamard basis, we calibrate the source scales _α_ with Adam by minimizing RMS-normalized feature-projection output NMSE. We select a shared clipping ratio for the 8 A4 sites—the feature projection, Q/K/V, O, and gate/up/down—by minimizing final hidden-state NMSE relative to the 16-bit draft ( _c_<sup>_⋆_</sup> = 0.70; Appendices F.3 and F.7).

For rotation optimization, QSD is computed along a 6-node greedy chain generated by the quantized draft under the current rotation and fixed _S_<sup>_⋆_</sup> _, c_<sup>_⋆_</sup> . Overlap is computed over the 32k-token draft vocabulary without renormalizing the verifier distribution (Appendix G.2). AL is evaluated using PyTorch fake-quant W4A4 (fp16). Draft-path fusion is described in Appendix E.6; checkpoints, data, and execution settings are listed in Table 2, and QSD optimization and range-calibration settings in Table 3.

**Acceptance.** FLASHLight achieves an Avg. AL of 5.02, approximately 15.7% higher than Aligned PTQ (4.34), and reaches 96.41% of the AL of the 16-bit draft paired with the same W4A4 target (Table 35). Range-only closes 60% of the AL gap between Aligned PTQ and the 16-bit draft reference, reaching 93.4% recovery. Optimizing rotations with these calibrated range parameters fixed further increases Avg. AL by +0.158 (positive in all three training seeds), closing 45.8% of the gap remaining after range calibration (Table 9).

Table 35: Greedy ( _T_ = 0) acceptance of EAGLE-3 / Llama-3.1-8B-Instruct. Row definitions and aggregation follow Table 19; Range-only W4A4 uses the FLASHLight range without further rotation optimization.

|Method|MT-Bench|GSM8K|ShareGPT|HumanEval|Avg. AL|Recovery (%)|
|---|---|---|---|---|---|---|
|16-bit target / 16-bit draft|5.36|5.43|4.99|5.66|5.36|–|
|W4A4 target / 16-bit draft|5.24|5.23|5.06|5.30|5.21|100.0|
|Aligned PTQ|4.35|4.35|4.28|4.39|4.34|83.4|
|Range-only W4A4|4.83|4.83|4.75|5.04|4.86|93.4|
|FLASHLight|5.02|5.06|4.79|5.20|**5.02**|**96.4**|

**Objective and calibration order.** The EAGLE-3 comparisons do not establish an advantage of QSD over LK or a benefit from range-first ordering under QSD. Under range-first, the Avg. AL difference between QSD and anchor-normalized chain LK ( _γ_ = 0.8) is _−_ 0.004. For QSD, the range-first minus rotation-first difference is _−_ 0.002; each contrast is positive in one of the three training seeds (Tables 15 and 16). Differences among range-first LK, range-first QSD, and rotation-first QSD are not resolved by these three-seed comparisons. The ordering contrasts also include differences in the ranges reselected for each seed (Appendix C.6). QSD is computed along a greedy chain over a reduced draft vocabulary, whereas AL is evaluated with tree verification. We do not isolate the effects of these training–evaluation differences on the objective comparison.

Table 36: Updated six-dataset end-to-end greedy throughput of EAGLE-3 on a single RTX 4090 (TPS@256, tokens/s), using the optimized native INT4 backend with the SpinQuant W4A4 target. W4A16 GPTQ uses Marlin. Gains are relative to W4A16 GPTQ under the same evaluation setting.

|Draft configuration|B1|B2|B4|B8|B16|
|---|---|---|---|---|---|
|16-bit draft|382|687|1112|1476|1631|
|W4A16 GPTQ (Marlin)|499|856|1319|1584|1663|
|**FLASHLight-QSD W4A4**|**512**|**897**|**1384**|**1693**|**1792**|
|Gain vs. W4A16 (%)|+2.6|+4.8|+4.9|+6.9|+7.8|

**Throughput with the optimized backend.** The updated EAGLE-3 measurement replaces the earlier-backend throughput table with the optimized native INT4 execution path, while retaining the original SpinQuant W4A4 verifier. FLASHLight-QSD reaches 512 tokens/s at _B_ = 1 and 1792 tokens/s at _B_ = 16, outperforming W4A16 GPTQ (Marlin) at every measured batch size by 2.6–7.8% (Table 36). This extends the optimized-backend evaluation beyond DFlash and DSpark to the tree-based EAGLE-3 drafter, without changing its previously reported greedy AL comparison (Table 35).

## J DRAFT RETRAINING AS AN ALTERNATIVE

Draft retraining absorbs basis mismatch by adapting the draft weights to transformed target features. Unlike a function-preserving reparameterization, it relearns draft predictions rather than preserving the original computation. However, the constraint imposed by a shared A4 grid remains. Suppose that _m_ source features are concatenated as

$$H = [H_1 \mid \cdots \mid H_m] \tag{64}$$

Under the asymmetric per-token A4 quantization used by DFlash and EAGLE-3, all source blocks of a token share the same lower and upper bounds, scale, and zero point. For a token _t_ with overall range [ _ℓt, ut_ ], the 4-bit grid spacing is

$$\Delta_t = \frac{u_t - \ell_t}{2^4 - 1}, \qquad \ell_t = \min_i \min H_{i,t}, \qquad u_t = \max_i \max H_{i,t} \tag{65}$$

Here, **H** _i,t_ denotes the transformed source block presented to the quantizer, and the expression describes the min–max grid before clipping. DSpark’s symmetric per-token A4 quantization similarly shares a single ∆ _t_ = max _i_ max _|_ **H** _i,t|/_ 7 across sources, without a zero-point offset. Retraining does not replace this shared grid with separate per-source grids. Adapting the draft to the transformed basis therefore does not guarantee that the resolution loss of smaller-range sources is eliminated; low-bit acceptance must still be evaluated for the retrained draft.

Table 37 compares optimization costs based on RTX 4090 measurements. FLASHLight times sum measured calibration and rotation-optimization costs, whereas retraining totals are extrapolated from measured step times and the corresponding training schedules. Basis alignment in Aligned PTQ fuses given rotations into the weights without additional iterative optimization, although initial PTQ calibration and offline transformations still incur cost. The costs of obtaining the initial draft basis _RD,_ 0 and the target rotation are shared with Aligned PTQ and excluded from the FLASHLight times. For the four-dataset optimization procedure in Table 3, the reported FLASHLight time covers one range search at _RD,_ 0 and 400-step QSD rotation optimization for one seed.

Table 37: Optimization costs of draft retraining and the four-dataset FLASHLight configuration in Table 3, based on RTX 4090 measurements. Retraining updates all draft weights on 8 GPUs; its total wall-clock time is extrapolated from the measured step time and training-step count. For EAGLE-3, the range spans the code’s 800K-step learning-rate horizon and the 2.66M steps corresponding to 40 epochs. FLASHLight performs range calibration and 400-step QSD rotation optimization for one seed on a single GPU. Parenthesized times additionally include construction of rotation-training teacher data for DFlash or the calibration corpus for EAGLE-3, excluding validation-teacher data used to record learning curves. Initial draft-basis and target-rotation construction are excluded from both FLASHLight times as costs shared with Aligned PTQ. Retraining parameter counts refer to the draft weights being optimized. For FLASHLight, Optimized params counts the dense entries of the rotation generators Br; parentheses give the free parameters of the skew-symmetric generators in Equation 46. Time ratio is the retraining time divided by the corresponding FLASHLight time; parenthesized ratios use the parenthesized FLASHLight time.

|Architecture|Method|GPUs|Optimized params|Time (h)|Time ratio|
|---|---|---|---|---|---|
|DFlash|Retraining|8|1048.6M|134.2|71_×_(37_×_)|
||FLASHLight|1|16.9M (8.4M)|1.90 (3.66)|1_×_|
|EAGLE-3|Retraining|8|424.7M|316.7–1052.9|294–977_×_(264–879_×_)|
||FLASHLight|1|16.8M (8.4M)|1.08 (1.20)|1_×_|

For DFlash, range calibration includes capturing feature-projection inputs for 178 prompts (401.3 s), evaluating 160 scaling candidates (376.7 s), and evaluating 10 clipping candidates (44.6 s). The deployment choice _S_<sup>_⋆_</sup> is one of these 160 candidates and comes from a 2<sup>_ν/_4</sup> lattice search at the same basis on a separate 96-prompt pool. We therefore also include feature-projection input capture for that pool (3,228.0 s) and the lattice search itself (530.6 s). For EAGLE-3, range calibration consists of _α_ calibration (204.6 s) and shared-clipping selection (2.8 min, from execution logs).

The per-seed QSD training times are 2,240.9/2,256.5/2,231.4 s for DFlash and 3,461.8/3,550.0/3,512.0 s for EAGLE-3. These wall-clock times include periodic validation (5 times per run), which is not used for checkpoint selection. For DFlash, validation accounts for approximately half of the training time (1,117.5 s averaged over seeds). Thus, within the stated accounting scope, the reported DFlash time includes monitoring overhead that is not required for checkpoint selection. Under the same accounting convention, obtaining all three-seed results requires one range search and three training runs, totaling 3.14 h for DFlash and 3.03 h for EAGLE-3.

Parenthesized times additionally include offline teacher-data or calibration-corpus construction. For DFlash, constructing quantized-verifier teacher outputs for the 192 rotation-training rows takes 1.76 GPU-h. Constructing outputs for the 88 validation rows used to record learning curves takes a further 0.83 GPU-h, which is excluded from these totals. EAGLE-3 instead executes the target during training without a teacher cache; constructing its 112-row calibration corpus adds 0.12 GPU-h (from execution logs).

The GPU counts and optimization objectives differ, so these wall-clock ratios are not a comparison of the minimum cost required to reach the same acceptance.

We did not measure retraining cost for DSpark. Its four-dataset FLASHLight configuration in Table 3 requires 94 s for the _S, c_ search at _RD,_ 0 and 35.1/34.7/35.1 min of QSD training for the three seeds. The three training runs total 1.75 GPU-h, with peak allocated memory of 16.39–16.44 GiB. Offline data construction adds 1.41 GPU-h for the 192 rotation-training teacher rows and 0.65 GPU-h for the rows used by the 96 range-search prompts. The 88 validation rows used to record learning curves require a further 0.62 GPU-h.
