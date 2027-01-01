# TurboDecode: Ultra-Wide Speculative Decoding for Hybrid Recurrent Language Models

> **Paper metadata**
>
> - **Authors:** Jesse Clark, Li Wan, Wentao Lu
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-23
> - **Identifier:** arXiv:2612.43779v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.43779v1)
> - **Ingest source:** `README/Papers/pdfs/turbodecode-ultra-wide-speculative-decoding-for-hybrid-recurrent-language-models.pdf` ([PDF](https://arxiv.org/pdf/2612.43779))
> - **Source SHA-256:** `1061aa710d6ed692705acef0805813e070d35e53405bd57c6b93b8ecbd6066cb`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](./hybridspec-throughput-aware-speculative-decoding-for-hybrid-gdn-moe-models.md) — Include recurrent updates and repair rows in verification cost.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [ReplaySSM: Cache SSM Inputs, Not State](./replayssm-cache-ssm-inputs-not-state.md) — cited in references (arXiv:2610.13778)

---

# TurboDecode: Ultra-Wide Speculative Decoding for Hybrid Recurrent Language Models

Jesse Clark, Li Wan, Wentao Lu

Celeris, San Francisco, CA, USA | `jesse@celeris.ai`

## Abstract

Wide speculative verification ( _K ≫_ 1) is straightforward on KV-cache Transformers, where rollback decrements a length pointer, but breaks on hybrid matrix-state decoders such as Gated DeltaNet (GDN), where naive state-history storage requires _O_ ( _Kd_<sup>2</sup> ) memory and exceeds single-GPU HBM above _K_ =1,000. We establish a general rollback principle for rank- _r_ affine matrix-state recurrences: caching the _O_ ( _rd_ ) post-projection update factors already computed during forward verification decouples every matrix entry on commit with zero cross-element reductions (COMPACTGDN, 5.75 _×_ faster commit than SGLang’s ReplaySSM on GDN). For ultra-wide widths ( _K ≤_ 1,664), TC-GDN pairs chunkwise Tensor-Core WY verification with chunk-end checkpoints, bounding commit replay to _≤_ 63 steps and making _K >_ 1,000 verification feasible on hybrid recurrent decoders for the first time; a secondary drafting study compares intra-step Q-FORK splicing against inter-step switching across drafter widths. On one NVIDIA B200 in high-reuse coding regimes ( _≥_ 40% output overlap), TURBODECODE reaches 10,323 tok/s mean decode on 300-issue SWE-bench Lite (29.9 _×_ vs. _K_ =1) on Qwen3.6-35B-A3B and 15,039 tok/s mean end-to-end throughput (48.8 _×_ ) on Qwen4-35B-A3B, with unit-test parity verified on Qwen3.6 ( _n_ =122) and CanItEdit ( _n_ =105), 93.0% AST-identity on Qwen4 SWE-Lite, and exact non-greedy rejection sampling (12,808 tok/s E2E at _T_ =0.6, 13,916 tok/s at _T_ =0.8). Code, kernels, and evaluation harnesses are released alongside this report.

## 1 Introduction

Hybrid Mixture-of-Experts (MoE) decoders combine linear-time recurrent Gated DeltaNet (GDN) layers (Yang et al., 2025; Gu and Dao, 2024; Dao and Gu, 2024) with periodic attention layers (Qwen Team, 2025). Two successive frontier open-weight models illustrate this architecture: **Qwen3.6-35B-A3B** interleaves 30 GDN layers with 10 Grouped-Query Attention (GQA) layers and 256 routed experts (NVFP4 weights, _≈_ 3.5 B active); **Qwen4-35B-A3B** (RadixArk and SGLang Team, 2026) replaces dense GQA with 10 top- _k_ Qwen Sparse Attention (QSA) layers (Yuan et al., 2025) and adds Layer-2 Per-Layer Embeddings (PLE) plus 4-stream Gated HyperConnections (Zhu et al., 2025) across 80 sublayers ( _≈_ 3.0 B active). At batch size 1 on one NVIDIA B200 GPU (183.4 GiB HBM3e), sequential weight reads cap _K_ =1 greedy decoding at 345.5–354.5 tok/s on Qwen3.6 and 307.3 tok/s on Qwen4.

Speculative decoding (Leviathan et al., 2023; Chen et al., 2023) amortizes weight reads by verifying _K_ candidate tokens in one target pass. Block-diffusion drafters (Chen et al., 2026)—our 6-layer block-diffusion drafter DASH-16 ( _Kd_ =16, built on DFlash) on Qwen3.6 and 5-layer DFlash2-8 ( _Kd_ =8) on Qwen4—raise cold throughput to 1,323–2,848 tok/s. In software engineering, repository patching, and code editing (Jimenez et al., 2024; Cassano et al., 2024; Cursor Team, 2024), however, 40%–95% of generated tokens repeat prompt spans verbatim, creating an opportunity for wide verification ( _K ∈_ [64, 1,664]).

Scaling target-verified speculation to wide widths on hybrid GDN–MoE models hits three coupled walls:

1. **Recurrent rollback memory and latency.** Each GDN layer updates a 32 _×_ 128 _×_ 128 matrix state per token. Materializing all _K_ intermediate BF16 states requires _O_ ( _Kd_<sup>2</sup> ) memory (12.08 GB / 11.25 GiB per request at _K_ =384, and 243.75 GiB across _S_ =5 pool slots at _K_ max=1,664, exceeding B200’s 183.4 GiB HBM). Concurrent ReplaySSM (Liou et al., 2026) caches 386-float pre-recurrence inputs, but requires coupled warp reductions on commit and its SGLang verify kernel overflows SMEM above _K_ =32, while serial warp recurrence stalls at 10.83 ms/30L at _K_ =768.

2. **Secondary wide-verification walls.** Profiling Qwen4 at _K_ =768 exposes bottlenecks in Triton causal `conv1d` (13.98 ms/30L), paged QSA scatter/gather (10.52 ms/10L), 80-stage HyperConnections (1.47 ms), and FP32 softcap logits.

3. **The edit-boundary stall.** Pure suffix lookup (Saxena, 2023; Oliaro et al., 2025) collapses to _K_ =1 on novel edit tokens, while inter-step switching (Wang et al., 2025) pays an extra target forward pass per edit boundary.

We present TURBODECODE (Figure 1), whose primary contribution is making wide speculative verification ( _K >_ 1,000) feasible for the first time on hybrid matrix-state decoders via two rollback mechanisms inside SGLang (Zheng et al., 2024):

- **Rollback principles (COMPACTGDN & TC-GDN; §3.1):** For any rank- _r_ affine recurrence whose forward pass materializes its state-dependent projection (delta-rule layers _r_ =1 and RWKV-7 DPLR _r_ =2), Lemma 1(a) shows that caching the post-projection _O_ ( _rd_ ) update factors eliminates cross-element reductions on commit (1.50 _×_ smaller than ReplaySSM on GDN, 5.75 _×_ faster commit; 1.65 _×_ pure representation gain in a matched C++ scaffold). For _K ∈{_ 128..1,664 _}_ , TC-GDN pairs chunkwise Tensor-Core WY verification (Yang et al., 2024) ( _B_ =64) with chunk-end checkpoints ( _O_ (( _K_ / _B_ ) _d_<sup>2</sup> ), 817.9 MB at _K_ =1,664) and a closed-form latency crossover _K_<sup>_∗_</sup> =166.2, cutting _K_ =768 GDN verify 4.85 _×_ (10.83 _→_ 2.23 ms) and bounding rollback to _≤_ 63 steps ( _≤_ 0.223 ms). We validate kernel portability across Qwen Gated DeltaNet, non-Qwen `delta_net-1.3B-100B` , and RWKV-7-1.5B rank-2 DPLR layer shapes (8.14–15.33 _×_ vs. our input-replay kernel).

- **Supporting kernel fusion (§3.2):** Fusing `conv1d` , _M_ =128 QSA, HyperConnections, and raw-BF16 argmax cuts 40-layer Qwen4 _K_ =768 verify 2.83 _×_ (49.69 _→_ 17.53 ms).

- **Secondary drafting-policy study (Q-FORK, §3.3):** Q-FORK splices neural drafts and suffix continuations within one verification pass, adding +12.5% (1.12 _×_ ) over suffix-only on Qwen4 SWE-bench Lite ( _n_ =300) and 2.16 _×_ on CanItEdit ( _n_ =105). Comparing against inter-step switching reveals a drafter-width tradeoff: Q-FORK leads by 1.10–1.12 _×_ decode on Qwen3.6 ( _Kd_ =16), whereas inter-step switching edges out Q-FORK by _≈_ 8% on Qwen4’s narrower _Kd_ =8 edit-density sweep.

- **Regime and failure analysis (§4):** Across 1,706 Qwen3.6 public items and Qwen4 public/internal suites, we separate what the rollback engine carries from what Q-FORK adds and report four regressions (§4.4).

Proofs, per-task breakdowns, scaling sweeps, our compiled kernel audit, and a cross-vendor AMD Instinct MI325X port appear in Appendices A–C.

**Figure 1:** Unified TURBODECODE pipeline spanning **Qwen3.6-35B-A3B** ( _K≤_ 384) and **Qwen4-35B-A3B** ( _K≤_ 1,664) on one NVIDIA B200 GPU.

## 2 Background and Related Work

**Hybrid GDN–Attention MoE Decoders.** An _L_ -layer hybrid decoder partitions token-mixing blocks into Gated DeltaNet layers _L_ GDN (30 in Qwen3.6 and Qwen4) and attention layers _L_ Attn (10 GQA in Qwen3.6; 10 QSA in Qwen4). Each GDN layer applies a causal 4-tap depthwise convolution $\tilde{\mathbf{x}}_t = \mathrm{SiLU}\bigl(\sum_{r=0}^{3} \mathbf{w}_r \odot \mathbf{x}_{t-r}\bigr)$, L2-normalizes queries and unit-norm keys ( _∥_ **k** _t_ , _g∥_ 2 = 1), and updates matrix state **H** _t_ , _h ∈_ **R**<sup>_dv×dk_</sup> ( _dk_ = _dv_ =128, _Hv_ =32) via the gated delta rule (Yang et al., 2024, 2025):

$$
u_{t,h} = \beta_{t,h}\left(v_{t,h} - g_{t,h} H_{t-1,h} k_{t,g}\right), \\
H_{t,h} = g_{t,h} H_{t-1,h} + u_{t,h} k_{t,g}^{\top}, \\
o_{t,h} = H_{t,h} \tilde{q}_{t,g},
\tag{1}
$$

where _gt_ , _h ∈_ (0, 1] and _βt_ , _h ∈_ (0, 1). Qwen4-35B-A3B (RadixArk and SGLang Team, 2026) adds three subsystems beyond Qwen3.6: (i) _Qwen Sparse Attention_ (QSA), where an FP8 lightning indexer selects top- _k_ =2,048 positions over 4-token compressed KV blocks ( _Hq_ =16, _Hkv_ =2, _d_ =256) (Yuan et al., 2025); (ii) _Layer-2 Per-Layer Embeddings_ (PLE) with stateful 9-tap `ShortConvPool` and 2-gram `NGramPool` caches; and (iii) _4stream Gated HyperConnections_ (Zhu et al., 2025) across 80 sublayers. Under greedy verification ( _T_ =0) of candidate chain ( ˆ _x_ 1, . . . , _x_ ˆ _K_ ) with _x_ ˆ1 = _xp_ and _yt_ = arg max logits _t_ , the accepted prefix length is _τK_ = min( _{t ∈_ [1, _K−_ 1] : _x_ ˆ _t_ +1 _̸_ = _yt} ∪{K}_ ), emitting ( ˆ _x_ 2, . . . , _x_ ˆ _τK_ , _yτK_ ) and committing all stateful subsystems to step _τK_ ; under stochastic sampling ( _T>_ 0), exact rejection sampling (Leviathan et al., 2023) replaces the acceptance rule while reusing the identical _τK_ -indexed commit.

**Speculative Decoding and Recurrent Rollback.** Neural drafters include Medusa (Cai et al., 2024), Eagle (Li et al., 2024, 2025), tree verifiers (Miao et al., 2024; Chen et al., 2024), and block-diffusion drafters such as DFlash (Chen et al., 2026). Training-free prompt lookup—Prompt Lookup (Saxena, 2023), REST (He et al., 2024), Lookahead (Fu et al., 2024), and SuffixDecoding (Oliaro et al., 2025)—stalls at novel edit tokens, whereas EfficientEdit (Wang et al., 2025) and Cursor Instant Apply (Cursor Team, 2024) alternate neural and copy steps across separate target passes. For hybrid state-space models (Gu and Dao, 2024; Wang et al., 2024; Pan et al., 2025), concurrent **ReplaySSM** (Liou et al., 2026) caches pre-recurrence input tuples (386 floats/head) and replays the recurrence on commit. Unlike ReplaySSM, COMPACTGDN caches post-projection rank-1 tuples (257 floats/head, eliminating coupled **H** _t−_ 1 **k** _t_ warp reductions on commit), and TC-GDN pairs Tensor-Core WY chunking with chunk-end checkpoints for _K ≤_ 1,664.

## 3 Method

### 3.1 General Matrix-State Rollback: COMPACTGDN and TC-GDN

Table 1 summarizes rollback cost across five matrix-state architectures in the rank- _r_ affine recurrence class

$$
H_{t,h} = H_{t-1,h}\,\mathrm{diag}(w_{t,h}) + \sum_{j=1}^{r} u_{j,t,h}\, k_{j,t,h}^{\top}.
\tag{2}
$$

Crucially, the two mechanisms have distinct scopes: COMPACTGDN’s reduction-elimination advantage applies to _state-dependent_ recurrences—delta-rule layers ( _r_ =1, Gated DeltaNet and DeltaNet) and RWKV7 DPLR (Peng et al., 2025) ( _r_ =2, **S** _t_ = **S** _t−_ 1 diag( **w** _t_ ) _−_ ( **S** _t−_ 1 ˆ **_κ_** _t_ ) **b**<sup>_⊤_</sup> _t_ + **v** _t_ **k**<sup>_⊤_</sup> _t_ )—where forward verification already computes the state-dependent projection, whereas TC-GDN’s chunk-end checkpointing generalizes across all five families (including GLA and Mamba-2 SSD (Dao and Gu, 2024), whose updates already lack state-dependent reductions).

**Lemma 1** (Zero-Overhead Rank- _r_ Rollback Sufficiency and Survival Bound) **.** _(a) In any rank-r recurrence of form_ (2) _where one or more update vectors_ **u** _j_ , _t_ , _h depend linearly on_ **H** _t−_ 1, _h (e.g.,_ **u** _t_ , _h_ = _βt_ , _h_ ( **v** _t_ , _h − gt_ , _h_ **H** _t−_ 1, _h_ **k** _t_ , _g_ ) _for GDN at r_ =1 _, or_ **u** 1, _t_ , _h_ = _−_ **S** _t−_ 1, _h_ ˆ **_κ_** _t_ , _h for RWKV-7 DPLR at r_ =2 _), those projected vectors are already materialized during forward verification at zero extra FLOPs. Caching {_ ( **w** _t_ , _h_ , _{_ **u** _j_ , _t_ , _h_ , **k** _j_ , _t_ , _h}_<sup>_r_</sup> _j_ =1<sup>)</sup><sup>_}_</sup> _t_<sup>_τ_</sup> =<sup>_K_</sup> 1<sup>_plus the _(</sup><sup>_W−_1) _-token_</sup> _pre-convolution tail replaces ReplaySSM’s coupled state-dependent reduction during commit with independent element-wise updates in Eq._ (2) _. (b) On any prefix-consistent candidate chain extended from K_ 1 _to K_ 2 _> K_ 1 _,_ **E** [ _τK_ 2 _− τK_ 1 ] _≤ P_ ( _τK_ 1 = _K_ 1)( _K_ 2 _− K_ 1) _._

**Table 1:** Per-token, per-head rollback storage across rank- _r_ matrix-state architectures ( _dk_ = _dv_ = _d_ , _B_ =64). TC-GDN lists chunk-checkpoint storage (tail replay reuses the forward-pass activations already held for verification; its primary advantage over COMPACTGDN is bounded _≤_ 63-step commit latency). Gated DeltaNet, DeltaNet, and RWKV-7 shapes are benchmarked in §4; GLA and Mamba-2 are analytical.

| Architecture (_r_) | ReplaySSM | COMPACTGDN | TC-GDN |
|---|---|---|---|
| Gated DeltaNet (1) | 3_d_+2 (red.) | 2_d_+1 (no red.) | _d_<sup>2</sup>/_B_ (_≤_ 63) |
| DeltaNet (1) | 3_d_+1 (red.) | 2_d_ (no red.) | _d_<sup>2</sup>/_B_ (_≤_ 63) |
| RWKV-7 DPLR (2) | 5_d_ (red.) | 5_d_ (no red.) | _d_<sup>2</sup>/_B_ (_≤_ 63) |
| GLA (1, analyt.) | 3_d_ (no red.) | 3_d_ (no red.) | _d_<sup>2</sup>/_B_ (_≤_ 63) |
| Mamba-2 (1, an.) | 2_d_+2 (no red.) | 2_d_+1 (no red.) | _d_<sup>2</sup>/_B_ (_≤_ 63) |

**Post-Projection Rank-1 COMPACTGDN (** _K ≤_ 384 **,** _O_ ( _Kd_ ) **Memory).** Materializing all _K_ intermediate 128 _×_ 128 BF16 states across _L_ =30 GDN layers and _Hv_ =32 heads requires 12.08 GB (11.25 GiB) per request at _K_ =384. Exploiting Lemma 1(a), COMPACTGDN caches only the 257-float FP32 tuple ( _gt_ , _h_ , **k** _t_ , _g_ , **u** _t_ , _h_ ) per token and head (1,028 B vs. 32,768 B, 31.88 _×_ smaller than full states and 1.50 _×_ smaller than ReplaySSM’s 386-float input tuple). Because every matrix entry ( _r_ , _j_ ) evolves independently with zero warp reductions, 30-layer commit drops 5.75 _×_ vs. SGLang’s ReplaySSM commit kernel (1.574 _→_ 0.274 ms; 0.147 ms with a _t_ =192 midpoint checkpoint; Table 4). An optional FP32 shadow state suppresses BF16 rounding drift, and a 128 KB SMEM tree kernel (TREEGDN) supports _K_ =32 5-branch cold trees ( _−_ 29.4% cold steps).

**Tensor-Core WY Checkpointing (TC-GDN,** _K ≤_ 1,664 **,** _O_ (( _K_ / _B_ ) _d_<sup>2</sup> ) **Memory).** At _K_ =768–1,664, serial recurrence stalls (10.83 ms/30L at _K_ =768) and _S_ =5 naive pool slots require 243.75 GiB ( _>_ 183.4 GiB HBM). TC-GDN combines chunkwise Tensor-Core WY parallelization (Yang et al., 2024) ( _B_ =64) with chunk-end checkpoints _{_ **H** _mB}m_<sup>_K_/</sup> =<sup>_B_</sup> 1<sup>(817.9 MB at</sup><sup>_K_max=1,664; 1.48 GB total workspace). On commit,</sup><sup>`commit_wy_tail`</sup> loads **H** _m∗ B_ ( _m_<sup>_∗_</sup> = _⌊τK_ / _B⌋_ ) and replays at most _r_ = _τK_ mod 64 _≤_ 63 steps in _≤_ 0.223 ms/30L, cutting _K_ =768 GDN verify 4.85 _×_ (10.83 _→_ 2.23 ms) and enabling _K >_ 1,000 verification on a single GPU for the first time.

**Proposition 1** (Memory, Arithmetic Intensity, and Closed-Form Checkpoint Trade-off) **.** _For width K divisible by B across L recurrent layers, Hv heads, S pool slots, state width bs bytes, and crd-element tuple width bt bytes: (a)_ COMPACTGDN _compresses per-request rollback memory from O_ ( _KLHvd_<sup>2</sup> ) _to O_ ( _KLHvcrd_ ) _by b_<sup>_<u>b</u>_</sup> _t_<sup>_<u>s</u>_</sup> _c_<sup>_<u>d</u>_</sup> _r_<sup>2</sup> _d_<sup>_(_31.88</sup><sup>_× for_</sup> _GDN with bs_ =2, _bt_ =4, _d_ =128, _crd_ =257 _;_ 6.40 _× for FP32 RWKV-7 with d_ =64, _cr_ =5 _). (b)_ TC-GDN _stores K_ / _B chunk checkpoints, reducing pool memory by S · B (_ 320 _× at S_ =5, _B_ =64 _), raising recurrence arithmetic intensity from O_ (1) _to_ Θ( _B_ ) _FLOPs/byte, and bounding commit replay to r_ = _τK_ mod _B ≤ B−_ 1 _steps. (c) Because_ _`commit_wy_tail` reuses the forward-pass input activations already resident for verification,_ TC-GDN _’s dedicated rollback buffer is the chunk-checkpoint pool Mck_ ( _K_ , _B_ ) =<sup>_<u>K</u>_</sup> _B_<sup>_d_2</sup><sup>_bs, trading O_(1/</sup><sup>_B_)</sup><sup>_checkpoint memory against worst-_</sup> _case commit latency Tck_ ( _B_ ) = _tload_ + ( _B−_ 1) _tstep; we set B_ =64 _to match the Tensor-Core WY tile size. Equating Tck_ ( _B_ ) _to uncheckpointed Tlin_ ( _K_ ) = _Ktstep yields the closed-form crossover K_<sup>_∗_</sup> = ( _B−_ 1) + _tload_ / _tstep: plugging in our measured Qwen4 B200 parameters (tstep_ =1.33 _µs/tok, tload_ =0.137 _ms, Tck_ (64)=0.221 _ms) predicts K_<sup>_∗_</sup> =166.2 _, matching the measured K_ =128 _→_ 256 _crossover in Figure 3._

**Proposition 2** (State-Rounding Contraction) **.** _Under ∥_ **k** _t∥_ 2=1 _and βt_ , _gt ∈_ (0, 1] _, a state perturbation_ **E** _c_ 1 _at step c_ 1 _propagates non-expansively under Eq._ (1) _:_

$$
\|\tilde{H}_{c_2} - H_{c_2}\|_F \le \left(\prod_{t=c_1+1}^{c_2} g_t\right)\|E_{c_1}\|_F + c \cdot u_{\mathrm{FP32}} \sum_{t=c_1+1}^{c_2}\left(\|H_{t-1}\|_F + \|v_t\|_2\right)
\tag{3}
$$

_for unit roundoff uFP32_ =2<sup>_−_24</sup> _and a small constant c._

_Remark_ 1 (Empirical Numerical Accuracy) _._ Across 30 Qwen4 GDN layers on B200, TC-GDN verify and `commit_wy_tail` match sequential _K_ =1 within max _|_ ∆ **o** _|_ ∞ = 6.1 _×_ 10<sup>_−_5</sup> and max _|_ ∆ **H** _|_ ∞ _≤_ 9.8 _×_ 10<sup>_−_4</sup> in BF16 (proofs and 4-subsystem rollback invariants in Appendix A).

**Figure 2: Left:** Output-reuse regime sweep on a 2,951-token module (Qwen3.6-35B-A3B, Appendix Table 8): TURBODECODE matches DASH-16 at 0% reuse and separates sharply above 40% (4.54 _×_ at 100%). **Right:** Measured B200 40-layer _K_ =768 verify latency on Qwen4-35B-A3B (49.69 _→_ 17.53 ms, 2.83 _×_ ; `TC` : +TC-GDN, `+CQ` : +fused `conv1d` /QSA).

### 3.2 Supporting Wide-Verification Kernel Fusion

To expose COMPACTGDN/TC-GDN gains end-to-end on Qwen4 (10 captured CUDA Graph tiers _K ∈ {_ 8, 64..1,664 _}_ ), we fuse five secondary bottlenecks (Figure 2 right; audit in Appendix Table 9): C-contiguous `conv1d` (13.98 _→_ 0.64 ms/30L, 21.9 _×_ ), _M_ =128 unified QSA GQA (10.52 _→_ 1.13 ms/10L, 9.32 _×_ ), register-resident 80-stage HyperConnections (1.47 _→_ 0.87 ms), raw-BF16 softcap argmax (0.37 _→_ 0.15 ms), cutting 40-layer Qwen4 _K_ =768 forward verify 2.83 _×_ (49.69 _→_ 17.53 ms), and a zero-sort streaming Triton rejection sampler ( `_cand_reject_stats` ) for _T>_ 0 that computes per-row ( _p_ cand, _s>_ , _p_ max, _n>_ ) in one BF16 pass and filters only the single rejected bonus row (16.42 _→_ 0.90 ms at _K_ =768, 18.2 _×_ ; 33.01 _→_ 1.15 ms at _K_ =1,664, 28.7 _×_ ).

### 3.3 Secondary Drafting Policy: Intra-Step Q-FORK

Q-FORK composes a hybrid draft vector inside a _single_ wide verification pass: on Qwen3.6 (DASH-16 _Kd_ =16), a single-block planner walks the 15 _×_ 16 _×_ 16 shortlist lattice up to the first confidence drop and splices post-edit suffix continuations into _K ∈{_ 32, 192, 384 _}_ ; on Qwen4 (DFlash2-8 _Kd_ =8), Q-FORK pairs a 0.51 ms C++ rolling-hash indexer with cursor-windowed short _n_ -grams ( _n ∈{_ 5, 4, 3 _}_ ) gated by neural agreement and a zero-sync cold bypass ( _<_ 220 prompt tokens or hunk _≤_ 24).

## 4 Experiments

### 4.1 Setup, Metrics, and Benchmarks

All main experiments run on one NVIDIA B200 GPU (183.4 GiB HBM3e) inside SGLang (Zheng et al., 2024) at greedy _T_ =0 (plus non-greedy exact rejection sampling at _T ∈{_ 0.6, 0.8 _}_ , _p_ =0.95 on Qwen4) with cross-request session caching disabled ( `TURBO_SESSION_RING=0` ). We report **E2E tok/s** ( _N_ out/( _t_ end _− t_ req)), **Decode tok/s** (( _N_ out _−_ 1)/( _t_ end _− t_ prefill)), and **Stream tok/s** (( _N_ out _−_ 1)/( _t_ last _− t_ first), which exceeds Decode tok/s when the first wide step commits _a_ 1 _≫_ 1 tokens). **Bit-identity** denotes whole-output exact equality against the named reference.

On **Qwen3.6-35B-A3B** , we evaluate 1,706 unique items across seven public benchmarks: SWE-bench Lite (Jimenez et al., 2024) ( _n_ =300, bugfix and Fast-Apply, with an _≈_ 3,700-token window cap around the patched hunk), CanItEdit (Cassano et al., 2024) ( _n_ =105), HumanEval (Chen et al., 2021) ( _n_ =164), MBPP-Sanitized (Austin et al., 2021) ( _n_ =257), LiveCodeBench v6 (Jain et al., 2025) ( _n_ =175), Aider Polyglot (Gauthier, 2024) ( _n_ =225), and Spec-Bench (Xia et al., 2024) ( _n_ =480). On **Qwen4-35B-A3B** , we evaluate public CanItEdit ( _n_ =105) and 300-issue SWE-bench Lite Fast-Apply with a 32,000-character source-file input cap (about one-third of larger repository files are input-truncated at 32K characters, leaving 204/300 Stock _K_ =1 and 205/300 TURBODECODE outputs parsing as standalone Python, with 200/300 parsing in both) and a 16,384-token output cap (293/300 finish before the output cap under Stock _K_ =1), plus non-greedy exact rejection sampling ( _T ∈{_ 0.6, 0.8 _}_ , _p_ =0.95) and internal suites in Appendix B.

**Table 2:** Full-split public benchmark results on **Qwen3.6-35B-A3B** (NVFP4, single B200, greedy _T_ =0, 1,706 unique items). Shipped BF16 TURBODECODE ( _K≤_ 384) is compared against stock _K_ =1 (BASE) and our 6-layer block-diffusion drafter DASH-16 ( _Kd_ =16).

| Benchmark (Qwen3.6) | _n_ | BASE | DASH-16 | TURBODECODE Dec | Accuracy & Bit-ID |
|---|---|---|---|---|---|
| SWE-Lite (bugfix) | 300 | 345.5<sup>_∗_</sup> | 3,078 | **10,323** (29.9_×_) | _n_=122: 19 BF16 / 20 FP32 vs. 20 BASE |
| SWE-Lite (Fast-Apply) | 300 | 345.6<sup>_∗_</sup> | 3,521 | **11,227** (32.5_×_) | 6,572 E2E<sup>†</sup>; _n_=122: 79/122 all (0 d.) |
| CanItEdit (all / _≥_ 750) | 105 | 353.9 | 3,230 | **3,393 / 4,858** | DASH-16 70/105 vs. TURBODECODE 71/105 |
| HEval / MBPP-San. | 164/257 | 354.5 | **2,848/2,592** | 2,814 / 2,452 | 66.5%/80.9%; 421/421 bit-id. vs. DASH-16 |
| LCB v6 / Aider Poly. | 175/225 | 353.0 | **1,661/1,940** | 1,643 / 1,899 | LCB 41.1_→_ 41.7%; Aider Py 11/34 |
| Spec-Bench (560 turns) | 480 | 354.5 | **1,423** | 1,391 (3.9_×_) | 96.6% bit-id. vs. DASH-16 |

> _∗_ Measured on _n_ =50 _bs_ =1 BASE subset. †Via `sglang.benchmark.serving` (1.80 _×_ vs. _bs_ =32 BASE aggregate).

**Table 3:** Matched policy ablation on Qwen3.6-35B-A3B inside one shared worker with `–fp32-gdn-state` (Table 2 runs shipped BF16 default on separate servers).

| Suite (_n_) | Policy | Dec | E2E | Tests |
|---|---|---|---|---|
| SWE Fast (_n_=50) | DASH-16 (_K_=16) | 3,458 | 2,854 | 45/50 |
| | SuffixDecoding | 6,887 | 4,876 | 45/50 |
| | Inter-step switch | 9,472 | 5,907 | 45/50 |
| | **Q-FORK (TURBODECODE)** | **10,614** | **6,407** | **45/50** |
| CanItEdit (_n_=105) | DASH-16 (_K_=16) | 2,923 | **1,743** | 64/105 |
| | SuffixDecoding | 1,487 | 934 | 65/105 |
| | Inter-step switch | 3,183 | 1,742 | **67/105** |
| | **Q-FORK (ablation)** | **3,517** | 1,714 | 63/105 |

### 4.2 Public Benchmarks on Qwen3.6-35B-A3B

Tables 2–4 summarize Qwen3.6-35B-A3B: on SWE-bench Lite ( _n_ =300), TURBODECODE averages 10,323 tok/s bugfix decode (29.9 _×_ ) and 11,227 tok/s Fast-Apply (32.5 _×_ , 6,572 tok/s E2E). In matched policy tests (Table 3), Q-FORK beats SuffixDecoding by 1.54 _×_ on SWE Fast-Apply and 2.37 _×_ decode-only on CanItEdit (1.84 _×_ E2E), with a modest 1.10–1.12 _×_ decode edge over inter-step switching (CanItEdit E2E 1,714 vs. 1,742 tok/s). On cold suites, TURBODECODE matches DASH-16 within 1–5% (421/421 bit-identical on HumanEval+MBPP-Sanitized; 96.6% on Spec-Bench). In Table 4, COMPACTGDN cuts 30-layer commit 5.75 _×_ vs. SGLang’s ReplaySSM commit kernel (1.65 _×_ pure rank-1 representation gain in a matched C++ scaffold). At _c_ =32 concurrency (Appendix Table 8), TURBODECODE leads _bs_ =32 BASE on SWE Fast-Apply aggregate (6,498 vs. 3,644 tok/s), while _bs_ =32 BASE wins on cold HumanEval aggregate (1,404 vs. 713 tok/s).

### 4.3 Public Benchmarks on Qwen4-35B-A3B and Cross-Architecture Generality

**Qwen4 Public Benchmarks and Paired Statistics.** Table 5 evaluates Qwen4-35B-A3B on full public CanItEdit ( _n_ =105) and full SWE-bench Lite Fast-Apply ( _n_ =300, 16,384-token cap). Across all 300 SWE-bench Lite files (293/300 finishing below the 16K cap under Stock _K_ =1), TURBODECODE averages 15,039.4 _±_ 4,492.0 tok/s E2E (median 16,532.0, decode 27,969.4 tok/s; 48.80 _×_ vs. _K_ =1, 300/300 wins; 15.03 _×_ vs. DFlash2-8, 297/300 wins). Separating components on the same _n_ =300 split: TC-GDN and fused kernels carry Suffix-only to 13,368.7 tok/s (43.38 _×_ ), while Q-FORK adds +12.5% (+1,670.7 tok/s, 95% paired CI [+1,204.5, +2,137.0], 247/300 wins), and chunk-checkpoint commit adds +9.7% over our uncheckpointed replay reimplementation (+1,325.3 tok/s, [+986.8, +1,663.8], 268/300 wins). Qwen4 SWE-Lite measures throughput, bit-identity, and AST equivalence rather than repository unit-test execution: TURBODECODE matches the other speculative engines on bit-identity (221/300 vs. 221–226/300) and valid Python (205/300 vs. 204/300 for _K_ =1, reflecting the 32K-char input cap in §4.1), with 186/200 (93.0%) AST-identical to _K_ =1 among the 200 pairs parsing in both engines (unit tests were not run on the 14 differing ASTs). On CanItEdit ( _n_ =105), TURBODECODE averages 1,675.5 tok/s E2E (+901.0 tok/s vs. Suffix-only, [+767.7, +1,034.4], 104/105; +537.8 tok/s vs. DFlash2-8, 75/105), with non-significant tie-break pass spread (70/105 Suffix-only, _p_ =0.12; 66/105 TURBODECODE, _p_ =1.00; 65/105 _K_ =1). Because COMPACTGDN/TC-GDN commit depends only on the accepted length _τK_ , wide verification extends directly to exact non-greedy rejection sampling (Leviathan et al., 2023). Naive [ _K_ , _V_ ] sorting over Qwen4’s 248,320-token vocabulary takes 16.42 ms at _K_ =768 (33.01 ms at _K_ =1,664); replacing it with a zero-sort streaming Triton kernel that computes per-row ( _p_ cand, _s>_ , _p_ max, _n>_ ) in one BF16 pass and filters only the single rejected bonus row cuts sampling to 0.90 ms at _K_ =768 (18.2 _×_ ) and 1.15 ms at _K_ =1,664 (28.7 _×_ , 125/125 exact match vs. [ _K_ , _V_ ] sort across _T_ , _p_ , _k_ , min- _p_ ). End-to-end on the _n_ =50 SWE-Lite subset ( _p_ =0.95), TURBODECODE sustains 12,807.8 _±_ 5,062.9 tok/s E2E (23,944.6 decode, 13.62 _×_ vs. DFlash2-8 940.6) at _T_ =0.6 and 13,915.9 _±_ 4,780.0 tok/s E2E (25,519.3 decode, 14.80 _×_ ) at _T_ =0.8, and 1,512.4 _±_ 1,053.8 tok/s E2E (5.04 _×_ vs. _K_ =1 300.3) on CanItEdit ( _n_ =105, _T_ =0.6; 61/105 pass, vs. 66/105 prior seed, 70/105 _K_ =1 _p_ =0.34, 67/105 DFlash2-8 _p_ =1.00). Internal Qwen4 12-task (3,304.7 tok/s E2E, 10.76 _×_ , 11/12 pass), 5-task (13,097.6 tok/s decode, 30,900.4 tok/s best-of-5 peak), 5-turn agentic (7.80 s vs. 86.70 s), and concurrency results appear in Appendix B.

**Table 4:** 30-layer GDN commit latency ( _c_ =1..384) on B200 vs. SGLang’s standalone ReplaySSM commit kernel (Liou et al., 2026).

| 30L Commit Kernel | Mean | Max | Speedup |
|---|---|---|---|
| SGLang ReplaySSM | 1.574 ms | 3.132 ms | 1.00_×_ |
| C++: input tuple | 1.064 ms | 2.108 ms | 1.48_×_ |
| C++: rank-1 tuple | 0.644 ms | 1.269 ms | 2.44_×_ |
| COMPACTGDN (1/2-ck) | **0.274/0.147** | **0.527/0.273** | **5.75/10.7**_×_ |
| TC-GDN `wy_tail` | **0.112 ms** | **0.223 ms** | (_K_=768) |

**Table 5:** Public benchmark results on **Qwen4-35B-A3B** (NVFP4, single B200): greedy _T_ =0 on full **CanItEdit** ( _n_ =105) and **SWE-bench Lite Fast-Apply** ( _n_ =300, 16,384-token cap; 293/300 finish before cap under _K_ =1), plus non-greedy exact rejection sampling ( _p_ =0.95, SWE-Lite _n_ =50 subset and CanItEdit _n_ =105). _Suffix-only_ runs on TC-GDN (isolating Q-FORK); _Unckpt. replay_ swaps our ReplaySSM-style commit into TC-GDN.

| Method (Qwen4) | CanItEdit (_n_=105) E2E _µ±σ_ | Pass | Bit-ID | SWE-Lite Fast-Apply (16K cap) E2E _µ±σ_ | Med. | Ratio | Bit-ID |
|---|---|---|---|---|---|---|---|
| _Greedy (T_=0_, SWE-Lite n_=300_; ratio vs. Stock K_=1_)_ | | | | | | | |
| Stock_K_=1 | 301.8_±_16.6 | 65/105 | 105/105 | 308.2_±_1.6 | 308 | 1.0_×_ | 300/300 |
| Suffix-only (TC-GDN) | 774.5_±_633.9 | 70/105 | 46/105 | 13,369_±_5,419 | 15,404 | 43.4_×_ | 223/300 |
| Stock DFlash2-8 | 1,137.8_±_210.7 | 67/105 | 31/105 | 1,001_±_177 | 945 | 3.2_×_ | 226/300 |
| Unckpt. replay | — | — | — | 13,714_±_4,325 | 15,161 | 44.5_×_ | 221/300 |
| **TURBODECODE** | **1,675.5_±_995.7** | 66/105 | 41/105 | **15,039_±_4,492** | **16,532** | **48.8**_×_ | 221/300 |
| _Non-greedy exact rejection sampling (p_=0.95_, SWE-Lite n_=50_; ratio vs. DFlash2-8 940.6_)_ | | | | | | | |
| Stock_K_=1 (_T_=0.6) | 300.3 | 70/105 | — | — | — | — | — |
| Stock DFlash2-8 (_T_=0.6) | — | 67/105 | — | 940.6 | — | 1.0_×_ | — |
| **TURBODECODE (**_T_=0.6**)** | **1,512.4_±_1,053.8** | 61/105 | — | **12,808_±_5,063** | **14,628** | **13.6**_×_ | — |
| **TURBODECODE (**_T_=0.8**)** | — | — | — | **13,916_±_4,780** | **15,859** | **14.8**_×_ | — |

**Cross-Architecture Generality (DeltaNet-1.3B, RWKV-7 DPLR) and Scaling Curves.** Running the unmodified COMPACTGDN and TC-GDN CUDA kernels on open non-Qwen `fla-hub/delta_net-1.3B-100B` (Yang et al., 2024) ( _L_ =24, _H_ =16, _d_ =128, _r_ =1, _gt_ =1, no MoE, no attention) cuts rollback memory 31.9 _×_ (20.94 GB _→_ 656.9 MB at _K_ =1,664, commit 0.013–1.096 ms), while TC-GDN’s chunk-checkpoint buffer requires 327.2 MB (64.0 _×_ below naive states; tail replay reuses forward activations) and keeps commit latency flat at 0.104 ms from _K_ =64 to _K_ =1,664 (32.8 _×_ vs. our uncheckpointed input-replay baseline’s 3.415 ms); an independent 24-layer weight-timing pass measures 3.406 ms at _K_ =1 vs. 4.248 ms at _K_ =256–768 (analytical 54K–163K tok/s ceiling at 90% acceptance). At rank _r_ =2, a kernel-level B200 `torch.compile` benchmark using **RWKV-7-1.5B** layer dimensions (Peng et al., 2025) ( _L_ =24, _H_ =32, _d_ =64, random FP32 states/inputs, not a trained checkpoint) cuts worst-case commit vs. our uncheckpointed input-replay kernel by 15.33 _×_ at _K_ =64 (1.452 _→_ 0.095 ms), 8.46 _×_ at _K_ =256 (5.942 _→_ 0.702 ms), and 8.14 _×_ at _K_ =384 (8.946 _→_ 1.100 ms) with 6.40 _×_ memory compression (2,415.9 _→_ 377.5 MB) and FP32 exactness (max _|_ ∆ **S** _|_ ∞ = 7.45 _×_ 10<sup>_−_9</sup> ). In the same `torch.compile` scaffold (isolating representation gain rather than hand-tuned CUDA latency), committing the accepted root-to-leaf path across 30 Qwen4 GDN layers on arbitrary speculative trees ( _K ∈{_ 85, 127, 156, 255 _}_ , branching 2–5, depth 4–8) yields a consistent 1.62–1.63 _×_ speedup over input-tuple replay, scaling strictly with _path depth_ (0.653/0.655 ms at depth 4 for _K_ =85/156; 1.133 ms at depth 7; 1.290 ms at depth 8), 31.88 _×_ memory compression, and 0.0 max FP32 diff. Figure 3 plots the Qwen4 _K_ =16..1,664 commit crossover (left) and the 4-curve edit-density sweep (right): on Qwen4’s narrower _Kd_ =8 drafter, inter-step switching on our TC-GDN engine beats Q-FORK by _≈_ 8% across densities (11.63 _→_ 1.83 vs. 10.70 _→_ 1.69 ktok/s, 1.48–2.00 _×_ over Suffix-only), whereas on Qwen3.6’s wider _Kd_ =16 DASH-16 drafter (Table 3), Q-FORK leads inter-step switching by 1.10–1.12 _×_ —showing that the rollback engine is the primary enabler while optimal drafting policy depends on drafter width _Kd_ .

**Figure 3: Left:** Worst-case ( _τK_ = _K−_ 1) 30-layer GDN commit scaling on B200: COMPACTGDN leads for _K≤_ 128 (SGLang’s ReplaySSM _verify_ kernel overflows SMEM above _K_ =32, while Table 4 benchmarks its standalone _commit_ kernel up to _c_ =384); TC-GDN crosses below COMPACTGDN at _K_ =256 (matching Proposition 1(c)’s _K_<sup>_∗_</sup> =166.2) and stays flat at 0.221 ms up to _K_ =1,664 (29.3 _×_ vs. uncheckpointed ReplaySSM). **Right:** Edit-density sweep on Qwen4-35B-A3B (1 _→_ 20 mid-file hunks, 3 runs/point, in ktok/s): Suffix-only drops below DFlash2-8 at 12+ hunks (1.45 _→_ 0.91 ktok/s), while both Inter-step switching and Q-FORK on TC-GDN stay above both baselines (1.83 and 1.69 vs. 1.50 ktok/s at 20 hunks).

### 4.4 Fidelity, Failure Modes, and Observed Regressions

1. **Floating-point tie-breaks.** Non-associative reductions across _K ∈{_ 1..1,664 _}_ flip rare near-tie tokens: Qwen4 12-task bit-identity vs. _K_ =1 is 3/12–5/12 across all speculative engines (11/12 pass@1 on all); Qwen3.6 SWE bugfix ( _n_ =122) spans 19–23/122 (79/122, 0 discordant on Fast-Apply); Qwen3.6 CanItEdit is 71/105 shipped default vs. 63/105 in the `–fp32-gdn-state` ablation. Wide verification is thus _functionally equivalent up to FP tie-breaks_ , not bit-exact.

2. `sql_migrator` **regression (6,077 _→_ 2,034 tok/s).** Raising _K_ max from 768 to 1,664 increases decode time from 57.1 ms (719 tok) to 307.8 ms (718 tok), both passing unit tests; step-level traces were not logged.

3. **Short-span edit overshoot.** On Qwen4’s three dense edit tasks (Appendix Table 7), _K_ max=384 beats _K_ max=1,664 ( `edit_lru_ttl` 1,946 vs. 1,205; `edit_json_rpc` 3,368 vs. 2,116; `edit_orderbook` 3,648 vs. 3,205 tok/s).

4. **32K-context dip.** On Qwen3.6 (Appendix Table 8), TURBODECODE trails DASH-16 at 32K context (2,534 vs. 3,097 tok/s) before leading again at 64K–128K.

## 5 Conclusion and Limitations

We established two rollback mechanisms for matrix-state recurrences—zero-overhead post-projection rank- _r_ tuple caching (COMPACTGDN, Lemma 1, for state-dependent recurrences including delta-rule layers and RWKV-7 DPLR) and chunk-checkpointed Tensor-Core WY verification (TC-GDN, Proposition 1, generalizing across matrix-state mixers)—making wide speculative verification ( _K >_ 1,000) feasible for the first time on hybrid recurrent decoders, complemented by supporting kernel fusion and secondary Q-FORK drafting.

**Limitations.** (1) Large speedups require _≥_ 40% output reuse (Figure 2); on cold generation, TURBODECODE matches the neural drafter, and at _c_ =32 continuous batching wins on cold aggregate (1,404 vs. 713 tok/s). (2) End-to-end wide verification currently targets single-stream serving ( _bs_ =1), and our zero-sort non-greedy exact rejection sampler ( _T ∈{_ 0.6, 0.8 _}_ , _p_ =0.95) is integrated in the Qwen4 engine (not yet ported to Qwen3.6’s custom worker); _bs>_ 1 wide verification, online acceptance-adaptive width controllers, and end-to-end serving on non-Qwen recurrent models (beyond our DeltaNet-1.3B and RWKV-7 kernel validations) remain future work.

## References

- Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. Program synthesis with large language models. arXiv:2108.07732, 2021.

- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , 2024.

- Federico Cassano, Luisa Li, Akul Sethi, Noah Shinn, Abby Brennan-Jones, Anton Lozhkov, Carolyn Jane Anderson, and Arjun Guha. Can It Edit? evaluating the ability of large language models to follow code editing instructions. In _First Conference on Language Modeling (COLM)_ , 2024.

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. arXiv:2302.01318, 2023.

- Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block diffusion for flash speculative decoding. In _Proceedings of the 43rd International Conference on Machine Learning (ICML)_ , volume 306 of _Proceedings of Machine Learning Research_ , 2026.

- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code. arXiv:2107.03374, 2021.

- Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable, robust, and hardware-aware speculative decoding. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.

- Cursor Team. Instant apply: Editing files at 1,000 tokens per second. Cursor Blog, `https://cursor.com/blog/instant-apply` (accessed Nov. 2026), 2024.

- Tri Dao and Albert Gu. Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , 2024.

- Yichao Fu, Peter Bailis, Ion Stoica, and Hao Zhang. Break the sequential dependency of LLM inference using lookahead decoding. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , 2024.

- Paul Gauthier. Aider polyglot coding benchmark. `https://github.com/Aider-AI/polyglot-benchmark` (accessed Nov. 2026), 2024.

- Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. In _First Conference on Language Modeling (COLM)_ , 2024.

- Zhenyu He, Zexuan Zhong, Tianle Cai, Jason D Lee, and Di He. REST: Retrieval-based speculative decoding. In _Proceedings of the Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)_ , 2024.

- Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. LiveCodeBench: Holistic and contamination free evaluation of large language models for code. In _International Conference on Learning Representations (ICLR)_ , 2025.

- Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. SWE-bench: Can language models resolve real-world GitHub issues? In _International Conference on Learning Representations (ICLR)_ , 2024.

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning (ICML)_ , pages 19274–19286, 2023.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning (ICML)_ , 2024.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025.

- Ze-Wei Liou, Harris Nover, Amey Naik, Andrii Skliar, Igor Shovkun, Ido Shahaf, and Tri Dao. ReplaySSM: Cache SSM inputs, not state. arXiv:2610.13778, 2026.

- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. SpecInfer: Accelerating generative large language model serving with tree-based speculative inference and verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_ , 2024.

- Gabriele Oliaro, Zhihao Jia, Daniel Campos, and Aurick Qiao. SuffixDecoding: Extreme speculative decoding for emerging AI applications. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025.

- Rui Pan, Zhuang Wang, Zhen Jia, Canqun Li, Srivatsan Ravi, and Ravi Netravali. Marconi: Prefix caching for the era of hybrid LLMs. In _Proceedings of Machine Learning and Systems (MLSys)_ , 2025.

- Bo Peng, Ruichong Zhang, Daniel Goldstein, Eric Alcaide, Xingjian Du, Haowen Hou, Jiaju Lin, Jiaxing Liu, Janna Lu, William Merrill, Guangyu Song, Kaifeng Tan, Saiteja Utpala, Nathan Wilce, Johan S Wind, Tianyi Wu, Daniel Wuttke, and Christian Zhou-Zheng. RWKV-7 “goose” with expressive dynamic state evolution. arXiv:2503.14456, 2025.

- Qwen Team. Qwen3 technical report. arXiv:2505.09388, 2025.

- RadixArk and SGLang Team. Qwen4-35B-A3B-NVFP4 and Qwen4-35B-A3B-DFlash2: Hybrid GDN–QSA MoE checkpoints and SGLang runtime. `https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4` (accessed Dec. 2026), 2026.

- Apoorv Saxena. Prompt lookup decoding. `https://github.com/apoorvumang/prompt-lookup-decoding` (accessed Nov. 2026), 2023.

- Junxiong Wang, Daniele Paliotta, Avner May, Alexander M Rush, and Tri Dao. The Mamba in the Llama: Distilling and accelerating hybrid models. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.

- Peiding Wang, Li Zhang, Fang Liu, Yinghao Zhu, Wang Xu, Lin Shi, Xiaoli Lian, Minxiao Li, Bo Shen, and Binzhang Fu. EfficientEdit: Accelerating code editing via edit-oriented speculative decoding. In _Proceedings of the 40th IEEE/ACM International Conference on Automated Software Engineering (ASE)_ , 2025.

- Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In _Findings of the Association for Computational Linguistics: ACL 2024_ , pages 7655–7671, 2024.

- Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing linear transformers with the delta rule over sequence length. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.

- Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated Delta networks: Improving Mamba2 with delta rule. In _International Conference on Learning Representations (ICLR)_ , 2025.

- Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean Wang, Zhiping Xiao, Yuqing Wang, Chong Ruan, Ming Zhang, Wenfeng Liang, and Wangding Zeng. Native sparse attention: Hardware-aligned and natively trainable sparse attention. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2025.

- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.

- Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, and Xun Zhou. Hyper-connections. In _International Conference on Learning Representations (ICLR)_ , 2025.

## Impact Statement

This paper presents speculative decoding rollback algorithms and GPU kernels for hybrid linear-attention and MoE language models. Amortizing weight reads over wide verification lowers single-GPU latency and energy per software-engineering edit without modifying target weights. Cross-turn suffix rings must remain scoped to authenticated sessions and are disabled by default.

## A Mathematical Proofs and Multi-Subsystem Rollback Invariants

**Proof of Proposition 1.** (a) Storing _K_ intermediate _dv × dk_ matrices of _bs_ bytes across _L_ GDN layers and _Hv_ heads consumes _KLHvdvdkbs_ bytes (12.08 GB = 11.25 GiB at _K_ =384, _L_ =30, _Hv_ =32, _d_ =128, _bs_ =2). Caching ( _gt_ , _h_ , **k** _t_ , _g_ , **u** _t_ , _h_ ) stores _dk_ + _dv_ + 1 = 257 elements of _bt_ bytes (1,028 B vs. 32,768 B for _bt_ =4, _bs_ =2), reducing memory by $\frac{b_s d_k d_v}{b_t(d_k+d_v+1)} = 31.88\times$. (b) Materializing _K_ BF16 states across _S_ =5 pool slots at _K_ max=1,664 requires 243.75 GiB ( _>_ 183.4 GiB HBM). Storing only chunk-end checkpoints _{_ **H** _mB}m_<sup>_K_/</sup> =<sup>_B_</sup> 1<sup>(</sup><sup>_B_=64) uses 817.9 MB</sup> (320 _×_ reduction vs. naive 5-slot history), raises recurrence arithmetic intensity from _O_ (1) to Θ( _B_ ), and bounds tail replay to _r_ = _τK_ mod _B ≤ B−_ 1 steps. (c) Because `commit_wy_tail` reuses the forward-pass activations already held for verification, TC-GDN’s dedicated rollback buffer is $M_{ck}(K, B) = \frac{K}{B} d^2 b_s$, trading _O_ (1/ _B_ ) checkpoint memory against worst-case commit latency $T_{ck}(B) = t_{load} + (B-1)t_{step}$. Equating $T_{ck}(B)$ to uncheckpointed $T_{lin}(K) = K t_{step}$ yields $K^{*} = (B-1) + t_{load}/t_{step}$ (166.2 at _B_ =64, _t_ step=1.33 _µ_ s/tok, _t_ load=0.137 ms). □

**Proof of Lemma 1 and Proposition 2.** Absorbing **H** _t−_ 1, _h_ **k** _t_ , _g_ into **u** _t_ , _h_ makes **H** _t_ , _h_ = _gt_ , _h_ **H** _t−_ 1, _h_ + **u** _t_ , _h_ **k**<sup>_⊤_</sup> _t_ , _g_ element-wise independent across ( _r_ , _j_ ) with zero cross-lane reductions. On _{τK_ 1 _< K_ 1 _}_ , prefix agreement forces _τK_ 2 = _τK_ 1, yielding **E** [ _τK_ 2 _− τK_ 1 ] _≤ P_ ( _τK_ 1 = _K_ 1)( _K_ 2 _− K_ 1). Subtracting Eq. (1) yields $\tilde{\mathbf{H}}_t - \mathbf{H}_t = g_t(\tilde{\mathbf{H}}_{t-1} - \mathbf{H}_{t-1})(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^{\top}) + \boldsymbol{\xi}_t$; since _∥_ **k** _t∥_ 2=1 and _βt ∈_ (0, 1), _∥_ **I** _− βt_ **k** _t_ **k**<sup>_⊤_</sup> _t_ _∥_ 2= 1, giving Proposition 2 by induction. □

**4-Subsystem Qwen4 Rollback.** On commit of _τK ∈_ [1, _K_ ], we synchronously scatter slice _τK−_ 1 across: (1) TC-GDN + causal `conv1d` window, (2) Layer-2 PLE `ShortConvPool` ( _K_ max _×_ 8192 _×_ 9), (3) Layer-2 PLE `NGramPool` ( _K_ max _×_ 2), and (4) QSA’s 2,048-row pending ring.

## B Additional Qwen4 and Qwen3.6 Benchmarks and Kernel Audit

**Table 6:** Internal Qwen4-35B-A3B coding suites on B200 ( _T_ =0): (left) 12-task logged configuration progression (11/12 pass@1 on all 7 runs); (right) 5-task long-span suite (5 runs/task, 50/50 pass). On a 5-turn autonomous agentic build (Node.js tests), TURBODECODE finishes in 7.80 s (3,468 tok/s E2E, 5/5 pass) vs. 86.70 s ( _K_ =1) and 23.38 s (DFlash2-8); on `py_sdk_2k` ( _n_ =16 concurrent), _c_ =1 TURBODECODE sustains 11,211 tok/s (0.18 s med.) vs. _bs_ =16 DFlash2-8 9,538 tok/s (3.38 s med.).

| 12-Task Config | E2E | vs. _K_=1 | Bit-ID | 5-Task Suite (_K_max=1664) | DFlash2-8 | Mean Dec | Peak Dec |
|---|---|---|---|---|---|---|---|
| Stock_K_=1 | 307.3 | 1.00_×_ | 12/12 | `swe_patch_raft_kv` (3,249 tok) | 1,224.9 | **25,853.4** | **30,900.4** |
| Stock MTP-4 | 621.0 | 2.02_×_ | 5/12 | `fastapply_raft_cas` (3,230 tok) | 1,452.9 | 14,842.0 | 15,133.0 |
| Stock DFlash2-8 | 1,323.3 | 4.31_×_ | 4/12 | `py_sdk_2k` (2,029 tok) | 1,550.9 | 14,740.1 | 14,942.9 |
| TURBODECODE _K_=256 | 2,260.6 | 7.36_×_ | 5/12 | `enterprise_py_pool` (1,543 tok) | 1,561.7 | 6,980.9 | 7,005.7 |
| TURBODECODE _K_=384 | 2,498.2 | 8.13_×_ | 5/12 | `enterprise_k8s_fleet` (1,522 tok) | 1,561.5 | 3,071.8 | 3,078.9 |
| TURBODECODE _K_=768 | 3,073.3 | 10.00_×_ | 3/12 | **5-Task Mean (50/50 pass)** | 1,414.3 | **13,097.6** | **14,212.2** |
| TURBODECODE _K_=1664 | **3,304.7** | **10.76**_×_ | 5/12 | 12-task K=1664 Dec mean 5,156.0; 5-task E2E mean 9,753.3. | | | |

**3-Turn SWE Coding Agent.** On a leak-free 3-turn Qwen3.6 SWE coding agent ( _n_ =40), TURBODECODE cuts wall time 4.50 _×_ (12.09 _→_ 2.69 s, matching 6/40 resolved; DASH-16 3.12 s, 5/40).

## C Cross-Vendor Portability: AMD Instinct MI325X (`gfx942`)

We ported all 17 C++/CUDA exports in `compact_gdn_m32_mk.cu` to native HIP ( `gfx942` , CDNA3) on one **AMD Instinct MI325X** (256 GiB HBM3E @ 6.0 TB/s, PyTorch 2.12.0+ROCm 7.14.0, Triton 3.7.1), using wave64-safe 32-lane shuffles, 32.8 KB LDS union bitmasks, Triton FLA MFMA TC-GDN (8.29 _×_ at _K_ =768, 35.01 _→_ 4.22 ms; 10.83 _×_ at _K_ =1,664, 75.80 _→_ 7.00 ms), and a custom-tuned MI325X _E_ =256, _N_ =512 FP8 Triton MoE config (1.40–3.68 _×_ MoE speedup; Table 10).

**Table 7:** Per-task breakdown across all 12 executable tasks on **Qwen4-35B-A3B** (B200, greedy _T_ =0, 11/12 pass@1 on all engines). `Out Tok` shows _K_ max=1,664 tokens ( `sql_migrator` produced 719 at _K_ =768 and 718 at _K_ =1,664).

| Task ID | Tok | _K_=1 | MTP-4 | DFlash2-8 | _K_=384 | _K_=768 | _K_=1664 E2E | _K_=1664 Dec |
|---|---|---|---|---|---|---|---|---|
| `swe_patch_invoice` | 1,072 | 306.8 | 656.8 | 1,487.8 | 4,981.9 | 7,414.8 | **9,799.4** | **16,860.8** |
| `swe_patch_ratelimiter` | 680 | 306.2 | 649.6 | 1,450.7 | 3,670.3 | 5,704.6 | **7,154.7** | **13,825.1** |
| `swe_patch_dag_scheduler` | 818 | 306.3 | 628.4 | 1,463.8 | 3,441.1 | 6,386.6 | **8,044.4** | **14,807.0** |
| `swe_fastapply_sql_migrator` | 718 | 305.9 | 615.7 | 1,338.0 | 2,899.3 | **6,077.3** | 2,034.0 | 2,329.4 |
| `edit_lru_ttl` | 1,168 | 307.7 | 642.5 | 1,349.9 | **1,945.6** | 1,098.0 | 1,205.1 | 1,264.9 |
| `edit_json_rpc_router` | 754 | 306.6 | 641.3 | 1,400.4 | **3,368.3** | 1,917.7 | 2,116.1 | 2,422.2 |
| `edit_orderbook_matching` | 893 | 307.2 | 646.0 | 1,432.1 | **3,647.6** | 2,652.4 | 3,205.4 | 3,890.0 |
| `agentic_turn1_kvstore` | 950 | 307.2 | 600.0 | **1,034.6** | 1,028.5 | 1,017.7 | 1,026.2 | 1,079.2 |
| `agentic_turn2_mvcc_snapshot` | 1,542 | 307.1 | 634.9 | 1,379.1 | 1,543.6 | 1,100.9 | **1,549.7** | **1,627.2** |
| `cold_tarjan_scc` | 920 | 310.2 | 587.8 | **1,234.2** | 1,201.6 | 1,223.3 | 1,225.6 | 1,309.5 |
| `cold_astar_grid` | 652 | 306.2 | 561.9 | **1,189.7** | 1,146.6 | 1,161.5 | 1,178.7 | 1,289.4 |
| `cold_expr_parser` | 1,259 | 309.9 | 587.1 | 1,119.8 | 1,103.7 | **1,124.6** | 1,117.5 | 1,167.5 |
| **12-Task Mean (11/12 Pass)** | — | **307.3** | **621.0** | **1,323.3** | **2,498.2** | **3,073.3** | **3,304.7** | **5,156.0** |

**Table 8:** Qwen3.6-35B-A3B scaling on B200: (left) output-reuse sweep (2,951-tok module), (center) 4K _→_ 128K context scaling, and (right) concurrency ( _c ∈{_ 1..32 _}_ ). On the _n_ =122 runnable SWE-bench Lite subset, all 5 engines pass the same 79/122 Fast-Apply tests (0 discordant); bugfix passes are 20 (BASE), 23 (DASH-16), 21 (DASH-16+FP32), 19 (TURBODECODE), and 20 (TURBODECODE+FP32).

| Reuse | DASH-16 | TURBODECODE | Ctx | BASE | DASH-16 | TURBODECODE | Load, _c_ | BASE | DASH-16 | TURBODECODE |
|---|---|---|---|---|---|---|---|---|---|---|
| 0% | 1,684 | 1,684 | 4K | 341.5 | 3,250 | **6,820** | SWE, _c_=1 | 331 | 2,940 | **6,476** |
| 40% | 1,891 | 2,494 | 8K | 338.2 | 3,305 | **7,940** | SWE, _c_=8 | 1,673 | 2,945 | **6,480** |
| 70% | 2,912 | 4,794 | 32K | 323.1 | **3,097** | 2,534 | SWE, _c_=32 | 3,644 | 2,943 | **6,498** |
| 90% | 3,347 | 7,113 | 64K | 312.8 | 2,736 | **2,781** | HE, _c_=1 | 249 | **712** | 700 |
| 100% | 3,640 | **16,512** | 128K | 295.4 | 2,863 | **3,527** | HE, _c_=32 | **1,404** | 716 | 713 |

**Table 9:** Compiled Blackwell ( `sm_100a` ) kernel audit across Qwen4-35B-A3B (top) and Qwen3.6-35B-A3B (bottom); 0 B stack frame and 0 B register spills.

| Model & Kernel | Config | SMEM | Measured B200 Latency & Parity |
|---|---|---|---|
| Q4: `prepare_wy_gdn` + TC WY | _B_=64 | 0 B | 2.230 ms/30L @ _K_=768 (4.85_×_ vs. 10.83 ms; 6.1e-5 diff) |
| Q4: `commit_wy_tail_kernel` | (64, 30) | 49.7 KB | _≤_0.223 ms/30L @ _τK_=767 (9.8e-4 diff; 817.9 MB ckpts) |
| Q4: `fast_conv1d_verify_c_contig` | 128 thr | 2.3 KB | 0.637 ms/30L @ _K_=768 (21.9_×_ vs. 13.98 ms; 0.0 diff) |
| Q4: `build_qsa_union16` + `m128` | `nw=8` | 65.6 KB | 1.129 ms/10L @ _K_=768 (9.32_×_ vs. 10.52 ms; 4.9e-4 diff) |
| Q4: `hc_combine_norm_and_gate` | 256 thr | 160 B | 0.865 ms/80 stg @ _K_=768 (1.70_×_ vs. 1.472 ms) |
| Q4: `fast_softcap_argmax_bf16` | 256 thr | 64 B | 0.149 ms @ _K_=768 (2.45_×_ vs. 0.366 ms; 0 diff) |
| Q4: `_cand_reject_stats` (Triton) | _BV_=4096 | 0 B | 0.90 ms @ _K_=768 (18.2_×_); 1.15 ms @ _K_=1664 (28.7_×_; exact) |
| Q3.6: `moe_postnorm_dualquant` | 40 regs | 4.1 KB | 1.94 _µ_s/L (0 diff; residual + norm + NVFP4/FP8) |
| Q3.6: `umma8_m32_qkv` + `fp8lin` | 72 regs | 32 KB | 7.64–8.45 _µ_s/L QKV; 6.84 _µ_s/L out (0 diff) |
| Q3.6: `dflash_c5_conv_norm` | 54 regs | 64.0 KB | 0.60 ms full 6-layer DASH-16 draft pass (0 diff) |
| Q3.6: `gdn_chain_mtp` + `commit` | 74 regs | 36.6 KB | 4.08 ms fwd + 99.2 _µ_s 2-ckpt commit/30L @ _K_=384 |
| Q3.6: `gdn_tree_mtp_m32` | 63 regs | 128 KB | 27.8 _µ_s/L GDN (8-fork SMEM; _−_29.4% cold steps) |

**Table 10:** Cross-vendor AMD Instinct MI325X ( `gfx942` , FP8) serving benchmarks on the 5-task long-span suite ( _T_ =0, zero session ring).

| Model (FP8) | Engine / Mode | Pure | Stream | E2E | vs. _K_=1 |
|---|---|---|---|---|---|
| Qwen3.6-35B | Stock _K_=1 (tuned FP8) | 117.7 | 117.9 | 117.3 | 1.0_×_ |
| Qwen3.6-35B | DASH (_K_=16, 5/5 PASS) | 949.6 | 950.4 | 917.1 | 8.1_×_ |
| Qwen3.6-35B | TURBODECODE (HIP COMPACTGDN) | 9,027.2 | 11,549.4 | 7,126.7 | 76.7_×_ |
| Qwen3.6-35B | **TURBODECODE (MFMA TC-GDN)** | **14,522.0** | **18,512.0** | **10,133.2** | **123.4**_×_ |
| Qwen4-35B | Stock _K_=1 (tuned FP8) | 81.4 | 81.5 | 81.1 | 1.0_×_ |
| Qwen4-35B | DFlash2-8 (_K_=8, 5/5 PASS) | 459.3 | 462.2 | 451.9 | 5.6_×_ |
| Qwen4-35B | TURBODECODE (HIP COMPACTGDN, _K≤_1664) | 6,286.8 | 6,957.7 | 5,197.0 | 77.2_×_ |
| Qwen4-35B | **TURBODECODE (MFMA TC-GDN)** | **8,123.6** | **8,786.1** | **6,364.7** | **99.8**_×_ |
