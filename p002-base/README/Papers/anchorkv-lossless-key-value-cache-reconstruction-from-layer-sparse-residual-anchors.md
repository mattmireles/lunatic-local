# AnchorKV: Lossless Key-Value Cache Reconstruction from Layer-Sparse Residual Anchors

> **Paper metadata**
>
> - **Authors:** Hao Li, Jiashu Zhang, Kaleem Ullah Qasim, Heying Zhang
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-10-28
> - **Identifier:** arXiv:2611.00117v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.00117v1)
> - **Ingest source:** `README/Papers/pdfs/anchorkv-lossless-key-value-cache-reconstruction-from-layer-sparse-residual-anchors.pdf` ([PDF](https://arxiv.org/pdf/2611.00117v1))
> - **Source SHA-256:** `ba1c6d32532a9583bad68d8ae1a4918d19605d578bfe37b938c4b67c9969fcf2`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Spool: Low-Latency Streaming Inference for Hybrid Vision-Language Models](./spool-low-latency-streaming-inference-for-hybrid-vision-language-models.md) — Compare recovery requirements after eviction across different attention windows.
- [GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs](./gatesight-recurrent-memory-anticipates-attention-memory-for-query-agnostic-kv.md) — Compare recovery requirements after eviction across different attention windows.

---

# AnchorKV: Lossless Key-Value Cache Reconstruction from Layer-Sparse Residual Anchors

Hao Li<sup>_a_</sup>, Jiashu Zhang<sup>_a_,∗</sup>, Kaleem Ullah Qasim<sup>_a_</sup> and Heying Zhang<sup>_a_</sup>

_aSchool of Computing and Artificial Intelligence, Southwest Jiaotong University, Chengdu, China_

∗Corresponding author

`hli@my.swjtu.edu.cn` (H. Li); `jszhang@home.swjtu.edu.cn` (J. Zhang); `kaleem@my.swjtu.edu.cn` (K.U. Qasim); `hey_zhang@my.swjtu.edu.cn` (H. Zhang)

ORCID(s): `0009-0009-5907-9845` (H. Li); `0000-0003-2086-0991` (J. Zhang); `0000-0002-0102-3816` (K.U. Qasim)

**A R T I C L E I N F O**

**Keywords:** Key-value cache; Residual stream; Transformer inference; Lossless reconstruction; Recomputation; Anchor placement

**A B S T R A C T**

Residual-stream caching can reconstruct transformer key–value (KV) caches losslessly, but its memory advantage depends on architecture. We present AnchorKV, a storage–replay spectrum connecting per-layer residual caching and full recomputation through configurable residual anchors. An architecture-dependent break-even rule identifies the first storage-saving spacing, while deployment selects an operating point from the spectrum and cascade replay reduces reconstruction from _O_(_Ls_) to _O_(_L_), with _L_ the model depth and _s_ the anchor spacing. For interleaved sliding-window architectures, exact dynamic programming places anchors under non-uniform reconstruction demand. Across CPU, CUDA, and Ascend NPU backends, six architecture families, and fp32/bf16 arithmetic, evaluations verify bit-exact KV reconstruction and unchanged continuation logits and tokens. At 4k context, cascade reconstruction is up to 16.3 times faster than naive replay; across eight applicable global-attention checkpoints at 32k context, deepest spacing yields 5.78–54.0 times full-KV reactivatable session capacity. Compared with seven external cache methods on a common model, AnchorKV preserves full-cache retrieval and question-answering scores, whereas lossy methods change output fidelity and task scores. The break-even spacing is computable from a model’s configuration file alone.

## 1. Introduction

In long-context autoregressive transformer inference, the key–value (KV) cache can become the dominant memory cost, and a large literature reduces it through eviction, quantization, low-rank projection, or architectural change (Ainslie et al., 2023; Chang et al., 2025; Z. Liu et al., 2024; Zhang et al., 2023). A distinct, lossless line instead _reconstructs_ KV on demand from a cheaper cached state. The strongest recent instance proves that in a pre-norm transformer the keys and values at every layer are deterministic projections of the residual stream, so caching residual vectors and recomputing KV yields bit-identical inference (Qasim et al., 2026b). System work reaches the same operating point from the serving side, checkpointing per-layer activations and recomputing KV to save memory or overlap I/O (C. Jiang et al., 2025; Lee et al., 2025).

The per-layer form of this idea, used by activation-checkpointing systems, caches one residual state per layer and assumes that a layer’s residual is cheaper than its KV. That holds for multi-head attention, where a KV pair is twice the width of the residual, but it fails for grouped-query attention. Our audit (§4.2) finds the residual-to-KV storage ratio spanning 0.50–3.50 across deployed models; Llama-3.1-8B, Mistral-7B, Gemma-3, and Qwen2.5 all require more residual storage than KV. The shorthand “cache residuals, save half the memory” is therefore an MHA special case, and on a modern 8B model the same recipe doubles memory.

This observation motivates a storage–replay spectrum: keep a residual _anchor_ every _s_ layers, and rebuild a non-anchored layer by replaying the transformer forward from the nearest preceding anchor. Larger spacing stores fewer anchors but requires more replay. The endpoints recover known methods. At _s_ = 1, the scheme is per-layer activation caching (Lee et al., 2025); at _s_ = _L_, it is single-vector residual checkpointing (Qasim et al., 2026b). GQA models first fall below the KV baseline in the interior, which no prior method exposes and which this paper formalizes and measures.

Figure 1 summarizes the end-to-end architecture, from anchor planning and compressed residency to bit-exact reconstruction and continuation.

Our contributions are as follows.

**1** Per-layer residual caching increases memory on most deployed models. Whether residuals beat KV is set by one config ratio, _ρ_ layer = _d_ ∕(2 _nkv d_ head), which spans **0.50–3.50** across six audited families; the first strictly saving spacing is _s_<sup>_⋆_</sup> = ⌊ _ρ_ layer⌋ + 1, and four measured crossings land exactly where the rule predicts (§4.2).

**2** Residual anchors every _s_ layers span a lossless storage–replay spectrum between per-layer caching (_s_ = 1) and KV-Direct (_s_ = _L_), and cascade replay makes its deep end affordable: reconstruction falls from _O_(_Ls_) to _O_(_L_) block executions (276 → 23 on 24-layer Qwen2.5), and at 4k context cascade is **7.17–16.25**× faster than naive replay at _s_ = _L_ across nine models (§4.3).

**3** Exact dynamic-programming placement serves the non-uniform demand of interleaved sliding-window attention: on native Gemma-3-1B it cuts replay from **18 layer executions to zero** and median latency from 60.64 to 5.52 ms, and predicted and measured executions agree in all 24∕24 controlled comparisons (§4.4).

**4** Reconstruction is bit-exact (max |Δ_K_| = max |Δ_V_| = 0) across **12 checkpoints** from six model families across CPU, CUDA, and Ascend NPU in fp32 and bf16; all 441 downstream traces are exact. At 32k context the deepest spacing gives **5.78–54.0**× full-KV usable session capacity on eight models. Against seven external cache methods on LongBench, AnchorKV keeps full-KV scores, while every lossy baseline changes outputs, with 3.52–63.67% argmax mismatch at 16k (§5).

**Figure 1: AnchorKV architecture.** A planner selects residual anchors; prefill saves each anchor’s input residual and position metadata, and the prefix K/V is released. Reactivation projects K/V from each anchor and replays the intervening blocks, restoring the cache for ordinary decoding.

## 2. Research Objectives

This study has four linked research objectives. First, we quantify when storing residual anchors is cheaper than retaining full KV, and derive a model-specific break-even spacing for each architecture. Second, we formalize the storage–replay spectrum and test whether cascade replay makes the interior and deep-anchor operating points practical while preserving bit-exact K/V, continuation logits, and tokens. Third, we determine how anchors should be placed when reconstruction demand is non-uniform, as in interleaved sliding-window attention, and verify the resulting dynamic-programming solution on controlled and native Gemma-3 paths. Fourth, we measure the operational consequence of the trade-off, including resident and reactivatable session capacity, session switching, downstream equivalence, and comparison with lossy cache methods under a common evaluation protocol. We evaluate these objectives with the common protocols described in Section 5. Recent EAAI survey work on foundation-model systems likewise treats latency, memory/KV-cache use, and edge scheduling as deployment constraints (Fourati et al., 2026).

## 3. Related Work

Qasim et al. (2026b) establish the per-layer projection identity we build on and verify it bit-exactly across four architecture families. Their KV-Direct scheme checkpoints one residual vector per evicted token, corresponding to the _s_ = _L_ residual-storage endpoint in our spectrum. The projection identity applies whenever the target layer’s residual is available, whether retained or reconstructed; it underlies every spacing and does not define a separate _s_ = 1 storage scheme. AnchorKV exposes intermediate spacings and makes their storage and replay costs explicit. Lee et al. (2025) checkpoint per-layer activations (_s_ = 1 storage) in a vLLM-based serving stack and trade KV against activation storage; C. Jiang et al. (2025) send partial activations over PCIe and recompute the rest to overlap I/O. Both fix _s_ = 1 and neither replays across layers. Graef and Wasielewski (2025) store only _K_ and recompute _V_ = _KW_<sup>−1</sup><sub>_K_</sub>_W_<sub>_V_</sub>; their residual-form saving is limited to cases where _d_ cache > _d_ model and can disappear as GQA narrows _n_ kv; this is the same dimensional boundary captured by our residual-vs.-KV ratio across the whole spectrum. They also list residual recomputation as incompatible with rotary position embeddings (Su et al., 2024); our re-rotation mechanism removes that restriction (§5). Token recomputation, measured by Lee et al. (2025), occupies a similar full-depth compute regime to _s_ = _L_. Its latency motivates exploring intermediate anchor spacings.

A separate study trains cacheless decoders by stabilizing residual streams, rather than reconstructing an evicted KV cache at inference time; it is a complementary cacheless design point (Qasim et al., 2026a). Eviction (Cai et al., 2025; Feng et al., 2025; Li et al., 2024; Oren et al., 2024; Xiao et al., 2024; Zhang et al., 2023), quantization (Hooper et al., 2024; Z. Liu et al., 2024), and low-rank projection (Chang et al., 2025) reduce KV by altering retained information, with task-dependent quality effects; we treat these as lossy baselines orthogonal to and composable with anchoring. Architectural methods shrink KV through training: MQA/GQA (Ainslie et al., 2023; Shazeer, 2019), cross-layer attention (Brandon et al., 2024), layer-condensed KV (Wu & Tu, 2024), YOCO (Sun et al., 2024), and MLA (DeepSeek-AI, 2024), which can be read as a learned residual checkpoint. These require retraining. MLA, for example, fixes its compression at pretraining time and cannot be applied to the deployed GQA checkpoints in our audit, whereas anchoring applies to any pre-norm checkpoint without retraining. Orthogonally, Mak and Flanigan (2025) enlarge the residual stream itself with an outer-product memory at training time, whereas we exploit the existing residual stream at inference without touching the architecture. Cai et al. (2025) observe that deep layers attend to fewer tokens, and A. Liu et al. (2024) that adjacent deep layers have similar KV; we test the latter as a source of savings and find it lossy (§4.3), which motivates exact replay. A separate line learns compact substitutes for input context: gist tokens compress instruction prompts, while AutoCompressors represent long contexts with short sequences of soft prompts (Chevalier et al., 2023; Mu et al., 2023). Their fidelity is evaluated through retained task performance. Anchoring preserves each token’s residual at every anchor layer, applies the projection identity to exact inputs, and gives bit-exact fidelity by construction (max |Δ_K_| = max |Δ_V_| = 0, §5). The residual stream also linearly encodes belief-state geometry (Shai et al., 2024); our results are consistent with that finding but do not depend on it.

## 4. Method

### 4.1. Storage–Replay Spectrum

Consider a pre-norm transformer with _L_ layers and a contiguous prefix of _N_ tokens, starting at the beginning of the context. Token _t_ enters block _l_ with residual _h_<sup>(_l_)</sup><sub>_t_</sub> ∈ ℝ<sup>_d_</sup>; write the entire prefix as _H_<sup>(_l_)</sup> = [_h_<sup>(_l_)</sup><sub>0</sub>; … ; _h_<sup>(_l_)</sup><sub>_N_−1</sub>] ∈ ℝ<sup>_N_×_d_</sup>, omitting the batch dimension. Choose anchor layers _A_ ⊆ {0, …, _L_−1}. For a demand set _S_, the first anchor must satisfy min _A_ ≤ min _S_; when _S_ includes layer 0, this reduces to 0 ∈ _A_. A saved anchor _H_<sub>_a_</sub> = _H_<sup>(_a_)</sup> is the input to block _a_, before its attention normalization. Thus every prefix token contributes one residual vector at each selected layer. Figure 1 follows this state through capture, eviction, reconstruction, and continuation.

During normal prefix evaluation, record _H_<sub>_a_</sub> whenever the forward pass enters an anchor layer. Once the session becomes inactive, keep these matrices and the position/attention metadata _P_, and release the prefix’s per-layer K/V and non-anchor intermediate activations. Model parameters remain available. For the global-attention core, the retained session state is therefore {_H_<sub>_a_</sub> ∶ _a_ ∈ _A_} plus _P_. The saving is across layer depth: all _N_ token rows remain at every anchor. Local-window caches needed by hybrid architectures are additional retained state, as specified in §5.5.3.

Given _H_<sup>(_l_)</sup>, the original model modules directly reproduce layer _l_’s cache (Qasim et al., 2026b):

$$X_l = \mathrm{Norm}^{\mathrm{attn}}_l(H^{(l)}). \qquad (1)$$

$$K_l = \mathrm{PosK}_l\left(\mathrm{KNorm}_l(\mathrm{KProj}_l(X_l)), P\right). \qquad (2)$$

$$V_l = \mathrm{VProj}_l(X_l). \qquad (3)$$

Here KProj_l(_X_) = _XW_<sup>_K_</sup>_l_ + _b_<sup>_K_</sup>_l_ and VProj_l(_X_) = _XW_<sup>_V_</sup>_l_ + _b_<sup>_V_</sup>_l_ are the learned affine projections, with the model’s native head reshaping understood. KNorm_l_ is the model’s key normalization, or the identity when absent; PosK_l_ applies its positional key transform, such as RoPE at the original token positions. We denote this whole operation by Π_l_(_H_<sup>(_l_)</sup>, _P_) = (_K_<sub>_l_</sub>, _V_<sub>_l_</sub>), called PROJECTKV below. At an anchor, _H_<sup>(_l_)</sup> = _H_<sub>_l_</sub> is already saved, so obtaining this layer’s K/V requires only this projection path, with no preceding transformer block.

For a non-anchor layer _l_, start at its nearest preceding anchor _a_ < _l_ and evaluate the original blocks _F_<sub>_a_</sub>, …, _F_<sub>_l_−1</sub> on the entire prefix. For the usual two-sublayer pre-norm block, the residual update is

$$Q_j = \mathrm{Query}_j(X_j, P). \qquad (4)$$

$$U_j = H^{(j)} + \mathrm{Out}_j\left(\mathrm{Attn}_P(Q_j, K_j, V_j)\right). \qquad (5)$$

$$H^{(j+1)} = U_j + \mathrm{MLP}_j\left(\mathrm{Norm}^{\mathrm{ffn}}_j(U_j)\right). \qquad (6)$$

The native query path includes query normalization and position transforms where required; Out_j_ includes head concatenation and output projection. Architecture-specific extra normalizations or residual scaling remain part of the original _F_j_. Replay does not read the evicted K/V: _H_<sup>(_j_)</sup> contains all prefix tokens, so their layer-_j_ Q/K/V can be recomputed before causal attention is evaluated. Every causal predecessor lies in this prefix. Attention and the MLP then produce the next layer input, from which Eqs. (2)–(3) recover the next cache. Queries, attention outputs, and non-anchor residuals are temporary replay state. They need not be retained while the session is cold.

Reconstruction emits _C_̂ = {(_K_<sub>_l_</sub>, _V_<sub>_l_</sub>)}<sup>_L_−1</sup><sub>_l_=0</sub> in the cache’s original token order. The next input token is processed at position _N_ using this recovered history, and its new K/V entries are appended through ordinary autoregressive decoding. No vocabulary projection of the old prefix is needed to restore its cache. Once the session is active, subsequent tokens use that cache; reconstruction is triggered by reactivation after eviction, not by every generated token. Section 4.3 explains how to share replay among all missing layers and states the numerical conditions.

With uniform spacing _s_, the per-token storage and worst-case replay depth are

$$M(s) = \lceil L/s \rceil \cdot d \cdot b \text{ bytes/token}. \qquad (7)$$

$$R(s) \le (s-1) \text{ forward layers} + 1 \text{ projection}. \qquad (8)$$

In Eqs. (7)–(8), _b_ is bytes per element. Relative to a standard KV cache of 2_Ln_<sub>_kv_</sub>_d_<sub>head</sub>_b_ bytes/token, the exact storage ratio is ⌈_L_∕_s_⌉_ρ_ layer∕_L_ and the all-layer cascade replay fraction is 1 − ⌈_L_∕_s_⌉∕_L_; these reduce to _ρ_ layer∕_s_ and 1 − 1∕_s_ when _s_ ∣ _L_. Table 1 maps the endpoints onto prior work.

**Table 1**

Uniform residual-anchor configurations. Replay depth counts transformer blocks from an anchor at layer 0, excluding the K/V projection.

| _s_ | residual storage/token | max. replay depth | storage scheme |
|---|---|---|---|
| _s_ = 1 | _L d b_ | 0 | Per-layer activation cache (Lee et al., 2025) |
| 1 < _s_ < _L_ | ⌈_L_∕_s_⌉ _d b_ | ≤ _s_ − 1 | **Intermediate residual anchors (AnchorKV)** |
| _s_ = _L_ | _d b_ | _L_ − 1 | KV-Direct (Qasim et al., 2026b) |

Two accounting rules hold throughout. First, every storage ratio is taken against bytes the baseline actually keeps resident for the same tokens on the same device. The baseline is the full per-layer KV cache above, and the capacity results of §5.5 are measured to the out-of-memory boundary. Second, nothing the deployed model already declines to store is counted as savings: in interleaved sliding-window architectures the window layers retain only a bounded window of KV, so beyond that window the comparison restricts to the global layers that do retain it. These global layers form the non-uniform demand set treated in §4.3.

Figure 2 groups every checkpoint by family and is computed from configurations alone; measured performance appears in §5. The detailed all-spacing evaluation (Qwen3-0.6B, SmolLM2-135M, Qwen3-8B, and Qwen2.5-0.5B) establishes that the interior is traversable and bit-exact; at _s_ = _L_, the independent per-layer reconstruction in the 24-layer Qwen2.5 verification accumulates 276 block executions. Sharing replay reduces that count to 23 (§4.3). A separate Mistral-7B-v0.3 reconstruction experiment on Ascend 910B4 (bf16, SDPA) verifies reconstruction: 32∕32 layer K/V checks, 30∕30 continuation-logit checks, and 30∕30 greedy-token checks are exact, while all 56 timing rows over 256–4096-token contexts are lossless (all 32 spacings at 256 tokens, plus six standard spacings at each longer context). This experiment is separate from the nine-model evaluation, which measures Mistral under the shared protocols. Native Gemma residency and serving use a separate protocol that retains sliding-window KV and position state and derives a native resident break-even spacing.

**Figure 2: Storage–replay geometry for 12 checkpoints in six model families.** Curves plot normalized replay 1 − _A_(_s_)∕_L_ against storage _A_(_s_)_ρ_ layer∕_L_ (log axis), with _A_(_s_) = ⌈_L_∕_s_⌉. Stars mark _s_<sup>_⋆_</sup>, the first spacing below the dashed full-KV line. † Gemma-3 uses a dense-equivalent baseline (native results: Table 10).

### 4.2. Storage Criterion and Break-Even Spacing

**Proposition 1 (Net storage benefit).** _Anchoring at uniform spacing s with s_ ∣ _L saves memory over the standard KV cache iff_

$$\frac{L}{s} d b < 2 L n_{kv} d_{\text{head}} b \iff s > \rho_{\text{layer}} \triangleq \frac{d}{2 n_{kv} d_{\text{head}}}. \qquad (9)$$

_For general s the anchor count is_ ⌈_L_ ∕ _s_⌉ _and the condition is_ ⌈_L_ ∕ _s_⌉ _ρ_ layer < _L, which implies s > ρ_ layer.

Equation (9) follows directly by comparing the storage in Eq. (7) with full KV. Because the inequality is strict, the smallest integer spacing that pays under the _s_ ∣ _L_ form is _s_<sup>_⋆_</sup> = ⌊ _ρ_ layer⌋ + 1, the least integer _exceeding ρ_ layer: at integer _ρ_ layer the spacing _s_ = _ρ_ layer only ties the KV cache (Figure 2 shows Qwen3-8B, _ρ_ layer = 2.00, at exactly 1.00× for _s_ = 2), and _ρ_ layer < 1 gives _s_<sup>_⋆_</sup> = 1. For general _s_ the ceiling can defer the first strict saving at small _L_, so the operative per-model check is ⌈_L_ ∕ _s_⌉ _ρ_ layer < _L_. This still requires only one line from a config file; every _s_<sup>_⋆_</sup> in Table 2 passes it.

Because _ρ_ layer varies across deployed architectures, no fixed _s_ breaks even for all models; the break-even spacing _s_<sup>_⋆_</sup> must be computed per model.

**Table 2**

Storage ratio _ρ_ layer and break-even spacing _s_<sup>_⋆_</sup> from model configs (bf16).

| model | _L_ | _nkv_ | KV/tok | residual(_s_ = 1)/tok | _ρ_ layer | _s_<sup>_⋆_</sup> |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | 28 | 8 | 112 KB | 56 KB | 0.50 | 1 |
| Gemma-3-4B | 34 | 4 | 136 KB | 170 KB | 1.25 | 2 |
| SmolLM2-135M | 30 | 3 | 22.5 KB | 33.8 KB | 1.50 | 2 |
| Llama-3.1-8B / Mistral-7B | 32 | 8 | 128 KB | 256 KB | 2.00 | 3 |
| Qwen2.5-32B | 64 | 8 | 256 KB | 640 KB | 2.50 | 3 |
| Qwen2.5-0.5B | 24 | 2 | 12 KB | 42 KB | 3.50 | 4 |

_Configuration sources:_ (Ben Allal et al., 2025; Gemma Team, 2025; Grattafiori et al., 2024; A. Q. Jiang et al., 2023; Qwen, 2024; Yang et al., 2025).

The break-even spacing is a storage threshold. For uniform global attention, a deployment can choose _s_<sup>_⋆_</sup>, an interior spacing, or _s_ = _L_ according to its available memory, reactivation-latency budget, session workload, and required reconstruction demand.

Table 2 reports _ρ_ layer from published configs (no weights needed). It spans 7×; the single model with _ρ_ layer < 1 is Qwen3-0.6B, whose unusually wide KV makes _s_ = 1 save half the memory: the MHA-like regime in which the residual-caching intuition holds. Every other entry in Table 2, spanning the deployed Llama-3.1, Mistral, Gemma-3, and Qwen2.5 families, has _ρ_ layer > 1, so per-layer residual caching costs them memory. As a cross-check, our audit reproduces the Gemma-3 KV-per-token figure reported by Qasim et al. (2026b) to the byte.

Proposition 1 is an identity that converts a config file into the break-even operating point without touching weights. Every star in Figure 2 is therefore the first exact discrete point below the KV baseline. The measured all-spacing sweeps independently validate four crossings: Qwen3-0.6B at _s_ = 1 (0.50×), SmolLM2-135M at _s_ = 2 (0.75×), Qwen3-8B (_ρ_ layer = 2.00) at _s_ = 3 after exactly 1.00× at _s_ = 2, and Qwen2.5-0.5B at _s_ = 4 (0.88×). The empirical content lies in the audit’s range: deployed _ρ_ layer reaches 3.5, so the regime where _s_ = 1 suffices (_ρ_ layer < 1) is the exception, and every other audited model needs an interior spacing to save memory.

### 4.3. Cascade Replay

#### 4.3.1. Cascade replay: _O_(_L_) layer executions

Reconstructing every evicted layer independently, each from its nearest anchor, costs _O_(_L_ ⋅ _s_ ∕2) layer executions and grows with _s_, which would make the deep, high-compression end of the spectrum impractical. Instead, partition layer depth into segments [_a_<sub>_i_</sub>, _a_<sub>_i_+1</sub>) between successive anchors, with _a_<sub>_k_</sub> = _L_. Within one segment, load _H_<sub>_a_<sub>_i_</sub></sub> once, emit K/V from the current residual using Eqs. (2)–(3), and execute the next block only if another layer input in that segment is needed. After emitting the last layer’s K/V, load the next saved anchor directly. The block connecting to that anchor need not run: its output has already been saved. At the final segment, the last block’s output is also unnecessary for reconstructing K/V.

For an eight-layer example, let _L_ = 8, _s_ = 4, and _A_ = {0, 4}. Cold storage contains only _H_0, _H_4, and _P_. The two replay paths are shown below; boxes mark saved inputs, horizontal arrows are complete blocks, and downward arrows emit K/V.

```
H0  F0 → H(1)  F1 → H(2)  F2 → H(3)       H4  F4 → H(5)  F5 → H(6)  F6 → H(7)
↓Π0            ↓Π1            ↓Π2            ↓Π3    ↓Π4            ↓Π5            ↓Π6            ↓Π7
(K0,V0)        (K1,V1)        (K2,V2)        (K3,V3) (K4,V4)        (K5,V5)        (K6,V6)        (K7,V7)
```

This restores all eight layers’ caches using six complete blocks: _F_0, _F_1, _F_2, _F_4, _F_5, _F_6. Skipping _F_3 and _F_7 does not omit their K/V: Π3 and Π7 already emit those entries. Independently replaying from each anchor for each target would instead execute 0+1+2+3 blocks per segment, or twelve blocks in total. Cascade shares those intermediate residuals.

Algorithm 1 gives the global-attention reconstruction procedure. PROJECTKV is given by Eqs. (2)–(3); REPLAYBLOCK evaluates the original block on the prefix as in Eqs. (4)–(6), including causal attention and the MLP. At every projection, _H_ is the input to the target layer, not its output. Each segment executes _a_<sub>_i_+1</sub> − _a_<sub>_i_</sub> − 1 complete blocks, giving _E_ = _L_ − |_A_|. This count excludes the separate K/V projections. The pseudocode separates cache emission from residual propagation for clarity: a native block call may recompute projections already emitted by PROJECTKV. The bound counts complete block executions; fused-kernel and wall-clock performance depend on the implementation.

**Algorithm 1** Cascade KV reconstruction for global attention

**Input:** Native blocks _F_0, …, _F_<sub>_L_−1</sub>; demand set _S_; anchors 0 ≤ _a_0 < ⋯ < _a_<sub>_k_−1</sub> < _L_ with _a_0 ≤ min _S_
**Input:** Saved full-prefix input matrices {_H_<sub>_a_<sub>_i_</sub></sub>}; position/attention metadata _P_
**Output:** Reconstructed K/V cache _C_̂; block-execution count _E_

```
1: a_k ← L; Ĉ ← ∅; E ← 0
2: for i = 0, …, k−1 do
3:     H ← H_{a_i}
4:     for l = a_i, …, a_{i+1}−1 do
5:         Ĉ_l ← PROJECTKV(l, H, P)
6:         if l < a_{i+1}−1 then
7:             H ← REPLAYBLOCK(F_l, H, P)
8:             E ← E + 1
9:         end if
10:    end for
11: end for
12: return Ĉ, E
```

_Execution conditions and hybrid attention._ Full-prefix replay supplies all token rows at once. If tokens are processed in chunks, replay them chronologically and keep the _newly reconstructed_ K/V of earlier chunks in a temporary cache, so later chunks see the correct causal history. Neither execution needs a copy of the evicted original K/V. Bit-exact restoration additionally requires unchanged weights and matched precision, kernels, positions, attention masks, and batching/chunking. In particular, repacking a history produced by tokenwise decoding into a different full-prefix replay schedule can change floating-point results; repeated eviction of an extended history requires matching that schedule or separate validation. The measured exactness results apply to the execution conditions tested in §5.

For a demand subset _S_, skip segments without targets, stop each remaining segment at its last demanded layer, and emit K/V only for layers in _S_. Native Gemma reconstruction additionally retains local-window KV and follows its native local/global attention and position rules. The algorithm above gives the global-attention core; the native path combines it with the local-window cache and position state.

### 4.4. Anchor Placement

Given a demand set _S_ of layers that must be reconstructed and a per-token anchor budget _B_, we place anchors to minimize cascade replay. An anchor set _A_ partitions the depth into segments [_a_, _t_), ending at the next anchor or _L_. The subset form of Algorithm 1 traverses each segment only to its farthest demanded layer. For nonempty _S_, a feasible first anchor must satisfy min _A_ ≤ min _S_, and the objective is

$$C(a,t) = \max\left(\{l-a : l \in S \cap [a,t)\} \cup \{0\}\right),$$
$$\min_A \sum_{[a,t)\in \mathrm{seg}(A)} C(a,t) \quad \text{s.t.} \quad |A|\,d b \le B,\ \ \min A \le \min S. \qquad (10)$$

We use _k_ = |_A_| for the explicit number of stored anchors. When a policy is specified by a uniform spacing _s_, its anchor set is _A_<sub>_s_</sub> = {0, _s_, 2_s_, …} ∩ [0, _L_) and its count is _k_<sub>_s_</sub> = ⌈_L_ ∕ _s_⌉; _s_ and _k_ are therefore different policy parameters. DP optimizes over arbitrary anchor sets at a fixed _k_. For a non-uniform demand set, _k_ = |_S_| permits _A_ = _S_ and hence zero cascade replay, whereas uniform spacing generally does not place every anchor on a demanded layer. Capacity comparisons at the same _k_ use the same number of residual states; placement changes replay work, not resident-state bytes. Here _b_ retains its meaning of bytes per element, whereas _t_ denotes a segment boundary. Let _k_ = min{_L_, ⌊_B_ ∕(_d b_)⌋}. If _S_ is empty, zero anchors and zero replay suffice; if _S_ is nonempty and _k_ = 0, the budget is infeasible. Otherwise, adding anchors cannot increase the cost in Eq. (10), so an optimum can use exactly _k_ anchors.

Define _D_<sub>_i_</sub>(_a_) as the minimum cost from layer _a_ to _L_ using _i_ anchors, with the first at _a_. The recurrence and optimum are

$$D_1(a) = C(a,L),$$
$$D_i(a) = \min_{a<t<L} \{C(a,t) + D_{i-1}(t)\}, \quad 2 \le i \le k,$$
$$D^{\star} = \min_{0 \le a \le \min S} D_k(a). \qquad (11)$$

Algorithm 2 evaluates this recurrence and returns both the optimal first anchor and the complete anchor set recovered from its successor pointers.

**Algorithm 2** Exact dynamic-programming anchor placement

**Input:** Model depth _L_; demand set _S_; per-token budget _B_; residual width _d_; bytes per element _b_
**Output:** Optimal anchor set _A_<sup>_⋆_</sup> and minimum cascade cost _D_<sup>_⋆_</sup>

```
1: k ← min{L, ⌊B/(db)⌋}
2: if S = ∅ then
3:     return A* ← ∅, D* ← 0
4: end if
5: if k = 0 then
6:     return INFEASIBLE
7: end if
8: for a = 0, …, L−1 do
9:     for t = a+1, …, L do
10:        C(a,t) ← max({l−a : l ∈ S ∩ [a,t)} ∪ {0})
11:    end for
12: end for
13: for a = 0, …, L−1 do
14:    D_1(a) ← C(a,L)
15: end for
16: for i = 2, …, k do
17:    for a = 0, …, L−i do
18:        π_i(a) ← arg min_{a<t≤L−i+1} {C(a,t) + D_{i−1}(t)}
19:        D_i(a) ← C(a,π_i(a)) + D_{i−1}(π_i(a))
20:    end for
21: end for
22: a*_0 ← arg min_{0≤a≤min S} D_k(a); a ← a*_0
23: A* ← {a}
24: for i = k, k−1, …, 2 do
25:    a ← π_i(a); A* ← A* ∪ {a}
26: end for
27: D* ← D_k(a*_0)
28: return A*, D*
```

The loop bounds exclude invalid states (equivalently, they have value +∞); ties in an arg min may be resolved deterministically. The pointer _π_<sub>_i_</sub>(_a_) is the next anchor after a first anchor at _a_, so the final loop reconstructs the complete ordered anchor set; when _k_ = 1, that loop is empty and _A_<sup>_⋆_</sup> = {_a_<sup>_⋆_</sup><sub>0</sub>}. Precomputing _C_(_a_, _t_) in _O_(_L_²) time gives an _O_(_kL_²) DP with _O_(_kL_) state/pointer space, or _O_(_L_² + _kL_) total space including the cost table. This bound assumes constant-time segment-cost lookup; the direct reference implementation rescans the demand set when evaluating segment costs.

For independent per-layer requests with frequencies _w_<sub>_l_</sub> ≥ 0 and _S_ = {_l_ ∶ _w_<sub>_l_</sub> > 0}, replacing _C_(_a_, _t_) by ∑<sup>_t_−1</sup><sub>_l_=_a_</sub> _w_<sub>_l_</sub>(_l_−_a_) gives a weighted objective with the same recurrence. This counts independent replay work rather than one shared cascade. All placement results below optimize and measure the cascade objective in Eq. (10).

**Proposition 2 (Placement invariance).** _Under uniform demand (S = all layers), the cascade replay cost is L − |A| layer executions for any anchor set of size |A|, independent of placement: each segment walks to its last layer, and the walks tile the depth._

We verify this directly: four placements (uniform, shifted, front-loaded, random) give identical execution counts, latencies within 11%, and bit-exact output. So when demand is uniform, uniform placement is already optimal, and the DP solution attains the same optimum cost. Placement matters only when demand is not uniform.

**Proposition 3 (DP benefit under non-uniform demand).** _When only a subset S of layers must be reconstructed, exact DP placement reaches zero replay once the budget k = |S|, by placing anchors at the layers in S._

Interleaved sliding-window attention produces this kind of demand. In Gemma-3, one layer in six uses global attention and the rest use local windows whose KV lives entirely inside the window and is never part of eviction-driven reconstruction; the config marks the global layers as {5, 11, 17, 23, 29}. The needed set is therefore the global layers. Figure 3 applies this controlled transplant to Qwen2.5-0.5B, SmolLM2-135M, and Qwen3-0.6B. At matched budget, DP placement uses fewer executions than uniform and reaches zero replay once the budget covers the needed set. Predicted and measured execution counts agree on all 24 comparisons (4 budgets × uniform/DP × 3 models). At _k_ = |_S_| = 4 on Qwen2.5-0.5B, for example, uniform placement still needs 20 layer executions where DP needs none, a measured 35.5× cascade-latency reduction. Interleaved architectures are therefore both where residual-only _s_ = 1 reconstruction fails (§5) and where placement reduces replay the most.

**Figure 3: Anchor placement under Gemma-3-style demand**, transplanted to three models at matched budgets. Top: layer executions, labelled with uniform−DP. Bottom: cascade latency (ms), labelled with the uniform/DP ratio. Shading marks _k_ ≥ |_S_|.

The controlled transplant in Figure 3 is complemented by a direct native Gemma-3 placement check. For Gemma-3-1B, the global-demand set is _S_<sub>1_B_</sub> = {5, 11, 17, 23}. With budget _k_ = 4, evenly spaced uniform anchors {0, 6, 13, 19} require 18 predicted and measured layer executions, with a median cascade latency of 60.64 ms. Exact DP places anchors at {5, 11, 17, 23}, reducing the predicted and measured execution count to zero and the median latency to 5.52 ms. For Gemma-3-4B, _S_<sub>4_B_</sub> = {5, 11, 17, 23, 29}; uniform placement requires 19 executions and 70.59 ms, whereas native DP places anchors at the five global layers and requires zero replay with a median latency of 7.41 ms. All four native placement settings reproduce K/V and continuation outputs exactly. Thus, Figure 3 isolates the placement optimizer on controlled dense transplants, while these measurements verify the same placement rule inside the native interleaved Gemma-3 cache.

## 5. Experiments

### 5.1. Experimental Setup and Protocol Coverage

Table 3 covers 12 checkpoints and nine evaluation protocols. Of the 108 model–protocol combinations, 94 provide validated results. One direct-reuse control is inapplicable because Qwen3-0.6B anchors every layer at _s_<sup>_⋆_</sup> = 1. Four evaluations require contexts beyond SmolLM2’s limit: capacity, serving, long-context timing, and endpoint repetitions. The remaining nine combinations, all for Qwen2.5-32B, exceed the available memory of the 32 GB Ascend device. Qwen2.5-32B is evaluated separately on an A100 80 GB for a scale audit. The Gemma evaluation includes 18 short-context measurements, 14 long-context/residency measurements, and 20 serving and repeated measurements. Calibration and preliminary resource probes set protocol parameters and serviceable loads; performance means use the measurement runs.

**Table 3**

Coverage across 12 checkpoints: R=reconstruction; T=256–4096 timing; C=32k capacity; S=32k serving; L=8k–32k timing; D=downstream equivalence; A=cascade/naive control; N=direct-reuse control; E=endpoint repetitions. N/A-A/N/A-C: inapplicable by architecture/context; RC: exceeds device memory.

| model | Recon. | Timing | 32K capacity | 32K serving | Long context | Downstream | Cascade control | Reuse control | Repeats |
|---|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| Qwen2.5-32B | RC-HW | RC-HW | RC-HW | RC-HW | RC-HW | RC-HW | RC-HW | RC-HW | RC-HW |
| Qwen3-0.6B | OK | OK | OK | OK | OK | OK | OK | N/A-A | OK |
| Qwen3-1.7B | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| Qwen3-4B | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| Qwen3-8B | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| Llama-3.2-1B-Instruct | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| Llama-3.1-8B-Instruct | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| Gemma-3-1B | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| Gemma-3-4B | OK | OK | OK | OK | OK | OK | OK | OK | OK |
| SmolLM2-135M | OK | OK | N/A-C | N/A-C | N/A-C | OK | OK | OK | N/A-C |
| Mistral-7B-v0.3 | OK | OK | OK | OK | OK | OK | OK | OK | OK |

### 5.2. Datasets and Evaluation Inputs

This is a model- and benchmark-based study; no new human participants or private corpus is collected. The evaluation inputs are fixed before measurement and fall into three groups. The model checkpoint corpus contains twelve public checkpoints from six families: nine global-attention checkpoints (Qwen2.5-0.5B, Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen3-8B, Llama-3.2-1B-Instruct, Llama-3.1-8B-Instruct, SmolLM2-135M, and Mistral-7B-v0.3), two native interleaved Gemma-3 checkpoints (1B and 4B), and Qwen2.5-32B for the scale audit. The common nine-model panel supplies the reconstruction, timing, capacity, serving, repeatability, and downstream protocols; Gemma-3 supplies native sliding-window validation; Qwen2.5-32B is used only for the separately identified A100 scale audit. All evaluations use fixed public checkpoint revisions and fixed configuration settings; no checkpoint or runtime component is selected after observing a method’s output.

The downstream inputs are public benchmark examples. The cross-model equivalence protocol fixes 49 traces per checkpoint across HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande, LAMBADA, and WikiText long-generation traces. This gives 9 × 49 = 441 fixed traces: 72 traces for each of the six standard benchmarks and nine WikiText traces. The representative full-cache quality table uses the same six standard benchmarks in zero-shot mode on Qwen2.5-0.5B. The additional single-model audit contains 1765 benchmark examples and 121 32-step greedy generations; these are evaluation inputs, not training data.

The external cache-method comparison uses the public LongBench collection on Qwen3-1.7B: English passage retrieval, Qasper, and HotpotQA, with 180 fixed formal examples per task and full prompts retained. Retrieval prompts fit within 16k tokens; the formal Qasper and HotpotQA inputs span 2,087–20,210 and 1,910–17,652 tokens. A separate WikiText panel uses 16 fixed targets at both 4k and 16k prefixes with 32 teacher-forced steps. All benchmark scores use the official task scorers; no example is selected after observing a method’s output.

**Table 4**

State the checkpoint must carry for exact reconstruction. “By construction” cells are not measured.

| attention | position encoding | checkpoint | status |
|---|---|---|---|
| global | RoPE | _h_ | verified (Table 5) |
| interleaved sliding-window | dual-base RoPE | (_h_, _p_) | verified, Gemma-3 |
| any | NoPE (Kazemnejad et al., 2023) | _h_ | by construction |
| any | learned absolute | _h_ | by construction |
| any | ALiBi (Press et al., 2022) | _h_ | by construction |
| cross-attention | any | — | out of scope |

_Cross-model validation protocol._ We use fixed public revisions of the nine global-attention checkpoints and a common runtime configuration; Table 3 summarizes measured results and architecture, context, and memory limits. We run the nine-model panel in bf16 with Hugging Face SDPA on the same 1× Ascend 910B4 32 GB NPU. The short-context sweep uses _N_ ∈ {256, 512, 1024, 2048, 4096} and the de-duplicated spacing set {1, 2, 4, 8, _s_<sup>_⋆_</sup>, _L_}. Its 45 independent model–context runs contain 245 operating-point rows. Every latency is the median of five synchronized repetitions after one warmup; anchors and reference KV come from the same cache-producing prefill, and K/V, continuation logits, and greedy continuation tokens are checked bitwise.

The long-context experiments use a separate measurement implementation at _N_ ∈ {8192, 16384, 32768} and _s_ ∈ {_s_<sup>_⋆_</sup>, 8, _L_}: eight applicable models, 24 runs in fresh processes, and 72 rows. SmolLM2 is N/A–CONTEXT because its 8192-token limit cannot hold the required continuation. Both the short- and long-context protocols disable autograd. The short-context protocol completes its exactness checks before timing; the long-context protocol moves reference K/V and logits to host memory and releases their device copies before replay. Setup and reference transfer are excluded from replay timing. Because the two protocols differ in measurement implementation and tensor lifetime, we report their process-level memory peaks separately (Table 7). The capacity protocol likewise covers all eight applicable models under full KV and _s_ ∈ {_s_<sup>_⋆_</sup>, 8, _L_}, yielding 32 measured points. Each model–context or capacity configuration is measured in a separate process. Reported results pass independent checks of parameter settings, measurement completeness, and reconstruction exactness.

### 5.3. Bit-Exact Reconstruction

_Position encoding × attention completeness._ Reconstruction from a residual anchor is exact for global attention with RoPE because the projection and rotation are deterministic. Sliding-window layers break the residual-only recipe twice: they rotate with their own base (_θ_ = 10<sup>4</sup> locally vs. 10<sup>6</sup> globally in Gemma-3), and the position index their rotation consumed is not recoverable from the residual once the window rolls. Qasim et al. (2026b) characterize this boundary on Gemma-3: key reconstruction from the residual alone is inexact on the 29 of 34 windowed layers (values stay exact), and they identify the local position index as the missing piece. We implement and verify that augmentation: extending the checkpoint from _h_ to (_h_, _p_), which adds four extra bytes per token (< 0.1%), and re-rotating with the layer’s own base at index _p_ at reconstruction. On Gemma-3 (1B and 4B; on 4B, 29 of 34 layers windowed) this is bit-exact at every windowed and global layer, at sequence lengths past the window (_T_ = 1498 vs. window 1024; Table 5), including with the rolled cache layout, where every sliding layer retains only its last _W_ in-window tokens and their _K_∕_V_ are rebuilt from (_h_, _p_) alone. This recovers the residual-recompute option that Graef and Wasielewski (2025) list as RoPE-incompatible. Table 4 scopes the claim: the two RoPE cells are measured; the remaining cells follow from where position enters the computation. NoPE and learned absolute embeddings leave _K_∕_V_ projections position-free or fold position into _h_ itself, and ALiBi biases attention scores rather than _K_. We have not measured these cases, and encoder–decoder cross-attention is out of scope.

Fused attention kernels reorder floating-point operations, so a bit-exactness claim must be re-checked per backend. Table 5 reports max |Δ_K_| = max |Δ_V_| = 0 across CPU, CUDA, and Ascend NPU, six architecture families including GQA, the Qwen3 _k_-norm path, and Gemma-3’s interleaved sliding-window attention, at scales from 135M to 32B, in both fp32 and bf16. The 8B model on the NPU stays exact across a cumulative 630 layer executions (each of its 36 layers verified independently from the anchor); the 64-layer 32B model on the A100 reconstructs every layer to the bit. Bit-exactness in bf16 depends on one invariant. Because eviction is a contiguous prefix (§6), replay reproduces the original forward over that prefix with the _same_ chunk boundaries and the same kernel, so every floating-point reduction is issued in the same order and the projected _K_∕_V_ are identical bit for bit. Our downstream control confirms the dependence: re-chunking the same computation (full vs. prefix+continuation) changes the reduction order and shifts logits by up to 1.25, whereas reconstruction keeps the order and leaves them unchanged.

**Table 5**

Bit-exact reconstruction across backends, architectures, and precisions. Gen. match: exact tokens over 30 steps.

| model | backend | dtype | max \|Δ_K_\| | max \|Δ_V_\| | gen. match |
|---|---|---|---|---|---|
| SmolLM2-135M | CPU / CUDA | fp32 | 0 | 0 | 30/30 |
| Qwen2.5-0.5B (GQA) | CUDA | fp32/bf16 | 0 | 0 | 30/30 |
| Qwen3-0.6B (_k_-norm) | CUDA | bf16 | 0 | 0 | 30/30 |
| Qwen3-8B | Ascend 910B4 | bf16 | 0 | 0 | 30/30 |
| Qwen3-1.7B / 4B | Ascend 910B4 | bf16 | 0 | 0 | 30/30 |
| Llama-3.2-1B / Llama-3.1-8B | Ascend 910B4 | bf16 | 0 | 0 | 30/30 |
| Qwen2.5-32B (GQA, 64 layers) | A100 80GB | bf16 | 0 | 0 | 30/30 |
| Gemma-3-1B / 4B (interleaved SWA) | Ascend 910B4 | bf16 | 0 | 0 | 30/30 |
| Mistral-7B-v0.3 | Ascend 910B4 | bf16 | 0 | 0 | 30/30 |

**Table 6**

Reconstruction and downstream equivalence across nine models. A: cascade/naive control (exact); B: direct residual reuse (expected nonzero error).

| model | exact K/V layers | exact logits | exact tokens | exact A | triggered B | exact traces |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 24/24 | 30/30 | 30/30 | 4/4 | 4/4 | 49/49 |
| Qwen3-0.6B | 28/28 | 30/30 | 30/30 | 4/4 | 2/2 + 2 N/A–Arch | 49/49 |
| Qwen3-1.7B | 28/28 | 30/30 | 30/30 | 4/4 | 4/4 | 49/49 |
| Qwen3-4B | 36/36 | 30/30 | 30/30 | 4/4 | 4/4 | 49/49 |
| Qwen3-8B | 36/36 | 30/30 | 30/30 | 4/4 | 4/4 | 49/49 |
| Llama-3.2-1B-Instruct | 16/16 | 30/30 | 30/30 | 4/4 | 4/4 | 49/49 |
| Llama-3.1-8B-Instruct | 32/32 | 30/30 | 30/30 | 4/4 | 4/4 | 49/49 |
| SmolLM2-135M | 30/30 | 30/30 | 30/30 | 4/4 | 4/4 | 49/49 |
| Mistral-7B-v0.3 | 32/32 | 30/30 | 30/30 | 4/4 | 4/4 | 49/49 |

Table 5 covers architectures and backends. For Mistral-7B-v0.3, its zero K/V maxima hold on all 32∕32 layers, and its 30∕30 generation match means exact continuation logits and greedy tokens under bf16 SDPA on Ascend 910B4. The nine-model reconstruction protocol adds a balanced same-stack check: nine reconstruction runs in fresh processes verify 262 layerwise K/V reconstructions, 270 full-logit comparisons, and 270 token continuations exactly. Table 6 places the independently verified reconstruction counts alongside the separate control and downstream protocols for each checkpoint. Each protocol keeps its own column, so no steps, control arms, or downstream traces are pooled.

A paired control matrix then runs each of nine models at _N_ ∈ {256, 4096} and both _s_<sup>_⋆_</sup> and _L_, for 18 independent runs and 36 arm rows. Control A checks cascade replay against the exact naive-replay reference; Control B requires direct residual reuse without replay to trigger a nonzero-error negative control. Table 6 reports the outcomes separately for applicable and inapplicable settings. Control A is exact in all 36∕36 rows; Control B triggers in all 34∕34 applicable rows, while Qwen3-0.6B’s two _s_<sup>_⋆_</sup> = 1 rows are N/A–ARCH because every layer is anchored.

### 5.4. Replay Efficiency and Anchor Placement

Figure 4 compares cascade with independent per-layer replay. Naive per-layer replay climbs to 522 ms at _s_ = _L_ while cascade replay stays near-flat around 40–53 ms, 9.8× faster, and both remain bit-exact. We report speedup as naive-replay latency divided by cascade-replay latency. The matched nine-model 4k controls reproduce the same depth-amplified gap: _s_ = _L_ yields 7.17×–16.25× speedup (median 11.84×), whereas _s_ = _s_<sup>_⋆_</sup> stays near unity (median 1.41×). Cascade and naive replay are exact in all 36∕36 rows. All latencies here and below are medians of 5 device-synchronized repetitions after warmup.

The measured points in Figure 6 define deployment choices. A memory-constrained deployment may use the first storage-saving point _s_<sup>_⋆_</sup>; a latency-sensitive deployment may choose a shallower spacing, while a capacity-oriented deployment may accept the replay cost of a deeper spacing. For non-uniform demand, the scalar spacing is replaced by the anchor set selected by the exact placement procedure.

**Figure 4: Cascade versus naive reconstruction.** (a) Qwen2.5-0.5B on CUDA at _N_ = 512; dashed line: re-prefill. (b) Speedup on Ascend 910B4 at _N_ = 4096.

**Table 7**

Peak allocated memory (GiB). Short- and long-context columns come from different protocols; context lengths as in Fig. 5.

| model / peak GiB | 256 | 512 | 1k | 2k | 4k | 8k | 16k | 32k |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 0.97 | 1.00 | 1.06 | 1.12 | 1.31 | 1.36 | 1.80 | 2.69 |
| Qwen3-0.6B | 1.25 | 1.38 | 1.63 | 2.14 | 3.14 | 2.64 | 4.11 | 7.06 |
| Qwen3-1.7B | 3.36 | 3.50 | 3.78 | 4.34 | 5.45 | 4.90 | 6.59 | 9.97 |
| Qwen3-4B | 7.70 | 7.89 | 8.27 | 9.03 | 10.54 | 9.89 | 12.28 | 17.07 |
| Qwen3-8B | 15.49 | 15.71 | 16.14 | 17.00 | 18.72 | 17.89 | 20.51 | 25.77 |
| Llama-3.2-1B-Instruct | 2.37 | 2.42 | 2.52 | 2.71 | 3.10 | 3.18 | 4.06 | 5.81 |
| Llama-3.1-8B-Instruct | 15.17 | 15.36 | 15.75 | 16.52 | 18.05 | 17.49 | 20.03 | 25.10 |
| SmolLM2-135M | 0.30 | 0.33 | 0.40 | 0.52 | 0.76 | N/A–C | N/A–C | N/A–C |
| Mistral-7B-v0.3 | 13.71 | 13.90 | 14.29 | 15.06 | 16.59 | 16.04 | 18.57 | 23.64 |

### 5.5. Capacity and Session Switching

We now test the predicted memory savings against measured out-of-memory (OOM) boundaries. The setting is multi-session serving: many long-context sessions resident on the accelerator, one active at a time. Inactive sessions are evicted down to their anchors; reactivating one cascades the replay above to rebuild its full cache. We prefill real 32k-token sessions one at a time until the device throws out-of-memory, recording two numbers per configuration: _resident_, the session count at the OOM boundary, and _usable_, the largest count at which the last session can still be reactivated in place, with reconstructed KV bit-identical to a retained ground truth and four greedy continuation steps reproducing the full-cache logits exactly. Every reactivation that fit in memory met both conditions (Δ_K_ = Δlogits = 0).

The primary capacity evidence is the controlled nine-model panel on one Ascend software and hardware stack. Eight global-attention checkpoints support a 32k context with the required continuation and contribute 8 × 4 = 32 measured policy points; SmolLM2 is explicitly N/A–CONTEXT. Figure 7 reports the absolute resident and usable counts in each cell together with the multiplier relative to the corresponding full-KV boundary. At _s_ = _s_<sup>_⋆_</sup>, usable capacity ranges from resource-censored to 2.25× full KV, and two models tie the baseline. At _s_ = 8, the range is 1.00×–12.67×; at _s_ = _L_, every applicable checkpoint improves, by 5.78×–54.0×. Resource-censored points remain marked as such.

**Figure 5: Replay/re-prefill latency across nine models.** Solid (256–4k) and dashed (8k–32k) segments come from different protocols. At nominal 32k, Qwen2.5 and Mistral use 32764 prompt tokens.

Operational serving break-even also depends on active-slot materialization during prefill or reactivation. The capacity multiplier appears consistently at deep anchors, which cascade replay makes affordable. The _s_ = _L_ endpoint stores one _d_-vector per evicted token, matching the single-vector residual budget of KV-Direct (Table 1). Beyond that endpoint, the spectrum adds the measured interior, which trades some of that capacity for lower replay work.

#### 5.5.1. Serving under Session Switching

To test whether resident sessions can be served, we run a session-switching trace: _N_ long-context sessions served round-robin, each activation continuing the same prefix by 32 greedy tokens before yielding. Every continuation is compared token-by-token, and its final-step logits are compared to a never-evicted ground truth. Two policies face the identical load: full KV (LRU evict and re-prefill beyond its measured usable cap) and anchors (device-only). TTFT is reactivation plus the first decode step; all decoding is greedy.

For Qwen2.5, the serving prefix is _C_ = 32,736 tokens, and the session load uses a capacity calibration at the same length. Its _C_ = 32,768 capacity measurement in Fig. 7 is reported separately.

Table 8 is the complete modelwise serving evidence: all eight context-applicable checkpoints are visible under full KV, _s_ = _s_<sup>_⋆_</sup>, _s_ = 8, and _s_ = _L_, while SmolLM2 remains explicitly N/A–CONTEXT. In separate capacity-pressure tests, Qwen3-1.7B, Qwen3-4B, and Llama-3.2-1B complete their full-KV _F_+1 points at _N_ = 5, 3, 21, respectively, by miss-triggered re-prefill; all 58 scheduled visits (1,856 generated tokens) and final logits are exact. Llama-3.1-8B at _F_+1 = 2 instead completes one exact visit (32∕32 tokens and final logits) before the trace is truncated, so that point supports only a bit-exact partial trace. It is the only truncation among the capacity-pressure runs, and all 45,600 observed tokens are exact. The nine-model matrix remains the primary serving evidence.

To test whether the timing conclusions depend on one endpoint observation, we repeat the _s_ = _s_<sup>_⋆_</sup> and _s_ = _L_ spacing endpoints at fixed session loads across the applicable global-attention models. The experiment contains 45 performance measurements in independent processes across 15 eligible model–endpoint groups, plus one Qwen3-8B resource-censored group. Table 9 reports complete groups; the censored group is displayed as RC. The table distinguishes measured full-KV capacity _F_, usable anchor capacity _U_, and the actual repetition load _N_. Some repetitions use _N_ < _U_: for Qwen3-1.7B at _s_ = _L_, for example, _N_ = 5 although _U_ = 130 and the two-round serving row uses _N_ = 130. These repetitions assess stability at their stated loads; the two-round serving rows use their own loads.

For Qwen2.5-0.5B, Qwen3-1.7B, Qwen3-4B, Qwen3-8B, Llama-3.2-1B-Instruct, and Llama-3.1-8B-Instruct, the largest three-repeat range across the eligible endpoint groups is 0.59% of the median for TTFT and 4.24% for throughput. The four endpoint groups for Qwen3-0.6B and Mistral have mean TTFT/throughput of 0.297 s/14.269 token/s and 2.053 s/3.462 token/s for Qwen3-0.6B at _s_<sup>_⋆_</sup>∕_L_, and 4.810 s/3.803 token/s and 6.807 s/2.927 token/s for Mistral. Qwen3-8B’s _s_<sup>_⋆_</sup> group remains resource-censored and contributes no timing aggregate.

**Figure 6: Measured 4k storage–replay frontier across nine models on Ascend.** Dashed lines mark full-KV storage and one re-prefill; stars mark _s_<sup>_⋆_</sup>, crosses _s_ = _L_. Timing covers reconstruction only.

#### 5.5.2. Evaluation across Nine Global-Attention Models

We evaluate Qwen2.5-0.5B; Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, and Qwen3-8B; Llama-3.2-1B-Instruct and Llama-3.1-8B-Instruct; SmolLM2-135M; and Mistral-7B-v0.3 under the same global-attention evaluation protocols.

**Figure 7: Session capacity at 32k on Ascend.** Cells give session counts and multipliers over the matching full-KV capacity (resident left, usable right). Qwen3-8B at _s_ = _s_<sup>_⋆_</sup> is resource-censored.

Nine independent reconstruction runs and 45 model–context timing runs verify all 262 layer checks, 270 full-logit comparisons, 270 token continuations, and 245 timing rows exactly. Separate control and downstream protocols add 18 independent control runs (36 cascade rows) and 9 × 49 = 441 exact downstream traces. The long-context protocol contributes 24 independent runs and 72 timing rows. SmolLM2 cannot satisfy the 8192+4 token requirement and is therefore N/A–CONTEXT; Qwen3-0.6B’s direct-reuse negative control at _s_<sup>_⋆_</sup> = 1 is N/A–ARCH because there is no non-anchor layer.

The eight context-applicable checkpoints each contribute four capacity and four two-round session-switching measurements. Seven checkpoints complete all 28 serving measurements without OOM; Qwen3-8B contributes four additional measurements, including the resource-censored _s_<sup>_⋆_</sup> point. Endpoint repeatability is measured in three fresh processes for each eligible model–endpoint group, yielding 45 successful repetitions across 15 groups and one explicitly resource-censored group. Performance summaries use complete attempts. Figure 7 and Tables 8, 9, and 6 report these distinct measurements without pooling protocols or counting the same setting twice.

#### 5.5.3. Native Gemma-3 Serviceable Serving

The interleaved Gemma-3 cache requires a separate operational calibration. Its inactive state retains every sliding-window layer’s live window, the absolute position vector and cursor, and residual anchors only for reconstructing the full-history global layers. Consequently, the dense-equivalent _s_<sup>_⋆_</sup> in Fig. 2 is not the native resident break-even. At the requested 32k point, the native resident rule gives _s_<sup>_⋆_</sup><sub>nat</sub> = 26 for Gemma-3-1B and 12 for Gemma-3-4B. For 1B, this is _s_<sup>_⋆_</sup><sub>nat</sub> = _L_ = 26 because 22 local-window layers remain resident and only four global layers are replaced by residual anchors. The threshold uses the same byte comparison as the dense audit, but only the global full-history KV is replaced. The native sliding-window KV and position state are retained by both alternatives and therefore cancel in the strict comparison. For Gemma-3-1B, _G_ = 4, _d_ = 1152, _nkv_ = 1, _d_ head = 256, and bf16 gives 4 × (2 ⋅ 1 ⋅ 256 ⋅ 2) = 4096 bytes per token of global KV, while one residual anchor costs 1152 ⋅ 2 = 2304 bytes. At _s_ = 13, two anchors cost 4608 bytes and only tie or exceed the global KV budget; at _s_ = 26, one anchor costs 2304 bytes, so _s_<sup>_⋆_</sup><sub>nat</sub> = 26 = _L_. For Gemma-3-4B, _G_ = 5, _d_ = 2560, _nkv_ = 4, and _d_ head = 256, so global KV costs 5 × (2 ⋅ 4 ⋅ 256 ⋅ 2) = 20480 bytes per token and one residual anchor costs 2560 ⋅ 2 = 5120 bytes. Four anchors at _s_ = 11 tie this budget, whereas three anchors at _s_ = 12 cost 15360 bytes; hence _s_<sup>_⋆_</sup><sub>nat</sub> = 12. These native thresholds are uniform-spacing storage thresholds and are distinct from the DP budget, which places anchors on the global demand layers. The native placement check above uses _k_ = 4 for 1B and _k_ = 5 for 4B, placing anchors at the global demand layers and achieving zero replay with bit-exact K/V and continuation outputs. Tables 10 and 11(a,b) retain uniform-spacing policies for their resident and capacity-bound measurements. Panel (c) adds a separate fixed-budget explicit-anchor service trace: at the same _k_, uniform and DP retain the same cold-state bytes, while DP reduces reactivation work. The trace uses two cold states, two rounds, and four visits per arm. The same panel also reports representative reactivation times against full KV and two targeted explicit-anchor capacity boundaries.

The native long-context and residency evaluation comprises six long-context and eight resident-capacity experiments. All 14 measurements pass the numerical and cache-state validation checks. The long-context measurements use four continuation steps; multi-session serviceability is evaluated separately below with 32 steps per visit.

For all 18 model–context–spacing settings in Table 10, global-layer K/V, prompt logits, and each of the four continuation logits and tokens are bit-exact.

Table 11, panel (a), joins each measured resident bound to the corresponding calibrated serviceable working point. _R_ res is the last resident count before an observed _R_ res+1 OOM, verified by one active-slot restore and four exact decode steps. Serviceability calibration starts from this fixed count and the ⌊0.90 _R_ res⌋ candidate. A candidate becomes _U_ svc only after a fresh process builds all inactive states, restores one native interleaved cache, and completes 32 greedy decode steps with every token and full-logit comparison exact. All eight calibration runs passed; their timing sets the operating points and is omitted from performance means. Panel (a) reports the eight two-round serving traces at those fixed operating points; panel (b) summarizes fresh-process repetition groups at each spacing endpoint. The equivalent 1B _s_<sup>_⋆_</sup><sub>nat</sub> and _s_ = _L_ groups are pooled over six processes, while the distinct 4B endpoints retain three processes each. Serving-trace p50 values and the mean/SD of repeated p50 values remain distinct statistics.

**Table 8**

Session-switching performance: two rounds of 32 generated tokens per visit. Throughput includes reactivation and reconstruction, so it is not steady-state decode throughput. Qwen3-8B at _s_ = _s_<sup>_⋆_</sup> is resource-censored.

| model | policy | _N_ | TTFT p50 (ms) | TTFT p99 (ms) | 32-token service tok/s |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | full KV | 66 | 48.9 | 73.1 | 23.6489 |
| | _s_ = _s_<sup>_⋆_</sup> = 4 | 80 | 990.9 | 997.0 | 13.7504 |
| | _s_ = 8 | 161 | 1137.6 | 1147.1 | 12.9320 |
| | _s_ = _L_ | 484 | 1239.7 | 1250.3 | 12.2923 |
| Qwen3-0.6B | full KV | 6 | 104.5 | 144.6 | 16.0851 |
| | _s_ = _s_<sup>_⋆_</sup> = 1 | 10 | 297.1 | 350.6 | 14.1546 |
| | _s_ = 8 | 76 | 1859.2 | 1881.1 | 8.5114 |
| | _s_ = _L_ | 324 | 2053.3 | 2076.7 | 3.4381 |
| Qwen3-1.7B | full KV | 4 | 93.3 | 168.7 | 15.7532 |
| | _s_ = _s_<sup>_⋆_</sup> = 2 | 9 | 1482.8 | 1529.8 | 9.2494 |
| | _s_ = 8 | 31 | 2282.5 | 2301.4 | 7.5832 |
| | _s_ = _L_ | 130 | 2525.3 | 2544.2 | 7.1683 |
| Qwen3-4B | full KV | 2 | 135.5 | 248.9 | 8.0434 |
| | _s_ = _s_<sup>_⋆_</sup> = 2 | 3 | 3216.3 | 3254.5 | 4.5502 |
| | _s_ = 8 | 12 | 5185.2 | 5215.6 | 3.5570 |
| | _s_ = _L_ | 54 | 5788.5 | 5808.2 | 3.3373 |
| Qwen3-8B | full KV | 1 | 150 | – | 7.46 |
| | _s_ = _s_<sup>_⋆_</sup> = 3 | RC | RC | – | RC |
| | _s_ = 8 | 1 | 6310 | – | 3.06 |
| | _s_ = _L_ | 8 | 7060 | – | 2.86 |
| Llama-3.2-1B-Instruct | full KV | 20 | 39.3 | 47.8 | 34.1448 |
| | _s_ = _s_<sup>_⋆_</sup> = 3 | 29 | 1223.6 | 1228.9 | 15.1582 |
| | _s_ = 8 | 89 | 1661.3 | 1678.1 | 12.5515 |
| | _s_ = _L_ | 180 | 1773.0 | 1785.5 | 11.9587 |
| Llama-3.1-8B-Instruct | full KV | 1 | 130.6 | 187.4 | 8.2901 |
| | _s_ = _s_<sup>_⋆_</sup> = 3 | 1 | 4439.2 | 4473.1 | 3.9304 |
| | _s_ = 8 | 3 | 5774.1 | 5783.6 | 3.3788 |
| | _s_ = _L_ | 13 | 6332.7 | 6374.5 | 3.1905 |
| SmolLM2-135M | – | N/A-C | N/A-C | N/A-C | N/A-C |
| Mistral-7B-v0.3 | full KV | 2 | 130.1 | 176.2 | 8.4188 |
| | _s_ = _s_<sup>_⋆_</sup> = 3 | 2 | 4865.2 | 4865.9 | 3.7842 |
| | _s_ = 8 | 6 | 6214.4 | 6273.4 | 3.2516 |
| | _s_ = _L_ | 26 | 6763.6 | 6787.9 | 2.9304 |

**Table 9**

Repeated endpoint performance, three processes per group. _F_, _U_: full-KV and usable anchor capacity; _N_: tested load.

| model | policy | _F_ | _U_ | _N_ | reps | TTFT p50 ms | tok/s |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | _s_ = _s_<sup>_⋆_</sup> | 63 | 74 | 64 | 3/3 | 949.5 | 14.14 |
| | _s_ = _L_ | 63 | 364 | 64 | 3/3 | 1186.4 | 12.63 |
| Qwen3-0.6B | _s_ = _s_<sup>_⋆_</sup> = 1 | 6 | 10 | 10 | 3/3 | 297.1 | 14.269 |
| | _s_ = _L_ | 6 | 324 | 324 | 3/3 | 2053.3 | 3.462 |
| Qwen3-1.7B | _s_ = _s_<sup>_⋆_</sup> | 4 | 9 | 5 | 3/3 | 1463.5 | 9.45 |
| | _s_ = _L_ | 4 | 130 | 5 | 3/3 | 2511.3 | 7.20 |
| Qwen3-4B | _s_ = _s_<sup>_⋆_</sup> | 2 | 3 | 3 | 3/3 | 3213.3 | 4.54 |
| | _s_ = _L_ | 2 | 54 | 3 | 3/3 | 5789.4 | 3.33 |
| Qwen3-8B | _s_ = _s_<sup>_⋆_</sup> | 1 | 0 | RC | 0/3 | RC | RC |
| | _s_ = _L_ | 1 | 8 | 2 | 3/3 | 7058.4 | 2.86 |
| Llama-3.2-1B-Instruct | _s_ = _s_<sup>_⋆_</sup> | 20 | 29 | 21 | 3/3 | 1218.5 | 15.19 |
| | _s_ = _L_ | 20 | 180 | 21 | 3/3 | 1768.4 | 12.00 |
| Llama-3.1-8B-Instruct | _s_ = _s_<sup>_⋆_</sup> | 1 | 1 | 1 | 3/3 | 4448.5 | 3.92 |
| | _s_ = _L_ | 1 | 13 | 2 | 3/3 | 6359.8 | 3.18 |
| SmolLM2-135M | _s_ = _s_<sup>_⋆_</sup> | N/A-C | N/A-C | N/A-C | 0/0 | N/A-C | N/A-C |
| | _s_ = _L_ | N/A-C | N/A-C | N/A-C | 0/0 | N/A-C | N/A-C |
| Mistral-7B-v0.3 | _s_ = _s_<sup>_⋆_</sup> = 3 | 2 | 2 | 2 | 3/3 | 4810.0 | 3.803 |
| | _s_ = _L_ | 2 | 26 | 26 | 3/3 | 6807.0 | 2.927 |

**Table 10**

Native Gemma-3 long-context timing on Ascend 910B4. Replay cells give median ms and replay/prefill ratio; memory is peak allocated GiB. For 1B, _s_<sup>_⋆_</sup><sub>nat</sub> = _L_ = 26.

| model | requested / actual _N_ | prefill (ms) | _s_<sup>_⋆_</sup><sub>nat</sub> replay | _s_ = 8 replay | _s_ = _L_ replay | peak (GiB) |
|---|---|---|---|---|---|---|
| Gemma-3-1B | 8192∕8192 | 3093.298 | 2915.465 / 0.9425 | 2187.738 / 0.7073 | – | 2.258 |
| | 16384∕16384 | 6203.260 | 5893.023 / 0.9500 | 4474.127 / 0.7213 | – | 2.506 |
| | 32768∕32764 | 12501.857 | 11861.298 / 0.9488 | 9026.867 / 0.7220 | – | 2.999 |
| Gemma-3-4B | 8192∕8192 | 4127.417 | 3806.159 / 0.9222 | 2976.811 / 0.7212 | 3710.724 / 0.8990 | 9.291 |
| | 16384∕16384 | 8651.576 | 7476.372 / 0.8642 | 6083.218 / 0.7031 | 7710.674 / 0.8912 | 10.220 |
| | 32768∕32768 | 18712.117 | 16260.324 / 0.8690 | 12909.363 / 0.6899 | 16978.216 / 0.9073 | 12.074 |

Serving uses 32,736-token prefixes for 1B and 32,768-token prefixes for 4B. At load _U_ svc, two rounds contain 2 _U_ svc visits and 64 _U_ svc generated tokens; every token and corresponding full-logit comparison is exact. Each endpoint repetition has the same allocated and reserved memory peaks as its corresponding serving row.

Because Gemma-3-1B has _s_<sup>_⋆_</sup><sub>nat</sub> = _s_ = _L_ = 26, the table reports one canonical merged endpoint row, with the duplicate _s_ = _L_ repetitions included in the pooled endpoint statistics. Gemma-3-4B retains separate _s_<sup>_⋆_</sup><sub>nat</sub> = 12 and _s_ = _L_ = 34 rows because they are different policies.

The native result links storage capacity to reactivation work in §5.5. Relative to full KV, _U_ svc is 1.67× at the 1B native break-even and 1.25× at the 4B native break-even, while _s_ = 8 is still below full KV (0.46× and 0.79×). The 4B deepest endpoint reaches 67∕24 = 2.79×. This capacity comes with replay cost: anchor TTFT is 8.84–12.54 s for 1B versus 0.102 s for full KV, and 12.59–17.00 s for 4B versus 0.137 s. Native anchoring therefore extends serviceable capacity at a reactivation-latency cost. These ratios measure cache reactivation only; end-to-end serving acceleration would require a separate system measurement.

The targeted explicit-anchor capacity checks in panel (c) give the same boundary for uniform and DP at the same budget: 322 → 323 OOM for 1B _k_ = 1 and 31 → 32 OOM for 4B _k_ = 3. These points use the explicit-anchor capacity protocol and validate equal resident bytes.

Across calibration, serving, and repetitions, all 28∕28 independent runs pass (eight calibration, eight serving, and twelve repeated measurements), without OOM. The three stages contribute 256, 63,808, and 133,056 exact token comparisons, respectively, and the same number of full-logit comparisons; the maximum difference is zero. These measurements cover the two native Gemma-3 checkpoints. The explicit-anchor DP trace in panel (c) adds 20 arms and 80 exact visits (2,560 token and full-logit comparisons); it is a fixed two-session service trace reported separately from the capacity and endpoint summaries. Preliminary resource probes set protocol parameters and are omitted from performance averages.

**Table 11**

Native Gemma-3 capacity and serving on Ascend 910B4 at nominal 32k context. (a) Resident bound _R_ res and serviceable load _U_ svc; A/R: allocated/reserved memory. (b) TTFT p50 and service tok/s, mean ± SD over repeated processes (six for 1B, three for 4B). (c) Explicit-anchor uniform vs. DP at a 32,736-token prefix.

_(a) Resident bounds and calibrated serviceable operating points_

| model | arm | _s_ | state MiB | _R_ res → _U_ svc | TTFT p50 (ms) | 32-token service tok/s | Resident peak A/R (GiB) | Serving peak A/R (GiB) |
|---|---|---|---|---|---|---|---|---|
| Gemma-3-1B | _s_<sup>_⋆_</sup><sub>nat</sub> = _s_ = _L_ | 26 | 83.179 | 332→298 | 12541.500 | 2.0604 | 28.974 / 29.008 | 26.671 / 26.729 |
| | _s_ = 8 | 8 | 298.969 | 92→82 | 8835.433 | 2.7280 | 28.861 / 28.924 | 26.401 / 26.469 |
| Gemma-3-4B | _s_<sup>_⋆_</sup><sub>nat</sub> | 12 | 596.250 | 34→30 | 16124.455 | 1.6052 | 28.547 / 28.605 | 27.618 / 27.828 |
| | _s_ = 8 | 8 | 916.250 | 22→19 | 12585.676 | 1.9624 | 28.435 / 28.484 | 27.151 / 27.359 |
| | _s_ = _L_ | 34 | 276.250 | 75→67 | 17004.657 | 1.5377 | 28.984 / 29.064 | 28.351 / 28.463 |

_(b) Fresh-process endpoint repetitions (mean ± sample SD)_

| model | endpoint | _U_ svc | TTFT p50 (ms) | tok/s | CV TTFT / tok/s |
|---|---|---|---|---|---|
| Gemma-3-1B | _s_<sup>_⋆_</sup><sub>nat</sub> = _s_ = _L_ | 298 | 11924.739 ± 393.206 | 2.147055 ± 0.062031 | 3.297% / 2.889% |
| Gemma-3-4B | _s_<sup>_⋆_</sup><sub>nat</sub> | 30 | 15943.903 ± 275.429 | 1.620636 ± 0.028944 | 1.727% / 1.786% |
| | _s_ = _L_ | 67 | 17224.316 ± 199.584 | 1.512701 ± 0.014899 | 1.159% / 0.985% |

_(c) Representative Uniform–DP serviceability and targeted capacity_

| model | budget | policy | reactivation (s) | Uniform / DP speedup | capacity boundary last resident → first OOM |
|---|---|---|---|---|---|
| Gemma-3-1B | _k_ = 1 | DP (ours) | 14.63 | 1.14x | 322→323 |
| | _k_ = 1 | Uniform | 16.64 | – | 322→323 |
| Gemma-3-4B | _k_ = 3 | DP (ours) | 17.38 | 1.16x | 31→32 |
| | _k_ = 3 | Uniform | 20.09 | – | 31→32 |

### 5.6. Downstream Equivalence

Under the matched execution conditions of §4.3, bit-exact KV implies bit-exact continuation logits, which implies every logit-derived downstream metric is unchanged. We verify reconstruction and continuation on benchmark data: prefill with hidden states, evict all but the anchors, cascade reconstruct, then continue decoding from both the true and reconstructed caches. In the representative Qwen2.5-0.5B downstream evaluation, the reconstructed-cache continuation logits are bitwise identical to the true cache over 1765 examples spanning six tasks plus long-context generation (Δ = 0 throughout), and 121 greedy generation sequences of 32 steps each show zero token mismatch. As a control, changing only the forward chunking of the _same_ computation (full vs. prefix+continuation, a bf16 kernel effect) shifts logits by up to 1.25; against that noise floor, replacing the true cache with the reconstructed one shifts them by exactly zero.

The nine-model comparison evaluates 49 traces per checkpoint, using samples from seven tasks. All 441 traces reproduce K/V, logits, log-likelihoods, and greedy tokens exactly. Table 6 reports the results for each model separately from the more detailed single-model evaluation.

The evaluation includes 72 traces for each of HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande, and LAMBADA, plus 9 long-generation traces from WikiText. The 576 generated continuation tokens and every scored log-likelihood remain exact.

Because the outputs are identical, AnchorKV inherits the full-cache scores at every storage ratio; the 441 paired traces establish this equivalence across checkpoints. Table 12 reports the six-task full-cache quality baseline for one representative checkpoint from lm-evaluation-harness (Gao et al., 2023). For Qwen2.5-0.5B, the AnchorKV row at any _s_ is therefore identical to the displayed full-KV score, with storage scaled by ⌈_L_ ∕ _s_⌉ _ρ_ layer∕_L_ (or _ρ_ layer∕_s_ when _s_ ∣ _L_).

**Table 12**

Full-cache quality baseline for Qwen2.5-0.5B (bf16, zero-shot, lm-evaluation-harness). By the bit-exact equivalence above, AnchorKV yields these scores exactly.

| task | metric | value (stderr where shown) |
|---|---|---|
| HellaSwag (Zellers et al., 2019) | acc / acc_norm | 0.4053 / 0.5250 |
| PIQA (Bisk et al., 2020) | acc / acc_norm | 0.7018 / 0.7008 |
| ARC-Easy (Clark et al., 2018) | acc / acc_norm | 0.6540 / 0.5896 |
| ARC-Challenge (Clark et al., 2018) | acc / acc_norm | 0.3063 / 0.3328 |
| WinoGrande (Sakaguchi et al., 2020) | acc | 0.5691 ± 0.0139 |
| LAMBADA (Paperno et al., 2016) | acc / ppl | 0.4985 / 11.74 |

**Table 13**

Task quality on Qwen3-1.7B (0–100; 180 examples per task). Qasper and HotpotQA use token F1.

| Method | Retrieval (%) | Qasper F1 | HotpotQA F1 |
|---|---|---|---|
| **AnchorKV (ours)** | 94.44 | 22.88 | 39.60 |
| FullKV | 94.44 | 22.88 | 39.60 |
| KV-Direct | 94.44 | 22.88 | 39.60 |
| Window | 0.00 | 2.29 | 0.56 |
| StreamingLLM | 16.11 | 21.56 | 19.74 |
| H2O | 28.89 | 23.68 | 40.49 |
| TOVA | 91.67 | 19.81 | 27.92 |
| SnapKV | 94.44 | 24.62 | 42.05 |
| Ada-SnapKV | 95.00 | 23.88 | 39.01 |
| KIVI (2-bit) | 80.00 | 22.56 | 35.58 |
| KIVI (4-bit) | 95.00 | 23.58 | 41.71 |

### 5.7. External Cache-Method Comparison

_Methods and protocol._ We compare AnchorKV with KV-Direct (Qasim et al., 2026b), StreamingLLM (Xiao et al., 2024), H2O (Zhang et al., 2023), TOVA (Oren et al., 2024), SnapKV (Li et al., 2024), Ada-SnapKV (Feng et al., 2025), and KIVI (Z. Liu et al., 2024). The comparison contains eleven configurations. The exact settings are stated here rather than in the result tables: FullKV is the reference; KV-Direct stores one residual per token (_s_ = _L_); AnchorKV uses _s_ = 4; Window uses a 516-token recent window; StreamingLLM uses 4 sink tokens plus 512 recent tokens; H2O uses its 10%+10% setting; TOVA uses 512 tokens; SnapKV uses 2048 tokens; Ada-SnapKV uses 1024 tokens; and KIVI is evaluated at 2-bit and 4-bit precision. FullKV, KV-Direct, and AnchorKV are treated as lossless state-preserving methods under the tested execution conditions. Window, StreamingLLM, H2O, TOVA, SnapKV, Ada-SnapKV, and KIVI are treated as lossy or approximate baselines. The result tables list AnchorKV first, followed by the full-KV and KV-Direct exact references, and then the lossy or approximate baselines. All configurations run on Qwen3-1.7B in bf16 on the same Ascend 910B 32 GB device, using our common PyTorch implementation, with representative parameters taken from the method sources and fixed before evaluation.

We evaluate English passage retrieval, Qasper, and HotpotQA from LongBench (Bai et al., 2024), using the same 180 fixed formal examples per task for every configuration. Prompts are retained in full. Retrieval prompts fit within 16k tokens; the formal Qasper and HotpotQA inputs span 2,087–20,210 and 1,910–17,652 tokens, respectively. We use the official task scorers and maximum answer lengths: 32 tokens for retrieval and HotpotQA, and 128 for Qasper. For an _N_-token prompt, each method processes the first _N_−1 tokens, reduces its cache, and then processes the final prompt token before generating the answer. The full-KV reference uses the same partition, precision, and attention backend. Thus scored outputs read the processed cache; the question is already visible during cache selection, so this is a question-aware comparison.

AnchorKV and KV-Direct match full KV on all three task scores (Table 13). In both QA tasks, each also preserves the complete full-KV generated token sequence on all 180 examples. The lossy methods have task-dependent effects: SnapKV attains the highest F1 point estimates, while the recent-window control loses most retrieval and QA quality. A better scalar task score does not imply exact output preservation. For example, SnapKV’s HotpotQA improvement is 2.44 points, with a paired 95% interval of [0.09, 5.03] (Table 15); its Qasper interval includes zero. These intervals are individual and unadjusted, so they do not support a general superiority claim.

We separately measure output distortion on 16 fixed WikiText test targets (Merity et al., 2017), each evaluated with 4k and 16k prefixes and 32 teacher-forced continuation steps. Conditioning every method on the same tokens separates cache-induced logit changes from divergence in free generation. AnchorKV and KV-Direct have bit-identical full-vocabulary logits at both lengths. At 16k, the lossy methods’ argmax mismatch rates range from 3.52% for KIVI-4bit to 63.67% for the window control. Table 14 gives both lengths and _D_ KL(_P_ FullKV‖_P_ method). The paired targets are not independent across lengths, and this targeted distortion panel is not a whole-corpus perplexity evaluation.

**Table 14**

Same-prefix distortion on Qwen3-1.7B: 16 targets, 32 teacher-forced steps each. KL is FullKV‖method over the full vocabulary.

| Method | 4K argmax mismatch (%) | 16K argmax mismatch (%) | 4K mean KL | 16K mean KL | Bit-exact both lengths |
|---|---|---|---|---|---|
| **AnchorKV (ours)** | 0.00 | 0.00 | 0.00000 | 0.00000 | Yes |
| FullKV | 0.00 | 0.00 | 0.00000 | 0.00000 | Yes |
| KV-Direct | 0.00 | 0.00 | 0.00000 | 0.00000 | Yes |
| Window | 62.70 | 63.67 | 5.65263 | 5.77689 | No |
| StreamingLLM | 18.75 | 22.85 | 0.55649 | 0.58465 | No |
| H2O | 12.50 | 9.18 | 0.14132 | 0.10068 | No |
| TOVA | 16.99 | 20.12 | 0.38538 | 0.43696 | No |
| SnapKV | 6.45 | 11.52 | 0.03507 | 0.11724 | No |
| Ada-SnapKV | 9.57 | 14.26 | 0.10154 | 0.15789 | No |
| KIVI (2-bit) | 13.48 | 16.02 | 0.12689 | 0.14535 | No |
| KIVI (4-bit) | 1.56 | 3.52 | 0.00485 | 0.00601 | No |

**Table 15**

Paired QA F1 differences from full KV (pp) with unadjusted 95% bootstrap intervals.

| Method | Qasper Δ F1 | Qasper 95% CI | HotpotQA Δ F1 | HotpotQA 95% CI |
|---|---|---|---|---|
| **AnchorKV (ours)** | +0.00 | [0.00, 0.00] | +0.00 | [0.00, 0.00] |
| FullKV | +0.00 | [0.00, 0.00] | +0.00 | [0.00, 0.00] |
| KV-Direct | +0.00 | [0.00, 0.00] | +0.00 | [0.00, 0.00] |
| Window | −20.59 | [−26.64, −15.41] | −39.05 | [−45.38, −32.52] |
| StreamingLLM | −1.32 | [−5.72, 2.77] | −19.86 | [−25.67, −14.12] |
| H2O | +0.80 | [−1.81, 3.43] | +0.88 | [−2.85, 4.76] |
| TOVA | −3.07 | [−6.29, 0.25] | −11.68 | [−16.56, −6.93] |
| SnapKV | +1.74 | [−0.01, 3.83] | +2.44 | [0.09, 5.03] |
| Ada-SnapKV | +1.00 | [−1.08, 3.46] | −0.60 | [−3.78, 2.54] |
| KIVI (2-bit) | −0.33 | [−3.54, 2.84] | −4.03 | [−8.52, 0.22] |
| KIVI (4-bit) | +0.70 | [−1.04, 2.81] | +2.11 | [−0.60, 4.78] |

## 6. Limitations and Future Work

AnchorKV currently reconstructs contiguous evicted prefixes; non-contiguous eviction remains outside the present model. The practical benefit also depends on the deployment: deeper anchors reduce stored state at the cost of replay. External-method rankings use one model and question-aware compression. Serving measurements cover single-sequence model loops, not paged production serving. Future work should integrate anchor placement with paged production schedulers and fused replay kernels, and evaluate exactness and the memory–latency trade-off across broader workloads and backends.

## 7. Conclusion

AnchorKV makes lossless KV reconstruction an architecture-aware choice of what to retain and what to recompute. The storage break-even rule explains why retaining every layer’s residual can increase memory on grouped-query models and identifies anchor spacings that provide savings. Cascade replay avoids repeated segment execution, while dynamic programming adapts placement to non-uniform reconstruction demand. Across the evaluated configurations, reconstructed K/V and continuation outputs remain bit-exact, and suitable anchor spacings increase reactivatable session capacity at the cost of reactivation work. The external comparison separates exact output preservation from task-score changes under lossy cache reduction. For both global and interleaved attention, a deployment can therefore start from _s_<sup>_⋆_</sup>, the first storage-saving spacing computed from the model configuration, and move to deeper spacings when session capacity matters more than reactivation latency.

## CRediT authorship contribution statement

Hao Li: Writing – original draft, Validation, Methodology, Conceptualization. Jiashu Zhang: Writing – review & editing, Supervision, Funding acquisition. Kaleem Ullah Qasim: Validation, Data curation. Heying Zhang: Writing – review & editing, Funding acquisition.

## Declaration of competing interest

The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

## Data availability

The study uses public model checkpoints and public benchmark inputs. The model configurations and evaluation settings used for the reported results are specified in this article.

## Acknowledgements

The authors extend their appreciation to the National Natural Science Foundation of China under grants (No.: 62471411).

## References

- Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, 4895–4901. https://doi.org/10.18653/v1/2023.emnlp-main.298

- Bai, Y., Lv, X., Zhang, J., Lyu, H., Tang, J., Huang, Z., Du, Z., Liu, X., Zeng, A., Hou, L., Dong, Y., Tang, J., & Li, J. (2024). LongBench: A bilingual, multitask benchmark for long context understanding. _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, 3119–3137. https://doi.org/10.18653/v1/2024.acl-long.172

- Ben Allal, L., Lozhkov, A., Bakouch, E., Martín Blázquez, G., Penedo, G., Tunstall, L., Marafioti, A., Piqueres Lajarín, A., Kydlíček, H., Srivastav, V., Lochner, J., Fahlgren, C., Nguyen, X.-S., Burtenshaw, B., Fourrier, C., Zhao, H., Larcher, H., Morlon, M., Zakka, C., ... Wolf, T. (2025). SmolLM2: When Smol goes big – data-centric training of a fully open small language model. _Proceedings of the Second Conference on Language Modeling (COLM)_. https://openreview.net/forum?id=3JiCl2A14H

- Bisk, Y., Zellers, R., Le Bras, R., Gao, J., & Choi, Y. (2020). PIQA: Reasoning about physical commonsense in natural language. _Proceedings of the Thirty-Fourth AAAI Conference on Artificial Intelligence (AAAI)_, _34_, 7432–7439. https://doi.org/10.1609/aaai.v34i05.6239

- Brandon, W., Mishra, M., Nrusimha, A., Panda, R., & Ragan-Kelley, J. (2024). Reducing transformer key-value cache size with cross-layer attention. _Advances in Neural Information Processing Systems_, _37_, 86927–86957. https://doi.org/10.52202/079017-2758

- Cai, Z., Zhang, Y., Gao, B., Liu, Y., Li, Y., Liu, T., Lu, K., Xiong, W., Dong, Y., Hu, J., & Xiao, W. (2025). PyramidKV: Dynamic KV cache compression based on pyramidal information funneling. _Proceedings of the Second Conference on Language Modeling (COLM)_. https://openreview.net/forum?id=ayi7qezU87

- Chang, C.-C., Lin, W.-C., Lin, C.-Y., Chen, C.-Y., Hu, Y.-F., Wang, P.-S., Huang, N.-C., Ceze, L., Abdelfattah, M. S., & Wu, K.-C. (2025). Palu: KV-cache compression with low-rank projection. _International Conference on Learning Representations (ICLR)_. https://openreview.net/forum?id=LWMS4pk2vK

- Chevalier, A., Wettig, A., Ajith, A., & Chen, D. (2023). Adapting language models to compress contexts. _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_, 3829–3846. https://doi.org/10.18653/v1/2023.emnlp-main.232

- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). _Think you have solved question answering? Try ARC, the AI2 reasoning challenge_. arXiv. https://doi.org/10.48550/arXiv.1803.05457

- DeepSeek-AI. (2024). _DeepSeek-V2: A strong, economical, and efficient mixture-of-experts language model_. arXiv. https://doi.org/10.48550/arXiv.2405.04434

- Feng, Y., Lv, J., Cao, Y., Xie, X., & Zhou, S. K. (2025). Ada-KV: Optimizing KV cache eviction by adaptive budget allocation for efficient LLM inference. _Advances in Neural Information Processing Systems_, _38_. https://doi.org/10.52202/085713-3773

- Fourati, S., Jaafar, W., Baccar, N., Alfattani, S., & Langar, R. (2026). Foundation models for autonomous driving: A comprehensive survey. _Engineering Applications of Artificial Intelligence_, _176_, 114805. https://doi.org/10.1016/j.engappai.2026.114805

- Gao, L., Tow, J., Abbasi, B., Biderman, S., Black, S., DiPofi, A., Foster, C., Golding, L., Hsu, J., Le Noac’h, A., Li, H., McDonell, K., Muennighoff, N., Ociepa, C., Phang, J., Reynolds, L., Schoelkopf, H., Skowron, A., Sutawika, L., ... Zou, A. (2023). _A framework for few-shot language model evaluation_ (Version v0.4.0). Zenodo. https://doi.org/10.5281/zenodo.10256836

- Gemma Team. (2025). _Gemma 3 technical report_. arXiv. https://doi.org/10.48550/arXiv.2503.19786

- Graef, N., & Wasielewski, A. (2025). _Slim Attention: Cut your context memory in half without loss – K-cache is all you need for MHA_. arXiv. https://doi.org/10.48550/arXiv.2503.05840

- Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Vaughan, A., Yang, A., Fan, A., Goyal, A., Hartshorn, A., Yang, A., Mitra, A., Sravankumar, A., Korenev, A., Hinsvark, A., ... Ma, Z. (2024). _The Llama 3 herd of models_. arXiv. https://doi.org/10.48550/arXiv.2407.21783

- Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., & Gholami, A. (2024). KVQuant: Towards 10 million context length LLM inference with KV cache quantization. _Advances in Neural Information Processing Systems_, _37_, 1270–1303. https://doi.org/10.52202/079017-0040

- Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., de las Casas, D., Bressand, F., Lengyel, G., Lample, G., Saulnier, L., Renard Lavaud, L., Lachaux, M.-A., Stock, P., Le Scao, T., Lavril, T., Wang, T., Lacroix, T., & El Sayed, W. (2023). _Mistral 7B_. arXiv. https://doi.org/10.48550/arXiv.2310.06825

- Jiang, C., Gao, L., Zarch, H. E., & Annavaram, M. (2025). KVPR: Efficient LLM inference with I/O-aware KV cache partial recomputation. _Findings of the Association for Computational Linguistics: ACL 2025_, 19474–19488. https://doi.org/10.18653/v1/2025.findings-acl.997

- Kazemnejad, A., Padhi, I., Natesan Ramamurthy, K., Das, P., & Reddy, S. (2023). The impact of positional encoding on length generalization in transformers. _Advances in Neural Information Processing Systems_, _36_, 24892–24928. https://doi.org/10.52202/075280-1082

- Lee, S., Kim, H., Hwang, S., Heo, G., Noh, M., & Huh, J. (2025). Throughput-oriented LLM inference via KV-activation hybrid caching with a single GPU. _Proceedings of the 43rd IEEE International Conference on Computer Design (ICCD)_, 269–276. https://doi.org/10.1109/ICCD65941.2025.00045

- Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T., Lewis, P., & Chen, D. (2024). SnapKV: LLM knows what you are looking for before generation. _Advances in Neural Information Processing Systems_, _37_, 22947–22970. https://doi.org/10.52202/079017-0722

- Liu, A., Liu, J., Pan, Z., He, Y., Haffari, G., & Zhuang, B. (2024). MiniCache: KV cache compression in depth dimension for large language models. _Advances in Neural Information Processing Systems_, _37_, 139997–140031. https://doi.org/10.52202/079017-4443

- Liu, Z., Yuan, J., Jin, H., Zhong, S., Xu, Z., Braverman, V., Chen, B., & Hu, X. (2024). KIVI: A tuning-free asymmetric 2bit quantization for KV cache. _Proceedings of the 41st International Conference on Machine Learning_, _235_, 32332–32344. https://proceedings.mlr.press/v235/liu24bz.html

- Mak, B., & Flanigan, J. (2025). Residual matrix transformers: Scaling the size of the residual stream. _Proceedings of the 42nd International Conference on Machine Learning_, _267_, 42712–42729. https://proceedings.mlr.press/v267/mak25a.html

- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models. _International Conference on Learning Representations (ICLR)_. https://openreview.net/forum?id=Byj72udxe

- Mu, J., Li, X. L., & Goodman, N. (2023). Learning to compress prompts with gist tokens. _Advances in Neural Information Processing Systems_, _36_, 19327–19352. https://doi.org/10.52202/075280-0848

- Oren, M., Hassid, M., Yarden, N., Adi, Y., & Schwartz, R. (2024). Transformers are multi-state RNNs. _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_, 18724–18741. https://doi.org/10.18653/v1/2024.emnlp-main.1043

- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, N. Q., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). The LAMBADA dataset: Word prediction requiring a broad discourse context. _Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, 1525–1534. https://doi.org/10.18653/v1/P16-1144

- Press, O., Smith, N. A., & Lewis, M. (2022). Train short, test long: Attention with linear biases enables input length extrapolation. _International Conference on Learning Representations (ICLR)_. https://openreview.net/forum?id=R8sQPpGCv0

- Qasim, K. U., Zhang, J., Shaheen, M. K., & Alharith, R. (2026a). Key-value-free transformers: Training cacheless decoders via residual stream stabilisation. _Engineering Applications of Artificial Intelligence_, _185_, 116397. https://doi.org/10.1016/j.engappai.2026.116397

- Qasim, K. U., Zhang, J., Shaheen, M. K., Alharith, R., & Zhang, H. (2026b). _The residual stream is all you need: On the redundancy of the KV cache in transformer inference_. arXiv. https://doi.org/10.48550/arXiv.2603.19664

- Qwen. (2024). _Qwen2.5 technical report_. arXiv. https://doi.org/10.48550/arXiv.2412.15115

- Sakaguchi, K., Le Bras, R., Bhagavatula, C., & Choi, Y. (2020). WinoGrande: An adversarial Winograd schema challenge at scale. _Proceedings of the Thirty-Fourth AAAI Conference on Artificial Intelligence (AAAI)_, _34_, 8732–8740. https://doi.org/10.1609/aaai.v34i05.6399

- Shai, A. S., Marzen, S. E., Teixeira, L., Gietelink Oldenziel, A., & Riechers, P. M. (2024). Transformers represent belief state geometry in their residual stream. _Advances in Neural Information Processing Systems_, _37_, 75012–75034. https://doi.org/10.52202/079017-2387

- Shazeer, N. (2019). _Fast transformer decoding: One write-head is all you need_. arXiv. https://doi.org/10.48550/arXiv.1911.02150

- Su, J., Murtadha, A., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: Enhanced transformer with rotary position embedding. _Neurocomputing_, _568_, Article 127063. https://doi.org/10.1016/j.neucom.2023.127063

- Sun, Y., Dong, L., Zhu, Y., Huang, S., Wang, W., Ma, S., Zhang, Q., Wang, J., & Wei, F. (2024). You only cache once: Decoder-decoder architectures for language models. _Advances in Neural Information Processing Systems_, _37_, 7339–7361. https://doi.org/10.52202/079017-0235

- Wu, H., & Tu, K. (2024). Layer-condensed KV cache for efficient inference of large language models. _Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL)_, 11175–11188. https://doi.org/10.18653/v1/2024.acl-long.602

- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient streaming language models with attention sinks. _International Conference on Learning Representations (ICLR)_. https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html

- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C., Huang, C., Lv, C., Zheng, C., Liu, D., Zhou, F., Huang, F., Hu, F., Ge, H., Wei, H., Lin, H., Tang, J., ... Qiu, Z. (2025). _Qwen3 technical report_. arXiv. https://doi.org/10.48550/arXiv.2505.09388

- Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., & Choi, Y. (2019). HellaSwag: Can a machine really finish your sentence? _Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics (ACL)_, 4791–4800. https://doi.org/10.18653/v1/P19-1472

- Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian, Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). H2O: Heavy-hitter oracle for efficient generative inference of large language models. _Advances in Neural Information Processing Systems_, _36_, 34661–34710. https://doi.org/10.52202/075280-1506
