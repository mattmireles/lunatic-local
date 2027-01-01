# Baton: Cross-Model Cache Reuse for Hybrid Language Models

> **Paper metadata**
>
> - **Authors:** Wenqi Zeng, YuAng Chen
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-05
> - **Identifier:** arXiv:2612.30710v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.30710v1)
> - **Ingest source:** `README/Papers/pdfs/baton-cross-model-cache-reuse-for-hybrid-language-models.pdf` ([PDF](https://arxiv.org/pdf/2612.30710v1))
> - **Source SHA-256:** `409cc7196f9e7952df3e7ce018c5b337cc127f39733a788d38e86647222ca22f`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — A · Which state must survive restoration or rollback?
- [Beyond K/V Caches: Cross-Model State Handoff in Hybrid Linear-Attention LLMs](./beyond-k-v-caches-cross-model-state-handoff-in-hybrid-linear-attention-llms.md) — Check what must travel with hybrid KV to resume generation.
- [Validating Hybrid-State Cache Recovery for GLM-5.3-Flash with vLLM and LMCache](./validating-hybrid-state-cache-recovery-for-glm-5-3-flash-with-vllm-and-lmcache.md) — Check what must travel with hybrid KV to resume generation.
- **Papers:** [LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs](./linearkv-one-cached-state-suffices-for-position-independent-caching-in-hybrid-llms.md) — cited in references (arXiv:2608.11231)
- **Papers:** [Marconi: Prefix Caching for the Era of Hybrid LLMs](./marconi-prefix-caching-for-the-era-of-hybrid-llms.md) — cited in references (arXiv:2411.19379)
- **Papers:** [DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving](./dasc-decay-aware-state-compression-for-hybrid-linear-attention-serving.md) — cited in references (arXiv:2608.30386)

---

**Wenqi Zeng**<sup>1</sup> **YuAng Chen**<sup>2</sup>

<sup>1</sup>The Hong Kong University of Science and Technology, Hong Kong SAR, China <sup>2</sup>The Chinese University of Hong Kong, Hong Kong SAR, China. Correspondence to: YuAng Chen <yuangchen@link.cuhk.edu.cn>.

Preprint. December 21, 2026.

## Abstract

Reusing a prefix across hybrid language models requires transferring recurrent memory alongside attention keys and values. We introduce Baton, a translator for complete hybrid caches across models with different depths and recurrent-state geometries. Baton initializes a bilinear state map from token-level correspondences and refines it with anchored alternating least squares, alongside ridge maps for attention and convolution caches. All maps are fitted on unlabeled text with frozen language models and no gradient descent. Across four directions among Qwen3.5-4B, 9B and 27B, Baton retains 70–96% of the native prefix benefit in next-token loss and recovers 73–89% of the F1 gained by reading a document. In H200 latency benchmarks with resident source caches and maps, handoff takes 9–29% of target prefill time at 128K tokens. Code is available at github.com/Wendysigh/Baton.

## 1. Introduction

Serving systems route requests between language models of different sizes, using larger models when more capability is needed (Chen et al., 2023; Ong et al., 2024). Switching models usually requires processing the shared conversation, documents or examples again. Cross-model cache translation can avoid this repeated prefill by converting the source’s attention keys and values into the target’s representation (Fu et al., 2026; Heo et al., 2026).

Consider a 9B model that has already read a long document when a new question is routed to a 27B model. Only the source holds the processed history. A useful handoff would let the target read the question directly while consulting translated memory of the document, avoiding target prefill of that shared prefix.

Hybrid language models introduce an additional obstacle. Qwen3.5 (Qwen Team, 2026), for example, alternates one full-attention layer with three Gated DeltaNet (GDN) layers (Yang et al., 2025). Each GDN layer summarizes the prefix in a fixed-size recurrent state and a short convolution buffer. These states have no token axis on which to apply a conventional KV translator, and their head counts and layer assignments can differ across model sizes. A recurrent state combines many gated writes into one summary, so matching tensor dimensions does not establish a shared representation of the history. LatentPort (Villani, 2026) demonstrates hybrid-cache handoff from Qwen3.5-4B-Base to 9B-Base by copying the geometry-matched GDN states and adding a learned correction. Broader model switching requires handling both geometry mismatches and directional differences in how targets interpret a source state.

Baton translates the complete hybrid cache using maps fitted on unlabeled text. A bilinear recurrent-state map follows the outer-product structure of the GDN update. Token-level correspondences initialize it, and anchored alternating least squares corrects state-level error while preserving that correspondence. Each calibration sequence supplies many token-level pairs but few final-state pairs; the initialization uses the richer token evidence to constrain state fitting. Both language models remain frozen, and the maps are fitted once per direction. Handoff applies these fixed maps to a new prefix without further optimization.

We evaluate whether translated caches preserve the target’s native context benefit, support downstream use of that context, and reduce first-token latency. A separate six-direction study asks whether a source that has read the question can improve the receiver beyond its own prefill. This separates the evidence for context reuse from the stronger claim of transferring model capability. Our contributions are:

- **Complete hybrid-cache translation.** An anchored bilinear map supports recurrent-state transfer across head-count and depth mismatches, alongside attention and convolution maps fitted without gradient descent.
- **Evidence for context reuse.** Four directed pairs retain 70–96% of native prefix benefit in next-token loss; controlled ablations attribute 7–17 points to anchoring. Downstream and latency tests assess practical reuse alongside competitive direct copying.
- **A controlled study of source influence.** Six directed pairs show transfer of question-specific answers on MMLU, including source mistakes. The effect depends on prompting and yields no consistent reasoning gain on GSM8K.

*Figure 1.* Baton translates attention KV, recurrent states and convolution buffers for target continuation.

## 2. Related Work

**Cross-model cache reuse.** DroidSpeak (Liu et al., 2024) shares KV caches between fine-tuned variants of one base model and recomputes sensitive layers. Cache-to-Cache (Fu et al., 2026) learns a neural fuser across models; later work introduces token-dependent translation (Lee et al., 2026), compression (Rossi et al., 2026), and communication without identical source and target contexts (Liu et al., 2026a). Within a model family, closed-form maps enable prefill reuse (Heo et al., 2026), while a context-reuse layer can combine translation with fallback to prefill (Li et al., 2026). PrefillShare (Woo et al., 2026) shares a prefill module across models, and KVShareArena (Shi et al., 2026) evaluates reuse across contexts and checkpoints. These methods focus on per-token attention caches; Baton follows the ridge-mapping approach of Heo et al. (2026) for this component. StateBridge (Peng et al., 2026) aligns hidden states as a latent message channel.

**Hybrid caches and recurrent-state transfer.** Within one hybrid model, Marconi stores recurrent-state checkpoints for prefix reuse (Pan et al., 2025), LinearKV initializes linear layers from cached states for position-independent reuse (Liu et al., 2026b), and DASC compresses states using their decay structure (Yu et al., 2026). The outer-product interpretation of recurrent memory connects GDN to fast-weight and state-space models (Schlag et al., 2021; Gu & Dao, 2023; Dao & Gu, 2024). Cache interventions also suggest distinct roles for attention-based recall and recurrent control of response behavior (Afendulev et al., 2026). The closest cross-model method, LatentPort (Villani, 2026), reports teacher-forced loss for one geometry-matched 4B-to-9B Base-model pair. Its selected system adds a gradient-trained correction to copied GDN states and translated KV; it also tests a bilinear map fitted by alternating ridge regression. Baton studies reverse transfer and geometry mismatches, anchors state fitting in token correspondences, and tests downstream behavior. Our Copy and plain-ALS baselines adapt components rather than reproduce LatentPort’s complete system.

## 3. Method

### 3.1. Cache Handoff

For a prompt $x_{1:L}$, a source model $s$ has processed the prefix $x_{1:P}$ and a target model $t$ must consume the remaining tokens and continue generation. The models share a tokenizer; their layer and head counts may differ. Baton translates all three components of the source cache at position $P$: attention KV, GDN recurrent states and short convolution buffers. By default $P = L - 1$, leaving one *bridge token* for the target. A *native tail* of $r$ tokens instead sets $P = L - r$ and requires source state at that boundary. For context-only handoff, $P$ is the end of the shared context and the target processes the question and answer cue itself. All variants use the same fitted maps; the cut determines which tokens the target reads.

We fit one translator per directed model pair on unlabeled text passed through both frozen models. Calibration collects paired token features and recurrent states at shared prefix boundaries. The resulting maps are fixed during inference; the target does not prefill the translated prefix. Figure 1 shows the three cache components, and Algorithm 1 summarizes calibration and handoff.

**Algorithm 1** Baton calibration and handoff

1. **Offline:** Collect paired features and states from unlabeled text using frozen $s$ and $t$.
2. Fit target attention-KV maps from source features.
3. **for** each target GDN layer **do**
4. Match a source layer by held-out token $R^2$.
5. Fit token maps; construct the lift and mixed anchors.
6. Form anchored candidates by a $B$ then $A$ solve.
7. Select by held-out head cosine; fit the conv map.
8. **end for**
9. **Online:** Obtain source cache at $P = L - r$.
10. Translate KV, recurrent states and conv buffers.
11. Apply target RoPE to keys; install the target cache.
12. Target consumes $x_{P+1:L}$ and continues decoding.

### 3.2. Attention and Convolution Maps

For each target attention layer $\ell$, we fit an affine ridge map from concatenated source-layer features,

$$\hat{k}^{(\ell)}_t = [k^{(1)}_s; \ldots; k^{(m)}_s] W^{(\ell)}_K + b^{(\ell)}_K, \tag{1}$$

and an analogous map for values. Here $m$ is the number of source attention layers; each target layer can draw on several source depths. Keys are captured after per-head normalization and before rotary position embedding. Translation uses these captured features, then applies the target’s rotary embedding at the original positions. For each target GDN layer, a separate affine ridge map converts the matched source layer’s pre-convolution query, key and value projections. It acts on feature channels while preserving the convolution buffer’s temporal order.

### 3.3. Recurrent-State Translation

**Bilinear parameterization.** A GDN head maintains $S \in \mathbb{R}^{d_k \times d_v}$ with update

$$S \leftarrow \alpha_\tau (I - \beta_\tau k_\tau k_\tau^\top) S + \beta_\tau k_\tau v_\tau^\top. \tag{2}$$

Here $\alpha_\tau$ controls decay and $\beta_\tau$ the update strength. The write term is an outer product: if $k_t = U k_s$ and $v_t = V v_s$, then $k_t v_t^\top = U(k_s v_s^\top) V^\top$. This motivates

$$\hat{S}_{t,i} = \sum_{j=1}^{H_s} A_{ij} S_{s,j} B_{ij}^\top, \qquad A_{ij}, B_{ij} \in \mathbb{R}^{128 \times 128}. \tag{3}$$

Here $H_s$ and $H_t$ count source and target value heads, $i = 1, \ldots, H_t$, and all evaluated models have $d_k = d_v = 128$. Each target head combines contributions from all source heads, allowing unequal head counts. The two factors transform the key and value axes separately. Different decay and delta-rule corrections make this an approximation to the target dynamics.

**Layer matching and the lift.** For each target GDN layer, we fit normalized-key and value ridge predictors from every source GDN layer. We select the source layer with the highest mean held-out key/value $R^2$; several target layers may select the same source layer. On the matched pair, let $U_{ij}$ and $V_{ij}$ denote the $128 \times 128$ linear blocks of the token-level key and value maps. Key blocks are shared by value heads in the same key-head group; affine offsets are not lifted. Setting $A_{ij} = U_{ij}$ and $B_{ij} = V_{ij}$ gives the *lift*. It derives a state translator from the more numerous token observations before fitting final-state pairs.

**Mixing and anchored refinement.** Let $n = 1, \ldots, N$ index paired calibration states at the matched layers. We first fit scalar coefficients $c_{ij}$ by ridge regression on the contributions $U_{ij} S^{(n)}_{s,j} V_{ij}^\top$. The mixed lift defines fixed anchors $A^{(0)}_{ij} = c_{ij} U_{ij}$ and $B^{(0)}_{ij} = V_{ij}$. For each target head, refinement uses the objective

$$\mathcal{L}_i = \sum_{n=1}^{N} \left\| \hat{S}^{(n)}_{t,i} - S^{(n)}_{t,i} \right\|_F^2 + \lambda_{A,i} \sum_{j} \left\| A_{ij} - A^{(0)}_{ij} \right\|_F^2 + \lambda_{B,i} \sum_{j} \left\| B_{ij} - B^{(0)}_{ij} \right\|_F^2. \tag{4}$$

The penalties retain the token-derived correspondence while correcting its state-level error. Each candidate starts from the mixed lift and takes one $B$ solve followed by one $A$ solve. With $A$ fixed, horizontally concatenate $A_{ij} S^{(n)}_{s,j}$ over source heads and stack examples to form $X_i$; stack target states into $Y_i$ and $B_{ij}^\top$ into $W_i$. The update is anchored ridge regression:

$$W_i = (X_i^\top X_i + \lambda_{B,i} I)^{-1} (X_i^\top Y_i + \lambda_{B,i} W^{(0)}_i). \tag{5}$$

The $A$ update applies the same solve to transposed states. Each penalty scales with its design matrix’s mean Gram diagonal. Individual updates are linear solves; the joint problem is bilinear and we make no global-optimality claim.

**Selection.** Per layer, we compare the lift, a per-target-head rescaling, the mixed lift and anchored candidates, selecting the highest mean held-out cosine between flattened per-head states. Cosine is a heuristic motivated by the GDN readout’s per-head RMS normalization; state scale still affects subsequent updates. Selection uses calibration observations, never downstream task scores. Appendix A clarifies the selection holdout. Throughout, Baton denotes this procedure even for geometry-matched pairs; copying remains a separate baseline.

### 3.4. Calibration and Inference

Calibration requires both models, but inference uses only the fitted maps and source state to construct the target cache. For fixed model dimensions, recurrent-state and convolution translation costs are independent of prefix length; attention-KV translation remains linear in $P$. The complete handoff therefore has a fixed state-translation cost and a length-dependent KV cost.

## 4. Experiments

### 4.1. Experimental Setup

**Models and calibration.** The main evaluation uses post-trained Qwen3.5-4B, 9B and 27B in four directions: 4B→9B, 9B→4B, 9B→27B and 27B→9B. The 4B and 9B have 32 layers and 32 GDN value heads; the 27B has 64 layers and 48 value heads. All three have 16 GDN key heads, and one full-attention layer per four layers. Token maps use 512 FineWeb-Edu documents of 1,024 tokens (Penedo et al., 2024); state fitting additionally uses 512 different documents truncated to 512 tokens. Unless stated otherwise, maps use this web calibration. A chat-mixed variant replaces half the documents with synthetic multi-turn sequences. The main evaluations use bf16 models; the separate source-influence study is detailed in Appendix C.

**Baselines and inference variants.** *Native* uses the target’s own prefill; *None* removes the historical prefix. *KV only* adapts the ridge KV translation of Heo et al. (2026) to hybrid models, initializing GDN states and convolution buffers to zero. *Copy* and *Plain ALS* adapt state-transfer strategies evaluated by LatentPort (Villani, 2026), without its learned residual correction. Copy translates attention KV but copies recurrent and convolution states, using Baton’s matched source layer; unequal head counts require head selection or replication within each key-head group. *Zero* removes the recurrent state, with other components specified per ablation. *Plain ALS* starts from the copied state, takes $B$, $A$, $B$ ridge updates toward zero and selects $\lambda$ by held-out $R^2$, so it differs from Baton in more than the anchor. *Stream* translates source recurrence inputs and runs the target recurrence over the prefix, an empirical $O(P)$ comparator to the fixed-size state map, not a theoretical upper bound. The default handoff leaves one bridge token for the target; native-tail variants use 12 prompt tokens for downstream tasks or 64 for the fidelity ablation.

**Benchmarks and metrics.** Next-token fidelity uses 128 held-out FineWeb-Edu documents and 128 PG19 books (Rae et al., 2020), with 1K and 4K prefixes ending at the same token, a bridge token and 128 scored targets. Component ablations use 64 earlier documents with an 896-token prefix (Appendix A). We report *NLL retained*,

$$R_{\mathrm{NLL}} = \frac{\mathrm{NLL}_\emptyset - \mathrm{NLL}_{\mathrm{handoff}}}{\mathrm{NLL}_\emptyset - \mathrm{NLL}_{\mathrm{native}}}, \tag{6}$$

where $\emptyset$ denotes no prefix; 100% matches native loss and negative values are worse than no prefix. Downstream tests cover all 1,319 GSM8K problems (Cobbe et al., 2021), detokenized WikiText-2 (Merity et al., 2017), ARC-Challenge, HellaSwag and WinoGrande (Clark et al., 2018; Zellers et al., 2019; Sakaguchi et al., 2020), ten-turn CoQA (Reddy et al., 2019), LongBench document question answering (Bai et al., 2024), and seven selected RULER tasks at 4K and 16K (Hsieh et al., 2024). Fidelity uses teacher forcing on the same reference continuations; generative tasks use greedy decoding conditioned on each model’s own outputs. GSM8K, RULER and LongBench use the Qwen chat template; zero-shot multiple-choice tasks use raw lm-eval requests (Gao et al., 2024). GSM8K uses final-number extraction; Appendix B records scoring qualifications. Intervals are 95% bootstrap intervals over documents or examples unless stated otherwise.

*Table 1.* Full-cache fidelity on 128 held-out web documents with 1K prefixes. First five rows: NLL retained (%). †Hybrid-model adaptations (Section 4.1). KL and top-1 agreement are relative to native predictions. Bold: best retention.

| Method | 4B→9B | 9B→4B | 9B→27B | 27B→9B |
|---|---|---|---|---|
| Heo et al. (KV only)† | 23.8 | 25.2 | 14.8 | 25.5 |
| LatentPort (copy)† | 88.0 | 19.1 | −9.6 | −234.3 |
| LatentPort (ALS)† | 88.3 | 93.8 | 73.1 | 81.3 |
| Baton, α=0 | 82.3 | 88.4 | 68.4 | 79.4 |
| Baton | **89.6** | **96.0** | **77.9** | **86.6** |
| Baton: KL (nats) | 0.070 | 0.055 | 0.137 | 0.098 |
| Baton: agreement (%) | 88.6 | 89.4 | 84.6 | 86.1 |

### 4.2. Next-Token Fidelity

**Anchored maps preserve most of the native benefit.** Table 1 compares methods on 1K web prefixes. Across the full web/book study at 1K and 4K, Baton retains 76–96% on web text and 70–95% on books; increasing prefix length costs at most 2.2 points (Table 6). KL divergence is 0.06–0.22 nats and top-1 agreement 79–89%, while the Heo-style attention-only adaptation retains just 12–26% of the prefix benefit. On the component set, streaming translated recurrence inputs improves GDN retention by at most 2.0 points and is sometimes worse; a 64-token native tail adds up to 4.5 points.

**Copying is direction-dependent.** On 1K web prefixes, the LatentPort-style copy retains 88.0% for 4B→9B against Baton’s 89.6%, but only 19.1% in reverse (Table 1). Across all corpus/length conditions, copying remains within 1.6 points of Baton on 4B→9B, is harmful on books in reverse, and is at or below no prefix between 9B and 27B. With native attention, copied GDN caches retain 96.3% on 4B→9B but 49.8% in reverse, below a zero recurrent state (73.4%; Table 7). Matching tensor shapes therefore permit installation without ensuring functional compatibility.

**The anchor has a large controlled effect.** To isolate the anchor, we refit with the same states, initialization, update order and selection, changing only the ridge target to $\alpha$ times the initialization. With $\alpha = 1$ the fit reproduces Baton within 0.002 nats, and it retains 7–17 points more than $\alpha = 0$ in all 16 cells, with paired intervals excluding zero; $\alpha = 0.5$ falls between them. LatentPort-style plain ALS, which also differs in initialization and selection, retains 0.8–2.2 points less than Baton on the 4B/9B pair and 4.7–10.9 less on 9B/27B. It still beats $\alpha = 0$, so these comparisons do not show that the lift is a better starting point without its anchor.

**Refits expose sensitivity on out-of-domain text.** Across three tested directions, independent refits on document-disjoint calibration sets with a stricter selection holdout stay within 0.9 points of the reported web results. Book retention falls by 0.8–2.2 points for 4B→9B, 3.8–5.4 for 9B→27B and 5.8–7.9 for 27B→9B, while the refits agree within 1.8 points. The repeated gap may reflect changes in the fitting setup; its cause remains unresolved, and the reported book results may be optimistic.

### 4.3. Downstream Behavior

**Answer format is a major source of degradation.** On chat-formatted GSM8K (Figure 2a), a 12-token native suffix gives 87.0–90.0% final-number accuracy against native 89.4–96.1%, and chat-mixed calibration gives 85.6–89.6% with no suffix. With the same chat attention maps, Copy reaches 87.9% for 4B→9B but only 66.6%, 10.2% and 15.8% for 9B→4B, 9B→27B and 27B→9B. Web maps without a native suffix reach 84.2%, 66.0%, 66.0% and 47.5% in those directions, with frequent termination and answer-order errors: 90% of 9B→4B outputs reach the 512-token cap after stating an answer. The interventions support sensitivity to format and calibration coverage, without isolating special-token errors as the cause.

*Figure 2.* (a) GSM8K final-number accuracy (1,319 questions; 95% bootstrap intervals). (b) CoQA F1 under reference histories (100 conversations per direction), averaged over four directions.

**Copying can outperform translation on matched models.** On ARC-Challenge, HellaSwag and WinoGrande, Baton reaches 84–100% of native accuracy (Table 2), with the largest losses on 9B→27B. WinoGrande and ARC-Challenge prompts average only 16 and 31 tokens, far below the calibration length. For 4B→9B, Copy exceeds Baton by 3.9 points on ARC-Challenge (paired 95% interval 2.3–5.5), by 0.7 on HellaSwag, and is indistinguishable on WinoGrande. Reverse copying loses 5–7 points, and copying across the 9B/27B geometry mismatch approaches chance. Additional fits and rescaling do not beat 4B→9B copying despite some higher state similarities (Appendix A); reconstruction quality alone does not select the best downstream transport.

*Table 2.* Language modeling and zero-shot tasks with web-calibrated maps. Bold: best handoff; native prefill is the reference. Scoring and sample counts: Appendix B.

| Direction | WikiText-2 perplexity ↓ Native | WikiText-2 perplexity ↓ None | WikiText-2 perplexity ↓ Baton | WikiText-2 perplexity ↓ Copy | ARC-Challenge Native | ARC-Challenge Baton | ARC-Challenge Copy | HellaSwag Native | HellaSwag Baton | HellaSwag Copy | WinoGrande Native | WinoGrande Baton | WinoGrande Copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4B→9B | 6.90 | 8.06 | 7.09 | **7.07** | 55.8 | 52.6 | **56.5** | 78.1 | 75.6 | **76.3** | 73.0 | 68.0 | **68.3** |
| 9B→4B | 7.92 | 9.37 | **8.13** | 10.30 | 54.3 | **53.1** | 47.9 | 73.1 | **72.2** | 65.8 | 70.0 | **69.8** | 63.0 |
| 9B→27B | 5.72 | 6.61 | **6.30** | 7.46 | 61.4 | **51.6** | 28.9 | 83.4 | **78.3** | 57.4 | 79.0 | **68.7** | 52.0 |
| 27B→9B | 6.90 | 8.06 | **7.21** | 10.03 | 55.8 | **51.9** | 25.8 | 78.1 | **76.0** | 36.3 | 73.0 | **70.5** | 50.0 |

**Longer continuations expose accumulated error.** On detokenized WikiText-2, the translated cache retains 70–93% of the prefix benefit over the first 128 scored targets and 71–85% over the full continuation, except for 9B→27B (33%). For that direction, the final 512 targets have loss 0.08 nats above native and 0.03 above no prefix. CoQA rebuilds each prompt from reference answers, so it measures sensitivity to longer histories without carrying generated state between turns. Story-only translation changes mean F1 by −1.1 to +2.9 points across directions. The 9B→27B gap grows by 1.0 F1 point per turn (95% interval 0.5–1.5), reaching 5.4 points at turn 10. Full-prompt translation loses 0.7–5.7 mean F1 points; copying loses 6–26.

### 4.4. Long-Context Evaluation

**Document question answering.** LongBench uses official task instructions and output limits inside the Qwen chat template, with F1 scoring on documents up to 21.8K tokens. Baton recovers 89%, 87%, 73% and 80% of the gap between no document and native prefill, losing 4.3–10.7 macro-F1 points (Table 3). The weakest cell is 9B→27B HotpotQA, at 44.1 against 67.9 native (gap recovered 29%, 95% interval 7–48), where 21% of outputs reach the token limit against 2% native.

Reading the question natively changes the comparison with Copy: it beats Baton on 4B→9B (macro-F1 55.2 versus 52.3) and ties it on 9B→27B (47.3 versus 47.3), yet collapses on 9B→4B (23.7) and 27B→9B (8.4). Baton preserves document benefit in all four directions, while Copy’s usefulness depends on direction. Native scores differ by less than 2 points, limiting capability comparisons.

*Table 3.* LongBench F1 (%). None: no document. Baton and Copy use web attention maps and translate the document only; the target reads the question. Gap: share of the None-to-Native macro-F1 gap recovered. Questions: Qasper 200, HotpotQA 200, MultiFieldQA 150. Intervals: Table 8.

| Direction | Qasper Native | Qasper None | Qasper Baton | Qasper Copy | HotpotQA Native | HotpotQA None | HotpotQA Baton | HotpotQA Copy | MultiFieldQA Native | MultiFieldQA None | MultiFieldQA Baton | MultiFieldQA Copy | Gap (%) Baton | Gap (%) Copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4B→9B | 51 | 11 | 44 | 50 | 62 | 28 | 58 | 62 | 57 | 13 | 55 | 53 | 89 | 96 |
| 9B→4B | 46 | 11 | 42 | 26 | 65 | 24 | 58 | 16 | 58 | 17 | 54 | 29 | 87 | 17 |
| 9B→27B | 50 | 11 | 46 | 42 | 68 | 35 | 44 | 50 | 56 | 9 | 52 | 50 | 73 | 73 |
| 27B→9B | 51 | 11 | 42 | 10 | 62 | 28 | 53 | 3 | 57 | 13 | 52 | 12 | 80 | −23 |

**Retrieval.** Across all seven tasks, full handoff averages 93.3% and 86.4% at 4K for 9B→27B and 27B→9B, falling to 84.7% and 75.8% at 16K (Table 4). UUID recall falls from 93%/38% at 4K to 48%/3% at 16K, and three-chain tracking from 75–80% to 62–65%, against 92–100% native. Common-word scores exceed native by 8.2 and 6.9 points at 16K, where native’s verbose lists hit the 120-token limit in 62% and 95% of outputs; this complicates interpreting the apparent gain. With no context the panel tasks score 0%, and Baton exceeds Copy by 39–96 points on 9B→27B and by 2–64 on 27B→9B. Context-only handoff offers no consistent advantage.

*Table 4.* RULER subset accuracy (%) with web-calibrated maps; 500 matched prompts per cell. All: full handoff; Ctx: context-only handoff; target reads the question. Mean: unweighted over all seven tasks.

| Task | 9B→27B Native | 9B→27B All | 9B→27B Ctx | 27B→9B Native | 27B→9B All | 27B→9B Ctx |
|---|---|---|---|---|---|---|
| **4K tokens** | | | | | | |
| Variable tracking | 100 | 100 | 100 | 100 | 100 | 100 |
| Freq. words | 100 | 93 | 96 | 99 | 90 | 92 |
| Common words | 100 | 100 | 100 | 99 | 99 | 91 |
| NIAH single | 100 | 93 | 98 | 100 | 99 | 99 |
| NIAH multi-key | 100 | 100 | 100 | 100 | 99 | 98 |
| VT, 3 chains | 100 | 75 | 62 | 93 | 80 | 74 |
| NIAH UUID | 100 | 93 | 36 | 100 | 38 | 72 |
| *Mean* | 99.9 | 93.3 | 84.4 | 98.7 | 86.4 | 89.2 |
| **16K tokens** | | | | | | |
| Variable tracking | 100 | 98 | 95 | 100 | 92 | 97 |
| Freq. words | 100 | 92 | 94 | 99 | 93 | 93 |
| Common words | 91 | 99 | 100 | 83 | 90 | 79 |
| NIAH single | 100 | 93 | 98 | 100 | 100 | 99 |
| NIAH multi-key | 100 | 98 | 95 | 100 | 92 | 76 |
| VT, 3 chains | 100 | 65 | 45 | 92 | 62 | 62 |
| NIAH UUID | 100 | 48 | 2 | 100 | 3 | 12 |
| *Mean* | 98.7 | 84.7 | 75.5 | 96.3 | 75.8 | 73.9 |

### 4.5. Source Answers and Target Capability

**Protocol and controls.** A protocol frozen before confirmatory evaluation covers all six directed pairs with chat-calibrated maps, including fitted 4B/27B maps (Appendix C).

*Table 5.* Source influence with chat-calibrated maps. Values are accuracy (%); Wrong-source gives donor-error adoption under translation/swap. Groups indicate donor size.

| Direction | MMLU, 5-shot log-likelihood Target | MMLU, 5-shot log-likelihood Source | MMLU, 5-shot log-likelihood Translation | MMLU, 5-shot log-likelihood Swap | MMLU, 5-shot log-likelihood Wrong-source | MMLU, chat template Target | MMLU, chat template Source | MMLU, chat template Translation | GSM8K, 8-shot CoT Target | GSM8K, 8-shot CoT Source | GSM8K, 8-shot CoT Translation | GSM8K, 8-shot CoT Swap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Larger donor** | | | | | | | | | | | | |
| 27B→9B | 70.5 | 86.8 | 84.7 | 74.3 | 63/27 | 79.2 | 85.4 | 83.6 | 88.6 | 96.1 | 79.3 | 77.1 |
| 27B→4B | 70.6 | 86.8 | 85.7 | 68.5 | 66/18 | 73.1 | 85.4 | 82.6 | 84.5 | 96.2 | 57.2 | 59.2 |
| 9B→4B | 70.6 | 70.5 | 76.5 | 68.5 | 43/19 | 73.1 | 79.2 | 76.7 | 84.4 | 88.7 | 79.9 | 77.2 |
| **Smaller donor** | | | | | | | | | | | | |
| 4B→9B | 70.5 | 70.6 | 72.7 | 72.9 | 69/15 | 79.2 | 73.1 | 73.6 | 88.7 | 84.4 | 80.5 | 79.2 |
| 9B→27B | 86.8 | 70.5 | 72.6 | 84.6 | 62/10 | 85.4 | 79.2 | 75.6 | 96.1 | 88.6 | 70.2 | 88.2 |
| 4B→27B | 86.8 | 70.6 | 71.3 | 84.7 | 65/8 | 85.4 | 73.1 | 68.9 | 96.2 | 84.5 | 59.5 | 84.4 |

It uses 2,998 fresh MMLU questions (Hendrycks et al., 2021) with raw 5-shot likelihood scoring and two option orders; 999 also receive explicit chat-format letter instructions. GSM8K uses 1,216 fresh questions, raw 8-shot prompts, a 1,024-token budget and final-number extraction, differing from the chat evaluation above. The donor reads the current question before full handoff; the target receives only a bridge token afterward. The *swap* control adds another item’s mapping error to the current item’s native target cache, preserving structured perturbations without question-specific alignment. It requires oracle target prefill and serves only as a diagnostic. Statistical comparisons use item-paired bootstrap intervals and Holm-corrected exact McNemar tests.

**Multiple-choice gains track source decisions.** On raw MMLU, 27B→9B and 27B→4B improve native target accuracy by 14.2 points (95% interval 13.0–15.5) and 15.1 (13.9–16.3), respectively, and outperform the swap control. Option-order and wrong-source analyses support question-specific information flow: with larger donors, translation adopts the donor’s particular wrong answer in 43–66% of relevant cases, versus 18–27% under swap (Table 5). For 27B→9B, an oracle-component ablation recovers most of the improvement by mapping GDN states alone (83.5% versus 84.7% full handoff); attention-only mapping reaches 73.7%. This implicates recurrent state in the answer influence observed here.

Prompting changes the interpretation of these gains. Native raw-format MMLU accuracy is nearly identical for 4B and 9B (70.6% and 70.5%), and the 9B assigns only 52% of next-token mass to the answer letters, versus 70% for 4B and 96% for 27B. Swap matches the apparent 4B→9B improvement, and 9B→4B exceeds both native models in this format. With explicit chat instructions, larger-to-smaller handoffs instead remain 1.8–2.8 points below the donor and do not outperform averaging the two models’ answer probabilities. The evidence supports transferred answer information, with a substantial format effect, rather than a prompt-independent capability increase.

**Shared exemplars do not establish source-specific gains.** When the donor reads only shared exemplars and the target reads the question, raw MMLU improves by 8.7–8.8 points for 9B and 4.2–4.5 for 4B, almost independently of donor. This suggests a general change in response behavior and does not establish transfer of an item-specific answer.

**GSM8K shows no consistent reasoning benefit.** Every full handoff scores below native target prefill, by 4.5–36.7 points, including a 9.3-point loss for 27B→9B. With a larger donor, translation is within 2.6 points of swap; with a smaller donor, the 27B target is 18–25 points below swap. Wrong-source adoption is weaker than on MMLU: 18–33% under translation versus 8–26% under swap, with no excess in 9B→4B (20% versus 21%). These runs show no net reasoning-accuracy benefit. Their larger losses than Figure 2 cannot be assigned to one factor because prompt format, budget and stopping rules differ.

**Post hoc validation.** A wrong-question donor-cache control reproduces the partner item’s translated answer on all MMLU cases and 77.6–97.0% of GSM8K cases, while scoring near chance on the current question. This is expected when donor context supplies all question content beyond the shared bridge token; it does not independently establish capability transfer. Further checks preserve accuracy patterns but reveal generation variability (Appendix C).

### 4.6. Handoff Latency

We time native target prefill against Baton handoff from an existing source cache, using the one-token bridge of Section 3. Synchronized wall time includes cache creation, translation, installation and first-token selection, with models and maps resident. Both paths use PyTorch/FLA (Appendix D).

**Latency with cached prefixes.** Figure 3 shows that the median paired handoff/native latency ratio falls from 0.24–0.56 at 16K to 0.12–0.35 at 64K and 0.09–0.29 at 128K across the four directions. At 1K, handoff is slower (1.6–1.8 times native); at 4K, the outcome depends on direction (0.62–1.27). Fixed cache/state overhead dominates short prompts; attention translation grows more slowly than the target prefill it replaces in these measurements. The 64K/128K extension measures latency only; its 32K controls agree with the original median latencies to within 2.2%.

*Figure 3.* Median first-token latency with resident source caches and maps (FLA, one H200 GPU per direction; 30 paired windows per length). Error bars show interquartile ranges, mostly within markers.

Including separately timed source prefill gives 128K costs of 0.40 times native for 9B→27B and 0.89 for 4B→9B; both larger-to-smaller directions remain slower than native. Resident fp32 maps add 9.5–25.0 GiB beyond model weights and source caches. Loading and amortization details appear in Appendix D.

## 5. Limitations

The study covers one model family, a shared tokenizer and calibration prefixes of at most 1K tokens. RULER uses a selected task subset, and state-fit metrics do not reliably predict downstream performance.

CoQA uses reference-answer histories rather than persistent generated caches. Full-test GSM8K scores reflect a 512-token budget as well as reasoning; the fresh-item study uses a different protocol. Capability conclusions are limited to the tested prompts, two benchmarks and native-tail setting. Native scoring was checked against lm-eval; translated-cache evaluation uses our implementation.

## 6. Conclusion

Baton translates complete hybrid caches through affine attention/convolution maps and a bilinear recurrent-state map anchored in token correspondences. It supports reuse across head-count and depth mismatches and reduces first-token latency for long cached prefixes. Direct copying remains competitive in specific directions, and next-token fidelity does not guarantee exact recall or stable continuation. The controlled study establishes source-answer influence without consistent reasoning gains, defining a boundary between context reuse and capability transfer.

## Impact Statement

Cross-model cache reuse could reduce repeated prefill computation in systems that route requests between language models. Our latency measurements do not establish an energy benefit, which also depends on memory use and on how often long contexts are reused. The transferred cache can also carry a source model’s incorrect decisions into a receiver, so switching to a larger model should not be treated as an independent reassessment of the prompt. Serving systems should validate answer quality under translation and keep native prefill as a fallback when correctness or safety requires it.

## References

- Afendulev, K., Dontsov, A., Tutubalina, E., and Korznikov, A. What Attention Recalls and Recurrence Controls in Hybrid Language Models. *arXiv preprint arXiv:2609.04434*, 2026.
- Bai, Y., Lv, X., Zhang, J., Lyu, H., Tang, J., Huang, Z., Du, Z., Liu, X., Zeng, A., Hou, L., Dong, Y., Tang, J., and Li, J. LongBench: A bilingual, multitask benchmark for long context understanding. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics*, 2024.
- Chen, L., Zaharia, M., and Zou, J. FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance. *arXiv preprint arXiv:2305.05176*, 2023.
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., and Tafjord, O. Think you have solved question answering? Try ARC, the AI2 reasoning challenge. *arXiv preprint arXiv:1803.05457*, 2018.
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C., and Schulman, J. Training Verifiers to Solve Math Word Problems. *arXiv preprint arXiv:2110.14168*, 2021.
- Dao, T. and Gu, A. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. In *International Conference on Machine Learning (ICML)*, 2024. arXiv:2405.21060.
- Fu, T., Min, Z., Zhang, H., Yan, J., Dai, G., Ouyang, W., and Wang, Y. Cache-to-Cache: Direct Semantic Communication Between Large Language Models. In *International Conference on Learning Representations (ICLR)*, 2026. arXiv:2510.03215.
- Gao, L., Tow, J., Abbasi, B., Biderman, S., Black, S., DiPofi, A., Foster, C., Golding, L., Hsu, J., Noac’h, A. L., Li, H., McDonell, K., Muennighoff, N., Ociepa, C., Phang, J., Reynolds, L., Schoelkopf, H., Skowron, A., Sutawika, L., Tang, E., Thite, A., Wang, B., Wang, K., and Zou, A. The language model evaluation harness, 2024.
- Gu, A. and Dao, T. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. *arXiv preprint arXiv:2312.00752*, 2023.
- Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. Measuring Massive Multitask Language Understanding. In *International Conference on Learning Representations (ICLR)*, 2021. arXiv:2009.03300.
- Heo, T., Shafipour, R., Zhao, R., Golub, M., Kamani, M. M., Borkar, R., Chandran, M. T., Zardoshti, P., and Rouhani, B. D. Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse. *arXiv preprint arXiv:2608.03893*, 2026.
- Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., and Ginsburg, B. RULER: What’s the Real Context Size of Your Long-Context Language Models? In *Conference on Language Modeling (COLM)*, 2024. arXiv:2404.06654.
- Lee, J.-w., Song, M., Oh, J., Han, S., Jang, G., Park, S., and Lim, S. KV Cache Translation across Heterogeneous Large Language Models. *arXiv preprint arXiv:2607.28979*, 2026.
- Li, Y., Jiang, D., Zhao, Y., and Li, B. A Universal Context-Reuse Layer for Cross-Model KV Sharing. *arXiv preprint arXiv:2608.30963*, 2026.
- Liu, J., Zhang, Q., Jia, Y., Kan, Z., and Wang, S. Dual-Cache Latent Space Communication between Heterogeneous Language Models. *arXiv preprint arXiv:2608.20617*, 2026a.
- Liu, Y., Huang, Y., Yao, J., Feng, S., Gu, Z., Du, K., Li, H., Cheng, Y., Jiang, J., Lu, S., Musuvathi, M., and Choukse, E. DroidSpeak: KV Cache Sharing for Cross-LLM Communication and Multi-LLM Serving. *arXiv preprint arXiv:2411.02820*, 2024.
- Liu, Y., Qi, R., Wang, L., Wu, X., Chen, J., Jin, Y., Shao, J., and Li, X. LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs. *arXiv preprint arXiv:2608.11231*, 2026b.
- Merity, S., Xiong, C., Bradbury, J., and Socher, R. Pointer sentinel mixture models. In *International Conference on Learning Representations*, 2017.
- Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., and Stoica, I. RouteLLM: Learning to Route LLMs with Preference Data. *arXiv preprint arXiv:2406.18665*, 2024.
- Pan, R., Wang, Z., Jia, Z., Karakus, C., Zancato, L., Dao, T., Wang, Y., and Netravali, R. Marconi: Prefix Caching for the Era of Hybrid LLMs. In *Conference on Machine Learning and Systems (MLSys)*, 2025. arXiv:2411.19379.
- Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Werra, L. V., and Wolf, T. The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale. *arXiv preprint arXiv:2406.17557*, 2024.
- Peng, Y., Zhang, D. C., Wang, X., and Aletras, N. StateBridge: Training-free Hidden-state Alignment for Latent Communication in LLM Multi-Agent Systems. In *Conference on Language Modeling (COLM)*, 2026. arXiv:2608.13317.
- Qwen Team. Qwen3.5 model family. https://huggingface.co/Qwen/Qwen3.5-27B, 2026.
- Rae, J. W., Potapenko, A., Jayakumar, S. M., and Lillicrap, T. P. Compressive transformers for long-range sequence modelling. In *International Conference on Learning Representations*, 2020.
- Reddy, S., Chen, D., and Manning, C. D. CoQA: A conversational question answering challenge. *Transactions of the Association for Computational Linguistics*, 7:249–266, 2019.
- Rossi, M., Raghunath, P., and Wu, E. Latent Cache Flow: Model-to-Model Communication Without Text. *arXiv preprint arXiv:2605.22863*, 2026.
- Sakaguchi, K., Bras, R. L., Bhagavatula, C., and Choi, Y. WinoGrande: An adversarial Winograd schema challenge at scale. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 34, pp. 8732–8740, 2020.
- Schlag, I., Irie, K., and Schmidhuber, J. Linear Transformers Are Secretly Fast Weight Programmers. In *International Conference on Machine Learning (ICML)*, 2021. arXiv:2102.11174.
- Shi, X., Zheng, M., and Lou, Q. KVShareArena: KV-Cache Reuse Across Contexts and Model Checkpoints. *arXiv preprint arXiv:2609.10266*, 2026.
- Villani, S. P. LatentPort: Beyond KV Cache - Cross-Model Transfer of Recurrent Memory in Hybrid Language Models: A 4B-to-9B Hybrid-State Handoff Without Target Prefix Replay. *arXiv preprint arXiv:2609.25053*, 2026.
- Woo, S., Kim, H., Shim, S., Jo, M., Jeong, H., Lee, J., Kim, J., Lee, S., Ryu, J., Park, B., Kwon, S. J., and Lee, D. PrefillShare: A Shared Prefill Module for KV Reuse in Multi-LLM Disaggregated Serving. *arXiv preprint arXiv:2602.12029*, 2026.
- Yang, S., Kautz, J., and Hatamizadeh, A. Gated Delta Networks: Improving Mamba2 with Delta Rule. In *International Conference on Learning Representations (ICLR)*, 2025. arXiv:2412.06464.
- Yu, Y., Sun, P., Tan, J., Zhang, T., Xie, Y., Cai, X., and Liu, Y. DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving. *arXiv preprint arXiv:2608.30386*, 2026.
- Zellers, R., Holtzman, A., Bisk, Y., Farhadi, A., and Choi, Y. HellaSwag: Can a machine really finish your sentence? In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, pp. 4791–4800, 2019.

## A. Fidelity and Ablations

Table 6 gives Baton’s raw losses and uncertainty across corpora and prefix lengths, complementing the method comparison in Table 1. The reported maps select candidates by held-out per-head cosine, but 69 of 128 selection states come from documents also used for token-map fitting. The independent refits instead restrict selection to documents unseen by the token maps; their lower book retention is disclosed in the main text. Calibration and evaluation documents share no exact or first-256-token matches.

*Table 6.* Fidelity on 128 documents per text type. Excess: NLL above native; retained: prefix benefit preserved (%). Brackets: 95% document-bootstrap intervals. Negative anchor differences favor Baton.

| Direction | Text, prefix | Native | No prefix | Excess NLL | Retained (%) | Baton −α=0 |
|---|---|---|---|---|---|---|
| 4B→9B | Web, 1K | 2.062 | 2.617 | 0.058 [0.048, 0.069] | 89.6 [87.7, 91.2] | −0.040 [−0.046, −0.035] |
| 4B→9B | Web, 4K | 1.993 | 2.617 | 0.069 [0.058, 0.081] | 89.0 [87.3, 90.5] | −0.050 [−0.057, −0.044] |
| 4B→9B | Books, 1K | 2.305 | 2.928 | 0.069 [0.059, 0.080] | 89.0 [87.5, 90.4] | −0.077 [−0.084, −0.070] |
| 4B→9B | Books, 4K | 2.229 | 2.928 | 0.084 [0.073, 0.096] | 88.0 [86.7, 89.3] | −0.085 [−0.091, −0.078] |
| 9B→4B | Web, 1K | 2.206 | 2.773 | 0.023 [0.016, 0.030] | 96.0 [94.8, 97.1] | −0.043 [−0.049, −0.037] |
| 9B→4B | Web, 4K | 2.131 | 2.773 | 0.030 [0.024, 0.037] | 95.3 [94.2, 96.3] | −0.052 [−0.060, −0.046] |
| 9B→4B | Books, 1K | 2.470 | 3.112 | 0.030 [0.022, 0.037] | 95.4 [94.3, 96.5] | −0.081 [−0.087, −0.075] |
| 9B→4B | Books, 4K | 2.393 | 3.112 | 0.034 [0.027, 0.042] | 95.3 [94.3, 96.2] | −0.094 [−0.101, −0.088] |
| 9B→27B | Web, 1K | 1.885 | 2.443 | 0.124 [0.106, 0.145] | 77.9 [74.9, 80.6] | −0.053 [−0.059, −0.047] |
| 9B→27B | Web, 4K | 1.824 | 2.443 | 0.146 [0.127, 0.167] | 76.4 [73.6, 79.0] | −0.062 [−0.070, −0.055] |
| 9B→27B | Books, 1K | 2.103 | 2.748 | 0.183 [0.165, 0.202] | 71.7 [69.5, 73.7] | −0.107 [−0.116, −0.098] |
| 9B→27B | Books, 4K | 2.023 | 2.748 | 0.219 [0.198, 0.240] | 69.8 [67.6, 71.9] | −0.121 [−0.131, −0.112] |
| 27B→9B | Web, 1K | 2.062 | 2.617 | 0.074 [0.064, 0.085] | 86.6 [85.0, 88.2] | −0.040 [−0.046, −0.035] |
| 27B→9B | Web, 4K | 1.993 | 2.617 | 0.097 [0.084, 0.110] | 84.4 [82.7, 86.1] | −0.052 [−0.059, −0.046] |
| 27B→9B | Books, 1K | 2.305 | 2.928 | 0.109 [0.098, 0.121] | 82.4 [80.8, 84.0] | −0.085 [−0.092, −0.079] |
| 27B→9B | Books, 4K | 2.229 | 2.928 | 0.137 [0.123, 0.150] | 80.4 [78.8, 81.9] | −0.103 [−0.112, −0.095] |

The component ablation below isolates recurrent-cache transport by retaining native attention. It uses 64 earlier documents, an 896-token prefix and 127 scored targets. Copy, plain ALS and Baton replace both recurrent states and convolution buffers; Zero removes only the recurrent state. These are component adaptations, not full reproductions of prior systems. Post hoc state rescaling and alternative fits did not beat raw copying on 4B→9B, despite some higher state similarities.

*Table 7.* GDN-cache ablations with native attention: NLL retained (%). Bold: best per direction.

| | 4B→9B | 9B→4B | 9B→27B | 27B→9B |
|---|---|---|---|---|
| Zero recurrent state | 76.9 | 73.4 | 80.6 | 76.9 |
| Copy GDN cache | 96.3 | 49.8 | 42.8 | −165 |
| Plain ALS, GDN | 96.5 | 99.2 | 89.0 | 91.9 |
| Baton, GDN | **97.1** | **100.0** | **92.1** | **96.4** |

## B. Downstream Evaluation

**Scoring qualifications.** WikiText-2 uses lm-eval detokenization and 139 non-overlapping chunks of a single stream, not independent documents. The full zero-shot splits contain 1,172 ARC-Challenge, 10,042 HellaSwag and 1,267 WinoGrande items; requests and tokenization follow lm-eval 0.4.13. CoQA uses 100 conversations and ten turns with reference-answer histories; each turn rebuilds its prompt rather than carrying forward generated state. The full-test GSM8K outputs use chat prompts and a 512-token budget; Figure 2 reports lm-eval final-number extraction on saved outputs, not a native lm-eval execution. The source-influence study below uses a different prompt and budget. RULER reports seven selected tasks rather than the official suite; its Copy/no-context panel covers 100 prompts on four tasks.

Table 8 supplies paired uncertainty for the document-question-answering results. Intervals resample documents; the gap recovered uses the same no-document and native references as Table 3. The target reads the question after the translated document.

*Table 8.* LongBench with web maps: paired F1 difference from native and gap recovered (%), with 95% document-clustered intervals.

| Direction | Task | Baton −native | Gap recovered | Copy −native |
|---|---|---|---|---|
| 4B→9B | Qasper | −7.4 [−12.1, −3.1] | 82 [71, 92] | −1.4 [−4.8, 1.9] |
| 4B→9B | HotpotQA | −4.0 [−8.2, 0.3] | 88 [76, 101] | 0.3 [−3.3, 4.0] |
| 4B→9B | MultiFieldQA | −1.5 [−3.8, 0.8] | 97 [91, 102] | −3.4 [−6.4, −0.5] |
| 9B→4B | Qasper | −3.9 [−8.0, −0.1] | 89 [77, 100] | −20.2 [−27.0, −13.6] |
| 9B→4B | HotpotQA | −7.2 [−12.0, −2.5] | 82 [72, 94] | −48.6 [−54.6, −42.6] |
| 9B→4B | MultiFieldQA | −4.1 [−7.3, −1.2] | 90 [83, 97] | −28.7 [−35.4, −21.7] |
| 9B→27B | Qasper | −4.4 [−8.8, 0.1] | 89 [79, 100] | −8.3 [−13.7, −2.9] |
| 9B→27B | HotpotQA | −23.8 [−30.1, −17.0] | 29 [7, 47] | −18.0 [−23.8, −12.4] |
| 9B→27B | MultiFieldQA | −3.9 [−8.9, 0.8] | 92 [81, 102] | −5.8 [−10.2, −1.2] |
| 27B→9B | Qasper | −9.6 [−14.4, −5.0] | 76 [65, 87] | −41.1 [−46.9, −35.5] |
| 27B→9B | HotpotQA | −9.4 [−14.4, −4.5] | 72 [56, 87] | −59.2 [−64.9, −53.2] |
| 27B→9B | MultiFieldQA | −5.0 [−8.5, −1.6] | 89 [81, 96] | −44.7 [−50.6, −39.0] |

## C. Source-Influence Controls

Previously inspected items are excluded; deduplication leaves 2,998 MMLU questions (999 in the chat check) and 1,216 GSM8K problems. The study uses FLA-backed GDN kernels, a PyTorch convolution fallback, raw five-shot MMLU and eight-shot GSM8K with a 1,024-token budget and final-number scoring. The structured swap control adds another item’s mapping error to the current native cache; it requires oracle target prefill. Paired bootstrap samples keep MMLU’s two option orders together. Exact McNemar tests use the original order, with Holm correction within 12 full/tail comparisons per task and six context-only comparisons. The practical-effect threshold is two percentage points. The protocol and development amendments were fixed before confirmatory evaluation.

**Post hoc checks.** The wrong-question control and these checks were added after confirmatory results. Subject-macro scoring changes raw-MMLU gains with 27B donors by at most 1.1 points. CUDA-convolution/graph repeats change accuracy by at most 0.4 points on MMLU and 1.4 on GSM8K, although translated GSM8K outputs agree on only 74.9–95.7% of items. Native lm-eval/vLLM checks agree in accuracy within 0.6 points; they do not validate translated-cache inference.

## D. Latency Accounting

Timing uses H200 GPUs, batch size 1, five warm-up and 30 timed windows per length. The 1K–32K runs use distinct books sequentially; the 64K/128K extension uses 30 non-overlapping windows from 21 books, with directions on separate GPU pairs. No recorded foreign process shares an assigned GPU. All configurations complete.

Resident source state includes pre-RoPE attention features. CUDA synchronization brackets each timed path, with an allocator flush beforehand. Source-prefill-inclusive costs sum two measured paths with resident models and maps. The fp32 maps occupy 9.5–25.0 GiB; peak extra allocation excludes weights, maps and resident state, reaching 32.8 GiB for native prefill and 24.1 GiB for handoff in different directions. Map reading and GPU placement take 6–17 s over three repetitions, requesting local page-cache eviction while remote caches remain uncontrolled. Dividing this setup time by the measured saving gives a loading break-even of 6–41 existing-cache handoffs at 16K–32K; this excludes model loading and offline fitting.
