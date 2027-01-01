# DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation

> **Paper metadata**
>
> - **Authors:** Haohui Zhang, Keyu Chen, Bo Ke, Yuchen Shi, Jianfeng He, Dahu Feng, Wei Wen, Di Yin, Bo Jiang, Ruizhi Qiao, Zhifeng Shen, Wensheng Lu, Taian Guo, Longhui Zhang, Qiang Liu, Jiahao Wang, Shuhao Chen, Zhenglei Zhou, Xinpeng Zhang, Junru Lu, Lingfeng Qiao, Zihan Xu, Mengdan Zhang, Peixian Chen, Sihan Liu, Pengcheng Yang, Xiaoqian Ma, Ke Li, Weibo Gu, Fan Ye
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-25
> - **Identifier:** arXiv:2612.42290v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.42290v1)
> - **Ingest source:** `README/Papers/pdfs/dspine2-scaling-speculative-decoding-with-hybrid-linear-sparse-context-and-layer-wise-propagation.pdf` ([PDF](https://arxiv.org/pdf/2612.42290))
> - **Source SHA-256:** `d63980c16fec799e17aea9427a2a47e48dc2486da959238bc3ed8f1f0feed4cb`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [OVERTONE: Decoupling Block-Diffusion Proposals from Evolving Autoregressive Backbones](./overtone-decoupling-block-diffusion-proposals-from-evolving-autoregressive-backbones.md) — Identify which target state the proposer reads and which it must not change.
- **Papers:** [Component-Aware Self-Speculative Decoding in Hybrid Language Models](./component-aware-self-speculative-decoding-in-hybrid-language-models.md) — cited in references (arXiv:2605.01106)
- **Papers:** [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — cited in references (arXiv:2401.10774)
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](./treewy-speculative-verification-for-gated-deltanet-hybrids.md) — cited in references (arXiv:2608.20961)
- **Papers:** [H-Spec: Parallel Speculative Decoding Without a Drafter-Side KV Cache](./h-spec-parallel-speculative-decoding-without-a-drafter-side-kv-cache.md) — cited in references (arXiv:2609.24197)
- **Papers:** [Fast Inference from Transformers via Speculative Decoding](./fast-inference-from-transformers-via-speculative-decoding.md) — cited in references (arXiv:2211.17192)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (DOI 10.18653/v1/2024.emnlp-main.422)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (DOI 10.52202/085713-4562)
- **Papers:** [SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification](./specinfer-accelerating-large-language-model-serving-with-tree-based-speculative.md) — cited in references (DOI 10.1145/3620666.3651335)
- **Papers:** [SGLang: Efficient Execution of Structured Language Model Programs](./sglang-efficient-execution-of-structured-language-model-programs.md) — cited in references (DOI 10.52202/079017-2000)

---

# DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation

Haohui Zhang<sup>1,2,*</sup>, Keyu Chen<sup>1,*,†</sup>, Bo Ke<sup>1,*</sup>, Yuchen Shi<sup>1,*</sup>, Jianfeng He<sup>1,*</sup>, Dahu Feng<sup>1,*</sup>, Wei Wen<sup>1,*</sup>, Di Yin<sup>1,*</sup>, Bo Jiang<sup>2,*</sup>, Ruizhi Qiao<sup>1,*,‡</sup>

Zhifeng Shen<sup>1</sup>, Wensheng Lu<sup>1</sup>, Taian Guo<sup>1</sup>, Longhui Zhang<sup>1</sup>, Qiang Liu<sup>1</sup>, Jiahao Wang<sup>1</sup>, Shuhao Chen<sup>1</sup>, Zhenglei Zhou<sup>1</sup>, Xinpeng Zhang<sup>1</sup>, Junru Lu<sup>1</sup>, Lingfeng Qiao<sup>1</sup>, Zihan Xu<sup>1</sup>, Mengdan Zhang<sup>1</sup>, Peixian Chen<sup>1</sup>, Sihan Liu<sup>1</sup>, Pengcheng Yang<sup>1</sup>, Xiaoqian Ma<sup>1</sup>, Ke Li<sup>1</sup>, Weibo Gu<sup>1</sup>, Fan Ye<sup>1</sup>

1Tencent
2Shanghai Jiao Tong University
*Core contributors
†Project lead
‡Corresponding author

## Abstract

Modern hybrid foundation models combine sparse or windowed attention caches with fixed-size recurrent linear states, creating two bottlenecks for parallel block speculative decoding. On the memory side, dedicated sliding-window attention (SWA) draft caches add serving overhead, complicate prefill-decode (PD) disaggregation, and degrade sharply on distant context-retrievable tokens, whereas drafters that share only target attention caches miss the query-resolved representations written into target linear states as the target processes the prompt. On the coordination side, parallel draft slots either lack intra-trunk interaction or pass post-FFN low-rank codes that blur token identity. We present DSpine2, a parallel block drafter built around Dual-Path Memory, which pairs shared target attention caches for direct prefix lookup with parallel continuation of target linear states carrying query-resolved context, and Token Spine, which passes sparse token expectations in native embedding space before the upper feed-forward layers ahead of Fused Readout. Across Qwen4-35B-A3B, Qwen3.5-9B, and GLM-5.3-Flash, DSpine2 outperforms SWA and shared-KV baselines across every evaluated domain and delivers up to 3.65× end-to-end decoding speedup in SGLang. Scaling training to a 261B-token 128K corpus further lifts Qwen4-35B-A3B acceptance from 4.25 to 4.74 Mean Accepted Length (+11.6%) and leads our unified SpecDiag evaluation and token-level diagnostic framework, while transferring cleanly to DeepSeek-V4.1-Flash.

## 1 Introduction

Lossless speculative decoding accelerates autoregressive generation by proposing multiple continuation tokens with a lightweight drafter and verifying them in a single target pass [5, 17]. Blockwise parallel drafters [6, 27] amortize draft cost further by predicting an entire block of future positions concurrently in one forward pass. Long-context application workloads increasingly test this paradigm across chain-of-thought reasoning, repository-scale software engineering and fill-in-the-middle edits, retrieval-augmented generation, and structured JSON or CLI tool use.

In modern hybrid foundation models, sequence memory is split between attention key-value (KV) caches and fixed-size recurrent linear states: `Qwen4-35B-A3B` [24] interleaves Gated DeltaNet (GDN) [35] layers with Qwen Sparse Attention (QSA); `Qwen3.5-9B` [23] pairs GDN with Grouped-Query Attention (GQA); and `GLM-5.3-Flash` [36] combines Key-Driven Linear Attention (KDA) with Dynamic Sparse Multi-head Latent Attention (DSA-MLA). Existing parallel block drafters face two fundamental limitations on such targets. The first lies in prefix memory access. Maintaining a dedicated sliding-window attention (SWA) [2] draft cache consumes per-request memory and bandwidth at high concurrency. It also complicates prefill-decode (PD) disaggregated serving and recomputation-free agentic KV reuse [8, 38]: whenever prefill workers or context-reuse pipelines populate only target states, dedicated draft caches arrive unpopulated at decode time and force either extra draft-side prefill or cross-node draft KV transfer. Worse, once relevant context falls outside the local window, SWA drafters lose over 40% of acceptance on context-retrievable tokens such as repository identifiers, API signatures, and cited passages (Section 5.4).

**Figure 1. Multi-backbone acceptance and unified SGLang serving speedup.** (a) Controlled greedy Mean Accepted Length (MAL) across three hybrid foundation models, with parenthetical gains measured over `DFlash2`. (b) End-to-end Time-Per-Output-Token (TPOT) speedup across batch concurrencies on `Qwen4-35B-A3B` in SGLang.

Conversely, sharing only target attention KV caches in place, as in `DFly2`<sup>1</sup>, preserves stateless PD handoff but leaves target GDN or KDA states unread. As our causal interventions reveal (Section 2.2), a hybrid target’s two memory structures carry evidence at different prefix locations: shared attention KV gives the drafter direct access to selected source tokens, whereas upper recurrent linear states expose answer-dependent representations written as the target processes the current query.

The second limitation lies in intra-block token coordination. When a drafter predicts multiple future positions simultaneously in one trunk pass, downstream slots refine hidden representations without knowing which lexical branch earlier positions are committing to, causing multi-slot horizon drift and diffuse trunk logits. Although `DSpine1` introduced intra-trunk token passing across layers, it routes messages through a compressed low-rank code bottleneck after each layer’s feed-forward network (FFN) at every trunk layer. Compressing token expectations into post-FFN latent codes blurs discrete token identity and prevents the high-capacity FFN blocks from nonlinearly integrating earlier lexical choices.

We introduce DSpine2, a parallel block drafter that addresses both bottlenecks through two architectural designs, yielding consistent acceptance and serving gains across hybrid backbones (Figure 1). First, Dual-Path Memory shares upper-layer target attention KV caches directly in place while querying and advancing target linear states across draft positions in parallel via boundary-aligned causal filtering and closed-form compact-WY continuation [26, 34]. On hybrid targets, this in-place co-reading avoids dedicated draft KV caches and keeps drafting stateless under PD disaggregation while combining direct source-token lookup from shared attention KV with query-resolved representations from target recurrent states. Second, upgrading `DSpine1`’s post-FFN code bridge, Token Spine forms sparse shifted token expectations directly in the target’s native embedding space and injects them before the upper feed-forward layers, allowing high-capacity FFNs to integrate predecessor lexical commitments nonlinearly ahead of Fused Readout.

Our main contributions are fourfold:

- **Role of target linear states in speculative drafting.** Through prefix-swap and write-suppression diagnostics (Sections 2.2 and 5.2), we show that shared attention KV and target recurrent linear states carry evidence along complementary paths: attention KV provides direct lookup of selected source records, whereas upper recurrent states expose query-resolved, answer-dependent features written as the target processes the query and recent pre-anchor context. Building on this finding, Dual-Path Memory queries and advances target linear states across parallel draft positions in closed form without dedicated draft KV caches or PD-disaggregation draft prefill.

- **DSpine2 architecture and unified SGLang serving acceleration.** Combining Dual-Path Memory, Token Spine, and Fused Readout (Section 2), DSpine2 generalizes cleanly across `Qwen4-35B-A3B`, `Qwen3.5-9B`, `GLM-5.3-Flash`, and `DeepSeek-V4.1-Flash`, outperforming SWA and shared-KV baselines across every evaluated domain and delivering up to 3.65× end-to-end decoding speedup in SGLang (Sections 5.1 and 5.3).

> 1 `https://github.com/Tencent/AngelSpec`.

**Figure 2. DSpine2 architecture.** Coupled to frozen target fθ, DSpine2 initializes anchor xa and parallel `MASK` slots with intermediate target hidden taps (Slot Init), reads shared target attention caches in Lower Layers, and co-reads shared attention caches alongside target recurrent linear state S via boundary-aligned causal filtering (Conv), closed-form WY continuation, and channel gate γ in Dual-Path Memory. In the upper trunk layers, Token Spine projects states through P to gather top-k expectations ˆe from frozen E and injects causal cross-attention A scaled by α ahead of the FFN. Final trunk states enter Fused Readout, combining parallel top-k shortlist extraction over frozen Wlm with sequential one-hop refinement g conditioned on each slot’s selected predecessor ˆy.

- **Large-scale two-phase data scaling.** We curate a decontaminated 261B-token two-phase 128K foundation-and-annealing corpus spanning long documents, repository code, multi-step reasoning, and multimodal vision-language trajectories (Section 3.2). Scaling DSpine2 on this corpus lifts eight-suite greedy acceptance on `Qwen4-35B-A3B` from 4.25 to 4.74 MAL (+11.6%) and generalizes strongly to long-context agentic and multimodal workloads (Section 5.4).

- `SpecDiag` **unified evaluation and token-level attribution framework.** Moving beyond short, single-turn benchmarks and opaque scalar averages, we introduce `SpecDiag` (Section 4), pairing a 3,300-trajectory 128K long-horizon and multimodal suite with four-layer token-level attribution across capability domains, internal `<think>` cognitive categories, prefix retrieval distances, and first-rejection root causes.

## 2 DSpine2 Architecture

At each speculative decoding step following a verified anchor token xa at sequence index a, DSpine2 processes B parallel draft slots i ∈{0, . . . , B −1} to propose continuation tokens ˆy1, . . . , ˆyB (B = 7 on the three hybrid backbones and B = 8 on `DeepSeek-V4.1-Flash`, where block size B denotes proposed draft tokens excluding the anchor; Figure 2), which the target verifies alongside xa in a single pass. Every instantiation shares the target model’s frozen input embedding matrix E ∈R<sup>|V|×d</sup> and language-model head Wlm ∈R<sup>|V|×d</sup> directly in place without vocabulary duplication. On hybrid backbones, DSpine2 reads target memory directly in place without a dedicated draft KV cache—allowing decode workers in PD-disaggregated deployments to draft immediately from transferred target states without draft-side prefill—while on attention-only `DeepSeek-V4.1-Flash` it pairs shared sparse MLA retrieval with a compact 128-token local SWA cache. During training, known teacher predecessors let the trunk and one-hop readout execute in a single parallel pass; during serving, the parallel trunk and B lightweight one-hop readout updates run inside one static CUDA Graph.

### 2.1 Slot Initialization and Unified Backbone Instantiation

At slot initialization (Slot Init in Figure 2), DSpine2 normalizes intermediate target hidden-state taps captured during the previous verification step, projects them through a rank-512 SiLU bottleneck, and fuses them with the target’s final hidden state (Section A.1). Anchor row i = 0 adds this fused context through a zero-initialized channel gate so initialization preserves e(xa), while rows i ∈{1, . . . , 6} combine anchor-scaled learned slot states with per-slot context adapters. Each trunk layer ℓ∈{0, . . . , L −1} applies Rotary Position Embedding (RoPE) [28], a two-tap depthwise sublayer convolution, target memory reading, and a SwiGLU feed-forward block, replaced by a Mixture-of-Experts (MoE) block on `DeepSeek-V4.1-Flash`. Table 1 summarizes how DSpine2 instantiates across four distinct target architectures.

**Table 1. Unified DSpine2 instantiation across four foundation backbones** (B = 7 proposed draft tokens on hybrid backbones and B = 8 on `DeepSeek-V4.1-Flash`; shared frozen E and Wlm). Active exported parameter counts are listed.

| Target Backbone | Target Memory | Draft Trunk | Dual-Path Memory | Spine & Readout | Params |
|---|---|---|---|---|---|
| `Qwen4-35B-A3B` | 30 GDN + 10 QSA | 5L Dense-6144 | 5×QSA + GDN (34, 38) | 2-Hop + Top-1K Readout | 561.0M |
| `Qwen3.5-9B` | 24 GDN + 8 GQA | 5L Dense-8192 | 5×GQA2K + GDN (26, 30) | 2-Hop + Top-1K Readout | 1,359.9M |
| `GLM-5.3-Flash` | 34 KDA + 11 DSA | 5L Dense-12288 | 5×DSA + KDA (42, 44) | 2-Hop + Top-1K Readout | 2,035.3M |
| `DeepSeek-V4.1-Flash` | MLA + MoE (Attn) | 3L MoE + SWA-128 | Shared MLA (γ<sup>(ℓ)</sup>=0) | 2-Hop + Top-1K Readout | –<sup>†</sup> |

> †Attention-only target without recurrent linear states; Dual-Path Memory reduces to shared sparse MLA retrieval paired with a 128-token local SWA window while Token Spine and Fused Readout remain identical (Section 5.4).

### 2.2 Dual-Path Memory

**Why linear states remain necessary alongside shared attention KV.** Once a drafter shares the target model’s attention KV caches directly in place, a natural question arises: why read the target’s recurrent linear states at all? Consider a long-context lookup prompt containing hundreds of key-value entries—such as `R201 = yellow` placed thousands of tokens earlier—and ending with the query `Requested record: R201 ... R201 =`, where the drafter must propose `yellow` immediately after the verified anchor `=`. In a hybrid backbone such as `Qwen4-35B-A3B` (30 GDN linear layers interleaved with 10 sparse QSA layers), the two memory structures maintain fundamentally different views of this prefix. Attention KV caches retain explicit token-indexed key-value slots, enabling direct lookup of the distant `R201 = yellow` entry whenever those positions are selected. By contrast, each recurrent linear layer compresses the prefix into a single fixed-size state matrix S<sup>(ℓ)</sup><sub>a−1</sub> ∈R<sup>dh×dh</sup> per head whose early writes decay over long spans. Yet as the target model processes the final query `R201`, its earlier attention layers retrieve the distant value and its upper linear layers write a freshly resolved, query-conditioned representation into S<sup>(ℓ)</sup><sub>a−1</sub> right before the anchor. Reading only shared attention KV discards this pre-resolved summary and forces a shallow five-layer drafter to re-derive the multi-hop lookup from raw prefix tokens alone.

**Causal prefix interventions and core findings.** To test this hypothesis on frozen `Qwen4-35B-A3B` and DSpine2, we construct paired lookup prompts (`R201 = yellow` vs. `R201 = amber`) that share the exact same query suffix and verified anchor `=`, holding recipient hidden taps, sparse indices, and boundary states fixed (Figure 3; experimental details and secondary controls appear in Section A.1). Because shared QSA stores per-token slots whereas upper GDN (L34, L38) stores only a fixed-size state matrix S<sup>(ℓ)</sup><sub>a−1</sub>, we intervene on the two paths according to their state structure: for QSA, we directly substitute the donor’s cached key-value entries at the target span; for GDN, we substitute the donor’s per-step recurrence inputs (projected keys, values, decay factors, and write gates) only at the target span, replay the GDN state recurrence from the start of the prefix up to index a −1 to recompute ˜S<sup>(ℓ)</sup><sub>a−1</sub>, and feed this recomputed state matrix to the drafter.

First-slot logit shifts toward the donor answer reveal a clear double dissociation (Figure 3a). Beyond 2K-token distance, swapping the distant source record shifts draft preference through shared QSA (1.00 logits) while leaving upper GDN unchanged (0.01 logits). Conversely, swapping recurrence inputs across the final query span shifts preference strongly through upper GDN (4.89 logits vs. 0.29 through QSA), remaining invariant across retrieval distances up to 5K tokens even though the query tokens themselves are identical across paired runs. Two complementary probes confirm that this mechanism generalizes to natural generation: suppressing prefix value writes across free-form long-text excerpts concentrates GDN loss sensitivity within the final eight pre-anchor tokens (+0.13 nats/token while remaining near zero on distant spans; Figure 3b), and restoring pre-anchor GDN states at fixed verification boundaries consistently improves multi-slot draft survival across reasoning and coding benchmarks (+0.19 matched tokens per round; Figure 3c). Together, these results show that shared attention KV provides direct lookup of distant source tokens, whereas upper recurrent linear states carry a localized, query-resolved representation accumulated immediately before the anchor.

**Figure 3. Complementary prefix paths and drafting utility of target linear states on frozen `Qwen4-35B-A3B` and DSpine2** (full protocol in Section A.1). (a) Across retrieval distances up to 5.2K tokens, swapping cached K/V in the distant source record shifts first-slot preference through shared Sparse QSA (1.00 vs. 0.01 logits beyond 2K), whereas swapping recurrence inputs across the final query shifts preference strongly through upper Linear GDN (4.89 vs. 0.29 logits). (b) Suppressing prefix value writes on natural 6K-token excerpts concentrates GDN loss sensitivity in the final eight pre-anchor tokens (+0.13 nats/token). (c) Restoring historical pre-anchor GDN states at fixed verification boundaries lifts multi-slot survival by up to +3.7 percentage points (4.13 →4.32 matched tokens).

**From observation to Dual-Path Memory design.** Dual-Path Memory maps these three empirical properties directly into the draft trunk (Figure 2). First, reflecting the division between distant token lookup and query-resolved state (Figure 3a), lower trunk layers read only the target’s shared attention caches in place—sparse QSA on `Qwen4-35B-A3B`, sink-windowed GQA on `Qwen3.5-9B`, and compressed DSA-MLA latents on `GLM-5.3-Flash`—while upper trunk layers co-read shared attention caches alongside the target’s upper linear states S<sup>(ℓ)</sup><sub>a−1</sub>. Second, because GDN sensitivity concentrates in the immediate pre-anchor window (Figure 3b), Dual-Path Memory aligns the boundary transition by prepending the target’s last three same-document pre-anchor states to the seven draft states before a four-tap causal convolution Conv4, SiLU activation, and per-head ℓ2 query/key normalization. Third, to sustain multi-slot survival across all seven proposed tokens (Figure 3c) without sequential seven-step unrolling, Dual-Path Memory advances S<sup>(ℓ)</sup><sub>a−1</sub> in parallel via compact-WY delta-rule continuation [26, 34]. Because within-block key overlaps and cumulative log-decays form a 7 × 7 strictly lower-triangular matrix L satisfying L<sup>7</sup> = 0, the inverse factors in closed form as (I + L)<sup>−1</sup> = (I −L)(I + L<sup>2</sup>)(I + L<sup>4</sup>) and evaluates in four 7 × 7 matrix multiplications (Proposition A.1 in Section A.1, complementing target-side tree WY verification [12]). Each upper trunk layer blends both memory paths via

$$h^{(\ell)} \leftarrow h^{(\ell)} + \mathrm{Attn}_{\mathrm{shared}}\big(h^{(\ell)}, M^{(\ell)}_{kv}\big) + \gamma^{(\ell)} \odot \mathrm{LinStateWY}\big(\mathrm{SiLU}(\mathrm{Conv4}(h^{(\ell)})), S^{(\ell)}_{a-1}\big), \tag{1}$$

where γ<sup>(ℓ)</sup> ∈R<sup>d</sup> is a lightweight channelwise gate—implemented as a static vector γ<sup>(ℓ)</sup> = g<sup>(ℓ)</sup><sub>base</sub> on `Qwen4-35B-A3B` and modulated by a two-scalar attention-sink factor [32] on `Qwen3.5-9B` and `GLM-5.3-Flash` (Section A.1).

### 2.3 Token Spine

In parallel block drafting, all seven active rows update hidden representations simultaneously inside a single trunk pass; without intra-trunk token passing, downstream rows refine features blind to which lexical branch earlier positions favor, scattering probability mass across incompatible continuations before readout. Prior intra-trunk coordination in `DSpine1` exchanges compressed 512-dimensional latent codes after each layer’s FFN across all five layers, which blurs discrete token identity through a low-rank bottleneck and prevents the high-capacity FFN from nonlinearly integrating predecessor choices. Conversely, averaging soft embeddings across thousands of vocabulary entries dilutes token identity in long-tail noise and incurs an expensive shortlist-wide matrix multiply.

DSpine2 addresses both issues with Token Spine, placed only in the upper two trunk layers immediately after Equation (1) and before each layer’s SwiGLU FFN (Figure 2). Sender rows s ∈{0, . . . , 5} pass normalized post-attention states through a low-rank SiLU translator P (Section A.1) to score a static 8,192-token frequent shortlist Ccore, retain only the top-k (k = 16) highest-scoring tokens Top16<sup>(ℓ)</sup><sub>s</sub> ⊂Ccore, and renormalize probabilities ˜p<sup>(ℓ)</sup><sub>s</sub>(v) over those 16 entries to form a shifted soft-token embedding ˆe<sup>(ℓ)</sup><sub>s+1</sub> in the target’s native embedding space, anchored by ˆe<sup>(ℓ)</sup><sub>0</sub> = e(xa). An eight-head 7 × 7 causal ALiBi [22] cross-attention module A aggregates ¯ˆe<sup>(ℓ)</sup><sub>0:i</sub> and writes an RMS-scaled residual directly into the pre-FFN state:

$$\hat{e}^{(\ell)}_{s+1} = \sum_{v\in \mathrm{Top16}^{(\ell)}_s} \tilde{p}^{(\ell)}_s(v)\, e(v),$$

$$h^{(\ell)}_{\text{pre-FFN},i} = h^{(\ell)}_i + \alpha_\ell \mathrm{RMS}(h^{(\ell)}_i)\, W^{(\ell)}_{\mathrm{sp}}\, \mathrm{CausalAttn}_{7\times 7}\big(\bar{h}^{(\ell)}_i, \bar{\hat{e}}^{(\ell)}_{0:i}\big), \tag{2}$$

where ¯x = RMSNorm(x) and αℓ∈R is a learned hop scale. Injecting Equation (2) before the FFN lets the upper two SwiGLU blocks integrate predecessor lexical commitments nonlinearly with unit backward gradient scale, replacing an 8,192-way dense shortlist multiply with a 16-token gather.

### 2.4 Fused Readout

After the final trunk layer produces raw states hL := h<sup>(L)</sup><sub>raw,0:6</sub>, Fused Readout extracts a fixed candidate shortlist Ci = Top-1024(Wlmh<sup>(L)</sup><sub>raw,i</sub>) across all seven rows simultaneously via a single parallel projection against frozen Wlm. Seeded by y0 = xa, sequential token selection over i = 0, . . . , 6 applies a one-hop local SwiGLU update g conditioned on ¯h<sup>(L)</sup><sub>raw,i</sub> and the frozen input embedding ¯e(yi) of the immediately chosen predecessor token to rescore Ci:

$$\tilde{h}_i = h^{(L)}_{\mathrm{raw},i} + W_{\mathrm{down}}\Big(\mathrm{SiLU}\big(W_{\mathrm{gate}}[\bar{h}^{(L)}_{\mathrm{raw},i}; \bar{e}(y_i)]\big) \odot W_{\mathrm{up}}[\bar{h}^{(L)}_{\mathrm{raw},i}; \bar{e}(y_i)]\Big),$$

$$\ell_{i+1}(v) = w_{\mathrm{lm}}(v)^\top \tilde{h}_i \quad (v\in C_i), \tag{3}$$

selecting yi+1 = arg maxv∈Ci ℓi+1(v) under greedy decoding or sampling from the softmax over Ci under stochastic decoding. Because Equation (3) depends only on row i’s trunk state h<sup>(L)</sup><sub>raw,i</sub> and immediate predecessor yi, teacher-forced parallel training and step-by-step serving execute identically at every matching prefix position within a single static CUDA Graph (Section 5.3).

## 3 Data Curation and Training Protocol

### 3.1 Controlled Multi-Backbone On-Policy Corpora and Position-Aware Objective

To compare architectures cleanly across hybrid targets without confounding data differences, we train all controlled baselines and ablations on matched on-policy trajectory corpora generated directly by each frozen target model and decontaminated against an eight-benchmark 13-gram index. Across the three hybrid backbones—`Qwen4-35B-A3B`, `Qwen3.5-9B`, and `GLM-5.3-Flash`—every drafter trains for five full epochs over 1.26M target trajectories spanning up to 32K context, where roughly two-thirds of trajectories include explicit reasoning traces and each epoch covers 8.4B–11.3B tokens. All models on a given target share the exact trunk width in Table 1, a cosine learning-rate schedule decaying from 5 × 10<sup>−4</sup> to 2.5 × 10<sup>−5</sup> with 0.01 weight decay, and identical random seeds.

**Direct trunk supervision and `DPaCE-0.5` objective.** Adapting Dynamic Position-Aware Cross-Entropy [30] into `DPaCE-0.5`, we supervise the Fused Readout distribution pi+1 with a slot-wise blend of 0.10 cross-entropy and 0.90 ℓ1 probability matching weighted by detached cumulative overlap survival, together with a 0.05 prefix-rejection penalty (Section A.2). DSpine2 combines this readout loss with two auxiliary terms of weight 0.25: forward Kullback-Leibler distillation over the static Ccore shortlist on the two Token Spine hops (Equation (2)), and full-vocabulary `DPaCE-0.5` supervision applied directly to the raw trunk logits Wlmh<sup>(L)</sup><sub>raw</sub>. Supervising h<sup>(L)</sup><sub>raw</sub> directly aligns the trunk with Pass-1 candidate extraction, ensuring high-recall Top-1024 shortlists from a single parallel Wlm projection.

### 3.2 Scaled 261B-Token 128K Two-Phase Corpus on `Qwen4-35B-A3B`

To study large-scale parallel drafting across full 128K-token horizons and multimodal inputs on `Qwen4-35B-A3B`, we curate a 261.2B-token corpus of 16.26M sequences (Table 2) spanning long documents, repository code, multistep reasoning, and multimodal vision-language trajectories packed with image-atomic chunking and 3D Multimodal RoPE coordinates:

1. **Deduplication and language filtering.** Exact and near-duplicate windows and repetitive boilerplate spans are filtered, and combined language-tag, script, and character-set checks retain clean English, Chinese, and code sequences across the entire corpus.

2. **Benchmark exclusion and contamination audits.** Curation enforces SHA-256 prompt-digest filters and our eight-suite 13-gram index (Section B), verified to produce zero overlap hits across both text and multimodal splits.

3. **Two-phase curriculum and offline training.** Training is organized into disjoint Phase 1 Foundation data (86.2% of tokens) followed by reasoning- and code-dense Phase 2 Annealing data (13.8% of tokens), more than doubling the reasoning-token share among supervised positions from 24.1% to 55.0%. We adopt an offline training pipeline across three epochs (Section 5.4).

**Table 2. Two-phase 261.17B-token 128K scaling corpus by task modality** (16.26M total sequences across disjoint Phase 1 Foundation and Phase 2 Annealing splits). Token volume, corpus share, mean sequence length, supervised tokens, and internal `<think>` tokens are reported per modality slice.

| Phase & Modality | Total Tokens | Share | Mean Len. | Supervised | `<think>` |
|---|---|---|---|---|---|
| _Phase 1: Foundation Phase (86.2% of corpus)_ | | | | | |
| Reasoning & general text | 188.55B | 72.2% | 38.5K | 46.77B | 15.20B |
| Long-context documents & code | 20.34B | 7.8% | 17.1K | 19.99B | 0.00B |
| Multimodal vision-language | 8.60B | 3.3% | 2.2K | 1.70B | 0.24B |
| Math & formal STEM | 7.53B | 2.9% | 2.7K | 4.19B | 2.07B |
| **Phase 1 Subtotal** | **225.02B** | **86.2%** | **17.4K** | **72.65B** | **17.51B** |
| _Phase 2: Annealing Phase (13.8% of corpus)_ | | | | | |
| Long-horizon reasoning | 21.59B | 8.3% | 42.3K | 5.02B | 3.72B |
| Math & formal STEM | 7.91B | 3.0% | 10.7K | 3.42B | 2.58B |
| Multimodal vision-language | 3.85B | 1.5% | 2.1K | 0.68B | 0.18B |
| Repository code & FIM | 2.80B | 1.1% | 9.0K | 2.66B | 0.00B |
| **Phase 2 Subtotal** | **36.15B** | **13.8%** | **10.8K** | **11.78B** | **6.48B** |
| **Combined Corpus (16.26M sequences)** | **261.17B** | **100.0%** | **16.1K** | **84.43B** | **23.99B** |

## 4 `SpecDiag`: Unified Evaluation and Token-Level Attribution

### 4.1 Motivation: Blind Spots of Conventional Speculative Evaluation

Standard speculative decoding evaluations exhibit two structural blind spots when applied to modern reasoning and agentic foundation models. First, prevailing studies concentrate on short, single-turn benchmarks such as `GSM8K`, `HumanEval`, and `MT-Bench`, where prompts rarely exceed 1K–2K tokens and completions are self-contained. Because the entire prompt fits comfortably inside a local sliding window, such tasks hide the prefix-truncation cliff and memory-scaling trade-offs that govern real long-horizon workloads—including multi-file repository patching, fill-in-the-middle (FIM) code edits, multi-turn tool and CLI orchestration, 16K–128K document retrieval, strict JSON/SQL generation, and multimodal vision-language reasoning.

Second, existing benchmarks report only a single trajectory-averaged acceptance scalar. Treating every generated token identically obscures where and why speculative drafting succeeds or fails. Modern reasoning models spend nearly half of their output budget inside internal `<think>` traces before emitting visible prose or structured tool calls, and token predictability within `<think>` varies dramatically between verbatim context verification and abrupt mid-thought pivots. Moreover, an aggregate acceptance drop cannot distinguish an irreducible high-entropy branch in the target distribution from preventable drafter bottlenecks such as out-of-window identifier lookup failures or multi-slot horizon drift across parallel draft positions. We design `SpecDiag` to close both gaps within one unified benchmark and token-level post-hoc attribution framework (Figure 4).

**Figure 4.** `SpecDiag` **128K suite composition and four-layer token-level attribution.** Left: 1,000 Standard Suite and 2,000 Long-Horizon Workflow text trajectories spanning five context bands up to 128K tokens, accompanied by 300 Multimodal VL trajectories. Right: Hierarchical `L0`–`L3` annotation decomposing runtime context, eight capability domains, output channels with four `<think>` cognitive categories (12 sub-scenarios), prefix retrieval distance d, and seven-rule first-rejection attribution.

### 4.2 Benchmark Suites and Evaluation Protocol

Our experimental evaluation pairs a controlled multi-backbone suite for cross-architecture studies with the full 128K `SpecDiag` diagnostic suite:

- **Controlled eight-suite multi-backbone protocol.** For controlled architecture comparisons and component ablations across `Qwen4-35B-A3B`, `Qwen3.5-9B`, and `GLM-5.3-Flash` (Sections 5.1 and 5.2), we evaluate every checkpoint on 1,403 contiguous target rollouts spanning five short-to-medium benchmarks—`GSM8K` [9], `MBPP`, `HumanEval` [7], `MATH-500`, and `MT-Bench` [37]—and three long-context benchmarks—`LongSpec` [33], `CodeSpan`, and `LongSWE-Bench`. We report unweighted Macro-8 Mean Accepted Length (MAL) and domain averages under greedy decoding and stochastic sampling (T = 1.0, p = 0.95, k = 20); across all three hybrid targets, offline greedy replay matches live step-by-step decoding with zero round-count discrepancy.

- `SpecDiag` **128K long-horizon and multimodal suite.** To evaluate scaled drafting and perform token-level attribution across realistic context horizons (Section 5.4; construction details in Section B), `SpecDiag` curates 3,000 text trajectories across five context bands from 0–4K up to 64K–128K tokens alongside 300 Multimodal VL trajectories covering UI-to-code, document/chart OCR, and visual STEM reasoning. The text corpus combines a 1,000-prompt **Standard Suite** drawn from fifteen held-out academic splits with a 2,000-prompt **Workflow Suite** of decontaminated long-horizon trajectories spanning multi-turn agent tool loops, repository edits, structured schemas, and long-document dialogue. Given Nn scored output tokens and Rn verification rounds on trajectory n, aggregate acceptance is MAL = (∑n wnNn)/(∑n wnRn), weighting the eight capability domains equally in Balanced MAL and weighting Workflow Suite strata by task-length and domain proportions in Workflow-Weighted MAL.

### 4.3 Four-Layer Hierarchical Token Attribution

Every trajectory and generated token in `SpecDiag` receives deterministic post-hoc labels across four orthogonal layers (Figure 4):

1. **Layers `L0` and `L1`: Runtime envelope and capability domains.** Layer `L0` records prompt-length band (0–4K through 64K–128K), thinking mode, interaction depth, and language mix (English, Chinese, or bilingual code). Layer `L1` maps each trajectory into eight text capability pillars spanning 24 sub-capabilities—`C1` Code Generation, `C2` Repository SWE & FIM, `C3` Agentic Tool & CLI, `C4` Math & Logic, `C5` Domain STEM, `C6` Long-Context RAG, `C7` Structured JSON/SQL, and `C8` Bilingual Dialogue—plus Multimodal VL.

2. **Layer `L2`: Stream channels and four-category `<think>` taxonomy.** Layer `L2` segments every output token stream into five structural channels: internal `<think>` traces (46.6% of generated tokens), visible response prose (38.8%), structured `<tool_call>` JSON payloads (13.3%), FIM completions (0.7%), and protocol control tokens (0.6%). Because `<think>` accounts for nearly half of all output tokens yet spans heterogeneous reasoning behaviors, `SpecDiag` further classifies `<think>` spans into four cognitive categories covering twelve sub-scenarios:

   - **Grounded Recall & Verification (42.0% of `<think>`):** verbatim code or passage quoting, checking stated prompt constraints and intermediate tool states, and rehearsing draft phrasing;

   - **Code, Math & Outline Tracing (9.5%):** dry-running inline code or CLI snippets, symbolic and numerical formula derivation, and structured step-by-step outlining;

   - **Step Planning & Tool Selection (5.0%):** selecting the next tool or file action and formulating high-level bilingual execution strategies;

   - **Open Reasoning & Reflective Pivots (43.4%):** mid-thought self-corrections and pivots (such as `Wait` or `Actually`) alongside unconstrained deductive exploration, representing the highest-entropy reasoning regime.

3. **Layer `L3`: Prefix retrieval distance and first-rejection attribution.** At each output position, Layer `L3` locates the most recent causal ≥3-gram prefix match whose continuation matches the target token to assign exact prefix retrieval distance d across six regimes aligned to the W = 2,048 SWA boundary (`Novel`, d ≤128, 129–2K, 2K–8K, 8K–32K, and 32K–128K), alongside full-vocabulary target Shannon entropy Htgt. At the first rejected slot of every verification round, `SpecDiag` applies seven mutually exclusive, priority-ordered rules (Table 9) to separate irreducible high-entropy target branching from in-window retrieval misses, beyond-2K retrieval misses, protocol/path errors, slot-0 calibration errors, and multi-slot horizon drift.

## 5 Experimental Results

We evaluate DSpine2 along four dimensions: controlled five-epoch multi-backbone comparisons across `Qwen4-35B-A3B`, `Qwen3.5-9B`, and `GLM-5.3-Flash` (Section 5.1); leave-one-out component ablations and linear-state diagnostics (Section 5.2); unified SGLang 1.0.0 draft latency, KV-paradigm memory scaling, and end-to-end TPOT speedups (Section 5.3); and large-scale 261B-token scaling with token-level `SpecDiag` attribution and cross-family adaptation to `DeepSeek-V4.1-Flash` (Section 5.4).

### 5.1 Controlled Multi-Backbone Evaluation Across Three Hybrid Targets

Table 3 and Figure 5 compare DSpine2 against matched five-epoch baselines trained on the exact same 1.26M on-policy trajectories per target across all eight evaluation benchmarks (additional ablation and stochastic-sampling breakdowns appear in Section C).

Across all three hybrid targets and all 24 target-benchmark pairs (Figure 5), DSpine2 ranks first under both greedy and stochastic decoding without allocating a dedicated draft KV cache:

- **Sparse-KV + GDN MoE (`Qwen4-35B-A3B`).** Local SWA-2K drafters (`DSpark` and `DFlash2`) fall behind shared-KV `DFly2` by 0.78–0.99 MAL on long-context workloads because an independent SWA cache cannot inherit target QSA selections or attend beyond 2,048 tokens. Combining Dual-Path Memory over shared QSA caches and GDN states with Token Spine lifts DSpine2 to 4.25 greedy and 4.04 sampling Macro-8 MAL, outperforming `DFlash2` by more than 0.73 tokens per verification step and leading both `DSpine1` and full-vocabulary `DFly2` across every domain.

- **Windowed-GQA + GDN dense hybrid (`Qwen3.5-9B`).** DSpine2 reaches 4.95 greedy and 4.47 sampling Macro-8 MAL, exceeding 5.6 MAL across math and code suites and outperforming full-vocabulary `DFly2`, `DFlash2`, and `H-Spec` [14] on every benchmark. Notably, this five-epoch checkpoint also surpasses official large-corpus pretrained `DFlash` drafters that maintain 6.5–20.0 GiB of dedicated draft KV cache (4.78–4.86 greedy and 3.96–4.08 sampling MAL).

**Table 3. Controlled 5-epoch multi-backbone comparison across three hybrid foundation models** (1.26M on-policy trajectories per target, B = 7 draft tokens, N = 1,403 rollouts across 8 benchmarks). We report per-benchmark greedy MAL (T = 0.0) across five short-to-medium suites and three long-context suites alongside overall Macro-8 MAL under greedy (T = 0) and stochastic (T = 1) decoding. Persistent draft KV is measured at c = 32, L = 32K.

| Model | Draft KV | GSM8K | MATH | MBPP | HumanEval | MT-Bench | LongSpec | CodeSpan | LongSWE | Macro-8 T=0 | Macro-8 T=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| _`Qwen4-35B-A3B`_ | | | | | | | | | | | |
| `DSpark` | 0.31 GiB | 3.970 | 4.351 | 3.627 | 3.844 | 2.260 | 2.657 | 2.842 | 3.284 | 3.354 | 3.151 |
| `DFlash2` | 0.31 GiB | 4.155 | 4.458 | 3.737 | 4.016 | 2.343 | 2.836 | 3.098 | 3.460 | 3.513 | 3.250 |
| `DSpine1` | 0.00 GiB | 4.511 | 4.685 | 4.023 | 4.319 | 2.460 | 3.365 | 4.108 | 4.147 | 3.952 | 3.714 |
| `DFly2` | 0.00 GiB | 4.538 | 4.776 | 4.095 | 4.418 | 2.554 | 3.473 | 4.107 | 4.162 | 4.016 | 3.818 |
| **DSpine2** | **0.00 GiB** | **4.828** | **5.002** | **4.329** | **4.675** | **2.730** | **3.697** | **4.339** | **4.389** | **4.249** | **4.042** |
| _`Qwen3.5-9B`_ | | | | | | | | | | | |
| `DSpark` | 0.63 GiB | 4.946 | 5.429 | 4.939 | 5.222 | 3.731 | 3.147 | 4.532 | 4.044 | 4.499 | 4.004 |
| `H-Spec` | 0.00 GiB | 5.069 | 5.537 | 5.055 | 5.382 | 3.807 | 3.206 | 4.751 | 4.151 | 4.620 | 4.105 |
| `DSpine1` | 0.63 GiB | 5.081 | 5.526 | 5.070 | 5.360 | 3.834 | 3.241 | 4.674 | 4.187 | 4.622 | 4.129 |
| `DFlash2` | 0.63 GiB | 5.127 | 5.575 | 5.117 | 5.438 | 3.871 | 3.272 | 4.746 | 4.211 | 4.670 | 4.170 |
| `DFly2` | 0.00 GiB | 5.259 | 5.726 | 5.300 | 5.610 | 3.978 | 3.341 | 4.946 | 4.315 | 4.810 | 4.341 |
| **DSpine2** | **0.00 GiB** | **5.405** | **5.851** | **5.425** | **5.768** | **4.113** | **3.472** | **5.053** | **4.488** | **4.947** | **4.469** |
| _`GLM-5.3-Flash`_ | | | | | | | | | | | |
| `DSpark` | 1.25 GiB | 4.664 | 4.216 | 4.181 | 3.990 | 2.640 | 3.114 | 3.367 | 3.701 | 3.734 | 3.570 |
| `DFlash2` | 1.25 GiB | 4.836 | 4.358 | 4.302 | 4.088 | 2.690 | 3.171 | 3.447 | 3.792 | 3.836 | 3.691 |
| `DSpine1` | 0.00 GiB | 4.983 | 4.404 | 4.370 | 4.162 | 2.738 | 3.522 | 4.032 | 4.181 | 4.049 | 3.886 |
| `DFly2` | 0.00 GiB | 5.051 | 4.482 | 4.444 | 4.231 | 2.787 | 3.575 | 4.072 | 4.231 | 4.109 | 3.988 |
| **DSpine2** | **0.00 GiB** | **5.228** | **4.658** | **4.602** | **4.385** | **2.938** | **3.753** | **4.159** | **4.370** | **4.261** | **4.122** |

**Figure 5. Per-suite greedy MAL (T = 0) across all eight benchmarks on three hybrid targets** under matched 1.26M-trajectory five-epoch training (N = 1,403 rollouts). DSpine2 leads every benchmark across all three model families (24/24 suite comparisons).

- **Compressed DSA-MLA + KDA MoE (`GLM-5.3-Flash`).** Even when shared-KV `DFly2` is equipped with its full 11-layer MLA attentive correction head evaluated sequentially over all 155K vocabulary tokens, DSpine2 improves acceptance across every domain (4.26 vs. 4.11 greedy Macro-8 MAL) while eliminating sequential full-vocabulary projections.

### 5.2 Component Ablations and Linear-State Diagnostics

To quantify the contributions of Dual-Path Memory linear-state continuation, Token Spine, and Fused Readout, Table 4 and Figure 6 report self-referential leave-one-out ablations and parameter-matched pure-attention controls across all three hybrid backbones.

**Table 4. Leave-one-out component ablations and iso-parameter controls by domain** across three hybrid targets (1.26M trajectories, 5 epochs, N = 1,403), grouping **Math** (`GSM8K`, `MATH-500`), **Code** (`MBPP`, `HumanEval`), **Chat** (`MT-Bench`), and **Long-Ctx** (`LongSpec`, `CodeSpan`, `LongSWE`).

| Target & Ablation Arm | Params | Math | Code | Chat | Long-Ctx | T=0.0 | T=1.0 |
|---|---|---|---|---|---|---|---|
| _`Qwen4-35B-A3B`_ | | | | | | | |
| **DSpine2 (Full)** | **561.0M** | **4.915** | **4.502** | **2.730** | **4.142** | **4.249** | **4.042** |
| w/o Dual-Path (Linear) | 472.6M | 4.783 | 4.368 | 2.606 | 4.023 | 4.122 | 3.918 |
| w/o Token Spine | 551.0M | 4.801 | 4.405 | 2.675 | 4.045 | 4.153 | 3.948 |
| w/o Fused Readout | 519.1M | 4.690 | 4.295 | 2.600 | 3.981 | 4.064 | 3.786 |
| Iso-Param Pure-QSA (`FFN-7552`) | 572.7M | 4.624 | 4.262 | 2.519 | 3.895 | 3.997 | 3.800 |
| _`Qwen3.5-9B`_ | | | | | | | |
| **DSpine2 (Full)** | **1,359.9M** | **5.628** | **5.596** | **4.113** | **4.338** | **4.947** | **4.469** |
| w/o Dual-Path (Linear) | 1,225.1M | 5.590 | 5.565 | 4.052 | 4.297 | 4.907 | 4.427 |
| w/o Token Spine | 1,336.8M | 5.511 | 5.487 | 4.008 | 4.246 | 4.843 | 4.373 |
| w/o Fused Readout | 1,276.0M | 5.370 | 5.339 | 3.891 | 4.174 | 4.729 | 4.117 |
| Iso-Param Pure-GQA (Widened FFN) | 1,359.3M | 5.483 | 5.472 | 3.951 | 4.195 | 4.806 | 4.340 |
| _`GLM-5.3-Flash`_ | | | | | | | |
| **DSpine2 (Full)** | **2,035.3M** | **4.943** | **4.493** | **2.938** | **4.094** | **4.261** | **4.122** |
| w/o Dual-Path (Linear) | 1,759.9M | 4.869 | 4.429 | 2.829 | 4.017 | 4.185 | 4.045 |
| w/o Token Spine | 2,012.2M | 4.800 | 4.375 | 2.875 | 3.995 | 4.151 | 4.020 |
| w/o Fused Readout | 1,951.4M | 4.706 | 4.298 | 2.817 | 3.950 | 4.084 | 3.892 |

**Figure 6. Cross-backbone component attribution and slot-horizon acceptance (N = 1,403).** (a) Greedy Macro-8 MAL gain contributed by each module across three hybrid targets. (b) Conditional slot acceptance (ARk) across proposal slots 1 . . . 7 on `Qwen4-35B-A3B` (T = 0).

**Complementary module roles across proposal horizons.** Removing any major component consistently lowers acceptance across all three backbones (Table 4 and Figure 6a). Dropping the linear-state path of Dual-Path Memory costs 0.04–0.13 greedy MAL, with the largest drop occurring on sparse-attention `Qwen4-35B-A3B`; dropping Token Spine costs 0.10–0.11 MAL; and dropping the one-hop SwiGLU refinement in Fused Readout costs 0.18–0.22 greedy MAL and up to 0.35 MAL under T = 1.0 sampling. Reallocating parameter budget into wider pure-attention FFNs (`Iso-Param Pure-QSA` and `Iso-Param Pure-GQA`) trails DSpine2 by 0.14–0.25 MAL, confirming that the gains stem from Dual-Path Memory and Token Spine rather than raw parameter count. Across proposal positions (Figure 6b), Dual-Path Memory delivers its sharpest lift on the earliest slots where query-resolved linear-state features immediately sharpen anchor-adjacent predictions, whereas Token Spine and Fused Readout compound across deeper slots to sustain conditional acceptance through slot 7.

**Sparse-miss and fixed-anchor linear-state diagnostics.** Two frozen-weight diagnostics on `Qwen4-35B-A3B` further isolate how the recurrent linear state assists drafting beyond what shared sparse attention provides (Section 2.2). First, when all seven distant source-record tokens are removed from every draft QSA selection list while leaving target computation intact across 128 long-distance lookup trials, the first-slot logit margin advantage of the intact GDN state over a zeroed state rises from 0.74 to 1.12 logits—a paired increase of +0.38 logits, or +0.41 relative to removing an adjacent unrequested row—while substituting the opposing record’s GDN state reverses top-1 predictions in 6.25% of trials. Second, replaying greedy drafting from identical target verification boundaries across 832 eligible rounds on `GSM8K`, `MATH-500`, and `MBPP` (96 prompts; Figure 3c) with historical GDN states restored versus zeroed—retaining hidden taps, shared QSA caches, boundary convolution inputs, and within-block updates—improves cumulative slot agreement by 1.2–3.7 percentage points across slots 1 . . . 7 and raises mean matched draft tokens per round from 4.13 to 4.32 (+0.19 tokens).

### 5.3 Draft Inference Overhead, KV-Paradigm Memory, and Speedups

**Total draft memory across KV paradigms.** Summing draft weights, shortlist buffers, CUDA-Graph workspace, and persistent per-request draft KV caches at batch concurrency c = 32 (Figure 7c, with shared target E and Wlm adding no extra memory), a five-layer full-attention KV drafter grows linearly from 1.05 GiB at 2K context to 5.74 GiB at 32K and 20.74 GiB at 128K, while a hybrid four-SWA-plus-one-full drafter still reaches 4.99 GiB at 128K. Dedicated SWA-2K caches cap total memory on `Qwen4-35B-A3B` and add 0.63–1.25 GiB of extra KV on wider `Qwen3.5-9B` and `GLM-5.3-Flash` trunks, but lose direct attention beyond 2K tokens and require draft-cache population after PD handoff. On hybrid backbones such as `Qwen4-35B-A3B`, DSpine2 reads target memory in place without a dedicated draft KV cache, holding a flat footprint of 1.07 GiB in BF16 and 0.65 GiB all-in in FP8 from 2K through 128K.

**Table 5. Unified SGLang 1.0.0 static CUDA-Graph draft latency Tdraft and end-to-end TPOT speedup Ŝ(c, L)** over 1.00× autoregressive target decoding across three hybrid foundation models (Equation (4); target TAR and Tverify latencies are listed in Section A.2). Parentheses denote the draft KV paradigm. On 8-way tensor-parallel `GLM-5.3-Flash`, single-stream (c = 1) Macro-8 and Long-3 speedups are reported in the 2K and 32K c = 1 columns, respectively.

| Target & Drafter | Extra KV | Tdraft at 32K c=1 (ms) | c=8 | c=32 | Speedup (2K) c=1 | c=32 | Speedup (32K) c=1 | c=32 |
|---|---|---|---|---|---|---|---|---|
| _`Qwen4-35B-A3B`_ | | | | | | | | |
| `DSpark` (SWA) | 0.31 GiB | **0.84** | **0.92** | **1.15** | 2.77× | 2.08× | 2.30× | 2.06× |
| `DFlash2` (SWA) | 0.31 GiB | 0.91 | 1.03 | 1.42 | 2.85× | 2.13× | 2.45× | 2.19× |
| `DSpine1` (Shared-KV) | 0.00 GiB | 1.50 | 1.66 | 2.61 | 2.85× | 2.18× | 2.87× | 2.63× |
| `DFly2` (Shared-KV) | 0.00 GiB | 2.64 | 2.81 | 3.29 | 2.58× | 2.17× | 2.62× | 2.61× |
| **DSpine2 (Shared-KV)** | **0.00 GiB** | 1.30 | 1.55 | 2.67 | **3.15×** | **2.34×** | **3.12×** | **2.80×** |
| _`Qwen3.5-9B`_ | | | | | | | | |
| Official`DFlash` (Full-KV) | 20.00 GiB | 1.58 | 2.68 | 7.04 | **3.75×** | **3.27×** | 2.88× | 2.47× |
| `DSpark` (SWA) | 0.63 GiB | **1.35** | **1.46** | **2.05** | 3.50× | 3.09× | 2.84× | 2.79× |
| `DFlash2` (SWA) | 0.63 GiB | 1.45 | 1.60 | 2.32 | 3.59× | 3.16× | 2.94× | 2.89× |
| `DSpine1` (SWA) | 0.63 GiB | 1.70 | 1.81 | 2.55 | 3.49× | 3.10× | 2.86× | 2.83× |
| `DFly2` (Shared-KV) | 0.00 GiB | 5.10 | 5.32 | 5.99 | 2.88× | 2.80× | 2.36× | 2.65× |
| **DSpine2 (Shared-KV)** | **0.00 GiB** | 1.96 | 2.28 | 3.70 | 3.65× | 3.15× | **3.01×** | **2.94×** |
| _`GLM-5.3-Flash`_ | | | | | | | | |
| `DSpark` (SWA) | 1.25 GiB | **1.28** | **1.40** | **2.17** | 2.96× | – | 2.69× | – |
| `DFlash2` (SWA) | 1.25 GiB | 1.41 | 1.54 | 2.41 | **2.99×** | – | 2.70× | – |
| `DSpine1` (Shared-KV) | 0.00 GiB | 2.18 | 2.61 | 4.81 | 2.85× | – | 2.75× | – |
| `DFly2` (Shared-KV) | 0.00 GiB | 5.31 | 6.59 | 10.48 | 2.08× | – | 2.00× | – |
| **DSpine2 (Shared-KV)** | **0.00 GiB** | 2.23 | 3.49 | 7.95 | 2.98× | – | **2.86×** | – |

**Unified SGLang 1.0.0 benchmark and end-to-end TPOT speedups.** For an apples-to-apples speed evaluation, every drafter is benchmarked inside static CUDA Graph capture on the identical SGLang 1.0.0 runtime (Table 5 and Figure 7). Baselines execute their official SGLang 1.0.0 implementations—or direct ports onto the same SGLang 1.0.0 RMSNorm, depthwise convolution, FlashAttention, and FlashInfer `radix_topk` primitives—under their native candidate strategies, while DSpine2 runs our fused `sglang_dspine` operator kernels (Section A.2). End-to-end TPOT speedup over standard autoregressive target decoding TAR combines context-matched greedy acceptance MALB(L) (Short-5 at 2K, Long-3 at 32K, and Macro-8 / Long-3 on single-stream `GLM-5.3-Flash`) with target verification time Tverify (verifying B = 7 draft tokens alongside the anchor):

**Figure 7. Unified SGLang 1.0.0 draft-model latency and KV-paradigm memory scaling.** (a) Single-block CUDA-Graph draft latency Tdraft on `Qwen4-35B-A3B` at L = 32K across batch concurrencies c ∈{1, 4, 8, 16, 32}. (b) Draft latency scaling on `Qwen3.5-9B` at L = 32K, where full-attention draft KV bandwidth grows 4.45× by c = 32. (c) Total resident draft memory (weights, workspace, and persistent draft KV, log2 scale) across KV paradigms at c = 32 from 2K to 128K.

$$\hat{S}(c, L) = \frac{T_{AR}(c, L)\,\mathrm{MAL}_B(L)}{T_{\mathrm{verify}}(c, L) + T_{\mathrm{draft}}(c, L)}. \tag{4}$$

The latency and speedup curves highlight three practical findings across backbones. First, on `Qwen4-35B-A3B`, DSpine2’s 1.30 ms FP8 draft pass adds under 0.4 ms at c = 1 relative to minimal SWA-2K drafters, and its substantially higher acceptance yields the strongest TPOT speedups at every concurrency and context length—reaching 3.15× at 2K and 2.80×–3.12× at 32K, more than 0.6× faster than `DFlash2` at 32K (Figure 1b). Second, Pass-1 `Top-1024` candidate shortlisting avoids the seven sequential full-vocabulary projections of shared-KV `DFly2`, cutting single-stream draft latency by 2.0×–2.6× across all three targets and raising long-context speedup on `GLM-5.3-Flash` from 2.00× to 2.86×. Third, on `Qwen3.5-9B` at 32K context (Figure 7b), reading a 20 GiB full-attention draft KV cache causes official `DFlash` latency to climb 4.45× from c = 1 to c = 32, whereas DSpine2 sustains 2.94×–3.21× TPOT speedup (peaking at c = 8) and leads every baseline across all 32K batch sizes.

### 5.4 Large-Scale Scaling, `SpecDiag` Attribution, and Cross-Family Adaptation

**Data-scaling trajectory on `Qwen4-35B-A3B`.** Figure 8 tracks how acceptance scales with cumulative training tokens across the large-scale training run on `Qwen4-35B-A3B` (248B packed tokens per pass over the 261B corpus, reaching 744B training tokens across three passes). Across all periodic eight-benchmark evaluation checkpoints (Figure 8a), fixed-anchor Macro-8 acceptance climbs monotonically without early saturation, rising from 4.97 at 80B tokens to 5.30 at 744B tokens under greedy decoding and from 4.81 to 5.15 under T = 1 sampling. Every capability domain improves in lockstep as token volume grows (Figure 8b): Math rises from 5.34 to 5.76, Code from 5.18 to 5.51, Long-Context from 5.03 to 5.31, and open-ended Chat from 3.67 to 3.96. Evaluated end-to-end under full multi-round speculative rollouts, this large-scale training lifts eight-suite Macro-8 MAL over the five-epoch controlled model from 4.25 to 4.74 under greedy decoding (+11.6%) and from 4.04 to 4.66 under stochastic sampling (+15.4%).

**Domain-resolved `SpecDiag` results.** Table 6 evaluates this scaled checkpoint on the 3,000-trajectory `SpecDiag` suite against nine open-source baseline configurations (full eight-category breakdowns appear in Table 10), where B denotes proposed draft tokens per step excluding the anchor: shared-KV `DFly2-A` (B = 5), four target-native MTP depths (`Native MTP-314` through `MTP-617`, B = 3 . . . 6), three community SWA-2K `DFlash2` variants—`DFlash2-A`<sup>2</sup> (B = 7), `DFlash2-B`<sup>3</sup> (B = 7, long-context fine-tuned), and `DFlash2-C` (B = 15, top-32 selector on the same `DFlash` codebase)—and hybrid `DMTP`<sup>4</sup> (B = 7, four SWA layers plus one full-attention layer). Without allocating a dedicated draft KV cache, Scaled DSpine2 (B = 7) ranks first across every domain and capability category (`C1`–`C8`), achieving 4.07 Balanced and 4.24 Workflow-Weighted greedy MAL (3.97 and 4.14 under T = 0.6 sampling)—well ahead of hybrid `DMTP`, 15-token `DFlash2-C`, and `Native MTP-617`—while reaching 4.89 greedy MAL on 160 Multimodal VL trajectories.

> 2SpecForge `DFlash2` implementation: `https://github.com/sgl-project/SpecForge`.

> 3Block-diffusion `DFlash` / `DFlash2` codebase: `https://github.com/z-lab/dflash`.

**Figure 8. Large-scale training-token scaling on `Qwen4-35B-A3B` (N = 1,403 eight-suite rollouts).** (a) Overall eight-benchmark fixed-anchor Macro-8 MAL as a function of cumulative training tokens (80B–744B) under greedy (T = 0) and stochastic (T = 1) decoding. (b) Corresponding greedy MAL scaling trajectories broken down across Math, Code, Long-Context, and Chat suites.

**Figure 9. Token-level `SpecDiag` diagnostics on `Qwen4-35B-A3B` (3,000 text trajectories, 0–128K).** (a) Greedy MAL shift from the Standard Suite (1,000 prompts) to the Long-Horizon Workflow Suite (2,000 prompts). (b) Greedy MAL stratified by `L3` prefix retrieval distance d, contrasting the 41%–48% drop across W = 2,048 on SWA-2K drafters with DSpine2’s 6.74–7.01 MAL beyond 2K. (c) Greedy MAL across the four `L2 <think>` cognitive categories.

> 4Hybrid MTP-conditioned parallel drafter: `https://github.com/Sylvan820/sglang-dmtp`.

**Token-level attribution across retrieval distances, `<think>` categories, and rejection causes.** Figure 9 and Table 7 show how `SpecDiag` disentangles memory and coordination bottlenecks at the token level. Moving from the short-context Standard Suite to the Long-Horizon Workflow Suite (Figure 9a) reduces greedy MAL on `DFlash2-A`, `DFlash2-B`, and `DFlash2-C` by 0.56–0.69 tokens, whereas DSpine2 rises by +0.27 tokens from 3.96 to 4.23. Stratifying tokens by `L3` prefix retrieval distance (Figure 9b) pinpoints why: once retrieval distance exceeds 2,048 tokens, context-retrievable MAL drops by 41%–48% across all three SWA-2K `DFlash2` variants, whereas DSpine2 sustains 6.74–7.01 MAL from 2K through 128K without the 5.0 GiB linear-scaling draft KV cache of `DMTP`, cutting beyond-2K retrieval rejections by 90% from 35.9 to 3.6 per 1K output tokens (Table 7). Inside internal `<think>` traces (46.6% of all output tokens; Figure 9c and Table 7), the four cognitive categories separate the two architectural gains cleanly. On Grounded Recall & Verification (42.0% of `<think>`), Dual-Path Memory lifts DSpine2 to 5.08 MAL—roughly a full token ahead of B = 7 `DFlash2-A/B` (4.00–4.11) and 0.40 ahead of `DMTP` (4.68)—while boosting structured `<tool_call>` JSON acceptance from 3.47 to 5.34 MAL. Conversely, on Open Reasoning & Reflective Pivots (43.4% of `<think>`) and Step & Tool Planning (5.0%), adding a full-attention draft KV layer in `DMTP` yields almost no improvement over `DFlash2-B` (2.97 vs. 2.96 and 2.68 vs. 2.68), because mid-thought pivots and action routing depend on intra-block lexical coordination rather than distant copying. Here, DSpine2’s Token Spine and Fused Readout lift acceptance to 3.32 and 3.00 MAL and lower multi-slot horizon-drift rejections to 84.2 per 1K tokens, compared with 123.7–135.2 on `DFlash2-B` and `DMTP`.

**Table 6. Domain-resolved and aggregate acceptance (MAL) on the `SpecDiag` 128K suite** (3,000 text trajectories, 24–114,098 prompt tokens; B denotes proposed draft tokens per step excluding the anchor). Major capability domains group **Code & SWE** (`C1`, `C2`), **Agent & Struct.** (`C3`, `C7`), **Math & STEM** (`C4`, `C5`), and **RAG & Chat** (`C6`, `C8`); full eight-category scores appear in Table 10. All models run live in SGLang except<sup>†</sup> offline top-128 replay.

| Configuration | B | KV | Code | Agent | Math | RAG | Greedy Bal. | Greedy Wtd. | Sampling Bal. | Sampling Wtd. |
|---|---|---|---|---|---|---|---|---|---|---|
| `DFly2-A`<sup>†</sup> | 5 | Shared-KV | 2.024 | 1.752 | 1.742 | 1.646 | 1.791 | 1.624 | 1.738 | 1.580 |
| `Native MTP-314` | 3 | Target MTP | 2.655 | 2.655 | 2.494 | 2.456 | 2.563 | 2.595 | 2.503 | 2.537 |
| `Native MTP-415` | 4 | Target MTP | 2.721 | 2.712 | 2.549 | 2.493 | 2.616 | 2.639 | 2.547 | 2.585 |
| `Native MTP-516` | 5 | Target MTP | 2.760 | 2.723 | 2.541 | 2.518 | 2.636 | 2.667 | 2.561 | 2.593 |
| `Native MTP-617` | 6 | Target MTP | 2.761 | 2.741 | 2.548 | 2.541 | 2.647 | 2.667 | 2.566 | 2.602 |
| `DFlash2-A` | 7 | SWA-2K | 3.619 | 3.323 | 3.158 | 2.801 | 3.202 | 3.014 | 3.070 | 2.884 |
| `DFlash2-B` | 7 | SWA-2K | 3.652 | 3.384 | 3.168 | 2.835 | 3.236 | 3.051 | 3.136 | 2.927 |
| `DFlash2-C` | 15 | SWA-2K | 3.905 | 3.546 | 3.285 | 2.889 | 3.379 | 3.150 | 3.222 | 3.018 |
| `DMTP` | 7 | SWA+Full | 4.163 | 4.070 | 3.454 | 3.324 | 3.725 | 3.830 | 3.551 | 3.668 |
| **DSpine2 (Scaled, Ours)** | **7** | **Shared-KV** | **4.557** | **4.434** | **3.844** | **3.598** | **4.070** | **4.242** | **3.971** | **4.143** |

**Table 7. Token-level `SpecDiag` attribution across `<think>` cognitive categories, output channels, and `L3` first-rejection root causes** on `Qwen4-35B-A3B` (3,000 trajectories, greedy T = 0.0). `<think>` categories account for 46.6% of generated tokens (Recall 42.0%, Trace 9.5%, Plan 5.0%, Pivot 43.4% of `<think>`); Prose (38.8%) and Tool JSON (13.3%) cover primary visible output channels. Rightmost columns report first-rejection events per 1K output tokens (lower is better).

| Configuration | Recall | Trace | Plan | Pivot | Prose | Tool JSON | > 2K Miss | Drift |
|---|---|---|---|---|---|---|---|---|
| `Native MTP-617` (B=6) | 2.897 | 2.483 | 2.308 | 2.408 | 2.623 | 2.900 | 34.7 | 187.3 |
| `DFlash2-A` (B=7) | 4.002 | 3.114 | 2.604 | 2.935 | 3.025 | 3.467 | 35.9 | 104.0 |
| `DFlash2-B` (B=7) | 4.106 | 3.167 | 2.677 | 2.960 | 3.029 | 3.472 | 32.6 | 123.7 |
| `DFlash2-C` (B=15) | 4.396 | 3.269 | 2.729 | 3.027 | 3.135 | 3.655 | 34.1 | 134.2 |
| `DMTP` (B=7) | 4.682 | 3.301 | 2.679 | 2.974 | 3.629 | 4.795 | 8.3 | 135.2 |
| **DSpine2 (Scaled, B=7)** | **5.084** | **3.588** | **2.996** | **3.321** | **4.018** | **5.341** | **3.6** | **84.2** |

**Adaptation to attention-only `DeepSeek-V4.1-Flash`.** Finally, to test DSpine2’s Token Spine and Fused Readout pipeline on an attention-only MLA + MoE target without recurrent linear states, we instantiate DSpine2 with shared sparse MLA KV reading (γ<sup>(ℓ)</sup> = 0) and a compact 128-token local SWA window on `DeepSeek-V4.1-Flash` (Table 1). Table 8 and Figure 10 compare official `DSpark` at its native B = 5 draft block size against DSpine2 at both matched B = 5 and DSpine2’s full B = 8 draft block size. At matched B = 5, DSpine2 improves Balanced and Workflow-Weighted acceptance from 3.33 and 3.44 to 3.69 and 3.88 MAL (+10.9% and +13.0%), outperforming `DSpark` across every text domain and multimodal VL. Slot-level acceptance explains why DSpine2 scales cleanly to a wider B = 8 proposal block (Figure 10): without intra-block token propagation, `DSpark`’s conditional slot acceptance decays from 79.2% at slot 1 to 70.9% by slot 5 (21.5% five-slot survival), whereas DSpine2 sustains 77.0%–82.3% conditional acceptance across all eight slots—reaching 82.3% at slot 8—and lifts full B = 8 acceptance to 4.13 Balanced, 4.42 Workflow-Weighted, and 4.15 Multimodal VL MAL (+24.2%–28.5% on text over native `DSpark`).

**Table 8. Domain-resolved cross-family evaluation on attention-only `DeepSeek-V4.1-Flash`** (T = 0.6, p = 0.95, k = 20; 2,999 text and 300 multimodal prompts, where B denotes proposed draft tokens per step excluding the anchor).

| Drafter | B | Code & SWE | Agent & Struct. | Math & STEM | RAG & Chat | Multimodal VL | Balanced | Weighted |
|---|---|---|---|---|---|---|---|---|
| Official`DSpark` | 5 | 3.636 | 3.511 | 3.048 | 3.218 | 3.494 | 3.325 | 3.438 |
| DSpine2 (Ours) | 5 | 3.847 | 3.891 | 3.407 | 3.686 | 3.708 | 3.689 | 3.884 |
| **DSpine2 (Ours)** | **8** | **4.374** | **4.419** | **3.724** | **4.125** | **4.145** | **4.129** | **4.418** |

**Figure 10. Slot-level acceptance on `DeepSeek-V4.1-Flash` (2,999 Balanced text trajectories, T = 0.6).** (a) Per-slot conditional acceptance rate across proposal slots 1 . . . 8 for official `DSpark` (B = 5) and DSpine2 (B = 8). (b) Cumulative multi-slot survival rate across accepted prefix depths 1 . . . 8.

## 6 Related Work and Conclusion

### 6.1 Related Work

**Lossless speculative decoding and sequential feature drafting.** Lossless speculative sampling [5, 17] separates candidate proposal from parallel target verification via modified rejection sampling that preserves the exact target distribution. Standalone smaller drafters require separate model orchestration [21, 31] and per-request KV cache management [16] whose footprint grows linearly with context length [33]. Multi-head designs attach prediction heads directly to top target states, including Blockwise Parallel Decoding [27], Multi-Token Prediction [13], and `Medusa` [4], whereas `Hydra` [1] and `DeepSeek-V3` [11] add sequential inter-head conditioning. `EAGLE` drafters [18–20] unroll candidate trees across sequential draft passes while maintaining dedicated drafter-side KV caches.

**Parallel block drafting and sliding-window memory trade-offs.** Parallel block drafters such as `DFlash` [6] predict an entire block of masked future slots in a single trunk pass. To bound long-context draft cost, `DFlash2` variants rely on local SWA [2] caches, incurring per-request draft KV memory [16, 38], extra draft prefill or cross-node cache transfer under PD disaggregation and recomputation-free agentic KV reuse [8], and a > 40% drop on distant context-retrievable tokens, while hybrid `DMTP` retains a full-attention draft layer whose KV cache still grows linearly with concurrency and context length. For parallel block training, `D-PACE` [30] weights slot cross-entropy dynamically; DSpine2 combines survival-weighted `DPaCE-0.5` with direct raw-trunk supervision so candidate shortlists retain high recall from a single parallel projection.

**Target-memory reuse on hybrid linear-sparse backbones.** Hybrid backbones such as `Qwen4-35B-A3B` [24], `Qwen3.5-9B` [23], and `GLM-5.3-Flash` [36] build on state-space duality [10], kernelized linear attention [15], fast-weight delta rules [25], compact-WY parallelization [26, 34], and gated forgetting [35]. On the verification side, `TreeWY` [12] solves tree-structured WY systems during target verification, complementing our drafter-side closed-form block continuation (Proposition A.1), while component-aware self-speculation [3] drafts through a hybrid target’s recurrent subgraph alone. Among target-memory-sharing drafters, `DFly2` reads only target attention KV caches while leaving GDN or KDA states unused; `H-Spec` [14] pairs target KV reuse with Mamba layers seeded solely from the last hidden state; and `LinearSpec` [29] clones upper GDN and attention layers into a sequential proposal head. DSpine2 instead pairs in-place shared attention with boundary-aligned compact-WY continuation of target GDN or KDA states in Dual-Path Memory and native-space token propagation in Token Spine across model families.

### 6.2 Conclusion

We showed that shared target attention caches and upper recurrent linear states expose direct source records and query-resolved representations at complementary prefix positions, and introduced DSpine2, a parallel block drafter built around Dual-Path Memory, Token Spine, and Fused Readout. By reading target attention KV caches and advancing target linear states directly in place on hybrid backbones while passing sparse native-embedding token expectations before the upper feed-forward layers, DSpine2 avoids dedicated persistent draft KV caches and PD-disaggregation draft prefill while outperforming SWA and shared-KV baselines across every domain on `Qwen4-35B-A3B`, `Qwen3.5-9B`, and `GLM-5.3-Flash`, delivering up to 3.65× end-to-end decoding speedup in SGLang. Finally, scaling across our two-phase 261B-token 128K corpus lifts `Qwen4-35B-A3B` acceptance from 4.25 to 4.74 MAL and achieves leading long-context performance across our `SpecDiag` evaluation and token-attribution framework as well as `DeepSeek-V4.1-Flash`.

## References

- [1] Zachary Ankner, Rishab Parthasarathy, Aniruddha Nrusimha, Christopher Rinard, Jonathan Ragan-Kelley, and William Brandon. Hydra: Sequentially-Dependent Draft Heads for Medusa Decoding. In _First Conference on Language Modeling (COLM)_, 2024. arXiv:2402.05109.

- [2] Iz Beltagy, Matthew E. Peters, and Arman Cohan. Longformer: The Long-Document Transformer. _arXiv preprint arXiv:2004.05150_, 2020. doi: 10.48550/arXiv.2004.05150.

- [3] Hector Borobia, Elies Seguí-Mas, and Guillermina Tormo-Carbó. Component-Aware Self-Speculative Decoding in Hybrid Language Models. _arXiv preprint arXiv:2605.01106_, 2026. doi: 10.48550/arXiv.2605.01106.

- [4] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2401.10774.

- [5] Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating Large Language Model Decoding with Speculative Sampling. _arXiv preprint arXiv:2302.01318_, 2023. doi: 10.48550/arXiv.2302.01318.

- [6] Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block Diffusion for Flash Speculative Decoding. In _International Conference on Machine Learning (ICML)_, 2026. arXiv:2602.06036.

- [7] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating Large Language Models Trained on Code. _arXiv preprint arXiv:2107.03374_, 2021. doi: 10.48550/arXiv.2107.03374.

- [8] Xinghao Chen, Junnan Dong, Cai Ke, Chak Tou Leong, Haocheng Sun, Keyu Chen, Siyu An, Ruizhi Qiao, Xing Sun, Wenjie Li, and Xiaoyu Shen. ATTUNER: Recomputation-Free Agentic Context KV Reuse. _arXiv preprint arXiv:2609.36722_, 2026. URL `https://arxiv.org/abs/2609.36722`.

- [9] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training Verifiers to Solve Math Word Problems. _arXiv preprint arXiv:2110.14168_, 2021. doi: 10.48550/arXiv.2110.14168.

- [10] Tri Dao and Albert Gu. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2405.21060.

- [11] DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, et al. DeepSeek-V3 Technical Report. _arXiv preprint arXiv:2412.19437_, 2024. doi: 10.48550/arXiv.2412.19437.

- [12] Sneha Murthy Ghantasala. TreeWY: Speculative verification for gated DeltaNet hybrids. _arXiv preprint arXiv:2608.20961_, 2026. doi: 10.48550/arXiv.2608.20961.

- [13] Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. Better & Faster Large Language Models via Multi-token Prediction. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2404.19737.

- [14] Weifan Jiang, Krishna Teja Chitty-Venkata, Megan Flynn, Reed Meyerson, Zhenting Qi, Tianyu Wu, Eldar Kurtic, Minlan Yu, and Alexandre Marques. H-Spec: Parallel speculative decoding without a drafter-side KV cache. _arXiv preprint arXiv:2609.24197_, 2026. doi: 10.48550/arXiv.2609.24197.

- [15] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention. In _International Conference on Machine Learning (ICML)_, 2020. arXiv:2006.16236.

- [16] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_, 2023. doi: 10.1145/3600006.3613165.

- [17] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast Inference from Transformers via Speculative Decoding. In _International Conference on Machine Learning (ICML)_, 2023. arXiv:2211.17192.

- [18] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. In _International Conference on Machine Learning (ICML)_, 2024. arXiv:2401.15077.

- [19] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing (EMNLP)_, 2024. doi: 10.18653/v1/2024.emnlp-main.422.

- [20] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2025. doi: 10.52202/085713-4562.

- [21] Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, et al. SpecInfer: Accelerating Large Language Model Serving with Tree-based Speculative Inference and Verification. In _Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_, 2024. doi: 10.1145/3620666.3651335.

- [22] Ofir Press, Noah A. Smith, and Mike Lewis. Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation. In _International Conference on Learning Representations (ICLR)_, 2022. arXiv:2108.12409.

- [23] Qwen Team. Qwen3.5-9B, 2026. URL `https://huggingface.co/Qwen/Qwen3.5-9B`.

- [24] Qwen Team. Qwen4-35B-A3B, December 2026. URL `https://huggingface.co/Qwen/Qwen4-35B-A3B`.

- [25] Imanol Schlag, Kazuki Irie, and Jürgen Schmidhuber. Linear Transformers Are Secretly Fast Weight Programmers. In _International Conference on Machine Learning (ICML)_, 2021. arXiv:2102.11174.

- [26] Robert Schreiber and Charles Van Loan. A Storage-Efficient WY Representation for Products of Householder Transformations. _SIAM Journal on Scientific and Statistical Computing_, 10(1):53–57, 1989. doi: 10.1137/0910005.

- [27] Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. Blockwise Parallel Decoding for Deep Autoregressive Models. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2018. arXiv:1811.03115.

- [28] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. RoFormer: Enhanced transformer with Rotary Position Embedding. _Neurocomputing_, 2024. doi: 10.1016/j.neucom.2023.127063.

- [29] Haiyu Wang, Sai Qian Zhang, and Steven Li. LinearSpec: Drafting from the target’s memory for long-context speculative decoding in hybrid vision-language models. _arXiv preprint arXiv:2612.02985_, 2026.

- [30] Tianyu Wu, Yu Yao, Zhenting Qi, Han Zheng, Zhuohan Wang, Haoran Ma, Lawrence Liao, Himabindu Lakkaraju, Ju Li, and Yilun Du. D-PACE: Dynamic position-aware cross-entropy for parallel speculative drafting. _arXiv preprint arXiv:2605.18810_, 2026. doi: 10.48550/arXiv.2605.18810.

- [31] Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. Unlocking Efficiency in Large Language Model Inference: A Comprehensive Survey of Speculative Decoding. In _Findings of the Association for Computational Linguistics: ACL 2024_, 2024. doi: 10.18653/v1/2024.findings-acl.456.

- [32] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient Streaming Language Models with Attention Sinks. In _International Conference on Learning Representations (ICLR)_, 2024. arXiv:2309.17453.

- [33] Penghui Yang, Cunxiao Du, Fengzhuo Zhang, Haonan Wang, Tianyu Pang, Chao Du, and Bo An. LongSpec: Long-Context Lossless Speculative Decoding with Efficient Drafting and Verification. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)_, 2026. doi: 10.18653/v1/2026.acl-long.83.

- [34] Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, and Yoon Kim. Parallelizing Linear Transformers with the Delta Rule over Sequence Length. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2024. doi: 10.52202/079017-3668.

- [35] Songlin Yang, Jan Kautz, and Ali Hatamizadeh. Gated Delta Networks: Improving Mamba2 with Delta Rule. In _International Conference on Learning Representations (ICLR)_, 2025. arXiv:2412.06464.

- [36] Z.ai Team. GLM-5.3-Flash, 2026. URL `https://huggingface.co/zai-org/GLM-5.3-Flash`.

- [37] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2023. doi: 10.52202/075280-2020.

- [38] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient Execution of Structured Language Model Programs. In _Advances in Neural Information Processing Systems (NeurIPS)_, 2024. doi: 10.52202/079017-2000.

## A Formal Architecture, Proofs, and Serving Kernel Details

### A.1 Slot Initialization, Dual-Path Memory Continuation, and Nilpotent WY Proof

Throughout all modules, RMSNormγ,ϵ(x) = γ⊙x/√n−1∥x∥²₂ + ϵ with ϵ = 10<sup>−6</sup> maps 0 ↦→0. At slot initialization (Section 2.1), five evenly spaced intermediate target hidden taps—layers 19, 23, 27, 31, 35 on `Qwen4-35B-A3B`, layers 3, 9, 15, 21, 27 on `Qwen3.5-9B`, and collapsed four-stream hyper-connection taps on `GLM-5.3-Flash`—are normalized individually, projected through a validity-masked rank-512 SiLU bottleneck, and added to the normalized final target state to form h<sub>fused</sub> ∈R<sup>d</sup>. Anchor row i = 0 applies a zero-initialized gate γ<sub>0</sub> ∈R<sup>d</sup> via h<sup>init</sup><sub>0</sub> = e(xa)+vstate γ<sub>0</sub>⊙Weh[RMSNorm(e(xa)); RMSNorm(h<sub>fused</sub>)], while downstream rows i ∈{1, . . . , 6} combine detached anchor scale ra = √max(d<sup>−1</sup>∥e(xa)∥²₂, 10<sup>−6</sup>), learned slot embeddings si ∈R<sup>d</sup>, and zero-initialized per-slot adapters Ui SiLU(Wslot,i[RMSNorm(e(xa)); vstate RMSNorm(h<sub>fused</sub>)]).

In Dual-Path Memory (Section 2.2), prepending three same-document-masked pre-anchor target states c<sub>−3:−1</sub> ∈R<sup>3×d</sup> to draft states ˇh<sup>(ℓ)</sup><sub>0:6</sub> before projection, four-tap causal convolution wconv ∈R<sup>dproj×4</sup>, SiLU, and per-head ℓ2 normalization produces aligned queries ˜qi ∈R<sup>dh</sup>, keys ˜ki ∈R<sup>dh</sup>, and unnormalized values vi ∈R<sup>dh</sup> per value head of width dh = 128, alongside scalar log-decay gi ≤0 and write gate βi ∈(0, 1). Each value head’s linear state evolves from ¯Sa−1 = vstateStgt<sub>a−1</sub> [34, 35] via

$$S_{a+i} = e^{g_i}\Big(I - \beta_i\tilde{k}_i\tilde{k}_i^\top\Big)S_{a+i-1} + \beta_i\tilde{k}_i v_i^\top,$$

$$L_{ij} = \beta_i\big(\tilde{k}_i^\top \tilde{k}_j\big)\exp(G_i - G_j)\,\mathbf{1}[j < i], \tag{5}$$

with cumulative log-decay Gi = ∑<sub>u=0</sub><sup>i</sup> gu and residual ri = βi(vi −e<sup>Gi</sup>¯S<sup>⊤</sup><sub>a−1</sub>˜ki) stacked into r ∈R<sup>7×dh</sup>. Solving δ = (I + L)<sup>−1</sup>r yields the parallel readout

$$o_{\mathrm{lin},i} = d_h^{-1/2}\left(e^{G_i}\bar{S}_{a-1}^\top \tilde{q}_i + \sum_{j=0}^i e^{G_i - G_j}\big(\tilde{k}_j^\top \tilde{q}_i\big)\delta_j\right), \quad i\in\{0,\ldots,6\}. \tag{6}$$

**Proposition A.1** (Seven-Slot Block Specialization of Compact WY Continuation). *For any strictly lower-triangular matrix L ∈R<sup>7×7</sup> (Lij = 0 for j ≥i), L<sup>7</sup> = 0 and (I + L)<sup>−1</sup> = (I −L)(I + L<sup>2</sup>)(I + L<sup>4</sup>). Setting δ = (I −L)(I + L<sup>2</sup>)(I + L<sup>4</sup>)r in Equation (6) yields d<sup>−1/2</sup><sub>h</sub>S<sup>⊤</sup><sub>a+i</sub>˜qi identically for all i ∈{0, . . . , 6}.*

*Proof.* Because Lij = 0 for j ≥i, (L<sup>p</sup>)<sub>i0ip</sub> sums over strictly decreasing chains 6 ≥i0 > · · · > ip ≥0; no 7-step chain exists in {0, . . . , 6}, so L<sup>7</sup> = L<sup>8</sup> = 0 and (I + L)(I −L)(I + L<sup>2</sup>)(I + L<sup>4</sup>) = I −L<sup>8</sup> = I. Defining δi := βi(vi −e<sup>gi</sup>S<sup>⊤</sup><sub>a+i−1</sub>˜ki) rewrites Equation (5) as Sa+i = e<sup>Gi</sup>¯Sa−1 + ∑<sub>j=0</sub><sup>i</sup> e<sup>Gi−Gj</sup>˜kjδ<sup>⊤</sup><sub>j</sub>; substituting this into δi gives (I + L)δ = r, and multiplying by d<sup>−1/2</sup><sub>h</sub>˜qi yields Equation (6).

On `Qwen4-35B-A3B`, layer ℓ = 2 uses parameter-light read-only alignment d<sup>−1/2</sup><sub>h</sub>¯S<sup>⊤</sup><sub>a−1</sub>˜qi against target GDN layer 34, while layers ℓ∈{3, 4} apply WY continuation against GDN layers 34 and 38 with static gate γ<sup>(ℓ)</sup> = g<sup>(ℓ)</sup><sub>base</sub> initialized to 0.151. On `Qwen3.5-9B` and `GLM-5.3-Flash`, layers ℓ∈{3, 4} apply WY continuation against GDN layers 26, 30 and KDA layers 42, 44, respectively, with sink-modulated gate γ<sup>(ℓ)</sup> = g<sup>(ℓ)</sup><sub>base</sub>(1+0.5 tanh(w ssink+b)). In Token Spine (Section 2.3), the low-rank SiLU shortlist translator uses rank r = 384 at hidden width d = 2,048 and r = 512 at d = 4,096, feeding an eight-head 512-dimensional causal ALiBi cross-attention projection.

**Causal prefix-intervention protocol and detailed probe statistics.** In the paired lookup diagnostics of Section 2.2 (Figure 3), we evaluate 100 prompt pairs (20 random seeds across five record-to-anchor distances d ∈{19, 348, 1,239, 3,022, 5,157} tokens). Each 5,922-token prompt lists 840 seven-token records (`Rddd = value`) and terminates in the identical 17-token query suffix ending at verified anchor `=`; paired prompts A and B differ only in the single value token of the queried record, while an unrequested-record control C alters the value token of the immediately preceding record. For full-vocabulary first-slot margin m = z(vA) −z(vB) prior to candidate truncation, the reported donor shift averages both swap directions, 1/2[(mA −mA←B) + (mB←A −mB)], holding recipient target hidden taps, four-tap convolution boundary states, sparse QSA selection indices, and anchor token fixed. For GDN interventions on target layers 34 and 38, substituting the donor’s per-step recurrence inputs (˜qt, ˜kt, vt, gt, βt) over the intervened span and replaying Equation (5) from t = 0 to a −1 produces the counterfactual pre-anchor state ˜S<sup>(ℓ)</sup><sub>a−1</sub> supplied simultaneously to draft layers ℓ∈{2, 3, 4}. Across the far-distance regime (d ∈{3,022, 5,157}), query-minus-record path contrast between GDN and QSA reaches 5.59 logits and retains 5.06 logits after subtracting the adjacent unrequested-record control A →C. Under single-token swaps at d = 5,157 (20 independent tables), QSA peaks directly on the distant value token (0.72 logits) while GDN stays near zero across the source record and peaks on the final digit of the repeated query key (2.88 logits). In the natural-text write-suppression probe (Figure 3b), zeroing GDN value writes (vt ←0) within distance intervals across 128 contiguous 6,144-token excerpts increases seven-slot draft negative log-likelihood by +0.13 nats/token on the final eight pre-anchor tokens (‘1‘–‘8‘), while zeroing writes across all > 2K positions unselected by every QSA layer produces negligible change (−0.007 nats/token), confirming that upper GDN states assist drafting via localized pre-anchor summaries rather than universal distant-token backup. Finally, the fixed-anchor replay probe (Figure 3c) evaluates 832 verification boundaries with at least seven reference continuation tokens across 96 prompts (32 each from GSM8K, MATH-500, and MBPP), raising per-benchmark matched draft length from 4.69 →4.87 (GSM8K), 4.26 →4.46 (MATH-500), and 3.46 →3.62 (MBPP), or 4.13 →4.32 overall (+0.19 tokens).

### A.2 Position-Aware Objective and Fused SGLang Serving Kernels

For teacher distribution qb,i+1 = softmax(Wlmh<sup>tgt,b,i</sup>) and student distribution pb,i+1 on block b, overlap αb,i = 1 − 1/2∥pb,i+1 −qb,i+1∥₁ ∈[0, 1] defines detached slot survival sb,i = 1 −mb,i + mb,i( 1/2 + 1/2stopgrad(αb,i)) (mb,i ∈{0, 1} denoting row validity) and normalized reach weight ˜rb,i = rb,i(∑<sub>j=0</sub><sup>6</sup> mb,j)/(∑<sub>j=0</sub><sup>6</sup> rb,j) where rb,i = mb,i∑<sub>j=i</sub><sup>6</sup> mb,j∏<sub>u=0</sub><sup>j</sup> sb,u. Denoting the per-block `DPaCE-0.5` loss functional by

$$D(p, q) = \frac{1}{N_{\mathrm{val}}}\sum_{b}\sum_{i=0}^{6} m_{b,i}w_{b,i}\left[\tilde{r}_{b,i}\Big(-0.10\, c_b \log p_{b,i+1}(y^\star_{b,i+1}) + 0.90\,\|p_{b,i+1}-q_{b,i+1}\|_1\Big) + 0.05\left(1 - \prod_{u=0}^{i}\big(1 - m_{b,u} + m_{b,u}\alpha_{b,u}\big)\right)\right], \tag{7}$$

DSpine2 optimizes L<sub>total</sub> = D(p<sup>tail</sup>, q) + 0.25 D(p<sup>raw</sup>, q) + 0.25 L<sup>spine</sup><sub>KL</sub>, where p<sup>raw</sup><sub>b,i+1</sub> = softmax(Wlmh<sup>(L)</sup><sub>raw,b,i</sub>) supervises Pass-1 candidate ranking directly and L<sup>spine</sup><sub>KL</sub> averages forward KL over Ccore across the two Token Spine hops (Equation (2)).

In our unified SGLang 1.0.0 serving implementation (Table 5), four draft-side kernel fusions execute inside one static CUDA Graph across `Qwen4-35B-A3B`, `Qwen3.5-9B`, and `GLM-5.3-Flash` without invasive patches to the target model, maintaining 0.9996 raw-trunk cosine similarity and 100% slot-0 token agreement against BF16 reference execution. First, Dual-Path Memory gate vectors γ<sup>(ℓ)</sup> are pre-folded into the post-convolution residual RMSNorm kernel. Second, Token Spine normalization and FP8 blockwise quantization fuse into the upper two layers’ post-attention norm. Third, a two-stage L2-resident tile top-16 kernel scores Ccore and gathers normalized top-16 embeddings directly without an 8,192-column dense matrix multiply. Fourth, Fused Readout (Equation (3)) fuses predecessor embedding lookup and FP8 quantization ahead of gathered 1,024-way rescoring inside the same CUDA Graph. For Equation (4) and Table 5, reference 32K-context target latencies at c ∈{1, 8, 32} are TAR = 8.10/12.85/27.40 ms and Tverify = 9.45/16.30/37.80 ms on `Qwen4-35B-A3B`, TAR = 9.17/12.56/21.46 ms and Tverify = 11.25/14.68/28.00 ms on `Qwen3.5-9B`, and TAR = 5.63 ms, Tverify = 5.82 ms at c = 1 on 8-way tensor-parallel `GLM-5.3-Flash`.

## B Corpus Decontamination and `SpecDiag` Construction Details

In the `SpecDiag` 128K suite (Section 4), the Standard Suite draws 1,000 prompts from fifteen held-out evaluation splits spanning `HumanEval` [7], `MBPP-test`, `LiveCodeBench-v6`, `LongSWE-Bench`, `CodeSpan`, the five `LongSpec` [33] `LongBench` tasks, `BFCL-v3`, `GSM8K-test` [9], `MATH-500`, `AIME-2024`, `MMLU-Pro-test`, `IFEval`, `Spider-val`, `MT-Bench` [37], and `WildBench-v2-test`. The Long-Horizon Workflow Suite comprises 2,000 held-out multi-step workflow trajectories decontaminated via SHA-256 prompt-digest filters and 13-gram content audits that verify zero overlap across both text and multimodal training data. Prompts cover all eight `L1` capability categories (`C1`–`C8`, with 229–655 trajectories per category), and Workflow-Weighted MAL normalizes clipped stratum weights un = min(25, 1/max(πn, 10<sup>−3</sup>)) over the Workflow Suite. Inside Layer `L2`, the twelve `<think>` sub-scenarios group deterministically into Grounded Recall & Verification (verbatim quote recall, context fact inspection, draft rehearsal), Code, Math & Outline Tracing (code/CLI trace, quantitative math derivation, structured step outline), Step Planning & Tool Selection (tool/file routing, English strategy, Chinese/bilingual strategy), and Open Reasoning & Reflective Pivots (self-correction pivots, English open deduction, Chinese/bilingual open deduction). Under Layer `L3`, each output token checks the most recent 4-token (falling back to 3-token) prefix match whose continuation equals the current token to assign prefix retrieval distance d, and applies the priority-ordered rules in Table 9 at the first rejected slot. Table 10 lists the complete per-capability baseline grid corresponding to Table 6.

**Table 9. Priority-ordered `SpecDiag L3` first-rejection diagnostic rules** at first rejection offset j ∈{0, . . . , 6} with target entropy Htgt (nats) and prefix retrieval distance d.

| Priority | Diagnostic Category | Trigger Condition at First Rejection | Primary Drafting Bottleneck |
|---|---|---|---|
| 1 | High Entropy | Htgt ≥1.20 nats | Irreducible stochastic branching |
| 2 | In-Window Retrieval | Prefix match with d ≤2,048 (Htgt < 1.20) | Local prefix retrieval precision |
| 3 | Beyond-2K Retrieval | Prefix match with d > 2,048 (Htgt < 1.20) | SWA window truncation (W = 2,048) |
| 4 | Protocol / Path | Protocol control or path-reference syntax token | Schema or file-path delimiter shift |
| 5 | Slot-0 Easy | Novel token at j = 0 with Htgt < 0.35 | Anchor hidden-state alignment |
| 6 | Slot-0 Mid-Entropy | Novel token at j = 0 with 0.35 ≤Htgt < 1.20 | Pass-1 shortlist calibration |
| 7 | Horizon Drift | Remaining multi-slot rejection at j ≥1 | Multi-slot predecessor exposure drift |

**Table 10. Per-capability (`C1`–`C8`) MAL breakdown on the `SpecDiag` 128K suite** (protocols as in Table 6).

| Configuration | B | C1 Code | C2 SWE | C3 CLI | C4 Math | C5 STEM | C6 RAG | C7 JSON | C8 Bi. |
|---|---|---|---|---|---|---|---|---|---|
| _Greedy Decoding (T = 0.0)_ | | | | | | | | | |
| `DFly2-A`<sup>†</sup> | 5 | 2.145 | 1.918 | 1.749 | 1.871 | 1.645 | 1.719 | 1.755 | 1.597 |
| `Native MTP-314` | 3 | 2.592 | 2.720 | 2.748 | 2.563 | 2.434 | 2.562 | 2.564 | 2.387 |
| `Native MTP-415` | 4 | 2.634 | 2.812 | 2.801 | 2.624 | 2.487 | 2.605 | 2.637 | 2.419 |
| `Native MTP-516` | 5 | 2.678 | 2.847 | 2.817 | 2.631 | 2.466 | 2.630 | 2.637 | 2.446 |
| `Native MTP-617` | 6 | 2.672 | 2.851 | 2.843 | 2.629 | 2.481 | 2.636 | 2.646 | 2.481 |
| `DFlash2-A` | 7 | 3.642 | 3.596 | 3.443 | 3.389 | 2.984 | 2.930 | 3.203 | 2.715 |
| `DFlash2-B` | 7 | 3.594 | 3.712 | 3.502 | 3.417 | 2.971 | 2.979 | 3.261 | 2.749 |
| `DFlash2-C` | 15 | 3.846 | 3.964 | 3.717 | 3.634 | 3.040 | 3.015 | 3.377 | 2.808 |
| `DMTP` | 7 | 3.771 | 4.634 | 4.498 | 3.711 | 3.240 | 3.652 | 3.689 | 3.119 |
| **DSpine2 (Scaled, Ours)** | **7** | **4.199** | **4.970** | **4.975** | **4.155** | **3.612** | **3.951** | **3.971** | **3.382** |
| _Stochastic Sampling (T = 0.6, p = 0.95, k = 20)_ | | | | | | | | | |
| `DFly2-A`<sup>†</sup> | 5 | 2.058 | 1.840 | 1.656 | 1.868 | 1.600 | 1.665 | 1.711 | 1.557 |
| `Native MTP-314` | 3 | 2.525 | 2.664 | 2.685 | 2.509 | 2.374 | 2.517 | 2.520 | 2.328 |
| `Native MTP-415` | 4 | 2.577 | 2.717 | 2.745 | 2.556 | 2.410 | 2.560 | 2.556 | 2.349 |
| `Native MTP-516` | 5 | 2.592 | 2.734 | 2.774 | 2.577 | 2.397 | 2.563 | 2.565 | 2.372 |
| `Native MTP-617` | 6 | 2.602 | 2.760 | 2.753 | 2.566 | 2.441 | 2.571 | 2.574 | 2.367 |
| `DFlash2-A` | 7 | 3.490 | 3.412 | 3.176 | 3.319 | 2.859 | 2.813 | 3.104 | 2.625 |
| `DFlash2-B` | 7 | 3.575 | 3.532 | 3.258 | 3.343 | 2.868 | 2.889 | 3.210 | 2.669 |
| `DFlash2-C` | 15 | 3.699 | 3.668 | 3.455 | 3.457 | 2.932 | 2.933 | 3.307 | 2.673 |
| `DMTP` | 7 | 3.611 | 4.304 | 4.309 | 3.575 | 3.136 | 3.547 | 3.616 | 2.989 |
| **DSpine2 (Scaled, Ours)** | **7** | **4.062** | **4.776** | **4.683** | **4.127** | **3.518** | **3.908** | **3.973** | **3.331** |

## C Per-Suite Multi-Backbone Breakdown Tables

Tables 11 to 13 report the complete eight-suite breakdown (N = 1,403 rollouts) for the controlled 1.26M-trajectory five-epoch experiments on `Qwen4-35B-A3B`, `Qwen3.5-9B`, and `GLM-5.3-Flash`.

**Table 11. Per-suite MAL on `Qwen4-35B-A3B`** (5L Dense-6144, 1.26M trajectories, 5 epochs, N = 1,403).

| Model & Regime | GSM8K | MBPP | HEval | MATH | MTB | LSpec | CSpan | LSWE | Macro-8 |
|---|---|---|---|---|---|---|---|---|---|
| `DSpark` (SWA-2K, T=0) | 3.970 | 3.627 | 3.844 | 4.351 | 2.260 | 2.657 | 2.842 | 3.284 | 3.3544 |
| `DFlash2` (SWA-2K, T=0) | 4.155 | 3.737 | 4.016 | 4.458 | 2.343 | 2.836 | 3.098 | 3.460 | 3.5128 |
| `DSpine1` (Shared-KV QSA, T=0) | 4.511 | 4.023 | 4.319 | 4.685 | 2.460 | 3.365 | 4.108 | 4.147 | 3.9523 |
| `DFly2` (Shared-KV 5×QSA, T=0) | 4.538 | 4.095 | 4.418 | 4.776 | 2.554 | 3.473 | 4.107 | 4.162 | 4.0155 |
| Iso-Param Pure-QSA (T=0) | 4.549 | 4.107 | 4.416 | 4.700 | 2.519 | 3.438 | 4.111 | 4.138 | 3.9972 |
| DSpine2 w/o Fused Readout (T=0) | 4.606 | 4.128 | 4.462 | 4.774 | 2.600 | 3.528 | 4.218 | 4.196 | 4.0641 |
| DSpine2 w/o Dual-Path (T=0) | 4.699 | 4.213 | 4.523 | 4.868 | 2.606 | 3.558 | 4.231 | 4.279 | 4.1220 |
| DSpine2 w/o Token Spine (T=0) | 4.723 | 4.239 | 4.572 | 4.878 | 2.675 | 3.613 | 4.237 | 4.284 | 4.1527 |
| **DSpine2 (Ours, T=0)** | **4.828** | **4.329** | **4.675** | **5.002** | **2.730** | **3.697** | **4.339** | **4.389** | **4.2487** |
| `DSpine1` (Shared-KV QSA, T=1) | 4.384 | 3.820 | 4.069 | 4.453 | 2.359 | 3.230 | 3.727 | 3.666 | 3.7135 |
| `DFly2` (Shared-KV 5×QSA, T=1) | 4.465 | 3.945 | 4.210 | 4.567 | 2.477 | 3.372 | 3.774 | 3.736 | 3.8183 |
| **DSpine2 (Ours, T=1)** | **4.738** | **4.167** | **4.442** | **4.788** | **2.657** | **3.612** | **4.001** | **3.928** | **4.0416** |

**Table 12. Per-suite MAL on `Qwen3.5-9B`** (5L Dense-8192, 1.26M trajectories, 5 epochs, N = 1,403).

| Model & Regime | GSM8K | MBPP | HEval | MATH | MTB | LSpec | CSpan | LSWE | Macro-8 |
|---|---|---|---|---|---|---|---|---|---|
| `DSpark` (SWA-2K, T=0) | 4.946 | 4.939 | 5.222 | 5.429 | 3.731 | 3.147 | 4.532 | 4.044 | 4.4988 |
| `H-Spec` (Shared-KV, T=0) | 5.069 | 5.055 | 5.382 | 5.537 | 3.807 | 3.206 | 4.751 | 4.151 | 4.6197 |
| `DSpine1` (SWA-2K, T=0) | 5.081 | 5.070 | 5.360 | 5.526 | 3.834 | 3.241 | 4.674 | 4.187 | 4.6217 |
| `DFlash2` (SWA-2K, T=0) | 5.127 | 5.117 | 5.438 | 5.575 | 3.871 | 3.272 | 4.746 | 4.211 | 4.6696 |
| `DFly2` (Shared-KV, T=0) | 5.259 | 5.300 | 5.610 | 5.726 | 3.978 | 3.341 | 4.946 | 4.315 | 4.8096 |
| Iso-Param Pure-GQA (T=0) | 5.254 | 5.299 | 5.645 | 5.712 | 3.951 | 3.341 | 4.915 | 4.329 | 4.8058 |
| DSpine2 w/o Fused Readout (T=0) | 5.150 | 5.169 | 5.510 | 5.590 | 3.891 | 3.314 | 4.937 | 4.269 | 4.7289 |
| DSpine2 w/o Token Spine (T=0) | 5.282 | 5.331 | 5.643 | 5.740 | 4.008 | 3.395 | 4.967 | 4.375 | 4.8425 |
| DSpine2 w/o Dual-Path (T=0) | 5.358 | 5.391 | 5.738 | 5.822 | 4.052 | 3.432 | 5.036 | 4.423 | 4.9065 |
| **DSpine2 (Ours, T=0)** | **5.405** | **5.425** | **5.768** | **5.851** | **4.113** | **3.472** | **5.053** | **4.488** | **4.9469** |
| `DSpine1` (SWA-2K, T=1) | 4.680 | 4.685 | 5.020 | 5.113 | 3.505 | 3.008 | 3.541 | 3.483 | 4.1293 |
| `DFly2` (Shared-KV, T=1) | 4.926 | 4.931 | 5.286 | 5.375 | 3.689 | 3.141 | 3.736 | 3.643 | 4.3409 |
| **DSpine2 (Ours, T=1)** | **5.042** | **5.067** | **5.419** | **5.485** | **3.816** | **3.266** | **3.875** | **3.784** | **4.4692** |

**Table 13. Per-suite MAL on `GLM-5.3-Flash`** (5L Dense-12288, 1.26M trajectories, 5 epochs, N = 1,403).

| Model & Regime | GSM8K | MBPP | HEval | MATH | MTB | LSpec | CSpan | LSWE | Macro-8 |
|---|---|---|---|---|---|---|---|---|---|
| `DSpark` (SWA-2K, T=0) | 4.664 | 4.181 | 3.990 | 4.216 | 2.640 | 3.114 | 3.367 | 3.701 | 3.7341 |
| `DFlash2` (SWA-2K, T=0) | 4.836 | 4.302 | 4.088 | 4.358 | 2.690 | 3.171 | 3.447 | 3.792 | 3.8356 |
| `DSpine1` (Shared-KV DSA, T=0) | 4.983 | 4.370 | 4.162 | 4.404 | 2.738 | 3.522 | 4.032 | 4.181 | 4.0490 |
| `DFly2` (Shared-KV + MLA, T=0) | 5.051 | 4.444 | 4.231 | 4.482 | 2.787 | 3.575 | 4.072 | 4.231 | 4.1092 |
| DSpine2 w/o Fused Readout (T=0) | 4.954 | 4.407 | 4.189 | 4.457 | 2.817 | 3.587 | 4.073 | 4.191 | 4.0844 |
| DSpine2 w/o Token Spine (T=0) | 5.047 | 4.474 | 4.276 | 4.552 | 2.875 | 3.653 | 4.084 | 4.249 | 4.1512 |
| DSpine2 w/o Dual-Path (T=0) | 5.179 | 4.534 | 4.324 | 4.560 | 2.829 | 3.644 | 4.106 | 4.301 | 4.1847 |
| **DSpine2 (Ours, T=0)** | **5.228** | **4.602** | **4.385** | **4.658** | **2.938** | **3.753** | **4.159** | **4.370** | **4.2614** |
| `DSpine1` (Shared-KV DSA, T=1) | 4.810 | 4.162 | 4.048 | 4.214 | 2.620 | 3.435 | 3.788 | 4.016 | 3.8864 |
| `DFly2` (Shared-KV + MLA, T=1) | 4.942 | 4.278 | 4.171 | 4.338 | 2.702 | 3.519 | 3.849 | 4.108 | 3.9884 |
| **DSpine2 (Ours, T=1)** | **5.077** | **4.420** | **4.302** | **4.492** | **2.845** | **3.669** | **3.958** | **4.215** | **4.1221** |
