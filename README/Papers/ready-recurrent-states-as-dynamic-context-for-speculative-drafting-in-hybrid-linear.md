# ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models

> **Paper metadata**
>
> - **Authors:** Bohan Sun, Zunhai Su, Xialie Zhuang, Jianjin Li, Ngai Wong, Chuan-Wei Kuo
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-10-14; revision 2026-10-18
> - **Identifier:** arXiv:2610.20503v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2610.20503v2)
> - **Ingest source:** `README/Papers/pdfs/ready-recurrent-states-as-dynamic-context-for-speculative-drafting-in-hybrid-linear-attention-large.pdf` ([PDF](https://arxiv.org/pdf/2610.20503))
> - **Source SHA-256:** `bfb2dfddd4d1c4cfe3854aa080cbab61526ff9c780eeca62c79b971a501adc52`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [H-Spec: Parallel Speculative Decoding Without a Drafter-Side KV Cache](./h-spec-parallel-speculative-decoding-without-a-drafter-side-kv-cache.md) — Identify which target state the proposer reads and which it must not change.
- [Component-Aware Self-Speculative Decoding in Hybrid Language Models](./component-aware-self-speculative-decoding-in-hybrid-language-models.md) — Identify which target state the proposer reads and which it must not change.
- **Papers:** [Native Draft Architectures for Speculative Decoding in the Coding Era](./native-draft-architectures-for-speculative-decoding-in-the-coding-era.md) — cites this paper (arXiv:2610.20503)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [SpecLA: Efficient Speculative Decoding for Linear-Attention Models](./specla-efficient-speculative-decoding-for-linear-attention-models.md) — cited in references (arXiv:2607.16673)
- **Papers:** [STree: Speculative Tree Decoding for Hybrid State-Space Models](./stree-speculative-tree-decoding-for-hybrid-state-space-models.md) — cited in references (arXiv:2505.14969)

---

# ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models

Bohan Sun<sup>1,2*</sup>, Zunhai Su<sup>1,3*</sup>, Xialie Zhuang<sup>1</sup>, Jianjin Li<sup>1</sup>, Ngai Wong<sup>3†</sup>, Chuan-Wei Kuo<sup>1†</sup>

1StartLux
2University of Chinese Academy of Sciences
3The University of Hong Kong

*Bohan Sun and Zunhai Su contributed equally to this work.
†Ngai Wong and Chuan-Wei Kuo are co-corresponding authors.

## Abstract

Speculative decoding accelerates autoregressive generation by drafting multiple tokens per step, yet feature-based drafters rely on target hidden features whose contextual emphasis may not align with the needs of subsequent draft positions. Hybrid linear attention (HLA) models maintain compact recurrent states that accumulate historical associations, offering an efficient source of complementary context for speculative drafting. We introduce ReaDy, the first speculative decoding method, to the best of our knowledge, to leverage HLA recurrent states for position-specific context retrieval during drafting. ReaDy equips each draft position with a learned query to retrieve supplementary context directly from the target’s committed recurrent states. A lightweight state reader integrates this context into draft representations through residual updates, while low-rank state reads and fused operators keep additional computation and I/O overhead low. Building on DSpark’s parallel backbone and sequential prediction head, ReaDy employs a lightweight two-stage adaptation strategy, with reader capacity, state sources, and residual placement examined through ablation studies. Across seven benchmarks spanning mathematics, code generation, and dialogue, ReaDy achieves an average 3.16× decoding speedup over autoregressive decoding with Qwen3.8-27B on a single NVIDIA B200 GPU. It outperforms DSpark on every benchmark, improving throughput by 7.97% and acceptance length by 8.50% on average. Our code is available at https://github.com/StartLuxLabs/ReaDy.

## 1 Introduction

Hybrid linear attention (HLA) offers a practical route to efficient long-context language modeling. By combining recurrent layers with full or sparse attention, HLA reduces the cost of maintaining context while retaining fine-grained retrieval capabilities (Yang et al., 2025; Qwen Team, 2025). Autoregressive generation nevertheless remains sequential. Speculative decoding addresses this bottleneck: a lightweight drafter proposes several tokens for the target to verify together, reducing the number of target invocations needed to generate a sequence (Leviathan et al., 2023).

Recent advances reduce the sequential cost of drafting itself. DFlash predicts token blocks in parallel from target hidden features (Chen et al., 2026); DSpark combines a parallel backbone with a lightweight sequential head to capture dependencies within each block (Cheng et al., 2026). Training that exposes drafters to their own predictions or accounts for verification further improves draft–target agreement (Li et al., 2025; Gu et al., 2026). For semi-autoregressive drafting, however, the backbone must prepare representations for several future positions at once. Its predictions therefore depend on whether the supplied context supports the needs of the entire block.

Target hidden features provide a selective view of the prefix. Learned under next-token prediction, they reflect context selected by the target’s queries at observed positions (Liu et al., 2026). Later draft positions can require relationships that those readouts do not emphasize. The drafter can attend over the supplied features, but this does not give it direct access to the underlying target memory. KVShot enables fresh retrieval through the target’s KV cache (Liu et al., 2026). That access, however, reads token-wise memory whose size grows with the prefix, increasing the I/O cost of supplying additional context.

HLA offers a different source: recurrent states that compactly accumulate historical associations in fixed-size matrices. Direct access to these states lets each draft position seek supplementary context with its learned query, without scanning a growing token-wise cache. The challenge is to make this information useful for block prediction while keeping computation and I/O cost low.

**Figure 1:** Decoding speedups of Qwen3.8-27B on a single NVIDIA B200 GPU at temperature zero. Each benchmark is normalized to autoregressive decoding. The Average panel reports the arithmetic mean of per-benchmark speedups. ReaDy improves throughput over DSpark across all seven benchmarks.

We introduce **ReaDy**, a state-conditioned speculative decoding method for HLA models. ReaDy augments DSpark’s parallel backbone with a reader that forms a query from each draft representation, reads selected target states, and injects the retrieved context through a residual update. It retains DSpark’s sequential prediction head and target verification, allowing only committed states to inform subsequent drafting rounds. We summarize our contributions as follows:

- To the best of our knowledge, we are the first to propose leveraging HLA recurrent states as a complementary source of context for speculative drafting. Our theoretical analysis characterizes when new state queries can reveal information not determined by existing readouts, motivating position-specific retrieval from committed states.

- We develop ReaDy, a recurrent-state-conditioned speculative decoding method that equips each draft position with a learned state query and integrates the retrieved context through lightweight residual updates. Low-rank state reads, fused operators, and a two-stage adaptation strategy enable efficient integration with a pretrained drafter.

- Experiments across seven benchmarks with Qwen3.8-27B demonstrate that ReaDy improves decoding throughput and acceptance length over DSpark by **7.97%** and **8.50%** on average, respectively, achieving an average **3.16** _×_ speedup over autoregressive decoding.

## 2 Theoretical Motivation

ReaDy builds on the distinction between a recurrent state and a query-specific readout of that state. We analyze this distinction at the attention-head level to motivate an additional route to prefix context. Full proofs and assumptions are given in Appendix A; Appendix D reviews the underlying attention and speculative-decoding mechanisms.

**Query-dependent context.** Target queries are learned under next-token prediction, and their readouts reflect position-specific uses of context (Liu et al., 2026). Their contextual focus need not match the needs of later positions in a draft block. To isolate the selection, consider an idealized interface exposing readouts _O_ = _SQ_ of a fixed state _S ∈_ R<sup>_dv×dk_</sup>, with known queries _Q_ = [ _q_ 1 _, . . . , qm_ ]. Let Π _Q_ = _QQ_<sup>_†_</sup> project onto their span, where _Q_<sup>_†_</sup> is the Moore–Penrose pseudoinverse. A new query _q∗_ yields

$$
S q_* = (S Q) Q^\dagger q_* + S (I - \Pi_Q) q_*. \tag{1}
$$

The first term is the response to the component of _q∗_ within the exposed query span and is determined by the existing readouts. The second captures the response along directions outside that span. For unrestricted _S_, when this component of _q∗_ is nonzero, different states can agree on every exposed readout while producing different answers to _q∗_. Conversely, if _Q_ has full row rank, its span covers the key space and no such ambiguity remains. The relevant issue is therefore which query directions the interface exposes, not the number of readouts alone. This idealized result concerns state-query readouts; it does not establish that the drafter’s complete multilayer features are insufficient.

**Figure 2:** ReaDy’s state-conditioned drafting and verification process. (a) The drafter combines target hidden features with position-specific reads from committed recurrent states. Verification determines the accepted prefix and the states available in the next round. (b) Query projection maps each draft representation through a rank-8 bottleneck to the 128-dimensional key space. The value map compresses the state values to rank eight. Position-specific readouts are fused with state-scale information and injected through a residual connection.

**Revisiting the committed state.** Gated DeltaNet updates its state as _Si_ = _Si−_ 1 _Ai_ + _Bi_, where _Ai_ transforms existing associations and _Bi_ writes new ones, with raw attention readout _oi_ = _Siqi_ (Yang et al., 2025). Along a fixed target-model continuation, define _Pj_ = _At_ +1 _· · · At_ + _j_ and let _Wj_ collect subsequent writes. Unrolling the recurrence gives

$$
S_{t+j} = S_t P_j + W_j, \qquad o_{t+j} = S_t \underbrace{(P_j q_{t+j})}_{q_j^{\mathrm{eff}}} + W_j q_{t+j}. \tag{2}
$$

The first term is the contribution of the committed prefix; the second collects the effects of future writes. The accumulated transitions change how prefix information contributes, but this contribution remains expressible as a new query to _St_. The effective query depends on the continuation and is not available during drafting; the identity motivates learning useful query directions from draft representations. Reading _St_ alone does not recover the second term, which depends on future writes.

These observations motivate ReaDy’s context-access design. A learned reader maps each draft representation to a query of the same committed state, allowing the retrieved context to vary across the block without advancing the target state. Residual integration retains the backbone’s role in modeling the continuation and combining that context with hidden features. The fixed-size state supplies this information without a token-wise memory scan. Section 3 places these reads within ReaDy’s semi-autoregressive drafting and verification process.

## 3 Method

ReaDy is a DSpark-based, state-conditioned speculative decoding method for HLA models. It combines block prediction with position-conditioned reads from the target’s committed recurrent states (Figure 2). We use DSpark’s parallel backbone and sequential prediction head (Cheng et al., 2026), and introduce a state-reading path in the final draft layer. Section 4.1 describes initialization and training.

### 3.1 State-Conditioned Block Drafting

**State interface.** At a committed prefix of length _t_, the target provides its hidden features and recurrent states from selected linear-attention layers. We write the state of head _a_ in layer _ℓ_ as _St_<sup>_ℓ,a_</sup> _∈_ R<sup>_dv×dk_</sup>, using the value-by-key convention of Section 2. These matrices summarize prefix associations without retaining a separate entry for every token. All draft positions access the same committed states; the information retrieved from them depends on the representation at each position.

**Figure 3:** State-reader execution before and after optimization. Direct gathering and fused state preparation and feature packing reduce intermediate tensor materialization and redundant data movement. Green blocks indicate optimized operations.

**Position-conditioned reading.** We place the reader in the final draft layer, after post-attention normalization and before the MLP. At this point, the draft representation has already incorporated context through the backbone’s existing attention path. Let _hj ∈_ R<sup>_d_</sup> denote this representation at draft position _j_, and let _S_<sup>¯</sup> be an RMS-normalized state. Suppressing layer and head indices, we express the read as

$$
z_j = W_q \mathrm{RMSNorm}(h_j), \quad q_j = U^\top z_j, \quad T = V^\top \bar{S}, \quad u_j = \frac{T q_j}{\sqrt{d_k}}. \tag{3}
$$

Here _Wq ∈_ R<sup>_r×d_</sup> and _U ∈_ R<sup>_r×dk_</sup> first form a rank- _r_ query bottleneck, then expand it to the full key space. The query _qj ∈_ R<sup>_dk_</sup> is thus restricted to a learned subspace. Independently, _V ∈_ R<sup>_dv×r_</sup> compresses the state’s value dimension, producing _T ∈_ R<sup>_r×dk_</sup> and an _r_-dimensional readout _uj_. In our final configuration, _dk_ = _dv_ = 128 and _r_ = 8: the reader forms an 8 _×_ 128 projected state while retaining the 128-dimensional key axis. Both constraints apply to the reader; the target continues to maintain its original 128 _×_ 128 recurrent states.

**Fusion and residual injection.** We collect the readouts from the selected layers and heads and concatenate them with their corresponding log-RMS state scales to form _fj_. Normalization controls the scale of the state entries, while the appended log-RMS features retain information about their original magnitudes. A bottleneck MLP maps the fused features back to the draft width:

$$
\Delta h_j = W_{\mathrm{up}}\,\mathrm{SiLU}(W_{\mathrm{down}}\,\mathrm{RMSNorm}(f_j)), \qquad h'_j = h_j + \Delta h_j. \tag{4}
$$

The draft MLP processes _h_<sup>_′_</sup> _j_ to produce the features used for base logits. DSpark’s sequential prediction head combines these logits with transition biases conditioned on the preceding token to generate the block. The residual combines retrieved prefix context with the backbone’s features, leaving continuation modeling to the drafter. Section 4.4 evaluates reader capacity, source layers, and injection placement.

**Drafting, verification, and commitment.** Each round uses target hidden features and recurrent states associated with the committed history. The parallel backbone forms the draft representations, the reader supplies position-specific context, and the sequential head produces the candidate block. Under our greedy decoding setting, the target accepts the longest candidate prefix matching its argmax predictions. The first mismatch ends acceptance: the remaining proposals are discarded, and a target-supplied correction is committed with the accepted prefix. If the whole block is accepted, the target supplies a bonus token, unless generation has terminated. Subsequent rounds read only states associated with committed tokens; states from rejected continuations are not retained. This process repeats until EOS or the output limit. ReaDy changes how proposals are conditioned while retaining the existing verification rule.

### 3.2 Efficient State Access

**State-access footprint.** For _M_ selected layer–head pairs, the reader’s source states contain _Mdvdk_ elements, independent of prefix length _t_. A token-wise KV memory with the same head count and key/value widths contains _Mt_ ( _dk_ + _dv_ ) elements. This comparison concerns the context-source footprint; actual memory traffic also depends on execution and reuse. The state-side projection _T_ is independent of draft position, so it can be shared across the queries in a block. The projected states contain _Mrdk_ elements, reducing the value width of each subsequent read from _dv_ to _r_. Low rank reduces this read cost without eliminating the full-state access needed for preparation. This analysis concerns only the added context channel; the target and drafter retain their existing attention caches and computation.

**Avoiding redundant data movement.** A fixed-size context source can still incur substantial overhead if gathering and preparation materialize intermediate tensors. We optimize this path as illustrated in Figure 3. A fused gather kernel writes selected committed states directly into a preallocated execution buffer, eliminating an intermediate tensor and an additional copy. We fuse pointwise state preparation and readout feature packing to avoid separate passes over intermediate results. Native RMSNorm kernels further avoid redundant casts. These changes reduce the execution cost of the reader without changing which committed states it accesses.

As shown in Figure 4, these optimizations reduce state-gather latency from 16.388 to 4.622 _µ_ s (71.8%) and state-reader latency from 65.519 to 47.094 _µ_ s (28.1%). These measurements quantify operator-level savings; end-to-end decoding gains are reported in Section 4.2.

**Figure 4:** Operator latency before and after optimization. State gathering and state reading achieve latency reductions of 71.8% and 28.1%, respectively.

## 4 Experiments

We evaluate ReaDy’s decoding performance and examine how its state-reading architecture balances draft acceptance against execution cost.

### 4.1 Training and Evaluation Setup

**Initialization and two-stage training.** We use Qwen3.8-27B as the target and initialize ReaDy’s drafting backbone and prediction head from a pretrained DSpark model (Cheng et al., 2026) released by RadixArk.<sup>1</sup> We adapt the drafter on Open-PerfectBlend.<sup>2</sup> In the first stage, we freeze the drafter and train only the state reader on 20k samples. In the second stage, we jointly train the reader and the drafter’s LoRA parameters (Hu et al., 2021) on 50k samples. The target model remains frozen throughout. Both stages use

$$
\mathcal{L} = \mathcal{L}_{\mathrm{CE}} + 0.1\,\mathcal{L}_{\mathrm{L1}}. \tag{5}
$$

combining cross-entropy with an L1 loss between draft and target probability distributions, without a confidence loss. This objective and adaptation recipe differ from DSpark’s original training. Comparisons with the pretrained DSpark baseline therefore reflect both adaptation and state access; Table 2 additionally compares ReaDy with fine-tuning without state access. Appendix B describes the data mixture, loss aggregation, and optimizer settings.

1 https://huggingface.co/RadixArk/Qwen3.8-27B-DSpark

2 https://huggingface.co/datasets/mlabonne/open-perfectblend

**Inference settings.** We compare ReaDy with autoregressive (AR) decoding and the pretrained DSpark drafter. Each model instance runs on one NVIDIA B200 GPU with SGLang (Zheng et al., 2024), using BF16 without quantization and a request concurrency of one. Evaluation requests are distributed across GPUs, with each input compared across methods on the same GPU. All methods use greedy decoding (temperature zero), with thinking enabled, a maximum of 1,024 output tokens, and a context limit of 16,384 tokens. Generation stops upon EOS. Both DSpark and ReaDy use a draft block size of seven. Unless otherwise specified, ReaDy reads target states from layers 30 and 62 with reader rank eight and injects the resulting residual once, after attention in the final draft layer.

**Table 1:** Decoding performance on a single NVIDIA B200 GPU. TPS excludes prefill; × AR is the speedup over autoregressive decoding. The final column reports ReaDy’s TPS gain over DSpark. Acceptance length τ is the number of generated tokens per verification step, including target-supplied tokens. The average row uses mean TPS and mean τ; speedups are computed from mean TPS. Best results are bold.

| Task | Benchmark | AR TPS | DSpark TPS | DSpark ×AR | DSpark τ | ReaDy (ours) TPS | ReaDy (ours) ×AR | ReaDy (ours) τ | vs. DSpark |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.8-27B | Temperature = 0 | | | Draft block size = 7 | | | | | |
| Math | GSM8K | 96.40 | 362.25 | 3.76× | 5.28 | **393.60** | **4.08×** | **5.77** | **+8.66%** |
| Math | MATH-500 | 95.99 | 331.90 | 3.46× | 4.93 | **353.23** | **3.68×** | **5.27** | **+6.43%** |
| Code | HumanEval | 95.60 | 287.95 | 3.01× | 4.34 | **310.29** | **3.25×** | **4.70** | **+7.76%** |
| Code | MBPP | 96.21 | 296.00 | 3.08× | 4.34 | **317.55** | **3.30×** | **4.68** | **+7.28%** |
| Code | LiveCodeBench | 94.33 | 219.23 | 2.32× | 3.49 | **234.28** | **2.48×** | **3.75** | **+6.86%** |
| Chat | MT-Bench | 96.11 | 234.54 | 2.44× | 3.47 | **256.71** | **2.67×** | **3.81** | **+9.45%** |
| Chat | Alpaca | 96.38 | 231.09 | 2.40× | 3.37 | **253.79** | **2.63×** | **3.73** | **+9.83%** |
| Average | | 95.86 | 280.42 | 2.93× | 4.17 | **302.78** | **3.16×** | **4.53** | **+7.97%** |

**Figure 5:** Draft-prefix survival in mathematics, code, and dialogue. At position _j_, the rate is the fraction of fully observable blocks in which all first _j_ proposals are accepted, pooled within each benchmark. ReaDy improves survival at every position. The curves show cumulative survival, not acceptance conditional on earlier positions.

**Benchmarks and metrics.** We evaluate seven benchmarks across three task categories. Mathematical reasoning is evaluated on GSM8K (Cobbe et al., 2021) and MATH500 (Hendrycks et al., 2021). For code generation, we use sanitized MBPP (Austin et al., 2021), HumanEval (Chen et al., 2021), and LiveCodeBench (Jain et al., 2024). Dialogue and instruction following are evaluated using the first turn of MT-Bench (Zheng et al., 2023) and a fixed Alpaca subset (Taori et al., 2023). We report server-side decoding throughput in tokens per second (TPS), excluding prefill. Acceptance length is the total number of output tokens divided by the total number of verification rounds, including tokens supplied by the target model; it therefore measures the average progress per verification. For the overall throughput comparison, we first average TPS across benchmarks and then compute speedups from these averages.

### 4.2 Main Results

Table 1 shows that ReaDy improves both throughput and acceptance length on every benchmark. Its mean decoding throughput reaches 302.78 tokens/s, compared with 95.86 for AR decoding and 280.42 for DSpark, yielding a 3.16 _×_ speedup over AR and a further 7.97% gain over DSpark. The improvement extends across task types: throughput gains over DSpark range from 6.43% to 8.66% on mathematics and code generation, and reach 9.45% on MT-Bench and 9.83% on Alpaca. The corresponding overall acceptance-length gain is 8.50%. Thus, the additional progress per verification is sufficient to offset the cost of state retrieval in the evaluated setting. The slightly smaller throughput gain also highlights the need to control reader overhead, which motivates the design comparisons below. Appendix C illustrates how an early mismatch affects block acceptance in an individual generation.

### 4.3 Draft-Prefix Survival

Mean acceptance length summarizes overall progress but does not show how agreement changes across a draft block. We therefore examine all seven proposed positions using the final checkpoint. Figure 5 reports cumulative prefix survival for Math (GSM8K), Code (HumanEval), and Chat (MT-Bench). At position _j_, this is the fraction of eligible drafting rounds in which all of the first _j_ proposed tokens are accepted, rather than the acceptance probability conditional on earlier positions surviving. ReaDy has higher prefix survival at every position in all three benchmarks. At the seventh position, survival increases from 45.98% to 58.17% on GSM8K, from 25.89% to 31.19% on HumanEval, and from 12.59% to 16.11% on MT-Bench. Thus, a larger fraction of ReaDy’s complete seven-token proposals survive verification. Appendix E describes the measurement protocol and its scope.

### 4.4 Ablation Studies

**Fine-tuning without state access.** To assess the benefit beyond additional training, Table 2 includes a fine-tuned DSpark variant without the state adapter. Fine-tuning alone raises throughput from 280.42 to 286.50 tokens/s and acceptance length from 4.1739 to 4.2732, confirming that adaptation contributes to the improvement over the original checkpoint. ReaDy further reaches 302.78 tokens/s and an acceptance length of 4.5285: gains of 5.68% and 5.97%, respectively, over this no-state variant. This comparison supports an additional benefit from state-conditioned adaptation. The 7.97% throughput gain over pretrained DSpark therefore reflects both continued adaptation and state access.

**Table 2:** Fine-tuning control. FT denotes fine-tuning without state access; gains are relative to DSpark.

| Method | TPS | τ | ∆TPS (%) |
|---|---|---|---|
| DSpark | 280.42 | 4.1739 | 0.00 |
| DSpark + FT | 286.50 | 4.2732 | 2.17 |
| ReaDy | **302.78** | **4.5285** | **7.97** |

Tables 3–6 compare reader capacity, state source layers, residual injection layers, and injection position. Each architectural experiment varies one component of ReaDy and reports mean decoding throughput (TPS), acceptance length (τ), and their relative gains (∆ TPS and ∆ τ, in percent) over the pretrained DSpark baseline. Bold values identify the best result in each table.

**Reader capacity.** Table 3 compares ranks 8, 16, 32, and 128 in both key and value spaces. Increasing rank from eight to 128 raises mean acceptance length from 4.5285 to 4.5404, but reduces the throughput gain over DSpark from 7.97% to 7.81%. Rank eight retains most of the acceptance benefit and gives the highest measured throughput, supporting a compact supplementary readout.

**Table 3:** Reader rank. Full rank uses 128-dimensional key and value spaces.

| Reader rank | TPS | τ | ∆TPS | ∆τ |
|---|---|---|---|---|
| DSpark | 280.42 | 4.1739 | 0.00 | 0.00 |
| 8 | **302.78** | 4.5285 | **7.97** | 8.50 |
| 16 | 302.36 | 4.5298 | 7.82 | 8.53 |
| 32 | 302.21 | 4.5323 | 7.77 | 8.59 |
| 128 (full) | 302.31 | **4.5404** | 7.81 | **8.78** |

**State source layers.** State usefulness varies substantially by source layer (Table 4). Layer 62 alone yields a 7.48% acceptance gain, compared with 2.45% and 2.85% for layers 2 and 30. Combining layers 30 and 62 raises acceptance and throughput gains to 8.50% and 7.97%; adding layer 2 reduces them to 6.89% and 6.22%. The two-layer combination therefore provides the best measured trade-off, suggesting complementary context without the cost of an additional state source.

**Table 4:** State source layers (target layer IDs).

| Target layer IDs | TPS | τ | ∆TPS | ∆τ |
|---|---|---|---|---|
| DSpark | 280.42 | 4.1739 | 0.00 | 0.00 |
| (2) | 286.11 | 4.2763 | 2.03 | 2.45 |
| (30) | 287.17 | 4.2929 | 2.41 | 2.85 |
| (62) | 300.21 | 4.4862 | 7.06 | 7.48 |
| (30, 62) | **302.78** | **4.5285** | **7.97** | **8.50** |
| (2, 30, 62) | 297.86 | 4.4614 | 6.22 | 6.89 |

**Number of injections.** Table 5 compares injecting context only in the final draft layer (layer 4), in layers 0, 2, and 4, and in all five layers. Mean acceptance lengths are 4.5285, 4.5288, and 4.5284, respectively, whereas throughput falls from 302.78 to 299.93 and 297.35 tokens/s as more readers are added. Additional readers reduce measured throughput without materially increasing the number of tokens generated per verification. A single injection in the final layer provides the best throughput in this comparison.

**Table 5:** Injection layers (zero-indexed draft layer IDs).

| Draft layer IDs | TPS | τ | ∆TPS | ∆τ |
|---|---|---|---|---|
| DSpark | 280.42 | 4.1739 | 0.00 | 0.00 |
| (4) | **302.78** | 4.5285 | **7.97** | **8.50** |
| (0, 2, 4) | 299.93 | **4.5288** | 6.96 | **8.50** |
| (0, 1, 2, 3, 4) | 297.35 | 4.5284 | 6.04 | 8.49 |

**Injection position.** Within the final draft layer (Table 6), injecting after attention improves mean acceptance length from 4.4993 to 4.5285 and throughput from 301.94 to 302.78 tokens/s relative to injecting before attention. The advantage is modest but favors the placement used in ReaDy. At this position, the query is formed after the draft representation has incorporated attention context, and the retrieved information can subsequently be processed by the MLP.

**Table 6:** Injection position in the final draft layer.

| Injection site | TPS | τ | ∆TPS | ∆τ |
|---|---|---|---|---|
| DSpark | 280.42 | 4.1739 | 0.00 | 0.00 |
| Pre-attention | 301.94 | 4.4993 | 7.68 | 7.80 |
| Post-attention | **302.78** | **4.5285** | **7.97** | **8.50** |

## 5 Related Work

**Target context reuse for speculative drafting.** Drafters can reuse target hidden features or query target memory directly. GliDe (Du et al., 2024) and LongSpec (Yang et al., 2026) access the target’s KV cache through cross-attention. KVShot (Liu et al., 2026) compares hidden-feature and KV-cache reuse, highlighting the trade-off between richer context and retrieval cost. Although cache sharing avoids duplicate storage, reading token-wise history incurs memory traffic that grows with the number of attended tokens. ReaDy instead queries fixed-size recurrent states, using low-rank reads and fused operators to limit the additional I/O cost.

**Speculative decoding for recurrent and hybrid models.** Recurrent targets require dependency-aware verification and recovery of accepted states. Wang et al. (2024) address these challenges for Mamba and hybrid models; STree (Wu et al., 2025) extends tree verification to hybrid state-space models. SpecLA (Wang et al., 2026) combines topology-aware verification and factor-based state recovery with EAGLE-style drafting from recurrent target features. ReaDy focuses on position-conditioned reads of committed states for block drafting. We analyze this context interface and study reader capacity, state sources, and residual placement within a DSpark-based implementation.

## 6 Conclusion

We presented ReaDy, a DSpark-based, state-conditioned speculative decoding method for HLA models. Its reader retrieves position-specific context from committed recurrent states and integrates it with draft representations through residual updates. Low-rank reads and fused operators control the additional I/O overhead. ReaDy achieves an average 3.16 _×_ speedup over autoregressive decoding and a 7.97% throughput improvement over DSpark across seven benchmarks on Qwen3.8-27B using a single NVIDIA B200 GPU. These results demonstrate the value of recurrent-state retrieval for improving draft agreement and decoding efficiency within DSpark’s semi-autoregressive architecture.

Future work will explore training the complete drafter from scratch and learning to allocate state access and readout capacity across draft positions.

## References

- Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. 2021. Program synthesis with large language models. _Preprint_, arXiv:2108.07732.

- Jian Chen, Yesheng Liang, and Zhijian Liu. 2026. DFlash: Block diffusion for flash speculative decoding. _Preprint_, arXiv:2602.06036.

- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, et al. 2021. Evaluating large language models trained on code. _Preprint_, arXiv:2107.03374.

- Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, Yunfan Xiong, Yi Qian, Jiaqi Zhu, Shirong Ma, Xiaokang Zhang, Jiasheng Ye, Qinyu Chen, Chengqi Deng, Jiping Yu, Damai Dai, Zhengyan Zhang, Yixuan Wei, Yixuan Tan, Wenkai Yang, Runxin Xu, and 14 others. 2026. DSpark: Confidence-scheduled speculative decoding with semi-autoregressive generation. _Preprint_, arXiv:2607.05147.

- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. _Preprint_, arXiv:2110.14168.

- Cunxiao Du, Jing Jiang, Xu Yuanchen, Jiawei Wu, Sicheng Yu, Yongqi Li, Shenggui Li, Kai Xu, Liqiang Nie, Zhaopeng Tu, and Yang You. 2024. GliDe with a CaPE: A low-hassle method to accelerate speculative decoding. In _Proceedings of the 41st International Conference on Machine Learning_, volume 235 of _Proceedings of Machine Learning Research_, pages 11704–11720. PMLR.

- Geonmo Gu, Byeongho Heo, HeeJae Jun, Yoohoon Kang, Sangmin Lee, Sangdoo Yun, and Dongyoon Han. 2026. Verification-aware training for speculative decoding. _Preprint_, arXiv:2608.30135.

- Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. 2021. Measuring mathematical problem solving with the MATH dataset. In _Advances in Neural Information Processing Systems_.

- Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2021. LoRA: Low-rank adaptation of large language models. _Preprint_, arXiv:2106.09685.

- Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. 2024. LiveCodeBench: Holistic and contamination free evaluation of large language models for code. _Preprint_, arXiv:2403.07974.

- Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, and François Fleuret. 2020. Transformers are RNNs: Fast autoregressive transformers with linear attention. In _Proceedings of the 37th International Conference on Machine Learning_, volume 119 of _Proceedings of Machine Learning Research_, pages 5156–5165. PMLR.

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_, volume 202 of _Proceedings of Machine Learning Research_, pages 19274–19286. PMLR.

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. _Preprint_, arXiv:2503.01840.

- Tianyu Liu, Yuhao Shen, Xinyi Hu, Baolin Zhang, Hengxin Zhang, Jun Dai, Jun Zhang, Shuang Ge, Lei Chen, Yue Li, and Mingcheng Wan. 2026. When hidden states drift: Can KV caches rescue long-range speculative decoding? _Preprint_, arXiv:2604.26412.

- Qwen Team. 2025. Qwen3-Next: Towards ultimate training & inference efficiency.

- Zunhai Su, Bohan Sun, Xialie Zhuang, Shuibai Zhang, He Xiao, Hui Shen, Jing Xiong, Hengyuan Zhang, Zhongzhu Zhou, Tiantian Zhang, Ngai Wong, and Chuan-Wei Kuo. 2026. Massive activations in hybrid linear attention large language models: Pre-attention spikes and inter-spike plateaus. _Preprint_, arXiv:2608.12149.

- Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. 2023. Stanford alpaca: An instruction-following LLaMA model. GitHub repository.

- Junxiong Wang, Daniele Paliotta, Avner May, Alexander M. Rush, and Tri Dao. 2024. The Mamba in the Llama: Distilling and accelerating hybrid models. In _Advances in Neural Information Processing Systems_, volume 37.

- Zhibin Wang, Xuying Han, Zhaohua Yang, Fuliang Liu, Xue Li, Rong Gu, Sheng Zhong, and Chen Tian. 2026. SpecLA: Efficient speculative decoding for linear-attention models. _Preprint_, arXiv:2607.16673.

- Yangchao Wu, Zongyue Qin, Alex Wong, and Stefano Soatto. 2025. STree: Speculative tree decoding for hybrid state-space models. _Preprint_, arXiv:2505.14969.

- Penghui Yang, Cunxiao Du, Fengzhuo Zhang, Haonan Wang, Tianyu Pang, Chao Du, and Bo An. 2026. LongSpec: Long-context lossless speculative decoding with efficient drafting and verification. In _Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 1826–1844. Association for Computational Linguistics.

- Songlin Yang, Jan Kautz, and Ali Hatamizadeh. 2025. Gated delta networks: Improving mamba2 with delta rule. In _The Thirteenth International Conference on Learning Representations_.

- Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Hao Zhang, Joseph E. Gonzalez, and Ion Stoica. 2023. Judging LLM-as-a-judge with MT-Bench and chatbot arena. _Preprint_, arXiv:2306.05685.

- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. 2024. SGLang: Efficient execution of structured language model programs. In _Advances in Neural Information Processing Systems_.

## A Analysis of Recurrent-State Readouts

This appendix establishes the two statements used in Section 2. We use value-by-key states and omit layer and head indices.

### A.1 Information Available from Existing Queries

Let _S_ be a real _dv × dk_ matrix, _Q_ a known real _dk × m_ query matrix, and _O_ = _SQ_. Set Π _Q_ = _QQ_<sup>_†_</sup>, the orthogonal projector onto the column space of _Q_.

**Proposition 1.** For an arbitrary query _q∗_ and unrestricted _S_, the readout _Sq∗_ is uniquely determined by ( _O, Q_ ) if and only if _q∗_ belongs to the column space of _Q_.

**Proof.** Splitting _q∗_ into its components within and orthogonal to the query span gives

$$
S q_* = S \Pi_Q q_* + S(I - \Pi_Q) q_* = O Q^\dagger q_* + S(I - \Pi_Q) q_*. \tag{A.1}
$$

If _q∗_ lies in the span, the second term vanishes, establishing sufficiency. Otherwise, let _w_ = ( _I −_ Π _Q_ ) _q∗̸_ = 0. Then _w_<sup>_⊤_</sup> _Q_ = 0 and _w_<sup>_⊤_</sup> _q∗_ = _∥w∥_ 2<sup>2</sup><sup>_>_</sup> 0. For any nonzero _dv_-dimensional vector _u_, construct _S_<sup>_′_</sup> = _S_ + _uw_<sup>_⊤_</sup>. These two states satisfy

$$
S'Q = SQ, \qquad S'q_* - Sq_* = u \|w\|_2^2 \neq 0. \tag{A.2}
$$

They agree on all exposed readouts but differ on the new one, proving necessity.

The proposition concerns multiple queries to the same fixed state. Actual target features are formed at different positions and layers and include residual connections and nonlinear transformations. It therefore does not establish that the complete feature interface necessarily loses information relevant to drafting. Even when that interface determines the state, direct state access can change the computation required of a finite-capacity drafter. Whether this access improves prediction is an empirical question.

### A.2 Prefix Contributions to Future Readouts

For Gated DeltaNet (Yang et al., 2025), the update coefficients are

$$
A_i = \alpha_i (I - \beta_i k_i k_i^\top), \qquad B_i = \beta_i v_i k_i^\top. \tag{A.3}
$$

so that _Si_ = _Si−_ 1 _Ai_ + _Bi_. Fix a realized target-model continuation and its associated coefficients and queries. Define ordered products and accumulated writes by

$$
P_j = A_{t+1} \cdots A_{t+j}, \qquad W_j = \sum_{a=1}^{j} B_{t+a} A_{t+a+1} \cdots A_{t+j}. \tag{A.4}
$$

where an empty product is the identity matrix.

**Proposition 2.** For every _j ≥_ 1, _St_ + _j_ = _StPj_ + _Wj_. Consequently, the raw attention readout satisfies Equation (2).

**Proof.** The claim holds for _j_ = 1 by the update rule. Assuming it holds for _j_, one further update gives

$$
S_{t+j+1} = (S_t P_j + W_j) A_{t+j+1} + B_{t+j+1} = S_t P_{j+1} + W_{j+1}. \tag{A.5}
$$

which proves the state identity by induction. Right-multiplication by _qt_ + _j_ yields the readout decomposition.

This is an algebraic decomposition along a fixed continuation. Future coefficients and queries depend on that continuation, so _qj_<sup>eff</sup> = _Pjqt_ + _j_ is not an input available to the drafter. Nor does the first term recover subsequent writes, _Wjqt_ + _j_. ReaDy instead learns position-conditioned queries through the drafting objective, with normalization and low-rank projections restricting the practical reader. The analysis motivates an additional route to committed-prefix context; it does not assert exact recovery of future readouts.

## B Training Details

**Training data.** Open-PerfectBlend is a public instruction mixture covering mathematics, code, conversation, and instruction following. Its eight source corpora are listed in Table 7, using counts reported by the dataset card. The card reports removing 88.1k examples during deduplication. These counts describe the public mixture, rather than the source proportions of our 20,000- and 50,000-sample adaptation sets.

**Training mode.** In its offline experiments, the original DSpark paper (Cheng et al., 2026) regenerates responses to Open-PerfectBlend prompts using each target model and adopts non-thinking mode for data generation and evaluation. Our two-stage adaptation instead targets thinking-mode generation, consistent with our evaluation setting. The non-thinking setting here refers to the original paper, not an assumption about the training data of the RadixArk checkpoint.

**Table 7:** Source-corpus counts reported by the Open-PerfectBlend dataset card, before mixture deduplication. These are not per-source counts for ReaDy’s training subsets.

| Source corpus | Reported samples |
|---|---|
| MetaMathQA | 395,000 |
| UltraInteract SFT | 288,579 |
| UltraChat | 207,865 |
| Orca-Math | 200,035 |
| UltraFeedback | 187,405 |
| Evol-CodeAlpaca | 111,272 |
| AutoIF | 61,492 |
| LMSYS Arena human preferences | 57,362 |

**Loss aggregation.** Each training anchor predicts seven tokens. We weight draft position _j_ by _wj_ = exp( _−j/_ 4) for _j_ = 0 _, . . . ,_ 6. Let _Vi_ contain the valid anchor–position pairs ( _a, j_ ) in sequence _i_. With _ℓ_<sup>_i,a,j_</sup> CE<sup>and</sup><sup>_ℓ_</sup> L1<sup>_i,a,j_</sup> denoting the corresponding cross-entropy and probability-distribution L1 losses, the full-sweep sequence loss is

$$
\mathcal{L}_i = \frac{\sum_{(a,j) \in V_i} w_j \left(\ell^{\,i,a,j}_{\mathrm{CE}} + 0.1\,\ell^{\,i,a,j}_{\mathrm{L1}}\right)}{\sum_{(a,j) \in V_i} w_j}.
$$

We first normalize within each sequence, as above, then average the sequence losses across the four training GPUs. The confidence-loss weight is zero. We use no additional KL-divergence, feature-reconstruction, or reward loss.

**Relation to DSpark training.** We reuse a pretrained DSpark drafter, but do not reproduce its original training recipe. The published DSpark objective combines cross-entropy, probability-distribution L1, and confidence losses with weights 0.1, 0.9, and 1.0, respectively (Cheng et al., 2026). Our adaptation instead uses Equation (5), with the position weighting and aggregation described above. Thus, the original-checkpoint comparison measures the complete adaptation procedure, while the no-state fine-tuning comparison in Table 2 provides a separate reference for assessing the state adapter.

**Optimization.** Both stages use AdamW with FP32 master parameters and optimizer states. The peak learning rate is 1 _×_ 10<sup>_−_4</sup> in the reader-only stage and 5 _×_ 10<sup>_−_5</sup> in the joint-adaptation stage. Both stages use cosine decay after warmup. Table 8 lists the optimizer settings.

**Table 8:** Optimizer settings for the two adaptation stages.

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| (β1, β2) | (0.9, 0.999) |
| ϵ | 10<sup>−8</sup> |
| Peak learning rate (stage 1) | 1×10<sup>−4</sup> |
| Peak learning rate (stage 2) | 5×10<sup>−5</sup> |
| Weight decay | 0 |
| Gradient clipping threshold | 1.0 |

## C Qualitative Example

Figure 6 compares seven-token proposals from DSpark and ReaDy at the same summary prefix in an Alpaca story-summarization example. DSpark first differs from the target at the third position, proposing “harvested” where the target produces “produced.” This mismatch ends its accepted prefix after two proposed tokens, even though its remaining displayed tokens match the target continuation. ReaDy matches all seven target tokens. The example illustrates how agreement at an early draft position determines how much of the proposed block can be accepted.

## D Background

### D.1 Linear and Hybrid Linear Attention

During autoregressive decoding, full attention reads token-wise keys and values whose storage grows with the prefix. Kernel linear attention instead aggregates past key–value associations into a recurrent state (Katharopoulos et al., 2020). For a positive feature map _ϕ_, a causal attention head can be written as

$$
S_t = S_{t-1} + v_t \phi(k_t)^\top, \quad z_t = z_{t-1} + \phi(k_t), \quad o_t = \frac{S_t \phi(q_t)}{z_t^\top \phi(q_t)}. \tag{D.1}
$$

with zero initial states. Here _qt_, _kt_, and _vt_ are the current query, key, and value; _zt_ supplies the normalization. At fixed feature dimensions, the state size and the cost of one recurrent update and readout are independent of prefix length. The state stores aggregated associations, whereas the query selects a particular readout.

**Figure 6:** An Alpaca story-summarization example. Green highlights accepted proposed tokens; red marks the first mismatch. DSpark matches two of the seven proposals before its first mismatch, while ReaDy matches all seven. These counts refer only to accepted draft proposals, excluding target-supplied tokens.

Subsequent designs improve how this limited memory is updated. Data-dependent gates control retention, while delta-rule updates revise the association addressed by the current key. Gated DeltaNet combines these mechanisms (Yang et al., 2025). For one head with normalized keys, its update can be written as

$$
\tilde{S}_t = \alpha_t S_{t-1}, \quad \tilde{e}_t = v_t - \tilde{S}_t k_t, \quad S_t = \tilde{S}_t + \beta_t \tilde{e}_t k_t^\top, \quad o_t = S_t q_t. \tag{D.2}
$$

In the original parameterization, the input-dependent gates _αt, βt ∈_ (0 _, 1) control retention and write strength, respectively. The decay gate first attenuates the previous state. The delta term then corrects the difference between the incoming value _vt_ and the value retrieved by _kt_ from that decayed state. This supports both global forgetting and a targeted update to the current key–value association. Here _ot_ denotes the raw attention readout, before the block’s output normalization and gating; the kernel-attention denominator in Equation D.1 is not used.

Expanding Equation D.2 gives

$$
S_t = S_{t-1} A_t + B_t, \quad A_t = \alpha_t (I - \beta_t k_t k_t^\top), \quad B_t = \beta_t v_t k_t^\top. \tag{D.3}
$$

Thus, _At_ transforms existing associations and _Bt_ writes the new value. This is the state transition used in Section 2 to separate the contribution of the committed prefix from subsequent writes.

Hybrid linear attention interleaves recurrent layers with full-attention layers, combining compact state-based context modeling with access to individual cached tokens (Qwen Team, 2025). The recurrent layers maintain fixed-size states, while full-attention layers retain growing KV caches. This layer organization also shapes activation dynamics: massive activations form spikes before full-attention layers and can persist as plateaus across intervening linear-attention layers (Su et al., 2026). ReaDy accesses the recurrent states as supplementary context for drafting, without changing the target’s hybrid architecture.

### D.2 Speculative Decoding

In standard speculative decoding (Leviathan et al., 2023), an autoregressive drafter samples a block of _b_ candidates _y_ 1 _, . . . , yb_. Let _qj_ and _pj_ denote the draft and target distributions conditioned on the committed prefix and _y<j_. The target evaluates these prefixes in parallel. Candidates are checked from left to right, accepting _yj ∼ qj_ with probability

$$
\alpha_j(y_j) = \min\left(1, \frac{p_j(y_j)}{q_j(y_j)}\right). \tag{D.4}
$$

At the first rejection, the remaining proposals are discarded and a replacement is sampled from

$$
p_j^{\mathrm{corr}}(v) = \frac{[p_j(v) - q_j(v)]_+}{\sum_{u \in \mathcal{V}} [p_j(u) - q_j(u)]_+}. \tag{D.5}
$$

where [ _x_ ]+ = max( _x,_ 0). If all candidates are accepted, an additional token is sampled from _pb_ +1. This procedure preserves the target distribution.

Our greedy evaluation accepts the longest prefix matching the target’s argmax predictions. The first mismatch ends the accepted prefix. Our reported _τ_ counts all committed tokens per verification, including target-supplied correction or bonus tokens, rather than only accepted proposals. Except when generation terminates, accepting _a_ proposals yields _a_ + 1 committed tokens.

### D.3 Target and Drafter Architectures

**Hybrid target model.** Qwen3.8-27B has a dense language backbone with 64 layers and hidden width 5,120.<sup>3</sup> Its layer pattern repeats three Gated DeltaNet layers followed by one gated full-attention layer, yielding 48 recurrent layers and 16 full-attention layers. The former retain fixed-size matrix states, while the latter use token-wise KV caches. The published configuration specifies 128-dimensional recurrent keys and values, giving the 128 _×_ 128 per-head states accessed by ReaDy. Under zero-based indexing, the selected source layers 30 and 62 are both recurrent layers. ReaDy leaves this hybrid target architecture unchanged and adds a read-only interface to its committed recurrent states.

3 https://huggingface.co/Qwen/Qwen3.8-27B

**DSpark architecture.** DSpark (Cheng et al., 2026) combines a DFlash-based parallel backbone (Chen et al., 2026) with a lightweight sequential prediction head. The backbone processes a block in one forward pass to produce position-wise representations and base logits. A sequential head adds transition biases conditioned on earlier proposals: the paper’s Markov variant uses the preceding token through a low-rank transition map, while its RNN variant carries a within-block hidden state. DSpark also introduces confidence-based verification scheduling, separately from this drafting architecture. ReaDy supplies additional target-state context to the backbone through residual updates.

**Checkpoint used in this work.** The RadixArk Qwen3.8-27B-DSpark model card describes five full-attention draft layers with hidden width 5,120, 32 query heads, and eight KV heads. It receives auxiliary target features from layers 5, 19, 33, 47, and 61 and uses a rank-256 Markov head. These are properties of the released drafter that initializes ReaDy; the rank-eight setting in Section 3.1 belongs to our state reader. The original hidden-feature path and the added recurrent-state path therefore expose different interfaces to target context.

## E Draft-Prefix Survival Protocol

Both methods decode identical prompts with greedy generation, concurrency one, a maximum of 1,024 new tokens, and natural EOS termination. Diagnostic tracing and uninstrumented runs produce identical output token sequences. We pool fully observable drafting rounds separately for each method and benchmark. For _N_ eligible rounds, let _Ai_ denote the number of accepted proposals in round _i_. For _j_ = 1 _, . . . ,_ 7, the plotted estimator is

$$
\hat{P}_j = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\{A_i \ge j\}. \tag{E.1}
$$

Terminal rounds with incomplete observations are censored, rather than counted as rejection events. The methods have different drafting boundaries, so their curves aggregate different rounds along identical output sequences.
