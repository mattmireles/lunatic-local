# H-Spec: Parallel Speculative Decoding Without a Drafter-Side KV Cache

> **Paper metadata**
>
> - **Authors:** Weifan Jiang, Krishna Teja Chitty-Venkata, Megan Flynn, Reed Meyerson, Zhenting Qi, Tianyu Wu, Eldar Kurtic, Minlan Yu, Alexandre Marques
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-09-21
> - **Identifier:** arXiv:2609.24197v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2609.24197v1)
> - **Ingest source:** `README/Papers/pdfs/h-spec-parallel-speculative-decoding-without-a-drafter-side-kv-cache.pdf` ([PDF](https://arxiv.org/pdf/2609.24197))
> - **Source SHA-256:** `bde0727044cb594d0e80a2b5d1ac4dbc37b894da3c33cbdd5832b0beea98654d`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2609.24197v1) — panel captions for Figure 8; HTML SHA-256 `cf9e1ddfe501916f051a1bb9d801d632535561156fdd83abe527c135aa92a6a0`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models](./ready-recurrent-states-as-dynamic-context-for-speculative-drafting-in-hybrid-linear.md) — Identify which target state the proposer reads and which it must not change.
- **Papers:** [DSpine2: Scaling Speculative Decoding with Hybrid Linear-Sparse Context and Layer-Wise Propagation](./dspine2-scaling-speculative-decoding-with-hybrid-linear-sparse-context-and-layer.md) — cites this paper (arXiv:2609.24197)
- **Papers:** [Recurrent Drafter for Fast Speculative Decoding in Large Language Models](./recurrent-drafter-for-fast-speculative-decoding-in-large-language-models.md) — cited in references (arXiv:2403.09919)
- **Papers:** [D-cut: Adaptive Verification Depth Pruning for Batched Speculative Decoding](./d-cut-adaptive-verification-depth-pruning-for-batched-speculative-decoding.md) — cited in references (arXiv:2607.14647)
- **Papers:** [Speculative Verification: Exploiting Information Gain for Speculative Decoding](./speculative-verification-exploiting-information-gain-for-speculative-decoding.md) — cited in references (DOI 10.18653/v1/2026.findings-acl.1809)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (DOI 10.18653/v1/2024.emnlp-main.422)

---

# H-Spec: Parallel Speculative Decoding Without a Drafter-Side KV Cache

Weifan Jiang<sup>1,†</sup>, Krishna Teja Chitty-Venkata<sup>2,†</sup>, Megan Flynn<sup>3</sup>, Reed Meyerson<sup>3</sup>, Zhenting Qi<sup>1</sup>, Tianyu Wu<sup>1</sup>, Eldar Kurtic<sup>3,4</sup>, Minlan Yu<sup>1</sup>, Alexandre Marques<sup>5,†</sup>

1Harvard University, 2Capital One, 3Red Hat, 4ISTA, 5NVIDIA  
Correspondence: weifanjiang@g.harvard.edu

†Work done while at Red Hat.

## Abstract

Speculative decoding losslessly accelerates large language model inference by having a lightweight draft model predict future tokens for verification by the target model. Recent block diffusion drafters further reduce drafting latency by predicting multiple tokens in parallel. However, existing block drafters project target hidden states at every input position into a separate drafter-side KV cache, incurring per-request memory and KV-write overhead that grow with concurrency; directly reusing target KVs in place removes this cache but fails to sustain draft quality throughout the block. We propose a hybrid target-context injection method that complements direct target KV reuse with target hidden states only at the last input position, requiring no separate drafter-side KV cache. Building on this design, we propose H-Spec, a hybrid Mamba-attention parallel drafter that consumes the two target-context sources through complementary modules. Mamba modules are initialized with projected last-token target hidden states, while attention modules reuse target KVs in place. Despite its recurrent formulation, Mamba’s parallel scan allows H-Spec to preserve block-parallel drafting. Across three target models and diverse tasks, H-Spec improves over the best baseline by 5.0–13.3% in mean accepted length and 5.3–12.6% in batch-size-1 inter-token latency speedup. Under concurrent serving, H-Spec consistently achieves higher throughput while maintaining lower KV cache utilization than baselines across evaluated concurrency levels. 

## 1. Introduction

Large language models (LLMs) generate text _autoregressively_ : each output token is conditioned on all preceding tokens. Speculative decoding (Leviathan et al., 2023) has emerged as a primary solution to this sequential bottleneck: a lightweight draft model predicts the next _𝑘_ tokens; the larger target model then verifies the _𝑘_ tokens in a single forward pass. Traditional drafters predict future tokens autoregressively (Cheng et al., 2024; Li et al., 2024a,b, 2025); recent works instead leverage _block diffusion models_ as drafters to predict _𝑘_ tokens in parallel, further improving speedup (Chen et al., 2026; Huang et al., 2026; Cheng et al., 2026; Karimi et al., 2026; Inco AI, 2026). 

Block drafters incorporate target-model context through _KV injection_ , keeping their predictions closely conditioned on the target model but requiring a separate drafter-side KV cache that increases GPU memory utilization. For every input token, target-model hidden states are projected into Key and Value representations, which the drafter consumes as prefix context when predicting the next block. Since each request maintains its own drafter-side KV cache, both memory usage and KV-write overhead grow under concurrent serving. Therefore, we ask: _can we design a parallel drafter that preserves strong target-model conditioning without the additional drafter-side KV cache?_

The most straightforward way to eliminate this extra cache is to let the block drafter reuse the target model’s existing KV cache directly. To evaluate the approach, we modify the KV injection mechanism in a representative block drafter, DFlash (Chen et al., 2026), to reuse the target KV cache in place. Compared to vanilla DFlash, this straightforward solution largely preserves draft acceptance at early draft positions in the block, but consistently degrades at later positions across multiple evaluated tasks (Figure 4), suggesting weaker target-context conditioning than hidden-state-based injection. Overall, eliminating this drafter-side KV cache requires more than direct target-KV reuse to sustain draft quality throughout the block. 

Motivated by the study above, we propose a hybrid context-injection method that achieves strong target conditioning without the drafter-side KV cache. Specifically, we combine two complementary sources of target-model context: in-place target KV reuse and target-model hidden states only at the last input position. Under causal attention, hidden states at the last input position are conditioned on the entire prefix, providing a full input summary with O(1) storage; the target model’s existing KVs provide fine-grained position-wise information at no additional memory cost. Together, these two sources offer complementary target conditioning without additional O( _𝑁_ ) memory overhead. 

Based on this new context injection, we propose **H-Spec** , a hybrid Mamba-attention parallel drafter that consumes the two target-context sources through different modules. The Mamba modules (Gu & Dao, 2024; Dao & Gu, 2024) are initialized with projected target-model hidden states at the last input position, as the prefix summary provided in these hidden states aligns naturally with the role of Mamba’s recurrent state. Attention modules consume the target-model KV cache in place, leveraging its position-wise context. Despite its recurrent formulation, Mamba evaluates all draft positions through a parallel scan, allowing H-Spec to preserve block-parallel drafting. 

Evaluations show that H-Spec improves both single-request draft quality and end-to-end serving efficiency. Across three target models and diverse tasks, H-Spec improves mean accepted length over the best baseline by 5.0–13.3% and inter-token latency speedup by 5.3–12.6% at batch size 1, while eliminating the drafter-side KV cache entirely. Under vLLM serving (Kwon et al., 2023), H-Spec achieves the highest throughput while maintaining the lowest KV cache utilization across concurrency levels. Figure 1 shows an example on a math workload with the Qwen3-8B target model, where H-Spec Pareto-dominates other parallel drafters at matched concurrency from 8 to 128 concurrent requests. 




Figure 1 | **H-Spec achieves the highest throughput and lowest KV utilization** across 8–128 concurrent requests in an example use case. 

To summarize, we identify the drafter-side KV cache as an avoidable memory cost in existing block drafters; we eliminate this bottleneck through a novel hybrid target-context injection mechanism. This design improves both draft quality and serving efficiency. More broadly, our results highlight system efficiency under concurrent serving as an important consideration in drafter design. 

## 2. Background and motivation

**Speculative decoding speedup.** In each speculative decoding step, a lightweight draft model M _𝐷_ proposes _𝑘_ future tokens, which the target model M _𝑇_ verifies in one forward pass (Leviathan et al., 2023). The achieved speedup depends on both the number of accepted draft tokens and the drafter runtime. We discuss the full acceptance procedure in Appendix §A. 

Following Sadhukhan et al. (2025), given _𝑘_ drafted tokens per step, the average per-token latency under speculative decoding is given by: $L_{sd} = (T_D(k) + T_T)/\tau$, where $T_D(k)$ and $T_T$ represent the time to draft _𝑘_ tokens by M _𝐷_ , and the time of a single forward pass for M _𝑇_ , respectively. 1 ≤ _𝜏_ ≤ _𝑘_ + 1 is the mean accepted length (MAL), representing the average number of accepted draft tokens per step plus the target-generated “bonus” token. The overall speedup is _𝐿𝑇_ / _𝐿𝑠𝑑_ , where _𝐿𝑇_ is the per-token latency of M _𝑇_ without speculative decoding. 

Figure 2 | **KV injection in existing block diffusion drafters:** Target hidden states at each input position are projected into a drafter-side KV entry, separate from existing target KVs. 

Table 1 | **Drafter-side KV introduces additional GPU memory overhead.** Per-token KV cache size across target models and their corresponding official DFlash checkpoints. KV caches are stored in bf16. 

| **Target model** | **Target KV /token** | **Draft KV /token** | **KV/token increase** |
|---|---|---|---|
|Qwen3-4B|144 KiB|20 KiB|1.139×|
|Qwen3-8B|144 KiB|20 KiB|1.139×|
|Llama3.1-8B-Instruct|128 KiB|20 KiB|1.156×|
|Qwen3.5-27B|64 KiB|24 KiB|1.375×|
|Qwen3.5-397B-A17B|30 KiB|24 KiB|1.800×|




**Block diffusion for parallel drafting.** Traditional drafters output the next _𝑘_ predictions autoregressively (Cheng et al., 2024; Li et al., 2024a,b, 2025). This approach bounds generation speed by the sequential draft cost. Recent block diffusion drafters break this bottleneck by generating all _𝑘_ draft tokens in a single forward pass. DFlash (Chen et al., 2026), a representative block diffusion drafter, uses a stack of Transformer layers with attention and MLP modules. Domino (Huang et al., 2026) and DSpark (Cheng et al., 2026) further append a lightweight sequential head that refines each draft position based on its preceding information, combining parallel drafting with causal correction. 

**KV injection in block drafting.** LLM hidden representations capture long-range dependencies and encode information useful for predicting future tokens (Samragh et al., 2025). Existing block drafters therefore employ a KV injection mechanism that leverages target hidden states (Figure 2). At every input position, hidden states from selected target-model layers are fused and projected into KV representations. The drafter attends to these KVs as prefix context when predicting the next block, keeping draft predictions closely conditioned on the target model and improving acceptance. 

**Limitation: drafter-side KV overhead.** While KV injection provides strong target-context conditioning, it requires an additional drafter-side KV cache in GPU memory for the lifetime of each request. Table 1 quantifies this cost using the official DFlash checkpoints released by the authors, where the drafter increases per-token KV memory to 1.1–1.8× compared with serving the target model alone. Furthermore, the memory usage and KV injection overhead increase as the number of in-flight requests grows. As shown in Figure 3, on Qwen3-8B, per-iteration drafter KV injection time increases by 4.7× from 4 to 128 concurrent requests. 




Figure 3 | **Per-step KV injection overhead grows with concurrency** , on the Qwen3-8B target and averaged over five waves; error bars are standard deviations (st.d.). 

## 3. Method: H-Spec

### 3.1. A straightforward solution: DFlash with direct target-KV reuse

The most straightforward way to eliminate the drafter-side KV cache is to let the drafter attend directly to the target model’s existing KV cache. We evaluate this approach by comparing DFlash with vanilla KV injection and direct target-KV reuse, both trained under a matched recipe. 

Vanilla DFlash extracts hidden states from five evenly spaced target-model layers, then fuses and projects them into drafter-side KV representations for the five-layer block diffusion drafter. Our modified version retains the same five-layer structure, but each drafter layer directly reuses the KV cache from one of the five selected target layers. We do not fuse KVs across target layers, as doing so would require materializing fused KVs and reintroduce the drafter-side extra memory. 




Figure 4 | **Reusing target KV alone reduces draft quality at later positions.** Per-position conditional acceptance rate for DFlash and the target-KV-reuse variant on Qwen3-8B. Error bars are 95% confidence intervals (CI) over 10,000 request-level bootstrap resamples; other CIs in the paper are computed similarly. 

As shown in Figure 4, direct target-KV reuse largely retains DFlash’s drafting capability at early draft positions (i.e., indices 0 and 1), with differences of −2.07 to +1.91 pp. in conditional acceptance rates on math, coding, chat, and agentic tasks. However, the gap widens at later positions, reaching up to 6.3, 12.5, and 16.5 pp. at indices 2, 4, and 6, across the four tasks. Overall, direct target-KV reuse alone does not sustain the draft quality achieved by conventional hidden-state-based KV injection, motivating a richer context injection. 

### 3.2. Hybrid target-context injection

An important difference between hidden states and KV representations is the contextual information they provide for drafting. At each input position, hidden states integrate information from preceding tokens and encode useful information for predicting future tokens (Samragh et al., 2025). In contrast, target KVs provide position-wise information for retrieval by future queries, but lack an explicit contextual summary over the entire input. 

Based on this observation, we propose a novel hybrid target-context injection method that complements direct KV reuse with target-model hidden states only at the last input position. Under causal attention, hidden states at the last position are conditioned on all preceding input tokens, providing the drafter with a compact summary of the full input sequence. Meanwhile, target KVs provide fine-grained position-wise context that complements this compact summary. Importantly, processing and storing hidden states at only the last input position incurs O(1) overhead relative to input length, eliminating the O( _𝑁_ ) drafter-side KV cache. The remaining challenge is to design a parallel drafter architecture that can make effective use of both context sources. 

### 3.3. H-Spec architecture

We propose H-Spec, a block-parallel drafter built around the hybrid target-context injection method above. Each context source is consumed by a module that aligns with the contextual information it provides. Specifically, the Mamba module is initialized from projected target hidden states at the last input position, whose full-input representation naturally aligns with the role of Mamba’s recurrent state. The attention module consumes target KVs in place. Figure 5 illustrates the overall design. 

#### 3.3.1. Mamba with state initialization from last-token hidden states

Mamba is a recurrent selective state-space architecture that compresses preceding context into a fixed-size state, which is updated at each position and carried forward to condition subsequent tokens (Gu & Dao, 2024). Given input $x_i$ and preceding state $S_{i-1}$, the state is updated as $S_i = \bar{A}_i S_{i-1} + \bar{B}_i x_i$, where $\bar{A}_i$ and $\bar{B}_i$ are input-dependent. Mamba-2 keeps the underlying selective recurrent formulation but uses a more structured per-head state transition under its State Space Duality (SSD) (Dao & Gu, 2024). H-Spec thus uses Mamba-2 for its improved runtime efficiency. 




Figure 5 | **H-Spec overview.** H-Spec initializes Mamba modules from projected last-token target hidden states and reuses target KVs in place through attention. A lightweight causal correction follows the hybrid backbone to improve inter-token dependencies. 

**Initial state injection.** As discussed, target hidden states at the last input position are conditioned on the full preceding context, making them naturally aligned with the role of Mamba’s recurrent state. We therefore use these hidden states to initialize Mamba: the last-token hidden states are fused across selected target-model layers and projected to serve as Mamba’s initial recurrent state, conditioning subsequent draft generation on the target model’s full input context. 

**Cross-layer hidden state fusion.** Let $h_n^{(m)}$ and $\mathcal{M}$ denote the target-model hidden state at the last input position $n$ from layer $m$, and the set of selected target layers for context injection, respectively. H-Spec obtains the initial Mamba-2 state $S_{\mathrm{init}}$ via:

$$F_n(\mathcal{M}) = \mathrm{Proj}_r\left(\mathrm{Concat}\left\{h_n^{(m)}\right\}_{m \in \mathcal{M}}\right), \qquad S_{\mathrm{init}} = \mathrm{Proj}_{d_S}(F_n(\mathcal{M}))$$

where $r$ is the intermediate rank used for cross-layer fusion and $d_S$ denotes the flattened dimensionality of Mamba-2’s recurrent state. H-Spec shares the same $\mathrm{Proj}_r$ and $\mathrm{Proj}_{d_S}$ weights across all drafter layers, so the initial state is only computed once per drafter forward pass. 

**Parallel-drafting compatibility.** Despite its recurrent nature, Mamba can evaluate sequence positions in parallel due to its _linear_ state recurrence. In H-Spec, the Mamba kernel starts from the injected initial state and computes the state evolution across all draft positions in one pass, avoiding sequential execution. This allows the hybrid Mamba-attention backbone to retain parallel drafting. 

**Input-dependent selectivity.** Following existing block diffusion drafters, we do not add positional embeddings to the masked block input. Although the first Mamba module receives the same mask-token embedding at each draft position, its recurrent scan produces position-dependent hidden states. Attention modules additionally incorporate positional information through RoPE (§3.3.2). As a result, Mamba modules after the first receive hidden states that vary across draft positions, preserving input-dependent selectivity across the block. 

#### 3.3.2. Attention modules with in-place target-KV reuse

In each H-Spec layer, the attention module follows the Mamba module, providing fine-grained, position-level context complementary to Mamba’s compact recurrent formulation. 

**KV dimension.** H-Spec’s attention modules match the target model’s KV dimensions, ensuring that target KVs can be reused as is. We also match H-Spec’s number of attention and KV heads to the target, although in practice reusing only a subset of target KV heads may suffice and could further reduce attention overhead; we leave this design space for future work. 

**Layer-wise KV mapping.** Each H-Spec layer’s attention module consumes the KV from one target model layer. This allows H-Spec to incorporate target-model information from multiple depths while preserving in-place KV reuse. Cross-layer KV fusion would instead require storing an additional fused KV in memory, reintroducing the drafter KV cache. 


**Attention mask.** We use causal attention over the masked block, with reused target KVs serving as prefix context to keep the draft closely conditioned on the target model. We use sliding-window attention (SWA) with a 2,048-token window for long-context stability (Eldenk et al., 2026). 

**Positional alignment for masked block inputs.** Because target KVs are stored post-RoPE in memory, masked-block Q/K vectors must use the target model’s RoPE _𝜃_ with position indices that continue from the target prefix, ensuring consistent positional encoding across the prefix and draft block. 

#### 3.3.3. Causal correction

Block diffusion models process all drafting positions in parallel but can weaken causal dependencies between adjacent positions, reducing coherence in the drafted sequence. Recent works therefore augment the parallel backbone with auxiliary components that strengthen inter-position dependencies. H-Spec specifically adopts DSpark’s Markov head (Cheng et al., 2026) after the hybrid backbone, introducing a first-order Markov dependency by adjusting the predicted logits at each draft position based on the prediction at the immediately preceding position. 

Causal correction is part of H-Spec’s architecture but not a contribution of this work, as the hybrid backbone is independent of, and can be paired with, any specific mechanism. We leave evaluating other causal-correction mechanisms with the hybrid backbone as important future work. 

**Architecture configuration.** To ensure a fair comparison, we match H-Spec’s trainable and total parameter counts to the recommended 5-layer DFlash/DSpark settings (Chen et al., 2026; Cheng et al., 2026). We also match the dimensions of components present in both H-Spec and the baselines, including attention, MLP, and the DSpark Markov head. Because each H-Spec layer additionally contains a Mamba module, we use a shallower four-layer drafter: three full Mamba-attention-MLP layers and one partial Mamba-MLP layer. Retaining Mamba rather than attention in the partial layer keeps H-Spec closest to the baseline parameter budget. We detail the remaining H-Spec configurations and dimension settings in Appendix §B.1. 

## 4. Evaluation

**Models and benchmarks.** We conduct experiments on Llama3.1-8B-IT (Grattafiori et al., 2024) and Qwen3 4B and 8B (Yang et al., 2025) target models, covering both general-purpose and reasoning LLM families. We evaluate 8 tasks covering diverse domains: math, QA, chat, RAG, summarization, translation, code, and tool calling. The first 6 tasks are adopted from Spec-Bench (Xia et al., 2024), while we add HumanEval (Chen et al., 2021) and BFCL (Patil et al., 2025) to broaden coding and tool-calling coverage. 

**Baselines and training configurations.** We compare H-Spec with parallel drafters: P-Eagle (Hui et al., 2026), DFlash (Chen et al., 2026), and DSpark (Cheng et al., 2026). Since the official baseline checkpoints use heterogeneous training recipes, we reproduce all baselines and H-Spec using Speculators (Red Hat, 2025), the speculative-decoding training framework for the vLLM ecosystem, under a unified training recipe for controlled comparison. We train all drafters for 5 epochs on 100k samples drawn from Magpie (Xu et al., 2025) and Ultrachat (Ding et al., 2023), with matched optimizer steps. For Qwen3 targets, we use reasoning-enabled responses generated by the target models for better drafter alignment. Appendix §B details remaining baseline and training settings. 

**Metrics.** We evaluate performance at both the single-request level and under serving load. For single-request, we report mean accepted length (MAL, denoted _𝜏_ ) and inter-token latency (ITL) speedup over no-speculative-decoding at batch size 1. Under serving load, we report throughput (output tokens per second) and KV cache utilization (%) across varying concurrency levels. 

**Additional settings.** Unless otherwise specified, we use the default sampling parameters per target model (temp=0.6/topP=0.9 for Llama3.1; temp=0.6/topP=0.95/topK=20 for Qwen3), and 7 drafted tokens per step. We report sensitivity on these settings in §4.4. We measure generation speed and KV cache utilization on one NVIDIA A100 80G GPU. 


Table 2 | **H-Spec improves accepted draft length and generation speed under batch size 1.** MAL ( _𝜏_ ) and speedup ( _Spd._ ) at batch size 1 over no-speculative-decoding. Max 4,096 tokens per response. H-Spec results are tinted; best values are bolded. Statistical uncertainty reported in <u>§C.1.</u> 

| | **Math** | | **QA** | | **Chat** | | **RAG** | | **Summ.** | | **Transl.** | | **Code** | | **Tool** | | **Avg.** | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|L-8B-IT|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|
|P-Eagle|3.08|_2.82_×|**2.73**|**_2.34_**×|2.59|_2.14_×|2.62|_2.02_×|2.44|_1.89_×|1.66|_1.35_×|3.62|_2.59_×|2.78|_2.12_×|2.69|_2.16_×|
|DFlash|2.99|_2.57_×|2.19|_1.65_×|2.69|_2.30_×|2.29|_1.83_×|2.11|_1.67_×|1.44|_1.20_×|3.46|_2.88_×|2.63|_2.09_×|2.47|_2.03_×|
|DSpark|3.27|_2.77_×|2.63|_2.32_×|**3.03**|_2.49_×|2.48|_1.95_×|2.27|_1.79_×|1.46|_1.20_×|3.82|_3.09_×|2.77|_2.23_×|2.72|_2.23_×|
|H-Spec|**4.24**|**_3.23_**×|2.40|_2.21_×|2.99|**_2.64_**×|**2.96**|**_2.31_**×|**2.77**|**_2.21_**×|**1.80**|**_1.43_**×|**4.29**|**_3.53_**×|**3.19**|**_2.54_**×|**3.08**|**_2.51_**×|
|Q-4B|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|
|P-Eagle|3.76|_2.77_×|2.84|_2.15_×|3.04|_2.18_×|2.92|_2.08_×|2.39|_1.74_×|2.69|_2.10_×|3.41|_2.37_×|2.87|_2.08_×|2.99|_2.18_×|
|DFlash|3.74|_2.93_×|2.67|_2.22_×|2.91|_2.31_×|2.68|_2.12_×|2.28|_1.80_×|2.43|_2.03_×|3.39|_2.52_×|2.80|_2.20_×|2.86|_2.26_×|
|DSpark|4.02|_3.04_×|2.90|_2.31_×|3.16|_2.43_×|2.92|_2.22_×|2.45|_1.87_×|2.58|_2.11_×|3.69|_2.70_×|2.99|_2.30_×|3.09|_2.37_×|
|H-Spec|**4.17**|**_3.19_**×|**3.04**|**_2.43_**×|**3.32**|**_2.58_**×|**3.12**|**_2.32_**×|**2.62**|**_2.01_**×|**2.74**|**_2.23_**×|**3.83**|**_2.82_**×|**3.09**|**_2.42_**×|**3.24**|**_2.50_**×|
|Q-8B|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|
|P-Eagle|3.74|_2.91_×|2.65|_2.19_×|2.98|_2.33_×|2.83|_2.16_×|2.36|_1.88_×|2.63|_2.14_×|3.36|_2.56_×|2.83|_2.22_×|2.92|_2.30_×|
|DFlash|3.68|_2.97_×|2.58|_2.17_×|2.85|_2.35_×|2.58|_2.11_×|2.22|_1.82_×|2.31|_1.99_×|3.29|_2.60_×|2.68|_2.21_×|2.77|_2.28_×|
|DSpark|3.91|_3.17_×|2.69|_2.27_×|3.11|_2.52_×|2.74|_2.21_×|2.34|_1.89_×|2.42|_2.03_×|3.57|_2.81_×|2.84|_2.32_×|2.95|_2.40_×|
|H-Spec|**4.13**|**_3.36_**×|**2.97**|**_2.44_**×|**3.32**|**_2.69_**×|**3.03**|**_2.46_**×|**2.63**|**_2.12_**×|**2.74**|**_2.31_**×|**3.82**|**_3.00_**×|**3.06**|**_2.50_**×|**3.21**|**_2.61_**×|



### 4.1. Single-request accepted length and speedup

As shown in Table 2, H-Spec improves the average unweighted _𝜏_ across eight tasks by 13.3%, 5.0%, and 8.7%, and Spd. by 12.6%, 5.3%, and 8.7% over the best baseline for Llama, Qwen3 4B, and 8B targets, respectively. Paired bootstrap 95% CIs for all six comparisons sit above zero, indicating that H-Spec’s gains are statistically significant (Appendix §C.1). Notably, these gains are achieved while H-Spec requires _no_ drafter-side KV cache by design, whereas all baselines require it. 

**Extended evaluation tasks.** Appendix §D.1 evaluates the 9-task suite released by the DSpark authors. Across three target models, H-Spec improves average _𝜏_ by 3.8–12.5%, and Spd. by 4.3–13.1% over the best baseline. Importantly, H-Spec leads in both _𝜏_ and Spd. on every task for all target models with statistical significance, demonstrating consistent cross-domain gains. 

### 4.2. Serving performance using vLLM

We evaluate H-Spec’s serving performance using vLLM (Kwon et al., 2023). Following DSpark’s evaluation, we use one workload for each of the math, coding, and chat domains: MATH (Hendrycks et al., 2021), LiveCodeBench (Jain et al., 2025), and Alpaca (Taori et al., 2023), sampling 1,000 requests from each. We issue requests at concurrency levels _𝐶_ ∈{8, 16, 32, 64, 128} and report closed-loop throughput and average KV cache utilization during serving. 

H-Spec achieves the highest throughput and lowest KV cache utilization at every evaluated concurrency level (Figure 6). Relative to the strongest baseline, peak throughput improves by 13.0–17.3%, 5.1–7.4%, and 7.6–9.7% across the three targets; average KV cache utilization is reduced by 4.3–24.6% relative to the most memory-efficient baseline across all settings. H-Spec’s throughput advantage generally grows with concurrency. For example, on Qwen3-8B, the margin over the best baseline increases by 1.13–1.58× across three tasks from _𝐶_ = 8 to 128, consistent with the observation that baseline KV injection overhead scales with concurrency, which H-Spec avoids. 

**Preliminary comparison with DFlash-2.** Appendix §D.2 compares H-Spec against our DFlash-2 implementation following the authors’ workflow (Inco AI, 2026), as no official training pipeline is available. On Qwen3-8B, H-Spec achieves higher throughput and lower KV-cache utilization across all tasks and concurrency levels. Since DFlash-2 retains DFlash’s block diffusion backbone, its drafter-side KV injection overhead still grows with concurrency (Figure 3). 





Figure 6 | **H-Spec leads in throughput while maintaining the lowest KV cache utilization across concurrency levels.** Throughput and the average KV cache utilization during serving, under C=8–128 concurrent requests. Within a curve, markers from left to right correspond to increasing concurrency. Results are averaged from 3 repeats and error bars show standard deviation (st.d.). 




Figure 7 | **Ablation studies.** 7a: Hybrid context injection improves _𝜏_ over either context source alone under a fixed drafter architecture. 7b: The Mamba-attention architecture improves _𝜏_ over either component alone under roughly matched parameter counts. Error bars are 95% bootstrap CIs. 

### 4.3. Ablation studies

All ablation variants are trained from scratch using the same training recipe as the full H-Spec. For the remaining analyses in the paper, we report unweighted average _𝜏_ and Spd. from the eight tasks used in Table 2, with per-task results omitted for brevity. 

**Target-context source ablation.** We validate our central hypothesis: the last-token hidden states and the KVs of the target model provide complementary context for drafting. We therefore keep the H-Spec architecture unchanged and ablate one context source at a time. In the _Last-token-hidden-only_ variant, attention is restricted to masked block positions, removing target KVs from the prefix context; in the _KV-reuse-only_ variant, the Mamba states are initialized with zeros, and weights for cross-layer fusion and projection of the last-token hidden states are removed as no longer needed. 

Figure 7a shows that using either target-context source alone reduces draft quality compared to full hybrid context injection. With the drafter architecture fixed, using only last-token hidden states or target KVs reduces average _𝜏_ by 24.1–30.5% and 7.1–11.7%, respectively, across the three target models. These results confirm that the two context sources are complementary, not interchangeable. 


**Drafter architecture ablation.** The study above ablates input context only. Here, we also change the drafter architecture: _Mamba-only_ and _Attention-only_ with only Mamba-MLP and attention-MLP layers, respectively; _Hybrid_ combines Mamba and attention. The first two have five layers to roughly match H-Spec in total parameter count, with at most 5.2% deviation across target models; detailed configurations are provided in Appendix §B.4. Figure 7b shows that the hybrid backbone improves _𝜏_ over Mamba-only by 28.9–45.1% and over attention-only by 13.3–15.3% under roughly matched parameter counts, showing that the combined architecture improves over either module alone. 

**Drafter runtime scaling.** Throughput depends on both MAL and drafter runtimes. To isolate the effects, we compare the runtime of the hybrid Mamba-attention and block diffusion backbones from the Qwen3-8B drafters under a controlled setting: synthetic requests with 16 input and 2,048 output tokens, and all drafts accepted per step. Figure 8 reports the hybrid backbone’s relative speedup in forward-pass time (positive = hybrid faster), averaged over decoding steps across concurrency levels _𝐶_ (8a), and across input lengths (binned by 256 tokens) at fixed _𝐶_ = 128 (8b). 

At low concurrency ( _𝐶<_ 32), the hybrid backbone drafts more slowly than the block diffusion backbone, suggesting a deeper computational graph at matched parameter counts. However, it scales more favorably as _𝐶_ increases by avoiding KV injection overhead. As input length increases, the hybrid backbone drafts more slowly initially but becomes faster beyond roughly 512 tokens. Mamba runtime is O(1) per step in input length, while attention runtime is O( _𝑁_ ); fewer attention modules hence improve scaling to longer inputs. Overall, the hybrid backbone shows better runtime scaling for high-concurrency and long-context deployment. 




Figure 8 | **Hybrid vs. block diffusion runtime scaling.** Forward-pass speedup of the hybrid over the block-diffusion backbone across (a) concurrency and (b) input length at fixed _𝐶_ = 128. Results are averaged from 5 waves per concurrency level and error bars show st.d. across waves.

(b) Input tokens

### 4.4. Sensitivity analyses

**Sensitivity to sampling parameters.** We validate that H-Spec’s lead in _𝜏_ persists under extended sampling parameter configurations beyond the defaults used in Table 2. As shown in Table 3, under greedy sampling (temp=0, topP/topK disabled), H-Spec improves _𝜏_ over the best baseline by 4.8–12.0% across three targets. Under untruncated sampling (temp=1, topP=1, topK disabled), where all drafters decline, H-Spec still leads in _𝜏_ by 4.7–8.4%. 

Table 3 | **Sensitivity to sampling parameters.** MAL under greedy/untruncated sampling. Statistical uncertainty reported in §C.2. 

| | **Llama3.1-8B-IT** | | **Qwen3-4B** | | **Qwen3-8B** | |
|---|---|---|---|---|---|---|
|**Method**|Greedy|Untrunc.|Greedy|Untrunc.|Greedy|Untrunc.|
|P-Eagle|2.93|1.99|3.22|2.75|3.09|2.72|
|DFlash|2.57|2.02|3.09|2.66|2.91|2.57|
|DSpark|2.86|2.04|3.33|2.83|3.15|2.73|
|H-Spec|**3.28**|**2.20**|**3.49**|**2.97**|**3.42**|**2.96**|



We report results for the Qwen3-8B target model in the remaining analyses; results for the other target models are in Appendix §D.3. 

**Sensitivity to draft length.** We vary the inference-time draft length over _𝑘_ ∈{3, 5, 7} while using the same drafters trained with _𝑘_ = 7. As shown in Table 4, H-Spec remains the best-performing drafter across all tested _𝑘_ values. Across _𝑘_ = 3/5/7, H-Spec’s _𝜏_ margin over the best baseline is 4.3/5.8/8.7%, and the speedup margin is 5.3/6.0/8.7%, respectively. Speedup follows the same overall trend, showing that H-Spec is robust to inference-time draft-length changes and generally gains a larger advantage at longer draft lengths. 


Table 4 | **Sensitivity to draft length.** MAL ( _𝜏_ ) and speedup for draft length _𝑘_ ∈{3, 5, 7}. Statistical uncertainty reported in §C.3. 

| | $k=3$ | | $k=5$ | | $k=7$ | |
|---|---|---|---|---|---|---|
|**Method**|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|
|P-Eagle|2.57|_2.05_×|2.84|_2.26_×|2.92|_2.30_×|
|DFlash|2.46|_1.99_×|2.68|_2.17_×|2.77|_2.28_×|
|DSpark|2.57|_2.07_×|2.90|_2.32_×|2.95|_2.40_×|
|H-Spec|**2.68**|**_2.17_**×|**3.07**|**_2.46_**×|**3.21**|**_2.61_**×|





Figure 9 | Sensitivity to context length. MAL ( _𝜏_ ) across context lengths on _cite_ and _longQA_ tasks. Statistical uncertainty reported in §C.4.

**Sensitivity to context length.** Previous work shows draft quality can degrade on longer contexts (Eldenk et al., 2026). We therefore validate H-Spec’s robustness on two tasks from _HELMET_ (Yen et al., 2025): _cite_ and _longQA_ , which support evaluation across multiple context-length bins. As Figure 9 shows, H-Spec’s _𝜏_ margin over the best baseline remains 6.8–9.2% across both tasks and all context lengths. From 1K to 32K, the margin changes only from +7.5 to +7.2% on _cite_ and remains +7.8% on _longQA_ , showing H-Spec’s advantage is sustained as context length increases. 

**Transferability to finetuned targets.** We serve drafters unchanged on targets finetuned from their training target, reported in Appendix §D.4. Overall, H-Spec retains the best _𝜏_ and Spd. under target-model weight and/or chat template shifts, demonstrating zero-shot transferability without retraining. 

## 5. Related work, Limitations, Conclusion and Future Work

**Related work.** Earlier drafters such as the Eagle series (Li et al., 2024a,b, 2025) and ReDrafter (Cheng et al., 2024) predict tokens autoregressively. P-Eagle (Hui et al., 2026) extends Eagle to parallel drafting by predicting multiple future positions from a shared learnable hidden state. DFlash (Chen et al., 2026) instead uses a block-diffusion drafter, conditioning on target-model hidden states by projecting them into a separate drafter-side KV cache. Subsequent drafters such as Domino (Huang et al., 2026), DSpark (Cheng et al., 2026), DBlast (Karimi et al., 2026), and DFlash-2 (Inco AI, 2026) retain the block-diffusion structure but improve inter-token dependencies through different auxiliary components. H-Spec instead deviates from the conventional block-diffusion architecture by introducing hybrid target-context injection through a Mamba-attention architecture, eliminating the separate drafter-side KV cache. 

An orthogonal direction augments the target model to predict multiple future tokens without a separate drafter, such as Medusa (Cai et al., 2024), MTP (Gloeckle et al., 2024), and Orthrus (Nguyen et al., 2026). H-Spec instead follows the standard speculative-decoding setup that leaves the target model entirely unchanged. 

**Limitations.** H-Spec requires its drafter-side K and V dimensions to match the target model’s to reuse target KVs as-is, introducing an additional architectural constraint compared to hidden-state-based KV injection. The hybrid backbone drafts more slowly at lower concurrency or shorter input lengths, reflecting a deeper computational graph at matched parameter counts; at higher concurrency or longer inputs, this trend reverses as the hybrid architecture scales more favorably (Figure 8). 

**Conclusion and future work.** In this work, we identify the drafter-side KV cache as an avoidable bottleneck in existing block diffusion drafters. We eliminate it with a novel hybrid target-context injection mechanism that combines last-token target hidden states with in-place target-KV reuse. Building on this mechanism, we propose H-Spec, a parallel drafter that improves both single-request performance and concurrent-serving efficiency. More broadly, our results highlight system efficiency under concurrent serving as an important consideration in drafter architecture design. Future work will explore alternative target-layer selection strategies, partial target-KV head reuse to reduce drafter attention overhead, and additional causal correction schemes for the hybrid backbone. 


## References

- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. Medusa: Simple llm inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning_ , ICML’24. JMLR.org, 2024. 

- Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block Diffusion for Flash Speculative Decoding. In _Proceedings of the International Conference on Machine Learning (ICML)_ , 2026. 

- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code, 2021. URL `https://arxiv.org/abs/2107.03374` . 

- Xin Cheng, Xingkai Yu, Chenze Shao, Jiashi Li, Yunfan Xiong, Yi Qian, Jiaqi Zhu, Shirong Ma, Xiaokang Zhang, Jiasheng Ye, Qinyu Chen, Chengqi Deng, Jiping Yu, Damai Dai, Zhengyan Zhang, Yixuan Wei, Yixuan Tan, Wenkai Yang, Runxin Xu, Yu Wu, Zhean Xu, Xuanyu Wang, Muyang Chen, Rui Tian, Xiao Bi, Zhewen Hao, Shaoyuan Chen, Huanqi Cao, Wentao Zhang, Anyi Xu, Huishuai Zhang, Dongyan Zhao, and Wenfeng Liang. Dspark: Confidence-scheduled speculative decoding with semiautoregressive generation, 2026. URL `https://arxiv.org/abs/2607.05147` . 

- Yunfei Cheng, Aonan Zhang, Xuanyu Zhang, Chong Wang, and Yi Wang. Recurrent drafter for fast speculative decoding in large language models, 2024. URL `https://arxiv.org/abs/2403.09919` . 

- Tri Dao and Albert Gu. Transformers are ssms: generalized models and efficient algorithms through structured state space duality. In _Proceedings of the 41st International Conference on Machine Learning_ , ICML’24. JMLR.org, 2024. 

- Ning Ding, Yulin Chen, Bokai Xu, Yujia Qin, Shengding Hu, Zhiyuan Liu, Maosong Sun, and Bowen Zhou. Enhancing chat language models by scaling high-quality instructional conversations. In Houda Bouamor, Juan Pino, and Kalika Bali (eds.), _Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing_ , pp. 3029–3051, Singapore, December 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.emnlp-main.183. URL `https://aclanthology.org/2023.emnlp-main.183/` . 

- Do˘gaç Eldenk, Payal Mohapatra, Yigitcan Comlek, Kaan Oktay, Hongyang Zhang, and Stephen Xia. Attention drift: What autoregressive speculative decoding models learn, 2026. URL `https://arxiv.org/abs/2605.09992` . 

- Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. Better & faster large language models via multi-token prediction. In _Proceedings of the 41st International Conference on Machine Learning_ , ICML’24. JMLR.org, 2024. 

- Raghavv Goel, Sudhanshu Agrawal, Mukul Gagrani, Junyoung Park, Yifan Zao, He Zhang, Tian Liu, Yiping Yang, Xin Yuan, Jiuyan Lu, Chris Lott, and Mingu Lee. Vocabtrim: Vocabulary pruning for efficient speculative decoding in llms, 2025. URL `https://arxiv.org/abs/2506.22694` . 

- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, Amy Yang, Angela Fan, Anirudh Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, Archie Sravankumar, Artem Korenev, Arthur Hinsvark, Arun Rao, Aston Zhang, Aurelien Rodriguez, Austen Gregerson, Ava Spataru, Baptiste Roziere, Bethany Biron, Binh Tang, Bobbie Chern, Charlotte Caucheteux, Chaya Nayak, Chloe Bi, Chris Marra, Chris McConnell, Christian Keller, Christophe Touret, Chunyang Wu, Corinne 
Wong, Cristian Canton Ferrer, Cyrus Nikolaidis, Damien Allonsius, Daniel Song, Danielle Pintz, Danny Livshits, Danny Wyatt, David Esiobu, Dhruv Choudhary, Dhruv Mahajan, Diego Garcia-Olano, Diego Perino, Dieuwke Hupkes, Egor Lakomkin, Ehab AlBadawy, Elina Lobanova, Emily Dinan, Eric Michael Smith, Filip Radenovic, Francisco Guzmán, Frank Zhang, Gabriel Synnaeve, Gabrielle Lee, Georgia Lewis Anderson, Govind Thattai, Graeme Nail, Gregoire Mialon, Guan Pang, Guillem Cucurell, Hailey Nguyen, Hannah Korevaar, Hu Xu, Hugo Touvron, Iliyan Zarov, Imanol Arrieta Ibarra, Isabel Kloumann, Ishan Misra, Ivan Evtimov, Jack Zhang, Jade Copet, Jaewon Lee, Jan Geffert, Jana Vranes, Jason Park, Jay Mahadeokar, Jeet Shah, Jelmer van der Linde, Jennifer Billock, Jenny Hong, Jenya Lee, Jeremy Fu, Jianfeng Chi, Jianyu Huang, Jiawen Liu, Jie Wang, Jiecao Yu, Joanna Bitton, Joe Spisak, Jongsoo Park, Joseph Rocca, Joshua Johnstun, Joshua Saxe, Junteng Jia, Kalyan Vasuden Alwala, Karthik Prasad, Kartikeya Upasani, Kate Plawiak, Ke Li, Kenneth Heafield, Kevin Stone, Khalid El-Arini, Krithika Iyer, Kshitiz Malik, Kuenley Chiu, Kunal Bhalla, Kushal Lakhotia, Lauren Rantala-Yeary, Laurens van der Maaten, Lawrence Chen, Liang Tan, Liz Jenkins, Louis Martin, Lovish Madaan, Lubo Malo, Lukas Blecher, Lukas Landzaat, Luke de Oliveira, Madeline Muzzi, Mahesh Pasupuleti, Mannat Singh, Manohar Paluri, Marcin Kardas, Maria Tsimpoukelli, Mathew Oldham, Mathieu Rita, Maya Pavlova, Melanie Kambadur, Mike Lewis, Min Si, Mitesh Kumar Singh, Mona Hassan, Naman Goyal, Narjes Torabi, Nikolay Bashlykov, Nikolay Bogoychev, Niladri Chatterji, Ning Zhang, Olivier Duchenne, Onur Çelebi, Patrick Alrassy, Pengchuan Zhang, Pengwei Li, Petar Vasic, Peter Weng, Prajjwal Bhargava, Pratik Dubal, Praveen Krishnan, Punit Singh Koura, Puxin Xu, Qing He, Qingxiao Dong, Ragavan Srinivasan, Raj Ganapathy, Ramon Calderer, Ricardo Silveira Cabral, Robert Stojnic, Roberta Raileanu, Rohan Maheswari, Rohit Girdhar, Rohit Patel, Romain Sauvestre, Ronnie Polidoro, Roshan Sumbaly, Ross Taylor, Ruan Silva, Rui Hou, Rui Wang, Saghar Hosseini, Sahana Chennabasappa, Sanjay Singh, Sean Bell, Seohyun Sonia Kim, Sergey Edunov, Shaoliang Nie, Sharan Narang, Sharath Raparthy, Sheng Shen, Shengye Wan, Shruti Bhosale, Shun Zhang, Simon Vandenhende, Soumya Batra, Spencer Whitman, Sten Sootla, Stephane Collot, Suchin Gururangan, Sydney Borodinsky, Tamar Herman, Tara Fowler, Tarek Sheasha, Thomas Georgiou, Thomas Scialom, Tobias Speckbacher, Todor Mihaylov, Tong Xiao, Ujjwal Karn, Vedanuj Goswami, Vibhor Gupta, Vignesh Ramanathan, Viktor Kerkez, Vincent Gonguet, Virginie Do, Vish Vogeti, Vítor Albiero, Vladan Petrovic, Weiwei Chu, Wenhan Xiong, Wenyin Fu, Whitney Meers, Xavier Martinet, Xiaodong Wang, Xiaofang Wang, Xiaoqing Ellen Tan, Xide Xia, Xinfeng Xie, Xuchao Jia, Xuewei Wang, Yaelle Goldschlag, Yashesh Gaur, Yasmine Babaei, Yi Wen, Yiwen Song, Yuchen Zhang, Yue Li, Yuning Mao, Zacharie Delpierre Coudert, Zheng Yan, Zhengxing Chen, Zoe Papakipos, Aaditya Singh, Aayushi Srivastava, Abha Jain, Adam Kelsey, Adam Shajnfeld, Adithya Gangidi, Adolfo Victoria, Ahuva Goldstand, Ajay Menon, Ajay Sharma, Alex Boesenberg, Alexei Baevski, Allie Feinstein, Amanda Kallet, Amit Sangani, Amos Teo, Anam Yunus, Andrei Lupu, Andres Alvarado, Andrew Caples, Andrew Gu, Andrew Ho, Andrew Poulton, Andrew Ryan, Ankit Ramchandani, Annie Dong, Annie Franco, Anuj Goyal, Aparajita Saraf, Arkabandhu Chowdhury, Ashley Gabriel, Ashwin Bharambe, Assaf Eisenman, Azadeh Yazdan, Beau James, Ben Maurer, Benjamin Leonhardi, Bernie Huang, Beth Loyd, Beto De Paola, Bhargavi Paranjape, Bing Liu, Bo Wu, Boyu Ni, Braden Hancock, Bram Wasti, Brandon Spence, Brani Stojkovic, Brian Gamido, Britt Montalvo, Carl Parker, Carly Burton, Catalina Mejia, Ce Liu, Changhan Wang, Changkyu Kim, Chao Zhou, Chester Hu, Ching-Hsiang Chu, Chris Cai, Chris Tindal, Christoph Feichtenhofer, Cynthia Gao, Damon Civin, Dana Beaty, Daniel Kreymer, Daniel Li, David Adkins, David Xu, Davide Testuggine, Delia David, Devi Parikh, Diana Liskovich, Didem Foss, Dingkang Wang, Duc Le, Dustin Holland, Edward Dowling, Eissa Jamil, Elaine Montgomery, Eleonora Presani, Emily Hahn, Emily Wood, Eric-Tuan Le, Erik Brinkman, Esteban Arcaute, Evan Dunbar, Evan Smothers, Fei Sun, Felix Kreuk, Feng Tian, Filippos Kokkinos, Firat Ozgenel, Francesco Caggioni, Frank Kanayet, Frank Seide, Gabriela Medina Florez, Gabriella Schwarz, Gada Badeer, Georgia Swee, Gil Halpern, Grant Herman, Grigory Sizov, Guangyi, Zhang, Guna Lakshminarayanan, Hakan Inan, Hamid Shojanazeri, Han Zou, Hannah Wang, Hanwen Zha, Haroun Habeeb, Harrison Rudolph, Helen Suk, Henry Aspegren, Hunter Goldman, Hongyuan Zhan, Ibrahim Damlaj, Igor Molybog, Igor Tufanov, Ilias Leontiadis, Irina-Elena Veliche, Itai Gat, Jake Weissman, James Geboski, James Kohli, Janice Lam, Japhet Asher, Jean-Baptiste Gaya, Jeff Marcus, Jeff Tang, Jennifer Chan, Jenny Zhen, Jeremy Reizenstein, Jeremy Teboul, Jessica Zhong, Jian Jin, Jingyi Yang, Joe Cummings, Jon Carvill, Jon Shepard, Jonathan McPhie, Jonathan Torres, Josh Ginsburg, Junjie Wang, Kai Wu, Kam Hou U, Karan Saxena, Kartikay Khandelwal, Katayoun Zand, Kathy Matosich, Kaushik Veeraraghavan, Kelly Michelena, Keqian Li, Kiran Jagadeesh, Kun Huang, Kunal Chawla, Kyle Huang, 
Lailin Chen, Lakshya Garg, Lavender A, Leandro Silva, Lee Bell, Lei Zhang, Liangpeng Guo, Licheng Yu, Liron Moshkovich, Luca Wehrstedt, Madian Khabsa, Manav Avalani, Manish Bhatt, Martynas Mankus, Matan Hasson, Matthew Lennie, Matthias Reso, Maxim Groshev, Maxim Naumov, Maya Lathi, Meghan Keneally, Miao Liu, Michael L. Seltzer, Michal Valko, Michelle Restrepo, Mihir Patel, Mik Vyatskov, Mikayel Samvelyan, Mike Clark, Mike Macey, Mike Wang, Miquel Jubert Hermoso, Mo Metanat, Mohammad Rastegari, Munish Bansal, Nandhini Santhanam, Natascha Parks, Natasha White, Navyata Bawa, Nayan Singhal, Nick Egebo, Nicolas Usunier, Nikhil Mehta, Nikolay Pavlovich Laptev, Ning Dong, Norman Cheng, Oleg Chernoguz, Olivia Hart, Omkar Salpekar, Ozlem Kalinli, Parkin Kent, Parth Parekh, Paul Saab, Pavan Balaji, Pedro Rittner, Philip Bontrager, Pierre Roux, Piotr Dollar, Polina Zvyagina, Prashant Ratanchandani, Pritish Yuvraj, Qian Liang, Rachad Alao, Rachel Rodriguez, Rafi Ayub, Raghotham Murthy, Raghu Nayani, Rahul Mitra, Rangaprabhu Parthasarathy, Raymond Li, Rebekkah Hogan, Robin Battey, Rocky Wang, Russ Howes, Ruty Rinott, Sachin Mehta, Sachin Siby, Sai Jayesh Bondu, Samyak Datta, Sara Chugh, Sara Hunt, Sargun Dhillon, Sasha Sidorov, Satadru Pan, Saurabh Mahajan, Saurabh Verma, Seiji Yamamoto, Sharadh Ramaswamy, Shaun Lindsay, Shaun Lindsay, Sheng Feng, Shenghao Lin, Shengxin Cindy Zha, Shishir Patil, Shiva Shankar, Shuqiang Zhang, Shuqiang Zhang, Sinong Wang, Sneha Agarwal, Soji Sajuyigbe, Soumith Chintala, Stephanie Max, Stephen Chen, Steve Kehoe, Steve Satterfield, Sudarshan Govindaprasad, Sumit Gupta, Summer Deng, Sungmin Cho, Sunny Virk, Suraj Subramanian, Sy Choudhury, Sydney Goldman, Tal Remez, Tamar Glaser, Tamara Best, Thilo Koehler, Thomas Robinson, Tianhe Li, Tianjun Zhang, Tim Matthews, Timothy Chou, Tzook Shaked, Varun Vontimitta, Victoria Ajayi, Victoria Montanez, Vijai Mohan, Vinay Satish Kumar, Vishal Mangla, Vlad Ionescu, Vlad Poenaru, Vlad Tiberiu Mihailescu, Vladimir Ivanov, Wei Li, Wenchen Wang, Wenwen Jiang, Wes Bouaziz, Will Constable, Xiaocheng Tang, Xiaojian Wu, Xiaolan Wang, Xilun Wu, Xinbo Gao, Yaniv Kleinman, Yanjun Chen, Ye Hu, Ye Jia, Ye Qi, Yenda Li, Yilin Zhang, Ying Zhang, Yossi Adi, Youngjin Nam, Yu, Wang, Yu Zhao, Yuchen Hao, Yundi Qian, Yunlu Li, Yuzi He, Zach Rait, Zachary DeVito, Zef Rosnbrick, Zhaoduo Wen, Zhenyu Yang, Zhiwei Zhao, and Zhiyu Ma. The llama 3 herd of models, 2024. URL `https://arxiv.org/abs/2407.21783` . 

- Albert Gu and Tri Dao. Mamba: Linear-time sequence modeling with selective state spaces. In _First Conference on Language Modeling_ , 2024. URL `https://openreview.net/forum?id=tEYskw1VY2` . 

- Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. _NeurIPS_ , 2021. 

- Jianuo Huang, Yaojie Zhang, Qituan Zhang, Hao Lin, Hanlin Xu, and Linfeng Zhang. Domino: Decoupling causal modeling from autoregressive drafting in speculative decoding, 2026. URL `https://arxiv.org/abs/2605.29707` . 

- Mude Hui, Xin Huang, Jaime Campos Salas, Yue Sun, Nathan Pemberton, Xiang Song, Ashish Khetan, and George Karypis. P-eagle: Parallel-drafting eagle with scalable training, 2026. URL `https://arxiv.org/abs/2602.01469` . 

- Inco AI. DFlash 2: Keep Drafting Parallel, August 2026. URL `https://inco.ai/blog/dflash2/` . 

- Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando SolarLezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. In _The Thirteenth International Conference on Learning Representations_ , 2025. URL `https://openreview.net/forum?id=chfJJYC3iL` . 

- Amirmohammad Karimi, Chao Gao, and Negar Hassanpour. Dblast: Dependent block drafting for stochastic speculative decoding, 2026. URL `https://arxiv.org/abs/2608.05448` . 

- Sungkyun Kim, Jaemin Kim, Dogyeong Yun, Jiho Shin, Junyeol Lee, and Jiwon Seo. Speculative verification: Exploiting information gain for speculative decoding. In Maria Liakata, Viviane P. Moreira, Jiajun Zhang, and David Jurgens (eds.), _Findings of the Association for Computational Linguistics: ACL 2026_ , pp. 36290–36307, San Diego, California, United States, July 2026. Association for Computational Linguistics. ISBN 979-8-89176-395-1. doi: 10.18653/v1/2026.findings-acl.1809. URL `https://aclanthology.org/2026.findings-acl.1809/` . 


- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles_ , 2023. 

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_ , ICML’23. JMLR.org, 2023. 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. Eagle: speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning_ , ICML’24. JMLR.org, 2024a. 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_ , pp. 7421–7432, Miami, Florida, USA, November 2024b. Association for Computational Linguistics. doi: 10.18653/v1/2024.emnlp-main.422. URL `https://aclanthology.org/2024.emnlp-main.422/` . 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _The Thirty-ninth Annual Conference on Neural Information Processing Systems_ , 2025. URL `https://openreview.net/forum?id=4exx1hUffq` . 

- Tianyu Liu, Yuhao Shen, Rui Cen, Junhan Shi, Jiebin Zhang, Guangshuo Qin, Hong Liu, Song Liu, Guanghua Yu, and Jianchen Zhu. D-cut: Adaptive verification depth pruning for batched speculative decoding, 2026. URL `https://arxiv.org/abs/2607.14647` . 

- Chien Van Nguyen, Chaitra Hegde, Van Cuong Pham, Ryan A. Rossi, Franck Dernoncourt, and Thien Huu Nguyen. Orthrus: Memory-efficient parallel token generation via dual-view diffusion, 2026. URL `https://arxiv.org/abs/2605.12825` . 

- Shishir G Patil, Huanzhi Mao, Fanjia Yan, Charlie Cheng-Jie Ji, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez. The berkeley function calling leaderboard (BFCL): From tool use to agentic evaluation of large language models. In _Forty-second International Conference on Machine Learning_ , 2025. URL `https://openreview.net/forum?id=2GmDdhBdDk` . 

- Red Hat. Speculators: A unified library for speculative decoding algorithms in llm serving. `https://github.com/vllm-project/speculators` , 2025. 

- Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen, Vashisth Tiwari, Ruihang Lai, Jinyuan Shi, Ian Yen, Avner May, Tianqi Chen, and Beidi Chen. Magicdec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. In Y. Yue, A. Garg, N. Peng, F. Sha, and R. Yu (eds.), _International Conference on Learning Representations_ , volume 2025, pp. 6835–6850, 2025. URL `https://proceedings.iclr.cc/paper_files/paper/2025/file/13f972adf12bdf886583d48cd528002f-Paper-Conference.pdf` . 

- Alexander Samarin, Sergei Krutikov, Anton Shevtsov, Sergei Skvortsov, Filipp Fisin, and Alexander Golubev. LK losses: Direct acceptance rate optimization for speculative decoding. In _Forty-third International Conference on Machine Learning_ , 2026. URL `https://openreview.net/forum?id=ZqnVidXtxV` . 

- Mohammad Samragh, Arnav Kundu, David Harrison, Kumari Nishu, Devang Naik, Minsik Cho, and Mehrdad Farajtabar. Your llm knows the future: Uncovering its multi-token prediction potential, 2025. URL `https://arxiv.org/abs/2507.11851` . 

- Rohan Taori, Ishaan Gulrajani, Tianyi Zhang, Yann Dubois, Xuechen Li, Carlos Guestrin, Percy Liang, and Tatsunori B. Hashimoto. Stanford alpaca: An instruction-following llama model. `https://github.com/tatsu-lab/stanford_alpaca` , 2023. 


- Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), _Findings of the Association for Computational Linguistics: ACL 2024_ , pp. 7655–7671, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.findings-acl.456. URL `https://aclanthology.org/2024.findings-acl.456/` . 

- Zhangchen Xu, Fengqing Jiang, Luyao Niu, Yuntian Deng, Radha Poovendran, Yejin Choi, and Bill Yuchen Lin. Magpie: Alignment data synthesis from scratch by prompting aligned LLMs with nothing. In _The Thirteenth International Conference on Learning Representations_ , 2025. URL `https://openreview.net/forum?id=Pnk7vMbznK` . 

- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report, 2025. URL `https://arxiv.org/abs/2505.09388` . 

- Howard Yen, Tianyu Gao, Minmin Hou, Ke Ding, Daniel Fleischer, Peter Izsak, Moshe Wasserblat, and Danqi Chen. Helmet: How to evaluate long-context language models effectively and thoroughly. In _International Conference on Learning Representations (ICLR)_ , 2025. 

- Weilin Zhao, Tengyu Pan, Xu Han, Yudi Zhang, Ao Sun, Yuxiang Huang, Kaihuo Zhang, Weilun Zhao, Yuxuan Li, Jie Zhou, Hao Zhou, Jianyong Wang, Zhiyuan Liu, and Maosong Sun. FR-spec: Accelerating large-vocabulary language models via frequency-ranked speculative sampling. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar (eds.), _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_ , pp. 3909–3921, Vienna, Austria, July 2025. Association for Computational Linguistics. ISBN 979-8-89176-251-0. doi: 10.18653/v1/2025.acl-long.198. URL `https://aclanthology.org/2025.acl-long.198/` . 


## Appendix Table of Contents

| Section | Title | Page |
|---|---|---|
| A | Extended background on speculative decoding | 16 |
| B | Experimental settings | 16 |
| B.1 | H-Spec architecture configuration | 16 |
| B.2 | Baseline configuration | 17 |
| B.3 | Training recipe | 18 |
| B.4 | Settings for drafter architecture ablation | 18 |
| C | Statistical uncertainty analysis in evaluation results | 19 |
| C.1 | Single-request MAL and speedup | 19 |
| C.2 | Sensitivity to sampling parameters | 19 |
| C.3 | Sensitivity to inference-time draft length | 19 |
| C.4 | Sensitivity to context length | 20 |
| D | Extended evaluation | 20 |
| D.1 | Single-request evaluation on DeepSpec tasks | 20 |
| D.2 | Preliminary comparison with DFlash-2 | 20 |
| D.3 | Extended sensitivity analysis | 21 |
| D.4 | Zero-shot transfer to finetuned target models | 22 |



## A. Extended background on speculative decoding

**Definition.** Speculative decoding (Leviathan et al., 2023) losslessly accelerates the inference of a target LLM M _𝑇_ with a smaller draft model M _𝐷_ . In each decoding iteration, given an input sequence _𝐿_ , M _𝐷_ generates _𝑘_ draft tokens _𝑡_ 1 _. . . 𝑡𝑘_ with probabilities _𝑃𝐷_ ( _𝑡𝑖_ | _𝐿_ , _𝑡_ 1 _. . . 𝑡𝑖_ −1). M _𝑇_ then performs verification with a single forward pass over the concatenated sequence _𝐿_ , _𝑡_ 1 _. . . 𝑡𝑘_ , obtaining _𝑃𝑇_ ( _𝑡𝑖_ | _𝐿_ , _𝑡_ 1 _. . . 𝑡𝑖_ −1) for 1 ≤ _𝑖_ ≤ _𝑘_ + 1. 

A draft token _𝑡𝑖_ is accepted if all preceding drafts are accepted and 



$$\min\left(1, \frac{P_T(t_i \mid L, t_1 \ldots t_{i-1})}{P_D(t_i \mid L, t_1 \ldots t_{i-1})}\right) \geq \alpha$$

where $\alpha \sim U(0, 1)$ and $1 \le i \le k$.

**Target-generated “bonus” token.** Each verification produces one target-generated “bonus” token in addition to accepted drafts. If _𝑡𝑖_ is the first rejected draft, all subsequent drafts are rejected, and _𝑡𝑖_ is replaced by sampling from the corrected target distribution conditioned on _𝐿_ , _𝑡_ 1 _. . . 𝑡𝑖_ −1. If all _𝑘_ drafts are accepted, a bonus token _𝑡𝑘_ +1 is sampled with probability _𝑃𝑇_ ( _𝑡𝑘_ +1| _𝐿_ , _𝑡_ 1 _. . . 𝑡𝑘_ ). 

## B. Experimental settings

### B.1. H-Spec architecture configuration

This section details H-Spec’s architecture configuration. To ensure controlled comparisons, we match the attention, MLP, and, where applicable, Markov-head dimensions between H-Spec and DFlash/DSpark, while closely matching their total trainable parameter counts. This helps ensure performance differences reflect the drafter architecture rather than mismatched drafter capacity or configurations. 


**Number of drafter layers.** Available official DFlash and DSpark checkpoints for our evaluated targets use five drafter layers. We keep the attention and MLP dimensions matched to these baselines, but each H-Spec layer additionally contains a Mamba module. To keep the total parameter count closely matched, H-Spec therefore uses four layers: three full Mamba-attention-MLP layers and one partial Mamba-MLP layer. 

**Attention.** H-Spec matches the target model’s attention configuration, including the Q, K, and V dimensions and the numbers of attention and KV heads, so that target-model KVs can be reused directly. All available official DFlash and DSpark checkpoints for our evaluated targets also match these attention configurations to their respective target models. Thus, although the baselines are not constrained by target-KV reuse, H-Spec’s target-matching requirement does not introduce an additional attention-configuration difference. 

**MLP.** We set the MLP hidden dimension to match the target model, consistent with conventions in the official DFlash and DSpark checkpoints. 

**Mamba.** We use a Mamba head dimension of 64, with the state dimension, number of groups, and convolution kernel size set to 4, and the expansion factor set to 1. We vary the number of Mamba heads across target models to minimize the remaining parameter-count gap with the baselines: 44 and 48 heads for Qwen3 4B and 8B, respectively, and 56 heads for Llama3.1-8B-IT. This keeps the difference in trainable parameters within 2.9% compared to DSpark across all evaluated targets. We set _𝑟_ = 4,096 for Llama3.1/Qwen3-8B, and 2,560 for Qwen3-4B as the intermediate rank for cross-layer fusion (§3.3.1), corresponding to the target model’s hidden dimension. _𝑑𝑆_ , the flattened dimensionality of Mamba-2’s recurrent state, equals the product of the number of Mamba heads, the per-head dimension, and the state dimension; the projected state is reshaped to [n_heads, head_dim, d_state] before Mamba initialization. 

**Markov rank.** We use a Markov rank of 256 for causal correction, matching DSpark. 

**Target-layer mapping.** Existing block-diffusion drafters fuse and project hidden states from five evenly spaced target-model layers: layers 1, 8, 15, 22, and 30 for Llama3.1-8B-IT, and layers 1, 9, 17, 25, and 34 for Qwen3 4B and 8B. For a controlled comparison, H-Spec draws target context from the same layers. The last-token hidden states from all five layers are fused and projected into the Mamba initial states, while the three attention modules reuse the KV caches from the last three selected layers: 15, 22, and 30 for Llama3.1-8B-IT, and 17, 25, and 34 for Qwen3. This ensures that H-Spec’s advantage does not result from using different target-model layer representations. 

### B.2. Baseline configuration

We report and justify any non-trivial configuration settings during baseline reproduction. Overall, we standardize each configuration choice across methods based on released checkpoints or prior literature, aiming to control the comparison rather than optimize for any individual method. 

**Unified attention implementation.** Official baseline checkpoints use different attention implementations, such as Llama-style or Qwen3 attention. To ensure that comparisons reflect drafter architecture rather than attention implementation, we use Qwen3Attention for H-Spec and all reproduced baselines. This follows the official DFlash implementation, which uses Qwen3 attention in its drafters for both Qwen3 and non-Qwen3 target models. 

**Sliding-window attention (SWA).** We use SWA with a window size of 2,048 for H-Spec and all reproduced baselines. SWA is used in the official DSpark and DFlash-2 releases (Inco AI, 2026), and has also been shown to improve long-context stability for EAGLE-style architectures (Eldenk et al., 2026). We therefore standardize on SWA for controlled attention-window configuration. 

**Pruned drafter vocabulary.** All methods use the target model’s LM-head weights. Following prior work on vocabulary pruning (Zhao et al., 2025; Goel et al., 2025), we restrict drafter prediction to the 32,000 most frequent target-vocabulary tokens observed in the training corpus. This pruning uniformly reduces drafting latency for all methods while maintaining lossless generation. 

**Fixed-length verification.** We use fixed-length verification, where the target model verifies all drafted tokens in every iteration. Adaptive verification strategies, such as DSpark’s confidence-scheduled 
verification (Cheng et al., 2026), Speculative-Verification (Kim et al., 2026), or D-cut (Liu et al., 2026), operate at the verification stage and are orthogonal to the drafter architecture studied in this work. We therefore keep the verification procedure fixed across methods so that performance differences reflect the drafter itself rather than differences in verification policy. 

### B.3. Training recipe

We use a unified training recipe for H-Spec and all reproduced baseline methods, while retaining method-specific training mechanisms where applicable: 

**Training corpus.** We use 100K samples randomly drawn from Magpie (Xu et al., 2025) and Ultrachat (Ding et al., 2023) in a 60:40 ratio, proportional to the sizes of the original datasets. The scale of this corpus matches an official training corpus released by the DFlash authors.<sup>1</sup> For Qwen3 4B and 8B, we use target-generated responses with thinking enabled rather than the original responses, allowing all drafters to better align with the thinking behavior. 

**Preprocessing.** Every sample is tokenized into a training sequence and truncated to at most 8,192 tokens. We use Multipack sampling to pack these into 8,192-token sequences, with block-diagonal attention masks preventing attention across examples. Within each packed sequence, we randomly select up to 3,072 anchor positions, each corresponding to a block start for H-Spec and the block diffusion baselines, i.e., DFlash and DSpark, or a chain start for P-Eagle. 

**Optimizer settings and steps.** We use matched optimizer settings, learning-rate schedules, and optimizer steps for all drafters to ensure a controlled comparison. Specifically, we use AdamW with a peak learning rate of 6 × 10<sup>−4</sup> , weight decay of 0.01, and gradient clipping at a global norm of 1.0, with 1% linear warmup followed by half-cosine decay to zero. All methods train for 5 epochs on the same 100K samples across two GPUs with identical packing. With one packed sequence per GPU per optimization step, this gives a global batch size of two packed sequences (16,384 tokens), containing up to 6,144 anchors. This yields matched optimizer steps: 27,086 for Llama3.1-8B-IT and 104,032 for Qwen3 targets. 

**Loss function and block-position weighting.** Following DSpark (Cheng et al., 2026), we use a compound loss combining cross-entropy and total variation (Samarin et al., 2026) for all drafters, weighted by 0.1 and 0.9, respectively. The Markov heads in DSpark and H-Spec are trained with the same loss. For H-Spec, DFlash, and DSpark, we apply block-position loss weighting as in DFlash and DSpark: _𝑤𝑘_ = exp(−( _𝑘_ − 1)/ _𝛾_ ), where _𝑤𝑘_ is the loss weight at masked block position 1 ≤ _𝑘_ ≤ 7 and _𝛾_ = 4. P-Eagle instead uses its own position-dependent sampling scheme: COD sampling retains a fraction max(0.6<sup>_𝑑_</sup> , 0.2) of anchors at depth 0 ≤ _𝑑_ ≤ 6 (Hui et al., 2026). 




Figure 10 | **Training loss for H-Spec and all reproduced baselines.** For each target model, all methods are trained for an identical number of optimizer steps, with vertical dotted lines marking epoch boundaries. Loss values are shown as moving averages over 1% of the run for readability. 

Figure 10 shows the training loss for all methods over three target models. All methods converge stably within the matched number of optimizer steps. 

### B.4. Settings for drafter architecture ablation

This section provides detailed configurations for the three drafter variants studied in the architecture ablation in §4.3. All three variants omit the Markov correction head: _Mamba-only_ uses Mamba-MLP layers with last-token hidden-state injection, _Attention-only_ uses attention-MLP layers with target-KV reuse, and _Hybrid_ combines Mamba and attention. The full H-Spec adds the Markov head on top of the hybrid backbone.

> 1https://huggingface.co/datasets/jiamingshan/qwen3-4b-dflash-official100k-prepared

For the _Mamba-only_ and _Attention-only_ variants, we keep the dimensions of the Mamba/attention and MLP modules unchanged from the full H-Spec, and increase both to five layers for parameter matching, with at most a 5.2% difference in total parameter count. In the full H-Spec, Mamba initial-state injection uses last-token hidden states from five selected target layers, while the three attention modules reuse KVs from three of the five selected layers. In _Attention-only_ , the two additional attention-MLP layers reuse KVs from the remaining two target layers, keeping the overall set of selected target layers unchanged. 

## C. Statistical uncertainty analysis in evaluation results

We report 95% bootstrap confidence intervals (CIs) to quantify the statistical uncertainty in MAL ( _𝜏_ ) and ITL speedup, and use paired bootstrap analyses to assess whether H-Spec’s improvements over the baselines are statistically significant. 

For single-task _𝜏_ and Spd., we estimate 95% CIs using 10,000 bootstrap resamples of the task’s requests: each resample is drawn with replacement from the original requests, and we recompute _𝜏_ and Spd. on the resampled set. For results averaged over the eight tasks, we independently resample the requests within each task, recompute the task-level _𝜏_ and Spd., and then average each metric across the eight tasks. We repeat this procedure 10,000 times to obtain the bootstrap distribution of the task-average _𝜏_ and Spd., from which we estimate their 95% CIs. 

### C.1. Single-request MAL and speedup

Complementing Table 2, we assess whether H-Spec’s improvement over baselines is statistically significant, both when averaged across eight tasks and separately per task. 

**Average across all tasks.** We conduct paired bootstrap analyses between H-Spec and DSpark, which is the best baseline in task-average _𝜏_ and Spd. for all three target models. The 95% CIs of H-Spec’s relative improvement over DSpark in _𝜏_ are [+9.0%, +17.5%], [+4.3%, +5.6%], [+8.0%, +9.4%], and in Spd. are [+10.2%, +15.1%], [+4.7%, +5.9%], [+7.9%, +9.4%], across Llama3.1, Qwen3 4B and 8B target models, respectively. All CIs lie entirely above 0, demonstrating the statistical significance of H-Spec’s gains. 

**Per task/model setting.** Across eight tasks and three target models, H-Spec achieves the best _𝜏_ in 22/24 settings and the best Spd. in 23/24 settings. We conduct paired bootstrap analyses for each of the 45 (task, target model, metric) settings where H-Spec leads, comparing H-Spec with the corresponding best baseline in that setting. In 42/45 cases, the 95% CI lies above zero, showing that H-Spec’s lead is statistically significant. In the remaining three cases (Spd. in Math and Chat on Llama3.1, and _𝜏_ in Transl. on Qwen3-4B), the lead over the best baseline is not statistically significant as the CI includes zero, but the improvement remains significant compared with the second-best baseline. 

### C.2. Sensitivity to sampling parameters

Complementing Table 3, we conduct paired bootstrap analyses between H-Spec and the best baseline (P-Eagle for Llama3.1/Greedy, DSpark in all remaining settings) under all sampling configurations and target model settings. Under greedy sampling, the 95% CI of H-Spec’s _𝜏_ improvement over the best baseline is [+8.1%, +15.3%], [+3.7%, +5.8%] and [+7.6%, +9.4%], for Llama3.1, Qwen3 4B and 8B target models, respectively. For untruncated sampling, the 95% CIs are [+0.6%, +18.6%], [+4.1%, +5.2%] and [+7.5%, +9.5%]. All CIs lie entirely above zero, demonstrating that H-Spec’s gain in _𝜏_ is statistically significant across multiple sampling parameter settings. 

### C.3. Sensitivity to inference-time draft length

To complement Table 4, we run paired bootstrap analyses between H-Spec and DSpark, the best baseline across all inference-time draft-length settings. For _𝑘_ = 3/5/7, the 95% bootstrap CI for H-Spec’s _𝜏_ margin 
over DSpark is [+3.8%, +4.8%], [+5.1%, +6.4%], and [+8.0%, +9.4%]; for speedup, the CIs are [+4.8%, +5.8%], [+5.5%, +6.5%], and [+7.9%, +9.4%]. All paired CIs lie above zero, showing that H-Spec’s lead is statistically significant across various inference-time draft length settings. 

### C.4. Sensitivity to context length

To complement Figure 9, we conduct paired bootstrap analyses between H-Spec and the best baseline at every (task, context length bin) setting; the best baseline is P-Eagle for context length 1K on both tasks, and DSpark in remaining settings. The 95% CI is above zero for every setting, with the tightest margin being [+5.8%, +8.6%] on _cite_ at 32K context. This result shows that H-Spec’s hybrid context injection remains effective across context lengths, suggesting robustness to the attention drift (Eldenk et al., 2026). 

## D. Extended evaluation

### D.1. Single-request evaluation on DeepSpec tasks

Complementing §4.1, we provide additional mean accepted length ( _𝜏_ ) and ITL speedup evaluations on the nine-task benchmark suite released by the DSpark authors, which we refer to as the DeepSpec suite. These tasks are used in the original DFlash and DSpark papers and improve the coverage of our evaluation. 

Table 5 | **H-Spec leads in draft acceptance and speedup on the DeepSpec evaluation suite.** Mean accepted length ( _𝜏_ ) and batch-size-1 ITL speedup (Spd.) relative to no-speculative-decoding over nine tasks. Paired bootstrap 95% CIs for H-Spec’s relative gains over the best baseline lie above zero for every task-target-metric setting, indicating statistical significance. 

| | **Math** | | | | | | **Code** | | | | | | **Chat** | | | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | gsm8k | | math500 | | aime25 | | livecodebench | | mbpp | | humaneval | | alpaca | | arena-hard-v2 | | mt-bench | |
| L-8B-IT | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ |
| P-Eagle | 3.21 | _2.66_× | 3.96 | _3.19_× | 4.05 | _3.16_× | 2.75 | _2.25_× | 3.53 | _2.90_× | 3.50 | _2.87_× | 2.57 | _2.09_× | 2.13 | _1.68_× | 2.61 | _2.17_× |
| DFlash | 3.11 | _2.65_× | 3.78 | _3.14_× | 3.86 | _3.03_× | 2.67 | _2.23_× | 3.46 | _2.91_× | 3.26 | _2.72_× | 2.40 | _2.02_× | 2.08 | _1.63_× | 2.45 | _2.11_× |
| DSpark | 3.42 | _2.83_× | 4.17 | _3.37_× | 4.18 | _3.36_× | 2.90 | _2.37_× | 3.86 | _3.03_× | 3.67 | _3.05_× | 2.70 | _2.22_× | 2.08 | _1.65_× | 2.92 | _2.28_× |
| H-Spec | **4.02** | **_3.35_**× | **4.64** | **_3.78_**× | **4.78** | **_3.74_**× | **3.33** | **_2.66_**× | **4.21** | **_3.51_**× | **4.20** | **_3.39_**× | **3.01** | **_2.48_**× | **2.31** | **_1.90_**× | **3.14** | **_2.54_**× |
| Q-4B | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ |
| P-Eagle | 3.76 | _2.80_× | 3.83 | _2.81_× | 3.52 | _2.54_× | 3.07 | _2.17_× | 3.35 | _2.51_× | 3.37 | _2.49_× | 2.67 | _2.03_× | 2.27 | _1.65_× | 2.95 | _2.19_× |
| DFlash | 3.70 | _2.96_× | 3.79 | _3.00_× | 3.50 | _2.74_× | 2.98 | _2.27_× | 3.29 | _2.65_× | 3.29 | _2.59_× | 2.56 | _2.11_× | 2.19 | _1.71_× | 2.85 | _2.27_× |
| DSpark | 4.01 | _3.13_× | 4.12 | _3.18_× | 3.78 | _2.85_× | 3.26 | _2.41_× | 3.60 | _2.84_× | 3.62 | _2.77_× | 2.79 | _2.22_× | 2.31 | _1.74_× | 3.09 | _2.42_× |
| H-Spec | **4.14** | **_3.23_**× | **4.27** | **_3.29_**× | **3.91** | **_2.97_**× | **3.40** | **_2.53_**× | **3.76** | **_2.96_**× | **3.76** | **_2.89_**× | **2.92** | **_2.35_**× | **2.38** | **_1.82_**× | **3.21** | **_2.53_**× |
| Q-8B | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ |
| P-Eagle | 3.71 | _2.98_× | 3.83 | _3.04_× | 3.57 | _2.80_× | 3.02 | _2.34_× | 3.27 | _2.62_× | 3.33 | _2.63_× | 2.68 | _2.16_× | 2.25 | _1.77_× | 2.94 | _2.32_× |
| DFlash | 3.58 | _2.98_× | 3.75 | _3.07_× | 3.47 | _2.79_× | 2.92 | _2.34_× | 3.18 | _2.64_× | 3.18 | _2.63_× | 2.54 | _2.13_× | 2.14 | _1.76_× | 2.78 | _2.31_× |
| DSpark | 3.90 | _3.19_× | 4.09 | _3.31_× | 3.78 | _3.02_× | 3.15 | _2.49_× | 3.49 | _2.84_× | 3.50 | _2.83_× | 2.73 | _2.27_× | 2.25 | _1.81_× | 2.99 | _2.44_× |
| H-Spec | **4.14** | **_3.40_**× | **4.32** | **_3.52_**× | **4.00** | **_3.28_**× | **3.37** | **_2.69_**× | **3.69** | **_3.03_**× | **3.74** | **_3.05_**× | **2.93** | **_2.45_**× | **2.39** | **_1.92_**× | **3.22** | **_2.68_**× |



As shown in Table 5, H-Spec continues to lead in draft acceptance and batch-size-1 ITL speedup. Averaged over 9 tasks, H-Spec improves in _𝜏_ over the best baseline by 12.5%, 3.8%, and 6.4% for the Llama, Qwen3 4B, and 8B target models, respectively. For speedup, the margins over the best baseline are 13.1%, 4.3%, and 7.5% across three targets. Importantly, H-Spec leads in every task for every evaluated target model, with the pairwise 95% bootstrap CIs sitting above zero in all cases. These results further demonstrate H-Spec’s consistent gains across diverse domains. 

### D.2. Preliminary comparison with DFlash-2

We provide a preliminary comparison with DFlash-2 (Inco AI, 2026), the most recent follow-up work from the DFlash team. DFlash-2 keeps the block diffusion drafter backbone and the KV injection mechanism 
(Figure 2) as in the original DFlash, but with two additions: (1) a two-tap convolution kernel before and after every attention and MLP module that mixes each position’s hidden representation with that of its preceding position, and (2) a path selector that scores adjacent pairs among the top-16 candidates at each draft position and selects a coherent drafted sequence. Together, these additions better capture inter-token dependencies and provide a competitive alternative to existing causal correction mechanisms. 

We reproduce DFlash-2 under the matched training recipes used in §4 on the Qwen3-8B target model. Following §4.2, we report decoding throughput (output tokens per second) and average KV cache utilization (%) during request serving under concurrency levels _𝐶_ ∈{8, 16, 32, 64, 128}, on the MATH, LiveCodeBench, and Alpaca workloads. 

**Disclaimer:** We implemented DFlash-2’s training and inference pipelines using the Speculators (Red Hat, 2025) and vLLM (Kwon et al., 2023) frameworks to the best of our ability. Overall, our DFlash-2 implementation outperforms both DFlash and DSpark under a unified training recipe, consistent with the trend reported by the DFlash-2 authors. 




Figure 11 | **H-Spec achieves higher throughput while maintaining lower KV cache utilization than DFlash-2 across concurrency levels.** Throughput and the average KV cache utilization during serving, under C=8–128 concurrent requests. Markers represent rising concurrency levels from left to right per curve. Results are averaged from three repeats, and error bars show st.d. across repeated runs. 

As shown in Figure 11, H-Spec improves maximum throughput over DFlash-2 by 4.2% on MATH, 2.4% on LiveCodeBench, and 8.4% on Alpaca, while reducing average KV cache utilization by 9.7% to 20.2% across all concurrency and task settings. DFlash-2 trails H-Spec in maximum throughput by the smallest margin among all baselines, reflecting its improved drafting quality over DSpark. However, DFlash-2 does not narrow the KV cache utilization gap, since its block diffusion backbone and KV injection mechanism remain unchanged. 

We conclude that H-Spec and DFlash-2 make largely orthogonal contributions: H-Spec proposes novel target-context injection via a hybrid Mamba-attention backbone, while DFlash-2 introduces convolution and a path selector as additional components to a parallel drafter backbone to capture inter-token dependencies. These components could be incorporated into our design: the convolution can be added to the hybrid backbone, while the path selector can replace the Markov head as the causal correction mechanism. We leave the evaluation and integration of these components as an important direction for future work. 

### D.3. Extended sensitivity analysis

Complementing §4.4, we report analysis experiments on additional target models: Llama3.1-8B-IT and Qwen3-4B. Overall, our analysis findings hold across target models. 

**Sensitivity to draft length.** Table 6 shows that H-Spec continues to lead in _𝜏_ and speedup across inference-time draft length for both target models. The margin in _𝜏_ and speedup over the best baseline roughly increases with draft length, consistent with our observation on the Qwen3-8B target. 

**Long-context generalization.** As shown in Figure 12, H-Spec achieves the best _𝜏_ across context lengths on both _HELMET_ tasks for the additional targets. This shows that hybrid context injection provides strong, sustained target conditioning as context length increases. 


Table 6 | **Sensitivity to inference draft length.** MAL ( _𝜏_ ) and batch-size-1 speedup on Llama3.1-8B-IT and Qwen3-4B for draft lengths _𝑘_ ∈{3, 5, 7}. 

| | $k=3$ | | $k=5$ | | $k=7$ | |
|---|---|---|---|---|---|---|
|L-8B-IT|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|
|P-Eagle|2.40|_1.99_×|2.68|_2.18_×|2.69|_2.16_×|
|DFlash|2.23|_1.85_×|2.38|_1.93_×|2.47|_2.03_×|
|DSpark|2.32|_1.91_×|2.64|_2.14_×|2.72|_2.23_×|
|H-Spec|**2.55**|**_2.12_**×|**2.98**|**_2.43_**×|**3.08**|**_2.51_**×|
|Q-4B|_𝜏_|_Spd._|_𝜏_|_Spd._|_𝜏_|_Spd._|
|P-Eagle|2.59|_1.92_×|2.87|_2.12_×|2.99|_2.18_×|
|DFlash|2.51|_1.92_×|2.79|_2.11_×|2.86|_2.26_×|
|DSpark|2.60|_1.97_×|2.93|_2.20_×|3.09|_2.37_×|
|H-Spec|**2.69**|**_2.05_**×|**3.09**|**_2.32_**×|**3.24**|**_2.50_**×|






Figure 12 | **Sensitivity to context length.** MAL ( _𝜏_ ) as a function of context length on _cite_ and _longQA_ for Llama3.1-8B-IT and Qwen3-4B. 

### D.4. Zero-shot transfer to finetuned target models

To evaluate the robustness of H-Spec’s gains under target-model shifts, we serve drafters under zero-shot transfer on additional target models finetuned from their original training target. We report _𝜏_ and Spd. averaged over eight augmented Spec-Bench tasks. 

Table 7 | **H-Spec remains the best drafter under zero-shot transfer.** Drafters trained for the base Llama3.1-8B-IT, Qwen3-4B, and Qwen3-8B target models are evaluated on two fine-tuned targets each. † indicates that the chat template changes in addition to the model weights. 

| | **Llama3.1-8B-IT** | | | | **Qwen3-4B** | | | | **Qwen3-8B** | | | |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| | Selene-1 | | R1-Distill<sup>†</sup> | | SFT-Sci | | Jan-Nano<sup>†</sup> | | II-Medical | | R1-0528<sup>†</sup> | |
| **Method** | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ | _𝜏_ | _Spd._ |
|P-Eagle|2.71|_2.08_×|1.88|_1.49_×|2.55|_1.89_×|2.63|_2.16_×|2.54|_2.08_×|1.98|_1.63_×|
|DFlash|2.44|_2.00_×|1.72|_1.39_×|2.44|_2.01_×|2.53|_2.12_×|2.38|_1.97_×|1.90|_1.58_×|
|DSpark|2.71|_2.14_×|1.92|_1.53_×|2.62|_2.02_×|2.71|_2.23_×|2.49|_2.04_×|1.96|_1.60_×|
|H-Spec|**2.94**|**_2.50_**×|**2.26**|**_1.82_**×|**2.71**|**_2.15_**×|**2.89**|**_2.38_**×|**2.69**|**_2.21_**×|**2.11**|**_1.74_**×|



As shown in Table 7, H-Spec remains the best drafter under both weight-only and weight-and-chat-template transfers, demonstrating the robustness of its gains to target-model shifts. Paired bootstrap 95% CIs show that H-Spec’s gain over the best baseline is statistically significant in 11/12 (target transfer, metric) settings. The only exception is _𝜏_ on SFT-Sci, where the CI for the gain over the best baseline, DSpark, includes zero; however, H-Spec’s lead over the second-best baseline, P-Eagle, is statistically significant on that setting.
