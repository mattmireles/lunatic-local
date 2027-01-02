# KV-Fold: Beyond Chunked Prefill with Manipulable KV State

> **Paper metadata**
>
> - **Authors:** Alireza Nadali, Patrick Cooper, Ashutosh Trivedi, Alvaro Velasquez
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-05-12; revision 2026-12-21
> - **Identifier:** arXiv:2605.12471v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2605.12471v2)
> - **Ingest source:** `README/Papers/pdfs/kv-fold-beyond-chunked-prefill-with-manipulable-kv-state.pdf` ([PDF](https://arxiv.org/pdf/2605.12471))
> - **Source SHA-256:** `5e559b90d17f7df0494fa8b24818fa2296f37da13344cffdb632b5a59a3ac718`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — B · What can concurrent requests share without delaying active streams?
- [Stage-Replay Divergence Follows the KV Cache: Fixed-Prefix Precision Controls and Bidirectional Cache Transplantation](./stage-replay-divergence-follows-the-kv-cache-fixed-prefix-precision-controls.md) — Check numerical agreement between retained KV and fresh prefill.

---

# KV-Fold: Beyond Chunked Prefill with Manipulable KV State

**Alireza Nadali**<sup>1</sup><sup>∗</sup> **Patrick Cooper**<sup>1</sup><sup>∗</sup> **Ashutosh Trivedi**<sup>1</sup> **Alvaro Velasquez**<sup>2</sup>

<sup>1</sup>University of Colorado Boulder <sup>2</sup>DARPA

_∗_ Equal contribution.

## ABSTRACT

A transformer can use its key–value (KV) cache to retrieve a fact, answer new questions about a document, or resume an interrupted generation. What must the cache preserve in each case? KV-Fold expresses inference as a recurrence in which the model reads a chunk and a transformation acts on the state passed to the next chunk. Carrying the state unchanged recovers ordinary chunked prefill and gives an exact reference in real arithmetic. We use this reference to test whether the timing of a change matters. On 30 books, rounding to four bits every 512 tokens changed the keys computed for later tokens, even before rounding those keys. At 16,384 tokens the average relative $L_2$ difference was 1.81%. Rounding the completed cache leaves those projections unchanged. In a synthetic retrieval task, selecting 36 of 32,768 positions for a known question preserved the target fact in all 20 trials. On QASPER, we selected a quarter of the positions using document attention before seeing the questions. Across 120 questions about scientific papers, supporting-evidence F1 fell from 0.215 to 0.125. For interrupted generation, restoring the full cache and sampling state reproduced 42 continuations exactly across 19 papers. Fourteen of 15 papers in the expansion completed the comparison. On those papers, restoration reduced the time to recover the state and finish generation on the receiver by 47.85% relative to replaying text on the original schedule (95% bootstrap interval 40.33–55.76%). In one two-machine test, finishing on the sender and relaying the answer was faster than transferring the checkpoint and finishing on the receiver. The choice of what to preserve depends on whether the next computation needs a fact, its evidence, or a particular continuation.

## 1 INTRODUCTION

Large pretrained transformers have become the standard architecture for language modeling, code generation, and long-context reasoning. Yet even models with context windows of hundreds of thousands of tokens remain constrained by the memory required to process and retain those contexts (Grattafiori et al., 2024). A single question about a large scientific codebase such as E3SM, FLASH, or NWChem (Golaz et al., 2019; Dubey et al., 2009; Valiev et al., 2010) may require following a dependency across many files. When the input exceeds the context window, we must decide what information to carry forward. The challenge is particularly acute when exact recall matters, such as recovering an identifier from a long log or preserving a factual detail introduced much earlier in a document.

A broad range of approaches address this problem by limiting, compressing, or reorganizing the information available during inference. StreamingLLM preserves attention sinks and a window of recent tokens (Xiao et al., 2024). LM-Infinite also retains initial and recent tokens (Han et al., 2024). KV-cache compression methods evict, prune, or quantize parts of the cache to reduce its memory footprint (Zhang et al., 2023; Liu et al., 2023; Li et al., 2024; Cai et al., 2025; Ge et al., 2024; Liu et al., 2024b; Hooper et al., 2024). Other approaches introduce recurrent, learned, or external memory (Dai et al., 2019; Rae et al., 2020; Wu et al., 2022; Bulatov et al., 2022; Hutchins et al., 2022; Chevalier et al., 2023; Munkhdalai et al., 2024), modify positional encodings or attention patterns, or replace attention with state-space dynamics (Gu et al., 2022; Gu & Dao, 2024). Chunked prefill takes a complementary systems approach: it divides a long prompt into smaller forward passes while carrying the accumulated key–value (KV) cache from one chunk to the next (Agrawal et al., 2023; 2024). Because that cache is carried unchanged, chunked prefill preserves the computation of a monolithic causal forward pass while reducing peak activation memory.

**KV cache as computational state.** This observation suggests a broader viewpoint. Rather than treating the KV cache as an internal artifact of attention, we treat it as an explicit _manipulable computational state_. A decoder-only transformer maps a chunk together with the KV state produced by preceding chunks to a new KV state. Repeated application induces a recurrence over the cache. Under this view, standard chunked prefill is the _identity-transformation case_: the state produced at one step is passed unchanged into the next. In exact arithmetic, this recurrence is equivalent to processing the sequence in a single causal forward pass. Once the carried state is exposed, however, passing it unchanged need not be the only choice. The state can instead be quantized, selectively retained, re-addressed, or transferred before it is consumed by a subsequent computation.

We formalize this perspective as _KV-Fold_. Given a sequence divided into chunks, KV-Fold processes the chunks while carrying the KV cache as the accumulator of a fold, analogous to `foldl` in functional programming. At each step, the current chunk is evaluated against the carried state, producing new keys and values and hence an updated computational state. A transformation may then be applied to this state before it is consumed by the next step. When the transformation is the identity, KV-Fold reduces exactly to standard chunked prefill and therefore to the corresponding monolithic causal computation. Nonidentity transformations expose a larger design space in which memory, fidelity, and communication can be traded against one another without modifying the pretrained model itself.

**What must the next computation preserve?** Consider a model reading a scientific paper. If a reader asks for a single fact and the model has already found it, the sender can simply return the answer. If the paper will be queried again, we would like to preserve evidence for questions it has yet to see. If generation is interrupted halfway through an answer, the aim may instead be to resume the very same sequence of sampled tokens. A service can specify whether it needs an answer, a reusable document, or a resumable computation without guessing the question type.

In a controlled retrieval test, 36 selected positions preserved a five-digit fact in all 20 trials. This is a small fraction of a full cache, yet the selected tensors and indices occupy 36 times as many bytes as the entire document encoded as 32-bit token IDs. The result tells us where the information can be found. A case for transferring state must also account for the computation the receiver avoids.

**When the cache changes.** Even within a single computation, the same operation can have different effects. Suppose we round the cache after reading a book. The keys and values for the last page have already been computed using the original prefix. If we round after each page, the model attends to the modified prefix as it reads the next page. We can distinguish these effects by measuring the new keys _before_ rounding them. On 30 books the two schedules produced different keys even though their average next-token losses were close (Section 5.1).

**Relation to prior work.** The operations we study have precedents. LatentMAS passes KV state between agents (Zou et al., 2026). CacheGen trades cache transmission against recomputation (Liu et al., 2024a), CacheBlend selectively recomputes entries when joining cached passages (Yao et al., 2025), and KVzip uses context reconstruction to select entries before the question is known (Kim et al., 2025). Our contribution is a common formulation for testing what these kinds of operations preserve. We use existing compression and checkpointing techniques and compare them under explicit constraints.

**Contributions.** First, we derive the exact identity reference, identify a scoring error that can make it appear to drift, and measure how intervening between chunks changes subsequent computation. Second, we bound the effect of discarding attention mass and test how well selected positions preserve answers and their supporting evidence. We compare selection and native quantization at matched storage budgets, and measure peak memory separately during construction. Third, we distinguish reusing a document from resuming a sampled continuation. For the latter, we compare restoring a checkpoint, replaying text, and finishing on the original machine. This separates the time saved by avoiding replay from the cost of moving state.

Figure 1: **KV-Fold with transformations of the carried state.** Each chunk attends to accumulated KV state, produces new entries, and passes the resulting state through a transformation $g$ before the next chunk consumes it. The identity choice $g = \mathrm{id}$ leaves the state unchanged and recovers standard chunked prefill. Nonidentity transformations can modify the carried state, including the per-step quantization studied here. After the document has been processed, question-aware selection can retain a small subset of KV positions, and RoPE-correct re-addressing can move the selected state into a new positional frame for the final answering pass. Per-step quantization and selective transfer are evaluated separately. The Llama precision study simulates rounding. The Mistral comparison measures native KIVI storage.

## 2 KV-FOLD: KV STATE AS A RECURRENT INTERFACE

We adopt the chunked-attention setup standard in the long-context literature. For simplicity, let the chunk length $C$ divide the sequence length $T$, yielding $N = T/C$ chunks indexed $0, 1, \dots, N-1$. Each chunk is processed as a single forward pass through the model. At chunk $t$, we process $\mathbf{x}_t = [x_{tC}, x_{tC+1}, \dots, x_{(t+1)C-1}]$, where boldface $\mathbf{x}_t$ denotes the length-$C$ chunk and plain $x_i$ denotes the token at absolute position $i$. The computation uses the KV state accumulated from preceding chunks as a prefix.

Concretely, for each transformer layer $\ell$, processing chunk $t$ produces queries $Q_t^{(\ell)}$ from the new tokens and appends new keys and values $K_t^{(\ell)}$ and $V_t^{(\ell)}$ to the carried state. With the state left unchanged, the resulting keys are $K_{0:t}^{(\ell)} = [K_0^{(\ell)}; K_1^{(\ell)}; \dots; K_t^{(\ell)}]$, with analogous values $V_{0:t}^{(\ell)}$. Position identifiers for the new tokens continue from absolute position $tC$, so the RoPE (Su et al., 2024) rotations agree with those of the original sequence. This is the layer-wise working-memory transfer of LatentMAS (Zou et al., 2026, Section 3.2), applied across consecutive chunks rather than across agents. KV-Fold additionally exposes the carried state between successive forward passes. We denote by $g$ a state transformation applied at this boundary, before the next chunk consumes the state. The identity transformation $g = \mathrm{id}$ leaves the cache unchanged and recovers standard chunked prefill. Nonidentity choices of $g$ can instead quantize, selectively retain, re-address, or otherwise transform the carried state. Figure 1 illustrates this interface. Within a single sequence, $g = \mathrm{id}$ coincides with chunked prefill as deployed in serving systems (Appendix A); Section 3 verifies its equivalence to full attention empirically, while Section 5 studies nonidentity transformations and cross-context transfer, where this equivalence is no longer guaranteed.

**A recurrent view.** Let $S_t = (K^{(t)}, V^{(t)})$ denote the accumulated KV state after processing chunk $t$, with $S_{-1} = \varnothing$. One KV-Fold step is

$$S_t = F_\theta\bigl(g(S_{t-1}), \mathbf{x}_t\bigr),$$

where $F_\theta$ is the standard transformer forward pass. Defining the step operator $H_g(S, \mathbf{x}) := F_\theta\bigl(g(S), \mathbf{x}\bigr)$, the complete computation is the left fold

$$S_{N-1} = \operatorname{foldl}\bigl(H_g, \varnothing, [\mathbf{x}_0, \mathbf{x}_1, \dots, \mathbf{x}_{N-1}]\bigr).$$

The KV state is therefore the accumulator, while $g$ specifies what, if anything, happens to that state between successive fold steps. For $g = \mathrm{id}$, $H_g = F_\theta$ and the fold is standard chunked prefill. For $g \ne \mathrm{id}$, the state consumed by the next chunk may differ from the state produced by the preceding forward pass. Unlike classical recurrent models, the KV state need not be compressed into a fixed-dimensional vector: under the identity transformation it grows with the sequence and retains structured representations of past tokens, allowing continued content-based addressing through attention. Nonidentity transformations can alter this state-size and information-retention behavior, which we study in Section 5.

**Three reference conditions.** For the identity-fold comparison we measure next-token negative log-likelihood (NLL) per chunk under three conditions. FULL uses a single full-attention forward over the entire $T$-token sequence. ISOLATED processes each chunk with no prefix. KV-FOLD uses the identity transformation $g = \mathrm{id}$ and processes each chunk with the accumulated KV-cache prefix. We define the per-depth drift as $\mathrm{drift}(d) = \mathrm{NLL}_{\mathrm{KV\text{-}FOLD}}(d) - \mathrm{NLL}_{\mathrm{FULL}}(d)$ and the per-depth recurrence advantage as $\mathrm{advantage}(d) = \mathrm{NLL}_{\mathrm{ISOLATED}}(d) - \mathrm{NLL}_{\mathrm{KV\text{-}FOLD}}(d)$, where the depth $d = t$ is the number of chunks preceding chunk $t$. We use the validation split of PG-19 (Rae et al., 2020), a long-form prose benchmark, with a fixed seed. Each window starts 200 tokens into a document and spans the next $T$ tokens. Unless stated otherwise, we run the model in bf16 and compute cross-entropy in fp32.

**What can selection preserve?** A transformation allowed to write arbitrary keys and values can approximate any prescribed attention outputs on finitely many distinct unit queries. Selection is more constrained. For one attention head, let $S$ index retained positions and let $\delta_S(q)$ be the attention mass discarded at query $q$. If all value norms are at most $B$, then

$$\|A(q) - A_S(q)\|_2 \le 2B\,\delta_S(q),$$

where $A_S$ renormalizes attention over the retained entries. Indeed, full attention is a mixture of the retained and discarded averages, each of norm at most $B$. For a new query, bounded key norms also limit how quickly attention can shift to discarded positions (Appendix I). This suggests measuring retained mass alongside the number of positions. Whether an answer still cites the right evidence requires a separate test.

## 3 EXACTNESS OF THE IDENTITY FOLD

We first study the identity-transformation case $g = \mathrm{id}$. For a single sequence with continuous positions and an unmodified cache, KV-Fold computes the same function as the monolithic forward it replaces under the assumptions below. At every layer, the query at position $i$ attends to the same keys and values at positions $0, \dots, i$ under the same causal mask and RoPE rotations. This is the same equivalence underlying chunked-prefill serving systems (Appendix A); here we state it explicitly because it provides the reference point against which nonidentity transformations are measured.

**Proposition 1** (exactness under the identity transformation). _Let $g = \mathrm{id}$. Assume deterministic inference with the same causal mask and positional encodings at each position under both schedules. Assume that operations outside attention act independently on each token. In exact arithmetic, for any chunk size $C$ dividing $T$, KV-Fold and the monolithic forward over the same $T$ tokens produce identical logits at every position and an identical final cache $(K^{(N-1)}, V^{(N-1)})$._

_Proof._ We proceed by induction on the chunk index $t$, with a nested induction over layers within each step. For $t = 0$, causality ensures that the monolithic forward restricted to the first $C$ positions agrees with the first chunk. Assume that after chunk $t-1$ the carried cache equals, at every layer, the keys and values assigned by the monolithic forward to positions $[0, tC)$. Since $g = \mathrm{id}$, this cache is passed unchanged to chunk $t$. The input embeddings of the current chunk agree. If the inputs to layer $\ell$ agree, so do its queries, keys and values for the current chunk. Together with the matching prefix cache, causal mask and RoPE rotations, this gives identical attention outputs and hence identical inputs to the next layer. Induction over layers gives identical appended cache entries and logits. □

Proposition 1 is the single-sequence analogue of Theorem 3.3 of Zou et al. (2026), which establishes the corresponding equivalence for KV working memory passed between agents. When $g$ changes the prefix state, the induction hypothesis need no longer hold. We evaluate fidelity separately in that case.

In floating-point arithmetic, different evaluation schedules can change operation order, so the empirical question for $g = \mathrm{id}$ is the size of the resulting numerical residual.

**Matched-pipeline measurement.** We measure per-token NLL under FULL and identity KV-FOLD through an identical pipeline: the same SDPA attention backend, decoder-stack invocation, fp32 chunked cross-entropy, and PG-19 windows. Table 5 in the appendix reports mean drift for eight model and sequence length combinations spanning three architectures and maximum chain depths 7 to 255. Each mean lies within $\pm 0.002$ nats. In a separate per-depth check on OLMoE, the maximum $|\mathrm{drift}|$ over depths 1 to 15 was 0.0051 nats, and the mean drift over depths 7 to 15 was $-0.0008$ nats (Appendix D).

**Logit-level verification.** The same conclusion holds at the level of raw logits. Under a deterministic math-mode kernel with TF32 disabled (Qwen2.5-1.5B, $T=4{,}096$, three windows), the identity fold and monolithic forward agree in fp32 to a maximum absolute logit difference of $5.9 \times 10^{-4}$, with greedy decisions identical at all $12{,}288$ measured positions. In bf16, the median per-position maximum absolute logit difference was 0.20, with 98.0% greedy agreement. The residual changed little with chain depth (late-to-early band ratio 1.04). The much smaller discrepancies in fp32 are consistent with floating-point effects.

**Cross-chunk context is preserved.** The ISOLATED condition trails FULL by roughly 0.3–0.5 nats per token on PG-19 across the measured depths, quantifying the contribution of cross-chunk context. Since identity KV-FOLD matches the mean NLL of FULL to within 0.002 nats in each tested model and length combination, it closes essentially the entire isolated-to-full NLL gap over these experiments. For example, on Llama-3.1-8B at 32K, continuation NLL is 2.32 under the fold compared with 2.80 under isolated processing.

**A measurement pitfall that manufactures drift.** A previously reported measurement of the identity recurrence exhibited a drift plateau of 0.040 to 0.122 nats, depending on architecture. The apparent drift rose over the first several depths, then remained approximately flat. It also survived a change from bf16 to fp32 and remained stable across an $8\times$ chunk-size sweep. Forensic analysis (Appendix D) attributes this plateau to an evaluation bug rather than to the recurrence. The Hugging Face `transformers` versions we tested append to a supplied cache even with `use_cache=False`, so a scoring forward given the live chain cache mutates that cache before the chain appends the same chunk again. When scoring chunk $c \ge 1$, the fraction of prefix positions due to duplication is $(c-1)/(2c-1)$. It approaches $1/2$, reproducing the observed rise-then-plateau shape, while its invariance to precision and chunk size explains why those robustness checks did not expose the error. Scoring against a cloned cache removes the mutation and changes the measured drift at the original operating point from $+0.118$ to $-0.001$. We document this failure mode because any cache-passing evaluation harness that performs a separate scoring forward on a live cache is potentially exposed to it.

## 4 LONG-CONTEXT RETRIEVAL AND SCALING

**Long-range retrieval.** Average NLL can mask errors in retrieving a specific fact. We therefore also evaluate the identity-transformation case $g = \mathrm{id}$ at the task level using a needle-in-a-haystack retrieval benchmark (Kamradt, 2023). RULER includes both single- and multi-needle tests (Hsieh et al., 2024). LongBench includes related passage retrieval tasks (Bai et al., 2024). Each trial inserts “_The magic number for [key] is [value]._” at a controlled chunk position of a PG-19 window, asks for the value after the final chunk, and scores exact match (Appendix F). For retrieval, $d = N - 1 - t$ measures the distance from the needle in chunk $t$ to the last document chunk.

On Qwen2.5-7B-Instruct, with twenty trials at each of four needle-to-question distances up to 62 chunk transitions (Appendix Table 14), identity KV-Fold achieves 100% exact-match retrieval at every tested distance, matching full attention exactly, while isolated chunks remain at 0%. Thus passing the KV state unchanged preserves specific factual content across deep chains: retrieving a previously unseen five-digit value from chunk 1 after 62 transitions succeeds in all 20 trials.

### 4.1 SCALING TO LONG CONTEXTS

We next ask whether the identity-transformation case $g = \mathrm{id}$ continues to preserve retrieval at larger contexts. We use Llama-3.1-8B-Instruct (Grattafiori et al., 2024) because it has a 128K native context window. Here $T$ counts only document tokens. At $T = 128$K the document fills the window, so the appended question and generated answer extend beyond it. We run the needle-in-a-haystack protocol of Section 4 at four operating points: $T = 32$K (chain depth 127, 10 trials per distance), $T = 64$K (depth 255, 5 trials), $T = 96$K (depth 383, 3 trials), and $T = 128$K (depth 511, 3 trials). At each operating point we test four needle-to-question distances: 1, 31, approximately the chain midpoint, and the maximum chain depth.

Table 1: Single-needle retrieval, memory, and compute reported in the original Llama-3.1-8B-Instruct identity-fold study. Timings and memory are for the first trial per length. The listed 128K/40 GB execution could not be verified against its original run log. KV storage is 131,072 bytes per token in bf16.

| $T$ | depth | trials/$d$ | retrieval | KV cache | peak GPU | per-chunk | total chain |
|---|---|---|---|---|---|---|---|
| 32K | 127 | 10 | 100% | 4.29 GB | 21.00 GB | 0.103 s | 13.2 s |
| 64K | 255 | 5 | 100% | 8.59 GB | 25.86 GB | 0.176 s | 44.9 s |
| 96K | 383 | 3 | 100% | 12.88 GB | 30.72 GB | 0.252 s | 96.9 s |
| 128K | 511 | 3 | 100% | 17.18 GB | 35.57 GB | 0.335 s | 171.3 s |

**Retrieval, memory, and compute.** Table 1 reports retrieval accuracy, KV-cache size, peak GPU memory, and wall-clock at each operating point. The original report gives perfect retrieval at each of the listed distances. Its pooled count is inconsistent with the stated trial schedule, so we report the individual conditions only. At 128K each distance has three trials.

The original study also reported 175/176 individual needles recovered across its Llama and Qwen multi-needle conditions (Appendix F). We could not verify that count against trial-level outputs.

After processing $T$ tokens, identity KV-Fold stores the same number of keys and values as a monolithic forward. Its operational advantage is lower _working_ memory during prefill, because each forward processes only one chunk at a time.

For example, in Llama-3.1-8B at 128K, the feed-forward gate and up projections each have shape $[T, 14{,}336]$ and can require about 3.5 GiB in bf16. Kernels such as FlashAttention-2 (Dao, 2024) already avoid storing the full attention matrix. Chunking reduces the size of the temporary projections. Appendix B gives the original hardware comparison and its provenance. Once the same final cache has been produced, the decoder has the same work to do (Appendix B.1).

**Comparison to StreamingLLM.** StreamingLLM (Xiao et al., 2024) provides a bounded-memory reference point, retaining a constant 1024-token cache consisting of 4 attention sinks and a 1020-token recent window; LM-Infinite uses a related strategy (Han et al., 2024). In the original 128K Llama-3.1-8B-Instruct stress test, StreamingLLM was reported to run $7.5\times$ faster than identity KV-Fold ($g = \mathrm{id}$) and to use 16.6 versus 35.6 GB peak GPU memory. It matches KV-Fold at $d=1$, but retrieves 0/3 at each of $d \in \{31, 255, 511\}$, whereas KV-Fold retrieves 3/3, 3/3, and 2/3, respectively. KV-Fold also achieves lower next-token NLL in this experiment, 2.46 versus 2.66 nats. These measurements come from a separate stress test at extreme context depth and are distinct from the main retrieval sweep of Section 4. The bounded 0.13 GB cache of StreamingLLM discards tokens once they leave its retained window, so needles at sufficiently large distances are no longer available for direct attention (Appendix G). The comparison illustrates different memory–retrieval operating points. StreamingLLM keeps KV memory bounded and substantially reduces runtime and peak memory, at the cost of losing direct access to content outside its retained window. Identity KV-Fold retains the complete KV state, requiring memory that grows linearly with context length but preserving access to content at much larger tested distances.

**Measuring peak memory during construction.** We also processed the same 24,576-token prefixes from twelve PG-19 books with Mistral-7B-Instruct-v0.2 (Mistral AI, 2023), in 64-token chunks. Keeping four initial positions and the most recent 508 reduced persistent KV storage from 3,072 to 64 MiB and peak allocated GPU memory, including weights, from 17.41 to 14.17 GiB. Keeping only the most recent 512 gave the same memory footprint. The choice mattered on 90 document questions: the full cache produced 76 valid answers, the four-sink cache 72, and the recency-only cache none. Here a valid answer meets the specified output format. With four initial positions, mean answer F1 changed from 0.218 to 0.199, while supporting-evidence F1 fell from 0.204 to 0.050 (Appendix M.3). We measured memory on book prefixes and quality on complete QASPER papers.

## 5 TRANSFORMING AND TRANSFERRING KV STATE

We now turn to nonidentity state transformations, $g \ne \mathrm{id}$. The equivalence of Section 3 relies on passing the carried KV state between chunks unchanged. When $g$ changes the cache, the original sequence provides a reference against which to measure the effect. A separate process can likewise be compared with a local run on the same document or with an uninterrupted continuation, depending on the task.

We first study quantization and position selection at the deepest operating point of Section 4 ($T=128$K, $d=511$, Llama-3.1-8B), and then consider cross-context transfer. Full protocols, tables, and statistics appear in Appendices C, E and M.

### 5.1 TRANSFORMING THE CARRIED STATE

**Rounding after each chunk.** We first let $g$ quantize each chunk’s keys and values to `intn` immediately after its forward pass, so that subsequent chunks attend to rounded state. Per-step `int8` retains 13/14 = 93% retrieval at $d=511$. At the same depth `int4` retains 7/10 = 70% (Wilson interval [40%, 89%]). Across the distance grid the latter score is 24/33. `int3` falls to 3/10 = 30%, and `int2` fails at every tested scale. The small `int3` samples show no clear trend across distance. Failures already occur at short distances, consistent with distortion of the local representation. Information-removing transformations behave substantially worse: uniform decay and attention-based pruning fail to preserve retrieval at meaningful depth. These results suggest that the carried state is more tolerant of distributed quantization noise than of systematic removal of positions.

**Selecting positions for a known question.** Question-aware salience, computed as the mean attention from question tokens to each cache position, localizes needle content within the top 0.10% of 131,072 positions in all 10 trials. Preserving the most salient 5–10% of positions at full precision while quantizing the remainder to `int3` raises retrieval from 3/10 to 5/10 and 6/10, respectively. At this sample size the effect is directional rather than conclusive (Appendix H). Figure 3 shows the results for uniform precision alongside the unchanged cache and a bounded-window comparison.

**Selecting positions before seeing the question.** The eventual question is unavailable while the document is being processed. In eviction experiments at $T=4$K, salience computed from the current chunk’s queries performs poorly at retaining content needed by a later question: retrieval at $d=7$ remains 1/5 across five settings of recency-debiasing strength (five trials per setting; Wilson interval 4–62%). This provides an empirical contrast with the strong localization obtained once the eventual question is available. In our experiments, chunk-time attention is therefore insufficient to identify which apparently unremarkable content will later become task relevant; question-aware selection avoids this limitation but requires the query to arrive after the context.

**What changes before the next rounding step?** For each token, the first layer projects its key from the token’s input before attending to earlier tokens. In deeper layers that input already reflects attention to the prefix. Altering the prefix can therefore change a later key even if we store that key at full precision. To isolate this effect, we ran Mistral-7B-Instruct-v0.2 on 30 PG-19 books with the same four-bit rounding rule applied at different times. Before each rounding step we compared the newly computed keys with those from the unchanged run. As a control we repeatedly rounded prefixes of the completed cache without processing new tokens.

With rounding every 512 tokens, the mean relative change in new keys was 1.81% (95% interval 1.77–1.87%). It was zero in the first layer and averaged 2.04% in the last four layers (Figure 2). Rounding every 2,048 tokens instead gave a mean change of 1.56% across layers. The average loss difference from rounding once was $-0.000139$ nats per token (95% interval $[-0.000807, 0.000542]$). Thus the effect on the internal state was measurable even where loss alone did not distinguish the schedules. This experiment used FP16 storage throughout (Appendix M.4).

**Comparison at the same retained memory.** On 180 questions from 60 scientific papers in QASPER (Dasigi et al., 2021), we matched retained bytes to the actual storage used by native KIVI (Liu et al., 2024b). At the four-bit budget of about 268 MiB, answer F1 was 0.133 for our question-aware selector, 0.083 for upstream SnapKV (Li et al., 2024), 0.146 for uniform spacing and 0.174 for KIVI. The complete cache scored 0.171 at 839 MiB. Invalid outputs and runs reaching the cap score zero. The selector outscored the tested SnapKV implementation (Holm-adjusted $p = 0.0165$), which expands eight KV heads to 32 in storage. This leaves room for fewer positions at the same byte budget. The comparison therefore depends on implementation as well as selection. At the tighter 163 MiB budget, two-bit KIVI outscored our selector by 0.074 ($p = 0.0017$ after adjustment). The selector requires a full-cache probe, so its peak memory can remain close to that of the complete cache (Appendix M.1). Appendix N evaluates a separate local implementation of KVQuant design choices on three Llama and Qwen checkpoints using QASPER and MuSiQue.

Figure 2: Transformation timing on 30 PG-19 books at 4K and 16K prefixes. (A,B) Relative $L_2$ drift of newly projected keys before quantization, by transformer layer and by 512-token chunk along a 16K prefix. Layer zero takes only embeddings as input and has zero drift. Repeating quantization on a fixed cache performs no new prefix projections. (C) Change in mean negative log likelihood over 512 target tokens relative to the unchanged cache. Error bars give unadjusted 95% paired-book bootstrap intervals.

### 5.2 THE CACHE AS A MESSAGE: CROSS-CONTEXT TRANSFER

How much state is sufficient for another computation to retrieve a designated fact? Following the idea of passing KV state between computations (Zou et al., 2026), we first process all 32,768 tokens of a document containing a five-digit value at a chain depth of about 126. We use the target question to score positions in the completed cache. The answering pass receives the question and selected entries, without the document tokens (Llama-3.1-8B-Instruct, 20 trials). The transmitted entries retain their keys, values, and RoPE rotations, with attention-sink positions always included. We compare question-aware salience with SnapKV-style per-head selection (Li et al., 2024), and use matched-bandwidth random and recency controls at 167 positions. A re-indexed condition tests whether the selected state can be moved out of the producer’s original positional coordinate frame. Table 2 reports the results.

The shared-position selector recovered the fact in all twenty trials with 36 positions, or 0.11% of the cache. At 20 positions it succeeded in 19 trials and retained a median of five of the roughly thirteen needle tokens. Random and recency controls with 167 positions both scored 0/20.

**What does a smaller cache save?** A separate reproduction used six documents across twenty trials and recovered all twenty answers with 36 positions (Appendix L). Each position stores 131,072 bytes of keys and values plus an eight-byte index. Selection reduced retained storage from about 4 GiB to 4,718,880 bytes (4.50 MiB). Yet the original 32,768 token IDs require only 128 KiB at four bytes each. Even this sparse cache is about $36\times$ larger than the token sequence. If all that is needed is the five-digit answer, its ASCII representation takes just five bytes before framing. This experiment measures how much state suffices for retrieval after the question is known. It requires building and probing the full cache first.

Table 2: Cache-as-message retrieval in the original Llama-3.1-8B-Instruct study ($T=32{,}768$, depth ${\sim}126$, $N=20$). All methods first process the full document. The answering pass receives the listed KV entries and the question, without the document text. “Coverage” is the median number of the needle’s ${\sim}13$ tokens transmitted. For $N=20$, Wilson 95% bounds are [84%, 100%] for 20/20 and [0%, 16%] for 0/20. An earlier $N=10$ run agrees on all overlapping conditions.<sup>†</sup> SnapKV retains different positions per (layer, head); the median across 256 retained sets contains zero needle tokens despite successful transfer.

| Selection method | Positions | Correct | Coverage |
|---|---|---|---|
| full cache | 32,768 | 20/20 | 12 |
| question-aware, $f=0.005$ | 167 | 20/20 | 12 |
| question-aware, $f=0.002$ | 69 | 20/20 | 11 |
| question-aware, $f=0.001$ | 36 | 20/20 | 9 |
| question-aware, $f=0.0005$ | 20 | 19/20 | 5 |
| SnapKV per-head, $f=0.005$ | 167 | 20/20 | $-$<sup>†</sup> |
| SnapKV per-head, $f=0.0005$ | 20 | 20/20 | $-$<sup>†</sup> |
| compacted question-aware, $f=0.005$ | 167 | 20/20 | 12 |
| random, $f=0.005$ | 167 | 0/20 | 0 |
| recency, $f=0.005$ | 167 | 0/20 | 0 |

**Which positions matter?** The effect is not specific to our shared-position selector. SnapKV-style selection, using per-layer, per-head max-pooled top-$k$ question attention (Li et al., 2024), achieves 20/20 transfer down to a 20-position budget. Its retained positions vary across heads. The median of the 256 (layer, head) retained sets contains no needle tokens even though transfer remains perfect. This is consistent with relevant information being concentrated in a subset of retrieval heads rather than across heads.

We also tested a change in positional coordinates. If selected position $p_i$ is moved to index $i \in \{0, \dots, 166\}$, its RoPE angle changes by $\Delta_i = (i - p_i)\omega$ for each rotary frequency $\omega$. Rotating its key by this difference, $k'_i = k_i \cos \Delta_i + \mathrm{rotate\_half}(k_i) \sin \Delta_i$, and placing the question at position 167 preserves 20/20 retrieval. Thus selected KV state can be re-addressed into a new position budget before being consumed. The original report also describes a ten-trial paraphrase test for which we could not recover the original outputs. The selected message preserves only about half of the document’s general language-modeling signal (Appendix H), indicating that the sparse state is task specific rather than a general replacement for the full cache.

In the original Qwen2.5-7B test even the complete cache failed in half the trials. Its sparse results therefore do not isolate the effect of selection (Appendix E). The next experiments test different questions with separate models and protocols.

**Can a fixed state answer a different question?** On the same 60 QASPER papers as the compression study, we built one Mistral cache per paper and reused a quarter of the document positions for two questions per paper withheld during selection. We scored the answer text and the supporting paragraphs cited by the model separately.

Table 3: Reusing a document for 120 questions withheld during selection. The first three methods prepare the document before seeing either question. BM25 instead retrieves text for each question. A capped or malformed response scores zero.

| Input to the answering model | Answer F1 | Evidence F1 |
|---|---|---|
| Complete document cache | 0.165 | 0.215 |
| 25% selected by document attention | 0.137 | 0.125 |
| 25% selected at uniform intervals | 0.153 | 0.123 |
| BM25 passages (up to 16 KiB) | 0.136 | 0.222 |

Selecting by document attention reduced the accuracy of evidence retrieval (Table 3). For document attention versus the complete cache, the difference in answer F1 was $-0.028$ (95% interval $[-0.074, 0.016]$), while the difference in evidence F1 was $-0.090$ ($[-0.155, -0.023]$). On the 80 questions for which both methods returned valid outputs, answer F1 was 0.189 versus 0.198, yet evidence F1 was 0.135 versus 0.274. Thus invalid responses alone cannot explain the evidence gap. This secondary comparison covers 51 papers and is conditional on both methods succeeding at the output format (Appendix M.2).

### 5.3 REUSING A DOCUMENT AND RESUMING A COMPUTATION

A complete cache can be transferred at two different points. Before a question is asked, it represents a document that can serve many readers. We tested this with Qwen3-8B (Yang et al., 2025) on QASPER (Dasigi et al., 2021). The receiving process never read the original document. For twelve questions across five papers, its continuations matched those from processing the full document locally. All 24 additional paraphrases also matched. These paraphrases were fixed after the original questions had been evaluated (Appendix J).

After a question has been asked and generation has begun, the cache represents a particular unfinished computation. We used conventional KV checkpoint restoration to test this use of the framework. We saved the state after 256 generated tokens, including the information needed to resume sampling. Across the five pilot papers and fourteen additional completed papers, restoration reproduced all 42 continuations exactly. Each match requires identical tokens, final text, stop condition and random-number generator state. In the expansion, fourteen of fifteen prospectively selected papers completed (30 of 33 registered questions). One paper reached the prespecified 2,048-token cap before the receiving comparisons. We retained it in the registration and did not replace it.

Table 4: Finishing the same 30 continuations across the fourteen completed expansion papers on an H100, with the model already loaded. Exact replay uses the original processing schedule. Matches count identical continuations of the original run, not correct answers. Times are summed across the completed papers. Estimated costs apply the recorded rental rate of $3.49 per GPU-hour to receiving time only.

| Method | Matches | Receiving time (s) | Estimated USD |
|---|---|---|---|
| Exact text replay (baseline) | 30/30 | 383.33 | 0.37162 |
| Fast chunked text replay | 13/30 | 237.66 | 0.23040 |
| KV checkpoint restoration | 30/30 | 227.44 | 0.22050 |

Receiving time includes restoring the checkpoint or reconstructing the state from text, then finishing generation. Exact replay processes the document in 512-token chunks and replays generated tokens one by one. Fast replay processes the transcript in chunks as well. Restoration was faster than original-schedule replay on each completed expansion paper. Giving each paper the same weight, the geometric mean of their time ratios corresponds to a 47.85% reduction (95% paired-paper bootstrap interval 40.33–55.76%). Summing the measured seconds gives a 40.67% reduction (Table 4). Checkpoint and exact replay both scored 0.446 answer F1 and 0.307 evidence F1 when averaged across papers. Fast replay can produce a different but correct answer, and its timing difference from restoration was inconclusive.

**When is it worth moving a checkpoint?** For a paper session let $D = T_{\mathrm{replay}} - T_{\mathrm{restore}}$ denote the time saved on the receiver relative to exact replay. If preparation and transfer are serial, restoration reduces elapsed time only when its _additional_ overhead over sending text is less than $D$. Across the fourteen completed sessions, the median $D$ was 10.84 s (range 5.23–16.85 s). Each session includes one to three questions, with the document processed once per text method.

We measured complete delivery separately on one previously evaluated question using two H100s. Both models were loaded. Finishing on the sender and relaying the answer took 33.17 s, sending text and replaying it exactly took 38.76 s, and transferring the checkpoint took 43.40 s. The checkpoint required 1.32 GB of application data compared with 37,852 bytes for replay. Both reproduced all 1,247 remaining tokens and all checked logits. Fast replay took 14.79 s and produced a different continuation (Appendix K). In this test the checkpoint preserved the computation across devices but gave no end-to-end speed advantage.

## 6 CONCLUSION AND OUTLOOK

KV-Fold treats a pretrained transformer’s KV cache as explicit computational state. Keeping it unchanged gives a reference against which we can trace the effects of modifying it. With the same rounding rule, changing the cache during prefill altered the keys computed for later tokens. After prefill, the same rule could change only the stored representation of those prefix keys. The distinction would have been hard to see from average language-modeling loss alone.

The desired output determines the comparison. A selected cache can preserve a fact once the question is known. When reusing a document, the ability to cite evidence for a new question provides a more demanding test. When resuming generation, a different but correct answer can still fail to reproduce the interrupted computation. Restoring a checkpoint avoided sequential replay while preserving the sampled continuation. In our two-device test, relaying the finished answer took less time than transferring the checkpoint.

The next question is whether a bounded cache can preserve evidence for future questions while it is being built. The two-tier proposal in Appendix C.9 would promote positions based on accumulated attention. Its value depends on which passages readers will need later and how much memory the selection process itself consumes.

## LIMITATIONS

Our equivalence result assumes deterministic causal computation. The sparse attention bounds apply to one attention interface, and the synthetic retrieval tests make the target unusually explicit. The QASPER comparisons use selected training-split papers, with overlapping papers across the Mistral studies. Invalid outputs affect the measured scores. The checkpoint interval describes variation across completed papers, with one timing per method and paper in the expansion. A single two-device comparison cannot establish deployment performance. The models, precisions and memory budgets differ across studies, so absolute scores and times should be compared within each protocol.

## REPRODUCIBILITY STATEMENT

Proposition 1 is proved in Section 3. The evaluation protocols, including the corrected chained-evaluation harness and its cache-length assertion, are described in Appendices D, E, and F. The ancillary tables provide per-paper receiving times, question-level scores for cache compression, reuse and the local adapter comparison, and the measurements of construction memory and quantization timing. Appendices K and M specify the populations, timing boundaries, statistical procedures, and treatment of incomplete outputs in the expanded studies.

## REFERENCES

- A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. Gulavani, A. Tumanov, and R. Ramjee. Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve. In _OSDI_, pp. 117–134, 2024.

- Amey Agrawal, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, and Ramachandran Ramjee. SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills. _arXiv preprint arXiv:2308.16369_, 2023.

- Y. Bai, X. Lv, J. Zhang, H. Lyu, J. Tang, Z. Huang, Z. Du, X. Liu, A. Zeng, L. Hou, Y. Dong, J. Tang, and J. Li. LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding. In _ACL_, pp. 3119–3137, 2024. doi: 10.18653/v1/2024.acl-long.172.

- L. Brito and C. Baquero. When Latent Agents Lie: KV-Cache Integrity in Multi-Agent LLM Collaboration. _arXiv preprint arXiv:2606.28958_, 2026.

- A. Bulatov, Y. Kuratov, and M. Burtsev. Recurrent Memory Transformer. In _NeurIPS_, volume 35, 2022. doi: 10.52202/068431-0805.

- Z. Cai, Y. Zhang, B. Gao, Y. Liu, Y. Li, T. Liu, K. Lu, W. Xiong, Y. Dong, J. Hu, and W. Xiao. PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling. In _COLM_, 2025.

- A. Chevalier, A. Wettig, A. Ajith, and D. Chen. Adapting Language Models to Compress Contexts. In _EMNLP_, pp. 3829–3846, 2023. doi: 10.18653/v1/2023.emnlp-main.232.

- Z. Dai, Z. Yang, Y. Yang, J. Carbonell, Q. Le, and R. Salakhutdinov. Transformer-XL: Attentive Language Models beyond a Fixed-Length Context. In _ACL_, pp. 2978–2988, 2019. doi: 10.18653/v1/P19-1285.

- T. Dao. FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. In _ICLR_, 2024.

- Pradeep Dasigi, Kyle Lo, Iz Beltagy, Arman Cohan, Noah A. Smith, and Matt Gardner. A dataset of information-seeking questions and answers anchored in research papers. In _Proceedings of NAACL-HLT_, pp. 4599–4610, 2021. doi: 10.18653/v1/2021.naacl-main.365.

- Anshu Dubey, Katie Antypas, Murali K. Ganapathy, Lynn B. Reid, Katherine Riley, Dan Sheeler, Andrew Siegel, and Klaus Weide. Extensible component-based architecture for FLASH, a massively parallel, multiphysics simulation code. _Parallel Computing_, 35(10–11):512–522, 2009. doi: 10.1016/j.parco.2009.08.001.

- T. Fu, Z. Min, H. Zhang, J. Yan, G. Dai, W. Ouyang, and Y. Wang. Cache-to-Cache: Direct Semantic Communication Between Large Language Models. In _ICLR_, 2026.

- S. Ge, Y. Zhang, L. Liu, M. Zhang, J. Han, and J. Gao. Model Tells You What to Discard: Adaptive KV Cache Compression for LLMs. In _ICLR_, 2024.

- Jean-Christophe Golaz, Peter M. Caldwell, Luke P. Van Roekel, Mark R. Petersen, et al. The DOE E3SM Coupled Model Version 1: Overview and Evaluation at Standard Resolution. _Journal of Advances in Modeling Earth Systems_, 11(7):2089–2129, 2019. doi: 10.1029/2018MS001603.

- A. Grattafiori, A. Dubey, A. Jauhri, et al. The Llama 3 Herd of Models. _arXiv preprint arXiv:2407.21783_, 2024.

- Albert Gu and Tri Dao. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. In _First Conference on Language Modeling (COLM)_, 2024.

- Albert Gu, Karan Goel, and Christopher Ré. Efficiently Modeling Long Sequences with Structured State Spaces. In _International Conference on Learning Representations (ICLR)_, 2022.

- Chi Han, Qifan Wang, Hao Peng, Wenhan Xiong, Yu Chen, Heng Ji, and Sinong Wang. LM-Infinite: Zero-Shot Extreme Length Generalization for Large Language Models. In _Proceedings of NAACL-HLT (Volume 1: Long Papers)_, pp. 3991–4008, 2024. doi: 10.18653/v1/2024.naacl-long.222.

- Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh, Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, and Amir Gholami. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. In _Advances in Neural Information Processing Systems_, volume 37, 2024. doi: 10.52202/079017-0040.

- Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. RULER: What’s the Real Context Size of Your Long-Context Language Models? In _First Conference on Language Modeling (COLM)_, 2024.

- DeLesley Hutchins, Imanol Schlag, Yuhuai Wu, Ethan Dyer, and Behnam Neyshabur. Block-Recurrent Transformers. In _Advances in Neural Information Processing Systems_, volume 35, 2022.

- Greg Kamradt. Needle In A Haystack. GitHub repository, `https://github.com/gkamradt/needle-in-a-haystack`, 2023.

- Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W. Lee, Sangdoo Yun, and Hyun Oh Song. KVzip: Query-agnostic KV cache compression with context reconstruction. In _Advances in Neural Information Processing Systems_, volume 38, 2025. doi: 10.52202/085713-5585.

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_, 2023. doi: 10.1145/3600006.3613165.

- Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and Deming Chen. SnapKV: LLM Knows What You are Looking for Before Generation. In _Advances in Neural Information Processing Systems_, volume 37, 2024. doi: 10.52202/079017-0722.

- Yuhan Liu, Hanchen Li, Yihua Cheng, Siddhant Ray, Yuyang Huang, Qizheng Zhang, Kuntai Du, Jiayi Yao, Shan Lu, Ganesh Ananthanarayanan, Michael Maire, Henry Hoffmann, Ari Holtzman, and Junchen Jiang. CacheGen: KV cache compression and streaming for fast large language model serving. In _Proceedings of the ACM SIGCOMM 2024 Conference_, 2024a. doi: 10.1145/3651890.3672274.

- Zichang Liu, Aditya Desai, Fangshuo Liao, Weitao Wang, Victor Xie, Zhaozhuo Xu, Anastasios Kyrillidis, and Anshumali Shrivastava. Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time. In _Advances in Neural Information Processing Systems_, volume 36, 2023. doi: 10.52202/075280-2279.

- Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, and Xia Hu. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. In _Proceedings of the 41st International Conference on Machine Learning_, volume 235 of _Proceedings of Machine Learning Research_, pp. 32332–32344, 2024b.

- Mistral AI. Mistral-7B-Instruct-v0.2 model card, 2023. URL `https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2`.

- M. C. Mozer, S. A. Siddiqui, D. Sawyer, S. Sanyal, and R. Liu. Recirculation. _arXiv preprint arXiv:2608.17981_, 2026a.

- Michael C. Mozer, Shoaib Ahmed Siddiqui, and Rosanne Liu. The Topological Trouble With Transformers. _arXiv preprint arXiv:2604.17121_, 2026b.

- N. Muennighoff, L. Soldaini, D. Groeneveld, K. Lo, J. Morrison, S. Min, W. Shi, P. Walsh, O. Tafjord, N. Lambert, Y. Gu, S. Arora, A. Bhagia, D. Schwenk, D. Wadden, A. Wettig, B. Hui, T. Dettmers, D. Kiela, A. Farhadi, N. A. Smith, P. W. Koh, A. Singh, and H. Hajishirzi. OLMoE: Open Mixture-of-Experts Language Models. In _ICLR_, 2025.

- T. Munkhdalai, M. Faruqui, and S. Gopal. Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention. _arXiv preprint arXiv:2404.07143_, 2024.

- J. W. Rae, A. Potapenko, S. M. Jayakumar, C. Hillier, and T. P. Lillicrap. Compressive Transformers for Long-Range Sequence Modelling. In _ICLR_, 2020.

- J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu. RoFormer: Enhanced Transformer with Rotary Position Embedding. _Neurocomputing_, 568:127063, 2024. doi: 10.1016/j.neucom.2023.127063.

- Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, and Ashish Sabharwal. MuSiQue: Multihop questions via single-hop question composition. _Transactions of the Association for Computational Linguistics_, 10:539–554, 2022. doi: 10.1162/tacl_a_00475.

- M. Valiev, E. J. Bylaska, N. Govind, K. Kowalski, T. P. Straatsma, H. J. J. Van Dam, D. Wang, J. Nieplocha, E. Apra, T. L. Windus, and W. A. de Jong. NWChem: A Comprehensive and Scalable Open-Source Solution for Large Scale Molecular Simulations. _Computer Physics Communications_, 181(9):1477–1489, 2010. doi: 10.1016/j.cpc.2010.04.018.

- Y. Wu, M. N. Rabe, D. Hutchins, and C. Szegedy. Memorizing Transformers. In _ICLR_, 2022.

- G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis. Efficient Streaming Language Models with Attention Sinks. In _ICLR_, 2024.

- A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, et al. Qwen2.5 Technical Report. _arXiv preprint arXiv:2412.15115_, 2024a.

- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, et al. Qwen3 technical report. _arXiv preprint arXiv:2505.09388_, 2025.

- Y. Yang, Z. Cao, Q. Chen, L. Qin, D. Yang, H. Zhao, and Z. Chen. KVSharer: Efficient Inference via Layer-Wise Dissimilar KV Cache Sharing. _arXiv preprint arXiv:2410.18517_, 2024b.

- Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, and Junchen Jiang. CacheBlend: Fast large language model serving for RAG with cached knowledge fusion. In _Proceedings of the Twentieth European Conference on Computer Systems_, pp. 94–109, 2025. doi: 10.1145/3689031.3696098.

- Z. Zhang, Y. Sheng, T. Zhou, T. Chen, L. Zheng, R. Cai, Z. Song, Y. Tian, C. Ré, C. Barrett, Z. Wang, and B. Chen. H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models. In _NeurIPS_, 2023.

- Jiaru Zou, R. Qiu, G. Li, X. Yang, K. Tieu, P. Lu, K. Shen, H. Tong, Y. Choi, J. He, James Zou, M. Wang, and L. Yang. Latent Collaboration in Multi-Agent Systems. In _ICML_, 2026.

Table 5: Matched-pipeline drift ($\mathrm{NLL}_{\mathrm{KV\text{-}Fold}} - \mathrm{NLL}_{\mathrm{FULL}}$) on PG-19 for the identity transformation $g = \mathrm{id}$. FULL is one forward over $T$ tokens and KV-Fold is the chunked fold at $C = 256$. Both use the same attention backend, decoder invocation and fp32 chunked cross-entropy. Maximum chain depth is $T/C - 1$. The original report includes no single-shot reference at Llama $T = 128$K.

| Model | $T$ | max depth | drift (nats) |
|---|---|---|---|
| OLMoE-1B-7B (Muennighoff et al., 2025) | 2K | 7 | $+0.0017$ |
| OLMoE-1B-7B | 4K | 15 | $+0.0018$ |
| Qwen2.5-7B-Instruct (Yang et al., 2024a) | 8K | 31 | $-0.0005$ |
| Qwen2.5-7B-Instruct | 16K | 63 | $+0.0001$ |
| Qwen2.5-7B-Instruct | 32K | 127 | $+0.0007$ |
| Llama-3.1-8B-Instruct (Grattafiori et al., 2024) | 16K | 63 | $+0.0011$ |
| Llama-3.1-8B-Instruct | 32K | 127 | $+0.0002$ |
| Llama-3.1-8B-Instruct | 64K | 255 | $-0.0000$ |

## APPENDIX OVERVIEW

Appendix B supports the scaling results of Section 4, detailing the originally reported feasibility frontier between single-shot SDPA and identity KV-Fold on a 40 GB A100, along with decode rates, amortization thresholds, and effective throughput in Appendix B.1. Appendix C supports Section 5 with protocols and full results for per-step quantization, question-aware salience, the empirical query-blind selection floor, selective preservation, and the proposed two-tier constant-memory design of Appendix C.9. Appendix D documents the evaluation pitfall that produced a spurious drift plateau in an earlier measurement, its forensic attribution, and the corrected protocol underlying Section 3. Appendix E details the cross-context transfer experiments of Section 5, including selector comparisons, position compaction, paraphrase and continuation-NLL evaluations, and the status of cross-architecture replication.

Appendix I gives the attention results and proofs. Appendices J and K describe document reuse and exact continuation. Appendix L reports the replication and implementation checks. The controlled comparisons of compression, evidence retrieval, construction memory and transformation timing appear in Appendix M, followed by the local adapter comparison in Appendix N.

## A RELATED WORK

PagedAttention allocates and shares cache blocks (Kwon et al., 2023). Sarathi-Serve interleaves prefill chunks with decoding (Agrawal et al., 2024). Within a single sequence, carrying the unmodified cache between chunks is the identity case of KV-Fold (Proposition 1). KV-cache compression methods evict, prune, share, or quantize cached state (Zhang et al., 2023; Liu et al., 2023; Li et al., 2024; Cai et al., 2025; Ge et al., 2024; Liu et al., 2024b; Hooper et al., 2024; Yang et al., 2024b), while streaming methods retain initial tokens and a recent window (Xiao et al., 2024; Han et al., 2024). Our experiments instead apply transformations to carried KV state across repeated chunk transitions and evaluate their effect on exact long-range retrieval.

Recurrent and learned-memory transformers introduce or train a carried state (Dai et al., 2019; Bulatov et al., 2022; Chevalier et al., 2023; Munkhdalai et al., 2024), whereas KV-Fold uses the pretrained model’s own KV cache without architectural changes or additional training. Using the distinction between depth and sequence steps in Mozer et al. (2026b), we view the identity fold as a reorganization of existing causal dependencies. Changing the carried state can introduce new dependencies. Recirculation (Mozer et al., 2026a) feeds information from later layers back into the processing of subsequent tokens without retraining the model.

LatentMAS (Zou et al., 2026) passes KV working memory between agents, Cache-to-Cache (Fu et al., 2026) learns a projection for transferring cache state between models, and Brito & Baquero (2026) study the integrity of full KV caches passed from specialists to a coordinator. Our cross-context experiments use no learned transfer mechanism and instead measure how little selected KV state is sufficient for a consumer to recover task-relevant information.

## B THE OPERATIONAL FRONTIER FOR SINGLE-SHOT SDPA AND KV-FOLD

The original study reported the following comparison between single-shot SDPA and identity KV-Fold on a 40 GB A100. The original execution logs for the 128K comparison remain unavailable. We preserve the reported measurements and distinguish them from the subsequent physical-GPU experiments.

For each $T \in \{32{,}768, 65{,}536, 98{,}304, 131{,}072\}$, we run a single SDPA forward over a PG-19 window on Llama-3.1-8B-Instruct with `use_cache=True` and the same SDPA backend used by KV-Fold. We report peak GPU memory, wall-clock for the transformer forward, and per-token NLL on the same window. NLL is computed with a chunked LM head, producing logits for 2,048 positions at a time, to avoid materializing the full $T \times \text{vocabulary}$ logits tensor.

**Results.** Table 6 summarizes the original measurements. Single-shot SDPA completes at $T \in \{32\text{K}, 64\text{K}, 96\text{K}\}$, with increasing peak memory and wall-clock. The original report attributes the single-shot failure at $T = 128$K to running out of memory while attempting to allocate an additional 3.50 GB tensor with approximately 38 GB already allocated. It identifies the limiting allocation as an FFN intermediate: at $T = 128$K, the gate and up projections have shape $[T, 14{,}336]$, requiring approximately 3.5 GiB each in bf16, on top of model weights and the in-progress KV cache.

Table 6: Single-shot SDPA versus identity KV-Fold at matched $T$ on Llama-3.1-8B-Instruct using a 40 GB A100. The original report gives single-shot peak memory, wall-clock and NLL. KV-Fold peak memory and wall-clock are from the main scaling experiment. Single-shot wall-clock measures the transformer forward; KV-Fold wall-clock is cumulative across chunks. NLL is averaged over three PG-19 windows. The original execution records for the 128K/40 GB comparison remain unavailable.

| $T$ | chunked peak | chunked wall | single peak | single wall | single NLL | status |
|---|---|---|---|---|---|---|
| 32K | 21.00 GB | 13.2 s | 24.27 GB | 4.2 s | 2.199 | OK |
| 64K | 25.86 GB | 44.9 s | 32.48 GB | 9.9 s | 2.306 | OK |
| 96K | 30.72 GB | 96.9 s | 40.68 GB | 19.3 s | 2.339 | OK |
| 128K | 35.57 GB | 171.3 s | $-$ | $-$ | $-$ | OOM |

**Interpretation.** Three observations follow.

First, the original study placed the single-shot feasibility boundary between the tested 96K and 128K points. Its account attributes the failure to FFN intermediate activations.

Second, where both paths fit, identity KV-Fold uses less peak working memory. At $T \in \{32\text{K}, 64\text{K}, 96\text{K}\}$, single-shot prefill uses approximately 3–10 GB more peak memory at matched $T$. The difference arises because FFN intermediates scale with the full sequence length in the single-shot path but only with chunk size ($C = 256$) under KV-Fold.

Third, single-shot prefill is substantially faster where it fits. At $T = 96$K, it completes in 19.3 s compared with 96.9 s for KV-Fold, a roughly $5\times$ difference. In this comparison, chunking traded prefill speed for a lower peak allocation.

**Hardware dependence.** The original 96K–128K interval is specific to the reported hardware, model and implementation. The operating point must be measured separately on other devices.

### B.1 DECODE AMORTIZATION AT THE OPERATIONAL FRONTIER

The prefill cost in Table 6 is paid once per request; the resulting KV cache is then reused during autoregressive decode. The contribution of prefill to end-to-end latency therefore depends on response length. We characterize this amortization at each tested operating point, with particular attention to $T = 128$K, where the original study reported that only the chunked prefill completed.

**Setup.** For each $T \in \{32\text{K}, 64\text{K}, 96\text{K}, 128\text{K}\}$, we run identity KV-Fold prefill ($C = 256$) and single-shot SDPA prefill where it fits. We then greedy-decode 500 tokens from the resulting cache and record per-step wall-clock. Decode latency depends on the final cache size and decoding kernel, not on the route used to construct that cache.

**Decode is independent of the prefill route.** At each $T$ where both prefills complete, measured per-token decode latencies agree within measurement resolution (Table 7). This is expected because both methods produce the same final KV state up to the numerical residual characterized in Section 3, after which decode uses the same cache representation and kernel. Variation across $T$ reflects the increasing cost of reading a larger cache.

Table 7: Per-token decode latency after prefill on Llama-3.1-8B using a 40 GB A100. Values are medians over 500 decoded tokens. Identity KV-Fold and single-shot prefill agree within measurement resolution wherever both fit; variation across $T$ reflects cache-size scaling. The 128K row is from the original report.

| $T$ | KV-Fold ms/tok | single-shot ms/tok | cache size |
|---|---|---|---|
| 32K | 36.3 | 36.1 | 4.29 GB |
| 64K | 37.5 | 37.5 | 8.59 GB |
| 96K | 46.8 | 46.8 | 12.88 GB |
| 128K | 56.1 | OOM | 17.18 GB |

**Amortization thresholds.** If prefill takes time $P$ and decoding costs $D$ seconds per token, the decode length at which prefill contributes a fraction $p$ of total wall-clock is

$$N = \frac{P}{D}\left(\frac{1}{p} - 1\right).$$

Table 8 reports the corresponding thresholds for $p \in \{0.50, 0.25, 0.10\}$. The reported thresholds are approximate and correspond to the prefill times in Table 9, which differ from the scaling measurements in Table 6. The calculation holds the median decode time over 500 tokens fixed as the response grows.

Table 8: Decode length at which prefill accounts for 50%, 25%, or 10% of total wall-clock, computed from measured prefill and decode times. “OOM” indicates infeasible single-shot prefill. The 128K entries use the original reported measurements.

| Method, $T$ | 50% threshold | 25% threshold | 10% threshold |
|---|---|---|---|
| KV-Fold, 32K | 386 tok | 1,159 tok | 3,477 tok |
| KV-Fold, 64K | 1,197 tok | 3,593 tok | 10,779 tok |
| KV-Fold, 96K | 2,042 tok | 6,128 tok | 18,384 tok |
| KV-Fold, 128K | 2,932 tok | 8,798 tok | 26,396 tok |
| single-shot, 32K | 99 tok | 298 tok | 895 tok |
| single-shot, 64K | 263 tok | 790 tok | 2,370 tok |
| single-shot, 96K | 408 tok | 1,225 tok | 3,675 tok |
| single-shot, 128K | OOM | OOM | OOM |

At $T = 128$K, the estimated prefill share falls below 25% after approximately 8,800 decoded tokens and below 10% after approximately 26,000. These are extrapolations beyond the model’s nominal context window. Thus responses of hundreds to a few thousand tokens remain substantially prefill-dominated at this operating point.

**Effective throughput at a fixed decode budget.** For a 1,024-token response, we compute end-to-end effective throughput as

$$\frac{1024}{t_{\text{prefill}} + 1024\, t_{\text{decode/token}}}.$$

Table 9 reports the result.

**Interpretation.** At $T \le 96$K, where both methods fit, single-shot SDPA gives 1.27, 1.73 and 2.14 times the end-to-end throughput of chunked prefill at 32K, 64K and 96K, respectively, for a 1,024-token response, with the difference arising primarily from prefill. At $T = 128$K, the original study reports approximately 4.6 decoded tokens/s for identity KV-Fold and lists the single-shot prefill as out of memory. These estimates characterize the latency–memory trade-off rather than establishing a throughput advantage for fold-style execution.

Table 9: Estimated end-to-end throughput for a 1,024-token decode on Llama-3.1-8B using a 40 GB A100. Total time includes prefill and decode. The 128K entries use the original reported measurements.

| Method, $T$ | prefill | decode/tok | total | eff tok/s |
|---|---|---|---|---|
| KV-Fold, 32K | 14.0 s | 36.3 ms | 51.2 s | 19.98 |
| KV-Fold, 64K | 44.9 s | 37.5 ms | 83.3 s | 12.29 |
| KV-Fold, 96K | 95.5 s | 46.8 ms | 143.4 s | 7.14 |
| KV-Fold, 128K | 164.7 s | 56.1 ms | 222.2 s | 4.61 |
| single-shot, 32K | 3.6 s | 36.1 ms | 40.5 s | 25.28 |
| single-shot, 64K | 9.9 s | 37.5 ms | 48.2 s | 21.22 |
| single-shot, 96K | 19.1 s | 46.8 ms | 67.0 s | 15.29 |
| single-shot, 128K | OOM | OOM | OOM | OOM |

**Multi-request serving is not measured here.** Chunked prefill can also support multi-request serving, where chunks of one request are interleaved with decode steps from another, as in Sarathi-Serve (Agrawal et al., 2024). We do not evaluate that setting here; doing so would require a serving-system benchmark rather than the single-request measurements used in this work.

## C SELECTIVE KV-CACHE QUANTIZATION WITH QUESTION-AWARE SALIENCE

In the terminology of Section 5, this appendix studies nonidentity transformations of the carried KV state, with emphasis on precision reduction and selective preservation. Section 5 shows that uniform per-step quantization degrades retrieval gradually: `int8` retains 13/14 = 93% and `int4` retains 24/33 = 73% across the $T = 128$K retrieval sweep, while more aggressive perturbations degrade more sharply. Here we characterize this behavior in greater detail and study selective per-step quantization, which preserves a subset of cache positions at full precision while quantizing the remainder using a question-aware salience signal.

The motivation is that uniform quantization leaves measurable headroom at low bit widths. If positions most relevant to the eventual query can be localized, preserving those positions at full precision may improve retrieval while leaving most of the cache quantized.

We use an LSTM-gate analogy only to organize these interventions. Precision allocation acts like an output-style gate over retained state, while the two-tier design of Appendix C.9 additionally introduces retention and eviction decisions analogous to input and forget gates. These are functional analogies rather than architectural equivalences: the transformer is unchanged and no additional parameters are trained.

Figure 3: Retrieval at depth 511 in the original Llama-3.1-8B study. The horizontal axis assumes ideal bit packing without metadata. Rounding was simulated in full storage. The ring marks the unchanged cache in the main sweep. The StreamingLLM point comes from a separate three-trial stress test in which the unchanged cache scored 2/3 (Appendix G).

### C.1 QUANTIZATION PROTOCOL

We use per-token symmetric round-trip quantization. For each cache position with key or value vector $z \in \mathbb{R}^{d_{\text{head}}}$ in bfloat16, we compute in fp32

$$s = \frac{\max\{10^{-8}, \max_j |z_j|\}}{L}, \qquad L = 2^{n-1} - 1,$$

where $L = 7$ for $n = 4$ and $L = 3$ for $n = 3$. The quantized representation is

$$\hat{z} = s \cdot \operatorname{clamp}\bigl(\operatorname{round}(z/s), -L, L\bigr),$$

cast back to bfloat16 storage. Each row of $d_{\text{head}} = 128$ elements shares one scale. K and V are quantized independently with separate scales. Quantization is applied after RoPE rotation because the cache stores post-rotation keys.

This is simulated quantization: round-trip conversion reproduces the precision loss of an `intn` representation while retaining bf16 storage. It therefore isolates the effect of reduced numerical precision without measuring the memory savings or kernels of a production `intn` KV-cache implementation.

In the per-step protocol, each chunk’s newly appended keys and values are quantized once after its forward pass, except at positions selected for preservation. Later chunks therefore attend to already quantized state, so quantization errors can propagate through subsequent computation. This is the protocol used for the `int8`, `int4`, and `int3` results below.

### C.2 THE BIT-WIDTH SEARCH FOR A PARTIAL-FAILURE REGIME

Selective preservation is most informative at an operating point where uniform quantization has measurable headroom: not so mild that almost all trials succeed, and not so destructive that preserving a subset of positions cannot help. We therefore surveyed bit widths at $T = 4$K and $T = 128$K.

At $T = 4$K, $d = 14$, uniform per-step `int4` retains 5/5 trials, leaving no observed failures to rescue. At the same scale, `int2` retains 0/5, and preserving half of the cache at bf16 also retains 0/5. This suggests that, in this setting, corruption of the quantized fraction can remain large enough to prevent retrieval even when high-salience positions themselves are preserved.

We therefore move to $T = 128$K, where substantially more chunk transitions expose a broader partial-failure regime. At $d = 511$, uniform per-step `int4` retains 7/10 = 70% (Section C.3), while uniform per-step `int3` retains 3/10 = 30% (Section C.4). We use `int3` as the main setting for selective preservation because it leaves substantial room for both rescue and failure.

### C.3 STATISTICAL CHARACTERIZATION OF THE INT4 BASELINE AT $d = 511$

Across the $T = 128$K distance grid, uniform per-step `int4` retains 24/33 = 73%. To characterize the deepest point separately, we run $N = 10$ trials at $d = 511$ with distinct keys, values, and PG-19 windows. `Int4` retains 7/10 = 70% (Wilson 95% CI [40%, 89%]), consistent with the aggregate distance-grid result. At lower distances, it retains 9/9 across $d \in \{1, 127, 255\}$ with three trials at each distance.

These measurements suggest that the observed `int4` failures are concentrated near the deepest tested operating point. Because the uniform `int4` baseline already succeeds on most trials, `int3` provides a more informative regime for studying selective preservation.

### C.4 INT3 AS A PARTIAL-FAILURE REGIME

At $n = 3$ bits, each quantized row uses the seven levels $\{\pm s, \pm 2s, \pm 3s, 0\}$. Cosine similarity between round-tripped `int3` vectors and their bf16 originals is approximately 0.92, compared with approximately 0.99 for `int4`. At $T = 128$K and $d = 511$, uniform per-step `int3` retains 3/10 = 30% (Wilson 95% CI [11%, 60%]). At $d \in \{1, 127, 255\}$, three-trial checks yield 1/3, 1/3, and 2/3, respectively.

The failures are therefore not clearly monotone in chain depth. In particular, retrieval can fail even at $d = 1$, suggesting that local corruption of the needle-bearing representation is sufficient to cause some failures without requiring long-horizon accumulation. We use this regime to test whether preserving query-relevant positions at bf16 can recover part of the lost retrieval accuracy.

### C.5 QUESTION-AWARE SALIENCE AS A LOCALIZATION SIGNAL

To identify cache positions relevant to the query, we compute a post-hoc question-aware salience signal. After completing the bf16 fold, the question tokens are forwarded against the accumulated cache with eager attention and `output_attentions=True`. Per-position salience is the mean attention weight from question tokens to each earlier cache position, averaged across attention heads, query tokens, and layers.

To control transient memory at $T = 128$K, the question is processed in blocks of 16 tokens with `use_cache=True`; afterward, the cache is restored from a snapshot to remove appended question keys and values. The transient peak per block is approximately 2.5 GB.

The resulting signal is highly localized. At $T = 128$K with the needle in chunk 0 ($d = 511$), needle content appears among the highest-salience positions in all $N = 10$ trials (Table 10). This is expected for an oracle-like signal because the eventual question directly identifies the content being sought.

Table 10: Question-aware salience ranks at $T = 128$K, $d = 511$ on Llama-3.1-8B-Instruct over $N = 10$ trials. “Min rank” is the rank of the highest-salience needle token among all 131,072 cache positions.

| Metric | Value |
|---|---|
| Trials with needle in top 0.10% (≤131 of 131,072) | 10/10 |
| Trials with needle in top 1.00% (≤1,310 of 131,072) | 10/10 |
| Median needle min rank | ${\sim}10$ |
| Maximum needle min rank observed | ${\sim}45$ |

The original report also placed a needle token in the top 13 positions in every trial. That claim conflicts with the reported worst rank of about 45, so we omit the tighter threshold.

Two qualifications are important. First, the signal is oracle-like: it uses the eventual question, information unavailable to a selector that must decide what to retain during document processing. It should therefore be viewed as a reference for how well task-relevant positions can be localized once the query is known, not as an upper bound on all possible query-blind methods. Second, it applies naturally to settings where a long context is processed before a trailing question arrives, such as document retrieval or archival QA; it does not directly apply to open-ended streaming settings where retention decisions must be made before the query is known.

### C.6 WHY QUERY-BLIND SALIENCE FALLS SHORT IN THE TESTED SETTING

We also test whether chunk-time attention provides a useful query-blind retention signal. At $T = 4$K, we maintain a fixed bank of $M = 1024$ positions and retain the top-$M$ entries according to attention from the current chunk. Because raw attention exhibits a strong recency bias, we calibrate a recency prior on a held-out PG-19 window and divide the scores by this prior raised to an exponent $\alpha$. Thus $\alpha = 0$ recovers raw attention and $\alpha = 1$ applies the full debiasing correction. We test $\alpha \in \{0, 0.25, 0.50, 0.75, 1.00\}$ at $d \in \{1, 7, 14, 15\}$.

At $d = 7$, every tested value of $\alpha$ yields 1/5 retention (Table 11). The behavior at other distances changes substantially with $\alpha$: raw attention performs best at short distance, while stronger recency correction helps at larger distances. The invariant 1/5 result at $d = 7$ therefore represents an empirical floor for this family of chunk-time attention selectors, not an information-theoretic bound.

Table 11: Eviction-based selection at $T = 4$K with a fixed bank of $M = 1024$ positions and recency-debiased attention scoring. Each cell contains five trials. The $d = 7$ result remains 1/5 for every tested $\alpha$.

| $\alpha$ | $d = 1$ | $d = 7$ | $d = 14$ | $d = 15$ |
|---|---|---|---|---|
| 0.00 | 5/5 | 1/5 | 0/5 | 0/5 |
| 0.25 | 3/5 | 1/5 | 1/5 | 0/5 |
| 0.50 | 0/5 | 1/5 | 1/5 | 1/5 |
| 0.75 | 0/5 | 1/5 | 2/5 | 2/5 |
| 1.00 | 0/5 | 1/5 | 4/5 | 4/5 |

These results suggest a limitation of the tested query-blind signal. Chunk-time queries are generated by the current chunk, not by the eventual question, and therefore need not assign distinctive attention to content that will only become relevant later. Recency correction can change which historical positions are emphasized, but in these experiments it does not reliably separate the needle from neighboring PG-19 content at all depths. This motivates the question-aware signal used above, while leaving open whether stronger query-blind selectors can do better.

### C.7 SELECTIVE PER-STEP QUANTIZATION AT INT3

We next test selective preservation. Starting from the bf16 reference chain, we rank positions by question-aware salience and form a keep-mask covering the top fraction $f$. We then run a fresh per-step `int3` chain. Positions in the keep-mask remain at bf16, while other positions are quantized as they are appended. The mask is shared across all 32 layers for a retained position.

At $f = 0.05$, the mask contains approximately 6,553 of 131,072 positions and includes all needle tokens in every trial. Selective preservation retains 5/10 = 50% at $d = 511$, compared with 3/10 = 30% under uniform `int3` on the same paired trials. Two failures under uniform `int3` are rescued, while no uniformly successful trial is broken. McNemar’s exact two-sided test on the two discordant pairs gives $p \approx 0.50$, so this directional improvement is not statistically significant at $N = 10$.

Increasing the preserved fraction to $f = 0.10$ and $f = 0.25$ raises retention to 6/10 = 60% in both cases. The improvement therefore saturates in this small sample rather than increasing monotonically with the preserved fraction. Moreover, selective preservation can break trials that uniform `int3` retrieves: one such reversal occurs at $f = 0.10$ and two at $f = 0.25$.

Table 12: Per-step quantization retention at $T = 128$K, $d = 511$ on Llama-3.1-8B-Instruct over $N = 10$ paired trials. “Rescues” count trials where uniform `int3` fails but selective preservation succeeds; “breaks” count the reverse.

| Method | retention | Wilson 95% CI | $\Delta$ vs uniform | rescues | breaks |
|---|---|---|---|---|---|
| uniform per-step int4 | 7/10 = 70% | [40%, 89%] | $-$ | $-$ | $-$ |
| uniform per-step int3 | 3/10 = 30% | [11%, 60%] | ref | $-$ | $-$ |
| selective int3, $f = 0.05$ | 5/10 = 50% | [24%, 76%] | +20 pp | 2 | 0 |
| selective int3, $f = 0.10$ | 6/10 = 60% | [31%, 83%] | +30 pp | 4 | 1 |
| selective int3, $f = 0.25$ | 6/10 = 60% | [31%, 83%] | +30 pp | 5 | 2 |

The data are consistent with two effects. Preserving a relevant position can remove local quantization error from its key and value, which can rescue retrieval. At the same time, mixing bf16 and `int3` positions changes the relative attention scores across the cache and can alter the attention distribution in ways that occasionally hurt retrieval. We treat this as a plausible mechanism rather than a confirmed causal decomposition.

Across the three selective settings, rescues outnumber breaks, but the sample is small. McNemar’s exact two-sided tests give $p \approx 0.50$ at $f = 0.05$, $p \approx 0.38$ at $f = 0.10$, and $p \approx 0.45$ at $f = 0.25$. Thus the appropriate conclusion is that question-aware selective preservation shows a directional improvement over uniform `int3` in these experiments, but the evidence is not yet statistically conclusive.

### C.8 DISCUSSION AND LIMITATIONS

These experiments identify an `int3` regime in which uniform per-step quantization fails on a substantial fraction of trials and question-aware selective preservation recovers some of those failures. The result complements the more robust `int4` behavior reported in the main paper, while illustrating that aggressive quantization introduces a nontrivial interaction between precision allocation and attention.

Three limitations bound the result.

First, selection is question-aware and is therefore restricted to settings where the query is available after the long context has been processed. It does not solve query-blind retention for streaming generation.

Second, quantization is simulated by round-trip conversion while the cache remains stored in bf16. The experiments therefore measure retrieval under reduced precision but do not realize the corresponding memory reduction. KIVI (Liu et al., 2024b) and KVQuant (Hooper et al., 2024) use packed representations. Appendix M.1 measures a supported KIVI implementation.

Third, the selective experiments use only $N = 10$ paired trials per setting. The observed differences are directional but not statistically significant. In particular, the apparent saturation between $f = 0.10$ and $f = 0.25$, and the small break rate introduced by selective preservation, should be interpreted as empirical patterns rather than estimates of a stable optimum.

Overall, these results do not alter the main finding that identity KV-Fold preserves long-range retrieval and that moderate per-step quantization remains usable at large depth. Instead, they identify a more aggressive precision regime in which query-aware preservation can partially recover retrieval failures.

### C.9 TWO-TIER MEMORY AS A PROPOSED ROUTE TOWARD CONSTANT-MEMORY KV-FOLD

The experiments above retain the main paper’s linear-memory profile: KV-Fold carries state whose size grows with total context length, while selective preservation only changes precision allocation within that state. We therefore consider a separate two-tier design intended to explore constant-memory execution.

**Proposed mechanism.** The cache is divided into three fixed-size components: $S$ attention sinks, a recent window of $W$ positions, and a long-term bank of $L$ positions. The total retained state is therefore $S + W + L$, independent of total context length. When a position exits the recent window, a promotion rule may copy it into the long-term bank; when that bank is full, an eviction rule removes an existing entry.

**Gate analogy.** Using the organizational LSTM analogy above, promotion acts like an input decision, eviction like a forget decision, and optional precision allocation within the long-term bank like an output decision. This analogy describes the roles of the operations rather than an architectural equivalence to an LSTM.

At one endpoint, retaining only sinks and a fixed recent window resembles StreamingLLM (Xiao et al., 2024); at the other, retaining all positions recovers the full identity fold. Intermediate choices of $W$ and $L$ are intended to explore the memory–retrieval trade-off between these endpoints.

**Promotion signal.** The main unresolved issue is deciding which positions should enter the long-term bank before the eventual query is known. The negative result of Section C.6 shows that the tested snapshot-style chunk-attention selectors are not sufficient across all distances. One possible alternative is cumulative attention exposure: accumulate the attention received by a position while it remains in the recent window and promote positions with high integrated exposure. Whether this signal reliably identifies information needed later is an open empirical question.

**Eviction within the long-term bank.** Once the long-term bank is full, candidate eviction policies include least-recently-used and lowest-cumulative-exposure rules. The relative sizes of $W$ and $L$ provide an additional control over the intended trade-off between recent-context fidelity and retention of distant content.

**Status.** The proposed promotion and eviction protocol remains untested. Appendix M.3 measures the memory and question-answering performance of two simpler policies, trailing-window retention and retention of four initial positions plus a trailing window. The existing experiments provide constraints on its design rather than evidence that it succeeds: question-aware salience demonstrates that task-relevant positions can be highly localized once the query is known, selective preservation shows that retaining a subset of state can improve an aggressively quantized cache, and the query-blind experiments show that the tested chunk-time attention signals are not reliable enough by themselves. Evaluating cumulative-exposure promotion and measuring the resulting retrieval–memory trade-off is left for future work.

## D A MEASUREMENT PITFALL IN CACHE-BASED EVALUATION

An earlier version of Section 3 reported a drift plateau of 0.040–0.122 nats, depending on architecture, between the KV-Fold and FULL conditions. The drift rose over the first several chain depths and then remained approximately flat; it was also insensitive to a bf16-to-fp32 precision change and stable across chunk sizes from 128 to 1,024. These properties initially made the plateau appear to be a robust feature of the recurrence. It was instead caused by an evaluation artifact. This appendix documents the cause, the forensic attribution, and the corrected protocol because the same pitfall can affect any evaluation harness that scores against a live cache in a separate forward pass.

**The pitfall.** In the HuggingFace `transformers` versions we tested, attention layers call `past_key_values.update(...)` when a cache object is supplied even when `use_cache=False`; the flag controls whether the cache is returned, not whether the supplied object is mutated. Thus a scoring call of the form `model(chunk, past_key_values=cache, use_cache=False)` can append the chunk’s keys and values to the cache in place. We verified this behavior with a minimal two-layer model: cache length increased from 8 to 16 after a `use_cache=False` scoring forward and then to 24 after the subsequent cache-building forward.

**Consequence in a chained evaluation loop.** The original evaluation used two forwards per chunk: one to score the chunk against the accumulated cache and one to extend the cache. Because the scoring forward also mutated the cache, chunk $c$ was appended twice. After chunk $c$, the cache therefore contained $(2c + 1)C$ positions rather than $(c + 1)C$: chunk 0 appeared once and chunks $1, \dots, c$ twice, with each duplicate pair using identical RoPE positions.

For $c \ge 2$, the prefix used to score chunk $c$ consequently contained two copies of each intermediate chunk. The fraction of prefix positions due to duplication is

$$\frac{c - 1}{2c - 1},$$

which is 0 at depth 1, then rises through $1/3$, $2/5$, $3/7$, $4/9$, and approaches $1/2$. This mirrors the observed rise-and-plateau pattern. Because the corruption is structural, changing numerical precision does not remove it; because the same duplication occurs for every chunk size, varying $C$ also preserves the qualitative effect. The earlier precision and chunk-size ablations therefore probed dimensions to which the artifact was largely insensitive.

**Forensic attribution.** We reran the original evaluation at its original operating point (OLMoE-1B-7B-Instruct, $T = 4{,}096$, $C = 256$) under three protocols: the original code unchanged ($N = 40$ windows), a clone-isolated variant in which the scoring forward receives a deep copy of the cache, and a single-forward variant that scores and extends the cache in one forward. The expected outcomes were fixed before running the comparison.

The verbatim rerun reproduces the plateau: the mean drift over depths 7–15 is $+0.1180$ nats, close to the stored original value of $+0.122$. Instrumented cache lengths follow exactly $(2c + 1) \cdot 256$. Under clone isolation, the plateau collapses to a mean drift of $-0.0008$ nats, with maximum per-depth $|\mathrm{drift}| = 0.0051$; the single-forward variant agrees with the clone-isolated result to four decimal places. A remaining bookkeeping asymmetry—the chunk-boundary token is included in the FULL condition but excluded from the KV-Fold condition—contributes at most 0.0032 nats. Table 13 reports the per-depth comparison.

**Scope of the correction.** The affected measurements are the earlier drift values, the associated precision ablation, and the chunk-size comparison; all evaluated the duplicated-context protocol rather than identity KV-Fold as defined in Section 2. The other experiments in this paper are unaffected: the retrieval studies, StreamingLLM comparison, operational-frontier and amortization measurements, and the quantization and selective-preservation experiments construct the chain with a single forward per chunk and do not pass the live cache into a separate scoring forward.

The corrected drift measurements appear in Table 5. A complementary logit-level check on Qwen2.5-1.5B further isolates the residual numerical effect: under the corrected protocol, identity KV-Fold and the monolithic forward agree in fp32 to a maximum absolute logit difference of $5.9 \times 10^{-4}$, with identical greedy decisions at every tested position. In bf16, the residual discrepancy remains approximately depth-flat, with a late-to-early band ratio of 1.04. Together, these results attribute the previously reported plateau to the evaluation protocol rather than to accumulation intrinsic to the identity fold.

Table 13: Forensic attribution at the original operating point (OLMoE-1B-7B-Instruct, $T = 4{,}096$, $C = 256$). “Original” is the stored output of the original evaluation ($N = 100$ windows); “verbatim” reruns the original code unchanged ($N = 40$); “clone-isolated” differs only in that the scoring forward receives a cloned cache.

| depth | original | verbatim rerun | clone-isolated |
|---|---|---|---|
| 1 | $-0.0007$ | $+0.0012$ | $+0.0012$ |
| 2 | $+0.0575$ | $+0.0553$ | $-0.0022$ |
| 3 | $+0.0769$ | $+0.0773$ | $-0.0009$ |
| 5 | $+0.1039$ | $+0.0990$ | $+0.0000$ |
| 7 | $+0.1277$ | $+0.1238$ | $-0.0032$ |
| 9 | $+0.1138$ | $+0.1098$ | $-0.0022$ |
| 11 | $+0.1264$ | $+0.1271$ | $+0.0022$ |
| 13 | $+0.1144$ | $+0.1110$ | $-0.0001$ |
| 15 | $+0.1223$ | $+0.1214$ | $-0.0016$ |
| plateau mean ($d \in [7, 15]$) | $+0.122$ | $+0.1180$ | $-0.0008$ |

**Recommendations.** For cache-based evaluation, the safest approach is to score and extend the cache in the same forward, since that forward already provides the hidden states and logits needed for evaluation. If a separate scoring forward is necessary, the cache should be cloned or otherwise isolated before use. We additionally recommend asserting the expected cache length after every chunk, for example

`cache.get_seq_length() == (c+1)*C`,

as a simple protocol invariant. More generally, evaluation code should treat the mutation semantics of cache objects as part of the library contract rather than assuming that `use_cache=False` implies immutability.

**A second instance of the same pattern.** In related measurement work, we encountered a distinct interface pitfall: in the `transformers` version tested, the final entry of a decoder’s returned `hidden_states` is already post-normalization, so applying the model’s final normalization again inflates measured hidden-state differences. Neither behavior is necessarily a library bug; both arise when an evaluation harness assumes semantics different from those of the library interface. These cases motivate explicitly checking the mutation, normalization, and shape invariants on which intervention-style evaluations depend.

## E CACHE-AS-MESSAGE PROTOCOL

This appendix details the cross-context transfer experiment of Section 5 (Table 2).

**Producer.** Llama-3.1-8B-Instruct processes a $T = 32{,}768$-token PG-19 window using KV-Fold with $C = 256$ (128 chunks). The needle sentence (“The magic number for [key] is [value].”) is inserted at the start of chunk 1, placing it at chain depth ${\sim}126$ from the question. The producer uses eager attention so that attention weights are available for salience extraction; this changes runtime but not the underlying model computation. The completed cache is snapshotted to host memory.

**Salience.** The question is forwarded once against the full producer cache with `output_attentions=True`. Per-position salience is the mean attention from question tokens to each of the $T$ cache positions, averaged over layers, heads, and question tokens, using the signal of Appendix C.5. Because this forward mutates the live cache, its result is discarded and every transfer condition is constructed from the host snapshot.

**Transmission and consumer.** For transmitted fraction $f$, the shared-position selector retains the top $fT$ positions by salience, always unioned with the $S = 4$ attention-sink positions. Random and most-recent sets of matched size serve as controls. A fresh consumer cache is formed by gathering keys and values at the selected positions, in sorted position order, for every layer. Unless otherwise stated, keys retain the RoPE rotations associated with their original absolute positions. The consumer uses the same checkpoint and receives only the selected KV state and the question, whose position identifiers begin at $T$; it never processes the document tokens. Answers are greedily decoded for 30 tokens and scored by exact match of the first 5-digit number.

**Conditions and trials.** A pilot run ($N = 10$) evaluates the full cache, question-aware selection at $f \in \{0.005, 0.01, 0.05\}$, and random and recency controls at $f = 0.01$. The main run ($N = 20$) extends the question-aware sweep to $f \in \{0.005, 0.002, 0.001, 0.0005\}$, adds SnapKV-style per-head selection at $f \in \{0.005, 0.001, 0.0005\}$, evaluates random and recency controls at $f = 0.005$, and includes the compacted condition described below. Within each trial, all conditions share the same producer cache and question. In a separately recovered reproduction, twenty trials reused six PG-19 documents and the sparse-cache read ran within the same process. Appendix J describes the separate process-to-process experiment.

**Results detail.** In the original report, question-aware shared-position transfer succeeds in 20/20 trials at 167, 69, and 36 retained positions, and in 19/20 at 20 positions. Median needle coverage is 12, 11, 9, and 5 tokens, respectively. Thus perfect transfer persists even after the selected set contains only part of the needle span, while performance begins to degrade at the smallest tested shared-position budget. The separately recovered reproduction also yielded 20/20 at 36 positions and in the compacted 167-position condition. It yielded 20/20 at 20 shared positions, compared with the 19/20 reported by the original study at this budget.

Random selection covers at most one needle token in any main-run trial, and recency covers none because the needle lies far outside the recent window; both achieve 0/20 retrieval. Their decoded outputs typically state that the requested information is unavailable, contrasting with the malformed outputs observed under aggressive quantization in Appendix C.2. Position selection removes entries while leaving retained keys and values unchanged, so these failures reflect missing rather than numerically corrupted state.

**Selector comparison (SnapKV-style).** For each layer and KV head, we compute question attention averaged within each GQA group, max-pool along positions with kernel 7 as in SnapKV (Li et al., 2024), and retain the per-head top-$k$ positions together with the sinks. Each (layer, head) therefore uses its own position set, and the consumer cache is constructed by per-head gather. Relative to the shared-position selector, this requires per-layer-per-head index metadata rather than one global index set.

Transfer succeeds in 20/20 trials at every tested budget, including 20 positions per head. The median across the 256 (layer, head) retained sets contains no needle tokens despite perfect transfer. This is consistent with task-relevant information being concentrated in a subset of heads rather than being uniformly represented across them. A direct per-head coverage analysis is left for future work.

**Position compaction.** The compacted condition re-indexes the sorted survivors to contiguous positions $0, \dots, m - 1$. For an entry originally at position $p_i$ and moved to position $i$, we update the stored RoPE-rotated key using the positional offset $\Delta_i = i - p_i$,

$$k' = k \cos(\Delta_i \omega) + \mathrm{rotate\_half}(k) \sin(\Delta_i \omega),$$

where $\omega$ is the inverse-frequency vector. Values are unchanged, and the question begins at position $m$. Retrieval remains 20/20, showing that the selected KV state can be re-addressed into the receiver’s positional frame.

**Paraphrase arm.** The original report describes ten additional trials that replace the needle and question with profession synonym pairs sharing no profession word. For example, the needle says “The vault combination chosen by the apiarist is [value].” while the question asks about “a beekeeper,” with analogous pairs such as cartographer/mapmaker and vintner/winemaker. Salience is computed from the paraphrased question. It reports that the full-cache condition succeeds in 10/10 trials, as do question-aware selection at $f = 0.005$ and $f = 0.01$, with median needle coverage 14 of approximately 15 tokens. The original per-trial records for this paraphrase result remain unavailable. The new document-question paraphrase evaluation uses a different protocol.

**NLL transfer.** For each main-run trial, we score the next 256 document tokens using four contexts: full cache, question-aware selection at $f = 0.005$, recency selection at $f = 0.005$, and no cache. The first three continue from position $T$; the isolated condition begins from position 0. Mean NLL over 20 trials is 2.324 for the full cache, 2.538 for question-aware selection, 2.591 for recency, and 2.796 in isolation. Relative to the 0.472-nat isolated-to-full gap, the 167-position message recovers approximately 55% under question-aware selection and 44% under recency.

This differs from the exact-retrieval result at the same bandwidth: question-aware selection achieves 20/20 retrieval while recency achieves 0/20. Thus next-token prediction degrades more gradually under aggressive state reduction, whereas exact task retrieval depends strongly on which positions are retained. A sinks-only condition would help separate the contribution of the four attention sinks to the NLL recovery and is left as an additional calibration.

**Qwen replication status.** Under the same protocol on Qwen2.5-7B-Instruct at $T = 16{,}384$ ($N = 10$), the full-cache reference succeeds in 5/10 trials. Question-aware selection succeeds in 5/10 trials at $f = 0.005$ and 6/10 at $f = 0.01$. Random and recency selection both achieve 0/10. The marginal counts do not establish which individual trials the methods share.

Because the full-cache consumer itself is unreliable under this harness, these measurements do not provide a clean cross-architecture replication and are excluded from Table 2. One possible source is the consumer prompt construction, which appends a chat-template block after raw document-state processing, but we leave the diagnosis unresolved.

**Scope.** For the shared-position selector, perfect transfer persists down to 36 of 32,768 document positions, while the 20-position budget succeeds in 19/20 trials. Per-head selection succeeds at the smallest tested budget of 20 positions per head. These experiments therefore establish that task-relevant information can be transferred through a very sparse KV message once the receiver’s question is available.

The selection mechanism remains receiver-driven: question-aware salience is computed against the full producer cache before transmission. The query-blind experiments of Appendix C.6 show that the particular chunk-time attention selectors tested there do not reach this operating point; they do not establish that query-blind selection is impossible. Open questions include sinks-only NLL calibration, per-head coverage, the Qwen consumer harness, and transfer under producer–consumer mismatch, including different prompts or mixture-of-experts routing regimes.

## F RETRIEVAL PROTOCOL AND ADDITIONAL RETRIEVAL RESULTS

**Protocol.** For each trial,

1. Sample a 16,384-token PG-19 window.

2. Sample a key from a fixed list of uncommon English words (e.g., “amaranth”, “obsidian”, “halcyon”) and a uniformly random 5-digit value.

3. Insert the sentence “The magic number for [key] is [value].” at a controlled chunk position.

4. After all 64 data chunks, ask: “Earlier in the document, what was the magic number associated with [key]? Reply with only the number.”

5. Greedily decode 30 tokens, extract the first 5-digit number, and compare it with the gold value.

We test four needle placements, parameterized by the number of chunk transitions $d$ between the needle and the question: $d \in \{1, 15, 31, 62\}$. Here $d = 1$ places the needle in the penultimate document chunk, while $d = 62$ places it near the beginning of the 64-chunk context. Each placement is evaluated over 20 independent trials on Qwen2.5-7B-Instruct.

**Multi-needle retrieval.** We strengthen the single-needle protocol by inserting $K$ independent (key, value) pairs at evenly spaced chunk positions and querying each key separately. This follows the multi-needle protocol in RULER (Hsieh et al., 2024) and tests whether multiple distinct facts remain simultaneously accessible from the carried KV state.

On Llama-3.1-8B at $T = 128$K, the original report gives results for $K \in \{4, 8\}$ with three trials per setting. Identity KV-Fold retrieves all 36/36 needles, and every trial recovers all $K$ inserted facts; the ISOLATED condition retrieves 0/36. On Qwen2.5-7B at $T = 16$K, a larger sweep with $K \in \{2, 4, 8\}$ and 10 trials per setting retrieves 139/140 needles, with one miss for $K = 4$ at $d = 42$. Across both models, the reported totals are 175/176 per needle and 35/36 for complete recovery of every needle in a trial. We were unable to verify these original results against the per-trial execution records.

Table 14: Needle-in-a-haystack retrieval on Qwen2.5-7B-Instruct. FULL uses a monolithic forward, ISOLATED answers without haystack context, and KV-Fold uses the identity fold. Twenty trials are run at each distance.

| Distance $d$ | FULL | ISOLATED | KV-FOLD | ratio |
|---|---|---|---|---|
| 1 | 100% (20/20) | 0% (0/20) | 100% (20/20) | 1.00 |
| 15 | 100% (20/20) | 0% (0/20) | 100% (20/20) | 1.00 |
| 31 | 100% (20/20) | 0% (0/20) | 100% (20/20) | 1.00 |
| 62 | 100% (20/20) | 0% (0/20) | 100% (20/20) | 1.00 |
| overall | 100% (80/80) | 0% (0/80) | 100% (80/80) | 1.00 |

Table 15: Multi-needle retrieval in the original report. $K$ independent key–value pairs were inserted at evenly spaced positions and queried separately. The report lists 175/176 individual needles and complete recovery on 35/36 trials. The underlying trial records remain unavailable for verification.

| Model | $T$ | $K$ | trials | per-needle | all-correct | ISOLATED |
|---|---|---|---|---|---|---|
| Qwen2.5-7B-Instruct | 16K | 2 | 10 | 20/20 (100%) | 10/10 | 0/20 |
| Qwen2.5-7B-Instruct | 16K | 4 | 10 | 39/40 (97.5%) | 9/10 | 0/40 |
| Qwen2.5-7B-Instruct | 16K | 8 | 10 | 80/80 (100%) | 10/10 | 0/80 |
| Llama-3.1-8B-Instruct | 128K | 4 | 3 | 12/12 (100%) | 3/3 | 0/12 |
| Llama-3.1-8B-Instruct | 128K | 8 | 3 | 24/24 (100%) | 3/3 | 0/24 |
| combined | | | 36 | 175/176 (99.4%) | 35/36 | 0/176 |

**Decode and per-chunk timing.** Once the final cache has been constructed, decode uses the same cache representation regardless of prefill route. The original study gives per-token latencies ranging from 36.3 to 56.1 ms/token between 32K and 128K (Appendix B.1). At $T = 128$K, the reported end-to-end rate is approximately 4.6 decoded tokens/s for a 1,024-token response, and prefill falls below 25% of total wall-clock only beyond approximately 8,800 decoded tokens.

Within the fold, per-chunk wall-clock increases with accumulated cache size, from approximately 0.103 to 0.335 s over the measured operating points, consistent with the expected $O(C|\text{cache}|)$ attention cost. The original report gives a total time for the 128K chain of approximately 171 s.

## G STREAMINGLLM COMPARISON IN DETAIL

StreamingLLM (Xiao et al., 2024) provides a bounded-cache reference point by retaining a small set of attention sinks together with a sliding window of recent tokens; LM-Infinite (Han et al., 2024) uses a related long-context strategy. We compare this operating point directly with identity KV-Fold.

Both methods are evaluated on Llama-3.1-8B-Instruct at $T = 128$K and $C = 256$. StreamingLLM retains 4 sink tokens and a 1020-token recent window, for a total capacity of 1024 positions. We use position-preserving eviction without additional RoPE re-anchoring. We measure next-token NLL over three PG-19 validation windows and needle retrieval at $d \in \{1, 31, 255, 511\}$ with three trials per cell.

The two methods occupy different memory–retrieval operating points. StreamingLLM uses approximately 0.13 GB of KV state independent of total context length in this configuration, compared with 17.18 GB for the full 128K KV cache, and completes the measured prefill in 22 s rather than 166 s. At the same time, its retained window no longer contains the needle at $d \in \{31, 255, 511\}$, where retrieval is 0/3 in each cell. Both methods retrieve 3/3 at $d = 1$.

Table 16: Identity KV-Fold and StreamingLLM at $T = 128$K in the original comparison. NLL was measured over three PG-19 windows and retrieval over three trials per distance. StreamingLLM uses a 1,024-position bounded cache.<sup>∗</sup> One KV-Fold trial at $d = 511$ produced no extractable five-digit answer.

| Method | NLL | peak GPU | total wall | $d=1$ | $d=31$ | $d=255$ | $d=511$ |
|---|---|---|---|---|---|---|---|
| KV-Fold | $2.46 \pm 0.12$ | 35.6 GB | 166 s | 3/3 | 3/3 | 3/3 | <sup>∗</sup>2/3 |
| StreamingLLM | $2.66 \pm 0.17$ | 16.6 GB | 22 s | 3/3 | 0/3 | 0/3 | 0/3 |

Identity KV-Fold retains the complete state and retrieves 3/3 at $d = 31$ and $d = 255$, and 2/3 at $d = 511$ in this stress test. One of the three deepest trials returned no extractable five-digit answer. We report this stress test separately because the depth-specific denominator for the main sweep is ambiguous. The measured NLL is also lower for the full retained state ($2.46 \pm 0.12$ versus $2.66 \pm 0.17$), while StreamingLLM provides substantially lower memory use and prefill latency.

## H ADDITIONAL LOSSY-STATE AND CHANNEL RESULTS

**Selective preservation.** Ranking all 131,072 cache positions by mean attention from the question tokens places at least one needle token in the top 0.10% in all 10 trials (Table 10). Preserving the top fraction $f$ at bf16 while quantizing the remaining state at `int3` increases retrieval from 3/10 under uniform `int3` to 5/10 at $f = 0.05$ and 6/10 at $f = 0.10$. The paired results are directional but not statistically significant at $N = 10$ (McNemar $p = 0.375$–$0.50$). These results are consistent with preserving query-relevant state helping some trials, while the remaining quantized state can still alter the attention distribution enough to prevent retrieval.

**Semantic selection.** The original report describes a paraphrase arm using profession synonyms. For example, a question used _beekeeper_ to retrieve a number associated with an _apiarist_. The report gives a median of 14 of approximately 15 needle tokens within the top 0.5% of positions. Both conditions were reported to retrieve 10/10 answers. The original per-trial records remain unavailable.

**Task information versus general context.** The sparse message does not preserve all of the document’s predictive information. When scoring the next 256 document tokens, the 167-position question-aware message recovers approximately 55% of the 0.47-nat isolated-to-full NLL gap, while a recency-selected message of the same size recovers approximately 44%. In contrast, exact task retrieval at the same bandwidth is 20/20 for question-aware selection and 0/20 for recency.

Thus the experiments show a sharp distinction between targeted retrieval and general next-token prediction: a sparse, query-aware KV message can preserve the designated fact even though it retains only part of the broader contextual information present in the full cache.

## I ATTENTION-LEVEL EXPRESSIVITY AND SPARSE QUERY GENERALIZATION

KV-Fold separates the frozen transformer from operations on its evolving inference state,

$$S_t = F_\theta(g(S_{t-1}), \mathbf{x}_t).$$

Here, $S_{t-1}$ is the state before processing chunk $\mathbf{x}_t$, $F_\theta$ is the frozen transformer, and $g$ controls how its state is modified between steps. Standard chunked prefill corresponds to $g = \mathrm{id}$.

For the attention-level results below, keys and queries lie in $\mathbb{R}^d$, values lie in $\mathbb{R}^p$, and attention is

$$A(q; K, V) = \sum_j a_j(q) v_j, \qquad a_j(q) = \frac{\exp(q^\top k_j/\sqrt{d})}{\sum_\ell \exp(q^\top k_\ell/\sqrt{d})}.$$

The sums range over the keys and values available to this attention interface. Norms in the statements below are Euclidean.

**Proposition I.1** (Finite query-to-attention-output mappings). _Consider distinct unit-normalized queries $q_1, \dots, q_m$ and arbitrary desired attention outputs $y_1, \dots, y_m \in \mathbb{R}^p$. Suppose that $g$ can write arbitrary KV entries and that attention is taken over exactly the written entries. For $\beta \ge 0$, construct_

$$k_i = \beta\sqrt{d}\, q_i, \qquad v_i = y_i.$$

_For $m \ge 2$, define_

$$\Delta = \min_{i \ne j}(1 - q_i^\top q_j) > 0, \qquad R = \max_{i,j} \|y_i - y_j\|.$$

_Then_

$$\max_i \|A(q_i; K, V) - y_i\| \le R(m - 1)e^{-\beta\Delta}.$$

_For a single query, one KV entry realizes the target exactly._

_Proof._ For query $q_i$, the logit of its corresponding entry is $\beta$, whereas the logit of any other entry $j$ is $\beta q_i^\top q_j$. The softmax denominator contains the term $e^\beta$, so, for $j \ne i$,

$$a_j(q_i) \le \exp\bigl(-\beta(1 - q_i^\top q_j)\bigr) \le e^{-\beta\Delta}.$$

Since the attention weights sum to one,

$$\|A(q_i; K, V) - y_i\| = \left\|\sum_{j \ne i} a_j(q_i)(y_j - y_i)\right\| \le \sum_{j \ne i} a_j(q_i)\|y_j - y_i\| \le R(m - 1)e^{-\beta\Delta}.$$

This holds for every $i$. If $m = 1$, the only attention weight is one.

Thus, a programmable KV state can realize any prescribed finite query-to-attention-output mapping to arbitrary accuracy while keeping model weights fixed. This construction permits key norms to grow with $\beta$ and assumes arbitrary writable values. Selecting entries from an existing cache does not, by itself, satisfy those assumptions.

**Corollary I.2** (A fixed continuous readout). _Let $h : \mathbb{R}^p \to \mathbb{R}^r$ be a fixed continuous readout. For each of the finitely many desired outputs $z_i$ in the range of $h$, choose $y_i$ such that $h(y_i) = z_i$. Under the proposition’s assumptions, for every $\varepsilon > 0$ there is a finite $\beta$ for which_

$$\max_i \|h(A(q_i; K, V)) - z_i\| < \varepsilon.$$

_Proof._ The proposition implies $A(q_i; K, V) \to y_i$ as $\beta \to \infty$ for every $i$. By continuity, $h(A(q_i; K, V)) \to h(y_i) = z_i$. There are finitely many queries, so a single sufficiently large $\beta$ satisfies the desired error bound for all of them.

The desired outputs may, for example, be outputs of a weight-modified model on this finite query set, provided they lie in the fixed readout’s range. The result does not assume that an arbitrary autoregressive model can be represented by this attention interface and readout.

The next theorem concerns selection from fixed keys and values rather than arbitrary KV writing. It bounds the change in one attention head’s output when only a subset of its positions is retained.

**Theorem I.3** (Query Generalization of Sparse KV Transfer). _Let $K = \{k_j\}_{j=1}^T$ and $V = \{v_j\}_{j=1}^T$ denote the key and value vectors of a frozen attention head, with_

$$\|k_j\|_2 \le \kappa, \qquad \|v_j\|_2 \le B.$$

_Let $S \subseteq \{1, \dots, T\}$ be a nonempty subset of retained KV positions. Define_

$$A(q) = \sum_{j=1}^T a_j(q) v_j, \qquad a_j(q) = \frac{\exp(q^\top k_j/\sqrt{d})}{\sum_{\ell=1}^T \exp(q^\top k_\ell/\sqrt{d})},$$

_and let $A_S(q)$ denote attention restricted to $S$, with softmax renormalization._

_Define the discarded attention mass as_

$$\delta_S(q) = \sum_{j \notin S} a_j(q).$$

_For any new query $q'$ satisfying $\|q' - q\|_2 \le \eta$, we have_

$$\|A(q') - A_S(q')\|_2 \le \frac{2B\,\delta_S(q)\,e^{2\kappa\eta/\sqrt{d}}}{1 - \delta_S(q) + \delta_S(q)\,e^{2\kappa\eta/\sqrt{d}}}.$$

_Proof._ We first bound how much discarded attention mass can change when the query changes. Let

$$z_j(q) = \frac{q^\top k_j}{\sqrt{d}}.$$

By Cauchy–Schwarz,

$$|z_j(q') - z_j(q)| = \frac{|(q' - q)^\top k_j|}{\sqrt{d}} \le \frac{\eta\kappa}{\sqrt{d}} =: \epsilon.$$

Consequently, for every position $j$,

$$e^{-\epsilon} e^{z_j(q)} \le e^{z_j(q')} \le e^{\epsilon} e^{z_j(q)}.$$

Let the retained and discarded partition functions be

$$Z_S(q) = \sum_{j \in S} e^{z_j(q)}, \qquad Z_{\bar S}(q) = \sum_{j \notin S} e^{z_j(q)}.$$

The preceding inequality implies

$$Z_S(q') \ge e^{-\epsilon} Z_S(q), \qquad Z_{\bar S}(q') \le e^{\epsilon} Z_{\bar S}(q).$$

Therefore,

$$\delta_S(q') = \frac{Z_{\bar S}(q')}{Z_S(q') + Z_{\bar S}(q')} \le \frac{e^{\epsilon} Z_{\bar S}(q)}{e^{-\epsilon} Z_S(q) + e^{\epsilon} Z_{\bar S}(q)} = \frac{e^{2\epsilon}\delta_S(q)}{1 - \delta_S(q) + e^{2\epsilon}\delta_S(q)}.$$

Next, assume $S$ is a proper subset; if all positions are retained, the approximation error is zero. Writing $A_{\bar S}(q')$ for attention renormalized over discarded positions, the full attention output decomposes as

$$A(q') = (1 - \delta_S(q'))A_S(q') + \delta_S(q')A_{\bar S}(q').$$

Subtracting $A_S(q')$ yields

$$A(q') - A_S(q') = \delta_S(q')\bigl(A_{\bar S}(q') - A_S(q')\bigr).$$

Both $A_S(q')$ and $A_{\bar S}(q')$ are convex combinations of value vectors. Since $\|v_j\|_2 \le B$,

$$\|A_S(q')\|_2 \le B, \qquad \|A_{\bar S}(q')\|_2 \le B.$$

By the triangle inequality,

$$\|A(q') - A_S(q')\|_2 \le 2B\,\delta_S(q').$$

Substituting our bound on $\delta_S(q')$ gives

$$\|A(q') - A_S(q')\|_2 \le \frac{2B\,\delta_S(q)\,e^{2\kappa\eta/\sqrt{d}}}{1 - \delta_S(q) + \delta_S(q)\,e^{2\kappa\eta/\sqrt{d}}}.$$

The guarantee is conditional on bounded keys and values, the attention mass assigned to discarded positions, and the distance between the two queries at this head. It does not establish downstream answer accuracy or control how query vectors change through the remaining transformer layers. It therefore supplies an attention-level explanation of when a fixed subset can remain useful for nearby queries, with whole-model task performance requiring separate empirical validation (Section M.2).

**Checking the bound at a single head.** In layer 18, head 0 of Qwen3-8B, we kept a fixed, uniformly selected 2,048 of 14,195 document positions (14.43%). We reconstructed three query vectors from model hidden states using the model’s query projection, normalization and RoPE rotation. The retained positions received 78–79% of the attention mass after normalization over the document. The measured attention-output errors were 0.157–0.166 in Euclidean norm, compared with upper bounds of 4.50–4.67 from $2B\delta_S(q)$. A separate calculation on 32 heads with a fixed 113-position subset illustrates the limits of the cross-query bound: all 192 evaluated bounds rounded to the trivial $2B$ bound. The whole-model compact reader for the 2,048-position experiment exceeded its numerical tolerance on 326,033 of 607,744 checked logits. Its downstream question-answering comparison therefore remained unevaluated. The head-level calculation measures a property of the attention operation itself.

## J REUSING ONE DOCUMENT CACHE FOR SEVERAL QUESTIONS

We tested whether one process could construct a document representation that other processes could use for different questions. On five QASPER papers, Qwen3-8B encoded each full document before seeing the questions. Each receiving process loaded that complete cache and the current question, without reading the document text. The full-text control used the same model and sampling settings to process the document locally. Two other controls received either question-dependent passages retrieved by BM25 (up to 16 KiB) or the question alone.

The original set comprised twelve questions. We subsequently wrote two paraphrases per question and fixed them before running the four methods again. These 24 paraphrases probe sensitivity to wording on the same five documents. On all twelve original questions and all 24 paraphrases, cache transfer and local full-text processing produced identical sampled tokens, final text, stop condition and final random-number generator state. The official evaluator scores the match to reference answers and supporting paragraphs separately (Table 17). Across the 48 original and 96 paraphrase question–method combinations, all outputs reached an end-of-sequence token. Two original and five paraphrased outputs from the question-only control failed the required format and received zero. Each paraphrase shares content with its original question.

Table 17: Mean QASPER F1 per question or paraphrase. The two full-document methods produced the same continuations in every pair.

| Input to the receiver | 12 original questions (Answer) | 12 original questions (Evidence) | 24 paraphrases (Answer) | 24 paraphrases (Evidence) |
|---|---|---|---|---|
| Transferred document cache | .290 | .215 | .265 | .257 |
| Full document text | .290 | .215 | .265 | .257 |
| BM25 passages | .220 | .248 | .252 | .322 |
| Question only | .000 | .000 | .000 | .000 |

In a separate resident-service comparison, both processes kept the model and the document representation in memory while answering three CrossWOZ questions. Opening the 8,596-token source took 1.34 s from text and 0.23 s from the saved cache. The three reads together took 29.72 s and 29.74 s, respectively. The resulting session times were 31.16 s and 30.06 s in one fixed-order pair. Most of the difference arose on first opening the source. A separate private-network measurement transferred 34,651 application payload bytes for the text and 1,267,607,157 bytes for the full document cache. Sender-side transfer times were 0.059 and 1.853 s in that single fixed-order measurement. Relaying just the twelve finished answers across all five documents used 6,619 payload bytes in a separate display test. These observations measure different operations.

For one previously evaluated question we also prepared a 779-token structured summary from the document alone. On the same GPU with a 17 GiB allocator limit, the summary and BM25 obtained answer F1 of .286 and .056, respectively, and both obtained zero evidence F1. Different output lengths and preparation costs limit this single-question comparison.

## K RESUMING GENERATION FROM A REASONING CHECKPOINT

Here a question has already been asked and generation has begun. After the 256th sampled token, we save the Qwen3-8B KV cache, position and sampling metadata, generated token IDs and random-number generator state. The cache contains the computation through generated token 255. Token 256 is pending as input for the next forward pass. The receiver can therefore resume without resampling a token, reading the document, or replaying the preceding 255 generation steps. This checkpoint is specific to the question and sampled history.

**Baselines and fidelity.** Exact text replay reconstructs the same state from token IDs using the original processing schedule, with 512-token document chunks and token-by-token transcript replay. Fast replay processes the transcript in chunks of up to 512 tokens. All methods restore the sampling state at the same boundary (temperature 0.6, top-$k$ 20, top-$p$ 0.95 and a maximum of 2,048 new tokens including the first 256). We compare the rest of each run against an uninterrupted reference, checking tokens, decoded text, the stop condition, final random-number generator state and the full-vocabulary logits recorded along matching continuations. These checks measure fidelity to the run. Reference-answer and evidence F1 measure task performance.

**Pilot and independent timing repeats.** All twelve checkpoint continuations across the five pilot papers matched the uninterrupted runs exactly, with zero maximum error on the tested tail logits. In the initial three-question CrossWOZ comparison, checkpoint restoration reduced receiving time from 32.19 to 17.97 s (44.17%). The median reduction in three separate repeats run in different orders was 43.48% (range 42.89–44.27%). On the other four papers the observed reductions ranged from 24.47% to 70.04%, with one receiving run per method and paper. On one of these papers fast replay took 34.89 s versus 51.49 s for restoration and obtained higher answer F1 (.313 versus .215). On a different pilot question, fast replay reproduced the sampled tokens while changing the untruncated softmax distribution at all 227 checked steps with matching histories. The most probable token agreed at every step. This post hoc calculation illustrates why we check logits as well as tokens.

**Prospective expansion.** We excluded the pilot papers, filtered QASPER training documents by input-length and format limits and ranked eligible documents by hash. A separate fixed ordering of question IDs selected 33 questions on 15 papers before their questions, answers or model outputs were inspected for selection. Each paper had five planned runs: the uninterrupted reference, a qualification of checkpoint restoration and one measured run of each of the three receiving methods in a fixed cyclic order. All conditions for a given paper used the same H100. On one paper a reference generation reached the 2,048-token limit before the receiving comparisons. We kept the cap and its unattempted successors in the record without replacement. Fourteen papers and 30 questions completed all comparisons. Both checkpoint restoration and exact replay reproduced every one of these 30 reference continuations, including the tested tail logits. Together with the pilot, this gives 42 exactly recovered continuations on 19 completed papers.

Each receiving process loaded its model before timing began. Receiving time includes local cache restoration or text prefill and replay, followed by generation under the same logging procedure. Table 18 shows summed times and estimated receiving costs at the recorded rate of $3.49 per GPU-hour. Subtracting the unrounded cost estimates gives $0.15112 less receiving compute for restoration than exact replay. The comparison excludes model loading, checkpoint creation and writing, transport, storage and idle time.

Table 18: Qwen3-8B receiving results for 30 questions on the 14 completed expansion papers. A match requires the same sampled continuation as the uninterrupted run. Answer and evidence F1 are averaged within each paper and then across papers.

| | Exact matches | Receiving time (s) | Receiving cost (USD) | Answer F1 | Evidence F1 |
|---|---|---|---|---|---|
| Exact text replay | 30/30 | 383.33 | 0.37162 | .446 | .307 |
| Fast chunked text replay | 13/30 | 237.66 | 0.23040 | .419 | .292 |
| KV checkpoint restoration | 30/30 | 227.44 | 0.22050 | .446 | .307 |

The reduction in total receiving time relative to exact replay was 40.67%. Our prespecified paper-level estimate gives each completed paper equal weight by taking the geometric mean of its checkpoint-to-replay time ratio. This gives a 47.85% reduction (95% paired-paper bootstrap interval 40.33–55.76%, 20,000 resamples), with restoration faster on all fourteen papers. The interval describes variation across these completed pairs. Each paper contributed a single timing comparison to this estimate. Against fast replay the corresponding reduction was 7.83%, with an interval of $-0.64$ to 16.02%. Fast replay generated a different continuation for seventeen questions. Such a difference can change the answer, its explanation or both, as reflected separately by the F1 scores. As a descriptive comparison in seconds, the checkpoint was faster than fast replay on ten of the fourteen papers. Subtracting checkpoint time from fast replay time gives a median of 0.53 s and a range of $-3.93$ to 5.18 s. The sessions are paired by paper, with the document prefilled once per text method. Figure 4 shows every registered paper.

Figure 4: Checkpoint receiving time divided by replay receiving time for each registered expansion paper. Ratios below one favor restoration. Parentheses give question counts. The capped paper has no receiving time. Brackets give the paired 95% bootstrap interval for the geometric mean over the fourteen completed papers.

**Complete two-device delivery.** For one previously used CrossWOZ question, we compared finishing on the sending GPU and relaying the answer with three ways to finish on a second physical H100. We timed from the sending process’s 256th sampled token, before export, to its receipt of an acknowledgement that the second process had validated and durably written the final answer. Both models were loaded before timing. The clock includes export, actual private-network transfer, continuation and full-vocabulary trace capture. Table 19 reports one observation per condition in a fixed order. In an initial orchestration failure the receiver timed out before inference. A separately recorded corrected attempt completed all four conditions.

Table 19: Time from the common trigger to confirmed delivery for one question. Payload gives application data bytes, excluding protocol control and network headers.

| Method | Time (s) | Payload (bytes) | Answer F1 | Evidence F1 |
|---|---|---|---|---|
| Finish on sender, relay answer | 33.17 | 2,449 | .322 | .667 |
| Restore KV on receiver | 43.40 | 1,322,319,740 | .322 | .667 |
| Exact replay on receiver | 38.76 | 37,852 | .322 | .667 |
| Fast replay on receiver | 14.79 | 37,852 | .333 | .800 |

Restoration and exact replay reproduced all 1,247 remaining tokens of the 1,503-token reference sequence, its final text, stop condition and sampling state. The $1{,}247 \times 151{,}936$ logits checked after resuming matched exactly. Fast replay reached EOS after 794 total tokens. Restoration took longer than the three alternatives on this complete delivery clock. The successful two-device allocation occupied 1,597.39 summed GPU-seconds including setup, idle time and recovery, or $1.55 at the recorded hourly rate. Across this and the two preceding setup and failed-execution allocations the corresponding estimate was $6.48, excluding storage, the CPU preparation machine and taxes. The figures in Table 18 estimate only the receiving computation.

## L SPARSE FACTUAL ACCESS AND IMPLEMENTATION CHECKS

**Reproduction on 32K inputs.** A separately preserved 20-trial reproduction with Llama-3.1-8B used six PG-19 documents, inserting a designated fact into each 32,768-token input. The full document was processed in every condition. Given the target question, the shared selector averaged attention over question tokens, heads and layers, always retaining the first four positions and filling the remaining budget with the highest-ranked positions. It preserved the correct target answer in 20/20 trials with 36 positions, as did the 167-position compacted variant with RoPE-correct re-addressing. Random and trailing-position controls at the larger 167-position budget each scored 0/20. In this reproduction the full cache used 4,295,229,440 bytes for tensors and position indices, compared with 4,718,880 bytes at 36 positions and 21,890,360 bytes for the re-addressed 167-position state (4,096.25, 4.50 and 20.88 MiB). The 99.89% reduction for 36 positions applies after construction and question-aware selection. The separately measured source-free process transfer and the fixed sparse cache reused for unseen questions use different representations.

**Model and implementation sensitivity.** The original Qwen2.5 retrieval protocol had failures even with the full cache, leaving the effect of sparse selection unresolved. The stored code appends a chat-formatted question after raw document tokens. This prompt construction is a candidate explanation whose causal role remains open. The Qwen3 experiments above use a different model and evaluation protocol.

Several tested representations failed the numerical or output check needed to compare their task scores. For a proposed test of composing information from multiple sources, the fresh full-text arithmetic control returned 37.25 against a reference of 0.37. The proposed transfer test therefore stopped before it could measure composition. A 113-position Qwen3 representation passed its fidelity check, but four of six answers failed the required format and the other two reached the generation cap. A Qwen3 SnapKV adaptation retaining 320 positions disagreed with its reference on 113,111 of 151,936 logits at the first checked token. An offloaded BF16 run diverged on its first logit vector and timed out, and a stock Quanto run reached the 2,048-token cap. A separate test of vLLM with prefix caching and chunked prefill produced eleven valid answers and one capped generation on the twelve original questions. Its sampling implementation and instrumentation differ from the experiments in Appendix K.

For Llama-3.1-8B-Instruct, we tested upstream KIVI with two-bit keys and values, group size 32 and residual length 128. The first teacher-forced continuation check compared the packed kernel to an independent FP32 dequantization and matrix-multiplication reference with FP16 kernel outputs. Of 128,256 final logits, 5,666 exceeded the prespecified absolute-plus-relative tolerance $1/256+(1/64)|z_{\text{ref}}|$, with maximum absolute difference 0.03125. The argmax agreed. A subsequent local check of 64 query–key and attention–value kernel calls passed on their captured inputs. The cause of the full-model discrepancy remains open. The planned 36 quality comparisons therefore remained unmeasured in this configuration. Appendix M.1 reports the separate native Mistral comparison.

**Construction memory and outputs.** On Llama-3.1-8B-Instruct in FP16, processing 512, 2,048, 8,192 and 13,380 input tokens in 64-token chunks while retaining the latest 512 KV positions kept the persistent cache at 64 MiB. Peak allocated GPU memory during construction, including weights, ranged from 16.27 to 16.32 GB (decimal). On the complete 13,380-token input the answer reached the 2,048-token cap. In a separate set of twelve dense and twelve recency controls on complete papers, all twelve dense runs reached EOS. Eleven recency answers reached the cap and one run ended before inference. These observations separate finite construction memory from successful answer delivery. A separate four-length CPU accounting probe at 8–128 tokens kept the retained-state measurement at or below 5,240 bytes. At 128 tokens, the lower bound on nonmodel working storage was already 50,808 bytes, including input and temporary storage.

On a physical 24 GB A30, optimized monolithic prefill and 512-token chunked prefill both fit for one pilot question. They produced the same 535 sampled tokens. Chunking used 6.22% less peak allocated GPU memory and 8.06% more task wall time. The runs differed on the full logit comparison. This experiment measures a memory–time tradeoff on one input. The original full-run records for the separate historical 128K/40 GB OOM comparison, 175/176 multi-needle count and 10/10 paraphrase count were unavailable for independent verification.

## M CONTROLLED STUDIES OF CACHE TRANSFORMATIONS

We used Mistral-7B-Instruct-v0.2 in FP16 to study four questions under a common model and scoring protocol. Can selection compete with native quantization at the same storage budget? How useful is a sparse document cache when the question is unknown during selection? How does limiting the cache during construction affect memory and answers? Does applying a transformation while reading a document change the states computed later? All four studies used an H200 NVL 3g.71gb GPU partition.

**Document selection.** We excluded 219 QASPER papers previously used or registered in our experiments. Eligible training-split papers had at least three annotated answerable questions and fit the model’s 32,768-token limit including the question and a 1,024-token generation allowance. We ordered eligible papers by a fixed hash, used the first 12 for development and selected the next 60 for confirmation. We fixed three questions per paper and the allocation to conditions before opening confirmation outputs. The compression and reuse studies share these 60 papers. The bounded-construction QA study uses the first 30 of them. For PG-19, we excluded 296 previously used or reserved books and selected 12 training books for construction and 30 separate training books for the timing study.

**Answers and uncertainty.** The model generated greedily and returned an answer and supporting paragraph IDs in JSON. The official QASPER evaluator scored answer text and supporting evidence separately. Our primary scores include all registered questions and assign zero to runs reaching the cap or returning invalid output. Across 3,330 QA runs, 2,129 produced valid output, 577 failed format checks and 624 reached the cap. All 144 PG-19 construction runs and 300 timing-study runs completed. We average all-question scores and paired differences within each paper and then across papers. Individual methods’ valid-only F1 columns instead pool valid questions. A paired valid-only contrast includes only questions valid under both methods and weights contributing papers equally. For quality and loss comparisons, we resample whole papers or books 20,000 times. Reported 95% intervals are unadjusted percentile intervals. Two-sided centered-bootstrap p-values use Holm adjustment within each primary family. Evidence F1 and comparisons restricted to pairs of valid responses are secondary. Auxiliary resource and coverage intervals use 4,000 resamples.

Only development examples informed prompt changes. Placing the JSON instructions after the question raised valid completions on 36 dense development requests from 13 to 35. Gold answers and paragraph labels were available only to the offline scorer. The primary parser required unique, valid paragraph IDs but accepted 30 outputs that exceeded the requested eight IDs and 44 that supplied evidence alongside an _Unanswerable_ response. Enforcing both additional instructions in a sensitivity analysis preserved all primary answer-F1 significance decisions. Seven valid outputs across the studies cited a matching caption without QASPER’s special caption prefix. Normalizing the prefix changed mean evidence F1 by at most 0.026 in any condition.

### M.1 NATIVE QUANTIZATION AND POSITION SELECTION AT MATCHED BYTE BUDGETS

At the budget corresponding to 4-bit KIVI (about 268 MiB), mean answer F1 was 0.174 for native KIVI, 0.133 for our question-aware selector and 0.083 for the tested upstream SnapKV implementation. At the 2-bit budget, these means were 0.199, 0.124 and 0.052. Table 20 gives the scores, stored bytes, peak allocated GPU memory and request time for every method. Stored bytes include KIVI’s auxiliary storage or the selectors’ index metadata. Each budget was computed from the actual native KIVI storage for the same input. The question-aware selector constructs the complete cache before selection, which contributes to its construction peak.

We used Transformers 4.37.2 and FlashAttention 2.7.4.post1, the Mistral implementation in KIVI (Liu et al., 2024b) (revision `876b4d2d`), and SnapKV (Li et al., 2024) (revision `e216ddc8`). Both KIVI bit widths use groups of 32 and a 32-token full-precision residual. KV-Fold scores document positions using the question and keeps four initial positions plus the highest-scoring remaining positions. Its budget includes the question suffix and the indices for re-addressing selected positions. The uniform control keeps evenly spaced positions beginning at position zero. The recency control keeps trailing positions. SnapKV uses a 32-token observation window and average pooling with kernel size five. The tested implementation expands eight KV heads to 32 query heads in its cache and therefore uses four times as many stored bytes per retained position. The selected positions and selection rules also differ. Table 21 compares the resulting implementations at equal storage budgets.

Table 20: Native compression and selection at matched cache budgets on 180 questions from 60 papers. Valid F1 uses only valid outputs. All-question F1 counts capped and invalid outputs as zero. Cache is persistent storage after prefill. Peak is peak GPU allocation and time is the complete request time. Intervals give the central 95% of bootstrap estimates across papers.

| Method | Valid fraction | Valid answer F1 | All-question answer F1 [95% interval] | Evidence F1 | Cache (MiB) | Peak (GiB) / time (s) |
|---|---|---|---|---|---|---|
| Full cache | 0.856 | 0.199 | 0.171 [0.125, 0.221] | 0.232 | 839.1 | 16.09 / 1.87 |
| KIVI, 4 bit | 0.867 | 0.200 | 0.174 [0.129, 0.222] | 0.242 | 267.9 | 15.59 / 2.50 |
| SnapKV (4-bit budget) | 0.689 | 0.121 | 0.083 [0.051, 0.121] | 0.033 | 267.6 | 15.55 / 1.51 |
| KV-Fold (4-bit budget) | 0.822 | 0.162 | 0.133 [0.091, 0.180] | 0.196 | 267.8 | 16.03 / 1.65 |
| Uniform (4-bit budget) | 0.844 | 0.173 | 0.146 [0.102, 0.194] | 0.139 | 267.8 | 16.03 / 1.49 |
| Recency (4-bit budget) | 0.000 | – | 0.000 [0.000, 0.000] | 0.000 | 267.8 | 16.03 / 20.98 |
| KIVI, 2 bit | 0.850 | 0.234 | 0.199 [0.149, 0.250] | 0.191 | 163.4 | 15.44 / 2.10 |
| SnapKV (2-bit budget) | 0.444 | 0.116 | 0.052 [0.023, 0.087] | 0.006 | 163.1 | 15.44 / 1.84 |
| KV-Fold (2-bit budget) | 0.767 | 0.162 | 0.124 [0.081, 0.172] | 0.144 | 163.3 | 16.03 / 1.55 |
| Uniform (2-bit budget) | 0.839 | 0.143 | 0.120 [0.079, 0.166] | 0.090 | 163.3 | 16.03 / 1.35 |
| Recency (2-bit budget) | 0.000 | – | 0.000 [0.000, 0.000] | 0.000 | 163.3 | 16.03 / 19.78 |

Table 22 gives complete request times including construction and generation. The first 4-bit KIVI request on each of two shards spent 19.31 and 17.61 seconds in construction, compared with a median of 0.65 seconds. Excluding the first paper from each shard leaves 174 requests per method and changes KIVI’s mean complete request time from 2.50 to 2.29 seconds. The methods generate different numbers of tokens.

Figure 5: Compression methods on 180 questions from 60 QASPER papers. Each row shows (A) retained KV memory after prefill, (B) mean request time including construction, selection and generation, and (C) mean answer F1 with an unadjusted 95% bootstrap interval over papers. Within each block, selectors use the byte budget of the indicated KIVI precision. The two highlighted rows use question-aware KV-Fold selection.

Table 21: Paired differences for compression methods (60 papers, 180 registered question pairs, 20,000 centered-bootstrap resamples, Holm step-down across the 8 primary Answer F1 contrasts). Secondary valid-pair and Evidence F1 differences are descriptive.

| Methods ($A - B$) | Answer F1 difference [95% interval] | Holm $p$ | Both valid fraction ($n/N$) | $\Delta$Answer F1 both valid | Evidence F1 difference |
|---|---|---|---|---|---|
| KV-Fold (4b) $-$ KIVI (4b) | $-0.040$ [$-0.074$, $-0.008$] | 0.0612 | 0.750 (135/180) | $-0.034$ | $-0.046$ |
| KV-Fold (4b) $-$ SnapKV (4b) | $+0.050$ [$+0.019$, $+0.085$] | 0.0165 | 0.650 (117/180) | $+0.037$ | $+0.163$ |
| KV-Fold (4b) $-$ Uniform (4b) | $-0.012$ [$-0.057$, $+0.031$] | 1.0000 | 0.733 (132/180) | $-0.009$ | $+0.057$ |
| KV-Fold (4b) $-$ Recency (4b) | $+0.133$ [$+0.091$, $+0.179$] | 0.0004 | 0.000 (0/180) | – | $+0.196$ |
| KIVI (4b) $-$ Full cache | $+0.003$ [$-0.009$, $+0.018$] | 1.0000 | 0.839 (151/180) | $-0.001$ | $+0.010$ |
| KV-Fold (4b) $-$ Full cache | $-0.037$ [$-0.069$, $-0.008$] | 0.0612 | 0.761 (137/180) | $-0.033$ | $-0.036$ |
| KV-Fold (2b) $-$ KIVI (2b) | $-0.074$ [$-0.115$, $-0.036$] | 0.0017 | 0.689 (124/180) | $-0.049$ | $-0.048$ |
| KV-Fold (2b) $-$ SnapKV (2b) | $+0.073$ [$+0.029$, $+0.120$] | 0.0114 | 0.411 (74/180) | $+0.026$ | $+0.138$ |

Table 22: Complete request times, output lengths and an exploratory cold-start sensitivity. The last column excludes the first paper from each of two shards (174 requests on 58 papers), with a 95% paper-bootstrap interval.

| Method | Output tokens mean / median | Build (s) mean / median | Decode (s) mean / median | Mean time (s) | Mean time (s) excluding first papers |
|---|---|---|---|---|---|
| Full cache | 48.0 / 40.5 | 0.51 / 0.41 | 1.36 / 1.11 | 1.87 | 1.86 [1.63, 2.11] |
| KIVI, 4 bit | 50.9 / 42.0 | 1.11 / 0.65 | 1.39 / 1.09 | 2.50 | 2.29 [2.07, 2.53] |
| SnapKV (4-bit budget) | 55.3 / 38.5 | 0.56 / 0.42 | 0.95 / 0.66 | 1.51 | 1.48 [1.29, 1.73] |
| KV-Fold (4-bit budget) | 47.2 / 36.0 | 0.74 / 0.62 | 0.91 / 0.68 | 1.65 | 1.64 [1.49, 1.83] |
| Uniform (4-bit budget) | 46.2 / 34.0 | 0.60 / 0.50 | 0.89 / 0.66 | 1.49 | 1.49 [1.34, 1.67] |
| Recency (4-bit budget) | 997.9 / 1024.0 | 0.60 / 0.50 | 20.37 / 20.20 | 20.98 | 20.91 [20.09, 21.78] |
| KIVI, 2 bit | 57.2 / 45.5 | 0.60 / 0.45 | 1.50 / 1.18 | 2.10 | 2.09 [1.90, 2.28] |
| SnapKV (2-bit budget) | 76.9 / 60.0 | 0.52 / 0.42 | 1.32 / 1.03 | 1.84 | 1.86 [1.66, 2.11] |
| KV-Fold (2-bit budget) | 45.4 / 35.0 | 0.74 / 0.62 | 0.81 / 0.63 | 1.55 | 1.53 [1.40, 1.70] |
| Uniform (2-bit budget) | 42.5 / 34.0 | 0.60 / 0.50 | 0.75 / 0.59 | 1.35 | 1.34 [1.23, 1.47] |
| Recency (2-bit budget) | 1018.4 / 1024.0 | 0.60 / 0.49 | 19.19 / 18.81 | 19.78 | 19.76 [19.30, 20.28] |

### M.2 FIXED SPARSE CACHES FOR QUESTIONS WITHHELD DURING SELECTION

We reused a single document cache for three questions about each paper and scored the last two as unseen questions. We selected those questions before generation, then withheld their text until selection was complete. At 25% of document positions, selection by attention from the document achieved mean answer F1 of 0.137 and uniform selection achieved 0.153, compared with 0.165 for the full cache. Evidence F1 fell from 0.215 to 0.125 and 0.123. BM25 could read each new question before retrieving text and achieved evidence F1 of 0.222 with at most 16 KiB of text per request. Table 23 gives all six conditions. This experiment uses different information and a larger budget than the 36-position question-aware single-fact test.

Table 23: Scores for 60 first questions and 120 unseen questions. On unseen questions we report answer F1 among valid outputs and across all questions, and evidence F1 across all questions. Coverage is the fraction of gold evidence tokens retained. MiB measures the stored document cache or retrieved BM25 text, excluding the search index.

| Method | First question answer F1 | Unseen valid F1 | Unseen answer F1 [95% interval] | Unseen evidence F1 | Coverage | MiB |
|---|---|---|---|---|---|---|
| Full document | 0.181 | 0.198 | 0.165 [0.113, 0.220] | 0.215 | 1.000 | 811.50 |
| Document attention | 0.138 | 0.181 | 0.137 [0.090, 0.188] | 0.125 | 0.281 | 202.88 |
| Uniform | 0.147 | 0.180 | 0.153 [0.098, 0.211] | 0.123 | 0.251 | 202.88 |
| Recency | 0.000 | – | 0.000 [0.000, 0.000] | 0.000 | 0.271 | 202.88 |
| First-question attention | 0.110 | 0.189 | 0.140 [0.088, 0.196] | 0.113 | 0.257 | 202.88 |
| BM25 text | 0.156 | 0.165 | 0.136 [0.088, 0.187] | 0.222 | 0.835 | 0.014 |

We committed each document-only selection and its retained indices before opening any question. The attention selector uses the final 64 source queries with causal masking and four reserved initial positions. The first-question selector can read the first question before choosing positions, then uses the same selection on both unseen questions. The comparisons in Table 24 pair the methods on those two unseen questions.

The paired analysis also measures how much of the difference remains when both methods return valid responses. For document attention and the complete cache, 80 such pairs span 51 papers. Averaging first within these papers, the difference in answer F1 was $-0.008$ (95% interval $[-0.050, 0.037]$). The difference in evidence F1 was $-0.139$ ($[-0.231, -0.051]$). These secondary intervals are unadjusted. Restricting the sample changes both the questions and the weights, so these comparisons cannot replace the scores on all 120 questions.

We checked execution of the compact cache against a full-cache calculation that masks all discarded positions. For two selectors on each of 20 papers, we compared up to 48 greedy tokens or the first end token. All 40 first tokens matched, 39 of 40 complete checked prefixes matched, and 1,361 of 1,369 checked tokens agreed. A diagnostic recovered identical retained KV slices across all 32 layers in the single divergent example. Using eager attention for both implementations produced identical 48-token prefixes. With FlashAttention the logits for the two leading tokens rounded to the same FP16 value (18.796875) at the first divergence. Eager attention separated them by one representable step (0.015625), and the two implementations chose different tokens.

Figure 6: Fixed-cache reuse on 60 QASPER papers. (A) Answer F1 for the first question on each paper and the two unseen questions. Error bars give unadjusted 95% paper-bootstrap intervals on the 120 unseen questions. (B) Fraction of gold evidence tokens retained for the unseen questions in each document cache or the BM25 text (up to 16 KiB). Separate reference checks gave 40/40 matching first tokens, 39/40 matching prefixes of up to 48 tokens and 1,361/1,369 matching tokens overall (99.42%). Mean agreement per check was 99.58%.

### M.3 MEMORY DURING CACHE CONSTRUCTION AND SUBSEQUENT QUESTION ANSWERING

With 64-token chunks and at most 512 persistent positions, both bounded policies used 64 MiB of carried KV state plus 8 MiB of transient growth. At 24,576 tokens the dense cache occupied 3,072 MiB.

Table 24: Fixed-cache comparisons on unseen questions ($q_1, q_2$). Paired-paper contrasts (60 papers, 120 unseen question pairs, 20,000 centered-bootstrap resamples, Holm step-down on primary Answer F1 contrasts).

| Methods ($A - B$) | Answer F1 difference [95% interval] | Holm $p$ | Both valid fraction ($n/N$) | $\Delta$Answer F1 both valid | Evidence F1 difference [95% interval] |
|---|---|---|---|---|---|
| Doc. attn. $-$ Uniform | $-0.015$ [$-0.067$, $+0.034$] | 1.0000 | 0.683 (82/120) | $+0.004$ | $+0.002$ [$-0.057$, $+0.062$] |
| Doc. attn. $-$ Recency | $+0.137$ [$+0.090$, $+0.189$] | 0.0003 | 0.000 (0/120) | – | $+0.125$ [$+0.076$, $+0.178$] |
| Doc. attn. $-$ First question | $-0.003$ [$-0.046$, $+0.037$] | 1.0000 | 0.625 (75/120) | $-0.002$ | $+0.012$ [$-0.059$, $+0.084$] |
| Doc. attn. $-$ Full cache | $-0.028$ [$-0.074$, $+0.016$] | 1.0000 | 0.667 (80/120) | $-0.008$ | $-0.090$ [$-0.155$, $-0.023$] |
| First question $-$ Full cache | $-0.025$ [$-0.069$, $+0.020$] | 1.0000 | 0.675 (81/120) | $-0.025$ | $-0.102$ [$-0.179$, $-0.026$] |
| Doc. attn. $-$ BM25 text | $+0.001$ [$-0.051$, $+0.053$] | 1.0000 | 0.658 (79/120) | $+0.010$ | $-0.096$ [$-0.168$, $-0.026$] |

Including model weights, peak allocated GPU memory was 17.41 GiB for dense construction and 14.17 GiB for both bounded policies. Allocator reservations were 32.78 and 14.38 GiB, respectively. In the separate complete-document QA test, trailing-only retention reached the generation cap on all 90 questions. Keeping four initial positions and the most recent 508 yielded 72 valid answers, compared with 76 for the dense baseline.

The memory study uses four prefixes per book (512, 2,048, 8,192 and 24,576 tokens). The QA study uses the complete text of each paper. Keeping four initial positions gave mean answer F1 of 0.199, compared with 0.218 for dense construction (paired difference $-0.020$, 95% interval $[-0.076, 0.033]$). Evidence F1 fell from 0.204 to 0.050. For five questions all annotated evidence was inside the final 512 source tokens, nine had partial overlap, 65 had all mapped evidence outside, and eleven had no mapped evidence spans. The small group sizes limit interpretation of the breakdown in Table 25.

Table 25: Memory on 12 PG-19 books at 24,576 tokens and answer F1 on 90 complete-document QASPER questions. The last four columns group questions by where their annotated evidence fell relative to the final 512 source tokens. Eleven questions had no mapped evidence.

| Condition | 24.5K KV (MiB) | Peak GPU (GiB) | Valid Rate | All 90 Delivery F1 [95% CI] | Entirely ≤512 (5) | Partly ≤512 (9) | Entirely >512 (65) | Unmapped (11) |
|---|---|---|---|---|---|---|---|---|
| Full cache | 3072.0 | 17.41 | 0.844 | 0.218 [0.147, 0.297] | 0.025 | 0.175 | 0.261 | 0.091 |
| Recent 512 | 64.0 | 14.17 | 0.000 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 0.000 |
| First 4 + recent 508 | 64.0 | 14.17 | 0.800 | 0.199 [0.133, 0.270] | 0.025 | 0.161 | 0.235 | 0.091 |

### M.4 TIMING A TRANSFORMATION INSIDE THE RECURRENCE

The model can attend to different values once a transformation has changed its cache. The resulting hidden states also determine the keys that will be written for the next chunk. We measured this second effect by comparing newly computed keys before applying any quantization to them. With a transformation every 512 tokens, mean relative $L_2$ key drift at 16,384 tokens was 1.81% (95% interval [1.77%, 1.87%]). We average the relative norm differences over 512-token chunks following the first, then over layers and books. Mean KL divergence from the reference distribution to the transformed distribution was 0.00118 with this schedule and 0.00099 with a single transformation after prefill.

We used 30 separate PG-19 books with 4,096- and 16,384-token prefixes. We supplied the first token after each prefix and scored the following 512 reference tokens by teacher forcing. The quantizer rounds and reconstructs keys in 32-position groups per channel and values in 32-channel groups per token, with the trailing 32 tokens in full precision. This mechanism study uses FP16 storage throughout. We applied the operator once after prefill, repeatedly to successive prefixes of that fixed cache, or during construction at intervals of 512 or 2,048 tokens. An unchanged cache supplies the reference. Repeating the operation on the fixed cache entails no new prefix projections. The mean repeat-minus-once continuation NLL difference was $-0.000025$ nats per token at 4,096 tokens and $-0.000008$ at 16,384.

Table 26 gives the observed drift, continuation loss and KL divergence. We report the four registered paired loss comparisons in Table 27. The initial analysis omitted the comparison of the 512- and 2,048-token schedules and included two fixed-cache diagnostics. We recovered the omitted comparison from the same outputs and restored the registered family for multiplicity adjustment. At 16,384 tokens the paired loss difference between the every-512 and once-after-prefill schedules was $-0.000139$ nats per token ($[-0.000807, 0.000542]$).

Figure 7: Bounded construction on 12 PG-19 books and 30 QASPER papers. (A) Retained KV cache memory and (B) PyTorch peak GPU allocated memory across PG-19 prefix lengths (64-token chunks, 512 retained positions). (C) Complete-document QASPER delivery Answer F1 across all 90 questions partitioned into the four mutually exclusive gold-evidence location categories relative to the trailing 512 source tokens.

Figure 2 in the main text shows the changes by layer and by chunk. At 16,384 tokens, rounding every 512 tokens left the new first-layer keys and values unchanged on all 30 books. Over the final four layers, mean relative changes were 2.04% for keys and 3.92% for values, before rounding those entries.

Table 26: Drift and continuation scores on 30 PG-19 books. Key drift is the relative $L_2$ difference from the unchanged model. New keys are measured before their own quantization. The fixed-cache row (<sup>†</sup>) has no new prefix projections. The continuation contains 512 teacher-forced tokens.

| Prefix | Schedule | New-key drift | Stored-key drift | KL | NLL | $\Delta$NLL vs. unchanged [95% interval] |
|---|---|---|---|---|---|---|
| 4096 | Unchanged | 0.0000 | 0.0000 | 0.00000 | 1.9480 | 0.0000 [0.0000, 0.0000] |
| 4096 | Once after prefill | 0.0000 | 0.0422 | 0.00087 | 1.9490 | 0.0010 [0.0004, 0.0017] |
| 4096 | Repeat on fixed cache | 0.0000<sup>†</sup> | 0.0422 | 0.00087 | 1.9490 | 0.0010 [0.0003, 0.0016] |
| 4096 | Every 2,048 tokens | 0.0097 | 0.0442 | 0.00098 | 1.9488 | 0.0008 [-0.0001, 0.0015] |
| 4096 | Every 512 tokens | 0.0181 | 0.0460 | 0.00104 | 1.9488 | 0.0008 [-0.0002, 0.0017] |
| 16384 | Unchanged | 0.0000 | 0.0000 | 0.00000 | 1.9401 | 0.0000 [0.0000, 0.0000] |
| 16384 | Once after prefill | 0.0000 | 0.0415 | 0.00099 | 1.9407 | 0.0005 [-0.0004, 0.0016] |
| 16384 | Repeat on fixed cache | 0.0000<sup>†</sup> | 0.0415 | 0.00099 | 1.9407 | 0.0005 [-0.0004, 0.0016] |
| 16384 | Every 2,048 tokens | 0.0156 | 0.0450 | 0.00113 | 1.9408 | 0.0007 [-0.0005, 0.0020] |
| 16384 | Every 512 tokens | 0.0181 | 0.0457 | 0.00118 | 1.9405 | 0.0004 [-0.0008, 0.0016] |

Table 27: Paired differences in continuation NLL (nats per token) across 30 books with unadjusted 95% bootstrap intervals. The final three columns give Holm-adjusted values for the four registered contrasts, the five contrasts in the initial analysis, and the union of six in a sensitivity analysis. A dash marks a comparison outside the corresponding family.

| Prefix | Schedule difference | $\Delta$NLL [95% interval] | Raw $p$ | Registered family | Initial analysis | Union |
|---|---|---|---|---|---|---|
| 4096 | Every 512 $-$ Once | -0.000254 [-0.000837, +0.000347] | 0.3977 | 0.8010 | 1.0000 | 1.0000 |
| 4096 | Every 2,048 $-$ Once | -0.000268 [-0.000743, +0.000197] | 0.2670 | 0.8010 | 1.0000 | 1.0000 |
| 4096 | Every 512 $-$ Every 2,048 | +0.000014 [-0.000461, +0.000491] | 0.9556 | 0.9556 | – | 1.0000 |
| 4096 | Once $-$ Unchanged | +0.001043 [+0.000353, +0.001661] | 0.0030 | 0.0122 | 0.0152 | 0.0183 |
| 4096 | Every 512 $-$ Fixed repeat (diag.) | -0.000229 [-0.000798, +0.000344] | 0.4317 | – | 1.0000 | 1.0000 |
| 4096 | Fixed repeat $-$ Once (diag.) | -0.000025 [-0.000084, +0.000035] | 0.4094 | – | 1.0000 | 1.0000 |
| 16384 | Every 512 $-$ Once | -0.000139 [-0.000807, +0.000542] | 0.6851 | 1.0000 | 1.0000 | 1.0000 |
| 16384 | Every 2,048 $-$ Once | +0.000168 [-0.000544, +0.000890] | 0.6504 | 1.0000 | 1.0000 | 1.0000 |
| 16384 | Every 512 $-$ Every 2,048 | -0.000307 [-0.000781, +0.000117] | 0.1780 | 0.7122 | – | 1.0000 |
| 16384 | Once $-$ Unchanged | +0.000530 [-0.000400, +0.001599] | 0.2974 | 0.8923 | 1.0000 | 1.0000 |
| 16384 | Every 512 $-$ Fixed repeat (diag.) | -0.000131 [-0.000791, +0.000537] | 0.6988 | – | 1.0000 | 1.0000 |
| 16384 | Fixed repeat $-$ Once (diag.) | -0.000008 [-0.000042, +0.000024] | 0.6154 | – | 1.0000 | 1.0000 |

## N EXPLORATORY COMPARISON WITH A KVQUANT-STYLE CACHE

We tested a local implementation of several KVQuant design choices (Hooper et al., 2024) on Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct and Qwen3-8B. After building the complete document cache, we packed keys per channel before their RoPE rotation and values per token. The reader used fixed nonuniform 2-bit or 4-bit codebooks and stored a sparse correction for 1% of entries. It kept the first four and the last 32 source positions in full precision. These measurements characterize our adapter and its decoder. The published KVQuant calibration and inference pipeline would require a separate evaluation. The upstream Mistral KIVI and SnapKV comparison appears in Appendix M.1.

Each model and method saw the same 180 answerable questions from 60 QASPER papers (three per paper) and 60 MuSiQue multihop questions (one per passage bundle) from the training splits (Dasigi et al., 2021; Trivedi et al., 2022). The confirmation panels were fixed separately from development examples. The later Mistral study excluded all 60 of these papers. Across tokenizers, the recorded source lengths were 4,831–16,293 tokens for QASPER and 1,660–3,616 for MuSiQue. We decoded greedily and scored the extracted answer by its highest normalized token F1 against the answer references or aliases. Outputs reaching the 4,096-token cap received zero. This evaluation scored answers only.

Table 28: Mean answer F1 for each model on the same questions. All 180 QASPER or 60 MuSiQue questions contribute to each mean. On QASPER the 2-bit Qwen2.5 reader reached the cap four times. On MuSiQue the dense, 2-bit and 4-bit Llama readers reached it six, nine and five times, respectively, and the 2-bit Qwen2.5 reader reached it twice. All other outputs completed.

| Model | QASPER Dense | QASPER 2-bit | QASPER 4-bit | MuSiQue Dense | MuSiQue 2-bit | MuSiQue 4-bit |
|---|---|---|---|---|---|---|
| Llama-3.1-8B-Instruct | .361 | .326 | .373 | .539 | .508 | .556 |
| Qwen2.5-7B-Instruct | .235 | .154 | .223 | .342 | .296 | .275 |
| Qwen3-8B | .317 | .274 | .317 | .428 | .286 | .455 |

Four-bit storage gave higher answer F1 than two-bit storage on all three models on QASPER. On MuSiQue the ordering reversed for Qwen2.5. Across models, the 2-bit and 4-bit representations averaged about 17% and 29% of dense source-cache bytes on QASPER, and 18% and 30% on MuSiQue. These ratios count stored cache tensors, including metadata and outlier corrections. Peak memory during cache construction and serving includes additional allocations.
