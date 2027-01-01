# NarrowSpec: Draft Hidden Width Need Not Match the Target in Speculative Decoding

> **Paper metadata**
>
> - **Authors:** Alagappan Valliappan, Ankit More, Dheevatsa Mudigere, Jatin Mitra
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-11-18
> - **Identifier:** arXiv:2611.23835v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2611.23835v1)
> - **Ingest source:** `README/Papers/pdfs/narrowspec-draft-hidden-width-need-not-match-the-target-in-speculative-decoding.pdf` ([PDF](https://arxiv.org/pdf/2611.23835))
> - **Source SHA-256:** `04e0a581d7883ce622f266db76aff7dcdd1a92c392f5b6195eb9e2f78c6248af`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30
> - **Transcription check:** [Matching manuscript](https://arxiv.org/html/2611.23835v1) — panel captions for Figure 5; HTML SHA-256 `c692bab53d4afc0b9585ff98d093be73982ac41399275ac3a926ca8742534052`.

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](./medusa-simple-llm-inference-acceleration-framework-with-multiple-decoding-heads.md) — Compare learned drafters at a fixed target verification budget.
- **Papers:** [SPEED-Bench: A Unified and Diverse Benchmark for Speculative Decoding](./speed-bench-a-unified-and-diverse-benchmark-for-speculative-decoding.md) — cited in references (arXiv:2604.09557)

---

# NarrowSpec: Draft Hidden Width Need Not Match the Target in Speculative Decoding

Alagappan Valliappan<sup>†</sup> Ankit More Dheevatsa Mudigere Jatin Mitra NVIDIA

## Abstract

Speculative decoding is widely used to speed up generation in large language models (LLMs), with a small _draft_ model proposing tokens that one forward pass of the _target_ model verifies. Draft models that read the target’s hidden states, such as DFlash and EAGLE-3, typically inherit the target’s hidden width. We show that the draft’s whole residual stream can run at half or a quarter of that width while largely preserving acceptance. For DFlash, which borrows the target’s vocabulary projection, the trained output adapter _folds_ into it, giving one narrower projection with logits unchanged up to floating-point rounding. We test two drafter families, **DFlash** and **EAGLE-3** , on **two targets** , Qwen3-8B (NVFP4) and GPT-OSS-20B (MXFP4), in SGLang on a **B200** and a **DGX Spark (GB10)** . At batch size 1 and temperature 0, narrowing the draft to half or a quarter width speeds up end-to-end decoding by **1.06–1.12** _×_ on B200 and **1.13–1.44** _×_ on GB10. The speedup holds at larger batch sizes. From batch 32 to the largest batch each GPU fits, narrowing reaches up to **1.21** _×_ on both GPUs, and no narrow draft is slower than full width. 

## 1 Introduction

Speculative decoding (SD) [Leviathan et al., 2023, Chen et al., 2023] cuts the per-token latency of autoregressive generation. A small, fast draft proposes candidate tokens, and the target verifies them all in one batched forward pass and accepts the longest correct prefix. Let AL be the acceptance length, the mean number of tokens committed per verify step, and let _T_ iter be the cost of one speculative iteration. The time per output token, a decode-only metric that excludes prefill, is then

$$
\mathrm{TPOT} = \frac{T_{\mathrm{iter}}}{\mathrm{AL}}, \qquad T_{\mathrm{iter}} \approx t_{\mathrm{verify}} + t_{\mathrm{draft}}. \tag{1}
$$

Equation 1 gives two ways to reduce the time per output token, raising AL or lowering _T_ iter. Much of the literature has focused on raising AL, with drafts conditioned on the target’s hidden states [Li et al., 2024a,b, 2025], extra prediction heads [Cai et al., 2024, Gloeckle et al., 2024, DeepSeek-AI et al., 2024] or trees of candidates [Miao et al., 2024, Chen et al., 2024b]. While effective, these techniques add work on the draft side, the verify side, or both. Alternatively, a growing body of work lowers _T_ iter. It shortens what the draft attends to, drafts with fewer layers, trims the vocabulary projection, makes verification sparser, or stops drafting earlier (§8). Each of these techniques optimizes one component or one decision and leaves the rest of the iteration as is. 

**Often overlooked in prior work is the draft’s residual hidden width, which is usually set equal to the target’s hidden width.** _Feature-conditioned_ drafters, such as DFlash, EAGLE-3 and MTP drafters, read hidden states tapped from the target and typically run their entire residual stream at the target’s width. We show that the draft can run at half or even a quarter of this width while largely preserving acceptance. 

**Narrowing the whole draft.** Every block of the draft reads and writes its residual stream, so narrowing it shrinks every projection in the draft at once. The narrow draft is trained from scratch at its own width, with adapters wherever it meets target-width tensors and matching support in the serving engine (§2). A drafter that borrows the target’s vocabulary projection, as DFlash does, trains an output adapter back to target width. At inference we _fold_ the two, once, into a single narrower projection whose logits are unchanged up to floating-point rounding. Prior work compresses only the vocabulary projection [Plaksin et al., 2026] or fixes a drafter’s width without comparing alternatives [Gemma Team et al., 2026] (§8). We make width the object of study. For drafters trained on a frozen target, we measure how much width can be removed, what that costs in AL and what it buys end to end, for a block-parallel drafter (DFlash) and an autoregressive one (EAGLE-3), on a dense and an MoE target. 

† Corresponding author: `avalliappan@nvidia.com`

**What we find.** For each draft family and target model, we train every width on identical data and evaluate on the 880-prompt qualitative split of SPEED-Bench [Abramovich et al., 2026], which spans 11 categories from coding and math to RAG and roleplay. We serve the drafts on a B200 and repeat the measurements on a DGX Spark (GB10) and, for DFlash on Qwen3-8B, an H100. Across both drafters and both targets we find four things. 

- **The draft’s hidden width does not need to match the target’s.** On the 880-prompt panel, halving costs at most 3.0% acceptance, and none in two of the four drafter–target pairs, while quartering costs 2.1–5.4%. At temperature 0 and batch 1 on B200, halving gives **1.06–1.09** _×_ end to end and quartering **1.06–1.12** _×_ (Table 3). 

- **The gain is larger on lower-bandwidth GPUs.** On GB10 the four pairs give **1.13–1.23** _×_ at half width and **1.20–1.44** _×_ at quarter width, with acceptance costs within 1.8 points of B200’s (Table 4). The quarter-width draft runs 1.43–1.75 _×_ faster than the full-width draft on B200, where its narrowed kernels are too short to reach peak bandwidth, and 3.44–3.87 _×_ on GB10, where they stay near it (§7). On an H100, which sits between the two in bandwidth, DFlash on Qwen3-8B decodes **1.11** _×_ faster at both widths, against 1.09 _×_ and 1.06 _×_ on B200. 

- **The benefit persists across batch size and context length.** On B200, from batch 1 to 512, half width decodes up to 1.16 _×_ faster end to end and quarter width up to 1.21 _×_ , and both stay at or above parity. On GB10 the extra gain is largest at small batch, and from batch 32 to 256 it narrows toward B200’s. On B200, from 8k to 32k context, no _T_ iter speedup changes by more than 1.6% (§6). 

- **The saving is spread across the draft, and folding lets a borrowed head narrow exactly.** In three of the four pairs, the MLP and attention projections across the draft’s layers supply 50–60% of the draft-body saving. Folding lets a narrow DFlash draft read a head 2 _×_ or 4 _×_ smaller than the target’s, with the same logits up to rounding, and that head supplies 38–44% of DFlash’s draft-body saving (§5). 

## 2 Method

Write _d_ t and _d_ d for the target’s and the draft’s hidden widths, _V_ for the vocabulary size, and _h_ t _∈_ R<sup>_d_t</sup> and _h_ d _∈_ R<sup>_d_d</sup> for their hidden states. A feature-conditioned draft meets the target at two ends. Its input includes _d_ t-wide hidden states tapped from the target, and after its layers it outputs a distribution over the target’s _V_ tokens. The residual stream that runs through those layers need not be _d_ t wide. We set it to _d_ t _/_ 2 or _d_ t _/_ 4. Every block of the draft shares the residual stream, so narrowing it shrinks every projection that reads or writes it. That includes the attention projections and MLP of every layer, the projection that brings in the target’s features, the projections that write the draft’s KV cache, and the projection to the vocabulary (Figure 6 in App. A expands one DFlash layer at full and half width). In both families the head count, head dimension and MLP intermediate size do not change with width. Because the head geometry is fixed, attention itself and the draft’s KV cache keep their size. 

### 2.1 The drafters we narrow

The two families of drafters we study differ in how they draft and in what they borrow from the target (Table 1). **DFlash** [Chen et al., 2026a] is a block-parallel drafter (Figure 1). Its _k_ is the released drafters’ block size, 16 on Qwen3-8B and 8 on GPT-OSS-20B. Each iteration it drafts a block of _k_ positions, the bonus token from the last verify followed by _k −_ 1 mask tokens, in one forward pass over five or eight stacked layers, so it proposes _k −_ 1 tokens. It reads hidden states from five target layers, which a context pre-pass projects into the draft’s KV cache once per iteration, and borrows the target’s embedding and vocabulary projection. On the other hand, **EAGLE-3** [Li et al., 2025] is a single decoder layer that runs autoregressively (Figure 3). For EAGLE-3, _k_ is the number of draft steps per iteration, each proposing one token, so it proposes _k_ =7 tokens. The first step reads the tokens the target just accepted, including the bonus token, with their three tapped target layers concatenated to 3 _d_ t. Only the bonus token’s position continues the chain, and the others only write the draft’s KV cache. Steps 2–7 each draft one token per request from the draft’s own previous token and hidden state. At every step the token’s embedding and the hidden state are concatenated to 2 _d_ d before the decoder layer. EAGLE-3 borrows the target’s token embedding and trains its own vocabulary projection over a pruned vocabulary of 32,000 entries on Qwen3-8B and 64,000 on GPT-OSS-20B, with a lookup table that maps each draft token to its target id. Together, the two families cover parallel and autoregressive drafting, and a borrowed and a self-trained vocabulary projection, so the width result is tested on both sides of each choice.

**Table 1: The two drafter families.** Both narrow the whole residual stream and differ in how it reaches the vocabulary. DFlash uses the target’s head and folds the output adapter into it. EAGLE-3 trains its own head over a pruned vocabulary. Pairs of values are Qwen3-8B / GPT-OSS-20B.

||**DFlash**|**EAGLE-3**|
|---|---|---|
|Draft body|5 / 8 stacked layers|**one** layer, run k=7 times|
|Drafting|block-parallel, one block per anchor|autoregressive chain|
|LM head|target’s, V × d_t, borrowed frozen|**its own**, 32K / 64K × d_d, trained|
|Head at narrow width|folded: W_fold = W_lm W_out, V × d_d|already at d_d, no head fold needed|
|Input adapter at serving|runtime GEMM, 4.2–7.2 µs|**zero** — folded into `embed_tokens`|
|Output adapter|d_d → d_t, folded away at load|none|
|Target taps|5 layers|3 layers|





**Figure 1: One DFlash decode iteration and where draft width acts.** Blue parts run at draft width _d_ d, grey parts at target width _d_ t or independent of width, and trapezoids are projections that change width. The draft has _L_ =5 layers on Qwen3-8B and 8 on GPT-OSS-20B. Dashed orange marks the training-only path. Training routes the draft through an output adapter to the target’s frozen LM head. At load for inference, the two are folded into one narrow head. 

### 2.2 Training a narrow draft

The narrow draft is trained from scratch at its own width, with an adapter wherever it meets a target-width tensor (the trapezoids in Figures 1 and 3). In both families the concat projection `fc` maps the tapped target hidden states _h_ t, from 5 _d_ t in DFlash and 3 _d_ t in EAGLE-3, down to _d_ d before anything else runs, so every decoder layer reads a narrow input. DFlash’s context _K/V_ projection reads `fc` ’s output and so narrows with no adapter of its own (§2.4). Token embeddings come from the target’s _V × d_ t table and pass through a _d_ t _→ d_ d input adapter. 

The families differ at the output. DFlash scores with the target’s vocabulary projection _W_ lm _∈_ R<sup>_V ×d_t</sup> , which expects a _d_ t-wide input. Training therefore adds an output adapter _W_ out _∈_ R<sup>_d_t</sup><sup>_×d_d</sup> that maps the narrow state back up, _h_ up = _W_ out _h_ d, and computes logits _W_ lm _h_ up (the dashed path in Figure 1) using the target’s frozen LM head. EAGLE-3 trains its own vocabulary projection at _d_ d, so it narrows with the rest of the draft and needs no output adapter. 

### 2.3 Serving a narrow draft

**Folding the output adapter in DFlash.** Served as trained, every DFlash iteration would run the output adapter _W_ out and then the target’s full-width LM head _W_ lm. Our narrow drafts run their final norm at _d_ d, before _W_ out, so nothing non-linear sits between the two maps, and at load we combine them into one (Figure 2),

$$
W_{\mathrm{lm}}(W_{\mathrm{out}} h_{\mathrm{d}}) = W_{\mathrm{fold}} h_{\mathrm{d}}, \qquad W_{\mathrm{fold}} = W_{\mathrm{lm}} W_{\mathrm{out}} \in \mathbb{R}^{V \times d_{\mathrm{d}}}. \tag{2}
$$

computed once. At serving time a single GEMM goes from draft width straight to the vocabulary and the output adapter never runs. Both of our targets keep their vocabulary projections in BF16. Folding changes the order of floating-point operations and replaces the rounding of _h_ up with a rounding of _W_ fold, so folded and unfolded logits need not be bitwise identical. On our trained half-width Qwen3-8B adapter and real draft states, folded logits are slightly closer to an FP64 reference than unfolded ones (App. B). The width study uses BF16 heads. The quantized drafts of App. J are folded the same way, from the BF16 head, and only then is _W_ fold quantized once to NVFP4. We do not evaluate folding a target head that is already quantized. Since Q(W_lm W_out) ≠ Q(W_lm) W_out in general, a quantized fold is not guaranteed to match the unfolded quantized computation (App. B.1). The folded _V × d_ d head costs resident memory alongside the target’s own, but cuts the bytes the draft reads per step. On Qwen3-8B the head GEMM and its argmax kernel together drop from 218.5 to 65.4 _µ_ s at quarter width (Table 6), and across both targets it supplies 38–44% of DFlash’s draft-body saving (App. F).

**Figure 2: LM-head folding.** The output adapter _W_ out and the target head _W_ lm are both linear, so _W_ fold = _W_ lm _W_ out is computed once at load and serving runs one GEMM from draft width to the vocabulary. The composition is algebraically exact, and in finite precision the logits differ only by rounding (App. B).

**Figure 3: One EAGLE-3 decode iteration and where draft width acts.** Colours and shapes as in Figure 1. One decoder layer runs _k_ times. Step 1 reads the tokens just accepted, with their three tapped target layers through `fc` . Later steps read the draft’s own previous token and hidden state. Training (dashed orange) embeds tokens with the target’s table and a _d_ t _→ d_ d adapter, and export folds the two into the draft’s own narrow table.

**Folding the input adapter in EAGLE-3.** EAGLE-3 multiplies its trained input adapter into the target’s embedding table at export, so the served draft owns a _V × d_ d table and runs no adapter GEMM. This fold is optional. The table takes about 0.6 GB in BF16 at half width on either target, so a memory-constrained deployment can keep the target’s embedding instead and run the input adapter at each of the seven draft steps. It uses the same _d_ t _× d_ d weight as DFlash’s 4.2–7.2 _µ_ s input adapter, but on steps 2–7 it embeds one token per request rather than a block of _k_ . DFlash could fold its input adapter the same way, at the cost of its own _V × d_ d table, but it runs that adapter once per iteration rather than at seven sequential steps, so we keep the target’s embedding there and pay the 4.2–7.2 _µ_ s. 

**Draft latency per iteration is fixed by width and** _k_ **.** Every iteration the draft proposes a fixed number of tokens, _k −_ 1 in DFlash and _k_ in EAGLE-3, **not** the number the target accepts. DFlash drafts a full block every iteration, so its forward pass processes _Bk_ token positions ( _B_ requests, _k_ positions each) _whatever the acceptance_ . Acceptance changes how many tokens are added to the draft’s context, not the size of the block it drafts. EAGLE-3’s first draft forward pass (step 1 in Figure 3) runs `fc` and the decoder layer over the tokens just accepted, so in principle it covers AL positions per request, but SGLang pads it to 8 under CUDA graphs, and every iteration runs all seven passes. In both families the draft’s latency per iteration therefore depends, to first order, on width and _k_ and not on acceptance, which lets Eq. 1 split cleanly into a _T_ iter set by width and an AL set by training.

**Table 2:** Targets, variants and budgets. Both targets quantize the body and keep a BF16 `lm_head` . Within a cell the narrow drafts change `hidden_size` and add width adapters (§2). Data, training-token budget and architecture settings other than residual width are matched, and learning rate and, for EAGLE-3, initialization are selected per width (Table 13). Trainable parameters include the adapters and the EAGLE-3 head, but not the frozen target embedding or any fold. Each corpus regenerates every assistant response with the target at temperature 0.

||**Qwen3-8B**|**GPT-OSS-20B**|
|---|---|---|
|Body / head precision|NVFP4 / **BF16 dense**|MXFP4 MoE / **BF16 dense**|
|Target hidden d_t|4,096|2,880|
|Vocabulary V|151,936|201,088|
|Corpus samples / tokens per epoch|799,936 / 587M|788,544 / 1.04B|
|Generation cap|512|2,048|
|**DFlash draft** — borrows the target’s head, folds its output adapter at load|||
|Widths|4,096 / 2,048 / 1,024|2,880 / 1,440 / 720|
|Layers / intermediate|5 / 12,288|8 / 7,680|
|Block size k|16|8|
|Trainable parameters|1048.6M / 541.1M / 270.5M|784.8M / 400.7M / 200.4M|
|Epochs; reported|6; ep. 5, 2.94B tokens|6; ep. 6, 6.26B tokens|
|Global batch|16|64|
|Reference draft|`z-lab/Qwen3-8B-DFlash-b16`|`z-lab/gpt-oss-20b-DFlash`|
|**EAGLE-3 draft** — one layer × 7 steps, trains its own head at draft width|||
|Widths|4,096 / 2,048 / 1,024|2,880 / 1,440 / 720|
|Layers / intermediate|**1** / 12,288|**1** / 2,880|
|Heads (Q / KV), `head_dim`|32 / 8, 128|64 / 8, 64|
|k (`ttt_length`)|7|7|
|Draft vocabulary|32,000 of 151,936|64,000 of 201,088|
|Trainable parameters|399.5M / 208.2M / 104.1M|275.4M / 141.8M / 70.9M|
|Epochs; reported|3; ep. 3, 1.76B tokens|3; ep. 3, 3.13B tokens|
|Global batch|64|64|
|Reference draft|`RedHatAI/Qwen3-8B-speculator.eagle3`|`RedHatAI/gpt-oss-20b-speculator.eagle3`|

### 2.4 Where width enters the serving path

Narrowing changes four paths in DFlash (Figure 1). **The input adapter** projects the target-table embeddings of the anchor and mask tokens from _d_ t to _d_ d. It is the only added work, 4.2–7.2 _µ_ s per iteration against 212–351 _µ_ s saved elsewhere (Table 23), and the full-width draft has no input adapter. **The concat projection** `fc` exists in every variant and maps the five tapped target hidden states from 5 _d_ t to _d_ d, so every later operation reads a narrow input. **The output adapter** maps _d_ d back to _d_ t in front of the target’s head. Folding absorbs it at load, so it never runs at serving time. **The context** _K/V_ **projections** read `fc` ’s output, so they narrow with no adapter of their own. They run once per iteration and write the draft’s KV cache, whose entries keep their size because head count and head dimension do not change. In EAGLE-3 width enters only at `fc` and the folded embedding table, and its own head and every decoder projection run at _d_ d (Figure 3). 

## 3 Experimental setup

**Variants.** We train DFlash and EAGLE-3 drafts for two targets, Qwen3-8B and GPT-OSS-20B, and call each drafter and target pair a _cell_ , four in total. Each cell has three variants, **full width** (draft width equal to target width, the baseline), **half** and **quarter** . The narrow drafts set their residual width, `hidden_size` , to _d_ t _/_ 2 or _d_ t _/_ 4, which narrows every matrix that reads or writes the residual stream. They also add the adapters of §2. Both drafters map the target’s token embeddings to draft width, which EAGLE-3 folds into its own embedding table, and DFlash adds an output adapter that is folded into the borrowed head when the draft is loaded for inference. Depth, intermediate size, head geometry, vocabulary, data, order and seed stay fixed. **Draft training data.** Prompts come from Nemotron-Post-Training-v2 (English) and CodeAlpaca, but we keep only the user turns. Every assistant response is regenerated by the target itself at temperature 0, so the drafter learns the target’s own outputs. This gives about 800K training samples per target (Table 2). Evaluation prompts are excluded from the training data, and all variants of a cell train on the same processed dataset.

**Table 3: Main result on B200 at temperature 0.** 880 SPEED-Bench qualitative prompts, batch 1, one B200. AL is completion tokens over verify steps. _T_ iter and TPOT exclude each turn’s first decode step, which includes prefill (App. G). ∆AL is relative to our full-width draft, and _stock_ rows are released full-width drafters, shown as training references. Bold marks each cell’s best AL and TPOT speedup. Temperature 1 is in App. D.

|Target|Draft|AL|∆AL|T_iter (ms)|TPOT (ms)|T_iter speedup|**TPOT speedup**|
|---|---|---|---|---|---|---|---|
|**DFlash**||||||||
|Qwen3-8B|full 4,096|4.298|—|3.585|0.834|1.00×|1.00×|
||half 2,048|**4.334**|+0.84%|3.313|0.764|1.08×|**1.09**×|
||quarter 1,024|4.064|−5.44%|3.197|0.787|1.12×|1.06×|
||_stock_ `z-lab`|_4.304_|+0.14%|_3.584_|_0.833_|_1.00×_|_1.00×_|
|GPT-OSS-20B|full 2,880|**4.376**|—|3.342|0.765|1.00×|1.00×|
||half 1,440|4.309|−1.53%|3.115|0.724|1.07×|1.06×|
||quarter 720|4.220|−3.56%|3.002|0.712|1.11×|**1.07**×|
||_stock_ `z-lab`|_4.309_|_−1.53%_|_3.339_|_0.776_|_1.00×_|_0.99×_|
|**EAGLE-3**||||||||
|Qwen3-8B|full 4,096|**3.583**|—|4.236|1.181|1.00×|1.00×|
||half 2,048|3.476|−2.99%|3.796|1.092|1.12×|1.08×|
||quarter 1,024|3.450|−3.71%|3.652|1.058|1.16×|**1.12**×|
||_stock_ `RedHatAI`|_2.846_|_−20.6%_|_4.209_|_1.478_|_1.01×_|_0.80×_|
|GPT-OSS-20B|full 2,880|3.705|—|3.651|0.987|1.00×|1.00×|
||half 1,440|**3.783**|+2.11%|3.414|0.902|1.07×|**1.09**×|
||quarter 720|3.627|−2.11%|3.275|0.902|1.12×|**1.09**×|
||_stock_ `RedHatAI`|_3.413_|_−7.88%_|_3.654_|_1.072_|_1.00×_|_0.92×_|



**Training.** Every variant, including full width, is trained from scratch with SpecForge [SGLang contributors, 2025] on four B200 GPUs, DFlash for six epochs and EAGLE-3 for three, at the best of the learning rates we tested for it. For EAGLE-3 that rate doubles with each halving of width, and its initialization scale is selected per width too (App. C). Within a cell, every variant sees the same data in the same order, for the same number of tokens and epochs, under the same schedule shape. The variants are therefore compared at a matched data budget, not at convergence, and the narrow drafts reach that budget with less training compute. The budget is enough to train competitive drafters. The _stock_ rows of Table 3 evaluate the released full-width checkpoints on the same 880-prompt panel described below. At temperature 0 the `z-lab` DFlash checkpoints are within 1.6% of our DFlash full-width drafts’ acceptance length on both targets, and the `RedHatAI` EAGLE-3 checkpoints trail our EAGLE-3 full-width drafts by 20.6% on Qwen3-8B and 7.9% on GPT-OSS-20B. At temperature 1 `z-lab` stays within 2.0% of ours, while `RedHatAI` pulls 1.4% ahead on GPT-OSS-20B (Table 20). Table 2 lists the full budgets. 

**Inference and metrics.** We serve on one NVIDIA B200 (SM100, 148 SMs, 8 TB/s HBM3e) with TP=1, running SGLang [Zheng et al., 2024] 0.5.18 nightly with paged KV management [Kwon et al., 2023], CUDA graphs and overlap scheduling, and radix cache off. We serve the same drafts, targets and contracts on one NVIDIA GB10, the GPU of the DGX Spark (SM121, 128 GB of LPDDR5x shared with the CPU, 273 GB/s). GB10 keeps every B200 setting it can run. Only the target attention changes, because TRT-LLM MHA runs only on SM100, and SGLang gets less memory because the operating system shares it (Table 24). Acceptance length is **pooled** , meaning total completion tokens divided by total verify steps across the whole panel, so a 20-token reply counts for less than a 4,000-token one. Section 7 also repeats DFlash on Qwen3-8B on an H100. 

**Evaluation contract.** We use the qualitative split of SPEED-Bench [Abramovich et al., 2026], 11 categories of 80 prompts each, 880 in total. We run at temperatures 0 and 1 with seed 7, up to 4,096 new tokens, a 32,768-token context and batch size 1. The context is long enough that no multi-turn prompt overflows in any variant, so every variant completes all 880 prompts. We also run eight standard benchmarks (GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench and Alpaca), 80 prompts each (30 for AIME25), with a 4,096-token context and up to 1,024 new tokens. 

## 4 Results

### 4.1 Headline

On B200, narrowing the draft’s residual width pays off in all four cells. Halving gives **1.06–1.09** _×_ end to end at temperature 0, and quartering gives **1.06–1.12** _×_ . On _T_ iter alone every cell gets faster as the draft narrows, by up to 1.16 _×_ . What separates the cells is acceptance. 

**Halving preserves acceptance closely on the primary panel.** It costs at most 3.0% acceptance in any cell, and in two of the four cells acceptance does not drop. There the half-width draft lands 0.84% (DFlash-Qwen) and 2.11% (EAGLE-3-GPT-OSS) above full width. Each variant is a single training run with one seed, so we read these as parity rather than a gain. Quartering costs 2.1–5.4%.

**Figure 4: Narrowing keeps acceptance close to full width on eight standard benchmarks in three of four cells.** Acceptance length at temperature 0 on B200 (setup in §3). Temperature 1 is in Table 18. 

**Both narrow widths win, and which one wins most depends on the cell.** Halving is fastest on DFlash-Qwen, and quartering on DFlash-GPT-OSS and EAGLE-3-Qwen. On EAGLE-3-GPT-OSS the two tie to three decimals for different reasons, with quarter having the cheaper iteration and half the better acceptance (Table 3). 

**On DGX Spark (GB10) the same drafts gain more.** Halving gives **1.13–1.23** _×_ end to end at temperature 0 and quartering **1.20–1.44** _×_ , and quarter width is the fastest variant in every cell (Table 4, App. H). Narrowing costs acceptance within 1.8 points of what it costs on B200, so the extra gain comes from a faster iteration (§7). 

**Table 4: Main result on DGX Spark (GB10) at temperature 0** , batch 1, same drafts and panel as Table 3. ∆AL is relative to the full-width draft. Full detail is in Table 25.

|Family|Target|∆AL half|∆AL quarter|TPOT speedup half|TPOT speedup quarter|
|---|---|---|---|---|---|
|DFlash|Qwen3-8B|−0.17%|−6.17%|1.20×|**1.26**×|
|DFlash|GPT-OSS-20B|−2.02%|−3.89%|1.13×|**1.20**×|
|EAGLE-3|Qwen3-8B|−3.02%|−2.81%|1.21×|**1.44**×|
|EAGLE-3|GPT-OSS-20B|+0.33%|−2.65%|1.23×|**1.34**×|



### 4.2 Outside the panel’s prompt distribution

We also evaluated every variant on eight standard math, code and chat benchmarks (Figure 4), with acceptance and timing from the same run. **Narrowing keeps acceptance close to full width in three of four cells.** In those three the half-width draft’s acceptance length is within 2.2% of full width on every benchmark, and on DFlash-Qwen it is above full width on 5 of 8. On EAGLE-3-Qwen halving costs 4.3–6.2% acceptance on every benchmark, somewhat more than its 3.0% on the panel. Quartering never costs more than 7.4% acceptance on any benchmark. **The speedup carries over too.** Pooled over the suite at temperature 0, halving speeds up decoding by 1.06–1.09 _×_ and quartering by 1.06–1.10 _×_ , similar to the 880-prompt panel. 

## 5 Top-down latency attribution

We break the speedup down from the top. First we split the iteration into draft and verify, then the draft into decoder layers and the vocabulary projection, and finally the draft’s saving into individual operations. We run all three on all four cells so they line up. Every profile uses the production settings and is checked against an unprofiled run of the same prompt (App. G). The ratios agree to 0.2–0.9%, which is why we can use the proportions in this section to explain the absolute numbers in §4. 

### 5.1 Iteration and draft — the draft shrinks

The draft runs 1.25–1.46 _×_ faster at half width and 1.43–1.75 _×_ faster at quarter width, while verify stays within 1% in every cell. **Verify staying flat across three variants provides a useful internal consistency check.**

**Table 5: The draft shrinks and verify does not.** Per-iteration stage times on B200 at batch 1 under the production settings (App. G).

|Family / target|Draft|t_draft (ms)|vs full|t_verify (ms)|sum, vs full|
|---|---|---|---|---|---|
|DFlash, Qwen3-8B|full 4,096|0.906|—|2.578|3.484|
||half 2,048|0.634|**−30.0%**|2.576 (−0.09%)|3.210 (1.09×)|
||quarter 1,024|0.517|**−43.0%**|2.590 (+0.44%)|3.106 (1.12×)|
|DFlash, GPT-OSS-20B|full 2,880|0.956|—|2.216|3.171|
||half 1,440|0.724|**−24.3%**|2.227 (+0.53%)|2.951 (1.08×)|
||quarter 720|0.641|**−32.9%**|2.202 (−0.62%)|2.842 (1.12×)|
|EAGLE-3, Qwen3-8B|full 4,096|1.439|—|2.735|4.174|
||half 2,048|0.989|**−31.3%**|2.718 (−0.61%)|3.707 (1.13×)|
||quarter 1,024|0.827|**−42.5%**|2.719 (−0.57%)|3.546 (1.18×)|
|EAGLE-3, GPT-OSS-20B|full 2,880|1.134|—|2.598|3.732|
||half 1,440|0.911|**−19.7%**|2.622 (+0.92%)|3.533 (1.06×)|
||quarter 720|0.793|**−30.1%**|2.581 (−0.65%)|3.374 (1.11×)|



**Table 6: Both the decoder layers and the head shrink.** _µ_ s per iteration on B200. The draft total is _t_ draft from Table 5, so its ratios match that table. _Rest_ is the part of _t_ draft outside the layers and the head. For DFlash it is the context pre-pass, block preparation, the final norm and the input adapter, plus inter-kernel gaps on Qwen3-8B, and for EAGLE-3 it is the carry-in GEMM (App. F). 

|Family / target|Draft|draft total t_draft|decoder layers|head + argmax|rest|
|---|---|---|---|---|---|
|DFlash, Qwen3-8B|full 4,096|906.1|527.8|218.5|159.8|
||half|634.1 (1.43×)|373.6 (1.41×)|111.6 (1.96×)|148.9|
||quarter|516.6 (1.75×)|323.4 (1.63×)|65.4 (3.34×)|127.8|
|DFlash, GPT-OSS-20B|full 2,880|955.5|613.4|179.0|163.1|
||half|723.5 (1.32×)|478.4 (1.28×)|99.3 (1.80×)|145.8|
||quarter|640.7 (1.49×)|432.0 (1.42×)|58.5 (3.06×)|150.2|
|EAGLE-3, Qwen3-8B|full 4,096|1439.1|1078.3|342.1|18.7|
||half|989.0 (1.46×)|768.4 (1.40×)|210.0 (1.63×)|10.6|
||quarter|827.1 (1.74×)|684.1 (1.58×)|132.7 (2.58×)|10.3|
|EAGLE-3, GPT-OSS-20B|full 2,880|1134.3|682.7|441.2|10.5|
||half|911.0 (1.25×)|639.1 (1.07×)|264.9 (1.67×)|7.0|
||quarter|792.6 (1.43×)|612.8 (1.11×)|173.0 (2.55×)|6.9|



It holds across two drafter families, a dense target and an MoE target. Within the draft, the decoder layers and the vocabulary projection both shrink in every cell. In three of four cells the decoder layers account for more of the absolute saving. At quarter width they save 181–394 _µ_ s, against 121–209 _µ_ s for the vocabulary projection and its argmax (full minus quarter in Table 6), on DFlash-Qwen, DFlash-GPT-OSS and EAGLE-3-Qwen. EAGLE-3-GPT-OSS, whose single layer is small, is the exception. 

### 5.2 Operations — where the saving comes from

**The saving is spread across the draft.** In three of four cells the MLP projections give 36–49% of the draft-body saving, the attention projections 10–18% and the vocabulary projection 30–44% (App. F). On DFlash the context pre-pass, which these totals leave out, shrinks too (Table 7, outside). The split follows the draft’s shapes. EAGLE-3 on GPT-OSS-20B pairs a 64,000-entry draft vocabulary with an `intermediate_size` of only 2,880, and there the vocabulary projection supplies 81%. At quarter width the vocabulary projection runs 3.08–3.87 _×_ faster and FC1 1.96–3.23 _×_ , while the attention output projection and FC2, which write the residual stream, reach only 1.25–1.92 _×_ . Attention, whose head count, head dimension and block size do not change, stays at 0.96–1.04 _×_ . EAGLE-3-GPT-OSS’s FC2 is slower at half width than at full width because it switches to a different kernel.

**Table 7: Where the draft-side saving comes from.** _µ_ s per iteration on B200, ratio to full width in brackets. _Rest of body_ is attention, norms, activation, sampling, bookkeeping and the DFlash input adapter. _Outside_ covers the DFlash context pre-pass (with inter-kernel gaps on Qwen3-8B) and the EAGLE-3 carry-in GEMM, so each row sums to _t_ draft (Table 5). Per-operation detail is in App. F.

|Family / target|Draft|attn. proj.|MLP|head|rest of body|outside|t_draft|
|---|---|---|---|---|---|---|---|
|DFlash, Qwen3-8B|full 4,096|96.3|271.4|206.2|199.4|132.9|906.1|
||half|70.1 (1.37×)|148.5 (1.83×)|99.4 (2.07×)|203.5 (0.98×)|112.6|634.1 (1.43×)|
||quarter|53.4 (1.80×)|103.2 (2.63×)|53.3 (3.87×)|212.7 (0.94×)|94.0|516.6 (1.75×)|
|DFlash, GPT-OSS-20B|full 2,880|113.7|211.6|166.5|325.3|138.4|955.5|
||half|85.9 (1.32×)|131.8 (1.61×)|86.9 (1.92×)|300.7 (1.08×)|118.2|723.5 (1.32×)|
||quarter|74.8 (1.52×)|101.7 (2.08×)|46.1 (3.61×)|297.8 (1.09×)|120.2|640.7 (1.49×)|
|EAGLE-3, Qwen3-8B|full 4,096|193.1|366.9|304.9|555.5|18.7|1439.1|
||half|121.7 (1.59×)|207.1 (1.77×)|174.2 (1.75×)|475.4 (1.17×)|10.6|989.0 (1.46×)|
||quarter|86.2 (2.24×)|149.6 (2.45×)|96.4 (3.16×)|484.6 (1.15×)|10.3|827.1 (1.74×)|
|EAGLE-3, GPT-OSS-20B|full 2,880|138.6|100.6|403.2|481.4|10.5|1134.3|
||half|99.0 (1.40×)|85.1 (1.18×)|226.0 (1.78×)|493.9 (0.97×)|7.0|911.0 (1.25×)|
||quarter|74.7 (1.86×)|61.9 (1.63×)|130.7 (3.08×)|518.4 (0.93×)|6.9|792.6 (1.43×)|



### 5.3 Width against MLP-only and head-only cuts

A narrower draft trades capacity for latency, and so would a smaller MLP or a cheaper head. Under the measured operation costs (Table 7), even eliminating the head or the whole MLP cannot match quarter width’s draft-latency reduction in three of four cells. On DFlash-Qwen they would save 206 and 271 _µ_ s against 390 _µ_ s, so no head-only method, low-rank [Plaksin et al., 2026] or trimmed, and no MLP-only cut can save more draft time. EAGLE-3-GPT-OSS, whose head dominates, is the exception. We also ran the MLP alternative as an ablation, because the MLP is the largest block in three of four cells and gives the largest saving at half width there. The MLP-only draft keeps full width and cuts only the MLP’s intermediate size by our width factor. Its weights are untrained slices of the full-width draft, so we use it for latency only. Fixed kernel shapes do not guarantee that a trained draft sees the same runtime costs, so these timings are an estimate. **To tie our narrow drafts, an MLP-only draft would need a higher** AL **than the full-width draft it was cut from.** Timed beside our trained drafts at batch 1, it would need 2.1–10.6% more AL than full width to tie our half-width draft, and 0.7–7.5% more to tie our quarter-width draft (Table 8). Against our fastest draft in each cell the hurdles rise to 3.6–10.9% and 3.0–7.9%. The cut saves as much MLP time as narrowing does, 120 against 122 _µ_ s on DFlash-Qwen at half width, but nothing in the head or the attention projections, so it captures only 41–55% of our variants’ draft-body saving. On EAGLE-3-GPT-OSS, where the MLP is already near the small-GEMM floor, it is no faster than full width within about 2% noise. Its timings come from one run of all five drafts on one node. A trained smaller MLP could accept more than its slice, but it would still have to beat full width by these margins. A trained MLP-only or head-only comparison is future work. 

### 5.4 On GB10

The same split on GB10 (Tables 27 and 28, App. H) gives the full-width draft 28.9–45.4% of the iteration, against 26.0–34.5% on B200, and verify again moves by at most 1.8% with width. The quarter-width draft runs 3.44–3.87 _×_ faster than full width, against 1.43–1.75 _×_ on B200, because the MLP and head times roughly halve with each halving of width while attention stays at 0.08–0.19 ms. 

**Table 8: Acceptance an MLP-only draft would need.** Ablation. The MLP-only draft keeps full width and cuts only the MLP’s intermediate size by the width factor. It is an untrained slice of the full-width draft, timed beside our trained drafts at _B_ =1 on B200 in a separate run with the Table 9 server settings but a 2,048-token context, on one of its prompts. Speedups are TPOT over full width from that run’s _T_ iter with the AL of Table 3, so they differ slightly from Tables 3 and 9. AL needed is what the MLP-only draft needs to tie our narrow draft. AL changes are relative to full width, so every positive entry means the MLP-only draft must accept more than the full-width draft it was cut from. 

|Family|Target|TPOT speedup (half)|draft ∆AL (half)|AL needed (half)|TPOT speedup (quarter)|draft ∆AL (quarter)|AL needed (quarter)|
|---|---|---|---|---|---|---|---|
|DFlash|Qwen3-8B|1.09×|+0.8%|+4.9%|1.07×|−5.4%|+0.7%|
|DFlash|GPT-OSS-20B|1.07×|−1.5%|+2.1%|1.08×|−3.6%|+3.0%|
|EAGLE-3|Qwen3-8B|1.08×|−3.0%|+4.8%|1.14×|−3.7%|+7.5%|
|EAGLE-3|GPT-OSS-20B|1.08×|+2.1%|+10.6%|1.06×|−2.1%|+5.1%|

**Table 9: End-to-end speedup over full width across batch size on B200.** TPOT speedup on 512 SPEED-Bench throughput prompts, computed from the full-batch _T_ iter and whole-run AL of the same run (App. E). Draft share is full-width draft time over draft plus verify, from a separate Nsight capture of about ten full-batch steps on the first _B_ of the same prompts. _T_ iter speedups, AL ratios and stage times are in Table 21.

|Family|Target|Row|B=1|32|64|128|256|512|
|---|---|---|---|---|---|---|---|---|
|DFlash|Qwen3-8B|half|1.09×|1.12×|1.14×|1.16×|1.13×|1.13×|
|||quarter|1.13×|1.17×|1.16×|1.21×|1.18×|1.19×|
|||draft share|25.4%|26.5%|28.8%|29.9%|30.2%|31.4%|
||GPT-OSS-20B|half|1.05×|1.05×|1.05×|1.09×|1.07×|1.09×|
|||quarter|1.07×|1.04×|1.06×|1.09×|1.09×|1.09×|
|||draft share|30.7%|25.0%|28.7%|32.5%|32.3%|35.7%|
|EAGLE-3|Qwen3-8B|half|1.08×|1.05×|1.04×|1.02×|1.03×|1.02×|
|||quarter|1.12×|1.07×|1.05×|1.04×|1.05×|1.03×|
|||draft share|34.2%|30.4%|27.7%|25.2%|23.8%|24.4%|
||GPT-OSS-20B|half|1.07×|1.02×|1.00×|1.05×|1.03×|1.01×|
|||quarter|1.10×|1.04×|1.01×|1.04×|1.03×|1.04×|
|||draft share|31.2%|24.8%|24.4%|24.0%|22.6%|24.6%|



## 6 Batch size and context length

So far every number is at batch 1. We also swept batch size from 1 to 512, measuring AL and _T_ iter in the same runs, and context length from 8k to 32k, which measures latency only. The batch sweep serves 512 SPEED-Bench throughput prompts rather than the 880-prompt panel (App. E), and its acceptance costs differ from Table 3’s by up to 4.5 points, so Table 3 remains our acceptance result. Within the sweep each variant’s AL ratio moves by at most 0.8 points across _B_ , so narrowing costs the same acceptance at every batch size and the TPOT speedup follows the _T_ iter speedup. Quarter-width DFlash-Qwen, for example, is 1.21 _×_ faster per iteration at _B_ =512 and accepts 1.5% fewer tokens, so its TPOT is 1.19 _×_ faster. 

**Narrowing speeds up the iteration at every batch size we measured.** From _B_ =1 to 512, half width speeds up the iteration by 1.02–1.15 _×_ and quarter width by 1.05–1.23 _×_ (Table 21), and end-to-end decoding by up to 1.16 _×_ and 1.21 _×_ , with the smallest gain at parity (Table 9). The trend with batch goes both ways, though. The gain grows on DFlash and shrinks or holds on EAGLE-3. With batch, the draft’s share of the iteration and the narrow draft’s own speedup generally hold or grow on DFlash, while on EAGLE-3 the share falls or holds and the speedup falls. 

**On DFlash the draft’s share grows at large batch.** The draft runs _k_ positions per request, the bonus token and _k −_ 1 masks, so a batch of _B_ gives its GEMMs _kB_ token positions, the same number the verify pass checks. On Qwen3-8B both stages are dense, so every MLP GEMM in the draft and in verify sees the same _kB_ tokens, though their shapes, precision and kernels differ. The share rises from 25.4% at _B_ =1 to 31.4% at 512, with its largest step, 2.3 points, between _B_ =32 and 64. That step is consistent with the two stages saturating at different batch sizes. NVFP4 runs 4 _×_ the math of BF16 per second but, with an FP8 scale per 16 weights, reads only 3.56 _×_ fewer bytes per weight, so the target’s NVFP4 GEMMs should saturate at a slightly larger batch than the draft’s BF16 ones, and their differing shapes and kernels may also contribute. The draft-level speedup rises too, from 1.39 _×_ at _B_ =1 to 1.58 _×_ at _B_ =128 at half width and from 1.71 _×_ to 2.16 _×_ at quarter, before easing to 1.48 _×_ and 1.99 _×_ at 512, so quarter’s iteration speedup peaks at 1.23 _×_ at _B_ =128. On GPT-OSS-20B the target’s MLP is a mixture of experts that routes each verify token to 4 of its 32 experts. At _B_ =1 the 8 verify tokens touch only part of each layer’s experts, and by _B_ =32 its 256 tokens touch essentially all of them. Over that range verify time doubles while draft time grows 1.6 _×_ , so the draft’s share dips from 30.7% to 25.0%, plausibly because verify reads more of its expert weights. Past _B_ =32 every expert is already read, and under balanced routing each MXFP4 expert GEMM sees about _B_ tokens and stays weight-bound, so verify grows slowly. The draft’s dense MLP sees all 8 _B_ tokens and grows faster, and the share rises 11 points from _B_ =32 to 512. 

**On EAGLE-3 the draft’s share falls.** The verify pass reads the last accepted token and the seven proposals, so it checks 8 _B_ token positions. The draft’s first step also covers 8 positions per request, but each of its other six steps drafts one token per request, so most of its GEMMs see only _B_ tokens. On Qwen3-8B both stages are dense, so verify’s MLP GEMMs see 8 _B_ tokens and turn compute-bound early in the sweep, while most of the draft’s GEMMs stay weight-bound and barely grow with _B_ . The share falls from 34.2% at _B_ =1 to 23.8% at _B_ =256 and then levels off, and the speedup drifts from 1.11 _×_ to 1.05 _×_ at half width and from 1.18 _×_ to 1.08 _×_ at quarter. On GPT-OSS-20B, as on DFlash, the 8 verify tokens at _B_ =1 touch only part of each layer’s experts and the 256 at _B_ =32 touch essentially all of them. The share drops from 31.2% to 24.8% over that range, plausibly because verify reads more of its expert weights. Past _B_ =32 each expert GEMM sees about _B_ tokens under balanced routing, as most of the draft’s GEMMs do, so both stages stay weight-bound and grow together, and the share holds at 23–25% and the speedup at 1.02–1.07 _×_ at half width and 1.05–1.08 _×_ at quarter. With acceptance costs of about 2% at half width and 3% at quarter, both narrow drafts then decode from parity to 1.05 _×_ faster than full width.

**Figure 5: Throughput across batch size on B200.** Each line is one width, and its points are _B_ =1, 32, 64, 128, 256 and 512 from right to left. Per-user tokens/s is 1000 _/_ TPOT with TPOT in ms, and per-GPU tokens/s is _B_ times that. TPOT is that of Table 9, full-batch _T_ iter over whole-run AL from the same run, on 512 SPEED-Bench throughput prompts.

(a) DFlash, Qwen3-8B.

(c) EAGLE-3, Qwen3-8B.

**Narrowing’s throughput–latency Pareto frontier lies on or beyond full width’s at every batch size.** Figure 5 plots each variant’s per-user and per-GPU throughput across the sweep. In all four cells both narrow drafts sit at or beyond full width at every batch size. The smallest gain, EAGLE-3-GPT-OSS at half width and _B_ =64 (1.00 _×_ ), is parity within its AL interval (Table 21). At a matched _B_ both axes improve by the same factor, the TPOT speedup. 

On GB10 the sweep runs to _B_ =256 on Qwen3-8B, which does not fit at _B_ =512 there, and DFlash-Qwen gains 1.12–1.19 _×_ from _B_ =32 to 256, close to B200 (Table 30, App. H). 

**Context length barely moves the** _T_ iter **benefit.** From 8k to 32k at batch 1, no cell’s _T_ iter speedup changes by more than 1.6% (Table 22). Longer context adds KV-attention work to both stages, and attention is the one draft operation that width does not shrink, so the benefit thins out only slowly. On GPT-OSS-20B half of the target’s layers use 128-token sliding-window attention, so full-width _T_ iter grows only 2.7–4.0% over that range, against 8.1–8.7% on Qwen3-8B. Appendix E gives the full stage split for every batch size and the sweep setup. 

## 7 Why the gain differs across GPUs

The same drafts gain 1.06–1.12 _×_ on B200 and 1.13–1.44 _×_ on GB10, and DFlash-Qwen gains 1.11 _×_ on H100. Verify barely moves with width on any of them, so narrowing pays through the draft alone, by an amount set by the draft’s share of the iteration and by how much faster the narrow draft runs. The draft’s weights shrink in proportion to width, so a draft whose time followed its bytes would run 2 _×_ faster at half width and 4 _×_ at quarter. How close a draft comes depends on how much of peak bandwidth its GEMMs keep as they shrink (§7.1). The quarter-width draft runs 1.43–1.75 _×_ faster than full width on B200 and 3.44–3.87 _×_ on GB10. The draft’s share is also higher on GB10 in three of four cells, but DFlash-GPT-OSS has nearly the same share on both GPUs, 30.1% and 28.9%, and still gains 1.07 _×_ on B200 and 1.20 _×_ on GB10 from its faster draft alone. 

### 7.1 Draft GEMM bandwidth

Table 29 (App. H) gives each DFlash-Qwen draft GEMM’s time per kernel and its BF16 weight bytes over that time, as a share of peak bandwidth. The vocabulary projection, at 1,245 MB the largest GEMM, keeps 73–78% of peak at every width on B200 and 84–85% on GB10. The smaller projections lose bandwidth as they shrink. On B200, from full to quarter width, FC1 falls from 70% to 56%, FC2 from 69% to 33%, QKV from 60% to 30% and the output projection from 48% to 19%. At quarter width each of their kernels runs 5–11 _µ_ s, short enough that a fixed per-kernel cost is a large part of it, while the vocabulary projection still runs 53 _µ_ s. On GB10 the same kernels run 46–226 _µ_ s at quarter width and stay at 79–84% of peak at every width, and only the quarter-width output projection, at 8 MB per kernel the smallest GEMM, falls to 67%. Over all five GEMMs, B200 goes from 69% of peak at full width to 47% at quarter, and GB10 from 83% to 81%. 

### 7.2 H100

We add DFlash on Qwen3-8B on one H100 (3.35 TB/s HBM3) with the same drafts, SGLang build and 880prompt contract at temperature 0 and batch 1. NVFP4 does not run on Hopper, so the target is the FP8 release of Qwen3-8B with FA3 attention and a BF16 KV cache, which changes the serving configuration as well as the GPU (App. I). Half width stays at acceptance parity and quarter width costs 4.42%, and both narrow drafts decode 1.11 _×_ faster end to end (Table 31), against 1.09 _×_ and 1.06 _×_ on B200. The full-width draft takes 23.8% of the iteration, and the quarter-width draft runs 2.37 _×_ faster (Table 32), between B200’s 1.75 _×_ and GB10’s 3.57 _×_ on this cell. 

## 8 Related work

**Draft families.** Drafts range from separate small models [Leviathan et al., 2023] and extra heads on the target [Stern et al., 2018, Cai et al., 2024] to feature-level autoregression (EAGLE) [Li et al., 2024a,b, 2025], block-parallel drafting [Chen et al., 2026a] and built-in multi-token prediction heads [Gloeckle et al., 2024, DeepSeek-AI et al., 2024]. Work on these families mostly changes how the draft predicts, to raise AL. We keep each family’s design and change only its width. 

**Making each decode step cheaper.** MagicDec [Chen et al., 2024a] observes that at long context and large batch the bottleneck moves to loading the KV cache and drafts with a fixed-size KV. LongSpec [Yang et al., 2026], SpecExtend [Cha et al., 2026] and windowed drafting [Valliappan, 2026] likewise bound what the draft attends to, and self-speculative methods draft with a subset of the target’s layers [Zhang et al., 2024, Elhoushi et al., 2024]. These shorten the draft’s context or depth. We change its _feature_ dimension, which is independent of both. 

**Relation to vocabulary-projection and draft-shape work.** FR-Spec [Zhao et al., 2025] and VocabTrim [Goel et al., 2025] shrink the vocabulary projection to a fixed, frequency-ranked subset, and NanoSpec [Chen et al., 2026b] to a per-request active set. These cut the vocabulary dimension and narrowing cuts the hidden one, so the two are potentially complementary. SlimSpec [Plaksin et al., 2026] also acts on the hidden dimension, through a low-rank bottleneck, but only in the projection, while the draft’s layers stay at full width (§5.3). Narrowing shrinks the projection and every draft layer at once. EAGLE-3 already comes with a pruned draft vocabulary (32,000 of 151,936 entries on Qwen3-8B, 64,000 of 201,088 on GPT-OSS-20B), and narrowing its width still shrinks that projection further (Table 6). Folding, which lets DFlash’s borrowed head narrow too, is a one-time merge at load after the narrow draft is trained. Gemma 4 [Gemma Team et al., 2026] recently shipped a co-trained MTP drafter whose transformer is 256 or 1,024 wide, but its report fixes that width without comparing alternatives or measuring what the choice costs or buys. 

## 9 Discussion

**What a practitioner should take from this.** These results suggest that target-width drafters can be overprovisioned for the objective of minimizing decode latency at a matched training-data budget. Draft hidden width is a design choice to make before training. Narrowing keeps the draft’s architecture and adds only width adapters at its boundary, plus matching support in the serving engine. Which width to pick depends on the GPU. On a datacenter GPU such as B200, halving is the default worth trying first. On our panel it gives 1.06–1.09 _×_ end to end and costs no acceptance in two of four cells, and 1.5% and 3.0% in the other two. On a lower-bandwidth GPU such as GB10, quarter width is the fastest variant in every cell we test, at 1.20–1.44 _×_ . Two things are worth checking. First, make sure the vocabulary projection narrows with the body, by folding it if it is borrowed (a draft that trains its own needs nothing). Second, tune the learning rate and initialization at the new width instead of reusing the full-width draft’s. How much narrowing pays depends on the draft’s share of the iteration and on how close the narrow draft’s kernels stay to peak bandwidth (§7). 

**Composing with other methods.** Width is a separate design axis from the other ways to make a decode step cheaper and is potentially complementary to them. A narrow draft could also be windowed or given a pruned vocabulary. We measure only the latter, in our EAGLE-3 drafts.

**Quantizing the draft.** Quantization can complement narrowing, but its gain shrinks as the draft narrows. Both cut the bytes the draft reads and the math it does, quantization by storing each weight and activation in fewer bits and narrowing by shrinking the matrices themselves. On DFlash-Qwen at batch 1, NVFP4 W4A4 post-training quantization of the full-width draft gives 1.07 _×_ end to end but loses 2.4% AL. Halving the BF16 draft gives more, 1.09 _×_ , and keeps AL. The two compose at half width, where the quantized draft is fastest at 1.11 _×_ . At quarter width quantization speeds up the iteration by only 1.02 _×_ and loses 3.4% AL, so it is 0.99 _×_ against BF16 (App. J). Other pairs, large batches and quantization-aware training remain future work. **Limitations.** Each variant is one training run with one seed at a matched data budget, not at convergence, so other budgets could change what narrowing costs in acceptance. We test two drafter families on two targets, and targets where the draft is a small share of the iteration stand to gain less. Our context sweep stops at 32k, and because narrowing does not shrink KV attention we expect the gain to shrink at much longer contexts. The MLP-only ablation uses untrained slices and compares latency only. 

## 10 Conclusion

Full target-width residual streams are unnecessary for latency-efficient feature-conditioned drafting in our evaluated settings. Narrowing the residual width shrinks projections throughout the draft at once, and folding keeps a borrowed vocabulary projection exact up to floating-point rounding. Across DFlash and EAGLE-3 on two targets, narrowing the draft to half or a quarter of the target’s width speeds up end-to-end decoding by 1.06–1.12 _×_ on a B200 and by 1.13–1.44 _×_ on a DGX Spark (GB10), at temperature 0 on the 880-prompt panel, for an acceptance cost of at most 3.0% and 5.4% on B200, respectively. The speedup holds at larger batch sizes. From batch 32 to the largest batch each GPU fits, narrowing reaches up to 1.21 _×_ on both B200 and GB10, and no narrow draft is slower than full width. The gain grows with the draft’s share of the iteration and is largest where the draft’s kernels stay near peak bandwidth as they narrow. Anyone training a new feature-conditioned drafter should pick its residual width on its own merits, and for the GPU it will run on, rather than inherit it from the target. 

## References

- Talor Abramovich, Maor Ashkenazi, Izzy Putterman, Benjamin Chislett, Tiyasa Mitra, Bita Darvish Rouhani, Ran Zilberstein, and Yonatan Geifman. SPEED-Bench: A unified and diverse benchmark for speculative decoding. In _International Conference on Machine Learning (ICML)_ , 2026. arXiv:2604.09557. 

- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _International Conference on Machine Learning (ICML)_ , 2024. 

- Jungyoub Cha, Hyunjong Kim, and Sungzoon Cho. SpecExtend: A drop-in enhancement for speculative decoding of long sequences. In _Findings of the Association for Computational Linguistics (ACL Findings)_ , 2026. arXiv:2505.20776. 

- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. Accelerating large language model decoding with speculative sampling. _arXiv preprint arXiv:2302.01318_ , 2023. 

- Jian Chen, Vashisth Tiwari, Ranajoy Sadhukhan, Zhuoming Chen, Jinyuan Shi, Ian En-Hsu Yen, and Beidi Chen. MagicDec: Breaking the latency-throughput tradeoff for long context generation with speculative decoding. _arXiv preprint arXiv:2408.11049_ , 2024a. 

- Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block diffusion for flash speculative decoding, 2026a. arXiv:2602.06036. 

- Zhiyang Chen, Daliang Xu, Yinyuan Zhang, Chenghua Wang, Mengwei Xu, and Yun Ma. NanoSpec: Accelerating speculative decoding using minimalist in-context vocabularies. _arXiv preprint arXiv:2605.26444_ , 2026b. 

- Zhuoming Chen, Avner May, Ruslan Svirschevski, Yuhsun Huang, Max Ryabinin, Zhihao Jia, and Beidi Chen. Sequoia: Scalable, robust, and hardware-aware speculative decoding. _arXiv preprint arXiv:2402.12374_ , 2024b. 

- DeepSeek-AI, Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Daya Guo, Dejian Yang, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Haowei Zhang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Li, Hui Qu, J. L. Cai, Jian Liang, Jianzhong Guo, Jiaqi Ni, Jiashi Li, Jiawei Wang, Jin Chen, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, Junxiao Song, Kai Dong, Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Lei Xu, Leyi Xia, Liang Zhao, Litong Wang, Liyue Zhang, Meng Li, Miaojun Wang, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Mingming Li, Ning Tian, Panpan Huang, Peiyi Wang, Peng Zhang, Qiancheng Wang, Qihao Zhu, Qinyu Chen, Qiushi Du, R. J. Chen, R. L. Jin, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, Runxin Xu, Ruoyu Zhang, Ruyi Chen, S. S. Li, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shaoqing Wu, Shengfeng Ye, Shengfeng Ye, Shirong Ma, Shiyu Wang, Shuang Zhou, Shuiping Yu, Shunfeng Zhou, Shuting Pan, T. Wang, Tao Yun, Tian Pei, Tianyu Sun, W. L. Xiao, Wangding Zeng, Wanjia Zhao, Wei An, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, X. Q. Li, Xiangyue Jin, Xianzu Wang, Xiao Bi, Xiaodong Liu, Xiaohan Wang, Xiaojin Shen, Xiaokang Chen, Xiaokang Zhang, Xiaosha Chen, Xiaotao Nie, Xiaowen Sun, Xiaoxiang Wang, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xingkai Yu, Xinnan Song, Xinxia Shan, Xinyi Zhou, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, Y. K. Li, Y. Q. Wang, Y. X. Wei, Y. X. Zhu, Yang Zhang, Yanhong Xu, Yanhong Xu, Yanping Huang, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Li, Yaohui Wang, Yi Yu, Yi Zheng, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Ying Tang, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yu Wu, Yuan Ou, Yuchen Zhu, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yukun Zha, Yunfan Xiong, Yunxian Ma, Yuting Yan, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Z. F. Wu, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhen Huang, Zhen Zhang, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhibin Gou, Zhicheng Ma, Zhigang Yan, Zhihong Shao, Zhipeng Xu, Zhiyu Wu, Zhongyu Zhang, Zhuoshu Li, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Ziyi Gao, and Zizheng Pan. DeepSeek-V3 technical report. _arXiv preprint arXiv:2412.19437_ , 2024. 

- Mostafa Elhoushi, Akshat Shrivastava, Diana Liskovich, Basil Hosmer, Bram Wasti, Liangzhen Lai, Anas Mahmoud, Bilge Acun, Saurabh Agarwal, Ahmed Roman, Ahmed A Aly, Beidi Chen, and Carole-Jean Wu. LayerSkip: Enabling early exit inference and self-speculative decoding. In _Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2024. arXiv:2404.16710. 

- Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin Algayres, Alek Andreev, Olivier Bachem, Ian Ballantyne, Cormac Brick, Victor Cărbune, Michelle Casbon, Mayank Chaturvedi, Aditya Chawla, Victor Cotruta, Alice Coucke, Phil Culliton, Robert Dadashi, Lucas Dixon, Mohamed Elhawaty, Utku Evci, Clément Farabet, Johan Ferret, Filippo Galgani, Sertan Girgin, Jean-Bastien Grill, Maarten Grootendorst, Jiaxian Guo, Cassidy Hardin, Yanzhang He, Steven M. Hernandez, Omri Homburger, Léonard Hussenot, Juyeong Ji, Armand Joulin, Aishwarya Kamath, Parnian Kassraie, Olivier Lacombe, Preethi Lahoti, Gaël Liu, Gus Martins, Luciano Martins, Tatiana Matejovicova, Ramona Merhej, Nikola Momchev, Sneha Mondal, Ryan Mullins, Sindhu Raghuram Panyam, Shreya Pathak, Sarah Perrin, André Susano Pinto, Etienne Pot, Angéline Pouget, Alexandre Ramé, Sabela Ramos, Douglas Reid, David Rim, Morgane Rivière, Karsten Roth, Louis Rouillard, Omar Sanseviero, Pier Giuseppe Sessa, Shane Settle, Danila Sinopalnikov, Sara Smoot, Piotr Stanczyk, Andreas Steiner, Lawrence Stewart, Ilya Tolstikhin, Michael Tschannen, Anton Tsitsulin, Nino Vieillard, Renjie Wu, Pingmei Xu, Haichuan Yang, Edouard Yvinec, Biao Zhang, Li Zhang, Joe Zou, Nicolas Aagnes, Abdelrahman Abdelhamed, Jakub Adamek, Shivani Agrawal, Shubham Agrawal, Ibrahim Alabdulmohsin, Jean Baptiste Alayrac, Uri Alon, Chandramouli Amarnath, Ankesh Anand, Chrysovalantis Anastasiou, Setareh Ariafar, François-Xavier Aubet, Kyriakos Axiotis, Federico Barbero, Joelle Barral, Alexei Bendebury, Urs Bergmann, Stanley Bileschi, Kat Black, Mathieu Blondel, Sebastian Borgeaud, Arthur Bražinskas, Ryan Burnell, Robert Busa-Fekete, Mu Cai, Daniele Calandriello, Glenn Cameron, Charlotte Caucheteux, Rahma Chaabouni, Garima Chadha, Jetha Chan, Blake Jianhang Chen, Jesse Chen, Lin Chen, Xu Chen, Derek Cheng, Tzu hsiang Chien, Nikolai Chinaev, Yi Chou, Zhaohui Chu, Benjamin Coleman, Pooja Consul, Sam Conway-Rahman, Scott Crowell, Dylan Cutler, Vivek Dani, Samira Daruki, Anil Das, Daniel Deutsch, Nishanth Dikkala, Li Ding, Qiuhan Ding, Shenil Dodhia, Konstantin Donhauser, Tulsee Doshi, Anca Dragan, Alex Druinsky, Sahil Dua, Zoltan Egyed, Danielle Eisenbud, Daniel Eppens, Cindy Fan, Bahare Fatemi, Yassir Fathullah, Vlad Feinberg, Milen Ferev, Sebastian Flennerhag, Takumi Fujimoto, João Gabriel Oliveira, Isaac Galatzer-Levy, João Gante, Simon Geisler, Soham Ghosal, Antonious M. Girgis, Tamara von Glehn, Alec Go, Alhaad Gokhale, Alex Grills, Yiming Gu, Mayank Gupta, Pramod Gupta, Guru Guruganesh, Raia Hadsell, Hamza Harkous, Jitendra Harlalka, Demis Hassabis, Anja Hauth, Joe Heyward, Arian Hosseini, Chih-Yang Hsia, I-Hung Hsu, Xiaopeng Huang, Yangsibo Huang, Kevin Hui, Adrian Hutter, Te I, Fotis Iliopoulos, Advait Jain, Ganesh Jawahar, Ziwei Ji, Qilin Jin, Melvin Johnson, Kandarp Joshi, Arun Kandoor, Wang-Cheng Kang, Koray Kavukcuoglu, Mehran Kazemi, Kathleen Kenealy, Amr Khalifa, Phoebe Kirk, Ivan Korotkov, Suraj Kothawade, Vitaly Kovalev, Neel Kovelamudi, Adam Kraft, Ravin Kumar, Vivek Kumar, Harish Kuppam, Justin Lannin, Chen-Yu Lee, Seungji Lee, Dmitry Lepikhin, Alon Levkovitch, Dongdong Li, Qiujia Li, Valentin Liévin, Ethan Lin, Ziqian Lin, Casper Liu, Tianlin Liu, Tianqi Liu, Xin Liu, Ivan Lobov, Mayank Lunayach, Min Ma, Gagan Madan, Andrii Maksai, Eric Malmi, Michal Matuszak, Daniel McDuff, Gaurav Menghani, Maciej Mikuła, Daniil Mirylenka, Karolis Misiunas, Vedant Misra, Andreea Mitran, Kareem Mohamed, Maksim Mukha, Eric Noland, James O’Donnell, Brendan O’Donoghue, Kate Olszewska, Bernett Orlando, Wanqiong Pan, Rina Panigrahy, Unnati Parekh, Nicolas Perez-Nieves, Chunjong Park, Eric Paskie, Liqian Peng, Bryce Petrini, Slav Petrov, Jonas Pfeiffer, Bilal Piot, Martyna Plomecka, Siim Poder, Octavio Ponce, Arijit Pramanik, David Racz, Anish Rajan, Michelle Ramanovich, Anand Rao, Marvin Ritter, Vitor Rodrigues, Evan Rosen, Mikołaj Rybiński, Noveen Sachdeva, Michaël E. Sander, Rohit Sathyanarayana, Sagar Savla, Samuel Schmidgall, Tal Schuster, George Scrivener, Benoit Seguin, Andrew Sellergren, Aliaksei Severyn, Izhak Shafran, Dhruv Shah, Bobak Shahriari, Yuan Shangguan, Ashish Shenoy, Pradeep Shenoy, Rakesh Shivanna, Pauline Sho, Lucas Spangher, Wojciech Stokowiec, Tim Strother, Yao Su, Yinghao Sun, Mukund Sundararajan, Andrea Tacchetti, Mor Hazan Taege, Pouya Tafti, Jean Tarbouriech, Chetan Tekur, Shantanu Thakoor, Rahul Thapa, Madeleine Traverse, Lenart Treven, Tao Tu, Chien Te Tung, Çağlar Ünlü, Petar Veličković, Malini Pooni Venkat, Sagar Gubbi Venkatesh, Vidya Venkiteswaran, Francesco Visin, Alex Vitvitskyi, Kiran Vodrahalli, Weiyi Wang, Xin Wang, Tris Warkentin, Jan Wassenberg, John Wieting, Cindy Wu, Lechao Xiao, Hao Xu, Yuhui Xu, Fuzhao Xue, Arun Yadav, Jun Yan, Antoine Yang, Lin Yang, Ming-Hsuan Yang, Ziyu Ying, Jae Hyeon Yoo, Morteza Zadimoghaddam, Sajjad Zafar, Fred Zhang, Jiageng Zhang, Jianyi Zhang, Xiaofan Zhang, Chao Zhao, David Zhou, and Chen Zou. Gemma 4 technical report. _arXiv preprint arXiv:2607.02770_ , 2026. 

- Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. Better & faster large language models via multi-token prediction. In _International Conference on Machine Learning (ICML)_ , 2024. 

- Raghavv Goel, Sudhanshu Agrawal, Mukul Gagrani, Junyoung Park, Yifan Zao, He Zhang, Tian Liu, Yiping Yang, Xin Yuan, Jiuyan Lu, Chris Lott, and Mingu Lee. VocabTrim: Vocabulary pruning for efficient speculative decoding in LLMs. _arXiv preprint arXiv:2506.22694_ , 2025. 

- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. _Symposium on Operating Systems Principles (SOSP)_ , 2023. 

- Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In _International Conference on Machine Learning (ICML)_ , 2023. 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _International Conference on Machine Learning (ICML)_ , 2024a. 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. _arXiv preprint arXiv:2406.16858_ , 2024b. 

- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2025. 

- Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, Xinhao Cheng, Zeyu Wang, Zhengxin Zhang, Rae Ying Yee Wong, Alan Zhu, Lijie Yang, Xiaoxiang Shi, Chunan Shi, Zhuoming Chen, Daiyaan Arfeen, Reyna Abhyankar, and Zhihao Jia. SpecInfer: Accelerating large language model serving with tree-based speculative inference and verification. In _International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)_ , 2024. 

- NVIDIA. Nemotron 3 Super: Open, efficient mixture-of-experts hybrid Mamba-Transformer model for agentic reasoning. `https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf` , 2026. 

- Anton Plaksin, Sergei Krutikov, Sergei Skvortsov, and Alexander Samarin. SlimSpec: Low-rank draft LM-head for accelerated speculative decoding. _arXiv preprint arXiv:2605.10453_ , 2026. 

- Qwen Team. Qwen3.8-27B model card. `https://huggingface.co/Qwen/Qwen3.8-27B` , 2026. 

- SGLang contributors. SpecForge: A training framework for speculative decoding draft models. `https://github.com/sgl-project/SpecForge` , 2025. 

- Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. Blockwise parallel decoding for deep autoregressive models. In _Advances in Neural Information Processing Systems (NeurIPS)_ , 2018.

- Alagappan Valliappan. Windowed-MTP: Removing the full-context draft-KV tax at million-token context. _arXiv preprint arXiv:2607.21535_ , 2026. 

- Penghui Yang, Cunxiao Du, Fengzhuo Zhang, Haonan Wang, Tianyu Pang, Chao Du, and Bo An. LongSpec: Long-context lossless speculative decoding with efficient drafting and verification. In _Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2026. arXiv:2502.17421. 

- Jun Zhang, Jue Wang, Huan Li, Lidan Shou, Ke Chen, Gang Chen, and Sharad Mehrotra. Draft & verify: Lossless large language model acceleration via self-speculative decoding. In _Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2024. arXiv:2309.08168. 

- Weilin Zhao, Tengyu Pan, Xu Han, Yudi Zhang, Ao Sun, Yuxiang Huang, Kaihuo Zhang, Weilun Zhao, Yuxuan Li, Jianyong Wang, Zhiyuan Liu, and Maosong Sun. FR-Spec: Accelerating large-vocabulary language models via frequency-ranked speculative sampling. In _Annual Meeting of the Association for Computational Linguistics (ACL)_ , 2025. arXiv:2502.14856. 

- Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. SGLang: Efficient execution of structured language model programs. _Advances in Neural Information Processing Systems (NeurIPS)_ , 2024.

## Appendix

## A One DFlash draft layer at full and half width

Figure 6 expands one DFlash draft layer at full width and at half width. Every projection reads or writes the residual stream, so all of them shrink with it, while attention and the MLP’s intermediate size keep theirs. 

## B Folding: numerical check and precision

We check Eq. 2 on our trained half-width Qwen3-8B output adapter and the Qwen3-8B BF16 head, using 3,405 real post-norm draft hidden states from 29 panel prompts that cover every block position the head scores. We compare two BF16 paths with an FP64 reference. All three start from the same stored BF16 draft states _h_ d, adapter _W_ out and head _W_ lm, and converting BF16 to FP64 is exact, so the three read identical inputs and differ only in where they round. **The FP64 reference** multiplies _h_ d by _W_ out in FP64, keeps the product _h_ up in FP64, multiplies it by _W_ lm in FP64 and keeps the logits in FP64. Nothing is rounded to BF16. **The unfolded path** is what serving would run without folding. The adapter GEMM multiplies _h_ d by _W_ out, accumulating in FP32, and writes _h_ up in BF16, which is the first rounding. It happens for every token at every draft step. The head GEMM then multiplies this _h_ up by _W_ lm, again accumulating in FP32, and writes the logits in BF16 before the draft picks its proposal by argmax, which is the second. **The folded path** is what we serve. At load, SGLang multiplies _W_ lm by _W_ out once with `torch.mm` , accumulating in FP32, and stores _W_ fold in BF16, which is the first rounding. It happens once, to a weight, not to each token’s activation. At every draft step one GEMM multiplies _h_ d by _W_ fold, accumulating in FP32, and writes the logits in BF16 before the draft picks its proposal by argmax, which is the second. Both paths therefore round twice relative to the reference, and both share the final rounding of the logits. Either rounding can flip the argmax where the top two logits nearly tie. With _Z_ a path’s logits and _Z_ 64 the reference, both over all positions and the full 151,936-entry vocabulary, normalized RMS is _∥Z − Z_ 64 _∥F /∥Z_ 64 _∥F_ , and top-1 = FP64 is the share of positions whose argmax matches the reference. Folding trades the per-token rounding of _h_ up for a one-time rounding of _W_ fold, and here the trade leaves the folded path slightly closer to the reference (Table 10). 

**Table 10:** Folded and unfolded BF16 logits against an FP64 reference on 3,405 real draft states, trained half-width Qwen3-8B adapter. 

|BF16 path|max \|err\| | norm. RMS | top-1 = FP64|
|---|---|---|---|
|folded (served)|0.251|0.20%|97.2%|
|unfolded|0.270|0.21%|97.0%|



Both paths miss the FP64 argmax at about 3% of positions, and every miss is a near-tie. Define the margin as the reference’s top-1 minus top-2 logit. The largest margin at any miss is 0.10 logits for the folded path and 0.12 for the unfolded one, while the median margin over all positions is 0.51. The two paths agree at 99.1% of positions, so folding changes the draft’s proposals no more than BF16 rounding already does. Serving the same half- and quarter-width DFlash-Qwen checkpoints both ways on the 880-prompt panel at temperature 0, in two node-paired passes, confirms this end to end. Every output was token-identical in these paired temperature-0 runs, and AL matches within 0.03%, the residue of the near-tie positions where the two heads propose different tokens.

**Figure 6: One DFlash draft layer at full and half width.** Blue tensors are the residual stream at width _d_ , drawn 2:1. Trapezoids are projections, and every one of them reads or writes the residual, so all shrink with _d_ . Grey parts (attention over _d_ attn, the MLP’s _d_ ff ) keep their size. The input adapter maps the target’s _d_ t-wide inputs into the narrow stream. EAGLE-3 differs in three places. It has one layer that runs _k_ times, its QKV projection reads the 2 _d_ concatenation of token embedding and hidden state, and it scores with its own head over a pruned vocabulary (Figure 3).

**Table 11: Served draft weights per variant** , in GB (10<sup>9</sup> bytes) at BF16, from the checkpoint tensor shapes. Only weights the draft adds to the target are counted. _Shared_ and _borrowed_ mark the target’s own embedding and head, which cost the draft nothing. DFlash keeps its input adapter and replaces its output adapter with the folded _V × d_ d head. EAGLE-3 folds its input adapter into a _V × d_ d embedding table and keeps its own head. The unfolded total serves the narrow draft with the target’s head (DFlash) or embedding (EAGLE-3) and the unfolded adapter instead. 

|Family|Target|Draft|Layers + `fc`|Input side|Output side|**Total**|vs full|Unfolded total|
|---|---|---|---|---|---|---|---|---|
|DFlash|Qwen3-8B|full 4,096|2.097|—|_borrowed_|**2.097**|—|2.097|
|||half 2,048|1.049|0.017|0.622|**1.688**|0.80×|1.082|
|||quarter 1,024|0.524|0.008|0.311|**0.844**|0.40×|0.541|
||GPT-OSS-20B|full 2,880|1.570|—|_borrowed_|**1.570**|—|1.570|
|||half 1,440|0.785|0.008|0.579|**1.372**|0.87×|0.801|
|||quarter 720|0.392|0.004|0.290|**0.686**|0.44×|0.401|
|EAGLE-3|Qwen3-8B|full 4,096|0.537|_shared_|0.262|**0.799**|—|0.799|
|||half 2,048|0.268|0.622|0.131|**1.022**|1.28×|0.416|
|||quarter 1,024|0.134|0.311|0.066|**0.511**|0.64×|0.208|
||GPT-OSS-20B|full 2,880|0.182|_shared_|0.369|**0.551**|—|0.551|
|||half 1,440|0.091|0.579|0.184|**0.855**|1.55×|0.284|
|||quarter 720|0.046|0.290|0.092|**0.427**|0.78×|0.142|



The unfolded path is 3.1% and 4.7% slower per iteration because it reads the full _V × d_ t head at every draft step. Folding cannot change the output distribution at any temperature. Our drafts propose their argmax, so verification scores each proposal with the target’s own probabilities alone, and folding can change only which token is proposed. 

### B.1 Precision and memory

Both targets keep `lm_head` in BF16, so every fold in this paper is computed from a BF16 head. The width study serves the BF16 fold, and App. J also quantizes it to NVFP4 after folding. Folding drops the per-token BF16 rounding of _h_ up and adds a one-time BF16 rounding of _W_ fold at load. It removes the adapter outright because nothing in DFlash but the head reads _h_ up. 

We do not evaluate folding an already quantized target head. To first order, a 4-bit fold should be built from the unquantized head in FP32 and quantized once, which keeps the single 4-bit weight rounding the unfolded head already has, and this is what App. J does. Folding a shipped 4-bit head would add a second one. Either way _Q_ 4( _W_ lm _W_ out) is a different matrix from _Q_ 4( _W_ lm) _W_ out, and _W_ lm _W_ out may quantize worse than _W_ lm. App. J measures the end-to-end effect of the quantized fold but does not compare it with the unfolded quantized computation. 

Because the target keeps its own head for verification, the folded head is extra resident weight. It replaces a _d_ t _× d_ d adapter with a _V × d_ d head, 0.017 against 0.622 GB in BF16 on half-width DFlash-Qwen (Table 11), or 0.005 against 0.175 GB when App. J stores it in NVFP4. In exchange the draft no longer reads the _V × d_ t head every iteration. On DFlash-Qwen in BF16 the full-width draft reads the 1.24 GB target head once per iteration, while the folded half- and quarter-width heads are 0.62 and 0.31 GB, so each iteration reads 0.62 and 0.93 GB less. On the half-width draft the head GEMM drops from 206.2 to 99.4 _µ_ s, about 6 TB/s in both cases, so the GEMM is bound by these bytes. The price is the extra 0.61 GB of resident weight, about 0.3% of one B200’s memory. 

Table 11 gives the net served weights of every draft, counting only what each adds to the target. On DFlash narrowing always lowers it, to 0.80–0.87 _×_ of full width at half width and 0.40–0.44 _×_ at quarter, because the folded head is smaller than the layers it removes. On EAGLE-3 the folded embedding table makes the half-width draft larger than full width, 1.28 _×_ on Qwen3-8B and 1.55 _×_ on GPT-OSS-20B, because full width reads the target’s embedding directly and has a small layer stack to shrink. Quarter width is smaller again, 0.64–0.78 _×_ . Serving the narrow EAGLE-3 drafts unfolded avoids the table and brings half width to 0.42 and 0.28 GB, 0.52 _×_ of full width on both targets. The price is an input adapter GEMM at each of the seven draft steps, with the same _d_ t _× d_ d weight that takes 4.2–7.2 _µ_ s per call in DFlash (§2). 

**Multi-token prediction drafters.** Several recent open models ship built-in multi-token prediction (MTP) layers as their drafter, among them Qwen3.8-27B [Qwen Team, 2026] and Nemotron 3 Super [NVIDIA, 2026]. In both checkpoints the MTP layer has no embedding or vocabulary projection of its own. A projection maps the target’s token embedding and hidden state, concatenated, to the layer’s width, and the layer’s output goes through the target’s full-vocabulary head. Drafting is autoregressive, one MTP pass per proposal. These drafters therefore combine the two cases we study. Like DFlash they borrow the full-vocabulary head, so folding would narrow it, and like EAGLE-3 they draft one token per step, so at small batch they read the whole _V × d_ t head _k_ times per iteration, 2.5 GB per step in BF16 on Qwen3.8-27B. Their input projection already reads the embedding, so it narrows with no extra adapter, as DFlash’s `fc` does. We therefore expect the vocabulary projection’s share of draft time, and with it the saving from narrowing, to be larger than in either drafter we measure. MTP layers are usually trained with the target. Training and evaluating narrow MTP drafters is future work. 

## C Training details

**Reported checkpoints.** All variants of a cell report the same epoch. DFlash-Qwen reports epoch 5 of 6, where held-out loss on corpus samples never trained on is lowest for every variant, and where half width’s lead over full width is smaller than at epoch 6. Every other cell reports its final checkpoint, epoch 6 for DFlash-GPT-OSS and epoch 3 for EAGLE-3. The AL ordering of the widths at the reported checkpoint holds at every epoch in three cells. On DFlash-Qwen quarter width is last at every epoch and half width leads full width from epoch 4 onwards (Table 12). 

**Table 12:** Reported epoch and the AL ordering of the widths at every epoch. 

|Cell|Reported|AL|ordering at every epoch|
|---|---|---|---|
|DFlash-Qwen|ep. 5 of 6|qtr|last; half > full from ep. 4|
|DFlash-GPT-OSS|ep. 6 of 6|full|> half > qtr|
|EAGLE-3-Qwen|ep. 3 of 3|full|> half > qtr|
|EAGLE-3-GPT-OSS|ep. 3 of 3|half|> full > qtr|



**Table 13: Learning rate and initialization per variant.** 

|Family|Target|Draft|**Learning rate**|`initializer_range`|
|---|---|---|---|---|
|DFlash|both|every width|6e-4|default|
|EAGLE-3|Qwen3-8B|full 4,096|**2e-4**|**0.005**|
|||half 2,048|**4e-4**|**0.01**|
|||quarter 1,024|**8e-4**|**0.02**|
||GPT-OSS-20B|full 2,880|**3e-4**|**0.007**|
|||half 1,440|**6e-4**|**0.02**|
|||quarter 720|**1.2e-3**|**0.028**|



**Optimizer, batch and learning rate.** Every variant uses AdamW, a cosine schedule with 4% warmup, gradient clipping at 1.0 and sequences of up to 3,072 tokens. DFlash uses a global batch of 16 on Qwen3-8B (micro-batch 4 per GPU) and 64 on GPT-OSS-20B (micro-batch 8, two accumulation steps). EAGLE-3 uses a global batch of 64 on both targets (micro-batch 4, four accumulation steps). DFlash runs a learning rate of 6e-4 at every width. EAGLE-3’s learning rate doubles with each halving of width, and `initializer_range` scales with it except at half width on GPT-OSS-20B, which keeps 0.02 (Table 13). Sweeping the gradient-clipping norm moved acceptance by at most 0.008, against a 0.045 width gap. **GPT-OSS-20B.** Its chat template inserts the current date into the system prompt, so the same weights score up to 0.8% different AL on different days. Every reported comparison across width variants on this target uses variants served on the same day. 

## D Temperature 1, per-benchmark speedups, categories and released drafters

At temperature 0 greedy verification accepts only the target’s argmax, so every variant emits the target’s greedy output up to numerical nondeterminism. At temperature 1 rejection sampling preserves the target’s distribution, but each variant draws a different sample from it, because which tokens are accepted depends on the draft’s proposals. Acceptance differences therefore also carry sampling noise, and we read Tables 14 and 18 as robustness checks. Table 19 gives the per-benchmark TPOT speedups behind §4. Tables 15 and 17 give AL on each SPEED-Bench category of our panel.

**Table 14: Temperature 1, all four cells, on B200.** Same panel and contract as Table 3. Bold marks each cell’s best TPOT speedup. No TPOT speedup moves by more than 0.03 _×_ from its temperature-0 value. Each variant samples its own text, so read acceptance here as a robustness check (App. D). 

|Family / target|Draft|AL|_T_iter (ms)|TPOT (ms)|**TPOT speedup**|
|---|---|---|---|---|---|
||full 4,096|2.818|3.724|1.326|1.00_×_|
|DFlash, Qwen3-8B|half|2.825|3.459|1.229|1.08_×_|
||quarter|2.743|3.341|1.222|**1.09**_×_|
||full 2,880|2.285|3.462|1.520|1.00_×_|
|DFlash, GPT-OSS-20B|half|2.266|3.258|1.442|1.05_×_|
||quarter|2.219|3.144|1.421|**1.07**_×_|
||full 4,096|2.650|4.296|1.620|1.00_×_|
|EAGLE-3, Qwen3-8B|half|2.571|3.863|1.503|1.08_×_|
||quarter|2.560|3.693|1.442|**1.12**_×_|
||full 2,880|2.085|3.743|1.801|1.00_×_|
|EAGLE-3, GPT-OSS-20B|half|2.103|3.509|1.670|1.08_×_|
||quarter|2.044|3.365|1.647|**1.09**_×_|



**Table 15: Per-category acceptance at temperature 0 on B200.** Each of the 11 SPEED-Bench categories of 80 prompts in our 880-prompt panel. _Full_ is the full-width draft’s AL, and half and quarter are ∆AL in % relative to it. The pooled row matches Table 3. 

|Category|DFlash Qwen3-8B full AL|DFlash Qwen3-8B half ∆%|DFlash Qwen3-8B qtr ∆%|DFlash GPT-OSS-20B full AL|DFlash GPT-OSS-20B half ∆%|DFlash GPT-OSS-20B qtr ∆%|EAGLE-3 Qwen3-8B full AL|EAGLE-3 Qwen3-8B half ∆%|EAGLE-3 Qwen3-8B qtr ∆%|EAGLE-3 GPT-OSS-20B full AL|EAGLE-3 GPT-OSS-20B half ∆%|EAGLE-3 GPT-OSS-20B qtr ∆%|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|coding|6.123|+0.9|−9.6|4.129|−2.1|−4.2|4.907|−4.2|−4.4|3.636|−0.2|−3.8|
|math|6.174|+1.5|−4.6|3.951|−1.9|−4.0|4.613|−3.3|−3.0|3.369|+2.6|−1.6|
|stem|5.317|+1.0|−4.9|4.132|−2.2|−4.3|4.252|−2.6|−3.5|3.514|+1.8|−1.6|
|humanities|4.934|+1.3|−4.7|4.864|−1.0|−2.9|4.038|−2.7|−3.8|4.044|+3.7|+0.2|
|multilingual|4.389|+1.7|−10.7|4.335|−1.9|−3.5|2.343|−2.0|−1.6|3.164|−0.2|−1.4|
|reasoning|4.194|+0.9|−2.8|4.522|−0.3|−1.9|3.755|−3.5|−4.4|3.744|+3.5|−1.7|
|rag|3.939|−0.1|−14.8|4.691|−3.0|−4.1|3.498|−4.4|−4.5|3.821|+2.9|−2.7|
|qa|3.567|−0.3|−1.3|5.620|−1.0|−2.2|3.496|−4.9|−5.9|4.946|+1.8|−0.2|
|writing|2.979|+0.6|−5.1|3.891|−1.6|−4.3|2.820|−2.5|−4.2|3.334|+2.1|−3.6|
|summarization|2.783|+1.1|−0.2|3.062|−1.2|−3.8|2.582|−2.2|−4.0|2.537|−0.9|−1.5|
|roleplay|2.496|−0.2|−2.5|4.641|−1.2|−3.7|3.260|−2.7|−3.2|4.147|+1.3|−5.6|
|**pooled**|4.298|+0.8|−5.4|4.376|−1.5|−3.6|3.583|−3.0|−3.7|3.705|+2.1|−2.1|



**Table 16: Per-category** TPOT **speedup over full width at temperature 0 on B200** , from the same runs as Tables 3 and 15. The pooled row matches Table 3. 

|Category|DFlash Qwen3-8B half|DFlash Qwen3-8B qtr|DFlash GPT-OSS-20B half|DFlash GPT-OSS-20B qtr|EAGLE-3 Qwen3-8B half|EAGLE-3 Qwen3-8B qtr|EAGLE-3 GPT-OSS-20B half|EAGLE-3 GPT-OSS-20B qtr|
|---|---|---|---|---|---|---|---|---|
|coding|1.09|1.02|1.05|1.05|1.07|1.12|1.07|1.08|
|math|1.10|1.07|1.05|1.07|1.07|1.09|1.10|1.11|
|stem|1.09|1.06|1.05|1.07|1.09|1.14|1.08|1.10|
|humanities|1.09|1.07|1.06|1.09|1.08|1.13|1.11|1.12|
|multilingual|1.10|1.00|1.04|1.05|1.07|1.10|1.08|1.10|
|reasoning|1.09|1.09|1.08|1.10|1.09|1.13|1.10|1.09|
|rag|1.08|0.95|1.03|1.06|1.06|1.11|1.10|1.07|
|qa|1.08|1.11|1.06|1.09|1.08|1.11|1.10|1.11|
|writing|1.09|1.07|1.06|1.07|1.10|1.11|1.10|1.09|
|summarization|1.09|1.12|1.07|1.07|1.08|1.11|1.07|1.12|
|roleplay|1.07|1.10|1.06|1.07|1.09|1.13|1.09|1.05|
|**pooled**|1.09|1.06|1.06|1.07|1.08|1.12|1.09|1.09|



**Table 17: Per-category acceptance at temperature 1 on B200.** Same panel and layout as Table 15. The pooled row matches Table 14. Each variant samples its own text, so per-category changes also carry sampling noise (App. D).

|Category|DFlash Qwen3-8B full AL|DFlash Qwen3-8B half ∆%|DFlash Qwen3-8B qtr ∆%|DFlash GPT-OSS-20B full AL|DFlash GPT-OSS-20B half ∆%|DFlash GPT-OSS-20B qtr ∆%|EAGLE-3 Qwen3-8B full AL|EAGLE-3 Qwen3-8B half ∆%|EAGLE-3 Qwen3-8B qtr ∆%|EAGLE-3 GPT-OSS-20B full AL|EAGLE-3 GPT-OSS-20B half ∆%|EAGLE-3 GPT-OSS-20B qtr ∆%|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|coding|3.939|−1.7|−2.4|2.887|−2.4|−3.5|3.719|−5.3|−6.6|2.639|−2.0|−3.4|
|math|3.245|+0.2|−2.6|2.479|−0.8|−1.7|2.994|−1.0|−1.8|2.295|0.0|−2.2|
|stem|2.890|−1.9|−3.0|2.302|−1.3|−2.9|2.684|0.0|−4.0|2.100|+1.0|−1.1|
|humanities|2.704|+2.1|−2.6|2.138|−2.2|−3.2|2.570|−3.0|−0.1|1.939|+1.2|−1.0|
|multilingual|2.713|+5.9|+4.5|2.815|−1.8|−1.4|2.151|−11.3|−0.7|2.296|+0.8|−1.7|
|reasoning|3.204|−1.1|−1.6|2.409|+0.6|−1.7|3.003|−4.4|−3.3|2.203|+1.3|−4.5|
|rag|3.255|+1.4|−11.9|2.443|+1.8|+0.9|3.017|−6.8|−4.3|2.204|−0.9|−1.7|
|qa|2.469|−1.2|−3.2|2.057|−0.4|−3.8|2.420|−4.9|−5.5|1.936|−0.4|−1.0|
|writing|2.331|0.0|−3.6|2.040|−0.3|−3.2|2.269|−3.5|−4.4|1.870|+3.1|−1.3|
|summarization|2.657|+0.6|−1.8|2.683|−4.0|−7.2|2.500|−3.9|−4.2|2.241|−0.9|−1.5|
|roleplay|2.016|−0.2|−0.9|1.811|0.0|−2.7|2.096|+14.7|−5.8|1.691|+1.8|−1.7|
|**pooled**|2.818|+0.2|−2.7|2.285|−0.8|−2.9|2.650|−3.0|−3.4|2.085|+0.9|−2.0|



**Table 18:** Eight-benchmark acceptance length at temperature 1 on B200, setup as in Figure 4. Pooled, half width is within 1.6% of full width in three cells and costs 3.8% on EAGLE-3-Qwen, and quarter width costs 0.4–3.8%. Single benchmarks are noisy under sampling. 

|Benchmark|DFlash Qwen3-8B full|DFlash Qwen3-8B half|DFlash Qwen3-8B qtr|DFlash GPT-OSS-20B full|DFlash GPT-OSS-20B half|DFlash GPT-OSS-20B qtr|EAGLE-3 Qwen3-8B full|EAGLE-3 Qwen3-8B half|EAGLE-3 Qwen3-8B qtr|EAGLE-3 GPT-OSS-20B full|EAGLE-3 GPT-OSS-20B half|EAGLE-3 GPT-OSS-20B qtr|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|gsm8k|4.840|5.034|4.841|3.072|3.214|3.117|4.265|4.037|4.099|2.862|2.851|2.788|
|math500|5.003|5.033|5.010|3.210|3.213|3.176|4.529|4.292|4.249|3.032|3.022|2.984|
|aime25|3.769|3.651|3.758|2.782|2.670|2.721|3.509|3.511|3.591|2.568|2.505|2.535|
|humaneval|6.000|6.018|5.811|2.961|2.991|2.940|4.984|4.799|4.820|2.811|2.755|2.753|
|mbpp|4.513|4.779|4.523|3.057|3.065|3.076|4.069|3.875|3.934|2.936|2.910|2.825|
|livecodebench|3.497|3.558|3.515|2.471|2.499|2.448|3.490|3.418|3.393|2.320|2.274|2.267|
|mtbench|2.868|2.901|2.865|2.354|2.297|2.262|2.857|2.674|2.676|2.239|2.190|2.150|
|alpaca|2.630|2.586|2.559|2.278|2.285|2.237|2.666|2.537|2.516|2.183|2.137|2.107|
|pooled|3.812|3.844|3.798|2.695|2.692|2.654|3.620|3.483|3.484|2.546|2.505|2.478|



**Table 19:** TPOT **speedup over full width on each of the eight benchmarks on B200** , from the same runs as Figure 4 and Table 18. Pooled is over every decode step of the suite. Every benchmark is faster at both temperatures. The smallest speedup is 1.02 _×_ at temperature 1 (DFlash-GPT-OSS half width on aime25) and 1.05 _×_ at temperature 0.

|Benchmark|DFlash Qwen3-8B half|DFlash Qwen3-8B qtr|DFlash GPT-OSS-20B half|DFlash GPT-OSS-20B qtr|EAGLE-3 Qwen3-8B half|EAGLE-3 Qwen3-8B qtr|EAGLE-3 GPT-OSS-20B half|EAGLE-3 GPT-OSS-20B qtr|
|---|---|---|---|---|---|---|---|---|
|_Temperature 0_|||||||||
|gsm8k|1.10|1.11|1.06|1.06|1.05|1.11|1.06|1.10|
|math500|1.10|1.12|1.06|1.06|1.05|1.10|1.07|1.09|
|aime25|1.10|1.11|1.06|1.06|1.06|1.10|1.07|1.11|
|humaneval|1.08|1.05|1.06|1.05|1.07|1.12|1.05|1.08|
|mbpp|1.09|1.06|1.07|1.07|1.06|1.12|1.07|1.09|
|livecodebench|1.09|1.10|1.05|1.07|1.07|1.12|1.05|1.06|
|mtbench|1.09|1.10|1.06|1.06|1.06|1.09|1.05|1.07|
|alpaca|1.09|1.07|1.06|1.05|1.05|1.08|1.06|1.08|
|pooled|1.09|1.09|1.06|1.06|1.06|1.10|1.06|1.08|
|_Temperature 1_|||||||||
|gsm8k|1.13|1.12|1.10|1.11|1.05|1.11|1.10|1.12|
|math500|1.09|1.12|1.05|1.07|1.04|1.09|1.09|1.12|
|aime25|1.04|1.11|1.02|1.06|1.12|1.19|1.06|1.13|
|humaneval|1.09|1.08|1.09|1.09|1.08|1.12|1.08|1.13|
|mbpp|1.15|1.12|1.05|1.09|1.05|1.13|1.09|1.10|
|livecodebench|1.09|1.10|1.07|1.10|1.08|1.12|1.07|1.12|
|mtbench|1.11|1.12|1.04|1.05|1.04|1.08|1.07|1.11|
|alpaca|1.07|1.09|1.06|1.07|1.05|1.10|1.07|1.11|
|pooled|1.09|1.11|1.06|1.08|1.07|1.12|1.08|1.12|



**Table 20:** Released full-width drafters on the same panel and contract, on B200. Each percentage is our full-width draft relative to the release, so positive means ours is ahead. The releases share our full-width architecture (App. D) but not our data or budget, so a gap reflects training rather than width. Bold marks the two cells where the release accepts more than ours by over 1%. 

|Family|Target|Reference|T=0 ref. AL|T=0 **ours vs ref.**|T=1 ref. AL|T=1 **ours vs ref.**|
|---|---|---|---|---|---|---|
|DFlash|Qwen3-8B|`z-lab`|4.304|_−0.1%_|2.835|_−0.6%_|
|DFlash|GPT-OSS-20B|`z-lab`|4.309|+1.6%|2.332|**−2.0%**|
|EAGLE-3|Qwen3-8B|`RedHatAI`|2.846|+25.9%|2.186|+21.2%|
|EAGLE-3|GPT-OSS-20B|`RedHatAI`|3.413|+8.6%|2.115|**−1.4%**|



The largest category cost, quarter-width DFlash-Qwen on RAG ( _−_ 14.8%, with a 95% paired-bootstrap interval of _−_ 22.2 to _−_ 6.3%), comes from 7 of the category’s 80 prompts, those whose prompt and answer together exceed the 3,072-token training sequences (App. C). Quarter width accepts 38% fewer tokens than full width on those 7 and 2.5% fewer on the other 73. Pooled AL is total generated tokens divided by total verification steps. These 7 prompts contribute disproportionately to the aggregate because they generate long responses and require more verification steps. Table 16 gives each category’s TPOT speedup from the same runs. Half width is faster than full width in every category of every cell, by 1.03–1.11 _×_ . Quarter width is too, by at least 1.02 _×_ , except on DFlash-Qwen, where it is at parity on multilingual (1.00 _×_ ) and 0.95 _×_ on RAG, whose 14.8% acceptance cost outweighs its 1.11 _×_ faster iteration. 

**Released drafters.** Each full-width draft uses the architecture of the released drafter for its cell (Table 20), and the narrow drafts change only the residual width and add the adapters. Our drafts differ from the released drafters in training data and recipe and, for EAGLE-3, in the draft-vocabulary selection. The releases document at most their training data, not their recipe or budget, so we do not try to reproduce them. Every variant of a cell instead trains on the same data and budget (Table 2), and the releases show only that our full-width drafts are competitive baselines. The model card of `RedHatAI` ’s Qwen3-8B drafter serves it with three speculative tokens in its example command and reports acceptance for _k_ =1 through 7, so our _k_ =7 lies within its evaluated range. We report it because it is the only released EAGLE-3 drafter for both targets. Every width of a cell uses the same _k_ , so variants are compared at equal draft length. For DFlash this is the released block size, and for EAGLE-3 it is the seven steps our drafts are trained to unroll. The best _k_ may shift with width, since a cheaper draft step makes a longer draft cheaper. For EAGLE-3 _k_ is a serving setting that can be swept without retraining, while DFlash fixes its block size in training. In a separate run on EAGLE-3-Qwen at _B_ =1 on the batch-sweep prompts, we swept _k ∈{_ 1 _,_ 3 _,_ 5 _,_ 7 _}_ at each width and scored every setting on the same prompts. The best _k_ is 3 for full width and 5 for both narrow widths. This is a best case, not a setting a server can count on. The best _k_ depends on acceptance, which varies by request and is not known before decoding, so choosing it on the prompts it is scored on assumes acceptance is known in advance. Under that assumption narrowing gains less, 1.03 _×_ at half width and 1.05 _×_ at quarter, against 1.08 _×_ and 1.11 _×_ at _k_ =7 in the same run. We did not sweep _k_ on GPT-OSS-20B or at larger batch. 

## E Batch size and context length

**Batch sweep.** Every batch size serves the same 512 single-turn SPEED-Bench `throughput_1k` prompts. They are the first 256 non-placeholder prompts by question ID in each of the high-entropy split (book continuation and WritingBench) and the low-entropy split (repository code completion). After the chat template they are 928–2,517 tokens long, mean 1,039, in the Qwen3-8B tokenizer, and 1,067–2,597 tokens, mean 1,072, in GPT-OSS-20B’s, where 510 of the 512 render to exactly 1,067. Each _B_ serves them as 512 _/B_ sequential chunks of _B_ distinct prompts, at temperature 0 with up to 1,024 new tokens, stopping at end of sequence, with a 4,096-token context and radix cache off. Every cell reaches its full _B_ , and no request is preempted. 

AL is total completion tokens over total verify steps, each counted per request, across all 512 prompts. _T_ iter 

**Table 21: Batch sweep detail on B200.** The first row of each cell is the full-width draft’s unprofiled _T_ iter. The next five rows are the Nsight stage split, in ms per iteration except the draft share. Verify does the same work in every variant, so only the full-width verify is shown. Draft share is the full-width draft over draft plus verify. The last four rows are the narrow drafts’ unprofiled _T_ iter speedup and AL ratio against full width, whose product is the TPOT speedup of Table 9. _±_ is the wider side of the AL ratio’s 95% paired-bootstrap interval over the 512 prompts. _T_ iter comes from one run per cell. 

|Family|Target|Row|B=1|32|64|128|256|512|
|---|---|---|---|---|---|---|---|---|
|DFlash|Qwen3-8B|full-width T_iter (ms)|3.50|7.42|12.30|22.33|42.58|83.69|
|||full-width draft|0.895|1.831|3.386|6.516|12.683|26.556|
|||full-width verify|2.629|5.070|8.360|15.297|29.310|57.915|
|||draft share|25.4%|26.5%|28.8%|29.9%|30.2%|31.4%|
|||half draft|0.643|1.320|2.213|4.113|8.414|17.905|
|||quarter draft|0.525|1.051|1.731|3.024|6.114|13.357|
|||half T_iter speedup|1.08×|1.12×|1.14×|1.15×|1.13×|1.12×|
|||quarter T_iter speedup|1.14×|1.19×|1.17×|1.23×|1.20×|1.21×|
|||half AL ratio|1.008±.012|1.005±.004|1.001±.005|1.005±.003|1.004±.003|1.004±.003|
|||quarter AL ratio|0.987±.008|0.987±.004|0.986±.004|0.987±.004|0.985±.005|0.985±.005|
||GPT-OSS-20B|full-width T_iter (ms)|3.29|6.29|8.67|13.75|24.54|45.23|
|||full-width draft|0.941|1.471|2.248|4.088|7.682|15.771|
|||full-width verify|2.126|4.401|5.573|8.483|16.103|28.446|
|||draft share|30.7%|25.0%|28.7%|32.5%|32.3%|35.7%|
|||half draft|0.753|1.202|1.796|3.273|5.668|12.305|
|||quarter draft|0.628|1.033|1.571|2.653|4.986|10.909|
|||half T_iter speedup|1.07×|1.07×|1.07×|1.11×|1.09×|1.10×|
|||quarter T_iter speedup|1.11×|1.08×|1.10×|1.14×|1.13×|1.13×|
|||half AL ratio|0.988±.003|0.988±.009|0.987±.009|0.986±.008|0.987±.008|0.987±.008|
|||quarter AL ratio|0.965±.002|0.963±.009|0.960±.008|0.960±.008|0.960±.008|0.960±.007|
|EAGLE-3|Qwen3-8B|full-width T_iter (ms)|4.13|5.91|8.14|12.81|22.88|43.21|
|||full-width draft|1.432|1.764|2.214|3.136|5.351|10.321|
|||full-width verify|2.756|4.043|5.767|9.308|17.111|32.013|
|||draft share|34.2%|30.4%|27.7%|25.2%|23.8%|24.4%|
|||half draft|1.021|1.345|1.733|2.491|4.308|8.374|
|||quarter draft|0.848|1.134|1.492|2.152|3.806|7.834|
|||half T_iter speedup|1.11×|1.08×|1.07×|1.06×|1.06×|1.05×|
|||quarter T_iter speedup|1.18×|1.12×|1.09×|1.08×|1.10×|1.08×|
|||half AL ratio|0.971±.005|0.969±.004|0.968±.005|0.969±.004|0.970±.004|0.970±.004|
|||quarter AL ratio|0.955±.005|0.956±.004|0.956±.004|0.955±.004|0.956±.004|0.956±.004|
||GPT-OSS-20B|full-width T_iter (ms)|3.62|6.79|8.61|12.83|22.18|39.51|
|||full-width draft|1.136|1.500|1.879|2.714|4.606|9.254|
|||full-width verify|2.501|4.544|5.823|8.601|15.787|28.426|
|||draft share|31.2%|24.8%|24.4%|24.0%|22.6%|24.6%|
|||half draft|0.869|1.211|1.540|2.265|4.002|8.025|
|||quarter draft|0.769|1.058|1.393|2.086|3.682|7.319|
|||half T_iter speedup|1.09×|1.04×|1.02×|1.07×|1.05×|1.04×|
|||quarter T_iter speedup|1.14×|1.07×|1.05×|1.07×|1.06×|1.08×|
|||half AL ratio|0.980±.003|0.982±.008|0.984±.009|0.979±.007|0.976±.007|0.976±.007|
|||quarter AL ratio|0.970±.003|0.968±.008|0.968±.008|0.967±.007|0.967±.007|0.967±.007|



**Table 22: Context-length sweep at batch 1 on B200.** Unprofiled _T_ iter in ms, with the _T_ iter speedup over full width at the same context in brackets. The last two columns give the change from 8k to 32k in full width’s _T_ iter and in each narrow draft’s speedup.

|Family|Target|Draft|8k|16k|32k|full T_iter 8k→32k|speedup 8k→32k|
|---|---|---|---|---|---|---|---|
|DFlash|Qwen3-8B|full|3.770|3.902|4.098|+8.7%|—|
|||half|3.482 (1.08×)|3.620 (1.08×)|3.806 (1.08×)|—|−0.6%|
|||quarter|3.340 (1.13×)|3.476 (1.12×)|3.675 (1.12×)|—|−1.2%|
||GPT-OSS-20B|full|3.410|3.491|3.547|+4.0%|—|
|||half|3.206 (1.06×)|3.303 (1.06×)|3.364 (1.05×)|—|−0.9%|
|||quarter|3.102 (1.10×)|3.204 (1.09×)|3.275 (1.08×)|—|−1.5%|
|EAGLE-3|Qwen3-8B|full|4.364|4.502|4.716|+8.1%|—|
|||half|3.944 (1.11×)|4.071 (1.11×)|4.282 (1.10×)|—|−0.5%|
|||quarter|3.817 (1.14×)|3.948 (1.14×)|4.177 (1.13×)|—|−1.2%|
||GPT-OSS-20B|full|3.742|3.780|3.844|+2.7%|—|
|||half|3.459 (1.08×)|3.492 (1.08×)|3.536 (1.09×)|—|+0.5%|
|||quarter|3.299 (1.13×)|3.366 (1.12×)|3.443 (1.12×)|—|−1.6%|



is the mean step time over the decode steps of each chunk at which all _B_ requests are running, dropping the first two and last two of each chunk and any step longer than twice the cell’s median. Within a cell a step’s GPU work cannot double, so such steps are host or node stalls. They are at most 0.9% of a cell’s steps and occur almost only at _B_ =1. We report TPOT as this full-batch _T_ iter over the whole-run AL of the same run, which approximates a server kept full at _B_ and differs from the per-turn estimator of Table 3. We use whole-run AL because at large _B_ the full-batch steps cover only the start of each response, whose acceptance is not representative of whole responses, 13.0% higher at _B_ =512 on DFlash-Qwen. This assumes each variant’s whole-run AL also holds during the full-batch steps. The early-response bias is shared across widths, so taking tokens and time from the same full-batch steps instead changes no TPOT speedup by more than 0.017 _×_ (at most from 1.091 _×_ to 1.074 _×_ ), and every speedup stays above 1.00 _×_ . Keeping the steps longer than twice the median changes none by more than 0.025 _×_ (at most from 1.086 _×_ to 1.061 _×_ , at _B_ =1) and leaves the smallest unchanged. Greedy output depends on _B_ through kernel numerics, so we compare variants only at the same _B_ , each AL ratio with a 95% paired-bootstrap interval over prompts (Table 21). 

Stage times come from one Nsight capture per variant and _B_ , ten decode steps after five full-batch warmup steps, all with _B_ requests running. As at batch 1 (App. G), the profiler leaves out time a step spends off the GPU in three cells, so their stage sums can fall up to 13% below the unprofiled _T_ iter. Nsight therefore supplies proportions only, and every speedup comes from the unprofiled runs. **Context sweep.** Batch 1, six SPEED-Bench `throughput_8k` , `16k` and `32k` prompts per context, run back to back in one job per variant with a 34,816-token window, `max_new_tokens` 2,048 and no profiling. The per-prompt standard error of the speedup is 0.12–0.2% on DFlash-Qwen and at most 0.85% on DFlash-GPT-OSS. On EAGLE-3-GPT-OSS quarter width’s speedup falls 1.6% from 8k to 32k, about four standard errors, while half width’s is flat. 

## F Per-operation attribution in full

Table 23 gives the time of every draft operation. 

**Table 23: Every draft operation, all four cells, on B200** , _µ_ s per iteration and share of the variant’s draft-body saving. Totals are draft-body kernel time, without inter-kernel gaps, the DFlash context pre-pass (Table 7, outside) or the EAGLE-3 carry-in GEMM. GEMMs are identified by sequential position (App. G). Negative entries are costs of narrowing. The DFlash input adapter, the only operation narrowing adds, takes 4.2–7.2 _µ_ s per iteration and is counted in _other_.

|Operation|Qwen3-8B full|Qwen3-8B half|Qwen3-8B qtr|Qwen3-8B half save|Qwen3-8B qtr save|GPT-OSS-20B full|GPT-OSS-20B half|GPT-OSS-20B qtr|GPT-OSS-20B half save|GPT-OSS-20B qtr save|
|---|---|---|---|---|---|---|---|---|---|---|
|_DFlash_ (µs per iteration)|||||||||||
|**folded LM head**|**206.2**|99.4|53.3|**42.4%**|**43.6%**|**166.5**|86.9|46.1|**37.6%**|**40.6%**|
|FC1 (`gate_up`)|180.7|95.3|56.0|33.9%|35.5%|134.1|76.9|50.0|27.0%|28.3%|
|FC2 (`down`)|90.7|53.2|47.2|14.9%|12.4%|77.5|54.9|51.7|10.7%|8.7%|
|QKV projection|52.3|34.2|26.1|7.2%|7.5%|60.5|41.7|32.2|8.9%|9.5%|
|O projection|44.0|35.9|27.3|3.2%|4.8%|53.2|44.2|42.6|4.2%|3.6%|
|_attention_|55.2|54.5|55.3|0.3%|−0.0%|84.2|80.7|81.1|1.7%|1.1%|
|_other_|144.2|149.0|157.4|−1.9%|−3.8%|241.1|220.0|216.7|10.0%|8.2%|
|**body total**|**773.2**|**521.5**|**422.6**|**251.7**|**350.6**|**817.1**|**605.3**|**520.5**|**211.7**|**296.6**|
|_EAGLE-3_ (µs per iteration, seven speculative steps)|||||||||||
|**LM head**|**304.9**|174.2|96.4|**29.6%**|**34.5%**|**403.2**|226.0|130.7|**80.6%**|**80.6%**|
|FC1 (`gate_up`)|239.4|131.0|78.7|24.5%|26.6%|58.0|39.0|29.6|8.6%|8.4%|
|QKV projection|131.0|73.6|48.5|13.0%|13.7%|85.1|53.5|37.5|14.4%|14.1%|
|FC2 (`down`)|127.5|76.1|70.9|11.6%|9.4%|42.6|46.1|32.3|−1.6%|3.0%|
|O projection|62.1|48.1|37.7|3.2%|4.0%|53.5|45.5|37.2|3.6%|4.8%|
|norms (inside `other`)||||||86.4|75.4|60.4|5.0%|7.7%|
|_attention_|83.5|82.7|82.5|0.2%|0.2%|76.4|79.8|79.6|−1.5%|−0.9%|
|_other_|472.0|392.7|402.1|17.9%|11.6%|318.6|338.7|378.4|−9.1%|−17.7%|
|**body total**|**1420.4**|**978.4**|**816.8**|**442.0**|**603.6**|**1123.8**|**904.0**|**785.7**|**219.8**|**338.1**|



## G Profiling method

**Timing at batch 1.** The _T_ iter and TPOT of Table 3 use every decode step of turns with at least 8 steps except the first, whose log line includes prefill time. _T_ iter is their mean time and TPOT their total time over the tokens they accept, so TPOT equals _T_ iter over those steps’ mean acceptance, which differs from AL by at most 0.4%. 

Every profile uses one summarization prompt, 866 tokens in the Qwen3-8B tokenizer, with a 4,096-token context and 128 new tokens, and runs in production mode, with CUDA graphs and overlap scheduling on, and discards graph warmup. Profiling changes absolute times by a few percent, but width ratios agree with an unprofiled run of the same prompt to 0.2–0.9% in every cell, so we read profiled stage times as proportions. Per-operation NVTX ranges do not survive CUDA graphs, so we identify each draft GEMM by its position in the kernel stream rather than by name. 

## H DGX Spark (GB10) setup and results

**Table 24: Serving on B200 and GB10.** Every setting matches B200 unless GB10 cannot run it. Within a GPU, all three widths of a cell share one configuration. 

|Setting|B200|GB10|
|---|---|---|
|GPU|SM100, HBM3e, 8 TB/s|SM121, unified LPDDR5x, 273 GB/s|
|Target attention, Qwen3-8B|TRT-LLM MHA|**FlashInfer**|
|Target attention, GPT-OSS-20B|TRT-LLM MHA|**FA4**|
|KV page size (follows the target attention backend)|64|**1**|
|Static memory fraction|0.75–0.9|**0.5**|
|Draft attention|FA4|FA4|
|MoE runner, GPT-OSS-20B|FlashInfer MXFP4|FlashInfer MXFP4|
|KV cache|target FP8 on Qwen3-8B, else BF16|same|
|CUDA graphs, overlap, radix cache|on, on, off|same|
|Speculative settings, drafts, targets|Table 2|same|
|SGLang|0.5.18 nightly|same|

**Table 25: Main result on DGX Spark (GB10) at temperature 0.** The same drafts and 880-prompt contract as Table 3, batch 1, one GB10. TPOT is _T_ iter over pooled AL. ∆AL is relative to the full-width draft. Bold marks each cell’s best AL and TPOT speedup. Temperature 1 is in Table 26.

|Target|Draft|AL|∆AL|T_iter (ms)|TPOT (ms)|T_iter speedup|**TPOT speedup**|
|---|---|---|---|---|---|---|---|
|**DFlash**||||||||
|Qwen3-8B|full 4,096|**4.156**|—|41.810|10.060|1.00×|1.00×|
||half 2,048|4.149|−0.17%|34.718|8.368|1.20×|1.20×|
||quarter 1,024|3.899|−6.17%|31.025|7.956|1.35×|**1.26**×|
|GPT-OSS-20B|full 2,880|**4.395**|—|46.232|10.520|1.00×|1.00×|
||half 1,440|4.306|−2.02%|40.142|9.323|1.15×|1.13×|
||quarter 720|4.224|−3.89%|37.143|8.794|1.24×|**1.20**×|
|**EAGLE-3**||||||||
|Qwen3-8B|full 4,096|**3.487**|—|50.923|14.604|1.00×|1.00×|
||half 2,048|3.381|−3.02%|40.761|12.054|1.25×|1.21×|
||quarter 1,024|3.389|−2.81%|34.440|10.162|1.48×|**1.44**×|
|GPT-OSS-20B|full 2,880|3.733|—|52.660|14.108|1.00×|1.00×|
||half 1,440|**3.745**|+0.33%|42.894|11.453|1.23×|1.23×|
||quarter 720|3.634|−2.65%|38.168|10.504|1.38×|**1.34**×|



**Table 26: GB10 at temperature 1.** As Table 25, at temperature 1 with seed 7. 

|Target|Draft|AL|∆AL|T_iter (ms)|TPOT (ms)|T_iter speedup|**TPOT speedup**|
|---|---|---|---|---|---|---|---|
|**DFlash**||||||||
|Qwen3-8B|full 4,096|**2.848**|—|42.769|15.016|1.00×|1.00×|
||half 2,048|2.828|−0.70%|35.587|12.582|1.20×|1.19×|
||quarter 1,024|2.738|−3.86%|32.004|11.688|1.34×|**1.28**×|
|GPT-OSS-20B|full 2,880|**2.275**|—|45.786|20.128|1.00×|1.00×|
||half 1,440|2.249|−1.16%|39.828|17.713|1.15×|1.14×|
||quarter 720|2.226|−2.14%|36.719|16.494|1.25×|**1.22**×|
|**EAGLE-3**||||||||
|Qwen3-8B|full 4,096|**2.637**|—|50.703|19.228|1.00×|1.00×|
||half 2,048|2.542|−3.62%|40.348|15.876|1.26×|1.21×|
||quarter 1,024|2.530|−4.04%|33.787|13.353|1.50×|**1.44**×|
|GPT-OSS-20B|full 2,880|2.076|—|52.685|25.377|1.00×|1.00×|
||half 1,440|**2.093**|+0.80%|42.865|20.483|1.23×|1.24×|
||quarter 720|2.046|−1.46%|38.031|18.590|1.39×|**1.37**×|



**Setup.** GB10 runs the same drafts, targets, SGLang build and evaluation as B200, and keeps every B200 serving setting it can (Table 24). Two things differ. The B200 target attention kernel, TRT-LLM MHA, does not run on GB10, so the Qwen3-8B target uses FlashInfer and GPT-OSS-20B uses FA4, the one option SGLang supports for its attention sinks, and the KV page size follows each backend’s default. GB10’s 128 GB of memory is also shared with the operating system, so SGLang gets half of it. At that budget the Qwen3-8B KV pool holds 542K tokens with DFlash and 678K with EAGLE-3, which seats only 305 and 385 of the 512 requests at _B_ =512, so its sweeps stop at _B_ =256. GPT-OSS-20B, with a 128-token window in half its layers, seats all 512. **Measurement.** All three widths of a cell run back to back on one node, and repeated full-width runs on different nodes agree within 0.7% on _T_ iter. TPOT on the panel is mean _T_ iter over pooled AL. **Results.** At temperature 0 halving gives 1.13–1.23 _×_ end to end and quartering 1.20–1.44 _×_ (Table 25), and at temperature 1 1.14–1.24 _×_ and 1.22–1.44 _×_ (Table 26). Quarter width is the fastest variant in every cell at both temperatures. Full-width AL is within 3.3% of B200’s in every cell, and narrowing costs at most 3.0% acceptance at half width and 2.7–6.2% at quarter, within 1.8 points of B200. On _T_ iter alone half width is 1.15–1.25 _×_ faster and quarter width 1.24–1.48 _×_ , against 1.07–1.12 _×_ and 1.11–1.16 _×_ on B200. 

**Table 27: GB10 stage split.** Per-iteration stage times on GB10 at batch 1 on the profiling prompt of Table 5, with _t_ draft measured as there. _t_ verify is the unprofiled _T_ iter minus _t_ draft, so the last column is the unprofiled _T_ iter (App. H).

|Family / target|Draft|t_draft (ms)|vs full|t_verify (ms)|sum, vs full|
|---|---|---|---|---|---|
|DFlash, Qwen3-8B|full 4,096|15.38|—|25.42|40.80|
||half 2,048|8.10|**−47.3%**|25.32 (−0.40%)|33.42 (1.22×)|
||quarter 1,024|4.30|**−72.0%**|25.42 (−0.02%)|29.72 (1.37×)|
|DFlash, GPT-OSS-20B|full 2,880|12.80|—|31.45|44.25|
||half 1,440|6.67|**−47.9%**|31.72 (+0.87%)|38.39 (1.15×)|
||quarter 720|3.72|**−70.9%**|32.01 (+1.78%)|35.73 (1.24×)|
|EAGLE-3, Qwen3-8B|full 4,096|24.34|—|29.21|53.55|
||half 2,048|13.68|**−43.8%**|28.95 (−0.90%)|42.63 (1.26×)|
||quarter 1,024|6.87|**−71.8%**|29.61 (+1.38%)|36.49 (1.47×)|
|EAGLE-3, GPT-OSS-20B|full 2,880|19.52|—|32.20|51.72|
||half 1,440|10.09|**−48.3%**|31.95 (−0.77%)|42.04 (1.23×)|
||quarter 720|5.04|**−74.2%**|32.11 (−0.26%)|37.15 (1.39×)|



**Table 28: Where the draft-side saving comes from on GB10.** ms per iteration, ratio to full width in brackets, with columns as in Table 7. GEMMs are assigned to operations by their position in the kernel stream. _Outside_ holds the DFlash context pre-pass and input adapter and the EAGLE-3 carry-in GEMM, plus inter-kernel gaps on DFlash-Qwen, so each row sums to _t_ draft (Table 27). Unlike Table 7, the DFlash input adapter is in _outside_ , because the position-based assignment does not separate its GEMM from the context projections. Attention, inside _rest of body_ , stays at 0.08–0.19 ms. 

|Family / target|Draft|attn. proj.|MLP|head|rest of body|outside|t_draft|
|---|---|---|---|---|---|---|---|
|DFlash, Qwen3-8B|full 4,096|1.92|6.70|5.39|0.34|1.04|15.38|
||half|0.96 (2.00×)|3.39 (1.97×)|2.68 (2.01×)|0.31 (1.12×)|0.76|8.10 (1.90×)|
||quarter|0.52 (3.69×)|1.71 (3.91×)|1.36 (3.95×)|0.28 (1.20×)|0.43|4.30 (3.57×)|
|DFlash, GPT-OSS-20B|full 2,880|1.93|4.73|5.02|0.43|0.69|12.80|
||half|1.02 (1.90×)|2.36 (2.00×)|2.53 (1.99×)|0.36 (1.20×)|0.41|6.67 (1.92×)|
||quarter|0.52 (3.70×)|1.26 (3.76×)|1.38 (3.63×)|0.35 (1.23×)|0.21|3.72 (3.44×)|
|EAGLE-3, Qwen3-8B|full 4,096|4.43|9.02|9.99|0.41|0.48|24.34|
||half|2.70 (1.64×)|5.41 (1.67×)|4.92 (2.03×)|0.39 (1.05×)|0.27|13.68 (1.78×)|
||quarter|1.34 (3.32×)|2.66 (3.39×)|2.39 (4.18×)|0.36 (1.14×)|0.13|6.87 (3.54×)|
|EAGLE-3, GPT-OSS-20B|full 2,880|2.75|1.96|14.16|0.39|0.25|19.52|
||half|1.69 (1.63×)|1.00 (1.96×)|6.89 (2.06×)|0.37 (1.06×)|0.14|10.09 (1.93×)|
||quarter|0.90 (3.06×)|0.46 (4.22×)|3.12 (4.53×)|0.48 (0.81×)|0.08|5.04 (3.87×)|



**Table 29: Draft GEMM time and bandwidth on B200 and GB10.** DFlash-Qwen, batch 1. The vocabulary projection is one kernel per iteration, and each other projection is one kernel in each of the five draft layers. Weight MB is one kernel’s BF16 weights at full width, and halves with each halving of width. _µ_ s is one kernel’s measured time. % is weight bytes over time as a share of peak memory bandwidth (8 TB/s on B200, 273 GB/s on GB10), which no kernel reaches in practice, so the trend with width matters more than the absolute level. Activations are small at batch 1, so weight bytes are close to all the bytes a kernel moves. _All five_ pools the 21 kernels. 

|Operation|kernels|weight MB|B200 full µs|B200 half µs|B200 qtr µs|B200 full %|B200 half %|B200 qtr %|GB10 full µs|GB10 half µs|GB10 qtr µs|GB10 full %|GB10 half %|GB10 qtr %|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|Vocabulary projection|1|1,245|206.2|99.4|53.3|75|78|73|5,388|2,679|1,363|85|85|84|
|FC1 (gate/up)|5|201|36.1|19.1|11.2|70|66|56|882|445|226|84|83|82|
|FC2 (down)|5|101|18.1|10.6|9.4|69|59|33|457|234|116|81|79|79|
|QKV projection|5|50|10.5|6.8|5.2|60|46|30|228|114|58|81|81|80|
|O projection|5|34|8.8|7.2|5.5|48|29|19|155|78|46|79|79|67|
|All five|21|—|—|—|—|69|62|47|—|—|—|83|83|81|



**Profiles.** Stage times come from one Nsight capture per variant on the same prompt and settings as the B200 profiles (App. G), with _t_ draft measured as on B200 in each cell and GEMMs assigned to operations by their position in the kernel stream. The GB10 entries of all three tables average the same nine decode windows per variant. _t_ verify is taken from the unprofiled _T_ iter because in DFlash-GPT-OSS the profiled verify window shifts by up to 6% across widths. It moves by at most 1.8% with width in every cell. Table 27 gives the stage split, Table 28 the draft time by operation and Table 29 the time and fraction of peak bandwidth of each DFlash-Qwen draft GEMM kernel on both GPUs. 

**Table 30: End-to-end speedup over full width across batch size on GB10.** TPOT speedup on the 512 SPEED-Bench throughput prompts of Table 9, under the same estimator. The first row of each cell is the full-width draft’s unprofiled _T_ iter. Draft share is full-width draft time over draft plus verify, from a separate Nsight capture of about ten full-batch steps on the first _B_ of the same prompts, measured as in Table 9. There is no capture at _B_ =512. Qwen3-8B does not fit at _B_ =512 in the memory GB10 leaves for SGLang (App. H).

|Family|Target|Row|B=1|32|64|128|256|512|
|---|---|---|---|---|---|---|---|---|
|DFlash|Qwen3-8B|full-width T_iter (ms)|45.4|110.3|187.0|383.3|804.4|—|
|||half|1.18×|1.13×|1.12×|1.14×|1.12×|—|
|||quarter|1.29×|1.17×|1.16×|1.19×|1.16×|—|
|||draft share|36.9%|30.9%|27.6%|28.1%|26.1%|—|
||GPT-OSS-20B|full-width T_iter (ms)|45.7|96.5|126.8|202.0|382.1|709.9|
|||half|1.13×|1.06×|1.06×|1.06×|1.09×|1.09×|
|||quarter|1.20×|1.11×|1.07×|1.08×|1.11×|1.11×|
|||draft share|28.6%|21.7%|22.4%|25.0%|26.6%|—|
|EAGLE-3|Qwen3-8B|full-width T_iter (ms)|53.6|86.9|132.5|228.4|439.2|—|
|||half|1.20×|1.12×|1.09×|1.07×|1.04×|—|
|||quarter|1.38×|1.21×|1.14×|1.10×|1.05×|—|
|||draft share|48.9%|34.2%|28.5%|25.8%|20.9%|—|
||GPT-OSS-20B|full-width T_iter (ms)|52.4|98.4|125.7|188.4|338.2|627.1|
|||half|1.20×|1.07×|1.05×|1.02×|1.01×|1.02×|
|||quarter|1.31×|1.12×|1.08×|1.04×|1.03×|1.03×|
|||draft share|38.8%|21.7%|21.0%|19.0%|17.8%|—|



**Batch sweep.** Table 30 uses the prompts, estimator and settings of the B200 sweep (App. E). 

## I H100 reproduction

**Setup.** Serving differs from B200 in the target (FP8 instead of NVFP4), attention (FA3 for target and draft instead of TRT-LLM MHA and FA4) and KV cache (BF16 instead of FP8), the fastest configuration we timed on the full-width draft. Width comparisons are controlled within this setup. Absolute acceptance is 8.6–9.7% lower than on B200 in every variant, and because NVFP4 does not run on H100 we cannot separate the effect of FP8 serving from that of attention numerics. 

**Results.** Half width stays at acceptance parity (Table 31), +0.70% against +0.84% on B200, and quarter width costs 4.42% against 5.44%. Both narrow drafts decode 1.11 _×_ faster, so the two widths tie, where on B200 halving led, 1.09 _×_ against 1.06 _×_ . In the profiled prompt (Table 32) the quarter draft runs 2.37 _×_ faster, against 1.75 _×_ on B200 (Table 7), with its MLP and attention projections at 3.37 _×_ and 2.67 _×_ against 2.63 _×_ and 1.80 _×_ . Of the quarter-width _t_ draft saving the head supplies 35%, the MLP 43% and the attention projections 13%. **Measurement.** TPOT is mean _T_ iter over pooled AL, over about 190K–200K iterations per variant. Each SGLang decode log line is timed from the previous line, so the two lines after each prefill include prefill time and are dropped. Dropping one, two or four lines moves no speedup by more than 0.001 _×_ . Stage times come from one Nsight capture per variant on the B200 profiling prompt (App. G), with a 2,048-token context and 1,024 new tokens instead of 4,096 and 128. Nsight adds 1.1–1.6% to _T_ iter, and profiled and unprofiled speedups agree within 0.5%. 

**Table 31: H100 reproduction.** DFlash on Qwen3-8B with the same drafts and 880-prompt contract as Table 3 ( _T_ =0, _B_ =1), on a Qwen3-8B FP8 target with FA3 attention and a BF16 KV cache. Stage times come from one profiled prompt. The last column repeats the B200 speedup. 

|Draft|AL|∆AL|T_iter (ms)|TPOT (ms)|t_draft (ms)|t_verify (ms)|TPOT speedup|B200|
|---|---|---|---|---|---|---|---|---|
|full 4,096|3.886|—|6.247|1.607|1.502|4.800|1.00×|1.00×|
|half 2,048|3.914|+0.70%|5.682|1.452|0.930 (−38.1%)|4.807|1.11×|1.09×|
|quarter 1,024|3.715|−4.42%|5.395|1.452|0.633 (−57.8%)|4.810|1.11×|1.06×|



**Table 32: Draft operations on H100.** DFlash on Qwen3-8B, _µ_ s per iteration, with the ratio against full width in brackets. Columns as in Table 7. Only the ratios are comparable across GPUs. 

|Draft|attn. proj.|MLP|head|rest of body|outside|t_draft|
|---|---|---|---|---|---|---|
|full 4,096|175.7|536.8|414.8|197.8|177.1|1502.3|
|half 2,048|103.0 (1.71×)|285.3 (1.88×)|208.0 (1.99×)|201.5 (0.98×)|132.2|929.9 (1.62×)|
|quarter 1,024|65.9 (2.67×)|159.4 (3.37×)|107.6 (3.86×)|193.6 (1.02×)|107.0|633.4 (2.37×)|

## J Quantizing the draft

**Setup.** We compare six variants of DFlash-Qwen, the full-, half- and quarter-width BF16 drafts and the same three drafts quantized to NVFP4. We quantize them after training, with no further training, using ModelOpt 0.47 (NVFP4 preset, `max` algorithm). Every decoder-layer GEMM (QKV, O, gate/up and down) and the draft’s vocabulary projection run in NVFP4 with FP4 weights and FP4 activations (W4A4) on FlashInfer 0.6.17 FP4 GEMMs. NVFP4 uses 16-element blocks with an FP8 scale per block and an FP32 scale per tensor. Weight scales come from the weights, and fused QKV and gate/up shards share one per-tensor scale. Activation block scales are computed at run time, and each GEMM’s per-tensor activation scale is fixed at the ModelOpt drafter default (amax 448), so no calibration data is used. Calibrating it instead, to each GEMM’s maximum over 64 SPEED-Bench throughput prompts disjoint from the panel, moved AL by at most 0.4% in a run that kept the vocabulary projection in BF16. At full width we quantize a copy of the target’s BF16 head to NVFP4, and the target keeps its own BF16 head for verification. At half and quarter width we fold first, computing _W_ fold = _W_ lm _W_ out from the BF16 head in FP32 and rounding it to BF16, and then quantize _W_ fold once to NVFP4. Every width’s vocabulary projection is therefore quantized once, from BF16. `fc` , `input_adapter` , the norms, attention and the draft KV cache stay in BF16, and so does a copy of the context K/V weights, which keeps the context pre-pass on its fused GEMM. The target and its verification are unchanged, so decoding stays lossless. Each category’s six variants ran in one job on the same four GPUs of one node, each W4A4 variant at the same time as its same-width BF16 variant, and all 11 categories ran twice, on different nodes. The two passes agree within 0.002 _×_ on every speedup. Table 3’s DFlash-Qwen rows come from this run’s BF16 variants. **Results.** Quantization gains less as the draft narrows (Table 33). W4A4 speeds up the iteration by 1.09 _×_ at full width, 1.04 _×_ at half and 1.02 _×_ at quarter, and costs 2.3–3.4% acceptance at each width, so it speeds up end-to-end decoding by 1.07 _×_ , 1.02 _×_ and 0.99 _×_ . Each FP4 projection runs a separate activation-quantize kernel, about 48 _µ_ s per step in all at both full and half width, and FP4 GEMMs bottom out at about 5 _µ_ s, so the small GEMMs of a narrow draft gain little. Halving alone (1.09 _×_ , +0.84% acceptance) beats quantizing the full-width draft (1.07 _×_ , _−_ 2.36%). The two compose at half width, where the quantized half-width draft is the fastest variant at 1.11 _×_ , but not at quarter width. We leave other drafter–target pairs, large batches and quantization-aware training to future work. 

**Table 33: Quantizing the draft at each width.** DFlash on Qwen3-8B with the 880-prompt contract of Table 3 ( _T_ =0, _B_ =1, one B200). W4A4 is NVFP4 post-training quantization of the draft’s decoder GEMMs and vocabulary projection. All six variants of a category ran in one job on the same GPUs, and the BF16 rows are those of Table 3. ∆AL and the same-width speedups are against the BF16 draft of the same width, and the last column is the TPOT speedup over the full-width BF16 draft. Bold marks the best. 

|Draft|Precision|AL|∆AL|_T_iter (ms)|TPOT (ms)|_T_iter speedup|TPOT speedup|vs full BF16|
|---|---|---|---|---|---|---|---|---|
|full 4,096|BF16|4.298|—|3.585|0.834|—|—|1.00×|
|half 2,048|BF16|4.334|—|3.313|0.764|—|—|1.09×|
|quarter 1,024|BF16|4.064|—|3.197|0.787|—|—|1.06×|
|full 4,096|W4A4|4.196|−2.36%|3.284|0.782|1.09×|1.07×|1.07×|
|half 2,048|W4A4|4.232|−2.33%|3.180|0.751|1.04×|1.02×|**1.11**×|
|quarter 1,024|W4A4|3.925|−3.42%|3.130|0.797|1.02×|0.99×|1.05×|
