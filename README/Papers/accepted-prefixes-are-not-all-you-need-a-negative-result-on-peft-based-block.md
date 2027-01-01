# Accepted Prefixes Are Not All You Need: A Negative Result on PEFT-Based Block-Diffusion Drafting

> **Paper metadata**
>
> - **Authors:** Abdurrahman Javat, Allan Kazakov
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-07-14
> - **Identifier:** arXiv:2607.12422v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2607.12422v1)
> - **Ingest source:** `README/Papers/pdfs/accepted-prefixes-are-not-all-you-need-a-negative-result-on-peft-based-block.pdf` ([PDF](https://arxiv.org/pdf/2607.12422))
> - **Source SHA-256:** `119b4a43c160edb98ea6414c35b1ac506f2b6b419a03dfd3577c63329b1a4090`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [CATS: Cascaded Adaptive Tree Speculation for Memory-Limited LLM Inference Acceleration](./cats-cascaded-adaptive-tree-speculation-for-memory-limited-llm-inference.md) — Compare proposal quality with total verification work.
- [Native Draft Architectures for Speculative Decoding in the Coding Era](./native-draft-architectures-for-speculative-decoding-in-the-coding-era.md) — Compare proposal quality with total verification work.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Fast Inference from Transformers via Speculative Decoding](./fast-inference-from-transformers-via-speculative-decoding.md) — cited in references (arXiv:2211.17192)
- **Papers:** [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](./eagle-2-faster-inference-of-language-models-with-dynamic-draft-trees.md) — cited in references (arXiv:2406.16858)
- **Papers:** [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](./eagle-3-scaling-up-inference-acceleration-of-large-language-models-via-training-time.md) — cited in references (arXiv:2503.01840)
- **Papers:** [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](./eagle-speculative-sampling-requires-rethinking-feature-uncertainty.md) — cited in references (arXiv:2401.15077)

---

Abdurrahman Javat, Allan Kazakov

Bahçeşehir University,
Department of Artificial Intelligence

{abdurrahman.javat,allan.kazakov}@bahcesehir.edu.tr

## Abstract

Speculative decoding accelerates autoregressive language model inference by using a cheap drafter to propose multiple future tokens and a target model to verify them. A common design goal is therefore to improve draft quality while reducing auxiliary parameters and systems overhead. We study a negative result for this direction through PEFT-BD, a same-backbone speculative decoding method in which a LoRA-like adapter acts as a block-diffusion drafter for an autoregressive verifier. PEFT-BD is motivated by several attractive properties: it avoids tokenizer mismatch, avoids loading a separate draft model, adds only a small number of trainable parameters, and uses a BD3LM-style denoising objective to propose a block of tokens in parallel.

Despite these advantages, PEFT-BD does not yield a practical speedup in our Qwen3-0.6B experiments. Although the method obtains nontrivial accepted prefixes, profiling shows that each speculative step requires an adapter-enabled full-backbone draft pass followed by an adapter-disabled full-backbone verification pass. Thus, the drafter is parameter-efficient but not compute-efficient. Our results isolate a simple but important condition for successful speculative decoding: the drafter must be substantially cheaper to execute than the verifier. Longer accepted prefixes alone cannot compensate when draft computation remains verifier-scale.

## 1 Introduction

Autoregressive language models decode one token at a time, making generation latency a core bottleneck in LLM serving. Speculative decoding reduces this bottleneck by using a drafter to propose future tokens and a target model to verify them, preserving the target model’s outputs while reducing the number of sequential target-model steps when proposals are accepted (Leviathan et al., 2023; Chen et al., 2023).

The usual premise is that the drafter is not only accurate, but substantially cheaper than the verifier. Existing methods achieve this asymmetry with smaller draft models, prediction heads, feature-level drafters, or specialized multi-token proposal mechanisms (Li et al., 2025b; Cai et al., 2025; Chen et al., 2026; Liu et al., 2026). These designs can introduce extra serving complexity, including additional model weights, draft-target alignment issues, and tokenizer compatibility constraints.

We study PEFT-BD, a same-backbone speculative decoding method that attaches a LoRA-like block-diffusion drafter to the verifier. The method is designed to avoid tokenizer mismatch and separate draft-model overhead while proposing $D = 16$ future tokens in parallel. Despite this motivation, our experiments show that PEFT-BD does not yield a practical speedup: the adapter drafter still runs a full-backbone pass before the verifier runs its own full-backbone pass.

Our contribution is a focused negative result for same-backbone speculative decoding. We show that PEFT-BD satisfies several desirable design goals—shared tokenizer, no separate draft model, parameter-efficient adaptation, and block-parallel proposal generation—yet fails to provide speedup because its draft path remains verifier-scale. This isolates drafter–verifier compute asymmetry as a necessary practical condition that accepted-prefix length alone cannot replace.

## 2 Related Work

**Speculative decoding.** Speculative decoding accelerates autoregressive inference by using a drafter to propose future tokens that are then verified by the target model (Leviathan et al., 2023; Chen et al., 2023). Its speedup depends on both draft quality and draft cost. PEFT-BD focuses on the latter: it studies a case where the drafter is parameter-efficient and produces nontrivial accepted prefixes, but is not sufficiently cheaper to execute than the verifier.

**Lightweight drafters.** Recent methods improve speculative decoding by making the draft path cheaper than full target-model decoding. EAGLE predicts future features and uses them to construct draft tokens, reducing drafting cost while maintaining high acceptance (Li et al., 2025b, 2024, 2025a). FastMTP trains a lightweight multi-token prediction head with shared weights and self-distillation, making it a practical same-model-style baseline with an available training recipe and serving path (Cai et al., 2025). These methods differ architecturally, but they share the same central requirement: the draft path must be compute-light relative to verification.

**Parallel and diffusion-style drafting.** DFlash and DART are closest to PEFT-BD conceptually because they target parallel or diffusion-inspired drafting. DFlash uses a lightweight block-diffusion drafter to propose multiple future tokens in parallel (Chen et al., 2026). DART similarly aims to reduce drafting cost by predicting multiple future positions with a lightweight draft module and constructing candidates through n-gram-guided tree search (Liu et al., 2026). These methods point toward the kind of low-cost draft architecture suggested by our negative result. However, they were not fair drop-in baselines for our Qwen3-0.6B setting: released DFlash checkpoints do not include Qwen3-0.6B, and DART’s released Qwen-family weights start at larger base models and rely on a custom n-gram/tree-search inference path.

**Parameter-efficient adaptation.** PEFT-BD also relates to parameter-efficient fine-tuning, especially LoRA-style adapters (Hu et al., 2021). Adapters are attractive for speculative decoding because they can share the verifier’s tokenizer, vocabulary, and backbone while adding few trainable parameters. Our result shows that this is not enough: a parameter-efficient drafter can still be compute-expensive if it executes the full target backbone.

## 3 PEFT-BD

PEFT-BD is a same-backbone speculative decoding method. It uses the original autoregressive model as the verifier and attaches a LoRA-like adapter as the drafter (Hu et al., 2021). The adapter is trained by distillation from the verifier on 50k TULU-3 samples (Lambert et al., 2025), with a block-diffusion objective inspired by BD3LM (Arriola et al., 2025). In our implementation, the block size is $D = 16$.

At inference time, PEFT-BD alternates between two modes of the same model. With the adapter enabled, the model drafts a block of candidate tokens. With the adapter disabled, the original autoregressive model verifies the proposed block. This avoids tokenizer mismatch and removes the need to load a separate draft model.

Given a context $x_{1:t}$, PEFT-BD proceeds as follows:

1. Enable the adapter and append a block of $D$ masked future positions.
2. Denoise the full block in one draft step, producing a candidate block $\hat{x}_{t+1:t+D}$.
3. Disable the adapter and run the base autoregressive verifier on the proposed block.
4. Accept the longest prefix of $\hat{x}_{t+1:t+D}$ that matches the verifier.
5. Append the accepted prefix and repeat until the generation budget is reached.

The motivation is that the drafter is parameter-efficient, shares the verifier’s tokenizer and backbone, and proposes multiple tokens in parallel rather than autoregressively. In principle, this should reduce several common sources of speculative decoding overhead: separate draft-model memory, draft-target tokenizer mismatch, and sequential draft generation.

However, the design also creates the central failure mode studied in this paper. Although the adapter adds few trainable parameters, drafting still executes the full transformer backbone. Thus, each speculative step consists of an adapter-enabled full-backbone draft pass followed by an adapter-disabled full-backbone verification pass. PEFT-BD is therefore parameter-efficient but not necessarily compute-efficient.

A simple cost model makes the issue explicit. Let $A$ be the number of accepted tokens per speculative round, $C_d$ the draft cost, and $C_v$ the verification cost. Speculative decoding is useful only when

$$
\frac{C_d + C_v}{A}
$$

is smaller than the cost of producing the same tokens with the target model alone. Increasing $A$ helps, but only if $C_d$ is sufficiently small. PEFT-BD tests the case where the accepted prefix is nontrivial, but $C_d$ remains close to verifier-scale computation.

## 4 Experiments

### 4.1 Setup

We evaluate PEFT-BD on Qwen3-0.6B instruct model (Yang et al., 2025). The drafter is trained as a LoRA-like adapter on top of the same backbone used by the verifier. Unless otherwise stated, we use block size $D = 16$, one denoising step, bf16 precision, maximum generation length 256, and exact verification.

We evaluate on held-out TULU-style instruction prompts rendered with the Qwen chat template. The primary serving experiments use native SGLang with tensor parallelism 1. We also run local HuggingFace diagnostic loops. The SGLang runs provide optimized serving throughput and accepted-prefix summaries, while the local loops provide exact token/block acceptance and greedy-output audit information. We treat these as complementary: SGLang results are used for end-to-end serving performance, while local runs are used for algorithmic diagnostics.

### 4.2 Baselines

FastMTP is the main speculative decoding baseline because it provides a practical training and inference path for our model setting (Cai et al., 2025).

We do not include DFlash or DART as primary baselines because neither method provides a fair drop-in Qwen3-0.6B baseline for our setting. Released DFlash checkpoints do not include Qwen3-0.6B. DART releases inference code and Qwen-family draft weights for larger base models, but not for Qwen3-0.6B; reproducing a Qwen3-0.6B DART drafter would require reimplementing its training procedure from the paper and repository rather than using a released checkpoint or runnable training recipe. Including these methods would therefore change the base model, serving path, or implementation effort, rather than isolate the PEFT-BD design choice.

### 4.3 Metrics

We report throughput in output tokens per second and accepted prefix length per speculative round. For local diagnostic runs, we also report token acceptance rate, block acceptance rate, and exact greedy-output audit results when available. For profiling, we measure draft and verification latency separately.

Our main question is not whether PEFT-BD can produce acceptable drafts, but whether those drafts are cheap enough to make speculation worthwhile. Therefore, the key comparison is between accepted prefix length and the actual compute cost of producing each draft.

### 4.4 Ablations

We include two small ablations. First, we compare one-step and two-step denoising to test whether additional denoising improves accepted-prefix behavior enough to offset its cost. Second, we compare anchored and unanchored drafting in the local verifier loop to measure whether a simple acceptance-improving heuristic changes the overall conclusion.

These ablations are not intended to exhaustively tune PEFT-BD. They are included to check whether the observed failure is caused by an obvious drafting choice.

## 5 Results

### 5.1 Accepted prefixes do not offset verifier-scale drafting

Figure 1 shows the main failure mode of PEFT-BD. In native SGLang evaluation, PEFT-BD obtains a longer mean accepted prefix than FastMTP, but substantially lower throughput. Across three repeated native SGLang runs, PEFT-BD accepts 2.881 tokens per speculative step on average and reaches 34.05 ± 0.20 tokens/s, compared to 1.511 accepted tokens and 188.01 ± 9.79 tokens/s for FastMTP.

This result separates draft quality from draft cost. PEFT-BD is not simply failing to produce plausible proposals: its accepted prefixes are nontrivial, and in this comparison they are longer than FastMTP’s. The issue is that each proposal is too expensive to produce. In other words, the relevant metric is not only how many drafted tokens are accepted, but how much computation was spent to obtain those accepted tokens. The repeated runs show that this gap is much larger than runtime variance.

Figure 1: Mean accepted prefix length versus throughput. All points use native SGLang unless marked with HF. The main native SGLang points report mean throughput over three repeated runs; uncertainty details are in Appendix A.7. Optimized SGLang greedy AR is omitted from the plot because our focus is the relation between accepted-prefix length and throughput among speculative methods; greedy-AR diagnostics and small-model context are reported in Appendices A.6–A.7.

### 5.2 The drafter is parameter-efficient but not compute-efficient

Profiling confirms that PEFT-BD does not provide the compute asymmetry required by speculative decoding. Each speculative step performs two full-backbone passes: one with the adapter enabled for drafting, and one with the adapter disabled for verification. As shown in Table 1, these passes have nearly identical latency.

| Fwd pass | LoRA | Token width | Calls | µ latency |
| --- | --- | --- | --- | --- |
| Draft | Active | 17 | 1769 | 50.285 ms |
| Verify | Inactive | 17 | 1769 | 50.621 ms |

Table 1: Forward-level PEFT-BD profile. Drafting costs approximately the same as verification.

A draft-cost oracle gives the same conclusion: we optimistically reduce only the draft-side full-backbone cost while holding verification cost, scheduling overhead, and the observed acceptance distribution fixed. Eliminating the entire draft-side cost would raise PEFT-BD only to 67.9 tokens/s, meaning even free drafting would not close the gap to FastMTP at the observed acceptance rate. The full oracle table appears in Appendix A.7.

### 5.3 Ablations do not change the conclusion

Two small ablations support the same diagnosis. Increasing denoising from one to two steps reduces both throughput and accepted-prefix length, from 34.05 to 7.29 tokens/s and from 2.881 to 1.021 accepted tokens. In the local HF verifier loop, anchoring slightly improves acceptance, increasing mean accepted prefix from 2.826 to 3.046, but throughput remains essentially unchanged at 15.4–15.6 tokens/s. Thus, neither extra denoising nor a simple acceptance-improving heuristic resolves the bottleneck: PEFT-BD remains limited by the expensive full-backbone draft pass.

## 6 Discussion

PEFT-BD isolates a simple failure mode: parameter-efficient drafting is not necessarily compute-efficient drafting. Although the drafter adds few trainable parameters and shares the verifier’s tokenizer and backbone, it still executes a full-backbone forward pass. As a result, each speculative step pays for both verifier-scale drafting and verifier-scale verification.

The oracle analysis strengthens this point. Improving acceptance alone is insufficient unless the draft execution path also becomes materially cheaper. In PEFT-BD, accepted-prefix gains are dominated by full-backbone draft computation; under our draft-cost oracle, even aggressive draft-cost reductions would still require much longer accepted prefixes to match stronger baselines.

At larger model scales, absolute throughput may change, but the structural requirement remains: same-backbone speculative methods need real drafter–verifier compute asymmetry. Future designs should therefore optimize the draft execution path itself, for example through layer skipping, early exits, lightweight heads, or state reuse, rather than only reducing trainable parameters or increasing accepted-prefix length.

## 7 Conclusion

We reported a negative result for PEFT-BD, a same-backbone adapter-based block-diffusion drafter for speculative decoding. PEFT-BD has several attractive properties: it shares the verifier’s tokenizer and backbone, avoids a separate draft model, adds only a small number of trainable parameters, and produces nontrivial accepted prefixes. However, these properties do not yield practical speedup in our Qwen3-0.6B experiments because the adapter drafter still executes a full-backbone forward pass.

The lesson is simple: accepted tokens are not free. In PEFT-BD, longer accepted prefixes do not compensate for verifier-scale drafting. Same-backbone speculative methods therefore need to make the draft path materially cheaper to execute, not merely more parameter-efficient or more acceptable to the verifier.

## Limitations

- **Single model scale.** Our experiments use Qwen3-0.6B. Larger models, architectures, or hardware may change absolute throughput, but not the structural issue unless the draft path stops scaling with the verifier. Our claim is therefore not that PEFT-BD will have identical slowdowns at every scale, but that same-backbone adapter drafting does not automatically create the drafter–verifier compute asymmetry required for speculative decoding.
- **One PEFT-BD training recipe.** We train the adapter on 50k TULU-3 samples with a one-step block-denoising objective. A larger distillation set, different masking schedule, different adapter placement, or different block-diffusion objective could improve acceptance. However, such changes would not remove the central compute issue unless they also make the draft execution path cheaper.
- **Two-step denoising was not trained directly.** Our denoise $> 1$ ablation should be interpreted cautiously. The adapter was trained for one-step denoising, so poor two-step performance does not imply that multi-step block diffusion is inherently unsuitable for speculative decoding.
- **Limited speculative baselines.** FastMTP is our main speculative decoding baseline because it provides a practical training and inference path for our model setting. We do not benchmark DFlash or DART directly because they do not provide drop-in Qwen3-0.6B checkpoints and serving paths for our setup. In particular, DART provides inference code and released Qwen-family weights for larger models, but reproducing a Qwen3-0.6B DART drafter would require additional training implementation work. Our experiments should therefore not be read as a broad comparison among speculative decoding methods.
- **Serving-stack dependence.** Throughput depends on the implementation, runtime, batching behavior, kernel support, and availability of optimized execution paths such as CUDA graphs. Our SGLang results are the main serving measurements, while our HuggingFace runs are diagnostic. Different serving stacks could change absolute throughput, although the measured full-backbone draft/verify symmetry is an algorithmic property of PEFT-BD.
- **Not a negative result for block diffusion or PEFT in general.** Our result is specific to a same-backbone adapter drafter that still executes the full verifier backbone. It should not be interpreted as evidence against block diffusion, DFlash-style lightweight drafters, DART-style lightweight modules, EAGLE-style feature drafters, or parameter-efficient adaptation more broadly.

## References

- Marianne Arriola, Aaron Gokaslan, Justin T Chiu, Zhihan Yang, Zhixuan Qi, Jiaqi Han, Subham Sekhar Sahoo, and Volodymyr Kuleshov. 2025. Block diffusion: Interpolating between autoregressive and diffusion language models. In *The Thirteenth International Conference on Learning Representations*.
- Yuxuan Cai, Xiaozhuan Liang, Xinghua Wang, Jin Ma, Haijin Liang, Jinwen Luo, Xinyu Zuo, Lisheng Duan, Yuyang Yin, and Xi Chen. 2025. Fastmtp: Accelerating llm inference with enhanced multi-token prediction. *arXiv preprint arXiv:2509.18362*.
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. *Preprint*, arXiv:2302.01318.
- Jian Chen, Yesheng Liang, and Zhijian Liu. 2026. Dflash: Block diffusion for flash speculative decoding. *Preprint*, arXiv:2602.06036.
- Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. 2021. Lora: Low-rank adaptation of large language models. *Preprint*, arXiv:2106.09685.
- Nathan Lambert, Jacob Morrison, Valentina Pyatkin, Shengyi Huang, Hamish Ivison, Faeze Brahman, Lester James V. Miranda, Alisa Liu, Nouha Dziri, Shane Lyu, Yuling Gu, Saumya Malik, Victoria Graf, Jena D. Hwang, Jiangjiang Yang, Ronan Le Bras, Oyvind Tafjord, Chris Wilhelm, Luca Soldaini, and 4 others. 2025. Tulu 3: Pushing frontiers in open language model post-training. *Preprint*, arXiv:2411.15124.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. *Preprint*, arXiv:2211.17192.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. Eagle-2: Faster inference of language models with dynamic draft trees. *Preprint*, arXiv:2406.16858.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025a. Eagle-3: Scaling up inference acceleration of large language models via training-time test. *Preprint*, arXiv:2503.01840.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2025b. Eagle: Speculative sampling requires rethinking feature uncertainty. *Preprint*, arXiv:2401.15077.
- Fuliang Liu, Xue Li, Ketai Zhao, Yinxi Gao, Ziyan Zhou, Zhonghui Zhang, Zhibin Wang, Wanchun Dou, Sheng Zhong, and Chen Tian. 2026. Dart: Diffusion-inspired speculative decoding for fast llm inference. *Preprint*, arXiv:2601.19278.
- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, and 41 others. 2025. Qwen3 technical report. *Preprint*, arXiv:2505.09388.

## A Experimental Details

### A.1 Shared verifier and data contract

All primary PEFT-BD and FastMTP comparisons use the same frozen target verifier, tokenizer, prompt source, and evaluation protocol. The verifier is Qwen3-0.6B, and prompts are drawn from the TULU-3 SFT mixture and formatted with the Qwen chat template with thinking disabled. Target continuations are generated greedily from the frozen verifier with temperature 0, maximum prompt length 512, and maximum continuation length 256.

Both methods are trained from the same AR-supervised continuation artifact rather than directly from the raw dataset text. The shared split contains 50k training examples, 1k validation examples, and 1k held-out test examples. Verification uses exact greedy top-1 matching and accepts the longest matching prefix.

### A.2 PEFT-BD training

PEFT-BD trains a LoRA-style adapter on top of the frozen Qwen3-0.6B backbone. The adapter is trained as a BD3LM-style block drafter: future blocks from the shared AR continuation artifact are masked and reconstructed. At inference time, the adapter is enabled only for block-diffusion drafting and disabled for autoregressive verification.

We train PEFT-BD for 10k steps using bf16 precision, SDPA attention, cosine learning-rate decay, learning rate $2 \times 10^{-4}$, warmup ratio 0.03, and effective global batch size 64. The block size is $D = 16$, the mask ratio is sampled from $[0.3, 1.0]$, and the prefix loss is the linear-prefix objective with $\gamma = 0.9$. The LoRA rank is 16, LoRA alpha is 32, and LoRA dropout is 0.0. LoRA modules are applied to the attention and MLP projection layers. The original AR backbone is frozen; only LoRA parameters and diffusion special-token embeddings are trained. We apply LoRA to all linear projection modules in the transformer blocks. Thus, the adapter covers both attention projections and MLP projections, while the original backbone weights remain frozen.

Qwen3-0.6B packed with PEFT-BD has 605.9M total parameters and 10.1M trainable parameters, corresponding to 1.666% trainable parameters. The final checkpoint reaches eval loss 1.3041, eval masked-token accuracy 0.6453, and eval target-token accuracy 0.4413.

### A.3 FastMTP training

FastMTP is trained from the official FastMTP-compatible path on the same frozen Qwen3-0.6B verifier, same shared AR-supervised continuations, and same held-out test questions. It trains only the MTP layers while freezing the base model and language modeling head.

We train FastMTP for 10k steps using bf16 precision, SDPA attention, cosine learning-rate decay, learning rate $5 \times 10^{-5}$, warmup ratio 0.05, weight decay 0.1, and effective global batch size 64. The configuration uses three speculative steps and one next-token prediction layer, with MTP loss weights $[0.51, 0.31, 0.18]$. Qwen3-0.6B enhanced with FastMTP has 613.9M total parameters and 17.8M trainable parameters, corresponding to 2.905% trainable parameters.

### A.4 SGLang evaluation

The primary throughput results use native SGLang serving on the same 1k held-out prompts with maximum generation length 256, temperature 0, bf16 dtype, tensor parallel size 1, and concurrency 1. We report end-to-end serving throughput and accepted-prefix length.

For PEFT-BD, SGLang uses the PEFT-BD speculative algorithm with block size 16, speculative steps 16, draft token width 17, Triton LoRA backend, and deterministic adapter switching: the adapter is enabled for block-diffusion drafting and disabled for autoregressive verification. Radix caching is disabled for correctness because PEFT-BD can encounter the same token prefix under different execution modes: adapter-off AR verification and adapter-on BD drafting. The resulting KV states are not interchangeable, so safe prefix reuse would require an adapter-aware and mode-aware cache.

Overlap scheduling and CUDA graphs are disabled in our current PEFT-BD integration because each speculative round uses a nonstandard sequence of forwards: an adapter-on scratch draft pass, restoration of scratch KV/cache state, and then an adapter-off verification pass with a different attention mask. SGLang’s optimized overlap and graph-capture paths assume a more stable forward structure, whereas PEFT-BD alternates LoRA state, masks, and temporary cache allocation within a single speculative round.

Although these optimizations would improve absolute throughput, they would not change the algorithmic bottleneck: PEFT-BD still performs a near-full-backbone adapter-enabled draft pass whose latency is comparable to verification.

For FastMTP, SGLang uses the official FastMTP/SGLang path through the EAGLE speculative algorithm, with speculative steps 3, draft token width 4, top-$k$ = 1, and CUDA graphs enabled.

| Method | Prompts | Throughput | Mean prefix | Exact audit | Peak VRAM |
| --- | --- | --- | --- | --- | --- |
| Greedy AR | 1000 | 30.729 | 1.000 | – | 1.344 GiB |
| FastMTP | 1000 | 12.015 | 0.653 | 1.00 | 2.508 GiB |
| PEFT-BD | 1000 | 17.237 | 3.085 | 1.00 | 1.559 GiB |

Table 2: Local HF diagnostic runs with max generation length 256. These results are included for verifier-loop diagnostics and exact greedy-output audits, not as optimized-serving throughput measurements.

### A.5 Profiling

The PEFT-BD profiling run uses 20 held-out prompts, maximum generation length 256, block size 16, one denoising step, and verification width 17. The adapter is enabled for drafting and disabled for verification.

Profiling shows that PEFT-BD performs the same number of draft and verification forward calls: 1,769 each. The mean draft forward latency is 50.285 ms, while the mean verification forward latency is 50.621 ms. Thus, the adapter-enabled draft pass costs approximately the same as the adapter-disabled verifier pass. This supports the main claim of the paper: PEFT-BD is parameter-efficient, but its drafter is not compute-efficient.

### A.6 HF Diagnostic Runs

Table 2 reports local HuggingFace diagnostic runs. These runs expose exact verifier-loop diagnostics and greedy-output audits, but are not used for optimized-serving throughput claims.

We do not include optimized SGLang greedy AR in Figure 1 because the 0.6B setting is a small-model regime where highly optimized AR decoding is faster than the speculative decoders we tested; on our repeated-run setup it reaches 431.36 ± 4.25 output tokens/s. We therefore use Figure 1 to isolate the relation between accepted-prefix length and draft cost among speculative methods, rather than to claim that speculation is beneficial at this model scale. The HF greedy AR result in Table 2 is included only as a local verifier-loop diagnostic.

### A.7 Repeated-run uncertainty and draft-cost oracle

Table 3 reports repeated native SGLang runs on the same held-out prompts with deterministic greedy settings. The resulting uncertainty reflects systems/runtime variance rather than data-sampling variance. PEFT-BD remains far below FastMTP across repeated runs despite having a longer accepted prefix. Optimized greedy AR is also included here for context: in this small-model regime, it is faster than both speculative methods, so we omit it from Figure 1 to keep the main comparison focused on accepted-prefix length versus draft cost among speculative methods.

We also compute a draft-cost oracle to separate the effect of draft execution cost from acceptance quality. Let $T_0$ be the measured PEFT-BD iteration time and let $\rho_d$ be the draft-side cost share. For a draft-cost reduction $r \in [0, 1]$, we estimate the new iteration time as $T(r) = T_0(1 - r\rho_d)$, while holding verification cost, scheduling overhead, and the observed acceptance distribution fixed. This is an optimistic estimate because it assumes draft-side cost can be reduced without lowering accepted-prefix length or adding new overhead. In our measurements, $T_0 = 0.0846$ s and the draft/verify cost shares are approximately 0.498/0.502.

The oracle analysis shows that reducing draft cost alone is not sufficient unless accepted-prefix length also increases substantially. Even if the draft-side full-backbone cost were eliminated entirely, PEFT-BD would reach only 67.865 tokens/s at the observed acceptance rate. Matching FastMTP would require about 8 accepted tokens per round, while matching optimized greedy AR would require 18.312 accepted tokens, exceeding the current block size $D = 16$.

| Method | n | Tok/s | Prefix | Latency (s) |
| --- | --- | --- | --- | --- |
| PEFT-BD | 3 | 34.045 ± 0.195 | 2.881 ± 0.000 | 7519.504 ± 43.027 |
| FastMTP | 3 | 188.011 ± 9.787 | 1.511 ± 0.000 | 1364.116 ± 71.935 |
| Greedy AR | 3 | 431.356 ± 4.249 | 1.000 ± 0.000 | 593.515 ± 5.859 |

Table 3: Repeated native SGLang runs. Values are mean ± standard deviation over repeated runs on the same held-out prompts.

| Draft reduction | Predicted tok/s | Need vs. FastMTP | Need vs. AR |
| --- | --- | --- | --- |
| 0% | 34.045 | 15.910 | 36.502 |
| 25% | 38.890 | 13.928 | 31.955 |
| 50% | 45.343 | 11.946 | 27.407 |
| 75% | 54.364 | 9.964 | 22.860 |
| 90% | 61.732 | 8.774 | 20.131 |
| 100% | 67.865 | 7.981 | 18.312 |

Table 4: Draft-cost oracle for PEFT-BD. Only the draft-side full-backbone cost is reduced; verifier cost, scheduling overhead, and acceptance are held fixed. The last two columns report the accepted-prefix length needed to match FastMTP and optimized greedy AR. The current block size is $D = 16$.
