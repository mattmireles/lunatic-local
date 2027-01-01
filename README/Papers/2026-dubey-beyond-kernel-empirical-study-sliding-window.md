# Beyond the Kernel: An Empirical Study of Sliding-Window Attention Defects in LLM Inference Engines

> **Paper metadata**
>
> - **Authors:** Adarsh Dubey
> - **Published:** 2026-12-30
> - **Venue:** arXiv (no publication venue in its registry records)
> - **Identifier:** `arXiv:2612.49167v1`
> - **Source URL:** https://arxiv.org/abs/2612.49167v1
> - **Edition:** arxiv:2612.49167v1
> - **Ingest source:** `README/Papers/pdfs/2026-dubey-beyond-kernel-empirical-study-sliding-window.pdf`
> - **PDF SHA-256:** `0a6d89221ac6a4dc974f795bf6d75e46e0b14b1655827943358ef0ca7cab8a3f`
> - **HTML SHA-256:** `5a8646d6fa14da9c323a5fc994c07eceae96ada434a244c887478e6c8a489529`
> - **Evidence Digest:** `f42080221dbbd78ac8ea2e8e65e017b917dd80820a738e41ab24256490e67ce2`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [Ekka: Automated Diagnosis of Silent Errors in LLM Inference](./2026-gu-ekka-automated-diagnosis-silent-errors-llm.md) — cited in references (arXiv:2606.04594)
- **Papers:** [A First Look at Bugs in LLM Inference Engines](./2026-liu-first-look-bugs-llm-inference-engines.md) — cited in references (arXiv:2506.09713)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract.

Sliding-window attention and attention sinks have become standard in open-weight language models, and every major inference engine has had to retrofit them into its kernels, key–value caches and speculative decoding paths. We report what is, to our knowledge, the first empirical study of the defects this has produced. From 3,171 GitHub issues and pull requests across seven inference stacks (vLLM, SGLang, Hugging Face Transformers, FlashInfer, FlashAttention, TensorRT-LLM and llama.cpp) we identify 636 verified defects; an author-labelled sample puts the precision of this set at 98%, and our estimates suggest it is a lower bound. Only 9% of the defects live in attention kernels. Most are in key–value cache management (45%) and in the glue code that connects backends to the rest of the engine (27%). About two in five (39%) are silent, meaning the engine keeps running and produces plausible but wrong output, and silence is far from evenly spread. Window convention errors are silent 77% of the time and attention-sink errors 74%, compared with 20% for cache-management defects, which usually crash. A source-level audit of five stacks shows why the convention class exists at all: the same configuration value means $W$ keys in one library and $W{-}1$ keys back in another, so each engine converts it by hand. We use a differential test to confirm one such defect in SGLang, where the Triton backend attends one key fewer during decoding than during prefill. Two earlier fixes for it had been abandoned, because its effect falls below numerical noise for the large windows of today’s popular models; we find evidence that it is measurable for gpt-oss and contribute a verified fix upstream.

## 1. Introduction

A transformer with sliding-window attention restricts each token to the most recent $W$ keys instead of the whole sequence. The idea dates back to Longformer (Beltagy et al., 2020), but it moved into the mainstream only recently. Mistral 7B uses a window of 4,096 tokens on every layer (Jiang et al., 2023); Gemma 2 alternates local and global layers (Gemma Team, 2024), and Gemma 3 uses five local layers for each global one (Gemma Team, 2025); gpt-oss combines 128-token windows with learned attention sinks (OpenAI, 2025). For an inference engine this is not a single feature. The window has to be honoured by every attention kernel, by the code that decides which keys a request may still need, by the memory manager that frees keys once they fall out of the window, and by speculative decoding, which runs a second model alongside the first.

The attention kernel is the part of this stack that has received the most attention from researchers. FlashAttention and its successors (Dao et al., 2022; Dao, 2024; Shah et al., 2024), FlexAttention (Dong et al., 2024) and FlashMask (Wang and others, 2025) all support sliding windows, and their masking logic is carefully tested. We wanted to know whether that is where sliding-window defects actually occur, how they show themselves, and which of them escape notice.

To find out, we collected 3,171 issues and pull requests that mention sliding windows or attention sinks in seven inference stacks, filtered them in two stages, and arrived at 636 verified defects. We classified each by root cause, symptom and the layer of the code it lives in, and validated the labels against a sample the author labelled by hand. We also read the window-handling code of five stacks at fixed commits, and built a differential testing harness that compares each engine backend against a reference implementation token by token.

This paper makes four contributions:

- •

A dataset of 636 sliding-window and attention-sink defects, with a codebook and labels validated against an author-labelled sample (Section 3).

- •

An analysis of where these defects live, what goes wrong and which defects are silent (Section 4). Kernels account for only 9%; silent defects cluster in the semantic classes that crash-oriented testing cannot see.

- •

A source-level audit of window conventions across five stacks, which explains why off-by-one errors keep appearing (Section 5).

- •

A differential testing harness that confirmed a silent defect in SGLang, together with an analysis of why it survived and a verified fix contributed upstream (Section 6).

## 2. Background

##### Windows and conventions.

In a causal sliding window of size $W$, the query at position $i$ attends to keys in a range that ends at $i$. Hugging Face Transformers, which most model releases treat as the reference, defines that range as $(i-W,i]$, so a window of $W$ covers exactly $W$ keys including the query. FlashAttention (Dao, 2024) and FlashInfer parametrise the window differently: they take a left extent $L$ and attend to $[i-L,i]$, which is $L+1$ keys. To reproduce a model’s window, a caller must pass $L=W-1$. Nothing is wrong with either choice, but the two coexist inside every engine that supports more than one backend.

##### Alignment.

When a request already has keys in its cache, the new queries do not start at position zero. Kernels therefore align queries to the end of the key sequence: a query’s absolute position is its index in the batch plus the number of keys minus the number of queries. Prefill with a cached prefix, chunked prefill and decoding each compute this offset in slightly different code.

##### Sinks.

StreamingLLM (Xiao et al., 2024) observed that a large share of attention goes to the first few tokens and proposed keeping those tokens alongside the window. gpt-oss (OpenAI, 2025) instead learns a per-head sink logit that is added to the softmax denominator. Both are called attention sinks; they are different mechanisms and interact with the window differently.

##### Caches.

Keys that fall out of every query’s window can be freed. Engines that serve hybrid models keep separate pools for local and global layers and must reconcile them when a request is preempted, offloaded or matched against a cached prefix (vLLM Project, 2026; Kwon et al., 2023; Zheng et al., 2024).

## 3. Methodology

### 3.1. Collection

We used the GitHub search API to query seven repositories: vLLM, SGLang, Hugging Face Transformers, FlashInfer, FlashAttention, TensorRT-LLM and llama.cpp. A first attempt that searched issue bodies for terms such as _sliding window_ hit the API’s limit of 1,000 results per query and was dominated by bug reports that merely pasted a model configuration. We therefore searched titles for nine window and sink terms in each repository, and searched bodies only within issues labelled as bugs. This produced 3,171 unique issues and pull requests.

### 3.2. Screening and labelling

We kept items whose title names windows or sinks and that carry a bug label or a defect word in the title, which left 831 candidates. Each candidate was then labelled twice, independently, using a codebook (Table 1) and LLM assistance. The two passes agreed well (Cohen’s $\kappa$ (Cohen, 1960) 0.85 on relevance and 0.87–0.94 on the other fields), but when we read the items they agreed on, we found that both were lenient in the same way. Both accepted refactors and performance work on correct code as defects. A FlashInfer pull request that tightened a loop bound for windowed prefill, a pure speed-up with unchanged output, was marked relevant by both, and so were 75 other items that the strict stage later rejected. High agreement does not help when both raters share a bias, so we used this stage only as a screen. The 730 items that either pass marked relevant went through a second, strict verification that accepts an item only if its text describes behaviour that was wrong and attributes it to window or sink handling. This produced 636 verified defects.

Table 1. Codebook used to label each defect.

| **Root cause** |                                                                               |
| -------------- | ----------------------------------------------------------------------------- |
| CONV           | window convention: off-by-one, inclusive vs. exclusive bound, $W$ vs. $W{-}1$ |
| ALIGN          | query/key position alignment (prefixes, chunking, decoding)                   |
| CACHE          | KV-cache management for windowed layers                                       |
| SINK           | attention-sink handling (learned logits or kept tokens)                       |
| LAYER          | which layers are windowed; window value plumbing                              |
| SPEC           | speculative decoding with windows                                             |
| UNSUP          | window silently ignored or unsupported combination not rejected               |
| OTHER          | everything else                                                               |
| **Symptom**    | SILENT, CRASH, MEM, PERF, UNCLEAR                                             |
| **Layer**      | kernel, backend glue, model code, cache manager, configuration                |

### 3.3. Validation and recall

The author labelled a stratified random sample of 60 items by hand: 50 that the strict stage accepted and 10 that it rejected. Agreement on whether an item is a defect was 91.7% ($\kappa=0.66$). Of the 50 accepted items, the author agreed that 49 were defects, a precision of 98% (95% Wilson interval (Wilson, 1927) 90–100%). The strict stage is conservative: the author judged 4 of the 10 rejected items to be defects, which suggests roughly 38 further defects (16–65) among the 94 rejections. On the 49 items both labelled as defects, root cause agreed 91.8% ($\kappa=0.87$) and symptom 93.9% ($\kappa=0.92$).

To estimate what the title-based collection misses, we labelled two random samples of 60: one from the 956 window-titled items the screen excluded, and one from the 1,384 items that matched only in their body. They contained 2 and 5 defects respectively, which extrapolates to about 147 missed defects (59–359) and a pipeline recall of about 81% (64–92%). All counts in this paper should therefore be read as lower bounds.

## 4. Results

### 4.1. Where do the defects live?

Table 2 breaks the defects down by the part of the code that had to change. Attention kernels, the part of the stack most often studied and verified, account for only 57 of 636 defects. Most defects are in the key–value cache manager, which decides what to keep, free, offload and reuse, and in the glue code that translates an engine’s metadata into the arguments a kernel expects.

Table 2. Defects by the layer of code that was changed.

| Layer             | Defects | Share | Silent    |
| ----------------- | ------- | ----- | --------- |
| KV-cache manager  | 285     | 44.8% | 53 (19%)  |
| Backend glue      | 170     | 26.7% | 90 (53%)  |
| Model code        | 83      | 13.1% | 53 (64%)  |
| Attention kernel  | 57      | 9.0%  | 45 (79%)  |
| Configuration/CLI | 41      | 6.4%  | 7 (17%)   |
| Total             | 636     |       | 248 (39%) |

The silent column already hints at a pattern. Kernel defects are rare, but four in five of them are silent: a kernel that computes the wrong function rarely crashes. Cache-manager defects are common and mostly loud, because a wrong index or a premature free tends to end in an exception or an out-of-memory error.

### 4.2. What goes wrong?

Key–value cache management is the most common root cause, at 275 defects (43.2%, 95% CI 39.4–47.1%). It is followed by layer selection and window plumbing (73, 11.5%), speculative decoding (61, 9.6%), unsupported combinations that are silently accepted (59, 9.3%), sink handling (50, 7.9%), other causes (49, 7.7%), alignment (35, 5.5%) and window conventions (34, 5.3%). Across all defects, 39.0% are silent, 31.6% crash, 11.3% affect memory, 9.3% affect only performance, and 8.8% cannot be classified from the text.

### 4.3. Which defects are silent?

Figure 1 shows the share of silent defects within each root cause. The ordering is almost the reverse of the frequency ordering above. Window-convention defects are the second-least common cause but the most often silent (26 of 34, 76.5%); sink defects follow at 74.0%, alignment at 65.7% and unsupported combinations at 61.0%. Cache-management defects, the most common cause, are silent only 20.4% of the time.

$0$

$10$

$20$

$30$

$40$

$50$

$60$

$70$

$80$

$90$

$100$

CACHE

SPEC

LAYER

OTHER

UNSUP

ALIGN

SINK

CONV

$20.4$

$32.8$

$32.9$

$53.1$

$61$

$65.7$

$74$

$76.5$

Silent share (%)

Figure 1. Share of silent defects within each root cause. The semantic classes at the top are uncommon but mostly silent; the common cache-management class mostly crashes.

We consider this the most important result of the study. The defects that testing finds easily are the ones that crash, and those are mostly cache-management defects. The defects that testing does not find are semantic: the engine computes a slightly different function from the one the model defines. No exception is raised, the output still reads well, and an end-to-end accuracy benchmark on a production model may not move at all.

### 4.4. Recurrence and time

Eighty defects (12.6%) are explicitly regressions or second fixes of an earlier problem. Of the 476 defects that are closed, the median was open for three days (75th percentile 21, 90th percentile 65). The study is dominated by recent activity: 541 of the 636 defects were reported in 2026, against 67 in 2025, 25 in 2024 and 3 in 2023, which tracks the spread of hybrid local/global models through the engines. By repository, SGLang accounts for 277 defects, vLLM for 219, Transformers for 63, llama.cpp for 26, TensorRT-LLM for 25, FlashInfer for 21 and FlashAttention for 5. These counts reflect each project’s habits as much as its code: SGLang and vLLM tend to file many small fix pull requests, which makes their defects easy to find.

## 5. Auditing window conventions

The frequency of convention defects made us ask how the five stacks actually interpret a window. We read the relevant source at fixed commits (FlashAttention 928cdea, FlashInfer 7a651a1, vLLM 77e128b, SGLang 2732383 and Transformers f49b28c) and traced the configured window $W$ from the model configuration to the comparison inside each kernel.

Table 3. What a configured window of $W$ becomes in each component.

| Component                      | Keys attended                                                                          |
| ------------------------------ | -------------------------------------------------------------------------------------- |
| Transformers (causal mask)     | $W$, including the query (reference)                                                   |
| FlashAttention 2/3, FlashInfer | $L+1$ for a left extent $L$; callers must pass $W{-}1$                                 |
| vLLM, all main backends        | $W$                                                                                    |
| SGLang FlashInfer, FA3, torch  | $W$                                                                                    |
| SGLang Triton (decode)         | $W{-}1$ (defect, Section 6)                                                            |
| SGLang aiter unified attention | $W{-}1$ by arithmetic (unverified)                                                     |
| Transformers (bidirectional)   | $W$ per side; consistent with the flash path only through a $+1$ workaround in Gemma 3 |

Table 3 summarises what we found. vLLM converts the window consistently in every main backend. SGLang converts it correctly in most of its backends and incorrectly in two, and the two errors are versions of the same mistake: a value that has already been converted is treated as if it had not been, so each backend ends up one key short. Transformers itself uses two meanings for the same integer, $W$ keys for causal masks and $W$ keys per side for bidirectional ones, and Gemma 3 adds one to its window to make its FlashAttention path agree with its other paths. A defect in FlashInfer’s split-KV planner that the code suggested for non-causal windows did not reproduce: 64 configurations matched an FP32 reference within bfloat16 noise. We report it as a negative result.

## 6. Case study: a defect below the noise floor

### 6.1. Differential testing

Our harness asks each backend of an engine to generate greedily from prompts longer than the window, recording the log-probability of every generated token. Transformers then re-scores the same token sequence in a single FP32 pass. A correct backend differs from the reference by numerical noise at every position. A backend that attends the wrong set of keys differs more, and only at positions where the window matters. Small random-weight models with a window of 16 make a single missing key easy to see: one key out of sixteen is a large change.

### 6.2. The defect

SGLang’s Triton backend computes the right window during prefill but keeps one key too few during decoding. Its models pass the window as a left extent ($W-1$); the FlashInfer backend converts it back to a key count by adding one, while the Triton decode path takes the minimum of the sequence length and the left extent, and the sequence length already includes the current token. Our first check compared Triton against a reference whose window was one key shorter. Its decode error fell from 0.049 to 0.011, closer but still well above the noise floor. The shorter reference also shortens the window during prefill, which Triton gets right, so we built a custom mask that uses the correct window for prompt positions and the shorter one for generated positions. Table 4 shows the result. Triton matches the mixed reference at exactly the noise level the correct backends reach against the correct window, and a control with a window longer than the sequence makes all three backends agree.

Table 4. Mean absolute log-probability difference against Transformers (FP32), random-weight Gemma 3 with $W=16$, bfloat16, A100.

| Reference                        | Triton     | FlashInfer | torch  |
| -------------------------------- | ---------- | ---------- | ------ |
| correct window $W$               | 0.0498     | 0.0036     | 0.0036 |
| prompt $W$, generated $W{-}1$    | **0.0037** | 0.0552     | 0.0557 |
| control, $W=4096$                | 0.0035     | 0.0035     | 0.0035 |
| correct window $W$, with our fix | **0.0035** | 0.0036     | 0.0036 |

### 6.3. Why it survived

The defect was not unknown. Two earlier pull requests addressed it. One was closed automatically as a stale draft; the other was closed after reviewers measured a 1.2–1.9% slowdown in local decoding. Our measurements explain why that trade-off looked reasonable. On Gemma 3 1B, whose window is 512, the Triton and FlashInfer backends produce identical greedy outputs and identical error against the reference. The missing key is always the oldest one in the window, and attention to distant keys is small: the measured attention weight in a trained model decays roughly as a power of distance (Dubey, 2026), so the weight at distance 512 is about 25 times smaller than at distance 16. Scaled accordingly, the gap we see at $W=16$ shrinks to about 0.002 at $W=512$, an order of magnitude below the bfloat16 noise of 0.012. An accuracy benchmark would not have caught it.

The picture changes for smaller windows. gpt-oss-20b uses $W=128$, and on our hardware the Triton backend is SGLang’s only backend that supports its sinks. Before the fix, Triton’s decoding is closer to a reference with a one-key-shorter window (0.0279) than to the correct reference (0.0330); after the fix the ordering reverses (0.0248 against 0.0225), and the error against the correct reference drops by about 32%. We used only four prompts and this setup is noisy, so we treat the magnitude as indicative, but the reversal itself is consistent.

### 6.4. Fix

Our fix reads one more key on the decode paths only, where the sequence length already counts the query, and enlarges the corresponding CUDA-graph buffer. A regression test built on the small model fails on SGLang 1.0.1 and passes with the fix, and the Gemma 3 1B outputs are unchanged. The fix is under review upstream as SGLang pull request #61442.

## 7. Discussion

##### Test with small windows.

The SGLang defect is invisible at $W=512$ and obvious at $W=16$. End-to-end accuracy tests on production models are the wrong instrument for window semantics; differential tests on small windows are cheap and decisive. The existing Triton sliding-window test in SGLang measures MMLU on a model with $W=1024$, which is exactly the regime in which this defect cannot be seen.

##### One definition of a window.

The convention class exists because the same number means different things in different libraries. A single conversion helper, or a configuration field that states its convention explicitly, would remove it. Model releases could help by stating in their documentation whether the window counts the current token.

##### Reject loudly.

Unsupported combinations that are silently accepted are silent 61% of the time. A backend that cannot honour a window or a sink should refuse to run rather than fall back to full attention.

##### Kernels are only part of the problem.

Verified kernels matter, but in our data they account for less than a tenth of the defects. Most of the rest is in code that decides which keys a kernel sees, and that code is rarely tested against a reference at all.

## 8. Threats to validity

Labels were produced with LLM assistance. We mitigated this with a two-stage design, by reporting agreement, and by validating against a hand-labelled sample, but a sample of 60 leaves wide intervals on some estimates. Collection is title-based and misses an estimated 19% of defects. An issue and the pull request that fixes it can both appear in the dataset. The time distribution is heavily weighted towards 2026, so trends reflect a period of rapid change. The audit is a static reading of code at fixed commits, and our gpt-oss measurement uses a small sample.

## 9. Related work

Empirical studies of deep learning software have catalogued bugs in frameworks and applications (Islam et al., 2019; Humbatova et al., 2020; Jia et al., 2021), and recent work has turned to LLM inference engines in general (Liu et al., 2026) and to diagnosing their silent errors (Gu et al., 2026). Our study is narrower. Because it follows one feature across seven stacks, it can explain a pattern that broader studies do not isolate. On the kernel side, FlashAttention (Dao et al., 2022; Dao, 2024; Shah et al., 2024), FlexAttention (Dong et al., 2024), FlashMask (Wang and others, 2025) and SWFA (Dubey, 2026) provide efficient masked attention; our results suggest that the hard part of sliding-window support lies elsewhere. Hybrid key–value cache management for local and global layers is treated in engine documentation (vLLM Project, 2026) and in serving systems (Kwon et al., 2023; Zheng et al., 2024).

## 10. Conclusion

Most of the sliding-window defects we found are not in attention kernels. Across seven inference stacks we identified 636 verified defects, most of them in cache management and glue code, and 39% of them silent. The silent ones cluster in semantic classes that crash-oriented testing does not reach, and at least one of them persisted precisely because it was too small to see on the models people test with. Differential testing on deliberately small windows finds such defects quickly. We will release the dataset, codebook, audit notes and harness to make that easy.

###### Acknowledgements.

Large language model tools assisted with the first labelling pass and the strict verification stage (Section 3), with writing analysis and testing code, and with editing this manuscript. The author designed the study, validated the labels against a hand-labelled sample, ran and checked every experiment, reviewed all text, and takes full responsibility for the content of this paper.

## References

- Beltagy et al. (2020) I. Beltagy, M. E. Peters, and A. Cohan Longformer: the long-document transformer. arXiv preprint arXiv:2004.05150.
- Cohen (1960) J. Cohen A coefficient of agreement for nominal scales. Educational and Psychological Measurement 20 (1), pp. 37–46.
- Dao et al. (2022) T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré FlashAttention: fast and memory-efficient exact attention with IO-awareness. In Advances in Neural Information Processing Systems (NeurIPS),
- Dao (2024) T. Dao FlashAttention-2: faster attention with better parallelism and work partitioning. In International Conference on Learning Representations (ICLR),
- Dong et al. (2024) J. Dong, B. Feng, D. Guessous, Y. Liang, and H. He Flex attention: a programming model for generating optimized attention kernels. arXiv preprint arXiv:2412.05496.
- Dubey (2026) A. Dubey SWFA: exact tile classification and window selection for sliding-window attention. Note: Preprint, 2026. Code: `https://github.com/adubey-ai/swfa`
- Gemma Team (2024) Gemma Team Gemma 2: improving open language models at a practical size. arXiv preprint arXiv:2408.00118.
- Gemma Team (2025) Gemma Team Gemma 3 technical report. arXiv preprint arXiv:2503.19786.
- Gu et al. (2026) Y. Gu, Z. Zhang, S. Zhu, X. Fu, J. Wu, Y. Wang, and B. Kasikci Ekka: automated diagnosis of silent errors in LLM inference. arXiv preprint arXiv:2606.04594.
- Humbatova et al. (2020) N. Humbatova, G. Jahangirova, G. Bavota, V. Riccio, A. Stocco, and P. Tonella Taxonomy of real faults in deep learning systems. In Proceedings of the ACM/IEEE 42nd International Conference on Software Engineering (ICSE),
- Islam et al. (2019) M. J. Islam, G. Nguyen, R. Pan, and H. Rajan A comprehensive study on deep learning bug characteristics. In Proceedings of the 27th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering (ESEC/FSE),
- Jia et al. (2021) L. Jia, H. Zhong, X. Wang, L. Huang, and X. Lu The symptoms, causes, and repairs of bugs inside a deep learning library. Journal of Systems and Software 177.
- Jiang et al. (2023) A. Q. Jiang, A. Sablayrolles, A. Mensch, C. Bamford, D. S. Chaplot, D. de las Casas, F. Bressand, G. Lengyel, G. Lample, L. Saulnier, et al. Mistral 7B. arXiv preprint arXiv:2310.06825.
- Kwon et al. (2023) W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica Efficient memory management for large language model serving with PagedAttention. In Proceedings of the 29th Symposium on Operating Systems Principles (SOSP),
- Liu et al. (2026) M. Liu, S. Zhong, W. Bi, Y. Zhang, Z. Chen, Z. Chen, X. Liu, and Y. Ma A first look at bugs in LLM inference engines. ACM Transactions on Software Engineering and Methodology. Note: arXiv:2506.09713 External Links:
- OpenAI (2025) OpenAI Gpt-oss-120b & gpt-oss-20b model card. arXiv preprint arXiv:2508.10925.
- Shah et al. (2024) J. Shah, G. Bikshandi, Y. Zhang, V. Thakkar, P. Ramani, and T. Dao FlashAttention-3: fast and accurate attention with asynchrony and low-precision. In Advances in Neural Information Processing Systems (NeurIPS),
- vLLM Project (2026) vLLM Project Hybrid KV cache manager. Note: `https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/`
- Wang et al. (2025) G. Wang et al. FlashMask: efficient and rich mask extension of FlashAttention. In International Conference on Learning Representations (ICLR),
- Wilson (1927) E. B. Wilson Probable inference, the law of succession, and statistical inference. Journal of the American Statistical Association 22 (158), pp. 209–212.
- Xiao et al. (2024) G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis Efficient streaming language models with attention sinks. In International Conference on Learning Representations (ICLR),
- Zheng et al. (2024) L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng SGLang: efficient execution of structured language model programs. In Advances in Neural Information Processing Systems (NeurIPS),
