# Cross-Family Speculative Decoding for Polish Language Models on Apple Silicon: An Empirical Evaluation of Bielik 11B with UAG-Extended MLX-LM

> **Paper metadata**
>
> - **Authors:** Krzysztof Fonał
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-03-22; revision 2026-04-21
> - **Identifier:** arXiv:2604.16368v2
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2604.16368v2)
> - **Ingest source:** `README/Papers/pdfs/cross-family-speculative-decoding-for-polish-language-models-on-apple-silicon-an-empirical-evaluatio.pdf` ([PDF](https://arxiv.org/pdf/2604.16368v2))
> - **Source SHA-256:** `1985261ce7910968a830f3a297d07e4bbfc8369d91b3943233921fb93a3469a0`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — C · How does verification cost change with the row count and commit path?
- [Towards Green Text Generation: Memory-Based Speculative Decoding](./towards-green-text-generation-memory-based-speculative-decoding.md) — Compare drafting and verification time separately on Apple Silicon.
- **Papers:** [Recurrent Drafter for Fast Speculative Decoding in Large Language Models](./recurrent-drafter-for-fast-speculative-decoding-in-large-language-models.md) — cited in references (arXiv:2403.09919)
- **Papers:** [Decoding Speculative Decoding](./decoding-speculative-decoding.md) — cited in references (arXiv:2402.01528)

---

# Cross-Family Speculative Decoding for Polish Language Models on Apple Silicon: An Empirical Evaluation of Bielik 11B with UAG-Extended MLX-LM 

Krzysztof Fonał

Wrocław University of Science and Technology, Poland

krzysztof.fonal@pwr.edu.pl

April 22, 2026

## Abstract

Speculative decoding accelerates large language model inference by using a smaller _draft_ model to propose _k_ candidate tokens that a larger _target_ model verifies in a single forward pass, amortising the cost of weight loading across multiple candidate positions. While effective for same-tokenizer model pairs on high-bandwidth GPU hardware, its applicability to cross-family pairs with mismatched tokenizers, to morphologically rich inflected languages, and to consumer-grade unified memory architectures remains underexplored. In this work, we extend the MLX-LM inference framework with Universal Assisted Generation (UAG), enabling cross-tokenizer speculative decoding on Apple Silicon. We evaluate Bielik 11B-Instruct — a Polish language model based on the Mistral architecture — as the target model, paired with three draft models from distinct model families: Bielik 1.5B (Qwen2.5-based with a custom Polish tokenizer), Qwen2.5-1.5B, and Llama 3.2-1B. Experiments are conducted across three Polish-language datasets (Polish Wikipedia, pl_alpaca, and synthetically generated short questions) with draft lengths _k ∈{_ 2 _,_ 4 _}_ , plus a targeted confirmatory experiment at _k_ = 6. We evaluate both naive and context-aware token translation strategies for cross-tokenizer alignment. Our results reveal that: (1) context-aware translation consistently improves token acceptance rates over both naive and no-translation conditions across all drafter–dataset combinations; (2) the Polish-specialised Bielik 1.5B drafter, despite targeting the same language as the verifier, achieves lower acceptance rates than the general-purpose Qwen2.5-1.5B and Llama 3.2-1B drafters; (3) speculative decoding throughput on Apple Silicon is strongly content-dependent, achieving up to 1.7 _×_ speedup for structured or repetitive text while failing to outperform autoregressive decoding for varied instruction-following content; and (4) verification cost on unified memory hardware does not amortise across _k_ positions as theory predicts, because both draft and target model inference are memory-bandwidth bound, making _k_ sequential draft passes prohibitively expensive relative to the benefit gained from batched verification. We propose a hardware-aware parametric speedup formula grounded in these observations and characterise the conditions under which cross-family speculative decoding can benefit inflected-language generation on Apple Silicon. To our knowledge, this is the first systematic evaluation of cross-family speculative decoding for Polish language models and the first empirical study of UAG-based speculative decoding on Apple Silicon’s unified memory architecture. 

**Keywords:** speculative decoding, cross-tokenizer translation, Polish language models, Apple Silicon, unified memory, MLX

## 1 Introduction

The public release of ChatGPT (OpenAI 2022) in late 2022 marked a turning point in the practical accessibility of large language model (LLM) capabilities, catalysing rapid adoption across scientific, professional, and consumer domains. Beyond static question answering, LLMs increasingly underpin autonomous _agentic_ systems that operate in extended iterative loops (Wang et al. 2024): coding assistants such as Cursor<sup>1</sup> and GitHub Copilot (M. Chen et al. 2021) accelerate software development by generating, editing, and testing code in tightly integrated feedback cycles, while general-purpose personal agents interact directly with file systems, messaging platforms, and external services to complete multi-step tasks on behalf of users. The privacy implications of this expanding scope are acute. OpenClaw (OpenClaw Contributors 2024) — an open-source personal AI assistant that has accumulated over 300,000 GitHub stars — exemplifies the concern: the platform assists users with personal tasks by drawing local files, emails, and other private data into the model’s context, using messaging applications such as WhatsApp, Telegram, and iMessage as a convenient conversational interface. When backed by a cloud-hosted language model, every document, email thread, and personal file that enters the context window is transmitted to a third-party server. For individual users, journalists, legal professionals, and enterprises handling confidential information, this represents an unacceptable exposure. Privacy is not the only pressure, however. As LLM usage grows, so do API costs, and the dominant cloud providers currently operate their flagship models at a loss — a pricing structure that analysts expect to be corrected over time as competitive pressures ease. Organisations that build workflows around cloud-hosted inference therefore carry an implicit cost and availability risk tied to the pricing decisions of a handful of vendors. Together, these two concerns — data sovereignty and long-term cost predictability — are primary drivers of growing interest in _locally deployed_ LLMs, where all inference runs on the user’s own hardware, no data leaves the device, and the marginal cost of each query is bounded by the user’s own electricity bill.

> 1 `https://www.cursor.com`

Apple Silicon hardware has emerged as a compelling and cost-accessible platform for local LLM inference. The M-series system-on-chip designs integrate CPU, GPU, and Neural Engine on a single die with a shared unified memory pool, eliminating the PCIe data transfer bottleneck of discrete GPU systems. From a cost and power perspective, a 14-inch MacBook Pro equipped with the M2 Pro (10 CPU cores, 16 GPU cores, 32 GB unified memory, 200 GB/s memory bandwidth) retails for approximately one tenth the cost of a complete single-GPU NVIDIA A100 server node — the card alone exceeds $10,000, with chassis, cooling, and power infrastructure adding substantially to the total — while consuming an order of magnitude less power under inference load: the A100 PCIe card alone carries a 300 W thermal design rating (NVIDIA 2020), against approximately 30 W for the M2 Pro MacBook Pro system (Apple Inc. 2023), before accounting for additional server cooling overhead. The MLX framework (Apple Machine Learning Research 2023) and its LLM-specific extension MLX-LM (Apple Machine Learning Research 2024) provide a mature inference stack for these devices, making Apple Silicon a practically accessible deployment target for researchers and developers running models locally. 

Achieving practical inference speeds on consumer hardware is an active area of systems research, spanning model compression, kernel optimisation, batching strategies, and architectural changes to the decoding loop itself. Among the earliest techniques to achieve widespread adoption, _quantization_ (Dettmers et al. 2022) reduces the numerical precision of model weights from 32- or 16-bit floating point to 8- or 4-bit integers, compressing model size two- to four-fold with modest quality degradation, and is now standard practice for consumer deployment. A complementary line of work targets the sequential bottleneck of autoregressive generation: _speculative decoding_ (Leviathan et al. 2023; C. Chen et al. 2023) uses a smaller, faster _draft_ model to propose _k_ candidate tokens that a larger _target_ model verifies in a single forward pass, without altering the output distribution. The central assumption is that on memory-bandwidth-bound hardware, verifying _k_ candidates costs approximately the same as generating a single token autoregressively, since the dominant cost — loading model weights from memory — is incurred once regardless of the number of candidates (Yan et al. 2025). When draft proposals are accurate, this yields near- _k×_ throughput improvement at no loss in generation quality. 

Most existing speculative decoding work, however, assumes draft and target models share the same tokenizer — a constraint that restricts draft model selection to the same model family. For widely spoken languages supported by large research communities, this is rarely a barrier: major families such as Llama (Meta AI 2024) and Qwen (Qwen Team 2024) each span parameter scales from 1B to 70B+ with a shared tokenizer. For under-resourced languages, the situation is more constrained. Polish, like other morphologically rich Slavic languages, requires LLMs specifically adapted to its inflectional morphology, and the ecosystem of Polish-language models is currently dominated by the Bielik family (The Bielik LLM Team 2025a). Crucially, the Bielik family is not tokenizer-homogeneous: Bielik 11B v3, the primary large Polish model, is based on the Mistral architecture with a Mistral-derived tokenizer ( _∼_ 32K vocabulary entries), while Bielik 1.5B v3 is adapted from Qwen2.5 and uses the APT4 morphological tokenizer — a custom vocabulary designed for Polish orthography and inflectional morphology. Despite belonging to the same Polish LLM family, the two models are tokenizer-incompatible, ruling out standard same-tokenizer speculative decoding. 

Universal Assisted Generation (UAG) (Intel Labs and HuggingFace 2024) addresses this limitation by introducing string-level token translation between vocabularies, enabling cross-family draft–target pairs in which the draft and target tokenizers may differ arbitrarily. A context-aware refinement improves alignment by using surrounding token context to resolve tokenisation ambiguities at vocabulary boundaries. While UAG has since been extended with a Token-Level Intersection approach (Mamou et al. 2024) and integrated into the HuggingFace Transformers library, neither variant has been ported to Apple’s MLX framework, leaving Apple Silicon users without access to cross-tokenizer speculative decoding. 

Two gaps therefore remain unaddressed in the literature. First, UAG-based cross-tokenizer speculative decoding is unavailable in MLX-LM, preventing practitioners on Apple Silicon from exploiting cross-family draft models. Second, no systematic empirical study of speculative decoding exists for Polish language models, nor for unified memory hardware under realistic inference conditions. In particular, it is unknown whether the bandwidth-bound cost model that underpins speculative decoding’s theoretical advantage holds on Apple Silicon’s unified memory architecture, where both draft and target model inference compete for the same memory bus. This paper addresses both gaps. We extend MLX-LM with full UAG support and conduct the first systematic evaluation of cross-family speculative decoding for Polish language models on Apple Silicon, characterising when and why the approach succeeds or fails. 

We make the following contributions: 

1. We implement UAG in MLX-LM, including both naive token translation and a context-aware strategy that uses a configurable token-prefix window to resolve vocabulary boundary ambiguities, enabling cross-family speculative decoding for any model pair supported by the framework. 

2. We conduct the first systematic evaluation of Bielik 11B-Instruct as a speculative decoding target with three cross-family draft models — Bielik 1.5B, Qwen2.5-1.5B, and Llama 3.2-1B — across three Polish-language datasets, finding that general-purpose drafters unexpectedly outperform the Polish-specialised drafter due to tokenizer incompatibility introduced by the APT4 morphological vocabulary. 

3. We demonstrate empirically that verification cost on unified memory hardware does not amortise across _k_ positions as standard theory predicts, and derive a hardware-aware parametric speedup formula that accurately captures our observed break-even thresholds and predicts performance on higher-bandwidth Apple Silicon hardware.

4. We characterise the content-type conditions and draft length constraints under which cross-family speculative decoding achieves practical speedups on Apple Silicon, providing actionable deployment guidelines for practitioners working with inflected-language models on consumer hardware. 

The remainder of this paper is organised as follows. Section 2 surveys related work on speculative decoding, cross-tokenizer methods, Polish language models, and Apple Silicon inference. Section 3 describes our UAG integration into MLX-LM and the token translation strategies employed. Section 4 details the experimental setup, including models, datasets, hardware, and evaluation metrics. Section 5 presents the experimental results. Section 6 provides an in-depth analysis of the performance characteristics observed on unified memory hardware. Section 7 concludes with practical recommendations and directions for future work. 

## 2 Related Work

### 2.1 Speculative Decoding

An early precursor to speculative decoding is blockwise parallel decoding (Stern et al. 2018), which proposed attaching multiple prediction heads to the target model to predict several future tokens simultaneously, accepting the longest correct prefix. Speculative decoding in its modern form was independently proposed by Leviathan et al. (Leviathan et al. 2023) and Chen et al. (C. Chen et al. 2023), who demonstrated that a separate, smaller draft model can propose candidate tokens for verification by a larger target model without altering the target’s output distribution. The key insight is that verifying _k_ candidate tokens in a single forward pass is substantially cheaper than generating them autoregressively when inference is memory-bandwidth-bound, as the model weights need to be loaded from memory only once regardless of the number of candidates. A comprehensive analysis of speculative decoding’s practical performance characteristics is provided by Yan et al. (2025). 

Subsequent work has extended the paradigm in several directions. Medusa (Cai et al. 2024) eliminates the separate draft model entirely by attaching multiple lightweight draft heads directly to the target model, enabling tree-structured verification of multiple candidate sequences in a single forward pass. EAGLE (Li et al. 2024) takes a complementary approach, training a lightweight autoregressive model that operates on the target model’s hidden feature representations rather than the token space, achieving higher acceptance rates at comparable draft model sizes. ReDrafter (Cheng et al. 2024), developed by Apple, uses a recurrent architecture for the draft model to minimise per-step latency on resource-constrained hardware, reporting approximately 2.3 _×_ end-to-end speedup. More recent work explores nested speculation strategies (Kumar et al. 2026). All of these approaches assume a shared tokenizer between draft and target; the cross-tokenizer case is addressed in Section 2.2. 

### 2.2 Cross-Tokenizer Speculative Decoding

Standard speculative decoding requires the draft and target models to share the same tokenizer. Several recent works have addressed this limitation: 

**Universal Assisted Generation (UAG).** Developed by Intel Labs and HuggingFace, UAG addresses cross-tokenizer speculative decoding through two successive approaches. The first (Intel Labs and HuggingFace 2024) introduces the SLEM (String-Level Exact Matching) algorithm (Timor et al. 2025): draft tokens are decoded to a surface string, re-tokenized in the target vocabulary, and the inverse mapping is applied after verification — a training-free round-trip that works with any model pair. The same post identifies that accurate retokenization requires prepending a short window of previously accepted tokens as context, without which boundary misalignment sharply degrades acceptance rates. The second approach (Mamou et al. 2024), following the Token-Level Intersection (TLI) method of Timor et al. (2025), replaces the string round-trip entirely: at sampling time, the draft model is constrained to draw only from the _intersection_ of the draft and target vocabularies, eliminating translation latency but restricting the draft to tokens present in both vocabularies simultaneously. The HuggingFace Transformers library currently implements TLI as its primary UAG strategy. In this work we implement and evaluate the SLEM variant with a context-aware prefix window for MLX-LM, rather than TLI, because the intersection of the Mistral-based Bielik 11B tokenizer with the Qwen and Llama tokenizers is too small to support fluent Polish generation — the majority of Polish-specific tokens, diacritics, and morphological suffixes are absent from the intersection, which would severely degrade draft model fluency and, consequently, acceptance rates. 

**OmniDraft.** Presented at NeurIPS 2025, OmniDraft (Ramakrishnan et al. 2025) introduces a cross-vocabulary online adaptive drafter that uses an n-gram cache to translate between vocabularies, enabling a single Llama-68M model to pair with target models from different families. OmniDraft is complementary rather than directly comparable to our approach: it requires training a dedicated universal draft model, whereas UAG-based translation works with any existing model pair without additional training. For Polish, no pre-trained OmniDraft-style universal drafter exists, making training-free cross-tokenizer methods such as UAG the only currently practical option. 

### 2.3 Polish Language Models

The Bielik family of models represents the primary open-source effort for Polish-optimized LLMs. Importantly for this study, the Bielik family spans multiple base architectures: 

**Bielik 11B v3** (The Bielik LLM Team 2025a) is based on the Mistral 7B v0.2 architecture, scaled to 11B parameters via depth up-scaling from 32 to 50 layers. It uses a Mistral-derived tokenizer with approximately 32,128 vocabulary entries. 

**Bielik v3 Small** (The Bielik LLM Team 2025b) (1.5B and 4.5B) are adapted from Qwen2.5 base models (1.5B and 3B respectively) with depth up-scaling, a replaced custom Polish tokenizer (APT4), and continued pretraining on 292 billion tokens. 

This architectural divergence within the Bielik family has an important implication: even Bielik 1.5B is not a “same-family” draft model for Bielik 11B in the speculative decoding sense, as they differ in both architecture (Qwen2.5 vs. Mistral) and tokenizer (APT4 vs. Mistral). 

### 2.4 LLM Inference on Apple Silicon

Apple’s MLX framework (Apple Machine Learning Research 2023) provides a NumPy-like API for machine learning on Apple Silicon, with operations compiled to Metal shaders for GPU execution. The MLX-LM library (Apple Machine Learning Research 2024) extends MLX with LLM-specific optimisations including KV caching and speculative decoding support for same-tokenizer pairs. Barrios (2025) provide a systematic benchmarking study of LLM inference on Apple Silicon across model sizes and quantisation levels. The unified memory architecture eliminates CPU–GPU data transfer overhead, but the shared memory bus remains the binding constraint: draft and target model inferences run sequentially, and each forward pass must stream its full weight set from DRAM to the GPU compute units, making memory bandwidth the dominant cost for both. 

A central hardware context for our study is the bandwidth gap between Apple Silicon and data-centre accelerators. The M2 Pro’s 200 GB/s unified memory bandwidth is approximately one tenth of the NVIDIA A100’s 2 TB/s HBM2e bandwidth (NVIDIA 2020; Apple Inc. 2023). This gap matters for speculative decoding because the technique’s theoretical speedup assumes that verification of _k_ tokens costs approximately as much as generating one token autoregressively — an assumption grounded in the memory-bandwidth-bound nature of inference. Whether this assumption holds under Apple Silicon’s unified memory model, where CPU and GPU share the same bus, is an open empirical question that this paper addresses.

**Algorithm 1** UAG Decoding with Naive Token Translation

**Require:** Draft model _Md_ with tokenizer _Td_ ; target model _Mt_ with tokenizer _Tt_ ; accepted context _c_ (in _Td_ token ids); number of draft tokens _k_ 

**Ensure:** Updated context _c_ extended by one or more accepted tokens 

1: **while** generation not complete **do**
2: **d** ← _Md_.generate(_c, k_) ▷ _k_ draft tokens in _Td_
3: _s_ ← _Td_.decode(**d**) ▷ draft tokens → text
4: **v** ← _Tt_.encode(_s_) ▷ text → target token ids
5: **a**, _t_<sup>∗</sup> ← _Mt_.verify(_ct_, **v**) ▷ accept mask + bonus token
6: _j_ ← first index where **a**[_j_] = 0, or |**v**| if all accepted
7: _s_<sup>′</sup> ← _Tt_.decode(**v**1:_j_) ▷ accepted target tokens → text
8: _c_ ← _c_ ∥ _Td_.encode(_s_<sup>′</sup>) ▷ back-translate to draft vocab
9: **end while**

Hardware-aware speculative decoding for Apple Silicon has seen limited prior work. The closest prior art is ReDrafter (Cheng et al. 2024), Apple’s own recurrent-draft system designed for on-device inference, which reports approximately 2.3 _×_ speedup on same-tokenizer model pairs. Our work differs in two key respects: we target cross-tokenizer pairs via UAG-style token translation, and we provide a systematic empirical characterisation of when and why the bandwidth-bound cost model breaks down on unified memory hardware. 

## 3 Method

### 3.1 MLX-LM Speculative Decoding Baseline

The MLX-LM library provides a speculative decoding implementation that supports same-tokenizer draft–target pairs. At each decoding step, the draft model generates _k_ candidate tokens autoregressively, and the target model verifies all _k_ candidates in a single forward pass using causal attention masking. Tokens are accepted sequentially until the first rejection; the target model’s prediction at the rejection point replaces the rejected token, and the process repeats. 

### 3.2 Universal Assisted Generation in MLX-LM

We extend MLX-LM’s speculative decoding pipeline (Apple Machine Learning Research 2024) with UAG support (Intel Labs and HuggingFace 2024), enabling draft and target models with different tokenizers. Our implementation adds a token translation layer between the draft generation and verification stages. 

#### 3.2.1 Naive Token Translation

The naive translation strategy converts draft tokens to the target vocabulary purely via string round-trip, without any surrounding context — equivalent to the SLEM algorithm of Timor et al. (2025). Algorithm 1 gives the full decoding loop. 

This approach introduces a fundamental challenge: token boundaries in the draft and target tokenizers may not align. A single draft token may correspond to multiple target tokens, or vice versa, depending on how each tokenizer segments the same character sequence. Critically, modern BPE-based tokenizers assign different token identifiers to the same surface form depending on its position and surrounding context — in particular, whether a character or substring appears at the start of a sequence, at a word boundary after a space, or inside a word. This is especially consequential for Polish, where single-character function words are common. Consider the letter _w_ : as a standalone token it is the Polish preposition meaning _in_ (e.g. _w Warszawie_ , ‘in Warsaw’), whereas the same character also appears word-initially in nouns such as _wino_ (‘wine’), which a tokenizer may segment as _w + ino_ . Because the positional context differs, the two surface occurrences of _w_ receive distinct token identifiers in the vocabulary. Naive string-level round-trip translation discards this positional information, so the re-tokenized candidate sequence may not match what the target tokenizer would produce in context — causing spurious rejections even when the draft and target models agree on the underlying text. 

#### 3.2.2 Context-Aware Token Translation

To mitigate boundary misalignment, we develop a context-aware string-level translation strategy motivated by the observation in Intel Labs and HuggingFace (2024) that accurate re-tokenization requires prepending a window of preceding accepted tokens. The original UAG blog post identifies this requirement but does not present a concrete algorithm. The HuggingFace Transformers implementation subsequently evolved to incorporate Token-Level Intersection (TLI), introduced by Mamou et al. (2024) and formally analysed by Timor et al. (2025): rather than translating through text, TLI constrains the draft model at sampling time to draw only from the _intersection_ of the draft and target vocabularies, eliminating the string round-trip overhead of SLEM entirely. However, TLI introduces a hard coverage constraint — any token absent from the intersection is permanently excluded from draft proposals — which is particularly damaging for the language pairs in this study. Pairing Bielik 11B (Mistral tokenizer, _∼_ 32K vocabulary) with general-purpose drafters such as Qwen2.5 or Llama 3.2 ( _∼_ 128K–152K vocabularies) yields an intersection dominated by common Latin characters, digits, and punctuation; the majority of Polish-specific tokens, diacritics, and morphological suffixes are unique to one side. Operating within such a restricted vocabulary would substantially degrade draft model fluency in Polish and, consequently, the token acceptance rate. TLI for MLX-LM is therefore left as a direction for future work. Neither the string-level nor the TLI approach is currently available in MLX-LM, as both HuggingFace implementations are written in PyTorch and tightly coupled to that framework’s KV cache management, input tensor conventions, and speculative decoding loop — porting them to MLX is non-trivial given its distinct execution model (lazy evaluation via Metal shaders), different cache synchronisation semantics, and different conventions for returning accepted tokens to the draft model. 

Our context-aware translation for MLX-LM is therefore an independent implementation. The core idea is to prepend a prefix of _p_ previously accepted tokens before re-tokenization, then strip those prefix tokens after encoding so that only the genuinely new draft candidates are passed to the verifier, giving the tokenizer sufficient positional context to correctly segment the boundary. Algorithm 2 presents the high-level decoding loop; engineering details specific to the MLX framework are discussed in Section 3.3. 

### 3.3 Implementation Details

Our implementation is publicly available as a fork of MLX-LM.<sup>2</sup> The core modification is to the `speculative_generate_step` function in `generate.py` , which is the central routine responsible for one full draft–verify cycle in MLX-LM’s speculative decoding pipeline. We extend its signature with two new parameters: `draft_tokenizer` , which accepts an optional second tokenizer instance for the draft model, and `translation_prefix_tokens` , which controls the context window size _p_ used during context-aware re-tokenization. When `draft_tokenizer` is `None` the function behaves identically to the original same-tokenizer implementation, preserving backward compatibility.

> 2 MLX-LM fork: `https://github.com/krzysiekfonal/mlx-lm/tree/feature/slem-with-context-aware`.

When a draft tokenizer is provided, the modified function performs the full token translation loop described in Algorithms 1 and 2. Beyond the translation steps shown in the pseudocode, the implementation handles three additional concerns specific to the MLX framework: (1) bidirectional vocabulary conversion between draft and target token id spaces; (2) KV cache synchronisation after each verification step, since the accepted sequence length in target tokens may differ from the corresponding draft token count after translation; and (3) back-translation of accepted target tokens into the draft tokenizer’s vocabulary before updating the draft model’s context for the next iteration.

**Algorithm 2** UAG Decoding with Context-Aware Token Translation

**Require:** As in Algorithm 1; additionally context-prefix length _p_

**Ensure:** Updated context _c_ extended by one or more accepted tokens

1: **while** generation not complete **do**
2: **d** ← _Md_.generate(_c, k_)
3: _s_prefix ← Td.decode(c_{−p:})_ ▷ last _p_ accepted tokens as text
4: _s_ ← _Td_.decode(**d**)
5: **v**_full ← Tt.encode(_s_prefix ∥ s_) ▷ encode prefix + draft together
6: _ℓ_ ← |Tt.encode(_s_prefix)| ▷ prefix length in target tokens
7: **v** ← **v**_full[_ℓ_:] ▷ strip prefix; keep only draft candidates
8: **a**, _t_<sup>∗</sup> ← Mt.verify(_ct_, **v**)
9: _j_ ← first index where **a**[_j_] = 0, or |**v**| if all accepted
10: _s_<sup>′</sup> ← Tt.decode(**v**1:_j_) ▷ accepted target tokens → text
11: _c_ ← _c_ ∥ Td.encode(_s_<sup>′</sup>) ▷ back-translate to draft vocab
12: **end while**

## 4 Experimental Setup

### 4.1 Models

Table 1 summarizes the models used in our experiments. All models are evaluated in their MLX-converted form to ensure consistent execution through the same Metal GPU backend. The target model is quantized to 8-bit integers and the three draft models to 4-bit integers, following standard practice for consumer-hardware deployment (Dettmers et al. 2022). Bielik 11B (The Bielik LLM Team 2025a) serves as the target; Bielik 1.5B (The Bielik LLM Team 2025b), Qwen2.5-1.5B (Qwen Team 2024), and Llama 3.2-1B (Meta AI 2024) serve as draft models. 

Table 1: Models used in experiments. All models are cross-family relative to the Bielik 11B target. 

|Model|Role|Base Arch.|Tokenizer|
|---|---|---|---|
|Bielik 11B v3 Instruct|Target|Mistral|Mistral (_∼_32K)|
|Bielik 1.5B v3 Instruct|Draft|Qwen2.5|APT4 (Polish)|
|Qwen2.5 1.5B Instruct|Draft|Qwen2.5|Qwen (_∼_152K)|
|Llama 3.2 1B Instruct|Draft|Llama 3.2|Llama (_∼_128K)|



All three draft models use different tokenizers from the Bielik 11B target, requiring token translation for speculative decoding. 

### 4.2 Datasets

We evaluate on three Polish-language datasets to capture diverse generation characteristics: 

1. **Polish Wikipedia** : Factual articles sampled randomly from the Polish Wikipedia dump (1.59M articles). Articles are truncated to 1024 tokens with a sliding window of 512 tokens. This dataset contains a mix of structured content (lists, taxonomies, infoboxes) and narrative text. 

2. **pl_alpaca** : A Polish translation of the Alpaca instruction-following dataset. This represents typical instruction-following use cases with varied prompt types and response lengths. 

3. **Synthetic short questions** : Artificially generated short Polish questions designed to test speculative decoding on conversational, short-output scenarios. 

### 4.3 Hardware

All experiments are conducted on an Apple M2 Pro with 32 GB unified memory ( _∼_ 200 GB/s memory bandwidth, 19-core GPU). This represents a mid-range configuration in Apple’s current lineup and a realistic deployment target for local LLM inference. 

### 4.4 Evaluation Metrics

We report the following metrics for each configuration: 

- **Token acceptance rate** ( _α_ ): The fraction of draft tokens accepted by the target model during verification. 

- **Tokens per second (TPS)** : End-to-end generation throughput, measured from the first generated token to the last (excluding prompt processing time). 

- **Speedup** : The ratio of speculative decoding TPS to autoregressive baseline TPS for the same prompt. 

### 4.5 Experimental Conditions

For each (dataset, article, prompt window) triple, we evaluate ten conditions: 

1. **Baseline** : Autoregressive decoding with the target model alone (no drafter). 

2. For each of three drafters (Bielik 1.5B, Qwen 1.5B, Llama 1B): 

   - (a) **No translation** : Draft tokens passed directly to the target model without tokenizer conversion. 

   - (b) **Naive translation** : String-level token translation between tokenizers. 

   - (c) **Context-aware translation** : Translation with _p_ = 5 prefix context tokens. 

Primary conditions are evaluated with draft lengths _k ∈{_ 2 _,_ 4 _}_ across all three datasets. A targeted confirmatory experiment at _k_ = 6 is conducted on pl_alpaca only ( _n_ = 3), to verify that higher draft lengths remain non-viable on this hardware without incurring the full experimental cost of a complete sweep. Experiments at _k_ = 8 are omitted following this confirmatory result (see Section 6.2). We generate up to 128 tokens per prompt and evaluate on 50 prompts per dataset for primary conditions. 

## 5 Results

All experiments use Bielik-11B-v3.0-Instruct quantized to 8-bit as the target model and report results over _n ≥_ 50 prompts per condition for primary conditions ( _k ∈{_ 2 _,_ 4 _}_ , three datasets). The baseline autoregressive TPS is stable across runs at approximately 14.6–15.1 TPS. A targeted _k_ = 6 experiment on pl_alpaca ( _n_ = 30) is discussed separately in Section 6.2.

### 5.1 Token Acceptance Rates

Table 2 reports mean token acceptance rates ( _α_ ) for all drafter–condition combinations at _k_ = 2 across the three datasets. 

Table 2: Mean token acceptance rate (%) for _k_ = 2 across datasets and translation conditions. 

|Drafter|Condition|Wikipedia|pl_alpaca|Synthetic|
|---|---|---|---|---|
|Bielik-1.5B|No translation|28.5|12.5|11.8|
||Naive translation|19.1|11.9|16.7|
||Context-aware|**31.1**|**23.9**|**22.2**|
|Llama-3.2-1B|No translation|26.7|12.1|10.6|
||Naive translation|8.9|4.2|3.1|
||Context-aware|**42.0**|**36.0**|**36.5**|
|Qwen2.5-1.5B|No translation|30.3|13.4|12.2|
||Naive translation|10.5|6.4|4.9|
||Context-aware|**44.6**|**41.0**|**42.7**|



Bold values indicate the best condition per drafter–dataset pair. Context-aware translation achieves the highest acceptance rates in all 9 configurations. Naive translation degrades sharply for Llama and Qwen relative to no-translation. 

Context-aware translation consistently achieves the highest acceptance rates across all nine drafter–dataset combinations. The improvement over naive translation is especially pronounced for Llama and Qwen, where naive translation drops to 3–10% — far below no-translation — suggesting that the naive decode-and-retokenize approach introduces harmful boundary artifacts for these tokenizer pairs. Bielik-1.5B shows smaller gains from context-aware translation and is less penalized by naive translation, consistent with its higher vocabulary overlap with Bielik-11B owing to both using Mistral-derived base training, despite having different tokenizers (APT4 vs. Mistral). 

Acceptance rates are meaningfully higher on Wikipedia than on pl_alpaca or the synthetic question set. This aligns with the content-type hypothesis: Wikipedia articles contain more predictable, formulaic language (headings, infoboxes, recurring phrases) that draft models can anticipate reliably, whereas instruction-following outputs are more variable. 

### 5.2 Throughput Analysis (_k_ = 2)

Table 3 reports mean generation throughput in tokens per second (TPS) and speedup relative to the autoregressive baseline for all conditions at _k_ = 2. 

At _k_ = 2, context-aware translation with Llama and Qwen drafters matches or exceeds the baseline on Wikipedia (both 1.06 _×_ ), while Qwen reaches parity on the synthetic question dataset (1.00 _×_ ). All Bielik-1.5B conditions fall below baseline, consistent with its lower acceptance rates. Naive translation is the worst condition in all cases, typically around 0.58–0.70 _×_ baseline, caused by the combination of translation overhead and low acceptance. No-translation performs competitively on Wikipedia (0.93–0.96 _×_ ) where occasional long runs of identical tokens inflate acceptance counts, but degrades sharply on the other two datasets. 

### 5.3 Effect of Draft Length _k_

Table 4 compares throughput and acceptance rates for context-aware translation at _k_ = 2 and _k_ = 4 across all three datasets. 

Table 3: Mean generation throughput (TPS) and speedup for _k_ = 2. Speedup is relative to the per-dataset autoregressive baseline.

|Drafter|Condition|Wikipedia TPS|Wikipedia Speedup|pl_alpaca TPS|pl_alpaca Speedup|Synthetic TPS|Synthetic Speedup|
|---|---|---|---|---|---|---|---|
|—|Baseline|14.83|1.00_×_|14.70|1.00_×_|14.72|1.00_×_|
|Bielik-1.5B|No translation|13.72|0.93_×_|10.80|0.74_×_|10.68|0.73_×_|
||Naive|10.32|0.70_×_|9.69|0.66_×_|9.72|0.66_×_|
||Context-aware|12.85|0.87_×_|11.92|0.81_×_|11.02|0.75_×_|
|Llama-3.2-1B|No translation|14.03|0.95_×_|11.24|0.77_×_|11.02|0.75_×_|
||Naive|8.96|0.60_×_|8.82|0.60_×_|8.77|0.60_×_|
||Context-aware|**15.67**|**1.06**_×_|14.22|0.97_×_|14.39|0.98_×_|
|Qwen2.5-1.5B|No translation|14.17|0.96_×_|10.96|0.75_×_|10.79|0.73_×_|
||Naive|8.87|0.60_×_|8.54|0.58_×_|8.47|0.58_×_|
||Context-aware|**15.68**|**1.06**_×_|14.44|0.98_×_|14.76|**1.00**_×_|



Bold values indicate speedup _≥_ 1.0 _×_ (matching or exceeding baseline). Baseline TPS: Wikipedia 14.83, pl_alpaca 14.70, Synthetic 14.72. 

Table 4: Effect of draft length _k_ on throughput and acceptance rate (context-aware translation, all three datasets).

|Drafter|_k_|Wikipedia _α_ (%)|Wikipedia Speedup|pl_alpaca _α_ (%)|pl_alpaca Speedup|Synthetic _α_ (%)|Synthetic Speedup|
|---|---|---|---|---|---|---|---|
|Bielik-1.5B|2|31.1|0.87_×_|23.9|0.81_×_|22.2|0.75_×_|
||4|38.5|0.59_×_|29.5|0.51_×_|29.1|0.46_×_|
|Llama-3.2-1B|2|42.0|**1.06**_×_|36.0|0.97_×_|36.5|0.98_×_|
||4|49.7|0.66_×_|43.7|0.59_×_|44.5|0.61_×_|
|Qwen2.5-1.5B|2|44.6|**1.06**_×_|41.0|0.98_×_|42.7|**1.00**_×_|
||4|53.8|0.70_×_|49.7|0.59_×_|51.6|0.61_×_|



Bold values indicate speedup _≥_ 1.00 _×_ . Across all three datasets, increasing _k_ from 2 to 4 raises acceptance rate by 6–13 percentage points but reduces speedup by 0.30–0.40 _×_ , confirming that draft overhead on Apple Silicon grows faster than the benefit from higher acceptance regardless of content type. 

Despite higher acceptance rates at _k_ = 4 (Qwen reaches 50–54% with context-aware translation across all three datasets), all mean speedup values at _k_ = 4 fall substantially below baseline. The break-even acceptance rate rises from approximately 38–53% at _k_ = 2 to 81–90% at _k_ = 4 across all drafter–dataset combinations (Table 5), a threshold never approached in practice. This demonstrates a critical finding: on Apple Silicon unified memory, the marginal cost of proposing additional draft tokens is not negligible, and scaling _k_ is counterproductive regardless of content type or drafter choice. 

### 5.4 Break-Even Analysis

For each drafter–dataset combination we fit a simple linear model to the per-prompt observations: 

$$ \text{TPS} = a + b \cdot \alpha \tag{1} $$

where _α ∈_ [0 _,_ 1] is the token acceptance rate measured on that prompt and TPS is the observed throughput. The model is estimated by ordinary least-squares across all the prompts. The two coefficients have a direct interpretation: _a_ is the throughput floor — the TPS the system would achieve if every draft token were rejected ( _α_ = 0), representing pure drafter overhead with no benefit; _b_ is the recovery rate — how many tokens per second are gained for each unit increase in acceptance rate. Since _a <_ TPSbase always (the drafter imposes overhead even when unhelpful), break-even is the acceptance rate at which the regression line climbs back to baseline:

$$ a + b \cdot \alpha_{\text{be}} = \text{TPS}_{\text{base}} \;\rightarrow\; \alpha_{\text{be}} = \frac{\text{TPS}_{\text{base}} - a}{b} \tag{2} $$

The numerator (TPSbase _− a_ ) is the overhead cost in TPS units; the denominator _b_ is the rate at which accepted tokens pay it back. When _b_ is small relative to the overhead — as happens at large _k_ , where verification cost grows faster than the acceptance benefit — _α_ be exceeds 1.0, meaning no physically achievable acceptance rate can recover the loss. Confidence intervals are derived from the OLS standard errors of _a_ and _b_ via the delta method. 

Table 5 reports _α_ be for all drafter–dataset combinations at _k_ = 2 and _k_ = 4. 

Table 5: Break-even token acceptance rate (%) required to match autoregressive baseline TPS, with 95% confidence intervals. Context-aware translation only. 

|Dataset|Drafter|_k_ = 2|_k_ = 4|
|---|---|---|---|
|Wikipedia|Bielik-1.5B|44.0 _±_ 7.1%|90.1 _±_ 19.8%|
||Llama-3.2-1B|38.3 _±_ 5.5%|81.2 _±_ 13.3%|
||Qwen2.5-1.5B|40.8 _±_ 5.3%|77.7 _±_ 13.1%|
|pl_alpaca|Bielik-1.5B|40.2 _±_ 6.8%|89.9 _±_ 18.5%|
||Llama-3.2-1B|38.1 _±_ 4.8%|82.0 _±_ 14.4%|
||Qwen2.5-1.5B|42.2 _±_ 6.4%|81.3 _±_ 14.1%|
|Synthetic|Bielik-1.5B|52.8 _±_ 14.2%|139.4%<sup>_†_</sup>|
||Llama-3.2-1B|38.0 _±_ 3.5%|85.2 _±_ 14.3%|
||Qwen2.5-1.5B|42.5 _±_ 5.9%|92.3 _±_ 20.6%|



> _†_ Value exceeds 100%: OLS extrapolation indicates break-even is theoretically unreachable with this drafter–dataset combination at _k_ = 4. 

At _k_ = 2, the break-even threshold of approximately 38–53% is within reach for Llama and Qwen on Wikipedia and the synthetic dataset, explaining the observed speedups. At _k_ = 4, the threshold rises dramatically to 77–92%+, far beyond what cross-family speculative decoding achieves in practice. For Bielik-1.5B at _k_ = 4 on the Synthetic dataset, the OLS regression extrapolates a break-even point exceeding 100% acceptance — indicating that this configuration cannot achieve baseline throughput regardless of draft quality. 

Table 6 validates these thresholds empirically on Wikipedia by binning individual prompts into 10-percentage-point acceptance rate buckets and reporting mean speedup per bin at _k_ = 2. The break-even transition is clearly visible: all three drafters cross from below-baseline to above-baseline in the 40–50% acceptance bucket, in close agreement with the OLS-derived thresholds of 38–44% in Table 5.

Table 6: Mean speedup by acceptance rate bucket, Wikipedia dataset, _k_ = 2, context-aware translation. Bold values _≥_ 1.00 _×_ . Dashes indicate no samples in that bucket. 

|_α_ bucket|Bielik-1.5B|Llama-3.2-1B|Qwen2.5-1.5B|
|---|---|---|---|
|_<_30%|0.78_×_|0.79_×_|0.73_×_|
|30–40%|0.88_×_|0.92_×_|0.89_×_|
|40–50%|**1.03**_×_|**1.04**_×_|**1.03**_×_|
|50–60%|**1.12**_×_|**1.23**_×_|**1.20**_×_|
|60–70%|—|**1.59**_×_|**1.43**_×_|
|_≥_70%|—|—|—|



All three drafters cross the break-even threshold in the 40–50% bucket, consistent with the OLS-estimated thresholds (38–44%) in Table 5. When acceptance reaches 60–70%, Llama and Qwen deliver speedups of 1.43–1.59 _×_ . 

## 6 Analysis and Discussion

### 6.1 Why Speculative Decoding is Costly on Unified Memory

To understand why speculative decoding is harder to break even on Apple Silicon than on discrete GPUs, it helps to contrast the two memory architectures directly. 

**Discrete NVIDIA GPUs.** The painful part of NVIDIA inference is the initial data movement: model weights must travel from system RAM across the PCIe bus into GPU-local VRAM. Cross-family speculative decoding compounds this further, because token translation runs on the CPU: the draft model’s output logits must be transferred back from VRAM to system RAM, re-tokenized, and the translated token indices transferred back to VRAM before the verifier can proceed — a round-trip across the PCIe bus on every step. Once weights reside in VRAM, however, the on-chip memory bandwidth is very high — the A100 PCIe reaches 1555 GB/s, and the SXM variant up to 2000 GB/s (NVIDIA 2020). At that bandwidth, verifying _k_ candidate tokens in a single batched forward pass with a populated KV cache costs almost the same as verifying one: the GPU can process the extra tokens with negligible additional weight-streaming time. This is why the standard speculative decoding assumption (Leviathan et al. 2023; C. Chen et al. 2023) — that verification of _k_ tokens costs approximately the same as generating one — holds reasonably well on NVIDIA hardware despite the PCIe overhead. 

**Apple M-series unified memory.** Apple Silicon eliminates the CPU-to-GPU transfer entirely: model weights live in a single memory pool accessible by both processor types, so token translation and KV cache operations require no cross-bus data movement. However, the shared bus operates at only 200 GB/s on the M2 Pro — roughly 8–10 _×_ slower than NVIDIA GPU VRAM bandwidth — and this becomes the hard ceiling for all memory-bound operations. 

GPU profiling with Xcode Instruments reveals the consequence directly: GPU occupancy remains at approximately 28% regardless of configuration — with or without a drafter, at any _k_ value. The arithmetic units are largely idle, not because the workload is small, but because the GPU is constantly waiting for the next batch of weights to arrive over the 200 GB/s bus. The per-token timing confirms this: the Bielik 11B 8-bit model occupies 11.32 GB, so the theoretical minimum weight-streaming time at 200 GB/s is 11.32 _/_ 200 _≈_ 56 ms, with _∼_ 11 ms of CPU-side overhead (sampling, KV cache updates) accounting for the remaining gap to the observed _∼_ 67 ms per-token baseline. Were the bus bandwidth substantially higher, GPU occupancy would rise and the same model would generate tokens proportionally faster. 

**The verification assumption still holds — the drafter is the bottleneck.** Importantly, verifying _k_ candidate tokens on MLX remains nearly as fast as verifying one: the verifier executes a single batched forward pass over all _k_ candidates using the existing KV cache, so the target model’s weight-streaming cost is paid only once per cycle. The breakdown in speculative decoding efficiency on Apple Silicon does not come from expensive verification. 

The real overhead is the drafter. Each of the _k_ generation steps requires a full forward pass through the draft model, streaming its _∼_ 0.8 GB weights across the same 200 GB/s bus at _∼_ 4 ms per step. On top of those _k_ passes, cross-tokenizer speculative decoding requires one additional draft forward pass per cycle to resynchronise the drafter’s KV cache after the verifier has accepted or rejected tokens — meaning the effective drafter cost is _k_ + 1 bandwidth-bound forward passes, not _k_ . For _k_ = 4 this totals _∼_ 20 ms of drafter streaming time, paid on every cycle regardless of how many tokens are accepted. This cost is a substantial fraction of the 67 ms baseline and grows linearly with _k_ , which is precisely what the _r_ term in the break-even formula _α_ be = _r_ + _βk_ captures: _r_ = _SD/ST_ is the drafter-to-target size ratio and represents the per-step drafter bandwidth cost relative to a single autoregressive step. The _βk_ term captures the additional overhead — attention over the growing KV context and cache management — that increases with draft length beyond the raw bandwidth cost. 

### 6.2 The Acceptance Rate–Speedup Relationship and Break-Even Threshold

**An empirically grounded cost model.** We derive a hardware-specific speedup formula by modelling the measured timing components of a speculative decoding cycle on the M2 Pro. The starting point is a simple observation: a cycle that produces 1 + _αk_ tokens in expectation achieves speedup proportional to how many tokens it delivers relative to how long it takes. As established in Section 6, verifying _k_ candidate tokens in a single batched forward pass costs nearly the same as verifying one, so the key costs are the drafter’s bandwidth overhead and any additional overhead that grows with _k_ . We build the following formula from these components and fit its free parameter to our empirical break-even observations; it should be understood as an approximation grounded in measured data rather than a general theoretical result. 

**Timing-based cost model.** Let _ST_ and _SD_ denote the target and draft model sizes in bytes, BW the memory bandwidth, _c_ 0 the per-token overhead beyond weight loading (attention compute, KV cache update, sampling), and _c_ ( _k_ ) an additional overhead that grows with draft length and is observed empirically. A single speculative decoding cycle consists of _k_ + 1 draft passes followed by one verification pass:

$$ t_{\text{cycle}}(k) = (k + 1) \cdot \frac{S_D}{\text{BW}} + \frac{S_T}{\text{BW}} + c_0 + c(k) \tag{3} $$

This cycle produces 1 + _αk_ tokens in expectation. The baseline autoregressive time per token is _t_ base = _ST /_ BW + _c_ 0. The speedup is:

$$ \text{Speedup}(\alpha, k) = \frac{(1 + \alpha k) \cdot t_{\text{base}}}{t_{\text{cycle}}(k)} \tag{4} $$

**Choosing the form of** _c_ ( _k_ ) **.** The term _c_ ( _k_ ) captures additional overhead that grows with _k_ beyond the raw drafter bandwidth cost — likely a combination of attention computation over the growing KV context, cache management, and token translation. Its exact form is not known from first principles. We observe empirically that the break-even acceptance rate grows roughly linearly with _k_ across our two measured data points ( _α_ be _≈_ 0.40 at _k_ = 2 and _α_ be _≈_ 0.77 at _k_ = 4). A term _c_ ( _k_ ) = _c_ 1 _· k_<sup>2</sup> produces exactly a linear _α_ be in _k_ when the speedup formula is solved at equality, and is the simplest form consistent with the observed scaling. We therefore adopt this parametrisation as an empirically motivated choice rather than a derived result. Defining the model size ratio _r_ = _SD/ST_ and the normalised overhead coefficient _β_ = _c_ 1 _/t_ base, the speedup simplifies to:

$$ \text{Speedup}(\alpha, k) = \frac{1 + \alpha k}{(k + 1) \cdot r + 1 + \beta \cdot k^2} \tag{5} $$

Setting Speedup = 1 yields the break-even acceptance rate:

$$ \alpha_{\text{be}} \approx r + \beta \cdot k \tag{6} $$

**Parameter estimation.** With _r ≈_ 0.071 for the average drafter (derived from the 4-bit draft model size relative to the 8-bit target), fitting to our two empirical break-even thresholds gives _β ≈_ 0.19, which is consistent between the _k_ = 2 and _k_ = 4 data points. This value of _β_ should be understood as an empirical constant specific to the M2 Pro at its observed GPU utilisation level ( _∼_ 28%); it encodes whatever combination of compute and memory overhead actually drives the super-linear cost growth at this operating point. 

**Effect of model size ratio.** The intercept term _r_ in Equation 6 directly determines the minimum acceptance rate needed before any speedup is possible: smaller _r_ lowers the entire breakeven curve, making speculative decoding easier to justify. In this study, _r ≈_ 0.071, corresponding to a 4-bit quantised drafter of _∼_ 0.8 GB against an 8-bit target of _∼_ 11 GB. Many published speculative decoding studies pair a much larger target (e.g. 70B parameters) with a drafter of _≤_ 1B parameters, yielding _r_ ≲ 0.014 — roughly five times more favourable than our setting. A lower _r_ reduces the overhead floor directly, so practitioners pairing, say, a 70B Bielik target with a 1B drafter would expect substantially lower break-even thresholds than those reported here. In the current study, no larger Bielik-family target models were publicly available, leaving the 11B–0.8B pairing as the only option for a within-family cross-tokenizer evaluation. 

**Generalisability to other hardware.** Equation 6 was fitted exclusively on M2 Pro data, and _β_ cannot be reliably extrapolated to other hardware without empirical validation. On higher-bandwidth Apple Silicon (M3 Ultra, M4 Max, etc.), both the baseline and the drafter would stream weights proportionally faster, keeping _r_ roughly stable. However, the faster bandwidth would also raise GPU utilisation substantially above the 28% observed here, moving the operating point into a more compute-bound regime. Our intuition is that this shift would favour speculative decoding: at present, the dominant cost of each cycle is memory transfer, and the GPU is largely idle. As bandwidth improves and GPU utilisation rises, verification of _k_ tokens in a single batched pass — which can exploit parallelism — may become cheaper relative to the _k_ + 1 sequential drafter passes, which remain inherently sequential. In the limit of high GPU utilisation, the architecture approaches the NVIDIA regime where speculative decoding is well-established to be beneficial. Whether this intuition holds in practice, and at what bandwidth threshold the crossover occurs, requires empirical measurement on higher-bandwidth hardware and constitutes an important direction for future work. We therefore refrain from predicting break-even thresholds for hardware not measured in this study. 

Table 7 summarises the empirical and formula-derived break-even thresholds for the M2 Pro across draft lengths. 

Table 7: Break-even acceptance rate _α_ be for the M2 Pro at _r_ = 0.071 and _β_ = 0.19. Empirical values are OLS-derived means across all drafter–dataset pairs; formula values use Equation 6.

|Hardware|BW (GB/s)|_k_ = 2|_k_ = 4|_k_ = 6|_k_ = 8|
|---|---|---|---|---|---|
|M2 Pro (empirical)|200|_∼_40%|_∼_77%|—|—|
|M2 Pro (formula)|200|44%|81%|_>_100%|_>_100%|



The formula at _k ≥_ 6 predicts _α_ be _>_ 100%, meaning no acceptance rate can recover the drafter overhead — consistent with the severe degradation observed at _k_ = 6 (Section 5). Extrapolation to other hardware requires re-estimating _β_ empirically on that platform. 

Empirically, we find the relationship between acceptance rate and throughput is well-described by an ordinary least-squares linear model across individual prompts (R<sup>2</sup> = 0.78–0.95 across drafter–dataset pairs), consistent with the linear dependence on _α_ in Equation 5. Tables 8, 9, and 10 report mean speedup binned by 10-percentage-point acceptance rate buckets for all three datasets, for both _k_ values and all three drafters using context-aware translation. 

Table 8: Mean speedup by token acceptance rate bucket, Wikipedia dataset, context-aware translation. Bold values exceed baseline ( _≥_ 1.00 _×_ ). Dashes indicate no samples in that bucket.

|_α_ bucket|_k_ = 2 Bielik|_k_ = 2 Llama|_k_ = 2 Qwen|_k_ = 4 Bielik|_k_ = 4 Llama|_k_ = 4 Qwen|
|---|---|---|---|---|---|---|
|_<_30%|0.78_×_|0.79_×_|0.73_×_|0.48_×_|0.43_×_|0.34_×_|
|30–40%|0.88_×_|0.92_×_|0.89_×_|0.54_×_|0.50_×_|0.48_×_|
|40–50%|**1.03**_×_|**1.04**_×_|**1.03**_×_|0.61_×_|0.57_×_|0.59_×_|
|50–60%|**1.12**_×_|**1.23**_×_|**1.20**_×_|0.71_×_|0.67_×_|0.66_×_|
|60–70%|—|**1.59**_×_|**1.43**_×_|0.93_×_|0.82_×_|0.81_×_|
|_≥_70%|—|—|—|—|**1.10**_×_|**1.08**_×_|



At _k_ = 2, break-even falls in the 40–50% bucket for all three drafters. At _k_ = 4, even the 60–70% bucket yields only 0.81–0.93 _×_ baseline; speedup requires _≥_ 70% acceptance, achieved in _≤_ 10 out of 60 prompts. The 60–70% bucket at _k_ = 2 yields 1.43–1.59 _×_ speedup for Llama and Qwen. 

Table 9: Mean speedup by token acceptance rate bucket, Synthetic (short questions) dataset, context-aware translation. Bold values exceed baseline ( _≥_ 1.00 _×_ ). Dashes indicate no samples in that bucket.

|_α_ bucket|_k_ = 2 Bielik|_k_ = 2 Llama|_k_ = 2 Qwen|_k_ = 4 Bielik|_k_ = 4 Llama|_k_ = 4 Qwen|
|---|---|---|---|---|---|---|
|_<_30%|0.74_×_|0.83_×_|0.80_×_|0.43_×_|0.46_×_|0.46_×_|
|30–40%|0.85_×_|0.94_×_|0.90_×_|0.47_×_|0.51_×_|0.51_×_|
|40–50%|—|**1.08**_×_|**1.01**_×_|0.51_×_|0.61_×_|0.54_×_|
|50–60%|**1.21**_×_|**1.32**_×_|**1.18**_×_|—|0.69_×_|0.64_×_|
|60–70%|—|—|—|0.81_×_|0.82_×_|0.72_×_|
|_≥_70%|—|—|—|—|**1.06**_×_|**1.06**_×_|



The Synthetic dataset shows tighter hit-rate distributions than Wikipedia (most Bielik samples fall below 30%, explaining near-total absence of Bielik observations in the 40–50% and above buckets). Break-even at _k_ = 2 is again in the 40–50% range for Llama and Qwen, consistent with Wikipedia. 

Three observations emerge from these tables. First, the break-even threshold at _k_ = 2 is consistent across all three drafters and all three datasets: throughput matches or exceeds baseline when acceptance rate falls in the 40–50% bucket, in close agreement with the _α_ be = 44% predicted by Equation 6 with _β_ = 0.19. Second, when acceptance rate exceeds 60% at _k_ = 2, speedups of 1.43–1.59 _×_ are observed (Llama and Qwen on Wikipedia). This demonstrates that speculative decoding _can_ deliver meaningful acceleration on Apple Silicon under the right conditions. Third, and most critically, increasing _k_ to 4 shifts the break-even threshold to _≥_ 70% — a range almost never achieved in practice with cross-family drafters — while simultaneously delivering worse speedups at every acceptance-rate level compared to _k_ = 2. This is quantitatively explained by the _βk_<sup>2</sup> term in Equation 5: the quadratic verification overhead at _k_ = 4 ( _γ ≈_ 3.80 _×_ ) dwarfs the linear gain from additional accepted tokens, making longer speculation sequences counterproductive on this hardware.

Table 10: Mean speedup by token acceptance rate bucket, pl_alpaca dataset, context-aware translation. Bold values exceed baseline ( _≥_ 1.00 _×_ ). Dashes indicate no samples in that bucket.

|_α_ bucket|_k_ = 2 Bielik|_k_ = 2 Llama|_k_ = 2 Qwen|_k_ = 4 Bielik|_k_ = 4 Llama|_k_ = 4 Qwen|
|---|---|---|---|---|---|---|
|_<_30%|0.77_×_|0.83_×_|0.79_×_|0.47_×_|0.44_×_|0.43_×_|
|30–40%|0.88_×_|0.93_×_|0.91_×_|0.51_×_|0.51_×_|0.45_×_|
|40–50%|**1.01**_×_|**1.04**_×_|**1.01**_×_|0.57_×_|0.58_×_|0.51_×_|
|50–60%|**1.29**_×_|**1.34**_×_|**1.11**_×_|0.73_×_|0.66_×_|0.59_×_|
|60–70%|—|—|**1.46**_×_|**1.10**_×_|0.92_×_|0.81_×_|
|_≥_70%|—|—|—|—|—|**1.01**_×_|

The pl_alpaca dataset shows the same 40–50% break-even threshold at _k_ = 2 as Wikipedia and Synthetic datasets. At _k_ = 4, only Bielik in the 60–70% bucket ( _n_ = 1) and Qwen in the _≥_ 70% bucket ( _n_ = 3) breach baseline — both with very small sample counts, indicating these speedups are unreliable.

**Confirmatory experiment at** _k_ = 6 **.** To validate that increasing _k_ further is not beneficial and to verify the formula’s predictions empirically, we conducted a targeted experiment at _k_ = 6 on the pl_alpaca dataset ( _n_ = 31–33 per drafter), using context-aware translation only. Full sweep experiments at _k_ = 6 across all datasets were judged unnecessary given the decisive results at _k_ = 4; pl_alpaca was selected as the most demanding dataset for acceptance rates, providing a conservative test. The results are shown in Table 11. 

Table 11: Throughput at _k_ = 6, pl_alpaca dataset, context-aware translation only ( _n_ = 31–33). All conditions are well below baseline. OLS break-even is extrapolated beyond the physically achievable range ( _>_ 100%) for all three drafters. 

|Drafter|Hit rate (%)|TPS|Speedup|Break-even _α_|
|---|---|---|---|---|
|Bielik-1.5B|20.6|3.98|0.28_×_|_>_100% (297%, _R_<sup>2</sup> = 0_._07)|
|Llama-3.2-1B|41.7|5.01|0.35_×_|_>_100% (147%, _R_<sup>2</sup> = 0_._93)|
|Qwen2.5-1.5B|45.0|5.81|0.40_×_|_>_100% (120%, _R_<sup>2</sup> = 0_._37)|
|Baseline (no drafter)||14.38|1.00_×_|—|



Even Qwen at 45% mean acceptance rate — the highest observed in this study at any _k_ value — achieves only 0.40 _×_ baseline throughput. The best observed bucket ( _≥_ 70% acceptance, _n_ = 2) yields 0.69 _×_ . These results confirm that _k_ = 6 cannot break even on M2 Pro hardware regardless of drafter quality, consistent with the formula prediction of _α_ be _≈_ 121% (Equation 6). 

The _k_ = 6 results confirm three conclusions simultaneously. First, acceptance rates at _k_ = 6 (Llama 41.7%, Qwen 45.0% with context-aware translation) are comparable to those at _k_ = 2 and _k_ = 4 on the same dataset, confirming that the drafter’s per-token predictive quality does not degrade substantially with longer draft sequences. The barrier to speedup at high _k_ is entirely on the cost side, not the acceptance side. Second, throughput degrades monotonically and severely: 0.28–0.40 _×_ baseline at _k_ = 6 versus 0.57–0.73 _×_ at _k_ = 4 and 0.88–1.11 _×_ at _k_ = 2 (pl_alpaca, context-aware). Third, the OLS break-even extrapolations of 120–147% are mutually consistent with the parametric formula and rule out any plausible path to positive speedup at _k_ = 6 on this hardware. Experiments at _k_ = 8 are therefore omitted, as the overhead trajectory makes a beneficial outcome impossible. 

### 6.3 Content-Type Effects

The acceptance rate data reveals a striking dataset effect that cannot be explained by drafter quality alone. Under the no-translation condition at _k_ = 2, all three drafters achieve acceptance rates of 26–30% on Wikipedia, but only 10–13% on pl_alpaca and the synthetic question set (Table 2). Since no-translation bypasses any tokenizer conversion artifacts, this gap directly reflects differences in content predictability between datasets. 

Wikipedia articles exhibit several structural properties that make token sequences locally predictable for any language model: recurring formulaic phrases ( _urodził się_ , _w roku_ , _według spisu_ ), dense lists of proper nouns, numerical sequences in infoboxes, and taxonomic category chains. In these passages, consecutive sentences follow near-identical templates, and the local token distribution collapses to a small set of high-probability continuations that even a cross-family draft model can anticipate. Consistent with this, the highest per-article acceptance rates in our data were observed on list-format articles and disambiguation pages, where repeated structural patterns dominate. 

A related factor that partly explains why no-translation achieves any reasonable acceptance at all — and occasionally outperforms context-aware translation on structured content — is a structural property shared by virtually all BPE tokenizer families: the first several hundred to roughly one thousand tokens in any BPE vocabulary tend to cover the same basic repertoire of single ASCII characters, digits, common punctuation, and short numeric sequences. Since all tokenizers are trained on largely overlapping character-level foundations, a token ID in one vocabulary and the corresponding ID in another are frequently the same surface form for this low-ID range. When generated content is dominated by numbers, years, coordinates, URLs, code snippets, or other ASCII-heavy sequences — all of which are common in Wikipedia infoboxes, taxonomic lists, and structured passages — the drafter’s token IDs may already be identical to the verifier’s expected IDs without any translation. In these segments, no-translation is not merely an approximation but the correct operation, and adding translation introduces unnecessary re-tokenization noise. This provides a complementary explanation for the relatively high no-translation acceptance rates on Wikipedia compared to the other datasets, which contain more morphologically complex Polish text where the shared-token assumption breaks down. 

Instruction-following outputs in pl_alpaca, by contrast, are generated in response to diverse prompts covering varied topics and registers. The target model selects from a broad and shifting token distribution depending on the specific instruction, making continuation prediction substantially harder. The synthetic question set shows a similar pattern: while questions are short and formulaic, the model’s answers draw on factual knowledge with high entropy at each position. 

Context-aware translation partially mitigates the dataset effect — it raises acceptance rates on pl_alpaca and the Synthetic dataset substantially more than on Wikipedia, because boundary-aware retokenization is most beneficial when the token distribution is diverse and boundary placement is unpredictable. This explains why context-aware translation closes much of the gap between datasets relative to no-translation. 

The practical implication is that content-type is a first-order predictor of speculative decoding benefit on Apple Silicon, and should be treated as such in deployment. Specifically, generation tasks that involve heavy repetition, list completion, code generation, or structured templates are strong candidates for speculative decoding, whereas open-ended instruction following, creative writing, and factual question answering are unlikely to benefit at any _k_ value with current cross-family drafters.

### 6.4 Implementation Challenges of Context-Aware Cross-Tokenizer Translation

Context-aware translation is the configuration that achieves the best acceptance rates in this study, yet it introduces a chain of non-trivial engineering challenges. This section documents the issues encountered during implementation and the trade-offs that arise when attempting to resolve them, because these difficulties are likely to recur in any future work on cross-tokenizer speculative decoding. 

**The boundary problem and its initial solution.** The fundamental difficulty in cross-tokenizer translation is that draft tokens, when mapped back to a surface string and re-tokenised by the target, rarely produce the same byte-level boundaries. A drafted sub-string that begins mid-way through what the target would encode as a single token is not a valid prefix in the target vocabulary; naive retokenisation then produces a shifted or extended sequence that misaligns the KV cache and sharply reduces acceptance. The context-aware translation strategy addresses this by prepending _p_ previously accepted target tokens (the _prefix context_ ) before retokenisation, providing enough left context for the tokeniser to correctly reconstruct the boundary. The result is a target token sequence in which the first _p_ tokens are the known prefix and the remaining tokens correspond to the draft — an alignment that is consistent with the KV cache state and yields substantially higher acceptance rates. 

**The same boundary problem appears on the return path.** When the target verifier accepts a prefix of the draft sequence and the accepted tokens must be re-injected into the drafter’s KV cache, the mapping runs in the opposite direction: target tokens are translated back to drafter-vocabulary tokens. This back-translation step is subject to an identical boundary problem. If the accepted sequence ends mid-way through a token boundary as seen from the drafter, the resulting drafter token sequence is misaligned, causing cache inconsistency for the next drafting step. The same remedy applies — prepend context in the drafter’s vocabulary before re-tokenising — but this requires maintaining consistent prefix windows in _both_ directions simultaneously, adding bookkeeping overhead and complicating the control flow of the speculative loop. 

**Context absorption: the zero-new-tokens failure mode.** The prefix-prepend solution introduces a more subtle failure mode. Tokenisers such as those used by Llama and Qwen apply context-sensitive merging rules: two byte sequences that would individually tokenise into _a_ and _b_ tokens may merge into fewer tokens when adjacent. When the prefix tokens are concatenated with the new draft tokens for retokenisation, the tokeniser may absorb one or more leading draft characters into the final prefix token, merging what appeared to be a new token boundary into the prefix. In the worst case, this produces a token sequence whose length is identical to tokenising the prefix alone, with no new tokens remaining for the drafter to propose. The speculative cycle then stalls: no tokens can be forwarded to the verifier, and the iteration must be discarded, yielding zero throughput contribution from that step. 

**Cache rewinding as a mitigation and its cost.** One natural response to the absorption failure is to rewind the KV cache further: rather than only discarding the invalid draft-token entries, roll back the cache to before the prefix context as well, then re-forward both the context and the draft together in a single pass that allows the verifier to handle the merged boundary. This does eliminate the zero-new-tokens failure, because the verifier can now process the merged token representation consistently. However, rewinding the cache to exclude the prefix means re-executing a forward pass over _p_ additional tokens per cycle. On the M2 Pro, where each forward pass over the target model costs on the order of 40–60 ms for weight streaming alone, this overhead is non-trivial: at _p_ = 5, the extra pass adds cost comparable to one additional drafter iteration, substantially eroding the speedup budget. In our experiments, this approach increased the overhead coefficient _β_ to a point where break-even thresholds became worse than those achieved by the simpler context-aware scheme without rewinding. 

**No zero-cost solution exists; the direction remains promising.** The three approaches — no context (baseline misalignment), prefix-prepend with absorption risk, and cache rewind with overhead cost — represent a genuine three-way trade-off with no dominating option. The results in this study demonstrate that context-aware translation with prefix-prepend, despite its failure modes, already achieves acceptance rates and throughputs meaningfully above naive translation. This suggests that the translation alignment problem is not intractable, but that solving it fully requires either a smarter boundary detection mechanism that avoids absorption (for example, by detecting potential merge sites before concatenation and adjusting the prefix length dynamically), or a more efficient cache management strategy that can localise rewinding to the affected boundary tokens rather than the entire context window. Both directions constitute concrete targets for future engineering work. The gain in acceptance rate observed here — even with imperfect boundary handling — indicates that improvements to the translation mechanism would translate directly into better throughput, making this a high-value area for continued development. 

### 6.5 Implications for Polish NLP

This study provides the first empirical evidence on cross-family speculative decoding for Polish language models, and the results carry implications beyond the hardware-specific findings. 

**Cross-family speculation is viable for Polish.** Both Qwen2.5-1.5B and Llama-3.2-1B — models with no specific Polish pretraining — achieve acceptance rates of 36–45% with context-aware translation on Wikipedia and the synthetic question set. These rates are sufficient to produce baseline-level or better throughput at _k_ = 2. This is a practically significant result: it means that Polish LLM users on Apple Silicon do not need a Polish-specific small model to benefit from speculative decoding. 

**Bielik-1.5B underperforms as a drafter relative to its apparent affinity.** Despite being positioned as a Polish-specialized model, Bielik-1.5B consistently achieves the lowest acceptance rates among the three drafters when using context-aware translation. Two factors likely contribute. First, the APT4 tokenizer used by Bielik-1.5B is designed for Polish morphology and has a different segmentation strategy than the Mistral tokenizer used by Bielik-11B; this means Polish words with diacritics ( _ą, ę, ź, ć, ł_ ) are split differently, and even perfect word-level prediction can result in token-level misalignment. Second, Bielik-1.5B’s instruct fine-tuning was performed on Polish instruction data that differs in style from the data underlying Bielik-11B-Instruct, creating output-distribution divergence independent of architectural differences. 

**Polish diacritics pose a distinct tokenization challenge.** Polish orthography requires nine additional characters not present in the basic Latin alphabet ( _ą, ć, ę, ł, ń, ó, ś, ź, ż_ ). These characters are represented inconsistently across tokenizers: some encode them as single tokens, others as multi-byte sequences or paired with adjacent characters into merged tokens. Context-aware translation mitigates this for token boundary alignment, but the fundamental mismatch in character-level encoding means that cross-tokenizer translation for Polish text carries higher ambiguity than for English. 

### 6.6 Energy Efficiency: Apple Silicon as a Deployment Platform

LLM inference throughput is only one dimension of deployment cost. For practitioners running extended experiments or serving inference locally, energy consumption per generated token is an equally important metric. Apple Silicon’s unified memory architecture, with its tight CPU–GPU integration and absence of a discrete PCIe bus, offers a fundamentally different power envelope than discrete NVIDIA GPU systems. Here we situate our measured throughput results within this broader energy efficiency context. 

**Energy per token on the M2 Pro.** The Apple M2 Pro (10-core CPU, 16-core GPU) has a published SoC thermal design power (TDP) of approximately 30 W (Apple Inc. 2023), covering the full chip including CPU, GPU, neural engine, and memory controller. At our measured baseline throughput of 15.0 TPS, this yields approximately:

$$ E_{\text{M2 Pro}} = \frac{30\ \text{W}}{15.0\ \text{tokens/s}} \approx 2.0\ \text{J/token} \tag{7} $$

Including system-level overhead (storage, display, power management circuitry), typical inference system power for a Mac mini M2 Pro is approximately 40 W, yielding _≈_ 2.7 J/token at the system level. 

**Comparison with NVIDIA hardware.** Table 12 compares the M2 Pro against three representative NVIDIA configurations that are capable of running an 11B parameter INT8 model: the consumer-grade RTX 4090, the datacenter inference-optimised L4, and the A100 PCIe. TPS estimates for NVIDIA hardware are derived from published benchmarks and bandwidth-bound inference modelling (Barrios 2025; Fernandez et al. 2025); they should be treated as indicative rather than definitive, as we did not measure these systems directly. 

Table 12: Indicative energy efficiency comparison for 11B INT8 model inference across hardware platforms. NVIDIA TPS values are estimates from published benchmarks; M2 Pro TPS is measured in this study. 

|Hardware|Class|TDP (W)|BW (GB/s)|TPS|J/token|
|---|---|---|---|---|---|
|Apple M2 Pro (chip)|Consumer|30|200|15 (meas.)|**2.0**|
|Apple M2 Pro (system)|Consumer|_∼_40|200|15 (meas.)|_∼_2.7|
|NVIDIA L4|Datacenter|72|300|_∼_22 (est.)|_∼_3.3|
|NVIDIA A100 PCIe 40GB|Datacenter|250|1555|_∼_110 (est.)|_∼_2.3|
|NVIDIA RTX 4090|Consumer|450|1008|_∼_80 (est.)|_∼_5.6|
|NVIDIA RTX 4090 (sys.)|Consumer|_∼_600|1008|_∼_80 (est.)|_∼_7.5|



TDP: thermal design power; BW: memory bandwidth; J/token: joules per output token at batch size 1. System power estimates include host CPU, memory, and storage. NVIDIA TPS estimates assume a single-card setup with llama.cpp or equivalent at batch size 1, int8 quantization. A100 requires a datacenter server; L4 requires a PCIe slot in a server chassis. 

**Key observations.** The M2 Pro chip achieves approximately 2.0 J/token, comparable to the NVIDIA A100 PCIe ( _∼_ 2.3 J/token) despite the A100 costing roughly an order of magnitude more and requiring datacenter infrastructure. Relative to the consumer RTX 4090, the M2 Pro is approximately 2.8 _×_ more energy-efficient at the chip level and _∼_ 3 _×_ more efficient at the system level, even though the RTX 4090 generates tokens _∼_ 5 _×_ faster. The NVIDIA L4, often cited as an energy-efficient inference card, uses 2.4 _×_ more energy per token than the M2 Pro chip despite its datacenter-grade design. 

These figures have practical implications for the use case evaluated in this paper: a researcher or developer running hundreds of speculative decoding experiments on local hardware overnight. At 15 TPS with an average of 128 tokens per prompt and 50 prompts per dataset condition, our experimental setup consumes approximately: 

$$ 50 \times 128 \times 2.0\ \text{J} \approx 12.8\ \text{kJ} \approx 3.6\ \text{Wh per condition} $$

Running all 90 conditions reported in this paper (3 datasets _×_ 10 configurations _×_ 3 _k_ values, plus baselines) would require approximately 320 Wh on the M2 Pro system, compared to an estimated _∼_ 2400 Wh on an RTX 4090 system at equivalent throughput — a 7.5 _×_ reduction in energy consumption. The _financial_ cost differential is smaller (electricity is cheap), but the _thermal and environmental_ difference is meaningful, particularly for long-running evaluation campaigns (Niu et al. 2026; Fernandez et al. 2025). 

**Limitations of this comparison.** The NVIDIA TPS estimates assume batch size 1 (single-user, interactive inference), which is the relevant scenario for local deployment. In batched serving scenarios, large NVIDIA GPUs amortise their higher power draw over many concurrent requests, making the per-token energy advantage of Apple Silicon largely disappear at scale. Our analysis is therefore specifically applicable to edge inference and single-user local deployment, not to high-throughput server deployments where NVIDIA remains the energy-efficient choice per unit of aggregate throughput. 

## 7 Conclusion

We have presented the first systematic evaluation of cross-family speculative decoding for Polish language models on Apple Silicon. By extending MLX-LM with Universal Assisted Generation support, we enabled cross-tokenizer speculative decoding between Bielik 11B and draft models from three distinct model families with incompatible vocabularies, and evaluated three translation strategies across diverse content types and draft lengths. 

**Context-aware translation is a prerequisite, not an optimisation.** Across all experimental conditions, context-aware translation consistently outperforms both naive translation and no-translation in acceptance rate. Naive translation, which retokenises draft strings without boundary context, produces acceptance rates low enough that speculative decoding harms throughput relative to the baseline in nearly all conditions. For low-resource languages such as Polish, where the pool of same-family draft models is small and cross-family pairing is often the only practical option, context-aware translation is effectively a requirement for the method to be viable at all. 

**Speedup is determined by multiple interacting factors.** Our empirical analysis and the hardware-aware formula (Equation 5) identify four primary drivers of speculative decoding efficiency: the token acceptance rate _α_ , the memory bandwidth of the target platform, the size ratio _r_ between draft and target model, and the number of draft tokens _k_ proposed per cycle. These factors are not independent. Higher bandwidth raises the relative cost of the quadratic overhead term _βk_<sup>2</sup> , making longer draft sequences harder to justify on Apple Silicon than on NVIDIA hardware. A larger size gap between target and drafter (lower _r_ ) lowers the break-even threshold and makes speedups easier to achieve; this study’s 11B–0.8B pairing yields _r ≈_ 0.071, which is less favourable than the 70B–1B configurations common in the literature, reflecting the limited availability of larger Bielik-family models. At _k_ = 2, the method achieves positive speedup in high-acceptance conditions and represents the safe operating point on tested hardware; _k_ = 4 and beyond are not recoverable at M2 Pro bandwidth without acceptance rates that are rarely observed in practice. 

**Cross-tokenizer speculative decoding for under-resourced languages is viable and worth developing.** Despite the structural disadvantages — cross-family tokeniser mismatch, relatively small model size distance, and bandwidth-constrained hardware — our results show that properly configured speculative decoding with context-aware translation can match or exceed baseline throughput in favourable content conditions. The implementation challenges documented in Section 6.4 are real but tractable: smarter boundary detection and localised cache management strategies could recover the overhead cost that currently limits gains. The acceptance rate improvements already observed with imperfect boundary handling indicate that further engineering investment would translate directly into throughput gains. 

**Local Apple Silicon deployment has a compelling practical case.** Beyond raw throughput, Apple Silicon offers a combination of properties that is particularly attractive for individual users and organisations unwilling or unable to rely on cloud inference: competitive energy efficiency at single-user batch sizes (approximately 2.0–2.7 J/token at the system level on the M2 Pro), no per-token subscription cost, and full data locality. For agentic applications that generate many tokens continuously over extended sessions, the absence of API fees and the assurance that data does not leave the device may outweigh the throughput gap relative to cloud-hosted models. Speculative decoding, even at modest speedup ratios, directly reduces the latency of agent response loops and increases the number of agentic steps achievable within a fixed time budget. 

Several directions for future work emerge from this study. On the translation mechanism side, the implementation challenges documented in Section 6.4 suggest two concrete targets: smarter boundary detection that anticipates potential merge sites before concatenation and adjusts the prefix window dynamically, and localised cache rewinding that rolls back only the boundary-affected tokens rather than the full context — either of which could recover the overhead cost that currently limits context-aware translation’s gains. A complementary direction is the implementation of Token-Level Intersection (TLI) (Mamou et al. 2024) for MLX-LM: TLI avoids the string round-trip entirely by constraining draft proposals to the vocabulary intersection at sampling time, eliminating translation latency at the cost of reduced draft fluency. For the Bielik–Mistral pairing evaluated here, the intersection is small and TLI would likely degrade acceptance rates, but it may be more viable for tokenizer pairs with larger shared vocabularies and warrants empirical investigation in the MLX context. Finally, the Bielik model family continues to expand: a Nemotron-architecture variant has recently been announced, which would introduce a third base architecture alongside the existing Mistral-based 11B and Qwen-based 1.5B models. Evaluating this new model as both a draft and a target — once it becomes publicly available — would extend the cross-family coverage of this study and test whether the Nemotron architecture’s tokenizer alignment with the existing Bielik family affects the translation overhead characterised here. More broadly, adaptive draft length selection, quantisation–speedup interaction, and empirical validation of the parametric model on higher-bandwidth Apple Silicon hardware all remain open questions. 

The MLX-LM implementation and evaluation scripts are available at `https://github.com/krzysiekfonal/mlx-lm/tree/feature/slem-with-context-aware` and `https://github.com/krzysiekfonal/llm_drafter_research_bielik` respectively. 

## References

- Apple Inc. (2023). _Apple M2 Pro Chip Specifications_ . `https://support.apple.com/en-us/111340`. 

- Apple Machine Learning Research (2023). _MLX: Efficient Machine Learning for Apple Silicon_ . `https://github.com/ml-explore/mlx`. 

- Apple Machine Learning Research (2024). _MLX-LM: Language Model Inference and Training on Apple Silicon_ . `https://github.com/ml-explore/mlx-examples`. 

- Barrios, Wayner (2025). “Native LLM and MLLM Inference at Scale on Apple Silicon”. In: _arXiv preprint arXiv:2601.19139_ . 

- Cai, Tianle, Yuhui Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao (2024). “Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads”. In: _Proceedings of the 41st International Conference on Machine Learning_ . 

- Chen, Charlie, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper (2023). “Accelerating Large Language Model Decoding with Speculative Sampling”. In: _arXiv preprint arXiv:2302.01318_ . 

- Chen, Mark, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Pondé de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. (2021). “Evaluating Large Language Models Trained on Code”. In: _arXiv preprint arXiv:2107.03374_ . 

- Cheng, Yunfei, Aonan Zhang, Xuanyu Zhang, Chong Wang, and Yi Wang (2024). _Recurrent Drafter for Fast Speculative Decoding in Large Language Models_ . arXiv: `2403.09919 [cs.CL]` . url: `https://arxiv.org/abs/2403.09919` . 

- Dettmers, Tim, Mike Lewis, Younes Belkada, and Luke Zettlemoyer (2022). “LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale”. In: _Advances in Neural Information Processing Systems_. 

- Fernandez, Jared, Clara Na, Vashisth Tiwari, Yonatan Bisk, Sasha Luccioni, and Emma Strubell (2025). _Energy Considerations of Large Language Model Inference and Efficiency Optimizations_ . arXiv: `2504.17674 [cs.CL]` . url: `https://arxiv.org/abs/2504.17674` . 

- Intel Labs and HuggingFace (2024). _Universal Assisted Generation: Faster Decoding with Any Assistant Model_ . `https://huggingface.co/blog/universal_assisted_generation` . 

- Kumar, Tanishq, Tri Dao, and Avner May (2026). “Speculative Speculative Decoding”. In: _Proceedings of the International Conference on Learning Representations (ICLR)_ . 

- Leviathan, Yaniv, Matan Kalman, and Yossi Matias (2023). “Fast Inference from Transformers via Speculative Decoding”. In: _Proceedings of the 40th International Conference on Machine Learning_ . 

- Li, Yuhui, Fangyun Wei, Chao Zhang, and Hongyang Zhang (2024). “EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty”. In: _Proceedings of the 41st International Conference on Machine Learning_ . 

- Mamou, Jonathan, Oren Pereg, Daniel Korat, Moshe Berchansky, Nadav Timor, Moshe Wasserblat, and Roy Schwartz (2024). _Speeding Up LLM Decoding with Advanced Universal Assisted Generation Techniques_ . `https://huggingface.co/blog/jmamou/uag-tli` . 

- Meta AI (2024). “Llama 3.2: Revolutionizing Edge AI and Vision with Open, Customizable Models”. In. 

- Niu, Chenxu, Wei Zhang, Jie Li, Yongjian Zhao, Tongyang Wang, Xi Wang, and Yong Chen (2026). “TokenPowerBench: Benchmarking the power consumption of LLM inference”. In: _Proceedings of the AAAI Conference on Artificial Intelligence_ . Vol. 40. 38, pp. 32582–32590. 

- NVIDIA (2020). _NVIDIA A100 Tensor Core GPU Datasheet_ . `https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheetnvidia-us-2188504-web.pdf`. 

- OpenAI (2022). _Introducing ChatGPT_ . `https://openai.com/blog/chatgpt`. 

- OpenClaw Contributors (2024). _OpenClaw: Personal AI Assistant Platform_ . `https://github.com/openclaw/openclaw`. 

- Qwen Team (2024). _Qwen2.5 Technical Report_ . `https://qwenlm.github.io/blog/qwen2.5/` . 

- Ramakrishnan, Ramchalam Kinattinkara, Zhaocong Yuan, Shaojie Zhuo, Chen Feng, Yicheng Lin, Chenzheng Su, and Xiaopeng Zhang (2025). _OmniDraft: A Cross-vocabulary, Online Adaptive Drafter for On-device Speculative Decoding_ . arXiv: `2507.02659 [cs.LG]` . url: `https://arxiv.org/abs/2507.02659`. 

- Stern, Mitchell, Noam Shazeer, and Jakob Uszkoreit (2018). “Blockwise Parallel Decoding for Deep Autoregressive Models”. In: _Advances in Neural Information Processing Systems_ . 

- The Bielik LLM Team (2025a). “Bielik v3 11B: Technical Report”. In: _arXiv preprint arXiv:2601.11579_. 

- The Bielik LLM Team (2025b). “Bielik v3 Small: Technical Report”. In: _arXiv preprint arXiv:2505.02550_. 

- Timor, Nadav, Jonathan Mamou, Daniel Korat, Moshe Berchansky, Oren Pereg, Gaurav Jain, Roy Schwartz, Moshe Wasserblat, and David Harel (2025). “Accelerating LLM Inference with Lossless Speculative Decoding Algorithms for Heterogeneous Vocabularies”. In: arXiv: `2502.05202 [cs.CL]` . url: `https://arxiv.org/abs/2502.05202` . 

- Wang, Lei, Chen Ma, Xueyang Feng, Zeyu Zhang, Hao Yang, Jingsen Zhang, Zhiyuan Chen, Jiakai Tang, Xu Chen, Yankai Lin, et al. (2024). “A Survey on Large Language Model Based Autonomous Agents”. In: _Frontiers of Computer Science_ 18.6, p. 186345. 

- Yan, Minghao, Saurabh Agarwal, and Shivaram Venkataraman (2025). _Decoding Speculative Decoding_ . arXiv: `2402.01528 [cs.LG]` . url: `https://arxiv.org/abs/2402.01528`.
