# Same Weights, Different Words: Measuring Inter-Provider Divergence and Temperature-Zero Non-Determinism in Open-Weight LLM Inference

> **Paper metadata**
>
> - **Authors:** Gokul Chandra Purnachandra Reddy
> - **Published:** 2026-05-22
> - **Venue:** UNAVAILABLE
> - **Identifier:** `DOI 10.21203/rs.3.rs-9776212/v1`
> - **Source URL:** https://doi.org/10.21203/rs.3.rs-9776212/v1
> - **Edition:** doi:10.21203/rs.3.rs-9776212/v1
> - **Ingest source:** `README/Papers/pdfs/2026-reddy-same-weights-different-words-measuring-inter.pdf`
> - **PDF SHA-256:** `4352910db8205cbc6ce844c5ff4dcd33be387c2fbe3178aad50cc9310a83f5d8`
> - **Evidence Digest:** `5546ced728e09f3cd66c477662ce8620b24b53a8009d8ef864ef283a2675fe20`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Papers:** [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](./gptq-accurate-post-training-quantization-for-generative-pre-trained-transformers.md) — cited in references (arXiv:2210.17323)
- **Papers:** [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](./splitwise-efficient-generative-llm-inference-using-phase-splitting.md) — cited in references (arXiv:2024.00019)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Same Weights, Different Words: Measuring Inter-Provider Divergence and Temperature-Zero Non-Determinism in Open-Weight LLM Inference

**Gokul Chandra Purnachandra Reddy**

Amazon Web Services https://orcid.org/0009-0000-8284-3674

### Research Article

**Keywords:** large language models, LLM inference, provider divergence, quantization, reproducibility, OpenRouter

**Posted Date:** May 22nd, 2026

**DOI:** https://doi.org/10.21203/rs.3.rs-9776212/v1

**License:**   This work is licensed under a Creative Commons Attribution 4.0 International License. Read Full License

**Additional Declarations:** The authors declare no competing interests.

## Abstract

Production deployments of large language models (LLMs) routinely assume that two endpoints serving the same open-weight model produce equivalent output. We test that assumption empirically. Using the OpenRouter aggregator with strict provider pinning, we issue 3,564 temperature-zero completions across seven open-weight models (Llama-3.1-8B, Llama-3.3-70B, Mistral-Small-3.2-24B, DeepSeek-V3.1, Qwen3-235B-A22B, Gemma-3-27B, and GPT-OSS-20B) served by 22 distinct (model, provider) cells spanning FP4, FP8, BF16, FP16, and INT8 quantization’s, on a 54-prompt corpus covering five task categories. We report four findings.

**(1)** Inter-provider exact-output agreement on creative tasks is 0% across every model in the panel, even at temperature zero. **(2)** Inter-provider semantic-output agreement varies sharply by task: 66%–100% on factual and arithmetic questions, but only 30%–70% on code generation.

**(3)** Intra-provider determinism at temperature zero is widely violated; per-cell exact-match-across-3-reps rates range from 67% to 100%, indicating that several production endpoints are not bit-exact deterministic at temperature 0 despite the API contract. **(4)** On GPT-OSS-20B, two of three providers return empty visible output for short-output prompts because their serving stack does not surface the reasoning-channel final response—a categorical interoperability failure that the API surfaces no warning for. The phenomenon is provider-stack-specific rather than weight-specific. All prompts, raw model outputs, comparators, and analysis code are released.

## 1 Introduction

A common assumption in production deployments of large language models is that two API endpoints serving the same open-weight model—say, Llama-3.3-70B served by Provider A and the same Llama-3.3-70B served by Provider B—produce equivalent output for the same input. The assumption underlies engineering decisions of substantial practical consequence: routing strategies that pick the cheapest provider per request, multi-provider failover for resilience, contract-driven A/B tests across vendors, and regulatory audits that treat the model weight checkpoint as the unit of accountability.

The assumption is testable, and to our knowledge has not been measured systematically across the open-weight model ecosystem. The open-weight checkpoints are identical by construction (the weight files are byte-identical between providers, distributed by the model publisher under permissive licenses) but the serving stack is not: providers differ in quantization scheme (FP4, FP8, BF16, FP16, INT8), in inference engine (vLLM, TensorRT-LLM, custom), in batching strategy, in numerical kernel implementation, and in the post-processing applied to model output.

We measure observable divergence across the production-serving fleet for seven open-weight models, on 22 (model, provider) cells, with 54 prompts spanning factual recall, arithmetic, structured JSON output, code generation, and short-form creative writing. All requests are issued at temperature 0 with strict provider pinning. We measure both _inter-provider divergence_ (do different providers serving the same model agree on the same prompt?) and _intra-provider determinism_ (does the same provider return the same output across three repetitions of the same prompt?).

Our central finding is that the “same weights, same outputs” assumption fails on every model in the panel, but the failure mode is heterogeneous: inter-provider divergence at the exact-string level is the rule rather than the exception, while semantic equivalence holds in 66%–98% of cases. The exact-versus-semantic gap is itself a finding about which production assumptions survive cross-provider deployment, and which do not.

# 1.1 Contributions

- A reproducible measurement methodology for cross-provider behavioral divergence in open-weight LLM inference, using OpenRouter’s provider pinning to control which serving stack runs each request (Section 3).

- Empirical evidence that inter-provider exact-output agreement on creative prompts is 0% across all seven models tested, with semantic-equivalence preserved at higher rates (Section 4.2).

- Empirical evidence that temperature-zero output is not bit-exact deterministic within a single provider for most cells in the panel, despite the API contract (Section 4.3).

- A categorical interoperability failure on GPT-OSS-20B: two of three production providers return empty visible output for short-form prompts because their serving stack does not surface the reasoning-channel final response (Section 4.4).

- A 3,564-row publicly released dataset of cross-provider open-weight LLM outputs at temperature 0, suitable for follow-up analysis of quantization effects, latency-versus-stability trade-offs, and provider-specific output styles.

## 2 Related Work

The reproducibility of LLM inference has been studied along several dimensions. Within a single serving stack, the effect of sampling temperature on output variability is well known and motivates the temperature-0 deterministic-decoding mode we use. Beyond sampling, batching effects—different batch compositions changing floating-point accumulation order on GPUs—have been documented for both training and inference and have been shown to produce non-deterministic outputs even at temperature 0 under specific kernels [4].

Cross-provider benchmarking has been performed extensively on closed-model APIs, with public leaderboards tracking provider-by-provider latency and quality [9]. These efforts focus on aggregate quality scoring of distinct models, not on the bit-level or semantic-level agreement of nominally identical model weights served by different providers.

Quantization effects on open-weight LLMs have been characterized on standard benchmarks; lower-precision quantization typically incurs modest accuracy losses on aggregate metrics but can change individual completions in ways that aggregate metrics smooth over [5, 6, 7]. Our work intersects this literature by treating quantization as one axis of inter-provider divergence rather than as a model-quality question per se.

Disaggregated serving architectures for LLM inference, particularly prefill-decode disaggregation [8], are an adjacent but distinct topic: those works optimize a single provider’s internal pipeline, whereas we measure the externally observable behavior at the API boundary across providers.

To our knowledge, no prior published work systematically measures the cross-provider exact-output and semantic-equivalence rates for the same open-weight checkpoint across a broad panel of production-serving providers, nor reports the temperature-0 intra-provider determinism rates we observe.

## 3 Method

We selected seven open-weight models, each served by at least two distinct OpenRouter providers, to yield 22 (model, provider) cells. The selection prioritized: (a) coverage of the open-weight architecture landscape (dense, mixture-of-experts, and reasoning models); (b) availability of multiple paid providers per model; and (c) diversity of quantization across providers within a model. Table 1 lists the panel.

**Table 1.** Model panel and (model, provider) cells. Quantization values are taken from the OpenRouter endpoint metadata at the time of the experiment (May 2026). “n/r” indicates a provider that does not publicly report the quantization on its OpenRouter endpoint. Anonymous tags M1–M7 are used in the results section.

An eighth candidate cell (DeepSeek-V3.1 via DeepInfra at FP4) was excluded from the final panel due to persistent HTTP 429 rate-limiting that prevented complete coverage; we report the resulting two-provider configuration for DeepSeek-V3.1 honestly rather than mix complete and partial cells.

## 3.2 Prompt corpus

We constructed 54 short prompts across five task categories, chosen to span the determinism spectrum from highly constrained deterministic outputs (factual recall, arithmetic, structured JSON) to underconstrained open-ended outputs (short-form creative writing). The categories and counts are: factual question-answering (12 prompts), arithmetic computation (12), structured JSON emission (10), Python code completion (10), and short-form creative writing (10). Each prompt is self-contained, requires no external resources, and was authored by the author for this experiment to minimize risk of training-data contamination.

Deterministic tasks have unambiguous correct answers (the chemical symbol for tungsten, the result of 17 × 23, a JSON object matching a given schema). For arithmetic and factual prompts, we hold a groundtruth answer key and report correctness rates per (model, provider) cell. For code-completion prompts, we hold a set of input/output test cases per prompt and report the pass rate of the generated function on those tests. JSON outputs are validated for parseability and schema match. Creative-writing prompts have no ground-truth answer; we report only divergence statistics for them.

# 3.3 Experimental harness

All API calls were issued through OpenRouter’s chat-completions endpoint. Each call specified the model identifier, prompt, temperature 0, and an explicit provider routing directive: provider.order = [target_provider] with allow_fallbacks = false. This combination instructs OpenRouter to route the request only to the named provider and to fail the request rather than silently fall back to a different provider. The OpenRouter response includes a provider field identifying which provider actually served the request; we verified provider-pin compliance on every recorded response and observed 100% compliance across the 3,564 calls.

Each (cell, prompt) combination was repeated three times to characterize intra-provider determinism. The total experimental matrix is 22 × 54 × 3 = 3,564 calls. Maximum tokens were category-specific (30 for factual and arithmetic, 200 for JSON and creative, 250 for code) and temperature was 0 across all calls. Our resumable parallel harness issued the calls, logged the full response, latency, token usage, and per-call cost to a JSON-lines file, and enforced a hard spend cap.

# 3.4 Comparators

Each API response was classified at three levels of equivalence:

**Exact-string match.** After trimming surrounding whitespace, do the two responses match byte-for-byte? This is the strictest test; it detects any difference in output, including whitespace, punctuation, capitalization, and content.

**Semantic match.** A task-specific normalization. For factual prompts, case-insensitive content match. For arithmetic prompts, the extracted numeric value (handling representations like “6.28” versus “6.2800”). For structured JSON, the canonical sorted JSON form (so whitespace and key-order differences do not register as divergence). For code, the AST-normalized form of the extracted solve function (whitespace, comment, and minor syntactic differences are normalized away).

**Ground-truth match.** For factual, arithmetic, and code, the response is correct (matches the answer key, or passes ≥ 90% of test cases for code).

For creative-writing prompts, semantic equivalence cannot be assessed without an LLM judge; we restrict the analysis of these to exact-string match only and discuss the implication in the limitations.

## 4 Results

This section presents four results in turn: Section 4.1 the experimental overview; Section 4.2 interprovider divergence rates across the panel; Section 4.3 intra-provider determinism rates at temperature 0; and Section 4.4 the GPT-OSS-20B empty-output phenomenon.

### 4.1 Experimental overview

Across 22 (model, provider) cells, 54 prompts, and 3 repetitions, we collected 3,564 successful API responses (100% of the planned matrix; no missing cells in the reported data). Each response includes the cell identity, the verified serving provider, the response text, latency, token usage, and per-call cost.

As a baseline sanity check, we verified ground-truth correctness per cell. On factual prompts, all 22 cells achieved at least 75% correctness; 14 of 22 achieved _≥_ 90%. On arithmetic prompts, 18 of 22 cells achieved _≥_ 75% correctness; the four exceptions are discussed in Section 4.4. On code-completion prompts, all 22 cells achieved at least 92% test-case pass rate; 18 of 22 achieved 100%. These rates establish that the panel is composed of correctlyfunctioning production endpoints, not broken or test-mode deployments— which is a necessary condition for the divergence findings to be interpreted as production-relevant.

### 4.2 Inter-provider divergence varies sharply by task type

For each (model, prompt) at repetition 0, we computed whether all providers serving that model produced the same response. Figure 2 shows the inter-provider exact-match agreement rate per (model, category).

Two patterns stand out. First, the creative-writing category is uniformly 0% across all seven models: at temperature 0, no two providers ever produced identical short-form creative text for the same model and prompt. This is not a model-quality finding—the creative outputs are typically coherent and well-formed for all providers—but a serving-stack finding: nominally-identical weights routed through different inference engines, batching schemes, and (where applicable) different quantizations produce systematically different surface outputs.

Second, the deterministic categories diverge less but still substantially: factual recall ranges 67% to 100% agreement, arithmetic 33% to 100%, structured JSON 10% to 100%, and code 30% to 70%. The variation across models is large; for example, on structured JSON, Llama-3.1-8B (M1) shows only 10% exact-match agreement across its four providers, while Mistral-Small (M3) and Qwen3-235B (M5) show 90%.

The exact-string measure is conservative: a provider can produce a semantically identical answer in a slightly different format (for example, wrapping JSON in markdown fences) and register as divergent. Figure 3 reports semantic-match agreement alongside exact-match for each model.

The exact-versus-semantic gap is itself an operational finding. Format divergence does not change the semantic content of an answer, but it does break downstream consumers that depend on exact-string equivalence: cache keys derived from response text, regression tests with fixed expected outputs, and document hashes computed over LLM outputs all fail across providers even when the underlying answer is the same.

## 4.3 Intra-provider determinism is widely violated at temperature 0

A separate question from inter-provider agreement is whether a single provider serving a single model produces the same output on three repeated calls at temperature 0. The OpenAI API contract (which OpenRouter inherits) specifies that temperature 0 yields the most-probable next token deterministically; in practice, hardware non-determinism in floating-point accumulation order, batching effects, and engine-internal scheduling can produce non-deterministic outputs even at temperature 0.

Figure 4 reports the per-cell exact-match-across-3-reps determinism rate.

Only 3 of 22 cells (Cerebras serving Llama-3.1-8B, Nebius and Parasail serving Llama-3.3-70B) achieve full 100% exact-match determinism. The remaining 19 cells exhibit measurable non-determinism, ranging from 2% (Llama-3.1-8B via Groq) to 33% (Llama-3.1-8B via Novita and Mistral-Small via Mistral’s own endpoint). The semantic-match determinism rate is uniformly higher (most cells exceed 95%), indicating that intra-provider non-determinism is mostly format-level rather than answer-level.

The variation across providers for the same model is informative. For Llama-3.1-8B, Cerebras achieves 100% determinism, DeepInfra 91%, Groq 94%, and Novita 67%. The model weights are the same in all four cases; the difference is the inference engine and the per-provider configuration. The result has direct production implications: production pipelines that rely on temperature-0 determinism for caching, replay, or audit should not assume the property holds uniformly across providers.

## 4.4 A categorical interoperability failure: GPT-OSS-20B reasoning channels

On GPT-OSS-20B, we observed an interoperability failure distinct from the gradient-of-divergence phenomenon discussed above. For short-output prompts (factual recall, arithmetic, and creative writing —all of which had max_tokens between 30 and 200), the DeepInfra and Novita endpoints returned 100% empty visible content. The finish_reason for these responses was “length” in every case, indicating the model had hit the token budget; the prompt_tokens and completion_tokens fields showed the expected consumption.

On the same prompts and the same model, SiliconFlow returned correctly formed visible answers in every case (0% empty).

The cause is the reasoning-channel architecture of GPT-OSS-20B. The model emits reasoning content into one channel and the final answer into a separate “final” channel; the visible content returned by the API is supposed to be the “final” channel only. DeepInfra and Novita’s OpenAI-compatible serving layer for this model does not surface the final channel through the OpenRouter chat-completions API; the entire token budget is consumed by hidden reasoning, and the visible response is empty. SiliconFlow’s serving layer surfaces the final-channel content correctly.

This is a categorical interoperability failure, not a gradient. A production deployment that routes GPT-OSS-20B short-prompt traffic to DeepInfra or Novita via the standard OpenAI-compatible chat-completions API receives empty responses for what should be successful calls. The token-counting and billing flow as expected, so the failure is silent at the cost layer and only visible at the application layer. We were unable to identify any documented warning of this behaviour in the relevant API surfaces at the time of writing.

## 4.5 The per-prompt agreement landscape

Figure 5 visualizes inter-provider agreement at the (prompt, model) granularity. The creative-writing prompts (rightmost band) are uniformly non-matching, confirming the finding from Figure 2 visually. The arithmetic and code-completion bands show a varied pattern: some prompts agree across providers for some models and disagree for others, with no obvious structural relationship to prompt difficulty. The M7 row is sparser than the others because the GPT-OSS-20B empty-output phenomenon (Section 4.4) renders most short-output prompts as non-matching for that model.

## 5 Discussion

### 5.1 What the results say, and what they do not

The results say that at temperature 0, two endpoints serving the same open-weight LLM model do not, in general, produce equivalent output—at any of the equivalence levels we measured. The divergence is largest in absolute terms on creative writing (0% agreement) but is most operationally significant on structured outputs (JSON, code) because those are the categories where exact-output equivalence is most often assumed in production pipelines.

The results do not say that any provider is incorrect, or that some providers are systematically better than others. Multiple providers in the panel achieve near-perfect ground-truth correctness on factual and code tasks; the divergence is in surface form, not in answer quality. The results also do not say that quantization causes the divergence—we observed substantial inter-provider divergence between providers using the same quantization (e.g., DeepInfra and Nebius both FP8 on Llama-3.3-70B), so quantization is one factor but not the dominant one.

### 5.2 Operational implications

Three implications follow for engineering teams deploying LLMs in production.

First, multi-provider deployments need to be designed for semantic equivalence rather than string equivalence. Caching layers keyed on response text, regression tests with fixed expected outputs, and exact-match A/B equivalence checks will fail spuriously when providers are swapped. Either the cache key needs to include provider identity (which defeats the purpose of multi-provider deployment) or the comparison must be lifted to a task-specific semantic level.

Second, temperature-0 determinism is not a contract that can be relied on uniformly. For applications requiring strict replay (audit trails, regulatory reproducibility, scientific reproducibility), the determinism property of each (model, provider) cell must be measured rather than assumed. Three of 22 cells in our panel achieve full determinism; the rest do not.

Third, reasoning-model interoperability is a categorical risk. The GPT-OSS-20B empty-output phenomenon (Section 4.4) is not a gradient finding but a binary failure: the model’s intended output channel was not surfaced by two of three providers tested. As reasoning-model architectures proliferate, the API-layer contract for how reasoning versus final outputs are surfaced becomes an interoperability gap that needs to be standardized.

# 5.3 Limitations

1. _Snapshot in time._ The experiment covers one snapshot (May 2026). Providers update their serving stacks, quantization choices, and inference engines independently; the specific numerical results reported here will shift over time. The methodology, however, remains applicable.

2. _Corpus size._ The corpus is 54 prompts, hand-authored to span the determinism spectrum. The relative pattern of inter-provider divergence by task type should generalize, but the absolute rates depend on prompt selection. A larger, randomly sampled prompt corpus would produce tighter confidence intervals.

3. _Semantic comparators are task specific._ For free-form creative output, no semantic comparator is applied; we report only exact-match. An LLM-judge–based semantic comparator would provide a richer view, at the cost of introducing the judge’s own divergence into the measurement chain. We deliberately avoided that complication.

4. _One dropped cell._ The DeepSeek-V3.1 cell at DeepInfra was excluded due to persistent HTTP 429 rate-limiting during the experimental window. We report the resulting two-provider configuration for DeepSeek-V3.1 honestly and do not interpolate or impute missing data.

5. _OpenRouter dependency._ We use OpenRouter as the routing layer. OpenRouter’s provider-pinning mechanism (provider.order with allow_fallbacks: false) is the public contract we relied on; we verified the provider field on every response and observed 100% provider-pin compliance, but a direct-API study calling each provider’s native endpoint would eliminate this dependency.

## 6 Conclusion

The production assumption that the same open-weight LLM produces the same output across providers is empirically false. The failure mode is heterogeneous: byte-exact equivalence fails routinely, semantic equivalence holds most of the time but with notable exceptions, and temperature-0 determinism is achieved by only a minority of production cells. A categorical interoperability failure on GPT-OSS-20B short-output prompts—two of three providers return empty content—shows that the divergence is not always graceful. Engineering teams deploying multi-provider LLM strategies should treat inter-provider equivalence as a measurement question rather than an assumption.

## Declarations

**Funding.** The author received no external funding for this research.

**Competing interests.** The author is employed by Amazon Web Services. This research was conducted independently of that employment, did not use proprietary or employer-confidential data, systems, or resources, and the views expressed are the author’s own and do not necessarily reflect the position of Amazon Web Services or Amazon.com, Inc. The author declares no other competing interests.

**Ethics and consent.** This research did not involve human participants, animal subjects, or personally identifiable data. No ethics-board review was required.

**Data and code availability.** The full reproducibility package—the 7-model _×_ 22-cell _×_ 54-prompt experimental matrix, the OpenRouter calling harness, the three-level comparator (exact-string, semantic-class, ground-truth correctness), and the raw JSON-lines log of all 3,564 successful API responses with token usage and per-call cost—is publicly archived at the URL https://doi.org/10.5281/zenodo.20320650. The package reproduces every figure and table in this paper deterministically.

**Use of generative AI.** In accordance with COPE guidance, the author discloses that generative-AI tools were used for mechanical and editorial assistance only: code commenting, language editing, and LATEX formatting. The research question, the experimental design, the comparators, the analysis, and the interpretation are the author’s own work. Generative AI was not used to generate data, results, or scientific conclusions, and is not credited as an author. The author takes full responsibility for the integrity and accuracy of the work.

**Author contributions (CRediT).** Gokul Chandra Purnachandra Reddy: Conceptualization, Methodology, Software, Investigation, Formal analysis, Data curation, Writing—original draft, Writing—review & editing, Visualization.

## References

1. De Nicola R, Hennessy M (1984) Testing equivalences for processes. Theor Comput Sci 34:83–133

2. Jia Y, Harman M (2011) An analysis and survey of the development of mutation testing. IEEE Trans Software Eng 37(5):649–678. 10.1109/TSE.2010.62

3. Wang X, Wei J, Schuurmans D, Le Q, Chi E, Narang S, Chowdhery A, Zhou D (2023) Self-consistency improves chain of thought reasoning in language models. In _International Conference on Learning Representations (ICLR)_

4. Kwon W, Li Z, Zhuang S, Sheng Y, Zheng L, Yu CH, Gonzalez JE, Zhang H (2023) and I. Stoica. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles (SOSP)_, pp. 611–626. 10.1145/3600006.3613165

5. Dettmers T, Pagnoni A, Holtzman A, Zettlemoyer L (2023) QLoRA: Efficient finetuning of quantized LLMs. In _Advances in Neural Information Processing Systems (NeurIPS 36)_

6. Frantar E, Ashkboos S, Hoefler T, Alistarh D (2023) GPTQ: Accurate post-training quantization for generative pre-trained transformers. In _International Conference on Learning Representations (ICLR)_, arXiv:2210.17323

7. Lin J, Tang J, Tang H, Yang S, Chen W-M, Wang W-C, Xiao G, Dang X, Gan C, Han S (2024) AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. In _Proceedings of Machine Learning and Systems (MLSys)_

8. Patel P, Choukse E, Zhang C, Shah A, Goiri Í, Maleki S, Bianchini R (2024) Split-wise: Efficient generative LLM inference using phase splitting. In _Proceedings of the 51st Annual International Symposium on Computer Architecture (ISCA)_, pp. 118–132. 10.1109/ISCA59077.2024.00019

9. Zheng L, Chiang W-L, Sheng Y, Zhuang S, Wu Z, Zhuang Y, Lin Z, Li Z, Li D

10. Xing EP, Zhang H, Gonzalez JE, Stoica I (2023) Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. In _Advances in Neural Information Processing Systems (NeurIPS 36)_, arXiv:2306.05685

## Figures

### Figure 1

Experimental setup. Each (prompt, model, provider, repetition) tuple was issued as a single temperature-0 API call to OpenRouter with strict provider pinning. The same prompt was repeated three times per cell to characterize intra-provider determinism and was issued across all providers serving the same model to characterize inter-provider divergence.

### Figure 2

Inter-provider exact-match agreement rate per (model, task category). Each bar shows the percentage of prompts in that category for which every provider serving that model returned a byte-identical response. Creative-writing tasks (rightmost group) show 0% agreement for every model in the panel.

### Figure 3

Per-model inter-provider agreement at exact-string (blue) versus semantic-equivalence (green) levels. The gap between the two bars measures format-level divergence that does not change semantic content. Some models (e.g. M7, GPT-OSS-20B) show a 70 percentage-point gap, indicating that providers serve the same semantic answer but in very different surface formats.

### Figure 4

Intra-provider exact-match determinism at temperature 0, per (model, provider) cell. A cell at 100% means all 3 repetitions of every prompt were byte-identical. Cerebras serving Llama-3.1-8B and Nebius/Parasail serving Llama-3.3-70B are fully deterministic; most other cells exhibit non-determinism on a subset of prompts.

### Figure 5

Per-prompt inter-provider agreement, across the seven models in the panel. Each row is one model (M1–M7); each column is one of the 54 prompts, grouped by task category. A filled colored dot indicates that all providers serving that model agreed on a byte-identical response; an empty white dot indicates that at least one provider diverged. The creative-writing band (rightmost) is uniformly white across all seven models—no provider ever exactly matched another on a creative prompt. The M7 (GPT-OSS-20B) row shows the categorical failure for factual, arithmetic, and creative tasks (Section 4.4); two of three providers return empty content, registering as non-matching at every prompt.

## Supplementary Files

This is a list of supplementary files associated with this preprint. Click to download.

LLMDivergencePaperReproducibility.zip
