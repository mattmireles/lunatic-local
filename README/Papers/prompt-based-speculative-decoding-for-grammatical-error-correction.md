# Prompt-Based Speculative Decoding for Grammatical Error Correction

> **Paper metadata**
>
> - **Authors:** Ryszard Staruch, Filip Graliński
> - **Venue/status:** arXiv manuscript
> - **Published:** arXiv 2026-12-01
> - **Identifier:** arXiv:2612.01605v1
> - **Canonical source:** [Primary record](https://arxiv.org/abs/2612.01605v1)
> - **Ingest source:** `README/Papers/pdfs/prompt-based-speculative-decoding-for-grammatical-error-correction.pdf` ([PDF](https://arxiv.org/pdf/2612.01605))
> - **Source SHA-256:** `a80cea4473472c86494e2454192d47dc2fb437580c309ca08e75777fbb0fdf69`
> - **Transcription method:** pymupdf4llm 1.28.2 + deepseek-4.1-flash layout cleanup (gated by `check-cleanup.py`)
> - **Ingested:** 2026-12-30

## Repository context

Figure graphics and image-only tables may be absent or flattened. Check the source for visual details and equation layout.

## Related repository material

- [Paper index](./README.md) — F · How many useful tokens does a proposal buy after all its costs?
- [The N-Grammys: Accelerating Autoregressive Inference with Learning-Free Batched Speculation](./the-n-grammys-accelerating-autoregressive-inference-with-learning-free-batched.md) — Compare supplied text and retrieval as sources of draft spans.
- **Papers:** [Accelerating Large Language Model Decoding with Speculative Sampling](./accelerating-large-language-model-decoding-with-speculative-sampling.md) — cited in references (arXiv:2302.01318)
- **Papers:** [Speculative Decoding: Performance or Illusion?](./speculative-decoding-performance-or-illusion.md) — cited in references (arXiv:2601.11580)
- **Papers:** [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](./suffixdecoding-extreme-speculative-decoding-for-emerging-ai-applications.md) — cited in references (arXiv:2411.04975)

---

# Prompt-Based Speculative Decoding for Grammatical Error Correction

**Ryszard Staruch** Adam Mickiewicz University ryszard.staruch@amu.edu.pl

**Filip Grali´nski** Adam Mickiewicz University filip.gralinski@amu.edu.pl

## Abstract

Speculative decoding accelerates LLM inference by drafting tokens that the target model verifies in parallel, making the output exactly the same as with standard decoding. Grammatical error correction (GEC) is a natural fit – the output largely reuses spans of the input, so drafts can be taken from the prompt itself. Prior work on prompt-based speculation for GEC, most notably aggressive decoding (AD), targets seq2seq models evaluated only at batch size 1. We present the first systematic study of prompt-based speculative decoding for GEC with decoder-only LLMs under batched serving, covering aggressive decoding and n-gram drafting across English, German and Ukrainian document-level datasets and batch sizes up to 128. Prompt-based drafting reaches a 12.24× speedup at batch size 1, whereas a draft-model baseline is slower than autoregressive decoding in 53 of 60 configurations. We further introduce PAN-SD, a position-aware variant of n-gram drafting that breaks ties among equally long matches by alignment with the source rather than earliest occurrence. It improves the acceptance rate in all configurations and throughput in most, at no additional cost. We release our code, data and models.

## 1 Introduction

Large Language Models (LLMs) achieve state-of-the-art performance across a wide range of Natural Language Processing (NLP) tasks, but their size makes them costly to deploy in terms of hardware, compute and inference latency. Speculative decoding (SD) reduces this latency by proposing draft tokens that the target model verifies in a single forward pass, and is lossless – rejected drafts are discarded, so the output is identical to that of autoregressive decoding.

SD methods differ in how drafts are obtained. Draft-model-based methods use a separate, smaller neural language model, whereas prompt-based methods take drafts directly from the input – n-gram speculative decoding searches the prompt for the longest n-gram matching the recently generated tokens and drafts the tokens that follow it (Saxena, 2023).

Recent work has shown that the benefit of SD is fragile, diminishing as serving batch size grows, and that n-gram speculative decoding is highly effective for code editing precisely because most of the output is copied from the input (Liu et al., 2026). Grammatical error correction (GEC) is an extreme case of this pattern – almost the entire output is present in the source text, and the two differ only at erroneous spans.

Sun et al. (2021) exploited this property in aggressive decoding (AD), which assumes the output equals the source and decodes it in parallel, falling back to autoregressive decoding after a divergence until the generated suffix is again a unique substring of the source. It was, however, evaluated as a research prototype for a seq2seq model at batch size 1 on sentence-level data. The effectiveness of prompt-based SD for decoder-only LLMs under practical GEC deployment conditions – larger batch sizes and document-level inputs – remains unexplored. In this paper, we address this gap.

We also observe a limitation in n-gram speculative decoding itself: when several matching n-grams of maximal length exist, it selects the first occurrence, which for frequent phrases may lie far from the region currently being corrected. Since GEC output is near-monotonically aligned with the input, the position of the token being generated indicates where the correct continuation lies. We therefore introduce Position-Aware N-gram Speculative Decoding (PAN-SD), which retains the longest-match criterion but breaks ties by selecting the candidate closest to the aligned source position, requiring no additional model, training or forward passes.

Our contributions are as follows:

- We conduct the first systematic study of prompt-based SD for GEC with decoder-only LLMs under batched serving, covering two models, three languages, different configurations and batch sizes up to 128.
- We introduce PAN-SD, a position-aware variant of n-gram drafting that improves the acceptance rate in every configuration and throughput in most, at no additional cost. Our vLLM implementation makes it immediately usable in production-ready serving deployments.
- We show that prompt-based SD pays off most for small batches and lightly edited text, which helps decide in advance whether to use it and how many tokens to speculate.
- We release the source code, data and models for our experiments to make them reproducible.<sup>1</sup>

> 1https://github.com/richardxoldman/gec-speculative-decoding

## 2 Related Work

### 2.1 LLMs for GEC

A number of studies have explored LLMs for GEC. Davis et al. (2024) analyzed prompting-based GEC, revealing an over-correction tendency, while Omelianchuk et al. (2024) inspected contemporary LLM-based approaches using LLMs both as correctors and as rankers. Liang et al. (2025) and Staruch et al. (2025) fine-tuned LLMs for minimal-edit GEC, achieving state-of-the-art performance among single-model systems, and the MultiGEC2025 shared task showed a single LLM correcting errors across 12 languages (Masciolini et al., 2025). Together, these works establish LLMs as the go-to solution for high-quality GEC, but their autoregressive decoding and large parameter counts make inference slow and costly – a bottleneck speculative decoding aims to address.

### 2.2 Speculative Decoding

Stern et al. (2018) introduced the core draft-and-verify idea, using additional prediction heads to guess future tokens. Cai et al. (2024) and Li et al. (2024) extended this to modern LLMs – MEDUSA adds decoding heads verified via tree attention, while EAGLE drafts at the feature level, predicting hidden states one step ahead. Leviathan et al. (2023) and Chen et al. (2023) instead employ a separate, smaller draft model. All of these require additional parameters, and often training, which complicates deployment.

### 2.3 Prompt-Based Speculative Decoding

Rather than training a draft model, one can draft directly from tokens already in the prompt, exploiting the overlap between input and output. Saxena (2023) and Yang et al. (2023) introduce this idea, drafting from the earliest prompt occurrence of the current suffix. He et al. (2024) extend the retrieval source to an external datastore, and Oliaro et al. (2025) generalize to arbitrary-length matches via a suffix tree. For GEC specifically, Sun et al. (2021) propose aggressive decoding, which drafts only when the generated suffix is a unique substring of the source, making it conservative.

Prompt-based methods differ mainly in how they handle non-unique matches, i.e. which occurrence to draft from. Hu et al. (2025) sidestep this by construction, as their suffix automaton exposes only the earliest occurrence. Zhao et al. (2024) rank continuations by frequency, Lee et al. (2025) verify the top-$k$ matches in parallel as a token tree, and Wang et al. (2025) expand matches into draft trees with entropy-adaptive verification, sacrificing losslessness. Closest to our work, Somasundaram et al. (2025) rank occurrences using hidden states or attention weights, which requires model internals unavailable in production serving stacks such as vLLM (Kwon et al., 2023). None of these methods exploit position itself as a criterion, despite GEC output being near-monotonically aligned with its input – the gap PAN-SD addresses.

### 2.4 Empirical Studies of Speculative Decoding

Because SD methods were evaluated under differing conditions, their results were hard to compare, which motivated more systematic evaluation. Xia et al. (2024) introduced Spec-Bench, a unified benchmark now used across the field. Yan et al. (2025) conducted over 350 experiments with draft-model-based SD, finding that speedup depends primarily on draft-model latency rather than draft quality. Most recently, Liu et al. (2026) evaluated SD on a production-grade serving engine across realistic batch sizes and found substantial gaps between measured and theoretical speedups. No such study exists for GEC – prior evaluations, most notably of aggressive decoding, remain confined to sentence-level data at batch size 1 (Sun et al., 2021). Whether the same fragility under batched serving holds for GEC, given its extreme input-output overlap, is the gap this paper addresses.

## 3 Methods

Prompt-based speculative decoding builds on a simple observation – for input-grounded tasks, much of the output already appears in the input. Instead of a separate draft model, these methods take draft tokens directly from the text available at inference time, requiring no extra parameters, training, or forward passes.

Let $x = (x_1, \dots, x_n)$ be the input sequence, which for GEC contains the instruction prompt followed by the source text, and let $o = (o_1, \dots, o_{t-1})$ be the partially corrected output generated so far. At step $t$, the method looks for the most recently generated tokens inside a retrieval sequence $s$, which is either the input alone (when the first token is being generated), $s = x$, or the input and output together, $s = x \| o$. For a suffix length $m$, let $q^{(m)} = (o_{t-m}, \dots, o_{t-1})$ be the current query suffix, and let

$$P^{(m)} = \{ i \le |s| - m : (s_i, \dots, s_{i+m-1}) = q^{(m)} \} \tag{1}$$

be the set of positions in $s$ where $q^{(m)}$ occurs. The bound $i \le |s| - m$ ensures that every match is followed by at least one token and, when $s = x \| o$, excludes the trivial match of $q^{(m)}$ with itself at the end of the output. Once a position $i \in P^{(m)}$ is chosen, the tokens that follow the match become the draft:

$$d = (s_{i+m}, \dots, s_{i+m+k-1}), \tag{2}$$

where $k$ is the number of speculative tokens; if fewer than $k$ tokens follow the match, the draft is truncated accordingly. The target model verifies $d$ in a single forward pass and accepts the longest prefix matching its own predictions, so the output stays unchanged. If $P^{(m)} = \emptyset$ for every admissible $m$, the model falls back to autoregressive decoding for that step.

Two choices separate prompt-based methods: when to speculate, set by the condition placed on $P^{(m)}$, and which position $i \in P^{(m)}$ to draft from when several match. Aggressive decoding, n-gram speculative decoding, and our proposed PAN-SD are three different answers to these questions.

### 3.1 Aggressive Decoding

Aggressive decoding (Sun et al., 2021) restricts the search to the input, $s = x$, and imposes a uniqueness condition: starting from a minimal suffix length, it grows $m$ until $|P^{(m)}| = 1$ and drafts from the single remaining position. Speculation is thus triggered only when the alignment between output and source is unambiguous.

This criterion yields high acceptance – a unique match occurs nowhere else in the source, so the drafted continuation is very likely correct – but speculation is triggered less often. After an edit, the generated suffix may match several source positions for many steps, and the model decodes autoregressively until uniqueness is restored.

We adopt only the aggressive decoding component of Sun et al. (2021), whose full system is termed shallow aggressive decoding; their second contribution, the shallow decoder, is specific to the encoder–decoder architecture and does not transfer to decoder-only LLMs. We further note a deviation from the original formulation – vLLM caps the number of speculated tokens per step at $k$, whereas the original method places no limit on the AD length. Our results therefore correspond to a length-capped variant, a distinction that matters because Sun et al. (2021) report that capping this length degrades speedup substantially. As the original implementation targets encoder–decoder models in pure PyTorch, we reimplement the method for decoder-only LLMs within vLLM.

### 3.2 N-gram Speculative Decoding

N-gram speculative decoding selects on length rather than uniqueness – it takes the largest $m$ for which $P^{(m)} \neq \emptyset$, and among the resulting matches selects the earliest:

$$i = \min P^{(m)} \tag{3}$$

The vLLM implementation we use searches both input and output, $s = x \| o$. Since output positions follow input positions in $x \| o$, the earliest-match rule prefers the source whenever a maximal-length match occurs there, so including the output has little effect for GEC, where the output is a near-copy of the input.

Because speculation requires only that some match exists, it is triggered far more often than under AD’s uniqueness criterion. The tie-breaking rule, however, is arbitrary with respect to the task – when several source positions match equally well, the earliest is chosen irrespective of how far generation has progressed. For document-level GEC, where the same short span may recur many times, such ties are common and the earliest occurrence is frequently far from the region currently being corrected. This motivates PAN-SD.

### 3.3 Position-Aware N-gram Speculative Decoding

PAN-SD keeps the longest-match criterion of N-gram and changes only how ties are broken: rather than taking the earliest of the equally long matches, it takes the one closest to where the model should currently be in the source text. The search covers the input only, $s = x$. The intuition is that GEC output is near-monotonically aligned with its input – if the model has emitted $t - 1$ tokens, it is most likely working on the region around the corresponding source position, so a match near that region is more likely to continue correctly. PAN-SD therefore uses the running count of generated tokens as a direct offset from the start of the source text, i.e. from the end of the instruction prefix – the first output token corresponds to the first source token, the thirtieth to the thirtieth, and so on.

Formally, let $c$ be the length of the instruction prefix and let

$$\hat{p} = c + \min(t, n - c) \tag{4}$$

be the estimated source position at step $t$; the min keeps the estimate at the end of the source once the output grows longer than it. With $m^* = \max \{ m : P^{(m)} \neq \emptyset \}$ being the maximal suffix length, PAN-SD selects

$$i^* = \min \arg\min_{i \in P^{(m^*)}} |(i + m^*) - \hat{p}|, \tag{5}$$

i.e. the longest match whose continuation begins nearest $\hat{p}$, with the remaining ties broken by taking the earliest position. The rule adds no model, no training, and no additional forward passes – the only extra work per step is comparing candidate positions against a running counter.

The three methods are thus different answers to the same question: aggressive decoding requires uniqueness and is conservative, N-gram requires only length and breaks ties arbitrarily, and PAN-SD requires only length but breaks ties by alignment. Figure 1 illustrates a case where each selects a different position. We expect PAN-SD to improve acceptance rate over N-gram. Its comparison with aggressive decoding involves a trade-off: PAN-SD speculates far more often, while AD’s uniqueness condition makes each draft more reliable. We evaluate these methods in the next section.

Figure 1: The three methods at one decoding step. The generated suffix _in the_ matches the source in two places (blue), so the longest-match criterion alone cannot choose between them; the correction _lately → late_ is what prevents a longer, unambiguous match. The N-gram approach takes the earliest occurrence and drafts from the wrong sentence, while PAN-SD selects the occurrence nearest the estimated source position and accepts all four drafted tokens. Aggressive decoding finds no unique match and does not speculate. Tokens are shown at word level for readability.

## 4 Experiments

### 4.1 Methodology

To evaluate the effectiveness of different SD methods in the GEC task, we benchmark models on a single NVIDIA A100 80GB GPU using vLLM 0.24.0 and compare the SD methods against autoregressive decoding. The models were run with the thinking process disabled, so they returned only the corrected version of the text. We use greedy decoding in all experiments. The model deployment parameters are given in Appendix A.

Following the methodology of previous work, we report throughput, i.e. the number of output tokens generated per second, as the main metric, and the acceptance rate as supplementary information. We also wanted to check whether SD methods change the quality of the outputs. The PAN-SD outputs changed the F0.5 score by at most 0.15 F0.5 points compared to the autoregressive run, which is within the range of variation observed across repeated autoregressive runs.<sup>2</sup>

Each method (N-gram, PAN-SD, AD) is tested with different numbers of speculative tokens ($k$). The common values of $k$ for SD lie between 3 and 7. However, due to the very high overlap between input and output in the GEC task, we test $k$ values from 5 up to 30. For the N-gram and PAN-SD methods we additionally vary the minimum $n$-gram length from 1 to 3, as higher values trigger the SD mechanism less often but with a higher acceptance rate, which may affect the results. All methods and their configurations are tested across batch sizes from 1 to 128, where batch size denotes the maximum number of examples processed at once (the concurrency cap), a factor shown in previous work to strongly influence the effectiveness of SD (Liu et al., 2026).

We also benchmark the standard speculative decoding method, which uses a smaller version of the same model to draft tokens, in order to compare it with the prompt-based approaches in the GEC task.

> 2These differences arise from batch-dependent numerical non-determinism in vLLM inference, which can occasionally alter greedy token choices.

Every configuration is run twice, and the final throughput is the mean of the two runs. The standard deviation across runs was below 1% in most cases (never higher than 2%), so we consider throughput benchmarking to be a stable measurement with little noise between identical runs.

### 4.2 Datasets

In our experiments, we use three MultiGEC-2025 datasets: UA-GEC (Syvokon et al., 2023), Falko-MERLIN (Boyd, 2018), and Write & Improve 2024 (W&I) (Nicholls et al., 2024). We chose these datasets because they cover three different languages, exhibit different error rates, and operate at the document level rather than the sentence level, which allows us to test a range of scenarios that simulate realistic use cases.

To obtain enough examples for speculative decoding benchmarking, we sampled 400 random examples from the original training split of each dataset for fine-tuning and merged the remaining training examples into the development split, thereby enlarging the evaluation set. For UA-GEC and Write & Improve 2024, we further subsampled 1000 examples from the enlarged development sets in order to limit benchmarking wall-clock time. These splits allowed us both to train models with performance competitive with previously reported results on these benchmarks and to conduct robust benchmarking even for large batch sizes. Detailed statistics for the datasets are given in Table 1.

| Dataset | Language | Split | N | Chars | Gemma4-12B tokens | Qwen3-8B tokens | Error rate (%) |
|---|---|---|---|---|---|---|---|
| UA-GEC | uk | train | 400 | 1141.7 ± 880.4 | 387.1 ± 275.8 | 573.1 ± 433.0 | 6.7 ± 3.9 |
| | uk | dev | 1000 | 1051.5 ± 787.2 | 359.7 ± 252.6 | 528.2 ± 389.3 | 7.2 ± 4.2 |
| Falko-MERLIN | de | train | 400 | 755.1 ± 489.0 | 179.2 ± 105.5 | 205.9 ± 125.1 | 16.3 ± 6.0 |
| | de | dev | 530 | 777.8 ± 478.0 | 184.5 ± 104.0 | 212.2 ± 123.1 | 15.9 ± 5.9 |
| Write & Improve 2024 | en | train | 400 | 843.8 ± 440.4 | 178.3 ± 85.8 | 177.7 ± 85.9 | 10.5 ± 6.6 |
| | en | dev | 1000 | 814.2 ± 462.1 | 172.3 ± 89.6 | 171.7 ± 89.7 | 10.5 ± 6.7 |

Table 1: Statistics of the datasets used in our experiments. Token length is source-text length under each model’s own tokenizer; error rate is computed using ERRANT. All length/rate columns report mean ± standard deviation across examples.

| Model | UA-GEC P | UA-GEC R | UA-GEC F0.5 | UA-GEC Edit | Falko-MERLIN P | Falko-MERLIN R | Falko-MERLIN F0.5 | Falko-MERLIN Edit | Write & Improve 2024 P | Write & Improve 2024 R | Write & Improve 2024 F0.5 | Write & Improve 2024 Edit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma4-12B | 69.43 | 52.11 | 65.10 | 4.30 | 70.39 | 69.20 | 70.14 | 24.33 | 62.52 | 49.48 | 59.39 | 9.29 |
| Qwen3-8B | 68.73 | 43.30 | 61.51 | 2.49 | 65.69 | 61.07 | 64.71 | 21.45 | 60.01 | 44.21 | 56.01 | 8.96 |
| Qwen3-0.6B | 68.43 | 26.94 | 52.32 | 1.87 | 47.48 | 34.38 | 44.12 | 17.82 | 53.81 | 27.16 | 44.98 | 6.65 |

Table 2: Models’ performance on the datasets used in our experiments. P stands for precision, R for recall, and Edit for edit rate.

### 4.3 Models

For our experiments, we benchmark two models:

- fine-tuned **google/gemma-4-12b-it** (Gemma Team et al., 2026)
- fine-tuned **Qwen/Qwen3-8B** (Yang et al., 2025)

We also use a fine-tuned **Qwen/Qwen3-0.6B** model as a draft model for the Qwen3-8B model. We selected these models based on their overall effectiveness, popularity, and diversity of origin. We restrict our study to moderate model sizes (8B–12B parameters), as models in this range have shown state-of-the-art performance on the GEC task, which we believe makes them practical, go-to options for professional GEC systems.

We fine-tune the models in order to reflect realistic deployment scenarios for GEC systems. We consider two criteria to be key to verifying that the fine-tuned models are adequate for our benchmarking:

- performance competitive with previously reported results on the benchmarks used,
- generation of only the corrected version of the text, without any comments, explanations, or additional content.

Our evaluation shows that both criteria are fulfilled.

Table 2 presents the results on the development sets of the datasets used in our experiments and token-level edit rates. The scores were calculated using ERRANT (Bryant et al., 2017) within the gecmetrics library (Goto et al., 2025). For token-level edit rates, we tokenize the source and model prediction with the model’s own tokenizer and compute the difflib-aligned edit distance between them, normalized by the number of prediction tokens.

## 5 Results

Table 3 reports the best speedups over autoregressive decoding. These results confirm the findings of Liu et al. (2026) that gains from speculative decoding diminish as batch size grows.

| Model, dataset | b = 1 | b = 4 | b = 16 | b = 64 | b = 128 |
|---|---|---|---|---|---|
| Gemma4-12B, UA-GEC | 8.95× | 6.48× | 3.68× | 2.38× | 1.97× |
| Gemma4-12B, W&I 2024 | 5.47× | 4.14× | 2.68× | 1.85× | 1.50× |
| Gemma4-12B, Falko-MERLIN | 2.90× | 2.34× | 1.91× | 1.53× | 1.30× |
| Qwen3-8B, UA-GEC | 12.24× | 8.39× | 3.95× | 2.30× | 2.05× |
| Qwen3-8B, W&I 2024 | 5.78× | 4.42× | 2.48× | 1.42× | 1.26× |
| Qwen3-8B, Falko-MERLIN | 3.43× | 2.81× | 1.92× | 1.23× | 1.07× |
| mean | 6.46× | 4.76× | 2.77× | 1.78× | 1.52× |

Table 3: Best serving throughput speedup vs. autoregressive decoding per model/dataset/batch size. Speedup is the output-token throughput ratio, mean over runs.

### 5.1 Impact of Model Edit Rate

Gains also vary sharply across datasets, tracking the token-level edit rates of Table 2 – what limits acceptance is how far the generated text diverges from the source, not how many errors the references annotate. On UA-GEC the models rewrite only 2.5–4.3% of the tokens and speedups are largest, reaching 12.24× for Qwen3-8B at batch size 1; on Falko-MERLIN they rewrite 21.5–24.3% and speedups are smallest. Prompt-based speculative decoding is therefore most effective on lightly edited text.

### 5.2 Prompt-Based Methods Comparison

Table 4 presents the effect of the minimum n-gram length for N-gram and PAN-SD. PAN-SD attains a higher acceptance rate than N-gram at every value of $n$, confirming that position-aware selection among the longest matches provides real value. Increasing $n$ always raises the acceptance rate, but not always the throughput – at small batch sizes, a lower $n$ gives better results, because triggering speculation more often matters more than accepting a larger fraction of the drafted tokens. With few sequences decoded at once, the GPU is far from fully used, so verifying a draft that is later rejected costs almost nothing. As the batch grows, the forward pass uses the GPU fully, rejected tokens take capacity away from other sequences, and the ordering inverts. At the largest batch sizes, $n$ = 2 appears to be the most promising, balancing the acceptance rate against how often speculation is triggered.

| Method | n | Acc. | 1 | 16 | 64 | 128 |
|---|---|---|---|---|---|---|
| PAN-SD | 1 | 49.7 | **5.10** | **2.54** | 1.56 | 1.31 |
| | 2 | 59.3 | 4.21 | 2.47 | **1.63** | **1.38** |
| | 3 | 63.1 | 3.59 | 2.30 | 1.60 | 1.37 |
| N-gram | 1 | 42.6 | 4.70 | 2.30 | 1.42 | 1.19 |
| | 2 | 54.7 | 4.14 | 2.38 | 1.57 | 1.33 |
| | 3 | 60.2 | 3.56 | 2.26 | 1.57 | 1.35 |
| AD | – | 57.0 | 4.36 | 2.49 | 1.61 | 1.36 |

Table 4: Effect of the minimum n-gram length $n$, averaged over both models, all three datasets and all $k$. Acc. stands for acceptance rate in %. AD has no min_ngram knob (uniqueness alone determines match length), so it is reported as a single averaged row.

Aggressive decoding sets no minimum length, but its uniqueness condition places it on the same trade-off – its acceptance rate of 57.0% falls between PAN-SD at $n$ = 1 and $n$ = 2, so the adaptive criterion behaves much like a fixed minimum length of two. Throughput follows accordingly: PAN-SD is 17% faster at batch size 1, where AD’s conservative triggering costs it most, but the gap narrows to 1–2% at batch sizes 64 and 128.

### 5.3 Comparison with Standard Speculative Decoding

Table 5 compares PAN-SD with $n$ = 2 for Qwen3-8B against standard speculative decoding with Qwen3-0.6B as the draft model. The draft model attains the higher acceptance rate in every configuration, yet its throughput is far lower: across the full sweep of 60 configurations it is slower than autoregressive decoding in 53, and never exceeds it by more than 9%. The seven exceptions all occur on UA-GEC, the dataset with the lowest edit rate and hence the closest agreement between draft and target model, at batch size 16 or higher. The gap to PAN-SD is the widest at $k$ = 30 and batch size 1.

| Dataset | k | Acc. rate PAN | Acc. rate Draft | b=1 PAN | b=1 Draft | b=128 PAN | b=128 Draft |
|---|---|---|---|---|---|---|---|
| UA-GEC | 5 | 93.2 | **96.6** | **4.12** | 0.87 | **1.61** | 1.03 |
| | 30 | 70.7 | **82.7** | **10.17** | 0.62 | **2.05** | 1.03 |
| Falko-MERLIN | 5 | 66.7 | **79.5** | **2.19** | 0.72 | **1.07** | 0.92 |
| | 30 | 24.0 | **36.8** | **2.65** | 0.29 | **0.77** | 0.38 |
| W&I 2024 | 5 | 79.0 | **88.5** | **2.97** | 0.78 | **1.26** | 0.98 |
| | 30 | 38.9 | **54.1** | **4.39** | 0.40 | **1.03** | 0.54 |

Table 5: PAN-SD ($n$ = 2) against draft-model speculative decoding for Qwen3-8B, with Qwen3-0.6B as the draft model. PAN stands for PAN-SD and Draft stands for draft-model speculative decoding.

Each decoding step requires $k$ sequential draft-model forward passes, and at batch size 1 these are dominated by fixed per-step overhead rather than by draft-model size, so speculating $k$ tokens costs roughly $k+1$ passes to produce at most $k+1$ tokens, and throughput degrades as $k$ grows. The batch size effect is reversed relative to the prompt-based methods – larger batches amortize this overhead across sequences, so standard speculative decoding improves slightly with batch size while PAN-SD declines. These results confirm on GEC the finding of Yan et al. (2025) that draft-model speedup depends primarily on draft-model latency rather than draft quality.

## 6 Analysis

Table 6 shows the effect of $k$ across batch sizes for Qwen3-8B with PAN-SD at minimum n-gram length $n$ = 1. At batch size 1 the optimal $k$ lies far beyond the range considered in previous speculative decoding work, which typically caps $k$ at around 7 – on UA-GEC, raising $k$ from 5 to 30 improves the speedup from 4.42× to 12.24×. Since 30 is the largest value we tested and is selected in every setting at batch size 1, we report it as a lower bound on the optimum.

| Dataset | k | b=1 | b=16 | b=64 | b=128 |
|---|---|---|---|---|---|
| UA-GEC | 5 | 4.42 | 2.79 | 1.84 | 1.64 |
| | 10 | 6.96 | 3.44 | 2.13 | 1.92 |
| | 20 | 10.06 | 3.94 | **2.29** | **2.05** |
| | 30 | **12.24** | **3.95** | 2.23 | 1.99 |
| Falko-MERLIN | 5 | 2.67 | **1.92** | **1.22** | **1.07** |
| | 10 | 3.13 | 1.91 | 1.10 | 0.97 |
| | 20 | 3.33 | 1.73 | 0.90 | 0.76 |
| | 30 | **3.43** | 1.46 | 0.74 | 0.62 |
| W&I 2024 | 5 | 3.48 | 2.34 | **1.41** | **1.25** |
| | 10 | 4.61 | **2.46** | 1.37 | 1.21 |
| | 20 | 5.33 | 2.36 | 1.22 | 1.03 |
| | 30 | **5.78** | 2.07 | 1.03 | 0.87 |

Table 6: Qwen3-8B PAN-SD ($n$ = 1) speedup over autoregressive decoding across $k$ and batch size. Bold marks the fastest $k$ per column within each dataset block.

The benefit of a larger budget depends on how far the model copies before it must make a correction. We call such a point a _copy break_: a token the model writes itself, or the first token after a deletion. The _copy-break rate e_ is the share of output tokens that are copy breaks, and its inverse, the _break spacing_ $1/e$, is the mean number of output tokens per break, counting the break itself.<sup>3</sup>

> 3We compute $e$ on the autoregressive outputs, aligned with the source using difflib on the model’s own tokens, and pool it over the dataset.

| Dataset | Model | e (%) | 1/e | 5 | 10 | 20 | 30 | ∆ |
|---|---|---|---|---|---|---|---|---|
| UA-GEC | Gemma4-12B | 3.40 | 29.41 | 5.26 | 8.53 | 12.97 | 15.75 | +2.78 |
| | Qwen3-8B | 2.02 | 49.61 | 5.50 | 9.26 | 15.07 | 19.29 | +4.22 |
| Falko-MERLIN | Gemma4-12B | 16.87 | 5.93 | 3.44 | 4.25 | 4.76 | 4.91 | +0.15 |
| | Qwen3-8B | 14.50 | 6.90 | 3.69 | 4.72 | 5.46 | 5.69 | +0.23 |
| W&I 2024 | Gemma4-12B | 7.37 | 13.58 | 4.36 | 6.16 | 7.86 | 8.59 | +0.73 |
| | Qwen3-8B | 6.92 | 14.45 | 4.43 | 6.33 | 8.16 | 8.96 | +0.80 |

Table 7: PAN-SD ($n$ = 1) mean accepted length at batch size 1, compared with the break spacing $1/e$, where $e$ is the copy-break rate: the share of output tokens that the model writes itself or that directly follow a deletion. ∆ is the gain in mean accepted length from $k$ = 20 to $k$ = 30.

Since a copied draft is accepted only up to the next break, the break spacing approximately bounds the mean accepted length, whatever the budget $k$. Here, accepted length counts the tokens produced per verification step, including the one token the target model always adds itself.

Table 7 reports $e$, $1/e$ and the accepted length of PAN-SD at $n$ = 1. The accepted length stays below $1/e$ everywhere, and a larger $k$ helps most where $1/e$ is large. On Falko-MERLIN, where a break comes every 6–7 tokens, raising $k$ from 20 to 30 adds only about 0.2 tokens; on UA-GEC, where it comes every 30–50 tokens, the same step adds 2.8–4.2 tokens and the accepted length is still climbing. The remaining gap to $1/e$ comes from the budget $k$, which splits long copy runs into several steps, and from the drafter, which does not always find its place in the source right after an edit.

Drafting far beyond the break spacing is nearly free at batch size 1, where the GPU is far from fully used, but not at larger batch sizes, where verification cost grows with both $k$ and the number of sequences. The optimal $k$ therefore falls as the batch grows, most where $1/e$ is lowest: on Falko-MERLIN at batch size 128, $k$ = 5 still gives a 1.07× speedup, while $k$ = 30 slows decoding down to 0.62× (Table 6).

Selecting $k$ thus depends on the copy-break rate and the expected batch size. The value of $e$ can be estimated from a small sample of model outputs without running speculative decoding.

## 7 Conclusions

We presented the first systematic study of prompt-based speculative decoding for grammatical error correction with decoder-only LLMs under batched serving, covering two models, three languages, and batch sizes of up to 128. Prompt-based drafting is highly effective for this task, reaching a 12.24× speedup at batch size 1 and consistently outperforming a draft-model baseline that achieves higher acceptance rates but is slower than autoregressive decoding in 53 of 60 configurations.

We introduced PAN-SD, a position-aware variant of n-gram speculative decoding that breaks ties among equally long matches by alignment with the source rather than by the earliest occurrence. It improves the acceptance rate in all configurations and the throughput in most, at no additional cost.

Our analysis shows that the gains are highest for small batches and lightly edited text. In these cases, the optimal value of $k$ can reach 30, whereas typical values in previous work were around 3–7. The analysis also shows that both the batch size and the copy-break rate should be considered when choosing an appropriate value of $k$.

## Limitations

First, we evaluate only a single neural-network-based approach to speculative decoding, namely drafting with a smaller model from the same family. More advanced draft models may yield better results than the setup considered here.

Second, all experiments were conducted on a single NVIDIA A100 80GB GPU using the vLLM framework. Since the benefit of speculative decoding depends on the balance between compute and memory bandwidth, the results may differ on other accelerators or inference frameworks.

Third, our evaluation covers only three datasets and three languages. Broader coverage of languages, datasets, and domains would be needed to confirm how generally our findings hold.

Finally, we benchmark only two models of moderate size (8B–12B parameters). The methods may behave differently for smaller or substantially larger models.

## References

- Adriane Boyd. 2018. Using Wikipedia edits in low resource grammatical error correction. In _Proceedings of the 2018 EMNLP Workshop W-NUT: The 4th Workshop on Noisy User-generated Text_, pages 79–84, Brussels, Belgium. Association for Computational Linguistics.
- Christopher Bryant, Mariano Felice, and Ted Briscoe. 2017. Automatic annotation and evaluation of error types for grammatical error correction. In _Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 793–805, Vancouver, Canada. Association for Computational Linguistics.
- Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, and Tri Dao. 2024. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In _Proceedings of the 41st International Conference on Machine Learning_, volume 235 of _Proceedings of Machine Learning Research_, pages 5209–5235. PMLR.
- Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, and John Jumper. 2023. Accelerating large language model decoding with speculative sampling. _Preprint_, arXiv:2302.01318.
- Christopher Davis, Andrew Caines, Øistein E. Andersen, Shiva Taslimipoor, Helen Yannakoudakis, Zheng Yuan, Christopher Bryant, Marek Rei, and Paula Buttery. 2024. Prompting open-source and commercial language models for grammatical error correction of English learner text. In _Findings of the Association for Computational Linguistics: ACL 2024_, pages 11952–11967, Bangkok, Thailand. Association for Computational Linguistics.
- Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin Algayres, Alek Andreev, Olivier Bachem, Ian Ballantyne, Cormac Brick, Victor C˘arbune, Michelle Casbon, Mayank Chaturvedi, Aditya Chawla, Victor Cotruta, Alice Coucke, Phil Culliton, Robert Dadashi, Lucas Dixon, Mohamed Elhawaty, Utku Evci, and 304 others. 2026. Gemma 4 technical report. _Preprint_, arXiv:2607.02770.
- Takumi Goto, Yusuke Sakai, and Taro Watanabe. 2025. gec-metrics: A unified library for grammatical error correction evaluation. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations)_, pages 524–534, Vienna, Austria. Association for Computational Linguistics.
- Zhenyu He, Zexuan Zhong, Tianle Cai, Jason Lee, and Di He. 2024. REST: Retrieval-based speculative decoding. In _Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_, pages 1582–1595, Mexico City, Mexico. Association for Computational Linguistics.
- Yuxuan Hu, Ke Wang, Xiaokang Zhang, Fanjin Zhang, Cuiping Li, Hong Chen, and Jing Zhang. 2025. SAM decoding: Speculative decoding via suffix automaton. In _Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pages 12187–12204, Vienna, Austria. Association for Computational Linguistics.
- Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. 2023. Efficient memory management for large language model serving with PagedAttention. In _Proceedings of the 29th Symposium on Operating Systems Principles_, SOSP ’23, pages 611–626, Koblenz, Germany. Association for Computing Machinery.
- Alan Chi-Man Lee, Wing-Sun Cheng, and Calvin Chun-Kit Chan. 2025. PROMTEC: Fast LLM inference decoding using prompt multi-lookup with template database and common sequences. In _Findings of the Association for Computational Linguistics: ACL 2025_, pages 6830–6842, Vienna, Austria. Association for Computational Linguistics.
- Yaniv Leviathan, Matan Kalman, and Yossi Matias. 2023. Fast inference from transformers via speculative decoding. In _Proceedings of the 40th International Conference on Machine Learning_, volume 202 of _ICML’23_, pages 19274–19286. PMLR.
- Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. 2024. EAGLE: Speculative sampling requires rethinking feature uncertainty. In _Proceedings of the 41st International Conference on Machine Learning_, volume 235 of _Proceedings of Machine Learning Research_, pages 28935–28948. PMLR.
- Jiehao Liang, Haihui Yang, Shiping Gao, and Xiaojun Quan. 2025. Edit-wise preference optimization for grammatical error correction. In _Proceedings of the 31st International Conference on Computational Linguistics_, pages 3401–3414, Abu Dhabi, UAE. Association for Computational Linguistics.
- Xiaoxuan Liu, Jiaxiang Yu, Jongseok Park, Ion Stoica, and Alvin Cheung. 2026. Speculative decoding: Performance or illusion? _Preprint_, arXiv:2601.11580.
- Arianna Masciolini, Andrew Caines, Orphée De Clercq, Joni Kruijsbergen, Murathan Kurfalı, Ricardo Muñoz Sánchez, Elena Volodina, and Robert Östling. 2025. The MultiGEC-2025 shared task on multilingual grammatical error correction at NLP4CALL. In _Proceedings of the 14th Workshop on Natural Language Processing for Computer Assisted Language Learning_, pages 1–33, Tallinn, Estonia. University of Tartu Library.
- Diane Nicholls, Andrew Caines, and Paula Buttery. 2024. The Write & Improve Corpus 2024: Error-annotated and CEFR-labelled essays by learners of English. Apollo – University of Cambridge Repository.
- Gabriele Oliaro, Zhihao Jia, Daniel Campos, and Aurick Qiao. 2025. SuffixDecoding: Extreme speculative decoding for emerging AI applications. _Preprint_, arXiv:2411.04975.
- Kostiantyn Omelianchuk, Andrii Liubonko, Oleksandr Skurzhanskyi, Artem Chernodub, Oleksandr Korniienko, and Igor Samokhin. 2024. Pillars of grammatical error correction: Comprehensive inspection of contemporary approaches in the era of large language models. In _Proceedings of the 19th Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2024)_, pages 17–33, Mexico City, Mexico. Association for Computational Linguistics.
- Apoorv Saxena. 2023. Prompt lookup decoding. https://github.com/apoorvumang/prompt-lookup-decoding/.
- Shwetha Somasundaram, Anirudh Phukan, and Apoorv Saxena. 2025. PLD+: Accelerating LLM inference by leveraging language model artifacts. In _Findings of the Association for Computational Linguistics: NAACL 2025_, pages 6090–6104, Albuquerque, New Mexico. Association for Computational Linguistics.
- Ryszard Staruch, Filip Grali´nski, and Daniel Dzienisiewicz. 2025. Adapting LLMs for minimal-edit grammatical error correction. In _Proceedings of the 20th Workshop on Innovative Use of NLP for Building Educational Applications (BEA 2025)_, pages 118–128, Vienna, Austria. Association for Computational Linguistics.
- Mitchell Stern, Noam Shazeer, and Jakob Uszkoreit. 2018. Blockwise parallel decoding for deep autoregressive models. In _Proceedings of the 32nd International Conference on Neural Information Processing Systems_, NIPS’18, pages 10107–10116, Red Hook, NY, USA. Curran Associates Inc.
- Xin Sun, Tao Ge, Furu Wei, and Houfeng Wang. 2021. Instantaneous grammatical error correction with shallow aggressive decoding. In _Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)_, pages 5937–5947, Online. Association for Computational Linguistics.
- Oleksiy Syvokon, Olena Nahorna, Pavlo Kuchmiichuk, and Nastasiia Osidach. 2023. UA-GEC: Grammatical error correction and fluency corpus for the Ukrainian language. In _Proceedings of the Second Ukrainian Natural Language Processing Workshop (UNLP)_, pages 96–102, Dubrovnik, Croatia. Association for Computational Linguistics.
- Jikai Wang, Zhenxu Tian, Juntao Li, Qingrong Xia, Xinyu Duan, Zhefeng Wang, Baoxing Huai, and Min Zhang. 2025. Alignment-augmented speculative decoding with alignment sampling and conditional verification. In _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing_, pages 6751–6763, Suzhou, China. Association for Computational Linguistics.
- Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. 2024. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In _Findings of the Association for Computational Linguistics: ACL 2024_, pages 7655–7671, Bangkok, Thailand. Association for Computational Linguistics.
- Minghao Yan, Saurabh Agarwal, and Shivaram Venkataraman. 2025. Decoding speculative decoding. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_, pages 6460–6473, Albuquerque, New Mexico. Association for Computational Linguistics.
- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, and 41 others. 2025. Qwen3 technical report. _Preprint_, arXiv:2505.09388.
- Nan Yang, Tao Ge, Liang Wang, Binxing Jiao, Daxin Jiang, Linjun Yang, Rangan Majumder, and Furu Wei. 2023. Inference with reference: Lossless acceleration of large language models. Technical Report MSR-TR-2023-17, Microsoft.
- Yao Zhao, Zhitian Xie, Chen Liang, Chenyi Zhuang, and Jinjie Gu. 2024. Lookahead: An inference acceleration framework for large language model with lossless generation accuracy. In _Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining_, KDD ’24, pages 6344–6355. Association for Computing Machinery.

## A Inference Details

Inference speed was measured by deploying each model as a serving endpoint with vllm serve and issuing benchmark requests against it with the vllm bench serve client. Since the client and server ran on the same machine or local network, network latency had no meaningful effect on the measured throughput.

The following prompt was used for both fine-tuning and inference:

Correct all language errors in the following text. Return only the corrected text. Text to correct: {source_text}

| Parameter | Value |
|---|---|
| --max-model-len | 10000 |
| --max-num-batched-tokens | 10000 |
| --max-num-seqs | 128 |
| --gpu-memory-utilization | 0.8 |
| --no-enable-prefix-caching | True |
| --language-model-only | Gemma4-12B only |
| --max_ngram_length | 5 |
| temperature | 0 |
| seed | 42 |
| max_new_tokens | 5000 |

Table 8: vllm serve launch parameters used to deploy the fine-tuned checkpoints in all experiments (throughput benchmarking and quality evaluation). max_ngram_length applies only to the N-gram and PAN-SD runs; autoregressive and quality-evaluation runs use no speculative config and no thinking. Generation-time settings (temperature/seed/max_new_tokens) are applied client-side by the benchmarking and evaluation scripts, not as vllm serve flags.

Table 8 shows the deployment parameters. We set the gpu-memory-utilization parameter to 0.8 because, for larger values of $k$ and batch size, benchmarking failed due to CUDA out-of-memory errors at higher gpu-memory-utilization values. We also disabled prefix caching due to repeated benchmarking runs. We use the default max_ngram_length of 5, as larger values yielded no measurable difference in speedup.

| Hyperparameter | Value |
|---|---|
| Epochs | 2 |
| Per-device batch size | 1 |
| Gradient accumulation steps | 8 |
| Learning rate | 2e-5 |
| LR scheduler | linear |
| Warmup steps | 5 |
| Optimizer | AdamW (8-bit) |
| Precision | bf16 |

Table 9: Fine-tuning hyperparameters, identical across all three fine-tuned models (Gemma4-12B, Qwen3-8B, Qwen3-0.6B) – full fine-tuning (no LoRA/PEFT).

## B Model training

We train our models using the hyperparameters listed in Table 9. We did not perform an extensive hyperparameter search, as the contribution of this work is the benchmarking of speculative decoding rather than achieving state-of-the-art accuracy on the individual datasets. The resulting models nevertheless achieve performance competitive with previously reported results.

| k | Setup | Rate % | Length | 1 | 4 | 16 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| – | Autoregressive | – | – | 51 | 192 | 618 | 1279 | 1668 |
| | PAN-SD n=1 | 85.2 | 5.26 | 211 (4.11×) | 668 (3.47×) | 1804 (2.92×) | 2948 (2.30×) | 3164 (1.90×) |
| | PAN-SD n=2 | 89.9 | 5.49 | 194 (3.77×) | 606 (3.15×) | 1679 (2.72×) | 2852 (2.23×) | 3147 (1.89×) |
| | PAN-SD n=3 | 91.1 | 5.55 | 178 (3.46×) | 552 (2.87×) | 1560 (2.52×) | 2747 (2.15×) | 3103 (1.86×) |
| 5 | N-gram n=1 | 78.6 | 4.93 | 205 (3.99×) | 653 (3.39×) | 1764 (2.86×) | 2912 (2.28×) | 3129 (1.88×) |
| | N-gram n=2 | 86.5 | 5.32 | 192 (3.73×) | 596 (3.10×) | 1639 (2.65×) | 2826 (2.21×) | 3128 (1.88×) |
| | N-gram n=3 | 89.4 | 5.47 | 178 (3.46×) | 556 (2.89×) | 1566 (2.53×) | 2775 (2.17×) | 3100 (1.86×) |
| | AD | 89.1 | 5.46 | 198 (3.86×) | 617 (3.21×) | 1686 (2.73×) | 2852 (2.23×) | 3151 (1.89×) |
| | PAN-SD n=1 | 75.5 | 8.53 | 314 (6.11×) | 902 (4.69×) | 2146 (3.47×) | 3030 (2.37×) | 3238 (1.94×) |
| | PAN-SD n=2 | 82.6 | 9.23 | 273 (5.31×) | 809 (4.20×) | 2055 (3.32×) | **3045** (2.38×) | **3285** (1.97×) |
| | PAN-SD n=3 | 84.3 | 9.40 | 240 (4.68×) | 725 (3.77×) | 1905 (3.08×) | 2909 (2.27×) | 3156 (1.89×) |
| 10 | N-gram n=1 | 66.3 | 7.62 | 298 (5.81×) | 858 (4.46×) | 2007 (3.25×) | 2833 (2.21×) | 3037 (1.82×) |
| | N-gram n=2 | 77.3 | 8.72 | 270 (5.25×) | 787 (4.09×) | 1973 (3.19×) | 2939 (2.30×) | 3176 (1.90×) |
| | N-gram n=3 | 81.6 | 9.16 | 240 (4.67×) | 710 (3.69×) | 1887 (3.05×) | 2878 (2.25×) | 3146 (1.89×) |
| | AD | 81.3 | 9.10 | 285 (5.55×) | 840 (4.36×) | 2089 (3.38×) | 3042 (2.38×) | 3257 (1.95×) |
| | PAN-SD n=1 | 60.7 | 12.97 | 405 (7.88×) | 1136 (5.90×) | **2272** (3.68×) | 2849 (2.23×) | 2996 (1.80×) |
| | PAN-SD n=2 | 69.9 | 14.78 | 334 (6.50×) | 970 (5.04×) | 2235 (3.62×) | 3023 (2.36×) | 3178 (1.91×) |
| | PAN-SD n=3 | 72.5 | 15.27 | 279 (5.42×) | 835 (4.34×) | 2058 (3.33×) | 2907 (2.27×) | 3075 (1.84×) |
| 20 | N-gram n=1 | 50.0 | 10.93 | 377 (7.33×) | 1068 (5.55×) | 2064 (3.34×) | 2599 (2.03×) | 2711 (1.63×) |
| | N-gram n=2 | 62.6 | 13.48 | 329 (6.41×) | 953 (4.95×) | 2145 (3.47×) | 2873 (2.25×) | 3005 (1.80×) |
| | N-gram n=3 | 68.2 | 14.63 | 279 (5.43×) | 825 (4.29×) | 2027 (3.28×) | 2871 (2.24×) | 3051 (1.83×) |
| | AD | 68.2 | 14.44 | 354 (6.90×) | 1019 (5.29×) | 2268 (3.67×) | 3002 (2.35×) | 3138 (1.88×) |
| | PAN-SD n=1 | 50.6 | 15.75 | **460** (8.95×) | **1248** (6.48×) | 2220 (3.59×) | 2706 (2.12×) | 2783 (1.67×) |
| | PAN-SD n=2 | 60.2 | 18.55 | 367 (7.14×) | 1031 (5.36×) | 2182 (3.53×) | 2826 (2.21×) | 2928 (1.76×) |
| | PAN-SD n=3 | 63.0 | 19.35 | 302 (5.87×) | 882 (4.58×) | 2006 (3.25×) | 2787 (2.18×) | 2924 (1.75×) |
| 30 | N-gram n=1 | 39.8 | 12.80 | 423 (8.24×) | 1147 (5.96×) | 1892 (3.06×) | 2319 (1.81×) | 2374 (1.42×) |
| | N-gram n=2 | 52.2 | 16.53 | 363 (7.06×) | 1010 (5.25×) | 2058 (3.33×) | 2646 (2.07×) | 2750 (1.65×) |
| | N-gram n=3 | 58.0 | 18.35 | 301 (5.86×) | 870 (4.52×) | 1966 (3.18×) | 2722 (2.13×) | 2852 (1.71×) |
| | AD | 58.3 | 18.00 | 392 (7.63×) | 1084 (5.63×) | 2222 (3.59×) | 2823 (2.21×) | 2941 (1.76×) |

Table 10: Gemma4-12B, UA-GEC. Each SD cell: output throughput (tok/s, mean over 2 runs, per-cell std < 1%) with speedup vs. the autoregressive baseline at the same batch size; best per column (over all setups and $k$) in **bold**. Acceptance rate/length are batch-invariant and reported once per setup.

| k | Setup | Rate % | Length | 1 | 4 | 16 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| – | Autoregressive | – | – | 89 | 341 | 1087 | 2269 | 2581 |
| | PAN-SD n=1 | 90.0 | 5.50 | 394 (4.42×) | 1239 (3.63×) | 3029 (2.79×) | 4173 (1.84×) | 4232 (1.64×) |
| | PAN-SD n=2 | 93.2 | 5.66 | 368 (4.12×) | 1149 (3.37×) | 2894 (2.66×) | 4088 (1.80×) | 4155 (1.61×) |
| | PAN-SD n=3 | 94.3 | 5.72 | 345 (3.87×) | 1080 (3.17×) | 2723 (2.51×) | 3968 (1.75×) | 4048 (1.57×) |
| 5 | N-gram n=1 | 83.8 | 5.19 | 376 (4.21×) | 1195 (3.50×) | 2941 (2.71×) | 4058 (1.79×) | 4097 (1.59×) |
| | N-gram n=2 | 89.5 | 5.48 | 361 (4.04×) | 1143 (3.35×) | 2836 (2.61×) | 3949 (1.74×) | 4016 (1.56×) |
| | N-gram n=3 | 92.1 | 5.60 | 340 (3.81×) | 1076 (3.16×) | 2727 (2.51×) | 3883 (1.71×) | 3987 (1.54×) |
| | AD | 93.1 | 5.66 | 361 (4.05×) | 1133 (3.32×) | 2804 (2.58×) | 3909 (1.72×) | 4005 (1.55×) |
| | standard SD | 96.6 | 5.83 | 77 (0.87×) | 291 (0.85×) | 1094 (1.01×) | 2475 (1.09×) | 2656 (1.03×) |
| | PAN-SD n=1 | 82.8 | 9.26 | 621 (6.96×) | 1870 (5.49×) | 3742 (3.44×) | 4835 (2.13×) | 4954 (1.92×) |
| | PAN-SD n=2 | 87.9 | 9.77 | 556 (6.23×) | 1677 (4.92×) | 3533 (3.25×) | 4633 (2.04×) | 4831 (1.87×) |
| | PAN-SD n=3 | 89.8 | 9.96 | 507 (5.68×) | 1545 (4.53×) | 3442 (3.17×) | 4610 (2.03×) | 4743 (1.84×) |
| 10 | N-gram n=1 | 73.9 | 8.38 | 587 (6.58×) | 1786 (5.24×) | 3598 (3.31×) | 4553 (2.01×) | 4673 (1.81×) |
| | N-gram n=2 | 82.5 | 9.25 | 548 (6.14×) | 1669 (4.89×) | 3496 (3.22×) | 4612 (2.03×) | 4788 (1.85×) |
| | N-gram n=3 | 86.6 | 9.66 | 498 (5.58×) | 1527 (4.48×) | 3406 (3.13×) | 4558 (2.01×) | 4686 (1.82×) |
| | AD | 87.8 | 9.76 | 546 (6.11×) | 1654 (4.85×) | 3542 (3.26×) | 4677 (2.06×) | 4825 (1.87×) |
| | standard SD | 93.6 | 10.36 | 70 (0.78×) | 257 (0.75×) | 959 (0.88×) | 2420 (1.07×) | 2801 (1.09×) |
| | PAN-SD n=1 | 71.1 | 15.07 | 898 (10.06×) | 2494 (7.32×) | 4280 (3.94×) | 5198 (2.29×) | **5298** (2.05×) |
| | PAN-SD n=2 | 78.5 | 16.54 | 773 (8.66×) | 2201 (6.46×) | 4158 (3.83×) | 5053 (2.23×) | 5205 (2.02×) |
| | PAN-SD n=3 | 81.4 | 17.10 | 665 (7.45×) | 1961 (5.75×) | 3932 (3.62×) | 4953 (2.18×) | 5070 (1.96×) |
| | N-gram n=1 | 59.3 | 12.82 | 826 (9.26×) | 2290 (6.72×) | 3842 (3.54×) | 4589 (2.02×) | 4681 (1.81×) |
| 20 | N-gram n=2 | 70.8 | 15.14 | 756 (8.47×) | 2149 (6.30×) | 3997 (3.68×) | 4901 (2.16×) | 5028 (1.95×) |
| | N-gram n=3 | 76.7 | 16.34 | 656 (7.35×) | 1928 (5.66×) | 3853 (3.55×) | 4889 (2.15×) | 5021 (1.95×) |
| | AD | 78.5 | 16.54 | 745 (8.35×) | 2144 (6.29×) | 4108 (3.78×) | 5033 (2.22×) | 5149 (1.99×) |
| | standard SD | 87.9 | 18.59 | 62 (0.70×) | 227 (0.67×) | 865 (0.80×) | 2202 (0.97×) | 2794 (1.08×) |
| | PAN-SD n=1 | 62.1 | 19.29 | **1092** (12.24×) | **2859** (8.39×) | **4289** (3.95×) | 5065 (2.23×) | 5149 (1.99×) |
| | PAN-SD n=2 | 70.7 | 21.83 | 908 (10.17×) | 2474 (7.26×) | 4274 (3.93×) | **5207** (2.30×) | 5287 (2.05×) |
| | PAN-SD n=3 | 74.2 | 22.86 | 761 (8.52×) | 2184 (6.41×) | 4107 (3.78×) | 5068 (2.23×) | 5181 (2.01×) |
| | N-gram n=1 | 49.6 | 15.77 | 989 (11.08×) | 2620 (7.69×) | 3826 (3.52×) | 4438 (1.96×) | 4526 (1.75×) |
| 30 | N-gram n=2 | 62.0 | 19.52 | 883 (9.90×) | 2381 (6.98×) | 3993 (3.68×) | 4869 (2.15×) | 4953 (1.92×) |
| | N-gram n=3 | 68.7 | 21.60 | 751 (8.41×) | 2132 (6.25×) | 3908 (3.60×) | 4819 (2.12×) | 4940 (1.91×) |
| | AD | 70.8 | 21.85 | 867 (9.72×) | 2380 (6.98×) | 4172 (3.84×) | 5092 (2.24×) | 5161 (2.00×) |
| | standard SD | 82.7 | 25.80 | 56 (0.62×) | 207 (0.61×) | 765 (0.70×) | 2009 (0.89×) | 2647 (1.03×) |

Table 11: Qwen3-8B, UA-GEC. Each SD cell: output throughput (tok/s, mean over 2 runs, per-cell std < 2%) with speedup vs. the autoregressive baseline at the same batch size; best per column (over all setups and $k$) in **bold**. Acceptance rate/length are batch-invariant and reported once per setup.

| k | Setup | Rate % | Length | 1 | 4 | 16 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| – | Autoregressive | – | – | 52 | 195 | 645 | 1456 | 1950 |
| | PAN-SD n=1 | 48.8 | 3.44 | 130 (2.52×) | 423 (2.17×) | **1230** (1.91×) | 2194 (1.51×) | 2433 (1.25×) |
| | PAN-SD n=2 | 62.3 | 4.12 | 109 (2.11×) | 366 (1.88×) | 1099 (1.70×) | 2205 (1.51×) | **2533** (1.30×) |
| | PAN-SD n=3 | 67.5 | 4.38 | 95 (1.85×) | 323 (1.66×) | 985 (1.53×) | 2064 (1.42×) | 2457 (1.26×) |
| 5 | N-gram n=1 | 42.1 | 3.10 | 122 (2.36×) | 399 (2.05×) | 1160 (1.80×) | 2094 (1.44×) | 2336 (1.20×) |
| | N-gram n=2 | 58.8 | 3.94 | 108 (2.09×) | 358 (1.84×) | 1062 (1.65×) | 2166 (1.49×) | 2497 (1.28×) |
| | N-gram n=3 | 66.0 | 4.30 | 95 (1.85×) | 326 (1.68×) | 1001 (1.55×) | 2082 (1.43×) | 2490 (1.28×) |
| | AD | 57.8 | 3.89 | 116 (2.26×) | 386 (1.98×) | 1142 (1.77×) | **2231** (1.53×) | 2530 (1.30×) |
| | PAN-SD n=1 | 32.7 | 4.25 | 149 (2.88×) | **456** (2.34×) | 1223 (1.90×) | 1913 (1.31×) | 2061 (1.06×) |
| | PAN-SD n=2 | 45.0 | 5.46 | 121 (2.35×) | 395 (2.03×) | 1145 (1.77×) | 2077 (1.43×) | 2335 (1.20×) |
| | PAN-SD n=3 | 50.7 | 6.03 | 103 (2.00×) | 348 (1.78×) | 1019 (1.58×) | 2032 (1.40×) | 2307 (1.18×) |
| 10 | N-gram n=1 | 27.1 | 3.71 | 137 (2.65×) | 419 (2.15×) | 1100 (1.70×) | 1728 (1.19×) | 1878 (0.96×) |
| | N-gram n=2 | 41.3 | 5.12 | 119 (2.30×) | 383 (1.96×) | 1097 (1.70×) | 1976 (1.36×) | 2244 (1.15×) |
| | N-gram n=3 | 48.7 | 5.87 | 102 (1.99×) | 341 (1.75×) | 993 (1.54×) | 1984 (1.36×) | 2277 (1.17×) |
| | AD | 40.7 | 5.04 | 131 (2.54×) | 420 (2.16×) | 1200 (1.86×) | 2046 (1.40×) | 2261 (1.16×) |
| | PAN-SD n=1 | 19.4 | 4.76 | 148 (2.87×) | 452 (2.32×) | 1064 (1.65×) | 1435 (0.99×) | 1522 (0.78×) |
| | PAN-SD n=2 | 28.3 | 6.47 | 118 (2.28×) | 379 (1.95×) | 1076 (1.67×) | 1736 (1.19×) | 1919 (0.98×) |
| | PAN-SD n=3 | 33.0 | 7.37 | 100 (1.94×) | 338 (1.73×) | 1015 (1.57×) | 1813 (1.25×) | 2031 (1.04×) |
| 20 | N-gram n=1 | 15.5 | 4.08 | 136 (2.63×) | 416 (2.13×) | 956 (1.48×) | 1280 (0.88×) | 1355 (0.69×) |
| | N-gram n=2 | 25.1 | 5.99 | 117 (2.27×) | 377 (1.94×) | 1061 (1.65×) | 1665 (1.14×) | 1816 (0.93×) |
| | N-gram n=3 | 30.7 | 7.13 | 100 (1.93×) | 333 (1.71×) | 1002 (1.55×) | 1776 (1.22×) | 1987 (1.02×) |
| | AD | 25.1 | 5.85 | 129 (2.50×) | 411 (2.11×) | 1110 (1.72×) | 1665 (1.14×) | 1801 (0.92×) |
| | PAN-SD n=1 | 13.9 | 4.91 | **150** (2.90×) | 448 (2.30×) | 923 (1.43×) | 1174 (0.81×) | 1227 (0.63×) |
| | PAN-SD n=2 | 20.5 | 6.79 | 119 (2.31×) | 383 (1.97×) | 1011 (1.57×) | 1527 (1.05×) | 1636 (0.84×) |
| | PAN-SD n=3 | 24.2 | 7.82 | 99 (1.93×) | 336 (1.72×) | 956 (1.48×) | 1581 (1.09×) | 1748 (0.90×) |
| 30 | N-gram n=1 | 10.7 | 4.19 | 136 (2.64×) | 400 (2.06×) | 765 (1.19×) | 990 (0.68×) | 1035 (0.53×) |
| | N-gram n=2 | 17.7 | 6.25 | 118 (2.28×) | 373 (1.92×) | 951 (1.47×) | 1402 (0.96×) | 1501 (0.77×) |
| | N-gram n=3 | 21.9 | 7.54 | 100 (1.94×) | 332 (1.71×) | 936 (1.45×) | 1541 (1.06×) | 1693 (0.87×) |
| | AD | 18.1 | 6.10 | 129 (2.50×) | 399 (2.05×) | 980 (1.52×) | 1411 (0.97×) | 1504 (0.77×) |

Table 12: Gemma4-12B, Falko-MERLIN. Each SD cell: output throughput (tok/s, mean over 2 runs, per-cell std < 1%) with speedup vs. the autoregressive baseline at the same batch size; best per column (over all setups and $k$) in **bold**. Acceptance rate/length are batch-invariant and reported once per setup.

| k | Setup | Rate % | Length | 1 | 4 | 16 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| – | Autoregressive | – | – | 90 | 349 | 1211 | 2970 | 3672 |
| | PAN-SD n=1 | 53.9 | 3.69 | 239 (2.67×) | 826 (2.37×) | **2327** (1.92×) | 3636 (1.22×) | **3922** (1.07×) |
| | PAN-SD n=2 | 66.7 | 4.33 | 196 (2.19×) | 695 (1.99×) | 2111 (1.74×) | **3653** (1.23×) | 3911 (1.07×) |
| | PAN-SD n=3 | 71.4 | 4.57 | 170 (1.90×) | 611 (1.75×) | 1903 (1.57×) | 3397 (1.14×) | 3802 (1.04×) |
| 5 | N-gram n=1 | 47.6 | 3.38 | 223 (2.49×) | 779 (2.23×) | 2186 (1.81×) | 3453 (1.16×) | 3711 (1.01×) |
| | N-gram n=2 | 63.2 | 4.16 | 196 (2.19×) | 687 (1.97×) | 2084 (1.72×) | 3506 (1.18×) | 3819 (1.04×) |
| | N-gram n=3 | 69.5 | 4.48 | 170 (1.90×) | 607 (1.74×) | 1894 (1.56×) | 3354 (1.13×) | 3779 (1.03×) |
| | AD | 62.2 | 4.11 | 208 (2.33×) | 723 (2.07×) | 2131 (1.76×) | 3596 (1.21×) | 3825 (1.04×) |
| | standard SD | 79.5 | 4.98 | 65 (0.72×) | 242 (0.69×) | 918 (0.76×) | 2700 (0.91×) | 3373 (0.92×) |
| | PAN-SD n=1 | 37.4 | 4.72 | 280 (3.13×) | 952 (2.73×) | 2313 (1.91×) | 3280 (1.10×) | 3552 (0.97×) |
| | PAN-SD n=2 | 50.0 | 5.96 | 221 (2.47×) | 767 (2.20×) | 2212 (1.83×) | 3447 (1.16×) | 3687 (1.00×) |
| | PAN-SD n=3 | 55.5 | 6.51 | 189 (2.11×) | 667 (1.91×) | 1977 (1.63×) | 3390 (1.14×) | 3644 (0.99×) |
| 10 | N-gram n=1 | 31.8 | 4.18 | 261 (2.92×) | 897 (2.57×) | 2149 (1.77×) | 3016 (1.02×) | 3270 (0.89×) |
| | N-gram n=2 | 46.2 | 5.61 | 220 (2.46×) | 770 (2.21×) | 2189 (1.81×) | 3417 (1.15×) | 3647 (0.99×) |
| | N-gram n=3 | 53.1 | 6.31 | 186 (2.08×) | 661 (1.89×) | 1953 (1.61×) | 3359 (1.13×) | 3641 (0.99×) |
| | AD | 45.4 | 5.52 | 240 (2.68×) | 832 (2.39×) | 2305 (1.90×) | 3445 (1.16×) | 3668 (1.00×) |
| | standard SD | 66.2 | 7.62 | 50 (0.56×) | 183 (0.52×) | 694 (0.57×) | 2000 (0.67×) | 2728 (0.74×) |
| | PAN-SD n=1 | 22.9 | 5.46 | 298 (3.33×) | **980** (2.81×) | 2097 (1.73×) | 2663 (0.90×) | 2796 (0.76×) |
| | PAN-SD n=2 | 32.6 | 7.33 | 231 (2.58×) | 814 (2.33×) | 2112 (1.74×) | 2984 (1.00×) | 3199 (0.87×) |
| | PAN-SD n=3 | 37.4 | 8.25 | 193 (2.15×) | 687 (1.97×) | 1968 (1.63×) | 3032 (1.02×) | 3229 (0.88×) |
| | N-gram n=1 | 18.7 | 4.72 | 274 (3.06×) | 886 (2.54×) | 1806 (1.49×) | 2309 (0.78×) | 2411 (0.66×) |
| 20 | N-gram n=2 | 29.0 | 6.77 | 229 (2.56×) | 795 (2.28×) | 2015 (1.66×) | 2855 (0.96×) | 3078 (0.84×) |
| | N-gram n=3 | 34.6 | 7.91 | 191 (2.13×) | 677 (1.94×) | 1910 (1.58×) | 2974 (1.00×) | 3216 (0.88×) |
| | AD | 29.0 | 6.62 | 252 (2.82×) | 864 (2.48×) | 2087 (1.72×) | 2880 (0.97×) | 3094 (0.84×) |
| | standard SD | 47.9 | 10.59 | 35 (0.39×) | 126 (0.36×) | 489 (0.40×) | 1386 (0.47×) | 1902 (0.52×) |
| | PAN-SD n=1 | 16.5 | 5.69 | **307** (3.43×) | 960 (2.75×) | 1767 (1.46×) | 2205 (0.74×) | 2271 (0.62×) |
| | PAN-SD n=2 | 24.0 | 7.80 | 237 (2.65×) | 798 (2.29×) | 1929 (1.59×) | 2625 (0.88×) | 2827 (0.77×) |
| | PAN-SD n=3 | 27.8 | 8.88 | 195 (2.17×) | 684 (1.96×) | 1847 (1.52×) | 2778 (0.94×) | 2967 (0.81×) |
| | N-gram n=1 | 13.1 | 4.89 | 280 (3.13×) | 863 (2.47×) | 1522 (1.26×) | 1905 (0.64×) | 1965 (0.54×) |
| 30 | N-gram n=2 | 20.8 | 7.17 | 233 (2.60×) | 777 (2.23×) | 1821 (1.50×) | 2464 (0.83×) | 2631 (0.72×) |
| | N-gram n=3 | 25.1 | 8.49 | 195 (2.18×) | 680 (1.95×) | 1807 (1.49×) | 2609 (0.88×) | 2815 (0.77×) |
| | AD | 21.2 | 7.00 | 257 (2.87×) | 850 (2.44×) | 1899 (1.57×) | 2481 (0.84×) | 2637 (0.72×) |
| | standard SD | 36.8 | 12.04 | 26 (0.29×) | 94 (0.27×) | 356 (0.29×) | 1018 (0.34×) | 1403 (0.38×) |

Table 13: Qwen3-8B, Falko-MERLIN. Each SD cell: output throughput (tok/s, mean over 2 runs, per-cell std < 1.5%) with speedup vs. the autoregressive baseline at the same batch size; best per column (over all setups and $k$) in **bold**. Acceptance rate/length are batch-invariant and reported once per setup.

| k | Setup | Rate % | Length | 1 | 4 | 16 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| – | Autoregressive | – | – | 52 | 196 | 656 | 1473 | 2002 |
| | PAN-SD n=1 | 67.2 | 4.36 | 182 (3.53×) | 595 (3.04×) | 1641 (2.50×) | **2718** (1.85×) | 2968 (1.48×) |
| | PAN-SD n=2 | 77.8 | 4.89 | 156 (3.02×) | 513 (2.62×) | 1472 (2.24×) | 2682 (1.82×) | 3001 (1.50×) |
| | PAN-SD n=3 | 81.3 | 5.06 | 137 (2.66×) | 452 (2.31×) | 1346 (2.05×) | 2631 (1.79×) | 2991 (1.49×) |
| 5 | N-gram n=1 | 60.4 | 4.02 | 170 (3.29×) | 559 (2.85×) | 1541 (2.35×) | 2613 (1.77×) | 2863 (1.43×) |
| | N-gram n=2 | 75.0 | 4.75 | 154 (2.98×) | 501 (2.56×) | 1418 (2.16×) | 2633 (1.79×) | 2992 (1.49×) |
| | N-gram n=3 | 79.9 | 5.00 | 137 (2.65×) | 456 (2.33×) | 1335 (2.04×) | 2605 (1.77×) | 2968 (1.48×) |
| | AD | 75.8 | 4.79 | 163 (3.16×) | 532 (2.72×) | 1518 (2.31×) | 2664 (1.81×) | **3005** (1.50×) |
| | PAN-SD n=1 | 52.0 | 6.16 | 238 (4.61×) | 719 (3.67×) | **1757** (2.68×) | 2570 (1.74×) | 2777 (1.39×) |
| | PAN-SD n=2 | 64.4 | 7.38 | 195 (3.77×) | 612 (3.12×) | 1677 (2.56×) | 2694 (1.83×) | 2962 (1.48×) |
| | PAN-SD n=3 | 68.9 | 7.83 | 163 (3.16×) | 536 (2.74×) | 1493 (2.28×) | 2597 (1.76×) | 2890 (1.44×) |
| 10 | N-gram n=1 | 44.4 | 5.44 | 216 (4.19×) | 647 (3.30×) | 1582 (2.41×) | 2349 (1.60×) | 2541 (1.27×) |
| | N-gram n=2 | 60.4 | 7.04 | 189 (3.67×) | 592 (3.02×) | 1609 (2.45×) | 2587 (1.76×) | 2857 (1.43×) |
| | N-gram n=3 | 66.7 | 7.67 | 162 (3.13×) | 520 (2.66×) | 1470 (2.24×) | 2550 (1.73×) | 2864 (1.43×) |
| | AD | 61.8 | 7.13 | 204 (3.96×) | 642 (3.28×) | 1721 (2.62×) | 2665 (1.81×) | 2915 (1.46×) |
| | PAN-SD n=1 | 35.5 | 7.86 | 264 (5.12×) | 784 (4.00×) | 1634 (2.49×) | 2126 (1.44×) | 2239 (1.12×) |
| | PAN-SD n=2 | 47.3 | 10.14 | 206 (3.99×) | 647 (3.30×) | 1643 (2.51×) | 2440 (1.66×) | 2609 (1.30×) |
| | PAN-SD n=3 | 52.4 | 11.11 | 167 (3.24×) | 546 (2.79×) | 1509 (2.30×) | 2400 (1.63×) | 2613 (1.31×) |
| 20 | N-gram n=1 | 28.5 | 6.69 | 238 (4.61×) | 713 (3.64×) | 1457 (2.22×) | 1898 (1.29×) | 1991 (0.99×) |
| | N-gram n=2 | 42.5 | 9.48 | 204 (3.94×) | 636 (3.24×) | 1608 (2.45×) | 2321 (1.58×) | 2488 (1.24×) |
| | N-gram n=3 | 48.9 | 10.77 | 168 (3.26×) | 544 (2.78×) | 1516 (2.31×) | 2395 (1.63×) | 2603 (1.30×) |
| | AD | 44.8 | 9.65 | 221 (4.29×) | 676 (3.45×) | 1663 (2.53×) | 2379 (1.61×) | 2567 (1.28×) |
| | PAN-SD n=1 | 26.9 | 8.59 | **282** (5.47×) | **810** (4.14×) | 1485 (2.26×) | 1857 (1.26×) | 1910 (0.95×) |
| | PAN-SD n=2 | 37.1 | 11.48 | 215 (4.17×) | 667 (3.40×) | 1575 (2.40×) | 2201 (1.49×) | 2320 (1.16×) |
| | PAN-SD n=3 | 41.8 | 12.78 | 173 (3.36×) | 555 (2.83×) | 1439 (2.19×) | 2202 (1.50×) | 2373 (1.19×) |
| 30 | N-gram n=1 | 20.8 | 7.20 | 248 (4.81×) | 707 (3.61×) | 1228 (1.87×) | 1549 (1.05×) | 1598 (0.80×) |
| | N-gram n=2 | 32.2 | 10.61 | 211 (4.09×) | 644 (3.29×) | 1465 (2.23×) | 1998 (1.36×) | 2132 (1.07×) |
| | N-gram n=3 | 37.9 | 12.32 | 174 (3.37×) | 554 (2.83×) | 1412 (2.15×) | 2138 (1.45×) | 2299 (1.15×) |
| | AD | 34.9 | 10.83 | 229 (4.43×) | 688 (3.51×) | 1554 (2.37×) | 2113 (1.43×) | 2245 (1.12×) |

Table 14: Gemma4-12B, Write & Improve 2024. Each SD cell: output throughput (tok/s, mean over 2 runs, per-cell std < 1%) with speedup vs. the autoregressive baseline at the same batch size; best per column (over all setups and $k$) in **bold**. Acceptance rate/length are batch-invariant and reported once per setup.

| k | Setup | Rate % | Length | 1 | 4 | 16 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| – | Autoregressive | – | – | 90 | 351 | 1244 | 3048 | 3747 |
| | PAN-SD n=1 | 68.6 | 4.43 | 312 (3.48×) | 1082 (3.08×) | 2912 (2.34×) | 4309 (1.41×) | 4690 (1.25×) |
| | PAN-SD n=2 | 79.0 | 4.95 | 266 (2.97×) | 930 (2.65×) | 2673 (2.15×) | 4297 (1.41×) | **4704** (1.26×) |
| | PAN-SD n=3 | 82.7 | 5.13 | 233 (2.60×) | 828 (2.35×) | 2479 (1.99×) | 4153 (1.36×) | 4550 (1.21×) |
| 5 | N-gram n=1 | 62.1 | 4.10 | 291 (3.25×) | 1016 (2.89×) | 2727 (2.19×) | 4086 (1.34×) | 4483 (1.20×) |
| | N-gram n=2 | 76.4 | 4.82 | 264 (2.95×) | 923 (2.63×) | 2634 (2.12×) | 4184 (1.37×) | 4595 (1.23×) |
| | N-gram n=3 | 81.4 | 5.07 | 232 (2.59×) | 821 (2.34×) | 2453 (1.97×) | 4148 (1.36×) | 4493 (1.20×) |
| | AD | 77.1 | 4.85 | 275 (3.08×) | 952 (2.71×) | 2673 (2.15×) | 4133 (1.36×) | 4572 (1.22×) |
| | standard SD | 88.5 | 5.43 | 70 (0.78×) | 260 (0.74×) | 992 (0.80×) | 2888 (0.95×) | 3669 (0.98×) |
| | PAN-SD n=1 | 53.7 | 6.33 | 412 (4.61×) | 1385 (3.94×) | 3064 (2.46×) | 4174 (1.37×) | 4517 (1.21×) |
| | PAN-SD n=2 | 66.2 | 7.56 | 330 (3.69×) | 1139 (3.24×) | 2959 (2.38×) | 4228 (1.39×) | 4617 (1.23×) |
| | PAN-SD n=3 | 71.0 | 8.04 | 279 (3.12×) | 976 (2.78×) | 2701 (2.17×) | 4171 (1.37×) | 4583 (1.22×) |
| 10 | N-gram n=1 | 46.3 | 5.63 | 379 (4.23×) | 1291 (3.67×) | 2852 (2.29×) | 3870 (1.27×) | 4214 (1.12×) |
| | N-gram n=2 | 62.3 | 7.22 | 327 (3.65×) | 1115 (3.17×) | 2946 (2.37×) | 4226 (1.39×) | 4587 (1.22×) |
| | N-gram n=3 | 68.8 | 7.88 | 275 (3.07×) | 967 (2.75×) | 2701 (2.17×) | 4153 (1.36×) | 4579 (1.22×) |
| | AD | 63.7 | 7.32 | 350 (3.91×) | 1199 (3.41×) | **3082** (2.48×) | **4317** (1.42×) | 4690 (1.25×) |
| | standard SD | 79.5 | 8.95 | 58 (0.65×) | 210 (0.60×) | 800 (0.64×) | 2309 (0.76×) | 3138 (0.84×) |
| | PAN-SD n=1 | 37.1 | 8.16 | 477 (5.33×) | 1532 (4.36×) | 2929 (2.36×) | 3712 (1.22×) | 3868 (1.03×) |
| | PAN-SD n=2 | 49.2 | 10.52 | 372 (4.15×) | 1277 (3.63×) | 2956 (2.38×) | 3949 (1.30×) | 4224 (1.13×) |
| | PAN-SD n=3 | 54.5 | 11.53 | 303 (3.38×) | 1071 (3.05×) | 2779 (2.23×) | 3904 (1.28×) | 4245 (1.13×) |
| | N-gram n=1 | 30.1 | 7.00 | 432 (4.83×) | 1354 (3.85×) | 2486 (2.00×) | 3194 (1.05×) | 3340 (0.89×) |
| 20 | N-gram n=2 | 44.4 | 9.86 | 368 (4.11×) | 1235 (3.51×) | 2822 (2.27×) | 3799 (1.25×) | 4091 (1.09×) |
| | N-gram n=3 | 51.1 | 11.21 | 301 (3.36×) | 1058 (3.01×) | 2717 (2.18×) | 3877 (1.27×) | 4224 (1.13×) |
| | AD | 46.6 | 10.01 | 397 (4.44×) | 1332 (3.79×) | 2963 (2.38×) | 3952 (1.30×) | 4239 (1.13×) |
| | standard SD | 65.0 | 14.00 | 45 (0.50×) | 159 (0.45×) | 608 (0.49×) | 1717 (0.56×) | 2488 (0.66×) |
| | PAN-SD n=1 | 28.3 | 8.96 | **517** (5.78×) | **1554** (4.42×) | 2571 (2.07×) | 3143 (1.03×) | 3250 (0.87×) |
| | PAN-SD n=2 | 38.9 | 11.97 | 393 (4.39×) | 1282 (3.65×) | 2758 (2.22×) | 3642 (1.19×) | 3871 (1.03×) |
| | PAN-SD n=3 | 44.0 | 13.37 | 315 (3.52×) | 1081 (3.08×) | 2666 (2.14×) | 3685 (1.21×) | 3978 (1.06×) |
| | N-gram n=1 | 22.0 | 7.57 | 460 (5.13×) | 1374 (3.91×) | 2190 (1.76×) | 2706 (0.89×) | 2792 (0.75×) |
| 30 | N-gram n=2 | 33.9 | 11.10 | 383 (4.28×) | 1241 (3.53×) | 2628 (2.11×) | 3424 (1.12×) | 3605 (0.96×) |
| | N-gram n=3 | 39.9 | 12.94 | 313 (3.50×) | 1069 (3.04×) | 2558 (2.06×) | 3466 (1.14×) | 3739 (1.00×) |
| | AD | 36.5 | 11.29 | 418 (4.68×) | 1345 (3.83×) | 2768 (2.23×) | 3582 (1.17×) | 3777 (1.01×) |
| | standard SD | 54.1 | 17.22 | 35 (0.40×) | 123 (0.35×) | 470 (0.38×) | 1374 (0.45×) | 2006 (0.54×) |

Table 15: Qwen3-8B, Write & Improve 2024. Each SD cell: output throughput (tok/s, mean over 2 runs, per-cell std < 1.5%) with speedup vs. the autoregressive baseline at the same batch size; best per column (over all setups and $k$) in **bold**. Acceptance rate/length are batch-invariant and reported once per setup.
