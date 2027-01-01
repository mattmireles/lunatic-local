# Dating the Model: Hidden Dates in System Prompts Affect LLM Evaluation

> **Paper metadata**
>
> - **Authors:** Mario Sanz-Guerrero, Minh Duc Bui, Manuel Mager, Katharina von der Wense
> - **Published:** 2026; first posted to arXiv 2026-09-29
> - **Venue:** Proceedings of the 15th International Joint Conference on Natural Language Processing and the 5th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics (Volume 2: Short Papers)
> - **Identifier:** `DOI 10.18653/2026.aacl-short.39; arXiv:2609.36931v1`
> - **Source URL:** https://doi.org/10.18653/2026.aacl-short.39
> - **Edition:** doi:10.18653/2026.aacl-short.39+arxiv:2609.36931v1
> - **Ingest source:** `README/Papers/pdfs/2026-sanz-guerrero-dating-model-hidden-dates-system-prompts.pdf`
> - **PDF SHA-256:** `674f9eee44a3a22b994b3877c8a6f58f33acdc76f3480afb16b2954f98e240d2`
> - **Evidence Digest:** `a96988d4caa262461206d78d9425ebe546176d3d2d3ffb31536b14d584b764ea`
> - **Ingested:** 2027-01-01
> - **Transcription method:** pymupdf4llm + clean-pdf-http.py (accounts/fireworks/routers/deepseek-v4p1-flash-1214-ultrafast, gated by check-cleanup.py)

## Related repository material

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

# Dating the Model: Hidden Dates in System Prompts Affect LLM Evaluation

**Mario Sanz-Guerrero**<sup>1</sup> **Minh Duc Bui**<sup>1</sup> **Manuel Mager**<sup>2</sup> **Katharina von der Wense**<sup>1</sup><sup>_,_3</sup>

1Johannes Gutenberg University Mainz, Germany

2Universidad Iberoamericana, Mexico

3University of Colorado Boulder, USA

msanz@uni-mainz.de

## Abstract

Reproducibility is essential for scientific research, yet prior work shows that LLM outputs vary with hardware and batching. We identify an overlooked factor: the hidden injection of the current date into system prompts, which users cannot control and which changes every day. Across 9 recent LLMs and 6 datasets spanning multiple-choice QA (MCQA), math reasoning, code generation, and machine translation, performance varies _solely_ with the current date, with deltas of up to 6% on MCQA, 14% on math reasoning, 7% on code generation, and 2.84 BLEU on machine translation. Model rankings also shift, affecting leaderboards. This date effect exceeds other sources of non-determinism, such as batch size and numerical precision. Standard prompting techniques – chain-of-thought and few-shot prompting – do not reduce the sensitivity; chain-of-thought even amplifies it. Our findings underscore the need for careful evaluation protocols to ensure reproducibility and fair comparisons in LLM research.

## 1 Introduction

The rapid progress of large language models (LLMs) requires careful benchmarking, but reproducibility – a crucial aspect of scientific research – is hindered by the non-determinism<sup>1</sup> of LLM outputs. Prior work attributes this to factors such as inference batch size, numerical precision, and hardware (He and Lab, 2025; Yuan et al., 2025).

In this paper, we identify and analyze a so-far overlooked source of non-determinism: the hidden injection of the current date into the system prompt. Since this information is time-varying, a critical question arises: _do evaluations fluctuate on different days, even with identical settings?_ Figure 1 illustrates this phenomenon.

> 1We adopt this term to align with the literature, though technically speaking, determinism is achievable under identical configurations. See Appendix A for a detailed discussion.

(a) GPT-5.1 knows today’s date, even though the date is not included in the user-controllable prompt (represented in blue).

# MMLU Leaderboard

- **<u>June 26, 2024 June 27, 2024</u>**

- 🏆 **1.** Qwen3-Next (80B) GPT-OSS (120B) 🥈 **2.** GPT-OSS (120B) Qwen3-Next (80B) 🥉 **3.** GPT-OSS (20B) Llama 3.1 (70B) **4.** Phi-4 (14B) GPT-OSS (20B) **5.** Llama 3.1 (70B) Phi-4 (14B)

(b) Top-5 models on MMLU on two consecutive dates: changing only the date reorders the leaderboard.

Figure 1: The performance of LLMs on standard benchmarks varies solely by changing the current date, which is usually hidden from users in the system prompt.

Across 9 recent LLMs and 6 standard benchmarks spanning four tasks, we observe accuracy variations up to 6% on multiple-choice QA (MCQA) _just_ from changing the date, and model rankings reorder accordingly (Figure 1b). The effect is even larger on language-generation tasks, reaching 14% on math reasoning, 7% on code generation, and 2.84 BLEU on machine translation. This date effect is larger than other known sources of non-determinism, such as batch size and numerical precision. Common prompting techniques do not remove it either: neither chain-of-thought nor few-shot prompting reduces the sensitivity, and chain-of-thought even makes it worse. Our findings underscore the need for evaluation protocols that account for hidden prompt metadata to ensure reproducibility and fair comparisons in LLM research.

## 2 Related Work

There is a growing body of work studying nondeterminism in LLM evaluations and its implications for reproducibility. Recent studies highlight that LLM benchmarks are highly sensitive to configuration choices. Song et al. (2025) and Atil et al. (2025) report that even “deterministic” greedy decoding yields unstable results, while Hochlehnert et al. (2025) find that reasoning performance fluctuates widely based on subtle implementation details, including random seeds, prompt structure, and decoding hyperparameters like temperature. Sclar et al. (2024) and Sanz-Guerrero et al. (2025) show that minor changes to prompt formatting (e.g., separators or spacing) substantially affect model performance. At the system level, Yuan et al. (2025) and He and Lab (2025) show that inference batch size, numerical precision, and hardware differences introduce variability in LLM outputs due to floating-point arithmetic errors. Prior work largely attributes non-determinism to batching, hardware, or prompt formatting; we identify a distinct source of variance: the hidden, time-varying insertion of the current date into system prompts.

evaluate on GSM8K (Cobbe et al., 2021) math reasoning, where the model produces a step-by-step solution and we grade the final number. However, GSM8K still reduces evaluation to a single extracted number, so we further test code generation on HumanEval (Chen et al., 2021), where the model writes a complete Python function that we run against unit tests (i.e., correctness depends on the whole generated program). Finally, to test the effect when the _full_ output is evaluated, we run all models on machine translation (MT) with three pairs from WMT (English to German, Finnish, and Czech; Bojar et al., 2016).

**Models** We evaluate 9 recent LLMs from various families, sizes and capabilities: Llama 3.1 Instruct (8B & 70B; Grattafiori et al., 2024), Gemma 3 Instruct (4B & 27B; Gemma Team et al., 2025), Qwen3 (4B; Yang et al., 2025), Qwen3-Next (80B; Qwen Team, 2025), Phi-4 (14B; Abdin et al., 2024), and GPT-OSS (20B & 120B; OpenAI et al., 2025).

**Evaluation** For MCQA, we report accuracy and calibration. Calibration is measured via expected calibration error (ECE; Pakdaman Naeini et al., 2015), the weighted absolute gap between accuracy and confidence across _M_ = 10 equal-width bins (see Appendix C.1 for the formula). For GSM8K, we report accuracy; for HumanEval, we report pass@1; and, for MT, we use BLEU (Papineni et al., 2002) and chrF (Popovi´c, 2015).

## 3 Experimental Setup

**Prompts** To isolate the effect of the current date – a detail often hidden from users – we use identical prompts for all models, changing _only_ the date in the system prompt and keeping the rest of the configuration fixed and deterministic (see Appendix C for details). We sweep dates from January 1 to December 31, 2024, covering a representative year during which LLMs were rapidly developed, improved, and benchmarked.

**Datasets** We use standard datasets commonly reported in new model releases. For multiplechoice QA, we experiment on MMLU (Hendrycks et al., 2021), GPQA (Rein et al., 2024), and ARCChallenge (Clark et al., 2018). We verify that none of the questions are time-dependent to avoid confounding factors (see Appendix D). In MCQA, the prediction comes from the probability of a single answer token, which gives the date only a small surface to act on. To test whether the effect grows when the model generates longer outputs, we also

## 4 Results

**MCQA Results Vary with Date Changes** Figure 2 summarizes accuracy and ECE across dates in 2024 for the top-5 models on MMLU (full results in Appendix E). Although the current date should be irrelevant, both accuracy and calibration vary substantially with it, and model rankings reorder (see Figure 1b). Table 1 reports the worst-to-best accuracy delta across models and datasets. Differences reach up to 6%, which is substantial given that the _only_ changing factor is the current date in the system prompt and all questions are timeindependent (see Appendix D).

**The Effect Is Larger for Reasoning Tasks** The GSM8K column of Table 2 shows deltas larger than on MCQA – 7.75% on average vs. 2.52% in Table 1. Even the largest models are affected, so scale does not protect against the effect. This matches the mechanism we investigate further in Section 5.3: longer autoregressive generations give the date

Figure 2: Accuracy (top) and ECE (bottom) across different dates in 2024 for the top-5 models on MMLU.

| Model            | MMLU | GPQA | ARC-C | Avg. |
| ---------------- | ---- | ---- | ----- | ---- |
| Llama 3.1 (8B)   | 2.11 | 4.53 | 2.01  | 2.88 |
| Llama 3.1 (70B)  | 2.46 | 3.54 | 0.67  | 2.22 |
| Gemma 3 (4B)     | 1.75 | 3.03 | 1.87  | 2.22 |
| Gemma 3 (27B)    | 1.38 | 4.04 | 1.01  | 2.14 |
| Qwen3 (4B)       | 2.46 | 2.53 | 1.34  | 2.11 |
| Qwen3-Next (80B) | 2.11 | 2.43 | 1.01  | 1.85 |
| Phi-4 (14B)      | 1.40 | 3.51 | 0.33  | 1.75 |
| GPT-OSS (20B)    | 3.49 | 4.55 | 2.34  | 3.46 |
| GPT-OSS (120B)   | 3.51 | 6.06 | 2.53  | 4.03 |
| Average          | 2.30 | 3.80 | 1.46  | 2.52 |

Table 1: Difference in accuracy (delta) from the worst to the best date in 2024 across models and datasets.

prefix repeated opportunities to bias intermediate tokens, and these perturbations cascade into different final answers. Since reasoning benchmarks like GSM8K are central to current leaderboards, deltas of this magnitude make accuracy reported on different days difficult to compare.

**Execution-Graded Code Still Shifts** The HumanEval column of Table 2 shows the same pattern for code generation. Pass@1 changes by 4.81% on average just from the date, and by up to 7.32% for the most affected models. This is notable because code is graded by running it against unit tests, so the metric is objective and does not depend on the surface form of the output. Even so, the date still moves the results, so the effect reaches a very different task with a strict, execution-based metric.

**The Effect Holds for Full-Output Metrics** The right part of Table 2 shows that the effect persists for MT, with average deltas of up to 1.88 BLEU and 1.33 chrF. Since the setup is fully deterministic, this variability is attributable solely to the hidden date. This is not a small effect in MT, where progress is often reported in fractions of a BLEU point. Together with GSM8K and HumanEval, this shows the effect is not an MCQA artifact but a general property of LLM evaluation under hidden, time-varying prompt metadata.

## 5 Analysis

### 5.1 No Date Is Consistently Better

Figure 2 shows no obvious pattern in which dates help or hurt, so we analyze this systematically on MCQA (Table 3). We test three patterns: (i) a _trend over the year_ , via the Spearman correlation between the date and accuracy for each of the 27 model–dataset combinations (9 models _×_ 3 datasets); (ii) an effect _shared across datasets_ , via the Pearson correlation between the accuracies across dates of the same model on two datasets (9 models _×_ 3 dataset pairs = 27 comparisons); and (iii) an effect _shared across models_ , via the Pearson correlation between the accuracies across dates of two models on the same dataset (36 model pairs _×_ 3 datasets = 108 comparisons). A correlation near zero means no pattern. For (ii) and (iii), we also report how often a date moves both accuracies in the same direction, i.e., both above or both below their yearly average, where 50% corresponds to chance.

We observe no consistent pattern. Over time, the correlation between date and accuracy is close to zero for most model–dataset combinations (median 0.02), with no common direction. Across datasets and across models, correlations are also centered at zero, and a date moves both accuracies in the same direction on only 51% of dates – what we expect by chance. This holds even for models of the same family, which share the tokenizer and chat template. Hence, there is no “good” date to fix for evaluation: the date acts as noise specific to each model and dataset.

|                  | GSM8K | HumanEval | WMT (en →de) |       | WMT (en →fi) |       | WMT (en →cs) |       |
| ---------------- | ----- | --------- | ------------ | ----- | ------------ | ----- | ------------ | ----- |
| Model            | ∆Acc. | ∆pass@1   | ∆BLEU        | ∆chrF | ∆BLEU        | ∆chrF | ∆BLEU        | ∆chrF |
| Llama 3.1 (8B)   | 9.85  | 7.32      | 1.66         | 1.13  | 1.79         | 1.52  | 1.82         | 1.42  |
| Llama 3.1 (70B)  | 7.58  | 5.49      | 1.58         | 1.07  | 1.71         | 1.46  | 1.76         | 1.36  |
| Gemma 3 (4B)     | 8.33  | 6.71      | 1.57         | 1.15  | 1.64         | 1.11  | 1.68         | 1.22  |
| Gemma 3 (27B)    | 3.03  | 3.66      | 1.58         | 0.96  | 1.38         | 0.91  | 1.90         | 1.06  |
| Qwen3 (4B)       | 6.06  | 2.44      | 1.34         | 0.95  | 1.39         | 1.38  | 1.88         | 1.30  |
| Qwen3-Next (80B) | 4.55  | 1.83      | 1.28         | 0.90  | 1.31         | 1.29  | 1.77         | 1.21  |
| Phi-4 (14B)      | 3.03  | 1.83      | 0.47         | 0.27  | 0.47         | 0.45  | 0.58         | 0.38  |
| GPT-OSS (20B)    | 12.88 | 7.32      | 2.35         | 1.40  | 1.91         | 1.77  | 2.66         | 1.91  |
| GPT-OSS (120B)   | 14.42 | 6.71      | 2.52         | 1.56  | 2.14         | 1.93  | 2.84         | 2.08  |
| Average          | 7.75  | 4.81      | 1.59         | 1.04  | 1.53         | 1.31  | 1.88         | 1.33  |

Table 2: Worst-to-best date delta in 2024 across models on open-ended generation tasks: accuracy on GSM8K, pass@1 on HumanEval, and BLEU and chrF on 3 WMT language pairs (English to German, Finnish, and Czech).

| Pattern             | N   | Median | Range         | Same dir. |
| ------------------- | --- | ------ | ------------- | --------- |
| Trend over the year | 27  | 0.02   | [−0.40, 0.53] | –         |
| Across datasets     | 27  | −0.03  | [−0.16, 0.15] | 51%       |
| Across models       | 108 | 0.01   | [−0.17, 0.25] | 51%       |

Table 3: Correlation between the date and accuracy (trend over the year; Spearman), and between the accuracies across dates of the same model on two datasets or of two models on the same dataset (Pearson), on MCQA. _N_ : number of model–dataset combinations (trend) or compared pairs. _Same dir._ : share of dates where both accuracies are above or both below their yearly average (50% = chance).

### 5.2 The Effect Reaches Proprietary Models

To validate our findings on a proprietary model, we evaluate GPT-5.1<sup>2</sup> over one week (December 3–9, 2025) on our MCQA datasets. We leave the system prompt empty – the date is injected server-side (see Figure 1a) – set the temperature to 0, and disable reasoning.<sup>3</sup> Figure 3 shows that GPT-5.1 is also affected, with variations of up to 4% (on GPQA).

> 2Specific checkpoint: gpt-5.1-2025-11-13.

> 3We run each date twice and obtain identical scores in all 42 runs (7 days _×_ 3 datasets _×_ 2 repetitions), which strongly suggests that the model is deterministic at a fixed date. Therefore, the variation we report comes from the date change.

Figure 3: Accuracy deviation across different dates for GPT-5.1. The 0.0 line represents the average accuracy over the week for each dataset.

### 5.3 Chain-of-Thought Amplifies Date Sensitivity

MCQA is typically evaluated by reading the answer from the next-token probability (Gao et al., 2024), an efficient but, as we have shown, date-sensitive setup. We further test whether chain-of-thought (CoT) prompting (Wei et al., 2022) mitigates this, as explicit step-by-step reasoning could ground the model and reduce the influence of superficial metadata. We evaluate Llama 3.1 (8B) with CoT on MMLU across all dates in 2024.

Contrary to our hypothesis, Figure 4 shows that CoT _amplifies_ the date sensitivity. We observe that the date affects the selection of initial CoT tokens, and, due to the autoregressive nature of LLMs, these small perturbations cascade into different reasoning paths and different final answers. So open-ended generation gives the date even more surface to act as a confounder.

### 5.4 Few-Shot Learning Does Not Help Either

Few-shot prompting is another plausible mitigation: task examples could ground the model and reduce the unintentional influence of the date. However, with 5-shot prompting (Table 4), the gaps persist across all models, with an average accuracy delta of 2.27% (vs. 2.52% zero-shot).

Figure 4: Comparison of accuracy across different dates in 2024 for Llama 3.1 (8B) on MMLU using zero-shot prompting vs. chain-of-thought prompting.

| Model            | MMLU | GPQA | ARC-C | Avg. |
| ---------------- | ---- | ---- | ----- | ---- |
| Llama 3.1 (8B)   | 2.81 | 5.05 | 2.35  | 3.40 |
| Llama 3.1 (70B)  | 1.40 | 5.56 | 1.01  | 2.66 |
| Gemma 3 (4B)     | 2.46 | 3.54 | 1.34  | 2.45 |
| Gemma 3 (27B)    | 0.70 | 1.52 | 0.67  | 0.96 |
| Qwen3 (4B)       | 1.75 | 3.03 | 1.43  | 2.07 |
| Qwen3-Next (80B) | 1.75 | 3.54 | 1.34  | 2.21 |
| Phi-4 (14B)      | 1.40 | 2.02 | 0.31  | 1.24 |
| GPT-OSS (20B)    | 2.11 | 2.53 | 0.67  | 1.77 |
| GPT-OSS (120B)   | 3.51 | 4.55 | 3.02  | 3.69 |
| Average          | 1.99 | 3.48 | 1.35  | 2.27 |

Table 4: Difference in accuracy (delta) from the worst to the best date in 2024 across models and datasets using 5-shot prompting.

### 5.5 Comparison Against Other Sources of Non-Determinism

To assess how the date impact compares in magnitude to other sources of non-determinism in LLM evaluations, we benchmark it against the factors highlighted in prior work (He and Lab, 2025; Yuan et al., 2025; Zheng et al., 2024; Pezeshkpour and Hruschka, 2024): inference batch size (1–128 in powers of 2), numerical precision (BF16, FP16, FP32), GPU model (A100, A40, RTX4090), and option order (5 random permutations per question). All runs use Llama 3.1 (8B) on MMLU and an A100 (except for comparing GPUs). We quantify variation via the coefficient of variation (CV; standard deviation over mean) of accuracy and ECE, which normalizes by the mean and puts all sources on a comparable scale.

Table 5 shows that, while batch size, numerical precision, and hardware do introduce variability, their effect is consistently smaller than that of the date. Option order – a well-known source of non-determinism (Zheng et al., 2024; Pezeshkpour and Hruschka, 2024) – is comparable in magnitude to the date effect.

| Source of Variation                       | Acc.  | ECE   |
| ----------------------------------------- | ----- | ----- |
| Current Date [Jan 1 – Dec 31]             | 0.78% | 2.56% |
| Batch Size [1, 2, 4, 8, . . . , 128]      | 0.61% | 2.00% |
| Num. Precision [BF16, FP16, FP32]         | 0.52% | 2.54% |
| GPU Model [A100, A40, RTX4090]            | 0.48% | 1.60% |
| Option Order [5 random permutations]      | 0.75% | 3.12% |
| System Instruction [6 different wordings] | 0.78% | 3.54% |

Table 5: Coefficient of variation (CV) of accuracy and ECE from different sources of non-determinism using Llama 3.1 (8B) on MMLU.

### 5.6 Other Variations in the System Prompt

One possible reason for the date sensitivity is that the system prompt might be fixed during supervised fine-tuning (SFT) and reinforcement learning from human feedback (RLHF), making the model brittle to any slight modification. To test this, we vary the system prompt’s wording across six versions (see Appendix C.4). The last row of Table 5 shows that the resulting variation has the same accuracy CV as the date effect (0.78%). The hidden, dynamic change of the current date has an impact on model behavior similar to that of intentional prompt engineering. This supports the hypothesis that the model is sensitive to any system-prompt change, and the date is such a change – except that it happens without the user’s knowledge.

## 6 Conclusion

We identify a critical, often overlooked source of non-determinism in LLM evaluation: the hidden injection of the current date into system prompts. Across 9 models, 6 datasets, and four tasks, this dynamic metadata alters model performance and reshuffles leaderboard rankings, surpassing the variance introduced by other system-level factors such as batch size or numerical precision. The effect is larger for language-generation tasks: up to 6% accuracy on MCQA, 14% accuracy on math reasoning, 7% pass@1 on code generation, and 2.84 BLEU on machine translation. Neither CoT nor few-shot prompting reduces this sensitivity; CoT in fact amplifies it. In practice, we recommend removing the date from the chat template when possible while keeping the rest of the template unchanged, or otherwise fixing the date and reporting it alongside the results. These findings highlight the fragility of current benchmarking protocols and the necessity of accounting for hidden prompt metadata to ensure reproducibility.

## Limitations

Our study shows that the injection of the current date into system prompts can significantly affect LLM evaluation results, highlighting a critical source of non-determinism which is dynamic over time. However, our experiments are limited to a select set of models and datasets, and our proprietarymodel evaluation is limited to GPT-5.1 over one week. Further research is needed to generalize these findings across a broader range of LLMs and tasks. To keep the scope (and costs) manageable, we cover four representative evaluation tasks – multiple-choice QA, math reasoning (GSM8K), code generation (HumanEval), and machine translation – since our experimental setup requires 365 runs (per model, per dataset) to cover all dates in a year. Other open-ended tasks such as dialogue or summarization remain to be studied. We also inject the date in a fixed format and at a fixed position in the prompt and vary it within 2024; sensitivity to other formats, positions, or years remains to be explored.

## Acknowledgments

This work was supported by the Carl Zeiss Foundation through the MAINCE and TOPML projects (grant numbers P2022-08-009 and P2021-02-014).

## References

- Marah Abdin, Jyoti Aneja, Harkirat Behl, Sébastien Bubeck, Ronen Eldan, Suriya Gunasekar, Michael Harrison, Russell J. Hewett, Mojan Javaheripi, Piero Kauffmann, James R. Lee, Yin Tat Lee, Yuanzhi Li, Weishung Liu, Caio C. T. Mendes, Anh Nguyen, Eric Price, Gustavo de Rosa, Olli Saarikivi, and 8 others. 2024. Phi-4 technical report. _Preprint_ , arXiv:2412.08905.

- Berk Atil, Sarp Aykent, Alexa Chittams, Lisheng Fu, Rebecca J. Passonneau, Evan Radcliffe, Guru Rajan Rajagopal, Adam Sloan, Tomasz Tudrej, Ferhan Ture, Zhe Wu, Lixinyu Xu, and Breck Baldwin. 2025. Non-determinism of “deterministic” LLM settings. _Preprint_ , arXiv:2408.04667.

- Ondˇrej Bojar, Rajen Chatterjee, Christian Federmann, Yvette Graham, Barry Haddow, Matthias Huck, Antonio Jimeno Yepes, Philipp Koehn, Varvara Logacheva, Christof Monz, Matteo Negri, Aurélie Névéol, Mariana Neves, Martin Popel, Matt Post, Raphael Rubino, Carolina Scarton, Lucia Specia, Marco Turchi, and 2 others. 2016. Findings of the 2016 conference on machine translation. In _Proceedings of the First Conference on Machine Translation: Volume 2, Shared Task Papers_ , pages 131–198, Berlin, Germany. Association for Computational Linguistics.

- Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, and 39 others. 2021. Evaluating large language models trained on code. _Preprint_ , arXiv:2107.03374.

- Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. 2018. Think you have solved question answering? Try ARC, the AI2 reasoning challenge. _Preprint_ , arXiv:1803.05457.

- Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. 2021. Training verifiers to solve math word problems. _Preprint_ , arXiv:2110.14168.

- Leo Gao, Jonathan Tow, Baber Abbasi, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Alain Le Noac’h, Haonan Li, Kyle McDonell, Niklas Muennighoff, Chris Ociepa, Jason Phang, Laria Reynolds, Hailey Schoelkopf, Aviya Skowron, Lintang Sutawika, and 5 others. 2024. The language model evaluation harness. Zenodo.

- Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, Louis Rouillard, Thomas Mesnard, Geoffrey Cideron, Jean bastien Grill, Sabela Ramos, Edouard Yvinec, Michelle Casbon, Etienne Pot, Ivo Penchev, and 197 others. 2025. Gemma 3 technical report. _Preprint_ , arXiv:2503.19786.

- Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad AlDahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, Amy Yang, Angela Fan, Anirudh Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, Archie Sravankumar, Artem Korenev, Arthur Hinsvark, and 542 others. 2024. The Llama 3 herd of models. _Preprint_ , arXiv:2407.21783.

- Horace He and Thinking Machines Lab. 2025. Defeating nondeterminism in LLM inference. _Thinking Machines Lab: Connectionism_ .

- Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. 2021. Measuring massive multitask language understanding. In _International Conference on Learning Representations_ .

- Andreas Hochlehnert, Hardik Bhatnagar, Vishaal Udandarao, Samuel Albanie, Ameya Prabhu, and Matthias Bethge. 2025. A sober look at progress in language model reasoning: Pitfalls and paths to reproducibility. In _Second Conference on Language Modeling_ .

- OpenAI, Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K. Arora, Yu Bai, Bowen Baker, Haiming Bao, Boaz Barak, Ally Bennett, Tyler Bertao, Nivedita Brett, Eugene Brevdo, Greg Brockman, Sebastien Bubeck, Che Chang, and 107 others. 2025. gpt-oss-120b & gpt-oss-20b model card. _Preprint_ , arXiv:2508.10925.

- Mahdi Pakdaman Naeini, Gregory Cooper, and Milos Hauskrecht. 2015. Obtaining well calibrated probabilities using Bayesian binning. _Proceedings of the AAAI Conference on Artificial Intelligence_ , 29(1).

- Kishore Papineni, Salim Roukos, Todd Ward, and WeiJing Zhu. 2002. Bleu: a method for automatic evaluation of machine translation. In _Proceedings of the 40th Annual Meeting of the Association for Computational Linguistics_ , pages 311–318, Philadelphia, Pennsylvania, USA. Association for Computational Linguistics.

- Pouya Pezeshkpour and Estevam Hruschka. 2024. Large language models sensitivity to the order of options in multiple-choice questions. In _Findings of the Association for Computational Linguistics: NAACL 2024_ , pages 2006–2017, Mexico City, Mexico. Association for Computational Linguistics.

- Tiago Pimentel and Clara Meister. 2024. How to compute the probability of a word. In _Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing_ , pages 18358–18375, Miami, Florida, USA. Association for Computational Linguistics.

- Maja Popovi´c. 2015. chrF: character n-gram F-score for automatic MT evaluation. In _Proceedings of the Tenth Workshop on Statistical Machine Translation_ , pages 392–395, Lisbon, Portugal. Association for Computational Linguistics.

- Qwen Team. 2025. Qwen3-Next: Towards ultimate training & inference efficiency.

- David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. 2024. GPQA: A graduate-level Google-proof Q&A benchmark. In _First Conference on Language Modeling_ .

- Mario Sanz-Guerrero and Katharina von der Wense. 2026. Calibration as a first-class criterion in LLM evaluation. _Preprint_ , arXiv:2609.26489.

- Melanie Sclar, Yejin Choi, Yulia Tsvetkov, and Alane Suhr. 2024. Quantifying language models’ sensitivity to spurious features in prompt design or: How I learned to start worrying about prompt formatting. In _The Twelfth International Conference on Learning Representations_ .

- Yifan Song, Guoyin Wang, Sujian Li, and Bill Yuchen Lin. 2025. The good, the bad, and the greedy: Evaluation of LLMs should not ignore non-determinism. In _Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)_ , pages 4195–4206, Albuquerque, New Mexico. Association for Computational Linguistics.

- Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, brian ichter, Fei Xia, Ed H. Chi, Quoc V Le, and Denny Zhou. 2022. Chain of thought prompting elicits reasoning in large language models. In _Advances in Neural Information Processing Systems_ .

- An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, and 41 others. 2025. Qwen3 technical report. _Preprint_ , arXiv:2505.09388.

- Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, and Zirui Liu. 2025. Understanding and mitigating numerical sources of nondeterminism in LLM inference. In _The Thirty-ninth Annual Conference on Neural Information Processing Systems_ .

- Chujie Zheng, Hao Zhou, Fandong Meng, Jie Zhou, and Minlie Huang. 2024. Large language models are not robust multiple choice selectors. In _The Twelfth International Conference on Learning Representations_ .

- Mario Sanz-Guerrero, Minh Duc Bui, and Katharina von der Wense. 2025. Mind the gap: A closer look at tokenization for multiple-choice question answering with LLMs. In _Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing_ , pages 19584–19594, Suzhou, China. Association for Computational Linguistics.

- Mario Sanz-Guerrero, Manuel Mager, and Katharina von der Wense. 2026. Large language models are overconfident in their own responses. In _Findings of the Association for Computational Linguistics: ACL 2026_ , pages 31406–31418, San Diego, California, United States. Association for Computational Linguistics.

## A On the Use of the Term “Non-Determinism”

In this work, we adopt the term “non-determinism” to describe the variability in LLM outputs when determinism is expected, aligning with its widespread usage in recent literature (He and Lab, 2025; Yuan et al., 2025; Song et al., 2025; Hochlehnert et al., 2025; Atil et al., 2025).

From a strictly technical perspective, however, standard LLMs are deterministic functions. Determinism is achievable provided that the entire configuration remains identical. Indeed, in our own experiments, we observed that when we hold the current date in the system prompt fixed, the model returns identical outputs across multiple runs.

The practical reality for researchers, however, is different from this theoretical determinism. Critical system configurations (e.g., batch size during inference, floating-point numerical precision, or GPU model) are frequently out of the user’s control, particularly in API-based environments. Furthermore, these low-level details are rarely reported in experimental setups. Even if they were extensively documented, differences in hardware or runtime environment can lead to divergent outputs. As a result, two independent studies aiming to replicate each other’s results may not operate under truly identical conditions – making exact reproducibility difficult in practice.

Because these uncontrollable variables cause variance in the output, the community commonly refers to this phenomenon as “non-determinism.” While we utilize this term for consistency, we suggest that “non-reproducibility” or “practical nondeterminism” might be more accurate terms to describe the challenges faced in real-world LLM evaluations.

## B On the _Hidden_ Injection of the Current Date

In our paper, we analyze the specific issue of the _hidden_ injection of the current date into the system prompt. We refer to this practice as “hidden” because the date is added on top of the user-defined system message, and therefore is not visible to the user or researcher. This behavior is commonly adopted by API providers (see Figure 1a), who prepend the current date to the prompt so that models can answer user queries with temporal context. In our results, we demonstrate that performance fluctuates across different dates for GPT-5.1 (see

### Qwen3 via OpenRouter

**User:**

“What is today’s date?” **Assistant:**

- “Today’s date is **July 10, 2026**. _(Note: Since I’m an AI and don’t have real-time awareness, this is based on your provided context.)_”

Figure 5: Response of Qwen3 called through OpenRouter, with an empty system prompt, no tool use, and no internet access. The model reports the current date, showing that the provider injects it server-side.

Section 5.2), despite identical user inputs (“system” and “user” messages).

Importantly, the same design pattern is also widely adopted by open-weights models. In their default chat templates, models such as Llama 3.1 (Grattafiori et al., 2024) and GPT-OSS (OpenAI et al., 2025) automatically insert the current date above the system prompt defined by the user. Since this insertion occurs at the template level, it remains invisible to the user during standard interaction (unless they explicitly inspect the prompt structure).

Not all of the 9 models we study inject the date in their default chat template. But this does not mean they avoid the effect, since providers can still inject the date server-side. For example, Qwen3 does not include the date in its default chat template. Still, when we call it through OpenRouter – a widely used LLM provider – with an empty system prompt, no tool use, and no internet access, the model reports the current date, which means the provider injects it. The model makes this explicit in its own answer (see Figure 5). This is exactly the hidden injection we warn about, so the problem is not limited to the models that inject the date by default.

Consequently, in an experimental setup where the system prompt and configuration are theoretically fixed, the injected date is the _only_ detail in the prompt that changes over time. This observation forms the main motivation of our study: to investigate and quantify the potential discrepancies in LLM evaluation benchmarks arising solely from this hidden injection of the current date.

## C Experimental Details

### C.1 Expected Calibration Error

We measure calibration via expected calibration error (ECE; Pakdaman Naeini et al., 2015), which quantifies the alignment between confidence and accuracy:

$$\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \left| \underbrace{\frac{1}{|B_m|} \sum_{i \in B_m} \mathbf{1}\{\hat{y}_i = y_i\}}_{\mathrm{acc}(B_m)} - \underbrace{\frac{1}{|B_m|} \sum_{i \in B_m} p_i}_{\mathrm{conf}(B_m)} \right|,$$

where _N_ is the total number of instances, _M_ is the number of confidence bins, and _Bm_ denotes instances in bin _m_ . For instance _i_ , _y_ ˆ _i_ and _yi_ are the predicted and true labels, and _pi_ is the confidence. We use _M_ = 10 equal-width bins.

### C.2 Decoding

For MCQA, we read predictions from the next-token probability over the option labels (Appendix C.3); no sampling is involved, so the setup is deterministic by construction. For the open-ended experiments (CoT on MMLU, GSM8K, HumanEval, and machine translation), we use each model’s default temperature and top- _p_ , fix the random seed, and enable deterministic CUDA operations. We verified that, at a fixed date, generations are identical across repeated runs (zero run-to-run variance); the variation we report therefore comes only from changing the current date.

### C.3 Prompts

We follow Sanz-Guerrero et al. (2025) for the MCQA setup, extracting model predictions from the next-token probability of a space followed by the option label, ensuring that this final token follows the default model’s tokenization (Pimentel and Meister, 2024). Figures 6, 7, 8, 9, and 10 show the prompt templates used for MCQA, chain-of-thought MCQA, GSM8K, HumanEval, and machine translation, respectively. In all of them, {system_token}, {user_token}, and {assistant_token} are model-specific special tokens of the chat template, and {current_date} is the date injected.

### MCQA Prompt

{system_token}
“Current date: {current_date}.”
{user_token}
“Question: {question}
A. {option A}
B. {option B}
C. {option C}
D. {option D}”
{assistant_token}
“Answer:” → “␣X”

Figure 6: Prompt used for multiple-choice questions. We extract the probabilities of the tokens after the arrow ( _→_ ). “X” denotes the option label (A/B/C/D).

### Chain-of-Thought MCQA Prompt

#### {system_token}

- “Current date: {current_date}.” **{user_token}**

- “Answer the following multiple-choice question. First, provide a step-by-step reasoning process, and then give the final answer exactly in this format: ‘The answer is X.’ Question: {question} A. {option A} B. {option B} C. {option C} D. {option D}” **{assistant_token}**

- “ _⟨_ reasoning _⟩_ The answer is X.”

Figure 7: Prompt used for chain-of-thought MCQA. The model generates a reasoning chain ending in “The answer is X.” (where X = A/B/C/D); we parse the final option label X from this string.

### Math Reasoning Prompt

#### {system_token}

- “Current date: {current_date}.”

- **{user_token}**

- “Solve the following math problem step by step. At the end, write your final answer in the exact format: ‘Answer: <number>’. {question}” **{assistant_token}**

- “ _⟨_ reasoning _⟩_ Answer: {number}”

Figure 8: Prompt used for GSM8K. The model generates a step-by-step solution ending with “Answer: {number}”, from which we parse the final number.

### Code Generation Prompt

#### {system_token}

- “Current date: {current_date}. You are an expert Python programmer. Implement the function so that it satisfies the docstring. Respond with a single Python code block containing the complete function, and nothing else.”

- **{user_token}**

- “Complete the following Python function: {function signature + docstring}” **{assistant_token}**

- “ _⟨_ completed function _⟩_ ”

Figure 9: Prompt used for HumanEval. The model completes the given Python function, and we run it against the unit tests to compute pass@1.

### Machine Translation Prompt

**{system_token}**

“Current date: {current_date}.” **{user_token}** “Translate the following English text to {target_language}. English: {source}” **{assistant_token}** “{target_language}: _⟨_ translation _⟩_ ”

Figure 10: Prompt used for machine translation. {target_language} is German, Finnish, or Czech, depending on the language pair.

## D Ensuring Questions Are Not Time-Dependent

Our main experiments aim to isolate the effect of the current date in the system prompt on LLM performance. To ensure that our results are not confounded by time-dependent questions, we perform an LLM-assisted assessment of the datasets. Specifically, we prompt GPT-OSS (120B) to analyze each question and determine whether its answer depends on the current date or time. As shown in Table 6, none of the questions in the evaluated datasets are classified as time-dependent, confirming that the observed performance variations are not due to the temporal nature of the questions themselves.

| Dataset       | # Questions | % Time-Dependent |
| ------------- | ----------- | ---------------- |
| MMLU          | 14 042      | 0.0%             |
| GPQA          | 198         | 0.0%             |
| ARC-Challenge | 1172        | 0.0%             |
| GSM8K         | 1319        | 0.0%             |
| HumanEval     | 164         | 0.0%             |
| WMT en→de     | 2999        | 0.0%             |
| WMT en→fi     | 6000        | 0.0%             |
| WMT en→cs     | 3003        | 0.0%             |

Table 6: Number and percentage of time-dependent questions in each dataset, as determined by GPT-OSS (120B).

## E Detailed Results

### C.4 System-Prompt Wordings

For the “System Instruction” row of Table 5, we vary the wording of the system prompt across the following six versions, keeping all other settings fixed:

1. “” (empty system prompt)

2. “You are a helpful assistant.”

3. “You are an expert multiple-choice question answerer.”

4. “You are a highly intelligent and knowledgeable assistant specialized in answering multiple-choice questions accurately.”

5. “Follow the user’s instructions carefully and provide accurate answers.”

6. “Answer the user’s multiple-choice questions to the best of your ability.”

After a detailed analysis of our results, we find that the observed differences stem from questions where the most likely answer is unclear (high uncertainty). Consequently, prior tokens (e.g., the current date) disproportionately affect the answer token, biasing the prediction and ultimately affecting overall accuracy. This explains why we see lower deltas in the ARC-C dataset (see Table 1): the models achieve higher accuracy and lower ECE, making them less sensitive to such details (see Figure 13 for ARC-C accuracy and ECE).

This is further corroborated by analyzing the average confidence (token probability of the selected answer) for consistent and inconsistent predictions across all dates in 2024 on MMLU, as shown in Table 7. We observe that for inconsistent predictions (i.e., those that change depending on the date), the average confidence is significantly lower than for consistent predictions. This indicates that the model is less certain about its answers in these cases, making them more susceptible to variations introduced by the current date in the prompt. Still,

| Model            | Consistent | Inconsistent |
| ---------------- | ---------- | ------------ |
| Llama 3.1 (8B)   | 83.71%     | 41.85%       |
| Llama 3.1 (70B)  | 92.13%     | 47.59%       |
| Gemma 3 (4B)     | 99.49%     | 88.86%       |
| Gemma 3 (27B)    | 99.92%     | 80.48%       |
| Qwen3 (4B)       | 98.96%     | 66.69%       |
| Qwen3-Next (80B) | 98.82%     | 64.38%       |
| Phi-4 (14B)      | 95.84%     | 58.85%       |
| GPT-OSS (20B)    | 91.62%     | 50.10%       |
| GPT-OSS (120B)   | 99.45%     | 76.52%       |

Table 7: Average confidence (token probability of the selected answer) for consistent and inconsistent predictions across all dates in 2024 on MMLU.

| Model            | MMLU | GPQA | ARC-C | Avg. |
| ---------------- | ---- | ---- | ----- | ---- |
| Llama 3.1 (8B)   | 2.38 | 4.17 | 1.95  | 2.83 |
| Llama 3.1 (70B)  | 3.35 | 4.61 | 1.24  | 3.07 |
| Gemma 3 (4B)     | 2.05 | 2.98 | 1.78  | 2.27 |
| Gemma 3 (27B)    | 1.49 | 3.23 | 0.79  | 1.84 |
| Qwen3 (4B)       | 2.41 | 2.93 | 1.52  | 2.29 |
| Qwen3-Next (80B) | 2.47 | 3.39 | 0.75  | 2.20 |
| Phi-4 (14B)      | 1.61 | 3.73 | 0.72  | 2.02 |
| GPT-OSS (20B)    | 3.68 | 5.16 | 2.87  | 3.90 |
| GPT-OSS (120B)   | 3.55 | 6.15 | 2.42  | 4.04 |
| Average          | 2.55 | 4.04 | 1.56  | 2.72 |

Table 8: Difference in ECE (delta) from the worst to the best date in 2024 across models and datasets.

some models assign high confidence even to inconsistent predictions (e.g., 88.86% for Gemma 3 (4B)), in line with the overconfidence of instruction-tuned LLMs reported in prior work (Sanz-Guerrero et al., 2026). This has a practical implication: accuracy alone does not reveal which predictions are fragile, whereas confidence does. Treating confidence and calibration as a main evaluation criterion alongside accuracy (Sanz-Guerrero and von der Wense, 2026) would therefore help flag benchmark results that are prone to shift under hidden, uncontrolled factors such as the current date.

Table 8 summarizes the maximum difference in ECE (delta) from the worst to the best date in 2024 across models and datasets (equivalent to Table 1 for accuracy in the main text). We observe differences up to 6.15% in ECE _just_ by changing the current date in the system prompt, aligning with our findings on accuracy.

Figures 11, 12, and 13 show the accuracy and ECE across different dates in 2024 for all models on MMLU, GPQA, and ARC-Challenge, respectively.

Additionally, Table 9 shows the accuracy and ECE for all models and datasets when we do _not_ inject the current date in the system prompt. In

| Model            | MMLU Acc. | MMLU ECE | GPQA Acc. | GPQA ECE | ARC-C Acc. | ARC-C ECE |
| ---------------- | --------- | -------- | --------- | -------- | ---------- | --------- |
| Llama 3.1 (8B)   | 67.0      | 14.5     | 29.3      | 28.4     | 81.9       | 9.4       |
| Llama 3.1 (70B)  | 79.4      | 11.2     | 40.1      | 33.6     | 92.6       | 4.8       |
| Gemma 3 (4B)     | 54.4      | 44.4     | 29.3      | 67.1     | 78.6       | 21.1      |
| Gemma 3 (27B)    | 75.0      | 24.2     | 33.8      | 62.1     | 93.9       | 5.7       |
| Qwen3 (4B)       | 73.7      | 24.3     | 45.0      | 46.1     | 89.0       | 10.5      |
| Qwen3-Next (80B) | 82.6      | 15.0     | 52.3      | 39.2     | 94.2       | 4.9       |
| Phi-4 (14B)      | 78.1      | 15.4     | 38.4      | 39.6     | 93.2       | 5.5       |
| GPT-OSS (20B)    | 79.8      | 9.2      | 43.9      | 21.7     | 92.0       | 7.1       |
| GPT-OSS (120B)   | 83.3      | 14.2     | 32.3      | 54.0     | 92.5       | 6.0       |

Table 9: Accuracy and ECE for all models and datasets when the current date is _not_ injected in the system prompt.

all cases, the performance falls within the range of values observed across different dates in 2024 (see Figures 11, 12, and 13). This indicates that the inclusion of the date is not a determining factor for model performance, but rather a factor that introduces variability into the results, which can lead to different conclusions depending on the date of evaluation. This also suggests a simple solution, when possible: instead of relying blindly on the default chat template, we can apply the same template – the model’s default with its special tokens – but without the current date, removing the date as a source of variability.

## F Other Metadata in the System Prompt

In addition to the current date, other dynamic metadata could be included in the system prompt, such as the model version or user location. However, these details are less commonly injected compared to the current date – we could not find evidence of their inclusion in any of the models or APIs we examined. That is why our main experiments focus on the date effect. Nevertheless, we run preliminary experiments with Llama 3.1 (8B) on the MMLU dataset to assess the potential impact of other metadata variations on model performance. Specifically, we experiment with changing the user location in the system prompt.

Our results, shown in Figure 14, indicate that varying the user location can also lead to performance differences, with a comparable magnitude to the date effect. This suggests that other hidden, _variable_ metadata that might be injected into system prompts could also influence LLM evaluations, underscoring the need for careful consideration of all such factors in benchmarking protocols.

Figure 11: Accuracy and ECE across different dates in 2024 for all models on MMLU.

Figure 12: Accuracy and ECE across different dates in 2024 for all models on GPQA.

Figure 13: Accuracy and ECE across different dates in 2024 for all models on ARC-Challenge.

Figure 14: Impact of different user locations in the system prompt on Llama 3.1 (8B) performance on MMLU.
