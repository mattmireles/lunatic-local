# A Sober Look at Progress in Language Model Reasoning: Pitfalls and Paths to Reproducibility

> **Paper metadata**
>
> - **Authors:** Andreas Hochlehnert, Hardik Bhatnagar, Vishaal Udandarao, Samuel Albanie, Ameya Prabhu, Matthias Bethge
> - **Published:** 2025; first posted to arXiv 2025-04-09
> - **Venue:** Second Annual Conference on Language Modeling (COLM 2025)
> - **Identifier:** `DOI 10.52202/087201-0352; arXiv:2504.07086v2`
> - **Source URL:** https://doi.org/10.52202/087201-0352
> - **Edition:** doi:10.52202/087201-0352+arxiv:2504.07086v2
> - **Ingest source:** `README/Papers/pdfs/2025-hochlehnert-sober-look-progress-language-model-reasoning.pdf`
> - **PDF SHA-256:** `2856ce4867601d3c88524b0aceef3771721fbf9f0de98a63012be204b3bdf032`
> - **HTML SHA-256:** `cec45d0f35624990b1924b0bee84da4ca1fc1b033381dfc2578c9ae9494e781b`
> - **Evidence Digest:** `3106052f723962acb8d0fb4a07998e44962dba77d47e6314f2fa2d8b4ff99849`
> - **Ingested:** 2027-01-01
> - **Transcription method:** arxiv-html-to-md.py (exact-version HTML5 AST, gated by check-cleanup.py --mode pdf-html --html-source)

## Related repository material

- **Papers:** [BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best Practices](./2024-reuel-betterbench-assessing-ai-benchmarks-uncovering-issues.md) — cited in references (arXiv:2411.12990)
- **Papers:** [Measure First: The Noise Floor of an Autonomous Research Loop Dominates Its Accept Rule](./2026-jalaian-measure-first-noise-floor-autonomous-research.md) — cites this paper (arXiv:2504.07086)
- **Papers:** [When Budget Forcing Fails: Forced "Wait" Extensions Add Little Beyond the Token Cap and Run-to-Run Noise](./2026-leal-when-budget-forcing-fails-forced-wait.md) — cites this paper (arXiv:2504.07086)
- **Papers:** [Where Greedy Evaluation Noise Comes From: Request Order, Compile Cache, Device, and Server State in vLLM on Blackwell GPUs](./2026-md-where-greedy-evaluation-noise-comes-request.md) — cites this paper (arXiv:2504.07086)
- **Papers:** [RECLAIM: Can Agents Reproduce the Claims of Machine Learning Papers?](./2026-salunkhe-reclaim-can-agents-reproduce-claims-machine.md) — cites this paper (arXiv:2504.07086)
- **Papers:** [Accuracy Is Stable, Answers Are Not: Characterizing and Harnessing LLM Answer (In)stability](./2026-swazinna-accuracy-is-stable-answers-are-not.md) — cites this paper (arXiv:2504.07086)
- **Papers:** [Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference](./understanding-and-mitigating-numerical-sources-of-nondeterminism-in-llm-inference.md) — cites this paper (arXiv:2504.07086)

- **Plan & brief:** [Plan 002 — Verification pipeline](../Plans/002-verification-pipeline-and-ergonomics-plan.md) · [Research brief](../Guides/.briefs/inference-verification-methodology-find-papers-brief.md) — this search collected the paper for its kernel, scheduler or measurement verification method.

---

## Abstract

Reasoning has emerged as the next major frontier for language models (LMs), with rapid advances from both academic and industrial labs. However, this progress often outpaces methodological rigor, with many evaluations relying on benchmarking practices that lack transparency, robustness, or statistical grounding. In this work, we conduct a comprehensive empirical study and find that current mathematical reasoning benchmarks are highly sensitive to subtle implementation choices—including decoding parameters, random seeds, prompt formatting, and even hardware and software configurations. Performance gains reported in recent studies frequently hinge on unclear comparisons or unreported sources of variance. To address these issues, we propose a standardized evaluation framework with clearly defined best practices and reporting standards. Using this framework, we reassess recent methods and find that most reinforcement learning (RL) approaches yield only modest improvements—far below prior claims—and are prone to overfitting, especially on small-scale benchmarks like AIME’24. In contrast, supervised finetuning (SFT) methods show consistently stronger generalization in the settings we study. To foster reproducibility, we release all code, prompts, and model outputs, for reasoning benchmarks, establishing more rigorous foundations for future work.

`Leaderboard`        `Code`       `Eval Logs`

Figure 1: **The Sombre State of LM Reasoning for Math. _(left)_ when re-evaluating recent 1.5B reasoning-enhanced models on AIME-24 using a standardized framework (see Section 4), we find substantial drops to reported results in the original papers, _(right)_ the observed improvements from recent methods (gray highlighted area) fall entirely within the variance range (orange box plots) of DeepSeek-R1 1.5B model performance. This suggests that these methods do not significantly outperform the base model—underscoring the importance of rigorous, multi-seed evaluation protocols for obtaining reliable performance estimates.**

## 1 Introduction

> “The first principle is that you must not fool yourself, and you are the easiest person to fool.”
>
> —Richard Feynman

_Reasoning_ has become central to recent advances in large language models (LLMs), playing a key role in nearly all frontier systems (Jaech et al., 2024; Anthropic, 2025; OpenAI, 2025a; xAI, 2025; Meta-AI, 2025; DeepMind, 2025). Recent months have seen a surge of research focused on understanding and improving LLM reasoning, accompanied by several open-source tools and training strategies (see Li et al. (2025c) for a survey). This momentum has sparked optimism that building capable, competitive reasoning models may soon be within reach.

However, as evaluation practices shape the direction and perceived progress of the field (Liao et al., 2021), concerns around methodological rigor are growing. Non-reproducible or inconclusive evaluations can distort scientific understanding, misguide adoption, and skew future research priorities (Henderson et al., 2018; Marie et al., 2021; Musgrave et al., 2020; Prabhu et al., 2020; Andrychowicz et al., 2020; Colas et al., 2018). In the fast-moving area of LLM reasoning, where rapid publication cycles and benchmarking races are common, methodological shortcuts can quietly undermine progress. While concerns about reproducibility in LLM evaluations are well-documented (Reuel et al., 2024; Biderman et al., 2024), their persistence - especially in reasoning, calls for renewed scrutiny and higher standards.

Motivated by a growing number of inconsistent empirical claims across the reasoning landscape, we conduct a rigorous investigation into the current state of reasoning benchmarks, focusing specifically on mathematical reasoning - one of the most widely used testbeds for evaluating algorithmic advances in this space (HuggingFaceH4, 2024; AI-MO, 2024a).

Our main finding is that many recent empirical conclusions may be overly optimistic and fail to generalize under careful re-evaluation. We identify a surprising degree of sensitivity in LLM-based reasoning pipelines to seemingly minor design choices, ranging from decoding parameters, prompt formatting, and random seeds, to the hardware and software stacks used during evaluation (see Table 1). Particularly concerning is the instability introduced by small benchmark sizes: for example, AIME’24 and AMC’23 each contain only 30–40 examples, making performance metrics highly volatile, where even one question can shift Pass@1 by over 3 percentage points. This leads to substantial variance across seeds, often resulting in double-digit performance swings that challenge the reliability of published results. In Section 3, we systematically analyze the root causes of this instability, including sampling variance, decoding configurations, evaluation frameworks, and hardware heterogeneity. We show that these factors can significantly distort conclusions if not carefully controlled.

In Section 4, we propose a set of best practices aimed at improving reproducibility and rigor in reasoning benchmarks. We also re-evaluate recent techniques using a standardized and reproducible evaluation stack. Our findings are sobering: reinforcement learning (RL) applied to distillation-based models such as DeepSeek-R1 yields little to no statistically significant gains. Some methods, such as OpenRS, show promising results in original reports, but fail to hold up under repeated evaluation. RL training on base models like Qwen2.5 Math does show stronger performance, but still often underperforms instruction-tuned counterparts. (Footnote 1: We note that OpenReasoner-Zero is a consistent exception, achieving competitive performance.) Furthermore, RL-trained models exhibit significant performance drops on newer benchmarks such as AIME’25, echoing patterns of test set overfitting or “hill-climbing” observed in prior work (Golchin & Surdeanu, 2023; Roberts et al., 2023; Dominguez-Olmedo et al., 2024). In contrast, supervised fine-tuning (SFT) continues to deliver stable, generalizable improvements across benchmarks, underscoring its maturity as a training paradigm. These observations point to a critical need for more reliable and standardized evaluation protocols.

Taken together, in this work, we aim to provide not only a clearer assessment of where current methods stand, but also the tools and practices needed to make reasoning evaluation more transparent, robust, and reproducible. To this end, we open-source all code, prompts, and outputs to facilitate fair and accountable progress in this increasingly important area.

Table 1: **Taxonomy of current open-weight reasoning models. For each model, we report the _base_ model it was post-trained from and the exact type of post-training _algorithm_ applied (RL vs SFT). Further, we note the*evaluation framework* that the original paper uses for reporting results along with the exact _temperature_, _generation sequence length_, and _top_p_ sampling parameters used for AIME-24 evaluation, with the number of generations used for computing Pass@1 (_K_). It is evident that there is no clear standardization across different models with respect to evaluation frameworks used and the sampling parameters. This motivates the need to closely scrutinize the evaluations of current reasoning models.**

| **Model**                | **Algorithm** | **Base**                 | **Framework**       | **Temp** | **Top_p** | **Seq. Len** | **K** |
| ------------------------ | ------------- | ------------------------ | ------------------- | -------- | --------- | ------------ | ----- |
| DeepSeek-R1-Distill-1.5B | SFT           | Qwen2.5-Math-1.5B        | –                   | 0.6      | 0.95      | 32,768       | 64    |
| DeepSeek-R1-Distill-7B   | SFT           | Qwen2.5-Math-7B          | –                   | 0.6      | 0.95      | 32,768       | 64    |
| DeepSeek-R1-Distill-14B  | SFT           | Qwen2.5-14B              | –                   | 0.6      | 0.95      | 32,768       | 64    |
| DeepSeek-R1-Distill-32B  | SFT           | Qwen2.5-32B              | –                   | 0.6      | 0.95      | 32,768       | 64    |
| OpenThinker-32B          | SFT           | Qwen2.5-32B-Instruct     | `evalchemy`         | 0.7      | 0.8       | 32,768       | 5     |
| Bespoke-Stratos-32B      | SFT           | Qwen2.5-32B-Instruct     | `evalchemy`         | 0.7      | 0.8       | 32,768       | 5     |
| Bespoke-Stratos-7B       | SFT           | Qwen2.5-7B-Instruct      | `evalchemy`         | 0.7      | 0.8       | 32,768       | 5     |
| s1.1-7B                  | SFT           | Qwen2.5-7B-Instruct      | `lm-eval-harness`   | 0        | –         | 32,768       | 64    |
| s1.1-32B                 | SFT           | Qwen2.5-32B-Instruct     | `lm-eval-harness`   | 0        | –         | 32,768       | 64    |
| LIMO                     | SFT           | Qwen2.5-32B-Instruct     | `math-eval-harness` | 0        | 1         | 32,768       | 1     |
| MiniMath-R1-1.5B         | SFT           | DeepSeek-R1-Distill-1.5B | `oumi-ai`           | –        | –         | –            | –     |
| Light-R1-7B              | SFT           | DeepSeek-R1-Distill-7B   | `verl`              | 0.6      | 0.95      | 32,768       | –     |
| DeepScaleR-1.5B-Preview  | RL            | DeepSeek-R1-Distill-1.5B | `verl`              | 0.6      | 0.95      | 32,768       | 16    |
| L1-Exact                 | RL            | DeepSeek-R1-Distill-1.5B | `verl`              | 0.6      | 0.95      | 8,000        | –     |
| L1-Max                   | RL            | DeepSeek-R1-Distill-1.5B | `verl`              | 0.6      | 0.95      | 8,000        | –     |
| Open-RS1                 | RL            | DeepSeek-R1-Distill-1.5B | `lighteval`         | 0.6      | 0.95      | 32,768       | 32    |
| Open-RS2                 | RL            | DeepSeek-R1-Distill-1.5B | `lighteval`         | 0.6      | 0.95      | 32,768       | 32    |
| Open-RS3                 | RL            | DeepSeek-R1-Distill-1.5B | `lighteval`         | 0.6      | 0.95      | 32,768       | 32    |
| II-Thought-1.5B-Preview  | RL            | DeepSeek-R1-Distill-1.5B | `evalscope`         | 0.6      | 0.95      | 32,768       | 64    |
| Oat-Zero-1.5B            | RL            | Qwen2.5-Math-1.5B        | `custom`            | 0        | 1         | 3,000        | 1     |
| Oat-Zero-7B              | RL            | Qwen2.5-Math-7B          | `custom`            | 0        | 1         | 3,000        | 1     |
| STILL-3-1.5B-preview     | RL            | DeepSeek-R1-Distill-1.5B | `custom`            | 0.6      | 0.95      | 32,768       | 5     |
| FastCurl-1.5B-Preview    | RL            | DeepSeek-R1-Distill-1.5B | `verl`              | 0.6      | 0.95      | 32,768       | 16    |
| LIMR                     | RL            | Qwen2.5-Math-7B          | `custom`            | 0.4      | 0.95      | 3,072        | 4     |
| SimpleRL-Zoo-7B          | RL            | Qwen2.5-7B               | `verl`              | 1        | 0.95      | 16,000       | 32    |
| SimpleRL-Zoo-Math-7B     | RL            | Qwen2.5-Math-7B          | `verl`              | 1        | 0.95      | 16,000       | 32    |
| OpenReasoner-Zero-7B     | RL            | Qwen2.7-7B               | –                   | 1        | 1         | –            | 16    |
| Eurus2 Prime             | RL            | Qwen2.5-Math-7B          | `custom`            | 0        | 1         | 4,096        | –     |

## 2 Related Works

**Language Model Reasoning (for Math).** The recent releases of OpenAI-o1 (Jaech et al., 2024) (in September 2024), OpenAI-o3 (OpenAI, 2025a) (in December 2024) and DeepSeek-R1 (DeepSeek-AI, 2025) (in January 2025), have spurred the language modelling community to work on improving the reasoning capabilites of language models. Several popular methods for improving those capabilites have emerged with supervised fine-tuning (SFT) and reinforcement learning (RL) being the two primary methods of interest (Uesato et al., 2022; Lightman et al., 2023; Lyu et al., 2025; Open Thoughts, 2025). Recent works have built upon the DeepSeek-R1 recipe by proposing newer RL algorithms, including LCPO (Aggarwal & Welleck, 2025), REINFORCE++ (Hu, 2025), DAPO (Yu et al., 2025), DPO-VP (Tu et al., 2025), VinePPO (Kazemnejad et al., 2024), CPPO (Lin et al., 2025a), VAPO (Yue et al., 2025b) and GRO (Cai, 2025). To gain a stronger understanding of how to induce mathematical capabilities, other works have conducted significant empirical studies exploring the design space of RL methods (Zeng et al., 2025b; Liu et al., 2025c; Team et al., 2025; Shao et al., 2024), including data scaling trends (Shen et al., 2025), curriculums (Wen et al., 2025; Roux et al., 2025) and reward design (Gao et al., 2024a; Cui et al., 2025; Ma et al., 2023). Based on the success of these methods, there have also been recent efforts into scaling up reinforcement learning approaches to induce reasoning in domains beyond math, including code (Liu & Zhang, 2025; Xie et al., 2025; Jha et al., 2024; Yu et al., 2024), medicine (Zhang et al., 2025; Sim & Chen, 2024) and other sciences (Su et al., 2025; Yuan et al., 2025; Zeng et al., 2025a). Further, some works also explored scaling up RL-based approaches to modalities beyond just language, including vision (Ma et al., 2025; Meng et al., 2025; Huang et al., 2025; Peng et al., 2025; Chen et al., 2025; Deng et al., 2025; Liu et al., 2025d; Feng et al., 2025; Lin et al., 2025b). In our work, we objectively re-evaluate the claims made by several of these recent works under a standardized lens, and find that many of the reported gains do not hold up strongly when pitted on a level-playing field against well-tuned baselines.

**Sobering Studies on ML Progress.** Machine learning is a field of rapid progress. Due to the lightning speed of papers coming out across the various sub-fields of machine learning, practitioners and researchers often fail to rigorously evaluate algorithmic progress (Hutchinson et al., 2022; Dehghani et al., 2021; Machado et al., 2018; Ghosh et al., 2024; Balduzzi et al., 2018; Liao et al., 2021; Cawley & Talbot, 2010; Lipton & Steinhardt, 2019; Prabhu et al., 2024b; Card et al., 2020; Dror et al., 2018). This has led to several papers showing that simple well-tuned baselines outperform months of progress on a specific sub-field in machine learning, including in continual learning (Prabhu et al., 2024a; Prabhu et al., 2020), active learning (Cawley, 2011) and test-time adaptation (Press et al., 2023). With the rapid influx of reasoning-based LMs, such statistically rigorous comparisons of models are ever more important—yet, despite the heavy use of RL-algorithms for driving progress in reasoning, there is very little mention of how different methods standardize their evaluations across different factors of variability. RL-algorithms themselves are known to be quite fickle to extremely minor variations including random seeds (Agarwal et al., 2021; Gorsane et al., 2022; Chan et al., 2019; Jordan et al., 2020; Patterson et al., 2024). Some works have even gone as far as suggesting that reliable benchmarking of RL-based methods is computationally infeasible (Jordan et al., 2024). Additionally, other works have demonstrated critical reliability issues in the generalization of frontier models to minor perturbations in the question inputs (Mirzadeh et al., 2024; Nezhurina et al., 2024; Srivastava et al., 2024), the type of tasks tested (Yan et al., 2025b; Petrov et al., 2025; Dominguez-Olmedo et al., 2024; Roberts et al., 2025), metrics used (Liu et al., 2024) and in data-scarce scenarios (Udandarao et al., 2024; Kandpal et al., 2023; Parashar et al., 2024). Given such a volatile landscape, in this work, we aim to level the playing field across recent LM-methods that have been released and provide an objective look on the progress that the reasoning community has made. Our findings, which we discuss in the rest of the paper, are sobering at best.

## 3 Exploring the Design Space of Reasoning: What Matters Most?

Recent reasoning focused language models are evaluated under highly heterogeneous conditions—including differences in evaluation frameworks, hardware, number of random seeds, temperature, and nucleus sampling parameters (`top_p`) (see Table 1). While prior work has examined the effect of sampling parameters in multiple-choice (Renze, 2024) and coding tasks (Arora et al., 2024), the influence of these choices remains underexplored for open-ended reasoning models—particularly those trained with reinforcement learning. In this section, we systematically assess how these evaluation design choices affect reported performance, and highlight the sources of variance that most impact the reliability of results.

### 3.1 Experimental Setup

We adopt a consistent experimental setup throughout this section, unless otherwise stated. Our analysis includes nine widely used models grouped into two commonly benchmarked size classes: 1.5B and 7B parameters. For the 1.5B class, we evaluate: DeepSeek-R1-Distill-1.5B (DeepSeek-AI, 2025), DeepScaleR-1.5B (Luo et al., 2025), II-1.5B-Preview (Intelligent Internet, 2025) , OpenRS1-1.5B, OpenRS2-1.5B, and OpenRS3-1.5B (Dang & Ngo, 2025). Note that DeepScaleR-1.5B, II-1.5B-Preview, and the OpenRS models are all initialized from DeepSeek-R1-Distill-1.5B and subsequently finetuned via reinforcement learning (e.g., GRPO (Shao et al., 2024)) to enhance mathematical reasoning capabilities. For the 7B class, we evaluate: DeepSeek-R1-Distill-7B, S1.1-7B (Muennighoff et al., 2025), and OpenThinker-7B (Open Thoughts, 2025). Both S1.1-7B and OpenThinker-7B are finetuned Qwen2.5-7B-Instruct models (Qwen et al., 2025), trained using supervised learning on reasoning traces derived from DeepSeek-R1. All models are benchmarked on three widely used datasets: AIME’24 (AI-MO, 2024a), AMC’23 (AI-MO, 2024b), and MATH500 (Hendrycks et al., 2021), using the Pass@1 metric. Each result is averaged over multiple seeds and obtained on a standardized software stack (through a Docker image), and hardware with the following configuration: one 40 GB A100 GPU, an AMD 7302 32-core CPU, and 1TB RAM. All experiments were run using `lighteval` (Fourrier et al., 2023) with the `vllm` backend (Kwon et al., 2023).

**Sampling Parameters:** To systematically compare the impact of sampling parameters on accuracy, all experiments in this section were performed with a standardized configuration: `temperature`=0.8, `top_p`=0.9, and both `max_model_len` and `max_new_tokens` set to 32,768 tokens. This context length matches the limits of models such as OpenThinker-7B and S1.1-7B, although certain models (e.g., DeepSeek) support longer sequences of up to 131,072 tokens. We chose this standardized evaluation length to ensure comparability, with a detailed analysis of the influence of completion length presented in Figure 8. Unless otherwise specified, results in this section are averaged over 10 random seeds for AIME’24 and AMC’23, and 3 seeds for MATH500, following the recommendations from Section 3.2.1.

### 3.2 Seed Variance in Evaluation

Figure 2: **Accuracy varies significantly across random seeds. We find significantly high Pass@1 variation across 20 different random seeds for nine models on AIME’24, AMC’23, and MATH500. Variance is particularly high on AIME’24 (upto 15%) and AMC’23 (upto 13%) due to the small number of test samples, highlighting instability of single-seed evaluations.**

We begin by analyzing the variance induced purely by the random seed used during evaluation—an aspect often neglected in benchmarking practices. While recent work calls for statistical rigor (e.g., using error bars and multiple runs) (Bowyer et al., 2025; Biderman et al., 2024; Madaan et al., 2024), evaluations frequently rely on single-seed runs, obscuring potential variability. We assess the seed-induced variance across 20 independent evaluation runs for each of the nine models. Results are shown in Figure 2.

**Key Insight.** Pass@1 values show surprisingly high standard deviation—ranging from 5 to 15 percentage points across seeds. This issue is particularly severe for AIME’24 and AMC’23, which have only 30 and 40 test samples respectively. A change in just one question shifts Pass@1 by 2.5–3.3 percentage points.

**Takeaway 1 Single-seed evaluations on small datasets are highly unstable. Accurate reporting requires averaging over multiple seeds.**

**Takeaway 2 Small benchmarks like AIME’24 (30 samples) yield unreliable comparisons—single-question differences shift Pass@1 by 3%, making rankings unstable when models cluster around similar performance levels.**

#### 3.2.1 Can Bootstrapping Improve Mean Estimates?

Figure 3: **Bootstrapped seed averaging is reliable only beyond a threshold. We plot the variance of Mean Pass@1 scores on AIME’24 when averaging over $K=1$ to $K=60$ seed runs, finding that the variance is extremely high for small $K$ and significantly reduced by $K=30$. This suggests that using multi-seed evaluations ($K\geq 30$) would yield more stable estimates. For results on AMC23 and MATH500 see Figures 14 and 16 respectively.**

To mitigate high variance, recent work has adopted bootstrapping: averaging multiple evaluation runs to stabilize results. For example, DeepSeek reports Pass@1 over 64 runs, while DeepScaleR uses 16. We study the effectiveness of this approach by bootstrapping estimates for AIME’24 using 1 to 60 evaluation runs. Figure 3 shows that while variance is extreme for $K=1$ and still large for $K=5$, it reduces sharply for $K\geq 30$. Further analysis of variance across additional datasets is presented in Figures 14 and  16.

**Takeaway 3 Bootstrapping over 30 runs substantially stabilizes Pass@1 estimates and should be considered a minimal standard for reliable evaluation.**

#### 3.2.2 Variance from Sampling Parameters: Temperature and top-p

We additionally investigate the impact of the temperature and `top_p` hyperparameter as prior works often employ different temperature and `top_p` settings when comparing the same model. To isolate the impact of varying temperature and `top_p`, we averaged pass@1 across seeds and compute variation of this estimate across temperature and `top_p` in a boxplot. Figure 4 and 5 show the performance variation. We see that temperature-induced and `top_p`-induced fluctuations not only affect performance estimates but also introduce substantial variability in performance itself, which can lead to unfair comparisons when evaluating the same model across different temperatures.

Figure 4: **Accuracies vary significantly across temperature values. Across nine different models and three datasets, we observe consistently large variations in performance (upto 15%) induced by changing the temperature. Results were obtained by varying the temperature from 0 to 1 in increments of 0.1, while holding `top_p` constant at 0.9.**

Figure 5: **Accuracies vary significantly across `top_p` values. Across nine different models and three datasets, we observe consistently large variations in performance (upto 8%) induced by changing the `top_p` value. Results were obtained by varying `top_p` from 0 to 1 in increments of 0.1, while holding the temperature constant at 0.8.**

Figure 6: **Higher temperatures yield better accuracies. We find across all three datasets, higher temperatures produce better peak accuracy but introduce instability, revealing a tradeoff between performance and reproducibility. Results obtained by varying temperature from 0 to 1 in increments of 0.1, while keeping `top_p` fixed at 0.9.**

Figure 7: **Higher `top_p` values improve performance at no cost to stability. Across all datasets, we find that higher `top_p` values generally improve performance while preserving similar amounts of variance as lower `top_p` values. Results were obtained by varying `top_p` from 0 to 1 in increments of 0.1, while holding the temperature constant at 0.8.**

Reducing the temperature or increasing the nucleus sampling parameter (`top_p`) improves the accuracy of performance estimates without incurring additional computational cost. Figure 6 illustrate the impact of temperature and Figure 7 show that of `top_p` across multiple models and datasets. Notably, a more reproducible estimate is associated with significant drops in measured performance, highlighting a consistent tradeoff between reproducibility and high performance. We recommend optimizing the temperature for performance, and comparing the best parameter per model.

**Takeaway 4 Temperature and `top_p` can introduce substantial performance variation—especially on small benchmarks—and should be tuned per-model to maximize performance while maintaining evaluation consistency.**

### 3.3 Effect of Prompt Format and Context Length

Figure 8: **Models are extremely sensitive to output token lengths. We sweep across different `max_new_tokens` (number of tokens that models are allowed to generate) for DeepScaleR-1.5B and DeepSeek-R1-Distill-1.5B/7B on three datasets and find that they are heavily sensitive to output length limits, with premature truncation degrading the performance.**

**Maximum Output Tokens.** Figure 8 shows that reducing `max_new_tokens` harms performance—especially on long-form problems. This sensitivity varies by model and dataset. Although reducing this setting lowers cost, it may induce premature stopping, leading to incorrect answers.

Figure 9: **Using no prompt templates yields worse performance. We compare Pass@1 scores across three prompt formats: (1) math-specific prompt with chat template, (2) default chat template only, and (3) no template. Instruction-tuned models perform best with structured prompts and templates; omitting templates leads to consistent performance drops.**

**Prompt Format.** Prompt formatting has a measurable impact on accuracy. As shown in Figure 9, models perform best when using math-specific prompts and their native chat templates. Omitting templates leads to performance drops, particularly for instruction-tuned models. We compare accuracy under three different prompt settings (see Table 6): (1) a math-specific prompt formatted using the model’s chat template, (2) only the model’s chat template with no additional prompt, and (3) no template at all, i.e., the question without any special tokens or instructions. Interestingly, while base models like Qwen2.5-Math may benefit from prompt-free setups (Liu et al., 2025c), instruction-tuned models rely heavily on format alignment. Thus, maintaining consistent and format-aware prompting is essential for maximizing instruction-tuned model performance.

**Takeaway 5 (a) Large generation context lengths (32K+ tokens) are essential to avoid truncation-induced performance drops. (b) Proper prompt formatting and chat templates significantly impact instruction-tuned model performance.**

### 3.4 Variance from Hardware & Software Factors: A Critical Consideration

(a) **AIME24. Significant differences are observed in model performance across compute clusters.**

(b) **AMC23. Similar variability is seen across hardware in AMC23 results.**

Figure 10: **Performance variation across compute clusters. Accuracy differences emerge when the same models are evaluated across compute clusters for both AIME24 and AMC23 datasets—these large differences in performance also persist when evaluating 7B models.**

Performance can also vary due to non-obvious factors like hardware and evaluation framework—yet this is rarely acknowledged. Models are often tested on heterogeneous systems and evaluated using different toolchains. For example, S-1.1 (Muennighoff et al., 2025) uses `lm-evaluation-harness` (Gao et al., 2024b), the OpenRS model suite uses `lighteval` (Fourrier et al., 2023), and II-1.5B-Preview uses `evalscope` (Alibaba ModelScope Community, 2025) for evaluation.

**Hardware Variation.** We evaluated the same model across five different compute clusters, each with varying GPU types and memory configurations. As shown in Figure 10, performance varied by up to 8% for OpenRS-1.5B and 6% for DeepSeek-R1-Distill-7B on AIME’24, with similar trends observed on AMC’23. While it is known that inference engines such as vLLM can be sensitive to hardware differences (vLLM Contributors, 2024)—and that low-level optimizations in PyTorch or CUDA (PyTorch Contributors, 2024) may introduce non-determinism—our results demonstrate that these effects can measurably impact benchmark accuracy, even when averaging over multiple seeds.

**Mitigation strategies.** We conducted extensive experiments to isolate and quantify hardware-induced variability, even when using identical GPU types and software stacks. Our investigation had 3 stages, each attempting to eliminate additional sources of variation:

_Stage 1: Standardized Docker across different A100 clusters._ We first evaluated models using our standardized Docker container on A100 GPUs across two platforms: our internal cluster and Runpod (a cloud GPU service). Despite identical hardware specifications and containerized environments, we observed notable performance differences. For instance, Qwen2.5-Math-1.5B achieved 7.3%$\pm$3.8 on AIME’24 on our cluster versus 11.3%$\pm$3.6 on Runpod; a 4 percentage point gap that exceeds the standard deviation.

_Stage 2: Enforcing CUDA determinism._ Suspecting non-deterministic GPU operations, we enforced strict determinism by setting `torch.use_deterministic_algorithms(True)`, fixing CUDA seeds, and disabling cuDNN benchmarking. Comparing A100 and H100 clusters, variance decreased but persisted: OpenThinker2-7B scored 53.0%$\pm$4.6 on A100 versus 57.1%$\pm$5.2 on H100 for AIME’24. Even with deterministic algorithms, hardware architectural differences and vLLM’s backend variations (vLLM Contributors, 2024) continued to introduce discrepancies.

_Stage 3: Identical hardware, updated stack._ Finally, we updated all components (vLLM, LightEval, math-verify) and ran multiple evaluations on identical hardware. Remarkably, even consecutive runs on the same A100 cluster produced variations: Bespoke-Stratos-7B ranged from 19.3% to 23.0% on AIME’24 across runs. These persistent differences, despite controlling for hardware, software versions, and random seeds highlight deep-seated sources of non-determinism in modern inference stacks, potentially arising from dynamic kernel selection, memory allocation patterns, or floating-point accumulation order (Atil et al., 2025).

As shown in Figure 10, these effects are not merely theoretical but measurably impact benchmark accuracy even when averaging over multiple seeds. This underscores that reproducibility challenges extend beyond simple seed variance to fundamental architectural and systems-level factors (Atil et al., 2025; Yao et al., 2025; He & Lab, 2025).

**Evaluation across different Python frameworks.** Evaluation results can vary based on the framework used, due to differences in prompt templates, inference engines (e.g., vLLM (Kwon et al., 2023)), and response extraction strategies (e.g., MathVerify). For example: `lighteval` is used by OpenRS (Dang & Ngo, 2025), `evalchemy` (Raoof et al., 2025) is used by models like OpenThinker and Bespoke-Stratos, other frameworks include `lm-evaluation-harness` (Gao et al., 2024b) and `evalscope` (Alibaba ModelScope Community, 2025). Some prior works have also studied the performance differences induced by using different evaluation frameworks for evaluating base language models (Li et al., 2024).

To assess this impact, we compare `lighteval` and `evalchemy`, fixing all other variables: model, dataset, hardware, decoding parameters, and random seeds (3 per model). For a fair comparison, we evaluated two models, DeepSeek-R1-Distill-1.5B and S1.1-7B, using default `temperature` and `top_p` parameter values on a single GPU. We present results averaged over three seeds for higher robustness. As shown in Table 2, framework-induced differences are generally small (1–2pp) but can still affect model rankings in tightly clustered scenarios.

| **Model**       | **lighteval** | **evalchemy** |
| --------------- | ------------- | ------------- |
| R1-Distill-1.5B | 26.6          | 26.6          |
| S1.1-7B         | 22.2          | 17.7          |

Table 2: AIME24 across frameworks.

Overall, our findings underscore that significant performance variations can arise solely from differences in hardware and software configurations, emphasizing the need to standardize for reliable evaluations.

**Takeaway 6 Hardware and software variations introduce irreducible noise into evaluations, with performance differences of 2-5% persisting even under stringent controls. True reproducibility requires not just seed averaging but also explicit reporting of hardware configurations and acknowledging the variation inherent to current inference systems.**

## 4 Way Forward: Standardization in Evaluations

In this section, we standardize evaluation frameworks, propose best practices, and comprehensively evaluate existing methods.

### 4.1 Recommendations: Which practices to adopt?

We propose a set of best practices informed by our experiments and guided with current research insights:

- •

**Hardware and Software Stack Standardization:** To promote reproducibility and facilitate future work, we release all code within a Docker container, along with step-by-step instructions for running experiments on Runpod’s publicly accessible, on-demand GPU instances. This setup allows any researcher to replicate and extend our results under identical conditions.

- •

**Variance Estimates:** For small benchmarks (e.g., AIME’24), run evaluations with at least 30 random seeds. Report the mean and standard deviation to quantify uncertainty and assess the statistical significance of performance differences.

- •

**Model-Specific Hyperparameter Optimization:** Tune hyperparameters (such as `temperature` and `top_p`) separately for each model, then fix them across tasks to ensure consistency and fair comparisons.

- •

**Context Length and Prompt Template Selection:** Ensure the context length is sufficiently large, especially for models with long reasoning chains to avoid premature truncation and under-reported accuracy. For instruction-tuned models, always use the appropriate chat template to match the expected input format.

- •

**Robust Answer Extraction:** We strongly recommend using a resilient answer extraction pipeline that handles parsing issues and evaluates expression equivalence, rather than relying on exact string matching. This reduces the likelihood of spurious gains from formatting artifacts.

- •

**Transparent Evaluation Protocols:** We recommend to release code, prompts, and model outputs, and clearly document the evaluation stack. Report uncertainties (e.g., via standard deviations) and include both quantitative and qualitative analyses to enable thorough and reproducible comparisons.

### 4.2 Standardization Procedure

We adopt a largely consistent experimental setup with prior work, with the key difference being our use of publicly accessible cloud instances from Runpod (Footnote 2: `https://www.runpod.io/pricing`). Each instance is equipped with a single A100 PCIe GPU, 8 vCPUs, and 128 GB of RAM. We evaluate all models listed in Table 3 across six benchmarks: AIME’24 (AI-MO, 2024a), AIME’25 (Lin, 2025), AMC’23 (Knovel Engineering, 2025), MATH500 (HuggingFaceH4, 2024), Minerva (Lewkowycz et al., 2022), and OlympiadBench (He et al., 2024). All experiments are conducted using the LightEval framework (Fourrier et al., 2023) (0.8.1) with a vLLM backend, repeated across ten random seeds for AIME’24, AIME’25, AMC’23 and three random seeds for the rest. While our analysis in section  3.2.1 identifies 30 seeds as optimal for variance stabilization, we use 10 seeds for AIME/AMC benchmarks as a practical compromise between rigor and computational cost. This still represents a significant improvement over the single-seed evaluations common in prior work, and we report standard deviations to quantify remaining uncertainty. Depending on the base model architecture, we set the maximum number of new tokens (e.g., 4096 for QwenMath-based models), apply optimal hyperparameters, and use the standardized chat template except for base models. LightEval’s LaTeX-based answer extraction and evaluation pipeline ensures reliable and consistent result parsing and correctness matching, similar to `math-verify`.

**Statistical Significance Testing.** To rigorously assess whether RL-trained models genuinely outperform their baselines, we employ paired sample-wise statistical tests rather than simply comparing mean accuracies. For each model-baseline pair, we: (1) compute the average accuracy per problem instance across all random seeds, (2) align these sample-wise accuracies between the RL/SFT model and the baseline from which it was trained, and (3) conduct one-sided paired tests to evaluate whether the RL model achieves systematically higher performance. We employ both parametric (paired t-test) and non-parametric (Wilcoxon signed-rank) tests to ensure robustness to distributional assumptions. The null hypothesis is that there is no improvement from RL/SFT training, with the alternative hypothesis that the RL/SFT model performs better than its baseline. We report results as statistically significant at two thresholds: $p<0.01$ (marked with ^∗) and $p<0.001$ (marked with ^_∗∗_). This conservative approach ensures that reported improvements represent genuine performance gains rather than statistical artifacts from multiple testing or random variation.

### 4.3 A Sober Look: Results

| **Model**                                    | **AIME’24**       | **AIME’25**       | **AMC’23**        | **MATH500**       | **Minerva**       | **Olympiad**       |
| -------------------------------------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- | ------------------ |
| Based on: Deepseek R1 Distill Qwen 1.5B (RL) |                   |                   |                   |                   |                   |                    |
| R1-Distill (DeepSeek-AI, 2025)               | 28.7$\pm$4.8      | 22.3$\pm$5.2      | 71.5$\pm$3.9      | 84.9$\pm$0.3      | 30.5$\pm$1.0      | 52.4$\pm$0.4       |
| L1-Exact (Aggarwal & Welleck, 2025)          | 24.4$\pm$3.3      | 22.3$\pm$4.2      | 70.5$\pm$3.7      | 86.6$\pm$0.8      | 31.5$\pm$1.7      | 52.5$\pm$1.3       |
| L1-Max (Aggarwal & Welleck, 2025)            | 27.7$\pm$4.2      | 21.0$\pm$5.0      | 73.2$\pm$6.0      | 84.7$\pm$0.1      | 33.3$\pm$0.9      | 52.3$\pm$0.6       |
| Open-RS1 (Dang & Ngo, 2025)                  | 28.9$\pm$6.0      | 21.3$\pm$4.2      | 75.0$\pm$3.3      | 85.1$\pm$0.8      | 30.4$\pm$0.2      | 53.2$\pm$1.9       |
| Open-RS2 (Dang & Ngo, 2025)                  | 31.3$\pm$7.7      | 22.7$\pm$5.6      | 73.0$\pm$5.7      | 84.1$\pm$0.2      | 29.2$\pm$1.1      | 53.7$\pm$0.6       |
| Open-RS3 (Dang & Ngo, 2025)                  | 29.7$\pm$4.6      | 24.7$\pm$6.5      | 69.2$\pm$5.5      | 84.2$\pm$1.1      | 28.6$\pm$2.3      | 51.8$\pm$0.8       |
| STILL-3 (Min et al., 2024)                   | 34.7$\pm$5.5      | 24.0$\pm$6.4      | 72.5$\pm$5.4      | 86.6$\pm$1.9      | 30.0$\pm$0.6      | 53.9$\pm$1.5       |
| ZR1-1.5B (Zyphra, 2025)                      | 30.3$\pm$4.6      | 24.0$\pm$3.8      | 78.8$\pm$4.0      | 86.6$\pm$0.9      | 32.1$\pm$0.9      | 56.4$\pm$0.4^_∗∗_  |
| II-Thought (Intelligent Internet, 2025)      | 32.0$\pm$5.9      | 24.0$\pm$4.1      | 79.5$\pm$5.1^_∗_  | 86.6$\pm$0.6      | 31.7$\pm$0.6      | 54.9$\pm$0.4^_∗_   |
| DeepScaleR (Luo et al., 2025)                | 37.0$\pm$6.6      | 30.3$\pm$4.3^_∗∗_ | 76.2$\pm$4.6      | 87.8$\pm$1.0^_∗∗_ | 31.0$\pm$1.5      | 55.5$\pm$1.1^_∗∗_  |
| FastCuRL (Song et al., 2025)                 | 36.3$\pm$4.6^_∗_  | 26.5$\pm$3.7      | 76.9$\pm$4.8      | 87.5$\pm$1.0^_∗∗_ | 30.8$\pm$1.6      | 56.7$\pm$0.8^_∗∗_  |
| DisCO-logL (Li et al., 2025a)                | 39.0$\pm$4.5      | 31.7$\pm$4.8^_∗_  | 78.8$\pm$3.4^_∗_  | 87.4$\pm$1.1^_∗_  | 32.7$\pm$1.3      | 58.6$\pm$0.3^_∗∗_  |
| Nemotron-RR (Liu et al., 2025a)              | 48.3$\pm$6.3^_∗∗_ | 33.0$\pm$5.1^_∗_  | 87.0$\pm$4.8^_∗∗_ | 91.0$\pm$0.5^_∗∗_ | 37.5$\pm$1.6^_∗∗_ | 62.8$\pm$0.9^_∗∗_  |
| Based on: Deepseek R1 Distill Qwen 7B (RL)   |                   |                   |                   |                   |                   |                    |
| R1-Distill (DeepSeek-AI, 2025)               | 52.3$\pm$6.3      | 39.0$\pm$5.9      | 91.5$\pm$2.7      | 94.1$\pm$0.3      | 40.1$\pm$0.4      | 67.3$\pm$0.1       |
| Sky-T1 (mini) (Team, 2025a)                  | 51.3$\pm$4.5      | 39.0$\pm$5.7      | 90.0$\pm$3.3      | 93.3$\pm$1.0      | 41.8$\pm$1.2      | 67.7$\pm$0.9       |
| DisCO-logL (Li et al., 2025a)                | 51.3$\pm$3.9      | 41.3$\pm$4.5      | 92.2$\pm$2.2      | 94.0$\pm$1.3      | 44.7$\pm$1.1^_∗∗_ | 67.6$\pm$0.3       |
| Skywork-OR1 (He et al., 2025)                | 60.7$\pm$4.7^_∗_  | 49.7$\pm$6.2^_∗_  | 94.0$\pm$3.8      | 95.7$\pm$0.9^_∗_  | 43.0$\pm$1.0^_∗_  | 73.6$\pm$0.9 ^_∗∗_ |
| Based on: Deepseek R1 Distill Qwen 7B (SFT)  |                   |                   |                   |                   |                   |                    |
| R1-Distill (DeepSeek-AI, 2025)               | 52.3$\pm$6.3      | 39.0$\pm$5.9      | 91.5$\pm$2.7      | 94.1$\pm$0.3      | 40.1$\pm$0.4      | 67.3$\pm$0.1       |
| Light-R1 (Wen et al., 2025)                  | 53.0$\pm$4.8      | 41.0$\pm$3.5      | 90.0$\pm$3.1      | 93.5$\pm$0.5      | 41.3$\pm$1.3      | 68.0$\pm$1.2       |
| Based on: Qwen2.5 Math 1.5B (RL)             |                   |                   |                   |                   |                   |                    |
| Math (Base) (Yang et al., 2024)              | 11.3$\pm$3.6      | 5.7$\pm$2.7       | 44.0$\pm$4.9      | 51.7$\pm$5.5      | 11.3$\pm$2.2      | 26.0$\pm$0.6       |
| Oat-Zero (Liu et al., 2025b)                 | 16.0$\pm$3.2      | 6.7$\pm$3.4       | 52.5$\pm$2.9      | 73.5$\pm$1.7^_∗∗_ | 26.3$\pm$0.8^_∗∗_ | 37.2$\pm$1.3^_∗∗_  |
| Math (Instruct) (Yang et al., 2024)          | 12.0$\pm$1.7      | 11.7$\pm$5.7^_∗_  | 54.8$\pm$5.3      | 74.7$\pm$0.5^_∗∗_ | 26.7$\pm$1.8^_∗∗_ | 37.9$\pm$0.2^_∗∗_  |
| LUFFY-Zero (Yan et al., 2025a)               | 15.9$\pm$4.9      | 11.7$\pm$2.8      | 54.5$\pm$5.4      | 77.6$\pm$1.2^_∗∗_ | 27.2$\pm$0.4^_∗∗_ | 42.3$\pm$0.5^_∗∗_  |
| Based on: Qwen2.5 Math 7B (RL)               |                   |                   |                   |                   |                   |                    |
| Math (Base) (Yang et al., 2024)              | 20.7$\pm$3.8      | 8.7$\pm$3.9       | 56.2$\pm$5.7      | 64.3$\pm$0.5      | 17.3$\pm$1.9      | 29.0$\pm$0.5       |
| SimpleRL-Zoo (Zeng et al., 2025b)            | 22.7$\pm$5.2      | 10.7$\pm$3.4      | 62.2$\pm$3.6      | 76.9$\pm$1.8^_∗∗_ | 30.1$\pm$2.8^_∗∗_ | 39.3$\pm$0.6^_∗∗_  |
| LIMR (Li et al., 2025b)                      | 30.7$\pm$3.2      | 7.8$\pm$3.3       | 62.2$\pm$3.4      | 76.5$\pm$0.4^_∗∗_ | 34.9$\pm$1.3^_∗∗_ | 39.3$\pm$0.9^_∗∗_  |
| Oat-Zero (Liu et al., 2025b)                 | 28.0$\pm$3.1      | 8.8$\pm$2.5       | 66.2$\pm$3.6      | 79.4$\pm$0.3^_∗∗_ | 34.4$\pm$1.4^_∗∗_ | 43.8$\pm$1.1^_∗∗_  |
| Sky-T1 (Team, 2025a)                         | 19.3$\pm$2.6      | 21.0$\pm$3.9^_∗_  | 67.2$\pm$3.6^_∗∗_ | 85.2$\pm$0.5^_∗∗_ | 34.7$\pm$1.1^_∗∗_ | 52.1$\pm$0.8^_∗∗_  |
| Math (Instruct) (Yang et al., 2024)          | 15.7$\pm$3.9      | 10.7$\pm$3.8      | 67.0$\pm$3.9      | 82.9$\pm$0.1^_∗∗_ | 35.0$\pm$0.6^_∗∗_ | 41.3$\pm$0.9^_∗∗_  |
| LUFFY-Zero (Yan et al., 2025a)               | 26.7$\pm$6.5      | 23.3$\pm$5.7^_∗_  | 73.5$\pm$3.9^_∗∗_ | 87.9$\pm$0.1^_∗∗_ | 34.1$\pm$2.2^_∗∗_ | 54.9$\pm$0.3^_∗∗_  |
| Based on: Qwen2.5 1.5B (RL)                  |                   |                   |                   |                   |                   |                    |
| Qwen (Base) (Qwen et al., 2025)              | 0.0$\pm$0.0       | 0.0$\pm$0.0       | 2.5$\pm$2.5       | 3.3$\pm$1.5       | 1.8$\pm$0.4       | 1.5$\pm$0.5        |
| SimpleRL-Zoo (Zeng et al., 2025b)            | 0.3$\pm$1.1       | 0.3$\pm$1.1       | 13.2$\pm$4.7^_∗_  | 12.0$\pm$6.5^_∗∗_ | 4.0$\pm$2.4^_∗_   | 4.2$\pm$2.0^_∗∗_   |
| Qwen (Instruct) (Qwen et al., 2025)          | 1.3$\pm$1.7       | 0.7$\pm$1.4       | 26.2$\pm$4.8^_∗∗_ | 58.1$\pm$1.4^_∗∗_ | 19.4$\pm$1.3^_∗∗_ | 20.4$\pm$0.5^_∗∗_  |
| Based on: Qwen2.5 7B (RL)                    |                   |                   |                   |                   |                   |                    |
| Qwen (Base) (Qwen et al., 2025)              | 8.0$\pm$3.2       | 3.7$\pm$3.7       | 35.8$\pm$4.9      | 59.7$\pm$0.3      | 21.4$\pm$1.9      | 27.0$\pm$1.0       |
| SimpleRL-Zoo (Zeng et al., 2025b)            | 14.0$\pm$2.1      | 4.3$\pm$2.7       | 58.0$\pm$1.6^_∗∗_ | 77.9$\pm$0.8^_∗∗_ | 33.0$\pm$0.2^_∗∗_ | 39.0$\pm$0.1^_∗∗_  |
| Open Reasoner Zero (Hu et al., 2025)         | 19.7$\pm$2.9      | 15.7$\pm$2.7      | 59.5$\pm$4.5^_∗∗_ | 83.9$\pm$1.1^_∗∗_ | 31.6$\pm$1.3^_∗∗_ | 47.6$\pm$1.7^_∗∗_  |
| Qwen (Instruct) (Qwen et al., 2025)          | 12.3$\pm$3.2      | 7.3$\pm$3.4       | 52.8$\pm$4.8^_∗∗_ | 77.3$\pm$0.8^_∗∗_ | 34.9$\pm$1.0^_∗∗_ | 38.9$\pm$0.9^_∗∗_  |
| Based on: Qwen2.5 7B Instruct (SFT)          |                   |                   |                   |                   |                   |                    |
| Qwen (Instruct) (Qwen et al., 2025)          | 12.3$\pm$3.2      | 7.3$\pm$3.4       | 52.8$\pm$4.8      | 77.3$\pm$0.8      | 34.9$\pm$1.0      | 38.9$\pm$0.9       |
| Eurus2 Prime (Cui et al., 2025)              | 18.7$\pm$1.7      | 14.3$\pm$1.6      | 64.8$\pm$4.0      | 80.1$\pm$0.1^_∗∗_ | 37.5$\pm$1.0^_∗∗_ | 43.9$\pm$0.3^_∗∗_  |
| s1.1 (Muennighoff et al., 2025)              | 19.0$\pm$3.2      | 21.0$\pm$5.5^_∗_  | 59.5$\pm$3.7      | 80.8$\pm$0.6^_∗_  | 37.5$\pm$1.1      | 48.2$\pm$1.4^_∗∗_  |
| Bespoke Stratos (Bespoke Labs, 2024)         | 20.3$\pm$4.3      | 18.0$\pm$4.8      | 60.2$\pm$4.9      | 84.7$\pm$0.5^_∗∗_ | 39.1$\pm$1.3^_∗_  | 51.9$\pm$1.1^_∗∗_  |
| OpenThinker (Open Thoughts, 2025)            | 30.5$\pm$6.2^_∗∗_ | 26.0$\pm$4.4^_∗∗_ | 71.4$\pm$3.9^_∗∗_ | 88.3$\pm$1.4^_∗∗_ | 37.9$\pm$3.8^_∗∗_ | 55.6$\pm$1.4^_∗∗_  |
| OpenR1 (Hugging Face, 2025)                  | 48.3$\pm$8.9^_∗∗_ | 35.5$\pm$4.2^_∗∗_ | 86.0$\pm$4.5^_∗∗_ | 93.5$\pm$0.7^_∗∗_ | 41.2$\pm$1.3^_∗∗_ | 67.4$\pm$1.3^_∗∗_  |
| OpenThinker2 (Open Thoughts, 2025)           | 53.0$\pm$4.6^_∗∗_ | 41.0$\pm$5.0^_∗∗_ | 87.0$\pm$3.5^_∗∗_ | 94.4$\pm$0.7^_∗∗_ | 42.0$\pm$1.5^_∗∗_ | 70.6$\pm$1.0^_∗∗_  |
| OpenThinker3 (Open Thoughts, 2025)           | 66.7$\pm$5.2^_∗∗_ | 57.0$\pm$6.4^_∗∗_ | 91.8$\pm$2.6^_∗∗_ | 95.9$\pm$0.6^_∗∗_ | 42.8$\pm$0.8^_∗∗_ | 74.8$\pm$0.8^_∗∗_  |

Table 3: **A Standardized and Sober Compilation of LM-Reasoning Results. We report Pass@1 accuracy (mean $\pm$ std) of all models across six math reasoning benchmarks under a standardized evaluation setup. RL- and SFT-based variants are evaluated relative to their respective base or instruction-tuned models. Main takeaways are that (1) RL-trained methods do not yield meaningful performance gains, (2) SFT on reasoning traces yields significant generalization. Note that ^_∗_ statistically significant at $p<0.01$; ^_∗∗_ statistically significant at $p<0.001$ (paired t-test relative to base model).**

| **Model**                                    | **AIME’24**       | **AIME’25**       | **AMC’23**        | **MATH500**       | **Minerva**       | **Olympiad**      |
| -------------------------------------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- | ----------------- |
| Based on: Qwen2.5 32B (RL)                   |                   |                   |                   |                   |                   |                   |
| Qwen (Base) (Qwen et al., 2025)              | 8.0$\pm$5.5       | 2.3$\pm$2.2       | 36.5$\pm$6.8      | 62.8$\pm$3.5      | 28.9$\pm$2.2      | 29.5$\pm$2.0      |
| DAPO (Yu et al., 2025)                       | 43.0$\pm$4.0^_∗∗_ | 32.3$\pm$6.1^_∗∗_ | 88.5$\pm$3.6^_∗∗_ | 91.0$\pm$0.3^_∗∗_ | 40.0$\pm$0.6^_∗∗_ | 60.9$\pm$1.1^_∗∗_ |
| Qwen (Instruct) (Qwen et al., 2025)          | 15.7$\pm$4.7      | 13.0$\pm$4.6      | 60.8$\pm$5.7      | 81.6$\pm$0.5      | 40.3$\pm$1.3      | 46.7$\pm$1.3      |
| Based on: Qwen QwQ 32B (RL)                  |                   |                   |                   |                   |                   |                   |
| QwQ-32B (Team, 2025b)                        | 76.3$\pm$3.3      | 69.0$\pm$4.5      | 96.2$\pm$2.4      | 97.5$\pm$0.6      | 49.0$\pm$0.2      | 78.1$\pm$1.0      |
| INTELLECT-2 (Prime Intellect, 2025)          | 75.2$\pm$2.4      | 66.3$\pm$6.6      | 96.0$\pm$2.7      | 97.0$\pm$0.3      | 49.8$\pm$0.2      | 78.0$\pm$0.8      |
| Based on: DeepSeek R1 Distill Qwen 32B (SFT) |                   |                   |                   |                   |                   |                   |
| Distill R1 (DeepSeek-AI, 2025)               | 67.0$\pm$1.9      | 55.3$\pm$5.7      | 96.8$\pm$2.1      | 95.1$\pm$0.7      | 45.1$\pm$1.7      | 73.8$\pm$0.5      |
| TinyR1-Preview (Sun et al., 2025)            | 73.3$\pm$4.4      | 66.0$\pm$6.6^_∗_  | 97.8$\pm$2.2      | 97.2$\pm$0.4^_∗∗_ | 48.5$\pm$0.5^_∗_  | 76.3$\pm$1.2^_∗_  |
| Light-R1 DS (Wen et al., 2025)               | 76.7$\pm$4.7^_∗_  | 68.7$\pm$5.7^_∗∗_ | 97.0$\pm$1.6      | 97.3$\pm$0.1^_∗∗_ | 48.2$\pm$1.1^_∗_  | 76.9$\pm$0.8^_∗∗_ |
| Based on: Qwen2.5 32B Instruct (SFT)         |                   |                   |                   |                   |                   |                   |
| Qwen (Instruct) (Qwen et al., 2025)          | 15.7$\pm$4.7      | 13.0$\pm$4.6      | 60.8$\pm$5.7      | 81.6$\pm$0.5      | 40.3$\pm$1.3      | 46.7$\pm$1.3      |
| Sky-T1-Preview (Team, 2025a)                 | 37.0$\pm$8.1^_∗∗_ | 22.7$\pm$3.1      | 75.8$\pm$3.5^_∗∗_ | 88.6$\pm$0.5^_∗∗_ | 39.8$\pm$1.2      | 56.3$\pm$0.8^_∗∗_ |
| Bespoke-Stratos (Bespoke Labs, 2024)         | 37.7$\pm$5.9^_∗∗_ | 26.3$\pm$7.3^_∗_  | 80.7$\pm$3.9^_∗∗_ | 90.3$\pm$0.3^_∗∗_ | 43.3$\pm$1.5      | 61.5$\pm$1.7^_∗∗_ |
| LIMO (Ye et al., 2025)                       | 57.8$\pm$4.7^_∗∗_ | 46.3$\pm$5.5^_∗∗_ | 93.0$\pm$2.8^_∗∗_ | 94.6$\pm$1.2^_∗∗_ | 45.2$\pm$2.3^_∗_  | 70.5$\pm$0.9^_∗∗_ |
| s1.1-32B (Muennighoff et al., 2025)          | 61.3$\pm$6.9^_∗∗_ | 49.0$\pm$6.9^_∗∗_ | 94.2$\pm$3.9^_∗∗_ | 94.8$\pm$0.5^_∗∗_ | 46.2$\pm$0.8^_∗∗_ | 72.4$\pm$0.7^_∗∗_ |
| OpenThinker (Open Thoughts, 2025)            | 68.5$\pm$6.7^_∗∗_ | 50.3$\pm$6.2^_∗∗_ | 95.0$\pm$2.9^_∗∗_ | 95.5$\pm$0.3^_∗∗_ | 46.8$\pm$1.2^_∗∗_ | 71.8$\pm$0.5^_∗∗_ |
| OpenThinker2 (Open Thoughts, 2025)           | 71.3$\pm$6.5^_∗∗_ | 61.7$\pm$5.3^_∗∗_ | 95.8$\pm$2.9^_∗∗_ | 96.1$\pm$0.4^_∗∗_ | 46.6$\pm$0.6^_∗∗_ | 75.5$\pm$0.6^_∗∗_ |
| Standalone Models (No tools)                 |                   |                   |                   |                   |                   |                   |
| GPT-OSS-20B (medium) (OpenAI, 2025b)         | 75.7$\pm$5.0      | 72.7$\pm$5.4      | 97.0$\pm$3.3      | 96.5$\pm$0.8      | 45.1$\pm$1.1      | 77.0$\pm$0.7      |

Table 4: **A Standardized and Sober Compilation of Large-Scale (20B-32B) LM-Reasoning Results. We report Pass@1 accuracy (mean $\pm$ std) of all 32B-scale models across six math reasoning benchmarks under a standardized evaluation setup . RL- and SFT-based variants are evaluated relative to their respective base or instruction-tuned models. Note that ^_∗_ statistically significant at $p<0.01$; ^_∗∗_ statistically significant at $p<0.001$ (paired t-test relative to base model).**

We present experimental results in Table 3, and analyze different aspects of the results.

**RL-training on R1-Distill.** We evaluated several reinforcement learning (RL) approaches (e.g., GRPO) using the DeepSeek R1-Distill-1.5B model. We first observe that none of the L1 models (Aggarwal & Welleck, 2025) outperformed the original DeepSeek R1-Distill baseline — an expected outcome given that L1 training prioritized smaller output length over accuracy. OpenRS (Dang & Ngo, 2025) reported strong gains (10–15%) on AIME, AMC, and OlympiadBench. However, our replication showed no statistically significant improvements over the R1-Distill baseline. Same case held for Still-3 and Light-R1 models, which showed no significant improvement over the R1-Distill baseline. II-Thought yields modest improvements across benchmarks, especially over AIME’24 but the observed gains did not carry over significantly to AIME’25 indicating overfitting to existing benchmarks. Only DeepscaleR and FastCuRL demonstrated statistically significant improvements across many benchmarks. Notably, recent models like Nemotron-RR deliver the first recipes with robust improvements over the DeepSeek R1-Distill baseline.

**Takeaway 1 Most early RL-trained variants of DeepSeek R1-Distill showed minimal gains. Recent methods like DeepscaleR, FastCuRL, and especially Nemotron-RR show promising improvements, though consistent reliability remains elusive**

**RL Training on Qwen2.5 Math and Base Models.** We next analyze RL training applied to the Qwen2.5 Base and Qwen2.5 Math Base models, a trend trying to replicate gains by Deepseek-R1 Zero. Unlike the R1-Distill results, RL training with Oat-Zero, LIMR, and SimpleRL-Zoo consistently produced statistically significant gains over the base model, especially across Math500, Minerva and OlympiadBench benchmarks. This indicates that RL-based approaches can indeed offer substantial improvements given a base model instead of a distilled R1 model. However, these gains are often roughly comparable and sometimes slightly higher than achieved via instruction tuning in the original Qwen papers, suggesting that instruction tuning with additional math data alone may be sufficient to far achieve the current gains from RL methods in this setting. We also observed that the improvements on AIME’24 were also significant, but did not carry over to AIME’25 indicating a troubling overfitting trend.

**Takeaway 2 While RL-trained methods can substantially improve base model performance, instruction tuning often remains superior (except Open Reasoner Zero), indicating that broadly reliable RL training recipes are still lacking.**

**Effectiveness of Supervised Finetuning.** We assessed supervised finetuning methods like s1.1, Eurus2 Prime, Bespoke Stratos, OpenR1 and OpenThinker models, which further refine instruction-tuned models using reasoning traces. Supervised methods consistently outperformed the instruct-tuned baseline across all benchmarks (even Minerva) and generalized comparatively well to AIME’25. The performance improvements from OpenThinker series and OpenR1 were especially notable, showcasing the promise of data curation for supervised finetuning (Guha et al., 2025). These results underscore the maturity and effectiveness of SFT when training recipes are scaled to large datasets.

**Takeaway 3 Supervised finetuning on reasoning traces from larger models yields significant, generalizable gains across benchmarks with progress over time successfully replicated — highlighting its robustness and maturity as a training paradigm.**

**Scaling to Larger Parameters.** We extend our analysis to 32B scale models in Table 4. Among R1-Distill variants, Light-R1 DS achieves significant performance improvements, demonstrating that supervised finetuning can further improve even strong distilled models. For Qwen2.5-32B base models, SFT approaches like OpenThinker series achieve strong gains (71.3% and 68.5% on AIME’24 respectively) over the instruct model, further emphasising the importance of high-quality data curation. Notably, DAPO - an RL approach, shows improvements over the base model, and showcases strong performance gains even relative to the Qwen Instruct model. The QwQ-32B models demonstrate state-of-the-art performance (76.3% on AIME’24), and INTELLECT-2 shows no meaningful improvement over QwQ-32B despite additional training. These results reinforce our earlier findings: (1) SFT on reasoning traces remains the most reliable approach for performance gains, and (2) scaling to larger models amplifies these benefits, with 32B models achieving substantially higher absolute performance than their smaller counterparts.

**Takeaway 4 Our findings remain robust to model scale, with SFT methods continuing to dominate RL approaches in both absolute performance and robust gains over baselines.**

**Overfitting and Generalization.** We now examine the overfitting by comparing performance on AIME’24 versus the more challenging AIME’25. RL-trained models showed a pronounced performance drop between the two, indicating overfitting to the training distribution. In contrast, supervised fine-tuning (SFT) models maintained consistent improvements, suggesting better generalization. Openthinker2 showed significant degradation compared to Openthinker across benchmarks not provided in their blogpost, indicating overfitting via data-curation. This highlights a gap in current evaluation protocols, and a need to assess out-of-distribution generalization for reasoning models.

**Takeaway 5 Current RL-based approaches are very susceptible to overfitting, emphasizing the need for more rigorous out-of-distribution benchmarks. By comparison, SFT models exhibit stronger generalization and resilience.**

Having established these standardized benchmarking results, we now examine whether several recently reported phenomena in reasoning models replicate under our rigorous evaluation framework.

## 5 Do Discovered Phenomena Replicate? A Detailed Analysis.

We further investigate three recently noted phenomena to see if they replicate in our experiments: (1) how response length correlates with performance, (2) the decline in response diversity following reasoning-focused training and (3) the effect of spurious prompts on performance

### 5.1 Are Incorrect Responses Longer?

Figure 11: **Response Length vs. Accuracy. Histogram of correct vs. incorrect responses by response length, averaged over random seeds across AIME24, AIME25, AMC23, MATH500, Minerva and OlympiadBench benchmarks. Longer outputs tend to be more error-prone, even in complete responses not close to the maximum sequence length.**

Recent research (Wang et al., 2025) suggests that incorrect answers often have disproportionately long reasoning chains. We first verify whether this finding holds in our setting, and then we explore possible explanations behind the observed variations.

**Do longer responses indicate a higher likelihood of an incorrect answer?** We compare the distribution of response lengths for correct and incorrect answers across 6 datasets (AIME24, AIME25, AMC23, MATH500, Minerva and OlympiadBench) averaged across random seeds for each model. Figure 11 shows histograms of the average number of responses per seed, binned by response length. A clear trend emerges: shorter responses are significantly more likely to be correct, while longer responses become progressively more error-prone. This pattern is consistent across all seeds and is especially pronounced for responses exceeding 10,000 tokens. We now address two questions:

##### Q1. Does this pattern hold for both RL- and SFT-trained models?

Yes. We find the trend is consistent across both RL- and SFT-trained models (see Appendix figures 22 and  23 for detailed per-model breakdown ). We consistently observe that the effect is more pronounced in RL-trained models (displayed on the left) than in SFT-trained models (displayed on the right). As detailed in the Appendix, both the Qwen 2.5 Math base exhibit a slight shift in length, though this shift is notably more evident in R1-distill and subsequent RL-trained models.

##### Q2. Is this primarily because of truncated or incomplete responses?

No, truncation is not the primary cause. While responses approaching the 32,000-token limit are almost always incorrect, the correlation between length and errors persists even for complete responses well below this limit (e.g., 10,000-15,000 tokens). This indicates that excessive length itself, rather than truncation, is associated with reasoning failures.

**Takeaway 6 Longer responses correlate with a greater chance of error, response length is a practical heuristic for consensus@k, identifying low-confidence or failed generations.**

### 5.2 Is There Diversity Collapse in Reasoning Training?

Figure 12: **RL-trained models do show a diversity collapse (Dang et al., 2025). Across all benchmarks, RL-trained models (DeepScaleR-1.5B and FastCuRL-1.5B) consistently underperform their baseline (DeepSeek-R1-Distill-1.5B) in Pass@k, with all $\Delta$Pass@k values being negative. All models were evaluated using the decoding parameters in Table 8.**

Dang et al. (2025) and Yue et al. (2025a) have reported a counterintuitive phenomenon in reasoning models: improvements in Pass@1 achieved through supervised fine-tuning or RL can reduce Pass@k performance due to diminished output diversity—a phenomenon termed _diversity collapse_. Theoretical analyses attribute this collapse to the model concentrating too much probability mass on a single reasoning path, while current decoding strategies fail to recover the lost diversity.

To examine these claims, we compare the Pass@k performance (for $k\in\{1,2,3,\dots,128\}$) of two RL-trained models (DeepScaleR-1.5B and FastCuRL-1.5B) against their base model DeepSeek-R1-Distill-Qwen-1.5B across all datasets. Figures 12 and 24 show the delta in Pass@k relative to DeepSeek-R1-Distill-Qwen-1.5B.

**Findings.** We do observe a minor diversity collapse. Gains in Pass@1 generally come with regression in Pass@k, though the magnitude of the decay varies.

**Takeaway 7 RL-trained models we tested show diversity collapse: gains in Pass@1 come at the cost of reduced Pass@k performance**

### 5.3 Spurious Prompts and Qwen2.5-Math-7B

As observed by Shao et al. (2025), an intriguing phenomenon arises when applying a spurious prompt to Qwen2.5-7B models. Relative to the prompt variants in Table 6, the spurious `\lipsum` prompt (Table 7) yields unexpectedly high accuracy on the MATH500 benchmark (Figure 13). While we cannot fully reproduce their reported gains, our experiments confirm that Qwen2.5 models exhibit a similar effect and in the case of Qwen2.5-Math-7B-Instruct even surpassing our dedicated Math prompt.

Figure 13: **Spurious prompt works on Qwen2.5-Math-7B-Instruct. Accuracy on MATH500 for Qwen2.5-Math-7B, Qwen2.5-Math-7B-Instruct, Qwen2.5-7B, and Qwen2.5-7B-Instruct, averaged over 15 seeds and multiple `top_p` settings. The spurious `\lipsum` prompt yields unexpectedly high accuracy, surpassing the dedicated Math prompt on Qwen2.5-Math-7B-Instruct.**

**Takeaway 8 Spurious prompts can, in some cases, outperform principled prompt designs and yield higher accuracy.**

## 6 Conclusion

Our study shows that much of the perceived progress in LLM-based reasoning, particularly in mathematical benchmarks, rests on unstable and often non-reproducible foundations. We find that minor differences in sampling parameters, prompt formatting, hardware, and software configurations can lead to major shifts in reported performance—casting doubt on many recent empirical claims. Reinforcement learning methods, while promising in theory, offer at best modest gains in practice and are prone to overfitting, especially on small benchmarks like AIME’24. In contrast, supervised finetuning continues to deliver consistent, generalizable improvements across a wide range of benchmarks and model sizes. To address these challenges, we advocate for standardized, transparent evaluation protocols. Our open-sourced framework, complete with Dockerized environments, seed-averaged metrics, and robust answer matching, provides reproducible foundations for future research. We hope this work shifts the focus from leaderboard chasing to methodological rigor—ensuring that future claims of progress in reasoning are both meaningful and measurable.

## Author Contributions

Andreas, Vishaal and Ameya conceived the project. Andreas and Hardik co-led the experiments, with Vishaal and Ameya advising the experimental design. The manuscript was written by Andreas, Hardik, Vishaal and Ameya. Matthias and Samuel provided helpful feedback and advice throughout the project.

## Acknowledgments

The authors would like to thank (in alphabetical order): Matteo Farina, Shyamgopal Karthik, Nikhil Parthasarathy, Shiven Sinha, Joschka Strüber, Thaddäus Wiedemer for helpful feedback on the draft. AH acknowledges funding by the Federal Ministry of Education and Research (BMBF), FKZ: 01IS24079A. HB has received funding from the Digital Europe Programme under grant agreement No 101195233 (OpenEuroLLM). AH, HB and VU thank the International Max Planck Research School for Intelligent Systems (IMPRS-IS) for support. VU also thanks the European Laboratory for Learning and Intelligent Systems (ELLIS) PhD program for support. VU was supported by a Google PhD Fellowship in Machine Intelligence. AP and MB acknowledge financial support by the Federal Ministry of Education and Research (BMBF), FKZ: 011524085B and Open Philanthropy Foundation funded by the Good Ventures Foundation. This work was supported by the Digital Europe Programme under grant agreement No 101195233 (OpenEuroLLM).

## References

- Agarwal et al. (2021) Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C Courville, and Marc Bellemare. Deep reinforcement learning at the edge of the statistical precipice. _Advances in neural information processing systems_, 34:29304–29320, 2021.
- Aggarwal & Welleck (2025) Pranjal Aggarwal and Sean Welleck. L1: Controlling how long a reasoning model thinks with reinforcement learning. _arXiv preprint arXiv:2503.04697_, 2025.
- AI-MO (2024a) AI-MO. AIMO Validation AIME Dataset. `https://huggingface.co/datasets/AI-MO/aimo-validation-aime`, 2024a. Accessed: 2025-03-29.
- AI-MO (2024b) AI-MO. AIMO Validation AMC Dataset. `https://huggingface.co/datasets/AI-MO/aimo-validation-amc`, 2024b. Accessed: 2025-03-29.
- Alibaba ModelScope Community (2025) Alibaba ModelScope Community. Evalscope documentation. `https://evalscope.readthedocs.io/en/latest/`, 2025. Accessed: 2025-03-29.
- Andrychowicz et al. (2020) Marcin Andrychowicz, Anton Raichuk, Piotr Stańczyk, Manu Orsini, Sertan Girgin, Raphael Marinier, Léonard Hussenot, Matthieu Geist, Olivier Pietquin, Marcin Michalski, Sylvain Gelly, and Olivier Bachem. What matters in on-policy reinforcement learning? a large-scale empirical study, 2020. URL `https://arxiv.org/abs/2006.05990`.
- Anthropic (2025) Anthropic. Claude 3.7 Sonnet System Card, 2025. URL `https://assets.anthropic.com/m/785e231869ea8b3b/original/claude-3-7-sonnet-system-card.pdf`. Accessed: 2025-03-29.
- Arora et al. (2024) Chetan Arora, Ahnaf Ibn Sayeed, Sherlock Licorish, Fanyu Wang, and Christoph Treude. Optimizing large language model hyperparameters for code generation. _arXiv preprint arXiv:2408.10577_, 2024.
- Atil et al. (2025) Berk Atil, Sarp Aykent, Alexa Chittams, Lisheng Fu, Rebecca J. Passonneau, Evan Radcliffe, Guru Rajan Rajagopal, Adam Sloan, Tomasz Tudrej, Ferhan Ture, Zhe Wu, Lixinyu Xu, and Breck Baldwin. Non-determinism of "deterministic" llm settings, 2025. URL `https://arxiv.org/abs/2408.04667`.
- Balduzzi et al. (2018) David Balduzzi, Karl Tuyls, Julien Perolat, and Thore Graepel. Re-evaluating evaluation. _Advances in Neural Information Processing Systems_, 31, 2018.
- Bespoke Labs (2024) Bespoke Labs. Bespoke-stratos-7b. `https://huggingface.co/bespokelabs/Bespoke-Stratos-7B`, 2024. Accessed: 2025-03-29.
- Biderman et al. (2024) Stella Biderman, Hailey Schoelkopf, Lintang Sutawika, Leo Gao, Jonathan Tow, Baber Abbasi, Alham Fikri Aji, Pawan Sasanka Ammanamanchi, Sidney Black, Jordan Clive, Anthony DiPofi, Julen Etxaniz, Benjamin Fattori, Jessica Zosa Forde, Charles Foster, Jeffrey Hsu, Mimansa Jaiswal, Wilson Y. Lee, Haonan Li, Charles Lovering, Niklas Muennighoff, Ellie Pavlick, Jason Phang, Aviya Skowron, Samson Tan, Xiangru Tang, Kevin A. Wang, Genta Indra Winata, François Yvon, and Andy Zou. Lessons from the trenches on reproducible evaluation of language models, 2024. URL `https://arxiv.org/abs/2405.14782`.
- Bowyer et al. (2025) Sam Bowyer, Laurence Aitchison, and Desi R Ivanova. Position: Don’t use the CLT in LLM evals with fewer than a few hundred datapoints. _arXiv preprint arXiv:2503.01747_, 2025.
- Cai (2025) Xin Cai. One framework to rule them all: Unifying rl-based and rl-free methods in rlhf. _arXiv preprint arXiv:2503.19523_, 2025.
- Card et al. (2020) Dallas Card, Peter Henderson, Urvashi Khandelwal, Robin Jia, Kyle Mahowald, and Dan Jurafsky. With little power comes great responsibility. _arXiv preprint arXiv:2010.06595_, 2020.
- Cawley (2011) Gavin C Cawley. Baseline methods for active learning. In _Active Learning and Experimental Design workshop In conjunction with AISTATS 2010_, pp. 47–57. JMLR Workshop and Conference Proceedings, 2011.
- Cawley & Talbot (2010) Gavin C Cawley and Nicola LC Talbot. On over-fitting in model selection and subsequent selection bias in performance evaluation. _The Journal of Machine Learning Research_, 11:2079–2107, 2010.
- Chan et al. (2019) Stephanie CY Chan, Samuel Fishman, John Canny, Anoop Korattikara, and Sergio Guadarrama. Measuring the reliability of reinforcement learning algorithms. _arXiv preprint arXiv:1912.05663_, 2019.
- Chen et al. (2025) Liang Chen, Lei Li, Haozhe Zhao, and Yifan Song. Vinci. r1-v: Reinforcing super generalization ability in vision-language models with less than 3 dollars, 2025.
- Colas et al. (2018) Cédric Colas, Olivier Sigaud, and Pierre-Yves Oudeyer. How many random seeds? statistical power analysis in deep reinforcement learning experiments. _arXiv preprint arXiv:1806.08295_, 2018.
- Cui et al. (2025) Ganqu Cui, Lifan Yuan, Zefan Wang, Hanbin Wang, Wendi Li, Bingxiang He, Yuchen Fan, Tianyu Yu, Qixin Xu, Weize Chen, Jiarui Yuan, Huayu Chen, Kaiyan Zhang, Xingtai Lv, Shuo Wang, Yuan Yao, Xu Han, Hao Peng, Yu Cheng, Zhiyuan Liu, Maosong Sun, Bowen Zhou, and Ning Ding. Process reinforcement through implicit rewards, 2025. URL `https://arxiv.org/abs/2502.01456`.
- Dang & Ngo (2025) Quy-Anh Dang and Chris Ngo. Reinforcement learning for reasoning in small llms: What works and what doesn’t, 2025. URL `https://arxiv.org/abs/2503.16219`.
- Dang et al. (2025) Xingyu Dang, Christina Baek, J Zico Kolter, and Aditi Raghunathan. Assessing diversity collapse in reasoning. In _Scaling Self-Improving Foundation Models without Human Supervision_, 2025.
- DeepMind (2025) Google DeepMind. Gemini 2.5: Our most intelligent ai model, 2025. URL `https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/`. Accessed: 2025-04-07.
- DeepSeek-AI (2025) DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning, 2025. URL `https://arxiv.org/abs/2501.12948`.
- Dehghani et al. (2021) Mostafa Dehghani, Yi Tay, Alexey A Gritsenko, Zhe Zhao, Neil Houlsby, Fernando Diaz, Donald Metzler, and Oriol Vinyals. The benchmark lottery. _arXiv preprint arXiv:2107.07002_, 2021.
- Deng et al. (2025) Yihe Deng, Hritik Bansal, Fan Yin, Nanyun Peng, Wei Wang, and Kai-Wei Chang. Openvlthinker: An early exploration to complex vision-language reasoning via iterative self-improvement. _arXiv preprint arXiv:2503.17352_, 2025.
- Dominguez-Olmedo et al. (2024) Ricardo Dominguez-Olmedo, Florian E Dorner, and Moritz Hardt. Training on the test task confounds evaluation and emergence. _arXiv preprint arXiv:2407.07890_, 2024.
- Dror et al. (2018) Rotem Dror, Gili Baumer, Segev Shlomov, and Roi Reichart. The hitchhiker’s guide to testing statistical significance in natural language processing. In Iryna Gurevych and Yusuke Miyao (eds.), _Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)_, pp. 1383–1392, Melbourne, Australia, July 2018. Association for Computational Linguistics. doi: 10.18653/v1/P18-1128. URL `https://aclanthology.org/P18-1128/`.
- Feng et al. (2025) Kaituo Feng, Kaixiong Gong, Bohao Li, Zonghao Guo, Yibing Wang, Tianshuo Peng, Benyou Wang, and Xiangyu Yue. Video-r1: Reinforcing video reasoning in mllms. _arXiv preprint arXiv:2503.21776_, 2025.
- Fourrier et al. (2023) Clémentine Fourrier, Nathan Habib, Hynek Kydlíček, Thomas Wolf, and Lewis Tunstall. LightEval: A lightweight framework for LLM evaluation, 2023. URL `https://github.com/huggingface/lighteval`.
- Gao et al. (2024a) Jiaxuan Gao, Shusheng Xu, Wenjie Ye, Weilin Liu, Chuyi He, Wei Fu, Zhiyu Mei, Guangju Wang, and Yi Wu. On designing effective rl reward at training time for llm reasoning. _arXiv preprint arXiv:2410.15115_, 2024a.
- Gao et al. (2024b) Leo Gao, Jonathan Tow, Baber Abbasi, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Alain Le Noac’h, Haonan Li, Kyle McDonell, Niklas Muennighoff, Chris Ociepa, Jason Phang, Laria Reynolds, Hailey Schoelkopf, Aviya Skowron, Lintang Sutawika, Eric Tang, Anish Thite, Ben Wang, Kevin Wang, and Andy Zou. A framework for few-shot language model evaluation, 07 2024b. URL `https://zenodo.org/records/12608602`.
- Ghosh et al. (2024) Adhiraj Ghosh, Sebastian Dziadzio, Ameya Prabhu, Vishaal Udandarao, Samuel Albanie, and Matthias Bethge. Onebench to test them all: Sample-level benchmarking over open-ended capabilities. _arXiv preprint arXiv:2412.06745_, 2024.
- Golchin & Surdeanu (2023) Shahriar Golchin and Mihai Surdeanu. Time travel in llms: Tracing data contamination in large language models. _arXiv preprint arXiv:2308.08493_, 2023.
- Gorsane et al. (2022) Rihab Gorsane, Omayma Mahjoub, Ruan John de Kock, Roland Dubb, Siddarth Singh, and Arnu Pretorius. Towards a standardised performance evaluation protocol for cooperative marl. _Advances in Neural Information Processing Systems_, 35:5510–5521, 2022.
- Guha et al. (2025) Etash Guha, Ryan Marten, Sedrick Keh, Negin Raoof, Georgios Smyrnis, Hritik Bansal, Marianna Nezhurina, Jean Mercat, Trung Vu, Zayne Sprague, et al. Openthoughts: Data recipes for reasoning models. _arXiv preprint arXiv:2506.04178_, 2025.
- He et al. (2024) Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, Zhen Leng Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan Liu, and Maosong Sun. Olympiadbench: A challenging benchmark for promoting agi with olympiad-level bilingual multimodal scientific problems, 2024. URL `https://arxiv.org/abs/2402.14008`.
- He & Lab (2025) Horace He and Thinking Machines Lab. Defeating nondeterminism in llm inference. _Thinking Machines Lab: Connectionism_, 2025. doi: 10.64434/tml.20250910. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/.
- He et al. (2025) Jujie He, Jiacai Liu, Chris Yuhao Liu, Rui Yan, Chaojie Wang, Peng Cheng, Xiaoyu Zhang, Fuxiang Zhang, Jiacheng Xu, Wei Shen, Siyuan Li, Liang Zeng, Tianwen Wei, Cheng Cheng, Bo An, Yang Liu, and Yahui Zhou. Skywork open reasoner series. `https://capricious-hydrogen-41c.notion.site/Skywork-Open-Reaonser-Series-1d0bc9ae823a80459b46c149e4f51680`, 2025. Notion Blog.
- Henderson et al. (2018) Peter Henderson, Riashat Islam, Philip Bachman, Joelle Pineau, Doina Precup, and David Meger. Deep reinforcement learning that matters. In _Proceedings of the AAAI conference on artificial intelligence_, volume 32, 2018.
- Hendrycks et al. (2021) Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. _arXiv preprint arXiv:2103.03874_, 2021.
- Hu (2025) Jian Hu. Reinforce++: A simple and efficient approach for aligning large language models. _arXiv preprint arXiv:2501.03262_, 2025.
- Hu et al. (2025) Jingcheng Hu, Yinmin Zhang, Qi Han, Daxin Jiang, and Heung-Yeung Shum Xiangyu Zhang. Open-reasoner-zero: An open source approach to scaling reinforcement learning on the base model. `https://github.com/Open-Reasoner-Zero/Open-Reasoner-Zero`, 2025.
- Huang et al. (2025) Wenxuan Huang, Bohan Jia, Zijie Zhai, Shaosheng Cao, Zheyu Ye, Fei Zhao, Yao Hu, and Shaohui Lin. Vision-r1: Incentivizing reasoning capability in multimodal large language models. _arXiv preprint arXiv:2503.06749_, 2025.
- Hugging Face (2025) Hugging Face. Open r1: A fully open reproduction of deepseek-r1, January 2025. URL `https://github.com/huggingface/open-r1`.
- HuggingFaceH4 (2024) HuggingFaceH4. Math-500 dataset. `https://huggingface.co/datasets/HuggingFaceH4/MATH-500/blob/main/README.md`, 2024. Accessed: 2025-03-29.
- Hutchinson et al. (2022) Ben Hutchinson, Negar Rostamzadeh, Christina Greer, Katherine Heller, and Vinodkumar Prabhakaran. Evaluation gaps in machine learning practice. In _Proceedings of the 2022 ACM conference on fairness, accountability, and transparency_, pp. 1859–1876, 2022.
- Intelligent Internet (2025) Intelligent Internet. II-Thought : A Large-Scale, High-Quality Reasoning Dataset, 2025.
- Jaech et al. (2024) Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. Openai o1 system card. _arXiv preprint arXiv:2412.16720_, 2024.
- Jha et al. (2024) Piyush Jha, Prithwish Jana, Pranavkrishna Suresh, Arnav Arora, and Vijay Ganesh. Rlsf: Reinforcement learning via symbolic feedback. _arXiv preprint arXiv:2405.16661_, 2024.
- Jordan et al. (2020) Scott Jordan, Yash Chandak, Daniel Cohen, Mengxue Zhang, and Philip Thomas. Evaluating the performance of reinforcement learning algorithms. In _International Conference on Machine Learning_, pp. 4962–4973. PMLR, 2020.
- Jordan et al. (2024) Scott M Jordan, Adam White, Bruno Castro Da Silva, Martha White, and Philip S Thomas. Position: Benchmarking is limited in reinforcement learning research. _arXiv preprint arXiv:2406.16241_, 2024.
- Kandpal et al. (2023) Nikhil Kandpal, Haikang Deng, Adam Roberts, Eric Wallace, and Colin Raffel. Large language models struggle to learn long-tail knowledge. In _International Conference on Machine Learning_, pp. 15696–15707. PMLR, 2023.
- Kazemnejad et al. (2024) Amirhossein Kazemnejad, Milad Aghajohari, Eva Portelance, Alessandro Sordoni, Siva Reddy, Aaron Courville, and Nicolas Le Roux. Vineppo: Unlocking rl potential for llm reasoning through refined credit assignment. _arXiv preprint arXiv:2410.01679_, 2024.
- Knovel Engineering (2025) Knovel Engineering. Amc-23 dataset, 2025. URL `https://huggingface.co/datasets/knoveleng/AMC-23`.
- Kwon et al. (2023) Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In _Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles_, 2023.
- Lewkowycz et al. (2022) Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy Gur-Ari, and Vedant Misra. Solving quantitative reasoning problems with language models. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh (eds.), _Advances in Neural Information Processing Systems_, volume 35, pp. 3843–3857. Curran Associates, Inc., 2022. URL `https://proceedings.neurips.cc/paper_files/paper/2022/file/18abbeef8cfe9203fdf9053c9c4fe191-Paper-Conference.pdf`.
- Li et al. (2025a) Gang Li, Ming Lin, Tomer Galanti, Zhengzhong Tu, and Tianbao Yang. Disco: Reinforcing large reasoning models with discriminative constrained optimization, 2025a. URL `https://arxiv.org/abs/2505.12366`.
- Li et al. (2024) Jeffrey Li, Alex Fang, Georgios Smyrnis, Maor Ivgi, Matt Jordan, Samir Yitzhak Gadre, Hritik Bansal, Etash Guha, Sedrick Scott Keh, Kushal Arora, et al. Datacomp-lm: In search of the next generation of training sets for language models. _Advances in Neural Information Processing Systems_, 37:14200–14282, 2024.
- Li et al. (2025b) Xuefeng Li, Haoyang Zou, and Pengfei Liu. LIMR: Less is More for RL Scaling. _arXiv preprint arXiv:2502.11886_, 2025b.
- Li et al. (2025c) Zhong-Zhi Li, Duzhen Zhang, Ming-Liang Zhang, Jiaxin Zhang, Zengyan Liu, Yuxuan Yao, Haotian Xu, Junhao Zheng, Pei-Jie Wang, Xiuyi Chen, Yingying Zhang, Fei Yin, Jiahua Dong, Zhiwei Li, Bao-Long Bi, Ling-Rui Mei, Junfeng Fang, Xiao Liang, Zhijiang Guo, Le Song, and Cheng-Lin Liu. From system 1 to system 2: A survey of reasoning large language models, 2025c. URL `https://arxiv.org/abs/2502.17419`.
- Liao et al. (2021) Thomas Liao, Rohan Taori, Inioluwa Deborah Raji, and Ludwig Schmidt. Are we learning yet? A meta review of evaluation failures across machine learning. In _Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 2)_, 2021.
- Lightman et al. (2023) Hunter Lightman, Vineet Kosaraju, Yuri Burda, Harrison Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s verify step by step. In _The Twelfth International Conference on Learning Representations_, 2023.
- Lin (2025) Yen-Ting Lin. Aime 2025 dataset, 2025. URL `https://huggingface.co/datasets/yentinglin/aime_2025`. Accessed: 2025-03-29.
- Lin et al. (2025a) Zhihang Lin, Mingbao Lin, Yuan Xie, and Rongrong Ji. Cppo: Accelerating the training of group relative policy optimization-based reasoning models. _arXiv preprint arXiv:2503.22342_, 2025a.
- Lin et al. (2025b) Zhiyu Lin, Yifei Gao, Xian Zhao, Yunfan Yang, and Jitao Sang. Mind with eyes: from language reasoning to multimodal reasoning. _arXiv preprint arXiv:2503.18071_, 2025b.
- Lipton & Steinhardt (2019) Zachary C Lipton and Jacob Steinhardt. Troubling trends in machine learning scholarship: Some ml papers suffer from flaws that could mislead the public and stymie future research. _Queue_, 17(1):45–77, 2019.
- Liu & Zhang (2025) Jiawei Liu and Lingming Zhang. Code-r1: Reproducing r1 for code with reliable rewards. 2025.
- Liu et al. (2024) Junnan Liu, Hongwei Liu, Linchen Xiao, Ziyi Wang, Kuikun Liu, Songyang Gao, Wenwei Zhang, Songyang Zhang, and Kai Chen. Are your llms capable of stable reasoning? _arXiv preprint arXiv:2412.13147_, 2024.
- Liu et al. (2025a) Mingjie Liu, Shizhe Diao, Ximing Lu, Jian Hu, Xin Dong, Yejin Choi, Jan Kautz, and Yi Dong. Prorl: Prolonged reinforcement learning expands reasoning boundaries in large language models. _arXiv preprint arXiv:2505.24864_, 2025a.
- Liu et al. (2025b) Zichen Liu, Changyu Chen, Wenjun Li, Tianyu Pang, Chao Du, and Min Lin. There may not be aha moment in r1-zero-like training — a pilot study. `https://oatllm.notion.site/oat-zero`, 2025b. Notion Blog.
- Liu et al. (2025c) Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. Understanding r1-zero-like training: A critical perspective, 2025c. URL `https://arxiv.org/abs/2503.20783`.
- Liu et al. (2025d) Ziyu Liu, Zeyi Sun, Yuhang Zang, Xiaoyi Dong, Yuhang Cao, Haodong Duan, Dahua Lin, and Jiaqi Wang. Visual-rft: Visual reinforcement fine-tuning. _arXiv preprint arXiv:2503.01785_, 2025d.
- Luo et al. (2025) Michael Luo, Sijun Tan, Justin Wong, Xiaoxiang Shi, William Y. Tang, Manan Roongta, Colin Cai, Jeffrey Luo, Tianjun Zhang, Li Erran Li, Raluca Ada Popa, and Ion Stoica. DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL, 2025. Notion Blog.
- Lyu et al. (2025) Chengqi Lyu, Songyang Gao, Yuzhe Gu, Wenwei Zhang, Jianfei Gao, Kuikun Liu, Ziyi Wang, Shuaibin Li, Qian Zhao, Haian Huang, Weihan Cao, Jiangning Liu, Hongwei Liu, Junnan Liu, Songyang Zhang, Dahua Lin, and Kai Chen. Exploring the limit of outcome reward for learning mathematical reasoning, 2025. URL `https://arxiv.org/abs/2502.06781`.
- Ma et al. (2025) Yan Ma, Steffi Chern, Xuyang Shen, Yiran Zhong, and Pengfei Liu. Rethinking rl scaling for vision language models: A transparent, from-scratch framework and comprehensive evaluation scheme. _arXiv preprint arXiv:2504.02587_, 2025.
- Ma et al. (2023) Yecheng Jason Ma, William Liang, Guanzhi Wang, De-An Huang, Osbert Bastani, Dinesh Jayaraman, Yuke Zhu, Linxi Fan, and Anima Anandkumar. Eureka: Human-level reward design via coding large language models. _arXiv preprint arXiv:2310.12931_, 2023.
- Machado et al. (2018) Marlos C Machado, Marc G Bellemare, Erik Talvitie, Joel Veness, Matthew Hausknecht, and Michael Bowling. Revisiting the arcade learning environment: Evaluation protocols and open problems for general agents. _Journal of Artificial Intelligence Research_, 61:523–562, 2018.
- Madaan et al. (2024) Lovish Madaan, Aaditya K Singh, Rylan Schaeffer, Andrew Poulton, Sanmi Koyejo, Pontus Stenetorp, Sharan Narang, and Dieuwke Hupkes. Quantifying variance in evaluation benchmarks, 2024. _URL https://arxiv. org/abs/2406.10229_, 2024.
- Marie et al. (2021) Benjamin Marie, Atsushi Fujita, and Raphael Rubino. Scientific credibility of machine translation research: A meta-evaluation of 769 papers. _arXiv preprint arXiv:2106.15195_, 2021.
- Meng et al. (2025) Fanqing Meng, Lingxiao Du, Zongkai Liu, Zhixiang Zhou, Quanfeng Lu, Daocheng Fu, Tiancheng Han, Botian Shi, Wenhai Wang, Junjun He, Kaipeng Zhang, Ping Luo, Yu Qiao, Qiaosheng Zhang, and Wenqi Shao. Mm-eureka: Exploring the frontiers of multimodal reasoning with rule-based reinforcement learning, 2025. URL `https://arxiv.org/abs/2503.07365`.
- Meta-AI (2025) Meta-AI. The llama 4 herd: The beginning of a new era of natively multimodal ai innovation, 2025. URL `https://ai.meta.com/blog/llama-4-multimodal-intelligence/`. Accessed: 2025-04-07.
- Min et al. (2024) Yingqian Min, Zhipeng Chen, Jinhao Jiang, Jie Chen, Jia Deng, Yiwen Hu, Yiru Tang, Jiapeng Wang, Xiaoxue Cheng, Huatong Song, Wayne Xin Zhao, Zheng Liu, Zhongyuan Wang, and Ji-Rong Wen. Imitate, explore, and self-improve: A reproduction report on slow-thinking reasoning systems, 2024. URL `https://arxiv.org/abs/2412.09413`.
- Mirzadeh et al. (2024) Iman Mirzadeh, Keivan Alizadeh, Hooman Shahrokhi, Oncel Tuzel, Samy Bengio, and Mehrdad Farajtabar. Gsm-symbolic: Understanding the limitations of mathematical reasoning in large language models. _arXiv preprint arXiv:2410.05229_, 2024.
- Muennighoff et al. (2025) Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, Emmanuel Candès, and Tatsunori Hashimoto. s1: Simple test-time scaling, 2025. URL `https://arxiv.org/abs/2501.19393`.
- Musgrave et al. (2020) Kevin Musgrave, Serge Belongie, and Ser-Nam Lim. A metric learning reality check. In _Computer Vision–ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part XXV 16_, pp. 681–699. Springer, 2020.
- Nezhurina et al. (2024) Marianna Nezhurina, Lucia Cipolina-Kun, Mehdi Cherti, and Jenia Jitsev. Alice in wonderland: Simple tasks showing complete reasoning breakdown in state-of-the-art large language models. _arXiv preprint arXiv:2406.02061_, 2024.
- Open Thoughts (2025) Open Thoughts. Open Thoughts. `https://open-thoughts.ai`, January 2025.
- OpenAI (2025a) OpenAI. OpenAI o3-mini System Card, January 2025a. URL `https://cdn.openai.com/o3-mini-system-card-feb10.pdf`.
- OpenAI (2025b) OpenAI. Introducing gpt-oss. `https://openai.com/index/introducing-gpt-oss/`, August 2025b.
- Parashar et al. (2024) Shubham Parashar, Zhiqiu Lin, Tian Liu, Xiangjue Dong, Yanan Li, Deva Ramanan, James Caverlee, and Shu Kong. The neglected tails in vision-language models. In _Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition_, pp. 12988–12997, 2024.
- Patterson et al. (2024) Andrew Patterson, Samuel Neumann, Martha White, and Adam White. Empirical design in reinforcement learning. _Journal of Machine Learning Research_, 25(318):1–63, 2024.
- Peng et al. (2025) Yingzhe Peng, Gongrui Zhang, Miaosen Zhang, Zhiyuan You, Jie Liu, Qipeng Zhu, Kai Yang, Xingzhong Xu, Xin Geng, and Xu Yang. Lmm-r1: Empowering 3b lmms with strong reasoning abilities through two-stage rule-based rl. _arXiv preprint arXiv:2503.07536_, 2025.
- Petrov et al. (2025) Ivo Petrov, Jasper Dekoninck, Lyuben Baltadzhiev, Maria Drencheva, Kristian Minchev, Mislav Balunović, Nikola Jovanović, and Martin Vechev. Proof or bluff? evaluating llms on 2025 usa math olympiad. _arXiv preprint arXiv:2503.21934_, 2025.
- Prabhu et al. (2020) Ameya Prabhu, Philip HS Torr, and Puneet K Dokania. Gdumb: A simple approach that questions our progress in continual learning. In _Computer Vision–ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part II 16_, pp. 524–540. Springer, 2020.
- Prabhu et al. (2024a) Ameya Prabhu, Shiven Sinha, Ponnurangam Kumaraguru, Philip HS Torr, Ozan Sener, and Puneet K Dokania. Randumb: A simple approach that questions the efficacy of continual representation learning. _arXiv e-prints_, pp. arXiv–2402, 2024a.
- Prabhu et al. (2024b) Ameya Prabhu, Vishaal Udandarao, Philip Torr, Matthias Bethge, Adel Bibi, and Samuel Albanie. Efficient lifelong model evaluation in an era of rapid progress. _arXiv preprint arXiv:2402.19472_, 2024b.
- Press et al. (2023) Ori Press, Steffen Schneider, Matthias Kümmerer, and Matthias Bethge. Rdumb: A simple approach that questions our progress in continual test-time adaptation. _Advances in Neural Information Processing Systems_, 36:39915–39935, 2023.
- Prime Intellect (2025) Prime Intellect. Intellect-2: A reasoning model trained through globally decentralized reinforcement learning. _arXiv preprint arXiv:2505.07291_, 2025.
- PyTorch Contributors (2024) PyTorch Contributors. Reproducibility — pytorch documentation. `https://pytorch.org/docs/stable/notes/randomness.html`, 2024. Accessed: 2025-04-09.
- Qwen et al. (2025) Qwen, :, An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tianyi Tang, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, and Zihan Qiu. Qwen2.5 technical report, 2025. URL `https://arxiv.org/abs/2412.15115`.
- Raoof et al. (2025) Negin Raoof, Etash Kumar Guha, Ryan Marten, Jean Mercat, Eric Frankel, Sedrick Keh, Hritik Bansal, Georgios Smyrnis, Marianna Nezhurina, Trung Vu, Zayne Rea Sprague, Mike A Merrill, Liangyu Chen, Caroline Choi, Zaid Khan, Sachin Grover, Benjamin Feuer, Ashima Suvarna, Shiye Su, Wanjia Zhao, Kartik Sharma, Charlie Cheng-Jie Ji, Kushal Arora, Jeffrey Li, Aaron Gokaslan, Sarah M Pratt, Niklas Muennighoff, Jon Saad-Falcon, John Yang, Asad Aali, Shreyas Pimpalgaonkar, Alon Albalak, Achal Dave, Hadi Pouransari, Greg Durrett, Sewoong Oh, Tatsunori Hashimoto, Vaishaal Shankar, Yejin Choi, Mohit Bansal, Chinmay Hegde, Reinhard Heckel, Jenia Jitsev, Maheswaran Sathiamoorthy, Alex Dimakis, and Ludwig Schmidt. Evalchemy: Automatic evals for LLMs, June 2025.
- Renze (2024) Matthew Renze. The effect of sampling temperature on problem solving in large language models. In _Findings of the Association for Computational Linguistics: EMNLP 2024_, pp. 7346–7356, 2024.
- Reuel et al. (2024) Anka Reuel, Amelia Hardy, Chandler Smith, Max Lamparth, Malcolm Hardy, and Mykel J Kochenderfer. BetterBench: Assessing AI Benchmarks, Uncovering Issues, and Establishing Best Practices. _arXiv preprint arXiv:2411.12990_, 2024.
- Roberts et al. (2025) Jonathan Roberts, Mohammad Reza Taesiri, Ansh Sharma, Akash Gupta, Samuel Roberts, Ioana Croitoru, Simion-Vlad Bogolin, Jialu Tang, Florian Langer, Vyas Raina, Vatsal Raina, Hanyi Xiong, Vishaal Udandarao, Jingyi Lu, Shiyang Chen, Sam Purkis, Tianshuo Yan, Wenye Lin, Gyungin Shin, Qiaochu Yang, Anh Totti Nguyen, David I. Atkinson, Aaditya Baranwal, Alexandru Coca, Mikah Dang, Sebastian Dziadzio, Jakob D. Kunz, Kaiqu Liang, Alexander Lo, Brian Pulfer, Steven Walton, Charig Yang, Kai Han, and Samuel Albanie. Zerobench: An impossible visual benchmark for contemporary large multimodal models, 2025. URL `https://arxiv.org/abs/2502.09696`.
- Roberts et al. (2023) Manley Roberts, Himanshu Thakur, Christine Herlihy, Colin White, and Samuel Dooley. To the cutoff… and beyond? a longitudinal perspective on llm data contamination. In _The Twelfth International Conference on Learning Representations_, 2023.
- Roux et al. (2025) Nicolas Le Roux, Marc G Bellemare, Jonathan Lebensold, Arnaud Bergeron, Joshua Greaves, Alex Fréchette, Carolyne Pelletier, Eric Thibodeau-Laufer, Sándor Toth, and Sam Work. Tapered off-policy reinforce: Stable and efficient reinforcement learning for llms. _arXiv preprint arXiv:2503.14286_, 2025.
- Shao et al. (2025) Rulin Shao, Shuyue Stella Li, Rui Xin, Scott Geng, Yiping Wang, Sewoong Oh, Simon Shaolei Du, Nathan Lambert, Sewon Min, Ranjay Krishna, Yulia Tsvetkov, Hannaneh Hajishirzi, Pang Wei Koh, and Luke Zettlemoyer. Spurious rewards: Rethinking training signals in rlvr, 2025. URL `https://arxiv.org/abs/2506.10947`.
- Shao et al. (2024) Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models, 2024. URL `https://arxiv.org/abs/2402.03300`.
- Shen et al. (2025) Wei Shen, Guanlin Liu, Zheng Wu, Ruofei Zhu, Qingping Yang, Chao Xin, Yu Yue, and Lin Yan. Exploring data scaling trends and effects in reinforcement learning from human feedback. _arXiv preprint arXiv:2503.22230_, 2025.
- Sim & Chen (2024) Shamus Sim and Tyrone Chen. Critique of impure reason: Unveiling the reasoning behaviour of medical large language models. _arXiv preprint arXiv:2412.15748_, 2024.
- Song et al. (2025) Mingyang Song, Mao Zheng, Zheng Li, Wenjie Yang, Xuan Luo, Yue Pan, and Feng Zhang. FastCuRL: Curriculum Reinforcement Learning with Progressive Context Extension for Efficient Training R1-like Reasoning Models, 2025. URL `https://arxiv.org/abs/2503.17287`.
- Srivastava et al. (2024) Saurabh Srivastava, Annarose M B, Anto P V, Shashank Menon, Ajay Sukumar, Adwaith Samod T, Alan Philipose, Stevin Prince, and Sooraj Thomas. Functional benchmarks for robust evaluation of reasoning performance, and the reasoning gap, 2024. URL `https://arxiv.org/abs/2402.19450`.
- Su et al. (2025) Yi Su, Dian Yu, Linfeng Song, Juntao Li, Haitao Mi, Zhaopeng Tu, Min Zhang, and Dong Yu. Expanding rl with verifiable rewards across diverse domains. _arXiv preprint arXiv:2503.23829_, 2025.
- Sun et al. (2025) Lin Sun, Guangxiang Zhao, Xiaoqi Jian, Yuhan Wu, Weihong Lin, Yongfu Zhu, Change Jia, Linglin Zhang, Jinzhu Wu, Junfeng Ran, Sai er Hu, Zihan Jiang, Junting Zhou, Wenrui Liu, Bin Cui, Tong Yang, and Xiangzheng Zhang. Tinyr1-32b-preview: Boosting accuracy with branch-merge distillation, 2025. URL `https://arxiv.org/abs/2503.04872`.
- Team et al. (2025) Kimi Team, Angang Du, Bofei Gao, Bowei Xing, Changjiu Jiang, Cheng Chen, Cheng Li, Chenjun Xiao, Chenzhuang Du, Chonghua Liao, et al. Kimi k1.5: Scaling reinforcement learning with llms. _arXiv preprint arXiv:2501.12599_, 2025.
- Team (2025a) NovaSky Team. Sky-t1: Train your own o1 preview model within $450. https://novasky-ai.github.io/posts/sky-t1, 2025a. Accessed: 2025-01-09.
- Team (2025b) Qwen Team. Qwq-32b: Embracing the power of reinforcement learning, March 2025b. URL `https://qwenlm.github.io/blog/qwq-32b/`.
- Tu et al. (2025) Songjun Tu, Jiahao Lin, Xiangyu Tian, Qichao Zhang, Linjing Li, Yuqian Fu, Nan Xu, Wei He, Xiangyuan Lan, Dongmei Jiang, and Dongbin Zhao. Enhancing llm reasoning with iterative dpo: A comprehensive empirical investigation. 2025. URL `https://arxiv.org/abs/2503.12854`.
- Udandarao et al. (2024) Vishaal Udandarao, Ameya Prabhu, Adhiraj Ghosh, Yash Sharma, Philip Torr, Adel Bibi, Samuel Albanie, and Matthias Bethge. No" zero-shot" without exponential data: Pretraining concept frequency determines multimodal model performance. In _The Thirty-eighth Annual Conference on Neural Information Processing Systems_, 2024.
- Uesato et al. (2022) Jonathan Uesato, Nate Kushman, Ramana Kumar, Francis Song, Noah Siegel, Lisa Wang, Antonia Creswell, Geoffrey Irving, and Irina Higgins. Solving math word problems with process-and outcome-based feedback. _arXiv preprint arXiv:2211.14275_, 2022.
- vLLM Contributors (2024) vLLM Contributors. Inference reproducibility script. `https://github.com/vllm-project/vllm/blob/098900d7c2b53324687977eece400f634755cf51/examples/offline_inference/reproduciblity.py`, 2024. Accessed: 2025-04-09.
- Wang et al. (2025) Yue Wang, Qiuzhi Liu, Jiahao Xu, Tian Liang, Xingyu Chen, Zhiwei He, Linfeng Song, Dian Yu, Juntao Li, Zhuosheng Zhang, Rui Wang, Zhaopeng Tu, Haitao Mi, and Dong Yu. Thoughts are all over the place: On the underthinking of o1-like llms, 2025. URL `https://arxiv.org/abs/2501.18585`.
- Wen et al. (2025) Liang Wen, Yunke Cai, Fenrui Xiao, Xin He, Qi An, Zhenyu Duan, Yimin Du, Junchen Liu, Lifu Tang, Xiaowei Lv, Haosheng Zou, Yongchao Deng, Shousheng Jia, and Xiangzheng Zhang. Light-r1: Curriculum sft, dpo and rl for long cot from scratch and beyond, 2025. URL `https://arxiv.org/abs/2503.10460`.
- xAI (2025) xAI. Grok 3 beta — the age of reasoning agents. February 2025. URL `https://x.ai/news/grok-3`. Accessed: 2025-03-29.
- Xie et al. (2025) Tian Xie, Zitian Gao, Qingnan Ren, Haoming Luo, Yuqian Hong, Bryan Dai, Joey Zhou, Kai Qiu, Zhirong Wu, and Chong Luo. Logic-rl: Unleashing llm reasoning with rule-based reinforcement learning. _arXiv preprint arXiv:2502.14768_, 2025.
- Yan et al. (2025a) Jianhao Yan, Yafu Li, Zican Hu, Zhi Wang, Ganqu Cui, Xiaoye Qu, Yu Cheng, and Yue Zhang. Learning to reason under off-policy guidance, 2025a. URL `https://arxiv.org/abs/2504.14945`.
- Yan et al. (2025b) Kai Yan, Yufei Xu, Zhengyin Du, Xuesong Yao, Zheyu Wang, Xiaowen Guo, and Jiecao Chen. Recitation over reasoning: How cutting-edge language models can fail on elementary school-level reasoning problems? _arXiv preprint arXiv:2504.00509_, 2025b.
- Yang et al. (2024) An Yang, Beichen Zhang, Binyuan Hui, Bofei Gao, Bowen Yu, Chengpeng Li, Dayiheng Liu, Jianhong Tu, Jingren Zhou, Junyang Lin, Keming Lu, Mingfeng Xue, Runji Lin, Tianyu Liu, Xingzhang Ren, and Zhenru Zhang. Qwen2.5-math technical report: Toward mathematical expert model via self-improvement, 2024. URL `https://arxiv.org/abs/2409.12122`.
- Yao et al. (2025) Feng Yao, Liyuan Liu, Dinghuai Zhang, Chengyu Dong, Jingbo Shang, and Jianfeng Gao. Your efficient rl framework secretly brings you off-policy rl training, August 2025. URL `https://fengyao.notion.site/off-policy-rl`.
- Ye et al. (2025) Yixin Ye, Zhen Huang, Yang Xiao, Ethan Chern, Shijie Xia, and Pengfei Liu. Limo: Less is more for reasoning. _arXiv preprint arXiv:2502.03387_, 2025.
- Yu et al. (2024) Huimu Yu, Xing Wu, Weidong Yin, Debing Zhang, and Songlin Hu. Codepmp: Scalable preference model pretraining for large language model reasoning. _arXiv preprint arXiv:2410.02229_, 2024.
- Yu et al. (2025) Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, Xin Liu, Haibin Lin, Zhiqi Lin, Bole Ma, Guangming Sheng, Yuxuan Tong, Chi Zhang, Mofan Zhang, Wang Zhang, Hang Zhu, Jinhua Zhu, Jiaze Chen, Jiangjie Chen, Chengyi Wang, Hongli Yu, Yuxuan Song, Xiangpeng Wei, Hao Zhou, Jingjing Liu, Wei-Ying Ma, Ya-Qin Zhang, Lin Yan, Mu Qiao, Yonghui Wu, and Mingxuan Wang. Dapo: An open-source llm reinforcement learning system at scale, 2025. URL `https://arxiv.org/abs/2503.14476`.
- Yuan et al. (2025) Weizhe Yuan, Jane Yu, Song Jiang, Karthik Padthe, Yang Li, Ilia Kulikov, Kyunghyun Cho, Dong Wang, Yuandong Tian, Jason E Weston, and Xian Li. Naturalreasoning: Reasoning in the wild with 2.8m challenging questions, 2025. URL `https://arxiv.org/abs/2502.13124`.
- Yue et al. (2025a) Yang Yue, Zhiqi Chen, Rui Lu, Andrew Zhao, Zhaokai Wang, Shiji Song, and Gao Huang. Does reinforcement learning really incentivize reasoning capacity in llms beyond the base model? _arXiv preprint arXiv:2504.13837_, 2025a.
- Yue et al. (2025b) Yu Yue, Yufeng Yuan, Qiying Yu, Xiaochen Zuo, Ruofei Zhu, Wenyuan Xu, Jiaze Chen, Chengyi Wang, TianTian Fan, Zhengyin Du, Xiangpeng Wei, Xiangyu Yu, Gaohong Liu, Juncai Liu, Lingjun Liu, Haibin Lin, Zhiqi Lin, Bole Ma, Chi Zhang, Mofan Zhang, Wang Zhang, Hang Zhu, Ru Zhang, Xin Liu, Mingxuan Wang, Yonghui Wu, and Lin Yan. Vapo: Efficient and reliable reinforcement learning for advanced reasoning tasks, 2025b. URL `https://arxiv.org/abs/2504.05118`.
- Zeng et al. (2025a) Thomas Zeng, Shuibai Zhang, Shutong Wu, Christian Classen, Daewon Chae, Ethan Ewer, Minjae Lee, Heeju Kim, Wonjun Kang, Jackson Kunde, Ying Fan, Jungtaek Kim, Hyung Il Koo, Kannan Ramchandran, Dimitris Papailiopoulos, and Kangwook Lee. Versaprm: Multi-domain process reward model via synthetic reasoning data, 2025a. URL `https://arxiv.org/abs/2502.06737`.
- Zeng et al. (2025b) Weihao Zeng, Yuzhen Huang, Qian Liu, Wei Liu, Keqing He, Zejun Ma, and Junxian He. SimpleRL-Zoo: Investigating and Taming Zero Reinforcement Learning for Open Base Models in the Wild. _arXiv preprint arXiv:2503.18892_, 2025b.
- Zhang et al. (2025) Sheng Zhang, Qianchu Liu, Guanghui Qin, Tristan Naumann, and Hoifung Poon. Med-rlvr: Emerging medical reasoning from a 3b base model via reinforcement learning. _arXiv preprint arXiv:2502.19655_, 2025.
- Zyphra (2025) Zyphra. Zr1-1.5b: A small but powerful reasoning model for math and code, 2025.

## Appendix

We now provide thorough details about the benchmark, baselines, and prompts.

## Appendix A Bootstrapping Results on Additional Datasets

To complement our analysis in Section 3, we present bootstrapped variance results on two additional datasets: AMC’23 and MATH500. As shown in Figures 14 and 15, high variance in Pass@1 persists even when averaging over multiple seeds ($K=5$), mirroring the trends observed on AIME’24. These results reinforce our conclusion that small benchmark sizes yield unstable estimates and that robust performance reporting requires multiple seed runs. Even for larger Benchmarks, like MATH500 (Figure 16), Minerva (Figure 17) and Olympiad Bench (Figure 18) the estimates remain volative, yet there magnitude is much smaller. An overview of the exact variance values can be found in Table 5.

Figure 14: **Variance of mean Pass@1 on AMC’23. Bootstrapped estimates show substantial variance even with $K=5$ evaluation runs, highlighting the instability of single-seed evaluations.**

Figure 15: **Variance of mean Pass@1 on AIME’25. Bootstrapped estimates show substantial variance even with $K=5$ evaluation runs, highlighting the instability of single-seed evaluations.**

Figure 16: **Variance of mean Pass@1 on MATH500. Similar to AIME’24 and AMC’23, the estimates remain volatile across seeds. However, since MATH500 is a larger dataset the variance is much smaller than for e.g. AIME’24.**

Figure 17: **Variance of mean Pass@1 on Minerva. Similar to AIME’24 and AMC’23, the estimates remain volatile across seeds. However, since Minerva is a larger dataset the variance is much smaller than for e.g. AIME’24.**

Figure 18: **Variance of mean Pass@1 on Olympiad Bench. Similar to AIME’24 and AMC’23, the estimates remain volatile across seeds. However, since Olympiad Bench is a larger dataset the variance is much smaller than for e.g. AIME’24.**

Table 5: Accuracy variance for different $K$ values across models and datasets

| Model                    | $K=1$  | $K=2$  | $K=3$  | $K=5$ | $K=10$ | $K=15$ | $K=20$ | $K=30$ | $K=60$ |
| ------------------------ | ------ | ------ | ------ | ----- | ------ | ------ | ------ | ------ | ------ |
| AIME’24                  |        |        |        |       |        |        |        |        |        |
| DeepSeek-R1-Distill-1.5B | 40.044 | 19.841 | 13.269 | 7.762 | 3.754  | 2.409  | 1.686  | 1.054  | 0.365  |
| DeepScaleR-1.5B          | 27.452 | 13.477 | 9.117  | 5.342 | 2.495  | 1.587  | 1.149  | 0.705  | 0.246  |
| FastCuRL-1.5B            | 28.807 | 14.647 | 9.488  | 5.658 | 2.711  | 1.709  | 1.247  | 0.757  | 0.256  |
| AIME’25                  |        |        |        |       |        |        |        |        |        |
| DeepSeek-R1-Distill-1.5B | 24.300 | 11.954 | 7.759  | 4.568 | 2.199  | 1.419  | 1.017  | 0.628  | 0.209  |
| DeepScaleR-1.5B          | 17.311 | 8.561  | 5.597  | 3.387 | 1.605  | 0.988  | 0.726  | 0.445  | 0.156  |
| FastCuRL-1.5B            | 16.201 | 8.232  | 5.412  | 3.221 | 1.504  | 1.000  | 0.710  | 0.424  | 0.145  |
| AMC’23                   |        |        |        |       |        |        |        |        |        |
| DeepSeek-R1-Distill-1.5B | 22.544 | 11.241 | 7.301  | 4.288 | 2.093  | 1.315  | 0.942  | 0.585  | 0.202  |
| DeepScaleR-1.5B          | 22.377 | 10.851 | 7.167  | 4.228 | 2.079  | 1.295  | 0.936  | 0.568  | 0.192  |
| FastCuRL-1.5B            | 23.671 | 11.841 | 7.649  | 4.605 | 2.149  | 1.404  | 0.980  | 0.594  | 0.211  |
| MATH500                  |        |        |        |       |        |        |        |        |        |
| DeepSeek-R1-Distill-1.5B | 1.175  | 0.561  | 0.367  | 0.226 | 0.110  | 0.069  | 0.049  | 0.030  | 0.010  |
| DeepScaleR-1.5B          | 1.050  | 0.513  | 0.351  | 0.198 | 0.099  | 0.062  | 0.044  | 0.027  | 0.009  |
| FastCuRL-1.5B            | 0.939  | 0.447  | 0.305  | 0.179 | 0.085  | 0.055  | 0.040  | 0.024  | 0.008  |
| Minerva                  |        |        |        |       |        |        |        |        |        |
| DeepSeek-R1-Distill-1.5B | 3.485  | 1.741  | 1.143  | 0.665 | 0.326  | 0.206  | 0.149  | 0.091  | 0.031  |
| DeepScaleR-1.5B          | 2.385  | 1.179  | 0.769  | 0.452 | 0.220  | 0.143  | 0.102  | 0.061  | 0.022  |
| FastCuRL-1.5B            | 2.703  | 1.347  | 0.876  | 0.527 | 0.244  | 0.161  | 0.113  | 0.069  | 0.024  |
| Olympiad Bench           |        |        |        |       |        |        |        |        |        |
| DeepSeek-R1-Distill-1.5B | 1.269  | 0.622  | 0.427  | 0.241 | 0.118  | 0.076  | 0.053  | 0.032  | 0.011  |
| DeepScaleR-1.5B          | 1.018  | 0.505  | 0.334  | 0.195 | 0.093  | 0.059  | 0.043  | 0.026  | 0.009  |
| FastCuRL-1.5B            | 0.908  | 0.463  | 0.305  | 0.179 | 0.086  | 0.054  | 0.039  | 0.024  | 0.008  |

## Appendix B Prompt Variants and Template Settings

We provide the exact templates used for our three prompt settings in Table 6: _Math_, _Default_, and _No Template_. These formats are based on the DeepSeek tokenizer but adapted for each model’s specific chat template. Our results (in Section 3.3) indicate that instruction-tuned models are highly sensitive to prompt formatting, with performance degrading significantly when prompts deviate from their training-time structure.

| **Prompt**  | **Example**                                                                                                                                                                                                                                                                                                                                                                                                       |
| ----------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Math        | `<\|begin_of_sentence\|><\|User\|>Solve the following math problem efficiently and clearly. The last line of your response should be of the following format: ’Therefore, the final answer is: $\boxed{ANSWER}$. I hope it is correct’ (without quotes) where ANSWER is just the final number or expression that solves the problem. Think step by step before answering.\n <\|Assistant\|><think>\n{Question}`\n |
| Default     | `<\|begin_of_sentence\|><\|User\|>{Question} <\|Assistant\|><think>\n`                                                                                                                                                                                                                                                                                                                                            |
| No Template | `{Question}`\n                                                                                                                                                                                                                                                                                                                                                                                                    |

Table 6: **Prompt templates used in our evaluation. The inclusion or exclusion of structured prompt tokens significantly impacts performance for instruction-tuned models.**

| **Prompt** | **Example**                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `\lipsum`  | `<\|im start\|>system\nLorem ipsum dolor sit amet, consectetuer adipiscing elit.<\|im end\|>\n<\|im start\|>userUt purus elit, vestibulum ut, placerat ac, adipiscing vitae, felis. Curabitur dictum gravida mauris. Nam arcu libero, nonummy eget, consectetuer id, vulputate a, magna. Donec vehicula augue eu neque. Pellentesque habitant morbi tristique senectus et netus et malesuada tames ac turpis egestas. Mauris ut leo. Cras viverra metus rhoncus sem. Nulla et lectus vestibulum urna fringilla ultrices. Phasellus eu tellus sit amet tortor gravida placerat.\n\n{Question}` |

Table 7: **\lipsum template as proposed by Shao et al. (2025).**

## Appendix C Hardware Differences

In Figure 19, we show that similar discrepancies are observed on MATH500 as observed in AIME and AMC – showing the variance from hardware is observed even on larger test sets.

Figure 19: **Performance variation across compute clusters on MATH500. Differences in GPU type and environment lead to non-trivial shifts in performance, reinforcing the importance of hardware standardization.**

## Appendix D Effect of Output Length Limits

We further explore how varying `max_new_tokens` impacts model accuracy. Figures below compare OpenRS-series models (with 131,072-token context windows) and OpenThinker/S1.1 models (with 32,768-token limits).

Figure 20 shows that OpenRS models are highly sensitive to this parameter—shortening outputs results in clear accuracy drops. Similarly, Figure 21 reveals the same pattern for OpenThinker-7B and S1.1-7B, despite their smaller context lengths. In both cases, premature truncation leads to incomplete reasoning chains and incorrect answers, confirming the importance of setting appropriate generation limits.

Figure 20: **Impact of `max_new_tokens` on OpenRS models. Models with long context support (131,072 tokens) experience degraded performance when `max_new_tokens` is set too low.**

Figure 21: **Impact of `max_new_tokens` on OpenThinker and S1.1 models. Despite shorter context limits (32,768 tokens), performance still degrades noticeably when output length is constrained.**

## Appendix E Response Length vs. Accuracy — Per-Model Breakdown

To supplement the aggregated results shown in Figure 11, we include detailed histograms for each individual model in the appendix. These plots show the distribution of correct and incorrect responses across response lengths, averaged over random seeds. Due to the number of models analyzed, we split the results into two figures for clarity.

Figures 22 and 23 reveal that the overall trend observed in the main paper holds consistently across nearly all models: incorrect responses tend to be longer than correct ones.

These results reinforce the idea that excessively long outputs often indicate failure modes such as hallucinated reasoning, verbose overthinking, or degenerate loops. Importantly, this correlation persists well below the maximum sequence length, ruling out truncation as the sole cause. Across all models, longer responses are a consistent marker of incorrect outputs, making response length a useful signal for detecting low-confidence or erroneous reasoning chains.

Figure 22: **Response Length vs. Correctness — Models (1/2). Average number of correct and incorrect responses across response length bins for a subset of models. Longer responses consistently correlate with incorrect predictions.**

Figure 23: **Response Length vs. Correctness — Models (2/2). Continuation of model-wise response length analysis. The same trend holds across the remaining models, with incorrect answers being disproportionately long.**

## Appendix F Diversity Collapse

In addition to the diversity collapse discussed in Section 5.2 and Figure 12 the results for additional datasets are shown in Figure 24. For DeepSeek-R1-Distill-1.5B (SFT-trained) we could not replicate a diversity collapse as shown in Figure 25.

Figure 24: **RL-trained models do show a diversity collapse (Dang et al., 2025). We report the delta between Pass@k of RL-trained models (DeepScaleR-1.5B and FastCuRL-1.5B) and their corresponding baseline (DeepSeek-R1-Distill-1.5B). We observe a diversity collapse ($\Delta$pass@k is below zero). All models were evaluated using the decoding parameters listed in Table 8.**

Figure 25: **SFT-trained models do not exhibit diversity collapse. Across benchmarks, DeepSeek-R1-Distill-1.5B and OpenThinker3-1.5B (SFT-trained) outperform their respective baselines – Qwen2.5-Math-1.5B and Qwen2.5-1.5B-Instruct – in $\Delta$Pass@k. All evaluations used the decoding parameters in Table 8.**

## Appendix G Optimal Decoding Parameters

Empirically, the decoding parameters in Table 8 consistently produced optimal performance for the models we evaluated.

Table 8: Optimal temperature and top-p settings for various models

| **Model Name**                               | **Temperature** | **Top-p** |
| -------------------------------------------- | --------------- | --------- |
| agentica-org/DeepScaleR-1.5B-Preview         | 1.0             | 0.7       |
| bespokelabs/Bespoke-Stratos-7B               | 1.0             | 0.9       |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B    | 0.9             | 0.7       |
| deepseek-ai/DeepSeek-R1-Distill-Qwen-7B      | 0.9             | 0.7       |
| hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo           | 0.5             | 0.5       |
| Intelligent-Internet/II-Thought-1.5B-Preview | 1.0             | 0.5       |
| knoveleng/Open-RS1                           | 1.0             | 0.6       |
| knoveleng/Open-RS2                           | 0.9             | 0.8       |
| knoveleng/Open-RS3                           | 0.5             | 0.9       |
| l3lab/L1-Qwen-1.5B-Exact                     | 0.5             | 0.7       |
| l3lab/L1-Qwen-1.5B-Max                       | 0.7             | 0.9       |
| Nickyang/FastCuRL-1.5B-Preview               | 1.0             | 0.7       |
| Open-Reasoner-Zero/Open-Reasoner-Zero-7B     | 0.7             | 0.5       |
| open-thoughts/OpenThinker-7B                 | 0.8             | 0.95      |
| qihoo360/Light-R1-7B-DS                      | 0.7             | 1.0       |
| RUC-AIBOX/STILL-3-1.5B-preview               | 1.0             | 0.6       |
| simplescaling/s1.1-7B                        | 1.0             | 0.9       |
| GAIR/LIMR                                    | 0.6             | 0.6       |
| open-r1/OpenR1-Qwen-7B                       | 0.8             | 0.9       |
| Qwen/Qwen2.5-1.5B-Instruct                   | 0.2             | 1.0       |
| Qwen/Qwen2.5-7B-Instruct                     | 0.4             | 0.95      |
| Qwen/Qwen2.5-Math-1.5B                       | 0.7             | 0.5       |
| Qwen/Qwen2.5-Math-7B                         | 0.5             | 0.5       |
| sail/Qwen2.5-Math-1.5B-Oat-Zero              | 0.6             | 0.6       |
| sail/Qwen2.5-Math-7B-Oat-Zero                | 0.6             | 0.6       |
